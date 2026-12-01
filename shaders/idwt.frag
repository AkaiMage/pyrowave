#version 450
// Copyright (c) 2025 Hans-Kristian Arntzen
// SPDX-License-Identifier: MIT

#extension GL_EXT_control_flow_attributes : require

layout(location = 0) in vec2 vUV;
layout(location = 0, component = 2) in float vIntCoord;

#if CHROMA_CONFIG == 0
#define OUTPUT_PLANES 1
#define INPUT_PLANES 1
#elif CHROMA_CONFIG == 1
#define OUTPUT_PLANES 2
#define INPUT_PLANES 3
#elif CHROMA_CONFIG == 2
#define OUTPUT_PLANES 3
#define INPUT_PLANES 2
#elif CHROMA_CONFIG == 3
// Final 4:4:4 pass only. Same inputs as config 2, one RGBA attachment.
// Compiled on its own into shaders/idwt_rgb_spv.h. slangmosh.json stays at 3.
#define OUTPUT_PLANES 4
#define INPUT_PLANES 2
#else
#error "Invalid chroma config"
#endif

#if OUTPUT_PLANES == 4
layout(location = 0) out mediump vec4 oRGB;
#else
layout(location = 0) out mediump float oY;
#if OUTPUT_PLANES == 2
layout(location = 1) out mediump vec2 oCbCr;
#elif OUTPUT_PLANES == 3
layout(location = 1) out mediump float oCb;
layout(location = 2) out mediump float oCr;
#endif
#endif

layout(set = 0, binding = 0) uniform mediump texture2D uYEven;
layout(set = 0, binding = 1) uniform mediump texture2D uYOdd;
layout(set = 0, binding = 2) uniform mediump sampler uSampler;
#if INPUT_PLANES == 3
layout(set = 0, binding = 3) uniform mediump texture2D uCbEven;
layout(set = 0, binding = 4) uniform mediump texture2D uCbOdd;
layout(set = 0, binding = 5) uniform mediump texture2D uCrEven;
layout(set = 0, binding = 6) uniform mediump texture2D uCrOdd;
#elif INPUT_PLANES == 2
layout(set = 0, binding = 3) uniform mediump texture2D uCbCrEven;
layout(set = 0, binding = 4) uniform mediump texture2D uCbCrOdd;
#endif

// Direct and naive implementing of the CDF 9/7 synthesis filters.
// Optimized for the mobile GPUs which don't have any
// competent compute/shared memory performance whatsoever,
// i.e. anything not AMD/NV/Intel.

layout(constant_id = 0) const bool VERTICAL = false;
layout(constant_id = 1) const bool FINAL_Y = false;
layout(constant_id = 2) const bool FINAL_CBCR = false;
layout(constant_id = 3) const int EDGE_CONDITION = 0;
const ivec2 OFFSET_M2 = VERTICAL ? ivec2(0, 0) : ivec2(0, 0);
const ivec2 OFFSET_M1 = VERTICAL ? ivec2(0, 1) : ivec2(1, 0);
const ivec2 OFFSET_C  = VERTICAL ? ivec2(0, 2) : ivec2(2, 0);
const ivec2 OFFSET_P1 = VERTICAL ? ivec2(0, 3) : ivec2(3, 0);
const ivec2 OFFSET_P2 = VERTICAL ? ivec2(0, 4) : ivec2(4, 0);

const mediump float SYNTHESIS_LP_0 = 1.11508705;
const mediump float SYNTHESIS_LP_1 = 0.591271763114;
const mediump float SYNTHESIS_LP_2 = -0.057543526229;
const mediump float SYNTHESIS_LP_3 = -0.091271763114;

const mediump float SYNTHESIS_HP_0 = 0.602949018236;
const mediump float SYNTHESIS_HP_1 = -0.266864118443;
const mediump float SYNTHESIS_HP_2 = -0.078223266529;
const mediump float SYNTHESIS_HP_3 = 0.016864118443;
const mediump float SYNTHESIS_HP_4 = 0.026748757411;

layout(push_constant) uniform Registers
{
	vec2 uv_offset;
	vec2 half_texel_offset;
	float res_scale;
	int aligned_transform_size;
};

void sample_component_gather(
	bool is_odd,
	mediump texture2D tex_even, mediump texture2D tex_odd,
	out mediump float c1, out mediump float c2, out mediump float c3,
	out mediump float c4, out mediump float c5, out mediump float c6,
	out mediump float c7, out mediump float c8, out mediump float c9)
{
	vec2 gather_uv = vUV + half_texel_offset;
	mediump vec2 even0, even1, odd0, odd1;

	if (VERTICAL)
	{
		even0 = textureGatherOffset(sampler2D(tex_even, uSampler), gather_uv, OFFSET_M1).wx;
		even1 = textureGatherOffset(sampler2D(tex_even, uSampler), gather_uv, OFFSET_P1).wx;
		odd0 = textureGatherOffset(sampler2D(tex_odd, uSampler), gather_uv, OFFSET_M2).wx;
		odd1 = textureGatherOffset(sampler2D(tex_odd, uSampler), gather_uv, OFFSET_C).wx;
	}
	else
	{
		even0 = textureGatherOffset(sampler2D(tex_even, uSampler), gather_uv, OFFSET_M1).wz;
		even1 = textureGatherOffset(sampler2D(tex_even, uSampler), gather_uv, OFFSET_P1).wz;
		odd0 = textureGatherOffset(sampler2D(tex_odd, uSampler), gather_uv, OFFSET_M2).wz;
		odd1 = textureGatherOffset(sampler2D(tex_odd, uSampler), gather_uv, OFFSET_C).wz;
	}

	c1 = odd0.x;
	c2 = even0.x;
	c3 = odd0.y;
	c4 = even0.y;
	c5 = odd1.x;
	c6 = even1.x;
	c7 = odd1.y;
	c8 = even1.y;
	// Even pixels (W4 == 0) never read tap 9 (OFFSET_P2).
	c9 = is_odd ? textureLodOffset(sampler2D(tex_odd, uSampler), vUV, 0.0, OFFSET_P2).x : 0.0;
}

void sample_component_gather2(
	bool is_odd,
	mediump texture2D tex_even, mediump texture2D tex_odd,
	out mediump vec2 c1, out mediump vec2 c2, out mediump vec2 c3,
	out mediump vec2 c4, out mediump vec2 c5, out mediump vec2 c6,
	out mediump vec2 c7, out mediump vec2 c8, out mediump vec2 c9)
{
	// Little point in using gather here, at least for now.
	c1 = textureLodOffset(sampler2D(tex_odd, uSampler), vUV, 0.0, OFFSET_M2).xy;
	c2 = textureLodOffset(sampler2D(tex_even, uSampler), vUV, 0.0, OFFSET_M1).xy;
	c3 = textureLodOffset(sampler2D(tex_odd, uSampler), vUV, 0.0, OFFSET_M1).xy;
	c4 = textureLodOffset(sampler2D(tex_even, uSampler), vUV, 0.0, OFFSET_C).xy;
	c5 = textureLodOffset(sampler2D(tex_odd, uSampler), vUV, 0.0, OFFSET_C).xy;
	c6 = textureLodOffset(sampler2D(tex_even, uSampler), vUV, 0.0, OFFSET_P1).xy;
	c7 = textureLodOffset(sampler2D(tex_odd, uSampler), vUV, 0.0, OFFSET_P1).xy;
	// Even pixels never read taps 8 or 9 (OFFSET_P2).
	if (is_odd)
	{
		c8 = textureLodOffset(sampler2D(tex_even, uSampler), vUV, 0.0, OFFSET_P2).xy;
		c9 = textureLodOffset(sampler2D(tex_odd, uSampler), vUV, 0.0, OFFSET_P2).xy;
	}
	else
	{
		c8 = vec2(0.0);
		c9 = vec2(0.0);
	}
}

void main()
{
	bool is_odd = (int(vIntCoord) & 1) != 0;

	mediump float y1, y2, y3, y4, y5, y6, y7, y8, y9;
	sample_component_gather(is_odd, uYEven, uYOdd, y1, y2, y3, y4, y5, y6, y7, y8, y9);
#if INPUT_PLANES == 2
	mediump vec2 cbcr1, cbcr2, cbcr3, cbcr4, cbcr5, cbcr6, cbcr7, cbcr8, cbcr9;
	sample_component_gather2(is_odd, uCbCrEven, uCbCrOdd, cbcr1, cbcr2, cbcr3, cbcr4, cbcr5, cbcr6, cbcr7, cbcr8, cbcr9);
#elif INPUT_PLANES == 3
	mediump float cb1, cb2, cb3, cb4, cb5, cb6, cb7, cb8, cb9;
	mediump float cr1, cr2, cr3, cr4, cr5, cr6, cr7, cr8, cr9;
	sample_component_gather(is_odd, uCbEven, uCbOdd, cb1, cb2, cb3, cb4, cb5, cb6, cb7, cb8, cb9);
	sample_component_gather(is_odd, uCrEven, uCrOdd, cr1, cr2, cr3, cr4, cr5, cr6, cr7, cr8, cr9);
	mediump vec2 cbcr1 = vec2(cb1, cr1);
	mediump vec2 cbcr2 = vec2(cb2, cr2);
	mediump vec2 cbcr3 = vec2(cb3, cr3);
	mediump vec2 cbcr4 = vec2(cb4, cr4);
	mediump vec2 cbcr5 = vec2(cb5, cr5);
	mediump vec2 cbcr6 = vec2(cb6, cr6);
	mediump vec2 cbcr7 = vec2(cb7, cr7);
	mediump vec2 cbcr8 = vec2(cb8, cr8);
	mediump vec2 cbcr9 = vec2(cb9, cr9);
#endif

	if (EDGE_CONDITION < 0)
	{
		// The mirroring rules are particular.
		// For odd inputs we can rely on the mirrored sampling to get intended behavior.
		if (vIntCoord < 1.0)
		{
			// Y4 is the pivot.
			y2 = y6;
#if INPUT_PLANES > 1
			cbcr2 = cbcr6;
#endif
		}
	}
	else if (EDGE_CONDITION > 0)
	{
		if (vIntCoord + 2.0 > aligned_transform_size)
		{
			// We're on the last two pixels.
			// Y5 is the pivot. LP inputs behave as expected when using mirroring.
			y7 = y3;
			y9 = y1;
#if INPUT_PLANES > 1
			cbcr7 = cbcr3;
			cbcr9 = cbcr1;
#endif
		}
		else if (vIntCoord + 4.0 >= aligned_transform_size)
		{
			// Y7 is the pivot.
			y9 = y5;
#if INPUT_PLANES > 1
			cbcr9 = cbcr5;
#endif
		}
	}

#if INPUT_PLANES > 1
#define AccumT vec3
#define GenInput(idx) vec3(y##idx, cbcr##idx)
#else
#define AccumT float
#define GenInput(idx) y##idx
#endif

	mediump AccumT C0, C1, C2, C3, C4;
	mediump float W0, W1, W2, W3, W4;

	// Not ideal, but gotta do what we gotta do.
	// GPU will have to take both paths here,
	// but at least we avoid dynamic load-store which is RIP perf on these chips ...
	if (is_odd)
	{
		C0 = GenInput(5);
		C1 = GenInput(4) + GenInput(6);
		C2 = GenInput(3) + GenInput(7);
		C3 = GenInput(2) + GenInput(8);
		C4 = GenInput(1) + GenInput(9);

		W0 = SYNTHESIS_HP_0;
		W1 = SYNTHESIS_LP_1;
		W2 = SYNTHESIS_HP_2;
		W3 = SYNTHESIS_LP_3;
		W4 = SYNTHESIS_HP_4;
	}
	else
	{
		C0 = GenInput(4);
		C1 = GenInput(3) + GenInput(5);
		C2 = GenInput(2) + GenInput(6);
		C3 = GenInput(1) + GenInput(7);
		C4 = AccumT(0.0);

		W0 = SYNTHESIS_LP_0;
		W1 = SYNTHESIS_HP_1;
		W2 = SYNTHESIS_LP_2;
		W3 = SYNTHESIS_HP_3;
		W4 = 0.0;
	}

	mediump AccumT result = C0 * W0 + C1 * W1 + C2 * W2 + C3 * W3 + C4 * W4;

#if OUTPUT_PLANES == 4
	// Direct mediump full-range BT.709 RGB conversion into RGBA8_UNORM.
	// Vector form avoids scalar RelaxedPrecision OpExtInst Fma on Adreno 650.
	mediump float y = clamp(FINAL_Y ? (result.x + 0.5) : result.x, 0.0, 1.0);
	mediump vec2 cbcr = FINAL_CBCR
		? clamp(result.yz, vec2(-0.5), vec2(0.5))
		: (clamp(result.yz, vec2(0.0), vec2(1.0)) - vec2(128.0 / 255.0));
	mediump vec3 rgb = vec3(y)
		+ cbcr.x * vec3(0.0, -0.187324, 1.8556)
		+ cbcr.y * vec3(1.5748, -0.468124, 0.0);
	oRGB = vec4(clamp(rgb, vec3(0.0), vec3(1.0)), 1.0);
#elif OUTPUT_PLANES == 3
	oY = result.x;
	oCb = result.y;
	oCr = result.z;
#elif OUTPUT_PLANES == 2
	oY = result.x;
	oCbCr = result.yz;
#else
	oY = result;
#endif

#if OUTPUT_PLANES != 4
	if (FINAL_Y)
		oY += 0.5;

	if (FINAL_CBCR)
	{
#if OUTPUT_PLANES == 3
		oCb += 0.5;
		oCr += 0.5;
#elif OUTPUT_PLANES == 2
		oCbCr += 0.5;
#endif
	}
#endif
}
