// Copyright (c) 2025 Hans-Kristian Arntzen
// SPDX-License-Identifier: MIT
#include "pyrowave_decoder.hpp"
#include "device.hpp"
#include "buffer.hpp"
#include "image.hpp"
#include "math.hpp"
#include "pyrowave_common.hpp"
#include "shaders/idwt_fs_spv.h"
#include "shaders/idwt_rgb_spv.h"
#include "shaders/wavelet_dequant_spv.h"
#include <algorithm>
#include <cstdarg>
#include <cstdio>
#ifdef __ANDROID__
#include <android/log.h>
#endif

namespace PyroWave
{
using namespace Granite;
using namespace Vulkan;

namespace
{
void pyro_log(const char *fmt, ...);
}

struct DequantizerPushData
{
	ivec2 resolution;
	int32_t output_layer;
	int32_t block_offset_32x32;
	int32_t block_stride_32x32;
};

struct Decoder::Impl final : public WaveletBuffers
{
	BufferHandle dequant_offset_buffer, payload_data;
	BufferViewHandle payload_u32_view, payload_u16_view, payload_u8_view;

	// Turbo-hacky path.
	DeviceAllocationOwnerHandle linear_memory;
	ImageHandle payload_r8_image, payload_r16_image, payload_r32_image;
	bool need_image_transition = true;

	std::vector<uint32_t> dequant_offset_buffer_cpu;
	std::vector<uint32_t> payload_data_cpu;
	int decoded_blocks = 0;
	int total_blocks_in_sequence = 0;
	uint32_t last_seq = UINT32_MAX;
	bool decoded_frame_for_current_sequence = false;

	bool push_packet(const void *data, size_t size);
	bool decode(CommandBuffer &cmd, const ViewBuffers &views, bool record_timestamps, bool allow_direct_upload);
	bool decode_is_ready(bool allow_partial_frame) const;
	bool decode_is_ready(bool allow_partial_frame, int pristine_bands, float received_ratio,
	                     const uint32_t *active_block_mask, size_t word_count) const;
	bool has_pristine_bands(int bands, const uint32_t *active_block_mask, size_t word_count) const;

	bool decode_packet(const BitstreamHeader *header);

	bool dequant(CommandBuffer &cmd, bool record_timestamps);
	bool idwt(CommandBuffer &cmd, const ViewBuffers &views, bool record_timestamps);
	bool idwt_fragment(CommandBuffer &cmd, const ViewBuffers &views, bool record_timestamps);
	// Final 4:4:4 pass that writes RGBA instead of three R8 planes.
	Program *fused_rgb = nullptr;
	Program *frag_prog_luma = nullptr;
	Program *frag_vert_prog_chroma = nullptr;
	Program *frag_horiz_prog_chroma = nullptr;
	Program *batched_dequant_progs[3] = {};
	bool debug_labels = false;
	bool logged_direct_upload = false;
	bool last_direct_upload = false;
	uint64_t payload_generation = 0;
	Program *request_fused_rgb_program();
	void init_block_meta() override;
	void clear();

	// Returns true when payload was uploaded directly via host-mapped memory (no staging copy).
	bool upload_payload(CommandBuffer &cmd, bool allow_direct_upload);
	bool upload_host_only(uint64_t &out_generation);

	void check_linear_texture_support();
};

Decoder::Decoder()
{
	impl.reset(new Impl);
}

Decoder::~Decoder()
{
}

bool Decoder::Impl::upload_payload(CommandBuffer &cmd, bool allow_direct_upload)
{
	VkDeviceSize required_size = payload_data_cpu.size() * sizeof(uint32_t);

	// Avoid edge case OOB access without robustness on the payload buffer during dequant.
	VkDeviceSize required_size_padded = required_size + 16;

	if (!payload_data || required_size_padded > payload_data->get_create_info().size)
	{
		BufferCreateInfo bufinfo;
		bufinfo.size = std::max<VkDeviceSize>(64 * 1024, required_size_padded * 2);
		bufinfo.usage =
			VK_BUFFER_USAGE_TRANSFER_DST_BIT |
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
			VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT;
		bufinfo.domain = BufferDomain::LinkedDeviceHostPreferDevice;
		payload_data = device->create_buffer(bufinfo);
		device->set_name(*payload_data, "payload-data");
		payload_generation++;

		if (use_readonly_texel_buffer)
		{
			BufferViewCreateInfo view_info = {};
			view_info.buffer = payload_data.get();
			view_info.range = VK_WHOLE_SIZE;

			view_info.format = VK_FORMAT_R8_UINT;
			payload_u8_view = device->create_buffer_view(view_info);
			view_info.format = VK_FORMAT_R16_UINT;
			payload_u16_view = device->create_buffer_view(view_info);
			view_info.format = VK_FORMAT_R32_UINT;
			payload_u32_view = device->create_buffer_view(view_info);
		}

		// A frame larger than the aliased image drops back to texel buffers for the rest of the stream.
		if (payload_data && (payload_r8_image || payload_r16_image || payload_r32_image))
		{
			pyro_log("dequant demoted to texel, payload %llu exceeds buffer %llu",
			         static_cast<unsigned long long>(required_size_padded),
			         static_cast<unsigned long long>(payload_data->get_create_info().size));
		}
		payload_r8_image.reset();
		payload_r16_image.reset();
		payload_r32_image.reset();
	}

	if (need_image_transition)
	{
		cmd.begin_barrier_batch();
		const Image *imgs[] = { payload_r8_image.get(), payload_r16_image.get(), payload_r32_image.get() };
		for (auto *img : imgs)
		{
			if (img)
			{
				cmd.image_barrier(*img, VK_IMAGE_LAYOUT_PREINITIALIZED, VK_IMAGE_LAYOUT_GENERAL,
				                  0, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			}
		}
		cmd.end_barrier_batch();
		need_image_transition = false;
	}

	if (payload_data_cpu.empty())
		return true;

	if (allow_direct_upload)
	{
		if (void *mapped = device->map_host_buffer(*payload_data, MEMORY_ACCESS_WRITE_BIT, 0, required_size))
		{
			memcpy(mapped, payload_data_cpu.data(), required_size);
			device->unmap_host_buffer(*payload_data, MEMORY_ACCESS_WRITE_BIT, 0, required_size);
			return true;
		}
	}

	memcpy(cmd.update_buffer(*payload_data, 0, required_size), payload_data_cpu.data(), required_size);
	return false;
}

bool Decoder::Impl::decode_packet(const BitstreamHeader *header)
{
	auto &offset = dequant_offset_buffer_cpu[header->block_index];
	if (offset == UINT32_MAX)
	{
		decoded_blocks++;
		offset = payload_data_cpu.size();
	}
	else
	{
		return true;
	}

	auto *payload_words = reinterpret_cast<const uint32_t *>(header);

	if (sizeof(*header) / sizeof(uint32_t) > header->payload_words)
	{
		LOGE("payload_words is not large enough.\n");
		return false;
	}

	payload_data_cpu.insert(
			payload_data_cpu.end(),
			payload_words,
			payload_words + header->payload_words);
	return true;
}

bool Decoder::Impl::push_packet(const void *data_, size_t size)
{
	auto *data = static_cast<const uint8_t *>(data_);
	while (size >= sizeof(BitstreamHeader))
	{
		auto *header = reinterpret_cast<const BitstreamHeader *>(data);

		if (header->extended != 0)
		{
			auto *seq = reinterpret_cast<const BitstreamSequenceHeader *>(header);

			if (sizeof(*header) > size)
			{
				LOGE("Parsing sequence header, but only %zu bytes left to parse.\n", size);
				return false;
			}

			if (seq->chroma_resolution != int(chroma))
			{
				LOGE("Chroma resolution mismatch!\n");
				return false;
			}

			uint8_t diff = (header->sequence - last_seq) & SequenceCountMask;
			if (last_seq != UINT32_MAX && diff > (SequenceCountMask / 2))
			{
				return true;
			}

			if (last_seq == UINT32_MAX || diff != 0)
			{
				clear();
				last_seq = header->sequence;
			}

			if (seq->code == BITSTREAM_EXTENDED_CODE_START_OF_FRAME)
			{
				if (seq->width_minus_1 + 1 != width || seq->height_minus_1 + 1 != height)
				{
					LOGE("Dimension mismatch in seq packet, (%d, %d) != (%d, %d)\n",
					     seq->width_minus_1 + 1, seq->height_minus_1 + 1, width, height);
					return false;
				}

				total_blocks_in_sequence = int(seq->total_blocks);
			}
			else
			{
				LOGE("Unrecognized sequence header mode %u.\n", seq->code);
				return false;
			}

			data += sizeof(*header);
			size -= sizeof(*header);

			continue;
		}

		size_t packet_size = header->payload_words * sizeof(uint32_t);

		if (packet_size > size)
		{
			LOGE("Packet header states %zu bytes, but only %zu bytes left to parse.\n", packet_size, size);
			return false;
		}

		bool restart;

		if (last_seq == UINT32_MAX)
		{
			restart = true;
		}
		else
		{
			uint8_t diff = (header->sequence - last_seq) & SequenceCountMask;
			if (diff > (SequenceCountMask / 2))
			{
				return true;
			}
			restart = diff != 0;
		}

		if (restart)
		{
			clear();
			last_seq = header->sequence;
		}

		if (header->block_index >= uint32_t(block_count_32x32))
		{
			LOGE("block_index %u is out of bounds (>= %d).\n", header->block_index, block_count_32x32);
			return false;
		}

		if (!decode_packet(header))
			return false;

		data += packet_size;
		size -= packet_size;
	}

	if (size != 0)
	{
		LOGE("Did not consume packet completely.\n");
		return false;
	}

	return true;
}

void Decoder::Impl::init_block_meta()
{
	WaveletBuffers::init_block_meta();

	BufferCreateInfo info;
	info.domain = BufferDomain::LinkedDeviceHostPreferDevice;
	info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

	info.size = block_count_32x32 * sizeof(uint32_t);
	dequant_offset_buffer = device->create_buffer(info);
	device->set_name(*dequant_offset_buffer, "meta-buffer");
	dequant_offset_buffer_cpu.resize(block_count_32x32);

	payload_data_cpu.reserve(1024 * 1024);
}

bool Decoder::Impl::dequant(CommandBuffer &cmd, bool record_timestamps)
{
	DequantizerPushData push = {};

	cmd.set_specialization_constant_mask(0);
	cmd.enable_subgroup_size_control(true);

	if (device->supports_subgroup_size_log2(true, 4, 7))
	{
		cmd.set_subgroup_size_log2(true, 4, 7);
	}
	else if (device->supports_subgroup_size_log2(true, 2, 7))
	{
		cmd.set_subgroup_size_log2(true, 2, 7);
	}
	else
	{
		LOGE("No compatible subgroup size config.\n");
		return false;
	}

	int storage_mode = 0;
	if (payload_r8_image && payload_r16_image && payload_r32_image)
		storage_mode = 2;
	else if (use_readonly_texel_buffer)
		storage_mode = 1;

	if (!batched_dequant_progs[storage_mode])
	{
		static const uint32_t *const kDequantSpv[3] = {
			wavelet_dequant_0_spv, wavelet_dequant_1_spv, wavelet_dequant_2_spv
		};
		static const size_t kDequantBytes[3] = {
			sizeof(wavelet_dequant_0_spv), sizeof(wavelet_dequant_1_spv), sizeof(wavelet_dequant_2_spv)
		};
		static const int kDequantRefl[3] = { 6264, 6612, 6960 };
		ResourceLayout layout;
		if (layout.unserialize(reflection_bank + kDequantRefl[storage_mode], 348))
			batched_dequant_progs[storage_mode] =
				device->request_program(kDequantSpv[storage_mode], kDequantBytes[storage_mode], &layout);
	}
	cmd.set_program(batched_dequant_progs[storage_mode]
	                    ? batched_dequant_progs[storage_mode]
	                    : shaders.wavelet_dequant[storage_mode]);

	if (debug_labels)
		cmd.begin_region("DWT dequant");
	QueryPoolHandle start_dequant;
	if (record_timestamps)
		start_dequant = cmd.write_timestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

	cmd.image_barrier(*wavelet_img_high_res, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
	                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
	                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
	                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

	if (wavelet_img_low_res)
	{
		cmd.image_barrier(*wavelet_img_low_res, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
		                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
		                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
	}

	// Bindings 1..4 are invariant across all levels, components, and bands.
	cmd.set_storage_buffer(0, 1, *dequant_offset_buffer);
	if (payload_r8_image && payload_r16_image && payload_r32_image)
	{
		cmd.set_texture(0, 2, payload_r32_image->get_view());
		cmd.set_texture(0, 3, payload_r16_image->get_view());
		cmd.set_texture(0, 4, payload_r8_image->get_view());
	}
	else if (use_readonly_texel_buffer)
	{
		cmd.set_buffer_view(0, 2, *payload_u32_view);
		cmd.set_buffer_view(0, 3, *payload_u16_view);
		cmd.set_buffer_view(0, 4, *payload_u8_view);
	}
	else
		cmd.set_storage_buffer(0, 2, *payload_data);

	// De-quantize
	for (int level = 0; level < DecompositionLevels; level++)
	{
		push.resolution.x = wavelet_img_high_res->get_width(level);
		push.resolution.y = wavelet_img_high_res->get_height(level);
		const uint32_t groups_x = (push.resolution.x + 31) / 32;
		const uint32_t groups_y = (push.resolution.y + 31) / 32;

		for (int component = 0; component < NumComponents; component++)
		{
			// Ignore top-level CbCr when doing 420 subsampling.
			if (level == 0 && component != 0 && chroma == ChromaSubsampling::Chroma420)
				continue;

			if (debug_labels)
			{
				char label[128];
				snprintf(label, sizeof(label), "level %d - component %d", level, component);
				cmd.begin_region(label);
			}

			cmd.set_storage_texture(0, 0, *component_layer_views[component][level]);

			const int start_band = (level == DecompositionLevels - 1 ? 0 : 1);
			if (batched_dequant_progs[storage_mode])
			{
				push.output_layer = start_band;
				push.block_offset_32x32 = block_meta[component][level][start_band].block_offset_32x32;
				push.block_stride_32x32 = block_meta[component][level][start_band].block_stride_32x32;
				cmd.push_constants(&push, 0, sizeof(push));
				cmd.dispatch(groups_x, groups_y, uint32_t(4 - start_band));
			}
			else
			{
				for (int band = start_band; band < 4; band++)
				{
					push.output_layer = band;
					push.block_offset_32x32 = block_meta[component][level][band].block_offset_32x32;
					push.block_stride_32x32 = block_meta[component][level][band].block_stride_32x32;
					cmd.push_constants(&push, 0, sizeof(push));
					cmd.dispatch(groups_x, groups_y, 1);
				}
			}

			if (debug_labels)
				cmd.end_region();
		}
	}

	cmd.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
	            fragment_path ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
	            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

	if (record_timestamps)
	{
		auto end_dequant = cmd.write_timestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
		device->register_time_interval("GPU", std::move(start_dequant), std::move(end_dequant), "Dequant");
	}
	if (debug_labels)
		cmd.end_region();
	cmd.enable_subgroup_size_control(false);

	return true;
}

Program *Decoder::Impl::request_fused_rgb_program()
{
	if (fused_rgb)
		return fused_rgb;

	// idwt_fs[2] reflection. output_mask is byte 332: magic 8, four 80-byte
	// descriptor sets, then input_mask. That mask is 7 for three R8 outputs.
	// The fused shader keeps the same bindings, 24-byte push constant, and spec
	// ids 0..3, and writes one vec4 at location 0.
	constexpr int kFs2Reflection = 4176;
	constexpr int kReflectionBytes = 348;
	constexpr int kOutputMask = 332;
	const uint8_t *src = reflection_bank + kFs2Reflection;
	if (src[kOutputMask] != 7 || src[336] != 24 || src[340] != 15)
	{
		pyro_log("fused color reflection mismatch %u %u %u", src[kOutputMask], src[336], src[340]);
		return nullptr;
	}

	uint8_t bytes[kReflectionBytes];
	memcpy(bytes, src, sizeof(bytes));
	bytes[kOutputMask] = 1;
	bytes[kOutputMask + 1] = 0;
	bytes[kOutputMask + 2] = 0;
	bytes[kOutputMask + 3] = 0;

	ResourceLayout layout;
	if (!layout.unserialize(bytes, sizeof(bytes)))
	{
		pyro_log("fused color reflection rejected");
		return nullptr;
	}

	auto *fragment = device->request_shader(idwt_rgb_spv, sizeof(idwt_rgb_spv), &layout);
	fused_rgb = fragment ? device->request_program(shaders.idwt_vs, fragment) : nullptr;
	if (!fused_rgb)
		pyro_log("fused color program rejected");
	else
		pyro_log("fused color pass");
	return fused_rgb;
}

bool Decoder::Impl::idwt_fragment(CommandBuffer &cmd, const ViewBuffers &views, bool record_timestamps)
{
	// A missing Cb plane means plane 0 is the RGBA target of the fused final pass.
	const bool rgb_target = views.planes[0] && !views.planes[1] && !views.planes[2];
	if (rgb_target && chroma != ChromaSubsampling::Chroma444)
		return false;

	if (!frag_prog_luma)
	{
		auto load_fp16_fs = [&](const uint32_t *spv, size_t bytes, int refl_offset, Vulkan::Shader *fallback) {
			ResourceLayout layout;
			if (layout.unserialize(reflection_bank + refl_offset, 348))
			{
				if (auto *sh = device->request_shader(spv, bytes, &layout))
					return sh;
			}
			return fallback;
		};
		auto *fs0 = load_fp16_fs(idwt_fs_0_spv, sizeof(idwt_fs_0_spv), 3480, shaders.idwt_fs[0]);
		auto *fs1 = load_fp16_fs(idwt_fs_1_spv, sizeof(idwt_fs_1_spv), 3828, shaders.idwt_fs[1]);
		auto *fs2 = load_fp16_fs(idwt_fs_2_spv, sizeof(idwt_fs_2_spv), 4176, shaders.idwt_fs[2]);
		frag_prog_luma = device->request_program(shaders.idwt_vs, fs0);
		frag_vert_prog_chroma = device->request_program(shaders.idwt_vs, fs1);
		frag_horiz_prog_chroma = device->request_program(shaders.idwt_vs, fs2);
	}

	const auto add_discard = [&](const Vulkan::Image *img) {
		if (img)
		{
			cmd.image_barrier(*img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
			                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
			                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
		}
	};

	const auto add_read_only = [&](const Vulkan::Image *img) {
		if (img)
		{
			cmd.image_barrier(*img, VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
			                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
			                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		}
	};

	cmd.begin_barrier_batch();
	for (int lvl = 0; lvl < DecompositionLevels; lvl++)
	{
		auto &level = fragment.levels[lvl];
		for (auto &vert : level.vert)
			for (auto &comp : vert)
				add_discard(comp.get());
		// Level DecompositionLevels - 1 never uses horiz[] (only levels 0..DecompositionLevels-2).
		if (lvl < DecompositionLevels - 1)
			for (auto &comp : level.horiz)
				add_discard(comp.get());
	}
	cmd.end_barrier_batch();

	QueryPoolHandle start_idwt;
	if (record_timestamps)
		start_idwt = cmd.write_timestamp(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);

	struct Push
	{
		float u_offset;
		float v_offset;
		float half_texel_offset_u;
		float half_texel_offset_v;
		float vp_scale;
		uint32_t pivot_size;
	} push = {};

	for (int input_level = DecompositionLevels - 1; input_level >= 0; input_level--)
	{
		int output_level = input_level - 1;

		if (debug_labels)
		{
			char label[128];
			if (output_level >= 0)
				snprintf(label, sizeof(label), "Fragment iDWT level %u", output_level);
			else
				snprintf(label, sizeof(label), "Fragment iDWT final");
			cmd.begin_region(label);
		}

		Vulkan::RenderPassInfo rp_info = {};

		bool has_chroma_output = output_level >= 0 || chroma == ChromaSubsampling::Chroma444;

		Vulkan::Program *vert_prog;
		Vulkan::Program *horiz_prog;

		if (has_chroma_output)
		{
			rp_info.store_attachments = 0x3;
			rp_info.num_color_attachments = 2;
			vert_prog = frag_vert_prog_chroma;
			horiz_prog = frag_horiz_prog_chroma;
		}
		else
		{
			rp_info.store_attachments = 0x1;
			rp_info.num_color_attachments = 1;
			vert_prog = frag_prog_luma;
			horiz_prog = frag_prog_luma;
		}

		// Vertical passes.
		for (int vert_pass = 0; vert_pass < 2; vert_pass++)
		{
			rp_info.color_attachments[0] = &fragment.levels[input_level].vert[vert_pass][0]->get_view();
			if (has_chroma_output)
				rp_info.color_attachments[1] = &fragment.levels[input_level].vert[vert_pass][1]->get_view();

			cmd.begin_render_pass(rp_info);
			cmd.set_program(vert_prog);
			cmd.set_opaque_sprite_state();
			cmd.set_specialization_constant_mask(0x1 | 0x8);
			cmd.set_specialization_constant(0, true);

			cmd.set_texture(0, 0, *fragment.levels[input_level].decoded[0][vert_pass + 0]);
			cmd.set_texture(0, 1, *fragment.levels[input_level].decoded[0][vert_pass + 2]);
			cmd.set_sampler(0, 2, *mirror_repeat_sampler);

			if (has_chroma_output)
			{
				cmd.set_texture(0, 3, *fragment.levels[input_level].decoded[1][vert_pass + 0]);
				cmd.set_texture(0, 4, *fragment.levels[input_level].decoded[1][vert_pass + 2]);
				cmd.set_texture(0, 5, *fragment.levels[input_level].decoded[2][vert_pass + 0]);
				cmd.set_texture(0, 6, *fragment.levels[input_level].decoded[2][vert_pass + 2]);
			}

			uint32_t render_width = rp_info.color_attachments[0]->get_view_width();
			uint32_t render_height = rp_info.color_attachments[0]->get_view_height();

			// Set mirror point.
			// Work around broken Mali r38.1 compiler.
			// If it sees negative texture offsets it breaks the output for whatever reason (!?!?!?!).
			auto *input_view = fragment.levels[input_level].decoded[0][0].get();
			push.u_offset = 0.0f;
			push.v_offset = -2.0f / float(input_view->get_view_height());
			push.half_texel_offset_u = 0.5f / float(input_view->get_view_width());
			push.half_texel_offset_v = 0.5f / float(input_view->get_view_height());
			push.vp_scale = cmd.get_viewport().height;
			push.pivot_size = render_height;
			cmd.push_constants(&push, 0, sizeof(push));

			// Render top edge condition.
			cmd.set_specialization_constant(3, -1);
			cmd.set_scissor({{ 0, 0 }, { render_width, 8 }});
			cmd.draw(3);

			// Render normal path
			cmd.set_specialization_constant(3, 0);
			cmd.set_scissor({{ 0, 8 }, { render_width, render_height - 16 }});
			cmd.draw(3);

			// Render bottom edge condition
			cmd.set_specialization_constant(3, +1);
			cmd.set_scissor({{ 0, int(render_height) - 8 }, { render_width, 8 }});
			cmd.draw(3);

			cmd.end_render_pass();
		}

		cmd.begin_barrier_batch();
		for (auto &vert : fragment.levels[input_level].vert)
			for (auto &comp : vert)
				add_read_only(comp.get());
		cmd.end_barrier_batch();

		const bool rgb_final = rgb_target && output_level < 0;
		if (rgb_final)
		{
			rp_info.num_color_attachments = 1;
			rp_info.store_attachments = 0x1;
			rp_info.color_attachments[0] = views.planes[0];
			horiz_prog = request_fused_rgb_program();
			if (!horiz_prog)
				return false;
		}
		else if (has_chroma_output)
		{
			rp_info.num_color_attachments = 3;
			rp_info.store_attachments = 0x7;
		}
		else
		{
			rp_info.num_color_attachments = 1;
			rp_info.store_attachments = 0x1;
		}

		if (!rgb_final)
		{
			for (uint32_t comp = 0; comp < rp_info.num_color_attachments; comp++)
			{
				if (output_level < 0 || (output_level == 0 && chroma == ChromaSubsampling::Chroma420 && comp != 0))
					rp_info.color_attachments[comp] = views.planes[comp];
				else
					rp_info.color_attachments[comp] = &fragment.levels[output_level].horiz[comp]->get_view();
			}
		}

		cmd.begin_render_pass(rp_info);
		cmd.set_program(horiz_prog);
		cmd.set_opaque_sprite_state();
		cmd.set_specialization_constant_mask(0xf);
		cmd.set_specialization_constant(0, false);
		cmd.set_specialization_constant(1, output_level < 0);
		cmd.set_specialization_constant(2, output_level < 0 || (output_level == 0 && chroma == ChromaSubsampling::Chroma420));

		cmd.set_texture(0, 0, fragment.levels[input_level].vert[0][0]->get_view());
		cmd.set_texture(0, 1, fragment.levels[input_level].vert[1][0]->get_view());
		cmd.set_sampler(0, 2, *mirror_repeat_sampler);

		if (has_chroma_output)
		{
			cmd.set_texture(0, 3, fragment.levels[input_level].vert[0][1]->get_view());
			cmd.set_texture(0, 4, fragment.levels[input_level].vert[1][1]->get_view());
		}

		uint32_t aligned_render_width = aligned_width >> (output_level + 1);
		uint32_t aligned_render_height = aligned_height >> (output_level + 1);

		// Chroma output might be smaller than Y in output_level == 0 due to not using alignment.
		// This is reflected in the actual render area, which is equal to default viewport.
		auto render_width = uint32_t(cmd.get_viewport().width);
		auto render_height = uint32_t(cmd.get_viewport().height);

		// In case we're rendering to an output texture,
		// the render area might be smaller than we expect for purposes of alignment.
		// Use properly scaled viewport that we scissor away as needed.
		cmd.set_viewport({ 0, 0, float(aligned_render_width), float(aligned_render_height), 0, 1 });

		// Set mirror point.
		auto *input_view = &fragment.levels[input_level].vert[0][0]->get_view();
		push.u_offset = -2.0f / float(input_view->get_view_width());
		push.v_offset = 0.0f;
		push.half_texel_offset_u = 0.5f / float(input_view->get_view_width());
		push.half_texel_offset_v = 0.5f / float(input_view->get_view_height());
		push.vp_scale = cmd.get_viewport().width;
		push.pivot_size = aligned_render_width;
		cmd.push_constants(&push, 0, sizeof(push));

		// Render left edge condition.
		cmd.set_specialization_constant(3, -1);
		cmd.set_scissor({{ 0, 0 }, { 8, render_height }});
		cmd.draw(3);

		// Render normal condition
		cmd.set_specialization_constant(3, 0);
		cmd.set_scissor({{ 8, 0 }, { std::min<uint32_t>(render_width - 8, aligned_render_width - 16), render_height }});
		cmd.draw(3);

		uint32_t aligned_x = aligned_render_width - 8;
		if (aligned_x < render_width)
		{
			// Render right edge condition
			cmd.set_specialization_constant(3, +1);
			cmd.set_scissor({{ int(aligned_x), 0 }, { render_width - aligned_x, render_height }});
			cmd.draw(3);
		}

		cmd.end_render_pass();

		// If chroma is subsampled, we cannot render the fully padded region in one render pass due to
		// rules regarding renderArea. renderArea cannot exceed the smallest image in the render pass.
		// We cannot use subpasses either, so split the render pass, but that's mostly fine,
		// since renderArea is non-overlapping.
		if (output_level == 0 && chroma == ChromaSubsampling::Chroma420)
		{
			rp_info.num_color_attachments = 1;
			rp_info.store_attachments = 0x1;

			VkMemoryBarrier2 by_region = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
			by_region.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
			by_region.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
			by_region.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
			by_region.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
			VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
			dep.memoryBarrierCount = 1;
			dep.pMemoryBarriers = &by_region;
			dep.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

			// Need vertical fixup (very common for 1080p).
			if (rp_info.color_attachments[1]->get_view_height() < rp_info.color_attachments[0]->get_view_height())
			{
				// Insert a simple by_region barrier to ensure we follow Vulkan rules for RW access.
				cmd.barrier(dep);

				rp_info.render_area.extent.width = rp_info.color_attachments[0]->get_view_width();
				rp_info.render_area.extent.height =
						rp_info.color_attachments[0]->get_view_height() -
						rp_info.color_attachments[1]->get_view_height();
				rp_info.render_area.offset.x = 0;
				rp_info.render_area.offset.y = rp_info.color_attachments[1]->get_view_height();

				cmd.begin_render_pass(rp_info);
				cmd.set_program(frag_prog_luma);
				cmd.set_opaque_sprite_state();
				cmd.set_texture(0, 0, fragment.levels[input_level].vert[0][0]->get_view());
				cmd.set_texture(0, 1, fragment.levels[input_level].vert[1][0]->get_view());
				cmd.set_sampler(0, 2, *mirror_repeat_sampler);
				cmd.set_viewport({ 0, 0, float(aligned_render_width), float(aligned_render_height), 0, 1 });
				cmd.set_specialization_constant_mask(0x8);
				cmd.push_constants(&push, 0, sizeof(push));
				cmd.set_specialization_constant(3, 1); // Always consider edge handling.
				cmd.draw(3);
				cmd.end_render_pass();
			}

			// Need horizontal fixup (very rare).
			if (rp_info.color_attachments[1]->get_view_width() < rp_info.color_attachments[0]->get_view_width())
			{
				cmd.barrier(dep);

				rp_info.render_area.extent.width =
						rp_info.color_attachments[0]->get_view_width() -
						rp_info.color_attachments[1]->get_view_width();
				rp_info.render_area.extent.height = rp_info.color_attachments[0]->get_view_height();
				rp_info.render_area.offset.x = rp_info.color_attachments[1]->get_view_width();
				rp_info.render_area.offset.y = 0;

				cmd.begin_render_pass(rp_info);
				cmd.set_program(frag_prog_luma);
				cmd.set_opaque_sprite_state();
				cmd.set_texture(0, 0, fragment.levels[input_level].vert[0][0]->get_view());
				cmd.set_texture(0, 1, fragment.levels[input_level].vert[1][0]->get_view());
				cmd.set_sampler(0, 2, *mirror_repeat_sampler);
				cmd.set_viewport({ 0, 0, float(aligned_render_width), float(aligned_render_height), 0, 1 });
				cmd.set_specialization_constant_mask(0x8);
				cmd.push_constants(&push, 0, sizeof(push));
				cmd.set_specialization_constant(3, 1); // Always consider edge handling.
				cmd.draw(3);
				cmd.end_render_pass();
			}
		}

		if (output_level >= 0)
		{
			cmd.begin_barrier_batch();
			for (auto &comp: fragment.levels[output_level].horiz)
				add_read_only(comp.get());
			cmd.end_barrier_batch();
		}

		if (debug_labels)
			cmd.end_region();
	}

	if (record_timestamps)
	{
		auto end_idwt = cmd.write_timestamp(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
		device->register_time_interval("GPU", std::move(start_idwt), std::move(end_idwt), "iDWT fragment");
	}

	cmd.set_specialization_constant_mask(0);

	// Avoid WAR hazard for dequantization.
	cmd.barrier(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0);

	return true;
}

bool Decoder::Impl::idwt(CommandBuffer &cmd, const ViewBuffers &views, bool record_timestamps)
{
	cmd.set_program(shaders.idwt[Configuration::get().get_precision()]);
	cmd.enable_subgroup_size_control(false);

	QueryPoolHandle start_idwt;
	if (record_timestamps)
		start_idwt = cmd.write_timestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

	struct
	{
		ivec2 resolution;
		vec2 inv_resolution;
	} push = {};

	for (int input_level = DecompositionLevels - 1; input_level >= 0; input_level--)
	{
		// Transposed.
		push.resolution.x = component_layer_views[0][input_level]->get_view_height();
		push.resolution.y = component_layer_views[0][input_level]->get_view_width();
		push.inv_resolution.x = 1.0f / float(push.resolution.x);
		push.inv_resolution.y = 1.0f / float(push.resolution.y);
		cmd.push_constants(&push, 0, sizeof(push));
		cmd.set_specialization_constant_mask(3);
		cmd.set_specialization_constant(0, false);
		cmd.set_specialization_constant(1, 1.0f);

		if (input_level == 0)
		{
			cmd.set_specialization_constant(0, true);
			cmd.set_specialization_constant(1, views.range_scale);
			if (chroma == ChromaSubsampling::Chroma444)
			{
				for (int c = 0; c < NumComponents; c++)
				{
					if (debug_labels)
					{
						char label[64];
						snprintf(label, sizeof(label), "iDWT final, component %u", c);
						cmd.begin_region(label);
					}
					cmd.set_storage_texture(0, 1, *views.planes[c]);
					cmd.set_texture(0, 0, *component_layer_views[c][input_level], *mirror_repeat_sampler);
					cmd.dispatch((push.resolution.x + 15) / 16, (push.resolution.y + 15) / 16, 1);
					if (debug_labels)
						cmd.end_region();
				}
			}
			else
			{
				cmd.set_storage_texture(0, 1, *views.planes[0]);
				if (debug_labels)
					cmd.begin_region("iDWT final");
				cmd.set_texture(0, 0, *component_layer_views[0][input_level], *mirror_repeat_sampler);
				cmd.dispatch((push.resolution.x + 15) / 16, (push.resolution.y + 15) / 16, 1);
				if (debug_labels)
					cmd.end_region();
			}
		}
		else
		{
			for (int c = 0; c < NumComponents; c++)
			{
				cmd.set_texture(0, 0, *component_layer_views[c][input_level], *mirror_repeat_sampler);

				if (chroma == ChromaSubsampling::Chroma420 && c != 0 && input_level == 1)
				{
					cmd.set_storage_texture(0, 1, *views.planes[c]);
					cmd.set_specialization_constant(0, true);
					cmd.set_specialization_constant(1, views.range_scale);
				}
				else
					cmd.set_storage_texture(0, 1, *component_ll_views[c][input_level - 1]);

				if (debug_labels)
				{
					char label[64];
					snprintf(label, sizeof(label), "iDWT level %u, component %u", input_level - 1, c);
					cmd.begin_region(label);
				}
				cmd.dispatch((push.resolution.x + 15) / 16, (push.resolution.y + 15) / 16, 1);
				if (debug_labels)
					cmd.end_region();
			}
		}

		cmd.set_specialization_constant_mask(0);
		cmd.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	}

	if (record_timestamps)
	{
		auto end_idwt = cmd.write_timestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
		device->register_time_interval("GPU", std::move(start_idwt), std::move(end_idwt), "iDWT");
	}
	return true;
}

bool Decoder::Impl::has_pristine_bands(int bands, const uint32_t *active_block_mask, size_t word_count) const
{
	// Account for 4:2:0 where level0 will not have packets.
	// It's somewhat meaningless to ask for pristine bands all the way up to that point though.
	assert(bands < DecompositionLevels);

	// This analysis assumes that there are no "null" blocks present.
	// For the lowest frequency bands, that is vanishingly unlikely to happen,
	// and worst case we get a false positive rejection.
	// TODO: It's possible to improve this by sending the "active block mask"
	// as sideband data from encoder if need be.

	const auto block_is_missing = [&](uint32_t block_index)
	{
		if (dequant_offset_buffer_cpu[block_index] != UINT32_MAX)
			return false;

		uint32_t word_index = block_index / 32;

		if (!active_block_mask || word_index >= word_count)
			return true;

		// If the block wasn't expected to be active anyway, just pass it through.
		return ((active_block_mask[word_index] >> (block_index % 32)) & 1) != 0;
	};

	for (int band = 0; band < bands; band++)
	{
		for (auto &component : block_meta)
		{
			if (band == 0)
			{
				auto &meta = component[DecompositionLevels - 1][0];
				for (int i = 0; i < meta.block_count_32x32; i++)
					if (block_is_missing(meta.block_offset_32x32 + i))
						return false;
			}
			else
			{
				// If we can reconstruct the LH, HL, HH bands, we can generate the higher-resolution LL band.
				for (int high_freq_bands = 1; high_freq_bands < 4; high_freq_bands++)
				{
					auto &meta = component[DecompositionLevels - band][high_freq_bands];
					for (int i = 0; i < meta.block_count_32x32; i++)
						if (block_is_missing(meta.block_offset_32x32 + i))
							return false;
				}
			}
		}
	}

	return true;
}

bool Decoder::Impl::decode_is_ready(bool allow_partial_frame, int pristine_bands, float received_ratio,
                                    const uint32_t *active_block_mask, size_t word_count) const
{
	if (decoded_frame_for_current_sequence)
		return false;

	if (last_seq == UINT32_MAX)
		return false;

	if (decoded_blocks < total_blocks_in_sequence)
	{
		if (!allow_partial_frame)
			return false;

		if (!has_pristine_bands(pristine_bands, active_block_mask, word_count))
			return false;
		if (float(decoded_blocks) <= float(total_blocks_in_sequence) * received_ratio)
			return false;
	}

	return true;
}

bool Decoder::Impl::decode_is_ready(bool allow_partial_frame) const
{
	// At the very least, we want some LL bands to be received properly,
	// otherwise we get extreme artifacts.
	return decode_is_ready(allow_partial_frame, 2, 0.9f, nullptr, 0);
}

bool Decoder::Impl::decode(CommandBuffer &cmd, const ViewBuffers &views, bool record_timestamps, bool allow_direct_upload)
{
	if (debug_labels)
		cmd.begin_region("Decode uploads");
	bool direct_payload = false;
	bool direct_meta = false;
	{
		direct_payload = upload_payload(cmd, allow_direct_upload);

		const VkDeviceSize offset_bytes = dequant_offset_buffer_cpu.size() * sizeof(dequant_offset_buffer_cpu.front());
		if (allow_direct_upload)
		{
			if (void *mapped = device->map_host_buffer(*dequant_offset_buffer, MEMORY_ACCESS_WRITE_BIT, 0, offset_bytes))
			{
				memcpy(mapped, dequant_offset_buffer_cpu.data(), offset_bytes);
				device->unmap_host_buffer(*dequant_offset_buffer, MEMORY_ACCESS_WRITE_BIT, 0, offset_bytes);
				direct_meta = true;
			}
		}
		if (!direct_meta)
		{
			memcpy(cmd.update_buffer(*dequant_offset_buffer, 0, offset_bytes),
			       dequant_offset_buffer_cpu.data(), offset_bytes);
		}

		if (!logged_direct_upload && allow_direct_upload)
		{
			logged_direct_upload = true;
			pyro_log("direct host upload: payload=%d meta=%d", direct_payload ? 1 : 0, direct_meta ? 1 : 0);
		}
		last_direct_upload = direct_payload && direct_meta;

		if (!direct_payload || !direct_meta)
		{
			cmd.barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			            use_readonly_texel_buffer ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
		}
	}
	if (debug_labels)
		cmd.end_region();

	if (!dequant(cmd, record_timestamps))
		return false;

	if (!direct_payload || !direct_meta)
		cmd.barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);

	if (fragment_path)
	{
		if (!idwt_fragment(cmd, views, record_timestamps))
			return false;
	}
	else
	{
		if (!idwt(cmd, views, record_timestamps))
			return false;
	}

	decoded_frame_for_current_sequence = true;
	return true;
}

void Decoder::Impl::clear()
{
	std::fill(dequant_offset_buffer_cpu.begin(), dequant_offset_buffer_cpu.end(), UINT32_MAX);
	decoded_blocks = 0;
	last_seq = UINT32_MAX;
	decoded_frame_for_current_sequence = false;
	total_blocks_in_sequence = block_count_32x32;
	payload_data_cpu.clear();
}

bool Decoder::device_prefers_fragment_path(Vulkan::Device &device)
{
	switch (device.get_device_features().driver_id)
	{
	// QCOM hardware struggles with compute in general and prefers fragment.
	// Turnip seems to like compute path just fine though ...
	case VK_DRIVER_ID_QUALCOMM_PROPRIETARY:
		return true;

	// Mali heavily favors texture sampling over LS heavy content.
	case VK_DRIVER_ID_ARM_PROPRIETARY:
	case VK_DRIVER_ID_MESA_PANVK:
		return true;

	default:
		return false;
	}
}

namespace
{
void pyro_log(const char *fmt, ...)
{
	char buffer[384];
	va_list args;
	va_start(args, fmt);
	std::vsnprintf(buffer, sizeof(buffer), fmt, args);
	va_end(args);
#ifdef __ANDROID__
	__android_log_print(ANDROID_LOG_INFO, "alvr", "PyroWave %s", buffer);
#else
	LOGI("%s\n", buffer);
#endif
}

struct LinearProbe
{
	bool ok = false;
	VkDeviceSize size = 0;
	VkDeviceSize alignment = 1;
	uint32_t memory_type_bits = 0;
	VkDeviceSize row_pitch = 0;
};

// Unbound linear image. The dequant shader addresses texels, so a padded row pitch is fine,
// but the alias allocation has to be at least this large and this memory type.
LinearProbe probe_linear_image(Device *device, VkFormat format, uint32_t width)
{
	LinearProbe probe;
	const auto &table = device->get_device_table();
	VkImageCreateInfo image = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	image.imageType = VK_IMAGE_TYPE_2D;
	image.format = format;
	image.extent = { width, 1024, 1 };
	image.mipLevels = 1;
	image.arrayLayers = 1;
	image.samples = VK_SAMPLE_COUNT_1_BIT;
	image.tiling = VK_IMAGE_TILING_LINEAR;
	image.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
	image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	image.initialLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;

	VkImage handle = VK_NULL_HANDLE;
	if (table.vkCreateImage(device->get_device(), &image, nullptr, &handle) != VK_SUCCESS || !handle)
		return probe;

	VkMemoryRequirements requirements = {};
	table.vkGetImageMemoryRequirements(device->get_device(), handle, &requirements);
	VkImageSubresource subresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
	VkSubresourceLayout layout = {};
	table.vkGetImageSubresourceLayout(device->get_device(), handle, &subresource, &layout);
	table.vkDestroyImage(device->get_device(), handle, nullptr);

	probe.ok = requirements.size > 0 && requirements.memoryTypeBits != 0;
	probe.size = requirements.size;
	probe.alignment = requirements.alignment ? requirements.alignment : 1;
	probe.memory_type_bits = requirements.memoryTypeBits;
	probe.row_pitch = layout.rowPitch;
	return probe;
}
}

void Decoder::Impl::check_linear_texture_support()
{
	const auto &limits = device->get_gpu_properties().limits;
	const auto &features = device->get_device_features();
	pyro_log("dequant caps texel %u, 8bit storage %d, vendor 0x%x, driver %d, texel path %d",
	         limits.maxTexelBufferElements,
	         features.vk12_features.storageBuffer8BitAccess ? 1 : 0,
	         device->get_gpu_properties().vendorID,
	         int(features.driver_id),
	         use_readonly_texel_buffer ? 1 : 0);

	if (!use_readonly_texel_buffer)
	{
		pyro_log("dequant storage 0 ssbo");
		return;
	}

	// Texel buffers hit a slow load/store path on mobile. Sample a linear 2D image instead when the
	// payload buffer can alias one. The shader's packed coordinates assume these widths.
	const struct
	{
		VkFormat fmt;
		uint32_t width;
		ImageHandle *out_handle;
	} reqs[] = {
		{ VK_FORMAT_R8_UINT, 4096, &payload_r8_image },
		{ VK_FORMAT_R16_UINT, 2048, &payload_r16_image },
		{ VK_FORMAT_R32_UINT, 1024, &payload_r32_image }
	};

	VkDeviceSize bytes = 4ull * 1024ull * 1024ull;
	VkDeviceSize alignment = 64 * 1024;
	uint32_t type_bits = UINT32_MAX;
	VkDeviceSize pitches[3] = {};

	for (int index = 0; index < 3; ++index)
	{
		auto &req = reqs[index];
		VkImageFormatProperties2 props2 = { VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2 };
		if (!device->get_image_format_properties(req.fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
		                                        VK_IMAGE_USAGE_SAMPLED_BIT, 0,
		                                        nullptr, &props2))
		{
			pyro_log("dequant storage 1 texel (format %u linear sampled unsupported)", unsigned(req.fmt));
			return;
		}
		if (props2.imageFormatProperties.maxExtent.width < req.width ||
		    props2.imageFormatProperties.maxExtent.height < 1024)
		{
			pyro_log("dequant storage 1 texel (format %u linear max %u x %u)",
			         unsigned(req.fmt),
			         props2.imageFormatProperties.maxExtent.width,
			         props2.imageFormatProperties.maxExtent.height);
			return;
		}

		LinearProbe probe = probe_linear_image(device, req.fmt, req.width);
		if (!probe.ok)
		{
			pyro_log("dequant storage 1 texel (format %u linear image create failed)", unsigned(req.fmt));
			return;
		}
		bytes = std::max(bytes, probe.size);
		alignment = std::max(alignment, probe.alignment);
		type_bits &= probe.memory_type_bits;
		pitches[index] = probe.row_pitch;
	}

	if (type_bits == 0)
	{
		pyro_log("dequant storage 1 texel (no shared linear memory type)");
		return;
	}

	BufferCreateInfo bufinfo;
	bufinfo.size = bytes;
	bufinfo.usage =
			VK_BUFFER_USAGE_TRANSFER_DST_BIT |
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
			VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT;
	bufinfo.domain = BufferDomain::LinkedDeviceHostPreferDevice;
	bufinfo.allocation_requirements.alignment = alignment;
	bufinfo.allocation_requirements.size = bytes;
	bufinfo.allocation_requirements.memoryTypeBits = type_bits;
	payload_data = device->create_buffer(bufinfo);
	if (!payload_data)
	{
		pyro_log("dequant storage 1 texel (payload buffer failed, types 0x%x size %llu)",
		         type_bits, static_cast<unsigned long long>(bytes));
		return;
	}
	device->set_name(*payload_data, "payload-data");

	const auto *alias = &payload_data->get_allocation();
	for (auto &req : reqs)
	{
		auto info = ImageCreateInfo::immutable_2d_image(req.width, 1024, req.fmt);
		info.domain = ImageDomain::LinearHost;
		info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
		info.num_memory_aliases = 1;
		info.layout = ImageLayout::General;
		info.memory_aliases = &alias;
		*req.out_handle = device->create_image(info);
	}

	if (payload_r8_image && payload_r16_image && payload_r32_image)
	{
		pyro_log("dequant storage 2 linear, buffer %llu, pitches %llu %llu %llu, types 0x%x",
		         static_cast<unsigned long long>(bytes),
		         static_cast<unsigned long long>(pitches[0]),
		         static_cast<unsigned long long>(pitches[1]),
		         static_cast<unsigned long long>(pitches[2]),
		         type_bits);
		return;
	}

	payload_r8_image.reset();
	payload_r16_image.reset();
	payload_r32_image.reset();

	BufferViewCreateInfo view_info = {};
	view_info.buffer = payload_data.get();
	view_info.range = VK_WHOLE_SIZE;
	view_info.format = VK_FORMAT_R8_UINT;
	payload_u8_view = device->create_buffer_view(view_info);
	view_info.format = VK_FORMAT_R16_UINT;
	payload_u16_view = device->create_buffer_view(view_info);
	view_info.format = VK_FORMAT_R32_UINT;
	payload_u32_view = device->create_buffer_view(view_info);
	pyro_log("dequant storage 1 texel (linear alias failed, buffer %llu types 0x%x)",
	         static_cast<unsigned long long>(bytes), type_bits);
}

bool Decoder::init(Vulkan::Device *device, int width, int height, ChromaSubsampling chroma_, bool fragment_path_)
{
	auto ops = device->get_device_features().vk11_props.subgroupSupportedOperations;
	constexpr VkSubgroupFeatureFlags required_features =
			VK_SUBGROUP_FEATURE_VOTE_BIT |
			VK_SUBGROUP_FEATURE_BALLOT_BIT |
			VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
			VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
			VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
			VK_SUBGROUP_FEATURE_BASIC_BIT;

	if ((ops & required_features) != required_features)
	{
		LOGE("There are missing subgroup features. Device supports #%x, but requires #%x.\n",
		     ops, required_features);
		return false;
	}

	// The decoder is more lenient.
	if (!device->supports_subgroup_size_log2(true, 2, 7))
	{
		LOGE("Device doesn't support basic subgroup size control.\n");
		return false;
	}

	if (!impl->init(device, width, height, chroma_, fragment_path_))
	{
		LOGE("Failed to initialize.\n");
		return false;
	}

	if (!device->get_device_features().vk12_features.storageBuffer8BitAccess &&
	    !impl->use_readonly_texel_buffer)
	{
		LOGE("Device doesn't support 8-bit storage or large texel buffers.\n");
		return false;
	}

	impl->debug_labels =
			device->get_device_features().supports_debug_utils &&
			!device->get_workarounds().broken_debug_labels;

	impl->check_linear_texture_support();

	clear();
	return true;
}

void Decoder::clear()
{
	impl->clear();
}

bool Decoder::push_packet(const void *data, size_t size)
{
	return impl->push_packet(data, size);
}

bool Decoder::Impl::upload_host_only(uint64_t &out_generation)
{
	if (!last_direct_upload || need_image_transition || !payload_data || !dequant_offset_buffer)
		return false;

	const VkDeviceSize required_size = payload_data_cpu.size() * sizeof(uint32_t);
	const VkDeviceSize required_size_padded = required_size + 16;
	if (required_size_padded > payload_data->get_create_info().size)
		return false;

	if (!payload_data_cpu.empty())
	{
		void *mapped = device->map_host_buffer(*payload_data, MEMORY_ACCESS_WRITE_BIT, 0, required_size);
		if (!mapped)
			return false;
		memcpy(mapped, payload_data_cpu.data(), required_size);
		device->unmap_host_buffer(*payload_data, MEMORY_ACCESS_WRITE_BIT, 0, required_size);
	}

	const VkDeviceSize offset_bytes = dequant_offset_buffer_cpu.size() * sizeof(dequant_offset_buffer_cpu.front());
	if (offset_bytes > 0)
	{
		void *mapped = device->map_host_buffer(*dequant_offset_buffer, MEMORY_ACCESS_WRITE_BIT, 0, offset_bytes);
		if (!mapped)
			return false;
		memcpy(mapped, dequant_offset_buffer_cpu.data(), offset_bytes);
		device->unmap_host_buffer(*dequant_offset_buffer, MEMORY_ACCESS_WRITE_BIT, 0, offset_bytes);
	}

	decoded_frame_for_current_sequence = true;
	out_generation = payload_generation;
	return true;
}

bool Decoder::decode(Vulkan::CommandBuffer &cmd, const ViewBuffers &views,
                     bool record_timestamps, bool allow_direct_upload)
{
	return impl->decode(cmd, views, record_timestamps, allow_direct_upload);
}

bool Decoder::upload_host_only(uint64_t &out_generation)
{
	return impl->upload_host_only(out_generation);
}

uint64_t Decoder::get_payload_generation() const
{
	return impl->payload_generation;
}

bool Decoder::last_decode_was_direct_upload() const
{
	return impl->last_direct_upload;
}

bool Decoder::decode_is_ready(bool allow_partial_frame) const
{
	return impl->decode_is_ready(allow_partial_frame);
}

bool Decoder::decode_is_ready(bool allow_partial_frame, int num_pristine_bands, float minimum_packet_ratio,
                              const uint32_t *active_block_mask, size_t word_count) const
{
	return impl->decode_is_ready(allow_partial_frame, num_pristine_bands, minimum_packet_ratio, active_block_mask, word_count);
}
}
