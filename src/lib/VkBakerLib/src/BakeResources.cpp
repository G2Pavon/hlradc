#include "BakeResources.h"

#include "CommandRecording.h"

#include <cascade/CascadeTwin.h>
#include <cascade/ShadingRecord.h>
#include <baker/BvhUpload.h>
#include <baker/RecordCacheSelection.h>
#include <baker/Transfer.h>
#include <scene/GpuPacking.h>

#include <algorithm>
#include <array>
#include <string>

namespace hlradc::baker {
namespace {

/// Shading records' cell table (binding 17): per scene luxel of a lightmapped face, its face (bits 0-16) and its
/// column and row in the face (bits 17-21, 22-26), so a replay finds a record's cell without a division. Empty
/// when the scene does not fit (cascade::shading_records_fit).
std::vector<std::uint32_t> pack_record_luxels(const scene::BakeScene& scene) {
    if (!cascade::shading_records_fit(scene)) return {};
    std::vector<std::uint32_t> cells(std::max<std::size_t>(scene.luxels.size(), 1), 0);
    for (std::uint32_t f = 0; f < scene.faces.size(); ++f) {
        const scene::SceneFace& s = scene.faces[f];
        if (!s.has_lightmap()) continue;
        for (std::int32_t y = 0; y < s.height; ++y) {
            for (std::int32_t x = 0; x < s.width; ++x) {
                const std::size_t i = s.first_luxel + static_cast<std::size_t>(y * s.width + x);
                if (i < cells.size()) cells[i] = f | (static_cast<std::uint32_t>(x) << cascade::kShadingCellFaceBits) |
                                            (static_cast<std::uint32_t>(y) << (cascade::kShadingCellFaceBits + cascade::kShadingCellAxisBits));
            }
        }
    }
    return cells;
}

/// Bytes of the merged radiance buffer of each level parity (M14 phase 1.1): level n >= 1 writes
/// its pre-averaged output into the buffer of parity n % 2 and level n - 1 reads it there; only two
/// adjacent levels are live at once, so one buffer per parity, sized by its largest level, holds them.
std::array<std::uint64_t, 2> merged_parity_bytes(const cascade::CascadeLayout& layout) {
    std::array<std::uint64_t, 2> bytes{0, 0};
    for (std::uint32_t n = 1; n < layout.levels.size(); ++n) {
        bytes[n % 2] = std::max<std::uint64_t>(bytes[n % 2], static_cast<std::uint64_t>(layout.levels[n].size()) *
                                                                  cascade::merge_outputs_per_probe(n) * sizeof(scene::GpuIrradiance));
    }
    return bytes;
}

}  // namespace

namespace {

/// A device storage buffer of `bytes` (at least 16), checked against the per-buffer limit before allocation.
std::expected<Buffer, scene::BakeError> storage_buffer(const VulkanContext& ctx, std::uint64_t bytes, const std::string& what) {
    if (auto fits = check_storage_buffer_size(ctx, bytes, what); !fits) return std::unexpected(to_bake_error(fits.error()));
    auto b = Buffer::create(ctx, std::max<std::uint64_t>(bytes, 16), BufferKind::DeviceStorage);
    if (!b) return std::unexpected(to_bake_error(b.error()));
    return std::move(*b);
}

/// The record cache (VkBakerSettings::record_cache_bytes): per level its records' buffer, or none.
struct HitCache {
    std::vector<std::optional<Buffer>> records;
    bool packed{false};  ///< Records in 24 bits (primitive_records_packable).
};

/// The levels that save the most tracing within the budget (RecordCacheSelection.h; all of them when they fit),
/// allocated top-down; a level whose allocation fails is traced every bounce. Optional: after every required buffer.
HitCache allocate_hit_cache(const VulkanContext& ctx, const CascadeUpload& cascade_up, const bvh::Bvh& bvh, const VkBakerSettings& settings,
                            bool shading_records, VkBakeStats& stats) {
    const std::uint32_t levels = cascade_up.levels();
    HitCache cache;
    cache.records.resize(levels);
    cache.packed = !shading_records && settings.primitive_record_packing && cascade_up.record_offsets_grouped &&
                   primitive_records_packable(bvh.triangles.size(), {});
    if (settings.bounces == 0 || settings.record_cache_bytes == 0) return cache;
    const std::uint64_t budget = std::min(settings.record_cache_bytes, largest_device_local_heap(ctx) / 4);
    std::vector<CacheLevelCost> candidates(levels);
    for (std::uint32_t n = 0; n < levels; ++n) {
        const std::uint64_t records = cascade_up.level_records[n];
        const std::uint64_t unbounded = cascade_up.level_unbounded_records[n];
        candidates[n] = {hit_record_bytes(records, cache.packed), records - unbounded, unbounded,
                         records > 0 && records <= 0xFFFFFFFFull &&
                             check_storage_buffer_size(ctx, hit_record_bytes(records, cache.packed), "").has_value()};
    }
    const std::vector<bool> chosen = choose_cached_levels(candidates, budget);
    for (std::uint32_t n = levels; n-- > 0;) {
        if (!chosen[n]) continue;
        const std::uint64_t bytes = candidates[n].bytes;
        auto b = Buffer::create(ctx, bytes, BufferKind::DeviceStorage);
        if (!b) continue;  // e.g. out of device memory: this level is traced every bounce instead
        cache.records[n] = std::move(*b);
        ++stats.cached_levels;
        stats.record_cache_bytes += bytes;
    }
    stats.primitive_records_packed = cache.packed && stats.cached_levels > 0;
    return cache;
}

/// Unread upper outputs skipped (speed plan S2): per level >= 1 its read list and read mask, the mask's readback
/// and the list's upload. On only when the record pass writes every level's records (it finds the outputs that are
/// read); otherwise, or when a buffer does not fit, off (`on` false, no buffers).
struct ReadBuffers {
    bool on{false};
    std::vector<std::optional<Buffer>> read_list, read_mask;
    std::optional<Buffer> readback, list_upload;
};

ReadBuffers allocate_read_buffers(const VulkanContext& ctx, const cascade::CascadeLayout& layout, const VkBakerSettings& settings,
                            const VkBakeStats& stats) {
    const auto levels = static_cast<std::uint32_t>(layout.levels.size());
    ReadBuffers r;
    r.read_list.resize(levels);
    r.read_mask.resize(levels);
    if (!(settings.skip_unread_outputs && settings.record_pass && levels >= 2 && stats.cached_levels == levels)) return r;
    r.on = true;
    std::uint64_t mask_bytes = 16, list_bytes = 16;
    for (std::uint32_t n = 1; n < levels && r.on; ++n) {
        const std::uint64_t outputs = static_cast<std::uint64_t>(layout.levels[n].size()) * cascade::merge_outputs_per_probe(n);
        const std::uint64_t lb = std::max<std::uint64_t>(outputs * sizeof(std::uint32_t), 16);
        const std::uint64_t mb = std::max<std::uint64_t>((outputs + 31) / 32 * sizeof(std::uint32_t), 16);
        mask_bytes = std::max(mask_bytes, mb);
        list_bytes = std::max(list_bytes, lb);
        auto l = storage_buffer(ctx, lb, "the output list of cascade level " + std::to_string(n));
        auto m = storage_buffer(ctx, mb, "the read mask of cascade level " + std::to_string(n));
        if (!l || !m) {
            r.on = false;
            break;
        }
        r.read_list[n] = std::move(*l);
        r.read_mask[n] = std::move(*m);
    }
    if (r.on) {
        auto rb = Buffer::create(ctx, mask_bytes, BufferKind::Readback);
        auto up = Buffer::create(ctx, list_bytes, BufferKind::Upload);
        if (rb && up) {
            r.readback = std::move(*rb);
            r.list_upload = std::move(*up);
        } else {
            r.on = false;
        }
    }
    if (!r.on) {
        r.read_list.clear();
        r.read_list.resize(levels);
        r.read_mask.clear();
        r.read_mask.resize(levels);
    }
    return r;
}

/// Memory by kind (VkBakeStats; allocation sizes) and the levels' segment counts.
void note_bake_memory(const BakeBuffers& b, VkBakeStats& stats) {
    const std::uint32_t levels = b.cascade.levels();
    stats.level_segments = b.cascade.level_records;
    stats.level_unbounded_segments = b.cascade.level_unbounded_records;
    stats.level_cached.assign(levels, false);
    for (std::uint32_t n = 0; n < levels; ++n) stats.level_cached[n] = b.segment_records[n].has_value();
    stats.upload_bytes = b.nodes.buffer.size() + b.triangles.buffer.size() + b.luxels.buffer.size() + b.lights.buffer.size() +
                         b.probe_of_sample.buffer.size() + b.shading.buffer.size() + b.emitters.emitters.buffer.size() +
                         b.emitters.vertices.buffer.size() + b.emitters.points.buffer.size() + b.emitters.sample_sets.buffer.size() +
                         b.emitters.set_offsets.buffer.size() + b.emitters.set_members.buffer.size();
    for (const std::optional<StorageBuffer>* up : {&b.cascade.occluder_face, &b.cascade.faces, &b.cascade.charts,
                                                   &b.cascade.probes, &b.cascade.centers, &b.cascade.sub_rays,
                                                   &b.cascade.record_offsets, &b.cascade.level0_weights}) {
        if (*up) stats.upload_bytes += (*up)->buffer.size();
    }
    stats.sample_bytes = b.direct.size() + b.source.size() + b.composed.size() + b.indirect.size();
    stats.merged_bytes.clear();
    for (const Buffer& m : b.merged) stats.merged_bytes.push_back(m.size());
    stats.readback_bytes = b.readback.size() + b.stats_readback.size();
    for (std::uint32_t n = 0; n < levels; ++n) {
        if (b.read_list[n]) stats.upload_bytes += b.read_list[n]->size() + b.read_mask[n]->size();
    }
    if (b.read_mask_readback) stats.readback_bytes += b.read_mask_readback->size() + b.list_upload->size();
}

}  // namespace

std::expected<BakeBuffers, scene::BakeError> allocate_gi_buffers(const VulkanContext& ctx, const scene::BakeScene& scene,
                                                               const cascade::CascadeLayout& layout, const bvh::Bvh& bvh,
                                                               const VkBakerSettings& settings, VkBakeStats& stats) {
    const auto fail = [](const VulkanError& e) { return std::unexpected(to_bake_error(e)); };
    const auto levels = static_cast<std::uint32_t>(layout.levels.size());
    const std::size_t cell_count = layout.levels[0].size();
    const std::uint64_t luxel_bytes = static_cast<std::uint64_t>(scene.luxels.size()) * sizeof(scene::GpuIrradiance);

    // The scene's uploads.
    auto nodes = upload_bvh_nodes(ctx, bvh);
    if (!nodes) return fail(nodes.error());
    auto triangles = upload_array<bvh::GpuTriangle>(ctx, bvh.triangles, "the BVH triangles");
    if (!triangles) return fail(triangles.error());
    auto luxels = upload_array<scene::GpuLuxel>(ctx, scene::pack_luxels(scene.luxels), "the luxels");
    if (!luxels) return fail(luxels.error());
    auto lights = upload_array<scene::GpuLight>(ctx, scene::pack_lights(scene.lights), "the lights");
    if (!lights) return fail(lights.error());
    auto cells = upload_array<std::uint32_t>(ctx, layout.probe_of_sample, "the sample-to-probe map");
    if (!cells) return fail(cells.error());
    auto emitters = upload_direct_emitters(ctx, scene, scene.luxels);
    if (!emitters) return fail(emitters.error());
    auto shading = upload_array<scene::GpuShadingNormal>(ctx, scene::pack_shading_normals(scene.luxels), "the shading normals");
    if (!shading) return fail(shading.error());
    auto cascade_up = upload_cascade(ctx, scene, layout, static_cast<std::uint32_t>(bvh.nodes.size()));
    if (!cascade_up) return fail(cascade_up.error());
    // Shading records (milestone 25 C2): their cell table, or a placeholder when off or when the scene does not fit.
    std::vector<std::uint32_t> record_luxels = settings.shading_records ? pack_record_luxels(scene) : std::vector<std::uint32_t>{};
    const bool shading_records = !record_luxels.empty();
    if (record_luxels.empty()) record_luxels.assign(1, 0);
    auto luxel_cells_up = upload_array<std::uint32_t>(ctx, record_luxels, "the record luxels");
    if (!luxel_cells_up) return fail(luxel_cells_up.error());

    // Per sample and per cell, then the merged radiance by level parity (merged_parity_bytes).
    auto direct = storage_buffer(ctx, luxel_bytes, "the direct irradiance");
    if (!direct) return std::unexpected(direct.error());
    auto source = storage_buffer(ctx, luxel_bytes, "the bounce source");
    if (!source) return std::unexpected(source.error());
    auto output = storage_buffer(ctx, luxel_bytes, "the output");
    if (!output) return std::unexpected(output.error());
    auto indirect = storage_buffer(ctx, static_cast<std::uint64_t>(cell_count) * sizeof(scene::GpuIrradiance), "the cell irradiance");
    if (!indirect) return std::unexpected(indirect.error());
    auto dummy_read = storage_buffer(ctx, 16, "a placeholder");
    if (!dummy_read) return std::unexpected(dummy_read.error());
    auto dummy_write = storage_buffer(ctx, 16, "a placeholder");
    if (!dummy_write) return std::unexpected(dummy_write.error());
    auto dummy_mask = storage_buffer(ctx, 16, "a placeholder");
    if (!dummy_mask) return std::unexpected(dummy_mask.error());
    std::vector<Buffer> merged;
    if (levels >= 2) {
        const auto bytes = merged_parity_bytes(layout);
        for (std::uint32_t parity = 0; parity < 2; ++parity) {
            auto b = storage_buffer(ctx, bytes[parity], std::string("the merged radiance of the ") + (parity == 0 ? "even" : "odd") +
                                                             " cascade levels");
            if (!b) return std::unexpected(b.error());
            merged.push_back(std::move(*b));
        }
    }
    HitCache cache = allocate_hit_cache(ctx, *cascade_up, bvh, settings, shading_records, stats);
    ReadBuffers read_buffers = allocate_read_buffers(ctx, layout, settings, stats);
    auto readback = Buffer::create(ctx, luxel_bytes, BufferKind::Readback);
    if (!readback) return fail(readback.error());
    const std::uint64_t cell_bytes = std::max<std::uint64_t>(static_cast<std::uint64_t>(cell_count) * 16u, 16u);
    auto stats_readback = Buffer::create(ctx, cell_bytes, BufferKind::Readback);
    if (!stats_readback) return fail(stats_readback.error());

    BakeBuffers b{std::move(*nodes),       std::move(*triangles),     std::move(*luxels),      std::move(*lights),
                std::move(*cells),       std::move(*emitters),      std::move(*shading),    std::move(*cascade_up),
                std::move(*direct),      std::move(*source),
                std::move(*output),      std::move(*indirect),      std::move(*dummy_read),  std::move(*dummy_write), std::move(*dummy_mask),
                std::move(merged),       std::move(cache.records), cache.packed,           shading_records,
                std::move(*luxel_cells_up),
                read_buffers.on,                std::move(read_buffers.read_list), std::move(read_buffers.read_mask), std::move(read_buffers.readback),
                std::move(read_buffers.list_upload), std::move(*readback),  std::move(*stats_readback),
                luxel_bytes,             cell_bytes,                cell_count};
    note_bake_memory(b, stats);
    return b;
}

std::array<BufferBinding, kCascadeBindingCount> level_bindings(const BakeBuffers& b, std::uint32_t n, VkBuffer output) {
    const CascadeUpload& up = b.cascade;
    const std::uint32_t levels = up.levels();
    const VkBuffer upper = n + 1 < levels ? b.merged[(n + 1) % 2].handle() : b.dummy_read.handle();
    const VkBuffer out = output != VK_NULL_HANDLE ? output : n == 0 ? b.indirect.handle() : b.merged[n % 2].handle();
    return {BufferBinding{b.nodes.buffer.handle(), 0, VK_WHOLE_SIZE},  {b.triangles.buffer.handle(), 0, VK_WHOLE_SIZE},
            {up.occluder_face->buffer.handle(), 0, VK_WHOLE_SIZE}, {up.faces->buffer.handle(), 0, VK_WHOLE_SIZE},
            {b.source.handle(), 0, VK_WHOLE_SIZE},                 {up.charts->buffer.handle(), 0, VK_WHOLE_SIZE},
            {up.probes->buffer.handle(), 0, VK_WHOLE_SIZE},         {up.centers->buffer.handle(), 0, VK_WHOLE_SIZE},
            {up.sub_rays->buffer.handle(), 0, VK_WHOLE_SIZE},       {b.dummy_write.handle(), 0, VK_WHOLE_SIZE},
            {upper, 0, VK_WHOLE_SIZE},                              {out, 0, VK_WHOLE_SIZE},
            {b.segment_records[n] ? b.segment_records[n]->handle() : b.dummy_write.handle(), 0, VK_WHOLE_SIZE},
            {up.record_offsets->buffer.handle(), 0, VK_WHOLE_SIZE}, {up.level0_weights->buffer.handle(), 0, VK_WHOLE_SIZE},
            {b.read_list[n] ? b.read_list[n]->handle() : b.dummy_read.handle(), 0, VK_WHOLE_SIZE},
            {n + 1 < levels && b.read_mask[n + 1] ? b.read_mask[n + 1]->handle() : b.dummy_mask.handle(), 0, VK_WHOLE_SIZE},
            {b.record_luxels.buffer.handle(), 0, VK_WHOLE_SIZE}};
}

std::expected<BakeDescriptorSets, scene::BakeError> allocate_gi_sets(const VulkanContext& ctx, const BakeBuffers& b,
                                                                   const KernelPipelines& direct, const KernelPipelines& cascade,
                                                                   const KernelPipelines& compose) {
    const auto fail = [](const VulkanError& e) { return std::unexpected(to_bake_error(e)); };
    const std::uint32_t levels = b.cascade.levels();
    auto direct_pool = DescriptorPool::create(ctx, 1, direct.kernel().binding_count);
    if (!direct_pool) return fail(direct_pool.error());
    auto cascade_pool = DescriptorPool::create(ctx, levels, levels * cascade.kernel().binding_count);
    if (!cascade_pool) return fail(cascade_pool.error());
    auto compose_pool = DescriptorPool::create(ctx, 2, 2 * compose.kernel().binding_count);
    if (!compose_pool) return fail(compose_pool.error());

    const auto bindings_of_direct = direct_bindings(b.nodes.buffer.handle(), b.triangles.buffer.handle(), b.luxels.buffer.handle(),
                                                    b.lights.buffer.handle(), b.direct.handle(), b.emitters, b.shading.buffer.handle());
    auto direct_set = direct_pool->allocate(direct.set_layout(), bindings_of_direct);
    if (!direct_set) return fail(direct_set.error());

    std::vector<VkDescriptorSet> level_sets;
    for (std::uint32_t n = 0; n < levels; ++n) {
        const auto bindings = level_bindings(b, n);
        auto set = cascade_pool->allocate(cascade.set_layout(), bindings);
        if (!set) return fail(set.error());
        level_sets.push_back(*set);
    }
    const auto compose_into = [&](VkBuffer target) -> VulkanExpected<VkDescriptorSet> {
        const BufferBinding bindings[] = {{b.direct.handle(), 0, VK_WHOLE_SIZE},
                                          {b.indirect.handle(), 0, VK_WHOLE_SIZE},
                                          {b.probe_of_sample.buffer.handle(), 0, VK_WHOLE_SIZE},
                                          {target, 0, VK_WHOLE_SIZE}};
        return compose_pool->allocate(compose.set_layout(), bindings);
    };
    auto compose_source = compose_into(b.source.handle());
    if (!compose_source) return fail(compose_source.error());
    auto compose_output = compose_into(b.composed.handle());
    if (!compose_output) return fail(compose_output.error());

    return BakeDescriptorSets{std::move(*direct_pool), std::move(*cascade_pool), std::move(*compose_pool), *direct_set,
                            std::move(level_sets),   *compose_source,          *compose_output};
}

std::uint64_t gi_batch_bytes(const BakeBuffers& b, const cascade::CascadeLayout& layout, std::uint32_t styles) {
    std::uint64_t per_style = 2 * b.luxel_bytes + b.cell_bytes;  // direct, source, cell irradiance
    if (b.cascade.levels() >= 2) {
        const auto merged = merged_parity_bytes(layout);
        per_style += merged[0] + merged[1];
    }
    return per_style * styles;
}

std::expected<BatchBuffers, scene::BakeError> allocate_gi_batch(const VulkanContext& ctx, const BakeBuffers& b,
                                                           const cascade::CascadeLayout& layout, std::uint32_t styles,
                                                           const KernelPipelines& cascade, const KernelPipelines& compose,
                                                           const KernelPipelines& interleave) {
    const auto fail = [](const VulkanError& e) { return std::unexpected(to_bake_error(e)); };
    const auto storage = [&](std::uint64_t bytes, const std::string& what) -> std::expected<Buffer, scene::BakeError> {
        if (auto fits = check_storage_buffer_size(ctx, bytes, what); !fits) return std::unexpected(to_bake_error(fits.error()));
        auto buffer = Buffer::create(ctx, std::max<std::uint64_t>(bytes, 16), BufferKind::DeviceStorage);
        if (!buffer) return std::unexpected(to_bake_error(buffer.error()));
        return std::move(*buffer);
    };
    const std::string tag = " (" + std::to_string(styles) + " lightstyles)";
    auto direct = storage(b.luxel_bytes * styles, "the batch's direct irradiance" + tag);
    if (!direct) return std::unexpected(direct.error());
    auto source = storage(b.luxel_bytes * styles, "the batch's bounce source" + tag);
    if (!source) return std::unexpected(source.error());
    auto indirect = storage(b.cell_bytes * styles, "the batch's cell irradiance" + tag);
    if (!indirect) return std::unexpected(indirect.error());
    auto indirect_readback = Buffer::create(ctx, b.cell_bytes * styles, BufferKind::Readback);
    if (!indirect_readback) return fail(indirect_readback.error());
    std::vector<Buffer> merged;  // by level parity, interleaved
    const std::uint32_t levels = b.cascade.levels();
    if (levels >= 2) {
        const auto bytes = merged_parity_bytes(layout);
        for (std::uint32_t parity = 0; parity < 2; ++parity) {
            auto m = storage(bytes[parity] * styles, std::string("the batch's merged radiance of the ") +
                                                         (parity == 0 ? "even" : "odd") + " cascade levels" + tag);
            if (!m) return std::unexpected(m.error());
            merged.push_back(std::move(*m));
        }
    }

    auto cascade_pool = DescriptorPool::create(ctx, levels, levels * cascade.kernel().binding_count);
    if (!cascade_pool) return fail(cascade_pool.error());
    auto compose_pool = DescriptorPool::create(ctx, 2, 2 * compose.kernel().binding_count);
    if (!compose_pool) return fail(compose_pool.error());
    auto interleave_pool = DescriptorPool::create(ctx, 3, 3 * interleave.kernel().binding_count);
    if (!interleave_pool) return fail(interleave_pool.error());

    const CascadeUpload& up = b.cascade;
    std::vector<VkDescriptorSet> level_sets;
    for (std::uint32_t n = 0; n < levels; ++n) {
        const VkBuffer upper = n + 1 < levels ? merged[(n + 1) % 2].handle() : b.dummy_read.handle();
        const VkBuffer out = n == 0 ? indirect->handle() : merged[n % 2].handle();
        const BufferBinding bindings[kCascadeBindingCount] = {
            {b.nodes.buffer.handle(), 0, VK_WHOLE_SIZE},           {b.triangles.buffer.handle(), 0, VK_WHOLE_SIZE},
            {up.occluder_face->buffer.handle(), 0, VK_WHOLE_SIZE}, {up.faces->buffer.handle(), 0, VK_WHOLE_SIZE},
            {source->handle(), 0, VK_WHOLE_SIZE},                  {up.charts->buffer.handle(), 0, VK_WHOLE_SIZE},
            {up.probes->buffer.handle(), 0, VK_WHOLE_SIZE},         {up.centers->buffer.handle(), 0, VK_WHOLE_SIZE},
            {up.sub_rays->buffer.handle(), 0, VK_WHOLE_SIZE},       {b.dummy_write.handle(), 0, VK_WHOLE_SIZE},
            {upper, 0, VK_WHOLE_SIZE},                              {out, 0, VK_WHOLE_SIZE},
            {b.segment_records[n] ? b.segment_records[n]->handle() : b.dummy_write.handle(), 0, VK_WHOLE_SIZE},
            {up.record_offsets->buffer.handle(), 0, VK_WHOLE_SIZE}, {up.level0_weights->buffer.handle(), 0, VK_WHOLE_SIZE},
            {b.read_list[n] ? b.read_list[n]->handle() : b.dummy_read.handle(), 0, VK_WHOLE_SIZE},
            {b.dummy_mask.handle(), 0, VK_WHOLE_SIZE},  // batches never record
            {b.record_luxels.buffer.handle(), 0, VK_WHOLE_SIZE}};
        auto set = cascade_pool->allocate(cascade.set_layout(), bindings);
        if (!set) return fail(set.error());
        level_sets.push_back(*set);
    }
    const auto compose_into = [&](VkBuffer target) -> VulkanExpected<VkDescriptorSet> {
        const BufferBinding bindings[] = {{direct->handle(), 0, VK_WHOLE_SIZE},
                                          {indirect->handle(), 0, VK_WHOLE_SIZE},
                                          {b.probe_of_sample.buffer.handle(), 0, VK_WHOLE_SIZE},
                                          {target, 0, VK_WHOLE_SIZE}};
        return compose_pool->allocate(compose.set_layout(), bindings);
    };
    auto compose_source = compose_into(b.source.handle());
    if (!compose_source) return fail(compose_source.error());
    auto compose_output = compose_into(b.composed.handle());
    if (!compose_output) return fail(compose_output.error());
    const auto interleave_into = [&](VkBuffer from, VkBuffer to) -> VulkanExpected<VkDescriptorSet> {
        const BufferBinding bindings[] = {{from, 0, VK_WHOLE_SIZE}, {to, 0, VK_WHOLE_SIZE}};
        return interleave_pool->allocate(interleave.set_layout(), bindings);
    };
    auto interleave_direct = interleave_into(b.direct.handle(), direct->handle());
    if (!interleave_direct) return fail(interleave_direct.error());
    auto interleave_direct_source = interleave_into(b.direct.handle(), source->handle());
    if (!interleave_direct_source) return fail(interleave_direct_source.error());
    auto interleave_source = interleave_into(b.source.handle(), source->handle());
    if (!interleave_source) return fail(interleave_source.error());

    std::uint64_t bytes = direct->size() + source->size() + indirect->size();
    for (const Buffer& m : merged) bytes += m.size();
    return BatchBuffers{styles,
                   bytes,
                   std::move(*direct),
                   std::move(*source),
                   std::move(*indirect),
                   std::move(*indirect_readback),
                   std::move(merged),
                   std::move(*cascade_pool),
                   std::move(*compose_pool),
                   std::move(*interleave_pool),
                   std::move(level_sets),
                   *compose_source,
                   *compose_output,
                   *interleave_direct,
                   *interleave_direct_source,
                   *interleave_source,
                   std::nullopt,
                   VK_NULL_HANDLE};
}

}  // namespace hlradc::baker
