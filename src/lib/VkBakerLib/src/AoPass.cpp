#include "AoPass.h"

#include "CommandRecording.h"
#include "BakeResources.h"
#include "PreparedBake.h"

#include <baker/BvhUpload.h>
#include <baker/CascadeResources.h>
#include <baker/Transfer.h>
#include <bvh/BvhBuilder.h>
#include <baker/kernels/AoKernel.h>
#include <baker/kernels/ComposeKernel.h>
#include <scene/PhotometricPolicy.h>
#include <scene/StageClock.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <utility>

namespace hlradc::baker {

namespace {

/// How a point pass reads its counts: -ao high's clear and counted rays, or -ao dirt's quanta and counted rays.
enum class PointCounts : std::uint8_t { Visibility, Openness };

/// ao_gather.comp or ao_dirt.comp (`kernel`, the same bindings) at `points` with the directions `table`, in chunks of
/// at most kPointsPerChunk points (their upload and counts) and submissions of at most kRaysPerSubmission rays; V per
/// point (cascade::ao_point_visibility), or the openness (cascade::ao_dirt_openness).
std::expected<std::vector<float>, scene::BakeError> point_visibility(const VulkanContext& ctx, const KernelPipelines& kernel,
                                                                     const StorageBuffer& nodes, const StorageBuffer& triangles,
                                                                     std::span<const cascade::AoPoint> points,
                                                                     std::span<const math::Vec3> table, PointCounts counted_as,
                                                                     TimedSubmitter& gpu, std::uint64_t max_threads, AoState& ao) {
    constexpr std::size_t kPointsPerChunk = std::size_t{1} << 20;
    constexpr std::uint64_t kRaysPerSubmission = std::uint64_t{32} << 20;
    const auto fail = [](const VulkanError& e) { return std::unexpected(to_bake_error(e)); };
    std::vector<float> v(points.size(), 1.0f);
    if (points.empty()) return v;
    std::vector<float> dirs;
    for (const math::Vec3& d : table) dirs.insert(dirs.end(), {d.x, d.y, d.z, 0.0f});
    auto dir_buffer = upload_array(ctx, std::span<const float>(dirs), "the ambient-occlusion directions");
    if (!dir_buffer) return fail(dir_buffer.error());
    const auto count = static_cast<std::uint32_t>(table.size());
    auto pool = DescriptorPool::create(ctx, 1, kAoGatherKernel.binding_count);
    if (!pool) return fail(pool.error());
    const std::uint64_t per_submission = std::max<std::uint64_t>(1, kRaysPerSubmission / count);
    const std::uint64_t per_dispatch = std::max<std::uint64_t>(1, max_threads / count);
    const auto node_count = static_cast<std::uint32_t>(nodes.element_count);
    for (std::size_t base = 0; base < points.size(); base += kPointsPerChunk) {
        const std::size_t n = std::min(kPointsPerChunk, points.size() - base);
        std::vector<GpuAoPoint> packed(n);
        for (std::size_t i = 0; i < n; ++i) {
            const cascade::AoPoint& p = points[base + i];
            packed[i] = GpuAoPoint{{p.origin.x, p.origin.y, p.origin.z}, p.distance,
                                   {p.tangent.x, p.tangent.y, p.tangent.z}, p.face_normal.x,
                                   {p.bitangent.x, p.bitangent.y, p.bitangent.z}, p.face_normal.y,
                                   {p.normal.x, p.normal.y, p.normal.z}, p.face_normal.z};
        }
        auto point_buffer = upload_array(ctx, std::span<const GpuAoPoint>(packed), "the ambient-occlusion points");
        if (!point_buffer) return fail(point_buffer.error());
        const VkDeviceSize count_bytes = 8 * static_cast<VkDeviceSize>(n);
        if (auto fits = check_storage_buffer_size(ctx, count_bytes, "the ambient-occlusion counts"); !fits) return fail(fits.error());
        auto counts = Buffer::create(ctx, count_bytes, BufferKind::DeviceStorage);
        if (!counts) return fail(counts.error());
        if (auto reset = pool->reset(); !reset) return fail(reset.error());
        const BufferBinding bindings[] = {{nodes.buffer.handle(), 0, VK_WHOLE_SIZE},
                                          {triangles.buffer.handle(), 0, VK_WHOLE_SIZE},
                                          {point_buffer->buffer.handle(), 0, VK_WHOLE_SIZE},
                                          {dir_buffer->buffer.handle(), 0, VK_WHOLE_SIZE},
                                          {counts->handle(), 0, VK_WHOLE_SIZE}};
        auto set = pool->allocate(kernel.set_layout(), bindings);
        if (!set) return fail(set.error());
        for (std::uint64_t begin = 0; begin < n; begin += per_submission) {
            const std::uint64_t end = std::min<std::uint64_t>(n, begin + per_submission);
            auto done = gpu.submit([&](VkCommandBuffer cb) {
                record_after_previous_work(cb);
                if (begin == 0) {
                    vkCmdFillBuffer(cb, counts->handle(), 0, VK_WHOLE_SIZE, 0u);
                    record_after_previous_work(cb);
                }
                kernel.bind(cb, *set);
                for_each_chunk(begin, end, per_dispatch, [&](std::uint64_t first, std::uint64_t points_here) {
                    AoGatherPushConstants push;
                    push.point_offset = static_cast<std::uint32_t>(first);
                    push.point_count = static_cast<std::uint32_t>(points_here);
                    push.rays = count;
                    push.node_count = node_count;
                    kernel.push(cb, push);
                    kernel.dispatch(cb, points_here * count);
                });
            });
            if (!done) return std::unexpected(done.error());
            ao.gather_ms += *done;
        }
        auto read = read_back(ctx, *counts, 0, count_bytes);
        if (!read) return fail(read.error());
        std::vector<std::uint32_t> c(n * 2);
        std::memcpy(c.data(), read->data(), c.size() * sizeof(std::uint32_t));
        for (std::size_t i = 0; i < n; ++i) {
            v[base + i] = counted_as == PointCounts::Openness
                              ? cascade::ao_dirt_openness(cascade::AoDirtSums{c[2 * i], c[2 * i + 1]}, points[base + i].distance)
                              : cascade::ao_point_visibility(cascade::AoCounts{c[2 * i], c[2 * i + 1]});
        }
    }
    return v;
}

/// ao_near.comp over every level-0 cell into a buffer of its own, read back and divided (near_visibility).
std::expected<std::vector<float>, scene::BakeError> level0_visibility(const VulkanContext& ctx, const KernelPipelines& near,
                                                                      const BakeBuffers& b, RecordMode cache, TimedSubmitter& gpu,
                                                                      std::uint64_t max_segments, std::uint64_t max_threads,
                                                                      AoState& ao) {
    const auto fail = [](const VulkanError& e) { return std::unexpected(to_bake_error(e)); };
    const CascadeUpload& up = b.cascade;
    const std::uint32_t cells = up.level_probes[0];
    const std::uint64_t bytes = std::max<std::uint64_t>(static_cast<std::uint64_t>(cells) * 16u, 16u);
    if (auto fits = check_storage_buffer_size(ctx, bytes, "the ambient-occlusion sums"); !fits) return fail(fits.error());
    auto sums = Buffer::create(ctx, bytes, BufferKind::DeviceStorage);
    if (!sums) return fail(sums.error());
    const auto bindings = level_bindings(b, 0, sums->handle());
    auto set = ao.pool->allocate(near.set_layout(), bindings);
    if (!set) return fail(set.error());

    const std::uint64_t per_submission = std::max<std::uint64_t>(1, max_segments / rays_per_merged_probe(up, 0));
    const std::uint64_t per_dispatch = std::max<std::uint64_t>(1, max_threads);
    const CascadePushConstants push = level_push(up, 0);
    const std::size_t variant = cascade_merge_variant(cache, b.primitive_records_packed, false, b.shading_records);
    for (std::uint64_t begin = 0; begin < cells; begin += per_submission) {
        const std::uint64_t end = std::min<std::uint64_t>(cells, begin + per_submission);
        auto done = gpu.submit([&](VkCommandBuffer cb) {
            record_after_previous_work(cb);
            near.bind(cb, *set, variant);
            for_each_chunk(begin, end, per_dispatch, [&](std::uint64_t first, std::uint64_t count) {
                CascadePushConstants chunk = push;
                chunk.probe_first = static_cast<std::uint32_t>(first);
                chunk.probe_count = static_cast<std::uint32_t>(count);
                chunk.output_probe_first = 0;
                near.push(cb, chunk);
                near.dispatch(cb, count);
            });
        });
        if (!done) return std::unexpected(done.error());
        ao.near_ms += *done;
    }
    auto read = read_back(ctx, *sums, 0, bytes);
    if (!read) return fail(read.error());
    std::vector<float> raw(read->size() / sizeof(float));
    std::memcpy(raw.data(), read->data(), raw.size() * sizeof(float));
    std::vector<float> v(cells, 1.0f);
    for (std::uint32_t c = 0; c < cells; ++c) v[c] = cascade::near_visibility(cascade::NearSums{raw[4 * c], raw[4 * c + 1]});
    return v;
}

}  // namespace

VulkanExpected<VkDescriptorSet> allocate_ao_compose_set(const DescriptorPool& pool, const KernelPipelines& compose, VkBuffer direct,
                                                        VkBuffer indirect, VkBuffer cells, VkBuffer output, const AoState& ao) {
    const BufferBinding bindings[] = {{direct, 0, VK_WHOLE_SIZE},
                                      {indirect, 0, VK_WHOLE_SIZE},
                                      {cells, 0, VK_WHOLE_SIZE},
                                      {output, 0, VK_WHOLE_SIZE},
                                      {ao.factors->buffer.handle(), 0, VK_WHOLE_SIZE}};
    return pool.allocate(compose.set_layout(), bindings);
}

std::expected<void, scene::BakeError> prepare_ao(const VulkanContext& context, const AoKernels& kernels, const cascade::AoSettings& settings,
                                                 const scene::SampleScene& sample_scene, const cascade::CascadeLayout& layout,
                                                 const bvh::Bvh& /*bvh*/, const BakeBuffers& b, RecordMode cache, TimedSubmitter& gpu,
                                                 std::uint64_t max_segments_per_submission, std::uint64_t max_threads, AoState& ao) {
    const auto fail = [](const VulkanError& e) { return std::unexpected(to_bake_error(e)); };
    scene::StageClock clock(gpu.stats().stages);
    clock.next(settings.mode == cascade::AoMode::Dirt ? "ao: dirt points" : "ao: visibility field");
    ao = AoState{};
    auto pool = DescriptorPool::create(context, 2, 2 * kCascadeBindingCount);
    if (!pool) return fail(pool.error());
    ao.pool.emplace(std::move(*pool));

    if (settings.mode == cascade::AoMode::Low) {
        // -ao low: V_low per level-0 cell.
        if (kernels.near == nullptr) {
            return std::unexpected(scene::BakeError{scene::BakeErrorCode::InvalidScene, "-ao low needs ao_near.comp"});
        }
        auto cell_v = level0_visibility(context, *kernels.near, b, cache, gpu, max_segments_per_submission, max_threads, ao);
        if (!cell_v) return std::unexpected(cell_v.error());
        ao.cell_v = *cell_v;
        ao.field = cascade::ao_field(sample_scene, layout, *cell_v, {}, {}, {}, {});
    } else if (settings.mode == cascade::AoMode::Dirt) {
        // -ao dirt (milestone 31): every luxel at its own samples, ericw's ordered directions, unturned frames.
        if (kernels.dirt == nullptr) {
            return std::unexpected(scene::BakeError{scene::BakeErrorCode::InvalidScene, "-ao dirt needs ao_dirt.comp"});
        }
        const std::vector<cascade::AoPoint> points = cascade::ao_dirt_points(sample_scene, settings);
        const std::vector<math::Vec3> table = cascade::ao_dirt_directions();
        // The rays see the occluders and, here only, the opaque brush entities without the shadow opt-in
        // (BakeScene::dirt_only_occluders; milestone 31.1): a BVH of their own when there are any.
        clock.next("ao: dirt BVH (occluders + dirt_only_occluders)");
        std::optional<StorageBuffer> dirt_nodes, dirt_triangles;
        if (!sample_scene.scene.dirt_only_occluders.empty()) {
            // The scene's own tree when it brings one (BakeScene::dirt_occluder_tree: edge ambient occlusion built it), else here.
            std::shared_ptr<const bvh::Bvh> tree = sample_scene.scene.dirt_occluder_tree;
            if (!tree) {
                auto built = bvh::build_bvh(scene::dirt_occluders(sample_scene.scene));
                if (!built) return std::unexpected(scene::BakeError{scene::BakeErrorCode::InvalidScene, "-ao dirt's BVH: " + built.error().message});
                tree = std::make_shared<const bvh::Bvh>(std::move(*built));
            }
            auto n = upload_bvh_nodes(context, *tree, "the -ao dirt BVH nodes");
            if (!n) return fail(n.error());
            auto t = upload_array<bvh::GpuTriangle>(context, tree->triangles, "the -ao dirt BVH triangles");
            if (!t) return fail(t.error());
            dirt_nodes.emplace(std::move(*n));
            dirt_triangles.emplace(std::move(*t));
        }
        clock.next("ao: dirt rays");
        auto openness = point_visibility(context, *kernels.dirt, dirt_nodes ? *dirt_nodes : b.nodes, dirt_triangles ? *dirt_triangles : b.triangles,
                                         points, table, PointCounts::Openness, gpu, max_threads, ao);
        if (!openness) return std::unexpected(openness.error());
        ao.points = points.size();
        ao.rays = ao.points * table.size();
        ao.point_v = *openness;
        clock.next("ao: dirt factor, consensus, dilation");
        // The factor through the light's reconstruction: scene policy (cascade::ao_dirt_luxel_factor).
        const float exponent = scene::photometric_policy(sample_scene.scene.profile).encoding.exponent;
        ao.luxel_factor = cascade::ao_dirt_luxel_factor(sample_scene, points, *openness, settings, exponent);
        ao.made = true;
        return {};
    } else {
        // -ao high (M30.1): stage A, every luxel at its own samples to the distance; stage B, the flagged luxels'
        // sub-points (cascade::ao_sample_points, ao_support_points).
        if (kernels.gather == nullptr) {
            return std::unexpected(scene::BakeError{scene::BakeErrorCode::InvalidScene, "-ao high needs ao_gather.comp"});
        }
        const std::vector<math::Vec3> table = cascade::ao_directions(settings.rays);
        const std::vector<cascade::AoPoint> samples = cascade::ao_sample_points(sample_scene, settings);
        auto sample_v = point_visibility(context, *kernels.gather, b.nodes, b.triangles, samples, table, PointCounts::Visibility, gpu, max_threads, ao);
        if (!sample_v) return std::unexpected(sample_v.error());
        const std::vector<float> luxel_v = cascade::ao_sample_luxel_visibility(sample_scene, samples, *sample_v);
        const std::vector<cascade::AoPoint> support =
            cascade::ao_support_points(sample_scene, cascade::ao_flagged_luxels(sample_scene, luxel_v, settings.flag_below), settings);
        auto support_v = point_visibility(context, *kernels.gather, b.nodes, b.triangles, support, table, PointCounts::Visibility, gpu, max_threads, ao);
        if (!support_v) return std::unexpected(support_v.error());
        ao.points = samples.size() + support.size();
        ao.rays = ao.points * settings.rays;
        ao.point_v = *sample_v;
        ao.point_v.insert(ao.point_v.end(), support_v->begin(), support_v->end());
        ao.field = cascade::ao_field(sample_scene, layout, {}, samples, *sample_v, support, *support_v);
    }

    // The factors per sample.
    const std::vector<float>& v = ao.field->sample;
    std::vector<float> packed(4 * std::max<std::size_t>(v.size(), 1), 0.0f);
    for (std::size_t i = 0; i < v.size(); ++i) {
        packed[4 * i] = cascade::ao_indirect_factor(settings.strength, v[i]);
        packed[4 * i + 1] = v[i];
    }
    auto factors = upload_storage(context, std::as_bytes(std::span<const float>(packed)), 16, "the ambient-occlusion factors");
    if (!factors) return fail(factors.error());
    ao.factors.emplace(std::move(*factors));
    if (auto reset = ao.pool->reset(); !reset) return fail(reset.error());
    auto set = allocate_ao_compose_set(*ao.pool, kernels.compose, b.direct.handle(), b.indirect.handle(), b.probe_of_sample.buffer.handle(),
                                       b.composed.handle(), ao);
    if (!set) return fail(set.error());
    ao.compose = *set;
    ao.made = true;
    return {};
}

void record_ao_compose(VkCommandBuffer cb, const KernelPipelines& compose, VkDescriptorSet set, const math::Vec3& ambient,
                       std::uint64_t luxel_count, std::size_t cell_count, std::uint64_t per_dispatch, std::uint32_t styles,
                       std::uint32_t style) {
    compose.bind(cb, set);
    for_each_chunk(0, luxel_count, per_dispatch, [&](std::uint64_t first, std::uint64_t count) {
        ComposePushConstants push;
        push.luxel_offset = static_cast<std::uint32_t>(first);
        push.luxel_count = static_cast<std::uint32_t>(count);
        push.cell_count = static_cast<std::uint32_t>(cell_count);
        push.styles_and_style = styles == 1 ? 0u : compose_styles_and_style(styles, style);
        push.ambient[0] = ambient.x;
        push.ambient[1] = ambient.y;
        push.ambient[2] = ambient.z;
        compose.push(cb, push);
        compose.dispatch(cb, push.luxel_count);
    });
}

void dirt_fit_values(const scene::FitSampleLayout& layout, AoState& ao) {
    if (ao.fit_factor_layout == &layout && ao.fit_factor_points == layout.points.size()) return;
    // Read through the samples' stencils (cascade::ao_dirt_fit_values). Traced at the samples instead: the same seams
    // on kz_dirtblock2, +26 % bake time (milestone 31 section 9).
    ao.fit_factor = cascade::ao_dirt_fit_values(layout, ao.luxel_factor);
    ao.fit_factor_layout = &layout;
    ao.fit_factor_points = layout.points.size();
}

AoFitInputs ao_fit_inputs(const cascade::AoSettings& settings, AoState& ao, const scene::FitSampleLayout& layout) {
    if (ao.fit_layout != &layout || ao.fit_sample_count != layout.sample_count()) {
        ao.fit_v = cascade::ao_fit_sample_visibility(*ao.field, layout);
        ao.fit_layout = &layout;
        ao.fit_sample_count = layout.sample_count();
    }
    return AoFitInputs{settings, *ao.field, ao.fit_v};
}

}  // namespace hlradc::baker
