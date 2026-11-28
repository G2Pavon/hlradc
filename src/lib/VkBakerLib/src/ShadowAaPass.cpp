#include "ShadowAaPass.h"

#include "CommandRecording.h"
#include "DirectFamilyProfile.h"

#include <baker/ShadowAaFolds.h>
#include <baker/Transfer.h>

#include <scene/GpuPacking.h>
#include <scene/PhotometricPolicy.h>

#include <algorithm>
#include <cstring>
#include <optional>
#include <span>

namespace hlradc::baker {
namespace {

struct ChartStep {
    float v[4];
};
static_assert(sizeof(ChartStep) == 16);

struct KinkEntry {
    std::uint32_t luxel;
    std::uint32_t chart;
    std::uint32_t fold;  ///< baker/ShadowAaFolds.h, or kNoShadowAaFold.
    std::uint32_t reserved;
};
static_assert(sizeof(KinkEntry) == 16);

std::expected<double, scene::BakeError> integrate_flagged(const VulkanContext& ctx, const KernelPipelines& shadow_aa, const ShadowAaInputs& g,
                                                          VkBuffer irradiance, const std::array<BufferBinding, kDirectKernel.binding_count>& direct,
                                                          const DirectPushConstants& push, scene::PhotometricProfile profile,
                                                          const VkBakerSettings& settings, std::uint64_t rays_per_point, std::uint64_t per_dispatch,
                                                          const ShadowAaSubmit& submit, DescriptorPool& pool, std::span<const KinkEntry> entries) {
    const auto fail = [](const VulkanError& e) { return std::unexpected(to_bake_error(e)); };
    auto* family = ctx.core()->direct_family_profile;
    double gpu_ms = 0.0;
    auto list = upload_array<KinkEntry>(ctx, entries, "the shadow-edge luxels");
    if (!list) return fail(list.error());
    std::array<BufferBinding, kShadowAaKernel.binding_count> shadow_aa_bindings{};
    std::copy(direct.begin(), direct.end(), shadow_aa_bindings.begin());
    shadow_aa_bindings[4] = {irradiance, 0, VK_WHOLE_SIZE};
    shadow_aa_bindings[15] = {list->buffer.handle(), 0, VK_WHOLE_SIZE};
    shadow_aa_bindings[16] = {g.chart_steps.buffer.handle(), 0, VK_WHOLE_SIZE};
    shadow_aa_bindings[17] = {g.folds.buffer.handle(), 0, VK_WHOLE_SIZE};
    shadow_aa_bindings[18] = {g.footprints.buffer.handle(), 0, VK_WHOLE_SIZE};
    // The box points' values (ShadowAaMode::Points / Sum), or a placeholder of its own for ShadowAaMode::Whole.
    const bool lanes = settings.shadow_aa_point_lanes;
    const std::uint64_t point_bytes = (lanes ? entries.size() * kShadowAaBoxPoints : 1) * sizeof(scene::GpuIrradiance);
    if (auto fits = check_storage_buffer_size(ctx, point_bytes, "the shadow anti-aliasing's box points"); !fits) return fail(fits.error());
    auto points = Buffer::create(ctx, point_bytes, BufferKind::DeviceStorage);
    if (!points) return fail(points.error());
    shadow_aa_bindings[19] = {points->handle(), 0, VK_WHOLE_SIZE};
    auto shadow_aa_set = pool.allocate(shadow_aa.set_layout(), shadow_aa_bindings);
    if (!shadow_aa_set) return fail(shadow_aa_set.error());
    const std::uint64_t rays_per_entry = kShadowAaBoxPoints * (std::max<std::uint64_t>(rays_per_point, 1) + 2);  // 8 points: shading + reach (2 legs over a fold)
    const std::uint64_t per_submission = std::max<std::uint64_t>(1, settings.max_direct_rays_per_submission / rays_per_entry);
    ShadowAaPushConstants base;
    base.light_count = push.light_count;
    base.node_count = push.node_count;
    for (int c = 0; c < 4; ++c) base.ambient[c] = push.ambient[c];
    base.emitter_count = push.emitter_count;
    base.width = settings.shadow_aa_width;
    // The anti-aliasing kernel reads its centre and updates the irradiance in place. Its diagnostic
    // dispatches get a private copy of the full-light input, after the fit has patched the means.
    std::optional<Buffer> scratch;
    VkDescriptorSet scratch_set{};
    if (family) {
        auto buffer = Buffer::create(ctx, g.irradiance_bytes, BufferKind::DeviceStorage);
        if (!buffer) return fail(buffer.error());
        scratch.emplace(std::move(*buffer));
        shadow_aa_bindings[4].buffer = scratch->handle();
        auto set = pool.allocate(shadow_aa.set_layout(), shadow_aa_bindings);
        if (!set) return fail(set.error());
        scratch_set = *set;
        auto copied = run_commands(ctx, [&](VkCommandBuffer cb) {
            record_after_previous_work(cb);
            const VkBufferCopy region{0, 0, g.irradiance_bytes};
            vkCmdCopyBuffer(cb, irradiance, scratch->handle(), 1, &region);
        });
        if (!copied) return fail(copied.error());
    }
    for (std::uint64_t begin = 0; begin < entries.size(); begin += per_submission) {
        const std::uint64_t end = std::min<std::uint64_t>(entries.size(), begin + per_submission);
        const auto record = [&](VkCommandBuffer cb, VkDescriptorSet set, ShadowAaPushConstants p) {
            const auto run_mode = [&](ShadowAaMode mode, std::uint64_t lanes_per_entry) {
                shadow_aa.bind(cb, set, shadow_aa_variant(mode, static_cast<std::size_t>(profile)));
                const std::uint64_t entries_per_dispatch = std::max<std::uint64_t>(1, per_dispatch / lanes_per_entry);
                for_each_chunk(begin, end, entries_per_dispatch, [&](std::uint64_t first, std::uint64_t count) {
                    p.entry_offset = static_cast<std::uint32_t>(first);
                    p.entry_count = static_cast<std::uint32_t>(count);
                    shadow_aa.push(cb, p);
                    shadow_aa.dispatch(cb, count * lanes_per_entry);
                });
            };
            if (!lanes) {
                run_mode(ShadowAaMode::Whole, 1);
                return;
            }
            run_mode(ShadowAaMode::Points, kShadowAaBoxPoints);
            record_after_previous_work(cb);  // the points' writes -> the sums' reads
            run_mode(ShadowAaMode::Sum, 1);
        };
        if (family) {
            auto measured = family->measure(family->shadow_aa, end - begin, base, [&](VkCommandBuffer cb, ShadowAaPushConstants p) {
                record(cb, scratch_set, p);
            });
            if (!measured) return fail(measured.error());
        }
        auto done = submit([&](VkCommandBuffer cb) {
            record_after_previous_work(cb);
            record(cb, *shadow_aa_set, base);
        });
        if (!done) return std::unexpected(done.error());
        gpu_ms += *done;
    }
    return gpu_ms;
}

}  // namespace

VulkanExpected<ShadowAaInputs> prepare_shadow_aa(const VulkanContext& context, const scene::SampleScene& sample_scene) {
    const scene::BakeScene& scene = sample_scene.scene;
    // Which luxels may be flagged and where their boxes lie: scene policy (scene::shadow_aa_eligible).
    scene::ShadowAaEligibility shadow_aa = scene::shadow_aa_eligible(sample_scene);
    std::vector<std::uint32_t>& eligible = shadow_aa.eligible;
    std::vector<std::uint32_t>& luxel_chart = shadow_aa.chart;
    // Footprint luxels: their value is their sub-samples' mean, which the kernels read (baker/ShadowAaFolds.h).
    std::vector<std::uint32_t> footprint_of(sample_scene.luxel_count, kNoShadowAaFootprint);
    for (const scene::FootprintLuxel& f : sample_scene.footprint_luxels) {
        if (f.luxel >= eligible.size()) continue;
        footprint_of[f.luxel] = pack_shadow_aa_footprint(f.first_sample, f.sample_count);
    }
    std::vector<ChartStep> steps;
    steps.reserve(2 * scene.charts.size());
    for (const scene::ChartFrame& c : scene.charts) {
        steps.push_back({{c.step_u.x, c.step_u.y, c.step_u.z, 0.0f}});
        steps.push_back({{c.step_v.x, c.step_v.y, c.step_v.z, 0.0f}});
    }
    auto e = upload_array<std::uint32_t>(context, eligible, "the luxels eligible for shadow anti-aliasing");
    if (!e) return std::unexpected(e.error());
    auto s = upload_array<ChartStep>(context, steps, "the chart lattice steps");
    if (!s) return std::unexpected(s.error());
    auto f = upload_array<scene::GpuFace>(context, scene::pack_faces(scene), "the faces");
    if (!f) return std::unexpected(f.error());
    auto fp = upload_array<std::uint32_t>(context, footprint_of, "the footprints of the shadow anti-aliasing");
    if (!fp) return std::unexpected(fp.error());
    PackedShadowAaFolds folds = shadow_aa_folds(scene, sample_scene.luxel_count);
    auto fb = upload_array<GpuShadowAaFold>(context, folds.folds, "the folds of the shadow anti-aliasing");
    if (!fb) return std::unexpected(fb.error());
    return ShadowAaInputs{std::move(*e),           std::move(*s),          std::move(*f), std::move(*fb), std::move(*fp),
                        std::move(luxel_chart), std::move(folds.luxel_fold),
                        scene.luxels.size() * sizeof(scene::GpuIrradiance), sample_scene.luxel_count};
}

std::expected<ShadowKinks, scene::BakeError> detect_shadow_kinks(const VulkanContext& ctx, const KernelPipelines& kinks, const ShadowAaInputs& g,
                                                               VkBuffer luxels, VkBuffer irradiance, scene::PhotometricProfile profile,
                                                               const VkBakerSettings& settings, std::uint64_t per_dispatch, const ShadowAaSubmit& submit) {
    ShadowKinks out;
    if (!(settings.shadow_aa_width > 0.0f) || g.luxel_count == 0) return out;
    const auto fail = [](const VulkanError& e) { return std::unexpected(to_bake_error(e)); };
    const std::uint64_t flag_bytes = g.luxel_count * sizeof(std::uint32_t);
    if (auto fits = check_storage_buffer_size(ctx, flag_bytes, "the shadow-edge flags"); !fits) return fail(fits.error());
    auto flags = Buffer::create(ctx, flag_bytes, BufferKind::DeviceStorage);
    if (!flags) return fail(flags.error());
    auto readback = Buffer::create(ctx, flag_bytes, BufferKind::Readback);
    if (!readback) return fail(readback.error());
    auto pool = DescriptorPool::create(ctx, 1, kinks.kernel().binding_count);
    if (!pool) return fail(pool.error());
    const BufferBinding edge_bindings[] = {{g.faces.buffer.handle(), 0, VK_WHOLE_SIZE},
                                           {g.eligible.buffer.handle(), 0, VK_WHOLE_SIZE},
                                           {irradiance, 0, VK_WHOLE_SIZE},
                                           {flags->handle(), 0, VK_WHOLE_SIZE},
                                           {luxels, 0, VK_WHOLE_SIZE},
                                           {g.footprints.buffer.handle(), 0, VK_WHOLE_SIZE}};
    auto edge_set = pool->allocate(kinks.set_layout(), edge_bindings);
    if (!edge_set) return fail(edge_set.error());
    const scene::LightmapEncoding encoding = scene::photometric_policy(profile).encoding;
    auto done = submit([&](VkCommandBuffer cb) {
        record_after_previous_work(cb);
        kinks.bind(cb, *edge_set);
        for_each_chunk(0, g.luxel_count, per_dispatch, [&](std::uint64_t first, std::uint64_t count) {
            KinksPushConstants p;
            p.luxel_offset = static_cast<std::uint32_t>(first);
            p.luxel_count = static_cast<std::uint32_t>(count);
            p.scale = encoding.scale;
            p.exponent = encoding.exponent;
            p.threshold = settings.shadow_aa_threshold;
            p.shoulder_knee = encoding.shoulder_knee;
            kinks.push(cb, p);
            kinks.dispatch(cb, count);
        });
        record_after_previous_work(cb);
        record_copy_to_host(cb, flags->handle(), readback->handle(), flag_bytes);
    });
    if (!done) return std::unexpected(done.error());
    out.gpu_ms = *done;
    const std::span<const std::byte> bytes = readback->mapped();
    for (std::uint64_t i = 0; i < g.luxel_count; ++i) {
        std::uint32_t f = 0;
        std::memcpy(&f, bytes.data() + i * sizeof(std::uint32_t), sizeof f);
        if (f != 0) out.luxels.push_back(static_cast<std::uint32_t>(i));
    }
    return out;
}

std::expected<double, scene::BakeError> refine_shadow_aa(const VulkanContext& ctx, const KernelPipelines& shadow_aa, const ShadowAaInputs& g,
                                                         VkBuffer irradiance, const std::array<BufferBinding, kDirectKernel.binding_count>& direct,
                                                         const DirectPushConstants& push, scene::PhotometricProfile profile,
                                                         const VkBakerSettings& settings, std::uint64_t rays_per_point, std::uint64_t per_dispatch,
                                                         const ShadowAaSubmit& submit, std::span<const std::uint32_t> refine) {
    if (refine.empty()) return 0.0;
    std::vector<KinkEntry> entries;
    entries.reserve(refine.size());
    for (const std::uint32_t i : refine) entries.push_back({i, g.luxel_chart[i], g.luxel_fold[i], 0});
    // The set of the pass, and of its diagnostic copy when the direct-family profile measures it (integrate_flagged).
    const std::uint32_t sets = ctx.core()->direct_family_profile ? 2u : 1u;
    auto pool = DescriptorPool::create(ctx, sets, sets * shadow_aa.kernel().binding_count);
    if (!pool) return std::unexpected(to_bake_error(pool.error()));
    return integrate_flagged(ctx, shadow_aa, g, irradiance, direct, push, profile, settings, rays_per_point, per_dispatch, submit, *pool, entries);
}

std::expected<double, scene::BakeError> patch_luxel_values(const VulkanContext& ctx, VkBuffer irradiance,
                                                           std::span<const std::pair<std::uint32_t, math::Vec3>> values,
                                                           const ShadowAaSubmit& submit) {
    if (values.empty()) return 0.0;
    const auto fail = [](const VulkanError& e) { return std::unexpected(to_bake_error(e)); };
    const std::uint64_t bytes = values.size() * sizeof(scene::GpuIrradiance);
    auto staging = Buffer::create(ctx, bytes, BufferKind::Upload);
    if (!staging) return fail(staging.error());
    std::vector<VkBufferCopy> regions;
    regions.reserve(values.size());
    {
        const std::span<std::byte> out = staging->mapped();
        for (std::size_t k = 0; k < values.size(); ++k) {
            const float v[4] = {values[k].second.x, values[k].second.y, values[k].second.z, 0.0f};
            std::memcpy(out.data() + k * sizeof v, v, sizeof v);
            const VkDeviceSize dst = static_cast<VkDeviceSize>(values[k].first) * sizeof v;
            if (!regions.empty() && regions.back().dstOffset + regions.back().size == dst) {
                regions.back().size += sizeof v;
            } else {
                regions.push_back(VkBufferCopy{k * sizeof v, dst, sizeof v});
            }
        }
    }
    return submit([&](VkCommandBuffer cb) {
        record_after_previous_work(cb);
        vkCmdCopyBuffer(cb, staging->handle(), irradiance, static_cast<std::uint32_t>(regions.size()), regions.data());
    });
}

}  // namespace hlradc::baker
