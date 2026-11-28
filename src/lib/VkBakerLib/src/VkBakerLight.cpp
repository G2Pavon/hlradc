#include <baker/Transfer.h>
#include <baker/VkBaker.h>

// The GI bake (VkBakerSettings::bounces >= 1):
//   1. direct lighting without the ambient into E_direct (reconstructed), copied to E_src;
//   2. per bounce, the cascade levels top-down in MERGE mode (each split into bounded
//      submissions), the convergence statistics, and E_src = E_direct + E_ind (reconstructed);
//   3. the final composition E_direct + E_ind + ambient (reconstructed) and its readback.
// Resources are BakeResources.h's, the reconstruction ReconstructionPass.h's.
// The geometry is prepared once (prepare_bake) and lit by one run per lightstyle (upload_style_sources, light_style):
// bake_bounced is one of each, bake_styles one preparation and a run per style (milestone 11, phase 4).

#include "ShadowAaPass.h"
#include "BackgroundSubmissions.h"
#include "CommandRecording.h"
#include "DirectFamilyProfile.h"
#include "DirectPass.h"
#include "BakeResources.h"
#include "PreparedBake.h"
#include "LightSteps.h"
#include "FitSamples.h"
#include "RecordPass.h"
#include "VkBakerImpl.h"

#include <baker/kernels/CascadeKernel.h>
#include <baker/kernels/ComposeKernel.h>

#include <bvh/BvhBuilder.h>
#include <cascade/CascadeLayout.h>
#include <cascade/CascadeTwin.h>
#include <parallel/ParallelFor.h>
#include <scene/GpuPacking.h>
#include <scene/SampleScene.h>
#include <scene/StageClock.h>

#include <chrono>
#include <cstring>
#include <functional>
#include <optional>

namespace hlradc::baker {

/// light_style cut where the fit's layout is placed (milestone 39 step 2.6): what its start leaves for the rest of it.
struct VkBaker::Impl::StyleCallDirect {
    StyleCallDirect(const VulkanContext& context, VkBakeStats& stats, std::chrono::steady_clock::time_point start)
        : wall_start(start), gpu(context, stats), clock(stats.stages) {}
    std::chrono::steady_clock::time_point wall_start;
    TimedSubmitter gpu;
    scene::StageClock clock;
    RecordPassState records;
    bool fit{false};  ///< The lightmap fit's samples are collected (its first pass, when the anti-aliasing evaluates it early).
    DirectPushConstants push;
    std::vector<std::uint32_t> kinks;  ///< With the anti-aliasing: the kinks found (the layout placed from them), not yet refined.
    bool direct_done{false};           ///< light_style_direct_rest ran.
    std::vector<math::Vec3> first_pass_direct;
    FitCollectReport first_pass_times;
    double first_pass_ms{0.0};
};

namespace {

/// The direct pass's last work (or the anti-aliasing's): E_direct reconstructed and copied to the bounce source.
std::function<void(VkCommandBuffer)> direct_to_source(const ReconstructionPass& reconstruction, const BakeBuffers& b) {
    return [&reconstruction, &b](VkCommandBuffer cb) {
        reconstruction.record(cb, kReconstructDirect);
        record_after_previous_work(cb);
        VkBufferCopy region{};
        region.size = b.luxel_bytes;
        vkCmdCopyBuffer(cb, b.direct.handle(), b.source.handle(), 1, &region);
    };
}

/// With `mean`, the luxel mean of E_ind over the scene's luxels (the convergence curve), and, after the last
/// bounce, the luxels that received any indirect light. Read from the cells' readback in place (milestone 32 step
/// 4.3: no unpacked copy of every cell per bounce); the same sums in the same order.
void note_convergence(VkBakeStats& stats, std::span<const std::byte> cell_irradiance,
                        std::span<const std::uint32_t> probe_of_sample, bool mean, bool last_bounce) {
    const auto cell = [&](std::uint32_t c) {
        scene::GpuIrradiance texel;  // memcpy into a local: the readback needs no particular alignment
        std::memcpy(&texel, cell_irradiance.data() + static_cast<std::size_t>(c) * sizeof(scene::GpuIrradiance), sizeof(texel));
        return texel.rgb;
    };
    if (mean) {
        double sum[3] = {0.0, 0.0, 0.0};
        for (const std::uint32_t c : probe_of_sample) {
            const math::Vec3 e = cell(c);
            for (std::size_t k = 0; k < 3; ++k) sum[k] += static_cast<double>(e[k]);
        }
        const auto n = static_cast<double>(probe_of_sample.size());
        stats.mean_indirect.push_back(
            math::Vec3{static_cast<float>(sum[0] / n), static_cast<float>(sum[1] / n), static_cast<float>(sum[2] / n)});
    }
    if (!last_bounce) return;
    stats.indirect_luxels = 0;
    for (const std::uint32_t c : probe_of_sample) {
        const math::Vec3 e = cell(c);
        if (e.x > 0.0f || e.y > 0.0f || e.z > 0.0f) ++stats.indirect_luxels;
    }
}

}  // namespace

std::expected<std::unique_ptr<VkBaker::Impl::PreparedBake>, scene::BakeError> VkBaker::Impl::prepare_bake(const scene::SampleScene& sample_scene) {
    Impl& s = *this;
    const scene::BakeScene& scene = sample_scene.scene;
    const VulkanContext& ctx = s.context;
    VkBakeStats cache_stats;  // the allocation sizes, the cache's choice and the preparation's stages
    scene::StageClock clock(cache_stats.stages);
    clock.next("prepare: kernels");
    if (auto ready = s.ensure_gi_kernels(); !ready) return std::unexpected(ready.error());

    // CPU side: BVH and cascade hierarchy.
    clock.next("prepare: occluder BVH");
    for (std::size_t i = 0; i < scene.luxels.size(); ++i) {
        if (scene.luxels[i].chart >= scene.charts.size()) {
            return std::unexpected(invalid_scene("global illumination needs lightmap charts: luxel " + std::to_string(i) + " has none"));
        }
    }
    // The scene's own tree when it brings one (milestone 35 step 2.2: built once a run), else built here.
    std::shared_ptr<const bvh::Bvh> bvh = scene.occluder_tree;
    if (!bvh) {
        auto built = bvh::build_bvh(scene.occluders);
        if (!built) return std::unexpected(invalid_scene("BVH build failed: " + built.error().message));
        bvh = std::make_shared<const bvh::Bvh>(std::move(*built));
    }
    clock.next("prepare: cascade layout");
    auto layout = cascade::build_cascade_layout(scene, s.settings.cascade_params, 0, bvh.get());
    if (!layout) return std::unexpected(invalid_scene("cascade layout: " + layout.error()));

    // Device side: buffers, descriptor sets, reconstruction of E_direct, E_src and the output
    // (they keep Vulkan handles, which survive the moves into the PreparedBake).
    clock.next("prepare: GPU buffers");
    auto buffers = allocate_gi_buffers(ctx, scene, *layout, *bvh, s.settings, cache_stats);
    if (!buffers) return std::unexpected(buffers.error());
    clock.next("prepare: descriptor sets, reconstruction");
    auto sets = allocate_gi_sets(ctx, *buffers, s.direct, *s.cascade, *s.compose);
    if (!sets) return std::unexpected(sets.error());
    const BakeBuffers& b = *buffers;
    const VkBuffer reconstruct_targets[] = {b.direct.handle(), b.source.handle(), b.composed.handle()};
    auto reconstruction = s.prepare_reconstruction(sample_scene, b.cascade.faces->buffer.handle(), b.luxels.buffer.handle(),
                                                   reconstruct_targets);
    if (!reconstruction) return std::unexpected(reconstruction.error());
    const std::size_t levels = layout->levels.size();
    std::optional<ShadowAaInputs> shadow_aa_inputs;
    if (s.settings.shadow_aa_width > 0.0f) {
        clock.next("prepare: anti-aliasing geometry");
        if (auto ready = s.ensure_shadow_aa_kernels(); !ready) return std::unexpected(ready.error());
        auto prepared = prepare_shadow_aa(ctx, sample_scene);
        if (!prepared) return std::unexpected(to_bake_error(prepared.error()));
        shadow_aa_inputs = std::move(*prepared);
    }
    clock.end();
    return std::make_unique<PreparedBake>(PreparedBake{&sample_scene, std::move(bvh), std::move(*layout), std::move(*buffers), std::move(*sets),
                                           std::move(*reconstruction), std::vector<bool>(levels, false),
                                           std::vector<std::uint64_t>(levels, 0),
                                           cache_stats.cached_levels, cache_stats.record_cache_bytes, cache_stats, std::move(shadow_aa_inputs)});
}

std::expected<VkBaker::Impl::StyleCallPtr, scene::BakeError> VkBaker::Impl::light_style_direct(PreparedBake& gi, const scene::BakeScene& light) {
    Impl& s = *this;
    const scene::BakeScene& scene = gi.sample_scene->scene;
    const auto wall_start = std::chrono::steady_clock::now();

    s.begin_run_stats(gi);
    StyleCallPtr call(new StyleCallDirect(s.context, s.stats, wall_start));
    StyleCallDirect& c = *call;
    c.clock.next("light: setup");
    s.start_record_pass(gi, c.gpu, c.records);
    c.fit = s.settings.collect_fit_samples && !scene.fit_topology.empty();

    c.clock.next("light: direct, anti-aliasing, fit first pass");
    // 1. Direct lighting without the ambient floor (it is added once, at the end), then E_src = E_direct. One
    // submission unless the texture lights' shadow rays need several (DirectPass.h); the last one also reconstructs
    // E_direct and copies it to the bounce source (after the shadow anti-aliasing when it runs).
    auto push = s.run_direct_pass(gi, light, c.gpu, direct_to_source(gi.reconstruction, gi.buffers));
    if (!push) return std::unexpected(push.error());
    c.push = *push;
    s.last_kink_luxels.clear();
    if (gi.shadow_aa) {
        // Shadow anti-aliasing (ShadowAaPass.h): its kinks, the fit's layout placed from them. The cut: the rest refines.
        auto found = s.find_kinks(gi, c.gpu, c.fit, c.first_pass_times, c.first_pass_ms);
        if (!found) return std::unexpected(found.error());
        c.kinks = std::move(*found);
    }
    return call;
}

std::expected<void, scene::BakeError> VkBaker::Impl::light_style_direct_rest(PreparedBake& gi, const scene::BakeScene& light, StyleCallDirect& c) {
    if (c.direct_done) return {};
    c.direct_done = true;
    if (!gi.shadow_aa) return {};
    // The anti-aliasing's rest (the fit's first pass, the kinks refined), then the reconstruction and the copy to E_src.
    auto anti_aliased = anti_alias_kinks(gi, light, c.gpu, c.push, c.fit, std::move(c.kinks), c.first_pass_times, c.first_pass_ms);
    if (!anti_aliased) return std::unexpected(anti_aliased.error());
    c.first_pass_direct = std::move(anti_aliased->first_pass);
    last_kink_luxels = std::move(anti_aliased->kinks);
    return finish_direct(c.gpu, direct_to_source(gi.reconstruction, gi.buffers));
}

/// Convergence statistics: this bounce's E_ind read back; its luxel mean (with VkBakerSettings::bounce_statistics) and,
/// after the last bounce, the luxels lit indirectly.
std::expected<void, scene::BakeError> VkBaker::Impl::bounce_statistics(PreparedBake& gi, TimedSubmitter& gpu, std::uint32_t bounce) {
    const BakeBuffers& b = gi.buffers;
    const std::span<const std::uint32_t> probe_of_sample = std::span<const std::uint32_t>(gi.layout.probe_of_sample).first(gi.sample_scene->luxel_count);
    auto done = gpu.submit([&](VkCommandBuffer cb) {
        record_after_previous_work(cb);
        record_copy_to_host(cb, b.indirect.handle(), b.stats_readback.handle(), b.cell_bytes);
    });
    if (!done) return std::unexpected(done.error());
    stats.bounce_ms[bounce - 1] += *done;
    const auto convergence_start = std::chrono::steady_clock::now();
    note_convergence(stats, b.stats_readback.mapped().first(b.cell_count * sizeof(scene::GpuIrradiance)), probe_of_sample,
                       settings.bounce_statistics, bounce == settings.bounces);
    stats.convergence_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - convergence_start).count();
    return {};
}

/// E_src = E_direct + E_ind for the next bounce (no ambient: it is never bounced).
std::expected<void, scene::BakeError> VkBaker::Impl::next_source(PreparedBake& gi, TimedSubmitter& gpu, std::uint32_t bounce) {
    const BakeBuffers& b = gi.buffers;
    const BakeDescriptorSets& sets = gi.sets;
    const ReconstructionPass& reconstruction = gi.reconstruction;
    const KernelPipelines& compose_kernel = *compose;
    const std::size_t luxel_count = gi.sample_scene->scene.luxels.size();
    const std::uint64_t compose_per_dispatch = capped(max_threads(kComposeWorkgroupSize));
    auto done = gpu.submit([&](VkCommandBuffer cb) {
        record_after_previous_work(cb);
        record_compose(cb, compose_kernel, sets.compose_source, math::Vec3{}, luxel_count, b.cell_count, compose_per_dispatch);
        reconstruction.record(cb, kReconstructSource);
    });
    if (!done) return std::unexpected(done.error());
    stats.bounce_ms[bounce - 1] += *done;
    return {};
}

/// The final composition with the ambient floor (ambient * V with -ao low | high), its reconstruction and readback.
std::expected<void, scene::BakeError> VkBaker::Impl::compose_run_output(PreparedBake& gi, const scene::BakeScene& light, bool ao, TimedSubmitter& gpu) {
    BakeBuffers& b = gi.buffers;
    const BakeDescriptorSets& sets = gi.sets;
    const ReconstructionPass& reconstruction = gi.reconstruction;
    const KernelPipelines& compose_kernel = *compose;
    const std::size_t luxel_count = gi.sample_scene->scene.luxels.size();
    const std::uint64_t compose_per_dispatch = capped(max_threads(kComposeWorkgroupSize));
    auto done = gpu.submit([&](VkCommandBuffer cb) {
        record_after_previous_work(cb);
        if (ao) {
            record_ao_compose(cb, *ao_compose, gi.ao.compose, light.ambient, luxel_count, b.cell_count, compose_per_dispatch);
        } else {
            record_compose(cb, compose_kernel, sets.compose_output, light.ambient, luxel_count, b.cell_count, compose_per_dispatch);
        }
        reconstruction.record(cb, kReconstructOutput);
        record_after_previous_work(cb);
        record_copy_to_host(cb, b.composed.handle(), b.readback.handle(), b.luxel_bytes);
    });
    if (!done) return std::unexpected(done.error());
    stats.final_ms += *done;
    return {};
}

/// The run's fit samples (FitSamples.h): E_direct read back, then collect_style_fit; the fit's statistics.
std::expected<std::vector<math::Vec3>, scene::BakeError> VkBaker::Impl::collect_run_fit(PreparedBake& gi, const scene::BakeScene& light,
                                                                                        std::span<const math::Vec3> output,
                                                                                        std::span<const math::Vec3> first_pass_direct,
                                                                                        const FitCollectReport& first_pass_times, double first_pass_ms,
                                                                                        bool ao, TimedSubmitter& gpu) {
    BakeBuffers& b = gi.buffers;
    const auto fit_start = std::chrono::steady_clock::now();
    FitCollectReport fit_times = first_pass_times;
    auto copied = gpu.submit([&](VkCommandBuffer cb) {
        record_after_previous_work(cb);
        record_copy_to_host(cb, b.direct.handle(), b.readback.handle(), b.luxel_bytes);
    });
    if (!copied) return std::unexpected(copied.error());
    auto direct_light = scene::unpack_irradiance(b.readback.mapped().first(static_cast<std::size_t>(b.luxel_bytes)));
    if (!direct_light) return std::unexpected(direct_light.error());
    fit_times.detail.inputs_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fit_start).count();
    auto values = collect_style_fit(gi, light, output, *direct_light, ao, direct_style_view(b.lights.buffer.handle(), b.emitters), first_pass_direct, 0,
                                    fit_times);
    if (!values) return std::unexpected(values.error());
    stats.fit_point_count = values->size();
    stats.fit_sample_count = fit_times.evaluated;
    stats.fit_ms = first_pass_ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fit_start).count();
    stats.fit_host_ms = fit_times.host_ms;
    stats.fit_gpu_ms = fit_times.gpu_ms;
    stats.fit_collect = fit_times.detail;
    return values;
}

std::expected<scene::BakeResult, scene::BakeError> VkBaker::Impl::light_style_rest(PreparedBake& gi, const scene::BakeScene& light,
                                                                                StyleCallDirect& c) {
    Impl& s = *this;
    const KernelPipelines& cascade_kernel = *s.cascade;
    const auto levels = static_cast<std::uint32_t>(gi.layout.levels.size());
    BakeBuffers& b = gi.buffers;
    const BakeDescriptorSets& sets = gi.sets;
    TimedSubmitter& gpu = c.gpu;
    scene::StageClock& clock = c.clock;
    if (auto done = s.light_style_direct_rest(gi, light, c); !done) return std::unexpected(done.error());

    clock.next("light: bounces");
    // 2. Bounces: every level top-down, split into submissions of bounded ray count.
    if (auto finished = s.finish_record_pass(gi, c.records); !finished) return std::unexpected(finished.error());
    if (b.read_outputs) {
        if (auto zeroed = zero_merged(gpu, b.merged); !zeroed) return std::unexpected(zeroed.error());
    }
    for (std::uint32_t bounce = 1; bounce <= s.settings.bounces; ++bounce) {
        for (std::uint32_t n = levels; n-- > 0;) {
            if (auto merged = s.merge_level(gi, gpu, c.records, cascade_kernel, sets.levels[n], n, bounce, 1); !merged) {
                return std::unexpected(merged.error());
            }
        }
        // The convergence curve on request (VkBakerSettings::bounce_statistics); the last bounce's E_ind always, for the
        // luxels lit indirectly, as a batched run reads it (milestone 35 step 3.2).
        if (s.settings.bounce_statistics || bounce == s.settings.bounces) {
            if (auto noted = s.bounce_statistics(gi, gpu, bounce); !noted) return std::unexpected(noted.error());
        }
        if (bounce < s.settings.bounces) {
            if (auto next = s.next_source(gi, gpu, bounce); !next) return std::unexpected(next.error());
        }
    }

    clock.end();  // prepare_ao reports its own stages
    if (s.settings.ao.on() && !gi.ao.ready()) {
        if (auto made = s.prepare_ao_after_bounces(gi, gpu); !made) return std::unexpected(made.error());
    }
    // -ao low | high compose with it; -ao dirt leaves the composition alone and hands its factor per luxel back
    // with the bake's output (scene::BakeOutput::luxel_factor, applied after the fit; milestones 31.1, 38).
    const bool ao = s.settings.ao.on() && gi.ao.ready() && s.settings.ao.mode != cascade::AoMode::Dirt;

    clock.next("light: final composition, readback");
    // 3. Final composition with the ambient floor, and readback.
    if (auto composed = s.compose_run_output(gi, light, ao, gpu); !composed) return std::unexpected(composed.error());
    clock.next("light: unpack");
    const auto unpack_start = std::chrono::steady_clock::now();
    const std::span<const std::byte> bytes = b.readback.mapped();
    auto result = scene::to_bake_result(bytes.first(static_cast<std::size_t>(b.luxel_bytes)));
    s.stats.unpack_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - unpack_start).count();
    if (!result) return result;
    s.stats.segments_traced = cascade::traced_segments_per_gather(gi.layout) * s.settings.bounces;
    s.stats.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c.wall_start).count();
    result->diagnostics.bounces = s.settings.bounces;
    result->diagnostics.cascade_levels = levels;
    result->diagnostics.segments_traced = s.stats.segments_traced;
    result->diagnostics.segments_replayed = s.stats.segments_replayed;
    result->diagnostics.indirect_luxels = s.stats.indirect_luxels;
    result->diagnostics.gpu_milliseconds = s.stats.total_gpu_ms;

    // The lightmap fit's samples (FitSamples.h): the indirect light per luxel is the output less the
    // reconstructed direct light and the ambient.
    clock.end();
    if (c.fit) {
        clock.next("light: fit samples");
        auto values = s.collect_run_fit(gi, light, result->irradiance, c.first_pass_direct, c.first_pass_times, c.first_pass_ms, ao, gpu);
        if (!values) return std::unexpected(values.error());
        s.keep_fit_values(*result, std::move(*values));
    }
    clock.end();
    return result;
}

std::expected<scene::BakeResult, scene::BakeError> VkBaker::Impl::light_style(PreparedBake& gi, const scene::BakeScene& light) {
    // The lights, texture lights, sky and ambient are `light`'s; the geometry is the prepared one
    // (`light` is a style layer of the prepared scene, scene/LightStyles.h). A level whose hit
    // records exist replays them in every bounce; the first gather of the prepared bake records.
    auto call = light_style_direct(gi, light);
    if (!call) return std::unexpected(call.error());
    return light_style_rest(gi, light, **call);
}

std::expected<scene::BakeResult, scene::BakeError> VkBaker::Impl::bake_bounced(const scene::SampleScene& sample_scene) {
    const auto wall_start = std::chrono::steady_clock::now();
    auto gi = prepare_bake(sample_scene);
    if (!gi) return std::unexpected(gi.error());
    std::vector<scene::StageTime> dirt_stages;
    if (auto made = prepare_dirt(**gi, dirt_stages); !made) return std::unexpected(made.error());
    const double prepare_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_start).count();
    auto result = light_style(**gi, sample_scene.scene);
    this->stats.stages.insert(this->stats.stages.begin(), dirt_stages.begin(), dirt_stages.end());
    this->stats.prepare_ms = prepare_ms;
    // The wall time of a single bake includes its preparation (layout, uploads).
    this->stats.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_start).count();
    return result;
}

std::expected<void, scene::BakeError> VkBaker::Impl::upload_style_sources(PreparedBake& gi, const scene::BakeScene& light) {
    // The light data of `light` (a style layer of the prepared scene) replaces the previous style's:
    // its lights and texture lights (the direct pass's descriptor set is rebuilt over them) and its sky.
    const Impl& s = *this;
    const auto fail = [](const VulkanError& e) { return std::unexpected(to_bake_error(e)); };
    BakeBuffers& b = gi.buffers;
    auto lights = upload_array<scene::GpuLight>(s.context, scene::pack_lights(light.lights), "the lights");
    if (!lights) return fail(lights.error());
    auto emitters = upload_direct_emitters(s.context, light, gi.sample_scene->scene.luxels);
    if (!emitters) return fail(emitters.error());
    b.lights = std::move(*lights);
    b.emitters = std::move(*emitters);
    if (auto r = gi.sets.direct_pool.reset(); !r) return fail(r.error());
    const auto bindings = direct_bindings(b.nodes.buffer.handle(), b.triangles.buffer.handle(), b.luxels.buffer.handle(),
                                          b.lights.buffer.handle(), b.direct.handle(), b.emitters, b.shading.buffer.handle());
    auto set = gi.sets.direct_pool.allocate(s.direct.set_layout(), bindings);
    if (!set) return fail(set.error());
    gi.sets.direct = *set;
    b.cascade.base.sky_radiance[0] = light.sky_radiance.x;
    b.cascade.base.sky_radiance[1] = light.sky_radiance.y;
    b.cascade.base.sky_radiance[2] = light.sky_radiance.z;
    return {};
}

void VkBaker::Impl::CallDeleter::operator()(StyleCallDirect* call) const noexcept { delete call; }

}  // namespace hlradc::baker
