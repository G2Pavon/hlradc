#include <baker/VkBaker.h>

// The batched GI run (milestone 13; split from VkBakerLight.cpp in milestone 22 step 5.2): up to
// kMaxBatchStyles lightstyles of one prepared bake share each cascade gather (VkBaker::light_batch;
// the single-style run is VkBakerLight.cpp's light_style, the schedule VkBakerStyles.cpp's StylesBake).

#include "ShadowAaPass.h"
#include "BackgroundSubmissions.h"
#include "CommandRecording.h"
#include "DirectFamilyProfile.h"
#include "DirectPass.h"
#include "FitSamples.h"
#include "SubmissionMeter.h"
#include "BakeResources.h"
#include "PreparedBake.h"
#include "LightSteps.h"

#include <baker/kernels/AoKernel.h>
#include "RecordPass.h"
#include "VkBakerImpl.h"

#include <baker/kernels/CascadeKernel.h>
#include <baker/kernels/ComposeKernel.h>

#include <cascade/CascadeTwin.h>
#include <parallel/ParallelFor.h>
#include <scene/GpuPacking.h>
#include <scene/StageClock.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <optional>

namespace hlradc::baker {

/// What a batch's direct light (batch_style_start, batch_style_finish) hands the rest of the run: each style's reconstructed E_direct and its early fit first pass (with the
/// lightmap fit), and their times.
struct VkBaker::Impl::BatchDirect {
    std::vector<std::vector<math::Vec3>> style_direct;
    std::vector<std::vector<math::Vec3>> style_first_pass;
    FitCollectReport first_pass_times;
    double first_pass_ms{0.0};
    double keep_direct_ms{0.0};
};

/// light_batch cut at its bounces (milestone 39 step 2.6): what its direct stage leaves for the rest of it.
struct VkBaker::Impl::BatchCallDirect {
    BatchCallDirect(const VulkanContext& context, VkBakeStats& stats, std::chrono::steady_clock::time_point start)
        : wall_start(start), gpu(context, stats), clock(stats.stages) {}
    std::chrono::steady_clock::time_point wall_start;
    TimedSubmitter gpu;
    scene::StageClock clock;
    RecordPassState records;
    bool fit{false};
    BatchDirect per_style;
    BatchStyleStart first;  ///< The first style's start (its kinks, the layout placed): the cut.
    bool direct_done{false};  ///< light_batch_direct_rest ran.
};

namespace {

/// Every style's sky radiance in its slot of the push constants (upload_style_sources wrote only slot 0, for the last style); a
/// sky beyond the slots that carry one (kBatchSkySlots) is an error.
std::expected<void, scene::BakeError> set_batch_skies(std::span<const scene::BakeScene> lights, BakeBuffers& b) {
    const auto styles = static_cast<std::uint32_t>(lights.size());
    for (std::uint32_t st = kBatchSkySlots; st < styles; ++st) {
        const math::Vec3& sky = lights[st].sky_radiance;
        if (sky.x != 0.0f || sky.y != 0.0f || sky.z != 0.0f) {
            return std::unexpected(invalid_scene("a lightstyle batch carries its sky style beyond the sky slots"));
        }
    }
    for (std::uint32_t st = 0; st < kBatchSkySlots; ++st) {
        const math::Vec3 sky = st < styles ? lights[st].sky_radiance : math::Vec3{};
        float* slot = b.cascade.base.sky_of_style(st);
        slot[0] = sky.x;
        slot[1] = sky.y;
        slot[2] = sky.z;
        slot[3] = 0.0f;
    }
    return {};
}

/// A style's E_direct reconstructed and packed into the batch as E_direct and as the first bounce source.
std::function<void(VkCommandBuffer)> batch_to_source(const ReconstructionPass& reconstruction, const KernelPipelines& interleave_kernel,
                                                     const BatchBuffers& batch, std::uint32_t styles, std::uint32_t st, std::size_t luxel_count,
                                                     std::uint64_t per_dispatch) {
    return [&reconstruction, &interleave_kernel, &batch, styles, st, luxel_count, per_dispatch](VkCommandBuffer cb) {
        reconstruction.record(cb, kReconstructDirect);
        record_after_previous_work(cb);
        record_interleave(cb, interleave_kernel, batch.interleave_direct, styles, st, luxel_count, per_dispatch);
        record_interleave(cb, interleave_kernel, batch.interleave_direct_source, styles, st, luxel_count, per_dispatch);
    };
}

}  // namespace

std::expected<void, scene::BakeError> VkBaker::Impl::keep_batch_direct(PreparedBake& gi, TimedSubmitter& gpu, BatchDirect& out, std::uint32_t st) {
    const BakeBuffers& b = gi.buffers;
    const auto keep_start = std::chrono::steady_clock::now();
    auto copied = gpu.submit([&](VkCommandBuffer cb) {
        record_after_previous_work(cb);
        record_copy_to_host(cb, b.direct.handle(), b.readback.handle(), b.luxel_bytes);
    });
    if (!copied) return std::unexpected(copied.error());
    auto direct_light = scene::unpack_irradiance(b.readback.mapped().first(static_cast<std::size_t>(b.luxel_bytes)));
    if (!direct_light) return std::unexpected(direct_light.error());
    out.style_direct[st] = std::move(*direct_light);  // every sample (C1 reads the footprint sub-samples)
    out.keep_direct_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - keep_start).count();
    return {};
}

/// 1. Each style's direct lighting (no ambient), reconstructed, packed into the batch as E_direct and as the first
/// bounce source. With the lightmap fit, each style's reconstructed direct light is also kept (its indirect light per
/// luxel is the output less it and the ambient: FitSamples.h). Per style in two parts (milestone 39 step 2.6: a batch
/// may be cut after its first style's kinks, where the bake's layout is placed): its start ...
std::expected<VkBaker::Impl::BatchStyleStart, scene::BakeError> VkBaker::Impl::batch_style_start(PreparedBake& gi, BatchBuffers& batch,
                                                                                              std::span<const scene::BakeScene> lights,
                                                                                              TimedSubmitter& gpu, bool fit, BatchDirect& out,
                                                                                              std::uint32_t st) {
    Impl& s = *this;
    const auto styles = static_cast<std::uint32_t>(lights.size());
    const scene::BakeScene& light = lights[st];
    if (st == 0) {
        out.style_direct.resize(fit ? styles : 0);
        out.style_first_pass.resize(fit ? styles : 0);  // the fit's first pass, when evaluated early
    }
    if (auto used = upload_style_sources(gi, light); !used) return std::unexpected(used.error());
    // The style's E_direct reconstructed and packed into the batch (after the shadow anti-aliasing when it runs).
    const auto to_batch = batch_to_source(gi.reconstruction, *s.interleave, batch, styles, st, gi.sample_scene->scene.luxels.size(),
                                          s.capped(s.max_threads(kInterleaveWorkgroupSize)));
    auto push = s.run_direct_pass(gi, light, gpu, to_batch);
    if (!push) return std::unexpected(push.error());
    BatchStyleStart started{*push, {}};
    if (fit && !gi.shadow_aa) {
        if (auto kept = keep_batch_direct(gi, gpu, out, st); !kept) return std::unexpected(kept.error());
    }
    if (gi.shadow_aa) {
        // The bake's first style places the fit's layout from its kinks (place_fit_samples): slot 0 of the bake's
        // first light call.
        auto found = s.find_kinks(gi, gpu, fit, out.first_pass_times, out.first_pass_ms);
        if (!found) return std::unexpected(found.error());
        started.kinks = std::move(*found);
    }
    return started;
}

/// ... and the rest: the anti-aliasing's rest, the packing, the kept E_direct.
std::expected<void, scene::BakeError> VkBaker::Impl::batch_style_finish(PreparedBake& gi, BatchBuffers& batch, std::span<const scene::BakeScene> lights,
                                                                       TimedSubmitter& gpu, bool fit, BatchDirect& out, std::uint32_t st,
                                                                       BatchStyleStart& started) {
    Impl& s = *this;
    if (!gi.shadow_aa) return {};
    const auto styles = static_cast<std::uint32_t>(lights.size());
    const auto to_batch = batch_to_source(gi.reconstruction, *s.interleave, batch, styles, st, gi.sample_scene->scene.luxels.size(),
                                          s.capped(s.max_threads(kInterleaveWorkgroupSize)));
    auto anti_aliased = s.anti_alias_kinks(gi, lights[st], gpu, started.push, fit, std::move(started.kinks), out.first_pass_times, out.first_pass_ms);
    if (!anti_aliased) return std::unexpected(anti_aliased.error());
    if (fit) out.style_first_pass[st] = std::move(anti_aliased->first_pass);
    if (st == 0) s.last_kink_luxels = std::move(anti_aliased->kinks);
    if (auto done = s.finish_direct(gpu, to_batch); !done) return std::unexpected(done.error());
    if (fit) {
        if (auto kept = keep_batch_direct(gi, gpu, out, st); !kept) return std::unexpected(kept.error());
    }
    return {};
}

std::expected<VkBaker::Impl::BatchCallPtr, scene::BakeError> VkBaker::Impl::light_batch_direct(PreparedBake& gi, BatchBuffers& batch,
                                                                                               std::span<const scene::BakeScene> lights) {
    Impl& s = *this;
    // The batch buffers hold batch.styles styles; a smaller chunk runs in them with its own stride
    // (the stride is the kernels' S, the buffers need only be large enough; M14 1.2).
    const auto styles = static_cast<std::uint32_t>(lights.size());
    if (styles < 2 || styles > batch.styles || !s.cascade_batch[styles] || !s.interleave) {
        return std::unexpected(invalid_scene("a lightstyle batch of " + std::to_string(styles) + " styles does not fit its buffers or kernels"));
    }
    const scene::BakeScene& scene = gi.sample_scene->scene;
    const auto wall_start = std::chrono::steady_clock::now();

    s.begin_run_stats(gi);
    s.stats.batch_styles = styles;
    s.stats.batch_bytes = batch.bytes;
    s.last_kink_luxels.clear();
    BatchCallPtr call(new BatchCallDirect(s.context, s.stats, wall_start));
    BatchCallDirect& c = *call;
    c.clock.next("light: setup");
    s.start_record_pass(gi, c.gpu, c.records);

    c.clock.next("light: direct, anti-aliasing, fit first pass");
    // 1. Each style's direct lighting (batch_style_start, batch_style_finish): the first style's start here.
    c.fit = s.settings.collect_fit_samples && !scene.fit_topology.empty();
    auto first = s.batch_style_start(gi, batch, lights, c.gpu, c.fit, c.per_style, 0);
    if (!first) return std::unexpected(first.error());
    c.first = std::move(*first);
    return call;
}

std::expected<void, scene::BakeError> VkBaker::Impl::light_batch_direct_rest(PreparedBake& gi, BatchBuffers& batch,
                                                                            std::span<const scene::BakeScene> lights, BatchCallDirect& c) {
    if (c.direct_done) return {};
    c.direct_done = true;
    // The direct light's rest: the first style's, then every other style's whole; then the batch's skies.
    const auto styles = static_cast<std::uint32_t>(lights.size());
    if (auto done = batch_style_finish(gi, batch, lights, c.gpu, c.fit, c.per_style, 0, c.first); !done) return std::unexpected(done.error());
    for (std::uint32_t st = 1; st < styles; ++st) {
        auto started = batch_style_start(gi, batch, lights, c.gpu, c.fit, c.per_style, st);
        if (!started) return std::unexpected(started.error());
        if (auto done = batch_style_finish(gi, batch, lights, c.gpu, c.fit, c.per_style, st, *started); !done) return std::unexpected(done.error());
    }
    return set_batch_skies(lights, gi.buffers);
}

std::expected<void, scene::BakeError> VkBaker::Impl::batch_last_bounce(PreparedBake& gi, BatchBuffers& batch, std::span<const scene::BakeScene> lights,
                                                                      TimedSubmitter& gpu, std::uint32_t bounce, std::vector<std::size_t>& indirect_luxels) {
    const scene::SampleScene& sample_scene = *gi.sample_scene;
    BakeBuffers& b = gi.buffers;
    const auto styles = static_cast<std::uint32_t>(lights.size());
    // The luxels each style lights indirectly (the single-style run's statistic, which the
    // CLI prints for style 0): the interleaved E_ind of the last bounce, read back once.
    auto done = gpu.submit([&](VkCommandBuffer cb) {
        record_after_previous_work(cb);
        record_copy_to_host(cb, batch.indirect.handle(), batch.indirect_readback.handle(), b.cell_bytes * styles);
    });
    if (!done) return std::unexpected(done.error());
    stats.bounce_ms[bounce - 1] += *done;
    const auto convergence_start = std::chrono::steady_clock::now();
    const auto cells_e = scene::unpack_irradiance(batch.indirect_readback.mapped().first(b.cell_count * 16u * styles));
    if (!cells_e) return std::unexpected(cells_e.error());
    const std::span<const std::uint32_t> probe_of_sample =
        std::span<const std::uint32_t>(gi.layout.probe_of_sample).first(sample_scene.luxel_count);
    indirect_luxels.assign(styles, 0);
    for (const std::uint32_t c : probe_of_sample) {
        for (std::uint32_t st = 0; st < styles; ++st) {
            const math::Vec3& e = (*cells_e)[static_cast<std::size_t>(c) * styles + st];
            if (e.x > 0.0f || e.y > 0.0f || e.z > 0.0f) ++indirect_luxels[st];
        }
    }
    stats.convergence_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - convergence_start).count();
    return {};
}

/// The batch's AO composition set (its own pool), made on first use.
std::expected<void, scene::BakeError> VkBaker::Impl::make_batch_ao_compose(PreparedBake& gi, BatchBuffers& batch) {
    auto ao_pool = DescriptorPool::create(context, 1, kAoComposeKernel.binding_count);
    if (!ao_pool) return std::unexpected(to_bake_error(ao_pool.error()));
    batch.ao_pool.emplace(std::move(*ao_pool));
    auto set = allocate_ao_compose_set(*batch.ao_pool, *ao_compose, batch.direct.handle(), batch.indirect.handle(),
                                       gi.buffers.probe_of_sample.buffer.handle(), gi.buffers.composed.handle(), gi.ao);
    if (!set) return std::unexpected(to_bake_error(set.error()));
    batch.ao_compose = *set;
    return {};
}

std::expected<std::vector<scene::BakeResult>, scene::BakeError> VkBaker::Impl::compose_batch_outputs(PreparedBake& gi, BatchBuffers& batch,
                                                                                                    std::span<const scene::BakeScene> lights,
                                                                                                    TimedSubmitter& gpu, bool ao) {
    BakeBuffers& b = gi.buffers;
    const KernelPipelines& compose_kernel = *compose;
    const ReconstructionPass& reconstruction = gi.reconstruction;
    const auto styles = static_cast<std::uint32_t>(lights.size());
    const std::size_t luxel_count = gi.sample_scene->scene.luxels.size();
    const std::uint64_t compose_per_dispatch = capped(max_threads(kComposeWorkgroupSize));
    std::vector<scene::BakeResult> results;
    results.reserve(styles);
    for (std::uint32_t st = 0; st < styles; ++st) {
        auto done = gpu.submit([&](VkCommandBuffer cb) {
            record_after_previous_work(cb);
            if (ao) {
                record_ao_compose(cb, *ao_compose, batch.ao_compose, lights[st].ambient, luxel_count, b.cell_count,
                                  compose_per_dispatch, styles, st);
            } else {
                record_compose(cb, compose_kernel, batch.compose_output, lights[st].ambient, luxel_count, b.cell_count,
                               compose_per_dispatch, styles, st);
            }
            reconstruction.record(cb, kReconstructOutput);
            record_after_previous_work(cb);
            record_copy_to_host(cb, b.composed.handle(), b.readback.handle(), b.luxel_bytes);
        });
        if (!done) return std::unexpected(done.error());
        stats.final_ms += *done;
        const auto unpack_start = std::chrono::steady_clock::now();
        auto result = scene::to_bake_result(b.readback.mapped().first(static_cast<std::size_t>(b.luxel_bytes)));
        stats.unpack_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - unpack_start).count();
        if (!result) return std::unexpected(result.error());
        results.push_back(std::move(*result));
    }
    return results;
}

/// The lightmap fit's samples of each style (FitSamples.h), with the refined cells of the bake's first style (the same
/// layout for every style): each style's light data uploaded again (without a sample list), then collect_style_fit.
std::expected<std::vector<std::vector<math::Vec3>>, scene::BakeError> VkBaker::Impl::collect_batch_fit(PreparedBake& gi,
                                                                      std::span<const scene::BakeScene> lights,
                                                                      std::span<const scene::BakeResult> results,
                                                                      std::span<const std::vector<math::Vec3>> style_direct,
                                                                      std::span<const std::vector<math::Vec3>> style_first_pass,
                                                                      const FitCollectReport& first_pass_times, double first_pass_ms, double keep_direct_ms, bool ao) {
    const auto styles = static_cast<std::uint32_t>(lights.size());
    const auto fit_start = std::chrono::steady_clock::now();
    FitCollectReport fit_times = first_pass_times;
    fit_times.detail.inputs_ms += keep_direct_ms;
    const SubmissionTimer lights_timer(context);  // the styles' light uploads: wall against GPU time (milestone 24 phase 0.2)
    std::vector<std::vector<math::Vec3>> values;
    values.reserve(styles);
    for (std::uint32_t st = 0; st < styles; ++st) {
        // The style's light data again, without a sample list (milestone 24 step S1: upload_style_sources uploaded
        // the luxels' own set indices too and rebuilt the direct pass's descriptor set, for nobody; the
        // prepared bake keeps the last style's lights from the direct passes above, as before).
        const auto lights_start = std::chrono::steady_clock::now();
        SubmissionMeter light_uploads{&lights_timer};
        VulkanExpected<StyleLightBuffers> style = std::unexpected(VulkanError{});
        {
            const RunMeterScope metered(context, light_uploads);
            style = upload_direct_style(context, lights[st]);
        }
        if (!style) return std::unexpected(to_bake_error(style.error()));
        const double lights_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - lights_start).count();
        fit_times.detail.upload_ms += lights_ms;
        fit_times.detail.emitters_ms += lights_ms;
        fit_times.detail.upload_run_ms += light_uploads.wall_ms;
        fit_times.detail.upload_run_gpu_ms += light_uploads.gpu_ms;
        fit_times.detail.upload_runs += light_uploads.runs;
        fit_times.detail.runs_behind += light_uploads.behind;
        auto style_values = collect_style_fit(gi, lights[st], results[st].irradiance, style_direct[st], ao, style->view(), style_first_pass[st], st,
                                              fit_times);
        if (!style_values) return std::unexpected(style_values.error());
        values.push_back(std::move(*style_values));
    }
    stats.fit_point_count = current.fit_samples ? current.fit_samples->layout.points.size() : 0;
    stats.fit_sample_count = fit_times.evaluated;
    // (With each style's direct readback, keep_direct: it is counted in inputs_ms, and was outside this
    // total until milestone 24 phase 0.4, whose pieces then summed to more than it.)
    stats.fit_ms = first_pass_ms + keep_direct_ms +
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fit_start).count();
    stats.fit_host_ms = fit_times.host_ms;
    stats.fit_gpu_ms = fit_times.gpu_ms;
    stats.fit_collect = fit_times.detail;
    return values;
}

/// Every style's E_src = E_direct + E_ind for the next bounce (no ambient: it is never bounced), reconstructed and packed.
std::expected<void, scene::BakeError> VkBaker::Impl::batch_next_source(PreparedBake& gi, BatchBuffers& batch, std::uint32_t styles, TimedSubmitter& gpu,
                                                                      std::uint32_t bounce) {
    const BakeBuffers& b = gi.buffers;
    const ReconstructionPass& reconstruction = gi.reconstruction;
    const std::size_t luxel_count = gi.sample_scene->scene.luxels.size();
    const std::uint64_t compose_per_dispatch = capped(max_threads(kComposeWorkgroupSize));
    const std::uint64_t interleave_per_dispatch = capped(max_threads(kInterleaveWorkgroupSize));
    auto done = gpu.submit([&](VkCommandBuffer cb) {
        for (std::uint32_t st = 0; st < styles; ++st) {
            record_after_previous_work(cb);
            record_compose(cb, *compose, batch.compose_source, math::Vec3{}, luxel_count, b.cell_count, compose_per_dispatch, styles, st);
            reconstruction.record(cb, kReconstructSource);
            record_after_previous_work(cb);
            record_interleave(cb, *interleave, batch.interleave_source, styles, st, luxel_count, interleave_per_dispatch);
        }
    });
    if (!done) return std::unexpected(done.error());
    stats.bounce_ms[bounce - 1] += *done;
    return {};
}

std::expected<std::vector<scene::BakeResult>, scene::BakeError> VkBaker::Impl::light_batch_rest(PreparedBake& gi, BatchBuffers& batch,
                                                                                              std::span<const scene::BakeScene> lights,
                                                                                              BatchCallDirect& c) {
    Impl& s = *this;
    const auto styles = static_cast<std::uint32_t>(lights.size());
    const KernelPipelines& cascade_kernel = *s.cascade_batch[styles];
    const auto levels = static_cast<std::uint32_t>(gi.layout.levels.size());
    BakeBuffers& b = gi.buffers;
    TimedSubmitter& gpu = c.gpu;
    scene::StageClock& clock = c.clock;
    RecordPassState& records = c.records;
    const BatchDirect& per_style = c.per_style;
    const bool fit = c.fit;

    if (auto done = s.light_batch_direct_rest(gi, batch, lights, c); !done) return std::unexpected(done.error());

    clock.next("light: bounces");
    // 2. Bounces: the shared gather, then every style's E_src = E_direct + E_ind (reconstructed).
    if (auto finished = s.finish_record_pass(gi, records); !finished) return std::unexpected(finished.error());
    if (b.read_outputs) {
        if (auto zeroed = zero_merged(gpu, batch.merged); !zeroed) return std::unexpected(zeroed.error());
    }
    std::vector<std::size_t> indirect_luxels(styles, 0);
    for (std::uint32_t bounce = 1; bounce <= s.settings.bounces; ++bounce) {
        for (std::uint32_t n = levels; n-- > 0;) {
            if (auto merged = s.merge_level(gi, gpu, records, cascade_kernel, batch.levels[n], n, bounce, styles); !merged) {
                return std::unexpected(merged.error());
            }
        }
        if (bounce == s.settings.bounces) {
            if (auto read = s.batch_last_bounce(gi, batch, lights, gpu, bounce, indirect_luxels); !read) return std::unexpected(read.error());
        }
        if (bounce < s.settings.bounces) {
            if (auto next = s.batch_next_source(gi, batch, styles, gpu, bounce); !next) return std::unexpected(next.error());
        }
    }

    clock.end();  // prepare_ao reports its own stages
    if (s.settings.ao.on() && !gi.ao.ready()) {
        if (auto made = s.prepare_ao_after_bounces(gi, gpu); !made) return std::unexpected(made.error());
    }
    const bool ao = s.settings.ao.on() && gi.ao.ready() && s.settings.ao.mode != cascade::AoMode::Dirt;  // dirt: after the fit (31.1)
    if (ao && batch.ao_compose == VK_NULL_HANDLE) {
        if (auto made = s.make_batch_ao_compose(gi, batch); !made) return std::unexpected(made.error());
    }

    clock.next("light: final composition, readback");
    // 3. Each style's final composition with its ambient floor, and readback.
    auto composed = s.compose_batch_outputs(gi, batch, lights, gpu, ao);
    if (!composed) return std::unexpected(composed.error());
    std::vector<scene::BakeResult> results = std::move(*composed);
    s.stats.segments_traced = cascade::traced_segments_per_gather(gi.layout) * s.settings.bounces;
    s.stats.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c.wall_start).count();
    for (scene::BakeResult& result : results) {
        result.diagnostics.bounces = s.settings.bounces;
        result.diagnostics.cascade_levels = levels;
        result.diagnostics.segments_traced = s.stats.segments_traced;
        result.diagnostics.segments_replayed = s.stats.segments_replayed;
        result.diagnostics.gpu_milliseconds = s.stats.total_gpu_ms / static_cast<double>(styles);  // each style's share
        result.diagnostics.indirect_luxels = indirect_luxels[static_cast<std::size_t>(&result - results.data())];
    }
    clock.end();
    // The lightmap fit's samples of each style (FitSamples.h), with the refined cells of the bake's
    // first style (the same layout for every style).
    if (fit) {
        clock.next("light: fit samples");
        auto values = s.collect_batch_fit(gi, lights, results, per_style.style_direct, per_style.style_first_pass, per_style.first_pass_times,
                                          per_style.first_pass_ms, per_style.keep_direct_ms, ao);
        if (!values) return std::unexpected(values.error());
        for (std::uint32_t st = 0; st < styles; ++st) s.keep_fit_values(results[st], std::move((*values)[st]));
    }
    return results;
}

std::expected<std::vector<scene::BakeResult>, scene::BakeError> VkBaker::Impl::light_batch(
    PreparedBake& gi, BatchBuffers& batch, std::span<const scene::BakeScene> lights) {
    // The lightstyles of `lights` (style layers of the prepared scene, none with a sky dome: the
    // sky radiance is one push constant) in one light call. Per style, its own direct pass,
    // composition, reconstruction and readback (the single-style kernels, on the per-style scratch
    // buffers); shared, the cascade gather, which shades every hit once per style from the
    // interleaved buffers (include/cascade_batch.glsl). Every style's result is bit-identical to its
    // own light_style.
    auto call = light_batch_direct(gi, batch, lights);
    if (!call) return std::unexpected(call.error());
    return light_batch_rest(gi, batch, lights, **call);
}

void VkBaker::Impl::CallDeleter::operator()(BatchCallDirect* call) const noexcept { delete call; }

}  // namespace hlradc::baker
