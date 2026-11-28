#include "LightSteps.h"

#include "AoPass.h"
#include "ShadowAaPass.h"
#include "DirectFamilyProfile.h"
#include "DirectPass.h"
#include "FitSamples.h"
#include "PreparedBake.h"
#include "VkBakerImpl.h"

#include <baker/kernels/ShadowAaKernel.h>
#include <baker/kernels/CascadeKernel.h>
#include <baker/kernels/DirectKernel.h>
#include <parallel/ParallelFor.h>
#include <scene/StageClock.h>

#include <chrono>
#include <functional>

namespace hlradc::baker {

void VkBaker::Impl::begin_run_stats(const PreparedBake& gi) {
    stats = VkBakeStats{};
    stats.cached_levels = gi.cached_levels;
    stats.record_cache_bytes = gi.record_cache_bytes;
    stats.primitive_records_packed = gi.prepare_stats.primitive_records_packed;
    stats.level_segments = gi.prepare_stats.level_segments;
    stats.level_unbounded_segments = gi.prepare_stats.level_unbounded_segments;
    stats.level_cached = gi.prepare_stats.level_cached;
    stats.upload_bytes = gi.prepare_stats.upload_bytes;
    stats.sample_bytes = gi.prepare_stats.sample_bytes;
    stats.merged_bytes = gi.prepare_stats.merged_bytes;
    stats.readback_bytes = gi.prepare_stats.readback_bytes;
    const auto levels = static_cast<std::uint32_t>(gi.layout.levels.size());
    stats.levels = levels;
    stats.level_ms.assign(levels, 0.0);
    stats.bounce_ms.assign(settings.bounces, 0.0);
}

void VkBaker::Impl::start_record_pass(PreparedBake& gi, TimedSubmitter& gpu, RecordPassState& records) {
    // The record pass needs only the geometry (VkBakerSettings::background_record_pass): its submissions
    // run while the host works on this style's direct light and the fit's first pass, and whatever is
    // left before the first bounce (BackgroundSubmissions.h). The same records: no result changes.
    // With BakeBuffers::read_outputs (speed plan S2) the pass runs bottom-up and lists the read outputs of every
    // level >= 1 before the first bounce; only those are recorded and merged.
    records.recorded_early.assign(gi.layout.levels.size(), false);
    if (settings.record_pass && cascade_record && settings.bounces > 0) {
        records.pass.emplace(*cascade_record, gi.buffers, gi.sets, gi.recorded, gi.read_list_sizes, gpu, stats, settings.max_segments_per_submission,
                             capped(max_threads(kCascadeWorkgroupSize)));
        if (records.pass->empty()) records.pass.reset();
    }
    if (records.pass && settings.background_record_pass) {
        records.background.emplace(context);
        records.pass->queue(*records.background);
        records.background->attach();
    }
}

std::expected<void, scene::BakeError> VkBaker::Impl::finish_record_pass(PreparedBake& gi, RecordPassState& records) {
    if (!records.pass || !(records.background || gi.buffers.read_outputs)) return {};
    if (records.background) {
        if (auto drained = records.background->drain(); !drained) return std::unexpected(to_bake_error(drained.error()));
    } else if (auto ran = records.pass->run(); !ran) {
        return std::unexpected(ran.error());
    }
    for (std::uint32_t n = 0; n < records.recorded_early.size(); ++n) {
        if (records.pass->levels()[n]) records.recorded_early[n] = gi.recorded[n] = true;
    }
    return {};
}

std::expected<DirectPushConstants, scene::BakeError> VkBaker::Impl::run_direct_pass(PreparedBake& gi, const scene::BakeScene& light, TimedSubmitter& gpu,
                                                                                    const std::function<void(VkCommandBuffer)>& finish) {
    // Direct lighting without the ambient floor (it is added once, at the end): one submission unless the texture
    // lights' shadow rays need several (DirectPass.h); the last one also runs `finish` when no anti-aliasing follows.
    const scene::BakeScene& scene = gi.sample_scene->scene;
    const std::size_t luxel_count = scene.luxels.size();
    const BakeBuffers& b = gi.buffers;
    const std::uint64_t direct_per_dispatch = capped(max_threads(kDirectWorkgroupSize));
    DirectPushConstants push;
    push.light_count = static_cast<std::uint32_t>(light.lights.size());
    push.node_count = static_cast<std::uint32_t>(gi.bvh->nodes.size());
    push.emitter_count = b.emitters.emitter_count;
    for (const SampleRange& range : direct_submissions(luxel_count, light.lights.size(), b.emitters, settings.max_direct_rays_per_submission)) {
        const std::uint64_t first = range.first;
        const std::uint64_t count = range.count;
        const bool last_range = first + count >= luxel_count;
        if (auto* family = context.core()->direct_family_profile) {
            auto measured = family->measure_direct(family->base, direct, scene.profile, gi.sets.direct, push, range, direct_per_dispatch);
            if (!measured) return std::unexpected(to_bake_error(measured.error()));
        }
        auto done = gpu.submit([&](VkCommandBuffer cb) {
            record_after_previous_work(cb);
            record_direct_lighting(cb, direct, scene.profile, gi.sets.direct, push, first, count, direct_per_dispatch);
            if (last_range && !gi.shadow_aa) finish(cb);
        });
        if (!done) return std::unexpected(done.error());
        stats.direct_ms += *done;
    }
    return push;
}

FitSamples& VkBaker::Impl::place_fit_samples(const scene::SampleScene& sample_scene, std::span<const std::uint32_t> kink_luxels, FitCollectReport* times) {
    if (!current.fit_refined) {
        LapTimer lap;
        current.fit_refined = fit_refined_cells(sample_scene, kink_luxels);
        note_fit_flags(kink_luxels, sample_scene.luxel_count);
        if (times != nullptr) times->detail.refine_ms += lap.ms();
    }
    FitSamples& samples = current.fit_samples ? *current.fit_samples : current.fit_samples.emplace();
    ensure_fit_layout(sample_scene, *current.fit_refined, samples, times);
    return samples;
}

std::expected<std::vector<std::uint32_t>, scene::BakeError> VkBaker::Impl::find_kinks(PreparedBake& gi, TimedSubmitter& gpu, bool fit,
                                                                                      FitCollectReport& first_pass_times, double& first_pass_ms) {
    const scene::SampleScene& sample_scene = *gi.sample_scene;
    BakeBuffers& b = gi.buffers;
    const std::uint64_t per_dispatch = capped(max_threads(kShadowAaWorkgroupSize));
    const ShadowAaSubmit submit = [&](const std::function<void(VkCommandBuffer)>& record) { return gpu.submit(record); };
    auto found = detect_shadow_kinks(context, *kinks, *gi.shadow_aa, b.luxels.buffer.handle(), b.direct.handle(), sample_scene.scene.profile,
                                     settings, per_dispatch, submit);
    if (!found) return std::unexpected(found.error());
    stats.shadow_aa_luxels += found->luxels.size();
    stats.shadow_aa_ms += found->gpu_ms;
    if (fit) {
        const auto place_start = std::chrono::steady_clock::now();
        place_fit_samples(sample_scene, found->luxels, &first_pass_times);
        first_pass_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - place_start).count();
    }
    return std::move(found->luxels);
}

std::expected<VkBaker::Impl::FirstPass, scene::BakeError> VkBaker::Impl::fit_first_pass(const scene::SampleScene& sample_scene, const scene::BakeScene& light,
                                                                                       FitSamples& samples, std::span<const std::uint32_t> kink_luxels,
                                                                                       const FitEvalInputs& gpu, VkBuffer irradiance,
                                                                                       const ShadowAaSubmit& submit, FitCollectReport& times) {
    auto values = evaluate_fit_first_pass(context, direct, capped(max_threads(kDirectWorkgroupSize)), settings.max_direct_rays_per_submission, sample_scene,
                                          light, *current.fit_refined, gpu, samples, &times);
    if (!values) return std::unexpected(values.error());
    FirstPass out{std::move(*values), {}};
    LapTimer lap;
    const auto means = fit_cell_means(samples.layout, sample_scene.scene, out.direct, kink_luxels, settings.shadow_aa_width, out.refine);
    times.detail.means_ms += lap.ms();
    auto patched = patch_luxel_values(context, irradiance, means, submit);
    if (!patched) return std::unexpected(patched.error());
    times.detail.patch_ms += lap.ms();
    return out;
}

std::expected<VkBaker::Impl::AntiAliasedDirect, scene::BakeError> VkBaker::Impl::anti_alias_kinks(PreparedBake& gi, const scene::BakeScene& light,
                                                                                                  TimedSubmitter& gpu, const DirectPushConstants& push,
                                                                                                  bool fit, std::vector<std::uint32_t> found,
                                                                                                  FitCollectReport& first_pass_times,
                                                                                                  double& first_pass_ms) {
    const scene::SampleScene& sample_scene = *gi.sample_scene;
    const scene::BakeScene& scene = sample_scene.scene;
    BakeBuffers& b = gi.buffers;
    const std::uint64_t per_dispatch = capped(max_threads(kShadowAaWorkgroupSize));
    const ShadowAaSubmit submit = [&](const std::function<void(VkCommandBuffer)>& record) { return gpu.submit(record); };
    AntiAliasedDirect out;
    std::vector<std::uint32_t> refine = found;
    if (fit) {
        // With the lightmap fit, a kink whose cell the fit evaluates in full takes the mean of its sub-points (the
        // fit's first pass, evaluated now and kept for the style's samples) instead of the anti-aliasing kernel
        // (milestone 18 step 1.B').
        const auto first_pass_start = std::chrono::steady_clock::now();
        FitSamples& samples = place_fit_samples(sample_scene, found, &first_pass_times);  // placed by find_kinks
        const FitEvalInputs inputs{b.nodes.buffer.handle(), b.triangles.buffer.handle(), direct_style_view(b.lights.buffer.handle(), b.emitters),
                                   static_cast<std::uint32_t>(gi.bvh->nodes.size())};
        auto first = fit_first_pass(sample_scene, light, samples, found, inputs, b.direct.handle(), submit, first_pass_times);
        if (!first) return std::unexpected(first.error());
        out.first_pass = std::move(first->direct);
        refine = std::move(first->refine);
        first_pass_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - first_pass_start).count();
    }
    const auto bindings = direct_bindings(b.nodes.buffer.handle(), b.triangles.buffer.handle(), b.luxels.buffer.handle(), b.lights.buffer.handle(),
                                          b.direct.handle(), b.emitters, b.shading.buffer.handle());
    auto refined = refine_shadow_aa(context, *shadow_aa, *gi.shadow_aa, b.direct.handle(), bindings, push, scene.profile, settings,
                                    light.lights.size() + b.emitters.total_points, per_dispatch, submit, refine);
    if (!refined) return std::unexpected(refined.error());
    stats.shadow_aa_ms += *refined;
    out.kinks = std::move(found);
    return out;
}

std::expected<VkBaker::Impl::AntiAliasedDirect, scene::BakeError> VkBaker::Impl::anti_alias_direct(PreparedBake& gi, const scene::BakeScene& light,
                                                                                                   TimedSubmitter& gpu, const DirectPushConstants& push,
                                                                                                   bool fit, FitCollectReport& first_pass_times,
                                                                                                   double& first_pass_ms) {
    auto kinks_found = find_kinks(gi, gpu, fit, first_pass_times, first_pass_ms);
    if (!kinks_found) return std::unexpected(kinks_found.error());
    return anti_alias_kinks(gi, light, gpu, push, fit, std::move(*kinks_found), first_pass_times, first_pass_ms);
}

std::expected<void, scene::BakeError> VkBaker::Impl::finish_direct(TimedSubmitter& gpu, const std::function<void(VkCommandBuffer)>& finish) {
    auto done = gpu.submit([&](VkCommandBuffer cb) {
        record_after_previous_work(cb);
        finish(cb);
    });
    if (!done) return std::unexpected(done.error());
    stats.direct_ms += *done;
    return {};
}

std::expected<std::vector<math::Vec3>, scene::BakeError> VkBaker::Impl::collect_style_fit(PreparedBake& gi, const scene::BakeScene& light,
                                                                                          std::span<const math::Vec3> output,
                                                                                          std::span<const math::Vec3> direct_light, bool ao,
                                                                                          const StyleLightView& view,
                                                                                          std::span<const math::Vec3> first_pass_direct, std::size_t slot,
                                                                                          FitCollectReport& fit_times) {
    const scene::SampleScene& sample_scene = *gi.sample_scene;
    const BakeBuffers& b = gi.buffers;
    // Every sample's indirect light: the output less the reconstructed direct light and the floor (ambient, or
    // ambient * V with ambient occlusion, milestone 30); the scene's luxels, then the footprint sub-samples (C1).
    const auto inputs_start = std::chrono::steady_clock::now();
    const std::size_t n = sample_scene.luxel_count;
    const std::size_t all = std::min(output.size(), direct_light.size());
    std::vector<math::Vec3> indirect(all);
    parallel::parallel_ranges(all, 0, [&](std::size_t first, std::size_t end) {
        if (ao) {
            for (std::size_t i = first; i < end; ++i) indirect[i] = output[i] - direct_light[i] - light.ambient * gi.ao.field->sample[i];
        } else {
            for (std::size_t i = first; i < end; ++i) indirect[i] = output[i] - direct_light[i] - light.ambient;
        }
    }, 65536);
    fit_times.detail.inputs_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - inputs_start).count();
    // The layout (placed from no kinks when no anti-aliasing placed it).
    FitSamples& samples = place_fit_samples(sample_scene, {}, &fit_times);
    census_into(fit_times, slot);
    std::optional<AoFitInputs> ao_fit;
    if (ao) ao_fit.emplace(ao_fit_inputs(settings.ao, gi.ao, samples.layout));
    if (settings.ao.mode == cascade::AoMode::Dirt && gi.ao.ready()) {  // the factor at the layout's points (milestone 31.1)
        dirt_fit_values(samples.layout, gi.ao);  // kept in gi.ao: the bake's output takes it (bake_output)
    }
    auto values = collect_fit_values(context, direct, capped(max_threads(kDirectWorkgroupSize)), settings.max_direct_rays_per_submission,
                                     sample_scene, light, *current.fit_refined, output.first(n), indirect,
                                     {b.nodes.buffer.handle(), b.triangles.buffer.handle(), view, static_cast<std::uint32_t>(gi.bvh->nodes.size())},
                                     samples, &fit_times, settings.fit_smooth_output_levels, first_pass_direct, settings.fit_footprint_indirect,
                                     ao_fit ? &*ao_fit : nullptr);
    return values;
}

void VkBaker::Impl::keep_fit_values(scene::BakeResult& result, std::vector<math::Vec3> values) const {
    if (current.fit_values_only) {
        result.fit_values = std::move(values);
        return;
    }
    result.fit_points = current.fit_samples->layout.points;
    for (std::size_t i = 0; i < result.fit_points.size(); ++i) result.fit_points[i].value = values[i];
}

std::expected<void, scene::BakeError> VkBaker::Impl::prepare_ao_state(PreparedBake& gi, TimedSubmitter& gpu, RecordMode level0) {
    if (auto ready = ensure_ao_kernels(settings.ao.mode); !ready) return std::unexpected(ready.error());
    auto made = prepare_ao(context, {ao_near ? &*ao_near : nullptr, ao_gather ? &*ao_gather : nullptr, ao_dirt ? &*ao_dirt : nullptr, *ao_compose},
                           settings.ao, *gi.sample_scene, gi.layout, *gi.bvh, gi.buffers, level0, gpu, settings.max_segments_per_submission,
                           capped(max_threads(kCascadeWorkgroupSize)), gi.ao);
    if (!made) return std::unexpected(made.error());
    last_ao_cells = gi.ao.cell_v;
    last_ao_points = gi.ao.point_v;
    return {};
}

std::expected<void, scene::BakeError> VkBaker::Impl::prepare_dirt(PreparedBake& gi, std::vector<scene::StageTime>& stages) {
    // -ao dirt (milestones 31, 32 step 4.1, 39 step 1.2): its factor depends on the geometry alone (no cascade output),
    // so it belongs to the bake's preparation, before any light call. The fit's layout takes its values when the
    // samples are collected (collect_style_fit).
    if (!settings.ao.on() || settings.ao.mode != cascade::AoMode::Dirt) return {};
    VkBakeStats prepared;  // its submissions and stages, which the preparation reports
    TimedSubmitter gpu(context, prepared);
    if (auto made = prepare_ao_state(gi, gpu, RecordMode::Off); !made) return std::unexpected(made.error());
    stages.insert(stages.end(), prepared.stages.begin(), prepared.stages.end());
    return {};
}

std::expected<void, scene::BakeError> VkBaker::Impl::prepare_ao_after_bounces(PreparedBake& gi, TimedSubmitter& gpu) {
    // Optional baked ambient occlusion (milestone 30, AoPass.h): made once per bake by its first light call, after
    // level 0's records exist (they are replayed for -ao low).
    const RecordMode level0 = gi.buffers.segment_records[0] && gi.recorded[0] ? RecordMode::Replay : RecordMode::Off;
    return prepare_ao_state(gi, gpu, level0);
}

std::expected<void, scene::BakeError> VkBaker::Impl::merge_level(PreparedBake& gi, TimedSubmitter& gpu, const RecordPassState& records,
                                                                const KernelPipelines& kernel, VkDescriptorSet level_set, std::uint32_t n,
                                                                std::uint32_t bounce, std::uint32_t styles) {
    BakeBuffers& b = gi.buffers;
    const CascadeUpload& up = b.cascade;
    const std::uint32_t probes = up.level_probes[n];
    const std::uint64_t outputs = cascade::merge_outputs_per_probe(n);
    // A cached level traces (and records) in its first gather, then replays its records. With
    // VkBakerSettings::record_pass the first gather records in a pass of its own (one invocation per
    // segment) and merges from the records like the later ones. The record pass shades nothing: the
    // single-style kernel and level set serve any batch.
    RecordMode cache = !b.segment_records[n] ? RecordMode::Off : gi.recorded[n] ? RecordMode::Replay : RecordMode::Record;
    const bool first_gather = cache == RecordMode::Record;
    if (first_gather && settings.record_pass && cascade_record) {
        auto recorded = record_level(gpu, *cascade_record, b, gi.sets.levels[n], n, settings.max_segments_per_submission,
                                     capped(max_threads(kCascadeWorkgroupSize)));
        if (!recorded) return std::unexpected(recorded.error());
        stats.level_ms[n] += *recorded;
        stats.trace_ms += *recorded;
        stats.bounce_ms[bounce - 1] += *recorded;
        gi.recorded[n] = true;
        cache = RecordMode::Replay;
    }
    const std::uint64_t budget = cache == RecordMode::Replay
                                     ? settings.max_segments_per_submission * std::max<std::uint64_t>(1, settings.replay_budget_factor)
                                     : settings.max_segments_per_submission;
    // A batched segment costs more than a single-style one (gate 2.0b: 1.27x at 4 styles,
    // 1.65x at 8): weigh it 1 + (S - 1) / 4 (1.75x at 4), so that no batched submission
    // runs longer than the single-style budget allows (the GPU watchdog). The result does
    // not depend on it.
    const std::uint64_t per_submission = styles == 1 ? std::max<std::uint64_t>(1, budget / rays_per_merged_probe(up, n))
                                                     : std::max<std::uint64_t>(1, budget * 4u / (rays_per_merged_probe(up, n) * (styles + 3u)));
    const std::uint64_t per_dispatch = capped(std::max<std::uint64_t>(1, max_threads(kCascadeWorkgroupSize) / outputs));
    const CascadePushConstants push = level_push(up, n);
    // Speed plan S2 (BakeBuffers::read_outputs): a level >= 1 merges its listed outputs only, an invocation
    // each (items are list entries); otherwise every output of its probes (items are probes).
    const bool has_read_list = b.read_outputs && n >= 1;
    const std::uint64_t items = has_read_list ? gi.read_list_sizes[n] : probes;
    const std::uint64_t per_item = has_read_list ? 1 : outputs;
    const std::uint64_t items_per_submission = has_read_list ? per_submission * outputs : per_submission;
    const std::uint64_t items_per_dispatch = has_read_list ? per_dispatch * outputs : per_dispatch;
    for (std::uint64_t begin = 0; begin < items; begin += items_per_submission) {
        const std::uint64_t end = std::min<std::uint64_t>(items, begin + items_per_submission);
        auto done = gpu.submit([&](VkCommandBuffer cb) {
            record_after_previous_work(cb);
            kernel.bind(cb, level_set, cascade_merge_variant(cache, b.primitive_records_packed, has_read_list, b.shading_records));
            for_each_chunk(begin, end, items_per_dispatch, [&](std::uint64_t first, std::uint64_t count) {
                CascadePushConstants chunk = push;
                chunk.probe_first = static_cast<std::uint32_t>(first);
                chunk.probe_count = static_cast<std::uint32_t>(count);
                chunk.output_probe_first = 0;  // the level's own buffer, indexed by level-local probe
                kernel.push(cb, chunk);
                kernel.dispatch(cb, count * per_item);
            });
        });
        if (!done) return std::unexpected(done.error());
        stats.level_ms[n] += *done;
        (cache == RecordMode::Replay ? stats.replay_ms : stats.trace_ms) += *done;
        stats.bounce_ms[bounce - 1] += *done;
    }
    if (cache == RecordMode::Replay && !first_gather && !(bounce == 1 && records.recorded_early[n])) {
        stats.segments_replayed += up.level_records[n];
    }
    if (cache == RecordMode::Record) gi.recorded[n] = true;
    return {};
}

std::expected<void, scene::BakeError> zero_merged(TimedSubmitter& gpu, std::span<const Buffer> merged) {
    auto zeroed = gpu.submit([&](VkCommandBuffer cb) {
        record_after_previous_work(cb);
        for (const Buffer& m : merged) vkCmdFillBuffer(cb, m.handle(), 0, VK_WHOLE_SIZE, 0);
    });
    if (!zeroed) return std::unexpected(zeroed.error());
    return {};
}

}  // namespace hlradc::baker
