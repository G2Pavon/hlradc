#include "FitSamples.h"

#include "AoPass.h"

#include "CommandRecording.h"
#include "DirectFamilyProfile.h"
#include "DirectPass.h"
#include "SubmissionMeter.h"

#include <scene/GpuPacking.h>
#include <parallel/ParallelFor.h>
#include <scene/PhotometricPolicy.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <baker/Transfer.h>

namespace hlradc::baker {

using math::Vec3;

namespace {

/// The layout (the bake's device copies start empty).
void build_samples(const scene::SampleScene& sample_scene, std::span<const std::uint8_t> refined, FitSamples& S) {
    S.layout = build_fit_sample_layout(sample_scene, refined);
    S.device = FitSampleDevice{};
}

/// What evaluate() runs on: `count` samples, packed, their candidate set indices, and whether they are the
/// bake's first-pass samples, whose device copies (samples, shading normals, set indices) are kept in the
/// FitSampleDevice across styles and calls. The first-pass samples' packed form may be empty once the device holds it.
struct EvalInput {
    std::size_t count{0};
    std::span<const scene::GpuLuxel> luxels;
    std::span<const scene::GpuShadingNormal> shading;
    std::span<const std::uint32_t> emitter_sets;
    std::span<const std::uint32_t> light_sets;
    bool first_pass{false};
};

/// The samples' device copies for evaluate() (the caller's kept ones, or this call's own, freed by the caller) and
/// the kind of texture-light set indices the kernel reads.
struct EvalUploads {
    VkBuffer luxels{VK_NULL_HANDLE}, shading{VK_NULL_HANDLE}, emitter_sets{VK_NULL_HANDLE}, light_sets{VK_NULL_HANDLE};
    SetIndexing emitter_kind{SetIndexing::None};
    std::optional<StorageBuffer> local_zero_sets, local_luxels, local_shading, local_emitter_sets, local_light_sets;
};

/// The first-pass samples packed for their one upload; empty once the device holds them (FitSampleDevice), for every later style.
PackedFitSamples pack_first_pass_for_upload(const scene::SampleScene& sample_scene, const FitSampleLayout& L, const FitSampleDevice& kept) {
    if (kept.first_pass_luxel_buffer && kept.first_pass_shading_buffer) return {};
    return pack_fit_samples(sample_scene, L, L.first_pass);
}

/// The samples, their shading normals and their set indices on the device (evaluate's pack), the uploads' submissions
/// timed against their own GPU time (SubmissionMeter.h; milestone 24 phase 0.2).
std::expected<void, scene::BakeError> upload_eval_inputs(const VulkanContext& context, const scene::BakeScene& light, const EvalInput& in,
                                                         const FitEvalInputs& gpu, FitSampleDevice& kept, const SubmissionTimer& timer,
                                                         VkBakeStats::FitCollectTimes& times, LapTimer& lap, EvalUploads& u) {
    const auto fail = [](const VulkanError& e) { return std::unexpected(to_bake_error(e)); };
    const std::size_t count = in.count;
    SubmissionMeter uploads;
    uploads.timer = &timer;
    // A device copy: the caller's kept one when there is a slot for it, else this call's.
    const auto device_copy = [&](auto data, std::optional<StorageBuffer>* slot_kept, std::optional<StorageBuffer>& local,
                                 std::string_view what) -> VulkanExpected<VkBuffer> {
        std::optional<StorageBuffer>& slot = slot_kept != nullptr ? *slot_kept : local;
        if (!slot) {
            auto made = upload_array(context, data, what);
            if (!made) return std::unexpected(made.error());
            slot = std::move(*made);
        }
        return slot->buffer.handle();
    };
    // The samples' set indices as scene::resolve_candidate_sets gives them to the kernel (DirectPass.h,
    // SetIndexing): nothing (one zero element), set 0 for every sample, or their own indices.
    std::vector<std::uint32_t> zeros;
    const auto set_indices = [&](SetIndexing kind, std::span<const std::uint32_t> own, std::optional<StorageBuffer>* own_kept,
                                 std::optional<StorageBuffer>& own_local, std::string_view what) -> VulkanExpected<VkBuffer> {
        switch (kind) {
        case SetIndexing::None:
            return device_copy(std::span<const std::uint32_t>{}, &kept.no_sets, own_local, what);
        case SetIndexing::All:
            if (!(in.first_pass ? kept.first_pass_zero_sets : u.local_zero_sets)) zeros.assign(count, 0u);
            return device_copy(std::span<const std::uint32_t>(zeros), in.first_pass ? &kept.first_pass_zero_sets : nullptr, u.local_zero_sets, what);
        case SetIndexing::Own:
            break;
        }
        return device_copy(own, own_kept, own_local, what);
    };
    u.emitter_kind = gpu.style.emitter_count == 0 ? SetIndexing::None
                     : light.emitter_candidates.empty() ? SetIndexing::All : SetIndexing::Own;
    const SetIndexing light_kind = sample_sets_kind(light.lights.size(), light.light_candidates);
    VulkanExpected<VkBuffer> luxels = VkBuffer{VK_NULL_HANDLE}, shading = VkBuffer{VK_NULL_HANDLE};
    VulkanExpected<VkBuffer> emitter_sets = VkBuffer{VK_NULL_HANDLE}, light_sets = VkBuffer{VK_NULL_HANDLE};
    {
        const RunMeterScope metered(context, uploads);
        luxels = device_copy(in.luxels, in.first_pass ? &kept.first_pass_luxel_buffer : nullptr, u.local_luxels, "the fit samples");
        if (luxels) {
            shading = device_copy(in.shading, in.first_pass ? &kept.first_pass_shading_buffer : nullptr, u.local_shading,
                                  "the fit samples' shading normals");
        }
        times.samples_ms += lap.ms();
        if (luxels && shading) {
            emitter_sets = set_indices(u.emitter_kind, in.emitter_sets, in.first_pass ? &kept.first_pass_emitter_sets : nullptr, u.local_emitter_sets,
                                       "the samples' texture-light sets");
        }
        if (luxels && shading && emitter_sets) {
            light_sets = set_indices(light_kind, in.light_sets, in.first_pass ? &kept.first_pass_light_sets : nullptr, u.local_light_sets,
                                     "the samples' light sets");
        }
        times.emitters_ms += lap.ms();
    }
    times.upload_run_ms += uploads.wall_ms;
    times.upload_run_gpu_ms += uploads.gpu_ms;
    times.upload_runs += uploads.runs;
    times.runs_behind += uploads.behind;
    if (!luxels) return fail(luxels.error());
    if (!shading) return fail(shading.error());
    if (!emitter_sets) return fail(emitter_sets.error());
    if (!light_sets) return fail(light_sets.error());
    u.luxels = *luxels;
    u.shading = *shading;
    u.emitter_sets = *emitter_sets;
    u.light_sets = *light_sets;
    return {};
}

/// The bounded submissions of the evaluation (evaluate's submit): each timed, the last one reading back.
std::expected<void, scene::BakeError> submit_evaluations(const VulkanContext& context, const KernelPipelines& direct, std::uint64_t per_dispatch,
                                                         std::uint64_t ray_budget, const scene::BakeScene& scene, const scene::BakeScene& light,
                                                         const EvalInput& in, const FitEvalInputs& gpu, const EvalUploads& u,
                                                         VkDescriptorSet set, VkBuffer out, VkBuffer readback, std::uint64_t bytes,
                                                         const SubmissionTimer& timer, VkBakeStats::FitCollectTimes& times) {
    const std::size_t count = in.count;
    for (std::size_t i = 0; i < count; ++i) {
        times.rays_bound += light.lights.size() + sample_emitter_points(u.emitter_kind, in.emitter_sets, gpu.style.set_points, i);
    }
    DirectPushConstants push;
    push.light_count = static_cast<std::uint32_t>(light.lights.size());
    push.node_count = gpu.node_count;
    push.emitter_count = gpu.style.emitter_count;
    const std::uint64_t count_all = count;
    SubmissionMeter evaluations;  // counts only: these submissions carry `timer` themselves
    {
        const RunMeterScope metered(context, evaluations);
        for (const SampleRange& range :
             direct_submissions(count_all, light.lights.size(), u.emitter_kind, in.emitter_sets, gpu.style.set_points, ray_budget)) {
            const bool last = range.first + range.count >= count_all;
            if (auto* family = context.core()->direct_family_profile) {
                auto measured = family->measure_direct(family->fit, direct, scene.profile, set, push, range, per_dispatch);
                if (!measured) return std::unexpected(to_bake_error(measured.error()));
            }
            const double wall_before = evaluations.wall_ms;
            const std::uint32_t behind_before = evaluations.behind;
            auto done = run_commands(context, [&](VkCommandBuffer cb) {
                timer.begin(cb);
                // After the uploads, and after the earlier call's work on the kept output and readback buffers.
                record_after_previous_work(cb);
                record_direct_lighting(cb, direct, scene.profile, set, push, range.first, range.count, per_dispatch);
                if (last) record_readback(cb, out, readback, bytes);
                timer.end(cb);
            });
            if (!done) return std::unexpected(to_bake_error(done.error()));
            times.eval_gpu_ms += timer.elapsed_ms();
            ++times.submissions;
            if (evaluations.behind == behind_before && timer.enabled()) {  // ran alone: the timestamp check
                const double wall = evaluations.wall_ms - wall_before, gpu_ms = timer.elapsed_ms();
                ++times.alone_runs;
                times.alone_wall_ms += wall;
                times.alone_gpu_ms += gpu_ms;
                times.alone_min_gap_ms = std::min(times.alone_min_gap_ms, wall - gpu_ms);
                times.alone_max_gap_ms = std::max(times.alone_max_gap_ms, wall - gpu_ms);
                times.alone_gpu_over_wall += gpu_ms > wall ? 1u : 0u;
            }
        }
    }
    times.runs_behind += evaluations.behind;
    return {};
}

/// direct_lighting.comp on `samples` (no ambient), in bounded submissions, with the style's light data
/// already on the device (`gpu.style`): only the samples, their shading normals and their set indices
/// are uploaded here, and the first-pass samples' only once per bake.
std::expected<std::vector<Vec3>, scene::BakeError> evaluate(const VulkanContext& context, const KernelPipelines& direct,
                                                            std::uint64_t per_dispatch, std::uint64_t ray_budget,
                                                            const scene::BakeScene& scene, const scene::BakeScene& light,
                                                            const EvalInput& in, const FitEvalInputs& gpu, FitSampleDevice& kept,
                                                            VkBakeStats::FitCollectTimes& times) {
    const auto fail = [](const VulkanError& e) { return std::unexpected(to_bake_error(e)); };
    const std::size_t count = in.count;
    if (count == 0) return std::vector<Vec3>{};
    const auto ms_since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };
    auto t = std::chrono::steady_clock::now();
    LapTimer lap;  // the pieces of the upload (milestone 24 phase 0.4)
    const std::uint64_t bytes = static_cast<std::uint64_t>(count) * sizeof(scene::GpuIrradiance);
    if (auto fits = check_storage_buffer_size(context, bytes, "the fit samples"); !fits) return fail(fits.error());
    const SubmissionTimer timer(context);
    EvalUploads u;
    if (auto uploaded = upload_eval_inputs(context, light, in, gpu, kept, timer, times, lap, u); !uploaded) return std::unexpected(uploaded.error());
    // The output and its readback, kept from an earlier call while they are large enough.
    const auto buffer_of = [&](std::optional<Buffer>& slot, BufferKind kind) -> VulkanExpected<const Buffer*> {
        if (!slot || slot->size() < bytes) {
            slot.reset();
            auto made = Buffer::create(context, bytes, kind);
            if (!made) return std::unexpected(made.error());
            slot = std::move(*made);
        }
        return &*slot;
    };
    auto out = buffer_of(kept.out, BufferKind::DeviceStorage);
    if (!out) return fail(out.error());
    auto readback = buffer_of(kept.readback, BufferKind::Readback);
    if (!readback) return fail(readback.error());
    auto pool = DescriptorPool::create(context, 1, kDirectKernel.binding_count);
    if (!pool) return fail(pool.error());
    const auto bindings = direct_bindings(gpu.nodes, gpu.triangles, u.luxels, (*out)->handle(), gpu.style, u.emitter_sets, u.light_sets, u.shading);
    auto set = pool->allocate(direct.set_layout(), bindings);
    if (!set) return fail(set.error());
    times.buffers_ms += lap.ms();
    times.upload_ms += ms_since(t);
    t = std::chrono::steady_clock::now();
    if (auto ran = submit_evaluations(context, direct, per_dispatch, ray_budget, scene, light, in, gpu, u, *set, (*out)->handle(),
                                      (*readback)->handle(), bytes, timer, times);
        !ran) {
        return std::unexpected(ran.error());
    }
    times.submit_ms += ms_since(t);
    t = std::chrono::steady_clock::now();
    auto values = scene::unpack_irradiance((*readback)->mapped().first(static_cast<std::size_t>(bytes)));
    if (!values) return std::unexpected(values.error());
    times.unpack_ms += ms_since(t);
    // The call's own device objects, freed here to be timed: the descriptor pool, then the copies.
    t = std::chrono::steady_clock::now();
    {
        const DescriptorPool freed_pool = std::move(*pool);
    }
    u.local_light_sets.reset();
    u.local_emitter_sets.reset();
    u.local_zero_sets.reset();
    u.local_shading.reset();
    u.local_luxels.reset();
    times.release_ms += ms_since(t);
    return std::move(*values);
}

/// The census of one style's collection beyond its counts (FitCensus::Style): exact zeros, and the
/// evaluated samples against the value interpolation would have given them (`smooth_cell`: 1 for the
/// cells pass 2 interpolated).
template <typename Encode>
void count_fit_census(const FitSampleLayout& L, std::span<const std::uint8_t> flagged, std::span<const std::uint8_t> smooth_cell,
                      std::span<const Vec3> first_pass_direct, std::span<const Vec3> rest, std::span<const Vec3> direct_of,
                      std::span<const Vec3> indirect_of, const Encode& encode, FitCensus::Style& census) {
    const auto is_zero = [](const Vec3& v) { return v.x == 0.0f && v.y == 0.0f && v.z == 0.0f; };
    census.zero_first_pass = static_cast<std::size_t>(std::count_if(first_pass_direct.begin(), first_pass_direct.end(), is_zero));
    census.zero_evaluated = static_cast<std::size_t>(std::count_if(rest.begin(), rest.end(), is_zero));
    // Per range of cells, joined afterwards (integer counts: any order gives the same sums).
    struct Counts {
        std::array<FitCensus::Near, FitCensus::kClasses> near{};
        std::size_t no_corner{0};
    };
    constexpr std::size_t kCellsPerRange = 4096;
    std::vector<Counts> counted((L.cells.size() + kCellsPerRange - 1) / kCellsPerRange);
    parallel::parallel_ranges(L.cells.size(), 0, [&](std::size_t first, std::size_t last) {
        Counts& counts = counted[first / kCellsPerRange];
        for (std::size_t ci = first; ci < last; ++ci) {
            const FitSampleLayout::RefinedLuxel& c = L.cells[ci];
            const bool four = std::all_of(c.corner.begin(), c.corner.end(), [](std::int32_t x) { return x >= 0; });
            if (!four) {
                counts.no_corner += c.count;
                continue;
            }
            if (smooth_cell[ci] != 0) continue;  // interpolated: nothing but its corners was evaluated
            const Vec3 c00 = direct_of[static_cast<std::size_t>(c.corner[0])], c10 = direct_of[static_cast<std::size_t>(c.corner[1])];
            const Vec3 c01 = direct_of[static_cast<std::size_t>(c.corner[2])], c11 = direct_of[static_cast<std::size_t>(c.corner[3])];
            // A geometry cell is here only when it was evaluated in full: its corners' range decides, as in pass 2.
            const std::size_t kind = !c.light ? FitCensus::kGeometryRough
                                     : c.luxel < flagged.size() && flagged[c.luxel] != 0 ? FitCensus::kLightFlagged : FitCensus::kLightRing;
            for (std::uint32_t k = c.first; k < c.first + c.count; ++k) {
                if (std::find(c.corner.begin(), c.corner.end(), static_cast<std::int32_t>(k)) != c.corner.end()) continue;
                const double fa = L.sub[k].a / static_cast<double>(scene::kFitGrid - 1);
                const double fb = L.sub[k].b / static_cast<double>(scene::kFitGrid - 1);
                const Vec3 between = c00 * static_cast<float>((1 - fa) * (1 - fb)) + c10 * static_cast<float>(fa * (1 - fb)) +
                                     c01 * static_cast<float>((1 - fa) * fb) + c11 * static_cast<float>(fa * fb);
                const Vec3 a = direct_of[k] + indirect_of[k], b = between + indirect_of[k];
                const double levels = std::max({std::abs(encode(a.x) - encode(b.x)), std::abs(encode(a.y) - encode(b.y)),
                                                std::abs(encode(a.z) - encode(b.z))});
                FitCensus::Near& near = counts.near[kind];
                ++near.samples;
                for (std::size_t j = 0; j < FitCensus::kNearLevels.size(); ++j) near.within[j] += levels < FitCensus::kNearLevels[j] ? 1u : 0u;
            }
        }
    }, kCellsPerRange);
    for (const Counts& counts : counted) {
        census.no_corner_samples += counts.no_corner;
        for (std::size_t kind = 0; kind < FitCensus::kClasses; ++kind) {
            census.near[kind].samples += counts.near[kind].samples;
            for (std::size_t j = 0; j < FitCensus::kNearLevels.size(); ++j) census.near[kind].within[j] += counts.near[kind].within[j];
        }
    }
}

}  // namespace

PackedFitSamples pack_fit_samples(const scene::SampleScene& sample_scene, const FitSampleLayout& L, std::span<const std::uint32_t> samples) {
    const scene::BakeScene& scene = sample_scene.scene;
    const scene::FitTopology& topo = scene.fit_topology;
    // Each sample as build_fit_sample_layout made it: its luxel moved to the sample's point on its face,
    // a valid plain sample there, with its cell's shading normal (a fine point: its own).
    const std::size_t fine_first = L.sample_count() - topo.fine_points.size();
    PackedFitSamples packed;
    packed.luxels.resize(samples.size());
    packed.shading.resize(samples.size());
    parallel::parallel_for(samples.size(), 0, [&](std::size_t j) {
        const std::size_t k = samples[j];
        const scene::FitPoint& point = L.points[L.sample_point[k]];
        scene::LuxelSample l = scene.luxels[point.luxel];
        l.position = point.position;
        l.normal = scene.faces[point.face].normal;
        l.valid = true;
        l.valued_by_footprint = false;
        l.sub_sample = 0;
        l.continued_face = scene::kNotContinued;
        if (k >= fine_first) {
            l.shading_normal = topo.fine_points[k - fine_first].shading;
        } else if (point.luxel < topo.cell_sub_shading_first.size() &&
                   topo.cell_sub_shading_first[point.luxel] != scene::kNoSubShading && L.sub[k].a < scene::kFitGrid) {
            l.shading_normal = topo.sub_shading[topo.cell_sub_shading_first[point.luxel] +
                                                static_cast<std::uint32_t>(L.sub[k].b * scene::kFitGrid + L.sub[k].a)];
        } else {
            l.shading_normal = topo.cell_shading[point.luxel];
        }
        packed.luxels[j] = scene::to_gpu(l);
        packed.shading[j] = scene::GpuShadingNormal{l.effective_shading_normal(), 0.0f};
    }, 4096);
    return packed;
}

void ensure_fit_layout(const scene::SampleScene& sample_scene, std::span<const std::uint8_t> refined, FitSamples& S, FitCollectReport* times) {
    if (S.layout.built || sample_scene.scene.fit_topology.empty()) return;
    const auto t_start = std::chrono::steady_clock::now();
    build_samples(sample_scene, refined, S);
    if (times != nullptr) times->detail.layout_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
}

std::expected<std::vector<Vec3>, scene::BakeError> collect_fit_values(
    const VulkanContext& context, const KernelPipelines& direct, std::uint64_t per_dispatch, std::uint64_t ray_budget,
    const scene::SampleScene& sample_scene, const scene::BakeScene& light, std::span<const std::uint8_t> refined,
    std::span<const Vec3> output, std::span<const Vec3> indirect, const FitEvalInputs& gpu, FitSamples& S, FitCollectReport* times,
    double smooth_levels, std::span<const Vec3> first_pass_in, bool footprint_indirect, const AoFitInputs* ao) {
    const auto t_start = std::chrono::steady_clock::now();
    const FitSampleLayout& L = S.layout;
    FitSampleDevice& D = S.device;
    const scene::BakeScene& scene = sample_scene.scene;
    if (scene.fit_topology.empty()) return std::vector<Vec3>{};
    VkBakeStats::FitCollectTimes scratch;
    VkBakeStats::FitCollectTimes& detail = times != nullptr ? times->detail : scratch;
    const auto ms_since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };
    if (!L.built) {
        build_samples(sample_scene, refined, S);
        detail.layout_ms += ms_since(t_start);
    }
    // The CPU pieces are scene policy (scene/FitSampling.h; milestone 33 step 3.6), on every thread (milestone 20
    // step 1.1); this function evaluates the first-pass samples and the pending samples between them.
    auto t_piece = std::chrono::steady_clock::now();
    std::vector<Vec3> values = scene::fit_centre_values(L, output);
    detail.points_ms += ms_since(t_piece);
    const std::size_t sample_count = L.sample_count();
    if (sample_count == 0) return values;
    const scene::LightmapEncoding enc = scene::photometric_policy(scene.profile).encoding;
    // Every sample's indirect light (with the ambient), read once through its stencil; with -ao low | high (milestone
    // 30) the same reads of the factor F and of V, then cascade::ao_fit_sample.
    t_piece = std::chrono::steady_clock::now();
    std::vector<Vec3> indirect_of = scene::fit_sample_indirect(L, indirect, light.ambient, footprint_indirect);
    if (!indirect.empty() && ao != nullptr) {
        cascade::ao_fit_sample_indirect(L, indirect, ao->field, ao->settings, ao->sample_v, light.ambient, footprint_indirect, indirect_of);
    }
    detail.assemble_ms += ms_since(t_piece);

    // Pass 1: the first-pass samples (their samples on the device since the bake's first style, packed here for that upload).
    // (Evaluated before the bounces, for the anti-aliasing, when the caller passes them.)
    const bool first_pass_early = first_pass_in.size() == L.first_pass.size() && !first_pass_in.empty();
    t_piece = std::chrono::steady_clock::now();
    PackedFitSamples first_pass_samples = first_pass_early ? PackedFitSamples{} : pack_first_pass_for_upload(sample_scene, L, D);
    detail.pack_ms += ms_since(t_piece);
    auto t_gpu = std::chrono::steady_clock::now();
    if (times != nullptr) times->host_ms += std::chrono::duration<double, std::milli>(t_gpu - t_start).count();
    std::vector<Vec3> first_pass_here;
    if (!first_pass_early) {
        auto evaluated = evaluate(context, direct, per_dispatch, ray_budget, scene, light,
                                  {L.first_pass.size(), first_pass_samples.luxels, first_pass_samples.shading, L.first_pass_emitter_set, L.first_pass_light_set, true},
                                  gpu, D, detail);
        if (!evaluated) return std::unexpected(evaluated.error());
        first_pass_here = std::move(*evaluated);
        first_pass_samples = PackedFitSamples{};  // on the device now
    }
    const std::span<const Vec3> first_pass_direct = first_pass_early ? first_pass_in : std::span<const Vec3>(first_pass_here);
    auto t_host = std::chrono::steady_clock::now();
    if (times != nullptr) times->gpu_ms += std::chrono::duration<double, std::milli>(t_host - t_gpu).count();
    scene::FitSampleDirect direct_of = scene::fit_first_pass_direct(L, first_pass_direct);

    // Pass 2: cells refined for geometry alone whose four corners agree within `smooth_levels` output levels are
    // interpolated; the other samples are pending (scene::interpolate_smooth_cells).
    const bool counting = times != nullptr && times->census != nullptr;  // the census (baker/FitCensus.h)
    scene::FitSmoothCells cells =
        scene::interpolate_smooth_cells(L, direct_of, indirect_of, enc.scale, enc.exponent, smooth_levels, counting, enc.shoulder_knee);
    std::vector<std::uint32_t>& pending = cells.pending;
    t_piece = std::chrono::steady_clock::now();
    detail.decide_ms += std::chrono::duration<double, std::milli>(t_piece - t_host).count();
    std::vector<std::uint32_t> rest_emitter_set(pending.size()), rest_light_set(pending.size());
    detail.alloc_ms += ms_since(t_piece);
    // The pending samples packed for this evaluation (milestone 35 step 1.2: no packed copy of every sample is kept).
    PackedFitSamples rest_samples = pack_fit_samples(sample_scene, L, pending);
    parallel::parallel_ranges(pending.size(), 0, [&](std::size_t first, std::size_t last) {
        for (std::size_t j = first; j < last; ++j) {
            rest_emitter_set[j] = L.emitter_set[pending[j]];
            rest_light_set[j] = L.light_set[pending[j]];
        }
    });
    t_gpu = std::chrono::steady_clock::now();
    detail.pack_ms += std::chrono::duration<double, std::milli>(t_gpu - t_piece).count();
    if (times != nullptr) times->host_ms += std::chrono::duration<double, std::milli>(t_gpu - t_host).count();
    auto rest = evaluate(context, direct, per_dispatch, ray_budget, scene, light,
                         {pending.size(), rest_samples.luxels, rest_samples.shading, rest_emitter_set, rest_light_set, false}, gpu, D, detail);
    if (!rest) return std::unexpected(rest.error());
    t_host = std::chrono::steady_clock::now();
    if (times != nullptr) {
        times->gpu_ms += std::chrono::duration<double, std::milli>(t_host - t_gpu).count();
        times->evaluated += (first_pass_early ? 0 : L.first_pass.size()) + pending.size();
    }
    scene::assemble_fit_values(L, pending, *rest, direct_of, indirect_of, values);
    detail.assemble_ms += ms_since(t_host);
    if (times != nullptr) times->host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_host).count();
    if (counting) {
        FitCensus::Style& census = times->census->styles.emplace_back();
        census.style = times->census_style;
        census.first_pass_early = first_pass_early;
        census.first_pass = L.first_pass.size();
        census.cells_smooth += cells.smooth;
        census.cells_rough += cells.rough;
        census.interpolated += cells.interpolated;
        census.evaluated = pending;
        const auto encode = [&](float v) {
            return std::min(255.0, scene::tonemap(std::max(static_cast<double>(v), 0.0), enc));
        };
        count_fit_census(L, times->census->flagged, cells.smooth_cell, first_pass_direct, *rest, direct_of.direct, indirect_of, encode, census);
        if (times->census_values) {
            census.direct = direct_of.direct;
            census.indirect = indirect_of;
        }
    }
    // The collection's host arrays, freed here to be timed (milestone 24 phase 0.4).
    t_piece = std::chrono::steady_clock::now();
    std::vector<Vec3>().swap(indirect_of);
    std::vector<Vec3>().swap(direct_of.direct);
    std::vector<std::uint8_t>().swap(direct_of.known);
    std::vector<std::uint8_t>().swap(cells.smooth_cell);
    std::vector<std::uint32_t>().swap(pending);
    std::vector<scene::GpuLuxel>().swap(rest_samples.luxels);
    std::vector<scene::GpuShadingNormal>().swap(rest_samples.shading);
    std::vector<std::uint32_t>().swap(rest_emitter_set);
    std::vector<std::uint32_t>().swap(rest_light_set);
    std::vector<Vec3>().swap(*rest);
    std::vector<Vec3>().swap(first_pass_here);
    detail.release_ms += ms_since(t_piece);
    return values;
}

std::expected<std::vector<scene::FitPoint>, scene::BakeError> collect_fit_points(
    const VulkanContext& context, const KernelPipelines& direct, std::uint64_t per_dispatch, std::uint64_t ray_budget,
    const scene::SampleScene& sample_scene, const scene::BakeScene& light, std::span<const std::uint8_t> refined,
    std::span<const Vec3> output, std::span<const Vec3> indirect, const FitEvalInputs& gpu, FitCollectReport* times,
    FitSamples* cache, double smooth_levels, std::span<const Vec3> first_pass_in, bool footprint_indirect) {
    if (sample_scene.scene.fit_topology.empty()) return std::vector<scene::FitPoint>{};
    FitSamples local;
    FitSamples& S = cache != nullptr ? *cache : local;
    auto values = collect_fit_values(context, direct, per_dispatch, ray_budget, sample_scene, light, refined, output, indirect, gpu, S, times,
                                     smooth_levels, first_pass_in, footprint_indirect);
    if (!values) return std::unexpected(values.error());
    std::vector<scene::FitPoint> points = S.layout.points;
    for (std::size_t i = 0; i < points.size(); ++i) points[i].value = (*values)[i];
    return points;
}

std::expected<std::vector<Vec3>, scene::BakeError> evaluate_fit_first_pass(const VulkanContext& context, const KernelPipelines& direct,
                                                                       std::uint64_t per_dispatch, std::uint64_t ray_budget,
                                                                       const scene::SampleScene& sample_scene, const scene::BakeScene& light,
                                                                       std::span<const std::uint8_t> refined, const FitEvalInputs& gpu,
                                                                       FitSamples& S, FitCollectReport* times) {
    const auto t_start = std::chrono::steady_clock::now();
    const FitSampleLayout& L = S.layout;
    FitSampleDevice& D = S.device;
    if (sample_scene.scene.fit_topology.empty()) return std::vector<Vec3>{};
    VkBakeStats::FitCollectTimes scratch;
    VkBakeStats::FitCollectTimes& detail = times != nullptr ? times->detail : scratch;
    if (!L.built) {
        build_samples(sample_scene, refined, S);
        detail.layout_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    }
    if (L.first_pass.empty()) return std::vector<Vec3>{};
    const auto t_pack = std::chrono::steady_clock::now();
    const PackedFitSamples first_pass_samples = pack_first_pass_for_upload(sample_scene, L, D);
    detail.pack_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pack).count();
    const auto t_gpu = std::chrono::steady_clock::now();
    auto first_pass_direct = evaluate(context, direct, per_dispatch, ray_budget, sample_scene.scene, light,
                           {L.first_pass.size(), first_pass_samples.luxels, first_pass_samples.shading, L.first_pass_emitter_set, L.first_pass_light_set, true}, gpu,
                           D, detail);
    if (times != nullptr) {
        times->gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gpu).count();
        times->evaluated += L.first_pass.size();
    }
    return first_pass_direct;
}

}  // namespace hlradc::baker
