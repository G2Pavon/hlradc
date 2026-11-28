#include <baker/VkBaker.h>

// The lightstyles of a scene (milestone 11 phase 4, milestones 13-14 and 20; split from VkBakerLight.cpp in
// milestone 22 step 5.2): VkBaker::start_styles prepares the geometry once and plans the light calls; each
// StylesBake::light_next lights one style (light_style, VkBakerLight.cpp) or one batch (light_batch,
// VkBakerLightBatch.cpp) by the schedule of cascade/StyleSchedule.h (milestone 39 step 2.2: the caller pulls them).
// bake_styles is the loop over them.

#include "AoPass.h"
#include "BakeResources.h"
#include "PreparedBake.h"
#include "VkBakerImpl.h"

#include <baker/kernels/CascadeKernel.h>

#include <cascade/StyleSchedule.h>
#include <scene/LightStyles.h>
#include <scene/SceneValidation.h>
#include <scene/SampleScene.h>
#include <scene/StageClock.h>

#include <algorithm>
#include <chrono>
#include <optional>
#include <span>
#include <vector>

namespace hlradc::baker {

/// The light calls of one bake of styles with GI (milestone 33 step 4.1): what their steps share.
struct VkBaker::Impl::LightCalls {
    const scene::SampleScene& sample_scene;  ///< The scene's sample scene, which `gi` was prepared from.
    PreparedBake& gi;                          ///< The geometry, prepared once for the bake's styles.
    std::span<const std::uint8_t> styles;
    scene::BakeScene sources;  ///< The scene's light sources (scene::light_sources_of), cut per style by style_scene.
    /// The first light call reports the preparation in its wall time, as a bake always did.
    std::chrono::steady_clock::time_point wall_start;
    double prepare_ms{0.0};
    std::vector<scene::StageTime> prepare_stages;
    std::vector<VkBakeStats> stats;  ///< Per style.
    bool first_run{true};
};

/// The planned light calls of a bake (cascade/StyleSchedule.h) and the batch buffers for the largest.
struct VkBaker::Impl::StylesPlan {
    cascade::StyleBatches batches;
    std::optional<BatchBuffers> batch;
    std::optional<std::size_t> sky;  ///< The style (index into `styles`) that carries the sky dome, past the first.
};

/// A light call begun: its styles' scenes, cut once, and what its direct stage left (milestone 39 step 2.6).
struct VkBaker::Impl::BegunCall {
    std::vector<std::size_t> styles_of_run;  ///< The schedule's order.
    std::vector<std::size_t> order;          ///< Slot order: the schedule's, except that the sky style takes a sky slot.
    std::vector<scene::BakeScene> scenes;    ///< Each style's scene (style_scene), in slot order.
    std::chrono::steady_clock::time_point start;
    double layer_ms{0.0};
    double lights_ms{0.0};
    StyleCallPtr style;  ///< One style alone: the single-style gather.
    BatchCallPtr batch;  ///< Several: a batch sharing each gather.
};

/// A bake of styles in progress: what start_styles prepared and the light calls share. Declared in destruction order's
/// reverse: the scope (the bake's working state, Impl::current) ends last.
struct StylesBake::State {
    State(VkBaker& baker_in, const scene::BakeScene& scene_in, std::span<const std::uint8_t> styles_in)
        : baker(baker_in), impl(*baker_in.impl_), scene(scene_in), styles(styles_in.begin(), styles_in.end()) {}

    VkBaker& baker;
    VkBaker::Impl& impl;
    const scene::BakeScene& scene;
    const std::vector<std::uint8_t> styles;
    std::optional<VkBaker::Impl::BakeScope> scope;
    bool bounced{false};  ///< With GI: one preparation, light calls by the schedule. Else one bake() per style.
    std::size_t next{0};  ///< The next style (direct light alone) or batch of the schedule.
    // With GI (the geometry once, for every style; the PreparedBake points into the sample scene):
    std::unique_ptr<const scene::SampleScene> sample_scene;
    std::unique_ptr<VkBaker::Impl::PreparedBake> gi;
    std::optional<VkBaker::Impl::LightCalls> calls;
    std::optional<VkBaker::Impl::StylesPlan> plan;
    std::optional<VkBaker::Impl::BegunCall> begun;  ///< A light call whose direct stage ran (the first one, at the start).
};

namespace {

/// Every light call of `bake` in order, each style's result in its place (`styles` of them), then what belongs to the bake.
std::expected<scene::BakeOutput, scene::BakeError> bake_all(StylesBake& bake, std::size_t styles) {
    std::vector<scene::BakeResult> results(styles);
    while (!bake.done()) {
        auto lit = bake.light_next();
        if (!lit) return std::unexpected(std::move(lit.error()));
        for (std::size_t j = 0; j < lit->styles.size(); ++j) results[lit->styles[j]] = std::move(lit->results[j]);
    }
    scene::BakeOutput output = bake.finish();
    output.results = std::move(results);
    return output;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

StylesBake::StylesBake(std::unique_ptr<State> state) noexcept : state_(std::move(state)) {}

void VkBaker::Impl::clear_last_results() {
    this->fit_census = FitCensus{};
    this->stats = VkBakeStats{};
    this->style_stats.clear();
}

std::expected<VkBaker::Impl::StylesPlan, scene::BakeError> VkBaker::Impl::plan_style_batches(LightCalls& run) {
    // The runs (cascade/StyleSchedule.h): styles[0] first (it records the record cache), the sky style and
    // styles[0] folded into batches only when that removes a run. The batch buffers are allocated
    // once, for the largest run, before any run; a plan whose kernels or buffers the device cannot
    // provide is replanned smaller (OutOfMemory: one style less per batch; no batched kernel: none).
    StylesPlan plan;
    for (std::size_t k = 1; k < run.styles.size(); ++k) {
        if (scene::has_sky(scene::style_scene(run.sources, run.styles[k]))) plan.sky = k;
    }
    std::uint32_t max_batch = std::clamp<std::uint32_t>(settings.max_batch_styles, 1u, kMaxBatchStyles);
    // Batches above four styles only within the device's budget (milestone 20 step 4.1, decision Q6): the
    // batch buffers grow with the styles, and beyond a quarter of the largest device-local heap (the hit
    // cache's own rule) a smaller batch is planned, down to four, where the device's own limits decide.
    const std::uint64_t batch_budget = largest_device_local_heap(this->context) / 4;
    const PreparedBake& gi_bake = run.gi;
    for (;;) {
        plan.batches = cascade::plan_style_batches(run.styles.size(), plan.sky, max_batch);
        std::size_t largest = 1;
        for (const auto& styles_of_run : plan.batches) largest = std::max(largest, styles_of_run.size());
        if (largest < 2) break;
        if (largest > 4 && gi_batch_bytes(gi_bake.buffers, gi_bake.layout, static_cast<std::uint32_t>(largest)) > batch_budget) {
            max_batch = static_cast<std::uint32_t>(largest) - 1;
            continue;
        }
        bool kernels_ok = true;
        for (const auto& styles_of_run : plan.batches) {
            if (styles_of_run.size() >= 2 && !this->ensure_batch_kernels(static_cast<std::uint32_t>(styles_of_run.size()))) kernels_ok = false;
        }
        if (!kernels_ok) {
            max_batch = 1;  // the device cannot specialize the batched kernel: one gather per style
            continue;
        }
        const auto capacity = static_cast<std::uint32_t>(largest);
        auto made = allocate_gi_batch(this->context, gi_bake.buffers, gi_bake.layout, capacity, *this->cascade_batch[capacity],
                                      *this->compose, *this->interleave);
        if (!made) {
            // Too large for this device (a buffer over its limits or out of device memory): smaller
            // batches, or none. Any other failure is the bake's.
            if (made.error().code != scene::BakeErrorCode::OutOfMemory) return std::unexpected(made.error());
            max_batch = capacity - 1;
            continue;
        }
        plan.batch = std::move(*made);
        break;
    }
    return plan;
}

std::expected<VkBaker::Impl::BegunCall, scene::BakeError> VkBaker::Impl::begin_light_call(LightCalls& run, StylesPlan& plan,
                                                                                       const std::vector<std::size_t>& styles_of_run) {
    BegunCall call;
    call.styles_of_run = styles_of_run;
    call.start = std::chrono::steady_clock::now();
    if (styles_of_run.size() == 1) {
        // One style alone: the single-style gather (the first one also records the record cache).
        const std::size_t k = styles_of_run[0];
        call.order.assign(1, k);
        call.scenes.push_back(scene::style_scene(run.sources, run.styles[k]));
        call.layer_ms = ms_since(call.start);
        const auto lights_start = std::chrono::steady_clock::now();
        if (auto used = upload_style_sources(run.gi, call.scenes[0]); !used) return std::unexpected(used.error());
        call.lights_ms = ms_since(lights_start);
        this->current.run_styles.assign(1, k);
        auto lit = light_style_direct(run.gi, call.scenes[0]);
        if (!lit) return std::unexpected(lit.error());
        call.style = std::move(*lit);
        return call;
    }
    // The run's styles in slot order: as planned, except that the sky style takes one of the slots
    // that carry a sky radiance (kBatchSkySlots; slot 0 stays the run's first style, which decides
    // the fit's refined cells when it is the bake's first). A style's result does not depend on its slot.
    call.order = styles_of_run;
    if (plan.sky) {
        const auto at = std::find(call.order.begin(), call.order.end(), *plan.sky);
        if (at != call.order.end() && static_cast<std::size_t>(at - call.order.begin()) >= kBatchSkySlots) {
            call.order.erase(at);
            call.order.insert(call.order.begin() + 1, *plan.sky);
        }
    }
    for (const std::size_t k : call.order) call.scenes.push_back(scene::style_scene(run.sources, run.styles[k]));
    call.layer_ms = ms_since(call.start);
    this->current.run_styles = call.order;
    auto lit = light_batch_direct(run.gi, *plan.batch, call.scenes);
    if (!lit) return std::unexpected(lit.error());
    call.batch = std::move(*lit);
    return call;
}

std::expected<StylesBake, scene::BakeError> VkBaker::start_styles(const scene::BakeScene& scene, std::span<const std::uint8_t> styles) {
    auto state = std::make_unique<StylesBake::State>(*this, scene, styles);
    StylesBake::State& s = *state;
    // Direct light alone: one bake() per style, each with its own state (its own layout).
    if (impl_->settings.bounces == 0 || styles.empty()) return StylesBake(std::move(state));
    // With GI, one style or several: one preparation and a light call per style or batch (milestone 34 step 1.2).
    if (auto valid = scene::validate_scene(scene); !valid) return std::unexpected(valid.error());
    if (auto valid = impl_->check_settings(); !valid) return std::unexpected(valid.error());
    s.bounced = true;
    s.scope.emplace(*impl_);
    impl_->current.fit_values_only = true;  // one layout for every style: values per style, the layout once
    impl_->clear_last_results();
    if (scene.luxels.empty()) return StylesBake(std::move(state));  // no light call: every result empty
    // The geometry once, for the bake's styles. The sample scene does not depend on the lights, so the full scene's
    // serves every style; each style's light data is cut by the one rule (style_scene) from the scene's sources (its
    // light fields, and the surfaces the texture lights' packing reads).
    const auto wall_start = std::chrono::steady_clock::now();
    std::vector<scene::StageTime> prepare_stages;
    s.sample_scene = [&] {
        scene::StageClock clock(prepare_stages);
        clock.next("prepare: solver samples");
        return std::make_unique<const scene::SampleScene>(scene::make_sample_scene(scene));
    }();
    auto gi = impl_->prepare_bake(*s.sample_scene);
    if (!gi) return std::unexpected(gi.error());
    s.gi = std::move(*gi);
    const std::vector<scene::StageTime>& gi_stages = s.gi->prepare_stats.stages;
    prepare_stages.insert(prepare_stages.end(), gi_stages.begin(), gi_stages.end());
    if (auto made = impl_->prepare_dirt(*s.gi, prepare_stages); !made) return std::unexpected(made.error());
    const double prepare_ms = ms_since(wall_start);
    s.calls.emplace(*s.sample_scene, *s.gi, s.styles, scene::light_sources_of(scene), wall_start, prepare_ms, std::move(prepare_stages),
                    std::vector<VkBakeStats>(styles.size()));
    auto plan = impl_->plan_style_batches(*s.calls);
    if (!plan) return std::unexpected(plan.error());
    s.plan.emplace(std::move(*plan));
    // The first light call's direct stage with the preparation (milestone 39 step 2.6): its anti-aliasing places the
    // fit's layout, so the caller has it (fit_layout) before that call's bounces, and with it -ao dirt's factor at the
    // layout's points (luxel_factor_at_fit_points; the collection of the fit's samples would make the same values).
    auto begun = impl_->begin_light_call(*s.calls, *s.plan, s.plan->batches[0]);
    if (!begun) return std::unexpected(begun.error());
    s.begun.emplace(std::move(*begun));
    s.next = 1;
    const auto& samples = impl_->current.fit_samples;
    if (impl_->settings.ao.mode == cascade::AoMode::Dirt && s.gi->ao.ready() && samples && samples->layout.built) {
        dirt_fit_values(samples->layout, s.gi->ao);
    }
    return StylesBake(std::move(state));
}

std::expected<scene::BakeOutput, scene::BakeError> VkBaker::bake_styles(const scene::BakeScene& scene,
                                                                      std::span<const std::uint8_t> styles) {
    auto bake = start_styles(scene, styles);
    if (!bake) return std::unexpected(std::move(bake.error()));
    return bake_all(*bake, styles.size());
}

StylesBake::StylesBake(StylesBake&&) noexcept = default;
StylesBake& StylesBake::operator=(StylesBake&&) noexcept = default;
StylesBake::~StylesBake() = default;

bool StylesBake::done() const noexcept {
    const State& s = *state_;
    if (!s.bounced) return s.next >= s.styles.size();
    return !s.begun && (!s.plan || s.next >= s.plan->batches.size());
}

std::expected<LitStyles, scene::BakeError> VkBaker::Impl::end_light_call(LightCalls& run, StylesPlan& plan, BegunCall& call) {
    if (call.style) {
        const std::size_t k = call.order[0];
        auto result = light_style_rest(run.gi, call.scenes[0], *call.style);
        if (!result) return std::unexpected(result.error());
        const auto resize_start = std::chrono::steady_clock::now();
        result->irradiance.resize(run.sample_scene.luxel_count);
        this->stats.resize_ms = ms_since(resize_start);
        this->stats.layer_ms = call.layer_ms;
        this->stats.lights_ms = call.lights_ms;
        this->stats.wall_ms = ms_since(run.first_run ? run.wall_start : call.start);
        if (run.first_run) {
            this->stats.prepare_ms = run.prepare_ms;
            this->stats.stages.insert(this->stats.stages.begin(), run.prepare_stages.begin(), run.prepare_stages.end());
        }
        run.first_run = false;
        run.stats[k] = this->stats;
        LitStyles lit{{k}, {}};
        lit.results.push_back(std::move(*result));
        return lit;
    }
    const auto count = static_cast<std::uint32_t>(call.order.size());
    const std::vector<std::size_t>& order = call.order;
    const double layer_ms = call.layer_ms;
    const auto batch_start = call.start;
    auto ran = light_batch_rest(run.gi, *plan.batch, call.scenes, *call.batch);
    if (!ran) return std::unexpected(ran.error());
    for (std::uint32_t j = 0; j < count; ++j) {
        const std::size_t k = order[j];
        const auto resize_start = std::chrono::steady_clock::now();
        (*ran)[j].irradiance.resize(run.sample_scene.luxel_count);
        // Every style of the batch reports the gather's counts; its times only the first.
        VkBakeStats own = this->stats;
        own.batch_styles = count;
        own.indirect_luxels = (*ran)[j].diagnostics.indirect_luxels;
        if (j > 0) {
            own.stages.clear();
            own.submissions = 0;
            own.wall_ms = own.direct_ms = own.final_ms = own.total_gpu_ms = own.unpack_ms = own.submit_host_ms = 0.0;
            own.convergence_ms = 0.0;
            own.trace_ms = own.replay_ms = own.shadow_aa_ms = 0.0;  // the batch's, on its first style
            own.fit_ms = own.fit_host_ms = own.fit_gpu_ms = 0.0;
            own.fit_collect = VkBakeStats::FitCollectTimes{};
            own.level_ms.assign(own.level_ms.size(), 0.0);
            own.bounce_ms.assign(own.bounce_ms.size(), 0.0);
        } else {
            own.layer_ms = layer_ms;
            own.resize_ms = ms_since(resize_start);
            own.wall_ms = ms_since(run.first_run ? run.wall_start : batch_start);
            if (run.first_run) {
                own.prepare_ms = run.prepare_ms;
                own.stages.insert(own.stages.begin(), run.prepare_stages.begin(), run.prepare_stages.end());
            }
        }
        run.stats[k] = std::move(own);
    }
    run.first_run = false;
    // The results in the schedule's order (slot order differs only by the sky style).
    LitStyles lit{call.styles_of_run, {}};
    for (const std::size_t k : call.styles_of_run) {
        const auto j = static_cast<std::size_t>(std::find(order.begin(), order.end(), k) - order.begin());
        lit.results.push_back(std::move((*ran)[j]));
    }
    return lit;
}

std::expected<LitStyles, scene::BakeError> StylesBake::light_next() {
    State& s = *state_;
    if (!s.bounced) {
        const std::size_t at = s.next++;
        auto baked = s.baker.bake(scene::style_scene(s.scene, s.styles[at]));
        if (!baked) return std::unexpected(std::move(baked.error()));
        LitStyles lit{{at}, {}};
        lit.results.push_back(std::move(*baked));
        return lit;
    }
    if (!s.begun) {
        auto begun = s.impl.begin_light_call(*s.calls, *s.plan, s.plan->batches[s.next++]);
        if (!begun) return std::unexpected(begun.error());
        s.begun.emplace(std::move(*begun));
    }
    auto lit = s.impl.end_light_call(*s.calls, *s.plan, *s.begun);
    s.begun.reset();
    return lit;
}

std::expected<void, scene::BakeError> VkBaker::Impl::end_direct_light(LightCalls& run, StylesPlan& plan, BegunCall& call) {
    if (call.style) return light_style_direct_rest(run.gi, call.scenes[0], *call.style);
    return light_batch_direct_rest(run.gi, *plan.batch, call.scenes, *call.batch);
}

std::expected<void, scene::BakeError> StylesBake::light_direct() {
    State& s = *state_;
    if (!s.begun) return {};
    return s.impl.end_direct_light(*s.calls, *s.plan, *s.begun);
}

std::span<const scene::FitPoint> StylesBake::fit_layout() const noexcept {
    const VkBaker::Impl::BakeState& current = state_->impl.current;
    if (!state_->bounced || !current.fit_samples || !current.fit_samples->layout.built) return {};
    return current.fit_samples->layout.points;
}

std::span<const float> StylesBake::luxel_factor() const noexcept {
    const State& s = *state_;
    if (!s.gi || s.impl.settings.ao.mode != cascade::AoMode::Dirt || !s.gi->ao.ready()) return {};
    return s.gi->ao.luxel_factor;
}

std::span<const float> StylesBake::luxel_factor_at_fit_points() const noexcept {
    const State& s = *state_;
    if (!s.gi || s.impl.settings.ao.mode != cascade::AoMode::Dirt || !s.gi->ao.ready()) return {};
    return s.gi->ao.fit_factor;
}

scene::BakeOutput VkBaker::Impl::bake_output(AoState& ao) const {
    // -ao dirt's factor is the bake's, once (milestone 38 step 1.1): moved out of the prepared bake, which dies after
    // this call, per luxel and at the fit layout's points (when the bake has a layout).
    scene::BakeOutput output;
    if (settings.ao.mode == cascade::AoMode::Dirt && ao.ready()) {
        output.luxel_factor = std::move(ao.luxel_factor);
        output.luxel_factor_at_fit_points = std::move(ao.fit_factor);
    }
    return output;
}

scene::BakeOutput StylesBake::finish() {
    State& s = *state_;
    if (!s.bounced || !s.calls) return {};
    // last_bake_stats() keeps the last light call's statistics (a single style or a whole batch).
    s.impl.style_stats = std::move(s.calls->stats);
    scene::BakeOutput output = s.impl.bake_output(s.gi->ao);
    s.begun.reset();
    s.plan.reset();
    s.calls.reset();
    s.gi.reset();
    s.sample_scene.reset();
    // The layout moves out of the bake's samples after the prepared bake is gone, and the samples go with it (milestone
    // 39 step 2.4: nobody else reads them; steps 1.1 to 2.3 copied it for the observer).
    std::optional<FitSamples>& samples = s.impl.current.fit_samples;
    if (samples && samples->layout.built) output.fit_layout = std::move(samples->layout.points);
    samples.reset();
    return output;
}

void VkBaker::Impl::note_fit_flags(std::span<const std::uint32_t> flagged, std::size_t luxel_count) {
    if (!fit_census_on) return;
    fit_census.flagged.assign(luxel_count, 0);
    for (const std::uint32_t luxel : flagged) {
        if (luxel < luxel_count) fit_census.flagged[luxel] = 1;
    }
}

void VkBaker::Impl::census_into(FitCollectReport& times, std::size_t slot) noexcept {
    if (!fit_census_on) return;
    times.census = &fit_census;
    times.census_style = slot < current.run_styles.size() ? current.run_styles[slot] : 0;
    times.census_values = fit_census_values && fit_census.styles.empty();
}

}  // namespace hlradc::baker
