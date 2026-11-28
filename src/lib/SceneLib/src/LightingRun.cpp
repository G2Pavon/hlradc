#include <scene/LightingRun.h>

// A run without its bake, as stages over plain data (scene/LightingRun.h; milestone 39 step 3.3): their steps,
// then prepare_lighting, the fit's stages and finish_lighting.

#include <scene/BspLightingWriter.h>
#include <scene/BspSceneBuilder.h>
#include <scene/EmitterLightmaps.h>
#include <scene/LightStyles.h>
#include <scene/LightmapFitStage.h>
#include <scene/LuxelDilation.h>
#include <scene/LuxelFactor.h>
#include <scene/PhotometricPolicy.h>
#include <scene/StageClock.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace hlradc::scene {

namespace {

std::unexpected<LightingError> fail(std::string stage, std::string message) {
    return std::unexpected(LightingError{std::move(stage), std::move(message)});
}

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

/// The scene of the BSP, the encoding of its profile and the build's warnings and stages.
std::expected<void, LightingError> build_scene(LightingInputs& inputs, const bsp::BspFile& bsp, const SceneBuildOptions& options) {
    const auto build_start = std::chrono::steady_clock::now();
    auto result = BspSceneBuilder::build(bsp, options);
    if (!result) return fail("scene", result.error().message);
    inputs.scene_build = std::move(*result);
    inputs.scene_ms = ms_since(build_start);
    inputs.stages = inputs.scene_build.stats.stages;
    inputs.encoding = photometric_policy(inputs.scene().profile).encoding;  // the profile's curve, as the baker and edge-AO read it
    inputs.warnings = std::move(inputs.scene_build.warnings);
    inputs.scene_build.warnings.clear();
    // One BVH a run (milestone 35 step 2.2): the trees the build made go with the scene to whoever reads it.
    const auto hand_on = [](std::optional<bvh::Bvh>& built, std::shared_ptr<const bvh::Bvh>& shared) {
        if (!built) return;
        shared = std::make_shared<const bvh::Bvh>(std::move(*built));
        built.reset();
    };
    hand_on(inputs.scene_build.occluder_tree, inputs.scene_build.scene.occluder_tree);
    hand_on(inputs.scene_build.dirt_occluder_tree, inputs.scene_build.scene.dirt_occluder_tree);
    return {};
}

/// Style 0 of every lightmapped luxel is written whatever the bake gives: a lump that cannot fit the limit is known
/// before any baker work, not after the bake.
std::expected<void, LightingError> refuse_oversized(const LightingInputs& inputs) {
    const BakeScene& scene = inputs.scene();
    if (const std::size_t floor = scene.luxels.size() * 3; floor > inputs.max_lighting_bytes) {
        return fail("encode", "LUMP_LIGHTING needs at least " + std::to_string(floor) + " bytes (style 0 of " +
                                  std::to_string(scene.luxels.size()) + " luxels), more than the limit of " +
                                  std::to_string(inputs.max_lighting_bytes) + "; nothing was baked");
    }
    return {};
}

/// Lightstyles (scene/LightStyles.h): one result per style present, style 0 first, each its own lightmap layer, each
/// through the fit (milestone 17, scene/LightmapFitStage.h: each style whose bake brought its point samples got the luxel
/// values whose engine reconstruction is closest to its band-limited light).
std::expected<void, LightingError> check_bake(const LightingInputs& inputs, const std::expected<BakeOutput, BakeError>& baked,
                                              const RunFit& fit) {
    if (!baked) return fail("bake", baked.error().message);
    if (baked->results.size() != inputs.styles.size()) {
        return fail("bake", "the baker returned " + std::to_string(baked->results.size()) + " lightstyles for " +
                                std::to_string(inputs.styles.size()));
    }
    if (fit.failed()) return fail("fit", fit.error);
    return {};
}

/// -ao dirt's factor per luxel after the fit, before the emitters' own values (scene/LuxelFactor.h, milestone 31.1):
/// fitted itself, once, with the light's plan, so faces that continue each other agree on their shared edge. The bake
/// returns it once (BakeOutput, milestone 38 step 1.1); the run fits it with its plan, beside the bake (plan_bake_fit,
/// fit_bake_factor, kept by RunFit::keep_plan) or here (milestone 39: one road; until then a thread beside the bake
/// fitted the copies the baker told it, and the run compared them bit for bit with the output's). Without a plan of its
/// points (no fit topology) the factor is the baker's, per luxel. The output's copies are freed (milestone 38).
std::expected<std::vector<float>, LightingError> fit_luxel_factor_once(const LightingInputs& inputs, BakeOutput& output, RunFit& fit) {
    std::vector<float> factor;
    if (output.luxel_factor.empty()) return factor;
    const FitPlan* plan = fit.plan.get();
    if (fit.factor) {
        factor = std::move(*fit.factor);  // fitted beside the bake, from these values
        fit.factor.reset();
    } else if (plan != nullptr && output.luxel_factor_at_fit_points.size() == fit_plan_points(*plan)) {
        try {
            factor = fit_luxel_factor(*plan, inputs.scene(), output.luxel_factor_at_fit_points, output.luxel_factor, inputs.encoding,
                                      inputs.fit_options);
        } catch (const std::exception& e) {
            return fail("fit", std::string("the lightmap fit failed: ") + e.what());
        } catch (...) {
            return fail("fit", "the lightmap fit failed");
        }
    } else {
        factor = std::move(output.luxel_factor);
    }
    std::vector<float>().swap(output.luxel_factor);
    std::vector<float>().swap(output.luxel_factor_at_fit_points);
    return factor;
}

/// Style 0's texture lights' own values (apply_emitter_lightmaps), added to its layer. The results are in `styles` order.
void apply_emitter_lightmaps_of_style0(const LightingInputs& inputs, std::vector<BakeResult>& results) {
    const BakeScene& scene = inputs.scene();
    if (!results.empty() && !inputs.styles.empty() && inputs.styles.front() == 0 && results.front().irradiance.size() == scene.luxels.size()) {
        apply_emitter_lightmaps(scene, results.front());
    }
}

/// The run's statistics; the stats take the run's warnings (its stages and times are added by finish_lighting).
LightingStats make_stats(LightingInputs& inputs, std::span<const std::uint8_t> lighting, const BakeOutput& output, const RunFit& fit) {
    const BakeScene& scene = inputs.scene();
    const LightmapFitStats& fit_total = fit.total;
    LightingStats stats;
    stats.fit_apply = fit_total;
    stats.fit_styles = fit.styles;
    stats.fit_point_count = fit_total.points;
    stats.fit_prepare_ms = fit_total.prepare_ms;
    stats.fit_prepare_reach_ms = fit_total.prepare_reach_ms;
    stats.fit_prepare_detail = "lists " + std::to_string(static_cast<int>(fit_total.prepare_lists_ms)) + " ms, supports " +
                               std::to_string(static_cast<int>(fit_total.prepare_supports_ms)) + " ms, groups " +
                               std::to_string(static_cast<int>(fit_total.prepare_groups_ms)) + " ms";
    stats.fit_band_limit_ms = fit_total.band_limit_ms;
    stats.fit_solve_ms = fit_total.solve_ms;
    stats.fit_unconverged = fit_total.unconverged;
    stats.fit_largest_group = fit_total.largest_group;
    stats.fit_supported_channels = fit_total.supported_channels;
    stats.fit_channels_at_bound = fit_total.channels_at_bound;
    stats.luxel_count = scene.luxels.size();
    stats.light_count = scene.lights.size();
    stats.occluder_count = scene.occluders.size();
    stats.emitter_count = scene.emitters.size();
    stats.lighting_bytes = lighting.size();
    for (std::size_t i = 0; i + 3 <= lighting.size(); i += 3) {
        if (lighting[i] != 0 || lighting[i + 1] != 0 || lighting[i + 2] != 0) ++stats.lit_luxels;
    }
    stats.bake = output.results[0].diagnostics;
    stats.light_styles = inputs.styles.size();
    stats.profile = scene.profile;
    stats.invalid_luxels = count_invalid_luxels(scene.luxels);
    stats.footprint_luxels = scene.footprint_luxels.size();
    stats.shared_edge_cells = scene.shared_edge_cells.size();
    stats.brush_entities = inputs.scene_build.brush_entities;
    stats.warnings = std::move(inputs.warnings);
    inputs.warnings.clear();
    return stats;
}

/// After the fit: -ao dirt's factor, the luxel factors and the emitters' own values, the encoding and the lump.
std::expected<LightingOutput, LightingError> finish_stages(LightingInputs& inputs, const bsp::BspFile& bsp, BakeOutput& output, RunFit& fit,
                                                          StageClock& clock) {
    const BakeScene& scene = inputs.scene();
    clock.next("lighting: factor fit");
    const auto t_post = std::chrono::steady_clock::now();
    auto luxel_factor = fit_luxel_factor_once(inputs, output, fit);
    if (!luxel_factor) return std::unexpected(std::move(luxel_factor.error()));

    clock.next("lighting: factors, emitter lightmaps");
    // What follows the fit (milestone 33 step 3.9), in linear light: every layer times the run's luxel factor (dirt's,
    // fitted, times edge AO's: geometry only, made by the scene build, milestone 31.2), then style 0's texture lights'
    // own values (scene/EmitterLightmaps.h).
    const std::vector<float> factor = combine_luxel_factors(std::move(*luxel_factor), inputs.scene_build.edge_ao_factor);
    for (BakeResult& result : output.results) apply_luxel_factor(result, factor);
    apply_emitter_lightmaps_of_style0(inputs, output.results);

    clock.next("lighting: encoding, lighting lump");
    // Every layer through the output curve (tonemap, quantize_rgb8), then the lump: style slots, offsets, LUMP_LIGHTING.
    // The lump is a value (milestone 41): the BSP is only read here; the caller puts the lump into its map.
    std::vector<BspLightingWriter::StyleResult> layers;
    for (std::size_t k = 0; k < inputs.styles.size(); ++k) layers.push_back({inputs.styles[k], &output.results[k]});
    const auto encoded = BspLightingWriter::encode_lightmaps(scene, layers, inputs.encoding);
    if (!encoded) return fail("encode", encoded.error().message);
    auto lump = BspLightingWriter::make_lighting_lump(bsp, scene, *encoded, inputs.max_lighting_bytes, inputs.max_rect_steps);
    if (!lump) return fail("encode", lump.error().message);
    clock.end();

    LightingStats stats = make_stats(inputs, lump->lump.bytes, output, fit);
    stats.fit_post_ms = ms_since(t_post);
    if (lump->dropped_faces > 0) {
        stats.warnings.push_back(std::to_string(lump->dropped_faces) + " face(s) are lit by more than 4 lightstyles; the extra styles were dropped");
    }
    return LightingOutput{std::move(lump->lump), std::move(stats)};
}

}  // namespace

std::expected<LightingInputs, LightingError> prepare_lighting(const bsp::BspFile& bsp, const SceneBuildOptions& options) {
    // The scene, the refusal of a lump that cannot fit, the styles to bake. A failure carries what the run warned about.
    LightingInputs inputs;
    inputs.max_lighting_bytes = options.max_lighting_bytes;
    inputs.max_rect_steps = options.max_rect_steps;
    auto prepared = [&]() -> std::expected<void, LightingError> {
        if (auto built = build_scene(inputs, bsp, options); !built) return std::unexpected(std::move(built.error()));
        if (auto fits = refuse_oversized(inputs); !fits) return std::unexpected(std::move(fits.error()));
        inputs.styles = styles_present(inputs.scene());
        inputs.fit_options = options.fit_options;
        if (inputs.fit_options.threads == 0) inputs.fit_options.threads = options.threads;
        return {};
    }();
    if (!prepared) {
        prepared.error().warnings.insert(prepared.error().warnings.begin(), inputs.warnings.begin(), inputs.warnings.end());
        return std::unexpected(std::move(prepared.error()));
    }
    return inputs;
}

std::expected<PlannedFit, std::string> fit_bake_factor(std::expected<PlannedFit, std::string> planned, const BakeScene& scene,
                                                       std::span<const float> factor, std::span<const float> factor_at_layout,
                                                       const bsp::LightmapEncoding& encoding, const LightmapFitOptions& options) {
    if (!planned || !planned->plan || factor.empty() || factor_at_layout.size() != fit_plan_points(*planned->plan)) return planned;
    try {
        planned->factor = fit_luxel_factor(*planned->plan, scene, factor_at_layout, factor, encoding, options);
    } catch (const std::exception& e) {
        return std::unexpected(std::string("the lightmap fit failed: ") + e.what());
    } catch (...) {
        return std::unexpected(std::string("the lightmap fit failed"));
    }
    return planned;
}

std::expected<PlannedFit, std::string> plan_bake_fit(const BakeScene& scene, std::span<const FitPoint> layout, std::span<const float> factor,
                                                     std::span<const float> factor_at_layout, const bsp::LightmapEncoding& encoding,
                                                     const LightmapFitOptions& options) {
    // The plan (scene/LightmapFitStage.h; the scene build's occluder BVH, BakeScene::occluder_tree), then -ao dirt's factor
    // fitted itself, once, with it (scene/LuxelFactor.h, milestone 31.1), as the run's preparation of the fit.
    PlannedFit planned;
    if (scene.fit_topology.empty() || layout.empty()) return planned;
    auto plan = plan_fit(scene, layout, options, &planned.stats);
    if (!plan) return std::unexpected(std::move(plan.error()));
    planned.plan = std::move(*plan);
    return fit_bake_factor(std::move(planned), scene, factor, factor_at_layout, encoding, options);
}

std::expected<FittedStyles, std::string> fit_light_call(const LightingInputs& inputs, const FitPlan* plan, std::span<const std::size_t> layers,
                                                        std::vector<BakeResult> results) {
    return fit_styles(inputs.scene(), plan, layers, std::move(results), inputs.encoding, inputs.fit_options);
}

void RunFit::keep_plan(std::expected<PlannedFit, std::string> planned) {
    if (!planned) {
        if (error.empty()) error = std::move(planned.error());
        return;
    }
    add_fit_stats(total, planned->stats);
    if (planned->plan) plan = std::move(planned->plan);
    if (planned->factor) factor = std::move(planned->factor);
}

std::vector<BakeResult> RunFit::keep_fitted(std::expected<FittedStyles, std::string> fitted, std::size_t count) {
    if (!fitted) {
        if (error.empty()) error = std::move(fitted.error());
        return std::vector<BakeResult>(count);
    }
    add_fit_stats(total, fitted->stats);
    styles += fitted->styles;
    return std::move(fitted->results);
}

std::vector<BakeResult> fit_in_sequence(const LightingInputs& inputs, RunFit& fit, std::span<const std::size_t> layers,
                                        std::vector<BakeResult> results, std::span<const FitPoint> layout) {
    // One light call's fit in sequence (milestone 39 step 2.3): the plan at the first call whose results bring fit values
    // alone, then the call's results. Until milestone 39 a thread did this beside the bake, as the baker reported each
    // style; the output is the same bit for bit (a style's fit reads the scene, the plan and that style's values only).
    if (fit.failed()) return results;
    const bool values = std::ranges::any_of(results, [](const BakeResult& r) { return !r.fit_values.empty(); });
    if (!fit.plan && values) fit.keep_plan(plan_bake_fit(inputs.scene(), layout, {}, {}, inputs.encoding, inputs.fit_options));
    if (fit.failed()) return results;
    const std::size_t count = results.size();
    return fit.keep_fitted(fit_light_call(inputs, fit.plan.get(), layers, std::move(results)), count);
}

std::expected<LightingOutput, LightingError> finish_lighting(LightingInputs inputs, const bsp::BspFile& bsp, BakeAndFit bake) {
    std::expected<BakeOutput, BakeError>& baked = bake.baked;
    RunFit& fit = bake.fit;
    const std::vector<StageTime>& bake_stages = bake.stages;
    // The bake checked, the stages after the fit, the statistics; then the teardown as a stage of its own: the scene, the
    // fit's plan and the layers are freed there, not at the return. A failed run still reports what it had warned about.
    auto made_output = [&]() -> std::expected<LightingOutput, LightingError> {
        if (auto checked = check_bake(inputs, baked, fit); !checked) return std::unexpected(std::move(checked.error()));
        std::vector<StageTime> stages = inputs.stages;
        stages.insert(stages.end(), bake_stages.begin(), bake_stages.end());
        StageClock clock(stages);
        auto made = finish_stages(inputs, bsp, *baked, fit, clock);
        clock.end();
        if (made) {
            made->stats.stages = std::move(stages);
            made->stats.scene_ms = inputs.scene_ms;
            for (const StageTime& stage : bake_stages) {
                if (stage.name == "lighting: bake") made->stats.bake_ms = stage.wall_ms;
                if (stage.name == "lighting: fit tail") made->stats.fit_tail_ms = stage.wall_ms;
            }
        }
        return made;
    }();
    if (!made_output) {
        made_output.error().warnings.insert(made_output.error().warnings.begin(), inputs.warnings.begin(), inputs.warnings.end());
        return made_output;
    }
    StageClock clock(made_output->stats.stages);
    clock.next("lighting: teardown");
    {
        const LightingInputs freed = std::move(inputs);
        const RunFit fit_freed = std::move(fit);
        const std::expected<BakeOutput, BakeError> output_freed = std::move(baked);
    }
    return made_output;
}

}  // namespace hlradc::scene
