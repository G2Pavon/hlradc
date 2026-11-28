#pragma once

// A run without its bake, as stages over plain data (milestone 37 step 3.2; milestone 39 step 3.3: no class, no hidden
// state, no file I/O). No device and no baker:
//
//     prepare_lighting  -->  [the bake's light calls, and the fit's stages beside them: plan_bake_fit,
//                             fit_bake_factor, fit_light_call, kept in a RunFit]  -->  finish_lighting
//
// prepare_lighting builds the scene and refuses a lump that cannot fit; the fit's stages are functions of their
// arguments (a task may run them beside the bake) whose results the caller keeps in its RunFit; finish_lighting takes
// what the bake returned and does the rest (-ao dirt's factor, the luxel factors, the texture lights' own values, the
// encoding, the lighting lump, the statistics). src/app/main.cpp composes them with the baker (lighting::bake_and_fit) and the map's
// file (bsp::BspReader, scene::load_rad_files, bsp::BspWriter; milestone 43); a test completes a run with results of its own (test/src/TestResults.h).
//
// Photometric profile (scene/PhotometricPolicy.h): `options.profile`, else the map's worldspawn `_photometric_profile`,
// else VhltEmulation. It decides how the scene is assembled and how the result is encoded (Modern 255 L'^(1/2.2)
// with C1 highlight shoulder; VHLT 256 L^0.55): one curve for the baker, the fit and the writer (milestone 33 step 3.10).

#include <bsp/BspFile.h>
#include <bsp/LightingLump.h>
#include <bsp/LightmapEncoding.h>

#include <scene/BspSceneBuilder.h>
#include <scene/BakeResult.h>
#include <scene/FitTypes.h>
#include <scene/LightmapFitOptions.h>
#include <scene/LightmapFitStage.h>
#include <scene/StageTimes.h>
#include <scene/builder/FaceRoles.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace hlradc::scene {

/// What a run did.
struct LightingStats {
    std::size_t luxel_count{0};       ///< Luxels baked (every lightmapped face).
    std::size_t light_count{0};       ///< Lights in the scene.
    std::size_t occluder_count{0};    ///< Triangles that cast shadows.
    std::size_t emitter_count{0}; ///< Faces that emit (texture lights, EMISSIVE_* fallback): BakeScene::emitters.
    std::size_t lighting_bytes{0};    ///< Size of the written LUMP_LIGHTING (3 bytes per luxel and style layer).
    std::size_t lit_luxels{0};        ///< Stored luxels (of every style layer) with any non-zero channel.
    BakeStats bake{};           ///< What the baker reported for style 0 (GI bounces, cascades, timing).
    std::size_t light_styles{1};      ///< Lightstyles baked (style 0 plus every other style of a light).
    PhotometricProfile profile{PhotometricProfile::VhltEmulation};  ///< The profile the map was baked with.
    std::size_t invalid_luxels{0};    ///< Luxels whose sample point is in solid, reconstructed by the baker.
    std::size_t footprint_luxels{0};  ///< Boundary luxels cut by geometry, the mean of their footprint sub-samples.
    std::size_t shared_edge_cells{0}; ///< Cells on edges shared by coplanar faces whose copies end with one value.
    builder::BrushEntityStats brush_entities{};  ///< Brush-entity faces by role (shadows, lit only, excluded).
    /// The lightmap fit (scene/LightmapFitStage.h), summed over the styles fitted.
    std::size_t fit_styles{0};
    std::size_t fit_point_count{0};
    double fit_prepare_ms{0.0};
    double fit_prepare_reach_ms{0.0};
    std::string fit_prepare_detail;  ///< The rest of prepare_fit, by phase.
    double fit_band_limit_ms{0.0};
    double fit_solve_ms{0.0};
    std::size_t fit_unconverged{0};
    std::size_t fit_largest_group{0};      ///< Unknowns of the largest group (LightmapFitStats).
    std::size_t fit_supported_channels{0}; ///< Summed over styles (LightmapFitStats).
    std::size_t fit_channels_at_bound{0};
    /// apply_fit by piece, summed over the styles (LightmapFitStats' band_* and solve_* fields; milestone 18 step 1.0).
    LightmapFitStats fit_apply{};
    double fit_post_ms{0.0};  ///< The texture lights' own values and the writer (encoding every layer).
    /// What was left of the fit when the bake's last light call returned (wall ms): the previous call's fit, the last
    /// call's (milestone 39: the plan beside the first light call, each call's fit beside the next one, the last after
    /// it). fit_prepare_ms, fit_band_limit_ms and fit_solve_ms are the stages' own times, mostly beside the bake.
    double fit_tail_ms{0.0};
    double scene_ms{0.0};  ///< BspSceneBuilder (the fit's topology included).
    double bake_ms{0.0};   ///< From the end of prepare to the fit's tail: the bake (its preparation and fit samples included).
    /// The run stage by stage, in order (scene/StageTimes.h; milestone 32 phase 0.2): the scene build's stages
    /// ("scene: ...", SceneBuildStats), then the lighting's ("lighting: ..."): the bake (the baker's preparation
    /// included), the fit's tail, the factor's fit, the factors and the texture lights' own values, the encoding,
    /// the teardown; a test's run of a map file adds the file's read and write ("file: ...", MapRun.h's run_map_file). The bake's
    /// stages are the caller's ("lighting: bake", "lighting: fit tail"), given to finish_lighting.
    std::vector<StageTime> stages;
    std::vector<std::string> warnings;  ///< From entity translation and texture lookup.
};

/// The fit's preparation for a bake (plan_bake_fit; milestone 39 step 2.6): the plan of its layout, the
/// times of its preparation, and -ao dirt's factor fitted with it (none when the bake has none, or no plan of its points).
struct PlannedFit {
    FitPlanPtr plan;
    LightmapFitStats stats;
    std::optional<std::vector<float>> factor;
};

/// What a run made (finish_lighting): the map's lighting lump, not yet in it, and the statistics.
struct LightingOutput {
    bsp::LightingLump lighting;
    LightingStats stats;
};

/// A failed run: which step failed and why.
struct LightingError {
    std::string stage;    ///< "read", "scene", "bake", "fit", "encode" or "write".
    std::string message;
    /// What the run had warned about before it failed (the .rad files, entity translation, texture
    /// lookup), so a failed run still reports them.
    std::vector<std::string> warnings{};
};

/// What a run lights and how (prepare_lighting): the scene build, its lightstyles (styles_present: 0 first), the output
/// curve and the fit's options; the scene build's warnings and stages, and the limits the lump is written under.
struct LightingInputs {
    SceneBuild scene_build;  ///< Its BVHs handed on to the scene (BakeScene::occluder_tree, dirt_occluder_tree).
    std::vector<std::uint8_t> styles;
    bsp::LightmapEncoding encoding{};
    LightmapFitOptions fit_options;
    std::size_t max_lighting_bytes{0};
    std::int32_t max_rect_steps{0};
    double scene_ms{0.0};
    std::vector<StageTime> stages;      ///< The scene build's.
    std::vector<std::string> warnings;  ///< The scene build's.

    [[nodiscard]] const BakeScene& scene() const noexcept { return scene_build.scene; }
};

/// The first stage of a run on `bsp` (read only): builds the scene, refuses a lump that cannot fit (nothing is baked
/// then; stage "encode"). A failure carries what the scene build had warned about.
[[nodiscard]] std::expected<LightingInputs, LightingError> prepare_lighting(const bsp::BspFile& bsp, const SceneBuildOptions& options = {});

// The lightmap fit, a light call at a time (scene/LightmapFitStage.h; milestone 39 steps 2.3, 2.6). `results[i]` is the
// style layer `layers[i]` (an index into LightingInputs::styles); `layout` is the bake's fit layout, which results with
// fit values alone follow (BakeOutput::fit_layout).

/// The fit's preparation for a bake of `scene`: plan_fit of `layout` and, given -ao dirt's factor per luxel and at the
/// layout's points (BakeOutput::luxel_factor, luxel_factor_at_fit_points), that factor's one fit with the plan
/// (fit_bake_factor). A function of its arguments: a task may run it beside the bake. Nothing without a fit topology
/// or a layout.
[[nodiscard]] std::expected<PlannedFit, std::string> plan_bake_fit(const BakeScene& scene, std::span<const FitPoint> layout,
                                                                  std::span<const float> factor, std::span<const float> factor_at_layout,
                                                                  const bsp::LightmapEncoding& encoding, const LightmapFitOptions& options);
/// The factor's part of plan_bake_fit alone, on a preparation made without it: `planned` with -ao dirt's factor fitted
/// with its plan (fit_luxel_factor; as it is when it failed, holds no plan, or the factor does not follow its layout).
[[nodiscard]] std::expected<PlannedFit, std::string> fit_bake_factor(std::expected<PlannedFit, std::string> planned, const BakeScene& scene,
                                                                    std::span<const float> factor, std::span<const float> factor_at_layout,
                                                                    const bsp::LightmapEncoding& encoding, const LightmapFitOptions& options);
/// One light call's results fitted with `plan` (fit_styles over the inputs' scene, curve and options). A function of
/// its arguments: a task may run it beside the bake.
[[nodiscard]] std::expected<FittedStyles, std::string> fit_light_call(const LightingInputs& inputs, const FitPlan* plan,
                                                                     std::span<const std::size_t> layers, std::vector<BakeResult> results);

/// The run's fit as it goes, kept on the run's thread: the plan of the bake's layout, -ao dirt's factor fitted with it,
/// the statistics in style order, the first failure (the run then fails at finish_lighting, stage "fit", and the
/// caller fits no more).
struct RunFit {
    FitPlanPtr plan;
    std::optional<std::vector<float>> factor;
    LightmapFitStats total;
    std::size_t styles{0};  ///< The style layers fitted.
    std::string error;

    /// Takes the fit's preparation (its times into the statistics; its factor for finish_lighting).
    void keep_plan(std::expected<PlannedFit, std::string> planned);
    /// Takes one light call's fit; returns its results fitted (`count` empty ones when it failed).
    [[nodiscard]] std::vector<BakeResult> keep_fitted(std::expected<FittedStyles, std::string> fitted, std::size_t count);
    [[nodiscard]] bool failed() const noexcept { return !error.empty(); }
};

/// The fit's stages in sequence on the caller's thread (scene tests, and a bake whose layout came with its first
/// light call's end): the plan at the first call that brings fit values, then the call's fit, kept in `fit`. Returns
/// the results fitted (as given once the fit failed).
[[nodiscard]] std::vector<BakeResult> fit_in_sequence(const LightingInputs& inputs, RunFit& fit, std::span<const std::size_t> layers,
                                                      std::vector<BakeResult> results, std::span<const FitPoint> layout);

/// What the bake of a run made, with its fit beside it (lighting::bake_and_fit; a test's own bake): the bake's output
/// (one result per style, each through the fit), the run's fit, and the bake's stages as the caller timed them
/// ("lighting: bake", "lighting: fit tail").
struct BakeAndFit {
    std::expected<BakeOutput, BakeError> baked;
    RunFit fit;
    std::vector<StageTime> stages;
};

/// The last stage of a run, given what the bake of inputs.scene() and inputs.styles returned (one result per style, in
/// order, each through the fit, and the bake's own factor), the run's fit and the bake's stages as the caller timed them
/// ("lighting: bake", "lighting: fit tail"): -ao dirt's factor fitted (kept from plan_bake_fit, or fitted here with the
/// fit's plan), the luxel factors, style 0's texture lights' own values (apply_emitter_lightmaps, as the reference
/// compiler writes them), the encoding and the lighting lump of `bsp` (made, not written: milestone 41; the caller puts it
/// into its map, bsp::apply_lighting_lump), the statistics; the inputs freed in the stage "lighting: teardown". A failed
/// bake is the run's failure at stage "bake", then a failed fit at stage "fit"; a failure carries the run's warnings.
[[nodiscard]] std::expected<LightingOutput, LightingError> finish_lighting(LightingInputs inputs, const bsp::BspFile& bsp, BakeAndFit bake);

}  // namespace hlradc::scene
