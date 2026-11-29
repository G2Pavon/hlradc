#pragma once

#include <bsp/BspError.h>
#include <bsp/BspFile.h>
#include <bsp/LightingLump.h>
#include <bsp/FaceLuxelGeometry.h>
#include <bvh/BvhTypes.h>

#include <scene/BakeScene.h>
#include <scene/EdgeAo.h>
#include <scene/LightmapFitOptions.h>
#include <scene/StageTimes.h>
#include <scene/Texlights.h>
#include <scene/builder/BrushEntityStats.h>
#include <scene/builder/SmoothingAngle.h>

#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace hlradc::scene {

/// What the scene build cost, stage by stage, in the order the stages ran (scene/StageTimes.h; milestone 32
/// phase 0.2). Stages that did not run (no luxels, edge ambient occlusion or the fit off) are absent.
struct SceneBuildStats {
    std::vector<StageTime> stages;
};

struct SceneBuild {
    BakeScene scene;
    std::vector<std::string> warnings;  ///< Entities skipped or defaulted while translating.
    /// Brush entities by role (builder::face_roles): which faces cast shadows, are lit, or neither.
    builder::BrushEntityStats brush_entities;
    /// Edge ambient occlusion's factor per scene luxel (scene/EdgeAo.h, milestone 31.2), for the lighting pipeline to
    /// multiply after the fit; empty when SceneBuildOptions::edge_ao is off. Geometry only.
    std::vector<float> edge_ao_factor;
    /// The BVH of scene.occluders the classification stages built (bvh::build_bvh, default options), kept so that the
    /// lightmap fit's plan and the baker do not build it again (milestone 32 step 1.5, milestone 35 step 2.2:
    /// prepare_lighting hands it on as BakeScene::occluder_tree); empty without luxels.
    std::optional<bvh::Bvh> occluder_tree;
    /// The BVH of dirt_occluders(scene) edge ambient occlusion built, kept for -ao dirt (BakeScene::dirt_occluder_tree); empty
    /// without edge-AO or without dirt_only_occluders (the occluders' tree is then the same tree and was read instead).
    std::optional<bvh::Bvh> dirt_occluder_tree;
    SceneBuildStats stats;  ///< The build's stage times.
};

/// Maximum value accepted for SceneBuildOptions::sky_brightness / CLI `-sky-brightness`.
inline constexpr float kMaxSkyBrightness = 2.0f;

/// True when `scale` is a valid `light_environment` brightness multiplier ([0, kMaxSkyBrightness]; NaN is outside).
[[nodiscard]] constexpr bool sky_brightness_valid(float scale) noexcept {
    return scale >= 0.0f && scale <= kMaxSkyBrightness;
}

struct SceneBuildOptions {
    /// Texture lights from outside the map (`.rad` files), used for textures the map's own
    /// `light_surface` and `info_texlights` entities do not list.
    TexlightTable texlights;
    /// EMISSIVE_* textures without a texture-light entry emit kEmissiveFallbackLmu. false turns the
    /// fallback off (as in the reference compiler, which has none): for apples-to-apples comparisons.
    bool emissive_fallback{true};
    /// Photometric conventions (scene/PhotometricPolicy.h), recorded in BakeScene::profile. When
    /// unset, the map's worldspawn `_photometric_profile` ("modern_physical" / "vhlt_emulation")
    /// decides, and without it VhltEmulation (the default). An unknown value is a warning.
    std::optional<PhotometricProfile> profile;
    /// Phong smoothing angle (scene/builder/ShadingNormals.h): facets of a curved surface whose
    /// normals differ by at most this many degrees are shaded as one smooth surface. Default 50
    /// (builder::kDefaultSmoothingAngleDegrees); 0 turns smoothing off.
    float smoothing_angle_degrees{builder::kDefaultSmoothingAngleDegrees};
    /// Threads of the parallel stages (parallel/ParallelFor.h; 0 = every hardware thread). The scene is
    /// bitwise identical for every value.
    unsigned threads{0};
    /// Cull point and spot lights by the map's PVS per sample (BakeScene::light_candidates; M14
    /// phase 3, decision Q1). False gives the pre-M14 output exactly (every light for every sample),
    /// including the light that leaks through faceless world solid.
    bool cull_lights_by_pvs{true};
    /// Continue luxels past a fold onto the neighbour face (scene/builder/LuxelContinuation.h,
    /// milestone 16 decision Q1'). False gives the pre-M16 sample points (comparisons, audits).
    bool continue_luxels{true};
    /// The face extent limit (bsp::FaceLuxelGeometry): the format's, bsp::kMaxLuxelRectSteps
    /// (18 x 18 luxels). bsp::kAuditMaxLuxelRectSteps only for OFFLINE audit copies whose lightmap density
    /// was raised (milestone 17's high-density references): their
    /// output is not playable. finish_lighting passes it to the writer too. Never set by the CLI.
    std::int32_t max_rect_steps{bsp::kMaxLuxelRectSteps};
    /// The largest LUMP_LIGHTING the writer may produce: the engine's, bsp::kDefaultLightingLumpLimit (48 MiB).
    /// prepare_lighting refuses a map whose style 0 alone (3 bytes per luxel) exceeds
    /// it before anything is baked, and the writer refuses a result whose styles exceed it. Never set
    /// by the CLI (tests lower it).
    std::size_t max_lighting_bytes{bsp::kDefaultLightingLumpLimit};
    /// Build BakeScene::fit_topology (scene/builder/FitTopologyBuilder.h) so the lightmap fit (milestone 17,
    /// scene/LightmapFitStage.h) can run after the bake. Off: no topology, the bake's values unfitted.
    bool build_fit_topology{true};
    /// The fit stage's options for the run (its `threads` is this struct's); milestone 19
    /// step 2.B: the instruments select candidates through it.
    LightmapFitOptions fit_options{};
    /// Edge ambient occlusion (scene/EdgeAo.h, milestone 31.2): off by default (every byte as without it); the CLI's
    /// -edge concave | all, -edge-strength, -edge-distance.
    EdgeAoSettings edge_ao{};
    /// Linear brightness multiplier applied to every `light_environment` contribution (sun directional light, sky dome
    /// radiance, and `_ambient`), in [0, kMaxSkyBrightness] (default 1.0: unchanged; 0 turns it off; the CLI's
    /// `-sky-brightness`).
    float sky_brightness{1.0f};
};

/// Assembles the baker-facing BakeScene from a parsed BSP. The work is done by the stages of
/// scene/builder/ (one responsibility each, see there); this class orders them:
///  * `luxels`: one LuxelSample per luxel of every lightmapped face, face after
///    face, in LUMP_LIGHTING order (row-major, s fastest). `position` is the
///    exact surface point and `normal` the lit-side face normal; the 1-unit
///    normal offset is applied by `LuxelSample::trace_origin()`, not baked into
///    `position`, so it can never be applied twice.
///    Each luxel also carries its chart and integer lattice coordinates.
///  * `charts`: bsp::build_lightmap_charts (coplanar, same texture projection,
///    edge-connected faces), in the same order.
///  * `faces`: one SceneFace per BSP face: front normal, albedo (bsp::texture_reflectivity
///    with the profile's reflectivity_gamma/scale: VHLT 1.76 / 0.7, Modern 2.2 / 1 (sRGB decode);
///    the profile's default_albedo when the texture is not embedded, one summary warning per map),
///    and for lightmapped faces their chart and luxel rectangle (`first_luxel`
///    indexes `luxels`).
///  * `lights` / `ambient` / `sky_radiance`: from the entity lump (see BspEntityTranslator).
///  * `emitters`: texture lights (scene/Texlights.h). A face emits if its texture has an entry in
///    the map's `light_surface` or `info_texlights` entities or, failing that, in `options.texlights`;
///    else, if its name starts with EMISSIVE_ (case-insensitive), with kEmissiveFallbackLmu on every
///    channel (one summary warning per map). A value V (lmu) gives radiance
///    PhotometricPolicy::emission_radiance (VHLT: lmu_to_linear(V * reflectivity) / pi with the
///    surface's albedo; Modern: lmu_to_linear(V) / pi, or lmu_to_linear(V * reflectivity) / pi for
///    `light_surface`) and `own_lightmap_value` lmu_to_linear(V) (LightUnits.h). Sky faces never emit.
///  * `profile`: options.profile, else the worldspawn's `_photometric_profile`, else VhltEmulation.
///  * `LuxelSample::valid` (per luxel, every lightmapped face): false when the trace origin is in
///    solid or sky contents of the world's BSP tree (bsp::point_contents: a lattice point inside an
///    adjacent brush), of the tree of an occluding brush model (a func_wall standing on the floor),
///    or of the face's own model's tree (builder::SolidSpace), or when the luxel lies outside its
///    face polygon and the segment from the closest point of the polygon to it (both 1 unit off the
///    plane) crosses an occluder (a lattice point past a thin brush, on its far side). Without a BSP
///    tree only the second test applies. Footprints and shared edge cells cover every lightmapped
///    face too.
///  * Brush entities (builder::face_roles): every face takes the role of its model's entity class
///    (the world and func_wall, func_door, ...: occluder and lightmapped; func_breakable and
///    func_illusionary: lightmapped only; func_ladder, trigger_*, models without an entity: neither), and faces
///    with a tool texture (aaatrigger, null, skip, hint, clip, origin) are neither. A face that is
///    not lightmapped has no luxels, no chart and no rectangle in `faces` (the writer gives it
///    lightofs -1); charts never span two models. Each brush model is placed at its entity's
///    `origin` (builder::face_origins; unrotated): luxel positions, polygons, occluders, chart frames
///    and lightmap indexing are in world space, while luxel rectangles keep the stored geometry's sizes.
///  * `LuxelSample::shading_normal` (luxels and footprint sub-samples): the Phong normal of faceted
///    curved surfaces (builder::ShadingNormals, options.smoothing_angle_degrees), zero (flat) on
///    every face without a smoothable neighbour.
///  * `occluders`: every occluding face (above) except sky faces (texture name
///    "sky*", the engine's SURF_DRAWSKY), fan-triangulated from its first
///    vertex (faces are convex, so a face with n vertices gives n - 2
///    triangles). Triangles keep the face winding. Liquids and other
///    non-sky TEX_SPECIAL surfaces are included.
class BspSceneBuilder {
public:
    [[nodiscard]] static std::expected<SceneBuild, bsp::BspError> build(const bsp::BspFile& bsp,
                                                                            const SceneBuildOptions& options = {});

    /// Reads the BSP at `path` and builds its scene.
    [[nodiscard]] static std::expected<SceneBuild, bsp::BspError> build_file(const std::filesystem::path& path,
                                                                                 const SceneBuildOptions& options = {});
};

}  // namespace hlradc::scene
