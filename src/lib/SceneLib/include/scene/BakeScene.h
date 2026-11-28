#pragma once

#include <bvh/BvhTypes.h>
#include <bvh/Triangle.h>

#include <scene/Emitter.h>
#include <scene/CandidateSets.h>
#include <scene/EdgeConsensus.h>
#include <scene/Footprint.h>
#include <scene/FitTypes.h>
#include <scene/LightSource.h>
#include <scene/LuxelSample.h>
#include <scene/PhotometricProfile.h>
#include <scene/SmoothEdges.h>
#include <scene/ChartFrame.h>
#include <scene/SceneFace.h>

#include <math/vec.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace hlradc::scene {

/// A triangle that blocks light. This is the BVH library's input primitive, so
/// `BakeScene::occluders` can be handed to bvh::build_bvh without conversion.
using OccluderTriangle = bvh::Triangle;

/// An invalid luxel's nearest point of its own face polygon (milestone 31.1): where ericw-tools samples a luxel whose
/// lattice point lies past its face's edge, buried in solid or cut off (it pulls the point back to its face until
/// nothing blocks it), the crease that buried it. Not for a luxel covered by a brush standing on its face (lattice
/// point inside the polygon). Only `-ao dirt` reads it.
struct DirtPoint {
    std::uint32_t luxel{0};  ///< Index into BakeScene::luxels (an invalid luxel of a lightmapped face).
    math::Vec3 position{};   ///< On the face's polygon, its boundary when the lattice point lies outside.

    [[nodiscard]] friend constexpr bool operator==(const DirtPoint&, const DirtPoint&) noexcept = default;
};

/// Everything a baker needs, independent of the source map format.
/// Plain data: BspSceneBuilder (or a test) fills it in, bakers consume it.
struct BakeScene {
    std::vector<OccluderTriangle> occluders;  ///< Triangles that cast shadows: the world and opted-in brush entities.
    /// Source face of each occluder triangle (index-aligned with `occluders`), or empty if unknown.
    /// Maps a ray hit back to a surface (material, emission, ...).
    std::vector<std::uint32_t> occluder_face;
    std::vector<LuxelSample> luxels;          ///< Samples to shade; results are index-aligned.
    std::vector<LightSource> lights;          ///< Point, spot and sun lights (direct light).
    /// The emitters: texture lights (and the EMISSIVE_* fallback), which bakers evaluate as direct light.
    std::vector<Emitter> emitters;
    /// The emitters' polygons, back to back (Emitter::first_vertex / vertex_count).
    std::vector<math::Vec3> emitter_vertices;
    /// Which emitters each sample may receive light from (LuxelSample::emitter_set; scene/CandidateSets.h).
    /// Empty: every emitter is a candidate for every sample.
    CandidateSets emitter_candidates;
    /// Which lights (indices into `lights`) each sample may receive light from (LuxelSample::light_set;
    /// the same contract as emitter_candidates: a light outside a sample's set adds exactly nothing
    /// to it, except where its ray leaks through faceless solid, M14 decision Q1). Empty: every
    /// light for every sample.
    CandidateSets light_candidates;
    /// Uniform irradiance added to every luxel without any visibility test: the baseline that
    /// even a fully shadowed surface receives (from light_environment's `_ambient`).
    math::Vec3 ambient{};
    /// Lightmap charts: connected planar regions sharing one luxel lattice (LuxelSample::chart).
    std::vector<ChartFrame> charts;
    /// One entry per source face, indexed like LuxelSample::face_index and occluder_face: the
    /// front side, reflectance and lightmap rectangle a ray hit needs. Empty if unknown.
    std::vector<SceneFace> faces;
    /// Uniform radiance of the sky dome, carried by rays that escape the scene (light_environment's
    /// `_diffuse_light`, radiance = irradiance / pi). Zero when the map authors no sky. The sun is
    /// a Directional light, never part of this term.
    math::Vec3 sky_radiance{};
    /// Lightstyle of the sky (its light_environment's). Emission and ambient are always style 0.
    std::uint8_t sky_style{0};
    /// The photometric conventions the scene was assembled with (scene/PhotometricPolicy.h). Light
    /// intensities, albedos, emission and sky radiance above already follow them; a baker applies
    /// the profile's transport rules (VkBaker: the direct kernel's distance clamp and spot term).
    PhotometricProfile profile{PhotometricProfile::VhltEmulation};
    /// Boundary luxels whose footprint is cut by geometry, and their footprint sub-samples
    /// (scene/Footprint.h): `footprint[i].first_sample` indexes `footprint_samples`, never `luxels`,
    /// and `luxels` holds no sub-sample. A baker evaluates every sub-sample like a luxel (in the form
    /// scene/SampleScene.h makes) and stores the mean in the luxel. Results stay index-aligned with
    /// `luxels`. Empty for most test scenes.
    std::vector<FootprintLuxel> footprint_luxels;
    std::vector<LuxelSample> footprint_samples;
    /// Copies of the lattice cells along edges shared by coplanar faces of a chart, which must end
    /// with one value (scene/EdgeConsensus.h). Members index `luxels`. Empty for most test scenes.
    SharedEdgeCells shared_edge_cells;
    /// Per face, the pieces of its boundary shared with a lightmapped face of the same model within
    /// the smoothing angle or coplanar, and how to unfold a point past them onto that face
    /// (scene/SmoothEdges.h; milestone 16). Empty for most test scenes.
    SmoothEdges smooth_edges;
    /// The lightmap fit's groups, ties and sub-point visibility (scene/FitTypes.h; milestone 17),
    /// built only with SceneBuildOptions::build_fit_topology; empty otherwise.
    FitTopology fit_topology;
    /// Triangles that block ONLY -ao dirt's rays, besides `occluders` (milestone 31.1, user decision): the faces of
    /// opaque brush entities that cast no shadow (builder::FaceRoles::occludes_dirt_only), wound like `occluders`. Shadows
    /// and every other ray ignore them. Empty for most test scenes.
    std::vector<OccluderTriangle> dirt_only_occluders;
    /// Every invalid luxel's dirt point (its face's nearest point), in luxel order (DirtPoint; milestone 31.1). Empty for most
    /// test scenes; a luxel without one is sampled at its own position.
    std::vector<DirtPoint> dirt_points;
    /// The BVH of `occluders`, when whoever made the scene has built it already (milestone 35 step 2.2): exactly
    /// bvh::build_bvh(occluders) with the default options, shared so that a run builds it once (the baker, the
    /// lightmap fit's plan). Null: each reader builds its own. Derived data, not part of the scene: no result may
    /// depend on whether it is set, and whoever changes `occluders` resets it (validate_scene catches a tree of
    /// another triangle count).
    std::shared_ptr<const bvh::Bvh> occluder_tree;
    /// The same for dirt_occluders(scene) (the occluders, then `dirt_only_occluders`), when it was built and `dirt_only_occluders`
    /// is not empty: what -ao dirt's rays walk. Null: its reader builds it.
    std::shared_ptr<const bvh::Bvh> dirt_occluder_tree;
};

/// What ambient occlusion's rays see (-ao dirt's and edge-AO's concave probes; milestone 31.1): `occluders` followed by
/// `dirt_only_occluders` (the opaque brush entities without the shadow opt-in), the triangle list their BVH is built from.
[[nodiscard]] inline std::vector<OccluderTriangle> dirt_occluders(const BakeScene& scene) {
    std::vector<OccluderTriangle> all;
    all.reserve(scene.occluders.size() + scene.dirt_only_occluders.size());
    all.insert(all.end(), scene.occluders.begin(), scene.occluders.end());
    all.insert(all.end(), scene.dirt_only_occluders.begin(), scene.dirt_only_occluders.end());
    return all;
}

}  // namespace hlradc::scene
