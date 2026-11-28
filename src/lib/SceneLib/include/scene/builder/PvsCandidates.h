#pragma once

// Scene building, stage 10 (BspSceneBuilder; milestone 12, section 4.2): the map's PVS
// as a provider of BakeScene::emitter_candidates (scene/CandidateSets.h). The only code that
// knows the candidate sets come from a PVS.
//
// Every sample (luxel and footprint sub-sample: each has its own trace origin, possibly in another
// leaf) reads the union of the sets of the world leaves that contain its trace origin and the points
// kLeafProbeDistance from it along each world axis. Luxel lattices and brush planes share GoldSrc's
// 16-unit grid, so many trace origins lie exactly on node planes: the walk puts such a point in the
// front leaf, but its rays may start into the leaf on the other side, whose PVS can differ (milestone
// 12, phase 2.4: 23 such pairs on dm_stalkfire_f1 lost real light with the origin's leaf alone). A leaf's set holds, in
// ascending order, every emitter whose face borders a leaf in that leaf's PVS (bsp/Pvs.h),
// and every emitter when the leaf has no PVS row (leaf 0, visofs < 0). An emitter whose face borders
// no world leaf (a brush entity's: mark surfaces list world faces only) takes the world leaves its
// polygon lies in instead (bsp::polygon_leaves on BakeScene::emitter_vertices, which are where the
// entity is drawn; both sides of a node plane within kLeafProbeDistance; milestone 29): it is a
// candidate of a leaf that is one of those or sees one, and of every leaf when its polygon touches
// no open leaf (wholly in solid) or it has none. Before milestone 29 such emitters were candidates
// everywhere: 1,058 of kz_hb_Hopez's 1,353, 1,062 candidates per luxel. Vis is conservative for lines
// through empty space, so an emitter left out is one that world geometry hides from the sample:
// its rays would find it hidden, and it adds exactly nothing. (Where the occluder BVH lets such a
// ray through faceless world solid, the cull removes a leak, as VHLT's PVS test does; user decision
// Q1 of milestone 12.) Identical sets are stored once, numbered in order of first appearance over
// the samples (luxels, then footprint sub-samples), so the result is independent of the thread count.
//
// No sets at all (every emitter a candidate everywhere) when the scene has no emitters, the map no
// BSP tree or no visibility, or its mark surfaces / PVS rows are malformed (with a warning).

#include <scene/BakeScene.h>
#include <scene/Emitter.h>
#include <scene/LightSource.h>
#include <scene/CandidateSets.h>
#include <scene/LuxelSample.h>

#include <bsp/BspError.h>
#include <bsp/BspFile.h>

#include <math/vec.h>

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace hlradc::scene::builder {

/// How far (world units) from a trace origin, along each world axis, the leaves whose candidate sets
/// a sample unites are probed: well above the float error of points on the 16-unit grid, well below
/// the 1-unit trace offset.
inline constexpr float kLeafProbeDistance = 0.125f;

/// The leaves of every sample's probe points, as their distinct combinations: what the candidate
/// passes below start from. They compute it when they need it; given a cache, the first that does
/// leaves it there for the next (milestone 20 step 1.4: the texture lights' and the lights' passes
/// probed every sample twice). A cache is for one map and one set of samples.
struct SampleLeaves {
    std::vector<std::vector<std::uint32_t>> combinations;  ///< Distinct ascending leaf sets, by first appearance (luxels, then sub-samples).
    std::vector<std::uint32_t> luxel_combination;          ///< Per luxel, its combination.
    std::vector<std::uint32_t> sample_combination;         ///< Per footprint sub-sample.
};
struct SampleLeavesCache {
    std::optional<SampleLeaves> leaves;
};

struct SampleCandidateSets {
    CandidateSets candidates;
    std::vector<std::uint32_t> luxel_sets;             ///< Per luxel (empty when there are no sets).
    std::vector<std::uint32_t> footprint_sample_sets;  ///< Per footprint sub-sample (likewise).
    std::vector<std::string> warnings;
};

/// The PVS candidate sets of `emitters` (their polygons in `emitter_vertices`, BakeScene's) for `luxels`
/// and `footprint_samples`. A trace origin the world's tree cannot place (a broken tree) is an error, the
/// lowest sample's (luxels first).
[[nodiscard]] std::expected<SampleCandidateSets, bsp::BspError> pvs_emitter_candidates(const bsp::BspFile& bsp,
                                                                               std::span<const Emitter> emitters,
                                                                               std::span<const math::Vec3> emitter_vertices,
                                                                               std::span<const LuxelSample> luxels,
                                                                               std::span<const LuxelSample> footprint_samples,
                                                                               unsigned threads, SampleLeavesCache* cache = nullptr);

/// The same for point and spot lights (BakeScene::light_candidates, M14 phase 3, decision Q1): a
/// light is a candidate of a sample leaf that is the light's own leaf or has it in its PVS. The sun
/// (directional), lights the tree cannot place or that sit in solid, and every light for a leaf
/// without a PVS row are candidates everywhere. No sets without a point or spot light, a tree or
/// visibility. A light left out is hidden from the sample by world geometry; where the occluder BVH
/// lets its ray through faceless world solid, the cull removes that leak (as VHLT's PVS test does):
/// on the 27 baseline maps, 50 rays of dm_stalkfire_f1, 6 of kz_dirtblock2, 3 of risk_snowcastle.
[[nodiscard]] std::expected<SampleCandidateSets, bsp::BspError> pvs_light_candidates(const bsp::BspFile& bsp,
                                                                             std::span<const LightSource> lights,
                                                                             std::span<const LuxelSample> luxels,
                                                                             std::span<const LuxelSample> footprint_samples,
                                                                             unsigned threads, SampleLeavesCache* cache = nullptr);

/// `scene`'s texture-light candidate sets (pvs_emitter_candidates of its emitters and samples) into
/// BakeScene::emitter_candidates and every sample's emitter_set (milestone 33 step 3.7: the builder's loop, in its
/// stage). A sample without a set names set 0. Returns the pass's warnings.
[[nodiscard]] std::expected<std::vector<std::string>, bsp::BspError> assign_emitter_sets(const bsp::BspFile& bsp, BakeScene& scene,
                                                                                       unsigned threads,
                                                                                       SampleLeavesCache* cache = nullptr);

/// The same for the point and spot lights (pvs_light_candidates of scene.lights): BakeScene::light_candidates and
/// every sample's light_set, set 0 for a sample without a set (milestone 33 step 3.7). The fit cells' sets follow from
/// the samples' (build_fit_topology).
[[nodiscard]] std::expected<std::vector<std::string>, bsp::BspError> assign_light_sets(const bsp::BspFile& bsp, BakeScene& scene,
                                                                                     unsigned threads,
                                                                                     SampleLeavesCache* cache = nullptr);

}  // namespace hlradc::scene::builder
