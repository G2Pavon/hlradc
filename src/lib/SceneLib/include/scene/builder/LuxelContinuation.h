#pragma once

// Scene building, stage 6b (BspSceneBuilder; milestone 16 phase 2, decision Q1'): luxel continuation
// across folds, as VHLT's sample growth does (VHLT's lightmap.cpp; milestone 16, section 2).
//
// A face's lattice is its extents rounded out, so its boundary luxels lie past its edges. Past a FOLD
// (a smooth edge whose neighbour is not coplanar, scene/SmoothEdges.h) such a point is on the face's
// plane continued, in the air over a convex fold or in solid behind a concave one, not on the surface
// that continues: lit there, the engine's bilinear filter blends that value into the edge, and the
// two faces step across the fold (milestone 16's audit).
//
// A luxel (valid or not) whose closest point of its polygon lies on a fold piece is instead sampled
// at its point UNFOLDED about that piece onto the neighbour face (scene::unfold: the same distance
// from the edge, along the neighbour), with the neighbour's normal; while the unfolded point still
// lies past a smooth piece of the face it reached (a narrow facet of a curved surface: a luxel can
// span several), it is unfolded again, up to kMaxContinuationSteps faces (VHLT grows its sample
// fragments the same way, across up to 100 faces), never straight back, and never onto a face whose
// normal is farther than the smoothing angle from the luxel's own (`min_normal_cosine`; VHLT bounds
// the accumulated fold angle too). Where the closest point is
// a corner shared by two pieces, the unfolding whose point lies nearest the neighbour's polygon wins
// (then the piece order). The point is kept when
//  1. it is not in the SolidSpace (its trace origin, for the face reached: LuxelValidity rule 1),
//  2. it is inside that face's polygon or reached from its closest point (rule 2, that face's),
//  3. it is reached around the edges: the path from the first edge point lifted off the luxel's
//     face, via the point 1 unit off both planes above each edge crossed, to its trace origin
//     crosses no occluder (an occlusion test with the front-only zone).
// A continued luxel is valid, keeps its face, chart and lattice coordinates, and records the face
// reached in LuxelSample::continued_face. Luxels inside their face, past their own coplanar edges
// (the charts and edge consensus already join those) or other edges, and luxels whose continuation
// fails a rule, keep their classification.

#include <scene/LuxelSample.h>
#include <scene/SmoothEdges.h>
#include <scene/SceneFace.h>
#include <scene/builder/FacePolygons.h>
#include <scene/builder/LuxelValidity.h>

#include <bsp/BspError.h>
#include <bvh/BvhTypes.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>

namespace hlradc::scene::builder {

/// The most faces a continuation unfolds across.
inline constexpr std::uint32_t kMaxContinuationSteps = 8;

/// The continued point of `luxel` (a luxel of face `luxel.face_index`) across the smooth edges of
/// `edges`, or nullopt when it does not lie past a fold or its continuation fails a rule. The result
/// is the luxel with position, normal, valid, valued_by_footprint and continued_face replaced. Fails if
/// a BSP tree is malformed.
[[nodiscard]] std::expected<std::optional<LuxelSample>, bsp::BspError> continued_luxel(
    const SolidSpace& space, const bvh::Bvh& tree, std::span<const PlanarPolygon> polygons,
    std::span<const SceneFace> faces, const SmoothEdges& edges, const LuxelSample& luxel, double min_normal_cosine);

/// Continues every luxel of every lightmapped face that has smooth pieces (continued_luxel); returns
/// how many were continued. Per face in parallel; errors as classify_luxels (the lowest face's).
[[nodiscard]] std::expected<std::size_t, bsp::BspError> continue_luxels(const SolidSpace& space, const bvh::Bvh& tree,
                                                                       std::span<const PlanarPolygon> polygons,
                                                                       std::span<const SceneFace> faces,
                                                                       const SmoothEdges& edges,
                                                                       std::span<LuxelSample> luxels, double min_normal_cosine,
                                                                       unsigned threads = 0);

}  // namespace hlradc::scene::builder
