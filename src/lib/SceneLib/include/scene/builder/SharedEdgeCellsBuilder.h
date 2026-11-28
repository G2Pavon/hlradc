#pragma once

// Scene building, stage 8 (BspSceneBuilder, milestone 10's refactor): BakeScene::shared_edge_cells
// (milestone 10, seams step B; the representation and its use are scene/EdgeConsensus.h's).
//
//  1. Shared boundary: per chart, per face, the pieces of its edges collinear with another face of
//     the chart (bsp/CoplanarEdges.h, the rule the charts join by), merged per edge.
//  2. Edge cells: the lattice cells in the bilinear support of that boundary (non-zero weight
//     somewhere on it: the cells the engine blends there).
//  3. Open or closed: a face's copy of an edge cell is OPEN when it is valid, or reached in the
//     plane from the closest point of a shared piece it lies along; otherwise CLOSED
//     (kEdgeCopyClosed: behind a jamb or wall from the edge).
//  4. Groups: a chart cell that is an edge cell of two or more faces is one group of their copies,
//     members ascending; groups ordered by their smallest member (CSR).

#include <scene/EdgeConsensus.h>
#include <scene/LuxelSample.h>
#include <scene/ChartFrame.h>
#include <scene/SceneFace.h>
#include <scene/builder/FacePolygons.h>

#include <bsp/CoplanarEdges.h>
#include <bvh/BvhTypes.h>

#include <math/dvec.h>

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace hlradc::scene::builder {

/// How far inside a shared piece of boundary an edge-cell reachability ray starts when the closest
/// point is the piece's end (world units): the end is a corner where the piece meets other
/// geometry, which a ray would start on.
inline constexpr double kEdgeEndPull = 0.5;

/// Fractions of a lattice coordinate within this of 0 or 1 count as on the lattice line (their
/// bilinear weight vanishes on one side).
inline constexpr double kCellWeightEpsilon = 1e-4;

/// Intervals closer than this (world units) merge.
inline constexpr double kIntervalMergeEpsilon = 1e-9;

/// Integer lattice coordinates (u, v) of a cell in its chart's numbering.
using LatticeCell = std::pair<std::int32_t, std::int32_t>;

/// Adds `piece` to `list`, a sorted list of disjoint intervals, merging every interval it overlaps
/// or touches (within kIntervalMergeEpsilon); `list` stays sorted (by lo, then hi) and disjoint.
void add_interval(std::vector<bsp::EdgeInterval>& list, bsp::EdgeInterval piece);

/// Per face of `faces` (faces of one chart, with their polygons in `polygons`), per edge: the merged
/// pieces of that edge shared with the other faces. Pairs whose bounds (widened by
/// bsp::kSharedEdgeDistance) do not touch are not compared, nor is a face whose whole boundary is
/// already shared (stacked duplicates).
[[nodiscard]] std::vector<std::vector<std::vector<bsp::EdgeInterval>>> shared_face_boundaries(
    std::span<const std::uint32_t> faces, std::span<const PlanarPolygon> polygons);

/// The cells of `chart` in the bilinear support of segment [a, b] (on the chart's plane): sampled
/// every 1/8 luxel, sorted and unique.
[[nodiscard]] std::vector<LatticeCell> support_cells(const ChartFrame& chart, const math::DVec3& a, const math::DVec3& b);

/// Whether `copy` is reached from the shared piece [a, b]: from the closest point of the piece
/// (pulled kEdgeEndPull inside it at an end), lifted kNormalOffsetEpsilon, to the copy's trace
/// origin, stopping kFrontOnlyZone short (a point on a wall's plane, at its foot, would
/// otherwise end on the wall); an occlusion test with the front-only zone.
[[nodiscard]] bool edge_copy_reachable(const bvh::Bvh& tree, const math::DVec3& a, const math::DVec3& b,
                                       const LuxelSample& copy);

/// The shared edge cells of the lightmapped faces of `polygons` (lightmapped_polygons) in
/// their charts.
[[nodiscard]] SharedEdgeCells build_shared_edge_cells(std::span<const SceneFace> faces,
                                                      std::span<const ChartFrame> charts,
                                                      std::span<const LuxelSample> luxels,
                                                      std::span<const PlanarPolygon> polygons, const bvh::Bvh& tree,
                                                      unsigned threads = 0);

}  // namespace hlradc::scene::builder
