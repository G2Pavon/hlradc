#pragma once

// Scene building, stage 8b (BspSceneBuilder; milestone 31.1, its own file since milestone 33 step 3.7): where -ao dirt
// samples a luxel the validity stage left invalid: its face's nearest point, just inside it (BakeScene::dirt_points).
// Geometry only, after validity and fold continuation; every full build runs it.

#include <scene/BakeScene.h>
#include <scene/LuxelSample.h>
#include <scene/SmoothEdges.h>
#include <scene/SceneFace.h>
#include <scene/builder/FacePolygons.h>

#include <span>
#include <vector>

namespace hlradc::scene::builder {

/// How far inside its face a dirt point lies past the boundary point nearest the lattice point (world units; the
/// point on the boundary itself sits in the contact, lifted onto or into the neighbour surface: milestone 31 section
/// 9 measured 1 against ericw on kz_dirtblock2: Pearson 0.915, against 0.885 on the boundary, 0.911 at 2, 0.904 at 4).
inline constexpr double kFacePointInset = 1.0;

/// Milestone 31.1: for every luxel still invalid (after continuation) of a face with a lightmap and a polygon, the
/// closest point of that polygon to its lattice point (closest_point_on_polygon), moved kFacePointInset further
/// into the face along the way back from the lattice point, in luxel order (DirtPoint). Only luxels whose lattice
/// point lies OUTSIDE the polygon past an edge where the surface ENDS (the crease case). None for a luxel inside the
/// polygon (covered by a brush standing on the face: its nearest face point would be the buried lattice point itself)
/// nor past a piece of `smooth_edges` (a coplanar or smooth-fold neighbour continues the surface: no crease; the
/// lightmap fit makes the two faces agree there).
[[nodiscard]] std::vector<DirtPoint> nearest_dirt_points(std::span<const PlanarPolygon> polygons, std::span<const SceneFace> faces,
                                                         std::span<const LuxelSample> luxels, const SmoothEdges& smooth_edges);

}  // namespace hlradc::scene::builder
