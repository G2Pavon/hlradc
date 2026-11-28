#pragma once

// Scene building, stage 6 (BspSceneBuilder, milestone 10's refactor): LuxelSample::valid, the rule
// that decides whether a point of a face is a sample of it (milestone 10, phases 1 and 1b).
//
// A point of a face (a luxel, or a footprint sub-sample: FootprintBuilder applies the same rule) is
// a valid sample of it when
//  1. its trace origin is not in the SolidSpace: solid or sky contents of the world's BSP tree (a
//     lattice point inside an adjacent brush), of the tree of a brush model that occludes (a
//     func_wall standing on the floor, a door flush with its frame: the world's tree does not
//     contain brush entities), or of the tree of the face's own model (an entity made of several
//     brushes); no tree: this test passes, and
//  2. if it lies outside its face polygon (by more than kReachabilityMinDistance), the segment from
//     the closest point of the polygon to it, both lifted kNormalOffsetEpsilon along the normal,
//     crosses no occluder (an occlusion test with the front-only zone): a face's lattice is its
//     extents rounded out, and next to a diagonal edge that rectangle reaches past thin brushes into
//     open space on their far side, whose light is not this face's.
// Validity is per luxel: coplanar faces repeat lattice points, and a point can be behind a wall
// for one face and on the other.

#include <scene/BakeScene.h>
#include <scene/LuxelSample.h>
#include <scene/SceneFace.h>
#include <scene/builder/FacePolygons.h>
#include <scene/builder/FaceRoles.h>
#include <scene/builder/SolidSpace.h>

#include <bsp/BspError.h>
#include <bsp/BspFile.h>
#include <bsp/BspTree.h>
#include <bvh/BvhTypes.h>

#include <math/bbox.h>
#include <math/dvec.h>
#include <math/vec.h>

#include <array>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

namespace hlradc::scene::builder {

/// Out-of-polygon points farther than this (world units) from their face are tested for
/// reachability (rule 2).
inline constexpr double kReachabilityMinDistance = 1e-3;

/// Closest point of the convex polygon to `p`, a point of its plane, and its distance (0 when `p`
/// is inside or on the boundary, judged by the winding normal).
[[nodiscard]] std::pair<math::DVec3, double> closest_point_on_polygon(const PlanarPolygon& polygon, const math::DVec3& p);

/// Rule 2: whether `point` (on the face's plane, lit side `normal`) is inside the polygon or reached
/// from its closest point without crossing an occluder of `tree`.
[[nodiscard]] bool reachable_from_face(const bvh::Bvh& tree, const PlanarPolygon& polygon, const math::Vec3& point,
                                       const math::Vec3& normal);

/// reachable_from_face() for a point whose closest polygon point and distance
/// (closest_point_on_polygon) are already known.
[[nodiscard]] bool reachable_from_closest(const bvh::Bvh& tree, const math::DVec3& closest, double distance,
                                          const math::Vec3& point, const math::Vec3& normal);

/// The ray origin of the reachability segment of rule 2: the closest polygon point, 1 unit off the
/// plane (the segment ends at point + normal).
[[nodiscard]] math::Vec3 reachability_origin(const math::DVec3& closest, const math::Vec3& normal);

/// Rules 1 and 2 for a point of the face `polygon` belongs to (`point.face_index`). Fails if a BSP
/// tree is malformed.
[[nodiscard]] std::expected<bool, bsp::BspError> is_valid_face_point(const SolidSpace& space, const bvh::Bvh& tree,
                                                                     const PlanarPolygon& polygon, const LuxelSample& point);

/// Sets LuxelSample::valid of every luxel of every face that has a lightmap and a polygon in
/// `polygons` (lightmapped_polygons); other luxels keep their value.
[[nodiscard]] std::expected<void, bsp::BspError> classify_luxels(const SolidSpace& space, const bvh::Bvh& tree,
                                                                 std::span<const PlanarPolygon> polygons,
                                                                 std::span<const SceneFace> faces,
                                                                 std::span<LuxelSample> luxels, unsigned threads = 0);

}  // namespace hlradc::scene::builder
