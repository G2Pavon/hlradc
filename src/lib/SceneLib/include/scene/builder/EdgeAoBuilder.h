#pragma once

// Scene building, stage 10b (only with -edge): edge ambient occlusion (milestone 31.2, scene/EdgeAo.h), the factor per scene luxel from its
// distance to the nearest real edge of its chart. Geometry only; empty when the setting is off.

#include <scene/EdgeAo.h>
#include <scene/LuxelSample.h>
#include <scene/SmoothEdges.h>
#include <scene/ChartFrame.h>
#include <scene/SceneFace.h>
#include <scene/builder/FacePolygons.h>

#include <bvh/BvhTypes.h>
#include <math/vec.h>

#include <span>
#include <vector>

namespace hlradc::scene::builder {

/// A piece of a face's boundary where its surface ends: on the face's plane, `outward` in that plane pointing out of
/// the face, `concave` when something stands past it just above the surface.
struct RealEdgePiece {
    math::Vec3 a{}, b{};
    math::Vec3 outward{};
    bool concave{false};
};

/// The longest piece edge_ao_real_edges classifies with one probe (world units); longer pieces are cut.
inline constexpr float kEdgeAoPieceLength = 16.0f;

/// Face f's real edges: its polygon's edges minus the pieces of `smooth_edges` on them (a coplanar face or a smooth
/// fold continues the surface there), cut into pieces of at most kEdgeAoPieceLength, each classified by a probe from
/// 1 unit inside the face and 1 unit above it, along `outward` for 3 units, against `occluder_tree` (concave on a hit).
[[nodiscard]] std::vector<RealEdgePiece> edge_ao_real_edges(const PlanarPolygon& polygon, const math::Vec3& normal,
                                                       std::span<const SmoothEdgePiece> pieces, const bvh::Bvh& occluder_tree);

/// The linear factor per scene luxel (EdgeAoSettings, edge_ao_linear_factor): each lightmapped luxel's lattice point
/// (its chart's) against the real edges of every face of its chart that `settings` selects; empty when off. Charts
/// in parallel, each writing only its own luxels: the same for every thread count.
[[nodiscard]] std::vector<float> edge_ao_factors(std::span<const PlanarPolygon> polygons, std::span<const SceneFace> faces,
                                                 std::span<const ChartFrame> charts, std::span<const LuxelSample> luxels,
                                                 const SmoothEdges& smooth_edges, const bvh::Bvh& occluder_tree,
                                                 const EdgeAoSettings& settings, float encoding_exponent, unsigned threads = 0);

}  // namespace hlradc::scene::builder
