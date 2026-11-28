#pragma once

// Shared boundary of coplanar convex polygons: THE rule by which two faces "share a piece of edge".
// Lightmap charts join faces by it (bsp::build_lightmap_charts) and the scene builder finds the
// edge cells that coplanar faces of a chart share by it (scene::EdgeConsensus), so both always agree.
//
// An edge [b0, b1] shares boundary with an edge [a0, a1] when both of b's endpoints lie within
// kSharedEdgeDistance of a's supporting line and their projections onto it overlap by more than
// kSharedEdgeMinOverlap. A positive overlap is required, not a common vertex: polygons touching at a
// corner share nothing, and a T-junction (part of an edge, no common vertex) shares its overlap.
// Evaluated in double from the polygons' (float) vertices.

#include <math/dvec.h>

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace hlradc::bsp {

/// Largest distance (world units) of an endpoint from the other edge's supporting line.
inline constexpr float kSharedEdgeDistance = 0.05f;
/// The overlap of the projections must exceed this length (world units). Edges no longer than it
/// never share boundary.
inline constexpr float kSharedEdgeMinOverlap = 0.1f;

/// An edge's supporting line: its first vertex, unit direction towards the second, and length.
struct EdgeLine {
    math::DVec3 origin{};
    math::DVec3 direction{};
    double length{0.0};
};

/// The line of edge [a0, a1]; nullopt when the edge is not longer than kSharedEdgeMinOverlap.
[[nodiscard]] std::optional<EdgeLine> edge_line(const math::DVec3& a0, const math::DVec3& a1) noexcept;

/// An interval of distance along an edge, from its first vertex: [lo, hi] within [0, length].
struct EdgeInterval {
    double lo{0.0};
    double hi{0.0};

    [[nodiscard]] friend constexpr bool operator==(const EdgeInterval&, const EdgeInterval&) noexcept = default;
};

/// The piece of `line`'s edge that segment [b0, b1] shares (see the rule above), or nullopt.
[[nodiscard]] std::optional<EdgeInterval> shared_interval(const EdgeLine& line, const math::DVec3& b0,
                                                       const math::DVec3& b1) noexcept;

/// A shared piece of side `side` (vertex `side` to vertex `side + 1`, cyclically) of a polygon.
struct SharedEdgePiece {
    std::uint32_t side{0};
    EdgeInterval interval{};

    [[nodiscard]] friend constexpr bool operator==(const SharedEdgePiece&, const SharedEdgePiece&) noexcept = default;
};

/// Appends to `out` every piece of `a`'s boundary shared with `b` (both coplanar convex polygons):
/// for each edge of `a` in order, then each edge of `b` in order, one piece per sharing pair.
/// Pieces of one edge may overlap (several edges of `b` along it); they are not merged.
void shared_boundary(std::span<const math::DVec3> a, std::span<const math::DVec3> b, std::vector<SharedEdgePiece>& out);

/// Whether `a` and `b` share any piece of boundary (shared_boundary would append something).
[[nodiscard]] bool polygons_share_edge(std::span<const math::DVec3> a, std::span<const math::DVec3> b) noexcept;

}  // namespace hlradc::bsp
