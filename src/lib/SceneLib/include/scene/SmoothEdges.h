#pragma once

// Smooth edges (milestone 16 phase 1 and its audit): the
// pieces of a lightmapped face's boundary that it shares with another lightmapped face of the same
// model whose normal is within the smoothing angle (a fold, scene/builder/ShadingNormals.h's angle)
// or that is coplanar with it. VHLT continues lightmap sample points across exactly these edges
// (lightmap.cpp, edgeshare_t::smooth): a point of a face's plane that lies past such an edge is
// UNFOLDED about the edge onto the neighbour face, at the same distance from the edge (geodesic
// continuation), instead of being lit where the face's plane continues (in the air over a convex
// fold, in solid behind a concave one). Sharp edges (beyond the angle) and edges without a
// lightmapped neighbour are not listed.
//
// Plain data: the scene builder fills it (scene/builder/SmoothEdgeBuilder.h), bakers read it.

#include <math/vec.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hlradc::scene {

/// Normals whose dot product exceeds this are coplanar neighbours (listed at any smoothing angle by
/// scene/builder/SmoothEdgeBuilder.h; a baker uses it to tell a coplanar edge from a fold).
inline constexpr double kCoplanarNormalDot = 1.0 - 1e-6;

/// One piece of a face's edge shared with a smooth neighbour.
struct SmoothEdgePiece {
    /// The shared piece, on the face's edge, in the face's winding direction (world units).
    math::Vec3 start{};
    math::Vec3 end{};
    /// The neighbour face (an index into BakeScene::faces), never the face itself.
    std::uint32_t neighbour{0};
    /// The face's polygon edge the piece lies on (vertex `edge` to vertex `edge + 1`, cyclically).
    std::uint32_t edge{0};
    /// Unit, in the face's plane, perpendicular to the edge, pointing out of the face.
    math::Vec3 outward{};
    /// Unit, in the neighbour's plane, perpendicular to the edge, pointing into the neighbour. Equal
    /// to `outward` for a coplanar neighbour; dot(outward, inward) > 0 always (the neighbour
    /// continues the surface past the edge, it does not fold back over the face).
    math::Vec3 inward{};

    [[nodiscard]] friend bool operator==(const SmoothEdgePiece&, const SmoothEdgePiece&) noexcept = default;
};

/// Per face, in CSR form: face f's pieces are edges[offsets[f] .. offsets[f + 1]), ordered by
/// polygon edge, then start along it, then neighbour. offsets has one entry per face plus one, or
/// is empty (no smooth edges: a scene without them, most test scenes).
struct SmoothEdges {
    std::vector<std::uint32_t> offsets;
    std::vector<SmoothEdgePiece> edges;

    [[nodiscard]] bool empty() const noexcept { return edges.empty(); }
    /// Face f's pieces (none when f has no entry).
    [[nodiscard]] std::span<const SmoothEdgePiece> of_face(std::size_t f) const noexcept {
        if (f + 1 >= offsets.size()) return {};
        return std::span<const SmoothEdgePiece>(edges).subspan(offsets[f], offsets[f + 1] - offsets[f]);
    }
};

/// Signed distance of p past the edge's line, measured in the face's plane along `outward`
/// (positive: outside the face across this edge).
[[nodiscard]] float distance_past(const SmoothEdgePiece& edge, const math::Vec3& p) noexcept;

/// p (a point of the face's plane) unfolded about the edge onto the neighbour's plane: its
/// component along `outward` past the edge's line becomes the same distance along `inward`. The
/// identity for a coplanar neighbour (up to rounding); exact on the edge's line. Computed in double.
[[nodiscard]] math::Vec3 unfold(const SmoothEdgePiece& edge, const math::Vec3& p) noexcept;

}  // namespace hlradc::scene
