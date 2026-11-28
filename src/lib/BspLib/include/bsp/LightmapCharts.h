#pragma once

#include <bsp/BspError.h>
#include <bsp/BspFile.h>
#include <bsp/CoplanarEdges.h>
#include <bsp/LightmapLattice.h>
#include <bsp/FaceLuxelGeometry.h>

#include <array>
#include <cstdint>
#include <expected>
#include <vector>

namespace hlradc::bsp {

/// Marks a face that belongs to no chart (it has no lightmap).
inline constexpr std::uint32_t kNoLightmapChart = 0xFFFFFFFFu;

/// A connected region of lightmapped faces that share one luxel lattice.
struct LightmapChart {
    LightmapLattice lattice;           ///< Lattice of its first face; the chart's lattice frame.
    std::vector<std::uint32_t> faces;  ///< Member faces, ascending.
};

/// Integer map from a face's own lattice coordinates to its chart's:
///     chart (u, v) = M (u_face, v_face) + (du, dv),   M = [[m00, m01], [m10, m11]],
/// M a signed permutation (one of the 8 rotations / reflections of the square grid). The identity
/// with a zero shift for the chart's first face; a non-zero shift when a face's texture offsets
/// differ from it by whole luxels (multiples of 16 texels), a non-identity M when its texture is
/// rotated by a multiple of 90 degrees or mirrored: the same lattice points, numbered differently.
struct LatticeTransform {
    std::int32_t m00{1};
    std::int32_t m01{0};
    std::int32_t m10{0};
    std::int32_t m11{1};
    std::int32_t du{0};
    std::int32_t dv{0};

    /// Chart coordinates of face lattice point (u, v).
    [[nodiscard]] constexpr std::array<std::int32_t, 2> apply(std::int32_t u, std::int32_t v) const noexcept {
        return {m00 * u + m01 * v + du, m10 * u + m11 * v + dv};
    }
    [[nodiscard]] constexpr bool is_identity() const noexcept {
        return m00 == 1 && m01 == 0 && m10 == 0 && m11 == 1 && du == 0 && dv == 0;
    }
    [[nodiscard]] friend constexpr bool operator==(const LatticeTransform&, const LatticeTransform&) noexcept = default;
};

/// outer o inner: the map through `inner` then `outer`, so that
/// compose(outer, inner).apply(u, v) == outer.apply(inner.apply(u, v)) (integer maps: exact).
[[nodiscard]] constexpr LatticeTransform compose(const LatticeTransform& outer, const LatticeTransform& inner) noexcept {
    LatticeTransform t;
    t.m00 = outer.m00 * inner.m00 + outer.m01 * inner.m10;
    t.m01 = outer.m00 * inner.m01 + outer.m01 * inner.m11;
    t.m10 = outer.m10 * inner.m00 + outer.m11 * inner.m10;
    t.m11 = outer.m10 * inner.m01 + outer.m11 * inner.m11;
    t.du = outer.m00 * inner.du + outer.m01 * inner.dv + outer.du;
    t.dv = outer.m10 * inner.du + outer.m11 * inner.dv + outer.dv;
    return t;
}

/// The inverse of a signed-permutation transform: M^-1 = M^T, shift -M^T d. Precondition: M is a
/// signed permutation (every LatticeTransform build_lightmap_charts makes).
[[nodiscard]] constexpr LatticeTransform inverse(const LatticeTransform& t) noexcept {
    LatticeTransform r;
    r.m00 = t.m00;
    r.m01 = t.m10;
    r.m10 = t.m01;
    r.m11 = t.m11;
    r.du = -(r.m00 * t.du + r.m01 * t.dv);
    r.dv = -(r.m10 * t.du + r.m11 * t.dv);
    return r;
}

/// The map's lightmapped faces partitioned into charts: the charts, and per face its chart and transform.
struct ChartPartition {
    std::vector<LightmapChart> charts;     ///< Ordered by their first (smallest) face index.
    std::vector<std::uint32_t> face_chart; ///< Per BSP face: its chart, or kNoLightmapChart.
    std::vector<LatticeTransform> face_transform;  ///< Per BSP face: map into its chart's lattice (identity if none).
};

/// Groups the lightmapped faces of a map into lightmap charts.
///
/// Two lightmapped faces are in the same chart iff they are linked by a chain of faces in which
/// each consecutive pair
///   * belongs to the same model (bsp/BrushModels.h: the world, or one brush entity's geometry,
///     which may move or be drawn elsewhere: a chart never spans two models; a face in no model's
///     range counts as the world's, so a map without LUMP_MODELS is all world),
///   * lies on the same plane (`planenum`) and the same side of it,
///   * has the same luxel lattice, as a set of world points: S and T vectors equal up to a signed
///     permutation (the texture rotated by a multiple of 90 degrees or mirrored: (S, T), (T, -S),
///     (-S, -T), (-T, S) and their mirror images), to a relative 1e-6 (editors leave rotation
///     noise such as 1e-16 where a rotated axis is 0), and texture offsets, permuted alike, equal
///     modulo 16 texels (one luxel) to 1e-3 luxel. Offsets that differ by whole luxels or a rotated
///     texture only renumber the lattice (see LatticeTransform). The texture itself may differ.
///     (Offsets beyond 2^20 texels, never authored in practice, must match exactly; that bounds
///     the shift, and separate charts are always safe), and
///   * shares a piece of boundary: a pair of collinear edges overlapping by a positive length
///     (bsp/CoplanarEdges.h: kSharedEdgeDistance / kSharedEdgeMinOverlap). This handles T-junctions, where faces
///     share part of an edge but no vertex.
/// The connectivity requirement keeps a floor that continues under a thin wall as two charts,
/// one per room, although both halves share plane and lattice: a radiance baker interpolating
/// within a chart can therefore never mix light from both sides of the wall.
///
/// Faces without a lightmap (TEX_SPECIAL: sky, liquids; faces `mask` excludes, see
/// LightmapFaceMask) belong to no chart. Fails on the same malformed geometry as
/// FaceLuxelGeometry, and on a mask of the wrong size.
[[nodiscard]] std::expected<ChartPartition, BspError> build_lightmap_charts(const BspFile& bsp,
                                                                          LightmapFaceMask mask = {},
                                                                          std::int32_t max_rect_steps = kMaxLuxelRectSteps);

}  // namespace hlradc::bsp
