#pragma once

#include <math/vec.h>

namespace hlradc::bsp {

/// The luxel lattice of a face: affine maps between world space and lattice coordinates.
///
/// Lattice coordinates are texture coordinates divided by the 16-texel luxel size:
///     u = (S.p + S0) / 16,   v = (T.p + T0) / 16
/// so luxel (i, j) of a face sits exactly at the integer lattice point
/// (rect.min_s + i, rect.min_t + j). Every face on the same plane with the same texture
/// projection (S, S0, T, T0) shares one lattice; that is what makes lightmap charts possible.
///
/// `to_world` maps a lattice point back onto the face plane. The coefficients are solved in
/// double and rounded once to float, so `to_world` agrees with FaceLuxelGeometry::positions
/// to float precision (positions() keeps its own double evaluation).
struct LightmapLattice {
    math::Vec3 u_axis{};      ///< S / 16 (world -> u).
    float u_offset{0.0f};     ///< S0 / 16.
    math::Vec3 v_axis{};      ///< T / 16 (world -> v).
    float v_offset{0.0f};     ///< T0 / 16.
    math::Vec3 origin{};      ///< World point of lattice (0, 0) on the face plane.
    math::Vec3 step_u{};      ///< World displacement for u + 1 (v fixed), within the plane.
    math::Vec3 step_v{};      ///< World displacement for v + 1 (u fixed), within the plane.
    math::Vec3 normal{0.0f, 0.0f, 1.0f};  ///< Unit normal facing the lit side.

    /// Lattice coordinates (u, v) of a point on the face plane. (For a point off the plane this
    /// is its texture projection, which is generally not the lattice point of its orthogonal
    /// projection onto the plane, since S and T need not lie in the plane.)
    [[nodiscard]] constexpr math::Vec2 to_lattice(const math::Vec3& p) const noexcept {
        return {math::dot(p, u_axis) + u_offset, math::dot(p, v_axis) + v_offset};
    }

    /// World point on the face plane at lattice coordinates (u, v).
    [[nodiscard]] constexpr math::Vec3 to_world(float u, float v) const noexcept {
        return origin + step_u * u + step_v * v;
    }

    [[nodiscard]] friend constexpr bool operator==(const LightmapLattice&, const LightmapLattice&) noexcept = default;
};

/// The lattice of the same face moved by `offset` (a brush model stored around its entity's origin
/// and drawn at it): a point p of the moved face is its stored point + offset, so the lattice
/// coordinates of p are those of p - offset, u = dot(p, S / 16) + S0 / 16 - dot(offset, S / 16).
/// Axes and steps are unchanged; the offsets are computed in double and rounded once.
[[nodiscard]] constexpr LightmapLattice translated(const LightmapLattice& lattice, const math::Vec3& offset) noexcept {
    const auto dot_d = [](const math::Vec3& a, const math::Vec3& b) {
        return static_cast<double>(a.x) * b.x + static_cast<double>(a.y) * b.y + static_cast<double>(a.z) * b.z;
    };
    LightmapLattice out = lattice;
    out.u_offset = static_cast<float>(static_cast<double>(lattice.u_offset) - dot_d(lattice.u_axis, offset));
    out.v_offset = static_cast<float>(static_cast<double>(lattice.v_offset) - dot_d(lattice.v_axis, offset));
    out.origin = lattice.origin + offset;
    return out;
}

}  // namespace hlradc::bsp
