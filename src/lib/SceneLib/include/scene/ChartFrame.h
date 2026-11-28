#pragma once

#include <math/vec.h>

#include <cstdint>

namespace hlradc::scene {

/// Marks a luxel or face that belongs to no chart.
inline constexpr std::uint32_t kNoChart = 0xFFFFFFFFu;

/// The frame of a chart (bsp::LightmapChart lists its faces): a connected planar region whose luxels all
/// lie on one regular 2D lattice, the domain of the surface radiance cascades. Lattice coordinates (u, v)
/// are integers at luxel centers.
///
/// The format-specific grouping rules live with the source format (for BSP: coplanar,
/// same texture projection, edge-connected faces); a chart only records the resulting frame.
struct ChartFrame {
    math::Vec3 normal{0.0f, 0.0f, 1.0f};  ///< Lit-side unit normal.
    math::Vec3 tangent{1.0f, 0.0f, 0.0f}; ///< Unit in-plane tangent along +u; bitangent = normal x tangent.
    math::Vec3 lattice_s{};               ///< u = dot(p, lattice_s) + lattice_s0 for p on the plane.
    float lattice_s0{0.0f};
    math::Vec3 lattice_t{};               ///< v = dot(p, lattice_t) + lattice_t0.
    float lattice_t0{0.0f};
    math::Vec3 origin{};                  ///< World point of lattice (0, 0), on the plane.
    math::Vec3 step_u{};                  ///< World displacement for u + 1.
    math::Vec3 step_v{};                  ///< World displacement for v + 1.
    float luxel_spacing{0.0f};            ///< max(|step_u|, |step_v|): the base probe spacing (world units).

    /// World point on the plane at lattice coordinates (u, v).
    [[nodiscard]] constexpr math::Vec3 to_world(float u, float v) const noexcept {
        return origin + step_u * u + step_v * v;
    }

    [[nodiscard]] friend constexpr bool operator==(const ChartFrame&, const ChartFrame&) noexcept = default;
};

}  // namespace hlradc::scene
