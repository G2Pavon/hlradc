#pragma once

// Texture lights as direct light (next-event estimation): every Emitter is a uniform
// Lambertian polygon, and a receiver's irradiance from it is
//
//     E = L * F * V
//
//  * F, the projected solid angle of the polygon clipped to the receiver's hemisphere, is EXACT
//    (Lambert's formula, polygon_projected_solid_angle): no sampling noise, and no 1/d^2 spike where a
//    receiver touches an emitter.
//  * V, its visibility, is a ratio estimator over shadow rays to the first K visibility points of
//    the emitter: sum f_i v_i / sum f_i with f_i the unoccluded integrand at point i (receiver cosine
//    times emitter cosine over squared distance) and v_i 1 when the ray is clear. It is exact when the
//    emitter is fully visible or fully hidden; only penumbrae are estimated. Every ray is a single
//    occlusion query.
//  * The points are progressive (emitter_points: every prefix is spread over the whole polygon), so
//    a receiver uses as many as the emitter's size in its view deserves (visibility_points_for):
//    one for a small, far panel, up to kMaxEmitterPoints for a large, near one.
//
// The cascades then gather only reflected light: emission enters the bounces through E_direct.
// shaders/include/emitter_solid_angle.glsl is the GPU twin of the float functions below (same operations in
// the same order).

#include <math/vec.h>

#include <cstdint>
#include <span>
#include <vector>

namespace hlradc::scene {

/// One visibility point per this much emitter area (world units^2): a 16 x 16 cell, one luxel.
inline constexpr float kEmitterPointArea = 256.0f;
/// Points per emitter: at least this many (small panels near a wall still get a soft edge) ...
inline constexpr std::uint32_t kMinEmitterPoints = 4;
/// ... and at most this many.
inline constexpr std::uint32_t kMaxEmitterPoints = 64;
/// Visibility points a receiver uses per unit of projected solid angle the emitter subtends (pi is
/// a whole hemisphere): 64 at F = 1, a single point for a panel covering less than 1/64.
inline constexpr float kVisibilityPointsPerProjectedSolidAngle = 64.0f;

/// Area of a convex polygon (fan from its first vertex), in double, rounded once.
[[nodiscard]] float polygon_area(std::span<const math::Vec3> polygon) noexcept;

/// Visibility points stored for an emitter of `area`: ceil(area / kEmitterPointArea), clamped to
/// [kMinEmitterPoints, kMaxEmitterPoints].
[[nodiscard]] std::uint32_t emitter_point_count(float area) noexcept;

/// `count` points of the convex polygon, progressive: the 2D R2 low-discrepancy sequence (the
/// golden-ratio generalisation, offset 1/2) over the polygon's bounding rectangle in its own plane
/// (axes along its longest edge and normal x that edge), kept in sequence order when strictly inside
/// it, so every prefix is spread over the whole polygon and no point lies on its boundary. The
/// rectangles GoldSrc emitters mostly are reject nothing; a triangle about half. Computed in double.
/// Deterministic. A degenerate polygon (no area) gets its vertex mean, `count` times.
[[nodiscard]] std::vector<math::Vec3> emitter_points(std::span<const math::Vec3> polygon, std::uint32_t count);

/// Signed projected solid angle of triangle (a, b, c), clipped to the half-space
/// dot(p - x, n) >= 0, seen from x with unit normal n: (1/2) sum over the clipped polygon's edges of
/// angle(r_i, r_i+1) * dot(n, unit(r_i x r_i+1)), the angle by atan2 (accurate for small angles).
/// Its sign is the triangle's winding as seen from x.
[[nodiscard]] float triangle_projected_solid_angle(const math::Vec3& a, const math::Vec3& b, const math::Vec3& c,
                                                   const math::Vec3& x, const math::Vec3& n) noexcept;

/// The same for a receiver shaded with normal `n` (a Phong shading normal) whose surface has
/// geometric normal `geometric`: the triangle is clipped to BOTH half-spaces (light comes from above
/// the surface, and only the part above the shading plane is lit), then Lambert's sum uses n. When
/// n == geometric it is exactly triangle_projected_solid_angle(a, b, c, x, n).
[[nodiscard]] float triangle_projected_solid_angle(const math::Vec3& a, const math::Vec3& b, const math::Vec3& c,
                                                   const math::Vec3& x, const math::Vec3& n,
                                                   const math::Vec3& geometric) noexcept;

/// F: the projected solid angle (irradiance per unit radiance) of a convex polygon seen from x with
/// unit normal n, the part behind x's plane clipped away: |sum| of its fan triangles. In [0, pi].
/// It does not test which side of the emitter x is on (emitter_faces_receiver does).
[[nodiscard]] float polygon_projected_solid_angle(std::span<const math::Vec3> polygon, const math::Vec3& x,
                                                  const math::Vec3& n) noexcept;
/// The same with a shading normal `n` and the surface's geometric normal (see above).
[[nodiscard]] float polygon_projected_solid_angle(std::span<const math::Vec3> polygon, const math::Vec3& x,
                                                  const math::Vec3& n, const math::Vec3& geometric) noexcept;

/// Whether receiver point x lies strictly in front of an emitter (its first vertex `v0`, front
/// normal `emitter_normal`): only then does it receive the emitter's light.
[[nodiscard]] constexpr bool emitter_faces_receiver(const math::Vec3& v0, const math::Vec3& emitter_normal,
                                                    const math::Vec3& x) noexcept {
    return math::dot(x - v0, emitter_normal) > 0.0f;
}

/// K, the visibility points a receiver uses for an emitter subtending projected solid angle F, of
/// `available` stored: ceil(F * kVisibilityPointsPerProjectedSolidAngle) clamped to [1, available].
[[nodiscard]] std::uint32_t visibility_points_for(float projected_solid_angle, std::uint32_t available) noexcept;

}  // namespace hlradc::scene
