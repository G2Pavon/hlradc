#pragma once

#include <math/vec.h>

#include <optional>

namespace hlradc::math {

/// Plane in Hessian normal form, using the GoldSrc `dplane_t` convention:
///     dot(normal, p) == dist     for every point p on the plane.
/// `normal` is expected to be unit length. The positive half-space is the
/// side `normal` points toward.
struct Plane {
    Vec3 normal{0.0f, 0.0f, 1.0f};
    float dist{0.0f};

    /// Plane through `point` with unit `unit_normal`.
    [[nodiscard]] static constexpr Plane from_point_normal(const Vec3& point, const Vec3& unit_normal) noexcept {
        return {unit_normal, dot(unit_normal, point)};
    }

    /// Plane through three points; the normal follows the counter-clockwise
    /// winding (a, b, c) by the right-hand rule. Returns nullopt when the
    /// points are (nearly) collinear.
    [[nodiscard]] static inline std::optional<Plane> from_points(const Vec3& a, const Vec3& b, const Vec3& c) noexcept {
        const Vec3 n = cross(b - a, c - a);
        if (length(n) <= kEpsilon) {
            return std::nullopt;
        }
        return from_point_normal(a, normalize(n));
    }

    /// Signed distance from `p` to the plane (positive on the normal side).
    [[nodiscard]] constexpr float signed_distance(const Vec3& p) const noexcept {
        return dot(normal, p) - dist;
    }

    /// Closest point on the plane to `p`.
    [[nodiscard]] constexpr Vec3 project(const Vec3& p) const noexcept {
        return p - normal * signed_distance(p);
    }

    /// The plane with flipped orientation (same point set).
    [[nodiscard]] constexpr Plane flipped() const noexcept { return {-normal, -dist}; }
};

}  // namespace hlradc::math
