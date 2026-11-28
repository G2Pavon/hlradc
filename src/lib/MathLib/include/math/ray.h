#pragma once

#include <math/plane.h>
#include <math/vec.h>

#include <optional>

namespace hlradc::math {

/// Half-line `origin + t * direction`, t >= 0. `direction` need not be unit
/// length; parametric distances `t` are then measured in units of its length.
struct Ray {
    Vec3 origin{};
    Vec3 direction{0.0f, 0.0f, 1.0f};

    [[nodiscard]] constexpr Vec3 at(float t) const noexcept { return origin + direction * t; }
};

/// Parametric distance `t >= 0` at which `ray` hits `plane`, or nullopt when
/// the ray is parallel to the plane (|dot(normal, direction)| <= kEpsilon) or
/// the plane lies behind the origin. An origin lying exactly on the plane
/// yields t == 0. Both sides of the plane are hit (no back-face culling).
[[nodiscard]] constexpr std::optional<float> intersect(const Ray& ray, const Plane& plane) noexcept {
    const float denom = dot(plane.normal, ray.direction);
    if (abs(denom) <= kEpsilon) {
        return std::nullopt;
    }
    const float t = (plane.dist - dot(plane.normal, ray.origin)) / denom;
    if (t < 0.0f) {
        return std::nullopt;
    }
    return t;
}

}  // namespace hlradc::math
