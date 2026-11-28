#pragma once

#include <math/vec.h>

#include <cmath>
#include <cstddef>

namespace hlradc::math {

// ===========================================================================
// DVec3: double-precision 3-vector
// ===========================================================================
// For CPU geometry that must not lose precision where float would (polygon distances, edge
// intervals, lattice coordinates far from the origin). Same API and the same order of operations as
// Vec3 (dot = x*x' + y*y' + z*z', left to right; the cross product's component formulas), so code
// moved between the two computes the same values. Not uploaded to the GPU.
struct DVec3 {
    double x{0.0};
    double y{0.0};
    double z{0.0};

    /// Component access by index. Precondition: i < 3.
    [[nodiscard]] constexpr double& operator[](std::size_t i) noexcept { return i == 0 ? x : (i == 1 ? y : z); }
    [[nodiscard]] constexpr const double& operator[](std::size_t i) const noexcept { return i == 0 ? x : (i == 1 ? y : z); }

    constexpr DVec3& operator+=(const DVec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    constexpr DVec3& operator-=(const DVec3& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
    constexpr DVec3& operator*=(double s) noexcept { x *= s; y *= s; z *= s; return *this; }
    constexpr DVec3& operator/=(double s) noexcept { x /= s; y /= s; z /= s; return *this; }

    [[nodiscard]] friend constexpr bool operator==(const DVec3&, const DVec3&) noexcept = default;
};

[[nodiscard]] constexpr DVec3 operator-(const DVec3& v) noexcept { return {-v.x, -v.y, -v.z}; }
[[nodiscard]] constexpr DVec3 operator+(DVec3 a, const DVec3& b) noexcept { return a += b; }
[[nodiscard]] constexpr DVec3 operator-(DVec3 a, const DVec3& b) noexcept { return a -= b; }
[[nodiscard]] constexpr DVec3 operator*(DVec3 v, double s) noexcept { return v *= s; }
[[nodiscard]] constexpr DVec3 operator*(double s, DVec3 v) noexcept { return v *= s; }
[[nodiscard]] constexpr DVec3 operator/(DVec3 v, double s) noexcept { return v /= s; }

[[nodiscard]] constexpr double dot(const DVec3& a, const DVec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
/// Right-handed cross product.
[[nodiscard]] constexpr DVec3 cross(const DVec3& a, const DVec3& b) noexcept {
    return {a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}
[[nodiscard]] constexpr double length_squared(const DVec3& v) noexcept { return dot(v, v); }
[[nodiscard]] inline double length(const DVec3& v) noexcept { return std::sqrt(length_squared(v)); }
[[nodiscard]] inline double distance(const DVec3& a, const DVec3& b) noexcept { return length(b - a); }

/// Exact widening of a float vector.
[[nodiscard]] constexpr DVec3 to_dvec3(const Vec3& v) noexcept {
    return {static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z)};
}
/// Each component rounded to the nearest float.
[[nodiscard]] constexpr Vec3 to_vec3(const DVec3& v) noexcept {
    return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)};
}

}  // namespace hlradc::math
