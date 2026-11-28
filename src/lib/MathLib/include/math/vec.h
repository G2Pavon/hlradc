#pragma once

#include <cmath>
#include <cstddef>

namespace hlradc::math {

/// Default tolerance for geometric degeneracy checks (zero-length vectors,
/// parallel rays, ...). Not a substitute for scale-aware comparisons.
inline constexpr float kEpsilon = 1e-6f;

/// constexpr absolute value (std::abs is not constexpr for floats in C++23).
[[nodiscard]] constexpr float abs(float v) noexcept { return v < 0.0f ? -v : v; }

// ===========================================================================
// Vec2
// ===========================================================================
struct Vec2 {
    float x{0.0f};
    float y{0.0f};

    /// Component access by index. Precondition: i < 2.
    [[nodiscard]] constexpr float& operator[](std::size_t i) noexcept { return i == 0 ? x : y; }
    [[nodiscard]] constexpr const float& operator[](std::size_t i) const noexcept { return i == 0 ? x : y; }

    constexpr Vec2& operator+=(const Vec2& o) noexcept { x += o.x; y += o.y; return *this; }
    constexpr Vec2& operator-=(const Vec2& o) noexcept { x -= o.x; y -= o.y; return *this; }
    constexpr Vec2& operator*=(float s) noexcept { x *= s; y *= s; return *this; }
    constexpr Vec2& operator/=(float s) noexcept { x /= s; y /= s; return *this; }

    [[nodiscard]] friend constexpr bool operator==(const Vec2&, const Vec2&) noexcept = default;
};

[[nodiscard]] constexpr Vec2 operator-(const Vec2& v) noexcept { return {-v.x, -v.y}; }
[[nodiscard]] constexpr Vec2 operator+(Vec2 a, const Vec2& b) noexcept { return a += b; }
[[nodiscard]] constexpr Vec2 operator-(Vec2 a, const Vec2& b) noexcept { return a -= b; }
[[nodiscard]] constexpr Vec2 operator*(Vec2 v, float s) noexcept { return v *= s; }
[[nodiscard]] constexpr Vec2 operator*(float s, Vec2 v) noexcept { return v *= s; }
[[nodiscard]] constexpr Vec2 operator/(Vec2 v, float s) noexcept { return v /= s; }
/// Component-wise (Hadamard) product.
[[nodiscard]] constexpr Vec2 operator*(const Vec2& a, const Vec2& b) noexcept { return {a.x * b.x, a.y * b.y}; }

[[nodiscard]] constexpr float dot(const Vec2& a, const Vec2& b) noexcept { return a.x * b.x + a.y * b.y; }
/// 2D cross product (z component of the 3D cross product).
[[nodiscard]] constexpr float cross(const Vec2& a, const Vec2& b) noexcept { return a.x * b.y - a.y * b.x; }
[[nodiscard]] constexpr float length_squared(const Vec2& v) noexcept { return dot(v, v); }
[[nodiscard]] inline float length(const Vec2& v) noexcept { return std::sqrt(length_squared(v)); }
[[nodiscard]] inline float distance(const Vec2& a, const Vec2& b) noexcept { return length(b - a); }

/// Unit-length copy of `v`; the zero vector if |v| <= kEpsilon.
[[nodiscard]] inline Vec2 normalize(const Vec2& v) noexcept {
    const float len = length(v);
    return len > kEpsilon ? v / len : Vec2{};
}

[[nodiscard]] constexpr Vec2 lerp(const Vec2& a, const Vec2& b, float t) noexcept { return a + (b - a) * t; }
[[nodiscard]] constexpr Vec2 component_min(const Vec2& a, const Vec2& b) noexcept {
    return {b.x < a.x ? b.x : a.x, b.y < a.y ? b.y : a.y};
}
[[nodiscard]] constexpr Vec2 component_max(const Vec2& a, const Vec2& b) noexcept {
    return {b.x > a.x ? b.x : a.x, b.y > a.y ? b.y : a.y};
}
[[nodiscard]] constexpr bool nearly_equal(const Vec2& a, const Vec2& b, float eps = kEpsilon) noexcept {
    return abs(a.x - b.x) <= eps && abs(a.y - b.y) <= eps;
}

// ===========================================================================
// Vec3
// ===========================================================================
struct Vec3 {
    float x{0.0f};
    float y{0.0f};
    float z{0.0f};

    /// Component access by index. Precondition: i < 3.
    [[nodiscard]] constexpr float& operator[](std::size_t i) noexcept { return i == 0 ? x : (i == 1 ? y : z); }
    [[nodiscard]] constexpr const float& operator[](std::size_t i) const noexcept { return i == 0 ? x : (i == 1 ? y : z); }

    constexpr Vec3& operator+=(const Vec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    constexpr Vec3& operator-=(const Vec3& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
    constexpr Vec3& operator*=(float s) noexcept { x *= s; y *= s; z *= s; return *this; }
    constexpr Vec3& operator/=(float s) noexcept { x /= s; y /= s; z /= s; return *this; }

    [[nodiscard]] friend constexpr bool operator==(const Vec3&, const Vec3&) noexcept = default;
};

[[nodiscard]] constexpr Vec3 operator-(const Vec3& v) noexcept { return {-v.x, -v.y, -v.z}; }
[[nodiscard]] constexpr Vec3 operator+(Vec3 a, const Vec3& b) noexcept { return a += b; }
[[nodiscard]] constexpr Vec3 operator-(Vec3 a, const Vec3& b) noexcept { return a -= b; }
[[nodiscard]] constexpr Vec3 operator*(Vec3 v, float s) noexcept { return v *= s; }
[[nodiscard]] constexpr Vec3 operator*(float s, Vec3 v) noexcept { return v *= s; }
[[nodiscard]] constexpr Vec3 operator/(Vec3 v, float s) noexcept { return v /= s; }
/// Component-wise (Hadamard) product, e.g. light color * surface albedo.
[[nodiscard]] constexpr Vec3 operator*(const Vec3& a, const Vec3& b) noexcept {
    return {a.x * b.x, a.y * b.y, a.z * b.z};
}

[[nodiscard]] constexpr float dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
/// Right-handed cross product.
[[nodiscard]] constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}
[[nodiscard]] constexpr float length_squared(const Vec3& v) noexcept { return dot(v, v); }
[[nodiscard]] inline float length(const Vec3& v) noexcept { return std::sqrt(length_squared(v)); }
[[nodiscard]] inline float distance(const Vec3& a, const Vec3& b) noexcept { return length(b - a); }

/// Unit-length copy of `v`; the zero vector if |v| <= kEpsilon.
[[nodiscard]] inline Vec3 normalize(const Vec3& v) noexcept {
    const float len = length(v);
    return len > kEpsilon ? v / len : Vec3{};
}

[[nodiscard]] constexpr Vec3 lerp(const Vec3& a, const Vec3& b, float t) noexcept { return a + (b - a) * t; }
[[nodiscard]] constexpr Vec3 component_min(const Vec3& a, const Vec3& b) noexcept {
    return {b.x < a.x ? b.x : a.x, b.y < a.y ? b.y : a.y, b.z < a.z ? b.z : a.z};
}
[[nodiscard]] constexpr Vec3 component_max(const Vec3& a, const Vec3& b) noexcept {
    return {b.x > a.x ? b.x : a.x, b.y > a.y ? b.y : a.y, b.z > a.z ? b.z : a.z};
}
/// Mirror `incident` about the unit `normal`.
[[nodiscard]] constexpr Vec3 reflect(const Vec3& incident, const Vec3& normal) noexcept {
    return incident - normal * (2.0f * dot(incident, normal));
}
[[nodiscard]] constexpr bool nearly_equal(const Vec3& a, const Vec3& b, float eps = kEpsilon) noexcept {
    return abs(a.x - b.x) <= eps && abs(a.y - b.y) <= eps && abs(a.z - b.z) <= eps;
}

}  // namespace hlradc::math
