#include <scene/EmitterSampling.h>

#include <math/dvec.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace hlradc::scene {

using math::Vec3;
namespace {

/// Clips the convex polygon v[0, count) to dot(p - x, n) >= 0 into out (order preserved; at most
/// count + 1 vertices); returns the new count.
template <std::size_t N, std::size_t M>
int clip_to_half_space(const std::array<Vec3, N>& v, int count, const Vec3& x, const Vec3& n, std::array<Vec3, M>& out) noexcept {
    int kept = 0;
    for (int k = 0; k < count; ++k) {
        const Vec3& p = v[static_cast<std::size_t>(k)];
        const Vec3& q = v[static_cast<std::size_t>((k + 1) % count)];
        const float dp = math::dot(p - x, n);
        const float dq = math::dot(q - x, n);
        if (dp >= 0.0f) out[static_cast<std::size_t>(kept++)] = p;
        if ((dp >= 0.0f) != (dq >= 0.0f)) {
            const float t = dp / (dp - dq);
            out[static_cast<std::size_t>(kept++)] = p + (q - p) * t;
        }
    }
    return kept;
}

/// Lambert's sum over the polygon v[0, count) seen from x with normal n (signed by its winding).
template <std::size_t N>
float lambert_sum(const std::array<Vec3, N>& v, int count, const Vec3& x, const Vec3& n) noexcept {
    if (count < 3) return 0.0f;
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        const Vec3 r0 = math::normalize(v[static_cast<std::size_t>(i)] - x);
        const Vec3 r1 = math::normalize(v[static_cast<std::size_t>((i + 1) % count)] - x);
        const Vec3 g = math::cross(r0, r1);
        const float gl = math::length(g);
        if (!(gl > 0.0f)) continue;
        sum += std::atan2(gl, math::dot(r0, r1)) * (math::dot(g, n) / gl);
    }
    return 0.5f * sum;
}

}  // namespace

float polygon_area(std::span<const Vec3> polygon) noexcept {
    double area = 0.0;
    for (std::size_t i = 1; i + 1 < polygon.size(); ++i) {
        const math::DVec3 a = math::to_dvec3(polygon[0]);
        area += 0.5 * math::length(math::cross(math::to_dvec3(polygon[i]) - a, math::to_dvec3(polygon[i + 1]) - a));
    }
    return static_cast<float>(area);
}

std::uint32_t emitter_point_count(float area) noexcept {
    if (!(area > 0.0f)) return kMinEmitterPoints;
    const double cells = std::ceil(static_cast<double>(area) / static_cast<double>(kEmitterPointArea));
    return static_cast<std::uint32_t>(
        std::clamp(cells, static_cast<double>(kMinEmitterPoints), static_cast<double>(kMaxEmitterPoints)));
}

std::vector<Vec3> emitter_points(std::span<const Vec3> polygon, std::uint32_t count) {
    std::vector<Vec3> out;
    if (polygon.size() < 3 || count == 0) return out;
    out.reserve(count);
    std::vector<math::DVec3> p;
    for (const Vec3& v : polygon) p.push_back(math::to_dvec3(v));
    // The polygon's plane frame: u along its longest edge, v = normal x u (normal = winding).
    math::DVec3 winding{};
    for (std::size_t i = 1; i + 1 < p.size(); ++i) winding = winding + math::cross(p[i] - p[0], p[i + 1] - p[0]);
    std::size_t longest = 0;
    double longest_length = 0.0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const double l = math::length(p[(i + 1) % p.size()] - p[i]);
        if (l > longest_length) longest_length = l, longest = i;
    }
    const double winding_length = math::length(winding);
    if (!(winding_length > 0.0) || !(longest_length > 0.0)) {
        math::DVec3 mean{};
        for (const math::DVec3& v : p) mean = mean + v;
        out.assign(count, math::to_vec3(mean * (1.0 / static_cast<double>(p.size()))));
        return out;
    }
    const math::DVec3 n = winding * (1.0 / winding_length);
    const math::DVec3 u = (p[(longest + 1) % p.size()] - p[longest]) * (1.0 / longest_length);
    const math::DVec3 v = math::cross(n, u);
    // 2D vertices and their bounding rectangle.
    std::vector<std::array<double, 2>> q;
    double u0 = 1e300, u1 = -1e300, v0 = 1e300, v1 = -1e300;
    for (const math::DVec3& w : p) {
        const double a = math::dot(w - p[0], u), b = math::dot(w - p[0], v);
        q.push_back({a, b});
        u0 = std::min(u0, a), u1 = std::max(u1, a), v0 = std::min(v0, b), v1 = std::max(v1, b);
    }
    // Strictly inside: on the left of every edge (counter-clockwise about n by construction).
    const auto inside = [&](double a, double b) {
        for (std::size_t i = 0; i < q.size(); ++i) {
            const auto& e0 = q[i];
            const auto& e1 = q[(i + 1) % q.size()];
            if ((e1[0] - e0[0]) * (b - e0[1]) - (e1[1] - e0[1]) * (a - e0[0]) <= 0.0) return false;
        }
        return true;
    };
    // R2 sequence: the 2D generalisation of the golden ratio (plastic number g), offset 1/2.
    constexpr double g = 1.32471795724474602596;
    constexpr double a1 = 1.0 / g;
    constexpr double a2 = 1.0 / (g * g);
    const std::uint64_t limit = static_cast<std::uint64_t>(count) * 1024u;  // even a sliver fills up
    for (std::uint64_t k = 0; k < limit && out.size() < count; ++k) {
        const double a = u0 + (u1 - u0) * std::fmod(0.5 + a1 * static_cast<double>(k), 1.0);
        const double b = v0 + (v1 - v0) * std::fmod(0.5 + a2 * static_cast<double>(k), 1.0);
        if (inside(a, b)) out.push_back(math::to_vec3(p[0] + u * a + v * b));
    }
    while (out.size() < count) out.push_back(out.empty() ? polygon[0] : out.back());  // never in practice
    return out;
}

float triangle_projected_solid_angle(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& x, const Vec3& n) noexcept {
    // Clip to dot(p - x, n) >= 0: at most 4 vertices, order (and so winding) preserved.
    const std::array<Vec3, 3> tri{a, b, c};
    std::array<Vec3, 4> v{};
    const int count = clip_to_half_space(tri, 3, x, n, v);
    return lambert_sum(v, count, x, n);
}

float triangle_projected_solid_angle(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& x, const Vec3& n,
                                     const Vec3& geometric) noexcept {
    if (n == geometric) return triangle_projected_solid_angle(a, b, c, x, n);
    const std::array<Vec3, 3> tri{a, b, c};
    std::array<Vec3, 4> above{};
    const int count = clip_to_half_space(tri, 3, x, geometric, above);
    std::array<Vec3, 5> v{};
    const int lit = clip_to_half_space(above, count, x, n, v);
    return lambert_sum(v, lit, x, n);
}

float polygon_projected_solid_angle(std::span<const Vec3> polygon, const Vec3& x, const Vec3& n) noexcept {
    float sum = 0.0f;
    for (std::size_t i = 1; i + 1 < polygon.size(); ++i) {
        sum += triangle_projected_solid_angle(polygon[0], polygon[i], polygon[i + 1], x, n);
    }
    return std::abs(sum);
}

float polygon_projected_solid_angle(std::span<const Vec3> polygon, const Vec3& x, const Vec3& n,
                                    const Vec3& geometric) noexcept {
    float sum = 0.0f;
    for (std::size_t i = 1; i + 1 < polygon.size(); ++i) {
        sum += triangle_projected_solid_angle(polygon[0], polygon[i], polygon[i + 1], x, n, geometric);
    }
    return std::abs(sum);
}

std::uint32_t visibility_points_for(float projected_solid_angle, std::uint32_t available) noexcept {
    if (available == 0) return 0;
    const float wanted = std::ceil(projected_solid_angle * kVisibilityPointsPerProjectedSolidAngle);
    if (!(wanted > 1.0f)) return 1;
    return wanted >= static_cast<float>(available) ? available : static_cast<std::uint32_t>(wanted);
}

}  // namespace hlradc::scene
