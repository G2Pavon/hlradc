#pragma once

#include <bvh/BvhTypes.h>

#include <math/bbox.h>
#include <math/ray.h>
#include <math/vec.h>

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>

namespace hlradc::bvh {

struct TriangleHit {
    float t{0.0f};  ///< Ray parameter of the hit (units of ray.direction).
    float u{0.0f};  ///< Barycentric weight of v1.
    float v{0.0f};  ///< Barycentric weight of v2.
};

/// Moeller-Trumbore ray/triangle test, double sided (occlusion does not care
/// about winding). Hits with t outside [t_min, t_max] are rejected, as are rays
/// parallel to the triangle plane. `ray.direction` need not be normalized.
///
/// `front_only_zone`: a hit with t below it counts only if the ray meets the triangle's FRONT
/// side, the side its winding normal (v1 - v0) x (v2 - v0) faces (Moeller-Trumbore's determinant
/// is then positive). A ray that starts on a surface's plane and leaves it touches that surface at
/// t = 0 from behind; that tangency is not an occluder, while a ray entering the surface is
/// (kFrontOnlyZone, milestone 8B). 0 (the default) disables the rule.
[[nodiscard]] std::optional<TriangleHit> intersect_triangle(const math::Ray& ray, const math::Vec3& v0,
                                                            const math::Vec3& v1, const math::Vec3& v2,
                                                            float t_min = 0.0f,
                                                            float t_max = std::numeric_limits<float>::infinity(),
                                                            float front_only_zone = 0.0f) noexcept;

struct BvhHit {
    float t{0.0f};
    float u{0.0f};
    float v{0.0f};
    std::uint32_t triangle_index{0};  ///< Index into the BVH's reordered triangle array.
    std::uint32_t source_index{0};    ///< Index into the array the BVH was built from.
};

/// Optional work counters, handy for checking that traversal actually prunes.
struct TraversalStats {
    std::uint32_t nodes_visited{0};
    std::uint32_t triangles_tested{0};
};

// The kernels below are stateless functions over the raw buffers (the same
// buffers a shader sees). `nodes` must come from build_bvh: child and triangle
// indices are trusted, and tree depth must not exceed kMaxDepth.

/// Nearest hit with t in [t_min, t_max], or nullopt. `front_only_zone`: see intersect_triangle.
[[nodiscard]] std::optional<BvhHit> nearest_hit(std::span<const GpuBvhNode> nodes,
                                                std::span<const GpuTriangle> triangles, const math::Ray& ray,
                                                float t_min = 0.0f,
                                                float t_max = std::numeric_limits<float>::infinity(),
                                                TraversalStats* stats = nullptr, float front_only_zone = 0.0f) noexcept;

/// True if anything is hit with t in [t_min, t_max]. Stops at the first hit.
[[nodiscard]] bool occluded(std::span<const GpuBvhNode> nodes, std::span<const GpuTriangle> triangles,
                           const math::Ray& ray, float t_min = 0.0f,
                           float t_max = std::numeric_limits<float>::infinity(),
                           TraversalStats* stats = nullptr, float front_only_zone = 0.0f) noexcept;

[[nodiscard]] inline std::optional<BvhHit> nearest_hit(const Bvh& bvh, const math::Ray& ray, float t_min = 0.0f,
                                                       float t_max = std::numeric_limits<float>::infinity(),
                                                       TraversalStats* stats = nullptr,
                                                       float front_only_zone = 0.0f) noexcept {
    return nearest_hit(bvh.nodes, bvh.triangles, ray, t_min, t_max, stats, front_only_zone);
}

[[nodiscard]] inline bool occluded(const Bvh& bvh, const math::Ray& ray, float t_min = 0.0f,
                                  float t_max = std::numeric_limits<float>::infinity(),
                                  TraversalStats* stats = nullptr, float front_only_zone = 0.0f) noexcept {
    return occluded(bvh.nodes, bvh.triangles, ray, t_min, t_max, stats, front_only_zone);
}

/// A box in its own frame: the points x with lo[k] <= axes[k] . x <= hi[k] for k = 0, 1, 2. The
/// axes need only be linearly independent (not unit, not orthogonal): the region is the image of an
/// axis-aligned box under a linear map, and convex, so a segment between two of its points stays
/// in it.
struct SkewBox {
    std::array<math::Vec3, 3> axes{math::Vec3{1, 0, 0}, math::Vec3{0, 1, 0}, math::Vec3{0, 0, 1}};
    std::array<double, 3> lo{};
    std::array<double, 3> hi{};
};

/// True if a triangle of the BVH meets `box` (closed: touching counts): the separating axis test
/// (box axes, triangle normal, the 9 edge x axis products) on the triangle mapped into the box's
/// frame, in double; nodes are culled by the box's world bounds. False for an empty BVH or box
/// (some lo > hi) and for dependent axes. A CPU query, with no GPU twin: the scene builder uses it
/// to skip rays that cannot hit anything (a segment between points of a box no triangle meets is
/// missed by every ray along it, up to the float error of intersect_triangle, which the caller
/// covers by inflating the box).
[[nodiscard]] bool any_triangle_in_box(std::span<const GpuBvhNode> nodes, std::span<const GpuTriangle> triangles,
                                       const SkewBox& box) noexcept;

[[nodiscard]] inline bool any_triangle_in_box(const Bvh& bvh, const SkewBox& box) noexcept {
    return any_triangle_in_box(bvh.nodes, bvh.triangles, box);
}

/// The axis-aligned case.
[[nodiscard]] inline bool any_triangle_in_box(const Bvh& bvh, const math::AABB& box) noexcept {
    if (box.empty()) return false;
    SkewBox b;
    b.lo = {box.min.x, box.min.y, box.min.z};
    b.hi = {box.max.x, box.max.y, box.max.z};
    return any_triangle_in_box(bvh.nodes, bvh.triangles, b);
}

}  // namespace hlradc::bvh
