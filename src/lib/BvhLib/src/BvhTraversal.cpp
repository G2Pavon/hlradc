#include <bvh/BvhTraversal.h>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define HLRADC_HAVE_SSE2 1
#include <emmintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>

namespace hlradc::bvh {
namespace {

using math::Ray;
using math::Vec3;

/// Ray vs the node's box, restricted to [t_min, t_max]. On a hit, `t_enter`
/// receives the entry distance (clamped to t_min) used to order children.
bool hit_box(const GpuBvhNode& node, const Vec3& origin, const Vec3& dir, const Vec3& inv_dir, float t_min,
             float t_max, float& t_enter) noexcept {
    float t_near = t_min;
    float t_far = t_max;
    for (std::size_t a = 0; a < 3; ++a) {
        const float lo = node.bbox_min[a];
        const float hi = node.bbox_max[a];
        if (dir[a] == 0.0f) {
            // Parallel to this slab pair: the origin must already lie between the planes.
            if (origin[a] < lo || origin[a] > hi) return false;
            continue;
        }
        float t0 = (lo - origin[a]) * inv_dir[a];
        float t1 = (hi - origin[a]) * inv_dir[a];
        if (t0 > t1) std::swap(t0, t1);
        t1 += math::abs(t1) * kSlabSlack;
        t_near = std::max(t_near, t0);
        t_far = std::min(t_far, t1);
        if (t_near > t_far) return false;
    }
    t_enter = t_near;
    return true;
}

/// hit_box on a node's two children at once (milestone 32 phase 5): with SSE2 lane k does hit_box's float operations
/// in its order on child k (WideBvh.cpp's hit_children maps each one); bit k of the result is its answer, enter[k] its
/// t_enter. Without SSE2, hit_box twice.
unsigned hit_pair(const GpuBvhNode& a_node, const GpuBvhNode& b_node, const Vec3& origin, const Vec3& dir, const Vec3& inv_dir,
                  float t_min, float t_max, float enter[2]) noexcept {
#if defined(HLRADC_HAVE_SSE2)
    const auto blend = [](__m128 mask, __m128 a, __m128 b) { return _mm_or_ps(_mm_and_ps(mask, a), _mm_andnot_ps(mask, b)); };
    const __m128 sign = _mm_set1_ps(-0.0f);
    const __m128 slack = _mm_set1_ps(kSlabSlack);
    const __m128 zero = _mm_setzero_ps();
    __m128 t_near = _mm_set1_ps(t_min);
    __m128 t_far = _mm_set1_ps(t_max);
    __m128 missed = _mm_setzero_ps();
    for (std::size_t a = 0; a < 3; ++a) {
        const __m128 l = _mm_setr_ps(a_node.bbox_min[a], b_node.bbox_min[a], 0.0f, 0.0f);
        const __m128 h = _mm_setr_ps(a_node.bbox_max[a], b_node.bbox_max[a], 0.0f, 0.0f);
        const __m128 o = _mm_set1_ps(origin[a]);
        if (dir[a] == 0.0f) {
            missed = _mm_or_ps(missed, _mm_or_ps(_mm_cmplt_ps(o, l), _mm_cmpgt_ps(o, h)));
            continue;
        }
        const __m128 inv = _mm_set1_ps(inv_dir[a]);
        const __m128 u0 = _mm_mul_ps(_mm_sub_ps(l, o), inv);
        const __m128 u1 = _mm_mul_ps(_mm_sub_ps(h, o), inv);
        const __m128 swap = _mm_cmpgt_ps(u0, u1);
        const __m128 t0 = blend(swap, u1, u0);
        __m128 t1 = blend(swap, u0, u1);
        const __m128 abs1 = blend(_mm_cmplt_ps(t1, zero), _mm_xor_ps(t1, sign), t1);
        t1 = _mm_add_ps(t1, _mm_mul_ps(abs1, slack));
        t_near = _mm_max_ps(t0, t_near);
        t_far = _mm_min_ps(t1, t_far);
        missed = _mm_or_ps(missed, _mm_cmpgt_ps(t_near, t_far));
    }
    alignas(16) float out[4];
    _mm_store_ps(out, t_near);
    enter[0] = out[0];
    enter[1] = out[1];
    return ~static_cast<unsigned>(_mm_movemask_ps(missed)) & 0x3u;
#else
    unsigned hits = 0;
    if (hit_box(a_node, origin, dir, inv_dir, t_min, t_max, enter[0])) hits |= 1u;
    if (hit_box(b_node, origin, dir, inv_dir, t_min, t_max, enter[1])) hits |= 2u;
    return hits;
#endif
}

using D3 = std::array<double, 3>;

double dot3(const D3& a, const D3& b) noexcept { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
D3 cross3(const D3& a, const D3& b) noexcept {
    return D3{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

/// Separating axis test of a triangle against the axis-aligned box (centre c, half extents h), all
/// in the box's frame, in double.
bool triangle_overlaps_box(const std::array<D3, 3>& tri, const D3& c, const D3& h) noexcept {
    std::array<D3, 3> v;
    for (std::size_t k = 0; k < 3; ++k) v[k] = D3{tri[k][0] - c[0], tri[k][1] - c[1], tri[k][2] - c[2]};
    const auto separated = [&](const D3& axis) {
        const double p0 = dot3(axis, v[0]), p1 = dot3(axis, v[1]), p2 = dot3(axis, v[2]);
        const double r = h[0] * std::abs(axis[0]) + h[1] * std::abs(axis[1]) + h[2] * std::abs(axis[2]);
        return std::min({p0, p1, p2}) > r || std::max({p0, p1, p2}) < -r;
    };
    // The box's axes.
    for (std::size_t a = 0; a < 3; ++a) {
        if (std::min({v[0][a], v[1][a], v[2][a]}) > h[a] || std::max({v[0][a], v[1][a], v[2][a]}) < -h[a]) return false;
    }
    const D3 e[3] = {D3{v[1][0] - v[0][0], v[1][1] - v[0][1], v[1][2] - v[0][2]},
                     D3{v[2][0] - v[1][0], v[2][1] - v[1][1], v[2][2] - v[1][2]},
                     D3{v[0][0] - v[2][0], v[0][1] - v[2][1], v[0][2] - v[2][2]}};
    if (separated(cross3(e[0], e[1]))) return false;  // the triangle's normal
    for (const D3& edge : e) {
        for (std::size_t a = 0; a < 3; ++a) {
            D3 unit{0.0, 0.0, 0.0};
            unit[a] = 1.0;
            if (separated(cross3(unit, edge))) return false;
        }
    }
    return true;
}

struct StackEntry {
    std::uint32_t node;
    float t_enter;
};

/// Shared traversal. `Any` stops at the first hit; otherwise the nearest hit is
/// tracked and boxes beyond it are skipped.
template <bool Any>
std::optional<BvhHit> traverse(std::span<const GpuBvhNode> nodes, std::span<const GpuTriangle> triangles,
                               const Ray& ray, float t_min, float t_max, TraversalStats* stats,
                               float front_only_zone) noexcept {
    if (nodes.empty()) return std::nullopt;

    const Vec3 inv_dir{ray.direction.x != 0.0f ? 1.0f / ray.direction.x : 0.0f,
                       ray.direction.y != 0.0f ? 1.0f / ray.direction.y : 0.0f,
                       ray.direction.z != 0.0f ? 1.0f / ray.direction.z : 0.0f};

    std::array<StackEntry, kMaxDepth> stack;
    std::size_t sp = 0;
    std::optional<BvhHit> best;
    float closest = t_max;

    float root_enter = 0.0f;
    if (!hit_box(nodes[0], ray.origin, ray.direction, inv_dir, t_min, closest, root_enter)) return std::nullopt;
    std::uint32_t current = 0;
    if (stats) ++stats->nodes_visited;

    for (;;) {
        const GpuBvhNode& node = nodes[current];
        if (node.is_leaf()) {
            for (std::uint32_t i = 0; i < node.tri_count; ++i) {
                const std::uint32_t tri_index = node.left_child_or_first_tri + i;
                const GpuTriangle& tri = triangles[tri_index];
                if (stats) ++stats->triangles_tested;
                if (const auto hit = intersect_triangle(ray, tri.v0, tri.v1, tri.v2, t_min, closest, front_only_zone)) {
                    if constexpr (Any) {
                        return BvhHit{hit->t, hit->u, hit->v, tri_index, tri.source_index};
                    }
                    // The nearest hit; at an equal distance the lower triangle index (milestone 18 step
                    // 1.C: the result does not depend on the order the tree is walked in).
                    if (!best || hit->t < closest || tri_index < best->triangle_index) {
                        closest = hit->t;
                        best = BvhHit{hit->t, hit->u, hit->v, tri_index, tri.source_index};
                    }
                }
            }
        } else {
            const std::uint32_t left = node.left_child_or_first_tri;
            const std::uint32_t right = left + 1;
            float pair[2] = {0.0f, 0.0f};
            const unsigned both = hit_pair(nodes[left], nodes[right], ray.origin, ray.direction, inv_dir, t_min, closest, pair);
            const bool hit_left = (both & 1u) != 0;
            const bool hit_right = (both & 2u) != 0;
            const float t_left = pair[0];
            const float t_right = pair[1];
            if (stats) stats->nodes_visited += 2;

            if (hit_left || hit_right) {
                // Descend into the nearer child; park the farther one.
                const bool left_first = hit_left && (!hit_right || t_left <= t_right);
                const std::uint32_t first = left_first ? left : right;
                if (hit_left && hit_right) {
                    if (sp == stack.size()) return std::nullopt;  // BVH deeper than kMaxDepth: precondition violated
                    stack[sp++] = {left_first ? right : left, left_first ? t_right : t_left};
                }
                current = first;
                continue;
            }
        }

        // Pop the next parked node that can still beat the closest hit.
        bool popped = false;
        while (sp > 0) {
            const StackEntry e = stack[--sp];
            if (e.t_enter <= closest * kSlabPopFactor) {
                current = e.node;
                popped = true;
                break;
            }
        }
        if (!popped) break;
    }
    return best;
}

}  // namespace

bool any_triangle_in_box(std::span<const GpuBvhNode> nodes, std::span<const GpuTriangle> triangles,
                         const SkewBox& box) noexcept {
    if (nodes.empty()) return false;
    for (std::size_t k = 0; k < 3; ++k) {
        if (!(box.lo[k] <= box.hi[k])) return false;
    }
    // The frame map y = A x (rows: the axes) and its inverse (adjugate / determinant).
    std::array<D3, 3> a;
    for (std::size_t k = 0; k < 3; ++k) a[k] = D3{box.axes[k].x, box.axes[k].y, box.axes[k].z};
    const D3 c0 = cross3(a[1], a[2]), c1 = cross3(a[2], a[0]), c2 = cross3(a[0], a[1]);
    const double det = dot3(a[0], c0);
    if (!(std::abs(det) > 0.0) || !std::isfinite(det)) return false;
    const auto to_world = [&](const D3& y) {  // A^-1 y = (y0 c0 + y1 c1 + y2 c2) / det
        return D3{(y[0] * c0[0] + y[1] * c1[0] + y[2] * c2[0]) / det, (y[0] * c0[1] + y[1] * c1[1] + y[2] * c2[1]) / det,
                  (y[0] * c0[2] + y[1] * c1[2] + y[2] * c2[2]) / det};
    };
    // World bounds of the box (its 8 corners), for culling nodes; widened by a relative 1e-9 so
    // that the rounding of the inverse can never cull a node the box touches.
    D3 wmin{INFINITY, INFINITY, INFINITY}, wmax{-INFINITY, -INFINITY, -INFINITY};
    for (std::uint32_t corner = 0; corner < 8; ++corner) {
        const D3 y{(corner & 1u) != 0 ? box.hi[0] : box.lo[0], (corner & 2u) != 0 ? box.hi[1] : box.lo[1],
                   (corner & 4u) != 0 ? box.hi[2] : box.lo[2]};
        const D3 x = to_world(y);
        for (std::size_t k = 0; k < 3; ++k) wmin[k] = std::min(wmin[k], x[k]), wmax[k] = std::max(wmax[k], x[k]);
    }
    for (std::size_t k = 0; k < 3; ++k) {
        const double slack = 1e-9 * (std::abs(wmin[k]) + std::abs(wmax[k]) + 1.0);
        wmin[k] -= slack;
        wmax[k] += slack;
    }
    const auto overlaps = [&](const GpuBvhNode& n) {
        return n.bbox_min.x <= wmax[0] && n.bbox_max.x >= wmin[0] && n.bbox_min.y <= wmax[1] && n.bbox_max.y >= wmin[1] &&
               n.bbox_min.z <= wmax[2] && n.bbox_max.z >= wmin[2];
    };
    const D3 c{(box.lo[0] + box.hi[0]) * 0.5, (box.lo[1] + box.hi[1]) * 0.5, (box.lo[2] + box.hi[2]) * 0.5};
    const D3 h{(box.hi[0] - box.lo[0]) * 0.5, (box.hi[1] - box.lo[1]) * 0.5, (box.hi[2] - box.lo[2]) * 0.5};
    const auto to_frame = [&](const Vec3& p) {
        const D3 x{p.x, p.y, p.z};
        return D3{dot3(a[0], x), dot3(a[1], x), dot3(a[2], x)};
    };

    std::array<std::uint32_t, kMaxDepth + 1> stack;
    std::size_t sp = 0;
    if (!overlaps(nodes[0])) return false;
    stack[sp++] = 0;
    while (sp > 0) {
        const GpuBvhNode& node = nodes[stack[--sp]];
        if (node.is_leaf()) {
            for (std::uint32_t i = 0; i < node.tri_count; ++i) {
                const GpuTriangle& t = triangles[node.left_child_or_first_tri + i];
                if (triangle_overlaps_box({to_frame(t.v0), to_frame(t.v1), to_frame(t.v2)}, c, h)) return true;
            }
            continue;
        }
        for (const std::uint32_t child : {node.left_child_or_first_tri, node.left_child_or_first_tri + 1}) {
            if (!overlaps(nodes[child])) continue;
            if (sp == stack.size()) return true;  // deeper than kMaxDepth (a broken precondition): assume a hit
            stack[sp++] = child;
        }
    }
    return false;
}

std::optional<TriangleHit> intersect_triangle(const Ray& ray, const Vec3& v0, const Vec3& v1, const Vec3& v2,
                                              float t_min, float t_max, float front_only_zone) noexcept {
        const Vec3 e1 = v1 - v0;
    const Vec3 e2 = v2 - v0;
    const Vec3 p = math::cross(ray.direction, e2);
    const float det = math::dot(e1, p);
    if (math::abs(det) < kDetEpsilon) return std::nullopt;  // parallel to the triangle plane

    const float inv_det = 1.0f / det;
    const Vec3 s = ray.origin - v0;
    const float u = math::dot(s, p) * inv_det;
    if (u < -kBarycentricEpsilon || u > kBarycentricUpperBound) return std::nullopt;

    const Vec3 q = math::cross(s, e1);
    const float v = math::dot(ray.direction, q) * inv_det;
    if (v < -kBarycentricEpsilon || u + v > kBarycentricUpperBound) return std::nullopt;

    const float t = math::dot(e2, q) * inv_det;
    if (!(t >= t_min && t <= t_max)) return std::nullopt;
    if (t < front_only_zone && det < 0.0f) return std::nullopt;  // leaving a plane it starts on
    return TriangleHit{t, u, v};
}

std::optional<BvhHit> nearest_hit(std::span<const GpuBvhNode> nodes, std::span<const GpuTriangle> triangles,
                                  const Ray& ray, float t_min, float t_max, TraversalStats* stats,
                                  float front_only_zone) noexcept {
    return traverse<false>(nodes, triangles, ray, t_min, t_max, stats, front_only_zone);
}

bool occluded(std::span<const GpuBvhNode> nodes, std::span<const GpuTriangle> triangles, const Ray& ray,
             float t_min, float t_max, TraversalStats* stats, float front_only_zone) noexcept {
    return traverse<true>(nodes, triangles, ray, t_min, t_max, stats, front_only_zone).has_value();
}

}  // namespace hlradc::bvh
