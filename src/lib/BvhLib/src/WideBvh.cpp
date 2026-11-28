#include <bvh/WideBvh.h>

#include <bvh/BvhConstants.h>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define HLRADC_HAVE_SSE2 1
#include <emmintrin.h>
#endif

#include <algorithm>
#include <array>
#include <deque>

namespace hlradc::bvh {

namespace {

using math::Ray;
using math::Vec3;

float surface_area(const GpuBvhNode& n) noexcept {
    const float dx = n.bbox_max.x - n.bbox_min.x, dy = n.bbox_max.y - n.bbox_min.y, dz = n.bbox_max.z - n.bbox_min.z;
    return 2.0f * (dx * dy + dy * dz + dz * dx);
}

/// The binary traversal's hit_box (BvhTraversal.cpp) on child `i` of a wide node: the same operations
/// in the same order.
[[maybe_unused]] bool hit_child(const GpuWideNode& node, std::uint32_t i, const Vec3& origin, const Vec3& dir, const Vec3& inv_dir, float t_min,
               float t_max, float& t_enter, float& t_exit) noexcept {
    const float lo3[3] = {node.lo_x[i], node.lo_y[i], node.lo_z[i]};
    const float hi3[3] = {node.hi_x[i], node.hi_y[i], node.hi_z[i]};
    float t_near = t_min;
    float t_far = t_max;
    for (std::size_t a = 0; a < 3; ++a) {
        const float lo = lo3[a];
        const float hi = hi3[a];
        if (dir[a] == 0.0f) {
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
    t_exit = t_far;
    return true;
}

/// hit_child for the four children at once: bit i of the result is hit_child(node, i, ...), enter[i] and exit[i] its
/// t_enter and t_exit (milestone 32 phase 5). With SSE2 each lane does hit_child's float operations in its order:
/// std::max(t_near, t0) is _mm_max_ps(t0, t_near) and std::min(t_far, t1) is _mm_min_ps(t1, t_far) (the same
/// operand on a NaN), the swap a blend on t0 > t1, math::abs a sign flip where v < 0; a lane hit_child would have
/// left (t_near > t_far) is masked out. Empty slots never hit.
unsigned hit_children(const GpuWideNode& node, const Vec3& origin, const Vec3& dir, const Vec3& inv_dir, float t_min, float t_max,
                      float enter[4], float exit[4]) noexcept {
    unsigned present = 0;
    for (std::uint32_t i = 0; i < kWideArity; ++i) present |= node.child[i] != kNoWideChild ? 1u << i : 0u;
#if defined(HLRADC_HAVE_SSE2)
    const auto blend = [](__m128 mask, __m128 a, __m128 b) { return _mm_or_ps(_mm_and_ps(mask, a), _mm_andnot_ps(mask, b)); };
    const __m128 sign = _mm_set1_ps(-0.0f);
    const __m128 slack = _mm_set1_ps(kSlabSlack);
    const __m128 zero = _mm_setzero_ps();
    const float* const lo[3] = {node.lo_x, node.lo_y, node.lo_z};
    const float* const hi[3] = {node.hi_x, node.hi_y, node.hi_z};
    __m128 t_near = _mm_set1_ps(t_min);
    __m128 t_far = _mm_set1_ps(t_max);
    __m128 missed = _mm_setzero_ps();
    for (std::size_t a = 0; a < 3; ++a) {
        const __m128 l = _mm_load_ps(lo[a]);
        const __m128 h = _mm_load_ps(hi[a]);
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
        // A lane already missed keeps its values out of the result: only the mask matters for it.
        t_near = _mm_max_ps(t0, t_near);
        t_far = _mm_min_ps(t1, t_far);
        missed = _mm_or_ps(missed, _mm_cmpgt_ps(t_near, t_far));
    }
    _mm_storeu_ps(enter, t_near);
    _mm_storeu_ps(exit, t_far);
    return present & ~static_cast<unsigned>(_mm_movemask_ps(missed)) & 0xFu;
#else
    unsigned hits = 0;
    for (std::uint32_t i = 0; i < kWideArity; ++i) {
        if ((present & (1u << i)) != 0 && hit_child(node, i, origin, dir, inv_dir, t_min, t_max, enter[i], exit[i])) hits |= 1u << i;
    }
    return hits;
#endif
}

struct StackEntry {
    std::uint32_t node;
    float t_enter;
};

template <bool Any>
std::optional<BvhHit> traverse(const WideBvh& bvh, const Ray& ray, float t_min, float t_max, TraversalStats* stats,
                               float front_only_zone) noexcept {
    if (bvh.nodes.empty()) return std::nullopt;
    const Vec3 inv_dir{ray.direction.x != 0.0f ? 1.0f / ray.direction.x : 0.0f, ray.direction.y != 0.0f ? 1.0f / ray.direction.y : 0.0f,
                       ray.direction.z != 0.0f ? 1.0f / ray.direction.z : 0.0f};
    std::array<StackEntry, kWideStackSize> stack;
    std::uint32_t sp = 0;
    std::optional<BvhHit> best;
    float closest = t_max;
    std::uint32_t current = 0;
    for (;;) {
        const GpuWideNode& node = bvh.nodes[current];
        // The children the ray enters, nearest first (stable: slot order at equal entry distances). An
        // occlusion walk takes them by the length of the ray's path inside their box instead, longest
        // first (milestone 20: a shadow ray's answer does not depend on the order, and an occluder is
        // found sooner where the ray spends more of its length: 15-25 % fewer boxes per ray); the key is
        // then minus that length, never positive, so the distance tests below always pass.
        std::uint32_t order[4];
        float enter[4];
        std::uint32_t hits = 0;
        float lane_enter[4], lane_exit[4];
        const unsigned hit_mask = hit_children(node, ray.origin, ray.direction, inv_dir, t_min, closest, lane_enter, lane_exit);
        for (std::uint32_t i = 0; i < kWideArity; ++i) {
            if (node.child[i] == kNoWideChild) continue;
            if (stats) ++stats->nodes_visited;
            if ((hit_mask & (1u << i)) == 0) continue;
            float t = lane_enter[i];
            if constexpr (Any) t = t - lane_exit[i];
            std::uint32_t k = hits++;
            while (k > 0 && enter[k - 1] > t) {
                order[k] = order[k - 1];
                enter[k] = enter[k - 1];
                --k;
            }
            order[k] = i;
            enter[k] = t;
        }
        // Leaves at once, nearest first; inner children parked, the farthest deepest in the stack.
        std::uint32_t inner_node[4];
        float inner_enter[4];
        std::uint32_t inner = 0;
        for (std::uint32_t k = 0; k < hits; ++k) {
            const std::uint32_t i = order[k];
            if (node.count[i] == 0) {
                inner_node[inner] = node.child[i];
                inner_enter[inner] = enter[k];
                ++inner;
                continue;
            }
            if (!(enter[k] <= closest * kSlabPopFactor)) continue;
            for (std::uint32_t j = 0; j < node.count[i]; ++j) {
                const std::uint32_t tri_index = node.child[i] + j;
                const GpuTriangle& tri = bvh.triangles[tri_index];
                if (stats) ++stats->triangles_tested;
                if (const auto hit = intersect_triangle(ray, tri.v0, tri.v1, tri.v2, t_min, closest, front_only_zone)) {
                    if constexpr (Any) {
                        return BvhHit{hit->t, hit->u, hit->v, tri_index, tri.source_index};
                    }
                    if (!best || hit->t < closest || tri_index < best->triangle_index) {
                        closest = hit->t;
                        best = BvhHit{hit->t, hit->u, hit->v, tri_index, tri.source_index};
                    }
                }
            }
        }
        for (std::uint32_t k = inner; k-- > 0;) {
            if (sp == kWideStackSize) return std::nullopt;  // deeper than build_wide_bvh allows: precondition violated
            stack[sp++] = {inner_node[k], inner_enter[k]};
        }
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

namespace {

/// The collapse; `expand` false keeps the binary node's two children only (a walk then needs at most
/// the binary depth, <= kMaxDepth, stack entries).
WideBvh collapse(const Bvh& binary, bool expand) {
    WideBvh wide;
    wide.triangles = binary.triangles;
    if (binary.nodes.empty()) return wide;
    struct Pending {
        std::uint32_t binary;
        std::uint32_t wide;
        std::uint32_t depth;
    };
    std::deque<Pending> queue;
    wide.nodes.emplace_back();
    queue.push_back({0, 0, 1});
    while (!queue.empty()) {
        const Pending p = queue.front();
        queue.pop_front();
        wide.depth = std::max(wide.depth, p.depth);
        std::vector<std::uint32_t> list;
        const GpuBvhNode& b = binary.nodes[p.binary];
        if (b.is_leaf()) {
            list.push_back(p.binary);  // a root that is a leaf
        } else {
            list = {b.left_child_or_first_tri, b.left_child_or_first_tri + 1};
            while (expand && list.size() < kWideArity) {
                std::size_t pick = list.size();
                float area = -1.0f;
                for (std::size_t k = 0; k < list.size(); ++k) {
                    const GpuBvhNode& c = binary.nodes[list[k]];
                    if (c.is_leaf()) continue;
                    const float a = surface_area(c);
                    if (a > area) area = a, pick = k;
                }
                if (pick == list.size()) break;
                const std::uint32_t left = binary.nodes[list[pick]].left_child_or_first_tri;
                list[pick] = left;
                list.insert(list.begin() + static_cast<std::ptrdiff_t>(pick) + 1, left + 1);
            }
        }
        for (std::size_t k = 0; k < list.size(); ++k) {
            const GpuBvhNode& c = binary.nodes[list[k]];
            std::uint32_t child = 0, count = 0;
            if (c.is_leaf()) {
                child = c.left_child_or_first_tri;
                count = c.tri_count;
            } else {
                child = static_cast<std::uint32_t>(wide.nodes.size());
                wide.nodes.emplace_back();
                queue.push_back({list[k], child, p.depth + 1});
            }
            GpuWideNode& w = wide.nodes[p.wide];
            w.lo_x[k] = c.bbox_min.x;
            w.lo_y[k] = c.bbox_min.y;
            w.lo_z[k] = c.bbox_min.z;
            w.hi_x[k] = c.bbox_max.x;
            w.hi_y[k] = c.bbox_max.y;
            w.hi_z[k] = c.bbox_max.z;
            w.child[k] = child;
            w.count[k] = count;
        }
    }
    // The stack a walk needs below each node: it parks all its inner children, then takes one.
    std::vector<std::uint32_t> need(wide.nodes.size(), 0);
    for (std::size_t n = wide.nodes.size(); n-- > 0;) {  // children after their parents (breadth first)
        const GpuWideNode& w = wide.nodes[n];
        std::uint32_t inner = 0, below = 0;
        for (std::uint32_t k = 0; k < kWideArity; ++k) {
            if (w.child[k] == kNoWideChild || w.count[k] != 0) continue;
            ++inner;
            below = std::max(below, need[w.child[k]]);
        }
        need[n] = inner == 0 ? 0 : std::max(inner, inner - 1 + below);
    }
    wide.max_stack = need[0];
    return wide;
}

}  // namespace

WideBvh build_wide_bvh(const Bvh& binary) {
    WideBvh wide = collapse(binary, true);
    if (wide.max_stack > kWideStackSize) wide = collapse(binary, false);  // never seen on a real map
    return wide;
}

std::optional<BvhHit> nearest_hit(const WideBvh& bvh, const Ray& ray, float t_min, float t_max, TraversalStats* stats,
                                  float front_only_zone) noexcept {
    return traverse<false>(bvh, ray, t_min, t_max, stats, front_only_zone);
}

bool occluded(const WideBvh& bvh, const Ray& ray, float t_min, float t_max, TraversalStats* stats, float front_only_zone) noexcept {
    return traverse<true>(bvh, ray, t_min, t_max, stats, front_only_zone).has_value();
}

}  // namespace hlradc::bvh
