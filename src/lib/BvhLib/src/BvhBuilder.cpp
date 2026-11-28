#include <bvh/BvhBuilder.h>

#include <math/bbox.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace hlradc::bvh {
namespace {

using math::AABB;
using math::Vec3;

/// Triangles whose |cross(e1, e2)| (twice the area) is at or below this can
/// never be hit and are dropped.
constexpr float kDegenerateCrossLength = 1e-9f;

struct Bin {
    AABB bounds;
    std::uint32_t count{0};
};

/// One pending node of the iterative build: a range of `indices`.
struct Task {
    std::uint32_t node;
    std::uint32_t begin;
    std::uint32_t end;
    std::uint32_t depth;
};

struct Split {
    int axis{-1};             ///< -1: no usable spatial split.
    std::uint32_t bin{0};     ///< Triangles with bin index <= `bin` go left.
    float cost{std::numeric_limits<float>::infinity()};
};

bool finite(const Vec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

/// Bin of centroid coordinate `c` on an axis starting at `origin`; the same
/// expression is used for costing and partitioning so both always agree.
std::uint32_t bin_of(float c, float origin, float scale) {
    const float f = std::clamp((c - origin) * scale, 0.0f, static_cast<float>(kSahBinCount - 1));
    return static_cast<std::uint32_t>(f);
}

/// Best binned-SAH split of indices[begin, end) over all three axes.
Split find_best_split(const std::vector<std::uint32_t>& indices, std::uint32_t begin, std::uint32_t end,
                      const std::vector<AABB>& tri_bounds, const std::vector<Vec3>& centroids,
                      const AABB& centroid_bounds, float parent_area, const BvhBuildOptions& opt) {
    Split best;
    const float inv_parent_area = parent_area > 0.0f ? 1.0f / parent_area : 0.0f;

    for (int axis = 0; axis < 3; ++axis) {
        const auto a = static_cast<std::size_t>(axis);
        const float origin = centroid_bounds.min[a];
        const float extent = centroid_bounds.max[a] - origin;
        if (!(extent > 0.0f)) continue;
        const float scale = static_cast<float>(kSahBinCount) / extent;
        if (!std::isfinite(scale)) continue;

        std::array<Bin, kSahBinCount> bins{};
        for (std::uint32_t i = begin; i < end; ++i) {
            const std::uint32_t tri = indices[i];
            Bin& bin = bins[bin_of(centroids[tri][a], origin, scale)];
            bin.bounds.expand(tri_bounds[tri]);
            ++bin.count;
        }

        // Sweep: left_* = everything in bins [0, i], right_* = bins [i + 1, last].
        std::array<float, kSahBinCount - 1> left_area{};
        std::array<std::uint32_t, kSahBinCount - 1> left_count{};
        AABB acc;
        std::uint32_t n = 0;
        for (std::uint32_t i = 0; i + 1 < kSahBinCount; ++i) {
            acc.expand(bins[i].bounds);
            n += bins[i].count;
            left_area[i] = acc.surface_area();
            left_count[i] = n;
        }
        acc = AABB{};
        n = 0;
        for (std::uint32_t i = kSahBinCount - 1; i > 0; --i) {
            acc.expand(bins[i].bounds);
            n += bins[i].count;
            const std::uint32_t split = i - 1;  // right side = bins [i, last]
            if (left_count[split] == 0 || n == 0) continue;
            const float cost =
                opt.traversal_cost + opt.intersection_cost * inv_parent_area *
                                         (left_area[split] * static_cast<float>(left_count[split]) +
                                          acc.surface_area() * static_cast<float>(n));
            if (cost < best.cost) {
                best = {axis, split, cost};
            }
        }
    }
    return best;
}

}  // namespace

math::AABB conservative_bounds(const math::AABB& tight) noexcept {
    if (tight.empty()) return tight;
    const float diagonal = math::length(tight.extent());
    float max_abs = 0.0f;
    for (std::size_t a = 0; a < 3; ++a) {
        max_abs = std::max({max_abs, math::abs(tight.min[a]), math::abs(tight.max[a])});
    }
    const float pad = 4.0f * kBarycentricEpsilon * diagonal + 8.0f * std::numeric_limits<float>::epsilon() * max_abs;
    AABB out = tight;
    out.min = out.min - Vec3{pad, pad, pad};
    out.max = out.max + Vec3{pad, pad, pad};
    return out;
}

std::expected<Bvh, BvhError> build_bvh(std::span<const Triangle> triangles,
                                       const BvhBuildOptions& options) {
    Bvh bvh;
    if (triangles.empty()) {
        return bvh;
    }
    if (triangles.size() >= std::numeric_limits<std::uint32_t>::max()) {
        return std::unexpected(BvhError{BvhErrorCode::TooManyTriangles, "too many triangles for 32-bit indices"});
    }

    BvhBuildOptions opt = options;
    opt.max_leaf_triangles = std::max(opt.max_leaf_triangles, 1u);
    opt.max_depth = std::clamp(opt.max_depth, 1u, kMaxDepth);

    // ---- Per-triangle data in flat arrays (indexed by original position) ----
    const std::size_t n_input = triangles.size();
    std::vector<AABB> tri_bounds(n_input);
    std::vector<Vec3> centroids(n_input);
    std::vector<std::uint32_t> indices;  // the triangles that make it into the tree
    indices.reserve(n_input);

    for (std::size_t i = 0; i < n_input; ++i) {
        const Triangle& t = triangles[i];
        if (!finite(t.v0) || !finite(t.v1) || !finite(t.v2)) {
            return std::unexpected(BvhError{BvhErrorCode::NonFiniteVertex,
                                            "triangle " + std::to_string(i) + " has a non-finite coordinate"});
        }
        if (math::length(math::cross(t.v1 - t.v0, t.v2 - t.v0)) <= kDegenerateCrossLength) {
            ++bvh.degenerate_dropped;
            continue;
        }
        AABB b;
        b.expand(t.v0);
        b.expand(t.v1);
        b.expand(t.v2);
        tri_bounds[i] = b;
        centroids[i] = (t.v0 + t.v1 + t.v2) / 3.0f;
        indices.push_back(static_cast<std::uint32_t>(i));
    }
    if (indices.empty()) {
        return bvh;
    }

    // ---- Iterative top-down build ----
    bvh.nodes.reserve(2 * indices.size());
    bvh.nodes.emplace_back();
    std::vector<Task> stack;
    stack.push_back({0, 0, static_cast<std::uint32_t>(indices.size()), 1});

    while (!stack.empty()) {
        const Task task = stack.back();
        stack.pop_back();
        bvh.depth = std::max(bvh.depth, task.depth);

        AABB bounds;
        AABB centroid_bounds;
        for (std::uint32_t i = task.begin; i < task.end; ++i) {
            bounds.expand(tri_bounds[indices[i]]);
            centroid_bounds.expand(centroids[indices[i]]);
        }
        const std::uint32_t count = task.end - task.begin;

        GpuBvhNode node;
        node.bbox_min = bounds.min;  // tight for now; leaves are inflated, interiors rebuilt below
        node.bbox_max = bounds.max;

        const auto make_leaf = [&] {
            const AABB padded = conservative_bounds(bounds);
            node.bbox_min = padded.min;
            node.bbox_max = padded.max;
            node.left_child_or_first_tri = task.begin;
            node.tri_count = count;
            bvh.nodes[task.node] = node;
        };

        if (count <= 1 || task.depth >= opt.max_depth) {
            make_leaf();
            continue;
        }

        const Split split = find_best_split(indices, task.begin, task.end, tri_bounds, centroids, centroid_bounds,
                                            bounds.surface_area(), opt);
        const float leaf_cost = opt.intersection_cost * static_cast<float>(count);
        if (count <= opt.max_leaf_triangles && !(split.cost < leaf_cost)) {
            make_leaf();
            continue;
        }

        // ---- Partition indices[begin, end) ----
        std::uint32_t mid = task.begin;
        if (split.axis >= 0) {
            const auto a = static_cast<std::size_t>(split.axis);
            const float origin = centroid_bounds.min[a];
            const float scale = static_cast<float>(kSahBinCount) / (centroid_bounds.max[a] - origin);
            const auto it = std::partition(indices.begin() + task.begin, indices.begin() + task.end,
                                           [&](std::uint32_t tri) {
                                               return bin_of(centroids[tri][a], origin, scale) <= split.bin;
                                           });
            mid = static_cast<std::uint32_t>(it - indices.begin());
        }
        if (split.axis < 0 || mid == task.begin || mid == task.end) {
            // No spatial split separates these triangles: halve them by count,
            // ordered along the widest centroid axis when there is one.
            mid = task.begin + count / 2;
            const Vec3 extent = centroid_bounds.extent();
            const std::uint32_t axis = centroid_bounds.longest_axis();
            if (extent[axis] > 0.0f) {
                std::nth_element(indices.begin() + task.begin, indices.begin() + mid, indices.begin() + task.end,
                                 [&](std::uint32_t l, std::uint32_t r) { return centroids[l][axis] < centroids[r][axis]; });
            }
        }

        // Children are allocated as an adjacent pair: right == left + 1.
        const auto left = static_cast<std::uint32_t>(bvh.nodes.size());
        bvh.nodes.emplace_back();
        bvh.nodes.emplace_back();
        node.left_child_or_first_tri = left;
        node.tri_count = 0;
        bvh.nodes[task.node] = node;

        stack.push_back({left + 1, mid, task.end, task.depth + 1});
        stack.push_back({left, task.begin, mid, task.depth + 1});
    }

    // ---- Interior boxes = union of their children (children have higher indices,
    // so a reverse sweep sees them finished) ----
    for (std::size_t i = bvh.nodes.size(); i-- > 0;) {
        GpuBvhNode& n = bvh.nodes[i];
        if (n.is_leaf()) continue;
        const GpuBvhNode& l = bvh.nodes[n.left_child_or_first_tri];
        const GpuBvhNode& r = bvh.nodes[n.left_child_or_first_tri + 1];
        n.bbox_min = math::component_min(l.bbox_min, r.bbox_min);
        n.bbox_max = math::component_max(l.bbox_max, r.bbox_max);
    }

    // ---- Emit triangles in leaf order ----
    bvh.triangles.reserve(indices.size());
    for (const std::uint32_t src : indices) {
        const Triangle& t = triangles[src];
        GpuTriangle g;
        g.v0 = t.v0;
        g.v1 = t.v1;
        g.v2 = t.v2;
        g.source_index = src;
        bvh.triangles.push_back(g);
    }
    return bvh;
}

}  // namespace hlradc::bvh
