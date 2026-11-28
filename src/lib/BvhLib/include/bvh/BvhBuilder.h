#pragma once

#include <bvh/BvhTypes.h>
#include <bvh/Triangle.h>

#include <math/bbox.h>

#include <cstdint>
#include <expected>
#include <span>
#include <string>

namespace hlradc::bvh {

enum class BvhErrorCode : std::uint8_t {
    NonFiniteVertex,   ///< An input triangle has a NaN or infinite coordinate.
    TooManyTriangles,  ///< More triangles than a uint32_t index can address.
};

struct BvhError {
    BvhErrorCode code{BvhErrorCode::NonFiniteVertex};
    std::string message;
};

struct BvhBuildOptions {
    /// Leaves never hold more than this many triangles unless the depth limit
    /// forces it. Clamped to >= 1.
    std::uint32_t max_leaf_triangles{4};
    /// Deepest allowed node (root = 1); clamped to [1, kMaxDepth].
    std::uint32_t max_depth{kMaxDepth};
    /// SAH cost of visiting an interior node, relative to `intersection_cost`.
    float traversal_cost{1.0f};
    /// SAH cost of one ray-triangle test.
    float intersection_cost{1.0f};
};

/// The box stored for a leaf whose triangles have the given tight bounds:
/// inflated on every side by 4 * kBarycentricEpsilon * (box diagonal) to cover
/// the triangle test's edge tolerance, plus 8 * FLT_EPSILON * (largest absolute
/// coordinate) to absorb rounding in the ray/box test. An empty box stays empty.
[[nodiscard]] math::AABB conservative_bounds(const math::AABB& tight) noexcept;

/// Builds a BVH over `triangles` with the binned Surface Area Heuristic
/// (kSahBinCount bins on each of the three axes). Output is deterministic.
///
///  * Zero-area triangles can never be hit; they are dropped and counted in
///    `Bvh::degenerate_dropped`. `GpuTriangle::source_index` always refers to
///    the original position in `triangles`.
///  * A NaN/infinite coordinate anywhere in the input is an error.
///  * An empty (or all-degenerate) input yields an empty Bvh.
///  * When no spatial split separates the triangles (e.g. identical
///    centroids), they are divided by count so leaves stay small.
[[nodiscard]] std::expected<Bvh, BvhError> build_bvh(std::span<const Triangle> triangles,
                                                     const BvhBuildOptions& options = {});

}  // namespace hlradc::bvh
