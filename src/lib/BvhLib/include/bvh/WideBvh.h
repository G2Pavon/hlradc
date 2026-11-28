#pragma once

// A 4-wide BVH collapsed from the binary SAH BVH (milestone 18, step 1.C): the GPU walks
// fewer, larger nodes (four child boxes per fetch) for the same rays. It keeps the binary BVH's
// triangle array (so triangle indices, the record cache's currency, do not change) and its boxes
// (every child box of a wide node is the box of a binary node, tested with the same conservative slab
// test), so the triangles a ray can reach are the same; with the closest hit's tie rule (the lower
// triangle index at an equal distance, BvhTraversal.h) every result equals the binary traversal's.
//
// GPU layout (std430, 128 bytes): the children's boxes axis by axis, then per child its index (an
// inner child: a wide node; a leaf: its first triangle; an empty slot: kNoWideChild) and its triangle
// count (0: an inner child):
//
//     struct GpuWideNode { vec4 lo_x; vec4 hi_x; vec4 lo_y; vec4 hi_y; vec4 lo_z; vec4 hi_z;
//                          uvec4 child; uvec4 count; };

#include <bvh/BvhBuilder.h>
#include <bvh/BvhConstants.h>
#include <bvh/BvhTraversal.h>
#include <bvh/BvhTypes.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <vector>

namespace hlradc::bvh {

inline constexpr std::uint32_t kWideArity = 4;
inline constexpr std::uint32_t kNoWideChild = 0xFFFFFFFFu;
/// Stack entries a wide traversal may park (the shaders' WIDE_STACK_SIZE): build_wide_bvh checks that
/// no walk needs more.
inline constexpr std::uint32_t kWideStackSize = 48;
static_assert(kWideStackSize >= kMaxDepth + 1, "the unexpanded collapse must always fit the stack");

struct alignas(16) GpuWideNode {
    float lo_x[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float hi_x[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float lo_y[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float hi_y[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float lo_z[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float hi_z[4]{0.0f, 0.0f, 0.0f, 0.0f};
    std::uint32_t child[4]{kNoWideChild, kNoWideChild, kNoWideChild, kNoWideChild};
    std::uint32_t count[4]{0, 0, 0, 0};
};
static_assert(sizeof(GpuWideNode) == 128);
static_assert(alignof(GpuWideNode) == 16);
static_assert(offsetof(GpuWideNode, lo_x) == 0);
static_assert(offsetof(GpuWideNode, hi_x) == 16);
static_assert(offsetof(GpuWideNode, lo_y) == 32);
static_assert(offsetof(GpuWideNode, hi_y) == 48);
static_assert(offsetof(GpuWideNode, lo_z) == 64);
static_assert(offsetof(GpuWideNode, hi_z) == 80);
static_assert(offsetof(GpuWideNode, child) == 96);
static_assert(offsetof(GpuWideNode, count) == 112);

struct WideBvh {
    std::vector<GpuWideNode> nodes;      ///< Empty iff there is no geometry; otherwise nodes[0] is the root.
    std::vector<GpuTriangle> triangles;  ///< The binary BVH's, unchanged.
    std::uint32_t depth{0};              ///< Deepest wide node, root counting as 1.
    std::uint32_t max_stack{0};          ///< The most stack entries a walk of this tree needs (<= kWideStackSize).
};

/// Collapses `binary` (from build_bvh): breadth first, each wide node takes its binary node's two
/// children and, while it has fewer than four, replaces the inner child of largest surface area by its
/// two children. A tree whose walk could need more than kWideStackSize stack entries is collapsed
/// without that expansion instead (two children per node: a walk needs at most the binary depth + 1
/// <= kMaxDepth + 1 entries, which the static_assert below keeps within the stack).
[[nodiscard]] WideBvh build_wide_bvh(const Bvh& binary);

/// The wide twins of nearest_hit / occluded (BvhTraversal.h): the same results, the same tie rule. With SSE2 a node's
/// four child boxes are tested at once, each lane the binary hit_box's float operations in its order (milestone 32
/// phase 5; the binary walk tests its two children the same way).
[[nodiscard]] std::optional<BvhHit> nearest_hit(const WideBvh& bvh, const math::Ray& ray, float t_min = 0.0f,
                                                float t_max = std::numeric_limits<float>::infinity(), TraversalStats* stats = nullptr,
                                                float front_only_zone = 0.0f) noexcept;
[[nodiscard]] bool occluded(const WideBvh& bvh, const math::Ray& ray, float t_min = 0.0f,
                           float t_max = std::numeric_limits<float>::infinity(), TraversalStats* stats = nullptr,
                           float front_only_zone = 0.0f) noexcept;

}  // namespace hlradc::bvh
