#pragma once

// bvh_traverse_test.comp: one invocation per ray; the port of bvh::nearest_hit / bvh::occluded
// (the BVH parity tests). Bindings: 0 BVH nodes, 1 BVH triangles, 2 GpuRay[], 3 GpuHit[] (output).

#include <baker/kernels/KernelInterface.h>

#include <cstdint>

namespace hlradc::baker {

/// Which query the traversal kernel answers.
enum class TraversalMode : std::uint32_t {
    Nearest = 0,     ///< The nearest hit with t in [t_min, t_max].
    Occlusion = 1,   ///< Stop at the first hit found (occlusion / shadow rays).
};

/// Local workgroup size of bvh_traverse_test.comp (layout(local_size_x = 64)).
inline constexpr std::uint32_t kTraversalWorkgroupSize = 64;

/// Push constants of bvh_traverse_test.comp; std430 layout, 16 bytes.
struct TraversalPushConstants {
    std::uint32_t ray_offset{0};      ///< First ray of this dispatch.
    std::uint32_t ray_count{0};       ///< Rays in this dispatch.
    std::uint32_t node_count{0};      ///< Real nodes in the BVH (0 for an empty BVH).
    std::uint32_t triangle_count{0};  ///< Real triangles in the BVH.
};
static_assert(sizeof(TraversalPushConstants) == 16);

/// Specialization constant of bvh_traverse_test.comp that selects the TraversalMode.
inline constexpr std::uint32_t kTraversalModeConstantId = 0;

inline constexpr KernelInterface kTraversalKernel{"bvh_traverse_test", 4, sizeof(TraversalPushConstants), kTraversalWorkgroupSize};

}  // namespace hlradc::baker
