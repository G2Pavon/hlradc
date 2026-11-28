#pragma once

// edge_consensus.comp: one invocation per shared edge cell group; the port of
// scene::apply_edge_consensus. Bindings: 0 uint offsets[], 1 uint members[] (luxel |
// EDGE_COPY_CLOSED), 2 GpuLuxel[] (flags), 3 vec4 values[] (read-write).
// Specialization constant 0: scene::EdgeConsensusPass.

#include <baker/kernels/KernelInterface.h>

#include <cstdint>

namespace hlradc::baker {

/// Local workgroup size of edge_consensus.comp (one invocation per shared edge cell group).
inline constexpr std::uint32_t kEdgeConsensusWorkgroupSize = 64;

/// Specialization constant of edge_consensus.comp that selects the pass.
inline constexpr std::uint32_t kEdgeConsensusPassConstantId = 0;

/// Push constants of edge_consensus.comp; std430 layout, 16 bytes.
struct EdgeConsensusPushConstants {
    std::uint32_t group_count{0};
    std::uint32_t member_count{0};
    std::uint32_t value_count{0};  ///< values and luxels entries
    std::uint32_t reserved{0};
};
static_assert(sizeof(EdgeConsensusPushConstants) == 16);

inline constexpr KernelInterface kEdgeConsensusKernel{"edge_consensus", 4, sizeof(EdgeConsensusPushConstants), kEdgeConsensusWorkgroupSize};

}  // namespace hlradc::baker
