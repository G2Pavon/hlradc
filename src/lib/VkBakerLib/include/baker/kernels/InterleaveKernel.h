#pragma once

// style_interleave.comp: interleaves one style's per-luxel vec4 values into a batch buffer,
// dst[luxel * styles + style] = src[luxel] (the cascade gather of several lightstyles reads their
// E_src interleaved, milestone 13). Bindings: 0 vec4 src[], 1 vec4 dst[].

#include <baker/kernels/KernelInterface.h>

#include <cstddef>
#include <cstdint>

namespace hlradc::baker {

/// Local workgroup size of style_interleave.comp.
inline constexpr std::uint32_t kInterleaveWorkgroupSize = 64;

/// Push constants of style_interleave.comp; std430 layout, 16 bytes.
struct InterleavePushConstants {
    std::uint32_t luxel_offset{0};  ///< First luxel of this dispatch.
    std::uint32_t luxel_count{0};   ///< Luxels in this dispatch.
    std::uint32_t styles{1};        ///< Lightstyles in the batch.
    std::uint32_t style{0};         ///< This style's slot.
};
static_assert(sizeof(InterleavePushConstants) == 16);

inline constexpr KernelInterface kInterleaveKernel{"style_interleave", 2, sizeof(InterleavePushConstants), kInterleaveWorkgroupSize};

}  // namespace hlradc::baker
