#pragma once

// luxel_dilate.comp: one invocation per face; the port of scene::dilate_unsampled_luxels.
// Bindings: 0 GpuFace[], 1 GpuLuxel[] (flags), 2 vec4 values[] (read-write).

#include <baker/kernels/KernelInterface.h>

#include <cstdint>

namespace hlradc::baker {

/// Local workgroup size of luxel_dilate.comp (one invocation per face).
inline constexpr std::uint32_t kDilateWorkgroupSize = 64;

/// Push constants of luxel_dilate.comp; std430 layout, 16 bytes.
struct DilatePushConstants {
    std::uint32_t face_count{0};  ///< Real faces.
    std::uint32_t luxel_count{0};    ///< Real luxels (values entries).
    std::uint32_t reserved0{0};
    std::uint32_t reserved1{0};
};
static_assert(sizeof(DilatePushConstants) == 16);

inline constexpr KernelInterface kDilateKernel{"luxel_dilate", 3, sizeof(DilatePushConstants), kDilateWorkgroupSize};

}  // namespace hlradc::baker
