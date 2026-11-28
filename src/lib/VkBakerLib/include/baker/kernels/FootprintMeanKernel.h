#pragma once

// footprint_mean.comp: one invocation per footprint luxel; the port of scene::average_footprints.
// Bindings: 0 uvec4 footprint[] (scene::pack_footprint), 1 vec4 values[] (read-write).

#include <baker/kernels/KernelInterface.h>

#include <cstdint>

namespace hlradc::baker {

/// Local workgroup size of footprint_mean.comp (one invocation per footprint luxel).
inline constexpr std::uint32_t kFootprintMeanWorkgroupSize = 64;

/// Push constants of footprint_mean.comp; std430 layout, 16 bytes.
struct FootprintMeanPushConstants {
    std::uint32_t footprint_count{0};  ///< Footprint luxels (uvec4 entries).
    std::uint32_t sample_base{0};      ///< Added to every first_sample (0 for scene::SampleScene).
    std::uint32_t value_count{0};      ///< Values entries (luxels and sub-samples).
    std::uint32_t reserved{0};
};
static_assert(sizeof(FootprintMeanPushConstants) == 16);

inline constexpr KernelInterface kFootprintMeanKernel{"footprint_mean", 2, sizeof(FootprintMeanPushConstants), kFootprintMeanWorkgroupSize};

}  // namespace hlradc::baker
