#pragma once

// dense_gather.comp: the dense stratified hemisphere gather (the ground
// truth of the accuracy studies), one invocation per (sample, z row).

#include <baker/kernels/KernelInterface.h>

#include <cstddef>
#include <cstdint>

namespace hlradc::baker {

/// Local workgroup size of dense_gather.comp.
inline constexpr std::uint32_t kDenseGatherWorkgroupSize = 64;

/// Storage buffers dense_gather.comp binds (BVH nodes and triangles, occluder faces, faces,
/// source irradiance, charts, samples, directions, rows, per-sample shading normals).
inline constexpr std::uint32_t kReferenceBindingCount = 10;

/// Push constants of dense_gather.comp; std430 layout, 48 bytes.
struct DenseGatherPushConstants {
    std::uint32_t sample_first{0};
    std::uint32_t sample_count{0};
    std::uint32_t phi_bins{0};
    std::uint32_t z_bins{0};
    std::uint32_t node_count{0};
    std::uint32_t face_count{0};
    std::uint32_t occluder_face_count{0};
    std::uint32_t luxel_count{0};
    float sky_radiance[4]{0.0f, 0.0f, 0.0f, 0.0f};
};
static_assert(sizeof(DenseGatherPushConstants) == 48);
static_assert(offsetof(DenseGatherPushConstants, sky_radiance) == 32);

inline constexpr KernelInterface kDenseGatherKernel{"dense_gather", kReferenceBindingCount, sizeof(DenseGatherPushConstants),
                                                   kDenseGatherWorkgroupSize};

}  // namespace hlradc::baker
