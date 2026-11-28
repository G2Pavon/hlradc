#pragma once

// The optional baked ambient occlusion's kernels (milestone 30; cascade/AmbientOcclusion.h, cascade/AoTwins.h).
//  * ao_near.comp (-ao low): cascade.comp's bindings, push constants and MERGE specialization variants
//    (cascade_merge_variant), on level 0 only: per cell vec4(clear, total, 0, 0) at binding 11
//    (cascade::cell_near_sums). One invocation per cell.
//  * ao_gather.comp (-ao high): bindings 0 BVH nodes, 1 BVH triangles, 2 points (GpuAoPoint), 3 directions
//    (vec4, local), 4 counts (uint, clear and counted per point; zeroed by the host). One invocation per
//    (point, ray), a point's rays in consecutive lanes, atomic integer adds (cascade::ao_point_counts).
//  * ao_dirt.comp (-ao dirt, milestone 31): ao_gather.comp's bindings and push constants; per point (one per luxel)
//    the sum of its rays' quantised nearest-hit distances and the rays counted (cascade::ao_dirt_point_sums).
//  * ao_compose.comp (-ao low | high): compose.comp's bindings and push constants plus binding 4, vec4 (F, V, 0, 0)
//    per sample (cascade::compose_with_ao).

#include <baker/kernels/CascadeKernel.h>
#include <baker/kernels/ComposeKernel.h>
#include <baker/kernels/KernelInterface.h>

#include <cstddef>
#include <cstdint>

namespace hlradc::baker {

inline constexpr KernelInterface kAoNearKernel{"ao_near", kCascadeBindingCount, sizeof(CascadePushConstants), kCascadeWorkgroupSize};

/// Local workgroup size of ao_gather.comp.
inline constexpr std::uint32_t kAoGatherWorkgroupSize = 64;

/// One point of ao_gather.comp (cascade::AoPoint); std430, 64 bytes: the rays are
/// tangent * d.x + bitangent * d.y + normal * d.z, counted when their dot with the face normal (the w
/// components) is positive, traced from `origin` to `distance`.
struct GpuAoPoint {
    float origin[3];
    float distance;
    float tangent[3];
    float face_normal_x;
    float bitangent[3];
    float face_normal_y;
    float normal[3];
    float face_normal_z;
};
static_assert(sizeof(GpuAoPoint) == 64);
static_assert(alignof(GpuAoPoint) == 4);
static_assert(offsetof(GpuAoPoint, distance) == 12);
static_assert(offsetof(GpuAoPoint, tangent) == 16);
static_assert(offsetof(GpuAoPoint, face_normal_x) == 28);
static_assert(offsetof(GpuAoPoint, bitangent) == 32);
static_assert(offsetof(GpuAoPoint, face_normal_y) == 44);
static_assert(offsetof(GpuAoPoint, normal) == 48);
static_assert(offsetof(GpuAoPoint, face_normal_z) == 60);

/// Push constants of ao_gather.comp; std430, 16 bytes.
struct AoGatherPushConstants {
    std::uint32_t point_offset{0};  ///< First point of this dispatch.
    std::uint32_t point_count{0};   ///< Points in this dispatch.
    std::uint32_t rays{0};          ///< Rays per point (the directions table's size).
    std::uint32_t node_count{0};    ///< Real BVH nodes (0: nothing to hit).
};
static_assert(sizeof(AoGatherPushConstants) == 16);
static_assert(offsetof(AoGatherPushConstants, node_count) == 12);

inline constexpr KernelInterface kAoGatherKernel{"ao_gather", 5, sizeof(AoGatherPushConstants), kAoGatherWorkgroupSize};

inline constexpr KernelInterface kAoDirtKernel{"ao_dirt", 5, sizeof(AoGatherPushConstants), kAoGatherWorkgroupSize};

inline constexpr KernelInterface kAoComposeKernel{"ao_compose", 5, sizeof(ComposePushConstants), kComposeWorkgroupSize};

}  // namespace hlradc::baker
