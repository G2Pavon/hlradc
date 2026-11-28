#pragma once

// direct_lighting.comp: one invocation per luxel; point, spot and directional lights and texture
// lights (next-event estimation, scene/EmitterSampling.h) with software-BVH shadow rays, plus the flat
// ambient.
// Bindings: 0 BVH nodes, 1 BVH triangles, 2 GpuLuxel[], 3 GpuLight[], 4 vec4 irradiance[] (output),
// 5 GpuEmitter[], 6 GpuPoint[] (polygon vertices), 7 GpuPoint[] (visibility points),
// 8 GpuShadingNormal[] (vec4 per luxel: receiver cosines), 9 uint[] (each luxel's texture-light
// candidate set), 10 uint[] (set offsets), 11 uint[] (set members: emitter indices, ascending;
// scene/CandidateSets.h, resolve_emitter_candidates), 12 uint[] (each luxel's light candidate
// set), 13 uint[] (light set offsets), 14 uint[] (light set members: ascending light indices;
// resolve_light_candidates, M14 phase 3).
// Specialization constant kDirectProfileConstantId: scene::PhotometricProfile.

#include <baker/DirectLightingConstants.h>
#include <baker/kernels/KernelInterface.h>

#include <cstddef>
#include <cstdint>

namespace hlradc::baker {

/// Local workgroup size of direct_lighting.comp (layout(local_size_x = 64)).
inline constexpr std::uint32_t kDirectWorkgroupSize = 64;

/// Push constants of direct_lighting.comp; std430 layout, 48 bytes.
struct DirectPushConstants {
    std::uint32_t luxel_offset{0};  ///< First luxel of this dispatch.
    std::uint32_t luxel_count{0};   ///< Luxels in this dispatch.
    std::uint32_t light_count{0};   ///< Real lights (0: only the ambient baseline).
    std::uint32_t node_count{0};    ///< Real BVH nodes (0: nothing casts shadows).
    float ambient[4]{0.0f, 0.0f, 0.0f, 0.0f};  ///< rgb: flat baseline added to every luxel; w unused.
    std::uint32_t emitter_count{0};  ///< Real emitters (texture lights).
    std::uint32_t reserved0{0};
    std::uint32_t reserved1{0};
    std::uint32_t reserved2{0};
};
static_assert(sizeof(DirectPushConstants) == 48);
static_assert(offsetof(DirectPushConstants, luxel_offset) == 0);
static_assert(offsetof(DirectPushConstants, luxel_count) == 4);
static_assert(offsetof(DirectPushConstants, light_count) == 8);
static_assert(offsetof(DirectPushConstants, node_count) == 12);
static_assert(offsetof(DirectPushConstants, ambient) == 16);  // a vec4: 16-aligned
static_assert(offsetof(DirectPushConstants, emitter_count) == 32);

inline constexpr KernelInterface kDirectKernel{"direct_lighting", 15, sizeof(DirectPushConstants), kDirectWorkgroupSize};

}  // namespace hlradc::baker
