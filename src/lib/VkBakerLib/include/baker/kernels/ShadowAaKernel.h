#pragma once

// Box-integrated direct light at shadow kinks (shadow anti-aliasing):
//   shadow_kinks.comp flags the luxels whose direct light has a kink (second difference) on their
//   face; shadow_aa.comp re-evaluates each flagged luxel as the mean over a 3 x 3 grid of points
//   in a box `width` luxels wide around it (the points reachable from the luxel), with the direct
//   shading of direct_lighting.comp (include/direct_shading.glsl).
// shadow_kinks bindings: 0 GpuFace[], 1 uint eligible[], 2 vec4 irradiance[], 3 uint flagged[], 4 GpuLuxel[],
// 5 uint footprint_of[] (baker/ShadowAaFolds.h: footprint luxels read as their sub-samples' mean).
// shadow_aa bindings: 0-14 as direct_lighting.comp (4 read-write), 15 uvec4 entries[] (luxel,
// chart, fold or kNoShadowAaFold, 0), 16 vec4 chart_steps[] (step_u, step_v per chart), 17 GpuShadowAaFold[]
// (baker/ShadowAaFolds.h: points past a fold continue onto the neighbour face, milestone 16), 18 uint
// footprint_of[] (an invalid footprint luxel is evaluated from its first sub-sample), 19 vec4 area_points[]
// (per entry its kShadowAaBoxPoints points: direct light, 1 if the point counts else 0; ShadowAaMode::Points writes,
// ShadowAaMode::Sum reads, ShadowAaMode::Whole binds a placeholder). Specialization constants kDirectProfileConstantId
// as the direct kernel and kShadowAaModeConstantId (ShadowAaMode; pipelines indexed by shadow_aa_variant).

#include <baker/kernels/DirectKernel.h>
#include <baker/kernels/KernelInterface.h>

#include <cstddef>
#include <cstdint>

namespace hlradc::baker {

inline constexpr std::uint32_t kKinksWorkgroupSize = 64;
inline constexpr std::uint32_t kShadowAaWorkgroupSize = 64;

/// Push constants of shadow_kinks.comp; std430, 32 bytes.
struct KinksPushConstants {
    std::uint32_t luxel_offset{0};  ///< First luxel of this dispatch.
    std::uint32_t luxel_count{0};   ///< Luxels in this dispatch.
    float scale{256.0f};            ///< The output curve, continuous: byte = scale * L'^exponent (<= 255).
    float exponent{0.55f};
    float threshold{2.0f};          ///< Second difference, in output levels (2c - a - b >= 2 threshold).
    float shoulder_knee{0.0f};      ///< Optional C1 highlight compression knee in (0, 1); 0 disables.
    std::uint32_t reserved[2]{0, 0};
};
static_assert(sizeof(KinksPushConstants) == 32);

/// Push constants of shadow_aa.comp; std430, 48 bytes: the direct kernel's counts and ambient,
/// then the entry range and the box width.
struct ShadowAaPushConstants {
    std::uint32_t luxel_offset{0};  ///< Unused (the entries name the luxels).
    std::uint32_t luxel_count{0};   ///< Unused.
    std::uint32_t light_count{0};
    std::uint32_t node_count{0};
    float ambient[4]{0.0f, 0.0f, 0.0f, 0.0f};
    std::uint32_t emitter_count{0};
    std::uint32_t entry_offset{0};
    std::uint32_t entry_count{0};
    float width{1.5f};  ///< Box width in luxels.
};
static_assert(sizeof(ShadowAaPushConstants) == 48);
static_assert(offsetof(ShadowAaPushConstants, ambient) == 16);
static_assert(offsetof(ShadowAaPushConstants, emitter_count) == 32);
static_assert(offsetof(ShadowAaPushConstants, width) == 44);

/// Points a flagged luxel evaluates (the 3 x 3 grid, its centre included).
inline constexpr std::uint32_t kShadowAaPoints = 9;
/// The points the anti-aliasing kernel traces (the centre is the direct pass's value).
inline constexpr std::uint32_t kShadowAaBoxPoints = kShadowAaPoints - 1;

/// shadow_aa.comp's SHADOW_AA_MODE (milestone 28 8.1(a)); the three give the same floats.
enum class ShadowAaMode : std::uint32_t {
    Whole = 0,   ///< One invocation per flagged luxel, its 8 box points in turn.
    Points = 1,  ///< One invocation per box point (8 neighbouring lanes are one luxel's points), into binding 19.
    Sum = 2,     ///< One invocation per flagged luxel, adding binding 19's points in Whole's order.
};
inline constexpr std::uint32_t kShadowAaModeConstantId = 1;
inline constexpr std::uint32_t kShadowAaModes = 3;
/// Pipeline index of a mode and photometric profile (the profile's index as in direct_lighting_variants).
[[nodiscard]] constexpr std::size_t shadow_aa_variant(ShadowAaMode mode, std::size_t profile) noexcept {
    return static_cast<std::size_t>(mode) * 2 + profile;
}

inline constexpr KernelInterface kKinksKernel{"shadow_kinks", 6, sizeof(KinksPushConstants), kKinksWorkgroupSize};
inline constexpr KernelInterface kShadowAaKernel{"shadow_aa", 20, sizeof(ShadowAaPushConstants), kShadowAaWorkgroupSize};

}  // namespace hlradc::baker
