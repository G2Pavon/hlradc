#pragma once

// std430 mirrors of the cascade data the GPU kernels read and write. Same rules and audit style as
// bvh/BvhTypes.h and scene/GpuTypes.h (see bvh/Std430Layout.h): a vec3 is 16-aligned but 12 bytes
// long, so the scalar after it sits at +12; every struct is alignas(16) and its size is its array
// stride. The GLSL twins (same member names, same order) are in
// src/lib/VkBakerLib/shaders/include/cascade_types.glsl, and the unit tests compare the compiled
// SPIR-V with these definitions.

#include <bvh/Std430Layout.h>

#include <math/vec.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace hlradc::cascade {

/// One chart: its frame and its interval schedule. 80 bytes.
///  * normal / tangent / bitangent: the frame chart-local directions are rotated by
///    (world = tangent * x + bitangent * y + normal * z); bitangent = cross(normal, tangent).
///  * top_level: the chart's top cascade level (traced to infinity).
///  * level0_front_only_zone: ChartIntervals::level0_front_only_zone (front-only zone of the chart's level-0 rays).
///  * boundary_lo / boundary_hi: t_0..t_3 and t_4, t_5 (ChartIntervals::boundary), unused slots 0.
struct alignas(16) GpuChart {
    math::Vec3 normal{0.0f, 0.0f, 1.0f};
    std::uint32_t top_level{0};
    math::Vec3 tangent{1.0f, 0.0f, 0.0f};
    float level0_front_only_zone{0.0f};
    math::Vec3 bitangent{0.0f, 1.0f, 0.0f};
    /// Jittered directions (milestone 18 H6): patterns | (direction-table levels << 8); 0 = off.
    /// The shader finds copy k of the bin centres at (k + 1) * centres and of the sub-rays at
    /// (k + 1) * sub-rays (cascade::pack_directions), counts it derives from the levels.
    std::uint32_t jitter{0};  ///< K | table levels << 8 | C2 corner copies << 16 (0 without jitter)
    std::array<float, 4> boundary_lo{};
    std::array<float, 4> boundary_hi{};
};

/// One probe of one level (ProbeLevel row). 48 bytes. `upper` holds level-LOCAL indices of the
/// level-(n + 1) probes it merges from (parent, u-neighbour, v-neighbour, diagonal), kNoProbe when
/// absent; the kernel adds that level's base. `upper_weight` are the renormalised weights. `chart`
/// carries kProbeTracesToInfinity on a level-0 cell of CascadeLayout::corner_kind (milestone 19 C2),
/// whose links are not read: `upper[0]` holds its CascadeLayout::corner_key instead; or
/// kProbeCornerHybrid on such a cell with CascadeLayout::corner_hybrid, whose links are kept.
struct alignas(16) GpuProbe {
    math::Vec3 position{};
    std::uint32_t chart{0};
    std::array<std::uint32_t, 4> upper{};
    std::array<float, 4> upper_weight{};
};

/// One direction-table entry. 16 bytes. In the bin-centre table, `weight` is the bin's projected
/// solid angle on level 0 and its cosine share of its parent on higher levels
/// (DirectionTable::weight / cosine_share); in the sub-ray table it is 0.
struct alignas(16) GpuDirection {
    math::Vec3 direction{};
    float weight{0.0f};
};

/// One traced interval (test / diagnostic output of cascade.comp). 32 bytes.
///  * radiance, transmittance: J and beta, as cascade::TracedSegment.
///  * hit_source: the (first sub-ray's) nearest hit, kNoHit on a miss: its BVH source index, or its shading record
///    under CASCADE_SHADING (one 32-bit field, two meanings; documented, not renamed: M36 step 7.6).
///  * hit_t: its ray parameter (0 on a miss).
///  * traced: 1 if this (probe, bin, link) slot was traced (an existing link, or link 0 on a
///    chart's top level), else 0 and everything else is 0.
struct alignas(16) GpuTracedSegment {
    math::Vec3 radiance{};
    float transmittance{0.0f};
    std::uint32_t hit_source{0};
    float hit_t{0.0f};
    std::uint32_t traced{0};
    std::uint32_t reserved{0};
};

/// One luxel of the dense gather (dense_gather.comp). 16 bytes: its ray origin
/// (LuxelSample::trace_origin(), the normal offset already applied) and its chart (for the frame).
struct alignas(16) GpuDenseSample {
    math::Vec3 origin{};
    std::uint32_t chart{0};
};

/// GpuTracedSegment::hit_source on a miss.
inline constexpr std::uint32_t kNoHit = 0xFFFFFFFFu;

/// GpuProbe::chart's bitfield: bits 0..23 hold the chart index (kProbeChartMask), bits 24..27 hold
/// the 4-bit spatial jitter pattern (when patterns == 16), bit 30 is kProbeCornerHybrid, bit 31 is
/// kProbeTracesToInfinity.
inline constexpr std::uint32_t kProbeChartMask = 0x00FFFFFFu;
inline constexpr std::uint32_t kProbePatternShift = 24u;
inline constexpr std::uint32_t kProbePatternMask = 0x0Fu;

/// GpuProbe::chart's flag of a level-0 cell that traces its bins to infinity although its chart
/// has upper levels (CascadeLayout::corner_kind; PROBE_TRACES_TO_INFINITY in cascade_constants.glsl).
inline constexpr std::uint32_t kProbeTracesToInfinity = 0x80000000u;
/// GpuProbe::chart's flag of a hybrid corner probe (CascadeLayout::corner_hybrid, milestone 21): its
/// links are kept, its pattern key is hybrid_corner_key(position, chart); PROBE_CORNER_HYBRID.
inline constexpr std::uint32_t kProbeCornerHybrid = 0x40000000u;

// ---------------------------------------------------------------------------
// Layout audit
// ---------------------------------------------------------------------------
namespace std430 = ::hlradc::bvh::std430;

static_assert(sizeof(math::Vec3) == 12 && alignof(math::Vec3) == 4);
static_assert(sizeof(std::array<float, 4>) == 16 && alignof(std::array<float, 4>) == 4);
static_assert(sizeof(std::array<std::uint32_t, 4>) == 16);

// GpuChart: vec3, uint, vec3, float, vec3, uint, vec4, vec4.
inline constexpr std::array<std430::MemberType, 8> kGpuChartKinds{std430::kVec3,   std430::kScalar, std430::kVec3,
                                                                  std430::kScalar, std430::kVec3,   std430::kScalar,
                                                                  std430::kVec4,   std430::kVec4};
inline constexpr auto kGpuChartLayout = std430::layout_of(kGpuChartKinds);
static_assert(std::is_same_v<decltype(GpuChart::top_level), std::uint32_t>);
static_assert(offsetof(GpuChart, normal) == 0 && kGpuChartLayout.offsets[0] == 0);
static_assert(offsetof(GpuChart, top_level) == 12 && kGpuChartLayout.offsets[1] == 12);
static_assert(offsetof(GpuChart, tangent) == 16 && kGpuChartLayout.offsets[2] == 16);
static_assert(offsetof(GpuChart, level0_front_only_zone) == 28 && kGpuChartLayout.offsets[3] == 28);
static_assert(offsetof(GpuChart, bitangent) == 32 && kGpuChartLayout.offsets[4] == 32);
static_assert(offsetof(GpuChart, jitter) == 44 && kGpuChartLayout.offsets[5] == 44);
static_assert(offsetof(GpuChart, boundary_lo) == 48 && kGpuChartLayout.offsets[6] == 48);
static_assert(offsetof(GpuChart, boundary_hi) == 64 && kGpuChartLayout.offsets[7] == 64);
static_assert(sizeof(GpuChart) == 80 && kGpuChartLayout.size == sizeof(GpuChart));
static_assert(alignof(GpuChart) == 16 && kGpuChartLayout.alignment == alignof(GpuChart));

// GpuProbe: vec3, uint, uvec4, vec4.
inline constexpr std::array<std430::MemberType, 4> kGpuProbeKinds{std430::kVec3, std430::kScalar, std430::kVec4,
                                                                  std430::kVec4};
inline constexpr auto kGpuProbeLayout = std430::layout_of(kGpuProbeKinds);
static_assert(std::is_same_v<decltype(GpuProbe::chart), std::uint32_t>);
static_assert(offsetof(GpuProbe, position) == 0 && kGpuProbeLayout.offsets[0] == 0);
static_assert(offsetof(GpuProbe, chart) == 12 && kGpuProbeLayout.offsets[1] == 12);
static_assert(offsetof(GpuProbe, upper) == 16 && kGpuProbeLayout.offsets[2] == 16);
static_assert(offsetof(GpuProbe, upper_weight) == 32 && kGpuProbeLayout.offsets[3] == 32);
static_assert(sizeof(GpuProbe) == 48 && kGpuProbeLayout.size == sizeof(GpuProbe));
static_assert(alignof(GpuProbe) == 16 && kGpuProbeLayout.alignment == alignof(GpuProbe));

// GpuDirection: vec3, float.
inline constexpr std::array<std430::MemberType, 2> kGpuDirectionKinds{std430::kVec3, std430::kScalar};
inline constexpr auto kGpuDirectionLayout = std430::layout_of(kGpuDirectionKinds);
static_assert(offsetof(GpuDirection, direction) == 0 && kGpuDirectionLayout.offsets[0] == 0);
static_assert(offsetof(GpuDirection, weight) == 12 && kGpuDirectionLayout.offsets[1] == 12);
static_assert(sizeof(GpuDirection) == 16 && kGpuDirectionLayout.size == sizeof(GpuDirection));
static_assert(alignof(GpuDirection) == 16 && kGpuDirectionLayout.alignment == alignof(GpuDirection));

// GpuTracedSegment: vec3, float, uint, float, uint, uint.
inline constexpr std::array<std430::MemberType, 6> kGpuTracedSegmentKinds{
    std430::kVec3, std430::kScalar, std430::kScalar, std430::kScalar, std430::kScalar, std430::kScalar};
inline constexpr auto kGpuTracedSegmentLayout = std430::layout_of(kGpuTracedSegmentKinds);
static_assert(offsetof(GpuTracedSegment, radiance) == 0 && kGpuTracedSegmentLayout.offsets[0] == 0);
static_assert(offsetof(GpuTracedSegment, transmittance) == 12 && kGpuTracedSegmentLayout.offsets[1] == 12);
static_assert(offsetof(GpuTracedSegment, hit_source) == 16 && kGpuTracedSegmentLayout.offsets[2] == 16);
static_assert(offsetof(GpuTracedSegment, hit_t) == 20 && kGpuTracedSegmentLayout.offsets[3] == 20);
static_assert(offsetof(GpuTracedSegment, traced) == 24 && kGpuTracedSegmentLayout.offsets[4] == 24);
static_assert(offsetof(GpuTracedSegment, reserved) == 28 && kGpuTracedSegmentLayout.offsets[5] == 28);
static_assert(sizeof(GpuTracedSegment) == 32 && kGpuTracedSegmentLayout.size == sizeof(GpuTracedSegment));
static_assert(alignof(GpuTracedSegment) == 16 && kGpuTracedSegmentLayout.alignment == alignof(GpuTracedSegment));

// GpuDenseSample: vec3, uint.
static_assert(offsetof(GpuDenseSample, origin) == 0 && offsetof(GpuDenseSample, chart) == 12);
static_assert(sizeof(GpuDenseSample) == 16 && alignof(GpuDenseSample) == 16);
static_assert(std::is_standard_layout_v<GpuDenseSample> && std::is_trivially_copyable_v<GpuDenseSample>);

static_assert(std::is_standard_layout_v<GpuChart> && std::is_trivially_copyable_v<GpuChart>);
static_assert(std::is_standard_layout_v<GpuProbe> && std::is_trivially_copyable_v<GpuProbe>);
static_assert(std::is_standard_layout_v<GpuDirection> && std::is_trivially_copyable_v<GpuDirection>);
static_assert(std::is_standard_layout_v<GpuTracedSegment> && std::is_trivially_copyable_v<GpuTracedSegment>);

}  // namespace hlradc::cascade
