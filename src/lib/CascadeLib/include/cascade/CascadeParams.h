#pragma once

#include <cstdint>
#include <numbers>
#include <string>

namespace hlradc::cascade {

// Fixed structure of the surface radiance cascades (milestone 7, sections 4 to 6).

/// Level-0 hemisphere grid: 8 azimuth x 2 elevation bins = 16 directions (Split RC's 32 over the
/// full sphere). Every level refines each bin 2 x 2, so a level has 4x the bins of the one below
/// (branching factor K = 4).
inline constexpr std::uint32_t kBaseBinsPhi = 8;
inline constexpr std::uint32_t kBaseBinsZ = 2;
inline constexpr std::uint32_t kBaseBins = kBaseBinsPhi * kBaseBinsZ;
inline constexpr std::uint32_t kBranching = 4;

/// Hard cap on cascade levels (level 5 has 16,384 bins per probe).
inline constexpr std::uint32_t kMaxLevels = 6;

/// Most jittered direction patterns (CascadeParams::jitter_patterns; GpuChart::jitter packs it in 8 bits).
inline constexpr std::uint32_t kMaxJitterPatterns = 255;

/// Marks an absent probe link.
inline constexpr std::uint32_t kNoProbe = 0xFFFFFFFFu;
/// CascadeLayout::level0_weight_first of a probe without shaded weights (it takes DirectionTable::weight); the
/// same bits as kNoProbe.
inline constexpr std::uint32_t kFlatWeights = kNoProbe;

/// 1 / pi as a float: the Lambertian reflection factor (radiance = albedo / pi * irradiance).
/// The GLSL twin INV_PI (shaders/include/cascade_constants.glsl) is checked bit for bit.
inline constexpr float kInvPi = std::numbers::inv_pi_v<float>;

/// Hemisphere bins of a level: 16 * 4^level.
[[nodiscard]] constexpr std::uint32_t bins_at(std::uint32_t level) noexcept { return kBaseBins << (2u * level); }
/// Azimuth and elevation (z = cos theta) resolution of a level.
[[nodiscard]] constexpr std::uint32_t bins_phi_at(std::uint32_t level) noexcept { return kBaseBinsPhi << level; }
[[nodiscard]] constexpr std::uint32_t bins_z_at(std::uint32_t level) noexcept { return kBaseBinsZ << level; }

/// Which level-(n + 1) probes a probe merges from (plan section 8.1).
enum class MergeStencil : std::uint8_t {
    /// The 4 probes around the block centre, bilinear weights 9/16, 3/16, 3/16, 1/16: 4 traced
    /// segments per bin below the top level.
    Bilinear,
    /// The parent probe only, weight 1: 1 segment per bin (the "nearest fix"); paths stay
    /// continuous, spatial interpolation becomes piecewise constant per block.
    Nearest,
    /// The parent and the two neighbours on the child's sides, barycentric weights 1/2, 1/4, 1/4 of the
    /// triangle the block centre lies in (no diagonal link): 3 traced segments per bin below the top level.
    /// The default since milestone 25 (C3: 13 % fewer segments, the truth sample unchanged).
    Simplex,
};

/// Tunable parameters. Defaults: the milestone 7 study (plan section 10, 7F) for the schedule and the
/// links; milestone 18 (plan 10.17, user decision 2026-11-14) for max_levels 3, sub_rays 2 and
/// jitter_patterns 16 (6 / 1 / 0 before): about the same accuracy against the truth, the one-signed
/// outlier biases of coherent aliasing mostly gone, 4-18 % faster end to end.
struct CascadeParams {
    /// kappa: the level-0 interval ends at t0 = kappa * luxel spacing. 1.6 makes the angular
    /// footprint at the end of every interval equal to the probe spacing.
    float interval_scale{1.6f};
    /// l: interval ends grow by this factor per level (t_n = t0 * l^n).
    float length_scale{4.0f};
    /// N_max: no chart uses more levels than this (<= kMaxLevels). Milestone 18: 3 (was kMaxLevels).
    std::uint32_t max_levels{3};
    /// f_reach: a chart gets the fewest levels N with t_{N-1} >= f_reach * scene diagonal.
    float reach_fraction{0.25f};
    /// m: sub-rays per bin and axis on each chart's top level (m x m sub-rays at the sub-cell
    /// centres of each bin), 1 to 4. Lower levels trace one continuous segment per bin and link.
    /// Milestone 18: 2 (was 1).
    std::uint32_t sub_rays{2};
    /// Merge stencil.
    MergeStencil merge_stencil{MergeStencil::Simplex};
    /// Decorrelated directions (milestone 18 H6, plan 10.14 A1): 0 (the default) traces every bin
    /// through its centre (and the top level's sub-rays through their sub-cell centres), the same
    /// directions for every probe. K in [1, kMaxJitterPatterns]: K jittered copies of the direction
    /// table (each direction a fixed point inside its bin or sub-cell, DirectionTable), and every
    /// probe takes copy jitter_pattern(level, probe, K): neighbouring cells no longer hit or miss a
    /// small feature alike, so their errors are independent and the fit's band limit averages them.
    /// Milestone 18: 16 (was 0).
    std::uint32_t jitter_patterns{16};
    /// Milestone 19 C2 (decision Q4; the DEFAULT since plan 10.14, false: the gather before): the level-0 cells of footprint sub-samples (the
    /// corners of a face cut by geometry) trace their bins to infinity with the top level's m x m
    /// sub-rays, as the top level of a chart does, instead of merging the upper probes of their
    /// luxel's block, which stand further into the open and see light the corner cannot (M18 D2,
    /// plan 10.11 K2). CascadeLayout::corner_kind; their merged paths end there.
    bool corner_probes{true};
    /// C2's corner probes trace this many jittered copies of their m x m sub-rays per bin (1, 2, 4 or 8;
    /// at most jitter_patterns, rounded down to a power of two; 1 without jitter): a corner gathers
    /// the whole far field alone, and with 2 x 2 rays per bin its estimate is noisy (bright splashes
    /// at concave seams in dark rooms: milestone 19 plan 10.15). 2 since M19 plan 10.16; 1 since milestone
    /// 21 phase 2 (user decision): with corner_hybrid the copies change nothing measurable.
    std::uint32_t corner_ray_copies{1};
    /// Milestone 21 phase 2 (section 4): with corner_probes, the corner probes
    /// trace their own m x m sub-rays (x corner_ray_copies) over level 0's interval only, [0, t0]: the
    /// near field, where an adjacent wall occludes the corner and the upper probes standing further
    /// into the open do not see it; beyond it they merge their upper probes like any level-0 cell,
    /// along the plain level-0 segments. Per bin: J + beta x sum_k w_k (segment k hits ? its radiance
    /// : the upper output), J the near rays' radiance and beta their escaped share. The far field,
    /// whose lone 2 x 2 x copies gather made the corners' noise (milestone 21 diagnosis D1), is then
    /// shared with the neighbouring cells. CascadeLayout::corner_hybrid; the default since milestone 21
    /// phase 2 (user decision: joint speckle gone, R +0.01-0.05 byte against C2 alone).
    bool corner_hybrid{true};
    /// Milestone 23, B2: with corner_hybrid, a corner probe that has NO upper link traces to infinity on
    /// its own (as with corner_hybrid off) instead of the hybrid gather, whose far field is its links':
    /// without a link it would receive its near field only (a face whose every lattice point is invalid
    /// has sub-sample probes but no upper probe). The default; false: the hybrid gather for every corner
    /// cell (milestone 21's behaviour, kept for measurements).
    bool linkless_corner_far_field{true};
    /// Milestone 23: a chart narrower than a block of its top level (fewer than 2^top valid lattice
    /// cells along its shorter side) takes fewer levels, down to two: its top-level probes would stand
    /// on blocks larger than the chart, far from its cells (narrow strips' far field was the largest
    /// gather outlier left; plan section 9.2). The default; false: the reach alone decides.
    bool narrow_chart_cap{true};

    [[nodiscard]] friend constexpr bool operator==(const CascadeParams&, const CascadeParams&) noexcept = default;
};

/// Why `params` is unusable, or an empty string if it is fine.
[[nodiscard]] std::string validate(const CascadeParams& params);

}  // namespace hlradc::cascade
