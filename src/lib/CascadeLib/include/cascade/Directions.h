#pragma once

#include <cascade/CascadeParams.h>

#include <scene/ChartFrame.h>

#include <math/vec.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace hlradc::cascade {

// Hemisphere directions (plan section 5).
//
// A direction in a chart's frame (T, B = N x T, N) is (phi, z) with z = cos(theta) in [0, 1]:
// uniform in z means uniform in solid angle (Lambert's cylindrical equal-area projection). Level n
// splits phi into bins_phi_at(n) and z into bins_z_at(n) equal steps, so every bin has the same
// solid angle 2 pi / bins_at(n), and the 2 x 2 children of a bin tile it exactly: merging a bin's
// children is a plain mean.
//
// Bins are numbered in nested (quadtree) order: index_{n+1} = 4 * index_n + (x + 2 y) for the
// child at (2a + x, 2b + y), and level-0 bin (a, b) is index b * 8 + a. Siblings are therefore
// adjacent, which keeps pre-averaging and GPU reductions local.

/// Azimuth index `a` and elevation index `b` (b = 0 at the horizon) of a bin.
struct BinCoords {
    std::uint32_t a{0};
    std::uint32_t b{0};
    [[nodiscard]] friend constexpr bool operator==(const BinCoords&, const BinCoords&) noexcept = default;
};

[[nodiscard]] BinCoords bin_coords(std::uint32_t level, std::uint32_t index) noexcept;
[[nodiscard]] std::uint32_t bin_index(std::uint32_t level, BinCoords coords) noexcept;

/// Unit direction in the chart frame at fractional bin coordinates (a + fa, b + fb), fa, fb in [0, 1].
[[nodiscard]] math::Vec3 local_direction(std::uint32_t level, BinCoords coords, float fa, float fb) noexcept;

/// Projected solid angle of a bin: the integral of cos(theta) over it, dphi * (z1^2 - z0^2) / 2.
/// The 16 level-0 bins sum to pi.
[[nodiscard]] double projected_solid_angle(std::uint32_t level, BinCoords coords) noexcept;

/// The level-0 bin's weight for a receiver shaded with unit normal `n` (chart-local, n.z > 0: a Phong
/// shading normal, scene/builder/ShadingNormals.h): the integral of max(0, n . w) over the bin's
/// directions w, which stay in the geometric hemisphere (z >= 0), as for direct light. Exact in z
/// (the clamp max(0, .) solved per azimuth), midpoint rule over 64 azimuth steps; for n = (0, 0, 1)
/// it is projected_solid_angle(0, coords) to rounding. Over the 16 bins it sums to
/// pi (1 + n.z) / 2 (the tilted plane's view of the hemisphere).
[[nodiscard]] double shaded_projected_solid_angle(BinCoords coords, const math::Vec3& n) noexcept;

/// Azimuth steps of shaded_projected_solid_angle's midpoint rule, per bin.
inline constexpr std::uint32_t kShadedAzimuthSteps = 64;

/// What shaded_projected_solid_angle computes that does not depend on the normal: the cosine and
/// sine of every azimuth step of the level-0 bins (index a * kShadedAzimuthSteps + k) and the
/// elevation integral at every level-0 z boundary j / bins_z_at(0). Build once, read by
/// shaded_level0_weights.
struct ShadedWeightTable {
    std::vector<double> cos_phi;
    std::vector<double> sin_phi;
    std::vector<double> r_integral;  ///< bins_z_at(0) + 1 boundaries
};
[[nodiscard]] ShadedWeightTable shaded_weight_table();

/// The 16 level-0 weights about `n`, in bin order: static_cast<float>(shaded_projected_solid_angle(
/// bin_coords(0, b), n)), BIT FOR BIT (the same operations on the same doubles; only the terms that
/// do not depend on n come from `table`), at a fraction of the cost (milestone 11, phase 3).
[[nodiscard]] std::array<float, 16> shaded_level0_weights(const ShadedWeightTable& table, const math::Vec3& n) noexcept;

/// Every direction the cascades use, in chart-local coordinates, plus the level-0 weights. Built
/// once on the CPU so that every consumer (CPU reference, GPU kernels) uses the very same floats:
/// no trigonometry happens at trace time.
struct DirectionTable {
    std::uint32_t levels{0};
    std::uint32_t sub_rays{1};                ///< m: m x m sub-rays per bin.
    /// Bin centre directions: entry center_offset(n) + bin.
    std::vector<math::Vec3> center;
    /// Sub-ray directions (sub-cell centres): entry level_offset[n] + bin * m^2 + s, s = row * m + column.
    std::vector<std::uint32_t> level_offset;
    std::vector<math::Vec3> direction;
    std::vector<float> weight;                ///< Projected solid angle of each level-0 bin (kBaseBins).
    /// Per bin (indexed like `center`), on levels >= 1: its share of its parent's projected solid
    /// angle, so the 4 children of a bin sum to 1. Merging children with these weights carries
    /// cosine-weighted cone averages down the hierarchy, which is exact for the Lambertian
    /// irradiance integral (a plain mean would apply the cosine only at level-0 resolution).
    /// Level-0 entries are unused (0).
    std::vector<float> cosine_share;
    /// Jittered copies (CascadeParams::jitter_patterns = K; empty when 0). Copy k of the bin centres:
    /// entries k * center.size() + center_offset(n) + bin, each a fixed point inside its bin
    /// (jitter_offset, uniform in solid angle like the bins); of the sub-rays: k * direction.size() +
    /// level_offset[n] + bin * m^2 + s, a point inside its sub-cell. Weights and shares are the bins'.
    std::uint32_t patterns{0};
    std::vector<math::Vec3> jittered_center;
    std::vector<math::Vec3> jittered_direction;

    /// First bin of `level` in `center`: 16 * (4^level - 1) / 3.
    [[nodiscard]] static constexpr std::uint32_t center_offset(std::uint32_t level) noexcept {
        return kBaseBins * ((1u << (2u * level)) - 1u) / 3u;
    }
    [[nodiscard]] const math::Vec3& center_at(std::uint32_t level, std::uint32_t bin) const noexcept {
        return center[center_offset(level) + bin];
    }
    [[nodiscard]] const math::Vec3& at(std::uint32_t level, std::uint32_t bin, std::uint32_t sub) const noexcept {
        return direction[level_offset[level] + bin * sub_rays * sub_rays + sub];
    }
    /// The centre of `bin` on `level` a probe of pattern `pattern` uses (kNoPattern or no patterns:
    /// the plain centre).
    [[nodiscard]] const math::Vec3& center_at(std::uint32_t level, std::uint32_t bin, std::uint32_t pattern) const noexcept {
        return pattern < patterns ? jittered_center[pattern * center.size() + center_offset(level) + bin] : center_at(level, bin);
    }
    [[nodiscard]] const math::Vec3& at(std::uint32_t level, std::uint32_t bin, std::uint32_t sub, std::uint32_t pattern) const noexcept {
        return pattern < patterns ? jittered_direction[pattern * direction.size() + level_offset[level] + bin * sub_rays * sub_rays + sub]
                                  : at(level, bin, sub);
    }
};

/// No jitter pattern (DirectionTable::center_at's plain path).
inline constexpr std::uint32_t kNoPattern = 0xFFFFFFFFu;

/// A 32-bit integer hash (lowbias32): the same unsigned arithmetic in cascade_trace.glsl's
/// jitter_hash, so CPU and GPU pick the same patterns.
[[nodiscard]] constexpr std::uint32_t jitter_hash(std::uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

/// The jittered copy the directions offset from a probe use: `level` is the probe's level and
/// `probe` its level-LOCAL index. A level-n segment ending at upper probe q takes q's pattern
/// (level n + 1) for its end direction, and q's own segments start from that same point with
/// q's pattern, so merged paths stay continuous. kNoPattern when `patterns` is 0.
[[nodiscard]] constexpr std::uint32_t jitter_pattern(std::uint32_t level, std::uint32_t probe, std::uint32_t patterns) noexcept {
    return patterns == 0 ? kNoPattern : jitter_hash(probe * 0x9E3779B1u + level * 0x85EBCA77u + 0x27D4EB2Fu) % patterns;
}

/// 4x4 Bayer ordered threshold in 0..15 for grid coordinates (u, v): pushes pattern correlation
/// into high spatial frequencies where bilinear probe interpolation filters it cleanly.
[[nodiscard]] constexpr std::uint32_t bayer4x4(std::int32_t u, std::int32_t v) noexcept {
    constexpr std::uint32_t kTable[16] = {
        0u,  8u,  2u,  10u,
        12u, 4u,  14u, 6u,
        3u,  11u, 1u,  9u,
        15u, 7u,  13u, 5u,
    };
    return kTable[((static_cast<std::uint32_t>(v) & 3u) << 2u) | (static_cast<std::uint32_t>(u) & 3u)];
}

/// Spatial jitter pattern of a probe at (chart, level, block_u, block_v) when patterns > 0.
/// For patterns == 16 (the default), uses Bayer 4x4 ordering XORed with a per-(chart, level) mask so
/// every 2x2 bilinear stencil covers all 4 quadrants of each directional bin and every 4x4 tile covers
/// all 16 strata; other pattern counts fall back to jitter_pattern().
[[nodiscard]] constexpr std::uint32_t spatial_jitter_pattern(std::uint32_t chart, std::uint32_t level,
                                                             std::int32_t block_u, std::int32_t block_v,
                                                             std::uint32_t probe, std::uint32_t patterns) noexcept {
    if (patterns == 0) return kNoPattern;
    if (patterns == 16) {
        const std::uint32_t mask = jitter_hash(chart * 0x9E3779B1u ^ (level * 0x85EBCA77u + 0x27D4EB2Fu)) & 15u;
        return (bayer4x4(block_u, block_v) ^ mask) & 15u;
    }
    return jitter_pattern(level, probe, patterns);
}

/// The jittered copy of a level-0 cell that traces to infinity on its own (milestone 19 C2,
/// CascadeLayout::corner_key): from a key of its position, not its index, so it does not depend
/// on how cells are numbered (a face's texture rotated by 90 degrees renumbers its sub-sample probes).
[[nodiscard]] constexpr std::uint32_t corner_pattern(std::uint32_t key, std::uint32_t patterns) noexcept {
    return patterns == 0 ? kNoPattern : jitter_hash(key) % patterns;
}

/// The key of a hybrid corner probe (CascadeParams::corner_hybrid, milestone 21): a hash of its chart
/// and its position to 1/64 unit, rounded in float as cascade_trace.glsl's hybrid_corner_key does (x * 64 is
/// exact, so the GPU's result is the same with or without a fused multiply-add). The GPU computes it
/// from GpuProbe::position, leaving the cell's links in GpuProbe::upper.
[[nodiscard]] inline std::uint32_t hybrid_corner_key(const math::Vec3& p, std::uint32_t chart) noexcept {
    const auto q = [](float v) { return static_cast<std::uint32_t>(static_cast<std::int32_t>(std::floor(v * 64.0f + 0.5f))); };
    return jitter_hash(q(p.x) * 0x9E3779B1u ^ jitter_hash(q(p.y) * 0x85EBCA77u ^ jitter_hash(q(p.z) ^ chart * 0xC2B2AE35u)));
}

/// Directions for levels [0, levels) with m x m sub-rays per bin (sub-cell centres), plus `patterns`
/// jittered copies (CascadeParams::jitter_patterns).
[[nodiscard]] DirectionTable build_direction_table(std::uint32_t levels, std::uint32_t sub_rays, std::uint32_t patterns = 0);

/// The orthonormal frame directions are expressed in: tangent, bitangent = normal x tangent, normal.
struct TangentFrame {
    math::Vec3 tangent{1.0f, 0.0f, 0.0f};
    math::Vec3 bitangent{0.0f, 1.0f, 0.0f};
    math::Vec3 normal{0.0f, 0.0f, 1.0f};

    [[nodiscard]] constexpr math::Vec3 to_world(const math::Vec3& local) const noexcept {
        return tangent * local.x + bitangent * local.y + normal * local.z;
    }
};

[[nodiscard]] TangentFrame frame_of(const scene::ChartFrame& chart) noexcept;

}  // namespace hlradc::cascade
