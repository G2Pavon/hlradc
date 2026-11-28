#pragma once

// The cascade's shading record (milestone 25, step C2; sections 4.4 and 9.3): what a
// cascade segment's hit needs to be shaded, in 32 bits, so that a replayed segment is a gather of four source
// luxels instead of a rebuilt ray, a triangle test and a lattice mapping. Every path that shades a cascade
// hit (the record pass, replays and an uncached level's own trace, CPU twin alike) shades THROUGH the record,
// so cached, replayed and uncached bakes stay bit for bit equal and the output never depends on the cache.
//
//     bits  0-21  the luxel index (scene luxels) of the hit's bilinear cell's first corner (i0, j0)
//     bits 22-26  the weight along the face's s axis, in 31 steps (fx = q / 31)
//     bits 27-31  the weight along its t axis
//
// Two codes: kShadingRecordMiss (= kNoHit: no hit) and kShadingRecordBlack (a hit that reflects nothing: the
// back of a face, a face without a lightmap, an unknown face). A cell's first corner never has an index that
// makes a valid record equal a code: indices below kShadingLuxelLimit only (shading_records_fit).
// The dense gather (dense_gather, dense_gather.comp) does not quantise: it is the truth.

#include <math/vec.h>
#include <scene/BakeScene.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace hlradc::cascade {

inline constexpr std::uint32_t kShadingRecordMiss = 0xFFFFFFFFu;
inline constexpr std::uint32_t kShadingRecordBlack = 0xFFFFFFFEu;
inline constexpr std::uint32_t kShadingLuxelBits = 22;
inline constexpr std::uint32_t kShadingLuxelMask = (1u << kShadingLuxelBits) - 1u;
inline constexpr std::uint32_t kShadingWeightBits = 5;
inline constexpr std::uint32_t kShadingWeightSteps = (1u << kShadingWeightBits) - 1u;  // 31
/// Luxel indices must stay below this: 0x3FFFFE and 0x3FFFFF are the codes' low bits.
inline constexpr std::uint32_t kShadingLuxelLimit = kShadingLuxelMask - 1u;
/// 1 / 31 as a float, by its bits (GLSL: uintBitsToFloat of the same word): q * it is exact for q = 0 and 31.
inline constexpr std::uint32_t kShadingWeightStepBits = 0x3D042108u;

/// Whether a scene's luxels can be addressed by shading records (the cache is off otherwise; the output is the
/// same, every gather traces).
[[nodiscard]] constexpr bool shading_records_fit(std::size_t luxels) noexcept { return luxels <= kShadingLuxelLimit; }

/// The baker finds a record's cell from a table per luxel: its face and its column and row in the face
/// (VkBaker: binding 17, face in bits 0-16, column 17-21, row 22-26).
inline constexpr std::uint32_t kShadingCellFaceBits = 17;
inline constexpr std::uint32_t kShadingCellAxisBits = 5;  ///< A column or a row.
inline constexpr std::int32_t kShadingCellMaxExtent = 1 << kShadingCellAxisBits;  ///< Columns or rows of a face: 32.

/// Whether `scene` is shaded through records when BakeSettings::shading_records is on: its luxels fit a record
/// (shading_records_fit), it has fewer than 2^kShadingCellFaceBits faces, and no lightmapped face is wider or taller
/// than kShadingCellMaxExtent luxels (offline audit copies only: the format's faces have at most 18). Otherwise every
/// hit is shaded by the exact bilinear read.
[[nodiscard]] bool shading_records_fit(const scene::BakeScene& scene) noexcept;

/// A weight in [0, 1] as one of 31 steps: floor(f * 31 + 0.5), clamped (GLSL's round() is free to break ties
/// either way; this is not).
[[nodiscard]] inline std::uint32_t quantise_shading_weight(float f) noexcept {
    const float scaled = f * static_cast<float>(kShadingWeightSteps);
    const float rounded = std::floor(scaled + 0.5f);
    return rounded <= 0.0f ? 0u : rounded >= static_cast<float>(kShadingWeightSteps) ? kShadingWeightSteps : static_cast<std::uint32_t>(rounded);
}

/// The weight a step stands for.
[[nodiscard]] inline float shading_weight(std::uint32_t q) noexcept {
    return static_cast<float>(q) * std::bit_cast<float>(kShadingWeightStepBits);
}

/// The record of a hit of BVH source triangle `occluder` at `point`, seen along `direction` (hit_radiance's
/// cases: black on a back side, a face without a lightmap or an unknown face).
[[nodiscard]] std::uint32_t shading_record(const scene::BakeScene& scene, std::uint32_t occluder, const math::Vec3& point,
                                           const math::Vec3& direction) noexcept;

/// The radiance a record's hit sends back: albedo / pi times the bilinear blend of its cell's four source
/// luxels with the record's weights (sample_lightmap's order). Zero for the black code; the miss code is the
/// caller's (no hit: sky or transmittance).
[[nodiscard]] math::Vec3 shade_record(const scene::BakeScene& scene, std::span<const math::Vec3> source_irradiance,
                                      std::uint32_t record) noexcept;

}  // namespace hlradc::cascade
