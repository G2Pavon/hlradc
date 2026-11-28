#pragma once

#include <scene/LuxelSample.h>
#include <scene/SceneFace.h>

#include <math/vec.h>

#include <cstddef>
#include <span>

namespace hlradc::scene {

// Reconstruction of unsampled luxels (not LuxelSample::is_sampled(): invalid, and not valued by their
// footprint) by dilation: sampled luxels are never changed; every other luxel takes the weighted mean of
// its already-known neighbours in its face's luxel rectangle, ring by ring outward from the sampled ones. Not a blur and not a
// nudge: valid samples keep their exact values, and nothing is traced from a moved point. The
// values exist only so the engine's bilinear filter, which reads one luxel past every visible
// edge, never blends in a sample taken inside a wall (milestone 10, phase 1).
//
// The algorithm (shaders/luxel_dilate.comp is a line-by-line port, one invocation per face):
//  * Per face with a lightmap: `known` starts as the sampled luxels of its width x height rectangle
//    (row-major, s fastest, from first_luxel). A face without any sampled luxel is left as it is.
//  * Sweep until nothing changes: for every luxel not yet known, in row-major order, sum
//    w * value over its 8 neighbours inside the rectangle that were known BEFORE this sweep, in the
//    order (-1,-1) (0,-1) (1,-1) (-1,0) (1,0) (-1,1) (0,1) (1,1) (dx, dy), with
//    w = kDilationOrthogonalWeight for the 4 edge neighbours and kDilationDiagonalWeight for the
//    corners; if any, the luxel becomes sum / (sum of w) and is known from the next sweep on.
//    Writing in place is safe: a luxel written in this sweep is not read until the next one.
// A face has at most 18 x 18 luxels, so at most 17 sweeps fill it.

/// Weight of an edge-adjacent (4-neighbourhood) known luxel.
inline constexpr float kDilationOrthogonalWeight = 1.0f;
/// Weight of a corner-adjacent known luxel.
inline constexpr float kDilationDiagonalWeight = 0.5f;

/// Dilates `values` (index-aligned with `luxels`) in place over every face of `faces` that has
/// a lightmap. Luxels outside every face rectangle are left as they are. Returns the number of
/// unsampled luxels that could not be reconstructed (their face has no sampled luxel).
std::size_t dilate_unsampled_luxels(std::span<math::Vec3> values, std::span<const LuxelSample> luxels,
                                  std::span<const SceneFace> faces);

/// The same dilation with `known` (index-aligned with `values`, nonzero = known) in place of the luxels' own
/// LuxelSample::is_sampled: what -ao dirt's factor per luxel takes where no point was traced (milestone 31.1).
std::size_t dilate_masked_luxels(std::span<math::Vec3> values, std::span<const unsigned char> known,
                                  std::span<const SceneFace> faces);

/// Number of luxels with valid == false.
[[nodiscard]] std::size_t count_invalid_luxels(std::span<const LuxelSample> luxels) noexcept;

}  // namespace hlradc::scene
