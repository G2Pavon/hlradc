#pragma once

// A bake's per-luxel factor (BakeOutput::luxel_factor; -ao dirt, milestone 31.1), applied by the lighting pipeline
// AFTER the lightmap fit and before a texture light's own lightmap value and the encoding: ericw-tools applies its
// dirt per luxel to the finished light, with no fit, and a luxel buried in solid carries the crease that buried it
// (its value is free under the correctness definition: only its bilinear support is seen). With a fit, the factor
// is fitted itself first (fit_luxel_factor), so faces that continue each other agree on their shared edge.

#include <scene/BakeResult.h>
#include <scene/LightmapFitStage.h>

#include <bsp/LightmapEncoding.h>

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace hlradc::scene {

/// The product of two factors per luxel (-ao dirt's and edge ambient occlusion's, milestone 31.2); either may be
/// empty (no factor).
[[nodiscard]] inline std::vector<float> combine_luxel_factors(std::vector<float> a, std::span<const float> b) {
    if (b.empty()) return a;
    if (a.empty()) return std::vector<float>(b.begin(), b.end());
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) a[i] = a[i] * b[i];
    return a;
}

/// irradiance[i] *= factor[i] for every luxel both cover; nothing without a factor.
inline void apply_luxel_factor(BakeResult& result, std::span<const float> factor) noexcept {
    const std::size_t n = std::min(result.irradiance.size(), factor.size());
    for (std::size_t i = 0; i < n; ++i) result.irradiance[i] = result.irradiance[i] * factor[i];
}

/// The factor fitted like the light (apply_fit with the light's plan): `at_points` its values at the plan's layout
/// points (BakeOutput::luxel_factor_at_fit_points), `per_luxel` the bake's per luxel (the start, and the value of luxels the
/// fit leaves alone). Scaled by kLuxelFactorFitScale while fitted (a factor of 1 would sit at the encoding's
/// saturation), clamped to [0, 1] after.
inline constexpr float kLuxelFactorFitScale = 0.25f;
/// A luxel with a dirt point (BakeScene::dirt_points: past an edge where its surface ends, the crease that buried
/// it) keeps the darker of its point value and the fitted one: ericw's crease, where no neighbouring face continues
/// the surface to disagree with.
[[nodiscard]] std::vector<float> fit_luxel_factor(const FitPlan& plan, const BakeScene& scene, std::span<const float> at_points,
                                                  std::span<const float> per_luxel, const bsp::LightmapEncoding& encoding,
                                                  const LightmapFitOptions& options);

}  // namespace hlradc::scene
