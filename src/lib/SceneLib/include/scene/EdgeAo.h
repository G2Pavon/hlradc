#pragma once

// Edge ambient occlusion (milestone 31.2, user request 2026-11-23): an opt-in STYLISTIC darkening of every luxel by
// its distance to the nearest REAL edge of its surface, outside the correctness definition,
// like -ao dirt. No rays to the light, no bake: geometry only, a factor per scene luxel the lighting pipeline
// multiplies after the lightmap fit (scene/LuxelFactor.h), together with -ao dirt's.
//
//  * A real edge is a piece of a chart's boundary where its surface ENDS or turns sharply: the faces' polygon edges
//    minus the pieces a coplanar face or a smooth-fold neighbour continues (BakeScene::smooth_edges), so the
//    compiler's face splits and the smooth folds of curved surfaces never draw a line.
//  * Concave: something stands past the edge just above the surface (a wall rising from a floor, a brush touching
//    it); convex: the surface drops away (an outer corner). `Concave` darkens the concave edges only, `All` both.
//  * d = the distance from the luxel's lattice point to the nearest such edge in its chart's plane (0 for a lattice
//    point past the edge); the factor on the stored bytes is 1 - s (1 - min(d / D, 1))^2, at least 0, and m^(1/e) in
//    linear light for the profile's encoding exponent e (as -ao dirt's).

#include <scene/ByteFactor.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace hlradc::scene {

enum class EdgeAoMode : std::uint8_t {
    Off,      ///< No edge darkening: every byte as without it.
    Concave,  ///< Concave real edges only (contacts, inner corners).
    All,      ///< Every real edge, outer corners too.
};

struct EdgeAoSettings {
    EdgeAoMode mode{EdgeAoMode::Off};
    float strength{0.5f};   ///< s in [0, kEdgeAoMaxStrength] (the CLI's -edge-strength).
    float distance{24.0f};  ///< D in world units, (0, kEdgeAoMaxDistance] (the CLI's -edge-distance).

    [[nodiscard]] constexpr bool on() const noexcept { return mode != EdgeAoMode::Off; }
    [[nodiscard]] friend constexpr bool operator==(const EdgeAoSettings&, const EdgeAoSettings&) noexcept = default;
};

inline constexpr float kEdgeAoMaxStrength = 4.0f;
inline constexpr float kEdgeAoMaxDistance = 512.0f;

/// The ranges a CLI accepts (milestone 33 step 5.4: src/app/main.cpp's checks and validate() are these). NaN is outside.
[[nodiscard]] constexpr bool edge_ao_strength_valid(float strength) noexcept { return strength >= 0.0f && strength <= kEdgeAoMaxStrength; }
[[nodiscard]] constexpr bool edge_ao_distance_valid(float distance) noexcept { return distance > 0.0f && distance <= kEdgeAoMaxDistance; }

/// What is wrong with `settings` (empty: nothing; Off is valid whatever its other fields). The scene build refuses
/// what this refuses (edge_ao_byte_factor divides by the distance).
[[nodiscard]] inline std::string validate(const EdgeAoSettings& settings) {
    if (!settings.on()) return {};
    if (!edge_ao_strength_valid(settings.strength)) return "edge ambient occlusion: the strength must be from 0 to 4";
    if (!edge_ao_distance_valid(settings.distance)) return "edge ambient occlusion: the distance must be above 0 and up to 512";
    return {};
}

/// The factor on the stored bytes at distance `d` from the nearest selected edge: 1 - s (1 - min(d / D, 1))^2, >= 0.
[[nodiscard]] inline float edge_ao_byte_factor(const EdgeAoSettings& settings, float d) noexcept {
    const float near = 1.0f - std::min(std::max(d, 0.0f) / settings.distance, 1.0f);
    return std::max(0.0f, 1.0f - settings.strength * near * near);
}

/// The same in linear light for an encoding exponent e: m^(1 / e) (1: m), so a byte scales by m below saturation.
[[nodiscard]] inline float edge_ao_linear_factor(const EdgeAoSettings& settings, float d, float encoding_exponent) noexcept {
    return byte_factor_to_linear(edge_ao_byte_factor(settings, d), encoding_exponent);
}

}  // namespace hlradc::scene
