#pragma once

// Optional baked ambient occlusion (milestone 30): an opt-in STYLISTIC
// darkening of the indirect light near geometry, outside the physical definition of a correct lightmap
// (the correctness definition); off by default, and then every output byte is the bake's without it.
//
// V is near visibility (1 = open), the cosine-weighted share of directions about the receiver's shading
// normal, inside its geometric hemisphere, that leave it unblocked within a distance. It is applied ONCE, in
// the final composition, in linear light, before the reconstruction, the fit and the encoding curve:
//     out = (E_direct + E_ind * F(s, V)) + ambient * V          (F: ao_indirect_factor)
// never to E_direct (exact shadows), never inside the bounce loop (it would compound), never to a texture
// light's own lightmap value. The ambient floor's factor V is physical (the floor has no visibility of its
// own); the factor on the indirect light is the stylistic part, strength s.
//
// Two tiers (decisions of 2026-11-22, plan sections 10, 13-16):
//  * Low: V per level-0 cell from the cascade's own level-0 segments (their transmittance, weighted as the
//    level-0 merge weights them; replayed from the records when level 0 is cached), distance the level-0
//    interval of the cell's chart (1.6 luxel spacings), so near-zero cost.
//  * High (M30.1): every lightmapped luxel traced at its own samples, `rays` cosine-distributed rays to a
//    fixed world `distance` (the CLI's -ao-distance), integer counts; a luxel whose V is below `flag_below`, or that is
//    not a plain sample of its face, is traced again at its visible fit sub-points and takes their mean.
//
// The factor on the indirect light at strength s (M30.1): 1 - s (1 - V) up to s = 1 (m30's), V^s beyond: equal at
// s = 1, never negative, darker in deep creases without flat black bands.
//
// A third tier, Dirt (milestone 31; ericw-tools' and q3map2's dirtmapping, the
// look the user chose): V is OPENNESS, 1 - O, where the obscurance O is the mean over a fixed, unrotated cone of
// directions of 1 - min(t, D) / D (t the distance to the first hit, D the distance; a miss counts D), so it fades
// linearly to nothing at D and has no noise. Its factor m = 1 - min(1, min(1, O^gain) * s) is ericw's on the stored
// BYTES (ericw writes linear bytes; the engine shows bytes), so the linear factor is m^(1 / e) for the profile's
// encoding exponent e (scene::LightmapEncoding: bytes scale by exactly m below saturation; Phase 0, plan section
// 8). It multiplies EVERY light (user decision Q1), per LUXEL, after the lightmap fit (milestone 31.1, plan section 9):
// the bake's light is the bake without -ao, the baker hands m' = m^(1 / e) per scene luxel back with the bake's output
// (scene::BakeOutput::luxel_factor) and the lighting pipeline multiplies the fitted values by it, before a texture
// light's own lightmap value and the encoding. One point per luxel, as ericw: its sample, or for an invalid luxel
// its face's point nearest its lattice point (scene::DirtPoint, the crease that buried it).

#include <scene/ByteFactor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace hlradc::cascade {

enum class AoMode : std::uint8_t {
    Off,   ///< No ambient occlusion: the bake's bytes.
    Low,   ///< V from the level-0 segments.
    High,  ///< V traced at every luxel's samples to a world distance, and at the sub-points of those near geometry.
    Dirt,  ///< Obscurance with a linear falloff (milestone 31), on every light: ericw-tools' dirtmapping look.
};

struct AoSettings {
    AoMode mode{AoMode::Off};
    /// s in [0, kAoMaxStrength] (ao_indirect_factor; Dirt: ericw's scale). 2 when -ao low | high is given without
    /// -ao-strength (M30.1; m30: 1), 1 for -ao dirt (ao_defaults).
    float strength{2.0f};
    /// Dirt: the exponent on the obscurance, (0, kAoMaxGain] (ericw's _dirtgain): below 1 darker and reaching further.
    float gain{1.0f};
    /// High: rays per point (Phase 0 item 5: 32, one lane per ray).
    std::uint32_t rays{32};
    /// High and Dirt: the rays' length in world units (user decision Q3: a fixed world distance; -ao-distance, M30.1);
    /// 128 for -ao dirt (ericw's _dirtdepth, ao_defaults).
    float distance{32.0f};
    /// High: a plain luxel is traced at its sub-points when its own V < flag_below (Phase 0 section 13.3; no ring).
    float flag_below{0.9f};

    [[nodiscard]] constexpr bool on() const noexcept { return mode != AoMode::Off; }
    [[nodiscard]] friend constexpr bool operator==(const AoSettings&, const AoSettings&) noexcept = default;
};

/// The strength, distance and gain a CLI accepts (M30.1, milestone 31).
inline constexpr float kAoMaxStrength = 4.0f;
inline constexpr float kAoMaxRadius = 512.0f;
inline constexpr float kAoMaxGain = 4.0f;

/// The ranges a CLI accepts (milestone 33 step 5.4: src/app/main.cpp's checks and validate() are these). NaN is outside.
[[nodiscard]] constexpr bool ao_strength_valid(float strength) noexcept { return strength >= 0.0f && strength <= kAoMaxStrength; }
[[nodiscard]] constexpr bool ao_distance_valid(float distance) noexcept { return distance > 0.0f && distance <= kAoMaxRadius; }
[[nodiscard]] constexpr bool ao_gain_valid(float gain) noexcept { return gain > 0.0f && gain <= kAoMaxGain; }

/// What is wrong with `settings` (empty: nothing; Off is valid whatever its other fields): the CLI's ranges for the
/// strength, the distance and the gain, at least one ray, flag_below in [0, 1]. The bakers refuse what this refuses.
[[nodiscard]] inline std::string validate(const AoSettings& settings) {
    if (!settings.on()) return {};
    if (!ao_strength_valid(settings.strength)) return "ambient occlusion: the strength must be from 0 to 4";
    if (!ao_distance_valid(settings.distance)) return "ambient occlusion: the distance must be above 0 and up to 512";
    if (!ao_gain_valid(settings.gain)) return "ambient occlusion: the gain must be above 0 and up to 4";
    if (settings.rays == 0) return "ambient occlusion: at least one ray per point";
    if (!(settings.flag_below >= 0.0f && settings.flag_below <= 1.0f)) return "ambient occlusion: flag_below must be in [0, 1]";
    return {};
}

/// The settings of a tier before any -ao-strength / -ao-distance / -ao-gain: Low and High strength 2 and distance
/// 32 (M30.1), Dirt strength 1 and distance 128 (ericw-tools' _dirtscale and _dirtdepth, milestone 31).
[[nodiscard]] constexpr AoSettings ao_defaults(AoMode mode) noexcept {
    AoSettings settings{.mode = mode};
    if (mode == AoMode::Dirt) {
        settings.strength = 1.0f;
        settings.distance = 128.0f;
    }
    return settings;
}

/// The factor on the indirect light for near visibility `v` at strength `s`: 1 - s (1 - v) for s <= 1, v^s beyond.
[[nodiscard]] inline float ao_indirect_factor(float strength, float v) noexcept {
    return strength <= 1.0f ? 1.0f - strength * (1.0f - v) : std::pow(v, strength);
}

/// Dirt's factor for openness `v` (1 - the obscurance O): 1 - min(1, min(1, O^gain) * strength) (ericw-tools'
/// Dirt_GetScaleFactor); 1 where nothing is near (O <= 0).
[[nodiscard]] inline float ao_dirt_factor(float strength, float gain, float v) noexcept {
    const float occlusion = 1.0f - v;
    if (occlusion <= 0.0f) return 1.0f;
    const float dirt = std::min(1.0f, std::min(1.0f, std::pow(occlusion, gain)) * strength);
    return 1.0f - dirt;
}

/// Dirt's factor in linear light for openness `v`: m' = ao_dirt_factor^(1 / encoding_exponent) (1: m itself), so an
/// encoded byte scales by m below saturation, as ericw's linear bytes do.
[[nodiscard]] inline float ao_dirt_linear_factor(const AoSettings& settings, float v, float encoding_exponent) noexcept {
    return scene::byte_factor_to_linear(ao_dirt_factor(settings.strength, settings.gain, v), encoding_exponent);
}

}  // namespace hlradc::cascade
