#pragma once

#include <bsp/EntityParser.h>

#include <scene/LightSource.h>
#include <scene/PhotometricPolicy.h>

#include <array>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace hlradc::scene {

/// The classes BspEntityTranslator::extract_lights reads, exactly as the reference compiler names them.
inline constexpr std::array<std::string_view, 3> kLightClasses{"light", "light_spot", "light_environment"};

/// Result of a translation pass: the usable items plus a human-readable
/// warning for every entity that had to be skipped or defaulted.
struct EntityLights {
    std::vector<LightSource> lights;
    math::Vec3 ambient{};  ///< Baseline irradiance: every light_environment's `_ambient`, summed (linear units).
    math::Vec3 sky_radiance{};  ///< Sky dome radiance: the `_diffuse_light` skies on `sky_style`, summed (linear units).
    std::uint8_t sky_style{0};  ///< The sky's lightstyle (its light_environments').
    std::vector<std::string> warnings;
};

/// Gives raw BSP entities their lighting meaning.
class BspEntityTranslator {
public:
    /// `light`, `light_spot` and `light_environment` entities -> LightSource.
    ///
    /// Entity parsing follows the reference compiler, VHLT v34 (milestone 8); the
    /// photometric conversions (marked [policy]) come from `policy` (scene/PhotometricPolicy.h;
    /// the VHLT values, each pinned by a calibration gym, are the default):
    /// * `_light`: per-channel values c in lightmap units (lmu): "R G B I" gives RGB/255 * I,
    ///   "R G B" gives RGB, a single V gives V on every channel. All-zero values give no light
    ///   (VHLT has no default brightness; a warning says so). Values are converted ONCE to linear
    ///   units (LightUnits.h, lmu / 128).
    /// * Point and spot lights [policy]: PhotometricPolicy::point_intensity. VHLT: c * max(c)^2 / 10
    ///   (kPointIntensityCubeDivisor, the compiler's intensity cubing) divided by `_fade` (default
    ///   1; <= 0 or invalid means 1, with a warning for invalid or negative values). Modern: c, and
    ///   `_fade` is ignored (a warning when it is set to anything but 1). `_falloff` is ignored in
    ///   both: falloff is always inverse-square (a warning for values other than 0 and 2).
    /// * Spot: `light_spot`, or any `light` that has a `target`. Point: any other `light`.
    ///   `_cone`/`_cone2` (default 10 / `_cone`) are the inner/outer half-angles in degrees.
    /// * Sun: `light_environment` becomes a Directional light whose irradiance at normal incidence
    ///   is c (no cubing; all-zero: no sun). Its direction is the way the light TRAVELS, taken like a spotlight's: toward
    ///   `target` if it resolves, else `angle` (-1 up, -2 down) / yaw with `pitch` or `angles[0]`
    ///   (pitch > 0 points up, so the usual "-45" sun shines downward). Every light_environment is a
    ///   sun of its own (the reference compiler reads only the first one), except one with a non-zero `_fake`
    ///   (VHLT v16+: the engine's model lighting only), which is skipped.
    ///   `_ambient` on each (same notation as `_light`, default none) adds to `ambient`.
    ///   `_diffuse_light` on each (same notation as `_light`) adds a sky [policy]: a
    ///   uniform dome of radiance PhotometricPolicy::sky_radiance(B) (VHLT: B / 8 on an open plane,
    ///   kSkyIrradianceFraction; Modern: B). Without the key, or with an invalid value (warning), B is the `_light` value,
    ///   as in VHLT; an explicit all-zero value means no sky. `_diffuse_light2` is not supported
    ///   (warning).
    ///   Skies add up when their light_environments share a style; the sky has one style (`sky_style`, the first
    ///   light_environment's, or the first one's with a sky), and a sky on another style is ignored (warning; its sun is
    ///   kept).
    /// * `style` (every light, 0..63, negative values taken as positive as in VHLT; 64 and above
    ///   skip the light with a warning): the light's lightstyle. The sky shares its
    ///   light_environment's style (`sky_style`).
    [[nodiscard]] static EntityLights extract_lights(std::span<const bsp::BspEntity> entities,
                                                        const PhotometricPolicy& policy = kVhltEmulationPolicy);
};

}  // namespace hlradc::scene
