#pragma once

// Photometric profiles: every convention that turns authored GoldSrc values into light, and light
// into lightmap bytes, and that is a property of a COMPILER rather than of physics, lives here
// (the profiles below list what each one changes).
//
//  * ModernPhysical (opt-in): textbook radiometry with the same unit definition (lmu_to_linear):
//    authored intensities are radiant intensities, falloff is exactly inverse-square, spots are
//    uniform inside their cone, `_diffuse_light` is the irradiance an open plane receives, albedo is
//    the exact IEC sRGB-decoded palette colour scaled by kModernReflectScale (0.85), emission is the
//    authored exitance, and transport is linear; only the 8-bit storage applies a perceptual transfer
//    curve with a C1 highlight shoulder above L = 0.80 (kModernLightmapEncoding). Maps authored in
//    physical units select it with `-profile modern_physical` or the worldspawn key
//    `_photometric_profile "modern_physical"`; legacy entity intensities assume VHLT's cubing.
//  * VhltEmulation (the default): the reference compiler's conventions, VHLT v34, that make
//    hlradc's lightmaps match VHLT's byte for byte on the calibration gyms and correlate >= 0.968
//    on the reference maps (milestone 8): qrad's intensity cubing and `_fade`, the 1-unit distance
//    clamp and the spot's extra axis cosine of GatherSampleLight, the sky's B/8, the 0.7 x ^1.76
//    texture reflectivity, emission scaled by reflectivity, and the 256 L^0.55 output curve.
//
// Layering: this is a scene-assembly policy (SceneLib). BspLib stays policy-free (its encoder
// and texture reflectivity are parametric; the policy supplies the parameters), MathLib knows
// nothing of it, and the cascade kernels are physical in both profiles (they consume the albedo,
// emission and sky radiance the policy produced). The only GPU kernel with profile-dependent
// transport is direct_lighting.comp (specialization constant PHOTOMETRIC_PROFILE).

#include <scene/PhotometricProfile.h>
#include <scene/LightUnits.h>

#include <bsp/LightmapEncoding.h>

#include <math/vec.h>

#include <cstdint>
#include <numbers>
#include <optional>
#include <string_view>

namespace hlradc::scene {

/// The output curve (linear irradiance to lightmap bytes) as the baker names it: it reaches the
/// encoding through the policy (photometric_policy(profile).encoding) and never names a bsp:: symbol
/// (milestone 22 step 1.3). The type itself is the format library's parametric encoder.
using LightmapEncoding = bsp::LightmapEncoding;

/// Continuous output level of linear light `linear` (>= 0) under `encoding` (forwards to bsp::tonemap
/// so higher tiers never name bsp:: directly).
[[nodiscard]] inline double tonemap(double linear, const LightmapEncoding& encoding) noexcept {
    return bsp::tonemap(linear, encoding);
}

/// worldspawn key with which a map declares the profile it is authored for ("vhlt_emulation" or
/// "modern_physical"); SceneBuildOptions::profile overrides it.
inline constexpr std::string_view kProfileWorldspawnKey = "_photometric_profile";

// ---------------------------------------------------------------------------------------------
// VHLT v34 constants (milestone 8; each pinned by a calibration gym)
// ---------------------------------------------------------------------------------------------

/// Point and spot lights carry qrad's intensity cubing: an authored per-channel value c (lmu)
/// emits like c * max(c)^2 / kPointIntensityCubeDivisor (`l1 = l1 * l1 / 10`, kept by VHLT v34;
/// measured to 1% on the calibration gyms). It is what makes authored values of a few hundred
/// useful at all. The sun is NOT cubed.
inline constexpr float kPointIntensityCubeDivisor = 10.0f;

/// Irradiance an unoccluded upward plane receives from `_diffuse_light` B, as a fraction of B: VHLT
/// sums B * w_j * cos / 2 over sky directions whose weights w_j cover the whole sphere, i.e. a
/// uniform dome of radiance B / (8 pi), which delivers B / 8 to an open plane.
inline constexpr float kSkyIrradianceFraction = 1.0f / 8.0f;

/// The reference compiler's texture reflectivity (VHLT `-texreflectgamma` 1.76 = 2.0 (texgamma) /
/// 2.5 (gamma) * 2.2 (screen gamma), `-texreflectscale` 0.7): per texel `0.7 * (palette/255)^1.76`,
/// averaged (bsp::texture_reflectivity). Every surface's diffuse albedo (8D) and the scale of
/// texture-light emission (8C).
inline constexpr float kTextureReflectGamma = 1.76f;
inline constexpr float kTextureReflectScale = 0.7f;

/// Diffuse reflectance of a surface whose texture is not embedded in the map (it lives in an
/// external WAD hlradc does not read): VHLT's DefaultTexture, a uniform palette grey of 128, under
/// the reflectivity convention above: 0.7 * (128 / 255)^1.76 = 0.20810 (checked in tst_Texlights).
inline constexpr float kDefaultAlbedo = 0.20810230f;

/// GatherSampleLight's distance clamp, "if (dist < 1.0) dist = 1.0" (the baker's kernel keeps a
/// copy: baker::kMinLightDistance).
inline constexpr float kVhltMinLightDistance = 1.0f;

/// VHLT's output curve, byte = 256 * L^0.55 (`-gamma 0.55`, `-scale 2` folded into lmu_to_linear).
inline constexpr bsp::LightmapEncoding kVhltLightmapEncoding{256.0f, 0.55f};

// ---------------------------------------------------------------------------------------------
// Modern physical counterparts
// ---------------------------------------------------------------------------------------------

/// sRGB decoding of palette bytes into linear reflectance: exact IEC 61966-2-1 EOTF scaled to a
/// physical dielectric ceiling (white paint / plaster reflects ~0.85, preventing runaway multi-bounce
/// energy in bright white rooms while preserving saturated color bleed).
inline constexpr float kSrgbDecodeGamma = 2.2f;
inline constexpr float kModernReflectScale = 0.85f;

/// Albedo of a non-embedded texture under ModernPhysical: palette grey 128 under exact IEC sRGB EOTF
/// scaled by kModernReflectScale: 0.85 * srgb_to_linear(128 / 255) = 0.18348143 (checked in tst_PhotometricPolicy).
inline constexpr float kModernDefaultAlbedo = 0.18348143f;

/// Display-referred storage of linear irradiance: a gamma-2.2 transfer curve with a C1 highlight shoulder
/// starting at L = 0.80 so bright lights and sunlit patches roll off smoothly into [230..255] instead of
/// flat-clipping at L = 1 (milestone 47 step 1). Only the 8-bit LUMP_LIGHTING encoding: every computation
/// before it (direct light, bounces, cascades, composition) is linear.
inline constexpr float kModernTransferGamma = 2.2f;
inline constexpr float kModernShoulderKnee = 0.80f;
inline constexpr bsp::LightmapEncoding kModernLightmapEncoding{255.0f, 1.0f / kModernTransferGamma, kModernShoulderKnee};

// ---------------------------------------------------------------------------------------------
// The policy
// ---------------------------------------------------------------------------------------------

/// The profile-dependent formulas, as data plus the small functions that apply them. Obtain one
/// with photometric_policy(); the two instances are constexpr.
struct PhotometricPolicy {
    PhotometricProfile profile{PhotometricProfile::VhltEmulation};

    // Point and spot lights (BspEntityTranslator).
    bool cube_point_intensity{true};  ///< c * max(c)^2 / kPointIntensityCubeDivisor, else c.
    bool apply_fade{true};            ///< Divide by `_fade` (VHLT's per-light distance scale).

    // Direct-lighting kernel (direct_lighting.comp, specialization constant PHOTOMETRIC_PROFILE).
    float min_light_distance{kVhltMinLightDistance};  ///< Distances clamped to at least this (0: none).
    bool spot_axis_cosine{true};  ///< Spots also multiply by the cosine to their axis.

    // Sky (`_diffuse_light` B -> dome radiance).
    float sky_irradiance_fraction{kSkyIrradianceFraction};  ///< Open-plane irradiance / B.

    // Diffuse albedo: per texel scale * transfer(palette / 255), averaged (bsp::texture_reflectivity).
    float reflectivity_gamma{kTextureReflectGamma};
    float reflectivity_scale{kTextureReflectScale};
    bool srgb_albedo{false};               ///< True: exact IEC sRGB EOTF; false: power `reflectivity_gamma`.
    float default_albedo{kDefaultAlbedo};  ///< Textures that are not embedded.

    // Texture lights: radiance = lmu_to_linear(V [* reflectivity]) / pi.
    bool emission_times_reflectivity{true};

    // LUMP_LIGHTING encoding of linear irradiance.
    bsp::LightmapEncoding encoding{kVhltLightmapEncoding};

    /// Radiant intensity (linear units) of a point or spot light whose largest authored channel is
    /// `peak_lmu`, with `_fade` = `fade` (already validated, >= 0; 0 means 1).
    [[nodiscard]] constexpr float point_intensity(float peak_lmu, float fade) const noexcept {
        const float lmu = cube_point_intensity ? peak_lmu * peak_lmu * peak_lmu / kPointIntensityCubeDivisor : peak_lmu;
        const float divisor = apply_fade && fade > 0.0f ? fade : 1.0f;
        return lmu_to_linear(lmu) / divisor;
    }

    /// Radiance (linear units) of the uniform sky dome for `_diffuse_light` B (lmu, per channel):
    /// an open upward plane then receives sky_irradiance_fraction * B.
    [[nodiscard]] constexpr math::Vec3 sky_radiance(const math::Vec3& b_lmu) const noexcept {
        return math::Vec3{lmu_to_linear(b_lmu.x), lmu_to_linear(b_lmu.y), lmu_to_linear(b_lmu.z)} *
               (sky_irradiance_fraction / std::numbers::pi_v<float>);
    }

    /// Lambertian radiance (linear units) of a texture light of value V (lmu, per channel) on a
    /// surface of this policy's albedo `reflectivity`.
    [[nodiscard]] constexpr math::Vec3 emission_radiance(const math::Vec3& value_lmu,
                                                         const math::Vec3& reflectivity) const noexcept {
        const math::Vec3 v = emission_times_reflectivity ? value_lmu * reflectivity : value_lmu;
        return math::Vec3{lmu_to_linear(v.x), lmu_to_linear(v.y), lmu_to_linear(v.z)} *
               (1.0f / std::numbers::pi_v<float>);
    }
};

inline constexpr PhotometricPolicy kVhltEmulationPolicy{};

inline constexpr PhotometricPolicy kModernPhysicalPolicy{
    .profile = PhotometricProfile::ModernPhysical,
    .cube_point_intensity = false,
    .apply_fade = false,
    .min_light_distance = 0.0f,
    .spot_axis_cosine = false,
    .sky_irradiance_fraction = 1.0f,
    .reflectivity_gamma = kSrgbDecodeGamma,
    .reflectivity_scale = kModernReflectScale,
    .srgb_albedo = true,
    .default_albedo = kModernDefaultAlbedo,
    .emission_times_reflectivity = false,
    .encoding = kModernLightmapEncoding,
};

/// The policy of a profile.
[[nodiscard]] constexpr const PhotometricPolicy& photometric_policy(PhotometricProfile profile) noexcept {
    return profile == PhotometricProfile::ModernPhysical ? kModernPhysicalPolicy : kVhltEmulationPolicy;
}

}  // namespace hlradc::scene
