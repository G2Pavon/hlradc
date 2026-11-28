#pragma once

// The linear units of light in the scene.
//
// The scene (BakeScene, LightSource, GPU light/luxel buffers) is in LINEAR UNITS, those of
// the reference compiler's output curve (milestone 8): VHLT v34 writes a luxel of L_lmu lightmap
// units as byte = 256 * (2 * L_lmu / 256)^0.55 (its `-scale 2` light scale, then `-gamma 0.55`), so
// with L = L_lmu / 128 the byte is 256 * L^0.55 (bsp::LightmapEncoder): L = 1 is the top of the
// byte range. Authored values (`_light`, `_diffuse_light`, `_ambient`, texture lights) are in lmu
// and are converted exactly once, with lmu_to_linear below (by BspEntityTranslator and
// BspSceneBuilder). Nothing downstream scales light again: the composition pass adds direct,
// indirect and ambient as they are, and the encoder applies the curve. Pinned by the calibration
// gyms (direct, sky, texture lights and 8 bounces within 0.5% of VHLT, plan milestone 8 sec. 6).
//
// This unit definition is shared by both photometric profiles. Everything compiler-specific (the
// intensity cubing, the sky's B/8, the reflectivity curve, the output curve, ...) is in
// scene/PhotometricPolicy.h.

namespace hlradc::scene {

/// lmu per linear unit of irradiance (unity brightness).
inline constexpr float kLightmapUnitsPerUnity = 128.0f;

/// Authored lightmap units -> linear units.
[[nodiscard]] constexpr float lmu_to_linear(float lmu) noexcept { return lmu / kLightmapUnitsPerUnity; }

/// Texture lights (scene/Texlights.h): a face whose texture has a value V (lmu, per channel) emits
/// a Lambertian radiance PhotometricPolicy::emission_radiance (VHLT: lmu_to_linear(V * reflectivity)
/// / pi, its surface lights' V * area * reflectivity / pi per patch), and its own lightmap shows V
/// itself in both profiles (VHLT writes the base light into the emitter's lightmap; gym_texlight).
///
/// A texture named EMISSIVE_* without a texture-light entry still emits, as if it had this value on
/// every channel: the value the synthetic maps give their white and warm panels. A fallback, not a
/// measurement; maps should list their texture lights.
inline constexpr float kEmissiveFallbackLmu = 80.0f;

}  // namespace hlradc::scene
