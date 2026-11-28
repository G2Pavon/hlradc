#pragma once

// The direct light's transport constants (milestone 33 step 3.2: from the Vulkan baker, baker/DirectLightingConstants.h,
// which re-exports them for its kernel): what the baker's direct pass and its CPU twin
// (test fixture DirectLightingReference.h) use to make the same bytes. The GLSL twins are in the Vulkan baker's
// shaders/include/direct_constants.glsl, compared bit for bit by a device test. The distance clamp is the profile's
// (scene/PhotometricPolicy.h: kVhltMinLightDistance).

namespace hlradc::scene {

/// A light must face the receiver by more than this cosine to contribute (the compiler uses
/// ON_EPSILON / 10). It discards grazing and back-facing light before the shadow ray.
inline constexpr float kFacingEpsilon = 1e-3f;

/// Shadow rays to a point or spot light stop this far short of the light, so a light embedded in
/// (or flush with) a surface does not shadow itself. It equals the normal offset used at the other end.
inline constexpr float kShadowEndInset = 1.0f;

/// A contribution whose largest channel is at or below this is skipped without a shadow ray. The
/// output curve (bsp::LightmapEncoding, byte = 256 L^0.55) resolves dark values finely: its first
/// step is at L = (1/512)^(1/0.55) = 1.19e-5. This is about a thousand times below that, so even
/// many skipped lights summed cannot change a byte (M8D; it was 1e-5 for the old 2.5-gamma curve).
/// ModernPhysical's 255 L^(1/2.2) curve has its first step at L = (0.5/255)^2.2 = 1.1e-6, still a
/// hundred times above this.
inline constexpr float kNegligibleIrradiance = 1e-8f;

}  // namespace hlradc::scene
