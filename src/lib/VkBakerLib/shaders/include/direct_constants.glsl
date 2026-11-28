// GLSL twins of src/lib/VkBakerLib/include/baker/DirectLightingConstants.h. Bit-identical to the
// C++ values (shared_constants_probe.comp + a device test prove it).

#ifndef HLRADC_DIRECT_CONSTANTS_GLSL
#define HLRADC_DIRECT_CONSTANTS_GLSL

// kMinLightDistance: distances are clamped to at least this when attenuating.
const float MIN_LIGHT_DISTANCE = 1.0;

// kFacingEpsilon: minimum cosine between the receiver normal and the direction to the light.
const float FACING_EPSILON = 1e-3;

// kShadowEndInset: shadow rays to point/spot lights stop this far short of the light.
const float SHADOW_END_INSET = 1.0;

// kNegligibleIrradiance: contributions at or below this are skipped without a shadow ray (about a
// thousand times below the first byte step of the 256 L^0.55 output curve, a hundred times below
// ModernPhysical's 255 L^(1/2.2)).
const float NEGLIGIBLE_IRRADIANCE = 1e-8;

// scene::PhotometricProfile values (the PHOTOMETRIC_PROFILE specialization constant).
const uint PROFILE_VHLT_EMULATION = 0u;
const uint PROFILE_MODERN_PHYSICAL = 1u;

#endif
