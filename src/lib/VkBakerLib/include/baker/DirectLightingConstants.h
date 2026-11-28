#pragma once

// Constants of the direct-lighting kernel (shaders/direct_lighting.comp). The GLSL twins are in
// shaders/include/direct_constants.glsl; shared_constants_probe.comp writes them out and a device
// test compares the raw bits. The transport constants are scene's (scene/DirectLightingConstants.h), re-exported.

#include <scene/DirectLightingConstants.h>
#include <scene/PhotometricPolicy.h>

#include <cstdint>

namespace hlradc::baker {

/// Specialization constant id of PHOTOMETRIC_PROFILE in direct_lighting.comp; its value is the
/// scene::PhotometricProfile of the bake (PROFILE_VHLT_EMULATION = 0, PROFILE_MODERN_PHYSICAL = 1).
inline constexpr std::uint32_t kDirectProfileConstantId = 0;
static_assert(static_cast<std::uint32_t>(scene::PhotometricProfile::VhltEmulation) == 0u &&
                  static_cast<std::uint32_t>(scene::PhotometricProfile::ModernPhysical) == 1u,
              "direct_lighting.comp's PROFILE_* constants");

/// VhltEmulation: distances below this are clamped to it when attenuating, as the reference compiler
/// clamps to 1 ("if (dist < 1.0) dist = 1.0" in GatherSampleLight). ModernPhysical does not clamp.
inline constexpr float kMinLightDistance = scene::kVhltMinLightDistance;

// The transport constants are scene policy (scene/DirectLightingConstants.h, milestone 33 step 3.2); the kernel's
// twins in direct_constants.glsl are compared with these.
using scene::kFacingEpsilon;
using scene::kNegligibleIrradiance;
using scene::kShadowEndInset;

}  // namespace hlradc::baker
