#pragma once

// A stylistic factor on the stored bytes (edge ambient occlusion, scene/EdgeAo.h; -ao dirt, cascade/AmbientOcclusion.h)
// as a factor on linear light (milestone 33 step 3.5: the formula once).

#include <cmath>

namespace hlradc::scene {

/// m on the bytes as a factor in linear light for an encoding exponent e: m^(1 / e) (e = 1: m itself), so an encoded
/// byte scales by m below saturation. 0 and 1 (and anything outside them) stay as they are.
[[nodiscard]] inline float byte_factor_to_linear(float m, float encoding_exponent) noexcept {
    return encoding_exponent == 1.0f || m <= 0.0f || m >= 1.0f ? m : std::pow(m, 1.0f / encoding_exponent);
}

}  // namespace hlradc::scene
