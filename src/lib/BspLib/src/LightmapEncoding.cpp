#include <bsp/LightmapEncoding.h>

#include <cmath>
#include <string>

namespace hlradc::bsp {

std::expected<LightmapEncoder, BspError> LightmapEncoder::create(const LightmapEncoding& encoding) {
    const auto positive_finite = [](float v) { return std::isfinite(v) && v > 0.0f; };
    if (!positive_finite(encoding.scale)) {
        return std::unexpected(BspError{BspErrorCode::InvalidParameter,
                                        "scale must be finite and > 0 (got " + std::to_string(encoding.scale) + ")"});
    }
    if (!positive_finite(encoding.exponent)) {
        return std::unexpected(BspError{BspErrorCode::InvalidParameter,
                                        "exponent must be finite and > 0 (got " + std::to_string(encoding.exponent) + ")"});
    }
    if (!std::isfinite(encoding.shoulder_knee) || encoding.shoulder_knee < 0.0f || encoding.shoulder_knee >= 1.0f) {
        return std::unexpected(BspError{BspErrorCode::InvalidParameter,
                                        "shoulder_knee must be finite and in [0, 1) (got " +
                                            std::to_string(encoding.shoulder_knee) + ")"});
    }
    return LightmapEncoder(encoding);
}

std::uint8_t LightmapEncoder::encode_channel(float linear) const noexcept {
    const double v = static_cast<double>(linear);
    if (!(v > 0.0)) return 0;  // negative (-infinity included: its power is +infinity), zero and NaN
    return quantize_rgb8(tonemap(v, params_));
}

Rgb8 LightmapEncoder::encode(const math::Vec3& linear_rgb) const noexcept {
    return {encode_channel(linear_rgb.x), encode_channel(linear_rgb.y), encode_channel(linear_rgb.z)};
}

math::Vec3 LightmapEncoder::decode(Rgb8 texel) const noexcept {
    const auto channel = [&](std::uint8_t byte) { return static_cast<float>(tonemap_inverse(static_cast<double>(byte), params_)); };
    return {channel(texel.r), channel(texel.g), channel(texel.b)};
}

}  // namespace hlradc::bsp
