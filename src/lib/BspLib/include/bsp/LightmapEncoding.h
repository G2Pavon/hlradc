#pragma once

#include <bsp/BspError.h>

#include <math/vec.h>

#include <cmath>
#include <cstdint>
#include <expected>

namespace hlradc::bsp {

/// One LUMP_LIGHTING texel: 24-bit RGB, three consecutive bytes.
struct Rgb8 {
    std::uint8_t r{0};
    std::uint8_t g{0};
    std::uint8_t b{0};
    [[nodiscard]] friend constexpr bool operator==(const Rgb8&, const Rgb8&) noexcept = default;
};
static_assert(sizeof(Rgb8) == 3, "LUMP_LIGHTING texels must be exactly 3 bytes");

/// Parameters of the linear <-> GoldSrc lightmap byte mapping: the reference compiler's output
/// curve (VHLT v34 FinalLightFace: `256 * (2 * L_lmu / 256)^0.55`, `-gamma 0.55`, `-scale 2`), in
/// linear units, where L = 2 * L_lmu / 256 = L_lmu / 128 (scene/LightUnits.h, lmu_to_linear).
/// VHLT's `-limiter 188` and `-minlight` are deliberately NOT part of it (a lighting invariant of hlradc).
/// No curve by default (milestone 33 step 3.10: BspLib is policy-free): the profiles' curves are
/// scene::kVhltLightmapEncoding and kModernLightmapEncoding (scene/PhotometricPolicy.h), and an encoder refuses 0.
struct LightmapEncoding {
    float scale{0.0f};          ///< Byte value of L = 1 before clamping (VHLT: 256).
    float exponent{0.0f};       ///< byte ~ L^exponent (VHLT `-gamma`: 0.55).
    float shoulder_knee{0.0f};  ///< Optional C1 highlight compression knee in (0, 1); 0 disables.
};

// The output curve in its three parts (milestone 39 step 3.1, decision Q4): one definition of today's curve, which the
// encoder, the lightmap fit and its adaptive pass compose, each with its own clamp at the call. Not an operator type: a
// second curve would bring that type with it. The shadow kinks' kernel keeps its `float` twin (shadow_kinks.comp).

/// The continuous output level of linear light `linear` (>= 0): scale * L'^exponent, in double, neither clamped nor
/// rounded, where L' = L for shoulder_knee <= 0 or L <= knee, and knee + (1 - knee) * x / (1 + x) with
/// x = (L - knee) / (1 - knee) above the knee (C1-continuous highlight roll-off to L' < 1). Per channel, monotonic.
[[nodiscard]] inline double tonemap(double linear, const LightmapEncoding& encoding) noexcept {
    double v = linear;
    const double knee = static_cast<double>(encoding.shoulder_knee);
    if (knee > 0.0 && v > knee) {
        const double span = 1.0 - knee;
        const double x = (v - knee) / span;
        v = knee + span * (std::isfinite(x) ? x / (1.0 + x) : 1.0);
    }
    return static_cast<double>(encoding.scale) * std::pow(v, static_cast<double>(encoding.exponent));
}

/// Its inverse: the linear light of continuous output level `level` (>= 0), inverting the power and optional highlight
/// shoulder. When shoulder_knee > 0 and level reaches scale (v >= 1), returns a large finite linear light that re-encodes
/// to 255.
[[nodiscard]] inline double tonemap_inverse(double level, const LightmapEncoding& encoding) noexcept {
    const double v = std::pow(level / static_cast<double>(encoding.scale), 1.0 / static_cast<double>(encoding.exponent));
    const double knee = static_cast<double>(encoding.shoulder_knee);
    if (knee > 0.0 && v > knee) {
        const double span = 1.0 - knee;
        const double y = (v - knee) / span;
        constexpr double kMaxY = 1.0 - 1e-6;
        const double yc = y < kMaxY ? y : kMaxY;
        return knee + span * (yc / (1.0 - yc));
    }
    return v;
}

/// The stored byte of a continuous output level, VHLT's rounding: floor(level + 0.5), 255 from 254.5 on (+infinity
/// included); a level that is not positive, or NaN, gives 0.
[[nodiscard]] inline std::uint8_t quantize_rgb8(double level) noexcept {
    if (!(level > 0.0)) return 0;
    const double byte = std::floor(level + 0.5);
    if (!(byte < 255.0)) return 255;
    return static_cast<std::uint8_t>(byte);
}

/// Encodes linear RGB to LUMP_LIGHTING bytes (and back, for diagnostics): quantize_rgb8(tonemap(L)) per channel and
/// tonemap_inverse.
///
///   encode:  byte = min(255, floor(scale * L^exponent + 0.5))   (VHLT's rounding)
///   decode:  L    = (byte / scale)^(1 / exponent)
///
/// Pure and deterministic. Negative, NaN and zero inputs give 0; values whose byte would exceed 255
/// (including +infinity) saturate at 255, channel by channel: there is no limiter rescaling the
/// colour. The mapping is monotonic per channel.
class LightmapEncoder {
public:
    /// Fails with InvalidParameter unless scale and exponent are finite and > 0.
    [[nodiscard]] static std::expected<LightmapEncoder, BspError> create(const LightmapEncoding& encoding);

    [[nodiscard]] Rgb8 encode(const math::Vec3& linear_rgb) const noexcept;
    [[nodiscard]] math::Vec3 decode(Rgb8 texel) const noexcept;
    [[nodiscard]] const LightmapEncoding& params() const noexcept { return params_; }

private:
    explicit LightmapEncoder(const LightmapEncoding& e) noexcept : params_(e) {}

    [[nodiscard]] std::uint8_t encode_channel(float linear) const noexcept;

    LightmapEncoding params_;
};

}  // namespace hlradc::bsp
