#pragma once

// The photometric profile's name (milestone 22 step 1.2): which set of conventions a scene was
// assembled with. The bake contract (scene/BakeScene.h) carries only this enum; the conventions
// themselves live in scene/PhotometricPolicy.h, which includes this header.

#include <cstdint>
#include <optional>
#include <string_view>

namespace hlradc::scene {

/// Which set of photometric conventions a bake follows. The numeric values are the
/// PHOTOMETRIC_PROFILE specialization constant of direct_lighting.comp.
enum class PhotometricProfile : std::uint8_t {
    VhltEmulation = 0,   ///< Reference-compiler parity (VHLT v34). The default.
    ModernPhysical = 1,  ///< Opt-in linear, physically grounded radiometry.
};

/// "vhlt_emulation" / "modern_physical".
[[nodiscard]] constexpr std::string_view profile_name(PhotometricProfile profile) noexcept {
    return profile == PhotometricProfile::ModernPhysical ? "modern_physical" : "vhlt_emulation";
}

/// The profile named by profile_name(), or nullopt.
[[nodiscard]] constexpr std::optional<PhotometricProfile> parse_profile_name(std::string_view name) noexcept {
    if (name == "vhlt_emulation") return PhotometricProfile::VhltEmulation;
    if (name == "modern_physical") return PhotometricProfile::ModernPhysical;
    return std::nullopt;
}

}  // namespace hlradc::scene
