#pragma once

#include <math/vec.h>

#include <cstdint>

namespace hlradc::scene {

enum class LightType : std::uint8_t {
    Point,        ///< Omnidirectional emitter at `position`.
    Spot,         ///< Cone emitter at `position` along `direction`.
    Directional,  ///< Infinitely distant light (the sun); only `direction` matters. The sky is BakeScene::sky_radiance.
};

/// A light (point, spot or sun), in linear units (see LightUnits.h). Colors are linear (not gamma-encoded).
///
/// `strength()` (color * intensity) means: for Point and Spot, radiant intensity -- the light
/// delivers strength() * cos / d^2 to a surface at distance d; for Directional, the irradiance
/// the light delivers to a surface facing it head-on (no distance falloff). Never a radiance.
struct LightSource {
    LightType type{LightType::Point};
    math::Vec3 position{};                       ///< World position (Point, Spot).
    math::Vec3 direction{0.0f, 0.0f, -1.0f};    ///< Unit direction light travels (Spot, Directional).
    math::Vec3 color{1.0f, 1.0f, 1.0f};         ///< Linear RGB color.
    float intensity{1.0f};                       ///< Scalar multiplier applied to `color`.
    float inner_cone_degrees{30.0f};             ///< Spot: full-intensity half-angle.
    float outer_cone_degrees{45.0f};             ///< Spot: zero-intensity half-angle.
    /// Lightstyle (the entity's `style`, 0..63; hlcsg gives switchable lights 32+). Style 0 is the
    /// always-on lightmap; every other style gets its own lightmap layer (scene::finish_lighting).
    std::uint8_t style{0};

    /// Linear RGB strength (`color * intensity`): radiant intensity, or the sun's normal irradiance.
    [[nodiscard]] constexpr math::Vec3 strength() const noexcept { return color * intensity; }

    [[nodiscard]] friend constexpr bool operator==(const LightSource&, const LightSource&) noexcept = default;
};

}  // namespace hlradc::scene
