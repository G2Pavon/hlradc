#include <scene/BspEntityTranslator.h>
#include <scene/PhotometricPolicy.h>

#include <math/vec.h>
#include <scene/LightUnits.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <numbers>

namespace hlradc::scene {
namespace {

using bsp::BspEntity;
using math::Vec3;

constexpr float kDegToRad = std::numbers::pi_v<float> / 180.0f;

const BspEntity* find_by_targetname(std::span<const BspEntity> entities, std::string_view name) {
    for (const BspEntity& e : entities) {
        if (const auto tn = e.get("targetname"); tn && *tn == name) return &e;
    }
    return nullptr;
}

std::string describe(const BspEntity& e, std::size_t index) {
    return e.classname + " (entity #" + std::to_string(index) + ")";
}

/// Direction for pitch/yaw in degrees; pitch > 0 points up, yaw CCW from +X.
Vec3 direction_from(float pitch_deg, float yaw_deg) {
    const float pitch = pitch_deg * kDegToRad;
    const float yaw = yaw_deg * kDegToRad;
    return {std::cos(pitch) * std::cos(yaw), std::cos(pitch) * std::sin(yaw), std::sin(pitch)};
}

// ---------------------------------------------------------------------------
// Lights
// ---------------------------------------------------------------------------
/// An authored colour in lightmap units: "R G B [I]" (colour = RGB/255, brightness I, default 255)
/// or a single brightness V (white). Nullopt unless the value has 1, 3 or 4 numbers.
struct AuthoredColor {
    Vec3 color;
    float brightness;  // lmu
};

std::optional<AuthoredColor> parse_authored_color(const BspEntity& e, std::string_view key) {
    const bsp::NumberList n = e.get_numbers(key);
    if (n.count != 1 && n.count != 3 && n.count != 4) return std::nullopt;
    if (n.count == 1) return AuthoredColor{{1.0f, 1.0f, 1.0f}, static_cast<float>(n.values[0])};
    return AuthoredColor{Vec3{static_cast<float>(n.values[0]), static_cast<float>(n.values[1]),
                              static_cast<float>(n.values[2])} / 255.0f,
                         n.count == 4 ? static_cast<float>(n.values[3]) : 255.0f};
}

/// `style`: VHLT reads it with IntForKey and makes negative values positive. A value no int holds ("nan", "inf", 1e20:
/// the parser accepts them) is an invalid style, not an undefined conversion. Styles are 0..63: another skips the light.
std::optional<std::uint8_t> light_style(const BspEntity& e, std::size_t i, std::vector<std::string>& warnings) {
    const float style_value = e.get_float("style");
    const int style = std::isfinite(style_value) && std::fabs(style_value) < 1.0e6f ? std::abs(static_cast<int>(style_value)) : 64;
    if (style >= 64) {
        warnings.push_back(describe(e, i) + ": invalid light style " + std::to_string(style) + " (styles are 0..63), skipped");
        return std::nullopt;
    }
    return static_cast<std::uint8_t>(style);
}

/// A point or spot light's intensity from its peak channel and `_fade` (the profile's rule); `_falloff` is ignored.
float point_intensity(const BspEntity& e, std::size_t i, float peak, const PhotometricPolicy& policy, std::vector<std::string>& warnings) {
    float fade = e.get_float("_fade");
    if (!(std::isfinite(fade) && fade >= 0.0f)) {
        warnings.push_back(describe(e, i) + ": invalid '_fade', using 1");
        fade = 1.0f;
    }
    if (fade == 0.0f) fade = 1.0f;  // absent or 0: the compiler's global fade, 1
    if (const auto falloff = e.get("_falloff"); falloff && e.get_float("_falloff") != 0.0f && e.get_float("_falloff") != 2.0f) {
        warnings.push_back(describe(e, i) + ": '_falloff' ignored, the reference compiler always uses inverse-square falloff");
    }
    if (!policy.apply_fade && fade != 1.0f) {
        warnings.push_back(describe(e, i) + ": '_fade' ignored under the " + std::string(profile_name(policy.profile)) +
                           " profile (falloff is inverse-square)");
    }
    return policy.point_intensity(peak, fade);
}

/// A spot's cone: `_cone` (10 when absent or 0) and `_cone2` (the inner one when absent or 0, never narrower).
void spot_cone(const BspEntity& e, LightSource& light) {
    float inner = e.get_float("_cone");
    if (inner == 0.0f) inner = 10.0f;
    float outer = e.get_float("_cone2");
    if (outer == 0.0f) outer = inner;
    light.inner_cone_degrees = inner;
    light.outer_cone_degrees = std::max(outer, inner);
}

/// The direction the light TRAVELS. Spots and the sun share the compiler's rules: toward `target` if it resolves, else
/// from angle (-1 up, -2 down) / yaw and pitch.
Vec3 light_direction(std::span<const BspEntity> entities, const BspEntity& e, std::size_t i, const Vec3& origin, std::string_view target,
                     std::vector<std::string>& warnings) {
    Vec3 dir{};
    bool have_dir = false;
    if (!target.empty()) {
        const BspEntity* t = find_by_targetname(entities, target);
        const auto t_origin = t ? t->get_vec3("origin") : std::nullopt;
        if (t_origin) {
            dir = math::normalize(*t_origin - origin);
            have_dir = math::length_squared(dir) > 0.0f;
        }
        if (!have_dir) warnings.push_back(describe(e, i) + ": target '" + std::string(target) + "' not found or coincident, using angles");
    }
    if (!have_dir) {
        const Vec3 angles = e.get_vec3("angles").value_or(Vec3{});
        const float angle = e.get_float("angle");
        if (angle == -1.0f) {            // ANGLE_UP
            dir = {0.0f, 0.0f, 1.0f};
        } else if (angle == -2.0f) {     // ANGLE_DOWN
            dir = {0.0f, 0.0f, -1.0f};
        } else {
            float pitch = e.get_float("pitch");
            if (pitch == 0.0f) pitch = angles.x;
            dir = direction_from(pitch, angle != 0.0f ? angle : angles.y);
        }
    }
    return dir;
}

/// A light_environment's `_ambient` (the baseline every surface receives, in the same notation as `_light`), added to
/// `out.ambient`, and its sky, returned: `_diffuse_light` (VHLT: B / 8 on an open plane, a dome of radiance B / (8 pi));
/// as in VHLT, an absent or invalid value falls back to `_light` (`values`). `_diffuse_light2` is not supported.
Vec3 read_environment(const BspEntity& e, std::size_t i, const Vec3& values, const PhotometricPolicy& policy, EntityLights& out) {
    if (e.get("_ambient")) {
        if (const auto ambient = parse_authored_color(e, "_ambient")) {
            out.ambient += ambient->color * lmu_to_linear(ambient->brightness);
        } else {
            out.warnings.push_back(describe(e, i) + ": bad '_ambient' value, ignored");
        }
    }
    Vec3 b = values;
    if (e.get("_diffuse_light")) {
        const auto sky = parse_authored_color(e, "_diffuse_light");
        const Vec3 v = sky ? sky->color * sky->brightness : Vec3{};
        const bool valid = sky && std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && v.x >= 0.0f && v.y >= 0.0f && v.z >= 0.0f;
        if (valid) {
            b = v;
        } else {
            out.warnings.push_back(describe(e, i) + ": bad '_diffuse_light' value (needs 1, 3 or 4 non-negative numbers), using '_light'");
        }
    }
    if (e.get("_diffuse_light2")) out.warnings.push_back(describe(e, i) + ": '_diffuse_light2' is not supported, ignored");
    return policy.sky_radiance(b);
}

bool any_light(const Vec3& v) noexcept { return v.x + v.y + v.z > 0.0f; }

}  // namespace

EntityLights BspEntityTranslator::extract_lights(std::span<const BspEntity> entities,
                                                     const PhotometricPolicy& policy) {
    EntityLights out;
    bool have_environment = false;  // a light_environment was read (the first one sets sky_style)
    bool have_sky = false;          // a sky was taken (it fixes sky_style for the skies after it)

    for (std::size_t i = 0; i < entities.size(); ++i) {
        const BspEntity& e = entities[i];
        const bool environment = e.classname == "light_environment";
        if (std::ranges::find(kLightClasses, std::string_view(e.classname)) == kLightClasses.end()) continue;
        // `_fake` (VHLT v16+): a light_environment for the engine's model lighting only (sv_skycolor / sv_skyvec), never
        // compiled into the lightmaps.
        if (environment && e.get_float("_fake") != 0.0f) continue;
        // A `light_surface` converted via `convertto` (default `light`) keeps `_tex`: it is a
        // texture light (TexlightTable::from_entities), not a point/spot light.
        if (const auto tex = e.get("_tex");
            tex && std::ranges::any_of(*tex, [](char c) { return !std::isspace(static_cast<unsigned char>(c)); })) {
            continue;
        }

        const auto origin = e.get_vec3("origin");
        if (!origin) {
            out.warnings.push_back(describe(e, i) + ": missing or invalid 'origin', skipped");
            continue;
        }

        const std::string_view target = e.get("target").value_or(std::string_view{});
        const bool spot = e.classname == "light_spot" || (!environment && !target.empty());
        const bool aimed = spot || environment;  // lights with a direction

        // `_light`: 1, 3 or 4 numbers (anything else is rejected, like the reference compiler).
        const auto authored = parse_authored_color(e, "_light");
        if (!authored) {
            out.warnings.push_back(describe(e, i) + ": bad or missing '_light' value, skipped");
            continue;
        }
        const auto style = light_style(e, i, out.warnings);
        if (!style) continue;

        LightSource light;
        light.type = environment ? LightType::Directional : (spot ? LightType::Spot : LightType::Point);
        light.position = *origin;
        light.style = *style;
        // Per-channel authored values (lmu) and their largest channel.
        const Vec3 values = authored->color * authored->brightness;
        const float peak = std::max({values.x, values.y, values.z});
        const bool dark = !(peak > 0.0f);
        if (dark && !environment) {
            out.warnings.push_back(describe(e, i) + ": all-zero '_light', no light (the reference compiler has no default)");
            continue;
        }
        light.color = dark ? Vec3{} : values / peak;
        if (environment) {
            light.intensity = dark ? 0.0f : lmu_to_linear(peak);  // the sun is not cubed
        } else {
            light.intensity = point_intensity(e, i, peak, policy, out.warnings);
        }
        if (spot) spot_cone(e, light);
        if (aimed) light.direction = light_direction(entities, e, i, *origin, target, out.warnings);
        if (environment) {
            // Every light_environment is a sun of its own; their ambients add up, and so do their skies when they share
            // a lightstyle. The scene carries the sky on one style: a sky on another style is dropped, its sun kept.
            const Vec3 sky = read_environment(e, i, values, policy, out);
            if (!have_environment) out.sky_style = light.style;
            have_environment = true;
            if (any_light(sky)) {
                if (!have_sky || light.style == out.sky_style) {
                    out.sky_style = light.style;
                    out.sky_radiance += sky;
                    have_sky = true;
                } else {
                    out.warnings.push_back(describe(e, i) + ": its sky is on style " + std::to_string(light.style) + ", but the sky is on style " +
                                           std::to_string(out.sky_style) +
                                           " (one style per map): sky ignored, sun kept (set '_diffuse_light' \"0\" to silence)");
                }
            }
        }

        if (!(environment && dark)) out.lights.push_back(light);
    }
    return out;
}

}  // namespace hlradc::scene
