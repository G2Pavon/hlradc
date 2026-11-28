#pragma once

// What the CLI bakes with (milestone 20, phase 5; decision Q3): every default (cascade::BakeSettings{}, the lightmap fit
// on) composed with the optional ambient occlusions, defined once here so that the CLI, the tests and the bake
// instruments mean the same thing by it; test and debug switches stay in the test suites, never the CLI. The baker
// keeps its execution tuning at its defaults.

#include <cascade/BakeSettings.h>
#include <scene/EdgeAo.h>

#include <optional>
#include <string_view>

namespace hlradc::lighting {

struct RunSettings {
    cascade::BakeSettings bake;       ///< What the baker bakes with (VkBakerSettings::set_bake_settings).
    scene::EdgeAoSettings edge_ao{};  ///< scene::SceneBuildOptions::edge_ao (off unless asked for)
};

/// What a bake with the optional ambient occlusions runs (milestone 33 step 2.5): the defaults with `ao` as its
/// sample_scene's and `edge_ao` as its scene's. The CLI and the CLI-equivalent instrument ([.bake-bsp]) both compose
/// through it.
[[nodiscard]] inline RunSettings compose(const cascade::AoSettings& ao, const scene::EdgeAoSettings& edge_ao) {
    RunSettings settings;
    settings.bake.ao = ao;
    settings.edge_ao = edge_ao;
    return settings;
}

/// The CLI's ambient occlusion without -ao: dirt (cascade/AmbientOcclusion.h).
inline constexpr cascade::AoMode kDefaultAoMode = cascade::AoMode::Dirt;

/// The CLI's settings for an ambient-occlusion tier before -ao-strength, -ao-distance and -ao-gain: cascade::ao_defaults,
/// except dirt, which the CLI bakes at strength 2 over 64 units (gain 1) rather than ericw's 1 over 128.
[[nodiscard]] constexpr cascade::AoSettings cli_ao_defaults(cascade::AoMode mode) noexcept {
    cascade::AoSettings settings = cascade::ao_defaults(mode);
    if (mode == cascade::AoMode::Dirt) {
        settings.strength = 2.0f;
        settings.distance = 64.0f;
    }
    return settings;
}

/// The CLI's edge ambient occlusion without -edge: every real edge, strength 0.3, fading out over 4 units. -edge
/// concave | all keeps this strength and distance unless -edge-strength / -edge-distance say otherwise.
inline constexpr scene::EdgeAoSettings kDefaultEdgeAo{.mode = scene::EdgeAoMode::All, .strength = 0.3f, .distance = 4.0f};

/// The ambient-occlusion tier `-ao` names ("low", "high"; milestone 30; "dirt", milestone 31; "off"), if it is one.
[[nodiscard]] constexpr std::optional<cascade::AoMode> ao_mode_from_name(std::string_view name) noexcept {
    if (name == "off") return cascade::AoMode::Off;
    if (name == "low") return cascade::AoMode::Low;
    if (name == "high") return cascade::AoMode::High;
    if (name == "dirt") return cascade::AoMode::Dirt;
    return std::nullopt;
}

[[nodiscard]] constexpr std::string_view ao_mode_name(cascade::AoMode mode) noexcept {
    switch (mode) {
        case cascade::AoMode::Low: return "low";
        case cascade::AoMode::High: return "high";
        case cascade::AoMode::Dirt: return "dirt";
        case cascade::AoMode::Off: break;
    }
    return "off";
}

/// The edge ambient-occlusion selection `-edge` names ("concave", "all"; milestone 31.2; "off"), if it is one.
[[nodiscard]] constexpr std::optional<scene::EdgeAoMode> edge_ao_mode_from_name(std::string_view name) noexcept {
    if (name == "off") return scene::EdgeAoMode::Off;
    if (name == "concave") return scene::EdgeAoMode::Concave;
    if (name == "all") return scene::EdgeAoMode::All;
    return std::nullopt;
}

[[nodiscard]] constexpr std::string_view edge_ao_mode_name(scene::EdgeAoMode mode) noexcept {
    switch (mode) {
        case scene::EdgeAoMode::Concave: return "concave";
        case scene::EdgeAoMode::All: return "all";
        case scene::EdgeAoMode::Off: break;
    }
    return "off";
}

}  // namespace hlradc::lighting
