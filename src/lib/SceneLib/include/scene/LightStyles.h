#pragma once

// Lightstyles (milestone 8E; one place since milestone 11, phase 4): which styles a scene has and
// what each style's bake sees. Style 0 is the always-on lightmap: its lights, the texture lights
// (emitters), the ambient floor and the sky when the light_environment has style 0. Every other
// style present gets only its own lights (and the sky, if the light_environment has that style),
// bounces included, and its own lightmap layer (BspLightingWriter::write_styles).
//
// Transport is linear in the sources, so each style is its own bake of the same geometry:
// VkBaker::bake_styles shares the geometry work between them.

#include <scene/BakeScene.h>

#include <cstdint>
#include <vector>

namespace hlradc::scene {

/// The styles to bake: 0 first, then every other style of a light, and the sky's style when the
/// sky is lit, ascending and without repeats.
[[nodiscard]] std::vector<std::uint8_t> styles_present(const BakeScene& scene);

/// What the bake of `style` sees: `scene` with only that style's lights, the sky only if it has
/// that style, and (other than style 0) no texture lights and no ambient. Geometry is unchanged.
/// Light candidate sets keep their members of that style, renumbered (sample set indices unchanged).
[[nodiscard]] BakeScene style_scene(const BakeScene& scene, std::uint8_t style);

/// Whether `scene`'s sky is lit (its radiance sums above 0).
[[nodiscard]] bool has_sky(const BakeScene& scene) noexcept;

/// `scene`'s light data without its geometry: the profile, lights, texture lights (emissive, emitter vertices and
/// candidate sets), light candidate sets, sky, ambient, and the surfaces the texture lights' packing reads. What a
/// prepared bake takes style layers of (style_scene of it equals style_scene of the scene in every light field).
[[nodiscard]] BakeScene light_sources_of(const BakeScene& scene);

}  // namespace hlradc::scene
