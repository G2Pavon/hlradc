#include <scene/LightStyles.h>

#include <algorithm>

namespace hlradc::scene {

bool has_sky(const BakeScene& scene) noexcept { return scene.sky_radiance.x + scene.sky_radiance.y + scene.sky_radiance.z > 0.0f; }

std::vector<std::uint8_t> styles_present(const BakeScene& scene) {
    std::vector<std::uint8_t> styles{0};
    const auto add = [&](std::uint8_t s) {
        if (std::ranges::find(styles, s) == styles.end()) styles.push_back(s);
    };
    for (const LightSource& l : scene.lights) add(l.style);
    if (has_sky(scene)) add(scene.sky_style);
    std::sort(styles.begin() + 1, styles.end());
    return styles;
}

BakeScene style_scene(const BakeScene& scene, std::uint8_t style) {
    BakeScene layer = scene;
    // The light candidate sets index `lights`: keep each set's members of this style, renumbered (still ascending;
    // every sample keeps its set index).
    if (!scene.light_candidates.empty()) {
        std::vector<std::uint32_t> renumbered(scene.lights.size(), ~0u);
        std::uint32_t next = 0;
        for (std::size_t i = 0; i < scene.lights.size(); ++i) {
            if (scene.lights[i].style == style) renumbered[i] = next++;
        }
        CandidateSets sets;
        sets.offsets.reserve(scene.light_candidates.offsets.size());
        sets.offsets.push_back(0);
        for (std::size_t s = 0; s < scene.light_candidates.set_count(); ++s) {
            for (const std::uint32_t light : scene.light_candidates.set(s)) {
                if (renumbered[light] != ~0u) sets.members.push_back(renumbered[light]);
            }
            sets.offsets.push_back(static_cast<std::uint32_t>(sets.members.size()));
        }
        layer.light_candidates = std::move(sets);
    }
    std::erase_if(layer.lights, [style](const LightSource& l) { return l.style != style; });
    if (layer.sky_style != style) layer.sky_radiance = {};
    if (style != 0) {
        layer.emitters.clear();
        layer.emitter_candidates = {};
        layer.ambient = {};
    }
    return layer;
}

BakeScene light_sources_of(const BakeScene& scene) {
    BakeScene sources;
    sources.profile = scene.profile;
    sources.lights = scene.lights;
    sources.emitters = scene.emitters;
    sources.emitter_vertices = scene.emitter_vertices;
    sources.emitter_candidates = scene.emitter_candidates;
    sources.light_candidates = scene.light_candidates;
    sources.faces = scene.faces;
    sources.sky_radiance = scene.sky_radiance;
    sources.sky_style = scene.sky_style;
    sources.ambient = scene.ambient;
    return sources;
}

}  // namespace hlradc::scene
