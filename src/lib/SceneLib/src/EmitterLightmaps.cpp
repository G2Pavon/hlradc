#include <scene/EmitterLightmaps.h>

namespace hlradc::scene {

void apply_emitter_lightmaps(const BakeScene& scene, BakeResult& result) {
    for (const Emitter& e : scene.emitters) {
        if (e.face_index >= scene.faces.size()) continue;
        const SceneFace& s = scene.faces[e.face_index];
        if (!s.has_lightmap()) continue;
        const std::size_t count = static_cast<std::size_t>(s.width) * static_cast<std::size_t>(s.height);
        for (std::size_t k = 0; k < count && s.first_luxel + k < result.irradiance.size(); ++k) {
            result.irradiance[s.first_luxel + k] += e.own_lightmap_value;
        }
    }
}

}  // namespace hlradc::scene
