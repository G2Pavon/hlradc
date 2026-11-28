#pragma once

// The lightmap of an emitting face (milestone 8C). The reference compiler writes a texture light's
// base value into the emitter's own lightmap (gym_texlight: every emitter luxel holds exactly its
// 80 lmu), which is what makes the face look lit in the engine. Bakers compute received light
// only (BakeResult, E_src stay emission-free, so nothing is counted twice); the pipeline adds this
// display term afterwards.

#include <scene/BakeScene.h>
#include <scene/BakeResult.h>

namespace hlradc::scene {

/// Adds Emitter::own_lightmap_value to every luxel of each lightmapped emitter. `result` must
/// be the bake of `scene` (one irradiance per luxel); faces without a lightmap are skipped.
void apply_emitter_lightmaps(const BakeScene& scene, BakeResult& result);

}  // namespace hlradc::scene
