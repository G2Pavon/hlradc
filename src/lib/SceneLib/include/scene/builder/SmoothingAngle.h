#pragma once

// The Phong smoothing angle's default (scene/builder/ShadingNormals.h), in a header of its own so the scene
// build's options (scene/BspSceneBuilder.h) carry it without the stage.

namespace hlradc::scene::builder {

/// VHLT v34's default smoothing angle (hlrad.cpp DEFAULT_SMOOTHING_VALUE, `-smooth`).
inline constexpr float kDefaultSmoothingAngleDegrees = 50.0f;

}  // namespace hlradc::scene::builder
