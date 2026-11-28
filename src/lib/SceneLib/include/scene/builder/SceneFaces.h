#pragma once

// Scene building, stage 2 (BspSceneBuilder, milestone 10's refactor): what the baker knows about
// every face (BakeScene::faces) and every chart (BakeScene::charts).

#include <scene/PhotometricPolicy.h>
#include <scene/ChartFrame.h>
#include <scene/SceneFace.h>

#include <bsp/BspError.h>
#include <bsp/BspFile.h>
#include <bsp/LightmapCharts.h>

#include <expected>
#include <span>
#include <string>
#include <vector>

namespace hlradc::scene::builder {

/// One ChartFrame per chart of `charts`, in order, moved by its faces' offset (`face_origins`,
/// per face: face_origins(FaceRoles); empty = none; a chart never spans two models, so its first
/// face's offset is every member's).
[[nodiscard]] std::vector<ChartFrame> chart_frames(const bsp::ChartPartition& charts,
                                                      std::span<const math::Vec3> face_origins = {});

/// One SceneFace per face: front normal (bsp::face_normal), chart (kNoChart without a lightmap)
/// and albedo (bsp::face_texture_reflectivity with the policy's reflectivity_gamma/scale, the
/// policy's default_albedo for a texture that is not embedded). The luxel rectangle and the
/// lightmap indexing are left empty (place_luxels fills them). Appends one summary warning naming up
/// to 3 lightmapped textures that are not embedded. Fails on the first face whose normal fails.
[[nodiscard]] std::expected<std::vector<SceneFace>, bsp::BspError> build_scene_faces(const bsp::BspFile& bsp,
                                                                                    const bsp::ChartPartition& charts,
                                                                                    const PhotometricPolicy& policy,
                                                                                    std::vector<std::string>& warnings);

}  // namespace hlradc::scene::builder
