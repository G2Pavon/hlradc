#pragma once

// Scene building, stage 3 (BspSceneBuilder, milestone 10's refactor): the luxels (BakeScene::luxels)
// in their charts' numbering.

#include <scene/LuxelSample.h>
#include <scene/SceneFace.h>

#include <bsp/BspError.h>
#include <bsp/LightmapCharts.h>
#include <bsp/FaceLuxelGeometry.h>

#include <expected>
#include <span>
#include <vector>

namespace hlradc::scene::builder {

/// One LuxelSample per luxel of `extraction` (face after face, LUMP_LIGHTING order: row-major, s
/// fastest): its surface point, the face's lit-side normal, face, chart (`faces[face].chart`)
/// and lattice coordinates in the chart's numbering (the face's own mapped by
/// `charts.face_transform`); valid, not a sub-sample.
///
/// Writes each lightmapped face's luxel rectangle (first_luxel, min_u/min_v in the chart's
/// numbering, width/height) and its own lightmap indexing (lightmap_s/t and offsets, from
/// `reconstructor.lattice`) into `faces` (indexed by face). Fails if a lattice fails.
///
/// Grids are computed where the face is stored (the engine sizes its lightmap there); a face of a
/// brush model stored around its entity's origin is then moved by `face_origins[face]` (per face,
/// face_origins(FaceRoles); empty = none): its luxel positions and its lightmap indexing, which
/// therefore read world points. Lattice coordinates (integers) are unchanged.
[[nodiscard]] std::expected<std::vector<LuxelSample>, bsp::BspError> place_luxels(
    const bsp::FaceLuxelGeometry& reconstructor, const bsp::MapLuxelRects& extraction,
    const bsp::ChartPartition& charts, std::span<SceneFace> faces,
    std::span<const math::Vec3> face_origins = {});

}  // namespace hlradc::scene::builder
