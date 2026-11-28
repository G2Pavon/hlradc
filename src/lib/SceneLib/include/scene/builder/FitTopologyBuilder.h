#pragma once

// Scene building, stage 11 (BspSceneBuilder, only with SceneBuildOptions::build_fit_topology; milestone 17):
// BakeScene::fit_topology (scene/FitTypes.h; the fit stage that reads it is scene/LightmapFitStage.h).
//  * Groups: fitted faces (lightmapped, not emitting, with a polygon: `fitted`) joined through
//    BakeScene::smooth_edges (pieces shared with a coplanar face or across a fold within the smoothing
//    angle, one model: exactly M16's smooth edges), union-find, numbered by their lowest face.
//  * Pieces: each smooth-edge piece between two fitted faces once (from the lower face), `fold` when
//    the normals are not coplanar (bsp-level dot below scene::kCoplanarNormalDot).
//  * Cell masks: per luxel of a fitted face, the sub-points (fit_subpoint) and its lattice point
//    (kFitCentreVisible) inside its polygon whose trace origin is out of the SolidSpace (the luxel
//    rule 1), per face in parallel; a face with fewer than kFitFineFaceSubPoints visible sub-points gets
//    its visible kFitFineGrid x kFitFineGrid points as fine_points instead.
//  * Per cell, the shading normal at its lattice point (phong_normal on its own face) and the
//    candidate sets its sub-points use (FitTopology). Call it after the PVS sets are assigned.
// Identical for every thread count; errors as classify_luxels (the lowest face's).

#include <scene/LightmapFitStage.h>
#include <scene/LuxelSample.h>
#include <scene/SmoothEdges.h>
#include <scene/ChartFrame.h>
#include <scene/SceneFace.h>
#include <scene/builder/FacePolygons.h>
#include <scene/builder/LuxelValidity.h>
#include <scene/builder/ShadingNormals.h>
#include <scene/Emitter.h>
#include <scene/Footprint.h>

#include <bsp/BspError.h>

#include <cstdint>
#include <expected>
#include <span>
#include <vector>

namespace hlradc::scene::builder {

/// Which faces the fit fits (1 per face of `faces`; milestone 33 step 3.7, from BspSceneBuilder): a face with a
/// lightmap rectangle and a polygon, unless it emits (`emitters`: its lightmap is the emitter's own value).
[[nodiscard]] std::vector<std::uint8_t> fitted_faces(std::span<const SceneFace> faces, std::span<const PlanarPolygon> polygons,
                                                     std::span<const Emitter> emitters);

/// `face_polygons` (FacePolygons::polygons, world space) and `phong` (phong_faces) give the shading
/// normals; empty `phong` = every face flat. `footprint` / `footprint_samples` are the scene's.
[[nodiscard]] std::expected<FitTopology, bsp::BspError> build_fit_topology(
    const SolidSpace& space, std::span<const PlanarPolygon> polygons, std::span<const SceneFace> faces,
    std::span<const ChartFrame> charts, std::span<const LuxelSample> luxels, const SmoothEdges& smooth_edges,
    std::span<const std::uint8_t> fitted, std::span<const std::vector<math::Vec3>> face_polygons = {},
    std::span<const PhongFace> phong = {}, std::span<const FootprintLuxel> footprint = {},
    std::span<const LuxelSample> footprint_samples = {}, unsigned threads = 0);

}  // namespace hlradc::scene::builder
