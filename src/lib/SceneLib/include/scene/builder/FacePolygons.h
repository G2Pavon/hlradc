#pragma once

// Scene building, stage 4 (BspSceneBuilder, milestone 10's refactor): every face's polygon, computed
// once and shared by the occluders and the classification stages.

#include <scene/SceneFace.h>

#include <bsp/BspError.h>
#include <bsp/BspFile.h>

#include <math/dvec.h>
#include <math/vec.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

namespace hlradc::scene::builder {

/// Per face: whether it is a sky face (bsp::is_sky_face), and its polygon (bsp::face_polygon) when
/// it is not sky or has a lightmap (empty otherwise).
struct FacePolygons {
    std::vector<std::uint8_t> sky;
    std::vector<std::vector<math::Vec3>> polygons;
};

/// FacePolygons of every face of `bsp` (`faces` indexed by face: who has a lightmap), each moved
/// by `face_origins[face]` (face_origins(FaceRoles): where the engine draws a brush model; empty =
/// none). Fails on the first face whose sky test or polygon fails, in face order.
[[nodiscard]] std::expected<FacePolygons, bsp::BspError> build_face_polygons(const bsp::BspFile& bsp,
                                                                            std::span<const SceneFace> faces,
                                                                            std::span<const math::Vec3> face_origins = {});

/// A convex face polygon in double, with its winding normal (the sum of its fan's cross products:
/// not normalised; only its direction is used).
struct PlanarPolygon {
    std::vector<math::DVec3> vertices;
    math::DVec3 winding_normal{};

    [[nodiscard]] bool empty() const noexcept { return vertices.empty(); }
};

/// The polygon of `polygon` in double with its winding normal.
[[nodiscard]] PlanarPolygon planar_polygon(std::span<const math::Vec3> polygon);

/// Per face: the PlanarPolygon of each lightmapped face (the world's and the brush entities'),
/// empty for every other face. What the validity, footprint and edge-cell stages work on.
[[nodiscard]] std::vector<PlanarPolygon> lightmapped_polygons(const FacePolygons& face_polygons,
                                                              std::span<const SceneFace> faces);

}  // namespace hlradc::scene::builder
