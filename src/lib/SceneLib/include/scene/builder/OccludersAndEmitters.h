#pragma once

// Scene building, stage 5 (BspSceneBuilder, milestone 10's refactor): the occluder triangles
// (BakeScene::occluders / occluder_face) and the texture lights among them (BakeScene::emitters).

#include <scene/BakeScene.h>
#include <scene/PhotometricPolicy.h>
#include <scene/SceneFace.h>
#include <scene/Texlights.h>
#include <scene/builder/FacePolygons.h>

#include <bsp/BspFile.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hlradc::scene::builder {

/// FaceTriangles::first of a face that is not an occluder (a sky face).
inline constexpr std::uint32_t kNotAnOccluder = 0xFFFFFFFFu;

/// A face's triangles in Occluders::triangles: [first, first + count).
struct FaceTriangles {
    std::uint32_t first{kNotAnOccluder};
    std::uint32_t count{0};

    [[nodiscard]] constexpr bool occludes() const noexcept { return first != kNotAnOccluder; }
};

struct Occluders {
    std::vector<OccluderTriangle> triangles;
    std::vector<std::uint32_t> triangle_faces;  ///< Per triangle: its face.
    std::vector<FaceTriangles> face_triangles;  ///< Per face.
};

/// Every face that is not sky and that `occludes` allows (FaceRoles::occludes: one entry per face,
/// non-zero = may occlude; empty = every face), fan-triangulated from its first vertex in face
/// order (n vertices give n - 2 triangles; faces are convex), each triangle wound to its face's
/// front: (v1 - v0) x (v2 - v0) along `faces[face].normal` (bvh::intersect_triangle tells a ray
/// entering a surface from one leaving it by that). Liquids and other non-sky TEX_SPECIAL faces
/// included.
[[nodiscard]] Occluders build_occluders(const FacePolygons& face_polygons, std::span<const SceneFace> faces,
                                        std::span<const std::uint8_t> occludes = {});

struct Emitters {
    std::vector<Emitter> emitters;  ///< BakeScene::emitters.
    std::vector<math::Vec3> vertices;       ///< BakeScene::emitter_vertices.
    std::size_t fallback_faces{0};          ///< Of those, EMISSIVE_* faces emitting the fallback value.
};

/// The faces that emit, in face order: every face `emits` allows (FaceRoles::emits: drawn and not
/// part of a translucent entity; empty = every face) that is not sky, has a polygon in `face_polygons` and
/// whose texture has an entry in `texlights`, else (when `fallback` is on) whose name is EMISSIVE_*
/// (kEmissiveFallbackLmu per channel), with a positive value V (lmu). Radiance =
/// policy.emission_radiance(V, reflectivity) (where `light_surface` entries always tint radiance by
/// reflectivity, using `_texcolor` when given or the face's albedo otherwise), own_lightmap_value =
/// lmu_to_linear(V); the polygon is the face's (where it is drawn), appended to `vertices`; the
/// occluder range is the face's triangles, empty when it does not occlude (emitters are direct
/// light: they need no BVH entry).
[[nodiscard]] Emitters collect_emitters(const bsp::BspFile& bsp, const FacePolygons& face_polygons, const Occluders& occluders,
                                        std::span<const std::uint8_t> emits, const TexlightTable& texlights, bool fallback,
                                        std::span<const SceneFace> faces, const PhotometricPolicy& policy);

}  // namespace hlradc::scene::builder
