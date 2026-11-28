#pragma once

// Scene building, stage 9 (BspSceneBuilder): Phong shading normals, so a curved surface built from
// flat facets (arches, cylinders, cones, domes) is lit as the smooth surface it stands for, not facet
// by facet. Milestone 16: VHLT v34's construction (src/hlrad/lightmap.cpp, PairEdges and
// GetPhongNormal), so the normal is continuous along every smooth edge (the M10 per-vertex groups
// were not: at a cone's apex every facet saw a different group, and the two faces of an edge lit the
// same edge point with different normals; milestone 16, section 4b).
//
//  1. Edges: a polygon edge of a lightmapped face whose two ends coincide (within kVertexWeldDistance)
//     with an edge of exactly one other lightmapped face of the same model is SHARED. A shared edge is
//     coplanar when the normals' dot exceeds 1 - kPhongNormalEpsilon (interface normal: the face
//     normal), smooth when it is at least cos(smoothing angle) - kPhongNormalEpsilon (interface
//     normal: the normalised sum of the two normals), else neither.
//  2. Vertex normals, per smooth edge and end (VHLT's walk): starting from each of the edge's two
//     faces, turn around the vertex face by face (across the face's other edge at the vertex, to the
//     face sharing it), adding each face's normal weighted by its corner angle there, until a face's
//     normal is not in front of both edge faces' planes or is farther than the smoothing angle from
//     the interface normal, an edge is not shared, or the walk is back at its start. Both faces of the
//     edge get the same normals at its ends. A coplanar edge whose vertex normals differ from its
//     interface normal is treated as smooth (a coplanar face next to a curved one bends with it).
//  3. The normal at a point p of a face (GetPhongNormal): around the face's centroid (the mean of its
//     vertices) each edge is split into two triangles (centroid, an end, the edge's midpoint). In the
//     first triangle of each edge whose wedge holds p (barycentric weights a1 of the end and a2 of the
//     midpoint both >= -0.01; the LAST such edge wins, as VHLT), the normal is
//     normalise(face (1 - a1 - a2) + n1 a1 + n2 a2): n1 the end's vertex normal of this edge if smooth,
//     else of the adjacent edge at that end if smooth, else the face normal; n2 the edge's interface
//     normal if smooth, else the face normal. Edges whose own and both adjacent edges are not smooth or
//     are coplanar are skipped; a face where every edge is skipped is flat. Points outside the face (a
//     boundary luxel, a footprint sub-sample) take the formula as is (the wedges extend outwards).
// Faces of different models never pair. The result is used for the receiver cosine of direct light
// and the cascade gather's level-0 weights only; geometry is untouched.

#include <scene/LuxelSample.h>
#include <scene/SceneFace.h>
#include <scene/builder/FacePolygons.h>
#include <scene/builder/SmoothingAngle.h>

#include <math/vec.h>

#include <cstdint>
#include <span>
#include <vector>

namespace hlradc::scene::builder {

/// Vertices of different faces closer than this (world units) are one vertex.
inline constexpr float kVertexWeldDistance = 1.0f / 32.0f;
/// VHLT's NORMAL_EPSILON (mathlib.h) in the edge tests.
inline constexpr double kPhongNormalEpsilon = 0.00001;

/// One polygon edge (vertex j to j + 1, in the face's winding) of a face, for its Phong normals.
struct PhongEdge {
    bool smooth{false};
    bool coplanar{false};
    math::Vec3 interface_normal{};
    /// The vertex normals at the edge's start (vertex j) and end (vertex j + 1); meaningful when smooth.
    math::Vec3 vertex_normal[2]{};
};

/// A face's Phong data: its centroid and one PhongEdge per polygon edge; `edges` empty when the face
/// is flat (no lightmap, or no edge bends its normal).
struct PhongFace {
    math::Vec3 centroid{};
    std::vector<PhongEdge> edges;

    [[nodiscard]] bool flat() const noexcept { return edges.empty(); }
};

/// The PhongFace of every face (indexed like `face_polygons.polygons`). `face_model` (FaceRoles::face_model;
/// empty = one model) and `polygons` (world space, FacePolygons) are indexed by face.
/// `smoothing_angle_degrees` <= 0 turns smoothing off (every face flat).
[[nodiscard]] std::vector<PhongFace> phong_faces(const FacePolygons& face_polygons, std::span<const SceneFace> faces,
                                                 std::span<const std::uint32_t> face_model, float smoothing_angle_degrees);

/// The shading normal at point p of a face (its polygon, unit face normal and PhongFace): rule 3
/// above, unit; the face normal for a flat face. Computed in double.
[[nodiscard]] math::Vec3 phong_normal(std::span<const math::Vec3> polygon, const math::Vec3& face_normal,
                                      const PhongFace& phong, const math::Vec3& p);

/// Sets LuxelSample::shading_normal of every sample (luxels and footprint sub-samples) on a face that
/// is not flat (LuxelSample::surface_face(): a continued luxel's neighbour); others keep theirs (zero:
/// flat). A result equal to the sample's normal, or not strictly in front of it, is stored as zero.
void assign_shading_normals(std::span<LuxelSample> samples, const FacePolygons& face_polygons, std::span<const SceneFace> faces,
                            std::span<const PhongFace> phong, unsigned threads = 0);

}  // namespace hlradc::scene::builder
