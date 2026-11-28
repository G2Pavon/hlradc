#pragma once

// Scene building, stage 5b (BspSceneBuilder; milestone 16 phase 1): BakeScene::smooth_edges, the
// pieces of each lightmapped face's boundary shared with a lightmapped face of the same model that is
// within the smoothing angle or coplanar (scene/SmoothEdges.h). Sharing is THE coplanar shared-edge
// rule of bsp/CoplanarEdges.h (bsp::shared_interval: collinear within kSharedEdgeDistance, overlapping
// by more than kSharedEdgeMinOverlap; T-junctions share their overlap, corner contact nothing),
// which holds for non-coplanar edges too: two faces folded about a line share it. The angle test is
// the Phong stage's (ShadingNormals.h: dot of the normals >= cos(angle), in double); coplanar
// neighbours are listed at any angle setting, including 0 (smoothing off). Candidate pairs come
// from a sweep over the faces' bounding boxes; each face builds its own list (parallel/ParallelFor.h),
// so the result is identical for every thread count.

#include <scene/SmoothEdges.h>
#include <scene/SceneFace.h>
#include <scene/builder/FacePolygons.h>

#include <cstdint>
#include <span>

namespace hlradc::scene::builder {

/// The smooth edges of every lightmapped face (`face_polygons.polygons` in world space, FacePolygons;
/// `faces` and `face_model` (FaceRoles::face_model, empty = one model) indexed by face). Empty
/// when no face has one.
[[nodiscard]] SmoothEdges build_smooth_edges(const FacePolygons& face_polygons, std::span<const SceneFace> faces,
                                             std::span<const std::uint32_t> face_model, float smoothing_angle_degrees,
                                             unsigned threads = 0);

}  // namespace hlradc::scene::builder
