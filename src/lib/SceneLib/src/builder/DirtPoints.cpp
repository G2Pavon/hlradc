#include <scene/builder/DirtPoints.h>

#include <scene/builder/LuxelValidity.h>

#include <math/dvec.h>

#include <algorithm>
#include <cstdint>

namespace hlradc::scene::builder {

namespace {

/// Whether `p` (on face f's boundary) lies on one of f's smooth-edge pieces (within 0.01 units).
bool on_smooth_piece(const SmoothEdges& smooth_edges, std::size_t f, const math::DVec3& p) {
    constexpr double kOnPieceTolerance = 0.01;
    for (const SmoothEdgePiece& e : smooth_edges.of_face(f)) {
        const math::DVec3 a{e.start.x, e.start.y, e.start.z}, b{e.end.x, e.end.y, e.end.z};
        const math::DVec3 ab = b - a, ap = p - a;
        const double len2 = math::dot(ab, ab);
        const double t = len2 > 0.0 ? std::clamp(math::dot(ap, ab) / len2, 0.0, 1.0) : 0.0;
        const math::DVec3 d = ap - ab * t;
        if (math::dot(d, d) <= kOnPieceTolerance * kOnPieceTolerance) return true;
    }
    return false;
}

}  // namespace

std::vector<DirtPoint> nearest_dirt_points(std::span<const PlanarPolygon> polygons, std::span<const SceneFace> faces,
                                           std::span<const LuxelSample> luxels, const SmoothEdges& smooth_edges) {
    std::vector<DirtPoint> points;
    const std::size_t face_count = std::min(faces.size(), polygons.size());
    for (std::size_t f = 0; f < face_count; ++f) {
        const SceneFace& surface = faces[f];
        if (!surface.has_lightmap() || polygons[f].empty()) continue;
        const auto count = static_cast<std::size_t>(surface.width) * static_cast<std::size_t>(surface.height);
        for (std::size_t k = 0; k < count; ++k) {
            const std::uint32_t l = surface.first_luxel + static_cast<std::uint32_t>(k);
            const LuxelSample& luxel = luxels[l];
            if (luxel.valid) continue;
            const math::DVec3 lattice{luxel.position.x, luxel.position.y, luxel.position.z};
            const auto [edge, distance] = closest_point_on_polygon(polygons[f], lattice);
            // Covered (its lattice point inside its face, under a brush on it): no point; its factor is dilated.
            if (distance <= 0.0) continue;
            // Past a continuing edge (coplanar or a smooth fold): no crease there.
            if (on_smooth_piece(smooth_edges, f, edge)) continue;
            // Off the boundary, kFacePointInset into the face along the way back from the lattice point.
            const math::DVec3 p = edge + (edge - lattice) * (kFacePointInset / distance);
            points.push_back({l, math::Vec3{static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)}});
        }
    }
    return points;
}

}  // namespace hlradc::scene::builder
