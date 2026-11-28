#include <scene/builder/FacePolygons.h>

#include <bsp/FaceGeometry.h>

#include <algorithm>

namespace hlradc::scene::builder {

std::expected<FacePolygons, bsp::BspError> build_face_polygons(const bsp::BspFile& bsp, std::span<const SceneFace> faces,
                                                               std::span<const math::Vec3> face_origins) {
    FacePolygons out;
    out.sky.assign(bsp.faces.size(), 0);
    out.polygons.resize(bsp.faces.size());
    for (std::uint32_t f = 0; f < bsp.faces.size(); ++f) {
        const auto sky = bsp::is_sky_face(bsp, f);
        if (!sky) return std::unexpected(sky.error());
        out.sky[f] = *sky ? 1 : 0;
        const bool lightmapped = f < faces.size() && faces[f].has_lightmap();
        if (*sky && !lightmapped) continue;
        auto polygon = bsp::face_polygon(bsp, f);
        if (!polygon) return std::unexpected(polygon.error());
        if (f < face_origins.size() && face_origins[f] != math::Vec3{}) {
            for (math::Vec3& v : *polygon) v = v + face_origins[f];
        }
        out.polygons[f] = std::move(*polygon);
    }
    return out;
}

PlanarPolygon planar_polygon(std::span<const math::Vec3> polygon) {
    PlanarPolygon out;
    out.vertices.reserve(polygon.size());
    for (const math::Vec3& v : polygon) out.vertices.push_back(math::to_dvec3(v));
    const std::vector<math::DVec3>& p = out.vertices;
    for (std::size_t k = 1; k + 1 < p.size(); ++k) {
        out.winding_normal = out.winding_normal + math::cross(p[k] - p[0], p[k + 1] - p[0]);
    }
    return out;
}

std::vector<PlanarPolygon> lightmapped_polygons(const FacePolygons& face_polygons, std::span<const SceneFace> faces) {
    std::vector<PlanarPolygon> out(faces.size());
    const std::size_t count = std::min(faces.size(), face_polygons.polygons.size());
    for (std::size_t f = 0; f < count; ++f) {
        if (faces[f].has_lightmap()) out[f] = planar_polygon(face_polygons.polygons[f]);
    }
    return out;
}

}  // namespace hlradc::scene::builder
