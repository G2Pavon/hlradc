#include <scene/builder/OccludersAndEmitters.h>

#include <scene/PhotometricPolicy.h>
#include <scene/LightUnits.h>

#include <bsp/FaceGeometry.h>

namespace hlradc::scene::builder {

Occluders build_occluders(const FacePolygons& face_polygons, std::span<const SceneFace> faces,
                          std::span<const std::uint8_t> occludes) {
    Occluders out;
    out.face_triangles.resize(face_polygons.polygons.size());
    for (std::size_t f = 0; f < face_polygons.polygons.size(); ++f) {
        if (face_polygons.sky[f] != 0 || (f < occludes.size() && occludes[f] == 0)) continue;
        const std::vector<math::Vec3>& polygon = face_polygons.polygons[f];
        const math::Vec3& front = faces[f].normal;
        const auto first = static_cast<std::uint32_t>(out.triangles.size());
        for (std::size_t i = 1; i + 1 < polygon.size(); ++i) {
            const math::Vec3& a = polygon[0];
            const math::Vec3& b = polygon[i];
            const math::Vec3& c = polygon[i + 1];
            const bool flip = math::dot(math::cross(b - a, c - a), front) < 0.0f;
            out.triangles.push_back(flip ? OccluderTriangle{a, c, b} : OccluderTriangle{a, b, c});
            out.triangle_faces.push_back(static_cast<std::uint32_t>(f));
        }
        out.face_triangles[f] = FaceTriangles{first, static_cast<std::uint32_t>(out.triangles.size()) - first};
    }
    return out;
}

Emitters collect_emitters(const bsp::BspFile& bsp, const FacePolygons& face_polygons, const Occluders& occluders,
                          std::span<const std::uint8_t> emits, const TexlightTable& texlights, bool fallback,
                          std::span<const SceneFace> faces, const PhotometricPolicy& policy) {
    Emitters out;
    for (std::uint32_t f = 0; f < face_polygons.polygons.size() && f < faces.size(); ++f) {
        if (face_polygons.sky[f] != 0 || face_polygons.polygons[f].size() < 3 || (f < emits.size() && emits[f] == 0)) continue;
        const auto name = bsp::face_texture_name(bsp, f);
        if (!name) continue;
        // A texture-light entry, else the EMISSIVE_* fallback.
        math::Vec3 value{};
        if (const TexlightEntry* entry = texlights.find(*name)) {
            value = entry->value;
        } else if (fallback && is_emissive_fallback_texture(*name)) {
            value = math::Vec3{kEmissiveFallbackLmu, kEmissiveFallbackLmu, kEmissiveFallbackLmu};
            ++out.fallback_faces;
        }
        if (value.x + value.y + value.z > 0.0f) {
            const math::Vec3 radiance = policy.emission_radiance(value, faces[f].albedo);
            const math::Vec3 lightmap{lmu_to_linear(value.x), lmu_to_linear(value.y), lmu_to_linear(value.z)};
            const FaceTriangles range = f < occluders.face_triangles.size() ? occluders.face_triangles[f] : FaceTriangles{};
            Emitter e{f, range.occludes() ? range.first : 0u, range.occludes() ? range.count : 0u, radiance, lightmap};
            e.first_vertex = static_cast<std::uint32_t>(out.vertices.size());
            e.vertex_count = static_cast<std::uint32_t>(face_polygons.polygons[f].size());
            out.vertices.insert(out.vertices.end(), face_polygons.polygons[f].begin(), face_polygons.polygons[f].end());
            out.emitters.push_back(e);
        }
    }
    return out;
}

}  // namespace hlradc::scene::builder
