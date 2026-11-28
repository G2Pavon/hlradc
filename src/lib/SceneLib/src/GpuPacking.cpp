#include <scene/GpuPacking.h>

#include <parallel/ParallelFor.h>

#include <scene/EmitterSampling.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <string>

namespace hlradc::scene {
namespace {

float cos_degrees(double degrees) noexcept {
    const double c = std::cos(degrees * std::numbers::pi / 180.0);
    return static_cast<float>(std::clamp(c, -1.0, 1.0));
}

}  // namespace

GpuLight to_gpu(const LightSource& l) noexcept {
    GpuLight g;
    g.position = l.position;
    g.type = static_cast<std::uint32_t>(l.type);

    const math::Vec3 unit = math::normalize(l.direction);
    g.direction = math::length_squared(unit) > 0.0f ? unit : math::Vec3{0.0f, 0.0f, -1.0f};

    g.strength = l.strength();

    if (l.type == LightType::Spot) {
        const double inner = std::clamp(static_cast<double>(l.inner_cone_degrees), 0.0, 180.0);
        const double outer = std::clamp(static_cast<double>(l.outer_cone_degrees), inner, 180.0);
        g.cos_inner = cos_degrees(inner);
        g.cos_outer = cos_degrees(outer);
    } else {
        g.cos_inner = -1.0f;
        g.cos_outer = -1.0f;
    }
    return g;
}

std::vector<GpuLuxel> pack_luxels(std::span<const LuxelSample> luxels) {
    std::vector<GpuLuxel> out;
    out.reserve(luxels.size());
    for (const LuxelSample& s : luxels) out.push_back(to_gpu(s));
    return out;
}

std::vector<GpuShadingNormal> pack_shading_normals(std::span<const LuxelSample> luxels) {
    std::vector<GpuShadingNormal> out;
    out.reserve(luxels.size());
    for (const LuxelSample& s : luxels) out.push_back(GpuShadingNormal{s.effective_shading_normal(), 0.0f});
    return out;
}

std::vector<GpuFace> pack_faces(const BakeScene& scene) {
    std::vector<GpuFace> out(scene.faces.size());
    for (std::size_t f = 0; f < scene.faces.size(); ++f) {
        const SceneFace& s = scene.faces[f];
        GpuFace& g = out[f];
        g.normal = s.normal;
        g.albedo = s.albedo;
        if (s.has_lightmap() && s.chart < scene.charts.size()) {
            g.flags = kGpuFaceLightmapped;
            g.first_luxel = s.first_luxel;
            g.size = static_cast<std::uint32_t>(s.width) | (static_cast<std::uint32_t>(s.height) << 16u);
            g.lightmap_s = s.lightmap_s;
            g.lightmap_offset_u = s.lightmap_offset_u;
            g.lightmap_t = s.lightmap_t;
            g.lightmap_offset_v = s.lightmap_offset_v;
        }
    }
    return out;
}

PackedEmitters pack_emitters(const BakeScene& scene) {
    PackedEmitters out;
    for (const math::Vec3& v : scene.emitter_vertices) out.vertices.push_back(GpuPoint{v, 0.0f});
    for (const Emitter& e : scene.emitters) {
        const std::span<const math::Vec3> polygon(scene.emitter_vertices.data() + e.first_vertex, e.vertex_count);
        GpuEmitter g;
        if (e.face_index < scene.faces.size()) {
            g.normal = scene.faces[e.face_index].normal;
        } else {
            math::Vec3 winding{};
            for (std::size_t i = 1; i + 1 < polygon.size(); ++i) {
                winding += math::cross(polygon[i] - polygon[0], polygon[i + 1] - polygon[0]);
            }
            g.normal = math::normalize(winding);
        }
        g.radiance = e.radiance;
        g.first_vertex = e.first_vertex;
        g.vertex_count = e.vertex_count;
        const float area = polygon_area(polygon);
        const std::vector<math::Vec3> points = emitter_points(polygon, emitter_point_count(area));
        g.first_point = static_cast<std::uint32_t>(out.points.size());
        g.point_count = static_cast<std::uint32_t>(points.size());
        g.area = area;
        for (const math::Vec3& p : points) out.points.push_back(GpuPoint{p, 0.0f});
        out.emitters.push_back(g);
    }
    return out;
}

std::vector<std::array<std::uint32_t, 4>> pack_footprint(std::span<const FootprintLuxel> footprint) {
    std::vector<std::array<std::uint32_t, 4>> out;
    out.reserve(footprint.size());
    for (const FootprintLuxel& f : footprint) out.push_back({f.luxel, f.first_sample, f.sample_count, 0u});
    return out;
}

std::vector<GpuLight> pack_lights(std::span<const LightSource> lights) {
    std::vector<GpuLight> out;
    out.reserve(lights.size());
    for (const LightSource& l : lights) out.push_back(to_gpu(l));
    return out;
}

std::vector<GpuIrradiance> pack_irradiance(std::span<const math::Vec3> irradiance) {
    std::vector<GpuIrradiance> out;
    out.reserve(irradiance.size());
    for (const math::Vec3& v : irradiance) out.push_back(GpuIrradiance{v, 0.0f});
    return out;
}

std::vector<math::Vec3> unpack_irradiance(std::span<const GpuIrradiance> texels) {
    std::vector<math::Vec3> out;
    out.reserve(texels.size());
    for (const GpuIrradiance& t : texels) out.push_back(t.rgb);
    return out;
}

std::expected<std::vector<math::Vec3>, BakeError> unpack_irradiance(std::span<const std::byte> raw) {
    if (raw.size() % sizeof(GpuIrradiance) != 0) {
        return std::unexpected(BakeError{BakeErrorCode::Internal,
                                         "irradiance readback is " + std::to_string(raw.size()) +
                                             " bytes, not a whole number of " + std::to_string(sizeof(GpuIrradiance)) +
                                             "-byte texels"});
    }
    std::vector<math::Vec3> out(raw.size() / sizeof(GpuIrradiance));
    parallel::parallel_ranges(out.size(), 0, [&](std::size_t first, std::size_t last) {
        for (std::size_t i = first; i < last; ++i) {
            // memcpy into a local: the source needs no particular alignment.
            GpuIrradiance texel;
            std::memcpy(&texel, raw.data() + i * sizeof(GpuIrradiance), sizeof(GpuIrradiance));
            out[i] = texel.rgb;
        }
    }, 65536);
    return out;
}

std::expected<BakeResult, BakeError> to_bake_result(std::span<const std::byte> raw_irradiance) {
    auto rgb = unpack_irradiance(raw_irradiance);
    if (!rgb) return std::unexpected(std::move(rgb.error()));
    return BakeResult{std::move(*rgb)};
}

}  // namespace hlradc::scene
