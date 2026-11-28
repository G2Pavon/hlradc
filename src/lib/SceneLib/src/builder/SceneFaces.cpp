#include <scene/builder/SceneFaces.h>

#include <scene/PhotometricPolicy.h>

#include <bsp/FaceGeometry.h>

#include <algorithm>
#include <functional>
#include <set>

namespace hlradc::scene::builder {

namespace {

/// The frame of a chart: its first face's lattice (normal, lattice axes and offsets, origin, steps),
/// tangent = normalized step_u, luxel_spacing = the longer step.
ChartFrame chart_frame(const bsp::LightmapLattice& l) {
    ChartFrame c;
    c.normal = l.normal;
    c.tangent = math::normalize(l.step_u);
    c.lattice_s = l.u_axis;
    c.lattice_s0 = l.u_offset;
    c.lattice_t = l.v_axis;
    c.lattice_t0 = l.v_offset;
    c.origin = l.origin;
    c.step_u = l.step_u;
    c.step_v = l.step_v;
    c.luxel_spacing = std::max(math::length(l.step_u), math::length(l.step_v));
    return c;
}

}  // namespace

std::vector<ChartFrame> chart_frames(const bsp::ChartPartition& charts, std::span<const math::Vec3> face_origins) {
    std::vector<ChartFrame> out;
    out.reserve(charts.charts.size());
    for (const bsp::LightmapChart& chart : charts.charts) {
        const std::uint32_t first = chart.faces.empty() ? 0 : chart.faces.front();
        const bool moved = first < face_origins.size() && face_origins[first] != math::Vec3{};
        out.push_back(chart_frame(moved ? bsp::translated(chart.lattice, face_origins[first]) : chart.lattice));
    }
    return out;
}

std::expected<std::vector<SceneFace>, bsp::BspError> build_scene_faces(const bsp::BspFile& bsp, const bsp::ChartPartition& charts,
                                                                      const PhotometricPolicy& policy,
                                                                      std::vector<std::string>& warnings) {
    std::vector<SceneFace> faces(bsp.faces.size());
    std::set<std::string, std::less<>> unknown_textures;
    // Albedo: per texel scale * transfer(palette/255), averaged (VHLT: 0.7, ^1.76; Modern: 0.85, exact sRGB EOTF),
    // once per texture.
    const auto reflectivities =
        bsp::texture_reflectivities(bsp, policy.reflectivity_gamma, policy.reflectivity_scale, policy.srgb_albedo);
    for (std::uint32_t f = 0; f < bsp.faces.size(); ++f) {
        const auto normal = bsp::face_normal(bsp, f);
        if (!normal) return std::unexpected(normal.error());
        SceneFace& surface = faces[f];
        surface.normal = *normal;
        surface.chart = charts.face_chart[f] == bsp::kNoLightmapChart ? kNoChart : charts.face_chart[f];
        const auto color = bsp::face_texture_reflectivity(bsp, f, reflectivities);
        surface.albedo = color ? *color : math::Vec3{policy.default_albedo, policy.default_albedo, policy.default_albedo};
        if (!color && surface.chart != kNoChart) {
            unknown_textures.insert(std::string(bsp::face_texture_name(bsp, f).value_or("<unnamed>")));
        }
    }
    if (!unknown_textures.empty()) {
        // One summary: maps that reference external WADs would otherwise warn once per texture.
        std::string names;
        std::size_t listed = 0;
        for (const std::string& name : unknown_textures) {
            if (listed++ == 3) {
                names += ", ...";
                break;
            }
            names += (names.empty() ? "'" : ", '") + name + "'";
        }
        warnings.push_back(std::to_string(unknown_textures.size()) + " lightmapped texture(s) not embedded in the BSP (" +
                           names + "): their reflectance is unknown, the default albedo is used");
    }
    return faces;
}

}  // namespace hlradc::scene::builder
