#include <scene/builder/LuxelPlacement.h>

namespace hlradc::scene::builder {

std::expected<std::vector<LuxelSample>, bsp::BspError> place_luxels(const bsp::FaceLuxelGeometry& reconstructor,
                                                                   const bsp::MapLuxelRects& extraction,
                                                                   const bsp::ChartPartition& charts,
                                                                   std::span<SceneFace> faces,
                                                                   std::span<const math::Vec3> face_origins) {
    std::vector<LuxelSample> luxels;
    luxels.reserve(extraction.positions.size());
    std::size_t at = 0;
    for (const bsp::FaceLuxelRect& grid : extraction.rects) {
        SceneFace& surface = faces[grid.face_index];
        const std::uint32_t chart = surface.chart;
        // Lattice coordinates in the chart's numbering: the face's own, mapped by its integer
        // transform (whole-luxel shift, 90-degree rotation or mirror of the texture).
        const bsp::LatticeTransform transform = charts.face_transform[grid.face_index];
        surface.first_luxel = static_cast<std::uint32_t>(luxels.size());
        const auto origin = transform.apply(grid.rect.min_s, grid.rect.min_t);
        surface.min_u = origin[0];
        surface.min_v = origin[1];
        surface.width = grid.rect.width;
        surface.height = grid.rect.height;
        // The face's own lightmap indexing (its texture axes), for reading it at a ray hit, moved
        // with the face when its brush model is drawn at an origin.
        const math::Vec3 offset = grid.face_index < face_origins.size() ? face_origins[grid.face_index] : math::Vec3{};
        auto own = reconstructor.lattice(grid.face_index);
        if (!own) return std::unexpected(own.error());
        if (offset != math::Vec3{}) *own = bsp::translated(*own, offset);
        surface.lightmap_s = own->u_axis;
        surface.lightmap_offset_u = own->u_offset - static_cast<float>(grid.rect.min_s);
        surface.lightmap_t = own->v_axis;
        surface.lightmap_offset_v = own->v_offset - static_cast<float>(grid.rect.min_t);
        const auto width = static_cast<std::uint32_t>(grid.rect.width);
        for (std::uint32_t k = 0; k < grid.luxel_count(); ++k, ++at) {
            // Only a real offset is added: -0 + 0 would turn a stored -0 coordinate into +0.
            const math::Vec3& stored = extraction.positions[at];
            LuxelSample luxel{offset == math::Vec3{} ? stored : stored + offset, grid.normal, grid.face_index};
            luxel.chart = chart;
            const auto uv = transform.apply(grid.rect.min_s + static_cast<std::int32_t>(k % width),
                                            grid.rect.min_t + static_cast<std::int32_t>(k / width));
            luxel.lattice_u = uv[0];
            luxel.lattice_v = uv[1];
            luxels.push_back(luxel);
        }
    }
    return luxels;
}

}  // namespace hlradc::scene::builder
