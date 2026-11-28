#include <cascade/ShadingRecord.h>

#include <cascade/CascadeParams.h>

#include <algorithm>

namespace hlradc::cascade {

bool shading_records_fit(const scene::BakeScene& scene) noexcept {
    if (!shading_records_fit(scene.luxels.size()) || scene.faces.size() >= (std::size_t{1} << kShadingCellFaceBits)) return false;
    for (const scene::SceneFace& s : scene.faces) {
        if (s.has_lightmap() && (s.width > kShadingCellMaxExtent || s.height > kShadingCellMaxExtent)) return false;
    }
    return true;
}

std::uint32_t shading_record(const scene::BakeScene& scene, std::uint32_t occluder, const math::Vec3& point,
                             const math::Vec3& direction) noexcept {
    if (occluder >= scene.occluder_face.size()) return kShadingRecordBlack;
    const std::uint32_t face = scene.occluder_face[occluder];
    if (face >= scene.faces.size()) return kShadingRecordBlack;
    const scene::SceneFace& s = scene.faces[face];
    if (math::dot(s.normal, direction) >= 0.0f) return kShadingRecordBlack;  // back side: opaque black
    if (!s.has_lightmap() || s.chart >= scene.charts.size()) return kShadingRecordBlack;

    // sample_lightmap's lattice coordinates, cell and fractions, then the fractions in 31 steps.
    const float x = std::clamp(math::dot(point, s.lightmap_s) + s.lightmap_offset_u, 0.0f, static_cast<float>(s.width - 1));
    const float y = std::clamp(math::dot(point, s.lightmap_t) + s.lightmap_offset_v, 0.0f, static_cast<float>(s.height - 1));
    const std::int32_t i0 = std::min(static_cast<std::int32_t>(x), std::max(s.width - 2, 0));
    const std::int32_t j0 = std::min(static_cast<std::int32_t>(y), std::max(s.height - 2, 0));
    const float fx = std::clamp(x - static_cast<float>(i0), 0.0f, 1.0f);
    const float fy = std::clamp(y - static_cast<float>(j0), 0.0f, 1.0f);
    const std::uint32_t luxel = s.first_luxel + static_cast<std::uint32_t>(j0 * s.width + i0);
    if (luxel >= kShadingLuxelLimit) return kShadingRecordBlack;  // shading_records_fit keeps this from happening
    return luxel | (quantise_shading_weight(fx) << kShadingLuxelBits) | (quantise_shading_weight(fy) << (kShadingLuxelBits + kShadingWeightBits));
}

math::Vec3 shade_record(const scene::BakeScene& scene, std::span<const math::Vec3> source_irradiance, std::uint32_t record) noexcept {
    if (record == kShadingRecordMiss || record == kShadingRecordBlack) return {};
    const std::uint32_t luxel = record & kShadingLuxelMask;
    if (luxel >= scene.luxels.size()) return {};
    const std::uint32_t face = scene.luxels[luxel].face_index;
    if (face >= scene.faces.size()) return {};
    const scene::SceneFace& s = scene.faces[face];
    const auto local = static_cast<std::int32_t>(luxel - s.first_luxel);
    const std::int32_t i0 = local % s.width;
    const std::int32_t j0 = local / s.width;
    const std::int32_t i1 = std::min(i0 + 1, s.width - 1);
    const std::int32_t j1 = std::min(j0 + 1, s.height - 1);
    const float fx = shading_weight((record >> kShadingLuxelBits) & kShadingWeightSteps);
    const float fy = shading_weight((record >> (kShadingLuxelBits + kShadingWeightBits)) & kShadingWeightSteps);
    const auto at = [&](std::int32_t i, std::int32_t j) -> math::Vec3 {
        const std::size_t index = s.first_luxel + static_cast<std::size_t>(j * s.width + i);
        return index < source_irradiance.size() ? source_irradiance[index] : math::Vec3{};
    };
    const math::Vec3 bottom = at(i0, j0) * (1.0f - fx) + at(i1, j0) * fx;
    const math::Vec3 top = at(i0, j1) * (1.0f - fx) + at(i1, j1) * fx;
    return s.albedo * (bottom * (1.0f - fy) + top * fy) * kInvPi;
}

}  // namespace hlradc::cascade
