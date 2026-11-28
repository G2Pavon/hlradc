#include <baker/CascadeResources.h>
#include <baker/Transfer.h>

#include <cascade/GpuCascadePacking.h>
#include <scene/GpuPacking.h>

#include <algorithm>
#include <span>
#include <string>

namespace hlradc::baker {

namespace {

template <typename T>
VulkanExpected<void> upload_into(const VulkanContext& context, std::optional<StorageBuffer>& slot,
                                 std::span<const T> elements, std::string_view what) {
    auto buffer = upload_array<T>(context, elements, what);
    if (!buffer) return std::unexpected(std::move(buffer.error()));
    slot = std::move(*buffer);
    return {};
}

}  // namespace

VulkanExpected<CascadeUpload> upload_cascade(const VulkanContext& context, const scene::BakeScene& scene,
                                             const cascade::CascadeLayout& layout, std::uint32_t node_count) {
    for (const scene::SceneFace& s : scene.faces) {
        if (s.width > 0xFFFF || s.height > 0xFFFF) {
            return vk_invalid("cascade upload: a luxel rectangle wider than 65535 luxels cannot be packed");
        }
    }
    if (layout.charts.size() != scene.charts.size() || layout.probe_of_sample.size() != scene.luxels.size()) {
        return vk_invalid("cascade upload: the layout was not built for this scene");
    }

    const auto faces = scene::pack_faces(scene);
    const auto charts = cascade::pack_charts(scene, layout);
    const auto probes = cascade::pack_probes(layout);
    const auto directions = cascade::pack_directions(layout.directions);

    CascadeUpload up;
    const auto upload = [&]<typename T>(std::optional<StorageBuffer>& slot, std::span<const T> elements,
                                        std::string_view what) { return upload_into<T>(context, slot, elements, what); };
    if (auto r = upload(up.occluder_face, std::span<const std::uint32_t>(scene.occluder_face), "the occluder face map"); !r) return std::unexpected(r.error());
    if (auto r = upload(up.faces, std::span<const scene::GpuFace>(faces), "the faces"); !r) return std::unexpected(r.error());
    if (auto r = upload(up.charts, std::span<const cascade::GpuChart>(charts), "the lightmap charts"); !r) return std::unexpected(r.error());
    if (auto r = upload(up.probes, std::span<const cascade::GpuProbe>(probes.probes), "the cascade probes"); !r) return std::unexpected(r.error());
    if (auto r = upload(up.centers, std::span<const cascade::GpuDirection>(directions.centers), "the bin directions"); !r) return std::unexpected(r.error());
    if (auto r = upload(up.sub_rays, std::span<const cascade::GpuDirection>(directions.sub_rays), "the sub-ray directions"); !r) return std::unexpected(r.error());

    // Record offsets: a level-local running count of the segments each probe traces.
    up.level_records = cascade::traced_segments_per_level(layout);
    std::vector<std::uint32_t> offsets;
    offsets.reserve(probes.probes.size());
    up.level_unbounded_records.assign(layout.levels.size(), 0);
    for (std::uint32_t n = 0; n < layout.levels.size(); ++n) {
        std::uint64_t next = 0;
        for (std::size_t p = 0; p < layout.levels[n].size(); ++p) {
            offsets.push_back(static_cast<std::uint32_t>(next));  // wraps only on uncacheable levels
            const std::uint64_t segments = static_cast<std::uint64_t>(cascade::traced_segments_per_bin(layout, n, p)) * cascade::bins_at(n);
            next += segments;
            if (cascade::traces_to_infinity(layout, n, p)) up.level_unbounded_records[n] += segments;
        }
    }
    if (auto r = upload(up.record_offsets, std::span<const std::uint32_t>(offsets), "the hit-record offsets"); !r) return std::unexpected(r.error());
    up.record_offsets_grouped = primitive_records_packable(0, offsets);
    up.record_first = std::move(offsets);
    if (layout.level0_weight_first.size() != (layout.levels.empty() ? 0 : layout.levels[0].size())) {
        return vk_invalid("cascade upload: the layout has no level-0 weight entry for every cell");
    }
    const auto weights = cascade::pack_level0_weights(layout);
    if (auto r = upload(up.level0_weights, std::span<const std::uint32_t>(weights), "the level-0 weights"); !r) return std::unexpected(r.error());

    up.corner_copies = layout.corner_kind.empty() ? 1u : layout.corner_copies;
    up.corner_hybrid = layout.corner_hybrid;
    up.level_base = probes.level_base;
    for (const cascade::ProbeLevel& level : layout.levels) up.level_probes.push_back(static_cast<std::uint32_t>(level.size()));
    up.sub_base = layout.directions.level_offset;

    const std::uint32_t m = layout.directions.sub_rays;
    up.base.rays_per_bin = m * m;
    up.base.inv_rays_per_bin = 1.0f / static_cast<float>(m * m);  // the CPU reference's factor
    up.base.node_count = node_count;
    up.base.face_count = static_cast<std::uint32_t>(faces.size());
    up.base.occluder_face_count = static_cast<std::uint32_t>(scene.occluder_face.size());
    up.base.luxel_count = static_cast<std::uint32_t>(scene.luxels.size());
    up.base.sky_radiance[0] = scene.sky_radiance.x;
    up.base.sky_radiance[1] = scene.sky_radiance.y;
    up.base.sky_radiance[2] = scene.sky_radiance.z;
    return up;
}

CascadePushConstants level_push(const CascadeUpload& up, std::uint32_t level) {
    CascadePushConstants push = up.base;
    push.level = level;
    push.probe_base = up.level_base[level];
    push.bins = cascade::bins_at(level);
    push.center_base = cascade::DirectionTable::center_offset(level);
    push.parent_center_base = level == 0 ? 0 : cascade::DirectionTable::center_offset(level - 1);
    push.sub_base = up.sub_base[level];
    push.upper_base = level + 1 < up.level_base.size() ? up.level_base[level + 1] : 0;
    return push;
}

std::uint64_t rays_per_merged_probe(const CascadeUpload& up, std::uint32_t level) {
    // Level 0's corner probes trace corner_copies times the top level's sub-rays (milestone 19 C2).
    const std::uint32_t copies = level == 0 ? up.corner_copies : 1u;
    // A hybrid corner probe (milestone 21) traces its near rays and its links.
    const std::uint32_t hybrid_links = level == 0 && up.corner_hybrid ? 4u : 0u;
    return static_cast<std::uint64_t>(cascade::bins_at(level)) * std::max<std::uint32_t>(4u, up.base.rays_per_bin * copies + hybrid_links);
}

}  // namespace hlradc::baker
