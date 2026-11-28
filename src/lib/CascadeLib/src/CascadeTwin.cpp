#include <cascade/CascadeTwin.h>

#include <cascade/ShadingRecord.h>

#include <scene/SampleScene.h>

#include <bvh/BvhConstants.h>
#include <bvh/BvhTraversal.h>
#include <scene/LuxelSample.h>

#include <math/ray.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>

namespace hlradc::cascade {
namespace {

using math::Vec3;

/// Some orthonormal frame around a unit normal (for luxels without a chart).
TangentFrame frame_around(const Vec3& normal) {
    const Vec3 helper = std::abs(normal.z) < 0.9f ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
    const Vec3 tangent = math::normalize(math::cross(helper, normal));
    return TangentFrame{tangent, math::cross(normal, tangent), normal};
}

/// A cascade hit's radiance: through its shading record when the inputs ask for it (the GPU's
/// BakeSettings::shading_records), else hit_radiance.
Vec3 cascade_hit_radiance(const TraceInputs& in, std::uint32_t occluder, const Vec3& point, const Vec3& direction) noexcept {
    if (in.shading_records) return shade_record(in.scene, in.source_irradiance, shading_record(in.scene, occluder, point, direction));
    return hit_radiance(in, occluder, point, direction);
}

/// trace_interval of a hybrid corner probe for link `link`, its near field given.
TracedSegment corner_hybrid_sample(const TraceInputs& in, const CascadeLayout& layout, std::uint32_t probe,
                                    std::uint32_t bin, std::uint32_t link, const TracedSegment& near) {
    const SegmentRay segment = interval_ray(in.scene, layout, 0, probe, bin, link, 0);
    const auto hit = bvh::nearest_hit(in.bvh, segment.ray, 0.0f, segment.t_max, nullptr, segment.front_only_zone);
    if (hit) {
        const Vec3 l = cascade_hit_radiance(in, hit->source_index, segment.ray.at(hit->t), segment.ray.direction);
        return TracedSegment{near.radiance + l * near.transmittance, 0.0f};
    }
    return TracedSegment{near.radiance, near.transmittance};
}

}  // namespace

Vec3 sample_lightmap(const scene::BakeScene& scene, std::span<const Vec3> source_irradiance, std::uint32_t face,
                     const Vec3& point) noexcept {
    if (face >= scene.faces.size()) return {};
    const scene::SceneFace& s = scene.faces[face];
    if (!s.has_lightmap() || s.chart >= scene.charts.size()) return {};

    // Continuous luxel coordinates inside the face's rectangle (its own lightmap indexing, as
    // GpuFace stores it, so the GPU evaluates the same floats), clamped to it.
    const float x = std::clamp(math::dot(point, s.lightmap_s) + s.lightmap_offset_u, 0.0f, static_cast<float>(s.width - 1));
    const float y = std::clamp(math::dot(point, s.lightmap_t) + s.lightmap_offset_v, 0.0f, static_cast<float>(s.height - 1));
    const std::int32_t i0 = std::min(static_cast<std::int32_t>(x), std::max(s.width - 2, 0));
    const std::int32_t j0 = std::min(static_cast<std::int32_t>(y), std::max(s.height - 2, 0));
    const std::int32_t i1 = std::min(i0 + 1, s.width - 1);
    const std::int32_t j1 = std::min(j0 + 1, s.height - 1);
    const float fx = std::clamp(x - static_cast<float>(i0), 0.0f, 1.0f);
    const float fy = std::clamp(y - static_cast<float>(j0), 0.0f, 1.0f);

    const auto at = [&](std::int32_t i, std::int32_t j) -> Vec3 {
        const std::size_t index = s.first_luxel + static_cast<std::size_t>(j * s.width + i);
        return index < source_irradiance.size() ? source_irradiance[index] : Vec3{};
    };
    const Vec3 bottom = at(i0, j0) * (1.0f - fx) + at(i1, j0) * fx;
    const Vec3 top = at(i0, j1) * (1.0f - fx) + at(i1, j1) * fx;
    return bottom * (1.0f - fy) + top * fy;
}

Vec3 hit_radiance(const TraceInputs& in, std::uint32_t occluder, const Vec3& point, const Vec3& direction) noexcept {
    const scene::BakeScene& scene = in.scene;
    if (occluder >= scene.occluder_face.size()) return {};
    const std::uint32_t face = scene.occluder_face[occluder];
    if (face >= scene.faces.size()) return {};
    const scene::SceneFace& s = scene.faces[face];
    if (math::dot(s.normal, direction) >= 0.0f) return {};  // back side: opaque black

    if (!s.has_lightmap()) return {};  // reflects nothing (emission is direct light, never seen here)
    return s.albedo * sample_lightmap(scene, in.source_irradiance, face, point) * kInvPi;
}

SegmentRay interval_ray(const scene::BakeScene& scene, const CascadeLayout& layout, std::uint32_t level,
                         std::uint32_t probe, std::uint32_t bin, std::uint32_t link, std::uint32_t sub) {
    const ProbeLevel& probes = layout.levels[level];
    const std::uint32_t chart = probes.chart[probe];
    const ChartIntervals& schedule = layout.charts[chart];
    const DirectionTable& dirs = layout.directions;
    const TangentFrame frame = frame_of(scene.charts[chart]);
    const Vec3 lift = frame.normal * scene::kNormalOffsetEpsilon;
    const Interval interval = schedule.interval(level);
    // Level-0 rays leave the surface; a corner probe tracing to infinity (CascadeLayout::corner_kind)
    // has unit rays, whose front-only zone is the world one (as a chart whose top level is 0).
    const bool corner_top = level == 0 && level != schedule.top_level && traces_to_infinity(layout, level, probe);
    const float front_only_zone = level == 0 ? (corner_top ? bvh::kFrontOnlyZone : schedule.level0_front_only_zone) : 0.0f;

    // Where the parent bin's segment on the level below ended (with jittered directions, the end
    // direction of that segment is this probe's pattern: jitter_pattern).
    const bool flagged = level == 0 && probe < layout.corner_kind.size() && layout.corner_kind[probe] != 0;
    const std::uint32_t own =
        flagged ? corner_pattern(layout.corner_key[probe], dirs.patterns)
                : spatial_jitter_pattern(chart, level, probes.block_u[probe], probes.block_v[probe], probe, dirs.patterns);
    Vec3 start = probes.position[probe] + lift;
    if (level > 0) start += frame.to_world(dirs.center_at(level - 1, bin / kBranching, own)) * interval.begin;

    if (level != schedule.top_level && !corner_top) {
        // The segment itself is the (unnormalised) ray direction, t in [0, 1]: no sqrt or
        // division, whose GPU rounding is not specified, so the GPU traces the very same ray.
        const std::uint32_t upper = probes.upper[probe][link];
        const ProbeLevel& upper_level = layout.levels[level + 1];
        const std::uint32_t end_pattern = spatial_jitter_pattern(
            upper_level.chart[upper], level + 1, upper_level.block_u[upper], upper_level.block_v[upper], upper, dirs.patterns);
        const Vec3 end = upper_level.position[upper] + lift + frame.to_world(dirs.center_at(level, bin, end_pattern)) * interval.end;
        return SegmentRay{math::Ray{start, end - start}, front_only_zone, 1.0f, false};
    }
    // A corner probe's sub-ray `sub` of a bin is sub-ray sub % m^2 of jittered copy sub / m^2, the
    // copies (corner_pattern + j) mod K (CascadeLayout::corner_copies).
    const std::uint32_t per_copy = dirs.sub_rays * dirs.sub_rays;
    const std::uint32_t copy = flagged ? sub / per_copy : 0;
    const std::uint32_t pattern = copy == 0 || own == kNoPattern ? own : (own + copy) % dirs.patterns;
    return SegmentRay{math::Ray{start, frame.to_world(dirs.at(level, bin, sub % per_copy, pattern))}, front_only_zone,
                       std::numeric_limits<float>::infinity(), true};
}

SegmentRay corner_near_ray(const scene::BakeScene& scene, const CascadeLayout& layout, std::uint32_t probe,
                            std::uint32_t bin, std::uint32_t sub) {
    const ProbeLevel& cells = layout.levels[0];
    const std::uint32_t chart = cells.chart[probe];
    const DirectionTable& dirs = layout.directions;
    const TangentFrame frame = frame_of(scene.charts[chart]);
    const Vec3 start = cells.position[probe] + frame.normal * scene::kNormalOffsetEpsilon;
    const std::uint32_t own = corner_pattern(layout.corner_key[probe], dirs.patterns);
    const std::uint32_t per_copy = dirs.sub_rays * dirs.sub_rays;
    const std::uint32_t copy = sub / per_copy;
    const std::uint32_t pattern = copy == 0 || own == kNoPattern ? own : (own + copy) % dirs.patterns;
    return SegmentRay{math::Ray{start, frame.to_world(dirs.at(0, bin, sub % per_copy, pattern))}, bvh::kFrontOnlyZone,
                       layout.charts[chart].interval(0).end, false};
}

TracedSegment corner_near_field(const TraceInputs& in, const CascadeLayout& layout, std::uint32_t probe, std::uint32_t bin) {
    const std::uint32_t rays = layout.directions.sub_rays * layout.directions.sub_rays;
    const std::uint32_t copies = layout.corner_copies;
    Vec3 radiance{};
    std::uint32_t escaped = 0;
    for (std::uint32_t s = 0; s < rays * copies; ++s) {
        const SegmentRay r = corner_near_ray(in.scene, layout, probe, bin, s);
        const auto hit = bvh::nearest_hit(in.bvh, r.ray, 0.0f, r.t_max, nullptr, r.front_only_zone);
        if (hit) {
            radiance += cascade_hit_radiance(in, hit->source_index, r.ray.at(hit->t), r.ray.direction);
        } else {
            ++escaped;
        }
    }
    // 1 / m^2 as uploaded (CascadePushConstants::inv_rays_per_bin), then 1 / copies, a power of two.
    const float inv_rays = 1.0f / static_cast<float>(rays);
    Vec3 j = radiance * inv_rays;
    float beta = static_cast<float>(escaped) * inv_rays;
    if (copies > 1) {
        const float inv_copies = std::ldexp(1.0f, -std::countr_zero(copies));
        j = j * inv_copies;
        beta = beta * inv_copies;
    }
    return TracedSegment{j, beta};
}

TracedSegment trace_interval(const TraceInputs& in, const CascadeLayout& layout, std::uint32_t level,
                              std::uint32_t probe, std::uint32_t bin, std::uint32_t link) {
    if (is_corner_hybrid(layout, level, probe) && !traces_to_infinity(layout, level, probe)) {
        return corner_hybrid_sample(in, layout, probe, bin, link, corner_near_field(in, layout, probe, bin));
    }
    const SegmentRay first = interval_ray(in.scene, layout, level, probe, bin, link, 0);
    if (!first.top) {
        const auto hit = bvh::nearest_hit(in.bvh, first.ray, 0.0f, first.t_max, nullptr, first.front_only_zone);
        if (hit) return TracedSegment{cascade_hit_radiance(in, hit->source_index, first.ray.at(hit->t), first.ray.direction), 0.0f};
        return TracedSegment{Vec3{}, 1.0f};
    }

    const std::uint32_t rays = layout.directions.sub_rays * layout.directions.sub_rays;
    const std::uint32_t copies = is_corner_probe(layout, level, probe) ? layout.corner_copies : 1;
    Vec3 radiance{};
    for (std::uint32_t s = 0; s < rays * copies; ++s) {
        const SegmentRay r = s == 0 ? first : interval_ray(in.scene, layout, level, probe, bin, link, s);
        const auto hit = bvh::nearest_hit(in.bvh, r.ray, 0.0f, r.t_max, nullptr, r.front_only_zone);
        radiance += hit ? cascade_hit_radiance(in, hit->source_index, r.ray.at(hit->t), r.ray.direction) : in.scene.sky_radiance;
    }
    // The mean: 1 / m^2 as uploaded (CascadePushConstants::inv_rays_per_bin), then 1 / copies, a power of
    // two (exact on the GPU too).
    Vec3 mean = radiance * (1.0f / static_cast<float>(rays));
    if (copies > 1) mean = mean * std::ldexp(1.0f, -std::countr_zero(copies));
    return TracedSegment{mean, 0.0f};
}

std::size_t merge_outputs_per_probe(std::uint32_t level) noexcept {
    return level == 0 ? 1u : bins_at(level) / kBranching;
}

std::vector<Vec3> merge_level(const TraceInputs& in, const CascadeLayout& layout, std::uint32_t level,
                              std::span<const Vec3> upper, std::uint32_t probe_first, std::uint32_t probe_count) {
    const ProbeLevel& probes = layout.levels[level];
    const std::uint32_t bins = bins_at(level);
    const std::size_t outputs = merge_outputs_per_probe(level);
    std::vector<Vec3> out(static_cast<std::size_t>(probe_count) * outputs, Vec3{});

    // I_n(p, b): merged radiance of one bin, summed over the links in order k = 0..3.
    const auto bin_radiance = [&](std::uint32_t p, std::uint32_t b) {
        if (traces_to_infinity(layout, level, p)) return trace_interval(in, layout, level, p, b, 0).radiance;
        // A hybrid corner probe's near field, once per bin (milestone 21).
        const bool hybrid = is_corner_hybrid(layout, level, p);
        const TracedSegment near = hybrid ? corner_near_field(in, layout, p, b) : TracedSegment{};
        Vec3 radiance{};
        for (std::uint32_t k = 0; k < 4; ++k) {
            const std::uint32_t q = probes.upper[p][k];
            if (q == kNoProbe) continue;
            const TracedSegment sample = hybrid ? corner_hybrid_sample(in, layout, p, b, k, near) : trace_interval(in, layout, level, p, b, k);
            const Vec3 beyond = upper[static_cast<std::size_t>(q) * bins + b];
            radiance += (sample.radiance + beyond * sample.transmittance) * probes.upper_weight[p][k];
        }
        return radiance;
    };

    const DirectionTable& dirs = layout.directions;
    for (std::uint32_t i = 0; i < probe_count; ++i) {
        const std::uint32_t p = probe_first + i;
        if (level == 0) {
            // Cosine integral over the level-0 bins, in bin order (about the cell's shading normal).
            Vec3 e{};
            for (std::uint32_t b = 0; b < kBaseBins; ++b) e += bin_radiance(p, b) * layout.level0_weight(p, b);
            out[i] = e;
            continue;
        }
        // Pre-average the 4 children of every level-(n - 1) bin (siblings are adjacent), weighted
        // by their share of the parent's projected solid angle, in child order.
        const float* share = &dirs.cosine_share[DirectionTable::center_offset(level)];
        for (std::size_t parent = 0; parent < outputs; ++parent) {
            Vec3 sum{};
            for (std::uint32_t c = 0; c < kBranching; ++c) {
                const auto b = static_cast<std::uint32_t>(parent * kBranching + c);
                sum += bin_radiance(p, b) * share[b];
            }
            out[i * outputs + parent] = sum;
        }
    }
    return out;
}

std::vector<Vec3> cpu_gather(const TraceInputs& in, const CascadeLayout& layout) {
    std::vector<Vec3> luxel_irradiance(in.scene.luxels.size(), Vec3{});
    if (layout.levels.empty()) return luxel_irradiance;

    // Top-down: each level reads the one above it.
    std::vector<Vec3> upper;
    for (std::uint32_t n = static_cast<std::uint32_t>(layout.levels.size()); n-- > 0;) {
        upper = merge_level(in, layout, n, upper, 0, static_cast<std::uint32_t>(layout.levels[n].size()));
    }
    for (std::size_t i = 0; i < luxel_irradiance.size(); ++i) {
        luxel_irradiance[i] = upper[layout.probe_of_sample[i]];
    }
    return luxel_irradiance;
}

std::vector<Vec3> cpu_bake(const scene::SampleScene& sample_scene, const bvh::Bvh& bvh, const CascadeLayout& layout,
                                  std::span<const Vec3> direct_irradiance, std::uint32_t bounces, bool shading_records) {
    const scene::BakeScene& scene = sample_scene.scene;
    std::vector<Vec3> source(direct_irradiance.begin(), direct_irradiance.end());
    source.resize(scene.luxels.size());
    // Footprint luxels are the mean of their sub-samples and invalid luxels (inside walls) never
    // feed a bounce with what was traced from them: every source is reconstructed, as VkBaker does
    // after each composition.
    scene::reconstruct_luxels(source, sample_scene);
    std::vector<Vec3> indirect(scene.luxels.size(), Vec3{});
    for (std::uint32_t k = 0; k < bounces; ++k) {
        indirect = cpu_gather(TraceInputs{scene, bvh, source, shading_records}, layout);
        for (std::size_t i = 0; i < source.size(); ++i) {
            source[i] = (i < direct_irradiance.size() ? direct_irradiance[i] : Vec3{}) + indirect[i];
        }
        scene::reconstruct_luxels(source, sample_scene);
    }
    return indirect;
}

std::vector<StratifiedDirection> stratified_hemisphere(std::uint32_t phi_bins, std::uint32_t z_bins) {
    std::vector<StratifiedDirection> out;
    out.reserve(static_cast<std::size_t>(phi_bins) * z_bins);
    const double dphi = 2.0 * std::numbers::pi / static_cast<double>(phi_bins);
    for (std::uint32_t b = 0; b < z_bins; ++b) {
        const double z0 = static_cast<double>(b) / z_bins;
        const double z1 = static_cast<double>(b + 1) / z_bins;
        const double z = (z0 + z1) / 2.0;
        const double r = std::sqrt(1.0 - z * z);
        const auto weight = static_cast<float>(dphi * (z1 * z1 - z0 * z0) / 2.0);
        for (std::uint32_t a = 0; a < phi_bins; ++a) {
            const double phi = dphi * (static_cast<double>(a) + 0.5);
            out.push_back({Vec3{static_cast<float>(r * std::cos(phi)), static_cast<float>(r * std::sin(phi)),
                                static_cast<float>(z)},
                           weight});
        }
    }
    return out;
}

std::vector<Vec3> dense_gather(const TraceInputs& in, std::span<const std::uint32_t> luxels,
                                     std::uint32_t phi_bins, std::uint32_t z_bins) {
    const std::vector<StratifiedDirection> hemisphere = stratified_hemisphere(phi_bins, z_bins);
    std::vector<Vec3> out;
    out.reserve(luxels.size());
    for (const std::uint32_t index : luxels) {
        const scene::LuxelSample& luxel = in.scene.luxels[index];
        const TangentFrame frame = luxel.chart < in.scene.charts.size() ? frame_of(in.scene.charts[luxel.chart])
                                                                 : frame_around(luxel.normal);
        const Vec3 origin = luxel.trace_origin();
        double sum[3] = {0.0, 0.0, 0.0};
        for (const StratifiedDirection& d : hemisphere) {
            const Vec3 direction = frame.to_world(d.local);
            const math::Ray ray{origin, direction};
            const auto hit = bvh::nearest_hit(in.bvh, ray, 0.0f, std::numeric_limits<float>::infinity(), nullptr,
                                              bvh::kFrontOnlyZone);
            const Vec3 radiance = hit ? hit_radiance(in, hit->source_index, ray.at(hit->t), direction)
                                      : in.scene.sky_radiance;
            for (std::size_t k = 0; k < 3; ++k) sum[k] += static_cast<double>(d.weight) * static_cast<double>(radiance[k]);
        }
        out.push_back(Vec3{static_cast<float>(sum[0]), static_cast<float>(sum[1]), static_cast<float>(sum[2])});
    }
    return out;
}

}  // namespace hlradc::cascade
