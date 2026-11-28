#include <cascade/AoTwins.h>

#include <bvh/BvhConstants.h>
#include <bvh/BvhTraversal.h>
#include <scene/EdgeConsensus.h>
#include <scene/FitTypes.h>
#include <scene/LuxelDilation.h>
#include <scene/LuxelSample.h>
#include <parallel/ParallelFor.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>

namespace hlradc::cascade {

using math::Vec3;

namespace {

bool misses(const bvh::Bvh& bvh, const SegmentRay& r) {
    return bvh.nodes.empty() || !bvh::occluded(bvh, r.ray, 0.0f, r.t_max, nullptr, r.front_only_zone);
}

/// corner_near_field's beta: the share of a corner probe's near rays of `bin` (over [0, t0]) that escape,
/// escaped * (1 / m^2) then * 1 / copies, as the kernels compute it.
float near_escape(const scene::BakeScene& scene, const bvh::Bvh& bvh, const CascadeLayout& layout, std::uint32_t cell, std::uint32_t bin) {
    const std::uint32_t per_copy = layout.directions.sub_rays * layout.directions.sub_rays;
    const std::uint32_t copies = layout.corner_copies;
    std::uint32_t escaped = 0;
    for (std::uint32_t s = 0; s < per_copy * copies; ++s) escaped += misses(bvh, corner_near_ray(scene, layout, cell, bin, s)) ? 1u : 0u;
    float beta = static_cast<float>(escaped) * (1.0f / static_cast<float>(per_copy));
    if (copies > 1) beta = beta * std::ldexp(1.0f, -std::countr_zero(copies));
    return beta;
}

/// V per scene luxel: its cell's, a footprint luxel the mean of its sub-samples' cells (what the resolve
/// does to the composed values; footprint_samples order).
std::vector<float> luxel_near_visibility(const scene::SampleScene& sample_scene, const CascadeLayout& layout, std::span<const float> cell_v) {
    std::vector<float> v(sample_scene.luxel_count, 1.0f);
    for (std::size_t l = 0; l < v.size(); ++l) v[l] = cell_v[layout.probe_of_sample[l]];
    for (const scene::FootprintLuxel& fl : sample_scene.footprint_luxels) {
        double sum = 0.0;
        for (std::uint32_t q = fl.first_sample; q < fl.first_sample + fl.sample_count; ++q) sum += cell_v[layout.probe_of_sample[q]];
        v[fl.luxel] = static_cast<float>(sum / fl.sample_count);
    }
    return v;
}

std::uint32_t lowbias32(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

bool fitted_face(const scene::BakeScene& scene, std::uint32_t f) {
    const scene::FitTopology& topo = scene.fit_topology;
    return f < topo.group_of_face.size() && topo.group_of_face[f] != scene::kNoFitGroup && topo.fine_face[f] == 0;
}

bool is_zero(const Vec3& v) { return v.x == 0.0f && v.y == 0.0f && v.z == 0.0f; }

/// A point at `position` of a face (`face_normal`) with shading normal `shading` (zero: flat): the frame about
/// the shading normal (Duff et al. 2017, in double), turned about it by the angle `key` hashes to (`turned`; -ao
/// dirt's points are not turned).
AoPoint make_point(const Vec3& position, const Vec3& face_normal, const Vec3& shading, float distance, std::uint32_t key,
                   bool turned = true) {
    const Vec3 n = is_zero(shading) ? face_normal : shading;
    const double nx = n.x, ny = n.y, nz = n.z;
    const double s = nz >= 0.0 ? 1.0 : -1.0;
    const double a = -1.0 / (s + nz);
    const double c = nx * ny * a;
    const double t[3] = {1.0 + s * nx * nx * a, s * c, -s * nx};
    const double b[3] = {c, s + ny * ny * a, -ny};
    const double turn = turned ? static_cast<double>(lowbias32(key) >> 8) * (2.0 * std::numbers::pi / 16777216.0) : 0.0;
    const double co = turned ? std::cos(turn) : 1.0, si = turned ? std::sin(turn) : 0.0;
    AoPoint p;
    p.origin = position + face_normal * scene::kNormalOffsetEpsilon;
    p.distance = distance;
    p.tangent = Vec3{static_cast<float>(t[0] * co + b[0] * si), static_cast<float>(t[1] * co + b[1] * si), static_cast<float>(t[2] * co + b[2] * si)};
    p.bitangent = Vec3{static_cast<float>(b[0] * co - t[0] * si), static_cast<float>(b[1] * co - t[1] * si), static_cast<float>(b[2] * co - t[2] * si)};
    p.normal = n;
    p.face_normal = face_normal;
    return p;
}

/// Points made per range of scene luxels on the pool, each range's in its own slot, joined in luxel order: the
/// same list for every thread count. `points_of(l, out)` appends luxel l's.
template <class F>
std::vector<AoPoint> points_by_luxel(std::size_t luxels, F&& points_of) {
    constexpr std::size_t kLuxelsPerRange = 8192;
    std::vector<std::vector<AoPoint>> slots((luxels + kLuxelsPerRange - 1) / kLuxelsPerRange);
    parallel::parallel_ranges(luxels, 0, [&](std::size_t first, std::size_t last) {
        std::vector<AoPoint>& out = slots[first / kLuxelsPerRange];
        for (std::size_t l = first; l < last; ++l) points_of(static_cast<std::uint32_t>(l), out);
    }, kLuxelsPerRange);
    std::size_t total = 0;
    for (const auto& slot : slots) total += slot.size();
    std::vector<AoPoint> points;
    points.reserve(total);
    for (const auto& slot : slots) points.insert(points.end(), slot.begin(), slot.end());
    return points;
}

}  // namespace

// ---- -ao low ----

NearSums cell_near_sums(const scene::BakeScene& scene, const bvh::Bvh& bvh, const CascadeLayout& layout, std::uint32_t cell) {
    const ProbeLevel& cells = layout.levels[0];
    NearSums sums;
    if (traces_to_infinity(layout, 0, cell)) {
        // Its records run to infinity: the near field is its own near rays over [0, t0], always traced.
        if (!is_corner_probe(layout, 0, cell)) return sums;
        for (std::uint32_t b = 0; b < kBaseBins; ++b) {
            const float w = layout.level0_weight(cell, b);
            const float escaped = near_escape(scene, bvh, layout, cell, b);
            sums.total = sums.total + w;
            sums.clear = sums.clear + w * escaped;
        }
        return sums;
    }
    // The merge's transmittance: 1 or 0 for a plain cell's segment, beta or 0 for a hybrid corner probe's.
    const bool hybrid = is_corner_hybrid(layout, 0, cell);
    for (std::uint32_t b = 0; b < kBaseBins; ++b) {
        const float weight = layout.level0_weight(cell, b);
        const float beta = hybrid ? near_escape(scene, bvh, layout, cell, b) : 1.0f;
        for (std::uint32_t k = 0; k < 4; ++k) {
            if (cells.upper[cell][k] == kNoProbe) continue;
            const float w = weight * cells.upper_weight[cell][k];
            const float t = misses(bvh, interval_ray(scene, layout, 0, cell, b, k, 0)) ? beta : 0.0f;
            sums.total = sums.total + w;
            sums.clear = sums.clear + w * t;
        }
    }
    return sums;
}

float near_visibility(const NearSums& sums) noexcept { return sums.total > 0.0f ? sums.clear / sums.total : 1.0f; }

// ---- -ao high ----

std::vector<std::uint8_t> ao_flagged_luxels(const scene::SampleScene& sample_scene, std::span<const float> luxel_v, float below) {
    const scene::BakeScene& scene = sample_scene.scene;
    std::vector<std::uint8_t> flagged(sample_scene.luxel_count, 0);
    for (std::size_t l = 0; l < flagged.size(); ++l) {
        const scene::LuxelSample& lx = scene.luxels[l];
        if (lx.chart >= scene.charts.size()) continue;
        flagged[l] = (!lx.valid || lx.continued() || luxel_v[l] < below) ? 1 : 0;
    }
    for (const scene::FootprintLuxel& fl : sample_scene.footprint_luxels) {
        if (scene.luxels[fl.luxel].chart < scene.charts.size()) flagged[fl.luxel] = 1;
    }
    return flagged;
}

std::vector<Vec3> ao_directions(std::uint32_t rays) {
    const std::uint32_t rings = rays >= 64 ? 8 : 4;
    const std::uint32_t around = std::max<std::uint32_t>(1, rays / rings);
    std::vector<Vec3> d;
    d.reserve(static_cast<std::size_t>(rings) * around);
    for (std::uint32_t i = 0; i < rings; ++i) {
        for (std::uint32_t j = 0; j < around; ++j) {
            const double u = (i + 0.5) / rings;
            const double phi = 2.0 * std::numbers::pi * (j + 0.5) / around;
            const double r = std::sqrt(u);
            d.push_back(Vec3{static_cast<float>(r * std::cos(phi)), static_cast<float>(r * std::sin(phi)), static_cast<float>(std::sqrt(1.0 - u))});
        }
    }
    return d;
}

std::vector<AoPoint> ao_sample_points(const scene::SampleScene& sample_scene, const AoSettings& settings) {
    const scene::BakeScene& scene = sample_scene.scene;
    std::vector<const scene::FootprintLuxel*> footprint_of(sample_scene.luxel_count, nullptr);
    for (const scene::FootprintLuxel& fl : sample_scene.footprint_luxels) footprint_of[fl.luxel] = &fl;
    return points_by_luxel(sample_scene.luxel_count, [&](std::uint32_t l, std::vector<AoPoint>& out) {
        if (scene.luxels[l].chart >= scene.charts.size()) return;
        const auto add_sample = [&](std::uint32_t q) {
            const scene::LuxelSample& s = scene.luxels[q];
            AoPoint point = make_point(s.position, s.normal, s.shading_normal, settings.distance, q * 16u + 0x9e3779b9u);
            point.luxel = l;
            point.sub = kAoSamplePoint;
            point.sample = q;
            out.push_back(point);
        };
        if (const scene::FootprintLuxel* fl = footprint_of[l]) {
            for (std::uint32_t q = fl->first_sample; q < fl->first_sample + fl->sample_count; ++q) add_sample(q);
        } else {
            add_sample(l);
        }
    });
}

std::vector<AoPoint> ao_support_points(const scene::SampleScene& sample_scene, std::span<const std::uint8_t> flagged, const AoSettings& settings) {
    const scene::BakeScene& scene = sample_scene.scene;
    return points_by_luxel(sample_scene.luxel_count, [&](std::uint32_t l, std::vector<AoPoint>& out) {
        if (flagged[l] == 0) return;
        const scene::LuxelSample& lx = scene.luxels[l];
        const std::uint32_t mask = fitted_face(scene, lx.face_index) ? (scene.fit_topology.cell_visible[l] & 0xFFFFu) : 0u;
        const Vec3 face_normal = mask != 0 ? scene.faces[lx.face_index].normal : Vec3{};
        for (int bit = 0; bit < 16; ++bit) {
            if ((mask & (1u << bit)) == 0) continue;
            const Vec3 p = scene::fit_subpoint(scene.charts[lx.chart], lx, bit % scene::kFitGrid, bit / scene::kFitGrid);
            AoPoint point = make_point(p, face_normal, scene.fit_topology.cell_shading[l], settings.distance, l * 16u + static_cast<std::uint32_t>(bit));
            point.luxel = l;
            point.sub = static_cast<std::uint8_t>(bit);
            out.push_back(point);
        }
    });
}

std::vector<float> ao_sample_luxel_visibility(const scene::SampleScene& sample_scene, std::span<const AoPoint> points, std::span<const float> point_v) {
    std::vector<float> v(sample_scene.luxel_count, 1.0f);
    for (std::size_t i = 0; i < points.size();) {
        const std::uint32_t l = points[i].luxel;
        std::size_t end = i;
        double sum = 0.0;
        while (end < points.size() && points[end].luxel == l) sum += point_v[end++];
        v[l] = static_cast<float>(sum / static_cast<double>(end - i));
        i = end;
    }
    return v;
}

AoCounts ao_point_counts(const bvh::Bvh& bvh, const AoPoint& p, std::span<const Vec3> directions) {
    AoCounts counts;
    for (const Vec3& d : directions) {
        const Vec3 w = p.tangent * d.x + p.bitangent * d.y + p.normal * d.z;
        if (math::dot(w, p.face_normal) <= 0.0f) continue;
        ++counts.counted;
        if (bvh.nodes.empty() || !bvh::occluded(bvh, math::Ray{p.origin, w}, 0.0f, p.distance, nullptr, bvh::kFrontOnlyZone)) ++counts.clear;
    }
    return counts;
}

float ao_point_visibility(const AoCounts& counts) noexcept {
    return counts.counted > 0 ? static_cast<float>(counts.clear) / static_cast<float>(counts.counted) : 1.0f;
}

// ---- -ao dirt ----

std::vector<Vec3> ao_dirt_directions() {
    const std::uint32_t count = kAoDirtAzimuths * kAoDirtElevations;
    std::vector<Vec3> d;
    d.reserve(count);
    const double degree = std::numbers::pi / 180.0;
    const double golden_angle = std::numbers::pi * (3.0 - std::sqrt(5.0));
    for (std::uint32_t k = 0; k < count; ++k) {
        const double angle = golden_angle * static_cast<double>(k);
        const double elevation = kAoDirtConeDegrees * degree * (static_cast<double>(k) + 0.5) / static_cast<double>(count);
        d.push_back(Vec3{static_cast<float>(std::sin(elevation) * std::cos(angle)),
                         static_cast<float>(std::sin(elevation) * std::sin(angle)),
                         static_cast<float>(std::cos(elevation))});
    }
    return d;
}

std::vector<AoPoint> ao_dirt_points(const scene::SampleScene& sample_scene, const AoSettings& settings) {
    const scene::BakeScene& scene = sample_scene.scene;
    std::vector<AoPoint> points;
    points.reserve(sample_scene.luxel_count);
    std::size_t next_dirt_point = 0;
    for (std::uint32_t l = 0; l < sample_scene.luxel_count; ++l) {
        const scene::LuxelSample& s = scene.luxels[l];
        while (next_dirt_point < scene.dirt_points.size() && scene.dirt_points[next_dirt_point].luxel < l) ++next_dirt_point;
        if (s.chart >= scene.charts.size()) continue;
        Vec3 position = s.position;
        if (!s.valid) {
            // A luxel past its face's edge at its dirt point (ericw pulls it back to its face); a covered one: none.
            if (next_dirt_point >= scene.dirt_points.size() || scene.dirt_points[next_dirt_point].luxel != l) continue;
            position = scene.dirt_points[next_dirt_point].position;
        }
        AoPoint point = make_point(position, s.normal, s.shading_normal, settings.distance, l, false);
        point.luxel = l;
        point.sub = kAoSamplePoint;
        point.sample = l;
        points.push_back(point);
    }
    return points;
}

std::vector<float> ao_dirt_luxel_factor(const scene::SampleScene& sample_scene, std::span<const AoPoint> points,
                                        std::span<const float> openness, const AoSettings& settings, float encoding_exponent) {
    std::vector<Vec3> factor(sample_scene.luxel_count, Vec3{1.0f, 1.0f, 1.0f});
    std::vector<unsigned char> known(sample_scene.luxel_count, 0);
    for (std::size_t k = 0; k < points.size(); ++k) {
        const float f = ao_dirt_linear_factor(settings, openness[k], encoding_exponent);
        factor[points[k].luxel] = Vec3{f, f, f};
        known[points[k].luxel] = 1;
    }
    const std::span<const scene::LuxelSample> luxels = std::span(sample_scene.scene.luxels).first(sample_scene.luxel_count);
    scene::apply_edge_consensus(factor, luxels, sample_scene.scene.shared_edge_cells, scene::EdgeConsensusPass::BeforeDilation);
    scene::dilate_masked_luxels(factor, known, sample_scene.scene.faces);
    scene::apply_edge_consensus(factor, luxels, sample_scene.scene.shared_edge_cells, scene::EdgeConsensusPass::AfterDilation);
    std::vector<float> out(sample_scene.luxel_count);
    for (std::size_t i = 0; i < factor.size(); ++i) out[i] = factor[i].x;
    return out;
}

std::vector<float> ao_dirt_fit_values(const scene::FitSampleLayout& layout, std::span<const float> luxel_factor) {
    std::vector<Vec3> per_luxel(luxel_factor.size());
    for (std::size_t i = 0; i < per_luxel.size(); ++i) per_luxel[i] = Vec3{luxel_factor[i], luxel_factor[i], luxel_factor[i]};
    std::vector<float> out(layout.points.size());
    for (std::size_t p = 0; p < layout.points.size(); ++p) {
        const std::uint32_t cell = layout.points[p].luxel;
        out[p] = cell < luxel_factor.size() ? luxel_factor[cell] : 1.0f;
    }
    for (std::size_t k = 0; k < layout.sample_count(); ++k) out[layout.sample_point[k]] = scene::read_fit_stencil(layout.stencil[k], per_luxel).x;
    return out;
}

std::uint32_t ao_dirt_quantum(float t, float distance) noexcept {
    const float clamped = std::min(t, distance);
    const float scaled = clamped * 16.0f;
    const float rounded = scaled + 0.5f;
    return static_cast<std::uint32_t>(rounded);
}

AoDirtSums ao_dirt_point_sums(const bvh::Bvh& bvh, const AoPoint& p, std::span<const Vec3> directions) {
    AoDirtSums sums;
    for (const Vec3& d : directions) {
        const Vec3 w = p.tangent * d.x + p.bitangent * d.y + p.normal * d.z;
        if (math::dot(w, p.face_normal) <= 0.0f) continue;
        ++sums.counted;
        float t = p.distance;
        if (!bvh.nodes.empty()) {
            if (const auto hit = bvh::nearest_hit(bvh, math::Ray{p.origin, w}, 0.0f, p.distance, nullptr, bvh::kFrontOnlyZone)) t = hit->t;
        }
        sums.sum += ao_dirt_quantum(t, p.distance);
    }
    return sums;
}

float ao_dirt_openness(const AoDirtSums& sums, float distance) noexcept {
    if (sums.counted == 0) return 1.0f;
    const double full = static_cast<double>(ao_dirt_quantum(distance, distance)) * sums.counted;
    return static_cast<float>(static_cast<double>(sums.sum) / full);
}

// ---- The field ----

AoField ao_field(const scene::SampleScene& sample_scene, const CascadeLayout& layout, std::span<const float> cell_v,
                 std::span<const AoPoint> samples, std::span<const float> sample_v, std::span<const AoPoint> support,
                 std::span<const float> support_v) {
    const std::size_t all = sample_scene.scene.luxels.size();
    AoField field;
    if (!cell_v.empty()) {
        // -ao low: the level-0 cells.
        field.sample.resize(all);
        for (std::size_t i = 0; i < all; ++i) field.sample[i] = cell_v[layout.probe_of_sample[i]];
        field.luxel = luxel_near_visibility(sample_scene, layout, cell_v);
        return field;
    }
    // -ao high, stage A: every sample its own point, every luxel their mean.
    field.sample.assign(all, 1.0f);
    for (std::size_t k = 0; k < samples.size(); ++k) field.sample[samples[k].sample] = sample_v[k];
    field.luxel = ao_sample_luxel_visibility(sample_scene, samples, sample_v);
    // Stage B: a traced luxel's support mean, which its samples compose with.
    field.sub_first.assign(sample_scene.luxel_count, kNoAoSub);
    std::vector<const scene::FootprintLuxel*> footprint_of(sample_scene.luxel_count, nullptr);
    for (const scene::FootprintLuxel& fl : sample_scene.footprint_luxels) footprint_of[fl.luxel] = &fl;
    for (std::size_t i = 0; i < support.size();) {
        const std::uint32_t l = support[i].luxel;
        std::size_t end = i;
        double sum = 0.0;
        while (end < support.size() && support[end].luxel == l) sum += support_v[end++];
        const float mean = static_cast<float>(sum / static_cast<double>(end - i));
        field.luxel[l] = mean;
        field.sub_first[l] = static_cast<std::uint32_t>(field.sub.size());
        field.sub.insert(field.sub.end(), 16, -1.0f);
        for (std::size_t k = i; k < end; ++k) field.sub[field.sub_first[l] + support[k].sub] = support_v[k];
        field.sample[l] = mean;
        if (const scene::FootprintLuxel* fl = footprint_of[l]) {
            for (std::uint32_t q = fl->first_sample; q < fl->first_sample + fl->sample_count; ++q) field.sample[q] = mean;
        }
        i = end;
    }
    return field;
}

Vec3 compose_with_ao(const Vec3& direct, const Vec3& indirect, float f, const Vec3& ambient, float v) noexcept {
    const Vec3 occluded = indirect * f;
    const Vec3 total = direct + occluded;
    const Vec3 floor_term = ambient * v;
    return total + floor_term;
}

std::vector<float> ao_fit_sample_visibility(const AoField& field, const scene::FitSampleLayout& layout) {
    std::vector<float> v(layout.sample_count(), 1.0f);
    for (std::size_t k = 0; k < v.size(); ++k) {
        const std::uint32_t l = layout.points[layout.sample_point[k]].luxel;
        v[k] = l < field.luxel.size() ? field.luxel[l] : 1.0f;
        const scene::FitSampleLayout::SubPointIndex sub = layout.sub[k];
        if (l < field.sub_first.size() && field.sub_first[l] != kNoAoSub && sub.a < scene::kFitGrid) {
            const float x = field.sub[field.sub_first[l] + static_cast<std::uint32_t>(sub.b * scene::kFitGrid + sub.a)];
            if (x >= 0.0f) v[k] = x;
        }
    }
    return v;
}

Vec3 ao_fit_sample(const AoSettings& settings, float v, const Vec3& read, float read_f, float read_v, const Vec3& ambient) noexcept {
    if (settings.mode != AoMode::High) return read + ambient * read_v;
    const Vec3 indirect = read_f > 0.0f ? read * (ao_indirect_factor(settings.strength, v) / read_f) : read;
    return indirect + ambient * v;
}

void ao_fit_sample_indirect(const scene::FitSampleLayout& L, std::span<const Vec3> indirect, const AoField& field,
                            const AoSettings& settings, std::span<const float> sample_v, const Vec3& ambient, bool footprint_indirect,
                            std::span<Vec3> indirect_of) {
    const float strength = settings.strength;
    parallel::parallel_ranges(L.sample_count(), 0, [&](std::size_t first, std::size_t last) {
        for (std::size_t k = first; k < last; ++k) {
            const std::uint32_t sub = L.footprint_sub[k];
            const bool own = footprint_indirect && sub < indirect.size();
            const Vec3 read = own ? indirect[sub] : scene::read_fit_stencil(L.stencil[k], indirect);
            float read_f = 0.0f, read_v = 0.0f;
            if (own) {
                read_v = field.sample[sub];
                read_f = ao_indirect_factor(strength, read_v);
            } else {
                for (std::size_t c = 0; c < 4; ++c) {
                    const float v = field.luxel[L.stencil[k].luxel[c]];
                    read_f += ao_indirect_factor(strength, v) * L.stencil[k].weight[c];
                    read_v += v * L.stencil[k].weight[c];
                }
            }
            indirect_of[k] = ao_fit_sample(settings, sample_v[k], read, read_f, read_v, ambient);
        }
    });
}

}  // namespace hlradc::cascade
