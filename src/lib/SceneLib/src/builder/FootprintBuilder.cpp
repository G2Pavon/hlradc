#include <scene/builder/FootprintBuilder.h>

#include <scene/builder/LuxelValidity.h>

#include <parallel/ParallelFor.h>

#include <bvh/BvhConstants.h>
#include <bvh/BvhTraversal.h>

#include <algorithm>
#include <cmath>
#include <optional>

namespace hlradc::scene::builder {

using math::Vec3;

std::expected<OpenSubSamples, bsp::BspError> open_sub_samples(const SolidSpace& space, const bvh::Bvh& tree,
                                                              const PlanarPolygon& polygon, const ChartFrame& chart,
                                                              const LuxelSample& luxel) {
    // The sub-samples, their closest polygon points (rule 2), and the box of every ray end point in
    // the face's own frame (tangent, bitangent, normal): a footprint 1 unit off a sloped face
    // stays clear of the face's plane, which an axis-aligned box would swallow.
    constexpr std::size_t kCount = kFootprintOffsets.size();
    std::array<LuxelSample, kCount> samples;
    std::array<std::pair<math::DVec3, double>, kCount> closest;
    bvh::SkewBox box;
    box.axes = {chart.tangent, math::cross(luxel.normal, chart.tangent), luxel.normal};
    box.lo = {INFINITY, INFINITY, INFINITY};
    box.hi = {-INFINITY, -INFINITY, -INFINITY};
    const auto enclose = [&](const Vec3& p) {
        for (std::size_t k = 0; k < 3; ++k) {
            const double y = math::dot(math::to_dvec3(box.axes[k]), math::to_dvec3(p));
            box.lo[k] = std::min(box.lo[k], y);
            box.hi[k] = std::max(box.hi[k], y);
        }
    };
    enclose(luxel.trace_origin());
    for (std::size_t s = 0; s < kCount; ++s) {
        LuxelSample& sample = samples[s];
        sample = luxel;
        sample.position = luxel.position + chart.step_u * kFootprintOffsets[s][0] + chart.step_v * kFootprintOffsets[s][1];
        sample.sub_sample = static_cast<std::uint8_t>(s + 1);
        sample.valid = true;  // an open sub-sample is a sample, whatever its luxel's centre is
        sample.valued_by_footprint = false;
        closest[s] = closest_point_on_polygon(polygon, math::to_dvec3(sample.position));
        enclose(sample.trace_origin());
        if (closest[s].second > kReachabilityMinDistance) enclose(reachability_origin(closest[s].first, sample.normal));
    }
    for (std::size_t k = 0; k < 3; ++k) {
        box.lo[k] -= kClearFootprintMargin;
        box.hi[k] += kClearFootprintMargin;
    }
    const bool clear = !bvh::any_triangle_in_box(tree, box);  // no ray below can hit

    OpenSubSamples out;
    for (std::size_t s = 0; s < kCount; ++s) {
        const LuxelSample& sample = samples[s];
        const auto solid = in_solid(space, sample.trace_origin(), sample.face_index);  // rule 1
        if (!solid) return std::unexpected(solid.error());
        bool open = !*solid;
        if (open && !clear) {
            // Rule 2, then seen from the luxel itself (a valid luxel's; an invalid one's origin is in
            // solid, so its sub-samples answer to rules 1 and 2 alone).
            open = reachable_from_closest(tree, closest[s].first, closest[s].second, sample.position, sample.normal);
            if (open && luxel.valid) {
                const Vec3 from = luxel.trace_origin();
                const Vec3 to = sample.trace_origin();
                const float length = math::length(to - from);
                open = !(length > 0.0f) || !bvh::occluded(tree, math::Ray{from, (to - from) / length}, 0.0f, length, nullptr,
                                                          bvh::kFrontOnlyZone);
            }
        }
        if (open) out.samples[out.count++] = sample;
    }
    return out;
}

std::expected<Footprints, bsp::BspError> build_footprints(const SolidSpace& space, const bvh::Bvh& tree,
                                                          std::span<const PlanarPolygon> polygons,
                                                          std::span<const SceneFace> faces,
                                                          std::span<const ChartFrame> charts,
                                                          std::span<const LuxelSample> luxels, unsigned threads) {
    // Per face, in parallel, into the face's own Footprints (first_sample relative to it), then
    // concatenated in face order: the sequential loop's order. Errors as in classify_luxels.
    const std::size_t face_count = std::min(faces.size(), polygons.size());
    std::vector<Footprints> per_face(face_count);
    std::vector<std::optional<bsp::BspError>> errors(face_count);
    parallel::parallel_for(face_count, threads, [&](std::size_t f) {
        const SceneFace& surface = faces[f];
        if (!surface.has_lightmap() || polygons[f].empty() || surface.chart >= charts.size()) return;
        Footprints& mine = per_face[f];
        const auto count = static_cast<std::size_t>(surface.width) * static_cast<std::size_t>(surface.height);
        for (std::size_t k = 0; k < count; ++k) {
            const auto index = static_cast<std::uint32_t>(surface.first_luxel + k);
            const LuxelSample& luxel = luxels[index];
            if (luxel.continued()) continue;  // a point sample on the neighbour face (LuxelContinuation.h)
            const auto open = open_sub_samples(space, tree, polygons[f], charts[surface.chart], luxel);
            if (!open) {
                errors[f] = open.error();
                return;
            }
            if (open->count == 0) continue;  // nothing open: an invalid luxel stays to dilation
            if (luxel.valid && open->count == kFootprintOffsets.size()) continue;  // a valid luxel not cut
            mine.luxels.push_back(FootprintLuxel{index, static_cast<std::uint32_t>(mine.samples.size()), open->count});
            mine.samples.insert(mine.samples.end(), open->samples.begin(), open->samples.begin() + open->count);
        }
    });
    Footprints out;
    for (std::size_t f = 0; f < face_count; ++f) {
        if (errors[f]) return std::unexpected(std::move(*errors[f]));
        const auto base = static_cast<std::uint32_t>(out.samples.size());
        for (FootprintLuxel l : per_face[f].luxels) {
            l.first_sample += base;
            out.luxels.push_back(l);
        }
        out.samples.insert(out.samples.end(), per_face[f].samples.begin(), per_face[f].samples.end());
    }
    return out;
}

}  // namespace hlradc::scene::builder
