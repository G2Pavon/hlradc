#include <scene/builder/LuxelContinuation.h>

#include <parallel/ParallelFor.h>

#include <bsp/CoplanarEdges.h>
#include <bvh/BvhConstants.h>
#include <bvh/BvhTraversal.h>

#include <limits>
#include <vector>

namespace hlradc::scene::builder {

using math::DVec3;
using math::Vec3;

namespace {

/// Distance of `p` from segment [a, b].
double segment_distance(const DVec3& p, const DVec3& a, const DVec3& b) {
    const DVec3 ab = b - a;
    const double len2 = math::dot(ab, ab);
    const double t = len2 > 0.0 ? std::clamp(math::dot(p - a, ab) / len2, 0.0, 1.0) : 0.0;
    return math::length(p - (a + ab * t));
}

/// Whether the segment [from, to] crosses no occluder (front-only zone at `from`).
bool clear(const bvh::Bvh& tree, const Vec3& from, const Vec3& to) {
    const float length = math::length(to - from);
    if (!(length > 0.0f)) return true;
    return !bvh::occluded(tree, math::Ray{from, (to - from) / length}, 0.0f, length, nullptr, bvh::kFrontOnlyZone);
}

}  // namespace

std::expected<std::optional<LuxelSample>, bsp::BspError> continued_luxel(const SolidSpace& space, const bvh::Bvh& tree,
                                                                         std::span<const PlanarPolygon> polygons,
                                                                         std::span<const SceneFace> faces,
                                                                         const SmoothEdges& edges, const LuxelSample& luxel,
                                                                         double min_normal_cosine) {
    const std::uint32_t own = luxel.face_index;
    if (own >= polygons.size() || polygons[own].empty() || edges.of_face(own).empty()) return std::nullopt;

    // The walk: from the luxel's point on its own plane, unfold across the piece its closest polygon
    // point lies on, onto the neighbour; repeat while the point is still past a smooth piece of the
    // face it reached. The first step crosses folds only; later steps any smooth piece (coplanar
    // ones just change the face), never straight back.
    std::uint32_t face = own;
    std::uint32_t previous = kNotContinued;
    Vec3 point = luxel.position;
    Vec3 path = luxel.position + faces[own].normal * kNormalOffsetEpsilon;  // replaced at the first step
    std::pair<DVec3, double> closest = closest_point_on_polygon(polygons[own], math::to_dvec3(point));
    if (closest.second <= kReachabilityMinDistance) return std::nullopt;  // inside its face
    for (std::uint32_t step = 0; step < kMaxContinuationSteps; ++step) {
        const Vec3 na = faces[face].normal;
        const SmoothEdgePiece* chosen = nullptr;
        Vec3 chosen_point{};
        std::pair<DVec3, double> chosen_closest{{}, std::numeric_limits<double>::infinity()};
        for (const SmoothEdgePiece& piece : edges.of_face(face)) {
            const std::uint32_t g = piece.neighbour;
            if (g == previous || g >= polygons.size() || polygons[g].empty()) continue;
            const double cosine = math::dot(math::to_dvec3(na), math::to_dvec3(faces[g].normal));
            if (step == 0 && cosine > kCoplanarNormalDot) continue;  // the luxel's own coplanar edges: not a fold
            // Never onto a face turned beyond the smoothing angle from the luxel's own (a walk around a
            // cylinder of narrow facets).
            if (math::dot(math::to_dvec3(faces[own].normal), math::to_dvec3(faces[g].normal)) < min_normal_cosine) continue;
            // Only the piece the closest point lies on (either piece at a shared corner).
            if (segment_distance(closest.first, math::to_dvec3(piece.start), math::to_dvec3(piece.end)) >
                static_cast<double>(bsp::kSharedEdgeDistance)) {
                continue;
            }
            if (!(distance_past(piece, point) > 0.0f)) continue;
            const Vec3 q = unfold(piece, point);
            const auto q_closest = closest_point_on_polygon(polygons[g], math::to_dvec3(q));
            if (q_closest.second < chosen_closest.second) {
                chosen = &piece;
                chosen_point = q;
                chosen_closest = q_closest;
            }
        }
        if (chosen == nullptr) break;
        const Vec3 nb = faces[chosen->neighbour].normal;
        // Around the edge, via the point 1 unit off both planes above it (rule 3).
        const Vec3 foot = math::to_vec3(closest.first);
        const float lift = static_cast<float>(kNormalOffsetEpsilon / (1.0 + math::dot(math::to_dvec3(na), math::to_dvec3(nb))));
        const Vec3 corner = foot + (na + nb) * lift;
        if (step == 0) path = foot + na * kNormalOffsetEpsilon;
        if (!clear(tree, path, corner)) return std::nullopt;
        path = corner;
        previous = face;
        face = chosen->neighbour;
        point = chosen_point;
        closest = chosen_closest;
        if (closest.second <= kReachabilityMinDistance) break;  // on the face it reached
    }
    if (face == own) return std::nullopt;  // not past a fold

    LuxelSample out = luxel;
    out.position = point;
    out.normal = faces[face].normal;
    out.valid = true;
    out.valued_by_footprint = false;
    out.continued_face = face;
    const auto solid = in_solid(space, out.trace_origin(), face);  // rule 1
    if (!solid) return std::unexpected(solid.error());
    if (*solid) return std::nullopt;
    if (!reachable_from_closest(tree, closest.first, closest.second, point, out.normal)) return std::nullopt;  // rule 2
    if (!clear(tree, path, out.trace_origin())) return std::nullopt;  // rule 3, the last leg
    return out;
}

std::expected<std::size_t, bsp::BspError> continue_luxels(const SolidSpace& space, const bvh::Bvh& tree,
                                                          std::span<const PlanarPolygon> polygons,
                                                          std::span<const SceneFace> faces, const SmoothEdges& edges,
                                                          std::span<LuxelSample> luxels, double min_normal_cosine,
                                                          unsigned threads) {
    if (edges.empty()) return 0;
    const std::size_t face_count = std::min(faces.size(), polygons.size());
    std::vector<std::optional<bsp::BspError>> errors(face_count);
    std::vector<std::size_t> counts(face_count, 0);
    parallel::parallel_for(face_count, threads, [&](std::size_t f) {
        const SceneFace& surface = faces[f];
        if (!surface.has_lightmap() || polygons[f].empty() || edges.of_face(f).empty()) return;
        const auto count = static_cast<std::size_t>(surface.width) * static_cast<std::size_t>(surface.height);
        for (std::size_t k = 0; k < count; ++k) {
            LuxelSample& luxel = luxels[surface.first_luxel + k];
            const auto continued = continued_luxel(space, tree, polygons, faces, edges, luxel, min_normal_cosine);
            if (!continued) {
                errors[f] = continued.error();
                return;
            }
            if (*continued) {
                luxel = **continued;
                ++counts[f];
            }
        }
    });
    std::size_t total = 0;
    for (std::size_t f = 0; f < face_count; ++f) {
        if (errors[f]) return std::unexpected(std::move(*errors[f]));
        total += counts[f];
    }
    return total;
}

}  // namespace hlradc::scene::builder
