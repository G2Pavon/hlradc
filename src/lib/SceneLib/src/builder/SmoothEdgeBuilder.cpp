#include <scene/builder/SmoothEdgeBuilder.h>

#include <parallel/ParallelFor.h>

#include <bsp/BrushModels.h>
#include <bsp/CoplanarEdges.h>

#include <math/dvec.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <tuple>
#include <vector>

namespace hlradc::scene::builder {

using math::DVec3;
using math::Vec3;

namespace {

/// A face's polygon in double with its centroid and bounds (min x, y, z, max x, y, z).
struct Face {
    std::vector<DVec3> vertices;
    DVec3 centroid{};
    std::array<double, 6> box{};
};

DVec3 unit(const DVec3& v) {
    const double l = math::length(v);
    return l > 0.0 ? v / l : DVec3{};
}

/// Unit vector perpendicular to `direction` in the plane of `normal`, on the side of `towards`
/// (a point) relative to `on` (a point of the line).
DVec3 perpendicular_towards(const DVec3& normal, const DVec3& direction, const DVec3& on, const DVec3& towards) {
    DVec3 v = unit(math::cross(normal, direction));
    if (math::dot(v, towards - on) < 0.0) v = -v;
    return v;
}

}  // namespace

SmoothEdges build_smooth_edges(const FacePolygons& face_polygons, std::span<const SceneFace> faces,
                               std::span<const std::uint32_t> face_model, float smoothing_angle_degrees,
                               unsigned threads) {
    const std::size_t count = std::min(face_polygons.polygons.size(), faces.size());
    const double cos_threshold = smoothing_angle_degrees > 0.0f
                                     ? std::cos(static_cast<double>(smoothing_angle_degrees) * std::numbers::pi / 180.0)
                                     : 2.0;  // off: coplanar neighbours only
    const auto model_of = [&](std::size_t f) {
        const std::uint32_t m = f < face_model.size() ? face_model[f] : 0u;
        return m == bsp::kNoModel ? 0u : m;
    };

    // The lightmapped faces, in double.
    std::vector<Face> polys(count);
    std::vector<std::uint32_t> listed;
    for (std::size_t f = 0; f < count; ++f) {
        if (!faces[f].has_lightmap() || face_polygons.polygons[f].size() < 3) continue;
        Face& face = polys[f];
        face.box = {INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY};
        for (const Vec3& v : face_polygons.polygons[f]) {
            const DVec3 d = math::to_dvec3(v);
            face.vertices.push_back(d);
            face.centroid = face.centroid + d;
            for (std::size_t k = 0; k < 3; ++k) {
                face.box[k] = std::min(face.box[k], d[k]);
                face.box[k + 3] = std::max(face.box[k + 3], d[k]);
            }
        }
        face.centroid = face.centroid / static_cast<double>(face.vertices.size());
        listed.push_back(static_cast<std::uint32_t>(f));
    }

    // Candidate neighbours: same model, bounding boxes within kSharedEdgeDistance (sweep along x).
    const double reach = static_cast<double>(bsp::kSharedEdgeDistance);
    std::sort(listed.begin(), listed.end(), [&](std::uint32_t a, std::uint32_t b) {
        return std::tie(polys[a].box[0], a) < std::tie(polys[b].box[0], b);
    });
    // Each face's partners further along the sweep, in parallel (milestone 32 step 4.3); then both sides of every
    // pair. A face's candidates are sorted before use, so the order they are found in is free.
    std::vector<std::vector<std::uint32_t>> forward(listed.size());
    parallel::parallel_for(listed.size(), threads, [&](std::size_t i) {
        const Face& a = polys[listed[i]];
        for (std::size_t j = i + 1; j < listed.size(); ++j) {
            const Face& b = polys[listed[j]];
            if (b.box[0] > a.box[3] + reach) break;
            bool touch = true;
            for (std::size_t k = 0; k < 3; ++k) {
                if (b.box[k] > a.box[k + 3] + reach || a.box[k] > b.box[k + 3] + reach) touch = false;
            }
            if (!touch || model_of(listed[i]) != model_of(listed[j])) continue;
            forward[i].push_back(listed[j]);
        }
    }, 64);
    std::vector<std::vector<std::uint32_t>> candidates(count);
    for (std::size_t i = 0; i < listed.size(); ++i) {
        for (const std::uint32_t g : forward[i]) {
            candidates[listed[i]].push_back(g);
            candidates[g].push_back(listed[i]);
        }
    }

    // Each face's pieces, in its own slot.
    std::vector<std::vector<SmoothEdgePiece>> per_face(count);
    parallel::parallel_for(count, threads, [&](std::size_t f) {
        std::vector<std::uint32_t>& near = candidates[f];
        if (near.empty()) return;
        std::sort(near.begin(), near.end());
        const Face& a = polys[f];
        const DVec3 na = math::to_dvec3(faces[f].normal);
        std::vector<SmoothEdgePiece>& out = per_face[f];
        for (const std::uint32_t g : near) {
            const DVec3 nb = math::to_dvec3(faces[g].normal);
            const double cosine = math::dot(na, nb);
            if (!(cosine >= cos_threshold) && !(cosine > kCoplanarNormalDot)) continue;  // a sharp edge
            const Face& b = polys[g];
            for (std::size_t i = 0; i < a.vertices.size(); ++i) {
                const auto line = bsp::edge_line(a.vertices[i], a.vertices[(i + 1) % a.vertices.size()]);
                if (!line) continue;
                for (std::size_t j = 0; j < b.vertices.size(); ++j) {
                    const auto piece = bsp::shared_interval(*line, b.vertices[j], b.vertices[(j + 1) % b.vertices.size()]);
                    if (!piece) continue;
                    const DVec3 start = line->origin + line->direction * piece->lo;
                    const DVec3 outward = -perpendicular_towards(na, line->direction, start, a.centroid);
                    const DVec3 inward = perpendicular_towards(nb, line->direction, start, b.centroid);
                    // A neighbour on the face's own side folds back over it (stacked faces): no continuation.
                    if (!(math::dot(outward, inward) > 0.0)) continue;
                    out.push_back({math::to_vec3(start), math::to_vec3(line->origin + line->direction * piece->hi), g,
                                   static_cast<std::uint32_t>(i), math::to_vec3(outward), math::to_vec3(inward)});
                }
            }
        }
        // By edge, then along it, then neighbour (the neighbours were visited ascending).
        std::stable_sort(out.begin(), out.end(), [&](const SmoothEdgePiece& p, const SmoothEdgePiece& q) {
            const DVec3 origin = a.vertices[p.edge];
            const double sp = math::length(math::to_dvec3(p.start) - origin);
            const double sq = math::length(math::to_dvec3(q.start) - origin);
            return std::tie(p.edge, sp) < std::tie(q.edge, sq);
        });
    });

    SmoothEdges result;
    std::size_t total = 0;
    for (const auto& list : per_face) total += list.size();
    if (total == 0) return result;
    result.offsets.reserve(faces.size() + 1);
    result.edges.reserve(total);
    result.offsets.push_back(0);
    for (std::size_t f = 0; f < faces.size(); ++f) {
        if (f < count) result.edges.insert(result.edges.end(), per_face[f].begin(), per_face[f].end());
        result.offsets.push_back(static_cast<std::uint32_t>(result.edges.size()));
    }
    return result;
}

}  // namespace hlradc::scene::builder
