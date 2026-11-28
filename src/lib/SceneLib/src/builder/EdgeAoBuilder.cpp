#include <scene/builder/EdgeAoBuilder.h>

#include <bvh/BvhTraversal.h>
#include <parallel/ParallelFor.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace hlradc::scene::builder {

using math::Vec3;

namespace {

/// How far a smooth-edge piece's ends may lie from a polygon edge's line to count as lying on it (world units).
constexpr float kOnEdgeTolerance = 0.05f;

/// The parts of [0, 1] along edge a->b that no piece of `pieces` covers, as parameter intervals.
std::vector<std::pair<float, float>> uncovered(const Vec3& a, const Vec3& b, std::span<const SmoothEdgePiece> pieces) {
    const Vec3 ab = b - a;
    const float len2 = math::dot(ab, ab);
    std::vector<std::pair<float, float>> covered;
    for (const SmoothEdgePiece& p : pieces) {
        const auto off_line = [&](const Vec3& q) {
            const float t = math::dot(q - a, ab) / len2;
            const Vec3 d = q - (a + ab * t);
            return std::pair{t, math::dot(d, d) > kOnEdgeTolerance * kOnEdgeTolerance};
        };
        const auto [t0, off0] = off_line(p.start);
        const auto [t1, off1] = off_line(p.end);
        if (off0 || off1) continue;
        covered.emplace_back(std::clamp(std::min(t0, t1), 0.0f, 1.0f), std::clamp(std::max(t0, t1), 0.0f, 1.0f));
    }
    std::sort(covered.begin(), covered.end());
    std::vector<std::pair<float, float>> out;
    float at = 0.0f;
    for (const auto& [lo, hi] : covered) {
        if (lo > at) out.emplace_back(at, lo);
        at = std::max(at, hi);
    }
    if (at < 1.0f) out.emplace_back(at, 1.0f);
    return out;
}

/// Distance from p to segment a-b, 0 when p lies past the edge (on its outward side, within its span) by at most
/// `max_past` (a lattice point a luxel or so outside the face; farther, it is across a gap of the chart).
float edge_distance(const Vec3& p, const RealEdgePiece& e, float max_past) {
    const Vec3 ab = e.b - e.a;
    const float len2 = math::dot(ab, ab);
    const float t = len2 > 0.0f ? math::dot(p - e.a, ab) / len2 : 0.0f;
    const Vec3 q = e.a + ab * std::clamp(t, 0.0f, 1.0f);
    const float past = math::dot(p - q, e.outward);
    if (t >= 0.0f && t <= 1.0f && past > 0.0f && past <= max_past) return 0.0f;
    return math::length(p - q);
}

/// The slack of may_lower's bounds (world units): float rounding of the lattice points, the edges and edge_distance,
/// orders of magnitude below it at any map coordinate.
constexpr double kPruneSlack = 0.125;

/// Whether edge e (on a face of normal n) can make edge_distance below `distance` at a lattice point inside the
/// parallelogram of `corners` (milestone 32 step 1.3). Proof: edge_distance is the distance to the segment,
/// at least the distance between the boxes of the segment and of the corners, or 0 when the point lies past the
/// edge by at most `max_past`; then its distance to the segment is sqrt(past^2 + h^2), h its height over the
/// face's plane, at most max_past + |h|, and |h| is largest at a corner (h is affine on the lattice).
bool may_lower(const RealEdgePiece& e, const Vec3& n, const std::array<Vec3, 4>& corners, float distance, float max_past) {
    double box_lo[3], box_hi[3];
    double h = 0.0;
    for (std::size_t k = 0; k < 3; ++k) {
        box_lo[k] = box_hi[k] = static_cast<double>(corners[0][k]);
        for (const Vec3& c : corners) box_lo[k] = std::min(box_lo[k], static_cast<double>(c[k])), box_hi[k] = std::max(box_hi[k], static_cast<double>(c[k]));
    }
    for (const Vec3& c : corners) {
        double dot = 0.0;
        for (std::size_t k = 0; k < 3; ++k) dot += (static_cast<double>(c[k]) - static_cast<double>(e.a[k])) * static_cast<double>(n[k]);
        h = std::max(h, std::abs(dot));
    }
    double gap2 = 0.0;
    for (std::size_t k = 0; k < 3; ++k) {
        const double lo = std::min(static_cast<double>(e.a[k]), static_cast<double>(e.b[k]));
        const double hi = std::max(static_cast<double>(e.a[k]), static_cast<double>(e.b[k]));
        const double gap = std::max({0.0, lo - box_hi[k], box_lo[k] - hi});
        gap2 += gap * gap;
    }
    const double reach = std::max(static_cast<double>(distance), static_cast<double>(max_past) + h) + kPruneSlack;
    return gap2 <= reach * reach;
}

}  // namespace

std::vector<RealEdgePiece> edge_ao_real_edges(const PlanarPolygon& polygon, const Vec3& normal, std::span<const SmoothEdgePiece> pieces,
                                         const bvh::Bvh& occluder_tree) {
    std::vector<RealEdgePiece> out;
    const std::size_t n = polygon.vertices.size();
    if (n < 3) return out;
    math::DVec3 centre{};
    for (const math::DVec3& v : polygon.vertices) centre = centre + v;
    const Vec3 c = to_vec3(centre * (1.0 / static_cast<double>(n)));
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3 a = to_vec3(polygon.vertices[i]), b = to_vec3(polygon.vertices[(i + 1) % n]);
        const Vec3 ab = b - a;
        const float len = math::length(ab);
        if (len < 1e-3f) continue;
        Vec3 outward = math::cross(ab * (1.0f / len), normal);
        if (math::dot(outward, (a + b) * 0.5f - c) < 0.0f) outward = outward * -1.0f;
        for (const auto& [t0, t1] : uncovered(a, b, pieces)) {
            const float span = (t1 - t0) * len;
            if (span < 0.5f) continue;  // a sliver between pieces
            const int cuts = std::max(1, static_cast<int>(std::ceil(span / kEdgeAoPieceLength)));
            for (int k = 0; k < cuts; ++k) {
                const float s0 = t0 + (t1 - t0) * static_cast<float>(k) / static_cast<float>(cuts);
                const float s1 = t0 + (t1 - t0) * static_cast<float>(k + 1) / static_cast<float>(cuts);
                RealEdgePiece e{a + ab * s0, a + ab * s1, outward, false};
                const Vec3 mid = (e.a + e.b) * 0.5f;
                const Vec3 origin = mid - outward + normal;  // 1 unit inside, 1 unit above
                e.concave = !occluder_tree.nodes.empty() && bvh::occluded(occluder_tree, math::Ray{origin, outward}, 0.0f, 3.0f);
                out.push_back(e);
            }
        }
    }
    return out;
}

std::vector<float> edge_ao_factors(std::span<const PlanarPolygon> polygons, std::span<const SceneFace> faces,
                                   std::span<const ChartFrame> charts, std::span<const LuxelSample> luxels,
                                   const SmoothEdges& smooth_edges, const bvh::Bvh& occluder_tree, const EdgeAoSettings& settings,
                                   float encoding_exponent, unsigned threads) {
    if (!settings.on()) return {};
    std::vector<float> factor(luxels.size(), 1.0f);
    // The faces of each chart.
    std::vector<std::vector<std::uint32_t>> faces_of(charts.size());
    for (std::uint32_t f = 0; f < faces.size(); ++f) {
        if (faces[f].has_lightmap() && faces[f].chart < charts.size() && f < polygons.size()) faces_of[faces[f].chart].push_back(f);
    }
    parallel::parallel_for(charts.size(), threads, [&](std::size_t c) {
        std::vector<RealEdgePiece> edges;
        std::vector<Vec3> edge_normal;  // of each edge's face
        for (const std::uint32_t f : faces_of[c]) {
            for (const RealEdgePiece& e : edge_ao_real_edges(polygons[f], faces[f].normal, smooth_edges.of_face(f), occluder_tree)) {
                if (settings.mode != EdgeAoMode::All && !e.concave) continue;
                edges.push_back(e);
                edge_normal.push_back(faces[f].normal);
            }
        }
        if (edges.empty()) return;
        const ChartFrame& chart = charts[c];
        const float max_past = 1.5f * std::max(math::length(chart.step_u), math::length(chart.step_v));
        // Per face, the edges that can lower its luxels' distance (may_lower): the minimum over them is the minimum
        // over every edge of the chart, which made the stage quadratic in the chart's size (milestone 32 step 1.3).
        std::vector<std::uint32_t> near;
        for (const std::uint32_t f : faces_of[c]) {
            const SceneFace& s = faces[f];
            const std::size_t count = static_cast<std::size_t>(s.width) * static_cast<std::size_t>(s.height);
            if (count == 0) continue;
            std::int32_t u0 = luxels[s.first_luxel].lattice_u, u1 = u0, v0 = luxels[s.first_luxel].lattice_v, v1 = v0;
            for (std::size_t k = 0; k < count; ++k) {
                const LuxelSample& l = luxels[s.first_luxel + k];
                u0 = std::min(u0, l.lattice_u), u1 = std::max(u1, l.lattice_u);
                v0 = std::min(v0, l.lattice_v), v1 = std::max(v1, l.lattice_v);
            }
            const auto corner = [&](std::int32_t u, std::int32_t v) { return chart.to_world(static_cast<float>(u), static_cast<float>(v)); };
            const std::array<Vec3, 4> corners{corner(u0, v0), corner(u1, v0), corner(u0, v1), corner(u1, v1)};
            near.clear();
            for (std::uint32_t i = 0; i < edges.size(); ++i) {
                if (may_lower(edges[i], edge_normal[i], corners, settings.distance, max_past)) near.push_back(i);
            }
            for (std::size_t k = 0; k < count; ++k) {
                const LuxelSample& l = luxels[s.first_luxel + k];
                const Vec3 p = chart.to_world(static_cast<float>(l.lattice_u), static_cast<float>(l.lattice_v));
                float d = settings.distance;
                for (const std::uint32_t i : near) d = std::min(d, edge_distance(p, edges[i], max_past));
                factor[s.first_luxel + k] = edge_ao_linear_factor(settings, d, encoding_exponent);
            }
        }
    }, 4);
    return factor;
}

}  // namespace hlradc::scene::builder
