#include <scene/builder/SharedEdgeCellsBuilder.h>

#include <parallel/ParallelFor.h>

#include <bvh/BvhConstants.h>
#include <bvh/BvhTraversal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <map>

namespace hlradc::scene::builder {

using math::DVec3;
using math::Vec3;

namespace {

bool interval_less(const bsp::EdgeInterval& p, const bsp::EdgeInterval& q) {
    return p.lo < q.lo || (p.lo == q.lo && p.hi < q.hi);
}

/// Bounds of a polygon: min x, y, z then max x, y, z.
std::array<double, 6> bounds(const std::vector<DVec3>& polygon) {
    std::array<double, 6> box{INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (const DVec3& p : polygon) {
        for (std::size_t k = 0; k < 3; ++k) {
            box[k] = std::min(box[k], p[k]);
            box[k + 3] = std::max(box[k + 3], p[k]);
        }
    }
    return box;
}

}  // namespace

void add_interval(std::vector<bsp::EdgeInterval>& list, bsp::EdgeInterval piece) {
    double lo = piece.lo, hi = piece.hi;
    std::vector<bsp::EdgeInterval> merged;
    for (const bsp::EdgeInterval& i : list) {
        if (i.hi < lo - kIntervalMergeEpsilon || i.lo > hi + kIntervalMergeEpsilon) {
            merged.push_back(i);
        } else {
            lo = std::min(lo, i.lo);
            hi = std::max(hi, i.hi);
        }
    }
    merged.push_back({lo, hi});
    std::sort(merged.begin(), merged.end(), interval_less);
    list = std::move(merged);
}

std::vector<std::vector<std::vector<bsp::EdgeInterval>>> shared_face_boundaries(std::span<const std::uint32_t> faces,
                                                                               std::span<const PlanarPolygon> polygons) {
    std::vector<std::array<double, 6>> box(faces.size());
    std::vector<std::vector<std::vector<bsp::EdgeInterval>>> shared(faces.size());
    std::vector<std::vector<double>> edge_length(faces.size());
    for (std::size_t x = 0; x < faces.size(); ++x) {
        const std::vector<DVec3>& poly = polygons[faces[x]].vertices;
        box[x] = bounds(poly);
        shared[x].resize(poly.size());
        for (std::size_t e = 0; e < poly.size(); ++e) edge_length[x].push_back(math::length(poly[(e + 1) % poly.size()] - poly[e]));
    }
    // A face whose whole boundary is shared needs no more pairs (stacked duplicates).
    std::vector<bool> covered(faces.size(), false);
    const auto fully_shared = [&](std::size_t x) {
        for (std::size_t e = 0; e < shared[x].size(); ++e) {
            const auto& list = shared[x][e];
            if (list.size() != 1 || list[0].lo > 1e-6 || list[0].hi < edge_length[x][e] - 1e-6) return false;
        }
        return true;
    };
    const double reach = static_cast<double>(bsp::kSharedEdgeDistance);
    std::vector<bsp::SharedEdgePiece> pieces;
    for (std::size_t x = 0; x < faces.size(); ++x) {
        for (std::size_t y = x + 1; y < faces.size(); ++y) {
            if (covered[x] && covered[y]) continue;
            bool touch = true;
            for (std::size_t k = 0; k < 3; ++k) {
                touch = touch && box[x][k] <= box[y][k + 3] + reach && box[y][k] <= box[x][k + 3] + reach;
            }
            if (!touch) continue;
            for (const auto& [from, to] : {std::pair{x, y}, std::pair{y, x}}) {
                if (covered[from]) continue;
                pieces.clear();
                bsp::shared_boundary(polygons[faces[from]].vertices, polygons[faces[to]].vertices, pieces);
                for (const bsp::SharedEdgePiece& piece : pieces) add_interval(shared[from][piece.side], piece.interval);
                if (!pieces.empty()) covered[from] = fully_shared(from);
            }
        }
    }
    return shared;
}

std::vector<LatticeCell> support_cells(const ChartFrame& chart, const DVec3& a, const DVec3& b) {
    const DVec3 ls = math::to_dvec3(chart.lattice_s);
    const DVec3 lt = math::to_dvec3(chart.lattice_t);
    const auto to_uv = [&](const DVec3& p) {
        return std::pair{math::dot(p, ls) + static_cast<double>(chart.lattice_s0),
                         math::dot(p, lt) + static_cast<double>(chart.lattice_t0)};
    };
    const auto [u0, v0] = to_uv(a);
    const auto [u1, v1] = to_uv(b);
    const double span = std::max(std::abs(u1 - u0), std::abs(v1 - v0));
    const auto steps = static_cast<std::size_t>(std::ceil(span * 8.0)) + 1;
    const auto range = [](double x) {
        const double f = std::floor(x), r = x - f;
        const auto i = static_cast<std::int32_t>(f);
        if (r < kCellWeightEpsilon) return std::pair{i, i};
        if (r > 1.0 - kCellWeightEpsilon) return std::pair{i + 1, i + 1};
        return std::pair{i, i + 1};
    };
    std::vector<LatticeCell> cells;
    for (std::size_t k = 0; k <= steps; ++k) {
        const double t = static_cast<double>(k) / static_cast<double>(steps);
        const auto [ul, uh] = range(u0 + (u1 - u0) * t);
        const auto [vl, vh] = range(v0 + (v1 - v0) * t);
        for (std::int32_t u = ul; u <= uh; ++u) {
            for (std::int32_t v = vl; v <= vh; ++v) cells.push_back({u, v});
        }
    }
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    return cells;
}

bool edge_copy_reachable(const bvh::Bvh& tree, const DVec3& a, const DVec3& b, const LuxelSample& copy) {
    const DVec3 d = b - a;
    const double len = math::length(d);
    const double along = len > 0.0 ? std::clamp(math::dot(math::to_dvec3(copy.position) - a, d) / len, 0.0, len) : 0.0;
    const double pull = std::min(kEdgeEndPull, len / 2.0);
    const double t = len > 0.0 ? std::clamp(along, pull, len - pull) / len : 0.0;
    const DVec3 c = a + d * t;
    const Vec3 from = math::to_vec3(c) + copy.normal * kNormalOffsetEpsilon;
    const Vec3 to = copy.trace_origin();
    const float length = math::length(to - from);
    if (!(length > 2.0f * bvh::kFrontOnlyZone)) return true;
    return !bvh::occluded(tree, math::Ray{from, (to - from) / length}, 0.0f, length - bvh::kFrontOnlyZone, nullptr,
                         bvh::kFrontOnlyZone);
}

SharedEdgeCells build_shared_edge_cells(std::span<const SceneFace> faces, std::span<const ChartFrame> charts,
                                        std::span<const LuxelSample> luxels, std::span<const PlanarPolygon> polygons,
                                        const bvh::Bvh& tree, unsigned threads) {
    std::vector<std::vector<std::uint32_t>> chart_faces(charts.size());
    const std::size_t face_count = std::min(faces.size(), polygons.size());
    for (std::uint32_t f = 0; f < face_count; ++f) {
        const SceneFace& s = faces[f];
        if (s.has_lightmap() && s.chart < charts.size() && polygons[f].vertices.size() >= 3) chart_faces[s.chart].push_back(f);
    }
    struct Copy {
        std::uint32_t luxel;
        bool open;
    };
    // Per chart, in parallel, into the chart's own groups; concatenated in chart order below.
    std::vector<std::vector<std::vector<std::uint32_t>>> chart_groups(chart_faces.size());
    parallel::parallel_for(chart_faces.size(), threads, [&](std::size_t c) {
        const std::vector<std::uint32_t>& members = chart_faces[c];
        if (members.size() < 2) return;
        std::vector<std::vector<std::uint32_t>>& groups = chart_groups[c];
        const auto shared = shared_face_boundaries(members, polygons);
        // Per face: its edge cells (the support of its merged shared pieces), open or closed.
        std::map<LatticeCell, std::vector<Copy>> copies;
        for (std::size_t x = 0; x < members.size(); ++x) {
            bool any = false;
            for (const auto& list : shared[x]) any = any || !list.empty();
            if (!any) continue;
            const std::uint32_t f = members[x];
            const SceneFace& s = faces[f];
            const std::vector<DVec3>& poly = polygons[f].vertices;
            // The face's luxels by chart cell (its rectangle, possibly turned against the chart).
            const auto count = static_cast<std::uint32_t>(s.width * s.height);
            std::map<LatticeCell, std::uint32_t> luxel_at;
            for (std::uint32_t k = 0; k < count; ++k) {
                const LuxelSample& l = luxels[s.first_luxel + k];
                luxel_at[{l.lattice_u, l.lattice_v}] = s.first_luxel + k;
            }
            std::map<LatticeCell, bool> mine;  // this face's edge cells: open?
            for (std::size_t edge = 0; edge < shared[x].size(); ++edge) {
                for (const bsp::EdgeInterval& piece : shared[x][edge]) {
                    const DVec3& a0 = poly[edge];
                    const DVec3 d = poly[(edge + 1) % poly.size()] - a0;
                    const double length = math::length(d);
                    const DVec3 a = a0 + d * piece.lo / length;
                    const DVec3 b = a0 + d * piece.hi / length;
                    for (const LatticeCell& cell : support_cells(charts[c], a, b)) {
                        const auto it = luxel_at.find(cell);
                        if (it == luxel_at.end()) continue;
                        bool& open = mine.try_emplace(cell, false).first->second;
                        const LuxelSample& l = luxels[it->second];
                        if (!open) open = l.is_sampled() || edge_copy_reachable(tree, a, b, l);
                    }
                }
            }
            for (const auto& [cell, open] : mine) copies[cell].push_back({luxel_at[cell], open});
        }
        for (auto& [cell, list] : copies) {
            if (list.size() < 2) continue;
            std::sort(list.begin(), list.end(), [](const Copy& p, const Copy& q) { return p.luxel < q.luxel; });
            std::vector<std::uint32_t> g;
            for (const Copy& copy : list) g.push_back(copy.luxel | (copy.open ? 0u : kEdgeCopyClosed));
            groups.push_back(std::move(g));
        }
    });
    std::vector<std::vector<std::uint32_t>> groups;
    for (auto& g : chart_groups) std::move(g.begin(), g.end(), std::back_inserter(groups));
    // Groups in order of their smallest member, in CSR form (groups are disjoint: the order is total).
    std::sort(groups.begin(), groups.end(), [](const auto& p, const auto& q) { return p.front() < q.front(); });
    SharedEdgeCells out;
    for (const auto& g : groups) {
        if (out.offsets.empty()) out.offsets.push_back(0);
        out.members.insert(out.members.end(), g.begin(), g.end());
        out.offsets.push_back(static_cast<std::uint32_t>(out.members.size()));
    }
    return out;
}

}  // namespace hlradc::scene::builder
