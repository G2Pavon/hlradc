#include <bsp/LightmapCharts.h>

#include <bsp/BrushModels.h>
#include <bsp/CoplanarEdges.h>
#include <bsp/FaceGeometry.h>
#include <bsp/FaceLuxelGeometry.h>

#include <cstdlib>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <optional>
#include <tuple>
#include <utility>

namespace hlradc::bsp {
namespace {

using math::Vec3;

/// Texture offsets up to this magnitude (texels) are grouped by their phase alone, which bounds
/// a LatticeTransform's shift (du, dv) by 2 * 2^20 / 16. Larger offsets (never authored in practice) must match exactly.
constexpr double kMaxShiftableOffset = 1048576.0;

/// A signed permutation of the texture axes: (S', T') = P (S, T), P = [[p00, p01], [p10, p11]]
/// with one non-zero entry (+-1) per row and column. Lattice coordinates and offsets transform alike:
/// (u', v') = P (u, v).
struct SignedPermutation {
    std::int32_t p00{1}, p01{0}, p10{0}, p11{1};
};

/// The 8 rotations / reflections of the square grid.
constexpr std::array<SignedPermutation, 8> kSquareSymmetries{{
    {1, 0, 0, 1}, {0, 1, -1, 0}, {-1, 0, 0, -1}, {0, -1, 1, 0},
    {1, 0, 0, -1}, {0, 1, 1, 0}, {-1, 0, 0, 1}, {0, -1, -1, 0}}};

/// Texture axes of two faces describe the same lattice when they agree to this fraction of their
/// largest component: editors leave rotation noise (1e-16, 1e-32) where a rotated axis should be
/// 0, and a relative 1e-6 moves a lattice point by 2e-3 luxel at 32768 units from the origin.
constexpr double kLatticeAxisTolerance = 1e-6;
/// Permuted offsets must differ by whole luxels to within this fraction of a luxel.
constexpr double kLatticeOffsetTolerance = 1e-3;

/// A face's texture projection in double: rows S and T (xyz, offset).
using Projection = std::array<std::array<double, 4>, 2>;

Projection projection_of(const BspFile& bsp, const DFace& face) {
    const TexInfo& tex = bsp.texinfo[static_cast<std::size_t>(face.texinfo)];
    Projection p{};
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t c = 0; c < 4; ++c) p[r][c] = tex.vecs[r][c];
    }
    return p;
}

/// The integer map from b's lattice coordinates to a's when both faces' lattices are one set of
/// points: a's (S, T) equals P (S_b, T_b) for a grid symmetry P (within kLatticeAxisTolerance),
/// and a's offsets equal P's permuted offsets of b plus 16 times an integer shift (within
/// kLatticeOffsetTolerance luxels; offsets beyond kMaxShiftableOffset must match exactly). Then
/// (u_a, v_a) = P (u_b, v_b) + shift.
std::optional<LatticeTransform> lattice_relation(const Projection& a, const Projection& b) {
    double scale = 0.0;
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t c = 0; c < 3; ++c) scale = std::max(scale, std::abs(a[r][c]));
    }
    if (!(scale > 0.0)) return std::nullopt;
    const double tolerance = kLatticeAxisTolerance * scale;
    for (const SignedPermutation& p : kSquareSymmetries) {
        const std::array<std::array<std::int32_t, 2>, 2> rows{{{p.p00, p.p01}, {p.p10, p.p11}}};
        bool same = true;
        std::array<std::int32_t, 2> shift{};
        for (std::size_t r = 0; r < 2 && same; ++r) {
            const std::size_t from = rows[r][0] != 0 ? 0 : 1;  // P's row r copies +-row `from` of b
            const double sign = rows[r][from];
            for (std::size_t c = 0; c < 3; ++c) {
                if (std::abs(a[r][c] - sign * b[from][c]) > tolerance) same = false;
            }
            const double offset_a = a[r][3];
            const double offset_b = sign * b[from][3];
            if (std::abs(offset_a) > kMaxShiftableOffset || std::abs(offset_b) > kMaxShiftableOffset) {
                if (offset_a != offset_b) same = false;
                continue;
            }
            const double luxels = (offset_a - offset_b) / static_cast<double>(kLuxelSize);
            const double whole = std::round(luxels);
            if (std::abs(luxels - whole) > kLatticeOffsetTolerance) same = false;
            shift[r] = static_cast<std::int32_t>(whole);
        }
        if (same) return LatticeTransform{p.p00, p.p01, p.p10, p.p11, shift[0], shift[1]};
    }
    return std::nullopt;
}

struct Box {
    Vec3 lo, hi;
};

Box bounds(const std::vector<Vec3>& polygon) {
    Box b{polygon.front(), polygon.front()};
    for (const Vec3& p : polygon) {
        b.lo = {std::min(b.lo.x, p.x), std::min(b.lo.y, p.y), std::min(b.lo.z, p.z)};
        b.hi = {std::max(b.hi.x, p.x), std::max(b.hi.y, p.y), std::max(b.hi.z, p.z)};
    }
    return b;
}

bool boxes_touch(const Box& a, const Box& b) {
    const float e = kSharedEdgeDistance;
    return a.lo.x <= b.hi.x + e && b.lo.x <= a.hi.x + e && a.lo.y <= b.hi.y + e && b.lo.y <= a.hi.y + e &&
           a.lo.z <= b.hi.z + e && b.lo.z <= a.hi.z + e;
}

/// Union-find over face indices (path halving, union by smaller root index for determinism).
struct DisjointSets {
    std::vector<std::uint32_t> parent;
    explicit DisjointSets(std::size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0u); }
    std::uint32_t find(std::uint32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(std::uint32_t a, std::uint32_t b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
    }
};

}  // namespace

std::expected<ChartPartition, BspError> build_lightmap_charts(const BspFile& bsp, LightmapFaceMask mask,
                                                             std::int32_t max_rect_steps) {
    const FaceLuxelGeometry reconstructor(bsp, max_rect_steps);
    const auto face_count = static_cast<std::uint32_t>(bsp.faces.size());
    const std::vector<std::uint32_t> models = face_model_indices(bsp);

    // Every lightmapped face: its lattice (validates the face), polygon, bounds and projection,
    // grouped by model, plane and side.
    std::vector<LightmapLattice> lattices(face_count);
    std::vector<std::vector<math::DVec3>> polygons(face_count);
    std::vector<Box> boxes(face_count);
    std::vector<Projection> projections(face_count);
    std::vector<bool> lit(face_count, false);
    std::map<std::tuple<std::uint32_t, std::int32_t, std::int32_t>, std::vector<std::uint32_t>> planes;
    for (std::uint32_t f = 0; f < face_count; ++f) {
        const auto has = reconstructor.is_lightmapped(f, mask);
        if (!has) return std::unexpected(has.error());
        if (!*has) continue;
        auto lattice = reconstructor.lattice(f);
        if (!lattice) return std::unexpected(std::move(lattice.error()));
        auto polygon = face_polygon(bsp, f);
        if (!polygon) return std::unexpected(std::move(polygon.error()));

        lit[f] = true;
        lattices[f] = *lattice;
        boxes[f] = bounds(*polygon);
        for (const Vec3& v : *polygon) polygons[f].push_back(math::to_dvec3(v));
        projections[f] = projection_of(bsp, bsp.faces[f]);
        const std::uint32_t model = models[f] == kNoModel ? 0 : models[f];  // in no model's range: the world's
        planes[{model, bsp.faces[f].planenum, bsp.faces[f].side != 0 ? 1 : 0}].push_back(f);  // ascending
    }

    // Join faces of one plane and side with the same lattice that share a piece of boundary. The
    // joins that merge two sets form a spanning forest; each keeps the map between its faces.
    struct Join {
        std::uint32_t a, b;
        LatticeTransform b_to_a;
    };
    std::vector<Join> joins;
    DisjointSets sets(face_count);
    for (const auto& [plane, faces] : planes) {
        for (std::size_t x = 0; x < faces.size(); ++x) {
            for (std::size_t y = x + 1; y < faces.size(); ++y) {
                const std::uint32_t a = faces[x];
                const std::uint32_t b = faces[y];
                if (sets.find(a) == sets.find(b) || !boxes_touch(boxes[a], boxes[b])) continue;
                const auto relation = lattice_relation(projections[a], projections[b]);
                if (!relation || !polygons_share_edge(polygons[a], polygons[b])) continue;
                sets.unite(a, b);
                joins.push_back({a, b, *relation});
            }
        }
    }

    // Number the components in order of their smallest face (the root, by construction).
    ChartPartition out;
    out.face_chart.assign(face_count, kNoLightmapChart);
    out.face_transform.assign(face_count, LatticeTransform{});
    std::vector<std::uint32_t> root_chart(face_count, kNoLightmapChart);
    for (std::uint32_t f = 0; f < face_count; ++f) {
        if (!lit[f]) continue;
        const std::uint32_t root = sets.find(f);
        if (root_chart[root] == kNoLightmapChart) {
            root_chart[root] = static_cast<std::uint32_t>(out.charts.size());
            out.charts.push_back(LightmapChart{lattices[f], {}});
        }
        const std::uint32_t chart = root_chart[root];
        out.face_chart[f] = chart;
        out.charts[chart].faces.push_back(f);
    }

    // The first face (the root) defines a chart's numbering; every other face maps into it by
    // composing the joins on its path from the root (integer maps: exact).
    std::vector<std::vector<std::pair<std::uint32_t, LatticeTransform>>> next(face_count);  // to neighbour: its map into me
    for (const Join& j : joins) {
        next[j.a].push_back({j.b, j.b_to_a});
        next[j.b].push_back({j.a, inverse(j.b_to_a)});
    }
    std::vector<bool> placed(face_count, false);
    for (const LightmapChart& chart : out.charts) {
        const std::uint32_t root = chart.faces.front();
        placed[root] = true;
        std::vector<std::uint32_t> queue{root};
        for (std::size_t q = 0; q < queue.size(); ++q) {
            const std::uint32_t f = queue[q];
            for (const auto& [g, g_to_f] : next[f]) {
                if (placed[g]) continue;
                placed[g] = true;
                out.face_transform[g] = compose(out.face_transform[f], g_to_f);
                queue.push_back(g);
            }
        }
    }
    return out;
}

}  // namespace hlradc::bsp
