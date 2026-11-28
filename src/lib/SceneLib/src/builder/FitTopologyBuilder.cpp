#include <scene/builder/FitTopologyBuilder.h>

#include <parallel/ParallelFor.h>

#include <array>
#include <map>
#include <numeric>
#include <optional>

namespace hlradc::scene::builder {

namespace {

std::uint32_t find(std::vector<std::uint32_t>& parent, std::uint32_t x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
}

/// What build_fit_topology's per-face steps read (milestone 33 step 4.4).
struct TopologyInputs {
    const SolidSpace& space;
    std::span<const PlanarPolygon> polygons;
    std::span<const SceneFace> faces;
    std::span<const ChartFrame> charts;
    std::span<const LuxelSample> luxels;
    std::span<const std::vector<math::Vec3>> face_polygons;
    std::span<const PhongFace> phong;
    std::span<const LuxelSample> footprint_samples;
    std::vector<std::uint32_t> first_footprint;  ///< Per luxel, its first footprint sub-sample (0xFFFFFFFF: none).
};

/// Whether a point of face `f` is visible: inside its polygon and its trace origin out of solid. nullopt: a tree error,
/// kept in `error`.
struct FaceVisibility {
    const TopologyInputs& in;
    std::size_t f;
    std::optional<bsp::BspError>& error;

    std::optional<bool> operator()(const math::Vec3& p) const {
        if (closest_point_on_polygon(in.polygons[f], math::DVec3{p.x, p.y, p.z}).second > 0.0) return false;
        const auto solid = in_solid(in.space, p + in.faces[f].normal * kNormalOffsetEpsilon, static_cast<std::uint32_t>(f));
        if (!solid) {
            error = solid.error();
            return std::nullopt;
        }
        return !*solid;
    }
};

/// Per luxel, the sample its cell's candidate sets are read from: a luxel index, or kFitSetFromFootprint | a footprint
/// sub-sample's index, or kFitSetNone (a cell of a face that is not fitted: its sets stay 0).
constexpr std::uint32_t kFitSetFromFootprint = 0x80000000u;
constexpr std::uint32_t kFitSetNone = 0xFFFFFFFFu;

/// Groups and pieces through the smooth edges: fitted faces joined by a smooth edge share a group (the lowest face is
/// its root; groups in root order), and each such edge is a tie piece once (coplanar or a fold).
void fit_groups(std::span<const std::uint8_t> fitted, std::span<const SceneFace> faces, const SmoothEdges& smooth_edges, FitTopology& topo) {
    const std::size_t face_count = faces.size();
    const auto is_fitted = [&](std::size_t f) { return f < fitted.size() && fitted[f] != 0; };
    std::vector<std::uint32_t> parent(face_count);
    std::iota(parent.begin(), parent.end(), 0u);
    for (std::uint32_t f = 0; f < face_count; ++f) {
        if (!is_fitted(f)) continue;
        for (const SmoothEdgePiece& e : smooth_edges.of_face(f)) {
            const std::uint32_t g = e.neighbour;
            if (!is_fitted(g)) continue;
            parent[find(parent, std::max(f, g))] = find(parent, std::min(f, g));
            if (f < g) {
                const double d = static_cast<double>(math::dot(faces[f].normal, faces[g].normal));
                topo.pieces.push_back({f, g, e.start, e.end, d < kCoplanarNormalDot});
            }
        }
    }
    topo.group_of_face.assign(face_count, kNoFitGroup);
    std::map<std::uint32_t, std::vector<std::uint32_t>> by_root;  // ordered by root = lowest face of the group
    for (std::uint32_t f = 0; f < face_count; ++f) {
        if (is_fitted(f)) by_root[find(parent, f)].push_back(f);
    }
    topo.group_offsets.push_back(0);
    for (const auto& [root, members] : by_root) {
        const auto g = static_cast<std::uint32_t>(topo.group_offsets.size() - 1);
        for (const std::uint32_t f : members) {
            topo.group_of_face[f] = g;
            topo.group_faces.push_back(f);
        }
        topo.group_offsets.push_back(static_cast<std::uint32_t>(topo.group_faces.size()));
    }
}

/// Front-facing Phong normal at point `p` of a non-flat face (zero when flat or back-facing).
math::Vec3 front_facing_phong(std::span<const math::Vec3> poly, const math::Vec3& face_normal, const PhongFace& pf,
                              const math::Vec3& p) {
    const math::Vec3 n = phong_normal(poly, face_normal, pf, p);
    if (n == face_normal || !(math::dot(n, face_normal) > 0.0f)) return math::Vec3{};
    return n;
}

/// Face `f`'s cells: the mask of visible 4 x 4 sub-points and the lattice point (kFitCentreVisible), the shading
/// normal at the lattice point (zero: flat), and per-subpoint Phong normals on non-flat faces. Counts the visible
/// sub-points in `visible_sub_points`. False on a tree error.
bool mark_visible_cells(const TopologyInputs& in, std::size_t f, const FaceVisibility& visible, FitTopology& topo,
                        std::uint32_t& visible_sub_points,
                        std::vector<std::pair<std::uint32_t, std::array<math::Vec3, 16>>>& sub_shading_out) {
    const SceneFace& sf = in.faces[f];
    const bool has_phong =
        f < in.phong.size() && !in.phong[f].flat() && f < in.face_polygons.size() && !in.face_polygons[f].empty();
    for (std::int32_t k = 0; k < sf.width * sf.height; ++k) {
        const std::uint32_t i = sf.first_luxel + static_cast<std::uint32_t>(k);
        if (i >= in.luxels.size() || in.luxels[i].chart >= in.charts.size()) continue;
        const ChartFrame& chart = in.charts[in.luxels[i].chart];
        std::uint32_t mask = 0;
        std::array<math::Vec3, 16> subs{};
        bool any_sub_phong = false;
        for (int b = 0; b < kFitGrid; ++b) {
            for (int a = 0; a < kFitGrid; ++a) {
                const math::Vec3 sp = fit_subpoint(chart, in.luxels[i], a, b);
                const auto v = visible(sp);
                if (!v) return false;
                if (*v) {
                    const int idx = b * kFitGrid + a;
                    mask |= 1u << idx;
                    ++visible_sub_points;
                    if (has_phong) {
                        const math::Vec3 sn = front_facing_phong(in.face_polygons[f], sf.normal, in.phong[f], sp);
                        subs[static_cast<std::size_t>(idx)] = sn;
                        any_sub_phong = any_sub_phong || sn != math::Vec3{};
                    }
                }
            }
        }
        const math::Vec3 centre = chart.to_world(static_cast<float>(in.luxels[i].lattice_u), static_cast<float>(in.luxels[i].lattice_v));
        const auto vc = visible(centre);
        if (!vc) return false;
        if (*vc) mask |= kFitCentreVisible;
        topo.cell_visible[i] = mask;
        if (has_phong) {
            topo.cell_shading[i] = front_facing_phong(in.face_polygons[f], sf.normal, in.phong[f], centre);
            if (any_sub_phong) sub_shading_out.emplace_back(i, subs);
        }
    }
    return true;
}

/// A small face's fine points (fewer than kFitFineFaceSubPoints visible sub-points): the visible ones of a kFitFineGrid grid
/// per luxel, each with its Phong normal (zero: flat). False on a tree error.
bool add_fine_points(const TopologyInputs& in, std::size_t f, const FaceVisibility& visible, std::vector<FitFinePoint>& fine) {
    const SceneFace& sf = in.faces[f];
    const bool has_phong =
        f < in.phong.size() && !in.phong[f].flat() && f < in.face_polygons.size() && !in.face_polygons[f].empty();
    for (std::int32_t k = 0; k < sf.width * sf.height; ++k) {
        const std::uint32_t i = sf.first_luxel + static_cast<std::uint32_t>(k);
        if (i >= in.luxels.size() || in.luxels[i].chart >= in.charts.size()) continue;
        const ChartFrame& chart = in.charts[in.luxels[i].chart];
        for (int b = 0; b < kFitFineGrid; ++b) {
            for (int a = 0; a < kFitFineGrid; ++a) {
                const float du = (static_cast<float>(a) + 0.5f) / static_cast<float>(kFitFineGrid) - 0.5f;
                const float dv = (static_cast<float>(b) + 0.5f) / static_cast<float>(kFitFineGrid) - 0.5f;
                const math::Vec3 p = chart.to_world(static_cast<float>(in.luxels[i].lattice_u) + du, static_cast<float>(in.luxels[i].lattice_v) + dv);
                const auto v = visible(p);
                if (!v) return false;
                if (*v) {
                    const math::Vec3 n = has_phong ? front_facing_phong(in.face_polygons[f], sf.normal, in.phong[f], p) : math::Vec3{};
                    fine.push_back({i, p, n});
                }
            }
        }
    }
    return true;
}

/// Candidate sets: the luxel's own when it is a sample of its own face (valid, not continued), else its first footprint
/// sub-sample's, else the nearest such luxel's of the face (`set_source`).
void assign_set_sources(const TopologyInputs& in, std::size_t f, std::span<std::uint32_t> set_source) {
    const SceneFace& sf = in.faces[f];
    const auto own = [&](std::uint32_t i) { return in.luxels[i].valid && !in.luxels[i].continued(); };
    for (std::int32_t k = 0; k < sf.width * sf.height; ++k) {
        const std::uint32_t i = sf.first_luxel + static_cast<std::uint32_t>(k);
        if (i >= in.luxels.size()) continue;
        std::uint32_t source = i;
        if (!own(i)) {
            if (in.first_footprint[i] < in.footprint_samples.size()) {
                source = kFitSetFromFootprint | in.first_footprint[i];
            } else {
                std::int32_t best = -1, best_d = 1 << 30;
                const std::int32_t x = k % sf.width, y = k / sf.width;
                for (std::int32_t q = 0; q < sf.width * sf.height; ++q) {
                    if (!own(sf.first_luxel + static_cast<std::uint32_t>(q))) continue;
                    const std::int32_t d = std::max(std::abs(q % sf.width - x), std::abs(q / sf.width - y));
                    if (d < best_d) {
                        best_d = d;
                        best = q;
                    }
                }
                if (best >= 0) source = sf.first_luxel + static_cast<std::uint32_t>(best);
            }
        }
        set_source[i] = source;
    }
}

/// Every cell's candidate sets (FitTopology::cell_light_set, cell_emitter_set), read from the sample `set_source` names.
void assign_fit_candidate_sets(FitTopology& topo, std::span<const std::uint32_t> set_source, std::span<const LuxelSample> luxels,
                               std::span<const LuxelSample> footprint_samples) {
    for (std::size_t i = 0; i < set_source.size(); ++i) {
        const std::uint32_t source = set_source[i];
        topo.cell_light_set[i] = topo.cell_emitter_set[i] = 0;
        if (source == kFitSetNone) continue;
        const LuxelSample& from = (source & kFitSetFromFootprint) != 0u ? footprint_samples[source & ~kFitSetFromFootprint]
                                                                        : luxels[source];
        topo.cell_light_set[i] = from.light_set;
        topo.cell_emitter_set[i] = from.emitter_set;
    }
}

}  // namespace

std::vector<std::uint8_t> fitted_faces(std::span<const SceneFace> faces, std::span<const PlanarPolygon> polygons,
                                       std::span<const Emitter> emitters) {
    std::vector<std::uint8_t> fitted(faces.size(), 0);
    for (std::size_t f = 0; f < fitted.size(); ++f) fitted[f] = faces[f].has_lightmap() && !polygons[f].empty() ? 1 : 0;
    for (const Emitter& e : emitters) {
        if (e.face_index < fitted.size()) fitted[e.face_index] = 0;  // its lightmap is the emitter's own value
    }
    return fitted;
}

std::expected<FitTopology, bsp::BspError> build_fit_topology(const SolidSpace& space, std::span<const PlanarPolygon> polygons,
                                                             std::span<const SceneFace> faces, std::span<const ChartFrame> charts,
                                                             std::span<const LuxelSample> luxels, const SmoothEdges& smooth_edges,
                                                             std::span<const std::uint8_t> fitted,
                                                             std::span<const std::vector<math::Vec3>> face_polygons,
                                                             std::span<const PhongFace> phong, std::span<const FootprintLuxel> footprint,
                                                             std::span<const LuxelSample> footprint_samples, unsigned threads) {
    const std::size_t face_count = faces.size();
    const auto is_fitted = [&](std::size_t f) { return f < fitted.size() && fitted[f] != 0; };
    FitTopology topo;
    fit_groups(fitted, faces, smooth_edges, topo);

    // Visible sub-points per luxel cell; small faces' fine points; shading normals and sets per cell.
    topo.cell_visible.assign(luxels.size(), 0);
    topo.cell_shading.assign(luxels.size(), math::Vec3{});
    topo.cell_sub_shading_first.assign(luxels.size(), kNoSubShading);
    topo.cell_light_set.assign(luxels.size(), 0);
    topo.cell_emitter_set.assign(luxels.size(), 0);
    std::vector<std::uint32_t> set_source(luxels.size(), kFitSetNone);
    topo.fine_face.assign(face_count, 0);
    TopologyInputs in{space, polygons, faces, charts, luxels, face_polygons, phong, footprint_samples,
                      std::vector<std::uint32_t>(luxels.size(), 0xFFFFFFFFu)};
    for (const FootprintLuxel& fl : footprint) {
        if (fl.luxel < luxels.size() && fl.sample_count > 0) in.first_footprint[fl.luxel] = fl.first_sample;
    }
    std::vector<std::optional<bsp::BspError>> errors(face_count);
    std::vector<std::vector<FitFinePoint>> fine(face_count);
    std::vector<std::vector<std::pair<std::uint32_t, std::array<math::Vec3, 16>>>> sub_shading_of(face_count);
    parallel::parallel_for(face_count, threads, [&](std::size_t f) {
        if (!is_fitted(f) || polygons[f].empty()) return;
        const FaceVisibility visible{in, f, errors[f]};
        std::uint32_t visible_sub_points = 0;
        if (!mark_visible_cells(in, f, visible, topo, visible_sub_points, sub_shading_of[f])) return;
        if (visible_sub_points < kFitFineFaceSubPoints) {
            topo.fine_face[f] = 1;
            if (!add_fine_points(in, f, visible, fine[f])) return;
        }
        assign_set_sources(in, f, set_source);
    }, 8);
    for (const auto& e : errors) {
        if (e) return std::unexpected(*e);
    }
    for (const auto& points : fine) topo.fine_points.insert(topo.fine_points.end(), points.begin(), points.end());
    for (const auto& face_subs : sub_shading_of) {
        for (const auto& [luxel, subs] : face_subs) {
            topo.cell_sub_shading_first[luxel] = static_cast<std::uint32_t>(topo.sub_shading.size());
            topo.sub_shading.insert(topo.sub_shading.end(), subs.begin(), subs.end());
        }
    }
    assign_fit_candidate_sets(topo, set_source, luxels, footprint_samples);
    return topo;
}

}  // namespace hlradc::scene::builder
