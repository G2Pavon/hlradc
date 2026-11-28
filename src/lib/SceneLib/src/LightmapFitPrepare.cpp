#include <scene/LightmapFitStage.h>

// prepare_fit (split from LightmapFitStage.cpp in milestone 22 step 5.3): everything of a fit that does
// not depend on the samples' values (FitPlan.h): the points' order by cell, each cell's reachable
// neighbour cells (the band limit's segment tests), and per group its least-squares geometry, prepared
// system and bound supports. The types its state holds by value come first (the two spatial grids, the cells' lists),
// then that state (FitPreparation) and its steps, and prepare_fit, which runs them, last.

#include "FitPlan.h"

#include <scene/BakeScene.h>
#include <scene/LightmapFit.h>
#include <math/dvec.h>
#include <parallel/ParallelFor.h>

#include <bvh/BvhConstants.h>
#include <bvh/BvhTraversal.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace hlradc::scene {

namespace {

using math::Vec3;

/// The cell keys of the uniform point grid that exterior luxels' supports were searched in (milestone 17;
/// cubes of `cell` units): which keys a search around a point visited per axis, and a point's own. The
/// grid itself is gone: since milestone 19 step 2.A.2 the candidates come from the groups' cell grid
/// (GroupGrid) and only pass through these keys, so that the supports stay bit for bit the old search's.
/// (Until milestone 24 the grid was still built, a sort and a hash map over every point, 0.1-0.7 s on
/// the benchmark maps, and never queried.)
class SupportKeys {
public:
    explicit SupportKeys(float cell) : cell_(cell) {}

    /// The per-axis keys a search of radius `reach` around p visited (it visited their product), and a
    /// point's: q was visited iff each of its axis keys is among them (milestone 19 step 2.A.2).
    struct AxisKeys {
        std::array<std::vector<std::uint64_t>, 3> keys;
        [[nodiscard]] bool contains(const std::array<std::uint64_t, 3>& k) const {
            for (std::size_t a = 0; a < 3; ++a) {
                if (std::find(keys[a].begin(), keys[a].end(), k[a]) == keys[a].end()) return false;
            }
            return true;
        }
    };
    /// Into `k` (its vectors' capacity kept across calls; milestone 32 step 1.4).
    void axis_keys(const Vec3& p, float reach, AxisKeys& k) const {
        const int span = static_cast<int>(std::ceil(reach / cell_));
        for (std::vector<std::uint64_t>& keys : k.keys) keys.clear();
        for (int d = -span; d <= span; ++d) {
            const Vec3 q = p + Vec3{static_cast<float>(d) * cell_, static_cast<float>(d) * cell_, static_cast<float>(d) * cell_};
            k.keys[0].push_back(axis(q.x));
            k.keys[1].push_back(axis(q.y));
            k.keys[2].push_back(axis(q.z));
        }
    }
    [[nodiscard]] std::array<std::uint64_t, 3> point_keys(const Vec3& p) const { return {axis(p.x), axis(p.y), axis(p.z)}; }
    [[nodiscard]] float cell() const noexcept { return cell_; }

private:
    [[nodiscard]] std::uint64_t axis(float v) const { return static_cast<std::uint64_t>(static_cast<std::int64_t>(std::floor(v / cell_)) & 0x1FFFFF); }
    float cell_;
};

/// Cells (points) by (group, cube): each group its own cube size, at least the reach of every query
/// made from it, so a query visits 3 x 3 x 3 cubes of its own group whatever the texture scale
/// (milestone 19 step 2.A.1: the point grid's fixed 40-unit cubes cost a kz_dirtblock2 query at 80-unit
/// luxels 11^3 lookups, most into other groups).
class GroupGrid {
public:
    GroupGrid(std::span<const Vec3> positions, std::span<const std::uint32_t> groups, std::span<const double> cube_of_group)
        : cube_(cube_of_group.begin(), cube_of_group.end()) {
        std::vector<std::pair<Key, std::uint32_t>> entries;
        entries.reserve(positions.size());
        for (std::uint32_t i = 0; i < positions.size(); ++i) entries.push_back({key(groups[i], positions[i], 0, 0, 0), i});
        std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
            return a.first < b.first || (a.first == b.first && a.second < b.second);
        });
        items_.reserve(entries.size());
        for (std::size_t k = 0; k < entries.size(); ++k) {
            if (k == 0 || !(entries[k].first == entries[k - 1].first)) {
                keys_.push_back(entries[k].first);
                starts_.push_back(static_cast<std::uint32_t>(items_.size()));
            }
            items_.push_back(entries[k].second);
        }
        starts_.push_back(static_cast<std::uint32_t>(items_.size()));
    }

    /// Calls fn(index) for every point of `group` in the 27 cubes around p: every point of the group
    /// within the group's cube size of p, and others. The cubes' keys are sorted with z last (milestone 32 step
    /// 3.1: a flat table instead of a node-based hash map), so the 3 cubes of each (x, y) column are one binary
    /// search and a scan. The callers sort what they collect: the order of the cubes is free.
    template <typename Fn>
    void near(std::uint32_t group, const Vec3& p, Fn&& fn) const {
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                const Key first = key(group, p, dx, dy, -1);
                auto it = std::lower_bound(keys_.begin(), keys_.end(), first);
                for (; it != keys_.end() && it->group == first.group && it->x == first.x && it->y == first.y && it->z <= first.z + 2; ++it) {
                    const auto k = static_cast<std::size_t>(it - keys_.begin());
                    for (std::uint32_t i = starts_[k]; i < starts_[k + 1]; ++i) fn(items_[i]);
                }
            }
        }
    }

private:
    struct Key {
        std::uint32_t group;
        std::int64_t x, y, z;
        [[nodiscard]] friend bool operator==(const Key&, const Key&) noexcept = default;
        [[nodiscard]] friend bool operator<(const Key& a, const Key& b) noexcept {
            return std::tie(a.group, a.x, a.y, a.z) < std::tie(b.group, b.x, b.y, b.z);
        }
    };
    [[nodiscard]] Key key(std::uint32_t group, const Vec3& p, int dx, int dy, int dz) const {
        const double c = cube_[group];
        return {group, static_cast<std::int64_t>(std::floor(static_cast<double>(p.x) / c)) + dx,
                static_cast<std::int64_t>(std::floor(static_cast<double>(p.y) / c)) + dy,
                static_cast<std::int64_t>(std::floor(static_cast<double>(p.z) / c)) + dz};
    }
    std::vector<double> cube_;
    std::vector<std::uint32_t> items_;
    std::vector<Key> keys_;              ///< The cubes holding points, ascending, each once.
    std::vector<std::uint32_t> starts_;  ///< Per key its first item, then items_.size().
};

/// A list per cell, made by parallel_ranges over the cells in ranges of `range`: each range appends its cells'
/// lists, in cell order, to its own block and records their lengths (milestone 32 step 1.4: one growing block per
/// range instead of one per cell); flatten() concatenates them into offsets and a flat list.
struct CellLists {
    CellLists(std::size_t cells, std::size_t range) : count(cells, 0), range_(range), blocks_((cells + range - 1) / range) {}

    std::vector<std::uint32_t> count;  ///< Per cell, its list's length.

    /// The block of the range starting at cell `first`.
    [[nodiscard]] std::vector<std::uint32_t>& block(std::size_t first) { return blocks_[first / range_]; }

    /// offsets (count + 1) and flat (every list, cell after cell); the blocks are freed.
    void flatten(std::vector<std::uint32_t>& offsets, std::vector<std::uint32_t>& flat) {
        offsets.assign(count.size() + 1, 0);
        for (std::size_t c = 0; c < count.size(); ++c) offsets[c + 1] = offsets[c] + count[c];
        flat.reserve(offsets.back());
        for (std::vector<std::uint32_t>& b : blocks_) {
            flat.insert(flat.end(), b.begin(), b.end());
            std::vector<std::uint32_t>().swap(b);
        }
    }

private:
    std::size_t range_;
    std::vector<std::vector<std::uint32_t>> blocks_;
};

/// The margin of segments_clear's box (units).
constexpr double kClearReachMargin = 0.125;

/// prepare_fit's state (milestone 33 step 4.7): the scene, the options, the plan it fills, and what its steps derive
/// and share (cells and their lattice points, the cell grid, folds, trace points, the supports' per-face lists). Each
/// step is a member, called by prepare_fit in order; the rules the steps share (same_surface, reaches,
/// segments_clear) are const members.
struct FitPreparation {
    FitPreparation(const BakeScene& scene_in, const bvh::Bvh* occluders_in, const LightmapFitOptions& options_in, FitPlan& plan)
        : scene(scene_in), topo(scene_in.fit_topology), occluders(occluders_in), options(options_in), P(plan) {}

    const BakeScene& scene;
    const FitTopology& topo;
    const bvh::Bvh* occluders;
    const LightmapFitOptions& options;
    FitPlan& P;
    const std::vector<FitPoint>& points{P.layout};
    std::size_t n{0};
    std::size_t cells{0};
    std::vector<Vec3> lattice_points;
    std::vector<std::uint32_t> cell_groups;
    std::optional<GroupGrid> cell_grid;
    std::vector<double> face_coupling;
    const SupportKeys support_keys{24.0f};  // the old search's cubes: its queries reached 1.5 luxels
    std::vector<std::pair<std::uint32_t, std::uint32_t>> folds;
    // Faces of one side of the surface (F1): the same face, or normals strictly within
    // options.surface_angle_degrees (by 1e-4 in the cosine: faces exactly at the angle, such as an
    // octagon's facets 90 degrees apart, are out whatever the normals' rounding).
    const double surface_cos{options.surface_angle_degrees >= 180.0 ? -2.0
                                                                     : std::cos(options.surface_angle_degrees * 3.14159265358979323846 / 180.0) + 1e-4};
    std::vector<Vec3> nearest_visible_points;
    std::vector<std::vector<std::uint32_t>> group_pieces;
    // The supports' state (prepare_supports, face_supports).
    static constexpr std::uint32_t kNoCell = 0xFFFFFFFFu;
    std::vector<std::uint32_t> dense_of_luxel;
    std::vector<std::vector<std::uint32_t>> face_cells;  // ascending
    std::vector<std::vector<std::uint32_t>> face_support_offsets;
    std::vector<std::vector<std::uint32_t>> face_support;
    std::vector<double> cell_radius;
    std::optional<GroupGrid> support_grid;

    [[nodiscard]] std::uint32_t group_of(std::uint32_t face) const { return topo.group_of_face[face]; }

    /// The points of a fit group, ordered by cell (FitPlan::order, layout), and each cell's first point.
    void lay_out(std::span<const FitPoint> points_in);

    /// A cell is represented by its lattice point (the same for every lightstyle's samples).
    void find_representatives();

    /// The faces' point ranges, and each point's node on its face's fit grid (-1 off it).
    void place_on_grids();

    /// The reach of a cell's queries (2.5 luxels of its face).
    [[nodiscard]] float query_radius(std::size_t c) const {
        return static_cast<float>((options.tent_radius + 1.5) / std::max(1e-6f, math::length(scene.faces[points[P.cell_first[c]].face].lightmap_s)));
    }

    /// The cells' groups and their grid: per group a cube at least as large as its cells' reach (milestone 19 step
    /// 2.A.1: the point grid's fixed 40-unit cubes cost a query at 80-unit luxels 11^3 lookups, and built each visited
    /// cube's key from p + offset in float, so near multiples of the cube a query skipped a cube or visited one
    /// twice: missing or doubled reachable cells, finding I7).
    void group_cells();

    /// S5 (LightmapFitOptions::coupling_area): each face's coupling factor from its samples' weight.
    void couple_faces();

    /// S3: the tent never wider than the face (LightmapFitOptions::face_radius).
    void limit_radii();

    /// The face pairs joined by a fold, sorted (fold_pair).
    void collect_folds();
    [[nodiscard]] bool fold_pair(std::uint32_t a, std::uint32_t b) const {
        return std::binary_search(folds.begin(), folds.end(), std::pair{std::min(a, b), std::max(a, b)});
    }
    [[nodiscard]] bool same_surface(std::uint32_t a, std::uint32_t b) const {
        return a == b || static_cast<double>(math::dot(scene.faces[a].normal, scene.faces[b].normal)) > surface_cos;
    }

    /// A cell's trace point: its point nearest to its lattice point (the lattice point itself when the
    /// cell's centre is visible). Its points are visible (inside the polygon, trace origin out of solid);
    /// a boundary cell's lattice point may lie inside an occluder standing on the face, or past it, where
    /// a clear segment from it proves nothing (milestone 21 phase 1: the two floors of dev.bsp's 45-degree
    /// slabs each hold a cell at the same lattice point under the slab, a zero-length "clear" segment).
    void find_trace_points();

    /// Reachable neighbour cells (sorted), per cell: the candidates (same surface, within reach), then either the
    /// box proof for all of them or a segment test per candidate. Each range of cells appends its cells' lists to one
    /// block (milestone 32 step 1.4: not a growing vector per cell); the caller flattens them in order.
    [[nodiscard]] CellLists reach_lists() const;

    /// Whether no segment `reaches` would trace from cell c to any of `candidates` can hit an occluder (milestone 32
    /// step 3.1): every such segment runs between points 1 unit off their faces (both cells' lattice and trace
    /// points), so it lies in the box of those points in c's face frame; when no occluder triangle meets that box,
    /// inflated by kClearReachMargin, no ray along them can hit, and every candidate is reached without a ray. The
    /// footprint builder's clear-footprint rule (FootprintBuilder.h), with its one caveat: a ray lying IN a
    /// triangle's plane away from the triangle may report a phantom hit that the proof no longer sees (no byte
    /// moved on the baseline and benchmark maps). False when no segment would be traced.
    [[nodiscard]] bool segments_clear(std::size_t c, std::span<const std::uint32_t> candidates) const;

    /// Whether cell `to` is reached from cell `from`: clear segments, 1 unit off their planes, between their
    /// lattice points (milestone 17) AND, where either cell's lattice point is not visible, between their
    /// trace points (milestone 21 phase 1). Both: the lattice segment alone passes under an occluder, the
    /// trace segment alone runs between visible points that a wall separates where the lattice points sit
    /// in it (kz_dirtblock2's brick walls: R 0.49 -> 1.38 with the trace segment alone). No segment test
    /// within one face (B, milestone 17 step 4.2d: a segment 1 unit above a flat face is blocked only by
    /// an occluder standing on it, where the compiler splits world faces) nor between faces joined by a
    /// fold (it would cut the fold).
    [[nodiscard]] bool reaches(std::uint32_t from, std::uint32_t to) const;

    /// The points each cell's points sum directly (on the grid: those of other faces or off it; off the grid: all),
    /// from its reachable cells. A point sums q only where the tent of radius r (in its face's lattice) reaches it; q
    /// outside the box of a cell's points (of one kind: on the grid, off it) widened by r + kMargin luxels weighs 0
    /// for each of them. The margin covers the rounding of the differences the tent uses.
    void build_point_lists();

    /// Per group: its points and its pieces.
    void assign_groups();

    /// Per face, per luxel: the group's points under the luxel's support (the bounds), in parallel (face_supports).
    void prepare_supports();

    /// Face f's supports: per luxel, its offsets into face_support[f].
    void face_supports(std::size_t f);

    /// Group g's geometry (samples, ties), its prepared system and its luxels' supports.
    void build_group(std::size_t g);
};

void FitPreparation::lay_out(std::span<const FitPoint> points_in) {
    for (std::uint32_t k = 0; k < points_in.size(); ++k) {
        const FitPoint& p = points_in[k];
        if (p.face < topo.group_of_face.size() && topo.group_of_face[p.face] != kNoFitGroup) P.order.push_back(k);
    }
    std::stable_sort(P.order.begin(), P.order.end(), [&](std::uint32_t a, std::uint32_t b) { return points_in[a].luxel < points_in[b].luxel; });
    n = P.order.size();
    P.layout.resize(n);
    for (std::size_t k = 0; k < n; ++k) P.layout[k] = points_in[P.order[k]];
    P.cell_of_point.resize(n);
    for (std::uint32_t k = 0; k < n; ++k) {
        if (k == 0 || points[k].luxel != points[k - 1].luxel) P.cell_first.push_back(k);
        P.cell_of_point[k] = static_cast<std::uint32_t>(P.cell_first.size() - 1);
    }
    cells = P.cell_first.size();
    P.cell_first.push_back(static_cast<std::uint32_t>(n));
}

void FitPreparation::find_representatives() {
    lattice_points.resize(cells);
    for (std::size_t c = 0; c < cells; ++c) {
        const LuxelSample& l = scene.luxels[points[P.cell_first[c]].luxel];
        lattice_points[c] = l.chart < scene.charts.size()
                                 ? scene.charts[l.chart].to_world(static_cast<float>(l.lattice_u), static_cast<float>(l.lattice_v))
                                 : points[P.cell_first[c]].position;
    }
}

void FitPreparation::place_on_grids() {
    P.grid_x.assign(n, -1);
    P.grid_y.assign(n, -1);
    for (std::uint32_t k = 0; k < n; ++k) {
        const std::uint32_t f = points[k].face;
        const bool fine = f < topo.fine_face.size() && topo.fine_face[f] != 0;
        if (P.face_ranges.empty() || P.face_ranges.back().face != f) {
            P.face_ranges.push_back({f, k, k, fine ? kFitFineGrid : kFitGrid, options.tent_radius, options.tent_radius});
        }
        P.face_ranges.back().end = k + 1;
        // Sub-points (weight 1) of a face and the fine points of a fine face lie on its grid; centres
        // (weight 16) do not and are summed directly.
        const float grid_weight = fine ? 16.0f / static_cast<float>(kFitFineGrid * kFitFineGrid) : 1.0f;
        if (points[k].weight != grid_weight) continue;
        const SceneFace& sf = scene.faces[f];
        const double nodes_per_luxel = fine ? kFitFineGrid : kFitGrid;
        const double offset = (nodes_per_luxel - 1.0) / 2.0;  // node = nodes_per_luxel * x + (nodes_per_luxel - 1) / 2
        const double gx = nodes_per_luxel * (math::dot(points[k].position, sf.lightmap_s) + sf.lightmap_offset_u) + offset;
        const double gy = nodes_per_luxel * (math::dot(points[k].position, sf.lightmap_t) + sf.lightmap_offset_v) + offset;
        const double rx = std::round(gx), ry = std::round(gy);
        if (std::abs(gx - rx) > 1e-2 || std::abs(gy - ry) > 1e-2 || rx < 0 || ry < 0 || rx >= nodes_per_luxel * sf.width || ry >= nodes_per_luxel * sf.height) continue;
        P.grid_x[k] = static_cast<std::int32_t>(rx);
        P.grid_y[k] = static_cast<std::int32_t>(ry);
    }
}

void FitPreparation::group_cells() {
    cell_groups.resize(cells);
    std::vector<double> group_cube(topo.groups(), 1.0);
    for (std::size_t c = 0; c < cells; ++c) {
        cell_groups[c] = group_of(points[P.cell_first[c]].face);
        group_cube[cell_groups[c]] = std::max(group_cube[cell_groups[c]], static_cast<double>(query_radius(c)) * 1.01);
    }
    cell_grid.emplace(lattice_points, cell_groups, group_cube);
}

void FitPreparation::couple_faces() {
    face_coupling.assign(scene.faces.size(), 1.0);
    if (options.coupling_area > 0.0) {
        std::vector<double> data(scene.faces.size(), 0.0);
        for (std::size_t k = 0; k < n; ++k) data[points[k].face] += static_cast<double>(points[k].weight);
        for (std::size_t f = 0; f < data.size(); ++f) {
            face_coupling[f] = std::pow(std::min(1.0, data[f] / (16.0 * options.coupling_area)), options.coupling_power);
        }
        for (FitPlan::FaceRange& fr : P.face_ranges) fr.coupling = face_coupling[fr.face];
    }
}

void FitPreparation::limit_radii() {
    if (!options.clamp_tent_to_face) return;
    for (FitPlan::FaceRange& fr : P.face_ranges) {
        const SceneFace& sf = scene.faces[fr.face];
        double u0 = 1e300, u1 = -1e300, v0 = 1e300, v1 = -1e300;
        for (std::uint32_t k = fr.begin; k < fr.end; ++k) {
            const double u = static_cast<double>(math::dot(points[k].position, sf.lightmap_s));
            const double v = static_cast<double>(math::dot(points[k].position, sf.lightmap_t));
            u0 = std::min(u0, u), u1 = std::max(u1, u), v0 = std::min(v0, v), v1 = std::max(v1, v);
        }
        const double spacing = 1.0 / fr.nodes_per_luxel;
        fr.radius_u = std::clamp(u1 - u0 + spacing, std::min(0.25, options.tent_radius), options.tent_radius);
        fr.radius_v = std::clamp(v1 - v0 + spacing, std::min(0.25, options.tent_radius), options.tent_radius);
    }
}

void FitPreparation::collect_folds() {
    for (const FitPiece& p : topo.pieces) {
        if (p.fold) folds.emplace_back(std::min(p.face_a, p.face_b), std::max(p.face_a, p.face_b));
    }
    std::sort(folds.begin(), folds.end());
}

void FitPreparation::find_trace_points() {
    nearest_visible_points.resize(cells);
    parallel::parallel_for(cells, options.threads, [&](std::size_t c) {
        double nearest = std::numeric_limits<double>::infinity();
        for (std::uint32_t k = P.cell_first[c]; k < P.cell_first[c + 1]; ++k) {
            const Vec3 e = points[k].position - lattice_points[c];
            const double d2 = static_cast<double>(e.x) * e.x + static_cast<double>(e.y) * e.y + static_cast<double>(e.z) * e.z;
            if (d2 < nearest) nearest = d2, nearest_visible_points[c] = points[k].position;
        }
        if (nearest == 0.0) nearest_visible_points[c] = lattice_points[c];
    }, 1024);
}

bool FitPreparation::segments_clear(std::size_t c, std::span<const std::uint32_t> candidates) const {
    if (occluders == nullptr || occluders->nodes.empty()) return false;
    const std::uint32_t from_face = points[P.cell_first[c]].face;
    const Vec3 normal = scene.faces[from_face].normal;
    const Vec3 t = math::normalize(math::cross(normal, std::abs(normal.x) < 0.6f ? Vec3{1, 0, 0} : Vec3{0, 1, 0}));
    bvh::SkewBox box;
    box.axes = {t, math::cross(normal, t), normal};
    box.lo = {INFINITY, INFINITY, INFINITY};
    box.hi = {-INFINITY, -INFINITY, -INFINITY};
    const auto enclose = [&](const Vec3& q) {
        for (std::size_t k = 0; k < 3; ++k) {
            const double y = math::dot(math::to_dvec3(box.axes[k]), math::to_dvec3(q));
            box.lo[k] = std::min(box.lo[k], y);
            box.hi[k] = std::max(box.hi[k], y);
        }
    };
    bool traced = false;
    const Vec3 from_offset = normal * kNormalOffsetEpsilon;
    for (const std::uint32_t o : candidates) {
        const std::uint32_t to_face = points[P.cell_first[o]].face;
        if (to_face == from_face || fold_pair(to_face, from_face)) continue;  // reached without a segment
        traced = true;
        const Vec3 to_offset = scene.faces[to_face].normal * kNormalOffsetEpsilon;
        enclose(lattice_points[c] + from_offset);
        enclose(lattice_points[o] + to_offset);
        enclose(nearest_visible_points[c] + from_offset);
        enclose(nearest_visible_points[o] + to_offset);
    }
    if (!traced) return false;
    for (std::size_t k = 0; k < 3; ++k) box.lo[k] -= kClearReachMargin, box.hi[k] += kClearReachMargin;
    return !bvh::any_triangle_in_box(*occluders, box);
}

bool FitPreparation::reaches(std::uint32_t from, std::uint32_t to) const {
    const std::uint32_t from_face = points[P.cell_first[from]].face, to_face = points[P.cell_first[to]].face;
    if (to_face == from_face || fold_pair(to_face, from_face) || occluders == nullptr || occluders->nodes.empty()) return true;
    const auto clear = [&](const Vec3& a, const Vec3& b) {
        const Vec3 origin = a + scene.faces[from_face].normal * kNormalOffsetEpsilon;
        const Vec3 target = b + scene.faces[to_face].normal * kNormalOffsetEpsilon;
        const Vec3 d = target - origin;
        const float len = math::length(d);
        return !(len > 0.0f) || !bvh::occluded(*occluders, math::Ray{origin, d / len}, 0.0f, len, nullptr, bvh::kFrontOnlyZone);
    };
    if (!clear(lattice_points[from], lattice_points[to])) return false;
    return nearest_visible_points[from] == lattice_points[from] && nearest_visible_points[to] == lattice_points[to] ? true
                                                                                                     : clear(nearest_visible_points[from], nearest_visible_points[to]);
}

CellLists FitPreparation::reach_lists() const {
    constexpr std::size_t kLuxelsPerRange = 64;
    CellLists lists(cells, kLuxelsPerRange);
    parallel::parallel_ranges(cells, options.threads, [&](std::size_t first, std::size_t last) {
        std::vector<std::uint32_t>& block = lists.block(first);
        for (std::size_t c = first; c < last; ++c) {
            const std::size_t begin = block.size();
            const FitPoint& rep = points[P.cell_first[c]];
            const float reach = query_radius(c);
            thread_local std::vector<std::uint32_t> candidates;
            candidates.clear();
            cell_grid->near(cell_groups[c], lattice_points[c], [&](std::uint32_t o) {
                const FitPoint& other = points[P.cell_first[o]];
                if (!same_surface(other.face, rep.face)) return;
                if (math::length(lattice_points[o] - lattice_points[c]) > reach) return;
                candidates.push_back(o);
            });
            const bool clear = segments_clear(c, candidates);
            for (const std::uint32_t o : candidates) {
                if (clear || reaches(static_cast<std::uint32_t>(c), o)) block.push_back(o);
            }
            std::sort(block.begin() + static_cast<std::ptrdiff_t>(begin), block.end());
            lists.count[c] = static_cast<std::uint32_t>(block.size() - begin);
        }
    }, kLuxelsPerRange);
    return lists;
}

void FitPreparation::build_point_lists() {
    P.separable = options.separable_band_limit;
    constexpr double kMargin = 1e-2;
    const double reach = options.tent_radius + kMargin;
    struct Box {
        double s0{1e300}, s1{-1e300}, t0{1e300}, t1{-1e300};
        bool any{false};
    };
    constexpr std::size_t kListRange = 256;
    CellLists direct(P.separable ? cells : 0, kListRange), offgrid(cells, kListRange);
    parallel::parallel_ranges(cells, options.threads, [&](std::size_t first, std::size_t last) {
        for (std::size_t c = first; c < last; ++c) {
            const std::uint32_t face = points[P.cell_first[c]].face;
            const SceneFace& sf = scene.faces[face];
            Box on, off;
            bool one_face = true;
            for (std::uint32_t k = P.cell_first[c]; k < P.cell_first[c + 1]; ++k) {
                one_face = one_face && points[k].face == face;
                Box& b = P.separable && P.grid_x[k] >= 0 ? on : off;
                const double ps = math::dot(points[k].position, sf.lightmap_s), pt = math::dot(points[k].position, sf.lightmap_t);
                b.s0 = std::min(b.s0, ps), b.s1 = std::max(b.s1, ps), b.t0 = std::min(b.t0, pt), b.t1 = std::max(b.t1, pt);
                b.any = true;
            }
            const auto inside = [&](const Box& b, std::uint32_t q) {
                if (!one_face) return true;
                const double qs = math::dot(points[q].position, sf.lightmap_s), qt = math::dot(points[q].position, sf.lightmap_t);
                return qs >= b.s0 - reach && qs <= b.s1 + reach && qt >= b.t0 - reach && qt <= b.t1 + reach;
            };
            std::vector<std::uint32_t>* const direct_block = P.separable ? &direct.block(first) : nullptr;
            std::vector<std::uint32_t>& offgrid_block = offgrid.block(first);
            const std::size_t direct_begin = direct_block != nullptr ? direct_block->size() : 0, offgrid_begin = offgrid_block.size();
            for (std::uint32_t r = P.reach_offsets[c]; r < P.reach_offsets[c + 1]; ++r) {
                const std::uint32_t oc = P.reach_cells[r];
                for (std::uint32_t q = P.cell_first[oc]; q < P.cell_first[oc + 1]; ++q) {
                    if (on.any && (points[q].face != face || P.grid_x[q] < 0) && inside(on, q)) direct_block->push_back(q);
                    if (off.any && inside(off, q)) offgrid_block.push_back(q);
                }
            }
            if (direct_block != nullptr) direct.count[c] = static_cast<std::uint32_t>(direct_block->size() - direct_begin);
            offgrid.count[c] = static_cast<std::uint32_t>(offgrid_block.size() - offgrid_begin);
        }
    }, kListRange);
    if (P.separable) direct.flatten(P.pairwise_offsets, P.pairwise_points);
    offgrid.flatten(P.offgrid_offsets, P.offgrid_points);
}

void FitPreparation::assign_groups() {
    const std::size_t groups = topo.groups();
    P.groups.resize(groups);
    for (std::uint32_t k = 0; k < n; ++k) P.groups[group_of(points[k].face)].points.push_back(k);
    group_pieces.resize(groups);
    for (std::uint32_t i = 0; i < topo.pieces.size(); ++i) group_pieces[group_of(topo.pieces[i].face_a)].push_back(i);
}

void FitPreparation::face_supports(std::size_t f) {
    if (f >= topo.group_of_face.size() || topo.group_of_face[f] == kNoFitGroup || P.groups[topo.group_of_face[f]].points.empty()) return;
    const std::uint32_t g = topo.group_of_face[f];
    const SceneFace& sf = scene.faces[f];
    const float reach = 1.5f / std::max(1e-6f, math::length(sf.lightmap_s));
    const double s_len = static_cast<double>(math::length(sf.lightmap_s)), t_len = static_cast<double>(math::length(sf.lightmap_t));
    const double n_len = static_cast<double>(math::length(sf.normal));
    constexpr double kLatticeMargin = 1e-3;  // luxels: far above the float rounding of `consider`'s products
    std::vector<std::uint32_t> candidate_cells;
    thread_local SupportKeys::AxisKeys visited;
    std::vector<std::uint32_t>& offsets = face_support_offsets[f];
    std::vector<std::uint32_t>& list = face_support[f];
    offsets.assign(static_cast<std::size_t>(sf.width * sf.height) + 1, 0);
    for (std::int32_t k = 0; k < sf.width * sf.height; ++k) {
        const LuxelSample& l = scene.luxels[sf.first_luxel + static_cast<std::uint32_t>(k)];
        if (l.chart < scene.charts.size()) {
            const Vec3 centre = scene.charts[l.chart].to_world(static_cast<float>(l.lattice_u), static_cast<float>(l.lattice_v));
            const auto consider = [&](std::uint32_t q) {
                if (group_of(points[q].face) != g || !same_surface(points[q].face, static_cast<std::uint32_t>(f))) return;
                const Vec3 d = points[q].position - centre;
                if (std::abs(math::dot(d, sf.lightmap_s)) >= 1.0f || std::abs(math::dot(d, sf.lightmap_t)) >= 1.0f ||
                    std::abs(math::dot(d, sf.normal)) > reach) {
                    return;
                }
                list.push_back(q);
            };
            // Whether cell oc may hold a point of this luxel's support (a necessary condition).
            const auto may_hold = [&](std::uint32_t oc) {
                const Vec3 e = lattice_points[oc] - centre;
                const double es = std::abs(static_cast<double>(e.x) * sf.lightmap_s.x + static_cast<double>(e.y) * sf.lightmap_s.y +
                                           static_cast<double>(e.z) * sf.lightmap_s.z);
                const double et = std::abs(static_cast<double>(e.x) * sf.lightmap_t.x + static_cast<double>(e.y) * sf.lightmap_t.y +
                                           static_cast<double>(e.z) * sf.lightmap_t.z);
                const double en = std::abs(static_cast<double>(e.x) * sf.normal.x + static_cast<double>(e.y) * sf.normal.y +
                                           static_cast<double>(e.z) * sf.normal.z);
                const double r = cell_radius[oc];
                return es < 1.0 + r * s_len + kLatticeMargin && et < 1.0 + r * t_len + kLatticeMargin &&
                       en <= static_cast<double>(reach) * (1.0 + 1e-5) + r * n_len + kLatticeMargin;
            };
            // A luxel holding samples: its reachable cells (within 2.5 luxels, behind no wall) hold
            // every candidate; one without samples (an exterior luxel): a grid query.
            const auto from_cell = [&](std::uint32_t cell) {
                for (std::uint32_t r = P.reach_offsets[cell]; r < P.reach_offsets[cell + 1]; ++r) {
                    const std::uint32_t oc = P.reach_cells[r];
                    if (!may_hold(oc)) continue;
                    for (std::uint32_t q = P.cell_first[oc]; q < P.cell_first[oc + 1]; ++q) consider(q);
                }
            };
            const std::uint32_t own = dense_of_luxel[sf.first_luxel + static_cast<std::uint32_t>(k)];
            if (own != kNoCell) {
                from_cell(own);
            } else {
                // An exterior luxel: its neighbours' reach lists (2.5 luxels around them) cover its
                // support; a grid query only when no neighbour holds samples.
                // The union of the neighbours' reachable cells that may hold support points, each
                // once and in ascending order: their points come out sorted and unique.
                const std::int32_t x = k % sf.width, y = k / sf.width;
                bool any = false;
                candidate_cells.clear();
                for (std::int32_t dy = -1; dy <= 1; ++dy) {
                    for (std::int32_t dx = -1; dx <= 1; ++dx) {
                        const std::int32_t u = x + dx, v = y + dy;
                        if ((dx == 0 && dy == 0) || u < 0 || v < 0 || u >= sf.width || v >= sf.height) continue;
                        const std::uint32_t nc = dense_of_luxel[sf.first_luxel + static_cast<std::uint32_t>(v * sf.width + u)];
                        if (nc == kNoCell) continue;
                        for (std::uint32_t r = P.reach_offsets[nc]; r < P.reach_offsets[nc + 1]; ++r) {
                            if (may_hold(P.reach_cells[r])) candidate_cells.push_back(P.reach_cells[r]);
                        }
                        any = true;
                    }
                }
                if (any) {
                    std::sort(candidate_cells.begin(), candidate_cells.end());
                    candidate_cells.erase(std::unique(candidate_cells.begin(), candidate_cells.end()), candidate_cells.end());
                    for (const std::uint32_t oc : candidate_cells) {
                        for (std::uint32_t q = P.cell_first[oc]; q < P.cell_first[oc + 1]; ++q) consider(q);
                    }
                } else {
                    // Milestone 21 phase 1: only cells reached from the luxel's own face (from its
                    // sampled cell nearest to the luxel, by the reach lists' rule). A luxel past a
                    // thin occluder standing on a coplanar floor (dev.bsp's 45-degree slabs) took the
                    // far side's points here, was pinned at their light and pulled its visible
                    // neighbours' reconstruction up through the smoothness.
                    std::uint32_t from = kNoCell;
                    double nearest = std::numeric_limits<double>::infinity();
                    for (const std::uint32_t c : face_cells[f]) {
                        const Vec3 e = lattice_points[c] - centre;
                        const double d2 = static_cast<double>(e.x) * e.x + static_cast<double>(e.y) * e.y + static_cast<double>(e.z) * e.z;
                        if (d2 < nearest) nearest = d2, from = c;
                    }
                    support_keys.axis_keys(centre, reach, visited);
                    support_grid->near(g, centre, [&](std::uint32_t oc) {
                        if (may_hold(oc) && (from == kNoCell || reaches(from, oc))) candidate_cells.push_back(oc);
                    });
                    std::sort(candidate_cells.begin(), candidate_cells.end());
                    for (const std::uint32_t oc : candidate_cells) {
                        for (std::uint32_t q = P.cell_first[oc]; q < P.cell_first[oc + 1]; ++q) {
                            if (visited.contains(support_keys.point_keys(points[q].position))) consider(q);
                        }
                    }
                }
            }
        }
        offsets[static_cast<std::size_t>(k) + 1] = static_cast<std::uint32_t>(list.size());
    }
}

void FitPreparation::prepare_supports() {
    dense_of_luxel.assign(scene.luxels.size(), kNoCell);
    for (std::uint32_t c = 0; c < cells; ++c) dense_of_luxel[points[P.cell_first[c]].luxel] = c;
    face_cells.resize(scene.faces.size());
    for (std::uint32_t c = 0; c < cells; ++c) face_cells[points[P.cell_first[c]].face].push_back(c);
    face_support_offsets.resize(scene.faces.size());
    face_support.resize(scene.faces.size());
    // Each cell's points lie within `cell_radius` of its representative (milestone 19 step 2.A.2): a cell
    // whose representative is farther from a luxel's support box than that holds none of its support,
    // and is skipped whole. Double precision and a margin: the test only ever keeps too many cells.
    cell_radius.assign(cells, 0.0);
    parallel::parallel_for(cells, options.threads, [&](std::size_t c) {
        double r = 0.0;
        for (std::uint32_t k = P.cell_first[c]; k < P.cell_first[c + 1]; ++k) {
            const Vec3 d = points[k].position - lattice_points[c];
            r = std::max(r, std::sqrt(static_cast<double>(d.x) * d.x + static_cast<double>(d.y) * d.y + static_cast<double>(d.z) * d.z));
        }
        cell_radius[c] = r * (1.0 + 1e-6) + 1e-3;
    }, 1024);
    // Exterior luxels with no neighbour holding samples searched support_keys near their centre; the same
    // points come from a grid of the group's cells (cubes larger than that search plus a cell's
    // radius), filtered by the axis keys the old search visited: the same points, bit for bit.
    std::vector<double> support_cube(topo.groups(), 1.0), group_radius(topo.groups(), 0.0);
    for (std::size_t c = 0; c < cells; ++c) group_radius[cell_groups[c]] = std::max(group_radius[cell_groups[c]], cell_radius[c]);
    for (std::size_t f = 0; f < scene.faces.size() && f < topo.group_of_face.size(); ++f) {
        const std::uint32_t g = topo.group_of_face[f];
        if (g == kNoFitGroup) continue;
        const float reach = 1.5f / std::max(1e-6f, math::length(scene.faces[f].lightmap_s));
        const double span = std::ceil(static_cast<double>(reach / support_keys.cell()));
        support_cube[g] = std::max(support_cube[g], ((span + 1.0) * support_keys.cell() + group_radius[g]) * 1.01 + 1.0);
    }
    support_grid.emplace(lattice_points, cell_groups, support_cube);
    parallel::parallel_for(scene.faces.size(), options.threads, [&](std::size_t f) { face_supports(f); }, 16);
}

void FitPreparation::build_group(std::size_t g) {
    FitPlan::Group& G = P.groups[g];
    if (G.points.empty()) return;
    G.faces.assign(topo.group_faces.begin() + topo.group_offsets[g], topo.group_faces.begin() + topo.group_offsets[g + 1]);
    G.has_points.assign(G.faces.size(), 0);
    const auto local_of = [&](std::uint32_t face) {
        return static_cast<std::uint32_t>(std::lower_bound(G.faces.begin(), G.faces.end(), face) - G.faces.begin());
    };
    for (const std::uint32_t k : G.points) G.has_points[local_of(points[k].face)] = 1;
    FitProblem& p = G.geometry;
    p.smoothness = options.smoothness;
    std::uint32_t next = 0;
    for (const std::uint32_t f : G.faces) {
        const SceneFace& sf = scene.faces[f];
        G.first.push_back(next);
        p.faces.push_back({next, sf.width, sf.height});
        next += static_cast<std::uint32_t>(sf.width * sf.height);
    }
    const auto lattice = [&](std::uint32_t face, const Vec3& q) {
        const SceneFace& sf = scene.faces[face];
        return std::pair<double, double>{math::dot(q, sf.lightmap_s) + sf.lightmap_offset_u, math::dot(q, sf.lightmap_t) + sf.lightmap_offset_v};
    };
    for (const std::uint32_t k : G.points) {
        const auto [x, y] = lattice(points[k].face, points[k].position);
        p.samples.push_back({local_of(points[k].face), x, y, 0.0, static_cast<double>(points[k].weight)});
    }
    const auto tie_count = [&](const FitPiece& piece) {
        return std::max(1, static_cast<int>(math::length(piece.p1 - piece.p0) / 2.0f));
    };
    // S2 (LightmapFitOptions::tie_cap): per face of the group, the factor that keeps its ties' total
    // weight within tie_cap x its samples' weight.
    std::vector<double> tie_scale(G.faces.size(), 1.0);
    if (options.tie_cap > 0.0) {
        std::vector<double> data(G.faces.size(), 0.0), tied(G.faces.size(), 0.0);
        for (const std::uint32_t k : G.points) data[local_of(points[k].face)] += static_cast<double>(points[k].weight);
        for (const std::uint32_t pi : group_pieces[g]) {
            const FitPiece& piece = topo.pieces[pi];
            const double w = tie_count(piece) * options.tie_weight;
            tied[local_of(piece.face_a)] += w;
            tied[local_of(piece.face_b)] += w;
        }
        for (std::size_t i = 0; i < G.faces.size(); ++i) {
            if (tied[i] > options.tie_cap * data[i]) tie_scale[i] = options.tie_cap * data[i] / tied[i];
        }
    }
    for (const std::uint32_t pi : group_pieces[g]) {
        const FitPiece& piece = topo.pieces[pi];
        const int m = tie_count(piece);
        const double weight = options.tie_weight * std::min(tie_scale[local_of(piece.face_a)], tie_scale[local_of(piece.face_b)]) *
                              (options.coupling_ties ? std::min(face_coupling[piece.face_a], face_coupling[piece.face_b]) : 1.0);
        for (int k = 0; k < m; ++k) {
            const Vec3 q = piece.p0 + (piece.p1 - piece.p0) * ((static_cast<float>(k) + 0.5f) / static_cast<float>(m));
            const auto [xa, ya] = lattice(piece.face_a, q);
            const auto [xb, yb] = lattice(piece.face_b, q);
            p.ties.push_back({local_of(piece.face_a), xa, ya, local_of(piece.face_b), xb, yb, weight});
        }
    }
    p.lower.assign(next, 0.0);
    p.upper.assign(next, 255.0);
    G.system = build_fit_system(p);
    if (options.preconditioner == FitPreconditioner::IncompleteCholesky) factorize_fit_system(G.system);
    G.support_offsets.assign(next + 1, 0);
    G.exterior.assign(next, 0);
    for (std::size_t i = 0; i < G.faces.size(); ++i) {
        const SceneFace& sf = scene.faces[G.faces[i]];
        const std::vector<std::uint32_t>& offsets = face_support_offsets[G.faces[i]];
        const std::vector<std::uint32_t>& list = face_support[G.faces[i]];
        const std::uint32_t base = static_cast<std::uint32_t>(G.support.size());
        G.support.insert(G.support.end(), list.begin(), list.end());
        for (std::size_t k = 1; k < offsets.size(); ++k) G.support_offsets[G.first[i] + k] = base + offsets[k];
        for (std::int32_t k = 0; k < sf.width * sf.height; ++k) {
            const std::uint32_t luxel = sf.first_luxel + static_cast<std::uint32_t>(k);
            const bool centre_visible = luxel < topo.cell_visible.size() && (topo.cell_visible[luxel] & kFitCentreVisible) != 0u;
            G.exterior[G.first[i] + static_cast<std::uint32_t>(k)] = centre_visible ? 0u : 1u;
        }
    }
}

}  // namespace

FitPlanPtr prepare_fit(const BakeScene& scene, std::span<const FitPoint> points_in, const bvh::Bvh* occluders,
                       const LightmapFitOptions& options, LightmapFitStats* stats) {
    FitPlanPtr plan(new FitPlan);
    FitPlan& P = *plan;
    P.input_count = points_in.size();
    if (scene.fit_topology.empty()) return plan;
    const auto t0 = std::chrono::steady_clock::now();

    FitPreparation s(scene, occluders, options, P);
    s.lay_out(points_in);
    s.find_representatives();
    s.place_on_grids();
    s.group_cells();
    s.couple_faces();
    s.limit_radii();
    s.collect_folds();
    s.find_trace_points();
    CellLists reach_lists = s.reach_lists();
    const auto t_reach = std::chrono::steady_clock::now();
    reach_lists.flatten(P.reach_offsets, P.reach_cells);
    const auto t_direct_lists = std::chrono::steady_clock::now();
    s.build_point_lists();
    s.assign_groups();
    const auto t_supports = std::chrono::steady_clock::now();
    s.prepare_supports();
    const auto t_groups = std::chrono::steady_clock::now();
    const std::size_t groups = P.groups.size();
    parallel::parallel_for(groups, options.threads, [&](std::size_t g) { s.build_group(g); }, 1);
    if (stats != nullptr) {
        stats->groups = groups;
        stats->points = s.n;
        stats->prepare_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats->prepare_reach_ms = std::chrono::duration<double, std::milli>(t_reach - t0).count();
        stats->prepare_lists_ms = std::chrono::duration<double, std::milli>(t_supports - t_direct_lists).count();
        stats->prepare_supports_ms = std::chrono::duration<double, std::milli>(t_groups - t_supports).count();
        stats->prepare_groups_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_groups).count();
        for (const FitPlan::Group& G : P.groups) {
            stats->factor_fallback_pivots += G.system.ic0_factor.fallback_pivots;
            stats->largest_group = std::max(stats->largest_group, G.geometry.unknowns());
        }
    }
    return plan;
}

}  // namespace hlradc::scene
