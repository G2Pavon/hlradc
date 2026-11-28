#include <cascade/CascadeLayout.h>

#include <bvh/BvhBuilder.h>
#include <bvh/BvhConstants.h>
#include <bvh/BvhTraversal.h>
#include <scene/LuxelSample.h>
#include <parallel/ParallelFor.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <tuple>

namespace hlradc::cascade {
namespace {

using math::Vec3;

/// A level-0 cell or level-n block member, sortable by (chart, v, u, then the source index).
struct Member {
    std::uint32_t chart;
    std::int32_t u;
    std::int32_t v;
    std::uint32_t source;  // luxel (level 0) or cell (level n)

    [[nodiscard]] bool same_key(const Member& o) const noexcept { return chart == o.chart && u == o.u && v == o.v; }
};

bool member_less(const Member& a, const Member& b) noexcept {
    return std::tie(a.chart, a.v, a.u, a.source) < std::tie(b.chart, b.v, b.u, b.source);
}

/// std::sort(members, member_less) on the pool (milestone 32 step 4.3): chunks sorted in parallel, then merged in
/// pairs, each merge round in parallel. member_less is a total order (no two members share a source), so the sorted
/// sequence is unique: the result is std::sort's for every thread count.
void sort_members(std::vector<Member>& members, unsigned threads) {
    constexpr std::size_t kChunk = 1u << 16;
    const std::size_t chunks = (members.size() + kChunk - 1) / kChunk;
    if (chunks <= 1) {
        std::sort(members.begin(), members.end(), member_less);
        return;
    }
    const auto at = [&](std::size_t chunk) { return std::min(members.size(), chunk * kChunk); };
    parallel::parallel_for(chunks, threads, [&](std::size_t c) {
        std::sort(members.begin() + static_cast<std::ptrdiff_t>(at(c)), members.begin() + static_cast<std::ptrdiff_t>(at(c + 1)), member_less);
    });
    std::vector<Member> merged(members.size());
    for (std::size_t width = 1; width < chunks; width *= 2) {  // runs of `width` chunks, merged in pairs
        const std::size_t pairs = (chunks + 2 * width - 1) / (2 * width);
        parallel::parallel_for(pairs, threads, [&](std::size_t p) {
            const auto first = static_cast<std::ptrdiff_t>(at(2 * p * width));
            const auto middle = static_cast<std::ptrdiff_t>(at(2 * p * width + width));
            const auto last = static_cast<std::ptrdiff_t>(at(2 * p * width + 2 * width));
            std::merge(members.begin() + first, members.begin() + middle, members.begin() + middle, members.begin() + last,
                       merged.begin() + first, member_less);
        });
        members.swap(merged);
    }
}

double scene_diagonal(const scene::BakeScene& scene) {
    double lo[3] = {INFINITY, INFINITY, INFINITY};
    double hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    const auto grow = [&](const Vec3& p) {
        for (std::size_t k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], static_cast<double>(p[k]));
            hi[k] = std::max(hi[k], static_cast<double>(p[k]));
        }
    };
    for (const scene::OccluderTriangle& t : scene.occluders) {
        grow(t.v0);
        grow(t.v1);
        grow(t.v2);
    }
    for (const scene::LuxelSample& l : scene.luxels) grow(l.position);
    if (!(lo[0] <= hi[0])) return 0.0;
    const double dx = hi[0] - lo[0], dy = hi[1] - lo[1], dz = hi[2] - lo[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

/// Index of the probe of `level` with this (chart, u, v), or kNoProbe. Levels are sorted by
/// (chart, v, u).
std::uint32_t find_probe(const ProbeLevel& level, std::uint32_t chart, std::int32_t u, std::int32_t v) {
    std::vector<std::uint32_t>::size_type lo = 0, hi = level.size();
    while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        if (std::tie(level.chart[mid], level.block_v[mid], level.block_u[mid]) < std::tie(chart, v, u)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < level.size() && level.chart[lo] == chart && level.block_v[lo] == v && level.block_u[lo] == u) {
        return static_cast<std::uint32_t>(lo);
    }
    return kNoProbe;
}

/// Schedules: t_n = kappa * spacing * l^n; the fewest levels whose last end reaches the reach fraction of the scene
/// (CascadeParams::narrow_chart_cap: no more than a chart's shorter side, in valid lattice cells, allows). Returns the
/// top level of the scene.
std::expected<std::uint32_t, std::string> chart_schedules(const scene::BakeScene& scene, const CascadeParams& params, double diagonal,
                                                          CascadeLayout& layout) {
    std::vector<std::int32_t> shorter_side;
    if (params.narrow_chart_cap) {
        constexpr std::int32_t kNone = std::numeric_limits<std::int32_t>::max();
        std::vector<std::array<std::int32_t, 4>> box(scene.charts.size(), {kNone, kNone, -kNone, -kNone});
        for (const scene::LuxelSample& l : scene.luxels) {
            if (l.chart >= scene.charts.size() || l.sub_sample != 0 || !l.valid) continue;
            std::array<std::int32_t, 4>& b = box[l.chart];
            b = {std::min(b[0], l.lattice_u), std::min(b[1], l.lattice_v), std::max(b[2], l.lattice_u), std::max(b[3], l.lattice_v)};
        }
        shorter_side.assign(scene.charts.size(), kNone);
        for (std::size_t c = 0; c < scene.charts.size(); ++c) {
            if (box[c][0] != kNone) shorter_side[c] = std::min(box[c][2] - box[c][0], box[c][3] - box[c][1]) + 1;
        }
    }
    std::uint32_t top = 0;
    for (std::size_t c = 0; c < scene.charts.size(); ++c) {
        const double spacing = scene.charts[c].luxel_spacing;
        if (!(std::isfinite(spacing) && spacing > 0.0)) {
            return std::unexpected("chart " + std::to_string(c) + " has no positive luxel spacing");
        }
        ChartIntervals s;
        s.luxel_spacing = static_cast<float>(spacing);
        const double t0 = static_cast<double>(params.interval_scale) * spacing;
        for (std::uint32_t n = 0; n < kMaxLevels; ++n) {
            s.boundary[n] = static_cast<float>(t0 * std::pow(static_cast<double>(params.length_scale), n));
        }
        const double reach = static_cast<double>(params.reach_fraction) * diagonal;
        std::uint32_t levels = 1;
        while (levels < params.max_levels &&
               t0 * std::pow(static_cast<double>(params.length_scale), levels - 1) < reach) {
            ++levels;
        }
        if (params.narrow_chart_cap) {
            while (levels > 2 && (std::int32_t{1} << (levels - 1)) > shorter_side[c]) --levels;
        }
        s.top_level = levels - 1;
        s.level0_front_only_zone = s.top_level == 0 ? bvh::kFrontOnlyZone
                                          : static_cast<float>(static_cast<double>(bvh::kFrontOnlyZone) / t0);
        top = std::max(top, s.top_level);
        layout.charts.push_back(s);
    }

    return top;
}

/// Every luxel's cell key, footprint sub-samples aside (they get cells of their own: add_footprint_cells).
std::expected<std::vector<Member>, std::string> level0_members(const scene::BakeScene& scene) {
    std::vector<Member> members;
    members.reserve(scene.luxels.size());
    for (std::uint32_t i = 0; i < scene.luxels.size(); ++i) {
        const scene::LuxelSample& l = scene.luxels[i];
        if (l.chart >= scene.charts.size()) {
            return std::unexpected("luxel " + std::to_string(i) + " refers to chart " + std::to_string(l.chart) +
                                   " of " + std::to_string(scene.charts.size()));
        }
        if (l.sub_sample != 0) continue;  // footprint sub-samples: own cells, appended below
        members.push_back({l.chart, l.lattice_u, l.lattice_v, i});
    }
    return members;
}

/// Groups sorted members into probes of `level`: each run of equal (chart, u, v) is one probe at the centroid of
/// `point(source)`.
template <typename Point>
void group_probes(ProbeLevel& level, const std::vector<Member>& sorted, const Point& point) {
    for (std::size_t first = 0; first < sorted.size();) {
        std::size_t last = first;
        double sum[3] = {0.0, 0.0, 0.0};
        while (last < sorted.size() && sorted[last].same_key(sorted[first])) {
            const Vec3 p = point(sorted[last].source);
            for (std::size_t k = 0; k < 3; ++k) sum[k] += static_cast<double>(p[k]);
            ++last;
        }
        const auto count = static_cast<double>(last - first);
        level.position.push_back(Vec3{static_cast<float>(sum[0] / count), static_cast<float>(sum[1] / count),
                                      static_cast<float>(sum[2] / count)});
        level.chart.push_back(sorted[first].chart);
        level.block_u.push_back(sorted[first].u);
        level.block_v.push_back(sorted[first].v);
        level.cell_count.push_back(static_cast<std::uint32_t>(last - first));
        first = last;
    }
}

/// Level 0: duplicate luxels of a cell are the same lattice point; take one luxel's position
/// (not an average) so the cell is exactly a luxel's surface point: the first VALID one when
/// there is one. Validity is per luxel (a lattice point can be behind a wall for one face and
/// on another face), and a cell is valid when any of its luxels is. Returns per cell the luxel it stands for.
std::vector<std::uint32_t> build_level0(const scene::BakeScene& scene, const std::vector<Member>& members, CascadeLayout& layout) {
    std::vector<std::uint32_t> cell_luxel;
    {
        std::vector<Member> firsts;
        for (std::size_t k = 0; k < members.size();) {
            std::size_t pick = k;
            std::size_t end = k;
            while (end < members.size() && members[end].same_key(members[k])) {
                if (!scene.luxels[members[pick].source].valid && scene.luxels[members[end].source].valid) pick = end;
                ++end;
            }
            firsts.push_back(members[pick]);
            k = end;
        }
        group_probes(layout.levels[0], firsts, [&](std::uint32_t luxel) { return scene.luxels[luxel].position; });
        for (const Member& m : firsts) cell_luxel.push_back(m.source);
        std::uint32_t cell = 0;
        layout.cell_valid.assign(layout.levels[0].size(), 0);
        for (std::size_t k = 0; k < members.size(); ++k) {
            if (k > 0 && !members[k].same_key(members[k - 1])) ++cell;
            layout.probe_of_sample[members[k].source] = cell;
            if (scene.luxels[members[k].source].valid) layout.cell_valid[cell] = 1;
        }
    }
    return cell_luxel;
}

/// A level-0 cell of its own for the sample `luxel`, with these block coordinates.
void add_cell(const scene::BakeScene& scene, std::uint32_t luxel, std::uint32_t chart, std::int32_t u, std::int32_t v, CascadeLayout& layout,
              std::vector<std::uint32_t>& cell_luxel) {
    ProbeLevel& cells = layout.levels[0];
    layout.probe_of_sample[luxel] = static_cast<std::uint32_t>(cells.size());
    cells.position.push_back(scene.luxels[luxel].position);
    cells.chart.push_back(chart);
    cells.block_u.push_back(u);
    cells.block_v.push_back(v);
    cells.cell_count.push_back(1);
    layout.cell_valid.push_back(scene.luxels[luxel].valid ? 1 : 0);
    cell_luxel.push_back(luxel);
}

/// Footprint sub-samples (scene/Footprint.h): each is its own sample point, so its own cell,
/// after the luxels' cells, with its luxel's block coordinates (it merges from the same upper
/// probes) but never a member of an upper block (the upper hierarchy is that of the luxels).
void add_footprint_cells(const scene::BakeScene& scene, const CascadeParams& params, CascadeLayout& layout, std::vector<std::uint32_t>& cell_luxel) {
    for (std::uint32_t i = 0; i < scene.luxels.size(); ++i) {
        const scene::LuxelSample& l = scene.luxels[i];
        if (l.sub_sample == 0) continue;
        add_cell(scene, i, l.chart, l.lattice_u, l.lattice_v, layout, cell_luxel);
        ++layout.sub_sample_probes;
        if (params.corner_probes) {  // C2: the corner traces to infinity on its own
            layout.corner_kind.resize(layout.levels[0].size(), 0);
            layout.corner_kind.back() = 1;
            layout.corner_key.resize(layout.levels[0].size(), 0);
            const Vec3& p = scene.luxels[i].position;
            const auto q = [](float v) { return static_cast<std::uint32_t>(static_cast<std::int32_t>(std::lround(static_cast<double>(v) * 64.0))); };
            layout.corner_key.back() =
                params.corner_hybrid ? hybrid_corner_key(p, l.chart)
                                     : jitter_hash(q(p.x) * 0x9E3779B1u ^ jitter_hash(q(p.y) * 0x85EBCA77u ^ jitter_hash(q(p.z) ^ l.chart * 0xC2B2AE35u)));
        }
    }

}

/// Levels 1..top: blocks of the first `luxel_probes` cells, for the charts that reach that level; a probe whose
/// centroid its nearest member cell cannot reach (through `occluders`) moves to that cell. `occluders` is null only when
/// top is 0 (no level to build; dereferenced inside the loop alone, milestone 33 step 5.0: UBSan).
void build_upper_levels(const scene::BakeScene& scene, std::uint32_t top, std::size_t luxel_probes, const bvh::Bvh* occluders,
                        unsigned threads, CascadeLayout& layout) {
    const ProbeLevel& cells = layout.levels[0];
    for (std::uint32_t n = 1; n <= top; ++n) {
        std::vector<Member> blocks;
        for (std::uint32_t c = 0; c < luxel_probes; ++c) {
            if (layout.charts[cells.chart[c]].top_level < n) continue;
            if (layout.cell_valid[c] == 0) continue;  // no valid luxel: no upper probe from it
            // Arithmetic shift: floor division by 2^n, also for negative lattice coordinates.
            blocks.push_back({cells.chart[c], cells.block_u[c] >> n, cells.block_v[c] >> n, c});
        }
        sort_members(blocks, threads);
        ProbeLevel& level = layout.levels[n];
        group_probes(level, blocks, [&](std::uint32_t cell) { return cells.position[cell]; });
        // Each probe's run of members, then the probes on every thread (milestone 20 step 1.4: a probe
        // reads its own members and writes its own position).
        std::vector<std::size_t> run_first;
        run_first.reserve(level.size() + 1);
        for (std::size_t first = 0; first < blocks.size();) {
            run_first.push_back(first);
            std::size_t last = first;
            while (last < blocks.size() && blocks[last].same_key(blocks[first])) ++last;
            first = last;
        }
        run_first.push_back(blocks.size());
        std::vector<std::uint8_t> relocated(run_first.size() - 1, 0);
        parallel::parallel_ranges(relocated.size(), threads, [&](std::size_t begin, std::size_t end) {
            for (std::size_t probe = begin; probe < end; ++probe) {
                std::uint32_t nearest = blocks[run_first[probe]].source;
                float nearest_d2 = std::numeric_limits<float>::infinity();
                for (std::size_t m = run_first[probe]; m < run_first[probe + 1]; ++m) {
                    const float d2 = math::length_squared(cells.position[blocks[m].source] - level.position[probe]);
                    if (d2 < nearest_d2) {
                        nearest_d2 = d2;
                        nearest = blocks[m].source;
                    }
                }
                const Vec3 normal = scene.charts[level.chart[probe]].normal;
                const Vec3 from = cells.position[nearest] + normal * scene::kNormalOffsetEpsilon;
                const Vec3 to = level.position[probe] + normal * scene::kNormalOffsetEpsilon;
                const float length = math::length(to - from);
                if (length > 0.0f && bvh::occluded(*occluders, math::Ray{from, (to - from) / length}, 0.0f, length, nullptr,
                                                  bvh::kFrontOnlyZone)) {
                    level.position[probe] = cells.position[nearest];
                    relocated[probe] = 1;
                }
            }
        }, 256);
        for (const std::uint8_t r : relocated) layout.relocated_probes += r;
    }

}

/// Continued luxels (milestone 16, scene/builder/LuxelContinuation.h) lie on their neighbour face.
/// They take part in their own chart's cells and blocks above (on a small faceted sphere every
/// luxel of a facet is continued, and its chart would otherwise have no upper probes), and get a
/// cell of their own that gathers in the NEIGHBOUR's chart (its frame, its upper probes, at the
/// lattice point of that chart nearest the luxel's point), as a sample of that surface, when that
/// chart traces from level 0 to infinity or has the parent probe of that point; else they keep
/// the cell of their own lattice point.
void add_continued_cells(const scene::BakeScene& scene, CascadeLayout& layout, std::vector<std::uint32_t>& cell_luxel) {
    for (std::uint32_t i = 0; i < scene.luxels.size(); ++i) {
        const scene::LuxelSample& l = scene.luxels[i];
        if (!l.continued() || l.continued_face >= scene.faces.size()) continue;
        const std::uint32_t chart = scene.faces[l.continued_face].chart;
        if (chart >= scene.charts.size()) continue;
        const scene::ChartFrame& c = scene.charts[chart];
        const auto u = static_cast<std::int32_t>(std::lround(math::dot(l.position, c.lattice_s) + c.lattice_s0));
        const auto v = static_cast<std::int32_t>(std::lround(math::dot(l.position, c.lattice_t) + c.lattice_t0));
        if (layout.charts[chart].top_level > 0 && find_probe(layout.levels[1], chart, u >> 1, v >> 1) == kNoProbe) continue;
        add_cell(scene, i, chart, u, v, layout, cell_luxel);
        ++layout.continued_probes;
    }

}

/// Merge links: level n reads the level-(n + 1) probes around its block centre, which sits at U/2 - 1/4
/// in level-(n + 1) block units: Bilinear, the 4 around it (the parent (U >> 1) with weight 3/4 per axis,
/// the neighbour on the child's side 1/4); Simplex (the default, milestone 25 C3), the triangle of the
/// parent and the two side neighbours it lies in, barycentric 1/2, 1/4, 1/4 (no diagonal link).
void link_upper_probes(const CascadeParams& params, std::uint32_t top, unsigned threads, CascadeLayout& layout) {
    constexpr std::array<float, 4> kBilinear{9.0f / 16.0f, 3.0f / 16.0f, 3.0f / 16.0f, 1.0f / 16.0f};
    constexpr std::array<float, 4> kSimplex{0.5f, 0.25f, 0.25f, 0.0f};
    const std::array<float, 4>& kWeights = params.merge_stencil == MergeStencil::Simplex ? kSimplex : kBilinear;
    for (std::uint32_t n = 0; n <= top; ++n) {
        ProbeLevel& level = layout.levels[n];
        level.upper.assign(level.size(), {kNoProbe, kNoProbe, kNoProbe, kNoProbe});
        level.upper_weight.assign(level.size(), {0.0f, 0.0f, 0.0f, 0.0f});
        if (n == top) continue;
        const ProbeLevel& next = layout.levels[n + 1];
        parallel::parallel_ranges(level.size(), threads, [&](std::size_t begin, std::size_t end) {
          for (std::size_t p = begin; p < end; ++p) {  // a probe's links are its own
            const std::uint32_t chart = level.chart[p];
            if (layout.charts[chart].top_level == n) continue;
            const std::int32_t u = level.block_u[p];
            const std::int32_t v = level.block_v[p];
            const std::int32_t pu = u >> 1, pv = v >> 1;
            const std::int32_t nu = (u & 1) != 0 ? pu + 1 : pu - 1;
            const std::int32_t nv = (v & 1) != 0 ? pv + 1 : pv - 1;
            const bool nearest = params.merge_stencil == MergeStencil::Nearest;
            const std::array<std::uint32_t, 4> links{
                find_probe(next, chart, pu, pv), nearest ? kNoProbe : find_probe(next, chart, nu, pv),
                nearest ? kNoProbe : find_probe(next, chart, pu, nv),
                nearest || params.merge_stencil == MergeStencil::Simplex ? kNoProbe : find_probe(next, chart, nu, nv)};
            float total = 0.0f;
            for (std::size_t k = 0; k < 4; ++k) {
                if (links[k] != kNoProbe) total += kWeights[k];
            }
            // The parent exists whenever the block has a valid cell (total >= 9/16). An invalid
            // cell whose surroundings are all invalid has no upper probe at all: no links, nothing
            // traced, its value comes from dilation.
            if (total == 0.0f) continue;
            for (std::size_t k = 0; k < 4; ++k) {
                level.upper[p][k] = links[k];
                level.upper_weight[p][k] = links[k] != kNoProbe ? kWeights[k] / total : 0.0f;
            }
          }
        }, 4096);
    }

}

/// The direction table, C2's copies per corner probe (a power of two, at most the jitter patterns; 1 without jitter),
/// and the hybrid corner probes without an upper link, which trace to infinity alone (milestone 23).
void set_directions_and_corners(const CascadeParams& params, std::uint32_t top, CascadeLayout& layout) {
    layout.directions = build_direction_table(top + 1, params.sub_rays, params.jitter_patterns);
    layout.corner_copies = 1;
    while (layout.corner_copies * 2 <= params.corner_ray_copies && layout.corner_copies * 2 <= params.jitter_patterns) layout.corner_copies *= 2;
    layout.corner_hybrid = params.corner_hybrid && !layout.corner_kind.empty();
    if (layout.corner_hybrid && params.linkless_corner_far_field) {
        const ProbeLevel& level0 = layout.levels[0];
        for (std::size_t c = 0; c < layout.corner_kind.size(); ++c) {
            if (layout.corner_kind[c] == 0 || layout.charts[level0.chart[c]].top_level == 0) continue;
            bool linked = false;
            for (const std::uint32_t q : level0.upper[c]) linked = linked || q != kNoProbe;
            if (!linked) layout.corner_kind[c] = kCornerOwnFarField;
        }
    }

}

/// Level-0 weights of the shaded cells: the bins' projected solid angles about their shading
/// normal. Slots in cell order (the prefix of shaded cells), then filled per cell in parallel
/// (each cell writes only its own 16 weights; shaded_level0_weights is bit-identical to
/// shaded_projected_solid_angle per bin).
void set_level0_weights(const scene::BakeScene& scene, std::span<const std::uint32_t> cell_luxel, unsigned threads, CascadeLayout& layout) {
    layout.level0_weight_first.assign(cell_luxel.size(), kFlatWeights);
    std::vector<std::uint32_t> shaded_cells;
    for (std::size_t cell = 0; cell < cell_luxel.size(); ++cell) {
        if (scene.luxels[cell_luxel[cell]].shading_normal == Vec3{}) continue;
        layout.level0_weight_first[cell] = static_cast<std::uint32_t>(shaded_cells.size() * kBaseBins);
        shaded_cells.push_back(static_cast<std::uint32_t>(cell));
    }
    layout.level0_weights.resize(shaded_cells.size() * kBaseBins);
    const ShadedWeightTable table = shaded_weight_table();
    parallel::parallel_for(shaded_cells.size(), threads, [&](std::size_t k) {
        const scene::LuxelSample& l = scene.luxels[cell_luxel[shaded_cells[k]]];
        const TangentFrame f = frame_of(scene.charts[layout.levels[0].chart[shaded_cells[k]]]);  // the cell's chart
        const Vec3 n{math::dot(l.shading_normal, f.tangent), math::dot(l.shading_normal, f.bitangent),
                     math::dot(l.shading_normal, f.normal)};
        const std::array<float, kBaseBins> w = shaded_level0_weights(table, n);
        std::copy(w.begin(), w.end(), layout.level0_weights.begin() + static_cast<std::ptrdiff_t>(k * kBaseBins));
    }, 256);
}

}  // namespace

bool is_corner_probe(const CascadeLayout& layout, std::uint32_t level, std::size_t probe) noexcept {
    return level == 0 && probe < layout.corner_kind.size() && layout.corner_kind[probe] != 0;
}

bool is_corner_hybrid(const CascadeLayout& layout, std::uint32_t level, std::size_t probe) noexcept {
    return layout.corner_hybrid && is_corner_probe(layout, level, probe) && layout.corner_kind[probe] != kCornerOwnFarField;
}

bool traces_to_infinity(const CascadeLayout& layout, std::uint32_t level, std::size_t probe) noexcept {
    return level == layout.charts[layout.levels[level].chart[probe]].top_level ||
           (is_corner_probe(layout, level, probe) && !is_corner_hybrid(layout, level, probe));
}

std::uint32_t traced_segments_per_bin(const CascadeLayout& layout, std::uint32_t level, std::size_t probe) noexcept {
    const ProbeLevel& l = layout.levels[level];
    const bool top_level = level == layout.charts[l.chart[probe]].top_level;
    if (is_corner_probe(layout, level, probe) && !(is_corner_hybrid(layout, level, probe) && !top_level)) {
        return layout.directions.sub_rays * layout.directions.sub_rays * layout.corner_copies;
    }
    if (top_level) return layout.directions.sub_rays * layout.directions.sub_rays;
    std::uint32_t links = 0;
    for (const std::uint32_t q : l.upper[probe]) links += q != kNoProbe ? 1u : 0u;
    // A hybrid corner probe (milestone 21): its near-field rays, then its links.
    if (is_corner_hybrid(layout, level, probe)) return layout.directions.sub_rays * layout.directions.sub_rays * layout.corner_copies + links;
    return links;
}

std::vector<std::uint64_t> traced_segments_per_level(const CascadeLayout& layout) {
    std::vector<std::uint64_t> per_level(layout.levels.size(), 0);
    for (std::uint32_t n = 0; n < layout.levels.size(); ++n) {
        for (std::size_t p = 0; p < layout.levels[n].size(); ++p) {
            per_level[n] += static_cast<std::uint64_t>(traced_segments_per_bin(layout, n, p)) * bins_at(n);
        }
    }
    return per_level;
}

std::uint64_t traced_segments_per_gather(const CascadeLayout& layout) {
    std::uint64_t total = 0;
    for (const std::uint64_t n : traced_segments_per_level(layout)) total += n;
    return total;
}

std::expected<CascadeLayout, std::string> build_cascade_layout(const scene::BakeScene& scene, const CascadeParams& params,
                                                               unsigned threads, const bvh::Bvh* occluders) {
    if (const std::string why = validate(params); !why.empty()) return std::unexpected("invalid parameters: " + why);

    CascadeLayout layout;
    layout.params = params;
    const double diagonal = scene_diagonal(scene);
    layout.scene_diagonal = static_cast<float>(diagonal);
    auto top = chart_schedules(scene, params, diagonal, layout);
    if (!top) return std::unexpected(top.error());

    // Level 0: distinct (chart, u, v) cells. A cell sits at its first luxel's surface point.
    auto members = level0_members(scene);
    if (!members) return std::unexpected(members.error());
    sort_members(*members, threads);
    layout.levels.resize(scene.luxels.empty() ? 0 : *top + 1);
    layout.probe_of_sample.assign(scene.luxels.size(), kNoProbe);
    if (scene.luxels.empty()) {
        layout.directions = build_direction_table(0, params.sub_rays);
        return layout;
    }
    std::vector<std::uint32_t> cell_luxel = build_level0(scene, *members, layout);  // per level-0 cell: the luxel it stands for
    const std::size_t luxel_probes = layout.levels[0].size();
    add_footprint_cells(scene, params, layout, cell_luxel);

    // Probes must stand where their cells can see them: a block that straddles a thin brush puts
    // the centroid of its cells inside it. Such a probe moves to its member cell nearest the
    // centroid (reachability through the occluders, from that cell's ray origin).
    std::optional<bvh::Bvh> own_tree;
    if (*top > 0 && occluders == nullptr) {
        auto tree = bvh::build_bvh(scene.occluders);
        if (!tree) return std::unexpected("occluder BVH: " + tree.error().message);
        own_tree = std::move(*tree);
        occluders = &*own_tree;
    }
    build_upper_levels(scene, *top, luxel_probes, occluders, threads, layout);
    add_continued_cells(scene, layout, cell_luxel);
    link_upper_probes(params, *top, threads, layout);
    set_directions_and_corners(params, *top, layout);
    set_level0_weights(scene, cell_luxel, threads, layout);
    return layout;
}

}  // namespace hlradc::cascade
