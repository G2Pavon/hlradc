#pragma once

#include <cascade/CascadeParams.h>
#include <cascade/Directions.h>

#include <scene/BakeScene.h>

#include <bvh/BvhTypes.h>

#include <math/vec.h>

#include <array>
#include <cstdint>
#include <expected>
#include <limits>
#include <string>
#include <vector>

namespace hlradc::cascade {

// The surface cascade hierarchy (plan section 4), built once on the CPU as flat arrays with
// 32-bit indices, so that it uploads 1:1 and every baker reads the same topology.
//
// Level 0 has one probe per CELL, a distinct (chart, u, v) lattice point of the luxels (coplanar
// faces repeat their boundary column; such duplicates share one cell), sorted by (chart, v, u),
// followed by one cell per footprint sub-sample and per continued luxel (CascadeLayout::sub_sample_probes,
// continued_probes; a continued luxel's cell is in its neighbour face's chart). Level n > 0 has one probe per
// 2^n x 2^n block (u >> n, v >> n) of a chart that contains at least one VALID cell, placed at the
// centroid of its valid cells' surface points (cells whose luxels are invalid samples, inside a
// wall, never place or move an upper probe); when that centroid cannot be reached from the member
// cell nearest it (the block straddles a thin brush), the probe sits at that cell instead. A probe reads its merge input from the 4 level-(n + 1)
// probes of the SAME chart around its block centre, with bilinear weights 9/16, 3/16, 3/16, 1/16
// (parent, u-neighbour, v-neighbour, diagonal), renormalised over those that exist.

/// Distance range [begin, end) traced by one level of one chart (end may be +infinity).
struct Interval {
    float begin{0.0f};
    float end{std::numeric_limits<float>::infinity()};
};

/// The interval schedule of one chart: t_n = base_interval * length_scale^n, its levels are
/// [0, top_level] and the top level traces to infinity.
struct ChartIntervals {
    std::uint32_t top_level{0};
    float luxel_spacing{0.0f};                   ///< Delta s0 (world units).
    std::array<float, kMaxLevels> boundary{};    ///< t_0 .. t_{kMaxLevels-1}, from double.
    /// `front_only_zone` of every level-0 ray (they leave the surface): bvh::kFrontOnlyZone
    /// in world units. Level-0 segments are traced unnormalised (t in [0, 1] over about t_0), so there it is
    /// kFrontOnlyZone / t_0, computed once in double on the CPU and uploaded (GpuChart), so
    /// CPU and GPU use the same float; on a chart whose top level is 0 (unit rays) it is the inset.
    float level0_front_only_zone{0.0f};

    [[nodiscard]] Interval interval(std::uint32_t level) const noexcept {
        Interval i;
        i.begin = level == 0 ? 0.0f : boundary[level - 1];
        i.end = level == top_level ? std::numeric_limits<float>::infinity() : boundary[level];
        return i;
    }
};

/// The probes of one level, as parallel arrays (index = probe).
/// CascadeLayout::corner_kind value of a corner probe that traces to infinity in a hybrid layout.
inline constexpr std::uint8_t kCornerOwnFarField = 2;

struct ProbeLevel {
    std::vector<math::Vec3> position;  ///< Surface point; the baker adds the normal offset.
    std::vector<std::uint32_t> chart;
    std::vector<std::int32_t> block_u;  ///< Block coordinates: lattice u >> level.
    std::vector<std::int32_t> block_v;
    std::vector<std::uint32_t> cell_count;  ///< Level-0 cells it covers.
    /// Level-(n + 1) probes to merge from, in the order parent, u-neighbour, v-neighbour, diagonal;
    /// kNoProbe where absent (and everywhere on the chart's top level).
    std::vector<std::array<std::uint32_t, 4>> upper;
    std::vector<std::array<float, 4>> upper_weight;  ///< Sum to 1 below the top level, else all 0.

    [[nodiscard]] std::size_t size() const noexcept { return position.size(); }
};

struct CascadeLayout {
    CascadeParams params;
    float scene_diagonal{0.0f};               ///< Of the occluders and luxels.
    std::vector<ChartIntervals> charts;        ///< Index-aligned with BakeScene::charts.
    std::vector<ProbeLevel> levels;           ///< levels[0] = cells; size = highest top level + 1.
    std::vector<std::uint32_t> probe_of_sample; ///< Index-aligned with BakeScene::luxels.
    /// Per level-0 cell: 1 if any luxel of the cell is valid (LuxelSample::valid, per luxel: a
    /// lattice point repeated by coplanar faces can be behind a wall for one and on the other),
    /// else 0. The cell sits at a valid luxel's point when it has one. Invalid cells keep their
    /// level-0 probe (their luxels are reconstructed by dilation) but take no part in the upper
    /// levels: blocks and centroids are built from valid cells only.
    std::vector<std::uint8_t> cell_valid;
    /// Upper probes moved from their block centroid to the member cell nearest it, because the
    /// centroid could not be reached from that cell (a block straddling a thin brush).
    std::uint32_t relocated_probes{0};
    /// Level-0 cells of footprint sub-samples (LuxelSample::sub_sample != 0, scene/Footprint.h),
    /// the last ones of level 0: one per sub-sample, at its point, linked to the upper probes of its
    /// luxel's lattice point, never a member of an upper block.
    std::uint32_t sub_sample_probes{0};
    /// Level-0 cells of continued luxels (LuxelSample::continued(), milestone 16), the last ones of
    /// level 0 (after the sub-sample probes): one per luxel, at its point on its neighbour face, in the
    /// NEIGHBOUR's chart (its frame and upper probes, at that chart's lattice point nearest it), never
    /// a member of an upper block; only where that chart has no upper level or has the parent probe
    /// (else the luxel keeps the cell of its own lattice point, whose blocks it also takes part in).
    std::uint32_t continued_probes{0};
    /// Per level-0 cell, 1 when it traces to infinity although its chart has upper levels
    /// (CascadeParams::corner_probes: the sub-sample probes); empty when none does.
    /// Values: 0 not a corner probe; 1 a corner probe (hybrid when corner_hybrid, else tracing to infinity);
    /// kCornerOwnFarField a corner probe that traces to infinity although the layout is hybrid
    /// (CascadeParams::linkless_corner_far_field, milestone 23).
    std::vector<std::uint8_t> corner_kind;
    /// Per corner probe, the key of its jitter pattern (cascade::corner_pattern): a hash of its
    /// chart and its position (to 1/64 unit), the same whatever the cells' numbering.
    std::vector<std::uint32_t> corner_key;
    /// The jittered copies of its sub-rays each corner probe traces per bin (CascadeParams::
    /// corner_ray_copies, a power of two, at most the jitter patterns; copy j uses pattern
    /// (corner_pattern + j) mod K).
    std::uint32_t corner_copies{1};
    /// CascadeParams::corner_hybrid (with corner probes): the corner probes trace [0, t0] and
    /// merge their upper probes (their links kept); their key is hybrid_corner_key.
    bool corner_hybrid{false};
    DirectionTable directions;                ///< For levels.size() levels and params.sub_rays.
    /// The level-0 merge weights: a cell's irradiance is sum_b weight_b I_0(b). A flat cell uses
    /// DirectionTable::weight (the bins' projected solid angles about the chart normal) and has
    /// kFlatWeights here; a cell whose luxel has a Phong shading normal (LuxelSample::shading_normal:
    /// the luxel whose point the cell takes, or the footprint sub-sample) has the index of its
    /// kBaseBins weights in `level0_weights` (shaded_projected_solid_angle about that normal).
    std::vector<std::uint32_t> level0_weight_first;  ///< Per level-0 cell.
    std::vector<float> level0_weights;               ///< kBaseBins per shaded cell, in cell order.

    /// The weight of level-0 bin `bin` of cell `cell`.
    [[nodiscard]] float level0_weight(std::size_t cell, std::uint32_t bin) const noexcept {
        const std::uint32_t first = level0_weight_first[cell];
        return first == kFlatWeights ? directions.weight[bin] : level0_weights[first + bin];
    }
};

/// Whether probe `probe` of `level` traces its bins to infinity: on its chart's top level, or a
/// level-0 cell of CascadeLayout::corner_kind (not a hybrid one).
[[nodiscard]] bool traces_to_infinity(const CascadeLayout& layout, std::uint32_t level, std::size_t probe) noexcept;

/// Whether probe `probe` of `level` is a corner_kind corner probe (milestone 19 C2), hybrid or not.
[[nodiscard]] bool is_corner_probe(const CascadeLayout& layout, std::uint32_t level, std::size_t probe) noexcept;

/// Whether probe `probe` of `level` is a hybrid corner probe (CascadeLayout::corner_hybrid, milestone 21).
[[nodiscard]] bool is_corner_hybrid(const CascadeLayout& layout, std::uint32_t level, std::size_t probe) noexcept;

/// Rays one bin of probe `probe` of `level` traces: one segment per existing upper link below its
/// chart's top level, m^2 sub-rays on it, m^2 x corner_copies on a corner probe, and on a hybrid
/// one m^2 x corner_copies near-field rays then its existing links. Their order (links in order, or
/// the sub-rays, copy-major; a hybrid cell's near rays then links) is the order of the probe's hit
/// records (VkBaker's record cache), bin-major.
[[nodiscard]] std::uint32_t traced_segments_per_bin(const CascadeLayout& layout, std::uint32_t level,
                                                    std::size_t probe) noexcept;

/// Rays one cascade gather (one bounce) traces on each level (index = level).
[[nodiscard]] std::vector<std::uint64_t> traced_segments_per_level(const CascadeLayout& layout);

/// Rays one cascade gather (one bounce) traces with `layout`, all levels.
[[nodiscard]] std::uint64_t traced_segments_per_gather(const CascadeLayout& layout);

/// Builds the hierarchy of `scene` (its luxels, charts and geometry extent). Fails on invalid
/// parameters or inconsistent scene data (a luxel referring to a missing chart, a chart without a
/// positive luxel spacing); the message says what is wrong. The level-0 weights of shaded cells are
/// computed on `threads` threads (parallel/ParallelFor.h; 0 = every hardware thread): the layout is
/// identical for every value. `occluders`, when given, must be bvh::build_bvh(scene.occluders) (the
/// probe relocation traces through it; without it the layout builds its own).
[[nodiscard]] std::expected<CascadeLayout, std::string> build_cascade_layout(const scene::BakeScene& scene,
                                                                            const CascadeParams& params = {},
                                                                            unsigned threads = 0,
                                                                            const bvh::Bvh* occluders = nullptr);

}  // namespace hlradc::cascade
