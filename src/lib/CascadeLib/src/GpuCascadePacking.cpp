#include <cascade/GpuCascadePacking.h>

#include <cascade/CascadeParams.h>

#include <bit>

namespace hlradc::cascade {

// GpuChart::jitter packs three 8-bit fields that the shaders read back (cascade_trace.glsl: & 0xFF, >> 8, >> 16): the jitter
// patterns K, the direction table's levels, and the corner probes' ray copies (validated to 1, 2, 4 or 8, and at most K:
// build_cascade_layout). Milestone 33 step 5.3.
static_assert(kMaxJitterPatterns <= 0xFFu, "GpuChart::jitter holds the jitter patterns in 8 bits");
static_assert(kMaxLevels <= 0xFFu, "GpuChart::jitter holds the direction table's levels in 8 bits");

std::vector<GpuChart> pack_charts(const scene::BakeScene& scene, const CascadeLayout& layout) {
    std::vector<GpuChart> out;
    out.reserve(scene.charts.size());
    for (std::size_t c = 0; c < scene.charts.size(); ++c) {
        const TangentFrame frame = frame_of(scene.charts[c]);
        GpuChart g;
        g.normal = frame.normal;
        g.tangent = frame.tangent;
        g.bitangent = frame.bitangent;
        if (layout.directions.patterns != 0) g.jitter = layout.directions.patterns | (layout.directions.levels << 8u) | (layout.corner_copies << 16u);
        if (c < layout.charts.size()) {
            const ChartIntervals& s = layout.charts[c];
            g.top_level = s.top_level;
            g.level0_front_only_zone = s.level0_front_only_zone;
            for (std::size_t n = 0; n < 4; ++n) g.boundary_lo[n] = s.boundary[n];
            for (std::size_t n = 4; n < kMaxLevels; ++n) g.boundary_hi[n - 4] = s.boundary[n];
        }
        out.push_back(g);
    }
    return out;
}

PackedProbes pack_probes(const CascadeLayout& layout) {
    PackedProbes out;
    for (std::size_t n = 0; n < layout.levels.size(); ++n) {
        const ProbeLevel& level = layout.levels[n];
        out.level_base.push_back(static_cast<std::uint32_t>(out.probes.size()));
        for (std::size_t p = 0; p < level.size(); ++p) {
            GpuProbe g;
            g.position = level.position[p];
            g.chart = level.chart[p] & kProbeChartMask;
            if (layout.directions.patterns == 16u) {
                const std::uint32_t pat =
                    spatial_jitter_pattern(level.chart[p], static_cast<std::uint32_t>(n), level.block_u[p], level.block_v[p],
                                           static_cast<std::uint32_t>(p), 16u);
                g.chart |= (pat & kProbePatternMask) << kProbePatternShift;
            }
            g.upper = level.upper[p];
            g.upper_weight = level.upper_weight[p];
            if (n == 0 && p < layout.corner_kind.size() && layout.corner_kind[p] != 0) {
                if (is_corner_hybrid(layout, 0, p)) {
                    g.chart |= kProbeCornerHybrid;  // links kept; the GPU derives the key from the position
                } else {
                    g.chart |= kProbeTracesToInfinity;
                    g.upper[0] = layout.corner_key[p];  // its links are not read: the key of its jitter pattern
                }
            }
            out.probes.push_back(g);
        }
    }
    out.level_base.push_back(static_cast<std::uint32_t>(out.probes.size()));
    return out;
}

PackedDirections pack_directions(const DirectionTable& table) {
    PackedDirections out;
    out.centers.reserve(table.center.size());
    for (std::size_t i = 0; i < table.center.size(); ++i) {
        // Level 0 occupies the first kBaseBins entries: it carries the absolute weights.
        const float weight = i < kBaseBins ? table.weight[i] : table.cosine_share[i];
        out.centers.push_back(GpuDirection{table.center[i], weight});
    }
    out.sub_rays.reserve(table.direction.size());
    for (const math::Vec3& d : table.direction) out.sub_rays.push_back(GpuDirection{d, 0.0f});
    // Jittered copies follow the plain tables (copy k at (k + 1) * size; weight 0: the weights and
    // shares are read from the plain centres).
    for (const math::Vec3& d : table.jittered_center) out.centers.push_back(GpuDirection{d, 0.0f});
    for (const math::Vec3& d : table.jittered_direction) out.sub_rays.push_back(GpuDirection{d, 0.0f});
    return out;
}

std::vector<std::uint32_t> pack_level0_weights(const CascadeLayout& layout) {
    const auto cells = static_cast<std::uint32_t>(layout.level0_weight_first.size());
    std::vector<std::uint32_t> out;
    out.reserve(cells + layout.level0_weights.size());
    for (const std::uint32_t first : layout.level0_weight_first) out.push_back(first == kFlatWeights ? kFlatWeights : cells + first);
    for (const float w : layout.level0_weights) out.push_back(std::bit_cast<std::uint32_t>(w));
    return out;
}

}  // namespace hlradc::cascade
