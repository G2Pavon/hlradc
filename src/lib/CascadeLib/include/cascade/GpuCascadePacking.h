#pragma once

#include <cascade/CascadeLayout.h>
#include <cascade/GpuCascadeTypes.h>

#include <scene/BakeScene.h>

#include <cstdint>
#include <vector>

namespace hlradc::cascade {

// CPU layout -> GPU buffers. The values are copied (or derived with the very functions the CPU
// reference uses, e.g. frame_of), so CPU and GPU see the same floats.

/// One GpuChart per scene chart: frame_of(chart) and the layout's schedule.
[[nodiscard]] std::vector<GpuChart> pack_charts(const scene::BakeScene& scene, const CascadeLayout& layout);

/// All levels' probes in one array, level after level. `level_base[n]` is the index of level n's
/// first probe (level_base.size() == levels + 1, the last entry being the total count).
struct PackedProbes {
    std::vector<GpuProbe> probes;
    std::vector<std::uint32_t> level_base;
};
[[nodiscard]] PackedProbes pack_probes(const CascadeLayout& layout);

/// Bin centres (index DirectionTable::center_offset(level) + bin) with their level-0 weight /
/// cosine share, and sub-ray directions (index level_offset[level] + bin * m^2 + s, weight 0).
struct PackedDirections {
    std::vector<GpuDirection> centers;
    std::vector<GpuDirection> sub_rays;
};
[[nodiscard]] PackedDirections pack_directions(const DirectionTable& table);

/// The level-0 merge weights for cascade.comp, one uint array: per level-0 cell, kNoProbe (flat:
/// DirectionTable::weight) or the index in this array of its kBaseBins weights, which follow the
/// cell entries as float bits (CascadeLayout::level0_weight_first / level0_weights).
[[nodiscard]] std::vector<std::uint32_t> pack_level0_weights(const CascadeLayout& layout);

}  // namespace hlradc::cascade
