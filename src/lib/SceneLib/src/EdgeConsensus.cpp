#include <scene/EdgeConsensus.h>

#include <scene/LuxelSample.h>

namespace hlradc::scene {

void apply_edge_consensus(std::span<math::Vec3> values, std::span<const LuxelSample> luxels, const SharedEdgeCells& cells,
                          EdgeConsensusPass pass) {
    const auto usable = [&](std::uint32_t member) {
        const std::uint32_t i = member & ~kEdgeCopyClosed;
        return i < values.size() && i < luxels.size();
    };
    for (std::size_t g = 0; g < cells.size(); ++g) {
        const std::uint32_t first = cells.offsets[g], last = cells.offsets[g + 1];
        if (first > last || last > cells.members.size()) continue;
        bool members_ok = true;
        for (std::uint32_t k = first; k < last; ++k) members_ok = members_ok && usable(cells.members[k]);
        if (!members_ok) continue;
        const auto index = [&](std::uint32_t k) { return cells.members[k] & ~kEdgeCopyClosed; };

        math::Vec3 sum{};
        std::uint32_t valid = 0, first_valid = 0;
        for (std::uint32_t k = first; k < last; ++k) {
            if (!luxels[index(k)].is_sampled()) continue;
            if (valid++ == 0) first_valid = index(k);
            sum = sum + values[index(k)];
        }
        if (pass == EdgeConsensusPass::BeforeDilation) {
            if (valid == 0) continue;
            const auto n = static_cast<float>(valid);
            const math::Vec3 mean{sum.x / n, sum.y / n, sum.z / n};
            for (std::uint32_t k = first; k < last; ++k) {
                if (luxels[index(k)].is_sampled()) values[index(k)] = mean;
            }
            continue;
        }
        if (valid > 0) {
            const math::Vec3 v = values[first_valid];
            for (std::uint32_t k = first; k < last; ++k) {
                if (!luxels[index(k)].is_sampled() && (cells.members[k] & kEdgeCopyClosed) == 0) values[index(k)] = v;
            }
            continue;
        }
        math::Vec3 all{};
        for (std::uint32_t k = first; k < last; ++k) all = all + values[index(k)];
        const auto n = static_cast<float>(last - first);
        const math::Vec3 mean{all.x / n, all.y / n, all.z / n};
        for (std::uint32_t k = first; k < last; ++k) values[index(k)] = mean;
    }
}

}  // namespace hlradc::scene
