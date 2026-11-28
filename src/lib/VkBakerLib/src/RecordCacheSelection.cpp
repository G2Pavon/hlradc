#include <baker/RecordCacheSelection.h>

#include <cstddef>

namespace hlradc::baker {

std::vector<bool> choose_cached_levels(std::span<const CacheLevelCost> levels, std::uint64_t budget) {
    const std::size_t n = levels.size() <= 16 ? levels.size() : 16;
    std::vector<bool> chosen(levels.size(), false);
    std::uint32_t best = 0;
    double best_value = 0.0;
    std::uint64_t best_bytes = 0;
    for (std::uint32_t mask = 1; mask < (1u << n); ++mask) {
        std::uint64_t bytes = 0;
        double value = 0.0;
        bool ok = true;
        for (std::size_t k = 0; k < n && ok; ++k) {
            if ((mask >> k & 1u) == 0) continue;
            const CacheLevelCost& l = levels[k];
            ok = l.cacheable && l.bytes > 0 && l.bytes <= budget - bytes;
            bytes += l.bytes;
            value += static_cast<double>(l.bounded_segments) + kUnboundedSegmentWeight * static_cast<double>(l.unbounded_segments);
        }
        if (!ok) continue;
        // Highest differing level cached: compare the masks from the top bit down.
        const bool better = value > best_value ||
                            (value == best_value && (best == 0 || bytes < best_bytes || (bytes == best_bytes && mask > best)));
        if (better) {
            best = mask;
            best_value = value;
            best_bytes = bytes;
        }
    }
    for (std::size_t k = 0; k < n; ++k) chosen[k] = (best >> k & 1u) != 0;
    return chosen;
}

}  // namespace hlradc::baker
