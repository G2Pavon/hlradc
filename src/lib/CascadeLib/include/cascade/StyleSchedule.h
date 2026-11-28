#pragma once

// Which lightstyles share a cascade gather in a baker's bake_styles (milestones 13-14; VkBaker). Pure:
// the baker executes the runs in order. Byte-deciding policy, pure and device-free (milestone 22 step 3.1). A run of one style is the single-style gather; a run of 2+ is
// a batch (at most the baker's batch size, VkBakerSettings::max_batch_styles), every style of it bit-identical to its own bake.
//
// The styles are positions 0..count-1 of the caller's list. Position 0 is the style that goes first: its
// first gather records the record cache (style 0 of a run). `sky` is the position of the style
// that carries the sky dome, if any. Four plans are compared by their number of runs (one gather
// sequence each, the cost that dominates; M14 phase 0.2):
//   base   position 0 alone; the other non-sky styles in greedy chunks of max_batch (a remainder of
//          one runs alone); the sky style alone;
//   (a)    position 0 alone; the other styles with the sky style in balanced chunks;
//   (b)    position 0 with the other non-sky styles in balanced chunks (position 0 in the first); the
//          sky style alone;
//   (c)    every style in balanced chunks, position 0 in the first.
// A plan other than `base` is taken only when it has STRICTLY fewer runs (user decision Q2 of
// milestone 14: folding costs extra shading per gather, so it pays only when it removes a run);
// among those with the fewest runs the order is a, b, c. Balanced: n styles in ceil(n / max_batch)
// chunks whose sizes differ by at most one, larger ones first. Within a run, positions ascend.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace hlradc::cascade {

using StyleBatches = std::vector<std::vector<std::size_t>>;  // style positions, one vector per run

namespace detail {

inline StyleBatches balanced_runs(const std::vector<std::size_t>& members, std::size_t cap) {
    StyleBatches runs;
    if (members.empty()) return runs;
    const std::size_t k = (members.size() + cap - 1) / cap;
    std::size_t at = 0;
    for (std::size_t i = 0; i < k; ++i) {
        const std::size_t size = members.size() / k + (i < members.size() % k ? 1 : 0);
        runs.emplace_back(members.begin() + static_cast<std::ptrdiff_t>(at), members.begin() + static_cast<std::ptrdiff_t>(at + size));
        at += size;
    }
    return runs;
}

inline StyleBatches greedy_runs(const std::vector<std::size_t>& members, std::size_t cap) {
    StyleBatches runs;
    for (std::size_t at = 0; at < members.size(); at += cap) {
        runs.emplace_back(members.begin() + static_cast<std::ptrdiff_t>(at),
                          members.begin() + static_cast<std::ptrdiff_t>(std::min(members.size(), at + cap)));
    }
    return runs;
}

}  // namespace detail

/// The runs for `count` styles (positions 0..count-1), position `sky` holding the sky style (never
/// 0 here: a sky at position 0 is simply position 0), at most `max_batch` styles per run (1 = no batching).
[[nodiscard]] inline StyleBatches plan_style_batches(std::size_t count, std::optional<std::size_t> sky, std::uint32_t max_batch) {
    StyleBatches runs;
    if (count == 0) return runs;
    if (sky && (*sky == 0 || *sky >= count)) sky.reset();
    const std::size_t cap = std::max<std::uint32_t>(max_batch, 1u);
    if (cap < 2) {
        for (std::size_t i = 0; i < count; ++i) runs.push_back({i});
        return runs;
    }
    // The sky's position read once (GCC's -Wmaybe-uninitialized under -fsanitize=thread saw `*sky` past `!sky ||`).
    const bool has_sky = sky.has_value();
    const std::size_t sky_at = sky.value_or(0);
    std::vector<std::size_t> others;  // non-sky, other than 0
    for (std::size_t i = 1; i < count; ++i) {
        if (!has_sky || i != sky_at) others.push_back(i);
    }
    const auto with = [](std::vector<std::size_t> v, std::size_t extra) {
        v.push_back(extra);
        std::sort(v.begin(), v.end());
        return v;
    };
    std::vector<StyleBatches> plans(4);
    // base
    plans[0].push_back({0});
    for (auto& r : detail::greedy_runs(others, cap)) plans[0].push_back(std::move(r));
    if (has_sky) plans[0].push_back({sky_at});
    // (a) sky folded
    plans[1].push_back({0});
    for (auto& r : detail::balanced_runs(has_sky ? with(others, sky_at) : others, cap)) plans[1].push_back(std::move(r));
    // (b) style 0 folded
    plans[2] = detail::balanced_runs(with(others, 0), cap);
    if (has_sky) plans[2].push_back({sky_at});
    // (c) both
    plans[3] = detail::balanced_runs(has_sky ? with(with(others, 0), sky_at) : with(others, 0), cap);

    std::size_t best = 0;
    for (std::size_t p = 1; p < plans.size(); ++p) {
        if (plans[p].size() < plans[best].size()) best = p;
    }
    return plans[best];
}

}  // namespace hlradc::cascade
