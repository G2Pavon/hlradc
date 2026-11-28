#pragma once

// Which cascade levels the record cache holds (milestone 19 step 1.2). Pure function, no Vulkan.
//
// A cached level is traced once and replayed in every later bounce and lightstyle; an uncached one is
// traced every time. When every level fits the budget all are cached. Otherwise the subset that fits
// and saves the most tracing is chosen: the levels' traced segments weighted by their cost, a
// segment to infinity (a chart's top level: rays leave the scene or cross it) costing
// kUnboundedSegmentWeight bounded segments (milestone 19 section 10.2: traced, a top-level segment
// cost 2.0-3.0x a lower one on the five workloads, 2.1-3.3x net of the replay that replaces it; 12-25
// ms against 5-13 ms per million on the 780M). The top-down greedy rule it replaces skipped a level
// that did not fit and left the rest of the budget unused (kz_dirtblock2 at 512 MiB: one level of
// three cached, 173 MiB left, when two fit).

#include <cstdint>
#include <span>
#include <vector>

namespace hlradc::baker {

/// The cost of a segment traced to infinity relative to a bounded one.
inline constexpr double kUnboundedSegmentWeight = 2.5;

struct CacheLevelCost {
    std::uint64_t bytes{0};               ///< Its records (hit_record_bytes).
    std::uint64_t bounded_segments{0};    ///< Segments between probes.
    std::uint64_t unbounded_segments{0};  ///< Top-level segments to infinity.
    bool cacheable{true};                 ///< Within the per-buffer limits, records numbered in 32 bits.
};

/// Per level: whether to cache it. The cacheable subset of `levels` (at most 16) whose bytes sum to
/// at most `budget` and whose weighted segments are largest; among equals the one with fewer bytes,
/// then the one whose highest differing level is cached (the top-down order of the rule before).
/// Levels with no bytes are never cached.
[[nodiscard]] std::vector<bool> choose_cached_levels(std::span<const CacheLevelCost> levels, std::uint64_t budget);

}  // namespace hlradc::baker
