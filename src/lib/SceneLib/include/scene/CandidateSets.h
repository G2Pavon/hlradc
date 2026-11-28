#pragma once

// Which texture lights each sample may receive direct light from (milestone 12, section
// 4.2): the contract between a candidate PROVIDER and the bakers.
//
// A provider (today the map's PVS, scene/builder/PvsCandidates.h; later possibly a light BVH, a
// cone grid, ...) fills BakeScene::emitter_candidates with candidate SETS and gives every sample
// (LuxelSample::emitter_set, luxels and footprint sub-samples alike) the set it reads. Its only
// promise: an emitter outside a sample's set contributes exactly nothing to that sample, i.e. it is
// hidden from the sample's trace origin. Bakers know nothing about how the sets were made. They
// resolve the sets once (resolve_emitter_candidates) into the flat form they iterate:
//
//     for j in [offsets[set_of[sample]], offsets[set_of[sample] + 1]):  e = members[j]
//
// Members are ascending, so a baker summing over a set adds the remaining emitters in the same
// order as over all of them: dropping emitters that add +0 leaves the sum bit for bit unchanged.
//
// No sets (an empty `offsets`) means every sample sees every emitter: in-memory test scenes, maps
// without visibility, and every scene built before milestone 12.

#include <scene/LuxelSample.h>

#include <cstdint>
#include <span>
#include <vector>

namespace hlradc::scene {

/// Candidate sets in CSR form: set s holds members[offsets[s], offsets[s + 1]), ascending indices
/// into BakeScene::emitters (or, for BakeScene::light_candidates, into BakeScene::lights: the same
/// contract for point and spot lights, M14 phase 3). `offsets` is empty (no sets: every emitter is a
/// candidate everywhere) or has set_count() + 1 entries, the first 0 and the last members.size().
struct CandidateSets {
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint32_t> members;

    [[nodiscard]] bool empty() const noexcept { return offsets.empty(); }
    [[nodiscard]] std::size_t set_count() const noexcept { return offsets.empty() ? 0 : offsets.size() - 1; }
    [[nodiscard]] std::span<const std::uint32_t> set(std::size_t s) const noexcept {
        return std::span<const std::uint32_t>(members).subspan(offsets[s], offsets[s + 1] - offsets[s]);
    }
    [[nodiscard]] friend bool operator==(const CandidateSets&, const CandidateSets&) = default;
};

/// The form bakers iterate: one set index per sample and the sets, with "no sets" made explicit
/// (one set holding every emitter). Without emitters everything is empty.
struct ResolvedCandidateSets {
    std::vector<std::uint32_t> sample_sets;  ///< One per sample, in sample order.
    std::vector<std::uint32_t> offsets;      ///< set count + 1 entries.
    std::vector<std::uint32_t> members;      ///< Ascending within each set.

    [[nodiscard]] std::span<const std::uint32_t> of(std::size_t sample) const noexcept {
        const std::uint32_t s = sample_sets[sample];
        return std::span<const std::uint32_t>(members).subspan(offsets[s], offsets[s + 1] - offsets[s]);
    }
};

/// `candidates` of a scene with `emitter_count` emitters, for `samples` (the luxels a baker
/// evaluates: a SampleScene' luxels, whose sub-samples carry their own set). Expects a valid scene
/// (scene/SceneValidation.h).
[[nodiscard]] ResolvedCandidateSets resolve_emitter_candidates(const CandidateSets& candidates,
                                                                   std::size_t emitter_count,
                                                                   std::span<const LuxelSample> samples);

/// The same for BakeScene::light_candidates (LuxelSample::light_set, `light_count` lights).
[[nodiscard]] ResolvedCandidateSets resolve_light_candidates(const CandidateSets& candidates, std::size_t light_count,
                                                                 std::span<const LuxelSample> samples);

/// The same from the samples' set indices alone (LuxelSample::emitter_set / light_set, in sample order).
[[nodiscard]] ResolvedCandidateSets resolve_candidate_sets(const CandidateSets& candidates, std::size_t count,
                                                               std::span<const std::uint32_t> sample_sets);

}  // namespace hlradc::scene
