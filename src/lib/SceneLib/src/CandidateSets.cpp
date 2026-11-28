#include <scene/CandidateSets.h>

#include <numeric>

namespace hlradc::scene {

namespace {

template <typename Samples, typename SetOf>
ResolvedCandidateSets resolve(const CandidateSets& candidates, std::size_t emitter_count, Samples samples, SetOf set_of) {
    ResolvedCandidateSets out;
    if (emitter_count == 0) return out;
    out.sample_sets.reserve(samples.size());
    if (candidates.empty()) {
        out.offsets = {0, static_cast<std::uint32_t>(emitter_count)};
        out.members.resize(emitter_count);
        std::iota(out.members.begin(), out.members.end(), 0u);
        out.sample_sets.assign(samples.size(), 0u);
        return out;
    }
    out.offsets = candidates.offsets;
    out.members = candidates.members;
    for (const auto& l : samples) out.sample_sets.push_back(set_of(l));
    return out;
}

}  // namespace

ResolvedCandidateSets resolve_emitter_candidates(const CandidateSets& candidates, std::size_t emitter_count,
                                                     std::span<const LuxelSample> samples) {
    return resolve(candidates, emitter_count, samples, [](const LuxelSample& l) { return l.emitter_set; });
}

ResolvedCandidateSets resolve_light_candidates(const CandidateSets& candidates, std::size_t light_count,
                                                   std::span<const LuxelSample> samples) {
    return resolve(candidates, light_count, samples, [](const LuxelSample& l) { return l.light_set; });
}

ResolvedCandidateSets resolve_candidate_sets(const CandidateSets& candidates, std::size_t count,
                                                 std::span<const std::uint32_t> sample_sets) {
    return resolve(candidates, count, sample_sets, [](std::uint32_t set) { return set; });
}

}  // namespace hlradc::scene
