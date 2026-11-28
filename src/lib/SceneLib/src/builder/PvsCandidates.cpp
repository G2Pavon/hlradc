#include <scene/builder/PvsCandidates.h>

#include <parallel/ParallelFor.h>

#include <bsp/BspTree.h>
#include <bsp/Pvs.h>

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <string>
#include <utility>

namespace hlradc::scene::builder {
namespace {

constexpr std::uint32_t kNoSet = std::numeric_limits<std::uint32_t>::max();

/// The probe points of a trace origin: itself, then +-kLeafProbeDistance along x, y and z.
constexpr int kProbes = 7;
math::Vec3 probe(const math::Vec3& origin, int k) {
    if (k == 0) return origin;
    math::Vec3 p = origin;
    const float d = (k % 2 == 1) ? kLeafProbeDistance : -kLeafProbeDistance;
    const int axis = (k - 1) / 2;
    (axis == 0 ? p.x : axis == 1 ? p.y : p.z) += d;
    return p;
}

/// A sample's probe leaves: `count` ascending distinct leaves in place (milestone 32 step 1.4: no heap block per
/// sample).
struct ProbeLeaves {
    std::array<std::uint32_t, kProbes> leaf{};
    std::uint8_t count{0};

    [[nodiscard]] std::span<const std::uint32_t> view() const noexcept { return {leaf.data(), count}; }
};

/// Orders leaf combinations (lexicographically), stored or probed alike, so a probed one is looked up without a copy.
struct CombinationLess {
    using is_transparent = void;
    bool operator()(std::span<const std::uint32_t> a, std::span<const std::uint32_t> b) const noexcept {
        return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end());
    }
};

/// Per sample, the ascending distinct leaves of its probe points (the origin's, and those of the other
/// probes outside solid and sky); or the lowest failing sample's error.
std::expected<std::vector<ProbeLeaves>, bsp::BspError> probed_leaves(const bsp::BspFile& bsp, const bsp::FlatBspTree& tree,
                                                                     std::span<const LuxelSample> samples, unsigned threads) {
    std::vector<ProbeLeaves> leaves(samples.size());
    std::vector<std::uint8_t> failed(samples.size(), 0);
    parallel::parallel_for(samples.size(), threads, [&](std::size_t i) {
        const math::Vec3 origin = samples[i].trace_origin();
        ProbeLeaves& out = leaves[i];
        for (int k = 0; k < kProbes; ++k) {
            const auto leaf = tree.leaf(probe(origin, k));
            if (!leaf) {
                failed[i] = 1;
                return;
            }
            // A probe in solid or sky is no place a ray starts from: it adds no leaf (the origin's own
            // leaf always counts).
            if (k == 0 || !bsp::is_outside_contents(bsp.leafs[*leaf].contents)) out.leaf[out.count++] = *leaf;
        }
        const auto end = out.leaf.begin() + out.count;
        std::sort(out.leaf.begin(), end);
        out.count = static_cast<std::uint8_t>(std::unique(out.leaf.begin(), end) - out.leaf.begin());
    }, 1024);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if (failed[i] == 0) continue;
        for (int k = 0; k < kProbes; ++k) {
            const auto leaf = tree.leaf(probe(samples[i].trace_origin(), k));
            if (!leaf) return std::unexpected(leaf.error());
        }
    }
    return leaves;
}

/// light_pvs_key: per light the leaf it stands in, or why it is a candidate everywhere (kLightKeyDirectional: the sun;
/// kLightKeyUnplaced: the tree cannot place it, or it is in solid).
constexpr std::uint32_t kLightKeyDirectional = 0xFFFFFFFFu;
constexpr std::uint32_t kLightKeyUnplaced = 0xFFFFFFFEu;

/// The sets of `items` candidates (emitters or lights) for the samples, by the leaves of their
/// probe points: candidate(row, leaf, item) says whether `item` is a candidate of `leaf`, whose
/// decompressed PVS row is `row` (nullptr: a malformed row, no information).
/// The samples' leaf combinations (SampleLeaves), or the lowest failing sample's error (luxels first).
std::expected<SampleLeaves, bsp::BspError> sample_leaves(const bsp::BspFile& bsp, std::span<const LuxelSample> luxels,
                                                         std::span<const LuxelSample> footprint_samples, unsigned threads) {
    const bsp::FlatBspTree tree(bsp);  // milestone 32 step 2.1: the flat tree point_leaf walks
    auto luxel_leaves = probed_leaves(bsp, tree, luxels, threads);
    if (!luxel_leaves) return std::unexpected(luxel_leaves.error());
    auto sub_leaves = probed_leaves(bsp, tree, footprint_samples, threads);
    if (!sub_leaves) return std::unexpected(sub_leaves.error());
    // The distinct leaf combinations, in order of first appearance. Neighbouring samples mostly share one: a sample
    // whose combination is its predecessor's takes its id without a lookup.
    SampleLeaves out;
    std::map<std::vector<std::uint32_t>, std::uint32_t, CombinationLess> combination_ids;
    std::span<const std::uint32_t> previous;
    std::uint32_t previous_id = kNoSet;
    for (auto [leaves, ids] : {std::pair{&*luxel_leaves, &out.luxel_combination}, std::pair{&*sub_leaves, &out.sample_combination}}) {
        ids->reserve(leaves->size());
        for (const ProbeLeaves& probed : *leaves) {
            const std::span<const std::uint32_t> c = probed.view();
            if (previous_id == kNoSet || !std::ranges::equal(c, previous)) {
                auto it = combination_ids.find(c);
                if (it == combination_ids.end()) {
                    it = combination_ids.emplace(std::vector<std::uint32_t>(c.begin(), c.end()), static_cast<std::uint32_t>(out.combinations.size())).first;
                    out.combinations.emplace_back(c.begin(), c.end());
                }
                previous_id = it->second;
            }
            previous = c;
            ids->push_back(previous_id);
        }
    }
    return out;
}

template <class Candidate>
std::expected<SampleCandidateSets, bsp::BspError> pvs_sets(const bsp::BspFile& bsp, std::size_t items, Candidate candidate,
                                                   std::span<const LuxelSample> luxels, std::span<const LuxelSample> footprint_samples,
                                                   unsigned threads, const char* what, SampleLeavesCache* cache) {
    SampleCandidateSets out;

    SampleLeavesCache own;
    SampleLeavesCache& kept = cache != nullptr ? *cache : own;
    if (!kept.leaves) {
        auto made = sample_leaves(bsp, luxels, footprint_samples, threads);
        if (!made) return std::unexpected(made.error());
        kept.leaves = std::move(*made);
    }
    const std::vector<std::vector<std::uint32_t>>& combinations = kept.leaves->combinations;
    const std::vector<std::uint32_t>& luxel_combination = kept.leaves->luxel_combination;
    const std::vector<std::uint32_t>& sample_combination = kept.leaves->sample_combination;
    // Every leaf the combinations use.
    std::vector<std::uint8_t> used(bsp.leafs.size(), 0);
    for (const std::vector<std::uint32_t>& c : combinations) {
        for (const std::uint32_t l : c) used[l] = 1;
    }

    // Each used leaf's candidate flags (one byte per emitter).
    std::vector<std::uint32_t> leaves;
    std::vector<std::uint32_t> slot_of_leaf(bsp.leafs.size(), 0);
    for (std::uint32_t l = 0; l < used.size(); ++l) {
        if (used[l] == 0) continue;
        slot_of_leaf[l] = static_cast<std::uint32_t>(leaves.size());
        leaves.push_back(l);
    }
    std::vector<std::vector<std::uint8_t>> flags(leaves.size());
    std::vector<std::uint8_t> broken(leaves.size(), 0);
    parallel::parallel_for(leaves.size(), threads, [&](std::size_t k) {
        const auto row = bsp::decompress_pvs(bsp, leaves[k]);
        if (!row) broken[k] = 1;  // malformed: no information, every candidate
        std::vector<std::uint8_t>& f = flags[k];
        f.assign(items, 0);
        for (std::uint32_t e = 0; e < items; ++e) f[e] = candidate(row ? &*row : nullptr, leaves[k], e) ? 1 : 0;
    });
    std::size_t broken_rows = 0;
    for (const std::uint8_t b : broken) broken_rows += b;
    if (broken_rows > 0) {
        out.warnings.push_back(std::to_string(broken_rows) +
                               " leaf PVS row(s) are malformed; their samples consider every " + std::string(what));
    }

    // Each combination's candidates: the union of its leaves'.
    std::vector<std::vector<std::uint32_t>> lists(combinations.size());
    parallel::parallel_for(combinations.size(), threads, [&](std::size_t c) {
        for (std::uint32_t e = 0; e < items; ++e) {
            for (const std::uint32_t l : combinations[c]) {
                if (flags[slot_of_leaf[l]][e] != 0) {
                    lists[c].push_back(e);
                    break;
                }
            }
        }
    });

    // Identical lists once, numbered in order of first appearance.
    std::vector<std::uint32_t> set_of_combination(combinations.size(), kNoSet);
    std::map<std::vector<std::uint32_t>, std::uint32_t> known;
    out.candidates.offsets.push_back(0);
    for (std::size_t c = 0; c < combinations.size(); ++c) {
        const auto [it, inserted] = known.try_emplace(lists[c], static_cast<std::uint32_t>(known.size()));
        if (inserted) {
            out.candidates.members.insert(out.candidates.members.end(), lists[c].begin(), lists[c].end());
            out.candidates.offsets.push_back(static_cast<std::uint32_t>(out.candidates.members.size()));
        }
        set_of_combination[c] = it->second;
    }
    out.luxel_sets.reserve(luxels.size());
    for (const std::uint32_t c : luxel_combination) out.luxel_sets.push_back(set_of_combination[c]);
    out.footprint_sample_sets.reserve(footprint_samples.size());
    for (const std::uint32_t c : sample_combination) out.footprint_sample_sets.push_back(set_of_combination[c]);
    return out;
}

std::vector<std::uint32_t> light_pvs_key(const bsp::BspFile& bsp, std::span<const LightSource> lights) {
    std::vector<std::uint32_t> key(lights.size(), kLightKeyUnplaced);
    for (std::size_t i = 0; i < lights.size(); ++i) {
        if (lights[i].type == LightType::Directional) {
            key[i] = kLightKeyDirectional;
            continue;
        }
        const auto leaf = bsp::point_leaf(bsp, lights[i].position);
        if (!leaf || *leaf == 0 || *leaf >= bsp.leafs.size() || bsp::is_outside_contents(bsp.leafs[*leaf].contents)) continue;
        key[i] = *leaf;
    }
    return key;
}

/// Every sample's set index from `sets` (luxels, then footprint sub-samples); where the pass made none the samples
/// keep the index they were built with, 0.
template <typename Member>
void assign_sample_sets(BakeScene& scene, const SampleCandidateSets& sets, Member member) {
    for (std::size_t i = 0; i < sets.luxel_sets.size(); ++i) scene.luxels[i].*member = sets.luxel_sets[i];
    for (std::size_t i = 0; i < sets.footprint_sample_sets.size(); ++i) scene.footprint_samples[i].*member = sets.footprint_sample_sets[i];
}

}  // namespace

std::expected<SampleCandidateSets, bsp::BspError> pvs_emitter_candidates(const bsp::BspFile& bsp, std::span<const Emitter> emitters,
                                                                 std::span<const math::Vec3> emitter_vertices,
                                                                 std::span<const LuxelSample> luxels,
                                                                 std::span<const LuxelSample> footprint_samples, unsigned threads,
                                                                 SampleLeavesCache* cache) {
    if (emitters.empty() || !bsp::has_bsp_tree(bsp) || bsp.visibility.empty() || bsp::pvs_leaf_count(bsp) == 0) return SampleCandidateSets{};
    const auto face_leaves = bsp::face_leaves(bsp);
    if (!face_leaves) {
        SampleCandidateSets out;
        out.warnings.push_back("the map's visibility is not used to skip hidden texture lights: " + face_leaves.error().message);
        return out;
    }
    // The leaves of an emitter whose face borders none (a brush entity's): the world leaves its polygon
    // lies in (milestone 29). Empty: no polygon, or one that touches no open leaf: a candidate everywhere.
    std::vector<std::vector<std::uint32_t>> placed(emitters.size());
    for (std::size_t e = 0; e < emitters.size(); ++e) {
        const Emitter& s = emitters[e];
        if (s.face_index < bsp.faces.size() && !face_leaves->of(s.face_index).empty()) continue;
        if (s.vertex_count < 3 || static_cast<std::size_t>(s.first_vertex) + s.vertex_count > emitter_vertices.size()) continue;
        auto leaves = bsp::polygon_leaves(bsp, emitter_vertices.subspan(s.first_vertex, s.vertex_count), kLeafProbeDistance);
        if (!leaves) return std::unexpected(std::move(leaves.error()));
        placed[e] = std::move(*leaves);
    }
    // An emitter is a candidate of a leaf that sees a leaf its face borders, or (a brush entity's) that is
    // or sees a leaf its polygon lies in.
    const auto candidate = [&](const std::vector<std::uint8_t>* row, std::uint32_t own, std::uint32_t e) {
        const std::uint32_t face = emitters[e].face_index;
        if (!row || row->empty()) return true;
        const bool bordered = face < bsp.faces.size() && !face_leaves->of(face).empty();
        if (!bordered && placed[e].empty()) return true;
        for (const std::uint32_t leaf : bordered ? face_leaves->of(face) : std::span<const std::uint32_t>(placed[e])) {
            if ((!bordered && leaf == own) || bsp::pvs_contains(*row, leaf)) return true;
        }
        return false;
    };
    return pvs_sets(bsp, emitters.size(), candidate, luxels, footprint_samples, threads, "texture light", cache);
}

std::expected<SampleCandidateSets, bsp::BspError> pvs_light_candidates(const bsp::BspFile& bsp, std::span<const LightSource> lights,
                                                               std::span<const LuxelSample> luxels,
                                                               std::span<const LuxelSample> footprint_samples, unsigned threads,
                                                               SampleLeavesCache* cache) {
    const bool positional = std::ranges::any_of(lights, [](const LightSource& l) { return l.type != LightType::Directional; });
    if (!positional || !bsp::has_bsp_tree(bsp) || bsp.visibility.empty() || bsp::pvs_leaf_count(bsp) == 0) return SampleCandidateSets{};
    // Each light's leaf; a light the tree cannot place, or in solid (leaf 0 or a solid leaf), is kept
    // everywhere, conservatively, as is the sun (directional: no position).
    const std::vector<std::uint32_t> key = light_pvs_key(bsp, lights);
    // A light is a candidate of a leaf that is its own leaf or sees it.
    const auto candidate = [&](const std::vector<std::uint8_t>* row, std::uint32_t leaf, std::uint32_t i) {
        const bool always = key[i] == kLightKeyDirectional || key[i] == kLightKeyUnplaced;
        return always || !row || row->empty() || key[i] == leaf || bsp::pvs_contains(*row, key[i]);
    };
    return pvs_sets(bsp, lights.size(), candidate, luxels, footprint_samples, threads, "light", cache);
}

std::expected<std::vector<std::string>, bsp::BspError> assign_emitter_sets(const bsp::BspFile& bsp, BakeScene& scene, unsigned threads,
                                                                          SampleLeavesCache* cache) {
    auto sets = pvs_emitter_candidates(bsp, scene.emitters, scene.emitter_vertices, scene.luxels, scene.footprint_samples, threads, cache);
    if (!sets) return std::unexpected(std::move(sets.error()));
    scene.emitter_candidates = std::move(sets->candidates);
    assign_sample_sets(scene, *sets, &LuxelSample::emitter_set);
    return std::move(sets->warnings);
}

std::expected<std::vector<std::string>, bsp::BspError> assign_light_sets(const bsp::BspFile& bsp, BakeScene& scene, unsigned threads,
                                                                        SampleLeavesCache* cache) {
    auto sets = pvs_light_candidates(bsp, scene.lights, scene.luxels, scene.footprint_samples, threads, cache);
    if (!sets) return std::unexpected(std::move(sets.error()));
    scene.light_candidates = std::move(sets->candidates);
    assign_sample_sets(scene, *sets, &LuxelSample::light_set);
    return std::move(sets->warnings);
}

}  // namespace hlradc::scene::builder
