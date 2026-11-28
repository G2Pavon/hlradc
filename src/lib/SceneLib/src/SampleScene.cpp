#include <scene/SampleScene.h>

#include <scene/EdgeConsensus.h>
#include <scene/LuxelDilation.h>

#include <iterator>

namespace hlradc::scene {

SampleScene make_sample_scene(const BakeScene& scene) {
    SampleScene out{scene, {}, scene.luxels.size()};
    BakeScene& s = out.scene;
    s.luxels.insert(s.luxels.end(), std::make_move_iterator(s.footprint_samples.begin()),
                    std::make_move_iterator(s.footprint_samples.end()));
    s.footprint_samples.clear();
    out.footprint_luxels = std::move(s.footprint_luxels);
    s.footprint_luxels.clear();
    const auto base = static_cast<std::uint32_t>(out.luxel_count);
    for (FootprintLuxel& f : out.footprint_luxels) f.first_sample += base;
    return out;
}

void reconstruct_luxels(std::span<math::Vec3> values, const SampleScene& sample_scene) {
    const BakeScene& scene = sample_scene.scene;
    average_footprints(values, sample_scene.footprint_luxels, 0);
    apply_edge_consensus(values, scene.luxels, scene.shared_edge_cells, EdgeConsensusPass::BeforeDilation);
    if (count_invalid_luxels(scene.luxels) > 0) dilate_unsampled_luxels(values, scene.luxels, scene.faces);
    apply_edge_consensus(values, scene.luxels, scene.shared_edge_cells, EdgeConsensusPass::AfterDilation);
}

}  // namespace hlradc::scene
