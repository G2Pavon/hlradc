#pragma once

// The sample scene: the form a baker evaluates a BakeScene in (milestone 10 phase 1c;
// milestone 10's refactor, step 3).
//
// A BakeScene keeps its footprint sub-samples apart: BakeScene::footprint_luxels indexes
// BakeScene::footprint_samples, and BakeScene::luxels holds the scene's luxels only. A baker
// evaluates every sub-sample like a luxel (its own point, its own level-0 cascade cell), so it works
// on SampleScene: a copy of the scene whose luxels are followed by every sub-sample, plus the
// footprints re-indexed into that array. The inner scene has no footprints of its own: it is an
// ordinary BakeScene whose extra luxels carry LuxelSample::sub_sample >= 1, which is all the
// cascade layout and the GPU packers need. Results keep one value per scene luxel:
// [0, luxel_count).

#include <scene/BakeScene.h>
#include <scene/Footprint.h>

#include <math/vec.h>

#include <cstddef>
#include <span>
#include <vector>

namespace hlradc::scene {

struct SampleScene {
    /// The scene, its luxels followed by every footprint sub-sample (in footprint_samples order);
    /// `footprint_luxels` and `footprint_samples` empty.
    BakeScene scene;
    /// The scene's footprints, `first_sample` indexing `scene.luxels`.
    std::vector<FootprintLuxel> footprint_luxels;
    /// The scene's own luxels: scene.luxels[0, luxel_count). A result keeps these.
    std::size_t luxel_count{0};
};

/// The sample scene of `scene` (pure: `scene` is not changed). Without footprints, a copy of the
/// scene with luxel_count = its luxel count.
[[nodiscard]] SampleScene make_sample_scene(const BakeScene& scene);

/// The reconstruction a baker applies to every per-sample buffer it bounces or returns (`values`
/// index-aligned with sample_scene.scene.luxels), in this order: footprint luxels take the mean of their
/// sub-samples (average_footprints), the valid copies of shared edge cells agree
/// (EdgeConsensusPass::BeforeDilation), invalid luxels are dilated over their face (scene/LuxelDilation.h),
/// and the reconstructed copies of shared edge cells agree (EdgeConsensusPass::AfterDilation,
/// scene/EdgeConsensus.h). VkBaker runs the same passes on the GPU (footprint_mean.comp,
/// edge_consensus.comp, luxel_dilate.comp).
void reconstruct_luxels(std::span<math::Vec3> values, const SampleScene& sample_scene);

}  // namespace hlradc::scene
