#pragma once

// The optional baked ambient occlusion on the device (milestone 30; cascade/AmbientOcclusion.h for the rule,
// cascade/AoTwins.h for the definitions and CPU twins). Geometry only: made once per prepared GI bake (-ao low |
// high by its first light call, after level 0's records; -ao dirt with the preparation, before any light call:
// milestone 39 step 1.2), kept for every later run of the same bake (every lightstyle).
//
//  1. -ao low: ao_near.comp over level 0 (the merge's own segments: a replay of the records when level 0 is
//     cached and recorded, else the same segments traced): the cells' weighted sums, read back and divided here;
//  2. -ao high (M30.1): ao_gather.comp at every luxel's samples (stage A, cascade::ao_sample_points), then at the
//     sub-points of the luxels it flags (stage B, cascade::ao_support_points), integer counts;
//  3. low and high: the field (cascade::ao_field) and its factors per sample, vec4 (F, V, 0, 0), uploaded for
//     ao_compose.comp, which replaces compose.comp in the final composition of every run with -ao low | high;
//  4. -ao dirt (milestones 31, 31.1): ao_dirt.comp at one point per luxel (cascade::ao_dirt_points: an invalid
//     luxel at its dirt point), unturned, the quantised nearest-hit distances summed: the openness per luxel, then
//     the linear factor (cascade::ao_dirt_linear_factor), which the bake's output carries once (BakeOutput::luxel_factor) for
//     the lighting pipeline to apply after the fit. Dirt does not touch the composition or the fit's samples.
// The lightmap fit's samples take the same definition on the host (collect_fit_values: AoFitInputs).

#include <baker/KernelPipelines.h>
#include <baker/VulkanContext.h>
#include <baker/VulkanResources.h>
#include <baker/kernels/CascadeKernel.h>

#include <bvh/BvhTypes.h>
#include <cascade/AmbientOcclusion.h>
#include <cascade/CascadeLayout.h>
#include <cascade/AoTwins.h>
#include <scene/FitSampling.h>
#include <scene/BakeResult.h>
#include <scene/SampleScene.h>

#include <math/vec.h>

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <vector>

namespace hlradc::baker {

struct BakeBuffers;
class TimedSubmitter;

/// What a GI bake keeps for ambient occlusion (VkBaker::Impl::PreparedBake::ao); empty until made.
struct AoState {
    std::optional<cascade::AoField> field;
    std::vector<float> cell_v;             ///< -ao low: V per level-0 cell (VkBaker::last_ao_cells).
    std::vector<float> point_v;            ///< -ao high: V per point, stage A then B; dirt: the openness (VkBaker::last_ao_points).
    std::optional<StorageBuffer> factors;  ///< Low and high: vec4 (F, V, 0, 0) per sample.
    std::vector<float> luxel_factor;       ///< Dirt: the linear factor per scene luxel (moved to BakeOutput::luxel_factor).
    /// Dirt: the factor per point of the fit's layout last seen (moved to BakeOutput::luxel_factor_at_fit_points; dirt_fit_values).
    const scene::FitSampleLayout* fit_factor_layout{nullptr};
    std::size_t fit_factor_points{0};
    std::vector<float> fit_factor;
    bool made{false};
    std::optional<DescriptorPool> pool;    ///< The composition's set (and ao_near's, while it runs).
    VkDescriptorSet compose{};             ///< ao_compose.comp over BakeBuffers' direct, indirect, cells, output.
    std::uint64_t points{0};               ///< -ao high: the points traced, and their rays.
    std::uint64_t rays{0};
    double near_ms{0.0}, gather_ms{0.0};   ///< GPU time of the two passes.
    /// The fit's samples' V for the layout last seen (ao_fit_inputs).
    const scene::FitSampleLayout* fit_layout{nullptr};
    std::size_t fit_sample_count{0};
    std::vector<float> fit_v;

    [[nodiscard]] bool ready() const noexcept { return made; }
};

/// The kernels the pass runs (VkBaker::Impl's, created on first use): `near` for -ao low, `gather` for -ao high,
/// `dirt` for -ao dirt.
struct AoKernels {
    const KernelPipelines* near;
    const KernelPipelines* gather;
    const KernelPipelines* dirt;
    const KernelPipelines& compose;
};

/// Makes `ao` for the prepared geometry (see the header). `cache`: ao_near's hit-record mode for level 0
/// (RecordMode::Replay when level 0's records exist, else Off). Bounded submissions; GPU time added to `ao`.
[[nodiscard]] std::expected<void, scene::BakeError> prepare_ao(const VulkanContext& context, const AoKernels& kernels,
                                                               const cascade::AoSettings& settings, const scene::SampleScene& sample_scene,
                                                               const cascade::CascadeLayout& layout, const bvh::Bvh& bvh,
                                                               const BakeBuffers& buffers, RecordMode cache, TimedSubmitter& gpu,
                                                               std::uint64_t max_segments_per_submission, std::uint64_t max_threads,
                                                               AoState& ao);

/// An ao_compose.comp set over these buffers and the factors (a batch's interleaved direct and indirect).
[[nodiscard]] VulkanExpected<VkDescriptorSet> allocate_ao_compose_set(const DescriptorPool& pool, const KernelPipelines& compose,
                                                                      VkBuffer direct, VkBuffer indirect, VkBuffer cells, VkBuffer output,
                                                                      const AoState& ao);

/// ao_compose.comp over samples [0, luxel_count) in chunks (compose's record_compose, with -ao).
void record_ao_compose(VkCommandBuffer cb, const KernelPipelines& compose, VkDescriptorSet set, const math::Vec3& ambient,
                       std::uint64_t luxel_count, std::size_t cell_count, std::uint64_t per_dispatch, std::uint32_t styles = 1,
                       std::uint32_t style = 0);

/// -ao dirt (milestone 31.1): the factor at every point of `layout` (BakeOutput::luxel_factor_at_fit_points): a centre its
/// luxel's, a sample its face's luxels' read through its stencil (scene::read_fit_stencil). On the host, once per
/// layout, kept in `ao`.
void dirt_fit_values(const scene::FitSampleLayout& layout, AoState& ao);

/// What the fit's sample assembly needs (collect_fit_values): the settings, the field, V per sample of `layout`.
struct AoFitInputs {
    const cascade::AoSettings& settings;
    const cascade::AoField& field;
    std::span<const float> sample_v;
};
[[nodiscard]] AoFitInputs ao_fit_inputs(const cascade::AoSettings& settings, AoState& ao, const scene::FitSampleLayout& layout);

}  // namespace hlradc::baker
