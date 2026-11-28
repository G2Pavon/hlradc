#pragma once

// Internal: the state of a VkBaker (its device, kernels, settings and last statistics) and the steps of its
// bakes, shared by the direct path (VkBaker.cpp), the GI path (VkBakerLight.cpp, VkBakerLightBatch.cpp) and the
// lightstyles (VkBakerStyles.cpp).

#include "DirectFamilyProfile.h"
#include "DirectPass.h"
#include "FitSamples.h"
#include "ReconstructionPass.h"
#include "ShadowAaPass.h"

#include <baker/KernelPipelines.h>
#include <baker/VkBaker.h>
#include <baker/kernels/CascadeKernel.h>

#include <array>
#include <functional>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace hlradc::scene {
class StageClock;  // scene/StageClock.h
}  // namespace hlradc::scene

namespace hlradc::baker {

struct AoState;  // AoPass.h
struct BatchBuffers;     // BakeResources.h
class TimedSubmitter;  // PreparedBake.h
struct RecordPassState;  // LightSteps.h

struct VkBaker::Impl {
    Impl(VulkanContext context, KernelPipelines direct, DescriptorPool pool) noexcept;

    // The bake's steps (VkBaker.cpp, VkBakerLight.cpp, VkBakerLightBatch.cpp, VkBakerStyles.cpp; milestone 33 step 2.2:
    // private to the baker, out of baker/VkBaker.h). The public VkBaker entries call them.
    std::expected<scene::BakeResult, scene::BakeError> bake_direct(const scene::SampleScene& sample_scene);
    // bake_direct's steps (VkBaker.cpp; milestone 33 step 4.1), on its device state.
    struct DirectBake;
    std::expected<void, scene::BakeError> prepare_direct(const scene::SampleScene& sample_scene, DirectBake& d);
    std::expected<void, scene::BakeError> run_direct_submissions(const scene::SampleScene& sample_scene, DirectBake& d);
    std::expected<void, scene::BakeError> run_shadow_aa(const scene::SampleScene& sample_scene, DirectBake& d);
    std::expected<void, scene::BakeError> collect_direct_fit(const scene::SampleScene& sample_scene, DirectBake& d, scene::BakeResult& result);
    std::expected<scene::BakeResult, scene::BakeError> bake_bounced(const scene::SampleScene& sample_scene);
    // The GI bake in two parts (VkBakerLight.cpp): the geometry, prepared once, and one light call
    // (the lights, texture lights, sky and ambient of `light`, a style layer of the prepared scene).
    struct PreparedBake;
    std::expected<std::unique_ptr<PreparedBake>, scene::BakeError> prepare_bake(const scene::SampleScene& sample_scene);
    std::expected<void, scene::BakeError> upload_style_sources(PreparedBake& gi, const scene::BakeScene& light);
    std::expected<scene::BakeResult, scene::BakeError> light_style(PreparedBake& gi, const scene::BakeScene& light);
    /// One light call for `lights.size()` (2..kMaxBatchStyles) style layers at once: their
    /// direct passes and compositions separately, the cascade gathers shared (see BatchBuffers).
    std::expected<std::vector<scene::BakeResult>, scene::BakeError> light_batch(PreparedBake& gi, BatchBuffers& batch,
                                                                              std::span<const scene::BakeScene> lights);
    /// A light call cut where the fit's layout is placed (milestone 39 step 2.6): light_style and light_batch are their start
    /// (the direct light, the first style's kinks, the layout placed from them) then the rest (the fit's first pass, the
    /// kinks refined, the other styles' direct light, the bounces, the composition, the fit's samples). A bake starts its
    /// first light call with its preparation (StylesBake), so the fit's plan can be prepared while the rest runs, as it was
    /// until milestone 39. What the start leaves for the rest:
    struct StyleCallDirect;
    struct BatchCallDirect;
    struct CallDeleter {
        void operator()(StyleCallDirect* call) const noexcept;  // VkBakerLight.cpp
        void operator()(BatchCallDirect* call) const noexcept;  // VkBakerLightBatch.cpp
    };
    using StyleCallPtr = std::unique_ptr<StyleCallDirect, CallDeleter>;
    using BatchCallPtr = std::unique_ptr<BatchCallDirect, CallDeleter>;
    std::expected<StyleCallPtr, scene::BakeError> light_style_direct(PreparedBake& gi, const scene::BakeScene& light);
    std::expected<scene::BakeResult, scene::BakeError> light_style_rest(PreparedBake& gi, const scene::BakeScene& light, StyleCallDirect& call);
    /// Of the rest, the direct light's (the first pass, the kinks refined, the other styles' direct light); once.
    std::expected<void, scene::BakeError> light_style_direct_rest(PreparedBake& gi, const scene::BakeScene& light, StyleCallDirect& call);
    std::expected<void, scene::BakeError> light_batch_direct_rest(PreparedBake& gi, BatchBuffers& batch, std::span<const scene::BakeScene> lights,
                                                                  BatchCallDirect& call);
    std::expected<BatchCallPtr, scene::BakeError> light_batch_direct(PreparedBake& gi, BatchBuffers& batch, std::span<const scene::BakeScene> lights);
    std::expected<std::vector<scene::BakeResult>, scene::BakeError> light_batch_rest(PreparedBake& gi, BatchBuffers& batch,
                                                                                   std::span<const scene::BakeScene> lights, BatchCallDirect& call);
    // What light_style and light_batch share (LightSteps.cpp; milestone 33 step 4.6).
    void begin_run_stats(const PreparedBake& gi);
    void start_record_pass(PreparedBake& gi, TimedSubmitter& gpu, RecordPassState& records);
    std::expected<void, scene::BakeError> finish_record_pass(PreparedBake& gi, RecordPassState& records);
    /// The run's direct pass (no ambient) for `light`; the last submission runs `finish` (reconstruct, then the run's
    /// copy or pack of E_direct) when no anti-aliasing follows. Returns the pass's push constants.
    std::expected<DirectPushConstants, scene::BakeError> run_direct_pass(PreparedBake& gi, const scene::BakeScene& light, TimedSubmitter& gpu,
                                                                         const std::function<void(VkCommandBuffer)>& finish);
    /// What anti_alias_direct leaves: the style's kinks (flagged luxels) and, with the fit, its first pass.
    struct AntiAliasedDirect {
        std::vector<std::uint32_t> kinks;
        std::vector<math::Vec3> first_pass;
    };
    /// The shadow anti-aliasing after it (ShadowAaPass.h), as stages (milestone 39 step 1.3): the kinks; with the fit
    /// (`fit`), the bake's layout placed (place_fit_samples) and the style's first pass
    /// (fit_first_pass); the kinks it leaves refined.
    std::expected<AntiAliasedDirect, scene::BakeError> anti_alias_direct(PreparedBake& gi, const scene::BakeScene& light, TimedSubmitter& gpu,
                                                                         const DirectPushConstants& push, bool fit, FitCollectReport& first_pass_times,
                                                                         double& first_pass_ms);
    /// anti_alias_direct in its two parts (milestone 39 step 2.6: a light call may be cut between them): the kinks of the
    /// style's E_direct, the bake's layout placed from them (with the fit) ...
    std::expected<std::vector<std::uint32_t>, scene::BakeError> find_kinks(PreparedBake& gi, TimedSubmitter& gpu, bool fit,
                                                                           FitCollectReport& first_pass_times, double& first_pass_ms);
    /// ... then the style's first pass (with the fit) and the kinks it leaves refined.
    std::expected<AntiAliasedDirect, scene::BakeError> anti_alias_kinks(PreparedBake& gi, const scene::BakeScene& light, TimedSubmitter& gpu,
                                                                        const DirectPushConstants& push, bool fit, std::vector<std::uint32_t> kinks,
                                                                        FitCollectReport& first_pass_times, double& first_pass_ms);
    /// The lightmap fit's sample layout of the bake (FitSamples.h), placed once, at this one site (milestone 39 step 1.3):
    /// its refined cells from the bake's first style's kinks (`kink_luxels`; none without the anti-aliasing), then the layout.
    /// Later calls of the bake return it.
    FitSamples& place_fit_samples(const scene::SampleScene& sample_scene, std::span<const std::uint32_t> kink_luxels, FitCollectReport* times);
    /// What fit_first_pass returns: the style's first-pass values, and the kinks the anti-aliasing still refines.
    struct FirstPass {
        std::vector<math::Vec3> direct;
        std::vector<std::uint32_t> refine;
    };
    /// The fit's first pass of a style, between the anti-aliasing's two passes (milestone 18 step 1.B'): the first-pass
    /// samples of the placed layout `samples` evaluated with the style's light data (`gpu`), then each of `kink_luxels` whose
    /// cell the fit samples in full given the mean of its sub-points in `irradiance` (patch_luxel_values).
    std::expected<FirstPass, scene::BakeError> fit_first_pass(const scene::SampleScene& sample_scene, const scene::BakeScene& light, FitSamples& samples,
                                                              std::span<const std::uint32_t> kink_luxels, const FitEvalInputs& gpu, VkBuffer irradiance,
                                                              const ShadowAaSubmit& submit, FitCollectReport& times);
    /// One submission: `finish` after the work before it (the anti-aliased E_direct's reconstruction and copy or pack).
    std::expected<void, scene::BakeError> finish_direct(TimedSubmitter& gpu, const std::function<void(VkCommandBuffer)>& finish);
    /// The fit's samples of one style of the run (its slot `slot`; FitSamples.h): the indirect light per sample
    /// (the output less `direct_light` and the floor), the layout (placed here when no anti-aliasing placed it), the
    /// census, the AO and dirt inputs, then collect_fit_values with the style's light view (`view`) and early first pass (`first_pass_direct`) over
    /// the style's `output` (every sample). Returns the values, one per point of the layout (keep_fit_values stores them).
    std::expected<std::vector<math::Vec3>, scene::BakeError> collect_style_fit(PreparedBake& gi, const scene::BakeScene& light,
                                                                               std::span<const math::Vec3> output, std::span<const math::Vec3> direct_light,
                                                                               bool ao, const StyleLightView& view,
                                                                               std::span<const math::Vec3> first_pass_direct, std::size_t slot,
                                                                               FitCollectReport& fit_times);
    /// A style's fit values into its result: alone (BakeResult::fit_values) in a bake of styles with bounces, else as
    /// whole points of the bake's layout (BakeResult::fit_points).
    void keep_fit_values(scene::BakeResult& result, std::vector<math::Vec3> values) const;
    std::expected<void, scene::BakeError> prepare_ao_state(PreparedBake& gi, TimedSubmitter& gpu, RecordMode level0);
    // light_style's own steps (VkBakerLight.cpp; milestone 33 step 4.6): the per-bounce statistics and next E_src, the final
    // composition, the fit samples.
    std::expected<void, scene::BakeError> bounce_statistics(PreparedBake& gi, TimedSubmitter& gpu, std::uint32_t bounce);
    std::expected<void, scene::BakeError> next_source(PreparedBake& gi, TimedSubmitter& gpu, std::uint32_t bounce);
    std::expected<void, scene::BakeError> compose_run_output(PreparedBake& gi, const scene::BakeScene& light, bool ao, TimedSubmitter& gpu);
    std::expected<std::vector<math::Vec3>, scene::BakeError> collect_run_fit(PreparedBake& gi, const scene::BakeScene& light,
                                                                             std::span<const math::Vec3> output, std::span<const math::Vec3> first_pass_direct,
                                                                             const FitCollectReport& first_pass_times, double first_pass_ms, bool ao,
                                                                             TimedSubmitter& gpu);
    // light_batch's own steps (VkBakerLightBatch.cpp; milestone 33 step 4.6): the last bounce's readback (indirect-luxel
    // counts), the AO composition set, the per-style compositions and readbacks, the per-style fit samples.
    std::expected<void, scene::BakeError> batch_last_bounce(PreparedBake& gi, BatchBuffers& batch, std::span<const scene::BakeScene> lights,
                                                            TimedSubmitter& gpu, std::uint32_t bounce, std::vector<std::size_t>& indirect_luxels);
    struct BatchDirect;
    /// One style's direct light in a batch, in two parts: its start (upload, direct pass, kinks: the bake's layout placed
    /// from the first style's) and its finish (the anti-aliasing's rest, the packing into the batch, the kept E_direct).
    struct BatchStyleStart {
        DirectPushConstants push;
        std::vector<std::uint32_t> kinks;
    };
    std::expected<BatchStyleStart, scene::BakeError> batch_style_start(PreparedBake& gi, BatchBuffers& batch, std::span<const scene::BakeScene> lights,
                                                                      TimedSubmitter& gpu, bool fit, BatchDirect& out, std::uint32_t st);
    std::expected<void, scene::BakeError> batch_style_finish(PreparedBake& gi, BatchBuffers& batch, std::span<const scene::BakeScene> lights,
                                                             TimedSubmitter& gpu, bool fit, BatchDirect& out, std::uint32_t st, BatchStyleStart& started);
    std::expected<void, scene::BakeError> keep_batch_direct(PreparedBake& gi, TimedSubmitter& gpu, BatchDirect& out, std::uint32_t st);
    std::expected<void, scene::BakeError> batch_next_source(PreparedBake& gi, BatchBuffers& batch, std::uint32_t styles, TimedSubmitter& gpu, std::uint32_t bounce);
    std::expected<void, scene::BakeError> make_batch_ao_compose(PreparedBake& gi, BatchBuffers& batch);
    std::expected<std::vector<scene::BakeResult>, scene::BakeError> compose_batch_outputs(PreparedBake& gi, BatchBuffers& batch,
                                                                                          std::span<const scene::BakeScene> lights,
                                                                                          TimedSubmitter& gpu, bool ao);
    /// Each style's fit values (collect_style_fit), in slot order.
    std::expected<std::vector<std::vector<math::Vec3>>, scene::BakeError> collect_batch_fit(PreparedBake& gi, std::span<const scene::BakeScene> lights,
                                                            std::span<const scene::BakeResult> results,
                                                            std::span<const std::vector<math::Vec3>> style_direct,
                                                            std::span<const std::vector<math::Vec3>> style_first_pass,
                                                            const FitCollectReport& first_pass_times, double first_pass_ms, double keep_direct_ms, bool ao);
    /// -ao dirt's factor (AoPass.h) with the bake's preparation, before the first light call (milestone 39 step 1.2): it
    /// depends on the geometry alone. No-op without -ao dirt. Its stages are added to `stages`.
    std::expected<void, scene::BakeError> prepare_dirt(PreparedBake& gi, std::vector<scene::StageTime>& stages);
    std::expected<void, scene::BakeError> prepare_ao_after_bounces(PreparedBake& gi, TimedSubmitter& gpu);
    /// Level n's merge in `bounce` (record pass first when its records are not made), with `kernel` on `level_set`;
    /// `styles` > 1: a batch's, its segments weighed 1 + (styles - 1) / 4 per submission.
    std::expected<void, scene::BakeError> merge_level(PreparedBake& gi, TimedSubmitter& gpu, const RecordPassState& records, const KernelPipelines& kernel,
                                                      VkDescriptorSet level_set, std::uint32_t n, std::uint32_t bounce, std::uint32_t styles);
    // The GI bake of a scene's styles (StylesBake, VkBakerStyles.cpp; milestone 33 step 4.1, pulled since milestone 39
    // step 2.2): one preparation (the sample scene, prepare_bake, prepare_dirt), the schedule, then a light call per
    // style or batch.
    struct LightCalls;
    struct StylesPlan;
    std::expected<StylesPlan, scene::BakeError> plan_style_batches(LightCalls& calls);
    /// One light call of the schedule (`styles_of_run`) begun: its direct stage run (milestone 39 step 2.6).
    struct BegunCall;
    std::expected<BegunCall, scene::BakeError> begin_light_call(LightCalls& calls, StylesPlan& plan, const std::vector<std::size_t>& styles_of_run);
    /// ... its direct light ended (no-op when it was) ...
    std::expected<void, scene::BakeError> end_direct_light(LightCalls& calls, StylesPlan& plan, BegunCall& call);
    /// ... and ended: the rest of it, its styles' results and statistics.
    std::expected<LitStyles, scene::BakeError> end_light_call(LightCalls& calls, StylesPlan& plan, BegunCall& call);
    /// What the bake holds once (BakeOutput without results): with -ao dirt, the factor moved out of `ao` (milestone 38
    /// step 1.1).
    scene::BakeOutput bake_output(AoState& ao) const;
    [[nodiscard]] std::expected<void, scene::BakeError> check_settings() const;
    /// What the last bake left for the accessors (its statistics, its census), cleared when the next one starts work.
    void clear_last_results();

    VulkanContext context;
    KernelPipelines direct;  ///< direct_lighting.comp, one variant per photometric profile.
    DescriptorPool pool;     ///< The direct-only bake's descriptor set.
    std::uint32_t dispatch_cap{0};
    VkBakerSettings settings{};
    VkBakeStats stats{};
    std::vector<VkBakeStats> style_stats;  ///< Per style of the last bake_styles with GI.
    // Created on first use (a device without the cascade kernels' resources can still bake direct
    // lighting; scenes without invalid luxels, footprints or edge cells never create theirs).
    std::optional<KernelPipelines> cascade;    ///< cascade.comp MERGE, one variant per RecordMode.
    std::optional<KernelPipelines> cascade_record;  ///< cascade.comp RECORD_ONLY, one variant per record format.
    std::optional<KernelPipelines> compose;    ///< compose.comp
    /// Optional baked ambient occlusion (milestone 30, AoPass.h), created on first use: ao_near.comp (the MERGE
    /// variants, cascade_merge_variant), ao_gather.comp (-ao high), ao_dirt.comp (-ao dirt), ao_compose.comp.
    std::optional<KernelPipelines> ao_near, ao_gather, ao_dirt, ao_compose;
    /// cascade.comp MERGE for `styles` interleaved lightstyles (index = styles, 2..kMaxBatchStyles),
    /// one variant per RecordMode; created on first use.
    std::array<std::optional<KernelPipelines>, kMaxBatchStyles + 1> cascade_batch;
    std::optional<KernelPipelines> interleave;       ///< style_interleave.comp
    std::optional<KernelPipelines> kinks;      ///< shadow_kinks.comp (shadow anti-aliasing)
    std::optional<KernelPipelines> shadow_aa;       ///< shadow_aa.comp, one variant per photometric profile
    std::vector<std::uint32_t> last_kink_luxels;  ///< The last light call's first style's kinks (tests); empty without the anti-aliasing.
    std::vector<float> last_ao_cells;   ///< VkBaker::last_ao_cells (milestone 30).
    std::vector<float> last_ao_points;  ///< VkBaker::last_ao_points (milestone 30).
    /// The working state of the bake in progress (milestone 35 step 3.1): what a bake decides once and its later
    /// styles and runs read. It lives from a bake's start to its return (BakeScope), so no bake reads another's. Only
    /// the layout leaves it, moved into the bake's output (StylesBake::finish).
    struct BakeState {
        /// The lightmap fit's refined cells (FitSamples.h), decided by the bake's first style.
        std::optional<std::vector<std::uint8_t>> fit_refined;
        /// ... and its sample layout (FitSamples.h), built by the first collection and kept for the others.
        std::optional<FitSamples> fit_samples;
        /// A bake of styles with bounces (StylesBake): one layout for every style, so each style reports its
        /// values alone (BakeResult::fit_values) and the output the layout once (BakeOutput::fit_layout; milestone 39
        /// step 1.1). Otherwise whole points (BakeResult::fit_points).
        bool fit_values_only{false};
        /// The styles of the current light call in slot order (indices into bake_styles' `styles`; empty: style 0).
        std::vector<std::size_t> run_styles;
    };
    BakeState current;
    /// A bake's scope: a fresh BakeState while it lives, none after it.
    class BakeScope {
    public:
        explicit BakeScope(Impl& impl) : impl_(impl) { impl_.current = BakeState{}; }
        BakeScope(const BakeScope&) = delete;
        BakeScope& operator=(const BakeScope&) = delete;
        BakeScope(BakeScope&&) = delete;
        BakeScope& operator=(BakeScope&&) = delete;
        ~BakeScope() { impl_.current = BakeState{}; }

    private:
        Impl& impl_;
    };
    /// The fit samples' census (VkBaker::collect_fit_census; milestone 24 phase 0.1): whether the bakes
    /// collect it, and the last bake's.
    bool fit_census_on{false};
    bool fit_census_values{false};  ///< ... and keeps the first style's per-sample values (milestone 25 W1).
    FitCensus fit_census;
    /// Keeps the bake's first style's flags (scene luxels) for the census; no-op when it is off.
    void note_fit_flags(std::span<const std::uint32_t> flagged, std::size_t luxel_count);
    /// Makes the collection timed by `times` add the style in slot `slot` of the run to the census; no-op when it is off.
    void census_into(FitCollectReport& times, std::size_t slot) noexcept;
    std::optional<KernelPipelines> footprint_mean;  ///< footprint_mean.comp
    std::optional<KernelPipelines> dilate;     ///< luxel_dilate.comp
    std::optional<KernelPipelines> edge_consensus;  ///< edge_consensus.comp, one variant per EdgeConsensusPass.
    /// VkBaker::profile_direct_family: installed in the context while it is set (DirectFamilyProfile.h).
    std::optional<DirectFamilyProfile> direct_family;

    /// Creates `slot` from `kernel` and `variants` if it does not exist yet.
    [[nodiscard]] std::expected<void, scene::BakeError> ensure(std::optional<KernelPipelines>& slot,
                                                               const KernelInterface& kernel,
                                                               std::span<const KernelVariant> variants = {});
    /// The cascade and composition kernels; fails if the device allows too few storage buffers.
    [[nodiscard]] std::expected<void, scene::BakeError> ensure_gi_kernels();
    /// The cascade kernel for `styles` interleaved lightstyles and the style packer.
    [[nodiscard]] std::expected<void, scene::BakeError> ensure_batch_kernels(std::uint32_t styles);
    /// The ambient-occlusion kernels (AoPass.h): ao_near for -ao low, ao_gather for -ao high, ao_dirt for -ao dirt,
    /// and ao_compose.
    [[nodiscard]] std::expected<void, scene::BakeError> ensure_ao_kernels(cascade::AoMode mode);
    /// The shadow anti-aliasing kernels (shadow_kinks, shadow_aa).
    [[nodiscard]] std::expected<void, scene::BakeError> ensure_shadow_aa_kernels();
    /// The kernels of the reconstruction passes `needs` asks for.
    [[nodiscard]] std::expected<ReconstructionPass::Kernels, scene::BakeError> reconstruction_kernels(
        const ReconstructionPass::Needs& needs);
    /// The reconstruction of `targets` (vec4 buffers, one entry per sample of `sample_scene`).
    [[nodiscard]] std::expected<ReconstructionPass, scene::BakeError> prepare_reconstruction(
        const scene::SampleScene& sample_scene, VkBuffer faces, VkBuffer luxels, std::span<const VkBuffer> targets);
    /// Invocations one dispatch of a kernel with this workgroup size may have (the device's
    /// workgroup-count limit).
    [[nodiscard]] std::uint64_t max_threads(std::uint32_t workgroup_size) const noexcept;
    /// `per_dispatch` limited by the test cap (limit_items_per_dispatch) when it is set.
    [[nodiscard]] std::uint64_t capped(std::uint64_t per_dispatch) const noexcept;
};

}  // namespace hlradc::baker
