#pragma once

// Internal: the point samples of the lightmap fit (milestone 17 step 4.2b; scene/LightmapFitStage.h,
// milestone 17, section 14), collected after a style's bake.
//
// Refined cells (where light varies within a luxel, or the luxel is not a plain sample of its own
// face): the luxels the shadow anti-aliasing flagged this style, footprint luxels, invalid and
// continued luxels, and cells whose lattice point is not visible while some sub-point is; plus one
// ring of their neighbours on the face. Their visible 4 x 4 sub-points (FitTopology::cell_visible) are
// evaluated by direct_lighting.comp as samples of their own (position, the face's normal, the cell's
// shading normal and candidate sets), weight 1 each; a small face's fine points (FitTopology) the
// same, weight 16 / 256. Every other cell with a visible lattice point is one sample there, weight 16,
// whose value is the luxel's output. A sample's value = its direct light + the luxel indirect light
// read bilinearly over its face's rectangle at the point (`indirect`, empty: none) + the ambient.
// Adaptive (`smooth_levels` > 0, milestone 17 step 4.2d): a cell refined for geometry alone (not where
// the light varies: corners cannot see a shadow's corner inside a cell) evaluates its four corner
// sub-points first; when its corners' values (with their indirect light) differ by less than
// smooth_levels output levels on every channel, its other sub-points' direct light is bilinear between
// the corners' instead of evaluated. The layout never changes, only how values are obtained.

#include "DirectPass.h"

#include <baker/FitCensus.h>
#include <baker/KernelPipelines.h>
#include <baker/VkBaker.h>
#include <baker/VulkanResources.h>
#include <math/vec.h>
#include <scene/BakeScene.h>
#include <scene/FitSampling.h>
#include <scene/GpuTypes.h>
#include <scene/SampleScene.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace hlradc::baker {

// Where the samples lie is scene policy (scene/FitSampling.h); the baker packs and evaluates them.
using scene::build_fit_sample_layout;
using scene::fit_cell_means;
using scene::fit_refined_cells;
using scene::FitSampleLayout;
using scene::kFitRefinedGeometry;
using scene::kFitRefinedLight;

/// The GPU inputs a style's bake already holds: its BVH, and the style's light data (its lights,
/// texture lights and candidate-set tables, DirectPass.h: the samples are evaluated with the buffers
/// the luxels' own pass reads, milestone 24 step S1).
struct FitEvalInputs {
    VkBuffer nodes{VK_NULL_HANDLE};
    VkBuffer triangles{VK_NULL_HANDLE};
    StyleLightView style;
    std::uint32_t node_count{0};
};

/// Where a collection's time went (host: choosing and packing the samples, the indirect light; gpu:
/// uploads, the direct pass and its readback).
struct FitCollectReport {
    double host_ms{0.0};
    double gpu_ms{0.0};
    std::size_t evaluated{0};  ///< Samples the GPU evaluated (the others were interpolated).
    VkBakeStats::FitCollectTimes detail;  ///< By piece (milestone 18 step 1.0); inputs_ms is the caller's.
    /// The census (milestone 24 phase 0.1; baker/FitCensus.h) a collection adds its style to, or null
    /// (the default: nothing is counted), and that style's index.
    FitCensus* census{nullptr};
    std::size_t census_style{0};
    bool census_values{false};  ///< The census keeps this style's per-sample values (milestone 25 W1).
};


/// A stopwatch read in laps (the collection's pieces, VkBakeStats::FitCollectTimes): the milliseconds since
/// the last reading, or since it was made.
class LapTimer {
public:
    [[nodiscard]] double ms() noexcept {
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double, std::milli>(now - last_).count();
        last_ = now;
        return elapsed;
    }
    void restart() noexcept { last_ = std::chrono::steady_clock::now(); }

private:
    std::chrono::steady_clock::time_point last_{std::chrono::steady_clock::now()};
};

/// Samples of a layout as direct_lighting.comp reads them (pack_fit_samples): each one's GPU form and shading normal.
struct PackedFitSamples {
    std::vector<scene::GpuLuxel> luxels;
    std::vector<scene::GpuShadingNormal> shading;
};

/// What a bake keeps of its fit samples on the device: the first-pass samples' samples for every style of the bake (packed and
/// uploaded by the first; milestone 18 step 1.A). No host copy is kept (milestone 35 step 1.2): the first-pass samples are packed
/// for that one upload, a style's other samples when it evaluates them.
struct FitSampleDevice {
    std::optional<StorageBuffer> first_pass_luxel_buffer;
    std::optional<StorageBuffer> first_pass_shading_buffer;
    /// Kept across the styles and calls of a bake (milestone 24 step S1), each made on first use: the
    /// first-pass samples' set indices (the same for every style that has candidate sets), one zero per first-pass sample (a style
    /// without sets: every sample reads set 0), the one zero element a style without lights or texture
    /// lights binds, and the evaluation's output and readback buffers while they are large enough.
    std::optional<StorageBuffer> first_pass_emitter_sets;
    std::optional<StorageBuffer> first_pass_light_sets;
    std::optional<StorageBuffer> first_pass_zero_sets;
    std::optional<StorageBuffer> no_sets;
    std::optional<Buffer> out;
    std::optional<Buffer> readback;
};

/// What a bake keeps across its lightstyles: the layout and its samples' device copies.
struct FitSamples {
    FitSampleLayout layout;
    FitSampleDevice device;
};



/// Pass 1 of collect_fit_points alone: the first-pass samples of the bake's layout (built from `refined` when
/// `layout` is not built yet) evaluated for the style `light`, without the indirect light. A bake
/// with the shadow anti-aliasing calls it before its bounces (milestone 18 step 1.B'): the flagged
/// luxels take their cell's sub-point mean (fit_cell_means) instead of the anti-aliasing kernel, and
/// collect_fit_points reuses the values (`first_pass_direct`).
[[nodiscard]] std::expected<std::vector<math::Vec3>, scene::BakeError> evaluate_fit_first_pass(
    const VulkanContext& context, const KernelPipelines& direct, std::uint64_t per_dispatch, std::uint64_t ray_budget,
    const scene::SampleScene& sample_scene, const scene::BakeScene& light, std::span<const std::uint8_t> refined,
    const FitEvalInputs& gpu, FitSamples& samples, FitCollectReport* times = nullptr);


/// The style's fit samples (empty when the scene has no FitTopology), for the cells `refined`
/// (fit_refined_cells; a bake decides them once, from its first style, so every style's samples have
/// one layout and the fit prepares its plan once: scene::prepare_fit). `light` is the style layer
/// (lights, texture lights, ambient, candidate sets), `output` the bake's result per scene luxel,
/// `indirect` its indirect light per scene luxel (empty for a direct-only bake).
/// `direct` is direct_lighting.comp (one variant per profile), `per_dispatch` its invocation cap and
/// `ray_budget` the shadow rays of one submission (VkBakerSettings::max_direct_rays_per_submission).
[[nodiscard]] std::expected<std::vector<scene::FitPoint>, scene::BakeError> collect_fit_points(
    const VulkanContext& context, const KernelPipelines& direct, std::uint64_t per_dispatch, std::uint64_t ray_budget,
    const scene::SampleScene& sample_scene, const scene::BakeScene& light, std::span<const std::uint8_t> refined,
    std::span<const math::Vec3> output, std::span<const math::Vec3> indirect, const FitEvalInputs& gpu,
    FitCollectReport* times = nullptr, FitSamples* cache = nullptr, double smooth_levels = 0.0,
    std::span<const math::Vec3> first_pass_direct = {}, bool footprint_indirect = false);

/// collect_fit_points' values alone, one per point of `layout` (built from `refined` when it is not
/// built yet), in its order: what a bake of styles returns per style, the layout once (scene::BakeResult::fit_values,
/// BakeOutput::fit_layout; milestones 20 step 1.1, 39 step 1.1).
struct AoFitInputs;  // AoPass.h (milestone 30)

/// ... with `ao` (milestone 30, AoPass.h): `indirect` is the luxels' indirect light as the AO composition left it
/// (times F), and each sample's indirect light and ambient follow cascade::ao_fit_sample.
[[nodiscard]] std::expected<std::vector<math::Vec3>, scene::BakeError> collect_fit_values(
    const VulkanContext& context, const KernelPipelines& direct, std::uint64_t per_dispatch, std::uint64_t ray_budget,
    const scene::SampleScene& sample_scene, const scene::BakeScene& light, std::span<const std::uint8_t> refined,
    std::span<const math::Vec3> output, std::span<const math::Vec3> indirect, const FitEvalInputs& gpu, FitSamples& samples,
    FitCollectReport* times = nullptr, double smooth_levels = 0.0, std::span<const math::Vec3> first_pass_direct = {},
    bool footprint_indirect = false, const AoFitInputs* ao = nullptr);


/// `samples` of `layout` (sample indices) packed for the kernel, in their order: each one's luxel moved to its point
/// on its face, a valid plain sample there, with its cell's shading normal (a fine point: its own). A pure function
/// of the layout and the scene: packing a sample when it is uploaded gives what packing every sample once gave.
[[nodiscard]] PackedFitSamples pack_fit_samples(const scene::SampleScene& sample_scene, const FitSampleLayout& layout,
                                                std::span<const std::uint32_t> samples);

/// Builds `samples`' layout from `refined` if it is not built yet (and the scene has a FitTopology).
void ensure_fit_layout(const scene::SampleScene& sample_scene, std::span<const std::uint8_t> refined, FitSamples& samples,
                       FitCollectReport* times = nullptr);

}  // namespace hlradc::baker
