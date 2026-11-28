#pragma once

// Internal: box-integrated direct light at shadow kinks (shadow anti-aliasing; kernels in
// baker/kernels/ShadowAaKernel.h). After a direct pass has written a style's E_direct (before any
// reconstruction), detect_shadow_kinks flags the luxels next to a kink in it (shadow_kinks.comp) and reads
// the flags back; refine_shadow_aa re-evaluates the luxels it is given (the flagged ones, less those the
// lightmap fit gives their value: milestone 18) over a box of their surface (shadow_aa.comp), in bounded
// submissions. Two stages the caller sequences (milestone 39 step 1.3; before, one pass with a callback in the
// middle). Deterministic: the flags and the list depend only on the values, every refined luxel writes its own
// value in a fixed order.

#include "DirectPass.h"

#include <baker/KernelPipelines.h>
#include <baker/VkBaker.h>
#include <baker/VulkanResources.h>
#include <baker/kernels/ShadowAaKernel.h>

#include <math/vec.h>
#include <scene/BakeResult.h>
#include <scene/PhotometricPolicy.h>
#include <scene/SampleScene.h>

#include <array>
#include <cstdint>
#include <expected>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace hlradc::baker {

/// What the anti-aliasing pass needs of a scene, uploaded once per bake.
struct ShadowAaInputs {
    /// uint per scene luxel: 1 if it may be flagged (valid and not a footprint luxel, or invalid and
    /// footprint-sampled; a continued luxel's box lies in its neighbour's chart plane,
    /// baker::shadow_aa_chart), 2 if it is only a neighbour of the kink test (a valid footprint luxel), else 0.
    StorageBuffer eligible;
    StorageBuffer chart_steps;  ///< vec4 step_u, step_v per chart.
    StorageBuffer faces;     ///< scene::pack_faces (face rectangles).
    StorageBuffer folds;        ///< GpuShadowAaFold[] (baker/ShadowAaFolds.h).
    StorageBuffer footprints;   ///< uint per scene luxel: pack_shadow_aa_footprint or kNoShadowAaFootprint.
    std::vector<std::uint32_t> luxel_chart;  ///< Per scene luxel: its chart.
    std::vector<std::uint32_t> luxel_fold;   ///< Per scene luxel: its fold record, or kNoShadowAaFold.
    VkDeviceSize irradiance_bytes{};  ///< Includes the appended sub-samples.
    std::uint64_t luxel_count{0};            ///< Scene luxels (the sample scene's first ones).
};

[[nodiscard]] VulkanExpected<ShadowAaInputs> prepare_shadow_aa(const VulkanContext& context, const scene::SampleScene& sample_scene);

/// One GPU submission (record callback), returning its GPU time; TimedSubmitter's or run_commands'.
using ShadowAaSubmit = std::function<std::expected<double, scene::BakeError>(const std::function<void(VkCommandBuffer)>&)>;

/// What detect_shadow_kinks found: the luxels next to a shadow kink, and the pass's GPU time.
struct ShadowKinks {
    std::vector<std::uint32_t> luxels;  ///< Flagged, ascending (scene luxels).
    double gpu_ms{0.0};
};

/// Pass 1 over `irradiance` (the style's E_direct, vec4 per sample of the sample scene, not reconstructed yet): the
/// shadow-edge flags (second differences above VkBakerSettings::shadow_aa_threshold output levels), read back. None
/// when the anti-aliasing is off or the scene has no luxels.
[[nodiscard]] std::expected<ShadowKinks, scene::BakeError> detect_shadow_kinks(const VulkanContext& context, const KernelPipelines& kinks,
                                                                             const ShadowAaInputs& geometry, VkBuffer luxels, VkBuffer irradiance,
                                                                             scene::PhotometricProfile profile, const VkBakerSettings& settings,
                                                                             std::uint64_t per_dispatch, const ShadowAaSubmit& submit);

/// Pass 2: the luxels of `refine` (ascending, scene luxels) re-evaluated in `irradiance` over a box of their surface.
/// `direct` is the direct pass's binding array with `irradiance` as its output (binding 4); `push` carries the light,
/// emitter and node counts and the ambient the direct pass used; `rays_per_point` the worst-case shadow rays of one
/// point (lights + the visibility points of the texture lights), for the submission bound. Returns its GPU time.
[[nodiscard]] std::expected<double, scene::BakeError> refine_shadow_aa(const VulkanContext& context, const KernelPipelines& shadow_aa,
                                                                       const ShadowAaInputs& geometry, VkBuffer irradiance,
                                                                       const std::array<BufferBinding, kDirectKernel.binding_count>& direct,
                                                                       const DirectPushConstants& push, scene::PhotometricProfile profile,
                                                                       const VkBakerSettings& settings, std::uint64_t rays_per_point,
                                                                       std::uint64_t per_dispatch, const ShadowAaSubmit& submit,
                                                                       std::span<const std::uint32_t> refine);

/// Writes `values` (luxel, linear irradiance; w = 0) into `irradiance` (vec4 per sample) in one submission.
[[nodiscard]] std::expected<double, scene::BakeError> patch_luxel_values(const VulkanContext& context, VkBuffer irradiance,
                                                                         std::span<const std::pair<std::uint32_t, math::Vec3>> values,
                                                                         const ShadowAaSubmit& submit);

}  // namespace hlradc::baker
