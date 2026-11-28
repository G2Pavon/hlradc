#pragma once

// Internal: recording of direct_lighting.comp (baker/kernels/DirectKernel.h), shared by the
// direct-only bake and the first stage of a GI bake: its texture-light buffers and the bound on the
// shadow rays of one submission.

#include <baker/KernelPipelines.h>
#include <baker/VulkanResources.h>
#include <baker/kernels/DirectKernel.h>

#include <scene/BakeScene.h>
#include <scene/LuxelSample.h>
#include <scene/PhotometricPolicy.h>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace hlradc::baker {

/// One pipeline variant per photometric profile, in profile order (specialization constant
/// kDirectProfileConstantId).
[[nodiscard]] std::vector<KernelVariant> direct_lighting_variants();

/// The texture lights a direct pass reads: the emitters (bindings 5, 6, 7: scene::pack_emitters)
/// and, per sample, the candidates it iterates (bindings 9, 10, 11: scene::resolve_emitter_candidates;
/// the kernel walks a sample's set and knows nothing about how the sets were made), uploaded.
struct DirectEmitters {
    StorageBuffer emitters;
    StorageBuffer vertices;
    StorageBuffer points;
    StorageBuffer sample_sets;    ///< uint per sample: its candidate set.
    StorageBuffer set_offsets;    ///< uint[sets + 1].
    StorageBuffer set_members;    ///< uint: ascending emitter indices.
    /// The point and spot lights' candidate sets (bindings 12, 13, 14: scene::resolve_light_candidates;
    /// M14 phase 3): per sample its set, the set offsets, the members (ascending light indices).
    StorageBuffer light_sample_sets;
    StorageBuffer light_set_offsets;
    StorageBuffer light_set_members;
    std::uint32_t emitter_count{0};  ///< Real emitters (the push constant emitter_count).
    std::uint64_t total_points{0};   ///< Visibility points of all emitters.
    /// Host copies for the submission bound: each sample's set, and each set's visibility points.
    std::vector<std::uint32_t> host_sample_sets;
    std::vector<std::uint64_t> set_points;
};
/// `emitter_source`'s texture lights and candidate sets, and its lights' candidate sets (a scene or
/// one of its style layers), for
/// the samples a baker evaluates (`samples`: the sample scene's luxels, one set index each).
[[nodiscard]] VulkanExpected<DirectEmitters> upload_direct_emitters(const VulkanContext& context,
                                                                    const scene::BakeScene& emitter_source,
                                                                    std::span<const scene::LuxelSample> samples);
/// The same from the samples' set indices (LuxelSample::emitter_set and light_set, in sample order).
[[nodiscard]] VulkanExpected<DirectEmitters> upload_direct_emitters(const VulkanContext& context,
                                                                    const scene::BakeScene& emitter_source,
                                                                    std::span<const std::uint32_t> emitter_sets,
                                                                    std::span<const std::uint32_t> light_sets);

/// The bindings of direct_lighting.comp (DirectKernel.h), in binding order.
[[nodiscard]] std::array<BufferBinding, kDirectKernel.binding_count> direct_bindings(
    VkBuffer nodes, VkBuffer triangles, VkBuffer luxels, VkBuffer lights, VkBuffer output, const DirectEmitters& emitters,
    VkBuffer shading_normals);

// --- A style's light data shared by several sample lists (milestone 24 step S1) ---------------------
//
// Of what the direct kernel reads, only the samples themselves and their set indices (bindings 2, 8, 9,
// 12) depend on which samples are evaluated. The lights, the emitters and the candidate sets' tables
// (bindings 3, 5-7, 10-11, 13-14) are the style's: the lightmap fit evaluates its probes and its other
// samples with the buffers the luxels' own pass uploaded, instead of uploading them again per call.

/// How a sample list indexes a style's candidate sets, as scene::resolve_candidate_sets resolves it:
/// nothing to index (the style has no such light: the kernel reads no set), set 0 for every sample
/// (no candidate sets: every light is a candidate everywhere), or each sample's own set index.
enum class SetIndexing : std::uint8_t { None, All, Own };
[[nodiscard]] SetIndexing sample_sets_kind(std::size_t light_count, const scene::CandidateSets& candidates) noexcept;

/// A style's light data on the device without any sample list's set indices. Non-owning: the buffers
/// are a DirectEmitters' (and its lights') or a StyleLightBuffers's, which must outlive the view's use.
struct StyleLightView {
    VkBuffer lights{VK_NULL_HANDLE};
    VkBuffer emitters{VK_NULL_HANDLE};
    VkBuffer vertices{VK_NULL_HANDLE};
    VkBuffer points{VK_NULL_HANDLE};
    VkBuffer set_offsets{VK_NULL_HANDLE};
    VkBuffer set_members{VK_NULL_HANDLE};
    VkBuffer light_set_offsets{VK_NULL_HANDLE};
    VkBuffer light_set_members{VK_NULL_HANDLE};
    std::uint32_t emitter_count{0};              ///< DirectEmitters::count.
    std::span<const std::uint64_t> set_points;   ///< DirectEmitters::set_points.
};
[[nodiscard]] StyleLightView direct_style_view(VkBuffer lights, const DirectEmitters& emitters) noexcept;

/// The same data owned: `light`'s lights, texture lights and candidate-set tables uploaded without a
/// sample list (a batch's styles after its bounces, whose DirectEmitters the next style replaced).
struct StyleLightBuffers {
    StorageBuffer lights;
    StorageBuffer emitters;
    StorageBuffer vertices;
    StorageBuffer points;
    StorageBuffer set_offsets;
    StorageBuffer set_members;
    StorageBuffer light_set_offsets;
    StorageBuffer light_set_members;
    std::uint32_t count{0};
    std::vector<std::uint64_t> set_points;

    [[nodiscard]] StyleLightView view() const noexcept;
};
[[nodiscard]] VulkanExpected<StyleLightBuffers> upload_direct_style(const VulkanContext& context, const scene::BakeScene& light);

/// direct_bindings for a sample list of its own: the style's data from `style`, the samples' set
/// indices from `sample_sets` (texture lights) and `light_sample_sets`.
[[nodiscard]] std::array<BufferBinding, kDirectKernel.binding_count> direct_bindings(
    VkBuffer nodes, VkBuffer triangles, VkBuffer luxels, VkBuffer output, const StyleLightView& style, VkBuffer sample_sets,
    VkBuffer light_sample_sets, VkBuffer shading_normals);

/// Luxels per submission of the direct pass, as consecutive ranges covering [0, luxel_count). A luxel
/// casts at most one shadow ray per light and per visibility point of each emitter of its candidate
/// set; each submission takes as many luxels as fit `ray_budget` worst-case rays (at least one), so
/// no submission outlasts a driver watchdog. One range when everything fits.
struct SampleRange {
    std::uint64_t first{0};
    std::uint64_t count{0};
};
[[nodiscard]] std::vector<SampleRange> direct_submissions(std::uint64_t luxel_count, std::uint64_t lights,
                                                         const DirectEmitters& emitters, std::uint64_t ray_budget);
/// The same for a sample list of its own (StyleLightView): `kind` and `sample_sets` are its texture
/// lights' set indices (read only when `kind` is Own), `set_points` the sets' visibility points.
[[nodiscard]] std::vector<SampleRange> direct_submissions(std::uint64_t luxel_count, std::uint64_t lights, SetIndexing kind,
                                                         std::span<const std::uint32_t> sample_sets,
                                                         std::span<const std::uint64_t> set_points, std::uint64_t ray_budget);
/// A sample's worst-case texture-light rays under that form: its set's visibility points (0 for None).
[[nodiscard]] inline std::uint64_t sample_emitter_points(SetIndexing kind, std::span<const std::uint32_t> sample_sets,
                                                         std::span<const std::uint64_t> set_points, std::uint64_t sample) noexcept {
    return kind == SetIndexing::None ? 0 : set_points[kind == SetIndexing::All ? 0 : sample_sets[sample]];
}

/// Binds the variant of `profile` and dispatches luxels [first, first + count) in chunks of at most
/// `per_dispatch` luxels; `push` carries the light, emitter and node counts and the ambient.
void record_direct_lighting(VkCommandBuffer cb, const KernelPipelines& direct, scene::PhotometricProfile profile,
                            VkDescriptorSet set, const DirectPushConstants& push, std::uint64_t first, std::uint64_t count,
                            std::uint64_t per_dispatch);

}  // namespace hlradc::baker
