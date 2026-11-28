#include "DirectPass.h"

#include "CommandRecording.h"

#include <scene/CandidateSets.h>
#include <scene/GpuPacking.h>

#include <algorithm>
#include <baker/Transfer.h>

namespace hlradc::baker {
namespace {

/// Per candidate set, the visibility points of its emitters.
std::vector<std::uint64_t> points_of_sets(const scene::PackedEmitters& packed, const scene::ResolvedCandidateSets& candidates) {
    std::vector<std::uint64_t> set_points;
    if (!candidates.offsets.empty()) {
        set_points.reserve(candidates.offsets.size() - 1);
        for (std::size_t k = 0; k + 1 < candidates.offsets.size(); ++k) {
            std::uint64_t n = 0;
            for (std::uint32_t j = candidates.offsets[k]; j < candidates.offsets[k + 1]; ++j) {
                n += packed.emitters[candidates.members[j]].point_count;
            }
            set_points.push_back(n);
        }
    }
    return set_points;
}

VulkanExpected<DirectEmitters> upload_resolved(const VulkanContext& context, const scene::PackedEmitters& packed,
                                               const scene::ResolvedCandidateSets& candidates,
                                               const scene::ResolvedCandidateSets& light_sets) {
    auto emitters = upload_array<scene::GpuEmitter>(context, packed.emitters, "the texture lights");
    if (!emitters) return std::unexpected(emitters.error());
    auto vertices = upload_array<scene::GpuPoint>(context, packed.vertices, "the texture lights' polygons");
    if (!vertices) return std::unexpected(vertices.error());
    auto points = upload_array<scene::GpuPoint>(context, packed.points, "the texture lights' visibility points");
    if (!points) return std::unexpected(points.error());
    auto sample_sets = upload_array<std::uint32_t>(context, candidates.sample_sets, "the samples' texture-light sets");
    if (!sample_sets) return std::unexpected(sample_sets.error());
    auto set_offsets = upload_array<std::uint32_t>(context, candidates.offsets, "the texture-light set offsets");
    if (!set_offsets) return std::unexpected(set_offsets.error());
    auto set_members = upload_array<std::uint32_t>(context, candidates.members, "the texture-light sets");
    if (!set_members) return std::unexpected(set_members.error());

    auto light_sample_sets = upload_array<std::uint32_t>(context, light_sets.sample_sets, "the samples' light sets");
    if (!light_sample_sets) return std::unexpected(light_sample_sets.error());
    auto light_set_offsets = upload_array<std::uint32_t>(context, light_sets.offsets, "the light set offsets");
    if (!light_set_offsets) return std::unexpected(light_set_offsets.error());
    auto light_set_members = upload_array<std::uint32_t>(context, light_sets.members, "the light sets");
    if (!light_set_members) return std::unexpected(light_set_members.error());

    return DirectEmitters{std::move(*emitters),    std::move(*vertices),    std::move(*points),
                          std::move(*sample_sets), std::move(*set_offsets), std::move(*set_members),
                          std::move(*light_sample_sets), std::move(*light_set_offsets), std::move(*light_set_members),
                          static_cast<std::uint32_t>(packed.emitters.size()), packed.total_points(),
                          candidates.sample_sets,  points_of_sets(packed, candidates)};
}

template <typename SetOf>
std::vector<SampleRange> split_by_rays(std::uint64_t luxel_count, std::uint64_t lights, std::uint64_t ray_budget, SetOf&& emitter_points) {
    std::vector<SampleRange> ranges;
    SampleRange current;
    std::uint64_t rays = 0;
    for (std::uint64_t i = 0; i < luxel_count; ++i) {
        // A luxel's worst case: one ray per light and per visibility point of its candidates.
        const std::uint64_t luxel_rays = std::max<std::uint64_t>(1, lights + emitter_points(i));
        if (current.count > 0 && rays + luxel_rays > ray_budget) {
            ranges.push_back(current);
            current = SampleRange{i, 0};
            rays = 0;
        }
        ++current.count;
        rays += luxel_rays;
    }
    if (current.count > 0) ranges.push_back(current);
    return ranges;
}

}  // namespace

std::vector<KernelVariant> direct_lighting_variants() {
    std::vector<KernelVariant> variants;
    for (const scene::PhotometricProfile profile : {scene::PhotometricProfile::VhltEmulation, scene::PhotometricProfile::ModernPhysical}) {
        variants.push_back({{kDirectProfileConstantId, static_cast<std::uint32_t>(profile)}});
    }
    return variants;
}

VulkanExpected<DirectEmitters> upload_direct_emitters(const VulkanContext& context, const scene::BakeScene& emitter_source,
                                                      std::span<const scene::LuxelSample> samples) {
    const scene::PackedEmitters packed = scene::pack_emitters(emitter_source);
    return upload_resolved(context, packed, scene::resolve_emitter_candidates(emitter_source.emitter_candidates, packed.emitters.size(), samples),
                           scene::resolve_light_candidates(emitter_source.light_candidates, emitter_source.lights.size(), samples));
}

VulkanExpected<DirectEmitters> upload_direct_emitters(const VulkanContext& context, const scene::BakeScene& emitter_source,
                                                      std::span<const std::uint32_t> emitter_sets, std::span<const std::uint32_t> light_sets) {
    const scene::PackedEmitters packed = scene::pack_emitters(emitter_source);
    return upload_resolved(context, packed, scene::resolve_candidate_sets(emitter_source.emitter_candidates, packed.emitters.size(), emitter_sets),
                           scene::resolve_candidate_sets(emitter_source.light_candidates, emitter_source.lights.size(), light_sets));
}

SetIndexing sample_sets_kind(std::size_t light_count, const scene::CandidateSets& candidates) noexcept {
    return light_count == 0 ? SetIndexing::None : candidates.empty() ? SetIndexing::All : SetIndexing::Own;
}

StyleLightView direct_style_view(VkBuffer lights, const DirectEmitters& e) noexcept {
    return {lights,
            e.emitters.buffer.handle(),
            e.vertices.buffer.handle(),
            e.points.buffer.handle(),
            e.set_offsets.buffer.handle(),
            e.set_members.buffer.handle(),
            e.light_set_offsets.buffer.handle(),
            e.light_set_members.buffer.handle(),
            e.emitter_count,
            e.set_points};
}

StyleLightView StyleLightBuffers::view() const noexcept {
    return {lights.buffer.handle(),
            emitters.buffer.handle(),
            vertices.buffer.handle(),
            points.buffer.handle(),
            set_offsets.buffer.handle(),
            set_members.buffer.handle(),
            light_set_offsets.buffer.handle(),
            light_set_members.buffer.handle(),
            count,
            set_points};
}

VulkanExpected<StyleLightBuffers> upload_direct_style(const VulkanContext& context, const scene::BakeScene& light) {
    // What upload_direct_emitters uploads for the style, without a sample list: the sets' tables do not
    // depend on the samples (scene::resolve_candidate_sets copies them, or makes the one set of all).
    const scene::PackedEmitters packed = scene::pack_emitters(light);
    const scene::ResolvedCandidateSets candidates = scene::resolve_candidate_sets(light.emitter_candidates, packed.emitters.size(), {});
    const scene::ResolvedCandidateSets light_sets = scene::resolve_candidate_sets(light.light_candidates, light.lights.size(), {});
    auto lights = upload_array<scene::GpuLight>(context, scene::pack_lights(light.lights), "the lights");
    if (!lights) return std::unexpected(lights.error());
    auto emitters = upload_array<scene::GpuEmitter>(context, packed.emitters, "the texture lights");
    if (!emitters) return std::unexpected(emitters.error());
    auto vertices = upload_array<scene::GpuPoint>(context, packed.vertices, "the texture lights' polygons");
    if (!vertices) return std::unexpected(vertices.error());
    auto points = upload_array<scene::GpuPoint>(context, packed.points, "the texture lights' visibility points");
    if (!points) return std::unexpected(points.error());
    auto set_offsets = upload_array<std::uint32_t>(context, candidates.offsets, "the texture-light set offsets");
    if (!set_offsets) return std::unexpected(set_offsets.error());
    auto set_members = upload_array<std::uint32_t>(context, candidates.members, "the texture-light sets");
    if (!set_members) return std::unexpected(set_members.error());
    auto light_set_offsets = upload_array<std::uint32_t>(context, light_sets.offsets, "the light set offsets");
    if (!light_set_offsets) return std::unexpected(light_set_offsets.error());
    auto light_set_members = upload_array<std::uint32_t>(context, light_sets.members, "the light sets");
    if (!light_set_members) return std::unexpected(light_set_members.error());
    return StyleLightBuffers{std::move(*lights),      std::move(*emitters),          std::move(*vertices),          std::move(*points),
                       std::move(*set_offsets), std::move(*set_members),       std::move(*light_set_offsets), std::move(*light_set_members),
                       static_cast<std::uint32_t>(packed.emitters.size()), points_of_sets(packed, candidates)};
}

std::array<BufferBinding, kDirectKernel.binding_count> direct_bindings(VkBuffer nodes, VkBuffer triangles, VkBuffer luxels,
                                                                       VkBuffer lights, VkBuffer output,
                                                                       const DirectEmitters& emitters, VkBuffer shading_normals) {
    return {{{nodes, 0, VK_WHOLE_SIZE},
             {triangles, 0, VK_WHOLE_SIZE},
             {luxels, 0, VK_WHOLE_SIZE},
             {lights, 0, VK_WHOLE_SIZE},
             {output, 0, VK_WHOLE_SIZE},
             {emitters.emitters.buffer.handle(), 0, VK_WHOLE_SIZE},
             {emitters.vertices.buffer.handle(), 0, VK_WHOLE_SIZE},
             {emitters.points.buffer.handle(), 0, VK_WHOLE_SIZE},
             {shading_normals, 0, VK_WHOLE_SIZE},
             {emitters.sample_sets.buffer.handle(), 0, VK_WHOLE_SIZE},
             {emitters.set_offsets.buffer.handle(), 0, VK_WHOLE_SIZE},
             {emitters.set_members.buffer.handle(), 0, VK_WHOLE_SIZE},
             {emitters.light_sample_sets.buffer.handle(), 0, VK_WHOLE_SIZE},
             {emitters.light_set_offsets.buffer.handle(), 0, VK_WHOLE_SIZE},
             {emitters.light_set_members.buffer.handle(), 0, VK_WHOLE_SIZE}}};
}

std::array<BufferBinding, kDirectKernel.binding_count> direct_bindings(VkBuffer nodes, VkBuffer triangles, VkBuffer luxels,
                                                                       VkBuffer output, const StyleLightView& style,
                                                                       VkBuffer sample_sets, VkBuffer light_sample_sets,
                                                                       VkBuffer shading_normals) {
    return {{{nodes, 0, VK_WHOLE_SIZE},
             {triangles, 0, VK_WHOLE_SIZE},
             {luxels, 0, VK_WHOLE_SIZE},
             {style.lights, 0, VK_WHOLE_SIZE},
             {output, 0, VK_WHOLE_SIZE},
             {style.emitters, 0, VK_WHOLE_SIZE},
             {style.vertices, 0, VK_WHOLE_SIZE},
             {style.points, 0, VK_WHOLE_SIZE},
             {shading_normals, 0, VK_WHOLE_SIZE},
             {sample_sets, 0, VK_WHOLE_SIZE},
             {style.set_offsets, 0, VK_WHOLE_SIZE},
             {style.set_members, 0, VK_WHOLE_SIZE},
             {light_sample_sets, 0, VK_WHOLE_SIZE},
             {style.light_set_offsets, 0, VK_WHOLE_SIZE},
             {style.light_set_members, 0, VK_WHOLE_SIZE}}};
}

std::vector<SampleRange> direct_submissions(std::uint64_t luxel_count, std::uint64_t lights, const DirectEmitters& emitters,
                                           std::uint64_t ray_budget) {
    const bool per_sample = !emitters.host_sample_sets.empty();
    return split_by_rays(luxel_count, lights, ray_budget, [&](std::uint64_t i) -> std::uint64_t {
        return per_sample ? emitters.set_points[emitters.host_sample_sets[i]] : 0;
    });
}

std::vector<SampleRange> direct_submissions(std::uint64_t luxel_count, std::uint64_t lights, SetIndexing kind,
                                           std::span<const std::uint32_t> sample_sets, std::span<const std::uint64_t> set_points,
                                           std::uint64_t ray_budget) {
    return split_by_rays(luxel_count, lights, ray_budget,
                         [&](std::uint64_t i) { return sample_emitter_points(kind, sample_sets, set_points, i); });
}

void record_direct_lighting(VkCommandBuffer cb, const KernelPipelines& direct, scene::PhotometricProfile profile,
                            VkDescriptorSet set, const DirectPushConstants& push, std::uint64_t first, std::uint64_t count,
                            std::uint64_t per_dispatch) {
    direct.bind(cb, set, static_cast<std::size_t>(profile));
    for_each_chunk(first, first + count, per_dispatch, [&](std::uint64_t begin, std::uint64_t n) {
        DirectPushConstants chunk = push;
        chunk.luxel_offset = static_cast<std::uint32_t>(begin);
        chunk.luxel_count = static_cast<std::uint32_t>(n);
        direct.push(cb, chunk);
        direct.dispatch(cb, chunk.luxel_count);
    });
}

}  // namespace hlradc::baker
