#pragma once

// Internal: the GPU twin of scene::reconstruct_luxels (scene/SampleScene.h) on per-sample vec4
// buffers: footprint means (footprint_mean.comp), consensus of the valid copies of shared edge cells
// (edge_consensus.comp, BeforeDilation), dilation of unsampled luxels (luxel_dilate.comp), consensus of the
// reconstructed copies (Reconstructed). Each pass is present only when the scene needs it.

#include <baker/KernelPipelines.h>
#include <baker/VulkanResources.h>

#include <scene/BakeResult.h>
#include <scene/SampleScene.h>

#include <cstddef>
#include <expected>
#include <optional>
#include <span>
#include <vector>

namespace hlradc::baker {

class ReconstructionPass {
public:
    struct Needs {
        bool footprint_mean{false};  ///< The scene has footprints.
        bool dilate{false};     ///< It has invalid luxels (and faces to dilate over).
        bool consensus{false};  ///< It has shared edge cells.
        [[nodiscard]] bool any() const noexcept { return footprint_mean || dilate || consensus; }
    };
    /// The kernels of the needed passes (others may be null); consensus has the variants of
    /// scene::EdgeConsensusPass, in its order.
    struct Kernels {
        const KernelPipelines* footprint_mean{nullptr};
        const KernelPipelines* dilate{nullptr};
        const KernelPipelines* consensus{nullptr};
    };

    /// What `sample_scene` needs; dilation also needs the faces on the device (`faces_uploaded`).
    [[nodiscard]] static Needs needs(const scene::SampleScene& sample_scene, bool faces_uploaded) noexcept;

    /// Uploads the footprints and edge groups the passes read and makes one descriptor set per pass
    /// and target. `faces` (pack_faces) is read by dilation, `luxels` (pack_luxels) by
    /// dilation and consensus; `targets` are vec4 buffers with one entry per sample of `sample_scene`.
    [[nodiscard]] static std::expected<ReconstructionPass, scene::BakeError> prepare(
        const VulkanContext& context, const Needs& needs, const Kernels& kernels, const scene::SampleScene& sample_scene,
        VkBuffer faces, VkBuffer luxels, std::span<const VkBuffer> targets);

    /// Records the reconstruction of target `target`, each pass after all earlier work.
    void record(VkCommandBuffer cb, std::size_t target) const;

private:
    ReconstructionPass() = default;

    Needs needs_{};
    Kernels kernels_{};
    std::optional<StorageBuffer> footprint_;
    std::optional<StorageBuffer> group_offsets_;
    std::optional<StorageBuffer> group_members_;
    std::optional<DescriptorPool> pool_;
    std::vector<VkDescriptorSet> footprint_mean_sets_;  // per target
    std::vector<VkDescriptorSet> dilate_sets_;     // per target
    std::vector<VkDescriptorSet> consensus_sets_;  // per target
    std::size_t footprint_count_{0};
    std::size_t face_count_{0};
    std::size_t value_count_{0};
    std::size_t group_count_{0};
    std::size_t member_count_{0};
};

}  // namespace hlradc::baker
