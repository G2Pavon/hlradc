#pragma once

// A compute kernel ready to record (milestone 10's refactor, step 4): every host of a shader needs the
// same four objects (the embedded SPIR-V, a descriptor set layout of its storage buffers, a
// pipeline layout with its push constants, and one pipeline per specialization variant), so they
// are created in one place from the kernel's KernelInterface (baker/kernels/).

#include <baker/VulkanResources.h>
#include <baker/kernels/KernelInterface.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace hlradc::baker {

/// The specialization constants of one pipeline variant of a kernel.
using KernelVariant = std::vector<SpecializationConstant>;

class KernelPipelines {
public:
    /// Creates `kernel`'s layouts and one pipeline per entry of `variants`, in order (no variants:
    /// one pipeline without specialization). Fails with VK_ERROR_UNKNOWN when the shader is not
    /// embedded in this build, or with the Vulkan error of a layout or pipeline.
    [[nodiscard]] static VulkanExpected<KernelPipelines> create(const VulkanContext& context, const KernelInterface& kernel,
                                                                std::span<const KernelVariant> variants = {});

    KernelPipelines(KernelPipelines&&) noexcept = default;
    KernelPipelines& operator=(KernelPipelines&&) noexcept = default;
    KernelPipelines(const KernelPipelines&) = delete;
    KernelPipelines& operator=(const KernelPipelines&) = delete;
    ~KernelPipelines() = default;

    [[nodiscard]] const KernelInterface& kernel() const noexcept { return kernel_; }
    [[nodiscard]] const DescriptorSetLayout& set_layout() const noexcept { return set_layout_; }
    [[nodiscard]] VkPipelineLayout layout() const noexcept { return layout_.handle(); }
    [[nodiscard]] std::size_t variant_count() const noexcept { return pipelines_.size(); }
    /// Precondition: variant < variant_count().
    [[nodiscard]] const ComputePipeline& pipeline(std::size_t variant = 0) const noexcept { return pipelines_[variant]; }

    /// Binds pipeline `variant` and descriptor set `set` (set 0) for compute.
    void bind(VkCommandBuffer cb, VkDescriptorSet set, std::size_t variant = 0) const noexcept;

    /// Pushes the kernel's push-constant struct.
    template <class T>
    void push(VkCommandBuffer cb, const T& constants) const noexcept {
        static_assert(std::is_trivially_copyable_v<T>);
        vkCmdPushConstants(cb, layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(T), &constants);
    }

    /// Dispatches the workgroups that cover `invocations` (KernelInterface::groups_for).
    void dispatch(VkCommandBuffer cb, std::uint64_t invocations) const noexcept;

private:
    KernelPipelines(const KernelInterface& kernel, DescriptorSetLayout set_layout, PipelineLayout layout,
                    std::vector<ComputePipeline> pipelines) noexcept;

    KernelInterface kernel_;
    DescriptorSetLayout set_layout_;
    PipelineLayout layout_;
    std::vector<ComputePipeline> pipelines_;
};

}  // namespace hlradc::baker
