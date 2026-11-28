#include <baker/KernelPipelines.h>

#include <baker/ShaderRegistry.h>

#include <string>
#include <utility>

namespace hlradc::baker {

KernelPipelines::KernelPipelines(const KernelInterface& kernel, DescriptorSetLayout set_layout, PipelineLayout layout,
                                 std::vector<ComputePipeline> pipelines) noexcept
    : kernel_(kernel), set_layout_(std::move(set_layout)), layout_(std::move(layout)), pipelines_(std::move(pipelines)) {}

VulkanExpected<KernelPipelines> KernelPipelines::create(const VulkanContext& context, const KernelInterface& kernel,
                                                        std::span<const KernelVariant> variants) {
    const auto spirv = find_shader(kernel.shader);
    if (!spirv) return vk_invalid("the " + std::string(kernel.shader) + " shader is not embedded in this build");
    auto set_layout = DescriptorSetLayout::create(context, kernel.binding_count);
    if (!set_layout) return std::unexpected(std::move(set_layout.error()));
    auto layout = PipelineLayout::create(context, *set_layout, kernel.push_constant_bytes);
    if (!layout) return std::unexpected(std::move(layout.error()));
    std::vector<ComputePipeline> pipelines;
    if (variants.empty()) {
        auto pipeline = ComputePipeline::create(context, *layout, *spirv);
        if (!pipeline) return std::unexpected(std::move(pipeline.error()));
        pipelines.push_back(std::move(*pipeline));
    }
    for (const KernelVariant& constants : variants) {
        auto pipeline = ComputePipeline::create(context, *layout, *spirv, constants);
        if (!pipeline) return std::unexpected(std::move(pipeline.error()));
        pipelines.push_back(std::move(*pipeline));
    }
    return KernelPipelines(kernel, std::move(*set_layout), std::move(*layout), std::move(pipelines));
}

void KernelPipelines::bind(VkCommandBuffer cb, VkDescriptorSet set, std::size_t variant) const noexcept {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[variant].handle());
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout_.handle(), 0, 1, &set, 0, nullptr);
}

void KernelPipelines::dispatch(VkCommandBuffer cb, std::uint64_t invocations) const noexcept {
    vkCmdDispatch(cb, kernel_.groups_for(invocations), 1, 1);
}

}  // namespace hlradc::baker
