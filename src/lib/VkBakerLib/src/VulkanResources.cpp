#include <baker/VulkanResources.h>

#include "DeviceCore.h"

#include <cstdio>
#include <cstring>
#include <utility>

namespace hlradc::baker {

namespace {
template <class T>
T take(T& value) noexcept {
    return std::exchange(value, T{});
}
}  // namespace

// ---------------------------------------------------------------------------
// Buffer
// ---------------------------------------------------------------------------
Buffer::Buffer(Buffer&& o) noexcept
    : core_(std::move(o.core_)),
      buffer_(take(o.buffer_)),
      memory_(take(o.memory_)),
      size_(take(o.size_)),
      kind_(o.kind_),
      mapped_(take(o.mapped_)) {}

void Buffer::destroy() noexcept {
    if (!core_) return;
    if (mapped_) vkUnmapMemory(core_->device, memory_);
    if (buffer_) vkDestroyBuffer(core_->device, buffer_, nullptr);
    if (memory_) vkFreeMemory(core_->device, memory_, nullptr);
    buffer_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
    mapped_ = nullptr;
    core_.reset();
}

Buffer& Buffer::operator=(Buffer&& o) noexcept {
    if (this != &o) {
        destroy();
        core_ = std::move(o.core_);
        buffer_ = take(o.buffer_);
        memory_ = take(o.memory_);
        size_ = take(o.size_);
        kind_ = o.kind_;
        mapped_ = take(o.mapped_);
    }
    return *this;
}

Buffer::~Buffer() { destroy(); }

std::span<std::byte> Buffer::mapped() noexcept {
    return mapped_ ? std::span<std::byte>(static_cast<std::byte*>(mapped_), static_cast<std::size_t>(size_))
                   : std::span<std::byte>{};
}
std::span<const std::byte> Buffer::mapped() const noexcept {
    return mapped_ ? std::span<const std::byte>(static_cast<const std::byte*>(mapped_), static_cast<std::size_t>(size_))
                   : std::span<const std::byte>{};
}

VulkanExpected<Buffer> Buffer::create(const VulkanContext& context, VkDeviceSize size_bytes, BufferKind kind) {
    if (size_bytes == 0) return vk_invalid("Buffer::create: a Vulkan buffer cannot be empty (size 0)");
    // Never ask the driver for more than it can allocate: that is invalid usage (and a validation
    // error), so fail cleanly here the way Vulkan itself would have to.
    const VkDeviceSize max_allocation = context.max_allocation_size();
    if (max_allocation != 0 && size_bytes > max_allocation) {
        return std::unexpected(VulkanError{VK_ERROR_OUT_OF_DEVICE_MEMORY,
                                           "Buffer::create: " + std::to_string(size_bytes) +
                                               " bytes exceed the device's maximum allocation size of " +
                                               std::to_string(max_allocation)});
    }

    VkBufferUsageFlags usage = 0;
    VkMemoryPropertyFlags required = 0;
    VkMemoryPropertyFlags preferred = 0;
    switch (kind) {
        case BufferKind::Upload:
            usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            break;
        case BufferKind::Readback:
            usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            preferred = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            break;
        case BufferKind::DeviceStorage:
            usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            required = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            break;
    }

    // Handles are stored as soon as they exist, so the destructor releases a partly built buffer.
    Buffer buffer;
    buffer.core_ = context.core();
    buffer.size_ = size_bytes;
    buffer.kind_ = kind;
    const VkDevice device = context.device();

    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size_bytes;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (const VkResult r = vkCreateBuffer(device, &info, nullptr, &buffer.buffer_); r != VK_SUCCESS) {
        buffer.buffer_ = VK_NULL_HANDLE;
        return vk_fail(r, "vkCreateBuffer");
    }

    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, buffer.buffer_, &requirements);
    const auto type = find_memory_type(context.memory_properties(), requirements.memoryTypeBits, required, preferred);
    if (!type) return vk_invalid("Buffer::create: the device has no memory type with the required properties");
    const VkDeviceSize heap_size =
        context.memory_properties().memoryHeaps[context.memory_properties().memoryTypes[*type].heapIndex].size;
    if (requirements.size > heap_size || (max_allocation != 0 && requirements.size > max_allocation)) {
        return std::unexpected(VulkanError{VK_ERROR_OUT_OF_DEVICE_MEMORY,
                                           "Buffer::create: the buffer needs " + std::to_string(requirements.size) +
                                               " bytes, more than the memory heap or the maximum allocation can hold"});
    }

    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = requirements.size;
    alloc.memoryTypeIndex = *type;
    if (const VkResult r = vkAllocateMemory(device, &alloc, nullptr, &buffer.memory_); r != VK_SUCCESS) {
        buffer.memory_ = VK_NULL_HANDLE;
        return vk_fail(r, "vkAllocateMemory");
    }
    if (const VkResult r = vkBindBufferMemory(device, buffer.buffer_, buffer.memory_, 0); r != VK_SUCCESS) {
        return vk_fail(r, "vkBindBufferMemory");
    }
    if (kind != BufferKind::DeviceStorage) {
        if (const VkResult r = vkMapMemory(device, buffer.memory_, 0, VK_WHOLE_SIZE, 0, &buffer.mapped_); r != VK_SUCCESS) {
            buffer.mapped_ = nullptr;
            return vk_fail(r, "vkMapMemory");
        }
    }
    return buffer;
}

// ---------------------------------------------------------------------------
// Fence
// ---------------------------------------------------------------------------
Fence::Fence(Fence&& o) noexcept : core_(std::move(o.core_)), fence_(take(o.fence_)) {}
Fence& Fence::operator=(Fence&& o) noexcept {
    if (this != &o) {
        if (core_ && fence_) vkDestroyFence(core_->device, fence_, nullptr);
        core_ = std::move(o.core_);
        fence_ = take(o.fence_);
    }
    return *this;
}
Fence::~Fence() {
    if (core_ && fence_) vkDestroyFence(core_->device, fence_, nullptr);
}

VulkanExpected<Fence> Fence::create(const VulkanContext& context, bool signaled) {
    VkFenceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    info.flags = signaled ? VK_FENCE_CREATE_SIGNALED_BIT : 0;
    Fence fence;
    fence.core_ = context.core();
    if (const VkResult r = vkCreateFence(context.device(), &info, nullptr, &fence.fence_); r != VK_SUCCESS) {
        fence.fence_ = VK_NULL_HANDLE;
        return vk_fail(r, "vkCreateFence");
    }
    return fence;
}

VulkanExpected<void> Fence::wait(std::uint64_t timeout_ns) const {
    const VkResult r = vkWaitForFences(core_->device, 1, &fence_, VK_TRUE, timeout_ns);
    if (r != VK_SUCCESS) return vk_fail(r, "vkWaitForFences");
    return {};
}

VulkanExpected<void> Fence::reset() const {
    if (const VkResult r = vkResetFences(core_->device, 1, &fence_); r != VK_SUCCESS) return vk_fail(r, "vkResetFences");
    return {};
}

// ---------------------------------------------------------------------------
// CommandBuffer
// ---------------------------------------------------------------------------
CommandBuffer::CommandBuffer(CommandBuffer&& o) noexcept
    : core_(std::move(o.core_)), command_buffer_(take(o.command_buffer_)) {}
CommandBuffer& CommandBuffer::operator=(CommandBuffer&& o) noexcept {
    if (this != &o) {
        if (core_ && command_buffer_) vkFreeCommandBuffers(core_->device, core_->command_pool, 1, &command_buffer_);
        core_ = std::move(o.core_);
        command_buffer_ = take(o.command_buffer_);
    }
    return *this;
}
CommandBuffer::~CommandBuffer() {
    if (core_ && command_buffer_) vkFreeCommandBuffers(core_->device, core_->command_pool, 1, &command_buffer_);
}

VulkanExpected<CommandBuffer> CommandBuffer::allocate(const VulkanContext& context) {
    VkCommandBufferAllocateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    info.commandPool = context.command_pool();
    info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    info.commandBufferCount = 1;
    CommandBuffer cb;
    cb.core_ = context.core();
    if (const VkResult r = vkAllocateCommandBuffers(context.device(), &info, &cb.command_buffer_); r != VK_SUCCESS) {
        cb.command_buffer_ = VK_NULL_HANDLE;
        return vk_fail(r, "vkAllocateCommandBuffers");
    }
    return cb;
}

VulkanExpected<void> CommandBuffer::begin_one_time() const {
    VkCommandBufferBeginInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (const VkResult r = vkBeginCommandBuffer(command_buffer_, &info); r != VK_SUCCESS) {
        return vk_fail(r, "vkBeginCommandBuffer");
    }
    return {};
}

VulkanExpected<void> CommandBuffer::end() const {
    if (const VkResult r = vkEndCommandBuffer(command_buffer_); r != VK_SUCCESS) return vk_fail(r, "vkEndCommandBuffer");
    return {};
}

// ---------------------------------------------------------------------------
// DescriptorSetLayout
// ---------------------------------------------------------------------------
DescriptorSetLayout::DescriptorSetLayout(DescriptorSetLayout&& o) noexcept
    : core_(std::move(o.core_)), layout_(take(o.layout_)), binding_count_(o.binding_count_) {}
DescriptorSetLayout& DescriptorSetLayout::operator=(DescriptorSetLayout&& o) noexcept {
    if (this != &o) {
        if (core_ && layout_) vkDestroyDescriptorSetLayout(core_->device, layout_, nullptr);
        core_ = std::move(o.core_);
        layout_ = take(o.layout_);
        binding_count_ = o.binding_count_;
    }
    return *this;
}
DescriptorSetLayout::~DescriptorSetLayout() {
    if (core_ && layout_) vkDestroyDescriptorSetLayout(core_->device, layout_, nullptr);
}

VulkanExpected<DescriptorSetLayout> DescriptorSetLayout::create(const VulkanContext& context,
                                                                std::uint32_t storage_buffer_count) {
    if (storage_buffer_count == 0) return vk_invalid("DescriptorSetLayout::create: at least one binding is required");
    std::vector<VkDescriptorSetLayoutBinding> bindings(storage_buffer_count);
    for (std::uint32_t i = 0; i < storage_buffer_count; ++i) {
        bindings[i] = {};
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.bindingCount = storage_buffer_count;
    info.pBindings = bindings.data();

    DescriptorSetLayout layout;
    layout.core_ = context.core();
    layout.binding_count_ = storage_buffer_count;
    if (const VkResult r = vkCreateDescriptorSetLayout(context.device(), &info, nullptr, &layout.layout_); r != VK_SUCCESS) {
        layout.layout_ = VK_NULL_HANDLE;
        return vk_fail(r, "vkCreateDescriptorSetLayout");
    }
    return layout;
}

// ---------------------------------------------------------------------------
// PipelineLayout
// ---------------------------------------------------------------------------
PipelineLayout::PipelineLayout(PipelineLayout&& o) noexcept
    : core_(std::move(o.core_)), layout_(take(o.layout_)), push_constant_bytes_(o.push_constant_bytes_) {}
PipelineLayout& PipelineLayout::operator=(PipelineLayout&& o) noexcept {
    if (this != &o) {
        if (core_ && layout_) vkDestroyPipelineLayout(core_->device, layout_, nullptr);
        core_ = std::move(o.core_);
        layout_ = take(o.layout_);
        push_constant_bytes_ = o.push_constant_bytes_;
    }
    return *this;
}
PipelineLayout::~PipelineLayout() {
    if (core_ && layout_) vkDestroyPipelineLayout(core_->device, layout_, nullptr);
}

VulkanExpected<PipelineLayout> PipelineLayout::create(const VulkanContext& context, const DescriptorSetLayout& set_layout,
                                                      std::uint32_t push_constant_bytes) {
    if (push_constant_bytes > context.limits().maxPushConstantsSize) {
        return vk_invalid("PipelineLayout::create: " + std::to_string(push_constant_bytes) +
                          " push-constant bytes exceed the device limit of " +
                          std::to_string(context.limits().maxPushConstantsSize));
    }
    VkPushConstantRange range{};
    range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    range.offset = 0;
    range.size = push_constant_bytes;

    VkDescriptorSetLayout set = set_layout.handle();
    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = 1;
    info.pSetLayouts = &set;
    info.pushConstantRangeCount = push_constant_bytes > 0 ? 1 : 0;
    info.pPushConstantRanges = push_constant_bytes > 0 ? &range : nullptr;

    PipelineLayout layout;
    layout.core_ = context.core();
    layout.push_constant_bytes_ = push_constant_bytes;
    if (const VkResult r = vkCreatePipelineLayout(context.device(), &info, nullptr, &layout.layout_); r != VK_SUCCESS) {
        layout.layout_ = VK_NULL_HANDLE;
        return vk_fail(r, "vkCreatePipelineLayout");
    }
    return layout;
}

// ---------------------------------------------------------------------------
// DescriptorPool
// ---------------------------------------------------------------------------
DescriptorPool::DescriptorPool(DescriptorPool&& o) noexcept : core_(std::move(o.core_)), pool_(take(o.pool_)) {}
DescriptorPool& DescriptorPool::operator=(DescriptorPool&& o) noexcept {
    if (this != &o) {
        if (core_ && pool_) vkDestroyDescriptorPool(core_->device, pool_, nullptr);
        core_ = std::move(o.core_);
        pool_ = take(o.pool_);
    }
    return *this;
}
DescriptorPool::~DescriptorPool() {
    if (core_ && pool_) vkDestroyDescriptorPool(core_->device, pool_, nullptr);
}

VulkanExpected<DescriptorPool> DescriptorPool::create(const VulkanContext& context, std::uint32_t max_sets,
                                                      std::uint32_t storage_buffer_count) {
    if (max_sets == 0 || storage_buffer_count == 0) {
        return vk_invalid("DescriptorPool::create: max_sets and storage_buffer_count must be non-zero");
    }
    VkDescriptorPoolSize size{};
    size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    size.descriptorCount = storage_buffer_count * max_sets;
    VkDescriptorPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    info.maxSets = max_sets;
    info.poolSizeCount = 1;
    info.pPoolSizes = &size;

    DescriptorPool pool;
    pool.core_ = context.core();
    if (const VkResult r = vkCreateDescriptorPool(context.device(), &info, nullptr, &pool.pool_); r != VK_SUCCESS) {
        pool.pool_ = VK_NULL_HANDLE;
        return vk_fail(r, "vkCreateDescriptorPool");
    }
    return pool;
}

VulkanExpected<VkDescriptorSet> DescriptorPool::allocate(const DescriptorSetLayout& layout,
                                                         std::span<const BufferBinding> bindings) const {
    if (bindings.size() != layout.binding_count()) {
        return vk_invalid("DescriptorPool::allocate: " + std::to_string(bindings.size()) + " buffers for a layout with " +
                          std::to_string(layout.binding_count()) + " bindings");
    }
    VkDescriptorSetLayout set_layout = layout.handle();
    VkDescriptorSetAllocateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    info.descriptorPool = pool_;
    info.descriptorSetCount = 1;
    info.pSetLayouts = &set_layout;
    VkDescriptorSet set{};
    if (const VkResult r = vkAllocateDescriptorSets(core_->device, &info, &set); r != VK_SUCCESS) {
        return vk_fail(r, "vkAllocateDescriptorSets");
    }

    std::vector<VkDescriptorBufferInfo> buffers(bindings.size());
    std::vector<VkWriteDescriptorSet> writes(bindings.size());
    for (std::size_t i = 0; i < bindings.size(); ++i) {
        buffers[i] = {bindings[i].buffer, bindings[i].offset, bindings[i].range};
        writes[i] = {};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = static_cast<std::uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &buffers[i];
    }
    vkUpdateDescriptorSets(core_->device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
    return set;
}

VulkanExpected<void> DescriptorPool::reset() const {
    if (const VkResult r = vkResetDescriptorPool(core_->device, pool_, 0); r != VK_SUCCESS) {
        return vk_fail(r, "vkResetDescriptorPool");
    }
    return {};
}

// ---------------------------------------------------------------------------
// ComputePipeline
// ---------------------------------------------------------------------------
ComputePipeline::ComputePipeline(ComputePipeline&& o) noexcept : core_(std::move(o.core_)), pipeline_(take(o.pipeline_)) {}
ComputePipeline& ComputePipeline::operator=(ComputePipeline&& o) noexcept {
    if (this != &o) {
        if (core_ && pipeline_) vkDestroyPipeline(core_->device, pipeline_, nullptr);
        core_ = std::move(o.core_);
        pipeline_ = take(o.pipeline_);
    }
    return *this;
}
ComputePipeline::~ComputePipeline() {
    if (core_ && pipeline_) vkDestroyPipeline(core_->device, pipeline_, nullptr);
}

VulkanExpected<ComputePipeline> ComputePipeline::create(const VulkanContext& context, const PipelineLayout& layout,
                                                        std::span<const std::uint32_t> spirv,
                                                        std::span<const SpecializationConstant> constants) {
    // Cheap sanity checks only: a driver may crash on an invalid module (Vulkan makes that
    // undefined behaviour), so full validation is spirv-val's job -- CTest runs it on every
    // embedded shader. Here we reject what is obviously not a module.
    constexpr std::size_t kSpirvHeaderWords = 5;
    constexpr std::uint32_t kSpirvMagic = 0x07230203u;
    if (spirv.empty()) return vk_invalid("ComputePipeline::create: empty SPIR-V module");
    if (spirv.size() < kSpirvHeaderWords || spirv[0] != kSpirvMagic) {
        return vk_invalid("ComputePipeline::create: the data is not a SPIR-V module (bad header or magic number)");
    }

    VkShaderModuleCreateInfo module_info{};
    module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    module_info.codeSize = spirv.size_bytes();
    module_info.pCode = spirv.data();
    VkShaderModule module{};
    if (const VkResult r = vkCreateShaderModule(context.device(), &module_info, nullptr, &module); r != VK_SUCCESS) {
        return vk_fail(r, "vkCreateShaderModule");
    }

    std::vector<VkSpecializationMapEntry> entries(constants.size());
    std::vector<std::uint32_t> data(constants.size());
    for (std::size_t i = 0; i < constants.size(); ++i) {
        entries[i] = {constants[i].constant_id, static_cast<std::uint32_t>(i * sizeof(std::uint32_t)), sizeof(std::uint32_t)};
        data[i] = constants[i].value;
    }
    VkSpecializationInfo specialization{};
    specialization.mapEntryCount = static_cast<std::uint32_t>(entries.size());
    specialization.pMapEntries = entries.data();
    specialization.dataSize = data.size() * sizeof(std::uint32_t);
    specialization.pData = data.data();

    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.stage.pSpecializationInfo = constants.empty() ? nullptr : &specialization;
    info.layout = layout.handle();
    // Narrower waves where the context asked for them (ContextOptions::narrow_compute_waves).
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroup{};
    subgroup.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
    subgroup.requiredSubgroupSize = context.compute_subgroup_size();
    if (subgroup.requiredSubgroupSize != 0) info.stage.pNext = &subgroup;

    ComputePipeline pipeline;
    pipeline.core_ = context.core();
    const VkResult r = vkCreateComputePipelines(context.device(), VK_NULL_HANDLE, 1, &info, nullptr, &pipeline.pipeline_);
    vkDestroyShaderModule(context.device(), module, nullptr);  // not needed once the pipeline exists
    if (r != VK_SUCCESS) {
        pipeline.pipeline_ = VK_NULL_HANDLE;
        return vk_fail(r, "vkCreateComputePipelines");
    }
    return pipeline;
}

}  // namespace hlradc::baker
