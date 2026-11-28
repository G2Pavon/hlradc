#pragma once

// RAII wrappers over the Vulkan objects the baker uses. Each one shares ownership of the
// device (through VulkanContext::core()), so it stays valid however the objects are
// destroyed. All are move-only and none throws: fallible creation returns VulkanExpected.

#include <baker/VulkanContext.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace hlradc::baker {

/// How long run_commands() waits for the GPU before giving up (60 s).
inline constexpr std::uint64_t kDefaultFenceTimeoutNs = 60'000'000'000ull;

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------
enum class BufferKind {
    Upload,         ///< HOST_VISIBLE | HOST_COHERENT, persistently mapped, TRANSFER_SRC: staging for uploads.
    Readback,       ///< HOST_VISIBLE | HOST_COHERENT (HOST_CACHED if offered), mapped, TRANSFER_DST: staging for downloads.
    DeviceStorage,  ///< DEVICE_LOCAL, STORAGE_BUFFER | TRANSFER_SRC | TRANSFER_DST: what shaders read and write.
};

/// A VkBuffer with its own VkDeviceMemory.
class Buffer {
public:
    /// `size_bytes` must be non-zero (Vulkan cannot create empty buffers).
    [[nodiscard]] static VulkanExpected<Buffer> create(const VulkanContext& context, VkDeviceSize size_bytes,
                                                       BufferKind kind);

    Buffer(Buffer&&) noexcept;
    Buffer& operator=(Buffer&&) noexcept;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer();

    [[nodiscard]] VkBuffer handle() const noexcept { return buffer_; }
    [[nodiscard]] VkDeviceSize size() const noexcept { return size_; }
    [[nodiscard]] BufferKind kind() const noexcept { return kind_; }
    /// The host mapping of an Upload/Readback buffer; empty for DeviceStorage.
    [[nodiscard]] std::span<std::byte> mapped() noexcept;
    [[nodiscard]] std::span<const std::byte> mapped() const noexcept;

private:
    Buffer() = default;
    void destroy() noexcept;

    std::shared_ptr<detail::DeviceCore> core_;
    VkBuffer buffer_{};
    VkDeviceMemory memory_{};
    VkDeviceSize size_{0};
    BufferKind kind_{BufferKind::Upload};
    void* mapped_{nullptr};
};

/// A device-local array of fixed-size elements for a shader to read.
///
/// Vulkan cannot create a zero-size buffer, so an EMPTY array is stored as ONE zeroed element:
/// `element_count` stays 0 (the logical size) while `buffer.size()` is one element. Shaders
/// must therefore take the element count from a push constant or uniform, never from
/// `array.length()`.
struct StorageBuffer {
    Buffer buffer;
    std::size_t element_count{0};  ///< Logical number of elements (0 for an empty array).
    std::size_t element_size{0};
};

// ---------------------------------------------------------------------------
// Synchronization and command recording
// ---------------------------------------------------------------------------
class Fence {
public:
    [[nodiscard]] static VulkanExpected<Fence> create(const VulkanContext& context, bool signaled = false);

    Fence(Fence&&) noexcept;
    Fence& operator=(Fence&&) noexcept;
    Fence(const Fence&) = delete;
    Fence& operator=(const Fence&) = delete;
    ~Fence();

    [[nodiscard]] VkFence handle() const noexcept { return fence_; }
    /// Blocks until signaled; VK_TIMEOUT is returned as an error after `timeout_ns`.
    [[nodiscard]] VulkanExpected<void> wait(std::uint64_t timeout_ns = kDefaultFenceTimeoutNs) const;
    [[nodiscard]] VulkanExpected<void> reset() const;

private:
    Fence() = default;
    std::shared_ptr<detail::DeviceCore> core_;
    VkFence fence_{};
};

/// A primary command buffer allocated from the context's pool.
class CommandBuffer {
public:
    [[nodiscard]] static VulkanExpected<CommandBuffer> allocate(const VulkanContext& context);

    CommandBuffer(CommandBuffer&&) noexcept;
    CommandBuffer& operator=(CommandBuffer&&) noexcept;
    CommandBuffer(const CommandBuffer&) = delete;
    CommandBuffer& operator=(const CommandBuffer&) = delete;
    ~CommandBuffer();

    [[nodiscard]] VkCommandBuffer handle() const noexcept { return command_buffer_; }
    [[nodiscard]] VulkanExpected<void> begin_one_time() const;
    [[nodiscard]] VulkanExpected<void> end() const;

private:
    CommandBuffer() = default;
    std::shared_ptr<detail::DeviceCore> core_;
    VkCommandBuffer command_buffer_{};
};

// ---------------------------------------------------------------------------
// Descriptors and pipelines
// ---------------------------------------------------------------------------
/// Set layout whose bindings 0..count-1 are all STORAGE_BUFFERs visible to the compute stage.
class DescriptorSetLayout {
public:
    [[nodiscard]] static VulkanExpected<DescriptorSetLayout> create(const VulkanContext& context,
                                                                    std::uint32_t storage_buffer_count);

    DescriptorSetLayout(DescriptorSetLayout&&) noexcept;
    DescriptorSetLayout& operator=(DescriptorSetLayout&&) noexcept;
    DescriptorSetLayout(const DescriptorSetLayout&) = delete;
    DescriptorSetLayout& operator=(const DescriptorSetLayout&) = delete;
    ~DescriptorSetLayout();

    [[nodiscard]] VkDescriptorSetLayout handle() const noexcept { return layout_; }
    [[nodiscard]] std::uint32_t binding_count() const noexcept { return binding_count_; }

private:
    DescriptorSetLayout() = default;
    std::shared_ptr<detail::DeviceCore> core_;
    VkDescriptorSetLayout layout_{};
    std::uint32_t binding_count_{0};
};

class PipelineLayout {
public:
    /// One descriptor set (set 0) plus `push_constant_bytes` of compute push constants (0: none).
    [[nodiscard]] static VulkanExpected<PipelineLayout> create(const VulkanContext& context,
                                                               const DescriptorSetLayout& set_layout,
                                                               std::uint32_t push_constant_bytes);

    PipelineLayout(PipelineLayout&&) noexcept;
    PipelineLayout& operator=(PipelineLayout&&) noexcept;
    PipelineLayout(const PipelineLayout&) = delete;
    PipelineLayout& operator=(const PipelineLayout&) = delete;
    ~PipelineLayout();

    [[nodiscard]] VkPipelineLayout handle() const noexcept { return layout_; }
    [[nodiscard]] std::uint32_t push_constant_bytes() const noexcept { return push_constant_bytes_; }

private:
    PipelineLayout() = default;
    std::shared_ptr<detail::DeviceCore> core_;
    VkPipelineLayout layout_{};
    std::uint32_t push_constant_bytes_{0};
};

/// One storage-buffer binding to write into a descriptor set.
struct BufferBinding {
    VkBuffer buffer{};
    VkDeviceSize offset{0};
    VkDeviceSize range{VK_WHOLE_SIZE};
};

class DescriptorPool {
public:
    [[nodiscard]] static VulkanExpected<DescriptorPool> create(const VulkanContext& context, std::uint32_t max_sets,
                                                               std::uint32_t storage_buffer_count);

    DescriptorPool(DescriptorPool&&) noexcept;
    DescriptorPool& operator=(DescriptorPool&&) noexcept;
    DescriptorPool(const DescriptorPool&) = delete;
    DescriptorPool& operator=(const DescriptorPool&) = delete;
    ~DescriptorPool();

    [[nodiscard]] VkDescriptorPool handle() const noexcept { return pool_; }
    /// A set from the pool (freed together with the pool, or by reset()), with `bindings[i]`
    /// written to binding i.
    [[nodiscard]] VulkanExpected<VkDescriptorSet> allocate(const DescriptorSetLayout& layout,
                                                           std::span<const BufferBinding> bindings) const;
    /// Invalidates every set allocated from the pool.
    [[nodiscard]] VulkanExpected<void> reset() const;

private:
    DescriptorPool() = default;
    std::shared_ptr<detail::DeviceCore> core_;
    VkDescriptorPool pool_{};
};

/// A 32-bit specialization constant (SPIR-V SpecId `constant_id`).
struct SpecializationConstant {
    std::uint32_t constant_id{0};
    std::uint32_t value{0};
};

class ComputePipeline {
public:
    /// Builds a compute pipeline from a SPIR-V module whose entry point is "main". The module
    /// must be valid SPIR-V: only the header and magic number are checked here, because drivers
    /// may crash on invalid modules (validate with spirv-val, as CTest does for embedded shaders).
    [[nodiscard]] static VulkanExpected<ComputePipeline> create(const VulkanContext& context,
                                                                const PipelineLayout& layout,
                                                                std::span<const std::uint32_t> spirv,
                                                                std::span<const SpecializationConstant> constants = {});

    ComputePipeline(ComputePipeline&&) noexcept;
    ComputePipeline& operator=(ComputePipeline&&) noexcept;
    ComputePipeline(const ComputePipeline&) = delete;
    ComputePipeline& operator=(const ComputePipeline&) = delete;
    ~ComputePipeline();

    [[nodiscard]] VkPipeline handle() const noexcept { return pipeline_; }

private:
    ComputePipeline() = default;
    std::shared_ptr<detail::DeviceCore> core_;
    VkPipeline pipeline_{};
};

}  // namespace hlradc::baker
