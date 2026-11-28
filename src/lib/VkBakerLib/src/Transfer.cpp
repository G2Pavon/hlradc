#include <baker/Transfer.h>

#include <baker/Submission.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

namespace hlradc::baker {

namespace {

std::string describe_bytes(std::uint64_t bytes) {
    std::string text = std::to_string(bytes) + " bytes";
    if (bytes >= 1024u * 1024u) {
        char mib[32];
        std::snprintf(mib, sizeof mib, " (%.1f MiB)", static_cast<double>(bytes) / (1024.0 * 1024.0));
        text += mib;
    }
    return text;
}

}  // namespace

VulkanExpected<void> check_storage_buffer_size(const VulkanContext& context, std::uint64_t bytes, std::string_view what) {
    const std::uint64_t range = context.limits().maxStorageBufferRange;
    const std::uint64_t allocation = context.max_allocation_size();
    const char* limit = nullptr;
    std::uint64_t value = 0;
    if (bytes > range) {
        limit = "maxStorageBufferRange";
        value = range;
    } else if (allocation != 0 && bytes > allocation) {
        limit = "maxMemoryAllocationSize";
        value = allocation;
    }
    if (limit == nullptr) return {};
    return std::unexpected(VulkanError{VK_ERROR_OUT_OF_DEVICE_MEMORY,
                                       std::string(what) + " needs a storage buffer of " + describe_bytes(bytes) +
                                           ", more than this device allows (" + limit + " = " + describe_bytes(value) +
                                           "): the map is too large for this GPU"});
}

VulkanExpected<StorageBuffer> upload_storage(const VulkanContext& context, std::span<const std::byte> bytes,
                                             std::size_t element_size, std::string_view what) {
    if (element_size == 0) return vk_invalid("upload_storage: element_size must be non-zero");
    if (bytes.size() % element_size != 0) {
        return vk_invalid("upload_storage: " + std::to_string(bytes.size()) + " bytes is not a whole number of " +
                          std::to_string(element_size) + "-byte elements");
    }
    const std::size_t element_count = bytes.size() / element_size;
    // Empty input: one zeroed dummy element so the buffer is non-empty (element_count stays 0).
    const std::size_t allocated = std::max(bytes.size(), element_size);
    if (auto fits = check_storage_buffer_size(context, allocated, what); !fits) return std::unexpected(fits.error());

    auto staging = Buffer::create(context, allocated, BufferKind::Upload);
    if (!staging) return std::unexpected(std::move(staging.error()));
    auto storage = Buffer::create(context, allocated, BufferKind::DeviceStorage);
    if (!storage) return std::unexpected(std::move(storage.error()));

    const std::span<std::byte> window = staging->mapped();
    if (!bytes.empty()) {
        std::memcpy(window.data(), bytes.data(), bytes.size());
    }
    if (bytes.size() < allocated) {
        std::fill(window.begin() + static_cast<std::ptrdiff_t>(bytes.size()), window.end(), std::byte{0});
    }

    const VkBuffer src = staging->handle();
    const VkBuffer dst = storage->handle();
    auto done = run_commands(context, [&](VkCommandBuffer cb) {
        VkBufferCopy region{};
        region.size = allocated;
        vkCmdCopyBuffer(cb, src, dst, 1, &region);

        // Make the copy visible to shader reads in later submissions.
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = dst;
        barrier.offset = 0;
        barrier.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1,
                             &barrier, 0, nullptr);
    });
    if (!done) return std::unexpected(std::move(done.error()));

    return StorageBuffer{std::move(*storage), element_count, element_size};
}

VulkanExpected<std::vector<std::byte>> read_back(const VulkanContext& context, const Buffer& device_buffer,
                                                VkDeviceSize offset, VkDeviceSize size_bytes) {
    if (device_buffer.kind() != BufferKind::DeviceStorage) return vk_invalid("read_back: not a device storage buffer");
    if (size_bytes == 0) return std::vector<std::byte>{};
    if (offset > device_buffer.size() || size_bytes > device_buffer.size() - offset) {
        return vk_invalid("read_back: range [" + std::to_string(offset) + ", +" + std::to_string(size_bytes) +
                          ") is outside the " + std::to_string(device_buffer.size()) + "-byte buffer");
    }

    auto readback = Buffer::create(context, size_bytes, BufferKind::Readback);
    if (!readback) return std::unexpected(std::move(readback.error()));

    const VkBuffer src = device_buffer.handle();
    const VkBuffer dst = readback->handle();
    auto done = run_commands(context, [&](VkCommandBuffer cb) {
        // Earlier shader or transfer writes must be visible to this copy.
        VkBufferMemoryBarrier before{};
        before.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        before.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        before.buffer = src;
        before.offset = 0;
        before.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &before, 0, nullptr);

        VkBufferCopy region{};
        region.srcOffset = offset;
        region.size = size_bytes;
        vkCmdCopyBuffer(cb, src, dst, 1, &region);

        VkBufferMemoryBarrier after{};
        after.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        after.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        after.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        after.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        after.buffer = dst;
        after.offset = 0;
        after.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &after, 0,
                             nullptr);
    });
    if (!done) return std::unexpected(std::move(done.error()));

    const std::span<const std::byte> mapped = readback->mapped();
    return std::vector<std::byte>(mapped.begin(), mapped.begin() + static_cast<std::ptrdiff_t>(size_bytes));
}

}  // namespace hlradc::baker
