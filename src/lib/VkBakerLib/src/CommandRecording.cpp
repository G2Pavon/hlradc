#include "CommandRecording.h"

#include <algorithm>
#include <vector>

namespace hlradc::baker {

void record_uploads_visible(VkCommandBuffer cb) {
    VkMemoryBarrier uploads{};
    uploads.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    uploads.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    uploads.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &uploads, 0, nullptr,
                         0, nullptr);
}

void record_after_previous_work(VkCommandBuffer cb) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    const VkPipelineStageFlags stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    vkCmdPipelineBarrier(cb, stages, stages, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void record_readback(VkCommandBuffer cb, VkBuffer device, VkBuffer host, VkDeviceSize bytes) {
    VkBufferMemoryBarrier to_copy{};
    to_copy.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    to_copy.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    to_copy.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    to_copy.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_copy.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_copy.buffer = device;
    to_copy.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &to_copy,
                         0, nullptr);

    VkBufferCopy region{};
    region.size = bytes;
    vkCmdCopyBuffer(cb, device, host, 1, &region);

    VkBufferMemoryBarrier to_host{};
    to_host.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    to_host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_host.buffer = host;
    to_host.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &to_host, 0, nullptr);
}

void record_copy_to_host(VkCommandBuffer cb, VkBuffer device, VkBuffer host, VkDeviceSize bytes) {
    VkBufferCopy region{};
    region.size = bytes;
    vkCmdCopyBuffer(cb, device, host, 1, &region);
    VkMemoryBarrier to_host{};
    to_host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &to_host, 0, nullptr, 0, nullptr);
}

std::uint64_t largest_device_local_heap(const VulkanContext& context) {
    const VkPhysicalDeviceMemoryProperties& memory = context.memory_properties();
    std::uint64_t largest = 0;
    for (std::uint32_t h = 0; h < memory.memoryHeapCount; ++h) {
        if ((memory.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            largest = std::max<std::uint64_t>(largest, memory.memoryHeaps[h].size);
        }
    }
    return largest;
}

SubmissionTimer::SubmissionTimer(const VulkanContext& context) : device_(context.device()) {
    std::uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(context.physical_device(), &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(context.physical_device(), &count, families.data());
    const std::uint32_t bits = context.queue_family() < count ? families[context.queue_family()].timestampValidBits : 0;
    period_ns_ = context.limits().timestampPeriod;
    if (bits == 0 || !(period_ns_ > 0.0f)) return;
    mask_ = bits >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << bits) - 1;
    VkQueryPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = 2;
    if (vkCreateQueryPool(device_, &info, nullptr, &pool_) != VK_SUCCESS) pool_ = VK_NULL_HANDLE;
}

SubmissionTimer::~SubmissionTimer() {
    if (pool_ != VK_NULL_HANDLE) vkDestroyQueryPool(device_, pool_, nullptr);
}

void SubmissionTimer::begin(VkCommandBuffer cb) const {
    if (!enabled()) return;
    vkCmdResetQueryPool(cb, pool_, 0, 2);
    // Bottom of pipe: the start is when all earlier work on the queue has finished, so a submission
    // queued behind others (BackgroundSubmissions) is timed for its own work only.
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool_, 0);
}

void SubmissionTimer::end(VkCommandBuffer cb) const {
    if (enabled()) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool_, 1);
}

double SubmissionTimer::elapsed_ms() const {
    if (!enabled()) return 0.0;
    std::uint64_t t[2] = {0, 0};
    if (vkGetQueryPoolResults(device_, pool_, 0, 2, sizeof t, t, sizeof(std::uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
        return 0.0;
    }
    return static_cast<double>((t[1] - t[0]) & mask_) * static_cast<double>(period_ns_) / 1e6;
}

}  // namespace hlradc::baker
