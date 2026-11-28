#include <baker/Submission.h>

#include "DeviceCore.h"
#include "SubmissionMeter.h"

#include <chrono>
#include <utility>

namespace hlradc::baker {

namespace {

/// The context's completion-marker buffer (created on first use).
VulkanExpected<void> ensure_marker(const VulkanContext& context) {
    detail::DeviceCore& core = *context.core();
    if (core.marker_buffer) return {};
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = sizeof(std::uint32_t) * detail::DeviceCore::kMarkerSlots;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (const VkResult r = vkCreateBuffer(core.device, &info, nullptr, &core.marker_buffer); r != VK_SUCCESS) {
        return vk_fail(r, "vkCreateBuffer (completion marker)");
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(core.device, core.marker_buffer, &req);
    const auto type = find_memory_type(core.memory, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!type) return vk_invalid("completion marker: no host-visible memory type");
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = *type;
    if (const VkResult r = vkAllocateMemory(core.device, &alloc, nullptr, &core.marker_memory); r != VK_SUCCESS) {
        return vk_fail(r, "vkAllocateMemory (completion marker)");
    }
    if (const VkResult r = vkBindBufferMemory(core.device, core.marker_buffer, core.marker_memory, 0); r != VK_SUCCESS) {
        return vk_fail(r, "vkBindBufferMemory (completion marker)");
    }
    void* mapped = nullptr;
    if (const VkResult r = vkMapMemory(core.device, core.marker_memory, 0, VK_WHOLE_SIZE, 0, &mapped); r != VK_SUCCESS) {
        return vk_fail(r, "vkMapMemory (completion marker)");
    }
    core.marker_mapped = static_cast<volatile std::uint32_t*>(mapped);
    core.marker_coherent =
        (core.memory.memoryTypes[*type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    return {};
}

}  // namespace

PendingSubmission::PendingSubmission(std::shared_ptr<detail::DeviceCore> core, CommandBuffer cb, Fence fence, std::uint32_t sequence,
                                     std::uint32_t slot) noexcept
    : core_(std::move(core)), cb_(std::move(cb)), fence_(std::move(fence)), sequence_(sequence), slot_(slot), pending_(true) {}

VulkanExpected<PendingSubmission> submit_commands(const VulkanContext& context,
                                                  const std::function<void(VkCommandBuffer)>& record) {
    if (auto r = ensure_marker(context); !r) return std::unexpected(std::move(r.error()));
    detail::DeviceCore& core = *context.core();
    std::uint32_t slot = 0;
    while (slot < detail::DeviceCore::kMarkerSlots && (core.marker_busy & (1u << slot)) != 0) ++slot;
    if (slot == detail::DeviceCore::kMarkerSlots) {
        return vk_invalid("submit_commands: more than " + std::to_string(detail::DeviceCore::kMarkerSlots) +
                          " submissions in flight");
    }
    core.submission_sequence = core.submission_sequence == 0xFFFFFFFFu ? 1u : core.submission_sequence + 1u;
    const std::uint32_t sequence = core.submission_sequence;
    std::uint32_t written = sequence;
    if (core.simulate_lost > 0) {
        --core.simulate_lost;
        if (core.simulate_lost == 0) written = ~sequence;  // as if the marker never landed
    }
    core.marker_mapped[slot] = 0;

    auto cb = CommandBuffer::allocate(context);
    if (!cb) return std::unexpected(std::move(cb.error()));
    auto fence = Fence::create(context);
    if (!fence) return std::unexpected(std::move(fence.error()));

    if (auto r = cb->begin_one_time(); !r) return std::unexpected(std::move(r.error()));
    record(cb->handle());
    {
        // The marker is written only after everything recorded above has completed.
        VkMemoryBarrier before{};
        before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        before.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        before.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb->handle(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                             &before, 0, nullptr, 0, nullptr);
        vkCmdFillBuffer(cb->handle(), core.marker_buffer, sizeof(std::uint32_t) * slot, sizeof(std::uint32_t), written);
        VkMemoryBarrier to_host{};
        to_host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb->handle(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &to_host,
                             0, nullptr, 0, nullptr);
    }
    if (auto r = cb->end(); !r) return std::unexpected(std::move(r.error()));

    VkCommandBuffer handle = cb->handle();
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &handle;
    {
        const std::lock_guard<std::mutex> lock(context.core()->queue_mutex);
        if (const VkResult r = vkQueueSubmit(context.queue(), 1, &submit, fence->handle()); r != VK_SUCCESS) {
            return vk_fail(r, "vkQueueSubmit");
        }
    }
    core.marker_busy |= 1u << slot;
    return PendingSubmission(context.core(), std::move(*cb), std::move(*fence), sequence, slot);
}

void PendingSubmission::release() noexcept {
    if (!pending_) return;
    // Still on the GPU (never waited for, or its wait failed): the command buffer may not be freed
    // before its fence. A fence that does not signal within the usual timeout (a hung or lost queue) is
    // given up on as wait_commands does: the device finishes or loses the work first (vkDeviceWaitIdle),
    // only then is freeing the command buffer defined (milestone 33, decision on step 5.0's finding 7).
    VkFence handle = fence_.handle();
    if (vkWaitForFences(core_->device, 1, &handle, VK_TRUE, kDefaultFenceTimeoutNs) != VK_SUCCESS) (void)vkDeviceWaitIdle(core_->device);
    core_->marker_busy &= ~(1u << slot_);
    pending_ = false;
}

VulkanExpected<void> wait_commands(PendingSubmission& submission, std::uint64_t timeout_ns) {
    if (!submission.pending_) return vk_invalid("wait_commands: the submission is not pending");
    detail::DeviceCore& core = *submission.core_;
    if (auto r = submission.fence_.wait(timeout_ns); !r) {
        // Give up on it (a hung or lost queue), but never free what the GPU may still execute: the
        // command buffer, the fence, and the caller's buffers and sets its unwinding destroys next. The
        // device finishes or loses the work first (a driver watchdog ends a hung job with an error, a
        // slow device ends it by completing it); only then is releasing them defined.
        (void)vkDeviceWaitIdle(core.device);
        core.marker_busy &= ~(1u << submission.slot_);
        submission.pending_ = false;
        return r;
    }
    if (!core.marker_coherent) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = core.marker_memory;
        range.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(core.device, 1, &range);
    }
    const std::uint32_t seen = core.marker_mapped[submission.slot_];
    const std::uint32_t sequence = submission.sequence_;
    submission.release();
    if (seen != sequence) {
        return std::unexpected(VulkanError{
            VK_ERROR_DEVICE_LOST,
            "GPU submission " + std::to_string(sequence) +
                " did not complete (its completion marker reads " + std::to_string(seen) +
                "): the GPU queue was reset or hung, most likely by a driver watchdog (on Windows, the 2 s WDDM TDR "
                "timeout — try updating your graphics driver); the results are invalid"});
    }
    return {};
}

VulkanExpected<void> run_commands(const VulkanContext& context, const std::function<void(VkCommandBuffer)>& record,
                                  std::uint64_t timeout_ns) {
    const detail::DeviceCore& core = *context.core();
    if (SubmissionMeter* const meter = core.run_meter) {
        // Measured (SubmissionMeter.h): the same submission, timed on the host and, with a timer, on the GPU.
        const auto start = std::chrono::steady_clock::now();
        const bool behind = core.marker_busy != 0;
        const SubmissionTimer* const timer = meter->timer;
        auto submitted = timer == nullptr ? submit_commands(context, record) : submit_commands(context, [&](VkCommandBuffer cb) {
            timer->begin(cb);
            record(cb);
            timer->end(cb);
        });
        if (!submitted) return std::unexpected(std::move(submitted.error()));
        if (auto r = wait_commands(*submitted, timeout_ns); !r) return r;
        meter->wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (timer != nullptr) meter->gpu_ms += timer->elapsed_ms();
        ++meter->runs;
        if (behind) ++meter->behind;
    } else {
        auto submitted = submit_commands(context, record);
        if (!submitted) return std::unexpected(std::move(submitted.error()));
        if (auto r = wait_commands(*submitted, timeout_ns); !r) return r;
    }
    // The GPU is idle and the caller is about to work on the host: independent work may be queued now.
    if (const auto& hook = core.after_wait) hook();
    return {};
}

PendingSubmission::PendingSubmission(PendingSubmission&& o) noexcept
    : core_(std::move(o.core_)), cb_(std::move(o.cb_)), fence_(std::move(o.fence_)), sequence_(o.sequence_), slot_(o.slot_),
      pending_(o.pending_) {
    o.pending_ = false;
}

PendingSubmission& PendingSubmission::operator=(PendingSubmission&& o) noexcept {
    if (this != &o) {
        release();
        core_ = std::move(o.core_);
        cb_ = std::move(o.cb_);
        fence_ = std::move(o.fence_);
        sequence_ = o.sequence_;
        slot_ = o.slot_;
        pending_ = o.pending_;
        o.pending_ = false;
    }
    return *this;
}

PendingSubmission::~PendingSubmission() { release(); }

bool PendingSubmission::finished() const noexcept {
    return pending_ && vkGetFenceStatus(core_->device, fence_.handle()) == VK_SUCCESS;
}

}  // namespace hlradc::baker
