#pragma once

// GPU submissions (split from baker/VulkanResources.h in milestone 22 step 5.4): one-time command
// buffers submitted to the compute queue, each ending with a completion marker the host checks after
// its fence, whole (run_commands) or in two halves (submit_commands, wait_commands).

#include <baker/VulkanContext.h>
#include <baker/VulkanResources.h>

#include <cstdint>
#include <functional>
#include <memory>

namespace hlradc::baker {

/// Records a one-time command buffer with `record`, submits it to the compute queue and waits
/// for completion with a fence.
// Every submission ends with a COMPLETION MARKER: after everything recorded (an
// all-commands -> transfer dependency) it fills a host-visible word with the submission's sequence
// number, which the host checks after the fence. When a driver watchdog resets the queue mid-way
// (RADV resets only the compute queue and reports no error), the submission is aborted, the marker
// never lands, and run_commands() returns VK_ERROR_DEVICE_LOST ("the GPU queue was reset or hung")
// instead of letting the caller read unwritten results.
[[nodiscard]] VulkanExpected<void> run_commands(const VulkanContext& context,
                                                const std::function<void(VkCommandBuffer)>& record,
                                                std::uint64_t timeout_ns = kDefaultFenceTimeoutNs);

/// A submission in flight (submit_commands): its command buffer, fence and completion-marker slot.
/// wait_commands() completes it. Destroying one that was never waited for waits for its fence first
/// (a pending command buffer must not be freed) and ignores the outcome.
class PendingSubmission {
public:
    PendingSubmission(PendingSubmission&&) noexcept;
    PendingSubmission& operator=(PendingSubmission&&) noexcept;
    PendingSubmission(const PendingSubmission&) = delete;
    PendingSubmission& operator=(const PendingSubmission&) = delete;
    ~PendingSubmission();

    /// Whether the GPU has signaled its fence (does not block; false once waited for).
    [[nodiscard]] bool finished() const noexcept;

private:
    friend VulkanExpected<PendingSubmission> submit_commands(const VulkanContext&, const std::function<void(VkCommandBuffer)>&);
    friend VulkanExpected<void> wait_commands(PendingSubmission&, std::uint64_t);
    PendingSubmission(std::shared_ptr<detail::DeviceCore> core, CommandBuffer cb, Fence fence, std::uint32_t sequence,
                      std::uint32_t slot) noexcept;
    void release() noexcept;  // waits if still pending, frees the marker slot

    std::shared_ptr<detail::DeviceCore> core_;
    CommandBuffer cb_;
    Fence fence_;
    std::uint32_t sequence_{0};
    std::uint32_t slot_{0};
    bool pending_{false};
};

/// run_commands() in two halves: records and submits `record` (with its completion marker) and
/// returns at once. Submissions on the queue execute in order where their commands are ordered (the
/// GI submissions begin with record_after_previous_work); at most DeviceCore::kMarkerSlots may be in
/// flight. Unlike run_commands, neither half calls the context's after-wait hook.
[[nodiscard]] VulkanExpected<PendingSubmission> submit_commands(const VulkanContext& context,
                                                                const std::function<void(VkCommandBuffer)>& record);
/// Waits for `submission` and checks its completion marker (VK_ERROR_DEVICE_LOST if it never landed).
/// When the fence does not signal within `timeout_ns` the error is VK_TIMEOUT, returned only after the
/// device is idle (vkDeviceWaitIdle), so the caller may destroy what the submission used.
[[nodiscard]] VulkanExpected<void> wait_commands(PendingSubmission& submission,
                                                 std::uint64_t timeout_ns = kDefaultFenceTimeoutNs);

}  // namespace hlradc::baker
