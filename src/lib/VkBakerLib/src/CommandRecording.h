#pragma once

// Internal: command-recording pieces every host of a kernel repeats (milestone 10's refactor, step 4):
// the barriers between submissions and around readbacks, chunked dispatch loops, and the GPU
// timestamps of a submission.

#include <baker/VulkanContext.h>

#include <cstdint>

namespace hlradc::baker {

/// Transfer writes submitted earlier (uploads) -> compute shader reads.
void record_uploads_visible(VkCommandBuffer cb);

/// Orders everything recorded after it behind every compute or transfer write submitted before it
/// (on this queue, in earlier command buffers too): the start of each GI submission.
void record_after_previous_work(VkCommandBuffer cb);

/// Compute writes of `device` -> copy of its first `bytes` into `host` -> host reads (buffer
/// barriers on the two buffers).
void record_readback(VkCommandBuffer cb, VkBuffer device, VkBuffer host, VkDeviceSize bytes);

/// Copy of the first `bytes` of `device` into `host`, then transfer writes -> host reads (a memory
/// barrier). The copy's source must already be ordered, e.g. by record_after_previous_work.
void record_copy_to_host(VkCommandBuffer cb, VkBuffer device, VkBuffer host, VkDeviceSize bytes);

/// Calls f(first, count) for consecutive chunks of [begin, end) of at most `chunk` (>= 1) items.
template <class F>
void for_each_chunk(std::uint64_t begin, std::uint64_t end, std::uint64_t chunk, F&& f) {
    for (std::uint64_t first = begin; first < end; first += chunk) f(first, end - first < chunk ? end - first : chunk);
}

/// Size of the largest DEVICE_LOCAL memory heap (0 if none).
[[nodiscard]] std::uint64_t largest_device_local_heap(const VulkanContext& context);

/// A two-query timestamp pool timing one submission at a time (disabled if the queue has no
/// timestamps). The interval runs from the end of all earlier work on the queue to the end of the
/// submission's own.
class SubmissionTimer {
public:
    explicit SubmissionTimer(const VulkanContext& context);
    SubmissionTimer(const SubmissionTimer&) = delete;
    SubmissionTimer& operator=(const SubmissionTimer&) = delete;
    SubmissionTimer(SubmissionTimer&&) = delete;
    SubmissionTimer& operator=(SubmissionTimer&&) = delete;
    ~SubmissionTimer();

    [[nodiscard]] bool enabled() const noexcept { return pool_ != VK_NULL_HANDLE; }
    void begin(VkCommandBuffer cb) const;
    void end(VkCommandBuffer cb) const;
    /// Milliseconds between the timestamps of the last completed submission (0 if disabled).
    [[nodiscard]] double elapsed_ms() const;

private:
    VkDevice device_;
    VkQueryPool pool_{VK_NULL_HANDLE};
    float period_ns_{0.0f};
    std::uint64_t mask_{0};
};

}  // namespace hlradc::baker
