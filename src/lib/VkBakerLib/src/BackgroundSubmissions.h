#pragma once

// Internal: GPU work that depends on nothing the host does next, kept in the queue while the host
// works (speed plan S1). run_commands() waits for each submission, so the GPU idles
// whenever the bake's thread works on the host between two of them (18-27 % of a bake, section 7.1).
// Work queued here (bounded submissions, each recorded like any other) is submitted without waiting:
// one ahead each time a run_commands() wait returns (the context's after-wait hook, while attached),
// and the rest when the work is needed (drain). Each submission starts with record_after_previous_work
// like every GI submission, so the queue executes them in order with the foreground's; nothing a
// kernel computes depends on when it was submitted.

#include "CommandRecording.h"

#include <baker/Submission.h>
#include <baker/VulkanResources.h>

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace hlradc::baker {

class BackgroundSubmissions {
public:
    using Record = std::function<void(VkCommandBuffer)>;
    using OnComplete = std::function<void(double gpu_ms)>;

    /// `ahead`: submissions kept in flight while attached (>= 1); `drain_depth`: while draining.
    explicit BackgroundSubmissions(const VulkanContext& context, std::uint32_t ahead = 1, std::uint32_t drain_depth = 4);
    BackgroundSubmissions(const BackgroundSubmissions&) = delete;
    BackgroundSubmissions& operator=(const BackgroundSubmissions&) = delete;
    BackgroundSubmissions(BackgroundSubmissions&&) = delete;
    BackgroundSubmissions& operator=(BackgroundSubmissions&&) = delete;
    /// Detaches; submissions still in flight are waited for (their command buffers outlive them).
    ~BackgroundSubmissions();

    /// Queues one submission: `record` fills its command buffer, `done` gets its GPU time once waited for.
    void add(Record record, OnComplete done);
    /// Makes every run_commands() on the context pump after its wait, and pumps once.
    void attach();
    void detach() noexcept;
    /// Completes the finished submissions, then submits queued ones until `ahead` are in flight.
    /// Never blocks; a failure stops the queue and is returned by drain().
    void pump();
    /// Submits every queued item (at most `drain_depth` in flight) and waits for all of them: the first
    /// failure of any submission since the queue started, or success.
    [[nodiscard]] VulkanExpected<void> drain();
    /// Submissions completed so far (for statistics).
    [[nodiscard]] std::uint32_t completed() const noexcept { return completed_; }

private:
    struct Queued {
        Record record;
        OnComplete done;
    };
    struct InFlight {
        PendingSubmission submission;
        std::size_t timer;
        OnComplete done;
    };
    bool launch();               ///< Submits the next queued item; false when none or on failure.
    void complete(bool block);   ///< Completes the oldest flight if finished (or waits for it when `block`).
    void fail(VulkanError error);

    const VulkanContext& context_;
    std::uint32_t ahead_;
    std::uint32_t drain_depth_;
    std::deque<Queued> queued_;
    // Declared before flying_: members die in reverse order, and a flight still on the GPU (an early
    // return between attach() and drain()) writes its timer's queries until its own destructor waited.
    std::vector<std::unique_ptr<SubmissionTimer>> timers_;
    std::vector<bool> timer_busy_;
    std::deque<InFlight> flying_;
    std::optional<VulkanError> error_;
    std::uint32_t completed_{0};
    bool attached_{false};
};

}  // namespace hlradc::baker
