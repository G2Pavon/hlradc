#pragma once

// Internal: what run_commands() measured over a scope (milestone 24 phase 0.2). A submission's host
// wall time (record, submit, fence wait) is its own GPU work plus whatever it waited for in the queue
// behind work submitted earlier and not waited for (BackgroundSubmissions: the record pass's chunks).
// The fit samples' "upload" and "submit" times read 2-3 times their GPU work on that account, so the
// instrument has to tell the two apart before a step is judged by it. Measuring changes no command of
// the measured work: with a timer the submission is bracketed by two timestamps, as TimedSubmitter does.

#include "CommandRecording.h"
#include "DeviceCore.h"

#include <cstdint>

namespace hlradc::baker {

/// Sums over the run_commands() calls of the scope it is installed for (RunMeterScope).
struct SubmissionMeter {
    /// Brackets every submission when set (their own GPU time); null: wall time and counts only, for
    /// submissions that carry their own timer (one timer times one submission at a time).
    const SubmissionTimer* timer{nullptr};
    double wall_ms{0.0};       ///< Host wall time inside run_commands: recording, the submit, the fence wait.
    double gpu_ms{0.0};        ///< Of which the submissions' own GPU time (0 without a timer or timestamps).
    std::uint32_t runs{0};     ///< Submissions.
    std::uint32_t behind{0};   ///< Of those, submitted while an earlier submission was still in flight.
};

/// Installs `meter` on the context (detail::DeviceCore::run_meter) for a scope, on the context's
/// thread; the meter installed before, if any, is restored and does not see the scope's submissions.
class RunMeterScope {
public:
    RunMeterScope(const VulkanContext& context, SubmissionMeter& meter) noexcept : core_(*context.core()), before_(core_.run_meter) {
        core_.run_meter = &meter;
    }
    RunMeterScope(const RunMeterScope&) = delete;
    RunMeterScope& operator=(const RunMeterScope&) = delete;
    RunMeterScope(RunMeterScope&&) = delete;
    RunMeterScope& operator=(RunMeterScope&&) = delete;
    ~RunMeterScope() { core_.run_meter = before_; }

private:
    detail::DeviceCore& core_;
    SubmissionMeter* before_;
};

}  // namespace hlradc::baker
