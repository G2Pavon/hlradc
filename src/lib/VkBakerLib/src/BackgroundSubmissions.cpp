#include "BackgroundSubmissions.h"

#include "DeviceCore.h"

#include <algorithm>
#include <utility>
#include <baker/Submission.h>

namespace hlradc::baker {

BackgroundSubmissions::BackgroundSubmissions(const VulkanContext& context, std::uint32_t ahead, std::uint32_t drain_depth)
    : context_(context), ahead_(std::max<std::uint32_t>(ahead, 1)), drain_depth_(std::max<std::uint32_t>(drain_depth, ahead_)) {}

void BackgroundSubmissions::detach() noexcept {
    if (!attached_) return;
    context_.core()->after_wait = nullptr;
    attached_ = false;
}

BackgroundSubmissions::~BackgroundSubmissions() { detach(); }

void BackgroundSubmissions::add(Record record, OnComplete done) { queued_.push_back(Queued{std::move(record), std::move(done)}); }

void BackgroundSubmissions::fail(VulkanError error) {
    if (!error_) error_ = std::move(error);
    queued_.clear();  // nothing more is submitted; what flies is still waited for
}

bool BackgroundSubmissions::launch() {
    if (queued_.empty() || error_) return false;
    std::size_t timer = 0;
    while (timer < timer_busy_.size() && timer_busy_[timer]) ++timer;
    if (timer == timers_.size()) {
        timers_.push_back(std::make_unique<SubmissionTimer>(context_));
        timer_busy_.push_back(false);
    }
    Queued item = std::move(queued_.front());
    queued_.pop_front();
    const SubmissionTimer& clock = *timers_[timer];
    auto submitted = submit_commands(context_, [&](VkCommandBuffer cb) {
        clock.begin(cb);
        item.record(cb);
        clock.end(cb);
    });
    if (!submitted) {
        fail(std::move(submitted.error()));
        return false;
    }
    timer_busy_[timer] = true;
    flying_.push_back(InFlight{std::move(*submitted), timer, std::move(item.done)});
    return true;
}

void BackgroundSubmissions::complete(bool block) {
    if (flying_.empty()) return;
    InFlight& oldest = flying_.front();
    if (!block && !oldest.submission.finished()) return;
    if (auto waited = wait_commands(oldest.submission); !waited) {
        fail(std::move(waited.error()));
    } else {
        ++completed_;
        if (oldest.done) oldest.done(timers_[oldest.timer]->elapsed_ms());
    }
    timer_busy_[oldest.timer] = false;
    flying_.pop_front();
}

void BackgroundSubmissions::pump() {
    // Oldest first: the queue completes them in order.
    while (!flying_.empty() && flying_.front().submission.finished()) complete(false);
    while (flying_.size() < ahead_ && launch()) {
    }
}

void BackgroundSubmissions::attach() {
    if (attached_) return;
    context_.core()->after_wait = [this] { pump(); };
    attached_ = true;
    pump();
}

VulkanExpected<void> BackgroundSubmissions::drain() {
    detach();
    while (!flying_.empty() || (!queued_.empty() && !error_)) {
        while (flying_.size() < drain_depth_ && launch()) {
        }
        complete(true);
    }
    if (error_) return std::unexpected(*error_);
    return {};
}

}  // namespace hlradc::baker
