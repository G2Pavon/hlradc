#pragma once

// The clock of the stage timers (scene/StageTimes.h; milestone 32 phase 0.2): wall clock and the process's CPU
// time per stage. Behaviour, kept apart from the data so a header that carries StageTime needs no <chrono>.

#include <scene/StageTimes.h>

#include <chrono>
#include <ctime>
#include <string_view>
#include <vector>

namespace hlradc::scene {

/// The process's resident memory now and its peak so far, MiB.
struct StageMemory {
    double rss_mb{0.0};
    double hwm_mb{0.0};
};
/// Instruments only (milestone 35 step 1.1): when set, every stage's end also records what it returns
/// (StageTime::rss_mb, hwm_mb). Null, the default and the CLI's: nothing is read. Set it before the run it measures
/// and leave it alone while clocks run (a plain pointer: the clocks of several threads only read it).
using StageMemoryProbe = StageMemory (*)() noexcept;
inline StageMemoryProbe stage_memory_probe = nullptr;

/// Appends consecutive stages to a list: next(name) ends the stage before it and starts `name`, end()
/// (or the destructor) ends the last one.
class StageClock {
public:
    explicit StageClock(std::vector<StageTime>& stages) noexcept : stages_(stages) {}
    StageClock(const StageClock&) = delete;
    StageClock& operator=(const StageClock&) = delete;
    StageClock(StageClock&&) = delete;
    StageClock& operator=(StageClock&&) = delete;
    ~StageClock() { end(); }

    void next(std::string_view name) {
        end();
        name_ = name;
        running_ = true;
        wall_ = std::chrono::steady_clock::now();
        cpu_ = std::clock();
    }

    void end() {
        if (!running_) return;
        running_ = false;
        const std::clock_t cpu = std::clock();
        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_).count();
        const StageMemory memory = stage_memory_probe != nullptr ? stage_memory_probe() : StageMemory{};
        stages_.push_back({name_, wall_ms, 1000.0 * static_cast<double>(cpu - cpu_) / static_cast<double>(CLOCKS_PER_SEC), memory.rss_mb,
                           memory.hwm_mb});
    }

private:
    std::vector<StageTime>& stages_;
    std::string_view name_;
    bool running_{false};
    std::chrono::steady_clock::time_point wall_{};
    std::clock_t cpu_{0};
};

}  // namespace hlradc::scene
