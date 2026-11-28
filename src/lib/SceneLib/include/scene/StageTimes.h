#pragma once

// Stage timers of the CPU pipeline (milestone 32 phase 0.2): what each stage
// of a run cost in wall clock and in CPU time, as plain data that the scene build (SceneBuildStats), the
// lighting pipeline (LightingStats) and a baker report (the clock that measures it: scene/StageClock.h). Instruments read them (the hidden [.bake-bsp]); the
// CLI prints none of it. A run takes a few dozen clock readings: they do not show in any measurement.
//
// `cpu_ms` is the PROCESS's CPU time while the stage ran (std::clock: every thread, user and system time
// where the platform counts them so). cpu_ms / wall_ms is the number of cores the stage kept busy. It is the
// stage's own cost only while nothing runs beside it: the fit's tasks run beside the bake (milestone 39 step 2.6), so the
// bake's stages carry the fit's CPU time too.

#include <string_view>
#include <vector>

namespace hlradc::scene {

/// One stage of a run. Stages are consecutive and do not nest, so a list sums to the time it covers; a
/// stage that runs once per lightstyle or per light call appears once per run, under the same name.
struct StageTime {
    std::string_view name;  ///< A string literal.
    double wall_ms{0.0};
    double cpu_ms{0.0};  ///< Of the whole process, every thread.
    /// The process's resident memory when the stage ended and its peak until then, MiB (milestone 35 step 1.1); 0
    /// unless an instrument installed a probe (scene/StageClock.h, stage_memory_probe).
    double rss_mb{0.0};
    double hwm_mb{0.0};
};

}  // namespace hlradc::scene
