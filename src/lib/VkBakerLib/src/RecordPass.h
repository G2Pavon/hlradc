#pragma once

// Internal: the record pass of a GI run (VkBakerSettings::record_pass; split from VkBakerLight.cpp in milestone 22
// step 5.2): the records of the cached levels, one segment per invocation (cascade.comp's
// RECORD_ONLY mode), in bounded submissions, now or on the background queue.

#include "BackgroundSubmissions.h"
#include "BakeResources.h"
#include "PreparedBake.h"

#include <baker/KernelPipelines.h>
#include <baker/VkBaker.h>

#include <cstdint>
#include <expected>
#include <functional>
#include <vector>

namespace hlradc::baker {

/// One submission of the record pass of level `n` (cascade.comp's RECORD_ONLY mode,
/// VkBakerSettings::record_pass): the whole probes [probe_begin, probe_end), whose records are
/// [record_begin, record_end); `clear`: the level's packed records are zeroed first (they are OR-ed
/// into their words).
struct RecordProbeRange {
    std::uint32_t level{0};
    std::uint64_t probe_begin{0};
    std::uint64_t probe_end{0};
    std::uint64_t record_begin{0};
    std::uint64_t record_end{0};
    bool clear{false};
};

/// The records of level `n`, one submission after another (record_probe_ranges). Returns the GPU milliseconds.
std::expected<double, scene::BakeError> record_level(TimedSubmitter& gpu, const KernelPipelines& record_kernel, const BakeBuffers& b,
                                                     VkDescriptorSet level_set, std::uint32_t n, std::uint64_t budget,
                                                     std::uint64_t per_dispatch);

/// One submission of a record pass (RecordPass): a chunk of whole probes (record_probe_ranges), or with
/// BakeBuffers::read_outputs on levels >= 1 the listed outputs [entry_begin, entry_end) of the level's read
/// list. `first` / `last`: the level's first and last submission (read outputs: the list's upload and the
/// mask's zeroing before, the mask's readback after).
struct RecordSubmission {
    RecordProbeRange chunk;
    bool has_read_list{false};
    std::uint64_t entry_begin{0};
    std::uint64_t entry_end{0};
    bool first{false};
    bool last{false};
};

/// The record pass of a light call (VkBakerSettings::record_pass): the cached levels the bake has not
/// recorded yet, in bounded submissions. Without BakeBuffers::read_outputs, every level at once, top-down (as
/// the first gather would record them). With it (speed plan S2, kCascadeReadOutputsConstantId), bottom-up: the
/// record pass of level n sets the read mask of level n + 1 (a bit per output an open segment of a
/// read output reaches), which the host reads back into level n + 1's output list (ascending) before
/// planning that level's submissions; outputs off the list are never recorded or merged. Each
/// submission is counted in the run's statistics as the first gather's.
class RecordPass {
public:
    RecordPass(const KernelPipelines& kernel, BakeBuffers& b, const BakeDescriptorSets& sets, const std::vector<bool>& recorded,
               std::vector<std::uint64_t>& read_list_sizes, TimedSubmitter& gpu, VkBakeStats& stats, std::uint64_t budget,
               std::uint64_t per_dispatch);

    /// Per level: whether this pass records it.
    [[nodiscard]] const std::vector<bool>& levels() const noexcept { return levels_; }
    [[nodiscard]] bool empty() const noexcept { return std::find(levels_.begin(), levels_.end(), true) == levels_.end(); }

    /// On `background` (VkBakerSettings::background_record_pass): submitted while the host works; with read outputs, a
    /// level's successor is planned and queued when the level's last submission completes.
    void queue(BackgroundSubmissions& background);

    /// Now, one submission after another, bottom-up (read outputs only; without them the first gather records
    /// each level just before merging it).
    std::expected<void, scene::BakeError> run();

private:
    void queue_level(BackgroundSubmissions& background, std::uint32_t n);
    void queue_items(BackgroundSubmissions& background, std::uint32_t n, const std::function<void()>& after_last);
    /// The submissions of level `n`.
    [[nodiscard]] std::vector<RecordSubmission> items(std::uint32_t n) const;
    /// Segment slots of one listed output of level `n` (RECORD_ONLY with CASCADE_READ_OUTPUTS).
    [[nodiscard]] std::uint64_t per_output_slots(std::uint32_t n) const;
    [[nodiscard]] std::uint64_t mask_bytes(std::uint32_t n) const;
    void record(VkCommandBuffer cb, const RecordSubmission& item) const;
    /// Reach: level n + 1's output list from its mask (now on the host). False when no output of it is
    /// read: then no level above is either, and nothing more is recorded.
    bool list_read_outputs(std::uint32_t n);
    void charge(std::uint32_t n, double ms, bool elsewhere);

    const KernelPipelines& kernel_;
    BakeBuffers& b_;
    const BakeDescriptorSets& sets_;
    std::vector<std::uint64_t>& read_list_sizes_;
    TimedSubmitter& gpu_;
    VkBakeStats& stats_;
    std::uint64_t budget_;
    std::uint64_t per_dispatch_;
    std::vector<bool> levels_;
};

}  // namespace hlradc::baker
