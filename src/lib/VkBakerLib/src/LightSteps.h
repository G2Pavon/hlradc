#pragma once

// Internal: the steps light_style and light_batch share (milestone 33 step 4.6; the list in its
// section 10, step 4.0), as VkBaker::Impl members defined in LightSteps.cpp. Each submits exactly what the inlined code
// did, in the same order; the two orchestrators keep what differs in kind (the batch's packing).

#include "BackgroundSubmissions.h"
#include "RecordPass.h"

#include <optional>
#include <vector>

namespace hlradc::baker {

/// A GI run's record pass (RecordPass) and its background queue (BackgroundSubmissions), and the levels whose records
/// the pass wrote before the first bounce.
struct RecordPassState {
    std::optional<RecordPass> pass;
    std::optional<BackgroundSubmissions> background;
    std::vector<bool> recorded_early;
};

/// Zeroes `merged` (the run's merged radiance buffers) before its first merge: with BakeBuffers::read_outputs, unread outputs are
/// never written and must hold a finite value (0), which only ever meets a transmittance of 0.
[[nodiscard]] std::expected<void, scene::BakeError> zero_merged(TimedSubmitter& gpu, std::span<const Buffer> merged);

}  // namespace hlradc::baker
