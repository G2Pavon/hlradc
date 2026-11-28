#pragma once

// The direct light's GPU time by source family (HLRADC_BAKE_DIRECT_FAMILY on the
// development tree's hidden [.bake-bsp]). A diagnostic (VkBaker::profile_direct_family), off by default: while it is on, every
// direct, fit-sample and area dispatch is replayed first in extra timed submissions with only the selected
// family's sources; the regular dispatch that follows makes every output, so no result changes.

#include <cstdint>

namespace hlradc::baker {

/// The sources a profiled replay keeps: all, the light entities alone, the texture lights alone, or none.
enum class DirectFamily { All, Entities, Textures, Neither };

/// What the replays measured since the profile was turned on.
struct DirectFamilyTimes {
    struct Measurement {
        double gpu_ms{};
        std::uint64_t items{};  ///< Samples (direct, fit) or entries (area) replayed.
    };
    struct Direct {
        Measurement selected;    ///< The selected family.
        Measurement unoccluded;  ///< DirectFamily::Textures only: the same replay with shadow tests bypassed.
    };
    Direct base;  ///< The luxels' direct pass.
    Direct fit;   ///< The fit samples' direct evaluations.
    Measurement shadow_aa;  ///< The shadow anti-aliasing kernel.
};

}  // namespace hlradc::baker
