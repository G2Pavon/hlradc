#pragma once

#include <math/vec.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace hlradc::scene {

// Footprint sampling of boundary luxels (milestone 10, phase 1c). A luxel stands for its 16 x 16
// texel footprint, not for the point at its centre. Away from geometry the two agree and the centre
// is sampled alone. Where geometry cuts the footprint (a wall or an emitter standing on the face,
// a contact line) the light field can jump at the centre itself: a centre exactly on an emitter's
// plane sees the emitter edge-on (0) or from in front (the brightest value) depending on float
// rounding, and the engine interpolates that into the scallops of the 45-degree emissive slabs. Such
// a luxel takes the mean of the sub-samples of its footprint that lie in the open space reachable
// from its centre.
//
// Sub-samples sit at a rotated 2 x 2 grid (RGSS) of the footprint, in luxels of the face's lattice:
// no two are aligned along the axes or the 45-degree diagonals, so a contact line through the
// centre (axis-aligned or diagonal) never passes through a sub-sample.
inline constexpr std::array<std::array<float, 2>, 4> kFootprintOffsets{{
    {0.125f, 0.375f}, {0.375f, -0.125f}, {-0.125f, -0.375f}, {-0.375f, 0.125f}}};

/// A luxel whose value is the mean of `sample_count` footprint sub-samples
/// (BakeScene::footprint_samples[first_sample, first_sample + sample_count)).
struct FootprintLuxel {
    std::uint32_t luxel{0};         ///< Index into BakeScene::luxels.
    std::uint32_t first_sample{0};  ///< Into BakeScene::footprint_samples (SampleScene::footprint_luxels: into its scene.luxels).
    std::uint32_t sample_count{0};  ///< >= 1.

    [[nodiscard]] friend constexpr bool operator==(const FootprintLuxel&, const FootprintLuxel&) noexcept = default;
};

/// values[f.luxel] = mean of values[sample_base + f.first_sample + k], k < f.sample_count, for every
/// f in `footprint` (summed in order, then divided by the count). `values` holds the luxels followed
/// by the sub-samples, which start at `sample_base` (0 for SampleScene::footprint_luxels, which already
/// indexes the appended sub-samples). Entries out of range are skipped.
/// shaders/footprint_mean.comp is the GPU twin.
void average_footprints(std::span<math::Vec3> values, std::span<const FootprintLuxel> footprint, std::size_t sample_base);

}  // namespace hlradc::scene
