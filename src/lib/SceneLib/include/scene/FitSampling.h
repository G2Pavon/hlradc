#pragma once

// The point samples of the lightmap fit, where they lie (milestone 17 step 4.2b; scene/LightmapFitStage.h,
// milestone 17, section 14): which cells are refined, and the layout of a bake's samples
// (byte-deciding policy, device-free, since milestone 22 step 3.3; the baker evaluates the samples:
// src/FitSamples.h).
//
// Refined cells (where light varies within a luxel, or the luxel is not a plain sample of its own
// face): the luxels the shadow anti-aliasing flagged this style, footprint luxels, invalid and
// continued luxels, and cells whose lattice point is not visible while some sub-point is; plus one
// ring of their neighbours on the face. Their visible 4 x 4 sub-points (FitTopology::cell_visible) are
// samples of their own (position, the face's normal, the cell's shading normal and candidate sets),
// weight 1 each; a small face's fine points (FitTopology) the same, weight 16 / 256. Every other cell
// with a visible lattice point is one sample there, weight 16, whose value is the luxel's output. A
// sample's value = its direct light + the luxel indirect light read bilinearly over its face's
// rectangle at the point (read_fit_stencil) + the ambient. Adaptive (smooth levels, milestone 17 step
// 4.2d): a cell refined for geometry alone may take its other sub-points' direct light bilinear
// between its four corners' (the first-pass samples); the layout never changes, only how values are obtained.

#include <scene/BakeScene.h>
#include <scene/FitTypes.h>
#include <scene/SampleScene.h>

#include <math/vec.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace hlradc::scene {

/// A bake's sample layout (its refined cells are decided once), kept across its lightstyles: the
/// points, the samples, per refined cell its samples and corner samples, and the first-pass samples (corners,
/// or every sample of a cell without four visible corners, and the fine points) evaluated every time.
/// Host form: the baker packs the samples for the device (pack_fit_samples).
struct FitSampleLayout {
    struct RefinedLuxel {
        std::uint32_t first{0};
        std::uint32_t count{0};
        std::array<std::int32_t, 4> corner{-1, -1, -1, -1};  ///< (0,0), (3,0), (0,3), (3,3); -1: hidden
        bool light{false};  ///< Refined because light varies there: always evaluated in full.
        std::uint32_t luxel{0};        ///< Its scene luxel.
        std::uint32_t first_pass_first{0};  ///< Where its samples start in the first pass when all are in it.
    };
    struct SubPointIndex {
        std::uint8_t a{0}, b{0};  ///< Its sub-point (255: a fine point).
    };
    std::vector<FitPoint> points;
    std::vector<std::uint32_t> sample_point;
    std::vector<SubPointIndex> sub;
    std::vector<RefinedLuxel> cells;
    std::vector<std::uint32_t> centres;  ///< Points whose value is the luxel's output.
    std::vector<std::uint32_t> first_pass;
    /// The light-refined cells (every sub-point a first-pass sample), by scene luxel ascending: (luxel, cell index).
    std::vector<std::pair<std::uint32_t, std::uint32_t>> light_cells;
    /// What does not depend on the style (milestone 18 step 1.A), per sample: its candidate sets, and
    /// the bilinear stencil reading the luxel indirect light at its point over its face's rectangle
    /// (scene luxels, weights as read_face rounds them).
    struct BilinearTaps {
        std::array<std::uint32_t, 4> luxel{};
        std::array<float, 4> weight{};
    };
    std::vector<std::uint32_t> emitter_set;
    std::vector<std::uint32_t> light_set;
    std::vector<BilinearTaps> stencil;
    /// Per sample in a footprint luxel's cell: the sample-scene luxel of the cell's sub-sample nearest to it
    /// (milestone 19 C1: cascade::BakeSettings::fit_footprint_indirect reads its indirect light there); kNoSubSample else.
    static constexpr std::uint32_t kNoSubSample = 0xFFFFFFFFu;
    std::vector<std::uint32_t> footprint_sub;
    /// The first-pass samples' candidate sets (the first-pass samples are evaluated for every style).
    std::vector<std::uint32_t> first_pass_emitter_set;
    std::vector<std::uint32_t> first_pass_light_set;
    bool built{false};

    [[nodiscard]] std::size_t sample_count() const noexcept { return sample_point.size(); }
};

/// fit_refined_cells' kinds: light varies within the cell (or next to such a cell), or the luxel is not a
/// plain sample of its face (or next to such a luxel). Only the second may be interpolated (adaptive).
inline constexpr std::uint8_t kFitRefinedGeometry = 1;
inline constexpr std::uint8_t kFitRefinedLight = 2;

/// The refined cells of a style (one kind per scene luxel of `sample_scene`, 0: not refined), as described above.
[[nodiscard]] std::vector<std::uint8_t> fit_refined_cells(const SampleScene& sample_scene, std::span<const std::uint32_t> flagged);

/// The layout of a bake's samples from its refined cells (`refined`, fit_refined_cells), built once.
[[nodiscard]] FitSampleLayout build_fit_sample_layout(const SampleScene& sample_scene, std::span<const std::uint8_t> refined);

/// A sample's indirect light (or any per-scene-luxel value) read through its stencil.
[[nodiscard]] math::Vec3 read_fit_stencil(const FitSampleLayout::BilinearTaps& stencil, std::span<const math::Vec3> values);

/// Of the luxels `flagged` (ascending), those whose cell is a light-refined cell of `layout`, with the
/// mean direct light (`first_pass_direct`: evaluate_fit_first_pass) of the visible sub-points inside the box `width`
/// luxels wide around the luxel's lattice point (the shadow anti-aliasing's box, cascade::
/// BakeSettings::shadow_aa_width), taken from its own cell and the light-refined cells around it on its face,
/// ascending: the integral the anti-aliasing kernel samples at 3 x 3 points, from points the fit evaluates
/// anyway. `rest` receives the other flagged luxels.
[[nodiscard]] std::vector<std::pair<std::uint32_t, math::Vec3>> fit_cell_means(const FitSampleLayout& layout, const BakeScene& scene,
                                                                               std::span<const math::Vec3> first_pass_direct,
                                                                               std::span<const std::uint32_t> flagged, float width,
                                                                               std::vector<std::uint32_t>& rest);

// ---- Collecting a style's values (milestone 33 step 3.6: the CPU half of the Vulkan baker's collection) --------
// The baker evaluates the direct light of the layout's first-pass samples, then of the samples interpolate_smooth_cells leaves
// pending; these functions make everything else. Each writes only its own slots per index (any thread count, the
// same bits).

/// The value of every point that is a cell centre: its cell's (luxel's) output. Other points 0 until assembled.
[[nodiscard]] std::vector<math::Vec3> fit_centre_values(const FitSampleLayout& layout, std::span<const math::Vec3> output);

/// Every sample's indirect light with `ambient` added: read through its stencil, or with `footprint_indirect`
/// (milestone 19 C1) a sample in a footprint luxel's cell reads the indirect light of the cell's nearest sub-sample
/// (its own level-0 cell's), not the luxels' bilinear stencil. `ambient` alone when `indirect` is empty.
[[nodiscard]] std::vector<math::Vec3> fit_sample_indirect(const FitSampleLayout& layout, std::span<const math::Vec3> indirect,
                                                          const math::Vec3& ambient, bool footprint_indirect);

/// The direct light known per sample, and which samples know it.
struct FitSampleDirect {
    std::vector<math::Vec3> direct;
    std::vector<std::uint8_t> known;
};

/// The first-pass samples' direct light (`first_pass_direct`, in layout.first-pass samples order): every first-pass sample is its own sample.
[[nodiscard]] FitSampleDirect fit_first_pass_direct(const FitSampleLayout& layout, std::span<const math::Vec3> first_pass_direct);

/// What interpolate_smooth_cells leaves and counts.
struct FitSmoothCells {
    std::vector<std::uint32_t> pending;    ///< The samples whose direct light is still to evaluate, in cell order.
    std::vector<std::uint8_t> smooth_cell; ///< With `census`: per cell, 1 when smooth (its four corners agree).
    std::size_t smooth{0}, rough{0};       ///< With `census`: cells with four first-pass corners, by the test.
    std::size_t interpolated{0};           ///< With `census`: samples interpolated.
};

/// The adaptive pass (milestone 17 step 4.2d): a cell refined for geometry alone with four first-pass corners whose values
/// (direct + `indirect_of`), encoded with the output curve (scale * L^exponent, at most 255, unrounded), differ by less
/// than `smooth_levels` on every channel takes its other samples' direct light bilinear between its corners
/// (`direct` updated); 0 levels interpolates nothing. Every other unknown sample of a cell is pending.
[[nodiscard]] FitSmoothCells interpolate_smooth_cells(const FitSampleLayout& layout, FitSampleDirect& direct,
                                                      std::span<const math::Vec3> indirect_of, float encoding_scale,
                                                      float encoding_exponent, double smooth_levels, bool census,
                                                      float encoding_shoulder_knee = 0.0f);

/// The style's point values: the pending samples' direct light (`evaluated`, in `pending` order) into `direct`, then
/// every sample's point = its direct + its indirect (`indirect_of`). `values` holds fit_centre_values' centres.
void assemble_fit_values(const FitSampleLayout& layout, std::span<const std::uint32_t> pending, std::span<const math::Vec3> evaluated,
                         FitSampleDirect& direct, std::span<const math::Vec3> indirect_of, std::span<math::Vec3> values);

}  // namespace hlradc::scene
