#pragma once

// A census of the lightmap fit's samples (milestone 24 phase 0.1): what a
// bake's collection evaluated, interpolated and could have left out, per lightstyle. A diagnostic
// (VkBaker::collect_fit_census; the hidden instrument [.fit-census]), off by default: it adds host work
// to the collection and changes no result.

#include <math/vec.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hlradc::baker {

struct FitCensus {
    /// Per scene luxel: 1 where the bake's first style's shadow anti-aliasing flagged it, the input of
    /// scene::fit_refined_cells (with the scene, it gives the bake's refined cells and sample layout).
    std::vector<std::uint8_t> flagged;

    /// Evaluated samples that are not corners of their cell, in cells with four visible corners: how many
    /// end within 0.05, 0.5 and 1 output level (every channel, with their indirect light) of the value
    /// bilinear between the corners', which fit_smooth_output_levels would have given them.
    struct Near {
        std::size_t samples{0};
        std::array<std::size_t, 3> within{};
    };
    static constexpr std::array<double, 3> kNearLevels{0.05, 0.5, 1.0};
    /// The cells' classes: flagged by the anti-aliasing, the ring around flagged cells (refined for light,
    /// evaluated in full like them), refined for geometry and not smooth.
    enum : std::size_t { kLightFlagged = 0, kLightRing = 1, kGeometryRough = 2, kClasses = 3 };

    struct Style {
        std::size_t style{0};            ///< Index into bake_styles' `styles` (0 for a single bake).
        bool first_pass_early{false};        ///< The first-pass samples were evaluated before the bounces (the anti-aliasing).
        std::size_t first_pass{0};       ///< First-pass samples evaluated: corners, cells without four corners, light cells, fine points.
        std::size_t cells_smooth{0};     ///< Geometry cells with four corners within fit_smooth_output_levels: interpolated.
        std::size_t cells_rough{0};      ///< ... and beyond it: evaluated in full.
        std::size_t interpolated{0};     ///< Samples bilinear between their cell's corners.
        std::vector<std::uint32_t> evaluated;  ///< Pass 2's samples (the rough cells' other sub-points), layout sample indices, ascending.
        std::size_t zero_first_pass{0};      ///< First-pass samples whose direct light is exactly zero for the style.
        std::size_t zero_evaluated{0};   ///< Pass 2's samples the same.
        std::array<Near, kClasses> near{};
        std::size_t no_corner_samples{0};  ///< Evaluated samples of cells without four visible corners (no interpolation defined).
        /// Per layout sample, when the census keeps values (VkBaker::collect_fit_census's keep_values; milestone 25
        /// W1) and for the first style collected only: the direct light the collection assigned (evaluated, or
        /// bilinear between the corners of a smooth cell) and the indirect light the fit adds to it (with the
        /// ambient). Empty otherwise.
        std::vector<math::Vec3> direct;
        std::vector<math::Vec3> indirect;
    };
    std::vector<Style> styles;  ///< In the order the styles' samples were collected.
};

}  // namespace hlradc::baker
