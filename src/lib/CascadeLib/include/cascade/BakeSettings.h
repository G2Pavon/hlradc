#pragma once

// The bake settings (milestone 22 step 4.1): what decides output bytes, apart from how the device is driven. The
// baker adds its execution tuning beside them (baker::VkBakerSettings, which holds these
// fields flat, takes their defaults from here and converts with bake_settings() / set_bake_settings()). The CLI's
// settings (lighting/Presets.h) are values of this struct.

#include <cascade/AmbientOcclusion.h>
#include <cascade/CascadeParams.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace hlradc::cascade {

struct BakeSettings {
    /// Bounces (Jacobi iterations): 0 is direct lighting only, exactly Milestone 6;
    /// bounce 1 adds the emitters, the sky dome and one reflection of the direct light, and
    /// every further bounce one more reflection (milestone 7, section 8.2). Default 4.
    std::uint32_t bounces{4};
    CascadeParams cascade_params{};
    /// Shadow anti-aliasing (box-integrated direct light at shadow kinks): a luxel whose direct light
    /// has a kink of at least `shadow_aa_threshold` output levels on its face (second difference) is
    /// re-evaluated as the mean over a 3 x 3 grid of points in a box `shadow_aa_width` luxels wide
    /// (VHLT's -blur 1.5 box) that it can reach. A luxel stands for its surface, so this is the integral
    /// of its own neighbourhood, not a filter of luxel values. 0 width = off (point samples, the
    /// pre-anti-aliasing output).
    float shadow_aa_width{1.5f};
    float shadow_aa_threshold{2.0f};
    /// Collect the lightmap fit's point samples (BakeResult::fit_points; milestone 17) when the scene
    /// has a FitTopology (SceneBuildOptions::build_fit_topology); batched lightstyles collect theirs after
    /// the batch, with the refined cells of the bake's first style.
    bool collect_fit_samples{true};
    /// A refined cell whose four corner sub-points agree within this many output levels on every
    /// channel takes its other sub-points' direct light bilinearly from them instead of evaluating
    /// them (milestone 17 step 4.2d); 0 evaluates every sub-point.
    float fit_smooth_output_levels{1.0f};
    /// Milestone 19 C1 (decision Q4): a fit sample in a footprint luxel's cell reads the indirect light
    /// of the cell's nearest sub-sample (the cascade's own level-0 cell there) instead of the luxels
    /// read bilinearly: the footprint luxel's value is the mean of sub-samples taken inside the open
    /// part of its cell, which the bilinear read places at the lattice point (plan 10.11, finding K1).
    /// On by default (plan 10.12): R lower or equal on every sample map; false: the reading before.
    bool fit_footprint_indirect{true};
    /// Optional baked ambient occlusion (milestone 30, cascade/AmbientOcclusion.h): off by default; a
    /// stylistic opt-in (the CLI's -ao low | high | dirt, -ao-strength, -ao-distance, -ao-gain).
    AoSettings ao{};
    /// Shading records (milestone 25 C2; cascade/ShadingRecord.h): every cascade hit is shaded through a 32-bit record
    /// (its bilinear cell's first luxel and two weights in 31 steps) instead of the exact bilinear read: traced, cached
    /// and replayed hits alike, so a replay gathers without a ray. A scene the records cannot address
    /// (shading_records_fit) shades by the exact read. Changes output bytes (the weights' steps); default on (milestone
    /// 33 step 3.1 moved it here from the Vulkan baker's tuning). The CPU twin (cascade::TraceInputs) keeps the
    /// exact read as its default.
    bool shading_records{true};

    [[nodiscard]] friend constexpr bool operator==(const BakeSettings&, const BakeSettings&) noexcept = default;
};

/// What is wrong with `settings` (empty: nothing; milestone 33 step 5.4): the cascade's parameters when there are
/// bounces (a direct-only bake builds no cascade), the anti-aliasing's width and threshold and the fit's smooth levels
/// finite and not negative, and the ambient occlusion's ranges. The baker refuses what this refuses.
[[nodiscard]] inline std::string validate(const BakeSettings& settings) {
    if (settings.bounces >= 1) {
        if (std::string why = validate(settings.cascade_params); !why.empty()) return "cascade: " + why;
    }
    const auto non_negative = [](float v) { return std::isfinite(v) && v >= 0.0f; };
    if (!non_negative(settings.shadow_aa_width)) return "shadow_aa_width must be finite and not negative";
    if (!non_negative(settings.shadow_aa_threshold)) return "shadow_aa_threshold must be finite and not negative";
    if (!non_negative(settings.fit_smooth_output_levels)) return "fit_smooth_output_levels must be finite and not negative";
    return validate(settings.ao);
}

}  // namespace hlradc::cascade
