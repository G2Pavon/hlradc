#pragma once

// The lightmap fit stage (milestone 17, section 14): turns a bake's point
// samples into the luxel values whose engine reconstruction is closest to the truth band-limited to the
// format's resolution (the correctness definition). Baker-agnostic: it sees only point samples (where, on
// which face, with which linear irradiance) and the scene's geometry.
//
//  * FitTopology (scene time, builder::build_fit_topology): faces joined into groups by pieces of
//    boundary they share with a coplanar face or across a fold within the smoothing angle (one model;
//    emitter faces and faces without a lightmap are left out); the pieces (ties); per luxel cell the
//    16-bit mask of its 4 x 4 sub-points (fit_subpoint) that are visible (inside its polygon, trace
//    origin out of solid), which the baker samples where light varies within the cell.
//  * fit_lightmaps (per lightstyle, after the bake): each sample's linear light averaged with a tent of
//    radius `tent_radius` luxels in its face's lattice over the samples of its group whose luxel cell is
//    reached from its own by a clear segment between trace origins (and between the cells' visible points
//    nearest their lattice points, milestone 21; cells of one face and faces joined by a fold need no test: a flat face is
//    split where an occluder stands on it, and the segment would cut a fold); encoded per channel; then per
//    group and channel the least-squares
//    fit of scene/LightmapFit.h: the samples (weighted by area), ties every 2 units along the pieces,
//    smoothness, each luxel bounded by the targets of the group's samples under its support (exterior
//    luxels included: they may meet a neighbour across a fold; nothing overshoots the light there; only
//    samples reached from the luxel's own face, milestone 21).
//    Returns linear irradiance per luxel whose encoding is the fitted bytes; luxels of faces without a
//    group or without samples keep the bake's value.

#include <bsp/LightmapEncoding.h>
#include <bvh/BvhTypes.h>
#include <math/vec.h>
#include <scene/LightmapFitOptions.h>
#include <scene/FitTypes.h>
#include <scene/LightmapFit.h>
#include <scene/LuxelSample.h>
#include <scene/ChartFrame.h>
#include <scene/BakeResult.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace hlradc::scene {

struct BakeScene;

struct LightmapFitStats {
    std::size_t groups{0};
    std::size_t fitted_luxels{0};
    std::size_t points{0};
    std::size_t dark_groups{0};    ///< Groups left as baked (LightmapFitOptions::dark_output_levels) ...
    std::size_t dark_unknowns{0};  ///< ... and their luxels.
    std::uint32_t sweeps_worst{0};
    std::size_t unconverged{0};  ///< Group-channels stopped by max_sweeps.
    std::size_t largest_group{0};      ///< Unknowns (luxels) of the largest group.
    std::size_t supported_channels{0}; ///< Luxel-channels whose bounds (the target's range under their support) span >= 1 byte.
    std::size_t channels_at_bound{0};  ///< Of which the solution ends on a bound (within 1e-6 byte).
    double prepare_ms{0.0};     ///< prepare_fit (reachability, systems, supports).
    double prepare_reach_ms{0.0};  ///< Of which the cells' reachability (and the points' order before it).
    double prepare_lists_ms{0.0};     ///< Of which the separable band limit's direct lists.
    double prepare_supports_ms{0.0};  ///< Of which the bound supports.
    double prepare_groups_ms{0.0};    ///< Of which the groups' geometry and systems.
    std::size_t factor_fallback_pivots{0};  ///< IC(0) rows whose pivot took the diagonal (FitSystem::Ic0Factor).
    double band_limit_ms{0.0};  ///< apply_fit: the targets.
    double solve_ms{0.0};       ///< apply_fit: the solves.
    /// apply_fit by piece (milestone 18 step 1.0). Thread times (summed over the worker threads, so
    /// they exceed the wall times above on several cores):
    double band_grid_ms{0.0};       ///< The separable tent on the faces' grids.
    double band_pairwise_ms{0.0};   ///< The pairs summed directly (other faces, centres) and the encoding.
    std::uint64_t band_pairwise_count{0};  ///< Those pairs (point, neighbour), tent weight computed per style.
    /// The solve by group size: unknowns < 256, < 4096, < 32768, >= 32768.
    struct SolveBucket {
        std::size_t groups{0};
        std::size_t unknowns{0};
        double setup_ms{0.0};  ///< Thread time: bounds, right-hand sides, start values (3 channels).
        double solve_ms{0.0};  ///< Thread time: solve_fit_system (3 channels).
        std::uint64_t cg_iterations{0};
        std::uint64_t sweeps{0};
    };
    static constexpr std::array<std::size_t, 3> kSolveBucketLimits{256, 4096, 32768};
    std::array<SolveBucket, 4> solve_buckets{};
    double largest_solve_ms{0.0};  ///< The largest group's setup + its slowest channel's solve: the solve's critical path.
    std::uint64_t largest_cg_iterations{0};
    std::uint64_t largest_sweeps{0};
};

/// Everything of a fit that does not depend on the samples' values (milestone 17 step 4.2d): the
/// points' order by cell, each cell's reachable neighbour cells (the band limit's segment tests), and
/// per group its least-squares geometry, prepared system and bound supports. Prepared once for a
/// sample layout (positions, faces, cells, weights) and applied to every lightstyle that has it.
struct FitPlan;

struct FitPlanDeleter {
    void operator()(FitPlan* plan) const noexcept;
};
using FitPlanPtr = std::unique_ptr<FitPlan, FitPlanDeleter>;

/// The plan of `points`' layout (their values are ignored). `occluders` (the BVH of scene.occluders)
/// tests the band limit's segments; null: none tested.
[[nodiscard]] FitPlanPtr prepare_fit(const BakeScene& scene, std::span<const FitPoint> points, const bvh::Bvh* occluders,
                                     const LightmapFitOptions& options = {}, LightmapFitStats* stats = nullptr);

/// Whether `points` have the layout `plan` was prepared for (same count, faces, cells, positions, weights).
[[nodiscard]] bool fit_plan_matches(const FitPlan& plan, std::span<const FitPoint> points) noexcept;

/// The number of points `plan` was prepared for.
[[nodiscard]] std::size_t fit_plan_points(const FitPlan& plan) noexcept;

/// The fitted output (one linear value per scene luxel) for `points` (the plan's layout, with this
/// style's values) and `baked` (the bake's output per luxel: the start of the fit and the value of
/// luxels it leaves alone).
[[nodiscard]] std::vector<math::Vec3> apply_fit(const FitPlan& plan, const BakeScene& scene, std::span<const FitPoint> points,
                                                std::span<const math::Vec3> baked, const bsp::LightmapEncoding& encoding,
                                                const LightmapFitOptions& options = {}, LightmapFitStats* stats = nullptr);

/// The same from the points' values alone (`values[i]`: the value of point i of the layout `plan` was
/// prepared for; fit_plan_points(plan) of them).
[[nodiscard]] std::vector<math::Vec3> apply_fit(const FitPlan& plan, const BakeScene& scene, std::span<const math::Vec3> values,
                                                std::span<const math::Vec3> baked, const bsp::LightmapEncoding& encoding,
                                                const LightmapFitOptions& options = {}, LightmapFitStats* stats = nullptr);

/// apply_fit of a grey quantity (one value per point and per luxel; milestone 32 step 1.1): one channel band-limited,
/// bounded and solved instead of three equal ones. Each value equals apply_fit's .x on {v, v, v} bit for bit.
[[nodiscard]] std::vector<float> apply_fit_grey(const FitPlan& plan, const BakeScene& scene, std::span<const float> values,
                                                std::span<const float> baked, const bsp::LightmapEncoding& encoding,
                                                const LightmapFitOptions& options = {});

/// prepare_fit then apply_fit.
[[nodiscard]] std::vector<math::Vec3> fit_lightmaps(const BakeScene& scene, std::span<const FitPoint> points,
                                                    std::span<const math::Vec3> baked, const bsp::LightmapEncoding& encoding,
                                                    const bvh::Bvh* occluders, const LightmapFitOptions& options = {},
                                                    LightmapFitStats* stats = nullptr);

// The fit as a run's stages (milestone 39 step 2.1, src/FitStyles.cpp): functions of their arguments, on the caller's
// thread (the fit's loops on the pool). What the fit's code can still throw (an allocation of a large map) is returned
// as the error "the lightmap fit failed: ...", never thrown.

/// The plan of a bake's fit layout (prepare_fit) with the scene's occluder BVH (BakeScene::occluder_tree), built here
/// when the scene carries none (a scene built by a test). Adds prepare_fit's times to `stats`.
[[nodiscard]] std::expected<FitPlanPtr, std::string> plan_fit(const BakeScene& scene, std::span<const FitPoint> layout,
                                                              const LightmapFitOptions& options = {},
                                                              LightmapFitStats* stats = nullptr);

/// A light call's results after the fit (fit_styles).
struct FittedStyles {
    std::vector<BakeResult> results;  ///< In the order given; each fitted one's irradiance fitted, its fit data released.
    LightmapFitStats stats;           ///< Summed in style order (add_fit_stats), plans prepared here included.
    std::size_t styles{0};            ///< The results fitted.
};

/// The lightmap fit of a light call's results, `results[i]` being the bake's style layer `layers[i]` (as many), taken by
/// value and returned fitted, in order. First the validation of the bake's values (each layer to be fitted: irradiance
/// and fit data finite, else "the baker returned a non-finite value for style layer k": the encoding would turn a NaN
/// into 255 without a word, the band limit spread it over a tent). Then per result, as BakeResult says:
///  * fit_values: apply_fit with `plan`, the plan of the bake's fit layout (BakeOutput::fit_layout); without it, or
///    with another count, "the baker reported fit values without their layout";
///  * fit_points: apply_fit with a plan of their own layout, prepared here and kept for the next result while the
///    layout is the same (`plan` serves when it matches);
///  * neither, or not one value per scene luxel: left as it is, not counted.
/// A scene without a fit topology fits nothing.
[[nodiscard]] std::expected<FittedStyles, std::string> fit_styles(const BakeScene& scene, const FitPlan* plan,
                                                                  std::span<const std::size_t> layers, std::vector<BakeResult> results,
                                                                  const bsp::LightmapEncoding& encoding,
                                                                  const LightmapFitOptions& options = {});

/// Adds one fit's statistics to a run's: counts and times summed, the largest group and the solve buckets' group
/// and unknown counts as maxima (every style has the same groups).
void add_fit_stats(LightmapFitStats& total, const LightmapFitStats& fit);

}  // namespace hlradc::scene
