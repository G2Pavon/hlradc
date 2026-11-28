#include <scene/LightmapFitStage.h>

// The lightmap fit as a run's stages (scene/LightmapFitStage.h, milestone 39 step 2.1): the plan of a bake's layout,
// then each light call's results validated and fitted in order. Until milestone 39 a thread of the scene library did the
// same beside the bake, as the baker reported each style.

#include <scene/BakeScene.h>

#include <bvh/BvhBuilder.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <memory>
#include <utility>

namespace hlradc::scene {

namespace {

using math::Vec3;

bool is_finite(const Vec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
bool all_finite(std::span<const Vec3> values) { return std::ranges::all_of(values, is_finite); }

/// What the fit's stages can still throw becomes their error.
template <class Stage>
auto guarded(Stage&& stage) -> decltype(stage()) {
    try {
        return stage();
    } catch (const std::exception& e) {
        return std::unexpected(std::string("the lightmap fit failed: ") + e.what());
    } catch (...) {
        return std::unexpected(std::string("the lightmap fit failed"));
    }
}

/// Whether the fit takes this result: fit data, and one value per scene luxel.
bool fits(const BakeScene& scene, const BakeResult& r) {
    return (!r.fit_values.empty() || !r.fit_points.empty()) && r.irradiance.size() == scene.luxels.size();
}

/// The validation of the bake's values, before any is fitted: only the layers the fit takes.
std::expected<void, std::string> check_finite(const BakeScene& scene, std::span<const std::size_t> layers, std::span<const BakeResult> results) {
    for (std::size_t i = 0; i < results.size(); ++i) {
        const BakeResult& r = results[i];
        if (!fits(scene, r)) continue;
        const bool finite = all_finite(r.irradiance) && all_finite(r.fit_values) &&
                            std::ranges::all_of(r.fit_points, [](const FitPoint& p) { return is_finite(p.value); });
        if (!finite) return std::unexpected("the baker returned a non-finite value for style layer " + std::to_string(layers[i]));
    }
    return {};
}

/// prepare_fit with the scene's occluder BVH, or one built for it; prepare_fit's times added to `stats`.
std::expected<FitPlanPtr, std::string> prepare_plan(const BakeScene& scene, std::span<const FitPoint> layout,
                                                    const LightmapFitOptions& options, LightmapFitStats* stats) {
    std::shared_ptr<const bvh::Bvh> tree = scene.occluder_tree;
    if (!tree) {
        auto built = bvh::build_bvh(scene.occluders);
        if (!built) return std::unexpected("occluder BVH: " + built.error().message);
        tree = std::make_shared<const bvh::Bvh>(std::move(*built));
    }
    LightmapFitStats prepared;
    FitPlanPtr plan = prepare_fit(scene, layout, tree.get(), options, &prepared);
    if (stats != nullptr) {
        stats->prepare_ms += prepared.prepare_ms;
        stats->prepare_reach_ms += prepared.prepare_reach_ms;
        stats->prepare_lists_ms += prepared.prepare_lists_ms;
        stats->prepare_supports_ms += prepared.prepare_supports_ms;
        stats->prepare_groups_ms += prepared.prepare_groups_ms;
    }
    return plan;
}

}  // namespace

std::expected<FitPlanPtr, std::string> plan_fit(const BakeScene& scene, std::span<const FitPoint> layout,
                                                const LightmapFitOptions& options, LightmapFitStats* stats) {
    return guarded([&] { return prepare_plan(scene, layout, options, stats); });
}

void add_fit_stats(LightmapFitStats& total, const LightmapFitStats& fit) {
    total.points += fit.points;
    total.dark_groups += fit.dark_groups;
    total.dark_unknowns += fit.dark_unknowns;
    total.groups += fit.groups;
    total.prepare_ms += fit.prepare_ms;
    total.prepare_reach_ms += fit.prepare_reach_ms;
    total.prepare_lists_ms += fit.prepare_lists_ms;
    total.prepare_supports_ms += fit.prepare_supports_ms;
    total.prepare_groups_ms += fit.prepare_groups_ms;
    total.band_limit_ms += fit.band_limit_ms;
    total.solve_ms += fit.solve_ms;
    total.unconverged += fit.unconverged;
    total.largest_group = std::max(total.largest_group, fit.largest_group);
    total.supported_channels += fit.supported_channels;
    total.channels_at_bound += fit.channels_at_bound;
    total.band_grid_ms += fit.band_grid_ms;
    total.band_pairwise_ms += fit.band_pairwise_ms;
    total.band_pairwise_count += fit.band_pairwise_count;
    for (std::size_t b = 0; b < fit.solve_buckets.size(); ++b) {
        LightmapFitStats::SolveBucket& to = total.solve_buckets[b];
        const LightmapFitStats::SolveBucket& from = fit.solve_buckets[b];
        to.groups = std::max(to.groups, from.groups);  // per style the same groups
        to.unknowns = std::max(to.unknowns, from.unknowns);
        to.setup_ms += from.setup_ms;
        to.solve_ms += from.solve_ms;
        to.cg_iterations += from.cg_iterations;
        to.sweeps += from.sweeps;
    }
    total.largest_solve_ms += fit.largest_solve_ms;
    total.largest_cg_iterations += fit.largest_cg_iterations;
    total.largest_sweeps += fit.largest_sweeps;
}

std::expected<FittedStyles, std::string> fit_styles(const BakeScene& scene, const FitPlan* plan, std::span<const std::size_t> layers,
                                                    std::vector<BakeResult> results, const bsp::LightmapEncoding& encoding,
                                                    const LightmapFitOptions& options) {
    return guarded([&]() -> std::expected<FittedStyles, std::string> {
        if (layers.size() != results.size()) return std::unexpected(std::string("the lightmap fit was given results without their style layers"));
        FittedStyles fitted{std::move(results), {}, 0};
        if (scene.fit_topology.empty()) return fitted;
        if (auto finite = check_finite(scene, layers, fitted.results); !finite) return std::unexpected(std::move(finite.error()));
        FitPlanPtr own;  // the plan of whole points' layout, kept while the next result has the same one
        for (BakeResult& r : fitted.results) {
            if (!fits(scene, r)) continue;
            LightmapFitStats st;
            if (!r.fit_values.empty()) {
                if (plan == nullptr || r.fit_values.size() != fit_plan_points(*plan)) {
                    return std::unexpected(std::string("the baker reported fit values without their layout"));
                }
                r.irradiance = apply_fit(*plan, scene, std::span<const Vec3>(r.fit_values), r.irradiance, encoding, options, &st);
            } else {
                const FitPlan* used = plan != nullptr && fit_plan_matches(*plan, r.fit_points) ? plan : own.get();
                if (used == nullptr || !fit_plan_matches(*used, r.fit_points)) {
                    auto prepared = prepare_plan(scene, r.fit_points, options, &fitted.stats);
                    if (!prepared) return std::unexpected(std::move(prepared.error()));
                    own = std::move(*prepared);
                    used = own.get();
                }
                r.irradiance = apply_fit(*used, scene, r.fit_points, r.irradiance, encoding, options, &st);
            }
            add_fit_stats(fitted.stats, st);
            ++fitted.styles;
            std::vector<Vec3>().swap(r.fit_values);
            std::vector<FitPoint>().swap(r.fit_points);
        }
        return fitted;
    });
}

}  // namespace hlradc::scene
