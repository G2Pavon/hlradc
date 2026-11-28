#include <lighting/BakeAndFit.h>

#include <parallel/Task.h>
#include <scene/StageClock.h>

#include <cstddef>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace hlradc::lighting {

/// The bake pulled one light call at a time (milestone 39 steps 2.3, 2.6), with the fit beside it in scoped tasks, on
/// the schedule it had until then (a thread beside the bake): the plan from the moment the first light call placed the
/// layout, -ao dirt's factor fitted after it once that call's direct light is done, each light call's fit beside the
/// next call, the last call's beside the release of the bake's geometry. Each task reads inputs that outlive it (the
/// run's inputs, the bake's layout and factor, taken on this thread) and returns what it made; RunFit takes it on this
/// thread.
scene::BakeAndFit bake_and_fit(const scene::LightingInputs& inputs, baker::VkBaker& baker) {
    using Planned = std::expected<scene::PlannedFit, std::string>;
    using Fitted = std::expected<scene::FittedStyles, std::string>;
    scene::BakeAndFit made{scene::BakeOutput{}, {}, {}};
    scene::StageClock clock(made.stages);
    clock.next("lighting: bake");
    auto started = baker.start_styles(inputs.scene(), inputs.styles);
    if (!started) {
        made.baked = std::unexpected(std::move(started.error()));
        clock.next("lighting: fit tail");
        clock.end();  // the stages recorded before `made` leaves
        return made;
    }
    baker::StylesBake& bake = *started;
    scene::RunFit& fit = made.fit;
    const scene::BakeScene& scene = inputs.scene();
    // With the anti-aliasing the first light call placed the layout when the bake started (StylesBake::fit_layout); the
    // baker never writes it, nor the factor, while the bake goes on, nor moves them before finish().
    const std::span<const scene::FitPoint> layout = bake.fit_layout();
    const std::span<const float> factor = bake.luxel_factor();
    const std::span<const float> factor_at_layout = bake.luxel_factor_at_fit_points();
    parallel::Task<Planned> planning;
    if (!layout.empty()) {
        planning = parallel::Task<Planned>(
            [&inputs, layout] { return scene::plan_bake_fit(inputs.scene(), layout, {}, {}, inputs.encoding, inputs.fit_options); });
    }
    std::vector<scene::BakeResult> results(inputs.styles.size());
    std::vector<std::size_t> fitting_layers;
    parallel::Task<Fitted> fitting;  // a light call's fit
    const auto keep_fitting = [&] {
        if (!fitting) return;
        std::vector<scene::BakeResult> kept = fit.keep_fitted(fitting.get(), fitting_layers.size());
        for (std::size_t j = 0; j < fitting_layers.size(); ++j) results[fitting_layers[j]] = std::move(kept[j]);
    };
    // Every task waited for before the bake hands its layout and factor out, and before this returns.
    const auto wait_for_tasks = [&] {
        if (planning) fit.keep_plan(planning.get());
        keep_fitting();
    };
    const auto failed = [&](scene::BakeError error) {
        wait_for_tasks();
        made.baked = std::unexpected(std::move(error));
        clock.next("lighting: fit tail");
        clock.end();
        return std::move(made);
    };
    if (auto direct = bake.light_direct(); !direct) return failed(std::move(direct.error()));
    if (planning && !factor.empty()) {
        // The factor's fit follows the plan's, from here: after the first light call's direct light (and its memory peak).
        planning = parallel::Task<Planned>([&inputs, factor, factor_at_layout, plan = std::move(planning)]() mutable {
            return scene::fit_bake_factor(plan.get(), inputs.scene(), factor, factor_at_layout, inputs.encoding, inputs.fit_options);
        });
    }
    scene::BakeOutput output;
    while (!bake.done()) {
        auto lit = bake.light_next();
        if (!lit) return failed(std::move(lit.error()));
        const bool last = bake.done();
        if (last) clock.next("lighting: fit tail");
        wait_for_tasks();
        // Without the anti-aliasing the layout came with this (first) call's fit samples: its preparation here, in sequence.
        if (!fit.plan && !fit.failed() && !bake.fit_layout().empty()) {
            fit.keep_plan(scene::plan_bake_fit(scene, bake.fit_layout(), bake.luxel_factor(), bake.luxel_factor_at_fit_points(), inputs.encoding,
                                               inputs.fit_options));
        }
        if (fit.failed()) {
            for (std::size_t j = 0; j < lit->styles.size(); ++j) results[lit->styles[j]] = std::move(lit->results[j]);
        } else {
            fitting_layers = lit->styles;
            fitting = parallel::Task<Fitted>([&inputs, plan = fit.plan.get(), layers = fitting_layers, call = std::move(lit->results)]() mutable {
                return scene::fit_light_call(inputs, plan, layers, std::move(call));
            });
        }
        if (last) {
            output = bake.finish();  // the bake's geometry released beside the last call's fit
            keep_fitting();
        }
    }
    output.results = std::move(results);
    made.baked = std::move(output);
    clock.end();
    return made;
}

}  // namespace hlradc::lighting
