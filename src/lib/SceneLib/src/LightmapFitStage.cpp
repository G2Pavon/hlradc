#include <scene/LightmapFitStage.h>

// The lightmap fit stage (scene/LightmapFitStage.h): fit_lightmaps prepares a plan (prepare_fit,
// LightmapFitPrepare.cpp) and applies it (apply_fit, LightmapFitApply.cpp); a bake with several
// lightstyles prepares once and applies per style. Then the plan's queries and the sub-point geometry.

#include "FitPlan.h"

#include <scene/BakeScene.h>

#include <cstddef>
#include <vector>

namespace hlradc::scene {

using math::Vec3;

std::vector<Vec3> fit_lightmaps(const BakeScene& scene, std::span<const FitPoint> points, std::span<const Vec3> baked,
                                const bsp::LightmapEncoding& encoding, const bvh::Bvh* occluders, const LightmapFitOptions& options,
                                LightmapFitStats* stats) {
    if (scene.fit_topology.empty() || points.empty()) return std::vector<Vec3>(baked.begin(), baked.end());
    LightmapFitStats prepare_stats;
    const FitPlanPtr plan = prepare_fit(scene, points, occluders, options, &prepare_stats);
    auto out = apply_fit(*plan, scene, points, baked, encoding, options, stats);
    if (stats != nullptr) stats->prepare_ms = prepare_stats.prepare_ms;
    return out;
}

bool fit_plan_matches(const FitPlan& plan, std::span<const FitPoint> points) noexcept {
    if (points.size() != plan.input_count) return false;
    for (std::size_t k = 0; k < plan.layout.size(); ++k) {
        const FitPoint& a = plan.layout[k];
        const FitPoint& b = points[plan.order[k]];
        if (a.face != b.face || a.luxel != b.luxel || a.weight != b.weight || !(a.position == b.position)) return false;
    }
    return true;
}

std::size_t fit_plan_points(const FitPlan& plan) noexcept { return plan.input_count; }

void FitPlanDeleter::operator()(FitPlan* plan) const noexcept { delete plan; }

math::Vec3 fit_subpoint(const ChartFrame& chart, const LuxelSample& luxel, int a, int b) noexcept {
    const float du = (static_cast<float>(a) + 0.5f) / static_cast<float>(kFitGrid) - 0.5f;
    const float dv = (static_cast<float>(b) + 0.5f) / static_cast<float>(kFitGrid) - 0.5f;
    return chart.to_world(static_cast<float>(luxel.lattice_u) + du, static_cast<float>(luxel.lattice_v) + dv);
}

}  // namespace hlradc::scene
