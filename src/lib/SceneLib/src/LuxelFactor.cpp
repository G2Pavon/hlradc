#include <scene/LuxelFactor.h>

namespace hlradc::scene {

std::vector<float> fit_luxel_factor(const FitPlan& plan, const BakeScene& scene, std::span<const float> at_points,
                                    std::span<const float> per_luxel, const bsp::LightmapEncoding& encoding,
                                    const LightmapFitOptions& options) {
    std::vector<float> values(at_points.size());
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = at_points[i] * kLuxelFactorFitScale;
    std::vector<float> baked(per_luxel.size());
    for (std::size_t i = 0; i < baked.size(); ++i) baked[i] = per_luxel[i] * kLuxelFactorFitScale;
    // A grey factor: one channel fitted (milestone 32 step 1.1), continuous (no integer byte snap at 1/4 scale).
    LightmapFitOptions continuous = options;
    continuous.integer_polish = false;
    std::vector<float> out = apply_fit_grey(plan, scene, values, baked, encoding, continuous);
    for (float& f : out) f = std::clamp(f / kLuxelFactorFitScale, 0.0f, 1.0f);
    for (const DirtPoint& p : scene.dirt_points) {
        if (p.luxel < out.size() && p.luxel < per_luxel.size()) out[p.luxel] = std::min(out[p.luxel], per_luxel[p.luxel]);
    }
    return out;
}

}  // namespace hlradc::scene
