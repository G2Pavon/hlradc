#include <scene/BakeResult.h>

namespace hlradc::scene {

std::vector<FitPoint> style_fit_points(const BakeOutput& output, std::size_t k) {
    const BakeResult& result = output.results.at(k);
    if (!result.fit_points.empty() || result.fit_values.empty()) return result.fit_points;
    if (output.fit_layout.size() != result.fit_values.size()) return {};  // values without their layout: none
    std::vector<FitPoint> points = output.fit_layout;
    for (std::size_t i = 0; i < points.size(); ++i) points[i].value = result.fit_values[i];
    return points;
}

}  // namespace hlradc::scene
