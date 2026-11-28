#include <scene/Footprint.h>


namespace hlradc::scene {

void average_footprints(std::span<math::Vec3> values, std::span<const FootprintLuxel> footprint, std::size_t sample_base) {
    for (const FootprintLuxel& f : footprint) {
        if (f.sample_count == 0 || f.luxel >= values.size()) continue;
        const std::size_t first = sample_base + f.first_sample;
        if (first + f.sample_count > values.size()) continue;
        math::Vec3 sum{};
        for (std::uint32_t k = 0; k < f.sample_count; ++k) sum = sum + values[first + k];
        const auto n = static_cast<float>(f.sample_count);
        values[f.luxel] = math::Vec3{sum.x / n, sum.y / n, sum.z / n};
    }
}

}  // namespace hlradc::scene
