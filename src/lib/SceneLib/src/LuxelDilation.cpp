#include <scene/LuxelDilation.h>

#include <vector>

namespace hlradc::scene {

namespace {

/// The dilation over `count` luxels, `is_known(i)` the luxels it starts from.
template <class IsKnown>
std::size_t dilate(std::span<math::Vec3> values, std::size_t count, std::span<const SceneFace> faces, IsKnown is_known) {
    std::size_t unreconstructed = 0;
    std::vector<unsigned char> known;
    std::vector<unsigned char> known_before;
    for (const SceneFace& surface : faces) {
        if (!surface.has_lightmap()) continue;
        const auto w = static_cast<std::size_t>(surface.width);
        const auto h = static_cast<std::size_t>(surface.height);
        const std::size_t first = surface.first_luxel;
        if (first + w * h > count || first + w * h > values.size()) continue;

        known.assign(w * h, 0);
        std::size_t valid = 0;
        std::size_t invalid = 0;
        for (std::size_t k = 0; k < w * h; ++k) {
            known[k] = is_known(first + k) ? 1 : 0;
            valid += known[k];
            invalid += static_cast<std::size_t>(1 - known[k]);
        }
        if (invalid == 0) continue;
        if (valid == 0) {
            unreconstructed += invalid;
            continue;
        }

        for (bool changed = true; changed;) {
            changed = false;
            known_before = known;
            for (std::size_t y = 0; y < h; ++y) {
                for (std::size_t x = 0; x < w; ++x) {
                    const std::size_t k = y * w + x;
                    if (known_before[k] != 0) continue;
                    math::Vec3 sum{};
                    float weight = 0.0f;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            const long nx = static_cast<long>(x) + dx;
                            const long ny = static_cast<long>(y) + dy;
                            if (nx < 0 || ny < 0 || nx >= static_cast<long>(w) || ny >= static_cast<long>(h)) continue;
                            const std::size_t n = static_cast<std::size_t>(ny) * w + static_cast<std::size_t>(nx);
                            if (known_before[n] == 0) continue;
                            const float wn = (dx == 0 || dy == 0) ? kDilationOrthogonalWeight : kDilationDiagonalWeight;
                            const math::Vec3 term = values[first + n] * wn;
                            sum = sum + term;
                            weight = weight + wn;
                        }
                    }
                    if (weight > 0.0f) {
                        values[first + k] = math::Vec3{sum.x / weight, sum.y / weight, sum.z / weight};
                        known[k] = 1;
                        changed = true;
                    }
                }
            }
        }
    }
    return unreconstructed;
}

}  // namespace

std::size_t dilate_unsampled_luxels(std::span<math::Vec3> values, std::span<const LuxelSample> luxels,
                                  std::span<const SceneFace> faces) {
    return dilate(values, luxels.size(), faces, [&](std::size_t i) { return luxels[i].is_sampled(); });
}

std::size_t dilate_masked_luxels(std::span<math::Vec3> values, std::span<const unsigned char> known,
                                  std::span<const SceneFace> faces) {
    return dilate(values, known.size(), faces, [&](std::size_t i) { return known[i] != 0; });
}

std::size_t count_invalid_luxels(std::span<const LuxelSample> luxels) noexcept {
    std::size_t n = 0;
    for (const LuxelSample& l : luxels) n += l.valid ? 0 : 1;
    return n;
}

}  // namespace hlradc::scene
