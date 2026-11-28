#include <bsp/BrushModels.h>

#include <algorithm>
#include <charconv>

namespace hlradc::bsp {

std::optional<std::uint32_t> parse_model_reference(std::string_view value) noexcept {
    if (value.size() < 2 || value[0] != '*') return std::nullopt;
    const std::string_view digits = value.substr(1);
    if (!std::ranges::all_of(digits, [](char c) { return c >= '0' && c <= '9'; })) return std::nullopt;
    std::uint32_t index = 0;
    const auto [end, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), index);
    if (ec != std::errc{} || end != digits.data() + digits.size()) return std::nullopt;
    return index;
}

std::vector<std::uint32_t> face_model_indices(const BspFile& bsp) {
    std::vector<std::uint32_t> out(bsp.faces.size(), kNoModel);
    for (std::size_t m = 0; m < bsp.models.size(); ++m) {
        const DModel& model = bsp.models[m];
        if (model.firstface < 0 || model.numfaces <= 0) continue;
        const auto first = std::min(static_cast<std::size_t>(model.firstface), out.size());
        const auto last = std::min(first + static_cast<std::size_t>(model.numfaces), out.size());
        for (std::size_t f = first; f < last; ++f) {
            if (out[f] == kNoModel) out[f] = static_cast<std::uint32_t>(m);
        }
    }
    return out;
}

}  // namespace hlradc::bsp
