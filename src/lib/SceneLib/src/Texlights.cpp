#include <scene/Texlights.h>

#include <scene/LightUnits.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <optional>

namespace hlradc::scene {
namespace {

bool iequals(std::string_view a, std::string_view b) {
    return std::ranges::equal(a, b, [](char x, char y) {
        return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
    });
}

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f'; }

std::string_view trim(std::string_view text) {
    std::size_t first = 0;
    while (first < text.size() && is_space(text[first])) ++first;
    std::size_t last = text.size();
    while (last > first && is_space(text[last - 1])) --last;
    return text.substr(first, last - first);
}

/// Whitespace-separated tokens of `text`.
std::vector<std::string_view> tokens(std::string_view text) {
    std::vector<std::string_view> out;
    std::size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && is_space(text[i])) ++i;
        const std::size_t start = i;
        while (i < text.size() && !is_space(text[i])) ++i;
        if (i > start) out.push_back(text.substr(start, i - start));
    }
    return out;
}

/// `_light` notation from number tokens: 1 (grey), 3 (RGB) or 4 (RGB / 255 * I) finite, non-negative
/// numbers; nullopt otherwise.
std::optional<math::Vec3> parse_value(std::span<const std::string_view> numbers) {
    if (numbers.size() != 1 && numbers.size() != 3 && numbers.size() != 4) return std::nullopt;
    double v[4] = {0, 0, 0, 0};
    for (std::size_t k = 0; k < numbers.size(); ++k) {
        const std::string_view t = numbers[k];
        const auto [end, ec] = std::from_chars(t.data(), t.data() + t.size(), v[k]);
        if (ec != std::errc{} || end != t.data() + t.size() || !std::isfinite(v[k]) || v[k] < 0.0) return std::nullopt;
    }
    if (numbers.size() == 1) return math::Vec3{static_cast<float>(v[0]), static_cast<float>(v[0]), static_cast<float>(v[0])};
    const double scale = numbers.size() == 4 ? v[3] / 255.0 : 1.0;
    return math::Vec3{static_cast<float>(v[0] * scale), static_cast<float>(v[1] * scale), static_cast<float>(v[2] * scale)};
}

/// `color255` notation: 3 finite, non-negative numbers in 0..255, returned normalized by 1/255.
std::optional<math::Vec3> parse_color255(std::span<const std::string_view> numbers) {
    if (numbers.size() != 3) return std::nullopt;
    double v[3] = {0, 0, 0};
    for (std::size_t k = 0; k < 3; ++k) {
        const std::string_view t = numbers[k];
        const auto [end, ec] = std::from_chars(t.data(), t.data() + t.size(), v[k]);
        if (ec != std::errc{} || end != t.data() + t.size() || !std::isfinite(v[k]) || v[k] < 0.0) return std::nullopt;
    }
    return math::Vec3{static_cast<float>(v[0] / 255.0), static_cast<float>(v[1] / 255.0), static_cast<float>(v[2] / 255.0)};
}

}  // namespace

const TexlightEntry* TexlightTable::find(std::string_view texture) const {
    for (const TexlightEntry& e : entries_) {
        if (iequals(e.name, texture)) return &e;
    }
    return nullptr;
}

void TexlightTable::add(TexlightEntry entry) {
    if (find(entry.name) == nullptr) entries_.push_back(std::move(entry));
}

TexlightTable TexlightTable::parse_rad(std::string_view text, std::string_view source, std::vector<std::string>& warnings) {
    TexlightTable table;
    std::size_t line_number = 0;
    while (!text.empty()) {
        const std::size_t eol = text.find('\n');
        std::string_view line = text.substr(0, eol);
        text = eol == std::string_view::npos ? std::string_view{} : text.substr(eol + 1);
        ++line_number;
        if (const std::size_t comment = line.find("//"); comment != std::string_view::npos) line = line.substr(0, comment);
        const std::vector<std::string_view> t = tokens(line);
        if (t.empty()) continue;
        const auto value = parse_value(std::span(t).subspan(1));
        if (!value) {
            warnings.push_back(std::string(source) + ":" + std::to_string(line_number) + ": bad texture light '" +
                               std::string(line) + "' (needs NAME and 1, 3 or 4 non-negative numbers), ignored");
            continue;
        }
        table.add(TexlightEntry{std::string(t[0]), *value, std::string(source)});
    }
    return table;
}

TexlightTable TexlightTable::from_entities(std::span<const bsp::BspEntity> entities, std::vector<std::string>& warnings) {
    TexlightTable table;
    for (const bsp::BspEntity& e : entities) {
        const auto raw_tex = e.get("_tex");
        const std::string_view tex = raw_tex ? trim(*raw_tex) : std::string_view{};
        const bool is_light_surface = e.classname == "light_surface";
        const bool is_converted = e.classname != "info_texlights" && !tex.empty();
        if (!is_light_surface && !is_converted) continue;
        if (tex.empty()) {
            warnings.push_back("light_surface: missing '_tex', ignored");
            continue;
        }
        const std::string name(tex);
        math::Vec3 value{kEmissiveFallbackLmu, kEmissiveFallbackLmu, kEmissiveFallbackLmu};
        if (const auto raw_light = e.get("_light")) {
            const std::vector<std::string_view> t = tokens(*raw_light);
            if (!t.empty()) {
                const auto parsed = parse_value(t);
                if (!parsed) {
                    warnings.push_back("light_surface: bad '_light' value for '" + name + "' \"" + std::string(*raw_light) +
                                       "\", ignored");
                    continue;
                }
                value = *parsed;
            }
        }
        std::optional<math::Vec3> texcolor_override;
        if (const auto raw_texcolor = e.get("_texcolor")) {
            const std::vector<std::string_view> t = tokens(*raw_texcolor);
            if (!t.empty()) {
                texcolor_override = parse_color255(t);
                if (!texcolor_override) {
                    warnings.push_back("light_surface: bad '_texcolor' value for '" + name + "' \"" + std::string(*raw_texcolor) +
                                       "\", using texture color");
                }
            }
        }
        table.add(TexlightEntry{name, value, "light_surface", true, texcolor_override});
    }
    for (const bsp::BspEntity& e : entities) {
        if (e.classname != "info_texlights") continue;
        std::vector<std::pair<std::string_view, std::string_view>> keys(e.keyvalues.begin(), e.keyvalues.end());
        std::ranges::sort(keys);  // deterministic order (keys within one entity are unique anyway)
        for (const auto& [key_view, value] : keys) {
            const std::string key(key_view);
            if (key == "classname" || key == "origin") continue;
            const std::vector<std::string_view> t = tokens(value);
            const auto parsed = parse_value(t);
            if (!parsed) {
                warnings.push_back("info_texlights: bad texture light '" + key + "' \"" + std::string(value) + "\", ignored");
                continue;
            }
            table.add(TexlightEntry{key, *parsed, "info_texlights"});
        }
    }
    return table;
}

void TexlightTable::merge_under(const TexlightTable& lower) {
    for (const TexlightEntry& e : lower.entries_) add(e);
}

bool is_emissive_fallback_texture(std::string_view name) noexcept {
    constexpr std::string_view kPrefix = "emissive_";
    return name.size() >= kPrefix.size() &&
           std::ranges::equal(name.substr(0, kPrefix.size()), kPrefix,
                              [](char a, char b) { return std::tolower(static_cast<unsigned char>(a)) == b; });
}

}  // namespace hlradc::scene
