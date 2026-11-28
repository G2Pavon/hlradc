#include <scene/Texlights.h>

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
