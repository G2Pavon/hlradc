#pragma once

#include <bsp/BspError.h>

#include <math/vec.h>

#include <array>
#include <cstddef>
#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hlradc::bsp {

/// Up to four numbers scanned from a value like "255 128 0 300".
struct NumberList {
    std::array<double, 4> values{};
    std::size_t count{0};
};

/// Transparent hashing so keyvalues can be looked up by string_view.
struct StringHash {
    using is_transparent = void;
    [[nodiscard]] std::size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
};

/// One `{ "key" "value" ... }` block of LUMP_ENTITIES, with no interpretation
/// of what the keys mean. Meaning (lights, ...) is assigned by
/// higher layers.
struct BspEntity {
    using KeyValues = std::unordered_map<std::string, std::string, StringHash, std::equal_to<>>;

    std::string classname;   ///< Value of the `classname` key; empty if absent.
    /// Every key/value pair except `classname`. When a key repeats, its first
    /// occurrence wins.
    KeyValues keyvalues;

    /// Value of `key` (never `classname`; use the field), or nullopt.
    [[nodiscard]] std::optional<std::string_view> get(std::string_view key) const noexcept;
    /// First three numbers of `key` ("x y z"), or nullopt if absent or fewer than three.
    [[nodiscard]] std::optional<math::Vec3> get_vec3(std::string_view key) const;
    /// First number of `key`, or `fallback` if absent or not a number.
    [[nodiscard]] float get_float(std::string_view key, float fallback = 0.0f) const;
    /// Up to four leading numbers of `key`; scanning stops at the first non-number.
    [[nodiscard]] NumberList get_numbers(std::string_view key) const;
};

class EntityParser {
public:
    /// Tokenize an entity lump. Parsing stops at the first NUL byte (the lump
    /// is NUL-terminated on disk). An empty lump yields no entities.
    [[nodiscard]] static std::expected<std::vector<BspEntity>, BspError> parse(std::string_view lump);
};

}  // namespace hlradc::bsp
