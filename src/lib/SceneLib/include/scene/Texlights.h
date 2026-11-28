#pragma once

// Texture lights: textures that emit (milestone 8C, section 3.2).
//
// The reference compiler (VHLT v34) reads them from `info_texlights` entities, one key per texture:
//     { "classname" "info_texlights" "EMISSIVE_WHITE" "255 255 255 80" }
// The original compiler (qrad) read the same lines from `lights.rad` files:
//     EMISSIVE_WHITE 255 255 255 80
// Values use `_light`'s notation in lightmap units (lmu): one number V is grey V, three are the RGB
// values as given, four are RGB / 255 * I. Texture names compare case-insensitively.
//
// Within one source the FIRST entry of a name wins (VHLT's lookup returns the first match); across
// sources, BspSceneBuilder gives the map's `info_texlights` precedence over `<map>.rad`, and that
// over `lights.rad` (merge_under).

#include <bsp/EntityParser.h>
#include <math/vec.h>

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace hlradc::scene {

struct TexlightEntry {
    std::string name;    ///< Texture name as written.
    math::Vec3 value{};  ///< Per-channel value in lmu (the face's "base light").
    std::string source;  ///< Where it came from ("info_texlights", a file name), for messages.
};

class TexlightTable {
public:
    /// Parses `.rad` text: one `NAME r g b [i]` (or `NAME v`) per line; blank lines and `//`
    /// comments (whole-line or trailing) are ignored. Malformed or negative entries are skipped with
    /// a warning naming `source` and the line.
    [[nodiscard]] static TexlightTable parse_rad(std::string_view text, std::string_view source,
                                                 std::vector<std::string>& warnings);

    /// Every key of every `info_texlights` entity except `classname` and `origin`, in entity order.
    /// Malformed values are skipped with a warning, as in VHLT.
    [[nodiscard]] static TexlightTable from_entities(std::span<const bsp::BspEntity> entities,
                                                     std::vector<std::string>& warnings);

    /// Adds an entry unless the table already has that name (the first entry wins).
    void add(TexlightEntry entry);

    /// Adds every entry of `lower` whose name this table does not have: this table takes precedence.
    void merge_under(const TexlightTable& lower);

    /// The entry for a texture name (case-insensitive), or nullptr.
    [[nodiscard]] const TexlightEntry* find(std::string_view texture) const;

    [[nodiscard]] std::span<const TexlightEntry> entries() const noexcept { return entries_; }
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }

private:
    std::vector<TexlightEntry> entries_;
};

/// Textures named EMISSIVE_* (case-insensitive; the underscore is required) emit
/// kEmissiveFallbackLmu (LightUnits.h) when no texture-light entry lists them: hlradc's fallback,
/// which the reference compiler does not have (SceneBuildOptions::emissive_fallback).
[[nodiscard]] bool is_emissive_fallback_texture(std::string_view name) noexcept;

}  // namespace hlradc::scene
