#pragma once

// Texture lights: textures that emit (milestone 8C, section 3.2).
//
// The reference compiler (VHLT v34) reads them from `info_texlights` entities, one key per texture:
//     { "classname" "info_texlights" "EMISSIVE_WHITE" "255 255 255 80" }
// and from `light_surface` entities, one entity per texture:
//     { "classname" "light_surface" "_tex" "EMISSIVE_WHITE" "_light" "80" }
// The original compiler (qrad) read the same lines from `lights.rad` files:
//     EMISSIVE_WHITE 255 255 255 80
// Values use `_light`'s notation in lightmap units (lmu): one number V is grey V, three are the RGB
// values as given, four are RGB / 255 * I. Texture names compare case-insensitively.
//
// Within one source the FIRST entry of a name wins (VHLT's lookup returns the first match); across
// sources, BspSceneBuilder gives the map's `light_surface` precedence over `info_texlights`, that
// over `<map>.rad`, and that over `lights.rad` (merge_under).

#include <bsp/EntityParser.h>
#include <math/vec.h>

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace hlradc::scene {

struct TexlightEntry {
    std::string name;    ///< Texture name as written.
    math::Vec3 value{};  ///< Per-channel value in lmu (the face's "base light").
    std::string source;  ///< Where it came from ("light_surface", "info_texlights", a file name), for messages.
    /// True for `light_surface`: always tint emitted radiance by the texture's color (or `texture_color_override`),
    /// even under photometric profiles where `info_texlights` does not multiply by reflectivity.
    bool use_texture_color{false};
    /// Optional normalized [0, 1] RGB override from `light_surface`'s `_texcolor`; nullopt uses the texture's color.
    std::optional<math::Vec3> texture_color_override{};
};

class TexlightTable {
public:
    /// Parses `.rad` text: one `NAME r g b [i]` (or `NAME v`) per line; blank lines and `//`
    /// comments (whole-line or trailing) are ignored. Malformed or negative entries are skipped with
    /// a warning naming `source` and the line.
    [[nodiscard]] static TexlightTable parse_rad(std::string_view text, std::string_view source,
                                                 std::vector<std::string>& warnings);

    /// Texture lights from map entities: `light_surface` entities (including ones whose classname
    /// was rewritten via `convertto`, e.g. `light`, which still carry a non-empty `_tex`; with
    /// optional `_light` defaulting to kEmissiveFallbackLmu and optional `_texcolor`), then every
    /// key of every `info_texlights` entity except `classname` and `origin`, in entity order.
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
