#pragma once

// Scene building, stage 1 (BspSceneBuilder, milestone 10's refactor): the map-wide settings every
// later stage reads, from the entity lump and the caller's options.

#include <scene/PhotometricPolicy.h>
#include <scene/Texlights.h>

#include <bsp/BspFile.h>
#include <bsp/EntityParser.h>

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace hlradc::scene::builder {

/// The photometric profile of a map: `requested` if set; else the first worldspawn's
/// `_photometric_profile` (kProfileWorldspawnKey), where an unknown value appends a warning and
/// gives VhltEmulation; else VhltEmulation (the default).
[[nodiscard]] PhotometricProfile resolve_profile(std::span<const bsp::BspEntity> entities,
                                                 std::optional<PhotometricProfile> requested,
                                                 std::vector<std::string>& warnings);

/// The texture-light table of a map: its `light_surface` and `info_texlights` entities first,
/// then `external` (`.rad` files) for the names they do not list. Malformed entity values append
/// warnings.
[[nodiscard]] TexlightTable scene_texlights(std::span<const bsp::BspEntity> entities, const TexlightTable& external,
                                            std::vector<std::string>& warnings);

}  // namespace hlradc::scene::builder
