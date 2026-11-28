#pragma once

// Brush models (LUMP_MODELS): model 0 is the world, models 1..N are the brush entities' geometry,
// each a contiguous range of faces [firstface, firstface + numfaces). An entity names its model
// with the key "model" "*N". What an entity's class means for lighting is decided by higher layers.

#include <bsp/BspFile.h>

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace hlradc::bsp {

/// face_model_indices() of a face that belongs to no model's face range.
inline constexpr std::uint32_t kNoModel = 0xFFFFFFFFu;

/// The model index of an entity's "model" value: "*N" with N decimal digits only (no sign, no
/// spaces), else nullopt (studio models such as "models/barney.mdl" and malformed values).
[[nodiscard]] std::optional<std::uint32_t> parse_model_reference(std::string_view value) noexcept;

/// Per face: the model whose face range holds it, kNoModel if none. Ranges that are negative or run
/// past the face count are clipped; where ranges overlap (malformed maps) the first model wins.
[[nodiscard]] std::vector<std::uint32_t> face_model_indices(const BspFile& bsp);

}  // namespace hlradc::bsp
