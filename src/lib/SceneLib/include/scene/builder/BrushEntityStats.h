#pragma once

// The brush-entity report of the scene build (builder::face_roles, scene/builder/FaceRoles.h), in a header of its
// own so scene/BspSceneBuilder.h carries it without the stage.

#include <cstddef>

namespace hlradc::scene::builder {

/// Faces per role, for the report (SceneBuild::brush_entities).
struct BrushEntityStats {
    std::size_t brush_models{0};        ///< Models 1..N of the map.
    std::size_t occluding_faces{0};     ///< Brush-entity faces that cast shadows (Solid; sky aside).
    std::size_t non_occluding_faces{0}; ///< Brush-entity faces lit without casting shadows.
    std::size_t excluded_faces{0};      ///< Faces neither lit nor occluding (any model, tool textures included).

    [[nodiscard]] friend constexpr bool operator==(const BrushEntityStats&, const BrushEntityStats&) noexcept = default;
};

}  // namespace hlradc::scene::builder
