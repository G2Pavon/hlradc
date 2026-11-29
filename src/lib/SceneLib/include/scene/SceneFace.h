#pragma once

#include <scene/ChartFrame.h>

#include <math/vec.h>

#include <cstdint>

namespace hlradc::scene {

/// What a baker needs to know about a BSP face that a ray hits: which side faces the scene, how
/// much light it reflects and where its lightmap lives. One per source face (BakeScene::faces
/// is indexed by face index, the same index as LuxelSample::face_index and occluder_face).
struct SceneFace {
    std::uint32_t chart{kNoChart};  ///< Chart of its luxels, kNoChart if it has no lightmap.
    std::uint32_t first_luxel{0};   ///< Its first luxel in BakeScene::luxels (if width > 0).
    std::int32_t min_u{0};          ///< Chart lattice coordinates of its luxel (0, 0).
    std::int32_t min_v{0};
    std::int32_t width{0};          ///< Luxel rectangle; 0 x 0 when it has no lightmap.
    std::int32_t height{0};
    /// The face's own lightmap indexing, as the engine reads it: continuous luxel coordinates of a
    /// point p of the face are x = dot(p, lightmap_s) + lightmap_offset_u (column, 0..width - 1)
    /// and y = dot(p, lightmap_t) + lightmap_offset_v (row), from the face's texture axes (S / 16,
    /// S0 / 16 - min_s), independent of how its chart numbers the lattice (a face of a chart may
    /// be rotated by 90 degrees against it). Used to read its lightmap at a ray hit.
    math::Vec3 lightmap_s{};
    float lightmap_offset_u{0.0f};
    math::Vec3 lightmap_t{};
    float lightmap_offset_v{0.0f};
    math::Vec3 normal{0.0f, 0.0f, 1.0f};  ///< Unit normal of the front (lit) side.
    math::Vec3 albedo{};                  ///< Diffuse reflectance, linear RGB in [0, 1] (see LightUnits.h).
    float minlight{0.0f};                 ///< Minimum linear irradiance floor from entity `_minlight` (`_minlight * 0.5`).

    [[nodiscard]] constexpr bool has_lightmap() const noexcept { return width > 0 && height > 0; }

    [[nodiscard]] friend constexpr bool operator==(const SceneFace&, const SceneFace&) noexcept = default;
};

}  // namespace hlradc::scene
