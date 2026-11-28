#pragma once

#include <math/vec.h>

#include <cstdint>

namespace hlradc::scene {

/// A BSP face that emits light (a texture light, or the EMISSIVE_* fallback; see LightUnits.h): a
/// uniform Lambertian emitter on its front side (SceneFace::normal), lit by bakers as DIRECT
/// light (next-event estimation, scene/EmitterSampling.h), never gathered by a ray that hits it.
///  * Its convex polygon, where it is drawn, is BakeScene::emitter_vertices
///    [first_vertex, first_vertex + vertex_count), in winding order (vertex_count >= 3).
///  * Its triangles, when it also casts shadows, are BakeScene::occluders
///    [first_occluder, first_occluder + occluder_count); occluder_count is 0 for a face that emits
///    without occluding (a brush entity without zhlt_lightflags 2).
struct Emitter {
    std::uint32_t face_index{0};
    std::uint32_t first_occluder{0};
    std::uint32_t occluder_count{0};
    math::Vec3 radiance{};            ///< Lambertian radiance it emits (linear units).
    math::Vec3 own_lightmap_value{};  ///< Added to its own luxels' output (apply_emitter_lightmaps), not bounced.
    std::uint32_t first_vertex{0};
    std::uint32_t vertex_count{0};

    [[nodiscard]] friend constexpr bool operator==(const Emitter&, const Emitter&) noexcept = default;
};

}  // namespace hlradc::scene
