#pragma once

#include <scene/BakeScene.h>
#include <scene/GpuTypes.h>
#include <scene/BakeResult.h>
#include <scene/LightSource.h>
#include <scene/LuxelSample.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

namespace hlradc::scene {

// --- CPU DTOs -> GPU buffers ------------------------------------------------

/// Verbatim copy; `position` stays the surface point (the normal offset is applied
/// by the shader or via LuxelSample::trace_origin()), `flags` is 0.
[[nodiscard]] constexpr GpuLuxel to_gpu(const LuxelSample& s) noexcept {
    GpuLuxel g;
    g.position = s.position;
    g.face_index = s.face_index;
    g.normal = s.normal;
    g.flags = (s.valid ? 0u : kGpuLuxelInvalid) | (s.valued_by_footprint ? kGpuLuxelValuedByFootprint : 0u);
    return g;
}

/// Converts a light for the GPU:
///  * radiance = color * intensity;
///  * direction is normalized (a zero vector becomes the default (0, 0, -1));
///  * Spot: half-angles in degrees become cosines, with the inner angle clamped to
///    [0, 180] and the outer to [inner, 180], so cos_outer <= cos_inner always;
///    equal angles give equal cosines, i.e. a hard-edged cone the shader must treat
///    as a step, not divide by (cos_inner - cos_outer);
///  * Point and Directional: cos_inner = cos_outer = -1 (no cone; shaders apply
///    the cone only to type == kGpuLightSpot).
/// Non-finite inputs are passed through unchanged; validating a scene is the caller's job.
[[nodiscard]] GpuLight to_gpu(const LightSource& l) noexcept;

[[nodiscard]] std::vector<GpuLuxel> pack_luxels(std::span<const LuxelSample> luxels);
/// One GpuShadingNormal per luxel: LuxelSample::effective_shading_normal() (the flat normal where no Phong normal is set).
[[nodiscard]] std::vector<GpuShadingNormal> pack_shading_normals(std::span<const LuxelSample> luxels);

/// One GpuFace per face of `scene.faces`: front normal, albedo and, for faces with a lightmap
/// in a valid chart, the luxel rectangle and the
/// face's own lightmap indexing (SceneFace::lightmap_s / lightmap_offset_u, ...). Rectangles must
/// be at most 65535 luxels a side (GoldSrc faces have at most 18).
[[nodiscard]] std::vector<GpuFace> pack_faces(const BakeScene& scene);
[[nodiscard]] std::vector<GpuLight> pack_lights(std::span<const LightSource> lights);

/// The texture lights of a scene for direct_lighting.comp's next-event estimation.
struct PackedEmitters {
    std::vector<GpuEmitter> emitters;      ///< One per BakeScene::emitters, in order.
    std::vector<GpuPoint> vertices; ///< The polygons (BakeScene::emitter_vertices, as vec4).
    std::vector<GpuPoint> points;   ///< Progressive visibility points, emitter after emitter.
    [[nodiscard]] std::uint64_t total_points() const noexcept { return points.size(); }
};

/// Per emitter: its face's front normal (SceneFace::normal; without faces, the polygon's
/// winding normal), its radiance, its polygon, and emitter_point_count(polygon_area) points from
/// scene::emitter_points (scene/EmitterSampling.h). Deterministic: the CPU twin uses the same.
[[nodiscard]] PackedEmitters pack_emitters(const BakeScene& scene);
/// One uvec4 per footprint luxel for footprint_mean.comp: (luxel, first_sample, sample_count, 0).
[[nodiscard]] std::vector<std::array<std::uint32_t, 4>> pack_footprint(std::span<const FootprintLuxel> footprint);

// --- Output buffer: vec4 per luxel, irradiance in xyz, w reserved ----------

/// rgb -> {rgb, 0}. Useful for tests and for initializing an output buffer.
[[nodiscard]] std::vector<GpuIrradiance> pack_irradiance(std::span<const math::Vec3> irradiance);

/// {rgb, w} -> rgb; `w` is ignored. Values are copied as they are (no clamping).
[[nodiscard]] std::vector<math::Vec3> unpack_irradiance(std::span<const GpuIrradiance> texels);

/// The same from raw readback bytes (alignment-agnostic). Fails with BakeErrorCode::Internal
/// when the size is not a whole number of 16-byte texels.
[[nodiscard]] std::expected<std::vector<math::Vec3>, BakeError> unpack_irradiance(std::span<const std::byte> raw);

/// Readback bytes -> BakeResult (index-aligned with the scene's luxels).
[[nodiscard]] std::expected<BakeResult, BakeError> to_bake_result(std::span<const std::byte> raw_irradiance);

}  // namespace hlradc::scene
