#pragma once

// GPU-side mirrors of the scene DTOs. The CPU DTOs (LuxelSample, LightSource,
// BakeResult::irradiance) are laid out for the CPU: a Vec3 is 12 bytes with
// 4-byte alignment, so none of them can be uploaded to a std430 buffer as is. These
// structs are the exact bytes a compute shader sees. Layout rules and the
// audit style are those of bvh/BvhTypes.h (see bvh/Std430Layout.h):
//
//   * a vec3 is 16-aligned but 12 bytes long; a uint/float that follows it sits at +12;
//   * every struct is alignas(16) and its size is its std430 array stride.
//
// Each struct is mirrored member for member (same names, same order) in
// src/lib/VkBakerLib/shaders/include/scene_types.glsl, and the unit tests compare the
// compiled SPIR-V against these definitions.

#include <bvh/Std430Layout.h>

#include <math/vec.h>
#include <scene/LightSource.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace hlradc::scene {

/// One sample to shade (mirror of LuxelSample). 32 bytes.
struct alignas(16) GpuLuxel {
    math::Vec3 position{};      ///< Exact surface point (the normal offset is NOT applied here).
    std::uint32_t face_index{0};
    math::Vec3 normal{0.0f, 0.0f, 1.0f};  ///< Unit normal facing the lit side.
    std::uint32_t flags{0};     ///< kGpuLuxelInvalid when the luxel is not a valid sample.
};

/// GpuLuxel::flags bit: the luxel's trace origin is in solid (LuxelSample::valid == false).
/// Equal to GPU_LUXEL_INVALID in scene_types.glsl.
inline constexpr std::uint32_t kGpuLuxelInvalid = 1u;
/// With kGpuLuxelInvalid: the luxel's value is its footprint mean (LuxelSample::valued_by_footprint), a
/// sample for dilation and edge consensus.
inline constexpr std::uint32_t kGpuLuxelValuedByFootprint = 2u;

/// Light type ids shared with the shaders (scene_types.glsl); equal to scene::LightType.
inline constexpr std::uint32_t kGpuLightPoint = 0;
inline constexpr std::uint32_t kGpuLightSpot = 1;
inline constexpr std::uint32_t kGpuLightDirectional = 2;
static_assert(kGpuLightPoint == static_cast<std::uint32_t>(LightType::Point));
static_assert(kGpuLightSpot == static_cast<std::uint32_t>(LightType::Spot));
static_assert(kGpuLightDirectional == static_cast<std::uint32_t>(LightType::Directional));

/// One emitter (mirror of LightSource with the trigonometry done on the CPU). 48 bytes.
struct alignas(16) GpuLight {
    math::Vec3 position{};            ///< Point, Spot. Unused for Directional.
    std::uint32_t type{kGpuLightPoint};
    math::Vec3 direction{0.0f, 0.0f, -1.0f};  ///< Unit direction the light travels (Spot, Directional).
    float cos_inner{-1.0f};           ///< Spot: cos of the full-intensity half-angle. -1 for other types.
    math::Vec3 strength{1.0f, 1.0f, 1.0f};    ///< Linear RGB, color * intensity (LightSource::strength).
    float cos_outer{-1.0f};           ///< Spot: cos of the zero-intensity half-angle (<= cos_inner). -1 otherwise.
};

/// One output texel: linear RGB irradiance in xyz, `w` reserved (0). This is a
/// GLSL `vec4`, so a buffer of them is a plain `vec4 irradiance[]` (stride 16).
struct alignas(16) GpuIrradiance {
    math::Vec3 rgb{};
    float w{0.0f};
};

/// GpuFace::flags bit: the face has a lightmap (it reflects E_src); otherwise it reflects nothing.
inline constexpr std::uint32_t kGpuFaceLightmapped = 1u;

/// What a ray hit needs to know about a face (mirror of SceneFace). One per face, indexed by face
/// index. 80 bytes.
///  * normal: unit normal of the front side; a hit is front-facing iff dot(normal, ray dir) < 0.
///  * flags: kGpuFaceLightmapped.
///  * albedo: linear RGB reflectance. (`reserved` is 0: emission is direct light, GpuEmitter, and a
///    ray that hits an emitter sees only what it reflects.)
///  * first_luxel, size: its luxel rectangle (size = width | height << 16).
///  * lightmap_s / lightmap_offset_u: luxel x inside the rectangle = dot(p, lightmap_s) + lightmap_offset_u
///    (SceneFace::lightmap_s / lightmap_offset_u: the face's own texture axes, as the engine
///    indexes its lightmap), likewise v; the CPU reference uses the same floats.
struct alignas(16) GpuFace {
    math::Vec3 normal{0.0f, 0.0f, 1.0f};
    std::uint32_t flags{0};
    math::Vec3 albedo{};
    std::uint32_t first_luxel{0};
    math::Vec3 reserved{};
    std::uint32_t size{0};
    math::Vec3 lightmap_s{};
    float lightmap_offset_u{0.0f};
    math::Vec3 lightmap_t{};
    float lightmap_offset_v{0.0f};
};

/// One texture light for the direct kernel's next-event estimation (scene/EmitterSampling.h). 48 bytes.
///  * normal: unit front normal; radiance: Lambertian radiance (Emitter::radiance).
///  * Its convex polygon is the GpuPoint vertices [first_vertex, first_vertex + vertex_count),
///    its progressive visibility points [first_point, first_point + point_count).
struct alignas(16) GpuEmitter {
    math::Vec3 normal{0.0f, 0.0f, 1.0f};
    std::uint32_t first_vertex{0};
    math::Vec3 radiance{};
    std::uint32_t vertex_count{0};
    std::uint32_t first_point{0};
    std::uint32_t point_count{0};
    float area{0.0f};
    std::uint32_t reserved1{0};
};

/// A point of an emitter (a polygon vertex or a visibility point): xyz, `w` reserved (0). A vec4.
struct alignas(16) GpuPoint {
    math::Vec3 position{};
    float w{0.0f};
};

/// One luxel's shading normal for the direct kernel (LuxelSample::effective_shading_normal(): the Phong normal, or
/// the flat normal): xyz unit, `w` reserved (0). A vec4; the shader declares `vec4 shading_normals[]`.
struct alignas(16) GpuShadingNormal {
    math::Vec3 normal{0.0f, 0.0f, 1.0f};
    float w{0.0f};
};

// ---------------------------------------------------------------------------
// Layout audit (mirrors the one in bvh/BvhTypes.h)
// ---------------------------------------------------------------------------
namespace std430 = ::hlradc::bvh::std430;

// 1. Scalar assumptions.
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(std::uint32_t) == 4);
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(math::Vec3) == 12 && alignof(math::Vec3) == 4);

// 2. Member kinds in declaration order, and the layout the std430 rules derive for them.
inline constexpr std::array<std430::MemberType, 4> kGpuLuxelKinds{std430::kVec3, std430::kScalar, std430::kVec3,
                                                                  std430::kScalar};
inline constexpr std::array<std430::MemberType, 6> kGpuLightKinds{std430::kVec3, std430::kScalar, std430::kVec3,
                                                                  std430::kScalar, std430::kVec3,   std430::kScalar};
inline constexpr std::array<std430::MemberType, 2> kGpuIrradianceKinds{std430::kVec3, std430::kScalar};
inline constexpr auto kGpuLuxelLayout = std430::layout_of(kGpuLuxelKinds);
inline constexpr auto kGpuLightLayout = std430::layout_of(kGpuLightKinds);
inline constexpr auto kGpuIrradianceLayout = std430::layout_of(kGpuIrradianceKinds);

// 3. GpuLuxel -----------------------------------------------------------------
static_assert(std::is_same_v<decltype(GpuLuxel::position), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuLuxel::face_index), std::uint32_t>);
static_assert(std::is_same_v<decltype(GpuLuxel::normal), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuLuxel::flags), std::uint32_t>);

static_assert(offsetof(GpuLuxel, position) == 0);
static_assert(offsetof(GpuLuxel, face_index) == 12);
static_assert(offsetof(GpuLuxel, normal) == 16);
static_assert(offsetof(GpuLuxel, flags) == 28);

static_assert(offsetof(GpuLuxel, position) % std430::kVec3.alignment == 0);
static_assert(offsetof(GpuLuxel, face_index) % std430::kScalar.alignment == 0);
static_assert(offsetof(GpuLuxel, normal) % std430::kVec3.alignment == 0);
static_assert(offsetof(GpuLuxel, flags) % std430::kScalar.alignment == 0);

static_assert(alignof(decltype(GpuLuxel::position)) == 4 && sizeof(decltype(GpuLuxel::position)) == std430::kVec3.size);
static_assert(alignof(decltype(GpuLuxel::face_index)) == std430::kScalar.alignment);
static_assert(alignof(decltype(GpuLuxel::normal)) == 4 && sizeof(decltype(GpuLuxel::normal)) == std430::kVec3.size);
static_assert(alignof(decltype(GpuLuxel::flags)) == std430::kScalar.alignment);

static_assert(offsetof(GpuLuxel, position) + sizeof(math::Vec3) == offsetof(GpuLuxel, face_index));
static_assert(offsetof(GpuLuxel, face_index) + sizeof(std::uint32_t) == offsetof(GpuLuxel, normal));
static_assert(offsetof(GpuLuxel, normal) + sizeof(math::Vec3) == offsetof(GpuLuxel, flags));
static_assert(offsetof(GpuLuxel, flags) + sizeof(std::uint32_t) == sizeof(GpuLuxel));

static_assert(sizeof(GpuLuxel) == 32, "GpuLuxel must be exactly 32 bytes (std430)");
static_assert(alignof(GpuLuxel) == 16);
static_assert(sizeof(GpuLuxel) % alignof(GpuLuxel) == 0);

static_assert(kGpuLuxelLayout.offsets[0] == offsetof(GpuLuxel, position));
static_assert(kGpuLuxelLayout.offsets[1] == offsetof(GpuLuxel, face_index));
static_assert(kGpuLuxelLayout.offsets[2] == offsetof(GpuLuxel, normal));
static_assert(kGpuLuxelLayout.offsets[3] == offsetof(GpuLuxel, flags));
static_assert(kGpuLuxelLayout.alignment == alignof(GpuLuxel));
static_assert(kGpuLuxelLayout.size == sizeof(GpuLuxel));

// 4. GpuLight -----------------------------------------------------------------
static_assert(std::is_same_v<decltype(GpuLight::position), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuLight::type), std::uint32_t>);
static_assert(std::is_same_v<decltype(GpuLight::direction), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuLight::cos_inner), float>);
static_assert(std::is_same_v<decltype(GpuLight::strength), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuLight::cos_outer), float>);

static_assert(offsetof(GpuLight, position) == 0);
static_assert(offsetof(GpuLight, type) == 12);
static_assert(offsetof(GpuLight, direction) == 16);
static_assert(offsetof(GpuLight, cos_inner) == 28);
static_assert(offsetof(GpuLight, strength) == 32);
static_assert(offsetof(GpuLight, cos_outer) == 44);

static_assert(offsetof(GpuLight, position) % std430::kVec3.alignment == 0);
static_assert(offsetof(GpuLight, type) % std430::kScalar.alignment == 0);
static_assert(offsetof(GpuLight, direction) % std430::kVec3.alignment == 0);
static_assert(offsetof(GpuLight, cos_inner) % std430::kScalar.alignment == 0);
static_assert(offsetof(GpuLight, strength) % std430::kVec3.alignment == 0);
static_assert(offsetof(GpuLight, cos_outer) % std430::kScalar.alignment == 0);

static_assert(alignof(decltype(GpuLight::position)) == 4 && sizeof(decltype(GpuLight::position)) == std430::kVec3.size);
static_assert(alignof(decltype(GpuLight::type)) == std430::kScalar.alignment);
static_assert(alignof(decltype(GpuLight::direction)) == 4 && sizeof(decltype(GpuLight::direction)) == std430::kVec3.size);
static_assert(alignof(decltype(GpuLight::cos_inner)) == std430::kScalar.alignment);
static_assert(alignof(decltype(GpuLight::strength)) == 4 && sizeof(decltype(GpuLight::strength)) == std430::kVec3.size);
static_assert(alignof(decltype(GpuLight::cos_outer)) == std430::kScalar.alignment);

static_assert(offsetof(GpuLight, position) + sizeof(math::Vec3) == offsetof(GpuLight, type));
static_assert(offsetof(GpuLight, type) + sizeof(std::uint32_t) == offsetof(GpuLight, direction));
static_assert(offsetof(GpuLight, direction) + sizeof(math::Vec3) == offsetof(GpuLight, cos_inner));
static_assert(offsetof(GpuLight, cos_inner) + sizeof(float) == offsetof(GpuLight, strength));
static_assert(offsetof(GpuLight, strength) + sizeof(math::Vec3) == offsetof(GpuLight, cos_outer));
static_assert(offsetof(GpuLight, cos_outer) + sizeof(float) == sizeof(GpuLight));

static_assert(sizeof(GpuLight) == 48, "GpuLight must be exactly 48 bytes (std430)");
static_assert(alignof(GpuLight) == 16);
static_assert(sizeof(GpuLight) % alignof(GpuLight) == 0);

static_assert(kGpuLightLayout.offsets[0] == offsetof(GpuLight, position));
static_assert(kGpuLightLayout.offsets[1] == offsetof(GpuLight, type));
static_assert(kGpuLightLayout.offsets[2] == offsetof(GpuLight, direction));
static_assert(kGpuLightLayout.offsets[3] == offsetof(GpuLight, cos_inner));
static_assert(kGpuLightLayout.offsets[4] == offsetof(GpuLight, strength));
static_assert(kGpuLightLayout.offsets[5] == offsetof(GpuLight, cos_outer));
static_assert(kGpuLightLayout.alignment == alignof(GpuLight));
static_assert(kGpuLightLayout.size == sizeof(GpuLight));

// 5. GpuIrradiance: byte-for-byte a GLSL vec4 ----------------------------------
static_assert(std::is_same_v<decltype(GpuIrradiance::rgb), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuIrradiance::w), float>);

static_assert(offsetof(GpuIrradiance, rgb) == 0);
static_assert(offsetof(GpuIrradiance, w) == 12);
static_assert(offsetof(GpuIrradiance, rgb) % std430::kVec3.alignment == 0);
static_assert(offsetof(GpuIrradiance, w) % std430::kScalar.alignment == 0);
static_assert(alignof(decltype(GpuIrradiance::rgb)) == 4 && sizeof(decltype(GpuIrradiance::rgb)) == std430::kVec3.size);
static_assert(alignof(decltype(GpuIrradiance::w)) == std430::kScalar.alignment);
static_assert(offsetof(GpuIrradiance, rgb) + sizeof(math::Vec3) == offsetof(GpuIrradiance, w));
static_assert(offsetof(GpuIrradiance, w) + sizeof(float) == sizeof(GpuIrradiance));

static_assert(sizeof(GpuIrradiance) == 16, "GpuIrradiance must be exactly one vec4");
static_assert(alignof(GpuIrradiance) == 16);
static_assert(sizeof(GpuIrradiance) == std430::kVec4.size && alignof(GpuIrradiance) == std430::kVec4.alignment);

static_assert(kGpuIrradianceLayout.offsets[0] == offsetof(GpuIrradiance, rgb));
static_assert(kGpuIrradianceLayout.offsets[1] == offsetof(GpuIrradiance, w));
static_assert(kGpuIrradianceLayout.alignment == alignof(GpuIrradiance));
static_assert(kGpuIrradianceLayout.size == sizeof(GpuIrradiance));

// 6. GpuFace: (vec3, scalar) x 5 ----------------------------------------------
inline constexpr std::array<std430::MemberType, 10> kGpuFaceKinds{
    std430::kVec3, std430::kScalar, std430::kVec3, std430::kScalar, std430::kVec3,
    std430::kScalar, std430::kVec3, std430::kScalar, std430::kVec3, std430::kScalar};
inline constexpr auto kGpuFaceLayout = std430::layout_of(kGpuFaceKinds);

static_assert(std::is_same_v<decltype(GpuFace::normal), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuFace::flags), std::uint32_t>);
static_assert(std::is_same_v<decltype(GpuFace::albedo), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuFace::first_luxel), std::uint32_t>);
static_assert(std::is_same_v<decltype(GpuFace::reserved), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuFace::size), std::uint32_t>);
static_assert(std::is_same_v<decltype(GpuFace::lightmap_s), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuFace::lightmap_offset_u), float>);
static_assert(std::is_same_v<decltype(GpuFace::lightmap_t), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuFace::lightmap_offset_v), float>);

static_assert(offsetof(GpuFace, normal) == 0 && kGpuFaceLayout.offsets[0] == 0);
static_assert(offsetof(GpuFace, flags) == 12 && kGpuFaceLayout.offsets[1] == 12);
static_assert(offsetof(GpuFace, albedo) == 16 && kGpuFaceLayout.offsets[2] == 16);
static_assert(offsetof(GpuFace, first_luxel) == 28 && kGpuFaceLayout.offsets[3] == 28);
static_assert(offsetof(GpuFace, reserved) == 32 && kGpuFaceLayout.offsets[4] == 32);
static_assert(offsetof(GpuFace, size) == 44 && kGpuFaceLayout.offsets[5] == 44);
static_assert(offsetof(GpuFace, lightmap_s) == 48 && kGpuFaceLayout.offsets[6] == 48);
static_assert(offsetof(GpuFace, lightmap_offset_u) == 60 && kGpuFaceLayout.offsets[7] == 60);
static_assert(offsetof(GpuFace, lightmap_t) == 64 && kGpuFaceLayout.offsets[8] == 64);
static_assert(offsetof(GpuFace, lightmap_offset_v) == 76 && kGpuFaceLayout.offsets[9] == 76);
static_assert(sizeof(GpuFace) == 80, "GpuFace must be exactly 80 bytes (std430)");
static_assert(alignof(GpuFace) == 16 && kGpuFaceLayout.alignment == alignof(GpuFace));
static_assert(kGpuFaceLayout.size == sizeof(GpuFace));

// 6b. GpuEmitter: (vec3, scalar) x 2, scalar x 4; GpuPoint: one vec4 ---------------
inline constexpr std::array<std430::MemberType, 8> kGpuEmitterKinds{std430::kVec3,   std430::kScalar, std430::kVec3,
                                                                    std430::kScalar, std430::kScalar, std430::kScalar,
                                                                    std430::kScalar, std430::kScalar};
inline constexpr auto kGpuEmitterLayout = std430::layout_of(kGpuEmitterKinds);
static_assert(std::is_same_v<decltype(GpuEmitter::normal), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuEmitter::first_vertex), std::uint32_t>);
static_assert(std::is_same_v<decltype(GpuEmitter::radiance), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuEmitter::vertex_count), std::uint32_t>);
static_assert(std::is_same_v<decltype(GpuEmitter::first_point), std::uint32_t>);
static_assert(std::is_same_v<decltype(GpuEmitter::point_count), std::uint32_t>);
static_assert(std::is_same_v<decltype(GpuEmitter::area), float>);
static_assert(offsetof(GpuEmitter, normal) == 0 && kGpuEmitterLayout.offsets[0] == 0);
static_assert(offsetof(GpuEmitter, first_vertex) == 12 && kGpuEmitterLayout.offsets[1] == 12);
static_assert(offsetof(GpuEmitter, radiance) == 16 && kGpuEmitterLayout.offsets[2] == 16);
static_assert(offsetof(GpuEmitter, vertex_count) == 28 && kGpuEmitterLayout.offsets[3] == 28);
static_assert(offsetof(GpuEmitter, first_point) == 32 && kGpuEmitterLayout.offsets[4] == 32);
static_assert(offsetof(GpuEmitter, point_count) == 36 && kGpuEmitterLayout.offsets[5] == 36);
static_assert(offsetof(GpuEmitter, area) == 40 && kGpuEmitterLayout.offsets[6] == 40);
static_assert(offsetof(GpuEmitter, reserved1) == 44 && kGpuEmitterLayout.offsets[7] == 44);
static_assert(sizeof(GpuEmitter) == 48 && kGpuEmitterLayout.size == sizeof(GpuEmitter), "GpuEmitter must be 48 bytes (std430)");
static_assert(alignof(GpuEmitter) == 16 && kGpuEmitterLayout.alignment == alignof(GpuEmitter));

static_assert(std::is_same_v<decltype(GpuPoint::position), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuPoint::w), float>);
static_assert(offsetof(GpuPoint, position) == 0 && offsetof(GpuPoint, w) == 12);
static_assert(sizeof(GpuPoint) == std430::kVec4.size && alignof(GpuPoint) == std430::kVec4.alignment,
              "GpuPoint must be exactly one vec4");

static_assert(offsetof(GpuShadingNormal, normal) == 0 && offsetof(GpuShadingNormal, w) == 12);
static_assert(sizeof(GpuShadingNormal) == std430::kVec4.size && alignof(GpuShadingNormal) == std430::kVec4.alignment,
              "GpuShadingNormal must be exactly one vec4");

// 7. Plain bytes: memcpy / vkCmdCopyBuffer are valid.
static_assert(std::is_standard_layout_v<GpuShadingNormal> && std::is_trivially_copyable_v<GpuShadingNormal>);
static_assert(std::is_standard_layout_v<GpuEmitter> && std::is_trivially_copyable_v<GpuEmitter>);
static_assert(std::is_standard_layout_v<GpuPoint> && std::is_trivially_copyable_v<GpuPoint>);
static_assert(std::is_standard_layout_v<GpuFace> && std::is_trivially_copyable_v<GpuFace>);
static_assert(std::is_standard_layout_v<GpuLuxel> && std::is_trivially_copyable_v<GpuLuxel>);
static_assert(std::is_standard_layout_v<GpuLight> && std::is_trivially_copyable_v<GpuLight>);
static_assert(std::is_standard_layout_v<GpuIrradiance> && std::is_trivially_copyable_v<GpuIrradiance>);

}  // namespace hlradc::scene
