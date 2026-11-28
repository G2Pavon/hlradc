// GLSL mirror of the C++ GPU scene structs in src/lib/SceneLib/include/scene/GpuTypes.h.
// Member names and order are identical on purpose: the unit tests read the compiled
// SPIR-V and compare every member's Offset and each array's ArrayStride with
// offsetof()/sizeof() of the C++ types.
//
// std430: a vec3 has base alignment 16 but occupies 12 bytes, so the scalar that
// follows it sits at +12. The same offsets result under the `scalar` block layout.

#ifndef HLRADC_SCENE_TYPES_GLSL
#define HLRADC_SCENE_TYPES_GLSL

// scene::GpuLuxel, 32 bytes. `position` is the exact surface point: the 1-unit
// normal offset (scene::kNormalOffsetEpsilon) is applied by the shader.
struct GpuLuxel {
    vec3 position;
    uint face_index;
    vec3 normal;
    uint flags;  // GPU_LUXEL_INVALID when the luxel is not a valid sample
};

// GpuLuxel::flags bit: the trace origin is in solid; equal to scene::kGpuLuxelInvalid.
const uint GPU_LUXEL_INVALID = 1u;
const uint GPU_LUXEL_VALUED_BY_FOOTPRINT = 2u;  // with INVALID: the value is the footprint mean, a sample

// Whether a luxel's value is a sample of its surface (LuxelSample::is_sampled).
bool luxel_is_sampled(uint flags) {
    return (flags & GPU_LUXEL_INVALID) == 0u || (flags & GPU_LUXEL_VALUED_BY_FOOTPRINT) != 0u;
}

// Light type ids; equal to scene::LightType and scene::kGpuLight*.
const uint GPU_LIGHT_POINT = 0u;
const uint GPU_LIGHT_SPOT = 1u;
const uint GPU_LIGHT_DIRECTIONAL = 2u;

// scene::GpuLight, 48 bytes.
//  * strength = color * intensity (linear RGB; LightSource::strength).
//  * direction is the unit direction the light travels (Spot, Directional).
//  * cos_inner / cos_outer are cos(half-angle) of the full- and zero-intensity cones,
//    cos_outer <= cos_inner, for Spot only; both are -1 for the other types. Equal
//    values mean a hard-edged cone: test with step(), never divide by
//    (cos_inner - cos_outer).
struct GpuLight {
    vec3 position;
    uint type;
    vec3 direction;
    float cos_inner;
    vec3 strength;
    float cos_outer;
};

// GpuFace::flags bit: the face has a lightmap; equal to scene::kGpuFaceLightmapped.
const uint GPU_FACE_LIGHTMAPPED = 1u;

// scene::GpuFace, 80 bytes: what a ray hit needs about a face (indexed by face).
//  * front side iff dot(normal, ray direction) < 0;
//  * size = width | height << 16 of its luxel rectangle starting at first_luxel;
//  * luxel x inside the rectangle = dot(p, lightmap_s) + lightmap_offset_u (likewise v): the
//    face's own lightmap indexing (its texture axes), whatever its chart's numbering.
struct GpuFace {
    vec3 normal;
    uint flags;
    vec3 albedo;
    uint first_luxel;
    vec3 reserved;  // 0: emission is direct light (GpuEmitter), never part of what a hit reflects
    uint size;
    vec3 lightmap_s;
    float lightmap_offset_u;
    vec3 lightmap_t;
    float lightmap_offset_v;
};

// scene::GpuEmitter, 48 bytes: one texture light for the direct kernel's next-event estimation.
// Its convex polygon is vertices [first_vertex, first_vertex + vertex_count) and its progressive
// visibility points [first_point, first_point + point_count) of two GpuPoint arrays.
struct GpuEmitter {
    vec3 normal;
    uint first_vertex;
    vec3 radiance;
    uint vertex_count;
    uint first_point;
    uint point_count;
    float area;
    uint reserved1;
};

// scene::kVisibilityPointsPerProjectedSolidAngle: visibility points a receiver uses per unit of the
// projected solid angle an emitter subtends (emitter_solid_angle.glsl; shared_constants_probe.comp proves the bits).
const float VISIBILITY_POINTS_PER_PROJECTED_SOLID_ANGLE = 64.0;

// scene::GpuPoint, 16 bytes (a vec4): xyz, w reserved.
struct GpuPoint {
    vec3 position;
    float w;
};

// Output: one `vec4 irradiance[]` entry per luxel, linear RGB in xyz, w reserved (0).
// It is a plain vec4 array (stride 16); scene::GpuIrradiance is the C++ twin.

#endif
