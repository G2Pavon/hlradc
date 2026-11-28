// GLSL mirror of the C++ GPU structs in src/lib/CascadeLib/include/cascade/GpuCascadeTypes.h.
// Member names and order are identical on purpose: the unit tests read the compiled SPIR-V and
// compare every member's Offset and each array's ArrayStride with offsetof()/sizeof().

#ifndef HLRADC_CASCADE_TYPES_GLSL
#define HLRADC_CASCADE_TYPES_GLSL

// cascade::GpuChart, 80 bytes: the frame (world = tangent * x + bitangent * y + normal * z), the top
// cascade level, and the interval boundaries t_0..t_3 (boundary_lo) and t_4, t_5 (boundary_hi).
struct GpuChart {
    vec3 normal;
    uint top_level;
    vec3 tangent;
    float level0_front_only_zone;
    vec3 bitangent;
    uint jitter;  // milestone 18 H6: patterns | (direction-table levels << 8); 0 = off
    vec4 boundary_lo;
    vec4 boundary_hi;
};

// cascade::GpuProbe, 48 bytes. `upper` are level-local indices into level n + 1 (NO_PROBE when
// absent), in the order parent, u-neighbour, v-neighbour, diagonal.
struct GpuProbe {
    vec3 position;
    uint chart;
    uvec4 upper;
    vec4 upper_weight;
};

// cascade::GpuDirection, 16 bytes: a chart-local direction and its weight (level-0 projected
// solid angle or cosine share in the bin-centre table, 0 in the sub-ray table).
struct GpuDirection {
    vec3 direction;
    float weight;
};

// cascade::GpuTracedSegment, 32 bytes (test / diagnostic output).
struct GpuTracedSegment {
    vec3 radiance;
    float transmittance;
    uint hit_source;
    float hit_t;
    uint traced;
    uint reserved;
};

// cascade::GpuDenseSample, 16 bytes: a luxel's ray origin (normal offset applied) and chart.
struct GpuDenseSample {
    vec3 origin;
    uint chart;
};

#endif
