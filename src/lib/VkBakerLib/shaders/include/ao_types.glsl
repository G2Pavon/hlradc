// GLSL mirror of baker::GpuAoPoint (baker/kernels/AoKernel.h): one AO point as ao_gather.comp and ao_dirt.comp read it.

#ifndef HLRADC_AO_TYPES_GLSL
#define HLRADC_AO_TYPES_GLSL

struct GpuAoPoint {
    vec4 origin;     // xyz trace origin, w distance
    vec4 tangent;    // xyz, w face normal x
    vec4 bitangent;  // xyz, w face normal y
    vec4 normal;     // xyz (the frame's), w face normal z
};

#endif
