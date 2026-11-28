// GLSL mirror of the C++ GPU structs in src/lib/BvhLib/include/bvh/BvhTypes.h.
// Member names and order are identical on purpose: the unit tests read the
// compiled SPIR-V and compare every member's Offset and each array's ArrayStride
// with offsetof()/sizeof() of the C++ types.
//
// std430 note: a vec3 has base alignment 16 but occupies 12 bytes, so the uint
// that follows it sits in the remaining 4 bytes (offset 12). The same offsets
// result under the `scalar` block layout.

#ifndef HLRADC_BVH_TYPES_GLSL
#define HLRADC_BVH_TYPES_GLSL

// bvh::GpuBvhNode, 32 bytes. tri_count == 0: interior node whose children are
// nodes left_child_or_first_tri and left_child_or_first_tri + 1; tri_count > 0:
// leaf over triangles [left_child_or_first_tri, left_child_or_first_tri + tri_count).
struct GpuBvhNode {
    vec3 bbox_min;
    uint left_child_or_first_tri;
    vec3 bbox_max;
    uint tri_count;
};

// bvh::GpuWideNode, 128 bytes (bvh/WideBvh.h, milestone 18 step 1.C): child i's box is
// (lo_x[i], lo_y[i], lo_z[i]) - (hi_x[i], hi_y[i], hi_z[i]); count[i] == 0: an inner child, wide node
// child[i]; count[i] > 0: a leaf over triangles [child[i], child[i] + count[i]); child[i] ==
// NO_WIDE_CHILD: an empty slot.
struct GpuWideNode {
    vec4 lo_x;
    vec4 hi_x;
    vec4 lo_y;
    vec4 hi_y;
    vec4 lo_z;
    vec4 hi_z;
    uvec4 child;
    uvec4 count;
};

// bvh::GpuTriangle, 48 bytes. source_index is the triangle's position in the
// builder's input array; pad0 and pad1 are reserved and always zero.
struct GpuTriangle {
    vec3 v0;
    uint source_index;
    vec3 v1;
    uint pad0;
    vec3 v2;
    uint pad1;
};

// bvh::GpuRay, 32 bytes. direction need not be unit length; t_max may be +infinity.
struct GpuRay {
    vec3 origin;
    float t_min;
    vec3 direction;
    float t_max;
};

// bvh::GpuHit, 24 bytes (six scalars, so the array stride is 24). hit_flag is 1 on a hit
// and 0 on a miss; on a miss primitive_id and source_index are 0xFFFFFFFF.
struct GpuHit {
    float t;
    uint primitive_id;   // index into the reordered triangle array
    float u;
    float v;
    uint source_index;   // index into the array the BVH was built from
    uint hit_flag;
};

#endif
