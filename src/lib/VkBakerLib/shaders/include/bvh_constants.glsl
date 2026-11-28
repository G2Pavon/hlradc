// GLSL twins of the constants in src/lib/BvhLib/include/bvh/BvhConstants.h and of
// scene::kNormalOffsetEpsilon (src/lib/SceneLib/include/scene/LuxelSample.h).
//
// The values must stay bit-identical to the C++ ones; shared_constants_probe.comp
// writes them out and the device test compares the raw bits. Derived values are
// spelled out as constants (not recomputed at each use) for the same reason as in C++.

#ifndef HLRADC_BVH_CONSTANTS_GLSL
#define HLRADC_BVH_CONSTANTS_GLSL

// bvh::kMaxDepth: tree depth limit, and so the traversal stack size.
const uint BVH_MAX_DEPTH = 32u;
// bvh::kWideStackSize: stack entries a wide BVH walk may park; bvh::kNoWideChild: an empty child slot.
const uint WIDE_STACK_SIZE = 48u;
const uint NO_WIDE_CHILD = 0xFFFFFFFFu;

// bvh::kBarycentricEpsilon / kBarycentricUpperBound (= 1 + epsilon, rounded to float).
const float BARYCENTRIC_EPSILON = 1e-6;
const float BARYCENTRIC_UPPER_BOUND = 1.00000095367431640625;

// bvh::kDetEpsilon: rays this close to parallel with the triangle plane never hit.
const float DET_EPSILON = 1e-12;

// bvh::kSlabSlack / kSlabPopFactor (= 1 + slack, rounded to float).
const float SLAB_SLACK = 1e-6;
const float SLAB_POP_FACTOR = 1.00000095367431640625;

// bvh::kFrontOnlyZone: rays leaving a surface count hits closer than this to their origin
// only on front faces (world units; for unnormalised segments the CPU precomputes the parametric
// equivalent).
const float FRONT_ONLY_ZONE = 0.01;

// scene::kNormalOffsetEpsilon: shaders push a luxel's surface point this far along its
// normal before tracing, to avoid coplanar self-intersection.
const float NORMAL_OFFSET_EPSILON = 1.0;

#endif
