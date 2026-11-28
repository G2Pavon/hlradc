#pragma once

// Numeric constants shared by the CPU reference traversal and the GPU traversal
// shader. The GLSL twins live in src/lib/VkBakerLib/shaders/include/bvh_constants.glsl
// and a device test reads them back from a shader to prove they are bit-identical
// to these, so the two implementations cannot silently drift apart.
//
// Derived values are spelled out here as constants (rather than recomputed in each
// place) so that both languages evaluate the very same float expression once.

#include <cstdint>

namespace hlradc::bvh {

/// Hard upper bound on tree depth (root = 1). It bounds the traversal stack, which
/// keeps per-thread GPU stack storage small and fixed.
inline constexpr std::uint32_t kMaxDepth = 32;

/// Barycentric tolerance of the ray/triangle test. A hit within this margin of an
/// edge counts, so rays cannot slip through the seam of two adjacent triangles.
/// Node bounds are inflated to cover it (see conservative_bounds).
inline constexpr float kBarycentricEpsilon = 1e-6f;
/// 1 + kBarycentricEpsilon rounded to float: the upper limit for u and u + v.
inline constexpr float kBarycentricUpperBound = 1.0f + kBarycentricEpsilon;

/// Rays whose |dot(edge1, cross(direction, edge2))| is below this are parallel to the
/// triangle plane and never hit.
inline constexpr float kDetEpsilon = 1e-12f;

/// The slab test works in rounded floats; its far distance is widened by this relative
/// amount so a ray that truly passes through a box is never culled by rounding error.
inline constexpr float kSlabSlack = 1e-6f;
/// 1 + kSlabSlack rounded to float: a parked node is still visited when its entry
/// distance is at most closest * kSlabPopFactor.
inline constexpr float kSlabPopFactor = 1.0f + kSlabSlack;

/// Rays that leave a surface (shadow rays, cascade rays from a luxel or a level-0 probe, the dense
/// dense gather) count hits closer than this many world units to their origin only on FRONT
/// faces (`front_only_zone` of the traversal). The origin is pushed 1 unit off its face
/// (scene::kNormalOffsetEpsilon); on a luxel that lies on an edge where another face meets this one
/// at an angle (the common case on GoldSrc's 16-unit grid), that lands exactly ON the other face's
/// plane. A ray leaving into the room touches that face at t = 0 from behind: a tangency, not an
/// occluder. A ray going into it meets its front: a real occluder. Positions are never moved
/// (milestone 8B, plan section 6). Requires occluder triangles wound to their face's front.
inline constexpr float kFrontOnlyZone = 0.01f;

}  // namespace hlradc::bvh
