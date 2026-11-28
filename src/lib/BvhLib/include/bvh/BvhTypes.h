#pragma once

// Flat, index-based BVH storage. Everything here is plain data in contiguous
// arrays: nodes and triangles reference each other only through uint32_t
// indices, so the buffers can be uploaded to a Vulkan SSBO unchanged.

#include <bvh/BvhConstants.h>
#include <bvh/Std430Layout.h>

#include <math/vec.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace hlradc::bvh {

/// Number of bins per axis used by the SAH builder.
inline constexpr std::uint32_t kSahBinCount = 16;

/// 32-byte BVH node. The field order is chosen so that the struct is bit-for-bit
/// the std430 layout of
///
///     struct GpuBvhNode { vec3 bbox_min; uint left_child_or_first_tri;
///                        vec3 bbox_max; uint tri_count; };
///
/// (a vec3 is 16-byte aligned but only 12 bytes long, so the uint scalars fill
/// the 4 bytes behind each vec3).
///
///  * tri_count == 0: interior node. Its children are nodes
///    `left_child_or_first_tri` and `left_child_or_first_tri + 1` (siblings are
///    always adjacent, so only one index is stored).
///  * tri_count  > 0: leaf. It owns triangles
///    [left_child_or_first_tri, left_child_or_first_tri + tri_count) of the
///    reordered triangle array.
/// The root is node 0.
///
/// Bounds are conservative: a leaf's box is its triangles' tight box inflated
/// by conservative_bounds(), and an interior box is exactly the union of its
/// two children's boxes. Every ray the triangle test accepts therefore also
/// passes every box on the way down, and a child box always lies inside its
/// parent's, so culling never disagrees with the triangle test.
struct alignas(16) GpuBvhNode {
    math::Vec3 bbox_min{};
    std::uint32_t left_child_or_first_tri{0};
    math::Vec3 bbox_max{};
    std::uint32_t tri_count{0};

    [[nodiscard]] constexpr bool is_leaf() const noexcept { return tri_count > 0; }
};

/// 48-byte triangle, std430 layout of
///
///     struct GpuTriangle { vec3 v0; uint source_index;
///                          vec3 v1; uint pad0;
///                          vec3 v2; uint pad1; };
///
/// `source_index` is the position of the triangle in the builder's input span,
/// so hits can be mapped back to the originating face. pad0/pad1 are reserved
/// (always zero).
struct alignas(16) GpuTriangle {
    math::Vec3 v0{};
    std::uint32_t source_index{0};
    math::Vec3 v1{};
    std::uint32_t pad0{0};
    math::Vec3 v2{};
    std::uint32_t pad1{0};
};

// ---------------------------------------------------------------------------
// Layout audit. Everything the GPU relies on is checked here at compile time,
// so a layout drift fails the build instead of corrupting a buffer silently.
// ---------------------------------------------------------------------------

// 1. The scalar types the std430 model assumes: 32-bit IEEE floats and uints on a
//    little-endian host, and a Vec3 that is exactly three consecutive floats.
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(std::uint32_t) == 4);
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(math::Vec3) == 12 && alignof(math::Vec3) == 4);
static_assert(offsetof(math::Vec3, x) == 0 && offsetof(math::Vec3, y) == 4 && offsetof(math::Vec3, z) == 8);
static_assert(std::is_same_v<decltype(math::Vec3::x), float>);

// 2. The member kinds, in declaration order, as the GLSL structs declare them.
inline constexpr std::array<std430::MemberType, 4> kGpuBvhNodeKinds{std430::kVec3, std430::kScalar, std430::kVec3,
                                                                    std430::kScalar};
inline constexpr std::array<std430::MemberType, 6> kGpuTriangleKinds{std430::kVec3, std430::kScalar, std430::kVec3,
                                                                     std430::kScalar, std430::kVec3,   std430::kScalar};
inline constexpr auto kGpuBvhNodeLayout = std430::layout_of(kGpuBvhNodeKinds);
inline constexpr auto kGpuTriangleLayout = std430::layout_of(kGpuTriangleKinds);

// 3. GpuBvhNode: C++ member types, then offset / alignment of every member, then the struct.
static_assert(std::is_same_v<decltype(GpuBvhNode::bbox_min), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuBvhNode::left_child_or_first_tri), std::uint32_t>);
static_assert(std::is_same_v<decltype(GpuBvhNode::bbox_max), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuBvhNode::tri_count), std::uint32_t>);

static_assert(offsetof(GpuBvhNode, bbox_min) == 0);
static_assert(offsetof(GpuBvhNode, left_child_or_first_tri) == 12);  // fills the vec3's spare 4 bytes
static_assert(offsetof(GpuBvhNode, bbox_max) == 16);
static_assert(offsetof(GpuBvhNode, tri_count) == 28);

static_assert(offsetof(GpuBvhNode, bbox_min) % std430::kVec3.alignment == 0);                // vec3: 16-aligned
static_assert(offsetof(GpuBvhNode, left_child_or_first_tri) % std430::kScalar.alignment == 0);
static_assert(offsetof(GpuBvhNode, bbox_max) % std430::kVec3.alignment == 0);
static_assert(offsetof(GpuBvhNode, tri_count) % std430::kScalar.alignment == 0);

static_assert(alignof(decltype(GpuBvhNode::bbox_min)) == 4 && sizeof(decltype(GpuBvhNode::bbox_min)) == std430::kVec3.size);
static_assert(alignof(decltype(GpuBvhNode::left_child_or_first_tri)) == std430::kScalar.alignment);
static_assert(alignof(decltype(GpuBvhNode::bbox_max)) == 4 && sizeof(decltype(GpuBvhNode::bbox_max)) == std430::kVec3.size);
static_assert(alignof(decltype(GpuBvhNode::tri_count)) == std430::kScalar.alignment);

// The members tile the struct with no overlap and no hole: each ends where the next begins.
static_assert(offsetof(GpuBvhNode, bbox_min) + sizeof(math::Vec3) == offsetof(GpuBvhNode, left_child_or_first_tri));
static_assert(offsetof(GpuBvhNode, left_child_or_first_tri) + sizeof(std::uint32_t) == offsetof(GpuBvhNode, bbox_max));
static_assert(offsetof(GpuBvhNode, bbox_max) + sizeof(math::Vec3) == offsetof(GpuBvhNode, tri_count));
static_assert(offsetof(GpuBvhNode, tri_count) + sizeof(std::uint32_t) == sizeof(GpuBvhNode));

static_assert(sizeof(GpuBvhNode) == 32, "GpuBvhNode must be exactly 32 bytes (std430)");
static_assert(alignof(GpuBvhNode) == 16);
static_assert(sizeof(GpuBvhNode) % alignof(GpuBvhNode) == 0);  // array stride == sizeof

// ... and the C++ struct is exactly what the std430 rules derive for the same member kinds.
static_assert(kGpuBvhNodeLayout.offsets[0] == offsetof(GpuBvhNode, bbox_min));
static_assert(kGpuBvhNodeLayout.offsets[1] == offsetof(GpuBvhNode, left_child_or_first_tri));
static_assert(kGpuBvhNodeLayout.offsets[2] == offsetof(GpuBvhNode, bbox_max));
static_assert(kGpuBvhNodeLayout.offsets[3] == offsetof(GpuBvhNode, tri_count));
static_assert(kGpuBvhNodeLayout.alignment == alignof(GpuBvhNode));
static_assert(kGpuBvhNodeLayout.size == sizeof(GpuBvhNode));

// 4. GpuTriangle: same audit. The original input index lives in the 4 bytes behind v0.
static_assert(std::is_same_v<decltype(GpuTriangle::v0), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuTriangle::source_index), std::uint32_t>);
static_assert(std::is_same_v<decltype(GpuTriangle::v1), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuTriangle::pad0), std::uint32_t>);
static_assert(std::is_same_v<decltype(GpuTriangle::v2), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuTriangle::pad1), std::uint32_t>);

static_assert(offsetof(GpuTriangle, v0) == 0);
static_assert(offsetof(GpuTriangle, source_index) == 12);  // v0's spare 4 bytes: "v0.w"
static_assert(offsetof(GpuTriangle, v1) == 16);
static_assert(offsetof(GpuTriangle, pad0) == 28);
static_assert(offsetof(GpuTriangle, v2) == 32);
static_assert(offsetof(GpuTriangle, pad1) == 44);

static_assert(offsetof(GpuTriangle, v0) % std430::kVec3.alignment == 0);
static_assert(offsetof(GpuTriangle, source_index) % std430::kScalar.alignment == 0);
static_assert(offsetof(GpuTriangle, v1) % std430::kVec3.alignment == 0);
static_assert(offsetof(GpuTriangle, pad0) % std430::kScalar.alignment == 0);
static_assert(offsetof(GpuTriangle, v2) % std430::kVec3.alignment == 0);
static_assert(offsetof(GpuTriangle, pad1) % std430::kScalar.alignment == 0);

static_assert(alignof(decltype(GpuTriangle::v0)) == 4 && sizeof(decltype(GpuTriangle::v0)) == std430::kVec3.size);
static_assert(alignof(decltype(GpuTriangle::source_index)) == std430::kScalar.alignment);
static_assert(alignof(decltype(GpuTriangle::v1)) == 4 && sizeof(decltype(GpuTriangle::v1)) == std430::kVec3.size);
static_assert(alignof(decltype(GpuTriangle::pad0)) == std430::kScalar.alignment);
static_assert(alignof(decltype(GpuTriangle::v2)) == 4 && sizeof(decltype(GpuTriangle::v2)) == std430::kVec3.size);
static_assert(alignof(decltype(GpuTriangle::pad1)) == std430::kScalar.alignment);

static_assert(offsetof(GpuTriangle, v0) + sizeof(math::Vec3) == offsetof(GpuTriangle, source_index));
static_assert(offsetof(GpuTriangle, source_index) + sizeof(std::uint32_t) == offsetof(GpuTriangle, v1));
static_assert(offsetof(GpuTriangle, v1) + sizeof(math::Vec3) == offsetof(GpuTriangle, pad0));
static_assert(offsetof(GpuTriangle, pad0) + sizeof(std::uint32_t) == offsetof(GpuTriangle, v2));
static_assert(offsetof(GpuTriangle, v2) + sizeof(math::Vec3) == offsetof(GpuTriangle, pad1));
static_assert(offsetof(GpuTriangle, pad1) + sizeof(std::uint32_t) == sizeof(GpuTriangle));

static_assert(sizeof(GpuTriangle) == 48, "GpuTriangle must be exactly 48 bytes (std430)");
static_assert(alignof(GpuTriangle) == 16);
static_assert(sizeof(GpuTriangle) % alignof(GpuTriangle) == 0);

static_assert(kGpuTriangleLayout.offsets[0] == offsetof(GpuTriangle, v0));
static_assert(kGpuTriangleLayout.offsets[1] == offsetof(GpuTriangle, source_index));
static_assert(kGpuTriangleLayout.offsets[2] == offsetof(GpuTriangle, v1));
static_assert(kGpuTriangleLayout.offsets[3] == offsetof(GpuTriangle, pad0));
static_assert(kGpuTriangleLayout.offsets[4] == offsetof(GpuTriangle, v2));
static_assert(kGpuTriangleLayout.offsets[5] == offsetof(GpuTriangle, pad1));
static_assert(kGpuTriangleLayout.alignment == alignof(GpuTriangle));
static_assert(kGpuTriangleLayout.size == sizeof(GpuTriangle));

// 5. Plain bytes: standard layout and trivially copyable, so memcpy / vkCmdCopyBuffer are valid.
static_assert(std::is_standard_layout_v<GpuBvhNode> && std::is_trivially_copyable_v<GpuBvhNode>);
static_assert(std::is_standard_layout_v<GpuTriangle> && std::is_trivially_copyable_v<GpuTriangle>);

/// A ray query. 32 bytes, std430 layout of
///
///     struct GpuRay { vec3 origin; float t_min; vec3 direction; float t_max; };
///
/// `direction` need not be unit length (hit distances are in its units). t_max may be
/// +infinity. Hits count when t_min <= t <= t_max.
struct alignas(16) GpuRay {
    math::Vec3 origin{};
    float t_min{0.0f};
    math::Vec3 direction{0.0f, 0.0f, 1.0f};
    float t_max{std::numeric_limits<float>::infinity()};
};

/// Value of GpuHit::primitive_id / source_index on a miss.
inline constexpr std::uint32_t kGpuNoHit = 0xFFFFFFFFu;

/// The result of one ray query. 24 bytes, std430 layout of
///
///     struct GpuHit { float t; uint primitive_id; float u; float v;
///                     uint source_index; uint hit_flag; };
///
/// Six scalars: the struct has alignment 4, so an array of them has stride 24.
/// `hit_flag` is 1 on a hit and 0 on a miss; on a miss every other field is 0 except
/// primitive_id and source_index, which are kGpuNoHit. `primitive_id` indexes the
/// BVH's reordered triangle array, `source_index` the array the BVH was built from.
/// In occlusion mode the fields describe the first hit found, not the nearest.
struct GpuHit {
    float t{0.0f};
    std::uint32_t primitive_id{kGpuNoHit};
    float u{0.0f};
    float v{0.0f};
    std::uint32_t source_index{kGpuNoHit};
    std::uint32_t hit_flag{0};
};

// --- GpuRay audit ----------------------------------------------------------
inline constexpr std::array<std430::MemberType, 4> kGpuRayKinds{std430::kVec3, std430::kScalar, std430::kVec3,
                                                                std430::kScalar};
inline constexpr auto kGpuRayLayout = std430::layout_of(kGpuRayKinds);

static_assert(std::is_same_v<decltype(GpuRay::origin), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuRay::t_min), float>);
static_assert(std::is_same_v<decltype(GpuRay::direction), math::Vec3>);
static_assert(std::is_same_v<decltype(GpuRay::t_max), float>);

static_assert(offsetof(GpuRay, origin) == 0);
static_assert(offsetof(GpuRay, t_min) == 12);
static_assert(offsetof(GpuRay, direction) == 16);
static_assert(offsetof(GpuRay, t_max) == 28);

static_assert(offsetof(GpuRay, origin) % std430::kVec3.alignment == 0);
static_assert(offsetof(GpuRay, t_min) % std430::kScalar.alignment == 0);
static_assert(offsetof(GpuRay, direction) % std430::kVec3.alignment == 0);
static_assert(offsetof(GpuRay, t_max) % std430::kScalar.alignment == 0);

static_assert(alignof(decltype(GpuRay::origin)) == 4 && sizeof(decltype(GpuRay::origin)) == std430::kVec3.size);
static_assert(alignof(decltype(GpuRay::t_min)) == std430::kScalar.alignment);
static_assert(alignof(decltype(GpuRay::direction)) == 4 && sizeof(decltype(GpuRay::direction)) == std430::kVec3.size);
static_assert(alignof(decltype(GpuRay::t_max)) == std430::kScalar.alignment);

static_assert(offsetof(GpuRay, origin) + sizeof(math::Vec3) == offsetof(GpuRay, t_min));
static_assert(offsetof(GpuRay, t_min) + sizeof(float) == offsetof(GpuRay, direction));
static_assert(offsetof(GpuRay, direction) + sizeof(math::Vec3) == offsetof(GpuRay, t_max));
static_assert(offsetof(GpuRay, t_max) + sizeof(float) == sizeof(GpuRay));

static_assert(sizeof(GpuRay) == 32, "GpuRay must be exactly 32 bytes (std430)");
static_assert(alignof(GpuRay) == 16);
static_assert(sizeof(GpuRay) % alignof(GpuRay) == 0);

static_assert(kGpuRayLayout.offsets[0] == offsetof(GpuRay, origin));
static_assert(kGpuRayLayout.offsets[1] == offsetof(GpuRay, t_min));
static_assert(kGpuRayLayout.offsets[2] == offsetof(GpuRay, direction));
static_assert(kGpuRayLayout.offsets[3] == offsetof(GpuRay, t_max));
static_assert(kGpuRayLayout.alignment == alignof(GpuRay));
static_assert(kGpuRayLayout.size == sizeof(GpuRay));

// --- GpuHit audit ----------------------------------------------------------
inline constexpr std::array<std430::MemberType, 6> kGpuHitKinds{std430::kScalar, std430::kScalar, std430::kScalar,
                                                                std430::kScalar, std430::kScalar, std430::kScalar};
inline constexpr auto kGpuHitLayout = std430::layout_of(kGpuHitKinds);

static_assert(std::is_same_v<decltype(GpuHit::t), float>);
static_assert(std::is_same_v<decltype(GpuHit::primitive_id), std::uint32_t>);
static_assert(std::is_same_v<decltype(GpuHit::u), float>);
static_assert(std::is_same_v<decltype(GpuHit::v), float>);
static_assert(std::is_same_v<decltype(GpuHit::source_index), std::uint32_t>);
static_assert(std::is_same_v<decltype(GpuHit::hit_flag), std::uint32_t>);

static_assert(offsetof(GpuHit, t) == 0);
static_assert(offsetof(GpuHit, primitive_id) == 4);
static_assert(offsetof(GpuHit, u) == 8);
static_assert(offsetof(GpuHit, v) == 12);
static_assert(offsetof(GpuHit, source_index) == 16);
static_assert(offsetof(GpuHit, hit_flag) == 20);

static_assert(offsetof(GpuHit, t) % std430::kScalar.alignment == 0);
static_assert(offsetof(GpuHit, primitive_id) % std430::kScalar.alignment == 0);
static_assert(offsetof(GpuHit, u) % std430::kScalar.alignment == 0);
static_assert(offsetof(GpuHit, v) % std430::kScalar.alignment == 0);
static_assert(offsetof(GpuHit, source_index) % std430::kScalar.alignment == 0);
static_assert(offsetof(GpuHit, hit_flag) % std430::kScalar.alignment == 0);

static_assert(offsetof(GpuHit, t) + sizeof(float) == offsetof(GpuHit, primitive_id));
static_assert(offsetof(GpuHit, primitive_id) + sizeof(std::uint32_t) == offsetof(GpuHit, u));
static_assert(offsetof(GpuHit, u) + sizeof(float) == offsetof(GpuHit, v));
static_assert(offsetof(GpuHit, v) + sizeof(float) == offsetof(GpuHit, source_index));
static_assert(offsetof(GpuHit, source_index) + sizeof(std::uint32_t) == offsetof(GpuHit, hit_flag));
static_assert(offsetof(GpuHit, hit_flag) + sizeof(std::uint32_t) == sizeof(GpuHit));

static_assert(sizeof(GpuHit) == 24, "GpuHit must be exactly 24 bytes (std430, scalars only)");
static_assert(alignof(GpuHit) == 4);  // no vec3: the struct, and its array stride, are 4-aligned
static_assert(sizeof(GpuHit) % alignof(GpuHit) == 0);

static_assert(kGpuHitLayout.offsets[0] == offsetof(GpuHit, t));
static_assert(kGpuHitLayout.offsets[1] == offsetof(GpuHit, primitive_id));
static_assert(kGpuHitLayout.offsets[2] == offsetof(GpuHit, u));
static_assert(kGpuHitLayout.offsets[3] == offsetof(GpuHit, v));
static_assert(kGpuHitLayout.offsets[4] == offsetof(GpuHit, source_index));
static_assert(kGpuHitLayout.offsets[5] == offsetof(GpuHit, hit_flag));
static_assert(kGpuHitLayout.alignment == alignof(GpuHit));
static_assert(kGpuHitLayout.size == sizeof(GpuHit));

static_assert(std::is_standard_layout_v<GpuRay> && std::is_trivially_copyable_v<GpuRay>);
static_assert(std::is_standard_layout_v<GpuHit> && std::is_trivially_copyable_v<GpuHit>);

/// A built BVH: two flat arrays, ready to upload.
struct Bvh {
    std::vector<GpuBvhNode> nodes;       ///< Empty iff there is no geometry; otherwise nodes[0] is the root.
    std::vector<GpuTriangle> triangles;  ///< Input triangles reordered so every leaf is a contiguous range.
    std::uint32_t depth{0};              ///< Deepest node, root counting as 1 (0 for an empty BVH). <= kMaxDepth.
    std::uint32_t degenerate_dropped{0}; ///< Zero-area input triangles that were left out.
};

}  // namespace hlradc::bvh
