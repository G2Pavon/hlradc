#pragma once

#include <bsp/BspError.h>
#include <bsp/BspFile.h>

#include <math/vec.h>

#include <cstdint>
#include <expected>
#include <span>
#include <vector>

namespace hlradc::bsp {

// Leaf contents (bspfile.h CONTENTS_*).
inline constexpr std::int32_t kContentsEmpty = -1;
inline constexpr std::int32_t kContentsSolid = -2;
inline constexpr std::int32_t kContentsWater = -3;
inline constexpr std::int32_t kContentsSlime = -4;
inline constexpr std::int32_t kContentsLava = -5;
inline constexpr std::int32_t kContentsSky = -6;

/// Whether the file has a hull-0 tree to walk (models, nodes and leafs all present). In-memory
/// fixtures often have none.
[[nodiscard]] bool has_bsp_tree(const BspFile& bsp) noexcept;

/// Index (into bsp.leafs) of the leaf that contains `point` in the hull-0 tree of `model` (0 = the
/// world): the walk point_contents describes below. A file without a tree, out-of-range model, node,
/// plane or leaf indices, or a walk longer than the node count (a cycle) are InvalidReference errors.
[[nodiscard]] std::expected<std::uint32_t, BspError> point_leaf(const BspFile& bsp, const math::Vec3& point,
                                                                std::uint32_t model = 0);

/// Contents of the leaf that contains `point` in the hull-0 BSP tree of `model` (0 = the world):
/// walk the nodes from the model's headnode[0], to the front child when
/// dot(plane.normal, point) - plane.dist >= 0 (computed in double), else to the back one, and
/// return the leaf's `contents` (kContentsEmpty, kContentsSolid, ...). A point exactly on a node's
/// plane goes to the front, as in the engine.
///
/// A file without a tree (no models, nodes or leafs: in-memory fixtures) has no solid information:
/// every point is kContentsEmpty. Out-of-range model, node, plane or leaf indices, or a walk longer
/// than the node count (a cycle), are InvalidReference errors.
[[nodiscard]] std::expected<std::int32_t, BspError> point_contents(const BspFile& bsp, const math::Vec3& point,
                                                                   std::uint32_t model = 0);

/// point_leaf and point_contents on a flat copy of the file's hull-0 trees, made once (milestone 32 step 2.1): each
/// node's plane and children in one record (one cache line instead of a node and a plane in two tables), the plane
/// references checked when it is made. Its walks are point_leaf's: the same double-precision plane tests in the same
/// order, so the same leaves, and the same errors (messages included) for a malformed tree. It keeps no reference to
/// the file. For the hot callers (the scene build's point queries); one-off lookups may keep point_leaf.
class FlatBspTree {
public:
    FlatBspTree() = default;  ///< No tree: as a file without one.
    explicit FlatBspTree(const BspFile& bsp);

    /// point_leaf(bsp, point, model).
    [[nodiscard]] std::expected<std::uint32_t, BspError> leaf(const math::Vec3& point, std::uint32_t model = 0) const;
    /// point_contents(bsp, point, model).
    [[nodiscard]] std::expected<std::int32_t, BspError> contents(const math::Vec3& point, std::uint32_t model = 0) const;

private:
    struct Node {
        float normal[3];
        float dist;
        std::int32_t children[2];  ///< DNode::children, widened.
        std::int32_t planenum;     ///< For the error message.
        std::int32_t plane_ok;     ///< 0: planenum is out of range.
    };
    std::vector<Node> nodes_;
    std::vector<std::int32_t> headnodes_;      ///< Per model, headnode[0].
    std::vector<std::int32_t> leaf_contents_;  ///< Per leaf.
    bool has_tree_{false};
};

/// The world leaves (model 0, hull 0; ascending, each once) a convex polygon touches, without the
/// leaves a sample point must not lie in (is_outside_contents: solid and sky). The polygon is walked
/// down the tree whole: where its vertices lie on both sides of a node's plane, or within `margin`
/// of it, both children are taken. It is NOT clipped, so the result may hold leaves beside the ones
/// the polygon really crosses, never fewer: a conservative answer to "which leaves can a point of
/// this polygon be seen from inside". Empty for a polygon that lies in solid alone, or without
/// vertices. Errors as point_leaf's.
[[nodiscard]] std::expected<std::vector<std::uint32_t>, BspError> polygon_leaves(const BspFile& bsp,
                                                                                 std::span<const math::Vec3> polygon, float margin);

/// True for contents a lightmap sample point must not lie in: solid and sky (the inside of a sky
/// brush is as much outside the playable space as a wall).
[[nodiscard]] constexpr bool is_outside_contents(std::int32_t contents) noexcept {
    return contents == kContentsSolid || contents == kContentsSky;
}

}  // namespace hlradc::bsp
