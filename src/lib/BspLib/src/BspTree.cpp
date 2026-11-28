#include <bsp/BspTree.h>

#include <algorithm>
#include <limits>
#include <string>

namespace hlradc::bsp {
namespace {

/// polygon_leaves' walk from `node`; `steps` bounds the depth of a malformed (cyclic) tree.
std::expected<void, BspError> collect_polygon_leaves(const BspFile& bsp, std::int32_t node, std::span<const math::Vec3> polygon,
                                                     double margin, std::size_t steps, std::vector<std::uint32_t>& out) {
    const auto fail = [](std::string message) {
        return std::unexpected(BspError{BspErrorCode::InvalidReference, std::move(message)});
    };
    for (; node >= 0; ++steps) {
        if (steps > bsp.nodes.size()) return fail("polygon_leaves: the node tree has a cycle");
        if (static_cast<std::size_t>(node) >= bsp.nodes.size()) return fail("polygon_leaves: node " + std::to_string(node) + " out of range");
        const DNode& n = bsp.nodes[static_cast<std::size_t>(node)];
        if (n.planenum < 0 || static_cast<std::size_t>(n.planenum) >= bsp.planes.size()) {
            return fail("polygon_leaves: plane " + std::to_string(n.planenum) + " out of range");
        }
        const DPlane& p = bsp.planes[static_cast<std::size_t>(n.planenum)];
        double lo = std::numeric_limits<double>::infinity();
        double hi = -lo;
        for (const math::Vec3& v : polygon) {
            const double d = static_cast<double>(p.normal[0]) * v.x + static_cast<double>(p.normal[1]) * v.y +
                             static_cast<double>(p.normal[2]) * v.z - static_cast<double>(p.dist);
            lo = std::min(lo, d);
            hi = std::max(hi, d);
        }
        if (lo > margin) {
            node = n.children[0];
        } else if (hi < -margin) {
            node = n.children[1];
        } else {
            if (auto front = collect_polygon_leaves(bsp, n.children[0], polygon, margin, steps + 1, out); !front) return front;
            node = n.children[1];
        }
    }
    const auto leaf = static_cast<std::size_t>(-(node + 1));
    if (leaf >= bsp.leafs.size()) return fail("polygon_leaves: leaf " + std::to_string(leaf) + " out of range");
    if (!is_outside_contents(bsp.leafs[leaf].contents)) out.push_back(static_cast<std::uint32_t>(leaf));
    return {};
}

}  // namespace

bool has_bsp_tree(const BspFile& bsp) noexcept {
    return !bsp.models.empty() && !bsp.nodes.empty() && !bsp.leafs.empty();
}

std::expected<std::uint32_t, BspError> point_leaf(const BspFile& bsp, const math::Vec3& point, std::uint32_t model) {
    const auto fail = [](std::string message) {
        return std::unexpected(BspError{BspErrorCode::InvalidReference, std::move(message)});
    };
    if (!has_bsp_tree(bsp)) return fail("point_leaf: the file has no BSP tree");
    if (model >= bsp.models.size()) return fail("point_leaf: model " + std::to_string(model) + " out of range");

    std::int32_t node = bsp.models[model].headnode[0];
    for (std::size_t steps = 0; node >= 0; ++steps) {
        if (steps > bsp.nodes.size()) return fail("point_leaf: the node tree has a cycle");
        if (static_cast<std::size_t>(node) >= bsp.nodes.size()) {
            return fail("point_leaf: node " + std::to_string(node) + " out of range");
        }
        const DNode& n = bsp.nodes[static_cast<std::size_t>(node)];
        if (n.planenum < 0 || static_cast<std::size_t>(n.planenum) >= bsp.planes.size()) {
            return fail("point_leaf: plane " + std::to_string(n.planenum) + " out of range");
        }
        const DPlane& p = bsp.planes[static_cast<std::size_t>(n.planenum)];
        const double d = static_cast<double>(p.normal[0]) * point.x + static_cast<double>(p.normal[1]) * point.y +
                         static_cast<double>(p.normal[2]) * point.z - static_cast<double>(p.dist);
        node = d >= 0.0 ? n.children[0] : n.children[1];
    }
    const auto leaf = static_cast<std::size_t>(-(node + 1));
    if (leaf >= bsp.leafs.size()) return fail("point_leaf: leaf " + std::to_string(leaf) + " out of range");
    return static_cast<std::uint32_t>(leaf);
}

FlatBspTree::FlatBspTree(const BspFile& bsp) : has_tree_(has_bsp_tree(bsp)) {
    if (!has_tree_) return;
    nodes_.resize(bsp.nodes.size());
    for (std::size_t i = 0; i < bsp.nodes.size(); ++i) {
        const DNode& n = bsp.nodes[i];
        Node& out = nodes_[i];
        out.children[0] = n.children[0];
        out.children[1] = n.children[1];
        out.planenum = n.planenum;
        out.plane_ok = n.planenum >= 0 && static_cast<std::size_t>(n.planenum) < bsp.planes.size() ? 1 : 0;
        if (out.plane_ok == 0) {
            out.normal[0] = out.normal[1] = out.normal[2] = out.dist = 0.0f;
            continue;
        }
        const DPlane& p = bsp.planes[static_cast<std::size_t>(n.planenum)];
        for (std::size_t k = 0; k < 3; ++k) out.normal[k] = p.normal[k];
        out.dist = p.dist;
    }
    headnodes_.resize(bsp.models.size());
    for (std::size_t m = 0; m < bsp.models.size(); ++m) headnodes_[m] = bsp.models[m].headnode[0];
    leaf_contents_.resize(bsp.leafs.size());
    for (std::size_t l = 0; l < bsp.leafs.size(); ++l) leaf_contents_[l] = bsp.leafs[l].contents;
}

std::expected<std::uint32_t, BspError> FlatBspTree::leaf(const math::Vec3& point, std::uint32_t model) const {
    const auto fail = [](std::string message) {
        return std::unexpected(BspError{BspErrorCode::InvalidReference, std::move(message)});
    };
    if (!has_tree_) return fail("point_leaf: the file has no BSP tree");
    if (model >= headnodes_.size()) return fail("point_leaf: model " + std::to_string(model) + " out of range");

    std::int32_t node = headnodes_[model];
    for (std::size_t steps = 0; node >= 0; ++steps) {
        if (steps > nodes_.size()) return fail("point_leaf: the node tree has a cycle");
        if (static_cast<std::size_t>(node) >= nodes_.size()) return fail("point_leaf: node " + std::to_string(node) + " out of range");
        const Node& n = nodes_[static_cast<std::size_t>(node)];
        if (n.plane_ok == 0) return fail("point_leaf: plane " + std::to_string(n.planenum) + " out of range");
        // point_leaf's expression, operand for operand.
        const double d = static_cast<double>(n.normal[0]) * point.x + static_cast<double>(n.normal[1]) * point.y +
                         static_cast<double>(n.normal[2]) * point.z - static_cast<double>(n.dist);
        node = d >= 0.0 ? n.children[0] : n.children[1];
    }
    const auto leaf = static_cast<std::size_t>(-(node + 1));
    if (leaf >= leaf_contents_.size()) return fail("point_leaf: leaf " + std::to_string(leaf) + " out of range");
    return static_cast<std::uint32_t>(leaf);
}

std::expected<std::int32_t, BspError> FlatBspTree::contents(const math::Vec3& point, std::uint32_t model) const {
    if (!has_tree_) return kContentsEmpty;
    const auto leaf = this->leaf(point, model);
    if (!leaf) return std::unexpected(leaf.error());
    return leaf_contents_[*leaf];
}

std::expected<std::vector<std::uint32_t>, BspError> polygon_leaves(const BspFile& bsp, std::span<const math::Vec3> polygon, float margin) {
    if (!has_bsp_tree(bsp)) {
        return std::unexpected(BspError{BspErrorCode::InvalidReference, "polygon_leaves: the file has no BSP tree"});
    }
    std::vector<std::uint32_t> leaves;
    if (polygon.empty()) return leaves;
    if (auto walked = collect_polygon_leaves(bsp, bsp.models[0].headnode[0], polygon, static_cast<double>(margin), 0, leaves); !walked) {
        return std::unexpected(std::move(walked.error()));
    }
    std::sort(leaves.begin(), leaves.end());
    leaves.erase(std::unique(leaves.begin(), leaves.end()), leaves.end());
    return leaves;
}

std::expected<std::int32_t, BspError> point_contents(const BspFile& bsp, const math::Vec3& point, std::uint32_t model) {
    if (!has_bsp_tree(bsp)) return kContentsEmpty;
    const auto leaf = point_leaf(bsp, point, model);
    if (!leaf) return std::unexpected(leaf.error());
    return bsp.leafs[*leaf].contents;
}

}  // namespace hlradc::bsp
