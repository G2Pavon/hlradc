#include <bsp/Pvs.h>

#include <algorithm>
#include <string>

namespace hlradc::bsp {
namespace {

std::unexpected<BspError> invalid(std::string message) {
    return std::unexpected(BspError{BspErrorCode::InvalidReference, std::move(message)});
}

}  // namespace

std::uint32_t pvs_leaf_count(const BspFile& bsp) noexcept {
    if (bsp.models.empty() || bsp.models[0].visleafs <= 0 || bsp.leafs.empty()) return 0;
    // Leaves 1..visleafs must exist (leaf 0 is the solid leaf).
    return static_cast<std::uint32_t>(std::min<std::size_t>(static_cast<std::size_t>(bsp.models[0].visleafs), bsp.leafs.size() - 1));
}

std::expected<std::vector<std::uint8_t>, BspError> decompress_pvs(const BspFile& bsp, std::uint32_t leaf) {
    if (leaf >= bsp.leafs.size()) return invalid("decompress_pvs: leaf " + std::to_string(leaf) + " out of range");
    const std::uint32_t visleafs = pvs_leaf_count(bsp);
    if (bsp.visibility.empty() || visleafs == 0 || leaf == 0 || bsp.leafs[leaf].visofs < 0) return std::vector<std::uint8_t>{};
    std::size_t at = static_cast<std::size_t>(bsp.leafs[leaf].visofs);
    if (at >= bsp.visibility.size()) {
        return invalid("decompress_pvs: the row of leaf " + std::to_string(leaf) + " starts outside the visibility lump");
    }
    const std::size_t bytes = (static_cast<std::size_t>(visleafs) + 7) / 8;
    std::vector<std::uint8_t> row;
    row.reserve(bytes);
    while (row.size() < bytes) {
        if (at >= bsp.visibility.size()) break;
        const std::uint8_t b = bsp.visibility[at++];
        if (b != 0) {
            row.push_back(b);
            continue;
        }
        if (at >= bsp.visibility.size()) break;
        const std::size_t run = bsp.visibility[at++];
        row.insert(row.end(), std::min(run, bytes - row.size()), std::uint8_t{0});
    }
    if (row.size() < bytes) {
        return invalid("decompress_pvs: the row of leaf " + std::to_string(leaf) + " runs past the visibility lump");
    }
    return row;
}

bool pvs_contains(std::span<const std::uint8_t> row, std::uint32_t leaf) noexcept {
    if (row.empty()) return true;
    if (leaf == 0) return false;
    const std::size_t bit = leaf - 1;
    if (bit / 8 >= row.size()) return false;
    return ((row[bit / 8] >> (bit % 8)) & 1u) != 0;
}

std::expected<FaceLeaves, BspError> face_leaves(const BspFile& bsp) {
    const std::uint32_t visleafs = pvs_leaf_count(bsp);
    std::vector<std::vector<std::uint32_t>> per_face(bsp.faces.size());
    for (std::uint32_t l = 1; l <= visleafs; ++l) {
        const DLeaf& leaf = bsp.leafs[l];
        for (std::uint32_t m = 0; m < leaf.nummarksurfaces; ++m) {
            const std::size_t at = static_cast<std::size_t>(leaf.firstmarksurface) + m;
            if (at >= bsp.mark_surfaces.size()) {
                return invalid("face_leaves: leaf " + std::to_string(l) + " lists mark surfaces past the lump");
            }
            const std::size_t face = bsp.mark_surfaces[at];
            if (face >= per_face.size()) {
                return invalid("face_leaves: leaf " + std::to_string(l) + " lists face " + std::to_string(face) + ", out of range");
            }
            std::vector<std::uint32_t>& leaves = per_face[face];
            if (leaves.empty() || leaves.back() != l) leaves.push_back(l);  // leaves come in ascending order
        }
    }
    FaceLeaves out;
    out.offsets.reserve(per_face.size() + 1);
    out.offsets.push_back(0);
    for (const std::vector<std::uint32_t>& leaves : per_face) {
        out.leaves.insert(out.leaves.end(), leaves.begin(), leaves.end());
        out.offsets.push_back(static_cast<std::uint32_t>(out.leaves.size()));
    }
    return out;
}

}  // namespace hlradc::bsp
