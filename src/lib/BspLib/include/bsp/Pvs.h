#pragma once

// The world's potentially visible sets (LUMP_VISIBILITY), as the engine and the compilers read them.
//
// Each world leaf l in [1, models[0].visleafs] has `visofs`, the offset of its row in the lump: one
// bit per world leaf (bit l' - 1 = leaf l', least significant bit first), run-length encoded so that
// a zero byte is followed by the count of zero bytes it stands for (DecompressVis in the Valve tools
// and the engine). A set bit means "some line through empty space may join the two leaves": vis is
// conservative, a cleared bit guarantees that no such line exists. Leaf 0 is the shared solid leaf
// and has no row. Format knowledge only: what the rows are used for lives in higher layers.

#include <bsp/BspError.h>
#include <bsp/BspFile.h>

#include <cstdint>
#include <expected>
#include <span>
#include <vector>

namespace hlradc::bsp {

/// World leaves that carry visibility (models[0].visleafs, clamped to the leaf lump; 0 without
/// models).
[[nodiscard]] std::uint32_t pvs_leaf_count(const BspFile& bsp) noexcept;

/// The decompressed PVS row of `leaf`: (pvs_leaf_count + 7) / 8 bytes. EMPTY when the file
/// carries no visibility for it (no visibility lump, no visible leaves, leaf 0, or visofs < 0): read
/// that as "everything is potentially visible". A row whose offset lies outside the lump, or whose
/// runs end before the row is complete, is an InvalidReference error; `leaf` out of range too.
[[nodiscard]] std::expected<std::vector<std::uint8_t>, BspError> decompress_pvs(const BspFile& bsp, std::uint32_t leaf);

/// Whether `leaf` is in a row from decompress_pvs: true for an empty row (no information), false
/// for leaf 0 or a leaf past the row, else bit leaf - 1.
[[nodiscard]] bool pvs_contains(std::span<const std::uint8_t> row, std::uint32_t leaf) noexcept;

/// For each face, the world leaves (1-based, ascending, each once) whose mark surfaces list it: the
/// leaves the face borders. Faces of brush models are in no leaf. CSR: face f's leaves are
/// leaves[offsets[f], offsets[f + 1]); offsets has faces.size() + 1 entries.
struct FaceLeaves {
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint32_t> leaves;

    [[nodiscard]] std::span<const std::uint32_t> of(std::size_t face) const noexcept {
        return std::span<const std::uint32_t>(leaves).subspan(offsets[face], offsets[face + 1] - offsets[face]);
    }
};
/// Mark surfaces outside the mark-surface lump, or naming a face that does not exist, are
/// InvalidReference errors.
[[nodiscard]] std::expected<FaceLeaves, BspError> face_leaves(const BspFile& bsp);

}  // namespace hlradc::bsp
