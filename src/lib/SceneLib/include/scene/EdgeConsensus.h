#pragma once

#include <math/vec.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hlradc::scene {

struct LuxelSample;

// Shared edge cells (milestone 10, seams step B). Coplanar faces of one chart share the lattice
// cells along their common edges, but each face stores its own copy, and the engine blends the
// copies of the face it draws: two copies that differ make a step at the edge. Valid copies are
// one sample of one point and agree; copies that are reconstructed (dilated from their own face)
// or a footprint on one face only do not. Every cell in the bilinear support of an edge shared by
// two faces of a chart (the cells the engine blends at a point of the edge) is a group of the
// copies that meet there, and each group ends with one value:
//  * with valid copies: the mean of the valid copies, given to every OPEN copy (valid, or invalid
//    but reachable from the shared edge in the plane without crossing an occluder);
//  * without: the mean of every copy's reconstruction.
// A CLOSED copy (invalid and hidden from the edge: past a door jamb, behind a wall) keeps its own
// face's reconstruction: consensus never carries light through a wall.

/// Member flag: the copy is closed (keeps its own value when the group has valid copies).
inline constexpr std::uint32_t kEdgeCopyClosed = 0x80000000u;

/// Groups in CSR form: group g has members[offsets[g] .. offsets[g + 1]), each a luxel index
/// (ascending) or'ed with kEdgeCopyClosed. Every member is a copy of the same chart cell; groups
/// are disjoint and have at least two members. Empty (no offsets) when there are none.
struct SharedEdgeCells {
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint32_t> members;

    [[nodiscard]] std::size_t size() const noexcept { return offsets.empty() ? 0 : offsets.size() - 1; }
    [[nodiscard]] bool empty() const noexcept { return size() == 0; }
};

/// The two consensus passes (GPU twin: edge_consensus.comp, specialization constant 0).
enum class EdgeConsensusPass : std::uint32_t {
    /// Before dilation: in groups with valid copies, every valid copy takes their mean (so the
    /// dilation reads the agreed values).
    BeforeDilation = 0,
    /// After dilation: groups with valid copies give the first valid copy's value (their mean,
    /// after the BeforeDilation pass) to their open invalid copies; groups without valid copies give the
    /// mean of all copies to all of them.
    AfterDilation = 1,
};

/// Applies one pass to `values` (index-aligned with `luxels`; extra entries are ignored). Sums
/// run over members in order, then divide by the count.
void apply_edge_consensus(std::span<math::Vec3> values, std::span<const LuxelSample> luxels, const SharedEdgeCells& cells,
                          EdgeConsensusPass pass);

}  // namespace hlradc::scene
