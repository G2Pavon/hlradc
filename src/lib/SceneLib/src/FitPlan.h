#pragma once

// Internal: the prepared plan of a lightmap fit (scene/LightmapFitStage.h; split from LightmapFitStage.cpp
// in milestone 22 step 5.3), what prepare_fit (LightmapFitPrepare.cpp) builds once per sample layout and
// apply_fit (LightmapFitApply.cpp) solves for each lightstyle.

#include <scene/FitTypes.h>
#include <scene/LightmapFit.h>
#include <scene/LightmapFitStage.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hlradc::scene {

struct FitPlan {
    std::size_t input_count{0};
    std::vector<std::uint32_t> order;  ///< Sorted point -> input index (fitted faces only, by cell).
    std::vector<FitPoint> layout;      ///< Sorted points (values unused).
    std::vector<std::uint32_t> cell_first;    ///< Distinct cells' first sorted point; + end.
    std::vector<std::uint32_t> cell_of_point;
    std::vector<std::uint32_t> reach_offsets;  ///< CSR over reach_cells, per cell.
    std::vector<std::uint32_t> reach_cells;
    /// The separable band limit (C): each sub-point's node on its face's quarter-luxel grid
    /// (4 x + 1.5, 4 y + 1.5 in the face's own lattice), -1 for other points; the faces' point ranges.
    std::vector<std::int32_t> grid_x, grid_y;
    struct FaceRange {
        std::uint32_t face, begin, end;
        int nodes_per_luxel;  ///< Grid nodes per luxel: kFitGrid, or kFitFineGrid on a fine face.
        double radius_u{0.0}, radius_v{0.0};  ///< The band limit's tent on this face, per lattice axis (luxels).
        double coupling{1.0};  ///< S5: the weight of other faces' points in this face's targets (LightmapFitOptions::coupling_area).
    };
    std::vector<FaceRange> face_ranges;
    /// Per cell (CSR): the points of its reach cells a grid point still sums directly (points of other
    /// faces, and points of its face off the grid: centres). Built with LightmapFitOptions::separable.
    bool separable{false};
    std::vector<std::uint32_t> pairwise_offsets;
    std::vector<std::uint32_t> pairwise_points;
    /// Per cell (CSR): the points of its reach cells its points OFF the grid (centres; every point
    /// without the separable form) sum. Both lists keep only points inside the tent of at least one
    /// of the cell's points of that kind (a box in the face's lattice, with a margin): the others
    /// weigh exactly 0 for every point of the cell (milestone 18 step 1.A), so dropping them leaves
    /// every sum and its order unchanged.
    std::vector<std::uint32_t> offgrid_offsets;
    std::vector<std::uint32_t> offgrid_points;

    struct Group {
        std::vector<std::uint32_t> points;      ///< Sorted point indices, in sample order.
        std::vector<std::uint32_t> faces;       ///< The group's faces (ascending).
        std::vector<std::uint32_t> first;       ///< Each face's first unknown.
        std::vector<std::uint8_t> has_points;   ///< Faces fitted (with at least one point).
        FitProblem geometry;                    ///< Samples (positions, weights), ties, smoothness.
        FitSystem system;
        std::vector<std::uint32_t> support_offsets;  ///< CSR per unknown: sorted points under its support.
        std::vector<std::uint32_t> support;
        std::vector<std::uint8_t> exterior;          ///< Per unknown: 1 when its lattice centre is not visible on its face.
    };
    std::vector<Group> groups;
};

}  // namespace hlradc::scene
