#pragma once

// The options of the lightmap fit stage (scene/LightmapFitStage.h; milestone 17 onwards), in a header of their
// own so the scene build's options (scene/BspSceneBuilder.h) carry them without the stage.

#include <scene/FitPreconditioner.h>

#include <cstdint>

namespace hlradc::scene {

struct LightmapFitOptions {
    double tent_radius{1.0};   ///< Of the band-limiting tent, in luxels.
    double tie_weight{4.0};
    double smoothness{0.02};
    double tolerance{0.05};    ///< Bytes.
    std::uint32_t max_sweeps{3000};
    std::uint32_t cg_iterations{300};  ///< FitSolveOptions::cg_iterations (0: projected Gauss-Seidel alone).
    double cg_residual_squared{1e-12}; ///< FitSolveOptions::cg_residual_squared.
    /// FitSolveOptions::preconditioner; IncompleteCholesky (the default since milestone 18 step 1.D: the solve
    /// 44-59 % faster on large maps, as close or closer to the minimiser) factors every group's system
    /// in prepare_fit; Jacobi is milestone 17's.
    FitPreconditioner preconditioner{FitPreconditioner::IncompleteCholesky};
    /// The band limit's sub-point pairs of one face through a separable tent on the face's grid (the
    /// same sums in another order); false: every pair summed directly (the reference).
    bool separable_band_limit{true};
    /// The band limit and the bounds of a face take the points of another face of its group only when
    /// the two faces' normals are strictly within this angle (milestone 18, F1): not the far side of a
    /// thin model (a column narrower than a luxel, whose interior blocks nothing when it is a brush
    /// entity), which the world-space reach of a luxel otherwise includes. 90 removes the far side and
    /// keeps the smooth neighbourhood (50 measurably steps the folds of dev.bsp's faceted sphere;
    /// milestone 18, section 10.3). 180: every face of the group (milestone 17).
    double surface_angle_degrees{90.0};
    /// Each luxel bounded by the targets of the group's samples under its support (true, the default);
    /// false: [0, 255] (milestone 19 step 2.B.0's study of small faces).
    bool no_overshoot{true};
    /// Bounded extrapolation margin for exterior luxels (whose lattice centre lies outside the visible face):
    /// their bounds widen by exterior_extrapolation * (hi - lo) within [0, 255] so linear gradients continue
    /// cleanly to polygon edges without overshoot on interior luxels (0: strict [lo, hi] clamp everywhere).
    double exterior_extrapolation{0.5};
    /// Coordinate-descent integer polish after continuous PGS: snaps unknowns onto integer byte levels while
    /// respecting bilinear coupling and cross-face ties (milestone 47 step 4).
    bool integer_polish{true};
    /// Milestone 20 step 1.3: a group none of whose samples and baked luxels reaches this many output
    /// levels on a channel for a lightstyle is black for it, and left as baked (no band limit, no
    /// solve): with `bounds` every luxel a sample supports is fitted inside its targets' range, so
    /// below the threshold; a luxel no sample supports follows its neighbours and its ties, at most a
    /// few times the largest target (about 5x at the default tie weight and smoothness), so well
    /// under the half level that would make a byte. Most (group, lightstyle) pairs of a switchable
    /// light are such (plan section 4, F3). 0 (or `bounds` off): every group is fitted.
    double dark_output_levels{0.05};
    /// Milestone 19 step 2.B, candidate S3 (off: false): the band limit's tent on a face never wider
    /// than the face: per lattice axis min(radius, the extent of the face's points on it plus one
    /// point spacing), at least 1/4 luxel. A face smaller than a luxel shows one bilinear patch, which
    /// carries its own mean and slope and cannot ring; its target is its own light, not its
    /// surroundings'. Faces at least `tent_radius` wide on both axes are unchanged.
    bool clamp_tent_to_face{false};
    /// Candidate S2 (0: off): a face's tie weight capped at this many times its samples' weight (its
    /// visible area: 16 per luxel cell); each tie scaled by the smaller of its two faces' factors.
    /// Ties that cannot outweigh a small face's own data.
    double tie_cap{0.0};
    /// Small faces keep their own light (milestone 19 step 2.B, "S5b", the DEFAULT since decision Q3;
    /// 0: off, the output before). A face whose samples' weight W_f is below 16 x coupling_area (its
    /// visible area below that many luxel cells) gets s_f = (W_f / (16 x coupling_area))^coupling_power:
    /// in its band-limited targets the other faces' points weigh s_f times as much (and, with
    /// coupling_ties, its ties min(s_a, s_b) times as much: "S5", measured and not taken, it shows the
    /// facets of curved surfaces). Continuous in the face's size; faces of at least coupling_area cells
    /// are unchanged bit for bit. Plan section 10.9-10.10: R on faces < 2 cells -9 to -25 %, the truth
    /// sample's R lower or equal on every map, fold steps at small faces +0.02 to +0.25 byte.
    double coupling_area{4.0};
    double coupling_power{4.0};
    bool coupling_ties{false};
    unsigned threads{0};       ///< parallel/ParallelFor.h.
};

}  // namespace hlradc::scene
