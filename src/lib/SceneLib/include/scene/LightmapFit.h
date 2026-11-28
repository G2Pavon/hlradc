#pragma once

// Least-squares fit of lightmap values to the engine's reconstruction: the production fit's solver
// (milestone 17, phase 4.1 and step 4.2; sections 8, 13 and 14), run per
// group and channel by scene/LightmapFitStage.h. Pure data, no BSP, no GPU.
//
// The engine draws a face's stored bytes bilinearly between its luxel centres, clamped to its own
// rectangle (fit_bilinear). A FitProblem asks for the luxel values of a set of faces (one unknown per
// luxel, `FitFace::first` + row-major index, s fastest) such that
//  * at every data sample the face's reconstruction B_f(x, y) is close to its target value
//    (weight * (B_f(x, y) - value)^2),
//  * at every tie two faces reconstruct the same value at their own lattice coordinates of one
//    surface point (weight * (B_a(pa) - B_b(pb))^2: continuity across shared coplanar or fold edges),
//  * neighbouring luxels of a face do not differ more than the data asks (smoothness * sum of squared
//    4-neighbour differences: a mild regulariser that also decides luxels no sample reaches),
//  * every unknown stays in [lower, upper] (no overshoot: bounds the caller derives from the light
//    the luxel stands for).
// It is a convex quadratic program; solve_fit runs projected Gauss-Seidel on its normal equations
// (exact coordinate minimisation, so the objective never increases) from the values given.
// Not a blur: where the data is a reconstruction the basis can represent, the fit reproduces it.

#include <scene/FitPreconditioner.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hlradc::scene {

/// The four luxels (indices within the face's rectangle) and weights the engine blends at continuous
/// luxel coordinates (x, y): bilinear between luxel centres, coordinates clamped to the rectangle.
struct FitBilinear {
    std::array<std::uint32_t, 4> index{};
    std::array<double, 4> weight{};
};
[[nodiscard]] FitBilinear fit_bilinear(std::int32_t width, std::int32_t height, double x, double y) noexcept;

struct FitFace {
    std::uint32_t first{0};  ///< Its first unknown.
    std::int32_t width{0};
    std::int32_t height{0};
};

struct FitObservation {
    std::uint32_t local_face{0};  ///< Index into FitProblem::faces.
    double x{0.0}, y{0.0};  ///< Continuous luxel coordinates in the face's own lattice.
    double value{0.0};
    double weight{1.0};
};

struct FitTie {
    std::uint32_t face_a{0};
    double xa{0.0}, ya{0.0};
    std::uint32_t face_b{0};
    double xb{0.0}, yb{0.0};
    double weight{1.0};
};

struct FitProblem {
    std::vector<FitFace> faces;
    std::vector<FitObservation> samples;
    std::vector<FitTie> ties;
    std::vector<double> lower;  ///< Per unknown.
    std::vector<double> upper;  ///< Per unknown.
    double smoothness{0.0};

    [[nodiscard]] std::size_t unknowns() const noexcept { return lower.size(); }
};

struct FitSolveOptions {
    std::uint32_t max_sweeps{4000};
    double tolerance{1e-3};  ///< Stop when no unknown moved more than this in a sweep.
    /// Conjugate-gradient iterations (preconditioned) on the unbounded system first, then the result
    /// clamped to the bounds and refined by projected Gauss-Seidel: the same minimiser, reached in far
    /// fewer sweeps on large groups (0: projected Gauss-Seidel alone).
    std::uint32_t cg_iterations{0};
    /// CG stops when |r|^2 <= cg_residual_squared |b|^2 (1e-12, a residual 1e-6 of the right-hand side:
    /// milestone 17's rule; squared so the default compares exactly as it did).
    double cg_residual_squared{1e-12};
    FitPreconditioner preconditioner{FitPreconditioner::Jacobi};
    /// After continuous PGS converges, run 2 coordinate-descent sweeps rounding each unknown to the
    /// quadratic-optimal integer byte in [floor(lower), ceil(upper)] (clamped to [0, 255]; true blacks < 0.5 stay 0).
    bool integer_polish{false};
};

struct FitSolveStats {
    std::uint32_t cg_iterations{0};
    std::uint32_t sweeps{0};
    double last_change{0.0};
    bool converged{false};
    double objective_start{0.0};
    double objective_end{0.0};
};

/// The normal equations of a problem's geometry (samples' positions and weights, ties, smoothness),
/// which do not depend on the sample values: build once, solve for several right-hand sides (the three
/// channels, the lightstyles). Rows sorted, diagonal apart.
struct FitSystem {
    std::vector<std::uint32_t> row_offsets;  ///< CSR, one row per unknown.
    std::vector<std::uint32_t> columns;
    std::vector<double> coefficients;
    std::vector<double> diagonal;
    /// The IC(0) factor L (A ~ L L^T on A's lower pattern; empty: none): per row its entries left of
    /// the diagonal (CSR, columns ascending) and the diagonal. Rows of unknowns no term touches are 0.
    struct Ic0Factor {
        std::vector<std::uint32_t> row_offsets;
        std::vector<std::uint32_t> columns;
        std::vector<double> values;
        std::vector<double> diagonal;
        std::size_t fallback_pivots{0};  ///< Rows whose pivot was not positive enough (took the diagonal).
        double shift{0.0};               ///< The factor is of A + shift diag(A) (0: A itself).
        [[nodiscard]] bool empty() const noexcept { return diagonal.empty(); }
    } ic0_factor;
};
[[nodiscard]] FitSystem build_fit_system(const FitProblem& geometry);

/// Computes system.factor, the incomplete Cholesky factorisation IC(0) of A, or of A + shift diag(A)
/// with the smallest shift (1e-3, x4, ...) that has no breakdown (a pivot below 1e-6 of its diagonal);
/// a pivot that still breaks down takes the row's diagonal: a positive definite preconditioner always.
void factorize_fit_system(FitSystem& system);

/// The right-hand side of `geometry`'s samples with the given values (one per sample, in order;
/// the samples' own `value` is ignored).
[[nodiscard]] std::vector<double> fit_rhs(const FitProblem& geometry, std::span<const double> sample_values);
/// fit_rhs of three channels at once (each sample's bilinear term computed once; every channel's sums
/// in fit_rhs's order, so each equals fit_rhs of that channel bit for bit).
[[nodiscard]] std::array<std::vector<double>, 3> fit_rhs3(const FitProblem& geometry, std::span<const std::array<double, 3>> sample_values);

/// solve_fit on a prepared system: minimises over [lower, upper] from `values`; same result as
/// solve_fit on a problem with those values and bounds.
FitSolveStats solve_fit_system(const FitSystem& system, std::span<const double> rhs, std::span<const double> lower,
                          std::span<const double> upper, std::span<double> values, const FitSolveOptions& options = {});

/// Minimises the objective over the box [lower, upper], starting from `values` (one per unknown; a
/// start outside the box is clamped first), and leaves the result there. Unknowns no term touches
/// keep their (clamped) start. Deterministic.
FitSolveStats solve_fit(const FitProblem& problem, std::span<double> values, const FitSolveOptions& options = {});

}  // namespace hlradc::scene
