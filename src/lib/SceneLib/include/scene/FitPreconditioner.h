#pragma once

// The lightmap fit's conjugate-gradient preconditioner (scene/LightmapFit.h), in a header of its own so the
// fit stage's options (scene/LightmapFitOptions.h) name it without the solver.

#include <cstdint>

namespace hlradc::scene {

/// The conjugate gradient's preconditioner (milestone 18 step 1.D).
enum class FitPreconditioner : std::uint8_t {
    Jacobi,              ///< The diagonal.
    IncompleteCholesky,  ///< IC(0) on the system's pattern (FitSystem::factor; Jacobi when absent).
};

}  // namespace hlradc::scene
