#pragma once

// The lightmap fit's data that the bake contract carries (milestone 22 step 1.1): the scene-time
// topology (BakeScene::fit_topology), the point samples a bake returns (BakeResult::fit_points) and the
// sub-point geometry they are taken at. The fit stage itself (scene/LightmapFitStage.h) includes this
// header; the contract headers (scene/BakeScene.h, scene/BakeResult.h) include only this one, so a baker
// never sees the stage, its BVH or the output encoding.

#include <math/vec.h>
#include <scene/LuxelSample.h>
#include <scene/ChartFrame.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hlradc::scene {

inline constexpr std::uint32_t kNoFitGroup = 0xFFFFFFFFu;
inline constexpr std::uint32_t kNoSubShading = 0xFFFFFFFFu;
/// Sub-points per luxel cell along each axis.
inline constexpr int kFitGrid = 4;
/// FitTopology::cell_visible: the bit of the cell's own lattice point (its centre).
inline constexpr std::uint32_t kFitCentreVisible = 1u << 16;
/// Faces with fewer visible sub-points than this are sampled at kFitFineGrid x kFitFineGrid per cell
/// (FitTopology::fine_points): small facets and slivers would otherwise get a handful of samples.
inline constexpr std::uint32_t kFitFineFaceSubPoints = 32;
inline constexpr int kFitFineGrid = 8;

/// A fine sample point of a small face (FitTopology::fine_points).
struct FitFinePoint {
    std::uint32_t luxel{0};
    math::Vec3 position{};
    /// The Phong normal AT the point (zero: flat). Sub-points take their cell's (cell_shading, at its
    /// lattice point), but a small face's lattice points lie off it, where the extrapolated normal can
    /// be far from the one on the face (milestone 18, F2a: a 4-unit lamp bulb lit from below).
    math::Vec3 shading{};

    [[nodiscard]] friend constexpr bool operator==(const FitFinePoint&, const FitFinePoint&) noexcept = default;
};

struct FitPiece {
    std::uint32_t face_a{0};
    std::uint32_t face_b{0};
    math::Vec3 p0{};
    math::Vec3 p1{};
    bool fold{false};  ///< Not coplanar (a smooth fold).

    [[nodiscard]] friend constexpr bool operator==(const FitPiece&, const FitPiece&) noexcept = default;
};

struct FitTopology {
    std::vector<std::uint32_t> group_of_face;  ///< Per face; kNoFitGroup when not fitted. Empty: no fit.
    std::vector<std::uint32_t> group_offsets;  ///< CSR over group_faces, groups.size() + 1 entries.
    std::vector<std::uint32_t> group_faces;    ///< Ascending within a group.
    std::vector<FitPiece> pieces;              ///< face_a < face_b, both of one group.
    /// Per luxel: bit (b * kFitGrid + a) for sub-point (a, b), kFitCentreVisible for its lattice point.
    std::vector<std::uint32_t> cell_visible;
    /// Per luxel, what its sub-points are evaluated with: the shading normal at its lattice point on its
    /// own face (zero = flat; ShadingNormals.h), and the light / texture-light candidate sets (the
    /// luxel's own when it is valid and not continued, else its first footprint sub-sample's, else the
    /// nearest such luxel's of its face).
    std::vector<math::Vec3> cell_shading;
    /// Sparse per-subpoint shading normals on non-flat Phong faces: per luxel, the offset of its
    /// kFitGrid x kFitGrid (16) shading normals in `sub_shading` (b * kFitGrid + a; zero = flat), or
    /// kNoSubShading on flat faces / cells whose sub-points all share the flat normal.
    std::vector<std::uint32_t> cell_sub_shading_first;
    std::vector<math::Vec3> sub_shading;
    std::vector<std::uint32_t> cell_light_set;
    std::vector<std::uint32_t> cell_emitter_set;
    /// Faces with fewer than kFitFineFaceSubPoints visible sub-points: fine_face 1, sampled at fine_points.
    std::vector<std::uint8_t> fine_face;
    std::vector<FitFinePoint> fine_points;

    [[nodiscard]] bool empty() const noexcept { return group_of_face.empty(); }
    [[nodiscard]] std::size_t groups() const noexcept { return group_offsets.empty() ? 0 : group_offsets.size() - 1; }

    [[nodiscard]] friend bool operator==(const FitTopology&, const FitTopology&) noexcept = default;
};

/// Sub-point (a, b) of a luxel's cell, in its chart's lattice plane: lattice offsets ((a + 0.5) / 4 - 0.5,
/// (b + 0.5) / 4 - 0.5) from its lattice point.
[[nodiscard]] math::Vec3 fit_subpoint(const ChartFrame& chart, const LuxelSample& luxel, int a, int b) noexcept;

/// One point sample of a bake.
struct FitPoint {
    std::uint32_t face{0};
    std::uint32_t luxel{0};  ///< The scene luxel whose footprint holds it.
    math::Vec3 position{};   ///< On the face.
    float weight{1.0f};      ///< Its share of the cell's area (a whole cell: 16).
    math::Vec3 value{};      ///< Linear irradiance (everything the luxel's output holds).
};

}  // namespace hlradc::scene
