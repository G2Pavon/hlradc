#pragma once

// Shadow anti-aliasing across folds: which fold piece a luxel's area box continues across, and the
// placement of a box point (milestone 16 phase 2b; byte-deciding policy, device-free, since milestone 22
// step 3.2). The anti-aliasing pass evaluates a flagged luxel's direct light over a box of points in its chart's
// plane. Next to a FOLD of its face (a smooth edge whose neighbour is not coplanar, scene/SmoothEdges.h)
// the points past the edge lie on the face's plane continued, in the air or in solid, as the luxels did
// before their continuation (scene/builder/LuxelContinuation.h). Such a point is unfolded about the
// fold onto the neighbour, as VHLT's sample growth does: same distance from the edge, along the
// neighbour, with the neighbour's normal and the luxel's own shading normal (as its in-plane points:
// every fold is a smooth edge, so the Phong field is continuous across it; turning the normal by the
// fold angle overshot on smoothed facets); it counts when the path from the luxel's trace origin over
// the edge (via the point 1 unit off both planes) to its own trace origin is clear. One fold per luxel:
// the fold piece of its face nearest its lattice point within kShadowAaFoldReach luxels; points past it
// beyond its ends stay as before. Pure CPU: the selection the baker packs (baker/ShadowAaFolds.h,
// shadow_aa.comp) and the CPU twin of the kernel's continuation (shadow_aa_point).

#include <scene/BakeScene.h>
#include <scene/LuxelSample.h>
#include <scene/SampleScene.h>

#include <bvh/BvhTypes.h>

#include <math/vec.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hlradc::scene {

/// A luxel without a fold record.
inline constexpr std::uint32_t kNoShadowAaFold = 0xFFFFFFFFu;
/// How far (luxels of the chart's spacing) a luxel's lattice point may lie from a fold piece to get it.
inline constexpr float kShadowAaFoldReach = 2.0f;
/// A box point must lie this far (world units) past the fold's edge line to be unfolded: on the line
/// both sides are one point, and rounding must not choose between them (SHADOW_AA_FOLD_MIN_PAST in
/// shadow_aa.comp).
inline constexpr float kShadowAaFoldMinPast = 1.0e-3f;

/// One fold piece, as the selection sees it (host form; GpuShadowAaFold is its std430 packing).
struct ShadowAaFold {
    math::Vec3 start{};
    float span{0.0f};        ///< Its length along `direction`.
    math::Vec3 direction{};  ///< Unit, along the edge.
    math::Vec3 outward{};    ///< Unit, in the face's plane, out of the face.
    math::Vec3 inward{};     ///< Unit, in the neighbour's plane, into the neighbour.
    math::Vec3 normal{};     ///< The neighbour's normal.
};

/// Which fold each luxel takes: the fold pieces and, per luxel, an index into them.
struct ShadowAaFoldSelection {
    std::vector<ShadowAaFold> folds;
    /// Per luxel (the first `luxel_count` of the scene): an index into `folds`, or kNoShadowAaFold.
    std::vector<std::uint32_t> luxel_fold;
};

/// The chart whose lattice plane a luxel's box lies in: its own chart, or for a continued luxel
/// (LuxelSample::continued(), milestone 16) the chart of the face it lies on; kNoChart when it
/// has none.
[[nodiscard]] std::uint32_t shadow_aa_chart(const BakeScene& scene, const LuxelSample& luxel) noexcept;

/// Which of `sample_scene`'s scene luxels the shadow anti-aliasing may flag, and the chart each one's box lies on
/// (milestone 33 step 3.4: the rule the baker's kink pass reads). Placed = its shadow_aa_chart exists and its face has a
/// lightmap rectangle (a luxel of a scene made in memory may have neither: the kernels would have nothing to read).
/// A plain luxel is eligible when valid and placed; a footprint luxel (its value is its sub-samples' mean) when
/// INVALID and placed: a valid one is only a neighbour of the kink test. `eligible` is 1 or 0 per luxel (the
/// width a kernel reads), `chart` its box's chart, 0 when not placed.
struct ShadowAaEligibility {
    std::vector<std::uint32_t> eligible;
    std::vector<std::uint32_t> chart;
};
[[nodiscard]] ShadowAaEligibility shadow_aa_eligible(const SampleScene& sample_scene);

/// The fold selection of `scene`'s first `luxel_count` luxels (valid or footprint-sampled, with an
/// shadow_aa_chart), against the face each lies on (LuxelSample::surface_face()).
[[nodiscard]] ShadowAaFoldSelection select_shadow_aa_folds(const BakeScene& scene, std::size_t luxel_count);

/// A box point of the anti-aliasing pass: where it is evaluated (the trace origin), with which normals, and
/// whether it counts.
struct ShadowAaPoint {
    math::Vec3 origin{};
    math::Vec3 normal{};
    math::Vec3 shading{};
    bool counts{false};
};

/// The CPU twin of shadow_aa.comp's point placement: `offset` (in the chart's plane) from the luxel's
/// surface point, continued across `fold` (nullptr: none) when past it, its reach tested against `tree`
/// from `reach_origin` (nullptr: the luxel's trace origin; an invalid footprint luxel's first
/// sub-sample's).
[[nodiscard]] ShadowAaPoint shadow_aa_point(const bvh::Bvh& tree, const LuxelSample& luxel, const math::Vec3& offset,
                                   const ShadowAaFold* fold, const math::Vec3* reach_origin = nullptr);

}  // namespace hlradc::scene
