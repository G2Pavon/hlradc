#pragma once

#include <scene/ChartFrame.h>

#include <math/vec.h>

#include <cstdint>

namespace hlradc::scene {

/// Distance (world units) that a luxel's surface point is pushed along the
/// face normal before any ray is traced, preventing coplanar self-intersection.
inline constexpr float kNormalOffsetEpsilon = 1.0f;

/// LuxelSample::continued_face of a sample that lies on its own face's plane.
inline constexpr std::uint32_t kNotContinued = 0xFFFFFFFFu;

/// One sample to be shaded (a luxel's own point, or a footprint sub-sample): a point on a BSP face and the
/// face normal.
/// `position` is the reconstructed *surface* point; use `trace_origin()` for
/// the offset point from which rays must be launched.
struct LuxelSample {
    math::Vec3 position{};       ///< World-space surface point at the luxel center.
    math::Vec3 normal{0.0f, 0.0f, 1.0f};  ///< Unit face normal (oriented to the lit side).
    std::uint32_t face_index{0}; ///< Index of the owning face in the source map.
    std::uint32_t chart{kNoChart};  ///< BakeScene::charts entry whose lattice holds this luxel.
    std::int32_t lattice_u{0};      ///< Integer lattice coordinates of the luxel in its chart.
    std::int32_t lattice_v{0};
    /// False when the luxel's trace origin lies inside solid (or sky) contents (a lattice point
    /// outside its face, inside an adjacent brush), or when it lies outside its face's polygon and the
    /// segment to it from the polygon crosses an occluder (scene/builder/LuxelValidity.h, rules 1
    /// and 2). Such a luxel is never a valid sample of the surface; bakers skip it and reconstruct
    /// its value from valid neighbours of the same face (scene/LuxelDilation.h) so the engine's
    /// bilinear filter reads sensible values at the edge.
    bool valid{true};
    /// An INVALID luxel (trace origin in solid) whose footprint reaches into its own face: its value
    /// is the mean of its open footprint sub-samples (BakeScene::footprint_luxels), so dilation and edge
    /// consensus treat it as a sample (is_sampled()). It still places no cascade probe (its centre
    /// is in solid). Set by BspSceneBuilder after the footprints (scene/Footprint.h; at coarse
    /// lightmap scales a face's outermost luxel can sit outside it while the strip of face it
    /// stands for holds a shadow edge, which dilation from the face's inner luxels erased).
    bool valued_by_footprint{false};
    /// 0 for a luxel of a face. k >= 1 for the k-th footprint sub-sample of a luxel
    /// (BakeScene::footprint_samples, scene/Footprint.h): it shares its luxel's face, chart and lattice
    /// coordinates but is its own sample point (its own level-0 cascade cell).
    std::uint8_t sub_sample{0};
    /// Phong shading normal (scene/builder/ShadingNormals.h): the face normals of a faceted curved
    /// surface interpolated across its facets, used for the receiver cosine of direct light only.
    /// Zero (the default) means the flat `normal`. `normal` stays the geometry: ray origins, the
    /// hemisphere light may come from, validity, footprints and the cascades' frames use it.
    math::Vec3 shading_normal{0.0f, 0.0f, 0.0f};
    /// The texture lights this sample may receive light from: a set of BakeScene::emitter_candidates
    /// (scene/CandidateSets.h), chosen from its trace origin. Ignored while the scene has no
    /// sets (every emitter is a candidate).
    std::uint32_t emitter_set{0};
    /// The point and spot lights this sample may receive light from: a set of
    /// BakeScene::light_candidates (the same contract, M14 phase 3). Ignored while the scene has no
    /// light sets (every light is a candidate). Directional lights are in every set.
    std::uint32_t light_set{0};
    /// kNotContinued, or the face the sample was continued onto (milestone 16, scene/SmoothEdges.h,
    /// scene/builder/LuxelContinuation.h): a luxel whose lattice point lies past a fold of its face
    /// is sampled at that point unfolded about the edge onto the neighbour face, as VHLT does.
    /// `position` and `normal` are then the neighbour's (its surface point and normal) and its
    /// shading normal is interpolated on the neighbour; `face_index`, `chart` and the lattice
    /// coordinates stay its own (the lightmap it belongs to).
    std::uint32_t continued_face{kNotContinued};

    /// Whether the luxel's value is a sample of its surface: a valid luxel, or an invalid one sampled
    /// through its footprint. Dilation reconstructs the others.
    [[nodiscard]] constexpr bool is_sampled() const noexcept { return valid || valued_by_footprint; }

    [[nodiscard]] constexpr bool continued() const noexcept { return continued_face != kNotContinued; }
    /// The face whose surface the sample lies on: continued_face when continued, else face_index.
    [[nodiscard]] constexpr std::uint32_t surface_face() const noexcept {
        return continued() ? continued_face : face_index;
    }

    /// The normal direct light is shaded with: shading_normal when set, else normal.
    [[nodiscard]] constexpr math::Vec3 effective_shading_normal() const noexcept {
        return shading_normal == math::Vec3{} ? normal : shading_normal;
    }

    /// Ray origin for this luxel: `position` pushed `kNormalOffsetEpsilon` along `normal`.
    [[nodiscard]] constexpr math::Vec3 trace_origin() const noexcept {
        return position + normal * kNormalOffsetEpsilon;
    }

    [[nodiscard]] friend constexpr bool operator==(const LuxelSample&, const LuxelSample&) noexcept = default;
};

}  // namespace hlradc::scene
