#pragma once

// Near visibility for the optional baked ambient occlusion (milestone 30; cascade/AmbientOcclusion.h holds the
// settings and the rule). Device-free definitions and CPU twins: what the baker computes once per
// prepared geometry, and how it enters the final composition and the lightmap fit's samples.
//
// Exactness: every division and trigonometric function is the host's. The device kernels only multiply and
// add in the order written here (ao_near.comp: the weighted sums of a cell; ao_gather.comp: the direction of
// a ray from a frame made by ao_sample_points / ao_support_points, and integer counts), so the device equals these functions bit
// for bit wherever its traversal agrees with the CPU's (the BVH contract: hit and miss identical, shared-edge
// ties apart).

#include <cascade/AmbientOcclusion.h>
#include <cascade/CascadeLayout.h>
#include <cascade/CascadeTwin.h>

#include <bvh/BvhTypes.h>
#include <scene/FitSampling.h>
#include <scene/SampleScene.h>

#include <math/vec.h>

#include <cstdint>
#include <span>
#include <vector>

namespace hlradc::cascade {

// ---- -ao low: the level-0 segments ----

/// The weighted transmittance sums of one level-0 cell: per bin b in order and per existing link k in order,
/// w = W_b * w_k (the level-0 weight, the link weight), total += w, clear += w * transmittance (the merge's
/// own: 1 or 0 for a plain cell, beta or 0 for a hybrid corner probe). A cell that traces to infinity
/// (CascadeLayout::corner_kind without a hybrid link set) sums W_b * (its near rays' escaped share over
/// [0, t0]); a cell of a chart whose top level is 0 has no level-0 interval and sums nothing (V = 1).
struct NearSums {
    float clear{0.0f};
    float total{0.0f};
};
[[nodiscard]] NearSums cell_near_sums(const scene::BakeScene& scene, const bvh::Bvh& bvh, const CascadeLayout& layout,
                                      std::uint32_t cell);

/// V of a cell from its sums: clear / total, 1 when total is 0.
[[nodiscard]] float near_visibility(const NearSums& sums) noexcept;

// ---- -ao high: rays at the points near geometry ----

/// The scene luxels -ao high traces again at their support: a lightmapped luxel whose V (its own samples', stage A)
/// is below `below`, or one that is not a plain sample of its face (footprint, continued, invalid). No ring
/// (milestone 30 Phase 0, section 13.3; M30.1: V from the luxel's own rays, not V_low).
[[nodiscard]] std::vector<std::uint8_t> ao_flagged_luxels(const scene::SampleScene& sample_scene, std::span<const float> luxel_v,
                                                          float below);

/// `rays` cosine-distributed directions about +z (local frame), equal-area strata of the unit disk lifted
/// to the hemisphere (Malley): 4 rings below 64 rays, 8 from 64; rays / rings around each.
[[nodiscard]] std::vector<math::Vec3> ao_directions(std::uint32_t rays);

/// One point -ao high traces. Its rays are `tangent * d.x + bitangent * d.y + normal * d.z` for the table's
/// d (the frame about the shading normal, or the face normal when flat, already turned by the point's own
/// angle), counted when they leave the face's front (dot with face_normal > 0), each an occlusion test from
/// `origin` to `distance` with the world front-only zone.
struct AoPoint {
    math::Vec3 origin{};
    float distance{0.0f};
    math::Vec3 tangent{}, bitangent{}, normal{};
    math::Vec3 face_normal{};
    std::uint32_t luxel{0};    ///< The scene luxel whose V it serves.
    std::uint8_t sub{0};       ///< Its fit sub-point (b * 4 + a), or kAoSamplePoint: a sample.
    std::uint32_t sample{0};   ///< kAoSamplePoint: the sample (the luxel, or a footprint sub-sample).
};
inline constexpr std::uint8_t kAoSamplePoint = 255;

/// Stage A of -ao high (M30.1): every lightmapped scene luxel at its own samples (a footprint luxel: its
/// sub-samples; their own shading normals), in luxel order. Each point's frame is turned about its normal by a
/// hashed angle (decorrelation).
[[nodiscard]] std::vector<AoPoint> ao_sample_points(const scene::SampleScene& sample_scene, const AoSettings& settings);

/// Stage B: the visible fit sub-points (scene::fit_subpoint, the cell's shading normal) of the flagged luxels of
/// fitted faces (FitTopology), in luxel order, sub-points in bit order. A flagged luxel elsewhere keeps stage A.
[[nodiscard]] std::vector<AoPoint> ao_support_points(const scene::SampleScene& sample_scene, std::span<const std::uint8_t> flagged,
                                                     const AoSettings& settings);

/// V per scene luxel from stage A: the mean of its samples' points (`points` from ao_sample_points).
[[nodiscard]] std::vector<float> ao_sample_luxel_visibility(const scene::SampleScene& sample_scene, std::span<const AoPoint> points,
                                                            std::span<const float> point_v);

/// The clear and counted rays of one point (the CPU twin of ao_gather.comp).
struct AoCounts {
    std::uint32_t clear{0};
    std::uint32_t counted{0};
};
[[nodiscard]] AoCounts ao_point_counts(const bvh::Bvh& bvh, const AoPoint& point, std::span<const math::Vec3> directions);

/// V of a point from its counts: clear / counted, 1 when nothing was counted.
[[nodiscard]] float ao_point_visibility(const AoCounts& counts) noexcept;

// ---- -ao dirt: obscurance with a linear falloff (milestone 31) ----

/// The dirt directions about +z (local frame): ericw-tools' and q3map2's ordered set, 16 azimuths (i * 22.5
/// degrees from the tangent) times 3 elevations ((j + 1/2) * 88 / 3 degrees from the normal), azimuth outer:
/// 48 directions, uniform in ANGLE (grazing directions count as much as the normal), the same at every point.
inline constexpr std::uint32_t kAoDirtAzimuths = 16;
inline constexpr std::uint32_t kAoDirtElevations = 3;
inline constexpr double kAoDirtConeDegrees = 88.0;
[[nodiscard]] std::vector<math::Vec3> ao_dirt_directions();

/// One point per lightmapped scene luxel, in luxel order (milestone 31.1; ericw samples each luxel once): a valid
/// luxel at its own position (a continued one on its neighbour face), an invalid one at its face point
/// (BakeScene::dirt_points: the nearest point of its face to its lattice point past the edge, just inside it); an
/// invalid luxel without one (covered by a brush standing on its face) gets no point: the baker dilates its factor
/// from its face's neighbours (scene::dilate_masked_luxels). The luxel's shading normal, the frame NOT turned.
[[nodiscard]] std::vector<AoPoint> ao_dirt_points(const scene::SampleScene& sample_scene, const AoSettings& settings);

/// -ao dirt's factor per scene luxel (milestone 31.1; milestone 33 step 3.5 from the Vulkan baker): the openness of
/// each traced point (`openness`, one per `points`) as a linear factor for its luxel (ao_dirt_linear_factor), then the
/// light's reconstruction order (scene::reconstruct_luxels'): the copies of a chart cell on coplanar faces agree (edge
/// consensus of the samples), a luxel without a point (covered by a brush on its face) takes its face's neighbours'
/// factor (dilation), edge consensus of the reconstructed values. 1 where nothing reaches.
[[nodiscard]] std::vector<float> ao_dirt_luxel_factor(const scene::SampleScene& sample_scene, std::span<const AoPoint> points,
                                                      std::span<const float> openness, const AoSettings& settings,
                                                      float encoding_exponent);

/// That factor at the lightmap fit's layout points (milestone 32 step 4.1): a centre its luxel's factor, a sample its
/// face's luxels' read through its stencil (as the fit's samples read the indirect light), so the fit's ties make faces
/// that continue each other agree on their shared edge. A point whose cell is past `luxel_factor` takes 1.
[[nodiscard]] std::vector<float> ao_dirt_fit_values(const scene::FitSampleLayout& layout, std::span<const float> luxel_factor);

/// A ray's distance in fixed point, 1/16 unit: q = uint(min(t, distance) * 16 + 1/2), t = distance on a miss (float
/// operations in this order, no fused multiply-add: ao_dirt.comp's). Integer sums do not depend on how the work is
/// split; the device's q equals this one wherever its t does (the BVH contract: t to relative 1e-5, so a q may
/// differ by one where t sits on a rounding boundary; user decision Q4).
[[nodiscard]] std::uint32_t ao_dirt_quantum(float t, float distance) noexcept;

/// The sum of the counted rays' quanta and the counted rays (those leaving the face's front) of one point: the
/// CPU twin of ao_dirt.comp. Each ray is a nearest-hit test from `origin` to `distance` with the world front-only zone.
struct AoDirtSums {
    std::uint32_t sum{0};
    std::uint32_t counted{0};
};
[[nodiscard]] AoDirtSums ao_dirt_point_sums(const bvh::Bvh& bvh, const AoPoint& point, std::span<const math::Vec3> directions);

/// The openness 1 - O of a point: sum / (counted * ao_dirt_quantum(distance, distance)) (a miss is exactly 1); 1
/// when nothing was counted.
[[nodiscard]] float ao_dirt_openness(const AoDirtSums& sums, float distance) noexcept;

// ---- The field a bake composes and fits with ----

/// Near visibility where a bake needs it: per sample (the composition), per scene luxel (the fit's
/// reads), and per flagged fitted luxel its sub-points' (the fit's samples there).
struct AoField {
    std::vector<float> sample;           ///< Per sample.
    std::vector<float> luxel;            ///< Per scene luxel.
    std::vector<std::uint32_t> sub_first;  ///< Per scene luxel: its 16 entries of `sub`, or kNoAoSub.
    std::vector<float> sub;              ///< V per sub-point; negative where not traced.
};
inline constexpr std::uint32_t kNoAoSub = 0xFFFFFFFFu;

/// The field. -ao low: `cell_v` (a sample its own cell's, a scene luxel its cell's, a footprint luxel the mean of its sub-samples' cells), no points.
/// -ao high (`cell_v` empty): stage A gives every sample its own point's V and every luxel their mean; stage B
/// (`support`) gives a traced luxel its sub-points' mean, which its samples then take. (-ao dirt has no field:
/// its factor is per luxel, after the fit.)
[[nodiscard]] AoField ao_field(const scene::SampleScene& sample_scene, const CascadeLayout& layout, std::span<const float> cell_v,
                               std::span<const AoPoint> samples, std::span<const float> sample_v, std::span<const AoPoint> support,
                               std::span<const float> support_v);

/// The composition with ambient occlusion (the CPU twin of ao_compose.comp): (direct + indirect * f) + ambient * v.
[[nodiscard]] math::Vec3 compose_with_ao(const math::Vec3& direct, const math::Vec3& indirect, float f, const math::Vec3& ambient,
                                         float v) noexcept;

/// V per sample of a fit layout: a sample at a traced sub-point takes its own, any other its cell luxel's.
[[nodiscard]] std::vector<float> ao_fit_sample_visibility(const AoField& field, const scene::FitSampleLayout& layout);

/// A fit sample's indirect light and ambient with ambient occlusion. `read` is the luxels' AO'd indirect light
/// read at the sample (its stencil, or its footprint sub-sample), `read_f` / `read_v` the same read of the
/// samples' factor F = ao_indirect_factor(strength, V) and of V. Low: read + ambient * read_v (the luxels'
/// values read bilinearly). High: the sample's own V: read * (F(V) / read_f) + ambient * V (read_f 0: read).
[[nodiscard]] math::Vec3 ao_fit_sample(const AoSettings& settings, float v, const math::Vec3& read, float read_f, float read_v,
                                       const math::Vec3& ambient) noexcept;

/// Every fit sample's indirect light and ambient with ambient occlusion (milestone 33 step 3.6, from the Vulkan
/// baker; the AO form of scene::fit_sample_indirect): the same read of `indirect` (the sample's footprint sub-sample
/// with `footprint_indirect`, else its stencil) and of F and V (`field`), then ao_fit_sample with the sample's own V
/// (`sample_v`, ao_fit_sample_visibility). Overwrites every entry of `indirect_of`.
void ao_fit_sample_indirect(const scene::FitSampleLayout& layout, std::span<const math::Vec3> indirect, const AoField& field,
                            const AoSettings& settings, std::span<const float> sample_v, const math::Vec3& ambient,
                            bool footprint_indirect, std::span<math::Vec3> indirect_of);

}  // namespace hlradc::cascade
