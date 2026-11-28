#pragma once

#include <cascade/CascadeLayout.h>

#include <bvh/BvhTypes.h>
#include <math/ray.h>
#include <scene/BakeScene.h>
#include <scene/SampleScene.h>

#include <math/vec.h>

#include <cstdint>
#include <span>
#include <vector>

namespace hlradc::cascade {

// CPU reference of the surface radiance cascades (plan sections 7 and 8): the twin the GPU
// kernels are checked against, plus an independent dense quadrature for accuracy studies.
// Straightforward loops over the flat layout; meant for small scenes and tests, not for speed.
//
// Units are linear units (scene/LightUnits.h). "Source irradiance" E_src is one value per luxel:
// the incident irradiance a hit surface reflects (direct + previous bounces, never its own
// emission). The gather carries reflected light and the sky only: texture lights are direct light
// (next-event estimation, scene/EmitterSampling.h), part of E_direct and so of every E_src.

/// What a ray sees: the scene, its BVH (built from scene.occluders) and the current source
/// irradiance per luxel. Views only; the caller keeps everything alive.
struct TraceInputs {
    const scene::BakeScene& scene;
    const bvh::Bvh& bvh;
    std::span<const math::Vec3> source_irradiance;   ///< Per luxel.
    /// Shade the cascade's hits through shading records (cascade/ShadingRecord.h; milestone 25 C2), as the baker
    /// does with BakeSettings::shading_records (on by default there). Off by default HERE on purpose (milestone
    /// 33 decision Q3): the twin's reference is the exact bilinear read, and tests opt in to compare the records.
    /// dense_gather (the truth) never does.
    bool shading_records{false};
};

/// Irradiance at `point` on lightmapped face `face`: bilinear interpolation of its own luxels
/// (never across faces), with lattice coordinates clamped to its luxel rectangle.
[[nodiscard]] math::Vec3 sample_lightmap(const scene::BakeScene& scene, std::span<const math::Vec3> source_irradiance,
                                         std::uint32_t face, const math::Vec3& point) noexcept;

/// Radiance leaving the hit point of triangle `occluder` back toward a ray travelling along
/// `direction`: albedo / pi * E_src on the front side of a face; zero (an opaque black) on
/// its back side, which only a ray starting inside a solid can see. Faces without a lightmap
/// reflect nothing; unknown faces are black.
[[nodiscard]] math::Vec3 hit_radiance(const TraceInputs& in, std::uint32_t occluder, const math::Vec3& point,
                                      const math::Vec3& direction) noexcept;

/// What one probe bin sees over one interval: J (radiance gathered) and beta (the fraction of its
/// sub-rays that cross the whole interval unblocked).
struct TracedSegment {
    math::Vec3 radiance{};
    float transmittance{0.0f};
};

/// The interval of bin `bin` of probe `probe` at `level` that continues into upper link `link`
/// (0..3, an existing ProbeLevel::upper entry). It is traced as the SEGMENT
///     from  origin(probe) + c(parent of bin) * begin      (origin(probe) on level 0)
///     to    origin(upper[link]) + c(bin) * end
/// where c(.) is a bin-centre direction and origins are probe positions pushed kNormalOffsetEpsilon
/// along the chart normal. Every child of `bin` on the upper level starts its own segment exactly
/// where this one ends, so each merged path is a continuous polyline from the luxel to infinity
/// and no wall can hide between two levels' intervals: the "bilinear fix" of Osborne & Sannikov
/// (2024), with siblings sharing their start point so that pre-averaging stays exact. The two
/// probes share the chart plane, so the segment always leaves the surface.
///
/// The segment is traced as the unnormalised ray (start, end - start) over t in [0, 1].
///
/// On the chart's top level there is no upper probe: `link` is ignored and the m x m sub-rays of the
/// bin run from the same start point to infinity; a miss there carries the sky radiance.
/// The ray trace_interval casts for (level, probe, bin, link) and, on a chart's top level, sub-ray
/// `sub` (ignored below the top level): an unnormalised segment over t in [0, 1] below the top
/// level, a ray to t = +infinity on it. Exposed so tests can re-trace exactly what a kernel traced.
struct SegmentRay {
    math::Ray ray;
    float front_only_zone{0.0f};  ///< ChartIntervals::level0_front_only_zone on level 0, else 0 (front_only_zone).
    float t_max{1.0f};
    bool top{false};
};
[[nodiscard]] SegmentRay interval_ray(const scene::BakeScene& scene, const CascadeLayout& layout, std::uint32_t level,
                                       std::uint32_t probe, std::uint32_t bin, std::uint32_t link, std::uint32_t sub);

[[nodiscard]] TracedSegment trace_interval(const TraceInputs& in, const CascadeLayout& layout, std::uint32_t level,
                                            std::uint32_t probe, std::uint32_t bin, std::uint32_t link);

/// A hybrid corner probe (CascadeParams::corner_hybrid, milestone 21; a level-0 cell of
/// CascadeLayout::corner_kind below its chart's top level): near-field sub-ray `sub` of bin `bin`, sub-ray
/// sub % m^2 of jittered copy sub / m^2 (pattern (corner_pattern + copy) mod K), a unit ray from the
/// cell over t in [0, t0] with the world front-only zone.
[[nodiscard]] SegmentRay corner_near_ray(const scene::BakeScene& scene, const CascadeLayout& layout, std::uint32_t probe,
                                          std::uint32_t bin, std::uint32_t sub);

/// A hybrid corner probe's near field over bin `bin`: J = the hit radiance of its m^2 x copies near rays
/// and beta = the number that escape, each summed in ray order, times 1 / m^2 then 1 / copies.
/// trace_interval of the cell for link k is then J + L_k * beta (transmittance 0) when the plain
/// level-0 segment of link k hits with radiance L_k, else J with transmittance beta.
[[nodiscard]] TracedSegment corner_near_field(const TraceInputs& in, const CascadeLayout& layout, std::uint32_t probe,
                                               std::uint32_t bin);

/// Values one probe of `level` outputs when merged: bins_at(level) / 4 pre-averaged values on
/// levels >= 1, one irradiance on level 0.
[[nodiscard]] std::size_t merge_outputs_per_probe(std::uint32_t level) noexcept;

/// Merges probes [probe_first, probe_first + probe_count) of `level` (plan section 8.1): for each
/// output, the cosine-share-weighted sum of its 4 child bins in child order (levels >= 1), or the
/// projected-solid-angle-weighted sum of the 16 bins in bin order (level 0: the cell's irradiance),
/// each bin being sum_k w_k (J_k + beta_k * upper[q_k * bins + b]) in link order (J alone on the
/// chart's top level). `upper` is the FULL output of level + 1 (merge_outputs_per_probe(level + 1)
/// per level-(n + 1) probe, i.e. bins_at(level) values); it is not read for top-level probes.
/// Entry i * merge_outputs_per_probe(level) + j belongs to probe probe_first + i. The GPU kernel
/// evaluates the same sums in the same order.
[[nodiscard]] std::vector<math::Vec3> merge_level(const TraceInputs& in, const CascadeLayout& layout,
                                                  std::uint32_t level, std::span<const math::Vec3> upper,
                                                  std::uint32_t probe_first, std::uint32_t probe_count);

/// One cascade solve: the indirect irradiance each luxel receives from the sky and the light
/// reflected from E_src (plan section 8.1, with the bilinear fix):
///     I_n(p, b) = sum_k w_k * (J_nk(p, b) + beta_nk(p, b) * sum_c share_c * I_{n+1}(q_k, c))
/// over the 4 children c of b, with share_c their part of b's projected solid angle (cosine_share),
/// below the top level, I_top = J_top, and E(cell) = sum_b W_b I_0(cell, b). Index-aligned with
/// scene.luxels; luxels that share a cell get identical values.
[[nodiscard]] std::vector<math::Vec3> cpu_gather(const TraceInputs& in, const CascadeLayout& layout);

/// `bounces` Jacobi iterations (plan section 8.2): E_src^0 = direct, E_ind^k = gather(E_src^{k-1}),
/// E_src^k = direct + E_ind^k, over the samples of `sample_scene` (scene::make_sample_scene; `layout`
/// built from sample_scene.scene, `direct_irradiance` index-aligned with sample_scene.scene.luxels). Returns
/// E_ind^bounces (zero for 0 bounces), not reconstructed. Every E_src is reconstructed
/// (scene::reconstruct_luxels: footprint means, edge consensus, dilation of invalid luxels) before
/// it is gathered from, as VkBaker does.
[[nodiscard]] std::vector<math::Vec3> cpu_bake(const scene::SampleScene& sample_scene, const bvh::Bvh& bvh,
                                                      const CascadeLayout& layout,
                                                      std::span<const math::Vec3> direct_irradiance,
                                                      std::uint32_t bounces, bool shading_records = false);

/// A stratified hemisphere for dense quadrature: the centres of a phi_bins x z_bins equal-area
/// (phi, z = cos theta) grid, row by row (z outer, phi inner), each with its exact projected solid
/// angle as weight (they sum to pi). Shared by dense_gather and the GPU dense gather kernel.
struct StratifiedDirection {
    math::Vec3 local;  ///< Chart-local unit direction.
    float weight;      ///< Projected solid angle of its cell.
};
[[nodiscard]] std::vector<StratifiedDirection> stratified_hemisphere(std::uint32_t phi_bins, std::uint32_t z_bins);

/// Independent dense quadrature of the same gather for selected luxels: full-length rays (no
/// cascades) through the centres of a phi_bins x z_bins equal-area hemisphere grid, weighted by
/// their exact projected solid angle. Converges to the true one-bounce integral as the grid grows.
[[nodiscard]] std::vector<math::Vec3> dense_gather(const TraceInputs& in, std::span<const std::uint32_t> luxels,
                                                         std::uint32_t phi_bins, std::uint32_t z_bins);

}  // namespace hlradc::cascade
