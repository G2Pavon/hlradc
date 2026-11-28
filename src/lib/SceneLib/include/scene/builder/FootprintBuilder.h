#pragma once

// Scene building, stage 7 (BspSceneBuilder, milestone 10's refactor): BakeScene::footprint_luxels and
// footprint_samples (milestone 10, phase 1c; the representation is scene/Footprint.h's).
//
// Each valid luxel of a classified face is tested at its kFootprintOffsets sub-samples (a rotated
// grid in its chart's step_u / step_v). A sub-sample is OPEN when it passes the luxel rule
// (LuxelValidity: contents, reachability from the polygon) AND is reached from the luxel's own
// trace origin without crossing an occluder. A luxel with 1 to 3 open sub-samples (its footprint is
// cut by geometry) becomes a footprint luxel, the mean of those; with all 4 or none it keeps its
// single centre sample.
//
// Clear footprints (milestone 11, phase 2.3): the rays of a luxel's sub-samples (from the luxel's
// trace origin, and for a sub-sample outside the polygon from its closest polygon point) all run
// between points 1 unit off the plane. When no occluder triangle meets the box of those points in
// the face's frame (chart tangent, normal x tangent, normal), inflated by kClearFootprintMargin
// (bvh::any_triangle_in_box with a bvh::SkewBox), none of the rays can hit, so they
// are not traced: each sub-sample is open exactly when its contents are free. The result is the
// one the rays would give, except where a ray lies IN a triangle's plane away from the triangle:
// there bvh::intersect_triangle divides rounding noise by rounding noise (determinant ~1e-8 of the
// triangle's scale, above the absolute kDetEpsilon) and may report a phantom hit, which a clear
// footprint no longer sees (user decision, milestone 11 phase 2.3: sc_space2, 4 of 1.42M
// sub-samples, a reachability ray from a polygon vertex shared with a neighbouring triangle; no
// lightmap byte changed on the 25 baseline maps).

#include <scene/Footprint.h>
#include <scene/LuxelSample.h>
#include <scene/ChartFrame.h>
#include <scene/SceneFace.h>
#include <scene/builder/FacePolygons.h>
#include <scene/builder/LuxelValidity.h>

#include <bsp/BspError.h>
#include <bsp/BspFile.h>
#include <bvh/BvhTypes.h>

#include <array>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

namespace hlradc::scene::builder {

/// The inflation of the box of a footprint's ray end points before asking whether an occluder
/// meets it (world units): far above the float error of bvh::intersect_triangle at map
/// coordinates (barycentric slack 1e-6 of an edge, single-precision products), far below the 1-unit
/// offset that keeps a face's own plane out of the box.
inline constexpr float kClearFootprintMargin = 0.125f;

/// The open sub-samples of one luxel, in kFootprintOffsets order (LuxelSample::sub_sample =
/// k + 1 for offset k).
struct OpenSubSamples {
    std::array<LuxelSample, kFootprintOffsets.size()> samples{};
    std::uint32_t count{0};
};

/// The open sub-samples of `luxel`, a luxel of the face `polygon` in `chart`: rules 1 and 2 of the
/// luxel validity, and for a valid luxel also reached from its trace origin.
[[nodiscard]] std::expected<OpenSubSamples, bsp::BspError> open_sub_samples(const SolidSpace& space, const bvh::Bvh& tree,
                                                                            const PlanarPolygon& polygon,
                                                                            const ChartFrame& chart,
                                                                            const LuxelSample& luxel);

struct Footprints {
    std::vector<FootprintLuxel> luxels;      ///< BakeScene::footprint_luxels, by ascending luxel.
    std::vector<LuxelSample> samples;        ///< BakeScene::footprint_samples.
};

/// The footprints of every face that has a lightmap, a polygon in `polygons` (lightmapped_polygons)
/// and a chart in `charts`: a valid luxel whose footprint is cut (1 to 3 open sub-samples), and an
/// invalid luxel whose footprint reaches into its face (1 to 4 open; M14 fix: BspSceneBuilder marks
/// it LuxelSample::valued_by_footprint).
[[nodiscard]] std::expected<Footprints, bsp::BspError> build_footprints(const SolidSpace& space, const bvh::Bvh& tree,
                                                                        std::span<const PlanarPolygon> polygons,
                                                                        std::span<const SceneFace> faces,
                                                                        std::span<const ChartFrame> charts,
                                                                        std::span<const LuxelSample> luxels,
                                                                        unsigned threads = 0);

}  // namespace hlradc::scene::builder
