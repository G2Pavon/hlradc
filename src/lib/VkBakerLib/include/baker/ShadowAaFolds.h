#pragma once

// The fold buffers of the anti-aliasing pass (shadow anti-aliasing, milestone 16 phase 2b; baker/kernels/
// ShadowAaKernel.h): the fold selection of scene/ShadowAa.h (which fold piece a luxel's box continues
// across, and shadow_aa_point, the CPU twin of the kernel's point placement) packed as shadow_aa.comp
// reads it, and the footprint luxels' packing. Pure CPU.

#include <scene/ShadowAa.h>
#include <scene/BakeScene.h>

#include <bvh/BvhTypes.h>

#include <math/vec.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hlradc::baker {

// The selection and the CPU twin are scene policy (scene/ShadowAa.h); the baker packs them.
using scene::ShadowAaFold;
using scene::ShadowAaFoldSelection;
using scene::ShadowAaPoint;
using scene::shadow_aa_chart;
using scene::shadow_aa_point;
using scene::kShadowAaFoldMinPast;
using scene::kShadowAaFoldReach;
using scene::kNoShadowAaFold;
using scene::select_shadow_aa_folds;


/// One fold piece, as shadow_aa.comp reads it (std430, 80 bytes).
struct alignas(16) GpuShadowAaFold {
    math::Vec3 start{};
    float span{0.0f};       ///< Its length along `direction`.
    math::Vec3 direction{};  ///< Unit, along the edge.
    float reserved0{0.0f};
    math::Vec3 outward{};    ///< Unit, in the face's plane, out of the face.
    float reserved1{0.0f};
    math::Vec3 inward{};     ///< Unit, in the neighbour's plane, into the neighbour.
    float reserved2{0.0f};
    math::Vec3 normal{};     ///< The neighbour's normal.
    float reserved3{0.0f};
};
static_assert(sizeof(GpuShadowAaFold) == 80);


struct PackedShadowAaFolds {
    std::vector<GpuShadowAaFold> folds;
    /// Per luxel (the first `luxel_count` of the scene): an index into `folds`, or kNoShadowAaFold.
    std::vector<std::uint32_t> luxel_fold;
};

/// Footprint luxels in the anti-aliasing pass (milestone 16): per scene luxel, its footprint's sub-samples in
/// the sample scene packed as first | count << kShadowAaFootprintCountShift, or kNoShadowAaFootprint. The
/// kink test reads a footprint luxel as the mean of its sub-samples (its final value); an INVALID
/// footprint-sampled luxel (centre in solid, e.g. a wall's bottom row on the ground line) may be
/// flagged: its box is evaluated from its first sub-sample's trace origin (and light sets), its centre
/// value is that mean, and its result is written to its sub-samples too (the reconstruction's resolve
/// recomputes the mean from them afterwards).
inline constexpr std::uint32_t kNoShadowAaFootprint = 0xFFFFFFFFu;
inline constexpr std::uint32_t kShadowAaFootprintCountShift = 29;

[[nodiscard]] constexpr std::uint32_t pack_shadow_aa_footprint(std::uint32_t first, std::uint32_t count) noexcept {
    return first | (count << kShadowAaFootprintCountShift);
}



/// A fold as shadow_aa.comp reads it, and back.
[[nodiscard]] GpuShadowAaFold pack_shadow_aa_fold(const ShadowAaFold& fold) noexcept;
[[nodiscard]] ShadowAaFold unpack_shadow_aa_fold(const GpuShadowAaFold& fold) noexcept;

/// The fold buffers of shadow_aa.comp for `selection`.
[[nodiscard]] PackedShadowAaFolds pack_shadow_aa_folds(const ShadowAaFoldSelection& selection);

/// pack_shadow_aa_folds(select_shadow_aa_folds(scene, luxel_count)).
[[nodiscard]] PackedShadowAaFolds shadow_aa_folds(const scene::BakeScene& scene, std::size_t luxel_count);


/// The same for a packed fold (unpack_shadow_aa_fold).
[[nodiscard]] ShadowAaPoint shadow_aa_point(const bvh::Bvh& tree, const scene::LuxelSample& luxel, const math::Vec3& offset,
                                   const GpuShadowAaFold* fold, const math::Vec3* reach_origin = nullptr);

}  // namespace hlradc::baker
