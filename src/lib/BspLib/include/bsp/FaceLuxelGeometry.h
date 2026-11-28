#pragma once

#include <bsp/BspError.h>
#include <bsp/BspFile.h>
#include <bsp/LightmapLattice.h>

#include <math/vec.h>

#include <cstdint>
#include <expected>
#include <span>
#include <vector>

namespace hlradc::bsp {

/// Texture-space distance between neighboring luxels (1 luxel per 16 texels).
inline constexpr float kLuxelSize = 16.0f;

/// Largest `ceil(max/16) - floor(min/16)` the format allows: the steps from a luxel rectangle's first
/// luxel to its last along a side (the side minus one; lightmaps are at most 18x18 luxels); larger
/// faces are rejected as BadSurfaceExtents.
inline constexpr std::int32_t kMaxLuxelRectSteps = 17;

/// A limit far beyond the format's, for OFFLINE audit copies only (milestone 17's high-density
/// reference bakes, made by a development tool): a BSP lit with it is not playable (the engine
/// rejects such faces as "Bad surface extents"). Never used by the CLI.
inline constexpr std::int32_t kAuditMaxLuxelRectSteps = 4096;

/// A face's lightmap rectangle in luxel space.
struct LuxelRect {
    std::int32_t min_s{0};   ///< floor(min_s_texels / 16): luxel-grid origin along s.
    std::int32_t min_t{0};
    std::int32_t width{0};   ///< Luxels along s (>= 1).
    std::int32_t height{0};  ///< Luxels along t (>= 1).
    [[nodiscard]] friend constexpr bool operator==(const LuxelRect&, const LuxelRect&) noexcept = default;
};

/// Luxel rectangle covering texture-space bounds [min_st, max_st] (in texels).
///
/// The grid origin is `floor(min/16)` and the last luxel is `ceil(max/16)`, so
/// width = ceil(max/16) - floor(min/16) + 1, computed with std::floor/std::ceil
/// (never integer truncation, which breaks for negative coordinates). This is
/// the extent rule of both the Valve compiler (CalcFaceExtents) and the engine,
/// so the resulting size always matches the lightmap bytes the engine reads.
[[nodiscard]] LuxelRect compute_luxel_rect(math::Vec2 min_st, math::Vec2 max_st) noexcept;

/// Which faces get a lightmap, as chosen by a higher layer (e.g. brush entities that are never
/// drawn): empty = every face that can have one (FaceLuxelGeometry::can_have_lightmap); else one
/// entry per face, and a face gets a lightmap only where its entry is non-zero AND can_have_lightmap
/// holds (a mask never gives a TEX_SPECIAL face a lightmap).
using LightmapFaceMask = std::span<const std::uint8_t>;

/// Lightmap grid of one face plus the frame needed to place its luxels.
struct FaceLuxelRect {
    std::uint32_t face_index{0};
    LuxelRect rect{};
    math::Vec3 normal{0.0f, 0.0f, 1.0f};  ///< Unit normal facing the lit side (flipped when side != 0).

    [[nodiscard]] constexpr std::uint32_t luxel_count() const noexcept {
        return static_cast<std::uint32_t>(rect.width) * static_cast<std::uint32_t>(rect.height);
    }
};

/// Every lightmapped face with its luxel positions, face after face.
struct MapLuxelRects {
    std::vector<FaceLuxelRect> rects;
    /// `rects[k]` owns `rects[k].luxel_count()` consecutive positions, in the
    /// order of LUMP_LIGHTING: row-major with s (width) varying fastest.
    std::vector<math::Vec3> positions;
};

/// The luxel geometry of a BSP's faces: each face's luxel rectangle, lattice and world-space luxel
/// positions, from raw BSP geometry.
///
/// Luxel (i, j) of a face samples texture coordinates
///     s = (min_s + i) * 16,  t = (min_t + j) * 16
/// which is where the engine's lightmap texel centers land. The matching
/// point on the face plane is found by inverting the affine map
///     s = S.p + S0,  t = T.p + T0,  n.p = d
/// Positions are exact points on the face plane, never nudged or clamped, even
/// when they fall slightly outside the face polygon. Pushing them off the
/// surface before tracing is the consumer's job.
///
/// All indices are bounds-checked; malformed geometry yields an error, never UB.
/// The referenced BspFile must outlive the reconstructor.
class FaceLuxelGeometry {
public:
    /// `max_rect_steps`: the extent limit (kMaxLuxelRectSteps, the format's; kAuditMaxLuxelRectSteps only for
    /// offline audit copies).
    explicit FaceLuxelGeometry(const BspFile& bsp, std::int32_t max_rect_steps = kMaxLuxelRectSteps) noexcept
        : bsp_(&bsp), max_rect_steps_(max_rect_steps) {}

    /// False for faces the format gives no lightmap (TEX_SPECIAL surfaces such as sky).
    [[nodiscard]] std::expected<bool, BspError> can_have_lightmap(std::uint32_t face_index) const;

    /// can_have_lightmap(face_index) and `mask` allows it. Fails like can_have_lightmap, and with
    /// InvalidParameter on a mask whose size is neither 0 nor the face count.
    [[nodiscard]] std::expected<bool, BspError> is_lightmapped(std::uint32_t face_index, LightmapFaceMask mask) const;

    /// Luxel rectangle and orientation of a face.
    [[nodiscard]] std::expected<FaceLuxelRect, BspError> rect(std::uint32_t face_index) const;

    /// World-space position of every luxel of one face (grid.luxel_count()
    /// entries, row-major with s fastest).
    [[nodiscard]] std::expected<std::vector<math::Vec3>, BspError> positions(std::uint32_t face_index) const;

    /// The face's luxel lattice (world <-> lattice maps, lit-side normal). Fails exactly when
    /// positions() fails (bad references, degenerate texture axes, extents over the format
    /// limit), so it is meant for lightmapped faces; use face_normal() for the others.
    [[nodiscard]] std::expected<LightmapLattice, BspError> lattice(std::uint32_t face_index) const;

    /// Grids and positions of every lightmapped face (is_lightmapped with `mask`), in face order.
    [[nodiscard]] std::expected<MapLuxelRects, BspError> extract(LightmapFaceMask mask = {}) const;

private:
    const BspFile* bsp_;
    std::int32_t max_rect_steps_;
};

}  // namespace hlradc::bsp
