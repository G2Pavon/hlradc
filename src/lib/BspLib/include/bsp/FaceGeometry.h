#pragma once

#include <bsp/BspError.h>
#include <bsp/BspFile.h>

#include <math/vec.h>

#include <cmath>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace hlradc::bsp {

/// Vertices of a face in winding order, walked through surfedges -> edges ->
/// vertices (negative surfedges traverse an edge backwards). Faces are convex.
/// Every index is bounds-checked; a face with fewer than three edges is an error.
[[nodiscard]] std::expected<std::vector<math::Vec3>, BspError> face_polygon(const BspFile& bsp,
                                                                            std::uint32_t face_index);

/// Name of miptex `miptex_index` from LUMP_TEXTURES, a view into `bsp.textures`
/// (valid while the BspFile lives). Nullopt when the index, the lump layout or
/// the name is out of range / malformed.
[[nodiscard]] std::optional<std::string_view> texture_name(const BspFile& bsp, std::int32_t miptex_index);

/// Average colour of miptex `miptex_index` (mip level 0, through its palette), each channel in
/// [0, 1]. Nullopt when the texture is not embedded (it lives in an external WAD) or the lump is
/// malformed. Palette entries are used as authored; no gamma is applied.
[[nodiscard]] std::optional<math::Vec3> texture_average_color(const BspFile& bsp, std::int32_t miptex_index);

/// Exact IEC 61966-2-1 sRGB EOTF: turns a normalized display-referred channel in [0, 1] into linear reflectance.
[[nodiscard]] inline double srgb_to_linear(double c) noexcept {
    return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

/// Texture reflectivity: the mean over mip-0 texels of `scale * transfer(palette / 255)` per channel
/// (before averaging), with transparent texels of '{' textures (index 255) counting as 0. When
/// `srgb_eotf` is false, `transfer(c) = c^gamma` (VHLT `-texreflectgamma`, `-texreflectscale`); when
/// `srgb_eotf` is true, `transfer(c) = srgb_to_linear(c)` (exact IEC 61966-2-1 EOTF). Nullopt as for
/// texture_average_color().
[[nodiscard]] std::optional<math::Vec3> texture_reflectivity(const BspFile& bsp, std::int32_t miptex_index, float gamma,
                                                             float scale, bool srgb_eotf = false);

/// Name of the texture `face_index` uses (a view into `bsp.textures`), or nullopt when the face,
/// its texinfo or the texture entry is invalid.
[[nodiscard]] std::optional<std::string_view> face_texture_name(const BspFile& bsp, std::uint32_t face_index);

/// texture_reflectivity() of the texture `face_index` uses.
[[nodiscard]] std::optional<math::Vec3> face_texture_reflectivity(const BspFile& bsp, std::uint32_t face_index,
                                                                  float gamma, float scale, bool srgb_eotf = false);

/// texture_reflectivity() of every miptex of LUMP_TEXTURES, each computed once (entry k is
/// texture_reflectivity(bsp, k, gamma, scale, srgb_eotf), nullopt where that is). Empty when the lump has no
/// valid miptex table. Faces outnumber textures by ~100x on real maps, and each reflectivity walks
/// every mip-0 texel, so callers that need the reflectivity of many faces read it from this table.
[[nodiscard]] std::vector<std::optional<math::Vec3>> texture_reflectivities(const BspFile& bsp, float gamma,
                                                                            float scale, bool srgb_eotf = false);

/// The entry of `table` (texture_reflectivities() of `bsp`) for the texture `face_index` uses:
/// face_texture_reflectivity(bsp, face_index, gamma, scale) of the table's gamma and scale.
[[nodiscard]] std::optional<math::Vec3> face_texture_reflectivity(const BspFile& bsp, std::uint32_t face_index,
                                                                  std::span<const std::optional<math::Vec3>> table);

/// True if the face's texture is a sky texture: its name starts with "sky"
/// (case-insensitive). This mirrors how the engine sets its runtime
/// SURF_DRAWSKY flag; that flag is not stored in the BSP, and texinfo's
/// TEX_SPECIAL alone also covers liquids, so it is not used here.
[[nodiscard]] std::expected<bool, BspError> is_sky_face(const BspFile& bsp, std::uint32_t face_index);

/// Unit normal of the face's front (visible, lit) side: its plane normal, negated when the face
/// lies on the back of its plane (`side != 0`). Valid for every face, lightmapped or not.
[[nodiscard]] std::expected<math::Vec3, BspError> face_normal(const BspFile& bsp, std::uint32_t face_index);

}  // namespace hlradc::bsp
