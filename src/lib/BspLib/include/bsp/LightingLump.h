#pragma once

#include <bsp/BspError.h>
#include <bsp/BspFile.h>
#include <bsp/LightmapEncoding.h>
#include <bsp/FaceLuxelGeometry.h>

#include <array>
#include <cstdint>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>
#include <vector>

namespace hlradc::bsp {

/// The largest LUMP_LIGHTING (in bytes) the writers produce unless told otherwise: VHLT's
/// DEFAULT_MAX_MAP_LIGHTDATA (its `-lightdata` option), 48 MiB. bspfile.h's MAX_MAP_LIGHTING
/// (kLegacyLightingLumpLimit, 2 MiB) is the 1998 constant: GoldSrc engines since the Steam release
/// (Half-Life, Counter-Strike, BHL, Sven Co-op) allocate the lump dynamically, and shipped CS
/// maps carry 2.9-6.3 MB lumps (milestone 11, decision Q5).
inline constexpr std::size_t kDefaultLightingLumpLimit = 0x3000000;  // 48 MiB
static_assert(kDefaultLightingLumpLimit == 50'331'648);
/// MAX_MAP_LIGHTING of the 1998 bspfile.h (2 MiB), for callers that target that limit.
inline constexpr std::size_t kLegacyLightingLumpLimit = 0x200000;
static_assert(kLegacyLightingLumpLimit == 2'097'152);
static_assert(kDefaultLightingLumpLimit < static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
              "lightofs is an int32; the limit keeps every offset representable");

/// dface_t::lightofs of a face without a lightmap (0xFFFFFFFF as a uint32).
inline constexpr std::int32_t kNoLightmap = -1;
/// dface_t::styles value of an unused slot; styles are 255-terminated.
inline constexpr std::uint8_t kUnusedStyle = 255;

/// One lightstyle's luxels for a face: grid.luxel_count() colors, row-major with
/// s (width) varying fastest, exactly the order of FaceLuxelGeometry.
struct LightmapLayer {
    std::uint8_t style{0};  ///< Lightstyle id (0 = the always-on "normal" style).
    std::span<const Rgb8> luxels;
};

/// The lightmap of one face: 1..4 layers, stored back to back (style slot k
/// starts at lightofs + k * luxel_count * 3).
struct FaceLightmap {
    std::uint32_t face_index{0};
    std::array<LightmapLayer, kMaxFaceStyles> layers{};
    std::uint32_t layer_count{0};

    /// A face with a single style layer (style 0 by default: what a static bake produces).
    [[nodiscard]] static FaceLightmap single(std::uint32_t face_index, std::span<const Rgb8> luxels,
                                             std::uint8_t style = 0) {
        FaceLightmap f;
        f.face_index = face_index;
        f.layers[0] = {style, luxels};
        f.layer_count = 1;
        return f;
    }
};

/// Rebuilds LUMP_LIGHTING and the lighting fields of every face.
///
/// Allocation follows the Valve/VHLT rule: lightmapped faces in ascending face
/// order, each at the current end of the lump, taking
/// `luxel_count * 3 * layer_count` bytes. The lump is the plain concatenation:
/// no gutters, no padding, no gaps, so its size is exactly the sum of the
/// allocations and offsets are strictly increasing.
///
///  * Listed faces get `styles = {layer styles..., 255...}` and their offset.
///  * Every other face (sky/TEX_SPECIAL surfaces, or faces you chose not to
///    light) gets `styles = {255,255,255,255}` and `lightofs = -1`. Existing
///    values are never trusted: fresh compiler output carries zeros there.
///
/// `lightmaps` must be strictly ascending by face_index, name only faces that
/// have a lightmap (not TEX_SPECIAL), carry 1..4 layers with distinct styles
/// other than 255, and provide exactly the face's luxel count of luxels per
/// layer. If the lump would exceed `max_bytes` (at most kDefaultLightingLumpLimit by default) the call
/// fails with LightingLumpExceedsLimit instead of producing a map the engine rejects.
/// On any error `bsp` is left untouched.
/// `max_rect_steps` is the extent limit (FaceLuxelGeometry). make_lighting_lump, then apply_lighting_lump.
[[nodiscard]] std::expected<void, BspError> write_lighting_lump(BspFile& bsp, std::span<const FaceLightmap> lightmaps,
                                                               std::size_t max_bytes = kDefaultLightingLumpLimit,
                                                               std::int32_t max_rect_steps = kMaxLuxelRectSteps);

/// A face's lighting fields in a lighting lump: its offset and its 255-terminated styles.
struct FaceLighting {
    std::int32_t lightofs{kNoLightmap};
    std::array<std::uint8_t, kMaxFaceStyles> styles{kUnusedStyle, kUnusedStyle, kUnusedStyle, kUnusedStyle};
    [[nodiscard]] friend constexpr bool operator==(const FaceLighting&, const FaceLighting&) noexcept = default;
};

/// LUMP_LIGHTING and every face's lighting fields (milestone 41 step 1): made from lightmaps, not yet in a BSP.
struct LightingLump {
    std::vector<std::uint8_t> bytes;
    std::vector<FaceLighting> faces;  ///< One per BSP face, in face order.
};

/// write_lighting_lump's lump as a value: the same rules and errors, `bsp` only read.
[[nodiscard]] std::expected<LightingLump, BspError> make_lighting_lump(const BspFile& bsp, std::span<const FaceLightmap> lightmaps,
                                                                      std::size_t max_bytes = kDefaultLightingLumpLimit,
                                                                      std::int32_t max_rect_steps = kMaxLuxelRectSteps);

/// `lump` into `bsp`: LUMP_LIGHTING, every face's lightofs and styles, the lump's stale padding dropped. `lump` must be
/// make_lighting_lump's of this BSP (one entry per face; InvalidParameter otherwise, `bsp` untouched).
[[nodiscard]] std::expected<void, BspError> apply_lighting_lump(BspFile& bsp, LightingLump lump);

/// Why a face's style layer cannot be read (style_layer_bytes, face_light_layer).
enum class LayerReadError : std::uint8_t {
    NoLayer,      ///< The face has no lightmap (lightofs < 0) or no layer of that style: it shows black.
    OutsideLump,  ///< The layer would leave LUMP_LIGHTING (or the face has no luxels): a malformed file.
    NoRect,       ///< face_light_layer only: the face's luxel rectangle cannot be computed (FaceLuxelGeometry).
};

/// The bytes of style `style`'s layer of a face, read the way the engine does (milestone 33 step 6.3: the one reader of
/// a written lightmap): slot k of its 255-terminated `styles` holds `luxel_count * 3` bytes (RGB, the
/// grid's order) at `lightofs + k * luxel_count * 3` in `lighting`.
/// Inline: cheap enough to call per luxel.
[[nodiscard]] inline std::expected<std::span<const std::uint8_t>, LayerReadError> style_layer_bytes(std::span<const std::uint8_t> lighting, std::int32_t lightofs,
                                                                        std::span<const std::uint8_t> styles, std::size_t luxel_count,
                                                                        std::uint8_t style) noexcept {
    std::size_t slot = styles.size();
    for (std::size_t k = 0; k < styles.size() && styles[k] != kUnusedStyle; ++k) {
        if (styles[k] == style) {
            slot = k;
            break;
        }
    }
    if (lightofs < 0 || slot == styles.size()) return std::unexpected(LayerReadError::NoLayer);
    const std::size_t layer_bytes = luxel_count * 3;
    const std::size_t first = static_cast<std::size_t>(lightofs) + slot * layer_bytes;
    if (luxel_count == 0 || first > lighting.size() || lighting.size() - first < layer_bytes) return std::unexpected(LayerReadError::OutsideLump);
    return lighting.subspan(first, layer_bytes);
}

/// style_layer_bytes for face `face` of `bsp`: its own lightofs, styles and luxel count (its grid at `max_rect_steps`).
[[nodiscard]] std::expected<std::span<const std::uint8_t>, LayerReadError> face_light_layer(const BspFile& bsp, std::uint32_t face,
                                                                                       std::uint8_t style,
                                                                                       std::int32_t max_rect_steps = kMaxLuxelRectSteps);

}  // namespace hlradc::bsp
