#pragma once

#include <bsp/BspError.h>
#include <bsp/BspFile.h>
#include <bsp/LightingLump.h>
#include <bsp/LightmapEncoding.h>

#include <scene/BakeScene.h>
#include <scene/BakeResult.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

namespace hlradc::scene {

/// Writes a baker's result back into a BSP: encodes the linear HDR irradiance
/// to GoldSrc RGB888 and rebuilds LUMP_LIGHTING plus every face's lightofs and
/// styles (see bsp::write_lighting_lump for the exact allocation rule).
///
/// `scene` must be the BakeScene that BspSceneBuilder produced for this same
/// `bsp`, and `result` the baker's output for it (`result.irradiance[i]` belongs
/// to `scene.luxels[i]`). This is verified: `scene.faces` has one entry per
/// BSP face, and the luxels are exactly the faces whose surface has a luxel
/// rectangle (SceneFace::has_lightmap), face by face, each a face the BSP can
/// light, with its grid's count; otherwise the call fails with InvalidLightmap.
/// Faces the scene does not light (TEX_SPECIAL, brush entities and tool faces
/// BspSceneBuilder excludes) get no lightmap. write() writes one style layer (style 0, the
/// single layer of a static bake) on each lit face; write_styles() several. A result that would not fit `max_lighting_bytes` (bsp::kDefaultLightingLumpLimit, VHLT's 48 MiB,
/// by default) fails with LightingLumpExceedsLimit. `max_rect_steps` is the face extent limit
/// (bsp::kMaxLuxelRectSteps, the format's; bsp::kAuditMaxLuxelRectSteps only for offline audit copies).
/// On any error `bsp` is left untouched.
class BspLightingWriter {
public:
    [[nodiscard]] static std::expected<void, bsp::BspError> write(bsp::BspFile& bsp, const BakeScene& scene,
                                                                  const BakeResult& result,
                                                                  const bsp::LightmapEncoding& encoding,
                                                                  std::size_t max_lighting_bytes = bsp::kDefaultLightingLumpLimit,
                                                                  std::int32_t max_rect_steps = bsp::kMaxLuxelRectSteps);

    /// One lightstyle's bake for write_styles.
    struct StyleResult {
        std::uint8_t style{0};
        const BakeResult* result{nullptr};
    };

    /// Writes several lightstyles (milestone 8E). `layers[0]` must be style 0 and is written on every
    /// lit face; each further layer (distinct styles, in the given order) is added to a face only
    /// where it lights at least one byte, up to GoldSrc's 4 styles per face. Returns the number of
    /// faces that had to drop a style for lack of a slot (the reference compiler warns likewise).
    /// The other rules and errors are those of write().
    [[nodiscard]] static std::expected<std::size_t, bsp::BspError> write_styles(
        bsp::BspFile& bsp, const BakeScene& scene, std::span<const StyleResult> layers,
        const bsp::LightmapEncoding& encoding, std::size_t max_lighting_bytes = bsp::kDefaultLightingLumpLimit,
        std::int32_t max_rect_steps = bsp::kMaxLuxelRectSteps);

    // write_styles in its two stages (milestone 39 step 3.2, A8): the encoding, then the lump.

    /// One lightstyle's layer encoded: its style and one byte triple per scene luxel, in the scene's order.
    struct EncodedLayer {
        std::uint8_t style{0};
        std::vector<bsp::Rgb8> texels;
    };

    /// Every layer through the output curve, quantize_rgb8(tonemap(L)) per channel (bsp::LightmapEncoder), in the given
    /// order; the same bytes for every thread count. The layers' contract is write_styles' (style 0 first, distinct
    /// styles, none 255, one value per scene luxel); an invalid curve fails with InvalidParameter.
    [[nodiscard]] static std::expected<std::vector<EncodedLayer>, bsp::BspError> encode_lightmaps(
        const BakeScene& scene, std::span<const StyleResult> layers, const bsp::LightmapEncoding& encoding);

    /// The encoded layers into `bsp`: the layout verified against it, each lit face's style slots chosen (style 0
    /// everywhere, a further style where it lights a byte, up to 4), LUMP_LIGHTING and every face's lightofs and
    /// styles rebuilt. Returns the faces that dropped a style; on any error `bsp` is left untouched.
    [[nodiscard]] static std::expected<std::size_t, bsp::BspError> write_lightmaps(
        bsp::BspFile& bsp, const BakeScene& scene, std::span<const EncodedLayer> layers,
        std::size_t max_lighting_bytes = bsp::kDefaultLightingLumpLimit, std::int32_t max_rect_steps = bsp::kMaxLuxelRectSteps);

    /// write_lightmaps' lump as a value (milestone 41 step 1): the faces that dropped a style beside it.
    struct LayeredLump {
        bsp::LightingLump lump;
        std::size_t dropped_faces{0};
    };

    /// write_lightmaps without the write: the same checks and errors, `bsp` only read; bsp::apply_lighting_lump puts
    /// the lump into it.
    [[nodiscard]] static std::expected<LayeredLump, bsp::BspError> make_lighting_lump(
        const bsp::BspFile& bsp, const BakeScene& scene, std::span<const EncodedLayer> layers,
        std::size_t max_lighting_bytes = bsp::kDefaultLightingLumpLimit, std::int32_t max_rect_steps = bsp::kMaxLuxelRectSteps);
};

}  // namespace hlradc::scene
