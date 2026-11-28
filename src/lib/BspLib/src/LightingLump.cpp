#include <bsp/LightingLump.h>

#include <bsp/FaceLuxelGeometry.h>

#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace hlradc::bsp {
namespace {

std::unexpected<BspError> invalid(std::string message) {
    return std::unexpected(BspError{BspErrorCode::InvalidLightmap, std::move(message)});
}

std::string face_label(std::uint32_t face_index) { return "face " + std::to_string(face_index); }

}  // namespace

std::expected<LightingLump, BspError> make_lighting_lump(const BspFile& bsp, std::span<const FaceLightmap> lightmaps,
                                                         std::size_t max_bytes, std::int32_t max_rect_steps) {
    const FaceLuxelGeometry reconstructor(bsp, max_rect_steps);
    // Existing values are never trusted: every face starts without a lightmap.
    std::vector<FaceLighting> faces(bsp.faces.size());
    std::vector<std::uint8_t> lump;
    bool have_previous = false;
    std::uint32_t previous_face = 0;

    for (const FaceLightmap& lm : lightmaps) {
        const std::uint32_t fi = lm.face_index;
        if (have_previous && fi <= previous_face) {
            return invalid(face_label(fi) + ": lightmaps must be strictly ascending by face index (after face " +
                           std::to_string(previous_face) + ")");
        }
        have_previous = true;
        previous_face = fi;

        const auto lit = reconstructor.can_have_lightmap(fi);
        if (!lit) return std::unexpected(lit.error());
        if (!*lit) return invalid(face_label(fi) + " is TEX_SPECIAL and cannot have a lightmap");

        if (lm.layer_count == 0 || lm.layer_count > kMaxFaceStyles) {
            return invalid(face_label(fi) + ": " + std::to_string(lm.layer_count) + " layers, expected 1.." +
                           std::to_string(kMaxFaceStyles));
        }

        const auto grid = reconstructor.rect(fi);
        if (!grid) return std::unexpected(grid.error());
        const std::size_t luxels = grid->luxel_count();

        FaceLighting& face = faces[fi];
        for (std::uint32_t k = 0; k < lm.layer_count; ++k) {
            const LightmapLayer& layer = lm.layers[k];
            if (layer.style == kUnusedStyle) {
                return invalid(face_label(fi) + ": style 255 is the unused-slot marker");
            }
            for (std::uint32_t j = 0; j < k; ++j) {
                if (lm.layers[j].style == layer.style) {
                    return invalid(face_label(fi) + ": duplicate lightstyle " + std::to_string(layer.style));
                }
            }
            if (layer.luxels.size() != luxels) {
                return invalid(face_label(fi) + ": layer " + std::to_string(k) + " has " +
                               std::to_string(layer.luxels.size()) + " luxels, the face has " +
                               std::to_string(luxels) + " luxels");
            }
            face.styles[k] = layer.style;
        }

        const std::size_t bytes = luxels * sizeof(Rgb8) * lm.layer_count;
        if (lump.size() + bytes > max_bytes) {
            return std::unexpected(BspError{
                BspErrorCode::LightingLumpExceedsLimit,
                "LUMP_LIGHTING would reach " + std::to_string(lump.size() + bytes) + " bytes at " + face_label(fi) +
                    ", over the limit of " + std::to_string(max_bytes) + " (MAX_MAP_LIGHTING)"});
        }
        face.lightofs = static_cast<std::int32_t>(lump.size());
        for (std::uint32_t k = 0; k < lm.layer_count; ++k) {
            const auto colors = lm.layers[k].luxels;
            const std::size_t at = lump.size();
            lump.resize(at + colors.size() * sizeof(Rgb8));
            if (!colors.empty()) std::memcpy(lump.data() + at, colors.data(), colors.size() * sizeof(Rgb8));
        }
    }

    return LightingLump{std::move(lump), std::move(faces)};
}

std::expected<void, BspError> apply_lighting_lump(BspFile& bsp, LightingLump lump) {
    if (lump.faces.size() != bsp.faces.size()) {
        return std::unexpected(BspError{BspErrorCode::InvalidParameter, "the lighting lump has " + std::to_string(lump.faces.size()) +
                                                                            " faces for the BSP's " + std::to_string(bsp.faces.size())});
    }
    for (std::size_t f = 0; f < bsp.faces.size(); ++f) {
        bsp.faces[f].lightofs = lump.faces[f].lightofs;
        for (std::size_t k = 0; k < kMaxFaceStyles; ++k) bsp.faces[f].styles[k] = lump.faces[f].styles[k];
    }
    bsp.lighting = std::move(lump.bytes);
    bsp.lump_padding[index_of(LumpId::Lighting)] = {};  // the lump changed size: drop stale padding bytes
    return {};
}

std::expected<void, BspError> write_lighting_lump(BspFile& bsp, std::span<const FaceLightmap> lightmaps,
                                                 std::size_t max_bytes, std::int32_t max_rect_steps) {
    auto made = make_lighting_lump(bsp, lightmaps, max_bytes, max_rect_steps);
    if (!made) return std::unexpected(std::move(made.error()));
    return apply_lighting_lump(bsp, std::move(*made));
}

std::expected<std::span<const std::uint8_t>, LayerReadError> face_light_layer(const BspFile& bsp, std::uint32_t face, std::uint8_t style,
                                                                       std::int32_t max_rect_steps) {
    if (face >= bsp.faces.size()) return std::unexpected(LayerReadError::NoRect);
    const DFace& f = bsp.faces[face];
    if (f.lightofs < 0) return std::unexpected(LayerReadError::NoLayer);
    const auto grid = FaceLuxelGeometry(bsp, max_rect_steps).rect(face);
    if (!grid) return std::unexpected(LayerReadError::NoRect);
    return style_layer_bytes(bsp.lighting, f.lightofs, f.styles, grid->luxel_count(), style);
}

}  // namespace hlradc::bsp
