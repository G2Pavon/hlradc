#include <scene/BspLightingWriter.h>

#include <parallel/ParallelFor.h>

#include <bsp/LightingLump.h>
#include <bsp/FaceLuxelGeometry.h>

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace hlradc::scene {
namespace {

std::unexpected<bsp::BspError> mismatch(std::string message) {
    return std::unexpected(bsp::BspError{bsp::BspErrorCode::InvalidLightmap, std::move(message)});
}

/// A lightmapped face's luxels in the scene: `count` of them from `first`.
struct Slice {
    std::uint32_t face_index{0};
    std::size_t first{0};
    std::size_t count{0};
};

using EncodedLayer = BspLightingWriter::EncodedLayer;

/// The layers' contract: style 0 first, no style 255, no style twice, every layer one value per scene luxel.
std::expected<void, bsp::BspError> check_layers(const BakeScene& scene, std::span<const std::uint8_t> styles,
                                                std::span<const std::size_t> sizes) {
    if (styles.empty() || styles[0] != 0) {
        return std::unexpected(bsp::BspError{bsp::BspErrorCode::InvalidParameter, "the first layer must be style 0"});
    }
    for (std::size_t k = 0; k < styles.size(); ++k) {
        if (styles[k] == bsp::kUnusedStyle) {
            return std::unexpected(bsp::BspError{bsp::BspErrorCode::InvalidParameter, "layer " + std::to_string(k) +
                                                                                          " has no result or style 255"});
        }
        for (std::size_t j = 0; j < k; ++j) {
            if (styles[j] == styles[k]) {
                return std::unexpected(bsp::BspError{bsp::BspErrorCode::InvalidParameter,
                                                     "style " + std::to_string(styles[k]) + " is given twice"});
            }
        }
        if (sizes[k] != scene.luxels.size()) {
            return mismatch("baker returned " + std::to_string(sizes[k]) + " irradiance values for " +
                            std::to_string(scene.luxels.size()) + " luxels");
        }
    }
    return {};
}

/// The scene's luxels must be its lightmapped faces (SceneFace::has_lightmap: the faces the
/// BSP can light that the scene chose to, see BspSceneBuilder) in face order, each contributing
/// exactly its grid's luxel count (the contract of BspSceneBuilder). Verify it, because the
/// texels are placed purely by position. Every other face gets no lightmap (lightofs -1).
std::expected<std::vector<Slice>, bsp::BspError> verify_layout(const bsp::BspFile& bsp, const BakeScene& scene, std::int32_t max_rect_steps) {
    std::vector<Slice> slices;
    if (scene.faces.size() != bsp.faces.size()) {
        return mismatch("scene has " + std::to_string(scene.faces.size()) + " faces for the BSP's " +
                        std::to_string(bsp.faces.size()) + " faces (scene does not match this BSP)");
    }
    const bsp::FaceLuxelGeometry reconstructor(bsp, max_rect_steps);
    std::size_t cursor = 0;
    for (std::uint32_t f = 0; f < bsp.faces.size(); ++f) {
        const SceneFace& surface = scene.faces[f];
        if (!surface.has_lightmap()) continue;
        const auto lit = reconstructor.can_have_lightmap(f);
        if (!lit) return std::unexpected(lit.error());
        if (!*lit) return mismatch("face " + std::to_string(f) + " has luxels in the scene but cannot have a lightmap");
        const auto grid = reconstructor.rect(f);
        if (!grid) return std::unexpected(grid.error());

        const std::size_t count = grid->luxel_count();
        if (static_cast<std::size_t>(surface.width) * static_cast<std::size_t>(surface.height) != count ||
            surface.first_luxel != cursor) {
            return mismatch("face " + std::to_string(f) + ": the scene's luxel rectangle (" + std::to_string(surface.width) +
                            " x " + std::to_string(surface.height) + " at " + std::to_string(surface.first_luxel) +
                            ") is not its grid's " + std::to_string(count) + " luxels at " + std::to_string(cursor));
        }
        if (cursor + count > scene.luxels.size()) {
            return mismatch("scene has too few luxels: face " + std::to_string(f) + " needs " + std::to_string(count) +
                            " more after " + std::to_string(cursor));
        }
        for (std::size_t i = 0; i < count; ++i) {
            if (scene.luxels[cursor + i].face_index != f) {
                return mismatch("luxel " + std::to_string(cursor + i) + " belongs to face " +
                                std::to_string(scene.luxels[cursor + i].face_index) + ", expected face " +
                                std::to_string(f) + " (scene does not match this BSP)");
            }
        }
        slices.push_back({f, cursor, count});
        cursor += count;
    }
    if (cursor != scene.luxels.size()) {
        return mismatch("scene has " + std::to_string(scene.luxels.size() - cursor) +
                        " luxels beyond its lightmapped faces");
    }
    return slices;
}

/// One layer, encoded. One luxel, one byte triple: blocks of luxels write their own slots, so the bytes are the same for
/// every thread count (the encoder is a pure function; M13 step 1: 681 ms of stalkfire's export was this loop on one
/// thread).
std::vector<bsp::Rgb8> encode_layer(std::span<const math::Vec3> values, const bsp::LightmapEncoder& encoder) {
    std::vector<bsp::Rgb8> made(values.size());
    constexpr std::size_t kEncodeBlock = 8192;
    parallel::parallel_for((values.size() + kEncodeBlock - 1) / kEncodeBlock, 0, [&](std::size_t block) {
        const std::size_t end = std::min(values.size(), (block + 1) * kEncodeBlock);
        for (std::size_t i = block * kEncodeBlock; i < end; ++i) made[i] = encoder.encode(values[i]);
    });
    return made;
}

/// Each lit face's lightmap from the layers' texels (style 0 on every lit face, a further style only where it lights a
/// byte, up to kMaxFaceStyles), made into a lighting lump, with the faces that dropped a style.
std::expected<BspLightingWriter::LayeredLump, bsp::BspError> lump_layers(const bsp::BspFile& bsp, std::span<const Slice> slices,
                                                                          std::span<const EncodedLayer> layers, std::size_t max_lighting_bytes,
                                                                          std::int32_t max_rect_steps) {
    std::size_t dropped = 0;
    std::vector<bsp::FaceLightmap> lightmaps;
    lightmaps.reserve(slices.size());
    for (const Slice& s : slices) {
        bsp::FaceLightmap f = bsp::FaceLightmap::single(
            s.face_index, std::span<const bsp::Rgb8>(layers[0].texels.data() + s.first, s.count));
        bool dropped_here = false;
        for (std::size_t k = 1; k < layers.size(); ++k) {
            const std::span<const bsp::Rgb8> t(layers[k].texels.data() + s.first, s.count);
            const bool lit = std::ranges::any_of(t, [](const bsp::Rgb8& c) { return c.r != 0 || c.g != 0 || c.b != 0; });
            if (!lit) continue;
            if (f.layer_count == bsp::kMaxFaceStyles) {
                dropped_here = true;
                continue;
            }
            f.layers[f.layer_count++] = {layers[k].style, t};
        }
        dropped += dropped_here ? 1u : 0u;
        lightmaps.push_back(f);
    }
    auto lump = bsp::make_lighting_lump(bsp, lightmaps, max_lighting_bytes, max_rect_steps);
    if (!lump) return std::unexpected(std::move(lump.error()));
    return BspLightingWriter::LayeredLump{std::move(*lump), dropped};
}

}  // namespace

std::expected<std::vector<BspLightingWriter::EncodedLayer>, bsp::BspError> BspLightingWriter::encode_lightmaps(
    const BakeScene& scene, std::span<const StyleResult> layers, const bsp::LightmapEncoding& encoding) {
    const auto encoder = bsp::LightmapEncoder::create(encoding);
    if (!encoder) return std::unexpected(encoder.error());
    for (std::size_t k = 0; k < layers.size(); ++k) {
        if (layers[k].result == nullptr) {
            return std::unexpected(bsp::BspError{bsp::BspErrorCode::InvalidParameter, "layer " + std::to_string(k) + " has no result or style 255"});
        }
    }
    std::vector<std::uint8_t> styles;
    std::vector<std::size_t> sizes;
    for (const StyleResult& layer : layers) {
        styles.push_back(layer.style);
        sizes.push_back(layer.result->irradiance.size());
    }
    if (auto valid = check_layers(scene, styles, sizes); !valid) return std::unexpected(valid.error());
    std::vector<EncodedLayer> encoded;
    encoded.reserve(layers.size());
    for (const StyleResult& layer : layers) encoded.push_back({layer.style, encode_layer(layer.result->irradiance, *encoder)});
    // Entity `_minlight` (VHLT FinalLightFace): floor style 0 to at least `face.minlight` per channel before encoding,
    // and only keep the portion of any additional style that rises above that floor.
    for (const SceneFace& face : scene.faces) {
        if (!(face.minlight > 0.0f) || !face.has_lightmap()) continue;
        const std::size_t count = static_cast<std::size_t>(face.width) * static_cast<std::size_t>(face.height);
        const float m = face.minlight;
        const std::span<const math::Vec3> base = layers[0].result->irradiance;
        for (std::size_t k = 0; k < count && face.first_luxel + k < base.size(); ++k) {
            const std::size_t idx = face.first_luxel + k;
            const math::Vec3 l0{std::max(0.0f, base[idx].x), std::max(0.0f, base[idx].y), std::max(0.0f, base[idx].z)};
            const math::Vec3 f0{std::max(l0.x, m), std::max(l0.y, m), std::max(l0.z, m)};
            encoded[0].texels[idx] = encoder->encode(f0);
            for (std::size_t s = 1; s < layers.size(); ++s) {
                const math::Vec3& raw = layers[s].result->irradiance[idx];
                const math::Vec3 lk{std::max(0.0f, raw.x), std::max(0.0f, raw.y), std::max(0.0f, raw.z)};
                const math::Vec3 excess{std::max(l0.x + lk.x, m) - f0.x,
                                        std::max(l0.y + lk.y, m) - f0.y,
                                        std::max(l0.z + lk.z, m) - f0.z};
                encoded[s].texels[idx] = encoder->encode(excess);
            }
        }
    }
    return encoded;
}

std::expected<BspLightingWriter::LayeredLump, bsp::BspError> BspLightingWriter::make_lighting_lump(
    const bsp::BspFile& bsp, const BakeScene& scene, std::span<const EncodedLayer> layers, std::size_t max_lighting_bytes,
    std::int32_t max_rect_steps) {
    std::vector<std::uint8_t> styles;
    std::vector<std::size_t> sizes;
    for (const EncodedLayer& layer : layers) {
        styles.push_back(layer.style);
        sizes.push_back(layer.texels.size());
    }
    if (auto valid = check_layers(scene, styles, sizes); !valid) return std::unexpected(valid.error());
    // One style, 3 bytes per luxel: refuse early, before any grid work, when the lump cannot fit the limit.
    if (scene.luxels.size() * sizeof(bsp::Rgb8) > max_lighting_bytes) {
        return std::unexpected(bsp::BspError{
            bsp::BspErrorCode::LightingLumpExceedsLimit,
            std::to_string(scene.luxels.size()) + " luxels need " +
                std::to_string(scene.luxels.size() * sizeof(bsp::Rgb8)) + " bytes of LUMP_LIGHTING, over the limit of " +
                std::to_string(max_lighting_bytes) + " (MAX_MAP_LIGHTING)"});
    }
    const auto slices = verify_layout(bsp, scene, max_rect_steps);
    if (!slices) return std::unexpected(slices.error());
    return lump_layers(bsp, *slices, layers, max_lighting_bytes, max_rect_steps);
}

std::expected<std::size_t, bsp::BspError> BspLightingWriter::write_lightmaps(bsp::BspFile& bsp, const BakeScene& scene,
                                                                             std::span<const EncodedLayer> layers,
                                                                             std::size_t max_lighting_bytes, std::int32_t max_rect_steps) {
    auto made = make_lighting_lump(bsp, scene, layers, max_lighting_bytes, max_rect_steps);
    if (!made) return std::unexpected(std::move(made.error()));
    if (auto applied = bsp::apply_lighting_lump(bsp, std::move(made->lump)); !applied) return std::unexpected(std::move(applied.error()));
    return made->dropped_faces;
}

std::expected<std::size_t, bsp::BspError> BspLightingWriter::write_styles(bsp::BspFile& bsp, const BakeScene& scene,
                                                                          std::span<const StyleResult> layers,
                                                                          const bsp::LightmapEncoding& encoding,
                                                                          std::size_t max_lighting_bytes,
                                                                          std::int32_t max_rect_steps) {
    auto encoded = encode_lightmaps(scene, layers, encoding);
    if (!encoded) return std::unexpected(encoded.error());
    return write_lightmaps(bsp, scene, *encoded, max_lighting_bytes, max_rect_steps);
}

std::expected<void, bsp::BspError> BspLightingWriter::write(bsp::BspFile& bsp, const BakeScene& scene,
                                                            const BakeResult& result,
                                                            const bsp::LightmapEncoding& encoding,
                                                            std::size_t max_lighting_bytes, std::int32_t max_rect_steps) {
    const StyleResult layer{0, &result};
    auto written = write_styles(bsp, scene, std::span<const StyleResult>(&layer, 1), encoding, max_lighting_bytes, max_rect_steps);
    if (!written) return std::unexpected(written.error());
    return {};
}

}  // namespace hlradc::scene
