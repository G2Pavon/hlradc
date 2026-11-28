#include <bsp/FaceGeometry.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <optional>
#include <string>

namespace hlradc::bsp {
namespace {

std::unexpected<BspError> fail(BspErrorCode code, std::string message) {
    return std::unexpected(BspError{code, std::move(message)});
}

std::string face_label(std::uint32_t face_index) { return "face " + std::to_string(face_index); }

constexpr std::size_t kMiptexNameBytes = 16;

/// Mip level 0 of an embedded miptex: its palette indices and its palette.
struct MiptexPixels {
    std::string_view name;
    const std::uint8_t* pixels;
    std::size_t texels;
    const std::uint8_t* palette;  // palette_size RGB triples
    std::size_t palette_size;
};

std::optional<MiptexPixels> miptex_pixels(const BspFile& bsp, std::int32_t miptex_index) {
    // miptex_t: char name[16]; uint32 width, height; uint32 offsets[4] (from the start of the miptex).
    // Layout after the header: mip 0..3 pixels (1 byte per texel, palette indices), then
    // uint16 palette_size, then palette_size RGB triples.
    const std::vector<std::uint8_t>& lump = bsp.textures;
    const auto name = texture_name(bsp, miptex_index);  // validates the table and the offset
    if (!name) return std::nullopt;

    std::int32_t offset = 0;
    std::memcpy(&offset, lump.data() + sizeof(std::int32_t) * (1 + static_cast<std::size_t>(miptex_index)), sizeof offset);
    constexpr std::size_t kHeaderBytes = 16 + 4 * 6;  // name + width + height + 4 offsets
    const auto base = static_cast<std::size_t>(offset);
    if (base + kHeaderBytes > lump.size()) return std::nullopt;

    std::uint32_t width = 0, height = 0, mip0 = 0, mip3 = 0;
    std::memcpy(&width, lump.data() + base + 16, 4);
    std::memcpy(&height, lump.data() + base + 20, 4);
    std::memcpy(&mip0, lump.data() + base + 24, 4);
    std::memcpy(&mip3, lump.data() + base + 36, 4);
    if (mip0 == 0 || width == 0 || height == 0 || width > 4096 || height > 4096) return std::nullopt;  // not embedded

    const std::size_t texels = static_cast<std::size_t>(width) * height;
    // The palette follows mip 3, which has (w/8) * (h/8) texels.
    const std::size_t palette_at = base + mip3 + (width / 8) * static_cast<std::size_t>(height / 8);
    if (static_cast<std::size_t>(mip0) + base + texels > lump.size() || palette_at + 2 > lump.size()) return std::nullopt;

    std::uint16_t palette_size = 0;
    std::memcpy(&palette_size, lump.data() + palette_at, 2);
    const std::size_t palette_rgb = palette_at + 2;
    if (palette_size == 0 || palette_rgb + static_cast<std::size_t>(palette_size) * 3 > lump.size()) return std::nullopt;
    return MiptexPixels{*name, lump.data() + base + mip0, texels, lump.data() + palette_rgb, palette_size};
}

/// Mean over mip-0 texels of transfer(palette channel / 255), or nullopt (not embedded, or an index
/// outside the palette). `transparent_black`: texels of index 255 in '{' textures count as 0.
template <typename Transfer>
std::optional<math::Vec3> texel_mean(const MiptexPixels& m, bool transparent_black, Transfer transfer) {
    // Histogram the indices, then average through the palette (exact, and cheap for big textures).
    std::vector<std::uint64_t> histogram(256, 0);
    for (std::size_t i = 0; i < m.texels; ++i) ++histogram[m.pixels[i]];
    const bool masked = transparent_black && !m.name.empty() && m.name[0] == '{';
    double sum[3] = {0.0, 0.0, 0.0};
    for (std::size_t index = 0; index < 256; ++index) {
        if (histogram[index] == 0) continue;
        if (index >= m.palette_size) return std::nullopt;  // an index outside the palette: malformed
        if (masked && index == 255) continue;
        for (std::size_t c = 0; c < 3; ++c) {
            sum[c] += static_cast<double>(histogram[index]) * transfer(static_cast<double>(m.palette[index * 3 + c]) / 255.0);
        }
    }
    const double scale = 1.0 / static_cast<double>(m.texels);
    return math::Vec3{static_cast<float>(sum[0] * scale), static_cast<float>(sum[1] * scale), static_cast<float>(sum[2] * scale)};
}

std::optional<std::int32_t> face_miptex(const BspFile& bsp, std::uint32_t face_index) {
    if (face_index >= bsp.faces.size()) return std::nullopt;
    const std::int16_t ti = bsp.faces[face_index].texinfo;
    if (ti < 0 || static_cast<std::size_t>(ti) >= bsp.texinfo.size()) return std::nullopt;
    return bsp.texinfo[static_cast<std::size_t>(ti)].miptex;
}

}  // namespace

std::expected<std::vector<math::Vec3>, BspError> face_polygon(const BspFile& bsp, std::uint32_t face_index) {
    if (face_index >= bsp.faces.size()) {
        return fail(BspErrorCode::InvalidReference,
                    face_label(face_index) + " is out of range (" + std::to_string(bsp.faces.size()) + " faces)");
    }
    const DFace& face = bsp.faces[face_index];

    if (face.numedges < 3 || face.firstedge < 0 ||
        static_cast<std::size_t>(face.firstedge) + static_cast<std::size_t>(face.numedges) > bsp.surf_edges.size()) {
        return fail(BspErrorCode::InvalidReference,
                    face_label(face_index) + ": surfedge range [" + std::to_string(face.firstedge) + ", +" +
                        std::to_string(face.numedges) + ") invalid");
    }

    std::vector<math::Vec3> polygon;
    polygon.reserve(static_cast<std::size_t>(face.numedges));
    for (std::int32_t k = 0; k < face.numedges; ++k) {
        const std::int32_t se = bsp.surf_edges[static_cast<std::size_t>(face.firstedge + k)];
        // Negative surfedges traverse an edge backwards; edge 0 is never used.
        const std::int64_t edge_index = se >= 0 ? se : -static_cast<std::int64_t>(se);
        if (edge_index >= static_cast<std::int64_t>(bsp.edges.size())) {
            return fail(BspErrorCode::InvalidReference, face_label(face_index) + ": edge index out of range");
        }
        const DEdge& edge = bsp.edges[static_cast<std::size_t>(edge_index)];
        const std::size_t vertex_index = se >= 0 ? edge.v[0] : edge.v[1];
        if (vertex_index >= bsp.vertices.size()) {
            return fail(BspErrorCode::InvalidReference, face_label(face_index) + ": vertex index out of range");
        }
        const float* p = bsp.vertices[vertex_index].point;
        polygon.push_back({p[0], p[1], p[2]});
    }
    return polygon;
}

std::optional<std::string_view> texture_name(const BspFile& bsp, std::int32_t miptex_index) {
    // LUMP_TEXTURES: int32 nummiptex; int32 dataofs[nummiptex]; then miptex_t records
    // whose first 16 bytes are the NUL-padded texture name.
    const std::vector<std::uint8_t>& lump = bsp.textures;
    if (miptex_index < 0 || lump.size() < sizeof(std::int32_t)) return std::nullopt;

    std::int32_t count = 0;
    std::memcpy(&count, lump.data(), sizeof count);
    if (count < 0 || miptex_index >= count) return std::nullopt;

    const std::size_t table_end = sizeof(std::int32_t) * (1 + static_cast<std::size_t>(count));
    if (lump.size() < table_end) return std::nullopt;

    std::int32_t offset = 0;
    std::memcpy(&offset, lump.data() + sizeof(std::int32_t) * (1 + static_cast<std::size_t>(miptex_index)),
                sizeof offset);
    if (offset < 0 || static_cast<std::size_t>(offset) < table_end ||
        static_cast<std::size_t>(offset) + kMiptexNameBytes > lump.size()) {
        return std::nullopt;  // -1 marks a texture that is not embedded
    }

    const char* name = reinterpret_cast<const char*>(lump.data()) + offset;
    const char* end = std::find(name, name + kMiptexNameBytes, '\0');
    return std::string_view(name, static_cast<std::size_t>(end - name));
}

std::optional<math::Vec3> texture_average_color(const BspFile& bsp, std::int32_t miptex_index) {
    const auto m = miptex_pixels(bsp, miptex_index);
    if (!m) return std::nullopt;
    return texel_mean(*m, false, [](double c) { return c; });
}

std::optional<math::Vec3> texture_reflectivity(const BspFile& bsp, std::int32_t miptex_index, float gamma, float scale,
                                               bool srgb_eotf) {
    const auto m = miptex_pixels(bsp, miptex_index);
    if (!m) return std::nullopt;
    const double g = gamma;
    const auto mean = srgb_eotf ? texel_mean(*m, true, [](double c) { return srgb_to_linear(c); })
                                : texel_mean(*m, true, [g](double c) { return std::pow(c, g); });
    if (!mean) return std::nullopt;
    return *mean * scale;
}

std::optional<std::string_view> face_texture_name(const BspFile& bsp, std::uint32_t face_index) {
    const auto miptex = face_miptex(bsp, face_index);
    return miptex ? texture_name(bsp, *miptex) : std::nullopt;
}

std::optional<math::Vec3> face_texture_reflectivity(const BspFile& bsp, std::uint32_t face_index, float gamma, float scale,
                                                    bool srgb_eotf) {
    const auto miptex = face_miptex(bsp, face_index);
    return miptex ? texture_reflectivity(bsp, *miptex, gamma, scale, srgb_eotf) : std::nullopt;
}

std::vector<std::optional<math::Vec3>> texture_reflectivities(const BspFile& bsp, float gamma, float scale, bool srgb_eotf) {
    // The miptex count, accepted only with its whole offset table in the lump (as texture_name
    // requires): beyond that table every texture_reflectivity() call fails, so no entry is lost.
    const std::vector<std::uint8_t>& lump = bsp.textures;
    if (lump.size() < sizeof(std::int32_t)) return {};
    std::int32_t count = 0;
    std::memcpy(&count, lump.data(), sizeof count);
    if (count <= 0 || sizeof(std::int32_t) * (1 + static_cast<std::size_t>(count)) > lump.size()) return {};
    std::vector<std::optional<math::Vec3>> table(static_cast<std::size_t>(count));
    for (std::int32_t k = 0; k < count; ++k) {
        table[static_cast<std::size_t>(k)] = texture_reflectivity(bsp, k, gamma, scale, srgb_eotf);
    }
    return table;
}

std::optional<math::Vec3> face_texture_reflectivity(const BspFile& bsp, std::uint32_t face_index,
                                                    std::span<const std::optional<math::Vec3>> table) {
    const auto miptex = face_miptex(bsp, face_index);
    if (!miptex || *miptex < 0 || static_cast<std::size_t>(*miptex) >= table.size()) return std::nullopt;
    return table[static_cast<std::size_t>(*miptex)];
}

std::expected<bool, BspError> is_sky_face(const BspFile& bsp, std::uint32_t face_index) {
    if (face_index >= bsp.faces.size()) {
        return fail(BspErrorCode::InvalidReference, face_label(face_index) + " is out of range");
    }
    const std::int16_t ti = bsp.faces[face_index].texinfo;
    if (ti < 0 || static_cast<std::size_t>(ti) >= bsp.texinfo.size()) {
        return fail(BspErrorCode::InvalidReference, face_label(face_index) + ": texinfo index out of range");
    }
    const auto name = texture_name(bsp, bsp.texinfo[static_cast<std::size_t>(ti)].miptex);
    if (!name || name->size() < 3) return false;
    return std::ranges::equal(name->substr(0, 3), std::string_view("sky"), [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) == b;
    });
}

std::expected<math::Vec3, BspError> face_normal(const BspFile& bsp, std::uint32_t face_index) {
    if (face_index >= bsp.faces.size()) {
        return fail(BspErrorCode::InvalidReference, face_label(face_index) + " is out of range");
    }
    const DFace& face = bsp.faces[face_index];
    if (face.planenum < 0 || static_cast<std::size_t>(face.planenum) >= bsp.planes.size()) {
        return fail(BspErrorCode::InvalidReference, face_label(face_index) + ": plane index out of range");
    }
    const DPlane& plane = bsp.planes[static_cast<std::size_t>(face.planenum)];
    const math::Vec3 n{plane.normal[0], plane.normal[1], plane.normal[2]};
    return face.side != 0 ? -n : n;
}

}  // namespace hlradc::bsp
