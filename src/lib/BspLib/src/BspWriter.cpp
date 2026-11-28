#include <bsp/BspWriter.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <system_error>

namespace hlradc::bsp {
namespace {

std::unexpected<BspError> fail(BspErrorCode code, std::string message) {
    return std::unexpected(BspError{code, std::move(message)});
}

std::string path_utf8(const std::filesystem::path& path) {
    const std::u8string u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

template <class T>
std::span<const std::byte> as_bytes_of(const std::vector<T>& v) {
    return std::as_bytes(std::span<const T>(v));
}

std::span<const std::byte> lump_data(const BspFile& bsp, LumpId id) {
    switch (id) {
        case LumpId::Entities:
            return std::as_bytes(std::span<const char>(bsp.entities.data(), bsp.entities.size()));
        case LumpId::Planes: return as_bytes_of(bsp.planes);
        case LumpId::Textures: return as_bytes_of(bsp.textures);
        case LumpId::Vertices: return as_bytes_of(bsp.vertices);
        case LumpId::Visibility: return as_bytes_of(bsp.visibility);
        case LumpId::Nodes: return as_bytes_of(bsp.nodes);
        case LumpId::TexInfo: return as_bytes_of(bsp.texinfo);
        case LumpId::Faces: return as_bytes_of(bsp.faces);
        case LumpId::Lighting: return as_bytes_of(bsp.lighting);
        case LumpId::ClipNodes: return as_bytes_of(bsp.clipnodes);
        case LumpId::Leafs: return as_bytes_of(bsp.leafs);
        case LumpId::MarkSurfaces: return as_bytes_of(bsp.mark_surfaces);
        case LumpId::Edges: return as_bytes_of(bsp.edges);
        case LumpId::SurfEdges: return as_bytes_of(bsp.surf_edges);
        case LumpId::Models: return as_bytes_of(bsp.models);
    }
    return {};
}

constexpr std::uint64_t align4(std::uint64_t n) { return (n + 3u) & ~std::uint64_t{3}; }

}  // namespace

std::expected<std::vector<std::uint8_t>, BspError> BspWriter::serialize(const BspFile& bsp) {
    // lump_order must list every lump exactly once.
    std::array<bool, kLumpCount> seen{};
    for (const LumpId id : bsp.lump_order) {
        const std::size_t i = index_of(id);
        if (i >= kLumpCount || seen[i]) {
            return fail(BspErrorCode::InvalidLumpOrder, "lump_order is not a permutation of the 15 lumps");
        }
        seen[i] = true;
    }

    // Lay out lumps back to back, each padded to 4 bytes.
    Header header;
    header.version = bsp.version;
    std::uint64_t pos = sizeof(Header);
    for (const LumpId id : bsp.lump_order) {
        const std::size_t len = lump_data(bsp, id).size();
        pos = align4(pos);
        if (pos + len > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
            return fail(BspErrorCode::LumpTooLarge, "serialized BSP would exceed 2 GiB");
        }
        header.lumps[index_of(id)] = {static_cast<std::int32_t>(pos), static_cast<std::int32_t>(len)};
        pos += len;
    }
    const std::uint64_t total = align4(pos);
    if (total > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        return fail(BspErrorCode::LumpTooLarge, "serialized BSP would exceed 2 GiB");
    }

    std::vector<std::uint8_t> out(static_cast<std::size_t>(total), 0);  // zero-filled: padding is zero
    std::memcpy(out.data(), &header, sizeof(Header));
    for (const LumpId id : bsp.lump_order) {
        const auto data = lump_data(bsp, id);
        const LumpEntry& e = header.lumps[index_of(id)];
        if (!data.empty()) {
            std::memcpy(out.data() + e.offset, data.data(), data.size());
            const std::size_t pad = (4 - data.size() % 4) % 4;
            std::memcpy(out.data() + e.offset + data.size(), bsp.lump_padding[index_of(id)].data(), pad);
        }
    }
    return out;
}

std::expected<void, BspError> BspWriter::write_file(const BspFile& bsp, const std::filesystem::path& path) {
    auto image = serialize(bsp);
    if (!image) {
        return std::unexpected(std::move(image.error()));
    }
    // Never truncate the target: the output may be the input (the only copy of the map). The image goes
    // to a sibling file that replaces the target in one step, so a failed or interrupted write leaves
    // the target as it was.
    std::error_code probe;
    const std::filesystem::file_status target = std::filesystem::status(path, probe);
    if (std::filesystem::exists(target) && !std::filesystem::is_regular_file(target)) {
        // A device or pipe (/dev/null, /dev/stdout) cannot be replaced: write through it.
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(image->data()), static_cast<std::streamsize>(image->size()));
        out.flush();
        if (!out) return fail(BspErrorCode::IoError, "cannot write '" + path_utf8(path) + "'");
        return {};
    }
    std::filesystem::path partial = path;
    partial += ".part";
    {
        std::ofstream out(partial, std::ios::binary | std::ios::trunc);
        if (!out) {
            return fail(BspErrorCode::IoError, "cannot open '" + path_utf8(partial) + "' for writing");
        }
        out.write(reinterpret_cast<const char*>(image->data()), static_cast<std::streamsize>(image->size()));
        out.flush();
        if (!out) {
            out.close();
            std::error_code ignored;
            std::filesystem::remove(partial, ignored);
            return fail(BspErrorCode::IoError, "short write to '" + path_utf8(partial) + "'");
        }
    }
    std::error_code moved;
    std::filesystem::rename(partial, path, moved);
    if (moved) {
        std::error_code ignored;
        std::filesystem::remove(partial, ignored);
        return fail(BspErrorCode::IoError, "cannot replace '" + path_utf8(path) + "': " + moved.message());
    }
    return {};
}

}  // namespace hlradc::bsp
