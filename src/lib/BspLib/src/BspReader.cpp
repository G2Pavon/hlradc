#include <bsp/BspReader.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <system_error>
#include <vector>

namespace hlradc::bsp {
namespace {

using Bytes = std::span<const std::uint8_t>;

std::string path_utf8(const std::filesystem::path& path) {
    const std::u8string u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

constexpr const char* lump_name(std::size_t i) {
    constexpr const char* names[kLumpCount] = {
        "entities", "planes", "textures", "vertices", "visibility", "nodes", "texinfo", "faces",
        "lighting", "clipnodes", "leafs", "marksurfaces", "edges", "surfedges", "models"};
    return names[i];
}

std::unexpected<BspError> fail(BspErrorCode code, std::string message) {
    return std::unexpected(BspError{code, std::move(message)});
}

/// Copy a lump's bytes into a vector of fixed-size records.
template <class T>
std::expected<void, BspError> load_records(Bytes lump, std::size_t lump_index, std::vector<T>& out) {
    if (lump.size() % sizeof(T) != 0) {
        return fail(BspErrorCode::BadLumpSize,
                    std::string("lump '") + lump_name(lump_index) + "' length " + std::to_string(lump.size()) +
                        " is not a multiple of the record size " + std::to_string(sizeof(T)));
    }
    out.resize(lump.size() / sizeof(T));
    if (!lump.empty()) {
        std::memcpy(out.data(), lump.data(), lump.size());
    }
    return {};
}

}  // namespace

std::expected<BspFile, BspError> BspReader::read(Bytes bytes) {
    if (bytes.size() < sizeof(Header)) {
        return fail(BspErrorCode::TruncatedFile,
                    "file is " + std::to_string(bytes.size()) + " bytes, smaller than the " +
                        std::to_string(sizeof(Header)) + "-byte BSP header");
    }

    Header header;
    std::memcpy(&header, bytes.data(), sizeof(Header));

    if (header.version != kBspVersion) {
        return fail(BspErrorCode::BadVersion,
                    "BSP version is " + std::to_string(header.version) + ", expected " + std::to_string(kBspVersion));
    }

    // Validate every lump before touching its bytes.
    std::array<Bytes, kLumpCount> lump_bytes{};
    for (std::size_t i = 0; i < kLumpCount; ++i) {
        const LumpEntry& e = header.lumps[i];
        if (e.length == 0) {
            continue;  // Empty lumps carry an arbitrary offset; nothing to read.
        }
        const std::int64_t begin = e.offset;
        const std::int64_t end = begin + e.length;
        if (e.length < 0 || begin < static_cast<std::int64_t>(sizeof(Header)) ||
            end > static_cast<std::int64_t>(bytes.size())) {
            return fail(BspErrorCode::LumpOutOfBounds,
                        std::string("lump '") + lump_name(i) + "' [" + std::to_string(e.offset) + ", +" +
                            std::to_string(e.length) + ") lies outside the " + std::to_string(bytes.size()) +
                            "-byte file");
        }
        lump_bytes[i] = bytes.subspan(static_cast<std::size_t>(begin), static_cast<std::size_t>(e.length));
    }

    BspFile bsp;
    bsp.version = header.version;

    const auto lump = [&](LumpId id) { return lump_bytes[index_of(id)]; };
    const auto idx = [](LumpId id) { return index_of(id); };

    {
        const Bytes ent = lump(LumpId::Entities);
        bsp.entities.assign(reinterpret_cast<const char*>(ent.data()), ent.size());
    }
    const auto assign_bytes = [&](LumpId id, std::vector<std::uint8_t>& out) {
        const Bytes b = lump(id);
        out.assign(b.begin(), b.end());
    };
    assign_bytes(LumpId::Textures, bsp.textures);
    assign_bytes(LumpId::Visibility, bsp.visibility);
    assign_bytes(LumpId::Lighting, bsp.lighting);

    const auto load = [&](LumpId id, auto& out) { return load_records(lump(id), idx(id), out); };
    const auto loaded = load(LumpId::Planes, bsp.planes)
        .and_then([&] { return load(LumpId::Vertices, bsp.vertices); })
        .and_then([&] { return load(LumpId::Nodes, bsp.nodes); })
        .and_then([&] { return load(LumpId::TexInfo, bsp.texinfo); })
        .and_then([&] { return load(LumpId::Faces, bsp.faces); })
        .and_then([&] { return load(LumpId::ClipNodes, bsp.clipnodes); })
        .and_then([&] { return load(LumpId::Leafs, bsp.leafs); })
        .and_then([&] { return load(LumpId::MarkSurfaces, bsp.mark_surfaces); })
        .and_then([&] { return load(LumpId::Edges, bsp.edges); })
        .and_then([&] { return load(LumpId::SurfEdges, bsp.surf_edges); })
        .and_then([&] { return load(LumpId::Models, bsp.models); });
    if (!loaded) {
        return std::unexpected(loaded.error());
    }

    // Keep the (possibly non-zero) bytes that pad each lump to a 4-byte boundary.
    for (std::size_t i = 0; i < kLumpCount; ++i) {
        const LumpEntry& e = header.lumps[i];
        if (e.length <= 0) continue;
        const std::size_t end = static_cast<std::size_t>(e.offset) + static_cast<std::size_t>(e.length);
        const std::size_t pad = static_cast<std::size_t>((4 - e.length % 4) % 4);
        for (std::size_t b = 0; b < pad && end + b < bytes.size(); ++b) {
            bsp.lump_padding[i][b] = bytes[end + b];
        }
    }

    // Recover the on-disk lump order so the writer can reproduce the layout.
    // An empty lump sits at the offset of whatever follows it, so empty lumps
    // sort ahead of a non-empty lump at the same offset; remaining ties fall
    // back to the compiler's order.
    std::array<std::size_t, kLumpCount> compiler_rank{};
    for (std::size_t r = 0; r < kLumpCount; ++r) {
        compiler_rank[index_of(kCompilerLumpOrder[r])] = r;
    }
    std::array<std::size_t, kLumpCount> order{};
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::sort(order, [&](std::size_t a, std::size_t b) {
        const LumpEntry& ea = header.lumps[a];
        const LumpEntry& eb = header.lumps[b];
        const bool ne_a = ea.length != 0;
        const bool ne_b = eb.length != 0;
        if (ea.offset != eb.offset) return ea.offset < eb.offset;
        if (ne_a != ne_b) return !ne_a;
        return compiler_rank[a] < compiler_rank[b];
    });
    for (std::size_t i = 0; i < kLumpCount; ++i) {
        bsp.lump_order[i] = static_cast<LumpId>(order[i]);
    }

    return bsp;
}

std::expected<BspFile, BspError> BspReader::read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return fail(BspErrorCode::IoError, "cannot open '" + path_utf8(path) + "' for reading");
    }
    std::error_code ec;
    const std::uintmax_t size = std::filesystem::file_size(path, ec);
    if (ec) {
        return fail(BspErrorCode::IoError, "cannot stat '" + path_utf8(path) + "': " + ec.message());
    }
    if (size > static_cast<std::uintmax_t>(std::numeric_limits<std::int32_t>::max())) {
        return fail(BspErrorCode::LumpTooLarge, "file '" + path_utf8(path) + "' exceeds the 2 GiB BSP v30 limit");
    }
    std::vector<std::uint8_t> buffer(static_cast<std::size_t>(size));
    if (size > 0) {
        in.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(size));
        if (!in) {
            return fail(BspErrorCode::IoError, "short read from '" + path_utf8(path) + "'");
        }
    }
    return read(buffer);
}

}  // namespace hlradc::bsp
