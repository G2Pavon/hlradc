#pragma once

#include <bsp/BspTypes.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace hlradc::bsp {

/// File order of the lumps as written by the Valve compiler tools
/// (WriteBSPFile in bspfile.c). It is the default for newly built files.
inline constexpr std::array<LumpId, kLumpCount> kCompilerLumpOrder{
    LumpId::Planes,    LumpId::Leafs,        LumpId::Vertices, LumpId::Nodes,
    LumpId::TexInfo,   LumpId::Faces,        LumpId::ClipNodes, LumpId::MarkSurfaces,
    LumpId::SurfEdges, LumpId::Edges,        LumpId::Models,   LumpId::Lighting,
    LumpId::Visibility, LumpId::Entities,    LumpId::Textures,
};

/// In-memory BSP v30 file. Lumps the baker interprets are typed; lumps it
/// only carries along (textures, visibility, lighting) stay opaque bytes.
///
/// Serialization layout: header, then the lumps in `lump_order`, each starting
/// at the current position and zero-padded to a 4-byte boundary (exactly what
/// the Valve tools emit). `lump_order` is recovered by the reader so files in
/// that layout round-trip byte-for-byte.
///
/// The Valve tools leave the 0-3 padding bytes after a lump uninitialized, so
/// real maps contain arbitrary values there. They carry no data, but the reader
/// keeps them (`lump_padding`) and the writer re-emits them so an unmodified
/// file is reproduced exactly. Only the first `(4 - length % 4) % 4` bytes of
/// each entry are used; zero an entry when you resize its lump to avoid
/// writing stale bytes.
struct BspFile {
    std::int32_t version{kBspVersion};

    std::string entities;                    ///< LUMP_ENTITIES text, verbatim (incl. trailing NUL).
    std::vector<DPlane> planes;
    std::vector<std::uint8_t> textures;      ///< Opaque miptex lump.
    std::vector<DVertex> vertices;
    std::vector<std::uint8_t> visibility;    ///< Opaque compressed PVS.
    std::vector<DNode> nodes;
    std::vector<TexInfo> texinfo;
    std::vector<DFace> faces;
    std::vector<std::uint8_t> lighting;      ///< LUMP_LIGHTING: contiguous RGB888 triples.
    std::vector<DClipNode> clipnodes;
    std::vector<DLeaf> leafs;
    std::vector<std::uint16_t> mark_surfaces;
    std::vector<DEdge> edges;
    std::vector<std::int32_t> surf_edges;
    std::vector<DModel> models;

    std::array<LumpId, kLumpCount> lump_order{kCompilerLumpOrder};
    std::array<std::array<std::uint8_t, 3>, kLumpCount> lump_padding{};  ///< Indexed by LumpId.

    [[nodiscard]] friend bool operator==(const BspFile&, const BspFile&) = default;
};

}  // namespace hlradc::bsp
