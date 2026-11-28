#pragma once

// Binary structures of the GoldSrc BSP v30 format, transcribed from
// the Half-Life SDK's common/bspfile.h. Every record is trivially copyable with natural
// (padding-free) layout, verified by the static_asserts below, so lumps are
// read and written by plain memcpy. The format is little-endian.

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace hlradc::bsp {

static_assert(std::endian::native == std::endian::little,
              "BSP lumps are copied verbatim and require a little-endian host");

inline constexpr std::int32_t kBspVersion = 30;
inline constexpr std::size_t kLumpCount = 15;
inline constexpr std::size_t kMaxMapHulls = 4;
inline constexpr std::size_t kMaxFaceStyles = 4;  ///< Lightstyle slots per face (bspfile.h's MAXLIGHTMAPS).

/// Lump indices, matching LUMP_* in bspfile.h.
enum class LumpId : std::uint32_t {
    Entities = 0,
    Planes = 1,
    Textures = 2,
    Vertices = 3,
    Visibility = 4,
    Nodes = 5,
    TexInfo = 6,
    Faces = 7,
    Lighting = 8,  ///< LUMP_LIGHTING: raw contiguous RGB888.
    ClipNodes = 9,
    Leafs = 10,
    MarkSurfaces = 11,
    Edges = 12,
    SurfEdges = 13,
    Models = 14,
};

[[nodiscard]] constexpr std::size_t index_of(LumpId id) noexcept { return static_cast<std::size_t>(id); }

struct LumpEntry {
    std::int32_t offset{0};
    std::int32_t length{0};
    [[nodiscard]] friend constexpr bool operator==(const LumpEntry&, const LumpEntry&) noexcept = default;
};

struct Header {
    std::int32_t version{kBspVersion};
    std::array<LumpEntry, kLumpCount> lumps{};
};

struct DPlane {
    float normal[3]{};
    float dist{0.0f};
    std::int32_t type{0};  ///< PLANE_X..PLANE_ANYZ
    [[nodiscard]] friend constexpr bool operator==(const DPlane&, const DPlane&) noexcept = default;
};

struct DVertex {
    float point[3]{};
    [[nodiscard]] friend constexpr bool operator==(const DVertex&, const DVertex&) noexcept = default;
};

struct DEdge {
    std::uint16_t v[2]{};  ///< Vertex numbers; edge 0 is never used.
    [[nodiscard]] friend constexpr bool operator==(const DEdge&, const DEdge&) noexcept = default;
};

/// texinfo_t::flags bit: sky/special surface, no lightmap.
inline constexpr std::int32_t kTexSpecial = 1;

struct TexInfo {
    float vecs[2][4]{};  ///< [s/t][x, y, z, offset]
    std::int32_t miptex{0};
    std::int32_t flags{0};
    [[nodiscard]] friend constexpr bool operator==(const TexInfo&, const TexInfo&) noexcept = default;
};

struct DFace {
    std::int16_t planenum{0};
    std::int16_t side{0};  ///< Non-zero: face lies on the back of its plane.
    std::int32_t firstedge{0};
    std::int16_t numedges{0};
    std::int16_t texinfo{0};
    std::uint8_t styles[kMaxFaceStyles]{255, 255, 255, 255};  ///< 255 = unused slot.
    std::int32_t lightofs{-1};  ///< Byte offset into LUMP_LIGHTING; -1 = unlit.
    [[nodiscard]] friend constexpr bool operator==(const DFace&, const DFace&) noexcept = default;
};

struct DNode {
    std::int32_t planenum{0};
    std::int16_t children[2]{};
    std::int16_t mins[3]{};
    std::int16_t maxs[3]{};
    std::uint16_t firstface{0};
    std::uint16_t numfaces{0};
    [[nodiscard]] friend constexpr bool operator==(const DNode&, const DNode&) noexcept = default;
};

struct DClipNode {
    std::int32_t planenum{0};
    std::int16_t children[2]{};
    [[nodiscard]] friend constexpr bool operator==(const DClipNode&, const DClipNode&) noexcept = default;
};

struct DLeaf {
    std::int32_t contents{0};
    std::int32_t visofs{-1};
    std::int16_t mins[3]{};
    std::int16_t maxs[3]{};
    std::uint16_t firstmarksurface{0};
    std::uint16_t nummarksurfaces{0};
    std::uint8_t ambient_level[4]{};
    [[nodiscard]] friend constexpr bool operator==(const DLeaf&, const DLeaf&) noexcept = default;
};

struct DModel {
    float mins[3]{};
    float maxs[3]{};
    float origin[3]{};
    std::int32_t headnode[kMaxMapHulls]{};
    std::int32_t visleafs{0};
    std::int32_t firstface{0};
    std::int32_t numfaces{0};
    [[nodiscard]] friend constexpr bool operator==(const DModel&, const DModel&) noexcept = default;
};

// ---- Layout verification against bspfile.h -------------------------------
static_assert(sizeof(LumpEntry) == 8);
static_assert(sizeof(Header) == 124);
static_assert(sizeof(DPlane) == 20);
static_assert(sizeof(DVertex) == 12);
static_assert(sizeof(DEdge) == 4);
static_assert(sizeof(TexInfo) == 40);
static_assert(sizeof(DFace) == 20);
static_assert(offsetof(DFace, firstedge) == 4);
static_assert(offsetof(DFace, styles) == 12);
static_assert(offsetof(DFace, lightofs) == 16);
static_assert(sizeof(DNode) == 24);
static_assert(sizeof(DClipNode) == 8);
static_assert(sizeof(DLeaf) == 28);
static_assert(sizeof(DModel) == 64);

static_assert(std::is_trivially_copyable_v<Header>);
static_assert(std::is_trivially_copyable_v<DPlane>);
static_assert(std::is_trivially_copyable_v<DVertex>);
static_assert(std::is_trivially_copyable_v<DEdge>);
static_assert(std::is_trivially_copyable_v<TexInfo>);
static_assert(std::is_trivially_copyable_v<DFace>);
static_assert(std::is_trivially_copyable_v<DNode>);
static_assert(std::is_trivially_copyable_v<DClipNode>);
static_assert(std::is_trivially_copyable_v<DLeaf>);
static_assert(std::is_trivially_copyable_v<DModel>);

}  // namespace hlradc::bsp
