#pragma once

#include <cstdint>
#include <string>

namespace hlradc::bsp {

enum class BspErrorCode : std::uint8_t {
    IoError,            ///< File could not be opened, read or written.
    TruncatedFile,      ///< Smaller than the 124-byte header.
    BadVersion,         ///< Header version is not 30.
    LumpOutOfBounds,    ///< A lump's [offset, offset+length) leaves the file.
    BadLumpSize,        ///< A typed lump's length is not a multiple of its record size.
    LumpTooLarge,       ///< Serialized file would exceed the 2 GiB int32 offset range.
    InvalidLumpOrder,   ///< BspFile::lump_order is not a permutation of all lumps.
    MalformedEntities,  ///< Entity lump text could not be tokenized.
    InvalidReference,   ///< An index (plane, texinfo, edge, vertex, face) is out of range.
    DegenerateFace,     ///< Face geometry/texture axes cannot define a luxel rectangle.
    BadSurfaceExtents,  ///< Face lightmap larger than the 18x18 luxel format limit.
    InvalidParameter,   ///< A numeric parameter is out of its valid range (e.g. gamma <= 0).
    InvalidLightmap,    ///< Lightmap data is inconsistent with the BSP (wrong texel count, bad face list, ...).
    LightingLumpExceedsLimit,  ///< LUMP_LIGHTING would be larger than the limit (kDefaultLightingLumpLimit, 48 MiB, by default).
};

struct BspError {
    BspErrorCode code{BspErrorCode::IoError};
    std::string message;
};

}  // namespace hlradc::bsp
