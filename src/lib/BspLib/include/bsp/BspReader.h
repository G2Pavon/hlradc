#pragma once

#include <bsp/BspError.h>
#include <bsp/BspFile.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>

namespace hlradc::bsp {

class BspReader {
public:
    /// Parse a complete BSP v30 image. Validates the version, every lump's
    /// bounds and every typed lump's record alignment; never reads out of range.
    [[nodiscard]] static std::expected<BspFile, BspError> read(std::span<const std::uint8_t> bytes);

    /// Read and parse a BSP file from disk.
    [[nodiscard]] static std::expected<BspFile, BspError> read_file(const std::filesystem::path& path);
};

}  // namespace hlradc::bsp
