#pragma once

#include <bsp/BspError.h>
#include <bsp/BspFile.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <vector>

namespace hlradc::bsp {

class BspWriter {
public:
    /// Serialize to a BSP v30 image (layout described on BspFile).
    [[nodiscard]] static std::expected<std::vector<std::uint8_t>, BspError> serialize(const BspFile& bsp);

    /// Serialize and write to `path`, replacing any existing file in ONE step: the image is written to
    /// `<path>.part` beside it and renamed over it, so a failed or interrupted write leaves an existing
    /// file (which may be the map that was read) untouched. A target that exists and is not a regular
    /// file (a device) is written through directly.
    [[nodiscard]] static std::expected<void, BspError> write_file(const BspFile& bsp,
                                                                  const std::filesystem::path& path);
};

}  // namespace hlradc::bsp
