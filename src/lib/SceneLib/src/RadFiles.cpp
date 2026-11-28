#include <scene/RadFiles.h>

#include <fstream>
#include <sstream>
#include <system_error>

namespace hlradc::scene {
namespace {

std::string path_utf8(const std::filesystem::path& path) {
    const std::u8string u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

}  // namespace

RadFiles load_rad_files(const std::filesystem::path& input) {
    RadFiles rad;
    const std::filesystem::path dir = input.parent_path();
    std::filesystem::path map_rad = input.stem();
    map_rad += ".rad";
    const std::filesystem::path candidates[] = {dir / map_rad, dir / "lights.rad"};
    for (const std::filesystem::path& path : candidates) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec)) continue;
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            rad.warnings.push_back(path_utf8(path) + ": cannot be read, ignored");
            continue;
        }
        std::ostringstream text;
        text << in.rdbuf();
        rad.texlights.merge_under(TexlightTable::parse_rad(text.str(), path_utf8(path.filename()), rad.warnings));
    }
    return rad;
}

}  // namespace hlradc::scene
