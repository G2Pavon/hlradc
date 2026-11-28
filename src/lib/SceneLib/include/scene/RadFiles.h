#pragma once

// The compiler's texture-light files (milestone 22 step 5.5; read by src/app/main.cpp's run, milestone 43): `<map>.rad`
// and `lights.rad` beside a map, read into a TexlightTable. With src/RadFiles.cpp, SceneLib's named file
// reading (the tier lint's file-I/O files, beside the pipeline's path-taking entry points).

#include <scene/Texlights.h>

#include <filesystem>
#include <string>
#include <vector>

namespace hlradc::scene {

/// What load_rad_files read: the texture lights and the warnings of their files.
struct RadFiles {
    TexlightTable texlights;
    std::vector<std::string> warnings;
};

/// The texture lights of `<input stem>.rad` (first) and `lights.rad` beside `input`; files that
/// do not exist are skipped, unreadable ones and bad lines produce warnings.
[[nodiscard]] RadFiles load_rad_files(const std::filesystem::path& input);

}  // namespace hlradc::scene
