// hlradc: offline lightmap baker for GoldSrc BSP v30 maps using surface Radiance
// Cascades on Vulkan compute. The CLI is intentionally minimal:
//     hlradc [-profile modern_physical | vhlt_emulation]
//            [-sky-brightness <0..2>]
//            [-ao off | low | high | dirt [-ao-strength <0..4>] [-ao-distance <units>] [-ao-gain <g>]]
//            [-edge off | concave | all [-edge-strength <0..4>] [-edge-distance <units>]] [--] <input.bsp> [output.bsp]
// One quality, every default (lighting/Presets.h; -final is accepted and changes nothing). The photometric profile
// (scene/PhotometricPolicy.h; vhlt_emulation is the default) and the ambient occlusions (milestones 30 and 31,
// cascade/AmbientOcclusion.h; dirt and edge darkening by default, lighting/Presets.h) are the only switches: test and diagnostic switches live
// in the automated test suites, not here.
//
// Bottom-up (milestone 42): the steps come first, then run(), the compiler's sequence, one named step per line,
// and main() last. Milestone 41: the pipeline is written out here, a
// functional core between an imperative shell's reads and writes, values from stage to stage (milestone 43: the shell
// is the bsp and scene file functions themselves):
//     read_file, load_rad_files (BSP, .rad texture lights) --> prepare_lighting (the scene) --> bake_and_fit (the Vulkan
//     baker, the fit beside it) --> finish_lighting (factors, encoding: the lighting lump) --> apply_lighting_lump,
//     write_file

#include <lighting/Presets.h>
#include <lighting/BakeAndFit.h>
#include <baker/VkBaker.h>
#include <cascade/AmbientOcclusion.h>
#include <scene/EdgeAo.h>
#include <scene/BakeResult.h>
#include <scene/LightingRun.h>
#include <scene/RadFiles.h>
#include <scene/Texlights.h>
#include <bsp/BspFile.h>
#include <bsp/BspReader.h>
#include <bsp/BspWriter.h>
#include <bsp/LightingLump.h>

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

std::string path_utf8(const std::filesystem::path& path) {
    const std::u8string u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::filesystem::path path_from_arg(std::string_view arg) {
#if defined(_WIN32)
    return std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t*>(arg.data()), arg.size()));
#else
    return std::filesystem::path(arg);
#endif
}

/// What the command line asks for.
struct CliArgs {
    std::filesystem::path input;
    std::filesystem::path output;
    /// -ao off | low | high | dirt, -ao-strength, -ao-distance, -ao-gain (milestone 30, M30.1, milestone 31); dirt by
    /// default (lighting::kDefaultAoMode, lighting::cli_ao_defaults).
    hlradc::cascade::AoSettings ao{.mode = hlradc::lighting::kDefaultAoMode};
    /// -edge off | concave | all, -edge-strength, -edge-distance (milestone 31.2); lighting::kDefaultEdgeAo by default.
    hlradc::scene::EdgeAoSettings edge_ao{hlradc::lighting::kDefaultEdgeAo};
    /// -profile modern_physical | vhlt_emulation; unset lets worldspawn decide, else vhlt_emulation.
    std::optional<hlradc::scene::PhotometricProfile> profile;
    /// -sky-brightness <0..2>: linear brightness multiplier for light_environment (default 1.0).
    float sky_brightness{1.0f};
};

#ifndef HLRADC_VERSION_STRING
#define HLRADC_VERSION_STRING "0.1.5-alpha"
#endif

constexpr std::string_view kVersion = HLRADC_VERSION_STRING;

void print_banner(std::ostream& os) {
    os << "hlradc " << kVersion
       << " - GoldSrc lightmap baker (surface Radiance Cascades, Vulkan compute)\n";
}

void print_usage(std::ostream& os) {
    os << "\nUsage:\n"
          "  hlradc [-profile modern_physical | vhlt_emulation]\n"
          "         [-sky-brightness <0..2>]\n"
          "         [-ao off | low | high | dirt [-ao-strength <0..4>] [-ao-distance <units>] [-ao-gain <g>]]\n"
          "         [-edge off | concave | all [-edge-strength <0..4>] [-edge-distance <units>]]\n"
          "         [--] <input.bsp> [output.bsp]\n"
          "\n"
          "Arguments:\n"
          "  input.bsp    GoldSrc BSP v30 map to light.\n"
          "  output.bsp   Destination for the lit map. Defaults to\n"
          "               <input>_lit.bsp next to the input file.\n"
          "\n"
          "Options:\n"
          "  -profile modern_physical|vhlt_emulation\n"
          "               Photometric profile (overrides worldspawn _photometric_profile;\n"
          "               default: vhlt_emulation, legacy VHLT v34 light scaling and\n"
          "               curves; modern_physical is linear radiometry with exact sRGB\n"
          "               albedo and C1 highlight shoulder, for physical light values).\n"
          "  -sky-brightness\n"
          "               Linear brightness multiplier for light_environment (sun, sky\n"
          "               dome and _ambient), from 0 to 2 (default 1.0; 0 turns it off).\n"
          "  -ao off|low|high|dirt\n"
          "               Bake ambient occlusion: darken corners and creases. A stylistic\n"
          "               choice, not physical lighting (the baked light no longer\n"
          "               matches the light in the room). Default: dirt. off: none.\n"
          "               low: the bounced light only, almost free, its reach follows\n"
          "               the lightmap scale.\n"
          "               high: the bounced light only, traced within -ao-distance\n"
          "               units, about 10 percent slower.\n"
          "               dirt: ALL light (direct too), fading smoothly to nothing at\n"
          "               -ao-distance, like ericw-tools' and q3map2's dirtmapping.\n"
          "  -ao-strength How much -ao darkens, 0 to 4 (default 2). low/high: up to 1 a\n"
          "               blend toward the occlusion, beyond it the occlusion raised to\n"
          "               that power. dirt: the occlusion times it, at most black\n"
          "               (ericw's _dirtscale). Not with -ao off.\n"
          "  -ao-distance How far -ao high or dirt looks for occluders, in map units,\n"
          "               above 0 and up to 512 (default 32 for high, 64 for dirt).\n"
          "               Longer is darker and slower. Needs -ao high or dirt.\n"
          "  -ao-gain     -ao dirt's exponent on the occlusion, above 0 and up to 4\n"
          "               (default 1): below 1 darker and reaching further (ericw's\n"
          "               _dirtgain). Needs -ao dirt.\n"
          "  -edge off|concave|all\n"
          "               Darken every luxel near a real edge of its surface (BSP face\n"
          "               splits and smooth folds never count): a stylistic outline, no\n"
          "               rays, almost free. concave: inner corners and contacts only.\n"
          "               all (the default): outer corners too. off: none. Combines\n"
          "               with -ao.\n"
          "  -edge-strength\n"
          "               How dark right at an edge, 0 to 4 (default 0.3: 70 percent of\n"
          "               the brightness; 1 and above black). Not with -edge off.\n"
          "  -edge-distance\n"
          "               How far from an edge the darkening fades out, in map units,\n"
          "               above 0 and up to 512 (default 4). Not with -edge off.\n"
          "  -h, --help   Show this message.\n"
          "  -V, --version\n"
          "               Show version information and exit.\n"
          "  --           Every later argument is a file, even one starting with '-'.\n";
}

/// What parse_args collects before its final checks: the arguments so far, the files, and the AO values given
/// (applied over the tier's defaults once the whole line is read).
struct ParsedArgs {
    CliArgs args;
    std::vector<std::string_view> files;
    std::optional<float> strength, distance, gain;       ///< -ao-strength, -ao-distance, -ao-gain
    std::optional<float> edge_strength, edge_distance;   ///< -edge-strength, -edge-distance
};

/// The banner, `error: <message>` and the usage on stderr: a wrong command line.
std::expected<CliArgs, int> usage_error(const std::string& message) {
    print_banner(std::cerr);
    std::cerr << "error: " << message << '\n';
    print_usage(std::cerr);
    return std::unexpected(EXIT_FAILURE);
}

/// The whole of `value` as a finite number; nullopt for anything else.
std::optional<float> parse_number(std::string_view value) {
    float number = -1.0f;
    const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), number);
    if (ec != std::errc{} || end != value.data() + value.size() || !std::isfinite(number)) return std::nullopt;
    return number;
}

/// -ao, -ao-strength, -ao-distance or -ao-gain (`arg`) with the next argument as its value (`i` moves past it).
std::expected<void, std::string> parse_ao_option(std::string_view arg, int argc, char** argv, int& i, ParsedArgs& state) {
    if (i + 1 >= argc) {
        return std::unexpected(std::string(arg) + (arg == "-ao"            ? " needs a value: off, low, high or dirt"
                                                   : arg == "-ao-strength" ? " needs a number from 0 to 4"
                                                   : arg == "-ao-gain"     ? " needs a number above 0 and up to 4"
                                                                           : " needs a distance in map units, above 0 and up to 512"));
    }
    const std::string_view value{argv[++i]};
    if (arg == "-ao") {
        const auto mode = hlradc::lighting::ao_mode_from_name(value);
        if (!mode) return std::unexpected("-ao takes off, low, high or dirt, not '" + std::string(value) + "'");
        state.args.ao.mode = *mode;
        return {};
    }
    const std::optional<float> number = parse_number(value);
    if (arg == "-ao-strength") {
        if (!number || !hlradc::cascade::ao_strength_valid(*number)) {
            return std::unexpected("-ao-strength takes a number from 0 to 4, not '" + std::string(value) + "'");
        }
        state.strength = number;
    } else if (arg == "-ao-gain") {
        if (!number || !hlradc::cascade::ao_gain_valid(*number)) {
            return std::unexpected("-ao-gain takes a number above 0 and up to 4, not '" + std::string(value) + "'");
        }
        state.gain = number;
    } else {
        if (!number || !hlradc::cascade::ao_distance_valid(*number)) {
            return std::unexpected("-ao-distance takes a distance above 0 and up to 512, not '" + std::string(value) + "'");
        }
        state.distance = number;
    }
    return {};
}

/// -edge, -edge-strength or -edge-distance (`arg`) with the next argument as its value (`i` moves past it).
std::expected<void, std::string> parse_edge_ao_option(std::string_view arg, int argc, char** argv, int& i, ParsedArgs& state) {
    if (i + 1 >= argc) {
        return std::unexpected(std::string(arg) + (arg == "-edge"            ? " needs a value: off, concave or all"
                                                   : arg == "-edge-strength" ? " needs a number from 0 to 4"
                                                                             : " needs a distance in map units, above 0 and up to 512"));
    }
    const std::string_view value{argv[++i]};
    if (arg == "-edge") {
        const auto mode = hlradc::lighting::edge_ao_mode_from_name(value);
        if (!mode) return std::unexpected("-edge takes off, concave or all, not '" + std::string(value) + "'");
        state.args.edge_ao.mode = *mode;
        return {};
    }
    const std::optional<float> number = parse_number(value);
    if (arg == "-edge-strength") {
        if (!number || !hlradc::scene::edge_ao_strength_valid(*number)) {
            return std::unexpected("-edge-strength takes a number from 0 to 4, not '" + std::string(value) + "'");
        }
        state.edge_strength = number;
    } else {
        if (!number || !hlradc::scene::edge_ao_distance_valid(*number)) {
            return std::unexpected("-edge-distance takes a distance above 0 and up to 512, not '" + std::string(value) + "'");
        }
        state.edge_distance = number;
    }
    return {};
}

/// The checks that need the whole command line (a value for an effect that is off or lacks it, the file count), then the
/// AO settings (the CLI's defaults, lighting::cli_ao_defaults and kDefaultEdgeAo, under the values given) and the
/// output path.
std::expected<CliArgs, int> finish_args(ParsedArgs state) {
    CliArgs& args = state.args;
    using hlradc::cascade::AoMode;
    if (state.strength && !args.ao.on()) return usage_error("-ao-strength needs -ao low, high or dirt (not off)");
    if (state.distance && args.ao.mode != AoMode::High && args.ao.mode != AoMode::Dirt) {
        return usage_error("-ao-distance needs -ao high or dirt (-ao low reaches as far as its lightmap's scale)");
    }
    if (state.gain && args.ao.mode != AoMode::Dirt) return usage_error("-ao-gain needs -ao dirt");
    args.ao = hlradc::lighting::cli_ao_defaults(args.ao.mode);
    if (state.strength) args.ao.strength = *state.strength;
    if (state.distance) args.ao.distance = *state.distance;
    if (state.gain) args.ao.gain = *state.gain;
    if ((state.edge_strength || state.edge_distance) && !args.edge_ao.on()) {
        return usage_error(std::string(state.edge_strength ? "-edge-strength" : "-edge-distance") + " needs -edge concave or all (not off)");
    }
    if (state.edge_strength) args.edge_ao.strength = *state.edge_strength;
    if (state.edge_distance) args.edge_ao.distance = *state.edge_distance;
    if (state.files.empty() || state.files.size() > 2) {
        return usage_error("expected 1 or 2 file arguments, got " + std::to_string(state.files.size()));
    }
    args.input = path_from_arg(state.files[0]);
    if (state.files.size() == 2) {
        args.output = path_from_arg(state.files[1]);
    } else {
        std::filesystem::path stem = args.input.stem();
        stem += "_lit.bsp";
        args.output = args.input;
        args.output.replace_filename(stem);
    }
    return std::move(args);
}

/// The command line, or the exit status when it asks for help (printed) or is wrong (reported). -final may stand
/// anywhere and changes nothing (full quality is the only one); -ao, -ao-strength, -ao-distance and -ao-gain take the next
/// argument as their value (the last one wins; without -ao, dirt; the tier's defaults, lighting::cli_ao_defaults, apply
/// to the values not given; -ao-strength with -ao off, -ao-distance without -ao high or dirt, or -ao-gain without
/// -ao dirt, is an error); so do -edge, -edge-strength and -edge-distance (the last two not with -edge off); -h / --help anywhere
/// prints the help; after `--` every argument is a file; everything else is a file.
std::expected<CliArgs, int> parse_args(int argc, char** argv) {
    ParsedArgs state;
    bool only_files = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg{argv[i]};
        if (only_files || arg.size() <= 1 || arg.front() != '-') {  // a file
            state.files.push_back(arg);
            continue;
        }
        if (arg == "--") {
            only_files = true;
            continue;
        }
        if (arg == "-h" || arg == "--help") {
            print_banner(std::cout);
            print_usage(std::cout);
            return std::unexpected(EXIT_SUCCESS);
        }
        if (arg == "-V" || arg == "--version") {
            print_banner(std::cout);
            return std::unexpected(EXIT_SUCCESS);
        }
        std::expected<void, std::string> parsed;
        if (arg == "-final") {
            // Full quality is the only quality: accepted so that existing compile settings keep working.
        } else if (arg == "-profile") {
            if (i + 1 >= argc) {
                parsed = std::unexpected("-profile needs a value: modern_physical or vhlt_emulation");
            } else {
                const std::string_view value{argv[++i]};
                const auto p = hlradc::scene::parse_profile_name(value);
                if (!p) {
                    parsed = std::unexpected("-profile takes modern_physical or vhlt_emulation, not '" + std::string(value) + "'");
                } else {
                    state.args.profile = *p;
                }
            }
        } else if (arg == "-sky-brightness") {
            if (i + 1 >= argc) {
                parsed = std::unexpected("-sky-brightness needs a number from 0 to 2");
            } else {
                const std::string_view value{argv[++i]};
                const std::optional<float> number = parse_number(value);
                if (!number || !hlradc::scene::sky_brightness_valid(*number)) {
                    parsed = std::unexpected("-sky-brightness takes a number from 0 to 2, not '" + std::string(value) + "'");
                } else {
                    state.args.sky_brightness = *number;
                }
            }
        } else if (arg == "-ao" || arg == "-ao-strength" || arg == "-ao-distance" || arg == "-ao-gain") {
            parsed = parse_ao_option(arg, argc, argv, i, state);
        } else if (arg == "-edge" || arg == "-edge-strength" || arg == "-edge-distance") {
            parsed = parse_edge_ao_option(arg, argc, argv, i, state);
        } else {
            parsed = std::unexpected("unknown option " + std::string(arg));
        }
        if (!parsed) return usage_error(parsed.error());
    }
    return finish_args(std::move(state));
}

/// What can be known about the paths before the device starts: the input is a file and the output's
/// directory exists.
bool check_paths(const CliArgs& args) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(args.input, ec)) {
        std::cerr << "error: read: " << path_utf8(args.input) << " is not a readable file\n";
        return false;
    }
    if (const std::filesystem::path dir = args.output.parent_path(); !dir.empty() && !std::filesystem::is_directory(dir, ec)) {
        std::cerr << "error: write: the output directory '" << path_utf8(dir) << "' does not exist\n";
        return false;
    }
    return true;
}

void print_header(const CliArgs& args) {
    print_banner(std::cout);
    std::cout << "  input : " << path_utf8(args.input) << '\n'
              << "  output: " << path_utf8(args.output) << '\n';
}

/// The defaults composed with the ambient occlusions asked for (lighting::compose).
hlradc::lighting::RunSettings settings(const CliArgs& args) {
    return hlradc::lighting::compose(args.ao, args.edge_ao);
}

/// The Vulkan baker with the run's bake settings (its execution tuning at its defaults), its device printed;
/// null with the failure reported.
std::unique_ptr<hlradc::baker::VkBaker> start_baker(const CliArgs& args) {
    auto baker = hlradc::baker::VkBaker::create();
    if (!baker) {
        std::cerr << "error: cannot start the Vulkan baker: " << baker.error().message << '\n'
                  << "hint: hlradc requires a Vulkan 1.1+ compute-capable GPU driver (check with vulkaninfo)\n";
        return nullptr;
    }
    hlradc::baker::VkBakerSettings tuned{};
    tuned.set_bake_settings(settings(args).bake);
    (*baker)->set_settings(tuned);
    std::cout << "  device: " << hlradc::baker::describe_device((*baker)->device_info()) << '\n';
    return std::move(*baker);
}

void print_options(const CliArgs& args) {
    if (args.sky_brightness != 1.0f) {
        std::cout << "  sky brightness: " << std::fixed << std::setprecision(2) << args.sky_brightness << "x\n";
        std::cout.unsetf(std::ios_base::floatfield);
    }
    if (args.ao.on()) {
        std::cout << "  ambient occlusion: " << hlradc::lighting::ao_mode_name(args.ao.mode) << ", strength " << std::fixed
                  << std::setprecision(2) << args.ao.strength;
        if (args.ao.mode == hlradc::cascade::AoMode::High || args.ao.mode == hlradc::cascade::AoMode::Dirt) {
            std::cout << ", distance " << std::setprecision(1) << args.ao.distance << " units";
        }
        if (args.ao.mode == hlradc::cascade::AoMode::Dirt) std::cout << ", gain " << std::setprecision(2) << args.ao.gain << ", on all light";
        std::cout << " (stylistic, not physical lighting)\n";
        std::cout.unsetf(std::ios_base::floatfield);
    }
    if (args.edge_ao.on()) {
        std::cout << "  edge ambient occlusion: " << hlradc::lighting::edge_ao_mode_name(args.edge_ao.mode)
                  << " edges, strength " << std::fixed << std::setprecision(2) << args.edge_ao.strength << ", distance "
                  << std::setprecision(1) << args.edge_ao.distance << " units (stylistic, not physical lighting)\n";
        std::cout.unsetf(std::ios_base::floatfield);
    }
}

/// The run's scene options, with the texture lights of the map's .rad files (under the map's own info_texlights,
/// which the scene build gives precedence).
hlradc::scene::SceneBuildOptions scene_options(const CliArgs& args, const hlradc::scene::TexlightTable& rad_texlights) {
    const hlradc::lighting::RunSettings composed = settings(args);
    hlradc::scene::SceneBuildOptions options;
    options.edge_ao = composed.edge_ao;
    options.profile = args.profile;
    options.sky_brightness = args.sky_brightness;
    options.texlights.merge_under(rad_texlights);
    return options;
}

/// The warnings given before the failed stage (the .rad files'), the stage's own, then the error.
int report_failure(hlradc::scene::LightingError error, const std::vector<std::string>& earlier_warnings = {}) {
    error.warnings.insert(error.warnings.begin(), earlier_warnings.begin(), earlier_warnings.end());
    for (const std::string& warning : error.warnings) std::cerr << "warning: " << warning << '\n';
    std::cerr << "error: " << error.stage << ": " << error.message << '\n';
    return EXIT_FAILURE;
}

/// The warnings, the .rad files' first, then what the run baked.
void report(const std::vector<std::string>& earlier_warnings, const hlradc::scene::LightingStats& stats) {
    for (const std::string& warning : earlier_warnings) std::cerr << "warning: " << warning << '\n';
    for (const std::string& warning : stats.warnings) std::cerr << "warning: " << warning << '\n';
    std::cout << "  baked " << stats.luxel_count << " luxels with " << stats.light_count << " lights ("
              << stats.occluder_count << " occluder triangles, " << stats.lighting_bytes
              << " bytes of lighting, " << stats.lit_luxels << " lit luxels)\n";
    std::cout << "  photometric profile: " << hlradc::scene::profile_name(stats.profile) << '\n';
    if (const auto& brush = stats.brush_entities; brush.brush_models > 0) {
        std::cout << "  brush entities: " << brush.brush_models << " models; " << brush.occluding_faces
                  << " faces cast shadows, " << brush.non_occluding_faces << " lit without shadows, "
                  << brush.excluded_faces << " faces neither lit nor occluding\n";
    }
    if (stats.invalid_luxels > 0) {
        std::cout << "  " << stats.invalid_luxels
                  << " boundary luxels with their sample point inside a brush, reconstructed from their face\n";
    }
    if (stats.footprint_luxels > 0) {
        std::cout << "  " << stats.footprint_luxels << " boundary luxels cut by geometry, sampled over their footprint\n";
    }
    if (stats.shared_edge_cells > 0) {
        std::cout << "  " << stats.shared_edge_cells << " cells on edges shared by coplanar faces, one value per cell\n";
    }
    if (stats.fit_unconverged > 0) {
        std::cerr << "warning: the lightmap fit stopped " << stats.fit_unconverged
                  << " group channel(s) at its sweep limit before its tolerance (their values stay within the "
                     "fit's bounds)\n";
    }
    const hlradc::scene::BakeStats& gi = stats.bake;
    if (gi.bounces == 0) {
        std::cout << "  global illumination: off (direct lighting only)\n";
    } else {
        std::cout << "  global illumination: " << gi.bounces << (gi.bounces == 1 ? " bounce, " : " bounces, ") << gi.cascade_levels
                  << " cascade levels, " << gi.segments_traced << " segments traced ("
                  << gi.segments_replayed << " replayed from the record cache), " << gi.indirect_luxels
                  << " luxels lit indirectly";
        if (gi.gpu_milliseconds > 0.0) {
            std::cout << ", " << std::fixed << std::setprecision(2) << gi.gpu_milliseconds / 1000.0 << " s on the GPU";
        }
        std::cout << '\n';
    }
}

int run(int argc, char** argv) {
    namespace bsp = hlradc::bsp;
    namespace lighting = hlradc::lighting;
    namespace scene = hlradc::scene;
    const auto args = parse_args(argc, argv);
    if (!args) return args.error();
    if (!check_paths(*args)) return EXIT_FAILURE;
    print_header(*args);
    const auto baker = start_baker(*args);
    if (!baker) return EXIT_FAILURE;
    print_options(*args);

    auto map = bsp::BspReader::read_file(args->input);                                    // shell: the BSP
    if (!map) return report_failure({"read", map.error().message});
    const scene::RadFiles rad = scene::load_rad_files(args->input);                         // shell: .rad texture lights
    auto inputs = scene::prepare_lighting(*map, scene_options(*args, rad.texlights));       // the scene
    if (!inputs) return report_failure(std::move(inputs.error()), rad.warnings);
    auto baked = lighting::bake_and_fit(*inputs, *baker);                                  // every style, the fit beside it
    auto lit = scene::finish_lighting(std::move(*inputs), *map, std::move(baked));         // the lighting lump
    if (!lit) return report_failure(std::move(lit.error()), rad.warnings);
    if (auto applied = bsp::apply_lighting_lump(*map, std::move(lit->lighting)); !applied) {
        return report_failure({"write", applied.error().message});
    }
    if (auto written = bsp::BspWriter::write_file(*map, args->output); !written) {     // shell
        return report_failure({"write", written.error().message});
    }

    report(rad.warnings, lit->stats);
    return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char** argv) {
    // The libraries report errors as values; what can still be thrown through them (an allocation that
    // fails on a large map, a filesystem error) ends the run with a message, not std::terminate.
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "hlradc: fatal: " << e.what() << '\n';
    } catch (...) {
        std::cerr << "hlradc: fatal: unknown error\n";
    }
    return EXIT_FAILURE;
}
