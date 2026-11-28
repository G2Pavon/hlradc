#pragma once

// What a bake returns (milestone 37 step 3.7, from the baker interface's header): its result per lightstyle and what
// belongs to the whole bake (BakeOutput, milestone 38), its statistics and its error.

#include <scene/BakeScene.h>

#include <math/vec.h>
#include <scene/FitTypes.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hlradc::scene {

enum class BakeErrorCode : std::uint8_t {
    InvalidScene,       ///< The scene is malformed (e.g. non-unit normals, NaNs).
    DeviceUnavailable,  ///< No suitable compute device / driver.
    OutOfMemory,        ///< Device or host allocation failed.
    Internal,           ///< Any other baker failure.
    DeviceResetOrHung,  ///< The device was lost or its queue reset (e.g. a driver watchdog): results are invalid.
};

struct BakeError {
    BakeErrorCode code{BakeErrorCode::Internal};
    std::string message;
};

/// What a baker may report about a bake (all zero when it has nothing to say).
struct BakeStats {
    std::uint32_t bounces{0};          ///< Indirect bounces solved (0: direct lighting only).
    std::uint32_t cascade_levels{0};   ///< Radiance-cascade levels used.
    std::uint64_t segments_traced{0};   ///< Cascade interval segments evaluated, over all bounces.
    std::uint64_t segments_replayed{0}; ///< Of those, replayed from a record cache instead of traced.
    std::size_t indirect_luxels{0};    ///< Luxels that received any indirect light.
    double gpu_milliseconds{0.0};      ///< GPU time of the bake, 0 when not measured.
};

/// Baker output. `irradiance[i]` is the linear HDR RGB result for
/// `BakeScene::luxels[i]`; quantization to GoldSrc RGB888 happens downstream.
struct BakeResult {
    std::vector<math::Vec3> irradiance;
    BakeStats diagnostics{};
    /// The lightmap fit's point samples (scene/FitTypes.h) of a bake with its own layout (VkBaker::bake, and every
    /// style of a direct-only bake), when the scene has a FitTopology and the baker produces them; empty otherwise.
    std::vector<FitPoint> fit_points{};
    /// Instead of fit_points, in a bake of several styles with bounces (one layout for every style, held once in
    /// BakeOutput::fit_layout): the values alone, one per point of that layout, in its order (milestone 20 step 1.1:
    /// copying the layout per style cost more than the values; every such bake since milestone 39 step 1.1).
    std::vector<math::Vec3> fit_values{};
};

/// What a bake returns (milestone 38 step 1.1): one result per style asked for, in that order, and what belongs to
/// the bake rather than to a style, held once (until milestone 38 every style's result carried its own copy).
struct BakeOutput {
    std::vector<BakeResult> results;
    /// The lightmap fit's sample layout that every style's BakeResult::fit_values follows (faces, luxels, positions,
    /// weights; values unspecified), once (milestone 39 step 1.1); empty when the results carry no fit_values.
    std::vector<FitPoint> fit_layout{};
    /// Per scene luxel, a factor the caller multiplies every style's `irradiance` by AFTER its lightmap fit, before a
    /// texture light's own lightmap value and the encoding (scene/LuxelFactor.h; `-ao dirt`, milestone 31.1:
    /// ericw-tools' dirt, one point per luxel). It depends on the geometry alone; empty: no factor.
    std::vector<float> luxel_factor{};
    /// The same factor at every point of the lightmap fit's layout (the one fit_points / fit_values follow), so the
    /// caller can fit it like the light (scene/LuxelFactor.h, milestone 31.1); empty without a fit.
    std::vector<float> luxel_factor_at_fit_points{};
};

/// Style `k`'s fit points whole, for tests and instruments: its own BakeResult::fit_points, or the bake's
/// fit_layout with the style's fit_values (milestone 39 step 1.1). Empty when the style carries neither.
[[nodiscard]] std::vector<FitPoint> style_fit_points(const BakeOutput& output, std::size_t k);

}  // namespace hlradc::scene
