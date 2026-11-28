#pragma once

// The run's one imperative stage (milestone 41 step 3): the Vulkan baker's light calls, pulled one at a time, with the
// lightmap fit beside them in scoped parallel::Tasks (milestone 39). Between scene::prepare_lighting and
// scene::finish_lighting:
//
//     read_file, load_rad_files --> prepare_lighting --> bake_and_fit --> finish_lighting --> apply_lighting_lump, write_file

#include <baker/VkBaker.h>

#include <scene/LightingRun.h>

namespace hlradc::lighting {

/// Bakes every lightstyle of `inputs` with `baker`, the fit beside it: its plan from the moment the first light call
/// placed the layout, -ao dirt's factor fitted after that call's direct light, each light call's fit beside the next
/// one, the last beside the release of the bake's geometry. A failed bake is returned in BakeAndFit::baked (with every
/// task waited for); finish_lighting reports it. Times the stages "lighting: bake" and "lighting: fit tail".
[[nodiscard]] scene::BakeAndFit bake_and_fit(const scene::LightingInputs& inputs, baker::VkBaker& baker);

}  // namespace hlradc::lighting
