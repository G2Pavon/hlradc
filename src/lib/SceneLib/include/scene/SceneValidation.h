#pragma once

// What every baker checks before it bakes a BakeScene (milestone 10's refactor, step 3): the data
// contract of BakeScene, independent of how a baker evaluates it.

#include <scene/BakeScene.h>
#include <scene/BakeResult.h>

#include <expected>

namespace hlradc::scene {

/// Fails with BakeErrorCode::InvalidScene, naming the first problem, when
///  * the ambient or the sky radiance is not finite;
///  * a luxel or a footprint sub-sample has a non-finite position or normal; a luxel's shading normal
///    is not finite or, when set, not on the side of its normal;
///  * a luxel is a footprint sub-sample (LuxelSample::sub_sample != 0: sub-samples belong in
///    `footprint_samples`; SampleScene is the form with them appended);
///  * a footprint luxel refers to a missing luxel, has no sample, or refers to missing samples of
///    `footprint_samples`;
///  * the shared edge cell groups are not well-formed CSR (offsets from 0 to the member count,
///    non-decreasing) or refer to a missing luxel;
///  * the smooth edges are not well-formed CSR (one offset per face plus one when the scene has
///    surfaces), or a piece refers to its own or a missing face, has a non-finite end, or directions
///    that are not unit or fold back (dot(outward, inward) <= 0);
///  * a light has a non-finite value;
///  * an emitter (Emitter) has a non-finite value, no polygon of at least 3 vertices inside
///    `emitter_vertices`, or refers to a missing face; an emitter vertex is not finite.
[[nodiscard]] std::expected<void, BakeError> validate_scene(const BakeScene& scene);

}  // namespace hlradc::scene
