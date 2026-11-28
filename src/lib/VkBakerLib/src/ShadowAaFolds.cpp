#include <baker/ShadowAaFolds.h>

namespace hlradc::baker {

using math::Vec3;

GpuShadowAaFold pack_shadow_aa_fold(const ShadowAaFold& fold) noexcept {
    GpuShadowAaFold g;
    g.start = fold.start;
    g.span = fold.span;
    g.direction = fold.direction;
    g.outward = fold.outward;
    g.inward = fold.inward;
    g.normal = fold.normal;
    return g;
}

PackedShadowAaFolds pack_shadow_aa_folds(const ShadowAaFoldSelection& selection) {
    PackedShadowAaFolds out;
    out.folds.reserve(selection.folds.size());
    for (const ShadowAaFold& fold : selection.folds) out.folds.push_back(pack_shadow_aa_fold(fold));
    out.luxel_fold = selection.luxel_fold;
    return out;
}

PackedShadowAaFolds shadow_aa_folds(const scene::BakeScene& scene, std::size_t luxel_count) {
    return pack_shadow_aa_folds(select_shadow_aa_folds(scene, luxel_count));
}

ShadowAaFold unpack_shadow_aa_fold(const GpuShadowAaFold& fold) noexcept {
    return ShadowAaFold{fold.start, fold.span, fold.direction, fold.outward, fold.inward, fold.normal};
}

ShadowAaPoint shadow_aa_point(const bvh::Bvh& tree, const scene::LuxelSample& luxel, const Vec3& offset, const GpuShadowAaFold* fold,
                     const Vec3* reach_origin) {
    if (fold == nullptr) return shadow_aa_point(tree, luxel, offset, static_cast<const ShadowAaFold*>(nullptr), reach_origin);
    const ShadowAaFold unpacked = unpack_shadow_aa_fold(*fold);
    return shadow_aa_point(tree, luxel, offset, &unpacked, reach_origin);
}

}  // namespace hlradc::baker
