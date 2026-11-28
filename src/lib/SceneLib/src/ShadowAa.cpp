#include <scene/ShadowAa.h>

#include <scene/SmoothEdges.h>

#include <bvh/BvhConstants.h>
#include <bvh/BvhTraversal.h>

#include <math/dvec.h>

#include <algorithm>

namespace hlradc::scene {

using math::Vec3;

namespace {

bool clear(const bvh::Bvh& tree, const Vec3& from, const Vec3& to) {
    const Vec3 d = to - from;
    const float length = math::length(d);
    if (tree.nodes.empty() || !(length > 0.0f)) return true;
    return !bvh::occluded(tree, math::Ray{from, d / length}, 0.0f, length, nullptr, bvh::kFrontOnlyZone);
}

}  // namespace

std::uint32_t shadow_aa_chart(const BakeScene& scene, const LuxelSample& luxel) noexcept {
    const std::uint32_t face = luxel.surface_face();
    if (luxel.continued()) {
        if (face >= scene.faces.size() || scene.faces[face].chart >= scene.charts.size()) return kNoChart;
        return scene.faces[face].chart;
    }
    return luxel.chart < scene.charts.size() ? luxel.chart : kNoChart;
}

ShadowAaEligibility shadow_aa_eligible(const SampleScene& sample_scene) {
    const BakeScene& scene = sample_scene.scene;
    ShadowAaEligibility out;
    out.eligible.assign(sample_scene.luxel_count, 0);
    out.chart.assign(sample_scene.luxel_count, 0);
    for (std::size_t i = 0; i < sample_scene.luxel_count; ++i) {
        const LuxelSample& l = scene.luxels[i];
        const std::uint32_t chart = shadow_aa_chart(scene, l);  // a continued luxel's box lies on its neighbour
        const bool placed = chart != kNoChart && l.face_index < scene.faces.size() && scene.faces[l.face_index].has_lightmap();
        out.eligible[i] = l.valid && placed ? 1u : 0u;
        out.chart[i] = placed ? chart : 0u;
    }
    for (const FootprintLuxel& f : sample_scene.footprint_luxels) {
        if (f.luxel >= out.eligible.size()) continue;
        const LuxelSample& l = scene.luxels[f.luxel];
        const std::uint32_t chart = shadow_aa_chart(scene, l);
        const bool placed = chart != kNoChart && l.face_index < scene.faces.size() && scene.faces[l.face_index].has_lightmap();
        out.eligible[f.luxel] = placed && !l.valid ? 1u : 0u;
        out.chart[f.luxel] = placed ? chart : 0u;
    }
    return out;
}

ShadowAaFoldSelection select_shadow_aa_folds(const BakeScene& scene, std::size_t luxel_count) {
    ShadowAaFoldSelection out;
    out.luxel_fold.assign(luxel_count, kNoShadowAaFold);
    const SmoothEdges& edges = scene.smooth_edges;
    if (edges.empty()) return out;
    // One record per fold piece (coplanar pieces are not folds), indexed like edges.edges.
    std::vector<std::uint32_t> record(edges.edges.size(), kNoShadowAaFold);
    for (std::size_t f = 0; f + 1 < edges.offsets.size() && f < scene.faces.size(); ++f) {
        for (std::uint32_t k = edges.offsets[f]; k < edges.offsets[f + 1]; ++k) {
            const SmoothEdgePiece& e = edges.edges[k];
            const Vec3 n = scene.faces[f].normal, nb = scene.faces[e.neighbour].normal;
            if (math::dot(math::to_dvec3(n), math::to_dvec3(nb)) > kCoplanarNormalDot) continue;
            const Vec3 along = e.end - e.start;
            const float length = math::length(along);
            if (!(length > 0.0f)) continue;
            ShadowAaFold g;
            g.start = e.start;
            g.span = length;
            g.direction = along / length;
            g.outward = e.outward;
            g.inward = e.inward;
            g.normal = nb;
            record[k] = static_cast<std::uint32_t>(out.folds.size());
            out.folds.push_back(g);
        }
    }
    for (std::size_t i = 0; i < luxel_count && i < scene.luxels.size(); ++i) {
        const LuxelSample& l = scene.luxels[i];
        const std::uint32_t chart = shadow_aa_chart(scene, l);
        if (!(l.valid || l.valued_by_footprint) || chart == kNoChart) continue;
        const float reach = kShadowAaFoldReach * scene.charts[chart].luxel_spacing;
        float best = reach;
        const std::uint32_t face = l.surface_face();  // the face the luxel lies on
        for (std::uint32_t k = face + 1 < edges.offsets.size() ? edges.offsets[face] : 0;
             face + 1 < edges.offsets.size() && k < edges.offsets[face + 1]; ++k) {
            if (record[k] == kNoShadowAaFold) continue;
            const ShadowAaFold& g = out.folds[record[k]];
            const float t = std::clamp(math::dot(l.position - g.start, g.direction), 0.0f, g.span);
            const float d = math::length(l.position - (g.start + g.direction * t));
            if (d < best) {
                best = d;
                out.luxel_fold[i] = record[k];
            }
        }
    }
    return out;
}

ShadowAaPoint shadow_aa_point(const bvh::Bvh& tree, const LuxelSample& luxel, const Vec3& offset, const ShadowAaFold* fold,
                     const Vec3* reach_origin) {
    const Vec3 normal = luxel.normal;
    const Vec3 shading = luxel.effective_shading_normal();
    const Vec3 centre = luxel.position + normal * kNormalOffsetEpsilon;
    const Vec3 origin = reach_origin != nullptr ? *reach_origin : centre;
    const Vec3 point = luxel.position + offset;
    if (fold != nullptr) {
        const float past = math::dot(point - fold->start, fold->outward);
        const float along = math::dot(point - fold->start, fold->direction);
        if (past > kShadowAaFoldMinPast && along >= -kShadowAaFoldMinPast && along <= fold->span + kShadowAaFoldMinPast) {
            const Vec3 foot = point - fold->outward * past;
            const Vec3 nb = fold->normal;
            ShadowAaPoint p;
            p.normal = nb;
            p.origin = foot + fold->inward * past + nb * kNormalOffsetEpsilon;
            p.shading = shading;  // the luxel's own, as its in-plane points (folds are Phong-smoothed edges)
            const Vec3 corner = foot + (normal + nb) * (kNormalOffsetEpsilon / (1.0f + math::dot(normal, nb)));
            p.counts = clear(tree, origin, corner) && clear(tree, corner, p.origin);
            return p;
        }
    }
    ShadowAaPoint p;
    p.normal = normal;
    p.shading = shading;
    p.origin = centre + offset;
    p.counts = clear(tree, origin, p.origin);
    return p;
}

}  // namespace hlradc::scene
