#include <scene/SceneValidation.h>

#include <parallel/ParallelFor.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace hlradc::scene {
namespace {

bool finite(const math::Vec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

std::unexpected<BakeError> invalid(std::string message) {
    return std::unexpected(BakeError{BakeErrorCode::InvalidScene, std::move(message)});
}

/// The candidate sets (emitters: scene/CandidateSets.h; lights: the same contract, M14 phase 3),
/// the samples' set indices and the lights' values.
std::expected<void, BakeError> check_candidates_and_lights(const BakeScene& scene) {
    const auto check_sets = [&](const CandidateSets& candidates, std::size_t items, std::uint32_t LuxelSample::*set_of,
                                const char* what) -> std::expected<void, BakeError> {
        if (candidates.empty()) return {};
        if (candidates.offsets.front() != 0 || candidates.offsets.back() != candidates.members.size()) {
            return invalid(std::string("the ") + what + " candidate sets are malformed");
        }
        for (std::size_t s = 0; s < candidates.set_count(); ++s) {
            if (candidates.offsets[s] > candidates.offsets[s + 1]) return invalid(std::string("the ") + what + " candidate sets are malformed");
        }
        for (std::size_t s = 0; s < candidates.set_count(); ++s) {
            const std::span<const std::uint32_t> set = candidates.set(s);
            for (std::size_t k = 0; k < set.size(); ++k) {
                if (set[k] >= items || (k > 0 && set[k - 1] >= set[k])) {
                    return invalid(std::string(what) + " candidate set " + std::to_string(s) + " is not an ascending list of existing " +
                                   what + "s");
                }
            }
        }
        // Every sample's set index (a pass over all samples: in blocks, each writing its own slot).
        const std::size_t sets = candidates.set_count();
        constexpr std::size_t kBlock = 65536;
        bool missing = false;
        for (const auto* samples : {&scene.luxels, &scene.footprint_samples}) {
            std::vector<std::uint8_t> bad((samples->size() + kBlock - 1) / kBlock, 0);
            parallel::parallel_ranges(samples->size(), 0, [&](std::size_t first, std::size_t last) {
                bool any = false;
                for (std::size_t i = first; i < last; ++i) any |= (*samples)[i].*set_of >= sets;
                bad[first / kBlock] = any ? 1 : 0;
            }, kBlock);
            for (const std::uint8_t b : bad) missing |= b != 0;
        }
        if (missing) return invalid(std::string("a sample refers to a missing ") + what + " candidate set");
        return {};
    };
    if (auto ok = check_sets(scene.emitter_candidates, scene.emitters.size(), &LuxelSample::emitter_set, "emitter"); !ok) return ok;
    if (auto ok = check_sets(scene.light_candidates, scene.lights.size(), &LuxelSample::light_set, "light"); !ok) return ok;
    for (std::size_t i = 0; i < scene.lights.size(); ++i) {
        const LightSource& l = scene.lights[i];
        if (!finite(l.position) || !finite(l.direction) || !finite(l.color) || !std::isfinite(l.intensity) ||
            !std::isfinite(l.inner_cone_degrees) || !std::isfinite(l.outer_cone_degrees)) {
            return invalid("light " + std::to_string(i) + " has a non-finite value");
        }
    }
    return {};
}

}  // namespace

std::expected<void, BakeError> validate_scene(const BakeScene& scene) {
    if (!finite(scene.ambient)) return invalid("the ambient baseline is not finite");
    if (!finite(scene.sky_radiance)) return invalid("the sky radiance is not finite");
    for (std::size_t i = 0; i < scene.luxels.size(); ++i) {
        const LuxelSample& l = scene.luxels[i];
        if (!finite(l.position) || !finite(l.normal)) return invalid("luxel " + std::to_string(i) + " has a non-finite position or normal");
        if (!finite(l.shading_normal) || (l.shading_normal != math::Vec3{} && !(math::dot(l.shading_normal, l.normal) > 0.0f))) {
            return invalid("luxel " + std::to_string(i) + " has a shading normal that is not finite or faces away from its normal");
        }
        if (l.sub_sample != 0) {
            return invalid("luxel " + std::to_string(i) + " is a footprint sub-sample; sub-samples belong in footprint_samples");
        }
    }
    for (std::size_t i = 0; i < scene.footprint_samples.size(); ++i) {
        const LuxelSample& l = scene.footprint_samples[i];
        if (!finite(l.position) || !finite(l.normal)) {
            return invalid("sub-sample " + std::to_string(i) + " has a non-finite position or normal");
        }
    }
    for (std::size_t i = 0; i < scene.footprint_luxels.size(); ++i) {
        const FootprintLuxel& f = scene.footprint_luxels[i];
        if (f.luxel >= scene.luxels.size() || f.sample_count == 0 ||
            static_cast<std::uint64_t>(f.first_sample) + f.sample_count > scene.footprint_samples.size()) {
            return invalid("footprint luxel " + std::to_string(i) + " refers to missing luxels or samples");
        }
    }
    // A tree handed over with the scene is its occluders' (BakeScene::occluder_tree): one that counts other triangles
    // was built from another list.
    const auto tree_of = [](const std::shared_ptr<const bvh::Bvh>& tree, std::size_t triangles) {
        return tree == nullptr || tree->triangles.size() + tree->degenerate_dropped == triangles;
    };
    if (!tree_of(scene.occluder_tree, scene.occluders.size())) return invalid("the scene's occluder tree is not its occluders'");
    if (!tree_of(scene.dirt_occluder_tree, scene.occluders.size() + scene.dirt_only_occluders.size())) {
        return invalid("the scene's dirt occluder tree is not its occluders' and dirt_only_occluders'");
    }
    for (std::size_t i = 0; i < scene.dirt_points.size(); ++i) {
        const DirtPoint& p = scene.dirt_points[i];
        if (p.luxel >= scene.luxels.size() || !finite(p.position) || (i > 0 && p.luxel <= scene.dirt_points[i - 1].luxel)) {
            return invalid("dirt point " + std::to_string(i) + " refers to a missing luxel, is not finite or is out of luxel order");
        }
    }
    const SharedEdgeCells& cells = scene.shared_edge_cells;
    if (!cells.offsets.empty()) {
        if (cells.offsets.front() != 0 || cells.offsets.back() != cells.members.size()) {
            return invalid("the shared edge cell groups are malformed");
        }
        for (std::size_t g = 0; g + 1 < cells.offsets.size(); ++g) {
            if (cells.offsets[g] > cells.offsets[g + 1]) return invalid("the shared edge cell groups are malformed");
        }
    } else if (!cells.members.empty()) {
        return invalid("the shared edge cell groups are malformed");
    }
    for (const std::uint32_t m : cells.members) {
        if ((m & ~kEdgeCopyClosed) >= scene.luxels.size()) return invalid("a shared edge cell refers to a missing luxel");
    }
    const SmoothEdges& smooth = scene.smooth_edges;
    if (!smooth.offsets.empty() || !smooth.edges.empty()) {
        if (smooth.offsets.empty() || (!scene.faces.empty() && smooth.offsets.size() != scene.faces.size() + 1) ||
            smooth.offsets.front() != 0 || smooth.offsets.back() != smooth.edges.size()) {
            return invalid("the smooth edges are malformed");
        }
        for (std::size_t f = 0; f + 1 < smooth.offsets.size(); ++f) {
            if (smooth.offsets[f] > smooth.offsets[f + 1]) return invalid("the smooth edges are malformed");
        }
        for (std::size_t f = 0; f + 1 < smooth.offsets.size(); ++f) {
            for (const SmoothEdgePiece& e : smooth.of_face(f)) {
                const auto is_unit = [](const math::Vec3& v) { return std::abs(math::length(v) - 1.0f) <= 1e-3f; };
                if (e.neighbour == f || e.neighbour + 1 >= smooth.offsets.size()) {
                    return invalid("a smooth edge of face " + std::to_string(f) + " refers to itself or a missing face");
                }
                if (!finite(e.start) || !finite(e.end) || !is_unit(e.outward) || !is_unit(e.inward) ||
                    !(math::dot(e.outward, e.inward) > 0.0f)) {
                    return invalid("a smooth edge of face " + std::to_string(f) +
                                   " has a non-finite end or directions that are not unit or fold back");
                }
            }
        }
    }
    for (const math::Vec3& v : scene.emitter_vertices) {
        if (!finite(v)) return invalid("an emitter vertex is not finite");
    }
    for (std::size_t i = 0; i < scene.emitters.size(); ++i) {
        const Emitter& e = scene.emitters[i];
        if (!finite(e.radiance) || !finite(e.own_lightmap_value)) return invalid("emitter " + std::to_string(i) + " has a non-finite value");
        if (e.vertex_count < 3 || static_cast<std::uint64_t>(e.first_vertex) + e.vertex_count > scene.emitter_vertices.size()) {
            return invalid("emitter " + std::to_string(i) + " has no polygon of at least 3 vertices in emitter_vertices");
        }
        if (!scene.faces.empty() && e.face_index >= scene.faces.size()) {
            return invalid("emitter " + std::to_string(i) + " refers to a missing face");
        }
    }
    return check_candidates_and_lights(scene);
}

}  // namespace hlradc::scene
