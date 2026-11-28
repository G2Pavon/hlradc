#include <scene/SmoothEdges.h>

#include <math/dvec.h>

namespace hlradc::scene {

using math::DVec3;

float distance_past(const SmoothEdgePiece& edge, const math::Vec3& p) noexcept {
    return static_cast<float>(math::dot(math::to_dvec3(p) - math::to_dvec3(edge.start), math::to_dvec3(edge.outward)));
}

math::Vec3 unfold(const SmoothEdgePiece& edge, const math::Vec3& p) noexcept {
    const DVec3 q = math::to_dvec3(p);
    const DVec3 out = math::to_dvec3(edge.outward);
    const double past = math::dot(q - math::to_dvec3(edge.start), out);
    return math::to_vec3(q - out * past + math::to_dvec3(edge.inward) * past);
}

}  // namespace hlradc::scene
