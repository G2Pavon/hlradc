#include <bsp/CoplanarEdges.h>

#include <algorithm>

namespace hlradc::bsp {

using math::DVec3;

std::optional<EdgeLine> edge_line(const DVec3& a0, const DVec3& a1) noexcept {
    const DVec3 d = a1 - a0;
    const double length = math::length(d);
    if (!(length > static_cast<double>(kSharedEdgeMinOverlap))) return std::nullopt;
    return EdgeLine{a0, d / length, length};
}

std::optional<EdgeInterval> shared_interval(const EdgeLine& line, const DVec3& b0, const DVec3& b1) noexcept {
    const DVec3 ends[2] = {b0, b1};
    double along[2] = {0.0, 0.0};
    for (std::size_t k = 0; k < 2; ++k) {
        const DVec3 w = ends[k] - line.origin;
        along[k] = math::dot(w, line.direction);
        const DVec3 off = w - line.direction * along[k];
        if (math::length(off) > static_cast<double>(kSharedEdgeDistance)) return std::nullopt;
    }
    const double lo = std::max(0.0, std::min(along[0], along[1]));
    const double hi = std::min(line.length, std::max(along[0], along[1]));
    if (!(hi - lo > static_cast<double>(kSharedEdgeMinOverlap))) return std::nullopt;
    return EdgeInterval{lo, hi};
}

void shared_boundary(std::span<const DVec3> a, std::span<const DVec3> b, std::vector<SharedEdgePiece>& out) {
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto line = edge_line(a[i], a[(i + 1) % a.size()]);
        if (!line) continue;
        for (std::size_t j = 0; j < b.size(); ++j) {
            if (const auto piece = shared_interval(*line, b[j], b[(j + 1) % b.size()])) {
                out.push_back({static_cast<std::uint32_t>(i), *piece});
            }
        }
    }
}

bool polygons_share_edge(std::span<const DVec3> a, std::span<const DVec3> b) noexcept {
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto line = edge_line(a[i], a[(i + 1) % a.size()]);
        if (!line) continue;
        for (std::size_t j = 0; j < b.size(); ++j) {
            if (shared_interval(*line, b[j], b[(j + 1) % b.size()])) return true;
        }
    }
    return false;
}

}  // namespace hlradc::bsp
