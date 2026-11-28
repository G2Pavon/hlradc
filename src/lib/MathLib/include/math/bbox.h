#pragma once

#include <math/vec.h>

#include <cstdint>
#include <limits>

namespace hlradc::math {

/// Axis-aligned bounding box. A default-constructed box is *empty*
/// (min = +inf, max = -inf) so that expanding it by the first point yields
/// exactly that point, the identity element for union.
struct AABB {
    Vec3 min{std::numeric_limits<float>::infinity(),
             std::numeric_limits<float>::infinity(),
             std::numeric_limits<float>::infinity()};
    Vec3 max{-std::numeric_limits<float>::infinity(),
             -std::numeric_limits<float>::infinity(),
             -std::numeric_limits<float>::infinity()};

    [[nodiscard]] static constexpr AABB from_min_max(const Vec3& lo, const Vec3& hi) noexcept { return {lo, hi}; }

    /// True if the box contains no points (any min component exceeds max).
    [[nodiscard]] constexpr bool empty() const noexcept {
        return min.x > max.x || min.y > max.y || min.z > max.z;
    }

    constexpr void expand(const Vec3& p) noexcept {
        min = component_min(min, p);
        max = component_max(max, p);
    }
    constexpr void expand(const AABB& o) noexcept {
        min = component_min(min, o.min);
        max = component_max(max, o.max);
    }

    /// Size along each axis. Precondition: !empty().
    [[nodiscard]] constexpr Vec3 extent() const noexcept { return max - min; }
    /// Precondition: !empty().
    [[nodiscard]] constexpr Vec3 center() const noexcept { return (min + max) * 0.5f; }

    /// Inclusive point containment.
    [[nodiscard]] constexpr bool contains(const Vec3& p) const noexcept {
        return p.x >= min.x && p.x <= max.x &&
               p.y >= min.y && p.y <= max.y &&
               p.z >= min.z && p.z <= max.z;
    }
    /// True if `o` lies entirely inside this box. An empty `o` is contained by anything.
    [[nodiscard]] constexpr bool contains(const AABB& o) const noexcept {
        return o.empty() || (contains(o.min) && contains(o.max));
    }
    /// Inclusive overlap test (touching boxes overlap); false if either is empty.
    [[nodiscard]] constexpr bool overlaps(const AABB& o) const noexcept {
        if (empty() || o.empty()) {
            return false;
        }
        return min.x <= o.max.x && max.x >= o.min.x &&
               min.y <= o.max.y && max.y >= o.min.y &&
               min.z <= o.max.z && max.z >= o.min.z;
    }

    /// Surface area (needed by the SAH BVH builder); 0 for an empty box.
    [[nodiscard]] constexpr float surface_area() const noexcept {
        if (empty()) {
            return 0.0f;
        }
        const Vec3 e = extent();
        return 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
    }

    /// Index (0 = x, 1 = y, 2 = z) of the longest axis. Precondition: !empty().
    [[nodiscard]] constexpr std::uint32_t longest_axis() const noexcept {
        const Vec3 e = extent();
        if (e.x >= e.y && e.x >= e.z) {
            return 0;
        }
        return e.y >= e.z ? 1u : 2u;
    }

    [[nodiscard]] friend constexpr bool operator==(const AABB&, const AABB&) noexcept = default;
};

}  // namespace hlradc::math
