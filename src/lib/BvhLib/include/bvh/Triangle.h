#pragma once

#include <math/vec.h>

namespace hlradc::bvh {

/// A plain triangle: the builder's input primitive. Its winding gives the front side that the
/// traversal's `front_only_zone` tests (bvh/BvhTraversal.h). (36 bytes, three consecutive Vec3, so a contiguous array of these
/// is directly usable as a flat vertex buffer.)
struct Triangle {
    math::Vec3 v0{};
    math::Vec3 v1{};
    math::Vec3 v2{};

    [[nodiscard]] friend constexpr bool operator==(const Triangle&, const Triangle&) noexcept = default;
};

static_assert(sizeof(Triangle) == 36);

}  // namespace hlradc::bvh
