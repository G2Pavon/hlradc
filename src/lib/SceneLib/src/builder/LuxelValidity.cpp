#include <scene/builder/LuxelValidity.h>

#include <parallel/ParallelFor.h>

#include <bsp/BrushModels.h>
#include <bsp/FaceGeometry.h>
#include <bsp/BspTree.h>
#include <bvh/BvhConstants.h>
#include <bvh/BvhTraversal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>

namespace hlradc::scene::builder {

using math::DVec3;
using math::Vec3;

std::pair<DVec3, double> closest_point_on_polygon(const PlanarPolygon& polygon, const DVec3& p) {
    const std::vector<DVec3>& poly = polygon.vertices;
    bool inside = true;
    for (std::size_t k = 0; k < poly.size(); ++k) {
        const DVec3& a = poly[k];
        const DVec3& b = poly[(k + 1) % poly.size()];
        if (math::dot(math::cross(b - a, p - a), polygon.winding_normal) < 0.0) {
            inside = false;
            break;
        }
    }
    if (inside) return {p, 0.0};
    DVec3 best = p;
    double best_d2 = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < poly.size(); ++k) {
        const DVec3& a = poly[k];
        const DVec3 ab = poly[(k + 1) % poly.size()] - a;
        const double len2 = math::dot(ab, ab);
        const double t = len2 > 0.0 ? std::clamp(math::dot(p - a, ab) / len2, 0.0, 1.0) : 0.0;
        const DVec3 c = a + ab * t;
        const DVec3 d = p - c;
        const double d2 = math::dot(d, d);
        if (d2 < best_d2) {
            best_d2 = d2;
            best = c;
        }
    }
    return {best, std::sqrt(best_d2)};
}

Vec3 reachability_origin(const DVec3& closest, const Vec3& normal) {
    return math::to_vec3(closest) + normal * kNormalOffsetEpsilon;
}

bool reachable_from_closest(const bvh::Bvh& tree, const DVec3& closest, double distance, const Vec3& point,
                            const Vec3& normal) {
    if (distance <= kReachabilityMinDistance) return true;
    const Vec3 from = reachability_origin(closest, normal);
    const Vec3 end = point + normal * kNormalOffsetEpsilon;
    const float length = math::length(end - from);
    if (!(length > 0.0f)) return true;
    return !bvh::occluded(tree, math::Ray{from, (end - from) / length}, 0.0f, length, nullptr, bvh::kFrontOnlyZone);
}

bool reachable_from_face(const bvh::Bvh& tree, const PlanarPolygon& polygon, const Vec3& point, const Vec3& normal) {
    const auto [closest, distance] = closest_point_on_polygon(polygon, math::to_dvec3(point));
    return reachable_from_closest(tree, closest, distance, point, normal);
}

SolidSpace world_solid_space(const bsp::BspFile& bsp) {
    SolidSpace space;
    space.bsp = &bsp;
    space.tree = bsp::FlatBspTree(bsp);
    return space;
}

ModelGrid ModelGrid::make(std::span<const std::uint32_t> models, std::span<const math::AABB> bounds) {
    ModelGrid grid;
    if (models.empty()) return grid;
    math::AABB all;
    for (const std::uint32_t m : models) all.expand(bounds[m]);
    const Vec3 extent = all.extent();
    // About 32 cubes on the longest side, none smaller than 64 units.
    grid.cube = std::max({64.0f, extent.x / 32.0f, extent.y / 32.0f, extent.z / 32.0f});
    grid.origin = all.min;
    for (std::size_t k = 0; k < 3; ++k) grid.cells[k] = static_cast<std::int32_t>(std::floor(extent[k] / grid.cube)) + 1;
    const auto index = [&](const Vec3& p, std::size_t k) {
        const float f = (p[k] - grid.origin[k]) / grid.cube;
        if (!(f >= 0.0f)) return 0;
        return f >= static_cast<float>(grid.cells[k]) ? grid.cells[k] - 1 : static_cast<std::int32_t>(f);
    };
    const auto cube_of = [&](std::int32_t x, std::int32_t y, std::int32_t z) {
        return static_cast<std::size_t>((z * grid.cells[1] + y) * grid.cells[0] + x);
    };
    const std::size_t cubes = static_cast<std::size_t>(grid.cells[0]) * static_cast<std::size_t>(grid.cells[1]) *
                              static_cast<std::size_t>(grid.cells[2]);
    grid.offsets.assign(cubes + 1, 0);
    for (int pass = 0; pass < 2; ++pass) {  // count, then fill (models ascending within each cube)
        std::vector<std::uint32_t> next(grid.offsets.begin(), grid.offsets.end() - 1);
        if (pass == 1) grid.models.resize(grid.offsets.back());
        for (const std::uint32_t m : models) {
            const math::AABB& b = bounds[m];
            for (std::int32_t z = index(b.min, 2); z <= index(b.max, 2); ++z) {
                for (std::int32_t y = index(b.min, 1); y <= index(b.max, 1); ++y) {
                    for (std::int32_t x = index(b.min, 0); x <= index(b.max, 0); ++x) {
                        if (pass == 0) {
                            ++grid.offsets[cube_of(x, y, z) + 1];
                        } else {
                            grid.models[next[cube_of(x, y, z)]++] = m;
                        }
                    }
                }
            }
        }
        if (pass == 0) {
            for (std::size_t c = 0; c < cubes; ++c) grid.offsets[c + 1] += grid.offsets[c];
        }
    }
    return grid;
}

std::expected<SolidSpace, bsp::BspError> build_solid_space(const bsp::BspFile& bsp, const FaceRoles& roles) {
    SolidSpace space = world_solid_space(bsp);
    if (bsp.models.size() < 2) return space;  // the world alone
    space.model_bounds.resize(bsp.models.size());
    space.model_origins = roles.model_origins;
    space.model_origins.resize(bsp.models.size());
    space.face_model = roles.face_model;
    for (std::uint32_t f = 0; f < roles.face_model.size(); ++f) {
        const std::uint32_t model = roles.face_model[f];
        if (model == bsp::kNoModel || model == 0 || model >= space.model_bounds.size()) continue;
        const auto polygon = bsp::face_polygon(bsp, f);
        if (!polygon) return std::unexpected(polygon.error());
        for (const Vec3& v : *polygon) space.model_bounds[model].expand(v + space.model_origins[model]);
    }
    for (std::uint32_t m = 1; m < space.model_bounds.size(); ++m) {
        if (m < roles.model_roles.size() && roles.model_roles[m] == ModelRole::Occluding && !space.model_bounds[m].empty()) {
            space.occluding_models.push_back(m);
        }
    }
    space.occluding_grid = ModelGrid::make(space.occluding_models, space.model_bounds);
    return space;
}

std::span<const std::uint32_t> ModelGrid::at(const Vec3& p) const noexcept {
    if (offsets.empty()) return {};
    std::array<std::int32_t, 3> i{};
    for (std::size_t k = 0; k < 3; ++k) {
        const float f = (p[k] - origin[k]) / cube;
        i[k] = !(f >= 0.0f) ? 0 : (f >= static_cast<float>(cells[k]) ? cells[k] - 1 : static_cast<std::int32_t>(f));
    }
    const auto c = static_cast<std::size_t>((i[2] * cells[1] + i[1]) * cells[0] + i[0]);
    return std::span<const std::uint32_t>(models).subspan(offsets[c], offsets[c + 1] - offsets[c]);
}

std::expected<bool, bsp::BspError> in_solid(const SolidSpace& space, const Vec3& point, std::uint32_t face) {
    const auto inside = [&](std::uint32_t model) -> std::expected<bool, bsp::BspError> {
        const Vec3 stored = model < space.model_origins.size() ? point - space.model_origins[model] : point;
        const auto contents = space.tree.contents(stored, model);
        if (!contents) return std::unexpected(contents.error());
        return bsp::is_outside_contents(*contents);
    };
    const auto world = inside(0);
    if (!world || *world) return world;

    const auto in_brush_model = [&](std::uint32_t model) -> std::expected<bool, bsp::BspError> {
        if (model >= space.model_bounds.size() || !space.model_bounds[model].contains(point)) return false;
        return inside(model);
    };
    for (const std::uint32_t model : space.occluding_grid.at(point)) {  // the occluding models, ascending, that may hold it
        const auto hit = in_brush_model(model);
        if (!hit || *hit) return hit;
    }
    // The face's own model, when it does not occlude (its brushes still enclose solid space).
    const std::uint32_t own = face < space.face_model.size() ? space.face_model[face] : bsp::kNoModel;
    if (own == bsp::kNoModel || own == 0 || std::ranges::binary_search(space.occluding_models, own)) return false;
    return in_brush_model(own);
}

std::expected<bool, bsp::BspError> is_valid_face_point(const SolidSpace& space, const bvh::Bvh& tree,
                                                       const PlanarPolygon& polygon, const LuxelSample& point) {
    const auto solid = in_solid(space, point.trace_origin(), point.face_index);
    if (!solid) return std::unexpected(solid.error());
    if (*solid) return false;
    return reachable_from_face(tree, polygon, point.position, point.normal);
}

std::expected<void, bsp::BspError> classify_luxels(const SolidSpace& space, const bvh::Bvh& tree,
                                                   std::span<const PlanarPolygon> polygons,
                                                   std::span<const SceneFace> faces, std::span<LuxelSample> luxels,
                                                   unsigned threads) {
    // Per face, in parallel: a face writes only its own luxels and keeps its own first error; the
    // error reported is the lowest face's, the one the sequential loop met first.
    const std::size_t face_count = std::min(faces.size(), polygons.size());
    std::vector<std::optional<bsp::BspError>> errors(face_count);
    parallel::parallel_for(face_count, threads, [&](std::size_t f) {
        const SceneFace& surface = faces[f];
        if (!surface.has_lightmap() || polygons[f].empty()) return;
        const auto count = static_cast<std::size_t>(surface.width) * static_cast<std::size_t>(surface.height);
        for (std::size_t k = 0; k < count; ++k) {
            LuxelSample& luxel = luxels[surface.first_luxel + k];
            const auto valid = is_valid_face_point(space, tree, polygons[f], luxel);
            if (!valid) {
                errors[f] = valid.error();
                return;
            }
            luxel.valid = *valid;
        }
    });
    for (std::optional<bsp::BspError>& error : errors) {
        if (error) return std::unexpected(std::move(*error));
    }
    return {};
}

}  // namespace hlradc::scene::builder
