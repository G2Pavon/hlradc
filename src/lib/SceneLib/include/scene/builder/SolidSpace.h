#pragma once

// Scene building: the solid space (milestone 10 phases 1 and 1b; milestone 33 step 4.3 built it once for the stages
// that share it): the hull-0 trees of the world and of the occluding brush models, rule 1 of luxel validity
// (scene/builder/LuxelValidity.h), which validity, fold continuation, footprints and the fit topology query.

#include <scene/builder/FaceRoles.h>

#include <bsp/BspError.h>
#include <bsp/BspFile.h>
#include <bsp/BspTree.h>

#include <math/bbox.h>
#include <math/vec.h>

#include <array>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

namespace hlradc::scene::builder {

/// Models by place (milestone 32 step 2.3): a uniform grid of cubes over the union of their boxes, per cube the
/// models whose boxes meet it, ascending. at(p) holds every model whose box contains p (a cube's index is monotonic
/// in the coordinate, so a box spans the cubes of every point inside it), and others; points outside the union fall
/// in an edge cube.
struct ModelGrid {
    math::Vec3 origin{};
    float cube{1.0f};
    std::array<std::int32_t, 3> cells{0, 0, 0};
    std::vector<std::uint32_t> offsets;  ///< Per cube (x fastest) + 1.
    std::vector<std::uint32_t> models;

    /// The grid of `models` (ascending) with boxes `bounds[model]`.
    [[nodiscard]] static ModelGrid make(std::span<const std::uint32_t> models, std::span<const math::AABB> bounds);
    /// The models of p's cube, ascending; empty without models.
    [[nodiscard]] std::span<const std::uint32_t> at(const math::Vec3& p) const noexcept;
};

/// The space a sample point must not lie in (rule 1), in world space. A brush model's tree is
/// stored where its faces are (around its entity's origin), so a point is looked up in it at
/// point - model_origins[model].
struct SolidSpace {
    const bsp::BspFile* bsp{nullptr};
    /// The file's hull-0 trees, flat (bsp::FlatBspTree, milestone 32 step 2.1): what in_solid walks.
    bsp::FlatBspTree tree;
    /// Per model: the bounds of its faces' vertices where the engine draws them (empty box when it
    /// has none); a point outside them is not inside that model's solid, so its tree is not walked.
    std::vector<math::AABB> model_bounds;
    /// Per model: FaceRoles::model_origins (empty: all zero).
    std::vector<math::Vec3> model_origins;
    /// Brush models (>= 1) whose role is Occluding and that have faces, ascending.
    std::vector<std::uint32_t> occluding_models;
    /// occluding_models by place: in_solid tests only those of its point's cube (milestone 32 step 2.3).
    ModelGrid occluding_grid;
    /// Per face: its model (FaceRoles::face_model); empty = the world's tree and occluding_models only.
    std::vector<std::uint32_t> face_model;
};

/// The world's tree alone (what a map without brush entities needs; hand-made test inputs).
[[nodiscard]] SolidSpace world_solid_space(const bsp::BspFile& bsp);

/// The world's tree and the brush models' trees by role (`roles` from face_roles of the same BSP).
/// Fails if a face polygon of a brush model fails.
[[nodiscard]] std::expected<SolidSpace, bsp::BspError> build_solid_space(const bsp::BspFile& bsp, const FaceRoles& roles);

/// Rule 1: whether `point` lies in `space` for a point of face `face`: solid or sky contents
/// (bsp::is_outside_contents) of the world's tree, of an occluding brush model's tree, or of the tree
/// of `face`'s own brush model. Fails if a tree is malformed.
[[nodiscard]] std::expected<bool, bsp::BspError> in_solid(const SolidSpace& space, const math::Vec3& point,
                                                         std::uint32_t face);

}  // namespace hlradc::scene::builder
