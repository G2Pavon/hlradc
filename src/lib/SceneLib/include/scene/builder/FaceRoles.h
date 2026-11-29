#pragma once

// Scene building, stage 1b (BspSceneBuilder, milestone 10 phase 2): what every face is
// for lighting, from the class of the brush entity that owns its model and from its texture:
// whether it casts shadows (an occluder) and whether it receives a lightmap.

#include <bsp/BspFile.h>
#include <bsp/EntityParser.h>

#include <math/vec.h>
#include <scene/builder/BrushEntityStats.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace hlradc::scene::builder {

/// What a brush model is for lighting.
enum class ModelRole : std::uint8_t {
    Occluding,     ///< Casts shadows and receives a lightmap: the world, and brush entities that opt
                   ///< in with zhlt_lightflags bit 2 (opaque).
    NonOccluding,  ///< Receives a lightmap, casts no shadow: every other drawn brush entity (the
                   ///< GoldSrc / ZHLT default), and any drawn translucently (is_translucent_render).
    Excluded,      ///< Neither: func_ladder, trigger_*.
};

/// ZHLT's `zhlt_lightflags` bit that makes a brush entity opaque: it blocks light (casts shadows).
inline constexpr int kLightflagOpaque = 2;

/// The role of a brush entity by class alone (case-insensitive): Excluded for func_ladder and every
/// class starting with "trigger_" (the game never draws them), else NonOccluding (brush entities
/// cast no shadow by default; see brush_entity_role(entity) for the opt-in).
[[nodiscard]] ModelRole brush_entity_role(std::string_view classname) noexcept;

/// GoldSrc render modes (the entity's `rendermode`).
enum class RenderMode : std::uint8_t { Normal = 0, Color = 1, Texture = 2, Glow = 3, Solid = 4, Additive = 5 };

/// Whether a brush entity drawn with `rendermode` / `renderamt` lets light through: Color, Glow and
/// Additive always (light effects, flat colour: beams, glows), Texture when renderamt < 255
/// (translucent; 0 is invisible). Normal and Solid (alpha-tested cutouts) are opaque. Unknown modes
/// are opaque.
[[nodiscard]] bool is_translucent_render(int rendermode, float renderamt) noexcept;

/// The role of a brush entity, as ZHLT/HLRAD: Excluded classes stay Excluded; one drawn
/// translucently (is_translucent_render of its `rendermode` / `renderamt`, both 0 when absent) is
/// NonOccluding whatever its flags; otherwise it is Occluding only when its `zhlt_lightflags` has bit
/// kLightflagOpaque (2) set, else NonOccluding: light passes through it (it neither blocks nor
/// reflects any) and it keeps its lightmap. This is why GoldSrc mappers put lights inside lamp
/// fixtures. The opt-in applies to every drawn class (func_breakable, func_illusionary included).
[[nodiscard]] ModelRole brush_entity_role(const bsp::BspEntity& entity);

/// Compiler tool textures, never lit nor occluding wherever they appear (case-insensitive, whole
/// name): aaatrigger, null, skip, hint, clip, origin.
[[nodiscard]] bool is_tool_texture(std::string_view name) noexcept;

/// Hidden textures: names ending in "_HIDDEN" (case-insensitive; e.g. BLACK_HIDDEN), VHLT's rule
/// (hlbsp writebsp.cpp: such faces stay in the BSP but in no leaf's mark surfaces, so the engine
/// never draws them). VHLT lights them and never shadows with them (its shadows follow the BSP
/// tree's solid contents; these faces bound no solid). A face with one is NonOccluding whatever its
/// model: it keeps its lightmap (VHLT's lump layout) and neither blocks nor reflects light.
[[nodiscard]] bool is_hidden_texture(std::string_view name) noexcept;

struct FaceRoles {
    /// Per face: its model (bsp::face_model_indices; bsp::kNoModel outside every range, the world's).
    std::vector<std::uint32_t> face_model;
    /// Per model of the BSP: its role (the world, model 0, is Solid).
    std::vector<ModelRole> model_roles;
    /// Per model of the BSP: where the engine draws it, the `origin` of the entity that owns it
    /// (zero for the world, for models without such an entity or key). The compiler stores a brush
    /// model with an origin brush around that origin (model space); the scene moves it there.
    std::vector<math::Vec3> model_origins;
    /// Per face: 1 if it may cast shadows (build_occluders still drops sky faces).
    std::vector<std::uint8_t> occludes;
    /// Per face: 1 if a texture light on it may emit (collect_emitters; sky faces never do): every
    /// drawn face (not Excluded) of the world or of a brush entity, opaque or not, EXCEPT those of
    /// an entity drawn translucently (is_translucent_render: light effects such as additive beams).
    std::vector<std::uint8_t> emits;
    /// Per face: 1 if it may receive a lightmap (a bsp::LightmapFaceMask: TEX_SPECIAL faces still
    /// get none).
    std::vector<std::uint8_t> lightmapped;
    /// Per face: 1 if it blocks -ao dirt's rays though it casts no shadow (milestone 31.1, user decision): a face
    /// of an opaque brush entity (not drawn translucently, not func_illusionary) without the zhlt_lightflags opt-in.
    /// Hidden (*_HIDDEN) faces never do. Shadows keep `occludes`.
    std::vector<std::uint8_t> occludes_dirt_only;
    /// Per face: 1 if its stored lightmap is forced fullbright (255, 255, 255 on style 0, unlit on
    /// other styles): every drawn face of a `func_illusionary`, regardless of `rendermode`.
    std::vector<std::uint8_t> fullbright;
    BrushEntityStats stats;
};

/// The role of every face of `bsp`. A face takes its model's role: model 0 (the world) is Solid;
/// model N >= 1 takes brush_entity_role(entity) of the first entity whose "model" is "*N"; a model no
/// entity references is never drawn by the engine and is Excluded (one summary warning). Faces in
/// no model's range (maps without LUMP_MODELS) are Occluding. A face with a tool texture is Excluded
/// whatever its model; an Occluding face with a hidden texture (is_hidden_texture) is NonOccluding. Each model's origin is that entity's `origin` (three numbers; else zero).
/// Entity angles are not applied: brush models are placed at their spawn origin unrotated.
[[nodiscard]] FaceRoles face_roles(const bsp::BspFile& bsp, std::span<const bsp::BspEntity> entities,
                                   std::vector<std::string>& warnings);

/// Per face: the offset that moves it from where it is stored to where the engine draws it, its
/// model's origin (zero for the world and faces in no model's range).
[[nodiscard]] std::vector<math::Vec3> face_origins(const FaceRoles& roles);

}  // namespace hlradc::scene::builder
