#include <scene/builder/FaceRoles.h>

#include <bsp/BrushModels.h>
#include <bsp/FaceGeometry.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>

namespace hlradc::scene::builder {
namespace {

bool iequals(std::string_view a, std::string_view b) noexcept {
    return a.size() == b.size() && std::ranges::equal(a, b, [](char x, char y) {
               return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
           });
}

bool istarts_with(std::string_view s, std::string_view prefix) noexcept {
    return s.size() >= prefix.size() && iequals(s.substr(0, prefix.size()), prefix);
}

}  // namespace

ModelRole brush_entity_role(std::string_view classname) noexcept {
    if (iequals(classname, "func_ladder") || istarts_with(classname, "trigger_")) return ModelRole::Excluded;
    // Drawn, lit (a face without a lightmap is drawn black by the engine: plan section 11, Q1), and
    // by default not opaque to light (the opt-in is zhlt_lightflags, brush_entity_role(entity)).
    return ModelRole::NonOccluding;
}

bool is_translucent_render(int rendermode, float renderamt) noexcept {
    switch (static_cast<RenderMode>(rendermode)) {
        case RenderMode::Color:
        case RenderMode::Glow:
        case RenderMode::Additive: return true;
        case RenderMode::Texture: return renderamt < 255.0f;
        default: return false;  // Normal, Solid (alpha test), unknown
    }
}

ModelRole brush_entity_role(const bsp::BspEntity& entity) {
    if (brush_entity_role(entity.classname) == ModelRole::Excluded) return ModelRole::Excluded;
    const auto mode = static_cast<int>(entity.get_float("rendermode", 0.0f));
    if (is_translucent_render(mode, entity.get_float("renderamt", 0.0f))) return ModelRole::NonOccluding;
    const auto flags = static_cast<int>(entity.get_float("zhlt_lightflags", 0.0f));
    return (flags & kLightflagOpaque) != 0 ? ModelRole::Occluding : ModelRole::NonOccluding;
}

bool is_tool_texture(std::string_view name) noexcept {
    static constexpr std::array<std::string_view, 6> kToolTextures{"aaatrigger", "null", "skip", "hint", "clip", "origin"};
    return std::ranges::any_of(kToolTextures, [name](std::string_view tool) { return iequals(name, tool); });
}

bool is_hidden_texture(std::string_view name) noexcept {
    constexpr std::string_view kSuffix = "_HIDDEN";
    return name.size() >= kSuffix.size() && iequals(name.substr(name.size() - kSuffix.size()), kSuffix);
}

FaceRoles face_roles(const bsp::BspFile& bsp, std::span<const bsp::BspEntity> entities, std::vector<std::string>& warnings) {
    // Per model: its role. The world is Occluding; a brush model takes its first entity's class.
    constexpr std::uint8_t kUnreferenced = 0xFF;
    std::vector<std::uint8_t> model_role(bsp.models.size(), kUnreferenced);
    std::vector<math::Vec3> model_origin(bsp.models.size());
    std::vector<std::uint8_t> model_translucent(bsp.models.size(), 0);
    std::vector<std::uint8_t> model_illusionary(bsp.models.size(), 0);
    std::vector<float> model_minlight(bsp.models.size(), 0.0f);
    const auto parse_minlight = [](const bsp::BspEntity& entity) noexcept -> float {
        const float raw = entity.get_float("_minlight", 0.0f);
        // VHLT FinalLightFace: `minlight = FloatForKey(ent, "_minlight") * 128`, applied after `* 2` lightscale
        // before dividing by 256 for the gamma curve -> `_minlight * 0.5` in hlradc's linear units.
        return std::isfinite(raw) && raw > 0.0f ? raw * 0.5f : 0.0f;
    };
    bool have_world_minlight = false;
    if (!model_role.empty()) model_role[0] = static_cast<std::uint8_t>(ModelRole::Occluding);
    for (const bsp::BspEntity& e : entities) {
        if (!have_world_minlight && !model_minlight.empty() && iequals(e.classname, "worldspawn")) {
            model_minlight[0] = parse_minlight(e);
            have_world_minlight = true;
            continue;
        }
        const auto value = e.get("model");
        const auto model = value ? bsp::parse_model_reference(*value) : std::nullopt;
        if (!model || *model == 0 || *model >= model_role.size() || model_role[*model] != kUnreferenced) continue;
        model_role[*model] = static_cast<std::uint8_t>(brush_entity_role(e));
        model_origin[*model] = e.get_vec3("origin").value_or(math::Vec3{});
        model_translucent[*model] =
            is_translucent_render(static_cast<int>(e.get_float("rendermode", 0.0f)), e.get_float("renderamt", 0.0f)) ? 1 : 0;
        model_illusionary[*model] = iequals(e.classname, "func_illusionary") ? 1 : 0;
        model_minlight[*model] = parse_minlight(e);
    }
    std::size_t unreferenced = 0;
    for (std::size_t m = 1; m < model_role.size(); ++m) {
        if (model_role[m] != kUnreferenced) continue;
        model_role[m] = static_cast<std::uint8_t>(ModelRole::Excluded);
        if (bsp.models[m].numfaces > 0) ++unreferenced;
    }

    FaceRoles out;
    out.face_model = bsp::face_model_indices(bsp);
    for (const std::uint8_t role : model_role) out.model_roles.push_back(static_cast<ModelRole>(role));
    out.model_origins = std::move(model_origin);
    out.occludes.assign(bsp.faces.size(), 0);
    out.lightmapped.assign(bsp.faces.size(), 0);
    out.emits.assign(bsp.faces.size(), 0);
    out.occludes_dirt_only.assign(bsp.faces.size(), 0);
    out.minlight.assign(bsp.faces.size(), 0.0f);
    out.stats.brush_models = bsp.models.empty() ? 0 : bsp.models.size() - 1;
    const std::vector<std::uint32_t>& models = out.face_model;
    for (std::uint32_t f = 0; f < bsp.faces.size(); ++f) {
        const std::uint32_t model = models[f];
        auto role = model == bsp::kNoModel ? ModelRole::Occluding : static_cast<ModelRole>(model_role[model]);
        if (const auto name = bsp::face_texture_name(bsp, f); name) {
            if (is_tool_texture(*name)) role = ModelRole::Excluded;
            else if (role == ModelRole::Occluding && is_hidden_texture(*name)) role = ModelRole::NonOccluding;
        }

        out.occludes[f] = role == ModelRole::Occluding ? 1 : 0;
        out.lightmapped[f] = role == ModelRole::Excluded ? 0 : 1;
        const bool translucent = model != bsp::kNoModel && model_translucent[model] != 0;
        out.emits[f] = role != ModelRole::Excluded && !translucent ? 1 : 0;
        const bool brush_entity = model != bsp::kNoModel && model != 0;
        const bool hidden = [&] {
            const auto name = bsp::face_texture_name(bsp, f);
            return name && is_hidden_texture(*name);
        }();
        out.occludes_dirt_only[f] = brush_entity && role == ModelRole::NonOccluding && !translucent && model_illusionary[model] == 0 && !hidden ? 1 : 0;
        out.minlight[f] = model != bsp::kNoModel && out.lightmapped[f] != 0 ? model_minlight[model] : 0.0f;
        if (role == ModelRole::Excluded) {
            ++out.stats.excluded_faces;
        } else if (brush_entity) {
            ++(role == ModelRole::Occluding ? out.stats.occluding_faces : out.stats.non_occluding_faces);
        }
    }
    if (unreferenced > 0) {
        warnings.push_back(std::to_string(unreferenced) +
                           " brush model(s) with faces are referenced by no entity (no \"model\" \"*N\"): the engine never "
                           "draws them, so they are neither lit nor occluding");
    }
    return out;
}

std::vector<math::Vec3> face_origins(const FaceRoles& roles) {
    std::vector<math::Vec3> out(roles.face_model.size());
    for (std::size_t f = 0; f < out.size(); ++f) {
        const std::uint32_t model = roles.face_model[f];
        if (model != bsp::kNoModel && model < roles.model_origins.size()) out[f] = roles.model_origins[model];
    }
    return out;
}

}  // namespace hlradc::scene::builder
