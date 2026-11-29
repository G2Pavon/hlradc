#include <scene/BspSceneBuilder.h>

// The coordinator of the scene-building stages (include/scene/builder/, milestone 10's refactor, step 2).
// Each stage takes what it reads as parameters and returns what it makes; this file only orders
// them and assembles the BakeScene. Warnings keep the order: profile, lights, brush models
// without an entity, textures without reflectance, texture lights, EMISSIVE_* fallback, the
// visibility used for texture-light candidates.

#include <scene/BspEntityTranslator.h>
#include <scene/PhotometricPolicy.h>
#include <scene/LightUnits.h>
#include <scene/StageClock.h>
#include <scene/builder/EdgeAoBuilder.h>
#include <scene/builder/SharedEdgeCellsBuilder.h>
#include <scene/builder/PvsCandidates.h>
#include <scene/builder/DirtPoints.h>
#include <scene/builder/FacePolygons.h>
#include <scene/builder/FaceRoles.h>
#include <scene/builder/FootprintBuilder.h>
#include <scene/builder/LuxelValidity.h>
#include <scene/builder/LuxelContinuation.h>
#include <scene/builder/LuxelPlacement.h>
#include <scene/builder/OccludersAndEmitters.h>
#include <scene/builder/MapSettings.h>
#include <scene/builder/SmoothEdgeBuilder.h>
#include <scene/builder/SceneFaces.h>

#include <bsp/BspReader.h>
#include <bsp/EntityParser.h>
#include <bsp/LightmapCharts.h>
#include <bsp/FaceLuxelGeometry.h>
#include <scene/builder/FitTopologyBuilder.h>
#include <bvh/BvhBuilder.h>

#include <cmath>
#include <cstdint>
#include <iterator>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace hlradc::scene {
namespace {

void append(std::vector<std::string>& to, std::vector<std::string>&& from) {
    to.insert(to.end(), std::make_move_iterator(from.begin()), std::make_move_iterator(from.end()));
}

/// The classification stages (milestone 10): LuxelSample::valid, footprints and shared edge cells
/// of every lightmapped face (the world's and the brush entities'), against the occluders' BVH and
/// the solid space of the world and the occluding brush models. Nothing to do without luxels. The occluders' BVH is left
/// in `kept`, the solid space in `kept_space` (the fit topology reads it too; milestone 33 step 4.3: built once).
std::expected<void, bsp::BspError> classify(const bsp::BspFile& bsp, const builder::FaceRoles& roles,
                                            const builder::FacePolygons& face_polygons, bool continuation, float smoothing_angle_degrees,
                                            unsigned threads, BakeScene& scene, StageClock& clock,
                                            std::optional<bvh::Bvh>& kept, std::optional<builder::SolidSpace>& kept_space) {
    if (scene.luxels.empty()) return {};
    clock.next("scene: occluder BVH");
    auto built = bvh::build_bvh(scene.occluders);
    if (!built) return std::unexpected(bsp::BspError{bsp::BspErrorCode::DegenerateFace, "occluder BVH: " + built.error().message});
    const bvh::Bvh* tree = &kept.emplace(std::move(*built));
    clock.next("scene: solid space, lightmapped polygons");
    auto built_space = builder::build_solid_space(bsp, roles);
    if (!built_space) return std::unexpected(built_space.error());
    const builder::SolidSpace* space = &kept_space.emplace(std::move(*built_space));
    const auto polygons = builder::lightmapped_polygons(face_polygons, scene.faces);

    clock.next("scene: luxel validity");
    if (auto valid = builder::classify_luxels(*space, *tree, polygons, scene.faces, scene.luxels, threads); !valid) {
        return std::unexpected(std::move(valid.error()));
    }
    // Luxels past a fold sample the neighbour face (milestone 16); footprints skip them.
    clock.next("scene: fold continuation");
    if (continuation) {
        const double min_cosine = std::cos(static_cast<double>(smoothing_angle_degrees) * std::numbers::pi / 180.0);
        if (auto continued = builder::continue_luxels(*space, *tree, polygons, scene.faces, scene.smooth_edges, scene.luxels,
                                                      min_cosine, threads);
            !continued) {
            return std::unexpected(std::move(continued.error()));
        }
    }
    clock.next("scene: footprints");
    auto footprints = builder::build_footprints(*space, *tree, polygons, scene.faces, scene.charts, scene.luxels, threads);
    if (!footprints) return std::unexpected(std::move(footprints.error()));
    scene.footprint_luxels = std::move(footprints->luxels);
    scene.footprint_samples = std::move(footprints->samples);
    for (const FootprintLuxel& f : scene.footprint_luxels) {
        LuxelSample& l = scene.luxels[f.luxel];
        if (!l.valid) l.valued_by_footprint = true;  // its value is its footprint mean
    }
    clock.next("scene: shared edge cells");
    scene.shared_edge_cells =
        builder::build_shared_edge_cells(scene.faces, scene.charts, scene.luxels, polygons, *tree, threads);
    clock.next("scene: dirt points");
    // Where -ao dirt samples an invalid luxel (milestone 31.1): its face's nearest point, just inside it.
    scene.dirt_points = builder::nearest_dirt_points(polygons, scene.faces, scene.luxels, scene.smooth_edges);
    return {};
}

/// The scene's geometry stages' results that later stages read (build_geometry).
struct FaceGeometry {
    builder::FacePolygons face_polygons;
    std::size_t fallback_faces{0};  ///< EMISSIVE_* faces without a texture-light entry (the closing warning).
};

/// Map-wide settings and the entity lump: the texture-light table (`texlights`; its warnings returned, reported at the
/// end), the profile, the lights, ambient and sky (BspEntityTranslator::extract_lights with the profile's policy).
std::vector<std::string> read_entities(std::span<const bsp::BspEntity> entities, const SceneBuildOptions& options, SceneBuild& result,
                                       TexlightTable& texlights) {
    std::vector<std::string> texlight_warnings;
    texlights = builder::scene_texlights(entities, options.texlights, texlight_warnings);
    result.scene.profile = builder::resolve_profile(entities, options.profile, result.warnings);
    BakeScene& scene = result.scene;
    auto lights = BspEntityTranslator::extract_lights(entities, photometric_policy(scene.profile));
    if (options.sky_brightness != 1.0f) {
        const float scale = options.sky_brightness;
        lights.ambient *= scale;
        lights.sky_radiance *= scale;
        if (scale == 0.0f) {
            std::erase_if(lights.lights, [](const LightSource& l) { return l.type == LightType::Directional; });
        } else {
            for (LightSource& l : lights.lights) {
                if (l.type == LightType::Directional) l.intensity *= scale;
            }
        }
    }
    scene.lights = std::move(lights.lights);
    scene.ambient = lights.ambient;
    scene.sky_radiance = lights.sky_radiance;
    scene.sky_style = lights.sky_style;
    append(result.warnings, std::move(lights.warnings));
    return texlight_warnings;
}

/// Lightmaps: luxel rectangles, charts, faces, luxels in chart numbering.
std::expected<void, bsp::BspError> build_lightmaps(const bsp::BspFile& bsp, const SceneBuildOptions& options, const builder::FaceRoles& roles,
                                                   std::span<const math::Vec3> offsets, SceneBuild& result, StageClock& clock) {
    BakeScene& scene = result.scene;
    clock.next("scene: luxel grids");
    const bsp::FaceLuxelGeometry reconstructor(bsp, options.max_rect_steps);
    const auto extraction = reconstructor.extract(roles.lightmapped);
    if (!extraction) return std::unexpected(extraction.error());
    clock.next("scene: lightmap charts");
    const auto charts = bsp::build_lightmap_charts(bsp, roles.lightmapped, options.max_rect_steps);
    if (!charts) return std::unexpected(charts.error());
    clock.next("scene: faces");
    scene.charts = builder::chart_frames(*charts, offsets);
    auto faces = builder::build_scene_faces(bsp, *charts, photometric_policy(scene.profile), result.warnings);
    if (!faces) return std::unexpected(std::move(faces.error()));
    scene.faces = std::move(*faces);
    for (std::size_t f = 0; f < scene.faces.size() && f < roles.fullbright.size(); ++f) {
        if (roles.fullbright[f] != 0) scene.faces[f].fullbright = true;
    }
    clock.next("scene: luxels");
    auto luxels = builder::place_luxels(reconstructor, *extraction, *charts, scene.faces, offsets);
    if (!luxels) return std::unexpected(std::move(luxels.error()));
    scene.luxels = std::move(*luxels);
    return {};
}

/// Geometry: polygons, occluders (and -ao dirt's own), texture lights, then the edges across which sample points
/// continue onto the neighbour face (milestone 16).
std::expected<FaceGeometry, bsp::BspError> build_geometry(const bsp::BspFile& bsp, const SceneBuildOptions& options,
                                                      const builder::FaceRoles& roles, std::span<const math::Vec3> offsets,
                                                      const TexlightTable& texlights, SceneBuild& result, StageClock& clock) {
    BakeScene& scene = result.scene;
    clock.next("scene: face polygons");
    auto face_polygons = builder::build_face_polygons(bsp, scene.faces, offsets);
    if (!face_polygons) return std::unexpected(face_polygons.error());
    clock.next("scene: occluders, emitters");
    builder::Occluders occluders = builder::build_occluders(*face_polygons, scene.faces, roles.occludes);
    builder::Emitters emitters = builder::collect_emitters(bsp, *face_polygons, occluders, roles.emits, texlights, options.emissive_fallback,
                                                           scene.faces, photometric_policy(scene.profile));
    scene.occluders = std::move(occluders.triangles);
    scene.occluder_face = std::move(occluders.triangle_faces);
    // What blocks only -ao dirt's rays (milestone 31.1): opaque brush entities without the shadow opt-in.
    scene.dirt_only_occluders = builder::build_occluders(*face_polygons, scene.faces, roles.occludes_dirt_only).triangles;
    scene.emitters = std::move(emitters.emitters);
    scene.emitter_vertices = std::move(emitters.vertices);
    clock.next("scene: smooth edges");
    scene.smooth_edges =
        builder::build_smooth_edges(*face_polygons, scene.faces, roles.face_model, options.smoothing_angle_degrees, options.threads);
    return FaceGeometry{std::move(*face_polygons), emitters.fallback_faces};
}

/// Which texture lights each sample may see (the map's PVS; scene/CandidateSets.h), and which point and spot lights
/// (the map's PVS, M14 phase 3; off with SceneBuildOptions::cull_lights_by_pvs = false, the pre-M14 output). The two passes share
/// the samples' probed leaves. Returns the emitter pass's warnings (reported at the end); the light pass's are appended.
std::expected<std::vector<std::string>, bsp::BspError> assign_visibility_sets(const bsp::BspFile& bsp, const SceneBuildOptions& options,
                                                                              SceneBuild& result, StageClock& clock) {
    clock.next("scene: PVS emitter sets");
    builder::SampleLeavesCache sample_leaves;  // probed once for both passes
    auto emitter_warnings = builder::assign_emitter_sets(bsp, result.scene, options.threads, &sample_leaves);
    if (!emitter_warnings) return std::unexpected(std::move(emitter_warnings.error()));
    if (options.cull_lights_by_pvs) {
        clock.next("scene: PVS light sets");
        auto light_warnings = builder::assign_light_sets(bsp, result.scene, options.threads, &sample_leaves);
        if (!light_warnings) return std::unexpected(std::move(light_warnings.error()));
        append(result.warnings, std::move(*light_warnings));
    }
    return emitter_warnings;
}

/// Edge ambient occlusion (milestone 31.2): the luxels' distance to their charts' real edges, whose concave pieces are
/// found against everything -ao dirt's rays see (the occluders and the opaque brush entities without the shadow opt-in).
std::expected<void, bsp::BspError> build_edge_ao(const SceneBuildOptions& options, const builder::FacePolygons& face_polygons, SceneBuild& result,
                                                 StageClock& clock) {
    const BakeScene& scene = result.scene;
    clock.next("scene: edge-AO BVH");
    // Without dirt_only_occluders the dirt occluders are the occluders: the classification's tree is the same tree
    // (milestone 35 step 2.2). With them the tree is built here and kept for -ao dirt.
    const bvh::Bvh* tree = scene.dirt_only_occluders.empty() && result.occluder_tree ? &*result.occluder_tree : nullptr;
    if (tree == nullptr) {
        auto built = bvh::build_bvh(dirt_occluders(scene));
        if (!built) return std::unexpected(bsp::BspError{bsp::BspErrorCode::DegenerateFace, "edge-AO BVH: " + built.error().message});
        tree = &result.dirt_occluder_tree.emplace(std::move(*built));
    }
    clock.next("scene: edge-AO factors");
    result.edge_ao_factor = builder::edge_ao_factors(builder::lightmapped_polygons(face_polygons, scene.faces), scene.faces, scene.charts,
                                                  scene.luxels, scene.smooth_edges, *tree, options.edge_ao,
                                                  photometric_policy(scene.profile).encoding.exponent, options.threads);
    return {};
}

/// The lightmap fit's topology (milestone 17), on the solid space the classification built.
std::expected<void, bsp::BspError> build_fit(const SceneBuildOptions& options, const builder::SolidSpace& space,
                                             const builder::FacePolygons& face_polygons, std::span<const builder::PhongFace> phong,
                                             BakeScene& scene, StageClock& clock) {
    clock.next("scene: fit topology");
    const auto polygons = builder::lightmapped_polygons(face_polygons, scene.faces);
    const std::vector<std::uint8_t> fitted = builder::fitted_faces(scene.faces, polygons, scene.emitters);
    auto topo = builder::build_fit_topology(space, polygons, scene.faces, scene.charts, scene.luxels, scene.smooth_edges, fitted,
                                            face_polygons.polygons, phong, scene.footprint_luxels, scene.footprint_samples, options.threads);
    if (!topo) return std::unexpected(std::move(topo.error()));
    scene.fit_topology = std::move(*topo);
    return {};
}

std::expected<SceneBuild, bsp::BspError> build_scene(const bsp::BspFile& bsp, const SceneBuildOptions& options) {
    if (std::string why = validate(options.edge_ao); !why.empty()) return std::unexpected(bsp::BspError{bsp::BspErrorCode::InvalidParameter, why});
    if (!sky_brightness_valid(options.sky_brightness)) {
        return std::unexpected(bsp::BspError{bsp::BspErrorCode::InvalidParameter, "sky brightness must be from 0 to 2"});
    }
    SceneBuild result;
    BakeScene& scene = result.scene;
    StageClock clock(result.stats.stages);
    clock.next("scene: entities, lights");
    auto entities = bsp::EntityParser::parse(bsp.entities);
    if (!entities) return std::unexpected(std::move(entities.error()));
    TexlightTable texlights;
    std::vector<std::string> texlight_warnings = read_entities(*entities, options, result, texlights);

    // What each face is for lighting (brush-entity classes, tool textures).
    clock.next("scene: face roles");
    const builder::FaceRoles roles = builder::face_roles(bsp, *entities, result.warnings);
    result.brush_entities = roles.stats;
    const std::vector<math::Vec3> offsets = builder::face_origins(roles);  // brush models at their origin

    if (auto made = build_lightmaps(bsp, options, roles, offsets, result, clock); !made) return std::unexpected(std::move(made.error()));
    auto geometry = build_geometry(bsp, options, roles, offsets, texlights, result, clock);
    if (!geometry) return std::unexpected(std::move(geometry.error()));
    std::optional<builder::SolidSpace> space;
    if (auto classified = classify(bsp, roles, geometry->face_polygons, options.continue_luxels, options.smoothing_angle_degrees, options.threads,
                                   scene, clock, result.occluder_tree, space);
        !classified) {
        return std::unexpected(std::move(classified.error()));
    }
    // Phong shading normals of faceted curved surfaces (luxels and footprint sub-samples).
    clock.next("scene: Phong faces");
    const auto phong = builder::phong_faces(geometry->face_polygons, scene.faces, roles.face_model, options.smoothing_angle_degrees);
    clock.next("scene: shading normals");
    builder::assign_shading_normals(scene.luxels, geometry->face_polygons, scene.faces, phong, options.threads);
    builder::assign_shading_normals(scene.footprint_samples, geometry->face_polygons, scene.faces, phong, options.threads);

    auto emitter_warnings = assign_visibility_sets(bsp, options, result, clock);
    if (!emitter_warnings) return std::unexpected(std::move(emitter_warnings.error()));
    if (options.edge_ao.on() && !scene.luxels.empty()) {
        if (auto made = build_edge_ao(options, geometry->face_polygons, result, clock); !made) return std::unexpected(std::move(made.error()));
    }
    if (options.build_fit_topology && !scene.luxels.empty()) {
        if (auto made = build_fit(options, *space, geometry->face_polygons, phong, scene, clock); !made) return std::unexpected(std::move(made.error()));
    }

    clock.end();
    append(result.warnings, std::move(texlight_warnings));
    if (geometry->fallback_faces > 0) {
        result.warnings.push_back(std::to_string(geometry->fallback_faces) +
                                  " EMISSIVE_* face(s) have no texture-light entry (info_texlights or .rad); they emit the default " +
                                  std::to_string(static_cast<int>(kEmissiveFallbackLmu)) + " lmu");
    }
    append(result.warnings, std::move(*emitter_warnings));
    return result;
}

}  // namespace

std::expected<SceneBuild, bsp::BspError> BspSceneBuilder::build(const bsp::BspFile& bsp, const SceneBuildOptions& options) {
    return build_scene(bsp, options);
}

std::expected<SceneBuild, bsp::BspError> BspSceneBuilder::build_file(const std::filesystem::path& path,
                                                                         const SceneBuildOptions& options) {
    auto bsp = bsp::BspReader::read_file(path);
    if (!bsp) return std::unexpected(std::move(bsp.error()));
    return build(*bsp, options);
}

}  // namespace hlradc::scene
