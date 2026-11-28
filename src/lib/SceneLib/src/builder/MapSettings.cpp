#include <scene/builder/MapSettings.h>

#include <scene/PhotometricPolicy.h>


namespace hlradc::scene::builder {

PhotometricProfile resolve_profile(std::span<const bsp::BspEntity> entities, std::optional<PhotometricProfile> requested,
                                   std::vector<std::string>& warnings) {
    if (requested) return *requested;
    for (const bsp::BspEntity& e : entities) {
        if (e.classname != "worldspawn") continue;
        if (const auto declared = e.get(kProfileWorldspawnKey)) {
            if (const auto parsed = parse_profile_name(*declared)) return *parsed;
            warnings.push_back("worldspawn: unknown " + std::string(kProfileWorldspawnKey) + " '" + std::string(*declared) +
                               "', using vhlt_emulation");
        }
        break;
    }
    return PhotometricProfile::VhltEmulation;
}

TexlightTable scene_texlights(std::span<const bsp::BspEntity> entities, const TexlightTable& external,
                              std::vector<std::string>& warnings) {
    TexlightTable table = TexlightTable::from_entities(entities, warnings);
    table.merge_under(external);
    return table;
}

}  // namespace hlradc::scene::builder
