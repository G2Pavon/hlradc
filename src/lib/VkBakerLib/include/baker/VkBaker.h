#pragma once

#include <baker/DirectFamilyTimes.h>
#include <baker/FitCensus.h>
#include <baker/VkBakeStats.h>
#include <baker/VkBakerSettings.h>
#include <baker/VulkanContext.h>

#include <cascade/CascadeParams.h>
#include <cascade/BakeSettings.h>
#include <scene/BakeResult.h>
#include <scene/SampleScene.h>

#include <math/vec.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace hlradc::baker {

class StylesBake;

/// The baker: Vulkan compute, a concrete class (milestone 37). Direct lighting (point, spot and
/// directional lights, software-BVH shadows), optionally followed by global illumination through
/// the surface radiance cascades (VkBakerSettings), plus the scene's flat ambient floor.
///
/// Each bake() builds the BVH of the scene's occluders (and, with GI, the cascade layout of its
/// charts), uploads everything, runs the kernels and reads the irradiance back, in linear
/// units (see scene/LightUnits.h) and in the order of BakeScene::luxels. Not thread-safe.
class VkBaker final {
public:
    /// Creates a headless Vulkan context (see ContextOptions) and the kernels' pipelines.
    [[nodiscard]] static std::expected<std::unique_ptr<VkBaker>, scene::BakeError> create(
        const ContextOptions& options = {});
    /// The same on an existing context.
    [[nodiscard]] static std::expected<std::unique_ptr<VkBaker>, scene::BakeError> create(VulkanContext context);

    VkBaker(const VkBaker&) = delete;
    VkBaker& operator=(const VkBaker&) = delete;
    VkBaker(VkBaker&&) = delete;  ///< Owned through create()'s unique_ptr.
    VkBaker& operator=(VkBaker&&) = delete;
    ~VkBaker();

    /// Rejects scenes with non-finite numbers, and (with GI) scenes whose luxels have no lightmap
    /// chart (InvalidScene). Vulkan failures map to OutOfMemory / DeviceUnavailable / Internal.
    /// On success the result holds exactly `scene.luxels.size()` entries, in the same order.
    [[nodiscard]] std::expected<scene::BakeResult, scene::BakeError> bake(const scene::BakeScene& scene);

    /// Every lightstyle of `scene` (scene/LightStyles.h), each equal BIT FOR BIT to
    /// bake(style_scene(scene, style)). With GI the geometry is prepared once (BVH, cascade layout,
    /// uploads, descriptor sets, the record cache) and each style only uploads its lights,
    /// texture lights and sky: the first gather of the first style writes the records, every
    /// later gather of every style replays them (milestone 11, phase 4), one style included
    /// (milestone 34). Direct-only bakes (bounces 0) take the per-style path. What belongs to the bake rather than to a
    /// style (`-ao dirt`'s factor; with GI the fit's sample layout, each style holding its values alone: milestone 39
    /// step 1.1) is in the output once (scene::BakeOutput, milestone 38); bake() returns none and whole fit points.
    [[nodiscard]] std::expected<scene::BakeOutput, scene::BakeError> bake_styles(
        const scene::BakeScene& scene, std::span<const std::uint8_t> styles);
    /// The same bake, pulled by the caller one light call at a time (StylesBake; milestone 39 step 2.2, decision Q2):
    /// validates and prepares here, then each StylesBake::light_next() lights one style or one batch. bake_styles is
    /// the loop over it. `scene` must outlive the StylesBake, and no other bake may start while it lives.
    [[nodiscard]] std::expected<StylesBake, scene::BakeError> start_styles(const scene::BakeScene& scene,
                                                                          std::span<const std::uint8_t> styles);

    [[nodiscard]] const VulkanContext& context() const noexcept;
    /// The device the baker runs on (its name is what the CLI prints).
    [[nodiscard]] const DeviceInfo& device_info() const noexcept;

    /// Replaces the settings (for the bakes that follow).
    void set_settings(const VkBakerSettings& settings) noexcept;
    [[nodiscard]] const VkBakerSettings& settings() const noexcept;
    /// Statistics of the last bake with GI (empty after a direct-only bake); after bake_styles, those
    /// of its last light call (one style, or a whole batch of styles sharing a gather).
    [[nodiscard]] const VkBakeStats& last_bake_stats() const noexcept;
    /// The statistics of every style of the last bake_styles with GI, in style order (empty after
    /// any other bake). The first style's include the preparation in `wall_ms`.
    [[nodiscard]] const std::vector<VkBakeStats>& last_style_stats() const noexcept;
    /// The luxels (scene indices) the shadow anti-aliasing re-evaluated in the last light call of
    /// one style (empty when it is off or a batch ran last). For tests and diagnostics.
    [[nodiscard]] const std::vector<std::uint32_t>& last_kink_luxels() const noexcept;
    /// Optional baked ambient occlusion (milestone 30): with -ao low, V per level-0 cell (of the sample scene's
    /// cascade layout) of the last geometry whose AO was made (empty before, and with -ao high). For tests.
    [[nodiscard]] const std::vector<float>& last_ao_cells() const noexcept;
    /// ... and, with -ao high, V per traced point: cascade::ao_sample_points' then ao_support_points' (M30.1).
    [[nodiscard]] const std::vector<float>& last_ao_points() const noexcept;

    /// Counts the lightmap fit's samples of the bakes that follow (baker/FitCensus.h; milestone 24 phase
    /// 0.1): what each style evaluated, interpolated and found exactly dark. A diagnostic, off by default;
    /// it adds host work to the samples' collection and changes no result. With keep_values (milestone 25
    /// W1) the first style's per-sample direct and indirect values are kept as well (FitCensus::Style).
    void collect_fit_census(bool collect, bool keep_values = false) noexcept;
    /// The census of the last bake (empty when it was not collected, or the bake had no fit samples).
    [[nodiscard]] const FitCensus& last_fit_census() const noexcept;

    /// Profiles the direct light of one source family in the bakes that follow (baker/DirectFamilyTimes.h):
    /// extra timed submissions, no result changed. A new family starts new times; nullopt turns it off.
    void profile_direct_family(std::optional<DirectFamily> family);
    /// The times measured since the profile was turned on (zero when it is off).
    [[nodiscard]] const DirectFamilyTimes& direct_family_times() const noexcept;

    /// Caps the luxels (and, with GI, the cascade probes) per vkCmdDispatch (0, the default: as many
    /// as the device allows). Larger work is split inside one submission; the result is identical.
    /// Lets tests exercise the multi-dispatch path with small scenes.
    void limit_items_per_dispatch(std::uint32_t luxels) noexcept;

private:
    friend class StylesBake;
    /// The device, kernels, settings and the bake's steps (src/VkBakerImpl.h).
    struct Impl;
    explicit VkBaker(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

/// What one light call lit (StylesBake::light_next): its styles (indices into the bake's `styles`, in the schedule's
/// order) and their results, in the same order.
struct LitStyles {
    std::vector<std::size_t> styles;
    std::vector<scene::BakeResult> results;
};

/// A bake of styles in progress (VkBaker::start_styles; milestone 39 step 2.2). With GI the geometry is prepared, the
/// light calls planned (cascade/StyleSchedule.h) and the first one's direct stage run when it starts (step 2.6); each
/// light_next() is one light call: one style, or a batch sharing each gather. Direct light alone (bounces 0): one bake() per style, of its style's scene. The baker
/// is busy while it lives; destroying it ends the bake.
class StylesBake {
public:
    StylesBake(const StylesBake&) = delete;
    StylesBake& operator=(const StylesBake&) = delete;
    StylesBake(StylesBake&&) noexcept;
    StylesBake& operator=(StylesBake&&) noexcept;
    ~StylesBake();

    /// Whether every style is lit (no light call left; at once for a scene without luxels).
    [[nodiscard]] bool done() const noexcept;
    /// The next light call (not done()). A failure ends the bake: no further call.
    [[nodiscard]] std::expected<LitStyles, scene::BakeError> light_next();
    /// With GI, the direct light of the light call the bake started with (its fit first pass, the kinks refined, the other
    /// styles of its batch), so the caller knows when its bounces begin (milestone 39 step 2.6: -ao dirt's factor is
    /// fitted from there, as it was until then: after the first pass's memory peak). Optional: light_next() runs what
    /// remains of the call. No-op when no call is begun.
    [[nodiscard]] std::expected<void, scene::BakeError> light_direct();
    /// With GI, the lightmap fit's sample layout every style's BakeResult::fit_values follows, once the first light call
    /// placed it (empty before, without fit samples, and for direct light alone, whose results carry whole points).
    /// Valid until finish(), which moves it into its output. With the anti-aliasing the bake's first light call places it
    /// before its bounces, when the bake starts (milestone 39 step 2.6); the baker never writes it after it is placed, so
    /// another thread may read it while the bake goes on.
    [[nodiscard]] std::span<const scene::FitPoint> fit_layout() const noexcept;
    /// -ao dirt's factor as the bake has it: per scene luxel from its preparation, and at the points of fit_layout() once
    /// that is placed (scene::BakeOutput::luxel_factor, luxel_factor_at_fit_points; empty without -ao dirt or before).
    /// Valid until finish(), which moves both into its output; never written meanwhile.
    [[nodiscard]] std::span<const float> luxel_factor() const noexcept;
    [[nodiscard]] std::span<const float> luxel_factor_at_fit_points() const noexcept;
    /// After the last light call: what belongs to the bake rather than to a style (scene::BakeOutput without its
    /// results: with GI the fit's layout and -ao dirt's factor). The prepared geometry is released first.
    [[nodiscard]] scene::BakeOutput finish();

private:
    friend class VkBaker;
    struct State;  ///< src/VkBakerStyles.cpp
    explicit StylesBake(std::unique_ptr<State> state) noexcept;
    std::unique_ptr<State> state_;
};

/// Maps a Vulkan failure to the baker-interface error codes.
[[nodiscard]] scene::BakeError to_bake_error(const VulkanError& error);

}  // namespace hlradc::baker
