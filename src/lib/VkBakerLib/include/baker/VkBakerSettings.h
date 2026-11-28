#pragma once

// VkBaker's settings (split from baker/VkBaker.h in milestone 22 step 5.1): what decides
// output bytes (cascade::BakeSettings, held flat) and the execution tuning.

#include <cascade/CascadeParams.h>
#include <cascade/BakeSettings.h>

#include <cstddef>
#include <cstdint>

namespace hlradc::baker {

/// The algorithm's defaults, as VkBakerSettings takes them (its member `cascade` hides the namespace inside it).
inline constexpr cascade::BakeSettings kBakeDefaults{};

/// Global illumination by surface radiance cascades (milestone 7): the bake
/// settings (cascade::BakeSettings, what decides output bytes, whose nine fields appear here flat and take its defaults:
/// bounces, cascade, shadow_aa_width, shadow_aa_threshold, shading_records, collect_fit_samples, fit_smooth_output_levels,
/// fit_footprint_indirect, ao) and the execution tuning (the other eleven, none of which changes
/// a result). Flat, in this order, so designated initialisers keep working (milestone 22 step 4.1).
struct VkBakerSettings {
    std::uint32_t bounces{kBakeDefaults.bounces};  ///< cascade::BakeSettings::bounces.
    cascade::CascadeParams cascade_params{kBakeDefaults.cascade_params};
    /// Upper bound on the rays (interval segments) one GPU submission traces, so that no single
    /// submission runs long enough to trip a driver watchdog (RADV loses the context otherwise).
    /// The result does not depend on it. 8 M since milestone 20 (2 M before): about 0.15 s per
    /// submission on a Radeon 780M, the direct pass's own scale (max_direct_rays_per_submission), and
    /// seconds below the watchdog on a GPU ten times slower; each submission costs 0.6-0.7 ms of host
    /// time during which the GPU idles (222-666 submissions per bake became 75-260).
    std::uint64_t max_segments_per_submission{8'000'000};
    /// The first gather of a cached level traces in a pass of its own, one invocation per segment,
    /// that only records each segment's hit (cascade.comp RECORD_ONLY), and is then merged from the
    /// records like every later gather (milestone 20). A GPU wave is then a few neighbouring bins of one
    /// probe, whose rays take nearly the same walk, instead of 32-64 unrelated directions each walking
    /// its 12-128 segments in turn: 72-81 % of the lanes busy instead of 53-68 % ([.wave-layouts]). Replay
    /// reproduces a traced hit bit for bit, so no result changes. false: the gather that traces and
    /// shades in one pass (what levels outside the cache always do).
    bool record_pass{true};
    /// With record_pass: its bounded submissions are queued at the start of the light call that
    /// records and submitted whenever the host works between two of the run's own submissions (one
    /// ahead after each wait), the rest just before the first bounce (src/BackgroundSubmissions.h;
    /// speed plan S1). The same records, so no result changes; false: the record pass
    /// runs at the first bounce.
    bool background_record_pass{true};
    /// With record_pass and every level in the record cache: the record pass runs bottom-up and finds the
    /// upper outputs some lower merge reads (an open segment reaches them); the others are neither
    /// recorded nor merged and stay 0, which only ever meets a transmittance of 0, so no result
    /// changes (kCascadeReadOutputsConstantId; speed plan S2). false: every output of every level.
    bool skip_unread_outputs{true};
    /// A level replaying cached records only intersects one stored triangle per segment (about
    /// a sixth of a traced segment's GPU time on the 780M), so its submissions hold this many
    /// times more segments: fewer submissions, less host time between them (M13 step 1). The
    /// result does not depend on it; 1 = the same bound as traced levels.
    std::uint64_t replay_budget_factor{8};
    /// The bounce convergence curve (VkBakeStats::mean_indirect): a readback of E_ind and a host pass after EVERY
    /// bounce of a single-style run. Off by default (milestone 35 step 3.2): a diagnostic for tests and instruments;
    /// the run then reads E_ind back once, after its last bounce, for VkBakeStats::indirect_luxels, as a batched run
    /// does. No result depends on it.
    bool bounce_statistics{false};
    /// Lightstyles sharing one cascade gather in bake_styles (milestone 13): the geometry work of a
    /// gather (records, triangle intersection, bilinear weights) is done once and each hit
    /// shaded once per style, interleaved in the buffers. Every style stays bit-identical to its
    /// own bake. 1 = one gather per style; up to kMaxBatchStyles (8; 4 until milestone 20 step 4.1).
    /// A batch above four styles is planned only while its buffers stay within a quarter of the
    /// largest device-local heap, and a batch whose buffers do not fit the device falls back to a
    /// smaller one. Which styles share a run: cascade/StyleSchedule.h (the sky style and style 0 are
    /// folded into batches only when that removes a run).
    std::uint32_t max_batch_styles{8};
    /// Shadow anti-aliasing (cascade::BakeSettings; kernels in baker/kernels/ShadowAaKernel.h).
    float shadow_aa_width{kBakeDefaults.shadow_aa_width};
    float shadow_aa_threshold{kBakeDefaults.shadow_aa_threshold};
    /// The shadow anti-aliasing evaluates one box point per invocation (eight neighbouring lanes trace from
    /// one luxel's origin to its eight points) and a second dispatch adds them in the order of the
    /// one-invocation-per-luxel kernel: the same floats (baker::ShadowAaMode; milestone 28 8.1(a)). false: one
    /// invocation per flagged luxel (the kernel before milestone 28, kept as the A/B control).
    bool shadow_aa_point_lanes{true};
    /// The same bound for the direct pass (direct_lighting.comp), in worst-case shadow rays: each
    /// luxel counts one ray per light and per visibility point of every texture light, so a
    /// submission holds max(1, this / (lights + points)) luxels. The real count is far lower (one
    /// ray per evaluated emitter, most emitters skipped), hence a budget of its own, sized by
    /// measurement (milestone 12, phase 1). The result does not depend on it.
    std::uint64_t max_direct_rays_per_submission{128'000'000};
    /// Memory the record cache may use (baker::RecordMode: 4 bytes per traced segment of a cached
    /// level). With 1+ bounces a record pass finds the triangle each segment hits (coherent, one lane per segment) and later
    /// gathers intersect only that triangle: the same result bit for bit, without BVH traversals.
    /// Levels are cached from the top down while they fit this budget, a quarter of the largest
    /// device-local heap and the per-buffer limits, and their allocation succeeds; the other
    /// levels are traced every bounce. 0 disables the cache. 4 GiB (milestone 18 step 1.C; 1 GiB
    /// before): the quarter of the heap is the bound on common devices (1.45 GiB on the 780M), which
    /// caches every level of kz_dirtblock2 and dm_stalkfire_f1 (-19 % / -21 % end to end).
    std::uint64_t record_cache_bytes{std::uint64_t{4} << 30};
    /// Records in 24 bits (four in three words; milestone 19 step 1.1) when the BVH has fewer
    /// than 2^24 - 1 triangles: a quarter less cache memory, the same result bit for bit. false: one
    /// 32-bit word per record (the format before milestone 19, kept as the fallback and A/B control).
    bool primitive_record_packing{true};
    /// cascade::BakeSettings::shading_records (it changes output bytes; milestone 33 step 3.1). With it the cache
    /// holds those records (32-bit, never packed).
    bool shading_records{kBakeDefaults.shading_records};
    /// The lightmap fit's samples (cascade::BakeSettings).
    bool collect_fit_samples{kBakeDefaults.collect_fit_samples};
    float fit_smooth_output_levels{kBakeDefaults.fit_smooth_output_levels};
    bool fit_footprint_indirect{kBakeDefaults.fit_footprint_indirect};
    /// Optional baked ambient occlusion (cascade::BakeSettings::ao, milestone 30).
    cascade::AoSettings ao{kBakeDefaults.ao};

    /// The algorithmic fields as a cascade::BakeSettings.
    [[nodiscard]] constexpr hlradc::cascade::BakeSettings bake_settings() const noexcept {
        return {bounces, cascade_params, shadow_aa_width, shadow_aa_threshold, collect_fit_samples, fit_smooth_output_levels, fit_footprint_indirect, ao,
                shading_records};
    }
    /// Replaces the algorithmic fields; the execution tuning stays.
    constexpr void set_bake_settings(const hlradc::cascade::BakeSettings& s) noexcept {
        bounces = s.bounces;
        cascade_params = s.cascade_params;
        shadow_aa_width = s.shadow_aa_width;
        shadow_aa_threshold = s.shadow_aa_threshold;
        collect_fit_samples = s.collect_fit_samples;
        fit_smooth_output_levels = s.fit_smooth_output_levels;
        fit_footprint_indirect = s.fit_footprint_indirect;
        ao = s.ao;
        shading_records = s.shading_records;
    }
};

namespace detail {
/// Converts to anything: counts the initialisers an aggregate takes.
struct AnyField {
    template <class T>
    constexpr operator T() const noexcept;  // NOLINT(google-explicit-constructor): declared only, for requires
};
template <class T, class... Fields>
constexpr std::size_t aggregate_fields() noexcept {
    if constexpr (requires { T{Fields{}..., AnyField{}}; }) {
        return aggregate_fields<T, Fields..., AnyField>();
    } else {
        return sizeof...(Fields);
    }
}
}  // namespace detail

// VkBakerSettings holds BakeSettings' fields flat: a field added there must be added here, in bake_settings() and in
// set_bake_settings() (and in tst_VkBakerSettings.cpp's round trip), then this count raised.
static_assert(detail::aggregate_fields<cascade::BakeSettings>() == 9,
              "cascade::BakeSettings changed: update VkBakerSettings' flat fields, bake_settings() and set_bake_settings()");

}  // namespace hlradc::baker
