#pragma once

// What VkBaker's last bake measured (split from baker/VkBaker.h in milestone 22 step 5.1): counts,
// memory and timings by pass, read by the bake instruments and the tests.

#include <math/vec.h>
#include <scene/StageTimes.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hlradc::baker {

/// What the last GI bake measured.
struct VkBakeStats {
    /// mean_indirect[k - 1]: the mean over luxels of E_ind after bounce k (k = 1..bounces), i.e. the
    /// bounce convergence curve; consecutive differences are the energy each bounce added. Only with
    /// VkBakerSettings::bounce_statistics (a single-style run); empty otherwise.
    std::vector<math::Vec3> mean_indirect;
    std::uint32_t levels{0};             ///< Cascade levels of the layout.
    std::uint64_t segments_traced{0};   ///< Segments evaluated, all bounces (traced or replayed).
    std::uint64_t segments_replayed{0}; ///< Of those, replayed from the record cache.
    std::uint32_t cached_levels{0};      ///< Levels in the record cache.
    std::uint64_t record_cache_bytes{0};    ///< Its size.
    bool primitive_records_packed{false};      ///< Its records are 24-bit (VkBakerSettings::primitive_record_packing).
    /// Per cascade level: the segments one gather traces and, of those, the ones to infinity (probes on
    /// their chart's top level), whether the record cache holds it (milestone 19 step 1.2).
    std::vector<std::uint64_t> level_segments;
    std::vector<std::uint64_t> level_unbounded_segments;
    std::vector<bool> level_cached;
    /// VkBakerSettings::skip_unread_outputs (speed plan S2): per level the outputs some lower merge reads,
    /// the only ones recorded and merged (level 0: 0, all of them); empty when off.
    std::vector<std::uint64_t> read_list_sizes;
    std::size_t indirect_luxels{0};      ///< Luxels with any indirect light after the last bounce.
    std::size_t submissions{0};          ///< GPU submissions of the bake.
    double wall_ms{0.0};                 ///< Host wall time of the whole bake (layout, uploads, GPU, readback).
    /// GPU timestamps (only when `timed`: the queue supports timestamps).
    bool timed{false};
    double direct_ms{0.0};               ///< Direct pass (and the E_src copy).
    std::vector<double> level_ms;        ///< Per cascade level, summed over bounces.
    std::vector<double> bounce_ms;       ///< Per bounce: every level, statistics and E_src composition.
    double final_ms{0.0};                ///< Final composition and readback copy.
    double total_gpu_ms{0.0};            ///< Every timed submission.
    double unpack_ms{0.0};               ///< Host conversion of the readback buffer into the BakeResult (M13 step 0).
    /// Host-side breakdown of one style's run (M13 step 1.0; filled by bake_styles / light_style):
    double layer_ms{0.0};                ///< style_scene: the style's slice of the scene (bake_styles only).
    double lights_ms{0.0};               ///< upload_style_sources: packing, uploads and the direct descriptor set.
    double submit_host_ms{0.0};          ///< Host wall time inside GPU submissions minus their GPU time (record, submit, fence).
    /// Device memory of the bake by kind (allocation sizes; M14 phase 0.3): uploaded scene and
    /// cascade inputs, the per-sample / per-cell buffers (direct, source, output, indirect), the merged
    /// radiance (merged_bytes[p]: the buffer of the levels of parity p, M14 1.1), the batch's interleaved buffers
    /// (0 for a single-style run), and the host-visible readback buffers. record_cache_bytes is above.
    std::uint64_t upload_bytes{0};
    std::uint64_t sample_bytes{0};
    std::vector<std::uint64_t> merged_bytes;
    std::uint64_t batch_bytes{0};
    std::uint64_t readback_bytes{0};
    std::size_t shadow_aa_luxels{0};          ///< Luxels re-evaluated by the shadow anti-aliasing (all styles of a batch).
    double shadow_aa_ms{0.0};                 ///< Its GPU time (the kink and anti-aliasing passes).
    std::size_t fit_sample_count{0};     ///< Lightmap-fit samples the GPU evaluated (milestone 17).
    std::size_t fit_point_count{0};      ///< Lightmap-fit samples in all (with the cells' centres).
    double fit_ms{0.0};                  ///< Host wall time collecting them (GPU evaluation included).
    double fit_host_ms{0.0};             ///< Of which choosing / packing the samples and their indirect light.
    double fit_gpu_ms{0.0};              ///< Of which uploads, the direct pass and the readback.
    /// The fit samples' collection by piece (milestone 18 step 1.0; host wall ms unless noted; a
    /// batch's are on its first style and cover every style of it):
    struct FitCollectTimes {
        double layout_ms{0.0};      ///< The refined cells and the sample layout (once per bake).
        double inputs_ms{0.0};      ///< The direct light's readback and indirect = output - direct - ambient.
        double points_ms{0.0};      ///< Copying the layout's points and the centres' values.
        double pack_ms{0.0};        ///< Choosing the evaluated samples and packing them (luxels, shading normals).
        double upload_ms{0.0};      ///< Uploads, the texture-light sets, buffers and descriptor sets.
        double submit_ms{0.0};      ///< The evaluation's submissions (host wall, fence wait included).
        double eval_gpu_ms{0.0};    ///< Of which GPU time (timestamps; 0 without them).
        double unpack_ms{0.0};      ///< Reading the values back.
        double decide_ms{0.0};      ///< Pass 2: the corners' encoded range (with their indirect light) per cell.
        double assemble_ms{0.0};    ///< Every sample's value: its direct + the indirect light read bilinearly + ambient.
        std::size_t submissions{0};
        std::uint64_t rays_bound{0};  ///< Worst-case shadow rays of the evaluated samples (lights + their sets' emitter points).
        /// Milestone 24 phase 0.2: the uploads' submissions apart from the wait before them. A submission's
        /// wall time is its own GPU work plus what it waited for in the queue (the background record
        /// pass's chunks); for the evaluation that wait is submit_ms - eval_gpu_ms.
        double upload_run_ms{0.0};      ///< Of upload_ms: host wall time inside its submissions (record, submit, fence).
        double upload_run_gpu_ms{0.0};  ///< Of which their own GPU time (timestamps; 0 without them).
        std::size_t upload_runs{0};     ///< Those submissions (one per uploaded array).
        std::size_t runs_behind{0};     ///< Uploads and evaluations submitted while an earlier submission was in flight.
        /// Milestone 28 phase 0 item 6 (the timestamp check of the post-M25 audit, 3.4: the end timestamp is written
        /// before the completion barrier): the evaluation submissions that ran alone (nothing in flight before
        /// them), their host wall time inside run_commands against their own GPU time. A GPU time above the
        /// wall, or a gap (wall - GPU) that grows with the work, would mean the timestamps do not bracket it.
        std::size_t alone_runs{0};
        double alone_wall_ms{0.0};
        double alone_gpu_ms{0.0};
        double alone_min_gap_ms{1e30};   ///< Smallest wall - GPU of one run.
        double alone_max_gap_ms{-1e30};  ///< Largest.
        std::size_t alone_gpu_over_wall{0};
        /// Milestone 24 phase 0.4: the pieces inside the ones above, and what no piece counted before.
        double samples_ms{0.0};     ///< Of upload_ms: the samples' and their shading normals' device copies.
        double emitters_ms{0.0};    ///< Of upload_ms: upload_direct_emitters (packing, the sets' resolution, nine arrays), and a batch's upload_style_sources.
        double buffers_ms{0.0};     ///< Of upload_ms: the output and readback buffers, the descriptor pool and set, the timer.
        double alloc_ms{0.0};       ///< Of points / assemble / decide / pack: allocating and zeroing the host arrays.
        double refine_ms{0.0};      ///< fit_refined_cells (the bake's first style). Formerly uncounted, as the four below.
        double means_ms{0.0};       ///< fit_cell_means: the flagged luxels' sub-point means.
        double patch_ms{0.0};       ///< patch_luxel_values: their upload and submission (host wall).
        double release_ms{0.0};     ///< Freeing the evaluation's device objects and the collection's host arrays.
    } fit_collect;
    /// The cascade's GPU time by how its segments were found (milestone 18 step 1.0): traced through
    /// the BVH (levels outside the record cache, and every level's recording gather) or replayed.
    double trace_ms{0.0};
    double replay_ms{0.0};
    /// The geometry's preparation (prepare_bake: BVH, cascade layout, uploads, descriptor sets, the
    /// record cache; bake_styles: with the samples), host wall ms; on the first run only.
    double prepare_ms{0.0};
    /// Lightstyles that shared this style's gather (1 = alone). In a batch the GPU statistics are
    /// carried by the first style of the batch, the others hold only their own counts.
    std::uint32_t batch_styles{1};
    double convergence_ms{0.0};          ///< Per-bounce statistics: cell unpack and the luxel sums.
    double resize_ms{0.0};               ///< Trimming the result to the scene's luxels (bake_styles only).
    /// The host's view of the run, stage by stage (scene/StageTimes.h; milestone 32 phase 0.2), in order: on a
    /// prepared bake's first lighting its preparation ("prepare: ...", and -ao dirt's "ao: ..."), then the lighting
    /// ("light: ...") and, in the run that makes it, -ao low | high ("ao: ..."). Wall clock is mostly waits for the GPU. A
    /// batch's are on its first style.
    std::vector<scene::StageTime> stages;
};

}  // namespace hlradc::baker
