#pragma once

// The device copy of a scene's cascade inputs, shared by every user of cascade.comp (its
// interface is baker/kernels/CascadeKernel.h).

#include <baker/VulkanResources.h>
#include <baker/kernels/CascadeKernel.h>

#include <cascade/CascadeLayout.h>
#include <scene/BakeScene.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace hlradc::baker {

/// The device copy of a scene's cascade inputs (everything cascade.comp reads except the BVH
/// and the source irradiance, which their owners upload) and the per-level bookkeeping.
struct CascadeUpload {
    std::optional<StorageBuffer> occluder_face, faces, charts, probes, centers, sub_rays;
    /// Per probe (all levels): its first record within its level (RecordMode).
    std::optional<StorageBuffer> record_offsets;
    /// The level-0 merge weights (cascade::pack_level0_weights).
    std::optional<StorageBuffer> level0_weights;
    CascadePushConstants base{};                    ///< Counts, sky and sub-ray factors shared by every dispatch.
    std::vector<std::uint32_t> level_base;     ///< First probe of each level in `probes` (+ the total).
    std::vector<std::uint32_t> level_probes;   ///< Probes per level.
    std::vector<std::uint32_t> sub_base;       ///< First sub-ray direction of each level.
    /// Records (= traced segments) of each level; a level above 2^32 - 1 records has no
    /// valid record offsets and cannot be cached.
    std::vector<std::uint64_t> level_records;
    /// The host's copy of record_offsets (probe level_base[n] + p: its first record within level n).
    std::vector<std::uint32_t> record_first;
    /// Of those, the segments traced to infinity (probes on their chart's top level; milestone 19 step 1.2).
    std::vector<std::uint64_t> level_unbounded_records;
    /// Every probe's first record is a multiple of kPackedRecordsPerGroup (primitive_records_packable).
    bool record_offsets_grouped{false};
    /// CascadeLayout::corner_copies when level 0 has corner probes, else 1 (the submissions' ray bound).
    std::uint32_t corner_copies{1};
    /// CascadeLayout::corner_hybrid: level 0's corner probes also trace their links (milestone 21).
    bool corner_hybrid{false};

    [[nodiscard]] std::uint32_t levels() const noexcept { return static_cast<std::uint32_t>(level_probes.size()); }
};

/// Packs and uploads the cascade inputs of `scene` / `layout` (the layout must have been built for
/// this scene). `node_count` is the number of real BVH nodes the kernel will traverse.
[[nodiscard]] VulkanExpected<CascadeUpload> upload_cascade(const VulkanContext& context, const scene::BakeScene& scene,
                                                           const cascade::CascadeLayout& layout,
                                                           std::uint32_t node_count);

/// `upload.base` completed with the fields of `level` (probe/direction bases, bin count).
[[nodiscard]] CascadePushConstants level_push(const CascadeUpload& upload, std::uint32_t level);

/// Upper bound of the rays one probe of `level` traces when merged (4 links per bin below its
/// chart's top level, m^2 sub-rays per bin on it), for sizing GPU submissions.
[[nodiscard]] std::uint64_t rays_per_merged_probe(const CascadeUpload& upload, std::uint32_t level);

}  // namespace hlradc::baker
