#pragma once

#include <baker/CascadeResources.h>
#include <baker/KernelPipelines.h>
#include <baker/kernels/DenseGatherKernel.h>
#include <baker/VulkanResources.h>

#include <bvh/BvhTypes.h>
#include <cascade/CascadeLayout.h>
#include <cascade/GpuCascadeTypes.h>
#include <scene/BakeScene.h>

#include <math/vec.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace hlradc::baker {

/// Runs single levels of the surface radiance cascades on the GPU (cascade.comp): upload a scene
/// with its cascade layout once, set the source irradiance, then trace the raw intervals
/// (CascadeMode::Intervals) or merge (CascadeMode::Merge) any probe range of any level. The kernel is a port
/// of cascade::trace_interval / cascade::merge_level, so the results match the CPU twin. This
/// is the test / diagnostic entry point of the kernel; VkBaker runs the whole hierarchy.
class CascadeTracer {
public:
    /// Creates both pipelines. Fails cleanly if the device allows fewer than kCascadeBindingCount storage
    /// buffers per shader stage.
    [[nodiscard]] static VulkanExpected<CascadeTracer> create(const VulkanContext& context);

    CascadeTracer(CascadeTracer&&) noexcept = default;
    CascadeTracer& operator=(CascadeTracer&&) noexcept = default;
    CascadeTracer(const CascadeTracer&) = delete;
    CascadeTracer& operator=(const CascadeTracer&) = delete;
    ~CascadeTracer() = default;

    /// Uploads the scene's surfaces, occluder faces and sky, the layout's charts, probes and
    /// direction tables, and `bvh` (built from scene.occluders). The source irradiance is reset
    /// to zero (one entry per luxel).
    [[nodiscard]] VulkanExpected<void> set_scene(const scene::BakeScene& scene, const cascade::CascadeLayout& layout,
                                                 const bvh::Bvh& bvh);

    /// E_src, one value per scene luxel.
    [[nodiscard]] VulkanExpected<void> set_source_irradiance(std::span<const math::Vec3> irradiance);

    /// Traces every (bin, link) slot of probes [probe_first, probe_first + probe_count) of `level`.
    /// Entry ((p - probe_first) * bins_at(level) + bin) * 4 + link; untraced slots have traced = 0.
    [[nodiscard]] VulkanExpected<std::vector<cascade::GpuTracedSegment>> trace_intervals(
        std::uint32_t level, std::uint32_t probe_first, std::uint32_t probe_count) const;

    /// Merges probes [probe_first, probe_first + probe_count) of `level` like cascade::merge_level:
    /// `upper` is the full merged output of level + 1 (may be empty when every probe of the range is
    /// on its chart's top level). Entry i * merge_outputs_per_probe(level) + j.
    [[nodiscard]] VulkanExpected<std::vector<math::Vec3>> merge_level(std::uint32_t level,
                                                                      std::span<const math::Vec3> upper,
                                                                      std::uint32_t probe_first,
                                                                      std::uint32_t probe_count) const;

    /// Dense gather (dense_gather.comp, the GPU twin of cascade::dense_gather): the
    /// one-bounce irradiance of the given luxels from the current source irradiance, by full-length
    /// rays through a phi_bins x z_bins stratified hemisphere in each luxel's chart frame. Ground
    /// truth for accuracy studies; every luxel must have a chart.
    [[nodiscard]] VulkanExpected<std::vector<math::Vec3>> dense_gather(std::span<const std::uint32_t> luxels,
                                                                           std::uint32_t phi_bins,
                                                                           std::uint32_t z_bins) const;

    /// dense_gather at arbitrary points: each sample is a trace origin (a surface point + 1 unit
    /// along its face's normal) and the chart whose frame orients its hemisphere (its face's). Ground
    /// truth between luxel centres (the truth audit, milestone 17 phase 0). With
    /// `shading_normals` (one per sample, world space; zero = flat), a sample's cells are weighted by
    /// its shading normal's cosine (a Phong-smoothed surface's receiver cosine), directions staying in
    /// the geometric hemisphere. The caller keeps a call below maxStorageBufferRange / (16 z_bins)
    /// samples.
    [[nodiscard]] VulkanExpected<std::vector<math::Vec3>> dense_gather_at(std::span<const cascade::GpuDenseSample> samples,
                                                                              std::uint32_t phi_bins, std::uint32_t z_bins,
                                                                              std::span<const math::Vec3> shading_normals = {}) const;

    /// Caps the probes per vkCmdDispatch (0, the default: as many as the device allows). Larger
    /// requests are split inside one submission; the result is identical.
    /// The records MERGE writes for every probe of `level` in RECORD mode (the baker's first
    /// gather of a cached level), in the 32-bit or packed format (kCascadeRecordPackConstantId): the raw
    /// words of the level's record buffer. `upper` as for merge_level (the records do not depend on it).
    [[nodiscard]] VulkanExpected<std::vector<std::uint32_t>> record_level(std::uint32_t level, std::span<const math::Vec3> upper,
                                                                         bool packed) const;

    void limit_probes_per_dispatch(std::uint32_t probes) noexcept { dispatch_cap_ = probes; }

    [[nodiscard]] std::size_t level_count() const noexcept { return upload_ ? upload_->levels() : 0; }
    /// 0 before set_scene() or past the last level.
    [[nodiscard]] std::uint32_t probe_count(std::uint32_t level) const noexcept {
        return upload_ && level < upload_->levels() ? upload_->level_probes[level] : 0;
    }

private:
    CascadeTracer(VulkanContext context, KernelPipelines cascade, DescriptorPool pool, Buffer dummy_read,
                  Buffer dummy_write, Buffer dummy_mask, KernelPipelines reference, DescriptorPool ref_pool)
        : context_(std::move(context)),
          cascade_(std::move(cascade)),
          pool_(std::move(pool)),
          dummy_read_(std::move(dummy_read)),
          dummy_write_(std::move(dummy_write)),
          dummy_mask_(std::move(dummy_mask)),
          reference_(std::move(reference)),
          ref_pool_(std::move(ref_pool)) {}

    struct Bindings {
        VkBuffer intervals, upper, merged;
        VkBuffer records{VK_NULL_HANDLE};  ///< The records (RECORD variants); null: a placeholder.
    };
    /// Pipelines of cascade_: CascadeMode::Intervals, CascadeMode::Merge, then MERGE recording 32-bit / packed records.
    enum : std::size_t { kVariantRecord32 = 2, kVariantRecord24 = 3 };
    /// Records the level's dispatches (split by the workgroup limit and the cap), copies `output`
    /// back and returns its bytes.
    [[nodiscard]] VulkanExpected<std::vector<std::byte>> run(std::size_t variant, std::uint32_t level,
                                                             std::uint32_t probe_first, std::uint32_t probe_count,
                                                             std::uint64_t threads_per_probe, const Bindings& bindings,
                                                             const Buffer& output) const;

    VulkanContext context_;
    KernelPipelines cascade_;  ///< cascade.comp: one variant per CascadeMode (no record cache), then RECORD ones.
    DescriptorPool pool_;
    // Bound to the bindings a mode does not use. Read and write bindings get different buffers: the
    // shader declares both, so synchronization validation treats them as accessed, and one buffer
    // read by a dispatch and written by the next would be a hazard.
    Buffer dummy_read_;
    Buffer dummy_write_;
    Buffer dummy_mask_;  ///< Binding 16 (read-write) alone.
    KernelPipelines reference_;  ///< dense_gather.comp
    DescriptorPool ref_pool_;
    std::vector<cascade::GpuDenseSample> luxel_samples_;  // per scene luxel (chart kNoChart: none)

    std::optional<StorageBuffer> nodes_, triangles_, source_;
    std::optional<CascadeUpload> upload_;
    std::uint32_t dispatch_cap_{0};
};

}  // namespace hlradc::baker
