#pragma once

// Internal: the device buffers and descriptor sets of one GI bake (VkBakerLight.cpp): uploads, the
// direct / source / output / per-cell buffers, two merged buffers (by level parity), the
// optional record cache, the readbacks, and the sets that bind them to the direct, cascade and
// composition kernels.

#include "DirectPass.h"

#include <baker/CascadeResources.h>
#include <baker/KernelPipelines.h>
#include <baker/VkBaker.h>
#include <baker/VulkanResources.h>
#include <baker/kernels/CascadeKernel.h>

#include <bvh/BvhTypes.h>
#include <cascade/CascadeLayout.h>
#include <scene/BakeScene.h>
#include <scene/BakeResult.h>

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <vector>

namespace hlradc::baker {

struct BakeBuffers {
    StorageBuffer nodes, triangles, luxels, lights, probe_of_sample;
    DirectEmitters emitters;  ///< The texture lights of the direct pass.
    StorageBuffer shading;    ///< Shading normals per sample (the direct pass's receiver cosines).
    CascadeUpload cascade;
    Buffer direct;   ///< E_direct per sample.
    Buffer source;   ///< E_src per sample (the bounce source).
    Buffer composed; ///< The final composition (E_direct + E_ind + ambient).
    Buffer indirect; ///< E_ind per level-0 cell.
    /// Placeholders for the bindings a mode does not use; read and write bindings get different
    /// buffers (both are declared, so synchronization validation sees them as accessed).
    Buffer dummy_read, dummy_write;
    /// The read mask's placeholder (binding 16 is read-write: atomics), bound nowhere else.
    Buffer dummy_mask;
    std::vector<Buffer> merged;                    ///< By level parity: level n >= 1 writes merged[n % 2] (M14 1.1).
    std::vector<std::optional<Buffer>> segment_records;  ///< Per level: its record cache, if cached.
    bool primitive_records_packed{false};  ///< 24-bit records (cascade_merge_variant).
    /// Shading records (VkBakerSettings::shading_records; milestone 25 C2): every hit shaded through a 32-bit record;
    /// off when the scene does not fit them (pack_record_luxels). record_luxels: binding 17 (a placeholder when off).
    bool shading_records{false};
    StorageBuffer record_luxels;
    /// Unread upper outputs skipped (VkBakerSettings::skip_unread_outputs; speed plan S2; kCascadeReadOutputsConstantId):
    /// on when every level is cached and these buffers could be allocated. Per level n >= 1 its output
    /// list (level-local outputs some lower merge reads, ascending) and its read mask (a bit per
    /// output, set by the record pass of level n - 1); one host copy of a mask and one staging list.
    bool read_outputs{false};
    std::vector<std::optional<Buffer>> read_list;
    std::vector<std::optional<Buffer>> read_mask;
    std::optional<Buffer> read_mask_readback;
    std::optional<Buffer> list_upload;
    Buffer readback;        ///< Of `composed`.
    Buffer stats_readback;  ///< Of `indirect` (the convergence statistics).
    std::uint64_t luxel_bytes{0};  ///< vec4 per sample.
    std::uint64_t cell_bytes{0};   ///< vec4 per cell (at least 16).
    std::size_t cell_count{0};
};

/// Allocates and uploads everything a GI bake of `scene` reads or writes, each storage buffer
/// checked against the per-buffer limits first (a clean, named OutOfMemory). The record cache
/// (settings.record_cache_bytes, 2+ bounces) is allocated after every required buffer: the levels that
/// save the most tracing (baker::choose_cached_levels) within the budget, a quarter of the largest
/// device-local heap and the per-buffer limits, those whose allocation succeeds (top-down);
/// `stats.cached_levels` / `record_cache_bytes` / `primitive_records_packed` record it.
[[nodiscard]] std::expected<BakeBuffers, scene::BakeError> allocate_gi_buffers(const VulkanContext& context,
                                                                           const scene::BakeScene& scene,
                                                                           const cascade::CascadeLayout& layout,
                                                                           const bvh::Bvh& bvh, const VkBakerSettings& settings,
                                                                           VkBakeStats& stats);

struct BakeDescriptorSets {
    DescriptorPool direct_pool, cascade_pool, compose_pool;
    VkDescriptorSet direct{};              ///< direct_lighting -> E_direct
    std::vector<VkDescriptorSet> levels;   ///< cascade per level (upper merged in, own output out)
    VkDescriptorSet compose_source{};      ///< compose -> E_src
    VkDescriptorSet compose_output{};      ///< compose -> output
};

/// The extra buffers and descriptor sets of a gather that shares `styles` lightstyles (milestone 13):
/// E_direct and E_src of every style interleaved (element i of style s at i * styles + s), the
/// per-cell E_ind and the merged radiance of every level the same way, and the sets that bind them
/// to the batched cascade kernel, the composition kernel and the style packer. The per-style
/// scratch (BakeBuffers::direct, source, output) and the reconstruction stay the single-style ones.
struct BatchBuffers {
    std::uint32_t styles{0};  ///< Capacity: a chunk of 2..styles styles runs in these buffers.
    std::uint64_t bytes{0};  ///< Device memory of the batch buffers (VkBakeStats::batch_bytes).
    Buffer direct, source, indirect;
    Buffer indirect_readback;  ///< Host copy of `indirect` (the last bounce's per-style statistics).
    std::vector<Buffer> merged;  ///< By level parity, interleaved.
    DescriptorPool cascade_pool, compose_pool, interleave_pool;
    std::vector<VkDescriptorSet> levels;  ///< The batched cascade set per level.
    VkDescriptorSet compose_source{};     ///< compose: batch direct + indirect -> BakeBuffers::source
    VkDescriptorSet compose_output{};     ///< ... -> BakeBuffers::output
    VkDescriptorSet interleave_direct{};        ///< style_interleave: BakeBuffers::direct -> batch direct
    VkDescriptorSet interleave_direct_source{}; ///< BakeBuffers::direct -> batch source (E_src = E_direct)
    VkDescriptorSet interleave_source{};        ///< BakeBuffers::source -> batch source
    /// ao_compose.comp over the batch's direct and indirect (milestone 30), made on first use with -ao.
    std::optional<DescriptorPool> ao_pool;
    VkDescriptorSet ao_compose{};
};

/// The device memory allocate_gi_batch takes for `styles` styles (its buffers; BatchBuffers::bytes).
[[nodiscard]] std::uint64_t gi_batch_bytes(const BakeBuffers& buffers, const cascade::CascadeLayout& layout, std::uint32_t styles);

/// Allocates the batch buffers of `styles` styles over `buffers` (each checked against the device
/// limits first: a clean OutOfMemory the caller answers with a smaller batch) and their sets.
[[nodiscard]] std::expected<BatchBuffers, scene::BakeError> allocate_gi_batch(const VulkanContext& context, const BakeBuffers& buffers,
                                                                       const cascade::CascadeLayout& layout,
                                                                       std::uint32_t styles, const KernelPipelines& cascade,
                                                                       const KernelPipelines& compose,
                                                                       const KernelPipelines& interleave);

/// The cascade.comp bindings of level `n` over `buffers` (its upper level's merged output in, its own out);
/// with `output`, binding 11 is that buffer instead (ao_near.comp's sums, milestone 30).
[[nodiscard]] std::array<BufferBinding, kCascadeBindingCount> level_bindings(const BakeBuffers& buffers, std::uint32_t n,
                                                                        VkBuffer output = VK_NULL_HANDLE);

/// The descriptor sets of a GI bake over `buffers`.
[[nodiscard]] std::expected<BakeDescriptorSets, scene::BakeError> allocate_gi_sets(const VulkanContext& context,
                                                                               const BakeBuffers& buffers,
                                                                               const KernelPipelines& direct,
                                                                               const KernelPipelines& cascade,
                                                                               const KernelPipelines& compose);

}  // namespace hlradc::baker
