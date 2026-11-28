#pragma once

#include <baker/KernelPipelines.h>
#include <baker/VulkanResources.h>
#include <baker/kernels/TraversalKernel.h>

#include <bvh/BvhTypes.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace hlradc::baker {

/// Runs a built BVH on the GPU: upload once with set_bvh(), then trace() batches of rays.
/// The kernel is a port of bvh::nearest_hit / bvh::occluded, so results match the CPU twin.
class BvhTracer {
public:
    /// Creates the pipelines (one per TraversalMode) from the embedded bvh_traverse_test shader.
    [[nodiscard]] static VulkanExpected<BvhTracer> create(const VulkanContext& context);

    BvhTracer(BvhTracer&&) noexcept = default;
    BvhTracer& operator=(BvhTracer&&) noexcept = default;
    BvhTracer(const BvhTracer&) = delete;
    BvhTracer& operator=(const BvhTracer&) = delete;
    ~BvhTracer() = default;

    /// Uploads the nodes and triangles to device-local storage. An empty BVH is allowed: it is
    /// stored as one dummy element each and every ray then misses.
    [[nodiscard]] VulkanExpected<void> set_bvh(const bvh::Bvh& bvh);

    [[nodiscard]] std::size_t node_count() const noexcept { return node_count_; }
    [[nodiscard]] std::size_t triangle_count() const noexcept { return triangle_count_; }
    [[nodiscard]] bool has_bvh() const noexcept { return nodes_.has_value(); }

    /// Caps the rays per vkCmdDispatch (0, the default, means "as many as the device allows").
    /// A batch larger than the cap is split into several dispatches inside one submission; the
    /// result is identical. Mainly lets tests exercise the multi-dispatch path with small batches.
    void limit_rays_per_dispatch(std::uint32_t rays) noexcept { dispatch_cap_ = rays; }

    /// Traces `rays` and returns one GpuHit per ray, in order. Large batches are split into
    /// several dispatches to respect the device's workgroup-count limit.
    [[nodiscard]] VulkanExpected<std::vector<bvh::GpuHit>> trace(std::span<const bvh::GpuRay> rays,
                                                                 TraversalMode mode) const;

private:
    BvhTracer(VulkanContext context, KernelPipelines kernel, DescriptorPool pool)
        : context_(std::move(context)), kernel_(std::move(kernel)), pool_(std::move(pool)) {}

    VulkanContext context_;
    KernelPipelines kernel_;  ///< One variant per TraversalMode.
    DescriptorPool pool_;

    std::optional<StorageBuffer> nodes_;
    std::optional<StorageBuffer> triangles_;
    std::size_t node_count_{0};
    std::size_t triangle_count_{0};
    std::uint32_t dispatch_cap_{0};
};

}  // namespace hlradc::baker
