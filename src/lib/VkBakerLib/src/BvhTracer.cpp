#include <baker/BvhTracer.h>
#include <baker/BvhUpload.h>
#include <baker/Submission.h>
#include <baker/Transfer.h>

#include "CommandRecording.h"

#include <algorithm>
#include <cstring>

namespace hlradc::baker {

VulkanExpected<BvhTracer> BvhTracer::create(const VulkanContext& context) {
    std::vector<KernelVariant> modes;  // indexed by TraversalMode
    for (const TraversalMode mode : {TraversalMode::Nearest, TraversalMode::Occlusion}) {
        modes.push_back({{kTraversalModeConstantId, static_cast<std::uint32_t>(mode)}});
    }
    auto kernel = KernelPipelines::create(context, kTraversalKernel, modes);
    if (!kernel) return std::unexpected(std::move(kernel.error()));
    auto pool = DescriptorPool::create(context, 1, kTraversalKernel.binding_count);
    if (!pool) return std::unexpected(std::move(pool.error()));
    return BvhTracer(context.share(), std::move(*kernel), std::move(*pool));
}

VulkanExpected<void> BvhTracer::set_bvh(const bvh::Bvh& bvh) {
    auto nodes = upload_bvh_nodes(context_, bvh);
    if (!nodes) return std::unexpected(std::move(nodes.error()));
    auto triangles = upload_array<bvh::GpuTriangle>(context_, bvh.triangles);
    if (!triangles) return std::unexpected(std::move(triangles.error()));

    nodes_ = std::move(*nodes);
    triangles_ = std::move(*triangles);
    node_count_ = bvh.nodes.size();
    triangle_count_ = bvh.triangles.size();
    return {};
}

VulkanExpected<std::vector<bvh::GpuHit>> BvhTracer::trace(std::span<const bvh::GpuRay> rays, TraversalMode mode) const {
    if (!nodes_ || !triangles_) return vk_invalid("BvhTracer::trace: set_bvh() has not been called");
    if (rays.empty()) return std::vector<bvh::GpuHit>{};

    const VkPhysicalDeviceLimits& limits = context_.limits();
    const std::uint64_t ray_bytes = static_cast<std::uint64_t>(rays.size()) * sizeof(bvh::GpuRay);
    const std::uint64_t hit_bytes = static_cast<std::uint64_t>(rays.size()) * sizeof(bvh::GpuHit);
    if (rays.size() > 0xFFFFFFFFull || ray_bytes > limits.maxStorageBufferRange || hit_bytes > limits.maxStorageBufferRange) {
        return vk_invalid("BvhTracer::trace: " + std::to_string(rays.size()) +
                          " rays exceed the device's maxStorageBufferRange of " + std::to_string(limits.maxStorageBufferRange) +
                          " bytes; trace in smaller batches");
    }

    auto ray_buffer = upload_array<bvh::GpuRay>(context_, rays);
    if (!ray_buffer) return std::unexpected(std::move(ray_buffer.error()));
    auto hit_buffer = Buffer::create(context_, hit_bytes, BufferKind::DeviceStorage);
    if (!hit_buffer) return std::unexpected(std::move(hit_buffer.error()));
    auto readback = Buffer::create(context_, hit_bytes, BufferKind::Readback);
    if (!readback) return std::unexpected(std::move(readback.error()));

    // One descriptor set per call: the pool holds a single set and is reset every time.
    if (auto r = pool_.reset(); !r) return std::unexpected(std::move(r.error()));
    const BufferBinding bindings[] = {{nodes_->buffer.handle(), 0, VK_WHOLE_SIZE},
                                                   {triangles_->buffer.handle(), 0, VK_WHOLE_SIZE},
                                                   {ray_buffer->buffer.handle(), 0, VK_WHOLE_SIZE},
                                                   {hit_buffer->handle(), 0, VK_WHOLE_SIZE}};
    auto set = pool_.allocate(kernel_.set_layout(), bindings);
    if (!set) return std::unexpected(std::move(set.error()));

    std::uint64_t max_per_dispatch =
        static_cast<std::uint64_t>(limits.maxComputeWorkGroupCount[0]) * kTraversalWorkgroupSize;
    if (dispatch_cap_ != 0) max_per_dispatch = std::min<std::uint64_t>(max_per_dispatch, dispatch_cap_);
    const VkBuffer hits_handle = hit_buffer->handle();
    const VkBuffer readback_handle = readback->handle();
    const VkDescriptorSet descriptor_set = *set;

    auto done = run_commands(context_, [&](VkCommandBuffer cb) {
        record_uploads_visible(cb);  // everything uploaded by earlier submissions
        kernel_.bind(cb, descriptor_set, static_cast<std::size_t>(mode));
        for_each_chunk(0, rays.size(), max_per_dispatch, [&](std::uint64_t first, std::uint64_t count) {
            TraversalPushConstants push;
            push.ray_offset = static_cast<std::uint32_t>(first);
            push.ray_count = static_cast<std::uint32_t>(count);
            push.node_count = static_cast<std::uint32_t>(node_count_);
            push.triangle_count = static_cast<std::uint32_t>(triangle_count_);
            kernel_.push(cb, push);
            kernel_.dispatch(cb, push.ray_count);
        });
        record_readback(cb, hits_handle, readback_handle, hit_bytes);
    });
    if (!done) return std::unexpected(std::move(done.error()));

    std::vector<bvh::GpuHit> hits(rays.size());
    std::memcpy(hits.data(), readback->mapped().data(), static_cast<std::size_t>(hit_bytes));
    return hits;
}

}  // namespace hlradc::baker
