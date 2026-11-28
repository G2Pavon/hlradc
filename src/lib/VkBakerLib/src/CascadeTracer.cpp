#include <baker/CascadeTracer.h>
#include <baker/BvhUpload.h>
#include <baker/Submission.h>
#include <baker/Transfer.h>

#include "CommandRecording.h"

#include <cascade/CascadeTwin.h>
#include <scene/GpuPacking.h>

#include <algorithm>
#include <cstring>
#include <string>

namespace hlradc::baker {
namespace {

VulkanExpected<void> check_range(const std::optional<CascadeUpload>& up, std::uint32_t level, std::uint32_t first,
                                 std::uint32_t count, const char* what) {
    if (!up) return vk_invalid(std::string(what) + ": set_scene() has not been called");
    if (level >= up->levels()) return vk_invalid(std::string(what) + ": no level " + std::to_string(level));
    if (first > up->level_probes[level] || count > up->level_probes[level] - first) {
        return vk_invalid(std::string(what) + ": probe range out of bounds");
    }
    return {};
}

}  // namespace

VulkanExpected<CascadeTracer> CascadeTracer::create(const VulkanContext& context) {
    if (context.limits().maxPerStageDescriptorStorageBuffers < kCascadeBindingCount) {
        return vk_invalid("CascadeTracer: the device allows " +
                          std::to_string(context.limits().maxPerStageDescriptorStorageBuffers) +
                          " storage buffers per shader stage, cascade.comp needs " + std::to_string(kCascadeBindingCount));
    }
    std::vector<KernelVariant> modes;  // indexed by CascadeMode, then kVariantRecord32 / kVariantRecord24
    for (const CascadeMode mode : {CascadeMode::Intervals, CascadeMode::Merge}) {
        modes.push_back({{kCascadeModeConstantId, static_cast<std::uint32_t>(mode)}});
    }
    for (const std::uint32_t format : {kCascadeRecords32, kCascadeRecords24}) {
        modes.push_back({{kCascadeModeConstantId, static_cast<std::uint32_t>(CascadeMode::Merge)},
                         {kRecordModeConstantId, static_cast<std::uint32_t>(RecordMode::Record)},
                         {kCascadeRecordPackConstantId, format}});
    }
    auto cascade = KernelPipelines::create(context, kCascadeKernel, modes);
    if (!cascade) return std::unexpected(std::move(cascade.error()));
    auto pool = DescriptorPool::create(context, 1, kCascadeBindingCount);
    if (!pool) return std::unexpected(std::move(pool.error()));
    auto dummy_read = Buffer::create(context, 64, BufferKind::DeviceStorage);
    if (!dummy_read) return std::unexpected(std::move(dummy_read.error()));
    auto dummy_write = Buffer::create(context, 64, BufferKind::DeviceStorage);
    if (!dummy_write) return std::unexpected(std::move(dummy_write.error()));
    auto dummy_mask = Buffer::create(context, 64, BufferKind::DeviceStorage);
    if (!dummy_mask) return std::unexpected(std::move(dummy_mask.error()));
    auto reference = KernelPipelines::create(context, kDenseGatherKernel);
    if (!reference) return std::unexpected(std::move(reference.error()));
    auto ref_pool = DescriptorPool::create(context, 1, kReferenceBindingCount);
    if (!ref_pool) return std::unexpected(std::move(ref_pool.error()));

    return CascadeTracer(context.share(), std::move(*cascade), std::move(*pool), std::move(*dummy_read),
                         std::move(*dummy_write), std::move(*dummy_mask), std::move(*reference),
                         std::move(*ref_pool));
}

VulkanExpected<void> CascadeTracer::set_scene(const scene::BakeScene& scene, const cascade::CascadeLayout& layout,
                                              const bvh::Bvh& bvh) {
    auto upload = upload_cascade(context_, scene, layout, static_cast<std::uint32_t>(bvh.nodes.size()));
    if (!upload) return std::unexpected(std::move(upload.error()));
    auto nodes = upload_bvh_nodes(context_, bvh);
    if (!nodes) return std::unexpected(std::move(nodes.error()));
    auto triangles = upload_array<bvh::GpuTriangle>(context_, bvh.triangles);
    if (!triangles) return std::unexpected(std::move(triangles.error()));
    const std::vector<scene::GpuIrradiance> zero(scene.luxels.size());
    auto source = upload_array<scene::GpuIrradiance>(context_, zero);
    if (!source) return std::unexpected(std::move(source.error()));

    luxel_samples_.clear();
    for (const scene::LuxelSample& l : scene.luxels) luxel_samples_.push_back({l.trace_origin(), l.chart});
    upload_ = std::move(*upload);
    nodes_ = std::move(*nodes);
    triangles_ = std::move(*triangles);
    source_ = std::move(*source);
    return {};
}

VulkanExpected<void> CascadeTracer::set_source_irradiance(std::span<const math::Vec3> irradiance) {
    if (!upload_) return vk_invalid("CascadeTracer::set_source_irradiance: set_scene() has not been called");
    if (irradiance.size() != upload_->base.luxel_count) {
        return vk_invalid("CascadeTracer::set_source_irradiance: " + std::to_string(irradiance.size()) +
                          " values for " + std::to_string(upload_->base.luxel_count) + " luxels");
    }
    const auto packed = scene::pack_irradiance(irradiance);
    auto source = upload_array<scene::GpuIrradiance>(context_, packed);
    if (!source) return std::unexpected(std::move(source.error()));
    source_ = std::move(*source);
    return {};
}

VulkanExpected<std::vector<std::byte>> CascadeTracer::run(std::size_t variant, std::uint32_t level,
                                                          std::uint32_t probe_first, std::uint32_t probe_count,
                                                          std::uint64_t threads_per_probe, const Bindings& b,
                                                          const Buffer& output) const {
    const VkDeviceSize out_bytes = output.size();
    auto readback = Buffer::create(context_, out_bytes, BufferKind::Readback);
    if (!readback) return std::unexpected(std::move(readback.error()));

    if (auto r = pool_.reset(); !r) return std::unexpected(std::move(r.error()));
    const CascadeUpload& up = *upload_;
    const BufferBinding bindings[kCascadeBindingCount] = {
        {nodes_->buffer.handle(), 0, VK_WHOLE_SIZE},          {triangles_->buffer.handle(), 0, VK_WHOLE_SIZE},
        {up.occluder_face->buffer.handle(), 0, VK_WHOLE_SIZE}, {up.faces->buffer.handle(), 0, VK_WHOLE_SIZE},
        {source_->buffer.handle(), 0, VK_WHOLE_SIZE},         {up.charts->buffer.handle(), 0, VK_WHOLE_SIZE},
        {up.probes->buffer.handle(), 0, VK_WHOLE_SIZE},       {up.centers->buffer.handle(), 0, VK_WHOLE_SIZE},
        {up.sub_rays->buffer.handle(), 0, VK_WHOLE_SIZE},     {b.intervals, 0, VK_WHOLE_SIZE},
        {b.upper, 0, VK_WHOLE_SIZE},                          {b.merged, 0, VK_WHOLE_SIZE},
        {b.records != VK_NULL_HANDLE ? b.records : dummy_write_.handle(), 0, VK_WHOLE_SIZE},
        {up.record_offsets->buffer.handle(), 0, VK_WHOLE_SIZE},
        {up.level0_weights->buffer.handle(), 0, VK_WHOLE_SIZE},
        {dummy_read_.handle(), 0, VK_WHOLE_SIZE},   // output list (CASCADE_READ_OUTPUTS only)
        {dummy_mask_.handle(), 0, VK_WHOLE_SIZE},   // read mask (CASCADE_READ_OUTPUTS only), its own placeholder
        {dummy_read_.handle(), 0, VK_WHOLE_SIZE}};  // luxel cells (CASCADE_SHADING only; these variants never shade through records)
    auto set = pool_.allocate(cascade_.set_layout(), bindings);
    if (!set) return std::unexpected(std::move(set.error()));

    CascadePushConstants push = level_push(up, level);
    push.output_probe_first = probe_first;

    // Probes per dispatch: the device's workgroup-count limit (and the test cap).
    const std::uint64_t max_threads =
        static_cast<std::uint64_t>(context_.limits().maxComputeWorkGroupCount[0]) * kCascadeWorkgroupSize;
    std::uint64_t per_dispatch = std::max<std::uint64_t>(1, max_threads / threads_per_probe);
    if (dispatch_cap_ != 0) per_dispatch = std::min<std::uint64_t>(per_dispatch, dispatch_cap_);

    const VkBuffer output_handle = output.handle();
    const VkBuffer readback_handle = readback->handle();
    const VkDescriptorSet descriptor_set = *set;
    auto done = run_commands(context_, [&](VkCommandBuffer cb) {
        record_uploads_visible(cb);
        cascade_.bind(cb, descriptor_set, variant);
        for_each_chunk(0, probe_count, per_dispatch, [&](std::uint64_t first, std::uint64_t count) {
            CascadePushConstants chunk = push;
            chunk.probe_first = probe_first + static_cast<std::uint32_t>(first);
            chunk.probe_count = static_cast<std::uint32_t>(count);
            cascade_.push(cb, chunk);
            cascade_.dispatch(cb, chunk.probe_count * threads_per_probe);
        });
        record_readback(cb, output_handle, readback_handle, out_bytes);
    });
    if (!done) return std::unexpected(std::move(done.error()));
    const std::span<const std::byte> bytes = readback->mapped();
    return std::vector<std::byte>(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(out_bytes));
}

VulkanExpected<std::vector<cascade::GpuTracedSegment>> CascadeTracer::trace_intervals(std::uint32_t level,
                                                                                      std::uint32_t probe_first,
                                                                                      std::uint32_t probe_count) const {
    if (auto r = check_range(upload_, level, probe_first, probe_count, "CascadeTracer::trace_intervals"); !r) {
        return std::unexpected(r.error());
    }
    if (probe_count == 0) return std::vector<cascade::GpuTracedSegment>{};

    const std::uint64_t slots_per_probe = static_cast<std::uint64_t>(cascade::bins_at(level)) * 4u;
    const std::uint64_t out_bytes = slots_per_probe * probe_count * sizeof(cascade::GpuTracedSegment);
    if (out_bytes > context_.limits().maxStorageBufferRange) {
        return vk_invalid("CascadeTracer::trace_intervals: the output exceeds maxStorageBufferRange; trace fewer probes");
    }
    auto output = Buffer::create(context_, out_bytes, BufferKind::DeviceStorage);
    if (!output) return std::unexpected(std::move(output.error()));

    const Bindings b{output->handle(), dummy_read_.handle(), dummy_write_.handle()};
    auto bytes = run(static_cast<std::size_t>(CascadeMode::Intervals), level, probe_first, probe_count, slots_per_probe, b, *output);
    if (!bytes) return std::unexpected(std::move(bytes.error()));
    std::vector<cascade::GpuTracedSegment> out(bytes->size() / sizeof(cascade::GpuTracedSegment));
    std::memcpy(out.data(), bytes->data(), out.size() * sizeof(cascade::GpuTracedSegment));
    return out;
}

VulkanExpected<std::vector<math::Vec3>> CascadeTracer::merge_level(std::uint32_t level, std::span<const math::Vec3> upper,
                                                                   std::uint32_t probe_first,
                                                                   std::uint32_t probe_count) const {
    if (auto r = check_range(upload_, level, probe_first, probe_count, "CascadeTracer::merge_level"); !r) {
        return std::unexpected(r.error());
    }
    if (probe_count == 0) return std::vector<math::Vec3>{};

    const std::uint64_t outputs_per_probe = cascade::merge_outputs_per_probe(level);
    const std::uint64_t out_bytes = outputs_per_probe * probe_count * sizeof(scene::GpuIrradiance);
    if (out_bytes > context_.limits().maxStorageBufferRange) {
        return vk_invalid("CascadeTracer::merge_level: the output exceeds maxStorageBufferRange; merge fewer probes");
    }
    auto output = Buffer::create(context_, out_bytes, BufferKind::DeviceStorage);
    if (!output) return std::unexpected(std::move(output.error()));
    const auto packed_upper = scene::pack_irradiance(upper);
    auto upper_buffer = upload_array<scene::GpuIrradiance>(context_, packed_upper);
    if (!upper_buffer) return std::unexpected(std::move(upper_buffer.error()));

    const Bindings b{dummy_write_.handle(), upper_buffer->buffer.handle(), output->handle()};
    auto bytes = run(static_cast<std::size_t>(CascadeMode::Merge), level, probe_first, probe_count, outputs_per_probe, b, *output);
    if (!bytes) return std::unexpected(std::move(bytes.error()));
    auto values = scene::unpack_irradiance(std::span<const std::byte>(*bytes));
    if (!values) return vk_invalid("CascadeTracer::merge_level: bad readback size");
    return std::move(*values);
}

VulkanExpected<std::vector<std::uint32_t>> CascadeTracer::record_level(std::uint32_t level, std::span<const math::Vec3> upper,
                                                                       bool packed) const {
    if (auto r = check_range(upload_, level, 0, 0, "CascadeTracer::record_level"); !r) return std::unexpected(r.error());
    const std::uint32_t probes = upload_->level_probes[level];
    const std::uint64_t records = upload_->level_records[level];
    if (probes == 0 || records == 0) return std::vector<std::uint32_t>{};
    if (packed && !upload_->record_offsets_grouped) return vk_invalid("CascadeTracer::record_level: the record offsets cannot be packed");
    const std::uint64_t record_bytes = hit_record_bytes(records, packed);
    const std::uint64_t outputs_per_probe = cascade::merge_outputs_per_probe(level);
    const std::uint64_t merged_bytes = outputs_per_probe * probes * sizeof(scene::GpuIrradiance);
    if (record_bytes > context_.limits().maxStorageBufferRange || merged_bytes > context_.limits().maxStorageBufferRange) {
        return vk_invalid("CascadeTracer::record_level: the level exceeds maxStorageBufferRange");
    }
    auto merged = Buffer::create(context_, merged_bytes, BufferKind::DeviceStorage);
    if (!merged) return std::unexpected(std::move(merged.error()));
    auto record_buffer = Buffer::create(context_, record_bytes, BufferKind::DeviceStorage);
    if (!record_buffer) return std::unexpected(std::move(record_buffer.error()));
    const auto packed_upper = scene::pack_irradiance(upper);
    auto upper_buffer = upload_array<scene::GpuIrradiance>(context_, packed_upper);
    if (!upper_buffer) return std::unexpected(std::move(upper_buffer.error()));

    const Bindings b{dummy_write_.handle(), upper_buffer->buffer.handle(), merged->handle(), record_buffer->handle()};
    auto bytes = run(packed ? kVariantRecord24 : kVariantRecord32, level, 0, probes, outputs_per_probe, b, *record_buffer);
    if (!bytes) return std::unexpected(std::move(bytes.error()));
    std::vector<std::uint32_t> words(bytes->size() / sizeof(std::uint32_t));
    std::memcpy(words.data(), bytes->data(), words.size() * sizeof(std::uint32_t));
    return words;
}

VulkanExpected<std::vector<math::Vec3>> CascadeTracer::dense_gather_at(std::span<const cascade::GpuDenseSample> samples,
                                                                           std::uint32_t phi_bins, std::uint32_t z_bins,
                                                                           std::span<const math::Vec3> shading_normals) const {
    if (!upload_) return vk_invalid("CascadeTracer::dense_gather: set_scene() has not been called");
    if (phi_bins == 0 || z_bins == 0) return vk_invalid("CascadeTracer::dense_gather: empty hemisphere");
    if (samples.empty()) return std::vector<math::Vec3>{};
    const CascadeUpload& up = *upload_;
    for (std::size_t k = 0; k < samples.size(); ++k) {
        if (samples[k].chart >= up.charts->element_count) {
            return vk_invalid("CascadeTracer::dense_gather: sample " + std::to_string(k) + " has no chart");
        }
    }
    if (!shading_normals.empty() && shading_normals.size() != samples.size()) {
        return vk_invalid("CascadeTracer::dense_gather: one shading normal per sample");
    }
    std::vector<scene::GpuShadingNormal> normals(samples.size(), scene::GpuShadingNormal{math::Vec3{}, 0.0f});  // zero: flat
    for (std::size_t k = 0; k < shading_normals.size(); ++k) normals[k].normal = shading_normals[k];
    std::vector<cascade::GpuDirection> directions;
    for (const auto& d : cascade::stratified_hemisphere(phi_bins, z_bins)) directions.push_back({d.local, d.weight});

    const std::uint64_t rows = static_cast<std::uint64_t>(samples.size()) * z_bins;
    const std::uint64_t row_bytes = rows * sizeof(scene::GpuIrradiance);
    if (row_bytes > context_.limits().maxStorageBufferRange) {
        return vk_invalid("CascadeTracer::dense_gather: too many samples at once");
    }
    auto sample_buffer = upload_array<cascade::GpuDenseSample>(context_, samples);
    if (!sample_buffer) return std::unexpected(std::move(sample_buffer.error()));
    auto normal_buffer = upload_array<scene::GpuShadingNormal>(context_, normals);
    if (!normal_buffer) return std::unexpected(std::move(normal_buffer.error()));
    auto direction_buffer = upload_array<cascade::GpuDirection>(context_, directions);
    if (!direction_buffer) return std::unexpected(std::move(direction_buffer.error()));
    auto output = Buffer::create(context_, row_bytes, BufferKind::DeviceStorage);
    if (!output) return std::unexpected(std::move(output.error()));
    auto readback = Buffer::create(context_, row_bytes, BufferKind::Readback);
    if (!readback) return std::unexpected(std::move(readback.error()));

    if (auto r = ref_pool_.reset(); !r) return std::unexpected(std::move(r.error()));
    const BufferBinding bindings[kReferenceBindingCount] = {
        {nodes_->buffer.handle(), 0, VK_WHOLE_SIZE},           {triangles_->buffer.handle(), 0, VK_WHOLE_SIZE},
        {up.occluder_face->buffer.handle(), 0, VK_WHOLE_SIZE}, {up.faces->buffer.handle(), 0, VK_WHOLE_SIZE},
        {source_->buffer.handle(), 0, VK_WHOLE_SIZE},          {up.charts->buffer.handle(), 0, VK_WHOLE_SIZE},
        {sample_buffer->buffer.handle(), 0, VK_WHOLE_SIZE},    {direction_buffer->buffer.handle(), 0, VK_WHOLE_SIZE},
        {output->handle(), 0, VK_WHOLE_SIZE},                  {normal_buffer->buffer.handle(), 0, VK_WHOLE_SIZE}};
    auto set = ref_pool_.allocate(reference_.set_layout(), bindings);
    if (!set) return std::unexpected(std::move(set.error()));

    DenseGatherPushConstants push;
    push.phi_bins = phi_bins;
    push.z_bins = z_bins;
    push.node_count = up.base.node_count;
    push.face_count = up.base.face_count;
    push.occluder_face_count = up.base.occluder_face_count;
    push.luxel_count = up.base.luxel_count;
    for (std::size_t c = 0; c < 4; ++c) push.sky_radiance[c] = up.base.sky_radiance[c];
    const std::uint64_t max_threads =
        static_cast<std::uint64_t>(context_.limits().maxComputeWorkGroupCount[0]) * kDenseGatherWorkgroupSize;
    const std::uint64_t per_dispatch = std::max<std::uint64_t>(1, max_threads / z_bins);

    // Bounded submissions: one long submission trips the driver's watchdog, and RADV then resets
    // only the compute queue, without reporting any error (the results silently stay zero).
    constexpr std::uint64_t kRaysPerSubmission = 4'000'000;
    const std::uint64_t rays_per_sample = static_cast<std::uint64_t>(phi_bins) * z_bins;
    const std::uint64_t per_submission = std::max<std::uint64_t>(1, kRaysPerSubmission / rays_per_sample);

    const VkDescriptorSet descriptor_set = *set;
    const VkBuffer output_handle = output->handle();
    const VkBuffer readback_handle = readback->handle();
    for (std::uint64_t begin = 0; begin < samples.size(); begin += per_submission) {
        const std::uint64_t end = std::min<std::uint64_t>(samples.size(), begin + per_submission);
        auto done = run_commands(context_, [&](VkCommandBuffer cb) {
            record_after_previous_work(cb);
            reference_.bind(cb, descriptor_set);
            for_each_chunk(begin, end, per_dispatch, [&](std::uint64_t first, std::uint64_t count) {
                DenseGatherPushConstants chunk = push;
                chunk.sample_first = static_cast<std::uint32_t>(first);
                chunk.sample_count = static_cast<std::uint32_t>(count);
                reference_.push(cb, chunk);
                reference_.dispatch(cb, static_cast<std::uint64_t>(chunk.sample_count) * z_bins);
            });
        });
        if (!done) return std::unexpected(std::move(done.error()));
    }
    auto done = run_commands(context_, [&](VkCommandBuffer cb) {
        record_after_previous_work(cb);
        record_copy_to_host(cb, output_handle, readback_handle, row_bytes);
    });
    if (!done) return std::unexpected(std::move(done.error()));

    const auto row_values = scene::unpack_irradiance(std::span<const std::byte>(readback->mapped()).first(row_bytes));
    if (!row_values) return vk_invalid("CascadeTracer::dense_gather: bad readback size");
    std::vector<math::Vec3> out;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        double sum[3] = {0.0, 0.0, 0.0};
        for (std::uint32_t r = 0; r < z_bins; ++r) {
            for (std::size_t c = 0; c < 3; ++c) sum[c] += static_cast<double>((*row_values)[i * z_bins + r][c]);
        }
        out.push_back(math::Vec3{static_cast<float>(sum[0]), static_cast<float>(sum[1]), static_cast<float>(sum[2])});
    }
    return out;
}

VulkanExpected<std::vector<math::Vec3>> CascadeTracer::dense_gather(std::span<const std::uint32_t> luxels,
                                                                        std::uint32_t phi_bins,
                                                                        std::uint32_t z_bins) const {
    if (!upload_) return vk_invalid("CascadeTracer::dense_gather: set_scene() has not been called");
    std::vector<cascade::GpuDenseSample> samples;
    for (const std::uint32_t l : luxels) {
        if (l >= luxel_samples_.size()) return vk_invalid("CascadeTracer::dense_gather: luxel " + std::to_string(l) + " is unknown");
        samples.push_back(luxel_samples_[l]);
    }
    return dense_gather_at(samples, phi_bins, z_bins);
}

}  // namespace hlradc::baker
