#include "RecordPass.h"

#include "CommandRecording.h"

#include <baker/CascadeResources.h>
#include <baker/kernels/CascadeKernel.h>

#include <cascade/CascadeParams.h>
#include <cascade/CascadeTwin.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <span>

namespace hlradc::baker {

namespace {

/// The record pass of level `n` in submissions of at most `budget` segments (whole probes).
std::vector<RecordProbeRange> record_probe_ranges(const BakeBuffers& b, std::uint32_t n, std::uint64_t budget) {
    const CascadeUpload& up = b.cascade;
    const std::uint64_t probes = up.level_probes[n];
    const std::uint64_t total = up.level_records[n];
    const auto first_of = [&](std::uint64_t p) -> std::uint64_t { return p < probes ? up.record_first[up.level_base[n] + p] : total; };
    std::vector<RecordProbeRange> chunks;
    bool cleared = !b.primitive_records_packed;
    for (std::uint64_t begin = 0; begin < probes;) {
        std::uint64_t end = begin + 1;
        while (end < probes && first_of(end + 1) - first_of(begin) <= budget) ++end;
        const std::uint64_t record_begin = first_of(begin), record_end = first_of(end);
        if (record_end > record_begin || !cleared) {
            chunks.push_back(RecordProbeRange{n, begin, end, record_begin, record_end, !cleared});
            cleared = true;
        }
        begin = end;
    }
    return chunks;
}

/// Records one chunk of the record pass, in dispatches of at most `per_dispatch` invocations.
void record_record_chunk(VkCommandBuffer cb, const KernelPipelines& record_kernel, const BakeBuffers& b, VkDescriptorSet level_set,
                         const RecordProbeRange& c, std::uint64_t per_dispatch) {
    const CascadePushConstants push = level_push(b.cascade, c.level);
    record_after_previous_work(cb);
    if (c.clear) {
        vkCmdFillBuffer(cb, b.segment_records[c.level]->handle(), 0, VK_WHOLE_SIZE, 0);
        record_after_previous_work(cb);  // the fill before the kernel's writes
    }
    record_kernel.bind(cb, level_set, cascade_record_variant(b.primitive_records_packed, false, b.shading_records));
    for_each_chunk(c.record_begin, c.record_end, per_dispatch, [&](std::uint64_t first, std::uint64_t count) {
        CascadePushConstants chunk = push;
        chunk.probe_first = static_cast<std::uint32_t>(c.probe_begin);
        chunk.probe_count = static_cast<std::uint32_t>(c.probe_end - c.probe_begin);
        chunk.output_probe_first = static_cast<std::uint32_t>(first);  // RECORD_ONLY: the first record
        chunk.luxel_count = static_cast<std::uint32_t>(count);         // ... and the records
        record_kernel.push(cb, chunk);
        record_kernel.dispatch(cb, count);
    });
}

}  // namespace

std::expected<double, scene::BakeError> record_level(TimedSubmitter& gpu, const KernelPipelines& record_kernel, const BakeBuffers& b,
                                                     VkDescriptorSet level_set, std::uint32_t n, std::uint64_t budget,
                                                     std::uint64_t per_dispatch) {
    double ms = 0.0;
    for (const RecordProbeRange& c : record_probe_ranges(b, n, budget)) {
        auto done = gpu.submit([&](VkCommandBuffer cb) { record_record_chunk(cb, record_kernel, b, level_set, c, per_dispatch); });
        if (!done) return std::unexpected(done.error());
        ms += *done;
    }
    return ms;
}

RecordPass::RecordPass(const KernelPipelines& kernel, BakeBuffers& b, const BakeDescriptorSets& sets, const std::vector<bool>& recorded,
           std::vector<std::uint64_t>& read_list_sizes, TimedSubmitter& gpu, VkBakeStats& stats, std::uint64_t budget,
           std::uint64_t per_dispatch)
    : kernel_(kernel), b_(b), sets_(sets), read_list_sizes_(read_list_sizes), gpu_(gpu), stats_(stats), budget_(budget), per_dispatch_(per_dispatch) {
    const std::uint32_t levels = b.cascade.levels();
    levels_.assign(levels, false);
    for (std::uint32_t n = 0; n < levels; ++n) levels_[n] = b.segment_records[n].has_value() && !recorded[n];
}

std::uint64_t RecordPass::per_output_slots(std::uint32_t n) const {
    return std::uint64_t{cascade::kBranching} * read_mask_slots_per_bin(level_push(b_.cascade, n).rays_per_bin);
}

std::vector<RecordSubmission> RecordPass::items(std::uint32_t n) const {
    std::vector<RecordSubmission> plan;
    if (b_.read_outputs && n >= 1) {
        const std::uint64_t per_output = per_output_slots(n);
        const std::uint64_t per_submission = std::max<std::uint64_t>(1, budget_ / per_output);
        for (std::uint64_t e = 0; e < read_list_sizes_[n]; e += per_submission) {
            RecordSubmission item;
            item.chunk.level = n;
            item.chunk.clear = e == 0 && b_.primitive_records_packed;
            item.has_read_list = true;
            item.entry_begin = e;
            item.entry_end = std::min(read_list_sizes_[n], e + per_submission);
            plan.push_back(item);
        }
    } else {
        for (const RecordProbeRange& c : record_probe_ranges(b_, n, budget_)) plan.push_back(RecordSubmission{c});
    }
    if (b_.read_outputs && plan.empty()) plan.push_back(RecordSubmission{RecordProbeRange{n}});  // the list and mask steps alone
    plan.front().first = true;
    plan.back().last = true;
    return plan;
}

std::uint64_t RecordPass::mask_bytes(std::uint32_t n) const {
    const std::uint64_t outputs = std::uint64_t{b_.cascade.level_probes[n]} * cascade::merge_outputs_per_probe(n);
    return (outputs + 31) / 32 * sizeof(std::uint32_t);
}

void RecordPass::record(VkCommandBuffer cb, const RecordSubmission& item) const {
    const std::uint32_t n = item.chunk.level;
    const bool above = n + 1 < levels_.size();
    if (!b_.read_outputs) {
        record_record_chunk(cb, kernel_, b_, sets_.levels[n], item.chunk, per_dispatch_);
        return;
    }
    record_after_previous_work(cb);
    if (item.first) {
        if (item.has_read_list && read_list_sizes_[n] > 0) {
            VkBufferCopy region{};
            region.size = read_list_sizes_[n] * sizeof(std::uint32_t);
            vkCmdCopyBuffer(cb, b_.list_upload->handle(), b_.read_list[n]->handle(), 1, &region);
        }
        if (above) vkCmdFillBuffer(cb, b_.read_mask[n + 1]->handle(), 0, VK_WHOLE_SIZE, 0);
    }
    if (item.chunk.clear) vkCmdFillBuffer(cb, b_.segment_records[n]->handle(), 0, VK_WHOLE_SIZE, 0);
    record_after_previous_work(cb);  // the copy and fills before the kernel
    kernel_.bind(cb, sets_.levels[n], cascade_record_variant(b_.primitive_records_packed, true, b_.shading_records));
    CascadePushConstants push = level_push(b_.cascade, n);
    if (item.has_read_list) {
        const std::uint64_t per_output = per_output_slots(n);
        for_each_chunk(item.entry_begin, item.entry_end, std::max<std::uint64_t>(1, per_dispatch_ / per_output),
                       [&](std::uint64_t first, std::uint64_t count) {
                           push.output_probe_first = static_cast<std::uint32_t>(first);  // the first listed output
                           push.luxel_count = static_cast<std::uint32_t>(count * per_output);  // its slots
                           kernel_.push(cb, push);
                           kernel_.dispatch(cb, count * per_output);
                       });
    } else {
        const RecordProbeRange& c = item.chunk;
        for_each_chunk(c.record_begin, c.record_end, per_dispatch_, [&](std::uint64_t first, std::uint64_t count) {
            push.probe_first = static_cast<std::uint32_t>(c.probe_begin);
            push.probe_count = static_cast<std::uint32_t>(c.probe_end - c.probe_begin);
            push.output_probe_first = static_cast<std::uint32_t>(first);
            push.luxel_count = static_cast<std::uint32_t>(count);
            kernel_.push(cb, push);
            kernel_.dispatch(cb, count);
        });
    }
    if (item.last && above) {
        record_after_previous_work(cb);
        record_copy_to_host(cb, b_.read_mask[n + 1]->handle(), b_.read_mask_readback->handle(), mask_bytes(n + 1));
    }
}

void RecordPass::charge(std::uint32_t n, double ms, bool elsewhere) {
    if (elsewhere) gpu_.account(ms);
    stats_.level_ms[n] += ms;
    stats_.trace_ms += ms;
    stats_.bounce_ms[0] += ms;
}

void RecordPass::queue_items(BackgroundSubmissions& background, std::uint32_t n, const std::function<void()>& after_last) {
    const std::vector<RecordSubmission> plan = items(n);
    for (const RecordSubmission& item : plan) {
        const bool last = &item == &plan.back();
        background.add([this, item](VkCommandBuffer cb) { record(cb, item); },
                 [this, n, last, after_last](double ms) {
                     charge(n, ms, true);
                     if (last && after_last) after_last();
                 });
    }
}

bool RecordPass::list_read_outputs(std::uint32_t n) {
    if (!b_.read_outputs || n + 1 >= levels_.size()) return false;
    const std::uint32_t up = n + 1;
    const std::uint64_t words = mask_bytes(up) / sizeof(std::uint32_t);
    const std::span<const std::byte> mask = b_.read_mask_readback->mapped();
    std::vector<std::uint32_t> list;
    for (std::uint64_t w = 0; w < words; ++w) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, mask.data() + w * sizeof(std::uint32_t), sizeof bits);
        while (bits != 0) {
            list.push_back(static_cast<std::uint32_t>(w * 32 + static_cast<std::uint64_t>(std::countr_zero(bits))));
            bits &= bits - 1;
        }
    }
    read_list_sizes_[up] = list.size();
    if (!list.empty()) std::memcpy(b_.list_upload->mapped().data(), list.data(), list.size() * sizeof(std::uint32_t));
    stats_.read_list_sizes.resize(levels_.size(), 0);
    stats_.read_list_sizes[up] = list.size();
    if (list.empty()) {
        for (std::uint32_t k = up; k < levels_.size(); ++k) read_list_sizes_[k] = 0;
        return false;
    }
    return true;
}

void RecordPass::queue_level(BackgroundSubmissions& background, std::uint32_t n) {
    if (n >= levels_.size() || !levels_[n]) return;
    queue_items(background, n, [this, &background, n] {
        if (list_read_outputs(n)) queue_level(background, n + 1);
    });
}

void RecordPass::queue(BackgroundSubmissions& background) {
    if (b_.read_outputs) {
        queue_level(background, 0);
        return;
    }
    for (std::uint32_t n = static_cast<std::uint32_t>(levels_.size()); n-- > 0;) {
        if (levels_[n]) queue_items(background, n, nullptr);
    }
}

std::expected<void, scene::BakeError> RecordPass::run() {
    for (std::uint32_t n = 0; n < levels_.size(); ++n) {
        if (!levels_[n]) continue;
        for (const RecordSubmission& item : items(n)) {
            auto done = gpu_.submit([&](VkCommandBuffer cb) { record(cb, item); });
            if (!done) return std::unexpected(done.error());
            charge(n, *done, false);
        }
        if (!list_read_outputs(n)) break;
    }
    return {};
}

}  // namespace hlradc::baker
