#pragma once

// Internal: the profiler behind VkBaker::profile_direct_family (baker/DirectFamilyTimes.h). Replays the
// production dispatch ranges with the selected source families before the regular dispatch that supplies
// the rest of the bake. Installed in the context's DeviceCore while it lives, where the passes find it.
#include "CommandRecording.h"
#include "DeviceCore.h"
#include "DirectPass.h"

#include <baker/DirectFamilyTimes.h>
#include <baker/Submission.h>

namespace hlradc::baker {

class DirectFamilyProfile : public DirectFamilyTimes {
public:
    using Family = DirectFamily;
    using DirectMeasurement = DirectFamilyTimes::Direct;

    DirectFamilyProfile(const VulkanContext& ctx, Family family)
        : context_(ctx), family_(family), timer_(ctx), previous_(ctx.core()->direct_family_profile) {
        ctx.core()->direct_family_profile = this;
    }
    DirectFamilyProfile(const DirectFamilyProfile&) = delete;
    DirectFamilyProfile& operator=(const DirectFamilyProfile&) = delete;
    DirectFamilyProfile(DirectFamilyProfile&&) = delete;
    DirectFamilyProfile& operator=(DirectFamilyProfile&&) = delete;
    ~DirectFamilyProfile() { context_.core()->direct_family_profile = previous_; }

    template <typename Push, typename Record>
    VulkanExpected<void> measure(Measurement& stage, std::uint64_t items, Push push, Record record) {
        if (!timer_.enabled()) return std::unexpected(VulkanError{VK_ERROR_FEATURE_NOT_PRESENT, "GPU timestamps unavailable"});
        if (family_ == Family::Textures || family_ == Family::Neither) push.light_count = 0;
        if (family_ == Family::Entities || family_ == Family::Neither) push.emitter_count = 0;
        auto done = run_commands(context_, [&](VkCommandBuffer cb) {
            record_after_previous_work(cb);
            timer_.begin(cb);
            record(cb, push);
            timer_.end(cb);
        });
        if (done) {
            stage.gpu_ms += timer_.elapsed_ms();
            stage.items += items;
        }
        return done;
    }

    // Base and fit kernels overwrite their output. Their normal dispatch immediately follows.
    VulkanExpected<void> measure_direct(DirectMeasurement& stage, const KernelPipelines& kernel, scene::PhotometricProfile profile,
                                        VkDescriptorSet set, DirectPushConstants push, SampleRange range, std::uint64_t per_dispatch) {
        const auto record = [&](VkCommandBuffer cb, const DirectPushConstants& variant) {
            record_direct_lighting(cb, kernel, profile, set, variant, range.first, range.count, per_dispatch);
        };
        auto done = measure(stage.selected, range.count, push, record);
        if (!done || family_ != Family::Textures) return done;
        // The same candidates, form factors and visibility points, with shadow tests bypassed.
        // On the anti-aliasing kernel node_count also changes which box points are reached, so omit it there.
        push.node_count = 0;
        return measure(stage.unoccluded, range.count, push, record);
    }

private:
    const VulkanContext& context_;
    Family family_;
    SubmissionTimer timer_;
    DirectFamilyProfile* previous_;
};

}  // namespace hlradc::baker
