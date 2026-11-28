#include "ReconstructionPass.h"

#include "CommandRecording.h"

#include <baker/Transfer.h>
#include <baker/VkBaker.h>
#include <baker/kernels/EdgeConsensusKernel.h>
#include <baker/kernels/DilateKernel.h>
#include <baker/kernels/FootprintMeanKernel.h>

#include <scene/EdgeConsensus.h>
#include <scene/GpuPacking.h>
#include <scene/LuxelDilation.h>

#include <array>

namespace hlradc::baker {

ReconstructionPass::Needs ReconstructionPass::needs(const scene::SampleScene& sample_scene, bool faces_uploaded) noexcept {
    const scene::BakeScene& scene = sample_scene.scene;
    Needs n;
    n.footprint_mean = !sample_scene.footprint_luxels.empty();
    n.dilate = scene::count_invalid_luxels(scene.luxels) > 0 && !scene.faces.empty() && faces_uploaded;
    n.consensus = !scene.shared_edge_cells.empty();
    return n;
}

std::expected<ReconstructionPass, scene::BakeError> ReconstructionPass::prepare(const VulkanContext& context, const Needs& needs,
                                                                              const Kernels& kernels,
                                                                              const scene::SampleScene& sample_scene,
                                                                              VkBuffer faces, VkBuffer luxels,
                                                                              std::span<const VkBuffer> targets) {
    const scene::BakeScene& scene = sample_scene.scene;
    ReconstructionPass r;
    r.needs_ = needs;
    r.kernels_ = kernels;
    r.footprint_count_ = sample_scene.footprint_luxels.size();
    r.face_count_ = scene.faces.size();
    r.value_count_ = scene.luxels.size();
    r.group_count_ = scene.shared_edge_cells.size();
    r.member_count_ = scene.shared_edge_cells.members.size();
    if (!needs.any()) return r;

    const auto fail = [](const VulkanError& e) { return std::unexpected(to_bake_error(e)); };
    const auto passes = (needs.footprint_mean ? 1u : 0u) + (needs.dilate ? 1u : 0u) + (needs.consensus ? 1u : 0u);
    const auto sets = static_cast<std::uint32_t>(targets.size() * passes);
    auto pool = DescriptorPool::create(context, sets, sets * 4);
    if (!pool) return fail(pool.error());
    r.pool_ = std::move(*pool);
    if (needs.footprint_mean) {
        auto up = upload_array<std::array<std::uint32_t, 4>>(context, scene::pack_footprint(sample_scene.footprint_luxels), "the footprint luxels");
        if (!up) return fail(up.error());
        r.footprint_ = std::move(*up);
        for (const VkBuffer target : targets) {
            const BufferBinding b[2] = {{r.footprint_->buffer.handle(), 0, VK_WHOLE_SIZE}, {target, 0, VK_WHOLE_SIZE}};
            auto set = r.pool_->allocate(kernels.footprint_mean->set_layout(), b);
            if (!set) return fail(set.error());
            r.footprint_mean_sets_.push_back(*set);
        }
    }
    if (needs.dilate) {
        for (const VkBuffer target : targets) {
            const BufferBinding b[3] = {{faces, 0, VK_WHOLE_SIZE}, {luxels, 0, VK_WHOLE_SIZE}, {target, 0, VK_WHOLE_SIZE}};
            auto set = r.pool_->allocate(kernels.dilate->set_layout(), b);
            if (!set) return fail(set.error());
            r.dilate_sets_.push_back(*set);
        }
    }
    if (needs.consensus) {
        auto offsets = upload_array<std::uint32_t>(context, scene.shared_edge_cells.offsets, "the shared edge cell groups");
        if (!offsets) return fail(offsets.error());
        auto members = upload_array<std::uint32_t>(context, scene.shared_edge_cells.members, "the shared edge cell copies");
        if (!members) return fail(members.error());
        r.group_offsets_ = std::move(*offsets);
        r.group_members_ = std::move(*members);
        for (const VkBuffer target : targets) {
            const BufferBinding b[4] = {{r.group_offsets_->buffer.handle(), 0, VK_WHOLE_SIZE},
                                        {r.group_members_->buffer.handle(), 0, VK_WHOLE_SIZE},
                                        {luxels, 0, VK_WHOLE_SIZE},
                                        {target, 0, VK_WHOLE_SIZE}};
            auto set = r.pool_->allocate(kernels.consensus->set_layout(), b);
            if (!set) return fail(set.error());
            r.consensus_sets_.push_back(*set);
        }
    }
    return r;
}

void ReconstructionPass::record(VkCommandBuffer cb, std::size_t target) const {
    const auto consensus = [&](scene::EdgeConsensusPass pass) {
        record_after_previous_work(cb);
        kernels_.consensus->bind(cb, consensus_sets_[target], static_cast<std::size_t>(pass));
        EdgeConsensusPushConstants push;
        push.group_count = static_cast<std::uint32_t>(group_count_);
        push.member_count = static_cast<std::uint32_t>(member_count_);
        push.value_count = static_cast<std::uint32_t>(value_count_);
        kernels_.consensus->push(cb, push);
        kernels_.consensus->dispatch(cb, group_count_);
    };
    if (needs_.footprint_mean) {
        record_after_previous_work(cb);
        kernels_.footprint_mean->bind(cb, footprint_mean_sets_[target]);
        FootprintMeanPushConstants push;
        push.footprint_count = static_cast<std::uint32_t>(footprint_count_);
        push.value_count = static_cast<std::uint32_t>(value_count_);
        kernels_.footprint_mean->push(cb, push);
        kernels_.footprint_mean->dispatch(cb, footprint_count_);
    }
    if (needs_.consensus) consensus(scene::EdgeConsensusPass::BeforeDilation);
    if (needs_.dilate) {
        record_after_previous_work(cb);
        kernels_.dilate->bind(cb, dilate_sets_[target]);
        DilatePushConstants push;
        push.face_count = static_cast<std::uint32_t>(face_count_);
        push.luxel_count = static_cast<std::uint32_t>(value_count_);
        kernels_.dilate->push(cb, push);
        kernels_.dilate->dispatch(cb, face_count_);
    }
    if (needs_.consensus) consensus(scene::EdgeConsensusPass::AfterDilation);
}

}  // namespace hlradc::baker
