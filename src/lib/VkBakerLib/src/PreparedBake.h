#pragma once

// Internal: what the GI runs share (split from VkBakerLight.cpp in milestone 22 step 5.2): the prepared
// bake (VkBaker::Impl::PreparedBake), the submitter that times and counts every GPU submission, the composition and
// style-packing recorders, and the reconstruction slots. Used by VkBakerLight.cpp (light_style) and
// VkBakerLightBatch.cpp (light_batch); RecordPass.h builds on the submitter.

#include "ShadowAaPass.h"
#include "CommandRecording.h"
#include "BakeResources.h"
#include "ReconstructionPass.h"
#include "VkBakerImpl.h"

#include <baker/KernelPipelines.h>
#include <baker/Submission.h>
#include <baker/VkBaker.h>
#include <baker/kernels/ComposeKernel.h>

#include "AoPass.h"
#include <baker/kernels/InterleaveKernel.h>

#include <bvh/BvhTypes.h>
#include <cascade/CascadeLayout.h>
#include <scene/SampleScene.h>

#include <math/vec.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace hlradc::baker {

/// A prepared GI bake: everything that depends only on the geometry (BVH, layout, buffers,
/// descriptor sets, reconstruction, the record cache), reused by every lightstyle of a scene.
struct VkBaker::Impl::PreparedBake {
    const scene::SampleScene* sample_scene{nullptr};
    std::shared_ptr<const bvh::Bvh> bvh;  ///< The occluders' BVH: the scene's (BakeScene::occluder_tree) or built here.
    cascade::CascadeLayout layout;
    BakeBuffers buffers;
    BakeDescriptorSets sets;
    ReconstructionPass reconstruction;
    std::vector<bool> recorded;          ///< Per level: its records are written (Replay from now on).
    std::vector<std::uint64_t> read_list_sizes;  ///< BakeBuffers::read_outputs: per level >= 1, the outputs on its list.
    std::uint32_t cached_levels{0};      ///< VkBakeStats::cached_levels / record_cache_bytes of the cache.
    std::uint64_t record_cache_bytes{0};
    VkBakeStats prepare_stats;           ///< The allocation sizes by kind (VkBakeStats::upload_bytes ...).
    std::optional<ShadowAaInputs> shadow_aa;  ///< Shadow anti-aliasing inputs (VkBakerSettings::shadow_aa_width > 0).
    /// Optional baked ambient occlusion (milestone 30, AoPass.h): geometry only, made by the first run.
    AoState ao{};
};

/// The reconstruction slots of a GI run (ReconstructionPass): E_direct, E_src and the output.
enum : std::size_t { kReconstructDirect = 0, kReconstructSource = 1, kReconstructOutput = 2 };

inline scene::BakeError invalid_scene(std::string message) {
    return scene::BakeError{scene::BakeErrorCode::InvalidScene, std::move(message)};
}

/// Every GPU submission of a GI bake: timestamps around the recorded work (when the queue supports
/// them), counted in the statistics. Returns the submission's GPU time.
class TimedSubmitter {
public:
    TimedSubmitter(const VulkanContext& context, VkBakeStats& stats) : context_(context), timer_(context), stats_(stats) {
        stats_.timed = timer_.enabled();
    }

    std::expected<double, scene::BakeError> submit(const std::function<void(VkCommandBuffer)>& record) {
        const auto host_start = std::chrono::steady_clock::now();
        auto done = run_commands(context_, [&](VkCommandBuffer cb) {
            timer_.begin(cb);
            record(cb);
            timer_.end(cb);
        });
        if (!done) return std::unexpected(to_bake_error(done.error()));
        ++stats_.submissions;
        const double ms = timer_.elapsed_ms();
        stats_.total_gpu_ms += ms;
        stats_.submit_host_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_start).count() - ms;
        return ms;
    }

    /// The run's statistics (a pass adds its stages to them).
    [[nodiscard]] VkBakeStats& stats() noexcept { return stats_; }

    /// A submission made elsewhere (BackgroundSubmissions), counted like the run's own.
    void account(double gpu_ms) {
        ++stats_.submissions;
        stats_.total_gpu_ms += gpu_ms;
    }

private:
    const VulkanContext& context_;
    SubmissionTimer timer_;
    VkBakeStats& stats_;
};

/// out = direct + indirect[cell] + ambient over luxels [0, luxel_count), in chunks.
inline void record_compose(VkCommandBuffer cb, const KernelPipelines& compose, VkDescriptorSet set, const math::Vec3& ambient,
                    std::uint64_t luxel_count, std::size_t cell_count, std::uint64_t per_dispatch,
                    std::uint32_t styles = 1, std::uint32_t style = 0) {
    compose.bind(cb, set);
    for_each_chunk(0, luxel_count, per_dispatch, [&](std::uint64_t first, std::uint64_t count) {
        ComposePushConstants push;
        push.luxel_offset = static_cast<std::uint32_t>(first);
        push.luxel_count = static_cast<std::uint32_t>(count);
        push.cell_count = static_cast<std::uint32_t>(cell_count);
        push.styles_and_style = styles == 1 ? 0u : compose_styles_and_style(styles, style);
        push.ambient[0] = ambient.x;
        push.ambient[1] = ambient.y;
        push.ambient[2] = ambient.z;
        compose.push(cb, push);
        compose.dispatch(cb, push.luxel_count);
    });
}

/// dst[luxel * styles + style] = src[luxel] over [0, luxel_count) (style_interleave.comp), in chunks.
inline void record_interleave(VkCommandBuffer cb, const KernelPipelines& interleave, VkDescriptorSet set, std::uint32_t styles, std::uint32_t style,
                 std::uint64_t luxel_count, std::uint64_t per_dispatch) {
    interleave.bind(cb, set);
    for_each_chunk(0, luxel_count, per_dispatch, [&](std::uint64_t first, std::uint64_t count) {
        InterleavePushConstants push;
        push.luxel_offset = static_cast<std::uint32_t>(first);
        push.luxel_count = static_cast<std::uint32_t>(count);
        push.styles = styles;
        push.style = style;
        interleave.push(cb, push);
        interleave.dispatch(cb, count);
    });
}

}  // namespace hlradc::baker
