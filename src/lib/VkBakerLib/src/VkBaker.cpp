#include <baker/Transfer.h>
#include <baker/VkBaker.h>
#include <baker/BvhUpload.h>

// The VkBaker entry points and the direct-only bake (VkBakerSettings::bounces == 0, the Milestone 6
// path). The GI bake is VkBakerLight.cpp; the kernels' interfaces are baker/kernels/.

#include "CommandRecording.h"
#include "ShadowAaPass.h"
#include "DirectFamilyProfile.h"
#include "DirectPass.h"
#include "FitSamples.h"
#include "VkBakerImpl.h"

#include <baker/kernels/AoKernel.h>
#include <baker/kernels/CascadeKernel.h>
#include <baker/kernels/ComposeKernel.h>
#include <baker/kernels/EdgeConsensusKernel.h>
#include <baker/kernels/DilateKernel.h>
#include <baker/kernels/InterleaveKernel.h>
#include <baker/kernels/FootprintMeanKernel.h>

#include <bvh/BvhBuilder.h>
#include <scene/EdgeConsensus.h>
#include <scene/GpuPacking.h>
#include <scene/LuxelDilation.h>
#include <scene/SceneValidation.h>

#include <algorithm>
#include <chrono>
#include <string>

namespace hlradc::baker {

/// A direct-only bake's device state (bake_direct; milestone 33 step 4.1), in the order the steps make it (and so
/// destroyed in the reverse order, as the locals it replaces were).
struct VkBaker::Impl::DirectBake {
    bvh::Bvh bvh;
    std::optional<StorageBuffer> nodes, triangles, luxels, lights;
    std::optional<DirectEmitters> emitters;
    std::optional<StorageBuffer> shading;
    std::optional<Buffer> output;
    std::optional<ShadowAaInputs> shadow_aa_inputs;
    std::optional<Buffer> composed;
    std::optional<StorageBuffer> no_cells;
    std::optional<Buffer> readback;
    std::optional<StorageBuffer> faces;
    std::optional<ReconstructionPass> reconstruction;
    VkDescriptorSet set{VK_NULL_HANDLE};
    std::array<BufferBinding, kDirectKernel.binding_count> bindings{};
    DirectPushConstants push;
    std::uint64_t output_bytes{0};
    std::uint64_t per_dispatch{0};
    bool shadow_aa_on{false};
    // The lightmap fit's first pass, when the anti-aliasing evaluates them early (run_shadow_aa).
    std::vector<math::Vec3> first_pass_direct;
    FitCollectReport first_pass_times;
    double first_pass_ms{0.0};
};

namespace {

/// The MERGE variants of cascade.comp for `styles` lightstyles, indexed by cascade_merge_variant
/// (the record cache mode and the records' format).
std::vector<KernelVariant> merge_variants(std::uint32_t styles) {
    std::vector<KernelVariant> merge(kCascadeMergeVariants);
    for (const bool packed : {false, true}) {
        for (const RecordMode cache : {RecordMode::Off, RecordMode::Record, RecordMode::Replay}) {
            if (packed && cache == RecordMode::Off) continue;
            KernelVariant v{{kCascadeModeConstantId, static_cast<std::uint32_t>(CascadeMode::Merge)},
                            {kRecordModeConstantId, static_cast<std::uint32_t>(cache)},
                            {kCascadeRecordPackConstantId, packed ? kCascadeRecords24 : kCascadeRecords32}};
            if (styles > 1) v.push_back({kCascadeStylesConstantId, styles});
            if (cache == RecordMode::Replay) {
                // ... and over the output list (CASCADE_READ_OUTPUTS; speed plan S2).
                KernelVariant with_read_list = v;
                with_read_list.push_back({kCascadeReadOutputsConstantId, 1u});
                merge[cascade_merge_variant(cache, packed, true)] = std::move(with_read_list);
            }
            merge[cascade_merge_variant(cache, packed)] = std::move(v);
        }
    }
    // Shading records (milestone 25 C2): 32-bit, every cache mode, and Replay over the output list.
    for (const RecordMode cache : {RecordMode::Off, RecordMode::Record, RecordMode::Replay}) {
        KernelVariant v{{kCascadeModeConstantId, static_cast<std::uint32_t>(CascadeMode::Merge)},
                        {kRecordModeConstantId, static_cast<std::uint32_t>(cache)},
                        {kCascadeRecordPackConstantId, kCascadeRecords32},
                        {kCascadeShadingConstantId, 1u}};
        if (styles > 1) v.push_back({kCascadeStylesConstantId, styles});
        if (cache == RecordMode::Replay) {
            KernelVariant with_read_list = v;
            with_read_list.push_back({kCascadeReadOutputsConstantId, 1u});
            merge[cascade_merge_variant(cache, false, true, true)] = std::move(with_read_list);
        }
        merge[cascade_merge_variant(cache, false, false, true)] = std::move(v);
    }
    return merge;
}

}  // namespace

scene::BakeError to_bake_error(const VulkanError& error) {
    switch (error.result) {
        case VK_ERROR_OUT_OF_HOST_MEMORY:
        case VK_ERROR_OUT_OF_DEVICE_MEMORY:
            return {scene::BakeErrorCode::OutOfMemory, error.message};
        case VK_ERROR_INCOMPATIBLE_DRIVER:
        case VK_ERROR_INITIALIZATION_FAILED:
            return {scene::BakeErrorCode::DeviceUnavailable, error.message};
        case VK_ERROR_DEVICE_LOST:
        case VK_TIMEOUT:  // a submission's fence never signalled (wait_commands)
            return {scene::BakeErrorCode::DeviceResetOrHung, error.message};
        default:
            return {scene::BakeErrorCode::Internal, error.message};
    }
}

// ---------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------

VkBaker::Impl::Impl(VulkanContext context_in, KernelPipelines direct_in, DescriptorPool pool_in) noexcept
    : context(std::move(context_in)), direct(std::move(direct_in)), pool(std::move(pool_in)) {}

std::expected<void, scene::BakeError> VkBaker::Impl::ensure(std::optional<KernelPipelines>& slot, const KernelInterface& kernel,
                                                            std::span<const KernelVariant> variants) {
    if (slot) return {};
    auto created = KernelPipelines::create(context, kernel, variants);
    if (!created) return std::unexpected(to_bake_error(created.error()));
    slot = std::move(*created);
    return {};
}

std::expected<void, scene::BakeError> VkBaker::Impl::ensure_gi_kernels() {
    if (cascade && cascade_record && compose) return {};
    const std::uint32_t buffers = context.limits().maxPerStageDescriptorStorageBuffers;
    if (buffers < kCascadeBindingCount) {
        return std::unexpected(scene::BakeError{scene::BakeErrorCode::DeviceUnavailable,
                                                "global illumination needs " + std::to_string(kCascadeBindingCount) +
                                                    " storage buffers per shader stage; the device allows " +
                                                    std::to_string(buffers)});
    }
    const auto merge = merge_variants(1);
    if (auto ready = ensure(cascade, kCascadeKernel, merge); !ready) return ready;
    std::vector<KernelVariant> record(kCascadeRecordVariants);
    for (const bool packed : {false, true}) {
        for (const bool read_outputs : {false, true}) {
            record[cascade_record_variant(packed, read_outputs)] = {{kCascadeModeConstantId, static_cast<std::uint32_t>(CascadeMode::RecordOnly)},
                                                        {kCascadeRecordPackConstantId, packed ? kCascadeRecords24 : kCascadeRecords32},
                                                        {kCascadeReadOutputsConstantId, read_outputs ? 1u : 0u}};
        }
    }
    for (const bool read_outputs : {false, true}) {
        record[cascade_record_variant(false, read_outputs, true)] = {{kCascadeModeConstantId, static_cast<std::uint32_t>(CascadeMode::RecordOnly)},
                                                         {kCascadeRecordPackConstantId, kCascadeRecords32},
                                                         {kCascadeReadOutputsConstantId, read_outputs ? 1u : 0u},
                                                         {kCascadeShadingConstantId, 1u}};
    }
    if (auto ready = ensure(cascade_record, kCascadeKernel, record); !ready) return ready;
    return ensure(compose, kComposeKernel);
}

std::expected<void, scene::BakeError> VkBaker::Impl::ensure_ao_kernels(cascade::AoMode mode) {
    if (mode == cascade::AoMode::High) {
        if (auto ready = ensure(ao_gather, kAoGatherKernel); !ready) return ready;
    } else if (mode == cascade::AoMode::Dirt) {
        if (auto ready = ensure(ao_dirt, kAoDirtKernel); !ready) return ready;
    } else {
        // ao_near.comp takes cascade.comp's specialization constants: the same MERGE variants.
        const auto near_variants = merge_variants(1);
        if (auto ready = ensure(ao_near, kAoNearKernel, near_variants); !ready) return ready;
    }
    return ensure(ao_compose, kAoComposeKernel);
}

std::expected<void, scene::BakeError> VkBaker::Impl::ensure_shadow_aa_kernels() {
    if (kinks && shadow_aa) return {};
    const std::uint32_t buffers = context.limits().maxPerStageDescriptorStorageBuffers;
    if (buffers < kShadowAaKernel.binding_count) {
        return std::unexpected(scene::BakeError{scene::BakeErrorCode::DeviceUnavailable,
                                                "shadow anti-aliasing needs " + std::to_string(kShadowAaKernel.binding_count) +
                                                    " storage buffers per shader stage; the device allows " + std::to_string(buffers) +
                                                    " (set VkBakerSettings::shadow_aa_width to 0)"});
    }
    if (auto ready = ensure(kinks, kKinksKernel); !ready) return ready;
    // One pipeline per ShadowAaMode and photometric profile (area_variant).
    std::vector<KernelVariant> variants;
    for (std::uint32_t mode = 0; mode < kShadowAaModes; ++mode) {
        for (KernelVariant v : direct_lighting_variants()) {
            v.push_back({kShadowAaModeConstantId, mode});
            variants.push_back(std::move(v));
        }
    }
    return ensure(shadow_aa, kShadowAaKernel, variants);
}

std::expected<void, scene::BakeError> VkBaker::Impl::ensure_batch_kernels(std::uint32_t styles) {
    if (styles < 2 || styles > kMaxBatchStyles) {
        return std::unexpected(scene::BakeError{scene::BakeErrorCode::InvalidScene, "unsupported lightstyle batch size"});
    }
    if (auto ready = ensure_gi_kernels(); !ready) return ready;
    if (!cascade_batch[styles]) {
        const auto merge = merge_variants(styles);
        if (auto ready = ensure(cascade_batch[styles], kCascadeKernel, merge); !ready) return ready;
    }
    return ensure(interleave, kInterleaveKernel);
}

std::expected<ReconstructionPass::Kernels, scene::BakeError> VkBaker::Impl::reconstruction_kernels(
    const ReconstructionPass::Needs& needs) {
    ReconstructionPass::Kernels k;
    if (needs.footprint_mean) {
        if (auto ready = ensure(footprint_mean, kFootprintMeanKernel); !ready) return std::unexpected(ready.error());
        k.footprint_mean = &*footprint_mean;
    }
    if (needs.dilate) {
        if (auto ready = ensure(dilate, kDilateKernel); !ready) return std::unexpected(ready.error());
        k.dilate = &*dilate;
    }
    if (needs.consensus) {
        std::vector<KernelVariant> passes;  // indexed by EdgeConsensusPass
        for (const scene::EdgeConsensusPass p : {scene::EdgeConsensusPass::BeforeDilation, scene::EdgeConsensusPass::AfterDilation}) {
            passes.push_back({{kEdgeConsensusPassConstantId, static_cast<std::uint32_t>(p)}});
        }
        if (auto ready = ensure(edge_consensus, kEdgeConsensusKernel, passes); !ready) return std::unexpected(ready.error());
        k.consensus = &*edge_consensus;
    }
    return k;
}

std::expected<ReconstructionPass, scene::BakeError> VkBaker::Impl::prepare_reconstruction(const scene::SampleScene& sample_scene,
                                                                                        VkBuffer faces, VkBuffer luxels,
                                                                                        std::span<const VkBuffer> targets) {
    const auto needs = ReconstructionPass::needs(sample_scene, faces != VK_NULL_HANDLE);
    const auto kernels = reconstruction_kernels(needs);
    if (!kernels) return std::unexpected(kernels.error());
    return ReconstructionPass::prepare(context, needs, *kernels, sample_scene, faces, luxels, targets);
}

std::uint64_t VkBaker::Impl::max_threads(std::uint32_t workgroup_size) const noexcept {
    return static_cast<std::uint64_t>(context.limits().maxComputeWorkGroupCount[0]) * workgroup_size;
}

std::uint64_t VkBaker::Impl::capped(std::uint64_t per_dispatch) const noexcept {
    return dispatch_cap != 0 ? std::min<std::uint64_t>(per_dispatch, dispatch_cap) : per_dispatch;
}

// ---------------------------------------------------------------------------
// VkBaker
// ---------------------------------------------------------------------------

VkBaker::VkBaker(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VkBaker::~VkBaker() = default;

const VulkanContext& VkBaker::context() const noexcept { return impl_->context; }
const DeviceInfo& VkBaker::device_info() const noexcept { return impl_->context.info(); }
void VkBaker::limit_items_per_dispatch(std::uint32_t luxels) noexcept { impl_->dispatch_cap = luxels; }
void VkBaker::set_settings(const VkBakerSettings& settings) noexcept { impl_->settings = settings; }
const VkBakerSettings& VkBaker::settings() const noexcept { return impl_->settings; }
const VkBakeStats& VkBaker::last_bake_stats() const noexcept { return impl_->stats; }
const std::vector<VkBakeStats>& VkBaker::last_style_stats() const noexcept { return impl_->style_stats; }

const std::vector<std::uint32_t>& VkBaker::last_kink_luxels() const noexcept { return impl_->last_kink_luxels; }
const std::vector<float>& VkBaker::last_ao_cells() const noexcept { return impl_->last_ao_cells; }
const std::vector<float>& VkBaker::last_ao_points() const noexcept { return impl_->last_ao_points; }
void VkBaker::collect_fit_census(bool collect, bool keep_values) noexcept {
    impl_->fit_census_on = collect;
    impl_->fit_census_values = collect && keep_values;
}
const FitCensus& VkBaker::last_fit_census() const noexcept { return impl_->fit_census; }

void VkBaker::profile_direct_family(std::optional<DirectFamily> family) {
    impl_->direct_family.reset();  // restores the context's previous profile before a new one installs itself
    if (family) impl_->direct_family.emplace(impl_->context, *family);
}

const DirectFamilyTimes& VkBaker::direct_family_times() const noexcept {
    static const DirectFamilyTimes kNone{};
    return impl_->direct_family ? *impl_->direct_family : kNone;
}

std::expected<std::unique_ptr<VkBaker>, scene::BakeError> VkBaker::create(VulkanContext context) {
    // One direct-lighting pipeline per photometric profile; a bake binds its scene's.
    auto direct = KernelPipelines::create(context, kDirectKernel, direct_lighting_variants());
    if (!direct) return std::unexpected(to_bake_error(direct.error()));
    auto pool = DescriptorPool::create(context, 1, kDirectKernel.binding_count);
    if (!pool) return std::unexpected(to_bake_error(pool.error()));
    auto impl = std::make_unique<Impl>(std::move(context), std::move(*direct), std::move(*pool));
    return std::unique_ptr<VkBaker>(new VkBaker(std::move(impl)));
}

std::expected<std::unique_ptr<VkBaker>, scene::BakeError> VkBaker::create(const ContextOptions& options) {
    auto context = VulkanContext::create(options);
    if (!context) return std::unexpected(to_bake_error(context.error()));
    return create(std::move(*context));
}

/// The settings' check every bake starts with, after the scene's (cascade::validate; milestone 33 step 5.4).
std::expected<void, scene::BakeError> VkBaker::Impl::check_settings() const {
    if (std::string why = cascade::validate(settings.bake_settings()); !why.empty()) return std::unexpected(scene::BakeError{scene::BakeErrorCode::InvalidScene, "invalid bake settings: " + why});
    return {};
}

std::expected<void, scene::BakeError> VkBaker::Impl::prepare_direct(const scene::SampleScene& sample_scene, DirectBake& d) {
    const scene::BakeScene& scene = sample_scene.scene;
    const auto fail = [](const VulkanError& e) { return std::unexpected(to_bake_error(e)); };

    // Size checks before anything is built or allocated.
    const std::uint64_t luxel_bytes = static_cast<std::uint64_t>(scene.luxels.size()) * sizeof(scene::GpuLuxel);
    d.output_bytes = static_cast<std::uint64_t>(scene.luxels.size()) * sizeof(scene::GpuIrradiance);
    if (scene.luxels.size() > 0xFFFFFFFFull) {
        return std::unexpected(scene::BakeError{scene::BakeErrorCode::OutOfMemory,
                                                std::to_string(scene.luxels.size()) + " luxels exceed 32-bit indexing"});
    }
    for (const auto& [bytes, what] : {std::pair{luxel_bytes, "the luxels"}, std::pair{d.output_bytes, "the irradiance output"}}) {
        if (auto fits = check_storage_buffer_size(context, bytes, what); !fits) return fail(fits.error());
    }

    // Occluders -> BVH.
    auto built = bvh::build_bvh(scene.occluders);
    if (!built) return std::unexpected(scene::BakeError{scene::BakeErrorCode::InvalidScene, "BVH build failed: " + built.error().message});
    d.bvh = std::move(*built);

    // Upload (empty arrays become one dummy element; the real counts travel in the push constants).
    auto nodes = upload_bvh_nodes(context, d.bvh);
    if (!nodes) return fail(nodes.error());
    d.nodes.emplace(std::move(*nodes));
    auto triangles = upload_array<bvh::GpuTriangle>(context, d.bvh.triangles, "the BVH triangles");
    if (!triangles) return fail(triangles.error());
    d.triangles.emplace(std::move(*triangles));
    auto luxels = upload_array<scene::GpuLuxel>(context, scene::pack_luxels(scene.luxels), "the luxels");
    if (!luxels) return fail(luxels.error());
    d.luxels.emplace(std::move(*luxels));
    auto lights = upload_array<scene::GpuLight>(context, scene::pack_lights(scene.lights), "the lights");
    if (!lights) return fail(lights.error());
    d.lights.emplace(std::move(*lights));
    auto emitters = upload_direct_emitters(context, scene, scene.luxels);
    if (!emitters) return fail(emitters.error());
    d.emitters.emplace(std::move(*emitters));
    auto shading = upload_array<scene::GpuShadingNormal>(context, scene::pack_shading_normals(scene.luxels), "the shading normals");
    if (!shading) return fail(shading.error());
    d.shading.emplace(std::move(*shading));
    auto output = Buffer::create(context, d.output_bytes, BufferKind::DeviceStorage);
    if (!output) return fail(output.error());
    d.output.emplace(std::move(*output));

    // Shadow anti-aliasing (ShadowAaPass.h) runs between the direct pass and the reconstruction. Then this
    // path does what the GI path does with nothing to bounce: direct and anti-aliasing pass without the
    // ambient, reconstruction, composition (E + 0) + ambient (compose.comp, no cells) and the
    // output's reconstruction, so both paths flag the same luxels and agree bit for bit.
    d.shadow_aa_on = settings.shadow_aa_width > 0.0f;
    if (d.shadow_aa_on) {
        if (auto ready = ensure_shadow_aa_kernels(); !ready) return std::unexpected(ready.error());
        if (auto ready = ensure_gi_kernels(); !ready) return std::unexpected(ready.error());
        auto prepared = prepare_shadow_aa(context, sample_scene);
        if (!prepared) return fail(prepared.error());
        d.shadow_aa_inputs = std::move(*prepared);
        auto c = Buffer::create(context, d.output_bytes, BufferKind::DeviceStorage);
        if (!c) return fail(c.error());
        d.composed = std::move(*c);
        const std::vector<std::uint32_t> zeros(scene.luxels.size(), 0u);
        auto z = upload_array<std::uint32_t>(context, zeros, "the luxel-to-cell map (no cells)");
        if (!z) return fail(z.error());
        d.no_cells = std::move(*z);
    }
    auto readback = Buffer::create(context, d.output_bytes, BufferKind::Readback);
    if (!readback) return fail(readback.error());
    d.readback.emplace(std::move(*readback));

    // Footprint luxels take the mean of their sub-samples, then invalid luxels (trace origin inside
    // a wall) are reconstructed by dilation over their face.
    if (scene::count_invalid_luxels(scene.luxels) > 0 && !scene.faces.empty()) {
        auto up = upload_array<scene::GpuFace>(context, scene::pack_faces(scene), "the faces");
        if (!up) return fail(up.error());
        d.faces = std::move(*up);
    }
    std::vector<VkBuffer> reconstruct_targets{d.output->handle()};
    if (d.composed) reconstruct_targets.push_back(d.composed->handle());
    auto reconstruction = prepare_reconstruction(sample_scene, d.faces ? d.faces->buffer.handle() : VK_NULL_HANDLE,
                                                 d.luxels->buffer.handle(), reconstruct_targets);
    if (!reconstruction) return std::unexpected(reconstruction.error());
    d.reconstruction.emplace(std::move(*reconstruction));

    if (auto r = pool.reset(); !r) return fail(r.error());
    d.bindings = direct_bindings(d.nodes->buffer.handle(), d.triangles->buffer.handle(), d.luxels->buffer.handle(),
                                 d.lights->buffer.handle(), d.output->handle(), *d.emitters, d.shading->buffer.handle());
    auto set = pool.allocate(direct.set_layout(), d.bindings);
    if (!set) return fail(set.error());
    d.set = *set;

    d.push.light_count = static_cast<std::uint32_t>(scene.lights.size());
    d.push.node_count = static_cast<std::uint32_t>(d.bvh.nodes.size());
    if (!d.shadow_aa_on) {  // with the anti-aliasing pass, the ambient is added by the final composition
        d.push.ambient[0] = scene.ambient.x;
        d.push.ambient[1] = scene.ambient.y;
        d.push.ambient[2] = scene.ambient.z;
    }
    d.push.emitter_count = d.emitters->emitter_count;
    d.per_dispatch = capped(max_threads(kDirectWorkgroupSize));
    return {};
}

std::expected<void, scene::BakeError> VkBaker::Impl::run_direct_submissions(const scene::SampleScene& sample_scene, DirectBake& d) {
    const scene::BakeScene& scene = sample_scene.scene;
    // One submission unless the texture lights' shadow rays need several (DirectPass.h); the last
    // one also reconstructs and reads back (after the anti-aliasing pass when it runs).
    const std::uint64_t luxel_count = scene.luxels.size();
    for (const SampleRange& range : direct_submissions(luxel_count, scene.lights.size(), *d.emitters, settings.max_direct_rays_per_submission)) {
        const std::uint64_t first = range.first;
        const std::uint64_t count = range.count;
        const bool last = first + count >= luxel_count;
        if (auto* family = context.core()->direct_family_profile) {
            auto measured = family->measure_direct(family->base, direct, scene.profile, d.set, d.push, range, d.per_dispatch);
            if (!measured) return std::unexpected(to_bake_error(measured.error()));
        }
        auto done = run_commands(context, [&](VkCommandBuffer cb) {
            if (first == 0 && !context.core()->direct_family_profile) {
                record_uploads_visible(cb);
            } else {
                record_after_previous_work(cb);
            }
            record_direct_lighting(cb, direct, scene.profile, d.set, d.push, first, count, d.per_dispatch);
            if (last && !d.shadow_aa_on) {
                d.reconstruction->record(cb, 0);
                record_readback(cb, d.output->handle(), d.readback->handle(), d.output_bytes);
            }
        });
        if (!done) return std::unexpected(to_bake_error(done.error()));
    }
    return {};
}

std::expected<void, scene::BakeError> VkBaker::Impl::run_shadow_aa(const scene::SampleScene& sample_scene, DirectBake& d) {
    const scene::BakeScene& scene = sample_scene.scene;
    const auto fail = [](const VulkanError& e) { return std::unexpected(to_bake_error(e)); };
    const bool fit = settings.collect_fit_samples && !scene.fit_topology.empty();
    const ShadowAaSubmit submit = [&](const std::function<void(VkCommandBuffer)>& record) -> std::expected<double, scene::BakeError> {
        auto ran = run_commands(context, record);
        if (!ran) return std::unexpected(to_bake_error(ran.error()));
        return 0.0;
    };
    // The kinks; with the lightmap fit, the layout placed from them and the first pass, whose kinks in a cell the fit
    // evaluates in full take the mean of its sub-points (kept for the samples; M18 1.B'); the rest refined.
    const std::uint64_t per_dispatch = capped(max_threads(kShadowAaWorkgroupSize));
    auto found = detect_shadow_kinks(context, *kinks, *d.shadow_aa_inputs, d.luxels->buffer.handle(), d.output->handle(), scene.profile, settings,
                                     per_dispatch, submit);
    if (!found) return std::unexpected(found.error());
    std::vector<std::uint32_t> refine = found->luxels;
    if (fit) {
        const auto first_pass_start = std::chrono::steady_clock::now();
        FitSamples& samples = place_fit_samples(sample_scene, found->luxels, &d.first_pass_times);
        const FitEvalInputs inputs{d.nodes->buffer.handle(), d.triangles->buffer.handle(), direct_style_view(d.lights->buffer.handle(), *d.emitters),
                                   static_cast<std::uint32_t>(d.bvh.nodes.size())};
        auto first = fit_first_pass(sample_scene, scene, samples, found->luxels, inputs, d.output->handle(), submit, d.first_pass_times);
        if (!first) return std::unexpected(first.error());
        d.first_pass_direct = std::move(first->direct);
        refine = std::move(first->refine);
        d.first_pass_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - first_pass_start).count();
    }
    auto refined = refine_shadow_aa(context, *shadow_aa, *d.shadow_aa_inputs, d.output->handle(), d.bindings, d.push, scene.profile, settings,
                                    scene.lights.size() + d.emitters->total_points, per_dispatch, submit, refine);
    if (!refined) return std::unexpected(refined.error());
    last_kink_luxels = std::move(found->luxels);
    // Then the reconstruction, the composition (E + 0) + ambient, the output's reconstruction and the readback.
    auto compose_pool = DescriptorPool::create(context, 1, compose->kernel().binding_count);
    if (!compose_pool) return fail(compose_pool.error());
    const BufferBinding compose_bindings[] = {{d.output->handle(), 0, VK_WHOLE_SIZE},
                                              {d.output->handle(), 0, VK_WHOLE_SIZE},  // never read: no cells
                                              {d.no_cells->buffer.handle(), 0, VK_WHOLE_SIZE},
                                              {d.composed->handle(), 0, VK_WHOLE_SIZE}};
    auto compose_set = compose_pool->allocate(compose->set_layout(), compose_bindings);
    if (!compose_set) return fail(compose_set.error());
    const std::uint64_t luxel_count = scene.luxels.size();
    const std::uint64_t compose_per_dispatch = capped(max_threads(kComposeWorkgroupSize));
    auto done = run_commands(context, [&](VkCommandBuffer cb) {
        record_after_previous_work(cb);
        d.reconstruction->record(cb, 0);
        record_after_previous_work(cb);
        compose->bind(cb, *compose_set);
        for_each_chunk(0, luxel_count, compose_per_dispatch, [&](std::uint64_t first, std::uint64_t count) {
            ComposePushConstants p;
            p.luxel_offset = static_cast<std::uint32_t>(first);
            p.luxel_count = static_cast<std::uint32_t>(count);
            p.cell_count = 0;
            p.ambient[0] = scene.ambient.x;
            p.ambient[1] = scene.ambient.y;
            p.ambient[2] = scene.ambient.z;
            compose->push(cb, p);
            compose->dispatch(cb, p.luxel_count);
        });
        d.reconstruction->record(cb, 1);
        record_readback(cb, d.composed->handle(), d.readback->handle(), d.output_bytes);
    });
    if (!done) return fail(done.error());
    return {};
}

std::expected<void, scene::BakeError> VkBaker::Impl::collect_direct_fit(const scene::SampleScene& sample_scene, DirectBake& d,
                                                                        scene::BakeResult& result) {
    const auto fit_start = std::chrono::steady_clock::now();
    FitCollectReport fit_times = d.first_pass_times;
    FitSamples& samples = place_fit_samples(sample_scene, {}, &fit_times);  // placed already when the anti-aliasing ran
    auto points = collect_fit_points(context, direct, d.per_dispatch, settings.max_direct_rays_per_submission, sample_scene, sample_scene.scene,
                                     *current.fit_refined, std::span<const math::Vec3>(result.irradiance).first(sample_scene.luxel_count), {},
                                     {d.nodes->buffer.handle(), d.triangles->buffer.handle(), direct_style_view(d.lights->buffer.handle(), *d.emitters),
                                      static_cast<std::uint32_t>(d.bvh.nodes.size())},
                                     &fit_times, &samples, settings.fit_smooth_output_levels, d.first_pass_direct);
    if (!points) return std::unexpected(points.error());
    result.fit_points = std::move(*points);
    stats.fit_point_count = result.fit_points.size();
    stats.fit_sample_count = fit_times.evaluated;
    stats.fit_ms = d.first_pass_ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fit_start).count();
    stats.fit_host_ms = fit_times.host_ms;
    stats.fit_gpu_ms = fit_times.gpu_ms;
    return {};
}

std::expected<scene::BakeResult, scene::BakeError> VkBaker::Impl::bake_direct(const scene::SampleScene& sample_scene) {
    // Ambient occlusion darkens the bounced light (milestone 30): a bake without bounces has none to darken.
    if (settings.ao.on()) {
        return std::unexpected(scene::BakeError{scene::BakeErrorCode::InvalidScene, "ambient occlusion (-ao) needs global illumination (bounces >= 1)"});
    }
    DirectBake d;
    if (auto prepared = prepare_direct(sample_scene, d); !prepared) return std::unexpected(prepared.error());
    if (auto ran = run_direct_submissions(sample_scene, d); !ran) return std::unexpected(ran.error());
    last_kink_luxels.clear();
    if (d.shadow_aa_on) {
        if (auto ran = run_shadow_aa(sample_scene, d); !ran) return std::unexpected(ran.error());
    }
    auto result = scene::to_bake_result(d.readback->mapped().first(static_cast<std::size_t>(d.output_bytes)));
    if (!result) return result;
    // The lightmap fit's samples (FitSamples.h): nothing indirect in a direct-only bake.
    if (settings.collect_fit_samples && !sample_scene.scene.fit_topology.empty()) {
        if (auto fitted = collect_direct_fit(sample_scene, d, *result); !fitted) return std::unexpected(fitted.error());
    }
    return result;
}

std::expected<scene::BakeResult, scene::BakeError> VkBaker::bake(const scene::BakeScene& scene) {
    if (auto valid = scene::validate_scene(scene); !valid) return std::unexpected(valid.error());
    if (auto valid = impl_->check_settings(); !valid) return std::unexpected(valid.error());
    // A single bake's own state (it decides its own refined cells).
    const Impl::BakeScope baking(*impl_);
    impl_->clear_last_results();
    if (scene.luxels.empty()) return scene::BakeResult{};
    // Footprint sub-samples are baked as extra luxels after the scene's own (scene/SampleScene.h),
    // resolved into their luxels, and dropped from the result.
    const scene::SampleScene sample_scene = scene::make_sample_scene(scene);
    auto result = impl_->settings.bounces == 0 ? impl_->bake_direct(sample_scene) : impl_->bake_bounced(sample_scene);
    if (result) result->irradiance.resize(sample_scene.luxel_count);
    return result;
}

}  // namespace hlradc::baker
