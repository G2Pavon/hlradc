#pragma once

// cascade.comp: one level of the surface radiance cascades per dispatch (the
// port of cascade::trace_interval / cascade::merge_level).

#include <baker/kernels/KernelInterface.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hlradc::baker {

/// Local workgroup size of cascade.comp (layout(local_size_x = 64)).
inline constexpr std::uint32_t kCascadeWorkgroupSize = 64;

/// Storage buffers cascade.comp binds: 0 BVH nodes, 1 BVH triangles, 2 occluder faces,
/// 3 faces, 4 source irradiance, 5 charts, 6 probes, 7 bin centres, 8 sub-rays,
/// 9 intervals (INTERVALS output), 10 upper merged (MERGE input), 11 merged (MERGE output),
/// 12 records (the level's record cache), 13 record offsets (first record of each probe),
/// 14 level-0 weights (cascade::pack_level0_weights: per cell kNoProbe or its 16 shaded weights),
/// 15 output list (CASCADE_READ_OUTPUTS, levels >= 1: the level-local outputs some lower merge reads, ascending),
/// 16 read mask (CASCADE_READ_OUTPUTS, RECORD_ONLY: one bit per output of level + 1, set by a missing segment),
/// 17 record luxels (CASCADE_SHADING: per scene luxel its face and its column and row in the face; pack_record_luxels).
inline constexpr std::uint32_t kCascadeBindingCount = 18;

/// Specialization constant 0 of cascade.comp.
enum class CascadeMode : std::uint32_t {
    Intervals = 0,  ///< Raw (J, beta, first hit) per (probe, bin, link): tests and diagnostics.
    Merge = 1,      ///< Merged, pre-averaged radiance per parent bin (levels >= 1) or cell irradiance (level 0).
    /// One invocation per traced segment: its record and nothing else (milestone 20; VkBakerSettings::
    /// record_pass). The level's MERGE then replays the records, which reproduces a traced hit bit for
    /// bit. Push constants: probe_first / probe_count = the probes the dispatch's records belong to,
    /// output_probe_first = the level-local index of its first record, luxel_count = its records.
    RecordOnly = 2,
};

/// Specialization constant 1 of cascade.comp: the record cache of MERGE mode. Every bounce
/// traces the same segments (only the source irradiance changes), so the first bounce can record
/// each segment's closest triangle and later bounces intersect that triangle alone, which yields
/// the same hit bit for bit. One 32-bit record per traced segment (a shading record by default,
/// cascade/ShadingRecord.h; else the BVH primitive; kNoHit on a miss), numbered per level: probe p's records start at `record_offsets[p]`, bin-major, then links (or
/// sub-rays) in order.
enum class RecordMode : std::uint32_t {
    Off = 0,     ///< Trace through the BVH.
    Record = 1,  ///< Trace, and store each segment's hit in the level's records.
    Replay = 2,  ///< Intersect only the recorded triangle.
};

/// Push constants of cascade.comp; std430 layout, 128 bytes (see the shader for each member).
struct CascadePushConstants {
    std::uint32_t level{0};
    std::uint32_t probe_base{0};
    std::uint32_t probe_first{0};
    std::uint32_t probe_count{0};
    std::uint32_t bins{0};
    std::uint32_t center_base{0};
    std::uint32_t parent_center_base{0};
    std::uint32_t sub_base{0};
    std::uint32_t rays_per_bin{1};
    std::uint32_t upper_base{0};
    std::uint32_t node_count{0};
    std::uint32_t face_count{0};
    std::uint32_t occluder_face_count{0};
    std::uint32_t luxel_count{0};
    std::uint32_t output_probe_first{0};
    float inv_rays_per_bin{1.0f};
    float sky_radiance[4]{0.0f, 0.0f, 0.0f, 0.0f};
    /// The sky radiance of styles 1..3 of a batch (cascade_batch.glsl's sky_of_style; style 0 is
    /// `sky_radiance`, the only one the single-style path reads). M14 phase 2.
    float sky_radiance_1[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float sky_radiance_2[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float sky_radiance_3[4]{0.0f, 0.0f, 0.0f, 0.0f};

    /// Slot of style `style` (0..3) of a batch.
    [[nodiscard]] float* sky_of_style(std::uint32_t style) noexcept {
        return style == 0 ? sky_radiance : style == 1 ? sky_radiance_1 : style == 2 ? sky_radiance_2 : sky_radiance_3;
    }
};
// 128 bytes: the minimum maxPushConstantsSize every Vulkan device guarantees.
static_assert(sizeof(CascadePushConstants) == 128);
static_assert(offsetof(CascadePushConstants, inv_rays_per_bin) == 60);
static_assert(offsetof(CascadePushConstants, sky_radiance) == 64);  // a vec4: 16-aligned
static_assert(offsetof(CascadePushConstants, sky_radiance_1) == 80);
static_assert(offsetof(CascadePushConstants, sky_radiance_3) == 112);

inline constexpr KernelInterface kCascadeKernel{"cascade", kCascadeBindingCount, sizeof(CascadePushConstants), kCascadeWorkgroupSize};

/// Specialization constants of cascade.comp.
inline constexpr std::uint32_t kCascadeModeConstantId = 0;   ///< CascadeMode
inline constexpr std::uint32_t kRecordModeConstantId = 1;  ///< RecordMode (MERGE only)
/// Lightstyles sharing one MERGE gather (milestone 13): 1 (the default) is the single-style path;
/// 2..kMaxBatchStyles read E_src and upper_merged and write merged INTERLEAVED (value i of style s
/// at i * styles + s), one hit shaded per style, each style bit-identical to its own gather.
inline constexpr std::uint32_t kCascadeStylesConstantId = 2;
inline constexpr std::uint32_t kMaxBatchStyles = 8;
/// The slots of a batch that can carry a sky radiance (CascadePushConstants holds four; a scene has one
/// sky style, which the baker puts in one of them: milestone 20 step 4.1). Styles in later slots have none.
inline constexpr std::uint32_t kBatchSkySlots = 4;

/// Specialization constant 3 of cascade.comp (milestone 19 step 1.1): the records' format.
/// 0 (kCascadeRecords32): one 32-bit word per record. 1 (kCascadeRecords24): four 24-bit records in three
/// words, record r in slot r % 4 of group r / 4, i.e. bits 24 (r % 4) .. 24 (r % 4) + 23 of the
/// 96-bit little-endian group at word 3 (r / 4); a miss is kPackedRecordMiss. A quarter less
/// memory, the same hits: replay intersects the same triangle either way.
inline constexpr std::uint32_t kCascadeRecordPackConstantId = 3;
inline constexpr std::uint32_t kCascadeRecords32 = 0;
inline constexpr std::uint32_t kCascadeRecords24 = 1;
/// A miss in a packed record (PACKED_RECORD_MISS in cascade_constants.glsl); BVH primitives must be below it.
inline constexpr std::uint32_t kPackedRecordMiss = 0x00FFFFFFu;
/// Records per packed group and the group's words.
inline constexpr std::uint32_t kPackedRecordsPerGroup = 4;
inline constexpr std::uint32_t kPackedWordsPerGroup = 3;

/// Whether records can be packed: primitives below kPackedRecordMiss, and every MERGE invocation
/// writing whole groups. An invocation writes the records of 4 bins (levels >= 1) or 16 (level 0)
/// of one probe, bin-major, starting at the probe's record offset: so every probe's offset must be
/// a multiple of kPackedRecordsPerGroup (bins_at(n) = 16 x 4^n makes them so; checked anyway).
[[nodiscard]] inline bool primitive_records_packable(std::uint64_t triangles, std::span<const std::uint32_t> record_offsets) noexcept {
    if (triangles >= kPackedRecordMiss) return false;
    for (const std::uint32_t o : record_offsets) {
        if (o % kPackedRecordsPerGroup != 0) return false;
    }
    return true;
}

/// Bytes of `records` records in either format (packed: a multiple of 4 records, rounded up).
[[nodiscard]] constexpr std::uint64_t hit_record_bytes(std::uint64_t records, bool packed) noexcept {
    return packed ? (records + kPackedRecordsPerGroup - 1) / kPackedRecordsPerGroup * kPackedWordsPerGroup * 4u : records * 4u;
}

/// CPU twin of cascade_trace.glsl's load_hit_record on packed words: record r (kNoHit on a miss, as a
/// 32-bit record holds it).
[[nodiscard]] constexpr std::uint32_t unpack_hit_record(std::span<const std::uint32_t> words, std::uint64_t r) noexcept {
    const std::uint64_t base = r / kPackedRecordsPerGroup * kPackedWordsPerGroup;
    std::uint32_t v = 0;
    switch (r % kPackedRecordsPerGroup) {
        case 0: v = words[base] & 0x00FFFFFFu; break;
        case 1: v = (words[base] >> 24) | ((words[base + 1] & 0x0000FFFFu) << 8); break;
        case 2: v = (words[base + 1] >> 16) | ((words[base + 2] & 0x000000FFu) << 16); break;
        default: v = words[base + 2] >> 8; break;
    }
    return v == kPackedRecordMiss ? 0xFFFFFFFFu : v;
}

/// CPU twin of cascade_trace.glsl's store_hit_record: 32-bit records (kNoHit on a miss) packed in
/// groups of four (a partial last group padded with misses).
[[nodiscard]] inline std::vector<std::uint32_t> pack_hit_records(std::span<const std::uint32_t> records) {
    std::vector<std::uint32_t> words(hit_record_bytes(records.size(), true) / 4u, 0u);
    for (std::size_t g = 0; g * kPackedRecordsPerGroup < records.size(); ++g) {
        std::uint32_t v[kPackedRecordsPerGroup];
        for (std::size_t k = 0; k < kPackedRecordsPerGroup; ++k) {
            const std::size_t r = g * kPackedRecordsPerGroup + k;
            v[k] = r < records.size() && records[r] != 0xFFFFFFFFu ? (records[r] & kPackedRecordMiss) : kPackedRecordMiss;
        }
        words[3 * g] = v[0] | (v[1] << 24);
        words[3 * g + 1] = (v[1] >> 8) | (v[2] << 16);
        words[3 * g + 2] = (v[2] >> 16) | (v[3] << 8);
    }
    return words;
}

/// Specialization constant 4 of cascade.comp (speed plan S2): unread
/// upper outputs are skipped. An upper output enters a merge only as beyond * transmittance, and a
/// segment's transmittance is 0 on a hit: an output that no open segment of a READ lower output
/// reaches never changes a bit of the result, so it is neither recorded nor merged (it keeps a finite
/// value, 0). 1: RECORD_ONLY sets the read-mask bit (binding 16) of the upper output behind every
/// missing segment, and on levels >= 1 both RECORD_ONLY and MERGE run over the output list (binding
/// 15) instead of every output of the dispatch's probes:
///   * MERGE: invocation i computes output read_list[probe_first + i], probe_count entries;
///   * RECORD_ONLY: invocation i is slot i % (4 * kReadMaskSlotsPerBin) of the listed output
///     read_list[output_probe_first + i / (4 * slots)], luxel_count invocations; a slot beyond its
///     probe's segments per bin idles. Records keep their numbering (record_offsets), so replay is unchanged.
inline constexpr std::uint32_t kCascadeReadOutputsConstantId = 4;
/// Shading records (milestone 25 C2; cascade/ShadingRecord.h): 1 = every hit shaded through a 32-bit record, the
/// record cache holds those records and a replay gathers from one without a ray (always unpacked).
inline constexpr std::uint32_t kCascadeShadingConstantId = 5;
/// Segment slots per bin of a listed output in RECORD_ONLY with CASCADE_READ_OUTPUTS: max(4 links, m^2 sub-rays).
[[nodiscard]] constexpr std::uint32_t read_mask_slots_per_bin(std::uint32_t rays_per_bin) noexcept {
    return rays_per_bin > 4u ? rays_per_bin : 4u;
}

/// The MERGE pipelines of cascade.comp, in this order (index = cascade_merge_variant): RecordMode Off,
/// Record, Replay with 32-bit records, then Record, Replay with packed records, then Replay over the
/// read list (CASCADE_READ_OUTPUTS) with 32-bit and with packed records.
/// Then, with shading records (kCascadeShadingConstantId; never packed): Off, Record, Replay, Replay over the list.
[[nodiscard]] constexpr std::size_t cascade_merge_variant(RecordMode cache, bool packed, bool read_outputs = false, bool shading = false) noexcept {
    if (shading) return read_outputs && cache == RecordMode::Replay ? 10u : 7u + static_cast<std::size_t>(cache);
    if (read_outputs && cache == RecordMode::Replay) return packed ? 6u : 5u;
    return cache == RecordMode::Off ? 0u : static_cast<std::size_t>(cache) + (packed ? 2u : 0u);
}
inline constexpr std::size_t kCascadeMergeVariants = 11;

/// The RECORD_ONLY pipelines of cascade.comp (one lightstyle: the pass shades nothing): 32-bit
/// records, then packed ones (which the pass ORs into zeroed words atomically, four invocations sharing
/// a group's three words); then the same two with CASCADE_READ_OUTPUTS.
/// Then the two with shading records (never packed).
[[nodiscard]] constexpr std::size_t cascade_record_variant(bool packed, bool read_outputs = false, bool shading = false) noexcept {
    if (shading) return 4u + (read_outputs ? 1u : 0u);
    return (packed ? 1u : 0u) + (read_outputs ? 2u : 0u);
}
inline constexpr std::size_t kCascadeRecordVariants = 6;

}  // namespace hlradc::baker
