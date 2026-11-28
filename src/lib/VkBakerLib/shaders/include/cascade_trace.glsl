// Interval tracing of the surface radiance cascades: a port of the CPU reference in
// src/lib/CascadeLib/src/CascadeTwin.cpp (sample_lightmap, hit_radiance, trace_interval), with
// the same evaluation order. Every float operation that feeds a result is `precise`, so the GPU may
// not fuse multiply-adds the CPU does not perform; the rays themselves are built without sqrt or
// division (a segment is traced as the unnormalised ray start + t * (end - start), t in [0, 1]),
// so CPU and GPU trace bit-identical rays. tst_vk_cascade_trace.cpp checks the parity.
//
// Contract with the including shader: everything hit_shading.glsl needs, plus (`readonly`)
//     buffer Charts        { GpuChart charts[]; };
//     buffer Probes        { GpuProbe probes[]; };          // all levels, level after level
//     buffer Centers       { GpuDirection centers[]; };     // bin centres, all levels
//     buffer SubRays       { GpuDirection sub_rays[]; };    // top-level sub-ray directions
// the record cache (spec constants RECORD_MODE with RECORD_MODE_OFF / _RECORD / _REPLAY and
// CASCADE_RECORD_PACK, the records' format, and
//     buffer SegmentRecords    { uint segment_records[]; };
//     buffer RecordOffsets { uint record_offsets[]; };     // readonly
// ), the shading records (spec constant CASCADE_SHADING and `buffer RecordLuxels { uint record_luxels[]; }`), and a push-constant block `params` with the members used below (see cascade.comp), then
// include bvh_traversal.glsl and this file.

#ifndef HLRADC_CASCADE_TRACE_GLSL
#define HLRADC_CASCADE_TRACE_GLSL

#include "hit_shading.glsl"

// Jittered directions (milestone 18 H6; cascade/Directions.h jitter_hash, jitter_pattern): the same
// unsigned arithmetic as the CPU, so both pick the same copy of the direction table.
const uint NO_PATTERN = 0xFFFFFFFFu;

uint jitter_hash(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// The pattern of the probe with level-LOCAL index `probe` on `level` (NO_PATTERN when off).
// When patterns == 16, reads the 4-bit spatial Bayer pattern packed into GpuProbe::chart bits 24..27.
uint probe_jitter_pattern(GpuChart chart, GpuProbe probe, uint level, uint local_probe) {
    uint patterns = chart.jitter & 0xFFu;
    if (patterns == 0u) {
        return NO_PATTERN;
    }
    if (patterns == 16u) {
        return (probe.chart >> PROBE_PATTERN_SHIFT) & PROBE_PATTERN_MASK;
    }
    return jitter_hash(local_probe * 0x9E3779B1u + level * 0x85EBCA77u + 0x27D4EB2Fu) % patterns;
}

// cascade::corner_pattern: the pattern of a corner probe tracing to infinity, from its position key
// (GpuProbe::upper[0] of a PROBE_TRACES_TO_INFINITY cell; milestone 19 C2).
uint corner_pattern(GpuChart chart, uint key) {
    uint patterns = chart.jitter & 0xFFu;
    if (patterns == 0u) {
        return NO_PATTERN;
    }
    return jitter_hash(key) % patterns;
}

// Index of a plain bin-centre entry `index` in copy `pattern` (cascade::pack_directions: copy k at
// (k + 1) * the plain table's size, DirectionTable::center_offset(levels)); `per_bin` = 1 for the
// centres, rays_per_bin for the sub-rays.
uint jittered_index(GpuChart chart, uint index, uint pattern, uint per_bin) {
    if (pattern == NO_PATTERN) {
        return index;
    }
    uint levels = (chart.jitter >> 8u) & 0xFFu;
    uint plain = 16u * ((1u << (2u * levels)) - 1u) / 3u * per_bin;
    return (pattern + 1u) * plain + index;
}

// GpuProbe::chart without its flag, and whether the probe traces its bins to infinity: on its chart's
// top level, or a corner probe flagged PROBE_TRACES_TO_INFINITY (cascade::traces_to_infinity).
uint probe_chart(GpuProbe p) {
    return p.chart & PROBE_CHART_MASK;
}
bool probe_traces_to_infinity(GpuProbe p, uint level) {
    return level == charts[probe_chart(p)].top_level || (p.chart & PROBE_TRACES_TO_INFINITY) != 0u;
}

// The jittered copies of its sub-rays a probe traces per top-level bin: CascadeLayout::corner_copies
// (GpuChart::jitter bits 16..23) on a corner probe, else 1.
uint corner_copies(GpuProbe p, GpuChart c) {
    return (p.chart & (PROBE_TRACES_TO_INFINITY | PROBE_CORNER_HYBRID)) != 0u ? max(1u, (c.jitter >> 16u) & 0xFFu) : 1u;
}

// cascade::hybrid_corner_key: a hybrid corner probe's pattern key from its position (to 1/64 unit; x * 64
// is exact, so a fused multiply-add rounds as the CPU does) and chart (milestone 21).
uint hybrid_corner_key(vec3 p, uint chart) {
    uint qx = uint(int(floor(p.x * 64.0 + 0.5)));
    uint qy = uint(int(floor(p.y * 64.0 + 0.5)));
    uint qz = uint(int(floor(p.z * 64.0 + 0.5)));
    return jitter_hash(qx * 0x9E3779B1u ^ jitter_hash(qy * 0x85EBCA77u ^ jitter_hash(qz ^ chart * 0xC2B2AE35u)));
}

// A corner probe's own jittered copy: from GpuProbe::upper[0] (C2) or from its position (hybrid).
uint corner_own_pattern(GpuProbe p, GpuChart c) {
    return (p.chart & PROBE_CORNER_HYBRID) != 0u ? corner_pattern(c, hybrid_corner_key(p.position, probe_chart(p)))
                                                 : corner_pattern(c, p.upper[0]);
}

// Whether a probe is a hybrid corner probe below its chart's top level (cascade::is_corner_hybrid and not
// traces_to_infinity): its near-field rays over [0, t0], then its links (milestone 21).
bool probe_is_hybrid(GpuProbe p, uint level) {
    return (p.chart & PROBE_CORNER_HYBRID) != 0u && level != charts[probe_chart(p)].top_level;
}

// 1 / n for a power of two n, built from its exponent bits (exact, no division).
float inverse_power_of_two(uint n) {
    return uintBitsToFloat(uint(127 - findMSB(n)) << 23u);
}

// ChartIntervals::boundary[i].
float chart_boundary(GpuChart c, uint i) {
    return i < 4u ? c.boundary_lo[i] : c.boundary_hi[i - 4u];
}

// The records (CASCADE_RECORD_PACK). Packed: record r is slot r % 4 of group r / 4, the bits
// 24 (r % 4) .. 24 (r % 4) + 23 of the group's three words (baker::unpack_hit_record is the CPU twin).
// A MERGE invocation writes the records of whole groups (every probe's records start at a multiple of
// 4 and an invocation writes 4 or 16 bins of one probe) in ascending, contiguous order, so a group's
// words are assembled in registers and stored once, by their only writer.
uint cascade_pending_w0 = 0u;
uint cascade_pending_w1 = 0u;

uint load_hit_record(uint record) {
    if (CASCADE_RECORD_PACK == 0u) {
        return segment_records[record];
    }
    uint base = (record >> 2u) * 3u;
    uint slot = record & 3u;
    uint v;
    if (slot == 0u) {
        v = segment_records[base] & 0x00FFFFFFu;
    } else if (slot == 1u) {
        v = (segment_records[base] >> 24u) | ((segment_records[base + 1u] & 0x0000FFFFu) << 8u);
    } else if (slot == 2u) {
        v = (segment_records[base + 1u] >> 16u) | ((segment_records[base + 2u] & 0x000000FFu) << 16u);
    } else {
        v = segment_records[base + 2u] >> 8u;
    }
    return v == PACKED_RECORD_MISS ? NO_HIT : v;
}

void store_hit_record(uint record, uint primitive) {
    if (CASCADE_RECORD_PACK == 0u) {
        segment_records[record] = primitive;
        return;
    }
    uint v = primitive == NO_HIT ? PACKED_RECORD_MISS : primitive;
    uint base = (record >> 2u) * 3u;
    uint slot = record & 3u;
    if (slot == 0u) {
        cascade_pending_w0 = v;
    } else if (slot == 1u) {
        cascade_pending_w0 = cascade_pending_w0 | (v << 24u);
        cascade_pending_w1 = v >> 8u;
    } else if (slot == 2u) {
        segment_records[base] = cascade_pending_w0;
        segment_records[base + 1u] = cascade_pending_w1 | (v << 16u);
        cascade_pending_w0 = v >> 16u;
    } else {
        segment_records[base + 2u] = cascade_pending_w0 | (v << 8u);
    }
}

// The closest hit of origin + t * dir, t in [0, t_max], through the record cache. RECORD traces
// and stores the hit's BVH primitive (NO_HIT on a miss) in segment_records[record]; REPLAY intersects
// only the stored primitive with the same ray. intersect_triangle is the function the traversal
// itself uses on that primitive, with the same inputs, so it returns the traced t (and u, v) bit
// for bit, and a recorded miss stays a miss: replayed bounces equal traced ones exactly.
GpuHit cached_nearest_hit(vec3 origin, vec3 dir, float front_only_zone, float t_max, uint record) {
    if (RECORD_MODE == RECORD_MODE_REPLAY) {
        GpuHit hit = make_miss();
        uint primitive = load_hit_record(record);
        float t = 0.0;
        float u = 0.0;
        float v = 0.0;
        if (primitive != NO_HIT && intersect_triangle(origin, dir, primitive, 0.0, t_max, front_only_zone, t, u, v)) {
            hit.t = t;
            hit.primitive_id = primitive;
            hit.u = u;
            hit.v = v;
            hit.source_index = triangles[primitive].source_index;
            hit.hit_flag = 1u;
        }
        return hit;
    }
    GpuHit hit = cascade_nearest_hit(origin, dir, front_only_zone, t_max);
    if (RECORD_MODE == RECORD_MODE_RECORD) {
        store_hit_record(record, hit.hit_flag != 0u ? hit.primitive_id : NO_HIT);
    }
    return hit;
}

// Shading records (milestone 25 C2; cascade/ShadingRecord.h): with CASCADE_SHADING every hit is shaded through one, so
// the record a replay reads, the one the record pass stores and the one an uncached level makes in registers are
// the same word and shade the same bytes.
uint quantise_shading_weight(float f) {
    precise float scaled = f * 31.0;
    precise float rounded = floor(scaled + 0.5);
    return rounded <= 0.0 ? 0u : rounded >= 31.0 ? 31u : uint(rounded);
}

// cascade::shading_record: hit_radiance's black cases, then sample_lightmap's cell and fractions in 31 steps.
uint shading_record_of(uint source, vec3 point, vec3 dir) {
    if (source >= params.occluder_face_count) {
        return SHADING_BLACK;
    }
    uint face = occluder_face[source];
    if (face >= params.face_count) {
        return SHADING_BLACK;
    }
    GpuFace s = faces[face];
    if (dot3(s.normal, dir) >= 0.0 || (s.flags & GPU_FACE_LIGHTMAPPED) == 0u) {
        return SHADING_BLACK;
    }
    int width = int(s.size & 0xFFFFu);
    int height = int(s.size >> 16u);
    precise float xu = dot3(point, s.lightmap_s) + s.lightmap_offset_u;
    precise float yv = dot3(point, s.lightmap_t) + s.lightmap_offset_v;
    float x = clamp(xu, 0.0, float(width - 1));
    float y = clamp(yv, 0.0, float(height - 1));
    int i0 = min(int(x), max(width - 2, 0));
    int j0 = min(int(y), max(height - 2, 0));
    precise float fx = clamp(x - float(i0), 0.0, 1.0);
    precise float fy = clamp(y - float(j0), 0.0, 1.0);
    uint luxel = s.first_luxel + uint(j0 * width + i0);
    if (luxel >= SHADING_LUXEL_LIMIT) {
        return SHADING_BLACK;
    }
    return luxel | (quantise_shading_weight(fx) << SHADING_LUXEL_BITS) | (quantise_shading_weight(fy) << (SHADING_LUXEL_BITS + 5u));
}

// The record of the closest hit of origin + t * dir, t in [0, t_max] (NO_HIT on a miss); the hit point is the
// one the shading has always used (origin + dir * t).
uint traced_shading_record(vec3 origin, vec3 dir, float front_only_zone, float t_max) {
    if (params.node_count == 0u) {
        return NO_HIT;
    }
    float t_hit;
    uint source_index;
    if (!bvh_nearest_surface(origin, dir, front_only_zone, t_max, t_hit, source_index)) {
        return NO_HIT;
    }
    precise vec3 point = origin + dir * t_hit;
    return shading_record_of(source_index, point, dir);
}

// cascade::shade_record: albedo / pi times the bilinear blend of the cell's four source luxels with the record's
// weights, in sample_lightmap's order. A record at or above SHADING_BLACK (black, miss) is black.
// Reads only faces[face].size and faces[face].albedo (16 B instead of the full 80 B GpuFace) and uses
// record & SHADING_LUXEL_MASK directly as k00 (first_luxel + j0 * width + i0).
vec3 shade_record(uint record) {
    if (record >= SHADING_BLACK) {
        return vec3(0.0);
    }
    uint k00 = record & SHADING_LUXEL_MASK;
    uint cell = record_luxels[k00];
    uint face_idx = cell & 0x1FFFFu;
    int i0 = int((cell >> 17u) & 31u);
    int j0 = int((cell >> 22u) & 31u);
    uint packed_size = faces[face_idx].size;
    int width = int(packed_size & 0xFFFFu);
    int height = int(packed_size >> 16u);
    uint di = (i0 + 1 < width) ? 1u : 0u;
    uint dj = (j0 + 1 < height) ? uint(width) : 0u;
    precise float fx = float((record >> SHADING_LUXEL_BITS) & SHADING_WEIGHT_MASK) * uintBitsToFloat(SHADING_STEP_BITS);
    precise float fy = float((record >> (SHADING_LUXEL_BITS + 5u)) & SHADING_WEIGHT_MASK) * uintBitsToFloat(SHADING_STEP_BITS);
    uint k01 = k00 + dj;
    vec3 e00 = source_at(k00);
    vec3 e10 = source_at(k00 + di);
    vec3 e01 = source_at(k01);
    vec3 e11 = source_at(k01 + di);
    precise vec3 bottom = e00 * (1.0 - fx) + e10 * fx;
    precise vec3 top = e01 * (1.0 - fx) + e11 * fx;
    precise vec3 result = bottom * (1.0 - fy) + top * fy;
    precise vec3 reflected = faces[face_idx].albedo * result * INV_PI;
    return reflected;
}

// A record stored by an invocation that owns only that record (CASCADE_MODE RECORD_ONLY: one invocation
// per segment, so four invocations share a packed group's three words): the 24 bits are OR-ed into the
// words atomically, which requires the buffer zeroed before the pass. 32-bit records: a plain store.
void store_hit_record_shared(uint record, uint primitive) {
    if (CASCADE_RECORD_PACK == 0u) {
        segment_records[record] = primitive;
        return;
    }
    uint v = primitive == NO_HIT ? PACKED_RECORD_MISS : primitive;
    uint base = (record >> 2u) * 3u;
    uint slot = record & 3u;
    if (slot == 0u) {
        atomicOr(segment_records[base], v);
    } else if (slot == 1u) {
        atomicOr(segment_records[base], v << 24u);
        atomicOr(segment_records[base + 1u], v >> 8u);
    } else if (slot == 2u) {
        atomicOr(segment_records[base + 1u], v << 16u);
        atomicOr(segment_records[base + 2u], v >> 16u);
    } else {
        atomicOr(segment_records[base + 2u], v << 8u);
    }
}

// The record of ONE traced segment (CASCADE_MODE RECORD_ONLY; milestone 20): segment `r` of the probe in
// the cache's order (bin-major, then the bin's existing links, or its sub-rays and their copies), i.e.
// record `record` of the level. The ray is exactly the one trace_interval traces for that segment
// (the same expressions in the same order), walked through the BVH; only the primitive is kept.
// Segments one bin of `probe` traces on `level` (cascade::traced_segments_per_bin): its existing
// links below its chart's top level, the m^2 sub-rays times its jittered copies when it traces to infinity.
uint segments_per_bin(GpuProbe probe, uint level) {
    if (probe_traces_to_infinity(probe, level)) {
        return params.rays_per_bin * corner_copies(probe, charts[probe_chart(probe)]);
    }
    uint links = 0u;
    for (uint k = 0u; k < 4u; ++k) {
        links += probe.upper[k] != NO_PROBE ? 1u : 0u;
    }
    if (probe_is_hybrid(probe, level)) {
        return params.rays_per_bin * corner_copies(probe, charts[probe_chart(probe)]) + links;  // near rays, then links
    }
    return links;
}

// What the record pass stores for a traced hit: its shading record (CASCADE_SHADING), else its BVH primitive.
uint record_word(GpuHit hit, vec3 origin, vec3 dir) {
    if (hit.hit_flag == 0u) {
        return NO_HIT;
    }
    if (CASCADE_SHADING != 0u) {
        precise vec3 point = origin + dir * hit.t;
        return shading_record_of(hit.source_index, point, dir);
    }
    return hit.primitive_id;
}

void trace_record(uint probe_index, uint r, uint record) {
    GpuProbe probe = probes[probe_index];
    uint chart_idx = probe_chart(probe);
    GpuChart chart = charts[chart_idx];
    uint level = params.level;
    bool is_top_level = (level == chart.top_level);
    bool top = is_top_level || (probe.chart & PROBE_TRACES_TO_INFINITY) != 0u;
    bool hybrid = (probe.chart & PROBE_CORNER_HYBRID) != 0u && !is_top_level;
    float begin = level == 0u ? 0.0 : chart_boundary(chart, level - 1u);
    bool corner_top = (probe.chart & PROBE_TRACES_TO_INFINITY) != 0u && !is_top_level;
    float front_only_zone = level == 0u ? (corner_top ? FRONT_ONLY_ZONE : chart.level0_front_only_zone) : 0.0;

    uint copies = corner_copies(probe, chart);
    uint near_rays = hybrid ? params.rays_per_bin * copies : 0u;
    uint per_bin;
    if (top) {
        per_bin = params.rays_per_bin * copies;
    } else {
        uint links = (probe.upper[0] != NO_PROBE ? 1u : 0u) + (probe.upper[1] != NO_PROBE ? 1u : 0u) +
                     (probe.upper[2] != NO_PROBE ? 1u : 0u) + (probe.upper[3] != NO_PROBE ? 1u : 0u);
        per_bin = near_rays + links;
    }
    if (per_bin == 0u) {
        return;  // a probe that traces nothing owns no record
    }
    uint bin = r / per_bin;
    uint rank = r % per_bin;

    precise vec3 lift = chart.normal * NORMAL_OFFSET_EPSILON;
    precise vec3 start = probe.position + lift;
    uint own = (probe.chart & (PROBE_TRACES_TO_INFINITY | PROBE_CORNER_HYBRID)) != 0u
                   ? corner_own_pattern(probe, chart)
                   : probe_jitter_pattern(chart, probe, level, probe_index - params.probe_base);
    if (level > 0u) {
        vec3 parent_dir = chart_to_world(chart, centers[jittered_index(chart, params.parent_center_base + bin / BRANCHING, own, 1u)].direction);
        precise vec3 advanced = start + parent_dir * begin;
        start = advanced;
    }

    if (rank < near_rays) {
        // A hybrid corner probe's near-field ray (cascade::corner_near_ray).
        uint first = params.sub_base + bin * params.rays_per_bin;
        uint s = rank % params.rays_per_bin;
        uint copy = rank / params.rays_per_bin;
        uint pattern = copy == 0u || own == NO_PATTERN ? own : (own + copy) % (chart.jitter & 0xFFu);
        vec3 dir = chart_to_world(chart, sub_rays[jittered_index(chart, first + s, pattern, params.rays_per_bin)].direction);
        if (CASCADE_SHADING != 0u) {
            store_hit_record_shared(record, traced_shading_record(start, dir, FRONT_ONLY_ZONE, chart_boundary(chart, 0u)));
        } else {
            GpuHit hit = cascade_nearest_hit(start, dir, FRONT_ONLY_ZONE, chart_boundary(chart, 0u));
            store_hit_record_shared(record, record_word(hit, start, dir));
        }
        return;
    }
    rank -= near_rays;
    if (!top) {
        // The rank-th existing link.
        uint link = 0u;
        uint seen = 0u;
        for (uint k = 0u; k < 4u; ++k) {
            if (probe.upper[k] != NO_PROBE) {
                if (seen == rank) {
                    link = k;
                }
                ++seen;
            }
        }
        GpuProbe upper = probes[params.upper_base + probe.upper[link]];
        uint end_pattern = probe_jitter_pattern(chart, upper, level + 1u, probe.upper[link]);
        vec3 dir = chart_to_world(chart, centers[jittered_index(chart, params.center_base + bin, end_pattern, 1u)].direction);
        precise vec3 end = upper.position + lift + dir * chart_boundary(chart, level);
        precise vec3 segment = end - start;
        uint word;
        if (CASCADE_SHADING != 0u) {
            word = traced_shading_record(start, segment, front_only_zone, 1.0);
        } else {
            GpuHit hit = cascade_nearest_hit(start, segment, front_only_zone, 1.0);
            word = record_word(hit, start, segment);
        }
        if (CASCADE_READ_OUTPUTS != 0u && word == NO_HIT) {
            // An open segment: the upper probe's output for this bin is read (speed plan S2).
            uint bit = probe.upper[link] * params.bins + bin;
            atomicOr(read_mask[bit >> 5u], 1u << (bit & 31u));
        }
        store_hit_record_shared(record, word);
    } else {
        uint first = params.sub_base + bin * params.rays_per_bin;
        uint s = rank % params.rays_per_bin;
        uint copy = rank / params.rays_per_bin;
        uint pattern = copy == 0u || own == NO_PATTERN ? own : (own + copy) % (chart.jitter & 0xFFu);
        vec3 dir = chart_to_world(chart, sub_rays[jittered_index(chart, first + s, pattern, params.rays_per_bin)].direction);
        if (CASCADE_SHADING != 0u) {
            store_hit_record_shared(record, traced_shading_record(start, dir, front_only_zone, CASCADE_INFINITY));
        } else {
            GpuHit hit = cascade_nearest_hit(start, dir, front_only_zone, CASCADE_INFINITY);
            store_hit_record_shared(record, record_word(hit, start, dir));
        }
    }
}

// The rank of existing link `link` among a probe's links, and their count.
uint link_rank(GpuProbe probe, uint link, out uint links) {
    links = 0u;
    uint rank = 0u;
    for (uint k = 0u; k < 4u; ++k) {
        if (probe.upper[k] != NO_PROBE) {
            rank += k < link ? 1u : 0u;
            ++links;
        }
    }
    return rank;
}

// cascade::corner_near_field: a hybrid corner probe's near-field rays of `bin` (level 0), J their hit
// radiance and beta the escaped share, each summed in ray order times 1 / m^2 then 1 / copies. Records
// bin * per_bin + t, the near rays first (milestone 21).
void corner_near_field(uint probe_index, uint bin, out vec3 j, out float beta) {
    GpuProbe probe = probes[probe_index];
    GpuChart chart = charts[probe_chart(probe)];
    uint copies = corner_copies(probe, chart);
    uint links;
    link_rank(probe, 0u, links);
    uint near_rays = params.rays_per_bin * copies;
    uint per_bin = near_rays + links;
    uint record_base = RECORD_MODE != RECORD_MODE_OFF ? record_offsets[probe_index] + bin * per_bin : 0u;
    if (CASCADE_SHADING != 0u && RECORD_MODE == RECORD_MODE_REPLAY) {
        precise vec3 radiance = vec3(0.0);
        uint escaped = 0u;
        for (uint t = 0u; t < near_rays; ++t) {
            uint rec = segment_records[record_base + t];
            if (rec == NO_HIT) {
                ++escaped;
            } else {
                radiance = radiance + shade_record(rec);
            }
        }
        precise vec3 averaged = radiance * params.inv_rays_per_bin;
        precise float escaped_share = float(escaped) * params.inv_rays_per_bin;
        if (copies > 1u) {
            precise vec3 scaled = averaged * inverse_power_of_two(copies);
            averaged = scaled;
            precise float scaled_share = escaped_share * inverse_power_of_two(copies);
            escaped_share = scaled_share;
        }
        j = averaged;
        beta = escaped_share;
        return;
    }
    uint own = corner_own_pattern(probe, chart);
    precise vec3 lift = chart.normal * NORMAL_OFFSET_EPSILON;
    precise vec3 start = probe.position + lift;
    uint first = params.sub_base + bin * params.rays_per_bin;
    float t_max = chart_boundary(chart, 0u);
    precise vec3 radiance = vec3(0.0);
    uint escaped = 0u;
    for (uint t = 0u; t < near_rays; ++t) {
        uint s = t % params.rays_per_bin;
        uint copy = t / params.rays_per_bin;
        uint pattern = copy == 0u || own == NO_PATTERN ? own : (own + copy) % (chart.jitter & 0xFFu);
        uint record = RECORD_MODE != RECORD_MODE_OFF ? record_base + t : 0u;
        if (RECORD_MODE == RECORD_MODE_REPLAY && load_hit_record(record) == NO_HIT) {
            ++escaped;  // a replayed ray that escaped: no ray needed
            continue;
        }
        if (CASCADE_SHADING != 0u) {
            vec3 dir = chart_to_world(chart, sub_rays[jittered_index(chart, first + s, pattern, params.rays_per_bin)].direction);
            uint rec = traced_shading_record(start, dir, FRONT_ONLY_ZONE, t_max);
            if (RECORD_MODE == RECORD_MODE_RECORD) {
                store_hit_record(record, rec);
            }
            if (rec == NO_HIT) {
                ++escaped;
            } else {
                radiance = radiance + shade_record(rec);
            }
            continue;
        }
        vec3 dir = chart_to_world(chart, sub_rays[jittered_index(chart, first + s, pattern, params.rays_per_bin)].direction);
        GpuHit hit = cached_nearest_hit(start, dir, FRONT_ONLY_ZONE, t_max, record);
        if (hit.hit_flag != 0u) {
            precise vec3 point = start + dir * hit.t;
            radiance = radiance + hit_radiance(hit.source_index, point, dir);
        } else {
            ++escaped;
        }
    }
    precise vec3 averaged = radiance * params.inv_rays_per_bin;
    precise float escaped_share = float(escaped) * params.inv_rays_per_bin;
    if (copies > 1u) {
        precise vec3 scaled = averaged * inverse_power_of_two(copies);
        averaged = scaled;
        precise float scaled_share = escaped_share * inverse_power_of_two(copies);
        escaped_share = scaled_share;
    }
    j = averaged;
    beta = escaped_share;
}

// cascade::trace_interval of a hybrid corner probe for link `link`, its near field (j, beta) given: the
// plain level-0 segment of that link; J + L * beta on a hit (transmittance 0), else J with beta.
GpuTracedSegment corner_hybrid_sample(uint probe_index, uint bin, uint link, vec3 j, float beta) {
    GpuProbe probe = probes[probe_index];
    GpuChart chart = charts[probe_chart(probe)];
    GpuTracedSegment result;
    result.radiance = j;
    result.transmittance = beta;
    result.hit_source = NO_HIT;
    result.hit_t = 0.0;
    result.traced = 1u;
    result.reserved = 0u;
    uint links;
    uint rank = link_rank(probe, link, links);
    uint record = RECORD_MODE != RECORD_MODE_OFF ? record_offsets[probe_index] + bin * (params.rays_per_bin * corner_copies(probe, chart) + links) +
                                                 params.rays_per_bin * corner_copies(probe, chart) + rank
                                           : 0u;
    if (RECORD_MODE == RECORD_MODE_REPLAY) {
        if (CASCADE_SHADING != 0u) {
            uint rec = segment_records[record];
            if (rec == NO_HIT) {
                return result;
            }
            precise vec3 lit = j + shade_record(rec) * beta;
            result.radiance = lit;
            result.transmittance = 0.0;
            result.hit_source = rec;
            return result;
        }
        if (load_hit_record(record) == NO_HIT) {
            return result;  // a replayed segment that hit nothing
        }
    }
    precise vec3 lift = chart.normal * NORMAL_OFFSET_EPSILON;
    precise vec3 start = probe.position + lift;
    GpuProbe upper = probes[params.upper_base + probe.upper[link]];
    uint end_pattern = probe_jitter_pattern(chart, upper, 1u, probe.upper[link]);
    vec3 dir = chart_to_world(chart, centers[jittered_index(chart, params.center_base + bin, end_pattern, 1u)].direction);
    precise vec3 end = upper.position + lift + dir * chart_boundary(chart, 0u);
    precise vec3 segment = end - start;
    if (CASCADE_SHADING != 0u) {
        uint rec = traced_shading_record(start, segment, chart.level0_front_only_zone, 1.0);
        if (RECORD_MODE == RECORD_MODE_RECORD) {
            store_hit_record(record, rec);
        }
        if (rec != NO_HIT) {
            precise vec3 lit = j + shade_record(rec) * beta;
            result.radiance = lit;
            result.transmittance = 0.0;
            result.hit_source = rec;
        }
        return result;
    }
    GpuHit hit = cached_nearest_hit(start, segment, chart.level0_front_only_zone, 1.0, record);
    if (hit.hit_flag != 0u) {
        precise vec3 point = start + segment * hit.t;
        precise vec3 lit = j + hit_radiance(hit.source_index, point, segment) * beta;
        result.radiance = lit;
        result.transmittance = 0.0;
        result.hit_source = hit.source_index;
        result.hit_t = hit.t;
    }
    return result;
}

// cascade::trace_interval for (probe_index into `probes`, bin, link) on params.level; the probe
// must not be on its chart's top level unless link == 0. Also reports the (first) hit.
GpuTracedSegment trace_interval(uint probe_index, uint bin, uint link) {
    if (probe_is_hybrid(probes[probe_index], params.level)) {
        vec3 j;
        float beta;
        corner_near_field(probe_index, bin, j, beta);
        return corner_hybrid_sample(probe_index, bin, link, j, beta);
    }
    GpuProbe probe = probes[probe_index];
    GpuChart chart = charts[probe_chart(probe)];
    uint level = params.level;
    bool top = probe_traces_to_infinity(probe, level);
    float begin = level == 0u ? 0.0 : chart_boundary(chart, level - 1u);
    // Level-0 rays leave the surface: near their origin only front faces block
    // (ChartIntervals::level0_front_only_zone); a corner probe's unit rays take the world front-only zone.
    bool corner_top = (probe.chart & PROBE_TRACES_TO_INFINITY) != 0u && level != chart.top_level;
    float front_only_zone = level == 0u ? (corner_top ? FRONT_ONLY_ZONE : chart.level0_front_only_zone) : 0.0;

    GpuTracedSegment result;
    result.radiance = vec3(0.0);
    result.transmittance = 0.0;
    result.hit_source = NO_HIT;
    result.hit_t = 0.0;
    result.traced = 1u;
    result.reserved = 0u;

    // A replayed segment with shading records needs no ray setup (no chart frame, no jitter hash, no centers load).
    if (RECORD_MODE == RECORD_MODE_REPLAY && CASCADE_SHADING != 0u) {
        if (!top) {
            uint links = 0u;
            uint rank = 0u;
            for (uint k = 0u; k < 4u; ++k) {
                if (probe.upper[k] != NO_PROBE) {
                    rank += k < link ? 1u : 0u;
                    ++links;
                }
            }
            uint rec = segment_records[record_offsets[probe_index] + bin * links + rank];
            if (rec == NO_HIT) {
                result.transmittance = 1.0;
            } else {
                result.radiance = shade_record(rec);
                result.hit_source = rec;
            }
            return result;
        }
        uint copies = corner_copies(probe, chart);
        uint per_bin = params.rays_per_bin * copies;
        uint record_base = record_offsets[probe_index] + bin * per_bin;
        precise vec3 radiance = vec3(0.0);
        for (uint t = 0u; t < per_bin; ++t) {
            uint rec = segment_records[record_base + t];
            if (rec != NO_HIT) {
                radiance = radiance + shade_record(rec);
                if (t == 0u) {
                    result.hit_source = rec;
                }
            } else {
                radiance = radiance + params.sky_radiance.xyz;
            }
        }
        precise vec3 averaged = radiance * params.inv_rays_per_bin;
        if (copies > 1u) {
            precise vec3 scaled = averaged * inverse_power_of_two(copies);
            averaged = scaled;
        }
        result.radiance = averaged;
        return result;
    }

    // A replayed segment that hit nothing needs no ray: its record says so (milestone 20; every gather
    // is a replay since the record pass, and most short segments end in free space).
    if (RECORD_MODE == RECORD_MODE_REPLAY && !top) {
        uint links = 0u;
        uint rank = 0u;
        for (uint k = 0u; k < 4u; ++k) {
            if (probe.upper[k] != NO_PROBE) {
                rank += k < link ? 1u : 0u;
                ++links;
            }
        }
        if (load_hit_record(record_offsets[probe_index] + bin * links + rank) == NO_HIT) {
            result.transmittance = 1.0;
            return result;
        }
    }

    // Where the parent bin's segment on the level below ended.
    precise vec3 lift = chart.normal * NORMAL_OFFSET_EPSILON;
    precise vec3 start = probe.position + lift;
    uint own = (probe.chart & (PROBE_TRACES_TO_INFINITY | PROBE_CORNER_HYBRID)) != 0u
                   ? corner_own_pattern(probe, chart)
                   : probe_jitter_pattern(chart, probe, level, probe_index - params.probe_base);
    if (level > 0u) {
        vec3 parent_dir = chart_to_world(chart, centers[jittered_index(chart, params.parent_center_base + bin / BRANCHING, own, 1u)].direction);
        precise vec3 advanced = start + parent_dir * begin;
        start = advanced;
    }

    if (!top) {
        GpuProbe upper = probes[params.upper_base + probe.upper[link]];
        uint end_pattern = probe_jitter_pattern(chart, upper, level + 1u, probe.upper[link]);
        vec3 dir = chart_to_world(chart, centers[jittered_index(chart, params.center_base + bin, end_pattern, 1u)].direction);
        precise vec3 end = upper.position + lift + dir * chart_boundary(chart, level);
        precise vec3 segment = end - start;
        // Record: the probe's records are bin-major, then its existing links in order.
        uint record = 0u;
        if (RECORD_MODE != RECORD_MODE_OFF) {
            uint links = 0u;
            uint rank = 0u;
            for (uint k = 0u; k < 4u; ++k) {
                if (probe.upper[k] != NO_PROBE) {
                    rank += k < link ? 1u : 0u;
                    ++links;
                }
            }
            record = record_offsets[probe_index] + bin * links + rank;
        }
        if (CASCADE_SHADING != 0u) {
            uint rec = traced_shading_record(start, segment, front_only_zone, 1.0);
            if (RECORD_MODE == RECORD_MODE_RECORD) {
                store_hit_record(record, rec);
            }
            if (rec != NO_HIT) {
                result.radiance = shade_record(rec);
                result.hit_source = rec;
            } else {
                result.transmittance = 1.0;
            }
            return result;
        }
        GpuHit hit = cached_nearest_hit(start, segment, front_only_zone, 1.0, record);
        if (hit.hit_flag != 0u) {
            precise vec3 point = start + segment * hit.t;
            result.radiance = hit_radiance(hit.source_index, point, segment);
            result.hit_source = hit.source_index;
            result.hit_t = hit.t;
        } else {
            result.transmittance = 1.0;
        }
        return result;
    }

    precise vec3 radiance = vec3(0.0);
    uint first = params.sub_base + bin * params.rays_per_bin;
    // A corner probe (PROBE_TRACES_TO_INFINITY) traces corner_copies(chart) jittered copies of its
    // sub-rays, copy j with pattern (own + j) mod K (CascadeLayout::corner_copies), records copy-major.
    uint copies = corner_copies(probe, chart);
    uint per_bin = params.rays_per_bin * copies;
    for (uint t = 0u; t < per_bin; ++t) {
        uint s = t % params.rays_per_bin;
        uint copy = t / params.rays_per_bin;
        uint pattern = copy == 0u || own == NO_PATTERN ? own : (own + copy) % (chart.jitter & 0xFFu);
        uint record = RECORD_MODE != RECORD_MODE_OFF ? record_offsets[probe_index] + bin * per_bin + t : 0u;
        if (RECORD_MODE == RECORD_MODE_REPLAY && load_hit_record(record) == NO_HIT) {
            radiance = radiance + params.sky_radiance.xyz;  // a replayed ray that escaped: no ray needed
            continue;
        }
        if (CASCADE_SHADING != 0u) {
            uint rec;
            if (RECORD_MODE == RECORD_MODE_REPLAY) {
                rec = segment_records[record];  // no ray: the record is the shading
            } else {
                vec3 dir = chart_to_world(chart, sub_rays[jittered_index(chart, first + s, pattern, params.rays_per_bin)].direction);
                rec = traced_shading_record(start, dir, front_only_zone, CASCADE_INFINITY);
                if (RECORD_MODE == RECORD_MODE_RECORD) {
                    store_hit_record(record, rec);
                }
            }
            if (rec != NO_HIT) {
                radiance = radiance + shade_record(rec);
                if (t == 0u) {
                    result.hit_source = rec;
                }
            } else {
                radiance = radiance + params.sky_radiance.xyz;
            }
            continue;
        }
        vec3 dir = chart_to_world(chart, sub_rays[jittered_index(chart, first + s, pattern, params.rays_per_bin)].direction);
        GpuHit hit = cached_nearest_hit(start, dir, front_only_zone, CASCADE_INFINITY, record);
        if (hit.hit_flag != 0u) {
            precise vec3 point = start + dir * hit.t;
            radiance = radiance + hit_radiance(hit.source_index, point, dir);
            if (t == 0u) {
                result.hit_source = hit.source_index;
                result.hit_t = hit.t;
            }
        } else {
            radiance = radiance + params.sky_radiance.xyz;
        }
    }
    precise vec3 averaged = radiance * params.inv_rays_per_bin;
    if (copies > 1u) {
        precise vec3 scaled = averaged * inverse_power_of_two(copies);  // exact: 1 / copies is a power of two
        averaged = scaled;
    }
    result.radiance = averaged;
    return result;
}

#endif
