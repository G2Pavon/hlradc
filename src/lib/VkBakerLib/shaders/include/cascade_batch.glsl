// Batched styles of the cascade MERGE kernel (milestone 13, phase 2): CASCADE_STYLES lightstyles share one
// gather. Every segment is traced (or its record replayed) ONCE and its hit shaded once per
// style, from interleaved per-style buffers (value of style `st` of element i at i * CASCADE_STYLES + st).
// Each style's channels go through exactly the operations, in exactly the order, of the single-style
// path (trace_interval / hit_radiance / bin_radiance of cascade_trace.glsl, hit_shading.glsl and
// cascade.comp), so every style's result equals its own bake bit for bit. The single-style path
// (CASCADE_STYLES == 1) never calls anything here.
//
// Contract with the including shader: cascade_trace.glsl and its contract, plus the spec constant
//     layout(constant_id = 2) const uint CASCADE_STYLES   (1 .. kMaxBatchStyles)
// declared before this file is included.

#ifndef HLRADC_CASCADE_BATCH_GLSL
#define HLRADC_CASCADE_BATCH_GLSL

// Every per-style array is sized by the specialization constant itself, so the pipeline the host
// specializes (CascadeKernel.h: kMaxBatchStyles bounds it) can never index past an array.

vec3 source_at_style(uint index, uint st) {
    return index < params.luxel_count ? source[index * CASCADE_STYLES + st].xyz : vec3(0.0);
}

// shade_record (cascade_trace.glsl) for every style: the cell once, each style's blend in the same order, so a style in
// a batch shades bit for bit as its own bake (milestone 25 C2).
void shade_record_batch(uint record, out vec3 result[CASCADE_STYLES]) {
    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
        result[st] = vec3(0.0);
    }
    if (record >= SHADING_BLACK) {
        return;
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
    vec3 albedo = faces[face_idx].albedo;
    uint k10 = k00 + di;
    uint k01 = k00 + dj;
    uint k11 = k01 + di;
    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
        vec3 e00 = source_at_style(k00, st);
        vec3 e10 = source_at_style(k10, st);
        vec3 e01 = source_at_style(k01, st);
        vec3 e11 = source_at_style(k11, st);
        precise vec3 bottom = e00 * (1.0 - fx) + e10 * fx;
        precise vec3 top = e01 * (1.0 - fx) + e11 * fx;
        precise vec3 sampled = bottom * (1.0 - fy) + top * fy;
        precise vec3 reflected = albedo * sampled * INV_PI;
        result[st] = reflected;
    }
}

// cascade::hit_radiance for every style: the face lookup, the side test and the bilinear lattice
// coordinates are the style-independent part.
// The sky radiance of style `st` of the batch (CascadePushConstants: one vec4 for each of the first four
// styles; the host puts the scene's one sky style among them, the later slots have no sky: baker::
// kBatchSkySlots).
vec3 sky_of_style(uint st) {
    return st == 0u ? params.sky_radiance.xyz
                    : st == 1u ? params.sky_radiance_1.xyz
                               : st == 2u ? params.sky_radiance_2.xyz : st == 3u ? params.sky_radiance_3.xyz : vec3(0.0);
}

void hit_radiance_batch(uint source, vec3 point, vec3 dir, out vec3 result[CASCADE_STYLES]) {
    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
        result[st] = vec3(0.0);
    }
    if (source >= params.occluder_face_count) {
        return;
    }
    uint face = occluder_face[source];
    if (face >= params.face_count) {
        return;
    }
    GpuFace s = faces[face];
    if (dot3(s.normal, dir) >= 0.0) {
        return;
    }
    if ((s.flags & GPU_FACE_LIGHTMAPPED) == 0u) {
        return;
    }
    int width = int(s.size & 0xFFFFu);
    int height = int(s.size >> 16u);
    precise float xu = dot3(point, s.lightmap_s) + s.lightmap_offset_u;
    precise float yv = dot3(point, s.lightmap_t) + s.lightmap_offset_v;
    float x = clamp(xu, 0.0, float(width - 1));
    float y = clamp(yv, 0.0, float(height - 1));
    int i0 = min(int(x), max(width - 2, 0));
    int j0 = min(int(y), max(height - 2, 0));
    int i1 = min(i0 + 1, width - 1);
    int j1 = min(j0 + 1, height - 1);
    precise float fx = clamp(x - float(i0), 0.0, 1.0);
    precise float fy = clamp(y - float(j0), 0.0, 1.0);
    uint base = s.first_luxel;
    uint k00 = base + uint(j0 * width + i0);
    uint k10 = base + uint(j0 * width + i1);
    uint k01 = base + uint(j1 * width + i0);
    uint k11 = base + uint(j1 * width + i1);
    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
        vec3 e00 = source_at_style(k00, st);
        vec3 e10 = source_at_style(k10, st);
        vec3 e01 = source_at_style(k01, st);
        vec3 e11 = source_at_style(k11, st);
        precise vec3 bottom = e00 * (1.0 - fx) + e10 * fx;
        precise vec3 top = e01 * (1.0 - fx) + e11 * fx;
        precise vec3 sampled = bottom * (1.0 - fy) + top * fy;
        precise vec3 reflected = s.albedo * sampled * INV_PI;
        result[st] = reflected;
    }
}

// trace_interval for every style: the geometry (rays, records, the hit) once, the radiance per
// style. `transmittance` is style-independent.
void trace_interval_batch(uint probe_index, uint bin, uint link, out vec3 radiance[CASCADE_STYLES],
                          out float transmittance) {
    GpuProbe probe = probes[probe_index];
    GpuChart chart = charts[probe_chart(probe)];
    uint level = params.level;
    bool top = probe_traces_to_infinity(probe, level);
    float begin = level == 0u ? 0.0 : chart_boundary(chart, level - 1u);
    bool corner_top = (probe.chart & PROBE_TRACES_TO_INFINITY) != 0u && level != chart.top_level;
    float front_only_zone = level == 0u ? (corner_top ? FRONT_ONLY_ZONE : chart.level0_front_only_zone) : 0.0;

    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
        radiance[st] = vec3(0.0);
    }
    transmittance = 0.0;

    // A replayed segment that hit nothing needs no ray: its record says so (cascade_trace.glsl's trace_interval).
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
            transmittance = 1.0;
            return;
        }
        if (CASCADE_SHADING != 0u) {
            shade_record_batch(segment_records[record_offsets[probe_index] + bin * links + rank], radiance);  // no ray
            return;
        }
    }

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
                shade_record_batch(rec, radiance);
            } else {
                transmittance = 1.0;
            }
            return;
        }
        GpuHit hit = cached_nearest_hit(start, segment, front_only_zone, 1.0, record);
        if (hit.hit_flag != 0u) {
            precise vec3 point = start + segment * hit.t;
            hit_radiance_batch(hit.source_index, point, segment, radiance);
        } else {
            transmittance = 1.0;
        }
        return;
    }

    precise vec3 sum[CASCADE_STYLES];
    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
        sum[st] = vec3(0.0);
    }
    uint first = params.sub_base + bin * params.rays_per_bin;
    uint copies = corner_copies(probe, chart);  // cascade_trace.glsl's trace_interval: corner probes' copies
    uint per_bin = params.rays_per_bin * copies;
    for (uint t = 0u; t < per_bin; ++t) {
        uint s = t % params.rays_per_bin;
        uint copy = t / params.rays_per_bin;
        uint pattern = copy == 0u || own == NO_PATTERN ? own : (own + copy) % (chart.jitter & 0xFFu);
        uint record = RECORD_MODE != RECORD_MODE_OFF ? record_offsets[probe_index] + bin * per_bin + t : 0u;
        if (RECORD_MODE == RECORD_MODE_REPLAY && load_hit_record(record) == NO_HIT) {
            for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                sum[st] = sum[st] + sky_of_style(st);  // a replayed ray that escaped: no ray needed
            }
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
                vec3 shaded[CASCADE_STYLES];
                shade_record_batch(rec, shaded);
                for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                    sum[st] = sum[st] + shaded[st];
                }
            } else {
                for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                    sum[st] = sum[st] + sky_of_style(st);
                }
            }
            continue;
        }
        vec3 dir = chart_to_world(chart, sub_rays[jittered_index(chart, first + s, pattern, params.rays_per_bin)].direction);
        GpuHit hit = cached_nearest_hit(start, dir, front_only_zone, CASCADE_INFINITY, record);
        if (hit.hit_flag != 0u) {
            precise vec3 point = start + dir * hit.t;
            vec3 shaded[CASCADE_STYLES];
            hit_radiance_batch(hit.source_index, point, dir, shaded);
            for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                sum[st] = sum[st] + shaded[st];
            }
        } else {
            for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                sum[st] = sum[st] + sky_of_style(st);
            }
        }
    }
    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
        precise vec3 averaged = sum[st] * params.inv_rays_per_bin;
        if (copies > 1u) {
            precise vec3 scaled = averaged * inverse_power_of_two(copies);
            averaged = scaled;
        }
        radiance[st] = averaged;
    }
}

// corner_near_field for every style: the rays (and records) once, J per style, beta shared (milestone 21).
void corner_near_field_batch(uint probe_index, uint bin, out vec3 j[CASCADE_STYLES], out float beta) {
    GpuProbe probe = probes[probe_index];
    GpuChart chart = charts[probe_chart(probe)];
    uint copies = corner_copies(probe, chart);
    uint links;
    link_rank(probe, 0u, links);
    uint near_rays = params.rays_per_bin * copies;
    uint per_bin = near_rays + links;
    uint own = corner_own_pattern(probe, chart);
    precise vec3 lift = chart.normal * NORMAL_OFFSET_EPSILON;
    precise vec3 start = probe.position + lift;
    uint first = params.sub_base + bin * params.rays_per_bin;
    float t_max = chart_boundary(chart, 0u);
    precise vec3 sum[CASCADE_STYLES];
    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
        sum[st] = vec3(0.0);
    }
    uint escaped = 0u;
    for (uint t = 0u; t < near_rays; ++t) {
        uint s = t % params.rays_per_bin;
        uint copy = t / params.rays_per_bin;
        uint pattern = copy == 0u || own == NO_PATTERN ? own : (own + copy) % (chart.jitter & 0xFFu);
        uint record = RECORD_MODE != RECORD_MODE_OFF ? record_offsets[probe_index] + bin * per_bin + t : 0u;
        if (RECORD_MODE == RECORD_MODE_REPLAY && load_hit_record(record) == NO_HIT) {
            ++escaped;
            continue;
        }
        if (CASCADE_SHADING != 0u) {
            uint rec;
            if (RECORD_MODE == RECORD_MODE_REPLAY) {
                rec = segment_records[record];  // no ray: the record is the shading
            } else {
                vec3 dir = chart_to_world(chart, sub_rays[jittered_index(chart, first + s, pattern, params.rays_per_bin)].direction);
                rec = traced_shading_record(start, dir, FRONT_ONLY_ZONE, t_max);
                if (RECORD_MODE == RECORD_MODE_RECORD) {
                    store_hit_record(record, rec);
                }
            }
            if (rec == NO_HIT) {
                ++escaped;
            } else {
                vec3 shaded[CASCADE_STYLES];
                shade_record_batch(rec, shaded);
                for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                    sum[st] = sum[st] + shaded[st];
                }
            }
            continue;
        }
        vec3 dir = chart_to_world(chart, sub_rays[jittered_index(chart, first + s, pattern, params.rays_per_bin)].direction);
        GpuHit hit = cached_nearest_hit(start, dir, FRONT_ONLY_ZONE, t_max, record);
        if (hit.hit_flag != 0u) {
            precise vec3 point = start + dir * hit.t;
            vec3 shaded[CASCADE_STYLES];
            hit_radiance_batch(hit.source_index, point, dir, shaded);
            for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                sum[st] = sum[st] + shaded[st];
            }
        } else {
            ++escaped;
        }
    }
    precise float escaped_share = float(escaped) * params.inv_rays_per_bin;
    if (copies > 1u) {
        precise float scaled_share = escaped_share * inverse_power_of_two(copies);
        escaped_share = scaled_share;
    }
    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
        precise vec3 averaged = sum[st] * params.inv_rays_per_bin;
        if (copies > 1u) {
            precise vec3 scaled = averaged * inverse_power_of_two(copies);
            averaged = scaled;
        }
        j[st] = averaged;
    }
    beta = escaped_share;
}

// corner_hybrid_sample for every style.
void corner_hybrid_sample_batch(uint probe_index, uint bin, uint link, vec3 j[CASCADE_STYLES], float beta,
                                out vec3 radiance[CASCADE_STYLES], out float transmittance) {
    GpuProbe probe = probes[probe_index];
    GpuChart chart = charts[probe_chart(probe)];
    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
        radiance[st] = j[st];
    }
    transmittance = beta;
    uint links;
    uint rank = link_rank(probe, link, links);
    uint record = RECORD_MODE != RECORD_MODE_OFF ? record_offsets[probe_index] + bin * (params.rays_per_bin * corner_copies(probe, chart) + links) +
                                                 params.rays_per_bin * corner_copies(probe, chart) + rank
                                           : 0u;
    if (RECORD_MODE == RECORD_MODE_REPLAY && load_hit_record(record) == NO_HIT) {
        return;
    }
    uint rec = NO_HIT;
    if (CASCADE_SHADING != 0u && RECORD_MODE == RECORD_MODE_REPLAY) {
        rec = segment_records[record];  // no ray: the record is the shading
    } else if (CASCADE_SHADING != 0u) {
        precise vec3 lift = chart.normal * NORMAL_OFFSET_EPSILON;
        precise vec3 start = probe.position + lift;
        GpuProbe upper = probes[params.upper_base + probe.upper[link]];
        uint end_pattern = probe_jitter_pattern(chart, upper, 1u, probe.upper[link]);
        vec3 dir = chart_to_world(chart, centers[jittered_index(chart, params.center_base + bin, end_pattern, 1u)].direction);
        precise vec3 end = upper.position + lift + dir * chart_boundary(chart, 0u);
        precise vec3 segment = end - start;
        rec = traced_shading_record(start, segment, chart.level0_front_only_zone, 1.0);
        if (RECORD_MODE == RECORD_MODE_RECORD) {
            store_hit_record(record, rec);
        }
    }
    if (CASCADE_SHADING != 0u) {
        if (rec != NO_HIT) {
            vec3 shaded[CASCADE_STYLES];
            shade_record_batch(rec, shaded);
            for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                precise vec3 lit = j[st] + shaded[st] * beta;
                radiance[st] = lit;
            }
            transmittance = 0.0;
        }
        return;
    }
    precise vec3 lift = chart.normal * NORMAL_OFFSET_EPSILON;
    precise vec3 start = probe.position + lift;
    GpuProbe upper = probes[params.upper_base + probe.upper[link]];
    uint end_pattern = probe_jitter_pattern(chart, upper, 1u, probe.upper[link]);
    vec3 dir = chart_to_world(chart, centers[jittered_index(chart, params.center_base + bin, end_pattern, 1u)].direction);
    precise vec3 end = upper.position + lift + dir * chart_boundary(chart, 0u);
    precise vec3 segment = end - start;
    GpuHit hit = cached_nearest_hit(start, segment, chart.level0_front_only_zone, 1.0, record);
    if (hit.hit_flag != 0u) {
        precise vec3 point = start + segment * hit.t;
        vec3 shaded[CASCADE_STYLES];
        hit_radiance_batch(hit.source_index, point, segment, shaded);
        for (uint st = 0u; st < CASCADE_STYLES; ++st) {
            precise vec3 lit = j[st] + shaded[st] * beta;
            radiance[st] = lit;
        }
        transmittance = 0.0;
    }
}

// I_n(p, b) for every style (cascade.comp's bin_radiance).
void bin_radiance_batch(uint probe_index, GpuProbe probe, uint rec_offset, bool top, bool hybrid, uint links, uint bin,
                        out vec3 result[CASCADE_STYLES]) {
    if (RECORD_MODE == RECORD_MODE_REPLAY && CASCADE_SHADING != 0u) {
        if (top) {
            uint copies = (probe.chart & (PROBE_TRACES_TO_INFINITY | PROBE_CORNER_HYBRID)) != 0u
                              ? max(1u, (charts[probe_chart(probe)].jitter >> 16u) & 0xFFu)
                              : 1u;
            uint per_bin = params.rays_per_bin * copies;
            uint record_base = rec_offset + bin * per_bin;
            precise vec3 sum[CASCADE_STYLES];
            for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                sum[st] = vec3(0.0);
            }
            for (uint t = 0u; t < per_bin; ++t) {
                uint rec = segment_records[record_base + t];
                if (rec != NO_HIT) {
                    vec3 shaded[CASCADE_STYLES];
                    shade_record_batch(rec, shaded);
                    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                        sum[st] = sum[st] + shaded[st];
                    }
                } else {
                    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                        sum[st] = sum[st] + sky_of_style(st);
                    }
                }
            }
            for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                precise vec3 averaged = sum[st] * params.inv_rays_per_bin;
                if (copies > 1u) {
                    precise vec3 scaled = averaged * inverse_power_of_two(copies);
                    averaged = scaled;
                }
                result[st] = averaged;
            }
            return;
        }
        if (!hybrid) {
            precise vec3 radiance[CASCADE_STYLES];
            for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                radiance[st] = vec3(0.0);
            }
            uint record_base = rec_offset + bin * links;
            uint rank = 0u;
            for (uint k = 0u; k < 4u; ++k) {
                uint q = probe.upper[k];
                if (q == NO_PROBE) {
                    continue;
                }
                uint rec = segment_records[record_base + rank];
                ++rank;
                float w = probe.upper_weight[k];
                if (rec == NO_HIT) {
                    uint ub = (q * params.bins + bin) * CASCADE_STYLES;
                    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                        vec3 beyond = upper_merged[ub + st].xyz;
                        precise vec3 term = beyond * w;
                        radiance[st] = radiance[st] + term;
                    }
                } else {
                    vec3 shaded[CASCADE_STYLES];
                    shade_record_batch(rec, shaded);
                    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                        precise vec3 term = shaded[st] * w;
                        radiance[st] = radiance[st] + term;
                    }
                }
            }
            for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                result[st] = radiance[st];
            }
            return;
        }
    }
    if (top) {
        float transmittance;
        trace_interval_batch(probe_index, bin, 0u, result, transmittance);
        return;
    }
    vec3 near_j[CASCADE_STYLES];
    float near_beta = 0.0;
    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
        near_j[st] = vec3(0.0);
    }
    if (hybrid) {
        corner_near_field_batch(probe_index, bin, near_j, near_beta);
    }
    precise vec3 radiance[CASCADE_STYLES];
    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
        radiance[st] = vec3(0.0);
    }
    for (uint k = 0u; k < 4u; ++k) {
        uint q = probe.upper[k];
        if (q == NO_PROBE) {
            continue;
        }
        vec3 traced[CASCADE_STYLES];
        float transmittance;
        if (hybrid) {
            corner_hybrid_sample_batch(probe_index, bin, k, near_j, near_beta, traced, transmittance);
        } else {
            trace_interval_batch(probe_index, bin, k, traced, transmittance);
        }
        float w = probe.upper_weight[k];
        if (transmittance != 0.0) {
            uint ub = (q * params.bins + bin) * CASCADE_STYLES;
            for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                vec3 beyond = upper_merged[ub + st].xyz;
                precise vec3 term = (traced[st] + beyond * transmittance) * w;
                radiance[st] = radiance[st] + term;
            }
        } else {
            for (uint st = 0u; st < CASCADE_STYLES; ++st) {
                precise vec3 term = traced[st] * w;
                radiance[st] = radiance[st] + term;
            }
        }
    }
    for (uint st = 0u; st < CASCADE_STYLES; ++st) {
        result[st] = radiance[st];
    }
}

#endif
