// Software BVH traversal shared by every shader that casts rays (bvh_traverse_test.comp,
// direct_lighting.comp, ...). It is a port of the CPU reference in
// src/lib/BvhLib/src/WideBvh.cpp (the 4-wide BVH, milestone 18 step 1.C; its results equal the binary
// BvhTraversal.cpp's): the same conservative slab test, the same near-first stack
// traversal with parked (node, entry distance) pairs and the same double-sided
// Moeller-Trumbore test, in the same evaluation order, and the same closest hit: the nearest, at an
// equal distance the lower triangle index. Variables that decide hit or miss are
// `precise`, so the GPU compiler may not fuse multiply-adds into roundings the CPU does not
// perform. Its parity with the CPU is what tst_vk_bvh_parity.cpp checks.
//
// Contract with the including shader. Before including this file it must
//   * include bvh_constants.glsl and bvh_types.glsl, and
//   * declare the two buffers (at any set/binding, `readonly`):
//         buffer BvhNodes     { GpuWideNode nodes[]; };   (bvh::GpuWideNode, the 4-wide BVH)
//         buffer BvhTriangles { GpuTriangle triangles[]; };
// and it must not call bvh_trace() for an empty BVH: an empty BVH is uploaded as one dummy node,
// so the caller checks its own node count (push constant) first.

#ifndef HLRADC_BVH_TRAVERSAL_GLSL
#define HLRADC_BVH_TRAVERSAL_GLSL

#extension GL_EXT_control_flow_attributes : enable

// Ray vs child `i`'s box of wide node `node_index` (bvh/WideBvh.h), restricted to [t_min, t_max]. On a
// hit, t_enter is the entry distance (clamped to t_min) used to order children. The binary BVH's
// box test, operation for operation (BvhTraversal.cpp, WideBvh.cpp).
bool hit_box(uint node_index, uint i, vec3 origin, vec3 dir, vec3 inv_dir, float t_min, float t_max, out float t_enter) {
    vec3 box_min = vec3(nodes[node_index].lo_x[i], nodes[node_index].lo_y[i], nodes[node_index].lo_z[i]);
    vec3 box_max = vec3(nodes[node_index].hi_x[i], nodes[node_index].hi_y[i], nodes[node_index].hi_z[i]);
    float t_near = t_min;
    float t_far = t_max;
    for (int a = 0; a < 3; ++a) {
        float lo = box_min[a];
        float hi = box_max[a];
        if (dir[a] == 0.0) {
            // Parallel to this slab pair: the origin must already lie between the planes.
            if (origin[a] < lo || origin[a] > hi) {
                return false;
            }
            continue;
        }
        precise float t0 = (lo - origin[a]) * inv_dir[a];
        precise float t1 = (hi - origin[a]) * inv_dir[a];
        if (t0 > t1) {
            float tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
        precise float slack = abs(t1) * SLAB_SLACK;
        t1 = t1 + slack;
        t_near = max(t_near, t0);
        t_far = min(t_far, t1);
        if (t_near > t_far) {
            return false;
        }
    }
    t_enter = t_near;
    return true;
}

// Double-sided Moeller-Trumbore, identical to bvh::intersect_triangle.
// front_only_zone: hits with t below it count only on the triangle's front side (det > 0), as
// bvh::intersect_triangle.
bool intersect_triangle(vec3 origin, vec3 dir, uint tri_index, float t_min, float t_max, float front_only_zone,
                        out float t_hit, out float u_hit, out float v_hit) {
    vec3 v0 = triangles[tri_index].v0;
    vec3 v1 = triangles[tri_index].v1;
    vec3 v2 = triangles[tri_index].v2;

    precise vec3 e1 = v1 - v0;
    precise vec3 e2 = v2 - v0;
    // p = cross(dir, e2), spelled out so no fused multiply-subtract is used.
    precise vec3 p = vec3(dir.y * e2.z - dir.z * e2.y,
                          dir.z * e2.x - dir.x * e2.z,
                          dir.x * e2.y - dir.y * e2.x);
    precise float det = e1.x * p.x + e1.y * p.y + e1.z * p.z;
    if (abs(det) < DET_EPSILON) {
        return false;  // parallel to the triangle plane
    }

    precise float inv_det = 1.0 / det;
    precise vec3 s = origin - v0;
    precise float u = (s.x * p.x + s.y * p.y + s.z * p.z) * inv_det;
    if (u < -BARYCENTRIC_EPSILON || u > BARYCENTRIC_UPPER_BOUND) {
        return false;
    }

    // q = cross(s, e1)
    precise vec3 q = vec3(s.y * e1.z - s.z * e1.y,
                          s.z * e1.x - s.x * e1.z,
                          s.x * e1.y - s.y * e1.x);
    precise float v = (dir.x * q.x + dir.y * q.y + dir.z * q.z) * inv_det;
    if (v < -BARYCENTRIC_EPSILON || u + v > BARYCENTRIC_UPPER_BOUND) {
        return false;
    }

    precise float t = (e2.x * q.x + e2.y * q.y + e2.z * q.z) * inv_det;
    if (!(t >= t_min && t <= t_max)) {
        return false;
    }
    if (t < front_only_zone && det < 0.0) {
        return false;  // leaving a plane it starts on
    }
    t_hit = t;
    u_hit = u;
    v_hit = v;
    return true;
}

// Same Moeller-Trumbore test without barycentric outputs (for occlusion and shading-record nearest-hit).
bool intersect_triangle_t(vec3 origin, vec3 dir, uint tri_index, float t_min, float t_max, float front_only_zone,
                          out float t_hit) {
    vec3 v0 = triangles[tri_index].v0;
    vec3 v1 = triangles[tri_index].v1;
    vec3 v2 = triangles[tri_index].v2;

    precise vec3 e1 = v1 - v0;
    precise vec3 e2 = v2 - v0;
    precise vec3 p = vec3(dir.y * e2.z - dir.z * e2.y,
                          dir.z * e2.x - dir.x * e2.z,
                          dir.x * e2.y - dir.y * e2.x);
    precise float det = e1.x * p.x + e1.y * p.y + e1.z * p.z;
    if (abs(det) < DET_EPSILON) {
        return false;
    }

    precise float inv_det = 1.0 / det;
    precise vec3 s = origin - v0;
    precise float u = (s.x * p.x + s.y * p.y + s.z * p.z) * inv_det;
    if (u < -BARYCENTRIC_EPSILON || u > BARYCENTRIC_UPPER_BOUND) {
        return false;
    }

    precise vec3 q = vec3(s.y * e1.z - s.z * e1.y,
                          s.z * e1.x - s.x * e1.z,
                          s.x * e1.y - s.y * e1.x);
    precise float v = (dir.x * q.x + dir.y * q.y + dir.z * q.z) * inv_det;
    if (v < -BARYCENTRIC_EPSILON || u + v > BARYCENTRIC_UPPER_BOUND) {
        return false;
    }

    precise float t = (e2.x * q.x + e2.y * q.y + e2.z * q.z) * inv_det;
    if (!(t >= t_min && t <= t_max)) {
        return false;
    }
    if (t < front_only_zone && det < 0.0) {
        return false;
    }
    t_hit = t;
    return true;
}

GpuHit make_miss() {
    GpuHit h;
    h.t = 0.0;
    h.primitive_id = 0xFFFFFFFFu;
    h.u = 0.0;
    h.v = 0.0;
    h.source_index = 0xFFFFFFFFu;
    h.hit_flag = 0u;
    return h;
}

// The four children's box tests at once, lane by lane the scalar hit_box's operations (each lane is
// the binary BVH's test of that child's box): the entry distances, +infinity where the ray misses.
vec4 hit_boxes(GpuWideNode n, vec3 origin, vec3 dir, vec3 inv_dir, float t_min, float t_max) {
    bvec4 ok = notEqual(n.child, uvec4(NO_WIDE_CHILD));
    vec4 t_near = vec4(t_min);
    vec4 t_far = vec4(t_max);
    vec4 lo[3] = vec4[3](n.lo_x, n.lo_y, n.lo_z);
    vec4 hi[3] = vec4[3](n.hi_x, n.hi_y, n.hi_z);
    [[unroll]] for (int a = 0; a < 3; ++a) {
        if (dir[a] == 0.0) {
            // Parallel to this slab pair: the origin must already lie between the planes.
            ok = bvec4(uvec4(ok) & uvec4(greaterThanEqual(vec4(origin[a]), lo[a])) & uvec4(lessThanEqual(vec4(origin[a]), hi[a])));
            continue;
        }
        precise vec4 t0 = (lo[a] - origin[a]) * inv_dir[a];
        precise vec4 t1 = (hi[a] - origin[a]) * inv_dir[a];
        vec4 near_a = min(t0, t1);
        precise vec4 far_a = max(t0, t1);
        precise vec4 slack = abs(far_a) * SLAB_SLACK;
        far_a = far_a + slack;
        t_near = max(t_near, near_a);
        t_far = min(t_far, far_a);
    }
    ok = bvec4(uvec4(ok) & uvec4(lessThanEqual(t_near, t_far)));
    return mix(vec4(uintBitsToFloat(0x7F800000u)), t_near, ok);
}

// The same tests for an occlusion walk: minus the length of the ray's path inside each child's box
// (+infinity where it misses), so that the walk takes the child the ray spends the most of its length
// in first (milestone 20; bvh::occluded's order). A shadow ray's answer does not depend on the order of
// the walk; its occluder is found sooner (15-25 % fewer boxes per ray on the three large maps).
vec4 hit_boxes_occlusion(GpuWideNode n, vec3 origin, vec3 dir, vec3 inv_dir, float t_min, float t_max) {
    bvec4 ok = notEqual(n.child, uvec4(NO_WIDE_CHILD));
    vec4 t_near = vec4(t_min);
    vec4 t_far = vec4(t_max);
    vec4 lo[3] = vec4[3](n.lo_x, n.lo_y, n.lo_z);
    vec4 hi[3] = vec4[3](n.hi_x, n.hi_y, n.hi_z);
    [[unroll]] for (int a = 0; a < 3; ++a) {
        if (dir[a] == 0.0) {
            ok = bvec4(uvec4(ok) & uvec4(greaterThanEqual(vec4(origin[a]), lo[a])) & uvec4(lessThanEqual(vec4(origin[a]), hi[a])));
            continue;
        }
        precise vec4 t0 = (lo[a] - origin[a]) * inv_dir[a];
        precise vec4 t1 = (hi[a] - origin[a]) * inv_dir[a];
        vec4 near_a = min(t0, t1);
        precise vec4 far_a = max(t0, t1);
        precise vec4 slack = abs(far_a) * SLAB_SLACK;
        far_a = far_a + slack;
        t_near = max(t_near, near_a);
        t_far = min(t_far, far_a);
    }
    ok = bvec4(uvec4(ok) & uvec4(lessThanEqual(t_near, t_far)));
    return mix(vec4(uintBitsToFloat(0x7F800000u)), t_near - t_far, ok);
}

// Compare-and-swap of lanes i < j of (key, child, count) by key: the nearer first.
// Sorting child and count directly avoids dynamic vector indexing (n.child[slot[k]]) in the unrolled loops.
#define WIDE_SORT_PAIR(i, j) \
    if (key[j] < key[i]) { \
        float tk = key[i]; key[i] = key[j]; key[j] = tk; \
        uint tc = child[i]; child[i] = child[j]; child[j] = tc; \
        uint tn = count[i]; count[i] = count[j]; count[j] = tn; \
    }

GpuHit bvh_trace(GpuRay ray, bool occlusion, float front_only_zone) {
    GpuHit best = make_miss();
    float infinity = uintBitsToFloat(0x7F800000u);

    vec3 inv_dir = vec3(ray.direction.x != 0.0 ? 1.0 / ray.direction.x : 0.0,
                        ray.direction.y != 0.0 ? 1.0 / ray.direction.y : 0.0,
                        ray.direction.z != 0.0 ? 1.0 / ray.direction.z : 0.0);

    uint stack_node[WIDE_STACK_SIZE];
    float stack_enter[WIDE_STACK_SIZE];
    uint sp = 0u;
    float closest = ray.t_max;
    precise float limit = closest * SLAB_POP_FACTOR;
    uint current = 0u;

    for (;;) {
        GpuWideNode n = nodes[current];
        // The children the ray enters, nearest first (a sorting network; the walk's order does not
        // change a result: the closest hit's tie rule).
        // (An occlusion walk orders them by the ray's path inside each box, longest first: its keys are
        // never positive, so every distance test below passes for a child the ray enters.)
        vec4 key = occlusion ? hit_boxes_occlusion(n, ray.origin, ray.direction, inv_dir, ray.t_min, closest)
                           : hit_boxes(n, ray.origin, ray.direction, inv_dir, ray.t_min, closest);
        uvec4 child = n.child;
        uvec4 count = n.count;
        WIDE_SORT_PAIR(0, 1)
        WIDE_SORT_PAIR(2, 3)
        WIDE_SORT_PAIR(0, 2)
        WIDE_SORT_PAIR(1, 3)
        WIDE_SORT_PAIR(1, 2)
        // Leaves at once, nearest first.
        [[unroll]] for (int k = 0; k < 4; ++k) {
            uint cnt = count[k];
            if (cnt == 0u || key[k] == infinity || !(key[k] <= limit)) {
                continue;  // an inner child, a miss (+infinity), or beyond the closest hit
            }
            uint first_tri = child[k];
            for (uint j = 0u; j < cnt; ++j) {
                uint tri_index = first_tri + j;
                float t, u, v;
                if (intersect_triangle(ray.origin, ray.direction, tri_index, ray.t_min, closest, front_only_zone, t, u, v)) {
                    // The nearest hit; at an equal distance the lower triangle index (milestone 18 step
                    // 1.C: the result does not depend on the order the tree is walked in).
                    if (occlusion || best.hit_flag == 0u || t < closest || tri_index < best.primitive_id) {
                        best.t = t;
                        best.primitive_id = tri_index;
                        best.u = u;
                        best.v = v;
                        best.source_index = triangles[tri_index].source_index;
                        best.hit_flag = 1u;
                        if (occlusion) {
                            return best;
                        }
                        closest = t;
                        limit = closest * SLAB_POP_FACTOR;
                    }
                }
            }
        }
        // Inner children: descend directly into the nearest valid one, park the rest (farthest deepest).
        bool has_next = false;
        uint next_node = 0u;
        float next_enter = 0.0;
        [[unroll]] for (int k = 3; k >= 0; --k) {
            if (count[k] != 0u || key[k] == infinity || !(key[k] <= limit)) {
                continue;
            }
            if (has_next) {
                if (sp == WIDE_STACK_SIZE) {
                    return make_miss();  // deeper than build_wide_bvh allows: precondition violated
                }
                stack_node[sp] = next_node;
                stack_enter[sp] = next_enter;
                ++sp;
            }
            next_node = child[k];
            next_enter = key[k];
            has_next = true;
        }
        if (has_next) {
            current = next_node;
            continue;
        }

        // Pop the next parked node that can still beat the closest hit.
        bool popped = false;
        while (sp > 0u) {
            --sp;
            if (stack_enter[sp] <= limit) {
                current = stack_node[sp];
                popped = true;
                break;
            }
        }
        if (!popped) {
            break;
        }
    }
    return best;
}

// Slim nearest-hit walk for CASCADE_SHADING == 1: returns hit distance and source_index only
// (omits unused u/v bookkeeping while preserving the exact nearest / lower-primitive tie rule).
bool bvh_nearest_surface(vec3 origin, vec3 dir, float front_only_zone, float t_max,
                         out float t_hit, out uint source_index) {
    float infinity = uintBitsToFloat(0x7F800000u);
    vec3 inv_dir = vec3(dir.x != 0.0 ? 1.0 / dir.x : 0.0,
                        dir.y != 0.0 ? 1.0 / dir.y : 0.0,
                        dir.z != 0.0 ? 1.0 / dir.z : 0.0);

    uint stack_node[WIDE_STACK_SIZE];
    float stack_enter[WIDE_STACK_SIZE];
    uint sp = 0u;
    float closest = t_max;
    precise float limit = closest * SLAB_POP_FACTOR;
    uint current = 0u;
    bool found = false;
    uint best_prim = 0xFFFFFFFFu;
    uint best_source = 0xFFFFFFFFu;

    for (;;) {
        GpuWideNode n = nodes[current];
        vec4 key = hit_boxes(n, origin, dir, inv_dir, 0.0, closest);
        uvec4 child = n.child;
        uvec4 count = n.count;
        WIDE_SORT_PAIR(0, 1)
        WIDE_SORT_PAIR(2, 3)
        WIDE_SORT_PAIR(0, 2)
        WIDE_SORT_PAIR(1, 3)
        WIDE_SORT_PAIR(1, 2)
        [[unroll]] for (int k = 0; k < 4; ++k) {
            uint cnt = count[k];
            if (cnt == 0u || key[k] == infinity || !(key[k] <= limit)) {
                continue;
            }
            uint first_tri = child[k];
            for (uint j = 0u; j < cnt; ++j) {
                uint tri_index = first_tri + j;
                float t;
                if (intersect_triangle_t(origin, dir, tri_index, 0.0, closest, front_only_zone, t)) {
                    if (!found || t < closest || tri_index < best_prim) {
                        found = true;
                        closest = t;
                        limit = closest * SLAB_POP_FACTOR;
                        best_prim = tri_index;
                        best_source = triangles[tri_index].source_index;
                    }
                }
            }
        }
        bool has_next = false;
        uint next_node = 0u;
        float next_enter = 0.0;
        [[unroll]] for (int k = 3; k >= 0; --k) {
            if (count[k] != 0u || key[k] == infinity || !(key[k] <= limit)) {
                continue;
            }
            if (has_next) {
                if (sp == WIDE_STACK_SIZE) {
                    return false;
                }
                stack_node[sp] = next_node;
                stack_enter[sp] = next_enter;
                ++sp;
            }
            next_node = child[k];
            next_enter = key[k];
            has_next = true;
        }
        if (has_next) {
            current = next_node;
            continue;
        }

        bool popped = false;
        while (sp > 0u) {
            --sp;
            if (stack_enter[sp] <= limit) {
                current = stack_node[sp];
                popped = true;
                break;
            }
        }
        if (!popped) {
            break;
        }
    }
    t_hit = closest;
    source_index = best_source;
    return found;
}

// True if anything blocks the segment origin + t * dir, t in [0, t_max] (dir need not be unit).
// t_max may be +infinity. Requires a non-empty BVH.
// Dedicated occlusion walk: omits stack_enter and GpuHit bookkeeping since t_max never shrinks
// and hit_boxes_occlusion keys are <= 0 on hit and +infinity on miss.
bool bvh_occluded(vec3 origin, vec3 dir, float front_only_zone, float t_max) {
    float infinity = uintBitsToFloat(0x7F800000u);
    vec3 inv_dir = vec3(dir.x != 0.0 ? 1.0 / dir.x : 0.0,
                        dir.y != 0.0 ? 1.0 / dir.y : 0.0,
                        dir.z != 0.0 ? 1.0 / dir.z : 0.0);

    uint stack_node[WIDE_STACK_SIZE];
    uint sp = 0u;
    uint current = 0u;

    for (;;) {
        GpuWideNode n = nodes[current];
        vec4 key = hit_boxes_occlusion(n, origin, dir, inv_dir, 0.0, t_max);
        uvec4 child = n.child;
        uvec4 count = n.count;
        WIDE_SORT_PAIR(0, 1)
        WIDE_SORT_PAIR(2, 3)
        WIDE_SORT_PAIR(0, 2)
        WIDE_SORT_PAIR(1, 3)
        WIDE_SORT_PAIR(1, 2)
        [[unroll]] for (int k = 0; k < 4; ++k) {
            uint cnt = count[k];
            if (cnt == 0u || key[k] == infinity) {
                continue;
            }
            uint first_tri = child[k];
            for (uint j = 0u; j < cnt; ++j) {
                float t;
                if (intersect_triangle_t(origin, dir, first_tri + j, 0.0, t_max, front_only_zone, t)) {
                    return true;
                }
            }
        }
        bool has_next = false;
        uint next_node = 0u;
        [[unroll]] for (int k = 3; k >= 0; --k) {
            if (count[k] != 0u || key[k] == infinity) {
                continue;
            }
            if (has_next) {
                if (sp == WIDE_STACK_SIZE) {
                    return false;
                }
                stack_node[sp] = next_node;
                ++sp;
            }
            next_node = child[k];
            has_next = true;
        }
        if (has_next) {
            current = next_node;
            continue;
        }
        if (sp == 0u) {
            return false;
        }
        --sp;
        current = stack_node[sp];
    }
}

#undef WIDE_SORT_PAIR

#endif
