// Texture lights as direct light: the GPU twin of src/lib/SceneLib/include/scene/EmitterSampling.h
// (same operations in the same order; see there for the method: E = L * F * V, F exact by
// Lambert's formula on the polygon clipped to the receiver's hemisphere, V a ratio estimator over
// progressive visibility points).
//
// Contract with the including shader: include scene_types.glsl and declare (readonly)
//     buffer EmitterVertices { GpuPoint emitter_vertices[]; };

#ifndef HLRADC_EMITTER_SOLID_ANGLE_GLSL
#define HLRADC_EMITTER_SOLID_ANGLE_GLSL

// math::normalize.
vec3 solid_angle_unit(vec3 v) {
    return v / length(v);
}

// Milestone 25 C7b: an emitter's projected solid angle as ONE clipped polygon (Lambert's sum over its edges)
// instead of a fan of clipped triangles, whose shared diagonals cancel (a quad: 4 edge terms instead of 6). The
// clipping is streamed (Sutherland-Hodgman with only the previous and the first vertex in registers, any vertex
// count): each vertex a stage emits closes one edge of the next stage. The same integral as the CPU's fan
// (scene::polygon_projected_solid_angle), rounded differently.
struct LambertSum {
    vec3 first_u;
    vec3 prev_u;
    uint count;
    float sum;
};

float lambert_edge(vec3 r0, vec3 r1, vec3 n) {
    vec3 h = cross(r0, r1);
    float hl = length(h);
    if (!(hl > 0.0)) {
        return 0.0;
    }
    return atan(hl, dot(r0, r1)) * (dot(h, n) / hl);
}

void lambert_add(inout LambertSum L, vec3 v, vec3 x, vec3 n) {
    vec3 u = solid_angle_unit(v - x);
    if (L.count == 0u) {
        L.first_u = u;
    } else {
        L.sum += lambert_edge(L.prev_u, u, n);
    }
    L.prev_u = u;
    ++L.count;
}

float lambert_close(LambertSum L, vec3 n) {
    if (L.count < 3u) {
        return 0.0;
    }
    return 0.5 * (L.sum + lambert_edge(L.prev_u, L.first_u, n));
}

// One clipping stage's edge (a, b) against the plane its distances da, db are measured from: a if kept, then
// the crossing point (the triangle clipper's order).
void lambert_clip_edge(inout LambertSum L, vec3 a, float da, vec3 b, float db, vec3 x, vec3 n) {
    if (da >= 0.0) {
        lambert_add(L, a, x, n);
    }
    if ((da >= 0.0) != (db >= 0.0)) {
        float t = da / (da - db);
        lambert_add(L, a + (b - a) * t, x, n);
    }
}

// scene::polygon_projected_solid_angle over emitter vertices [first, first + count): clipped to dot(p - x, n) >= 0.
// `p0` is emitter_vertices[first].position (already loaded by the caller for the front-side test).
float emitter_projected_solid_angle(uint first, uint count, vec3 p0, vec3 x, vec3 n) {
    LambertSum L;
    L.first_u = vec3(0.0);
    L.prev_u = vec3(0.0);
    L.count = 0u;
    L.sum = 0.0;
    vec3 p = p0;
    float dp = dot(p - x, n);
    for (uint k = 0u; k < count; ++k) {
        vec3 q = k + 1u == count ? p0 : emitter_vertices[first + k + 1u].position;
        float dq = dot(q - x, n);
        lambert_clip_edge(L, p, dp, q, dq, x, n);
        p = q;
        dp = dq;
    }
    return abs(lambert_close(L, n));
}

// The same with a shading normal n of a surface with geometric normal g (n != g): clipped to dot(p - x, g) >= 0,
// then to dot(p - x, n) >= 0 (a second streamed stage), Lambert's sum with n.
struct ClipStage {
    vec3 first;
    vec3 prev;
    float first_d;
    float prev_d;
    uint count;
};

void clip_stage_push(inout ClipStage S, inout LambertSum L, vec3 b, vec3 x, vec3 n) {
    float db = dot(b - x, n);
    if (S.count == 0u) {
        S.first = b;
        S.first_d = db;
    } else {
        lambert_clip_edge(L, S.prev, S.prev_d, b, db, x, n);
    }
    S.prev = b;
    S.prev_d = db;
    ++S.count;
}

float emitter_projected_solid_angle_shaded(uint first, uint count, vec3 p0, vec3 x, vec3 n, vec3 g) {
    LambertSum L;
    L.first_u = vec3(0.0);
    L.prev_u = vec3(0.0);
    L.count = 0u;
    L.sum = 0.0;
    ClipStage S;
    S.first = vec3(0.0);
    S.prev = vec3(0.0);
    S.first_d = 0.0;
    S.prev_d = 0.0;
    S.count = 0u;
    vec3 p = p0;
    float dp = dot(p - x, g);
    for (uint k = 0u; k < count; ++k) {
        vec3 q = k + 1u == count ? p0 : emitter_vertices[first + k + 1u].position;
        float dq = dot(q - x, g);
        if (dp >= 0.0) {
            clip_stage_push(S, L, p, x, n);
        }
        if ((dp >= 0.0) != (dq >= 0.0)) {
            float t = dp / (dp - dq);
            clip_stage_push(S, L, p + (q - p) * t, x, n);
        }
        p = q;
        dp = dq;
    }
    if (S.count > 0u) {
        lambert_clip_edge(L, S.prev, S.prev_d, S.first, S.first_d, x, n);  // the second stage's closing edge
    }
    return abs(lambert_close(L, n));
}

// scene::visibility_points_for.
uint visibility_points_for(float projected_solid_angle, uint available) {
    if (available == 0u) {
        return 0u;
    }
    float wanted = ceil(projected_solid_angle * VISIBILITY_POINTS_PER_PROJECTED_SOLID_ANGLE);
    if (!(wanted > 1.0)) {
        return 1u;
    }
    return wanted >= float(available) ? available : uint(wanted);
}

#endif
