// Hit shading shared by the cascade kernel (cascade_trace.glsl) and the dense gather
// (dense_gather.comp): a port of cascade::sample_lightmap / hit_radiance with the CPU's evaluation
// order (`precise` everywhere a float feeds a result).
//
// Contract with the including shader: include bvh_constants.glsl, bvh_types.glsl,
// scene_types.glsl, cascade_types.glsl and cascade_constants.glsl, declare (any set/binding,
// `readonly`) the buffers
//     buffer BvhNodes      { GpuWideNode nodes[]; };
//     buffer BvhTriangles  { GpuTriangle triangles[]; };
//     buffer OccluderFace { uint occluder_face[]; };      // face of each BVH source triangle
//     buffer Faces         { GpuFace faces[]; };            // by face
//     buffer Source        { vec4 source[]; };   // E_src by luxel (rgb, w unused)
// and a push-constant block `params` with node_count, face_count, occluder_face_count and
// luxel_count, then include bvh_traversal.glsl and this file.

#ifndef HLRADC_HIT_SHADING_GLSL
#define HLRADC_HIT_SHADING_GLSL

// +infinity (a bit pattern: GLSL 4.50 has no constant-expression way to spell it).
#define CASCADE_INFINITY uintBitsToFloat(0x7F800000u)

// math::dot, spelled out in the CPU's order.
float dot3(vec3 a, vec3 b) {
    precise float r = a.x * b.x + a.y * b.y + a.z * b.z;
    return r;
}

// cascade::TangentFrame::to_world.
vec3 chart_to_world(GpuChart c, vec3 l) {
    precise vec3 w = c.tangent * l.x + c.bitangent * l.y + c.normal * l.z;
    return w;
}

vec3 source_at(uint index) {
    return index < params.luxel_count ? source[index].xyz : vec3(0.0);
}

// cascade::sample_lightmap for a lightmapped surface: bilinear over its own luxel rectangle,
// coordinates clamped to it.
vec3 sample_lightmap(GpuFace s, vec3 p) {
    int width = int(s.size & 0xFFFFu);
    int height = int(s.size >> 16u);
    precise float xu = dot3(p, s.lightmap_s) + s.lightmap_offset_u;
    precise float yv = dot3(p, s.lightmap_t) + s.lightmap_offset_v;
    float x = clamp(xu, 0.0, float(width - 1));
    float y = clamp(yv, 0.0, float(height - 1));
    int i0 = min(int(x), max(width - 2, 0));
    int j0 = min(int(y), max(height - 2, 0));
    int i1 = min(i0 + 1, width - 1);
    int j1 = min(j0 + 1, height - 1);
    precise float fx = clamp(x - float(i0), 0.0, 1.0);
    precise float fy = clamp(y - float(j0), 0.0, 1.0);

    uint base = s.first_luxel;
    vec3 e00 = source_at(base + uint(j0 * width + i0));
    vec3 e10 = source_at(base + uint(j0 * width + i1));
    vec3 e01 = source_at(base + uint(j1 * width + i0));
    vec3 e11 = source_at(base + uint(j1 * width + i1));
    precise vec3 bottom = e00 * (1.0 - fx) + e10 * fx;
    precise vec3 top = e01 * (1.0 - fx) + e11 * fx;
    precise vec3 result = bottom * (1.0 - fy) + top * fy;
    return result;
}

// cascade::hit_radiance: what a ray travelling along `dir` sees at `point` on BVH source
// triangle `source`: albedo / pi * E_src on a front side, black on a back side or an unknown face.
// Emission is never seen here: texture lights are direct light (direct_lighting.comp).
vec3 hit_radiance(uint source, vec3 point, vec3 dir) {
    if (source >= params.occluder_face_count) {
        return vec3(0.0);
    }
    uint face = occluder_face[source];
    if (face >= params.face_count) {
        return vec3(0.0);
    }
    GpuFace s = faces[face];
    if (dot3(s.normal, dir) >= 0.0) {
        return vec3(0.0);  // back side: opaque black
    }
    if ((s.flags & GPU_FACE_LIGHTMAPPED) == 0u) {
        return vec3(0.0);
    }
    precise vec3 reflected = s.albedo * sample_lightmap(s, point) * INV_PI;
    return reflected;
}

// front_only_zone: see bvh::intersect_triangle (FRONT_ONLY_ZONE for rays leaving a surface).
GpuHit cascade_nearest_hit(vec3 origin, vec3 dir, float front_only_zone, float t_max) {
    if (params.node_count == 0u) {
        return make_miss();
    }
    GpuRay ray;
    ray.origin = origin;
    ray.t_min = 0.0;
    ray.direction = dir;
    ray.t_max = t_max;
    return bvh_trace(ray, false, front_only_zone);
}

#endif
