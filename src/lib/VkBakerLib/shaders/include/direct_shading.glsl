// Direct shading of one sample point (direct_lighting.comp, and shadow_aa.comp at the points of a
// luxel's area): the point and spot lights of candidate set `light_set`, the sun, and the texture lights
// of candidate set `emitter_set`, each with its shadow rays from `origin` (the trace origin). `normal`
// is the geometric normal, `shading` the receiver cosines' (Phong) normal.
//
// Contract with the including shader: every buffer of direct_lighting.comp (bindings 0-14), the
// specialization constant PHOTOMETRIC_PROFILE and a push-constant block `params` with light_count,
// node_count and emitter_count, then bvh_traversal.glsl and emitter_solid_angle.glsl.

#ifndef HLRADC_DIRECT_SHADING_GLSL
#define HLRADC_DIRECT_SHADING_GLSL

vec3 direct_irradiance(uint light_set, uint emitter_set, vec3 origin, vec3 normal, vec3 shading) {
    bool flat_shaded = all(equal(shading, normal));
    float infinity = uintBitsToFloat(0x7F800000u);

    vec3 total = vec3(0.0);
    uint light_begin = 0u;
    uint light_end = 0u;
    if (params.light_count != 0u) {
        uint set = light_set;
        light_begin = light_set_offsets[set];
        light_end = light_set_offsets[set + 1u];
    }
    for (uint j = light_begin; j < light_end; ++j) {
        GpuLight light = lights[light_set_members[j]];

        vec3 to_light;            // unit vector from the receiver toward the light
        vec3 contribution;        // irradiance before visibility
        float shadow_t_max;       // how far the shadow ray travels

        if (light.type == GPU_LIGHT_DIRECTIONAL) {
            to_light = -light.direction;
            float facing = dot(shading, to_light);
            if (facing <= FACING_EPSILON || (!flat_shaded && !(dot(normal, to_light) > 0.0))) {
                continue;
            }
            contribution = light.strength * facing;
            shadow_t_max = infinity;  // the sun is infinitely far: the ray must escape the map
        } else if (light.type == GPU_LIGHT_POINT || light.type == GPU_LIGHT_SPOT) {
            vec3 delta = light.position - origin;
            float distance_to_light = length(delta);
            if (distance_to_light <= 0.0) {
                continue;  // the receiver sits on the light: no direction to speak of
            }
            to_light = delta / distance_to_light;
            float facing = dot(shading, to_light);
            if (facing <= FACING_EPSILON || (!flat_shaded && !(dot(normal, to_light) > 0.0))) {
                continue;  // behind the receiver's surface
            }
            float d = PHOTOMETRIC_PROFILE == PROFILE_VHLT_EMULATION ? max(distance_to_light, MIN_LIGHT_DISTANCE)
                                                                    : distance_to_light;
            float ratio = facing / (d * d);
            if (light.type == GPU_LIGHT_SPOT) {
                float axis = -dot(to_light, light.direction);
                if (axis <= light.cos_outer) {
                    continue;  // outside the cone
                }
                if (PHOTOMETRIC_PROFILE == PROFILE_VHLT_EMULATION) {
                    ratio *= axis;  // GatherSampleLight's extra cosine to the spot axis
                }
                if (axis <= light.cos_inner) {
                    // Strictly between the cones, so cos_inner > cos_outer and this cannot divide by zero.
                    ratio *= (axis - light.cos_outer) / (light.cos_inner - light.cos_outer);
                }
            }
            contribution = light.strength * ratio;
            shadow_t_max = max(distance_to_light - SHADOW_END_INSET, 0.0);
        } else {
            continue;  // unknown light type
        }

        if (max(contribution.x, max(contribution.y, contribution.z)) <= NEGLIGIBLE_IRRADIANCE) {
            continue;
        }
        if (params.node_count != 0u && bvh_occluded(origin, to_light, FRONT_ONLY_ZONE, shadow_t_max)) {
            continue;  // in shadow
        }
        total += contribution;
    }

    // Texture lights: the candidates of this luxel's set.
    uint set_begin = 0u;
    uint set_end = 0u;
    if (params.emitter_count != 0u) {
        uint set = emitter_set;
        set_begin = emitter_set_offsets[set];
        set_end = emitter_set_offsets[set + 1u];
    }
    for (uint j = set_begin; j < set_end; ++j) {
        GpuEmitter emitter = emitters[emitter_set_members[j]];
        vec3 p0 = emitter_vertices[emitter.first_vertex].position;
        if (!(dot(origin - p0, emitter.normal) > 0.0)) {
            continue;  // behind the emitter: it lights its front side only
        }
        float projected = flat_shaded
                              ? emitter_projected_solid_angle(emitter.first_vertex, emitter.vertex_count, p0, origin, normal)
                              : emitter_projected_solid_angle_shaded(emitter.first_vertex, emitter.vertex_count, p0, origin,
                                                                     shading, normal);
        vec3 unoccluded = emitter.radiance * projected;
        if (max(unoccluded.x, max(unoccluded.y, unoccluded.z)) <= NEGLIGIBLE_IRRADIANCE) {
            continue;
        }
        uint points = visibility_points_for(projected, emitter.point_count);
        float reg = emitter.area > 0.0 ? emitter.area * (0.318309886183790671537767526745 / float(points)) : 0.0;
        float seen = 0.0;
        float weight = 0.0;
        uint tested = 0u;
        for (uint k = 0u; k < emitter.point_count && tested < points; ++k) {
            vec3 to_point = emitter_points[emitter.first_point + k].position - origin;
            float d2 = dot(to_point, to_point);
            if (!(d2 > 0.0)) {
                continue;
            }
            float d = sqrt(d2);
            vec3 dir = to_point / d;
            float cos_receiver = dot(dir, shading);
            float cos_emitter = -dot(dir, emitter.normal);
            if (cos_receiver <= 0.0 || cos_emitter <= 0.0 || (!flat_shaded && !(dot(dir, normal) > 0.0))) {
                continue;
            }
            ++tested;
            float w = cos_receiver * cos_emitter / (d2 + reg);
            weight += w;
            float inset = clamp(0.01 / max(cos_emitter, 0.01), 0.02, SHADOW_END_INSET);
            if (params.node_count == 0u ||
                !bvh_occluded(origin, dir, FRONT_ONLY_ZONE, max(d - inset, 0.0))) {
                seen += w;
            }
        }
        if (weight > 0.0) {
            total += unoccluded * (seen / weight);
        }
    }

    return total;
}

#endif
