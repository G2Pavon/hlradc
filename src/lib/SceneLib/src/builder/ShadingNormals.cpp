#include <scene/builder/ShadingNormals.h>

#include <parallel/ParallelFor.h>

#include <bsp/BrushModels.h>

#include <math/dvec.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <optional>
#include <tuple>

namespace hlradc::scene::builder {

using math::DVec3;
using math::Vec3;

namespace {

using VertexKey = std::tuple<std::int64_t, std::int64_t, std::int64_t>;

VertexKey vertex_key(const Vec3& v) {
    const double q = 1.0 / static_cast<double>(kVertexWeldDistance);
    return {std::llround(v.x * q), std::llround(v.y * q), std::llround(v.z * q)};
}

Vec3 normalized(const DVec3& v) {
    const double l = math::length(v);
    return l > 0.0 ? math::to_vec3(v * (1.0 / l)) : Vec3{};
}

/// A shared edge: its two (face, polygon edge) sides and the vertex normals at its canonical ends
/// (the smaller vertex key first).
struct WeldedEdge {
    std::array<std::uint32_t, 2> face{};
    std::array<std::uint32_t, 2> edge{};
    std::array<VertexKey, 2> end{};
    bool smooth{false};
    bool coplanar{false};
    DVec3 interface_normal{};
    std::array<Vec3, 2> vertex_normal{};
};

/// What phong_faces' steps share (milestone 33 step 4.4): the inputs, each usable face's vertex keys, and per face and
/// polygon edge its shared edge (-1: none).
struct PhongInputs {
    const FacePolygons& face_polygons;
    std::span<const SceneFace> faces;
    std::size_t count;  ///< Faces with both a polygon and a surface.
    double smooth_min;  ///< The smoothing angle's cosine less kPhongNormalEpsilon.
    std::vector<std::vector<VertexKey>> keys;
    std::vector<std::vector<std::int64_t>> edge_of;

    [[nodiscard]] bool usable(std::size_t f) const { return faces[f].has_lightmap() && face_polygons.polygons[f].size() >= 3; }
    [[nodiscard]] DVec3 normal_of(std::uint32_t f) const { return math::to_dvec3(faces[f].normal); }
};

std::vector<WeldedEdge> find_shared_edges(PhongInputs& in, std::span<const std::uint32_t> face_model) {
    const FacePolygons& face_polygons = in.face_polygons;
    const std::size_t count = in.count;
    std::vector<std::vector<VertexKey>>& keys = in.keys;
    std::vector<std::vector<std::int64_t>>& edge_of = in.edge_of;
    const double smooth_min = in.smooth_min;
    const auto model_of = [&](std::size_t f) {
        const std::uint32_t m = f < face_model.size() ? face_model[f] : 0u;
        return m == bsp::kNoModel ? 0u : m;
    };
    const auto usable = [&](std::size_t f) { return in.usable(f); };
    const auto normal_of = [&](std::uint32_t f) { return in.normal_of(f); };

    // 1. Shared edges, by model and welded ends: every polygon edge as (model, ends, face, edge), sorted (milestone 32
    // step 4.3: a flat sort instead of a std::map with a vector per key). The order of the keys and, within a key,
    // of the faces and edges is the map's (its keys ascending, each key's sides as inserted: face, then edge).
    struct End {
        std::uint32_t model;
        VertexKey a, b;
        std::uint32_t face, edge;
    };
    const auto key_of = [](const End& x) { return std::tie(x.model, x.a, x.b); };
    std::vector<End> ends;
    for (std::size_t f = 0; f < count; ++f) {
        if (!usable(f)) continue;
        const std::vector<Vec3>& p = face_polygons.polygons[f];
        for (const Vec3& v : p) keys[f].push_back(vertex_key(v));
        for (std::size_t j = 0; j < p.size(); ++j) {
            const VertexKey a = keys[f][j], b = keys[f][(j + 1) % p.size()];
            if (a == b) continue;  // a degenerate edge
            ends.push_back({model_of(f), std::min(a, b), std::max(a, b), static_cast<std::uint32_t>(f), static_cast<std::uint32_t>(j)});
        }
    }
    std::sort(ends.begin(), ends.end(), [&](const End& x, const End& y) {
        return std::tie(x.model, x.a, x.b, x.face, x.edge) < std::tie(y.model, y.a, y.b, y.face, y.edge);
    });
    std::vector<WeldedEdge> shared;
    for (std::size_t f = 0; f < count; ++f) edge_of[f].assign(face_polygons.polygons[f].size(), -1);
    for (std::size_t first = 0, last = 0; first < ends.size(); first = last) {
        while (last < ends.size() && key_of(ends[last]) == key_of(ends[first])) ++last;
        if (last - first != 2 || ends[first].face == ends[first + 1].face) continue;
        WeldedEdge e;
        e.face = {ends[first].face, ends[first + 1].face};
        e.edge = {ends[first].edge, ends[first + 1].edge};
        e.end = {ends[first].a, ends[first].b};
        const DVec3 n0 = normal_of(e.face[0]), n1 = normal_of(e.face[1]);
        const double cosine = math::dot(n0, n1);
        if (cosine > 1.0 - kPhongNormalEpsilon) {
            e.coplanar = true;
            e.smooth = true;
            e.interface_normal = n0;
        } else if (cosine >= smooth_min) {
            e.smooth = true;
            e.interface_normal = math::to_dvec3(normalized(n0 + n1));
        }
        for (std::size_t d = 0; d < 2; ++d) edge_of[e.face[d]][e.edge[d]] = static_cast<std::int64_t>(shared.size());
        shared.push_back(e);
    }

    return shared;
}

void walk_vertex_normals(const PhongInputs& in, std::vector<WeldedEdge>& shared) {
    const FacePolygons& face_polygons = in.face_polygons;
    const std::vector<std::vector<VertexKey>>& keys = in.keys;
    const std::vector<std::vector<std::int64_t>>& edge_of = in.edge_of;
    const double smooth_min = in.smooth_min;
    const auto normal_of = [&](std::uint32_t f) { return in.normal_of(f); };
    // 2. Vertex normals of smooth edges (VHLT's AddFaceForVertexNormal walk).
    // The face's corner at vertex `v` entered through shared edge `through`: its corner angle, and the
    // shared edge across its other edge at v (-1: not shared). nullopt: the face does not link (a mislink).
    struct Step {
        double angle;
        std::int64_t next_edge;
    };
    const auto step_at = [&](std::uint32_t f, const VertexKey& v, std::int64_t through) -> std::optional<Step> {
        const std::vector<Vec3>& p = face_polygons.polygons[f];
        const std::size_t n = p.size();
        for (std::size_t c = 0; c < n; ++c) {
            if (keys[f][c] != v) continue;
            const std::size_t before = (c + n - 1) % n;  // edge (c - 1, c)
            std::size_t other;
            if (edge_of[f][c] == through) {
                other = before;
            } else if (edge_of[f][before] == through) {
                other = c;
            } else {
                continue;
            }
            const DVec3 corner = math::to_dvec3(p[c]);
            const DVec3 a = math::to_dvec3(p[(c + n - 1) % n]) - corner;
            const DVec3 b = math::to_dvec3(p[(c + 1) % n]) - corner;
            const double angle = std::atan2(math::length(math::cross(a, b)), math::dot(a, b));
            return Step{angle, edge_of[f][other]};
        }
        return std::nullopt;
    };
    for (std::size_t id = 0; id < shared.size(); ++id) {
        WeldedEdge& e = shared[id];
        if (!e.smooth) continue;
        const DVec3 n0 = normal_of(e.face[0]), n1 = normal_of(e.face[1]);
        for (std::size_t end = 0; end < 2; ++end) {
            DVec3 sum{};
            double angles = 0.0;
            for (std::size_t d = 0; d < 2; ++d) {
                const std::uint32_t start = e.face[d];
                std::uint32_t current = start;
                std::int64_t through = static_cast<std::int64_t>(id);
                for (int guard = 0; guard < 100; ++guard) {
                    const auto step = step_at(current, e.end[end], through);
                    if (!step) break;
                    const DVec3 n = normal_of(current);
                    if (math::dot(n, n0) <= kPhongNormalEpsilon || math::dot(n, n1) <= kPhongNormalEpsilon) break;
                    if (math::dot(e.interface_normal, n) < smooth_min) break;
                    angles += step->angle;
                    sum = sum + n * step->angle;
                    if (step->next_edge < 0) break;
                    const WeldedEdge& next = shared[static_cast<std::size_t>(step->next_edge)];
                    const std::uint32_t following = next.face[0] == current ? next.face[1] : next.face[0];
                    if (following == start) break;
                    current = following;
                    through = step->next_edge;
                }
            }
            e.vertex_normal[end] = angles < kPhongNormalEpsilon ? math::to_vec3(e.interface_normal) : normalized(sum);
        }
        if (e.coplanar && (e.vertex_normal[0] != math::to_vec3(e.interface_normal) ||
                           e.vertex_normal[1] != math::to_vec3(e.interface_normal))) {
            e.coplanar = false;
        }
    }

}

std::vector<PhongFace> face_phong_edges(const PhongInputs& in, std::span<const WeldedEdge> shared) {
    const FacePolygons& face_polygons = in.face_polygons;
    const std::size_t count = in.count;
    const std::vector<std::vector<VertexKey>>& keys = in.keys;
    const std::vector<std::vector<std::int64_t>>& edge_of = in.edge_of;
    const auto usable = [&](std::size_t f) { return in.usable(f); };
    std::vector<PhongFace> out(face_polygons.polygons.size());
    // Per face: its edges in its own winding, flat when no wedge would bend its normal.
    for (std::size_t f = 0; f < count; ++f) {
        if (!usable(f)) continue;
        const std::vector<Vec3>& p = face_polygons.polygons[f];
        const std::size_t n = p.size();
        PhongFace face;
        DVec3 centroid{};
        for (const Vec3& v : p) centroid = centroid + math::to_dvec3(v);
        face.centroid = math::to_vec3(centroid * (1.0 / static_cast<double>(n)));
        face.edges.resize(n);
        bool bends = false;
        for (std::size_t j = 0; j < n; ++j) {
            const std::int64_t id = edge_of[f][j];
            if (id < 0) continue;
            const WeldedEdge& e = shared[static_cast<std::size_t>(id)];
            PhongEdge& pe = face.edges[j];
            pe.smooth = e.smooth;
            pe.coplanar = e.coplanar;
            pe.interface_normal = math::to_vec3(e.interface_normal);
            const VertexKey start = keys[f][j];
            pe.vertex_normal[0] = e.end[0] == start ? e.vertex_normal[0] : e.vertex_normal[1];
            pe.vertex_normal[1] = e.end[0] == start ? e.vertex_normal[1] : e.vertex_normal[0];
            bends = bends || (pe.smooth && !pe.coplanar);
        }
        if (bends) out[f] = std::move(face);
    }
    return out;
}

}  // namespace

std::vector<PhongFace> phong_faces(const FacePolygons& face_polygons, std::span<const SceneFace> faces,
                                   std::span<const std::uint32_t> face_model, float smoothing_angle_degrees) {
    if (!(smoothing_angle_degrees > 0.0f)) return std::vector<PhongFace>(face_polygons.polygons.size());
    double threshold = std::cos(static_cast<double>(smoothing_angle_degrees) * std::numbers::pi / 180.0);
    if (threshold >= 1.0 - kPhongNormalEpsilon) threshold = 2.0;  // as VHLT: nothing smooths
    const std::size_t count = std::min(face_polygons.polygons.size(), faces.size());
    PhongInputs in{face_polygons, faces, count, std::max(threshold - kPhongNormalEpsilon, kPhongNormalEpsilon),
                   std::vector<std::vector<VertexKey>>(count), std::vector<std::vector<std::int64_t>>(count)};
    std::vector<WeldedEdge> shared = find_shared_edges(in, face_model);
    walk_vertex_normals(in, shared);
    return face_phong_edges(in, shared);
}

Vec3 phong_normal(std::span<const Vec3> polygon, const Vec3& face_normal, const PhongFace& phong, const Vec3& point) {
    if (phong.flat()) return face_normal;
    const std::size_t n = polygon.size();
    const DVec3 facenormal = math::to_dvec3(face_normal);
    const DVec3 centroid = math::to_dvec3(phong.centroid);
    const DVec3 vspot = math::to_dvec3(point) - centroid;
    Vec3 result = face_normal;
    const auto plain = [](const PhongEdge& e) { return !e.smooth || e.coplanar; };
    for (std::size_t j = 0; j < n; ++j) {
        const PhongEdge& es = phong.edges[j];
        const PhongEdge& es1 = phong.edges[(j + n - 1) % n];  // the edge ending at vertex j
        const PhongEdge& es2 = phong.edges[(j + 1) % n];      // the edge starting at vertex j + 1
        if (plain(es) && plain(es1) && plain(es2)) continue;
        const DVec3 p1 = math::to_dvec3(polygon[j]);
        const DVec3 p2 = math::to_dvec3(polygon[(j + 1) % n]);
        const DVec3 mid = (p1 + p2) * 0.5;
        for (int s = 0; s < 2; ++s) {
            const DVec3 v1 = (s == 0 ? p1 : p2) - centroid;
            const DVec3 v2 = mid - centroid;
            const double aa = math::dot(v1, v1), bb = math::dot(v2, v2), ab = math::dot(v1, v2);
            const double det = aa * bb - ab * ab;
            if (!(det != 0.0) || !(bb != 0.0)) continue;
            const double a1 = (bb * math::dot(v1, vspot) - ab * math::dot(vspot, v2)) / det;
            const double a2 = (math::dot(vspot, v2) - a1 * ab) / bb;
            if (!(a1 >= -0.01 && a2 >= -0.01)) continue;
            DVec3 n1 = facenormal;
            if (es.smooth) {
                n1 = math::to_dvec3(es.vertex_normal[s]);
            } else if (s == 0 && es1.smooth) {
                n1 = math::to_dvec3(es1.vertex_normal[1]);
            } else if (s == 1 && es2.smooth) {
                n1 = math::to_dvec3(es2.vertex_normal[0]);
            }
            const DVec3 n2 = es.smooth ? math::to_dvec3(es.interface_normal) : facenormal;
            result = normalized(facenormal * (1.0 - a1 - a2) + n1 * a1 + n2 * a2);
            break;
        }
    }
    return result;
}

void assign_shading_normals(std::span<LuxelSample> samples, const FacePolygons& face_polygons, std::span<const SceneFace> faces,
                            std::span<const PhongFace> phong, unsigned threads) {
    // Each sample writes only its own shading normal.
    parallel::parallel_for(samples.size(), threads, [&](std::size_t i) {
        LuxelSample& s = samples[i];
        const std::uint32_t face = s.surface_face();  // a continued sample lies on the neighbour
        if (face >= phong.size() || face >= faces.size() || phong[face].flat()) return;
        const Vec3 n = phong_normal(face_polygons.polygons[face], faces[face].normal, phong[face], s.position);
        // Extrapolated far outside a face, the formula can turn past the face's hemisphere: flat there.
        const bool front = math::dot(n, s.normal) > 0.0f && n != Vec3{};
        s.shading_normal = (n == s.normal || !front) ? Vec3{} : n;
    }, 1024);
}

}  // namespace hlradc::scene::builder
