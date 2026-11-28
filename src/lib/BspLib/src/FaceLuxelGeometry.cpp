#include <bsp/FaceLuxelGeometry.h>

#include <bsp/FaceGeometry.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>

namespace hlradc::bsp {
namespace {

using math::Vec3;

std::unexpected<BspError> fail(BspErrorCode code, std::string message) {
    return std::unexpected(BspError{code, std::move(message)});
}

std::string face_label(std::uint32_t face_index) { return "face " + std::to_string(face_index); }

/// Everything resolved and validated for one face.
struct ResolvedFace {
    const DFace* face;
    const TexInfo* tex;
    Vec3 normal;  // unit, facing the lit side
    float dist;   // plane offset for `normal`
    LuxelRect rect;
};

std::expected<ResolvedFace, BspError> resolve(const BspFile& bsp, std::uint32_t face_index, std::int32_t max_rect_steps) {
    if (face_index >= bsp.faces.size()) {
        return fail(BspErrorCode::InvalidReference,
                    face_label(face_index) + " is out of range (" + std::to_string(bsp.faces.size()) + " faces)");
    }
    const DFace& face = bsp.faces[face_index];

    if (face.texinfo < 0 || static_cast<std::size_t>(face.texinfo) >= bsp.texinfo.size()) {
        return fail(BspErrorCode::InvalidReference, face_label(face_index) + ": texinfo index out of range");
    }
    if (face.planenum < 0 || static_cast<std::size_t>(face.planenum) >= bsp.planes.size()) {
        return fail(BspErrorCode::InvalidReference, face_label(face_index) + ": plane index out of range");
    }
    const TexInfo& tex = bsp.texinfo[static_cast<std::size_t>(face.texinfo)];
    const DPlane& plane = bsp.planes[static_cast<std::size_t>(face.planenum)];

    // Texture-space bounds over the face's vertices. Each coordinate is accumulated in
    // double and rounded ONCE to float32, which is what the engine's (and the Valve
    // compiler's) `float val` holds. This matters on grid-aligned faces with rotated
    // textures: a rotation leaves ~1e-16 noise in the vectors, so the exact value 16*k
    // comes out as 16*k - 5e-13 in pure double and flips ceil/floor (an extra luxel),
    // while rounding to float32 restores 16*k. Rounding per operation instead would
    // depend on the compiler's FMA contraction, so it is not used.
    float lo[2] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    float hi[2] = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest()};
    const auto polygon = face_polygon(bsp, face_index);
    if (!polygon) return std::unexpected(polygon.error());
    for (const Vec3& p : *polygon) {
        for (int j = 0; j < 2; ++j) {
            const double exact = static_cast<double>(p.x) * static_cast<double>(tex.vecs[j][0]) +
                                 static_cast<double>(p.y) * static_cast<double>(tex.vecs[j][1]) +
                                 static_cast<double>(p.z) * static_cast<double>(tex.vecs[j][2]) +
                                 static_cast<double>(tex.vecs[j][3]);
            const float val = static_cast<float>(exact);
            if (!std::isfinite(val)) {
                return fail(BspErrorCode::DegenerateFace, face_label(face_index) + ": non-finite texture coordinates");
            }
            lo[j] = std::min(lo[j], val);
            hi[j] = std::max(hi[j], val);
        }
    }

    // Reject sizes the format cannot store before they can balloon a grid.
    // (Checked on the rounded luxel bounds, mirroring "Bad surface extents".)
    const LuxelRect rect = compute_luxel_rect({lo[0], lo[1]}, {hi[0], hi[1]});
    if (rect.width - 1 > max_rect_steps || rect.height - 1 > max_rect_steps) {
        return fail(BspErrorCode::BadSurfaceExtents,
                    face_label(face_index) + ": lightmap " + std::to_string(rect.width) + "x" +
                        std::to_string(rect.height) + " luxels exceeds the format limit");
    }

    Vec3 normal{plane.normal[0], plane.normal[1], plane.normal[2]};
    float dist = plane.dist;
    if (face.side != 0) {
        normal = -normal;
        dist = -dist;
    }
    return ResolvedFace{&face, &tex, normal, dist, rect};
}

using D3 = std::array<double, 3>;

D3 cross3(const D3& a, const D3& b) {
    return D3{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double dot3(const D3& a, const D3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

/// Inverse of the texture projection restricted to the face plane.
/// Rows of M are the S axis, T axis and plane normal; M p = (s - S0, t - T0, d).
/// The columns of M^-1 are cross(T,n), cross(n,S), cross(S,T) over det(M).
/// Solved in double: the inputs are float but the cross terms cancel.
struct ProjectionInverse {
    D3 col_s, col_t, col_n;
    double det;
};

std::expected<ProjectionInverse, BspError> invert_projection(const ResolvedFace& r, std::uint32_t face_index) {
    const TexInfo& tex = *r.tex;
    const D3 S{tex.vecs[0][0], tex.vecs[0][1], tex.vecs[0][2]};
    const D3 T{tex.vecs[1][0], tex.vecs[1][1], tex.vecs[1][2]};
    const D3 n{r.normal.x, r.normal.y, r.normal.z};
    ProjectionInverse inv{cross3(T, n), cross3(n, S), cross3(S, T), 0.0};
    inv.det = dot3(S, inv.col_s);
    if (!(std::abs(inv.det) > 1e-9)) {
        return fail(BspErrorCode::DegenerateFace,
                    face_label(face_index) + ": texture axes are parallel to the face plane");
    }
    return inv;
}

Vec3 to_vec3(const D3& v) {
    return Vec3{static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])};
}

}  // namespace

LuxelRect compute_luxel_rect(math::Vec2 min_st, math::Vec2 max_st) noexcept {
    // Luxel indices are clamped to +-2^29 so that the float->int conversion is
    // always defined (NaN and infinities saturate) and `last - origin + 1`
    // cannot overflow int32. Real maps stay within +-2^15 texels.
    constexpr float kLimit = 536870912.0f;
    const auto to_index = [](float rounded) {
        if (!(rounded > -kLimit)) return -static_cast<std::int32_t>(kLimit);
        if (!(rounded < kLimit)) return static_cast<std::int32_t>(kLimit);
        return static_cast<std::int32_t>(rounded);
    };
    const auto axis = [&](float lo, float hi, std::int32_t& origin, std::int32_t& size) {
        origin = to_index(std::floor(lo / kLuxelSize));
        const std::int32_t last = to_index(std::ceil(hi / kLuxelSize));
        size = last - origin + 1;
    };
    LuxelRect e;
    axis(min_st.x, max_st.x, e.min_s, e.width);
    axis(min_st.y, max_st.y, e.min_t, e.height);
    return e;
}

std::expected<bool, BspError> FaceLuxelGeometry::can_have_lightmap(std::uint32_t face_index) const {
    if (face_index >= bsp_->faces.size()) {
        return fail(BspErrorCode::InvalidReference, face_label(face_index) + " is out of range");
    }
    const std::int16_t ti = bsp_->faces[face_index].texinfo;
    if (ti < 0 || static_cast<std::size_t>(ti) >= bsp_->texinfo.size()) {
        return fail(BspErrorCode::InvalidReference, face_label(face_index) + ": texinfo index out of range");
    }
    return (bsp_->texinfo[static_cast<std::size_t>(ti)].flags & kTexSpecial) == 0;
}

std::expected<bool, BspError> FaceLuxelGeometry::is_lightmapped(std::uint32_t face_index,
                                                                    LightmapFaceMask mask) const {
    if (!mask.empty() && mask.size() != bsp_->faces.size()) {
        return fail(BspErrorCode::InvalidParameter, "lightmap face mask has " + std::to_string(mask.size()) +
                                                        " entries for " + std::to_string(bsp_->faces.size()) + " faces");
    }
    const auto lit = can_have_lightmap(face_index);
    if (!lit || !*lit) return lit;
    return mask.empty() || mask[face_index] != 0;
}

std::expected<FaceLuxelRect, BspError> FaceLuxelGeometry::rect(std::uint32_t face_index) const {
    auto r = resolve(*bsp_, face_index, max_rect_steps_);
    if (!r) return std::unexpected(std::move(r.error()));
    return FaceLuxelRect{face_index, r->rect, r->normal};
}

std::expected<std::vector<Vec3>, BspError> FaceLuxelGeometry::positions(std::uint32_t face_index) const {
    auto r = resolve(*bsp_, face_index, max_rect_steps_);
    if (!r) return std::unexpected(std::move(r.error()));
    const auto inv = invert_projection(*r, face_index);
    if (!inv) return std::unexpected(inv.error());
    const D3& col_s = inv->col_s;
    const D3& col_t = inv->col_t;
    const D3& col_n = inv->col_n;
    const double det = inv->det;
    const TexInfo& tex = *r->tex;

    const LuxelRect& ext = r->rect;
    std::vector<Vec3> out;
    out.reserve(static_cast<std::size_t>(ext.width) * static_cast<std::size_t>(ext.height));
    for (std::int32_t j = 0; j < ext.height; ++j) {
        const double t = static_cast<double>(ext.min_t + j) * kLuxelSize - tex.vecs[1][3];
        for (std::int32_t i = 0; i < ext.width; ++i) {
            const double s = static_cast<double>(ext.min_s + i) * kLuxelSize - tex.vecs[0][3];
            D3 p;
            for (int a = 0; a < 3; ++a) {
                p[static_cast<std::size_t>(a)] =
                    (s * col_s[static_cast<std::size_t>(a)] + t * col_t[static_cast<std::size_t>(a)] +
                     static_cast<double>(r->dist) * col_n[static_cast<std::size_t>(a)]) / det;
            }
            out.push_back(Vec3{static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2])});
        }
    }
    return out;
}

std::expected<LightmapLattice, BspError> FaceLuxelGeometry::lattice(std::uint32_t face_index) const {
    auto r = resolve(*bsp_, face_index, max_rect_steps_);
    if (!r) return std::unexpected(std::move(r.error()));
    const auto inv = invert_projection(*r, face_index);
    if (!inv) return std::unexpected(inv.error());
    const TexInfo& tex = *r->tex;

    // p(u, v) = ((16u - S0) col_s + (16v - T0) col_t + d col_n) / det, the same expression
    // positions() evaluates at integer (u, v), split into origin + u step_u + v step_v.
    const double s0 = tex.vecs[0][3];
    const double t0 = tex.vecs[1][3];
    const double d = r->dist;
    D3 origin{};
    D3 step_u{};
    D3 step_v{};
    for (std::size_t a = 0; a < 3; ++a) {
        origin[a] = (-s0 * inv->col_s[a] - t0 * inv->col_t[a] + d * inv->col_n[a]) / inv->det;
        step_u[a] = static_cast<double>(kLuxelSize) * inv->col_s[a] / inv->det;
        step_v[a] = static_cast<double>(kLuxelSize) * inv->col_t[a] / inv->det;
    }

    // Division by 16 is exact in float, so the forward map is exactly the texture projection / 16.
    LightmapLattice out;
    out.u_axis = Vec3{tex.vecs[0][0], tex.vecs[0][1], tex.vecs[0][2]} / kLuxelSize;
    out.u_offset = tex.vecs[0][3] / kLuxelSize;
    out.v_axis = Vec3{tex.vecs[1][0], tex.vecs[1][1], tex.vecs[1][2]} / kLuxelSize;
    out.v_offset = tex.vecs[1][3] / kLuxelSize;
    out.origin = to_vec3(origin);
    out.step_u = to_vec3(step_u);
    out.step_v = to_vec3(step_v);
    out.normal = r->normal;
    return out;
}

std::expected<MapLuxelRects, BspError> FaceLuxelGeometry::extract(LightmapFaceMask mask) const {
    MapLuxelRects out;
    for (std::uint32_t f = 0; f < bsp_->faces.size(); ++f) {
        const auto lit = is_lightmapped(f, mask);
        if (!lit) return std::unexpected(lit.error());
        if (!*lit) continue;

        auto g = rect(f);
        if (!g) return std::unexpected(std::move(g.error()));
        auto p = positions(f);
        if (!p) return std::unexpected(std::move(p.error()));

        out.rects.push_back(*g);
        out.positions.insert(out.positions.end(), p->begin(), p->end());
    }
    return out;
}

}  // namespace hlradc::bsp
