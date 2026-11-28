#include <cascade/Directions.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace hlradc::cascade {
namespace {

math::Vec3 direction_at(std::uint32_t level, double a, double b) {
    const double phi = 2.0 * std::numbers::pi * a / static_cast<double>(bins_phi_at(level));
    const double z = b / static_cast<double>(bins_z_at(level));
    const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
    return math::Vec3{static_cast<float>(r * std::cos(phi)), static_cast<float>(r * std::sin(phi)),
                      static_cast<float>(z)};
}

/// Cosine-weighted direction inside bin `c` on `level`: `fa` in [0, 1] is uniform in azimuth, `fb` in
/// [0, 1] is uniform in z^2 across [z0^2, z1^2] so unweighted sub-ray averages times projected_solid_angle
/// are unbiased estimators of the Lambertian cosine integral over the bin.
math::Vec3 cosine_direction_in(std::uint32_t level, BinCoords c, double fa, double fb) {
    const double phi = 2.0 * std::numbers::pi * (static_cast<double>(c.a) + fa) / static_cast<double>(bins_phi_at(level));
    const double nz = static_cast<double>(bins_z_at(level));
    const double z0 = static_cast<double>(c.b) / nz;
    const double z1 = static_cast<double>(c.b + 1u) / nz;
    const double z = std::sqrt(std::max(0.0, z0 * z0 + fb * (z1 * z1 - z0 * z0)));
    const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
    return math::Vec3{static_cast<float>(r * std::cos(phi)), static_cast<float>(r * std::sin(phi)),
                      static_cast<float>(z)};
}

/// Stratified 2D sample (ux, uy) in [0, 1)^2 for pattern `k` of `patterns`, seeded by `seed`.
/// For patterns == 16, maps the 4-bit Bayer index onto a 4x4 stratified grid such that every 2x2 Bayer
/// block visits all 4 quadrants and every 4x4 tile visits all 16 strata; general K uses Cranley-Patterson
/// shifted R2 low-discrepancy points.
std::pair<double, double> stratified_jitter_uv(std::uint32_t seed, std::uint32_t k, std::uint32_t patterns) {
    const auto unit = [](std::uint32_t h) { return static_cast<double>(h >> 8u) * (1.0 / 16777216.0); };
    if (patterns == 16u) {
        const std::uint32_t v = (k ^ (seed & 15u)) & 15u;
        const std::uint32_t sub = v & 3u;
        const std::uint32_t quad = ((v >> 2u) ^ sub) & 3u;
        const std::uint32_t sx = ((quad & 1u) << 1u) | (sub & 1u);
        const std::uint32_t sy = ((quad >> 1u) << 1u) | (sub >> 1u);
        const std::uint32_t h = jitter_hash(seed ^ (k * 0x85EBCA77u + 0x1u));
        return {(static_cast<double>(sx) + unit(jitter_hash(h ^ 0x1u))) * 0.25,
                (static_cast<double>(sy) + unit(jitter_hash(h ^ 0x2u))) * 0.25};
    }
    constexpr double kR2Alpha1 = 0.75487766624669276005;  // 1 / g (plastic constant)
    constexpr double kR2Alpha2 = 0.56984029099805326591;  // 1 / g^2
    const double ox = unit(jitter_hash(seed ^ 0x1u));
    const double oy = unit(jitter_hash(seed ^ 0x2u));
    return {std::fmod(ox + (static_cast<double>(k) + 0.5) * kR2Alpha1, 1.0),
            std::fmod(oy + (static_cast<double>(k) + 0.5) * kR2Alpha2, 1.0)};
}

double r_integral(double z) { return 0.5 * (z * std::sqrt(std::max(0.0, 1.0 - z * z)) + std::asin(z)); }

double step_phi(double dphi, std::uint32_t a, int k) {
    return dphi * (static_cast<double>(a) + (static_cast<double>(k) + 0.5) / static_cast<int>(kShadedAzimuthSteps));
}

}  // namespace

std::string validate(const CascadeParams& p) {
    if (!(std::isfinite(p.interval_scale) && p.interval_scale > 0.0f)) return "interval_scale must be finite and > 0";
    if (!(std::isfinite(p.length_scale) && p.length_scale > 1.0f)) return "length_scale must be finite and > 1";
    if (p.max_levels < 1 || p.max_levels > kMaxLevels) {
        return "max_levels must be in [1, " + std::to_string(kMaxLevels) + "]";
    }
    if (!(std::isfinite(p.reach_fraction) && p.reach_fraction > 0.0f)) return "reach_fraction must be finite and > 0";
    if (p.sub_rays < 1 || p.sub_rays > 4) return "sub_rays must be in [1, 4]";
    if (p.jitter_patterns > kMaxJitterPatterns) return "jitter_patterns must be in [0, " + std::to_string(kMaxJitterPatterns) + "]";
    if (p.corner_ray_copies != 1 && p.corner_ray_copies != 2 && p.corner_ray_copies != 4 && p.corner_ray_copies != 8) {
        return "corner_ray_copies must be 1, 2, 4 or 8";
    }
    return {};
}

BinCoords bin_coords(std::uint32_t level, std::uint32_t index) noexcept {
    const std::uint32_t root = index >> (2u * level);  // the level-0 ancestor
    BinCoords c{root % kBaseBinsPhi, root / kBaseBinsPhi};
    for (std::uint32_t k = 1; k <= level; ++k) {
        const std::uint32_t child = (index >> (2u * (level - k))) & 3u;
        c.a = 2u * c.a + (child & 1u);
        c.b = 2u * c.b + (child >> 1u);
    }
    return c;
}

std::uint32_t bin_index(std::uint32_t level, BinCoords c) noexcept {
    std::uint32_t index = (c.b >> level) * kBaseBinsPhi + (c.a >> level);
    for (std::uint32_t k = 1; k <= level; ++k) {
        const std::uint32_t shift = level - k;
        const std::uint32_t child = ((c.a >> shift) & 1u) + 2u * ((c.b >> shift) & 1u);
        index = 4u * index + child;
    }
    return index;
}

math::Vec3 local_direction(std::uint32_t level, BinCoords c, float fa, float fb) noexcept {
    return direction_at(level, static_cast<double>(c.a) + fa, static_cast<double>(c.b) + fb);
}

double projected_solid_angle(std::uint32_t level, BinCoords c) noexcept {
    const double dphi = 2.0 * std::numbers::pi / static_cast<double>(bins_phi_at(level));
    const double nz = static_cast<double>(bins_z_at(level));
    const double z0 = static_cast<double>(c.b) / nz;
    const double z1 = static_cast<double>(c.b + 1u) / nz;
    return dphi * (z1 * z1 - z0 * z0) / 2.0;
}

double shaded_projected_solid_angle(BinCoords c, const math::Vec3& n) noexcept {
    // Per azimuth phi: integral over z of g(z) = alpha sqrt(1 - z^2) + n.z z, alpha = n.x cos phi +
    // n.y sin phi; with alpha < 0, g >= 0 exactly for z >= |alpha| / sqrt(alpha^2 + n.z^2).
    constexpr int kSteps = static_cast<int>(kShadedAzimuthSteps);
    const double nx = n.x, ny = n.y, nz = n.z;
    const double dphi = 2.0 * std::numbers::pi / static_cast<double>(bins_phi_at(0));
    const double nzb = static_cast<double>(bins_z_at(0));
    const double z0 = static_cast<double>(c.b) / nzb;
    const double z1 = static_cast<double>(c.b + 1u) / nzb;
    double sum = 0.0;
    for (int k = 0; k < kSteps; ++k) {
        const double phi = step_phi(dphi, c.a, k);
        const double alpha = nx * std::cos(phi) + ny * std::sin(phi);
        double lo = z0;
        if (alpha < 0.0) lo = std::max(lo, -alpha / std::sqrt(alpha * alpha + nz * nz));
        if (lo >= z1) continue;
        sum += alpha * (r_integral(z1) - r_integral(lo)) + nz * (z1 * z1 - lo * lo) / 2.0;
    }
    return sum * dphi / kSteps;
}

ShadedWeightTable shaded_weight_table() {
    ShadedWeightTable t;
    const double dphi = 2.0 * std::numbers::pi / static_cast<double>(bins_phi_at(0));
    for (std::uint32_t a = 0; a < bins_phi_at(0); ++a) {
        for (int k = 0; k < static_cast<int>(kShadedAzimuthSteps); ++k) {
            const double phi = step_phi(dphi, a, k);
            t.cos_phi.push_back(std::cos(phi));
            t.sin_phi.push_back(std::sin(phi));
        }
    }
    const double nzb = static_cast<double>(bins_z_at(0));
    for (std::uint32_t j = 0; j <= bins_z_at(0); ++j) t.r_integral.push_back(r_integral(static_cast<double>(j) / nzb));
    return t;
}

std::array<float, 16> shaded_level0_weights(const ShadedWeightTable& table, const math::Vec3& n) noexcept {
    // shaded_projected_solid_angle, bin by bin, with its normal-independent terms from the table:
    // cos / sin of each step, r_integral(z1), and r_integral(z0) when the clamp leaves lo at z0
    // (lo == z0 then, so r_integral(lo) is that same value).
    static_assert(kBaseBins == 16);
    constexpr int kSteps = static_cast<int>(kShadedAzimuthSteps);
    const double nx = n.x, ny = n.y, nz = n.z;
    const double dphi = 2.0 * std::numbers::pi / static_cast<double>(bins_phi_at(0));
    const double nzb = static_cast<double>(bins_z_at(0));
    std::array<float, 16> out{};
    for (std::uint32_t bin = 0; bin < kBaseBins; ++bin) {
        const BinCoords c = bin_coords(0, bin);
        const double z0 = static_cast<double>(c.b) / nzb;
        const double z1 = static_cast<double>(c.b + 1u) / nzb;
        const double r0 = table.r_integral[c.b];
        const double r1 = table.r_integral[c.b + 1u];
        const std::size_t first = static_cast<std::size_t>(c.a) * kShadedAzimuthSteps;
        double sum = 0.0;
        for (int k = 0; k < kSteps; ++k) {
            const double alpha = nx * table.cos_phi[first + static_cast<std::size_t>(k)] + ny * table.sin_phi[first + static_cast<std::size_t>(k)];
            double lo = z0;
            if (alpha < 0.0) lo = std::max(lo, -alpha / std::sqrt(alpha * alpha + nz * nz));
            if (lo >= z1) continue;
            sum += alpha * (r1 - (lo == z0 ? r0 : r_integral(lo))) + nz * (z1 * z1 - lo * lo) / 2.0;
        }
        out[bin] = static_cast<float>(sum * dphi / kSteps);
    }
    return out;
}

DirectionTable build_direction_table(std::uint32_t levels, std::uint32_t sub_rays, std::uint32_t patterns) {
    DirectionTable t;
    t.levels = levels;
    t.sub_rays = sub_rays;
    const std::uint32_t per_bin = sub_rays * sub_rays;
    for (std::uint32_t n = 0; n < levels; ++n) {
        t.level_offset.push_back(static_cast<std::uint32_t>(t.direction.size()));
        for (std::uint32_t bin = 0; bin < bins_at(n); ++bin) {
            const BinCoords c = bin_coords(n, bin);
            t.center.push_back(direction_at(n, static_cast<double>(c.a) + 0.5, static_cast<double>(c.b) + 0.5));
            t.cosine_share.push_back(
                n == 0 ? 0.0f
                       : static_cast<float>(projected_solid_angle(n, c) /
                                            projected_solid_angle(n - 1, BinCoords{c.a >> 1, c.b >> 1})));
            for (std::uint32_t s = 0; s < per_bin; ++s) {
                const double fa = (static_cast<double>(s % sub_rays) + 0.5) / static_cast<double>(sub_rays);
                const double fb = (static_cast<double>(s / sub_rays) + 0.5) / static_cast<double>(sub_rays);
                t.direction.push_back(cosine_direction_in(n, c, fa, fb));
            }
        }
    }
    for (std::uint32_t bin = 0; bin < kBaseBins; ++bin) {
        t.weight.push_back(static_cast<float>(projected_solid_angle(0, bin_coords(0, bin))));
    }
    // Jittered copies: stratified 2D points (fa, fb) in [0, 1)^2 across the K patterns per (level, bin)
    // for bin centres (uniform in solid angle) and per (level, bin, sub-ray) for top-level / corner
    // sub-rays (cosine-weighted in z^2 over [z0^2, z1^2]).
    t.patterns = patterns;
    for (std::uint32_t k = 0; k < patterns; ++k) {
        for (std::uint32_t n = 0; n < levels; ++n) {
            for (std::uint32_t bin = 0; bin < bins_at(n); ++bin) {
                const BinCoords c = bin_coords(n, bin);
                const std::uint32_t seed = jitter_hash((n + 1u) * 0x632BE5ABu ^ (bin * 0x9E3779B1u));
                const auto [fa, fb] = stratified_jitter_uv(seed, k, patterns);
                t.jittered_center.push_back(direction_at(n, static_cast<double>(c.a) + fa, static_cast<double>(c.b) + fb));
            }
        }
        for (std::uint32_t n = 0; n < levels; ++n) {
            for (std::uint32_t bin = 0; bin < bins_at(n); ++bin) {
                const BinCoords c = bin_coords(n, bin);
                const std::uint32_t base_seed = jitter_hash((n + 1u) * 0x632BE5ABu ^ (bin * 0x9E3779B1u) ^ 0x5BD1E995u);
                for (std::uint32_t s = 0; s < per_bin; ++s) {
                    const std::uint32_t seed = jitter_hash(base_seed + s * 0x68E31DA4u);
                    const auto [ux, uy] = stratified_jitter_uv(seed, k, patterns);
                    const double fa = (static_cast<double>(s % sub_rays) + ux) / static_cast<double>(sub_rays);
                    const double fb = (static_cast<double>(s / sub_rays) + uy) / static_cast<double>(sub_rays);
                    t.jittered_direction.push_back(cosine_direction_in(n, c, fa, fb));
                }
            }
        }
    }
    return t;
}

TangentFrame frame_of(const scene::ChartFrame& chart) noexcept {
    return TangentFrame{chart.tangent, math::cross(chart.normal, chart.tangent), chart.normal};
}

}  // namespace hlradc::cascade
