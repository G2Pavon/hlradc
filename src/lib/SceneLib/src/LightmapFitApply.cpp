#include <scene/LightmapFitStage.h>

// apply_fit (split from LightmapFitStage.cpp in milestone 22 step 5.3): one lightstyle's fit on a prepared
// plan (FitPlan.h): the band-limited targets, their bounds, and the solve per group and channel.

#include "FitPlan.h"

#include <scene/BakeScene.h>
#include <scene/LightmapFit.h>
#include <parallel/ParallelFor.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numeric>

namespace hlradc::scene {

using math::Vec3;

namespace {

/// The fit works in continuous output levels: a target is the curve's level of the band-limited light (a negative value
/// counts as 0; at most 255, unrounded; a NaN gives 255: std::min keeps its first argument when the comparison fails) ...
double encode_channel(double v, const bsp::LightmapEncoding& e) { return std::min(255.0, bsp::tonemap(std::max(v, 0.0), e)); }

/// ... and a solved level goes back to linear light (a negative level counts as 0).
double decode_channel(double b, const bsp::LightmapEncoding& e) { return bsp::tonemap_inverse(std::max(b, 0.0), e); }

double component(const Vec3& v, int c) { return c == 0 ? v.x : (c == 1 ? v.y : v.z); }

/// One fit_channels call's state (milestone 33 step 4.5): its inputs, the band-limited targets, the groups' work and
/// the timings its statistics report.
struct ChannelFit {
    const FitPlan& P;
    const BakeScene& scene;
    std::span<const Vec3> values_in;
    std::span<const Vec3> baked;
    const bsp::LightmapEncoding& encoding;
    const LightmapFitOptions& options;
    std::size_t channels;

    std::vector<std::uint8_t> dark{};                ///< Per group: black for this style, left as baked.
    std::vector<std::array<double, 3>> target{};     ///< Per point: its band-limited value, encoded, per channel.
    std::vector<double> face_grid_ms{}, face_direct_ms{};
    std::vector<std::uint64_t> face_pairs{};
    std::vector<std::uint32_t> by_size{};  ///< Groups, largest first: they bound the wall time.
    /// Per group, the channels' right-hand sides, bounds and values (milestone 18 step 1.D: three phases).
    struct Work {
        std::array<std::vector<double>, 3> rhs, lower, upper, values;
    };
    std::vector<Work> work{};
    std::vector<std::uint32_t> sweeps{}, unconverged{};
    std::vector<std::size_t> fitted{}, supported{}, bounded{};
    std::vector<double> group_setup_ms{}, group_solve_ms{};
    std::vector<std::uint64_t> group_cg{}, group_sweeps{};
    std::vector<std::array<double, 3>> channel_solve_ms{};
    std::vector<std::array<std::uint32_t, 3>> channel_cg{}, channel_sweeps{};
    std::vector<std::array<bool, 3>> channel_converged{};

    [[nodiscard]] Vec3 value_of(std::uint32_t k) const { return values_in[P.order[k]]; }
};

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

/// Groups that are black for this style (LightmapFitOptions::dark_output_levels): none of their samples and baked luxels reaches
/// the threshold on any channel; left as baked.
void find_dark_groups(ChannelFit& F) {
    const FitPlan& P = F.P;
    const BakeScene& scene = F.scene;
    const LightmapFitOptions& options = F.options;
    std::vector<std::uint8_t>& dark = F.dark;
    const auto value_of = [&](std::uint32_t k) { return F.value_of(k); };
    const std::span<const Vec3> baked = F.baked;
    const bsp::LightmapEncoding& encoding = F.encoding;
    if (options.no_overshoot && options.dark_output_levels > 0.0) {
        parallel::parallel_for(P.groups.size(), options.threads, [&](std::size_t g) {
            const FitPlan::Group& G = P.groups[g];
            if (G.points.empty()) return;
            float top = 0.0f;
            for (const std::uint32_t k : G.points) {
                const Vec3 v = value_of(k);
                top = std::max({top, v.x, v.y, v.z});
            }
            for (const std::uint32_t f : G.faces) {
                const SceneFace& sf = scene.faces[f];
                for (std::int32_t k = 0; k < sf.width * sf.height; ++k) {
                    const Vec3& b = baked[sf.first_luxel + static_cast<std::uint32_t>(k)];
                    top = std::max({top, b.x, b.y, b.z});
                }
            }
            dark[g] = encode_channel(static_cast<double>(top), encoding) < options.dark_output_levels ? 1 : 0;
        }, 16);
    }
}

/// The band-limited, encoded targets of face range `fi`'s points: their face's grid points through the separable tent,
/// the rest summed from the cell's lists.
void band_limit_face(ChannelFit& F, std::size_t fi) {
    const FitPlan& P = F.P;
    const BakeScene& scene = F.scene;
    const FitTopology& topology = scene.fit_topology;
    const std::vector<FitPoint>& points = P.layout;
    const std::vector<std::uint8_t>& dark = F.dark;
    const auto value_of = [&](std::uint32_t k) { return F.value_of(k); };
    const std::size_t channels = F.channels;
    const bsp::LightmapEncoding& encoding = F.encoding;
    std::vector<std::array<double, 3>>& target = F.target;
    const auto t_face = std::chrono::steady_clock::now();
    const FitPlan::FaceRange& fr = P.face_ranges[fi];
    if (dark[topology.group_of_face[fr.face]] != 0) return;  // its targets are never read
    const SceneFace& sf = scene.faces[fr.face];
    const int W = fr.nodes_per_luxel * sf.width, H = fr.nodes_per_luxel * sf.height;
    const auto make_taps = [&](double radius, int& reach) {
        reach = static_cast<int>(std::ceil(fr.nodes_per_luxel * radius)) - 1;
        std::vector<double> taps(static_cast<std::size_t>(2 * reach + 1));
        for (int t = -reach; t <= reach; ++t) taps[static_cast<std::size_t>(t + reach)] = std::max(0.0, 1.0 - std::abs(t) / (fr.nodes_per_luxel * radius));
        return taps;
    };
    int reach_u = 0, reach_v = 0;
    const std::vector<double> taps_u = make_taps(fr.radius_u, reach_u), taps_v = make_taps(fr.radius_v, reach_v);
    // Per-thread scratch kept across faces (milestone 18 step 1.A): a face's grid of a few hundred KB
    // allocated per face and style went through mmap / munmap and page faults on every call, the
    // most variable piece of the stage. assign() below zeroes it as a fresh vector would be.
    thread_local std::vector<std::array<double, 4>> grid, pass;
    bool any_grid = false;
    for (std::uint32_t k = fr.begin; k < fr.end && !any_grid && P.separable; ++k) any_grid = P.grid_x[k] >= 0;
    if (any_grid) {
        grid.assign(static_cast<std::size_t>(W) * static_cast<std::size_t>(H), std::array<double, 4>{});
        for (std::uint32_t k = fr.begin; k < fr.end; ++k) {
            if (P.grid_x[k] < 0) continue;
            const Vec3 v = value_of(k);
            const double w = points[k].weight;
            std::array<double, 4>& g = grid[static_cast<std::size_t>(P.grid_y[k]) * static_cast<std::size_t>(W) + static_cast<std::size_t>(P.grid_x[k])];
            g[0] += w * v.x;
            g[1] += w * v.y;
            g[2] += w * v.z;
            g[3] += w;
        }
        pass.assign(grid.size(), std::array<double, 4>{});
        for (int y = 0; y < H; ++y) {  // along x
            for (int x = 0; x < W; ++x) {
                std::array<double, 4> acc{};
                for (int t = -reach_u; t <= reach_u; ++t) {
                    const int xx = x + t;
                    if (xx < 0 || xx >= W) continue;
                    const std::array<double, 4>& g = grid[static_cast<std::size_t>(y) * static_cast<std::size_t>(W) + static_cast<std::size_t>(xx)];
                    const double tw = taps_u[static_cast<std::size_t>(t + reach_u)];
                    for (int c = 0; c < 4; ++c) acc[static_cast<std::size_t>(c)] += tw * g[static_cast<std::size_t>(c)];
                }
                pass[static_cast<std::size_t>(y) * static_cast<std::size_t>(W) + static_cast<std::size_t>(x)] = acc;
            }
        }
        for (int y = 0; y < H; ++y) {  // along y, back into grid
            for (int x = 0; x < W; ++x) {
                std::array<double, 4> acc{};
                for (int t = -reach_v; t <= reach_v; ++t) {
                    const int yy = y + t;
                    if (yy < 0 || yy >= H) continue;
                    const std::array<double, 4>& g = pass[static_cast<std::size_t>(yy) * static_cast<std::size_t>(W) + static_cast<std::size_t>(x)];
                    const double tw = taps_v[static_cast<std::size_t>(t + reach_v)];
                    for (int c = 0; c < 4; ++c) acc[static_cast<std::size_t>(c)] += tw * g[static_cast<std::size_t>(c)];
                }
                grid[static_cast<std::size_t>(y) * static_cast<std::size_t>(W) + static_cast<std::size_t>(x)] = acc;
            }
        }
    }
    F.face_grid_ms[fi] = ms_since(t_face);
    const auto t_points = std::chrono::steady_clock::now();
    std::uint64_t pairs = 0;
    for (std::uint32_t k = fr.begin; k < fr.end; ++k) {
        const FitPoint& p = points[k];
        const bool on_grid = any_grid && P.grid_x[k] >= 0;
        double sum[3] = {0.0, 0.0, 0.0};
        double weight = 0.0;
        if (on_grid) {
            const std::array<double, 4>& g = grid[static_cast<std::size_t>(P.grid_y[k]) * static_cast<std::size_t>(W) + static_cast<std::size_t>(P.grid_x[k])];
            sum[0] = g[0];
            sum[1] = g[1];
            sum[2] = g[2];
            weight = g[3];
        }
        const std::uint32_t c = P.cell_of_point[k];
        const auto add = [&](std::uint32_t q) {
            const Vec3 d = points[q].position - p.position;
            const double du = math::dot(d, sf.lightmap_s), dv = math::dot(d, sf.lightmap_t);
            double w = static_cast<double>(points[q].weight) * std::max(0.0, 1.0 - std::abs(du) / fr.radius_u) *
                       std::max(0.0, 1.0 - std::abs(dv) / fr.radius_v);
            if (points[q].face != fr.face) w *= fr.coupling;
            if (!(w > 0.0)) return;
            const Vec3 v = value_of(q);
            sum[0] += w * v.x;
            sum[1] += w * v.y;
            sum[2] += w * v.z;
            weight += w;
        };
        if (on_grid) {  // the grid holds its face's grid points; the rest from the cell's direct list
            for (std::uint32_t r = P.pairwise_offsets[c]; r < P.pairwise_offsets[c + 1]; ++r) add(P.pairwise_points[r]);
            pairs += P.pairwise_offsets[c + 1] - P.pairwise_offsets[c];
        } else {  // every point of the reach cells inside the tent (the pruned list, in reach order)
            for (std::uint32_t r = P.offgrid_offsets[c]; r < P.offgrid_offsets[c + 1]; ++r) add(P.offgrid_points[r]);
            pairs += P.offgrid_offsets[c + 1] - P.offgrid_offsets[c];
        }
        const Vec3 own = value_of(k);
        for (int ch = 0; ch < static_cast<int>(channels); ++ch) {
            const double linear = weight > 0.0 ? sum[ch] / weight : component(own, ch);
            target[k][static_cast<std::size_t>(ch)] = encode_channel(linear, encoding);
        }
    }
    F.face_direct_ms[fi] = ms_since(t_points);
    F.face_pairs[fi] = pairs;
}

/// Group g's three channels' right-hand sides (one bilinear term per sample), bounds and start values, in one pass
/// each (milestone 18 step 1.A; each channel as computed alone).
void prepare_group(ChannelFit& F, std::uint32_t g) {
    const FitPlan::Group& G = F.P.groups[g];
    if (G.points.empty() || F.dark[g] != 0) return;
    const BakeScene& scene = F.scene;
    const std::size_t channels = F.channels;
    const LightmapFitOptions& options = F.options;
    const bsp::LightmapEncoding& encoding = F.encoding;
    const std::span<const Vec3> baked = F.baked;
    const std::vector<std::array<double, 3>>& target = F.target;
    using Work = ChannelFit::Work;
    const FitProblem& p = G.geometry;
    const std::size_t next = p.unknowns();
    const auto t_piece = std::chrono::steady_clock::now();
    Work& W = F.work[g];
    if (channels == 3) {
        std::vector<std::array<double, 3>> sample_values(p.samples.size());
        for (std::size_t s = 0; s < p.samples.size(); ++s) sample_values[s] = target[G.points[s]];
        W.rhs = fit_rhs3(p, sample_values);
    } else {  // fit_rhs equals fit_rhs3's channel bit for bit
        std::vector<double> sample_values(p.samples.size());
        for (std::size_t s = 0; s < p.samples.size(); ++s) sample_values[s] = target[G.points[s]][0];
        W.rhs[0] = fit_rhs(p, sample_values);
    }
    for (std::size_t c = 0; c < channels; ++c) {
        W.lower[c].resize(next);
        W.upper[c].resize(next);
        W.values[c].resize(next);
    }
    for (std::size_t u = 0; u < next; ++u) {
        if (!options.no_overshoot || G.support_offsets[u] == G.support_offsets[u + 1]) {
            for (std::size_t c = 0; c < channels; ++c) W.lower[c][u] = 0.0, W.upper[c][u] = 255.0;
            continue;
        }
        double lo[3] = {255.0, 255.0, 255.0}, hi[3] = {0.0, 0.0, 0.0};
        for (std::uint32_t q = G.support_offsets[u]; q < G.support_offsets[u + 1]; ++q) {
            const std::array<double, 3>& t = target[G.support[q]];
            for (std::size_t c = 0; c < channels; ++c) lo[c] = std::min(lo[c], t[c]), hi[c] = std::max(hi[c], t[c]);
        }
        for (std::size_t c = 0; c < channels; ++c) {
            if (u < G.exterior.size() && G.exterior[u] != 0 && options.exterior_extrapolation > 0.0) {
                const double margin = options.exterior_extrapolation * (hi[c] - lo[c]);
                W.lower[c][u] = std::max(0.0, lo[c] - margin);
                W.upper[c][u] = std::min(255.0, hi[c] + margin);
            } else {
                W.lower[c][u] = lo[c];
                W.upper[c][u] = hi[c];
            }
        }
    }
    for (std::size_t i = 0; i < G.faces.size(); ++i) {
        const SceneFace& sf = scene.faces[G.faces[i]];
        for (std::int32_t k = 0; k < sf.width * sf.height; ++k) {
            const Vec3& b = baked[sf.first_luxel + static_cast<std::uint32_t>(k)];
            for (int ch = 0; ch < static_cast<int>(channels); ++ch) W.values[static_cast<std::size_t>(ch)][G.first[i] + static_cast<std::uint32_t>(k)] = encode_channel(component(b, ch), encoding);
        }
    }
    F.group_setup_ms[g] = ms_since(t_piece);
}

/// Group g's channel c, solved (solve_fit_system: IC(0)-preconditioned CG, then projected Gauss-Seidel).
void solve_group_channel(ChannelFit& F, std::uint32_t g, std::size_t c) {
    const FitPlan::Group& G = F.P.groups[g];
    if (G.points.empty() || F.dark[g] != 0) return;
    const LightmapFitOptions& options = F.options;
    const auto t_piece = std::chrono::steady_clock::now();
    ChannelFit::Work& W = F.work[g];
    const FitSolveStats st = solve_fit_system(G.system, W.rhs[c], W.lower[c], W.upper[c], W.values[c],
                                         {.max_sweeps = options.max_sweeps, .tolerance = options.tolerance,
                                          .cg_iterations = options.cg_iterations, .cg_residual_squared = options.cg_residual_squared,
                                          .preconditioner = options.preconditioner, .integer_polish = options.integer_polish});
    std::vector<double>().swap(W.rhs[c]);
    F.channel_solve_ms[g][c] = ms_since(t_piece);
    F.channel_cg[g][c] = st.cg_iterations;
    F.channel_sweeps[g][c] = st.sweeps;
    F.channel_converged[g][c] = st.converged;
}

/// Group g's statistics from its channels' solves, and its fitted luxels decoded into `out`.
void finish_group(ChannelFit& F, std::size_t g, std::span<Vec3> out) {
    const FitPlan::Group& G = F.P.groups[g];
    if (G.points.empty() || F.dark[g] != 0) return;
    const BakeScene& scene = F.scene;
    const std::size_t channels = F.channels;
    const bsp::LightmapEncoding& encoding = F.encoding;
    const std::size_t next = G.geometry.unknowns();
    ChannelFit::Work& W = F.work[g];
    for (std::size_t c = 0; c < channels; ++c) {
        F.group_solve_ms[g] += F.channel_solve_ms[g][c];
        F.group_cg[g] += F.channel_cg[g][c];
        F.group_sweeps[g] += F.channel_sweeps[g][c];
        F.sweeps[g] = std::max(F.sweeps[g], F.channel_sweeps[g][c]);
        F.unconverged[g] += F.channel_converged[g][c] ? 0u : 1u;
        const std::vector<double>& lower = W.lower[c];
        const std::vector<double>& upper = W.upper[c];
        const std::vector<double>& values = W.values[c];
        for (std::size_t u = 0; u < next; ++u) {
            if (G.support_offsets[u] == G.support_offsets[u + 1] || upper[u] - lower[u] < 1.0) continue;
            ++F.supported[g];
            if (values[u] <= lower[u] + 1e-6 || values[u] >= upper[u] - 1e-6) ++F.bounded[g];
        }
    }
    for (std::size_t i = 0; i < G.faces.size(); ++i) {
        if (G.has_points[i] == 0) continue;
        const SceneFace& sf = scene.faces[G.faces[i]];
        for (std::int32_t k = 0; k < sf.width * sf.height; ++k) {
            Vec3& o = out[sf.first_luxel + static_cast<std::uint32_t>(k)];
            const std::uint32_t u = G.first[i] + static_cast<std::uint32_t>(k);
            o.x = static_cast<float>(decode_channel(W.values[0][u], encoding));
            if (channels < 3) continue;
            o.y = static_cast<float>(decode_channel(W.values[1][u], encoding));
            o.z = static_cast<float>(decode_channel(W.values[2][u], encoding));
        }
        F.fitted[g] += static_cast<std::size_t>(sf.width * sf.height);
    }
    W = ChannelFit::Work{};
}

/// The call's statistics (LightmapFitStats).
void record_fit_stats(const ChannelFit& F, double band_limit_ms, double fit_ms, LightmapFitStats& stats) {
    const FitPlan& P = F.P;
    const std::size_t groups = P.groups.size();
    stats.groups = groups;
    for (std::size_t g = 0; g < groups; ++g) {
        if (F.dark[g] == 0) continue;
        ++stats.dark_groups;
        stats.dark_unknowns += P.groups[g].geometry.unknowns();
    }
    stats.points = P.layout.size();
    stats.fitted_luxels = std::accumulate(F.fitted.begin(), F.fitted.end(), std::size_t{0});
    stats.sweeps_worst = F.sweeps.empty() ? 0 : *std::max_element(F.sweeps.begin(), F.sweeps.end());
    stats.unconverged = std::accumulate(F.unconverged.begin(), F.unconverged.end(), std::size_t{0});
    stats.supported_channels = std::accumulate(F.supported.begin(), F.supported.end(), std::size_t{0});
    stats.channels_at_bound = std::accumulate(F.bounded.begin(), F.bounded.end(), std::size_t{0});
    for (const FitPlan::Group& G : P.groups) stats.largest_group = std::max(stats.largest_group, G.geometry.unknowns());
    stats.band_limit_ms = band_limit_ms;
    stats.solve_ms = fit_ms;
    for (std::size_t fi = 0; fi < P.face_ranges.size(); ++fi) {
        stats.band_grid_ms += F.face_grid_ms[fi];
        stats.band_pairwise_ms += F.face_direct_ms[fi];
        stats.band_pairwise_count += F.face_pairs[fi];
    }
    for (std::size_t g = 0; g < groups; ++g) {
        const std::size_t unknowns = P.groups[g].geometry.unknowns();
        if (P.groups[g].points.empty()) continue;
        std::size_t b = 0;
        while (b < LightmapFitStats::kSolveBucketLimits.size() && unknowns >= LightmapFitStats::kSolveBucketLimits[b]) ++b;
        LightmapFitStats::SolveBucket& bucket = stats.solve_buckets[b];
        ++bucket.groups;
        bucket.unknowns += unknowns;
        bucket.setup_ms += F.group_setup_ms[g];
        bucket.solve_ms += F.group_solve_ms[g];
        bucket.cg_iterations += F.group_cg[g];
        bucket.sweeps += F.group_sweeps[g];
    }
    if (groups > 0 && !P.groups[F.by_size[0]].points.empty()) {
        const std::array<double, 3>& ch = F.channel_solve_ms[F.by_size[0]];
        stats.largest_solve_ms = F.group_setup_ms[F.by_size[0]] + std::max({ch[0], ch[1], ch[2]});
        stats.largest_cg_iterations = F.group_cg[F.by_size[0]];
        stats.largest_sweeps = F.group_sweeps[F.by_size[0]];
    }
}

/// apply_fit on the first `channels` channels (3, or 1 for apply_fit_grey: the other two are left as baked). Each
/// channel's arithmetic is the same whatever the count, so channel 0 of one channel is channel 0 of three bit for bit.
std::vector<Vec3> fit_channels(const FitPlan& P, const BakeScene& scene, std::span<const Vec3> values_in, std::span<const Vec3> baked,
                               const bsp::LightmapEncoding& encoding, const LightmapFitOptions& options, LightmapFitStats* stats,
                               std::size_t channels) {
    std::vector<Vec3> out(baked.begin(), baked.end());
    const std::size_t n = P.layout.size();
    if (n == 0) return out;
    const auto t0 = std::chrono::steady_clock::now();
    ChannelFit F{P, scene, values_in, baked, encoding, options, channels};
    F.dark.assign(P.groups.size(), 0);
    find_dark_groups(F);

    // Band-limited targets, encoded per channel. Per face (C): the sub-points' contributions to each
    // other through a separable tent on the face's quarter-luxel grid; every other pair summed directly.
    F.target.resize(n);
    F.face_grid_ms.assign(P.face_ranges.size(), 0.0);
    F.face_direct_ms.assign(P.face_ranges.size(), 0.0);
    F.face_pairs.assign(P.face_ranges.size(), 0);
    parallel::parallel_for(P.face_ranges.size(), options.threads, [&](std::size_t fi) { band_limit_face(F, fi); }, 4);
    const auto t1 = std::chrono::steady_clock::now();

    const std::size_t groups = P.groups.size();
    F.sweeps.assign(groups, 0);
    F.unconverged.assign(groups, 0);
    F.fitted.assign(groups, 0);
    F.supported.assign(groups, 0);
    F.bounded.assign(groups, 0);
    F.by_size.resize(groups);
    std::iota(F.by_size.begin(), F.by_size.end(), 0u);
    std::stable_sort(F.by_size.begin(), F.by_size.end(), [&](std::uint32_t a, std::uint32_t b) {
        return P.groups[a].geometry.unknowns() > P.groups[b].geometry.unknowns();
    });
    F.group_setup_ms.assign(groups, 0.0);
    F.group_solve_ms.assign(groups, 0.0);
    F.group_cg.assign(groups, 0);
    F.group_sweeps.assign(groups, 0);
    // Three phases (milestone 18 step 1.D): per group the three channels' right-hand sides, bounds and
    // start values; per (group, channel) the solve, largest groups first, so a large group's channels
    // run on three threads (the critical path of the stage); per group the outputs and statistics.
    // Each channel's arithmetic is the sequential loop's, so the result is the same bit for bit.
    F.work.resize(groups);
    F.channel_solve_ms.assign(groups, std::array<double, 3>{});
    F.channel_cg.assign(groups, std::array<std::uint32_t, 3>{});
    F.channel_sweeps.assign(groups, std::array<std::uint32_t, 3>{});
    F.channel_converged.assign(groups, std::array<bool, 3>{true, true, true});
    parallel::parallel_for(groups, options.threads, [&](std::size_t gi) { prepare_group(F, F.by_size[gi]); }, 1);
    parallel::parallel_for(groups * channels, options.threads, [&](std::size_t item) {
        solve_group_channel(F, F.by_size[item / channels], item % channels);
    }, 1);
    parallel::parallel_for(groups, options.threads, [&](std::size_t g) { finish_group(F, g, out); }, 16);
    const auto t2 = std::chrono::steady_clock::now();
    if (stats != nullptr) {
        record_fit_stats(F, std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(t2 - t1).count(),
                         *stats);
    }
    return out;
}

}  // namespace

std::vector<Vec3> apply_fit(const FitPlan& P, const BakeScene& scene, std::span<const Vec3> values_in, std::span<const Vec3> baked,
                            const bsp::LightmapEncoding& encoding, const LightmapFitOptions& options, LightmapFitStats* stats) {
    return fit_channels(P, scene, values_in, baked, encoding, options, stats, 3);
}

std::vector<Vec3> apply_fit(const FitPlan& P, const BakeScene& scene, std::span<const FitPoint> points_in, std::span<const Vec3> baked,
                            const bsp::LightmapEncoding& encoding, const LightmapFitOptions& options, LightmapFitStats* stats) {
    std::vector<Vec3> values(points_in.size());
    for (std::size_t i = 0; i < points_in.size(); ++i) values[i] = points_in[i].value;
    return apply_fit(P, scene, std::span<const Vec3>(values), baked, encoding, options, stats);
}

std::vector<float> apply_fit_grey(const FitPlan& P, const BakeScene& scene, std::span<const float> values_in, std::span<const float> baked_in,
                                  const bsp::LightmapEncoding& encoding, const LightmapFitOptions& options) {
    std::vector<Vec3> values(values_in.size()), baked(baked_in.size());
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = Vec3{values_in[i], values_in[i], values_in[i]};
    for (std::size_t i = 0; i < baked.size(); ++i) baked[i] = Vec3{baked_in[i], baked_in[i], baked_in[i]};
    const std::vector<Vec3> fitted = fit_channels(P, scene, values, baked, encoding, options, nullptr, 1);
    std::vector<float> out(fitted.size());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = fitted[i].x;
    return out;
}

}  // namespace hlradc::scene
