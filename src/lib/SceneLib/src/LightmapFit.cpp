#include <scene/LightmapFit.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace hlradc::scene {
namespace {

/// The reconstruction of face f at (x, y): its four unknowns and weights.
struct Term {
    std::array<std::uint32_t, 4> unknown{};
    std::array<double, 4> weight{};
};

Term term_of(const FitProblem& p, std::uint32_t face, double x, double y) {
    const FitFace& f = p.faces[face];
    const FitBilinear b = fit_bilinear(f.width, f.height, x, y);
    Term t;
    for (int c = 0; c < 4; ++c) {
        t.unknown[static_cast<std::size_t>(c)] = f.first + b.index[static_cast<std::size_t>(c)];
        t.weight[static_cast<std::size_t>(c)] = b.weight[static_cast<std::size_t>(c)];
    }
    return t;
}

double eval(const Term& t, std::span<const double> v) {
    double s = 0.0;
    for (std::size_t c = 0; c < 4; ++c) s += t.weight[c] * v[t.unknown[c]];
    return s;
}

/// The objective of `p` at `v` (the weighted sums of LightmapFit.h; bounds are not part of it).
double fit_objective(const FitProblem& p, std::span<const double> v) {
    double sum = 0.0;
    for (const FitObservation& s : p.samples) {
        const double e = eval(term_of(p, s.local_face, s.x, s.y), v) - s.value;
        sum += s.weight * e * e;
    }
    for (const FitTie& t : p.ties) {
        const double e = eval(term_of(p, t.face_a, t.xa, t.ya), v) - eval(term_of(p, t.face_b, t.xb, t.yb), v);
        sum += t.weight * e * e;
    }
    if (p.smoothness > 0.0) {
        for (const FitFace& f : p.faces) {
            for (std::int32_t j = 0; j < f.height; ++j) {
                for (std::int32_t i = 0; i < f.width; ++i) {
                    const std::size_t k = f.first + static_cast<std::size_t>(j * f.width + i);
                    if (i + 1 < f.width) sum += p.smoothness * std::pow(v[k] - v[k + 1], 2);
                    if (j + 1 < f.height) sum += p.smoothness * std::pow(v[k] - v[k + static_cast<std::size_t>(f.width)], 2);
                }
            }
        }
    }
    return sum;
}

/// IC(0) of A + shift diag(A) into L (its pattern already set); the rows whose pivot fell below
/// 1e-6 of their diagonal (they take the diagonal).
std::size_t factor_shifted(const FitSystem& m, FitSystem::Ic0Factor& L, double shift) {
    const std::size_t n = m.diagonal.size();
    std::size_t fallbacks = 0;
    std::fill(L.diagonal.begin(), L.diagonal.end(), 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t at = L.row_offsets[i];
        for (std::uint32_t k = m.row_offsets[i]; k < m.row_offsets[i + 1] && m.columns[k] < i; ++k) L.values[at++] = m.coefficients[k];
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (!(m.diagonal[i] > 0.0)) continue;  // untouched unknown: a zero row
        const std::uint32_t begin = L.row_offsets[i], end = L.row_offsets[i + 1];
        const double a_ii = m.diagonal[i] * (1.0 + shift);
        double d = a_ii;
        for (std::uint32_t p = begin; p < end; ++p) {
            const std::uint32_t k = L.columns[p];
            double v = L.values[p];
            // - sum over j < k of L_ij L_kj, on the common pattern (both rows ascending).
            std::uint32_t a = begin, b = L.row_offsets[k];
            const std::uint32_t b_end = L.row_offsets[k + 1];
            while (a < p && b < b_end) {
                if (L.columns[a] < L.columns[b]) {
                    ++a;
                } else if (L.columns[a] > L.columns[b]) {
                    ++b;
                } else {
                    v -= L.values[a] * L.values[b];
                    ++a;
                    ++b;
                }
            }
            v = L.diagonal[k] > 0.0 ? v / L.diagonal[k] : 0.0;
            L.values[p] = v;
            d -= v * v;
        }
        if (!(d > 1e-6 * a_ii)) {
            ++fallbacks;
            d = a_ii;
        }
        L.diagonal[i] = std::sqrt(d);
    }
    return fallbacks;
}

}  // namespace

FitBilinear fit_bilinear(std::int32_t width, std::int32_t height, double x, double y) noexcept {
    x = std::clamp(x, 0.0, static_cast<double>(width - 1));
    y = std::clamp(y, 0.0, static_cast<double>(height - 1));
    const std::int32_t i0 = std::min(static_cast<std::int32_t>(x), std::max(width - 2, 0));
    const std::int32_t j0 = std::min(static_cast<std::int32_t>(y), std::max(height - 2, 0));
    const std::int32_t i1 = std::min(i0 + 1, width - 1);
    const std::int32_t j1 = std::min(j0 + 1, height - 1);
    const double fx = width > 1 ? x - i0 : 0.0;
    const double fy = height > 1 ? y - j0 : 0.0;
    FitBilinear b;
    b.index = {static_cast<std::uint32_t>(j0 * width + i0), static_cast<std::uint32_t>(j0 * width + i1),
               static_cast<std::uint32_t>(j1 * width + i0), static_cast<std::uint32_t>(j1 * width + i1)};
    b.weight = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
    return b;
}

FitSystem build_fit_system(const FitProblem& p) {
    // In-face couplings (samples, smoothness) lie within a luxel's 3 x 3 neighbourhood of its own face:
    // a fixed stencil per unknown. Ties couple two faces: triplets, sorted and merged.
    const std::size_t n = p.unknowns();
    std::vector<std::array<double, 9>> stencil(n, std::array<double, 9>{});
    std::vector<std::int32_t> width_of(n, 1), x_of(n, 0), y_of(n, 0);
    for (const FitFace& f : p.faces) {
        for (std::int32_t k = 0; k < f.width * f.height; ++k) {
            const std::uint32_t u = f.first + static_cast<std::uint32_t>(k);
            width_of[u] = f.width;
            x_of[u] = k % f.width;
            y_of[u] = k / f.width;
        }
    }
    // Both unknowns of one face, neighbours (or equal): the slot of (dx, dy) in [-1, 1]^2.
    const auto slot = [&](std::uint32_t i, std::uint32_t j) {
        return static_cast<std::size_t>((y_of[j] - y_of[i] + 1) * 3 + (x_of[j] - x_of[i] + 1));
    };
    for (const FitObservation& s : p.samples) {
        const Term t = term_of(p, s.local_face, s.x, s.y);
        for (std::size_t a2 = 0; a2 < 4; ++a2) {
            if (t.weight[a2] == 0.0) continue;
            for (std::size_t b2 = 0; b2 < 4; ++b2) {
                if (t.weight[b2] == 0.0) continue;
                stencil[t.unknown[a2]][slot(t.unknown[a2], t.unknown[b2])] += s.weight * t.weight[a2] * t.weight[b2];
            }
        }
    }
    if (p.smoothness > 0.0) {
        for (const FitFace& f : p.faces) {
            for (std::int32_t j = 0; j < f.height; ++j) {
                for (std::int32_t i = 0; i < f.width; ++i) {
                    const std::uint32_t k = f.first + static_cast<std::uint32_t>(j * f.width + i);
                    for (const auto& [di, dj] : {std::pair{1, 0}, std::pair{0, 1}}) {
                        if (i + di >= f.width || j + dj >= f.height) continue;
                        const std::uint32_t l = f.first + static_cast<std::uint32_t>((j + dj) * f.width + (i + di));
                        stencil[k][4] += p.smoothness;
                        stencil[l][4] += p.smoothness;
                        stencil[k][slot(k, l)] -= p.smoothness;
                        stencil[l][slot(l, k)] -= p.smoothness;
                    }
                }
            }
        }
    }
    // Ties couple two faces: every product term (row, column, value). Each row sums, per column, its stencil
    // entries in slot order and then its tie terms in the order the ties make them: the order of a stable sort of
    // the row by column (milestone 19 step 2.A.3). Milestone 32 (steps 1.4, 3.2): no sort and no list of triplets.
    // The terms are bucketed by row with a counting sort, made twice (counted, then written) instead of kept; each
    // row then adds its entries in that order into one sum per column, each starting at 0.0, so every sum takes the
    // same operations in the same order as the sorted row's; the row's distinct columns are sorted at the end.
    const auto tie_terms = [&](const FitTie& tie, const auto& emit) {
        const Term ta = term_of(p, tie.face_a, tie.xa, tie.ya);
        const Term tb = term_of(p, tie.face_b, tie.xb, tie.yb);
        std::array<std::uint32_t, 8> u{};
        std::array<double, 8> c{};
        for (std::size_t k = 0; k < 4; ++k) {
            u[k] = ta.unknown[k];
            c[k] = ta.weight[k];
            u[4 + k] = tb.unknown[k];
            c[4 + k] = -tb.weight[k];
        }
        for (std::size_t a2 = 0; a2 < 8; ++a2) {
            if (c[a2] == 0.0) continue;
            for (std::size_t b2 = 0; b2 < 8; ++b2) {
                if (c[b2] != 0.0) emit(u[a2], u[b2], tie.weight * c[a2] * c[b2]);
            }
        }
    };
    std::vector<std::uint32_t> tie_first(n + 1, 0);
    for (const FitTie& tie : p.ties) tie_terms(tie, [&](std::uint32_t i, std::uint32_t, double) { ++tie_first[i + 1]; });
    for (std::size_t i = 0; i < n; ++i) tie_first[i + 1] += tie_first[i];
    std::vector<std::pair<std::uint32_t, double>> ties(tie_first[n]);
    {
        std::vector<std::uint32_t> next(tie_first.begin(), tie_first.end() - 1);
        for (const FitTie& tie : p.ties) {
            tie_terms(tie, [&](std::uint32_t i, std::uint32_t j, double v) { ties[next[i]++] = {j, v}; });
        }
    }

    FitSystem m;
    m.row_offsets.assign(n + 1, 0);
    m.diagonal.assign(n, 0.0);
    m.columns.reserve(n * 9);
    m.coefficients.reserve(n * 9);
    constexpr std::uint32_t kNoSum = 0xFFFFFFFFu;
    std::vector<std::uint32_t> sum_of_column(n, kNoSum);  // while a row is summed: its sum's place in `sums`
    std::vector<std::pair<std::uint32_t, double>> sums;     // the row's columns and their sums
    for (std::uint32_t i = 0; i < n; ++i) {
        sums.clear();
        const auto add = [&](std::uint32_t column, double value) {
            std::uint32_t& at = sum_of_column[column];
            if (at == kNoSum) {
                at = static_cast<std::uint32_t>(sums.size());
                sums.emplace_back(column, 0.0);
            }
            sums[at].second += value;
        };
        const std::int32_t w = width_of[i];
        for (std::size_t sl = 0; sl < 9; ++sl) {
            if (stencil[i][sl] == 0.0) continue;
            const std::int32_t dy = static_cast<std::int32_t>(sl / 3) - 1, dx = static_cast<std::int32_t>(sl % 3) - 1;
            add(static_cast<std::uint32_t>(static_cast<std::int32_t>(i) + dy * w + dx), stencil[i][sl]);
        }
        for (std::uint32_t t = tie_first[i]; t < tie_first[i + 1]; ++t) add(ties[t].first, ties[t].second);
        for (const auto& [column, sum] : sums) sum_of_column[column] = kNoSum;
        std::sort(sums.begin(), sums.end(), [](const auto& a, const auto& b) { return a.first < b.first; });  // distinct columns
        for (const auto& [column, sum] : sums) {
            if (column == i) {
                m.diagonal[i] = sum;
            } else if (sum != 0.0) {
                m.columns.push_back(column);
                m.coefficients.push_back(sum);
            }
        }
        m.row_offsets[i + 1] = static_cast<std::uint32_t>(m.columns.size());
    }
    return m;
}

std::vector<double> fit_rhs(const FitProblem& p, std::span<const double> sample_values) {
    std::vector<double> rhs(p.unknowns(), 0.0);
    for (std::size_t k = 0; k < p.samples.size(); ++k) {
        const FitObservation& s = p.samples[k];
        const Term t = term_of(p, s.local_face, s.x, s.y);
        for (std::size_t a = 0; a < 4; ++a) rhs[t.unknown[a]] += s.weight * t.weight[a] * sample_values[k];
    }
    return rhs;
}

std::array<std::vector<double>, 3> fit_rhs3(const FitProblem& p, std::span<const std::array<double, 3>> sample_values) {
    std::array<std::vector<double>, 3> rhs;
    for (std::vector<double>& r : rhs) r.assign(p.unknowns(), 0.0);
    for (std::size_t k = 0; k < p.samples.size(); ++k) {
        const FitObservation& s = p.samples[k];
        const Term t = term_of(p, s.local_face, s.x, s.y);
        for (std::size_t a = 0; a < 4; ++a) {
            for (std::size_t c = 0; c < 3; ++c) rhs[c][t.unknown[a]] += s.weight * t.weight[a] * sample_values[k][c];
        }
    }
    return rhs;
}

void factorize_fit_system(FitSystem& m) {
    const std::size_t n = m.diagonal.size();
    FitSystem::Ic0Factor& L = m.ic0_factor;
    L = FitSystem::Ic0Factor{};
    L.row_offsets.assign(n + 1, 0);
    L.diagonal.assign(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t count = 0;
        for (std::uint32_t k = m.row_offsets[i]; k < m.row_offsets[i + 1] && m.columns[k] < i; ++k) ++count;
        L.row_offsets[i + 1] = L.row_offsets[i] + count;
    }
    L.columns.resize(L.row_offsets[n]);
    L.values.assign(L.row_offsets[n], 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t at = L.row_offsets[i];
        for (std::uint32_t k = m.row_offsets[i]; k < m.row_offsets[i + 1] && m.columns[k] < i; ++k) L.columns[at++] = m.columns[k];
    }
    // A breakdown (the matrix is not an M-matrix: bilinear terms couple neighbours positively) makes a
    // poor preconditioner; factor A + shift diag(A) with the smallest shift of the sequence 0, 1e-3,
    // 4e-3, ... that has none (Manteuffel). The fallback pivots then only guard the last attempt.
    double shift = 0.0;
    for (int attempt = 0; attempt < 8; ++attempt) {
        L.fallback_pivots = factor_shifted(m, L, shift);
        L.shift = shift;
        if (L.fallback_pivots == 0) break;
        shift = shift == 0.0 ? 1e-3 : shift * 4.0;
    }
}

FitSolveStats solve_fit_system(const FitSystem& m, std::span<const double> rhs, std::span<const double> lower,
                          std::span<const double> upper, std::span<double> values, const FitSolveOptions& options) {
    const std::size_t n = m.diagonal.size();
    FitSolveStats stats;
    if (options.cg_iterations > 0 && n > 0) {
        // Preconditioned conjugate gradient on A x = b (unknowns no term touches stay as they are).
        const auto apply = [&](std::span<const double> x, std::vector<double>& y) {
            for (std::size_t i = 0; i < n; ++i) {
                double v = m.diagonal[i] * x[i];
                for (std::uint32_t k = m.row_offsets[i]; k < m.row_offsets[i + 1]; ++k) v += m.coefficients[k] * x[m.columns[k]];
                y[i] = v;
            }
        };
        const bool ic = options.preconditioner == FitPreconditioner::IncompleteCholesky && !m.ic0_factor.empty();
        const FitSystem::Ic0Factor& L = m.ic0_factor;
        // z = M^-1 r: the diagonal, or (L L^T)^-1 by a forward and a backward substitution.
        const auto precondition = [&](const std::vector<double>& r, std::vector<double>& z) {
            if (!ic) {
                for (std::size_t i = 0; i < n; ++i) z[i] = m.diagonal[i] > 0.0 ? r[i] / m.diagonal[i] : 0.0;
                return;
            }
            for (std::size_t i = 0; i < n; ++i) {
                if (!(L.diagonal[i] > 0.0)) {
                    z[i] = 0.0;
                    continue;
                }
                double v = r[i];
                for (std::uint32_t k = L.row_offsets[i]; k < L.row_offsets[i + 1]; ++k) v -= L.values[k] * z[L.columns[k]];
                z[i] = v / L.diagonal[i];
            }
            for (std::size_t i = n; i-- > 0;) {
                if (!(L.diagonal[i] > 0.0)) continue;
                z[i] /= L.diagonal[i];
                const double zi = z[i];
                for (std::uint32_t k = L.row_offsets[i]; k < L.row_offsets[i + 1]; ++k) z[L.columns[k]] -= L.values[k] * zi;
            }
        };
        std::vector<double> r(n), z(n), p(n), ap(n);
        apply(values, ap);
        double rz = 0.0, b2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const bool active = m.diagonal[i] > 0.0;
            r[i] = active ? rhs[i] - ap[i] : 0.0;
            b2 += rhs[i] * rhs[i];
        }
        precondition(r, z);
        for (std::size_t i = 0; i < n; ++i) {
            p[i] = z[i];
            rz += r[i] * z[i];
        }
        const double stop = options.cg_residual_squared * std::max(b2, 1e-30);
        for (std::uint32_t it = 0; it < options.cg_iterations; ++it) {
            double r2 = 0.0;
            for (std::size_t i = 0; i < n; ++i) r2 += r[i] * r[i];
            if (r2 <= stop) break;
            apply(p, ap);
            double pap = 0.0;
            for (std::size_t i = 0; i < n; ++i) pap += p[i] * ap[i];
            if (!(pap > 0.0)) break;
            const double alpha = rz / pap;
            double rz_next = 0.0;
            if (!ic) {  // milestone 17's loop, fused
                for (std::size_t i = 0; i < n; ++i) {
                    values[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                    z[i] = m.diagonal[i] > 0.0 ? r[i] / m.diagonal[i] : 0.0;
                    rz_next += r[i] * z[i];
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    values[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                }
                precondition(r, z);
                for (std::size_t i = 0; i < n; ++i) rz_next += r[i] * z[i];
            }
            const double beta = rz_next / rz;
            rz = rz_next;
            for (std::size_t i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
            stats.cg_iterations = it + 1;
        }
    }
    for (std::size_t i = 0; i < n; ++i) values[i] = std::clamp(values[i], lower[i], upper[i]);
    for (std::uint32_t sweep = 0; sweep < options.max_sweeps; ++sweep) {
        double change = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (!(m.diagonal[i] > 0.0)) continue;
            double r = rhs[i];
            for (std::uint32_t k = m.row_offsets[i]; k < m.row_offsets[i + 1]; ++k) r -= m.coefficients[k] * values[m.columns[k]];
            const double v = std::clamp(r / m.diagonal[i], lower[i], upper[i]);
            change = std::max(change, std::abs(v - values[i]));
            values[i] = v;
        }
        stats.sweeps = sweep + 1;
        stats.last_change = change;
        if (change < options.tolerance) {
            stats.converged = true;
            break;
        }
    }
    if (options.integer_polish) {
        for (int pass = 0; pass < 2; ++pass) {
            bool moved = false;
            for (std::size_t i = 0; i < n; ++i) {
                if (!(m.diagonal[i] > 0.0)) continue;
                double r = rhs[i];
                for (std::uint32_t k = m.row_offsets[i]; k < m.row_offsets[i + 1]; ++k) r -= m.coefficients[k] * values[m.columns[k]];
                const double v = std::clamp(r / m.diagonal[i], lower[i], upper[i]);
                double snapped = 0.0;
                if (v >= 0.5) {
                    const double lo_i = std::max(0.0, std::floor(lower[i]));
                    const double hi_i = std::min(255.0, std::ceil(upper[i]));
                    snapped = std::clamp(std::floor(v + 0.5), lo_i, hi_i);
                }
                if (snapped != values[i]) {
                    values[i] = snapped;
                    moved = true;
                }
            }
            if (!moved) break;
        }
    }
    return stats;
}

FitSolveStats solve_fit(const FitProblem& p, std::span<double> values, const FitSolveOptions& options) {
    std::vector<double> sample_values;
    sample_values.reserve(p.samples.size());
    for (const FitObservation& s : p.samples) sample_values.push_back(s.value);
    for (std::size_t i = 0; i < p.unknowns(); ++i) values[i] = std::clamp(values[i], p.lower[i], p.upper[i]);
    const double start = fit_objective(p, values);
    FitSolveStats stats = solve_fit_system(build_fit_system(p), fit_rhs(p, sample_values), p.lower, p.upper, values, options);
    stats.objective_start = start;
    stats.objective_end = fit_objective(p, values);
    return stats;
}

}  // namespace hlradc::scene
