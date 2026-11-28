#include <scene/FitSampling.h>

#include <scene/LightmapFit.h>

#include <bsp/LightmapEncoding.h>
#include <parallel/ParallelFor.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace hlradc::scene {

using math::Vec3;

namespace {

/// The stencil reading per-scene-luxel values like the engine at point p of face f: bilinear, clamped
/// (FitSampleLayout::BilinearTaps; read with read_fit_stencil).
FitSampleLayout::BilinearTaps face_stencil(const BakeScene& scene, std::uint32_t f, const Vec3& p) {
    const SceneFace& sf = scene.faces[f];
    const FitBilinear b = fit_bilinear(sf.width, sf.height, math::dot(p, sf.lightmap_s) + sf.lightmap_offset_u,
                                                     math::dot(p, sf.lightmap_t) + sf.lightmap_offset_v);
    FitSampleLayout::BilinearTaps st;
    for (std::size_t c = 0; c < 4; ++c) {
        st.luxel[c] = sf.first_luxel + b.index[c];
        st.weight[c] = static_cast<float>(b.weight[c]);
    }
    return st;
}

/// The layout of a bake's samples (FitSampleLayout), built once. Faces in parallel (milestone 19 step
/// 2.A.4): a first pass counts each face's samples, points and cells, a second writes them at their
/// offsets, so every array holds what the sequential face loop appended, in its order; each sample's
/// candidate sets and stencil are written where it is made.
/// Per face of a sample layout (or, summed, the offsets of each face's first): samples, points, refined cells.
struct LayoutCounts {
    std::uint32_t samples{0}, points{0}, cells{0};
};

/// Whether face `f` takes samples of its own grid: in a fit group and not a small face (whose fine points are its samples).
bool layout_face(const FitTopology& topo, std::size_t f) {
    return f < topo.group_of_face.size() && topo.group_of_face[f] != kNoFitGroup && topo.fine_face[f] == 0;
}

/// Writes the samples and points of a layout (build_fit_sample_layout's per-sample step).
struct LayoutWriter {
    const BakeScene& scene;
    const FitTopology& topo;
    FitSampleLayout& L;
    std::vector<const FootprintLuxel*> footprint_of;  ///< Per scene luxel, its footprint (null: none).

    /// Sample k at point `point`: the luxel's sample at p on face f, with its cell's candidate sets and stencil (and, in a
    /// footprint luxel's cell, its nearest sub-sample). The sample as the direct pass evaluates it (its luxel moved to p,
    /// its shading normal) is made by the baker's packing (pack_fit_samples). Defined here, inline: called
    /// per sample from two loops (out of line it cost +0.013 % of a dev.bsp bake's instructions).
    void put_sample(std::uint32_t k, std::uint32_t point, std::uint32_t f, std::uint32_t i, const Vec3& p, float weight, std::uint8_t a,
                    std::uint8_t b) const {
        L.sample_point[k] = point;
        L.sub[k] = {a, b};
        L.points[point] = {f, i, p, weight, Vec3{}};
        L.emitter_set[k] = topo.cell_emitter_set[i];
        L.light_set[k] = topo.cell_light_set[i];
        L.stencil[k] = face_stencil(scene, f, p);
        if (i < footprint_of.size() && footprint_of[i] != nullptr) {
            const FootprintLuxel& fl = *footprint_of[i];
            float best = std::numeric_limits<float>::infinity();
            for (std::uint32_t q = fl.first_sample; q < fl.first_sample + fl.sample_count; ++q) {
                const float d = math::length(scene.luxels[q].position - p);
                if (d < best) best = d, L.footprint_sub[k] = q;
            }
        }
    }
};

/// Each face's counts (a refined cell: its visible sub-points; another cell with a visible lattice point: one point),
/// then the offsets of each face's first (faces + 1 entries, the last the totals).
std::vector<LayoutCounts> layout_offsets(const BakeScene& scene, std::span<const std::uint8_t> refined) {
    const FitTopology& topo = scene.fit_topology;
    const std::size_t faces = scene.faces.size();
    std::vector<LayoutCounts> counts(faces);
    parallel::parallel_for(faces, 0, [&](std::size_t f) {
        if (!layout_face(topo, f)) return;
        const SceneFace& sf = scene.faces[f];
        LayoutCounts& c = counts[f];
        for (std::int32_t k = 0; k < sf.width * sf.height; ++k) {
            const std::uint32_t i = sf.first_luxel + static_cast<std::uint32_t>(k);
            if (scene.luxels[i].chart >= scene.charts.size()) continue;
            const std::uint32_t mask = topo.cell_visible[i];
            if (refined[i] != 0) {
                const auto n = static_cast<std::uint32_t>(std::popcount(mask & 0xFFFFu));
                c.samples += n;
                c.points += n;
                c.cells += n > 0 ? 1u : 0u;
            } else if ((mask & kFitCentreVisible) != 0) {
                c.points += 1;
            }
        }
    }, 64);
    std::vector<LayoutCounts> first(faces + 1);
    for (std::size_t f = 0; f < faces; ++f) {
        first[f + 1] = {first[f].samples + counts[f].samples, first[f].points + counts[f].points, first[f].cells + counts[f].cells};
    }
    return first;
}

/// Face f's cells from its offsets `first`: a refined cell's visible sub-points as samples (its corners noted), another
/// cell's visible lattice point as a centre (weight 16).
void write_face_cells(const LayoutWriter& w, std::uint32_t f, LayoutCounts first, std::span<const std::uint8_t> refined,
                      std::vector<std::uint8_t>& is_centre) {
    const BakeScene& scene = w.scene;
    FitSampleLayout& L = w.L;
    const SceneFace& sf = scene.faces[f];
    std::uint32_t k = first.samples, point = first.points, cell_index = first.cells;
    for (std::int32_t j = 0; j < sf.width * sf.height; ++j) {
        const std::uint32_t i = sf.first_luxel + static_cast<std::uint32_t>(j);
        const LuxelSample& l = scene.luxels[i];
        if (l.chart >= scene.charts.size()) continue;
        const std::uint32_t mask = w.topo.cell_visible[i];
        if (refined[i] != 0) {
            FitSampleLayout::RefinedLuxel cell;
            cell.light = refined[i] == kFitRefinedLight;
            cell.luxel = i;
            cell.first = k;
            for (int b = 0; b < kFitGrid; ++b) {
                for (int a = 0; a < kFitGrid; ++a) {
                    if ((mask & (1u << (b * kFitGrid + a))) == 0) continue;
                    const bool corner = (a == 0 || a == kFitGrid - 1) && (b == 0 || b == kFitGrid - 1);
                    if (corner) cell.corner[static_cast<std::size_t>((b != 0 ? 2 : 0) + (a != 0 ? 1 : 0))] = static_cast<std::int32_t>(k);
                    w.put_sample(k, point, f, i, fit_subpoint(scene.charts[l.chart], l, a, b), 1.0f, static_cast<std::uint8_t>(a),
                                 static_cast<std::uint8_t>(b));
                    ++k;
                    ++point;
                }
            }
            cell.count = k - cell.first;
            if (cell.count > 0) L.cells[cell_index++] = cell;
        } else if ((mask & kFitCentreVisible) != 0) {
            const Vec3 centre = scene.charts[l.chart].to_world(static_cast<float>(l.lattice_u), static_cast<float>(l.lattice_v));
            is_centre[point] = 1;
            L.points[point++] = {f, i, centre, 16.0f, Vec3{}};
        }
    }
}

/// First-pass samples, evaluated every time: the corners of cells that have all four (the others, the cells without them, every
/// sample), and every fine point (from `fine_first`). Light-refined cells listed by luxel.
void choose_first_pass(FitSampleLayout& L, std::uint32_t fine_first, std::size_t sample_count) {
    for (std::uint32_t ci = 0; ci < L.cells.size(); ++ci) {
        FitSampleLayout::RefinedLuxel& c = L.cells[ci];
        const bool four = !c.light && std::all_of(c.corner.begin(), c.corner.end(), [](std::int32_t x) { return x >= 0; });
        if (four) {
            for (const std::int32_t x : c.corner) L.first_pass.push_back(static_cast<std::uint32_t>(x));
        } else {
            c.first_pass_first = static_cast<std::uint32_t>(L.first_pass.size());
            for (std::uint32_t k = c.first; k < c.first + c.count; ++k) L.first_pass.push_back(k);
            if (c.light) L.light_cells.emplace_back(c.luxel, ci);
        }
    }
    std::sort(L.light_cells.begin(), L.light_cells.end());
    for (std::size_t k = fine_first; k < sample_count; ++k) L.first_pass.push_back(static_cast<std::uint32_t>(k));
}

}  // namespace

Vec3 read_fit_stencil(const FitSampleLayout::BilinearTaps& st, std::span<const Vec3> values) {
    Vec3 v{};
    for (std::size_t c = 0; c < 4; ++c) v += values[st.luxel[c]] * st.weight[c];
    return v;
}

std::vector<std::uint8_t> fit_refined_cells(const SampleScene& sample_scene, std::span<const std::uint32_t> flagged) {
    const BakeScene& scene = sample_scene.scene;
    const FitTopology& topo = scene.fit_topology;
    const std::size_t n = sample_scene.luxel_count;
    // 2: light varies within the cell (the anti-aliasing's flags); 1: the luxel is not a plain sample of
    // its face (footprint, invalid, continued, hidden lattice point). Each spreads to its ring.
    std::vector<std::uint8_t> base(n, 0);
    for (const FootprintLuxel& fl : sample_scene.footprint_luxels) {
        if (fl.luxel < n) base[fl.luxel] = kFitRefinedGeometry;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const LuxelSample& l = scene.luxels[i];
        const std::uint32_t mask = i < topo.cell_visible.size() ? topo.cell_visible[i] : 0;
        if (!l.valid || l.continued()) base[i] = kFitRefinedGeometry;
        if ((mask & kFitCentreVisible) == 0 && (mask & 0xFFFFu) != 0) base[i] = kFitRefinedGeometry;
    }
    for (const std::uint32_t i : flagged) {
        if (i < n) base[i] = kFitRefinedLight;
    }
    std::vector<std::uint8_t> refined = base;
    for (std::uint32_t f = 0; f < scene.faces.size(); ++f) {
        const SceneFace& sf = scene.faces[f];
        if (!sf.has_lightmap() || f >= topo.group_of_face.size() || topo.group_of_face[f] == kNoFitGroup) continue;
        for (std::int32_t y = 0; y < sf.height; ++y) {
            for (std::int32_t x = 0; x < sf.width; ++x) {
                const std::uint8_t r = base[sf.first_luxel + static_cast<std::uint32_t>(y * sf.width + x)];
                if (r == 0) continue;
                for (std::int32_t dy = -1; dy <= 1; ++dy) {
                    for (std::int32_t dx = -1; dx <= 1; ++dx) {
                        const std::int32_t u = x + dx, v = y + dy;
                        if (u < 0 || v < 0 || u >= sf.width || v >= sf.height) continue;
                        std::uint8_t& t = refined[sf.first_luxel + static_cast<std::uint32_t>(v * sf.width + u)];
                        t = std::max(t, r);
                    }
                }
            }
        }
    }
    return refined;
}

FitSampleLayout build_fit_sample_layout(const SampleScene& sample_scene, std::span<const std::uint8_t> refined) {
    const BakeScene& scene = sample_scene.scene;
    const FitTopology& topo = scene.fit_topology;
    FitSampleLayout L;
    const std::size_t faces = scene.faces.size();
    const std::vector<LayoutCounts> first = layout_offsets(scene, refined);
    const std::size_t fine_count = topo.fine_points.size();
    const std::size_t sample_count = first[faces].samples + fine_count;
    const std::size_t point_count = first[faces].points + fine_count;
    L.points.resize(point_count);
    L.sample_point.resize(sample_count);
    L.sub.resize(sample_count);
    L.cells.resize(first[faces].cells);
    L.emitter_set.resize(sample_count);
    L.light_set.resize(sample_count);
    L.stencil.resize(sample_count);
    L.footprint_sub.assign(sample_count, FitSampleLayout::kNoSubSample);
    // Footprint luxels by scene luxel (their sub-samples are sample-scene luxels from sample_scene.luxel_count on).
    LayoutWriter w{scene, topo, L, std::vector<const FootprintLuxel*>(sample_scene.luxel_count, nullptr)};
    for (const FootprintLuxel& fl : sample_scene.footprint_luxels) {
        if (fl.luxel < w.footprint_of.size() && fl.sample_count > 0) w.footprint_of[fl.luxel] = &fl;
    }
    std::vector<std::uint8_t> is_centre(point_count, 0);
    parallel::parallel_for(faces, 0, [&](std::size_t fi) {
        if (layout_face(topo, fi)) write_face_cells(w, static_cast<std::uint32_t>(fi), first[fi], refined, is_centre);
    }, 16);
    for (std::uint32_t p = 0; p < point_count; ++p) {
        if (is_centre[p] != 0) L.centres.push_back(p);
    }
    const float fine_weight = 16.0f / static_cast<float>(kFitFineGrid * kFitFineGrid);
    const std::uint32_t fine_first = first[faces].samples;
    parallel::parallel_for(fine_count, 0, [&](std::size_t j) {
        const FitFinePoint& p = topo.fine_points[j];
        w.put_sample(fine_first + static_cast<std::uint32_t>(j), first[faces].points + static_cast<std::uint32_t>(j),
                     scene.luxels[p.luxel].face_index, p.luxel, p.position, fine_weight, 255, 255);
    }, 4096);
    choose_first_pass(L, fine_first, sample_count);
    // The first-pass samples' candidate sets gathered (milestone 18 step 1.A: what every style reads the same way).
    L.first_pass_emitter_set.resize(L.first_pass.size());
    L.first_pass_light_set.resize(L.first_pass.size());
    parallel::parallel_for(L.first_pass.size(), 0, [&](std::size_t j) {
        const std::uint32_t k = L.first_pass[j];
        L.first_pass_emitter_set[j] = L.emitter_set[k];
        L.first_pass_light_set[j] = L.light_set[k];
    }, 16384);
    L.built = true;
    return L;
}

std::vector<std::pair<std::uint32_t, Vec3>> fit_cell_means(const FitSampleLayout& L, const BakeScene& scene, std::span<const Vec3> first_pass_direct,
                                                           std::span<const std::uint32_t> flagged, float width,
                                                           std::vector<std::uint32_t>& rest) {
    std::vector<std::pair<std::uint32_t, Vec3>> means;
    rest.clear();
    if (flagged.empty()) return means;
    const bool have_direct = first_pass_direct.size() == L.first_pass.size();
    if (!have_direct) {
        rest.assign(flagged.begin(), flagged.end());
        return means;
    }
    const auto light_cell = [&](std::uint32_t luxel) -> const FitSampleLayout::RefinedLuxel* {
        const auto it = std::lower_bound(L.light_cells.begin(), L.light_cells.end(), std::pair<std::uint32_t, std::uint32_t>{luxel, 0u});
        return it == L.light_cells.end() || it->first != luxel ? nullptr : &L.cells[it->second];
    };
    const double half = 0.5 * static_cast<double>(width);
    struct CellMean {
        Vec3 value{};
        std::uint8_t ok{0};
    };
    std::vector<CellMean> computed(flagged.size());
    parallel::parallel_for(flagged.size(), 0, [&](std::size_t idx) {
        const std::uint32_t luxel = flagged[idx];
        const FitSampleLayout::RefinedLuxel* own = light_cell(luxel);
        if (own == nullptr) return;
        // The box in the face's own lattice (the chart's up to a rotation or reflection of the grid, which
        // leave a square box centred on the lattice point unchanged): its cell and the 8 around it.
        const std::uint32_t f = scene.luxels[luxel].face_index;
        const SceneFace& sf = scene.faces[f];
        const std::int32_t k = static_cast<std::int32_t>(luxel - sf.first_luxel);
        const std::int32_t x = k % sf.width, y = k / sf.width;
        double sum[3] = {0.0, 0.0, 0.0};
        double weight_sum = 0.0;
        for (std::int32_t dy = -1; dy <= 1; ++dy) {
            for (std::int32_t dx = -1; dx <= 1; ++dx) {
                const std::int32_t u = x + dx, v = y + dy;
                if (u < 0 || v < 0 || u >= sf.width || v >= sf.height) continue;
                const FitSampleLayout::RefinedLuxel* c = dx == 0 && dy == 0 ? own : light_cell(sf.first_luxel + static_cast<std::uint32_t>(v * sf.width + u));
                if (c == nullptr) continue;
                for (std::uint32_t j = 0; j < c->count; ++j) {
                    const Vec3& p = L.points[L.sample_point[c->first + j]].position;
                    const double s = math::dot(p, sf.lightmap_s) + sf.lightmap_offset_u - static_cast<float>(x);
                    const double t = math::dot(p, sf.lightmap_t) + sf.lightmap_offset_v - static_cast<float>(y);
                    if (std::abs(s) >= half || std::abs(t) >= half) continue;
                    const double w = (1.0 - std::abs(s) / half) * (1.0 - std::abs(t) / half);
                    const Vec3& v_direct = first_pass_direct[c->first_pass_first + j];
                    sum[0] += static_cast<double>(v_direct.x) * w;
                    sum[1] += static_cast<double>(v_direct.y) * w;
                    sum[2] += static_cast<double>(v_direct.z) * w;
                    weight_sum += w;
                }
            }
        }
        if (weight_sum > 0.0) {
            computed[idx] = {Vec3{static_cast<float>(sum[0] / weight_sum), static_cast<float>(sum[1] / weight_sum),
                                  static_cast<float>(sum[2] / weight_sum)},
                             1};
        }
    }, 1024);
    means.reserve(flagged.size());
    for (std::size_t idx = 0; idx < flagged.size(); ++idx) {
        if (computed[idx].ok != 0) {
            means.emplace_back(flagged[idx], computed[idx].value);
        } else {
            rest.push_back(flagged[idx]);
        }
    }
    return means;
}

std::vector<Vec3> fit_centre_values(const FitSampleLayout& L, std::span<const Vec3> output) {
    std::vector<Vec3> values(L.points.size());
    parallel::parallel_ranges(L.centres.size(), 0, [&](std::size_t first, std::size_t last) {
        for (std::size_t j = first; j < last; ++j) values[L.centres[j]] = output[L.points[L.centres[j]].luxel];
    });
    return values;
}

std::vector<Vec3> fit_sample_indirect(const FitSampleLayout& L, std::span<const Vec3> indirect, const Vec3& ambient,
                                      bool footprint_indirect) {
    const std::size_t sample_count = L.sample_count();
    std::vector<Vec3> indirect_of(sample_count, ambient);
    if (indirect.empty()) return indirect_of;
    parallel::parallel_ranges(sample_count, 0, [&](std::size_t first, std::size_t last) {
        for (std::size_t k = first; k < last; ++k) {
            const std::uint32_t sub = L.footprint_sub[k];
            indirect_of[k] = (footprint_indirect && sub < indirect.size() ? indirect[sub] : read_fit_stencil(L.stencil[k], indirect)) + ambient;
        }
    });
    return indirect_of;
}

FitSampleDirect fit_first_pass_direct(const FitSampleLayout& L, std::span<const Vec3> first_pass_direct) {
    const std::size_t sample_count = L.sample_count();
    FitSampleDirect d;
    d.direct.resize(sample_count);
    d.known.assign(sample_count, 0);
    parallel::parallel_ranges(L.first_pass.size(), 0, [&](std::size_t first, std::size_t last) {
        for (std::size_t j = first; j < last; ++j) {  // every first-pass sample is its own sample
            d.direct[L.first_pass[j]] = first_pass_direct[j];
            d.known[L.first_pass[j]] = 1;
        }
    });
    return d;
}

FitSmoothCells interpolate_smooth_cells(const FitSampleLayout& L, FitSampleDirect& d, std::span<const Vec3> indirect_of, float encoding_scale,
                                        float encoding_exponent, double smooth_levels, bool census, float encoding_shoulder_knee) {
    // The curve's level (bsp::tonemap): a negative value counts as 0, at most 255, unrounded.
    const bsp::LightmapEncoding curve{encoding_scale, encoding_exponent, encoding_shoulder_knee};
    const auto encode = [&](float v) { return std::min(255.0, bsp::tonemap(std::max(static_cast<double>(v), 0.0), curve)); };
    std::vector<Vec3>& direct_of = d.direct;
    std::vector<std::uint8_t>& known = d.known;
    // A cell's samples are its own and its corners are first-pass samples, so the cells are independent; the samples left to
    // evaluate are gathered per range of cells and joined in cell order.
    constexpr std::size_t kCellsPerRange = 4096;
    std::vector<std::vector<std::uint32_t>> pending_of((L.cells.size() + kCellsPerRange - 1) / kCellsPerRange);
    struct RangeCount {
        std::uint32_t smooth{0}, rough{0}, interpolated{0};
    };
    std::vector<RangeCount> counted(census ? pending_of.size() : 0);
    FitSmoothCells out;
    out.smooth_cell.assign(census ? L.cells.size() : 0, 0);
    parallel::parallel_ranges(L.cells.size(), 0, [&](std::size_t first, std::size_t last) {
        std::vector<std::uint32_t>& pending = pending_of[first / kCellsPerRange];
        RangeCount* const count = counted.empty() ? nullptr : &counted[first / kCellsPerRange];
        for (std::size_t ci = first; ci < last; ++ci) {
            const FitSampleLayout::RefinedLuxel& c = L.cells[ci];
            const bool four = !c.light && std::all_of(c.corner.begin(), c.corner.end(), [](std::int32_t x) { return x >= 0; });
            if (!four) continue;
            bool smooth = smooth_levels > 0.0;
            double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
            for (const std::int32_t x : c.corner) {
                const Vec3 v = direct_of[static_cast<std::size_t>(x)] + indirect_of[static_cast<std::size_t>(x)];
                const double e[3] = {encode(v.x), encode(v.y), encode(v.z)};
                for (int ch = 0; ch < 3; ++ch) lo[ch] = std::min(lo[ch], e[ch]), hi[ch] = std::max(hi[ch], e[ch]);
            }
            for (int ch = 0; ch < 3; ++ch) smooth = smooth && hi[ch] - lo[ch] < smooth_levels;
            if (count != nullptr) {
                ++(smooth ? count->smooth : count->rough);
                out.smooth_cell[ci] = smooth ? 1 : 0;
            }
            for (std::uint32_t k = c.first; k < c.first + c.count; ++k) {
                if (known[k] != 0) continue;
                if (count != nullptr && smooth) ++count->interpolated;
                if (smooth) {
                    const double fa = L.sub[k].a / static_cast<double>(kFitGrid - 1);
                    const double fb = L.sub[k].b / static_cast<double>(kFitGrid - 1);
                    const Vec3 c00 = direct_of[static_cast<std::size_t>(c.corner[0])], c10 = direct_of[static_cast<std::size_t>(c.corner[1])];
                    const Vec3 c01 = direct_of[static_cast<std::size_t>(c.corner[2])], c11 = direct_of[static_cast<std::size_t>(c.corner[3])];
                    direct_of[k] = c00 * static_cast<float>((1 - fa) * (1 - fb)) + c10 * static_cast<float>(fa * (1 - fb)) +
                                   c01 * static_cast<float>((1 - fa) * fb) + c11 * static_cast<float>(fa * fb);
                    known[k] = 1;
                } else {
                    pending.push_back(k);
                }
            }
        }
    }, kCellsPerRange);
    std::size_t total = 0;
    for (const auto& range : pending_of) total += range.size();
    out.pending.reserve(total);
    for (const auto& range : pending_of) out.pending.insert(out.pending.end(), range.begin(), range.end());
    for (const RangeCount& c : counted) {
        out.smooth += c.smooth;
        out.rough += c.rough;
        out.interpolated += c.interpolated;
    }
    return out;
}

void assemble_fit_values(const FitSampleLayout& L, std::span<const std::uint32_t> pending, std::span<const Vec3> evaluated,
                         FitSampleDirect& d, std::span<const Vec3> indirect_of, std::span<Vec3> values) {
    std::vector<Vec3>& direct_of = d.direct;
    parallel::parallel_ranges(pending.size(), 0, [&](std::size_t first, std::size_t last) {
        for (std::size_t j = first; j < last; ++j) direct_of[pending[j]] = evaluated[j];
    });
    parallel::parallel_ranges(L.sample_count(), 0, [&](std::size_t first, std::size_t last) {
        for (std::size_t k = first; k < last; ++k) values[L.sample_point[k]] = direct_of[k] + indirect_of[k];
    });
}

}  // namespace hlradc::scene
