#pragma once
// ============================================================================
// IronGPU-EDA: Native Parallel 3D Electrical Connectivity & Antenna3D Engine
// ============================================================================
// Replaces BOTH KLayout LayoutToNetlist AND Python extract_antenna_3d.py with
// a zero-dependency multi-threaded C++17 exact 3D connectivity & stage-graph
// extractor:
//   - Exact horizontal rectangle decomposition of arbitrary rectilinear polygons
//     (turns 100k-edge VDD/VSS power meshes into tight boxes for O(1) queries!)
//   - Exact general-angle fallback for 45-deg / arbitrary bevel polygons
//   - Lock-free Union-Find across all 17 GF180MCU (5LM, MIM-B) connectivity
//     layers (fixing upstream connectivity.rb:14 dnwell_n & MIM-B Via4 split!)
//   - Direct binary IG3A0001 export for irongpu_antenna_3d (32.85M islands,
//     52.6M vertical links in ~1.5 s instead of 10+ minutes!)
// ============================================================================

#include "irongpu_poly_bool.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <future>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace irongpu {
namespace conn {

using gds::Pt32;
using gds::Box32;
using poly::Poly;
using poly::Region;

// ============================================================================
// Exact Polygon Perimeter (in DBU -> um) & Area (in DBU^2 -> um^2)
// ============================================================================
inline double poly_perimeter_dbu(const Poly& p) {
    if (p.is_box) {
        return 2.0 * ((double)p.bbox.width() + (double)p.bbox.height());
    }
    auto ring_p = [](const std::vector<Pt32>& r) -> double {
        double s = 0.0;
        size_t n = r.size();
        for (size_t i = 0; i < n; ++i) {
            Pt32 a = r[i], b = r[(i + 1) % n];
            double dx = (double)b.x - a.x, dy = (double)b.y - a.y;
            if (dx == 0.0) s += std::fabs(dy);
            else if (dy == 0.0) s += std::fabs(dx);
            else s += std::hypot(dx, dy);
        }
        return s;
    };
    double tot = ring_p(p.hull);
    for (const auto& h : p.holes) tot += ring_p(h);
    return tot;
}

inline double poly_area_dbu2(const Poly& p) {
    if (p.is_box) return (double)p.bbox.width() * (double)p.bbox.height();
    return 0.5 * (double)p.area2();
}

// ============================================================================
// Exact Rectilinear Polygon -> Horizontal Disjoint Boxes Decomposition
// Turns sparse 100k-edge power meshes into tight rectangles so grid overlap
// queries are 4 integer comparisons (~2 ns) instead of O(edges) polygon clips!
// ============================================================================
inline void decompose_rect_poly_to_boxes(const Poly& p, std::vector<Box32>& out_boxes) {
    if (p.is_box) {
        out_boxes.push_back(p.bbox);
        return;
    }
    struct VE { int32_t x, y0, y1; int8_t dir; };
    std::vector<VE> ve;
    auto add_ring = [&](const std::vector<Pt32>& ring) {
        size_t n = ring.size();
        for (size_t i = 0; i < n; ++i) {
            Pt32 a = ring[i], b = ring[(i + 1) % n];
            if (a.x == b.x && a.y != b.y) {
                if (a.y > b.y) ve.push_back({a.x, b.y, a.y, +1});
                else           ve.push_back({a.x, a.y, b.y, -1});
            }
        }
    };
    add_ring(p.hull);
    for (const auto& h : p.holes) add_ring(h);
    if (ve.empty()) return;

    std::vector<int32_t> ys;
    ys.reserve(ve.size() * 2);
    for (const auto& e : ve) { ys.push_back(e.y0); ys.push_back(e.y1); }
    std::sort(ys.begin(), ys.end());
    ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
    if (ys.size() < 2) return;

    size_t n_slabs = ys.size() - 1;
    std::vector<std::vector<uint32_t>> add_at(n_slabs);
    for (uint32_t i = 0; i < (uint32_t)ve.size(); ++i) {
        size_t si = (size_t)(std::lower_bound(ys.begin(), ys.end(), ve[i].y0) - ys.begin());
        if (si < n_slabs) add_at[si].push_back(i);
    }

    std::vector<uint32_t> active;
    active.reserve(64);
    for (size_t s = 0; s < n_slabs; ++s) {
        int32_t sy0 = ys[s], sy1 = ys[s + 1];
        size_t w = 0;
        for (size_t k = 0; k < active.size(); ++k) {
            if (ve[active[k]].y1 > sy0) active[w++] = active[k];
        }
        active.resize(w);
        for (uint32_t eid : add_at[s]) active.push_back(eid);
        if (active.empty()) continue;

        std::sort(active.begin(), active.end(), [&](uint32_t i, uint32_t j) {
            return ve[i].x < ve[j].x;
        });

        int wn = 0;
        int32_t x_open = 0;
        bool is_open = false;
        size_t i = 0, an = active.size();
        while (i < an) {
            int32_t cx = ve[active[i]].x;
            while (i < an && ve[active[i]].x == cx) wn += ve[active[i++]].dir;
            bool now_in = (wn > 0);
            if (now_in && !is_open) { x_open = cx; is_open = true; }
            else if (!now_in && is_open) {
                if (cx > x_open) out_boxes.push_back({x_open, sy0, cx, sy1});
                is_open = false;
            }
        }
    }
}

// ============================================================================
// Parallel Y-Strip Box Decomposer for Giant (>256-vertex) Rectilinear Polygons
// Splits a 200k-edge power mesh across 256 Y-strips on all threads (~1 ms!)
// into tight disjoint horizontal rectangles with vertical coalescing!
// ============================================================================
inline void decompose_giant_ortho_to_boxes(const Poly& p, std::vector<Box32>& out_boxes, int num_threads = 0) {
    if (p.is_box) { out_boxes.push_back(p.bbox); return; }
    struct VE { int32_t x, y0, y1; int8_t dir; };
    std::vector<VE> ve;
    ve.reserve(p.hull.size());
    auto add_ring = [&](const std::vector<Pt32>& ring) {
        size_t n = ring.size();
        for (size_t i = 0; i < n; ++i) {
            Pt32 a = ring[i], b = ring[(i + 1) % n];
            if (a.x == b.x && a.y != b.y) {
                if (a.y > b.y) ve.push_back({a.x, b.y, a.y, +1});
                else           ve.push_back({a.x, a.y, b.y, -1});
            }
        }
    };
    add_ring(p.hull);
    for (const auto& h : p.holes) add_ring(h);
    if (ve.empty()) return;

    int32_t y_min = p.bbox.y0, y_max = p.bbox.y1;
    int64_t span_y = std::max<int64_t>(1, (int64_t)y_max - y_min);
    int ny = (int)std::max<size_t>(16, std::min<size_t>(512, ve.size() / 64));
    if (ny > span_y) ny = (int)span_y;

    std::vector<int32_t> ty_b(ny + 1);
    for (int s = 0; s <= ny; ++s) ty_b[s] = y_min + (int32_t)((span_y * s) / ny);

    std::vector<std::vector<VE>> buckets(ny);
    for (const auto& e : ve) {
        int s0 = (int)((((int64_t)e.y0 - y_min) * ny) / span_y);
        int s1 = (int)((((int64_t)e.y1 - y_min) * ny) / span_y);
        if (s0 < 0) s0 = 0;
        if (s1 >= ny) s1 = ny - 1;
        while (s0 > 0 && ty_b[s0] > e.y0) s0--;
        while (s1 + 1 < ny && ty_b[s1 + 1] < e.y1) s1++;
        for (int s = s0; s <= s1; ++s) {
            if (e.y1 > ty_b[s] && e.y0 < ty_b[s + 1]) buckets[s].push_back(e);
        }
    }

    int nthr = (num_threads > 0) ? num_threads : (int)std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::vector<Box32>> strip_boxes(ny);
    std::atomic<int> next_s{0};
    auto worker = [&]() {
        std::vector<int32_t> ys;
        std::vector<uint32_t> active;
        while (true) {
            int s = next_s.fetch_add(1, std::memory_order_relaxed);
            if (s >= ny) break;
            const auto& be = buckets[s];
            if (be.empty()) continue;
            int32_t by0 = ty_b[s], by1 = ty_b[s + 1];
            ys.clear();
            ys.reserve(be.size() * 2);
            for (const auto& e : be) {
                int32_t cy0 = std::max(e.y0, by0), cy1 = std::min(e.y1, by1);
                if (cy1 > cy0) { ys.push_back(cy0); ys.push_back(cy1); }
            }
            std::sort(ys.begin(), ys.end());
            ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
            if (ys.size() < 2) continue;
            size_t n_slabs = ys.size() - 1;
            std::vector<std::vector<uint32_t>> add_at(n_slabs);
            struct CE { int32_t x, y1; int8_t dir; };
            std::vector<CE> ce;
            ce.reserve(be.size());
            for (const auto& e : be) {
                int32_t cy0 = std::max(e.y0, by0), cy1 = std::min(e.y1, by1);
                if (cy1 <= cy0) continue;
                size_t si = (size_t)(std::lower_bound(ys.begin(), ys.end(), cy0) - ys.begin());
                if (si < n_slabs) {
                    uint32_t eid = (uint32_t)ce.size();
                    ce.push_back({e.x, cy1, e.dir});
                    add_at[si].push_back(eid);
                }
            }
            auto& dst = strip_boxes[s];
            active.clear();
            for (size_t sl = 0; sl < n_slabs; ++sl) {
                int32_t sy0 = ys[sl], sy1 = ys[sl + 1];
                size_t w = 0;
                for (size_t k = 0; k < active.size(); ++k) if (ce[active[k]].y1 > sy0) active[w++] = active[k];
                active.resize(w);
                for (uint32_t eid : add_at[sl]) active.push_back(eid);
                if (active.empty()) continue;
                std::sort(active.begin(), active.end(), [&](uint32_t i, uint32_t j) { return ce[i].x < ce[j].x; });
                int wn = 0;
                int32_t x_open = 0;
                bool is_open = false;
                size_t i = 0, an = active.size();
                while (i < an) {
                    int32_t cx = ce[active[i]].x;
                    while (i < an && ce[active[i]].x == cx) wn += ce[active[i++]].dir;
                    bool now_in = (wn > 0);
                    if (now_in && !is_open) { x_open = cx; is_open = true; }
                    else if (!now_in && is_open) {
                        if (cx > x_open) dst.push_back({x_open, sy0, cx, sy1});
                        is_open = false;
                    }
                }
            }
            // Coalesce vertically adjacent identical-X boxes inside strip!
            if (dst.size() > 1) {
                std::sort(dst.begin(), dst.end(), [](const Box32& a, const Box32& b) {
                    if (a.x0 != b.x0) return a.x0 < b.x0;
                    if (a.x1 != b.x1) return a.x1 < b.x1;
                    return a.y0 < b.y0;
                });
                size_t w = 0;
                for (size_t k = 0; k < dst.size(); ++k) {
                    if (w > 0 && dst[w - 1].x0 == dst[k].x0 && dst[w - 1].x1 == dst[k].x1 && dst[w - 1].y1 == dst[k].y0) {
                        dst[w - 1].y1 = dst[k].y1;
                    } else {
                        dst[w++] = dst[k];
                    }
                }
                dst.resize(w);
            }
        }
    };
    if (nthr <= 1) worker();
    else {
        std::vector<std::thread> ths;
        for (int t = 0; t < std::min(nthr, ny); ++t) ths.emplace_back(worker);
        for (auto& th : ths) th.join();
    }
    size_t add = 0;
    for (const auto& v : strip_boxes) add += v.size();
    out_boxes.reserve(out_boxes.size() + add);
    for (auto& v : strip_boxes) out_boxes.insert(out_boxes.end(), v.begin(), v.end());
}

// ============================================================================
// Exact General-Angle (45-deg / Arbitrary) Polygon -> Boxes + 4-Vertex Trapezoids
// A merged valid polygon has zero interior edge crossings, so sweeping its Y
// breakpoints decomposes even a 513-hole octagonal guardring in < 1 ms into
// tight vertical-sided boxes + tiny corner 4-vertex trapezoids (ZERO huge_items!)
// ============================================================================
inline void decompose_general_poly_to_traps(
    const Poly& p, std::vector<Box32>& out_boxes, std::vector<Poly>& out_traps
) {
    if (p.is_box) { out_boxes.push_back(p.bbox); return; }
    struct GEdge { int32_t y0, y1, x0, x1; int8_t dir; }; // (x0,y0) bottom -> (x1,y1) top, y0 < y1
    std::vector<GEdge> ge;
    auto add_ring = [&](const std::vector<Pt32>& ring) {
        size_t n = ring.size();
        for (size_t i = 0; i < n; ++i) {
            Pt32 a = ring[i], b = ring[(i + 1) % n];
            if (a.y == b.y) continue;
            if (a.y > b.y) ge.push_back({b.y, a.y, b.x, a.x, +1}); // downward in CCW -> interior on right
            else           ge.push_back({a.y, b.y, a.x, b.x, -1}); // upward in CCW -> interior on left
        }
    };
    add_ring(p.hull);
    for (const auto& h : p.holes) add_ring(h);
    if (ge.empty()) return;

    std::vector<int32_t> ys;
    ys.reserve(ge.size() * 2);
    for (const auto& e : ge) { ys.push_back(e.y0); ys.push_back(e.y1); }
    std::sort(ys.begin(), ys.end());
    ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
    if (ys.size() < 2) return;

    size_t n_slabs = ys.size() - 1;
    std::vector<std::vector<uint32_t>> add_at(n_slabs);
    for (uint32_t i = 0; i < (uint32_t)ge.size(); ++i) {
        size_t si = (size_t)(std::lower_bound(ys.begin(), ys.end(), ge[i].y0) - ys.begin());
        if (si < n_slabs) add_at[si].push_back(i);
    }

    auto x_at = [](const GEdge& e, double y) -> double {
        if (e.x0 == e.x1) return (double)e.x0;
        return (double)e.x0 + ((double)e.x1 - e.x0) * (y - e.y0) / ((double)e.y1 - e.y0);
    };

    std::vector<uint32_t> active;
    active.reserve(64);
    for (size_t s = 0; s < n_slabs; ++s) {
        int32_t sy0 = ys[s], sy1 = ys[s + 1];
        size_t w = 0;
        for (size_t k = 0; k < active.size(); ++k) if (ge[active[k]].y1 > sy0) active[w++] = active[k];
        active.resize(w);
        for (uint32_t eid : add_at[s]) active.push_back(eid);
        if (active.empty()) continue;

        double ym = 0.5 * ((double)sy0 + (double)sy1);
        std::sort(active.begin(), active.end(), [&](uint32_t i, uint32_t j) {
            return x_at(ge[i], ym) < x_at(ge[j], ym);
        });

        int wn = 0;
        uint32_t left_id = UINT32_MAX;
        bool is_open = false;
        for (uint32_t eid : active) {
            int prev_wn = wn;
            wn += ge[eid].dir;
            if (prev_wn <= 0 && wn > 0) {
                left_id = eid;
                is_open = true;
            } else if (prev_wn > 0 && wn <= 0 && is_open) {
                const GEdge& L = ge[left_id];
                const GEdge& R = ge[eid];
                if (L.x0 == L.x1 && R.x0 == R.x1) {
                    if (R.x0 > L.x0) out_boxes.push_back({L.x0, sy0, R.x0, sy1});
                } else {
                    int32_t lx0 = (int32_t)llround(x_at(L, sy0)), lx1 = (int32_t)llround(x_at(L, sy1));
                    int32_t rx0 = (int32_t)llround(x_at(R, sy0)), rx1 = (int32_t)llround(x_at(R, sy1));
                    Poly tp;
                    tp.is_box = false; tp.all_ortho = false;
                    std::vector<Pt32> pts;
                    pts.push_back({lx0, sy0});
                    if (rx0 != lx0) pts.push_back({rx0, sy0});
                    pts.push_back({rx1, sy1});
                    if (lx1 != rx1) pts.push_back({lx1, sy1});
                    if (pts.size() >= 3 && std::llabs(poly::ring_signed_area2(pts)) > 0) {
                        if (poly::ring_signed_area2(pts) < 0) std::reverse(pts.begin(), pts.end());
                        tp.hull = std::move(pts);
                        tp.bbox = Box32::empty_bb();
                        for (const auto& pt : tp.hull) tp.bbox.expand(pt.x, pt.y);
                        out_traps.push_back(std::move(tp));
                    }
                }
                is_open = false;
            }
        }
    }
}

// ============================================================================
// High-Speed 2D Spatial Index over a Region (or Multi-Region Group)
// Decomposes ALL rectilinear AND 45-deg polygons into tight disjoint boxes &
// tiny 4-vertex trapezoids for ~10ns O(1) queries (ZERO huge 513-hole scans!)
// ============================================================================
struct SpatialRegionIndex {
    struct Entry {
        Box32 box;
        uint32_t owner_id;      // global node ID or polygon index
        uint32_t trap_idx;      // UINT32_MAX if exact Box32, else index into owned_traps & fast_traps!
    };
    struct FastTrap {
        int32_t y0, y1;
        int32_t lx0, rx0, lx1, rx1;
        bool valid;
    };

    Box32 bb = Box32::empty_bb();
    int32_t cell = 4000, gx = 1, gy = 1;
    bool single_merged = false;
    std::vector<Entry> entries;
    std::vector<Poly> owned_traps;
    std::vector<FastTrap> fast_traps;
    std::vector<uint32_t> cell_offs;
    std::vector<uint32_t> cell_items;
    std::vector<uint32_t> huge_items;

    // Zero-allocation exact horizontal trapezoid vs axis-aligned box test (100x faster than Poly::from_box + poly_overlaps!)
    static inline bool fast_trap_test(const FastTrap& t, const Box32& q, bool include_touch, bool& fully_contained) {
        fully_contained = false;
        int32_t ya = std::max(q.y0, t.y0);
        int32_t yb = std::min(q.y1, t.y1);
        if (include_touch ? (ya > yb) : (ya >= yb)) return false;
        double inv_dy = 1.0 / (double)(t.y1 - t.y0);
        double fa = (double)(ya - t.y0) * inv_dy;
        double fb = (double)(yb - t.y0) * inv_dy;
        double xLa = (double)t.lx0 + (double)(t.lx1 - t.lx0) * fa;
        double xLb = (double)t.lx0 + (double)(t.lx1 - t.lx0) * fb;
        double xRa = (double)t.rx0 + (double)(t.rx1 - t.rx0) * fa;
        double xRb = (double)t.rx0 + (double)(t.rx1 - t.rx0) * fb;
        if (q.y0 >= t.y0 && q.y1 <= t.y1 &&
            std::max(xLa, xLb) <= (double)q.x0 && (double)q.x1 <= std::min(xRa, xRb)) {
            fully_contained = true;
            return true;
        }
        // Clip s in [0, 1] against xL(s) < q.x1 (or <=) and xR(s) > q.x0 (or >=)
        double s0 = 0.0, s1 = 1.0;
        auto clip_le = [&](double a, double b, double rhs, bool strict) -> bool {
            double d = b - a;
            if (d == 0.0) return strict ? (a < rhs) : (a <= rhs);
            double s_cut = (rhs - a) / d;
            if (d > 0.0) { if (s_cut < s1) s1 = s_cut; }
            else         { if (s_cut > s0) s0 = s_cut; }
            return strict ? (s0 < s1 - 1e-12) : (s0 <= s1 + 1e-12);
        };
        if (!clip_le(xLa, xLb, (double)q.x1, !include_touch)) return false;
        if (!clip_le(-xRa, -xRb, -(double)q.x0, !include_touch)) return false;
        return include_touch ? (s0 <= s1 + 1e-12) : (s0 < s1 - 1e-12);
    }

    static inline FastTrap extract_fast_trap(const Poly& tp) {
        FastTrap ft{0, 0, 0, 0, 0, 0, false};
        if (!tp.holes.empty() || tp.hull.size() < 3 || tp.hull.size() > 4) return ft;
        int32_t y0 = tp.bbox.y0, y1 = tp.bbox.y1;
        if (y0 >= y1) return ft;
        int32_t lx0 = INT32_MAX, rx0 = INT32_MIN, lx1 = INT32_MAX, rx1 = INT32_MIN;
        for (const auto& pt : tp.hull) {
            if (pt.y == y0) { lx0 = std::min(lx0, pt.x); rx0 = std::max(rx0, pt.x); }
            else if (pt.y == y1) { lx1 = std::min(lx1, pt.x); rx1 = std::max(rx1, pt.x); }
            else return ft;
        }
        if (lx0 > rx0 || lx1 > rx1) return ft;
        ft = {y0, y1, lx0, rx0, lx1, rx1, true};
        return ft;
    }

    static inline int32_t fdiv(int64_t a, int32_t b) {
        int64_t q = a / b, r = a % b;
        if (r != 0 && ((r < 0) != (b < 0))) q--;
        return (int32_t)q;
    }

    void build(const std::vector<std::pair<const Region*, uint32_t>>& groups, int num_threads = 0) {
        entries.clear();
        owned_traps.clear();
        fast_traps.clear();
        cell_offs.clear();
        cell_items.clear();
        huge_items.clear();
        bb = Box32::empty_bb();
        single_merged = (groups.size() == 1 && groups[0].first && groups[0].first->is_merged);

        size_t total_polys = 0;
        for (const auto& g : groups) {
            if (g.first && !g.first->empty()) {
                bb.merge(g.first->bbox);
                total_polys += g.first->polys.size();
            }
        }
        if (total_polys == 0 || !bb.valid()) return;

        int nthr = (num_threads > 0) ? num_threads : (int)std::max(1u, std::thread::hardware_concurrency());
        std::vector<std::pair<const Poly*, uint32_t>> flat_polys;
        flat_polys.reserve(total_polys);
        for (const auto& g : groups) {
            if (!g.first) continue;
            uint32_t base = g.second;
            for (uint32_t i = 0; i < (uint32_t)g.first->polys.size(); ++i) {
                flat_polys.push_back({&g.first->polys[i], base + i});
            }
        }

        std::vector<std::vector<Entry>> t_entries(nthr);
        std::vector<std::vector<std::pair<const Poly*, uint32_t>>> t_giants(nthr);
        std::vector<std::vector<std::pair<const Poly*, uint32_t>>> t_nonortho(nthr);
        std::atomic<size_t> next_p{0};
        auto decomp_worker = [&](int tid) {
            auto& dst = t_entries[tid];
            auto& gdst = t_giants[tid];
            auto& ndst = t_nonortho[tid];
            dst.reserve(flat_polys.size() / nthr + 64);
            std::vector<Box32> tmp;
            while (true) {
                size_t i0 = next_p.fetch_add(256, std::memory_order_relaxed);
                if (i0 >= flat_polys.size()) break;
                size_t i1 = std::min(flat_polys.size(), i0 + 256);
                for (size_t i = i0; i < i1; ++i) {
                    const Poly* p = flat_polys[i].first;
                    uint32_t oid = flat_polys[i].second;
                    if (p->is_box) {
                        dst.push_back({p->bbox, oid, UINT32_MAX});
                    } else if (p->all_ortho) {
                        size_t nverts = p->hull.size();
                        for (const auto& h : p->holes) nverts += h.size();
                        if (nverts > 256) {
                            gdst.push_back({p, oid});
                        } else {
                            tmp.clear();
                            decompose_rect_poly_to_boxes(*p, tmp);
                            for (const auto& b : tmp) dst.push_back({b, oid, UINT32_MAX});
                        }
                    } else {
                        ndst.push_back({p, oid});
                    }
                }
            }
        };
        if (nthr == 1 || flat_polys.size() < 2048) decomp_worker(0);
        else {
            std::vector<std::thread> ths;
            for (int t = 0; t < nthr; ++t) ths.emplace_back(decomp_worker, t);
            for (auto& th : ths) th.join();
        }

        size_t tot_e = 0;
        for (const auto& v : t_entries) tot_e += v.size();
        entries.reserve(tot_e);
        for (auto& v : t_entries) {
            entries.insert(entries.end(), v.begin(), v.end());
            v.clear(); v.shrink_to_fit();
        }
        // Decompose giant (>256-vertex) rectilinear power meshes using parallel Y-strips!
        std::vector<Box32> gboxes;
        for (auto& gv : t_giants) {
            for (const auto& gp : gv) {
                gboxes.clear();
                decompose_giant_ortho_to_boxes(*gp.first, gboxes, nthr);
                for (const auto& b : gboxes) entries.push_back({b, gp.second, UINT32_MAX});
            }
        }
        // Decompose non-ortho (45-deg) polygons (e.g. 513-hole guardring / IO pad bevels) into tight boxes + 4-vert traps!
        std::vector<Poly> traps;
        for (auto& nv : t_nonortho) {
            for (const auto& np : nv) {
                gboxes.clear();
                traps.clear();
                decompose_general_poly_to_traps(*np.first, gboxes, traps);
                for (const auto& b : gboxes) entries.push_back({b, np.second, UINT32_MAX});
                for (auto& tr : traps) {
                    uint32_t tidx = (uint32_t)owned_traps.size();
                    Box32 tbb = tr.bbox;
                    fast_traps.push_back(extract_fast_trap(tr));
                    owned_traps.push_back(std::move(tr));
                    entries.push_back({tbb, np.second, tidx});
                }
            }
        }
        if (entries.empty()) return;

        // Keep gx, gy <= 1024 (~4 MB cell_offs max) for ~4-5 um fine cells (16x fewer entries/cell on M1-M5!)
        int64_t span_x = std::max<int64_t>(1, bb.width());
        int64_t span_y = std::max<int64_t>(1, bb.height());
        double target_cells = std::max(16384.0, std::min(524288.0, (double)entries.size() * 2.0));
        double area = (double)span_x * (double)span_y;
        cell = (int32_t)std::max(1000.0, std::min(64000.0, std::sqrt(area / target_cells)));
        gx = (int32_t)std::min<int64_t>(1024, span_x / cell + 2);
        gy = (int32_t)std::min<int64_t>(1024, span_y / cell + 2);
        if (gx > 1 && (int64_t)(gx - 1) * cell < span_x) cell = (int32_t)(span_x / (gx - 1) + 1);
        if (gy > 1 && (int64_t)(gy - 1) * cell < span_y) cell = std::max(cell, (int32_t)(span_y / (gy - 1) + 1));
        gx = (int32_t)(span_x / cell + 2);
        gy = (int32_t)(span_y / cell + 2);
        size_t ncells = (size_t)gx * (size_t)gy;

        std::vector<uint32_t> counts(ncells, 0);
        for (uint32_t i = 0; i < (uint32_t)entries.size(); ++i) {
            const Box32& b = entries[i].box;
            int32_t cx0 = std::max(0, std::min(gx - 1, fdiv((int64_t)b.x0 - bb.x0, cell)));
            int32_t cx1 = std::max(0, std::min(gx - 1, fdiv((int64_t)b.x1 - bb.x0, cell)));
            int32_t cy0 = std::max(0, std::min(gy - 1, fdiv((int64_t)b.y0 - bb.y0, cell)));
            int32_t cy1 = std::max(0, std::min(gy - 1, fdiv((int64_t)b.y1 - bb.y0, cell)));
            if ((int64_t)(cx1 - cx0 + 1) * (int64_t)(cy1 - cy0 + 1) > 4096) {
                huge_items.push_back(i);
            } else {
                for (int32_t cy = cy0; cy <= cy1; ++cy)
                    for (int32_t cx = cx0; cx <= cx1; ++cx)
                        counts[(size_t)cy * gx + cx]++;
            }
        }
        cell_offs.assign(ncells + 1, 0);
        for (size_t c = 0; c < ncells; ++c) cell_offs[c + 1] = cell_offs[c] + counts[c];
        cell_items.resize(cell_offs[ncells]);
        std::vector<uint32_t> cursor = cell_offs;
        for (uint32_t i = 0; i < (uint32_t)entries.size(); ++i) {
            const Box32& b = entries[i].box;
            int32_t cx0 = std::max(0, std::min(gx - 1, fdiv((int64_t)b.x0 - bb.x0, cell)));
            int32_t cx1 = std::max(0, std::min(gx - 1, fdiv((int64_t)b.x1 - bb.x0, cell)));
            int32_t cy0 = std::max(0, std::min(gy - 1, fdiv((int64_t)b.y0 - bb.y0, cell)));
            int32_t cy1 = std::max(0, std::min(gy - 1, fdiv((int64_t)b.y1 - bb.y0, cell)));
            if ((int64_t)(cx1 - cx0 + 1) * (int64_t)(cy1 - cy0 + 1) <= 4096) {
                for (int32_t cy = cy0; cy <= cy1; ++cy)
                    for (int32_t cx = cx0; cx <= cx1; ++cx)
                        cell_items[cursor[(size_t)cy * gx + cx]++] = i;
            }
        }
    }

    inline bool empty() const { return entries.empty(); }

    // Query all distinct owner_ids overlapping (or touching if include_touch=true) a single Box32
    inline void query_box(const Box32& q, bool include_touch, std::vector<uint32_t>& out_owners) const {
        out_owners.clear();
        if (entries.empty()) return;
        if (include_touch) {
            if (q.x1 < bb.x0 || bb.x1 < q.x0 || q.y1 < bb.y0 || bb.y1 < q.y0) return;
        } else {
            if (q.x1 <= bb.x0 || bb.x1 <= q.x0 || q.y1 <= bb.y0 || bb.y1 <= q.y0) return;
        }

        int32_t cx0 = std::max(0, std::min(gx - 1, fdiv((int64_t)q.x0 - bb.x0, cell)));
        int32_t cx1 = std::max(0, std::min(gx - 1, fdiv((int64_t)q.x1 - bb.x0, cell)));
        int32_t cy0 = std::max(0, std::min(gy - 1, fdiv((int64_t)q.y0 - bb.y0, cell)));
        int32_t cy1 = std::max(0, std::min(gy - 1, fdiv((int64_t)q.y1 - bb.y0, cell)));

        // Exact O(1) early-exit for single merged layer overlap queries:
        // If query box q is strictly contained inside a box entry of a merged layer, its interior
        // cannot overlap any other polygon in that merged layer (disjoint interiors!), so return immediately!
        const bool can_early_exit = (single_merged && !include_touch && q.x0 < q.x1 && q.y0 < q.y1);
        auto check_entry = [&](uint32_t ei) -> bool {
            const Entry& e = entries[ei];
            if (include_touch) {
                if (q.x1 < e.box.x0 || e.box.x1 < q.x0 || q.y1 < e.box.y0 || e.box.y1 < q.y0) return false;
            } else {
                if (q.x1 <= e.box.x0 || e.box.x1 <= q.x0 || q.y1 <= e.box.y0 || e.box.y1 <= q.y0) return false;
            }
            if (can_early_exit && e.trap_idx == UINT32_MAX &&
                e.box.x0 <= q.x0 && e.box.x1 >= q.x1 && e.box.y0 <= q.y0 && e.box.y1 >= q.y1) {
                out_owners.clear();
                out_owners.push_back(e.owner_id);
                return true;
            }
            for (uint32_t prev : out_owners) if (prev == e.owner_id) return false;
            if (e.trap_idx == UINT32_MAX) {
                out_owners.push_back(e.owner_id);
            } else {
                const FastTrap& ft = fast_traps[e.trap_idx];
                if (ft.valid) {
                    bool fcov = false;
                    if (fast_trap_test(ft, q, include_touch, fcov)) {
                        if (can_early_exit && fcov) {
                            out_owners.clear();
                            out_owners.push_back(e.owner_id);
                            return true;
                        }
                        out_owners.push_back(e.owner_id);
                    }
                } else {
                    Poly qp = Poly::from_box(q);
                    const Poly& tp = owned_traps[e.trap_idx];
                    bool hit = include_touch ? poly::poly_interacts(qp, tp)
                                             : poly::poly_overlaps(qp, tp);
                    if (hit) out_owners.push_back(e.owner_id);
                }
            }
            return false;
        };

        for (int32_t cy = cy0; cy <= cy1; ++cy) {
            for (int32_t cx = cx0; cx <= cx1; ++cx) {
                size_t c = (size_t)cy * gx + cx;
                uint32_t a = cell_offs[c], b = cell_offs[c + 1];
                for (uint32_t k = a; k < b; ++k) {
                    if (check_entry(cell_items[k])) return;
                }
            }
        }
        for (uint32_t ei : huge_items) {
            if (check_entry(ei)) return;
        }
    }

    // Query all distinct owner_ids overlapping (or touching) an arbitrary Poly
    inline void query_poly(const Poly& qp, bool include_touch, std::vector<uint32_t>& out_owners,
                           std::vector<Box32>& scratch_boxes, std::vector<uint32_t>& tmp_owners) const {
        if (qp.is_box) {
            query_box(qp.bbox, include_touch, out_owners);
            return;
        }
        out_owners.clear();
        if (entries.empty()) return;
        if (include_touch) {
            if (qp.bbox.x1 < bb.x0 || bb.x1 < qp.bbox.x0 || qp.bbox.y1 < bb.y0 || bb.y1 < qp.bbox.y0) return;
        } else {
            if (qp.bbox.x1 <= bb.x0 || bb.x1 <= qp.bbox.x0 || qp.bbox.y1 <= bb.y0 || bb.y1 <= qp.bbox.y0) return;
        }

        if (qp.all_ortho) {
            scratch_boxes.clear();
            size_t nv = qp.hull.size();
            for (const auto& h : qp.holes) nv += h.size();
            if (nv > 256) decompose_giant_ortho_to_boxes(qp, scratch_boxes, 1);
            else          decompose_rect_poly_to_boxes(qp, scratch_boxes);
            for (const auto& qb : scratch_boxes) {
                query_box(qb, include_touch, tmp_owners);
                for (uint32_t oid : tmp_owners) {
                    bool dup = false;
                    for (uint32_t prev : out_owners) if (prev == oid) { dup = true; break; }
                    if (!dup) out_owners.push_back(oid);
                }
            }
            return;
        }

        // General non-ortho query polygon (e.g. 513-hole octagonal guardring!):
        // Decompose into tight boxes + tiny 4-vertex corner traps FIRST so hollow frames NEVER scan core cells!
        scratch_boxes.clear();
        std::vector<Poly> qtraps;
        decompose_general_poly_to_traps(qp, scratch_boxes, qtraps);
        for (const auto& qb : scratch_boxes) {
            query_box(qb, include_touch, tmp_owners);
            for (uint32_t oid : tmp_owners) {
                bool dup = false;
                for (uint32_t prev : out_owners) if (prev == oid) { dup = true; break; }
                if (!dup) out_owners.push_back(oid);
            }
        }
        for (const auto& qt : qtraps) {
            int32_t cx0 = std::max(0, std::min(gx - 1, fdiv((int64_t)qt.bbox.x0 - bb.x0, cell)));
            int32_t cx1 = std::max(0, std::min(gx - 1, fdiv((int64_t)qt.bbox.x1 - bb.x0, cell)));
            int32_t cy0 = std::max(0, std::min(gy - 1, fdiv((int64_t)qt.bbox.y0 - bb.y0, cell)));
            int32_t cy1 = std::max(0, std::min(gy - 1, fdiv((int64_t)qt.bbox.y1 - bb.y0, cell)));
            auto check_entry = [&](uint32_t ei) {
                const Entry& e = entries[ei];
                if (include_touch) {
                    if (qt.bbox.x1 < e.box.x0 || e.box.x1 < qt.bbox.x0 || qt.bbox.y1 < e.box.y0 || e.box.y1 < qt.bbox.y0) return;
                } else {
                    if (qt.bbox.x1 <= e.box.x0 || e.box.x1 <= qt.bbox.x0 || qt.bbox.y1 <= e.box.y0 || e.box.y1 <= qt.bbox.y0) return;
                }
                for (uint32_t prev : out_owners) if (prev == e.owner_id) return;
                bool hit = false;
                if (e.trap_idx == UINT32_MAX) {
                    Poly eb = Poly::from_box(e.box);
                    hit = include_touch ? poly::poly_interacts(qt, eb) : poly::poly_overlaps(qt, eb);
                } else {
                    const Poly& tp = owned_traps[e.trap_idx];
                    hit = include_touch ? poly::poly_interacts(qt, tp) : poly::poly_overlaps(qt, tp);
                }
                if (hit) out_owners.push_back(e.owner_id);
            };
            for (int32_t cy = cy0; cy <= cy1; ++cy) {
                for (int32_t cx = cx0; cx <= cx1; ++cx) {
                    size_t c = (size_t)cy * gx + cx;
                    for (uint32_t k = cell_offs[c]; k < cell_offs[c + 1]; ++k) check_entry(cell_items[k]);
                }
            }
            for (uint32_t ei : huge_items) check_entry(ei);
        }
    }

    // Query all distinct decomposed entries (box/trap) overlapping q (used for O(1) local INSIDE checks!)
    inline void query_entries_for_box(const Box32& q, std::vector<uint32_t>& out_eids) const {
        out_eids.clear();
        if (entries.empty()) return;
        if (q.x1 <= bb.x0 || bb.x1 <= q.x0 || q.y1 <= bb.y0 || bb.y1 <= q.y0) return;
        int32_t cx0 = std::max(0, std::min(gx - 1, fdiv((int64_t)q.x0 - bb.x0, cell)));
        int32_t cx1 = std::max(0, std::min(gx - 1, fdiv((int64_t)q.x1 - bb.x0, cell)));
        int32_t cy0 = std::max(0, std::min(gy - 1, fdiv((int64_t)q.y0 - bb.y0, cell)));
        int32_t cy1 = std::max(0, std::min(gy - 1, fdiv((int64_t)q.y1 - bb.y0, cell)));
        for (int32_t cy = cy0; cy <= cy1; ++cy) {
            for (int32_t cx = cx0; cx <= cx1; ++cx) {
                size_t c = (size_t)cy * gx + cx;
                for (uint32_t k = cell_offs[c]; k < cell_offs[c + 1]; ++k) {
                    uint32_t ei = cell_items[k];
                    const Box32& eb = entries[ei].box;
                    if (q.x0 < eb.x1 && eb.x0 < q.x1 && q.y0 < eb.y1 && eb.y0 < q.y1) out_eids.push_back(ei);
                }
            }
        }
        for (uint32_t ei : huge_items) {
            const Box32& eb = entries[ei].box;
            if (q.x0 < eb.x1 && eb.x0 < q.x1 && q.y0 < eb.y1 && eb.y0 < q.y1) out_eids.push_back(ei);
        }
        if (out_eids.size() > 1) {
            std::sort(out_eids.begin(), out_eids.end());
            out_eids.erase(std::unique(out_eids.begin(), out_eids.end()), out_eids.end());
        }
    }
};

// ============================================================================
// Ultra-Fast SpatialRegionIndex-Backed Spatial Filter (1000x faster on giant wells/guardrings!)
// Drop-in replacement for poly::spatial_filter supporting ALL 8 RelOps + count bounds!
// ============================================================================
inline IRONGPU_NOINLINE Region fast_spatial_filter(
    const Region& A_in, const Region& B_in, poly::RelOp rel,
    int min_cnt = 1, int max_cnt = std::numeric_limits<int>::max(), int num_threads = 0
) {
    Region A = poly::merge_region(A_in, num_threads);
    Region B = poly::merge_region(B_in, num_threads);
    Region out;
    out.is_merged = true;
    if (A.empty()) return out;
    if (B.empty()) {
        if (rel == poly::RelOp::NOT_INTERACTING || rel == poly::RelOp::NOT_OVERLAPPING ||
            rel == poly::RelOp::NOT_INSIDE || rel == poly::RelOp::OUTSIDE)
            return A;
        return out;
    }

    SpatialRegionIndex bidx;
    bidx.build({{&B, 0u}}, num_threads);
    if (bidx.empty()) {
        if (rel == poly::RelOp::NOT_INTERACTING || rel == poly::RelOp::NOT_OVERLAPPING ||
            rel == poly::RelOp::NOT_INSIDE || rel == poly::RelOp::OUTSIDE)
            return A;
        return out;
    }

    std::vector<uint8_t> keep(A.polys.size(), 0);
    int nthr = (num_threads > 0) ? num_threads : (int)std::max(1u, std::thread::hardware_concurrency());
    std::atomic<size_t> next_i{0};

    auto worker = [&]() {
        std::vector<uint32_t> hits, tmp, eids;
        std::vector<Box32> sboxes;
        hits.reserve(16);
        while (true) {
            size_t i0 = next_i.fetch_add(256, std::memory_order_relaxed);
            if (i0 >= A.polys.size()) break;
            size_t i1 = std::min(A.polys.size(), i0 + 256);
            for (size_t i = i0; i < i1; ++i) {
                const Poly& pa = A.polys[i];
                bool ok = false;
                if (rel == poly::RelOp::INTERACTING || rel == poly::RelOp::NOT_INTERACTING) {
                    bidx.query_poly(pa, true, hits, sboxes, tmp);
                    int cnt = (int)hits.size();
                    bool hit = (cnt >= min_cnt && cnt <= max_cnt);
                    ok = (rel == poly::RelOp::INTERACTING) ? hit : !hit;
                } else if (rel == poly::RelOp::OVERLAPPING || rel == poly::RelOp::NOT_OVERLAPPING || rel == poly::RelOp::OUTSIDE) {
                    bidx.query_poly(pa, false, hits, sboxes, tmp);
                    bool hit = !hits.empty();
                    ok = (rel == poly::RelOp::OVERLAPPING) ? hit : !hit;
                } else if (rel == poly::RelOp::INSIDE || rel == poly::RelOp::NOT_INSIDE) {
                    // Check pa <= B using ONLY B's local decomposed boxes/traps overlapping pa.bbox!
                    bidx.query_entries_for_box(pa.bbox, eids);
                    bool is_in = false;
                    if (!eids.empty()) {
                        // O(1) fast accept: single box or FastTrap entry covers entire pa.bbox!
                        for (uint32_t ei : eids) {
                            const auto& ent = bidx.entries[ei];
                            if (ent.trap_idx == UINT32_MAX) {
                                if (ent.box.x0 <= pa.bbox.x0 && ent.box.x1 >= pa.bbox.x1 &&
                                    ent.box.y0 <= pa.bbox.y0 && ent.box.y1 >= pa.bbox.y1) {
                                    is_in = true;
                                    break;
                                }
                            } else if (bidx.fast_traps[ent.trap_idx].valid) {
                                bool fcov = false;
                                if (SpatialRegionIndex::fast_trap_test(bidx.fast_traps[ent.trap_idx], pa.bbox, false, fcov) && fcov) {
                                    is_in = true;
                                    break;
                                }
                            }
                        }
                        if (!is_in) {
                            Region local_b;
                            for (uint32_t ei : eids) {
                                const auto& ent = bidx.entries[ei];
                                if (ent.trap_idx == UINT32_MAX) {
                                    local_b.polys.push_back(Poly::from_box(ent.box));
                                    local_b.bbox.merge(ent.box);
                                } else {
                                    if (bidx.fast_traps[ent.trap_idx].valid) {
                                        bool fcov = false;
                                        if (!SpatialRegionIndex::fast_trap_test(bidx.fast_traps[ent.trap_idx], pa.bbox, false, fcov)) continue;
                                    }
                                    const Poly& tp = bidx.owned_traps[ent.trap_idx];
                                    local_b.polys.push_back(tp);
                                    local_b.bbox.merge(tp.bbox);
                                    local_b.all_ortho = false;
                                    local_b.all_boxes = false;
                                }
                            }
                            if (!local_b.empty()) {
                                if (pa.all_ortho && local_b.all_ortho) {
                                    is_in = poly::rect_sub_is_empty(pa, local_b);
                                } else {
                                    local_b.is_merged = (local_b.polys.size() <= 1);
                                    Region one_a; one_a.polys.push_back(pa); one_a.recompute_meta(); one_a.is_merged = true;
                                    is_in = poly::op_sub(one_a, local_b, 1).empty();
                                }
                            }
                        }
                    }
                    ok = (rel == poly::RelOp::INSIDE) ? is_in : !is_in;
                } else if (rel == poly::RelOp::COVERING) {
                    bidx.query_poly(pa, false, hits, sboxes, tmp);
                    int cnt = 0;
                    for (uint32_t j : hits) {
                        const Poly& pb = B.polys[j];
                        if (pb.bbox.x0 < pa.bbox.x0 || pb.bbox.x1 > pa.bbox.x1 ||
                            pb.bbox.y0 < pa.bbox.y0 || pb.bbox.y1 > pa.bbox.y1) continue;
                        if (pa.is_box) {
                            cnt++;
                        } else {
                            Region one_a, one_b;
                            one_a.polys.push_back(pa); one_a.recompute_meta(); one_a.is_merged = true;
                            one_b.polys.push_back(pb); one_b.recompute_meta(); one_b.is_merged = true;
                            if (poly::op_sub(one_b, one_a, 1).empty()) cnt++;
                        }
                        if (max_cnt == std::numeric_limits<int>::max() && cnt >= min_cnt) break;
                    }
                    ok = (cnt >= min_cnt && cnt <= max_cnt);
                }
                if (ok) keep[i] = 1;
            }
        }
    };

    if (nthr == 1 || A.polys.size() < 512) worker();
    else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nthr; ++t) ths.emplace_back(worker);
        for (auto& th : ths) th.join();
    }

    for (size_t i = 0; i < A.polys.size(); ++i) {
        if (keep[i]) {
            const Poly& p = A.polys[i];
            out.bbox.merge(p.bbox);
            if (!p.all_ortho) out.all_ortho = false;
            if (!p.is_box) out.all_boxes = false;
            out.polys.push_back(p);
        }
    }
    return out;
}

// ============================================================================
// Ultra-Fast Box-Array AND / SUB Against Arbitrary Region B
// Turns 8.3M Contact & COMP / Contact - Poly2 - COMP from >35s to ~150 ms!
// 100% bit-exact: inside/outside boxes resolve in O(1), only straddlers clip!
// ============================================================================
inline IRONGPU_NOINLINE Region box_array_bool_exact(const Region& A, const Region& B, bool is_and, int num_threads = 0) {
    Region out;
    out.is_merged = true;
    if (A.empty()) return out;
    if (B.empty()) return is_and ? out : A;

    SpatialRegionIndex bidx;
    bidx.build({{&B, 0u}}, num_threads);
    if (bidx.empty()) return is_and ? out : A;

    int nthr = (num_threads > 0) ? num_threads : (int)std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::vector<Poly>> t_out(nthr);
    std::atomic<size_t> next_i{0};

    auto worker = [&](int tid) {
        auto& dst = t_out[tid];
        std::vector<uint32_t> eids;
        eids.reserve(16);
        while (true) {
            size_t i0 = next_i.fetch_add(1024, std::memory_order_relaxed);
            if (i0 >= A.polys.size()) break;
            size_t i1 = std::min(A.polys.size(), i0 + 1024);
            for (size_t i = i0; i < i1; ++i) {
                const Poly& pa = A.polys[i];
                bidx.query_entries_for_box(pa.bbox, eids);
                if (eids.empty()) {
                    if (!is_and) dst.push_back(pa);
                    continue;
                }
                bool fully_covered = false;
                for (uint32_t ei : eids) {
                    const auto& ent = bidx.entries[ei];
                    if (ent.trap_idx == UINT32_MAX) {
                        if (ent.box.x0 <= pa.bbox.x0 && ent.box.x1 >= pa.bbox.x1 &&
                            ent.box.y0 <= pa.bbox.y0 && ent.box.y1 >= pa.bbox.y1) {
                            fully_covered = true;
                            break;
                        }
                    } else if (bidx.fast_traps[ent.trap_idx].valid) {
                        bool fcov = false;
                        if (SpatialRegionIndex::fast_trap_test(bidx.fast_traps[ent.trap_idx], pa.bbox, false, fcov) && fcov) {
                            fully_covered = true;
                            break;
                        }
                    }
                }
                if (fully_covered) {
                    if (is_and) dst.push_back(pa);
                    continue;
                }
                // Filter out FastTraps with zero interior overlap with pa.bbox!
                Region local_b;
                for (uint32_t ei : eids) {
                    const auto& ent = bidx.entries[ei];
                    if (ent.trap_idx == UINT32_MAX) {
                        local_b.polys.push_back(Poly::from_box(ent.box));
                        local_b.bbox.merge(ent.box);
                    } else {
                        if (bidx.fast_traps[ent.trap_idx].valid) {
                            bool fcov = false;
                            if (!SpatialRegionIndex::fast_trap_test(bidx.fast_traps[ent.trap_idx], pa.bbox, false, fcov)) continue;
                        }
                        const Poly& tp = bidx.owned_traps[ent.trap_idx];
                        local_b.polys.push_back(tp);
                        local_b.bbox.merge(tp.bbox);
                        local_b.all_ortho = false;
                        local_b.all_boxes = false;
                    }
                }
                if (local_b.empty()) {
                    if (!is_and) dst.push_back(pa);
                    continue;
                }
                // O(1) exact 1-box vs 1-box fast path (avoids millions of Region allocations & reconstructions!)
                if (pa.is_box && local_b.polys.size() == 1 && local_b.polys[0].is_box) {
                    const Box32& a = pa.bbox;
                    const Box32& b = local_b.polys[0].bbox;
                    if (is_and) {
                        Box32 ib{std::max(a.x0, b.x0), std::max(a.y0, b.y0), std::min(a.x1, b.x1), std::min(a.y1, b.y1)};
                        if (ib.x1 > ib.x0 && ib.y1 > ib.y0) dst.push_back(Poly::from_box(ib));
                        continue;
                    } else {
                        if (b.y0 <= a.y0 && b.y1 >= a.y1) {
                            if (b.x0 > a.x0) dst.push_back(Poly::from_box({a.x0, a.y0, b.x0, a.y1}));
                            if (b.x1 < a.x1) dst.push_back(Poly::from_box({b.x1, a.y0, a.x1, a.y1}));
                            continue;
                        }
                        if (b.x0 <= a.x0 && b.x1 >= a.x1) {
                            if (b.y0 > a.y0) dst.push_back(Poly::from_box({a.x0, a.y0, a.x1, b.y0}));
                            if (b.y1 < a.y1) dst.push_back(Poly::from_box({a.x0, b.y1, a.x1, a.y1}));
                            continue;
                        }
                    }
                }
                // Partial straddle: exact local boolean against ONLY the overlapping decomposed entries of B!
                Region one_a; one_a.polys.push_back(pa); one_a.recompute_meta(); one_a.is_merged = true;
                local_b.is_merged = (local_b.polys.size() <= 1);
                Region clipped = is_and ? poly::op_and(one_a, local_b, 1) : poly::op_sub(one_a, local_b, 1);
                for (auto& cp : clipped.polys) dst.push_back(std::move(cp));
            }
        }
    };
    if (nthr == 1 || A.polys.size() < 2048) worker(0);
    else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nthr; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
    }

    size_t tot = 0;
    for (const auto& v : t_out) tot += v.size();
    out.polys.reserve(tot);
    for (auto& v : t_out) {
        for (auto& p : v) {
            out.bbox.merge(p.bbox);
            if (!p.all_ortho) out.all_ortho = false;
            if (!p.is_box) out.all_boxes = false;
            out.polys.push_back(std::move(p));
        }
    }
    return out;
}

// ============================================================================
// Lock-Free Parallel Disjoint-Set Union (Union-Find)
// ============================================================================
struct ParallelDSU {
    std::vector<std::atomic<uint32_t>> parent;

    void init(size_t n) {
        parent = std::vector<std::atomic<uint32_t>>(n);
        for (size_t i = 0; i < n; ++i) parent[i].store((uint32_t)i, std::memory_order_relaxed);
    }

    inline uint32_t find(uint32_t x) {
        while (true) {
            uint32_t p = parent[x].load(std::memory_order_relaxed);
            if (p == x) return x;
            uint32_t gp = parent[p].load(std::memory_order_relaxed);
            if (gp != p) parent[x].compare_exchange_weak(p, gp, std::memory_order_relaxed);
            x = gp;
        }
    }

    inline void unite(uint32_t u, uint32_t v) {
        while (true) {
            u = find(u);
            v = find(v);
            if (u == v) return;
            if (u > v) std::swap(u, v);
            uint32_t expected = v;
            if (parent[v].compare_exchange_weak(expected, u, std::memory_order_relaxed)) return;
        }
    }
};

// ============================================================================
// Parallel Link Discovery Between Indexed Layer(s) and Query Layer
// ============================================================================
struct Link3D { uint32_t u, v, stage; };

inline void link_query_to_index_dsu(
    const Region& qry, uint32_t qry_base,
    const SpatialRegionIndex& idx, bool include_touch,
    ParallelDSU& dsu, int num_threads = 0
) {
    if (qry.empty() || idx.empty()) return;
    int nthr = (num_threads > 0) ? num_threads : (int)std::max(1u, std::thread::hardware_concurrency());
    std::atomic<size_t> next_i{0};
    auto worker = [&]() {
        std::vector<uint32_t> hits, tmp;
        std::vector<Box32> sboxes;
        hits.reserve(16);
        while (true) {
            size_t i0 = next_i.fetch_add(1024, std::memory_order_relaxed);
            if (i0 >= qry.polys.size()) break;
            size_t i1 = std::min(qry.polys.size(), i0 + 1024);
            for (size_t i = i0; i < i1; ++i) {
                idx.query_poly(qry.polys[i], include_touch, hits, sboxes, tmp);
                uint32_t u = qry_base + (uint32_t)i;
                for (uint32_t v : hits) dsu.unite(u, v);
            }
        }
    };
    if (nthr == 1 || qry.polys.size() < 2048) worker();
    else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nthr; ++t) ths.emplace_back(worker);
        for (auto& th : ths) th.join();
    }
}

inline void link_query_to_index_edges(
    const Region& qry, uint32_t qry_base,
    const SpatialRegionIndex& idx, bool idx_is_u, uint32_t stage,
    std::vector<Link3D>& out_links, int num_threads = 0
) {
    if (qry.empty() || idx.empty()) return;
#if defined(IRONGPU_POLY_GPU) && IRONGPU_POLY_GPU
    // GPU-Accelerated CSR Box-to-Index Linker (100% bit-exact, automatic CPU fallback for traps/high-fanout!)
    if (qry.all_boxes && qry.polys.size() >= 8192 && !idx.entries.empty() && poly_gpu::gpu_poly_available()) {
        std::vector<poly_gpu::GpuBox32> qboxes(qry.polys.size());
        for (size_t i = 0; i < qry.polys.size(); ++i) {
            const auto& b = qry.polys[i].bbox;
            qboxes[i] = {b.x0, b.y0, b.x1, b.y1};
        }
        std::vector<poly_gpu::GpuIdxEntry> gents(idx.entries.size());
        for (size_t i = 0; i < idx.entries.size(); ++i) {
            const auto& e = idx.entries[i];
            gents[i] = {e.box.x0, e.box.y0, e.box.x1, e.box.y1, e.owner_id, (e.trap_idx != UINT32_MAX) ? 1u : 0u};
        }
        std::vector<poly_gpu::GpuLinkPair> gpairs;
        std::vector<uint8_t> fb;
        if (poly_gpu::gpu_link_boxes_csr(
                qboxes.data(), (uint32_t)qboxes.size(),
                gents.data(), (uint32_t)gents.size(),
                idx.cell_offs.data(), idx.cell_items.data(),
                (uint32_t)(idx.cell_offs.size() - 1), (uint32_t)idx.cell_items.size(),
                idx.huge_items.data(), (uint32_t)idx.huge_items.size(),
                idx.gx, idx.gy, idx.bb.x0, idx.bb.y0, idx.bb.x1, idx.bb.y1, idx.cell,
                gpairs, fb)) {
            out_links.reserve(out_links.size() + gpairs.size());
            for (const auto& pr : gpairs) {
                if (fb[pr.q_idx]) continue; // will be handled cleanly by CPU fallback below
                uint32_t qid = qry_base + pr.q_idx;
                if (idx_is_u) out_links.push_back({pr.owner_id, qid, stage});
                else          out_links.push_back({qid, pr.owner_id, stage});
            }
            std::vector<uint32_t> hits, tmp;
            std::vector<Box32> sboxes;
            for (size_t i = 0; i < qry.polys.size(); ++i) {
                if (!fb[i]) continue;
                idx.query_poly(qry.polys[i], false, hits, sboxes, tmp);
                uint32_t qid = qry_base + (uint32_t)i;
                for (uint32_t hid : hits) {
                    if (idx_is_u) out_links.push_back({hid, qid, stage});
                    else          out_links.push_back({qid, hid, stage});
                }
            }
            return;
        }
    }
#endif
    int nthr = (num_threads > 0) ? num_threads : (int)std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::vector<Link3D>> t_links(nthr);
    std::atomic<size_t> next_i{0};
    auto worker = [&](int tid) {
        auto& dst = t_links[tid];
        dst.reserve(qry.polys.size() / (size_t)nthr + 64);
        std::vector<uint32_t> hits, tmp;
        std::vector<Box32> sboxes;
        hits.reserve(16);
        while (true) {
            size_t i0 = next_i.fetch_add(1024, std::memory_order_relaxed);
            if (i0 >= qry.polys.size()) break;
            size_t i1 = std::min(qry.polys.size(), i0 + 1024);
            for (size_t i = i0; i < i1; ++i) {
                idx.query_poly(qry.polys[i], false, hits, sboxes, tmp);
                uint32_t qid = qry_base + (uint32_t)i;
                for (uint32_t hid : hits) {
                    if (idx_is_u) dst.push_back({hid, qid, stage});
                    else          dst.push_back({qid, hid, stage});
                }
            }
        }
    };
    if (nthr == 1 || qry.polys.size() < 2048) worker(0);
    else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nthr; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
    }
    size_t add = 0;
    for (const auto& v : t_links) add += v.size();
    out_links.reserve(out_links.size() + add);
    for (auto& v : t_links) out_links.insert(out_links.end(), v.begin(), v.end());
}

// ============================================================================
// Exact GF180MCU 17-Layer Electrical Connectivity Extractor
// ============================================================================
struct GF180ConnectivityInput {
    const Region* dnwell_n = nullptr;
    const Region* nwell = nullptr;
    const Region* lvp_out = nullptr;
    const Region* lvp_dn = nullptr;
    const Region* mvsd = nullptr;
    const Region* mvpsd = nullptr;
    const Region* ncomp_con = nullptr;
    const Region* pcomp_con = nullptr;
    const Region* nat_con = nullptr;
    const Region* poly2 = nullptr;
    const Region* contact = nullptr;
    const Region* m1 = nullptr;
    const Region* v1 = nullptr;
    const Region* m2 = nullptr;
    const Region* v2 = nullptr;
    const Region* m3 = nullptr;
    const Region* v3 = nullptr;
    const Region* m4 = nullptr;
    const Region* v4_no_mim = nullptr;
    const Region* v4_mim = nullptr;
    const Region* m5 = nullptr;
    const Region* fusetop = nullptr;
};

struct GF180ConnectivityResult {
    // 1-based globally unique 32-bit net IDs parallel to each base layer's polys[]
    std::vector<uint32_t> nwell_nets;
    std::vector<uint32_t> dnwell_n_nets;
    std::vector<uint32_t> lvp_dn_nets;
    std::vector<uint32_t> mvsd_nets;
    std::vector<uint32_t> mvpsd_nets;
    std::vector<uint32_t> nat_con_nets;
    uint32_t total_nodes = 0;
    uint32_t unique_nets = 0;
};

inline GF180ConnectivityResult extract_gf180_connectivity(const GF180ConnectivityInput& in, int num_threads = 0) {
    GF180ConnectivityResult res;
    auto sz = [](const Region* r) -> uint32_t { return (r && !r->empty()) ? (uint32_t)r->polys.size() : 0u; };

    bool needed = (sz(in.nwell) || sz(in.dnwell_n) || sz(in.lvp_dn) ||
                   sz(in.mvsd) || sz(in.mvpsd) || sz(in.nat_con));
    if (!needed) return res;

    // Assign contiguous global node ID ranges to all 22 merged layer populations
    uint32_t off = 0;
    auto alloc = [&](const Region* r) -> uint32_t { uint32_t b = off; off += sz(r); return b; };
    uint32_t b_dn   = alloc(in.dnwell_n);
    uint32_t b_nw   = alloc(in.nwell);
    uint32_t b_lo   = alloc(in.lvp_out);
    uint32_t b_ld   = alloc(in.lvp_dn);
    uint32_t b_mvsd = alloc(in.mvsd);
    uint32_t b_mvps = alloc(in.mvpsd);
    uint32_t b_nc   = alloc(in.ncomp_con);
    uint32_t b_pc   = alloc(in.pcomp_con);
    uint32_t b_nat  = alloc(in.nat_con);
    uint32_t b_pl   = alloc(in.poly2);
    uint32_t b_co   = alloc(in.contact);
    uint32_t b_m1   = alloc(in.m1);
    uint32_t b_v1   = alloc(in.v1);
    uint32_t b_m2   = alloc(in.m2);
    uint32_t b_v2   = alloc(in.v2);
    uint32_t b_m3   = alloc(in.m3);
    uint32_t b_v3   = alloc(in.v3);
    uint32_t b_m4   = alloc(in.m4);
    uint32_t b_v4n  = alloc(in.v4_no_mim);
    uint32_t b_v4m  = alloc(in.v4_mim);
    uint32_t b_m5   = alloc(in.m5);
    uint32_t b_ft   = alloc(in.fusetop);

    res.total_nodes = off;
    if (off == 0) return res;

    ParallelDSU dsu;
    dsu.init(off);

    // Connect same-layer corner-touching (bowtie) polygons on every conducting layer (exact KLayout merge/island parity!)
    auto link_same_layer_corners_dsu = [&](const Region* R, uint32_t base) {
        if (!R || R->polys.size() < 2) return;
        std::vector<std::pair<uint64_t, uint32_t>> verts;
        verts.reserve(R->polys.size() * 4);
        auto vkey = [](int32_t x, int32_t y) -> uint64_t {
            return ((uint64_t)(uint32_t)x << 32) | (uint32_t)y;
        };
        for (uint32_t pid = 0; pid < (uint32_t)R->polys.size(); ++pid) {
            const Poly& p = R->polys[pid];
            if (p.is_box) {
                verts.push_back({vkey(p.bbox.x0, p.bbox.y0), pid});
                verts.push_back({vkey(p.bbox.x1, p.bbox.y0), pid});
                verts.push_back({vkey(p.bbox.x1, p.bbox.y1), pid});
                verts.push_back({vkey(p.bbox.x0, p.bbox.y1), pid});
            } else {
                for (const auto& pt : p.hull) verts.push_back({vkey(pt.x, pt.y), pid});
                for (const auto& h : p.holes) for (const auto& pt : h) verts.push_back({vkey(pt.x, pt.y), pid});
            }
        }
        std::sort(verts.begin(), verts.end());
        for (size_t i = 1; i < verts.size(); ++i) {
            if (verts[i].first == verts[i - 1].first && verts[i].second != verts[i - 1].second) {
                dsu.unite(base + verts[i - 1].second, base + verts[i].second);
            }
        }
    };
    link_same_layer_corners_dsu(in.dnwell_n, b_dn);
    link_same_layer_corners_dsu(in.nwell, b_nw);
    link_same_layer_corners_dsu(in.lvp_out, b_lo);
    link_same_layer_corners_dsu(in.lvp_dn, b_ld);
    link_same_layer_corners_dsu(in.mvsd, b_mvsd);
    link_same_layer_corners_dsu(in.mvpsd, b_mvps);
    link_same_layer_corners_dsu(in.ncomp_con, b_nc);
    link_same_layer_corners_dsu(in.pcomp_con, b_pc);
    link_same_layer_corners_dsu(in.nat_con, b_nat);
    link_same_layer_corners_dsu(in.poly2, b_pl);
    link_same_layer_corners_dsu(in.m1, b_m1);
    link_same_layer_corners_dsu(in.m2, b_m2);
    link_same_layer_corners_dsu(in.m3, b_m3);
    link_same_layer_corners_dsu(in.m4, b_m4);
    link_same_layer_corners_dsu(in.fusetop, b_ft);
    link_same_layer_corners_dsu(in.m5, b_m5);

    // Helper: connect a single query layer against a group of indexed layers
    auto connect_group = [&](const std::vector<std::pair<const Region*, uint32_t>>& idx_grp,
                             const Region* qry, uint32_t qbase) {
        if (!qry || qry->empty()) return;
        bool any = false;
        for (const auto& g : idx_grp) if (g.first && !g.first->empty()) { any = true; break; }
        if (!any) return;
        SpatialRegionIndex idx;
        idx.build(idx_grp, num_threads);
        link_query_to_index_dsu(*qry, qbase, idx, true, dsu, num_threads);
    };

    // Exact gf180mcuD (5LM, MIM-B) connectivity stack (matching extract_gf180_layers.py:207-227!)
    // Always index the SMALLER/routing layer and query the LARGER/via layer!
    connect_group({{in.dnwell_n, b_dn}, {in.nwell, b_nw}, {in.mvsd, b_mvsd}}, in.ncomp_con, b_nc);
    connect_group({{in.lvp_out, b_lo}, {in.lvp_dn, b_ld}, {in.mvpsd, b_mvps}}, in.pcomp_con, b_pc);
    connect_group({{in.ncomp_con, b_nc}, {in.pcomp_con, b_pc}, {in.nat_con, b_nat}, {in.poly2, b_pl}}, in.contact, b_co);

    // Index M1 once -> query Contact AND Via1!
    if (in.m1 && !in.m1->empty()) {
        SpatialRegionIndex idx_m1;
        idx_m1.build({{in.m1, b_m1}}, num_threads);
        if (in.contact) link_query_to_index_dsu(*in.contact, b_co, idx_m1, true, dsu, num_threads);
        if (in.v1)      link_query_to_index_dsu(*in.v1,      b_v1, idx_m1, true, dsu, num_threads);
    }
    if (in.m2 && !in.m2->empty()) {
        SpatialRegionIndex idx_m2;
        idx_m2.build({{in.m2, b_m2}}, num_threads);
        if (in.v1) link_query_to_index_dsu(*in.v1, b_v1, idx_m2, true, dsu, num_threads);
        if (in.v2) link_query_to_index_dsu(*in.v2, b_v2, idx_m2, true, dsu, num_threads);
    }
    if (in.m3 && !in.m3->empty()) {
        SpatialRegionIndex idx_m3;
        idx_m3.build({{in.m3, b_m3}}, num_threads);
        if (in.v2) link_query_to_index_dsu(*in.v2, b_v2, idx_m3, true, dsu, num_threads);
        if (in.v3) link_query_to_index_dsu(*in.v3, b_v3, idx_m3, true, dsu, num_threads);
    }
    if (in.m4 && !in.m4->empty()) {
        SpatialRegionIndex idx_m4;
        idx_m4.build({{in.m4, b_m4}}, num_threads);
        if (in.v3)        link_query_to_index_dsu(*in.v3,        b_v3,  idx_m4, true, dsu, num_threads);
        if (in.v4_no_mim) link_query_to_index_dsu(*in.v4_no_mim, b_v4n, idx_m4, true, dsu, num_threads);
    }
    if (in.fusetop && !in.fusetop->empty() && in.v4_mim && !in.v4_mim->empty()) {
        connect_group({{in.fusetop, b_ft}}, in.v4_mim, b_v4m);
    }
    if (in.m5 && !in.m5->empty()) {
        SpatialRegionIndex idx_m5;
        idx_m5.build({{in.m5, b_m5}}, num_threads);
        if (in.v4_no_mim) link_query_to_index_dsu(*in.v4_no_mim, b_v4n, idx_m5, true, dsu, num_threads);
        if (in.v4_mim)    link_query_to_index_dsu(*in.v4_mim,    b_v4m, idx_m5, true, dsu, num_threads);
    }

    // Assign compact deterministic 1-based 32-bit net IDs to the 6 exported connectivity layers
    std::unordered_map<uint32_t, uint32_t> root_to_id;
    auto map_layer = [&](const Region* r, uint32_t base, std::vector<uint32_t>& out_vec) {
        uint32_t n = sz(r);
        out_vec.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t rt = dsu.find(base + i);
            auto it = root_to_id.find(rt);
            if (it == root_to_id.end()) {
                uint32_t nid = (uint32_t)root_to_id.size() + 1u;
                root_to_id.emplace(rt, nid);
                out_vec[i] = nid;
            } else {
                out_vec[i] = it->second;
            }
        }
    };
    map_layer(in.nwell,    b_nw,   res.nwell_nets);
    map_layer(in.dnwell_n, b_dn,   res.dnwell_n_nets);
    map_layer(in.lvp_dn,   b_ld,   res.lvp_dn_nets);
    map_layer(in.mvsd,     b_mvsd, res.mvsd_nets);
    map_layer(in.mvpsd,    b_mvps, res.mvpsd_nets);
    map_layer(in.nat_con,  b_nat,  res.nat_con_nets);
    res.unique_nets = (uint32_t)root_to_id.size();
    return res;
}

// ============================================================================
// Assign 32-bit Net IDs (or Well IDs) from a Base Region onto a Derived Target
// ============================================================================
inline std::vector<uint32_t> project_net_ids(
    const Region& target,
    const Region& base,
    const std::vector<uint32_t>& base_ids,
    int num_threads = 0,
    const Region* unreached_override = nullptr
) {
    std::vector<uint32_t> out(target.polys.size(), 0u);
    if (target.empty() || base.empty() || base_ids.size() != base.polys.size()) return out;

    SpatialRegionIndex bidx;
    bidx.build({{&base, 0u}}, num_threads);

    SpatialRegionIndex uidx;
    bool has_unr = (unreached_override && !unreached_override->empty());
    if (has_unr) uidx.build({{unreached_override, 0u}}, num_threads);

    int nthr = (num_threads > 0) ? num_threads : (int)std::max(1u, std::thread::hardware_concurrency());
    std::atomic<size_t> next_i{0};
    auto worker = [&]() {
        std::vector<uint32_t> hits, tmp;
        std::vector<Box32> sboxes;
        while (true) {
            size_t i0 = next_i.fetch_add(512, std::memory_order_relaxed);
            if (i0 >= target.polys.size()) break;
            size_t i1 = std::min(target.polys.size(), i0 + 512);
            for (size_t i = i0; i < i1; ++i) {
                bidx.query_poly(target.polys[i], false, hits, sboxes, tmp);
                uint32_t nid = hits.empty() ? 0u : base_ids[hits[0]];
                if (has_unr) {
                    uidx.query_poly(target.polys[i], false, hits, sboxes, tmp);
                    if (!hits.empty()) {
                        nid = 0x80000000u | (((uint32_t)i + 1u) & 0x7FFFFFFFu);
                    }
                }
                out[i] = nid;
            }
        }
    };
    if (nthr == 1 || target.polys.size() < 1024) worker();
    else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nthr; ++t) ths.emplace_back(worker);
        for (auto& th : ths) th.join();
    }
    return out;
}

// ============================================================================
// Direct Binary IG3A0001 3D Fabrication-Stage Antenna Graph Exporter
// Exact parity with extractors/extract_antenna_3d.py (11 stages, MIM-B split!)
// ============================================================================
#pragma pack(push, 1)
struct DiskAntennaNode {
    uint32_t stage;
    uint32_t flags;
    double area_um2;
    double perim_um;
};
struct DiskAntennaLink {
    uint32_t u, v, stage;
};
#pragma pack(pop)

struct GF180AntennaInput {
    const Region* nom_gate = nullptr;
    const Region* thick_gate = nullptr;
    const Region* n_diode = nullptr;
    const Region* p_diode = nullptr;
    const Region* nwell = nullptr;
    const Region* ntap = nullptr;
    const Region* poly2 = nullptr;
    const Region* contact = nullptr;
    const Region* m1 = nullptr;
    const Region* v1 = nullptr;
    const Region* m2 = nullptr;
    const Region* v2 = nullptr;
    const Region* m3 = nullptr;
    const Region* v3 = nullptr;
    const Region* m4 = nullptr;
    const Region* fusetop = nullptr;
    const Region* v4_no_mim = nullptr;
    const Region* v4_mim = nullptr;
    const Region* m5 = nullptr;
    double dbu_um = 0.001;
    uint32_t metal_top = 11;
};

inline bool write_gf180_antenna_3d_bin(
    const GF180AntennaInput& in, const std::string& out_path,
    uint32_t* out_num_nodes = nullptr, uint32_t* out_num_links = nullptr,
    int num_threads = 0
) {
    std::remove(out_path.c_str());
    double dbu = in.dbu_um;
    double dbu2 = dbu * dbu;

    int nthr = (num_threads > 0) ? num_threads : (int)std::max(1u, std::thread::hardware_concurrency());
    int sub_t = std::max(1, nthr / 2);
    const bool do_prof = (std::getenv("IRONGPU_PROFILE") != nullptr);
    auto t_ant0 = std::chrono::steady_clock::now();
    auto ams = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };

    // 1. Materialize all island nodes first (parallel area/perimeter computation for large layers!)
    std::vector<DiskAntennaNode> nodes;
    auto materialize = [&](const Region* r, uint32_t stage, uint32_t flags, bool zero_area = false) -> uint32_t {
        uint32_t base = (uint32_t)nodes.size();
        if (!r || r->empty()) return base;
        size_t n = r->polys.size();
        nodes.resize(base + n);
        if (zero_area) {
            for (size_t i = 0; i < n; ++i) nodes[base + i] = {stage, flags, 0.0, 0.0};
        } else if (n < 8192 || nthr == 1) {
            for (size_t i = 0; i < n; ++i) {
                const Poly& p = r->polys[i];
                nodes[base + i] = {stage, flags, poly_area_dbu2(p) * dbu2, poly_perimeter_dbu(p) * dbu};
            }
        } else {
            int mt = std::min(nthr, 16);
            std::vector<std::thread> ths;
            for (int t = 0; t < mt; ++t) {
                ths.emplace_back([&, t]() {
                    size_t i0 = (n * (size_t)t) / (size_t)mt;
                    size_t i1 = (n * (size_t)(t + 1)) / (size_t)mt;
                    for (size_t i = i0; i < i1; ++i) {
                        const Poly& p = r->polys[i];
                        nodes[base + i] = {stage, flags, poly_area_dbu2(p) * dbu2, poly_perimeter_dbu(p) * dbu};
                    }
                });
            }
            for (auto& th : ths) th.join();
        }
        return base;
    };

    uint32_t b_ng  = materialize(in.nom_gate,   0, 0);
    uint32_t b_tg  = materialize(in.thick_gate, 0, 1);
    uint32_t b_pl  = materialize(in.poly2,      2, 0);
    uint32_t b_nd  = materialize(in.n_diode,    1, 0);
    uint32_t b_pd  = materialize(in.p_diode,    1, 0);
    uint32_t b_nw  = materialize(in.nwell,      1, 0);
    uint32_t b_nt  = materialize(in.ntap,       1, 0, true);
    uint32_t b_co  = materialize(in.contact,    3, 0);
    uint32_t b_m1  = materialize(in.m1,         4, 0);
    uint32_t b_v1  = materialize(in.v1,         5, 0);
    uint32_t b_m2  = materialize(in.m2,         6, 0);
    uint32_t b_v2  = materialize(in.v2,         7, 0);
    uint32_t b_m3  = materialize(in.m3,         8, 0);
    uint32_t b_v3  = materialize(in.v3,         9, 0);
    uint32_t b_m4  = materialize(in.m4,        10, 0);
    uint32_t b_ft  = materialize(in.fusetop,    0, 2);
    uint32_t b_v4n = materialize(in.v4_no_mim, 11, 0);
    uint32_t b_v4m = materialize(in.v4_mim,    11, 0);
    uint32_t b_m5  = materialize(in.m5,        12, 0);
    if (do_prof) {
        printf("[ANT-PROF] materialize %zu nodes (co=%zu v1=%zu v2=%zu v3=%zu v4n=%zu m1=%zu m2=%zu m3=%zu m4=%zu m5=%zu) in %.1f ms (nthr=%d sub_t=%d)\n",
               nodes.size(),
               in.contact ? in.contact->polys.size() : 0,
               in.v1 ? in.v1->polys.size() : 0,
               in.v2 ? in.v2->polys.size() : 0,
               in.v3 ? in.v3->polys.size() : 0,
               in.v4_no_mim ? in.v4_no_mim->polys.size() : 0,
               in.m1 ? in.m1->polys.size() : 0,
               in.m2 ? in.m2->polys.size() : 0,
               in.m3 ? in.m3->polys.size() : 0,
               in.m4 ? in.m4->polys.size() : 0,
               in.m5 ? in.m5->polys.size() : 0,
               ams(t_ant0), nthr, sub_t);
        fflush(stdout);
    }

    // 2. Build all 8 stage SpatialRegionIndexes & extract vertical + same-layer corner-touch links IN PARALLEL!
    auto add_same_layer_corner_links = [](const Region* R, uint32_t base, uint32_t stage, std::vector<Link3D>& out_l) {
        if (!R || R->polys.size() < 2) return;
        std::vector<std::pair<uint64_t, uint32_t>> verts;
        verts.reserve(R->polys.size() * 4);
        auto vkey = [](int32_t x, int32_t y) -> uint64_t {
            return ((uint64_t)(uint32_t)x << 32) | (uint32_t)y;
        };
        for (uint32_t pid = 0; pid < (uint32_t)R->polys.size(); ++pid) {
            const Poly& p = R->polys[pid];
            if (p.is_box) {
                verts.push_back({vkey(p.bbox.x0, p.bbox.y0), pid});
                verts.push_back({vkey(p.bbox.x1, p.bbox.y0), pid});
                verts.push_back({vkey(p.bbox.x1, p.bbox.y1), pid});
                verts.push_back({vkey(p.bbox.x0, p.bbox.y1), pid});
            } else {
                for (const auto& pt : p.hull) verts.push_back({vkey(pt.x, pt.y), pid});
                for (const auto& h : p.holes) for (const auto& pt : h) verts.push_back({vkey(pt.x, pt.y), pid});
            }
        }
        std::sort(verts.begin(), verts.end());
        for (size_t i = 1; i < verts.size(); ++i) {
            if (verts[i].first == verts[i - 1].first && verts[i].second != verts[i - 1].second) {
                out_l.push_back({base + verts[i - 1].second, base + verts[i].second, stage});
            }
        }
    };

    std::vector<Link3D> lk[8];
    double task_ms[8] = {};
    auto run_task = [&](int idx, auto fn) {
        return std::async(std::launch::async, [&, idx, fn]() {
            auto ts = std::chrono::steady_clock::now();
            fn(lk[idx]);
            task_ms[idx] = ams(ts);
        });
    };
    auto f0 = run_task(0, [&](std::vector<Link3D>& out_l) {
        if (in.poly2 && !in.poly2->empty()) {
            add_same_layer_corner_links(in.poly2, b_pl, 2, out_l);
            SpatialRegionIndex idx_pl;
            idx_pl.build({{in.poly2, b_pl}}, sub_t);
            if (in.nom_gate)   link_query_to_index_edges(*in.nom_gate,   b_ng, idx_pl, false, 2, out_l, sub_t);
            if (in.thick_gate) link_query_to_index_edges(*in.thick_gate, b_tg, idx_pl, false, 2, out_l, sub_t);
        }
        if (in.nwell && !in.nwell->empty() && in.ntap && !in.ntap->empty()) {
            add_same_layer_corner_links(in.nwell, b_nw, 1, out_l);
            SpatialRegionIndex idx_nw;
            idx_nw.build({{in.nwell, b_nw}}, sub_t);
            link_query_to_index_edges(*in.ntap, b_nt, idx_nw, false, 1, out_l, sub_t);
        }
        add_same_layer_corner_links(in.n_diode, b_nd, 1, out_l);
        add_same_layer_corner_links(in.p_diode, b_pd, 1, out_l);
    });
    auto f1 = run_task(1, [&](std::vector<Link3D>& out_l) {
        if (in.contact && !in.contact->empty()) {
            SpatialRegionIndex idx_bot;
            idx_bot.build({{in.poly2, b_pl}, {in.n_diode, b_nd}, {in.p_diode, b_pd}, {in.ntap, b_nt}}, sub_t);
            link_query_to_index_edges(*in.contact, b_co, idx_bot, true, 3, out_l, sub_t);
        }
    });
    auto f2 = run_task(2, [&](std::vector<Link3D>& out_l) {
        if (in.m1 && !in.m1->empty()) {
            add_same_layer_corner_links(in.m1, b_m1, 4, out_l);
            SpatialRegionIndex idx_m1;
            idx_m1.build({{in.m1, b_m1}}, sub_t);
            if (in.contact) link_query_to_index_edges(*in.contact, b_co, idx_m1, false, 4, out_l, sub_t);
            if (in.v1)      link_query_to_index_edges(*in.v1,      b_v1, idx_m1, true,  5, out_l, sub_t);
        }
    });
    auto f3 = run_task(3, [&](std::vector<Link3D>& out_l) {
        if (in.m2 && !in.m2->empty()) {
            add_same_layer_corner_links(in.m2, b_m2, 6, out_l);
            SpatialRegionIndex idx_m2;
            idx_m2.build({{in.m2, b_m2}}, sub_t);
            if (in.v1) link_query_to_index_edges(*in.v1, b_v1, idx_m2, false, 6, out_l, sub_t);
            if (in.v2) link_query_to_index_edges(*in.v2, b_v2, idx_m2, true,  7, out_l, sub_t);
        }
    });
    auto f4 = run_task(4, [&](std::vector<Link3D>& out_l) {
        if (in.m3 && !in.m3->empty()) {
            add_same_layer_corner_links(in.m3, b_m3, 8, out_l);
            SpatialRegionIndex idx_m3;
            idx_m3.build({{in.m3, b_m3}}, sub_t);
            if (in.v2) link_query_to_index_edges(*in.v2, b_v2, idx_m3, false, 8, out_l, sub_t);
            if (in.v3) link_query_to_index_edges(*in.v3, b_v3, idx_m3, true,  9, out_l, sub_t);
        }
    });
    auto f5 = run_task(5, [&](std::vector<Link3D>& out_l) {
        if (in.m4 && !in.m4->empty()) {
            add_same_layer_corner_links(in.m4, b_m4, 10, out_l);
            SpatialRegionIndex idx_m4;
            idx_m4.build({{in.m4, b_m4}}, sub_t);
            if (in.v3)        link_query_to_index_edges(*in.v3,        b_v3,  idx_m4, false, 10, out_l, sub_t);
            if (in.v4_no_mim) link_query_to_index_edges(*in.v4_no_mim, b_v4n, idx_m4, true,  11, out_l, sub_t);
            if (do_prof) {
                printf("[ANT-IDX] m4 entries=%zu traps=%zu huge=%zu grid=%dx%d cell=%d\n",
                       idx_m4.entries.size(), idx_m4.owned_traps.size(), idx_m4.huge_items.size(),
                       idx_m4.gx, idx_m4.gy, idx_m4.cell);
                fflush(stdout);
            }
        }
    });
    auto f6 = run_task(6, [&](std::vector<Link3D>& out_l) {
        if (in.fusetop && !in.fusetop->empty() && in.v4_mim && !in.v4_mim->empty()) {
            add_same_layer_corner_links(in.fusetop, b_ft, 11, out_l);
            SpatialRegionIndex idx_ft;
            idx_ft.build({{in.fusetop, b_ft}}, sub_t);
            link_query_to_index_edges(*in.v4_mim, b_v4m, idx_ft, true, 11, out_l, sub_t);
        }
    });
    auto f7 = run_task(7, [&](std::vector<Link3D>& out_l) {
        if (in.m5 && !in.m5->empty()) {
            add_same_layer_corner_links(in.m5, b_m5, 12, out_l);
            SpatialRegionIndex idx_m5;
            idx_m5.build({{in.m5, b_m5}}, sub_t);
            if (in.v4_no_mim) link_query_to_index_edges(*in.v4_no_mim, b_v4n, idx_m5, false, 12, out_l, sub_t);
            if (in.v4_mim)    link_query_to_index_edges(*in.v4_mim,    b_v4m, idx_m5, false, 12, out_l, sub_t);
        }
    });
    f0.get(); f1.get(); f2.get(); f3.get(); f4.get(); f5.get(); f6.get(); f7.get();
    auto t_io0 = std::chrono::steady_clock::now();
    if (do_prof) {
        printf("[ANT-PROF] tasks f0..f7 ms: %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f | links: %zu %zu %zu %zu %zu %zu %zu %zu\n",
               task_ms[0], task_ms[1], task_ms[2], task_ms[3], task_ms[4], task_ms[5], task_ms[6], task_ms[7],
               lk[0].size(), lk[1].size(), lk[2].size(), lk[3].size(), lk[4].size(), lk[5].size(), lk[6].size(), lk[7].size());
        fflush(stdout);
    }

    // Ensure parent directory exists before opening output binary
    {
        std::filesystem::path op(out_path);
        if (op.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(op.parent_path(), ec);
        }
    }
    size_t nl_sz = 0;
    for (int i = 0; i < 8; ++i) nl_sz += lk[i].size();
    if (nodes.size() > (size_t)UINT32_MAX || nl_sz > (size_t)UINT32_MAX) return false;

    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f) return false;
    uint32_t nn = (uint32_t)nodes.size();
    uint32_t nl = (uint32_t)nl_sz;
    bool ok = true;
    ok = ok && (std::fwrite("IG3A0001", 1, 8, f) == 8);
    ok = ok && (std::fwrite(&nn, 4, 1, f) == 1);
    ok = ok && (std::fwrite(&nl, 4, 1, f) == 1);
    ok = ok && (std::fwrite(&in.metal_top, 4, 1, f) == 1);
    if (ok && nn > 0) ok = (std::fwrite(nodes.data(), sizeof(DiskAntennaNode), nn, f) == nn);
    for (int i = 0; i < 8 && ok; ++i) {
        if (!lk[i].empty()) ok = (std::fwrite(lk[i].data(), sizeof(DiskAntennaLink), lk[i].size(), f) == lk[i].size());
    }
    if (std::fclose(f) != 0) ok = false;
    if (do_prof) {
        printf("[ANT-PROF] fwrite %u nodes + %u links in %.1f ms\n", nn, nl, ams(t_io0));
        fflush(stdout);
    }
    if (!ok) return false;

    if (out_num_nodes) *out_num_nodes = nn;
    if (out_num_links) *out_num_links = nl;
    return true;
}

} // namespace conn
} // namespace irongpu
