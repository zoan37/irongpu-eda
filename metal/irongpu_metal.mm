// ============================================================================
// IronGPU-EDA (Apple Silicon Metal Backend) — Native Metal 3 & Metal 4 Engine
//
// Runs natively on Apple M1 / M2 / M3 / M4 / M5 with Unified Memory
// (MTLResourceStorageModeShared — ZERO PCIe copy overhead!).
//
// Build on macOS:
//   make BACKEND=metal
//   (or: clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation
//        metal/irongpu_metal.mm -o build/irongpu_metal)
//
// Subcommands (algorithmic parity with hardened AMD ROCm/HIP & NVIDIA CUDA):
//   irongpu_metal gds     <chip_top.gds>            # Zero-dep raw GDSII auditor
//   irongpu_metal drc     <edges_dir>               # 10-layer Euclidean Polygon DRC v2
//   irongpu_metal viadrc  <vias_dir>                # 5-layer Contact + Via1-4 DRC
//   irongpu_metal enclose <vias_dir> <edges_dir>    # 9-rule 3D Via-in-Metal + Containment
//   irongpu_metal antenna <antenna_v2.bin>          # Diode-clamped ANT.16 verifier
//   irongpu_metal lvs     <lvs.bin>                 # 16-round WL LVS pre-check
// ============================================================================
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <climits>
#include <algorithm>
#include <chrono>
#include <functional>
#include "irongpu_gf180_extract.h"

static inline int32_t host_floor_div(int64_t a, int64_t b) {
    int64_t q = a / b, r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return (int32_t)q;
}

static const char* METAL_SHADERS = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Edge {
    int x0, y0, x1, y1;
    uint poly_id;
    ushort dir;
    ushort flags;
};

struct ViaBox {
    int x0, y0, x1, y1;
};

struct AntNet {
    float len_m[5];
    float gate_area;
    float diff_area;
    uint flags;
};

struct PolyMeta {
    uint pt_off;
    ushort n_pts;
    ushort layer;
    ushort dtype;
    ushort flags;
};

struct Pt2i {
    int x, y;
};

inline int m_floor_div(long a, long b) {
    long q = a / b;
    long r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return (int)q;
}

inline ulong splitmix64(ulong x) {
    x += 0x9e3779b97f4a7c15UL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9UL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebUL;
    return x ^ (x >> 31);
}

inline float pt_seg_closest_f(float px, float py, float x0, float y0, float x1, float y1, thread float& cx, thread float& cy) {
    float vx = x1 - x0, vy = y1 - y0;
    float len2 = vx * vx + vy * vy;
    float t = (len2 > 0.0f) ? clamp(((px - x0) * vx + (py - y0) * vy) / len2, 0.0f, 1.0f) : 0.0f;
    cx = x0 + t * vx; cy = y0 + t * vy;
    float dx = px - cx, dy = py - cy;
    return dx * dx + dy * dy;
}

inline float pt_seg_dist2_f(float px, float py, float x0, float y0, float x1, float y1) {
    float cx, cy;
    return pt_seg_closest_f(px, py, x0, y0, x1, y1, cx, cy);
}

inline float seg_seg_closest_local(Edge a, Edge b, thread float& pax, thread float& pay, thread float& pbx, thread float& pby) {
    float ax0 = 0.0f, ay0 = 0.0f;
    float ax1 = (float)((long)a.x1 - a.x0), ay1 = (float)((long)a.y1 - a.y0);
    float bx0 = (float)((long)b.x0 - a.x0), by0 = (float)((long)b.y0 - a.y0);
    float bx1 = (float)((long)b.x1 - a.x0), by1 = (float)((long)b.y1 - a.y0);
    float o1 = ax1 * by0 - ay1 * bx0;
    float o2 = ax1 * by1 - ay1 * bx1;
    float o3 = (bx1 - bx0) * (ay0 - by0) - (by1 - by0) * (ax0 - bx0);
    float o4 = (bx1 - bx0) * (ay1 - by0) - (by1 - by0) * (ax1 - bx0);
    if (((o1 > 0.0f && o2 < 0.0f) || (o1 < 0.0f && o2 > 0.0f)) &&
        ((o3 > 0.0f && o4 < 0.0f) || (o3 < 0.0f && o4 > 0.0f))) { pax = pbx = 0.0f; pay = pby = 0.0f; return 0.0f; }
    // Generalized arbitrary-angle parallel-overlap midpoint (0°, 90°, ±45°)
    float dbx = bx1 - bx0, dby = by1 - by0;
    float la2 = ax1 * ax1 + ay1 * ay1, lb2 = dbx * dbx + dby * dby;
    if (la2 > 0.0f && lb2 > 0.0f) {
        float cross = ax1 * dby - ay1 * dbx;
        if (cross * cross <= 1e-10f * la2 * lb2) {
            float tb0 = (bx0 * ax1 + by0 * ay1) / la2;
            float tb1 = (bx1 * ax1 + by1 * ay1) / la2;
            float ov0 = max(0.0f, min(tb0, tb1));
            float ov1 = min(1.0f, max(tb0, tb1));
            if (ov1 > ov0 + 1e-6f) {
                float tm = 0.5f * (ov0 + ov1);
                pax = tm * ax1; pay = tm * ay1;
                return pt_seg_closest_f(pax, pay, bx0, by0, bx1, by1, pbx, pby);
            }
        }
    }
    float cx, cy;
    float best = pt_seg_closest_f(ax0, ay0, bx0, by0, bx1, by1, cx, cy);
    pax = ax0; pay = ay0; pbx = cx; pby = cy;
    float d1 = pt_seg_closest_f(ax1, ay1, bx0, by0, bx1, by1, cx, cy);
    if (d1 < best) { best = d1; pax = ax1; pay = ay1; pbx = cx; pby = cy; }
    float d2 = pt_seg_closest_f(bx0, by0, ax0, ay0, ax1, ay1, cx, cy);
    if (d2 < best) { best = d2; pax = cx; pay = cy; pbx = bx0; pby = by0; }
    float d3 = pt_seg_closest_f(bx1, by1, ax0, ay0, ax1, ay1, cx, cy);
    if (d3 < best) { best = d3; pax = cx; pay = cy; pbx = bx1; pby = by1; }
    return best;
}

inline float seg_seg_dist2_local(Edge a, Edge b) {
    float pax, pay, pbx, pby;
    return seg_seg_closest_local(a, b, pax, pay, pbx, pby);
}

inline bool m_segs_intersect_local(float ax0, float ay0, float ax1, float ay1, float bx0, float by0, float bx1, float by1) {
    float o1 = (ax1 - ax0) * (by0 - ay0) - (ay1 - ay0) * (bx0 - ax0);
    float o2 = (ax1 - ax0) * (by1 - ay0) - (ay1 - ay0) * (bx1 - ax0);
    float o3 = (bx1 - bx0) * (ay0 - by0) - (by1 - by0) * (ax0 - bx0);
    float o4 = (bx1 - bx0) * (ay1 - by0) - (by1 - by0) * (ax1 - bx0);
    return (((o1 > 0.0f && o2 < 0.0f) || (o1 < 0.0f && o2 > 0.0f)) &&
            ((o3 > 0.0f && o4 < 0.0f) || (o3 < 0.0f && o4 > 0.0f)));
}

inline float m_seg_seg_d2_f(float ax0, float ay0, float ax1, float ay1, float bx0, float by0, float bx1, float by1) {
    if (m_segs_intersect_local(ax0, ay0, ax1, ay1, bx0, by0, bx1, by1)) return 0.0f;
    float d0 = pt_seg_dist2_f(ax0, ay0, bx0, by0, bx1, by1);
    float d1 = pt_seg_dist2_f(ax1, ay1, bx0, by0, bx1, by1);
    float d2 = pt_seg_dist2_f(bx0, by0, ax0, ay0, ax1, ay1);
    float d3 = pt_seg_dist2_f(bx1, by1, ax0, ay0, ax1, ay1);
    return min(min(d0, d1), min(d2, d3));
}

inline float m_seg_to_box_d2(Edge ed, ViaBox v) {
    float x0 = (float)((long)ed.x0 - v.x0), y0 = (float)((long)ed.y0 - v.y0);
    float x1 = (float)((long)ed.x1 - v.x0), y1 = (float)((long)ed.y1 - v.y0);
    float vw = (float)((long)v.x1 - v.x0), vh = (float)((long)v.y1 - v.y0);
    float d0 = m_seg_seg_d2_f(x0, y0, x1, y1, 0, 0, vw, 0);
    float d1 = m_seg_seg_d2_f(x0, y0, x1, y1, vw, 0, vw, vh);
    float d2 = m_seg_seg_d2_f(x0, y0, x1, y1, vw, vh, 0, vh);
    float d3 = m_seg_seg_d2_f(x0, y0, x1, y1, 0, vh, 0, 0);
    return min(min(d0, d1), min(d2, d3));
}

inline bool m_edge_hits_box(Edge ed, ViaBox v) {
    long ex0 = min(ed.x0, ed.x1), ex1 = max(ed.x0, ed.x1);
    long ey0 = min(ed.y0, ed.y1), ey1 = max(ed.y0, ed.y1);
    if (ex1 <= (long)v.x0 || ex0 >= (long)v.x1 || ey1 <= (long)v.y0 || ey0 >= (long)v.y1) return false;
    if (((long)ed.x0 > v.x0 && (long)ed.x0 < v.x1 && (long)ed.y0 > v.y0 && (long)ed.y0 < v.y1) ||
        ((long)ed.x1 > v.x0 && (long)ed.x1 < v.x1 && (long)ed.y1 > v.y0 && (long)ed.y1 < v.y1)) return true;
    float x0 = (float)((long)ed.x0 - v.x0), y0 = (float)((long)ed.y0 - v.y0);
    float x1 = (float)((long)ed.x1 - v.x0), y1 = (float)((long)ed.y1 - v.y0);
    float vw = (float)((long)v.x1 - v.x0), vh = (float)((long)v.y1 - v.y0);
    return m_segs_intersect_local(x0, y0, x1, y1, 0, 0, vw, 0) ||
           m_segs_intersect_local(x0, y0, x1, y1, vw, 0, vw, vh) ||
           m_segs_intersect_local(x0, y0, x1, y1, vw, vh, 0, vh) ||
           m_segs_intersect_local(x0, y0, x1, y1, 0, vh, 0, 0);
}

// --- [1] 16-Round Weisfeiler-Lehman Graph LVS (Matches irongpu_lvs.hip!) ---
kernel void wl_round_kernel(
    device const ulong* cur_c [[buffer(0)]],
    device const uint*  off   [[buffer(1)]],
    device const uint*  nbr   [[buffer(2)]],
    device const ulong* elbl  [[buffer(3)]],
    device ulong*       nxt_c [[buffer(4)]],
    constant uint&      nv    [[buffer(5)]],
    uint u [[thread_position_in_grid]]
) {
    if (u >= nv) return;
    uint a = off[u], b = off[u + 1];
    ulong s1 = 0UL, s2 = 0UL;
    for (uint e = a; e < b; ++e) {
        ulong cv = cur_c[nbr[e]];
        ulong lb = elbl[e];
        s1 += splitmix64(cv ^ lb);
        s2 += splitmix64((cv * 0xd6e8feb86659fd93UL) ^ lb);
    }
    nxt_c[u] = splitmix64(cur_c[u] ^ splitmix64(s1) ^ (s2 * 0xa0761d6478bd642fUL) ^ (ulong)(b - a));
}

// --- [2] 10-Layer FEOL+BEOL Euclidean Polygon-Edge DRC v2 ---
struct DrcParams {
    uint n_edges;
    int gx, gy, ox, oy, cell_nm, min_w, min_s;
};

inline bool m_pt_in_poly_drc(float px_rel, float py_rel, long ref_x, long ref_y, uint target_poly,
                             device const Edge* edges, device const uint* cell_off, device const uint* cell_edges,
                             constant DrcParams& P) {
    long dy_i = (long)floor(py_rel);
    long dx_i = (long)floor(px_rel);
    long ref_y2 = ref_y + dy_i, ref_x2 = ref_x + dx_i;
    float py_f = (py_rel - (float)dy_i) + 1.13e-3f;
    float px_f = (px_rel - (float)dx_i);
    long py_floor = ref_y2 + (long)floor(py_f);
    long px_floor = ref_x2;
    int cy_mid = m_floor_div(py_floor - P.oy, P.cell_nm);
    int cx_start = m_floor_div(px_floor - P.ox, P.cell_nm);
    if (cy_mid < 0 || cy_mid >= P.gy || cx_start >= P.gx) return false;
    if (cx_start < 0) cx_start = 0;
    bool found = false, best_up = false;
    float best_dx = 1e30f;
    for (int cx = cx_start; cx < P.gx; ++cx) {
        uint cid = (uint)(cy_mid * P.gx + cx);
        uint s = cell_off[cid], e = cell_off[cid + 1];
        for (uint k = s; k < e; ++k) {
            Edge ed = edges[cell_edges[k]];
            if (ed.poly_id != target_poly || ed.y0 == ed.y1) continue;
            float ey0 = (float)((long)ed.y0 - ref_y2), ey1 = (float)((long)ed.y1 - ref_y2);
            float ey_lo = min(ey0, ey1), ey_hi = max(ey0, ey1);
            if (py_f < ey_lo || py_f >= ey_hi) continue;
            float ex0 = (float)((long)ed.x0 - ref_x2), ex1 = (float)((long)ed.x1 - ref_x2);
            float x_hit = (ed.x0 == ed.x1) ? ex0 : (ex0 + (py_f - ey0) * (ex1 - ex0) / (ey1 - ey0));
            float dx_hit = x_hit - px_f;
            if (dx_hit > 0.0f && dx_hit < best_dx) {
                best_dx = dx_hit; best_up = (ed.y1 > ed.y0); found = true;
            }
        }
        float cell_right_dx = (float)((long)P.ox + (long)(cx + 1) * (long)P.cell_nm - ref_x) - px_rel;
        if (found && best_dx <= cell_right_dx) break;
    }
    return (found && best_up);
}

kernel void drc_v2_kernel(
    device const Edge* edges      [[buffer(0)]],
    device const uint* cell_off   [[buffer(1)]],
    device const uint* cell_edges [[buffer(2)]],
    constant DrcParams& P         [[buffer(3)]],
    device atomic_uint* out_w     [[buffer(4)]],
    device atomic_uint* out_s     [[buffer(5)]],
    device atomic_uint* out_plo   [[buffer(6)]],
    device atomic_uint* out_phi   [[buffer(7)]],
    uint ei [[thread_position_in_grid]]
) {
    if (ei >= P.n_edges) return;
    Edge a = edges[ei];
    long ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    long ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    long rad = max(P.min_w, P.min_s);

    int cx0 = max(0, m_floor_div(ax0 - rad - P.ox, P.cell_nm));
    int cx1 = min(P.gx - 1, m_floor_div(ax1 + rad - P.ox, P.cell_nm));
    int cy0 = max(0, m_floor_div(ay0 - rad - P.oy, P.cell_nm));
    int cy1 = min(P.gy - 1, m_floor_div(ay1 + rad - P.oy, P.cell_nm));

    long min_s2 = (long)P.min_s * (long)P.min_s;
    long min_w2 = (long)P.min_w * (long)P.min_w;
    bool hit_w = false, hit_s = false;
    uint pairs = 0;

    for (int cy = cy0; cy <= cy1; ++cy) {
        for (int cx = cx0; cx <= cx1; ++cx) {
            uint cid = (uint)(cy * P.gx + cx);
            uint s = cell_off[cid], e = cell_off[cid + 1];
            for (uint k = s; k < e; ++k) {
                uint ej = cell_edges[k];
                if (ej == ei) continue;
                Edge b = edges[ej];

                if (a.poly_id != b.poly_id) {
                    if (ej < ei) continue;
                    pairs++;
                    long bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                    long by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                    long bdx = max(0L, max(ax0 - bx1, bx0 - ax1));
                    long bdy = max(0L, max(ay0 - by1, by0 - ay1));
                    if (bdx * bdx + bdy * bdy >= min_s2) continue;
                    if (a.dir <= 3 && b.dir <= 3) {
                        hit_s = true;
                    } else {
                        if (seg_seg_dist2_local(a, b) < (float)min_s2) hit_s = true;
                    }
                } else {
                    if (ej <= ei) continue;
                    // Bowtie / corner-touching self-pinch detection
                    bool bowtie = (a.x0 == b.x0 && a.y0 == b.y0) || (a.x1 == b.x1 && a.y1 == b.y1);
                    if (bowtie) { hit_s = true; continue; }
                    bool consecutive = (a.x1 == b.x0 && a.y1 == b.y0) || (b.x1 == a.x0 && b.y1 == a.y0);
                    bool consec_ab = (a.x1 == b.x0 && a.y1 == b.y0);
                    bool consec_ba = (b.x1 == a.x0 && b.y1 == a.y0);
                    if (consec_ab || consec_ba) {
                        float ux = consec_ab ? (float)((long)a.x1 - a.x0) : (float)((long)b.x1 - b.x0);
                        float uy = consec_ab ? (float)((long)a.y1 - a.y0) : (float)((long)b.y1 - b.y0);
                        float wx = consec_ab ? (float)((long)b.x1 - b.x0) : (float)((long)a.x1 - a.x0);
                        float wy = consec_ab ? (float)((long)b.y1 - b.y0) : (float)((long)a.y1 - a.y0);
                        if ((-ux) * wx + (-uy) * wy > 0.0f) {
                            float cr = ux * wy - uy * wx;
                            if (cr > 0.0f) hit_w = true;
                            else if (cr < 0.0f) hit_s = true;
                        }
                        continue;
                    }
                    pairs++;
                    long bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                    long by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                    long bdx = max(0L, max(ax0 - bx1, bx0 - ax1));
                    long bdy = max(0L, max(ay0 - by1, by0 - ay1));
                    long max_r2 = max(min_w2, min_s2);
                    if (bdx * bdx + bdy * bdy >= max_r2) continue;
                    float pax, pay, pbx, pby;
                    float d2 = seg_seg_closest_local(a, b, pax, pay, pbx, pby);
                    if (d2 <= 0.0f || d2 >= (float)max_r2) continue;
                    float nax = -(float)((long)a.y1 - a.y0), nay = (float)((long)a.x1 - a.x0);
                    float nbx = -(float)((long)b.y1 - b.y0), nby = (float)((long)b.x1 - b.x0);
                    float vx = pbx - pax, vy = pby - pay;
                    float sa = vx * nax + vy * nay;
                    float sb = (-vx) * nbx + (-vy) * nby;
                    if (sa > 0.0f && sb > 0.0f && d2 < (float)min_w2) {
                        float dl = sqrt(d2), px_o = (-vy / dl) * 0.05f, py_o = (vx / dl) * 0.05f;
                        float mx = 0.5f * (pax + pbx), my = 0.5f * (pay + pby);
                        long mxi = (long)floor(mx), myi = (long)floor(my);
                        float mxf = mx - (float)mxi, myf = my - (float)myi;
                        if (m_pt_in_poly_drc(mxf + px_o, myf + py_o, (long)a.x0 + mxi, (long)a.y0 + myi,
                                             a.poly_id, edges, cell_off, cell_edges, P) &&
                            m_pt_in_poly_drc(mxf - px_o, myf - py_o, (long)a.x0 + mxi, (long)a.y0 + myi,
                                             a.poly_id, edges, cell_off, cell_edges, P))
                            hit_w = true;
                    } else if (sa < 0.0f && sb < 0.0f && d2 < (float)min_s2) {
                        float dl = sqrt(d2), px_o = (-vy / dl) * 0.05f, py_o = (vx / dl) * 0.05f;
                        float mx = 0.5f * (pax + pbx), my = 0.5f * (pay + pby);
                        long mxi = (long)floor(mx), myi = (long)floor(my);
                        float mxf = mx - (float)mxi, myf = my - (float)myi;
                        if (!m_pt_in_poly_drc(mxf + px_o, myf + py_o, (long)a.x0 + mxi, (long)a.y0 + myi,
                                              a.poly_id, edges, cell_off, cell_edges, P) &&
                            !m_pt_in_poly_drc(mxf - px_o, myf - py_o, (long)a.x0 + mxi, (long)a.y0 + myi,
                                              a.poly_id, edges, cell_off, cell_edges, P))
                            hit_s = true;
                    }
                }
            }
        }
    }
    if (hit_w) atomic_fetch_add_explicit(out_w, 1u, memory_order_relaxed);
    if (hit_s) atomic_fetch_add_explicit(out_s, 1u, memory_order_relaxed);
    if (pairs) {
        uint prev = atomic_fetch_add_explicit(out_plo, pairs, memory_order_relaxed);
        if (prev + pairs < prev) atomic_fetch_add_explicit(out_phi, 1u, memory_order_relaxed);
    }
}

// --- [3] Order-Independent Contact & Via1-4 Size + Spacing DRC ---
struct ViaParams {
    uint n_vias;
    int gx, gy, ox, oy, cell_nm, exact_nm, min_s_nm, max_w, max_h;
};

kernel void viadrc_kernel(
    device const ViaBox* vias     [[buffer(0)]],
    device const uint* cell_off   [[buffer(1)]],
    device const uint* cell_idx   [[buffer(2)]],
    constant ViaParams& P         [[buffer(3)]],
    device atomic_uint* out_sz    [[buffer(4)]],
    device atomic_uint* out_sp    [[buffer(5)]],
    device atomic_uint* out_plo   [[buffer(6)]],
    device atomic_uint* out_phi   [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= P.n_vias) return;
    ViaBox a = vias[i];
    long w = (long)a.x1 - a.x0, h = (long)a.y1 - a.y0;
    if (w != P.exact_nm || h != P.exact_nm) atomic_fetch_add_explicit(out_sz, 1u, memory_order_relaxed);

    int cx0 = max(0, m_floor_div((long)a.x0 - P.min_s_nm - P.max_w - P.ox, P.cell_nm));
    int cx1 = min(P.gx - 1, m_floor_div((long)a.x1 + P.min_s_nm - P.ox, P.cell_nm));
    int cy0 = max(0, m_floor_div((long)a.y0 - P.min_s_nm - P.max_h - P.oy, P.cell_nm));
    int cy1 = min(P.gy - 1, m_floor_div((long)a.y1 + P.min_s_nm - P.oy, P.cell_nm));
    long min_s2 = (long)P.min_s_nm * (long)P.min_s_nm;
    uint sp = 0, pairs = 0;

    for (int cy = cy0; cy <= cy1; ++cy) {
        for (int cx = cx0; cx <= cx1; ++cx) {
            uint cid = (uint)(cy * P.gx + cx);
            uint s = cell_off[cid], e = cell_off[cid + 1];
            for (uint k = s; k < e; ++k) {
                uint j = cell_idx[k];
                if (j <= i) continue;
                ViaBox b = vias[j];
                pairs++;
                long dx = max(0L, max((long)a.x0 - b.x1, (long)b.x0 - a.x1));
                long dy = max(0L, max((long)a.y0 - b.y1, (long)b.y0 - a.y1));
                if (dx * dx + dy * dy < min_s2) sp++;
            }
        }
    }
    if (sp) atomic_fetch_add_explicit(out_sp, sp, memory_order_relaxed);
    if (pairs) {
        uint prev = atomic_fetch_add_explicit(out_plo, pairs, memory_order_relaxed);
        if (prev + pairs < prev) atomic_fetch_add_explicit(out_phi, 1u, memory_order_relaxed);
    }
}

// --- [4] 9-Rule 3D Via-in-Metal Enclosure + Exact Containment Proof ---
struct EncParams {
    uint n_vias;
    int gx, gy, ox, oy, cell_nm, min_enc, eol_enc;
};

inline bool m_pt_in_region(long px4, long py_i,
                           device const Edge* edges, device const uint* cell_off, device const uint* cell_edges,
                           constant EncParams& P, thread uint& checks) {
    // px4 = 4 * px (quarter-nm exact integer coordinate!)
    int cy_mid = m_floor_div(py_i - P.oy, P.cell_nm);
    int cx_start = m_floor_div((px4 >> 2) - P.ox, P.cell_nm);
    if (cy_mid < 0 || cy_mid >= P.gy || cx_start >= P.gx) return false;
    if (cx_start < 0) cx_start = 0;
    bool found = false, best_up = false;
    float best_dx = 1e30f;
    for (int cx = cx_start; cx < P.gx; ++cx) {
        uint cid = (uint)(cy_mid * P.gx + cx);
        uint s = cell_off[cid], e = cell_off[cid + 1];
        for (uint k = s; k < e; ++k) {
            Edge ed = edges[cell_edges[k]];
            if (ed.y0 == ed.y1) continue;
            long ey_lo = min(ed.y0, ed.y1), ey_hi = max(ed.y0, ed.y1);
            if (py_i < ey_lo || py_i >= ey_hi) continue;
            checks++;
            float dx_hit;
            if (ed.x0 == ed.x1) {
                dx_hit = 0.25f * (float)(4L * (long)ed.x0 - px4);
            } else {
                float t = ((float)(py_i - ed.y0) + 0.5f) / (float)((long)ed.y1 - ed.y0);
                float x_rel = (float)((long)ed.x0 - (px4 >> 2)) + t * (float)((long)ed.x1 - ed.x0);
                dx_hit = x_rel - 0.25f * (float)(px4 & 3L);
            }
            if (dx_hit > 0.0f && dx_hit < best_dx) {
                best_dx = dx_hit; best_up = (ed.y1 > ed.y0); found = true;
            }
        }
        float cell_right_dx = 0.25f * (float)(4L * ((long)P.ox + (long)(cx + 1) * (long)P.cell_nm) - px4);
        if (found && best_dx <= cell_right_dx) break;
    }
    return (found && best_up);
}

kernel void enclose_kernel(
    device const ViaBox* vias     [[buffer(0)]],
    device const Edge* edges      [[buffer(1)]],
    device const uint* cell_off   [[buffer(2)]],
    device const uint* cell_edges [[buffer(3)]],
    constant EncParams& P         [[buffer(4)]],
    device atomic_uint* out_vios  [[buffer(5)]],
    device atomic_uint* out_plo   [[buffer(6)]],
    device atomic_uint* out_phi   [[buffer(7)]],
    uint vi [[thread_position_in_grid]]
) {
    if (vi >= P.n_vias) return;
    ViaBox v = vias[vi];
    uint checks = 0;

    // Phase 1: Exact 5-point containment (center + ALL 4 corners inset 0.25nm!)
    long mx4 = 2L * ((long)v.x0 + (long)v.x1);
    long my_i = ((long)v.y0 + (long)v.y1) / 2;
    bool inside_metal =
        m_pt_in_region(mx4, my_i, edges, cell_off, cell_edges, P, checks) &&
        m_pt_in_region(4L * (long)v.x0 + 1L, (long)v.y0,     edges, cell_off, cell_edges, P, checks) &&
        m_pt_in_region(4L * (long)v.x1 - 1L, (long)v.y0,     edges, cell_off, cell_edges, P, checks) &&
        m_pt_in_region(4L * (long)v.x0 + 1L, (long)v.y1 - 1, edges, cell_off, cell_edges, P, checks) &&
        m_pt_in_region(4L * (long)v.x1 - 1L, (long)v.y1 - 1, edges, cell_off, cell_edges, P, checks);

    if (!inside_metal) {
        atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed);
        if (checks) {
            uint prev = atomic_fetch_add_explicit(out_plo, checks, memory_order_relaxed);
            if (prev + checks < prev) atomic_fetch_add_explicit(out_phi, 1u, memory_order_relaxed);
        }
        return;
    }

    // Phase 2: Exact local boundary clearance & conditional GF180MCU EOL
    long rad = max(100L, (long)max(P.min_enc, P.eol_enc));
    int cx0 = max(0, m_floor_div((long)v.x0 - rad - P.ox, P.cell_nm));
    int cx1 = min(P.gx - 1, m_floor_div((long)v.x1 + rad - P.ox, P.cell_nm));
    int cy0 = max(0, m_floor_div((long)v.y0 - rad - P.oy, P.cell_nm));
    int cy1 = min(P.gy - 1, m_floor_div((long)v.y1 + rad - P.oy, P.cell_nm));

    bool violated = false;
    int enc_b = 1000000, enc_t = 1000000, enc_l = 1000000, enc_r = 1000000;
    float min_enc2 = (float)((long)P.min_enc * (long)P.min_enc);

    for (int cy = cy0; cy <= cy1; ++cy) {
        for (int cx = cx0; cx <= cx1; ++cx) {
            uint cid = (uint)(cy * P.gx + cx);
            uint s = cell_off[cid], e = cell_off[cid + 1];
            for (uint k = s; k < e; ++k) {
                Edge ed = edges[cell_edges[k]];
                checks++;
                if (m_edge_hits_box(ed, v)) { violated = true; continue; }
                if (ed.dir == 0 || ed.dir == 2) {
                    long ex0 = min(ed.x0, ed.x1), ex1 = max(ed.x0, ed.x1);
                    if (min((long)v.x1, ex1) > max((long)v.x0, ex0)) {
                        if (ed.y0 > v.y0 && ed.y0 < v.y1) violated = true;
                        else if (ed.dir == 0 && ed.y0 <= v.y0) enc_b = min(enc_b, (int)((long)v.y0 - ed.y0));
                        else if (ed.dir == 2 && ed.y0 >= v.y1) enc_t = min(enc_t, (int)((long)ed.y0 - v.y1));
                        else if (ed.dir == 2 && ed.y0 <= v.y0 && ((long)v.y0 - ed.y0) < P.min_enc) violated = true;
                        else if (ed.dir == 0 && ed.y0 >= v.y1 && ((long)ed.y0 - v.y1) < P.min_enc) violated = true;
                    } else if (P.min_enc > 0) {
                        long dx = max(0L, max((long)v.x0 - ex1, ex0 - v.x1));
                        long dy = max(0L, max((long)v.y0 - ed.y0, (long)ed.y0 - v.y1));
                        if ((float)(dx * dx + dy * dy) < min_enc2) violated = true;
                    }
                } else if (ed.dir == 1 || ed.dir == 3) {
                    long ey0 = min(ed.y0, ed.y1), ey1 = max(ed.y0, ed.y1);
                    if (min((long)v.y1, ey1) > max((long)v.y0, ey0)) {
                        if (ed.x0 > v.x0 && ed.x0 < v.x1) violated = true;
                        else if (ed.dir == 3 && ed.x0 <= v.x0) enc_l = min(enc_l, (int)((long)v.x0 - ed.x0));
                        else if (ed.dir == 1 && ed.x0 >= v.x1) enc_r = min(enc_r, (int)((long)ed.x0 - v.x1));
                        else if (ed.dir == 1 && ed.x0 <= v.x0 && ((long)v.x0 - ed.x0) < P.min_enc) violated = true;
                        else if (ed.dir == 3 && ed.x0 >= v.x1 && ((long)ed.x0 - v.x1) < P.min_enc) violated = true;
                    } else if (P.min_enc > 0) {
                        long dx = max(0L, max((long)v.x0 - ed.x0, (long)ed.x0 - v.x1));
                        long dy = max(0L, max((long)v.y0 - ey1, ey0 - v.y1));
                        if ((float)(dx * dx + dy * dy) < min_enc2) violated = true;
                    }
                } else if (P.min_enc > 0) {
                    if (m_seg_to_box_d2(ed, v) < min_enc2) violated = true;
                }
            }
        }
    }
    if (enc_b < P.min_enc || enc_t < P.min_enc || enc_l < P.min_enc || enc_r < P.min_enc) violated = true;
    if (!violated && P.eol_enc > P.min_enc) {
        bool all_wide = (enc_b >= 40 && enc_t >= 40 && enc_l >= 40 && enc_r >= 40);
        if (!all_wide && !((enc_l >= P.eol_enc && enc_r >= P.eol_enc) || (enc_b >= P.eol_enc && enc_t >= P.eol_enc)))
            violated = true;
    }
    if (violated) atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed);
    if (checks) {
        uint prev = atomic_fetch_add_explicit(out_plo, checks, memory_order_relaxed);
        if (prev + checks < prev) atomic_fetch_add_explicit(out_phi, 1u, memory_order_relaxed);
    }
}

// --- [5] Diode-Clamped 3D Plasma Antenna ANT.16 ---
kernel void antenna_v2_kernel(
    device const AntNet* nets    [[buffer(0)]],
    constant uint& n_nets        [[buffer(1)]],
    device atomic_uint* out_vios [[buffer(2)]],
    device atomic_uint* out_maxr [[buffer(3)]], // IEEE-754 non-negative float bits
    uint i [[thread_position_in_grid]]
) {
    if (i >= n_nets) return;
    AntNet a = nets[i];
    if (a.gate_area <= 1e-6f) return;
    const float thick[5] = {0.54f, 0.54f, 0.54f, 0.54f, 1.19f};
    float cum_sw = 0.0f;
    for (int l = 0; l < 5; ++l) {
        if (a.len_m[l] <= 0.0f) continue;
        cum_sw += 2.0f * thick[l] * a.len_m[l];
        float eff = cum_sw / a.gate_area;
        if (!(eff >= 0.0f) || isinf(eff)) continue;
        atomic_fetch_max_explicit(&out_maxr[l], as_type<uint>(eff), memory_order_relaxed);
        float k_d = (l == 4) ? 5500.0f : 2200.0f;
        float lim = (a.diff_area > 0.0f) ? (400.0f + k_d * a.diff_area) : 400.0f;
        if (eff > lim) atomic_fetch_add_explicit(&out_vios[l], 1u, memory_order_relaxed);
    }
}

// --- [6] Raw GDSII Zero-Area / Off-Grid / Acute / Cut-Shape Auditor ---
struct GdsParams {
    uint n_polys;
    uint _pad;
    long dbu_pm;
};

kernel void gds_audit_kernel(
    device const PolyMeta* polys [[buffer(0)]],
    device const Pt2i* pts       [[buffer(1)]],
    constant GdsParams& P        [[buffer(2)]],
    device atomic_uint* out_cnt  [[buffer(3)]], // [0]=za, [1]=og, [2]=ac, [3]=bv
    uint pi [[thread_position_in_grid]]
) {
    if (pi >= P.n_polys) return;
    PolyMeta pm = polys[pi];
    uint off = pm.pt_off, n = pm.n_pts;
    if (n < 4) { atomic_fetch_add_explicit(&out_cnt[0], 1u, memory_order_relaxed); return; }
    uint m = (pts[off].x == pts[off + n - 1].x && pts[off].y == pts[off + n - 1].y) ? (n - 1) : n;
    if (m < 3) { atomic_fetch_add_explicit(&out_cnt[0], 1u, memory_order_relaxed); return; }

    long ox = pts[off].x, oy = pts[off].y;
    long area2 = 0;
    long minx = ox, maxx = ox, miny = oy, maxy = oy;
    bool offgrid = false, acute = false;
    bool is_mask = false;
    switch (pm.dtype) {
        case 0:
            switch (pm.layer) {
                case 0: case 5: case 12: case 21: case 22: case 24: case 30: case 31: case 32: case 33:
                case 34: case 35: case 36: case 37: case 38: case 40: case 41: case 42: case 46: case 49:
                case 55: case 62: case 63: case 75: case 81: case 178: case 183: case 184: case 185:
                case 204: case 210: case 220: case 226: case 227: case 241:
                    is_mask = true; break;
                default: break;
            } break;
        case 1:  is_mask = (pm.layer == 96 || pm.layer == 112); break;
        case 3:  is_mask = (pm.layer == 34 || pm.layer == 36 || pm.layer == 42 || pm.layer == 46 || pm.layer == 81); break;
        case 4:  is_mask = (pm.layer == 22 || pm.layer == 30 || pm.layer == 34 || pm.layer == 36 || pm.layer == 42 || pm.layer == 46 || pm.layer == 81); break;
        case 5:
            switch (pm.layer) {
                case 24: case 34: case 36: case 42: case 46: case 80: case 81:
                case 100: case 108: case 110: case 111: case 115: case 116: case 117:
                case 118: case 119: case 122: case 123: case 124: case 125: case 127:
                case 137: case 151: case 152: case 166: case 167: case 173:
                    is_mask = true; break;
                default: break;
            } break;
        case 7:  case 8: is_mask = (pm.layer == 100); break;
        case 10: is_mask = (pm.layer == 22 || pm.layer == 30 || pm.layer == 34 || pm.layer == 36 || pm.layer == 42 || pm.layer == 46 || pm.layer == 81 || pm.layer == 117); break;
        case 11: case 12: case 13: case 14: case 15: is_mask = (pm.layer == 110); break;
        case 17: is_mask = (pm.layer == 11 || pm.layer == 13 || pm.layer == 86 || pm.layer == 88 || pm.layer == 128); break;
        case 39: is_mask = (pm.layer == 11); break;
        case 51: is_mask = (pm.layer == 153); break;
        default: break;
    }

    for (uint i = 0; i < m; ++i) {
        Pt2i p0 = pts[off + i], p1 = pts[off + ((i + 1) % m)];
        long x0 = (long)p0.x - ox, y0 = (long)p0.y - oy;
        long x1 = (long)p1.x - ox, y1 = (long)p1.y - oy;
        area2 += x0 * y1 - x1 * y0;
        minx = min(minx, (long)p0.x); maxx = max(maxx, (long)p0.x);
        miny = min(miny, (long)p0.y); maxy = max(maxy, (long)p0.y);
        if (is_mask) {
            if ((pm.flags & 2u) == 0 && ((((long)p0.x * P.dbu_pm) % 5000L) != 0 || (((long)p0.y * P.dbu_pm) % 5000L) != 0)) offgrid = true;
            // Exact GF180MCU geom.rb ACUTE rule: edges must be 0, 45, 90, or -45 deg
            long dx = (long)p1.x - p0.x, dy = (long)p1.y - p0.y;
            long adx = (dx < 0) ? -dx : dx;
            long ady = (dy < 0) ? -dy : dy;
            if (adx != 0 && ady != 0 && adx != ady) acute = true;
        }
    }
    long abs_area2 = (area2 < 0) ? -area2 : area2;
    if (abs_area2 == 0) atomic_fetch_add_explicit(&out_cnt[0], 1u, memory_order_relaxed);
    if (offgrid)        atomic_fetch_add_explicit(&out_cnt[1], 1u, memory_order_relaxed);
    if (acute)          atomic_fetch_add_explicit(&out_cnt[2], 1u, memory_order_relaxed);
    if (pm.dtype == 0 && (pm.flags & 1u) == 0 && (pm.layer==33||pm.layer==35||pm.layer==38||pm.layer==40||pm.layer==41)) {
        long w_dbu = maxx - minx, h_dbu = maxy - miny;
        long w_pm = w_dbu * P.dbu_pm, h_pm = h_dbu * P.dbu_pm;
        long exp_pm = (pm.layer == 33) ? 220000L : 260000L;
        if (w_pm != exp_pm || h_pm != exp_pm || abs_area2 != 2L * w_dbu * h_dbu)
            atomic_fetch_add_explicit(&out_cnt[3], 1u, memory_order_relaxed);
    }
}

struct PadPoly {
    uint pt_off, n_pts;
    int x0, y0, x1, y1;
    uint is_box;
};

inline bool m_pt_in_pad(float px_rel, float py_rel, long ref_x, long ref_y, PadPoly pp, device const Pt2i* pts) {
    long bx0 = (long)pp.x0 - ref_x, bx1 = (long)pp.x1 - ref_x;
    long by0 = (long)pp.y0 - ref_y, by1 = (long)pp.y1 - ref_y;
    if (px_rel < (float)bx0 || px_rel > (float)bx1 || py_rel < (float)by0 || py_rel > (float)by1) return false;
    if (pp.is_box != 0u) return true;
    long dy_i = (long)floor(py_rel), dx_i = (long)floor(px_rel);
    long ry2 = ref_y + dy_i, rx2 = ref_x + dx_i;
    float py_r = (py_rel - (float)dy_i) + 1.13e-3f;
    float px_r = (px_rel - (float)dx_i);
    bool inside = false;
    uint m = pp.n_pts, off = pp.pt_off;
    for (uint i = 0, j = m - 1; i < m; j = i++) {
        float xi = (float)((long)pts[off + i].x - rx2), yi = (float)((long)pts[off + i].y - ry2);
        float xj = (float)((long)pts[off + j].x - rx2), yj = (float)((long)pts[off + j].y - ry2);
        if (((yi > py_r) != (yj > py_r)) && (px_r < (xj - xi) * (py_r - yi) / (yj - yi) + xi))
            inside = !inside;
    }
    return inside;
}

inline bool m_pad_segs_cross(Pt2i a0, Pt2i a1, Pt2i b0, Pt2i b1) {
    float o1 = (float)((long)a1.x - a0.x) * (float)((long)b0.y - a0.y) - (float)((long)a1.y - a0.y) * (float)((long)b0.x - a0.x);
    float o2 = (float)((long)a1.x - a0.x) * (float)((long)b1.y - a0.y) - (float)((long)a1.y - a0.y) * (float)((long)b1.x - a0.x);
    float o3 = (float)((long)b1.x - b0.x) * (float)((long)a0.y - b0.y) - (float)((long)b1.y - b0.y) * (float)((long)a0.x - b0.x);
    float o4 = (float)((long)b1.x - b0.x) * (float)((long)a1.y - b0.y) - (float)((long)b1.y - b0.y) * (float)((long)a1.x - b0.x);
    return (((o1 > 0.0f && o2 < 0.0f) || (o1 < 0.0f && o2 > 0.0f)) &&
            ((o3 > 0.0f && o4 < 0.0f) || (o3 < 0.0f && o4 > 0.0f)));
}

kernel void cob_mask_kernel(
    device const PadPoly* mask_polys [[buffer(0)]],
    device const Pt2i* mask_pts      [[buffer(1)]],
    device const PadPoly* chip_polys [[buffer(2)]],
    device const Pt2i* chip_pts      [[buffer(3)]],
    constant uint2& counts           [[buffer(4)]], // x=n_mask, y=n_chip
    device atomic_uint* out_unc      [[buffer(5)]], // [0]=uncovered, [1]=overflow
    uint mi [[thread_position_in_grid]]
) {
    if (mi >= counts.x) return;
    PadPoly m = mask_polys[mi];
    if (m.is_box != 0u) {
        for (uint j = 0; j < counts.y; ++j) {
            PadPoly c = chip_polys[j];
            if (c.is_box != 0u && c.x0 <= m.x0 && c.x1 >= m.x1 && c.y0 <= m.y0 && c.y1 >= m.y1) return;
        }
    }
    int xs[512], ys[512]; int nx = 0, ny = 0; bool ovf = false;
    for (uint i = 0; i < m.n_pts; ++i) {
        int vx = mask_pts[m.pt_off + i].x, vy = mask_pts[m.pt_off + i].y;
        bool fx_s = false, fy_s = false;
        for (int q = 0; q < nx; ++q) if (xs[q] == vx) { fx_s = true; break; }
        if (!fx_s) { if (nx < 512) xs[nx++] = vx; else ovf = true; }
        for (int q = 0; q < ny; ++q) if (ys[q] == vy) { fy_s = true; break; }
        if (!fy_s) { if (ny < 512) ys[ny++] = vy; else ovf = true; }
    }
    uint ov[256]; int n_ov = 0;
    for (uint j = 0; j < counts.y; ++j) {
        PadPoly c = chip_polys[j];
        if (c.x1 <= m.x0 || c.x0 >= m.x1 || c.y1 <= m.y0 || c.y0 >= m.y1) continue;
        if (m.is_box == 0u) {
            long rx = (long)max(m.x0, c.x0), ry = (long)max(m.y0, c.y0);
            float ccx = 0.5f * (float)((long)min(m.x1, c.x1) - rx);
            float ccy = 0.5f * (float)((long)min(m.y1, c.y1) - ry);
            bool hits_m = m_pt_in_pad(ccx, ccy, rx, ry, m, mask_pts);
            if (!hits_m) {
                for (uint k = 0; k < c.n_pts; ++k) {
                    Pt2i pt = chip_pts[c.pt_off + k];
                    if (m_pt_in_pad(0.0f, 0.0f, (long)pt.x, (long)pt.y, m, mask_pts)) { hits_m = true; break; }
                }
            }
            if (!hits_m) {
                for (uint k = 0; k < m.n_pts; ++k) {
                    Pt2i pt = mask_pts[m.pt_off + k];
                    if (m_pt_in_pad(0.0f, 0.0f, (long)pt.x, (long)pt.y, c, chip_pts)) { hits_m = true; break; }
                }
            }
            if (!hits_m) {
                for (uint ci = 0; ci < c.n_pts && !hits_m; ++ci) {
                    Pt2i ca = chip_pts[c.pt_off + ci], cb = chip_pts[c.pt_off + ((ci + 1) % c.n_pts)];
                    for (uint ki = 0; ki < m.n_pts; ++ki) {
                        Pt2i ma = mask_pts[m.pt_off + ki], mb = mask_pts[m.pt_off + ((ki + 1) % m.n_pts)];
                        if (m_pad_segs_cross(ca, cb, ma, mb)) { hits_m = true; break; }
                    }
                }
            }
            if (!hits_m) continue;
        }
        if (n_ov < 256) {
            ov[n_ov++] = j;
            for (uint i = 0; i < c.n_pts; ++i) {
                int vx = max(m.x0, min(m.x1, chip_pts[c.pt_off + i].x));
                int vy = max(m.y0, min(m.y1, chip_pts[c.pt_off + i].y));
                bool fx_s = false, fy_s = false;
                for (int q = 0; q < nx; ++q) if (xs[q] == vx) { fx_s = true; break; }
                if (!fx_s) { if (nx < 512) xs[nx++] = vx; else ovf = true; }
                for (int q = 0; q < ny; ++q) if (ys[q] == vy) { fy_s = true; break; }
                if (!fy_s) { if (ny < 512) ys[ny++] = vy; else ovf = true; }
            }
        } else { ovf = true; }
    }
    if (ovf) { atomic_fetch_add_explicit(&out_unc[1], 1u, memory_order_relaxed); return; }
    if (n_ov == 0) { atomic_fetch_add_explicit(&out_unc[0], 1u, memory_order_relaxed); return; }
    for (int i = 1; i < nx; ++i) { int v = xs[i], k = i - 1; while (k >= 0 && xs[k] > v) { xs[k+1] = xs[k]; --k; } xs[k+1] = v; }
    for (int i = 1; i < ny; ++i) { int v = ys[i], k = i - 1; while (k >= 0 && ys[k] > v) { ys[k+1] = ys[k]; --k; } ys[k+1] = v; }
    int ux = nx, uy = ny;
    const float fx[5] = {0.5f, 0.02f, 0.98f, 0.02f, 0.98f};
    const float fy[5] = {0.5f, 0.02f, 0.02f, 0.98f, 0.98f};
    for (int ix = 0; ix + 1 < ux; ++ix) {
        long rx = (long)xs[ix]; float dx = (float)((long)xs[ix+1] - rx);
        for (int iy = 0; iy + 1 < uy; ++iy) {
            long ry = (long)ys[iy]; float dy = (float)((long)ys[iy+1] - ry);
            for (int si = 0; si < 5; ++si) {
                float mx = fx[si] * dx, my = fy[si] * dy;
                if (!m_pt_in_pad(mx, my, rx, ry, m, mask_pts)) continue;
                bool cov = false;
                for (int t = 0; t < n_ov; ++t) if (m_pt_in_pad(mx, my, rx, ry, chip_polys[ov[t]], chip_pts)) { cov = true; break; }
                if (!cov) { atomic_fetch_add_explicit(&out_unc[0], 1u, memory_order_relaxed); return; }
            }
        }
    }
    const float ts[5] = {0.1f, 0.25f, 0.5f, 0.75f, 0.9f};
    for (int t = 0; t < n_ov; ++t) {
        PadPoly c = chip_polys[ov[t]];
        for (uint i = 0; i < c.n_pts; ++i) {
            Pt2i p0 = chip_pts[c.pt_off + i], p1 = chip_pts[c.pt_off + ((i + 1) % c.n_pts)];
            float ex = (float)((long)p1.x - p0.x), ey = (float)((long)p1.y - p0.y);
            float el = sqrt(ex * ex + ey * ey);
            if (el <= 0.0f) continue;
            float s0 = 0.0f, s1 = 1.0f;
            float ps[4] = {-ex, ex, -ey, ey};
            float qs[4] = {(float)((long)p0.x - m.x0), (float)((long)m.x1 - p0.x),
                           (float)((long)p0.y - m.y0), (float)((long)m.y1 - p0.y)};
            bool ok_c = true;
            for (int k = 0; k < 4; ++k) {
                if (fabs(ps[k]) <= 1e-6f) { if (qs[k] < 0.0f) { ok_c = false; break; } }
                else {
                    float r = qs[k] / ps[k];
                    if (ps[k] < 0.0f) { if (r > s1) { ok_c = false; break; } if (r > s0) s0 = r; }
                    else              { if (r < s0) { ok_c = false; break; } if (r < s1) s1 = r; }
                }
            }
            if (!ok_c || s1 <= s0) continue;
            float nx_u = -ey / el, ny_u = ex / el;
            for (int ti = 0; ti < 5; ++ti) {
                float s = s0 + ts[ti] * (s1 - s0);
                float bx = s * ex, by = s * ey;
                for (int sgn = -1; sgn <= 1; sgn += 2) {
                    float qx = bx + (float)sgn * nx_u, qy = by + (float)sgn * ny_u;
                    if (!m_pt_in_pad(qx, qy, (long)p0.x, (long)p0.y, m, mask_pts)) continue;
                    bool cov = false;
                    for (int u = 0; u < n_ov; ++u)
                        if (m_pt_in_pad(qx, qy, (long)p0.x, (long)p0.y, chip_polys[ov[u]], chip_pts)) { cov = true; break; }
                    if (!cov) { atomic_fetch_add_explicit(&out_unc[0], 1u, memory_order_relaxed); return; }
                }
            }
        }
    }
}
)MSL";

struct Edge { int32_t x0, y0, x1, y1; uint32_t poly_id; uint16_t dir, flags; };
struct ViaBox { int32_t x0, y0, x1, y1; };
struct AntNet { float len_m[5], gate_area, diff_area; uint32_t flags; };
struct PolyMeta { uint32_t pt_off; uint16_t n_pts, layer, dtype, flags; };
struct Pt2i { int32_t x, y; };

struct MetalCtx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pipe(const char* fn) {
        NSError* err = nil;
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
        if (!f) { fprintf(stderr, "Missing Metal fn %s\n", fn); exit(1); }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
        if (!p) { fprintf(stderr, "Pipeline err %s: %s\n", fn, [[err localizedDescription] UTF8String]); exit(1); }
        return p;
    }
};

static MetalCtx init_metal();
static inline id<MTLBuffer> metal_buf_bytes(id<MTLDevice> dev, const void* ptr, size_t len, const char* tag);
static inline id<MTLBuffer> metal_buf_len(id<MTLDevice> dev, size_t len, const char* tag);
static inline void metal_commit_check(id<MTLCommandBuffer> cb, const char* tag);

#include "metal_density_ant3d.h"
#include "metal_drc_engine.h"

static MetalCtx init_metal() {
    MetalCtx ctx;
    ctx.dev = MTLCreateSystemDefaultDevice();
    if (!ctx.dev) { fprintf(stderr, "No Apple Metal GPU found!\n"); exit(1); }
    ctx.q = [ctx.dev newCommandQueue];
    NSError* err = nil;
    MTLCompileOptions* opts = [MTLCompileOptions new];
    std::string full_msl = std::string(METAL_SHADERS) + "\n" + METAL_SHADERS_DENS_ANT3D + "\n" + METAL_SHADERS_DRC_ENGINE;
    ctx.lib = [ctx.dev newLibraryWithSource:[NSString stringWithUTF8String:full_msl.c_str()] options:opts error:&err];
    if (!ctx.lib) {
        fprintf(stderr, "Metal shader compile error:\n%s\n", [[err localizedDescription] UTF8String]);
        exit(1);
    }
    return ctx;
}

static inline uint16_t rd_u16(const uint8_t* p) { return (uint16_t)((p[0] << 8) | p[1]); }
static inline int16_t  rd_i16(const uint8_t* p) { return (int16_t)rd_u16(p); }
static inline int32_t  rd_i32(const uint8_t* p) {
    return (int32_t)(((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3]);
}
static inline double rd_real8(const uint8_t* p) {
    int sign = (p[0] & 0x80) ? -1 : 1;
    int exp  = (int)(p[0] & 0x7F) - 64;
    uint64_t mant = 0;
    for (int i = 1; i < 8; ++i) mant = (mant << 8) | p[i];
    return sign * ((double)mant / (double)(1ULL << 56)) * pow(16.0, (double)exp);
}

static inline uint64_t host_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline void metal_commit_check(id<MTLCommandBuffer> cb, const char* tag) {
    if (!cb) { fprintf(stderr, "Metal ERROR: nil commandBuffer in %s\n", tag); exit(1); }
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted || [cb error] != nil) {
        fprintf(stderr, "Metal ERROR: GPU execution failed in %s (status=%lu): %s\n",
                tag, (unsigned long)[cb status],
                [cb error] ? [[[cb error] localizedDescription] UTF8String] : "unknown");
        exit(1);
    }
}

static inline id<MTLBuffer> metal_buf_bytes(id<MTLDevice> dev, const void* ptr, size_t len, const char* tag) {
    id<MTLBuffer> b = [dev newBufferWithBytes:ptr length:std::max<size_t>(4, len) options:MTLResourceStorageModeShared];
    if (!b) { fprintf(stderr, "Metal ERROR: buffer allocation failed (%zu B) in %s\n", len, tag); exit(1); }
    return b;
}

static inline id<MTLBuffer> metal_buf_len(id<MTLDevice> dev, size_t len, const char* tag) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(4, len) options:MTLResourceStorageModeShared];
    if (!b) { fprintf(stderr, "Metal ERROR: buffer allocation failed (%zu B) in %s\n", len, tag); exit(1); }
    return b;
}

static void host_wl_refine(uint32_t nv, const std::vector<uint32_t>& off,
                           const std::vector<uint32_t>& nbr, const std::vector<uint64_t>& elbl,
                           std::vector<uint64_t>& col, int max_rounds = 64) {
    std::vector<uint64_t> nxt(nv), tmp;
    size_t prev_u = 0;
    for (int r = 0; r < max_rounds; ++r) {
        for (uint32_t u = 0; u < nv; ++u) {
            uint32_t a = off[u], b = off[u + 1];
            uint64_t s1 = 0ULL, s2 = 0ULL;
            for (uint32_t e = a; e < b; ++e) {
                uint64_t cv = col[nbr[e]], lb = elbl[e];
                s1 += host_splitmix64(cv ^ lb);
                s2 += host_splitmix64((cv * 0xd6e8feb86659fd93ULL) ^ lb);
            }
            nxt[u] = host_splitmix64(col[u] ^ host_splitmix64(s1) ^ (s2 * 0xa0761d6478bd642fULL) ^ (uint64_t)(b - a));
        }
        col.swap(nxt);
        tmp = col; std::sort(tmp.begin(), tmp.end());
        size_t uq = tmp.empty() ? 0 : 1;
        for (size_t k = 1; k < tmp.size(); ++k) if (tmp[k] != tmp[k - 1]) uq++;
        if (uq == prev_u || uq == nv) break;
        prev_u = uq;
    }
}

static bool host_verify_bij(uint32_t nv, const std::vector<uint64_t>& ic0, const std::vector<uint32_t>& off0,
                            const std::vector<uint32_t>& nbr0, const std::vector<uint64_t>& elbl0,
                            const std::vector<uint64_t>& ic1, const std::vector<uint32_t>& off1,
                            const std::vector<uint32_t>& nbr1, const std::vector<uint64_t>& elbl1,
                            const std::vector<uint32_t>& mp) {
    std::vector<uint8_t> seen(nv, 0);
    for (uint32_t u = 0; u < nv; ++u) {
        uint32_t v = mp[u];
        if (v >= nv || seen[v] || ic0[u] != ic1[v]) return false;
        seen[v] = 1;
        if (off0[u + 1] - off0[u] != off1[v + 1] - off1[v]) return false;
        std::vector<std::pair<uint32_t, uint64_t>> e0, e1;
        for (uint32_t e = off0[u]; e < off0[u + 1]; ++e) e0.push_back({mp[nbr0[e]], elbl0[e]});
        for (uint32_t e = off1[v]; e < off1[v + 1]; ++e) e1.push_back({nbr1[e], elbl1[e]});
        std::sort(e0.begin(), e0.end()); std::sort(e1.begin(), e1.end());
        if (e0 != e1) return false;
    }
    return true;
}

enum MetalIRState { MIR_PROVED_ISO = 0, MIR_NON_ISO = 1, MIR_INCONCLUSIVE = 2 };

static bool host_all_twins(const std::vector<uint32_t>& off, const std::vector<uint32_t>& nbr,
                           const std::vector<uint64_t>& elbl, const std::vector<uint32_t>& cls) {
    if (cls.size() < 2) return true;
    auto sig = [&](uint32_t u) {
        std::vector<std::pair<uint32_t, uint64_t>> v;
        for (uint32_t e = off[u]; e < off[u + 1]; ++e) v.push_back({nbr[e], elbl[e]});
        std::sort(v.begin(), v.end());
        return v;
    };
    auto ref = sig(cls[0]);
    for (size_t i = 1; i < cls.size(); ++i) if (sig(cls[i]) != ref) return false;
    return true;
}

static MetalIRState host_ir_search(uint32_t nd, uint32_t nv,
                                   const std::vector<uint64_t>& ic0, const std::vector<uint32_t>& off0,
                                   const std::vector<uint32_t>& nbr0, const std::vector<uint64_t>& elbl0,
                                   const std::vector<uint64_t>& ic1, const std::vector<uint32_t>& off1,
                                   const std::vector<uint32_t>& nbr1, const std::vector<uint64_t>& elbl1,
                                   std::vector<uint64_t> cs, std::vector<uint64_t> cl,
                                   int depth, int& budget) {
    uint64_t twin_step = 0;
    for (;;) {
        std::unordered_map<uint64_t, std::vector<uint32_t>> ds, dl, ns, nl;
        for (uint32_t u = 0; u < nd; ++u) { ds[cs[u]].push_back(u); dl[cl[u]].push_back(u); }
        for (uint32_t u = nd; u < nv; ++u) { ns[cs[u]].push_back(u); nl[cl[u]].push_back(u); }
        if (ds.size() != dl.size() || ns.size() != nl.size()) return MIR_NON_ISO;

        bool best_is_dev = true; uint64_t best_col = 0; size_t best_sz = (size_t)-1;
        bool broke_twin = false;
        auto scan = [&](const std::unordered_map<uint64_t, std::vector<uint32_t>>& ms,
                        const std::unordered_map<uint64_t, std::vector<uint32_t>>& ml, bool is_dev) -> bool {
            for (const auto& kv : ms) {
                auto it = ml.find(kv.first);
                if (it == ml.end() || it->second.size() != kv.second.size()) return false;
                if (kv.second.size() > 1) {
                    if (host_all_twins(off0, nbr0, elbl0, kv.second) && host_all_twins(off1, nbr1, elbl1, it->second)) {
                        for (size_t k = 0; k < kv.second.size(); ++k) {
                            uint64_t salt = host_splitmix64(0x7F4A7C159E3779B9ULL ^ (++twin_step * 0xBF58476D1CE4E5B9ULL));
                            cs[kv.second[k]] = host_splitmix64(cs[kv.second[k]] ^ salt);
                            cl[it->second[k]] = host_splitmix64(cl[it->second[k]] ^ salt);
                        }
                        broke_twin = true;
                    } else if (kv.second.size() < best_sz) {
                        best_sz = kv.second.size(); best_col = kv.first; best_is_dev = is_dev;
                    }
                }
            }
            return true;
        };
        if (!scan(ds, dl, true) || !scan(ns, nl, false)) return MIR_NON_ISO;
        if (broke_twin) {
            host_wl_refine(nv, off0, nbr0, elbl0, cs, 16);
            host_wl_refine(nv, off1, nbr1, elbl1, cl, 16);
            continue;
        }
        if (best_sz == (size_t)-1) {
            std::vector<uint32_t> mp(nv);
            for (const auto& kv : ds) mp[kv.second[0]] = dl[kv.first][0];
            for (const auto& kv : ns) mp[kv.second[0]] = nl[kv.first][0];
            return host_verify_bij(nv, ic0, off0, nbr0, elbl0, ic1, off1, nbr1, elbl1, mp) ? MIR_PROVED_ISO : MIR_NON_ISO;
        }
        if (budget <= 0 || depth >= 32) return MIR_INCONCLUSIVE;
        const auto& s_cls = best_is_dev ? ds[best_col] : ns[best_col];
        const auto& l_cls = best_is_dev ? dl[best_col] : nl[best_col];
        uint32_t u0 = s_cls[0];
        uint64_t salt = host_splitmix64(0xCAFEBABE12345678ULL + (uint64_t)depth * 0x9e3779b97f4a7c15ULL);
        std::vector<uint64_t> ncs = cs; ncs[u0] = host_splitmix64(ncs[u0] ^ salt);
        host_wl_refine(nv, off0, nbr0, elbl0, ncs, 64);
        bool saw_inc = false;
        for (uint32_t v0 : l_cls) {
            if (budget <= 0) return MIR_INCONCLUSIVE;
            budget--;
            std::vector<uint64_t> ncl = cl; ncl[v0] = host_splitmix64(ncl[v0] ^ salt);
            host_wl_refine(nv, off1, nbr1, elbl1, ncl, 64);
            MetalIRState st = host_ir_search(nd, nv, ic0, off0, nbr0, elbl0, ic1, off1, nbr1, elbl1, ncs, ncl, depth + 1, budget);
            if (st == MIR_PROVED_ISO) return MIR_PROVED_ISO;
            if (st == MIR_INCONCLUSIVE) saw_inc = true;
        }
        return saw_inc ? MIR_INCONCLUSIVE : MIR_NON_ISO;
    }
}

static int run_lvs(MetalCtx& M, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror("fopen"); return 1; }
    char mag[8];
    if (fread(mag, 1, 8, f) != 8 || memcmp(mag, "IGLVS001", 8) != 0) {
        fprintf(stderr, "Bad IGLVS001 magic\n"); fclose(f); return 1;
    }
    auto read_g = [&](uint32_t& nd, uint32_t& nn, uint32_t& ne,
                      std::vector<uint64_t>& ic, std::vector<uint32_t>& off,
                      std::vector<uint32_t>& nbr, std::vector<uint64_t>& elbl) -> bool {
        if (fread(&nd, 4, 1, f) != 1 || fread(&nn, 4, 1, f) != 1 || fread(&ne, 4, 1, f) != 1) return false;
        if (nd == 0 || nn == 0 || ne == 0) return false;
        if ((uint64_t)nd + (uint64_t)nn > 0xFFFFFFFFULL) return false;
        uint32_t nv = nd + nn;
        ic.resize(nv); off.resize((size_t)nv + 1); nbr.resize(ne); elbl.resize(ne);
        if (fread(ic.data(), 8, nv, f) != nv || fread(off.data(), 4, (size_t)nv + 1, f) != (size_t)nv + 1 ||
            fread(nbr.data(), 4, ne, f) != ne || fread(elbl.data(), 8, ne, f) != ne) return false;
        if (off[0] != 0 || off[nv] != ne) return false;
        for (uint32_t u = 0; u < nv; ++u) if (off[u] > off[u + 1]) return false;
        for (uint32_t i = 0; i < ne; ++i) if (nbr[i] >= nv) return false;
        return true;
    };
    uint32_t nd[2], nn[2], ne[2];
    std::vector<uint64_t> ic[2], elbl[2];
    std::vector<uint32_t> off[2], nbr[2];
    if (!read_g(nd[0], nn[0], ne[0], ic[0], off[0], nbr[0], elbl[0]) ||
        !read_g(nd[1], nn[1], ne[1], ic[1], off[1], nbr[1], elbl[1])) {
        fprintf(stderr, "ERROR: Invalid or empty IGLVS001 graph in %s\n", path);
        fclose(f); return 1;
    }
    fclose(f);

    id<MTLComputePipelineState> pso = M.pipe("wl_round_kernel");
    std::vector<uint64_t> out_c[2];
    double gpu_ms = 0.0;

    for (int g = 0; g < 2; ++g) {
        uint32_t nv = nd[g] + nn[g];
        id<MTLBuffer> b_c0   = metal_buf_bytes(M.dev, ic[g].data(), (size_t)nv*8, "lvs.c0");
        id<MTLBuffer> b_c1   = metal_buf_len(M.dev, (size_t)nv*8, "lvs.c1");
        id<MTLBuffer> b_off  = metal_buf_bytes(M.dev, off[g].data(), ((size_t)nv+1)*4, "lvs.off");
        id<MTLBuffer> b_nbr  = metal_buf_bytes(M.dev, nbr[g].data(), (size_t)ne[g]*4, "lvs.nbr");
        id<MTLBuffer> b_elbl = metal_buf_bytes(M.dev, elbl[g].data(), (size_t)ne[g]*8, "lvs.elbl");

        auto t0 = std::chrono::high_resolution_clock::now();
        id<MTLCommandBuffer> cb = [M.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) { fprintf(stderr, "Metal ERROR: nil encoder in lvs\n"); return 1; }
        [enc setComputePipelineState:pso];
        [enc setBuffer:b_off offset:0 atIndex:1];
        [enc setBuffer:b_nbr offset:0 atIndex:2];
        [enc setBuffer:b_elbl offset:0 atIndex:3];
        [enc setBytes:&nv length:4 atIndex:5];
        for (uint32_t r = 0; r < 16; ++r) {
            [enc setBuffer:(r % 2 == 0 ? b_c0 : b_c1) offset:0 atIndex:0];
            [enc setBuffer:(r % 2 == 0 ? b_c1 : b_c0) offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        metal_commit_check(cb, "run_lvs");
        gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        out_c[g].resize(nv);
        memcpy(out_c[g].data(), [b_c0 contents], (size_t)nv * 8);
    }

    auto diff_multiset = [](std::vector<uint64_t> a, std::vector<uint64_t> b) {
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
        size_t i = 0, j = 0, diff = 0;
        while (i < a.size() && j < b.size()) {
            if (a[i] == b[j]) { i++; j++; }
            else if (a[i] < b[j]) { diff++; i++; }
            else { diff++; j++; }
        }
        return diff + (a.size() - i) + (b.size() - j);
    };
    size_t d_diff = diff_multiset(std::vector<uint64_t>(out_c[0].begin(), out_c[0].begin()+nd[0]),
                                  std::vector<uint64_t>(out_c[1].begin(), out_c[1].begin()+nd[1]));
    size_t n_diff = diff_multiset(std::vector<uint64_t>(out_c[0].begin()+nd[0], out_c[0].end()),
                                  std::vector<uint64_t>(out_c[1].begin()+nd[1], out_c[1].end()));

    auto uniq_cnt = [](std::vector<uint64_t> v) {
        std::sort(v.begin(), v.end());
        size_t u = v.empty() ? 0 : 1;
        for (size_t k = 1; k < v.size(); ++k) if (v[k] != v[k - 1]) u++;
        return u;
    };
    size_t ud = uniq_cnt(std::vector<uint64_t>(out_c[0].begin(), out_c[0].begin() + nd[0]));
    size_t un = uniq_cnt(std::vector<uint64_t>(out_c[0].begin() + nd[0], out_c[0].end()));

    bool wl_ok = (nd[0] == nd[1] && nn[0] == nn[1] && ne[0] == ne[1] && d_diff == 0 && n_diff == 0);
    MetalIRState final_st = MIR_NON_ISO;
    if (wl_ok) {
        uint32_t nv = nd[0] + nn[0];
        if (ud == nd[0] && un == nn[0]) {
            std::unordered_map<uint64_t, uint32_t> lay_dev, lay_net;
            for (uint32_t u = 0; u < nd[1]; ++u) lay_dev[out_c[1][u]] = u;
            for (uint32_t u = nd[1]; u < nv; ++u) lay_net[out_c[1][u]] = u;
            std::vector<uint32_t> mp(nv);
            for (uint32_t u = 0; u < nd[0]; ++u) mp[u] = lay_dev[out_c[0][u]];
            for (uint32_t u = nd[0]; u < nv; ++u) mp[u] = lay_net[out_c[0][u]];
            final_st = host_verify_bij(nv, ic[0], off[0], nbr[0], elbl[0], ic[1], off[1], nbr[1], elbl[1], mp)
                ? MIR_PROVED_ISO : MIR_NON_ISO;
        } else {
            // O(N) true-twin (parallel finger) collapse at ANY graph scale before nv <= 50000 IR search!
            uint64_t twin_step = 0;
            bool resolved = false;
            for (int iter = 0; iter < 16 && !resolved; ++iter) {
                std::unordered_map<uint64_t, std::vector<uint32_t>> ds, dl, ns, nl;
                for (uint32_t u = 0; u < nd[0]; ++u) { ds[out_c[0][u]].push_back(u); dl[out_c[1][u]].push_back(u); }
                for (uint32_t u = nd[0]; u < nv; ++u) { ns[out_c[0][u]].push_back(u); nl[out_c[1][u]].push_back(u); }
                if (ds.size() != dl.size() || ns.size() != nl.size()) { final_st = MIR_NON_ISO; resolved = true; break; }
                bool broke_twin = false, has_non_twin = false;
                auto scan_m = [&](const std::unordered_map<uint64_t, std::vector<uint32_t>>& ms,
                                  const std::unordered_map<uint64_t, std::vector<uint32_t>>& ml) -> bool {
                    for (const auto& kv : ms) {
                        auto it = ml.find(kv.first);
                        if (it == ml.end() || it->second.size() != kv.second.size()) return false;
                        if (kv.second.size() > 1) {
                            if (host_all_twins(off[0], nbr[0], elbl[0], kv.second) &&
                                host_all_twins(off[1], nbr[1], elbl[1], it->second)) {
                                for (size_t k = 0; k < kv.second.size(); ++k) {
                                    uint64_t salt = host_splitmix64(0x7F4A7C159E3779B9ULL ^ (++twin_step * 0xBF58476D1CE4E5B9ULL));
                                    out_c[0][kv.second[k]] = host_splitmix64(out_c[0][kv.second[k]] ^ salt);
                                    out_c[1][it->second[k]] = host_splitmix64(out_c[1][it->second[k]] ^ salt);
                                }
                                broke_twin = true;
                            } else {
                                has_non_twin = true;
                            }
                        }
                    }
                    return true;
                };
                if (!scan_m(ds, dl) || !scan_m(ns, nl)) { final_st = MIR_NON_ISO; resolved = true; break; }
                if (!broke_twin) {
                    if (!has_non_twin) {
                        std::vector<uint32_t> mp(nv);
                        for (const auto& kv : ds) mp[kv.second[0]] = dl[kv.first][0];
                        for (const auto& kv : ns) mp[kv.second[0]] = nl[kv.first][0];
                        final_st = host_verify_bij(nv, ic[0], off[0], nbr[0], elbl[0], ic[1], off[1], nbr[1], elbl[1], mp)
                            ? MIR_PROVED_ISO : MIR_NON_ISO;
                        resolved = true;
                    }
                    break;
                }
                host_wl_refine(nv, off[0], nbr[0], elbl[0], out_c[0], 16);
                host_wl_refine(nv, off[1], nbr[1], elbl[1], out_c[1], 16);
            }
            if (!resolved) {
                if (nv <= 50000) {
                    int budget = 512;
                    final_st = host_ir_search(nd[0], nv, ic[0], off[0], nbr[0], elbl[0],
                                              ic[1], off[1], nbr[1], elbl[1], out_c[0], out_c[1], 0, budget);
                } else {
                    final_st = MIR_INCONCLUSIVE;
                }
            }
        }
        if (final_st == MIR_NON_ISO) d_diff = std::max<size_t>(d_diff, 1);
    }

    const char* verdict = (final_st == MIR_PROVED_ISO)
        ? "EXACT BIJECTION VERIFIED (100% PROVED GRAPH ISOMORPHISM)!"
        : (final_st == MIR_INCONCLUSIVE)
            ? "INCONCLUSIVE (0 WL diffs, unresolved symmetry / budget limit — run Netgen!)"
            : "MISMATCH DETECTED!";

    printf("==============================================================================\n");
    printf("  IronGPU-LVS (Apple Silicon Metal): 16-ROUND WL + EXACT IR BIJECTION VERIFIER\n");
    printf("  GPU Device: %s (Unified Memory)\n", [[M.dev name] UTF8String]);
    printf("==============================================================================\n");
    printf("  Schematic: %u devices | %u nets | %u pin edges\n", nd[0], nn[0], ne[0] / 2);
    printf("  Layout:    %u devices | %u nets | %u pin edges\n", nd[1], nn[1], ne[1] / 2);
    printf("  Metal 16-Round WL Time: %.3f ms\n", gpu_ms);
    printf("  Device Mismatches: %zu  |  Net Mismatches: %zu\n", d_diff, n_diff);
    printf("  VERDICT: %s\n", verdict);
    printf("==============================================================================\n");
    return (final_st == MIR_PROVED_ISO) ? 0 : (final_st == MIR_INCONCLUSIVE ? 3 : 2);
}

static int run_antenna(MetalCtx& M, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror("fopen"); return 1; }
    char mag[8]; uint32_t n_nets = 0, n_diodes = 0;
    if (fread(mag, 1, 8, f) != 8 || memcmp(mag, "IGAN0002", 8) != 0) { fclose(f); return 1; }
    if (fread(&n_nets, 4, 1, f) != 1 || fread(&n_diodes, 4, 1, f) != 1 || n_nets == 0) { fclose(f); return 1; }
    std::vector<AntNet> nets(n_nets);
    if (fread(nets.data(), sizeof(AntNet), n_nets, f) != n_nets) { fclose(f); return 1; }
    fclose(f);

    id<MTLComputePipelineState> pso = M.pipe("antenna_v2_kernel");
    id<MTLBuffer> b_n = metal_buf_bytes(M.dev, nets.data(), nets.size()*sizeof(AntNet), "ant.nets");
    id<MTLBuffer> b_v = metal_buf_len(M.dev, 5*4, "ant.vios");
    id<MTLBuffer> b_r = metal_buf_len(M.dev, 5*4, "ant.maxr");
    memset([b_v contents], 0, 20); memset([b_r contents], 0, 20);

    auto t0 = std::chrono::high_resolution_clock::now();
    id<MTLCommandBuffer> cb = [M.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) { fprintf(stderr, "Metal ERROR: nil encoder in antenna\n"); return 1; }
    [enc setComputePipelineState:pso];
    [enc setBuffer:b_n offset:0 atIndex:0];
    [enc setBytes:&n_nets length:4 atIndex:1];
    [enc setBuffer:b_v offset:0 atIndex:2];
    [enc setBuffer:b_r offset:0 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(n_nets, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; metal_commit_check(cb, "run_antenna");
    double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

    uint32_t* hv = (uint32_t*)[b_v contents];
    uint32_t* hr = (uint32_t*)[b_r contents];
    uint32_t tot = 0;
    printf("==============================================================================\n");
    printf("  IronGPU-Antenna v2 (Apple Silicon Metal): DIODE-CLAMPED ANT.16 VERIFIER\n");
    printf("  GPU Device: %s | Nets: %u | Diodes: %u | Time: %.3f ms\n", [[M.dev name] UTF8String], n_nets, n_diodes, ms);
    printf("==============================================================================\n");
    for (int l = 0; l < 5; ++l) {
        float mr = 0.0f; memcpy(&mr, &hr[l], 4);
        tot += hv[l];
        printf("  Metal%d (ANT.16): Max ratio = %6.1f:1 | Violations = %u\n", l + 1, mr, hv[l]);
    }
    printf("  VERDICT: %s\n", tot == 0 ? "CLEAN (0 ANTENNA VIOLATIONS)" : "VIOLATIONS FOUND!");
    printf("==============================================================================\n");
    return tot == 0 ? 0 : 2;
}

static int run_drc(MetalCtx& M, const char* dir, bool require_all) {
    struct Rule { const char* name; int w, s, c; };
    static const Rule R[10] = {
        {"Nwell",860,600,8000},{"COMP",220,280,4000},{"Poly2",180,240,4000},{"Pplus",400,400,4000},{"Nplus",400,400,4000},
        {"Metal1",230,230,4000},{"Metal2",280,280,4000},{"Metal3",280,280,4000},{"Metal4",280,280,4000},{"Metal5",440,460,4000},
    };
    id<MTLComputePipelineState> pso = M.pipe("drc_v2_kernel");
    printf("==============================================================================\n");
    printf("  IronGPU-DRC v2 (Apple Silicon Metal): 10-LAYER EUCLIDEAN POLYGON DRC\n");
    printf("  GPU Device: %s (Unified Memory)\n", [[M.dev name] UTF8String]);
    printf("==============================================================================\n");
    double tot_ms = 0; uint64_t tot_e = 0, tot_p = 0; uint32_t tot_w = 0, tot_s = 0;
    int loaded = 0;
    for (int li = 0; li < 10; ++li) {
        std::string p = std::string(dir) + "/" + R[li].name + "_edges.bin";
        FILE* f = fopen(p.c_str(), "rb");
        if (!f) {
            if (require_all) { fprintf(stderr, "ERROR: Required layer binary missing: %s (fail-closed)\n", p.c_str()); return 1; }
            continue;
        }
        char mag[8]; uint32_t ne = 0, np = 0; int32_t dx0, dy0, dx1, dy1;
        if (fread(mag,1,8,f)!=8 || memcmp(mag,"IGED0001",8)!=0 ||
            fread(&ne,4,1,f)!=1 || fread(&np,4,1,f)!=1 ||
            fread(&dx0,4,1,f)!=1 || fread(&dy0,4,1,f)!=1 || fread(&dx1,4,1,f)!=1 || fread(&dy1,4,1,f)!=1) { fclose(f); return 1; }
        std::vector<Edge> edges(ne);
        if (ne > 0 && fread(edges.data(), sizeof(Edge), ne, f) != ne) { fclose(f); return 1; }
        fclose(f);
        loaded++;
        if (ne == 0) {
            printf("  %-6s | %7u polys | %8u edges | %10llu checks | minW(%dnm)=0 | minS(%dnm)=0 |  0.00 ms\n",
                   R[li].name, np, ne, 0ULL, R[li].w, R[li].s);
            continue;
        }

        int32_t gx = std::max<int32_t>(1, (int32_t)(((int64_t)dx1 - dx0) / R[li].c + 2));
        int32_t gy = std::max<int32_t>(1, (int32_t)(((int64_t)dy1 - dy0) / R[li].c + 2));
        size_t nc = (size_t)gx * (size_t)gy;
        std::vector<uint32_t> cnt(nc, 0);
        for (uint32_t i = 0; i < ne; ++i) {
            int64_t x0 = std::min(edges[i].x0, edges[i].x1), x1 = std::max(edges[i].x0, edges[i].x1);
            int64_t y0 = std::min(edges[i].y0, edges[i].y1), y1 = std::max(edges[i].y0, edges[i].y1);
            int cx0 = std::max(0, std::min(gx-1, host_floor_div(x0 - dx0, R[li].c)));
            int cx1 = std::max(0, std::min(gx-1, host_floor_div(x1 - dx0, R[li].c)));
            int cy0 = std::max(0, std::min(gy-1, host_floor_div(y0 - dy0, R[li].c)));
            int cy1 = std::max(0, std::min(gy-1, host_floor_div(y1 - dy0, R[li].c)));
            for (int cy=cy0; cy<=cy1; ++cy) for (int cx=cx0; cx<=cx1; ++cx) cnt[(size_t)cy*gx+cx]++;
        }
        std::vector<uint32_t> off(nc+1, 0);
        for (size_t c=0; c<nc; ++c) off[c+1] = off[c] + cnt[c];
        std::vector<uint32_t> ce(std::max<size_t>(1, off[nc]), 0);
        auto cur = off;
        for (uint32_t i = 0; i < ne; ++i) {
            int64_t x0 = std::min(edges[i].x0, edges[i].x1), x1 = std::max(edges[i].x0, edges[i].x1);
            int64_t y0 = std::min(edges[i].y0, edges[i].y1), y1 = std::max(edges[i].y0, edges[i].y1);
            int cx0 = std::max(0, std::min(gx-1, host_floor_div(x0 - dx0, R[li].c)));
            int cx1 = std::max(0, std::min(gx-1, host_floor_div(x1 - dx0, R[li].c)));
            int cy0 = std::max(0, std::min(gy-1, host_floor_div(y0 - dy0, R[li].c)));
            int cy1 = std::max(0, std::min(gy-1, host_floor_div(y1 - dy0, R[li].c)));
            for (int cy=cy0; cy<=cy1; ++cy) for (int cx=cx0; cx<=cx1; ++cx) ce[cur[(size_t)cy*gx+cx]++] = i;
        }
        id<MTLBuffer> be  = metal_buf_bytes(M.dev, edges.data(), edges.size()*sizeof(Edge), "drc.edges");
        id<MTLBuffer> bo  = metal_buf_bytes(M.dev, off.data(), off.size()*4, "drc.off");
        id<MTLBuffer> bce = metal_buf_bytes(M.dev, ce.data(), ce.size()*4, "drc.ce");
        id<MTLBuffer> bw  = metal_buf_len(M.dev, 4, "drc.w");
        id<MTLBuffer> bs  = metal_buf_len(M.dev, 4, "drc.s");
        id<MTLBuffer> bpl = metal_buf_len(M.dev, 4, "drc.plo");
        id<MTLBuffer> bph = metal_buf_len(M.dev, 4, "drc.phi");
        *(uint32_t*)[bw contents]=0; *(uint32_t*)[bs contents]=0; *(uint32_t*)[bpl contents]=0; *(uint32_t*)[bph contents]=0;
        struct { uint32_t ne; int32_t gx,gy,ox,oy,c,w,s; } prm = {ne, gx, gy, dx0, dy0, R[li].c, R[li].w, R[li].s};

        auto t0 = std::chrono::high_resolution_clock::now();
        id<MTLCommandBuffer> cb = [M.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) { fprintf(stderr, "Metal ERROR: nil encoder in drc\n"); return 1; }
        [enc setComputePipelineState:pso];
        [enc setBuffer:be offset:0 atIndex:0]; [enc setBuffer:bo offset:0 atIndex:1]; [enc setBuffer:bce offset:0 atIndex:2];
        [enc setBytes:&prm length:sizeof(prm) atIndex:3];
        [enc setBuffer:bw offset:0 atIndex:4]; [enc setBuffer:bs offset:0 atIndex:5];
        [enc setBuffer:bpl offset:0 atIndex:6]; [enc setBuffer:bph offset:0 atIndex:7];
        [enc dispatchThreads:MTLSizeMake(ne, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; metal_commit_check(cb, "run_drc");
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

        uint32_t hw = *(uint32_t*)[bw contents], hs = *(uint32_t*)[bs contents];
        uint64_t hp = ((uint64_t)(*(uint32_t*)[bph contents]) << 32) | *(uint32_t*)[bpl contents];
        printf("  %-6s | %7u polys | %8u edges | %10llu checks | minW(%dnm)=%u | minS(%dnm)=%u | %5.2f ms\n",
               R[li].name, np, ne, (unsigned long long)hp, R[li].w, hw, R[li].s, hs, ms);
        tot_ms += ms; tot_e += ne; tot_p += hp; tot_w += hw; tot_s += hs;
    }
    if (loaded == 0) { fprintf(stderr, "ERROR: No *_edges.bin files in %s (fail-closed)!\n", dir); return 1; }
    printf("==============================================================================\n");
    printf("  TOTAL (%d/10 layers): %llu edges | %llu checks | minW=%u | minS=%u | %.2f ms!\n",
           loaded, (unsigned long long)tot_e, (unsigned long long)tot_p, tot_w, tot_s, tot_ms);
    printf("  VERDICT: %s\n", (tot_w == 0 && tot_s == 0) ? "CLEAN (0 BASE WIDTH/SPACE VIOLATIONS)" : "VIOLATIONS FOUND!");
    printf("==============================================================================\n");
    return (tot_w == 0 && tot_s == 0) ? 0 : 2;
}

static int run_viadrc(MetalCtx& M, const char* dir, bool require_all) {
    struct VRule { const char* name; int exact_nm, min_s_nm, cell_nm; };
    static const VRule VR[5] = {
        {"Contact",220,250,2000},{"Via1",260,260,2000},{"Via2",260,260,2000},{"Via3",260,260,2000},{"Via4",260,260,2000},
    };
    id<MTLComputePipelineState> pso = M.pipe("viadrc_kernel");
    printf("==============================================================================\n");
    printf("  IronGPU-ViaDRC (Apple Silicon Metal): 5-LAYER CONTACT & VIA1-4 DRC\n");
    printf("  GPU Device: %s (Unified Memory)\n", [[M.dev name] UTF8String]);
    printf("==============================================================================\n");
    double tot_ms = 0; uint64_t tot_v = 0, tot_p = 0; uint32_t tot_sz = 0, tot_sp = 0;
    int loaded = 0;
    for (int li = 0; li < 5; ++li) {
        std::string p = std::string(dir) + "/" + VR[li].name + "_vias.bin";
        FILE* f = fopen(p.c_str(), "rb");
        if (!f) {
            if (require_all) { fprintf(stderr, "ERROR: Required via layer binary missing: %s (fail-closed)\n", p.c_str()); return 1; }
            continue;
        }
        char mag[8]; uint32_t nv = 0; int32_t dx0, dy0, dx1, dy1;
        if (fread(mag,1,8,f)!=8 || memcmp(mag,"IGVI0001",8)!=0 ||
            fread(&nv,4,1,f)!=1 || fread(&dx0,4,1,f)!=1 || fread(&dy0,4,1,f)!=1 ||
            fread(&dx1,4,1,f)!=1 || fread(&dy1,4,1,f)!=1) { fclose(f); return 1; }
        std::vector<ViaBox> vias(nv);
        if (nv > 0 && fread(vias.data(), sizeof(ViaBox), nv, f) != nv) { fclose(f); return 1; }
        fclose(f);
        loaded++;
        if (nv == 0) {
            printf("  %-7s | %9u cuts | %11llu pair checks | size(%dnm)=0 | minS(%dnm)=0 |  0.00 ms\n",
                   VR[li].name, nv, 0ULL, VR[li].exact_nm, VR[li].min_s_nm);
            continue;
        }
        int32_t max_w = VR[li].exact_nm, max_h = VR[li].exact_nm;
        for (uint32_t i = 0; i < nv; ++i) {
            int64_t w = (int64_t)vias[i].x1 - vias[i].x0, h = (int64_t)vias[i].y1 - vias[i].y0;
            if (w > max_w && w <= 20000) max_w = (int32_t)w;
            if (h > max_h && h <= 20000) max_h = (int32_t)h;
        }
        int32_t gx = std::max<int32_t>(1, (int32_t)(((int64_t)dx1 - dx0) / VR[li].cell_nm + 2));
        int32_t gy = std::max<int32_t>(1, (int32_t)(((int64_t)dy1 - dy0) / VR[li].cell_nm + 2));
        size_t nc = (size_t)gx * (size_t)gy;
        std::vector<uint32_t> cnt(nc, 0);
        for (uint32_t i = 0; i < nv; ++i) {
            int cx = std::max(0, std::min(gx-1, host_floor_div((int64_t)vias[i].x0 - dx0, VR[li].cell_nm)));
            int cy = std::max(0, std::min(gy-1, host_floor_div((int64_t)vias[i].y0 - dy0, VR[li].cell_nm)));
            cnt[(size_t)cy * gx + cx]++;
        }
        std::vector<uint32_t> off(nc + 1, 0);
        for (size_t c = 0; c < nc; ++c) off[c + 1] = off[c] + cnt[c];
        std::vector<uint32_t> idx(std::max<size_t>(1, off[nc]), 0);
        auto cur = off;
        for (uint32_t i = 0; i < nv; ++i) {
            int cx = std::max(0, std::min(gx-1, host_floor_div((int64_t)vias[i].x0 - dx0, VR[li].cell_nm)));
            int cy = std::max(0, std::min(gy-1, host_floor_div((int64_t)vias[i].y0 - dy0, VR[li].cell_nm)));
            idx[cur[(size_t)cy * gx + cx]++] = i;
        }
        id<MTLBuffer> bv  = metal_buf_bytes(M.dev, vias.data(), vias.size()*sizeof(ViaBox), "via.vias");
        id<MTLBuffer> bo  = metal_buf_bytes(M.dev, off.data(), off.size()*4, "via.off");
        id<MTLBuffer> bi  = metal_buf_bytes(M.dev, idx.data(), idx.size()*4, "via.idx");
        id<MTLBuffer> bsz = metal_buf_len(M.dev, 4, "via.sz");
        id<MTLBuffer> bsp = metal_buf_len(M.dev, 4, "via.sp");
        id<MTLBuffer> bpl = metal_buf_len(M.dev, 4, "via.plo");
        id<MTLBuffer> bph = metal_buf_len(M.dev, 4, "via.phi");
        *(uint32_t*)[bsz contents]=0; *(uint32_t*)[bsp contents]=0; *(uint32_t*)[bpl contents]=0; *(uint32_t*)[bph contents]=0;
        struct { uint32_t nv; int32_t gx,gy,ox,oy,c,ex,ms,mw,mh; } prm = {nv, gx, gy, dx0, dy0, VR[li].cell_nm, VR[li].exact_nm, VR[li].min_s_nm, max_w, max_h};

        auto t0 = std::chrono::high_resolution_clock::now();
        id<MTLCommandBuffer> cb = [M.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) { fprintf(stderr, "Metal ERROR: nil encoder in viadrc\n"); return 1; }
        [enc setComputePipelineState:pso];
        [enc setBuffer:bv offset:0 atIndex:0]; [enc setBuffer:bo offset:0 atIndex:1]; [enc setBuffer:bi offset:0 atIndex:2];
        [enc setBytes:&prm length:sizeof(prm) atIndex:3];
        [enc setBuffer:bsz offset:0 atIndex:4]; [enc setBuffer:bsp offset:0 atIndex:5];
        [enc setBuffer:bpl offset:0 atIndex:6]; [enc setBuffer:bph offset:0 atIndex:7];
        [enc dispatchThreads:MTLSizeMake(nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; metal_commit_check(cb, "run_viadrc");
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

        uint32_t hsz = *(uint32_t*)[bsz contents], hsp = *(uint32_t*)[bsp contents];
        uint64_t hp = ((uint64_t)(*(uint32_t*)[bph contents]) << 32) | *(uint32_t*)[bpl contents];
        printf("  %-7s | %9u cuts | %11llu pair checks | size(%dnm)=%u | minS(%dnm)=%u | %5.2f ms\n",
               VR[li].name, nv, (unsigned long long)hp, VR[li].exact_nm, hsz, VR[li].min_s_nm, hsp, ms);
        tot_ms += ms; tot_v += nv; tot_p += hp; tot_sz += hsz; tot_sp += hsp;
    }
    if (loaded == 0) { fprintf(stderr, "ERROR: No *_vias.bin files in %s (fail-closed)!\n", dir); return 1; }
    printf("==============================================================================\n");
    printf("  TOTAL (%d/5 layers): %llu cuts | %llu pair checks | size=%u | minS=%u | %.2f ms!\n",
           loaded, (unsigned long long)tot_v, (unsigned long long)tot_p, tot_sz, tot_sp, tot_ms);
    printf("  VERDICT: %s\n", (tot_sz == 0 && tot_sp == 0) ? "CLEAN (0 VIA SIZE/SPACE VIOLATIONS)" : "VIOLATIONS FOUND!");
    printf("==============================================================================\n");
    return (tot_sz == 0 && tot_sp == 0) ? 0 : 2;
}

static int run_enclose(MetalCtx& M, const char* vdir, const char* edir, bool require_all) {
    struct EPair { const char* rule, *v, *m; int min_enc, eol_enc; };
    static const EPair EP[9] = {
        {"CO.6  (Contact in Metal1)","Contact","Metal1", 5,60},
        {"V1.3  (Via1    in Metal1)","Via1",   "Metal1", 0,60},
        {"V1.4  (Via1    in Metal2)","Via1",   "Metal2",10,60},
        {"V2.3  (Via2    in Metal2)","Via2",   "Metal2",10,60},
        {"V2.4  (Via2    in Metal3)","Via2",   "Metal3",10,60},
        {"V3.3  (Via3    in Metal3)","Via3",   "Metal3",10,60},
        {"V3.4  (Via3    in Metal4)","Via3",   "Metal4",10,60},
        {"V4.3  (Via4    in Metal4)","Via4",   "Metal4",10,60},
        {"V4.4  (Via4    in Metal5)","Via4",   "Metal5",10,60},
    };
    const int CELL_NM = 4000;
    id<MTLComputePipelineState> pso = M.pipe("enclose_kernel");
    printf("==============================================================================\n");
    printf("  IronGPU-Enclose (Apple Silicon Metal): 9-RULE 3D ENCLOSURE + CONTAINMENT\n");
    printf("  GPU Device: %s (Unified Memory)\n", [[M.dev name] UTF8String]);
    printf("==============================================================================\n");
    double tot_ms = 0; uint64_t tot_c = 0; uint32_t tot_v = 0;
    int loaded = 0;
    for (int pi = 0; pi < 9; ++pi) {
        std::string vp = std::string(vdir) + "/" + EP[pi].v + "_vias.bin";
        std::string ep = std::string(edir) + "/" + EP[pi].m + "_edges.bin";
        FILE* fv = fopen(vp.c_str(), "rb"); FILE* fe = fopen(ep.c_str(), "rb");
        if (!fv || !fe) {
            if (fv) fclose(fv);
            if (fe) fclose(fe);
            if (require_all) { fprintf(stderr, "ERROR: Required enclosure layer pair missing (%s / %s, fail-closed)\n", vp.c_str(), ep.c_str()); return 1; }
            continue;
        }
        char mv[8], me[8]; uint32_t nv=0, ne=0, np=0;
        int32_t vdx0,vdy0,vdx1,vdy1, dx0,dy0,dx1,dy1;
        if (fread(mv,1,8,fv)!=8 || memcmp(mv,"IGVI0001",8)!=0 || fread(&nv,4,1,fv)!=1 ||
            fread(&vdx0,4,1,fv)!=1 || fread(&vdy0,4,1,fv)!=1 || fread(&vdx1,4,1,fv)!=1 || fread(&vdy1,4,1,fv)!=1) { fclose(fv); fclose(fe); return 1; }
        std::vector<ViaBox> vias(nv);
        if (nv > 0 && fread(vias.data(), sizeof(ViaBox), nv, fv) != nv) { fclose(fv); fclose(fe); return 1; }
        fclose(fv);
        if (fread(me,1,8,fe)!=8 || memcmp(me,"IGED0001",8)!=0 || fread(&ne,4,1,fe)!=1 || fread(&np,4,1,fe)!=1 ||
            fread(&dx0,4,1,fe)!=1 || fread(&dy0,4,1,fe)!=1 || fread(&dx1,4,1,fe)!=1 || fread(&dy1,4,1,fe)!=1) { fclose(fe); return 1; }
        std::vector<Edge> edges(ne);
        if (ne > 0 && fread(edges.data(), sizeof(Edge), ne, fe) != ne) { fclose(fe); return 1; }
        fclose(fe);
        loaded++;
        if (nv == 0) {
            printf("  %-26s | %9u cuts | %11llu checks | enc(>=%2dnm) vios=0 |  0.00 ms\n", EP[pi].rule, nv, 0ULL, EP[pi].min_enc);
            continue;
        }
        if (ne == 0) {
            printf("  %-26s | %9u cuts | %11llu checks | enc(>=%2dnm) vios=%u |  0.00 ms\n", EP[pi].rule, nv, 0ULL, EP[pi].min_enc, nv);
            tot_v += nv; continue;
        }
        int32_t ox = std::min(dx0, vdx0), oy = std::min(dy0, vdy0);
        int32_t gx = std::max<int32_t>(1, (int32_t)(((int64_t)std::max(dx1, vdx1) - ox) / CELL_NM + 2));
        int32_t gy = std::max<int32_t>(1, (int32_t)(((int64_t)std::max(dy1, vdy1) - oy) / CELL_NM + 2));
        size_t nc = (size_t)gx * (size_t)gy;
        std::vector<uint32_t> cnt(nc, 0);
        for (uint32_t i = 0; i < ne; ++i) {
            int64_t x0 = std::min(edges[i].x0, edges[i].x1), x1 = std::max(edges[i].x0, edges[i].x1);
            int64_t y0 = std::min(edges[i].y0, edges[i].y1), y1 = std::max(edges[i].y0, edges[i].y1);
            int cx0 = std::max(0, std::min(gx-1, host_floor_div(x0 - ox, CELL_NM)));
            int cx1 = std::max(0, std::min(gx-1, host_floor_div(x1 - ox, CELL_NM)));
            int cy0 = std::max(0, std::min(gy-1, host_floor_div(y0 - oy, CELL_NM)));
            int cy1 = std::max(0, std::min(gy-1, host_floor_div(y1 - oy, CELL_NM)));
            for (int cy=cy0; cy<=cy1; ++cy) for (int cx=cx0; cx<=cx1; ++cx) cnt[(size_t)cy*gx+cx]++;
        }
        std::vector<uint32_t> off(nc + 1, 0);
        for (size_t c = 0; c < nc; ++c) off[c + 1] = off[c] + cnt[c];
        std::vector<uint32_t> ce(std::max<size_t>(1, off[nc]), 0);
        auto cur = off;
        for (uint32_t i = 0; i < ne; ++i) {
            int64_t x0 = std::min(edges[i].x0, edges[i].x1), x1 = std::max(edges[i].x0, edges[i].x1);
            int64_t y0 = std::min(edges[i].y0, edges[i].y1), y1 = std::max(edges[i].y0, edges[i].y1);
            int cx0 = std::max(0, std::min(gx-1, host_floor_div(x0 - ox, CELL_NM)));
            int cx1 = std::max(0, std::min(gx-1, host_floor_div(x1 - ox, CELL_NM)));
            int cy0 = std::max(0, std::min(gy-1, host_floor_div(y0 - oy, CELL_NM)));
            int cy1 = std::max(0, std::min(gy-1, host_floor_div(y1 - oy, CELL_NM)));
            for (int cy=cy0; cy<=cy1; ++cy) for (int cx=cx0; cx<=cx1; ++cx) ce[cur[(size_t)cy*gx+cx]++] = i;
        }
        id<MTLBuffer> bv  = metal_buf_bytes(M.dev, vias.data(), vias.size()*sizeof(ViaBox), "enc.vias");
        id<MTLBuffer> be  = metal_buf_bytes(M.dev, edges.data(), edges.size()*sizeof(Edge), "enc.edges");
        id<MTLBuffer> bo  = metal_buf_bytes(M.dev, off.data(), off.size()*4, "enc.off");
        id<MTLBuffer> bce = metal_buf_bytes(M.dev, ce.data(), ce.size()*4, "enc.ce");
        id<MTLBuffer> bvo = metal_buf_len(M.dev, 4, "enc.vios");
        id<MTLBuffer> bpl = metal_buf_len(M.dev, 4, "enc.plo");
        id<MTLBuffer> bph = metal_buf_len(M.dev, 4, "enc.phi");
        *(uint32_t*)[bvo contents]=0; *(uint32_t*)[bpl contents]=0; *(uint32_t*)[bph contents]=0;
        struct { uint32_t nv; int32_t gx,gy,ox,oy,c,me,ee; } prm = {nv, gx, gy, ox, oy, CELL_NM, EP[pi].min_enc, EP[pi].eol_enc};

        auto t0 = std::chrono::high_resolution_clock::now();
        id<MTLCommandBuffer> cb = [M.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) { fprintf(stderr, "Metal ERROR: nil encoder in enclose\n"); return 1; }
        [enc setComputePipelineState:pso];
        [enc setBuffer:bv offset:0 atIndex:0]; [enc setBuffer:be offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2]; [enc setBuffer:bce offset:0 atIndex:3];
        [enc setBytes:&prm length:sizeof(prm) atIndex:4];
        [enc setBuffer:bvo offset:0 atIndex:5]; [enc setBuffer:bpl offset:0 atIndex:6]; [enc setBuffer:bph offset:0 atIndex:7];
        [enc dispatchThreads:MTLSizeMake(nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; metal_commit_check(cb, "run_enclose");
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

        uint32_t hv = *(uint32_t*)[bvo contents];
        uint64_t hc = ((uint64_t)(*(uint32_t*)[bph contents]) << 32) | *(uint32_t*)[bpl contents];
        printf("  %-26s | %9u cuts | %11llu checks | enc(>=%2dnm) vios=%u | %5.2f ms\n",
               EP[pi].rule, nv, (unsigned long long)hc, EP[pi].min_enc, hv, ms);
        tot_ms += ms; tot_c += hc; tot_v += hv;
    }
    if (loaded == 0) { fprintf(stderr, "ERROR: No matching via/metal pairs found (fail-closed)!\n"); return 1; }
    printf("==============================================================================\n");
    printf("  TOTAL (%d/9 rules): %llu 3D checks | Vios=%u | %.2f ms!\n", loaded, (unsigned long long)tot_c, tot_v, tot_ms);
    printf("  VERDICT: %s\n", tot_v == 0 ? "CLEAN (0 ENCLOSURE/FLOATING-VIA VIOLATIONS)" : "VIOLATIONS FOUND!");
    printf("==============================================================================\n");
    return tot_v == 0 ? 0 : 2;
}

struct BBox64 {
    int64_t x0 = LLONG_MAX, y0 = LLONG_MAX, x1 = LLONG_MIN, y1 = LLONG_MIN;
    bool valid() const { return x0 <= x1 && y0 <= y1; }
    void expand(int64_t x, int64_t y) {
        if (x < x0) x0 = x; if (x > x1) x1 = x;
        if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    void merge(const BBox64& o) { if (o.valid()) { expand(o.x0, o.y0); expand(o.x1, o.y1); } }
};
struct CellRef {
    std::string target;
    bool is_aref = false, reflect_x = false;
    double mag = 1.0, angle_deg = 0.0;
    int16_t cols = 1, rows = 1;
    int64_t x0 = 0, y0 = 0, x1 = 0, y1 = 0, x2 = 0, y2 = 0;
};
struct CellInfo {
    BBox64 local_bb;
    std::vector<CellRef> refs;
    std::vector<uint32_t> poly_indices;
    std::vector<uint32_t> guard_ring_polys;
    std::vector<BBox64> guard_ring_path_boxes;
    std::map<uint32_t, uint64_t> lhist;
    uint32_t local_og = 0, local_path_og_d0 = 0, local_ac = 0, local_badx = 0, local_bv = 0;
    bool has_guard_ring_mk = false;
};

static inline bool host_pt_in_poly_m(double px, double py, const PolyMeta& pm, const std::vector<Pt2i>& pts) {
    uint32_t n = pm.n_pts;
    if (n < 3) return false;
    uint32_t m = (pts[pm.pt_off].x == pts[pm.pt_off + n - 1].x &&
                  pts[pm.pt_off].y == pts[pm.pt_off + n - 1].y) ? (n - 1) : n;
    if (m < 3) return false;
    bool inside = false;
    for (uint32_t i = 0, j = m - 1; i < m; j = i++) {
        double xi = pts[pm.pt_off + i].x, yi = pts[pm.pt_off + i].y;
        double xj = pts[pm.pt_off + j].x, yj = pts[pm.pt_off + j].y;
        if (((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi))
            inside = !inside;
    }
    return inside;
}

static inline bool is_gf180_mask_layer_m(uint16_t l, uint16_t d) {
    switch (d) {
        case 0:
            switch (l) {
                case 0: case 5: case 12: case 21: case 22: case 24: case 30: case 31: case 32: case 33:
                case 34: case 35: case 36: case 37: case 38: case 40: case 41: case 42: case 46: case 49:
                case 55: case 62: case 63: case 75: case 81: case 178: case 183: case 184: case 185:
                case 204: case 210: case 220: case 226: case 227: case 241:
                    return true;
                default: return false;
            }
        case 1:  return (l == 96 || l == 112);
        case 3:  return (l == 34 || l == 36 || l == 42 || l == 46 || l == 81);
        case 4:  return (l == 22 || l == 30 || l == 34 || l == 36 || l == 42 || l == 46 || l == 81);
        case 5:
            switch (l) {
                case 24: case 34: case 36: case 42: case 46: case 80: case 81:
                case 100: case 108: case 110: case 111: case 115: case 116: case 117:
                case 118: case 119: case 122: case 123: case 124: case 125: case 127:
                case 137: case 151: case 152: case 166: case 167: case 173:
                    return true;
                default: return false;
            }
        case 7: case 8: return (l == 100);
        case 10: return (l == 22 || l == 30 || l == 34 || l == 36 || l == 42 || l == 46 || l == 81 || l == 117);
        case 11: case 12: case 13: case 14: case 15: return (l == 110);
        case 17: return (l == 11 || l == 13 || l == 86 || l == 88 || l == 128);
        case 39: return (l == 11);
        case 51: return (l == 153);
        default: return false;
    }
}

struct MetalPadPoly { uint32_t pt_off, n_pts; int32_t x0, y0, x1, y1; uint32_t is_box; };

static bool metal_extract_flat_pads(const char* gds_path, int64_t& out_dbu_pm,
                                    std::vector<MetalPadPoly>& out_polys, std::vector<Pt2i>& out_pts) {
    FILE* f = fopen(gds_path, "rb"); if (!f) return false;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    long ft = ftell(f); if (ft <= 0) { fclose(f); return false; }
    std::vector<uint8_t> buf((size_t)ft); fseek(f, 0, SEEK_SET);
    if (fread(buf.data(), 1, buf.size(), f) != buf.size()) { fclose(f); return false; }
    fclose(f);
    struct SC { std::vector<std::vector<Pt2i>> pads; std::vector<CellRef> refs; };
    std::unordered_map<std::string, SC> cells; std::unordered_set<std::string> all_c, ref_c;
    std::string cur_s; bool in_b = false, in_p = false, in_r = false, saw_end = false;
    CellRef cr; uint16_t cl = 0, cd = 0; out_dbu_pm = 1000;
    int32_t pw = 0, pbe = 0, pee = 0; int16_t ptype = 0; std::vector<Pt2i> ppts;
    size_t pos = 0, fsz = buf.size();
    while (pos + 4 <= fsz) {
        uint16_t rlen = rd_u16(buf.data() + pos); if (rlen < 4 || pos + rlen > fsz) return false;
        uint8_t rt = buf[pos + 2]; const uint8_t* p = buf.data() + pos + 4; size_t dl = rlen - 4;
        if (rt == 0x03 && dl >= 16) out_dbu_pm = llround(rd_real8(p + 8) * 1e12);
        else if (rt == 0x04) saw_end = true;
        else if (rt == 0x06) { cur_s.assign((const char*)p, strnlen((const char*)p, dl)); all_c.insert(cur_s); cells[cur_s]; }
        else if (rt == 0x08 || rt == 0x2D) { in_b = true; in_p = in_r = false; cl = cd = 0; }
        else if (rt == 0x09) { in_p = true; in_b = in_r = false; cl = cd = 0; pw = pbe = pee = 0; ptype = 0; ppts.clear(); }
        else if (rt == 0x0A || rt == 0x0B) { in_r = true; in_b = in_p = false; cr = CellRef{}; cr.is_aref = (rt == 0x0B); }
        else if (rt == 0x12 && in_r) { cr.target.assign((const char*)p, strnlen((const char*)p, dl)); ref_c.insert(cr.target); }
        else if (rt == 0x1A && in_r && dl >= 2) cr.reflect_x = (rd_u16(p) & 0x8000u) != 0;
        else if (rt == 0x1B && in_r && dl >= 8) cr.mag = rd_real8(p);
        else if (rt == 0x1C && in_r && dl >= 8) cr.angle_deg = rd_real8(p);
        else if (rt == 0x13 && in_r && dl >= 4) { cr.cols = rd_i16(p); cr.rows = rd_i16(p + 2); }
        else if (rt == 0x0D && (in_b || in_p) && dl >= 2) cl = (uint16_t)rd_i16(p);
        else if ((rt == 0x0E || rt == 0x2E) && (in_b || in_p) && dl >= 2) cd = (uint16_t)rd_i16(p);
        else if (rt == 0x0F && in_p && dl >= 4) pw = rd_i32(p);
        else if (rt == 0x21 && in_p && dl >= 2) ptype = rd_i16(p);
        else if (rt == 0x30 && in_p && dl >= 4) pbe = rd_i32(p);
        else if (rt == 0x31 && in_p && dl >= 4) pee = rd_i32(p);
        else if (rt == 0x10 && dl >= 8) {
            uint32_t np = (uint32_t)(dl / 8);
            if (in_b && cl == 37 && cd == 0 && np >= 3) {
                std::vector<Pt2i> poly; poly.reserve(np);
                for (uint32_t i = 0; i < np; ++i) poly.push_back({rd_i32(p + i*8), rd_i32(p + i*8 + 4)});
                cells[cur_s].pads.push_back(std::move(poly));
            } else if (in_p && cl == 37 && cd == 0 && np >= 2) {
                for (uint32_t i = 0; i < np; ++i) ppts.push_back({rd_i32(p + i*8), rd_i32(p + i*8 + 4)});
            } else if (in_r) {
                cr.x0 = rd_i32(p); cr.y0 = rd_i32(p + 4);
                if (np >= 2) { cr.x1 = rd_i32(p + 8); cr.y1 = rd_i32(p + 12); }
                if (np >= 3) { cr.x2 = rd_i32(p + 16); cr.y2 = rd_i32(p + 20); }
            }
        } else if (rt == 0x11) {
            if (in_p && cl == 37 && cd == 0 && ppts.size() >= 2 && pw != 0) {
                double hw = 0.5 * fabs((double)pw);
                double be = (ptype == 4) ? fabs((double)pbe) : ((ptype == 1 || ptype == 2) ? hw : 0.0);
                double ee = (ptype == 4) ? fabs((double)pee) : ((ptype == 1 || ptype == 2) ? hw : 0.0);
                for (size_t i = 0; i + 1 < ppts.size(); ++i) {
                    double dx = (double)ppts[i+1].x - ppts[i].x, dy = (double)ppts[i+1].y - ppts[i].y;
                    double len = sqrt(dx*dx + dy*dy); if (len <= 0.0) continue;
                    double tx = dx/len, ty = dy/len, nx = -ty*hw, ny = tx*hw;
                    double e0 = (i == 0) ? be : hw, e1 = (i + 2 == ppts.size()) ? ee : hw;
                    double sx0 = ppts[i].x - tx*e0, sy0 = ppts[i].y - ty*e0;
                    double sx1 = ppts[i+1].x + tx*e1, sy1 = ppts[i+1].y + ty*e1;
                    cells[cur_s].pads.push_back({
                        {(int32_t)llround(sx0 - nx), (int32_t)llround(sy0 - ny)},
                        {(int32_t)llround(sx1 - nx), (int32_t)llround(sy1 - ny)},
                        {(int32_t)llround(sx1 + nx), (int32_t)llround(sy1 + ny)},
                        {(int32_t)llround(sx0 + nx), (int32_t)llround(sy0 + ny)},
                    });
                }
            }
            if (in_r && !cr.target.empty()) cells[cur_s].refs.push_back(cr);
            in_b = in_p = in_r = false;
        }
        pos += rlen; if (saw_end) break;
    }
    if (!saw_end) return false;
    struct Xf { double a, b, c, d, tx, ty; };
    auto comp = [](const Xf& p, bool rx, double mag, double ang, double tx, double ty) -> Xf {
        double rad = ang * 3.14159265358979323846 / 180.0, cs = cos(rad), sn = sin(rad);
        double la = cs*mag, lb = -sn*(rx?-mag:mag), lc = sn*mag, ld = cs*(rx?-mag:mag);
        return { p.a*la + p.b*lc, p.a*lb + p.b*ld, p.c*la + p.d*lc, p.c*lb + p.d*ld, p.a*tx + p.b*ty + p.tx, p.c*tx + p.d*ty + p.ty };
    };
    double sc = (double)out_dbu_pm / 1000.0;
    bool depth_exceeded = false;
    std::function<void(const std::string&, const Xf&, int)> dfs = [&](const std::string& nm, const Xf& xf, int dep) {
        if (dep > 64) { depth_exceeded = true; return; }
        auto it = cells.find(nm); if (it == cells.end()) return;
        for (const auto& poly : it->second.pads) {
            uint32_t m = (uint32_t)poly.size();
            if (m >= 2 && poly[0].x == poly[m-1].x && poly[0].y == poly[m-1].y) m--;
            if (m < 3) continue;
            uint32_t off = (uint32_t)out_pts.size();
            int64_t x0 = LLONG_MAX, y0 = LLONG_MAX, x1 = LLONG_MIN, y1 = LLONG_MIN;
            for (uint32_t i = 0; i < m; ++i) {
                int64_t gx = llround((xf.a*poly[i].x + xf.b*poly[i].y + xf.tx) * sc);
                int64_t gy = llround((xf.c*poly[i].x + xf.d*poly[i].y + xf.ty) * sc);
                out_pts.push_back({(int32_t)gx, (int32_t)gy});
                x0 = std::min(x0, gx); x1 = std::max(x1, gx); y0 = std::min(y0, gy); y1 = std::max(y1, gy);
            }
            int64_t a2 = 0, ox = out_pts[off].x, oy = out_pts[off].y;
            for (uint32_t i = 0; i < m; ++i) {
                Pt2i p0 = out_pts[off+i], p1 = out_pts[off+((i+1)%m)];
                a2 += ((int64_t)p0.x - ox)*((int64_t)p1.y - oy) - ((int64_t)p1.x - ox)*((int64_t)p0.y - oy);
            }
            int64_t aa2 = llabs(a2);
            if (aa2 == 0 || x1 <= x0 || y1 <= y0) { out_pts.resize(off); continue; }
            out_polys.push_back({off, m, (int32_t)x0, (int32_t)y0, (int32_t)x1, (int32_t)y1, (aa2 == 2LL*(x1-x0)*(y1-y0)) ? 1u : 0u});
        }
        for (const auto& r : it->second.refs) {
            if (!r.is_aref || (r.cols <= 1 && r.rows <= 1)) dfs(r.target, comp(xf, r.reflect_x, r.mag, r.angle_deg, (double)r.x0, (double)r.y0), dep + 1);
            else if (r.cols > 0 && r.rows > 0) {
                double dxc = (double)(r.x1-r.x0)/r.cols, dyc = (double)(r.y1-r.y0)/r.cols, dxr = (double)(r.x2-r.x0)/r.rows, dyr = (double)(r.y2-r.y0)/r.rows;
                for (int ci=0; ci<r.cols; ++ci) for (int ri=0; ri<r.rows; ++ri)
                    dfs(r.target, comp(xf, r.reflect_x, r.mag, r.angle_deg, r.x0+ci*dxc+ri*dxr, r.y0+ci*dyc+ri*dyr), dep + 1);
            }
        }
    };
    Xf id{1,0,0,1,0,0};
    for (const auto& c : all_c) if (!ref_c.count(c)) dfs(c, id, 0);
    return !depth_exceeded;
}

static BBox64 transform_bb(const BBox64& bb, bool reflect_x, double mag, double angle_deg, int64_t tx, int64_t ty) {
    if (!bb.valid()) return {};
    int64_t xs[2] = {bb.x0, bb.x1}, ys[2] = {bb.y0, bb.y1};
    double rad = angle_deg * 3.14159265358979323846 / 180.0;
    double c = cos(rad), s = sin(rad);
    BBox64 out;
    for (int ix = 0; ix < 2; ++ix) for (int iy = 0; iy < 2; ++iy) {
        double x = (double)xs[ix] * mag, y = (reflect_x ? -(double)ys[iy] : (double)ys[iy]) * mag;
        out.expand(llround(x * c - y * s) + tx, llround(x * s + y * c) + ty);
    }
    return out;
}

static BBox64 compute_cell_bbox(const std::string& name, const std::unordered_map<std::string, CellInfo>& cells,
                                std::unordered_map<std::string, BBox64>& memo, std::unordered_set<std::string>& vis,
                                std::unordered_set<std::string>& reachable, uint32_t& ref_errs) {
    reachable.insert(name);
    auto mit = memo.find(name); if (mit != memo.end()) return mit->second;
    auto cit = cells.find(name);
    if (cit == cells.end()) { fprintf(stderr, "[Hierarchy FAIL] Undefined cell '%s'\n", name.c_str()); ref_errs++; return {}; }
    if (vis.count(name))    { fprintf(stderr, "[Hierarchy FAIL] Cyclic ref '%s'\n", name.c_str()); ref_errs++; return {}; }
    vis.insert(name);
    BBox64 bb = cit->second.local_bb;
    for (const auto& r : cit->second.refs) {
        BBox64 cbb = compute_cell_bbox(r.target, cells, memo, vis, reachable, ref_errs);
        if (!cbb.valid()) continue;
        if (!r.is_aref || (r.cols <= 1 && r.rows <= 1)) {
            bb.merge(transform_bb(cbb, r.reflect_x, r.mag, r.angle_deg, r.x0, r.y0));
        } else {
            double dxc = (r.cols > 0) ? ((double)(r.x1 - r.x0) / r.cols) : 0.0;
            double dyc = (r.cols > 0) ? ((double)(r.y1 - r.y0) / r.cols) : 0.0;
            double dxr = (r.rows > 0) ? ((double)(r.x2 - r.x0) / r.rows) : 0.0;
            double dyr = (r.rows > 0) ? ((double)(r.y2 - r.y0) / r.rows) : 0.0;
            int cs[2] = {0, std::max<int>(0, r.cols - 1)}, rs[2] = {0, std::max<int>(0, r.rows - 1)};
            for (int ci : cs) for (int ri : rs)
                bb.merge(transform_bb(cbb, r.reflect_x, r.mag, r.angle_deg, r.x0 + llround(ci*dxc + ri*dxr), r.y0 + llround(ci*dyc + ri*dyr)));
        }
    }
    vis.erase(name); memo[name] = bb; return bb;
}

static int run_gds(MetalCtx& M, int argc, char** argv) {
    const char* path = argv[2];
    std::string req_top, req_slot, cob_mask_path;
    bool ws_mode = false;
    for (int a = 3; a < argc; ++a) {
        std::string s = argv[a];
        if (s == "--top" && a + 1 < argc) req_top = argv[++a];
        else if (s == "--slot" && a + 1 < argc) { req_slot = argv[++a]; ws_mode = true; }
        else if (s == "--cob-mask" && a + 1 < argc) { cob_mask_path = argv[++a]; }
        else if (s == "--wafer-space") ws_mode = true;
    }
    auto t_start = std::chrono::high_resolution_clock::now();
    FILE* f = fopen(path, "rb"); if (!f) { perror("fopen"); return 1; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 1; }
    long ft = ftell(f);
    if (ft <= 0) { fprintf(stderr, "Empty or unreadable GDSII\n"); fclose(f); return 1; }
    size_t fsz = (size_t)ft; fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(fsz);
    if (fread(buf.data(), 1, fsz, f) != fsz) { fclose(f); return 1; }
    fclose(f);

    double dbu_m = 0.0; bool saw_units = false, saw_endlib = false, truncated = false;
    int64_t dbu_pm = 1000;
    std::vector<PolyMeta> all_polys; std::vector<Pt2i> pts;
    all_polys.reserve(1000000); pts.reserve(5000000);
    std::unordered_map<std::string, CellInfo> cells;
    std::unordered_set<std::string> all_c, ref_c;
    std::string last_s; bool in_b = false, in_p = false, in_r = false; uint16_t cl = 0, cd = 0;
    int32_t cur_pw = 0, cur_pt = 0, cur_be = 0, cur_ee = 0;
    std::vector<Pt2i> cur_ppts;
    uint32_t n_paths = 0;
    CellRef cur_ref;
    size_t pos = 0;
    while (pos < fsz) {
        if (pos + 4 > fsz) { truncated = true; break; }
        uint16_t rlen = rd_u16(buf.data() + pos); if (rlen < 4 || pos + rlen > fsz) { truncated = true; break; }
        uint8_t rt = buf[pos + 2]; const uint8_t* p = buf.data() + pos + 4; size_t dl = rlen - 4;
        if (rt == 0x03 && dl >= 16) { dbu_m = rd_real8(p + 8); saw_units = true; dbu_pm = llround(dbu_m * 1e12); }
        else if (rt == 0x04) { saw_endlib = true; }
        else if (rt == 0x06) { last_s.assign((const char*)p, strnlen((const char*)p, dl)); all_c.insert(last_s); cells[last_s]; }
        else if (rt == 0x08 || rt == 0x2D) { in_b = true; in_p = false; in_r = false; cl = cd = 0; }
        else if (rt == 0x09) { n_paths++; in_p = true; in_b = false; in_r = false; cl = cd = 0; cur_pw = cur_pt = cur_be = cur_ee = 0; cur_ppts.clear(); }
        else if (rt == 0x0A || rt == 0x0B) { in_r = true; in_b = false; in_p = false; cur_ref = CellRef{}; cur_ref.is_aref = (rt == 0x0B); }
        else if (rt == 0x12 && in_r) { cur_ref.target.assign((const char*)p, strnlen((const char*)p, dl)); ref_c.insert(cur_ref.target); }
        else if (rt == 0x1A && in_r && dl >= 2) { cur_ref.reflect_x = (rd_u16(p) & 0x8000u) != 0; }
        else if (rt == 0x1B && in_r && dl >= 8) { cur_ref.mag = rd_real8(p); }
        else if (rt == 0x1C && in_r && dl >= 8) { cur_ref.angle_deg = rd_real8(p); }
        else if (rt == 0x13 && in_r && dl >= 4) { cur_ref.cols = rd_i16(p); cur_ref.rows = rd_i16(p + 2); }
        else if (rt == 0x0D && (in_b || in_p) && dl >= 2) cl = (uint16_t)rd_i16(p);
        else if ((rt == 0x0E || rt == 0x2E) && (in_b || in_p) && dl >= 2) cd = (uint16_t)rd_i16(p);
        else if (rt == 0x0F && in_p && dl >= 4) cur_pw = rd_i32(p);
        else if (rt == 0x21 && in_p && dl >= 2) cur_pt = rd_i16(p);
        else if (rt == 0x30 && in_p && dl >= 4) cur_be = rd_i32(p);
        else if (rt == 0x31 && in_p && dl >= 4) cur_ee = rd_i32(p);
        else if (rt == 0x10 && in_b && dl >= 8) {
            uint32_t np = (uint32_t)(dl / 8), off = (uint32_t)pts.size();
            CellInfo& ci = cells[last_s];
            for (uint32_t i = 0; i < np; ++i) {
                int32_t vx = rd_i32(p+i*8), vy = rd_i32(p+i*8+4);
                pts.push_back({vx, vy}); ci.local_bb.expand(vx, vy);
            }
            uint32_t pidx = (uint32_t)all_polys.size();
            ci.poly_indices.push_back(pidx);
            all_polys.push_back({off, (uint16_t)std::min<uint32_t>(np, 65535), cl, cd, 0});
            if (cl == 167 && cd == 5) { ci.has_guard_ring_mk = true; ci.guard_ring_polys.push_back(pidx); }
            ci.lhist[((uint32_t)cl << 16) | cd]++;
        } else if (rt == 0x10 && in_p && dl >= 8) {
            uint32_t np = (uint32_t)(dl / 8);
            for (uint32_t i = 0; i < np; ++i) cur_ppts.push_back({rd_i32(p+i*8), rd_i32(p+i*8+4)});
        } else if (rt == 0x10 && in_r && dl >= 8) {
            uint32_t np = (uint32_t)(dl / 8);
            cur_ref.x0 = rd_i32(p); cur_ref.y0 = rd_i32(p+4);
            if (np >= 2) { cur_ref.x1 = rd_i32(p+8); cur_ref.y1 = rd_i32(p+12); }
            if (np >= 3) { cur_ref.x2 = rd_i32(p+16); cur_ref.y2 = rd_i32(p+20); }
        } else if (rt == 0x11) {
            if (in_p && !cur_ppts.empty()) {
                CellInfo& ci = cells[last_s];
                int64_t aw = llabs((int64_t)cur_pw), hw = aw / 2;
                int64_t bgn_ext = (cur_pt == 4) ? llabs((int64_t)cur_be) : ((cur_pt == 1 || cur_pt == 2) ? hw : 0LL);
                int64_t end_ext = (cur_pt == 4) ? llabs((int64_t)cur_ee) : ((cur_pt == 1 || cur_pt == 2) ? hw : 0LL);
                BBox64 path_bb;
                uint32_t& og_dst = (cd == 0) ? ci.local_path_og_d0 : ci.local_og;
                if (is_gf180_mask_layer_m(cl, cd) && dbu_pm > 0) {
                    if (((aw * dbu_pm) % 10000LL) != 0 || ((bgn_ext * dbu_pm) % 5000LL) != 0 || ((end_ext * dbu_pm) % 5000LL) != 0)
                        og_dst++;
                }
                if (cd == 0 && (cl == 33 || cl == 35 || cl == 38 || cl == 40 || cl == 41)) ci.local_bv++;
                for (size_t i = 0; i < cur_ppts.size(); ++i) {
                    int64_t vx = cur_ppts[i].x, vy = cur_ppts[i].y;
                    if (is_gf180_mask_layer_m(cl, cd) && dbu_pm > 0 && (((vx*dbu_pm)%5000LL)!=0 || ((vy*dbu_pm)%5000LL)!=0))
                        og_dst++;
                    if (cur_ppts.size() == 1) {
                        int64_t pad = std::max(hw, std::max(bgn_ext, end_ext));
                        BBox64 seg_bb;
                        seg_bb.expand(vx - pad, vy - pad); seg_bb.expand(vx + pad, vy + pad);
                        path_bb.merge(seg_bb);
                        if (cl == 167 && cd == 5) ci.guard_ring_path_boxes.push_back(seg_bb);
                    } else if (i + 1 < cur_ppts.size()) {
                        int64_t nx = cur_ppts[i+1].x, ny = cur_ppts[i+1].y;
                        int64_t dx = nx - vx, dy = ny - vy, adx = llabs(dx), ady = llabs(dy);
                        if (is_gf180_mask_layer_m(cl, cd)) {
                            if (adx != 0 && ady != 0 && adx != ady) ci.local_ac++;
                            else if (adx != 0 && adx == ady && aw > 0 && dbu_pm > 0) {
                                int64_t doff = llround((double)aw * 0.5 / 1.4142135623730951);
                                if ((((vx + doff) * dbu_pm) % 5000LL) != 0 || (((vy + doff) * dbu_pm) % 5000LL) != 0)
                                    og_dst++;
                            }
                        }
                        int64_t px = (dy == 0) ? 0 : hw, py = (dx == 0) ? 0 : hw;
                        int64_t tx0 = (i == 0 && dx != 0) ? bgn_ext : 0, ty0 = (i == 0 && dy != 0) ? bgn_ext : 0;
                        int64_t tx1 = (i + 2 == cur_ppts.size() && dx != 0) ? end_ext : 0, ty1 = (i + 2 == cur_ppts.size() && dy != 0) ? end_ext : 0;
                        BBox64 seg_bb;
                        seg_bb.expand(vx - px - tx0, vy - py - ty0); seg_bb.expand(vx + px + tx0, vy + py + ty0);
                        seg_bb.expand(nx - px - tx1, ny - py - ty1); seg_bb.expand(nx + px + tx1, ny + py + ty1);
                        path_bb.merge(seg_bb);
                        if (cl == 167 && cd == 5) ci.guard_ring_path_boxes.push_back(seg_bb);
                    }
                }
                ci.local_bb.merge(path_bb);
                if (cl == 167 && cd == 5) ci.has_guard_ring_mk = true;
                ci.lhist[((uint32_t)cl << 16) | cd]++;
            } else if (in_r && !cur_ref.target.empty()) {
                CellInfo& ci = cells[last_s];
                if (dbu_pm > 0) {
                    if (((cur_ref.x0 * dbu_pm) % 5000LL) != 0 || ((cur_ref.y0 * dbu_pm) % 5000LL) != 0) ci.local_og++;
                    if (cur_ref.is_aref) {
                        if (cur_ref.cols <= 0 || cur_ref.rows <= 0) ci.local_badx++;
                        else {
                            int64_t cmod = (int64_t)cur_ref.cols * 5000LL, rmod = (int64_t)cur_ref.rows * 5000LL;
                            if ((((cur_ref.x1-cur_ref.x0)*dbu_pm)%cmod)!=0 || (((cur_ref.y1-cur_ref.y0)*dbu_pm)%cmod)!=0 ||
                                (((cur_ref.x2-cur_ref.x0)*dbu_pm)%rmod)!=0 || (((cur_ref.y2-cur_ref.y0)*dbu_pm)%rmod)!=0)
                                ci.local_og++;
                        }
                    }
                }
                if (fabs(cur_ref.mag - 1.0) > 1e-9) ci.local_badx++;
                double rem90 = fmod(fabs(cur_ref.angle_deg), 90.0);
                if (rem90 > 1e-6 && fabs(rem90 - 90.0) > 1e-6) ci.local_badx++;
                ci.refs.push_back(cur_ref);
            }
            in_b = false; in_p = false; in_r = false;
        }
        pos += rlen;
        if (saw_endlib) break;
    }
    if (truncated || !saw_endlib || !saw_units || dbu_pm <= 0 || (all_polys.empty() && n_paths == 0)) {
        fprintf(stderr, "ERROR: Corrupt, truncated, or empty GDSII stream!\n");
        return 1;
    }
    std::vector<std::string> tops;
    for (const auto& c : all_c) if (!ref_c.count(c)) tops.push_back(c);
    std::sort(tops.begin(), tops.end());
    std::string det_top = (!req_top.empty() && cells.count(req_top)) ? req_top : (tops.empty() ? last_s : tops[0]);
    std::unordered_map<std::string, BBox64> bb_memo; std::unordered_set<std::string> bb_vis, reachable;
    uint32_t ref_errs = 0;
    BBox64 top_bb = compute_cell_bbox(det_top, cells, bb_memo, bb_vis, reachable, ref_errs);

    auto pt_in_cell_gr_m = [&](const CellInfo& ci, double px, double py) -> bool {
        for (uint32_t gp : ci.guard_ring_polys)
            if (host_pt_in_poly_m(px, py, all_polys[gp], pts)) return true;
        for (const auto& gb : ci.guard_ring_path_boxes)
            if (px >= gb.x0 && px <= gb.x1 && py >= gb.y0 && py <= gb.y1) return true;
        return false;
    };
    std::unordered_set<std::string> gr_child_cells;
    for (int hop = 0; hop < 32; ++hop) {
        std::unordered_map<std::string, uint32_t> gr_in_cnt, gr_tot_cnt;
        for (const auto& cname : reachable) {
            auto it = cells.find(cname); if (it == cells.end()) continue;
            const CellInfo& ci = it->second;
            bool parent_is_gr = (gr_child_cells.count(cname) > 0);
            for (const auto& ref : ci.refs) {
                gr_tot_cnt[ref.target]++;
                if (parent_is_gr) { gr_in_cnt[ref.target]++; continue; }
                if (!ci.has_guard_ring_mk) continue;
                auto mit = bb_memo.find(ref.target);
                bool has_bb = (mit != bb_memo.end() && mit->second.valid());
                auto inst_in = [&](int64_t tx, int64_t ty) -> bool {
                    if (!has_bb) return pt_in_cell_gr_m(ci, (double)tx, (double)ty);
                    BBox64 tbb = transform_bb(mit->second, ref.reflect_x, ref.mag, ref.angle_deg, tx, ty);
                    double xs4[4] = {(double)tbb.x0, (double)tbb.x1, (double)tbb.x0, (double)tbb.x1};
                    double ys4[4] = {(double)tbb.y0, (double)tbb.y0, (double)tbb.y1, (double)tbb.y1};
                    for (int c4 = 0; c4 < 4; ++c4) if (!pt_in_cell_gr_m(ci, xs4[c4], ys4[c4])) return false;
                    return true;
                };
                bool all_in = true;
                if (!ref.is_aref || (ref.cols <= 1 && ref.rows <= 1)) all_in = inst_in(ref.x0, ref.y0);
                else if (ref.cols > 0 && ref.rows > 0) {
                    double dxc = (double)(ref.x1 - ref.x0) / ref.cols, dyc = (double)(ref.y1 - ref.y0) / ref.cols;
                    double dxr = (double)(ref.x2 - ref.x0) / ref.rows, dyr = (double)(ref.y2 - ref.y0) / ref.rows;
                    int cs[2] = {0, ref.cols - 1}, rs[2] = {0, ref.rows - 1};
                    for (int ci_i : cs) for (int ri_i : rs)
                        if (!inst_in(ref.x0 + llround(ci_i*dxc + ri_i*dxr), ref.y0 + llround(ci_i*dyc + ri_i*dyr))) all_in = false;
                } else all_in = false;
                if (all_in) gr_in_cnt[ref.target]++;
            }
        }
        size_t prev_sz = gr_child_cells.size();
        for (const auto& kv : gr_in_cnt) if (kv.second > 0 && kv.second == gr_tot_cnt[kv.first]) gr_child_cells.insert(kv.first);
        if (gr_child_cells.size() == prev_sz) break;
    }

    std::unordered_set<std::string> io_pdk_descendants, non_io_reachable;
    {
        std::vector<std::string> q;
        for (const auto& cname : reachable) {
            if (cname.rfind("gf180mcu_fd_io__", 0) == 0) {
                io_pdk_descendants.insert(cname);
                q.push_back(cname);
            }
        }
        for (size_t qi = 0; qi < q.size(); ++qi) {
            auto itc = cells.find(q[qi]);
            if (itc == cells.end()) continue;
            for (const auto& r : itc->second.refs) {
                if (io_pdk_descendants.insert(r.target).second) q.push_back(r.target);
            }
        }
        std::vector<std::string> nq;
        if (!det_top.empty() && det_top.rfind("gf180mcu_fd_io__", 0) != 0) {
            non_io_reachable.insert(det_top);
            nq.push_back(det_top);
        }
        for (size_t qi = 0; qi < nq.size(); ++qi) {
            auto itc = cells.find(nq[qi]);
            if (itc == cells.end()) continue;
            for (const auto& r : itc->second.refs) {
                if (r.target.rfind("gf180mcu_fd_io__", 0) == 0) continue;
                if (non_io_reachable.insert(r.target).second) nq.push_back(r.target);
            }
        }
    }

    std::vector<PolyMeta> polys; polys.reserve(all_polys.size());
    std::map<uint32_t, uint64_t> lhist;
    uint32_t sref_og = 0, path_ac = 0, bad_x = 0, path_bv = 0;
    for (const auto& cname : reachable) {
        auto it = cells.find(cname); if (it == cells.end()) continue;
        const CellInfo& ci = it->second;
        bool is_pdk_cor = ws_mode && io_pdk_descendants.count(cname) && !non_io_reachable.count(cname) &&
                          (cname == "3LM_METAL_RAIL" || cname == "POWER_RAIL_COR" ||
                           cname == "POWER_RAIL_COR_0" || cname == "POWER_RAIL_COR_1");
        sref_og += ci.local_og + (is_pdk_cor ? 0u : ci.local_path_og_d0); path_ac += ci.local_ac; bad_x += ci.local_badx; path_bv += ci.local_bv;
        for (const auto& kv : ci.lhist) lhist[kv.first] += kv.second;
        for (uint32_t pi : ci.poly_indices) {
            PolyMeta pm = all_polys[pi];
            uint16_t pf = (is_pdk_cor && pm.dtype == 0) ? 2u : 0u;
            if ((ci.has_guard_ring_mk || gr_child_cells.count(cname)) && pm.dtype == 0 &&
                (pm.layer == 33 || pm.layer == 35 || pm.layer == 38 || pm.layer == 40 || pm.layer == 41) &&
                pm.n_pts >= 3) {
                bool in_gr = (gr_child_cells.count(cname) > 0);
                if (!in_gr) {
                    int64_t vx0 = LLONG_MAX, vy0 = LLONG_MAX, vx1 = LLONG_MIN, vy1 = LLONG_MIN;
                    for (uint32_t k = 0; k < pm.n_pts; ++k) {
                        int64_t x = pts[pm.pt_off + k].x, y = pts[pm.pt_off + k].y;
                        if (x < vx0) vx0 = x; if (x > vx1) vx1 = x;
                        if (y < vy0) vy0 = y; if (y > vy1) vy1 = y;
                    }
                    double vcx = 0.5 * (double)(vx0 + vx1), vcy = 0.5 * (double)(vy0 + vy1);
                    for (uint32_t gp : ci.guard_ring_polys)
                        if (host_pt_in_poly_m(vcx, vcy, all_polys[gp], pts)) { in_gr = true; break; }
                    if (!in_gr)
                        for (const auto& gb : ci.guard_ring_path_boxes)
                            if (vcx >= gb.x0 && vcx <= gb.x1 && vcy >= gb.y0 && vcy <= gb.y1) { in_gr = true; break; }
                }
                if (in_gr) pf |= 1u;
            }
            pm.flags = pf;
            polys.push_back(pm);
        }
    }

    uint32_t ws_errs = ref_errs;
    auto lcnt = [&](uint16_t l, uint16_t d) { auto it = lhist.find(((uint32_t)l << 16) | d); return it == lhist.end() ? 0ULL : it->second; };
    if (!top_bb.valid()) { fprintf(stderr, "[CheckSize FAIL] Empty/invalid top bbox\n"); ws_errs++; }
    if (!req_top.empty() && (tops.size() != 1 || tops[0] != req_top)) {
        fprintf(stderr, "[CheckTopLevel FAIL] Expected '%s', found %zu\n", req_top.c_str(), tops.size()); ws_errs++;
    } else if (req_top.empty() && ws_mode && tops.size() != 1) {
        fprintf(stderr, "[CheckTopLevel FAIL] Expected 1 top cell, found %zu\n", tops.size()); ws_errs++;
    }
    if (ws_mode) {
        if (dbu_pm != 1000) { fprintf(stderr, "[CheckSize FAIL] DBU != 1nm\n"); ws_errs++; }
        if (top_bb.valid() && (top_bb.x0 != 0 || top_bb.y0 != 0)) { fprintf(stderr, "[CheckSize FAIL] Origin != (0,0)\n"); ws_errs++; }
        if (lcnt(82, 0) > 0 || lcnt(53, 0) > 0 || lcnt(24, 0) > 0 || lcnt(96, 1) > 0 || lcnt(96, 0) > 0) {
            fprintf(stderr, "[Layer FAIL] Forbidden wafer.space layer present\n"); ws_errs++;
        }
        if (lcnt(167, 5) == 0) { fprintf(stderr, "[Layer FAIL] Missing GUARD_RING_MK (167/5)\n"); ws_errs++; }
        if (!req_slot.empty() && top_bb.valid()) {
            int64_t ew_pm = 0, eh_pm = 0;
            if      (req_slot == "1x1")     { ew_pm = 3932000000LL; eh_pm = 5122000000LL; }
            else if (req_slot == "1x0p5")   { ew_pm = 3932000000LL; eh_pm = 2531000000LL; }
            else if (req_slot == "0p5x1")   { ew_pm = 1936000000LL; eh_pm = 5122000000LL; }
            else if (req_slot == "0p5x0p5") { ew_pm = 1936000000LL; eh_pm = 2531000000LL; }
            else { fprintf(stderr, "[CheckSize FAIL] Unknown slot '%s'\n", req_slot.c_str()); ws_errs++; }
            if (ew_pm > 0 && ((top_bb.x1 - top_bb.x0) * dbu_pm != ew_pm || (top_bb.y1 - top_bb.y0) * dbu_pm != eh_pm)) {
                fprintf(stderr, "[CheckSize FAIL] Exact die size mismatch for slot %s\n", req_slot.c_str()); ws_errs++;
            }
        }
    }
    double parse_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_start).count();

    uint32_t h_za = 0, h_og = 0, h_ac = 0, h_bv = 0;
    double gpu_ms = 0.0;
    if (!polys.empty()) {
        id<MTLComputePipelineState> pso = M.pipe("gds_audit_kernel");
        id<MTLBuffer> bp = metal_buf_bytes(M.dev, polys.data(), polys.size()*sizeof(PolyMeta), "gds.polys");
        id<MTLBuffer> bx = metal_buf_bytes(M.dev, pts.data(), pts.size()*sizeof(Pt2i), "gds.pts");
        id<MTLBuffer> bc = metal_buf_len(M.dev, 16, "gds.cnt");
        memset([bc contents], 0, 16);
        struct { uint32_t np, pad; int64_t dbu_pm; } prm = {(uint32_t)polys.size(), 0, dbu_pm};

        auto t0 = std::chrono::high_resolution_clock::now();
        id<MTLCommandBuffer> cb = [M.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) { fprintf(stderr, "Metal ERROR: nil encoder in gds\n"); return 1; }
        [enc setComputePipelineState:pso];
        [enc setBuffer:bp offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
        [enc setBytes:&prm length:sizeof(prm) atIndex:2]; [enc setBuffer:bc offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(polys.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; metal_commit_check(cb, "run_gds");
        gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        uint32_t* hc = (uint32_t*)[bc contents];
        h_za = hc[0]; h_og = hc[1]; h_ac = hc[2]; h_bv = hc[3];
    }
    double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_start).count();
    h_og += sref_og;
    h_ac += path_ac + bad_x;
    h_bv += path_bv;

    uint32_t cob_errs = 0, cob_pads = 0;
    if (!cob_mask_path.empty()) {
        int64_t mdbu = 1000, cdbu = 1000;
        std::vector<MetalPadPoly> mpolys, cpolys; std::vector<Pt2i> mpts, cpts;
        if (!metal_extract_flat_pads(cob_mask_path.c_str(), mdbu, mpolys, mpts) || mpolys.empty()) {
            fprintf(stderr, "[CheckPadMask FAIL] Cannot read CoB mask %s\n", cob_mask_path.c_str()); ws_errs++;
        } else if (!metal_extract_flat_pads(path, cdbu, cpolys, cpts)) {
            fprintf(stderr, "[CheckPadMask FAIL] Failed to flatten PAD(37/0)\n"); ws_errs++;
        } else {
            cob_pads = (uint32_t)mpolys.size();
            if (cpolys.empty()) { cob_errs = cob_pads; }
            else {
                id<MTLComputePipelineState> pcob = M.pipe("cob_mask_kernel");
                id<MTLBuffer> bmp = metal_buf_bytes(M.dev, mpolys.data(), mpolys.size()*sizeof(MetalPadPoly), "cob.mp");
                id<MTLBuffer> bmx = metal_buf_bytes(M.dev, mpts.data(), std::max<size_t>(1, mpts.size())*sizeof(Pt2i), "cob.mx");
                id<MTLBuffer> bcp = metal_buf_bytes(M.dev, cpolys.data(), cpolys.size()*sizeof(MetalPadPoly), "cob.cp");
                id<MTLBuffer> bcx = metal_buf_bytes(M.dev, cpts.data(), std::max<size_t>(1, cpts.size())*sizeof(Pt2i), "cob.cx");
                id<MTLBuffer> bu  = metal_buf_len(M.dev, 8, "cob.u"); memset([bu contents], 0, 8);
                uint32_t cnts[2] = {cob_pads, (uint32_t)cpolys.size()};
                id<MTLCommandBuffer> cb = [M.q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pcob];
                [enc setBuffer:bmp offset:0 atIndex:0]; [enc setBuffer:bmx offset:0 atIndex:1];
                [enc setBuffer:bcp offset:0 atIndex:2]; [enc setBuffer:bcx offset:0 atIndex:3];
                [enc setBytes:cnts length:8 atIndex:4]; [enc setBuffer:bu offset:0 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(cob_pads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; metal_commit_check(cb, "cob_mask");
                uint32_t* hbu = (uint32_t*)[bu contents];
                cob_errs = hbu[0];
                if (hbu[1] > 0) {
                    fprintf(stderr, "[CheckPadMask ERROR] CoB mask complexity exceeded GPU fixed buffer (%u overflowed)\n", hbu[1]);
                    return 1;
                }
            }
            if (cob_errs > 0) {
                fprintf(stderr, "[CheckPadMask FAIL] %u/%u CoB mask pads uncovered\n", cob_errs, cob_pads);
                ws_errs += cob_errs;
            }
        }
    }

    printf("==============================================================================\n");
    printf("  IronGPU-GDSAudit (Apple Silicon Metal): ZERO-DEP RAW GDSII AUDITOR\n");
    printf("  GPU Device: %s (Unified Memory)\n", [[M.dev name] UTF8String]);
    printf("  Raw GDSII:  %.1f MB | DBU=%.3f nm | %zu polys | %u paths | Top: %s | CoBMask=%u/%u (ws_errs=%u)\n",
           fsz/1e6, dbu_pm/1000.0, polys.size(), n_paths, det_top.c_str(), cob_pads - cob_errs, cob_pads, ws_errs);
    printf("  Timings:    Disk+Parse=%.1f ms | Metal GPU=%.3f ms | TOTAL=%.1f ms!\n", parse_ms, gpu_ms, tot_ms);
    printf("  [1] Zero-Area: %u | [2] Off-Grid 5nm: %u | [3] Non-45/Xform: %u | [4] Bad Via: %u\n", h_za, h_og, h_ac, h_bv);
    printf("==============================================================================\n");
    return (ws_errs == 0 && h_za == 0 && h_og == 0 && h_ac == 0 && h_bv == 0) ? 0 : 2;
}

static int run_extract(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s extract <chip_top.gds> <out_dir> [--top CELL] [--antenna3d OUT.bin] [--metal-top 11] [--threads N] [--quiet]\n", argv[0]);
        return 1;
    }
    irongpu::gf180::ExtractOptions opt;
    opt.gds_path = argv[2];
    opt.out_dir  = argv[3];
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--top" && i + 1 < argc) opt.top_cell = argv[++i];
        else if (a == "--antenna3d" && i + 1 < argc) opt.antenna3d_path = argv[++i];
        else if (a == "--metal-top" && i + 1 < argc) {
            int mt = std::atoi(argv[++i]);
            if (mt != 6 && mt != 9 && mt != 11 && mt != 30) {
                fprintf(stderr, "Invalid --metal-top %d (must be 6, 9, 11, or 30)\n", mt);
                return 1;
            }
            opt.metal_top = (uint32_t)mt;
        }
        else if (a == "--threads" && i + 1 < argc) opt.num_threads = std::atoi(argv[++i]);
        else if (a == "--quiet" || a == "-q") opt.quiet = true;
        else { fprintf(stderr, "Unknown argument: %s\n", a.c_str()); return 1; }
    }
    auto st = irongpu::gf180::run_gf180_extract(opt);
    if (!st.ok) { fprintf(stderr, "[IronGPU-Extract ERROR] %s\n", st.error.c_str()); return 1; }
    return 0;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc >= 2 && std::string(argv[1]) == "extract") {
            return run_extract(argc, argv);
        }
        if (argc < 3) {
            printf("Usage:\n"
                   "  %s extract    <chip_top.gds> <out_dir> [--top NAME] [--antenna3d OUT.bin] [--metal-top 11]\n"
                   "  %s gds        <chip_top.gds> [--top NAME] [--slot SLOT] [--cob-mask MASK.gds] [--wafer-space]\n"
                   "  %s drc        <edges_dir> [--require-all-layers]\n"
                   "  %s drc_engine <deck_file> <layers_dir> [--vias-dir DIR] [--allow-missing-layers]\n"
                   "  %s viadrc     <vias_dir> [--require-all-layers]\n"
                   "  %s enclose    <vias_dir> <edges_dir> [--require-all-layers]\n"
                   "  %s density    <edges_dir> [--official-only]\n"
                   "  %s antenna    <antenna_v2.bin>\n"
                   "  %s antenna3d  <antenna_3d.bin>\n"
                   "  %s lvs        <lvs.bin>\n",
                   argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
            return 1;
        }
        MetalCtx M = init_metal();
        std::string mode = argv[1];
        bool require_all = false;
        for (int a = 3; a < argc; ++a) if (std::string(argv[a]) == "--require-all-layers") require_all = true;
        if (mode == "lvs")        return run_lvs(M, argv[2]);
        if (mode == "antenna")    return run_antenna(M, argv[2]);
        if (mode == "antenna3d")  return run_antenna3d(M, argv[2]);
        if (mode == "density")    return run_density(M, argc, argv);
        if (mode == "drc_engine") return run_drc_engine(M, argc, argv);
        if (mode == "drc")        return run_drc(M, argv[2], require_all);
        if (mode == "viadrc")     return run_viadrc(M, argv[2], require_all);
        if (mode == "enclose") {
            if (argc < 4) { fprintf(stderr, "Usage: %s enclose <vias_dir> <edges_dir> [--require-all-layers]\n", argv[0]); return 1; }
            return run_enclose(M, argv[2], argv[3], require_all);
        }
        if (mode == "gds")        return run_gds(M, argc, argv);
        fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
        return 1;
    }
}
