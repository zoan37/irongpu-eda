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
#include <algorithm>
#include <chrono>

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

inline float pt_seg_dist2_f(float px, float py, float x0, float y0, float x1, float y1) {
    float vx = x1 - x0, vy = y1 - y0;
    float len2 = vx * vx + vy * vy;
    float t = (len2 > 0.0f) ? clamp(((px - x0) * vx + (py - y0) * vy) / len2, 0.0f, 1.0f) : 0.0f;
    float dx = px - (x0 + t * vx), dy = py - (y0 + t * vy);
    return dx * dx + dy * dy;
}

inline float seg_seg_dist2_local(Edge a, Edge b) {
    // Shift to a's origin so float32 has sub-picometer precision!
    float ax0 = 0.0f, ay0 = 0.0f;
    float ax1 = (float)((long)a.x1 - a.x0), ay1 = (float)((long)a.y1 - a.y0);
    float bx0 = (float)((long)b.x0 - a.x0), by0 = (float)((long)b.y0 - a.y0);
    float bx1 = (float)((long)b.x1 - a.x0), by1 = (float)((long)b.y1 - a.y0);
    float o1 = ax1 * by0 - ay1 * bx0;
    float o2 = ax1 * by1 - ay1 * bx1;
    float o3 = (bx1 - bx0) * (ay0 - by0) - (by1 - by0) * (ax0 - bx0);
    float o4 = (bx1 - bx0) * (ay1 - by0) - (by1 - by0) * (ax1 - bx0);
    if (((o1 > 0.0f && o2 < 0.0f) || (o1 < 0.0f && o2 > 0.0f)) &&
        ((o3 > 0.0f && o4 < 0.0f) || (o3 < 0.0f && o4 > 0.0f))) return 0.0f;
    float d0 = pt_seg_dist2_f(ax0, ay0, bx0, by0, bx1, by1);
    float d1 = pt_seg_dist2_f(ax1, ay1, bx0, by0, bx1, by1);
    float d2 = pt_seg_dist2_f(bx0, by0, ax0, ay0, ax1, ay1);
    float d3 = pt_seg_dist2_f(bx1, by1, ax0, ay0, ax1, ay1);
    return min(min(d0, d1), min(d2, d3));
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
                    if (a.dir == 0 && b.dir == 2) {
                        pairs++;
                        long bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                        if (min(ax1, bx1) <= max(ax0, bx0)) continue;
                        long dy = (long)b.y0 - ay0;
                        if (dy > 0 && dy < P.min_w) hit_w = true;
                        else if (dy < 0 && (-dy) < P.min_s) hit_s = true;
                    } else if (a.dir == 3 && b.dir == 1) {
                        pairs++;
                        long by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                        if (min(ay1, by1) <= max(ay0, by0)) continue;
                        long dx = (long)b.x0 - ax0;
                        if (dx > 0 && dx < P.min_w) hit_w = true;
                        else if (dx < 0 && (-dx) < P.min_s) hit_s = true;
                    } else if (a.dir == 4 && b.dir == 4 && ej > ei) {
                        float adx = (float)((long)a.x1 - a.x0), ady = (float)((long)a.y1 - a.y0);
                        float bdx = (float)((long)b.x1 - b.x0), bdy = (float)((long)b.y1 - b.y0);
                        if (ady * bdy + adx * bdx < 0.0f) {
                            pairs++;
                            bool shared = (a.x0 == b.x0 && a.y0 == b.y0) || (a.x0 == b.x1 && a.y0 == b.y1) ||
                                          (a.x1 == b.x0 && a.y1 == b.y0) || (a.x1 == b.x1 && a.y1 == b.y1);
                            if (!shared) {
                                float mx = 0.5f * ((float)((long)b.x0 - a.x0) + (float)((long)b.x1 - a.x0));
                                float my = 0.5f * ((float)((long)b.y0 - a.y0) + (float)((long)b.y1 - a.y0));
                                float side = -ady * mx + adx * my;
                                float d2 = seg_seg_dist2_local(a, b);
                                if (side > 0.0f && d2 < (float)min_w2) hit_w = true;
                                else if (side < 0.0f && d2 < (float)min_s2) hit_s = true;
                            }
                        }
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
    if (w > 10000 || h > 10000) return;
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
                if (((long)b.x1 - b.x0) > 10000 || ((long)b.y1 - b.y0) > 10000) continue;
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
    if (((long)v.x1 - v.x0) > 10000 || ((long)v.y1 - v.y0) > 10000) return;

    uint checks = 0;

    // Phase 1: Exact nearest-edge-to-the-right containment proof (catches floating vias & holes!)
    long mx2 = (long)v.x0 + (long)v.x1; // 2 * mx
    long my_i = ((long)v.y0 + (long)v.y1) / 2;
    int cy_mid = m_floor_div(my_i - P.oy, P.cell_nm);
    int cx_start = m_floor_div((mx2 / 2) - P.ox, P.cell_nm);
    bool inside_metal = false;

    if (cy_mid >= 0 && cy_mid < P.gy && cx_start < P.gx) {
        if (cx_start < 0) cx_start = 0;
        bool found = false;
        float best_dx = 1e30f; // distance to right of mx = mx2/2
        bool best_up = false;

        for (int cx = cx_start; cx < P.gx; ++cx) {
            uint cid = (uint)(cy_mid * P.gx + cx);
            uint s = cell_off[cid], e = cell_off[cid + 1];
            for (uint k = s; k < e; ++k) {
                Edge ed = edges[cell_edges[k]];
                if (ed.y0 == ed.y1) continue;
                long ey_lo = min(ed.y0, ed.y1), ey_hi = max(ed.y0, ed.y1);
                if (my_i < ey_lo || my_i >= ey_hi) continue;
                checks++;
                float dx_hit;
                if (ed.x0 == ed.x1) {
                    dx_hit = 0.5f * (float)(2L * (long)ed.x0 - mx2);
                } else {
                    float t = ((float)(my_i - ed.y0) + 0.5f) / (float)((long)ed.y1 - ed.y0);
                    float x_rel = (float)((long)ed.x0 - (mx2 / 2)) + t * (float)((long)ed.x1 - ed.x0);
                    dx_hit = x_rel - ((mx2 & 1L) ? 0.5f : 0.0f);
                }
                if (dx_hit > 0.0f && dx_hit < best_dx) {
                    best_dx = dx_hit;
                    best_up = (ed.y1 > ed.y0);
                    found = true;
                }
            }
            float cell_right_dx = 0.5f * (float)(2L * ((long)P.ox + (long)(cx + 1) * (long)P.cell_nm) - mx2);
            if (found && best_dx <= cell_right_dx) break;
        }
        inside_metal = (found && best_up);
    }

    if (!inside_metal) {
        atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed);
        if (checks) {
            uint prev = atomic_fetch_add_explicit(out_plo, checks, memory_order_relaxed);
            if (prev + checks < prev) atomic_fetch_add_explicit(out_phi, 1u, memory_order_relaxed);
        }
        return;
    }

    // Phase 2: Exact local boundary clearance & asymmetric EOL
    long rad = max(P.min_enc, P.eol_enc);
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
                } else {
                    float ex0 = (float)((long)ed.x0 - v.x0), ey0 = (float)((long)ed.y0 - v.y0);
                    float ex1 = (float)((long)ed.x1 - v.x0), ey1 = (float)((long)ed.y1 - v.y0);
                    float vw = (float)((long)v.x1 - v.x0), vh = (float)((long)v.y1 - v.y0);
                    float d0 = pt_seg_dist2_f(0.0f, 0.0f, ex0, ey0, ex1, ey1);
                    float d1 = pt_seg_dist2_f(vw,   0.0f, ex0, ey0, ex1, ey1);
                    float d2 = pt_seg_dist2_f(0.0f, vh,   ex0, ey0, ex1, ey1);
                    float d3 = pt_seg_dist2_f(vw,   vh,   ex0, ey0, ex1, ey1);
                    if (min(min(d0, d1), min(d2, d3)) < min_enc2) violated = true;
                }
            }
        }
    }
    if (enc_b < P.min_enc || enc_t < P.min_enc || enc_l < P.min_enc || enc_r < P.min_enc) violated = true;
    if (P.eol_enc > P.min_enc) {
        if (!((enc_l >= P.eol_enc && enc_r >= P.eol_enc) || (enc_b >= P.eol_enc && enc_t >= P.eol_enc))) violated = true;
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
    const float thick[5] = {0.54f, 0.55f, 0.55f, 0.55f, 1.10f};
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
    bool is_mask = (pm.dtype == 0 && pm.flags == 0) &&
        (pm.layer==21||pm.layer==22||pm.layer==30||pm.layer==31||pm.layer==32||
         pm.layer==33||pm.layer==34||pm.layer==35||pm.layer==36||pm.layer==38||
         pm.layer==40||pm.layer==41||pm.layer==42||pm.layer==46||pm.layer==81);

    for (uint i = 0; i < m; ++i) {
        Pt2i p0 = pts[off + i], p1 = pts[off + ((i + 1) % m)], p2 = pts[off + ((i + 2) % m)];
        long x0 = (long)p0.x - ox, y0 = (long)p0.y - oy;
        long x1 = (long)p1.x - ox, y1 = (long)p1.y - oy;
        area2 += x0 * y1 - x1 * y0;
        minx = min(minx, (long)p0.x); maxx = max(maxx, (long)p0.x);
        miny = min(miny, (long)p0.y); maxy = max(maxy, (long)p0.y);
        if (is_mask) {
            if ((((long)p0.x * P.dbu_pm) % 5000L) != 0 || (((long)p0.y * P.dbu_pm) % 5000L) != 0) offgrid = true;
            long vx0 = (long)p1.x - p0.x, vy0 = (long)p1.y - p0.y;
            long vx1 = (long)p2.x - p1.x, vy1 = (long)p2.y - p1.y;
            if ((vx0 != 0 || vy0 != 0) && (vx1 != 0 || vy1 != 0)) {
                if (vx0 * vx1 + vy0 * vy1 < 0 && vx0 * vy1 - vy0 * vx1 != 0) acute = true;
            }
        }
    }
    long abs_area2 = (area2 < 0) ? -area2 : area2;
    if (abs_area2 == 0) atomic_fetch_add_explicit(&out_cnt[0], 1u, memory_order_relaxed);
    if (offgrid)        atomic_fetch_add_explicit(&out_cnt[1], 1u, memory_order_relaxed);
    if (acute)          atomic_fetch_add_explicit(&out_cnt[2], 1u, memory_order_relaxed);
    if (pm.dtype == 0 && (pm.layer==33||pm.layer==35||pm.layer==38||pm.layer==40||pm.layer==41)) {
        long w_dbu = maxx - minx, h_dbu = maxy - miny;
        long w_pm = w_dbu * P.dbu_pm, h_pm = h_dbu * P.dbu_pm;
        long exp_pm = (pm.layer == 33) ? 220000L : 260000L;
        if (w_pm <= 10000000L && h_pm <= 10000000L &&
            (w_pm != exp_pm || h_pm != exp_pm || abs_area2 != 2L * w_dbu * h_dbu))
            atomic_fetch_add_explicit(&out_cnt[3], 1u, memory_order_relaxed);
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

static MetalCtx init_metal() {
    MetalCtx ctx;
    ctx.dev = MTLCreateSystemDefaultDevice();
    if (!ctx.dev) { fprintf(stderr, "No Apple Metal GPU found!\n"); exit(1); }
    ctx.q = [ctx.dev newCommandQueue];
    NSError* err = nil;
    MTLCompileOptions* opts = [MTLCompileOptions new];
    ctx.lib = [ctx.dev newLibraryWithSource:[NSString stringWithUTF8String:METAL_SHADERS] options:opts error:&err];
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
        uint32_t nv = nd + nn;
        ic.resize(nv); off.resize((size_t)nv + 1); nbr.resize(ne); elbl.resize(ne);
        if (fread(ic.data(), 8, nv, f) != nv || fread(off.data(), 4, (size_t)nv + 1, f) != (size_t)nv + 1 ||
            fread(nbr.data(), 4, ne, f) != ne || fread(elbl.data(), 8, ne, f) != ne) return false;
        return off[nv] == ne;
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
        id<MTLBuffer> b_c0   = [M.dev newBufferWithBytes:ic[g].data() length:(size_t)nv*8 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_c1   = [M.dev newBufferWithLength:(size_t)nv*8 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_off  = [M.dev newBufferWithBytes:off[g].data() length:((size_t)nv+1)*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_nbr  = [M.dev newBufferWithBytes:nbr[g].data() length:(size_t)ne[g]*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_elbl = [M.dev newBufferWithBytes:elbl[g].data() length:(size_t)ne[g]*8 options:MTLResourceStorageModeShared];

        auto t0 = std::chrono::high_resolution_clock::now();
        id<MTLCommandBuffer> cb = [M.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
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
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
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

    printf("==============================================================================\n");
    printf("  IronGPU-LVS (Apple Silicon Metal): 16-ROUND WEISFEILER-LEHMAN LVS PRE-CHECK\n");
    printf("  GPU Device: %s (Unified Memory)\n", [[M.dev name] UTF8String]);
    printf("==============================================================================\n");
    printf("  Schematic: %u devices | %u nets | %u pin edges\n", nd[0], nn[0], ne[0] / 2);
    printf("  Layout:    %u devices | %u nets | %u pin edges\n", nd[1], nn[1], ne[1] / 2);
    printf("  Metal 16-Round WL Time: %.3f ms\n", gpu_ms);
    printf("  Device Mismatches: %zu  |  Net Mismatches: %zu\n", d_diff, n_diff);
    printf("  VERDICT: %s\n", (d_diff == 0 && n_diff == 0) ?
           "0 WL COLOR DIFFERENCES (1-WL PASS; run Netgen for final bijection signoff)" : "MISMATCH DETECTED!");
    printf("==============================================================================\n");
    return (d_diff == 0 && n_diff == 0) ? 0 : 2;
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
    id<MTLBuffer> b_n = [M.dev newBufferWithBytes:nets.data() length:nets.size()*sizeof(AntNet) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_v = [M.dev newBufferWithLength:5*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_r = [M.dev newBufferWithLength:5*4 options:MTLResourceStorageModeShared];
    memset([b_v contents], 0, 20); memset([b_r contents], 0, 20);

    auto t0 = std::chrono::high_resolution_clock::now();
    id<MTLCommandBuffer> cb = [M.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:b_n offset:0 atIndex:0];
    [enc setBytes:&n_nets length:4 atIndex:1];
    [enc setBuffer:b_v offset:0 atIndex:2];
    [enc setBuffer:b_r offset:0 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(n_nets, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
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

static int run_drc(MetalCtx& M, const char* dir) {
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
        FILE* f = fopen(p.c_str(), "rb"); if (!f) continue;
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
        id<MTLBuffer> be  = [M.dev newBufferWithBytes:edges.data() length:edges.size()*sizeof(Edge) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo  = [M.dev newBufferWithBytes:off.data() length:off.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bce = [M.dev newBufferWithBytes:ce.data() length:ce.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw  = [M.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs  = [M.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bpl = [M.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bph = [M.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        *(uint32_t*)[bw contents]=0; *(uint32_t*)[bs contents]=0; *(uint32_t*)[bpl contents]=0; *(uint32_t*)[bph contents]=0;
        struct { uint32_t ne; int32_t gx,gy,ox,oy,c,w,s; } prm = {ne, gx, gy, dx0, dy0, R[li].c, R[li].w, R[li].s};

        auto t0 = std::chrono::high_resolution_clock::now();
        id<MTLCommandBuffer> cb = [M.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:be offset:0 atIndex:0]; [enc setBuffer:bo offset:0 atIndex:1]; [enc setBuffer:bce offset:0 atIndex:2];
        [enc setBytes:&prm length:sizeof(prm) atIndex:3];
        [enc setBuffer:bw offset:0 atIndex:4]; [enc setBuffer:bs offset:0 atIndex:5];
        [enc setBuffer:bpl offset:0 atIndex:6]; [enc setBuffer:bph offset:0 atIndex:7];
        [enc dispatchThreads:MTLSizeMake(ne, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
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

static int run_viadrc(MetalCtx& M, const char* dir) {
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
        FILE* f = fopen(p.c_str(), "rb"); if (!f) continue;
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
            if (w > 10000 || h > 10000) continue;
            if (w > max_w) max_w = (int32_t)w;
            if (h > max_h) max_h = (int32_t)h;
        }
        int32_t gx = std::max<int32_t>(1, (int32_t)(((int64_t)dx1 - dx0) / VR[li].cell_nm + 2));
        int32_t gy = std::max<int32_t>(1, (int32_t)(((int64_t)dy1 - dy0) / VR[li].cell_nm + 2));
        size_t nc = (size_t)gx * (size_t)gy;
        std::vector<uint32_t> cnt(nc, 0);
        for (uint32_t i = 0; i < nv; ++i) {
            if (((int64_t)vias[i].x1 - vias[i].x0) > 10000 || ((int64_t)vias[i].y1 - vias[i].y0) > 10000) continue;
            int cx = std::max(0, std::min(gx-1, host_floor_div((int64_t)vias[i].x0 - dx0, VR[li].cell_nm)));
            int cy = std::max(0, std::min(gy-1, host_floor_div((int64_t)vias[i].y0 - dy0, VR[li].cell_nm)));
            cnt[(size_t)cy * gx + cx]++;
        }
        std::vector<uint32_t> off(nc + 1, 0);
        for (size_t c = 0; c < nc; ++c) off[c + 1] = off[c] + cnt[c];
        std::vector<uint32_t> idx(std::max<size_t>(1, off[nc]), 0);
        auto cur = off;
        for (uint32_t i = 0; i < nv; ++i) {
            if (((int64_t)vias[i].x1 - vias[i].x0) > 10000 || ((int64_t)vias[i].y1 - vias[i].y0) > 10000) continue;
            int cx = std::max(0, std::min(gx-1, host_floor_div((int64_t)vias[i].x0 - dx0, VR[li].cell_nm)));
            int cy = std::max(0, std::min(gy-1, host_floor_div((int64_t)vias[i].y0 - dy0, VR[li].cell_nm)));
            idx[cur[(size_t)cy * gx + cx]++] = i;
        }
        id<MTLBuffer> bv  = [M.dev newBufferWithBytes:vias.data() length:vias.size()*sizeof(ViaBox) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo  = [M.dev newBufferWithBytes:off.data() length:off.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bi  = [M.dev newBufferWithBytes:idx.data() length:idx.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsz = [M.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsp = [M.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bpl = [M.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bph = [M.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        *(uint32_t*)[bsz contents]=0; *(uint32_t*)[bsp contents]=0; *(uint32_t*)[bpl contents]=0; *(uint32_t*)[bph contents]=0;
        struct { uint32_t nv; int32_t gx,gy,ox,oy,c,ex,ms,mw,mh; } prm = {nv, gx, gy, dx0, dy0, VR[li].cell_nm, VR[li].exact_nm, VR[li].min_s_nm, max_w, max_h};

        auto t0 = std::chrono::high_resolution_clock::now();
        id<MTLCommandBuffer> cb = [M.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bv offset:0 atIndex:0]; [enc setBuffer:bo offset:0 atIndex:1]; [enc setBuffer:bi offset:0 atIndex:2];
        [enc setBytes:&prm length:sizeof(prm) atIndex:3];
        [enc setBuffer:bsz offset:0 atIndex:4]; [enc setBuffer:bsp offset:0 atIndex:5];
        [enc setBuffer:bpl offset:0 atIndex:6]; [enc setBuffer:bph offset:0 atIndex:7];
        [enc dispatchThreads:MTLSizeMake(nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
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

static int run_enclose(MetalCtx& M, const char* vdir, const char* edir) {
    struct EPair { const char* rule, *v, *m; int min_enc, eol_enc; };
    static const EPair EP[9] = {
        {"CO.6  (Contact in Metal1)","Contact","Metal1", 5, 5},
        {"V1.3  (Via1    in Metal1)","Via1",   "Metal1", 0,60},
        {"V1.4  (Via1    in Metal2)","Via1",   "Metal2",10,10},
        {"V2.3  (Via2    in Metal2)","Via2",   "Metal2",10,10},
        {"V2.4  (Via2    in Metal3)","Via2",   "Metal3",10,10},
        {"V3.3  (Via3    in Metal3)","Via3",   "Metal3",10,10},
        {"V3.4  (Via3    in Metal4)","Via3",   "Metal4",10,10},
        {"V4.3  (Via4    in Metal4)","Via4",   "Metal4",10,10},
        {"V4.4  (Via4    in Metal5)","Via4",   "Metal5",40,40},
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
        if (!fv || !fe) { if (fv) fclose(fv); if (fe) fclose(fe); continue; }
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
            uint32_t sv = 0;
            for (const auto& vb : vias) if (((int64_t)vb.x1-vb.x0)<=10000 && ((int64_t)vb.y1-vb.y0)<=10000) sv++;
            printf("  %-26s | %9u cuts | %11llu checks | enc(>=%2dnm) vios=%u |  0.00 ms\n", EP[pi].rule, nv, 0ULL, EP[pi].min_enc, sv);
            tot_v += sv; continue;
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
        id<MTLBuffer> bv  = [M.dev newBufferWithBytes:vias.data() length:vias.size()*sizeof(ViaBox) options:MTLResourceStorageModeShared];
        id<MTLBuffer> be  = [M.dev newBufferWithBytes:edges.data() length:edges.size()*sizeof(Edge) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo  = [M.dev newBufferWithBytes:off.data() length:off.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bce = [M.dev newBufferWithBytes:ce.data() length:ce.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bvo = [M.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bpl = [M.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bph = [M.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        *(uint32_t*)[bvo contents]=0; *(uint32_t*)[bpl contents]=0; *(uint32_t*)[bph contents]=0;
        struct { uint32_t nv; int32_t gx,gy,ox,oy,c,me,ee; } prm = {nv, gx, gy, ox, oy, CELL_NM, EP[pi].min_enc, EP[pi].eol_enc};

        auto t0 = std::chrono::high_resolution_clock::now();
        id<MTLCommandBuffer> cb = [M.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bv offset:0 atIndex:0]; [enc setBuffer:be offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2]; [enc setBuffer:bce offset:0 atIndex:3];
        [enc setBytes:&prm length:sizeof(prm) atIndex:4];
        [enc setBuffer:bvo offset:0 atIndex:5]; [enc setBuffer:bpl offset:0 atIndex:6]; [enc setBuffer:bph offset:0 atIndex:7];
        [enc dispatchThreads:MTLSizeMake(nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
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

static int run_gds(MetalCtx& M, const char* path) {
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
    std::vector<PolyMeta> polys; std::vector<Pt2i> pts;
    polys.reserve(1000000); pts.reserve(5000000);
    std::string last_s, top_g; bool in_b = false, in_r = false; uint16_t cl = 0, cd = 0;
    uint32_t sref_og = 0;
    size_t pos = 0;
    while (pos < fsz) {
        if (pos + 4 > fsz) { truncated = true; break; }
        uint16_t rlen = rd_u16(&buf[pos]); if (rlen < 4 || pos + rlen > fsz) { truncated = true; break; }
        uint8_t rt = buf[pos + 2]; const uint8_t* p = &buf[pos + 4]; size_t dl = rlen - 4;
        if (rt == 0x03 && dl >= 16) { dbu_m = rd_real8(p + 8); saw_units = true; dbu_pm = llround(dbu_m * 1e12); }
        else if (rt == 0x04) { saw_endlib = true; }
        else if (rt == 0x06) { last_s.assign((const char*)p, strnlen((const char*)p, dl)); if (last_s == "chip_top") top_g = last_s; }
        else if (rt == 0x08) { in_b = true; in_r = false; cl = cd = 0; }
        else if (rt == 0x0A || rt == 0x0B) { in_r = true; in_b = false; }
        else if (rt == 0x0D && in_b && dl >= 2) cl = (uint16_t)rd_i16(p);
        else if (rt == 0x0E && in_b && dl >= 2) cd = (uint16_t)rd_i16(p);
        else if (rt == 0x10 && in_b && dl >= 8) {
            uint32_t np = (uint32_t)(dl / 8), off = (uint32_t)pts.size();
            for (uint32_t i = 0; i < np; ++i) pts.push_back({rd_i32(p+i*8), rd_i32(p+i*8+4)});
            bool fa = (last_s.find("ws_ip__")!=std::string::npos || last_s.find("POWER_RAIL_COR")!=std::string::npos || last_s.find("3LM_METAL_RAIL")!=std::string::npos);
            polys.push_back({off, (uint16_t)std::min<uint32_t>(np, 65535), cl, cd, (uint16_t)(fa ? 1 : 0)});
        } else if (rt == 0x10 && in_r && dl >= 8 && dbu_pm > 0) {
            if (last_s.find("ws_ip__") == std::string::npos) {
                uint32_t np = (uint32_t)(dl / 8);
                for (uint32_t i = 0; i < np; ++i) {
                    int64_t rx = rd_i32(p+i*8), ry = rd_i32(p+i*8+4);
                    if (((rx * dbu_pm) % 5000LL) != 0 || ((ry * dbu_pm) % 5000LL) != 0) { sref_og++; break; }
                }
            }
        } else if (rt == 0x11) { in_b = false; in_r = false; }
        pos += rlen;
        if (saw_endlib) break;
    }
    if (truncated || !saw_endlib || !saw_units || dbu_pm <= 0 || polys.empty()) {
        fprintf(stderr, "ERROR: Corrupt, truncated, or empty GDSII stream!\n");
        return 1;
    }
    double parse_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_start).count();

    id<MTLComputePipelineState> pso = M.pipe("gds_audit_kernel");
    id<MTLBuffer> bp = [M.dev newBufferWithBytes:polys.data() length:polys.size()*sizeof(PolyMeta) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bx = [M.dev newBufferWithBytes:pts.data() length:pts.size()*sizeof(Pt2i) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bc = [M.dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    memset([bc contents], 0, 16);
    struct { uint32_t np, pad; int64_t dbu_pm; } prm = {(uint32_t)polys.size(), 0, dbu_pm};

    auto t0 = std::chrono::high_resolution_clock::now();
    id<MTLCommandBuffer> cb = [M.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bp offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
    [enc setBytes:&prm length:sizeof(prm) atIndex:2]; [enc setBuffer:bc offset:0 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(polys.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    auto t1 = std::chrono::high_resolution_clock::now();
    double gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double tot_ms = std::chrono::duration<double, std::milli>(t1 - t_start).count();
    uint32_t* hc = (uint32_t*)[bc contents];
    uint32_t h_og = hc[1] + sref_og;

    printf("==============================================================================\n");
    printf("  IronGPU-GDSAudit (Apple Silicon Metal): ZERO-DEP RAW GDSII AUDITOR\n");
    printf("  GPU Device: %s (Unified Memory)\n", [[M.dev name] UTF8String]);
    printf("  Raw GDSII:  %.1f MB | DBU=%.3f nm | %zu polys | %zu vertices | Top: %s\n",
           fsz/1e6, dbu_pm/1000.0, polys.size(), pts.size(), top_g.c_str());
    printf("  Timings:    Disk+Parse=%.1f ms | Metal GPU=%.3f ms | TOTAL=%.1f ms!\n", parse_ms, gpu_ms, tot_ms);
    printf("  [1] Zero-Area: %u | [2] Off-Grid 5nm: %u | [3] Acute: %u | [4] Bad Via: %u\n", hc[0], h_og, hc[2], hc[3]);
    printf("==============================================================================\n");
    return (hc[0] == 0 && h_og == 0 && hc[2] == 0 && hc[3] == 0) ? 0 : 2;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 3) {
            printf("Usage:\n"
                   "  %s gds     <chip_top.gds>\n"
                   "  %s drc     <edges_dir>\n"
                   "  %s viadrc  <vias_dir>\n"
                   "  %s enclose <vias_dir> <edges_dir>\n"
                   "  %s antenna <antenna_v2.bin>\n"
                   "  %s lvs     <lvs.bin>\n",
                   argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
            return 1;
        }
        MetalCtx M = init_metal();
        std::string mode = argv[1];
        if (mode == "lvs")     return run_lvs(M, argv[2]);
        if (mode == "antenna") return run_antenna(M, argv[2]);
        if (mode == "drc")     return run_drc(M, argv[2]);
        if (mode == "viadrc")  return run_viadrc(M, argv[2]);
        if (mode == "enclose") {
            if (argc < 4) { fprintf(stderr, "Usage: %s enclose <vias_dir> <edges_dir>\n", argv[0]); return 1; }
            return run_enclose(M, argv[2], argv[3]);
        }
        if (mode == "gds")     return run_gds(M, argv[2]);
        fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
        return 1;
    }
}
