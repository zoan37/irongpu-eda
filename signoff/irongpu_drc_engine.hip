// ============================================================================
// IronGPU-DRCEngine: Foundry-Agnostic Multi-Primitive GPU DRC Engine
// (Unified AMD ROCm/HIP & NVIDIA CUDA!)
//
// Reads ANY declarative foundry DRC deck (e.g. decks/gf180mcuD_5lm_11k.deck,
// SKY130, IHP SG13G2) and executes ALL 8 general GPU geometry primitives:
//   [1] WIDTH             - Same-polygon Euclidean min-width (orth + 45-deg)
//   [2] SPACE             - Same-layer Euclidean min-spacing + concave notch
//   [3] WIDE_SPACE        - Wide-feature (>10 um) detection + wide spacing (M*.2b, MT.2b)
//   [4] MIN_AREA          - Exact int64 Shoelace area per polygon (hull - holes; M*.3, MT.4, DF.9)
//   [5] SEPARATION        - Cross-layer Euclidean spacing between Layer A & Layer B
//   [6] ENCLOSING         - General polygon-in-polygon ray-cast containment + clearance + EOL
//   [7] FORBIDDEN_OVERLAP - Exact cross-layer intersection & containment rejection
//   [8] VIA_ARRAY         - Exact cut size + base spacing + >=4x4 dense array spacing (CO/V*.2b)
//
// Usage:
//   irongpu_drc_engine <deck_file> <layers_dir> [gpu_id]
// ============================================================================
#include "gpu_compat.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <cerrno>
#include <chrono>
#include <algorithm>
#include <thread>
#include <atomic>

struct Edge {
    int32_t x0, y0, x1, y1;
    uint32_t poly_id;
    uint16_t dir;
    uint16_t flags;
};

struct ViaBox {
    int32_t x0, y0, x1, y1;
};

struct Rule {
    std::string id;
    std::string op;
    std::string layer_a;
    std::string layer_b;
    int64_t p1 = 0;
    int64_t p2 = 0;
    int64_t p3 = 0; // optional secondary param (e.g. array_s in min_s:arr_s)
    std::string desc;
};

struct PolyBBox {
    int32_t x0, y0, x1, y1;
};

struct GpuEdgeLayer {
    std::vector<Edge> h_edges;
    std::vector<uint32_t> h_edge_hole_id;
    std::vector<PolyBBox> h_pbbox;
    std::vector<uint32_t> h_poly_net;
    std::vector<uint32_t> h_off;
    std::vector<uint32_t> h_ce;
    uint32_t n_edges = 0, n_polys = 0, n_hole_loops = 0;
    int32_t dx0 = 0, dy0 = 0, dx1 = 0, dy1 = 0;
    int32_t ax0 = 0, ay0 = 0, ax1 = 0, ay1 = 0;
    int32_t max_pw = 0, max_ph = 0;
    int32_t gx = 0, gy = 0, cell_nm = 4000;
    Edge* d_edges = nullptr;
    uint32_t* d_off = nullptr;
    uint32_t* d_ce = nullptr;
    uint32_t* d_hole_id = nullptr;
    PolyBBox* d_pbbox = nullptr;
    uint32_t* d_poly_net = nullptr;
    bool loaded = false;
    bool gpu_uploaded = false;
    bool corrupt = false;
    bool has_nets_sidecar = false;

    void free_gpu() {
        if (d_edges) HIP_CHECK(hipFree(d_edges));
        if (d_off) HIP_CHECK(hipFree(d_off));
        if (d_ce) HIP_CHECK(hipFree(d_ce));
        if (d_hole_id) HIP_CHECK(hipFree(d_hole_id));
        if (d_pbbox) HIP_CHECK(hipFree(d_pbbox));
        if (d_poly_net) HIP_CHECK(hipFree(d_poly_net));
        d_edges = nullptr; d_off = nullptr; d_ce = nullptr; d_hole_id = nullptr; d_pbbox = nullptr; d_poly_net = nullptr;
    }
};

struct GpuViaLayer {
    std::vector<ViaBox> h_vias;
    uint32_t n_vias = 0;
    int32_t dx0 = 0, dy0 = 0, dx1 = 0, dy1 = 0;
    int32_t gx = 0, gy = 0, cell_nm = 2000;
    int32_t max_w = 260, max_h = 260;
    ViaBox* d_vias = nullptr;
    uint32_t* d_off = nullptr;
    uint32_t* d_idx = nullptr;
    bool loaded = false;
    bool corrupt = false;
    bool has_nets_sidecar = false;

    void free_gpu() {
        if (d_vias) HIP_CHECK(hipFree(d_vias));
        if (d_off) HIP_CHECK(hipFree(d_off));
        if (d_idx) HIP_CHECK(hipFree(d_idx));
        d_vias = nullptr; d_off = nullptr; d_idx = nullptr;
    }
};

// ============================================================================
// Device Geometry Helpers
// ============================================================================
__device__ __forceinline__ bool segs_intersect(const Edge& a, const Edge& b);

__device__ __forceinline__ double pt_seg_closest(double px, double py, double x0, double y0, double x1, double y1,
                                                 double& cx, double& cy) {
    double vx = x1 - x0, vy = y1 - y0;
    double len2 = vx * vx + vy * vy;
    double t = (len2 > 0.0) ? (((px - x0) * vx + (py - y0) * vy) / len2) : 0.0;
    if (t < 0.0) t = 0.0;
    if (t > 1.0) t = 1.0;
    cx = x0 + t * vx; cy = y0 + t * vy;
    double dx = px - cx, dy = py - cy;
    return dx * dx + dy * dy;
}

__device__ __forceinline__ double seg_seg_closest(const Edge& a, const Edge& b,
                                                  double& pax, double& pay, double& pbx, double& pby) {
    if (segs_intersect(a, b)) { pax = pbx = a.x0; pay = pby = a.y0; return 0.0; }
    // Generalized arbitrary-angle parallel-overlap midpoint (0°, 90°, ±45°):
    // guarantees chord midpoint is strictly interior to the strip/notch, NEVER on an end-cap!
    double dax = (double)a.x1 - a.x0, day = (double)a.y1 - a.y0;
    double dbx = (double)b.x1 - b.x0, dby = (double)b.y1 - b.y0;
    double la2 = dax * dax + day * day, lb2 = dbx * dbx + dby * dby;
    if (la2 > 0.0 && lb2 > 0.0) {
        double cross = dax * dby - day * dbx;
        if (cross * cross <= 1e-12 * la2 * lb2) {
            double tb0 = (((double)b.x0 - a.x0) * dax + ((double)b.y0 - a.y0) * day) / la2;
            double tb1 = (((double)b.x1 - a.x0) * dax + ((double)b.y1 - a.y0) * day) / la2;
            double ov0 = fmax(0.0, fmin(tb0, tb1));
            double ov1 = fmin(1.0, fmax(tb0, tb1));
            if (ov1 > ov0 + 1e-9) {
                double tm = 0.5 * (ov0 + ov1);
                pax = (double)a.x0 + tm * dax;
                pay = (double)a.y0 + tm * day;
                return pt_seg_closest(pax, pay, b.x0, b.y0, b.x1, b.y1, pbx, pby);
            }
        }
    }
    double cx, cy;
    double best = pt_seg_closest(a.x0, a.y0, b.x0, b.y0, b.x1, b.y1, cx, cy);
    pax = a.x0; pay = a.y0; pbx = cx; pby = cy;
    double d1 = pt_seg_closest(a.x1, a.y1, b.x0, b.y0, b.x1, b.y1, cx, cy);
    if (d1 < best) { best = d1; pax = a.x1; pay = a.y1; pbx = cx; pby = cy; }
    double d2 = pt_seg_closest(b.x0, b.y0, a.x0, a.y0, a.x1, a.y1, cx, cy);
    if (d2 < best) { best = d2; pax = cx; pay = cy; pbx = b.x0; pby = b.y0; }
    double d3 = pt_seg_closest(b.x1, b.y1, a.x0, a.y0, a.x1, a.y1, cx, cy);
    if (d3 < best) { best = d3; pax = cx; pay = cy; pbx = b.x1; pby = b.y1; }
    return best;
}

__device__ __forceinline__ double seg_to_box_d2(const Edge& ed, int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
    Edge b0{x0, y0, x1, y0, 0, 0, 0};
    Edge b1{x1, y0, x1, y1, 0, 1, 0};
    Edge b2{x1, y1, x0, y1, 0, 2, 0};
    Edge b3{x0, y1, x0, y0, 0, 3, 0};
    double pax, pay, pbx, pby;
    double d0 = seg_seg_closest(ed, b0, pax, pay, pbx, pby);
    double d1 = seg_seg_closest(ed, b1, pax, pay, pbx, pby);
    double d2 = seg_seg_closest(ed, b2, pax, pay, pbx, pby);
    double d3 = seg_seg_closest(ed, b3, pax, pay, pbx, pby);
    return fmin(fmin(d0, d1), fmin(d2, d3));
}

__device__ __forceinline__ bool edge_intersects_box(const Edge& ed, int64_t x0, int64_t y0, int64_t x1, int64_t y1) {
    int64_t ex0 = min(ed.x0, ed.x1), ex1 = max(ed.x0, ed.x1);
    int64_t ey0 = min(ed.y0, ed.y1), ey1 = max(ed.y0, ed.y1);
    if (ex1 <= x0 || ex0 >= x1 || ey1 <= y0 || ey0 >= y1) return false;
    // Check if either endpoint lies strictly inside box
    if ((ed.x0 > x0 && ed.x0 < x1 && ed.y0 > y0 && ed.y0 < y1) ||
        (ed.x1 > x0 && ed.x1 < x1 && ed.y1 > y0 && ed.y1 < y1)) return true;
    // Check strict intersection with the 4 box boundary segments
    Edge b0{(int32_t)x0, (int32_t)y0, (int32_t)x1, (int32_t)y0, 0, 0, 0};
    Edge b1{(int32_t)x1, (int32_t)y0, (int32_t)x1, (int32_t)y1, 0, 1, 0};
    Edge b2{(int32_t)x1, (int32_t)y1, (int32_t)x0, (int32_t)y1, 0, 2, 0};
    Edge b3{(int32_t)x0, (int32_t)y1, (int32_t)x0, (int32_t)y0, 0, 3, 0};
    return segs_intersect(ed, b0) || segs_intersect(ed, b1) || segs_intersect(ed, b2) || segs_intersect(ed, b3);
}

__device__ __forceinline__ void edge_inward_mid(const Edge& a, double& mx, int64_t& my_i) {
    mx = 0.5 * ((double)a.x0 + a.x1);
    double my = 0.5 * ((double)a.y0 + a.y1);
    double dx = (double)a.x1 - a.x0, dy = (double)a.y1 - a.y0;
    double len = sqrt(dx * dx + dy * dy);
    if (len > 0.0) {
        // Shift 1.5 nm along exact inward normal (-dy, dx)/len
        mx += (-dy / len) * 1.5;
        my += ( dx / len) * 1.5;
    }
    my_i = (int64_t)llround(my);
}

__device__ __forceinline__ bool segs_intersect(const Edge& a, const Edge& b) {
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1), ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    int64_t bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1), by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
    if (ax1 < bx0 || bx1 < ax0 || ay1 < by0 || by1 < ay0) return false;
    auto ori = [](double x0, double y0, double x1, double y1, double x2, double y2) {
        return (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    };
    double o1 = ori(a.x0, a.y0, a.x1, a.y1, b.x0, b.y0);
    double o2 = ori(a.x0, a.y0, a.x1, a.y1, b.x1, b.y1);
    double o3 = ori(b.x0, b.y0, b.x1, b.y1, a.x0, a.y0);
    double o4 = ori(b.x0, b.y0, b.x1, b.y1, a.x1, a.y1);
    return (((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) &&
            ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0)));
}

__device__ __forceinline__ double seg_seg_d2(const Edge& a, const Edge& b) {
    double pax, pay, pbx, pby;
    return seg_seg_closest(a, b, pax, pay, pbx, pby);
}

__device__ __forceinline__ bool point_in_region_hit(
    double px, double py,
    const Edge* __restrict__ edges,
    const uint32_t* __restrict__ cell_off,
    const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    uint32_t& out_poly_id
) {
    double py_ray = py + 1.13e-3;
    int32_t cy_mid = gpu_floor_div((int64_t)floor(py_ray) - oy, cell_nm);
    int32_t cx_start = gpu_floor_div((int64_t)floor(px) - ox, cell_nm);
    if (cy_mid < 0 || cy_mid >= gy || cx_start >= gx) return false;
    if (cx_start < 0) cx_start = 0;

    bool found = false, best_up = false;
    double best_x = 1e30;
    uint32_t best_pid = 0;

    for (int32_t cx = cx_start; cx < gx; ++cx) {
        size_t cid = (size_t)cy_mid * (size_t)gx + (size_t)cx;
        uint32_t s = cell_off[cid], e = cell_off[cid + 1];
        for (uint32_t k = s; k < e; ++k) {
            Edge ed = edges[cell_edges[k]];
            if (ed.y0 == ed.y1) continue;
            double ey_lo = (double)min(ed.y0, ed.y1), ey_hi = (double)max(ed.y0, ed.y1);
            if (py_ray < ey_lo || py_ray >= ey_hi) continue;
            double x_hit = (ed.x0 == ed.x1) ? (double)ed.x0
                : ((double)ed.x0 + (py_ray - (double)ed.y0) * ((double)ed.x1 - ed.x0) / ((double)ed.y1 - ed.y0));
            if (x_hit > px && x_hit < best_x) {
                best_x = x_hit; best_up = (ed.y1 > ed.y0); best_pid = ed.poly_id; found = true;
            }
        }
        if (found) {
            double next_cell_x = (double)ox + (double)(cx + 1) * (double)cell_nm;
            if (best_x < next_cell_x) break;
        }
    }
    if (found && best_up) { out_poly_id = best_pid; return true; }
    return false;
}

// Exact Nearest-Edge-to-the-Right Containment Test against any merged polygon layer (or single poly_id if filter_poly >= 0)!
__device__ __forceinline__ bool point_in_region_f(
    double px, double py,
    const Edge* __restrict__ edges,
    const uint32_t* __restrict__ cell_off,
    const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int64_t filter_poly = -1,
    int64_t max_pw = 0
) {
    // Perturb Y slightly away from exact integers so horizontal rays never graze integer vertices!
    double py_ray = py + 1.13e-3;
    int32_t cy_mid = gpu_floor_div((int64_t)floor(py_ray) - oy, cell_nm);
    int32_t cx_start = gpu_floor_div((int64_t)floor(px) - ox, cell_nm);
    if (cy_mid < 0 || cy_mid >= gy || cx_start >= gx) return false;
    if (cx_start < 0) cx_start = 0;
    // Exact bounded-width ray stop: any polygon containing (px, py) has right boundary at x <= px + max_pw!
    int32_t cx_end = (max_pw > 0)
        ? min(gx - 1, gpu_floor_div((int64_t)floor(px) + max_pw + 1 - ox, cell_nm))
        : (gx - 1);

    bool found = false, best_up = false;
    double best_x = 1e30;

    for (int32_t cx = cx_start; cx <= cx_end; ++cx) {
        size_t cid = (size_t)cy_mid * (size_t)gx + (size_t)cx;
        uint32_t s = cell_off[cid], e = cell_off[cid + 1];
        for (uint32_t k = s; k < e; ++k) {
            Edge ed = edges[cell_edges[k]];
            if (filter_poly >= 0 && (int64_t)ed.poly_id != filter_poly) continue;
            if (ed.y0 == ed.y1) continue;
            double ey_lo = (double)min(ed.y0, ed.y1), ey_hi = (double)max(ed.y0, ed.y1);
            if (py_ray < ey_lo || py_ray >= ey_hi) continue;
            double x_hit = (ed.x0 == ed.x1) ? (double)ed.x0
                : ((double)ed.x0 + (py_ray - (double)ed.y0) * ((double)ed.x1 - ed.x0) / ((double)ed.y1 - ed.y0));
            if (x_hit > px && x_hit < best_x) {
                best_x = x_hit;
                best_up = (ed.y1 > ed.y0);
                found = true;
            }
        }
        if (found && best_x <= (double)ox + (double)(cx + 1) * (double)cell_nm) break;
    }
    return (found && best_up);
}

__device__ __forceinline__ bool point_in_region(
    double px, int64_t py_i,
    const Edge* __restrict__ edges,
    const uint32_t* __restrict__ cell_off,
    const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int64_t max_pw = 0
) {
    return point_in_region_f(px, (double)py_i + 0.5, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, -1, max_pw);
}

// ============================================================================
// [1] & [2] WIDTH / SPACE Kernel (Euclidean + 45-deg)
// ============================================================================
__global__ void k_width_space(
    const Edge* __restrict__ edges, uint32_t n_edges,
    const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t min_w, int32_t min_s, int check_width, int check_space, int notch_only,
    uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= n_edges) return;
    Edge a = edges[ei];
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    int64_t ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    int64_t rad = max(check_width ? (int64_t)min_w : 0LL, check_space ? (int64_t)min_s : 0LL);

    int32_t cx0 = max(0, gpu_floor_div(ax0 - rad - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 + rad - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - rad - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 + rad - oy, cell_nm));

    int64_t min_w2 = (int64_t)min_w * min_w;
    int64_t min_s2 = (int64_t)min_s * min_s;
    bool hit = false;

    for (int32_t cy = cy0; cy <= cy1 && !hit; ++cy) {
        for (int32_t cx = cx0; cx <= cx1 && !hit; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                uint32_t ej = cell_edges[k];
                if (ej == ei) continue;
                Edge b = edges[ej];
                if (a.poly_id != b.poly_id) {
                    if (!check_space || notch_only || ej < ei) continue;
                    int64_t bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                    int64_t by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                    int64_t bdx = max((int64_t)0, max(ax0 - bx1, bx0 - ax1));
                    int64_t bdy = max((int64_t)0, max(ay0 - by1, by0 - ay1));
                    if (bdx * bdx + bdy * bdy >= min_s2) continue;
                    if (a.dir <= 3 && b.dir <= 3) { hit = true; break; }
                    if (seg_seg_d2(a, b) < (double)min_s2) { hit = true; break; }
                } else {
                    if (ej <= ei) continue;
                    // Bowtie / corner-touching self-pinch detection: in any simple ring, NO two distinct
                    // directed edges ever share the same start vertex or same end vertex!
                    bool bowtie = (a.x0 == b.x0 && a.y0 == b.y0) || (a.x1 == b.x1 && a.y1 == b.y1);
                    if (bowtie) {
                        if (check_space || check_width) { hit = true; break; }
                        continue;
                    }
                    // Consecutive edges around the polygon ring: skip 90°/135° corners,
                    // but CATCH acute (<90°) sharp tips (e.g. 45° triangle tip -> WIDTH, 45° V-notch -> SPACE)!
                    bool consec_ab = (a.x1 == b.x0 && a.y1 == b.y0);
                    bool consec_ba = (b.x1 == a.x0 && b.y1 == a.y0);
                    if (consec_ab || consec_ba) {
                        double ux = consec_ab ? ((double)a.x1 - a.x0) : ((double)b.x1 - b.x0);
                        double uy = consec_ab ? ((double)a.y1 - a.y0) : ((double)b.y1 - b.y0);
                        double wx = consec_ab ? ((double)b.x1 - b.x0) : ((double)a.x1 - a.x0);
                        double wy = consec_ab ? ((double)b.y1 - b.y0) : ((double)a.y1 - a.y0);
                        // (-u) points back along incoming edge, w points along outgoing edge:
                        // (-u)·w > 0 iff angle < 90° (acute tip!)
                        if ((-ux) * wx + (-uy) * wy > 0.0) {
                            double cr = ux * wy - uy * wx;
                            if (check_width && cr > 0.0) { hit = true; break; }
                            if (check_space && cr < 0.0) { hit = true; break; }
                        }
                        continue;
                    }
                    // Fast BBox reject
                    int64_t bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                    int64_t by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                    int64_t bdx = max((int64_t)0, max(ax0 - bx1, bx0 - ax1));
                    int64_t bdy = max((int64_t)0, max(ay0 - by1, by0 - ay1));
                    int64_t max_r2 = max(check_width ? min_w2 : 0LL, check_space ? min_s2 : 0LL);
                    if (bdx * bdx + bdy * bdy >= max_r2) continue;
                    // Universal Euclidean closest-point + bilateral inward-normal + chord-midpoint containment!
                    // Catches Manhattan width/notch, 45-deg strips, merged-square necks, and bowtie pinches,
                    // while returning ZERO false positives on legal outer corner cuts, inner steps, and 45-deg chamfers!
                    double pax, pay, pbx, pby;
                    double d2 = seg_seg_closest(a, b, pax, pay, pbx, pby);
                    if (d2 <= 0.0 || d2 >= (double)max_r2) continue;
                    double nax = -((double)a.y1 - a.y0), nay = ((double)a.x1 - a.x0);
                    double nbx = -((double)b.y1 - b.y0), nby = ((double)b.x1 - b.x0);
                    double vx = pbx - pax, vy = pby - pay;
                    double sa = vx * nax + vy * nay;
                    double sb = (-vx) * nbx + (-vy) * nby;
                    // Exact KLayout angle_limit(90): same-polygon edges only interact in WIDTH/SPACE
                    // when their inward normals oppose (angle < 90 deg, i.e. na · nb < 0), excluding
                    // legal 90-deg perpendicular staircase jogs inside standard cells.
                    if (nax * nbx + nay * nby >= 0.0) continue;
                    if (check_width && sa > 0.0 && sb > 0.0 && d2 < (double)min_w2) {
                        double mx = 0.5 * (pax + pbx), my = 0.5 * (pay + pby);
                        double dl = sqrt(d2);
                        double px_o = (-vy / dl) * 0.05, py_o = (vx / dl) * 0.05;
                        // Probe BOTH sides of chord midpoint so boundary-riding 45-deg outer chamfers NEVER false-fire!
                        if (point_in_region_f(mx + px_o, my + py_o, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, (int64_t)a.poly_id) &&
                            point_in_region_f(mx - px_o, my - py_o, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, (int64_t)a.poly_id)) {
                            hit = true; break;
                        }
                    }
                    if (check_space && sa < 0.0 && sb < 0.0 && d2 < (double)min_s2) {
                        double mx = 0.5 * (pax + pbx), my = 0.5 * (pay + pby);
                        double dl = sqrt(d2);
                        double px_o = (-vy / dl) * 0.05, py_o = (vx / dl) * 0.05;
                        // Probe BOTH sides of chord midpoint so boundary-riding 45-deg inner miters NEVER false-fire!
                        if (!point_in_region_f(mx + px_o, my + py_o, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, (int64_t)a.poly_id) &&
                            !point_in_region_f(mx - px_o, my - py_o, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, (int64_t)a.poly_id)) {
                            hit = true; break;
                        }
                    }
                }
            }
        }
    }
    if (hit) atomicAdd(out_vios, 1u);
}

// ============================================================================
// [3] WIDE_SPACE Kernel (M1.2b-M4.2b = 300nm, MT.2b = 600nm for >10um wide!)
// ============================================================================
// Exact O(1)-memory sweep for WIDE_SPACE: handles ANY number of slots (no fixed array cap!),
// zero bin-quantization error, AND arbitrary angles (0°, 90°, ±45°)!
__device__ __forceinline__ bool seg_hits_square_ws(const Edge& e, double sx0, double sy0, double sx1, double sy1) {
    double ex0 = (double)min(e.x0, e.x1), ex1 = (double)max(e.x0, e.x1);
    double ey0 = (double)min(e.y0, e.y1), ey1 = (double)max(e.y0, e.y1);
    if (ex1 <= sx0 || ex0 >= sx1 || ey1 <= sy0 || ey0 >= sy1) return false;
    double dx = (double)e.x1 - e.x0, dy = (double)e.y1 - e.y0;
    double t0 = 0.0, t1 = 1.0;
    auto clip = [&](double p, double q) -> bool {
        if (fabs(p) <= 1e-12) return q > 0.0;
        double r = q / p;
        if (p < 0.0) { if (r > t1) return false; if (r > t0) t0 = r; }
        else         { if (r < t0) return false; if (r < t1) t1 = r; }
        return true;
    };
    if (!clip(-dx, (double)e.x0 - sx0) || !clip(dx, sx1 - (double)e.x0) ||
        !clip(-dy, (double)e.y0 - sy0) || !clip(dy, sy1 - (double)e.y0)) return false;
    return t1 > t0 + 1e-12;
}

__device__ inline bool ws_check_interior_square(
    double px, double py, uint32_t pi,
    const Edge* __restrict__ edges, const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm, int32_t wide_nm
) {
    // Strict > wide_nm square (half = 0.5*wide_nm + 0.25 nm) so exact 10.000 um rails NEVER false-fire!
    double half = 0.5 * (double)wide_nm + 0.25;
    // Fast O(1) center-cell rejection BEFORE ray-casting or scanning 10x10 um neighborhood!
    int32_t ccx = gpu_floor_div((int64_t)floor(px) - ox, cell_nm);
    int32_t ccy = gpu_floor_div((int64_t)floor(py) - oy, cell_nm);
    if (ccx < 0 || ccx >= gx || ccy < 0 || ccy >= gy) return false;
    {
        size_t ccid = (size_t)ccy * (size_t)gx + (size_t)ccx;
        for (uint32_t k = cell_off[ccid]; k < cell_off[ccid + 1]; ++k) {
            Edge b = edges[cell_edges[k]];
            if (b.poly_id != pi) continue;
            if (seg_hits_square_ws(b, px - half, py - half, px + half, py + half)) return false;
        }
    }
    if (!point_in_region_f(px, py, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, (int64_t)pi)) return false;
    int64_t r_int = (wide_nm + 2) / 2 + 1;
    int32_t cx0 = max(0, gpu_floor_div((int64_t)floor(px) - r_int - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div((int64_t)ceil(px) + r_int - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div((int64_t)floor(py) - r_int - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div((int64_t)ceil(py) + r_int - oy, cell_nm));
    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            if (cx == ccx && cy == ccy) continue;
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                Edge b = edges[cell_edges[k]];
                if (b.poly_id != pi) continue;
                if (seg_hits_square_ws(b, px - half, py - half, px + half, py + half)) return false;
            }
        }
    }
    return true;
}

__device__ inline bool ws_check_short_edge_wide(
    const Edge& a, const Edge& b, double ws2, double len, double tx, double ty, double nx, double ny,
    int64_t ax0, int64_t ax1, int64_t ay0, int64_t ay1,
    const Edge* __restrict__ edges, const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm, int32_t wide_nm,
    int& any_wide_out
) {
    double h = 0.5 * (double)wide_nm + 0.5;
    auto test_sq = [&](double cx, double cy) -> bool {
        if (!ws_check_interior_square(cx, cy, a.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, wide_nm))
            return false;
        any_wide_out = 1;
        // Clip edge a to the touching square [cx-h-1, cx+h+1] x [cy-h-1, cy+h+1] so remote stubs never false-fire!
        double sx0 = cx - h - 1.0, sx1 = cx + h + 1.0, sy0 = cy - h - 1.0, sy1 = cy + h + 1.0;
        double t0 = 0.0, t1 = 1.0;
        double dx = (double)a.x1 - a.x0, dy = (double)a.y1 - a.y0;
        auto clip = [&](double p, double q) -> bool {
            if (fabs(p) <= 1e-12) return q >= 0.0;
            double r = q / p;
            if (p < 0.0) { if (r > t1) return false; if (r > t0) t0 = r; }
            else         { if (r < t0) return false; if (r < t1) t1 = r; }
            return true;
        };
        if (!clip(-dx, (double)a.x0 - sx0) || !clip(dx, sx1 - (double)a.x0) ||
            !clip(-dy, (double)a.y0 - sy0) || !clip(dy, sy1 - (double)a.y0) || t1 < t0) return false;
        Edge sub_a = a;
        sub_a.x0 = (int32_t)llround((double)a.x0 + t0 * dx);
        sub_a.y0 = (int32_t)llround((double)a.y0 + t0 * dy);
        sub_a.x1 = (int32_t)llround((double)a.x0 + t1 * dx);
        sub_a.y1 = (int32_t)llround((double)a.y0 + t1 * dy);
        return seg_seg_d2(sub_a, b) < ws2;
    };
    double mid_x = 0.5 * ((double)a.x0 + (double)a.x1), mid_y = 0.5 * ((double)a.y0 + (double)a.y1);
    double mx0 = mid_x + nx * h, my0 = mid_y + ny * h;
    double shift = fmax(0.0, h - 0.5 * len);
    if (test_sq(mx0, my0) || test_sq(mx0 + tx * shift, my0 + ty * shift) || test_sq(mx0 - tx * shift, my0 - ty * shift))
        return true;
    // Exact L_inf diagonal corner-tangent probes for 45-deg short chamfers (offset (sgn(nx)*h, sgn(ny)*h)!)
    if (a.x0 != a.x1 && a.y0 != a.y1) {
        double dnx = (nx >= 0.0) ? h : -h, dny = (ny >= 0.0) ? h : -h;
        if (test_sq(mid_x + dnx, mid_y + dny) || test_sq((double)a.x0 + dnx, (double)a.y0 + dny) ||
            test_sq((double)a.x1 + dnx, (double)a.y1 + dny))
            return true;
    }
    // Exact 2-endpoint inward ray pre-filter for rectilinear short edges (rejects narrow power rails in O(1)!):
    if (a.x0 == a.x1 || a.y0 == a.y1) {
        bool end0_blocked = false, end1_blocked = false;
        double in_dx = nx * ((double)wide_nm + 0.5), in_dy = ny * ((double)wide_nm + 0.5);
        for (int ep = 0; ep < 2; ++ep) {
            double sx = (ep == 0) ? ((double)a.x0 + 0.25 * tx) : ((double)a.x1 - 0.25 * tx);
            double sy = (ep == 0) ? ((double)a.y0 + 0.25 * ty) : ((double)a.y1 - 0.25 * ty);
            double ex = sx + in_dx, ey = sy + in_dy;
            double rlo_x = fmin(sx, ex), rhi_x = fmax(sx, ex);
            double rlo_y = fmin(sy, ey), rhi_y = fmax(sy, ey);
            int32_t rx0 = max(0, gpu_floor_div((int64_t)floor(rlo_x) - ox, cell_nm));
            int32_t rx1 = min(gx - 1, gpu_floor_div((int64_t)ceil(rhi_x) - ox, cell_nm));
            int32_t ry0 = max(0, gpu_floor_div((int64_t)floor(rlo_y) - oy, cell_nm));
            int32_t ry1 = min(gy - 1, gpu_floor_div((int64_t)ceil(rhi_y) - oy, cell_nm));
            bool blk = false;
            for (int32_t ry = ry0; ry <= ry1 && !blk; ++ry) {
                for (int32_t rx = rx0; rx <= rx1 && !blk; ++rx) {
                    size_t rcid = (size_t)ry * (size_t)gx + (size_t)rx;
                    for (uint32_t rk = cell_off[rcid]; rk < cell_off[rcid + 1]; ++rk) {
                        Edge c = edges[cell_edges[rk]];
                        if (c.poly_id != a.poly_id) continue;
                        if (a.x0 == a.x1) {
                            double cy0 = (double)min(c.y0, c.y1), cy1 = (double)max(c.y0, c.y1);
                            if (sy < cy0 || sy > cy1 || c.y0 == c.y1) continue;
                            double xh = (c.x0 == c.x1) ? (double)c.x0
                                : ((double)c.x0 + (sy - (double)c.y0) * ((double)c.x1 - c.x0) / ((double)c.y1 - c.y0));
                            if (xh > rlo_x + 0.1 && xh < rhi_x - 0.1) { blk = true; break; }
                        } else {
                            double cx0 = (double)min(c.x0, c.x1), cx1 = (double)max(c.x0, c.x1);
                            if (sx < cx0 || sx > cx1 || c.x0 == c.x1) continue;
                            double yh = (c.y0 == c.y1) ? (double)c.y0
                                : ((double)c.y0 + (sx - (double)c.x0) * ((double)c.y1 - c.y0) / ((double)c.x1 - c.x0));
                            if (yh > rlo_y + 0.1 && yh < rhi_y - 0.1) { blk = true; break; }
                        }
                    }
                }
            }
            if (ep == 0) end0_blocked = blk; else end1_blocked = blk;
        }
        if (end0_blocked && end1_blocked) return false;
    }
    double h_lo_x = (a.y0 == a.y1) ? ((double)ax0 - (double)wide_nm) : (mx0 - h);
    double h_hi_x = (a.y0 == a.y1) ? ((double)ax1 + (double)wide_nm) : (mx0 + h);
    double h_lo_y = (a.x0 == a.x1) ? ((double)ay0 - (double)wide_nm) : (my0 - h);
    double h_hi_y = (a.x0 == a.x1) ? ((double)ay1 + (double)wide_nm) : (my0 + h);
    int32_t sx0 = max(0, gpu_floor_div((int64_t)floor(h_lo_x) - ox, cell_nm));
    int32_t sx1 = min(gx - 1, gpu_floor_div((int64_t)ceil(h_hi_x) - ox, cell_nm));
    int32_t sy0 = max(0, gpu_floor_div((int64_t)floor(h_lo_y) - oy, cell_nm));
    int32_t sy1 = min(gy - 1, gpu_floor_div((int64_t)ceil(h_hi_y) - oy, cell_nm));
    for (int32_t scy = sy0; scy <= sy1; ++scy) {
        for (int32_t scx = sx0; scx <= sx1; ++scx) {
            size_t scid = (size_t)scy * (size_t)gx + (size_t)scx;
            for (uint32_t sk = cell_off[scid]; sk < cell_off[scid + 1]; ++sk) {
                Edge c = edges[cell_edges[sk]];
                if (c.poly_id != a.poly_id) continue;
                if (a.y0 == a.y1 && c.x0 == c.x1) {
                    if ((double)max(c.y0, c.y1) <= my0 - h || (double)min(c.y0, c.y1) >= my0 + h) continue;
                    if (scy > sy0 && (int64_t)min(c.y0, c.y1) < (int64_t)oy + (int64_t)scy * (int64_t)cell_nm) continue;
                    double cand_x = (c.y1 < c.y0) ? ((double)c.x0 + h) : ((double)c.x0 - h);
                    if (cand_x >= (double)ax0 - h && cand_x <= (double)ax1 + h && test_sq(cand_x, my0))
                        return true;
                } else if (a.x0 == a.x1 && c.y0 == c.y1) {
                    if ((double)max(c.x0, c.x1) <= mx0 - h || (double)min(c.x0, c.x1) >= mx0 + h) continue;
                    if (scx > sx0 && (int64_t)min(c.x0, c.x1) < (int64_t)ox + (int64_t)scx * (int64_t)cell_nm) continue;
                    double cand_y = (c.x1 > c.x0) ? ((double)c.y0 + h) : ((double)c.y0 - h);
                    if (cand_y >= (double)ay0 - h && cand_y <= (double)ay1 + h && test_sq(mx0, cand_y))
                        return true;
                }
            }
        }
    }
    return false;
}

__global__ void k_wide_space(
    const PolyBBox* __restrict__ pbbox,
    const Edge* __restrict__ edges, uint32_t n_edges,
    const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t wide_nm, int32_t wide_s_nm,
    uint32_t* __restrict__ out_vios, uint32_t* __restrict__ out_overflow
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= n_edges) return;
    Edge a = edges[ei];
    PolyBBox bb = pbbox[a.poly_id];
    if ((int64_t)bb.x1 - bb.x0 <= wide_nm || (int64_t)bb.y1 - bb.y0 <= wide_nm) return;
    double dax = (double)a.x1 - a.x0, day = (double)a.y1 - a.y0;
    double len = sqrt(dax * dax + day * day);
    if (len <= 0.0) return;

    double tx = dax / len, ty = day / len;
    double nx = -ty, ny = tx;
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    int64_t ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    bool is_short = (len <= (double)wide_nm);
    int short_state = -1; // lazy-evaluated ONLY if edge a actually has a neighbor b < wide_s_nm!

    int32_t cx0 = max(0, gpu_floor_div(ax0 - wide_s_nm - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 + wide_s_nm - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - wide_s_nm - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 + wide_s_nm - oy, cell_nm));
    double ws2 = (double)wide_s_nm * (double)wide_s_nm;
    double in_x = nx * (double)wide_nm, in_y = ny * (double)wide_nm;
    double cached_blk_lo = 1.0, cached_blk_hi = -1.0;

    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                Edge b = edges[cell_edges[k]];
                int64_t bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                int64_t by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                int64_t bdx = max((int64_t)0, max(ax0 - bx1, bx0 - ax1));
                int64_t bdy = max((int64_t)0, max(ay0 - by1, by0 - ay1));
                if ((double)(bdx * bdx + bdy * bdy) >= ws2) continue;
                if (b.poly_id == a.poly_id) {
                    if ((a.x1 == b.x0 && a.y1 == b.y0) || (b.x1 == a.x0 && b.y1 == a.y0)) continue;
                    double pax, pay, pbx, pby;
                    double d2 = seg_seg_closest(a, b, pax, pay, pbx, pby);
                    if (d2 <= 0.0 || d2 >= ws2) continue;
                    double nbx = -((double)b.y1 - b.y0), nby = ((double)b.x1 - b.x0);
                    double vx = pbx - pax, vy = pby - pay;
                    if (!(vx * nx + vy * ny < 0.0 && (-vx) * nbx + (-vy) * nby < 0.0)) continue;
                    double mx = 0.5 * (pax + pbx), my = 0.5 * (pay + pby);
                    double dl = sqrt(d2);
                    double px_o = (-vy / dl) * 0.05, py_o = (vx / dl) * 0.05;
                    if (point_in_region_f(mx + px_o, my + py_o, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, (int64_t)a.poly_id) ||
                        point_in_region_f(mx - px_o, my - py_o, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, (int64_t)a.poly_id))
                        continue;
                } else {
                    if (seg_seg_d2(a, b) >= ws2) continue;
                }
                if (is_short) {
                    if (short_state == 0) return;
                    int any_wide = 0;
                    if (ws_check_short_edge_wide(
                            a, b, ws2, len, tx, ty, nx, ny, ax0, ax1, ay0, ay1,
                            edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, wide_nm, any_wide)) {
                        atomicAdd(out_vios, 1u); return;
                    }
                    if (!any_wide) { short_state = 0; return; }
                    continue;
                }

                // Compute conservative projection range [p_lo, p_hi] on edge a that is within < wide_s_nm of b
                double pb0 = ((double)b.x0 - a.x0) * tx + ((double)b.y0 - a.y0) * ty;
                double pb1 = ((double)b.x1 - a.x0) * tx + ((double)b.y1 - a.y0) * ty;
                double p_lo = fmax(0.0, fmin(pb0, pb1) - (double)wide_s_nm);
                double p_hi = fmin(len, fmax(pb0, pb1) + (double)wide_s_nm);
                if (p_lo >= cached_blk_lo && p_hi <= cached_blk_hi) continue;

                // Exact O(1)-memory LOCAL-WINDOW sweep over [p_lo, p_hi] (200x faster on 3mm rails!)
                double t = p_lo;
                bool sweep_done = false;
                for (int guard = 0; guard < 65536; ++guard) {
                    if (t > p_hi) { sweep_done = true; break; }
                    if (t >= cached_blk_lo && t < cached_blk_hi) { t = cached_blk_hi + 1e-3; continue; }
                    // Stage 1: fast thin perpendicular slice at t (checks 1..5 cells instead of 50+ on narrow power grids!)
                    double px_t = (double)a.x0 + t * tx, py_t = (double)a.y0 + t * ty;
                    double rqx0 = fmin(px_t, px_t + in_x) - 1.0, rqx1 = fmax(px_t, px_t + in_x) + 1.0;
                    double rqy0 = fmin(py_t, py_t + in_y) - 1.0, rqy1 = fmax(py_t, py_t + in_y) + 1.0;
                    int32_t rcx0 = max(0, gpu_floor_div((int64_t)floor(rqx0) - ox, cell_nm));
                    int32_t rcx1 = min(gx - 1, gpu_floor_div((int64_t)ceil(rqx1) - ox, cell_nm));
                    int32_t rcy0 = max(0, gpu_floor_div((int64_t)floor(rqy0) - oy, cell_nm));
                    int32_t rcy1 = min(gy - 1, gpu_floor_div((int64_t)ceil(rqy1) - oy, cell_nm));
                    double block_end = -1.0;
                    for (int32_t rcy = rcy0; rcy <= rcy1 && block_end <= p_hi; ++rcy) {
                        for (int32_t rcx = rcx0; rcx <= rcx1 && block_end <= p_hi; ++rcx) {
                            size_t rcid = (size_t)rcy * (size_t)gx + (size_t)rcx;
                            for (uint32_t rk = cell_off[rcid]; rk < cell_off[rcid + 1]; ++rk) {
                                Edge c = edges[cell_edges[rk]];
                                if (c.poly_id != a.poly_id) continue;
                                double dcx = (double)c.x1 - c.x0, dcy = (double)c.y1 - c.y0;
                                double clen = sqrt(dcx * dcx + dcy * dcy);
                                if (clen <= 0.0 || (dcx * tx + dcy * ty) > -0.5 * clen) continue;
                                double d0 = ((double)c.x0 - a.x0) * nx + ((double)c.y0 - a.y0) * ny;
                                double d1 = ((double)c.x1 - a.x0) * nx + ((double)c.y1 - a.y0) * ny;
                                double s_lo = 0.0, s_hi = 1.0, dd = d1 - d0;
                                if (fabs(dd) <= 1e-12) { if (d0 <= 0.0 || d0 > (double)wide_nm) continue; }
                                else {
                                    double r0 = (0.0 - d0) / dd, r1 = ((double)wide_nm - d0) / dd;
                                    if (r0 > r1) { double tmp = r0; r0 = r1; r1 = tmp; }
                                    s_lo = fmax(s_lo, r0); s_hi = fmin(s_hi, r1);
                                    if (s_hi <= s_lo) continue;
                                }
                                double cp0 = ((double)c.x0 - a.x0) * tx + ((double)c.y0 - a.y0) * ty;
                                double cp1 = ((double)c.x1 - a.x0) * tx + ((double)c.y1 - a.y0) * ty;
                                double q0 = cp0 + s_lo * (cp1 - cp0), q1 = cp0 + s_hi * (cp1 - cp0);
                                double ov0 = fmax(0.0, fmin(q0, q1)), ov1 = fmin(len, fmax(q0, q1));
                                if (ov1 <= ov0) continue;
                                if (ov0 <= 0.0 && ov1 >= len) return;
                                if ((ov1 - ov0) > (cached_blk_hi - cached_blk_lo)) { cached_blk_lo = ov0; cached_blk_hi = ov1; }
                                if (ov0 <= t && t < ov1) {
                                    block_end = fmax(block_end, ov1);
                                    if (block_end > p_hi) break;
                                }
                            }
                        }
                    }
                    if (block_end >= 0.0) { t = block_end + 1e-3; continue; }
                    // Stage 2: t is unblocked — scan full local [t - wide_nm, t + wide_nm] window to measure exact run length
                    double win_lo = fmax(0.0, t - (double)wide_nm - 2.0);
                    double win_hi = fmin(len, t + (double)wide_nm + 2.0);
                    double sx0 = (double)a.x0 + win_lo * tx, sy0 = (double)a.y0 + win_lo * ty;
                    double sx1 = (double)a.x0 + win_hi * tx, sy1 = (double)a.y0 + win_hi * ty;
                    double qx0_d = fmin(fmin(sx0, sx1), fmin(sx0 + in_x, sx1 + in_x));
                    double qx1_d = fmax(fmax(sx0, sx1), fmax(sx0 + in_x, sx1 + in_x));
                    double qy0_d = fmin(fmin(sy0, sy1), fmin(sy0 + in_y, sy1 + in_y));
                    double qy1_d = fmax(fmax(sy0, sy1), fmax(sy0 + in_y, sy1 + in_y));
                    int32_t wcx0 = max(0, gpu_floor_div((int64_t)floor(qx0_d) - ox, cell_nm));
                    int32_t wcx1 = min(gx - 1, gpu_floor_div((int64_t)ceil(qx1_d) - ox, cell_nm));
                    int32_t wcy0 = max(0, gpu_floor_div((int64_t)floor(qy0_d) - oy, cell_nm));
                    int32_t wcy1 = min(gy - 1, gpu_floor_div((int64_t)ceil(qy1_d) - oy, cell_nm));

                    double run_lo = win_lo, run_hi = win_hi;
                    for (int32_t wcy = wcy0; wcy <= wcy1 && block_end <= p_hi; ++wcy) {
                        for (int32_t wcx = wcx0; wcx <= wcx1 && block_end <= p_hi; ++wcx) {
                            size_t wcid = (size_t)wcy * (size_t)gx + (size_t)wcx;
                            for (uint32_t wk = cell_off[wcid]; wk < cell_off[wcid + 1]; ++wk) {
                                Edge c = edges[cell_edges[wk]];
                                if (c.poly_id != a.poly_id) continue;
                                double dcx = (double)c.x1 - c.x0, dcy = (double)c.y1 - c.y0;
                                double clen = sqrt(dcx * dcx + dcy * dcy);
                                if (clen <= 0.0) continue;
                                if ((dcx * tx + dcy * ty) > -0.5 * clen) continue;
                                double d0 = ((double)c.x0 - a.x0) * nx + ((double)c.y0 - a.y0) * ny;
                                double d1 = ((double)c.x1 - a.x0) * nx + ((double)c.y1 - a.y0) * ny;
                                // Clip c to the exact interior depth band 0 < d(s) <= wide_nm (s in [0, 1])!
                                double s_lo = 0.0, s_hi = 1.0;
                                double dd = d1 - d0;
                                if (fabs(dd) <= 1e-12) {
                                    if (d0 <= 0.0 || d0 > (double)wide_nm) continue;
                                } else {
                                    double r0 = (0.0 - d0) / dd, r1 = ((double)wide_nm - d0) / dd;
                                    if (r0 > r1) { double tmp = r0; r0 = r1; r1 = tmp; }
                                    s_lo = fmax(s_lo, r0); s_hi = fmin(s_hi, r1);
                                    if (s_hi <= s_lo) continue;
                                }
                                double cp0 = ((double)c.x0 - a.x0) * tx + ((double)c.y0 - a.y0) * ty;
                                double cp1 = ((double)c.x1 - a.x0) * tx + ((double)c.y1 - a.y0) * ty;
                                double q0 = cp0 + s_lo * (cp1 - cp0);
                                double q1 = cp0 + s_hi * (cp1 - cp0);
                                double ov0 = fmax(0.0, fmin(q0, q1)), ov1 = fmin(len, fmax(q0, q1));
                                if (ov1 <= ov0) continue;
                                if (ov0 <= 0.0 && ov1 >= len) return; // entire edge a is <= wide_nm!
                                if ((ov1 - ov0) > (cached_blk_hi - cached_blk_lo)) {
                                    cached_blk_lo = ov0; cached_blk_hi = ov1;
                                }
                                if (ov0 <= t && t < ov1) {
                                    block_end = fmax(block_end, ov1);
                                    if (block_end > p_hi) break;
                                } else if (ov1 <= t) {
                                    run_lo = fmax(run_lo, ov1);
                                } else {
                                    run_hi = fmin(run_hi, ov0);
                                }
                            }
                        }
                    }
                    if (block_end >= 0.0) {
                        t = block_end + 1e-3;
                        continue;
                    }
                    if (run_hi - run_lo > (double)wide_nm) {
                        // Exact distance from this proven-wide unobstructed sub-segment [run_lo, run_hi] to b!
                        Edge sub_a = a;
                        sub_a.x0 = (int32_t)llround((double)a.x0 + run_lo * tx);
                        sub_a.y0 = (int32_t)llround((double)a.y0 + run_lo * ty);
                        sub_a.x1 = (int32_t)llround((double)a.x0 + run_hi * tx);
                        sub_a.y1 = (int32_t)llround((double)a.y0 + run_hi * ty);
                        if (seg_seg_d2(sub_a, b) < ws2) {
                            atomicAdd(out_vios, 1u);
                            return;
                        }
                    } else if (run_hi > run_lo && (run_lo <= 1e-3 || run_hi >= len - 1e-3)) {
                        // Wide region may overhang past the start/end of edge a: check square witness clipped to sub_a!
                        Edge sub_a = a;
                        sub_a.x0 = (int32_t)llround((double)a.x0 + run_lo * tx);
                        sub_a.y0 = (int32_t)llround((double)a.y0 + run_lo * ty);
                        sub_a.x1 = (int32_t)llround((double)a.x0 + run_hi * tx);
                        sub_a.y1 = (int32_t)llround((double)a.y0 + run_hi * ty);
                        if (seg_seg_d2(sub_a, b) < ws2) {
                            int64_t sax0 = min(sub_a.x0, sub_a.x1), sax1 = max(sub_a.x0, sub_a.x1);
                            int64_t say0 = min(sub_a.y0, sub_a.y1), say1 = max(sub_a.y0, sub_a.y1);
                            int dummy_any = 0;
                            if (ws_check_short_edge_wide(sub_a, b, ws2, run_hi - run_lo, tx, ty, nx, ny,
                                                         sax0, sax1, say0, say1, edges, cell_off, cell_edges,
                                                         gx, gy, ox, oy, cell_nm, wide_nm, dummy_any)) {
                                atomicAdd(out_vios, 1u);
                                return;
                            }
                        }
                    }
                    if (run_hi >= p_hi) { sweep_done = true; break; }
                    t = run_hi + 1e-3;
                }
                if (!sweep_done) { atomicAdd(out_overflow, 1u); return; }
            }
        }
    }
}

// ============================================================================
// [4] MIN_AREA Kernels (Exact int64 Shoelace per polygon, hull - holes!)
// ============================================================================
__global__ void k_poly_area_accum(
    const Edge* __restrict__ edges, uint32_t n_edges,
    int32_t ox, int32_t oy,
    unsigned long long* __restrict__ poly_area2_signed // two's-complement int64 sum!
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_edges) return;
    Edge e = edges[i];
    int64_t x0 = (int64_t)e.x0 - ox, y0 = (int64_t)e.y0 - oy;
    int64_t x1 = (int64_t)e.x1 - ox, y1 = (int64_t)e.y1 - oy;
    int64_t term = x0 * y1 - x1 * y0;
    if (term != 0) {
        atomicAdd(&poly_area2_signed[e.poly_id], (unsigned long long)term);
    }
}

__global__ void k_poly_area_check(
    const unsigned long long* __restrict__ poly_area2_signed, uint32_t n_polys,
    int64_t min_area2_nm2, uint32_t* __restrict__ out_vios
) {
    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_polys) return;
    int64_t a2 = (int64_t)poly_area2_signed[p];
    if (a2 < 0) a2 = -a2;
    if (a2 > 0 && a2 < min_area2_nm2) atomicAdd(out_vios, 1u);
}

// ============================================================================
// [5] SEPARATION Kernel (Cross-layer Euclidean spacing between Layer A and B)
// ============================================================================
__global__ void k_separation(
    const Edge* __restrict__ edges_a, uint32_t na,
    const uint32_t* __restrict__ off_a, const uint32_t* __restrict__ ce_a,
    int32_t gxa, int32_t gya, int32_t oxa, int32_t oya, int32_t cell_a,
    const Edge* __restrict__ edges_b,
    const uint32_t* __restrict__ off_b, const uint32_t* __restrict__ ce_b,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t min_s_nm, int skip_touching_or_inside,
    uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= na) return;
    Edge a = edges_a[ei];
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    int64_t ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);

    int32_t cx0 = max(0, gpu_floor_div(ax0 - min_s_nm - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 + min_s_nm - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - min_s_nm - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 + min_s_nm - oy, cell_nm));
    int64_t ms2 = (int64_t)min_s_nm * (int64_t)min_s_nm;

    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = off_b[cid]; k < off_b[cid + 1]; ++k) {
                Edge b = edges_b[ce_b[k]];
                int64_t bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                int64_t by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                int64_t bdx = max((int64_t)0, max(ax0 - bx1, bx0 - ax1));
                int64_t bdy = max((int64_t)0, max(ay0 - by1, by0 - ay1));
                int64_t d2 = bdx * bdx + bdy * bdy;
                if (d2 >= ms2) continue;
                double pax, pay, pbx, pby;
                double sd2 = seg_seg_closest(a, b, pax, pay, pbx, pby);
                if (sd2 >= (double)ms2) continue;
                if (skip_touching_or_inside) {
                    if (sd2 <= 0.0) {
                        // Distinguish true interior crossing (e.g. Poly2 crossing COMP at a clean MOSFET gate -> SKIP)
                        // from 0nm exterior-to-exterior abutment (e.g. Nwell touching NCOMP at 0nm -> FIRE DF.16/DF.19/SB.3!).
                        if (segs_intersect(a, b)) continue;
                        double dax = (double)a.x1 - a.x0, day = (double)a.y1 - a.y0;
                        double dbx = (double)b.x1 - b.x0, dby = (double)b.y1 - b.y0;
                        double la2 = dax * dax + day * day, lb2 = dbx * dbx + dby * dby;
                        double cross = dax * dby - day * dbx;
                        double dot = dax * dbx + day * dby;
                        if (cross * cross <= 1e-12 * la2 * lb2) {
                            // Collinear touching edges: FIRE iff opposing directions (exterior-to-exterior 0nm gap!)
                            if (dot >= 0.0) continue;
                            atomicAdd(out_vios, 1u);
                            return;
                        }
                        // Non-collinear 0nm corner touch: skip if either edge enters the other polygon (whole-edge mid OR local touch wedge!)
                        double amx, bmx; int64_t amy, bmy;
                        edge_inward_mid(a, amx, amy);
                        edge_inward_mid(b, bmx, bmy);
                        double la = sqrt(la2), lb = sqrt(lb2);
                        double tax = dax / la, tay = day / la, tbx = dbx / lb, tby = dby / lb;
                        double sa = (((pax - (double)a.x0) * tax + (pay - (double)a.y0) * tay) < 0.5 * la) ? 1.0 : -1.0;
                        double sb = (((pax - (double)b.x0) * tbx + (pay - (double)b.y0) * tby) < 0.5 * lb) ? 1.0 : -1.0;
                        double st_a = fmin(0.25, 0.25 * la), st_b = fmin(0.25, 0.25 * lb);
                        double lax = pax + sa * st_a * tax - 0.1 * tay, lay = pay + sa * st_a * tay + 0.1 * tax;
                        double lbx = pax + sb * st_b * tbx - 0.1 * tby, lby = pay + sb * st_b * tby + 0.1 * tbx;
                        if (point_in_region_f(amx, (double)amy, edges_b, off_b, ce_b, gx, gy, ox, oy, cell_nm, (int64_t)b.poly_id) ||
                            point_in_region_f(bmx, (double)bmy, edges_a, off_a, ce_a, gxa, gya, oxa, oya, cell_a, (int64_t)a.poly_id) ||
                            point_in_region_f(lax, lay, edges_b, off_b, ce_b, gx, gy, ox, oy, cell_nm, (int64_t)b.poly_id) ||
                            point_in_region_f(lbx, lby, edges_a, off_a, ce_a, gxa, gya, oxa, oya, cell_a, (int64_t)a.poly_id)) {
                            continue;
                        }
                        atomicAdd(out_vios, 1u);
                        return;
                    }
                    double nax_out = (double)a.y1 - a.y0, nay_out = -((double)a.x1 - a.x0);
                    double nbx_out = (double)b.y1 - b.y0, nby_out = -((double)b.x1 - b.x0);
                    double vx = pbx - pax, vy = pby - pay;
                    if (vx * nax_out + vy * nay_out <= 0.0) continue;
                    if ((-vx) * nbx_out + (-vy) * nby_out <= 0.0) continue;
                    double mx = 0.5 * (pax + pbx), my = 0.5 * (pay + pby);
                    if (point_in_region_f(mx, my, edges_a, off_a, ce_a, gxa, gya, oxa, oya, cell_a, (int64_t)a.poly_id)) continue;
                    if (point_in_region_f(mx, my, edges_b, off_b, ce_b, gx, gy, ox, oy, cell_nm, (int64_t)b.poly_id)) continue;
                }
                atomicAdd(out_vios, 1u);
                return;
            }
        }
    }
}

// ============================================================================
// [6] ENCLOSING Kernel (General Polygon-in-Polygon Containment + Clearance)
// ============================================================================
__global__ void k_enclosing_general(
    const Edge* __restrict__ inner_edges, uint32_t n_inner,
    const Edge* __restrict__ outer_edges,
    const uint32_t* __restrict__ off_o, const uint32_t* __restrict__ ce_o,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t min_enc_nm, int32_t eol_enc_nm,
    uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= n_inner) return;
    Edge a = inner_edges[ei];
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    int64_t ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);

    // 1. Verify inner edge inward-shifted midpoint (all dirs 0..4!) lies strictly INSIDE outer!
    double mx; int64_t my_i;
    edge_inward_mid(a, mx, my_i);
    if (!point_in_region(mx, my_i, outer_edges, off_o, ce_o, gx, gy, ox, oy, cell_nm)) {
        atomicAdd(out_vios, 1u);
        return;
    }

    // 2. Check both crossing (even when min_enc_nm == 0) AND minimum clearance to outer boundary edges!
    int64_t rad = max((int64_t)1, max((int64_t)min_enc_nm, (int64_t)eol_enc_nm));
    int32_t cx0 = max(0, gpu_floor_div(ax0 - rad - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 + rad - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - rad - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 + rad - oy, cell_nm));
    int64_t me2 = (int64_t)min_enc_nm * (int64_t)min_enc_nm;

    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = off_o[cid]; k < off_o[cid + 1]; ++k) {
                Edge b = outer_edges[ce_o[k]];
                if (segs_intersect(a, b)) { atomicAdd(out_vios, 1u); return; }
                if (min_enc_nm <= 0) continue;
                int64_t bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                int64_t by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                int64_t bdx = max((int64_t)0, max(ax0 - bx1, bx0 - ax1));
                int64_t bdy = max((int64_t)0, max(ay0 - by1, by0 - ay1));
                if (bdx * bdx + bdy * bdy >= me2) continue;
                if (a.dir <= 3 && b.dir <= 3) {
                    atomicAdd(out_vios, 1u);
                    return;
                } else if (seg_seg_d2(a, b) < (double)me2) {
                    atomicAdd(out_vios, 1u);
                    return;
                }
            }
        }
    }
}

// Reverse check for ENCLOSING: detect any hole edge of Outer lying strictly INSIDE Inner!
__global__ void k_outer_hole_in_inner(
    const Edge* __restrict__ outer_edges, uint32_t n_outer,
    const Edge* __restrict__ inner_edges,
    const uint32_t* __restrict__ off_i, const uint32_t* __restrict__ ce_i,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= n_outer) return;
    Edge a = outer_edges[ei];
    if ((a.flags & 1u) == 0) return; // hole edges of Outer only!
    double mx = 0.5 * ((double)a.x0 + a.x1);
    int64_t my_i = ((int64_t)a.y0 + a.y1) / 2;
    if (point_in_region(mx, my_i, inner_edges, off_i, ce_i, gx, gy, ox, oy, cell_nm)) {
        atomicAdd(out_vios, 1u);
    }
}

// ============================================================================
// [7] FORBIDDEN_OVERLAP Kernel (Zero intersection/containment allowed!)
// ============================================================================
__global__ void k_forbidden_overlap(
    const Edge* __restrict__ edges_a, uint32_t na,
    const Edge* __restrict__ edges_b,
    const uint32_t* __restrict__ off_b, const uint32_t* __restrict__ ce_b,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t b_max_pw, int skip_cross,
    uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= na) return;
    Edge a = edges_a[ei];
    // Exact 1-edge-per-polygon deep containment check (edges_a is grouped by poly_id; any crossing is caught below!)
    if (ei == 0 || edges_a[ei - 1].poly_id != a.poly_id) {
        double mx; int64_t my_i;
        edge_inward_mid(a, mx, my_i);
        if (point_in_region(mx, my_i, edges_b, off_b, ce_b, gx, gy, ox, oy, cell_nm, (int64_t)b_max_pw)) {
            atomicAdd(out_vios, 1u);
            return;
        }
    }
    if (skip_cross) return;
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    int64_t ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    int32_t cx0 = max(0, gpu_floor_div(ax0 - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 - oy, cell_nm));
    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = off_b[cid]; k < off_b[cid + 1]; ++k) {
                if (segs_intersect(a, edges_b[ce_b[k]])) {
                    atomicAdd(out_vios, 1u);
                    return;
                }
            }
        }
    }
}

__global__ void k_net_forbidden_overlap(
    const Edge* __restrict__ edges_a, const uint32_t* __restrict__ poly_net_a, uint32_t na,
    const Edge* __restrict__ edges_b, const uint32_t* __restrict__ poly_net_b,
    const uint32_t* __restrict__ off_b, const uint32_t* __restrict__ ce_b,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int want_same_net, uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= na) return;
    Edge a = edges_a[ei];
    uint32_t net_a = poly_net_a[a.poly_id];
    double mx; int64_t my_i;
    edge_inward_mid(a, mx, my_i);
    uint32_t hit_pid = 0;
    if (point_in_region_hit(mx, (double)my_i, edges_b, off_b, ce_b, gx, gy, ox, oy, cell_nm, hit_pid)) {
        uint32_t net_b = poly_net_b[hit_pid];
        bool same = (net_a != 0 && net_b != 0 && net_a == net_b);
        if (want_same_net ? same : !same) { atomicAdd(out_vios, 1u); return; }
    }
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    int64_t ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    int32_t cx0 = max(0, gpu_floor_div(ax0 - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 - oy, cell_nm));
    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = off_b[cid]; k < off_b[cid + 1]; ++k) {
                Edge b = edges_b[ce_b[k]];
                uint32_t net_b = poly_net_b[b.poly_id];
                bool same = (net_a != 0 && net_b != 0 && net_a == net_b);
                if (want_same_net ? !same : same) continue;
                if (segs_intersect(a, b)) { atomicAdd(out_vios, 1u); return; }
            }
        }
    }
}

// ============================================================================
// [8] VIA_ARRAY Kernel (Exact size + base spacing + >=4x4 Dense Array Spacing!)
// ============================================================================
__global__ void k_via_array(
    const ViaBox* __restrict__ vias, uint32_t n_vias,
    const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_idx,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t exact_nm, int32_t min_s_nm, int32_t arr_s_nm,
    int32_t max_w, int32_t max_h,
    uint32_t* __restrict__ out_vios
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_vias) return;
    ViaBox a = vias[i];
    int64_t w = (int64_t)a.x1 - a.x0, h = (int64_t)a.y1 - a.y0;

    uint32_t vios = 0;
    if (w != exact_nm || h != exact_nm) vios++;

    // Base spacing check (order-independent) + detect array-zone neighbors (< arr_s_nm)
    int32_t rad = max(min_s_nm, arr_s_nm);
    int32_t cx0 = max(0, gpu_floor_div((int64_t)a.x0 - rad - max_w - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div((int64_t)a.x1 + rad - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div((int64_t)a.y0 - rad - max_h - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div((int64_t)a.y1 + rad - oy, cell_nm));

    int64_t min_s2 = (int64_t)min_s_nm * (int64_t)min_s_nm;
    int64_t arr_s2 = (int64_t)arr_s_nm * (int64_t)arr_s_nm;
    uint32_t tight_nbrs[16];
    int n_tight = 0;

    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                uint32_t j = cell_idx[k];
                if (j == i) continue;
                ViaBox b = vias[j];
                int64_t dx = max((int64_t)0, max((int64_t)a.x0 - b.x1, (int64_t)b.x0 - a.x1));
                int64_t dy = max((int64_t)0, max((int64_t)a.y0 - b.y1, (int64_t)b.y0 - a.y1));
                int64_t d2 = dx * dx + dy * dy;
                if (j > i && d2 < min_s2) vios++;
                if (d2 >= min_s2 && d2 < arr_s2) {
                    if (n_tight < 16) tight_nbrs[n_tight++] = j;
                }
            }
        }
    }

    // Symmetric 4-way connected-component BFS + TRUE contiguous >=4x4 2D dense sub-block check!
    // Works for BOTH orthogonal AND staggered 4x4 arrays while passing 1-wide/2-wide L-shapes,
    // 2-wide hollow rings, AND non-array pairs adjacent to a legal 280nm 4x4 array!
    if (n_tight > 0 && arr_s_nm > min_s_nm) {
        int64_t link_gap = arr_s_nm;
        int64_t link_gap2 = link_gap * link_gap;
        uint32_t q_idx[64];
        int q_head = 0, q_tail = 0;
        q_idx[q_tail++] = i;
        bool arr_hit = false;

        while (q_head < q_tail && q_tail < 64) {
            ViaBox cur = vias[q_idx[q_head++]];
            int32_t wx0 = max(0, gpu_floor_div((int64_t)cur.x0 - link_gap - max_w - ox, cell_nm));
            int32_t wx1 = min(gx - 1, gpu_floor_div((int64_t)cur.x1 + link_gap - ox, cell_nm));
            int32_t wy0 = max(0, gpu_floor_div((int64_t)cur.y0 - link_gap - max_h - oy, cell_nm));
            int32_t wy1 = min(gy - 1, gpu_floor_div((int64_t)cur.y1 + link_gap - oy, cell_nm));

            for (int32_t cy = wy0; cy <= wy1 && q_tail < 64; ++cy) {
                for (int32_t cx = wx0; cx <= wx1 && q_tail < 64; ++cx) {
                    size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
                    for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1] && q_tail < 64; ++k) {
                        uint32_t j = cell_idx[k];
                        bool seen = false;
                        for (int t = 0; t < q_tail; ++t) if (q_idx[t] == j) { seen = true; break; }
                        if (seen) continue;
                        ViaBox b = vias[j];
                        int64_t dx = max((int64_t)0, max((int64_t)cur.x0 - b.x1, (int64_t)b.x0 - cur.x1));
                        int64_t dy = max((int64_t)0, max((int64_t)cur.y0 - b.y1, (int64_t)b.y0 - cur.y1));
                        if (dx * dx + dy * dy <= link_gap2) q_idx[q_tail++] = j;
                    }
                }
            }
        }
        if (q_tail >= 16) {
            // Orientation-invariant multi-run >=4x4 sub-block detector (runs both Y-rows x X-runs AND transposed X-cols x Y-runs!)
            auto check_4x4_axis = [&](bool transpose) -> bool {
                auto get_u0 = [&](const ViaBox& vb) -> int32_t { return transpose ? vb.y0 : vb.x0; };
                auto get_u1 = [&](const ViaBox& vb) -> int32_t { return transpose ? vb.y1 : vb.x1; };
                auto get_v0 = [&](const ViaBox& vb) -> int32_t { return transpose ? vb.x0 : vb.y0; };
                auto get_v1 = [&](const ViaBox& vb) -> int32_t { return transpose ? vb.x1 : vb.y1; };
                int32_t row_v0[32], row_v1[32];
                int32_t run_u0[32][4], run_u1[32][4];
                int row_rcnt[32];
                int n_rows = 0;
                int32_t max_row_h = exact_nm + exact_nm / 2;
                for (int t = 0; t < q_tail; ++t) {
                    ViaBox vb = vias[q_idx[t]];
                    int32_t v0 = get_v0(vb), v1 = get_v1(vb);
                    int ri = -1;
                    for (int r = 0; r < n_rows; ++r) {
                        if (!(v1 < row_v0[r] || v0 > row_v1[r]) &&
                            (max(row_v1[r], v1) - min(row_v0[r], v0) <= max_row_h)) { ri = r; break; }
                    }
                    if (ri < 0 && n_rows < 32) {
                        row_v0[n_rows] = v0; row_v1[n_rows] = v1; n_rows++;
                    } else if (ri >= 0) {
                        row_v0[ri] = min(row_v0[ri], v0);
                        row_v1[ri] = max(row_v1[ri], v1);
                    }
                }
                if (n_rows < 4) return false;
                for (int r1 = 0; r1 < n_rows - 1; ++r1)
                    for (int r2 = r1 + 1; r2 < n_rows; ++r2)
                        if (row_v0[r2] < row_v0[r1]) {
                            int32_t tv0 = row_v0[r1]; row_v0[r1] = row_v0[r2]; row_v0[r2] = tv0;
                            int32_t tv1 = row_v1[r1]; row_v1[r1] = row_v1[r2]; row_v1[r2] = tv1;
                        }
                for (int r = 0; r < n_rows; ++r) {
                    row_rcnt[r] = 0;
                    int32_t us0[64], us1[64];
                    int cnt = 0;
                    for (int t = 0; t < q_tail; ++t) {
                        ViaBox vb = vias[q_idx[t]];
                        int32_t v0 = get_v0(vb), v1 = get_v1(vb);
                        if (!(v1 < row_v0[r] || v0 > row_v1[r])) {
                            us0[cnt] = get_u0(vb); us1[cnt] = get_u1(vb); cnt++;
                        }
                    }
                    if (cnt < 4) continue;
                    for (int p = 0; p < cnt - 1; ++p)
                        for (int q = p + 1; q < cnt; ++q)
                            if (us0[q] < us0[p]) {
                                int32_t t0 = us0[p]; us0[p] = us0[q]; us0[q] = t0;
                                int32_t t1 = us1[p]; us1[p] = us1[q]; us1[q] = t1;
                            }
                    int run_start = 0, run_len = 1;
                    int32_t cur_max_u1 = us1[0];
                    for (int p = 1; p < cnt; ++p) {
                        if ((int64_t)us0[p] - cur_max_u1 <= link_gap) {
                            run_len++;
                            if (us1[p] > cur_max_u1) cur_max_u1 = us1[p];
                        } else {
                            if (run_len >= 4 && row_rcnt[r] < 4) {
                                int rc = row_rcnt[r]++;
                                run_u0[r][rc] = us0[run_start]; run_u1[r][rc] = cur_max_u1;
                            }
                            run_start = p; run_len = 1; cur_max_u1 = us1[p];
                        }
                    }
                    if (run_len >= 4 && row_rcnt[r] < 4) {
                        int rc = row_rcnt[r]++;
                        run_u0[r][rc] = us0[run_start]; run_u1[r][rc] = cur_max_u1;
                    }
                }
                auto in_chain = [&](const ViaBox& vb, int r0, const int ks[4]) -> bool {
                    int32_t u0 = get_u0(vb), u1 = get_u1(vb), v0 = get_v0(vb), v1 = get_v1(vb);
                    for (int d = 0; d < 4; ++d) {
                        int rr = r0 + d, kk = ks[d];
                        if (!(v1 < row_v0[rr] || v0 > row_v1[rr]) &&
                            u0 >= run_u0[rr][kk] && u1 <= run_u1[rr][kk]) return true;
                    }
                    return false;
                };
                for (int r0 = 0; r0 + 3 < n_rows; ++r0) {
                    if (row_rcnt[r0] == 0 || row_rcnt[r0 + 1] == 0 || row_rcnt[r0 + 2] == 0 || row_rcnt[r0 + 3] == 0) continue;
                    bool vgaps_ok = true;
                    for (int d = 0; d < 3; ++d) {
                        if ((int64_t)row_v0[r0 + d + 1] - row_v1[r0 + d] > link_gap) { vgaps_ok = false; break; }
                    }
                    if (!vgaps_ok) continue;
                    for (int k0 = 0; k0 < row_rcnt[r0]; ++k0) {
                        for (int k1 = 0; k1 < row_rcnt[r0 + 1]; ++k1) {
                            if ((int64_t)min(run_u1[r0][k0], run_u1[r0 + 1][k1]) - max(run_u0[r0][k0], run_u0[r0 + 1][k1]) < (int64_t)exact_nm * 2) continue;
                            for (int k2 = 0; k2 < row_rcnt[r0 + 2]; ++k2) {
                                if ((int64_t)min(run_u1[r0 + 1][k1], run_u1[r0 + 2][k2]) - max(run_u0[r0 + 1][k1], run_u0[r0 + 2][k2]) < (int64_t)exact_nm * 2) continue;
                                for (int k3 = 0; k3 < row_rcnt[r0 + 3]; ++k3) {
                                    if ((int64_t)min(run_u1[r0 + 2][k2], run_u1[r0 + 3][k3]) - max(run_u0[r0 + 2][k2], run_u0[r0 + 3][k3]) < (int64_t)exact_nm * 2) continue;
                                    int ks[4] = {k0, k1, k2, k3};
                                    if (!in_chain(a, r0, ks)) continue;
                                    for (int ti = 0; ti < n_tight; ++ti) {
                                        if (in_chain(vias[tight_nbrs[ti]], r0, ks)) return true;
                                    }
                                }
                            }
                        }
                    }
                }
                return false;
            };
            arr_hit = check_4x4_axis(false) || check_4x4_axis(true);
        }
        if (arr_hit) vios++;
    }
    if (vios) atomicAdd(out_vios, vios);
}

// ============================================================================
// [9] MIN_HOLE_AREA Kernel (DF.10 = 0.26 um^2, NP.8b/PP.8b = 0.35 um^2!)
// Accumulates exact CW hole loop area PER INDIVIDUAL HOLE LOOP (hole_id)!
// ============================================================================
__global__ void k_hole_area_accum(
    const Edge* __restrict__ edges,
    const uint32_t* __restrict__ edge_hole_id,
    uint32_t n_edges,
    int32_t ox, int32_t oy,
    unsigned long long* __restrict__ hole_area2_signed
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_edges) return;
    uint32_t hid = edge_hole_id[i];
    if (hid == 0xFFFFFFFFu) return; // not a hole edge
    Edge e = edges[i];
    int64_t x0 = (int64_t)e.x0 - ox, y0 = (int64_t)e.y0 - oy;
    int64_t x1 = (int64_t)e.x1 - ox, y1 = (int64_t)e.y1 - oy;
    int64_t term = x0 * y1 - x1 * y0;
    if (term != 0) atomicAdd(&hole_area2_signed[hid], (unsigned long long)term);
}

// ============================================================================
// [10] MAX_WIDTH Kernel (MSLOT*.0 max unslotted metal width 30 um, DF.2b!)
// Exact 2D inscribed-disk interior grid per polygon: detects ANY unslotted
// region > max_w_nm in both X & Y even when holes sit on both midlines!
// ============================================================================
__device__ __forceinline__ bool seg_hits_square(const Edge& e, double sx0, double sy0, double sx1, double sy1) {
    double ex0 = (double)min(e.x0, e.x1), ex1 = (double)max(e.x0, e.x1);
    double ey0 = (double)min(e.y0, e.y1), ey1 = (double)max(e.y0, e.y1);
    if (ex1 <= sx0 || ex0 >= sx1 || ey1 <= sy0 || ey0 >= sy1) return false;
    double dx = (double)e.x1 - e.x0, dy = (double)e.y1 - e.y0;
    double t0 = 0.0, t1 = 1.0;
    auto clip = [&](double p, double q) -> bool {
        if (fabs(p) <= 1e-12) return q > 0.0;
        double r = q / p;
        if (p < 0.0) { if (r > t1) return false; if (r > t0) t0 = r; }
        else         { if (r < t0) return false; if (r < t1) t1 = r; }
        return true;
    };
    if (!clip(-dx, (double)e.x0 - sx0) || !clip(dx, sx1 - (double)e.x0) ||
        !clip(-dy, (double)e.y0 - sy0) || !clip(dy, sy1 - (double)e.y0)) return false;
    return t1 > t0 + 1e-12;
}

__device__ inline bool max_width_check_witness(
    double px, double py, uint32_t pi,
    const Edge* __restrict__ edges, const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t max_w_nm, int linf_mode
) {
    // Strict > max_w_nm test square (half_w = 0.5*max_w_nm + 0.25 nm) so exact-limit shapes NEVER false-fire!
    double half_w = 0.5 * (double)max_w_nm + 0.25;
    double half_w2 = half_w * half_w;
    // Fast O(1) center-cell rejection BEFORE ray-casting or scanning 30x30 um neighborhood!
    int32_t ccx = gpu_floor_div((int64_t)floor(px) - ox, cell_nm);
    int32_t ccy = gpu_floor_div((int64_t)floor(py) - oy, cell_nm);
    if (ccx < 0 || ccx >= gx || ccy < 0 || ccy >= gy) return false;
    {
        size_t ccid = (size_t)ccy * (size_t)gx + (size_t)ccx;
        for (uint32_t k = cell_off[ccid]; k < cell_off[ccid + 1]; ++k) {
            Edge b = edges[cell_edges[k]];
            if (b.poly_id != pi) continue;
            if (linf_mode) {
                if (seg_hits_square(b, px - half_w, py - half_w, px + half_w, py + half_w)) return false;
            } else {
                double cx_t, cy_t;
                if (pt_seg_closest(px, py, b.x0, b.y0, b.x1, b.y1, cx_t, cy_t) <= half_w2) return false;
            }
        }
    }
    if (!point_in_region_f(px, py, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, (int64_t)pi)) return false;
    int64_t r_int = (max_w_nm + 2) / 2 + 1;
    int32_t cx0 = max(0, gpu_floor_div((int64_t)floor(px) - r_int - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div((int64_t)ceil(px) + r_int - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div((int64_t)floor(py) - r_int - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div((int64_t)ceil(py) + r_int - oy, cell_nm));
    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            if (cx == ccx && cy == ccy) continue;
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                Edge b = edges[cell_edges[k]];
                if (b.poly_id != pi) continue;
                if (linf_mode) {
                    if (seg_hits_square(b, px - half_w, py - half_w, px + half_w, py + half_w)) return false;
                } else {
                    double cx_t, cy_t;
                    if (pt_seg_closest(px, py, b.x0, b.y0, b.x1, b.y1, cx_t, cy_t) <= half_w2) return false;
                }
            }
        }
    }
    return true;
}

// Pass 1 (O(E) threads): Exact vertex/edge-offset + pruned exhaustive rectilinear (vert, horiz) pair witnesses!
__global__ void k_max_width_edges(
    const PolyBBox* __restrict__ pbbox, const Edge* __restrict__ edges, uint32_t n_edges,
    const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t max_w_nm, int linf_mode, uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= n_edges) return;
    Edge e = edges[ei];
    PolyBBox bb = pbbox[e.poly_id];
    if ((int64_t)bb.x1 - bb.x0 <= max_w_nm || (int64_t)bb.y1 - bb.y0 <= max_w_nm) return;
    if (ei == 0 || edges[ei - 1].poly_id != e.poly_id) {
        double bcx = 0.5 * ((double)bb.x0 + (double)bb.x1), bcy = 0.5 * ((double)bb.y0 + (double)bb.y1);
        if (max_width_check_witness(bcx, bcy, e.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, max_w_nm, linf_mode)) {
            atomicAdd(out_vios, 1u); return;
        }
    }
    double h = 0.5 * (double)max_w_nm + 0.5;
    const double sgn[4][2] = {{1.0, 1.0}, {-1.0, 1.0}, {1.0, -1.0}, {-1.0, -1.0}};
    for (int k = 0; k < 4; ++k) {
        double px = (double)e.x0 + sgn[k][0] * h;
        double py = (double)e.y0 + sgn[k][1] * h;
        if (px > bb.x0 && px < bb.x1 && py > bb.y0 && py < bb.y1) {
            if (max_width_check_witness(px, py, e.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, max_w_nm, linf_mode)) {
                atomicAdd(out_vios, 1u); return;
            }
        }
    }
    // Exhaustive rectilinear (vertical_edge, horizontal_edge) pair witnesses (2-endpoint ray pre-filter in L_inf mode!)
    if (e.x0 == e.x1) {
        double cx_cand = (e.y1 < e.y0) ? ((double)e.x0 + h) : ((double)e.x0 - h);
        if (cx_cand > bb.x0 && cx_cand < bb.x1) {
            int64_t ey0 = min(e.y0, e.y1), ey1 = max(e.y0, e.y1);
            double x_lo = fmin((double)e.x0, (double)e.x0 + ((e.y1 < e.y0) ? ((double)max_w_nm + 0.5) : -((double)max_w_nm + 0.5)));
            double x_hi = fmax((double)e.x0, (double)e.x0 + ((e.y1 < e.y0) ? ((double)max_w_nm + 0.5) : -((double)max_w_nm + 0.5)));
            bool can_bound = true;
            if (linf_mode && ey1 - ey0 <= max_w_nm) {
                int32_t rx0 = max(0, gpu_floor_div((int64_t)floor(x_lo) - ox, cell_nm));
                int32_t rx1 = min(gx - 1, gpu_floor_div((int64_t)ceil(x_hi) - ox, cell_nm));
                bool blk[2] = {false, false};
                double ys2[2] = {(double)ey0 + 0.25, (double)ey1 - 0.25};
                for (int ep = 0; ep < 2; ++ep) {
                    int32_t ry = gpu_floor_div((int64_t)floor(ys2[ep]) - oy, cell_nm);
                    if (ry < 0 || ry >= gy) { blk[ep] = true; continue; }
                    for (int32_t rx = rx0; rx <= rx1 && !blk[ep]; ++rx) {
                        size_t rcid = (size_t)ry * (size_t)gx + (size_t)rx;
                        for (uint32_t rk = cell_off[rcid]; rk < cell_off[rcid + 1]; ++rk) {
                            Edge c = edges[cell_edges[rk]];
                            if (c.poly_id != e.poly_id || c.y0 == c.y1) continue;
                            double cy0 = (double)min(c.y0, c.y1), cy1 = (double)max(c.y0, c.y1);
                            if (ys2[ep] < cy0 || ys2[ep] > cy1) continue;
                            double xh = (c.x0 == c.x1) ? (double)c.x0
                                : ((double)c.x0 + (ys2[ep] - (double)c.y0) * ((double)c.x1 - c.x0) / ((double)c.y1 - c.y0));
                            if (xh > x_lo + 0.1 && xh < x_hi - 0.1) { blk[ep] = true; break; }
                        }
                    }
                }
                if (blk[0] && blk[1]) can_bound = false;
            }
            if (can_bound) {
                int32_t sx0 = max(0, gpu_floor_div((int64_t)floor(x_lo) - ox, cell_nm));
                int32_t sx1 = min(gx - 1, gpu_floor_div((int64_t)ceil(x_hi) - ox, cell_nm));
                int32_t sy0 = max(0, gpu_floor_div(ey0 - (int64_t)max_w_nm - 1 - oy, cell_nm));
                int32_t sy1 = min(gy - 1, gpu_floor_div(ey1 + (int64_t)max_w_nm + 1 - oy, cell_nm));
                for (int32_t scy = sy0; scy <= sy1; ++scy) {
                    for (int32_t scx = sx0; scx <= sx1; ++scx) {
                        size_t scid = (size_t)scy * (size_t)gx + (size_t)scx;
                        for (uint32_t sk = cell_off[scid]; sk < cell_off[scid + 1]; ++sk) {
                            Edge b = edges[cell_edges[sk]];
                            if (b.poly_id != e.poly_id || b.y0 != b.y1) continue;
                            if ((double)max(b.x0, b.x1) <= x_lo || (double)min(b.x0, b.x1) >= x_hi) continue;
                            if (scx > sx0 && (int64_t)min(b.x0, b.x1) < (int64_t)ox + (int64_t)scx * (int64_t)cell_nm) continue;
                            double cy_cand = (b.x1 > b.x0) ? ((double)b.y0 + h) : ((double)b.y0 - h);
                            if (cy_cand > bb.y0 && cy_cand < bb.y1 && cy_cand >= (double)ey0 - h && cy_cand <= (double)ey1 + h) {
                                if (max_width_check_witness(cx_cand, cy_cand, e.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, max_w_nm, linf_mode)) {
                                    atomicAdd(out_vios, 1u); return;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    double vx = (double)((int64_t)e.x1 - e.x0), vy = (double)((int64_t)e.y1 - e.y0);
    double len = sqrt(vx * vx + vy * vy);
    if (len > 0.0) {
        double nx = -vy / len, ny = vx / len;
        double mid_x = 0.5 * ((double)e.x0 + (double)e.x1), mid_y = 0.5 * ((double)e.y0 + (double)e.y1);
        double mx = mid_x + nx * h, my = mid_y + ny * h;
        if (mx > bb.x0 && mx < bb.x1 && my > bb.y0 && my < bb.y1) {
            if (max_width_check_witness(mx, my, e.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, max_w_nm, linf_mode)) {
                atomicAdd(out_vios, 1u); return;
            }
        }
        // Exact L_inf diagonal corner-tangent witnesses for 45-deg chamfers & 45-deg diamonds!
        if (linf_mode && e.x0 != e.x1 && e.y0 != e.y1) {
            double dnx = (nx >= 0.0) ? h : -h, dny = (ny >= 0.0) ? h : -h;
            double dmx = mid_x + dnx, dmy = mid_y + dny;
            if (dmx > bb.x0 && dmx < bb.x1 && dmy > bb.y0 && dmy < bb.y1 &&
                max_width_check_witness(dmx, dmy, e.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, max_w_nm, linf_mode)) {
                atomicAdd(out_vios, 1u); return;
            }
        }
    }
}

// Pass 2 (Uncapped 2D GPU tile grid across die): zero blind spots on open interiors!
__global__ void k_max_width_grid(
    const PolyBBox* __restrict__ pbbox, const Edge* __restrict__ edges,
    const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t g_ox, int32_t g_oy, int32_t nx_pts, int32_t ny_pts, int32_t step_nm,
    int32_t max_pw, int32_t max_w_nm, int linf_mode, uint32_t* __restrict__ out_vios
) {
    int32_t ix = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t iy = (int32_t)(blockIdx.y * blockDim.y + threadIdx.y);
    if (ix >= nx_pts || iy >= ny_pts) return;
    if (atomicAdd(out_vios, 0u) > 0u) return;
    double px = (double)g_ox + ((double)ix + 0.5) * (double)step_nm;
    double py = (double)g_oy + ((double)iy + 0.5) * (double)step_nm;
    double py_f = py + 1.13e-3;
    int32_t cy_mid = gpu_floor_div((int64_t)floor(py_f) - oy, cell_nm);
    int32_t cx_start = gpu_floor_div((int64_t)floor(px) - ox, cell_nm);
    if (cy_mid < 0 || cy_mid >= gy || cx_start >= gx) return;
    if (cx_start < 0) cx_start = 0;
    int32_t cx_end = (max_pw > 0)
        ? min(gx - 1, gpu_floor_div((int64_t)floor(px) + (int64_t)max_pw + 1 - ox, cell_nm))
        : (gx - 1);
    bool found = false, best_up = false;
    uint32_t hit_poly = 0;
    double best_dx = 1e30;
    for (int32_t cx = cx_start; cx <= cx_end; ++cx) {
        size_t cid = (size_t)cy_mid * (size_t)gx + (size_t)cx;
        for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
            Edge ed = edges[cell_edges[k]];
            if (ed.y0 == ed.y1) continue;
            double ey_lo = (double)min(ed.y0, ed.y1), ey_hi = (double)max(ed.y0, ed.y1);
            if (py_f < ey_lo || py_f >= ey_hi) continue;
            double x_hit = (ed.x0 == ed.x1)
                ? (double)ed.x0
                : ((double)ed.x0 + (py_f - (double)ed.y0) * (double)((int64_t)ed.x1 - ed.x0) / (double)((int64_t)ed.y1 - ed.y0));
            double dx_hit = x_hit - px;
            if (dx_hit > 0.0 && dx_hit < best_dx) {
                best_dx = dx_hit; best_up = (ed.y1 > ed.y0); hit_poly = ed.poly_id; found = true;
            }
        }
        if (found) {
            double next_cell_x = (double)ox + (double)(cx + 1) * (double)cell_nm;
            if (px + best_dx < next_cell_x) break;
        }
    }
    if (!found || !best_up) return;
    PolyBBox bb = pbbox[hit_poly];
    if ((int64_t)bb.x1 - bb.x0 <= max_w_nm || (int64_t)bb.y1 - bb.y0 <= max_w_nm) return;
    if (max_width_check_witness(px, py, hit_poly, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, max_w_nm, linf_mode)) {
        atomicAdd(out_vios, 1u);
    }
}

// Exact closed-form interval [cov_lo, cov_hi] along ray p(t) = (ax0,ay0) + t*(tx,ty) (t in [0, len])
// where Euclidean distance to segment b is <= R! Zero discrete sampling error!
__device__ __forceinline__ bool tap_seg_cover_interval(
    double ax0, double ay0, double tx, double ty, double len,
    const Edge& b, double R, double& out_lo, double& out_hi
) {
    double lo = 1e30, hi = -1e30;
    double R2 = R * R;
    auto add_circle = [&](double cx, double cy) {
        double dx = ax0 - cx, dy = ay0 - cy;
        double B = dx * tx + dy * ty;
        double C = dx * dx + dy * dy - R2;
        double disc = B * B - C;
        if (disc >= 0.0) {
            double sd = sqrt(disc);
            double t0 = fmax(0.0, -B - sd), t1 = fmin(len, -B + sd);
            if (t1 >= t0) { lo = fmin(lo, t0); hi = fmax(hi, t1); }
        }
    };
    add_circle((double)b.x0, (double)b.y0);
    add_circle((double)b.x1, (double)b.y1);
    double dbx = (double)b.x1 - b.x0, dby = (double)b.y1 - b.y0;
    double blen = sqrt(dbx * dbx + dby * dby);
    if (blen > 0.0) {
        double ux = dbx / blen, uy = dby / blen;
        double vx = -uy, vy = ux;
        // Slab: u(t) = u0 + du*t in [0, blen] AND v(t) = v0 + dv*t in [-R, R]
        double ox_r = ax0 - (double)b.x0, oy_r = ay0 - (double)b.y0;
        double u0 = ox_r * ux + oy_r * uy, du = tx * ux + ty * uy;
        double v0 = ox_r * vx + oy_r * vy, dv = tx * vx + ty * vy;
        double t0 = 0.0, t1 = len;
        auto clip_band = [&](double c0, double dc, double bmin, double bmax) -> bool {
            if (fabs(dc) <= 1e-12) return (c0 >= bmin && c0 <= bmax);
            double r0 = (bmin - c0) / dc, r1 = (bmax - c0) / dc;
            if (r0 > r1) { double tmp = r0; r0 = r1; r1 = tmp; }
            t0 = fmax(t0, r0); t1 = fmin(t1, r1);
            return t1 >= t0;
        };
        if (clip_band(u0, du, 0.0, blen) && clip_band(v0, dv, -R, R)) {
            lo = fmin(lo, t0); hi = fmax(hi, t1);
        }
    }
    if (hi < lo) return false;
    out_lo = lo; out_hi = hi;
    return true;
}

// ============================================================================
// [11] MAX_TAP_DIST Kernel (DF.13_LV/MV, DF.14_LV/MV Latch-up Tap Distance!)
// Exact continuous 1D interval-coverage sweep along EVERY edge (zero sampling
// blind spots, zero edge-length cap!) with strict same-well isolation!
// ============================================================================
__global__ void k_max_tap_dist(
    const Edge* __restrict__ edges_a, const uint32_t* __restrict__ poly_net_a, uint32_t na,
    const Edge* __restrict__ edges_b, const uint32_t* __restrict__ poly_net_b,
    const uint32_t* __restrict__ off_b, const uint32_t* __restrict__ ce_b,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t max_dist_nm, uint32_t* __restrict__ out_vios, uint32_t* __restrict__ out_overflow
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= na) return;
    Edge a = edges_a[ei];
    uint32_t well_a = poly_net_a[a.poly_id];
    double dax = (double)a.x1 - a.x0, day = (double)a.y1 - a.y0;
    double len = sqrt(dax * dax + day * day);
    if (len <= 0.0) return;
    double tx = dax / len, ty = day / len;
    double R = (double)max_dist_nm;

    double covered = 0.0;
    for (int iter = 0; iter < 65536 && covered < len - 1e-6; ++iter) {
        double px = (double)a.x0 + covered * tx;
        double py = (double)a.y0 + covered * ty;
        int32_t cx0 = max(0, gpu_floor_div((int64_t)floor(px) - max_dist_nm - ox, cell_nm));
        int32_t cx1 = min(gx - 1, gpu_floor_div((int64_t)ceil(px) + max_dist_nm - ox, cell_nm));
        int32_t cy0 = max(0, gpu_floor_div((int64_t)floor(py) - max_dist_nm - oy, cell_nm));
        int32_t cy1 = min(gy - 1, gpu_floor_div((int64_t)ceil(py) + max_dist_nm - oy, cell_nm));

        double best_reach = covered;
        for (int32_t cy = cy0; cy <= cy1; ++cy) {
            for (int32_t cx = cx0; cx <= cx1; ++cx) {
                size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
                for (uint32_t k = off_b[cid]; k < off_b[cid + 1]; ++k) {
                    Edge b = edges_b[ce_b[k]];
                    uint32_t well_b = poly_net_b[b.poly_id];
                    if (well_a != 0 && well_b != well_a) continue; // strict 32-bit same-well isolation!
                    double clo, chi;
                    if (tap_seg_cover_interval((double)a.x0, (double)a.y0, tx, ty, len, b, R, clo, chi)) {
                        if (clo <= covered + 1e-6 && chi > best_reach) best_reach = chi;
                    }
                }
            }
        }
        if (best_reach <= covered + 1e-6) {
            atomicAdd(out_vios, 1u);
            return;
        }
        covered = best_reach;
    }
    if (covered < len - 1e-6) atomicAdd(out_overflow, 1u);
}

// Official comp.rb polygon-level MAX_TAP_DIST (p2 == 1): marks each polygon pi of Layer A as OK
// if ANY edge of pi is within <= max_dist_nm of ANY same-well tap edge b (or tap lies inside pi!).
__global__ void k_max_tap_poly_edges(
    const Edge* __restrict__ edges_a, const uint32_t* __restrict__ poly_net_a, uint32_t na,
    const Edge* __restrict__ edges_b, const uint32_t* __restrict__ poly_net_b,
    const uint32_t* __restrict__ off_b, const uint32_t* __restrict__ ce_b,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t max_dist_nm, uint32_t* __restrict__ poly_ok
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= na) return;
    Edge a = edges_a[ei];
    if (atomicAdd(&poly_ok[a.poly_id], 0u) != 0u) return;
    uint32_t well_a = poly_net_a[a.poly_id];
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    int64_t ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    int32_t cx0 = max(0, gpu_floor_div(ax0 - max_dist_nm - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 + max_dist_nm - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - max_dist_nm - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 + max_dist_nm - oy, cell_nm));
    double R2 = (double)max_dist_nm * (double)max_dist_nm;
    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = off_b[cid]; k < off_b[cid + 1]; ++k) {
                Edge b = edges_b[ce_b[k]];
                uint32_t well_b = poly_net_b[b.poly_id];
                if (well_a != well_b) continue;
                int64_t bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                int64_t by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                int64_t dx = max((int64_t)0, max(ax0 - bx1, bx0 - ax1));
                int64_t dy = max((int64_t)0, max(ay0 - by1, by0 - ay1));
                if ((double)(dx * dx + dy * dy) > R2) continue;
                if (seg_seg_d2(a, b) <= R2) { atomicExch(&poly_ok[a.poly_id], 1u); return; }
            }
        }
    }
    // Also catch A strictly deep inside B (when A is smaller than B and > max_dist_nm from B's boundary!)
    if (atomicAdd(&poly_ok[a.poly_id], 0u) == 0u) {
        double amx = 0.0; int64_t amy = 0;
        edge_inward_mid(a, amx, amy);
        uint32_t hit_b = 0u;
        if (point_in_region_hit(amx, amy, edges_b, off_b, ce_b, gx, gy, ox, oy, cell_nm, hit_b)) {
            if (well_a == poly_net_b[hit_b]) atomicExch(&poly_ok[a.poly_id], 1u);
        }
    }
}

__global__ void k_max_tap_poly_inside(
    const Edge* __restrict__ edges_b, const uint32_t* __restrict__ poly_net_b, uint32_t nb,
    const Edge* __restrict__ edges_a, const uint32_t* __restrict__ poly_net_a,
    const uint32_t* __restrict__ off_a, const uint32_t* __restrict__ ce_a,
    int32_t gxa, int32_t gya, int32_t oxa, int32_t oya, int32_t ca,
    uint32_t* __restrict__ poly_ok
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= nb) return;
    Edge b = edges_b[ei];
    double mx = 0.0; int64_t my = 0;
    edge_inward_mid(b, mx, my);
    uint32_t hit_pid = 0u;
    if (point_in_region_hit(mx, my, edges_a, off_a, ce_a, gxa, gya, oxa, oya, ca, hit_pid)) {
        uint32_t well_a = poly_net_a[hit_pid], well_b = poly_net_b[b.poly_id];
        if (well_a == well_b) atomicExch(&poly_ok[hit_pid], 1u);
    }
}

__global__ void k_max_tap_poly_count(const uint32_t* __restrict__ poly_ok, uint32_t n_polys, uint32_t* __restrict__ out_vios) {
    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n_polys && poly_ok[p] == 0u) atomicAdd(out_vios, 1u);
}

// Interior tap-distance check for ALL active polygons (no 2*R bbox skip! Checks bbox center + fine grid!)
__global__ void k_max_tap_dist_interior(
    const PolyBBox* __restrict__ pbbox_a, const uint32_t* __restrict__ poly_net_a, uint32_t n_polys_a,
    const Edge* __restrict__ edges_a, const uint32_t* __restrict__ off_a, const uint32_t* __restrict__ ce_a,
    int32_t gxa, int32_t gya, int32_t oxa, int32_t oya, int32_t ca,
    const Edge* __restrict__ edges_b, const uint32_t* __restrict__ poly_net_b,
    const uint32_t* __restrict__ off_b, const uint32_t* __restrict__ ce_b,
    int32_t gxb, int32_t gyb, int32_t oxb, int32_t oyb, int32_t cb,
    int32_t max_dist_nm, uint32_t* __restrict__ out_vios
) {
    uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;
    if (pi >= n_polys_a) return;
    PolyBBox bb = pbbox_a[pi];
    if (bb.x1 <= bb.x0 || bb.y1 <= bb.y0) return;
    uint32_t well_a = poly_net_a[pi];
    double R2 = (double)max_dist_nm * (double)max_dist_nm;
    auto check_pt = [&](double x, double y) -> bool {
        if (!point_in_region_f(x, y, edges_a, off_a, ce_a, gxa, gya, oxa, oya, ca, (int64_t)pi)) return true;
        int32_t cx0 = max(0, gpu_floor_div((int64_t)floor(x) - max_dist_nm - oxb, cb));
        int32_t cx1 = min(gxb - 1, gpu_floor_div((int64_t)ceil(x) + max_dist_nm - oxb, cb));
        int32_t cy0 = max(0, gpu_floor_div((int64_t)floor(y) - max_dist_nm - oyb, cb));
        int32_t cy1 = min(gyb - 1, gpu_floor_div((int64_t)ceil(y) + max_dist_nm - oyb, cb));
        for (int32_t cy = cy0; cy <= cy1; ++cy) {
            for (int32_t cx = cx0; cx <= cx1; ++cx) {
                size_t cid = (size_t)cy * (size_t)gxb + (size_t)cx;
                for (uint32_t k = off_b[cid]; k < off_b[cid + 1]; ++k) {
                    Edge b = edges_b[ce_b[k]];
                    if (well_a != 0 && poly_net_b[b.poly_id] != well_a) continue;
                    double cx_t, cy_t;
                    if (pt_seg_closest(x, y, b.x0, b.y0, b.x1, b.y1, cx_t, cy_t) <= R2) return true;
                }
            }
        }
        return false;
    };
    // Always probe exact bbox center first (catches 30um square with 5.5um external tap ring instantly!)
    if (!check_pt(0.5 * ((double)bb.x0 + bb.x1), 0.5 * ((double)bb.y0 + bb.y1))) {
        atomicAdd(out_vios, 1u); return;
    }
    int64_t bw = (int64_t)bb.x1 - bb.x0, bh = (int64_t)bb.y1 - bb.y0;
    if (bw <= 2000 && bh <= 2000) return;
    int64_t step = min((int64_t)2000, max((int64_t)500, (int64_t)max_dist_nm / 8));
    for (int64_t y = (int64_t)bb.y0 + step / 2; y < bb.y1; y += step) {
        for (int64_t x = (int64_t)bb.x0 + step / 2; x < bb.x1; x += step) {
            if (!check_pt((double)x, (double)y)) { atomicAdd(out_vios, 1u); return; }
        }
    }
}

// ============================================================================
// [12] EXACT_EOL_ENCLOSING Kernel (Official GF180MCU V*.3c/d, V*.4b/c, CO.6a/b!)
// Verifies ALL 4 CORNERS + center inside Outer, diagonal box-intersection & corner
// clearance, concave Manhattan corner clearance, and conditional <40nm EOL!
// ============================================================================
__global__ void k_exact_eol_enclosing(
    const ViaBox* __restrict__ vias, uint32_t n_vias,
    const Edge* __restrict__ edges,
    const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t min_enc, int32_t eol_enc,
    uint32_t* __restrict__ out_vios
) {
    uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= n_vias) return;
    ViaBox v = vias[vi];

    // 1. Exact 5-point containment: center + ALL 4 corners inset by 0.25 nm!
    // Catches protruding corners on 45-deg clipped metal AND floating/hole vias!
    double cx_v = 0.5 * ((double)v.x0 + v.x1);
    int64_t cy_v = ((int64_t)v.y0 + v.y1) / 2;
    if (!point_in_region(cx_v, cy_v, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm) ||
        !point_in_region((double)v.x0 + 0.25, (int64_t)v.y0,     edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm) ||
        !point_in_region((double)v.x1 - 0.25, (int64_t)v.y0,     edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm) ||
        !point_in_region((double)v.x0 + 0.25, (int64_t)v.y1 - 1, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm) ||
        !point_in_region((double)v.x1 - 0.25, (int64_t)v.y1 - 1, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm)) {
        atomicAdd(out_vios, 1u); return;
    }

    int64_t rad = max((int64_t)100, (int64_t)max(min_enc, eol_enc));
    int32_t cx0 = max(0, gpu_floor_div((int64_t)v.x0 - rad - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div((int64_t)v.x1 + rad - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div((int64_t)v.y0 - rad - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div((int64_t)v.y1 + rad - oy, cell_nm));
    double min_enc2 = (double)min_enc * (double)min_enc;

    int32_t eb = 1000000, et = 1000000, el = 1000000, er = 1000000;
    bool violated = false;
    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                Edge ed = edges[cell_edges[k]];
                if (edge_intersects_box(ed, v.x0, v.y0, v.x1, v.y1)) { violated = true; continue; }
                if (ed.dir == 0 || ed.dir == 2) {
                    int64_t ex0 = min(ed.x0, ed.x1), ex1 = max(ed.x0, ed.x1);
                    if (min((int64_t)v.x1, ex1) > max((int64_t)v.x0, ex0)) {
                        if (ed.y0 > v.y0 && ed.y0 < v.y1) violated = true;
                        else if (ed.dir == 0 && ed.y0 <= v.y0) eb = min(eb, (int32_t)((int64_t)v.y0 - ed.y0));
                        else if (ed.dir == 2 && ed.y0 >= v.y1) et = min(et, (int32_t)((int64_t)ed.y0 - v.y1));
                        else if (ed.dir == 2 && ed.y0 <= v.y0 && ((int64_t)v.y0 - ed.y0) < min_enc) violated = true;
                        else if (ed.dir == 0 && ed.y0 >= v.y1 && ((int64_t)ed.y0 - v.y1) < min_enc) violated = true;
                    } else if (min_enc > 0) {
                        int64_t dx = max((int64_t)0, max((int64_t)v.x0 - ex1, ex0 - (int64_t)v.x1));
                        int64_t dy = max((int64_t)0, max((int64_t)v.y0 - ed.y0, (int64_t)ed.y0 - v.y1));
                        if ((double)(dx * dx + dy * dy) < min_enc2) violated = true;
                    }
                } else if (ed.dir == 1 || ed.dir == 3) {
                    int64_t ey0 = min(ed.y0, ed.y1), ey1 = max(ed.y0, ed.y1);
                    if (min((int64_t)v.y1, ey1) > max((int64_t)v.y0, ey0)) {
                        if (ed.x0 > v.x0 && ed.x0 < v.x1) violated = true;
                        else if (ed.dir == 3 && ed.x0 <= v.x0) el = min(el, (int32_t)((int64_t)v.x0 - ed.x0));
                        else if (ed.dir == 1 && ed.x0 >= v.x1) er = min(er, (int32_t)((int64_t)ed.x0 - v.x1));
                        else if (ed.dir == 1 && ed.x0 <= v.x0 && ((int64_t)v.x0 - ed.x0) < min_enc) violated = true;
                        else if (ed.dir == 3 && ed.x0 >= v.x1 && ((int64_t)ed.x0 - v.x1) < min_enc) violated = true;
                    } else if (min_enc > 0) {
                        int64_t dx = max((int64_t)0, max((int64_t)v.x0 - ed.x0, (int64_t)ed.x0 - v.x1));
                        int64_t dy = max((int64_t)0, max((int64_t)v.y0 - ey1, ey0 - (int64_t)v.y1));
                        if ((double)(dx * dx + dy * dy) < min_enc2) violated = true;
                    }
                } else if (min_enc > 0) {
                    // Exact diagonal segment-to-via-box perimeter clearance (catches 45-deg V-notches above side midpoints!)
                    if (seg_to_box_d2(ed, v.x0, v.y0, v.x1, v.y1) < min_enc2) violated = true;
                }
            }
        }
    }
    if (eb < min_enc || et < min_enc || el < min_enc || er < min_enc) violated = true;
    if (!violated && eol_enc > min_enc) {
        bool all_wide = (eb >= 40 && et >= 40 && el >= 40 && er >= 40);
        if (!all_wide) {
            bool x_eol = (el >= eol_enc && er >= eol_enc);
            bool y_eol = (eb >= eol_enc && et >= eol_enc);
            if (!x_eol && !y_eol) violated = true;
        }
    }
    if (violated) atomicAdd(out_vios, 1u);
}

// ============================================================================
// [13] & [19] DIFF_NET_SPACE / SAME_NET_SPACE Kernel (Full 32-bit net_id!)
// ============================================================================
__global__ void k_net_space(
    const Edge* __restrict__ edges, const uint32_t* __restrict__ poly_net, uint32_t n_edges,
    const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t min_s_nm, int want_same_net, uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= n_edges) return;
    Edge a = edges[ei];
    uint32_t net_a = poly_net[a.poly_id];
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    int64_t ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);

    int32_t cx0 = max(0, gpu_floor_div(ax0 - min_s_nm - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 + min_s_nm - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - min_s_nm - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 + min_s_nm - oy, cell_nm));
    int64_t ds2 = (int64_t)min_s_nm * (int64_t)min_s_nm;

    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                uint32_t ej = cell_edges[k];
                if (ej <= ei) continue;
                Edge b = edges[ej];
                if (b.poly_id == a.poly_id) {
                    if (!want_same_net) continue;
                    bool bowtie = (a.x0 == b.x0 && a.y0 == b.y0) || (a.x1 == b.x1 && a.y1 == b.y1);
                    if (bowtie) { atomicAdd(out_vios, 1u); return; }
                    if ((a.x1 == b.x0 && a.y1 == b.y0) || (b.x1 == a.x0 && b.y1 == a.y0)) continue;
                    double pax, pay, pbx, pby;
                    double d2 = seg_seg_closest(a, b, pax, pay, pbx, pby);
                    if (d2 <= 0.0 || d2 >= (double)ds2) continue;
                    double nax = -((double)a.y1 - a.y0), nay = ((double)a.x1 - a.x0);
                    double nbx = -((double)b.y1 - b.y0), nby = ((double)b.x1 - b.x0);
                    double vx = pbx - pax, vy = pby - pay;
                    double dl = sqrt(d2);
                    double px_o = (-vy / dl) * 0.05, py_o = (vx / dl) * 0.05;
                    double mx = 0.5 * (pax + pbx), my = 0.5 * (pay + pby);
                    if (vx * nax + vy * nay < 0.0 && (-vx) * nbx + (-vy) * nby < 0.0 &&
                        !point_in_region_f(mx + px_o, my + py_o, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, (int64_t)a.poly_id) &&
                        !point_in_region_f(mx - px_o, my - py_o, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, (int64_t)a.poly_id)) {
                        atomicAdd(out_vios, 1u); return;
                    }
                    continue;
                }
                uint32_t net_b = poly_net[b.poly_id];
                bool same = (net_a != 0 && net_b != 0 && net_a == net_b);
                if (want_same_net ? !same : same) continue;
                int64_t bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                int64_t by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                int64_t bdx = max((int64_t)0, max(ax0 - bx1, bx0 - ax1));
                int64_t bdy = max((int64_t)0, max(ay0 - by1, by0 - ay1));
                if (bdx * bdx + bdy * bdy >= ds2) continue;
                if ((a.dir <= 3 && b.dir <= 3) || seg_seg_d2(a, b) < (double)ds2) {
                    atomicAdd(out_vios, 1u); return;
                }
            }
        }
    }
}

// ============================================================================
// [14] NON_EMPTY Kernel (Any polygon present on derived violation layer A!)
// ============================================================================
__global__ void k_non_empty(uint32_t n_polys, uint32_t* __restrict__ out_vios) {
    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n_polys) atomicAdd(out_vios, 1u);
}

// ============================================================================
// [15] MAX_AREA Kernel (MIMTM.8b >10,000 um^2, DE.3 >15,000 um^2 & >80 um!)
// ============================================================================
__global__ void k_poly_max_area_check(
    const unsigned long long* __restrict__ poly_area2_signed,
    const PolyBBox* __restrict__ pbbox, uint32_t n_polys,
    int64_t max_area2_nm2, int32_t min_bbox_nm, uint32_t* __restrict__ out_vios
) {
    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_polys) return;
    int64_t a2 = (int64_t)poly_area2_signed[p];
    if (a2 < 0) a2 = -a2;
    if (a2 <= max_area2_nm2) return;
    if (min_bbox_nm > 0) {
        PolyBBox bb = pbbox[p];
        int64_t mn = min((int64_t)bb.x1 - bb.x0, (int64_t)bb.y1 - bb.y0);
        if (mn <= min_bbox_nm) return; // legal narrow strip (fixes DE.3 upstream bug!)
    }
    atomicAdd(out_vios, 1u);
}

// ============================================================================
// [16] EXACT_DIM Kernel (MSLOT*.0/2/3, EF.02/03/04b-d/06-09!)
// ============================================================================
__global__ void k_exact_dim(
    const unsigned long long* __restrict__ poly_area2_signed,
    const PolyBBox* __restrict__ pbbox, uint32_t n_polys,
    int64_t p1, int64_t p2, int64_t p3, uint32_t* __restrict__ out_vios
) {
    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_polys) return;
    PolyBBox bb = pbbox[p];
    int64_t w = (int64_t)bb.x1 - bb.x0, h = (int64_t)bb.y1 - bb.y0;
    int64_t mn = min(w, h), mx = max(w, h);
    int64_t a2 = (int64_t)poly_area2_signed[p];
    if (a2 < 0) a2 = -a2;
    bool is_rect = (w > 0 && h > 0 && a2 == 2LL * w * h);
    if (p1 < 0) {
        if (!is_rect) atomicAdd(out_vios, 1u);
    } else if (p2 == 0 && p3 == 0) {
        if (!is_rect || mn < p1) atomicAdd(out_vios, 1u);
    } else if (p2 == p3) {
        if (!is_rect || mn != p1 || mx != p2) atomicAdd(out_vios, 1u);
    } else {
        if (!is_rect || mn < p1 || mx < p2 || mx > p3) atomicAdd(out_vios, 1u);
    }
}

// ============================================================================
// [17] OVERLAP_MIN Kernel (Exact KLayout A.overlap(B, d): SB.11, O.SB.11!)
// ============================================================================
__global__ void k_overlap_min(
    const Edge* __restrict__ edges_a, uint32_t na,
    const uint32_t* __restrict__ off_a, const uint32_t* __restrict__ ce_a,
    int32_t gxa, int32_t gya, int32_t oxa, int32_t oya, int32_t cell_a,
    const Edge* __restrict__ edges_b,
    const uint32_t* __restrict__ off_b, const uint32_t* __restrict__ ce_b,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t min_ov_nm, uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= na) return;
    Edge a = edges_a[ei];
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    int64_t ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    int32_t cx0 = max(0, gpu_floor_div(ax0 - min_ov_nm - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 + min_ov_nm - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - min_ov_nm - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 + min_ov_nm - oy, cell_nm));
    double mo2 = (double)min_ov_nm * (double)min_ov_nm;

    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = off_b[cid]; k < off_b[cid + 1]; ++k) {
                Edge b = edges_b[ce_b[k]];
                int64_t bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                int64_t by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                int64_t bdx = max((int64_t)0, max(ax0 - bx1, bx0 - ax1));
                int64_t bdy = max((int64_t)0, max(ay0 - by1, by0 - ay1));
                if ((double)(bdx * bdx + bdy * bdy) >= mo2) continue;
                double pax, pay, pbx, pby;
                double d2 = seg_seg_closest(a, b, pax, pay, pbx, pby);
                if (d2 <= 0.0 || d2 >= mo2) continue;
                // Both inward normals must face each other across the shared overlap strip!
                double nax = -((double)a.y1 - a.y0), nay = ((double)a.x1 - a.x0);
                double nbx = -((double)b.y1 - b.y0), nby = ((double)b.x1 - b.x0);
                double vx = pbx - pax, vy = pby - pay;
                if (vx * nax + vy * nay <= 0.0 || (-vx) * nbx + (-vy) * nby <= 0.0) continue;
                double mx = 0.5 * (pax + pbx), my = 0.5 * (pay + pby);
                if (point_in_region_f(mx, my, edges_a, off_a, ce_a, gxa, gya, oxa, oya, cell_a, (int64_t)a.poly_id) &&
                    point_in_region_f(mx, my, edges_b, off_b, ce_b, gx, gy, ox, oy, cell_nm, (int64_t)b.poly_id)) {
                    atomicAdd(out_vios, 1u);
                    return;
                }
            }
        }
    }
}

// ============================================================================
// [20] & [21] SAME_NET_SEP / DIFF_NET_SEP Kernel (MDN.8a, MDN.8b!)
// ============================================================================
__global__ void k_net_sep(
    const Edge* __restrict__ edges_a, const uint32_t* __restrict__ poly_net_a, uint32_t na,
    const uint32_t* __restrict__ off_a, const uint32_t* __restrict__ ce_a,
    int32_t gxa, int32_t gya, int32_t oxa, int32_t oya, int32_t cell_a,
    const Edge* __restrict__ edges_b, const uint32_t* __restrict__ poly_net_b,
    const uint32_t* __restrict__ off_b, const uint32_t* __restrict__ ce_b,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t min_s_nm, int skip_inside, int want_same_net, uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= na) return;
    Edge a = edges_a[ei];
    uint32_t net_a = poly_net_a[a.poly_id];
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    int64_t ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    int32_t cx0 = max(0, gpu_floor_div(ax0 - min_s_nm - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 + min_s_nm - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - min_s_nm - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 + min_s_nm - oy, cell_nm));
    int64_t ms2 = (int64_t)min_s_nm * (int64_t)min_s_nm;

    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = off_b[cid]; k < off_b[cid + 1]; ++k) {
                Edge b = edges_b[ce_b[k]];
                uint32_t net_b = poly_net_b[b.poly_id];
                bool same = (net_a != 0 && net_b != 0 && net_a == net_b);
                if (want_same_net ? !same : same) continue;
                int64_t bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                int64_t by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                int64_t bdx = max((int64_t)0, max(ax0 - bx1, bx0 - ax1));
                int64_t bdy = max((int64_t)0, max(ay0 - by1, by0 - ay1));
                if (bdx * bdx + bdy * bdy >= ms2) continue;
                double pax, pay, pbx, pby;
                double sd2 = seg_seg_closest(a, b, pax, pay, pbx, pby);
                if (sd2 >= (double)ms2) continue;
                if (skip_inside) {
                    if (sd2 <= 0.0) {
                        if (segs_intersect(a, b)) continue;
                        double dax = (double)a.x1 - a.x0, day = (double)a.y1 - a.y0;
                        double dbx = (double)b.x1 - b.x0, dby = (double)b.y1 - b.y0;
                        double la2 = dax * dax + day * day, lb2 = dbx * dbx + dby * dby;
                        double cross = dax * dby - day * dbx;
                        double dot = dax * dbx + day * dby;
                        if (cross * cross <= 1e-12 * la2 * lb2) {
                            if (dot >= 0.0) continue;
                            atomicAdd(out_vios, 1u); return;
                        }
                        double amx, bmx; int64_t amy, bmy;
                        edge_inward_mid(a, amx, amy);
                        edge_inward_mid(b, bmx, bmy);
                        if (point_in_region_f(amx, (double)amy, edges_b, off_b, ce_b, gx, gy, ox, oy, cell_nm, (int64_t)b.poly_id) ||
                            point_in_region_f(bmx, (double)bmy, edges_a, off_a, ce_a, gxa, gya, oxa, oya, cell_a, (int64_t)a.poly_id)) {
                            continue;
                        }
                        atomicAdd(out_vios, 1u); return;
                    }
                    double nax_out = (double)a.y1 - a.y0, nay_out = -((double)a.x1 - a.x0);
                    double nbx_out = (double)b.y1 - b.y0, nby_out = -((double)b.x1 - b.x0);
                    double vx = pbx - pax, vy = pby - pay;
                    if (vx * nax_out + vy * nay_out <= 0.0) continue;
                    if ((-vx) * nbx_out + (-vy) * nby_out <= 0.0) continue;
                    double mx = 0.5 * (pax + pbx), my = 0.5 * (pay + pby);
                    if (point_in_region_f(mx, my, edges_a, off_a, ce_a, gxa, gya, oxa, oya, cell_a, (int64_t)a.poly_id)) continue;
                    if (point_in_region_f(mx, my, edges_b, off_b, ce_b, gx, gy, ox, oy, cell_nm, (int64_t)b.poly_id)) continue;
                }
                atomicAdd(out_vios, 1u);
                return;
            }
        }
    }
}

// ============================================================================
// [22] ENCLOSING_EDGE Kernel (Exact KLayout Inner.enclosed(Outer, d) partial!)
// Checks ONLY Inner edges facing Outer's boundary from INSIDE Outer (allows
// Inner to cross out of Outer cleanly on non-enclosed sides: DF.6, PL.4, SB.7/9!)
// ============================================================================
__global__ void k_enclosing_edge(
    const Edge* __restrict__ inner_edges, uint32_t n_inner,
    const uint32_t* __restrict__ off_i, const uint32_t* __restrict__ ce_i,
    int32_t gxi, int32_t gyi, int32_t oxi, int32_t oyi, int32_t cell_i,
    const Edge* __restrict__ outer_edges,
    const uint32_t* __restrict__ off_o, const uint32_t* __restrict__ ce_o,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t min_enc_nm, int proj_only, uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= n_inner) return;
    Edge a = inner_edges[ei];
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    int64_t ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    int32_t cx0 = max(0, gpu_floor_div(ax0 - min_enc_nm - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 + min_enc_nm - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - min_enc_nm - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 + min_enc_nm - oy, cell_nm));
    double me2 = (double)min_enc_nm * (double)min_enc_nm;
    double dax = (double)a.x1 - a.x0, day = (double)a.y1 - a.y0;
    double la2 = dax * dax + day * day;

    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = off_o[cid]; k < off_o[cid + 1]; ++k) {
                Edge b = outer_edges[ce_o[k]];
                int64_t bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                int64_t by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                int64_t bdx = max((int64_t)0, max(ax0 - bx1, bx0 - ax1));
                int64_t bdy = max((int64_t)0, max(ay0 - by1, by0 - ay1));
                if ((double)(bdx * bdx + bdy * bdy) >= me2) continue;

                double dbx = (double)b.x1 - b.x0, dby = (double)b.y1 - b.y0;
                double lb2 = dbx * dbx + dby * dby;
                if (proj_only) {
                    double cross = dax * dby - day * dbx;
                    if (cross * cross > 1e-12 * la2 * lb2) continue;
                    if (dax * dbx + day * dby <= 0.0) continue; // must have same orientation
                    double tb0 = (((double)b.x0 - a.x0) * dax + ((double)b.y0 - a.y0) * day) / la2;
                    double tb1 = (((double)b.x1 - a.x0) * dax + ((double)b.y1 - a.y0) * day) / la2;
                    double ov0 = fmax(0.0, fmin(tb0, tb1)), ov1 = fmin(1.0, fmax(tb0, tb1));
                    if (ov1 <= ov0 + 1e-9) continue;
                }
                double pax, pay, pbx, pby;
                double d2 = seg_seg_closest(a, b, pax, pay, pbx, pby);
                if (d2 >= me2) continue;
                if (d2 <= 0.0) {
                    // 0 nm flush violation ONLY if collinear same-direction edges share overlapping segment!
                    double cross = dax * dby - day * dbx;
                    if (cross * cross > 1e-12 * la2 * lb2 || (dax * dbx + day * dby) <= 0.0) continue;
                    double tb0 = (((double)b.x0 - a.x0) * dax + ((double)b.y0 - a.y0) * day) / la2;
                    double tb1 = (((double)b.x1 - a.x0) * dax + ((double)b.y1 - a.y0) * day) / la2;
                    double ov0 = fmax(0.0, fmin(tb0, tb1)), ov1 = fmin(1.0, fmax(tb0, tb1));
                    if (ov1 > ov0 + 1e-9) { atomicAdd(out_vios, 1u); return; }
                    continue;
                }
                // Inner's OUTWARD normal must point toward Outer's edge b, and Outer's INWARD normal must point toward a!
                double nax_out = day, nay_out = -dax;
                double nbx_in  = -dby, nby_in = dbx;
                double vx = pbx - pax, vy = pby - pay;
                if (vx * nax_out + vy * nay_out <= 0.0) continue;
                if ((-vx) * nbx_in + (-vy) * nby_in <= 0.0) continue;
                double mx = 0.5 * (pax + pbx), my = 0.5 * (pay + pby);
                if (!point_in_region_f(mx, my, inner_edges, off_i, ce_i, gxi, gyi, oxi, oyi, cell_i, (int64_t)a.poly_id) &&
                     point_in_region_f(mx, my, outer_edges, off_o, ce_o, gx, gy, ox, oy, cell_nm, (int64_t)b.poly_id)) {
                    atomicAdd(out_vios, 1u);
                    return;
                }
            }
        }
    }
}

// ============================================================================
// [23] PROJECTION_SEP Kernel (Exact KLayout A.separation(B, d, projection)!)
// ============================================================================
__global__ void k_proj_sep(
    const Edge* __restrict__ edges_a, uint32_t na,
    const uint32_t* __restrict__ off_a, const uint32_t* __restrict__ ce_a,
    int32_t gxa, int32_t gya, int32_t oxa, int32_t oya, int32_t cell_a,
    const Edge* __restrict__ edges_b,
    const uint32_t* __restrict__ off_b, const uint32_t* __restrict__ ce_b,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t min_s_nm, int skip_inside, uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= na) return;
    Edge a = edges_a[ei];
    double dax = (double)a.x1 - a.x0, day = (double)a.y1 - a.y0;
    double la2 = dax * dax + day * day;
    if (la2 <= 0.0) return;
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    int64_t ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    int32_t cx0 = max(0, gpu_floor_div(ax0 - min_s_nm - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 + min_s_nm - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - min_s_nm - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 + min_s_nm - oy, cell_nm));
    double ms2 = (double)min_s_nm * (double)min_s_nm;

    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = off_b[cid]; k < off_b[cid + 1]; ++k) {
                Edge b = edges_b[ce_b[k]];
                double dbx = (double)b.x1 - b.x0, dby = (double)b.y1 - b.y0;
                double lb2 = dbx * dbx + dby * dby;
                if (lb2 <= 0.0) continue;
                double cross = dax * dby - day * dbx;
                if (cross * cross > 1e-12 * la2 * lb2) continue; // must be parallel
                if (dax * dbx + day * dby >= 0.0) continue;      // facing exterior edges oppose
                double tb0 = (((double)b.x0 - a.x0) * dax + ((double)b.y0 - a.y0) * day) / la2;
                double tb1 = (((double)b.x1 - a.x0) * dax + ((double)b.y1 - a.y0) * day) / la2;
                double ov0 = fmax(0.0, fmin(tb0, tb1)), ov1 = fmin(1.0, fmax(tb0, tb1));
                if (ov1 <= ov0 + 1e-9) continue; // zero projection overlap
                double tm = 0.5 * (ov0 + ov1);
                double pax = (double)a.x0 + tm * dax, pay = (double)a.y0 + tm * day;
                double pbx, pby;
                double d2 = pt_seg_closest(pax, pay, b.x0, b.y0, b.x1, b.y1, pbx, pby);
                if (d2 >= ms2) continue;
                if (d2 <= 0.0) { atomicAdd(out_vios, 1u); return; }
                if (skip_inside) {
                    double nax_out = day, nay_out = -dax;
                    double vx = pbx - pax, vy = pby - pay;
                    if (vx * nax_out + vy * nay_out <= 0.0) continue;
                    double mx = 0.5 * (pax + pbx), my = 0.5 * (pay + pby);
                    if (point_in_region_f(mx, my, edges_a, off_a, ce_a, gxa, gya, oxa, oya, cell_a, (int64_t)a.poly_id)) continue;
                    if (point_in_region_f(mx, my, edges_b, off_b, ce_b, gx, gy, ox, oy, cell_nm, (int64_t)b.poly_id)) continue;
                }
                atomicAdd(out_vios, 1u);
                return;
            }
        }
    }
}

// ============================================================================
// [24] MAX_EDGE_LEN Kernel (MDN.13a, MDP.13a, MDP.3d, MDP.4!)
// ============================================================================
__global__ void k_max_edge_len(
    const Edge* __restrict__ edges, uint32_t n_edges,
    int64_t max_len_nm, uint32_t* __restrict__ out_vios
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_edges) return;
    Edge e = edges[i];
    int64_t dx = (int64_t)e.x1 - e.x0, dy = (int64_t)e.y1 - e.y0;
    if (dx * dx + dy * dy > max_len_nm * max_len_nm) atomicAdd(out_vios, 1u);
}

// ============================================================================
// Host Loader & Deck Runner
// ============================================================================
// Thread-safe CPU-only edge layer parser & 2-pass spatial grid binner (zero HIP calls!)
static void load_edge_layer_cpu(GpuEdgeLayer& L, const std::string& dir, const std::string& name) {
    std::string path = dir + "/" + name + "_edges.bin";
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        if (errno != ENOENT) L.corrupt = true;
        return;
    }
    char mag[8];
    if (fread(mag, 1, 8, f) != 8 || memcmp(mag, "IGED0001", 8) != 0 ||
        fread(&L.n_edges, 4, 1, f) != 1 || fread(&L.n_polys, 4, 1, f) != 1 ||
        fread(&L.dx0, 4, 1, f) != 1 || fread(&L.dy0, 4, 1, f) != 1 ||
        fread(&L.dx1, 4, 1, f) != 1 || fread(&L.dy1, 4, 1, f) != 1) {
        fprintf(stderr, "ERROR: Corrupt IGED0001 header in %s\n", path.c_str());
        fclose(f); L.corrupt = true; return;
    }
    L.h_edges.resize(L.n_edges);
    if (L.n_edges > 0 && fread(L.h_edges.data(), sizeof(Edge), L.n_edges, f) != L.n_edges) {
        fprintf(stderr, "ERROR: Truncated IGED0001 body in %s\n", path.c_str());
        fclose(f); L.corrupt = true; return;
    }
    fclose(f);
    if (L.n_edges > 0 && L.n_polys == 0) {
        fprintf(stderr, "ERROR: Corrupt IGED0001 (n_edges=%u but n_polys=0) in %s\n", L.n_edges, path.c_str());
        L.corrupt = true; return;
    }
    L.h_edge_hole_id.assign(L.n_edges, 0xFFFFFFFFu);
    L.h_pbbox.assign(L.n_polys, PolyBBox{INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN});
    uint32_t cur_hole_id = 0xFFFFFFFFu;
    int32_t loop_sx = 0, loop_sy = 0, prev_ex = 0, prev_ey = 0;
    uint32_t prev_pid = 0xFFFFFFFFu;
    bool in_hole = false;
    for (uint32_t i = 0; i < L.n_edges; ++i) {
        const Edge& e = L.h_edges[i];
        if (e.poly_id >= L.n_polys) {
            fprintf(stderr, "ERROR: Out-of-bounds poly_id=%u >= n_polys=%u in %s\n", e.poly_id, L.n_polys, path.c_str());
            L.corrupt = true; return;
        }
        PolyBBox& pb = L.h_pbbox[e.poly_id];
        pb.x0 = std::min(pb.x0, std::min(e.x0, e.x1));
        pb.x1 = std::max(pb.x1, std::max(e.x0, e.x1));
        pb.y0 = std::min(pb.y0, std::min(e.y0, e.y1));
        pb.y1 = std::max(pb.y1, std::max(e.y0, e.y1));
        if (e.flags & 1u) {
            if (!in_hole || e.poly_id != prev_pid || e.x0 != prev_ex || e.y0 != prev_ey) {
                cur_hole_id = L.n_hole_loops++;
                loop_sx = e.x0; loop_sy = e.y0;
                in_hole = true;
            }
            L.h_edge_hole_id[i] = cur_hole_id;
            prev_pid = e.poly_id; prev_ex = e.x1; prev_ey = e.y1;
            if (e.x1 == loop_sx && e.y1 == loop_sy) in_hole = false;
        } else {
            in_hole = false;
        }
    }
    L.ax0 = INT32_MAX; L.ay0 = INT32_MAX; L.ax1 = INT32_MIN; L.ay1 = INT32_MIN;
    L.max_pw = 0; L.max_ph = 0;
    for (uint32_t p = 0; p < L.n_polys; ++p) {
        const PolyBBox& pb = L.h_pbbox[p];
        if (pb.x0 <= pb.x1 && pb.y0 <= pb.y1) {
            L.ax0 = std::min(L.ax0, pb.x0); L.ay0 = std::min(L.ay0, pb.y0);
            L.ax1 = std::max(L.ax1, pb.x1); L.ay1 = std::max(L.ay1, pb.y1);
            L.max_pw = std::max(L.max_pw, pb.x1 - pb.x0);
            L.max_ph = std::max(L.max_ph, pb.y1 - pb.y0);
        }
    }
    L.h_poly_net.assign(L.n_polys, 0u);
    for (uint32_t i = 0; i < L.n_edges; ++i) {
        uint32_t nid = (uint32_t)(L.h_edges[i].flags >> 1);
        if (nid != 0) L.h_poly_net[L.h_edges[i].poly_id] = nid;
    }
    {
        std::string npath = dir + "/" + name + "_nets.bin";
        FILE* nf = fopen(npath.c_str(), "rb");
        if (nf) {
            char nmag[8]; uint32_t nnp = 0;
            if (fread(nmag, 1, 8, nf) == 8 && memcmp(nmag, "IGNT0001", 8) == 0 &&
                fread(&nnp, 4, 1, nf) == 1 && nnp == L.n_polys &&
                (nnp == 0 || fread(L.h_poly_net.data(), 4, nnp, nf) == nnp)) {
                L.has_nets_sidecar = true;
            } else {
                fprintf(stderr, "ERROR: Corrupt IGNT0001 sidecar %s\n", npath.c_str());
                fclose(nf); L.corrupt = true; return;
            }
            fclose(nf);
        }
    }
    L.loaded = true;
    if (L.n_edges == 0) { L.gpu_uploaded = true; return; }

    L.cell_nm = (name.find("Nwell") != std::string::npos || name.find("DNwell") != std::string::npos) ? 8000 : 4000;
    L.gx = std::max<int32_t>(1, (int32_t)(((int64_t)L.dx1 - L.dx0) / L.cell_nm + 2));
    L.gy = std::max<int32_t>(1, (int32_t)(((int64_t)L.dy1 - L.dy0) / L.cell_nm + 2));
    size_t nc = (size_t)L.gx * (size_t)L.gy;
    std::vector<uint32_t> cnt(nc, 0);
    for (uint32_t i = 0; i < L.n_edges; ++i) {
        const Edge& e = L.h_edges[i];
        int32_t cx0 = std::max(0, std::min(L.gx - 1, gpu_floor_div((int64_t)std::min(e.x0, e.x1) - L.dx0, L.cell_nm)));
        int32_t cx1 = std::max(0, std::min(L.gx - 1, gpu_floor_div((int64_t)std::max(e.x0, e.x1) - L.dx0, L.cell_nm)));
        int32_t cy0 = std::max(0, std::min(L.gy - 1, gpu_floor_div((int64_t)std::min(e.y0, e.y1) - L.dy0, L.cell_nm)));
        int32_t cy1 = std::max(0, std::min(L.gy - 1, gpu_floor_div((int64_t)std::max(e.y0, e.y1) - L.dy0, L.cell_nm)));
        for (int32_t cy = cy0; cy <= cy1; ++cy)
            for (int32_t cx = cx0; cx <= cx1; ++cx) cnt[(size_t)cy * L.gx + cx]++;
    }
    L.h_off.assign(nc + 1, 0);
    for (size_t c = 0; c < nc; ++c) L.h_off[c + 1] = L.h_off[c] + cnt[c];
    L.h_ce.assign(std::max<size_t>(1, L.h_off[nc]), 0);
    auto cur = L.h_off;
    for (uint32_t i = 0; i < L.n_edges; ++i) {
        const Edge& e = L.h_edges[i];
        int32_t cx0 = std::max(0, std::min(L.gx - 1, gpu_floor_div((int64_t)std::min(e.x0, e.x1) - L.dx0, L.cell_nm)));
        int32_t cx1 = std::max(0, std::min(L.gx - 1, gpu_floor_div((int64_t)std::max(e.x0, e.x1) - L.dx0, L.cell_nm)));
        int32_t cy0 = std::max(0, std::min(L.gy - 1, gpu_floor_div((int64_t)std::min(e.y0, e.y1) - L.dy0, L.cell_nm)));
        int32_t cy1 = std::max(0, std::min(L.gy - 1, gpu_floor_div((int64_t)std::max(e.y0, e.y1) - L.dy0, L.cell_nm)));
        for (int32_t cy = cy0; cy <= cy1; ++cy)
            for (int32_t cx = cx0; cx <= cx1; ++cx) L.h_ce[cur[(size_t)cy * L.gx + cx]++] = i;
    }
}

static void upload_edge_layer_gpu(GpuEdgeLayer& L) {
    if (L.gpu_uploaded || !L.loaded || L.n_edges == 0) { L.gpu_uploaded = true; return; }
    HIP_CHECK(hipMalloc(&L.d_edges, L.h_edges.size() * sizeof(Edge)));
    HIP_CHECK(hipMalloc(&L.d_off, L.h_off.size() * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&L.d_ce, L.h_ce.size() * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&L.d_hole_id, L.h_edge_hole_id.size() * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&L.d_pbbox, std::max<size_t>(1, L.h_pbbox.size()) * sizeof(PolyBBox)));
    HIP_CHECK(hipMalloc(&L.d_poly_net, std::max<size_t>(1, L.h_poly_net.size()) * sizeof(uint32_t)));
    HIP_CHECK(hipMemcpy(L.d_edges, L.h_edges.data(), L.h_edges.size() * sizeof(Edge), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(L.d_off, L.h_off.data(), L.h_off.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(L.d_ce, L.h_ce.data(), L.h_ce.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(L.d_hole_id, L.h_edge_hole_id.data(), L.h_edge_hole_id.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    if (!L.h_pbbox.empty()) HIP_CHECK(hipMemcpy(L.d_pbbox, L.h_pbbox.data(), L.h_pbbox.size() * sizeof(PolyBBox), hipMemcpyHostToDevice));
    if (!L.h_poly_net.empty()) HIP_CHECK(hipMemcpy(L.d_poly_net, L.h_poly_net.data(), L.h_poly_net.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    // Release host staging memory right after upload to keep RAM tight
    std::vector<Edge>().swap(L.h_edges);
    std::vector<uint32_t>().swap(L.h_off);
    std::vector<uint32_t>().swap(L.h_ce);
    std::vector<uint32_t>().swap(L.h_edge_hole_id);
    L.gpu_uploaded = true;
}

static GpuEdgeLayer* load_edge_layer(std::unordered_map<std::string, GpuEdgeLayer>& cache,
                                     const std::string& dir, const std::string& name, bool& io_corrupt) {
    auto it = cache.find(name);
    if (it != cache.end()) {
        if (it->second.corrupt) { io_corrupt = true; return nullptr; }
        if (!it->second.loaded) return nullptr;
        if (!it->second.gpu_uploaded) upload_edge_layer_gpu(it->second);
        return &it->second;
    }
    GpuEdgeLayer& L = cache[name];
    load_edge_layer_cpu(L, dir, name);
    if (L.corrupt) { io_corrupt = true; return nullptr; }
    if (!L.loaded) return nullptr;
    upload_edge_layer_gpu(L);
    return &L;
}

static GpuViaLayer* load_via_layer(std::unordered_map<std::string, GpuViaLayer>& cache,
                                   const std::string& dir, const std::string& vias_dir,
                                   const std::string& name, bool& io_corrupt) {
    auto it = cache.find(name);
    if (it != cache.end()) {
        if (it->second.corrupt) io_corrupt = true;
        return it->second.loaded ? &it->second : nullptr;
    }

    GpuViaLayer& V = cache[name];
    std::string path = vias_dir + "/" + name + "_vias.bin";
    FILE* f = fopen(path.c_str(), "rb");
    if (!f && vias_dir != dir) {
        path = dir + "/" + name + "_vias.bin";
        f = fopen(path.c_str(), "rb");
    }
    if (!f) {
        if (errno != ENOENT) { V.corrupt = true; io_corrupt = true; }
        return nullptr;
    }
    char mag[8];
    if (fread(mag, 1, 8, f) != 8 || memcmp(mag, "IGVI0001", 8) != 0 ||
        fread(&V.n_vias, 4, 1, f) != 1 || fread(&V.dx0, 4, 1, f) != 1 || fread(&V.dy0, 4, 1, f) != 1 ||
        fread(&V.dx1, 4, 1, f) != 1 || fread(&V.dy1, 4, 1, f) != 1) {
        fprintf(stderr, "ERROR: Corrupt IGVI0001 header in %s\n", path.c_str());
        fclose(f); V.corrupt = true; io_corrupt = true; return nullptr;
    }
    V.h_vias.resize(V.n_vias);
    if (V.n_vias > 0 && fread(V.h_vias.data(), sizeof(ViaBox), V.n_vias, f) != V.n_vias) {
        fprintf(stderr, "ERROR: Truncated IGVI0001 body in %s\n", path.c_str());
        fclose(f); V.corrupt = true; io_corrupt = true; return nullptr;
    }
    fclose(f);
    V.loaded = true;
    if (V.n_vias == 0) return &V;

    V.max_w = 260; V.max_h = 260;
    for (const auto& vb : V.h_vias) {
        int64_t w = (int64_t)vb.x1 - vb.x0, h = (int64_t)vb.y1 - vb.y0;
        if (w > V.max_w && w <= 20000) V.max_w = (int32_t)w;
        if (h > V.max_h && h <= 20000) V.max_h = (int32_t)h;
    }
    V.gx = std::max<int32_t>(1, (int32_t)(((int64_t)V.dx1 - V.dx0) / V.cell_nm + 2));
    V.gy = std::max<int32_t>(1, (int32_t)(((int64_t)V.dy1 - V.dy0) / V.cell_nm + 2));
    size_t nc = (size_t)V.gx * (size_t)V.gy;
    std::vector<uint32_t> cnt(nc, 0);
    for (uint32_t i = 0; i < V.n_vias; ++i) {
        int32_t cx = std::max(0, std::min(V.gx - 1, gpu_floor_div((int64_t)V.h_vias[i].x0 - V.dx0, V.cell_nm)));
        int32_t cy = std::max(0, std::min(V.gy - 1, gpu_floor_div((int64_t)V.h_vias[i].y0 - V.dy0, V.cell_nm)));
        cnt[(size_t)cy * V.gx + cx]++;
    }
    std::vector<uint32_t> off(nc + 1, 0);
    for (size_t c = 0; c < nc; ++c) off[c + 1] = off[c] + cnt[c];
    std::vector<uint32_t> idx(std::max<size_t>(1, off[nc]), 0);
    auto cur = off;
    for (uint32_t i = 0; i < V.n_vias; ++i) {
        int32_t cx = std::max(0, std::min(V.gx - 1, gpu_floor_div((int64_t)V.h_vias[i].x0 - V.dx0, V.cell_nm)));
        int32_t cy = std::max(0, std::min(V.gy - 1, gpu_floor_div((int64_t)V.h_vias[i].y0 - V.dy0, V.cell_nm)));
        idx[cur[(size_t)cy * V.gx + cx]++] = i;
    }
    HIP_CHECK(hipMalloc(&V.d_vias, V.h_vias.size() * sizeof(ViaBox)));
    HIP_CHECK(hipMalloc(&V.d_off, off.size() * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&V.d_idx, idx.size() * sizeof(uint32_t)));
    HIP_CHECK(hipMemcpy(V.d_vias, V.h_vias.data(), V.h_vias.size() * sizeof(ViaBox), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(V.d_off, off.data(), off.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(V.d_idx, idx.data(), idx.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    return &V;
}

static bool parse_i64_strict(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    long long v = strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = (int64_t)v;
    return true;
}

static std::vector<Rule> parse_deck(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) { fprintf(stderr, "ERROR: Cannot open deck %s\n", path.c_str()); exit(1); }
    std::vector<Rule> rules;
    std::string line;
    int lineno = 0;
    while (std::getline(f, line)) {
        lineno++;
        size_t hp = line.find('#');
        std::string comment = (hp != std::string::npos) ? line.substr(hp + 1) : "";
        std::string code = (hp != std::string::npos) ? line.substr(0, hp) : line;
        std::istringstream ss(code);
        std::string tok0;
        if (!(ss >> tok0)) continue; // blank or comment-only line
        Rule r; r.id = tok0;
        std::string sp1, sp2, extra;
        if (!(ss >> r.op >> r.layer_a >> r.layer_b >> sp1 >> sp2) || (ss >> extra)) {
            fprintf(stderr, "ERROR: Malformed rule line %d in %s: %s\n", lineno, path.c_str(), line.c_str());
            exit(1);
        }
        if (!parse_i64_strict(sp1, r.p1)) {
            fprintf(stderr, "ERROR: Invalid numeric p1 '%s' on line %d in %s\n", sp1.c_str(), lineno, path.c_str());
            exit(1);
        }
        size_t col = sp2.find(':');
        if (col != std::string::npos) {
            if (!parse_i64_strict(sp2.substr(0, col), r.p2) || !parse_i64_strict(sp2.substr(col + 1), r.p3)) {
                fprintf(stderr, "ERROR: Invalid numeric p2:p3 '%s' on line %d in %s\n", sp2.c_str(), lineno, path.c_str());
                exit(1);
            }
        } else {
            if (!parse_i64_strict(sp2, r.p2)) {
                fprintf(stderr, "ERROR: Invalid numeric p2 '%s' on line %d in %s\n", sp2.c_str(), lineno, path.c_str());
                exit(1);
            }
            r.p3 = r.p2;
        }
        r.desc = comment;
        rules.push_back(r);
    }
    return rules;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("Usage: %s <deck_file> <layers_dir> [gpu_id] [--vias-dir DIR] [--allow-missing-layers]\n", argv[0]);
        return 1;
    }
    std::string deck_path = argv[1], dir = argv[2], vias_dir = dir;
    std::vector<std::string> extra_decks;
    int req_gpu = 0;
    int load_threads = 16;
    bool allow_missing = false;
    bool require_nets = false;
    for (int a = 3; a < argc; ++a) {
        std::string s = argv[a];
        if (s == "--vias-dir" && a + 1 < argc) vias_dir = argv[++a];
        else if (s == "--extra-deck" && a + 1 < argc) extra_decks.push_back(argv[++a]);
        else if (s == "--threads" && a + 1 < argc) load_threads = std::max(1, atoi(argv[++a]));
        else if (s == "--allow-missing-layers") allow_missing = true;
        else if (s == "--require-nets") require_nets = true;
        else if (s == "--gpu" && a + 1 < argc) req_gpu = atoi(argv[++a]);
        else if (a == 3 && s[0] != '-') req_gpu = atoi(s.c_str());
    }
    int gpu_id = gpu_select_device(req_gpu);
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, gpu_id));

    std::vector<std::string> all_deck_paths;
    all_deck_paths.push_back(deck_path);
    for (const auto& ed : extra_decks) all_deck_paths.push_back(ed);

    std::vector<std::vector<Rule>> all_decks;
    size_t total_rules_all = 0;
    for (const auto& dp : all_deck_paths) {
        auto dr = parse_deck(dp);
        if (dr.empty()) { fprintf(stderr, "ERROR: 0 rules in deck %s\n", dp.c_str()); return 1; }
        total_rules_all += dr.size();
        all_decks.push_back(std::move(dr));
    }

    printf("==============================================================================\n");
    printf("  IronGPU-DRCEngine: FOUNDRY-AGNOSTIC MULTI-PRIMITIVE GPU DRC (%zu RULES, %zu DECK%s)\n",
           total_rules_all, all_decks.size(), all_decks.size() == 1 ? "" : "S");
    printf("  Deck: %s | GPU %d: %s\n", deck_path.c_str(), gpu_id, prop.name);
    printf("==============================================================================\n");

    std::unordered_map<std::string, GpuEdgeLayer> ecache;
    std::unordered_map<std::string, GpuViaLayer> vcache;
    uint32_t* d_vios = nullptr;
    HIP_CHECK(hipMalloc(&d_vios, 2 * sizeof(uint32_t)));

    // Multi-threaded parallel CPU prefetch & spatial grid binning across ALL unique edge layers!
    {
        auto tp0 = std::chrono::high_resolution_clock::now();
        std::vector<std::string> uniq_edge_names;
        std::unordered_set<std::string> seen;
        auto add_edge = [&](const std::string& nm) {
            if (!nm.empty() && nm != "-" && seen.insert(nm).second) uniq_edge_names.push_back(nm);
        };
        for (const auto& dr : all_decks) {
            for (const auto& R : dr) {
                if (R.op == "VIA_ARRAY") continue;
                add_edge(R.layer_a);
                if (R.op != "ENCLOSING_VIA") add_edge(R.layer_b);
            }
        }
        // Pre-create slots on main thread so workers touch disjoint GpuEdgeLayer structs lock-free!
        std::vector<GpuEdgeLayer*> slot_ptrs;
        slot_ptrs.reserve(uniq_edge_names.size());
        for (const auto& nm : uniq_edge_names) slot_ptrs.push_back(&ecache[nm]);

        int nthr = std::min<int>(load_threads, std::max<int>(1, (int)std::thread::hardware_concurrency()));
        nthr = std::min<int>(nthr, std::max<int>(1, (int)uniq_edge_names.size()));
        std::atomic<size_t> next_idx{0};
        auto worker = [&]() {
            while (true) {
                size_t k = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (k >= uniq_edge_names.size()) break;
                load_edge_layer_cpu(*slot_ptrs[k], dir, uniq_edge_names[k]);
            }
        };
        if (nthr <= 1) {
            worker();
        } else {
            std::vector<std::thread> ths;
            ths.reserve(nthr);
            for (int t = 0; t < nthr; ++t) ths.emplace_back(worker);
            for (auto& th : ths) th.join();
        }
        double pref_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tp0).count();
        printf("  [Prefetch] Parsed & gridded %zu unique edge layers across %d threads in %.1f ms!\n",
               uniq_edge_names.size(), nthr, pref_ms);
    }

    double total_gpu_ms = 0.0;
    uint32_t total_vios = 0, executed = 0, skipped = 0, failed_rules = 0;
    bool io_corrupt = false;
    std::vector<std::string> skipped_ids;

    auto check_net_sidecar = [&](const GpuEdgeLayer* L, const std::string& lname, const std::string& rid) {
        if (!L || L->n_polys == 0 || L->has_nets_sidecar) return;
        if (require_nets || L->n_polys > 32767u) {
            fprintf(stderr, "ERROR: Missing required IGNT0001 net sidecar %s_nets.bin for rule %s (n_polys=%u)\n",
                    lname.c_str(), rid.c_str(), L->n_polys);
            io_corrupt = true;
        }
    };

    std::unordered_map<std::string, uint32_t> rule_memo;

    for (size_t di = 0; di < all_decks.size(); ++di) {
        const auto& rules = all_decks[di];
        double deck_gpu_ms = 0.0;
        uint32_t deck_vios = 0, deck_exec = 0, deck_skip = 0, deck_fail = 0;
        for (const auto& R : rules) {
        uint32_t hv = 0;
        double ms = 0.0;

        // Exact cross-deck rule memoization: if an identical primitive/layers/params check already ran
        // in an earlier deck (e.g. KLayout 486-rule + Magic 160-rule shared pass), reuse its exact count!
        std::string rkey = R.op + "|" + R.layer_a + "|" + R.layer_b + "|" +
                           std::to_string(R.p1) + "|" + std::to_string(R.p2) + "|" +
                           std::to_string(R.p3);
        auto mit = rule_memo.find(rkey);
        if (mit != rule_memo.end()) {
            hv = mit->second;
            executed++;
            total_vios += hv;
            if (hv > 0) failed_rules++;
            deck_exec++;
            deck_vios += hv;
            if (hv > 0) deck_fail++;
            printf("  %-12s | %-17s | %-14s %-15s | vios=%6u |  0.00 ms (cached)\n",
                   R.id.c_str(), R.op.c_str(), R.layer_a.c_str(), R.layer_b.c_str(), hv);
            continue;
        }

        if (R.op == "VIA_ARRAY") {
            auto* V = load_via_layer(vcache, dir, vias_dir, R.layer_a, io_corrupt);
            if (!V) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + ")"); continue; }
            executed++;
            if (V->n_vias > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_via_array, dim3((V->n_vias + 255) / 256), dim3(256), 0, 0,
                                   V->d_vias, V->n_vias, V->d_off, V->d_idx, V->gx, V->gy, V->dx0, V->dy0,
                                   V->cell_nm, (int32_t)R.p1, (int32_t)R.p2, (int32_t)R.p3,
                                   V->max_w, V->max_h, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
            }
        } else if (R.op == "WIDTH" || R.op == "SPACE" || R.op == "NOTCH") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + ")"); continue; }
            executed++;
            if (A->n_edges > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                bool is_w = (R.op == "WIDTH");
                bool is_s = (R.op == "SPACE" || R.op == "NOTCH");
                hipLaunchKernelGGL(k_width_space, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->n_edges, A->d_off, A->d_ce, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm,
                                   is_w ? (int32_t)R.p1 : 0, is_s ? (int32_t)R.p1 : 0,
                                   is_w ? 1 : 0, is_s ? 1 : 0, (R.op == "NOTCH") ? 1 : 0, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
            }
        } else if (R.op == "WIDE_SPACE") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + ")"); continue; }
            executed++;
            if (A->n_edges > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 8));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_wide_space, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_pbbox, A->d_edges, A->n_edges, A->d_off, A->d_ce, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm,
                                   (int32_t)R.p1, (int32_t)R.p2, d_vios, d_vios + 1);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                uint32_t hvo[2] = {0, 0};
                HIP_CHECK(hipMemcpy(hvo, d_vios, 8, hipMemcpyDeviceToHost));
                hv = hvo[0];
                if (hvo[1] > 0) { fprintf(stderr, "ERROR: Sweep iteration budget exceeded in %s (%s)\n", R.id.c_str(), R.op.c_str()); io_corrupt = true; }
            }
        } else if (R.op == "MIN_AREA") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + ")"); continue; }
            executed++;
            if (A->n_edges > 0 && A->n_polys > 0) {
                unsigned long long* d_pa = nullptr;
                HIP_CHECK(hipMalloc(&d_pa, (size_t)A->n_polys * sizeof(unsigned long long)));
                HIP_CHECK(hipMemset(d_pa, 0, (size_t)A->n_polys * sizeof(unsigned long long)));
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_poly_area_accum, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->n_edges, A->dx0, A->dy0, d_pa);
                HIP_CHECK_LAUNCH();
                hipLaunchKernelGGL(k_poly_area_check, dim3((A->n_polys + 255) / 256), dim3(256), 0, 0,
                                   d_pa, A->n_polys, 2LL * R.p1, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipFree(d_pa));
            }
        } else if (R.op == "SEPARATION") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            auto* B = load_edge_layer(ecache, dir, R.layer_b, io_corrupt);
            if (!A || !B) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + "," + R.layer_b + ")"); continue; }
            executed++;
            if (A->n_edges > 0 && B->n_edges > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_separation, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->n_edges, A->d_off, A->d_ce, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm,
                                   B->d_edges, B->d_off, B->d_ce,
                                   B->gx, B->gy, B->dx0, B->dy0, B->cell_nm,
                                   (int32_t)R.p1, (int)R.p2, d_vios);
                HIP_CHECK_LAUNCH();
                if (R.p2 == 0) {
                    // When overlap is forbidden (p2 == 0), also check full deep-interior containment
                    // beyond the separation search halo (e.g. dummy shape deep inside a wide keepout).
                    hipLaunchKernelGGL(k_forbidden_overlap, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                       A->d_edges, A->n_edges, B->d_edges, B->d_off, B->d_ce,
                                       B->gx, B->gy, B->dx0, B->dy0, B->cell_nm, B->max_pw, 0, d_vios);
                    HIP_CHECK_LAUNCH();
                    hipLaunchKernelGGL(k_forbidden_overlap, dim3((B->n_edges + 255) / 256), dim3(256), 0, 0,
                                       B->d_edges, B->n_edges, A->d_edges, A->d_off, A->d_ce,
                                       A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, A->max_pw, 1, d_vios);
                    HIP_CHECK_LAUNCH();
                }
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
            }
        } else if (R.op == "ENCLOSING") {
            auto* Outer = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            auto* Inner = load_edge_layer(ecache, dir, R.layer_b, io_corrupt);
            if (!Outer || !Inner) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + "," + R.layer_b + ")"); continue; }
            executed++;
            if (Inner->n_edges > 0) {
                if (Outer->n_edges == 0) {
                    hv = Inner->n_polys;
                } else {
                    HIP_CHECK(hipMemset(d_vios, 0, 4));
                    auto t0 = std::chrono::high_resolution_clock::now();
                    hipLaunchKernelGGL(k_enclosing_general, dim3((Inner->n_edges + 255) / 256), dim3(256), 0, 0,
                                       Inner->d_edges, Inner->n_edges, Outer->d_edges, Outer->d_off, Outer->d_ce,
                                       Outer->gx, Outer->gy, Outer->dx0, Outer->dy0, Outer->cell_nm,
                                       (int32_t)R.p1, (int32_t)R.p2, d_vios);
                    HIP_CHECK_LAUNCH();
                    hipLaunchKernelGGL(k_outer_hole_in_inner, dim3((Outer->n_edges + 255) / 256), dim3(256), 0, 0,
                                       Outer->d_edges, Outer->n_edges, Inner->d_edges, Inner->d_off, Inner->d_ce,
                                       Inner->gx, Inner->gy, Inner->dx0, Inner->dy0, Inner->cell_nm, d_vios);
                    HIP_CHECK_LAUNCH();
                    HIP_CHECK(hipDeviceSynchronize());
                    ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                    HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
                }
            }
        } else if (R.op == "FORBIDDEN_OVERLAP") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            auto* B = load_edge_layer(ecache, dir, R.layer_b, io_corrupt);
            if (!A || !B) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + "," + R.layer_b + ")"); continue; }
            executed++;
            if (A->n_edges > 0 && B->n_edges > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                // Symmetric: check A inside/crossing B AND B deep-inside A (skip_cross=1 on pass 2 since A x B crossings are symmetric!)
                hipLaunchKernelGGL(k_forbidden_overlap, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->n_edges, B->d_edges, B->d_off, B->d_ce,
                                   B->gx, B->gy, B->dx0, B->dy0, B->cell_nm, B->max_pw, 0, d_vios);
                HIP_CHECK_LAUNCH();
                hipLaunchKernelGGL(k_forbidden_overlap, dim3((B->n_edges + 255) / 256), dim3(256), 0, 0,
                                   B->d_edges, B->n_edges, A->d_edges, A->d_off, A->d_ce,
                                   A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, A->max_pw, 1, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
            }
        } else if (R.op == "MIN_HOLE_AREA") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + ")"); continue; }
            executed++;
            if (A->n_edges > 0 && A->n_hole_loops > 0) {
                unsigned long long* d_ha = nullptr;
                HIP_CHECK(hipMalloc(&d_ha, (size_t)A->n_hole_loops * sizeof(unsigned long long)));
                HIP_CHECK(hipMemset(d_ha, 0, (size_t)A->n_hole_loops * sizeof(unsigned long long)));
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_hole_area_accum, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->d_hole_id, A->n_edges, A->dx0, A->dy0, d_ha);
                HIP_CHECK_LAUNCH();
                hipLaunchKernelGGL(k_poly_area_check, dim3((A->n_hole_loops + 255) / 256), dim3(256), 0, 0,
                                   d_ha, A->n_hole_loops, 2LL * R.p1, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipFree(d_ha));
            }
        } else if (R.op == "MAX_WIDTH") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + ")"); continue; }
            executed++;
            if (A->n_edges > 0 && A->n_polys > 0 && A->max_pw > R.p1 && A->max_ph > R.p1) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_max_width_edges, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_pbbox, A->d_edges, A->n_edges, A->d_off, A->d_ce,
                                   A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, (int32_t)R.p1, (int)R.p2, d_vios);
                HIP_CHECK_LAUNCH();
                int32_t step_nm = std::max<int32_t>(2500, (int32_t)(R.p1 / 6));
                int32_t g_ox = (A->ax0 <= A->ax1) ? A->ax0 : A->dx0;
                int32_t g_oy = (A->ay0 <= A->ay1) ? A->ay0 : A->dy0;
                int32_t g_x1 = (A->ax0 <= A->ax1) ? A->ax1 : A->dx1;
                int32_t g_y1 = (A->ay0 <= A->ay1) ? A->ay1 : A->dy1;
                int32_t nx_pts = std::max<int32_t>(1, (int32_t)(((int64_t)g_x1 - g_ox + step_nm - 1) / step_nm));
                int32_t ny_pts = std::max<int32_t>(1, (int32_t)(((int64_t)g_y1 - g_oy + step_nm - 1) / step_nm));
                hipLaunchKernelGGL(k_max_width_grid, dim3((nx_pts + 15) / 16, (ny_pts + 15) / 16), dim3(16, 16), 0, 0,
                                   A->d_pbbox, A->d_edges, A->d_off, A->d_ce,
                                   A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, g_ox, g_oy, nx_pts, ny_pts, step_nm,
                                   A->max_pw, (int32_t)R.p1, (int)R.p2, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
            }
        } else if (R.op == "MAX_TAP_DIST") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            auto* B = load_edge_layer(ecache, dir, R.layer_b, io_corrupt);
            if (!A || !B) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + "," + R.layer_b + ")"); continue; }
            check_net_sidecar(A, R.layer_a, R.id);
            check_net_sidecar(B, R.layer_b, R.id);
            executed++;
            if (A->n_edges > 0) {
                if (B->n_edges == 0) {
                    hv = A->n_polys;
                } else if (R.p2 == 1) {
                    uint32_t* d_ok = nullptr;
                    HIP_CHECK(hipMalloc(&d_ok, (size_t)A->n_polys * sizeof(uint32_t)));
                    HIP_CHECK(hipMemset(d_ok, 0, (size_t)A->n_polys * sizeof(uint32_t)));
                    HIP_CHECK(hipMemset(d_vios, 0, 8));
                    auto t0 = std::chrono::high_resolution_clock::now();
                    hipLaunchKernelGGL(k_max_tap_poly_edges, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                       A->d_edges, A->d_poly_net, A->n_edges, B->d_edges, B->d_poly_net, B->d_off, B->d_ce,
                                       B->gx, B->gy, B->dx0, B->dy0, B->cell_nm, (int32_t)R.p1, d_ok);
                    HIP_CHECK_LAUNCH();
                    hipLaunchKernelGGL(k_max_tap_poly_inside, dim3((B->n_edges + 255) / 256), dim3(256), 0, 0,
                                       B->d_edges, B->d_poly_net, B->n_edges, A->d_edges, A->d_poly_net, A->d_off, A->d_ce,
                                       A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, d_ok);
                    HIP_CHECK_LAUNCH();
                    hipLaunchKernelGGL(k_max_tap_poly_count, dim3((A->n_polys + 255) / 256), dim3(256), 0, 0,
                                       d_ok, A->n_polys, d_vios);
                    HIP_CHECK_LAUNCH();
                    HIP_CHECK(hipDeviceSynchronize());
                    ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                    HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
                    HIP_CHECK(hipFree(d_ok));
                } else {
                    HIP_CHECK(hipMemset(d_vios, 0, 8));
                    auto t0 = std::chrono::high_resolution_clock::now();
                    hipLaunchKernelGGL(k_max_tap_dist, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                       A->d_edges, A->d_poly_net, A->n_edges, B->d_edges, B->d_poly_net, B->d_off, B->d_ce,
                                       B->gx, B->gy, B->dx0, B->dy0, B->cell_nm, (int32_t)R.p1, d_vios, d_vios + 1);
                    HIP_CHECK_LAUNCH();
                    hipLaunchKernelGGL(k_max_tap_dist_interior, dim3((A->n_polys + 255) / 256), dim3(256), 0, 0,
                                       A->d_pbbox, A->d_poly_net, A->n_polys,
                                       A->d_edges, A->d_off, A->d_ce, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm,
                                       B->d_edges, B->d_poly_net, B->d_off, B->d_ce, B->gx, B->gy, B->dx0, B->dy0, B->cell_nm,
                                       (int32_t)R.p1, d_vios);
                    HIP_CHECK_LAUNCH();
                    HIP_CHECK(hipDeviceSynchronize());
                    ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                    uint32_t hvo[2] = {0, 0};
                    HIP_CHECK(hipMemcpy(hvo, d_vios, 8, hipMemcpyDeviceToHost));
                    hv = hvo[0];
                    if (hvo[1] > 0) { fprintf(stderr, "ERROR: Sweep iteration budget exceeded in %s (MAX_TAP_DIST)\n", R.id.c_str()); io_corrupt = true; }
                }
            }
        } else if (R.op == "EXACT_EOL_ENCLOSING") {
            auto* Outer = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            auto* Inner = load_via_layer(vcache, dir, vias_dir, R.layer_b, io_corrupt);
            if (!Outer || !Inner) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + "," + R.layer_b + ")"); continue; }
            executed++;
            if (Inner->n_vias > 0) {
                if (Outer->n_edges == 0) {
                    hv = Inner->n_vias;
                } else {
                    HIP_CHECK(hipMemset(d_vios, 0, 4));
                    auto t0 = std::chrono::high_resolution_clock::now();
                    hipLaunchKernelGGL(k_exact_eol_enclosing, dim3((Inner->n_vias + 255) / 256), dim3(256), 0, 0,
                                       Inner->d_vias, Inner->n_vias, Outer->d_edges, Outer->d_off, Outer->d_ce,
                                       Outer->gx, Outer->gy, Outer->dx0, Outer->dy0, Outer->cell_nm,
                                       (int32_t)R.p1, (int32_t)R.p2, d_vios);
                    HIP_CHECK_LAUNCH();
                    HIP_CHECK(hipDeviceSynchronize());
                    ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                    HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
                }
            }
        } else if (R.op == "DIFF_NET_SPACE" || R.op == "SAME_NET_SPACE") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + ")"); continue; }
            check_net_sidecar(A, R.layer_a, R.id);
            executed++;
            if (A->n_edges > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_net_space, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->d_poly_net, A->n_edges, A->d_off, A->d_ce,
                                   A->gx, A->gy, A->dx0, A->dy0, A->cell_nm,
                                   (int32_t)R.p1, (R.op == "SAME_NET_SPACE") ? 1 : 0, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
            }
        } else if (R.op == "NON_EMPTY") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + ")"); continue; }
            executed++;
            if (A->n_polys > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_non_empty, dim3((A->n_polys + 255) / 256), dim3(256), 0, 0, A->n_polys, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
            }
        } else if (R.op == "MAX_AREA") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + ")"); continue; }
            executed++;
            if (A->n_edges > 0 && A->n_polys > 0) {
                unsigned long long* d_pa = nullptr;
                HIP_CHECK(hipMalloc(&d_pa, (size_t)A->n_polys * sizeof(unsigned long long)));
                HIP_CHECK(hipMemset(d_pa, 0, (size_t)A->n_polys * sizeof(unsigned long long)));
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_poly_area_accum, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->n_edges, A->dx0, A->dy0, d_pa);
                HIP_CHECK_LAUNCH();
                hipLaunchKernelGGL(k_poly_max_area_check, dim3((A->n_polys + 255) / 256), dim3(256), 0, 0,
                                   d_pa, A->d_pbbox, A->n_polys, 2LL * R.p1, (int32_t)R.p2, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipFree(d_pa));
            }
        } else if (R.op == "EXACT_DIM") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + ")"); continue; }
            executed++;
            if (A->n_edges > 0 && A->n_polys > 0) {
                unsigned long long* d_pa = nullptr;
                HIP_CHECK(hipMalloc(&d_pa, (size_t)A->n_polys * sizeof(unsigned long long)));
                HIP_CHECK(hipMemset(d_pa, 0, (size_t)A->n_polys * sizeof(unsigned long long)));
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_poly_area_accum, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->n_edges, A->dx0, A->dy0, d_pa);
                HIP_CHECK_LAUNCH();
                hipLaunchKernelGGL(k_exact_dim, dim3((A->n_polys + 255) / 256), dim3(256), 0, 0,
                                   d_pa, A->d_pbbox, A->n_polys, R.p1, R.p2, R.p3, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipFree(d_pa));
            }
        } else if (R.op == "OVERLAP_MIN") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            auto* B = load_edge_layer(ecache, dir, R.layer_b, io_corrupt);
            if (!A || !B) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + "," + R.layer_b + ")"); continue; }
            executed++;
            if (A->n_edges > 0 && B->n_edges > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_overlap_min, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->n_edges, A->d_off, A->d_ce, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm,
                                   B->d_edges, B->d_off, B->d_ce, B->gx, B->gy, B->dx0, B->dy0, B->cell_nm,
                                   (int32_t)R.p1, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
            }
        } else if (R.op == "SAME_NET_SEP" || R.op == "DIFF_NET_SEP") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            auto* B = load_edge_layer(ecache, dir, R.layer_b, io_corrupt);
            if (!A || !B) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + "," + R.layer_b + ")"); continue; }
            check_net_sidecar(A, R.layer_a, R.id);
            check_net_sidecar(B, R.layer_b, R.id);
            executed++;
            if (A->n_edges > 0 && B->n_edges > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_net_sep, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->d_poly_net, A->n_edges, A->d_off, A->d_ce, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm,
                                   B->d_edges, B->d_poly_net, B->d_off, B->d_ce, B->gx, B->gy, B->dx0, B->dy0, B->cell_nm,
                                   (int32_t)R.p1, (int)R.p2, (R.op == "SAME_NET_SEP") ? 1 : 0, d_vios);
                HIP_CHECK_LAUNCH();
                if (R.p2 == 0) {
                    // Net-aware deep-interior containment when overlap is forbidden on SAME_NET_SEP / DIFF_NET_SEP!
                    int wsame = (R.op == "SAME_NET_SEP") ? 1 : 0;
                    hipLaunchKernelGGL(k_net_forbidden_overlap, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                       A->d_edges, A->d_poly_net, A->n_edges, B->d_edges, B->d_poly_net, B->d_off, B->d_ce,
                                       B->gx, B->gy, B->dx0, B->dy0, B->cell_nm, wsame, d_vios);
                    HIP_CHECK_LAUNCH();
                    hipLaunchKernelGGL(k_net_forbidden_overlap, dim3((B->n_edges + 255) / 256), dim3(256), 0, 0,
                                       B->d_edges, B->d_poly_net, B->n_edges, A->d_edges, A->d_poly_net, A->d_off, A->d_ce,
                                       A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, wsame, d_vios);
                    HIP_CHECK_LAUNCH();
                }
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
            }
        } else if (R.op == "ENCLOSING_EDGE") {
            auto* Outer = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            auto* Inner = load_edge_layer(ecache, dir, R.layer_b, io_corrupt);
            if (!Outer || !Inner) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + "," + R.layer_b + ")"); continue; }
            executed++;
            if (Inner->n_edges > 0 && Outer->n_edges > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_enclosing_edge, dim3((Inner->n_edges + 255) / 256), dim3(256), 0, 0,
                                   Inner->d_edges, Inner->n_edges, Inner->d_off, Inner->d_ce,
                                   Inner->gx, Inner->gy, Inner->dx0, Inner->dy0, Inner->cell_nm,
                                   Outer->d_edges, Outer->d_off, Outer->d_ce,
                                   Outer->gx, Outer->gy, Outer->dx0, Outer->dy0, Outer->cell_nm,
                                   (int32_t)R.p1, (int)R.p2, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
            }
        } else if (R.op == "PROJECTION_SEP") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            auto* B = load_edge_layer(ecache, dir, R.layer_b, io_corrupt);
            if (!A || !B) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + "," + R.layer_b + ")"); continue; }
            executed++;
            if (A->n_edges > 0 && B->n_edges > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_proj_sep, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->n_edges, A->d_off, A->d_ce, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm,
                                   B->d_edges, B->d_off, B->d_ce, B->gx, B->gy, B->dx0, B->dy0, B->cell_nm,
                                   (int32_t)R.p1, (int)R.p2, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
            }
        } else if (R.op == "MAX_EDGE_LEN") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + ")"); continue; }
            executed++;
            if (A->n_edges > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_max_edge_len, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->n_edges, R.p1, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
            }
        } else {
            fprintf(stderr, "ERROR: Unknown rule op '%s' in %s\n", R.op.c_str(), R.id.c_str());
            return 1;
        }

        rule_memo[rkey] = hv;
        total_gpu_ms += ms;
        total_vios += hv;
        deck_gpu_ms += ms;
        deck_vios += hv;
        deck_exec++;
        if (hv > 0) { failed_rules++; deck_fail++; }
        if (hv > 0 || ms >= 0.5) {
            printf("  %-12s | %-17s | %-14s %-15s | vios=%6u | %6.2f ms\n",
                   R.id.c_str(), R.op.c_str(), R.layer_a.c_str(), R.layer_b.c_str(), hv, ms);
        }
    }
    deck_skip = (uint32_t)rules.size() - deck_exec;
    printf("  DECK_SUMMARY: %s | RULES=%u/%zu | SKIPPED=%u | FAILED=%u | VIOS=%u | GPU=%.2f ms\n",
           all_deck_paths[di].c_str(), deck_exec, rules.size(), deck_skip, deck_fail, deck_vios, deck_gpu_ms);
    }

    for (auto& kv : ecache) kv.second.free_gpu();
    for (auto& kv : vcache) kv.second.free_gpu();
    HIP_CHECK(hipFree(d_vios));

    if (io_corrupt) {
        fprintf(stderr, "ERROR: Corrupt or out-of-bounds layer binary encountered (fail-closed)!\n");
        return 1;
    }
    if (executed == 0) {
        fprintf(stderr, "ERROR: 0 rules executed from %s against %s (fail-closed)!\n",
                deck_path.c_str(), dir.c_str());
        return 1;
    }
    if (skipped > 0 && !allow_missing) {
        fprintf(stderr, "ERROR: Incomplete rule execution (%u/%zu rules skipped due to missing layers; pass --allow-missing-layers to permit partial runs):\n",
                skipped, total_rules_all);
        for (size_t i = 0; i < std::min<size_t>(skipped_ids.size(), 12); ++i)
            fprintf(stderr, "  missing: %s\n", skipped_ids[i].c_str());
        if (skipped_ids.size() > 12) fprintf(stderr, "  ... and %zu more\n", skipped_ids.size() - 12);
        return 1;
    }

    printf("==============================================================================\n");
    printf("  RULES EXECUTED: %u / %zu (SKIPPED: %u) | FAILED RULES: %u | TOTAL VIOS: %u | GPU: %.2f ms!\n",
           executed, total_rules_all, skipped, failed_rules, total_vios, total_gpu_ms);
    printf("  VERDICT: %s\n", (total_vios == 0) ? "CLEAN (0 VIOLATIONS ACROSS ALL EXECUTED RULES!)" : "VIOLATIONS FOUND!");
    printf("==============================================================================\n");
    return (total_vios == 0) ? 0 : 2;
}
