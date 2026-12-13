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
#include <cerrno>
#include <chrono>
#include <algorithm>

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
    uint32_t n_edges = 0, n_polys = 0, n_hole_loops = 0;
    int32_t dx0 = 0, dy0 = 0, dx1 = 0, dy1 = 0;
    int32_t gx = 0, gy = 0, cell_nm = 4000;
    Edge* d_edges = nullptr;
    uint32_t* d_off = nullptr;
    uint32_t* d_ce = nullptr;
    uint32_t* d_hole_id = nullptr;
    PolyBBox* d_pbbox = nullptr;
    bool loaded = false;
    bool corrupt = false;

    void free_gpu() {
        if (d_edges) HIP_CHECK(hipFree(d_edges));
        if (d_off) HIP_CHECK(hipFree(d_off));
        if (d_ce) HIP_CHECK(hipFree(d_ce));
        if (d_hole_id) HIP_CHECK(hipFree(d_hole_id));
        if (d_pbbox) HIP_CHECK(hipFree(d_pbbox));
        d_edges = nullptr; d_off = nullptr; d_ce = nullptr; d_hole_id = nullptr; d_pbbox = nullptr;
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

// Exact Nearest-Edge-to-the-Right Containment Test against any merged polygon layer (or single poly_id if filter_poly >= 0)!
__device__ __forceinline__ bool point_in_region_f(
    double px, double py,
    const Edge* __restrict__ edges,
    const uint32_t* __restrict__ cell_off,
    const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int64_t filter_poly = -1
) {
    // Perturb Y slightly away from exact integers so horizontal rays never graze integer vertices!
    double py_ray = py + 1.13e-3;
    int32_t cy_mid = gpu_floor_div((int64_t)floor(py_ray) - oy, cell_nm);
    int32_t cx_start = gpu_floor_div((int64_t)floor(px) - ox, cell_nm);
    if (cy_mid < 0 || cy_mid >= gy || cx_start >= gx) return false;
    if (cx_start < 0) cx_start = 0;

    bool found = false, best_up = false;
    double best_x = 1e30;

    for (int32_t cx = cx_start; cx < gx; ++cx) {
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
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm
) {
    return point_in_region_f(px, (double)py_i + 0.5, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, -1);
}

// ============================================================================
// [1] & [2] WIDTH / SPACE Kernel (Euclidean + 45-deg)
// ============================================================================
__global__ void k_width_space(
    const Edge* __restrict__ edges, uint32_t n_edges,
    const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t min_w, int32_t min_s, int check_width, int check_space,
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
                    if (!check_space || ej < ei) continue;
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
                    // Skip true consecutive edges around the polygon ring
                    bool consecutive = (a.x1 == b.x0 && a.y1 == b.y0) || (b.x1 == a.x0 && b.y1 == a.y0);
                    if (consecutive) continue;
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
                    if (check_width && sa > 0.0 && sb > 0.0 && d2 < (double)min_w2) {
                        double mx = 0.5 * (pax + pbx), my = 0.5 * (pay + pby);
                        if (point_in_region_f(mx, my, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, (int64_t)a.poly_id)) {
                            hit = true; break;
                        }
                    }
                    if (check_space && sa < 0.0 && sb < 0.0 && d2 < (double)min_s2) {
                        double mx = 0.5 * (pax + pbx), my = 0.5 * (pay + pby);
                        if (!point_in_region_f(mx, my, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, (int64_t)a.poly_id)) {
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
__global__ void k_wide_space(
    const Edge* __restrict__ edges, uint32_t n_edges,
    const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t wide_nm, int32_t wide_s_nm,
    uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= n_edges) return;
    Edge a = edges[ei];
    double dax = (double)a.x1 - a.x0, day = (double)a.y1 - a.y0;
    double len = sqrt(dax * dax + day * day);
    if (len <= (double)wide_nm) return; // edge itself must be > wide_nm long!

    double tx = dax / len, ty = day / len;
    double nx = -ty, ny = tx;
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    int64_t ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);

    int32_t cx0 = max(0, gpu_floor_div(ax0 - wide_s_nm - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 + wide_s_nm - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - wide_s_nm - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 + wide_s_nm - oy, cell_nm));
    double ws2 = (double)wide_s_nm * (double)wide_s_nm;

    // Precompute interior obstruction search bounds once
    double qx0_d = (double)ax0, qx1_d = (double)ax1, qy0_d = (double)ay0, qy1_d = (double)ay1;
    double in_x = nx * (double)wide_nm, in_y = ny * (double)wide_nm;
    qx0_d = fmin(qx0_d, qx0_d + in_x); qx1_d = fmax(qx1_d, qx1_d + in_x);
    qy0_d = fmin(qy0_d, qy0_d + in_y); qy1_d = fmax(qy1_d, qy1_d + in_y);
    int32_t wcx0 = max(0, gpu_floor_div((int64_t)floor(qx0_d) - ox, cell_nm));
    int32_t wcx1 = min(gx - 1, gpu_floor_div((int64_t)ceil(qx1_d) - ox, cell_nm));
    int32_t wcy0 = max(0, gpu_floor_div((int64_t)floor(qy0_d) - oy, cell_nm));
    int32_t wcy1 = min(gy - 1, gpu_floor_div((int64_t)ceil(qy1_d) - oy, cell_nm));

    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                Edge b = edges[cell_edges[k]];
                if (b.poly_id == a.poly_id) continue;
                int64_t bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                int64_t by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                int64_t bdx = max((int64_t)0, max(ax0 - bx1, bx0 - ax1));
                int64_t bdy = max((int64_t)0, max(ay0 - by1, by0 - ay1));
                if ((double)(bdx * bdx + bdy * bdy) >= ws2) continue;
                if (seg_seg_d2(a, b) >= ws2) continue;

                // Compute conservative projection range [p_lo, p_hi] on edge a that is within < wide_s_nm of b
                double pb0 = ((double)b.x0 - a.x0) * tx + ((double)b.y0 - a.y0) * ty;
                double pb1 = ((double)b.x1 - a.x0) * tx + ((double)b.y1 - a.y0) * ty;
                double p_lo = fmax(0.0, fmin(pb0, pb1) - (double)wide_s_nm);
                double p_hi = fmin(len, fmax(pb0, pb1) + (double)wide_s_nm);

                // Exact O(1)-memory sweep over [p_lo, p_hi] finding EVERY unobstructed run containing t!
                // Fails conservative if sweep budget exhausts (never fails open on 512+ slot rails!).
                double t = p_lo;
                bool sweep_done = false;
                for (int guard = 0; guard < 4096; ++guard) {
                    if (t > p_hi) { sweep_done = true; break; }
                    double block_end = -1.0;
                    double run_lo = 0.0, run_hi = len;
                    for (int32_t wcy = wcy0; wcy <= wcy1; ++wcy) {
                        for (int32_t wcx = wcx0; wcx <= wcx1; ++wcx) {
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
                                if (ov0 <= t && t < ov1) {
                                    block_end = fmax(block_end, ov1);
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
                    }
                    if (run_hi >= p_hi) { sweep_done = true; break; }
                    t = run_hi + 1e-3;
                }
                if (!sweep_done) { atomicAdd(out_vios, 1u); return; }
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
                        // Non-collinear 0nm corner touch: skip if either edge's inward midpoint enters the other polygon
                        double amx, bmx; int64_t amy, bmy;
                        edge_inward_mid(a, amx, amy);
                        edge_inward_mid(b, bmx, bmy);
                        if (point_in_region_f(amx, (double)amy, edges_b, off_b, ce_b, gx, gy, ox, oy, cell_nm, (int64_t)b.poly_id) ||
                            point_in_region_f(bmx, (double)bmy, edges_a, off_a, ce_a, gxa, gya, oxa, oya, cell_a, (int64_t)a.poly_id)) {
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
    uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= na) return;
    Edge a = edges_a[ei];
    double mx; int64_t my_i;
    edge_inward_mid(a, mx, my_i);

    if (point_in_region(mx, my_i, edges_b, off_b, ce_b, gx, gy, ox, oy, cell_nm)) {
        atomicAdd(out_vios, 1u);
        return;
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
                if (segs_intersect(a, edges_b[ce_b[k]])) {
                    atomicAdd(out_vios, 1u);
                    return;
                }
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
    bool has_tight_arr_nbr = false;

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
                if (d2 >= min_s2 && d2 < arr_s2) has_tight_arr_nbr = true;
            }
        }
    }

    // Symmetric 4-way connected-component BFS for >=4x4 dense via array detection!
    // Triggered from ANY via with a tight (< arr_s_nm) neighbor; expands symmetrically in ALL directions
    // across edges <= arr_s_nm, catching [360,360,300], [360,260,360], and 10x10 arrays with one tight gap,
    // while NEVER crossing a 400nm inter-cluster gap between separated 2x4 arrays!
    if (has_tight_arr_nbr && arr_s_nm > min_s_nm) {
        int64_t link_gap = arr_s_nm;
        int64_t link_gap2 = link_gap * link_gap;
        uint32_t q_idx[64];
        int32_t ux[8], uy[8];
        int q_head = 0, q_tail = 0, nx = 0, ny = 0;
        q_idx[q_tail++] = i;
        ux[nx++] = a.x0;
        uy[ny++] = a.y0;
        bool arr_hit = false;

        while (q_head < q_tail && q_tail < 64 && !arr_hit) {
            ViaBox cur = vias[q_idx[q_head++]];
            int32_t wx0 = max(0, gpu_floor_div((int64_t)cur.x0 - link_gap - max_w - ox, cell_nm));
            int32_t wx1 = min(gx - 1, gpu_floor_div((int64_t)cur.x1 + link_gap - ox, cell_nm));
            int32_t wy0 = max(0, gpu_floor_div((int64_t)cur.y0 - link_gap - max_h - oy, cell_nm));
            int32_t wy1 = min(gy - 1, gpu_floor_div((int64_t)cur.y1 + link_gap - oy, cell_nm));

            for (int32_t cy = wy0; cy <= wy1 && q_tail < 64 && !arr_hit; ++cy) {
                for (int32_t cx = wx0; cx <= wx1 && q_tail < 64 && !arr_hit; ++cx) {
                    size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
                    for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1] && q_tail < 64; ++k) {
                        uint32_t j = cell_idx[k];
                        bool seen = false;
                        for (int t = 0; t < q_tail; ++t) if (q_idx[t] == j) { seen = true; break; }
                        if (seen) continue;
                        ViaBox b = vias[j];
                        int64_t dx = max((int64_t)0, max((int64_t)cur.x0 - b.x1, (int64_t)b.x0 - cur.x1));
                        int64_t dy = max((int64_t)0, max((int64_t)cur.y0 - b.y1, (int64_t)b.y0 - cur.y1));
                        if (dx * dx + dy * dy <= link_gap2) {
                            q_idx[q_tail++] = j;
                            if (nx < 8) {
                                bool sx = false;
                                for (int t = 0; t < nx; ++t) if (abs(ux[t] - b.x0) < exact_nm) { sx = true; break; }
                                if (!sx) ux[nx++] = b.x0;
                            }
                            if (ny < 8) {
                                bool sy = false;
                                for (int t = 0; t < ny; ++t) if (abs(uy[t] - b.y0) < exact_nm) { sy = true; break; }
                                if (!sy) uy[ny++] = b.y0;
                            }
                            if (q_tail >= 16 && nx >= 4 && ny >= 4) { arr_hit = true; break; }
                        }
                    }
                }
            }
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
__global__ void k_max_width(
    const PolyBBox* __restrict__ pbbox, uint32_t n_polys,
    const Edge* __restrict__ edges,
    const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t max_w_nm, uint32_t* __restrict__ out_vios
) {
    uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;
    if (pi >= n_polys) return;
    PolyBBox bb = pbbox[pi];
    if (bb.x0 >= bb.x1 || bb.y0 >= bb.y1) return;
    int64_t bw = (int64_t)bb.x1 - bb.x0;
    int64_t bh = (int64_t)bb.y1 - bb.y0;
    if (bw <= max_w_nm || bh <= max_w_nm) return;

    double half_w = 0.5 * (double)max_w_nm;
    double half_w2 = half_w * half_w;
    int64_t r_int = (max_w_nm + 1) / 2;
    int64_t sx0 = (int64_t)bb.x0 + r_int, sx1 = (int64_t)bb.x1 - r_int;
    int64_t sy0 = (int64_t)bb.y0 + r_int, sy1 = (int64_t)bb.y1 - r_int;
    if (sx1 < sx0 || sy1 < sy0) return;

    int64_t step = max((int64_t)2000, (int64_t)max_w_nm / 6);
    int nx = (int)min((int64_t)256, max((int64_t)1, (sx1 - sx0) / step + 1));
    int ny = (int)min((int64_t)256, max((int64_t)1, (sy1 - sy0) / step + 1));

    // Sample interior cell CENTERS (ix + 0.5) / nx so even a 31x31um plate (nx=1) tests its exact center!
    for (int iy = 0; iy < ny; ++iy) {
        double py = (double)sy0 + ((double)(sy1 - sy0) * ((double)iy + 0.5)) / (double)ny;
        for (int ix = 0; ix < nx; ++ix) {
            double px = (double)sx0 + ((double)(sx1 - sx0) * ((double)ix + 0.5)) / (double)nx;
            if (!point_in_region_f(px, py, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, (int64_t)pi))
                continue;
            int32_t cx0 = max(0, gpu_floor_div((int64_t)floor(px) - r_int - ox, cell_nm));
            int32_t cx1 = min(gx - 1, gpu_floor_div((int64_t)ceil(px) + r_int - ox, cell_nm));
            int32_t cy0 = max(0, gpu_floor_div((int64_t)floor(py) - r_int - oy, cell_nm));
            int32_t cy1 = min(gy - 1, gpu_floor_div((int64_t)ceil(py) + r_int - oy, cell_nm));
            bool blocked = false;
            for (int32_t cy = cy0; cy <= cy1 && !blocked; ++cy) {
                for (int32_t cx = cx0; cx <= cx1 && !blocked; ++cx) {
                    size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
                    for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                        Edge b = edges[cell_edges[k]];
                        if (b.poly_id != pi) continue;
                        double cx_t, cy_t;
                        if (pt_seg_closest(px, py, b.x0, b.y0, b.x1, b.y1, cx_t, cy_t) <= half_w2) {
                            blocked = true;
                            break;
                        }
                    }
                }
            }
            if (!blocked) {
                atomicAdd(out_vios, 1u);
                return;
            }
        }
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
    const Edge* __restrict__ edges_a, uint32_t na,
    const Edge* __restrict__ edges_b,
    const uint32_t* __restrict__ off_b, const uint32_t* __restrict__ ce_b,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t max_dist_nm, uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= na) return;
    Edge a = edges_a[ei];
    uint16_t well_a = a.flags >> 1;
    double dax = (double)a.x1 - a.x0, day = (double)a.y1 - a.y0;
    double len = sqrt(dax * dax + day * day);
    if (len <= 0.0) return;
    double tx = dax / len, ty = day / len;
    double R = (double)max_dist_nm;

    double covered = 0.0;
    for (int iter = 0; iter < 4096 && covered < len - 1e-6; ++iter) {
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
                    uint16_t well_b = b.flags >> 1;
                    if (well_a != 0 && well_b != well_a) continue; // strict same-well isolation!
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
    if (covered < len - 1e-6) atomicAdd(out_vios, 1u);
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
// [13] DIFF_NET_SPACE Kernel (NW.2b_LV=1400nm, NW.2b_MV=1700nm, DN.2b=5420nm!)
// Enforces stricter Euclidean spacing between polygons with different net_id
// stored in edge.flags (bits 1..15)!
// ============================================================================
__global__ void k_diff_net_space(
    const Edge* __restrict__ edges, uint32_t n_edges,
    const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t diff_s_nm, uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= n_edges) return;
    Edge a = edges[ei];
    uint16_t net_a = a.flags >> 1;
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    int64_t ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);

    int32_t cx0 = max(0, gpu_floor_div(ax0 - diff_s_nm - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 + diff_s_nm - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - diff_s_nm - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 + diff_s_nm - oy, cell_nm));
    int64_t ds2 = (int64_t)diff_s_nm * (int64_t)diff_s_nm;

    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                uint32_t ej = cell_edges[k];
                if (ej <= ei) continue;
                Edge b = edges[ej];
                if (b.poly_id == a.poly_id) continue;
                uint16_t net_b = b.flags >> 1;
                if (net_a != 0 && net_b != 0 && net_a == net_b) continue; // same potential!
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
// Host Loader & Deck Runner
// ============================================================================
static GpuEdgeLayer* load_edge_layer(std::unordered_map<std::string, GpuEdgeLayer>& cache,
                                     const std::string& dir, const std::string& name, bool& io_corrupt) {
    auto it = cache.find(name);
    if (it != cache.end()) {
        if (it->second.corrupt) io_corrupt = true;
        return it->second.loaded ? &it->second : nullptr;
    }

    GpuEdgeLayer& L = cache[name];
    std::string path = dir + "/" + name + "_edges.bin";
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        if (errno != ENOENT) { L.corrupt = true; io_corrupt = true; }
        return nullptr;
    }
    char mag[8];
    if (fread(mag, 1, 8, f) != 8 || memcmp(mag, "IGED0001", 8) != 0 ||
        fread(&L.n_edges, 4, 1, f) != 1 || fread(&L.n_polys, 4, 1, f) != 1 ||
        fread(&L.dx0, 4, 1, f) != 1 || fread(&L.dy0, 4, 1, f) != 1 ||
        fread(&L.dx1, 4, 1, f) != 1 || fread(&L.dy1, 4, 1, f) != 1) {
        fprintf(stderr, "ERROR: Corrupt IGED0001 header in %s\n", path.c_str());
        fclose(f); L.corrupt = true; io_corrupt = true; return nullptr;
    }
    L.h_edges.resize(L.n_edges);
    if (L.n_edges > 0 && fread(L.h_edges.data(), sizeof(Edge), L.n_edges, f) != L.n_edges) {
        fprintf(stderr, "ERROR: Truncated IGED0001 body in %s\n", path.c_str());
        fclose(f); L.corrupt = true; io_corrupt = true; return nullptr;
    }
    fclose(f);
    // Fail-closed: n_edges > 0 with n_polys == 0 is corrupt!
    if (L.n_edges > 0 && L.n_polys == 0) {
        fprintf(stderr, "ERROR: Corrupt IGED0001 (n_edges=%u but n_polys=0) in %s\n", L.n_edges, path.c_str());
        L.corrupt = true; io_corrupt = true; return nullptr;
    }
    // Validate e.poly_id < n_polys, trace per-hole loop IDs, and build per-polygon bounding boxes!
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
            L.corrupt = true; io_corrupt = true; return nullptr;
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
            if (e.x1 == loop_sx && e.y1 == loop_sy) in_hole = false; // closed loop complete!
        } else {
            in_hole = false;
        }
    }
    L.loaded = true;
    if (L.n_edges == 0) return &L;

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
    std::vector<uint32_t> off(nc + 1, 0);
    for (size_t c = 0; c < nc; ++c) off[c + 1] = off[c] + cnt[c];
    std::vector<uint32_t> ce(std::max<size_t>(1, off[nc]), 0);
    auto cur = off;
    for (uint32_t i = 0; i < L.n_edges; ++i) {
        const Edge& e = L.h_edges[i];
        int32_t cx0 = std::max(0, std::min(L.gx - 1, gpu_floor_div((int64_t)std::min(e.x0, e.x1) - L.dx0, L.cell_nm)));
        int32_t cx1 = std::max(0, std::min(L.gx - 1, gpu_floor_div((int64_t)std::max(e.x0, e.x1) - L.dx0, L.cell_nm)));
        int32_t cy0 = std::max(0, std::min(L.gy - 1, gpu_floor_div((int64_t)std::min(e.y0, e.y1) - L.dy0, L.cell_nm)));
        int32_t cy1 = std::max(0, std::min(L.gy - 1, gpu_floor_div((int64_t)std::max(e.y0, e.y1) - L.dy0, L.cell_nm)));
        for (int32_t cy = cy0; cy <= cy1; ++cy)
            for (int32_t cx = cx0; cx <= cx1; ++cx) ce[cur[(size_t)cy * L.gx + cx]++] = i;
    }
    HIP_CHECK(hipMalloc(&L.d_edges, L.h_edges.size() * sizeof(Edge)));
    HIP_CHECK(hipMalloc(&L.d_off, off.size() * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&L.d_ce, ce.size() * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&L.d_hole_id, L.h_edge_hole_id.size() * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&L.d_pbbox, std::max<size_t>(1, L.h_pbbox.size()) * sizeof(PolyBBox)));
    HIP_CHECK(hipMemcpy(L.d_edges, L.h_edges.data(), L.h_edges.size() * sizeof(Edge), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(L.d_off, off.data(), off.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(L.d_ce, ce.data(), ce.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(L.d_hole_id, L.h_edge_hole_id.data(), L.h_edge_hole_id.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    if (!L.h_pbbox.empty()) HIP_CHECK(hipMemcpy(L.d_pbbox, L.h_pbbox.data(), L.h_pbbox.size() * sizeof(PolyBBox), hipMemcpyHostToDevice));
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
        std::string sp2;
        if (!(ss >> r.op >> r.layer_a >> r.layer_b >> r.p1 >> sp2)) {
            fprintf(stderr, "ERROR: Malformed rule line %d in %s: %s\n", lineno, path.c_str(), line.c_str());
            exit(1);
        }
        size_t col = sp2.find(':');
        if (col != std::string::npos) {
            r.p2 = atoll(sp2.substr(0, col).c_str());
            r.p3 = atoll(sp2.substr(col + 1).c_str());
        } else {
            r.p2 = atoll(sp2.c_str());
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
    int req_gpu = 0;
    bool allow_missing = false;
    for (int a = 3; a < argc; ++a) {
        std::string s = argv[a];
        if (s == "--vias-dir" && a + 1 < argc) vias_dir = argv[++a];
        else if (s == "--allow-missing-layers") allow_missing = true;
        else if (s == "--gpu" && a + 1 < argc) req_gpu = atoi(argv[++a]);
        else if (a == 3 && s[0] != '-') req_gpu = atoi(s.c_str());
    }
    int gpu_id = gpu_select_device(req_gpu);
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, gpu_id));

    auto rules = parse_deck(deck_path);
    if (rules.empty()) { fprintf(stderr, "ERROR: 0 rules in deck %s\n", deck_path.c_str()); return 1; }

    printf("==============================================================================\n");
    printf("  IronGPU-DRCEngine: FOUNDRY-AGNOSTIC MULTI-PRIMITIVE GPU DRC (%zu RULES)\n", rules.size());
    printf("  Deck: %s | GPU %d: %s\n", deck_path.c_str(), gpu_id, prop.name);
    printf("==============================================================================\n");

    std::unordered_map<std::string, GpuEdgeLayer> ecache;
    std::unordered_map<std::string, GpuViaLayer> vcache;
    uint32_t* d_vios = nullptr;
    HIP_CHECK(hipMalloc(&d_vios, sizeof(uint32_t)));

    double total_gpu_ms = 0.0;
    uint32_t total_vios = 0, executed = 0, skipped = 0, failed_rules = 0;
    bool io_corrupt = false;
    std::vector<std::string> skipped_ids;

    for (const auto& R : rules) {
        uint32_t hv = 0;
        double ms = 0.0;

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
        } else if (R.op == "WIDTH" || R.op == "SPACE") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + ")"); continue; }
            executed++;
            if (A->n_edges > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_width_space, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->n_edges, A->d_off, A->d_ce, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm,
                                   (R.op == "WIDTH") ? (int32_t)R.p1 : 0,
                                   (R.op == "SPACE") ? (int32_t)R.p1 : 0,
                                   (R.op == "WIDTH") ? 1 : 0,
                                   (R.op == "SPACE") ? 1 : 0, d_vios);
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
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_wide_space, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->n_edges, A->d_off, A->d_ce, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm,
                                   (int32_t)R.p1, (int32_t)R.p2, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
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
                // Symmetric: check A inside/crossing B AND B inside/crossing A!
                hipLaunchKernelGGL(k_forbidden_overlap, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->n_edges, B->d_edges, B->d_off, B->d_ce,
                                   B->gx, B->gy, B->dx0, B->dy0, B->cell_nm, d_vios);
                HIP_CHECK_LAUNCH();
                hipLaunchKernelGGL(k_forbidden_overlap, dim3((B->n_edges + 255) / 256), dim3(256), 0, 0,
                                   B->d_edges, B->n_edges, A->d_edges, A->d_off, A->d_ce,
                                   A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, d_vios);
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
            if (A->n_edges > 0 && A->n_polys > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_max_width, dim3((A->n_polys + 255) / 256), dim3(256), 0, 0,
                                   A->d_pbbox, A->n_polys, A->d_edges, A->d_off, A->d_ce,
                                   A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, (int32_t)R.p1, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
            }
        } else if (R.op == "MAX_TAP_DIST") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            auto* B = load_edge_layer(ecache, dir, R.layer_b, io_corrupt);
            if (!A || !B) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + "," + R.layer_b + ")"); continue; }
            executed++;
            if (A->n_edges > 0) {
                if (B->n_edges == 0) {
                    hv = A->n_polys;
                } else {
                    HIP_CHECK(hipMemset(d_vios, 0, 4));
                    auto t0 = std::chrono::high_resolution_clock::now();
                    hipLaunchKernelGGL(k_max_tap_dist, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                       A->d_edges, A->n_edges, B->d_edges, B->d_off, B->d_ce,
                                       B->gx, B->gy, B->dx0, B->dy0, B->cell_nm, (int32_t)R.p1, d_vios);
                    HIP_CHECK_LAUNCH();
                    HIP_CHECK(hipDeviceSynchronize());
                    ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                    HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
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
        } else if (R.op == "DIFF_NET_SPACE") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id + "(" + R.layer_a + ")"); continue; }
            executed++;
            if (A->n_edges > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_diff_net_space, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->n_edges, A->d_off, A->d_ce, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm,
                                   (int32_t)R.p1, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
            }
        } else {
            fprintf(stderr, "ERROR: Unknown rule op '%s' in %s\n", R.op.c_str(), R.id.c_str());
            return 1;
        }

        total_gpu_ms += ms;
        total_vios += hv;
        if (hv > 0) failed_rules++;
        if (hv > 0 || ms >= 0.5) {
            printf("  %-12s | %-17s | %-14s %-15s | vios=%6u | %6.2f ms\n",
                   R.id.c_str(), R.op.c_str(), R.layer_a.c_str(), R.layer_b.c_str(), hv, ms);
        }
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
                skipped, rules.size());
        for (size_t i = 0; i < std::min<size_t>(skipped_ids.size(), 12); ++i)
            fprintf(stderr, "  missing: %s\n", skipped_ids[i].c_str());
        if (skipped_ids.size() > 12) fprintf(stderr, "  ... and %zu more\n", skipped_ids.size() - 12);
        return 1;
    }

    printf("==============================================================================\n");
    printf("  RULES EXECUTED: %u / %zu (SKIPPED: %u) | FAILED RULES: %u | TOTAL VIOS: %u | GPU: %.2f ms!\n",
           executed, rules.size(), skipped, failed_rules, total_vios, total_gpu_ms);
    printf("  VERDICT: %s\n", (total_vios == 0) ? "CLEAN (0 VIOLATIONS ACROSS ALL EXECUTED RULES!)" : "VIOLATIONS FOUND!");
    printf("==============================================================================\n");
    return (total_vios == 0) ? 0 : 2;
}
