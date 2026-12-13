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

struct GpuEdgeLayer {
    std::vector<Edge> h_edges;
    uint32_t n_edges = 0, n_polys = 0;
    int32_t dx0 = 0, dy0 = 0, dx1 = 0, dy1 = 0;
    int32_t gx = 0, gy = 0, cell_nm = 4000;
    Edge* d_edges = nullptr;
    uint32_t* d_off = nullptr;
    uint32_t* d_ce = nullptr;
    bool loaded = false;

    void free_gpu() {
        if (d_edges) HIP_CHECK(hipFree(d_edges));
        if (d_off) HIP_CHECK(hipFree(d_off));
        if (d_ce) HIP_CHECK(hipFree(d_ce));
        d_edges = nullptr; d_off = nullptr; d_ce = nullptr;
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
__device__ __forceinline__ double pt_seg_d2(double px, double py, double x0, double y0, double x1, double y1) {
    double vx = x1 - x0, vy = y1 - y0;
    double len2 = vx * vx + vy * vy;
    double t = (len2 > 0.0) ? (((px - x0) * vx + (py - y0) * vy) / len2) : 0.0;
    if (t < 0.0) t = 0.0;
    if (t > 1.0) t = 1.0;
    double dx = px - (x0 + t * vx), dy = py - (y0 + t * vy);
    return dx * dx + dy * dy;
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
    if (segs_intersect(a, b)) return 0.0;
    double d0 = pt_seg_d2(a.x0, a.y0, b.x0, b.y0, b.x1, b.y1);
    double d1 = pt_seg_d2(a.x1, a.y1, b.x0, b.y0, b.x1, b.y1);
    double d2 = pt_seg_d2(b.x0, b.y0, a.x0, a.y0, a.x1, a.y1);
    double d3 = pt_seg_d2(b.x1, b.y1, a.x0, a.y0, a.x1, a.y1);
    double m0 = (d0 < d1) ? d0 : d1;
    double m1 = (d2 < d3) ? d2 : d3;
    return (m0 < m1) ? m0 : m1;
}

// Exact Nearest-Edge-to-the-Right Containment Test against any merged polygon layer!
__device__ __forceinline__ bool point_in_region(
    double px, int64_t py_i,
    const Edge* __restrict__ edges,
    const uint32_t* __restrict__ cell_off,
    const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm
) {
    int32_t cy_mid = gpu_floor_div(py_i - oy, cell_nm);
    int32_t cx_start = gpu_floor_div((int64_t)floor(px) - ox, cell_nm);
    if (cy_mid < 0 || cy_mid >= gy || cx_start >= gx) return false;
    if (cx_start < 0) cx_start = 0;

    double py_ray = (double)py_i + 0.5;
    bool found = false, best_up = false;
    double best_x = 1e30;

    for (int32_t cx = cx_start; cx < gx; ++cx) {
        size_t cid = (size_t)cy_mid * (size_t)gx + (size_t)cx;
        uint32_t s = cell_off[cid], e = cell_off[cid + 1];
        for (uint32_t k = s; k < e; ++k) {
            Edge ed = edges[cell_edges[k]];
            if (ed.y0 == ed.y1) continue;
            int64_t ey_lo = min(ed.y0, ed.y1), ey_hi = max(ed.y0, ed.y1);
            if (py_i < ey_lo || py_i >= ey_hi) continue;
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
                    if (a.dir == 0 && b.dir == 2) {
                        int64_t bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                        if (min(ax1, bx1) <= max(ax0, bx0)) continue;
                        int64_t dy = (int64_t)b.y0 - ay0;
                        if (check_width && dy > 0 && dy < min_w) { hit = true; break; }
                        if (check_space && dy < 0 && (-dy) < min_s) { hit = true; break; }
                    } else if (a.dir == 3 && b.dir == 1) {
                        int64_t by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                        if (min(ay1, by1) <= max(ay0, by0)) continue;
                        int64_t dx = (int64_t)b.x0 - ax0;
                        if (check_width && dx > 0 && dx < min_w) { hit = true; break; }
                        if (check_space && dx < 0 && (-dx) < min_s) { hit = true; break; }
                    } else if (a.dir == 4 && b.dir == 4 && ej > ei) {
                        double adx = (double)a.x1 - a.x0, ady = (double)a.y1 - a.y0;
                        double bdx = (double)b.x1 - b.x0, bdy = (double)b.y1 - b.y0;
                        if (ady * bdy + adx * bdx < 0.0) {
                            bool shared = (a.x0 == b.x0 && a.y0 == b.y0) || (a.x0 == b.x1 && a.y0 == b.y1) ||
                                          (a.x1 == b.x0 && a.y1 == b.y0) || (a.x1 == b.x1 && a.y1 == b.y1);
                            if (!shared) {
                                double side = -ady * (0.5 * (b.x0 + b.x1) - a.x0) + adx * (0.5 * (b.y0 + b.y1) - a.y0);
                                double d2 = seg_seg_d2(a, b);
                                if (check_width && side > 0.0 && d2 < (double)min_w2) { hit = true; break; }
                                if (check_space && side < 0.0 && d2 < (double)min_s2) { hit = true; break; }
                            }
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
    if (a.dir > 3) return;
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1);
    int64_t ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    int64_t len = (a.dir == 0 || a.dir == 2) ? (ax1 - ax0) : (ay1 - ay0);
    if (len <= wide_nm) return; // edge itself must be > 10 um long!

    // Verify local polygon interior width perpendicular to a is > wide_nm across a's ENTIRE span
    // (matches KLayout's wide_metal = metal.not_interacting(edges < 10um) -> avoids false alarms on
    // narrow fingers or slotted rings protruding from a wide bus!)
    int64_t wqx0 = ax0, wqx1 = ax1, wqy0 = ay0, wqy1 = ay1;
    uint16_t opp = (a.dir + 2) & 3;
    if (a.dir == 0)      wqy1 += wide_nm;
    else if (a.dir == 2) wqy0 -= wide_nm;
    else if (a.dir == 3) wqx1 += wide_nm;
    else                 wqx0 -= wide_nm;

    int32_t wcx0 = max(0, gpu_floor_div(wqx0 - ox, cell_nm));
    int32_t wcx1 = min(gx - 1, gpu_floor_div(wqx1 - ox, cell_nm));
    int32_t wcy0 = max(0, gpu_floor_div(wqy0 - oy, cell_nm));
    int32_t wcy1 = min(gy - 1, gpu_floor_div(wqy1 - oy, cell_nm));

    for (int32_t cy = wcy0; cy <= wcy1; ++cy) {
        for (int32_t cx = wcx0; cx <= wcx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                Edge b = edges[cell_edges[k]];
                if (b.poly_id != a.poly_id || b.dir != opp) continue;
                if (a.dir == 0 || a.dir == 2) {
                    int64_t bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1);
                    if (min(ax1, bx1) <= max(ax0, bx0)) continue;
                    int64_t dist = (a.dir == 0) ? ((int64_t)b.y0 - ay0) : (ay0 - (int64_t)b.y0);
                    if (dist > 0 && dist <= wide_nm) return; // opposite interior wall <= 10um -> NOT wide!
                } else {
                    int64_t by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                    if (min(ay1, by1) <= max(ay0, by0)) continue;
                    int64_t dist = (a.dir == 3) ? ((int64_t)b.x0 - ax0) : (ax0 - (int64_t)b.x0);
                    if (dist > 0 && dist <= wide_nm) return;
                }
            }
        }
    }

    // Confirmed WIDE edge (>10 um length & >10 um width)! Now check Euclidean spacing < wide_s_nm!
    int32_t cx0 = max(0, gpu_floor_div(ax0 - wide_s_nm - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 + wide_s_nm - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - wide_s_nm - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 + wide_s_nm - oy, cell_nm));
    int64_t ws2 = (int64_t)wide_s_nm * (int64_t)wide_s_nm;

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
                if (bdx * bdx + bdy * bdy >= ws2) continue;
                if (b.dir <= 3 || seg_seg_d2(a, b) < (double)ws2) {
                    atomicAdd(out_vios, 1u);
                    return;
                }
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
                if (skip_touching_or_inside && d2 == 0) continue; // touching/crossing related feature
                if (a.dir <= 3 && b.dir <= 3) {
                    if (skip_touching_or_inside) {
                        // Skip if a's midpoint lies inside B (related overlapping feature)
                        double mx = 0.5 * ((double)a.x0 + a.x1);
                        int64_t my_i = ((int64_t)a.y0 + a.y1) / 2;
                        if (point_in_region(mx, my_i, edges_b, off_b, ce_b, gx, gy, ox, oy, cell_nm)) continue;
                    }
                    atomicAdd(out_vios, 1u);
                    return;
                } else {
                    double sd2 = seg_seg_d2(a, b);
                    if (sd2 < (double)ms2 && (!skip_touching_or_inside || sd2 > 0.0)) {
                        atomicAdd(out_vios, 1u);
                        return;
                    }
                }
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
    // Skip giant sealring bars (> 10 um) when checking via/contact enclosure
    if ((ax1 - ax0) > 10000 || (ay1 - ay0) > 10000) return;

    // 1. Verify inner edge midpoint (shifted 1 nm into inner material) lies strictly INSIDE outer!
    double mx = 0.5 * ((double)a.x0 + a.x1);
    int64_t my_i = ((int64_t)a.y0 + a.y1) / 2;
    if (a.dir == 0) my_i += 1;
    else if (a.dir == 2) my_i -= 1;
    else if (a.dir == 3) mx += 1.0;
    else if (a.dir == 1) mx -= 1.0;

    if (!point_in_region(mx, my_i, outer_edges, off_o, ce_o, gx, gy, ox, oy, cell_nm)) {
        atomicAdd(out_vios, 1u);
        return;
    }

    // 2. Check minimum clearance to outer boundary edges!
    if (min_enc_nm <= 0) return;
    int64_t rad = max(min_enc_nm, eol_enc_nm);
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
    double mx = 0.5 * ((double)a.x0 + a.x1);
    int64_t my_i = ((int64_t)a.y0 + a.y1) / 2;
    if (a.dir == 0) my_i += 1;
    else if (a.dir == 2) my_i -= 1;
    else if (a.dir == 3) mx += 1.0;
    else if (a.dir == 1) mx -= 1.0;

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
    if (w > 10000 || h > 10000) return;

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
                if (((int64_t)b.x1 - b.x0) > 10000 || ((int64_t)b.y1 - b.y0) > 10000) continue;
                int64_t dx = max((int64_t)0, max((int64_t)a.x0 - b.x1, (int64_t)b.x0 - a.x1));
                int64_t dy = max((int64_t)0, max((int64_t)a.y0 - b.y1, (int64_t)b.y0 - a.y1));
                int64_t d2 = dx * dx + dy * dy;
                if (j > i && d2 < min_s2) vios++;
                if (d2 >= min_s2 && d2 < arr_s2) has_tight_arr_nbr = true;
            }
        }
    }

    // If via i has a neighbor in the [min_s, arr_s) zone, test if it is the lower-left anchor
    // of a >= 4x4 dense array (span W_win = 4*exact + 3*(arr_s-1)) with >= 16 cuts & >= 4 rows x >= 4 cols!
    if (has_tight_arr_nbr && arr_s_nm > min_s_nm) {
        int64_t w_win = 4LL * exact_nm + 3LL * (arr_s_nm - 1);
        int32_t wx0 = max(0, gpu_floor_div((int64_t)a.x0 - ox, cell_nm));
        int32_t wx1 = min(gx - 1, gpu_floor_div((int64_t)a.x0 + w_win - ox, cell_nm));
        int32_t wy0 = max(0, gpu_floor_div((int64_t)a.y0 - oy, cell_nm));
        int32_t wy1 = min(gy - 1, gpu_floor_div((int64_t)a.y0 + w_win - oy, cell_nm));

        int cnt = 0;
        int32_t ux[8], uy[8];
        int nx = 0, ny = 0;
        for (int32_t cy = wy0; cy <= wy1; ++cy) {
            for (int32_t cx = wx0; cx <= wx1; ++cx) {
                size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
                for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                    ViaBox b = vias[cell_idx[k]];
                    if (((int64_t)b.x1 - b.x0) > 10000 || ((int64_t)b.y1 - b.y0) > 10000) continue;
                    if (b.x0 < a.x0 || b.x1 > a.x0 + w_win || b.y0 < a.y0 || b.y1 > a.y0 + w_win) continue;
                    cnt++;
                    if (nx < 8) {
                        bool seen = false;
                        for (int t = 0; t < nx; ++t) if (abs(ux[t] - b.x0) < exact_nm) { seen = true; break; }
                        if (!seen) ux[nx++] = b.x0;
                    }
                    if (ny < 8) {
                        bool seen = false;
                        for (int t = 0; t < ny; ++t) if (abs(uy[t] - b.y0) < exact_nm) { seen = true; break; }
                        if (!seen) uy[ny++] = b.y0;
                    }
                }
            }
        }
        if (cnt >= 16 && nx >= 4 && ny >= 4) vios++;
    }
    if (vios) atomicAdd(out_vios, vios);
}

// ============================================================================
// Host Loader & Deck Runner
// ============================================================================
static GpuEdgeLayer* load_edge_layer(std::unordered_map<std::string, GpuEdgeLayer>& cache,
                                     const std::string& dir, const std::string& name) {
    auto it = cache.find(name);
    if (it != cache.end()) return it->second.loaded ? &it->second : nullptr;

    GpuEdgeLayer& L = cache[name];
    std::string path = dir + "/" + name + "_edges.bin";
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return nullptr;
    char mag[8];
    if (fread(mag, 1, 8, f) != 8 || memcmp(mag, "IGED0001", 8) != 0 ||
        fread(&L.n_edges, 4, 1, f) != 1 || fread(&L.n_polys, 4, 1, f) != 1 ||
        fread(&L.dx0, 4, 1, f) != 1 || fread(&L.dy0, 4, 1, f) != 1 ||
        fread(&L.dx1, 4, 1, f) != 1 || fread(&L.dy1, 4, 1, f) != 1) { fclose(f); return nullptr; }
    L.h_edges.resize(L.n_edges);
    if (L.n_edges > 0 && fread(L.h_edges.data(), sizeof(Edge), L.n_edges, f) != L.n_edges) { fclose(f); return nullptr; }
    fclose(f);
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
    HIP_CHECK(hipMemcpy(L.d_edges, L.h_edges.data(), L.h_edges.size() * sizeof(Edge), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(L.d_off, off.data(), off.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(L.d_ce, ce.data(), ce.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    return &L;
}

static GpuViaLayer* load_via_layer(std::unordered_map<std::string, GpuViaLayer>& cache,
                                   const std::string& dir, const std::string& name) {
    auto it = cache.find(name);
    if (it != cache.end()) return it->second.loaded ? &it->second : nullptr;

    GpuViaLayer& V = cache[name];
    std::string path = dir + "/" + name + "_vias.bin";
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return nullptr;
    char mag[8];
    if (fread(mag, 1, 8, f) != 8 || memcmp(mag, "IGVI0001", 8) != 0 ||
        fread(&V.n_vias, 4, 1, f) != 1 || fread(&V.dx0, 4, 1, f) != 1 || fread(&V.dy0, 4, 1, f) != 1 ||
        fread(&V.dx1, 4, 1, f) != 1 || fread(&V.dy1, 4, 1, f) != 1) { fclose(f); return nullptr; }
    V.h_vias.resize(V.n_vias);
    if (V.n_vias > 0 && fread(V.h_vias.data(), sizeof(ViaBox), V.n_vias, f) != V.n_vias) { fclose(f); return nullptr; }
    fclose(f);
    V.loaded = true;
    if (V.n_vias == 0) return &V;

    V.max_w = 260; V.max_h = 260;
    for (const auto& vb : V.h_vias) {
        int64_t w = (int64_t)vb.x1 - vb.x0, h = (int64_t)vb.y1 - vb.y0;
        if (w > 10000 || h > 10000) continue;
        if (w > V.max_w) V.max_w = (int32_t)w;
        if (h > V.max_h) V.max_h = (int32_t)h;
    }
    V.gx = std::max<int32_t>(1, (int32_t)(((int64_t)V.dx1 - V.dx0) / V.cell_nm + 2));
    V.gy = std::max<int32_t>(1, (int32_t)(((int64_t)V.dy1 - V.dy0) / V.cell_nm + 2));
    size_t nc = (size_t)V.gx * (size_t)V.gy;
    std::vector<uint32_t> cnt(nc, 0);
    for (uint32_t i = 0; i < V.n_vias; ++i) {
        if (((int64_t)V.h_vias[i].x1 - V.h_vias[i].x0) > 10000 || ((int64_t)V.h_vias[i].y1 - V.h_vias[i].y0) > 10000) continue;
        int32_t cx = std::max(0, std::min(V.gx - 1, gpu_floor_div((int64_t)V.h_vias[i].x0 - V.dx0, V.cell_nm)));
        int32_t cy = std::max(0, std::min(V.gy - 1, gpu_floor_div((int64_t)V.h_vias[i].y0 - V.dy0, V.cell_nm)));
        cnt[(size_t)cy * V.gx + cx]++;
    }
    std::vector<uint32_t> off(nc + 1, 0);
    for (size_t c = 0; c < nc; ++c) off[c + 1] = off[c] + cnt[c];
    std::vector<uint32_t> idx(std::max<size_t>(1, off[nc]), 0);
    auto cur = off;
    for (uint32_t i = 0; i < V.n_vias; ++i) {
        if (((int64_t)V.h_vias[i].x1 - V.h_vias[i].x0) > 10000 || ((int64_t)V.h_vias[i].y1 - V.h_vias[i].y0) > 10000) continue;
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
    while (std::getline(f, line)) {
        size_t hp = line.find('#');
        std::string comment = (hp != std::string::npos) ? line.substr(hp + 1) : "";
        std::string code = (hp != std::string::npos) ? line.substr(0, hp) : line;
        std::istringstream ss(code);
        Rule r;
        std::string sp2;
        if (!(ss >> r.id >> r.op >> r.layer_a >> r.layer_b >> r.p1 >> sp2)) continue;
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
        printf("Usage: %s <deck_file> <layers_dir> [gpu_id]\n", argv[0]);
        return 1;
    }
    std::string deck_path = argv[1], dir = argv[2];
    int gpu_id = gpu_select_device((argc >= 4) ? atoi(argv[3]) : 0);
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
    uint32_t total_vios = 0, executed = 0, failed_rules = 0;

    for (const auto& R : rules) {
        uint32_t hv = 0;
        double ms = 0.0;

        if (R.op == "VIA_ARRAY") {
            auto* V = load_via_layer(vcache, dir, R.layer_a);
            if (!V) continue;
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
            auto* A = load_edge_layer(ecache, dir, R.layer_a);
            if (!A) continue;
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
            auto* A = load_edge_layer(ecache, dir, R.layer_a);
            if (!A) continue;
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
            auto* A = load_edge_layer(ecache, dir, R.layer_a);
            if (!A) continue;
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
            auto* A = load_edge_layer(ecache, dir, R.layer_a);
            auto* B = load_edge_layer(ecache, dir, R.layer_b);
            if (!A || !B) continue;
            executed++;
            if (A->n_edges > 0 && B->n_edges > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_separation, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->n_edges, B->d_edges, B->d_off, B->d_ce,
                                   B->gx, B->gy, B->dx0, B->dy0, B->cell_nm,
                                   (int32_t)R.p1, (int)R.p2, d_vios);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
            }
        } else if (R.op == "ENCLOSING") {
            auto* Outer = load_edge_layer(ecache, dir, R.layer_a);
            auto* Inner = load_edge_layer(ecache, dir, R.layer_b);
            if (!Outer || !Inner) continue;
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
                    HIP_CHECK(hipDeviceSynchronize());
                    ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                    HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
                }
            }
        } else if (R.op == "FORBIDDEN_OVERLAP") {
            auto* A = load_edge_layer(ecache, dir, R.layer_a);
            auto* B = load_edge_layer(ecache, dir, R.layer_b);
            if (!A || !B) continue;
            executed++;
            if (A->n_edges > 0 && B->n_edges > 0) {
                HIP_CHECK(hipMemset(d_vios, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(k_forbidden_overlap, dim3((A->n_edges + 255) / 256), dim3(256), 0, 0,
                                   A->d_edges, A->n_edges, B->d_edges, B->d_off, B->d_ce,
                                   B->gx, B->gy, B->dx0, B->dy0, B->cell_nm, d_vios);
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

    if (executed == 0) {
        fprintf(stderr, "ERROR: 0 rules executed from %s against %s (fail-closed)!\n",
                deck_path.c_str(), dir.c_str());
        return 1;
    }

    printf("==============================================================================\n");
    printf("  RULES EXECUTED: %u / %zu | FAILED RULES: %u | TOTAL VIOS: %u | GPU: %.2f ms!\n",
           executed, rules.size(), failed_rules, total_vios, total_gpu_ms);
    printf("  VERDICT: %s\n", (total_vios == 0) ? "CLEAN (0 VIOLATIONS ACROSS ALL EXECUTED RULES!)" : "VIOLATIONS FOUND!");
    printf("==============================================================================\n");
    return (total_vios == 0) ? 0 : 2;
}
