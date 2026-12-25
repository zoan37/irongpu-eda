// ============================================================================
// IronGPU-Density v2: Exact Green's-Theorem / Scanline-Integration 2D GPU
// Foundry CMP Density Engine (Unified AMD ROCm/HIP & NVIDIA CUDA!)
//
// Reads exact merged polygon boundary edges (IGED0001 from extract_gds_edges.py)
// and computes ZERO-OVERLAP, ZERO-ALIASING exact fractional area in every
// 1 um x 1 um pixel on the die via Green's Theorem scanline integration:
//   - Handles horizontal AND diagonal/45-deg edges via exact per-pixel
//     trapezoid splitting (zero scanline leakage on diamonds or chamfers!)
//   - Block-reduced exact analytical Shoelace global area (no atomic bottleneck)
//   - Enforces BOTH global AND 400x400 um sliding-window bounds (including
//     far-edge aligned windows covering the right/top die margins!)
//   - Safely handles small synthetic dies (< 400 um) and fails closed on empty dirs.
// ============================================================================
#include "gpu_compat.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>

struct Edge {
    int32_t x0, y0, x1, y1; // nm
    uint32_t poly_id;
    uint16_t dir;   // 0=bot(+X), 1=right(+Y), 2=top(-X), 3=left(-Y), 4=diag
    uint16_t flags;
};

struct DensitySpec {
    const char* name;
    int min_global_pct_i;
    int max_global_pct_i;
    float min_win_pct;
    float max_win_pct;
};

// Official GF180MCU (gf180mcuD) density.rb rules:
//   DCF.1a:          No >= 20x20 um unfilled COMP (+ dummy COMP) gap outside keepout
//   DCF.1b / DCF.1d: COMP (+ dummy COMP) global 25%..70%
//   PL.8:            Poly2 (+ dummy Poly2) global >= 14%
//   M1.4..M5.4, MT.3: Metal1..Metal5 (+ dummy Metal) global >= 30%
static const int NUM_DENS_GF180 = 7;
static const DensitySpec GF180_DENS[NUM_DENS_GF180] = {
    {"COMP",   25, 70,  0.0f, 95.0f},
    {"Poly2",  14, 80,  0.0f, 95.0f},
    {"Metal1", 30, 85,  5.0f, 95.0f},
    {"Metal2", 30, 85,  5.0f, 95.0f},
    {"Metal3", 30, 85,  5.0f, 95.0f},
    {"Metal4", 30, 85,  5.0f, 95.0f},
    {"Metal5", 30, 85,  5.0f, 95.0f},
};

// Official SkyWater SKY130B CMP density rules (cf. sky130B_mr.drc / foundry spec:
//   li1: 35..60%, met1..met5: 35..70% after foundry fill; diff/poly reported for coverage):
static const int NUM_DENS_SKY130 = 8;
static const DensitySpec SKY130_DENS[NUM_DENS_SKY130] = {
    {"diff",   10, 75,  0.0f, 95.0f},
    {"poly",   10, 80,  0.0f, 95.0f},
    {"li1",    35, 60,  0.0f, 95.0f},
    {"met1",   35, 70,  5.0f, 95.0f},
    {"met2",   35, 70,  5.0f, 95.0f},
    {"met3",   35, 70,  5.0f, 95.0f},
    {"met4",   35, 70,  5.0f, 95.0f},
    {"met5",   35, 70,  5.0f, 95.0f},
};

// Exact GPU DCF.1a check: detects ANY 20x20 um square strictly inside DCF1a_unfilled
// (matches official density.rb: (extent - (comp + comp_dummy) - dcf1a_l1).sized(-10.um).sized(10.um)!)
struct PolyBBox { int32_t x0, y0, x1, y1; };

__device__ __forceinline__ bool dcf1a_pt_in_poly(
    double px, double py, uint32_t pi,
    const Edge* __restrict__ edges,
    const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm
) {
    double py_ray = py + 1.13e-3;
    int32_t cy_mid = gpu_floor_div((int64_t)floor(py_ray) - oy, cell_nm);
    int32_t cx_start = gpu_floor_div((int64_t)floor(px) - ox, cell_nm);
    if (cy_mid < 0 || cy_mid >= gy || cx_start >= gx) return false;
    if (cx_start < 0) cx_start = 0;
    bool found = false, best_up = false;
    double best_x = 1e30;
    for (int32_t cx = cx_start; cx < gx; ++cx) {
        size_t cid = (size_t)cy_mid * (size_t)gx + (size_t)cx;
        for (uint32_t k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
            Edge ed = edges[cell_edges[k]];
            if (ed.poly_id != pi || ed.y0 == ed.y1) continue;
            double ey_lo = (double)min(ed.y0, ed.y1), ey_hi = (double)max(ed.y0, ed.y1);
            if (py_ray < ey_lo || py_ray >= ey_hi) continue;
            double x_hit = (ed.x0 == ed.x1) ? (double)ed.x0
                : ((double)ed.x0 + (py_ray - (double)ed.y0) * ((double)ed.x1 - ed.x0) / ((double)ed.y1 - ed.y0));
            if (x_hit > px && x_hit < best_x) {
                best_x = x_hit; best_up = (ed.y1 > ed.y0); found = true;
            }
        }
        if (found && best_x <= (double)ox + (double)(cx + 1) * (double)cell_nm) break;
    }
    return (found && best_up);
}

__device__ __forceinline__ bool dcf1a_seg_hits_square(const Edge& e, double sx0, double sy0, double sx1, double sy1) {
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

__device__ inline bool dcf1a_check_witness(
    double px, double py, uint32_t pi,
    const Edge* __restrict__ edges,
    const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t gap_nm
) {
    // Strict > gap_nm test square (+0.25 nm half-width) so exact 20.000 um gaps NEVER false-fire!
    double half_w = 0.5 * (double)gap_nm + 0.25;
    int32_t ccx = gpu_floor_div((int64_t)floor(px) - ox, cell_nm);
    int32_t ccy = gpu_floor_div((int64_t)floor(py) - oy, cell_nm);
    if (ccx < 0 || ccx >= gx || ccy < 0 || ccy >= gy) return false;
    {
        size_t ccid = (size_t)ccy * (size_t)gx + (size_t)ccx;
        for (uint32_t k = cell_off[ccid]; k < cell_off[ccid + 1]; ++k) {
            Edge b = edges[cell_edges[k]];
            if (b.poly_id != pi) continue;
            if (dcf1a_seg_hits_square(b, px - half_w, py - half_w, px + half_w, py + half_w)) return false;
        }
    }
    if (!dcf1a_pt_in_poly(px, py, pi, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm)) return false;
    int64_t r_int = (gap_nm + 2) / 2 + 1;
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
                if (dcf1a_seg_hits_square(b, px - half_w, py - half_w, px + half_w, py + half_w)) return false;
            }
        }
    }
    return true;
}

// Pass 1 (O(E) threads): Exact vertex/edge-offset + exhaustive rectilinear (vert, horiz) pair L_inf probes!
__global__ void dcf1a_edge_witness_kernel(
    const Edge* __restrict__ edges, uint32_t n_edges,
    const PolyBBox* __restrict__ pbbox,
    const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t gap_nm, uint32_t* __restrict__ out_vios
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= n_edges) return;
    Edge e = edges[ei];
    PolyBBox bb = pbbox[e.poly_id];
    if ((int64_t)bb.x1 - bb.x0 <= gap_nm || (int64_t)bb.y1 - bb.y0 <= gap_nm) return;
    if (ei == 0 || edges[ei - 1].poly_id != e.poly_id) {
        double bcx = 0.5 * ((double)bb.x0 + (double)bb.x1), bcy = 0.5 * ((double)bb.y0 + (double)bb.y1);
        if (dcf1a_check_witness(bcx, bcy, e.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, gap_nm)) {
            atomicAdd(out_vios, 1u); return;
        }
    }
    double h = 0.5 * (double)gap_nm + 0.5;
    const double sgn[4][2] = {{1.0, 1.0}, {-1.0, 1.0}, {1.0, -1.0}, {-1.0, -1.0}};
    for (int k = 0; k < 4; ++k) {
        double px = (double)e.x0 + sgn[k][0] * h;
        double py = (double)e.y0 + sgn[k][1] * h;
        if (px > bb.x0 && px < bb.x1 && py > bb.y0 && py < bb.y1) {
            if (dcf1a_check_witness(px, py, e.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, gap_nm)) {
                atomicAdd(out_vios, 1u); return;
            }
        }
    }
    // Exhaustive rectilinear (vertical_edge, horizontal_edge) pair witnesses (exact 2-endpoint ray pre-filter!)
    if (e.x0 == e.x1) {
        double cx_cand = (e.y1 < e.y0) ? ((double)e.x0 + h) : ((double)e.x0 - h);
        if (cx_cand > bb.x0 && cx_cand < bb.x1) {
            int64_t ey0 = min(e.y0, e.y1), ey1 = max(e.y0, e.y1);
            double x_lo = fmin((double)e.x0, (double)e.x0 + ((e.y1 < e.y0) ? ((double)gap_nm + 0.5) : -((double)gap_nm + 0.5)));
            double x_hi = fmax((double)e.x0, (double)e.x0 + ((e.y1 < e.y0) ? ((double)gap_nm + 0.5) : -((double)gap_nm + 0.5)));
            bool can_bound = true;
            if (ey1 - ey0 <= gap_nm) {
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
                int32_t sy0 = max(0, gpu_floor_div(ey0 - (int64_t)gap_nm - 1 - oy, cell_nm));
                int32_t sy1 = min(gy - 1, gpu_floor_div(ey1 + (int64_t)gap_nm + 1 - oy, cell_nm));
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
                                if (dcf1a_check_witness(cx_cand, cy_cand, e.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, gap_nm)) {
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
        // CCW hull / CW hole inward normal is (-vy/len, vx/len)
        double nx = -vy / len, ny = vx / len;
        double mid_x = 0.5 * ((double)e.x0 + (double)e.x1), mid_y = 0.5 * ((double)e.y0 + (double)e.y1);
        double mx = mid_x + nx * h, my = mid_y + ny * h;
        if (mx > bb.x0 && mx < bb.x1 && my > bb.y0 && my < bb.y1) {
            if (dcf1a_check_witness(mx, my, e.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, gap_nm)) {
                atomicAdd(out_vios, 1u); return;
            }
        }
        // Exact L_inf diagonal corner-tangent witness for 45-deg chamfers & 45-deg diamonds!
        if (e.x0 != e.x1 && e.y0 != e.y1) {
            double dnx = (nx >= 0.0) ? h : -h, dny = (ny >= 0.0) ? h : -h;
            double dmx = mid_x + dnx, dmy = mid_y + dny;
            if (dmx > bb.x0 && dmx < bb.x1 && dmy > bb.y0 && dmy < bb.y1 &&
                dcf1a_check_witness(dmx, dmy, e.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, gap_nm)) {
                atomicAdd(out_vios, 1u); return;
            }
        }
    }
}

// Pass 2 (Uncapped 2D GPU grid at step=2500 nm across die): guarantees zero blind spots on open interiors!
__global__ void dcf1a_tile_grid_kernel(
    const Edge* __restrict__ edges,
    const uint32_t* __restrict__ cell_off, const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t nx_pts, int32_t ny_pts, int32_t step_nm, int32_t gap_nm,
    uint32_t* __restrict__ out_vios
) {
    int32_t ix = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t iy = (int32_t)(blockIdx.y * blockDim.y + threadIdx.y);
    if (ix >= nx_pts || iy >= ny_pts) return;
    if (atomicAdd(out_vios, 0u) > 0u) return;
    double px = (double)ox + ((double)ix + 0.5) * (double)step_nm;
    double py = (double)oy + ((double)iy + 0.5) * (double)step_nm;
    // Find which polygon (if any) contains (px, py) by scanning rightward from (cx, cy)
    double py_f = py + 1.13e-3;
    int32_t cy_mid = gpu_floor_div((int64_t)floor(py_f) - oy, cell_nm);
    int32_t cx_start = gpu_floor_div((int64_t)floor(px) - ox, cell_nm);
    if (cy_mid < 0 || cy_mid >= gy || cx_start >= gx) return;
    if (cx_start < 0) cx_start = 0;
    bool found = false, best_up = false;
    uint32_t hit_poly = 0;
    double best_dx = 1e30;
    for (int32_t cx = cx_start; cx < gx; ++cx) {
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
    if (dcf1a_check_witness(px, py, hit_poly, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, gap_nm)) {
        atomicAdd(out_vios, 1u);
    }
}

// Kernel 1: Exact Green's-Theorem edge rasterization (horizontal + diagonal trapezoids!)
// + block-reduced exact int64 analytical Shoelace 2*area in nm^2!
__global__ void greens_edges_kernel(
    const Edge* __restrict__ edges,
    uint32_t n_edges,
    int32_t dx0, int32_t dy0,
    int W, int H,
    float* __restrict__ pixel_frac, // [H * W]
    float* __restrict__ col_delta,  // [(H+1) * W]
    long long* __restrict__ block_area2
) {
    __shared__ long long s_area[256];
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    long long sh = 0LL;

    if (i < n_edges) {
        Edge e = edges[i];
        long long lx0 = (long long)e.x0 - (long long)dx0;
        long long ly0 = (long long)e.y0 - (long long)dy0;
        long long lx1 = (long long)e.x1 - (long long)dx0;
        long long ly1 = (long long)e.y1 - (long long)dy0;
        sh = lx0 * ly1 - lx1 * ly0; // exact 2*area in nm^2 (zero FP64 drift!)
        double ax0 = (double)lx0 * 1e-3;
        double ay0 = (double)ly0 * 1e-3;
        double ax1 = (double)lx1 * 1e-3;
        double ay1 = (double)ly1 * 1e-3;

        // Any edge with non-zero X-span contributes exact signed trapezoid area!
        if (e.x0 != e.x1) {
            float sgn = (e.x1 > e.x0) ? 1.0f : -1.0f;
            double sx0 = (e.x1 > e.x0) ? ax0 : ax1;
            double sy0 = (e.x1 > e.x0) ? ay0 : ay1;
            double sx1 = (e.x1 > e.x0) ? ax1 : ax0;
            double sy1 = (e.x1 > e.x0) ? ay1 : ay0;

            int ix0 = max(0, (int)floor(sx0));
            int ix1 = min(W - 1, (int)floor(sx1));
            double inv_dx = 1.0 / (sx1 - sx0);

            for (int x = ix0; x <= ix1; ++x) {
                double xa = fmax((double)x, sx0);
                double xb = fmin((double)(x + 1), sx1);
                double ox = xb - xa;
                if (ox <= 1e-12) continue;

                if (e.y0 == e.y1) {
                    int iy = (int)floor(sy0);
                    float frac_up = (float)((double)(iy + 1) - sy0);
                    if (iy >= 0 && iy < H) {
                        atomicAdd(&pixel_frac[(size_t)iy * (size_t)W + (size_t)x], sgn * (float)ox * frac_up);
                    }
                    int iy_next = iy + 1;
                    if (iy_next >= 0 && iy_next <= H) {
                        atomicAdd(&col_delta[(size_t)iy_next * (size_t)W + (size_t)x], sgn * (float)ox);
                    }
                } else {
                    // Exact diagonal trapezoid splitting across integer Y pixel boundaries
                    double ya = sy0 + (sy1 - sy0) * ((xa - sx0) * inv_dx);
                    double yb = sy0 + (sy1 - sy0) * ((xb - sx0) * inv_dx);
                    double ylo = fmin(ya, yb), yhi = fmax(ya, yb);
                    int iy0 = (int)floor(ylo);
                    int iy1 = (int)floor(yhi);
                    double inv_dy = (yb != ya) ? (1.0 / (yb - ya)) : 0.0;

                    for (int iy = iy0; iy <= iy1; ++iy) {
                        double cy0 = fmax((double)iy, ylo);
                        double cy1 = fmin((double)(iy + 1), yhi);
                        if (cy1 <= cy0 && iy0 != iy1) continue;
                        double sub_ox = (iy0 == iy1) ? ox : (ox * (cy1 - cy0) * fabs(inv_dy));
                        if (sub_ox <= 1e-12) continue;
                        double ymid = 0.5 * (cy0 + cy1);
                        float frac_up = (float)((double)(iy + 1) - ymid);
                        if (iy >= 0 && iy < H) {
                            atomicAdd(&pixel_frac[(size_t)iy * (size_t)W + (size_t)x], sgn * (float)sub_ox * frac_up);
                        }
                        int iy_next = iy + 1;
                        if (iy_next >= 0 && iy_next <= H) {
                            atomicAdd(&col_delta[(size_t)iy_next * (size_t)W + (size_t)x], sgn * (float)sub_ox);
                        }
                    }
                }
            }
        }
    }

    s_area[threadIdx.x] = sh;
    __syncthreads();
    for (uint32_t stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_area[threadIdx.x] += s_area[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) block_area2[blockIdx.x] = s_area[0];
}

__global__ void integrate_cols_kernel(
    const float* __restrict__ col_delta,
    const float* __restrict__ pixel_frac,
    float* __restrict__ grid,
    int W, int H
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= W) return;
    double active = 0.0;
    for (int y = 0; y < H; ++y) {
        size_t idx = (size_t)y * (size_t)W + (size_t)x;
        active += (double)col_delta[idx];
        double area = active + (double)pixel_frac[idx];
        if (area < 0.0) area = 0.0;
        if (area > 1.0) area = 1.0;
        grid[idx] = (float)area;
    }
}

__global__ void prefix_rows_kernel(const float* __restrict__ grid, double* __restrict__ sat, int W, int H) {
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= H) return;
    double acc = 0.0;
    size_t grow = (size_t)y * (size_t)W;
    size_t srow = (size_t)(y + 1) * (size_t)(W + 1);
    sat[srow] = 0.0;
    for (int x = 0; x < W; ++x) {
        acc += (double)grid[grow + (size_t)x];
        sat[srow + (size_t)(x + 1)] = acc;
    }
}

__global__ void prefix_cols_kernel(double* __restrict__ sat, int W, int H) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x > W) return;
    double acc = 0.0;
    size_t stride = (size_t)(W + 1);
    sat[(size_t)x] = 0.0;
    for (int y = 1; y <= H; ++y) {
        acc += sat[(size_t)y * stride + (size_t)x];
        sat[(size_t)y * stride + (size_t)x] = acc;
    }
}

__global__ void eval_windows_kernel(
    const double* __restrict__ sat, int W, int H, int win_um, int step_um,
    float* __restrict__ out_pcts, int nx, int ny
) {
    int wx = blockIdx.x * blockDim.x + threadIdx.x;
    int wy = blockIdx.y * blockDim.y + threadIdx.y;
    if (wx >= nx || wy >= ny) return;
    int eff_w = min(W, win_um);
    int eff_h = min(H, win_um);
    int x0 = (wx == nx - 1 && W > eff_w) ? (W - eff_w) : (wx * step_um);
    int y0 = (wy == ny - 1 && H > eff_h) ? (H - eff_h) : (wy * step_um);
    int x1 = min(W, x0 + eff_w);
    int y1 = min(H, y0 + eff_h);
    size_t stride = (size_t)(W + 1);
    double area = sat[(size_t)y1 * stride + (size_t)x1] - sat[(size_t)y0 * stride + (size_t)x1]
                - sat[(size_t)y1 * stride + (size_t)x0] + sat[(size_t)y0 * stride + (size_t)x0];
    double warea = (double)(x1 - x0) * (double)(y1 - y0);
    out_pcts[(size_t)wy * (size_t)nx + (size_t)wx] = (warea > 0.0) ? (float)(100.0 * area / warea) : 0.0f;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: %s <edges_dir> [gpu_id] [--pdk gf180|sky130B] [--wafer-space] [--advisory] [--allow-missing-layers]\n", argv[0]);
        return 1;
    }
    std::string dir = argv[1];
    bool official_only = false;
    bool allow_missing = false;
    bool is_sky130 = false;
    bool advisory_only = false;
    int req_gpu = 0;
    for (int a = 2; a < argc; ++a) {
        std::string s = argv[a];
        if (s == "--official-only" || s == "--wafer-space") official_only = true;
        else if (s == "--allow-missing-layers") allow_missing = true;
        else if (s == "--sky130" || s == "--sky130B") is_sky130 = true;
        else if (s == "--advisory") advisory_only = true;
        else if (s == "--pdk" && a + 1 < argc) {
            std::string p = argv[++a];
            if (p == "sky130" || p == "sky130B" || p == "sky130A") is_sky130 = true;
        }
        else if (s == "--gpu" && a + 1 < argc) req_gpu = atoi(argv[++a]);
        else if (a == 2 && s[0] != '-') req_gpu = atoi(s.c_str());
    }
    int gpu_id = gpu_select_device(req_gpu);
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, gpu_id));

    const DensitySpec* DENS_SPEC = is_sky130 ? SKY130_DENS : GF180_DENS;
    const int num_dens = is_sky130 ? NUM_DENS_SKY130 : NUM_DENS_GF180;

    printf("==============================================================================\n");
    printf("  IronGPU-Density v2: EXACT GREEN'S-THEOREM GPU CMP DENSITY (%s)\n",
           is_sky130 ? "SKY130B" : "GF180MCU");
    printf("  Device %d: %s\n", gpu_id, prop.name);
    printf("==============================================================================\n");

    double total_ms = 0.0;
    int fails = 0;
    int loaded_layers = 0;

    // Detect if this directory contains *_density_edges.bin (drawn + dummy fill): if ANY exists,
    // require *_density_edges.bin for ALL layers (no silent fallback to drawn-only *_edges.bin!).
    bool has_any_density_file = false;
    for (int li = 0; li < num_dens; ++li) {
        std::string dp = dir + "/" + DENS_SPEC[li].name + "_density_edges.bin";
        FILE* tf = fopen(dp.c_str(), "rb");
        if (tf) { fclose(tf); has_any_density_file = true; break; }
    }

    for (int li = 0; li < num_dens; ++li) {
        const DensitySpec& S = DENS_SPEC[li];
        std::string path = dir + "/" + S.name + "_density_edges.bin";
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) {
            if (has_any_density_file && !allow_missing) {
                fprintf(stderr, "ERROR: Missing required %s_density_edges.bin in %s (refusing silent fallback to drawn edges; pass --allow-missing-layers to override)\n",
                        S.name, dir.c_str());
                return 1;
            }
            path = dir + "/" + S.name + "_edges.bin";
            f = fopen(path.c_str(), "rb");
        }
        if (!f) {
            if (!allow_missing) {
                fprintf(stderr, "ERROR: Missing required density layer %s in %s (fail-closed; pass --allow-missing-layers for partial dirs)\n",
                        S.name, dir.c_str());
                return 1;
            }
            continue;
        }

        char magic[8];
        uint32_t n_edges = 0, n_polys = 0;
        int32_t dx0, dy0, dx1, dy1;
        if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "IGED0001", 8) != 0) { fclose(f); return 1; }
        if (fread(&n_edges, 4, 1, f) != 1 || fread(&n_polys, 4, 1, f) != 1 ||
            fread(&dx0, 4, 1, f) != 1 || fread(&dy0, 4, 1, f) != 1 ||
            fread(&dx1, 4, 1, f) != 1 || fread(&dy1, 4, 1, f) != 1) { fclose(f); return 1; }
        std::vector<Edge> edges(n_edges);
        if (n_edges > 0 && fread(edges.data(), sizeof(Edge), n_edges, f) != n_edges) { fclose(f); return 1; }
        fclose(f);
        loaded_layers++;

        int64_t W64 = ((int64_t)dx1 - dx0 + 999) / 1000;
        int64_t H64 = ((int64_t)dy1 - dy0 + 999) / 1000;
        if (W64 <= 0 || H64 <= 0) { fprintf(stderr, "Invalid die bbox in %s\n", path.c_str()); return 1; }
        int W = (int)W64, H = (int)H64;
        unsigned __int128 die_area_nm2 = (unsigned __int128)((int64_t)dx1 - dx0) * (unsigned __int128)((int64_t)dy1 - dy0);

        if (n_edges == 0) {
            fails++;
            printf("  %-6s | Exact Global=  0.0000%% (>=%d%% FAIL) | 0 edges\n", S.name, S.min_global_pct_i);
            continue;
        }

        int win_um = 400, step_um = 200;
        int nx = (W <= win_um) ? 1 : ((W - win_um + step_um - 1) / step_um + 1);
        int ny = (H <= win_um) ? 1 : ((H - win_um + step_um - 1) / step_um + 1);
        uint32_t n_blocks = (n_edges + 255) / 256;

        Edge* d_edges = nullptr;
        float *d_pf = nullptr, *d_cd = nullptr, *d_grid = nullptr, *d_wp = nullptr;
        double *d_sat = nullptr;
        long long *d_ba = nullptr;

        HIP_CHECK(hipMalloc(&d_edges, edges.size() * sizeof(Edge)));
        HIP_CHECK(hipMalloc(&d_pf, (size_t)W * (size_t)H * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_cd, (size_t)W * (size_t)(H + 1) * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_grid, (size_t)W * (size_t)H * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_sat, (size_t)(W + 1) * (size_t)(H + 1) * sizeof(double)));
        HIP_CHECK(hipMalloc(&d_wp, (size_t)nx * (size_t)ny * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_ba, (size_t)n_blocks * sizeof(long long)));

        HIP_CHECK(hipMemcpy(d_edges, edges.data(), edges.size() * sizeof(Edge), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(d_pf, 0, (size_t)W * (size_t)H * sizeof(float)));
        HIP_CHECK(hipMemset(d_cd, 0, (size_t)W * (size_t)(H + 1) * sizeof(float)));

        HIP_CHECK(hipDeviceSynchronize());
        auto t0 = std::chrono::high_resolution_clock::now();
        hipLaunchKernelGGL(greens_edges_kernel, dim3(n_blocks), dim3(256), 0, 0,
                           d_edges, n_edges, dx0, dy0, W, H, d_pf, d_cd, d_ba);
        HIP_CHECK_LAUNCH();
        hipLaunchKernelGGL(integrate_cols_kernel, dim3((W + 255) / 256), dim3(256), 0, 0,
                           d_cd, d_pf, d_grid, W, H);
        HIP_CHECK_LAUNCH();
        hipLaunchKernelGGL(prefix_rows_kernel, dim3((H + 255) / 256), dim3(256), 0, 0,
                           d_grid, d_sat, W, H);
        HIP_CHECK_LAUNCH();
        hipLaunchKernelGGL(prefix_cols_kernel, dim3((W + 1 + 255) / 256), dim3(256), 0, 0,
                           d_sat, W, H);
        HIP_CHECK_LAUNCH();
        dim3 blk(16, 16), grd((nx + 15) / 16, (ny + 15) / 16);
        hipLaunchKernelGGL(eval_windows_kernel, grd, blk, 0, 0,
                           d_sat, W, H, win_um, step_um, d_wp, nx, ny);
        HIP_CHECK_LAUNCH();
        HIP_CHECK(hipDeviceSynchronize());
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

        std::vector<long long> h_ba(n_blocks);
        HIP_CHECK(hipMemcpy(h_ba.data(), d_ba, (size_t)n_blocks * sizeof(long long), hipMemcpyDeviceToHost));
        __int128 sum2_nm2 = 0;
        for (long long v : h_ba) sum2_nm2 += (__int128)v;
        unsigned __int128 abs_area2_nm2 = (sum2_nm2 < 0) ? (unsigned __int128)(-sum2_nm2) : (unsigned __int128)sum2_nm2;
        double exact_pct = 100.0 * (0.5 * (double)abs_area2_nm2) / (double)die_area_nm2;

        std::vector<float> h_wp((size_t)nx * (size_t)ny);
        HIP_CHECK(hipMemcpy(h_wp.data(), d_wp, h_wp.size() * sizeof(float), hipMemcpyDeviceToHost));
        float min_w = 100.0f, max_w = 0.0f;
        for (float v : h_wp) { if (v < min_w) min_w = v; if (v > max_w) max_w = v; }

        // Exact integer __int128 threshold comparison (zero binary64 rounding failure at exact 30.0000%!)
        bool ok_glob = (abs_area2_nm2 * (unsigned __int128)100u >= (unsigned __int128)S.min_global_pct_i * (unsigned __int128)2u * die_area_nm2) &&
                       (abs_area2_nm2 * (unsigned __int128)100u <= (unsigned __int128)S.max_global_pct_i * (unsigned __int128)2u * die_area_nm2);
        bool ok_win  = (official_only || is_sky130) ? true : (min_w >= S.min_win_pct && max_w <= S.max_win_pct);
        bool ok = ok_glob && ok_win;
        if (!ok && !advisory_only) fails++;
        printf("  %-6s | Exact Global=%8.4f%% ([%d..%d]%% %s) | 400x400um (%3d wins): %5.2f%%..%5.2f%% ([%.0f..%.0f]%%) | %5.2f ms\n",
               S.name, exact_pct, S.min_global_pct_i, S.max_global_pct_i,
               ok ? "PASS" : (advisory_only ? "INFO" : "FAIL"),
               nx * ny, min_w, max_w, S.min_win_pct, S.max_win_pct, ms);

        total_ms += ms;
        HIP_CHECK(hipFree(d_edges)); HIP_CHECK(hipFree(d_pf)); HIP_CHECK(hipFree(d_cd));
        HIP_CHECK(hipFree(d_grid)); HIP_CHECK(hipFree(d_sat)); HIP_CHECK(hipFree(d_wp)); HIP_CHECK(hipFree(d_ba));
    }

    // Official DCF.1a GPU check (GF180MCU only: 20x20 um unfilled COMP gap outside keepout)
    if (!is_sky130) {
        std::string dcf_path = dir + "/DCF1a_unfilled_edges.bin";
        FILE* f = fopen(dcf_path.c_str(), "rb");
        if (!f) {
            if (official_only && !allow_missing) {
                fprintf(stderr, "ERROR: Missing required DCF1a_unfilled_edges.bin in %s (fail-closed)\n", dir.c_str());
                return 1;
            }
        } else {
            char magic[8];
            uint32_t ne = 0, np = 0; int32_t x0, y0, x1, y1;
            if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "IGED0001", 8) != 0 ||
                fread(&ne, 4, 1, f) != 1 || fread(&np, 4, 1, f) != 1 ||
                fread(&x0, 4, 1, f) != 1 || fread(&y0, 4, 1, f) != 1 ||
                fread(&x1, 4, 1, f) != 1 || fread(&y1, 4, 1, f) != 1) {
                fprintf(stderr, "ERROR: Corrupt IGED0001 header in %s\n", dcf_path.c_str());
                fclose(f); return 1;
            }
            std::vector<Edge> edges(ne);
            if (ne > 0 && fread(edges.data(), sizeof(Edge), ne, f) != ne) {
                fprintf(stderr, "ERROR: Truncated edge stream in %s\n", dcf_path.c_str());
                fclose(f); return 1;
            }
            fclose(f);
            if (ne > 0 && np == 0) {
                fprintf(stderr, "ERROR: Corrupt IGED0001 in %s (ne=%u > 0 but np=0)\n", dcf_path.c_str(), ne);
                return 1;
            }
            uint32_t dcf_vios = 0;
            double ms = 0.0;
            if (ne > 0 && np > 0) {
                std::vector<PolyBBox> pb(np, PolyBBox{INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN});
                for (const auto& e : edges) {
                    if (e.poly_id >= np) {
                        fprintf(stderr, "ERROR: Corrupt poly_id %u >= %u in %s\n", e.poly_id, np, dcf_path.c_str());
                        return 1;
                    }
                    pb[e.poly_id].x0 = std::min(pb[e.poly_id].x0, std::min(e.x0, e.x1));
                    pb[e.poly_id].x1 = std::max(pb[e.poly_id].x1, std::max(e.x0, e.x1));
                    pb[e.poly_id].y0 = std::min(pb[e.poly_id].y0, std::min(e.y0, e.y1));
                    pb[e.poly_id].y1 = std::max(pb[e.poly_id].y1, std::max(e.y0, e.y1));
                }
                int32_t cell_nm = 8000;
                int32_t gx = std::max<int32_t>(1, (int32_t)(((int64_t)x1 - x0) / cell_nm + 2));
                int32_t gy = std::max<int32_t>(1, (int32_t)(((int64_t)y1 - y0) / cell_nm + 2));
                size_t nc = (size_t)gx * (size_t)gy;
                std::vector<uint32_t> cnt(nc, 0);
                for (uint32_t i = 0; i < ne; ++i) {
                    const Edge& e = edges[i];
                    int32_t cx0 = std::max(0, std::min(gx - 1, gpu_floor_div((int64_t)std::min(e.x0, e.x1) - x0, cell_nm)));
                    int32_t cx1 = std::max(0, std::min(gx - 1, gpu_floor_div((int64_t)std::max(e.x0, e.x1) - x0, cell_nm)));
                    int32_t cy0 = std::max(0, std::min(gy - 1, gpu_floor_div((int64_t)std::min(e.y0, e.y1) - y0, cell_nm)));
                    int32_t cy1 = std::max(0, std::min(gy - 1, gpu_floor_div((int64_t)std::max(e.y0, e.y1) - y0, cell_nm)));
                    for (int32_t cy = cy0; cy <= cy1; ++cy)
                        for (int32_t cx = cx0; cx <= cx1; ++cx) cnt[(size_t)cy * gx + cx]++;
                }
                std::vector<uint32_t> off(nc + 1, 0);
                for (size_t c = 0; c < nc; ++c) off[c + 1] = off[c] + cnt[c];
                std::vector<uint32_t> ce(std::max<size_t>(1, off[nc]), 0);
                auto cur = off;
                for (uint32_t i = 0; i < ne; ++i) {
                    const Edge& e = edges[i];
                    int32_t cx0 = std::max(0, std::min(gx - 1, gpu_floor_div((int64_t)std::min(e.x0, e.x1) - x0, cell_nm)));
                    int32_t cx1 = std::max(0, std::min(gx - 1, gpu_floor_div((int64_t)std::max(e.x0, e.x1) - x0, cell_nm)));
                    int32_t cy0 = std::max(0, std::min(gy - 1, gpu_floor_div((int64_t)std::min(e.y0, e.y1) - y0, cell_nm)));
                    int32_t cy1 = std::max(0, std::min(gy - 1, gpu_floor_div((int64_t)std::max(e.y0, e.y1) - y0, cell_nm)));
                    for (int32_t cy = cy0; cy <= cy1; ++cy)
                        for (int32_t cx = cx0; cx <= cx1; ++cx) ce[cur[(size_t)cy * gx + cx]++] = i;
                }
                Edge* d_e = nullptr; PolyBBox* d_pb = nullptr;
                uint32_t *d_off = nullptr, *d_ce = nullptr, *d_v = nullptr;
                HIP_CHECK(hipMalloc(&d_e, edges.size() * sizeof(Edge)));
                HIP_CHECK(hipMalloc(&d_pb, pb.size() * sizeof(PolyBBox)));
                HIP_CHECK(hipMalloc(&d_off, off.size() * sizeof(uint32_t)));
                HIP_CHECK(hipMalloc(&d_ce, ce.size() * sizeof(uint32_t)));
                HIP_CHECK(hipMalloc(&d_v, 4));
                HIP_CHECK(hipMemcpy(d_e, edges.data(), edges.size() * sizeof(Edge), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(d_pb, pb.data(), pb.size() * sizeof(PolyBBox), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(d_off, off.data(), off.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(d_ce, ce.data(), ce.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemset(d_v, 0, 4));
                auto t0 = std::chrono::high_resolution_clock::now();
                hipLaunchKernelGGL(dcf1a_edge_witness_kernel, dim3((ne + 255) / 256), dim3(256), 0, 0,
                                   d_e, ne, d_pb, d_off, d_ce, gx, gy, x0, y0, cell_nm, 20000, d_v);
                HIP_CHECK_LAUNCH();
                int32_t step_nm = 2500;
                int32_t nx_pts = std::max<int32_t>(1, (int32_t)(((int64_t)x1 - x0 + step_nm - 1) / step_nm));
                int32_t ny_pts = std::max<int32_t>(1, (int32_t)(((int64_t)y1 - y0 + step_nm - 1) / step_nm));
                hipLaunchKernelGGL(dcf1a_tile_grid_kernel, dim3((nx_pts + 15) / 16, (ny_pts + 15) / 16), dim3(16, 16), 0, 0,
                                   d_e, d_off, d_ce, gx, gy, x0, y0, cell_nm, nx_pts, ny_pts, step_nm, 20000, d_v);
                HIP_CHECK_LAUNCH();
                HIP_CHECK(hipDeviceSynchronize());
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                HIP_CHECK(hipMemcpy(&dcf_vios, d_v, 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipFree(d_e)); HIP_CHECK(hipFree(d_pb));
                HIP_CHECK(hipFree(d_off)); HIP_CHECK(hipFree(d_ce)); HIP_CHECK(hipFree(d_v));
            }
            total_ms += ms;
            if (dcf_vios > 0) fails++;
            printf("  DCF.1a | Unfilled >=20x20 um COMP Gaps = %u (%s) | %5.2f ms\n",
                   dcf_vios, dcf_vios == 0 ? "PASS" : "FAIL", ms);
        }
    }

    if (loaded_layers == 0) {
        fprintf(stderr, "ERROR: No density *_edges.bin files found in %s (fail-closed)!\n", dir.c_str());
        return 1;
    }

    printf("==============================================================================\n");
    printf("  TOTAL GPU DENSITY TIME (%d/%d layers): %.2f ms | Verdict: %s\n",
           loaded_layers, num_dens, total_ms, fails == 0 ? "ALL LOADED LAYERS PASS!" : "DENSITY FAIL");
    printf("==============================================================================\n");
    return fails == 0 ? 0 : 1;
}
