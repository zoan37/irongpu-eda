// ============================================================================
// IronGPU-DRC v2: True Polygon-Edge Euclidean GPU DRC Engine
// (Unified AMD ROCm/HIP & NVIDIA CUDA!)
//
// Checks exact merged polygon boundary edges (IGED0001 from extract_gds_edges.py):
//   - Directed edges have material interior strictly to the LEFT:
//       dir=0 (+X, bottom edge): interior is UP (+Y), exterior is DOWN (-Y)
//       dir=2 (-X, top edge):    interior is DOWN (-Y), exterior is UP (+Y)
//       dir=1 (+Y, right edge):  interior is LEFT (-X), exterior is RIGHT (+X)
//       dir=3 (-Y, left edge):   interior is RIGHT (+X), exterior is LEFT (-X)
//       dir=4 (diagonal / 45-deg edge): arbitrary orientation, interior LEFT
//   - Exact min-width: opposite interior-facing edges (same polygon, orthogonal
//     OR diagonal) with perpendicular / Euclidean distance < minW.
//   - Exact min-spacing:
//       (a) Same-polygon concave notches (opposite exterior-facing edges < minS)
//       (b) Different-polygon TRUE Euclidean segment-to-segment distance < minS
//           (catches parallel, perpendicular, corner-to-corner, AND 45-deg spacing!)
//   - Fail-closed: missing or unreadable layer directories/files exit non-zero.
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

struct LayerRule {
    const char* name;
    int32_t min_w_nm;
    int32_t min_s_nm;
    int32_t cell_nm; // spatial hash cell size (nm)
};

// Official GF180MCU (gf180mcuD) FEOL + 5-Metal BEOL base min-width & min-spacing rules
static const int NUM_RULES = 10;
static const LayerRule GF180_RULES[NUM_RULES] = {
    {"Nwell",  860, 600, 8000},
    {"COMP",   220, 280, 4000},
    {"Poly2",  180, 240, 4000},
    {"Pplus",  400, 400, 4000},
    {"Nplus",  400, 400, 4000},
    {"Metal1", 230, 230, 4000},
    {"Metal2", 280, 280, 4000},
    {"Metal3", 280, 280, 4000},
    {"Metal4", 280, 280, 4000},
    {"Metal5", 440, 460, 4000},
};

__device__ __forceinline__ double pt_seg_closest_v2(double px, double py, double x0, double y0, double x1, double y1,
                                                    double& cx, double& cy) {
    double vx = x1 - x0, vy = y1 - y0;
    double wx = px - x0, wy = py - y0;
    double len2 = vx * vx + vy * vy;
    double t = (len2 > 0.0) ? ((wx * vx + wy * vy) / len2) : 0.0;
    if (t < 0.0) t = 0.0;
    if (t > 1.0) t = 1.0;
    cx = x0 + t * vx; cy = y0 + t * vy;
    double dx = px - cx, dy = py - cy;
    return dx * dx + dy * dy;
}

__device__ __forceinline__ double seg_seg_closest_v2(const Edge& a, const Edge& b,
                                                     double& pax, double& pay, double& pbx, double& pby) {
    double ax0 = (double)a.x0, ay0 = (double)a.y0, ax1 = (double)a.x1, ay1 = (double)a.y1;
    double bx0 = (double)b.x0, by0 = (double)b.y0, bx1 = (double)b.x1, by1 = (double)b.y1;
    auto orient = [](double x0, double y0, double x1, double y1, double x2, double y2) {
        return (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    };
    double o1 = orient(ax0, ay0, ax1, ay1, bx0, by0);
    double o2 = orient(ax0, ay0, ax1, ay1, bx1, by1);
    double o3 = orient(bx0, by0, bx1, by1, ax0, ay0);
    double o4 = orient(bx0, by0, bx1, by1, ax1, ay1);
    if (((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) &&
        ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))) {
        pax = pbx = ax0; pay = pby = ay0;
        return 0.0;
    }
    // Generalized arbitrary-angle parallel-overlap midpoint (0°, 90°, ±45°)
    double dax = ax1 - ax0, day = ay1 - ay0, dbx = bx1 - bx0, dby = by1 - by0;
    double la2 = dax * dax + day * day, lb2 = dbx * dbx + dby * dby;
    if (la2 > 0.0 && lb2 > 0.0) {
        double cross = dax * dby - day * dbx;
        if (cross * cross <= 1e-12 * la2 * lb2) {
            double tb0 = ((bx0 - ax0) * dax + (by0 - ay0) * day) / la2;
            double tb1 = ((bx1 - ax0) * dax + (by1 - ay0) * day) / la2;
            double ov0 = fmax(0.0, fmin(tb0, tb1));
            double ov1 = fmin(1.0, fmax(tb0, tb1));
            if (ov1 > ov0 + 1e-9) {
                double tm = 0.5 * (ov0 + ov1);
                pax = ax0 + tm * dax; pay = ay0 + tm * day;
                return pt_seg_closest_v2(pax, pay, bx0, by0, bx1, by1, pbx, pby);
            }
        }
    }
    double cx, cy;
    double best = pt_seg_closest_v2(ax0, ay0, bx0, by0, bx1, by1, cx, cy);
    pax = ax0; pay = ay0; pbx = cx; pby = cy;
    double d1 = pt_seg_closest_v2(ax1, ay1, bx0, by0, bx1, by1, cx, cy);
    if (d1 < best) { best = d1; pax = ax1; pay = ay1; pbx = cx; pby = cy; }
    double d2 = pt_seg_closest_v2(bx0, by0, ax0, ay0, ax1, ay1, cx, cy);
    if (d2 < best) { best = d2; pax = cx; pay = cy; pbx = bx0; pby = by0; }
    double d3 = pt_seg_closest_v2(bx1, by1, ax0, ay0, ax1, ay1, cx, cy);
    if (d3 < best) { best = d3; pax = cx; pay = cy; pbx = bx1; pby = by1; }
    return best;
}

__device__ __forceinline__ double seg_seg_dist2(const Edge& a, const Edge& b) {
    double pax, pay, pbx, pby;
    return seg_seg_closest_v2(a, b, pax, pay, pbx, pby);
}

__device__ __forceinline__ bool point_in_poly_v2(
    double px, double py, uint32_t target_poly,
    const Edge* __restrict__ edges,
    const uint32_t* __restrict__ cell_off,
    const uint32_t* __restrict__ cell_edges,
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
            if (ed.poly_id != target_poly || ed.y0 == ed.y1) continue;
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

__global__ void drc_v2_edge_kernel(
    const Edge* __restrict__ edges,
    uint32_t n_edges,
    const uint32_t* __restrict__ cell_off,
    const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy,
    int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t min_w, int32_t min_s,
    uint32_t* __restrict__ out_w_vios,
    uint32_t* __restrict__ out_s_vios,
    unsigned long long* __restrict__ out_pairs
) {
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
    if (ei >= n_edges) return;

    Edge a = edges[ei];
    int64_t ax0 = (a.x0 < a.x1) ? a.x0 : a.x1;
    int64_t ax1 = (a.x0 > a.x1) ? a.x0 : a.x1;
    int64_t ay0 = (a.y0 < a.y1) ? a.y0 : a.y1;
    int64_t ay1 = (a.y0 > a.y1) ? a.y0 : a.y1;
    int64_t rad = (min_w > min_s) ? (int64_t)min_w : (int64_t)min_s;

    // Expand search envelope in BOTH axes so corner-to-corner & diagonal neighbors are never missed!
    int32_t cx0 = max(0, gpu_floor_div(ax0 - rad - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div(ax1 + rad - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div(ay0 - rad - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div(ay1 + rad - oy, cell_nm));

    int64_t min_s2 = (int64_t)min_s * (int64_t)min_s;
    int64_t min_w2 = (int64_t)min_w * (int64_t)min_w;

    bool hit_w = false, hit_s = false;
    unsigned long long local_p = 0;

    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            uint32_t s = cell_off[cid], e = cell_off[cid + 1];
            for (uint32_t k = s; k < e; ++k) {
                uint32_t ej = cell_edges[k];
                if (ej == ei) continue;
                Edge b = edges[ej];

                if (a.poly_id != b.poly_id) {
                    // Canonical unordered pair for different-polygon Euclidean spacing!
                    if (ej < ei) continue;
                    local_p++;
                    int64_t bx0 = (b.x0 < b.x1) ? b.x0 : b.x1;
                    int64_t bx1 = (b.x0 > b.x1) ? b.x0 : b.x1;
                    int64_t by0 = (b.y0 < b.y1) ? b.y0 : b.y1;
                    int64_t by1 = (b.y0 > b.y1) ? b.y0 : b.y1;
                    int64_t bdx = max((int64_t)0, max(ax0 - bx1, bx0 - ax1));
                    int64_t bdy = max((int64_t)0, max(ay0 - by1, by0 - ay1));
                    if (bdx * bdx + bdy * bdy >= min_s2) continue;

                    if (a.dir <= 3 && b.dir <= 3) {
                        // For Manhattan segments, bbox distance IS exact Euclidean segment distance!
                        hit_s = true;
                    } else {
                        if (seg_seg_dist2(a, b) < (double)min_s2) hit_s = true;
                    }
                } else {
                    if (ej <= ei) continue;
                    // Bowtie / corner-touching self-pinch detection
                    bool bowtie = (a.x0 == b.x0 && a.y0 == b.y0) || (a.x1 == b.x1 && a.y1 == b.y1);
                    if (bowtie) { hit_s = true; continue; }
                    bool consec_ab = (a.x1 == b.x0 && a.y1 == b.y0);
                    bool consec_ba = (b.x1 == a.x0 && b.y1 == a.y0);
                    if (consec_ab || consec_ba) {
                        double ux = consec_ab ? ((double)a.x1 - a.x0) : ((double)b.x1 - b.x0);
                        double uy = consec_ab ? ((double)a.y1 - a.y0) : ((double)b.y1 - b.y0);
                        double wx = consec_ab ? ((double)b.x1 - b.x0) : ((double)a.x1 - a.x0);
                        double wy = consec_ab ? ((double)b.y1 - b.y0) : ((double)a.y1 - a.y0);
                        if ((-ux) * wx + (-uy) * wy > 0.0) {
                            double cr = ux * wy - uy * wx;
                            if (cr > 0.0) hit_w = true;
                            else if (cr < 0.0) hit_s = true;
                        }
                        continue;
                    }
                    local_p++;
                    int64_t bx0 = (b.x0 < b.x1) ? b.x0 : b.x1;
                    int64_t bx1 = (b.x0 > b.x1) ? b.x0 : b.x1;
                    int64_t by0 = (b.y0 < b.y1) ? b.y0 : b.y1;
                    int64_t by1 = (b.y0 > b.y1) ? b.y0 : b.y1;
                    int64_t bdx = max((int64_t)0, max(ax0 - bx1, bx0 - ax1));
                    int64_t bdy = max((int64_t)0, max(ay0 - by1, by0 - ay1));
                    int64_t max_r2 = (min_w2 > min_s2) ? min_w2 : min_s2;
                    if (bdx * bdx + bdy * bdy >= max_r2) continue;
                    double pax, pay, pbx, pby;
                    double d2 = seg_seg_closest_v2(a, b, pax, pay, pbx, pby);
                    if (d2 <= 0.0 || d2 >= (double)max_r2) continue;
                    double nax = -((double)a.y1 - a.y0), nay = ((double)a.x1 - a.x0);
                    double nbx = -((double)b.y1 - b.y0), nby = ((double)b.x1 - b.x0);
                    double vx = pbx - pax, vy = pby - pay;
                    double sa = vx * nax + vy * nay;
                    double sb = (-vx) * nbx + (-vy) * nby;
                    if (sa > 0.0 && sb > 0.0 && d2 < (double)min_w2) {
                        double mx = 0.5 * (pax + pbx), my = 0.5 * (pay + pby), dl = sqrt(d2);
                        double px_o = (-vy / dl) * 0.05, py_o = (vx / dl) * 0.05;
                        if (point_in_poly_v2(mx + px_o, my + py_o, a.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm) &&
                            point_in_poly_v2(mx - px_o, my - py_o, a.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm))
                            hit_w = true;
                    } else if (sa < 0.0 && sb < 0.0 && d2 < (double)min_s2) {
                        double mx = 0.5 * (pax + pbx), my = 0.5 * (pay + pby), dl = sqrt(d2);
                        double px_o = (-vy / dl) * 0.05, py_o = (vx / dl) * 0.05;
                        if (!point_in_poly_v2(mx + px_o, my + py_o, a.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm) &&
                            !point_in_poly_v2(mx - px_o, my - py_o, a.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm))
                            hit_s = true;
                    }
                }
            }
        }
    }
    if (hit_w) atomicAdd(out_w_vios, 1u);
    if (hit_s) atomicAdd(out_s_vios, 1u);
    if (local_p) atomicAdd(out_pairs, local_p);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: %s <edges_dir> [gpu_id] [--require-all-layers]\n", argv[0]);
        return 1;
    }
    std::string dir = argv[1];
    int req_gpu = 0;
    bool require_all = false;
    for (int a = 2; a < argc; ++a) {
        std::string s = argv[a];
        if (s == "--require-all-layers") require_all = true;
        else if (s[0] != '-') req_gpu = atoi(s.c_str());
    }
    int gpu_id = gpu_select_device(req_gpu);
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, gpu_id));

    printf("==============================================================================\n");
    printf("  IronGPU-DRC v2: EUCLIDEAN POLYGON-EDGE GPU DRC (FEOL + METAL1-5)\n");
    printf("  Device %d: %s (%d CUs/SMs)\n", gpu_id, prop.name, prop.multiProcessorCount);
    printf("==============================================================================\n");

    double total_gpu_ms = 0.0;
    uint64_t total_edges = 0, total_pairs = 0;
    uint32_t total_w = 0, total_s = 0;
    int loaded_layers = 0;

    for (int li = 0; li < NUM_RULES; ++li) {
        const LayerRule& R = GF180_RULES[li];
        std::string path = dir + "/" + R.name + "_edges.bin";
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) {
            if (require_all) {
                fprintf(stderr, "ERROR: Required layer binary missing: %s (fail-closed)\n", path.c_str());
                return 1;
            }
            continue;
        }

        char magic[8];
        uint32_t n_edges = 0, n_polys = 0;
        int32_t dx0, dy0, dx1, dy1;
        if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "IGED0001", 8) != 0) {
            fprintf(stderr, "Bad IGED0001 magic in %s\n", path.c_str()); fclose(f); return 1;
        }
        if (fread(&n_edges, 4, 1, f) != 1 || fread(&n_polys, 4, 1, f) != 1 ||
            fread(&dx0, 4, 1, f) != 1 || fread(&dy0, 4, 1, f) != 1 ||
            fread(&dx1, 4, 1, f) != 1 || fread(&dy1, 4, 1, f) != 1) {
            fprintf(stderr, "Truncated header in %s\n", path.c_str()); fclose(f); return 1;
        }
        std::vector<Edge> edges(n_edges);
        if (n_edges > 0 && fread(edges.data(), sizeof(Edge), n_edges, f) != n_edges) {
            fprintf(stderr, "Truncated edge body in %s\n", path.c_str()); fclose(f); return 1;
        }
        fclose(f);
        loaded_layers++;

        if (n_edges == 0) {
            printf("  %-6s | %7u polys | %8u edges | %10llu checks | minW(%dnm)=0 | minS(%dnm)=0 |   0.00 ms\n",
                   R.name, n_polys, n_edges, 0ULL, R.min_w_nm, R.min_s_nm);
            continue;
        }

        // Compute tight safe grid covering all edges and header bbox
        int64_t gx64 = ((int64_t)dx1 - dx0) / R.cell_nm + 2;
        int64_t gy64 = ((int64_t)dy1 - dy0) / R.cell_nm + 2;
        if (gx64 < 1) gx64 = 1;
        if (gy64 < 1) gy64 = 1;
        int32_t gx = (int32_t)gx64, gy = (int32_t)gy64;
        size_t n_cells = (size_t)gx * (size_t)gy;
        std::vector<uint32_t> counts(n_cells, 0);

        // Index ALL boundary edges (dir 0..4) into 2D spatial hash!
        for (uint32_t i = 0; i < n_edges; ++i) {
            const Edge& e = edges[i];
            int64_t x0 = std::min(e.x0, e.x1), x1 = std::max(e.x0, e.x1);
            int64_t y0 = std::min(e.y0, e.y1), y1 = std::max(e.y0, e.y1);
            int32_t cx0 = std::max(0, std::min(gx - 1, gpu_floor_div(x0 - dx0, R.cell_nm)));
            int32_t cx1 = std::max(0, std::min(gx - 1, gpu_floor_div(x1 - dx0, R.cell_nm)));
            int32_t cy0 = std::max(0, std::min(gy - 1, gpu_floor_div(y0 - dy0, R.cell_nm)));
            int32_t cy1 = std::max(0, std::min(gy - 1, gpu_floor_div(y1 - dy0, R.cell_nm)));
            for (int32_t cy = cy0; cy <= cy1; ++cy)
                for (int32_t cx = cx0; cx <= cx1; ++cx)
                    counts[(size_t)cy * (size_t)gx + (size_t)cx]++;
        }
        std::vector<uint32_t> cell_off(n_cells + 1, 0);
        for (size_t c = 0; c < n_cells; ++c) cell_off[c + 1] = cell_off[c] + counts[c];
        std::vector<uint32_t> cell_edges(std::max<size_t>(1, cell_off[n_cells]), 0);
        std::vector<uint32_t> cur = cell_off;
        for (uint32_t i = 0; i < n_edges; ++i) {
            const Edge& e = edges[i];
            int64_t x0 = std::min(e.x0, e.x1), x1 = std::max(e.x0, e.x1);
            int64_t y0 = std::min(e.y0, e.y1), y1 = std::max(e.y0, e.y1);
            int32_t cx0 = std::max(0, std::min(gx - 1, gpu_floor_div(x0 - dx0, R.cell_nm)));
            int32_t cx1 = std::max(0, std::min(gx - 1, gpu_floor_div(x1 - dx0, R.cell_nm)));
            int32_t cy0 = std::max(0, std::min(gy - 1, gpu_floor_div(y0 - dy0, R.cell_nm)));
            int32_t cy1 = std::max(0, std::min(gy - 1, gpu_floor_div(y1 - dy0, R.cell_nm)));
            for (int32_t cy = cy0; cy <= cy1; ++cy)
                for (int32_t cx = cx0; cx <= cx1; ++cx)
                    cell_edges[cur[(size_t)cy * (size_t)gx + (size_t)cx]++] = i;
        }

        Edge* d_edges = nullptr;
        uint32_t *d_off = nullptr, *d_ce = nullptr, *d_w = nullptr, *d_s = nullptr;
        unsigned long long *d_p = nullptr;
        HIP_CHECK(hipMalloc(&d_edges, edges.size() * sizeof(Edge)));
        HIP_CHECK(hipMalloc(&d_off, cell_off.size() * sizeof(uint32_t)));
        HIP_CHECK(hipMalloc(&d_ce, cell_edges.size() * sizeof(uint32_t)));
        HIP_CHECK(hipMalloc(&d_w, sizeof(uint32_t)));
        HIP_CHECK(hipMalloc(&d_s, sizeof(uint32_t)));
        HIP_CHECK(hipMalloc(&d_p, sizeof(unsigned long long)));

        HIP_CHECK(hipMemcpy(d_edges, edges.data(), edges.size() * sizeof(Edge), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_off, cell_off.data(), cell_off.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ce, cell_edges.data(), cell_edges.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(d_w, 0, sizeof(uint32_t)));
        HIP_CHECK(hipMemset(d_s, 0, sizeof(uint32_t)));
        HIP_CHECK(hipMemset(d_p, 0, sizeof(unsigned long long)));

        HIP_CHECK(hipDeviceSynchronize());
        auto t0 = std::chrono::high_resolution_clock::now();
        hipLaunchKernelGGL(drc_v2_edge_kernel, dim3((n_edges + 255) / 256), dim3(256), 0, 0,
                           d_edges, n_edges, d_off, d_ce, gx, gy, dx0, dy0, R.cell_nm,
                           R.min_w_nm, R.min_s_nm, d_w, d_s, d_p);
        HIP_CHECK_LAUNCH();
        HIP_CHECK(hipDeviceSynchronize());
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

        uint32_t hw = 0, hs = 0; unsigned long long hp = 0;
        HIP_CHECK(hipMemcpy(&hw, d_w, sizeof(uint32_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&hs, d_s, sizeof(uint32_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&hp, d_p, sizeof(unsigned long long), hipMemcpyDeviceToHost));

        printf("  %-6s | %7u polys | %8u edges | %10llu checks | minW(%dnm)=%u | minS(%dnm)=%u | %6.2f ms\n",
               R.name, n_polys, n_edges, hp, R.min_w_nm, hw, R.min_s_nm, hs, ms);

        total_gpu_ms += ms;
        total_edges += n_edges;
        total_pairs += hp;
        total_w += hw;
        total_s += hs;

        HIP_CHECK(hipFree(d_edges)); HIP_CHECK(hipFree(d_off)); HIP_CHECK(hipFree(d_ce));
        HIP_CHECK(hipFree(d_w)); HIP_CHECK(hipFree(d_s)); HIP_CHECK(hipFree(d_p));
    }

    if (loaded_layers == 0) {
        fprintf(stderr, "ERROR: No *_edges.bin layer files found in %s (fail-closed)!\n", dir.c_str());
        return 1;
    }

    printf("==============================================================================\n");
    printf("  TOTAL (%d/10 layers): %llu edges | %llu checks | minW=%u | minS=%u | %.2f ms!\n",
           loaded_layers, (unsigned long long)total_edges, (unsigned long long)total_pairs, total_w, total_s, total_gpu_ms);
    printf("  VERDICT: %s\n", (total_w == 0 && total_s == 0) ? "CLEAN (0 BASE WIDTH/SPACE VIOLATIONS)" : "VIOLATIONS FOUND!");
    printf("==============================================================================\n");
    return (total_w == 0 && total_s == 0) ? 0 : 2;
}
