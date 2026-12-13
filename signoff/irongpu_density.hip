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
    float min_global_pct;
    float max_global_pct;
    float min_win_pct;
    float max_win_pct;
};

// Official GF180MCU (gf180mcuD) density.rb rules:
//   DCF.1b / DCF.1d: COMP (+ dummy COMP) global 25%..70%
//   PL.8:            Poly2 global >= 14%
//   M1.4..M4.4, MT.3: Metal1..Metal5 global >= 30%
static const int NUM_DENS = 7;
static const DensitySpec GF180_DENS[NUM_DENS] = {
    {"COMP",   25.0f, 70.0f,  0.0f, 95.0f},
    {"Poly2",  14.0f, 80.0f,  0.0f, 95.0f},
    {"Metal1", 30.0f, 85.0f,  5.0f, 95.0f},
    {"Metal2", 30.0f, 85.0f,  5.0f, 95.0f},
    {"Metal3", 30.0f, 85.0f,  5.0f, 95.0f},
    {"Metal4", 30.0f, 85.0f,  5.0f, 95.0f},
    {"Metal5", 30.0f, 85.0f,  5.0f, 95.0f},
};

// Kernel 1: Exact Green's-Theorem edge rasterization (horizontal + diagonal trapezoids!)
// + block-reduced analytical Shoelace area!
__global__ void greens_edges_kernel(
    const Edge* __restrict__ edges,
    uint32_t n_edges,
    int32_t dx0, int32_t dy0,
    int W, int H,
    float* __restrict__ pixel_frac, // [H * W]
    float* __restrict__ col_delta,  // [(H+1) * W]
    double* __restrict__ block_areas
) {
    __shared__ double s_area[256];
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    double shoelace = 0.0;

    if (i < n_edges) {
        Edge e = edges[i];
        double ax0 = (double)((int64_t)e.x0 - dx0) * 1e-3;
        double ay0 = (double)((int64_t)e.y0 - dy0) * 1e-3;
        double ax1 = (double)((int64_t)e.x1 - dx0) * 1e-3;
        double ay1 = (double)((int64_t)e.y1 - dy0) * 1e-3;
        shoelace = 0.5 * (ax0 * ay1 - ax1 * ay0);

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

    s_area[threadIdx.x] = shoelace;
    __syncthreads();
    for (uint32_t stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_area[threadIdx.x] += s_area[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) block_areas[blockIdx.x] = s_area[0];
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
        printf("Usage: %s <edges_dir> [gpu_id]\n", argv[0]);
        return 1;
    }
    std::string dir = argv[1];
    int gpu_id = gpu_select_device((argc >= 3) ? atoi(argv[2]) : 0);
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, gpu_id));

    printf("==============================================================================\n");
    printf("  IronGPU-Density v2: EXACT GREEN'S-THEOREM GPU CMP DENSITY (DIAG-SAFE)\n");
    printf("  Device %d: %s\n", gpu_id, prop.name);
    printf("==============================================================================\n");

    double total_ms = 0.0;
    int fails = 0;
    int loaded_layers = 0;

    for (int li = 0; li < NUM_DENS; ++li) {
        const DensitySpec& S = GF180_DENS[li];
        std::string path = dir + "/" + S.name + "_edges.bin";
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) continue;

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
        double exact_die_area = ((double)((int64_t)dx1 - dx0) * 1e-3) * ((double)((int64_t)dy1 - dy0) * 1e-3);

        if (n_edges == 0) {
            fails++;
            printf("  %-6s | Exact Global=  0.0000%% (>=%.0f%% FAIL) | 0 edges\n", S.name, S.min_global_pct);
            continue;
        }

        int win_um = 400, step_um = 200;
        int nx = (W <= win_um) ? 1 : ((W - win_um + step_um - 1) / step_um + 1);
        int ny = (H <= win_um) ? 1 : ((H - win_um + step_um - 1) / step_um + 1);
        uint32_t n_blocks = (n_edges + 255) / 256;

        Edge* d_edges = nullptr;
        float *d_pf = nullptr, *d_cd = nullptr, *d_grid = nullptr, *d_wp = nullptr;
        double *d_sat = nullptr, *d_ba = nullptr;

        HIP_CHECK(hipMalloc(&d_edges, edges.size() * sizeof(Edge)));
        HIP_CHECK(hipMalloc(&d_pf, (size_t)W * (size_t)H * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_cd, (size_t)W * (size_t)(H + 1) * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_grid, (size_t)W * (size_t)H * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_sat, (size_t)(W + 1) * (size_t)(H + 1) * sizeof(double)));
        HIP_CHECK(hipMalloc(&d_wp, (size_t)nx * (size_t)ny * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_ba, (size_t)n_blocks * sizeof(double)));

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

        std::vector<double> h_ba(n_blocks);
        HIP_CHECK(hipMemcpy(h_ba.data(), d_ba, (size_t)n_blocks * sizeof(double), hipMemcpyDeviceToHost));
        double h_exact_area = 0.0;
        for (double v : h_ba) h_exact_area += v;
        double exact_pct = 100.0 * h_exact_area / exact_die_area;

        std::vector<float> h_wp((size_t)nx * (size_t)ny);
        HIP_CHECK(hipMemcpy(h_wp.data(), d_wp, h_wp.size() * sizeof(float), hipMemcpyDeviceToHost));
        float min_w = 100.0f, max_w = 0.0f;
        for (float v : h_wp) { if (v < min_w) min_w = v; if (v > max_w) max_w = v; }

        bool ok_glob = (exact_pct >= S.min_global_pct && exact_pct <= S.max_global_pct);
        bool ok_win  = (min_w >= S.min_win_pct && max_w <= S.max_win_pct);
        bool ok = ok_glob && ok_win;
        if (!ok) fails++;
        printf("  %-6s | Exact Global=%8.4f%% ([%.0f..%.0f]%% %s) | 400x400um (%3d wins): %5.2f%%..%5.2f%% ([%.0f..%.0f]%%) | %5.2f ms\n",
               S.name, exact_pct, S.min_global_pct, S.max_global_pct, ok ? "PASS" : "FAIL",
               nx * ny, min_w, max_w, S.min_win_pct, S.max_win_pct, ms);

        total_ms += ms;
        HIP_CHECK(hipFree(d_edges)); HIP_CHECK(hipFree(d_pf)); HIP_CHECK(hipFree(d_cd));
        HIP_CHECK(hipFree(d_grid)); HIP_CHECK(hipFree(d_sat)); HIP_CHECK(hipFree(d_wp)); HIP_CHECK(hipFree(d_ba));
    }

    if (loaded_layers == 0) {
        fprintf(stderr, "ERROR: No density *_edges.bin files found in %s (fail-closed)!\n", dir.c_str());
        return 1;
    }

    printf("==============================================================================\n");
    printf("  TOTAL GPU DENSITY TIME (%d/7 layers): %.2f ms | Verdict: %s\n",
           loaded_layers, total_ms, fails == 0 ? "ALL LOADED LAYERS PASS!" : "DENSITY FAIL");
    printf("==============================================================================\n");
    return fails == 0 ? 0 : 1;
}
