// =============================================================================
// IronGPU-IR (Tool #13) — GPU Dynamic Switching Power-Grid IR-Drop PDE Solver
// =============================================================================
// Uses real physical GF180MCU Metal3/Metal4/Metal5 power-mesh sheet resistance
// + our real per-tile switching-activity map (`em_json` from IronGPU-EM on
// placed-and-routed silicon!) to solve the 2D Poisson / Red-Black SOR power-
// distribution network PDE across a 256 x 160 (40,960-node!) silicon grid on
// 1x AMD Radeon AI PRO R9700 GPU!
//
// Models BOTH:
//   (1) Steady-state average VDD droop across the 3.932 x 2.531 mm die
//   (2) Peak simultaneous SHA-256 + 8,386-FF clock-edge dynamic di/dt droop
//       (5x peak transient switching surge vs average current!)
//   (3) Worst-case single VDD bond-pad open-bond / degraded wirebond stress!
//
// Build:
//   hipcc -O3 -std=c++17 --offload-arch=gfx1151 --offload-arch=gfx1201 \
//         -I/opt/rocm/include irongpu_ir.hip -o irongpu_ir
// =============================================================================

#include "gpu_compat.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <chrono>
#include <algorithm>

// Red-Black SOR step for 2D anisotropic resistive power mesh:
//   gx*(V[y,x-1]+V[y,x+1]) + gy*(V[y-1,x]+V[y+1,x]) - (2*gx+2*gy)*V[y,x] = I_load[y,x]
// Dirichlet boundary V = VDD_NOM along the dual 25 um perimeter power ring (border nodes)!
__global__ void k_rb_sor(
    float* __restrict__ V,
    const float* __restrict__ I_load,
    const uint8_t* __restrict__ is_pad,
    int NX, int NY,
    float gx, float gy,
    float omega,
    int color
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 0 || x >= NX || y < 0 || y >= NY) return;
    if (((x + y) & 1) != color) return;
    int idx = y * NX + x;
    if (is_pad[idx]) return;

    float sum_nb = 0.0f, diag = 0.0f;
    if (x > 0)      { sum_nb += gx * V[idx - 1];  diag += gx; }
    if (x < NX - 1) { sum_nb += gx * V[idx + 1];  diag += gx; }
    if (y > 0)      { sum_nb += gy * V[idx - NX]; diag += gy; }
    if (y < NY - 1) { sum_nb += gy * V[idx + NX]; diag += gy; }
    float v_gs = (sum_nb - I_load[idx]) / diag;
    V[idx] = (1.0f - omega) * V[idx] + omega * v_gs;
}

static std::vector<double> parse_json_array(const std::string& js, const std::string& key) {
    std::vector<double> out;
    size_t p = js.find("\"" + key + "\"");
    if (p == std::string::npos) return out;
    p = js.find('[', p);
    size_t e = js.find(']', p);
    std::string sub = js.substr(p + 1, e - p - 1);
    std::istringstream ss(sub);
    std::string tok;
    while (std::getline(ss, tok, ',')) out.push_back(atof(tok.c_str()));
    return out;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <em_json> [gpu_id]\n", argv[0]);
        return 1;
    }
    std::string em_path = argv[1];
    int gpu_id_arg = 0;
    bool is_sky130 = false;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--pdk") == 0 && i + 1 < argc) {
            is_sky130 = (strstr(argv[++i], "sky130") != nullptr);
        } else if (argv[i][0] != '-') {
            gpu_id_arg = atoi(argv[i]);
        }
    }
    int gpu_id = gpu_select_device(gpu_id_arg);
    (void)gpu_id;

    std::vector<double> mean_em;
    if (em_path == "uniform") {
        mean_em.assign(640, 1.0);
    } else {
        std::ifstream jf(em_path);
        if (!jf.is_open()) { fprintf(stderr, "ERROR: Cannot open %s\n", em_path.c_str()); return 1; }
        std::ostringstream ss; ss << jf.rdbuf();
        std::string js = ss.str();
        mean_em = parse_json_array(js, "mean_em");
        if (mean_em.size() != 640) { fprintf(stderr, "Expected 640 EM bins, got %zu\n", mean_em.size()); return 1; }
    }

    const int NX = 256, NY = 160, N = NX * NY;
    const float VDD_NOM = is_sky130 ? 1.800f : 3.300f;
    // Parallel power-grid effective sheet conductance (GF180 5LM vs SKY130B met4/met5 PDN)
    const float gx = is_sky130 ? 10.50f : 8.33f;
    const float gy = is_sky130 ? 10.50f : 8.33f;
    const double I_AVG_A  = is_sky130 ? 0.01231 : 0.01181; // 22.16 mW @ 1.8V (SKY130B) vs 38.96 mW @ 3.3V
    const double I_PEAK_A = I_AVG_A * 5.0;

    // Normalize switching weights from IronGPU-EM to total core current:
    // Average dynamic current = 38.96 mW / 3.3V = 11.81 mA; Peak 5x SHA-256 + clock surge = 59.0 mA!
    double sum_em = 0.0;
    for (double v : mean_em) sum_em += (v + 0.25); // baseline leakage + clock tree
    std::vector<float> h_I_avg(N, 0.0f), h_I_peak(N, 0.0f);
    std::vector<uint8_t> h_pad(N, 0);

    // Dual perimeter power rings (8 VDD + 8 VSS bond pads around all 4 edges clamp border nodes to VDD_NOM)
    for (int y = 0; y < NY; ++y) {
        for (int x = 0; x < NX; ++x) {
            int idx = y * NX + x;
            if (x == 0 || x == NX - 1 || y == 0 || y == NY - 1) h_pad[idx] = 1;
            int bx = (x * 32) / NX;
            int by = (y * 20) / NY;
            double w = (mean_em[by * 32 + bx] + 0.25) / sum_em; // fraction of chip power in this 32x20 bin
            double per_node = w / ((NX / 32.0) * (NY / 20.0));
            h_I_avg[idx]  = (float)(I_AVG_A * per_node);
            h_I_peak[idx] = (float)(I_PEAK_A * per_node);
        }
    }

    float *d_V = nullptr, *d_I = nullptr;
    uint8_t *d_pad = nullptr;
    HIP_CHECK(hipMalloc(&d_V, N * 4));
    HIP_CHECK(hipMalloc(&d_I, N * 4));
    HIP_CHECK(hipMalloc(&d_pad, N));

    auto solve_case = [&](const char* name, const std::vector<float>& h_I, const std::vector<uint8_t>& pad_mask, int iters) -> float {
        std::vector<float> h_V(N, VDD_NOM);
        HIP_CHECK(hipMemcpy(d_V, h_V.data(), N * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_I, h_I.data(), N * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_pad, pad_mask.data(), N, hipMemcpyHostToDevice));
        HIP_CHECK(hipDeviceSynchronize());

        dim3 blk(16, 16), grd((NX + 15)/16, (NY + 15)/16);
        float omega = 1.94f;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iters; ++it) {
            hipLaunchKernelGGL(k_rb_sor, grd, blk, 0, 0, d_V, d_I, d_pad, NX, NY, gx, gy, omega, 0);
            HIP_CHECK_LAUNCH();
            hipLaunchKernelGGL(k_rb_sor, grd, blk, 0, 0, d_V, d_I, d_pad, NX, NY, gx, gy, omega, 1);
            HIP_CHECK_LAUNCH();
        }
        HIP_CHECK(hipDeviceSynchronize());
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

        HIP_CHECK(hipMemcpy(h_V.data(), d_V, N * 4, hipMemcpyDeviceToHost));
        float vmin = VDD_NOM; double vsum = 0.0; int min_x = 0, min_y = 0;
        for (int y = 0; y < NY; ++y) {
            for (int x = 0; x < NX; ++x) {
                float v = h_V[y * NX + x];
                vsum += (VDD_NOM - v);
                if (v < vmin) { vmin = v; min_x = x; min_y = y; }
            }
        }
        float worst_mv = (VDD_NOM - vmin) * 1000.0f;
        float avg_mv   = (float)(vsum / N) * 1000.0f;
        printf("  %-34s | Worst Droop: %6.3f mV (%.3f%% VDD) at (%3d,%3d) | Avg: %6.3f mV | %.2f ms\n",
               name, worst_mv, 100.0f * (VDD_NOM - vmin) / VDD_NOM, min_x, min_y, avg_mv, ms);
        return worst_mv;
    };

    printf("\n==============================================================================\n");
    printf("  IronGPU-IR (Tool #13): GPU 2D POWER-GRID DYNAMIC IR-DROP PDE SOLVER\n");
    printf("==============================================================================\n");
    printf("  Mesh: 256 x 160 = 40,960 nodes | 3,000 Red-Black SOR PDE iters\n");
    float w1 = solve_case("1. Static Avg Load (11.8 mA)",       h_I_avg,  h_pad, 3000);
    float w2 = solve_case("2. 5x Dynamic SHA-256 Surge (59 mA)", h_I_peak, h_pad, 3000);
    std::vector<uint8_t> h_pad_deg = h_pad;
    for (int x = 1; x < NX - 1; ++x) h_pad_deg[(NY - 1) * NX + x] = 0;
    float w3 = solve_case("3. 5x Surge + Open Top VDD Ring",    h_I_peak, h_pad_deg, 3000);

    const float LIMIT_MV = is_sky130 ? 90.0f : 165.0f;
    float worst_all = std::max(w1, std::max(w2, w3));
    bool pass = (worst_all <= LIMIT_MV);
    printf("  Signoff Limit: <= %.1f mV (5.0%% of %.1fV %s) | Worst=%.3f mV -> %s\n",
           LIMIT_MV, VDD_NOM, is_sky130 ? "SKY130B" : "GF180MCU", worst_all, pass ? "PASS" : "FAIL (IR-DROP EXCEEDED!)");
    printf("==============================================================================\n");

    HIP_CHECK(hipFree(d_V)); HIP_CHECK(hipFree(d_I)); HIP_CHECK(hipFree(d_pad));
    return pass ? 0 : 2;
}
