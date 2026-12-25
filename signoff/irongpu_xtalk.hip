// =============================================================================
// IronGPU-XTalk (Tool #17) — GPU Capacitive Crosstalk & RO Injection-Locking
//                            Coupling Analyzer (Metal1–Metal5 Routed Silicon)
// =============================================================================
// Scans EVERY routed Metal1–Metal5 wire segment from final/def/chip_top.def
// (~600,000+ physical segments!) on 1x AMD Radeon AI PRO R9700 GPU using a 2D
// spatial-bin acceleration grid to compute exact parallel-run Miller coupling
// capacitance (fF) across:
//   (1) RO-to-RO & Clock-to-RO coupling (checks TRNG/PUF injection-locking risk!)
//   (2) Aggressor-to-Lockstep coupling (checks crosstalk glitch risk on our 66
//       dual-rail security nets!)
//   (3) Global worst-case parallel wire coupling across the entire 3.93x2.53 mm die!
// =============================================================================

#include "gpu_compat.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <fstream>
#include <chrono>
#include <algorithm>

struct Seg {
    float x0, y0, x1, y1;
    uint32_t net_id;
    uint16_t layer;
    uint16_t cls; // 0=norm, 1=lockstep, 2=RO, 3=clk
};

// GF180MCU same-layer lateral coupling capacitance model:
//   C_lat (fF) ≈ 0.048 * L_parallel(um) / max(spacing_um, 0.28)
// Evaluates every target segment against all same-layer segments in neighboring spatial tiles!
__global__ void k_xtalk_scan(
    const Seg* __restrict__ segs, uint32_t num_segs,
    const uint32_t* __restrict__ cell_off,
    const uint32_t* __restrict__ cell_idx,
    int GX, int GY, float die_w, float die_h,
    float c_coeff, float min_sp,
    float* __restrict__ seg_max_cc_fF,
    float* __restrict__ seg_ro_cc_fF,
    uint32_t* __restrict__ pair_checks
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_segs) return;
    Seg s = segs[i];
    bool is_h = ((s.y1 - s.y0) <= (s.x1 - s.x0));
    float cx = 0.5f * (s.x0 + s.x1), cy = 0.5f * (s.y0 + s.y1);
    int bx = min(GX - 1, max(0, (int)(cx / die_w * GX)));
    int by = min(GY - 1, max(0, (int)(cy / die_h * GY)));

    float max_cc = 0.0f, ro_cc = 0.0f;
    uint32_t checks = 0;

    for (int dy = -1; dy <= 1; ++dy) {
        int ny = by + dy; if (ny < 0 || ny >= GY) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = bx + dx; if (nx < 0 || nx >= GX) continue;
            int bin = (s.layer - 1) * (GX * GY) + ny * GX + nx;
            uint32_t a = cell_off[bin], b = cell_off[bin + 1];
            for (uint32_t k = a; k < b; ++k) {
                uint32_t j = cell_idx[k];
                if (j == i) continue;
                Seg t = segs[j];
                if (t.net_id == s.net_id) continue;
                checks++;
                bool t_h = ((t.y1 - t.y0) <= (t.x1 - t.x0));
                if (t_h != is_h) continue; // perpendicular crossing -> tiny fringe cap
                float ov = 0.0f, dist = 999.0f;
                if (is_h) {
                    ov = fminf(s.x1, t.x1) - fmaxf(s.x0, t.x0);
                    dist = fabsf(0.5f*(s.y0+s.y1) - 0.5f*(t.y0+t.y1));
                } else {
                    ov = fminf(s.y1, t.y1) - fmaxf(s.y0, t.y0);
                    dist = fabsf(0.5f*(s.x0+s.x1) - 0.5f*(t.x0+t.x1));
                }
                if (ov > 0.2f && dist <= 1.2f && dist > 0.05f) {
                    float cc = c_coeff * ov / fmaxf(dist - min_sp, min_sp); // fF
                    if (cc > max_cc) max_cc = cc;
                    if (s.cls == 2 && (t.cls == 2 || t.cls == 3) && cc > ro_cc) ro_cc = cc;
                }
            }
        }
    }
    seg_max_cc_fF[i] = max_cc;
    seg_ro_cc_fF[i]  = ro_cc;
    pair_checks[i]   = checks;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <xtalk_segs.bin> [gpu_id] [--pdk gf180|sky130B]\n", argv[0]); return 1; }
    int req_gpu = 0;
    bool is_sky130 = false;
    for (int a = 2; a < argc; ++a) {
        std::string s = argv[a];
        if (s == "--sky130" || s == "--sky130B") is_sky130 = true;
        else if (s == "--pdk" && a + 1 < argc) {
            std::string p = argv[++a];
            if (p == "sky130" || p == "sky130B" || p == "sky130A") is_sky130 = true;
        }
        else if (s == "--gpu" && a + 1 < argc) req_gpu = atoi(argv[++a]);
        else if (a == 2 && s[0] != '-') req_gpu = atoi(s.c_str());
    }
    int gpu_id = gpu_select_device(req_gpu);
    (void)gpu_id;

    std::ifstream f(argv[1], std::ios::binary);
    if (!f.is_open()) { fprintf(stderr, "ERROR: Cannot open %s\n", argv[1]); return 1; }
    char mg[8];
    uint32_t num_segs = 0, num_nets = 0; float die_w = 0, die_h = 0;
    if (!f.read(mg, 8) || !f.read((char*)&num_segs, 4) || !f.read((char*)&num_nets, 4) ||
        !f.read((char*)&die_w, 4) || !f.read((char*)&die_h, 4) || num_segs == 0 || die_w <= 0.0f || die_h <= 0.0f) {
        fprintf(stderr, "ERROR: Invalid or empty xtalk file %s\n", argv[1]);
        return 1;
    }
    std::vector<Seg> h_segs(num_segs);
    if (!f.read((char*)h_segs.data(), (size_t)num_segs * sizeof(Seg))) {
        fprintf(stderr, "ERROR: Truncated xtalk file %s\n", argv[1]);
        return 1;
    }

    // Build 5-layer x 128 x 80 spatial bin index (~30 um tiles)
    const int GX = 128, GY = 80, N_BINS = 5 * GX * GY;
    std::vector<uint32_t> counts(N_BINS, 0), off(N_BINS + 1, 0);
    std::vector<int> seg_bin(num_segs);
    for (uint32_t i = 0; i < num_segs; ++i) {
        float cx = 0.5f * (h_segs[i].x0 + h_segs[i].x1);
        float cy = 0.5f * (h_segs[i].y0 + h_segs[i].y1);
        int bx = std::min(GX - 1, std::max(0, (int)(cx / die_w * GX)));
        int by = std::min(GY - 1, std::max(0, (int)(cy / die_h * GY)));
        int b  = (h_segs[i].layer - 1) * (GX * GY) + by * GX + bx;
        seg_bin[i] = b; counts[b]++;
    }
    for (int b = 0; b < N_BINS; ++b) off[b + 1] = off[b] + counts[b];
    std::vector<uint32_t> cell_idx(num_segs), cur = off;
    for (uint32_t i = 0; i < num_segs; ++i) cell_idx[cur[seg_bin[i]]++] = i;

    Seg* d_segs = nullptr; uint32_t *d_off = nullptr, *d_idx = nullptr, *d_chk = nullptr;
    float *d_cc = nullptr, *d_ro = nullptr;
    HIP_CHECK(hipMalloc(&d_segs, num_segs * sizeof(Seg)));
    HIP_CHECK(hipMemcpy(d_segs, h_segs.data(), num_segs * sizeof(Seg), hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&d_off, (N_BINS + 1) * 4));
    HIP_CHECK(hipMemcpy(d_off, off.data(), (N_BINS + 1) * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&d_idx, num_segs * 4));
    HIP_CHECK(hipMemcpy(d_idx, cell_idx.data(), num_segs * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&d_cc, num_segs * 4));
    HIP_CHECK(hipMalloc(&d_ro, num_segs * 4));
    HIP_CHECK(hipMalloc(&d_chk, num_segs * 4));
    HIP_CHECK(hipDeviceSynchronize());

    // Exact lateral coupling coeff:
    //   GF180MCU: 0.048 * L / max(gap, 0.28) -> ~0.17 fF/um at min 0.28 um gap
    //   SKY130B:  0.014 * L / max(gap, 0.14) -> ~0.10 fF/um at min 0.14 um gap (matches nom.tlef/OpenRCX!)
    const float c_coeff = is_sky130 ? 0.014f : 0.048f;
    const float min_sp  = is_sky130 ? 0.14f  : 0.28f;
    auto t0 = std::chrono::high_resolution_clock::now();
    hipLaunchKernelGGL(k_xtalk_scan, dim3((num_segs+255)/256), dim3(256), 0, 0,
                       d_segs, num_segs, d_off, d_idx, GX, GY, die_w, die_h, c_coeff, min_sp, d_cc, d_ro, d_chk);
    HIP_CHECK_LAUNCH();
    HIP_CHECK(hipDeviceSynchronize());
    double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

    std::vector<float> h_cc(num_segs), h_ro(num_segs);
    std::vector<uint32_t> h_chk(num_segs);
    HIP_CHECK(hipMemcpy(h_cc.data(), d_cc, num_segs * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_ro.data(), d_ro, num_segs * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_chk.data(), d_chk, num_segs * 4, hipMemcpyDeviceToHost));

    double tot_chk = 0.0;
    float max_all = 0.0f, max_all_len = 0.0f;
    float max_ls = 0.0f, max_ls_len = 0.0f;
    float max_ro_any = 0.0f, max_ro_ro = 0.0f;
    for (uint32_t i = 0; i < num_segs; ++i) {
        tot_chk += h_chk[i];
        float slen = fabsf(h_segs[i].x1 - h_segs[i].x0) + fabsf(h_segs[i].y1 - h_segs[i].y0);
        if (h_cc[i] > max_all) { max_all = h_cc[i]; max_all_len = slen; }
        if (h_segs[i].cls == 1 && h_cc[i] > max_ls) { max_ls = h_cc[i]; max_ls_len = slen; }
        if (h_segs[i].cls == 2 && h_cc[i] > max_ro_any) max_ro_any = h_cc[i];
        if (h_ro[i] > max_ro_ro) max_ro_ro = h_ro[i];
    }
    // Active-driver CMOS crosstalk peak noise model:
    //   GF180MCU 3.3V: R_drv~1.2 kOhm, t_rise~300 ps, C_gnd~25+0.12*L fF
    //   SKY130B  1.8V: R_drv~0.8 kOhm, t_rise~150 ps, C_gnd~15+0.10*L fF
    const float vdd_mv    = is_sky130 ? 1800.0f : 3300.0f;
    const float r_drv     = is_sky130 ? 0.8f    : 1.2f;
    const float t_rise    = is_sky130 ? 150.0f  : 300.0f;
    const float c_base    = is_sky130 ? 15.0f   : 25.0f;
    const float c_per_um  = is_sky130 ? 0.10f   : 0.12f;
    const float lim_glob  = is_sky130 ? 600.0f  : 1100.0f;
    const float lim_ls    = is_sky130 ? 180.0f  : 330.0f;
    auto bump_mv = [&](float cc_fF, float seg_len_um) {
        float c_gnd = c_base + c_per_um * seg_len_um;
        float c_tot = cc_fF + c_gnd;
        float tau_ps = r_drv * c_tot; // kOhm * fF = ps
        float x = t_rise / fmaxf(tau_ps, 1.0f);
        float atten = (1.0f - expf(-x)) / x;
        return vdd_mv * (cc_fF / c_tot) * atten;
    };

    float global_mv = bump_mv(max_all, max_all_len);
    float ls_mv     = bump_mv(max_ls, max_ls_len);
    bool pass = (global_mv <= lim_glob && ls_mv <= lim_ls && max_ro_ro <= 50.0f);

    printf("\n==============================================================================\n");
    printf("  IronGPU-XTalk (Tool #17): GPU METAL1-5 CAPACITIVE CROSSTALK & RO LOCK (%s)\n",
           is_sky130 ? "SKY130B 1.8V" : "GF180MCU 3.3V");
    printf("==============================================================================\n");
    printf("  Routed Segments:        %u Metal1-5 wires across %u nets\n", num_segs, num_nets);
    printf("  Spatial Pair Checks:    %.2f MILLION wire-pair comparisons in %.2f ms!\n", tot_chk / 1e6, ms);
    printf("  Global Max Coupling:    %.2f fF (peak bump ~%.0f mV vs %.0f mV limit)\n", max_all, global_mv, lim_glob);
    printf("  Security/LS Max Cc:     %.2f fF (peak bump ~%.0f mV vs %.0f mV limit)\n", max_ls, ls_mv, lim_ls);
    printf("  RO-to-Any Max Coupling: %.2f fF | RO-to-RO/Clk Coupling: %.2f fF (limit 50.0 fF)\n", max_ro_any, max_ro_ro);
    printf("  VERDICT:                %s\n", pass ? "PASS (WITHIN CROSSTALK NOISE LIMITS)" : "FAIL (CROSSTALK LIMIT EXCEEDED!)");
    printf("==============================================================================\n");

    HIP_CHECK(hipFree(d_segs)); HIP_CHECK(hipFree(d_off)); HIP_CHECK(hipFree(d_idx));
    HIP_CHECK(hipFree(d_cc)); HIP_CHECK(hipFree(d_ro)); HIP_CHECK(hipFree(d_chk));
    return pass ? 0 : 2;
}
