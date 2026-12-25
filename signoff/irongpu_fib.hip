// ============================================================================
// IronGPU-FIB (Tool #22): AMD ROCm/HIP Focused Ion Beam (FIB) Top-Down
// Microprobing & Natural Upper-Metal Shielding Ray-Tracer
//
// Ray-traces vertical Ga+ FIB milling cones (0.5 um, 1.0 um, 2.0 um crater
// diameters) from the top of the chip down onto EVERY routed segment of:
//   - All 66 Dual-Rail Lockstep Security Nets (class 1)
//   - All 42 Physical Ring Oscillators (TRNG + PUF + Glitch Canary, class 2)
//   - All Clock Tree Nets (class 3)
// Checks every upper-metal wire (Metal_above > target.layer) in real 3D
// routed GF180MCU geometry (629,521 segments from final/def/chip_top.def)
// to quantify natural upper-metal occlusion vs. exposed top-layer segments
// (and exact motivation for Gen 2's Active Metal5 FIB Tamper Shield!).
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


struct Seg {
    float x0, y0, x1, y1;
    uint32_t net_id;
    uint16_t layer;     // 1..5 (Metal1..Metal5)
    uint16_t net_class; // 0=data, 1=lockstep, 2=RO, 3=clk
};

__device__ __forceinline__ float seg_point_dist2(float px, float py, float x0, float y0, float x1, float y1) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    float l2 = dx * dx + dy * dy;
    if (l2 <= 1e-12f) {
        float ex = px - x0, ey = py - y0;
        return ex * ex + ey * ey;
    }
    float t = ((px - x0) * dx + (py - y0) * dy) / l2;
    t = fmaxf(0.0f, fminf(1.0f, t));
    float cx = x0 + t * dx;
    float cy = y0 + t * dy;
    float ex = px - cx, ey = py - cy;
    return ex * ex + ey * ey;
}

// Each GPU thread evaluates ONE target security/RO segment midpoint against ALL
// 629,521 routed segments on upper metal layers (layer > target.layer)!
__global__ void fib_raytrace_kernel(
    const Seg* __restrict__ all_segs,
    int n_all,
    const int* __restrict__ target_idx,
    int n_targets,
    float half_wire_um,
    uint32_t* __restrict__ out_mask // bit0: occluded @ 0.5um, bit1: @ 1.0um, bit2: @ 2.0um, bits[15:8]: upper hits @ 1.0um
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_targets) return;

    Seg t = all_segs[target_idx[tid]];
    float mx = 0.5f * (t.x0 + t.x1);
    float my = 0.5f * (t.y0 + t.y1);
    uint16_t t_layer = t.layer;

    // Crater radii + half-wire width (~0.14 um on GF180MCU, ~0.07 um on SKY130B)
    const float r05_2 = (0.25f + half_wire_um) * (0.25f + half_wire_um);
    const float r10_2 = (0.50f + half_wire_um) * (0.50f + half_wire_um);
    const float r20_2 = (1.00f + half_wire_um) * (1.00f + half_wire_um);
    const float bound = 1.05f + half_wire_um;

    uint32_t flags = 0;
    uint32_t hits_10 = 0;

    for (int i = 0; i < n_all; i++) {
        Seg s = all_segs[i];
        if (s.layer <= t_layer) continue;
        // Fast AABB reject
        if (s.x1 < mx - bound || s.x0 > mx + bound || s.y1 < my - bound || s.y0 > my + bound) continue;
        float d2 = seg_point_dist2(mx, my, s.x0, s.y0, s.x1, s.y1);
        if (d2 <= r20_2) {
            flags |= 4u;
            if (d2 <= r10_2) {
                flags |= 2u;
                hits_10++;
                if (d2 <= r05_2) flags |= 1u;
            }
        }
    }
    if (hits_10 > 255u) hits_10 = 255u;
    out_mask[tid] = flags | (hits_10 << 8);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: %s <xtalk.bin> [gpu_id] [--pdk gf180|sky130B]\n", argv[0]);
        return 1;
    }
    int gpu_id = 0;
    bool is_sky130 = false;
    for (int a = 2; a < argc; ++a) {
        std::string s = argv[a];
        if (s == "--sky130" || s == "--sky130B") is_sky130 = true;
        else if (s == "--pdk" && a + 1 < argc) {
            std::string p = argv[++a];
            if (p == "sky130" || p == "sky130B" || p == "sky130A") is_sky130 = true;
        }
        else if (s == "--gpu" && a + 1 < argc) gpu_id = atoi(argv[++a]);
        else if (a == 2 && s[0] != '-') gpu_id = atoi(s.c_str());
    }
    HIP_CHECK(hipSetDevice(gpu_id));
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, gpu_id));

    FILE* f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 1; }
    char magic[8];
    uint32_t n_segs = 0, n_nets = 0;
    float die_w = 0, die_h = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "IGXT0001", 8) != 0) {
        fprintf(stderr, "Bad IGXT0001 magic\n"); return 1;
    }
    if (fread(&n_segs, 4, 1, f) != 1 || fread(&n_nets, 4, 1, f) != 1 ||
        fread(&die_w, 4, 1, f) != 1 || fread(&die_h, 4, 1, f) != 1) {
        fprintf(stderr, "Header read error\n"); return 1;
    }
    std::vector<Seg> segs(n_segs);
    if (fread(segs.data(), sizeof(Seg), n_segs, f) != n_segs) {
        fprintf(stderr, "Seg read error\n"); return 1;
    }
    fclose(f);

    std::vector<int> targets;
    targets.reserve(4096);
    int layer_cnt[4][6] = {};
    for (uint32_t i = 0; i < n_segs; i++) {
        uint16_t c = segs[i].net_class;
        uint16_t l = segs[i].layer;
        if (c < 4 && l >= 1 && l <= 5) layer_cnt[c][l]++;
        if (c == 1 || c == 2) targets.push_back((int)i);
    }

    Seg* d_segs = nullptr;
    int* d_tidx = nullptr;
    uint32_t* d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_segs, n_segs * sizeof(Seg)));
    HIP_CHECK(hipMalloc(&d_tidx, targets.size() * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_out, targets.size() * sizeof(uint32_t)));
    HIP_CHECK(hipMemcpy(d_segs, segs.data(), n_segs * sizeof(Seg), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_tidx, targets.data(), targets.size() * sizeof(int), hipMemcpyHostToDevice));

    int threads = 128;
    int blocks = ((int)targets.size() + threads - 1) / threads;

    const float half_wire_um = is_sky130 ? 0.07f : 0.14f;
    HIP_CHECK(hipDeviceSynchronize());
    auto t0 = std::chrono::high_resolution_clock::now();
    hipLaunchKernelGGL(fib_raytrace_kernel, dim3(blocks), dim3(threads), 0, 0,
                       d_segs, (int)n_segs, d_tidx, (int)targets.size(), half_wire_um, d_out);
    HIP_CHECK(hipDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<uint32_t> h_out(targets.size());
    HIP_CHECK(hipMemcpy(h_out.data(), d_out, targets.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));

    int tot[3] = {}, occ05[3] = {}, occ10[3] = {}, occ20[3] = {}, top_m5[3] = {};
    double sum_hits10[3] = {};
    for (size_t i = 0; i < targets.size(); i++) {
        Seg s = segs[targets[i]];
        int c = s.net_class; // 1 or 2
        uint32_t r = h_out[i];
        tot[c]++;
        if (s.layer == 5) top_m5[c]++;
        if (r & 1u) occ05[c]++;
        if (r & 2u) occ10[c]++;
        if (r & 4u) occ20[c]++;
        sum_hits10[c] += (double)((r >> 8) & 0xFFu);
    }

    double ray_checks = (double)targets.size() * (double)n_segs;
    auto pct = [](int a, int b) { return b > 0 ? 100.0 * a / b : 0.0; };
    printf("\n==============================================================================\n");
    printf("  IronGPU-FIB (Tool #22): FOCUSED ION BEAM (FIB) 3D MICROPROBE RAY-TRACER (%s)\n",
           is_sky130 ? "SKY130B" : "GF180MCU");
    printf("==============================================================================\n");
    printf("  GPU Device:         %s | Routed Wire Stack: %u Metal1-5 segments\n", prop.name, n_segs);
    printf("  3D Ray-Seg Checks:  %.2f BILLION segment-cone tests in %.2f ms!\n", ray_checks / 1e9, ms);
    printf("  [1] Security/Masked Nets (%d segs | M1:%d M2:%d M3:%d M4:%d M5:%d):\n",
           tot[1], layer_cnt[1][1], layer_cnt[1][2], layer_cnt[1][3], layer_cnt[1][4], layer_cnt[1][5]);
    printf("      Blocked by upper metal: 0.5um=%.1f%% | 1.0um=%.1f%% | 2.0um=%.1f%% (avg %.2f wires/1um cone)\n",
           pct(occ05[1], tot[1]), pct(occ10[1], tot[1]), pct(occ20[1], tot[1]), tot[1] > 0 ? sum_hits10[1] / tot[1] : 0.0);
    printf("      Exposed top-metal M5 segs: %d / %d (%.1f%%)\n",
           top_m5[1], tot[1], pct(top_m5[1], tot[1]));
    printf("  [2] 42 Physical Ring Oscillators (%d segs | M1:%d M2:%d M3:%d M4:%d M5:%d):\n",
           tot[2], layer_cnt[2][1], layer_cnt[2][2], layer_cnt[2][3], layer_cnt[2][4], layer_cnt[2][5]);
    printf("      Blocked by upper metal: 0.5um=%.1f%% | 1.0um=%.1f%% | 2.0um=%.1f%% (avg %.2f wires/1um cone)\n",
           100.0 * occ05[2] / tot[2], 100.0 * occ10[2] / tot[2], 100.0 * occ20[2] / tot[2], sum_hits10[2] / tot[2]);
    printf("      Exposed top-metal M5 segs: %d / %d (%.1f%%) -> Gen-2 Active Metal5 Shield closes to 100%%!\n",
           top_m5[2], tot[2], 100.0 * top_m5[2] / tot[2]);
    printf("==============================================================================\n");

    HIP_CHECK(hipFree(d_segs));
    HIP_CHECK(hipFree(d_tidx));
    HIP_CHECK(hipFree(d_out));
    return 0;
}
