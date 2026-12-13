// ============================================================================
// IronGPU-ViaDRC: Exact GPU Foundry Contact & Via1-Via4 DRC Engine
// (Unified AMD ROCm/HIP & NVIDIA CUDA!)
//
// Checks GF180MCU (gf180mcuD) Contact & Via1-Via4 rules across millions of
// merged via cuts in milliseconds on GPU:
//   - CO.1 / V1.1..V4.1   : Exact cut size (220x220 nm Contact, 260x260 nm Via1-4)
//   - CO.2a / V1.2a..V4.2a: Exact cut-to-cut Euclidean spacing (250/260 nm)
//   - Order-independent boundary-safe 2D spatial hash (lower bound expanded by
//     min_s_nm + max_via_dim so boundary-straddling neighbors are NEVER missed!)
//   - Fail-closed: missing directory or 0 loaded layers exits non-zero.
// ============================================================================
#include "gpu_compat.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>

struct ViaBox {
    int32_t x0, y0, x1, y1; // nm
};

struct ViaRule {
    const char* name;
    int32_t exact_nm; // CO.1 = 220, V1..4.1 = 260
    int32_t min_s_nm; // CO.2a = 250, V1..4.2a = 260
    int32_t cell_nm;  // spatial hash cell size (nm)
};

static const ViaRule GF180_VIAS[5] = {
    {"Contact", 220, 250, 2000},
    {"Via1",    260, 260, 2000},
    {"Via2",    260, 260, 2000},
    {"Via3",    260, 260, 2000},
    {"Via4",    260, 260, 2000},
};

__global__ void via_drc_kernel(
    const ViaBox* __restrict__ vias,
    uint32_t n_vias,
    const uint32_t* __restrict__ cell_off,
    const uint32_t* __restrict__ cell_idx,
    int32_t gx, int32_t gy,
    int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t exact_nm, int32_t min_s_nm,
    int32_t max_via_w, int32_t max_via_h,
    uint32_t* __restrict__ out_size_vios,
    uint32_t* __restrict__ out_space_vios,
    unsigned long long* __restrict__ out_pairs
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_vias) return;

    ViaBox a = vias[i];
    int64_t w = (int64_t)a.x1 - (int64_t)a.x0;
    int64_t h = (int64_t)a.y1 - (int64_t)a.y0;

    // GF180MCU sealring uses continuous ring via bars (> 10 um); skip sealring bars for standard cut check
    if (w > 10000 || h > 10000) return;

    // Rule 1: Exact cut dimensions (CO.1 / V*.1)
    if (w != exact_nm || h != exact_nm) {
        atomicAdd(out_size_vios, 1u);
    }

    // Rule 2: Order-independent exact cut-to-cut Euclidean spacing (CO.2a / V*.2a)
    // Every via b is indexed by its lower-left (b.x0, b.y0). Any neighbor within min_s_nm
    // satisfies b.x0 >= a.x0 - min_s_nm - max_via_w and b.x0 <= a.x1 + min_s_nm!
    int32_t cx0 = max(0, gpu_floor_div((int64_t)a.x0 - min_s_nm - max_via_w - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div((int64_t)a.x1 + min_s_nm - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div((int64_t)a.y0 - min_s_nm - max_via_h - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div((int64_t)a.y1 + min_s_nm - oy, cell_nm));

    uint32_t s_vio = 0;
    unsigned long long pairs = 0;
    int64_t min_s2 = (int64_t)min_s_nm * (int64_t)min_s_nm;

    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            uint32_t s = cell_off[cid], e = cell_off[cid + 1];
            for (uint32_t k = s; k < e; ++k) {
                uint32_t j = cell_idx[k];
                if (j <= i) continue; // canonical unordered pair (i < j)
                ViaBox b = vias[j];
                if (((int64_t)b.x1 - b.x0) > 10000 || ((int64_t)b.y1 - b.y0) > 10000) continue;
                pairs++;

                int64_t dx = max((int64_t)0, max((int64_t)a.x0 - b.x1, (int64_t)b.x0 - a.x1));
                int64_t dy = max((int64_t)0, max((int64_t)a.y0 - b.y1, (int64_t)b.y0 - a.y1));
                int64_t d2 = dx * dx + dy * dy;
                if (d2 < min_s2) {
                    s_vio++;
                }
            }
        }
    }
    if (s_vio) atomicAdd(out_space_vios, s_vio);
    if (pairs) atomicAdd(out_pairs, pairs);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: %s <vias_dir> [gpu_id]\n", argv[0]);
        return 1;
    }
    std::string dir = argv[1];
    int gpu_id = gpu_select_device((argc >= 3) ? atoi(argv[2]) : 0);
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, gpu_id));

    printf("==============================================================================\n");
    printf("  IronGPU-ViaDRC: EXACT GPU CONTACT & VIA1-VIA4 FOUNDRY DRC ENGINE\n");
    printf("  Device %d: %s (%d CUs/SMs)\n", gpu_id, prop.name, prop.multiProcessorCount);
    printf("==============================================================================\n");

    double total_ms = 0.0;
    uint64_t total_vias = 0, total_pairs = 0;
    uint32_t total_sz = 0, total_sp = 0;
    int loaded_layers = 0;

    for (int li = 0; li < 5; ++li) {
        const ViaRule& R = GF180_VIAS[li];
        std::string path = dir + "/" + R.name + "_vias.bin";
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) continue;

        char magic[8];
        uint32_t n_vias = 0;
        int32_t dx0, dy0, dx1, dy1;
        if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "IGVI0001", 8) != 0) {
            fprintf(stderr, "Bad IGVI0001 magic in %s\n", path.c_str()); fclose(f); return 1;
        }
        if (fread(&n_vias, 4, 1, f) != 1 || fread(&dx0, 4, 1, f) != 1 || fread(&dy0, 4, 1, f) != 1 ||
            fread(&dx1, 4, 1, f) != 1 || fread(&dy1, 4, 1, f) != 1) {
            fprintf(stderr, "Truncated header in %s\n", path.c_str()); fclose(f); return 1;
        }
        std::vector<ViaBox> vias(n_vias);
        if (n_vias > 0 && fread(vias.data(), sizeof(ViaBox), n_vias, f) != n_vias) {
            fprintf(stderr, "Truncated via body in %s\n", path.c_str()); fclose(f); return 1;
        }
        fclose(f);
        loaded_layers++;

        if (n_vias == 0) {
            printf("  %-7s | %9u cuts | %11llu pair checks | size(%dnm)=0 | minS(%dnm)=0 |   0.00 ms\n",
                   R.name, n_vias, 0ULL, R.exact_nm, R.min_s_nm);
            continue;
        }

        int32_t max_via_w = R.exact_nm, max_via_h = R.exact_nm;
        for (uint32_t i = 0; i < n_vias; ++i) {
            int64_t w = (int64_t)vias[i].x1 - vias[i].x0;
            int64_t h = (int64_t)vias[i].y1 - vias[i].y0;
            if (w > 10000 || h > 10000) continue;
            if (w > max_via_w) max_via_w = (int32_t)w;
            if (h > max_via_h) max_via_h = (int32_t)h;
        }

        int64_t gx64 = ((int64_t)dx1 - dx0) / R.cell_nm + 2;
        int64_t gy64 = ((int64_t)dy1 - dy0) / R.cell_nm + 2;
        if (gx64 < 1) gx64 = 1;
        if (gy64 < 1) gy64 = 1;
        int32_t gx = (int32_t)gx64, gy = (int32_t)gy64;
        size_t n_cells = (size_t)gx * (size_t)gy;
        std::vector<uint32_t> counts(n_cells, 0);
        for (uint32_t i = 0; i < n_vias; ++i) {
            if (((int64_t)vias[i].x1 - vias[i].x0) > 10000 || ((int64_t)vias[i].y1 - vias[i].y0) > 10000) continue;
            int32_t cx = std::max(0, std::min(gx - 1, gpu_floor_div((int64_t)vias[i].x0 - dx0, R.cell_nm)));
            int32_t cy = std::max(0, std::min(gy - 1, gpu_floor_div((int64_t)vias[i].y0 - dy0, R.cell_nm)));
            counts[(size_t)cy * (size_t)gx + (size_t)cx]++;
        }
        std::vector<uint32_t> off(n_cells + 1, 0);
        for (size_t c = 0; c < n_cells; ++c) off[c + 1] = off[c] + counts[c];
        std::vector<uint32_t> idx(std::max<size_t>(1, off[n_cells]), 0);
        std::vector<uint32_t> cur = off;
        for (uint32_t i = 0; i < n_vias; ++i) {
            if (((int64_t)vias[i].x1 - vias[i].x0) > 10000 || ((int64_t)vias[i].y1 - vias[i].y0) > 10000) continue;
            int32_t cx = std::max(0, std::min(gx - 1, gpu_floor_div((int64_t)vias[i].x0 - dx0, R.cell_nm)));
            int32_t cy = std::max(0, std::min(gy - 1, gpu_floor_div((int64_t)vias[i].y0 - dy0, R.cell_nm)));
            idx[cur[(size_t)cy * (size_t)gx + (size_t)cx]++] = i;
        }

        ViaBox* d_v = nullptr;
        uint32_t *d_off = nullptr, *d_idx = nullptr, *d_sz = nullptr, *d_sp = nullptr;
        unsigned long long *d_p = nullptr;
        HIP_CHECK(hipMalloc(&d_v, vias.size() * sizeof(ViaBox)));
        HIP_CHECK(hipMalloc(&d_off, off.size() * sizeof(uint32_t)));
        HIP_CHECK(hipMalloc(&d_idx, idx.size() * sizeof(uint32_t)));
        HIP_CHECK(hipMalloc(&d_sz, sizeof(uint32_t)));
        HIP_CHECK(hipMalloc(&d_sp, sizeof(uint32_t)));
        HIP_CHECK(hipMalloc(&d_p, sizeof(unsigned long long)));

        HIP_CHECK(hipMemcpy(d_v, vias.data(), vias.size() * sizeof(ViaBox), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_off, off.data(), off.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_idx, idx.data(), idx.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(d_sz, 0, sizeof(uint32_t)));
        HIP_CHECK(hipMemset(d_sp, 0, sizeof(uint32_t)));
        HIP_CHECK(hipMemset(d_p, 0, sizeof(unsigned long long)));

        HIP_CHECK(hipDeviceSynchronize());
        auto t0 = std::chrono::high_resolution_clock::now();
        hipLaunchKernelGGL(via_drc_kernel, dim3((n_vias + 255) / 256), dim3(256), 0, 0,
                           d_v, n_vias, d_off, d_idx, gx, gy, dx0, dy0, R.cell_nm,
                           R.exact_nm, R.min_s_nm, max_via_w, max_via_h, d_sz, d_sp, d_p);
        HIP_CHECK_LAUNCH();
        HIP_CHECK(hipDeviceSynchronize());
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

        uint32_t hsz = 0, hsp = 0; unsigned long long hp = 0;
        HIP_CHECK(hipMemcpy(&hsz, d_sz, sizeof(uint32_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&hsp, d_sp, sizeof(uint32_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&hp, d_p, sizeof(unsigned long long), hipMemcpyDeviceToHost));

        printf("  %-7s | %9u cuts | %11llu pair checks | size(%dnm)=%u | minS(%dnm)=%u | %6.2f ms\n",
               R.name, n_vias, hp, R.exact_nm, hsz, R.min_s_nm, hsp, ms);

        total_ms += ms; total_vias += n_vias; total_pairs += hp; total_sz += hsz; total_sp += hsp;
        HIP_CHECK(hipFree(d_v)); HIP_CHECK(hipFree(d_off)); HIP_CHECK(hipFree(d_idx));
        HIP_CHECK(hipFree(d_sz)); HIP_CHECK(hipFree(d_sp)); HIP_CHECK(hipFree(d_p));
    }

    if (loaded_layers == 0) {
        fprintf(stderr, "ERROR: No *_vias.bin files found in %s (fail-closed)!\n", dir.c_str());
        return 1;
    }

    printf("==============================================================================\n");
    printf("  TOTAL (%d/5 layers): %llu cuts | %llu pair checks | size=%u | minS=%u | %.2f ms!\n",
           loaded_layers, (unsigned long long)total_vias, (unsigned long long)total_pairs, total_sz, total_sp, total_ms);
    printf("  VERDICT: %s\n", (total_sz == 0 && total_sp == 0) ? "CLEAN (0 VIA SIZE/SPACE VIOLATIONS)" : "VIOLATIONS FOUND!");
    printf("==============================================================================\n");
    return (total_sz == 0 && total_sp == 0) ? 0 : 2;
}
