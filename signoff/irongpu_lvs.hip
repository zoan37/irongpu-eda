// =============================================================================
// IronGPU-LVS (Tool #14) — GPU 16-Round Weisfeiler-Lehman Netlist LVS Engine
// (Unified AMD ROCm/HIP & NVIDIA CUDA!)
//
// Compares schematic vs layout bipartite device/net graphs using 16 parallel
// GPU 1-WL 64-bit permutation-invariant color-refinement rounds.
// Note: 1-WL is an ultra-fast necessary test (catches real swaps/opens/shorts
// in milliseconds); run Netgen for final bijection signoff on symmetric blocks.
// =============================================================================
#include "gpu_compat.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>
#include <chrono>

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void k_wl_round(
    uint32_t nv,
    const uint32_t* __restrict__ off,
    const uint32_t* __restrict__ nbr,
    const uint64_t* __restrict__ elbl,
    const uint64_t* __restrict__ col_in,
    uint64_t* __restrict__ col_out
) {
    uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= nv) return;
    uint32_t a = off[u], b = off[u + 1];
    uint64_t s1 = 0ULL, s2 = 0ULL;
    for (uint32_t e = a; e < b; ++e) {
        uint64_t cv = col_in[nbr[e]];
        uint64_t lb = elbl[e];
        uint64_t h1 = splitmix64(cv ^ lb);
        uint64_t h2 = splitmix64((cv * 0xd6e8feb86659fd93ULL) ^ lb);
        s1 += h1;
        s2 += h2; // additive (avoids XOR cancellation on identical parallel fingers!)
    }
    col_out[u] = splitmix64(col_in[u] ^ splitmix64(s1) ^ (s2 * 0xa0761d6478bd642fULL) ^ (uint64_t)(b - a));
}

struct Graph {
    uint32_t nd = 0, nn = 0, nv = 0, ne = 0;
    std::vector<uint64_t> init_c, elbl;
    std::vector<uint32_t> off, nbr;
    bool read(std::ifstream& f) {
        if (!f.read((char*)&nd, 4) || !f.read((char*)&nn, 4) || !f.read((char*)&ne, 4)) return false;
        if (nd == 0 || nn == 0 || ne == 0) return false;
        if ((uint64_t)nd + (uint64_t)nn > 0xFFFFFFFFULL) return false;
        nv = nd + nn;
        init_c.resize(nv);
        off.resize((size_t)nv + 1);
        nbr.resize(ne);
        elbl.resize(ne);
        if (!f.read((char*)init_c.data(), (size_t)nv * 8)) return false;
        if (!f.read((char*)off.data(), ((size_t)nv + 1) * 4)) return false;
        if (!f.read((char*)nbr.data(), (size_t)ne * 4)) return false;
        if (!f.read((char*)elbl.data(), (size_t)ne * 8)) return false;
        if (off[nv] != ne) return false;
        return true;
    }
};

static std::vector<uint64_t> run_wl_gpu(const Graph& g, int rounds, double& gpu_ms) {
    uint32_t *d_off = nullptr, *d_nbr = nullptr;
    uint64_t *d_elbl = nullptr, *d_c0 = nullptr, *d_c1 = nullptr;
    HIP_CHECK(hipMalloc(&d_off, ((size_t)g.nv + 1) * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_nbr, (size_t)g.ne * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_elbl, (size_t)g.ne * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&d_c0, (size_t)g.nv * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&d_c1, (size_t)g.nv * sizeof(uint64_t)));
    HIP_CHECK(hipMemcpy(d_off, g.off.data(), ((size_t)g.nv + 1) * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nbr, g.nbr.data(), (size_t)g.ne * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_elbl, g.elbl.data(), (size_t)g.ne * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_c0, g.init_c.data(), (size_t)g.nv * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipDeviceSynchronize());

    auto t0 = std::chrono::high_resolution_clock::now();
    dim3 blk(256), grd((g.nv + 255) / 256);
    for (int r = 0; r < rounds; ++r) {
        hipLaunchKernelGGL(k_wl_round, grd, blk, 0, 0, g.nv, d_off, d_nbr, d_elbl, d_c0, d_c1);
        HIP_CHECK_LAUNCH();
        std::swap(d_c0, d_c1);
    }
    HIP_CHECK(hipDeviceSynchronize());
    gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

    std::vector<uint64_t> out(g.nv);
    HIP_CHECK(hipMemcpy(out.data(), d_c0, (size_t)g.nv * sizeof(uint64_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_off)); HIP_CHECK(hipFree(d_nbr)); HIP_CHECK(hipFree(d_elbl));
    HIP_CHECK(hipFree(d_c0)); HIP_CHECK(hipFree(d_c1));
    return out;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <lvs_graphs.bin> [gpu_id]\n", argv[0]); return 1; }
    int gpu_id = gpu_select_device((argc > 2) ? atoi(argv[2]) : 0);
    (void)gpu_id;

    std::ifstream f(argv[1], std::ios::binary);
    if (!f.is_open()) {
        fprintf(stderr, "ERROR: Cannot open LVS graph file: %s\n", argv[1]);
        return 1;
    }
    char mg[8];
    if (!f.read(mg, 8) || memcmp(mg, "IGLVS001", 8) != 0) {
        fprintf(stderr, "ERROR: Bad or missing IGLVS001 magic in %s\n", argv[1]);
        return 1;
    }
    Graph g_sch, g_lay;
    if (!g_sch.read(f) || !g_lay.read(f)) {
        fprintf(stderr, "ERROR: Truncated, empty, or invalid LVS graph data in %s\n", argv[1]);
        return 1;
    }

    const int ROUNDS = 16;
    double gpu_ms = 0.0;
    auto c_sch = run_wl_gpu(g_sch, ROUNDS, gpu_ms);
    auto c_lay = run_wl_gpu(g_lay, ROUNDS, gpu_ms);

    std::vector<uint64_t> d_sch(c_sch.begin(), c_sch.begin() + g_sch.nd);
    std::vector<uint64_t> d_lay(c_lay.begin(), c_lay.begin() + g_lay.nd);
    std::vector<uint64_t> n_sch(c_sch.begin() + g_sch.nd, c_sch.end());
    std::vector<uint64_t> n_lay(c_lay.begin() + g_lay.nd, c_lay.end());
    std::sort(d_sch.begin(), d_sch.end()); std::sort(d_lay.begin(), d_lay.end());
    std::sort(n_sch.begin(), n_sch.end()); std::sort(n_lay.begin(), n_lay.end());

    size_t dev_diff = 0, net_diff = 0;
    size_t i = 0, j = 0;
    while (i < d_sch.size() && j < d_lay.size()) {
        if (d_sch[i] == d_lay[j]) { ++i; ++j; }
        else if (d_sch[i] < d_lay[j]) { ++dev_diff; ++i; }
        else { ++dev_diff; ++j; }
    }
    dev_diff += (d_sch.size() - i) + (d_lay.size() - j);

    i = j = 0;
    while (i < n_sch.size() && j < n_lay.size()) {
        if (n_sch[i] == n_lay[j]) { ++i; ++j; }
        else if (n_sch[i] < n_lay[j]) { ++net_diff; ++i; }
        else { ++net_diff; ++j; }
    }
    net_diff += (n_sch.size() - i) + (n_lay.size() - j);

    auto uniq = [](const std::vector<uint64_t>& v) {
        size_t u = v.empty() ? 0 : 1;
        for (size_t k = 1; k < v.size(); ++k) if (v[k] != v[k-1]) u++;
        return u;
    };

    printf("\n==============================================================================\n");
    printf("  IronGPU-LVS (Tool #14): GPU 16-ROUND WEISFEILER-LEHMAN GRAPH LVS PRE-CHECK\n");
    printf("==============================================================================\n");
    printf("  Schematic (Verilog): %u devices | %u nets | %u pin edges\n", g_sch.nd, g_sch.nn, g_sch.ne / 2);
    printf("  Layout    (SPICE):   %u devices | %u nets | %u pin edges\n", g_lay.nd, g_lay.nn, g_lay.ne / 2);
    printf("  GPU 16-Round WL Time: %.3f ms\n", gpu_ms);
    printf("  Unique WL Classes:    %zu / %u devices | %zu / %u nets\n", uniq(d_sch), g_sch.nd, uniq(n_sch), g_sch.nn);
    printf("  Device Mismatches:    %zu  |  Net Mismatches: %zu\n", dev_diff, net_diff);
    printf("  VERDICT:              %s\n", (dev_diff == 0 && net_diff == 0) ?
           "0 WL COLOR DIFFERENCES (1-WL PASS; run Netgen for final bijection signoff)" : "MISMATCH DETECTED!");
    printf("==============================================================================\n");
    return (dev_diff == 0 && net_diff == 0) ? 0 : 2;
}
