// ============================================================================
// IronGPU-Antenna3D: True Bottom-Up Per-Fabrication-Layer GPU Union-Find
// Plasma-Charging Verifier (Exact GF180MCU antenna.rb Physics!)
// (Unified AMD ROCm/HIP & NVIDIA CUDA!)
//
// Evaluates EVERY fabrication step bottom-up using lock-free GPU Union-Find so
// a lower metal island ONLY sees diodes/diffusions ALREADY connected at or
// below that process step (zero false negatives from higher-layer diodes!):
//   Stage 0: Poly2   (ANT.1)            perim(Poly2)*0.20 / garea <= 200
//   Stage 1: Contact (ANT.8)            area(Contact)     / garea <= 10
//   Stage 2: Metal1  (ANT.16_i/ii_ANT.2) perim(M1)*0.54   / (garea + mf*darea) <= 400
//   Stage 3: Via1    (ANT.16_i/ii_ANT.9) area(V1)         / (garea + mf*darea) <= 20
//   Stage 4: Metal2  (ANT.16_i/ii_ANT.3) perim(M2)*0.54   / (garea + mf*darea) <= 400
//   Stage 5: Via2    (ANT.16_i/ii_ANT.10) area(V2)        / (garea + mf*darea) <= 20
//   Stage 6: Metal3  (ANT.16_i/ii_ANT.4) perim(M3)*0.54   / (garea + mf*darea) <= 400
//   Stage 7: Via3    (ANT.16_i/ii_ANT.11) area(V3)        / (garea + mf*darea) <= 20
//   Stage 8: Metal4  (ANT.16_i/ii_ANT.5) perim(M4)*0.54   / (garea + mf*darea) <= 400
//   Stage 9: Via4    (ANT.16_i/ii_ANT.12) area(V4)        / (garea + mf*darea) <= 20
//   Stage10: Metal5  (ANT.16_i/ii_ANT.6) perim(M5)*1.19   / (garea + mf*darea) <= 400
//
// Binary input format (IG3A0001):
//   Header: magic(8B) n_nodes(u32) n_edges(u32) mf_mode(u32: 0=LV mf=2, 1=MV mf=15)
//   Node (24B): uint32 stage (0=Gate,1=Diode,2=Poly2,3=Contact,4=M1,5=V1,6=M2,7=V2,8=M3,9=V3,10=M4,11=V4,12=M5)
//               uint32 flags (bit0=thick_5v_gate)
//               double area_um2
//               double perim_um
//   Link (12B): uint32 u, v, link_stage (minimum fabrication stage when u & v become connected!)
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

struct Ant3NodeHost {
    uint32_t stage;
    uint32_t flags;
    double area_um2;
    double perim_um;
};

struct Ant3NodeGpu {
    uint32_t stage;
    uint32_t flags;
    uint64_t area_nm2; // exact fixed-point area in nm^2 (1e6 nm^2 = 1 um^2)
    uint64_t perim_nm; // exact fixed-point perimeter in nm (1e3 nm = 1 um)
};

struct Ant3Link {
    uint32_t u;
    uint32_t v;
    uint32_t link_stage;
};

// Device-atomic coherent find (zero L1-stale / data-race reads during concurrent atomicCAS!)
__device__ __forceinline__ uint32_t uf_find_atomic(uint32_t* parent, uint32_t x) {
    uint32_t p = atomicAdd(&parent[x], 0u);
    while (p != x) {
        x = p;
        p = atomicAdd(&parent[x], 0u);
    }
    return x;
}

__device__ __forceinline__ uint32_t uf_find_ro(const uint32_t* __restrict__ parent, uint32_t x) {
    uint32_t p = parent[x];
    while (p != x) {
        x = p;
        p = parent[x];
    }
    return x;
}

__global__ void k_uf_init(uint32_t* parent, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) parent[i] = i;
}

// Race-free GPU Union-Find hook step for all links active at <= cur_stage!
__global__ void k_uf_hook(
    const Ant3Link* __restrict__ links, uint32_t n_links,
    uint32_t cur_stage,
    uint32_t* __restrict__ parent,
    uint32_t* __restrict__ changed
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_links) return;
    Ant3Link lk = links[i];
    if (lk.link_stage > cur_stage) return;

    uint32_t ru = uf_find_atomic(parent, lk.u);
    uint32_t rv = uf_find_atomic(parent, lk.v);
    while (ru != rv) {
        uint32_t hi = (ru > rv) ? ru : rv;
        uint32_t lo = (ru < rv) ? ru : rv;
        uint32_t old = atomicCAS(&parent[hi], hi, lo);
        if (old == hi) {
            atomicExch(changed, 1u);
            break;
        }
        ru = uf_find_atomic(parent, lo);
        rv = uf_find_atomic(parent, old);
    }
}

// Double-buffered compression: reads parent_in exclusively, writes parent_out exclusively (zero race!)
__global__ void k_uf_compress(const uint32_t* __restrict__ parent_in, uint32_t* __restrict__ parent_out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    parent_out[i] = uf_find_ro(parent_in, i);
}

// Accumulate per-island gate area, diode area, and current-stage conductor area/sidewall
// in exact 64-bit integer nm^2 (bit-for-bit parity with Metal 4 & zero FP64 boundary drift!)
__global__ void k_stage_accum(
    const Ant3NodeGpu* __restrict__ nodes, uint32_t n_nodes,
    const uint32_t* __restrict__ parent,
    uint32_t cur_stage,
    uint32_t thick_nm,
    int is_cut,
    unsigned long long* __restrict__ root_gate_lv,
    unsigned long long* __restrict__ root_gate_mv,
    unsigned long long* __restrict__ root_mim,
    unsigned long long* __restrict__ root_diode,
    unsigned long long* __restrict__ root_ant_nm2
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    Ant3NodeGpu nd = nodes[i];
    if (nd.stage > cur_stage) return;
    uint32_t r = parent[i];

    if (nd.stage == 0u) {
        if (nd.flags == 2u)      atomicAdd(&root_mim[r], (unsigned long long)nd.area_nm2);
        else if (nd.flags == 1u) atomicAdd(&root_gate_mv[r], (unsigned long long)nd.area_nm2);
        else                     atomicAdd(&root_gate_lv[r], (unsigned long long)nd.area_nm2);
    } else if (nd.stage == 1u) {
        if (nd.area_nm2 > 0ULL) atomicAdd(&root_diode[r], (unsigned long long)nd.area_nm2);
    } else if (nd.stage == cur_stage) {
        uint64_t val = is_cut ? nd.area_nm2 : (nd.perim_nm * (uint64_t)thick_nm);
        if (val > 0ULL) atomicAdd(&root_ant_nm2[r], (unsigned long long)val);
    }
}

__device__ __forceinline__ bool u64_ratio_gt(uint64_t ant, uint64_t lim, uint64_t den) {
    uint64_t q = ant / lim;
    uint64_t rem = ant % lim;
    return (q > den) || (q == den && rem > 0ULL);
}

__global__ void k_stage_eval(
    uint32_t n_nodes,
    const uint32_t* __restrict__ parent,
    const unsigned long long* __restrict__ root_gate_lv,
    const unsigned long long* __restrict__ root_gate_mv,
    const unsigned long long* __restrict__ root_mim,
    const unsigned long long* __restrict__ root_diode,
    const unsigned long long* __restrict__ root_ant_nm2,
    uint32_t limit_int, // exact integer limit: 200 (Poly2), 10 (Contact), 400 (Metal1-5), 20 (Via1-4)
    int use_diode,      // 0 for ANT.1/ANT.8 (tgate = glv+gmv), 1 for ANT.16 (M1-5 & V1-4)
    uint32_t* __restrict__ out_vios,
    uint32_t* __restrict__ out_max_ratio_bits
) {
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_nodes || parent[r] != r) return;
    uint64_t ant = (uint64_t)root_ant_nm2[r];
    if (ant == 0ULL) return;

    uint64_t glv = (uint64_t)root_gate_lv[r];
    uint64_t gmv = (uint64_t)root_gate_mv[r];
    uint64_t mim = (uint64_t)root_mim[r];
    uint64_t d   = use_diode ? (uint64_t)root_diode[r] : 0ULL;
    uint64_t lim = (uint64_t)limit_int;

    double worst = 0.0;
    bool vio = false;

    if (!use_diode) {
        // Official GF180MCU ANT.1 (Poly2) & ANT.8 (Contact): tgate = nom_gate + thick_gate, no diodes!
        uint64_t tg = glv + gmv;
        if (tg > 1ULL) {
            double ar = (double)ant / (double)tg;
            if (ar > worst) worst = ar;
            if (u64_ratio_gt(ant, lim, tg)) vio = true;
        }
    } else {
        if (glv > 1ULL) {
            uint64_t den = glv + 2ULL * d; // ANT.16_i (mf = 2 for thin 3.3V gate)
            double ar = (double)ant / (double)den;
            if (ar > worst) worst = ar;
            if (u64_ratio_gt(ant, lim, den)) vio = true;
        }
        if (gmv > 1ULL) {
            uint64_t den = gmv + 15ULL * d; // ANT.16_ii (mf = 15 for thick 5V gate)
            double ar = (double)ant / (double)den;
            if (ar > worst) worst = ar;
            if (u64_ratio_gt(ant, lim, den)) vio = true;
        }
        if (mim > 1ULL) {
            uint64_t den = mim + 15ULL * d; // ANT.16_iii MIM-B fusetop (mf = 15)
            double ar = (double)ant / (double)den;
            if (ar > worst) worst = ar;
            if (u64_ratio_gt(ant, lim, den)) vio = true;
        }
    }
    if (worst > 0.0) {
        float wf = (float)worst;
        if (!isinf(wf) && wf >= 0.0f) atomicMax(out_max_ratio_bits, __float_as_uint(wf));
    }
    if (vio) atomicAdd(out_vios, 1u);
}

__device__ __forceinline__ double sky130_pwl_limit(double d_um2, int kind) {
    // Exact SkyWater sky130_fd_sc_hd__nom.tlef ANTENNADIFFSIDEAREARATIO / ANTENNADIFFAREARATIO PWL!
    // kind: 0=li1 (75..10200), 1=mcon (3..408), 2=met1-5 (400..11600), 3=via1-4 (6..816)
    double y0, y1, y2, y3;
    if (kind == 0)      { y0 =  75.0; y1 =  75.0; y2 =   85.125; y3 = 10200.0; }
    else if (kind == 1) { y0 =   3.0; y1 =   3.0; y2 =    3.405; y3 =   408.0; }
    else if (kind == 2) { y0 = 400.0; y1 = 400.0; y2 = 2609.0;   y3 = 11600.0; }
    else                { y0 =   6.0; y1 =   6.0; y2 =    6.81;  y3 =   816.0; }
    if (d_um2 <= 0.0125) return y0;
    if (d_um2 <= 0.0225) return y1 + (y2 - y1) * ((d_um2 - 0.0125) / (0.0225 - 0.0125));
    if (d_um2 <= 22.5)   return y2 + (y3 - y2) * ((d_um2 - 0.0225) / (22.5 - 0.0225));
    return y3;
}

__global__ void k_stage_eval_sky130(
    uint32_t n_nodes,
    const uint32_t* __restrict__ parent,
    const unsigned long long* __restrict__ root_gate_lv,
    const unsigned long long* __restrict__ root_gate_mv,
    const unsigned long long* __restrict__ root_diode,
    const unsigned long long* __restrict__ root_ant_nm2,
    uint32_t base_limit,
    int pwl_kind, // -1 = no diode (poly/licon), 0=li1, 1=mcon, 2=met1-5, 3=via1-4
    uint32_t* __restrict__ out_vios,
    uint32_t* __restrict__ out_max_ratio_bits
) {
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_nodes || parent[r] != r) return;
    uint64_t ant = (uint64_t)root_ant_nm2[r];
    if (ant == 0ULL) return;
    uint64_t tg = (uint64_t)root_gate_lv[r] + (uint64_t)root_gate_mv[r];
    if (tg <= 1ULL) return;
    double ar = (double)ant / (double)tg;
    double lim = (pwl_kind < 0) ? (double)base_limit
                                : sky130_pwl_limit((double)root_diode[r] * 1e-6, pwl_kind);
    float wf = (float)ar;
    if (!isinf(wf) && wf >= 0.0f) atomicMax(out_max_ratio_bits, __float_as_uint(wf));
    if (ar > lim) atomicAdd(out_vios, 1u);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: %s <antenna_3d.bin> [gpu_id]\n", argv[0]);
        return 1;
    }
    int gpu_id = gpu_select_device((argc >= 3) ? atoi(argv[2]) : 0);
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, gpu_id));

    FILE* f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 1; }
    char mag[8]; uint32_t n_nodes = 0, n_links = 0, mode = 0;
    if (fread(mag, 1, 8, f) != 8 || memcmp(mag, "IG3A0001", 8) != 0 ||
        fread(&n_nodes, 4, 1, f) != 1 || fread(&n_links, 4, 1, f) != 1 || fread(&mode, 4, 1, f) != 1) {
        fprintf(stderr, "ERROR: Invalid IG3A0001 header in %s\n", argv[1]); fclose(f); return 1;
    }
    if (n_nodes == 0) {
        fprintf(stderr, "ERROR: 0 antenna nodes in %s (fail-closed)!\n", argv[1]); fclose(f); return 1;
    }
    if (mode != 0u && mode != 6u && mode != 9u && mode != 11u && mode != 30u && mode != 130u) {
        fprintf(stderr, "ERROR: Unsupported metal_top/PDK mode %u in %s (expected 0/6/9/11/30 for GF180 or 130 for SKY130B)\n", mode, argv[1]);
        fclose(f); return 1;
    }
    const bool is_sky130 = (mode == 130u);
    const uint32_t max_stage = is_sky130 ? 14u : 12u;
    std::vector<Ant3NodeHost> h_nodes_d(n_nodes);
    std::vector<Ant3Link> links(n_links);
    if (fread(h_nodes_d.data(), sizeof(Ant3NodeHost), n_nodes, f) != n_nodes ||
        (n_links > 0 && fread(links.data(), sizeof(Ant3Link), n_links, f) != n_links)) {
        fprintf(stderr, "ERROR: Truncated IG3A0001 body in %s\n", argv[1]); fclose(f); return 1;
    }
    fclose(f);

    // Fail-closed host validation: reject OOB link indices, invalid stages/flags, or NaN/negative/overflow areas!
    std::vector<Ant3NodeGpu> nodes(n_nodes);
    for (uint32_t i = 0; i < n_nodes; ++i) {
        if (h_nodes_d[i].stage > max_stage || !std::isfinite(h_nodes_d[i].area_um2) || !std::isfinite(h_nodes_d[i].perim_um) ||
            h_nodes_d[i].area_um2 < 0.0 || h_nodes_d[i].perim_um < 0.0 ||
            h_nodes_d[i].area_um2 > 1e12 || h_nodes_d[i].perim_um > 1e12) {
            fprintf(stderr, "ERROR: Invalid/NaN node[%u] (stage=%u area=%g perim=%g) in %s\n",
                    i, h_nodes_d[i].stage, h_nodes_d[i].area_um2, h_nodes_d[i].perim_um, argv[1]);
            return 1;
        }
        if (h_nodes_d[i].stage == 0u && h_nodes_d[i].flags >= 3u) {
            fprintf(stderr, "ERROR: Unknown gate/MIM flag %u on node[%u] in %s (expected 0=LV, 1=MV, 2=MIM-B)\n",
                    h_nodes_d[i].flags, i, argv[1]);
            return 1;
        }
        nodes[i] = {
            h_nodes_d[i].stage,
            h_nodes_d[i].flags,
            (uint64_t)llround(h_nodes_d[i].area_um2 * 1e6),
            (uint64_t)llround(h_nodes_d[i].perim_um * 1e3)
        };
    }
    for (uint32_t i = 0; i < n_links; ++i) {
        if (links[i].u >= n_nodes || links[i].v >= n_nodes || links[i].link_stage > max_stage) {
            fprintf(stderr, "ERROR: Out-of-bounds link[%u] (u=%u v=%u st=%u, n_nodes=%u) in %s\n",
                    i, links[i].u, links[i].v, links[i].link_stage, n_nodes, argv[1]);
            return 1;
        }
        uint32_t min_causal_stage = std::max(nodes[links[i].u].stage, nodes[links[i].v].stage);
        if (links[i].link_stage < min_causal_stage) {
            fprintf(stderr, "ERROR: Acausal link[%u] (u=%u st=%u, v=%u st=%u, link_stage=%u < %u) in %s\n",
                    i, links[i].u, nodes[links[i].u].stage, links[i].v, nodes[links[i].v].stage,
                    links[i].link_stage, min_causal_stage, argv[1]);
            return 1;
        }
    }

    Ant3NodeGpu* d_nodes = nullptr; Ant3Link* d_links = nullptr;
    uint32_t *d_par = nullptr, *d_par2 = nullptr, *d_chg = nullptr, *d_vios = nullptr, *d_maxr = nullptr;
    unsigned long long *d_glv = nullptr, *d_gmv = nullptr, *d_mim = nullptr, *d_dio = nullptr, *d_ant = nullptr;
    HIP_CHECK(hipMalloc(&d_nodes, nodes.size() * sizeof(Ant3NodeGpu)));
    HIP_CHECK(hipMalloc(&d_links, std::max<size_t>(1, links.size()) * sizeof(Ant3Link)));
    HIP_CHECK(hipMalloc(&d_par, (size_t)n_nodes * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_par2, (size_t)n_nodes * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_chg, sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_vios, sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_maxr, sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_glv, (size_t)n_nodes * sizeof(unsigned long long)));
    HIP_CHECK(hipMalloc(&d_gmv, (size_t)n_nodes * sizeof(unsigned long long)));
    HIP_CHECK(hipMalloc(&d_mim, (size_t)n_nodes * sizeof(unsigned long long)));
    HIP_CHECK(hipMalloc(&d_dio, (size_t)n_nodes * sizeof(unsigned long long)));
    HIP_CHECK(hipMalloc(&d_ant, (size_t)n_nodes * sizeof(unsigned long long)));

    HIP_CHECK(hipMemcpy(d_nodes, nodes.data(), nodes.size() * sizeof(Ant3NodeGpu), hipMemcpyHostToDevice));
    if (n_links > 0) HIP_CHECK(hipMemcpy(d_links, links.data(), links.size() * sizeof(Ant3Link), hipMemcpyHostToDevice));

    // Exact PDK thicknesses in nm & limits (GF180MCU antenna.rb OR SkyWater SKY130B nom.tlef)
    if (mode == 0u) mode = 11u;
    uint32_t top_thick_nm = (mode == 6u) ? 690u : (mode == 9u) ? 990u : (mode == 30u) ? 3035u : 1190u;
    struct StageSpec { uint32_t st; const char* name; uint32_t thick_nm; int is_cut; uint32_t lim; int diode; };
    const StageSpec GF180_STAGES[11] = {
        { 2, "ANT.1  Poly2  ", 200u,         0, 200u, 0},
        { 3, "ANT.8  Contact",   0u,         1,  10u, 0},
        { 4, "ANT.16 Metal1 ", 540u,         0, 400u, 1},
        { 5, "ANT.16 Via1   ",   0u,         1,  20u, 1},
        { 6, "ANT.16 Metal2 ", 540u,         0, 400u, 1},
        { 7, "ANT.16 Via2   ",   0u,         1,  20u, 1},
        { 8, "ANT.16 Metal3 ", 540u,         0, 400u, 1},
        { 9, "ANT.16 Via3   ",   0u,         1,  20u, 1},
        {10, "ANT.16 Metal4 ", 540u,         0, 400u, 1},
        {11, "ANT.16 Via4   ",   0u,         1,  20u, 1},
        {12, "ANT.16 Metal5 ", top_thick_nm, 0, 400u, 1},
    };
    // diode field for SKY130B encodes pwl_kind (-1=no diode, 0=li1, 1=mcon, 2=met1-5, 3=via1-4)
    const StageSpec SKY130_STAGES[13] = {
        { 2, "SKY130 poly   ",  180u, 0,  50u, -1},
        { 3, "SKY130 licon  ",    0u, 1,   3u, -1},
        { 4, "SKY130 li1    ",  100u, 0,  75u,  0},
        { 5, "SKY130 mcon   ",    0u, 1,   3u,  1},
        { 6, "SKY130 met1   ",  350u, 0, 400u,  2},
        { 7, "SKY130 via1   ",    0u, 1,   6u,  3},
        { 8, "SKY130 met2   ",  350u, 0, 400u,  2},
        { 9, "SKY130 via2   ",    0u, 1,   6u,  3},
        {10, "SKY130 met3   ",  800u, 0, 400u,  2},
        {11, "SKY130 via3   ",    0u, 1,   6u,  3},
        {12, "SKY130 met4   ",  800u, 0, 400u,  2},
        {13, "SKY130 via4   ",    0u, 1,   6u,  3},
        {14, "SKY130 met5   ", 1200u, 0, 400u,  2},
    };
    const StageSpec* STAGES = is_sky130 ? SKY130_STAGES : GF180_STAGES;
    const int n_stages = is_sky130 ? 13 : 11;

    printf("==============================================================================\n");
    printf("  IronGPU-Antenna3D: BOTTOM-UP PER-LAYER GPU UNION-FIND ANTENNA (%s)\n",
           is_sky130 ? "SKY130B" : "GF180MCU");
    printf("  Device %d: %s | Nodes: %u | Links: %u\n", gpu_id, prop.name, n_nodes, n_links);
    printf("==============================================================================\n");

    hipLaunchKernelGGL(k_uf_init, dim3((n_nodes + 255) / 256), dim3(256), 0, 0, d_par, n_nodes);
    HIP_CHECK_LAUNCH();
    HIP_CHECK(hipDeviceSynchronize());

    double tot_ms = 0.0;
    uint32_t tot_vios = 0;
    for (int si = 0; si < n_stages; ++si) {
        const auto& S = STAGES[si];
        auto t0 = std::chrono::high_resolution_clock::now();
        if (n_links > 0) {
            bool converged = false;
            for (int iter = 0; iter < 128; ++iter) {
                HIP_CHECK(hipMemset(d_chg, 0, 4));
                hipLaunchKernelGGL(k_uf_hook, dim3((n_links + 255) / 256), dim3(256), 0, 0,
                                   d_links, n_links, S.st, d_par, d_chg);
                HIP_CHECK_LAUNCH();
                hipLaunchKernelGGL(k_uf_compress, dim3((n_nodes + 255) / 256), dim3(256), 0, 0, d_par, d_par2, n_nodes);
                HIP_CHECK_LAUNCH();
                std::swap(d_par, d_par2);
                uint32_t h_chg = 0;
                HIP_CHECK(hipMemcpy(&h_chg, d_chg, 4, hipMemcpyDeviceToHost));
                if (!h_chg) { converged = true; break; }
            }
            if (!converged) {
                fprintf(stderr, "ERROR: GPU Union-Find did not converge at stage %u (fail-closed)!\n", S.st);
                return 1;
            }
        }
        HIP_CHECK(hipMemset(d_glv, 0, (size_t)n_nodes * sizeof(unsigned long long)));
        HIP_CHECK(hipMemset(d_gmv, 0, (size_t)n_nodes * sizeof(unsigned long long)));
        HIP_CHECK(hipMemset(d_mim, 0, (size_t)n_nodes * sizeof(unsigned long long)));
        HIP_CHECK(hipMemset(d_dio, 0, (size_t)n_nodes * sizeof(unsigned long long)));
        HIP_CHECK(hipMemset(d_ant, 0, (size_t)n_nodes * sizeof(unsigned long long)));
        HIP_CHECK(hipMemset(d_vios, 0, 4));
        HIP_CHECK(hipMemset(d_maxr, 0, 4));

        hipLaunchKernelGGL(k_stage_accum, dim3((n_nodes + 255) / 256), dim3(256), 0, 0,
                           d_nodes, n_nodes, d_par, S.st, S.thick_nm, S.is_cut, d_glv, d_gmv, d_mim, d_dio, d_ant);
        HIP_CHECK_LAUNCH();
        if (is_sky130) {
            hipLaunchKernelGGL(k_stage_eval_sky130, dim3((n_nodes + 255) / 256), dim3(256), 0, 0,
                               n_nodes, d_par, d_glv, d_gmv, d_dio, d_ant, S.lim, S.diode, d_vios, d_maxr);
        } else {
            hipLaunchKernelGGL(k_stage_eval, dim3((n_nodes + 255) / 256), dim3(256), 0, 0,
                               n_nodes, d_par, d_glv, d_gmv, d_mim, d_dio, d_ant, S.lim, S.diode, d_vios, d_maxr);
        }
        HIP_CHECK_LAUNCH();
        HIP_CHECK(hipDeviceSynchronize());
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

        uint32_t hv = 0, hmb = 0;
        HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&hmb, d_maxr, 4, hipMemcpyDeviceToHost));
        float mr = 0.0f; memcpy(&mr, &hmb, 4);
        printf("  %s | Limit=%5u:1 | Max Island Ratio=%8.1f:1 | Vios=%4u | %5.2f ms\n",
               S.name, S.lim, mr, hv, ms);
        tot_ms += ms;
        tot_vios += hv;
    }

    printf("==============================================================================\n");
    printf("  TOTAL %d-STAGE GPU TIME: %.2f ms | Total Violations: %u | VERDICT: %s\n",
           n_stages, tot_ms, tot_vios, tot_vios == 0 ? "CLEAN (0 ANTENNA VIOLATIONS)" : "VIOLATIONS FOUND!");
    printf("==============================================================================\n");

    HIP_CHECK(hipFree(d_nodes)); HIP_CHECK(hipFree(d_links)); HIP_CHECK(hipFree(d_par)); HIP_CHECK(hipFree(d_par2));
    HIP_CHECK(hipFree(d_chg)); HIP_CHECK(hipFree(d_vios)); HIP_CHECK(hipFree(d_maxr));
    HIP_CHECK(hipFree(d_glv)); HIP_CHECK(hipFree(d_gmv)); HIP_CHECK(hipFree(d_mim));
    HIP_CHECK(hipFree(d_dio)); HIP_CHECK(hipFree(d_ant));
    return tot_vios == 0 ? 0 : 2;
}
