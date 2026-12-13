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

struct Ant3Node {
    uint32_t stage;
    uint32_t flags;
    double area_um2;
    double perim_um;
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

// Accumulate per-island gate area, diode area, and current-stage conductor area/perimeter!
__global__ void k_stage_accum(
    const Ant3Node* __restrict__ nodes, uint32_t n_nodes,
    const uint32_t* __restrict__ parent,
    uint32_t cur_stage,
    double* __restrict__ root_gate_lv,
    double* __restrict__ root_gate_mv,
    double* __restrict__ root_diode,
    double* __restrict__ root_cond_metric // perimeter for metal/poly, area for contact/via
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    Ant3Node nd = nodes[i];
    if (nd.stage > cur_stage) return;
    uint32_t r = parent[i];

    if (nd.stage == 0) {
        if (nd.flags & 1u) atomicAdd(&root_gate_mv[r], nd.area_um2);
        else               atomicAdd(&root_gate_lv[r], nd.area_um2);
    } else if (nd.stage == 1) {
        atomicAdd(&root_diode[r], nd.area_um2);
    } else if (nd.stage == cur_stage) {
        bool is_cut = (cur_stage == 3 || cur_stage == 5 || cur_stage == 7 || cur_stage == 9 || cur_stage == 11);
        double m = is_cut ? nd.area_um2 : nd.perim_um;
        if (m > 0.0) atomicAdd(&root_cond_metric[r], m);
    }
}

__global__ void k_stage_eval(
    uint32_t n_nodes,
    const uint32_t* __restrict__ parent,
    const double* __restrict__ root_gate_lv,
    const double* __restrict__ root_gate_mv,
    const double* __restrict__ root_diode,
    const double* __restrict__ root_cond_metric,
    double mult_factor, // thickness (um) for metal/poly, 1.0 for contact/via
    double limit_val,   // 200 (Poly2), 10 (Contact), 400 (Metal1-5), 20 (Via1-4)
    int use_diode,      // 0 for ANT.1/ANT.8, 1 for ANT.16 (M1-5 & V1-4)
    uint32_t* __restrict__ out_vios,
    uint32_t* __restrict__ out_max_ratio_bits
) {
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_nodes || parent[r] != r) return;
    double cond = root_cond_metric[r];
    if (cond <= 0.0) return;

    double glv = root_gate_lv[r];
    double gmv = root_gate_mv[r];
    double d   = use_diode ? root_diode[r] : 0.0;

    double num = cond * mult_factor;
    double worst = 0.0;
    bool vio = false;

    if (glv > 1e-9) {
        double denom = glv + 2.0 * d; // official GF180MCU ANT.16_i (mf = 2 for thin 3.3V gate)
        double ar = num / denom;
        if (ar > worst) worst = ar;
        if (ar > limit_val) vio = true;
    }
    if (gmv > 1e-9) {
        double denom = gmv + 15.0 * d; // official GF180MCU ANT.16_ii (mf = 15 for thick 5V gate)
        double ar = num / denom;
        if (ar > worst) worst = ar;
        if (ar > limit_val) vio = true;
    }
    if (worst > 0.0) {
        float wf = (float)worst;
        if (!isinf(wf) && wf >= 0.0f) atomicMax(out_max_ratio_bits, __float_as_uint(wf));
    }
    if (vio) atomicAdd(out_vios, 1u);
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
    std::vector<Ant3Node> nodes(n_nodes);
    std::vector<Ant3Link> links(n_links);
    if (fread(nodes.data(), sizeof(Ant3Node), n_nodes, f) != n_nodes ||
        (n_links > 0 && fread(links.data(), sizeof(Ant3Link), n_links, f) != n_links)) {
        fprintf(stderr, "ERROR: Truncated IG3A0001 body in %s\n", argv[1]); fclose(f); return 1;
    }
    fclose(f);

    // Fail-closed host validation: reject OOB link indices, invalid stages, or NaN/negative areas!
    for (uint32_t i = 0; i < n_nodes; ++i) {
        if (nodes[i].stage > 12 || !std::isfinite(nodes[i].area_um2) || !std::isfinite(nodes[i].perim_um) ||
            nodes[i].area_um2 < 0.0 || nodes[i].perim_um < 0.0) {
            fprintf(stderr, "ERROR: Invalid/NaN node[%u] (stage=%u area=%g perim=%g) in %s\n",
                    i, nodes[i].stage, nodes[i].area_um2, nodes[i].perim_um, argv[1]);
            return 1;
        }
    }
    for (uint32_t i = 0; i < n_links; ++i) {
        if (links[i].u >= n_nodes || links[i].v >= n_nodes || links[i].link_stage > 12) {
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

    Ant3Node* d_nodes = nullptr; Ant3Link* d_links = nullptr;
    uint32_t *d_par = nullptr, *d_par2 = nullptr, *d_chg = nullptr, *d_vios = nullptr, *d_maxr = nullptr;
    double *d_glv = nullptr, *d_gmv = nullptr, *d_dio = nullptr, *d_cm = nullptr;
    HIP_CHECK(hipMalloc(&d_nodes, nodes.size() * sizeof(Ant3Node)));
    HIP_CHECK(hipMalloc(&d_links, std::max<size_t>(1, links.size()) * sizeof(Ant3Link)));
    HIP_CHECK(hipMalloc(&d_par, (size_t)n_nodes * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_par2, (size_t)n_nodes * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_chg, sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_vios, sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_maxr, sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_glv, (size_t)n_nodes * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_gmv, (size_t)n_nodes * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_dio, (size_t)n_nodes * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_cm,  (size_t)n_nodes * sizeof(double)));

    HIP_CHECK(hipMemcpy(d_nodes, nodes.data(), nodes.size() * sizeof(Ant3Node), hipMemcpyHostToDevice));
    if (n_links > 0) HIP_CHECK(hipMemcpy(d_links, links.data(), links.size() * sizeof(Ant3Link), hipMemcpyHostToDevice));

    // Exact GF180MCU gf180mcuD 5LM 11K thicknesses from official gf180mcu.drc & antenna.rb
    double top_thick = (mode == 6) ? 0.69 : (mode == 9) ? 0.99 : (mode == 30) ? 3.035 : 1.19;
    struct StageSpec { uint32_t st; const char* name; double mult; double lim; int diode; };
    const StageSpec STAGES[11] = {
        { 2, "ANT.1  Poly2  ", 0.20, 200.0, 0},
        { 3, "ANT.8  Contact", 1.00,  10.0, 0},
        { 4, "ANT.16 Metal1 ", 0.54, 400.0, 1},
        { 5, "ANT.16 Via1   ", 1.00,  20.0, 1},
        { 6, "ANT.16 Metal2 ", 0.54, 400.0, 1},
        { 7, "ANT.16 Via2   ", 1.00,  20.0, 1},
        { 8, "ANT.16 Metal3 ", 0.54, 400.0, 1},
        { 9, "ANT.16 Via3   ", 1.00,  20.0, 1},
        {10, "ANT.16 Metal4 ", 0.54, 400.0, 1},
        {11, "ANT.16 Via4   ", 1.00,  20.0, 1},
        {12, "ANT.16 Metal5 ", top_thick, 400.0, 1},
    };

    printf("==============================================================================\n");
    printf("  IronGPU-Antenna3D: BOTTOM-UP PER-LAYER GPU UNION-FIND ANTENNA (GF180MCU)\n");
    printf("  Device %d: %s | Nodes: %u | Links: %u\n", gpu_id, prop.name, n_nodes, n_links);
    printf("==============================================================================\n");

    hipLaunchKernelGGL(k_uf_init, dim3((n_nodes + 255) / 256), dim3(256), 0, 0, d_par, n_nodes);
    HIP_CHECK_LAUNCH();
    HIP_CHECK(hipDeviceSynchronize());

    double tot_ms = 0.0;
    uint32_t tot_vios = 0;
    for (int si = 0; si < 11; ++si) {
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
        HIP_CHECK(hipMemset(d_glv, 0, (size_t)n_nodes * sizeof(double)));
        HIP_CHECK(hipMemset(d_gmv, 0, (size_t)n_nodes * sizeof(double)));
        HIP_CHECK(hipMemset(d_dio, 0, (size_t)n_nodes * sizeof(double)));
        HIP_CHECK(hipMemset(d_cm,  0, (size_t)n_nodes * sizeof(double)));
        HIP_CHECK(hipMemset(d_vios, 0, 4));
        HIP_CHECK(hipMemset(d_maxr, 0, 4));

        hipLaunchKernelGGL(k_stage_accum, dim3((n_nodes + 255) / 256), dim3(256), 0, 0,
                           d_nodes, n_nodes, d_par, S.st, d_glv, d_gmv, d_dio, d_cm);
        HIP_CHECK_LAUNCH();
        hipLaunchKernelGGL(k_stage_eval, dim3((n_nodes + 255) / 256), dim3(256), 0, 0,
                           n_nodes, d_par, d_glv, d_gmv, d_dio, d_cm, S.mult, S.lim, S.diode, d_vios, d_maxr);
        HIP_CHECK_LAUNCH();
        HIP_CHECK(hipDeviceSynchronize());
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

        uint32_t hv = 0, hmb = 0;
        HIP_CHECK(hipMemcpy(&hv, d_vios, 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&hmb, d_maxr, 4, hipMemcpyDeviceToHost));
        float mr = 0.0f; memcpy(&mr, &hmb, 4);
        printf("  %s | Limit=%5.0f:1 | Max Island Ratio=%8.1f:1 | Vios=%4u | %5.2f ms\n",
               S.name, S.lim, mr, hv, ms);
        tot_ms += ms;
        tot_vios += hv;
    }

    printf("==============================================================================\n");
    printf("  TOTAL 11-STAGE GPU TIME: %.2f ms | Total Violations: %u | VERDICT: %s\n",
           tot_ms, tot_vios, tot_vios == 0 ? "CLEAN (0 ANTENNA VIOLATIONS)" : "VIOLATIONS FOUND!");
    printf("==============================================================================\n");

    HIP_CHECK(hipFree(d_nodes)); HIP_CHECK(hipFree(d_links)); HIP_CHECK(hipFree(d_par)); HIP_CHECK(hipFree(d_par2));
    HIP_CHECK(hipFree(d_chg)); HIP_CHECK(hipFree(d_vios)); HIP_CHECK(hipFree(d_maxr));
    HIP_CHECK(hipFree(d_glv)); HIP_CHECK(hipFree(d_gmv)); HIP_CHECK(hipFree(d_dio)); HIP_CHECK(hipFree(d_cm));
    return tot_vios == 0 ? 0 : 2;
}
