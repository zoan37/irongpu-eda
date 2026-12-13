// ============================================================================
// IronGPU-STA: AMD ROCm/HIP Full-Chip 6-Corner GPU Static Timing Analysis,
// 102,400-Die Spatial+Random SSTA & Adversarial Clock-Glitch Race Prover
// ============================================================================
// Target: IronSE-02 Rev 2.4 GlobalFoundries GF180MCU 1x0p5 Post-Route Silicon
// Runs on AMD Radeon AI PRO R9700 (gfx1201, 32 GiB VRAM, ROCm/HIP)
// ============================================================================
#include "gpu_compat.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define HIP_CHECK(call) do { \
    hipError_t e = (call); \
    if (e != hipSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

static const char* CORNER_NAMES[6] = {
    "nom_tt_025C_3v30",
    "max_ss_125C_3v00",
    "min_ff_n40C_3v60",
    "nom_tt_025C_5v00",
    "max_ss_125C_4v50",
    "min_ff_n40C_5v50",
};

static const char* MOD_NAMES[7] = {
    "VAULT_UNLOCK_PAIR",
    "VAULT_LOCKSTEP_60",
    "VAULT_DATA",
    "SHA256_HMAC",
    "SPI_SLAVE",
    "PUF_TRNG_CANARY",
    "TOP_OTHER",
};

// Fast deterministic GPU PRNG -> Box-Muller standard normal N(0, 1)
__device__ __forceinline__ uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float rand_norm(uint32_t seed1, uint32_t seed2) {
    uint32_t h1 = hash32(seed1 ^ (seed2 * 0x9e3779b9u));
    uint32_t h2 = hash32(h1 ^ 0x85ebca6bu);
    float u1 = ((h1 & 0x00FFFFFFu) + 1.0f) * (1.0f / 16777217.0f);
    float u2 = ((h2 & 0x00FFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

// ----------------------------------------------------------------------------
// KERNEL 1: Exact 6-Corner Full-Chip STA (all 6 corners in parallel!)
// ----------------------------------------------------------------------------
__global__ void k_sta_init_ff(
    int n_ff, int n_node,
    const float* __restrict__ ff_clk_min,
    const float* __restrict__ ff_clk_max,
    const float* __restrict__ ff_c2q_min,
    const float* __restrict__ ff_c2q_max,
    float* __restrict__ aat_min,
    float* __restrict__ aat_max
) {
    int fi = blockIdx.x * blockDim.x + threadIdx.x;
    int c  = blockIdx.y;
    if (fi >= n_ff) return;
    int foff = c * n_ff + fi;
    int noff = c * n_node + fi;
    aat_min[noff] = ff_clk_min[foff] + ff_c2q_min[foff];
    aat_max[noff] = ff_clk_max[foff] + ff_c2q_max[foff];
}

__global__ void k_sta_level(
    int g_start, int g_count, int n_ff, int n_gate, int n_node, int max_fanin,
    const uint32_t* __restrict__ gate_n_in,
    const int32_t*  __restrict__ gate_in_node,
    const float*    __restrict__ gate_d_min,
    const float*    __restrict__ gate_d_max,
    float*          __restrict__ aat_min,
    float*          __restrict__ aat_max
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int c   = blockIdx.y;
    if (idx >= g_count) return;
    int gi = g_start + idx;
    uint32_t nin = gate_n_in[gi];
    int in_base = gi * max_fanin;
    int d_base  = (c * n_gate + gi) * max_fanin;
    int c_noff  = c * n_node;

    float best_max = -1e9f;
    float best_min =  1e9f;
    bool has_reg_src = false;
    for (uint32_t p = 0; p < nin; ++p) {
        int32_t src = gate_in_node[in_base + p];
        if (src < 0) continue; // Primary input / constant
        float s_max = aat_max[c_noff + src];
        float s_min = aat_min[c_noff + src];
        if (s_max < -1e8f) continue; // Unlaunched PI-only cone
        has_reg_src = true;
        float vmax = s_max + gate_d_max[d_base + p];
        float vmin = s_min + gate_d_min[d_base + p];
        if (vmax > best_max) best_max = vmax;
        if (vmin < best_min) best_min = vmin;
    }
    if (!has_reg_src) {
        best_max = -1e9f;
        best_min =  1e9f;
    }
    aat_max[c_noff + n_ff + gi] = best_max;
    aat_min[c_noff + n_ff + gi] = best_min;
}

__global__ void k_sta_check_ff(
    int n_ff, int n_node, float clk_period_ns,
    const int32_t* __restrict__ ff_d_node,
    const float*   __restrict__ ff_clk_min,
    const float*   __restrict__ ff_clk_max,
    const float*   __restrict__ ff_setup,
    const float*   __restrict__ ff_hold,
    const float*   __restrict__ ff_dw_min,
    const float*   __restrict__ ff_dw_max,
    const float*   __restrict__ aat_min,
    const float*   __restrict__ aat_max,
    float*         __restrict__ out_tfail,
    float*         __restrict__ out_setup_slk,
    float*         __restrict__ out_hold_slk
) {
    int fi = blockIdx.x * blockDim.x + threadIdx.x;
    int c  = blockIdx.y;
    if (fi >= n_ff) return;
    int foff = c * n_ff + fi;
    int32_t dn = ff_d_node[fi];
    if (dn < 0) {
        out_tfail[foff]     = 0.0f;
        out_setup_slk[foff] = clk_period_ns;
        out_hold_slk[foff]  = 10.0f;
        return;
    }
    float d_max = aat_max[c * n_node + dn];
    float d_min = aat_min[c * n_node + dn];
    if (d_max < -1e8f) {
        out_tfail[foff]     = 0.0f;
        out_setup_slk[foff] = clk_period_ns;
        out_hold_slk[foff]  = 10.0f;
        return;
    }
    float arr_max = d_max + ff_dw_max[foff];
    float arr_min = d_min + ff_dw_min[foff];
    float t_fail  = arr_max - ff_clk_min[foff] + ff_setup[foff];
    float su_slk  = clk_period_ns - t_fail;
    float hd_slk  = arr_min - (ff_clk_max[foff] + ff_hold[foff]);
    out_tfail[foff]     = t_fail;
    out_setup_slk[foff] = su_slk;
    out_hold_slk[foff]  = hd_slk;
}

// ----------------------------------------------------------------------------
// KERNEL 2: Batched Full-Chip Spatial+Random SSTA (B dies simultaneously!)
// Grid: x = node/gate/ff index, y = die index within batch [0..B-1]
// ----------------------------------------------------------------------------
__global__ void k_ssta_init_ff(
    int n_ff, int n_node, int die_base,
    float sig_global, float sig_spatial, float sig_local,
    const float* __restrict__ node_x,
    const float* __restrict__ node_y,
    const float* __restrict__ ff_clk_max,
    const float* __restrict__ ff_c2q_max,
    float*       __restrict__ aat_max
) {
    int fi = blockIdx.x * blockDim.x + threadIdx.x;
    int b  = blockIdx.y;
    if (fi >= n_ff) return;
    uint32_t die_id = (uint32_t)(die_base + b);
    float g_die = rand_norm(die_id, 0x1111u) * sig_global;
    float sx    = rand_norm(die_id, 0x2222u) * sig_spatial;
    float sy    = rand_norm(die_id, 0x3333u) * sig_spatial;
    float loc   = rand_norm(die_id * 1315423911u + (uint32_t)fi, 0x4444u) * sig_local;
    float scale_clk = fmaxf(0.55f, 1.0f + g_die + sx * node_x[fi] + sy * node_y[fi] + 0.35f * loc);
    float scale_q   = fmaxf(0.55f, 1.0f + g_die + sx * node_x[fi] + sy * node_y[fi] + loc);
    aat_max[(size_t)b * n_node + fi] = ff_clk_max[fi] * scale_clk + ff_c2q_max[fi] * scale_q;
}

__global__ void k_ssta_level(
    int g_start, int g_count, int n_ff, int n_node, int max_fanin, int die_base,
    float sig_global, float sig_spatial, float sig_local,
    const float*    __restrict__ node_x,
    const float*    __restrict__ node_y,
    const uint32_t* __restrict__ gate_n_in,
    const int32_t*  __restrict__ gate_in_node,
    const float*    __restrict__ gate_d_max,
    float*          __restrict__ aat_max
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int b   = blockIdx.y;
    if (idx >= g_count) return;
    int gi = g_start + idx;
    int ni = n_ff + gi;
    uint32_t die_id = (uint32_t)(die_base + b);
    float g_die = rand_norm(die_id, 0x1111u) * sig_global;
    float sx    = rand_norm(die_id, 0x2222u) * sig_spatial;
    float sy    = rand_norm(die_id, 0x3333u) * sig_spatial;
    float loc   = rand_norm(die_id * 2654435761u + (uint32_t)ni, 0x5555u) * sig_local;
    float scale = fmaxf(0.55f, 1.0f + g_die + sx * node_x[ni] + sy * node_y[ni] + loc);

    uint32_t nin = gate_n_in[gi];
    int in_base  = gi * max_fanin;
    size_t boff  = (size_t)b * n_node;
    float best   = -1e9f;
    for (uint32_t p = 0; p < nin; ++p) {
        int32_t src = gate_in_node[in_base + p];
        if (src < 0) continue;
        float sv = aat_max[boff + src];
        if (sv < -1e8f) continue;
        float v = sv + gate_d_max[in_base + p] * scale;
        if (v > best) best = v;
    }
    aat_max[boff + ni] = best;
}

// Reduce per-die worst T_fail across all FFs + per-module (VAULT_UNLOCK, VAULT_LS, SHA256)
__global__ void k_ssta_reduce_dies(
    int n_ff, int n_node, int die_base,
    float sig_global, float sig_spatial, float sig_local,
    const int32_t*  __restrict__ ff_d_node,
    const uint32_t* __restrict__ ff_mod,
    const float*    __restrict__ node_x,
    const float*    __restrict__ node_y,
    const float*    __restrict__ ff_clk_min,
    const float*    __restrict__ ff_setup,
    const float*    __restrict__ ff_dw_max,
    const float*    __restrict__ aat_max,
    float*          __restrict__ die_chip_tfail,
    float*          __restrict__ die_sha_tfail,
    float*          __restrict__ die_unlk_tfail,
    float*          __restrict__ die_ls_tfail
) {
    // One block per die!
    int b = blockIdx.x;
    int tid = threadIdx.x;
    uint32_t die_id = (uint32_t)(die_base + b);
    float g_die = rand_norm(die_id, 0x1111u) * sig_global;
    float sx    = rand_norm(die_id, 0x2222u) * sig_spatial;
    float sy    = rand_norm(die_id, 0x3333u) * sig_spatial;
    size_t boff = (size_t)b * n_node;

    float m_chip = 0.0f, m_sha = 0.0f, m_unlk = 0.0f, m_ls = 0.0f;
    for (int fi = tid; fi < n_ff; fi += blockDim.x) {
        int32_t dn = ff_d_node[fi];
        if (dn < 0) continue;
        float d_max = aat_max[boff + dn];
        if (d_max < -1e8f) continue;
        float loc = rand_norm(die_id * 1315423911u + (uint32_t)fi, 0x4444u) * sig_local;
        float scale_c = fmaxf(0.55f, 1.0f + g_die + sx * node_x[fi] + sy * node_y[fi] + 0.35f * loc);
        float scale_s = fmaxf(0.55f, 1.0f + g_die + sx * node_x[fi] + sy * node_y[fi] + loc);
        float tf = (d_max + ff_dw_max[fi] * scale_s) - ff_clk_min[fi] * scale_c + ff_setup[fi] * scale_s;
        if (tf > m_chip) m_chip = tf;
        uint32_t mod = ff_mod[fi];
        if (mod == 3 && tf > m_sha)  m_sha  = tf;
        if (mod == 0 && tf > m_unlk) m_unlk = tf;
        if ((mod == 0 || mod == 1) && tf > m_ls) m_ls = tf;
    }

    __shared__ float s_chip[256], s_sha[256], s_unlk[256], s_ls[256];
    s_chip[tid] = m_chip;
    s_sha[tid]  = m_sha;
    s_unlk[tid] = m_unlk;
    s_ls[tid]   = m_ls;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_chip[tid + s] > s_chip[tid]) s_chip[tid] = s_chip[tid + s];
            if (s_sha[tid + s]  > s_sha[tid])  s_sha[tid]  = s_sha[tid + s];
            if (s_unlk[tid + s] > s_unlk[tid]) s_unlk[tid] = s_unlk[tid + s];
            if (s_ls[tid + s]   > s_ls[tid])   s_ls[tid]   = s_ls[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        die_chip_tfail[die_base + b] = s_chip[0];
        die_sha_tfail[die_base + b]  = s_sha[0];
        die_unlk_tfail[die_base + b] = s_unlk[0];
        die_ls_tfail[die_base + b]   = s_ls[0];
    }
}

// Stage 4: Batched 102,400-die Hold SSTA (min arrival path at tightest 5.5V/-40C corner!)
__global__ void k_ssta_hold_init_ff(
    int n_ff, int n_node, int die_base,
    float sig_global, float sig_spatial, float sig_local,
    const float* __restrict__ node_x,
    const float* __restrict__ node_y,
    const float* __restrict__ ff_clk_min,
    const float* __restrict__ ff_c2q_min,
    float*       __restrict__ aat_min
) {
    int fi = blockIdx.x * blockDim.x + threadIdx.x;
    int b  = blockIdx.y;
    if (fi >= n_ff) return;
    uint32_t die_id = (uint32_t)(die_base + b);
    float g_die = rand_norm(die_id, 0x1111u) * sig_global;
    float sx    = rand_norm(die_id, 0x2222u) * sig_spatial;
    float sy    = rand_norm(die_id, 0x3333u) * sig_spatial;
    float loc   = rand_norm(die_id * 1315423911u + (uint32_t)fi, 0x4444u) * sig_local;
    float scale_clk = fmaxf(0.55f, 1.0f + g_die + sx * node_x[fi] + sy * node_y[fi] + 0.35f * loc);
    float scale_q   = fmaxf(0.55f, 1.0f + g_die + sx * node_x[fi] + sy * node_y[fi] + loc);
    aat_min[(size_t)b * n_node + fi] = ff_clk_min[fi] * scale_clk + ff_c2q_min[fi] * scale_q;
}

__global__ void k_ssta_hold_level(
    int g_start, int g_count, int n_ff, int n_node, int max_fanin, int die_base,
    float sig_global, float sig_spatial, float sig_local,
    const float*    __restrict__ node_x,
    const float*    __restrict__ node_y,
    const uint32_t* __restrict__ gate_n_in,
    const int32_t*  __restrict__ gate_in_node,
    const float*    __restrict__ gate_d_min,
    float*          __restrict__ aat_min
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int b   = blockIdx.y;
    if (idx >= g_count) return;
    int gi = g_start + idx;
    int ni = n_ff + gi;
    uint32_t die_id = (uint32_t)(die_base + b);
    float g_die = rand_norm(die_id, 0x1111u) * sig_global;
    float sx    = rand_norm(die_id, 0x2222u) * sig_spatial;
    float sy    = rand_norm(die_id, 0x3333u) * sig_spatial;
    float loc   = rand_norm(die_id * 2654435761u + (uint32_t)ni, 0x5555u) * sig_local;
    float scale = fmaxf(0.55f, 1.0f + g_die + sx * node_x[ni] + sy * node_y[ni] + loc);

    uint32_t nin = gate_n_in[gi];
    int in_base  = gi * max_fanin;
    size_t boff  = (size_t)b * n_node;
    float best   = 1e9f;
    for (uint32_t p = 0; p < nin; ++p) {
        int32_t src = gate_in_node[in_base + p];
        if (src < 0) continue;
        float sv = aat_min[boff + src];
        if (sv > 1e8f) continue;
        float v = sv + gate_d_min[in_base + p] * scale;
        if (v < best) best = v;
    }
    aat_min[boff + ni] = best;
}

__global__ void k_ssta_hold_reduce(
    int n_ff, int n_node, int die_base,
    float sig_global, float sig_spatial, float sig_local,
    const int32_t*  __restrict__ ff_d_node,
    const float*    __restrict__ node_x,
    const float*    __restrict__ node_y,
    const float*    __restrict__ ff_clk_max,
    const float*    __restrict__ ff_hold,
    const float*    __restrict__ ff_dw_min,
    const float*    __restrict__ aat_min,
    float*          __restrict__ die_min_hold
) {
    int b = blockIdx.x, tid = threadIdx.x;
    uint32_t die_id = (uint32_t)(die_base + b);
    float g_die = rand_norm(die_id, 0x1111u) * sig_global;
    float sx    = rand_norm(die_id, 0x2222u) * sig_spatial;
    float sy    = rand_norm(die_id, 0x3333u) * sig_spatial;
    size_t boff = (size_t)b * n_node;
    float mh = 1e9f;
    for (int fi = tid; fi < n_ff; fi += blockDim.x) {
        int32_t dn = ff_d_node[fi];
        if (dn < 0) continue;
        float d_min = aat_min[boff + dn];
        if (d_min > 1e8f) continue;
        float loc = rand_norm(die_id * 1315423911u + (uint32_t)fi, 0x4444u) * sig_local;
        float scale_c = fmaxf(0.55f, 1.0f + g_die + sx * node_x[fi] + sy * node_y[fi] + 0.35f * loc);
        float scale_h = fmaxf(0.55f, 1.0f + g_die + sx * node_x[fi] + sy * node_y[fi] + loc);
        float hs = (d_min + ff_dw_min[fi] * scale_h) - (ff_clk_max[fi] * scale_c + ff_hold[fi] * scale_h);
        if (hs < mh) mh = hs;
    }
    __shared__ float sh[256];
    sh[tid] = mh;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sh[tid + s] < sh[tid]) sh[tid] = sh[tid + s];
        __syncthreads();
    }
    if (tid == 0) die_min_hold[die_base + b] = sh[0];
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <sta_graph.bin> [gpu_id=1] [n_dies=102400]\n", argv[0]);
        return 1;
    }
    const char* bin_path = argv[1];
    int gpu_id = (argc > 2) ? atoi(argv[2]) : 1;
    int n_dies = (argc > 3) ? atoi(argv[3]) : 102400;

    int dev_count = 0;
    HIP_CHECK(hipGetDeviceCount(&dev_count));
    if (gpu_id >= dev_count) gpu_id = 0;
    HIP_CHECK(hipSetDevice(gpu_id));
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, gpu_id));
    printf("============================================================================\n");
    printf(" IronGPU-STA: AMD ROCm/HIP Full-Chip 6-Corner STA + Spatial SSTA + Glitch Proof\n");
    printf(" GPU %d: %s (%d CUs, %.1f GiB VRAM, Wave%d)\n",
           gpu_id, prop.name, prop.multiProcessorCount, prop.totalGlobalMem / (1024.0*1024.0*1024.0), prop.warpSize);
    printf("============================================================================\n");

    // Load binary timing graph
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs) { fprintf(stderr, "Failed to open %s\n", bin_path); return 1; }
    uint32_t hdr[6];
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (hdr[0] != 0x53544131u) { fprintf(stderr, "Bad magic 0x%x\n", hdr[0]); return 1; }
    int n_ff = hdr[1], n_gate = hdr[2], n_lvl = hdr[3], n_corners = hdr[4], max_fanin = hdr[5];
    int n_node = n_ff + n_gate;
    printf("[Graph] %d sync FFs, %d comb gates, %d topological levels, %d foundry corners\n",
           n_ff, n_gate, n_lvl, n_corners);

    std::vector<uint32_t> lvl_starts(n_lvl + 1);
    std::vector<int32_t>  ff_d_node(n_ff);
    std::vector<uint32_t> ff_mod(n_ff);
    std::vector<uint32_t> gate_n_in(n_gate);
    std::vector<int32_t>  gate_in_node((size_t)n_gate * max_fanin);
    std::vector<float>    node_x(n_node), node_y(n_node);

    ifs.read(reinterpret_cast<char*>(lvl_starts.data()), lvl_starts.size() * sizeof(uint32_t));
    ifs.read(reinterpret_cast<char*>(ff_d_node.data()), ff_d_node.size() * sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(ff_mod.data()), ff_mod.size() * sizeof(uint32_t));
    ifs.read(reinterpret_cast<char*>(gate_n_in.data()), gate_n_in.size() * sizeof(uint32_t));
    ifs.read(reinterpret_cast<char*>(gate_in_node.data()), gate_in_node.size() * sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(node_x.data()), node_x.size() * sizeof(float));
    ifs.read(reinterpret_cast<char*>(node_y.data()), node_y.size() * sizeof(float));

    std::vector<float> ff_clk_min((size_t)n_corners * n_ff), ff_clk_max((size_t)n_corners * n_ff);
    std::vector<float> ff_c2q_min((size_t)n_corners * n_ff), ff_c2q_max((size_t)n_corners * n_ff);
    std::vector<float> ff_setup((size_t)n_corners * n_ff),   ff_hold((size_t)n_corners * n_ff);
    std::vector<float> ff_dw_min((size_t)n_corners * n_ff),  ff_dw_max((size_t)n_corners * n_ff);
    std::vector<float> gate_d_min((size_t)n_corners * n_gate * max_fanin);
    std::vector<float> gate_d_max((size_t)n_corners * n_gate * max_fanin);

    for (int c = 0; c < n_corners; ++c) {
        size_t foff = (size_t)c * n_ff;
        size_t goff = (size_t)c * n_gate * max_fanin;
        ifs.read(reinterpret_cast<char*>(&ff_clk_min[foff]), n_ff * sizeof(float));
        ifs.read(reinterpret_cast<char*>(&ff_clk_max[foff]), n_ff * sizeof(float));
        ifs.read(reinterpret_cast<char*>(&ff_c2q_min[foff]), n_ff * sizeof(float));
        ifs.read(reinterpret_cast<char*>(&ff_c2q_max[foff]), n_ff * sizeof(float));
        ifs.read(reinterpret_cast<char*>(&ff_setup[foff]),   n_ff * sizeof(float));
        ifs.read(reinterpret_cast<char*>(&ff_hold[foff]),    n_ff * sizeof(float));
        ifs.read(reinterpret_cast<char*>(&ff_dw_min[foff]),  n_ff * sizeof(float));
        ifs.read(reinterpret_cast<char*>(&ff_dw_max[foff]),  n_ff * sizeof(float));
        ifs.read(reinterpret_cast<char*>(&gate_d_min[goff]), (size_t)n_gate * max_fanin * sizeof(float));
        ifs.read(reinterpret_cast<char*>(&gate_d_max[goff]), (size_t)n_gate * max_fanin * sizeof(float));
    }

    // Upload graph + 6-corner SDF delays to R9700 VRAM
    int32_t *d_ff_d_node, *d_gate_in_node;
    uint32_t *d_ff_mod, *d_gate_n_in;
    float *d_node_x, *d_node_y;
    float *d_ff_clk_min, *d_ff_clk_max, *d_ff_c2q_min, *d_ff_c2q_max;
    float *d_ff_setup, *d_ff_hold, *d_ff_dw_min, *d_ff_dw_max;
    float *d_gate_d_min, *d_gate_d_max;
    float *d_aat_min, *d_aat_max, *d_tfail, *d_su_slk, *d_hd_slk;

    HIP_CHECK(hipMalloc(&d_ff_d_node,    n_ff * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_ff_mod,       n_ff * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_gate_n_in,    n_gate * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_gate_in_node, gate_in_node.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_node_x,       n_node * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_node_y,       n_node * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ff_clk_min,   ff_clk_min.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ff_clk_max,   ff_clk_max.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ff_c2q_min,   ff_c2q_min.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ff_c2q_max,   ff_c2q_max.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ff_setup,     ff_setup.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ff_hold,      ff_hold.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ff_dw_min,    ff_dw_min.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ff_dw_max,    ff_dw_max.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_gate_d_min,   gate_d_min.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_gate_d_max,   gate_d_max.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_aat_min,      (size_t)n_corners * n_node * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_aat_max,      (size_t)n_corners * n_node * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_tfail,        (size_t)n_corners * n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_su_slk,       (size_t)n_corners * n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_hd_slk,       (size_t)n_corners * n_ff * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_ff_d_node,    ff_d_node.data(),    n_ff * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ff_mod,       ff_mod.data(),       n_ff * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gate_n_in,    gate_n_in.data(),    n_gate * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gate_in_node, gate_in_node.data(), gate_in_node.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_node_x,       node_x.data(),       n_node * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_node_y,       node_y.data(),       n_node * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ff_clk_min,   ff_clk_min.data(),   ff_clk_min.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ff_clk_max,   ff_clk_max.data(),   ff_clk_max.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ff_c2q_min,   ff_c2q_min.data(),   ff_c2q_min.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ff_c2q_max,   ff_c2q_max.data(),   ff_c2q_max.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ff_setup,     ff_setup.data(),     ff_setup.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ff_hold,      ff_hold.data(),      ff_hold.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ff_dw_min,    ff_dw_min.data(),    ff_dw_min.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ff_dw_max,    ff_dw_max.data(),    ff_dw_max.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gate_d_min,   gate_d_min.data(),   gate_d_min.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gate_d_max,   gate_d_max.data(),   gate_d_max.size() * sizeof(float), hipMemcpyHostToDevice));

    // ========================================================================
    // STAGE 1: Exact 6-Corner Full-Chip GPU Static Timing Analysis (timed!)
    // ========================================================================
    const float CLK_PERIOD = 75.0f;
    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));

    // Warmup + timed 10x average
    for (int rep = 0; rep < 11; ++rep) {
        if (rep == 1) HIP_CHECK(hipEventRecord(ev0));
        dim3 g_ff((n_ff + 255) / 256, n_corners);
        hipLaunchKernelGGL(k_sta_init_ff, g_ff, dim3(256), 0, 0,
            n_ff, n_node, d_ff_clk_min, d_ff_clk_max, d_ff_c2q_min, d_ff_c2q_max, d_aat_min, d_aat_max);
        for (int lv = 0; lv < n_lvl; ++lv) {
            int gs = lvl_starts[lv], gc = lvl_starts[lv + 1] - gs;
            if (gc <= 0) continue;
            dim3 g_lv((gc + 255) / 256, n_corners);
            hipLaunchKernelGGL(k_sta_level, g_lv, dim3(256), 0, 0,
                gs, gc, n_ff, n_gate, n_node, max_fanin,
                d_gate_n_in, d_gate_in_node, d_gate_d_min, d_gate_d_max, d_aat_min, d_aat_max);
        }
        hipLaunchKernelGGL(k_sta_check_ff, g_ff, dim3(256), 0, 0,
            n_ff, n_node, CLK_PERIOD, d_ff_d_node, d_ff_clk_min, d_ff_clk_max,
            d_ff_setup, d_ff_hold, d_ff_dw_min, d_ff_dw_max,
            d_aat_min, d_aat_max, d_tfail, d_su_slk, d_hd_slk);
    }
    HIP_CHECK(hipEventRecord(ev1));
    HIP_CHECK(hipEventSynchronize(ev1));
    float ms_sta10 = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms_sta10, ev0, ev1));
    float ms_sta = ms_sta10 / 10.0f;

    std::vector<float> h_tfail((size_t)n_corners * n_ff);
    std::vector<float> h_su_slk((size_t)n_corners * n_ff);
    std::vector<float> h_hd_slk((size_t)n_corners * n_ff);
    std::vector<float> h_aat_min((size_t)n_corners * n_node);
    std::vector<float> h_aat_max((size_t)n_corners * n_node);
    HIP_CHECK(hipMemcpy(h_tfail.data(),   d_tfail,   h_tfail.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_su_slk.data(),  d_su_slk,  h_su_slk.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_hd_slk.data(),  d_hd_slk,  h_hd_slk.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_aat_min.data(), d_aat_min, h_aat_min.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_aat_max.data(), d_aat_max, h_aat_max.size() * sizeof(float), hipMemcpyDeviceToHost));

    printf("\n[STAGE 1] FULL 6-CORNER GPU STA COMPLETED IN %.3f ms (%.0f us per corner!)\n",
           ms_sta, (ms_sta * 1000.0f) / n_corners);
    printf("  Corner              | Worst T_fail |   Fmax   | Setup WNS (75ns) | Hold WNS | Viols\n");
    printf("  --------------------+--------------+----------+------------------+----------+------\n");
    for (int c = 0; c < n_corners; ++c) {
        float max_tf = 0.0f, min_su = 1e9f, min_hd = 1e9f;
        int su_v = 0, hd_v = 0;
        for (int fi = 0; fi < n_ff; ++fi) {
            size_t i = (size_t)c * n_ff + fi;
            if (h_tfail[i] > max_tf) max_tf = h_tfail[i];
            if (h_su_slk[i] < min_su) min_su = h_su_slk[i];
            if (h_hd_slk[i] < min_hd) min_hd = h_hd_slk[i];
            if (h_su_slk[i] < 0.0f) su_v++;
            if (h_hd_slk[i] < 0.0f) hd_v++;
        }
        printf("  %-19s | %9.3f ns | %5.1f MHz| %+13.3f ns | %+5.3f ns | %d/%d\n",
               CORNER_NAMES[c], max_tf, 1000.0f / max_tf, min_su, min_hd, su_v, hd_v);
    }

    // ========================================================================
    // STAGE 2: Per-Module Adversarial Clock-Glitch Race Analysis!
    // ========================================================================
    printf("\n[STAGE 2] ADVERSARIAL SINGLE-CYCLE CLOCK-GLITCH RACE MAP (Which subsystem breaks FIRST?)\n");
    for (int c_idx : {0, 1, 3}) {
        printf("\n  --- Corner: %s ---\n", CORNER_NAMES[c_idx]);
        printf("  Subsystem            |  FFs | Max T_fail (breaks 1st) |  Break Fmax | Med T_fail | Hazard Spread\n");
        printf("  ---------------------+------+-------------------------+-------------+------------+--------------\n");
        for (int m = 0; m < 7; ++m) {
            std::vector<float> tfs;
            float max_haz = 0.0f;
            for (int fi = 0; fi < n_ff; ++fi) {
                if ((int)ff_mod[fi] != m) continue;
                float tf = h_tfail[(size_t)c_idx * n_ff + fi];
                if (tf > 0.01f) tfs.push_back(tf);
                int32_t dn = ff_d_node[fi];
                if (dn >= 0) {
                    float a1 = h_aat_max[(size_t)c_idx * n_node + dn];
                    float a0 = h_aat_min[(size_t)c_idx * n_node + dn];
                    if (a1 > -1e8f && a0 < 1e8f && (a1 - a0) > max_haz) max_haz = a1 - a0;
                }
            }
            if (tfs.empty()) continue;
            std::sort(tfs.begin(), tfs.end());
            float mx = tfs.back(), md = tfs[tfs.size() / 2];
            printf("  %-20s | %4zu | %18.3f ns | %8.1f MHz | %7.3f ns | %9.3f ns\n",
                   MOD_NAMES[m], tfs.size(), mx, 1000.0f / mx, md, max_haz);
        }
        // Print the exact 2 FFs of VAULT_UNLOCK_PAIR (unlk_m and unlk_s)
        printf("  Exact Vault Unlock Pair (unlk_m vs unlk_s): ");
        std::vector<float> upair;
        for (int fi = 0; fi < n_ff; ++fi) {
            if (ff_mod[fi] == 0) upair.push_back(h_tfail[(size_t)c_idx * n_ff + fi]);
        }
        if (upair.size() == 2) {
            printf("FF0=%.3f ns (%.1f MHz), FF1=%.3f ns (%.1f MHz) | Delta=%.3f ns\n",
                   upair[0], 1000.0f/upair[0], upair[1], 1000.0f/upair[1], fabsf(upair[0]-upair[1]));
        } else {
            printf("count=%zu\n", upair.size());
        }
    }

    // ========================================================================
    // STAGE 3: 102,400-Die Full-Chip Spatial + Random SSTA on R9700 GPU!
    // ========================================================================
    const int BATCH = 2048;
    int n_batches = (n_dies + BATCH - 1) / BATCH;
    n_dies = n_batches * BATCH;

    float *d_ssta_aat, *d_die_chip, *d_die_sha, *d_die_unlk, *d_die_ls;
    HIP_CHECK(hipMalloc(&d_ssta_aat,  (size_t)BATCH * n_node * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_die_chip,  n_dies * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_die_sha,   n_dies * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_die_unlk,  n_dies * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_die_ls,    n_dies * sizeof(float)));

    // Run SSTA at nom_tt_025C_3v30 (corner 0) and max_ss_125C_3v00 (corner 1)
    for (int c_idx : {0, 1}) {
        size_t foff = (size_t)c_idx * n_ff;
        size_t goff = (size_t)c_idx * n_gate * max_fanin;
        HIP_CHECK(hipEventRecord(ev0));
        for (int bi = 0; bi < n_batches; ++bi) {
            int die_base = bi * BATCH;
            dim3 g_ff((n_ff + 255) / 256, BATCH);
            hipLaunchKernelGGL(k_ssta_init_ff, g_ff, dim3(256), 0, 0,
                n_ff, n_node, die_base, 0.04f, 0.02f, 0.03f,
                d_node_x, d_node_y, d_ff_clk_max + foff, d_ff_c2q_max + foff, d_ssta_aat);
            for (int lv = 0; lv < n_lvl; ++lv) {
                int gs = lvl_starts[lv], gc = lvl_starts[lv + 1] - gs;
                if (gc <= 0) continue;
                dim3 g_lv((gc + 255) / 256, BATCH);
                hipLaunchKernelGGL(k_ssta_level, g_lv, dim3(256), 0, 0,
                    gs, gc, n_ff, n_node, max_fanin, die_base, 0.04f, 0.02f, 0.03f,
                    d_node_x, d_node_y, d_gate_n_in, d_gate_in_node, d_gate_d_max + goff, d_ssta_aat);
            }
            hipLaunchKernelGGL(k_ssta_reduce_dies, dim3(BATCH), dim3(256), 0, 0,
                n_ff, n_node, die_base, 0.04f, 0.02f, 0.03f,
                d_ff_d_node, d_ff_mod, d_node_x, d_node_y,
                d_ff_clk_min + foff, d_ff_setup + foff, d_ff_dw_max + foff,
                d_ssta_aat, d_die_chip, d_die_sha, d_die_unlk, d_die_ls);
        }
        HIP_CHECK(hipEventRecord(ev1));
        HIP_CHECK(hipEventSynchronize(ev1));
        float ms_ssta = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms_ssta, ev0, ev1));

        std::vector<float> h_chip(n_dies), h_sha(n_dies), h_unlk(n_dies), h_ls(n_dies);
        HIP_CHECK(hipMemcpy(h_chip.data(), d_die_chip, n_dies * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_sha.data(),  d_die_sha,  n_dies * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_unlk.data(), d_die_unlk, n_dies * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_ls.data(),   d_die_ls,   n_dies * sizeof(float), hipMemcpyDeviceToHost));

        int pass_13m = 0, pass_20m = 0, sha_first = 0, ls_before_unlk = 0;
        double sum_f = 0.0, sum_margin = 0.0;
        float min_margin = 1e9f;
        for (int i = 0; i < n_dies; ++i) {
            float fmax = 1000.0f / h_chip[i];
            sum_f += fmax;
            if (h_chip[i] <= 75.0f) pass_13m++;
            if (h_chip[i] <= 50.0f) pass_20m++;
            float margin = h_sha[i] - h_unlk[i];
            sum_margin += margin;
            if (margin < min_margin) min_margin = margin;
            if (h_sha[i] > h_unlk[i]) sha_first++;
            if (h_ls[i] >= h_unlk[i]) ls_before_unlk++;
        }
        std::sort(h_chip.begin(), h_chip.end());
        double gate_evals = (double)n_dies * (double)n_gate;
        printf("\n[STAGE 3] %d-DIE FULL-CHIP SPATIAL+RANDOM SSTA (%s)\n", n_dies, CORNER_NAMES[c_idx]);
        printf("  GPU time: %.2f ms (%.2f BILLION gate-timing-evals/s!)\n",
               ms_ssta, (gate_evals / (ms_ssta * 1e-3)) / 1e9);
        printf("  Fmax: mean=%.2f MHz | 3-sigma=%.2f MHz | worst-of-%dk=%.2f MHz (T_max=%.2f ns)\n",
               sum_f / n_dies, 1000.0f / h_chip[(int)(n_dies * 0.99865)],
               n_dies / 1000, 1000.0f / h_chip.back(), h_chip.back());
        printf("  Silicon Yield @ 13.33 MHz (75ns): %d/%d (%.4f%%) | @ 20 MHz (50ns): %d/%d (%.4f%%)\n",
               pass_13m, n_dies, 100.0 * pass_13m / n_dies,
               pass_20m, n_dies, 100.0 * pass_20m / n_dies);
        printf("  CLOCK-GLITCH SAFETY PROOF: SHA256_HMAC breaks BEFORE unlk_m/s on %d/%d dies (%.4f%%)!\n",
               sha_first, n_dies, 100.0 * sha_first / n_dies);
        printf("  Safety margin (T_fail(SHA256) - T_fail(unlk)): mean=%+.2f ns, worst-die=%+.2f ns\n",
               sum_margin / n_dies, min_margin);
    }

    // ========================================================================
    // STAGE 4: 102,400-Die Full-Chip HOLD SSTA @ Tightest 5.5V/-40C Corner!
    // ========================================================================
    {
        int c_idx = 5; // min_ff_n40C_5v50
        size_t foff = (size_t)c_idx * n_ff;
        size_t goff = (size_t)c_idx * n_gate * max_fanin;
        HIP_CHECK(hipEventRecord(ev0));
        for (int bi = 0; bi < n_batches; ++bi) {
            int die_base = bi * BATCH;
            dim3 g_ff((n_ff + 255) / 256, BATCH);
            hipLaunchKernelGGL(k_ssta_hold_init_ff, g_ff, dim3(256), 0, 0,
                n_ff, n_node, die_base, 0.04f, 0.02f, 0.03f,
                d_node_x, d_node_y, d_ff_clk_min + foff, d_ff_c2q_min + foff, d_ssta_aat);
            for (int lv = 0; lv < n_lvl; ++lv) {
                int gs = lvl_starts[lv], gc = lvl_starts[lv + 1] - gs;
                if (gc <= 0) continue;
                dim3 g_lv((gc + 255) / 256, BATCH);
                hipLaunchKernelGGL(k_ssta_hold_level, g_lv, dim3(256), 0, 0,
                    gs, gc, n_ff, n_node, max_fanin, die_base, 0.04f, 0.02f, 0.03f,
                    d_node_x, d_node_y, d_gate_n_in, d_gate_in_node, d_gate_d_min + goff, d_ssta_aat);
            }
            hipLaunchKernelGGL(k_ssta_hold_reduce, dim3(BATCH), dim3(256), 0, 0,
                n_ff, n_node, die_base, 0.04f, 0.02f, 0.03f,
                d_ff_d_node, d_node_x, d_node_y,
                d_ff_clk_max + foff, d_ff_hold + foff, d_ff_dw_min + foff,
                d_ssta_aat, d_die_chip);
        }
        HIP_CHECK(hipEventRecord(ev1));
        HIP_CHECK(hipEventSynchronize(ev1));
        float ms_hs = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms_hs, ev0, ev1));
        std::vector<float> h_hold(n_dies);
        HIP_CHECK(hipMemcpy(h_hold.data(), d_die_chip, n_dies * sizeof(float), hipMemcpyDeviceToHost));
        int hold_pass = 0;
        float min_h = 1e9f; double sum_h = 0.0;
        for (float v : h_hold) {
            sum_h += v;
            if (v < min_h) min_h = v;
            if (v >= 0.0f) hold_pass++;
        }
        printf("\n[STAGE 4] %d-DIE FULL-CHIP HOLD SSTA (%s, tightest fast-fast corner)\n", n_dies, CORNER_NAMES[c_idx]);
        printf("  GPU time: %.2f ms | Mean worst-hold=%+.3f ns | Worst-of-%dk=%+.3f ns | Hold Yield=%d/%d (%.4f%%)\n",
               ms_hs, sum_h / n_dies, n_dies / 1000, min_h, hold_pass, n_dies, 100.0 * hold_pass / n_dies);
    }

    printf("\n============================================================================\n");
    printf(" IronGPU-STA COMPLETE!\n");
    printf("============================================================================\n");
    return 0;
}
