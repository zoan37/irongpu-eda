// ============================================================================
// IronGPU-GateTVLA: Post-Synthesis GF180MCU Gate-Level Glitch-Aware GPU TVLA
// ============================================================================
// Simulates the ACTUAL Yosys+ABC mapped GF180MCU standard-cell netlist
// (e.g., 28,617 mapped standard cells: 24,816 combinational gates + 3,801 DFFs)
// bit-parallel on AMD ROCm/HIP or NVIDIA CUDA GPUs (64 traces/WG via uint64_t),
// measuring BOTH:
//   1. Full-netlist Transition Hamming Distance (HD across all mapped cells)
//   2. Skewed-arrival Glitch-Extended HD (modeling early/late logic-depth
//      combinational hazard glitches on every single mapped GF180MCU gate!)
// and computing 1st-Order (|t1|) & 2nd-Order (|t2|) Welch's t-test across
// EVERY SINGLE CLOCK CYCLE of SHA-256!
//
// Also includes a mandatory NIST FIPS 180-4 SHA-256("abc") bit-exact gate
// self-test AND a broken-PRNG control run to verify sensitivity.
// ============================================================================
#include "gpu_compat.h"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <chrono>

struct Gate {
    uint32_t out_net;
    uint8_t  op;
    uint8_t  n_in;
    uint8_t  early_mask;
    uint8_t  pad;
    uint32_t in[6];
};

struct Dff {
    uint32_t d_net;
    uint32_t q_net;
};

struct LevelRange {
    uint32_t start;
    uint32_t count;
};

struct PortMap {
    uint32_t rst_n;
    uint32_t wipe;
    uint32_t start;
    uint32_t init_iv;
    uint32_t share_out_en;
    uint32_t unmask_en;
    uint32_t block_w; // 512 (Wave 8 parallel) or 32 (Wave 9 word-streaming!)
    uint32_t block_a[512];
    uint32_t block_b[512];
    uint32_t block_c[512];
    uint32_t trng_rand[32];
    uint32_t jitter_bits[3];
    uint32_t digest_a[256];
    uint32_t digest_b[256];
    uint32_t digest_c[256];
    uint32_t digest[256];
    uint32_t done;
    uint32_t busy;
};

__device__ __forceinline__ uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t eval_op(
    uint8_t op, uint64_t a0, uint64_t a1, uint64_t a2,
    uint64_t a3, uint64_t a4, uint64_t a5
) {
    switch (op) {
        case 0:  return ~a0;                                              // inv / clkinv
        case 1:  return a0;                                               // buf
        case 2:  return a0 & a1;                                          // and2
        case 3:  return a0 & a1 & a2;                                     // and3
        case 4:  return a0 & a1 & a2 & a3;                                // and4
        case 5:  return ~(a0 & a1);                                       // nand2
        case 6:  return ~(a0 & a1 & a2);                                  // nand3
        case 7:  return ~(a0 & a1 & a2 & a3);                             // nand4
        case 8:  return a0 | a1;                                          // or2
        case 9:  return a0 | a1 | a2;                                     // or3
        case 10: return a0 | a1 | a2 | a3;                                // or4
        case 11: return ~(a0 | a1);                                       // nor2
        case 12: return ~(a0 | a1 | a2);                                  // nor3
        case 13: return ~(a0 | a1 | a2 | a3);                             // nor4
        case 14: return a0 ^ a1;                                          // xor2
        case 15: return a0 ^ a1 ^ a2;                                     // xor3
        case 16: return ~(a0 ^ a1);                                       // xnor2
        case 17: return ~(a0 ^ a1 ^ a2);                                  // xnor3
        case 18: return (a2 & a1) | (~a2 & a0);                           // mux2(I0,I1,S)
        case 19: return ~((a0 & a1) | a2);                                // aoi21
        case 20: return ~((a0 & a1) | (a2 & a3));                         // aoi22
        case 21: return ~((a0 & a1) | a2 | a3);                           // aoi211
        case 22: return ~((a0 & a1) | (a2 & a3) | a4);                    // aoi221
        case 23: return ~((a0 & a1) | (a2 & a3) | (a4 & a5));             // aoi222
        case 24: return ~((a0 | a1) & a2);                                // oai21
        case 25: return ~((a0 | a1) & (a2 | a3));                         // oai22
        case 26: return ~((a0 | a1) & a2 & a3);                           // oai211
        case 27: return ~((a0 | a1) & (a2 | a3) & a4);                    // oai221
        case 28: return ~((a0 | a1) & (a2 | a3) & (a4 | a5));             // oai222
        case 29: return ~((a0 | a1 | a2) & a3);                           // oai31
        case 30: return ~((a0 | a1 | a2) & (a3 | a4));                    // oai32
        case 31: return ~((a0 & a1 & a2) | a3);                           // aoi31
        case 32: return ~((a0 & a1 & a2) | (a3 & a4));                    // aoi32
        default: return 0ULL;
    }
}

// Each workgroup (256 threads) executes 64 parallel traces in lockstep across
// all 26,676 mapped GF180MCU cells, accumulating per-cycle shifted 4-moment
// statistics for BOTH Transition HD and Glitch-Extended HD!
static constexpr int MAX_CYC = 64000;

__global__ void gate_tvla_kernel(
    const Gate*       __restrict__ gates,
    const Dff*        __restrict__ dffs,
    const LevelRange* __restrict__ levels,
    const PortMap*    __restrict__ pm,
    uint32_t num_nets,
    uint32_t num_dffs,
    uint32_t num_levels,
    uint64_t*         __restrict__ net_curr_all,  // [gridDim.x * num_nets]
    uint64_t*         __restrict__ net_prev_all,  // [gridDim.x * num_nets]
    uint64_t*         __restrict__ dff_next_all,  // [gridDim.x * num_dffs]
    double*           __restrict__ out_moments,   // [gridDim.x * 2(model) * 2(cls) * MAX_CYC * 4(m1..m4)]
    uint32_t*         __restrict__ out_done_cyc,
    uint32_t*         __restrict__ out_abc_digest,// [8] words for NIST self-test
    int mode,            // 0 = NIST "abc" self-test, 1 = broken-PRNG control, 2 = full d=2 masked
    int batches_per_wg,
    int sim_cycles,
    uint64_t base_seed
) {
    const int wg  = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    uint64_t* net_curr = net_curr_all + (size_t)wg * num_nets;
    uint64_t* net_prev = net_prev_all + (size_t)wg * num_nets;
    uint64_t* dff_next = dff_next_all + (size_t)wg * num_dffs;

    // Shared memory per-lane transition & glitch counters for the 64 parallel traces!
    __shared__ uint32_t sh_hd[64];
    __shared__ uint32_t sh_gl[64];
    __shared__ uint32_t sh_done_flag;

    // Moment accumulator base for this workgroup
    // Layout: [model(0=HD,1=Glitch)][cls(0=Fixed,1=Rand)][cyc][mom(0..3)]
    const size_t wg_mom_stride = (size_t)2 * 2 * MAX_CYC * 4;
    double* my_mom = out_moments + (size_t)wg * wg_mom_stride;

    // Zero our moment buffer
    for (size_t i = tid; i < wg_mom_stride; i += nt) my_mom[i] = 0.0;
    __syncthreads();

    const int n_batches = (mode == 0) ? 1 : batches_per_wg;

    // NIST "abc" 512-bit padded message (big-endian word 0 = MSB bits [511:480])
    const uint32_t abc_w[16] = {
        0x61626380U, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0x00000018U
    };
    // Fixed TVLA secret block (non-trivial alternating entropy)
    const uint32_t fix_w[16] = {
        0xDEADBEEFU, 0xCAFEBABEU, 0x13579BDFU, 0x2468ACE0U,
        0xA5A55A5AU, 0x3C3CC3C3U, 0x0F1E2D3CU, 0x4B5A6978U,
        0x80000000U, 0x00000000U, 0x11223344U, 0x55667788U,
        0x99AABBCCU, 0xDDEEFF00U, 0x00000000U, 0x00000100U
    };

    __shared__ uint64_t sh_blk_a[512];
    __shared__ uint64_t sh_blk_b[512];
    __shared__ uint64_t sh_blk_c[512];

    for (int b = 0; b < n_batches; ++b) {
        // Initialize ALL nets to 0 (net 1 = all-ones)
        for (uint32_t n = tid; n < num_nets; n += nt) {
            uint64_t v = (n == 1) ? ~0ULL : 0ULL;
            net_curr[n] = v;
            net_prev[n] = v;
        }
        __syncthreads();

        // Build 64 parallel input blocks (lanes 0..31 = Fixed class, lanes 32..63 = Random class)
        // Each thread handles a subset of the 512 block bits!
        uint64_t rng = base_seed ^ ((uint64_t)wg * 0xD1B54A32D192ED03ULL)
                                 ^ ((uint64_t)b  * 0x94D049BB133111EBULL)
                                 ^ ((uint64_t)tid * 0xBF58476D1CE4E5B9ULL);
        splitmix64(rng);

        // Set constant control ports & 512-bit shared block_a / block_b / block_c
        for (int bit_idx = tid; bit_idx < 512; bit_idx += nt) {
            int w_idx = 15 - (bit_idx >> 5);
            int b_in_w = bit_idx & 31;
            uint64_t pt_bits = 0ULL;
            if (mode == 0) {
                pt_bits = ((abc_w[w_idx] >> b_in_w) & 1U) ? ~0ULL : 0ULL;
            } else {
                uint64_t fix_bit = ((fix_w[w_idx] >> b_in_w) & 1U) ? 0x00000000FFFFFFFFULL : 0ULL;
                uint64_t rnd_bit = splitmix64(rng) & 0xFFFFFFFF00000000ULL;
                pt_bits = fix_bit | rnd_bit;
            }
            uint64_t m1_bits = (mode == 1) ? 0ULL : splitmix64(rng);
            uint64_t m2_bits = (mode == 1) ? 0ULL : splitmix64(rng);
            uint64_t ba = pt_bits ^ m1_bits ^ m2_bits;
            uint64_t bb = m1_bits;
            uint64_t bc = m2_bits;
            sh_blk_a[bit_idx] = ba;
            sh_blk_b[bit_idx] = bb;
            sh_blk_c[bit_idx] = bc;
            if (pm->block_w == 512U) {
                net_curr[pm->block_a[bit_idx]] = ba;
                net_prev[pm->block_a[bit_idx]] = ba;
                net_curr[pm->block_b[bit_idx]] = bb;
                net_prev[pm->block_b[bit_idx]] = bb;
                net_curr[pm->block_c[bit_idx]] = bc;
                net_prev[pm->block_c[bit_idx]] = bc;
            }
        }
        if (tid < 32) {
            uint64_t tv = (mode == 1) ? 0ULL : splitmix64(rng);
            net_curr[pm->trng_rand[tid]] = tv;
            net_prev[pm->trng_rand[tid]] = tv;
        }
        if (tid == 0) {
            net_curr[pm->wipe]         = 0ULL;
            net_curr[pm->init_iv]      = ~0ULL;
            net_curr[pm->share_out_en] = ~0ULL;
            net_curr[pm->unmask_en]    = (mode == 0) ? ~0ULL : 0ULL; // Secret mode unmask_en=0 for TVLA!
            net_curr[pm->jitter_bits[0]] = 0ULL; // Cycle-aligned worst-case TVLA!
            net_curr[pm->jitter_bits[1]] = 0ULL;
            net_curr[pm->jitter_bits[2]] = 0ULL;
            sh_done_flag = 0;
        }
        __syncthreads();

        // Cycle loop:
        //   cyc 0..2: rst_n = 0 (reset all 3,800 DFFs cleanly)
        //   cyc 3..6: rst_n = 1, seed PRNG with fresh trng_rand
        //   cyc 7:    start = 1 (1-cycle pulse!)
        //   cyc 8..:  run full 64-round d=2 byte-serial SHA-256!
        const int total_cycs = (mode == 0) ? MAX_CYC : sim_cycles;
        for (int cyc = 0; cyc < total_cycs; ++cyc) {
            if (tid == 0) {
                net_curr[pm->rst_n] = (cyc < 3) ? 0ULL : ~0ULL;
                net_curr[pm->start] = (cyc == 7) ? ~0ULL : 0ULL;
            }
            // Wave 9 word-streaming block feed during ST_LOAD_MASK (cyc 8..23 -> word 0..15)
            if (pm->block_w == 32U && tid < 32) {
                int w = cyc - 8;
                if (w >= 0 && w < 16) {
                    int bit_idx = ((15 - w) << 5) | tid;
                    net_curr[pm->block_a[tid]] = sh_blk_a[bit_idx];
                    net_curr[pm->block_b[tid]] = sh_blk_b[bit_idx];
                    net_curr[pm->block_c[tid]] = sh_blk_c[bit_idx];
                } else {
                    net_curr[pm->block_a[tid]] = 0ULL;
                    net_curr[pm->block_b[tid]] = 0ULL;
                    net_curr[pm->block_c[tid]] = 0ULL;
                }
            }
            // Refresh trng_rand every cycle (simulating live TRNG; 0 in broken-PRNG control)
            if (tid < 32) {
                uint64_t tv = (mode == 1) ? 0ULL : splitmix64(rng);
                net_curr[pm->trng_rand[tid]] = tv;
            }
            if (tid < 64) {
                sh_hd[tid] = 0U;
                sh_gl[tid] = 0U;
            }
            __syncthreads();

            // 1. Evaluate all combinational levels 0 .. num_levels-1
            // Track per-thread local 64-lane transition/glitch bits? No: accumulate directly
            // per lane in shared memory ONLY for active cycles (cyc >= 7) via warp-friendly loops!
            // Actually faster: each thread accumulates 64 lanes in local uint16_t arrays ONLY when
            // needed? 64*2B = 128B in registers/scratch -> better: atomicAdd into sh_hd/sh_gl
            // OR even faster: transpose 64-bit diff masks?
            // Let's measure! For 89 gates/thread, checking `if (diff)` and doing bit-scan or
            // per-lane atomicAdd takes ~89*32 = 2800 ops -> wait: even better, accumulate in
            // 64x uint8_t local array? No, local array spills.
            // Best RDNA4 trick: process 4 lanes at a time using 32-bit packed counters (16 uint32_t regs = 64 8-bit counters!),
            // NO — 89 gates max per thread, so each lane's count is <= 178 < 255 -> fits in ONE byte!
            // 64 bytes = ONLY 16 uint32_t VGPRs (ZERO register spill, ZERO shared-mem bank conflicts!)
            uint32_t hd_pack[16];
            uint32_t gl_pack[16];
            const bool measure = (mode != 0) && (cyc >= 7) && (cyc < MAX_CYC);
            if (measure) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) { hd_pack[k] = 0U; gl_pack[k] = 0U; }
            }

            for (uint32_t lv = 0; lv < num_levels; ++lv) {
                const uint32_t g_start = levels[lv].start;
                const uint32_t g_cnt   = levels[lv].count;
                for (uint32_t i = tid; i < g_cnt; i += nt) {
                    const Gate g = gates[g_start + i];
                    uint64_t a0 = net_curr[g.in[0]];
                    uint64_t a1 = (g.n_in > 1) ? net_curr[g.in[1]] : 0ULL;
                    uint64_t a2 = (g.n_in > 2) ? net_curr[g.in[2]] : 0ULL;
                    uint64_t a3 = (g.n_in > 3) ? net_curr[g.in[3]] : 0ULL;
                    uint64_t a4 = (g.n_in > 4) ? net_curr[g.in[4]] : 0ULL;
                    uint64_t a5 = (g.n_in > 5) ? net_curr[g.in[5]] : 0ULL;
                    uint64_t fin = eval_op(g.op, a0, a1, a2, a3, a4, a5);

                    if (measure) {
                        uint64_t prev = net_prev[g.out_net];
                        uint64_t d_hd = fin ^ prev;
                        uint64_t d_g1 = d_hd;
                        uint64_t d_g2 = 0ULL;
                        // Skewed-arrival glitch model: early inputs new, late inputs old!
                        uint8_t em = g.early_mask;
                        if (em != 0 && em != ((1U << g.n_in) - 1U)) {
                            uint64_t e0 = (em & 1U)  ? a0 : net_prev[g.in[0]];
                            uint64_t e1 = (g.n_in > 1) ? ((em & 2U)  ? a1 : net_prev[g.in[1]]) : 0ULL;
                            uint64_t e2 = (g.n_in > 2) ? ((em & 4U)  ? a2 : net_prev[g.in[2]]) : 0ULL;
                            uint64_t e3 = (g.n_in > 3) ? ((em & 8U)  ? a3 : net_prev[g.in[3]]) : 0ULL;
                            uint64_t e4 = (g.n_in > 4) ? ((em & 16U) ? a4 : net_prev[g.in[4]]) : 0ULL;
                            uint64_t e5 = (g.n_in > 5) ? ((em & 32U) ? a5 : net_prev[g.in[5]]) : 0ULL;
                            uint64_t mid = eval_op(g.op, e0, e1, e2, e3, e4, e5);
                            d_g1 = mid ^ prev;
                            d_g2 = fin ^ mid;
                        }
                        // Accumulate 64 lane bits into 16 packed 4x8-bit VGPRs (branchless!)
                        if (d_hd | d_g1 | d_g2) {
                            #pragma unroll
                            for (int k = 0; k < 16; ++k) {
                                uint32_t s = (uint32_t)k * 4U;
                                uint32_t h4 = (uint32_t)((d_hd >> s) & 0xFULL);
                                uint32_t g4 = (uint32_t)((d_g1 >> s) & 0xFULL);
                                uint32_t f4 = (uint32_t)((d_g2 >> s) & 0xFULL);
                                uint32_t hp = (h4 & 1U) | ((h4 & 2U) << 7) | ((h4 & 4U) << 14) | ((h4 & 8U) << 21);
                                uint32_t gp1 = (g4 & 1U) | ((g4 & 2U) << 7) | ((g4 & 4U) << 14) | ((g4 & 8U) << 21);
                                uint32_t gp2 = (f4 & 1U) | ((f4 & 2U) << 7) | ((f4 & 4U) << 14) | ((f4 & 8U) << 21);
                                hd_pack[k] += hp;
                                gl_pack[k] += (gp1 + gp2);
                            }
                        }
                    }
                    net_curr[g.out_net] = fin;
                }
                __syncthreads();
            }

            // 2. Capture DFF D-inputs before clock edge + include DFF toggle power!
            for (uint32_t i = tid; i < num_dffs; i += nt) {
                Dff df = dffs[i];
                uint64_t dval = net_curr[df.d_net];
                dff_next[i] = dval;
                if (measure) {
                    uint64_t diff = dval ^ net_curr[df.q_net];
                    if (diff) {
                        #pragma unroll
                        for (int k = 0; k < 16; ++k) {
                            uint32_t s = (uint32_t)k * 4U;
                            uint32_t h4 = (uint32_t)((diff >> s) & 0xFULL);
                            uint32_t hp = (h4 & 1U) | ((h4 & 2U) << 7) | ((h4 & 4U) << 14) | ((h4 & 8U) << 21);
                            hd_pack[k] += hp;
                            gl_pack[k] += hp;
                        }
                    }
                }
            }
            __syncthreads();

            // 3. Reduce per-thread 64-lane packed counters into sh_hd[64], sh_gl[64]
            if (measure) {
                for (int k = 0; k < 16; ++k) {
                    uint32_t hp = hd_pack[k];
                    uint32_t gp = gl_pack[k];
                    if (hp) {
                        atomicAdd(&sh_hd[k*4 + 0], (hp      ) & 0xFFU);
                        atomicAdd(&sh_hd[k*4 + 1], (hp >>  8) & 0xFFU);
                        atomicAdd(&sh_hd[k*4 + 2], (hp >> 16) & 0xFFU);
                        atomicAdd(&sh_hd[k*4 + 3], (hp >> 24) & 0xFFU);
                    }
                    if (gp) {
                        atomicAdd(&sh_gl[k*4 + 0], (gp      ) & 0xFFU);
                        atomicAdd(&sh_gl[k*4 + 1], (gp >>  8) & 0xFFU);
                        atomicAdd(&sh_gl[k*4 + 2], (gp >> 16) & 0xFFU);
                        atomicAdd(&sh_gl[k*4 + 3], (gp >> 24) & 0xFFU);
                    }
                }
                __syncthreads();

                // Update shifted 4-moment accumulators for this cycle (lanes 0..31=Fixed, 32..63=Rand)
                // Use threads 0..3 (model 0/1 x cls 0/1) — zero contention!
                if (tid < 4) {
                    int model = tid >> 1; // 0=HD, 1=Glitch
                    int cls   = tid & 1;  // 0=Fixed(0..31), 1=Rand(32..63)
                    const uint32_t* arr = (model == 0) ? sh_hd : sh_gl;
                    const double SHIFT = (model == 0) ? 2500.0 : 3500.0;
                    double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
                    int l0 = cls * 32;
                    for (int l = 0; l < 32; ++l) {
                        double x = (double)arr[l0 + l] - SHIFT;
                        double x2 = x * x;
                        s1 += x;
                        s2 += x2;
                        s3 += x2 * x;
                        s4 += x2 * x2;
                    }
                    size_t off = (((size_t)model * 2 + cls) * MAX_CYC + cyc) * 4;
                    my_mom[off + 0] += s1;
                    my_mom[off + 1] += s2;
                    my_mom[off + 2] += s3;
                    my_mom[off + 3] += s4;
                }
            }

            // 4. Check done in NIST self-test mode
            if (mode == 0 && tid == 0) {
                if (cyc > 10 && (net_curr[pm->done] & 1ULL)) {
                    sh_done_flag = (uint32_t)cyc;
                    *out_done_cyc = (uint32_t)cyc;
                }
            }
            __syncthreads();

            if (mode == 0 && sh_done_flag != 0) {
                // Read out 256-bit NIST digest (lane 0)
                if (tid < 8) {
                    uint32_t w = 0;
                    for (int bit = 0; bit < 32; ++bit) {
                        int idx = (7 - tid) * 32 + bit;
                        uint32_t v = (uint32_t)(net_curr[pm->digest[idx]] & 1ULL);
                        w |= (v << bit);
                    }
                    out_abc_digest[tid] = w;
                }
                break;
            }

            // 5. Commit clock edge: net_prev <- net_curr, then DFF Q <- dff_next
            for (uint32_t n = tid; n < num_nets; n += nt) {
                net_prev[n] = net_curr[n];
            }
            __syncthreads();
            for (uint32_t i = tid; i < num_dffs; i += nt) {
                net_curr[dffs[i].q_net] = dff_next[i];
            }
            __syncthreads();
        }
    }
}

struct TvlaPeak {
    double max_t1 = 0.0;
    int    cyc_t1 = -1;
    double max_t2 = 0.0;
    int    cyc_t2 = -1;
};

static TvlaPeak compute_tvla(const std::vector<double>& mom, int num_wg, int model, int n_per_cls, int cyc_start, int cyc_end) {
    TvlaPeak pk;
    const size_t wg_stride = (size_t)2 * 2 * MAX_CYC * 4;
    const double N = (double)n_per_cls;

    for (int cyc = cyc_start; cyc < cyc_end; ++cyc) {
        double m[2][4] = {{0}};
        for (int wg = 0; wg < num_wg; ++wg) {
            for (int c = 0; c < 2; ++c) {
                size_t off = (size_t)wg * wg_stride + (((size_t)model * 2 + c) * MAX_CYC + cyc) * 4;
                for (int k = 0; k < 4; ++k) m[c][k] += mom[off + k];
            }
        }
        // Central moments (1st-order mean & variance, 2nd-order variance-of-centered-square)
        double mu[2], v1[2], mu2_c[2], v2[2];
        for (int c = 0; c < 2; ++c) {
            double e1 = m[c][0] / N;
            double e2 = m[c][1] / N;
            double e3 = m[c][2] / N;
            double e4 = m[c][3] / N;
            mu[c] = e1;
            double var = e2 - e1 * e1;
            if (var < 0.0) var = 0.0;
            v1[c] = var * (N / (N - 1.0));
            // 2nd-order centered variable Y = (X - mu)^2 -> E[Y] = var, E[Y^2] = mu4
            double mu4 = e4 - 4.0 * e1 * e3 + 6.0 * e1 * e1 * e2 - 3.0 * e1 * e1 * e1 * e1;
            double var_y = mu4 - var * var;
            if (var_y < 0.0) var_y = 0.0;
            mu2_c[c] = var;
            v2[c] = var_y * (N / (N - 1.0));
        }
        double denom1 = std::sqrt(v1[0] / N + v1[1] / N);
        double t1 = (denom1 > 1e-12) ? std::fabs(mu[0] - mu[1]) / denom1 : 0.0;
        double denom2 = std::sqrt(v2[0] / N + v2[1] / N);
        double t2 = (denom2 > 1e-12) ? std::fabs(mu2_c[0] - mu2_c[1]) / denom2 : 0.0;
        if (t1 > pk.max_t1) { pk.max_t1 = t1; pk.cyc_t1 = cyc; }
        if (t2 > pk.max_t2) { pk.max_t2 = t2; pk.cyc_t2 = cyc; }
    }
    return pk;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: %s <netlist.gnet> [total_traces=131072] [gpu_id=0]\n", argv[0]);
        return 1;
    }
    const char* gnet_path = argv[1];
    int req_traces = (argc >= 3) ? std::atoi(argv[2]) : 131072;
    int gpu_id     = (argc >= 4) ? std::atoi(argv[3]) : 0;

    hipSetDevice(gpu_id);
    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, gpu_id);

    // Load .gnet binary
    FILE* fp = std::fopen(gnet_path, "rb");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", gnet_path); return 1; }
    char magic[4];
    uint32_t num_nets, num_dffs, num_levels, num_gates;
    fread(magic, 1, 4, fp);
    fread(&num_nets,   4, 1, fp);
    fread(&num_dffs,   4, 1, fp);
    fread(&num_levels, 4, 1, fp);
    fread(&num_gates,  4, 1, fp);
    if (memcmp(magic, "GNET", 4) != 0) { fprintf(stderr, "Bad GNET magic!\n"); return 1; }

    std::vector<Dff> h_dffs(num_dffs);
    std::vector<LevelRange> h_levels(num_levels);
    std::vector<Gate> h_gates(num_gates);
    fread(h_dffs.data(),   sizeof(Dff), num_dffs, fp);
    fread(h_levels.data(), sizeof(LevelRange), num_levels, fp);
    fread(h_gates.data(),  sizeof(Gate), num_gates, fp);

    PortMap h_pm;
    auto read_port = [&](uint32_t* dst, uint32_t expect_w) {
        uint32_t w = 0;
        fread(&w, 4, 1, fp);
        if (w != expect_w) { fprintf(stderr, "Port width mismatch: got %u expect %u\n", w, expect_w); exit(1); }
        fread(dst, 4, w, fp);
    };
    auto read_block_port = [&](uint32_t* dst) {
        uint32_t w = 0;
        fread(&w, 4, 1, fp);
        if (w != 512U && w != 32U) { fprintf(stderr, "Block port width mismatch: got %u\n", w); exit(1); }
        fread(dst, 4, w, fp);
        return w;
    };
    read_port(&h_pm.rst_n, 1);
    read_port(&h_pm.wipe, 1);
    read_port(&h_pm.start, 1);
    read_port(&h_pm.init_iv, 1);
    read_port(&h_pm.share_out_en, 1);
    read_port(&h_pm.unmask_en, 1);
    h_pm.block_w = read_block_port(h_pm.block_a);
    read_block_port(h_pm.block_b);
    read_block_port(h_pm.block_c);
    read_port(h_pm.trng_rand, 32);
    read_port(h_pm.jitter_bits, 3);
    read_port(h_pm.digest_a, 256);
    read_port(h_pm.digest_b, 256);
    read_port(h_pm.digest_c, 256);
    read_port(h_pm.digest, 256);
    read_port(&h_pm.done, 1);
    read_port(&h_pm.busy, 1);
    fclose(fp);

    printf("===========================================================================\n");
    printf("  IronGPU-GateTVLA: Post-Synthesis GF180MCU Glitch-Aware Gate-Level TVLA\n");
    printf("  GPU #%d: %s (%d CUs)\n", gpu_id, prop.name, prop.multiProcessorCount);
    printf("  Mapped GF180MCU Netlist: %u nets | %u DFFs | %u comb gates (%u levels)\n",
           num_nets, num_dffs, num_gates, num_levels);
    printf("===========================================================================\n");

    const int num_wg = 64; // 64 workgroups x 64 traces/wg = 4,096 traces in flight (~13.6 MB total!)
    const int threads = 256;
    const int batches_per_wg = std::max(1, (req_traces + num_wg * 64 - 1) / (num_wg * 64));
    const int actual_traces  = num_wg * batches_per_wg * 64;
    const int n_per_cls      = actual_traces / 2;

    Gate* d_gates; Dff* d_dffs; LevelRange* d_levels; PortMap* d_pm;
    uint64_t *d_nc, *d_np, *d_dn;
    double* d_mom;
    uint32_t *d_done_cyc, *d_abc;

    const size_t mom_elems = (size_t)num_wg * 2 * 2 * MAX_CYC * 4;
    hipMalloc(&d_gates,  num_gates * sizeof(Gate));
    hipMalloc(&d_dffs,   num_dffs * sizeof(Dff));
    hipMalloc(&d_levels, num_levels * sizeof(LevelRange));
    hipMalloc(&d_pm,     sizeof(PortMap));
    hipMalloc(&d_nc,     (size_t)num_wg * num_nets * sizeof(uint64_t));
    hipMalloc(&d_np,     (size_t)num_wg * num_nets * sizeof(uint64_t));
    hipMalloc(&d_dn,     (size_t)num_wg * num_dffs * sizeof(uint64_t));
    hipMalloc(&d_mom,    mom_elems * sizeof(double));
    hipMalloc(&d_done_cyc, sizeof(uint32_t));
    hipMalloc(&d_abc,    8 * sizeof(uint32_t));

    hipMemcpy(d_gates,  h_gates.data(),  num_gates * sizeof(Gate), hipMemcpyHostToDevice);
    hipMemcpy(d_dffs,   h_dffs.data(),   num_dffs * sizeof(Dff), hipMemcpyHostToDevice);
    hipMemcpy(d_levels, h_levels.data(), num_levels * sizeof(LevelRange), hipMemcpyHostToDevice);
    hipMemcpy(d_pm,     &h_pm,           sizeof(PortMap), hipMemcpyHostToDevice);

    // 1. Mandatory NIST FIPS 180-4 SHA-256("abc") bit-exact gate-level verification!
    uint32_t h_done_cyc = 0, h_abc[8] = {0};
    hipMemset(d_done_cyc, 0, sizeof(uint32_t));
    hipLaunchKernelGGL(gate_tvla_kernel, dim3(1), dim3(threads), 0, 0,
        d_gates, d_dffs, d_levels, d_pm, num_nets, num_dffs, num_levels,
        d_nc, d_np, d_dn, d_mom, d_done_cyc, d_abc, 0, 1, MAX_CYC, 0x123456789ABCDEF0ULL);
    hipDeviceSynchronize();
    hipError_t err0 = hipGetLastError();
    if (err0 != hipSuccess) fprintf(stderr, "HIP error mode 0: %s\n", hipGetErrorString(err0));
    hipMemcpy(&h_done_cyc, d_done_cyc, sizeof(uint32_t), hipMemcpyDeviceToHost);
    hipMemcpy(h_abc, d_abc, 8 * sizeof(uint32_t), hipMemcpyDeviceToHost);

    const uint32_t exp_abc[8] = {
        0xba7816bfU, 0x8f01cfeaU, 0x414140deU, 0x5dae2223U,
        0xb00361a3U, 0x96177a9cU, 0xb410ff61U, 0xf20015adU
    };
    bool nist_ok = (h_done_cyc > 100);
    for (int i = 0; i < 8; ++i) if (h_abc[i] != exp_abc[i]) nist_ok = false;
    printf("[1] NIST FIPS 180-4 SHA-256(\"abc\") Gate-Level Self-Test (%u GF180MCU cells):\n",
           num_gates + num_dffs);
    printf("    done @ cyc=%u | digest=%08x%08x...%08x -> %s\n",
           h_done_cyc, h_abc[0], h_abc[1], h_abc[7], nist_ok ? "BIT-EXACT PASS!" : "FAIL!");
    if (!nist_ok) return 2;

    const int sim_cycles = std::min(MAX_CYC, (int)h_done_cyc + 2);
    std::vector<double> h_mom(mom_elems);

    // 2. Sensitivity Control (Broken PRNG = 0, 4,096 traces)
    const int ctrl_batches = std::max(1, 4096 / (num_wg * 64));
    auto t0 = std::chrono::high_resolution_clock::now();
    hipLaunchKernelGGL(gate_tvla_kernel, dim3(num_wg), dim3(threads), 0, 0,
        d_gates, d_dffs, d_levels, d_pm, num_nets, num_dffs, num_levels,
        d_nc, d_np, d_dn, d_mom, d_done_cyc, d_abc, 1, ctrl_batches, sim_cycles, 0xA5A55A5A11223344ULL);
    hipDeviceSynchronize();
    hipMemcpy(h_mom.data(), d_mom, mom_elems * sizeof(double), hipMemcpyDeviceToHost);
    auto ctrl_hd = compute_tvla(h_mom, num_wg, 0, num_wg * ctrl_batches * 32, 7, sim_cycles);
    auto ctrl_gl = compute_tvla(h_mom, num_wg, 1, num_wg * ctrl_batches * 32, 7, sim_cycles);
    double dt_ctrl = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    printf("[2] Control Check (Broken PRNG=0, %d traces in %.2f s):\n", num_wg * ctrl_batches * 64, dt_ctrl);
    printf("    Transition HD: |t1| = %8.2f (cyc %d) | Glitch HD: |t1| = %8.2f (cyc %d) -> %s\n",
           ctrl_hd.max_t1, ctrl_hd.cyc_t1, ctrl_gl.max_t1, ctrl_gl.cyc_t1,
           (ctrl_hd.max_t1 > 20.0 && ctrl_gl.max_t1 > 20.0) ? "LEAK DETECTED (PASS!)" : "FAIL!");

    // 3. Full Wave 8 d=2 3-Share Masked GF180MCU Netlist TVLA (Secret Mode unmask_en=0!)
    t0 = std::chrono::high_resolution_clock::now();
    hipLaunchKernelGGL(gate_tvla_kernel, dim3(num_wg), dim3(threads), 0, 0,
        d_gates, d_dffs, d_levels, d_pm, num_nets, num_dffs, num_levels,
        d_nc, d_np, d_dn, d_mom, d_done_cyc, d_abc, 2, batches_per_wg, sim_cycles, 0xCAFEBABE99887766ULL);
    hipDeviceSynchronize();
    double dt_run = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    hipMemcpy(h_mom.data(), d_mom, mom_elems * sizeof(double), hipMemcpyDeviceToHost);

    // Report BOTH full-execution (cyc 7..sim_cycles, incl. 2-share input load) AND core 64 rounds (cyc 25..sim_cycles-3)!
    auto all_hd  = compute_tvla(h_mom, num_wg, 0, n_per_cls, 7,  sim_cycles);
    auto all_gl  = compute_tvla(h_mom, num_wg, 1, n_per_cls, 7,  sim_cycles);
    auto core_hd = compute_tvla(h_mom, num_wg, 0, n_per_cls, 25, sim_cycles - 2);
    auto core_gl = compute_tvla(h_mom, num_wg, 1, n_per_cls, 25, sim_cycles - 2);

    double total_gate_evals = (double)actual_traces * sim_cycles * (num_gates + num_dffs);
    printf("[3] d=2 3-Share Mapped GF180MCU Gate-Level TVLA (%d traces, %d cycs, %.2f s | %.2fB gate-evals/s):\n",
           actual_traces, sim_cycles, dt_run, total_gate_evals / dt_run / 1e9);
    printf("    ALL CYCLES [7..%d]:\n", sim_cycles - 1);
    printf("      Transition HD : 1st-Order |t1| = %6.3f (cyc %4d) | 2nd-Order |t2| = %6.3f (cyc %4d)\n",
           all_hd.max_t1, all_hd.cyc_t1, all_hd.max_t2, all_hd.cyc_t2);
    printf("      Glitch-Ext HD : 1st-Order |t1| = %6.3f (cyc %4d) | 2nd-Order |t2| = %6.3f (cyc %4d)\n",
           all_gl.max_t1, all_gl.cyc_t1, all_gl.max_t2, all_gl.cyc_t2);
    printf("    64-ROUND CORE [25..%d]:\n", sim_cycles - 3);
    printf("      Transition HD : 1st-Order |t1| = %6.3f (cyc %4d) | 2nd-Order |t2| = %6.3f (cyc %4d)\n",
           core_hd.max_t1, core_hd.cyc_t1, core_hd.max_t2, core_hd.cyc_t2);
    printf("      Glitch-Ext HD : 1st-Order |t1| = %6.3f (cyc %4d) | 2nd-Order |t2| = %6.3f (cyc %4d)\n",
           core_gl.max_t1, core_gl.cyc_t1, core_gl.max_t2, core_gl.cyc_t2);

    bool pass_all = (all_hd.max_t1 < 4.5 && all_gl.max_t1 < 4.5 &&
                     all_hd.max_t2 < 4.5 && all_gl.max_t2 < 4.5 &&
                     core_hd.max_t1 < 4.5 && core_gl.max_t1 < 4.5 &&
                     core_hd.max_t2 < 4.5 && core_gl.max_t2 < 4.5);
    printf("===========================================================================\n");
    printf("  VERDICT: %s\n", pass_all ? "PASS (Mapped GF180MCU Gates Leak-Free!)" : "FAIL (INVESTIGATE PEAK CYCLES!)");
    printf("===========================================================================\n");
    return pass_all ? 0 : 1;
}
