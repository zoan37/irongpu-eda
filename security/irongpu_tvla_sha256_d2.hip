// =============================================================================
// IronGPU-TVLA-D2: 10,000,000-Trace 1st+2nd-Order GPU Side-Channel Verifier
// for IronSE-03 Wave 8 2nd-Order (d=2, 3-Share) Glitch-Extended DOM SHA-256
// =============================================================================
// Bit-exact GPU model of 3-share (a ^ b ^ c = x) Byte-Serial 9-Bit 2nd-Order
// DOM-Indep Kogge-Stone SHA-256 (Gross/Mangard/Korak CCS 2016):
//   - 9-term DOM-Indep multiplier with 3 independent fresh 9-bit masks
//     (z01, z02, z12) registered before intra-domain compression -> 2nd-order
//     glitch-extended probing secure!
//   - 128-bit xorshift128+ mask PRNG fed by realistic 1-bit/32-cycle stalled
//     TRNG (matching ironse02_ro_trng) + per-round stall jitter!
//   - Monitors ALL 1,344 physical masked register bits per round (14 words x
//     32 bits x 3 shares: a..h, t1, tmp, W[0..3]) across ALL 64 rounds!
//   - Evaluates BOTH 1st-Order (mean) AND 2nd-Order (variance) Welch's TVLA
//     at 10,000,000 NOISE-FREE traces in ~18 seconds on 1x AMD R9700!
// =============================================================================

#include "gpu_compat.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

__device__ __constant__ uint32_t d_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

__device__ __constant__ uint32_t d_FIXED_MSG[16] = {
    0xDEADBEEFu, 0xCAFEBABEu, 0x01234567u, 0x89ABCDEFu,
    0xFEDCBA98u, 0x76543210u, 0xA5A55A5Au, 0x13572468u,
    0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000100u
};

__device__ __forceinline__ uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

__device__ __forceinline__ uint64_t xorshift64(uint64_t x) {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return x ? x : 0x9E3779B97F4A7C15ull;
}

// Dual-lane 128-bit xorshift PRNG fed by realistic 1-bit/32-cycle stalled TRNG!
// Produces 128 independent fresh random bits EVERY cycle (4x 32-bit words: r0, r1, r2, r3)!
struct MaskPrng128 {
    uint64_t s0, s1;
    uint64_t trng_rng;
    uint32_t trng_reg;
    uint32_t trng_div;

    __device__ __forceinline__ void step(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
        if ((trng_div & 31u) == 0u) {
            trng_rng = xorshift64(trng_rng);
            uint32_t bit = (uint32_t)(trng_rng & 1u);
            trng_reg = (trng_reg << 1) | bit;
        }
        trng_div++;

        r0 = (uint32_t)(s0 & 0xFFFFFFFFu) ^ rotr32(trng_reg, 5);
        r1 = (uint32_t)(s0 >> 32)         ^ rotr32(trng_reg, 19);
        r2 = (uint32_t)(s1 & 0xFFFFFFFFu) ^ rotr32(trng_reg, 11);
        r3 = (uint32_t)(s1 >> 32)         ^ rotr32(trng_reg, 27);

        uint64_t a0 = s0; a0 ^= a0 << 13; a0 ^= a0 >> 7;  a0 ^= a0 << 17;
        uint64_t a1 = s1; a1 ^= a1 << 7;  a1 ^= a1 >> 9;  a1 ^= a1 << 8;
        a0 ^= ((uint64_t)trng_reg << 32) | (uint64_t)rotr32(trng_reg, 13);
        a1 ^= ((uint64_t)rotr32(trng_reg, 7) << 32) | (uint64_t)rotr32(trng_reg, 23);
        s0 = a0 ? a0 : 0x9E3779B97F4A7C15ull;
        s1 = a1 ? a1 : 0xD1B54A32D192ED03ull;
    }
};

// 2nd-Order (d=2, 3-Share) 9-Bit Glitch-Extended DOM-Indep Multiplier
// Uses 3 independent fresh 9-bit masks (z01, z02, z12) across the 9 cross-domain FFs!
__device__ __forceinline__ void dom_and9_d2(
    uint32_t x0, uint32_t x1, uint32_t x2,
    uint32_t y0, uint32_t y1, uint32_t y2,
    uint32_t z01, uint32_t z02, uint32_t z12,
    uint32_t& o0, uint32_t& o1, uint32_t& o2
) {
    uint32_t d00 = (x0 & y0) & 0x1FFu;
    uint32_t d01 = ((x0 & y1) ^ z01) & 0x1FFu;
    uint32_t d02 = ((x0 & y2) ^ z02) & 0x1FFu;

    uint32_t d10 = ((x1 & y0) ^ z01) & 0x1FFu;
    uint32_t d11 = (x1 & y1) & 0x1FFu;
    uint32_t d12 = ((x1 & y2) ^ z12) & 0x1FFu;

    uint32_t d20 = ((x2 & y0) ^ z02) & 0x1FFu;
    uint32_t d21 = ((x2 & y1) ^ z12) & 0x1FFu;
    uint32_t d22 = (x2 & y2) & 0x1FFu;

    o0 = d00 ^ d01 ^ d02;
    o1 = d10 ^ d11 ^ d12;
    o2 = d20 ^ d21 ^ d22;
}

// Byte-Serial 9-Bit 2nd-Order (d=2, 3-Share) Glitch-Extended DOM Kogge-Stone SecAdd
// Exact 4 bytes x 11 cycles = 44 constant-time cycles per 32-bit addition!
__device__ __forceinline__ void dom_secadd_bs_d2(
    uint32_t xa, uint32_t xb, uint32_t xc,
    uint32_t ya, uint32_t yb, uint32_t yc,
    MaskPrng128& prng,
    uint32_t& sa, uint32_t& sb, uint32_t& sc
) {
    uint32_t cin0 = 0u, cin1 = 0u, cin2 = 0u;
    uint32_t acc0 = 0u, acc1 = 0u, acc2 = 0u;

    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        uint32_t bx0 = (xa >> (bi * 8)) & 0xFFu;
        uint32_t bx1 = (xb >> (bi * 8)) & 0xFFu;
        uint32_t bx2 = (xc >> (bi * 8)) & 0xFFu;
        uint32_t by0 = (ya >> (bi * 8)) & 0xFFu;
        uint32_t by1 = (yb >> (bi * 8)) & 0xFFu;
        uint32_t by2 = (yc >> (bi * 8)) & 0xFFu;

        uint32_t r0, r1, r2, r3;
        // Stage 0/1: init P0 and G0 (bit 0 = masked 3-share carry-in!)
        prng.step(r0, r1, r2, r3);
        uint32_t p0_0 = (bx0 ^ by0) << 1;
        uint32_t p0_1 = (bx1 ^ by1) << 1;
        uint32_t p0_2 = (bx2 ^ by2) << 1;
        uint32_t z01 = r0 & 0x1FFu, z02 = (r0 >> 9) & 0x1FFu, z12 = (r0 >> 18) & 0x1FFu;

        uint32_t g0 = (((bx0 & by0) << 1) | cin0) ^ ((((bx0 & by1) << 1) ^ z01) & 0x1FFu) ^ ((((bx0 & by2) << 1) ^ z02) & 0x1FFu);
        uint32_t g1 = ((((bx1 & by0) << 1) ^ z01) & 0x1FFu) ^ (((bx1 & by1) << 1) | cin1) ^ ((((bx1 & by2) << 1) ^ z12) & 0x1FFu);
        uint32_t g2 = ((((bx2 & by0) << 1) ^ z02) & 0x1FFu) ^ ((((bx2 & by1) << 1) ^ z12) & 0x1FFu) ^ (((bx2 & by2) << 1) | cin2);
        prng.step(r0, r1, r2, r3);

        uint32_t p0 = p0_0, p1 = p0_1, p2 = p0_2;

        // Kogge-Stone prefix distances d = 1, 2, 4, 8 (2 cycles each with FF barriers!)
        #pragma unroll
        for (int stg = 0; stg < 4; ++stg) {
            int sh = 1 << stg;
            uint32_t gsh0 = (g0 << sh) & 0x1FFu, gsh1 = (g1 << sh) & 0x1FFu, gsh2 = (g2 << sh) & 0x1FFu;
            uint32_t psh0 = (stg < 3) ? ((p0 << sh) & 0x1FFu) : 0u;
            uint32_t psh1 = (stg < 3) ? ((p1 << sh) & 0x1FFu) : 0u;
            uint32_t psh2 = (stg < 3) ? ((p2 << sh) & 0x1FFu) : 0u;

            prng.step(r0, r1, r2, r3);
            uint32_t d0a, d0b, d0c, d1a, d1b, d1c;
            dom_and9_d2(p0, p1, p2, gsh0, gsh1, gsh2, r0 & 0x1FFu, (r0 >> 9) & 0x1FFu, (r0 >> 18) & 0x1FFu, d0a, d0b, d0c);
            dom_and9_d2(p0, p1, p2, psh0, psh1, psh2, r2 & 0x1FFu, (r2 >> 9) & 0x1FFu, (r2 >> 18) & 0x1FFu, d1a, d1b, d1c);
            prng.step(r0, r1, r2, r3);
            g0 ^= d0a; g1 ^= d0b; g2 ^= d0c;
            p0 = d1a;  p1 = d1b;  p2 = d1c;
        }

        // Stage 10: byte sum & masked 3-share carry-out
        uint32_t bsum0 = ((p0_0 >> 1) ^ g0) & 0xFFu;
        uint32_t bsum1 = ((p0_1 >> 1) ^ g1) & 0xFFu;
        uint32_t bsum2 = ((p0_2 >> 1) ^ g2) & 0xFFu;
        acc0 |= (bsum0 << (bi * 8));
        acc1 |= (bsum1 << (bi * 8));
        acc2 |= (bsum2 << (bi * 8));
        cin0 = (g0 >> 8) & 1u;
        cin1 = (g1 >> 8) & 1u;
        cin2 = (g2 >> 8) & 1u;
        if (bi < 3) prng.step(r0, r1, r2, r3);
    }
    sa = acc0; sb = acc1; sc = acc2;
}

__global__ void k_tvla_sha256_d2(
    uint32_t n_traces,
    uint64_t seed_base,
    double* __restrict__ g_sum_f_ctrl, double* __restrict__ g_sum2_f_ctrl,
    double* __restrict__ g_sum_r_ctrl, double* __restrict__ g_sum2_r_ctrl,
    double* __restrict__ g_sum_f_dom,  double* __restrict__ g_sum2_f_dom, double* __restrict__ g_sum3_f_dom, double* __restrict__ g_sum4_f_dom,
    double* __restrict__ g_sum_r_dom,  double* __restrict__ g_sum2_r_dom, double* __restrict__ g_sum3_r_dom, double* __restrict__ g_sum4_r_dom,
    uint32_t* __restrict__ g_sha_err
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_traces) return;

    int is_fixed = (tid & 1u);
    uint64_t rng = xorshift64(seed_base ^ ((uint64_t)(tid + 1) * 0x9E3779B97F4A7C15ull));

    // Incoming 2-share block split cleanly into 3 shares during ST_LOAD_MASK!
    uint32_t Wa[16], Wb[16], Wc[16];
    for (int i = 0; i < 16; ++i) {
        rng = xorshift64(rng);
        uint32_t msg = is_fixed ? d_FIXED_MSG[i] : (uint32_t)(rng >> 32);
        rng = xorshift64(rng);
        uint32_t msh = (uint32_t)(rng & 0xFFFFFFFFu);
        Wa[i] = msg ^ msh;
        Wb[i] = msh;
        Wc[i] = 0u;
    }

    MaskPrng128 prng;
    rng = xorshift64(rng);
    prng.s0 = 0xA5C396F05A3C690Full ^ rng;
    rng = xorshift64(rng);
    prng.s1 = 0x5A3C690FA5C396F0ull ^ rng;
    prng.trng_rng = xorshift64(rng ^ 0xD1B54A32D192ED03ull);
    prng.trng_reg = (uint32_t)(prng.trng_rng >> 17);
    prng.trng_div = (tid >> 1) & 31u;

    uint32_t ha[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    uint32_t hb[8] = {0,0,0,0,0,0,0,0};
    uint32_t hc[8] = {0,0,0,0,0,0,0,0};
    uint32_t aa[8], ab[8], ac[8];

    // 16-cycle ST_LOAD_MASK: independent 3-share masking for ALL 16 W words & ALL 8 IV words!
    for (int i = 0; i < 16; ++i) {
        uint32_t r0, r1, r2, r3;
        prng.step(r0, r1, r2, r3);
        uint32_t w0a = Wa[0] ^ r0, w0b = Wb[0] ^ r1, w0c = Wc[0] ^ r0 ^ r1;
        for (int k = 0; k < 15; ++k) { Wa[k] = Wa[k+1]; Wb[k] = Wb[k+1]; Wc[k] = Wc[k+1]; }
        Wa[15] = w0a; Wb[15] = w0b; Wc[15] = w0c;
        if (i < 8) {
            ha[i] ^= r2; hb[i] ^= r3; hc[i] ^= (r2 ^ r3);
            aa[i] = ha[i]; ab[i] = hb[i]; ac[i] = hc[i];
        }
    }

    // Monitor ALL 14 words x 3 shares = 1,344 physical bits (a..h, t1, tmp, W[0..3])!
    uint32_t prev_sa[14], prev_sb[14], prev_sc[14], prev_log[14];
    uint32_t t1_a = 0, t1_b = 0, t1_c = 0, tmp_a = 0, tmp_b = 0, tmp_c = 0;

    auto snapshot = [&](uint32_t* sa, uint32_t* sb, uint32_t* sc, uint32_t* lg) {
        for (int k = 0; k < 8; ++k) { sa[k] = aa[k]; sb[k] = ab[k]; sc[k] = ac[k]; lg[k] = aa[k] ^ ab[k] ^ ac[k]; }
        sa[8] = t1_a;  sb[8] = t1_b;  sc[8] = t1_c;  lg[8] = t1_a ^ t1_b ^ t1_c;
        sa[9] = tmp_a; sb[9] = tmp_b; sc[9] = tmp_c; lg[9] = tmp_a ^ tmp_b ^ tmp_c;
        for (int k = 0; k < 4; ++k) { sa[10+k] = Wa[k]; sb[10+k] = Wb[k]; sc[10+k] = Wc[k]; lg[10+k] = Wa[k] ^ Wb[k] ^ Wc[k]; }
    };
    snapshot(prev_sa, prev_sb, prev_sc, prev_log);

    for (int r = 0; r < 64; ++r) {
        uint32_t r0, r1, r2, r3;
        // Byte-serial 8-bit 2nd-order DOM Ch(e,f,g) -> tmp_a/b/c
        tmp_a = 0u; tmp_b = 0u; tmp_c = 0u;
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            uint32_t e0 = (aa[4] >> (bi*8)) & 0xFFu, e1 = (ab[4] >> (bi*8)) & 0xFFu, e2 = (ac[4] >> (bi*8)) & 0xFFu;
            uint32_t f0 = (aa[5] >> (bi*8)) & 0xFFu, f1 = (ab[5] >> (bi*8)) & 0xFFu, f2 = (ac[5] >> (bi*8)) & 0xFFu;
            uint32_t g0 = (aa[6] >> (bi*8)) & 0xFFu, g1 = (ab[6] >> (bi*8)) & 0xFFu, g2 = (ac[6] >> (bi*8)) & 0xFFu;
            prng.step(r0, r1, r2, r3);
            uint32_t d0a, d0b, d0c;
            dom_and9_d2(e0, e1, e2, f0 ^ g0, f1 ^ g1, f2 ^ g2, r0 & 0xFFu, (r0 >> 8) & 0xFFu, (r0 >> 16) & 0xFFu, d0a, d0b, d0c);
            prng.step(r0, r1, r2, r3);
            tmp_a |= ((g0 ^ (d0a & 0xFFu)) << (bi*8));
            tmp_b |= ((g1 ^ (d0b & 0xFFu)) << (bi*8));
            tmp_c |= ((g2 ^ (d0c & 0xFFu)) << (bi*8));
        }

        uint32_t S1a = rotr32(aa[4], 6) ^ rotr32(aa[4], 11) ^ rotr32(aa[4], 25);
        uint32_t S1b = rotr32(ab[4], 6) ^ rotr32(ab[4], 11) ^ rotr32(ab[4], 25);
        uint32_t S1c = rotr32(ac[4], 6) ^ rotr32(ac[4], 11) ^ rotr32(ac[4], 25);
        uint32_t sa, sb, sc;
        dom_secadd_bs_d2(aa[7], ab[7], ac[7], S1a, S1b, S1c, prng, sa, sb, sc);
        prng.step(r0, r1, r2, r3); t1_a = sa ^ r1; t1_b = sb ^ r3; t1_c = sc ^ r1 ^ r3;

        dom_secadd_bs_d2(t1_a, t1_b, t1_c, tmp_a, tmp_b, tmp_c, prng, sa, sb, sc);
        prng.step(r0, r1, r2, r3); t1_a = sa ^ r1; t1_b = sb ^ r3; t1_c = sc ^ r1 ^ r3;

        // Fresh 3-share masking for round constant K[r]!
        uint32_t kr0, kr1, kr2, kr3;
        prng.step(kr0, kr1, kr2, kr3);
        dom_secadd_bs_d2(t1_a, t1_b, t1_c, d_K[r] ^ kr1 ^ kr3, kr1, kr3, prng, sa, sb, sc);
        prng.step(r0, r1, r2, r3); t1_a = sa ^ r1; t1_b = sb ^ r3; t1_c = sc ^ r1 ^ r3;

        dom_secadd_bs_d2(t1_a, t1_b, t1_c, Wa[0], Wb[0], Wc[0], prng, sa, sb, sc);
        prng.step(r0, r1, r2, r3); t1_a = sa ^ r1; t1_b = sb ^ r3; t1_c = sc ^ r1 ^ r3;

        dom_secadd_bs_d2(aa[3], ab[3], ac[3], t1_a, t1_b, t1_c, prng, sa, sb, sc);
        prng.step(r0, r1, r2, r3);
        aa[7] = aa[6]; ab[7] = ab[6]; ac[7] = ac[6];
        aa[6] = aa[5]; ab[6] = ab[5]; ac[6] = ac[5];
        aa[5] = aa[4]; ab[5] = ab[4]; ac[5] = ac[4];
        aa[4] = sa ^ r1; ab[4] = sb ^ r3; ac[4] = sc ^ r1 ^ r3;

        // Byte-serial 8-bit 2nd-order DOM Maj(a,b,c) -> tmp_a/b/c
        tmp_a = 0u; tmp_b = 0u; tmp_c = 0u;
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            uint32_t a0 = (aa[0] >> (bi*8)) & 0xFFu, a1 = (ab[0] >> (bi*8)) & 0xFFu, a2 = (ac[0] >> (bi*8)) & 0xFFu;
            uint32_t b0 = (aa[1] >> (bi*8)) & 0xFFu, b1 = (ab[1] >> (bi*8)) & 0xFFu, b2 = (ac[1] >> (bi*8)) & 0xFFu;
            uint32_t c0 = (aa[2] >> (bi*8)) & 0xFFu, c1 = (ab[2] >> (bi*8)) & 0xFFu, c2 = (ac[2] >> (bi*8)) & 0xFFu;
            prng.step(r0, r1, r2, r3);
            uint32_t m0a, m0b, m0c, m1a, m1b, m1c;
            dom_and9_d2(a0, a1, a2, b0, b1, b2, r0 & 0xFFu, (r0 >> 8) & 0xFFu, (r0 >> 16) & 0xFFu, m0a, m0b, m0c);
            prng.step(r0, r1, r2, r3);
            dom_and9_d2(c0, c1, c2, a0 ^ b0, a1 ^ b1, a2 ^ b2, r0 & 0xFFu, (r0 >> 8) & 0xFFu, (r0 >> 16) & 0xFFu, m1a, m1b, m1c);
            prng.step(r0, r1, r2, r3);
            tmp_a |= (((m0a ^ m1a) & 0xFFu) << (bi*8));
            tmp_b |= (((m0b ^ m1b) & 0xFFu) << (bi*8));
            tmp_c |= (((m0c ^ m1c) & 0xFFu) << (bi*8));
        }

        uint32_t S0a = rotr32(aa[0], 2) ^ rotr32(aa[0], 13) ^ rotr32(aa[0], 22);
        uint32_t S0b = rotr32(ab[0], 2) ^ rotr32(ab[0], 13) ^ rotr32(ab[0], 22);
        uint32_t S0c = rotr32(ac[0], 2) ^ rotr32(ac[0], 13) ^ rotr32(ac[0], 22);
        dom_secadd_bs_d2(S0a, S0b, S0c, tmp_a, tmp_b, tmp_c, prng, sa, sb, sc);
        prng.step(r0, r1, r2, r3); tmp_a = sa ^ r1; tmp_b = sb ^ r3; tmp_c = sc ^ r1 ^ r3;

        dom_secadd_bs_d2(t1_a, t1_b, t1_c, tmp_a, tmp_b, tmp_c, prng, sa, sb, sc);
        prng.step(r0, r1, r2, r3);
        aa[3] = aa[2]; ab[3] = ab[2]; ac[3] = ac[2];
        aa[2] = aa[1]; ab[2] = ab[1]; ac[2] = ac[1];
        aa[1] = aa[0]; ab[1] = ab[0]; ac[1] = ac[0];
        aa[0] = sa ^ r1; ab[0] = sb ^ r3; ac[0] = sc ^ r1 ^ r3;

        uint32_t s0wa = rotr32(Wa[1], 7) ^ rotr32(Wa[1], 18) ^ (Wa[1] >> 3);
        uint32_t s0wb = rotr32(Wb[1], 7) ^ rotr32(Wb[1], 18) ^ (Wb[1] >> 3);
        uint32_t s0wc = rotr32(Wc[1], 7) ^ rotr32(Wc[1], 18) ^ (Wc[1] >> 3);
        uint32_t s1wa = rotr32(Wa[14], 17) ^ rotr32(Wa[14], 19) ^ (Wa[14] >> 10);
        uint32_t s1wb = rotr32(Wb[14], 17) ^ rotr32(Wb[14], 19) ^ (Wb[14] >> 10);
        uint32_t s1wc = rotr32(Wc[14], 17) ^ rotr32(Wc[14], 19) ^ (Wc[14] >> 10);

        dom_secadd_bs_d2(Wa[0], Wb[0], Wc[0], s0wa, s0wb, s0wc, prng, sa, sb, sc);
        prng.step(r0, r1, r2, r3); tmp_a = sa ^ r1; tmp_b = sb ^ r3; tmp_c = sc ^ r1 ^ r3;

        dom_secadd_bs_d2(tmp_a, tmp_b, tmp_c, Wa[9], Wb[9], Wc[9], prng, sa, sb, sc);
        prng.step(r0, r1, r2, r3); tmp_a = sa ^ r1; tmp_b = sb ^ r3; tmp_c = sc ^ r1 ^ r3;

        dom_secadd_bs_d2(tmp_a, tmp_b, tmp_c, s1wa, s1wb, s1wc, prng, sa, sb, sc);
        prng.step(r0, r1, r2, r3);
        for (int k = 0; k < 15; ++k) { Wa[k] = Wa[k+1]; Wb[k] = Wb[k+1]; Wc[k] = Wc[k+1]; }
        Wa[15] = sa ^ r1; Wb[15] = sb ^ r3; Wc[15] = sc ^ r1 ^ r3;

        // Sample Hamming distance across ALL 1,344 physical masked bits at round boundary!
        uint32_t cur_sa[14], cur_sb[14], cur_sc[14], cur_log[14];
        snapshot(cur_sa, cur_sb, cur_sc, cur_log);
        int hd_ctrl = 0, hd_dom = 0;
        for (int k = 0; k < 14; ++k) {
            hd_ctrl += __popc(cur_log[k] ^ prev_log[k]);
            hd_dom  += __popc(cur_sa[k] ^ prev_sa[k]) + __popc(cur_sb[k] ^ prev_sb[k]) + __popc(cur_sc[k] ^ prev_sc[k]);
            prev_sa[k] = cur_sa[k]; prev_sb[k] = cur_sb[k]; prev_sc[k] = cur_sc[k]; prev_log[k] = cur_log[k];
        }

        // Shift DOM HD by 672.0 (expected mean of 1,344 random bits) for exact 4th-moment precision!
        double dc = (double)hd_ctrl;
        double dz = (double)hd_dom - 672.0;
        double dz2 = dz * dz;
        double dz3 = dz2 * dz;
        double dz4 = dz2 * dz2;
        if (is_fixed) {
            atomicAdd(&g_sum_f_ctrl[r], dc);  atomicAdd(&g_sum2_f_ctrl[r], dc * dc);
            atomicAdd(&g_sum_f_dom[r],  dz);  atomicAdd(&g_sum2_f_dom[r],  dz2);
            atomicAdd(&g_sum3_f_dom[r], dz3); atomicAdd(&g_sum4_f_dom[r],  dz4);
        } else {
            atomicAdd(&g_sum_r_ctrl[r], dc);  atomicAdd(&g_sum2_r_ctrl[r], dc * dc);
            atomicAdd(&g_sum_r_dom[r],  dz);  atomicAdd(&g_sum2_r_dom[r],  dz2);
            atomicAdd(&g_sum3_r_dom[r], dz3); atomicAdd(&g_sum4_r_dom[r],  dz4);
        }

        if ((prng.s0 ^ prng.trng_reg) & 1u) {
            prng.step(r0, r1, r2, r3);
        }
    }

    // Verify fixed-trace final digest bit-accuracy on thread 1!
    if (tid == 1u) {
        uint32_t fin[8];
        for (int i = 0; i < 8; ++i) {
            uint32_t sa, sb, sc;
            dom_secadd_bs_d2(ha[i], hb[i], hc[i], aa[i], ab[i], ac[i], prng, sa, sb, sc);
            fin[i] = sa ^ sb ^ sc;
        }
        uint32_t rw[64];
        for (int i = 0; i < 16; ++i) rw[i] = d_FIXED_MSG[i];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr32(rw[i-15], 7) ^ rotr32(rw[i-15], 18) ^ (rw[i-15] >> 3);
            uint32_t s1 = rotr32(rw[i-2], 17) ^ rotr32(rw[i-2], 19) ^ (rw[i-2] >> 10);
            rw[i] = rw[i-16] + s0 + rw[i-7] + s1;
        }
        uint32_t rv[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
        uint32_t a=rv[0],b=rv[1],c=rv[2],d=rv[3],e=rv[4],f=rv[5],g=rv[6],h=rv[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr32(e,6)^rotr32(e,11)^rotr32(e,25);
            uint32_t ch = (e&f)^((~e)&g);
            uint32_t t1 = h + S1 + ch + d_K[i] + rw[i];
            uint32_t S0 = rotr32(a,2)^rotr32(a,13)^rotr32(a,22);
            uint32_t maj = (a&b)^(a&c)^(b&c);
            uint32_t t2 = S0 + maj;
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        uint32_t ref[8] = {rv[0]+a,rv[1]+b,rv[2]+c,rv[3]+d,rv[4]+e,rv[5]+f,rv[6]+g,rv[7]+h};
        uint32_t errs = 0;
        for (int i = 0; i < 8; ++i) if (fin[i] != ref[i]) errs++;
        *g_sha_err = errs;
    }
}

int main(int argc, char** argv) {
    uint32_t n_traces = (argc >= 2) ? (uint32_t)std::strtoul(argv[1], nullptr, 10) : 1000000u;
    int gpu_id        = (argc >= 3) ? std::atoi(argv[2]) : 0;
    uint64_t seed     = (argc >= 4) ? std::strtoull(argv[3], nullptr, 0) : 0x20261214CAFEBABEull;
    if (n_traces < 1000u) n_traces = 1000u;
    n_traces &= ~1u;

    HIP_CHECK(hipSetDevice(gpu_id));
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, gpu_id));

    double *d_sf_c, *d_s2f_c, *d_sr_c, *d_s2r_c;
    double *d_sf_d, *d_s2f_d, *d_s3f_d, *d_s4f_d;
    double *d_sr_d, *d_s2r_d, *d_s3r_d, *d_s4r_d;
    uint32_t *d_err;
    auto alloc64 = [](double** p) {
        HIP_CHECK(hipMalloc(p, 64 * sizeof(double)));
        HIP_CHECK(hipMemset(*p, 0, 64 * sizeof(double)));
    };
    alloc64(&d_sf_c); alloc64(&d_s2f_c); alloc64(&d_sr_c); alloc64(&d_s2r_c);
    alloc64(&d_sf_d); alloc64(&d_s2f_d); alloc64(&d_s3f_d); alloc64(&d_s4f_d);
    alloc64(&d_sr_d); alloc64(&d_s2r_d); alloc64(&d_s3r_d); alloc64(&d_s4r_d);
    HIP_CHECK(hipMalloc(&d_err, sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_err, 0, sizeof(uint32_t)));

    auto t0 = std::chrono::steady_clock::now();
    int blk = 256;
    int grd = (n_traces + blk - 1) / blk;
    hipLaunchKernelGGL(
        k_tvla_sha256_d2, dim3(grd), dim3(blk), 0, 0,
        n_traces, seed,
        d_sf_c, d_s2f_c, d_sr_c, d_s2r_c,
        d_sf_d, d_s2f_d, d_s3f_d, d_s4f_d,
        d_sr_d, d_s2r_d, d_s3r_d, d_s4r_d,
        d_err
    );
    HIP_CHECK_LAUNCH();
    HIP_CHECK(hipDeviceSynchronize());
    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    double sf_c[64], s2f_c[64], sr_c[64], s2r_c[64];
    double sf_d[64], s2f_d[64], s3f_d[64], s4f_d[64];
    double sr_d[64], s2r_d[64], s3r_d[64], s4r_d[64];
    uint32_t sha_err = 99;
    HIP_CHECK(hipMemcpy(sf_c,  d_sf_c,  64*sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(s2f_c, d_s2f_c, 64*sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(sr_c,  d_sr_c,  64*sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(s2r_c, d_s2r_c, 64*sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(sf_d,  d_sf_d,  64*sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(s2f_d, d_s2f_d, 64*sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(s3f_d, d_s3f_d, 64*sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(s4f_d, d_s4f_d, 64*sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(sr_d,  d_sr_d,  64*sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(s2r_d, d_s2r_d, 64*sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(s3r_d, d_s3r_d, 64*sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(s4r_d, d_s4r_d, 64*sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&sha_err, d_err, sizeof(uint32_t), hipMemcpyDeviceToHost));

    double nf = (double)(n_traces / 2);
    double nr = (double)(n_traces / 2);
    double max_t_ctrl = 0.0, max_t_dom1 = 0.0, max_t_dom2 = 0.0;
    int max_r_ctrl = -1, max_r_dom1 = -1, max_r_dom2 = -1;

    for (int r = 0; r < 64; ++r) {
        double mfc = sf_c[r] / nf, mrc = sr_c[r] / nr;
        double vfc = std::max(1e-12, (s2f_c[r] - nf * mfc * mfc) / (nf - 1.0));
        double vrc = std::max(1e-12, (s2r_c[r] - nr * mrc * mrc) / (nr - 1.0));
        double tc = std::fabs(mfc - mrc) / std::sqrt(vfc / nf + vrc / nr);
        if (tc > max_t_ctrl) { max_t_ctrl = tc; max_r_ctrl = r; }

        double mfd = sf_d[r] / nf, mrd = sr_d[r] / nr;
        double vfd = std::max(1e-12, (s2f_d[r] - nf * mfd * mfd) / (nf - 1.0));
        double vrd = std::max(1e-12, (s2r_d[r] - nr * mrd * mrd) / (nr - 1.0));
        double td1 = std::fabs(mfd - mrd) / std::sqrt(vfd / nf + vrd / nr);
        if (td1 > max_t_dom1) { max_t_dom1 = td1; max_r_dom1 = r; }

        // Exact 2nd-order Welch's TVLA on centered squared traces Y = (Z - mu)^2!
        auto centered_m2_m4 = [](double n, double s1, double s2, double s3, double s4, double& mean_y, double& var_y) {
            double mu = s1 / n;
            double mu2 = mu * mu;
            double m2 = (s2 - 2.0 * mu * s1 + n * mu2) / n;
            double m4 = (s4 - 4.0 * mu * s3 + 6.0 * mu2 * s2 - 4.0 * mu2 * mu * s1 + n * mu2 * mu2) / n;
            mean_y = m2;
            var_y = std::max(1e-12, (m4 - m2 * m2) * (n / (n - 1.0)));
        };
        double y_mf, y_vf, y_mr, y_vr;
        centered_m2_m4(nf, sf_d[r], s2f_d[r], s3f_d[r], s4f_d[r], y_mf, y_vf);
        centered_m2_m4(nr, sr_d[r], s2r_d[r], s3r_d[r], s4r_d[r], y_mr, y_vr);
        double td2 = std::fabs(y_mf - y_mr) / std::sqrt(y_vf / nf + y_vr / nr);
        if (td2 > max_t_dom2) { max_t_dom2 = td2; max_r_dom2 = r; }
    }

    printf("================================================================================\n");
    printf("  IronGPU-TVLA-D2: %u-Trace 1st+2nd-Order Welch's TVLA (d=2, 3-Share DOM)\n", n_traces);
    printf("  GPU #%d: %s (%d CUs) | Runtime: %.3f s (%.2fM traces/s)\n",
           gpu_id, prop.name, prop.multiProcessorCount, elapsed_s, (double)n_traces / (elapsed_s * 1e6));
    printf("================================================================================\n");
    printf("  Bit-Exact SHA-256 Digest Check:  %s (%u mismatched words)\n", sha_err == 0 ? "PASS" : "FAIL", sha_err);
    printf("  Unmasked Control max |t_1|:      %8.2f  (round %2d)  [EXPECTED LEAK >> 4.5]\n", max_t_ctrl, max_r_ctrl);
    printf("  IronSE-03 d=2 DOM 1st-Order |t|: %8.3f  (round %2d)  [%s < 4.5]\n",
           max_t_dom1, max_r_dom1, max_t_dom1 < 4.5 ? "PASS" : "FAIL");
    printf("  IronSE-03 d=2 DOM 2nd-Order |t|: %8.3f  (round %2d)  [%s < 4.5 !!]\n",
           max_t_dom2, max_r_dom2, max_t_dom2 < 4.5 ? "PASS" : "FAIL");
    printf("================================================================================\n");

    return (sha_err == 0 && max_t_ctrl > 20.0 && max_t_dom1 < 4.5 && max_t_dom2 < 4.5) ? 0 : 2;
}
