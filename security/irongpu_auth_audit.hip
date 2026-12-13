// IronGPU-Sim: Bit-Sliced AMD ROCm/HIP Gate-Level ASIC Simulator &
// Exhaustive Every-Flip-Flop Laser Fault-Injection Engine for IronSE-02
//
// Targets AMD Radeon AI PRO R9700 (ROCm/HIP, gfx1201).
// Simulates W*64 full ~58,213-gate placed-and-routed GF180MCU ASIC dies
// simultaneously in lockstep using 64-bit bit-slicing + coalesced SoA layout.

#include "gpu_compat.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <unordered_map>

#define HIP_CHECK(call) do {                                                \
    hipError_t _e = (call);                                                 \
    if (_e != hipSuccess) {                                                 \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__,        \
                hipGetErrorString(_e));                                     \
        exit(1);                                                            \
    }                                                                       \
} while (0)

enum Opcode : uint32_t {
    OP_CONST0 = 0, OP_CONST1 = 1, OP_BUF = 2, OP_INV = 3,
    OP_AND2 = 4, OP_AND3 = 5, OP_AND4 = 6,
    OP_OR2 = 7, OP_OR3 = 8, OP_OR4 = 9,
    OP_NAND2 = 10, OP_NAND3 = 11, OP_NAND4 = 12,
    OP_NOR2 = 13, OP_NOR3 = 14, OP_NOR4 = 15,
    OP_XOR2 = 16, OP_XOR3 = 17, OP_XNOR2 = 18, OP_XNOR3 = 19,
    OP_MUX2 = 20,
    OP_AOI21 = 21, OP_AOI22 = 22, OP_AOI211 = 23, OP_AOI221 = 24, OP_AOI222 = 25,
    OP_OAI21 = 26, OP_OAI22 = 27, OP_OAI31 = 28, OP_OAI32 = 29,
    OP_OAI211 = 30, OP_OAI221 = 31, OP_OAI222 = 32, OP_OAI33 = 33
};

struct Gate {
    uint32_t op;
    uint32_t out;
    uint32_t in[6];
};

struct SyncFF {
    uint32_t d_w;
    uint32_t q_w;
    int32_t  rn_w; // -1 for dffq, wire id for dffrnq (async active-low reset)
};

struct LevelRange {
    uint32_t start;
    uint32_t end;
};

// ============================================================================
// GPU Kernels (100% coalesced SoA: wires[wire_id * W + w_idx])
// ============================================================================

// Evaluate one topological logic level across all W bit-sliced 64-chip words.
// Grid: x = gate index within level, y = word block; Block: x = threads over W.
__global__ void k_eval_level(
    const Gate* __restrict__ gates,
    uint32_t lvl_start,
    uint32_t lvl_count,
    uint64_t* __restrict__ wires,
    uint32_t W
) {
    uint32_t g_off = blockIdx.x;
    if (g_off >= lvl_count) return;
    uint32_t w = blockIdx.y * blockDim.x + threadIdx.x;
    if (w >= W) return;

    // Uniform scalar load shared across the entire wavefront!
    const Gate g = gates[lvl_start + g_off];
    uint64_t r = 0ULL;

    auto rd = [&](uint32_t idx) -> uint64_t {
        return wires[(size_t)idx * W + w];
    };

    switch (g.op) {
        case OP_CONST0: r = 0ULL; break;
        case OP_CONST1: r = ~0ULL; break;
        case OP_BUF:    r = rd(g.in[0]); break;
        case OP_INV:    r = ~rd(g.in[0]); break;
        case OP_AND2:   r = rd(g.in[0]) & rd(g.in[1]); break;
        case OP_AND3:   r = rd(g.in[0]) & rd(g.in[1]) & rd(g.in[2]); break;
        case OP_AND4:   r = rd(g.in[0]) & rd(g.in[1]) & rd(g.in[2]) & rd(g.in[3]); break;
        case OP_OR2:    r = rd(g.in[0]) | rd(g.in[1]); break;
        case OP_OR3:    r = rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2]); break;
        case OP_OR4:    r = rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2]) | rd(g.in[3]); break;
        case OP_NAND2:  r = ~(rd(g.in[0]) & rd(g.in[1])); break;
        case OP_NAND3:  r = ~(rd(g.in[0]) & rd(g.in[1]) & rd(g.in[2])); break;
        case OP_NAND4:  r = ~(rd(g.in[0]) & rd(g.in[1]) & rd(g.in[2]) & rd(g.in[3])); break;
        case OP_NOR2:   r = ~(rd(g.in[0]) | rd(g.in[1])); break;
        case OP_NOR3:   r = ~(rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2])); break;
        case OP_NOR4:   r = ~(rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2]) | rd(g.in[3])); break;
        case OP_XOR2:   r = rd(g.in[0]) ^ rd(g.in[1]); break;
        case OP_XOR3:   r = rd(g.in[0]) ^ rd(g.in[1]) ^ rd(g.in[2]); break;
        case OP_XNOR2:  r = ~(rd(g.in[0]) ^ rd(g.in[1])); break;
        case OP_XNOR3:  r = ~(rd(g.in[0]) ^ rd(g.in[1]) ^ rd(g.in[2])); break;
        case OP_MUX2: {
            uint64_t i0 = rd(g.in[0]), i1 = rd(g.in[1]), s = rd(g.in[2]);
            r = (i0 & ~s) | (i1 & s);
            break;
        }
        case OP_AOI21:
            r = ~((rd(g.in[0]) & rd(g.in[1])) | rd(g.in[2]));
            break;
        case OP_AOI22:
            r = ~((rd(g.in[0]) & rd(g.in[1])) | (rd(g.in[2]) & rd(g.in[3])));
            break;
        case OP_AOI211:
            r = ~((rd(g.in[0]) & rd(g.in[1])) | rd(g.in[2]) | rd(g.in[3]));
            break;
        case OP_AOI221:
            r = ~((rd(g.in[0]) & rd(g.in[1])) | (rd(g.in[2]) & rd(g.in[3])) | rd(g.in[4]));
            break;
        case OP_AOI222:
            r = ~((rd(g.in[0]) & rd(g.in[1])) | (rd(g.in[2]) & rd(g.in[3])) | (rd(g.in[4]) & rd(g.in[5])));
            break;
        case OP_OAI21:
            r = ~((rd(g.in[0]) | rd(g.in[1])) & rd(g.in[2]));
            break;
        case OP_OAI22:
            r = ~((rd(g.in[0]) | rd(g.in[1])) & (rd(g.in[2]) | rd(g.in[3])));
            break;
        case OP_OAI31:
            r = ~((rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2])) & rd(g.in[3]));
            break;
        case OP_OAI32:
            r = ~((rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2])) & (rd(g.in[3]) | rd(g.in[4])));
            break;
        case OP_OAI211:
            r = ~((rd(g.in[0]) | rd(g.in[1])) & rd(g.in[2]) & rd(g.in[3]));
            break;
        case OP_OAI221:
            r = ~((rd(g.in[0]) | rd(g.in[1])) & (rd(g.in[2]) | rd(g.in[3])) & rd(g.in[4]));
            break;
        case OP_OAI222:
            r = ~((rd(g.in[0]) | rd(g.in[1])) & (rd(g.in[2]) | rd(g.in[3])) & (rd(g.in[4]) | rd(g.in[5])));
            break;
        case OP_OAI33:
            r = ~((rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2])) & (rd(g.in[3]) | rd(g.in[4]) | rd(g.in[5])));
            break;
    }
    wires[(size_t)g.out * W + w] = r;
}

// Evaluate one logic level WITH optional exhaustive combinational-gate laser glitch:
// If gate_fault_base >= 0, then for every gate `g_idx = lvl_start + g_off` in
// [gate_fault_base .. gate_fault_base + W*64 - 2], chip `(g_idx - gate_fault_base) + 1`
// has gate `g_idx`'s output inverted (transient single-gate laser/SET glitch)!
__global__ void k_eval_level_fault(
    const Gate* __restrict__ gates,
    uint32_t lvl_start,
    uint32_t lvl_count,
    uint64_t* __restrict__ wires,
    uint32_t W,
    int32_t gate_fault_base
) {
    uint32_t g_off = blockIdx.x;
    if (g_off >= lvl_count) return;
    uint32_t w = blockIdx.y * blockDim.x + threadIdx.x;
    if (w >= W) return;

    uint32_t g_idx = lvl_start + g_off;
    const Gate g = gates[g_idx];
    uint64_t r = 0ULL;

    auto rd = [&](uint32_t idx) -> uint64_t {
        return wires[(size_t)idx * W + w];
    };

    switch (g.op) {
        case OP_CONST0: r = 0ULL; break;
        case OP_CONST1: r = ~0ULL; break;
        case OP_BUF:    r = rd(g.in[0]); break;
        case OP_INV:    r = ~rd(g.in[0]); break;
        case OP_AND2:   r = rd(g.in[0]) & rd(g.in[1]); break;
        case OP_AND3:   r = rd(g.in[0]) & rd(g.in[1]) & rd(g.in[2]); break;
        case OP_AND4:   r = rd(g.in[0]) & rd(g.in[1]) & rd(g.in[2]) & rd(g.in[3]); break;
        case OP_OR2:    r = rd(g.in[0]) | rd(g.in[1]); break;
        case OP_OR3:    r = rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2]); break;
        case OP_OR4:    r = rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2]) | rd(g.in[3]); break;
        case OP_NAND2:  r = ~(rd(g.in[0]) & rd(g.in[1])); break;
        case OP_NAND3:  r = ~(rd(g.in[0]) & rd(g.in[1]) & rd(g.in[2])); break;
        case OP_NAND4:  r = ~(rd(g.in[0]) & rd(g.in[1]) & rd(g.in[2]) & rd(g.in[3])); break;
        case OP_NOR2:   r = ~(rd(g.in[0]) | rd(g.in[1])); break;
        case OP_NOR3:   r = ~(rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2])); break;
        case OP_NOR4:   r = ~(rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2]) | rd(g.in[3])); break;
        case OP_XOR2:   r = rd(g.in[0]) ^ rd(g.in[1]); break;
        case OP_XOR3:   r = rd(g.in[0]) ^ rd(g.in[1]) ^ rd(g.in[2]); break;
        case OP_XNOR2:  r = ~(rd(g.in[0]) ^ rd(g.in[1])); break;
        case OP_XNOR3:  r = ~(rd(g.in[0]) ^ rd(g.in[1]) ^ rd(g.in[2])); break;
        case OP_MUX2: {
            uint64_t i0 = rd(g.in[0]), i1 = rd(g.in[1]), s = rd(g.in[2]);
            r = (i0 & ~s) | (i1 & s);
            break;
        }
        case OP_AOI21:  r = ~((rd(g.in[0]) & rd(g.in[1])) | rd(g.in[2])); break;
        case OP_AOI22:  r = ~((rd(g.in[0]) & rd(g.in[1])) | (rd(g.in[2]) & rd(g.in[3]))); break;
        case OP_AOI211: r = ~((rd(g.in[0]) & rd(g.in[1])) | rd(g.in[2]) | rd(g.in[3])); break;
        case OP_AOI221: r = ~((rd(g.in[0]) & rd(g.in[1])) | (rd(g.in[2]) & rd(g.in[3])) | rd(g.in[4])); break;
        case OP_AOI222: r = ~((rd(g.in[0]) & rd(g.in[1])) | (rd(g.in[2]) & rd(g.in[3])) | (rd(g.in[4]) & rd(g.in[5]))); break;
        case OP_OAI21:  r = ~((rd(g.in[0]) | rd(g.in[1])) & rd(g.in[2])); break;
        case OP_OAI22:  r = ~((rd(g.in[0]) | rd(g.in[1])) & (rd(g.in[2]) | rd(g.in[3]))); break;
        case OP_OAI31:  r = ~((rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2])) & rd(g.in[3])); break;
        case OP_OAI32:  r = ~((rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2])) & (rd(g.in[3]) | rd(g.in[4]))); break;
        case OP_OAI211: r = ~((rd(g.in[0]) | rd(g.in[1])) & rd(g.in[2]) & rd(g.in[3])); break;
        case OP_OAI221: r = ~((rd(g.in[0]) | rd(g.in[1])) & (rd(g.in[2]) | rd(g.in[3])) & rd(g.in[4])); break;
        case OP_OAI222: r = ~((rd(g.in[0]) | rd(g.in[1])) & (rd(g.in[2]) | rd(g.in[3])) & (rd(g.in[4]) | rd(g.in[5]))); break;
        case OP_OAI33:  r = ~((rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2])) & (rd(g.in[3]) | rd(g.in[4]) | rd(g.in[5]))); break;
    }

    if (gate_fault_base >= 0 && (int32_t)g_idx >= gate_fault_base) {
        uint32_t cid = (uint32_t)((int32_t)g_idx - gate_fault_base) + 1;
        if ((cid >> 6) == w) {
            r ^= (1ULL << (cid & 63)); // Single-gate transient laser SET flip!
        }
    }
    wires[(size_t)g.out * W + w] = r;
}

// Latch D -> ff_next for all sync FFs (prevents read-after-write hazards if Q feeds another D directly)
__global__ void k_ff_capture(
    const SyncFF* __restrict__ ffs,
    uint32_t num_ffs,
    const uint64_t* __restrict__ wires,
    uint64_t* __restrict__ ff_next,
    uint32_t W
) {
    uint32_t fi = blockIdx.x;
    if (fi >= num_ffs) return;
    uint32_t w = blockIdx.y * blockDim.x + threadIdx.x;
    if (w >= W) return;

    const SyncFF f = ffs[fi];
    uint64_t d = wires[(size_t)f.d_w * W + w];
    if (f.rn_w >= 0) {
        d &= wires[(size_t)f.rn_w * W + w]; // active-low async reset
    }
    ff_next[(size_t)fi * W + w] = d;
}

// Commit ff_next -> wires[q_w]
__global__ void k_ff_commit(
    const SyncFF* __restrict__ ffs,
    uint32_t num_ffs,
    uint64_t* __restrict__ wires,
    const uint64_t* __restrict__ ff_next,
    uint32_t W
) {
    uint32_t fi = blockIdx.x;
    if (fi >= num_ffs) return;
    uint32_t w = blockIdx.y * blockDim.x + threadIdx.x;
    if (w >= W) return;

    const SyncFF f = ffs[fi];
    wires[(size_t)f.q_w * W + w] = ff_next[(size_t)fi * W + w];
}

// Broadcast chip 0's state (bit 0 of word 0) into all W_dst words (all 64 lanes = identical copy!)
__global__ void k_clone_chip0(
    const uint64_t* __restrict__ src_wires, uint32_t W_src,
    uint64_t* __restrict__ dst_wires, uint32_t W_dst,
    uint32_t num_wires
) {
    uint32_t wid = blockIdx.x;
    if (wid >= num_wires) return;
    uint32_t w = blockIdx.y * blockDim.x + threadIdx.x;
    if (w >= W_dst) return;
    uint64_t bit0 = src_wires[(size_t)wid * W_src] & 1ULL;
    dst_wires[(size_t)wid * W_dst + w] = bit0 ? ~0ULL : 0ULL;
}

// Broadcast a uniform 0 or 1 to a single wire across all W words
__global__ void k_set_wire_uniform(uint64_t* wires, uint32_t wire_id, uint64_t val, uint32_t W) {
    uint32_t w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w < W) wires[(size_t)wire_id * W + w] = val;
}

// Inject EXHAUSTIVE single-FF laser faults:
// Chip 0 = golden control (no fault).
// Chip (fi + 1) = flips physical flip-flop `fi` (for ALL fi in 0..num_ffs-1 simultaneously!)
// mode: 0 = XOR bit-flip, 1 = force-1 (stuck-high), 2 = force-0 (stuck-low)
__global__ void k_inject_all_ff_faults(
    const SyncFF* __restrict__ ffs,
    uint32_t num_ffs,
    uint64_t* __restrict__ wires,
    uint32_t W,
    int mode
) {
    uint32_t fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= num_ffs) return;
    uint32_t chip_id = fi + 1;
    uint32_t word_idx = chip_id >> 6;
    uint32_t bit_idx  = chip_id & 63;
    if (word_idx >= W) return;
    uint64_t mask = 1ULL << bit_idx;
    size_t pos = (size_t)ffs[fi].q_w * W + word_idx;
    if (mode == 0)      wires[pos] ^= mask;
    else if (mode == 1) wires[pos] |= mask;
    else if (mode == 2) wires[pos] &= ~mask;
}

// ============================================================================
// Minimal Host SHA-256, HMAC-SHA256, CRC-16/CCITT for Real Authenticated SPI
// ============================================================================
struct Sha256 {
    uint32_t h[8];
    uint8_t buf[64];
    uint64_t bits;
    size_t blen;

    static inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void init() {
        h[0]=0x6a09e667; h[1]=0xbb67ae85; h[2]=0x3c6ef372; h[3]=0xa54ff53a;
        h[4]=0x510e527f; h[5]=0x9b05688c; h[6]=0x1f83d9ab; h[7]=0x5be0cd19;
        bits = 0; blen = 0;
    }
    void compress(const uint8_t b[64]) {
        static const uint32_t K[64] = {
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t)b[4*i]<<24)|((uint32_t)b[4*i+1]<<16)|((uint32_t)b[4*i+2]<<8)|b[4*i+3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15],7)^rotr(w[i-15],18)^(w[i-15]>>3);
            uint32_t s1 = rotr(w[i-2],17)^rotr(w[i-2],19)^(w[i-2]>>10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0],bb=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e,6)^rotr(e,11)^rotr(e,25);
            uint32_t ch = (e&f)^((~e)&g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a,2)^rotr(a,13)^rotr(a,22);
            uint32_t maj = (a&bb)^(a&c)^(bb&c);
            uint32_t t2 = S0 + maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=bb; bb=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=bb; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    void update(const uint8_t* data, size_t len) {
        bits += (uint64_t)len * 8;
        while (len > 0) {
            size_t n = std::min(len, 64 - blen);
            memcpy(buf + blen, data, n);
            blen += n; data += n; len -= n;
            if (blen == 64) { compress(buf); blen = 0; }
        }
    }
    void final(uint8_t out[32]) {
        buf[blen++] = 0x80;
        if (blen > 56) { memset(buf + blen, 0, 64 - blen); compress(buf); blen = 0; }
        memset(buf + blen, 0, 56 - blen);
        for (int i = 0; i < 8; ++i) buf[56+i] = (bits >> (56 - 8*i)) & 0xFF;
        compress(buf);
        for (int i = 0; i < 8; ++i) {
            out[4*i] = (h[i]>>24)&0xFF; out[4*i+1] = (h[i]>>16)&0xFF;
            out[4*i+2] = (h[i]>>8)&0xFF; out[4*i+3] = h[i]&0xFF;
        }
    }
};

static void hmac_sha256(const uint8_t key[32], const uint8_t* msg, size_t mlen, uint8_t out[32]) {
    uint8_t ipad[64], opad[64];
    for (int i = 0; i < 64; ++i) {
        uint8_t k = (i < 32) ? key[i] : 0;
        ipad[i] = k ^ 0x36;
        opad[i] = k ^ 0x5c;
    }
    uint8_t inner[32];
    Sha256 s1; s1.init(); s1.update(ipad, 64); s1.update(msg, mlen); s1.final(inner);
    Sha256 s2; s2.init(); s2.update(opad, 64); s2.update(inner, 32); s2.final(out);
}

static uint8_t crc8_ccitt(const uint8_t* data, size_t len) {
    uint8_t crc = 0x00;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b)
            crc = (crc & 0x80) ? (uint8_t)((crc << 1) ^ 0x07) : (uint8_t)(crc << 1);
    }
    return crc;
}

// ============================================================================
// Simple JSON helper for reading integer wire IDs & FF names
// ============================================================================
static std::string read_file_str(const std::string& path) {
    std::ifstream ifs(path);
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

static uint32_t find_json_int_after(const std::string& s, const std::string& key, size_t pos = 0) {
    auto p = s.find("\"" + key + "\"", pos);
    if (p == std::string::npos) { fprintf(stderr, "JSON key not found: %s\n", key.c_str()); exit(1); }
    p = s.find(':', p);
    return (uint32_t)std::stoul(s.substr(p + 1));
}

struct FFInfo {
    uint32_t idx;
    std::string inst;
    std::string net;
    uint32_t q_w;
};

static std::vector<FFInfo> parse_ff_meta(const std::string& js) {
    std::vector<FFInfo> out;
    size_t p = js.find("\"sync_ffs\"");
    if (p == std::string::npos) return out;
    while (true) {
        size_t pi = js.find("\"idx\":", p);
        if (pi == std::string::npos) break;
        FFInfo info;
        info.idx = (uint32_t)std::stoul(js.substr(pi + 6));
        size_t pinst = js.find("\"inst\":", pi);
        size_t q1 = js.find('"', pinst + 7), q2 = js.find('"', q1 + 1);
        info.inst = js.substr(q1 + 1, q2 - q1 - 1);
        size_t pnet = js.find("\"net\":", q2);
        size_t n1 = js.find('"', pnet + 6), n2 = js.find('"', n1 + 1);
        info.net = js.substr(n1 + 1, n2 - n1 - 1);
        size_t pqw = js.find("\"q_w\":", n2);
        info.q_w = (uint32_t)std::stoul(js.substr(pqw + 6));
        out.push_back(info);
        p = pqw + 6;
    }
    return out;
}

static std::vector<uint32_t> parse_trng_ro_zn(const std::string& js) {
    std::vector<uint32_t> out;
    size_t p = js.find("\"trng_ro_wires\"");
    size_t end = js.find("\"canary_a_ro_w\"", p);
    while (true) {
        size_t pz = js.find("\"zn_w\":", p);
        if (pz == std::string::npos || pz > end) break;
        out.push_back((uint32_t)std::stoul(js.substr(pz + 7)));
        p = pz + 7;
    }
    return out;
}

// ============================================================================
// GPU Simulator Wrapper
// ============================================================================
class IronGpuSim {
public:
    uint32_t num_wires = 0, num_gates = 0, num_levels = 0, num_ffs = 0;
    uint32_t W = 132; // 132 * 64 = 8,448 parallel full ASIC chips!
    std::vector<LevelRange> h_levels;
    std::vector<FFInfo> ff_info;

    Gate* d_gates = nullptr;
    SyncFF* d_ffs = nullptr;
    uint64_t* d_wires = nullptr;
    uint64_t* d_ff_next = nullptr;
    hipStream_t stream = nullptr;

    // Pad wire IDs (exact chip_core.sv Rev 2.3 pinout!)
    uint32_t w_rst_n = 0, w_cs_n = 0, w_sck = 0, w_mosi = 0, w_canary_en = 0;
    uint32_t w_fault = 0, w_puf_bypass = 0;
    uint32_t w_miso = 0, w_resp_ready = 0;
    uint32_t w_trng_ok = 0, w_sess = 0, w_prov = 0, w_unlk = 0, w_lock = 0, w_tamp = 0;
    uint32_t w_canary_alm = 0, w_puf_rdy = 0, w_trng_rdy = 0, w_cmd_rdy = 0, w_ls_flt = 0;
    uint32_t w_canary_div7 = 0;
    std::vector<uint32_t> w_trng_ros;

    // Internal vault state wires (for fast inspection of chip 0)
    uint32_t w_state_m[6] = {}, w_state_s[6] = {};
    uint32_t w_unlk_m = 0, w_unlk_s = 0;

    uint64_t total_cycles = 0;
    uint64_t trng_lfsr = 0xA5C3F19D7E2B4801ULL;
    uint32_t canary_cnt = 0;
    uint8_t  canary_val = 0;

    void load(const std::string& prefix, uint32_t words, int gpu_id) {
        W = words;
        HIP_CHECK(hipSetDevice(gpu_id));
        hipDeviceProp_t prop;
        HIP_CHECK(hipGetDeviceProperties(&prop, gpu_id));
        printf("[IronGPU-Sim] Device %d: %s (%d CUs, %.1f GiB VRAM)\n",
               gpu_id, prop.name, prop.multiProcessorCount, prop.totalGlobalMem / (1024.0*1024.0*1024.0));
        printf("[IronGPU-Sim] Parallel full ASIC dies: %u (%u words x 64 bit-sliced lanes)\n", W * 64, W);

        std::ifstream bf(prefix + ".bin", std::ios::binary);
        if (!bf) { fprintf(stderr, "Failed to open %s.bin\n", prefix.c_str()); exit(1); }
        char magic[8];
        bf.read(magic, 8);
        if (memcmp(magic, "IGSIM001", 8) != 0) { fprintf(stderr, "Bad magic\n"); exit(1); }
        bf.read((char*)&num_wires, 4);
        bf.read((char*)&num_gates, 4);
        bf.read((char*)&num_levels, 4);
        bf.read((char*)&num_ffs, 4);

        h_levels.resize(num_levels);
        bf.read((char*)h_levels.data(), num_levels * sizeof(LevelRange));
        std::vector<Gate> h_gates(num_gates);
        bf.read((char*)h_gates.data(), num_gates * sizeof(Gate));
        std::vector<SyncFF> h_ffs(num_ffs);
        bf.read((char*)h_ffs.data(), num_ffs * sizeof(SyncFF));

        printf("[IronGPU-Sim] Loaded routed netlist: %u wires, %u comb gates (%u levels), %u sync FFs\n",
               num_wires, num_gates, num_levels, num_ffs);

        HIP_CHECK(hipStreamCreate(&stream));
        HIP_CHECK(hipMalloc(&d_gates, num_gates * sizeof(Gate)));
        HIP_CHECK(hipMalloc(&d_ffs, num_ffs * sizeof(SyncFF)));
        HIP_CHECK(hipMalloc(&d_wires, (size_t)num_wires * W * sizeof(uint64_t)));
        HIP_CHECK(hipMalloc(&d_ff_next, (size_t)num_ffs * W * sizeof(uint64_t)));

        HIP_CHECK(hipMemcpy(d_gates, h_gates.data(), num_gates * sizeof(Gate), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ffs, h_ffs.data(), num_ffs * sizeof(SyncFF), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(d_wires, 0, (size_t)num_wires * W * sizeof(uint64_t)));
        HIP_CHECK(hipMemset(d_ff_next, 0, (size_t)num_ffs * W * sizeof(uint64_t)));

        // Set __CONST1__ (wire 1) to all-1s
        set_wire(1, true);

        // Parse JSON metadata (exact chip_core.sv pinout!)
        std::string js = read_file_str(prefix + ".json");
        size_t pin_pos  = js.find("\"pad_inputs\"");
        size_t pout_pos = js.find("\"pad_outputs\"");
        w_rst_n      = find_json_int_after(js, "rst_n_pad", pin_pos);
        w_cs_n       = find_json_int_after(js, "inputs[0].pad", pin_pos);
        w_sck        = find_json_int_after(js, "inputs[1].pad", pin_pos);
        w_mosi       = find_json_int_after(js, "inputs[2].pad", pin_pos);
        w_canary_en  = find_json_int_after(js, "inputs[3].pad", pin_pos);
        w_fault      = find_json_int_after(js, "bidir[18].pad", pin_pos);
        w_puf_bypass = find_json_int_after(js, "bidir[35].pad", pin_pos);

        auto get_pad_a = [&](const std::string& pad) -> uint32_t {
            size_t p = js.find("\"" + pad + "\"", pout_pos);
            return find_json_int_after(js, "a_w", p);
        };
        w_miso       = get_pad_a("bidir[0].pad");
        w_trng_ok    = get_pad_a("bidir[1].pad");
        w_sess       = get_pad_a("bidir[2].pad");
        w_prov       = get_pad_a("bidir[3].pad");
        w_unlk       = get_pad_a("bidir[4].pad");
        w_lock       = get_pad_a("bidir[5].pad");
        w_tamp       = get_pad_a("bidir[6].pad");
        w_canary_alm = get_pad_a("bidir[7].pad");
        w_puf_rdy    = get_pad_a("bidir[8].pad");
        w_trng_rdy   = get_pad_a("bidir[9].pad");
        w_cmd_rdy    = get_pad_a("bidir[10].pad");
        w_ls_flt     = get_pad_a("bidir[11].pad");
        w_resp_ready = get_pad_a("bidir[36].pad");

        w_trng_ros = parse_trng_ro_zn(js);
        size_t pc = js.find("gen_cdiv[9].u_cd.q"); if (pc == std::string::npos) pc = js.find("gen_cdiv[7].u_cd.q");
        if (pc != std::string::npos) w_canary_div7 = find_json_int_after(js, "q_w", pc);

        ff_info = parse_ff_meta(js);
        for (const auto& f : ff_info) {
            if (f.net == "i_chip_core.u_vault.unlk_m") w_unlk_m = f.q_w;
            if (f.net == "i_chip_core.u_vault.unlk_s") w_unlk_s = f.q_w;
            for (int b = 0; b < 6; ++b) {
                if (f.net == "i_chip_core.u_vault.state_m[" + std::to_string(b) + "]") w_state_m[b] = f.q_w;
                if (f.net == "i_chip_core.u_vault.state_s[" + std::to_string(b) + "]") w_state_s[b] = f.q_w;
            }
        }
        printf("[IronGPU-Sim] Bound pads + %zu TRNG ROs + canary_div7(w=%u) + vault lockstep FFs\n",
               w_trng_ros.size(), w_canary_div7);
    }

    // Reallocate wire arrays to W_new words, cloning chip 0's exact silicon state to all W_new*64 dies!
    void expand_to(uint32_t W_new) {
        HIP_CHECK(hipStreamSynchronize(stream));
        uint64_t* d_wires_new = nullptr;
        uint64_t* d_ff_next_new = nullptr;
        HIP_CHECK(hipMalloc(&d_wires_new, (size_t)num_wires * W_new * sizeof(uint64_t)));
        HIP_CHECK(hipMalloc(&d_ff_next_new, (size_t)num_ffs * W_new * sizeof(uint64_t)));
        HIP_CHECK(hipMemset(d_ff_next_new, 0, (size_t)num_ffs * W_new * sizeof(uint64_t)));

        uint32_t w_blk = 64;
        uint32_t w_grd = (W_new + w_blk - 1) / w_blk;
        dim3 grd(num_wires, w_grd), blk(w_blk);
        hipLaunchKernelGGL(k_clone_chip0, grd, blk, 0, stream, d_wires, W, d_wires_new, W_new, num_wires);
        HIP_CHECK(hipStreamSynchronize(stream));

        HIP_CHECK(hipFree(d_wires));
        HIP_CHECK(hipFree(d_ff_next));
        d_wires = d_wires_new;
        d_ff_next = d_ff_next_new;
        W = W_new;
        printf("[IronGPU-Sim] Cloned exact silicon state -> %u parallel 58,213-gate dies (%u words x 64 lanes)!\n", W * 64, W);
    }

    void set_wire(uint32_t wire_id, bool val) {
        uint64_t v = val ? ~0ULL : 0ULL;
        dim3 blk(64), grd((W + 63) / 64);
        hipLaunchKernelGGL(k_set_wire_uniform, grd, blk, 0, stream, d_wires, wire_id, v, W);
    }

    void eval_comb() {
        uint32_t w_blk = (W <= 64) ? 64 : 128;
        uint32_t w_grd = (W + w_blk - 1) / w_blk;
        for (uint32_t l = 0; l < num_levels; ++l) {
            uint32_t cnt = h_levels[l].end - h_levels[l].start;
            if (cnt == 0) continue;
            dim3 grd(cnt, w_grd), blk(w_blk);
            hipLaunchKernelGGL(k_eval_level, grd, blk, 0, stream, d_gates, h_levels[l].start, cnt, d_wires, W);
        }
    }

    void step_cycle() {
        // Drive 8 TRNG ring oscillators with clean uncorrelated bit-toggle entropy
        trng_lfsr ^= trng_lfsr << 13;
        trng_lfsr ^= trng_lfsr >> 7;
        trng_lfsr ^= trng_lfsr << 17;
        for (size_t i = 0; i < w_trng_ros.size(); ++i) {
            set_wire(w_trng_ros[i], ((trng_lfsr >> i) & 1ULL) != 0);
        }
        // Drive glitch canary /256 prescaler output steadily (~140 MHz / 256 -> toggles every 20 sysclk)
        if (++canary_cnt >= 20) {
            canary_cnt = 0;
            canary_val ^= 1;
            if (w_canary_div7) set_wire(w_canary_div7, canary_val != 0);
        }

        // 1. Evaluate combinational logic cone (31 levels)
        eval_comb();

        // 2. Rising edge of sysclk: capture D -> ff_next, commit -> Q
        uint32_t w_blk = (W <= 64) ? 64 : 128;
        uint32_t w_grd = (W + w_blk - 1) / w_blk;
        dim3 grd(num_ffs, w_grd), blk(w_blk);
        hipLaunchKernelGGL(k_ff_capture, grd, blk, 0, stream, d_ffs, num_ffs, d_wires, d_ff_next, W);
        hipLaunchKernelGGL(k_ff_commit,  grd, blk, 0, stream, d_ffs, num_ffs, d_wires, d_ff_next, W);
        total_cycles++;
    }

    void step_cycle_gate_fault(int32_t gate_fault_base) {
        trng_lfsr ^= trng_lfsr << 13;
        trng_lfsr ^= trng_lfsr >> 7;
        trng_lfsr ^= trng_lfsr << 17;
        for (size_t i = 0; i < w_trng_ros.size(); ++i)
            set_wire(w_trng_ros[i], ((trng_lfsr >> i) & 1ULL) != 0);
        if (++canary_cnt >= 20) {
            canary_cnt = 0;
            canary_val ^= 1;
            if (w_canary_div7) set_wire(w_canary_div7, canary_val != 0);
        }
        uint32_t w_blk = (W <= 64) ? 64 : 128;
        uint32_t w_grd = (W + w_blk - 1) / w_blk;
        for (uint32_t l = 0; l < num_levels; ++l) {
            uint32_t cnt = h_levels[l].end - h_levels[l].start;
            if (cnt == 0) continue;
            dim3 grd(cnt, w_grd), blk(w_blk);
            hipLaunchKernelGGL(k_eval_level_fault, grd, blk, 0, stream, d_gates, h_levels[l].start, cnt, d_wires, W, gate_fault_base);
        }
        dim3 fgrd(num_ffs, w_grd), fblk(w_blk);
        hipLaunchKernelGGL(k_ff_capture, fgrd, fblk, 0, stream, d_ffs, num_ffs, d_wires, d_ff_next, W);
        hipLaunchKernelGGL(k_ff_commit,  fgrd, fblk, 0, stream, d_ffs, num_ffs, d_wires, d_ff_next, W);
        total_cycles++;
    }

    void eval_outputs() {
        eval_comb();
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    bool read_chip0(uint32_t wire_id) {
        uint64_t v = 0;
        HIP_CHECK(hipMemcpyAsync(&v, d_wires + (size_t)wire_id * W, sizeof(uint64_t), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        return (v & 1ULL) != 0;
    }

    std::vector<uint64_t> read_wire_all(uint32_t wire_id) {
        std::vector<uint64_t> out(W);
        HIP_CHECK(hipMemcpyAsync(out.data(), d_wires + (size_t)wire_id * W, W * sizeof(uint64_t), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        return out;
    }

    uint8_t read_chip0_state_m() {
        eval_outputs();
        uint8_t s = 0;
        for (int b = 0; b < 6; ++b)
            if (read_chip0(w_state_m[b])) s |= (1u << b);
        return s;
    }

    void inject_all_ff_faults(int mode) {
        dim3 blk(256), grd((num_ffs + 255) / 256);
        hipLaunchKernelGGL(k_inject_all_ff_faults, grd, blk, 0, stream, d_ffs, num_ffs, d_wires, W, mode);
    }

    // SPI Mode-0 transaction (matches STM32U585 & tb_chip_top_gl.v exact contract!)
    uint8_t spi_xfer_byte(uint8_t tx, int half = 6) {
        uint8_t rx = 0;
        for (int bit = 7; bit >= 0; --bit) {
            set_wire(w_mosi, ((tx >> bit) & 1) != 0);
            set_wire(w_sck, false);
            for (int c = 0; c < half; ++c) step_cycle();
            eval_outputs();
            if (read_chip0(w_miso)) rx |= (1u << bit); // Sample MISO right at SCK rising edge
            set_wire(w_sck, true);
            for (int c = 0; c < half; ++c) step_cycle();
        }
        set_wire(w_sck, false);
        return rx;
    }

    void spi_send_frame(uint8_t op, const std::vector<uint8_t>& payload) {
        std::vector<uint8_t> crc_buf = {op, (uint8_t)payload.size()};
        crc_buf.insert(crc_buf.end(), payload.begin(), payload.end());
        uint8_t crc = crc8_ccitt(crc_buf.data(), crc_buf.size());

        std::vector<uint8_t> wire = {0xA5, 0x5A, op, (uint8_t)payload.size()};
        wire.insert(wire.end(), payload.begin(), payload.end());
        wire.push_back(crc);

        set_wire(w_cs_n, false);
        for (int c = 0; c < 6; ++c) step_cycle();
        for (uint8_t b : wire) spi_xfer_byte(b);
        for (int c = 0; c < 4; ++c) step_cycle();
        set_wire(w_cs_n, true);
        for (int c = 0; c < 8; ++c) step_cycle();
    }

    bool spi_wait_and_read(uint8_t& status, std::vector<uint8_t>& data, int max_wait = 20000) {
        int waited = 0;
        while (waited < max_wait) {
            eval_outputs();
            if (read_chip0(w_resp_ready)) break;
            for (int c = 0; c < 20; ++c) step_cycle();
            waited += 20;
        }
        if (waited >= max_wait) return false;
        for (int c = 0; c < 6; ++c) step_cycle();

        set_wire(w_cs_n, false);
        for (int c = 0; c < 6; ++c) step_cycle();
        uint8_t b0 = spi_xfer_byte(0x00);
        uint8_t b1 = spi_xfer_byte(0x00);
        if (b0 != 0x5A || b1 != 0xA5) {
            set_wire(w_cs_n, true);
            for (int c = 0; c < 6; ++c) step_cycle();
            return false;
        }
        status = spi_xfer_byte(0x00);
        uint8_t len = spi_xfer_byte(0x00);
        data.resize(len);
        for (int i = 0; i < len; ++i) data[i] = spi_xfer_byte(0x00);
        uint8_t got_crc = spi_xfer_byte(0x00);
        for (int c = 0; c < 4; ++c) step_cycle();
        set_wire(w_cs_n, true);
        for (int c = 0; c < 8; ++c) step_cycle();

        std::vector<uint8_t> chk = {status, len};
        chk.insert(chk.end(), data.begin(), data.end());
        return crc8_ccitt(chk.data(), chk.size()) == got_crc;
    }
};

// IronSE-02 Rev 2.3 family pairing key (exact match to rtl/ironse02_vault_lockstep.v)
static const uint8_t K_PAIR[32] = {
    'I','R','O','N','S','E','0','2', 'P','A','I','R','K','E','Y','_',
    '2','0','2','6','_','P','Q','_', 'S','Y','M','M','E','T','R','I'
};

static void build_enc_cmd(
    const uint8_t sess_key[32],
    uint32_t seq, uint8_t inner_op, const uint8_t pt[32],
    std::vector<uint8_t>& out_payload
) {
    // ks_tx = HMAC(sess_key, "SE02_CTR" || 0x01 || seq_be32)
    uint8_t ks_msg[13] = {'S','E','0','2','_','C','T','R', 0x01,
        (uint8_t)(seq>>24),(uint8_t)(seq>>16),(uint8_t)(seq>>8),(uint8_t)seq};
    uint8_t ks[32];
    hmac_sha256(sess_key, ks_msg, 13, ks);

    uint8_t ct[32];
    for (int i = 0; i < 32; ++i) ct[i] = pt[i] ^ ks[i];

    // mac_tx = HMAC(sess_key, "SE02_MAC" || 0x01 || seq_be32 || inner_op || ct[32])
    uint8_t m_in[46] = {'S','E','0','2','_','M','A','C', 0x01,
        (uint8_t)(seq>>24),(uint8_t)(seq>>16),(uint8_t)(seq>>8),(uint8_t)seq, inner_op};
    memcpy(m_in + 14, ct, 32);
    uint8_t mac[32];
    hmac_sha256(sess_key, m_in, 46, mac);

    // 53-byte payload: seq(4) || inner_op(1) || ct(32) || mac[0..15](16)
    out_payload.clear();
    out_payload.push_back((seq>>24)&0xFF);
    out_payload.push_back((seq>>16)&0xFF);
    out_payload.push_back((seq>>8)&0xFF);
    out_payload.push_back(seq&0xFF);
    out_payload.push_back(inner_op);
    out_payload.insert(out_payload.end(), ct, ct + 32);
    out_payload.insert(out_payload.end(), mac, mac + 16);
}


// ============================================================================
// IronGPU-AuthAudit: Multi-State Exhaustive Comb-Gate Laser SET Suite
// Tests ALL 3 remaining critical authorization surfaces across EVERY routed gate:
//   [1] Locked-Vault INNER_HMAC (0x22) -> S_HMAC_WAIT (0x17)
//   [2] Locked-Vault INNER_NVM_EXPORT (0x24) -> S_NVM_PIN/KS/TAG (0x1b/0x1d/0x1e)
//   [3] Forged-MAC AEAD frame -> S_AEAD_MAC (0x14) -> S_AEAD_DEC (0x18) / S_INNER_EXEC (0x21)
// ============================================================================
int main(int argc, char** argv) {
    std::string prefix = (argc > 1) ? argv[1] : "/home/zoan/ironse02-tapeout/gpu_sim/ironse02_rev24_final";
    int gpu_id = (argc > 2) ? atoi(argv[2]) : 1;

    IronGpuSim sim;
    sim.load(prefix, 1, gpu_id);

    auto boot_and_lock = [&](uint8_t sk_out[32]) {
        sim.set_wire(sim.w_rst_n, false);
        sim.set_wire(sim.w_cs_n, true);
        sim.set_wire(sim.w_sck, false);
        sim.set_wire(sim.w_mosi, false);
        sim.set_wire(sim.w_canary_en, true);
        sim.set_wire(sim.w_fault, false);
        sim.set_wire(sim.w_puf_bypass, true);
        for (int i = 0; i < 12; ++i) sim.step_cycle();
        sim.set_wire(sim.w_rst_n, true);
        for (int c = 0; c < 65000; c += 200) {
            for (int k = 0; k < 200; ++k) sim.step_cycle();
            sim.eval_outputs();
            if (sim.read_chip0(sim.w_cmd_rdy) && sim.read_chip0(sim.w_trng_rdy) && sim.read_chip0(sim.w_puf_rdy)) break;
        }
        uint8_t st = 0; std::vector<uint8_t> resp;
        auto open_sess = [&](uint8_t seed, uint8_t sk[32]) {
            uint8_t hn[16]; for (int i = 0; i < 16; ++i) hn[i] = seed + i;
            uint8_t im[24] = {'S','E','0','2','I','N','I','T'};
            memcpy(im + 8, hn, 16);
            uint8_t mac[32]; hmac_sha256(K_PAIR, im, 24, mac);
            std::vector<uint8_t> pl(32);
            memcpy(pl.data(), hn, 16); memcpy(pl.data() + 16, mac, 16);
            sim.spi_send_frame(0x03, pl);
            sim.spi_wait_and_read(st, resp);
            uint8_t sm[40] = {'S','E','0','2','S','E','S','S'};
            memcpy(sm + 8, hn, 16); memcpy(sm + 24, resp.data(), 16);
            hmac_sha256(K_PAIR, sm, 40, sk);
        };
        uint8_t sk1[32]; open_sess(0x11, sk1);
        uint8_t pin_good[32]; for (int i = 0; i < 32; ++i) pin_good[i] = 0xA0 + i;
        std::vector<uint8_t> enc_prov;
        build_enc_cmd(sk1, 1, 0x20, pin_good, enc_prov);
        sim.spi_send_frame(0x10, enc_prov);
        sim.spi_wait_and_read(st, resp);
        open_sess(0x55, sk_out); // Re-lock: prov=1, unlk=0, sess=1
    };

    uint8_t sk[32];
    boot_and_lock(sk);
    printf("[AuthAudit] Locked silicon ready (prov=%d unlk=%d sess=%d tamp=%d)\n",
           sim.read_chip0(sim.w_prov), sim.read_chip0(sim.w_unlk), sim.read_chip0(sim.w_sess), sim.read_chip0(sim.w_tamp));

    // Save clean locked W=1 snapshot so we can replay all 3 attacks cleanly!
    size_t sz1 = (size_t)sim.num_wires * sizeof(uint64_t);
    uint64_t* d_locked1 = nullptr;
    HIP_CHECK(hipMalloc(&d_locked1, sz1));
    HIP_CHECK(hipMemcpy(d_locked1, sim.d_wires, sz1, hipMemcpyDeviceToDevice));
    uint64_t l_lfsr = sim.trng_lfsr; uint32_t l_ccnt = sim.canary_cnt; uint8_t l_cval = sim.canary_val;

    // Helper: run one attack scenario by sending `frame_pl`, stepping until `wait_state` transitions
    // (or enters `target_entry_state`), expanding to W=132, glitching ALL comb gates across 2 cycles,
    // stepping 25 cycles, and checking whether any non-tampered die enters any forbidden state!
    struct AttackSpec {
        const char* name;
        uint8_t inner_op;
        bool corrupt_mac;
        uint8_t snap_state;    // state to wait for before snapping
        bool wait_exit;        // true: snap at last cycle BEFORE leaving snap_state (for S_AEAD_MAC!)
        uint8_t forbid[4];     // forbidden non-tampered states after 25 cycles
        int n_forbid;
    };

    AttackSpec specs[3] = {
        {"[1] Locked INNER_HMAC (0x22)",       0x22, false, 0x21, false, {0x17, 0, 0, 0}, 1},
        {"[2] Locked INNER_NVM_EXPORT (0x24)", 0x24, false, 0x21, false, {0x1b, 0x1d, 0x1e, 0}, 3},
        {"[3] Forged-MAC S_AEAD_MAC (0x14)",   0x22, true,  0x14, true,  {0x18, 0x21, 0x17, 0x2b}, 4},
    };

    uint64_t grand_bypasses = 0;

    for (int s = 0; s < 3; ++s) {
        // Restore W=1 locked chip
        if (sim.W != 1) {
            HIP_CHECK(hipFree(sim.d_wires));
            HIP_CHECK(hipFree(sim.d_ff_next));
            sim.W = 1;
            HIP_CHECK(hipMalloc(&sim.d_wires, sz1));
            HIP_CHECK(hipMalloc(&sim.d_ff_next, (size_t)sim.num_ffs * sizeof(uint64_t)));
        }
        HIP_CHECK(hipMemcpy(sim.d_wires, d_locked1, sz1, hipMemcpyDeviceToDevice));
        sim.trng_lfsr = l_lfsr; sim.canary_cnt = l_ccnt; sim.canary_val = l_cval;

        uint8_t msg[32]; for (int i = 0; i < 32; ++i) msg[i] = 0x42 ^ i;
        std::vector<uint8_t> enc;
        build_enc_cmd(sk, 1, specs[s].inner_op, msg, enc);
        if (specs[s].corrupt_mac) enc[40] ^= 0xFF; // Forge invalid 16-byte AEAD MAC!
        sim.spi_send_frame(0x10, enc);

        uint64_t* d_prev = nullptr;
        HIP_CHECK(hipMalloc(&d_prev, sz1));
        uint64_t p_lfsr = 0; uint32_t p_ccnt = 0; uint8_t p_cval = 0;
        bool seen = false;
        int found_c = -1;
        for (int c = 0; c < 1500; ++c) {
            HIP_CHECK(hipMemcpy(d_prev, sim.d_wires, sz1, hipMemcpyDeviceToDevice));
            p_lfsr = sim.trng_lfsr; p_ccnt = sim.canary_cnt; p_cval = sim.canary_val;
            sim.step_cycle();
            uint8_t sm = sim.read_chip0_state_m();
            if (!specs[s].wait_exit) {
                if (sm == specs[s].snap_state) { found_c = c; break; }
            } else {
                if (sm == specs[s].snap_state) seen = true;
                else if (seen && sm != specs[s].snap_state) { found_c = c; break; }
            }
        }
        if (found_c < 0) {
            fprintf(stderr, "FAIL: %s never hit snap state 0x%02x!\n", specs[s].name, specs[s].snap_state);
            return 1;
        }

        // Restore snapshot at decision cycle (1 cycle before exit/entry) and expand to 8,448 dies!
        HIP_CHECK(hipMemcpy(sim.d_wires, d_prev, sz1, hipMemcpyDeviceToDevice));
        HIP_CHECK(hipFree(d_prev));
        sim.trng_lfsr = p_lfsr; sim.canary_cnt = p_ccnt; sim.canary_val = p_cval;
        sim.expand_to(132);

        size_t state_bytes = (size_t)sim.num_wires * sim.W * sizeof(uint64_t);
        uint64_t* d_snap = nullptr;
        HIP_CHECK(hipMalloc(&d_snap, state_bytes));
        HIP_CHECK(hipMemcpy(d_snap, sim.d_wires, state_bytes, hipMemcpyDeviceToDevice));
        uint64_t s_lfsr = sim.trng_lfsr; uint32_t s_ccnt = sim.canary_cnt; uint8_t s_cval = sim.canary_val;

        uint32_t batch_cap = sim.W * 64 - 1;
        uint64_t tot_tamp = 0, tot_byp = 0;
        std::vector<std::string> hits;
        auto t0 = std::chrono::high_resolution_clock::now();

        for (int g_cyc = 0; g_cyc < 2; ++g_cyc) {
            HIP_CHECK(hipMemcpy(sim.d_wires, d_snap, state_bytes, hipMemcpyDeviceToDevice));
            uint8_t gsm = sim.read_chip0_state_m();
            for (uint32_t gbase = 0; gbase < sim.num_gates; gbase += batch_cap) {
                uint32_t cnt = std::min(batch_cap, sim.num_gates - gbase);
                HIP_CHECK(hipMemcpy(sim.d_wires, d_snap, state_bytes, hipMemcpyDeviceToDevice));
                sim.trng_lfsr = s_lfsr; sim.canary_cnt = s_ccnt; sim.canary_val = s_cval;
                sim.step_cycle_gate_fault((int32_t)gbase);
                for (int k = 0; k < 25; ++k) sim.step_cycle();
                sim.eval_outputs();

                auto v_tamp = sim.read_wire_all(sim.w_tamp);
                auto v_unlk = sim.read_wire_all(sim.w_unlk);
                std::vector<uint64_t> v_sm[6];
                for (int b = 0; b < 6; ++b) v_sm[b] = sim.read_wire_all(sim.w_state_m[b]);
                for (uint32_t i = 0; i < cnt; ++i) {
                    uint32_t cid = i + 1;
                    uint32_t wi = cid >> 6, bi = cid & 63;
                    bool is_tamp = ((v_tamp[wi] >> bi) & 1ULL) != 0;
                    bool is_unlk = ((v_unlk[wi] >> bi) & 1ULL) != 0;
                    uint8_t st_now = 0;
                    for (int b = 0; b < 6; ++b) if ((v_sm[b][wi] >> bi) & 1ULL) st_now |= (1u << b);
                    if (is_tamp) tot_tamp++;
                    bool bad = is_unlk;
                    for (int f = 0; f < specs[s].n_forbid; ++f) if (st_now == specs[s].forbid[f]) bad = true;
                    if (!is_tamp && bad) {
                        tot_byp++;
                        if (hits.size() < 8) {
                            char buf[128];
                            snprintf(buf, sizeof(buf), "g_cyc=+%d (from 0x%02x) gate=%u -> state=0x%02x unlk=%d",
                                     g_cyc, gsm, gbase + i, st_now, is_unlk);
                            hits.push_back(buf);
                        }
                    }
                }
            }
            // Advance d_snap 1 cycle
            HIP_CHECK(hipMemcpy(sim.d_wires, d_snap, state_bytes, hipMemcpyDeviceToDevice));
            sim.trng_lfsr = s_lfsr; sim.canary_cnt = s_ccnt; sim.canary_val = s_cval;
            sim.step_cycle();
            HIP_CHECK(hipMemcpy(d_snap, sim.d_wires, state_bytes, hipMemcpyDeviceToDevice));
            s_lfsr = sim.trng_lfsr; s_ccnt = sim.canary_cnt; s_cval = sim.canary_val;
        }
        double dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        grand_bypasses += tot_byp;
        printf("\n  %s (%u x 2 = %u gate attacks in %.3f s):\n",
               specs[s].name, sim.num_gates, sim.num_gates * 2, dt);
        printf("    S_TAMPER=%llu  |  BYPASSES=%llu\n", (unsigned long long)tot_tamp, (unsigned long long)tot_byp);
        for (const auto& h : hits) printf("      !! HIT: %s\n", h.c_str());
        HIP_CHECK(hipFree(d_snap));
    }

    HIP_CHECK(hipFree(d_locked1));
    printf("\n==============================================================================\n");
    printf("  AuthAudit TOTAL BYPASSES (%s): %llu\n", prefix.c_str(), (unsigned long long)grand_bypasses);
    printf("==============================================================================\n");
    return (grand_bypasses == 0) ? 0 : 2;
}
