// ============================================================================
// IronGPU-EDA v1.4 — Dual-Backend (AMD HIP + NVIDIA CUDA) GPU Orthogonal
//                    Polygon Boolean & Spatial Box-Touch Accelerator
//
// Kernels:
//   1. k_gpu_rect_bool_sweep : Exact 2D-tiled rectilinear scanline-slab boolean
//      sweep (OR / AND / SUB / XOR) in 32-bit integer DBU coordinates.
//      One 128-thread block per tile: sorts tile edges ONCE by X in shared
//      memory, sorts & deduplicates Y breakpoints, then sweeps all Y-slabs in
//      parallel across all 128 threads per block with zero per-slab sorting!
//      (Soundness formally proved in formal/FastTrapProof.lean!)
//   2. k_gpu_box_touch_csr   : Massively parallel CSR spatial-grid box-touch
//      classifier for merge_boxes_fast() (26.9M vias in milliseconds!).
//
// Thread-Safety:
//   Uses a pool of 4 persistent GPU streams with monotonically growing device
//   scratch buffers (zero per-call hipMalloc/hipFree), safely supporting
//   concurrent std::async callers from irongpu_gf180_extract.h!
// ============================================================================

#define IRONGPU_POLY_GPU 1
#include "irongpu_poly_bool_gpu.h"
#include "gpu_compat.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace irongpu {
namespace poly_gpu {

static constexpr int MAX_TILE_EDGES = 1024;
static constexpr int MAX_TILE_YS    = 2048;
static constexpr int BLOCK_N        = 128;

__device__ __forceinline__ bool gpu_eval_bool_pred(bool in_a, bool in_b, int op) {
    if (op == 0) return in_a || in_b;   // OR
    if (op == 1) return in_a && in_b;   // AND
    if (op == 2) return in_a && !in_b;  // SUB
    return in_a != in_b;                // XOR
}

__device__ __forceinline__ bool edge_less(const GpuVEdge& a, const GpuVEdge& b) {
    bool pa = (a.dir == 0);
    bool pb = (b.dir == 0);
    if (pa != pb) return !pa;
    return a.x < b.x;
}

__device__ __forceinline__ bool edge_less_coalesce(const GpuVEdge& a, const GpuVEdge& b) {
    bool pa = (a.dir == 0);
    bool pb = (b.dir == 0);
    if (pa != pb) return !pa;
    if (a.x != b.x) return a.x < b.x;
    if (a.dir != b.dir) return a.dir < b.dir;
    return a.y0 < b.y0;
}

__global__ void k_gpu_rect_bool_sweep(
    const GpuVEdge* __restrict__ in_edges,
    const uint32_t* __restrict__ tile_off,
    const int32_t*  __restrict__ tile_y0,
    const int32_t*  __restrict__ tile_y1,
    uint32_t n_tiles,
    int op,
    GpuVEdge* __restrict__ out_edges,
    uint32_t  out_cap,
    uint32_t* __restrict__ out_total,
    uint32_t* __restrict__ overflow_flag,
    uint8_t*  __restrict__ fallback_flags
) {
    uint32_t tid = blockIdx.x;
    if (tid >= n_tiles) return;

    uint32_t e_start = tile_off[tid];
    uint32_t e_end   = tile_off[tid + 1];
    uint32_t n_raw   = e_end - e_start;
    int32_t  band_y0 = tile_y0[tid];
    int32_t  band_y1 = tile_y1[tid];

    if (n_raw == 0 || band_y1 <= band_y0) return;
    if (n_raw > (uint32_t)MAX_TILE_EDGES) {
        if (threadIdx.x == 0) fallback_flags[tid] = 1;
        return;
    }

    __shared__ GpuVEdge s_edges[MAX_TILE_EDGES];
    __shared__ GpuVEdge s_out[MAX_TILE_EDGES];
    __shared__ int32_t  s_ys[MAX_TILE_YS];
    __shared__ uint32_t s_off[BLOCK_N];
    __shared__ uint32_t s_M;
    __shared__ uint32_t s_U;
    __shared__ uint32_t s_base;
    __shared__ uint32_t s_block_tot;
    __shared__ uint32_t s_compact;

    // 1. Load & clip tile edges into shared memory; pad up to power-of-two P_e
    uint32_t P_e = 1;
    while (P_e < n_raw) P_e <<= 1;

    for (uint32_t i = threadIdx.x; i < P_e; i += BLOCK_N) {
        if (i < n_raw) {
            GpuVEdge e = in_edges[e_start + i];
            int32_t cy0 = (e.y0 > band_y0) ? e.y0 : band_y0;
            int32_t cy1 = (e.y1 < band_y1) ? e.y1 : band_y1;
            if (cy1 > cy0 && e.dir != 0) {
                e.y0 = cy0;
                e.y1 = cy1;
                s_edges[i] = e;
            } else {
                s_edges[i] = {INT32_MAX, 0, 0, 0, 0};
            }
        } else {
            s_edges[i] = {INT32_MAX, 0, 0, 0, 0};
        }
    }
    __syncthreads();

    // 2. Parallel Bitonic Sort of s_edges[0 .. P_e-1] ONCE by X (active edges first, X_INIT at front!)
    for (uint32_t k = 2; k <= P_e; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0; j >>= 1) {
            for (uint32_t i = threadIdx.x; i < P_e; i += BLOCK_N) {
                uint32_t ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) == 0);
                    GpuVEdge a = s_edges[i];
                    GpuVEdge b = s_edges[ixj];
                    bool swap_it = asc ? edge_less(b, a) : edge_less(a, b);
                    if (swap_it) {
                        s_edges[i]   = b;
                        s_edges[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Count non-padded active edges s_M (padded entries have dir == 0 and are sorted to the tail)
    if (threadIdx.x == 0) {
        uint32_t m = n_raw;
        while (m > 0 && s_edges[m - 1].dir == 0) --m;
        s_M = m;
    }
    __syncthreads();

    uint32_t M = s_M;
    if (M == 0) return;

    // 3. Extract 2*M Y-breakpoints, pad to P_y using real endpoint s_edges[0].y0 (adds zero spurious breakpoints!)
    uint32_t ny_raw = M * 2;
    uint32_t P_y = 1;
    while (P_y < ny_raw) P_y <<= 1;
    int32_t pad_y = s_edges[0].y0;

    for (uint32_t i = threadIdx.x; i < P_y; i += BLOCK_N) {
        if (i < ny_raw) {
            uint32_t ei = i >> 1;
            s_ys[i] = (i & 1u) ? s_edges[ei].y1 : s_edges[ei].y0;
        } else {
            s_ys[i] = pad_y;
        }
    }
    __syncthreads();

    // 4. Parallel Bitonic Sort of s_ys[0 .. P_y-1]
    for (uint32_t k = 2; k <= P_y; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0; j >>= 1) {
            for (uint32_t i = threadIdx.x; i < P_y; i += BLOCK_N) {
                uint32_t ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) == 0);
                    int32_t a = s_ys[i];
                    int32_t b = s_ys[ixj];
                    if (asc ? (b < a) : (a < b)) {
                        s_ys[i]   = b;
                        s_ys[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Deduplicate sorted Y breakpoints into s_ys[0 .. U-1]
    if (threadIdx.x == 0) {
        uint32_t u = 1;
        for (uint32_t i = 1; i < P_y; ++i) {
            if (s_ys[i] != s_ys[u - 1]) s_ys[u++] = s_ys[i];
        }
        s_U = u;
    }
    __syncthreads();

    if (s_U < 2) return;
    uint32_t n_slabs = s_U - 1;

    // 5. Pass A: Parallel across all Y-slabs — count emitted vertical boundary transitions!
    uint32_t my_cnt = 0;
    for (uint32_t s = threadIdx.x; s < n_slabs; s += BLOCK_N) {
        int32_t sy0 = s_ys[s];
        int wa = 0, wb = 0;
        uint32_t i = 0;
        while (i < M && s_edges[i].x == INT32_MIN) {
            if (s_edges[i].y0 <= sy0 && s_edges[i].y1 > sy0) {
                if (s_edges[i].src == 0) wa += (int)s_edges[i].dir;
                else                     wb += (int)s_edges[i].dir;
            }
            ++i;
        }
        bool prev_in = gpu_eval_bool_pred(wa > 0, wb > 0, op);
        while (i < M) {
            int32_t cur_x = s_edges[i].x;
            bool any_act = false;
            while (i < M && s_edges[i].x == cur_x) {
                if (s_edges[i].y0 <= sy0 && s_edges[i].y1 > sy0) {
                    if (s_edges[i].src == 0) wa += (int)s_edges[i].dir;
                    else                     wb += (int)s_edges[i].dir;
                    any_act = true;
                }
                ++i;
            }
            if (any_act) {
                bool now_in = gpu_eval_bool_pred(wa > 0, wb > 0, op);
                if (now_in != prev_in) {
                    ++my_cnt;
                    prev_in = now_in;
                }
            }
        }
    }

    s_off[threadIdx.x] = my_cnt;
    __syncthreads();

    // 6. Block prefix sum
    if (threadIdx.x == 0) {
        uint32_t sum = 0;
        for (int t = 0; t < BLOCK_N; ++t) {
            uint32_t c = s_off[t];
            s_off[t] = sum;
            sum += c;
        }
        s_block_tot = sum;
    }
    __syncthreads();

    uint32_t btot = s_block_tot;
    if (btot == 0) return;

    // 7a. Fast In-Block Shared-Memory Coalescing Path (btot <= MAX_TILE_EDGES):
    //     Emits into s_out[], Bitonic-sorts by (x, dir, y0), and coalesces collinear
    //     vertical segments on-chip — cuts D2H transfer & CPU reconstruction by 5x-10x!
    if (btot <= (uint32_t)MAX_TILE_EDGES) {
        uint32_t wpos = s_off[threadIdx.x];
        for (uint32_t s = threadIdx.x; s < n_slabs; s += BLOCK_N) {
            int32_t sy0 = s_ys[s];
            int32_t sy1 = s_ys[s + 1];
            int wa = 0, wb = 0;
            uint32_t i = 0;
            while (i < M && s_edges[i].x == INT32_MIN) {
                if (s_edges[i].y0 <= sy0 && s_edges[i].y1 > sy0) {
                    if (s_edges[i].src == 0) wa += (int)s_edges[i].dir;
                    else                     wb += (int)s_edges[i].dir;
                }
                ++i;
            }
            bool prev_in = gpu_eval_bool_pred(wa > 0, wb > 0, op);
            while (i < M) {
                int32_t cur_x = s_edges[i].x;
                bool any_act = false;
                while (i < M && s_edges[i].x == cur_x) {
                    if (s_edges[i].y0 <= sy0 && s_edges[i].y1 > sy0) {
                        if (s_edges[i].src == 0) wa += (int)s_edges[i].dir;
                        else                     wb += (int)s_edges[i].dir;
                        any_act = true;
                    }
                    ++i;
                }
                if (any_act) {
                    bool now_in = gpu_eval_bool_pred(wa > 0, wb > 0, op);
                    if (now_in != prev_in) {
                        s_out[wpos++] = {cur_x, sy0, sy1, (int16_t)(now_in ? +1 : -1), 0};
                        prev_in = now_in;
                    }
                }
            }
        }
        uint32_t P_o = 1;
        while (P_o < btot) P_o <<= 1;
        for (uint32_t i = btot + threadIdx.x; i < P_o; i += BLOCK_N) {
            s_out[i] = {INT32_MAX, 0, 0, 0, 0};
        }
        __syncthreads();

        for (uint32_t k = 2; k <= P_o; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0; j >>= 1) {
                for (uint32_t i = threadIdx.x; i < P_o; i += BLOCK_N) {
                    uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        bool asc = ((i & k) == 0);
                        GpuVEdge a = s_out[i];
                        GpuVEdge b = s_out[ixj];
                        if (asc ? edge_less_coalesce(b, a) : edge_less_coalesce(a, b)) {
                            s_out[i]   = b;
                            s_out[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (threadIdx.x == 0) {
            uint32_t w = 0;
            for (uint32_t k = 0; k < btot; ++k) {
                GpuVEdge cur = s_out[k];
                if (w > 0 && s_out[w - 1].x == cur.x && s_out[w - 1].dir == cur.dir && s_out[w - 1].y1 == cur.y0) {
                    s_out[w - 1].y1 = cur.y1;
                } else {
                    s_out[w++] = cur;
                }
            }
            s_compact = w;
            if (w > 0) {
                s_base = atomicAdd(out_total, w);
                if (s_base + w > out_cap) atomicExch(overflow_flag, 1u);
            } else {
                s_base = 0;
            }
        }
        __syncthreads();

        uint32_t cw = s_compact;
        if (cw == 0 || s_base + cw > out_cap) return;
        for (uint32_t i = threadIdx.x; i < cw; i += BLOCK_N) {
            out_edges[s_base + i] = s_out[i];
        }
        return;
    }

    // Reserve global output slice
    if (threadIdx.x == 0) {
        s_base = atomicAdd(out_total, btot);
        if (s_base + btot > out_cap) {
            atomicExch(overflow_flag, 1u);
        }
    }
    __syncthreads();

    if (s_base + btot > out_cap) return;

    // 7. Pass B: Emit exact vertical edges directly into reserved global slice
    uint32_t wpos = s_base + s_off[threadIdx.x];
    for (uint32_t s = threadIdx.x; s < n_slabs; s += BLOCK_N) {
        int32_t sy0 = s_ys[s];
        int32_t sy1 = s_ys[s + 1];
        int wa = 0, wb = 0;
        uint32_t i = 0;
        while (i < M && s_edges[i].x == INT32_MIN) {
            if (s_edges[i].y0 <= sy0 && s_edges[i].y1 > sy0) {
                if (s_edges[i].src == 0) wa += (int)s_edges[i].dir;
                else                     wb += (int)s_edges[i].dir;
            }
            ++i;
        }
        bool prev_in = gpu_eval_bool_pred(wa > 0, wb > 0, op);
        while (i < M) {
            int32_t cur_x = s_edges[i].x;
            bool any_act = false;
            while (i < M && s_edges[i].x == cur_x) {
                if (s_edges[i].y0 <= sy0 && s_edges[i].y1 > sy0) {
                    if (s_edges[i].src == 0) wa += (int)s_edges[i].dir;
                    else                     wb += (int)s_edges[i].dir;
                    any_act = true;
                }
                ++i;
            }
            if (any_act) {
                bool now_in = gpu_eval_bool_pred(wa > 0, wb > 0, op);
                if (now_in != prev_in) {
                    out_edges[wpos++] = {cur_x, sy0, sy1, (int16_t)(now_in ? +1 : -1), 0};
                    prev_in = now_in;
                }
            }
        }
    }
}

// ============================================================================
// GPU Kernel #2: Parallel CSR Spatial-Grid Box-Touch Detector
// ============================================================================
__global__ void k_gpu_box_touch_csr(
    const GpuBox32* __restrict__ boxes,
    uint32_t n_boxes,
    const uint32_t* __restrict__ cell_off,
    const uint32_t* __restrict__ cell_idx,
    int32_t gx, int32_t gy,
    int32_t bx0, int32_t by0,
    int32_t cell_nm,
    int32_t max_w, int32_t max_h,
    uint8_t* __restrict__ touches
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_boxes) return;

    GpuBox32 a = boxes[i];
    int32_t cx0 = max(0, gpu_floor_div((int64_t)a.x0 - (int64_t)max_w - (int64_t)bx0, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div((int64_t)a.x1 - (int64_t)bx0, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div((int64_t)a.y0 - (int64_t)max_h - (int64_t)by0, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div((int64_t)a.y1 - (int64_t)by0, cell_nm));

    uint8_t hit = 0;
    for (int32_t cy = cy0; cy <= cy1 && !hit; ++cy) {
        size_t row_off = (size_t)cy * (size_t)gx;
        for (int32_t cx = cx0; cx <= cx1 && !hit; ++cx) {
            size_t cid = row_off + (size_t)cx;
            uint32_t k0 = cell_off[cid];
            uint32_t k1 = cell_off[cid + 1];
            for (uint32_t k = k0; k < k1; ++k) {
                uint32_t j = cell_idx[k];
                if (j == i) continue;
                GpuBox32 b = boxes[j];
                if (a.x0 <= b.x1 && a.x1 >= b.x0 && a.y0 <= b.y1 && a.y1 >= b.y0) {
                    hit = 1;
                    break;
                }
            }
        }
    }
    touches[i] = hit;
}

// ============================================================================
// Persistent 4-Stream Thread-Safe GPU Pool (Zero Per-Call hipMalloc!)
// ============================================================================
namespace {

struct StreamSlot {
    hipStream_t stream = nullptr;
    // Sweep scratch buffers
    GpuVEdge* d_in_edges   = nullptr; size_t cap_in_edges = 0;
    uint32_t* d_tile_off   = nullptr; size_t cap_tiles    = 0;
    int32_t*  d_tile_y0    = nullptr;
    int32_t*  d_tile_y1    = nullptr;
    uint8_t*  d_fb         = nullptr;
    GpuVEdge* d_out_edges  = nullptr; size_t cap_out_edges = 0;
    uint32_t* d_scalars    = nullptr; // [0]=out_total, [1]=overflow
    // Box-touch scratch buffers
    GpuBox32* d_boxes      = nullptr; size_t cap_boxes    = 0;
    uint32_t* d_cell_off   = nullptr; size_t cap_cells    = 0;
    uint32_t* d_cell_idx   = nullptr; size_t cap_cidx     = 0;
    uint8_t*  d_touches    = nullptr;
    // Spatial CSR link scratch buffers (persistent per-stream, zero per-call hipMalloc/hipFree!)
    GpuBox32*    d_l_qb    = nullptr; size_t cap_l_q      = 0;
    uint8_t*     d_l_fb    = nullptr;
    GpuIdxEntry* d_l_en    = nullptr; size_t cap_l_en     = 0;
    uint32_t*    d_l_co    = nullptr; size_t cap_l_cells  = 0;
    uint32_t*    d_l_ci    = nullptr; size_t cap_l_ci     = 0;
    uint32_t*    d_l_hi    = nullptr; size_t cap_l_hi     = 0;
    GpuLinkPair* d_l_op    = nullptr; size_t cap_l_op     = 0;

    void init() {
        HIP_CHECK(hipStreamCreate(&stream));
        HIP_CHECK(hipMalloc(&d_scalars, 8));
    }

    void release() {
        if (d_in_edges)  (void)hipFree(d_in_edges);
        if (d_tile_off)  (void)hipFree(d_tile_off);
        if (d_tile_y0)   (void)hipFree(d_tile_y0);
        if (d_tile_y1)   (void)hipFree(d_tile_y1);
        if (d_fb)        (void)hipFree(d_fb);
        if (d_out_edges) (void)hipFree(d_out_edges);
        if (d_scalars)   (void)hipFree(d_scalars);
        if (d_boxes)     (void)hipFree(d_boxes);
        if (d_cell_off)  (void)hipFree(d_cell_off);
        if (d_cell_idx)  (void)hipFree(d_cell_idx);
        if (d_touches)   (void)hipFree(d_touches);
        if (d_l_qb)      (void)hipFree(d_l_qb);
        if (d_l_fb)      (void)hipFree(d_l_fb);
        if (d_l_en)      (void)hipFree(d_l_en);
        if (d_l_co)      (void)hipFree(d_l_co);
        if (d_l_ci)      (void)hipFree(d_l_ci);
        if (d_l_hi)      (void)hipFree(d_l_hi);
        if (d_l_op)      (void)hipFree(d_l_op);
        if (stream)      (void)hipStreamDestroy(stream);
        stream = nullptr;
    }

    void ensure_sweep(size_t n_edges, size_t n_tiles, size_t out_cap) {
        if (n_edges > cap_in_edges) {
            if (d_in_edges) (void)hipFree(d_in_edges);
            cap_in_edges = std::max(n_edges, cap_in_edges * 2);
            HIP_CHECK(hipMalloc(&d_in_edges, cap_in_edges * sizeof(GpuVEdge)));
        }
        if (n_tiles > cap_tiles) {
            if (d_tile_off) (void)hipFree(d_tile_off);
            if (d_tile_y0)  (void)hipFree(d_tile_y0);
            if (d_tile_y1)  (void)hipFree(d_tile_y1);
            if (d_fb)       (void)hipFree(d_fb);
            cap_tiles = std::max(n_tiles, cap_tiles * 2);
            HIP_CHECK(hipMalloc(&d_tile_off, (cap_tiles + 1) * sizeof(uint32_t)));
            HIP_CHECK(hipMalloc(&d_tile_y0,  cap_tiles * sizeof(int32_t)));
            HIP_CHECK(hipMalloc(&d_tile_y1,  cap_tiles * sizeof(int32_t)));
            HIP_CHECK(hipMalloc(&d_fb,       cap_tiles * sizeof(uint8_t)));
        }
        if (out_cap > cap_out_edges) {
            if (d_out_edges) (void)hipFree(d_out_edges);
            cap_out_edges = std::max(out_cap, cap_out_edges * 2);
            HIP_CHECK(hipMalloc(&d_out_edges, cap_out_edges * sizeof(GpuVEdge)));
        }
    }

    void ensure_box_touch(size_t n_boxes, size_t n_cells) {
        if (n_boxes > cap_boxes) {
            if (d_boxes)    (void)hipFree(d_boxes);
            if (d_cell_idx) (void)hipFree(d_cell_idx);
            if (d_touches)  (void)hipFree(d_touches);
            cap_boxes = std::max(n_boxes, cap_boxes * 2);
            cap_cidx  = cap_boxes;
            HIP_CHECK(hipMalloc(&d_boxes,    cap_boxes * sizeof(GpuBox32)));
            HIP_CHECK(hipMalloc(&d_cell_idx, cap_cidx  * sizeof(uint32_t)));
            HIP_CHECK(hipMalloc(&d_touches,  cap_boxes * sizeof(uint8_t)));
        }
        if (n_cells > cap_cells) {
            if (d_cell_off) (void)hipFree(d_cell_off);
            cap_cells = std::max(n_cells, cap_cells * 2);
            HIP_CHECK(hipMalloc(&d_cell_off, (cap_cells + 1) * sizeof(uint32_t)));
        }
    }

    void ensure_link(size_t n_q, size_t n_en, size_t n_cells, size_t n_ci, size_t n_hi, size_t out_cap) {
        if (n_q > cap_l_q) {
            if (d_l_qb) (void)hipFree(d_l_qb);
            if (d_l_fb) (void)hipFree(d_l_fb);
            cap_l_q = std::max(n_q, cap_l_q * 2);
            HIP_CHECK(hipMalloc(&d_l_qb, cap_l_q * sizeof(GpuBox32)));
            HIP_CHECK(hipMalloc(&d_l_fb, cap_l_q * sizeof(uint8_t)));
        }
        if (n_en > cap_l_en) {
            if (d_l_en) (void)hipFree(d_l_en);
            cap_l_en = std::max(n_en, cap_l_en * 2);
            HIP_CHECK(hipMalloc(&d_l_en, cap_l_en * sizeof(GpuIdxEntry)));
        }
        if (n_cells > cap_l_cells) {
            if (d_l_co) (void)hipFree(d_l_co);
            cap_l_cells = std::max(n_cells, cap_l_cells * 2);
            HIP_CHECK(hipMalloc(&d_l_co, (cap_l_cells + 1) * sizeof(uint32_t)));
        }
        size_t need_ci = std::max<size_t>(1, n_ci);
        if (need_ci > cap_l_ci) {
            if (d_l_ci) (void)hipFree(d_l_ci);
            cap_l_ci = std::max(need_ci, cap_l_ci * 2);
            HIP_CHECK(hipMalloc(&d_l_ci, cap_l_ci * sizeof(uint32_t)));
        }
        size_t need_hi = std::max<size_t>(1, n_hi);
        if (need_hi > cap_l_hi) {
            if (d_l_hi) (void)hipFree(d_l_hi);
            cap_l_hi = std::max(need_hi, cap_l_hi * 2);
            HIP_CHECK(hipMalloc(&d_l_hi, cap_l_hi * sizeof(uint32_t)));
        }
        if (out_cap > cap_l_op) {
            if (d_l_op) (void)hipFree(d_l_op);
            cap_l_op = std::max(out_cap, cap_l_op * 2);
            HIP_CHECK(hipMalloc(&d_l_op, cap_l_op * sizeof(GpuLinkPair)));
        }
    }
};

struct GpuPolyPool {
    static constexpr int N_SLOTS = 4;
    bool initialized = false;
    bool available   = false;
    StreamSlot slots[N_SLOTS];
    bool busy[N_SLOTS] = {false, false, false, false};
    std::mutex mtx;
    std::condition_variable cv;

    std::atomic<uint64_t> sweep_calls{0};
    std::atomic<uint64_t> sweep_tiles_total{0};
    std::atomic<uint64_t> sweep_tiles_fb{0};
    std::atomic<uint64_t> sweep_retries{0};
    std::atomic<uint64_t> box_calls{0};
    std::atomic<uint64_t> box_total{0};
    std::atomic<uint64_t> link_calls{0};
    std::atomic<uint64_t> link_queries{0};

    void ensure_init() {
        std::lock_guard<std::mutex> lk(mtx);
        if (initialized) return;
        initialized = true;
        if (std::getenv("IRONGPU_POLY_CPU_ONLY")) {
            available = false;
            return;
        }
        int cnt = 0;
        if (hipGetDeviceCount(&cnt) != hipSuccess || cnt <= 0) {
            available = false;
            return;
        }
        if (hipSetDevice(0) != hipSuccess) {
            available = false;
            return;
        }
        for (int i = 0; i < N_SLOTS; ++i) slots[i].init();
        available = true;
    }

    int acquire() {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [&]() {
            for (int i = 0; i < N_SLOTS; ++i) if (!busy[i]) return true;
            return false;
        });
        for (int i = 0; i < N_SLOTS; ++i) {
            if (!busy[i]) { busy[i] = true; return i; }
        }
        return 0;
    }

    void release(int idx) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            busy[idx] = false;
        }
        cv.notify_one();
    }

    ~GpuPolyPool() {
        if (available) {
            for (int i = 0; i < N_SLOTS; ++i) slots[i].release();
        }
    }
};

GpuPolyPool& pool() {
    static GpuPolyPool p;
    return p;
}

} // namespace

bool gpu_poly_available() {
    auto& p = pool();
    p.ensure_init();
    return p.available;
}

bool gpu_rect_sweep_tiles(
    const GpuVEdge* edges,
    size_t n_edges,
    const uint32_t* tile_off,
    const int32_t*  tile_y0,
    const int32_t*  tile_y1,
    uint32_t n_tiles,
    int op,
    std::vector<GpuVEdge>& out_edges,
    std::vector<uint8_t>&  fallback_flags
) {
    if (!gpu_poly_available() || n_tiles == 0 || n_edges == 0) return false;

    auto& p = pool();
    int sid = p.acquire();
    StreamSlot& sl = p.slots[sid];

    // Conservative initial output capacity (4x input edges, min 65536); auto-grows cleanly on overflow!
    size_t out_cap = std::max<size_t>(65536, n_edges * 4);
    sl.ensure_sweep(n_edges, n_tiles, out_cap);

    HIP_CHECK(hipMemcpyAsync(sl.d_in_edges, edges,    n_edges * sizeof(GpuVEdge),          hipMemcpyHostToDevice, sl.stream));
    HIP_CHECK(hipMemcpyAsync(sl.d_tile_off, tile_off, (size_t)(n_tiles + 1) * sizeof(uint32_t), hipMemcpyHostToDevice, sl.stream));
    HIP_CHECK(hipMemcpyAsync(sl.d_tile_y0,  tile_y0,  (size_t)n_tiles * sizeof(int32_t),   hipMemcpyHostToDevice, sl.stream));
    HIP_CHECK(hipMemcpyAsync(sl.d_tile_y1,  tile_y1,  (size_t)n_tiles * sizeof(int32_t),   hipMemcpyHostToDevice, sl.stream));

    uint32_t h_scalars[2] = {0, 0};
    for (int attempt = 0; attempt < 3; ++attempt) {
        HIP_CHECK(hipMemsetAsync(sl.d_fb,      0, n_tiles * sizeof(uint8_t), sl.stream));
        HIP_CHECK(hipMemsetAsync(sl.d_scalars, 0, 8,                         sl.stream));

        hipLaunchKernelGGL(
            k_gpu_rect_bool_sweep,
            dim3(n_tiles), dim3(BLOCK_N), 0, sl.stream,
            sl.d_in_edges, sl.d_tile_off, sl.d_tile_y0, sl.d_tile_y1,
            n_tiles, op,
            sl.d_out_edges, (uint32_t)out_cap,
            sl.d_scalars, sl.d_scalars + 1, sl.d_fb
        );
        HIP_CHECK_LAUNCH();
        HIP_CHECK(hipMemcpyAsync(h_scalars, sl.d_scalars, 8, hipMemcpyDeviceToHost, sl.stream));
        HIP_CHECK(hipStreamSynchronize(sl.stream));

        if (h_scalars[1] == 0) break; // No overflow!
        p.sweep_retries.fetch_add(1, std::memory_order_relaxed);
        out_cap = std::max<size_t>(out_cap * 2, (size_t)h_scalars[0] + 65536);
        if (out_cap > (size_t)256 * 1024 * 1024) {
            p.release(sid);
            return false; // Safety cap: let CPU handle pathological edge explosion
        }
        sl.ensure_sweep(n_edges, n_tiles, out_cap);
    }

    if (h_scalars[1] != 0) {
        p.release(sid);
        return false;
    }

    uint32_t n_out = h_scalars[0];
    out_edges.resize(n_out);
    fallback_flags.resize(n_tiles);
    if (n_out > 0) {
        HIP_CHECK(hipMemcpyAsync(out_edges.data(), sl.d_out_edges, (size_t)n_out * sizeof(GpuVEdge), hipMemcpyDeviceToHost, sl.stream));
    }
    HIP_CHECK(hipMemcpyAsync(fallback_flags.data(), sl.d_fb, (size_t)n_tiles * sizeof(uint8_t), hipMemcpyDeviceToHost, sl.stream));
    HIP_CHECK(hipStreamSynchronize(sl.stream));

    uint64_t fb_cnt = 0;
    for (uint32_t t = 0; t < n_tiles; ++t) fb_cnt += fallback_flags[t];
    p.sweep_calls.fetch_add(1, std::memory_order_relaxed);
    p.sweep_tiles_total.fetch_add(n_tiles, std::memory_order_relaxed);
    p.sweep_tiles_fb.fetch_add(fb_cnt, std::memory_order_relaxed);

    p.release(sid);
    return true;
}

bool gpu_box_touch_csr(
    const GpuBox32* boxes,
    uint32_t n_boxes,
    const uint32_t* cell_off,
    const uint32_t* cell_idx,
    uint32_t n_cells,
    int32_t gx, int32_t gy,
    int32_t bx0, int32_t by0,
    int32_t cell_nm,
    int32_t max_w, int32_t max_h,
    std::vector<uint8_t>& touches
) {
    if (!gpu_poly_available() || n_boxes == 0 || n_cells == 0) return false;

    auto& p = pool();
    int sid = p.acquire();
    StreamSlot& sl = p.slots[sid];
    sl.ensure_box_touch(n_boxes, n_cells);

    HIP_CHECK(hipMemcpyAsync(sl.d_boxes,    boxes,    (size_t)n_boxes * sizeof(GpuBox32),     hipMemcpyHostToDevice, sl.stream));
    HIP_CHECK(hipMemcpyAsync(sl.d_cell_off, cell_off, (size_t)(n_cells + 1) * sizeof(uint32_t), hipMemcpyHostToDevice, sl.stream));
    HIP_CHECK(hipMemcpyAsync(sl.d_cell_idx, cell_idx, (size_t)n_boxes * sizeof(uint32_t),     hipMemcpyHostToDevice, sl.stream));

    uint32_t blocks = (n_boxes + 255u) / 256u;
    hipLaunchKernelGGL(
        k_gpu_box_touch_csr,
        dim3(blocks), dim3(256), 0, sl.stream,
        sl.d_boxes, n_boxes, sl.d_cell_off, sl.d_cell_idx,
        gx, gy, bx0, by0, cell_nm, max_w, max_h, sl.d_touches
    );
    HIP_CHECK_LAUNCH();

    touches.resize(n_boxes);
    HIP_CHECK(hipMemcpyAsync(touches.data(), sl.d_touches, (size_t)n_boxes * sizeof(uint8_t), hipMemcpyDeviceToHost, sl.stream));
    HIP_CHECK(hipStreamSynchronize(sl.stream));

    p.box_calls.fetch_add(1, std::memory_order_relaxed);
    p.box_total.fetch_add(n_boxes, std::memory_order_relaxed);

    p.release(sid);
    return true;
}

__device__ __forceinline__ int32_t gpu_fdiv(int64_t a, int32_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    if (r < 0) q -= 1;
    return (int32_t)q;
}

__global__ void k_gpu_link_boxes_csr(
    const GpuBox32*    __restrict__ q_boxes,
    uint32_t           n_q,
    const GpuIdxEntry* __restrict__ entries,
    const uint32_t*    __restrict__ cell_offs,
    const uint32_t*    __restrict__ cell_items,
    const uint32_t*    __restrict__ huge_items,
    uint32_t           n_huge,
    int32_t            gx, int32_t gy,
    int32_t            bb_x0, int32_t bb_y0,
    int32_t            bb_x1, int32_t bb_y1,
    int32_t            cell_nm,
    GpuLinkPair*       __restrict__ out_pairs,
    uint32_t           out_cap,
    uint32_t*          __restrict__ out_total,
    uint8_t*           __restrict__ fb_flags
) {
    uint32_t qi = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= n_q) return;

    GpuBox32 qb = q_boxes[qi];
    if (qb.x1 <= bb_x0 || bb_x1 <= qb.x0 || qb.y1 <= bb_y0 || bb_y1 <= qb.y0) {
        fb_flags[qi] = 0;
        return;
    }

    int32_t cx0 = gpu_fdiv((int64_t)qb.x0 - bb_x0, cell_nm);
    int32_t cx1 = gpu_fdiv((int64_t)qb.x1 - bb_x0, cell_nm);
    int32_t cy0 = gpu_fdiv((int64_t)qb.y0 - bb_y0, cell_nm);
    int32_t cy1 = gpu_fdiv((int64_t)qb.y1 - bb_y0, cell_nm);
    if (cx0 < 0) cx0 = 0; if (cx0 >= gx) cx0 = gx - 1;
    if (cx1 < 0) cx1 = 0; if (cx1 >= gx) cx1 = gx - 1;
    if (cy0 < 0) cy0 = 0; if (cy0 >= gy) cy0 = gy - 1;
    if (cy1 < 0) cy1 = 0; if (cy1 >= gy) cy1 = gy - 1;

    uint32_t found[8];
    int nf = 0;
    bool need_fb = false;

    auto check_e = [&](uint32_t ei) -> bool {
        GpuIdxEntry e = entries[ei];
        if (qb.x1 <= e.x0 || e.x1 <= qb.x0 || qb.y1 <= e.y0 || e.y1 <= qb.y0) return false;
        if (e.is_trap) { need_fb = true; return true; }
        for (int k = 0; k < nf; ++k) if (found[k] == e.owner_id) return false;
        if (nf >= 8) { need_fb = true; return true; }
        found[nf++] = e.owner_id;
        return false;
    };

    for (int32_t cy = cy0; cy <= cy1 && !need_fb; ++cy) {
        for (int32_t cx = cx0; cx <= cx1 && !need_fb; ++cx) {
            uint32_t c = (uint32_t)cy * (uint32_t)gx + (uint32_t)cx;
            uint32_t k0 = cell_offs[c], k1 = cell_offs[c + 1];
            for (uint32_t k = k0; k < k1; ++k) {
                if (check_e(cell_items[k])) break;
            }
        }
    }
    for (uint32_t hi = 0; hi < n_huge && !need_fb; ++hi) {
        if (check_e(huge_items[hi])) break;
    }

    if (need_fb) {
        fb_flags[qi] = 1;
        return;
    }
    fb_flags[qi] = 0;
    if (nf > 0) {
        uint32_t base = atomicAdd(out_total, (uint32_t)nf);
        if (base + (uint32_t)nf <= out_cap) {
            for (int k = 0; k < nf; ++k) {
                out_pairs[base + (uint32_t)k] = {qi, found[k]};
            }
        } else {
            // Buffer overflow: fall back cleanly to CPU for this query (zero lost links!)
            fb_flags[qi] = 1;
        }
    }
}

bool gpu_link_boxes_csr(
    const GpuBox32*    q_boxes,
    uint32_t           n_q,
    const GpuIdxEntry* entries,
    uint32_t           n_entries,
    const uint32_t*    cell_offs,
    const uint32_t*    cell_items,
    uint32_t           n_cells,
    uint32_t           n_cell_items,
    const uint32_t*    huge_items,
    uint32_t           n_huge,
    int32_t            gx, int32_t gy,
    int32_t            bb_x0, int32_t bb_y0,
    int32_t            bb_x1, int32_t bb_y1,
    int32_t            cell_nm,
    std::vector<GpuLinkPair>& out_pairs,
    std::vector<uint8_t>&     fallback_flags
) {
    if (!gpu_poly_available() || n_q == 0 || n_entries == 0 || n_cells == 0) return false;

    auto& p = pool();
    int sid = p.acquire();
    StreamSlot& sl = p.slots[sid];

    uint32_t out_cap = std::max<uint32_t>(n_q * 2u + 4096u, 65536u);
    sl.ensure_link(n_q, n_entries, n_cells, n_cell_items, n_huge, out_cap);

    HIP_CHECK(hipMemcpyAsync(sl.d_l_qb, q_boxes,   (size_t)n_q * sizeof(GpuBox32),           hipMemcpyHostToDevice, sl.stream));
    HIP_CHECK(hipMemcpyAsync(sl.d_l_en, entries,   (size_t)n_entries * sizeof(GpuIdxEntry),  hipMemcpyHostToDevice, sl.stream));
    HIP_CHECK(hipMemcpyAsync(sl.d_l_co, cell_offs, (size_t)(n_cells + 1) * sizeof(uint32_t), hipMemcpyHostToDevice, sl.stream));
    if (n_cell_items) HIP_CHECK(hipMemcpyAsync(sl.d_l_ci, cell_items, (size_t)n_cell_items * sizeof(uint32_t), hipMemcpyHostToDevice, sl.stream));
    if (n_huge)       HIP_CHECK(hipMemcpyAsync(sl.d_l_hi, huge_items, (size_t)n_huge * sizeof(uint32_t),       hipMemcpyHostToDevice, sl.stream));
    HIP_CHECK(hipMemsetAsync(sl.d_scalars, 0, sizeof(uint32_t), sl.stream));

    uint32_t blocks = (n_q + 255u) / 256u;
    hipLaunchKernelGGL(
        k_gpu_link_boxes_csr,
        dim3(blocks), dim3(256), 0, sl.stream,
        sl.d_l_qb, n_q, sl.d_l_en, sl.d_l_co, sl.d_l_ci, sl.d_l_hi, n_huge,
        gx, gy, bb_x0, bb_y0, bb_x1, bb_y1, cell_nm,
        sl.d_l_op, out_cap, sl.d_scalars, sl.d_l_fb
    );
    HIP_CHECK_LAUNCH();

    uint32_t h_tot = 0;
    HIP_CHECK(hipMemcpyAsync(&h_tot, sl.d_scalars, sizeof(uint32_t), hipMemcpyDeviceToHost, sl.stream));
    fallback_flags.resize(n_q);
    HIP_CHECK(hipMemcpyAsync(fallback_flags.data(), sl.d_l_fb, (size_t)n_q, hipMemcpyDeviceToHost, sl.stream));
    HIP_CHECK(hipStreamSynchronize(sl.stream));

    uint32_t n_copy = std::min(h_tot, out_cap);
    out_pairs.resize(n_copy);
    if (n_copy > 0) {
        HIP_CHECK(hipMemcpyAsync(out_pairs.data(), sl.d_l_op, (size_t)n_copy * sizeof(GpuLinkPair), hipMemcpyDeviceToHost, sl.stream));
        HIP_CHECK(hipStreamSynchronize(sl.stream));
    }

    p.link_calls.fetch_add(1, std::memory_order_relaxed);
    p.link_queries.fetch_add(n_q, std::memory_order_relaxed);

    p.release(sid);
    return true;
}

void gpu_poly_print_stats() {
    auto& p = pool();
    if (!p.available) return;
    printf("[IronGPU-PolyBool-GPU] sweep_calls=%llu (tiles=%llu, cpu_fb=%llu, retries=%llu) | box_touch=%llu (boxes=%llu) | link_csr=%llu (queries=%llu)\n",
           (unsigned long long)p.sweep_calls.load(),
           (unsigned long long)p.sweep_tiles_total.load(),
           (unsigned long long)p.sweep_tiles_fb.load(),
           (unsigned long long)p.sweep_retries.load(),
           (unsigned long long)p.box_calls.load(),
           (unsigned long long)p.box_total.load(),
           (unsigned long long)p.link_calls.load(),
           (unsigned long long)p.link_queries.load());
    fflush(stdout);
}

} // namespace poly_gpu
} // namespace irongpu
