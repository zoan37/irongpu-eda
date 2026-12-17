// ============================================================================
// IronGPU-EDA v1.4 — Dual-Backend (AMD HIP + NVIDIA CUDA) GPU Orthogonal
//                    Polygon Boolean & Spatial Box-Touch Accelerator API
//
// When compiled with -DIRONGPU_POLY_GPU=1 and linked with
// signoff/irongpu_poly_bool_gpu.hip, rect_bool_parallel() and
// merge_boxes_fast() automatically offload massive tiled rectilinear sweeps
// and spatial box-touch queries to the GPU across 4 concurrent streams!
//
// When compiled without -DIRONGPU_POLY_GPU=1 (e.g. pure-CPU CI builds),
// all hooks resolve cleanly to compile-time no-ops with zero GPU dependency.
// ============================================================================
#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

namespace irongpu {
namespace poly_gpu {

struct alignas(16) GpuVEdge {
    int32_t  x;
    int32_t  y0;
    int32_t  y1;
    int16_t  dir;
    uint16_t src;
};
static_assert(sizeof(GpuVEdge) == 16, "GpuVEdge must be 16 bytes for coalesced GPU loads");

struct alignas(16) GpuBox32 {
    int32_t x0, y0, x1, y1;
};
static_assert(sizeof(GpuBox32) == 16, "GpuBox32 must be 16 bytes for coalesced GPU loads");

#if defined(IRONGPU_POLY_GPU) && IRONGPU_POLY_GPU

// Returns true if a CUDA/HIP GPU is available and GPU polygon booleans are enabled
// (set IRONGPU_POLY_CPU_ONLY=1 to force CPU reference path for parity testing!).
bool gpu_poly_available();

// Massively parallel GPU tiled orthogonal boolean sweep (OR=0, AND=1, SUB=2, XOR=3).
// Runs 1 GPU thread-block (128 threads) per tile across all n_tiles concurrently:
//   - Tiles with <= 1024 edges are swept 100% on GPU (bit-exact 32-bit integer DBU).
//   - Any tile with > 1024 edges sets fallback_flags[tid] = 1 for exact CPU sweep.
//   - Thread-safe across concurrent std::async callers via persistent 4-stream pool.
// Returns true on success (output written into out_edges; fallback_flags marks any CPU tiles).
bool gpu_rect_sweep_tiles(
    const GpuVEdge* edges,
    size_t n_edges,
    const uint32_t* tile_off,   // length n_tiles + 1
    const int32_t*  tile_y0,    // length n_tiles
    const int32_t*  tile_y1,    // length n_tiles
    uint32_t n_tiles,
    int op,                     // 0=OR, 1=AND, 2=SUB, 3=XOR
    std::vector<GpuVEdge>& out_edges,
    std::vector<uint8_t>&  fallback_flags
);

// Massively parallel GPU CSR spatial-grid box-touch detector for merge_boxes_fast().
// Sets touches[i] = 1 iff box i touches or overlaps any other box j != i.
bool gpu_box_touch_csr(
    const GpuBox32* boxes,
    uint32_t n_boxes,
    const uint32_t* cell_off,   // length n_cells + 1
    const uint32_t* cell_idx,   // length n_boxes
    uint32_t n_cells,
    int32_t gx, int32_t gy,
    int32_t bx0, int32_t by0,
    int32_t cell_nm,
    int32_t max_w, int32_t max_h,
    std::vector<uint8_t>& touches
);

// Print cumulative GPU boolean kernel statistics when IRONGPU_PROFILE is set.
void gpu_poly_print_stats();

#else

inline bool gpu_poly_available() { return false; }

inline bool gpu_rect_sweep_tiles(
    const GpuVEdge*, size_t, const uint32_t*, const int32_t*, const int32_t*,
    uint32_t, int, std::vector<GpuVEdge>&, std::vector<uint8_t>&
) { return false; }

inline bool gpu_box_touch_csr(
    const GpuBox32*, uint32_t, const uint32_t*, const uint32_t*, uint32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    std::vector<uint8_t>&
) { return false; }

inline void gpu_poly_print_stats() {}

#endif

} // namespace poly_gpu
} // namespace irongpu
