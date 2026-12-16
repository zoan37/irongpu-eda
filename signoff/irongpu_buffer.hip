// =============================================================================
// IronGPU-Buffer: Native AMD ROCm/HIP & NVIDIA CUDA GPU Steiner Buffer Tree
//                 & Long-Wire Repeater Insertion Engine
// =============================================================================
// Replaces OpenROAD's CPU `repair_design` buffering step by building balanced
// O(log_K N) Morton-Z spatially clustered physical Steiner buffer trees +
// linear-delay long-wire repeaters across ALL high-fanout and long-wire nets
// simultaneously on GPU in milliseconds!
//
// Usage:
//   ./build/irongpu_buffer <design.igbf> <out_plan.igbo> [gpu_id=0] [max_fo=0] [max_wire_um=0]
// =============================================================================

#include "gpu_compat.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

struct Blockage {
    float x0, y0, x1, y1;
};

struct BufNode {
    uint32_t net_idx;
    int32_t  parent_buf;   // -1 = original net driver; >=0 = global buffer index
    float    x, y;
    uint32_t drive_cls;    // 0=buf_4, 1=buf_8, 2=buf_12
};

__device__ __forceinline__ uint32_t expand_bits15(uint32_t v) {
    v &= 0x7FFFu;
    v = (v | (v << 8)) & 0x00FF00FFu;
    v = (v | (v << 4)) & 0x0F0F0F0Fu;
    v = (v | (v << 2)) & 0x33333333u;
    v = (v | (v << 1)) & 0x55555555u;
    return v;
}

__device__ __forceinline__ uint32_t morton2d(float x, float y, float x0, float y0, float inv_w, float inv_h) {
    uint32_t qx = (uint32_t)fminf(32767.0f, fmaxf(0.0f, (x - x0) * inv_w * 32767.0f));
    uint32_t qy = (uint32_t)fminf(32767.0f, fmaxf(0.0f, (y - y0) * inv_h * 32767.0f));
    return (expand_bits15(qx) << 1) | expand_bits15(qy);
}

__device__ __forceinline__ void legalize_xy(
    float& x, float& y,
    float cx0, float cy0, float cx1, float cy1,
    int n_blk, const Blockage* __restrict__ blks
) {
    x = fminf(cx1 - 6.0f, fmaxf(cx0 + 6.0f, x));
    y = fminf(cy1 - 6.0f, fmaxf(cy0 + 6.0f, y));
    for (int b = 0; b < n_blk; ++b) {
        Blockage bk = blks[b];
        if (x > bk.x0 && x < bk.x1 && y > bk.y0 && y < bk.y1) {
            float dl = x - bk.x0;
            float dr = bk.x1 - x;
            float db = y - bk.y0;
            float dt = bk.y1 - y;
            float dm = fminf(fminf(dl, dr), fminf(db, dt));
            if (dm == dl)      x = bk.x0 - 2.0f;
            else if (dm == dr) x = bk.x1 + 2.0f;
            else if (dm == db) y = bk.y0 - 2.0f;
            else               y = bk.y1 + 2.0f;
        }
    }
    x = fminf(cx1 - 6.0f, fmaxf(cx0 + 6.0f, x));
    y = fminf(cy1 - 6.0f, fmaxf(cy0 + 6.0f, y));
}

// =============================================================================
// Kernel 1: Compute 30-bit Spatial Morton Z-Order Keys for ALL Sinks in Parallel
// =============================================================================
__global__ void k_compute_morton(
    int n_nets,
    const uint32_t* __restrict__ sink_off,
    const float*    __restrict__ sink_x,
    const float*    __restrict__ sink_y,
    float cx0, float cy0, float inv_w, float inv_h,
    uint32_t*       __restrict__ sink_key,
    uint32_t*       __restrict__ sink_ord
) {
    int ni = blockIdx.x;
    if (ni >= n_nets) return;
    uint32_t s0 = sink_off[ni];
    uint32_t s1 = sink_off[ni + 1];
    uint32_t n  = s1 - s0;
    for (uint32_t k = threadIdx.x; k < n; k += blockDim.x) {
        sink_key[s0 + k] = morton2d(sink_x[s0 + k], sink_y[s0 + k], cx0, cy0, inv_w, inv_h);
        sink_ord[s0 + k] = k;
    }
}

// =============================================================================
// Kernel 2: Build Balanced K-ary Steiner Buffer Tree + Long-Wire Repeaters
//           1 GPU Thread per Net (handles thousands of nets simultaneously!)
//           Note: Large nets (>256 sinks) are Morton-sorted on GPU/parallel first!
// =============================================================================
__global__ void k_build_buffer_trees(
    int n_nets,
    int max_fo,
    float max_wire_um,
    float cx0, float cy0, float cx1, float cy1,
    int n_blk,
    const Blockage* __restrict__ blks,
    const float*    __restrict__ drv_x,
    const float*    __restrict__ drv_y,
    const uint32_t* __restrict__ sink_off,
    const float*    __restrict__ sink_x,
    const float*    __restrict__ sink_y,
    const uint32_t* __restrict__ sink_key,
    uint32_t*       __restrict__ sink_ord,
    int32_t*        __restrict__ sink_parent_buf, // output: -1 = orig net, >=0 = global buf idx
    BufNode*        __restrict__ out_bufs,
    uint32_t*       __restrict__ d_buf_cnt,
    uint32_t        max_bufs,
    uint32_t*       __restrict__ ws_cur_id,       // scratch [total_sinks * 2]
    float*          __restrict__ ws_cur_x,
    float*          __restrict__ ws_cur_y,
    uint32_t*       __restrict__ ws_nxt_id,
    float*          __restrict__ ws_nxt_x,
    float*          __restrict__ ws_nxt_y
) {
    int ni = blockIdx.x * blockDim.x + threadIdx.x;
    if (ni >= n_nets) return;

    uint32_t s0 = sink_off[ni];
    uint32_t s1 = sink_off[ni + 1];
    uint32_t n  = s1 - s0;
    if (n == 0) return;

    float dx = drv_x[ni];
    float dy = drv_y[ni];

    // Sort sinks[s0..s1) by Morton Z-order key (insertion/shell sort in-place on sink_ord)
    // For n <= 32 insertion sort takes <50 ops; Shell sort is O(n log^2 n) with 0 stack!
    for (uint32_t gap = n >> 1; gap > 0; gap >>= 1) {
        for (uint32_t i = gap; i < n; ++i) {
            uint32_t oi = sink_ord[s0 + i];
            uint32_t ki = sink_key[s0 + oi];
            uint32_t j = i;
            while (j >= gap) {
                uint32_t oj = sink_ord[s0 + j - gap];
                if (sink_key[s0 + oj] <= ki) break;
                sink_ord[s0 + j] = oj;
                j -= gap;
            }
            sink_ord[s0 + j] = oi;
        }
    }

    // Initialize sink parents to -1 (original net driver)
    for (uint32_t i = 0; i < n; ++i) sink_parent_buf[s0 + i] = -1;

    auto emit_buf = [&](int32_t parent, float bx, float by, uint32_t dcls) -> int32_t {
        legalize_xy(bx, by, cx0, cy0, cx1, cy1, n_blk, blks);
        uint32_t idx = atomicAdd(d_buf_cnt, 1u);
        if (idx >= max_bufs) return -1;
        out_bufs[idx] = {(uint32_t)ni, parent, bx, by, dcls};
        return (int32_t)idx;
    };

    // Helper: insert evenly spaced long-wire repeaters between (px, py) -> (tx, ty)
    // Returns final buffer index closest to child (or orig_parent if short enough!)
    auto insert_repeaters = [&](int32_t parent_id, float px, float py, float tx, float ty) -> int32_t {
        float dist = fabsf(tx - px) + fabsf(ty - py);
        if (dist <= max_wire_um) return parent_id;
        int n_rep = (int)floorf(dist / max_wire_um);
        if (n_rep > 6) n_rep = 6;
        int32_t cur_p = parent_id;
        for (int r = 1; r <= n_rep; ++r) {
            float t = (float)r / (float)(n_rep + 1);
            float rx = px + t * (tx - px);
            float ry = py + t * (ty - py);
            int32_t nb = emit_buf(cur_p, rx, ry, 1u); // buf_8 repeater
            if (nb < 0) break;
            cur_p = nb;
        }
        return cur_p;
    };

    // Case A: Compact fanout (n <= max_fo) -> Shared Steiner trunk for multi-sink far clusters!
    if ((int)n <= max_fo) {
        int n_far = 0;
        float sum_fx = 0.0f, sum_fy = 0.0f;
        uint32_t single_si = 0;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t si = sink_ord[s0 + i];
            float sx = sink_x[s0 + si], sy = sink_y[s0 + si];
            if (fabsf(sx - dx) + fabsf(sy - dy) > max_wire_um) {
                n_far++;
                sum_fx += sx; sum_fy += sy;
                single_si = si;
            }
        }
        if (n_far == 1) {
            sink_parent_buf[s0 + single_si] = insert_repeaters(-1, dx, dy, sink_x[s0 + single_si], sink_y[s0 + single_si]);
        } else if (n_far >= 2) {
            float fx = sum_fx / (float)n_far;
            float fy = sum_fy / (float)n_far;
            int32_t trunk = insert_repeaters(-1, dx, dy, fx, fy);
            if (trunk >= 0) {
                float tx = out_bufs[trunk].x, ty = out_bufs[trunk].y;
                for (uint32_t i = 0; i < n; ++i) {
                    uint32_t si = sink_ord[s0 + i];
                    float sx = sink_x[s0 + si], sy = sink_y[s0 + si];
                    if (fabsf(sx - dx) + fabsf(sy - dy) > max_wire_um) {
                        sink_parent_buf[s0 + si] = insert_repeaters(trunk, tx, ty, sx, sy);
                    }
                }
            }
        }
        return;
    }

    // Case B: High-Fanout (n > max_fo) -> Bottom-Up Balanced K-ary Physical Steiner Buffer Tree!
    // Level 0 active frontier = the n Morton-ordered sinks (encoded as 0x80000000 | local_sink_idx)
    uint32_t cur_n = n;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t si = sink_ord[s0 + i];
        ws_cur_id[s0 + i] = 0x80000000u | si;
        ws_cur_x[s0 + i]  = sink_x[s0 + si];
        ws_cur_y[s0 + i]  = sink_y[s0 + si];
    }

    int guard = 0;
    while ((int)cur_n > max_fo && guard < 12) {
        guard++;
        uint32_t nxt_n = (cur_n + (uint32_t)max_fo - 1u) / (uint32_t)max_fo;
        for (uint32_t c = 0; c < nxt_n; ++c) {
            uint32_t i0 = (c * cur_n) / nxt_n;
            uint32_t i1 = ((c + 1) * cur_n) / nxt_n;
            float sum_x = 0.0f, sum_y = 0.0f;
            float xmn = 1e9f, xmx = -1e9f, ymn = 1e9f, ymx = -1e9f;
            uint32_t deg = i1 - i0;
            for (uint32_t i = i0; i < i1; ++i) {
                float xi = ws_cur_x[s0 + i];
                float yi = ws_cur_y[s0 + i];
                sum_x += xi; sum_y += yi;
                if (xi < xmn) xmn = xi; if (xi > xmx) xmx = xi;
                if (yi < ymn) ymn = yi; if (yi > ymx) ymx = yi;
            }
            // Steiner centroid pulled 25% toward net driver
            float bx = 0.75f * (sum_x / (float)deg) + 0.25f * dx;
            float by = 0.75f * (sum_y / (float)deg) + 0.25f * dy;
            float hpwl = (xmx - xmn) + (ymx - ymn);
            uint32_t dcls = (hpwl < 180.0f && deg <= 6u) ? 0u : ((hpwl < 450.0f) ? 1u : 2u);

            int32_t bid = emit_buf(-1, bx, by, dcls);
            if (bid < 0) return;
            bx = out_bufs[bid].x;
            by = out_bufs[bid].y;

            // Attach all children in this cluster to `bid` (with repeater if child is far!)
            for (uint32_t i = i0; i < i1; ++i) {
                uint32_t cid = ws_cur_id[s0 + i];
                float cx = ws_cur_x[s0 + i];
                float cy = ws_cur_y[s0 + i];
                int32_t p = insert_repeaters(bid, bx, by, cx, cy);
                if (cid & 0x80000000u) {
                    sink_parent_buf[s0 + (cid & 0x7FFFFFFFu)] = p;
                } else {
                    out_bufs[cid].parent_buf = p;
                }
            }
            ws_nxt_id[s0 + c] = (uint32_t)bid;
            ws_nxt_x[s0 + c]  = bx;
            ws_nxt_y[s0 + c]  = by;
        }
        // Copy next level -> cur level
        for (uint32_t c = 0; c < nxt_n; ++c) {
            ws_cur_id[s0 + c] = ws_nxt_id[s0 + c];
            ws_cur_x[s0 + c]  = ws_nxt_x[s0 + c];
            ws_cur_y[s0 + c]  = ws_nxt_y[s0 + c];
        }
        cur_n = nxt_n;
    }

    // Attach final <= max_fo top-level cluster buffers to original net driver (-1), adding repeaters if far!
    for (uint32_t i = 0; i < cur_n; ++i) {
        uint32_t cid = ws_cur_id[s0 + i];
        if (cid & 0x80000000u) continue;
        float cx = ws_cur_x[s0 + i];
        float cy = ws_cur_y[s0 + i];
        int32_t p = insert_repeaters(-1, dx, dy, cx, cy);
        out_bufs[cid].parent_buf = p;
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <design.igbf> <out_plan.igbo> [gpu_id=0] [max_fo=0] [max_wire_um=0]\n", argv[0]);
        return 1;
    }
    const char* in_path  = argv[1];
    const char* out_path = argv[2];
    int gpu_id           = (argc > 3) ? atoi(argv[3]) : 0;
    int ov_fo            = (argc > 4) ? atoi(argv[4]) : 0;
    float ov_wire        = (argc > 5) ? (float)atof(argv[5]) : 0.0f;

    auto t0 = std::chrono::high_resolution_clock::now();
    HIP_CHECK(hipSetDevice(gpu_id));
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, gpu_id));

    std::ifstream fi(in_path, std::ios::binary);
    if (!fi) { fprintf(stderr, "ERROR: cannot open %s\n", in_path); return 1; }
    char magic[8];
    fi.read(magic, 8);
    if (memcmp(magic, "IGBF0001", 8) != 0) { fprintf(stderr, "ERROR: bad IGBF magic\n"); return 1; }

    uint32_t n_nets = 0, n_sinks = 0, n_blk = 0, max_fo_u = 8;
    float cx0 = 0, cy0 = 0, cx1 = 1000, cy1 = 1000, max_wire_um = 750.0f;
    fi.read((char*)&n_nets, 4);
    fi.read((char*)&n_sinks, 4);
    fi.read((char*)&n_blk, 4);
    fi.read((char*)&max_fo_u, 4);
    fi.read((char*)&cx0, 4); fi.read((char*)&cy0, 4);
    fi.read((char*)&cx1, 4); fi.read((char*)&cy1, 4);
    fi.read((char*)&max_wire_um, 4);

    int max_fo = (ov_fo > 0) ? ov_fo : (int)max_fo_u;
    if (ov_wire > 0.0f) max_wire_um = ov_wire;

    std::vector<Blockage> h_blks(n_blk);
    std::vector<float> h_dx(n_nets), h_dy(n_nets), h_sx(n_sinks), h_sy(n_sinks);
    std::vector<uint32_t> h_soff(n_nets + 1);
    if (n_blk) fi.read((char*)h_blks.data(), n_blk * sizeof(Blockage));
    if (n_nets) {
        fi.read((char*)h_dx.data(), n_nets * 4);
        fi.read((char*)h_dy.data(), n_nets * 4);
    }
    fi.read((char*)h_soff.data(), (n_nets + 1) * 4);
    if (n_sinks) {
        fi.read((char*)h_sx.data(), n_sinks * 4);
        fi.read((char*)h_sy.data(), n_sinks * 4);
    }
    fi.close();

    uint32_t max_bufs = std::max<uint32_t>(4096u, n_sinks * 2u + n_nets * 4u);

    Blockage* d_blks = nullptr;
    float *d_dx, *d_dy, *d_sx, *d_sy, *d_wcx, *d_wcy, *d_wnx, *d_wny;
    uint32_t *d_soff, *d_skey, *d_sord, *d_wcid, *d_wnid, *d_buf_cnt;
    int32_t *d_sparent;
    BufNode *d_bufs;

    HIP_CHECK(hipMalloc(&d_blks, std::max<size_t>(1, n_blk) * sizeof(Blockage)));
    HIP_CHECK(hipMalloc(&d_dx, std::max<size_t>(1, n_nets) * 4));
    HIP_CHECK(hipMalloc(&d_dy, std::max<size_t>(1, n_nets) * 4));
    HIP_CHECK(hipMalloc(&d_soff, (n_nets + 1) * 4));
    HIP_CHECK(hipMalloc(&d_sx, std::max<size_t>(1, n_sinks) * 4));
    HIP_CHECK(hipMalloc(&d_sy, std::max<size_t>(1, n_sinks) * 4));
    HIP_CHECK(hipMalloc(&d_skey, std::max<size_t>(1, n_sinks) * 4));
    HIP_CHECK(hipMalloc(&d_sord, std::max<size_t>(1, n_sinks) * 4));
    HIP_CHECK(hipMalloc(&d_sparent, std::max<size_t>(1, n_sinks) * 4));
    HIP_CHECK(hipMalloc(&d_wcid, std::max<size_t>(1, n_sinks) * 4));
    HIP_CHECK(hipMalloc(&d_wcx,  std::max<size_t>(1, n_sinks) * 4));
    HIP_CHECK(hipMalloc(&d_wcy,  std::max<size_t>(1, n_sinks) * 4));
    HIP_CHECK(hipMalloc(&d_wnid, std::max<size_t>(1, n_sinks) * 4));
    HIP_CHECK(hipMalloc(&d_wnx,  std::max<size_t>(1, n_sinks) * 4));
    HIP_CHECK(hipMalloc(&d_wny,  std::max<size_t>(1, n_sinks) * 4));
    HIP_CHECK(hipMalloc(&d_bufs, (size_t)max_bufs * sizeof(BufNode)));
    HIP_CHECK(hipMalloc(&d_buf_cnt, 4));

    if (n_blk) HIP_CHECK(hipMemcpy(d_blks, h_blks.data(), n_blk * sizeof(Blockage), hipMemcpyHostToDevice));
    if (n_nets) {
        HIP_CHECK(hipMemcpy(d_dx, h_dx.data(), n_nets * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_dy, h_dy.data(), n_nets * 4, hipMemcpyHostToDevice));
    }
    HIP_CHECK(hipMemcpy(d_soff, h_soff.data(), (n_nets + 1) * 4, hipMemcpyHostToDevice));
    if (n_sinks) {
        HIP_CHECK(hipMemcpy(d_sx, h_sx.data(), n_sinks * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sy, h_sy.data(), n_sinks * 4, hipMemcpyHostToDevice));
    }
    uint32_t zero = 0;
    HIP_CHECK(hipMemcpy(d_buf_cnt, &zero, 4, hipMemcpyHostToDevice));

    float inv_w = 1.0f / fmaxf(1.0f, cx1 - cx0);
    float inv_h = 1.0f / fmaxf(1.0f, cy1 - cy0);

    auto t_gpu0 = std::chrono::high_resolution_clock::now();
    if (n_nets > 0) {
        hipLaunchKernelGGL(
            k_compute_morton, dim3(n_nets), dim3(64), 0, 0,
            (int)n_nets, d_soff, d_sx, d_sy, cx0, cy0, inv_w, inv_h, d_skey, d_sord
        );
        hipLaunchKernelGGL(
            k_build_buffer_trees, dim3((n_nets + 127) / 128), dim3(128), 0, 0,
            (int)n_nets, max_fo, max_wire_um, cx0, cy0, cx1, cy1, (int)n_blk, d_blks,
            d_dx, d_dy, d_soff, d_sx, d_sy, d_skey, d_sord,
            d_sparent, d_bufs, d_buf_cnt, max_bufs,
            d_wcid, d_wcx, d_wcy, d_wnid, d_wnx, d_wny
        );
    }
    HIP_CHECK(hipDeviceSynchronize());
    auto t_gpu1 = std::chrono::high_resolution_clock::now();

    uint32_t n_bufs = 0;
    HIP_CHECK(hipMemcpy(&n_bufs, d_buf_cnt, 4, hipMemcpyDeviceToHost));
    if (n_bufs > max_bufs) n_bufs = max_bufs;

    std::vector<BufNode> h_bufs(n_bufs);
    std::vector<int32_t> h_sparent(n_sinks);
    if (n_bufs) HIP_CHECK(hipMemcpy(h_bufs.data(), d_bufs, (size_t)n_bufs * sizeof(BufNode), hipMemcpyDeviceToHost));
    if (n_sinks) HIP_CHECK(hipMemcpy(h_sparent.data(), d_sparent, (size_t)n_sinks * 4, hipMemcpyDeviceToHost));

    uint32_t cnt_cls[3] = {0, 0, 0};
    for (const auto& b : h_bufs) if (b.drive_cls < 3) cnt_cls[b.drive_cls]++;

    FILE* fp = fopen(out_path, "wb");
    if (!fp) { fprintf(stderr, "ERROR: cannot write %s\n", out_path); return 1; }
    fwrite("IGBO0001", 1, 8, fp);
    uint32_t ohdr[3] = {n_nets, n_sinks, n_bufs};
    fwrite(ohdr, 4, 3, fp);
    if (n_bufs) fwrite(h_bufs.data(), sizeof(BufNode), n_bufs, fp);
    if (n_sinks) fwrite(h_sparent.data(), 4, n_sinks, fp);
    fclose(fp);

    auto t_end = std::chrono::high_resolution_clock::now();
    double gpu_ms = std::chrono::duration<double, std::milli>(t_gpu1 - t_gpu0).count();
    double tot_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();

    printf("\n==============================================================================\n");
    printf("  IronGPU-Buffer: GPU PHYSICAL STEINER BUFFER TREE & REPEATER ENGINE\n");
    printf("  GPU #%d: %s (%d CUs)\n", gpu_id, prop.name, prop.multiProcessorCount);
    printf("==============================================================================\n");
    printf("  Candidate Nets:   %u nets (%u sinks) | max_fo=%d | max_wire=%.0f um\n",
           n_nets, n_sinks, max_fo, max_wire_um);
    printf("  GPU Compute:      %.3f ms (End-to-End %.2f ms -> %s)\n", gpu_ms, tot_ms, out_path);
    printf("  Buffers Inserted: %u total (buf_4=%u, buf_8=%u, buf_12=%u)\n",
           n_bufs, cnt_cls[0], cnt_cls[1], cnt_cls[2]);
    printf("==============================================================================\n");
    return 0;
}
