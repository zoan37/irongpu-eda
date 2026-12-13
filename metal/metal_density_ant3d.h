#pragma once
// ============================================================================
// IronGPU-EDA (Apple Silicon Metal 3 & 4) — Exact Green's-Theorem CMP Density
// (+ DCF.1a 20 um L_inf) & Bottom-Up 11-Stage 3D Plasma Antenna (ANT.1/8/16)
// ============================================================================

static const char* METAL_SHADERS_DENS_ANT3D = R"MSL(
// Lock-free float atomicAdd via CAS (works on all Apple Silicon M1-M5 GPUs)
inline void m_atomic_add_float(device atomic_uint* addr, float val) {
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    while (true) {
        float next_f = as_type<float>(expected) + val;
        uint next_u = as_type<uint>(next_f);
        if (atomic_compare_exchange_weak_explicit(addr, &expected, next_u,
                                                  memory_order_relaxed, memory_order_relaxed))
            break;
    }
}

struct DensParams {
    uint n_edges;
    int dx0, dy0, W, H;
};

kernel void greens_edges_kernel(
    device const Edge* edges         [[buffer(0)]],
    constant DensParams& P           [[buffer(1)]],
    device atomic_uint* pixel_frac   [[buffer(2)]],
    device atomic_uint* col_delta    [[buffer(3)]],
    device long* block_area2         [[buffer(4)]],
    uint i    [[thread_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    threadgroup long s_area[256];
    long sh = 0L;

    if (i < P.n_edges) {
        Edge e = edges[i];
        long lx0 = (long)e.x0 - (long)P.dx0, ly0 = (long)e.y0 - (long)P.dy0;
        long lx1 = (long)e.x1 - (long)P.dx0, ly1 = (long)e.y1 - (long)P.dy0;
        sh = lx0 * ly1 - lx1 * ly0; // exact nm^2 * 2!

        if (e.x0 != e.x1) {
            float ax0 = (float)lx0 * 1e-3f, ay0 = (float)ly0 * 1e-3f;
            float ax1 = (float)lx1 * 1e-3f, ay1 = (float)ly1 * 1e-3f;
            float sgn = (e.x1 > e.x0) ? 1.0f : -1.0f;
            float sx0 = (e.x1 > e.x0) ? ax0 : ax1;
            float sy0 = (e.x1 > e.x0) ? ay0 : ay1;
            float sx1 = (e.x1 > e.x0) ? ax1 : ax0;
            float sy1 = (e.x1 > e.x0) ? ay1 : ay0;

            int ix0 = max(0, (int)floor(sx0));
            int ix1 = min(P.W - 1, (int)floor(sx1));
            float inv_dx = 1.0f / (sx1 - sx0);

            for (int x = ix0; x <= ix1; ++x) {
                float xa = max((float)x, sx0);
                float xb = min((float)(x + 1), sx1);
                float ox = xb - xa;
                if (ox <= 1e-6f) continue;

                if (e.y0 == e.y1) {
                    int iy = (int)floor(sy0);
                    float frac_up = (float)(iy + 1) - sy0;
                    if (iy >= 0 && iy < P.H)
                        m_atomic_add_float(&pixel_frac[(ulong)iy * (ulong)P.W + (ulong)x], sgn * ox * frac_up);
                    int iy_next = iy + 1;
                    if (iy_next >= 0 && iy_next <= P.H)
                        m_atomic_add_float(&col_delta[(ulong)iy_next * (ulong)P.W + (ulong)x], sgn * ox);
                } else {
                    float ya = sy0 + (sy1 - sy0) * ((xa - sx0) * inv_dx);
                    float yb = sy0 + (sy1 - sy0) * ((xb - sx0) * inv_dx);
                    float ylo = min(ya, yb), yhi = max(ya, yb);
                    int iy0 = (int)floor(ylo), iy1 = (int)floor(yhi);
                    float inv_dy = (yb != ya) ? (1.0f / (yb - ya)) : 0.0f;
                    for (int iy = iy0; iy <= iy1; ++iy) {
                        float cy0 = max((float)iy, ylo);
                        float cy1 = min((float)(iy + 1), yhi);
                        if (cy1 <= cy0 && iy0 != iy1) continue;
                        float sub_ox = (iy0 == iy1) ? ox : (ox * (cy1 - cy0) * fabs(inv_dy));
                        if (sub_ox <= 1e-6f) continue;
                        float ymid = 0.5f * (cy0 + cy1);
                        float frac_up = (float)(iy + 1) - ymid;
                        if (iy >= 0 && iy < P.H)
                            m_atomic_add_float(&pixel_frac[(ulong)iy * (ulong)P.W + (ulong)x], sgn * sub_ox * frac_up);
                        int iy_next = iy + 1;
                        if (iy_next >= 0 && iy_next <= P.H)
                            m_atomic_add_float(&col_delta[(ulong)iy_next * (ulong)P.W + (ulong)x], sgn * sub_ox);
                    }
                }
            }
        }
    }
    s_area[tid] = sh;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) s_area[tid] += s_area[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) block_area2[bid] = s_area[0];
}

struct DensGridParams {
    int W, H, win_um, step_um, nx, ny;
};

kernel void integrate_cols_kernel(
    device const float* col_delta  [[buffer(0)]],
    device const float* pixel_frac [[buffer(1)]],
    device float* grid             [[buffer(2)]],
    constant DensGridParams& P     [[buffer(3)]],
    uint x [[thread_position_in_grid]]
) {
    if ((int)x >= P.W) return;
    float active = 0.0f;
    for (int y = 0; y < P.H; ++y) {
        ulong idx = (ulong)y * (ulong)P.W + (ulong)x;
        active += col_delta[idx];
        grid[idx] = clamp(active + pixel_frac[idx], 0.0f, 1.0f);
    }
}

kernel void prefix_rows_kernel(
    device const float* grid   [[buffer(0)]],
    device float* sat          [[buffer(1)]],
    constant DensGridParams& P [[buffer(2)]],
    uint y [[thread_position_in_grid]]
) {
    if ((int)y >= P.H) return;
    float acc = 0.0f;
    ulong grow = (ulong)y * (ulong)P.W;
    ulong srow = (ulong)(y + 1) * (ulong)(P.W + 1);
    sat[srow] = 0.0f;
    for (int x = 0; x < P.W; ++x) {
        acc += grid[grow + (ulong)x];
        sat[srow + (ulong)(x + 1)] = acc;
    }
}

kernel void prefix_cols_kernel(
    device float* sat          [[buffer(0)]],
    constant DensGridParams& P [[buffer(1)]],
    uint x [[thread_position_in_grid]]
) {
    if ((int)x > P.W) return;
    float acc = 0.0f;
    ulong stride = (ulong)(P.W + 1);
    sat[(ulong)x] = 0.0f;
    for (int y = 1; y <= P.H; ++y) {
        acc += sat[(ulong)y * stride + (ulong)x];
        sat[(ulong)y * stride + (ulong)x] = acc;
    }
}

kernel void eval_windows_kernel(
    device const float* sat    [[buffer(0)]],
    device float* out_pcts     [[buffer(1)]],
    constant DensGridParams& P [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int wx = (int)gid.x, wy = (int)gid.y;
    if (wx >= P.nx || wy >= P.ny) return;
    int eff_w = min(P.W, P.win_um), eff_h = min(P.H, P.win_um);
    int x0 = (wx == P.nx - 1 && P.W > eff_w) ? (P.W - eff_w) : (wx * P.step_um);
    int y0 = (wy == P.ny - 1 && P.H > eff_h) ? (P.H - eff_h) : (wy * P.step_um);
    int x1 = min(P.W, x0 + eff_w), y1 = min(P.H, y0 + eff_h);
    ulong stride = (ulong)(P.W + 1);
    float area = sat[(ulong)y1 * stride + (ulong)x1] - sat[(ulong)y0 * stride + (ulong)x1]
               - sat[(ulong)y1 * stride + (ulong)x0] + sat[(ulong)y0 * stride + (ulong)x0];
    float warea = (float)(x1 - x0) * (float)(y1 - y0);
    out_pcts[(ulong)wy * (ulong)P.nx + (ulong)wx] = (warea > 0.0f) ? (100.0f * area / warea) : 0.0f;
}

// Carry-safe lock-free uint64 atomicAdd using paired 32-bit atomic_uint (works on all M1-M5 GPUs!)
inline void m_atomic_add_u64(device atomic_uint* buf, uint idx, ulong val) {
    uint lo = (uint)(val & 0xFFFFFFFFUL);
    uint hi = (uint)(val >> 32);
    uint old_lo = atomic_fetch_add_explicit(&buf[2u * idx], lo, memory_order_relaxed);
    uint carry = (old_lo + lo < old_lo) ? 1u : 0u;
    if (hi + carry != 0u) atomic_fetch_add_explicit(&buf[2u * idx + 1u], hi + carry, memory_order_relaxed);
}

inline ulong m_load_u64(device const uint* buf, uint idx) {
    return ((ulong)buf[2u * idx + 1u] << 32) | (ulong)buf[2u * idx];
}

// --- Bottom-Up 11-Stage 3D Plasma Antenna Kernels (exact bit-exact int64 antenna.rb parity!) ---
struct Ant3DNode {
    uint stage;
    uint flags;     // 0=LV gate/norm, 1=MV gate, 2=MIM-B fusetop
    ulong area_nm2; // exact fixed-point area in nm^2 (1e6 nm^2 = 1 um^2)
    ulong perim_nm; // exact fixed-point perimeter in nm (1e3 nm = 1 um)
};

struct Ant3DLink {
    uint a, b, stage;
};

inline uint m_uf_find(device atomic_uint* parent, uint x) {
    uint r = x;
    while (true) {
        uint p = atomic_load_explicit(&parent[r], memory_order_relaxed);
        if (p == r) return r;
        r = p;
    }
}

kernel void ant3d_init_kernel(device atomic_uint* parent [[buffer(0)]], constant uint& n [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    if (i < n) atomic_store_explicit(&parent[i], i, memory_order_relaxed);
}

kernel void ant3d_union_kernel(
    device const Ant3DLink* links [[buffer(0)]],
    device atomic_uint* parent    [[buffer(1)]],
    constant uint& n_links        [[buffer(2)]],
    constant uint& max_stage      [[buffer(3)]],
    device atomic_uint* changed   [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n_links) return;
    Ant3DLink e = links[i];
    if (e.stage > max_stage) return;
    uint u = e.a, v = e.b;
    for (int guard = 0; guard < 1024; ++guard) {
        u = m_uf_find(parent, u);
        v = m_uf_find(parent, v);
        if (u == v) return;
        uint hi = max(u, v), lo = min(u, v);
        uint expected = hi;
        if (atomic_compare_exchange_weak_explicit(&parent[hi], &expected, lo,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            atomic_store_explicit(changed, 1u, memory_order_relaxed);
            return;
        }
    }
    // Contention exceeded single-pass guard -> request another convergence pass!
    atomic_store_explicit(changed, 1u, memory_order_relaxed);
}

kernel void ant3d_compress_kernel(
    device const uint* parent_in [[buffer(0)]],
    device uint* parent_out      [[buffer(1)]],
    constant uint& n             [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint r = i;
    while (true) {
        uint p = parent_in[r];
        if (p == r) break;
        r = p;
    }
    parent_out[i] = r;
}

struct Ant3DStagePrm {
    uint n_nodes;
    uint cur_stage;
    uint metal_thick_nm; // exact nm (e.g. 540, 690, 990, 1190, 3035)
    uint is_via_stage;
};

kernel void ant3d_accum_kernel(
    device const Ant3DNode* nodes  [[buffer(0)]],
    device const uint* parent      [[buffer(1)]],
    constant Ant3DStagePrm& P      [[buffer(2)]],
    device atomic_uint* d_glv      [[buffer(3)]],
    device atomic_uint* d_gmv      [[buffer(4)]],
    device atomic_uint* d_mim      [[buffer(5)]],
    device atomic_uint* d_diff     [[buffer(6)]],
    device atomic_uint* d_ant      [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= P.n_nodes) return;
    Ant3DNode nd = nodes[i];
    if (nd.stage > P.cur_stage) return;
    uint r = parent[i];
    if (nd.stage == 0u) {
        if (nd.flags == 0u)      m_atomic_add_u64(d_glv, r, nd.area_nm2);
        else if (nd.flags == 1u) m_atomic_add_u64(d_gmv, r, nd.area_nm2);
        else if (nd.flags == 2u) m_atomic_add_u64(d_mim, r, nd.area_nm2);
    } else if (nd.stage == 1u) {
        m_atomic_add_u64(d_diff, r, nd.area_nm2);
    } else if (nd.stage == P.cur_stage) {
        ulong val = (P.is_via_stage != 0u) ? nd.area_nm2 : (nd.perim_nm * (ulong)P.metal_thick_nm);
        m_atomic_add_u64(d_ant, r, val);
    }
}

struct Ant3DCheckPrm {
    uint n_nodes;
    uint max_ratio_int; // exact integer limit (200, 10, 400, 20)
    int use_diode;
};

inline bool m_u64_ratio_gt(ulong ant, ulong lim, ulong den) {
    ulong q = ant / lim;
    ulong rem = ant % lim;
    return (q > den) || (q == den && rem > 0UL);
}

kernel void ant3d_check_kernel(
    device const uint* parent   [[buffer(0)]],
    device const uint* d_glv    [[buffer(1)]],
    device const uint* d_gmv    [[buffer(2)]],
    device const uint* d_mim    [[buffer(3)]],
    device const uint* d_diff   [[buffer(4)]],
    device const uint* d_ant    [[buffer(5)]],
    constant Ant3DCheckPrm& P   [[buffer(6)]],
    device atomic_uint* out_v   [[buffer(7)]],
    device atomic_uint* out_mr  [[buffer(8)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= P.n_nodes || parent[i] != i) return;
    ulong ant = m_load_u64(d_ant, i);
    if (ant == 0UL) return;
    ulong glv = m_load_u64(d_glv, i);
    ulong gmv = m_load_u64(d_gmv, i);
    ulong mim = m_load_u64(d_mim, i);
    ulong d   = (P.use_diode != 0) ? m_load_u64(d_diff, i) : 0UL;
    ulong lim = (ulong)P.max_ratio_int;
    float ratio = 0.0f;
    bool vio = false;

    if (P.use_diode == 0) {
        ulong tgate = glv + gmv;
        if (tgate > 1UL) {
            float r = (float)ant / (float)tgate;
            if (r > ratio) ratio = r;
            if (m_u64_ratio_gt(ant, lim, tgate)) vio = true;
        }
    } else {
        if (glv > 1UL) {
            ulong den = glv + 2UL * d;
            float r = (float)ant / (float)den;
            if (r > ratio) ratio = r;
            if (m_u64_ratio_gt(ant, lim, den)) vio = true;
        }
        if (gmv > 1UL) {
            ulong den = gmv + 15UL * d;
            float r = (float)ant / (float)den;
            if (r > ratio) ratio = r;
            if (m_u64_ratio_gt(ant, lim, den)) vio = true;
        }
        if (mim > 1UL) {
            ulong den = mim + 15UL * d;
            float r = (float)ant / (float)den;
            if (r > ratio) ratio = r;
            if (m_u64_ratio_gt(ant, lim, den)) vio = true;
        }
    }
    if (ratio > 0.0f && !isinf(ratio))
        atomic_fetch_max_explicit(out_mr, as_type<uint>(ratio), memory_order_relaxed);
    if (vio) atomic_fetch_add_explicit(out_v, 1u, memory_order_relaxed);
}
)MSL";

struct Ant3DNodeHost {
    uint32_t stage, flags;
    double area_um2, perim_um;
};
struct Ant3DNodeGpu {
    uint32_t stage, flags;
    uint64_t area_nm2, perim_nm;
};
struct Ant3DLinkHost {
    uint32_t a, b, stage;
};

static int run_antenna3d(MetalCtx& M, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror("fopen"); return 1; }
    char mag[8];
    uint32_t n_nodes = 0, n_links = 0, metal_top = 11;
    if (fread(mag, 1, 8, f) != 8 || memcmp(mag, "IG3A0001", 8) != 0 ||
        fread(&n_nodes, 4, 1, f) != 1 || fread(&n_links, 4, 1, f) != 1 || fread(&metal_top, 4, 1, f) != 1) {
        fprintf(stderr, "ERROR: Corrupt IG3A0001 header in %s\n", path); fclose(f); return 1;
    }
    if (n_nodes == 0) { fprintf(stderr, "ERROR: Empty IG3A0001 graph in %s\n", path); fclose(f); return 1; }
    if (metal_top != 0u && metal_top != 6u && metal_top != 9u && metal_top != 11u && metal_top != 30u) {
        fprintf(stderr, "ERROR: Unsupported metal_top %u in %s (expected 0/6/9/11/30)\n", metal_top, path);
        fclose(f); return 1;
    }
    std::vector<Ant3DNodeHost> h_nodes_d(n_nodes);
    std::vector<Ant3DLinkHost> h_links(n_links);
    if (fread(h_nodes_d.data(), sizeof(Ant3DNodeHost), n_nodes, f) != n_nodes ||
        (n_links > 0 && fread(h_links.data(), sizeof(Ant3DLinkHost), n_links, f) != n_links)) {
        fprintf(stderr, "ERROR: Truncated IG3A0001 body in %s\n", path); fclose(f); return 1;
    }
    fclose(f);
    std::vector<Ant3DNodeGpu> h_nodes(n_nodes);
    for (uint32_t i = 0; i < n_nodes; ++i) {
        if (h_nodes_d[i].stage > 12u || !std::isfinite(h_nodes_d[i].area_um2) || h_nodes_d[i].area_um2 < 0.0 ||
            !std::isfinite(h_nodes_d[i].perim_um) || h_nodes_d[i].perim_um < 0.0 ||
            h_nodes_d[i].area_um2 > 1e12 || h_nodes_d[i].perim_um > 1e12) {
            fprintf(stderr, "ERROR: Invalid node %u (stage=%u, area=%g, perim=%g) in %s\n",
                    i, h_nodes_d[i].stage, h_nodes_d[i].area_um2, h_nodes_d[i].perim_um, path);
            return 1;
        }
        if (h_nodes_d[i].stage == 0u && h_nodes_d[i].flags >= 3u) {
            fprintf(stderr, "ERROR: Unknown gate/MIM flag %u on node %u in %s (expected 0=LV, 1=MV, 2=MIM-B)\n",
                    h_nodes_d[i].flags, i, path);
            return 1;
        }
        uint64_t a_nm2 = (uint64_t)llround(h_nodes_d[i].area_um2 * 1e6);
        uint64_t p_nm  = (uint64_t)llround(h_nodes_d[i].perim_um * 1e3);
        h_nodes[i] = {h_nodes_d[i].stage, h_nodes_d[i].flags, a_nm2, p_nm};
    }
    for (uint32_t i = 0; i < n_links; ++i) {
        if (h_links[i].a >= n_nodes || h_links[i].b >= n_nodes || h_links[i].stage > 12u) {
            fprintf(stderr, "ERROR: Out-of-bounds link %u in %s\n", i, path); return 1;
        }
        uint32_t sa = h_nodes[h_links[i].a].stage, sb = h_nodes[h_links[i].b].stage;
        if (h_links[i].stage < sa || h_links[i].stage < sb) {
            fprintf(stderr, "ERROR: Acausal link %u (stage %u < node stages %u,%u) in %s\n",
                    i, h_links[i].stage, sa, sb, path);
            return 1;
        }
    }

    if (metal_top == 0) metal_top = 11;
    uint32_t mt_thick_nm = (metal_top == 30) ? 3035u : (metal_top == 11 ? 1190u : (metal_top == 9 ? 990u : 690u));
    struct StageSpec { const char* id; uint32_t stage; uint32_t thick_nm; uint32_t is_via; uint32_t max_r; int use_diode; };
    StageSpec stages[11] = {
        {"ANT.1  (Poly2)",   2,  200u,        0, 200u, 0},
        {"ANT.8  (Contact)", 3,    0u,        1,  10u, 0},
        {"ANT.16 (Metal1)",  4,  540u,        0, 400u, 1},
        {"ANT.16 (Via1)",    5,    0u,        1,  20u, 1},
        {"ANT.16 (Metal2)",  6,  540u,        0, 400u, 1},
        {"ANT.16 (Via2)",    7,    0u,        1,  20u, 1},
        {"ANT.16 (Metal3)",  8,  540u,        0, 400u, 1},
        {"ANT.16 (Via3)",    9,    0u,        1,  20u, 1},
        {"ANT.16 (Metal4)",  10, 540u,        0, 400u, 1},
        {"ANT.16 (Via4)",    11,   0u,        1,  20u, 1},
        {"ANT.16 (Metal5)",  12, mt_thick_nm, 0, 400u, 1},
    };

    id<MTLComputePipelineState> p_init = M.pipe("ant3d_init_kernel");
    id<MTLComputePipelineState> p_un   = M.pipe("ant3d_union_kernel");
    id<MTLComputePipelineState> p_cmp  = M.pipe("ant3d_compress_kernel");
    id<MTLComputePipelineState> p_acc  = M.pipe("ant3d_accum_kernel");
    id<MTLComputePipelineState> p_chk  = M.pipe("ant3d_check_kernel");

    id<MTLBuffer> b_nodes   = metal_buf_bytes(M.dev, h_nodes.data(), h_nodes.size() * sizeof(Ant3DNodeGpu), "a3d.nodes");
    id<MTLBuffer> b_links   = n_links ? metal_buf_bytes(M.dev, h_links.data(), h_links.size() * sizeof(Ant3DLinkHost), "a3d.links")
                                      : metal_buf_len(M.dev, 16, "a3d.links0");
    id<MTLBuffer> b_parent  = metal_buf_len(M.dev, (size_t)n_nodes * 4, "a3d.parent");
    id<MTLBuffer> b_parent2 = metal_buf_len(M.dev, (size_t)n_nodes * 4, "a3d.parent2");
    id<MTLBuffer> b_chg     = metal_buf_len(M.dev, 4, "a3d.chg");
    id<MTLBuffer> b_glv     = metal_buf_len(M.dev, (size_t)n_nodes * 8, "a3d.glv");
    id<MTLBuffer> b_gmv     = metal_buf_len(M.dev, (size_t)n_nodes * 8, "a3d.gmv");
    id<MTLBuffer> b_mim     = metal_buf_len(M.dev, (size_t)n_nodes * 8, "a3d.mim");
    id<MTLBuffer> b_diff    = metal_buf_len(M.dev, (size_t)n_nodes * 8, "a3d.diff");
    id<MTLBuffer> b_ant     = metal_buf_len(M.dev, (size_t)n_nodes * 8, "a3d.ant");
    id<MTLBuffer> b_v       = metal_buf_len(M.dev, 4, "a3d.v");
    id<MTLBuffer> b_mr      = metal_buf_len(M.dev, 4, "a3d.mr");

    printf("==============================================================================\n");
    printf("  IronGPU-Antenna3D (Apple Silicon Metal): 11-STAGE GPU UNION-FIND ANTENNA\n");
    printf("  GPU Device: %s | Nodes: %u | Links: %u | MetalTop: %uK\n",
           [[M.dev name] UTF8String], n_nodes, n_links, metal_top);
    printf("==============================================================================\n");

    uint32_t total_vios = 0;
    double total_ms = 0.0;
    {
        id<MTLCommandBuffer> cb = [M.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) { fprintf(stderr, "Metal ERROR: nil encoder in a3d.init\n"); return 1; }
        [enc setComputePipelineState:p_init];
        [enc setBuffer:b_parent offset:0 atIndex:0];
        [enc setBytes:&n_nodes length:4 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(n_nodes, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; metal_commit_check(cb, "ant3d.init");
    }

    for (int s = 0; s < 11; ++s) {
        const StageSpec& S = stages[s];
        memset([b_glv contents],  0, (size_t)n_nodes * 8);
        memset([b_gmv contents],  0, (size_t)n_nodes * 8);
        memset([b_mim contents],  0, (size_t)n_nodes * 8);
        memset([b_diff contents], 0, (size_t)n_nodes * 8);
        memset([b_ant contents],  0, (size_t)n_nodes * 8);
        *(uint32_t*)[b_v contents] = 0; *(uint32_t*)[b_mr contents] = 0;

        auto t0 = std::chrono::high_resolution_clock::now();
        if (n_links > 0) {
            bool converged = false;
            for (int iter = 0; iter < 64; ++iter) {
                *(uint32_t*)[b_chg contents] = 0;
                id<MTLCommandBuffer> cb = [M.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (!enc) { fprintf(stderr, "Metal ERROR: nil encoder in a3d.un\n"); return 1; }
                [enc setComputePipelineState:p_un];
                [enc setBuffer:b_links offset:0 atIndex:0];
                [enc setBuffer:b_parent offset:0 atIndex:1];
                [enc setBytes:&n_links length:4 atIndex:2];
                [enc setBytes:&S.stage length:4 atIndex:3];
                [enc setBuffer:b_chg offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(n_links, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; metal_commit_check(cb, "ant3d.un");
                if (*(uint32_t*)[b_chg contents] == 0) { converged = true; break; }
            }
            if (!converged) {
                fprintf(stderr, "ERROR: Metal Union-Find failed to converge on stage %u\n", S.stage);
                return 1;
            }
        }
        {
            id<MTLCommandBuffer> cb = [M.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) { fprintf(stderr, "Metal ERROR: nil encoder in a3d.stage\n"); return 1; }
            [enc setComputePipelineState:p_cmp];
            [enc setBuffer:b_parent offset:0 atIndex:0];
            [enc setBuffer:b_parent2 offset:0 atIndex:1];
            [enc setBytes:&n_nodes length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n_nodes, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            struct { uint32_t n, st, th, iv; } aprm = {n_nodes, S.stage, S.thick_nm, S.is_via};
            [enc setComputePipelineState:p_acc];
            [enc setBuffer:b_nodes offset:0 atIndex:0]; [enc setBuffer:b_parent2 offset:0 atIndex:1];
            [enc setBytes:&aprm length:sizeof(aprm) atIndex:2];
            [enc setBuffer:b_glv offset:0 atIndex:3]; [enc setBuffer:b_gmv offset:0 atIndex:4];
            [enc setBuffer:b_mim offset:0 atIndex:5]; [enc setBuffer:b_diff offset:0 atIndex:6];
            [enc setBuffer:b_ant offset:0 atIndex:7];
            [enc dispatchThreads:MTLSizeMake(n_nodes, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            struct { uint32_t n, mr; int ud; } cprm = {n_nodes, S.max_r, S.use_diode};
            [enc setComputePipelineState:p_chk];
            [enc setBuffer:b_parent2 offset:0 atIndex:0];
            [enc setBuffer:b_glv offset:0 atIndex:1]; [enc setBuffer:b_gmv offset:0 atIndex:2];
            [enc setBuffer:b_mim offset:0 atIndex:3]; [enc setBuffer:b_diff offset:0 atIndex:4];
            [enc setBuffer:b_ant offset:0 atIndex:5];
            [enc setBytes:&cprm length:sizeof(cprm) atIndex:6];
            [enc setBuffer:b_v offset:0 atIndex:7]; [enc setBuffer:b_mr offset:0 atIndex:8];
            [enc dispatchThreads:MTLSizeMake(n_nodes, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; metal_commit_check(cb, "ant3d.stage");
            std::swap(b_parent, b_parent2);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

        uint32_t hv = *(uint32_t*)[b_v contents];
        float mr = 0.0f; memcpy(&mr, [b_mr contents], 4);
        total_vios += hv; total_ms += ms;
        printf("  %-18s | MaxRatio=%8.2f:1 | Limit=%5u:1 | Vios=%5u | %5.2f ms\n",
               S.id, mr, S.max_r, hv, ms);
    }
    printf("==============================================================================\n");
    printf("  TOTAL 11-STAGE METAL GPU TIME: %.2f ms | TOTAL VIOS: %u\n", total_ms, total_vios);
    printf("  VERDICT: %s\n", total_vios == 0 ? "CLEAN (0 3D PLASMA ANTENNA VIOLATIONS!)" : "ANTENNA VIOLATIONS FOUND!");
    printf("==============================================================================\n");
    return total_vios == 0 ? 0 : 2;
}

static int run_density(MetalCtx& M, int argc, char** argv) {
    std::string dir = argv[2];
    bool official_only = false, allow_missing = false;
    for (int a = 3; a < argc; ++a) {
        std::string s = argv[a];
        if (s == "--official-only" || s == "--wafer-space") official_only = true;
        else if (s == "--allow-missing-layers") allow_missing = true;
    }
    struct DSpec { const char* name; int lo_i, hi_i; float wlo, whi; };
    static const DSpec DS[7] = {
        {"COMP",   25, 70, 0.0f, 95.0f},
        {"Poly2",  14, 80, 0.0f, 95.0f},
        {"Metal1", 30, 85, 5.0f, 95.0f},
        {"Metal2", 30, 85, 5.0f, 95.0f},
        {"Metal3", 30, 85, 5.0f, 95.0f},
        {"Metal4", 30, 85, 5.0f, 95.0f},
        {"Metal5", 30, 85, 5.0f, 95.0f},
    };
    id<MTLComputePipelineState> p_ge = M.pipe("greens_edges_kernel");
    id<MTLComputePipelineState> p_ic = M.pipe("integrate_cols_kernel");
    id<MTLComputePipelineState> p_pr = M.pipe("prefix_rows_kernel");
    id<MTLComputePipelineState> p_pc = M.pipe("prefix_cols_kernel");
    id<MTLComputePipelineState> p_ew = M.pipe("eval_windows_kernel");

    printf("==============================================================================\n");
    printf("  IronGPU-Density (Apple Silicon Metal): GREEN'S-THEOREM CMP DENSITY\n");
    printf("  GPU Device: %s (Unified Memory)\n", [[M.dev name] UTF8String]);
    printf("==============================================================================\n");

    double total_ms = 0.0;
    int fails = 0, loaded = 0;
    bool has_any_density_file = false;
    for (int li = 0; li < 7; ++li) {
        std::string dp = dir + "/" + DS[li].name + "_density_edges.bin";
        FILE* tf = fopen(dp.c_str(), "rb");
        if (tf) { fclose(tf); has_any_density_file = true; break; }
    }
    for (int li = 0; li < 7; ++li) {
        std::string path = dir + "/" + DS[li].name + "_density_edges.bin";
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) {
            if (has_any_density_file && !allow_missing) {
                fprintf(stderr, "ERROR: Missing required %s_density_edges.bin in %s (refusing silent fallback to drawn edges; pass --allow-missing-layers to override)\n",
                        DS[li].name, dir.c_str());
                return 1;
            }
            path = dir + "/" + DS[li].name + "_edges.bin"; f = fopen(path.c_str(), "rb");
        }
        if (!f) {
            if (!allow_missing) {
                fprintf(stderr, "ERROR: Missing required density layer %s in %s (fail-closed; pass --allow-missing-layers for partial dirs)\n",
                        DS[li].name, dir.c_str());
                return 1;
            }
            continue;
        }
        char mag[8]; uint32_t ne = 0, np = 0; int32_t dx0, dy0, dx1, dy1;
        if (fread(mag,1,8,f)!=8 || memcmp(mag,"IGED0001",8)!=0 ||
            fread(&ne,4,1,f)!=1 || fread(&np,4,1,f)!=1 ||
            fread(&dx0,4,1,f)!=1 || fread(&dy0,4,1,f)!=1 || fread(&dx1,4,1,f)!=1 || fread(&dy1,4,1,f)!=1) { fclose(f); return 1; }
        std::vector<Edge> edges(ne);
        if (ne > 0 && fread(edges.data(), sizeof(Edge), ne, f) != ne) { fclose(f); return 1; }
        fclose(f);
        loaded++;
        int64_t W64 = ((int64_t)dx1 - dx0 + 999) / 1000, H64 = ((int64_t)dy1 - dy0 + 999) / 1000;
        if (W64 <= 0 || H64 <= 0) return 1;
        int W = (int)W64, H = (int)H64;
        unsigned __int128 die_area_nm2 = (unsigned __int128)((int64_t)dx1 - dx0) * (unsigned __int128)((int64_t)dy1 - dy0);
        if (ne == 0) {
            fails++;
            printf("  %-6s | Exact Global=  0.0000%% (>=%d%% FAIL) | 0 edges\n", DS[li].name, DS[li].lo_i);
            continue;
        }
        int win_um = 400, step_um = 200;
        int nx = (W <= win_um) ? 1 : ((W - win_um + step_um - 1) / step_um + 1);
        int ny = (H <= win_um) ? 1 : ((H - win_um + step_um - 1) / step_um + 1);
        uint32_t n_blocks = (ne + 255) / 256;

        id<MTLBuffer> be   = metal_buf_bytes(M.dev, edges.data(), edges.size()*sizeof(Edge), "dens.e");
        id<MTLBuffer> bpf  = metal_buf_len(M.dev, (size_t)W * H * 4, "dens.pf");
        id<MTLBuffer> bcd  = metal_buf_len(M.dev, (size_t)W * (H + 1) * 4, "dens.cd");
        id<MTLBuffer> bgr  = metal_buf_len(M.dev, (size_t)W * H * 4, "dens.gr");
        id<MTLBuffer> bsat = metal_buf_len(M.dev, (size_t)(W + 1) * (H + 1) * 4, "dens.sat");
        id<MTLBuffer> bwp  = metal_buf_len(M.dev, (size_t)nx * ny * 4, "dens.wp");
        id<MTLBuffer> bba  = metal_buf_len(M.dev, (size_t)n_blocks * 8, "dens.ba");
        memset([bpf contents], 0, (size_t)W * H * 4);
        memset([bcd contents], 0, (size_t)W * (H + 1) * 4);

        struct { uint32_t ne; int32_t dx0, dy0, W, H; } dprm = {ne, dx0, dy0, W, H};
        struct { int32_t W, H, win_um, step_um, nx, ny; } gprm = {W, H, win_um, step_um, nx, ny};

        auto t0 = std::chrono::high_resolution_clock::now();
        id<MTLCommandBuffer> cb = [M.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) { fprintf(stderr, "Metal ERROR: nil encoder in density\n"); return 1; }
        [enc setComputePipelineState:p_ge];
        [enc setBuffer:be offset:0 atIndex:0]; [enc setBytes:&dprm length:sizeof(dprm) atIndex:1];
        [enc setBuffer:bpf offset:0 atIndex:2]; [enc setBuffer:bcd offset:0 atIndex:3]; [enc setBuffer:bba offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_ic];
        [enc setBuffer:bcd offset:0 atIndex:0]; [enc setBuffer:bpf offset:0 atIndex:1];
        [enc setBuffer:bgr offset:0 atIndex:2]; [enc setBytes:&gprm length:sizeof(gprm) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(W, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_pr];
        [enc setBuffer:bgr offset:0 atIndex:0]; [enc setBuffer:bsat offset:0 atIndex:1]; [enc setBytes:&gprm length:sizeof(gprm) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_pc];
        [enc setBuffer:bsat offset:0 atIndex:0]; [enc setBytes:&gprm length:sizeof(gprm) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(W + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_ew];
        [enc setBuffer:bsat offset:0 atIndex:0]; [enc setBuffer:bwp offset:0 atIndex:1]; [enc setBytes:&gprm length:sizeof(gprm) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(nx, ny, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding]; metal_commit_check(cb, "run_density");
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

        int64_t* hba = (int64_t*)[bba contents];
        __int128 sum2_nm2 = 0;
        for (uint32_t b = 0; b < n_blocks; ++b) sum2_nm2 += (__int128)hba[b];
        unsigned __int128 abs_area2_nm2 = (sum2_nm2 < 0) ? (unsigned __int128)(-sum2_nm2) : (unsigned __int128)sum2_nm2;
        double exact_pct = 100.0 * (0.5 * (double)abs_area2_nm2) / (double)die_area_nm2;

        float* hwp = (float*)[bwp contents];
        float min_w = 100.0f, max_w = 0.0f;
        for (int k = 0; k < nx * ny; ++k) { if (hwp[k] < min_w) min_w = hwp[k]; if (hwp[k] > max_w) max_w = hwp[k]; }
        bool ok_glob = (abs_area2_nm2 * (unsigned __int128)100u >= (unsigned __int128)DS[li].lo_i * (unsigned __int128)2u * die_area_nm2) &&
                       (abs_area2_nm2 * (unsigned __int128)100u <= (unsigned __int128)DS[li].hi_i * (unsigned __int128)2u * die_area_nm2);
        bool ok = ok_glob && (official_only || (min_w >= DS[li].wlo && max_w <= DS[li].whi));
        if (!ok) fails++;
        printf("  %-6s | Exact Global=%8.4f%% ([%d..%d]%% %s) | 400x400um (%3d wins): %5.2f%%..%5.2f%% | %5.2f ms\n",
               DS[li].name, exact_pct, DS[li].lo_i, DS[li].hi_i, ok ? "PASS" : "FAIL", nx * ny, min_w, max_w, ms);
        total_ms += ms;
    }

    // Official DCF.1a check (20x20 um L_inf unfilled COMP gap) — fail-closed + uncapped exact edge/grid kernels!
    {
        std::string dcf_p = dir + "/DCF1a_unfilled_edges.bin";
        FILE* f = fopen(dcf_p.c_str(), "rb");
        if (!f) {
            if (official_only && !allow_missing) {
                fprintf(stderr, "ERROR: Missing required DCF1a_unfilled_edges.bin in %s (fail-closed)\n", dir.c_str());
                return 1;
            }
        } else {
            char mag[8]; uint32_t ne = 0, np = 0; int32_t x0, y0, x1, y1;
            if (fread(mag,1,8,f)!=8 || memcmp(mag,"IGED0001",8)!=0 ||
                fread(&ne,4,1,f)!=1 || fread(&np,4,1,f)!=1 ||
                fread(&x0,4,1,f)!=1 || fread(&y0,4,1,f)!=1 || fread(&x1,4,1,f)!=1 || fread(&y1,4,1,f)!=1) {
                fprintf(stderr, "ERROR: Corrupt IGED0001 header in %s\n", dcf_p.c_str()); fclose(f); return 1;
            }
            std::vector<Edge> edges(ne);
            if (ne > 0 && fread(edges.data(), sizeof(Edge), ne, f) != ne) {
                fprintf(stderr, "ERROR: Truncated edge stream in %s\n", dcf_p.c_str()); fclose(f); return 1;
            }
            fclose(f);
            if (ne > 0 && np == 0) {
                fprintf(stderr, "ERROR: Corrupt IGED0001 in %s (ne=%u > 0 but np=0)\n", dcf_p.c_str(), ne);
                return 1;
            }
            uint32_t dcf_v = 0;
            double ms = 0.0;
            if (ne > 0 && np > 0) {
                struct PB { int32_t x0, y0, x1, y1; };
                std::vector<PB> pb(np, PB{INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN});
                for (const auto& e : edges) {
                    if (e.poly_id >= np) {
                        fprintf(stderr, "ERROR: Corrupt poly_id %u >= %u in %s\n", e.poly_id, np, dcf_p.c_str());
                        return 1;
                    }
                    pb[e.poly_id].x0 = std::min(pb[e.poly_id].x0, std::min(e.x0, e.x1));
                    pb[e.poly_id].x1 = std::max(pb[e.poly_id].x1, std::max(e.x0, e.x1));
                    pb[e.poly_id].y0 = std::min(pb[e.poly_id].y0, std::min(e.y0, e.y1));
                    pb[e.poly_id].y1 = std::max(pb[e.poly_id].y1, std::max(e.y0, e.y1));
                }
                int32_t cell_nm = 8000;
                int32_t gx = std::max<int32_t>(1, (int32_t)(((int64_t)x1 - x0) / cell_nm + 2));
                int32_t gy = std::max<int32_t>(1, (int32_t)(((int64_t)y1 - y0) / cell_nm + 2));
                size_t nc = (size_t)gx * (size_t)gy;
                std::vector<uint32_t> cnt(nc, 0);
                for (uint32_t i = 0; i < ne; ++i) {
                    int cx0 = std::max(0, std::min(gx-1, host_floor_div((int64_t)std::min(edges[i].x0, edges[i].x1) - x0, cell_nm)));
                    int cx1 = std::max(0, std::min(gx-1, host_floor_div((int64_t)std::max(edges[i].x0, edges[i].x1) - x0, cell_nm)));
                    int cy0 = std::max(0, std::min(gy-1, host_floor_div((int64_t)std::min(edges[i].y0, edges[i].y1) - y0, cell_nm)));
                    int cy1 = std::max(0, std::min(gy-1, host_floor_div((int64_t)std::max(edges[i].y0, edges[i].y1) - y0, cell_nm)));
                    for (int cy=cy0; cy<=cy1; ++cy) for (int cx=cx0; cx<=cx1; ++cx) cnt[(size_t)cy*gx+cx]++;
                }
                std::vector<uint32_t> off(nc + 1, 0);
                for (size_t c = 0; c < nc; ++c) off[c + 1] = off[c] + cnt[c];
                std::vector<uint32_t> ce(std::max<size_t>(1, off[nc]), 0);
                auto cur = off;
                for (uint32_t i = 0; i < ne; ++i) {
                    int cx0 = std::max(0, std::min(gx-1, host_floor_div((int64_t)std::min(edges[i].x0, edges[i].x1) - x0, cell_nm)));
                    int cx1 = std::max(0, std::min(gx-1, host_floor_div((int64_t)std::max(edges[i].x0, edges[i].x1) - x0, cell_nm)));
                    int cy0 = std::max(0, std::min(gy-1, host_floor_div((int64_t)std::min(edges[i].y0, edges[i].y1) - y0, cell_nm)));
                    int cy1 = std::max(0, std::min(gy-1, host_floor_div((int64_t)std::max(edges[i].y0, edges[i].y1) - y0, cell_nm)));
                    for (int cy=cy0; cy<=cy1; ++cy) for (int cx=cx0; cx<=cx1; ++cx) ce[cur[(size_t)cy*gx+cx]++] = i;
                }
                id<MTLComputePipelineState> pmwe = M.pipe("k_de_max_width_edges");
                id<MTLComputePipelineState> pmwg = M.pipe("k_de_max_width_grid");
                id<MTLBuffer> bpb = metal_buf_bytes(M.dev, pb.data(), pb.size()*sizeof(PB), "dcf.pb");
                id<MTLBuffer> be  = metal_buf_bytes(M.dev, edges.data(), edges.size()*sizeof(Edge), "dcf.e");
                id<MTLBuffer> bo  = metal_buf_bytes(M.dev, off.data(), off.size()*4, "dcf.off");
                id<MTLBuffer> bce = metal_buf_bytes(M.dev, ce.data(), ce.size()*4, "dcf.ce");
                id<MTLBuffer> bv  = metal_buf_len(M.dev, 4, "dcf.v");
                *(uint32_t*)[bv contents] = 0;
                int32_t step_nm = 2500;
                int32_t nx_pts = std::max<int32_t>(1, (int32_t)(((int64_t)x1 - x0 + step_nm - 1) / step_nm));
                int32_t ny_pts = std::max<int32_t>(1, (int32_t)(((int64_t)y1 - y0 + step_nm - 1) / step_nm));
                struct { uint32_t n; int32_t gx, gy, ox, oy, cell_nm, max_w, linf, nx_pts, ny_pts, step_nm; } prm =
                    {ne, gx, gy, x0, y0, cell_nm, 20000, 1, nx_pts, ny_pts, step_nm};
                auto t0 = std::chrono::high_resolution_clock::now();
                id<MTLCommandBuffer> cb = [M.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pmwe];
                [enc setBuffer:bpb offset:0 atIndex:0]; [enc setBuffer:be offset:0 atIndex:1];
                [enc setBuffer:bo offset:0 atIndex:2]; [enc setBuffer:bce offset:0 atIndex:3];
                [enc setBytes:&prm length:sizeof(prm) atIndex:4]; [enc setBuffer:bv offset:0 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(ne, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:pmwg];
                [enc setBuffer:bpb offset:0 atIndex:0]; [enc setBuffer:be offset:0 atIndex:1];
                [enc setBuffer:bo offset:0 atIndex:2]; [enc setBuffer:bce offset:0 atIndex:3];
                [enc setBytes:&prm length:sizeof(prm) atIndex:4]; [enc setBuffer:bv offset:0 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(nx_pts, ny_pts, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [enc endEncoding]; metal_commit_check(cb, "dcf1a");
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                dcf_v = *(uint32_t*)[bv contents];
            }
            total_ms += ms;
            if (dcf_v > 0) fails++;
            printf("  DCF.1a | Unfilled >=20x20 um COMP Gaps = %u (%s) | %5.2f ms\n",
                   dcf_v, dcf_v == 0 ? "PASS" : "FAIL", ms);
        }
    }

    if (loaded == 0) { fprintf(stderr, "ERROR: No density *_edges.bin files found in %s\n", dir.c_str()); return 1; }
    printf("==============================================================================\n");
    printf("  TOTAL METAL GPU DENSITY TIME (%d/7 layers): %.2f ms | Verdict: %s\n",
           loaded, total_ms, fails == 0 ? "ALL LOADED LAYERS PASS!" : "DENSITY FAIL");
    printf("==============================================================================\n");
    return fails == 0 ? 0 : 1;
}
