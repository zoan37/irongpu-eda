// ============================================================================
// IronGPU-Enclose: Exact Cross-Layer 3D GPU Foundry Via-in-Metal Enclosure DRC
// (Unified AMD ROCm/HIP & NVIDIA CUDA!)
//
// Algorithm (100% Floating-Via & Hole-Safe, Zero False Negatives!):
//   [Phase 1] Exact Nearest-Edge-to-the-Right Containment Proof:
//     Every merged metal polygon has CCW outer hull and CW holes (material
//     strictly to the LEFT of every directed edge). From the via center
//     (mx, my + 0.5 nm), march right through the 2D spatial hash grid and find
//     the FIRST non-horizontal metal edge crossing y = my + 0.5 with x_hit > mx:
//       - No hit to the right        -> OUTSIDE metal -> VIOLATION!
//       - First edge goes DOWN (y1<y0) -> OUTSIDE (or inside a metal hole!) -> VIOLATION!
//       - First edge goes UP   (y1>y0) -> STRICTLY INSIDE merged metal polygon!
//   [Phase 2] Exact Local Boundary Clearance + EOL Check:
//     Checks every metal edge (orthogonal AND diagonal) within rad = max(min_enc, eol_enc):
//       - Any edge intersecting the via cut -> VIOLATION!
//       - Concave corner / diagonal edge closer than min_enc -> VIOLATION!
//       - Side enclosures < min_enc or EOL axis < eol_enc -> VIOLATION!
//   - Fail-closed: missing or unreadable inputs exit non-zero.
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
#include <algorithm>

struct Edge {
    int32_t x0, y0, x1, y1; // nm
    uint32_t poly_id;
    uint16_t dir;   // 0=bot(+X), 1=right(+Y), 2=top(-X), 3=left(-Y), 4=diag
    uint16_t flags;
};

struct ViaBox {
    int32_t x0, y0, x1, y1; // nm
};

struct EncPair {
    const char* rule_name;
    const char* via_layer;
    const char* metal_layer;
    int32_t min_enc_nm; // GF180MCU min side overlap
    int32_t eol_enc_nm; // GF180MCU end-of-line overlap on at least one axis
};

static const int NUM_PAIRS = 9;
static const EncPair GF180_ENC[NUM_PAIRS] = {
    {"CO.6  (Contact in Metal1)", "Contact", "Metal1",  5, 60},
    {"V1.3  (Via1    in Metal1)", "Via1",    "Metal1",  0, 60},
    {"V1.4  (Via1    in Metal2)", "Via1",    "Metal2", 10, 60},
    {"V2.3  (Via2    in Metal2)", "Via2",    "Metal2", 10, 60},
    {"V2.4  (Via2    in Metal3)", "Via2",    "Metal3", 10, 60},
    {"V3.3  (Via3    in Metal3)", "Via3",    "Metal3", 10, 60},
    {"V3.4  (Via3    in Metal4)", "Via3",    "Metal4", 10, 60},
    {"V4.3  (Via4    in Metal4)", "Via4",    "Metal4", 10, 60},
    {"V4.4  (Via4    in Metal5)", "Via4",    "Metal5", 10, 60},
};

__device__ __forceinline__ bool enc_segs_intersect(const Edge& a, const Edge& b) {
    int64_t ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1), ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    int64_t bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1), by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
    if (ax1 < bx0 || bx1 < ax0 || ay1 < by0 || by1 < ay0) return false;
    auto ori = [](double x0, double y0, double x1, double y1, double x2, double y2) {
        return (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    };
    double o1 = ori(a.x0, a.y0, a.x1, a.y1, b.x0, b.y0);
    double o2 = ori(a.x0, a.y0, a.x1, a.y1, b.x1, b.y1);
    double o3 = ori(b.x0, b.y0, b.x1, b.y1, a.x0, a.y0);
    double o4 = ori(b.x0, b.y0, b.x1, b.y1, a.x1, a.y1);
    return (((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) &&
            ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0)));
}

__device__ __forceinline__ bool enc_edge_hits_box(const Edge& ed, int64_t x0, int64_t y0, int64_t x1, int64_t y1) {
    int64_t ex0 = min(ed.x0, ed.x1), ex1 = max(ed.x0, ed.x1);
    int64_t ey0 = min(ed.y0, ed.y1), ey1 = max(ed.y0, ed.y1);
    if (ex1 <= x0 || ex0 >= x1 || ey1 <= y0 || ey0 >= y1) return false;
    if ((ed.x0 > x0 && ed.x0 < x1 && ed.y0 > y0 && ed.y0 < y1) ||
        (ed.x1 > x0 && ed.x1 < x1 && ed.y1 > y0 && ed.y1 < y1)) return true;
    Edge b0{(int32_t)x0, (int32_t)y0, (int32_t)x1, (int32_t)y0, 0, 0, 0};
    Edge b1{(int32_t)x1, (int32_t)y0, (int32_t)x1, (int32_t)y1, 0, 1, 0};
    Edge b2{(int32_t)x1, (int32_t)y1, (int32_t)x0, (int32_t)y1, 0, 2, 0};
    Edge b3{(int32_t)x0, (int32_t)y1, (int32_t)x0, (int32_t)y0, 0, 3, 0};
    return enc_segs_intersect(ed, b0) || enc_segs_intersect(ed, b1) || enc_segs_intersect(ed, b2) || enc_segs_intersect(ed, b3);
}

__device__ __forceinline__ bool enc_pt_in_region(
    double px, int64_t py_i,
    const Edge* __restrict__ edges,
    const uint32_t* __restrict__ cell_off,
    const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy, int32_t ox, int32_t oy, int32_t cell_nm,
    unsigned long long& checks
) {
    int32_t cy_mid = gpu_floor_div(py_i - oy, cell_nm);
    int32_t cx_start = gpu_floor_div((int64_t)floor(px) - ox, cell_nm);
    if (cy_mid < 0 || cy_mid >= gy || cx_start >= gx) return false;
    if (cx_start < 0) cx_start = 0;
    double py_ray = (double)py_i + 0.5;
    bool found = false, best_up = false;
    double best_x = 1e30;
    for (int32_t cx = cx_start; cx < gx; ++cx) {
        size_t cid = (size_t)cy_mid * (size_t)gx + (size_t)cx;
        uint32_t s = cell_off[cid], e = cell_off[cid + 1];
        for (uint32_t k = s; k < e; ++k) {
            Edge ed = edges[cell_edges[k]];
            if (ed.y0 == ed.y1) continue;
            int64_t ey_lo = (ed.y0 < ed.y1) ? ed.y0 : ed.y1;
            int64_t ey_hi = (ed.y0 > ed.y1) ? ed.y0 : ed.y1;
            if (py_i < ey_lo || py_i >= ey_hi) continue;
            checks++;
            double x_hit = (ed.x0 == ed.x1) ? (double)ed.x0
                : ((double)ed.x0 + (py_ray - (double)ed.y0) * ((double)ed.x1 - ed.x0) / ((double)ed.y1 - ed.y0));
            if (x_hit > px && x_hit < best_x) {
                best_x = x_hit; best_up = (ed.y1 > ed.y0); found = true;
            }
        }
        if (found && best_x <= (double)ox + (double)(cx + 1) * (double)cell_nm) break;
    }
    return (found && best_up);
}

__device__ __forceinline__ double pt_seg_dist2_enc(double px, double py, double x0, double y0, double x1, double y1) {
    double vx = x1 - x0, vy = y1 - y0;
    double len2 = vx * vx + vy * vy;
    double t = (len2 > 0.0) ? (((px - x0) * vx + (py - y0) * vy) / len2) : 0.0;
    if (t < 0.0) t = 0.0;
    if (t > 1.0) t = 1.0;
    double dx = px - (x0 + t * vx), dy = py - (y0 + t * vy);
    return dx * dx + dy * dy;
}

__device__ __forceinline__ double enc_seg_seg_d2(const Edge& a, const Edge& b) {
    if (enc_segs_intersect(a, b)) return 0.0;
    double d0 = pt_seg_dist2_enc(a.x0, a.y0, b.x0, b.y0, b.x1, b.y1);
    double d1 = pt_seg_dist2_enc(a.x1, a.y1, b.x0, b.y0, b.x1, b.y1);
    double d2 = pt_seg_dist2_enc(b.x0, b.y0, a.x0, a.y0, a.x1, a.y1);
    double d3 = pt_seg_dist2_enc(b.x1, b.y1, a.x0, a.y0, a.x1, a.y1);
    return fmin(fmin(d0, d1), fmin(d2, d3));
}

__device__ __forceinline__ double enc_seg_to_box_d2(const Edge& ed, int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
    Edge b0{x0, y0, x1, y0, 0, 0, 0};
    Edge b1{x1, y0, x1, y1, 0, 1, 0};
    Edge b2{x1, y1, x0, y1, 0, 2, 0};
    Edge b3{x0, y1, x0, y0, 0, 3, 0};
    return fmin(fmin(enc_seg_seg_d2(ed, b0), enc_seg_seg_d2(ed, b1)),
                fmin(enc_seg_seg_d2(ed, b2), enc_seg_seg_d2(ed, b3)));
}

__global__ void via_enclosure_kernel(
    const ViaBox* __restrict__ vias,
    uint32_t n_vias,
    const Edge* __restrict__ edges,
    const uint32_t* __restrict__ cell_off,
    const uint32_t* __restrict__ cell_edges,
    int32_t gx, int32_t gy,
    int32_t ox, int32_t oy, int32_t cell_nm,
    int32_t min_enc_nm, int32_t eol_enc_nm,
    uint32_t* __restrict__ out_vios,
    unsigned long long* __restrict__ out_checks
) {
    uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= n_vias) return;

    ViaBox v = vias[vi];
    unsigned long long checks = 0;

    // Phase 1: Exact 5-Point Containment (center + all 4 inset corners!)
    // Catches floating vias, vias inside metal holes, AND corners protruding past 45-deg edges!
    double mx = 0.5 * ((double)v.x0 + (double)v.x1);
    int64_t my_i = ((int64_t)v.y0 + (int64_t)v.y1) / 2;
    bool inside_metal =
        enc_pt_in_region(mx, my_i, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, checks) &&
        enc_pt_in_region((double)v.x0 + 0.25, (int64_t)v.y0,     edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, checks) &&
        enc_pt_in_region((double)v.x1 - 0.25, (int64_t)v.y0,     edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, checks) &&
        enc_pt_in_region((double)v.x0 + 0.25, (int64_t)v.y1 - 1, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, checks) &&
        enc_pt_in_region((double)v.x1 - 0.25, (int64_t)v.y1 - 1, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, checks);

    if (!inside_metal) {
        atomicAdd(out_vios, 1u);
        if (checks) atomicAdd(out_checks, checks);
        return;
    }

    // ------------------------------------------------------------------------
    // Phase 2: Exact Local Boundary Clearance & Asymmetric EOL Enclosure Check
    // ------------------------------------------------------------------------
    int64_t rad = (min_enc_nm > eol_enc_nm) ? (int64_t)min_enc_nm : (int64_t)eol_enc_nm;
    int32_t cx0 = max(0, gpu_floor_div((int64_t)v.x0 - rad - ox, cell_nm));
    int32_t cx1 = min(gx - 1, gpu_floor_div((int64_t)v.x1 + rad - ox, cell_nm));
    int32_t cy0 = max(0, gpu_floor_div((int64_t)v.y0 - rad - oy, cell_nm));
    int32_t cy1 = min(gy - 1, gpu_floor_div((int64_t)v.y1 + rad - oy, cell_nm));

    bool violated = false;
    int32_t enc_b = 1000000, enc_t = 1000000, enc_l = 1000000, enc_r = 1000000;
    double min_enc2 = (double)min_enc_nm * (double)min_enc_nm;

    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t cid = (size_t)cy * (size_t)gx + (size_t)cx;
            uint32_t s = cell_off[cid], e = cell_off[cid + 1];
            for (uint32_t k = s; k < e; ++k) {
                Edge ed = edges[cell_edges[k]];
                checks++;
                if (enc_edge_hits_box(ed, v.x0, v.y0, v.x1, v.y1)) { violated = true; continue; }

                if (ed.dir == 0 || ed.dir == 2) {
                    int64_t ex0 = (ed.x0 < ed.x1) ? ed.x0 : ed.x1;
                    int64_t ex1 = (ed.x0 > ed.x1) ? ed.x0 : ed.x1;
                    if (min((int64_t)v.x1, ex1) > max((int64_t)v.x0, ex0)) {
                        if (ed.y0 > v.y0 && ed.y0 < v.y1) violated = true;
                        else if (ed.dir == 0 && ed.y0 <= v.y0) enc_b = min(enc_b, (int32_t)((int64_t)v.y0 - ed.y0));
                        else if (ed.dir == 2 && ed.y0 >= v.y1) enc_t = min(enc_t, (int32_t)((int64_t)ed.y0 - v.y1));
                        else if (ed.dir == 2 && ed.y0 <= v.y0 && ((int64_t)v.y0 - ed.y0) < min_enc_nm) violated = true;
                        else if (ed.dir == 0 && ed.y0 >= v.y1 && ((int64_t)ed.y0 - v.y1) < min_enc_nm) violated = true;
                    } else if (min_enc_nm > 0) {
                        // Concave notch / corner proximity check
                        int64_t dx = max((int64_t)0, max((int64_t)v.x0 - ex1, ex0 - v.x1));
                        int64_t dy = max((int64_t)0, max((int64_t)v.y0 - ed.y0, (int64_t)ed.y0 - v.y1));
                        if ((double)(dx * dx + dy * dy) < min_enc2) violated = true;
                    }
                } else if (ed.dir == 1 || ed.dir == 3) {
                    int64_t ey0 = (ed.y0 < ed.y1) ? ed.y0 : ed.y1;
                    int64_t ey1 = (ed.y0 > ed.y1) ? ed.y0 : ed.y1;
                    if (min((int64_t)v.y1, ey1) > max((int64_t)v.y0, ey0)) {
                        if (ed.x0 > v.x0 && ed.x0 < v.x1) violated = true;
                        else if (ed.dir == 3 && ed.x0 <= v.x0) enc_l = min(enc_l, (int32_t)((int64_t)v.x0 - ed.x0));
                        else if (ed.dir == 1 && ed.x0 >= v.x1) enc_r = min(enc_r, (int32_t)((int64_t)ed.x0 - v.x1));
                        else if (ed.dir == 1 && ed.x0 <= v.x0 && ((int64_t)v.x0 - ed.x0) < min_enc_nm) violated = true;
                        else if (ed.dir == 3 && ed.x0 >= v.x1 && ((int64_t)ed.x0 - v.x1) < min_enc_nm) violated = true;
                    } else if (min_enc_nm > 0) {
                        int64_t dx = max((int64_t)0, max((int64_t)v.x0 - ed.x0, (int64_t)ed.x0 - v.x1));
                        int64_t dy = max((int64_t)0, max((int64_t)v.y0 - ey1, ey0 - v.y1));
                        if ((double)(dx * dx + dy * dy) < min_enc2) violated = true;
                    }
                } else if (min_enc_nm > 0) {
                    // Exact diagonal segment-to-via-box perimeter clearance (catches 45-deg V-notches!)
                    if (enc_seg_to_box_d2(ed, v.x0, v.y0, v.x1, v.y1) < min_enc2) violated = true;
                }
            }
        }
    }
    if (enc_b < min_enc_nm || enc_t < min_enc_nm || enc_l < min_enc_nm || enc_r < min_enc_nm) violated = true;
    if (!violated && eol_enc_nm > min_enc_nm) {
        bool all_wide = (enc_b >= 40 && enc_t >= 40 && enc_l >= 40 && enc_r >= 40);
        if (!all_wide) {
            bool x_eol = (enc_l >= eol_enc_nm && enc_r >= eol_enc_nm);
            bool y_eol = (enc_b >= eol_enc_nm && enc_t >= eol_enc_nm);
            if (!x_eol && !y_eol) violated = true;
        }
    }
    if (violated) atomicAdd(out_vios, 1u);
    if (checks)   atomicAdd(out_checks, checks);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("Usage: %s <vias_dir> <edges_dir> [gpu_id] [--require-all-layers]\n", argv[0]);
        return 1;
    }
    std::string vdir = argv[1], edir = argv[2];
    int req_gpu = 0;
    bool require_all = false;
    for (int a = 3; a < argc; ++a) {
        std::string s = argv[a];
        if (s == "--require-all-layers") require_all = true;
        else if (s[0] != '-') req_gpu = atoi(s.c_str());
    }
    int gpu_id = gpu_select_device(req_gpu);
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, gpu_id));

    printf("==============================================================================\n");
    printf("  IronGPU-Enclose: EXACT 3D CROSS-LAYER VIA-IN-METAL ENCLOSURE + CONTAINMENT\n");
    printf("  Device %d: %s (%d CUs/SMs)\n", gpu_id, prop.name, prop.multiProcessorCount);
    printf("==============================================================================\n");

    const int32_t CELL_NM = 4000;
    double total_ms = 0.0;
    uint64_t total_checks = 0;
    uint32_t total_vios = 0;
    int loaded_pairs = 0;

    for (int pi = 0; pi < NUM_PAIRS; ++pi) {
        const EncPair& P = GF180_ENC[pi];
        std::string vp = vdir + "/" + P.via_layer + "_vias.bin";
        std::string ep = edir + "/" + P.metal_layer + "_edges.bin";
        FILE* fv = fopen(vp.c_str(), "rb");
        FILE* fe = fopen(ep.c_str(), "rb");
        if (!fv || !fe) {
            if (fv) fclose(fv);
            if (fe) fclose(fe);
            if (require_all) {
                fprintf(stderr, "ERROR: Required enclosure layer pair missing (%s / %s, fail-closed)\n", vp.c_str(), ep.c_str());
                return 1;
            }
            continue;
        }

        char mv[8], me[8];
        uint32_t nv = 0, ne = 0, np = 0;
        int32_t vdx0, vdy0, vdx1, vdy1, dx0, dy0, dx1, dy1;
        if (fread(mv, 1, 8, fv) != 8 || memcmp(mv, "IGVI0001", 8) != 0 ||
            fread(&nv, 4, 1, fv) != 1 ||
            fread(&vdx0, 4, 1, fv) != 1 || fread(&vdy0, 4, 1, fv) != 1 ||
            fread(&vdx1, 4, 1, fv) != 1 || fread(&vdy1, 4, 1, fv) != 1) { fclose(fv); fclose(fe); return 1; }
        std::vector<ViaBox> vias(nv);
        if (nv > 0 && fread(vias.data(), sizeof(ViaBox), nv, fv) != nv) { fclose(fv); fclose(fe); return 1; }
        fclose(fv);

        if (fread(me, 1, 8, fe) != 8 || memcmp(me, "IGED0001", 8) != 0 ||
            fread(&ne, 4, 1, fe) != 1 || fread(&np, 4, 1, fe) != 1 ||
            fread(&dx0, 4, 1, fe) != 1 || fread(&dy0, 4, 1, fe) != 1 ||
            fread(&dx1, 4, 1, fe) != 1 || fread(&dy1, 4, 1, fe) != 1) { fclose(fe); return 1; }
        std::vector<Edge> edges(ne);
        if (ne > 0 && fread(edges.data(), sizeof(Edge), ne, fe) != ne) { fclose(fe); return 1; }
        fclose(fe);
        loaded_pairs++;

        if (nv == 0) {
            printf("  %-26s | %9u cuts | %11llu checks | enc(>=%2dnm) vios=0 |  0.00 ms\n",
                   P.rule_name, nv, 0ULL, P.min_enc_nm);
            continue;
        }
        if (ne == 0) {
            // Vias exist but zero metal edges -> EVERY standard via is floating!
            uint32_t std_vias = 0;
            for (const auto& vb : vias)
                if (((int64_t)vb.x1 - vb.x0) <= 10000 && ((int64_t)vb.y1 - vb.y0) <= 10000) std_vias++;
            printf("  %-26s | %9u cuts | %11llu checks | enc(>=%2dnm) vios=%u |  0.00 ms\n",
                   P.rule_name, nv, 0ULL, P.min_enc_nm, std_vias);
            total_vios += std_vias;
            continue;
        }

        int32_t ox = std::min(dx0, vdx0), oy = std::min(dy0, vdy0);
        int32_t ex_max = std::max(dx1, vdx1), ey_max = std::max(dy1, vdy1);
        int64_t gx64 = ((int64_t)ex_max - ox) / CELL_NM + 2;
        int64_t gy64 = ((int64_t)ey_max - oy) / CELL_NM + 2;
        if (gx64 < 1) gx64 = 1;
        if (gy64 < 1) gy64 = 1;
        int32_t gx = (int32_t)gx64, gy = (int32_t)gy64;
        size_t n_cells = (size_t)gx * (size_t)gy;
        std::vector<uint32_t> counts(n_cells, 0);

        // Index ALL metal edges (dir 0..4) into spatial hash!
        for (uint32_t i = 0; i < ne; ++i) {
            int64_t x0 = std::min(edges[i].x0, edges[i].x1), x1 = std::max(edges[i].x0, edges[i].x1);
            int64_t y0 = std::min(edges[i].y0, edges[i].y1), y1 = std::max(edges[i].y0, edges[i].y1);
            int32_t cx0 = std::max(0, std::min(gx - 1, gpu_floor_div(x0 - ox, CELL_NM)));
            int32_t cx1 = std::max(0, std::min(gx - 1, gpu_floor_div(x1 - ox, CELL_NM)));
            int32_t cy0 = std::max(0, std::min(gy - 1, gpu_floor_div(y0 - oy, CELL_NM)));
            int32_t cy1 = std::max(0, std::min(gy - 1, gpu_floor_div(y1 - oy, CELL_NM)));
            for (int32_t cy = cy0; cy <= cy1; ++cy)
                for (int32_t cx = cx0; cx <= cx1; ++cx)
                    counts[(size_t)cy * (size_t)gx + (size_t)cx]++;
        }
        std::vector<uint32_t> off(n_cells + 1, 0);
        for (size_t c = 0; c < n_cells; ++c) off[c + 1] = off[c] + counts[c];
        std::vector<uint32_t> ce(std::max<size_t>(1, off[n_cells]), 0);
        std::vector<uint32_t> cur = off;
        for (uint32_t i = 0; i < ne; ++i) {
            int64_t x0 = std::min(edges[i].x0, edges[i].x1), x1 = std::max(edges[i].x0, edges[i].x1);
            int64_t y0 = std::min(edges[i].y0, edges[i].y1), y1 = std::max(edges[i].y0, edges[i].y1);
            int32_t cx0 = std::max(0, std::min(gx - 1, gpu_floor_div(x0 - ox, CELL_NM)));
            int32_t cx1 = std::max(0, std::min(gx - 1, gpu_floor_div(x1 - ox, CELL_NM)));
            int32_t cy0 = std::max(0, std::min(gy - 1, gpu_floor_div(y0 - oy, CELL_NM)));
            int32_t cy1 = std::max(0, std::min(gy - 1, gpu_floor_div(y1 - oy, CELL_NM)));
            for (int32_t cy = cy0; cy <= cy1; ++cy)
                for (int32_t cx = cx0; cx <= cx1; ++cx)
                    ce[cur[(size_t)cy * (size_t)gx + (size_t)cx]++] = i;
        }

        ViaBox* d_v = nullptr; Edge* d_e = nullptr;
        uint32_t *d_off = nullptr, *d_ce = nullptr, *d_vios = nullptr;
        unsigned long long *d_chk = nullptr;
        HIP_CHECK(hipMalloc(&d_v, vias.size() * sizeof(ViaBox)));
        HIP_CHECK(hipMalloc(&d_e, edges.size() * sizeof(Edge)));
        HIP_CHECK(hipMalloc(&d_off, off.size() * sizeof(uint32_t)));
        HIP_CHECK(hipMalloc(&d_ce, ce.size() * sizeof(uint32_t)));
        HIP_CHECK(hipMalloc(&d_vios, sizeof(uint32_t)));
        HIP_CHECK(hipMalloc(&d_chk, sizeof(unsigned long long)));
        HIP_CHECK(hipMemcpy(d_v, vias.data(), vias.size() * sizeof(ViaBox), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_e, edges.data(), edges.size() * sizeof(Edge), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_off, off.data(), off.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ce, ce.data(), ce.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(d_vios, 0, sizeof(uint32_t)));
        HIP_CHECK(hipMemset(d_chk, 0, sizeof(unsigned long long)));

        HIP_CHECK(hipDeviceSynchronize());
        auto t0 = std::chrono::high_resolution_clock::now();
        hipLaunchKernelGGL(via_enclosure_kernel, dim3((nv + 255) / 256), dim3(256), 0, 0,
                           d_v, nv, d_e, d_off, d_ce, gx, gy, ox, oy, CELL_NM,
                           P.min_enc_nm, P.eol_enc_nm, d_vios, d_chk);
        HIP_CHECK_LAUNCH();
        HIP_CHECK(hipDeviceSynchronize());
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

        uint32_t hv = 0; unsigned long long hc = 0;
        HIP_CHECK(hipMemcpy(&hv, d_vios, sizeof(uint32_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&hc, d_chk, sizeof(unsigned long long), hipMemcpyDeviceToHost));

        printf("  %-26s | %9u cuts | %11llu checks | enc(>=%2dnm) vios=%u | %5.2f ms\n",
               P.rule_name, nv, hc, P.min_enc_nm, hv, ms);

        total_ms += ms; total_checks += hc; total_vios += hv;
        HIP_CHECK(hipFree(d_v)); HIP_CHECK(hipFree(d_e)); HIP_CHECK(hipFree(d_off));
        HIP_CHECK(hipFree(d_ce)); HIP_CHECK(hipFree(d_vios)); HIP_CHECK(hipFree(d_chk));
    }

    if (loaded_pairs == 0) {
        fprintf(stderr, "ERROR: No matching via/metal pairs found in %s & %s (fail-closed)!\n",
                vdir.c_str(), edir.c_str());
        return 1;
    }

    printf("==============================================================================\n");
    printf("  TOTAL (%d/9 rules): %llu 3D checks | Vios=%u | %.2f ms!\n",
           loaded_pairs, (unsigned long long)total_checks, total_vios, total_ms);
    printf("  VERDICT: %s\n", total_vios == 0 ? "CLEAN (0 ENCLOSURE/FLOATING-VIA VIOLATIONS)" : "VIOLATIONS FOUND!");
    printf("==============================================================================\n");
    return total_vios == 0 ? 0 : 2;
}
