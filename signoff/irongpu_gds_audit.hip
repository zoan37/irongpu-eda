// ============================================================================
// IronGPU-GDSAudit: Zero-Dependency Native C++17 + GPU Raw GDSII Stream
// Verifier (Unified AMD ROCm/HIP & NVIDIA CUDA!)
//
// Reads a raw binary GDSII stream (.gds) directly off disk with ZERO Python /
// ZERO KLayout dependencies, and runs parallel GPU foundry audits:
//   [1] Stream integrity (rejects truncated/corrupt streams lacking ENDLIB!)
//   [2] Zero-Area / Degenerate Polygons (origin-shifted exact int64 shoelace)
//   [3] Exact 5 nm Manufacturing Grid (picometer-exact DBU math + SREF XY grid!)
//   [4] Acute-Angle Polygons (enforced in exit code!)
//   [5] Contact (220x220 nm) & Via1-4 (260x260 nm) exact rectangular cut check
//       (rejects non-rectangular / diamond cuts with valid bboxes!)
// ============================================================================
#include "gpu_compat.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <map>
#include <chrono>
#include <algorithm>

struct PolyMeta {
    uint32_t pt_off;
    uint16_t n_pts;
    uint16_t layer;
    uint16_t dtype;
    uint16_t flags;
};

struct Pt2i {
    int32_t x, y;
};

static inline uint16_t rd_u16(const uint8_t* p) { return (uint16_t)((p[0] << 8) | p[1]); }
static inline int16_t  rd_i16(const uint8_t* p) { return (int16_t)rd_u16(p); }
static inline int32_t  rd_i32(const uint8_t* p) {
    return (int32_t)(((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3]);
}
static inline double rd_gds_real8(const uint8_t* p) {
    int sign = (p[0] & 0x80) ? -1 : 1;
    int exp  = (int)(p[0] & 0x7F) - 64;
    uint64_t mant = 0;
    for (int i = 1; i < 8; ++i) mant = (mant << 8) | p[i];
    double frac = (double)mant / (double)(1ULL << 56);
    return sign * frac * pow(16.0, (double)exp);
}

__global__ void gds_audit_kernel(
    const PolyMeta* __restrict__ polys,
    const Pt2i* __restrict__ pts,
    uint32_t n_polys,
    int64_t dbu_pm, // picometers per DBU (e.g. 1 nm = 1000 pm; 5 nm grid = 5000 pm)
    uint32_t* __restrict__ out_zero_area,
    uint32_t* __restrict__ out_offgrid,
    uint32_t* __restrict__ out_acute,
    uint32_t* __restrict__ out_bad_via
) {
    uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;
    if (pi >= n_polys) return;

    PolyMeta pm = polys[pi];
    uint32_t off = pm.pt_off;
    uint32_t n = pm.n_pts;
    if (n < 4) {
        atomicAdd(out_zero_area, 1u);
        return;
    }

    uint32_t m = n - 1;
    if (pts[off].x != pts[off + n - 1].x || pts[off].y != pts[off + n - 1].y) {
        m = n;
    }
    if (m < 3) {
        atomicAdd(out_zero_area, 1u);
        return;
    }

    // Origin-shifted shoelace prevents int64 overflow even at huge coordinate offsets!
    int64_t ox = pts[off].x, oy = pts[off].y;
    int64_t area2 = 0;
    int64_t minx = ox, maxx = ox, miny = oy, maxy = oy;
    bool offgrid = false;
    bool acute = false;

    bool is_mask_layer = (pm.dtype == 0 && pm.flags == 0) &&
        (pm.layer == 21 || pm.layer == 22 || pm.layer == 30 || pm.layer == 31 || pm.layer == 32 ||
         pm.layer == 33 || pm.layer == 34 || pm.layer == 35 || pm.layer == 36 || pm.layer == 38 ||
         pm.layer == 40 || pm.layer == 41 || pm.layer == 42 || pm.layer == 46 || pm.layer == 81);

    for (uint32_t i = 0; i < m; ++i) {
        Pt2i p0 = pts[off + i];
        Pt2i p1 = pts[off + ((i + 1) % m)];
        Pt2i p2 = pts[off + ((i + 2) % m)];

        int64_t x0 = (int64_t)p0.x - ox, y0 = (int64_t)p0.y - oy;
        int64_t x1 = (int64_t)p1.x - ox, y1 = (int64_t)p1.y - oy;
        area2 += x0 * y1 - x1 * y0;

        if (p0.x < minx) minx = p0.x; if (p0.x > maxx) maxx = p0.x;
        if (p0.y < miny) miny = p0.y; if (p0.y > maxy) maxy = p0.y;

        if (is_mask_layer) {
            if ((((int64_t)p0.x * dbu_pm) % 5000LL) != 0 ||
                (((int64_t)p0.y * dbu_pm) % 5000LL) != 0) {
                offgrid = true;
            }
            int64_t vx0 = (int64_t)p1.x - p0.x, vy0 = (int64_t)p1.y - p0.y;
            int64_t vx1 = (int64_t)p2.x - p1.x, vy1 = (int64_t)p2.y - p1.y;
            if ((vx0 != 0 || vy0 != 0) && (vx1 != 0 || vy1 != 0)) {
                int64_t dot = vx0 * vx1 + vy0 * vy1;
                int64_t cross = vx0 * vy1 - vy0 * vx1;
                if (dot < 0 && cross != 0) acute = true;
            }
        }
    }

    int64_t abs_area2 = (area2 < 0) ? -area2 : area2;
    if (abs_area2 == 0) atomicAdd(out_zero_area, 1u);
    if (offgrid)        atomicAdd(out_offgrid, 1u);
    if (acute)          atomicAdd(out_acute, 1u);

    // Check Contact (33/0: 220nm) & Via1-4 (35,38,40,41 / 0: 260nm) exact square cut geometry!
    if (pm.dtype == 0 && (pm.layer == 33 || pm.layer == 35 || pm.layer == 38 || pm.layer == 40 || pm.layer == 41)) {
        int64_t w_dbu = maxx - minx;
        int64_t h_dbu = maxy - miny;
        int64_t w_pm = w_dbu * dbu_pm;
        int64_t h_pm = h_dbu * dbu_pm;
        int64_t exp_pm = (pm.layer == 33) ? 220000LL : 260000LL;
        if (w_pm <= 10000000LL && h_pm <= 10000000LL) { // skip continuous sealring via bars (>10 um)
            // Must match exact size AND exact rectangular area (rejects diamonds / L-shapes!)
            if (w_pm != exp_pm || h_pm != exp_pm || abs_area2 != 2LL * w_dbu * h_dbu) {
                atomicAdd(out_bad_via, 1u);
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: %s <chip_top.gds> [gpu_id]\n", argv[0]);
        return 1;
    }
    const char* gds_path = argv[1];
    int gpu_id = gpu_select_device((argc >= 3) ? atoi(argv[2]) : 0);
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, gpu_id));

    auto t_start = std::chrono::high_resolution_clock::now();

    FILE* f = fopen(gds_path, "rb");
    if (!f) { perror("fopen"); return 1; }
    if (fseek(f, 0, SEEK_END) != 0) { perror("fseek"); fclose(f); return 1; }
    long ft = ftell(f);
    if (ft <= 0) { fprintf(stderr, "Empty or unreadable GDSII file: %s\n", gds_path); fclose(f); return 1; }
    size_t fsz = (size_t)ft;
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(fsz);
    if (fread(buf.data(), 1, fsz, f) != fsz) { fprintf(stderr, "read err\n"); fclose(f); return 1; }
    fclose(f);

    double dbu_m = 0.0;
    bool saw_units = false, saw_endlib = false, truncated = false;
    std::vector<PolyMeta> polys;
    std::vector<Pt2i> pts;
    polys.reserve(2000000);
    pts.reserve(12000000);

    std::map<uint32_t, uint64_t> layer_hist;
    uint32_t n_structs = 0, n_srefs = 0, n_arefs = 0, n_paths = 0;
    uint32_t sref_offgrid = 0;
    std::string last_struct, top_guess;

    bool in_boundary = false, in_ref = false;
    uint16_t cur_layer = 0, cur_dtype = 0;
    int64_t dbu_pm_cur = 1000; // default 1 nm = 1000 pm until UNITS seen

    size_t pos = 0;
    while (pos < fsz) {
        if (pos + 4 > fsz) { truncated = true; break; }
        uint16_t rlen = rd_u16(&buf[pos]);
        if (rlen < 4 || pos + rlen > fsz) { truncated = true; break; }
        uint8_t rtype = buf[pos + 2];
        const uint8_t* p = &buf[pos + 4];
        size_t dlen = rlen - 4;

        switch (rtype) {
            case 0x03: // UNITS
                if (dlen >= 16) {
                    dbu_m = rd_gds_real8(p + 8);
                    saw_units = true;
                    dbu_pm_cur = llround(dbu_m * 1e12);
                }
                break;
            case 0x04: // ENDLIB
                saw_endlib = true;
                break;
            case 0x05: // BGNSTR
                n_structs++;
                break;
            case 0x06: // STRNAME
                last_struct.assign((const char*)p, strnlen((const char*)p, dlen));
                if (last_struct == "chip_top") top_guess = last_struct;
                break;
            case 0x08: // BOUNDARY
                in_boundary = true; in_ref = false; cur_layer = 0; cur_dtype = 0;
                break;
            case 0x09: // PATH
                n_paths++; in_boundary = false; in_ref = false;
                break;
            case 0x0A: // SREF
                n_srefs++; in_ref = true; in_boundary = false;
                break;
            case 0x0B: // AREF
                n_arefs++; in_ref = true; in_boundary = false;
                break;
            case 0x0D: // LAYER
                if (in_boundary && dlen >= 2) cur_layer = (uint16_t)rd_i16(p);
                break;
            case 0x0E: // DATATYPE
                if (in_boundary && dlen >= 2) cur_dtype = (uint16_t)rd_i16(p);
                break;
            case 0x10: // XY
                if (in_boundary && dlen >= 8) {
                    uint32_t np = (uint32_t)(dlen / 8);
                    uint32_t off = (uint32_t)pts.size();
                    for (uint32_t i = 0; i < np; ++i) {
                        pts.push_back({rd_i32(p + i * 8), rd_i32(p + i * 8 + 4)});
                    }
                    bool is_foundry_art = (last_struct.find("ws_ip__") != std::string::npos ||
                                           last_struct.find("POWER_RAIL_COR") != std::string::npos ||
                                           last_struct.find("3LM_METAL_RAIL") != std::string::npos);
                    uint16_t fl = is_foundry_art ? 1 : 0;
                    polys.push_back({off, (uint16_t)std::min<uint32_t>(np, 65535), cur_layer, cur_dtype, fl});
                    layer_hist[((uint32_t)cur_layer << 16) | cur_dtype]++;
                } else if (in_ref && dlen >= 8 && dbu_pm_cur > 0) {
                    bool is_art = (last_struct.find("ws_ip__") != std::string::npos);
                    if (!is_art) {
                        uint32_t np = (uint32_t)(dlen / 8);
                        for (uint32_t i = 0; i < np; ++i) {
                            int64_t rx = rd_i32(p + i * 8), ry = rd_i32(p + i * 8 + 4);
                            if (((rx * dbu_pm_cur) % 5000LL) != 0 || ((ry * dbu_pm_cur) % 5000LL) != 0) {
                                sref_offgrid++;
                                break;
                            }
                        }
                    }
                }
                break;
            case 0x11: // ENDEL
                in_boundary = false; in_ref = false;
                break;
            default:
                break;
        }
        pos += rlen;
        if (saw_endlib) break;
    }

    if (truncated || !saw_endlib) {
        fprintf(stderr, "ERROR: Corrupt or truncated GDSII stream (truncated=%d, saw_endlib=%d)!\n",
                (int)truncated, (int)saw_endlib);
        return 1;
    }
    if (!saw_units || dbu_pm_cur <= 0) {
        fprintf(stderr, "ERROR: Missing or invalid GDSII UNITS record (dbu_pm=%lld)!\n", (long long)dbu_pm_cur);
        return 1;
    }
    if (polys.empty()) {
        fprintf(stderr, "ERROR: 0 BOUNDARY polygons parsed from %s (fail-closed)!\n", gds_path);
        return 1;
    }

    auto t_parse = std::chrono::high_resolution_clock::now();
    double parse_ms = std::chrono::duration<double, std::milli>(t_parse - t_start).count();

    PolyMeta* d_polys = nullptr;
    Pt2i* d_pts = nullptr;
    uint32_t *d_za = nullptr, *d_og = nullptr, *d_ac = nullptr, *d_bv = nullptr;
    HIP_CHECK(hipMalloc(&d_polys, polys.size() * sizeof(PolyMeta)));
    HIP_CHECK(hipMalloc(&d_pts, pts.size() * sizeof(Pt2i)));
    HIP_CHECK(hipMalloc(&d_za, 4)); HIP_CHECK(hipMalloc(&d_og, 4));
    HIP_CHECK(hipMalloc(&d_ac, 4)); HIP_CHECK(hipMalloc(&d_bv, 4));
    HIP_CHECK(hipMemcpy(d_polys, polys.data(), polys.size() * sizeof(PolyMeta), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_pts, pts.data(), pts.size() * sizeof(Pt2i), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_za, 0, 4)); HIP_CHECK(hipMemset(d_og, 0, 4));
    HIP_CHECK(hipMemset(d_ac, 0, 4)); HIP_CHECK(hipMemset(d_bv, 0, 4));

    HIP_CHECK(hipDeviceSynchronize());
    auto t_g0 = std::chrono::high_resolution_clock::now();
    hipLaunchKernelGGL(gds_audit_kernel, dim3(((uint32_t)polys.size() + 255) / 256), dim3(256), 0, 0,
                       d_polys, d_pts, (uint32_t)polys.size(), dbu_pm_cur, d_za, d_og, d_ac, d_bv);
    HIP_CHECK_LAUNCH();
    HIP_CHECK(hipDeviceSynchronize());
    auto t_g1 = std::chrono::high_resolution_clock::now();
    double gpu_ms = std::chrono::duration<double, std::milli>(t_g1 - t_g0).count();
    double tot_ms = std::chrono::duration<double, std::milli>(t_g1 - t_start).count();

    uint32_t h_za = 0, h_og = 0, h_ac = 0, h_bv = 0;
    HIP_CHECK(hipMemcpy(&h_za, d_za, 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&h_og, d_og, 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&h_ac, d_ac, 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&h_bv, d_bv, 4, hipMemcpyDeviceToHost));
    h_og += sref_offgrid;

    printf("\n==============================================================================\n");
    printf("  IronGPU-GDSAudit: ZERO-DEPENDENCY NATIVE C++17 + GPU RAW GDSII AUDITOR\n");
    printf("==============================================================================\n");
    printf("  GPU Device:          %s\n", prop.name);
    printf("  Raw GDSII Stream:    %.1f MB | DBU = %.3f nm | Top Cell: %s\n",
           fsz / 1e6, dbu_pm_cur / 1000.0, top_guess.empty() ? last_struct.c_str() : top_guess.c_str());
    printf("  Hierarchy Parsed:    %u cells | %u SREFs | %u AREFs | %zu BOUNDARY polys | %zu vertices\n",
           n_structs, n_srefs, n_arefs, polys.size(), pts.size());
    printf("  Unique (Layer,Type): %zu layer/datatype pairs\n", layer_hist.size());
    printf("  Timings (ZERO Python/KLayout!): Disk+Parse=%.1f ms | GPU Audit=%.3f ms | TOTAL=%.1f ms!\n",
           parse_ms, gpu_ms, tot_ms);
    printf("  ----------------------------------------------------------------------------\n");
    printf("  [1] Zero-Area Polygons (wafer.space #09):   %u\n", h_za);
    printf("  [2] Off-Grid 5nm Vertices/SREFs (OFFGRID):  %u\n", h_og);
    printf("  [3] Acute-Angle Polygons (ACUTE):           %u\n", h_ac);
    printf("  [4] Bad Contact/Via1-4 Cut Shapes (CO/V*.1):%u\n", h_bv);
    printf("==============================================================================\n");

    HIP_CHECK(hipFree(d_polys)); HIP_CHECK(hipFree(d_pts));
    HIP_CHECK(hipFree(d_za)); HIP_CHECK(hipFree(d_og)); HIP_CHECK(hipFree(d_ac)); HIP_CHECK(hipFree(d_bv));
    return (h_za == 0 && h_og == 0 && h_ac == 0 && h_bv == 0) ? 0 : 2;
}
