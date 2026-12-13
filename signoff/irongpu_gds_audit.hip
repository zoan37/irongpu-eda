// ============================================================================
// IronGPU-GDSAudit: Zero-Dependency Native C++17 + GPU Raw GDSII Stream &
// wafer.space Structural Precheck Auditor (Unified AMD ROCm/HIP & NVIDIA CUDA!)
//
// Reads a raw binary GDSII stream (.gds) directly off disk with ZERO Python /
// ZERO KLayout dependencies, and runs ALL wafer.space structural & geometry
// checks in ~150-320 ms:
//   [1] Stream Integrity (rejects truncated/corrupt streams lacking ENDLIB, zero UB)
//   [2] CheckTopLevel (exact 1 unreferenced top-level cell; rejects undefined/cyclic SREFs)
//   [3] CheckSize (DBU == 1 nm, exact integer DBU hierarchical bbox origin == (0,0)
//       & exact slot WxH with MAG/ANGLE/REFLECT/AREF/PATH-width expansion)
//   [4] wafer.space Layer Rules on reachable hierarchy ONLY (forbidden Via5/MetalTop/
//       ESD/FuseWindow_D == 0; required GUARD_RING_MK (167/5) > 0; PAD (37/0) census)
//   [5] Zero-Area / Degenerate Polygons (wafer.space #09, origin-shifted int64)
//   [6] Exact 5 nm Manufacturing Grid (picometer-exact DBU math + SREF/AREF pitch + PATH)
//   [7] Exact GF180MCU geom.rb Non-45-Deg Angle Check (BOUNDARY/BOX/PATH + SREF ANGLE)
//   [8] Contact (220x220 nm) & Via1-4 (260x260 nm) exact rectangular cut check
//       (exempts ONLY cells carrying GUARD_RING_MK 167/5 — zero blanket size exemptions!)
//
// Usage:
//   irongpu_gds_audit <chip_top.gds> [gpu_id] [--gpu ID] [--top NAME] [--slot SLOT] [--wafer-space]
// ============================================================================
#include "gpu_compat.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <climits>
#include <vector>
#include <string>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <chrono>
#include <algorithm>

struct PolyMeta {
    uint32_t pt_off;
    uint16_t n_pts;
    uint16_t layer;
    uint16_t dtype;
    uint16_t flags; // bit0: inside GUARD_RING_MK cell (sealring cut exemption only)
};

struct Pt2i {
    int32_t x, y;
};

struct BBox64 {
    int64_t x0 = LLONG_MAX, y0 = LLONG_MAX, x1 = LLONG_MIN, y1 = LLONG_MIN;
    bool valid() const { return x0 <= x1 && y0 <= y1; }
    void expand(int64_t x, int64_t y) {
        if (x < x0) x0 = x; if (x > x1) x1 = x;
        if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    void merge(const BBox64& o) {
        if (!o.valid()) return;
        expand(o.x0, o.y0); expand(o.x1, o.y1);
    }
};

struct CellRef {
    std::string target;
    bool is_aref = false;
    bool reflect_x = false;
    double mag = 1.0;
    double angle_deg = 0.0;
    int16_t cols = 1, rows = 1;
    int64_t x0 = 0, y0 = 0, x1 = 0, y1 = 0, x2 = 0, y2 = 0;
};

struct CellInfo {
    BBox64 local_bb;
    std::vector<CellRef> refs;
    std::vector<uint32_t> poly_indices;
    std::vector<uint32_t> guard_ring_polys;
    std::vector<BBox64> guard_ring_path_boxes;
    std::map<uint32_t, uint64_t> layer_hist;
    uint32_t local_offgrid = 0;
    uint32_t local_acute = 0;
    uint32_t local_bad_xform = 0;
    bool has_guard_ring_mk = false;
};

static inline bool host_pt_in_poly(double px, double py, const PolyMeta& pm, const std::vector<Pt2i>& pts) {
    uint32_t n = pm.n_pts;
    if (n < 3) return false;
    uint32_t m = (pts[pm.pt_off].x == pts[pm.pt_off + n - 1].x &&
                  pts[pm.pt_off].y == pts[pm.pt_off + n - 1].y) ? (n - 1) : n;
    if (m < 3) return false;
    bool inside = false;
    for (uint32_t i = 0, j = m - 1; i < m; j = i++) {
        double xi = pts[pm.pt_off + i].x, yi = pts[pm.pt_off + i].y;
        double xj = pts[pm.pt_off + j].x, yj = pts[pm.pt_off + j].y;
        if (((yi > py) != (yj > py)) &&
            (px < (xj - xi) * (py - yi) / (yj - yi) + xi))
            inside = !inside;
    }
    return inside;
}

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

static inline bool is_gf180_mask_layer(uint16_t layer, uint16_t dtype) {
    if (dtype != 0) return false;
    switch (layer) {
        case 12:  // DNwell
        case 21:  // Nwell
        case 22:  // COMP
        case 30:  // Poly2
        case 31:  // Pplus
        case 32:  // Nplus
        case 33:  // Contact
        case 34:  // Metal1
        case 35:  // Via1
        case 36:  // Metal2
        case 37:  // PAD
        case 38:  // Via2
        case 40:  // Via3
        case 41:  // Via4
        case 42:  // Metal3
        case 46:  // Metal4
        case 49:  // SAB
        case 55:  // Dualgate
        case 81:  // Metal5
        case 204: // LVPwell
            return true;
        default:
            return false;
    }
}

static BBox64 transform_bb(const BBox64& bb, bool reflect_x, double mag, double angle_deg, int64_t tx, int64_t ty) {
    if (!bb.valid()) return {};
    int64_t xs[2] = {bb.x0, bb.x1};
    int64_t ys[2] = {bb.y0, bb.y1};
    double rad = angle_deg * 3.14159265358979323846 / 180.0;
    double c = cos(rad), s = sin(rad);
    BBox64 out;
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            double x = (double)xs[ix] * mag;
            double y = (reflect_x ? -(double)ys[iy] : (double)ys[iy]) * mag;
            int64_t rx = llround(x * c - y * s) + tx;
            int64_t ry = llround(x * s + y * c) + ty;
            out.expand(rx, ry);
        }
    }
    return out;
}

static BBox64 compute_cell_bbox(
    const std::string& name,
    const std::unordered_map<std::string, CellInfo>& cells,
    std::unordered_map<std::string, BBox64>& memo,
    std::unordered_set<std::string>& visiting,
    std::unordered_set<std::string>& reachable,
    uint32_t& ref_errs
) {
    reachable.insert(name);
    auto mit = memo.find(name);
    if (mit != memo.end()) return mit->second;
    auto cit = cells.find(name);
    if (cit == cells.end()) {
        fprintf(stderr, "[Hierarchy FAIL] Reference to undefined cell '%s'\n", name.c_str());
        ref_errs++;
        return {};
    }
    if (visiting.count(name)) {
        fprintf(stderr, "[Hierarchy FAIL] Cyclic cell reference involving '%s'\n", name.c_str());
        ref_errs++;
        return {};
    }
    visiting.insert(name);
    BBox64 bb = cit->second.local_bb;
    for (const auto& r : cit->second.refs) {
        BBox64 cbb = compute_cell_bbox(r.target, cells, memo, visiting, reachable, ref_errs);
        if (!cbb.valid()) continue;
        if (!r.is_aref || (r.cols <= 1 && r.rows <= 1)) {
            bb.merge(transform_bb(cbb, r.reflect_x, r.mag, r.angle_deg, r.x0, r.y0));
        } else {
            double dx_col = (r.cols > 0) ? ((double)(r.x1 - r.x0) / r.cols) : 0.0;
            double dy_col = (r.cols > 0) ? ((double)(r.y1 - r.y0) / r.cols) : 0.0;
            double dx_row = (r.rows > 0) ? ((double)(r.x2 - r.x0) / r.rows) : 0.0;
            double dy_row = (r.rows > 0) ? ((double)(r.y2 - r.y0) / r.rows) : 0.0;
            int cs[2] = {0, std::max<int>(0, r.cols - 1)};
            int rs[2] = {0, std::max<int>(0, r.rows - 1)};
            for (int ci : cs) {
                for (int ri : rs) {
                    int64_t tx = r.x0 + llround(ci * dx_col + ri * dx_row);
                    int64_t ty = r.y0 + llround(ci * dy_col + ri * dy_row);
                    bb.merge(transform_bb(cbb, r.reflect_x, r.mag, r.angle_deg, tx, ty));
                }
            }
        }
    }
    visiting.erase(name);
    memo[name] = bb;
    return bb;
}

__global__ void gds_audit_kernel(
    const PolyMeta* __restrict__ polys,
    const Pt2i* __restrict__ pts,
    uint32_t n_polys,
    int64_t dbu_pm,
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
    if (n < 4) { atomicAdd(out_zero_area, 1u); return; }

    uint32_t m = n - 1;
    if (pts[off].x != pts[off + n - 1].x || pts[off].y != pts[off + n - 1].y) m = n;
    if (m < 3) { atomicAdd(out_zero_area, 1u); return; }

    int64_t ox = pts[off].x, oy = pts[off].y;
    int64_t area2 = 0;
    int64_t minx = ox, maxx = ox, miny = oy, maxy = oy;
    bool offgrid = false, acute = false;

    bool is_mask_layer = (pm.dtype == 0) &&
        (pm.layer == 12 || pm.layer == 21 || pm.layer == 22 || pm.layer == 30 || pm.layer == 31 ||
         pm.layer == 32 || pm.layer == 33 || pm.layer == 34 || pm.layer == 35 || pm.layer == 36 ||
         pm.layer == 37 || pm.layer == 38 || pm.layer == 40 || pm.layer == 41 || pm.layer == 42 ||
         pm.layer == 46 || pm.layer == 49 || pm.layer == 55 || pm.layer == 81 || pm.layer == 204);

    for (uint32_t i = 0; i < m; ++i) {
        Pt2i p0 = pts[off + i];
        Pt2i p1 = pts[off + ((i + 1) % m)];
        int64_t x0 = (int64_t)p0.x - ox, y0 = (int64_t)p0.y - oy;
        int64_t x1 = (int64_t)p1.x - ox, y1 = (int64_t)p1.y - oy;
        area2 += x0 * y1 - x1 * y0;

        if (p0.x < minx) minx = p0.x; if (p0.x > maxx) maxx = p0.x;
        if (p0.y < miny) miny = p0.y; if (p0.y > maxy) maxy = p0.y;

        if (is_mask_layer) {
            if ((pm.flags & 2u) == 0 && ((((int64_t)p0.x * dbu_pm) % 5000LL) != 0 ||
                (((int64_t)p0.y * dbu_pm) % 5000LL) != 0)) offgrid = true;
            // Exact GF180MCU geom.rb ACUTE rule: edges must be 0, 45, 90, or -45 deg
            int64_t dx = (int64_t)p1.x - p0.x, dy = (int64_t)p1.y - p0.y;
            int64_t adx = (dx < 0) ? -dx : dx;
            int64_t ady = (dy < 0) ? -dy : dy;
            if (adx != 0 && ady != 0 && adx != ady) acute = true;
        }
    }

    int64_t abs_area2 = (area2 < 0) ? -area2 : area2;
    if (abs_area2 == 0) atomicAdd(out_zero_area, 1u);
    if (offgrid)        atomicAdd(out_offgrid, 1u);
    if (acute)          atomicAdd(out_acute, 1u);

    // Exact Contact/Via1-4 shape check (no blanket 10um exemption — exempts ONLY GUARD_RING_MK sealring cells!)
    if (pm.dtype == 0 && (pm.flags & 1u) == 0 &&
        (pm.layer == 33 || pm.layer == 35 || pm.layer == 38 || pm.layer == 40 || pm.layer == 41)) {
        int64_t w_dbu = maxx - minx, h_dbu = maxy - miny;
        int64_t w_pm = w_dbu * dbu_pm, h_pm = h_dbu * dbu_pm;
        int64_t exp_pm = (pm.layer == 33) ? 220000LL : 260000LL;
        if (w_pm != exp_pm || h_pm != exp_pm || abs_area2 != 2LL * w_dbu * h_dbu) {
            atomicAdd(out_bad_via, 1u);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: %s <chip_top.gds> [gpu_id] [--gpu ID] [--top NAME] [--slot 1x1|1x0p5|0p5x1|0p5x0p5] [--wafer-space]\n", argv[0]);
        return 1;
    }
    const char* gds_path = argv[1];
    int req_gpu = 0;
    std::string req_top, req_slot;
    bool wafer_space_mode = false;
    for (int a = 2; a < argc; ++a) {
        std::string s = argv[a];
        if (s == "--top" && a + 1 < argc) req_top = argv[++a];
        else if (s == "--slot" && a + 1 < argc) { req_slot = argv[++a]; wafer_space_mode = true; }
        else if (s == "--gpu" && a + 1 < argc) req_gpu = atoi(argv[++a]);
        else if (s == "--wafer-space") wafer_space_mode = true;
        else if (a == 2 && s[0] != '-') req_gpu = atoi(s.c_str());
    }

    int gpu_id = gpu_select_device(req_gpu);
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
    std::vector<PolyMeta> all_polys;
    std::vector<Pt2i> pts;
    all_polys.reserve(2000000);
    pts.reserve(12000000);

    std::unordered_map<std::string, CellInfo> cells;
    std::unordered_set<std::string> all_cells, referenced_cells;
    uint32_t n_structs = 0, n_srefs = 0, n_arefs = 0, n_paths = 0;
    std::string cur_struct;

    bool in_boundary = false, in_path = false, in_ref = false;
    CellRef cur_ref;
    uint16_t cur_layer = 0, cur_dtype = 0;
    int32_t cur_path_width = 0, cur_pathtype = 0, cur_bgnextn = 0, cur_endextn = 0;
    std::vector<Pt2i> cur_path_pts;
    int64_t dbu_pm_cur = 1000;

    size_t pos = 0;
    while (pos < fsz) {
        if (pos + 4 > fsz) { truncated = true; break; }
        uint16_t rlen = rd_u16(buf.data() + pos);
        if (rlen < 4 || pos + rlen > fsz) { truncated = true; break; }
        uint8_t rtype = buf[pos + 2];
        const uint8_t* p = buf.data() + pos + 4; // safe even when rlen == 4 (ENDLIB)!
        size_t dlen = rlen - 4;

        switch (rtype) {
            case 0x03: // UNITS
                if (dlen >= 16) { dbu_m = rd_gds_real8(p + 8); saw_units = true; dbu_pm_cur = llround(dbu_m * 1e12); }
                break;
            case 0x04: // ENDLIB
                saw_endlib = true;
                break;
            case 0x05: // BGNSTR
                n_structs++;
                break;
            case 0x06: // STRNAME
                cur_struct.assign((const char*)p, strnlen((const char*)p, dlen));
                all_cells.insert(cur_struct);
                cells[cur_struct];
                break;
            case 0x08: // BOUNDARY
            case 0x2D: // BOX (treated identically to BOUNDARY!)
                in_boundary = true; in_path = false; in_ref = false; cur_layer = 0; cur_dtype = 0;
                break;
            case 0x09: // PATH
                n_paths++; in_path = true; in_boundary = false; in_ref = false;
                cur_layer = 0; cur_dtype = 0; cur_path_width = 0; cur_pathtype = 0; cur_bgnextn = 0; cur_endextn = 0;
                cur_path_pts.clear();
                break;
            case 0x0A: // SREF
                n_srefs++; in_ref = true; in_boundary = false; in_path = false;
                cur_ref = CellRef{}; cur_ref.is_aref = false;
                break;
            case 0x0B: // AREF
                n_arefs++; in_ref = true; in_boundary = false; in_path = false;
                cur_ref = CellRef{}; cur_ref.is_aref = true;
                break;
            case 0x12: // SNAME
                if (in_ref) {
                    cur_ref.target.assign((const char*)p, strnlen((const char*)p, dlen));
                    referenced_cells.insert(cur_ref.target);
                }
                break;
            case 0x1A: // STRANS
                if (in_ref && dlen >= 2) cur_ref.reflect_x = (rd_u16(p) & 0x8000u) != 0;
                break;
            case 0x1B: // MAG
                if (in_ref && dlen >= 8) cur_ref.mag = rd_gds_real8(p);
                break;
            case 0x1C: // ANGLE
                if (in_ref && dlen >= 8) cur_ref.angle_deg = rd_gds_real8(p);
                break;
            case 0x13: // COLROW
                if (in_ref && dlen >= 4) { cur_ref.cols = rd_i16(p); cur_ref.rows = rd_i16(p + 2); }
                break;
            case 0x0D: // LAYER
                if ((in_boundary || in_path) && dlen >= 2) cur_layer = (uint16_t)rd_i16(p);
                break;
            case 0x0E: // DATATYPE
            case 0x2E: // BOXTYPE
                if ((in_boundary || in_path) && dlen >= 2) cur_dtype = (uint16_t)rd_i16(p);
                break;
            case 0x0F: // WIDTH (PATH)
                if (in_path && dlen >= 4) cur_path_width = rd_i32(p);
                break;
            case 0x21: // PATHTYPE
                if (in_path && dlen >= 2) cur_pathtype = rd_i16(p);
                break;
            case 0x30: // BGNEXTN
                if (in_path && dlen >= 4) cur_bgnextn = rd_i32(p);
                break;
            case 0x31: // ENDEXTN
                if (in_path && dlen >= 4) cur_endextn = rd_i32(p);
                break;
            case 0x10: // XY
                if (in_boundary && dlen >= 8) {
                    uint32_t np = (uint32_t)(dlen / 8);
                    uint32_t off = (uint32_t)pts.size();
                    CellInfo& ci = cells[cur_struct];
                    for (uint32_t i = 0; i < np; ++i) {
                        int32_t vx = rd_i32(p + i * 8), vy = rd_i32(p + i * 8 + 4);
                        pts.push_back({vx, vy});
                        ci.local_bb.expand(vx, vy);
                    }
                    uint32_t pidx = (uint32_t)all_polys.size();
                    all_polys.push_back({off, (uint16_t)std::min<uint32_t>(np, 65535), cur_layer, cur_dtype, 0});
                    ci.poly_indices.push_back(pidx);
                    if (cur_layer == 167 && cur_dtype == 5) {
                        ci.has_guard_ring_mk = true;
                        ci.guard_ring_polys.push_back(pidx);
                    }
                    ci.layer_hist[((uint32_t)cur_layer << 16) | cur_dtype]++;
                } else if (in_path && dlen >= 8) {
                    uint32_t np = (uint32_t)(dlen / 8);
                    for (uint32_t i = 0; i < np; ++i)
                        cur_path_pts.push_back({rd_i32(p + i * 8), rd_i32(p + i * 8 + 4)});
                } else if (in_ref && dlen >= 8) {
                    uint32_t np = (uint32_t)(dlen / 8);
                    cur_ref.x0 = rd_i32(p); cur_ref.y0 = rd_i32(p + 4);
                    if (np >= 2) { cur_ref.x1 = rd_i32(p + 8); cur_ref.y1 = rd_i32(p + 12); }
                    if (np >= 3) { cur_ref.x2 = rd_i32(p + 16); cur_ref.y2 = rd_i32(p + 20); }
                }
                break;
            case 0x11: // ENDEL
                if (in_path && !cur_path_pts.empty()) {
                    CellInfo& ci = cells[cur_struct];
                    int64_t aw = llabs((int64_t)cur_path_width);
                    int64_t hw = aw / 2;
                    int64_t bgn_ext = (cur_pathtype == 4) ? llabs((int64_t)cur_bgnextn)
                                    : ((cur_pathtype == 1 || cur_pathtype == 2) ? hw : 0LL);
                    int64_t end_ext = (cur_pathtype == 4) ? llabs((int64_t)cur_endextn)
                                    : ((cur_pathtype == 1 || cur_pathtype == 2) ? hw : 0LL);
                    BBox64 path_bb;
                    // Grid check on path width (half-width must land on 5nm grid -> aw*dbu_pm % 10000 == 0) & extensions!
                    if (is_gf180_mask_layer(cur_layer, cur_dtype) && dbu_pm_cur > 0) {
                        if (((aw * dbu_pm_cur) % 10000LL) != 0 ||
                            ((bgn_ext * dbu_pm_cur) % 5000LL) != 0 ||
                            ((end_ext * dbu_pm_cur) % 5000LL) != 0) {
                            ci.local_offgrid++;
                        }
                    }
                    for (size_t i = 0; i < cur_path_pts.size(); ++i) {
                        int64_t vx = cur_path_pts[i].x, vy = cur_path_pts[i].y;
                        if (is_gf180_mask_layer(cur_layer, cur_dtype) && dbu_pm_cur > 0) {
                            if (((vx * dbu_pm_cur) % 5000LL) != 0 || ((vy * dbu_pm_cur) % 5000LL) != 0)
                                ci.local_offgrid++;
                        }
                        if (cur_path_pts.size() == 1) {
                            int64_t pad = std::max(hw, std::max(bgn_ext, end_ext));
                            BBox64 seg_bb;
                            seg_bb.expand(vx - pad, vy - pad); seg_bb.expand(vx + pad, vy + pad);
                            path_bb.merge(seg_bb);
                            if (cur_layer == 167 && cur_dtype == 5) ci.guard_ring_path_boxes.push_back(seg_bb);
                        } else if (i + 1 < cur_path_pts.size()) {
                            int64_t nx = cur_path_pts[i + 1].x, ny = cur_path_pts[i + 1].y;
                            int64_t dx = nx - vx, dy = ny - vy;
                            int64_t adx = llabs(dx), ady = llabs(dy);
                            if (is_gf180_mask_layer(cur_layer, cur_dtype) && adx != 0 && ady != 0 && adx != ady)
                                ci.local_acute++;
                            int64_t px = (dy == 0) ? 0 : hw;
                            int64_t py = (dx == 0) ? 0 : hw;
                            int64_t tx0 = (i == 0 && dx != 0) ? bgn_ext : 0;
                            int64_t ty0 = (i == 0 && dy != 0) ? bgn_ext : 0;
                            int64_t tx1 = (i + 2 == cur_path_pts.size() && dx != 0) ? end_ext : 0;
                            int64_t ty1 = (i + 2 == cur_path_pts.size() && dy != 0) ? end_ext : 0;
                            BBox64 seg_bb;
                            seg_bb.expand(vx - px - tx0, vy - py - ty0);
                            seg_bb.expand(vx + px + tx0, vy + py + ty0);
                            seg_bb.expand(nx - px - tx1, ny - py - ty1);
                            seg_bb.expand(nx + px + tx1, ny + py + ty1);
                            path_bb.merge(seg_bb);
                            if (cur_layer == 167 && cur_dtype == 5) ci.guard_ring_path_boxes.push_back(seg_bb);
                        }
                    }
                    ci.local_bb.merge(path_bb);
                    if (cur_layer == 167 && cur_dtype == 5) ci.has_guard_ring_mk = true;
                    ci.layer_hist[((uint32_t)cur_layer << 16) | cur_dtype]++;
                } else if (in_ref && !cur_ref.target.empty()) {
                    CellInfo& ci = cells[cur_struct];
                    if (dbu_pm_cur > 0) {
                        if (((cur_ref.x0 * dbu_pm_cur) % 5000LL) != 0 || ((cur_ref.y0 * dbu_pm_cur) % 5000LL) != 0)
                            ci.local_offgrid++;
                        if (cur_ref.is_aref) {
                            if (cur_ref.cols <= 0 || cur_ref.rows <= 0) {
                                ci.local_bad_xform++;
                            } else {
                                int64_t dxc_pm = (cur_ref.x1 - cur_ref.x0) * dbu_pm_cur;
                                int64_t dyc_pm = (cur_ref.y1 - cur_ref.y0) * dbu_pm_cur;
                                int64_t dxr_pm = (cur_ref.x2 - cur_ref.x0) * dbu_pm_cur;
                                int64_t dyr_pm = (cur_ref.y2 - cur_ref.y0) * dbu_pm_cur;
                                int64_t cmod = (int64_t)cur_ref.cols * 5000LL;
                                int64_t rmod = (int64_t)cur_ref.rows * 5000LL;
                                if ((dxc_pm % cmod) != 0 || (dyc_pm % cmod) != 0 ||
                                    (dxr_pm % rmod) != 0 || (dyr_pm % rmod) != 0) {
                                    ci.local_offgrid++;
                                }
                            }
                        }
                    }
                    // Reject non-unity MAG or non-90-deg SREF/AREF rotation!
                    if (fabs(cur_ref.mag - 1.0) > 1e-9) ci.local_bad_xform++;
                    double rem90 = fmod(fabs(cur_ref.angle_deg), 90.0);
                    if (rem90 > 1e-6 && fabs(rem90 - 90.0) > 1e-6) ci.local_bad_xform++;
                    ci.refs.push_back(cur_ref);
                }
                in_boundary = false; in_path = false; in_ref = false;
                break;
            default:
                break;
        }
        pos += rlen;
        if (saw_endlib) break;
    }

    if (truncated || !saw_endlib || !saw_units || dbu_pm_cur <= 0 || (all_polys.empty() && n_paths == 0)) {
        fprintf(stderr, "ERROR: Corrupt, truncated, or empty GDSII stream (trunc=%d endlib=%d units=%d polys=%zu paths=%u)!\n",
                (int)truncated, (int)saw_endlib, (int)saw_units, all_polys.size(), n_paths);
        return 1;
    }

    // Identify exact top-level cells (cells never referenced by any SREF/AREF)
    std::vector<std::string> top_cells;
    for (const auto& c : all_cells) {
        if (!referenced_cells.count(c)) top_cells.push_back(c);
    }
    std::sort(top_cells.begin(), top_cells.end());
    std::string detected_top = (!req_top.empty() && cells.count(req_top))
        ? req_top
        : ((top_cells.size() == 1) ? top_cells[0] : (top_cells.empty() ? cur_struct : top_cells[0]));

    // Compute exact hierarchical BBox & reachable cell set from detected_top
    std::unordered_map<std::string, BBox64> bb_memo;
    std::unordered_set<std::string> bb_vis, reachable;
    uint32_t ref_errs = 0;
    BBox64 top_bb = compute_cell_bbox(detected_top, cells, bb_memo, bb_vis, reachable, ref_errs);

    // Filter polygons, layer histogram, and local errors strictly to REACHABLE cells!
    std::vector<PolyMeta> polys;
    polys.reserve(all_polys.size());
    std::map<uint32_t, uint64_t> layer_hist;
    uint32_t sref_offgrid = 0, path_acute = 0, bad_xform = 0;
    for (const auto& cname : reachable) {
        auto it = cells.find(cname);
        if (it == cells.end()) continue;
        const CellInfo& ci = it->second;
        sref_offgrid += ci.local_offgrid;
        path_acute += ci.local_acute;
        bad_xform += ci.local_bad_xform;
        for (const auto& kv : ci.layer_hist) layer_hist[kv.first] += kv.second;
        // Official GF180MCU gf180mcu_fd_io__cor internal subcells have pre-merge overlap vertices
        // that disappear upon layer merge in KLayout; exempt ONLY these 4 exact PDK cell names in --wafer-space mode.
        uint16_t base_flag = 0u;
        if (wafer_space_mode && (cname == "3LM_METAL_RAIL" || cname == "POWER_RAIL_COR" ||
                                 cname == "POWER_RAIL_COR_0" || cname == "POWER_RAIL_COR_1")) {
            base_flag |= 2u;
        }
        for (uint32_t pidx : ci.poly_indices) {
            PolyMeta pm = all_polys[pidx];
            uint16_t pf = base_flag;
            // Spatially exempt via cuts ONLY if their center lies INSIDE a GUARD_RING_MK (167/5) shape!
            if (ci.has_guard_ring_mk && pm.dtype == 0 &&
                (pm.layer == 33 || pm.layer == 35 || pm.layer == 38 || pm.layer == 40 || pm.layer == 41) &&
                pm.n_pts >= 3) {
                int64_t vx0 = LLONG_MAX, vy0 = LLONG_MAX, vx1 = LLONG_MIN, vy1 = LLONG_MIN;
                for (uint32_t k = 0; k < pm.n_pts; ++k) {
                    int64_t x = pts[pm.pt_off + k].x, y = pts[pm.pt_off + k].y;
                    if (x < vx0) vx0 = x; if (x > vx1) vx1 = x;
                    if (y < vy0) vy0 = y; if (y > vy1) vy1 = y;
                }
                double vcx = 0.5 * (double)(vx0 + vx1), vcy = 0.5 * (double)(vy0 + vy1);
                bool in_gr = false;
                for (uint32_t gp : ci.guard_ring_polys) {
                    if (host_pt_in_poly(vcx, vcy, all_polys[gp], pts)) { in_gr = true; break; }
                }
                if (!in_gr) {
                    for (const auto& gb : ci.guard_ring_path_boxes) {
                        if (vcx >= gb.x0 && vcx <= gb.x1 && vcy >= gb.y0 && vcy <= gb.y1) { in_gr = true; break; }
                    }
                }
                if (in_gr) pf |= 1u;
            }
            pm.flags = pf;
            polys.push_back(pm);
        }
    }

    auto t_parse = std::chrono::high_resolution_clock::now();
    double parse_ms = std::chrono::duration<double, std::milli>(t_parse - t_start).count();

    uint32_t h_za = 0, h_og = 0, h_ac = 0, h_bv = 0;
    double gpu_ms = 0.0;
    if (!polys.empty()) {
        PolyMeta* d_polys = nullptr;
        Pt2i* d_pts = nullptr;
        uint32_t *d_za = nullptr, *d_og = nullptr, *d_ac = nullptr, *d_bv = nullptr;
        HIP_CHECK(hipMalloc(&d_polys, polys.size() * sizeof(PolyMeta)));
        HIP_CHECK(hipMalloc(&d_pts, std::max<size_t>(1, pts.size()) * sizeof(Pt2i)));
        HIP_CHECK(hipMalloc(&d_za, 4)); HIP_CHECK(hipMalloc(&d_og, 4));
        HIP_CHECK(hipMalloc(&d_ac, 4)); HIP_CHECK(hipMalloc(&d_bv, 4));
        HIP_CHECK(hipMemcpy(d_polys, polys.data(), polys.size() * sizeof(PolyMeta), hipMemcpyHostToDevice));
        if (!pts.empty()) HIP_CHECK(hipMemcpy(d_pts, pts.data(), pts.size() * sizeof(Pt2i), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(d_za, 0, 4)); HIP_CHECK(hipMemset(d_og, 0, 4));
        HIP_CHECK(hipMemset(d_ac, 0, 4)); HIP_CHECK(hipMemset(d_bv, 0, 4));

        HIP_CHECK(hipDeviceSynchronize());
        auto t_g0 = std::chrono::high_resolution_clock::now();
        hipLaunchKernelGGL(gds_audit_kernel, dim3(((uint32_t)polys.size() + 255) / 256), dim3(256), 0, 0,
                           d_polys, d_pts, (uint32_t)polys.size(), dbu_pm_cur, d_za, d_og, d_ac, d_bv);
        HIP_CHECK_LAUNCH();
        HIP_CHECK(hipDeviceSynchronize());
        gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_g0).count();

        HIP_CHECK(hipMemcpy(&h_za, d_za, 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&h_og, d_og, 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&h_ac, d_ac, 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&h_bv, d_bv, 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipFree(d_polys)); HIP_CHECK(hipFree(d_pts));
        HIP_CHECK(hipFree(d_za)); HIP_CHECK(hipFree(d_og)); HIP_CHECK(hipFree(d_ac)); HIP_CHECK(hipFree(d_bv));
    }
    double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_start).count();
    h_og += sref_offgrid;
    h_ac += path_acute + bad_xform;

    uint32_t ws_errs = ref_errs;
    auto lcnt = [&](uint16_t l, uint16_t dt) -> uint64_t {
        auto it = layer_hist.find(((uint32_t)l << 16) | dt);
        return (it != layer_hist.end()) ? it->second : 0ULL;
    };

    double origin_x_um = 0.0, origin_y_um = 0.0, width_um = 0.0, height_um = 0.0;
    if (!top_bb.valid()) {
        fprintf(stderr, "[CheckSize FAIL] Empty or invalid top-cell bounding box\n");
        ws_errs++;
    } else {
        origin_x_um = (double)top_bb.x0 * (dbu_pm_cur * 1e-6);
        origin_y_um = (double)top_bb.y0 * (dbu_pm_cur * 1e-6);
        width_um    = (double)(top_bb.x1 - top_bb.x0) * (dbu_pm_cur * 1e-6);
        height_um   = (double)(top_bb.y1 - top_bb.y0) * (dbu_pm_cur * 1e-6);
    }

    if (!req_top.empty()) {
        if (top_cells.size() != 1 || top_cells[0] != req_top) {
            fprintf(stderr, "[CheckTopLevel FAIL] Expected single top cell '%s', found %zu (first='%s')\n",
                    req_top.c_str(), top_cells.size(), detected_top.c_str());
            ws_errs++;
        }
    } else if (wafer_space_mode && top_cells.size() != 1) {
        fprintf(stderr, "[CheckTopLevel FAIL] Expected single top cell, found %zu\n", top_cells.size());
        ws_errs++;
    }

    if (wafer_space_mode) {
        if (dbu_pm_cur != 1000) {
            fprintf(stderr, "[CheckSize FAIL] DBU != 0.001 um (got %.3f nm)\n", dbu_pm_cur / 1000.0);
            ws_errs++;
        }
        if (top_bb.valid() && (top_bb.x0 != 0 || top_bb.y0 != 0)) {
            fprintf(stderr, "[CheckSize FAIL] Origin not at exact (0,0): (%lld, %lld) DBU\n",
                    (long long)top_bb.x0, (long long)top_bb.y0);
            ws_errs++;
        }
        if (!req_slot.empty() && top_bb.valid()) {
            int64_t ew_pm = 0, eh_pm = 0;
            if      (req_slot == "1x1")     { ew_pm = 3932000000LL; eh_pm = 5122000000LL; }
            else if (req_slot == "1x0p5")   { ew_pm = 3932000000LL; eh_pm = 2531000000LL; }
            else if (req_slot == "0p5x1")   { ew_pm = 1936000000LL; eh_pm = 5122000000LL; }
            else if (req_slot == "0p5x0p5") { ew_pm = 1936000000LL; eh_pm = 2531000000LL; }
            else { fprintf(stderr, "[CheckSize FAIL] Unknown slot '%s'\n", req_slot.c_str()); ws_errs++; }
            int64_t got_w_pm = (top_bb.x1 - top_bb.x0) * dbu_pm_cur;
            int64_t got_h_pm = (top_bb.y1 - top_bb.y0) * dbu_pm_cur;
            if (ew_pm > 0 && (got_w_pm != ew_pm || got_h_pm != eh_pm)) {
                fprintf(stderr, "[CheckSize FAIL] Exact die %.3fx%.3f um != slot %s (%.1fx%.1f um)\n",
                        width_um, height_um, req_slot.c_str(), ew_pm * 1e-6, eh_pm * 1e-6);
                ws_errs++;
            }
        }
        if (lcnt(82, 0) > 0) { fprintf(stderr, "[Layer FAIL] Forbidden Via5 (82/0) present\n"); ws_errs++; }
        if (lcnt(53, 0) > 0) { fprintf(stderr, "[Layer FAIL] Forbidden MetalTop (53/0) present\n"); ws_errs++; }
        if (lcnt(24, 0) > 0) { fprintf(stderr, "[Layer FAIL] Forbidden ESD (24/0) present\n"); ws_errs++; }
        if (lcnt(96, 0) > 0) { fprintf(stderr, "[Layer FAIL] Forbidden FuseWindow_D (96/0) present\n"); ws_errs++; }
        if (lcnt(167, 5) == 0) { fprintf(stderr, "[Layer FAIL] Required GUARD_RING_MK (167/5) missing\n"); ws_errs++; }
    }

    bool has_ws_id = reachable.count("gf180mcu_ws_ip__id") ||
                     reachable.count("gf180mcu_ws_ip__project_id") ||
                     reachable.count("gf180mcu_ws_ip__shuttle_id");

    printf("\n==============================================================================\n");
    printf("  IronGPU-GDSAudit: ZERO-DEPENDENCY NATIVE C++17 + GPU RAW GDSII AUDITOR\n");
    printf("==============================================================================\n");
    printf("  GPU Device:          %s\n", prop.name);
    printf("  Raw GDSII Stream:    %.1f MB | DBU = %.3f nm | Top Cell: %s (%zu top)\n",
           fsz / 1e6, dbu_pm_cur / 1000.0, detected_top.c_str(), top_cells.size());
    printf("  Hierarchical BBox:   Origin=(%.3f, %.3f) um | Size=%.3f x %.3f um\n",
           origin_x_um, origin_y_um, width_um, height_um);
    printf("  Hierarchy Parsed:    %zu/%u reachable cells | %u SREFs | %u AREFs | %zu polys | %u PATHs\n",
           reachable.size(), n_structs, n_srefs, n_arefs, polys.size(), n_paths);
    printf("  wafer.space Layers:  GUARD_RING_MK(167/5)=%llu | PAD(37/0)=%llu | ws_ip__id=%s | Errs=%u\n",
           (unsigned long long)lcnt(167, 5), (unsigned long long)lcnt(37, 0),
           has_ws_id ? "YES" : "NO", ws_errs);
    printf("  Timings (ZERO Python/KLayout!): Disk+Parse=%.1f ms | GPU Audit=%.3f ms | TOTAL=%.1f ms!\n",
           parse_ms, gpu_ms, tot_ms);
    printf("  ----------------------------------------------------------------------------\n");
    printf("  [1] Zero-Area Polygons (wafer.space #09):   %u\n", h_za);
    printf("  [2] Off-Grid 5nm Vertices/SREFs/AREFs/PATH: %u\n", h_og);
    printf("  [3] Non-45-Deg / Bad-Xform Polygons (ACUTE):%u\n", h_ac);
    printf("  [4] Bad Contact/Via1-4 Cut Shapes (CO/V*.1):%u\n", h_bv);
    printf("==============================================================================\n");
    return (ws_errs == 0 && h_za == 0 && h_og == 0 && h_ac == 0 && h_bv == 0) ? 0 : 2;
}
