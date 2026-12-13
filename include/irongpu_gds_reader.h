#pragma once
// ============================================================================
// IronGPU-EDA: Native Zero-Dependency Binary GDSII Reader & Parallel Flattener
// ============================================================================
// Parses raw GDSII binary streams directly in C++17 (ZERO Python / KLayout!),
// expands BOUNDARY, BOX, PATH (pathtypes 0/1/2/4), SREF, and AREF recursively
// with exact integer 90-deg/reflection transforms and general affine fallback,
// and flattens all requested (layer, datatype) pairs in parallel across CPU cores.
// ============================================================================

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace irongpu {
namespace gds {

struct Pt32 {
    int32_t x, y;
    bool operator==(const Pt32& o) const { return x == o.x && y == o.y; }
    bool operator!=(const Pt32& o) const { return x != o.x || y != o.y; }
};

struct Box32 {
    int32_t x0, y0, x1, y1;
    bool valid() const { return x1 > x0 && y1 > y0; }
    int64_t width() const { return (int64_t)x1 - (int64_t)x0; }
    int64_t height() const { return (int64_t)y1 - (int64_t)y0; }
    void expand(int32_t x, int32_t y) {
        if (x < x0) x0 = x;
        if (y < y0) y0 = y;
        if (x > x1) x1 = x;
        if (y > y1) y1 = y;
    }
    void merge(const Box32& o) {
        if (!o.valid()) return;
        if (!valid()) { *this = o; return; }
        if (o.x0 < x0) x0 = o.x0;
        if (o.y0 < y0) y0 = o.y0;
        if (o.x1 > x1) x1 = o.x1;
        if (o.y1 > y1) y1 = o.y1;
    }
    static Box32 empty_bb() {
        return {std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::max(),
                std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::min()};
    }
};

inline uint32_t layer_key(int16_t layer, int16_t dtype) {
    return ((uint32_t)(uint16_t)layer << 16) | (uint32_t)(uint16_t)dtype;
}

struct RawLayer {
    std::vector<Box32> boxes;                // Fast-path axis-aligned rectangles (x0 < x1, y0 < y1)
    std::vector<std::vector<Pt32>> polys;    // General polygons (strictly CCW, >= 3 verts, unclosed)
    bool empty() const { return boxes.empty() && polys.empty(); }
    void clear() { boxes.clear(); polys.clear(); }
};

struct FlattenedGDS {
    std::string top_cell;
    double dbu_nm = 1.0;
    Box32 die_bbox = Box32::empty_bb();
    std::unordered_map<uint32_t, RawLayer> layers;
    uint64_t total_boxes = 0;
    uint64_t total_polys = 0;
    bool ok = false;
    std::string error;
};

// ============================================================================
// Big-endian GDSII primitive decoders
// ============================================================================
inline uint16_t rd_u16(const uint8_t* p) { return (uint16_t)(((uint16_t)p[0] << 8) | p[1]); }
inline int16_t  rd_i16(const uint8_t* p) { return (int16_t)rd_u16(p); }
inline int32_t  rd_i32(const uint8_t* p) {
    return (int32_t)(((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]);
}
inline double rd_real8(const uint8_t* p) {
    bool neg = (p[0] & 0x80) != 0;
    int exp = (p[0] & 0x7F) - 64;
    uint64_t mant = 0;
    for (int i = 1; i < 8; ++i) mant = (mant << 8) | p[i];
    if (mant == 0) return 0.0;
    double v = std::ldexp((double)mant, -56) * std::pow(16.0, (double)exp);
    return neg ? -v : v;
}

// ============================================================================
// Exact 2D Affine Transform (exact int64 fast-path for 0/90/180/270 + reflect)
// ============================================================================
struct Affine2D {
    bool exact_ortho = true;
    int32_t i00 = 1, i01 = 0, i10 = 0, i11 = 1;
    double  d00 = 1.0, d01 = 0.0, d10 = 0.0, d11 = 1.0;
    double  tx = 0.0, ty = 0.0;
    int64_t itx = 0, ity = 0;

    static Affine2D from_ref(bool reflect_x, double mag, double angle_deg, int64_t x, int64_t y) {
        Affine2D A;
        A.itx = x; A.ity = y;
        A.tx = (double)x; A.ty = (double)y;
        double ang = std::fmod(angle_deg, 360.0);
        if (ang < 0.0) ang += 360.0;
        bool unit_mag = (std::fabs(mag - 1.0) <= 1e-9);
        int q = (int)llround(ang / 90.0) & 3;
        bool is_q = unit_mag && (std::fabs(ang - q * 90.0) <= 1e-6 || std::fabs(ang - 360.0) <= 1e-6);
        if (is_q) {
            A.exact_ortho = true;
            static const int ctab[4] = {1, 0, -1, 0};
            static const int stab[4] = {0, 1, 0, -1};
            int c = ctab[q], s = stab[q];
            int ry = reflect_x ? -1 : 1;
            A.i00 = c;  A.i01 = -s * ry;
            A.i10 = s;  A.i11 =  c * ry;
            A.d00 = A.i00; A.d01 = A.i01;
            A.d10 = A.i10; A.d11 = A.i11;
        } else {
            A.exact_ortho = false;
            double rad = angle_deg * 3.14159265358979323846 / 180.0;
            double c = std::cos(rad) * mag, s = std::sin(rad) * mag;
            double ry = reflect_x ? -1.0 : 1.0;
            A.d00 = c; A.d01 = -s * ry;
            A.d10 = s; A.d11 =  c * ry;
        }
        return A;
    }

    // Compose: parent * child (apply child first, then parent)
    static Affine2D compose(const Affine2D& P, const Affine2D& C) {
        Affine2D R;
        if (P.exact_ortho && C.exact_ortho) {
            R.exact_ortho = true;
            R.i00 = P.i00 * C.i00 + P.i01 * C.i10;
            R.i01 = P.i00 * C.i01 + P.i01 * C.i11;
            R.i10 = P.i10 * C.i00 + P.i11 * C.i10;
            R.i11 = P.i10 * C.i01 + P.i11 * C.i11;
            R.itx = P.i00 * C.itx + P.i01 * C.ity + P.itx;
            R.ity = P.i10 * C.itx + P.i11 * C.ity + P.ity;
            R.d00 = R.i00; R.d01 = R.i01; R.d10 = R.i10; R.d11 = R.i11;
            R.tx = (double)R.itx; R.ty = (double)R.ity;
        } else {
            R.exact_ortho = false;
            R.d00 = P.d00 * C.d00 + P.d01 * C.d10;
            R.d01 = P.d00 * C.d01 + P.d01 * C.d11;
            R.d10 = P.d10 * C.d00 + P.d11 * C.d10;
            R.d11 = P.d10 * C.d01 + P.d11 * C.d11;
            R.tx  = P.d00 * C.tx  + P.d01 * C.ty  + P.tx;
            R.ty  = P.d10 * C.tx  + P.d11 * C.ty  + P.ty;
            R.itx = llround(R.tx); R.ity = llround(R.ty);
        }
        return R;
    }

    inline Pt32 apply_nm(int32_t x, int32_t y, bool unit_dbu, double dbu_nm) const {
        if (exact_ortho) {
            int64_t ox = (int64_t)i00 * x + (int64_t)i01 * y + itx;
            int64_t oy = (int64_t)i10 * x + (int64_t)i11 * y + ity;
            if (unit_dbu) return {(int32_t)ox, (int32_t)oy};
            return {(int32_t)llround((double)ox * dbu_nm), (int32_t)llround((double)oy * dbu_nm)};
        } else {
            double ox = d00 * (double)x + d01 * (double)y + tx;
            double oy = d10 * (double)x + d11 * (double)y + ty;
            return {(int32_t)llround(ox * dbu_nm), (int32_t)llround(oy * dbu_nm)};
        }
    }

    inline Box32 apply_box_nm(const Box32& b, bool unit_dbu, double dbu_nm) const {
        Pt32 p0 = apply_nm(b.x0, b.y0, unit_dbu, dbu_nm);
        Pt32 p1 = apply_nm(b.x1, b.y1, unit_dbu, dbu_nm);
        return {std::min(p0.x, p1.x), std::min(p0.y, p1.y), std::max(p0.x, p1.x), std::max(p0.y, p1.y)};
    }
};

// ============================================================================
// Polygon canonicalizer (removes consecutive duplicates, collinear verts, ensures CCW)
// Returns true and writes box_out if the polygon is a pure axis-aligned box!
// ============================================================================
inline bool canonicalize_poly(std::vector<Pt32>& pts, Box32& box_out) {
    // Strip closing duplicate vertex
    while (pts.size() >= 2 && pts.front() == pts.back()) pts.pop_back();
    if (pts.size() < 3) { pts.clear(); return false; }

    // Remove consecutive duplicates
    std::vector<Pt32> tmp;
    tmp.reserve(pts.size());
    for (const auto& p : pts) {
        if (tmp.empty() || tmp.back() != p) tmp.push_back(p);
    }
    while (tmp.size() >= 2 && tmp.front() == tmp.back()) tmp.pop_back();
    if (tmp.size() < 3) { pts.clear(); return false; }

    // Remove collinear vertices (cast to int64_t BEFORE subtracting to prevent int32 overflow!)
    std::vector<Pt32> clean;
    clean.reserve(tmp.size());
    size_t n = tmp.size();
    for (size_t i = 0; i < n; ++i) {
        Pt32 a = tmp[(i + n - 1) % n], b = tmp[i], c = tmp[(i + 1) % n];
        __int128 cross = (__int128)((int64_t)b.x - a.x) * ((int64_t)c.y - b.y)
                       - (__int128)((int64_t)b.y - a.y) * ((int64_t)c.x - b.x);
        if (cross != 0) clean.push_back(b);
    }
    if (clean.size() < 3) { pts.clear(); return false; }

    // Signed 2x area using __int128 (origin-shifted to clean[0], zero overflow even on 32-bit coords!)
    __int128 area2 = 0;
    int64_t ox = clean[0].x, oy = clean[0].y;
    for (size_t i = 0; i < clean.size(); ++i) {
        Pt32 p0 = clean[i], p1 = clean[(i + 1) % clean.size()];
        area2 += (__int128)((int64_t)p0.x - ox) * ((int64_t)p1.y - oy)
               - (__int128)((int64_t)p1.x - ox) * ((int64_t)p0.y - oy);
    }
    if (area2 == 0) { pts.clear(); return false; }
    if (area2 < 0) { std::reverse(clean.begin(), clean.end()); area2 = -area2; }

    // Fast-path axis-aligned box detection
    if (clean.size() == 4) {
        bool all_hv = true;
        int32_t x0 = clean[0].x, x1 = clean[0].x, y0 = clean[0].y, y1 = clean[0].y;
        for (int i = 0; i < 4; ++i) {
            Pt32 p0 = clean[i], p1 = clean[(i + 1) & 3];
            if (p0.x != p1.x && p0.y != p1.y) { all_hv = false; break; }
            if (p0.x < x0) x0 = p0.x;
            if (p0.x > x1) x1 = p0.x;
            if (p0.y < y0) y0 = p0.y;
            if (p0.y > y1) y1 = p0.y;
        }
        __int128 box_a2 = (__int128)2 * ((int64_t)x1 - x0) * ((int64_t)y1 - y0);
        if (all_hv && x1 > x0 && y1 > y0 && area2 == box_a2) {
            box_out = {x0, y0, x1, y1};
            pts.clear();
            return true;
        }
    }
    pts = std::move(clean);
    return false;
}

// ============================================================================
// Exact GDSII PATH-to-Polygon expander (pathtypes 0, 1, 2, 4)
// ============================================================================
inline void expand_path_to_poly(
    const std::vector<Pt32>& spine_in, int32_t width_in, int16_t pathtype,
    int32_t bgnextn, int32_t endextn, std::vector<Pt32>& out_poly
) {
    out_poly.clear();
    // GDSII spec & KLayout: negative WIDTH means absolute (non-scaling) positive width!
    int64_t width64 = std::llabs((int64_t)width_in);
    if (width64 <= 0 || spine_in.size() < 2) return;
    std::vector<Pt32> sp;
    sp.reserve(spine_in.size());
    for (const auto& p : spine_in) {
        if (sp.empty() || sp.back() != p) sp.push_back(p);
    }
    if (sp.size() < 2) return;

    double hw = 0.5 * (double)width64;
    double b_ext = 0.0, e_ext = 0.0;
    if (pathtype == 2) { b_ext = hw; e_ext = hw; }
    else if (pathtype == 4) { b_ext = (double)bgnextn; e_ext = (double)endextn; }

    // Ultra-fast exact path for single straight H/V segment (exact odd-width asymmetry: hw_lo + hw_hi == width!)
    if (sp.size() == 2 && (sp[0].x == sp[1].x || sp[0].y == sp[1].y) && pathtype != 1) {
        int32_t hw_lo = (int32_t)(width64 / 2);
        int32_t hw_hi = (int32_t)(width64 - hw_lo);
        int32_t be_i = (int32_t)std::llround(b_ext), ee_i = (int32_t)std::llround(e_ext);
        if (sp[0].y == sp[1].y) {
            int32_t x0 = (sp[0].x < sp[1].x) ? (sp[0].x - be_i) : (sp[1].x - ee_i);
            int32_t x1 = (sp[0].x < sp[1].x) ? (sp[1].x + ee_i) : (sp[0].x + be_i);
            int32_t y0 = sp[0].y - hw_lo, y1 = sp[0].y + hw_hi;
            if (x1 > x0 && y1 > y0) out_poly = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
        } else {
            int32_t y0 = (sp[0].y < sp[1].y) ? (sp[0].y - be_i) : (sp[1].y - ee_i);
            int32_t y1 = (sp[0].y < sp[1].y) ? (sp[1].y + ee_i) : (sp[0].y + be_i);
            int32_t x0 = sp[0].x - hw_lo, x1 = sp[0].x + hw_hi;
            if (x1 > x0 && y1 > y0) out_poly = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
        }
        return;
    }

    size_t m = sp.size();
    std::vector<double> ux(m - 1), uy(m - 1), nx(m - 1), ny(m - 1);
    for (size_t i = 0; i + 1 < m; ++i) {
        double dx = (double)sp[i + 1].x - sp[i].x, dy = (double)sp[i + 1].y - sp[i].y;
        double l = std::hypot(dx, dy);
        if (l <= 0.0) return;
        ux[i] = dx / l; uy[i] = dy / l;
        nx[i] = -uy[i]; ny[i] = ux[i]; // left normal
    }

    std::vector<Pt32> left_pts, right_pts;
    left_pts.reserve(m * 2 + 16);
    right_pts.reserve(m * 2 + 16);

    // Start cap (pathtype == 1: 8-segment semicircular round cap matching KLayout!)
    if (pathtype == 1) {
        const double PI = 3.14159265358979323846;
        const int NARC = 8;
        for (int k = NARC / 2; k >= 0; --k) {
            double ang = (double)k * (PI / NARC); // 90 deg -> 0 deg (left side of start cap)
            double cx = (double)sp[0].x - ux[0] * hw * std::sin(ang) + nx[0] * hw * std::cos(ang);
            double cy = (double)sp[0].y - uy[0] * hw * std::sin(ang) + ny[0] * hw * std::cos(ang);
            left_pts.push_back({(int32_t)std::llround(cx), (int32_t)std::llround(cy)});
        }
        for (int k = NARC / 2; k <= NARC; ++k) {
            double ang = (double)k * (PI / NARC); // 90 deg -> 180 deg (right side of start cap)
            double cx = (double)sp[0].x - ux[0] * hw * std::sin(ang) + nx[0] * hw * std::cos(ang);
            double cy = (double)sp[0].y - uy[0] * hw * std::sin(ang) + ny[0] * hw * std::cos(ang);
            right_pts.push_back({(int32_t)std::llround(cx), (int32_t)std::llround(cy)});
        }
    } else {
        double sx = (double)sp[0].x - ux[0] * b_ext, sy = (double)sp[0].y - uy[0] * b_ext;
        left_pts.push_back({(int32_t)std::llround(sx + nx[0] * hw), (int32_t)std::llround(sy + ny[0] * hw)});
        right_pts.push_back({(int32_t)std::llround(sx - nx[0] * hw), (int32_t)std::llround(sy - ny[0] * hw)});
    }

    // Interior miter joints with KLayout bevel limit on acute bends (prevents spike/overflow as cross -> 0!)
    for (size_t i = 1; i + 1 < m; ++i) {
        double cross = ux[i - 1] * uy[i] - uy[i - 1] * ux[i];
        double dot   = ux[i - 1] * ux[i] + uy[i - 1] * uy[i];
        if (std::fabs(cross) <= 1e-6) {
            if (dot > 0.0) continue;
            left_pts.push_back({(int32_t)std::llround(sp[i].x + nx[i - 1] * hw), (int32_t)std::llround(sp[i].y + ny[i - 1] * hw)});
            left_pts.push_back({(int32_t)std::llround(sp[i].x + nx[i] * hw), (int32_t)std::llround(sp[i].y + ny[i] * hw)});
            right_pts.push_back({(int32_t)std::llround(sp[i].x - nx[i - 1] * hw), (int32_t)std::llround(sp[i].y - ny[i - 1] * hw)});
            right_pts.push_back({(int32_t)std::llround(sp[i].x - nx[i] * hw), (int32_t)std::llround(sp[i].y - ny[i] * hw)});
            continue;
        }
        auto add_joint = [&](double side, std::vector<Pt32>& dst) {
            double p1x = sp[i].x + side * nx[i - 1] * hw, p1y = sp[i].y + side * ny[i - 1] * hw;
            double p2x = sp[i].x + side * nx[i] * hw,     p2y = sp[i].y + side * ny[i] * hw;
            double t = ((p2x - p1x) * uy[i] - (p2y - p1y) * ux[i]) / cross;
            double mx = p1x + t * ux[i - 1], my = p1y + t * uy[i - 1];
            // Bevel outer acute corners where miter distance exceeds 2 * hw (matches KLayout bevel limit)
            double dist2 = (mx - sp[i].x) * (mx - sp[i].x) + (my - sp[i].y) * (my - sp[i].y);
            if (dist2 > 4.0 * hw * hw) {
                dst.push_back({(int32_t)std::llround(p1x), (int32_t)std::llround(p1y)});
                dst.push_back({(int32_t)std::llround(p2x), (int32_t)std::llround(p2y)});
            } else {
                dst.push_back({(int32_t)std::llround(mx), (int32_t)std::llround(my)});
            }
        };
        add_joint(1.0, left_pts);
        add_joint(-1.0, right_pts);
    }

    // End cap
    if (pathtype == 1) {
        const double PI = 3.14159265358979323846;
        const int NARC = 8;
        for (int k = 0; k <= NARC / 2; ++k) {
            double ang = (double)k * (PI / NARC); // 0 deg -> 90 deg (left side of end cap)
            double cx = (double)sp[m - 1].x + ux[m - 2] * hw * std::sin(ang) + nx[m - 2] * hw * std::cos(ang);
            double cy = (double)sp[m - 1].y + uy[m - 2] * hw * std::sin(ang) + ny[m - 2] * hw * std::cos(ang);
            left_pts.push_back({(int32_t)std::llround(cx), (int32_t)std::llround(cy)});
        }
        for (int k = NARC; k >= NARC / 2; --k) {
            double ang = (double)k * (PI / NARC); // 180 deg -> 90 deg (right side of end cap)
            double cx = (double)sp[m - 1].x + ux[m - 2] * hw * std::sin(ang) + nx[m - 2] * hw * std::cos(ang);
            double cy = (double)sp[m - 1].y + uy[m - 2] * hw * std::sin(ang) + ny[m - 2] * hw * std::cos(ang);
            right_pts.push_back({(int32_t)std::llround(cx), (int32_t)std::llround(cy)});
        }
    } else {
        double ex = (double)sp[m - 1].x + ux[m - 2] * e_ext, ey = (double)sp[m - 1].y + uy[m - 2] * e_ext;
        left_pts.push_back({(int32_t)std::llround(ex + nx[m - 2] * hw), (int32_t)std::llround(ey + ny[m - 2] * hw)});
        right_pts.push_back({(int32_t)std::llround(ex - nx[m - 2] * hw), (int32_t)std::llround(ey - ny[m - 2] * hw)});
    }

    out_poly.reserve(left_pts.size() + right_pts.size());
    for (const auto& p : right_pts) out_poly.push_back(p);
    for (size_t i = left_pts.size(); i-- > 0;) out_poly.push_back(left_pts[i]);
}

// ============================================================================
// Internal Cell Representation for Fast Multi-Threaded Flattening
// ============================================================================
struct CellShape {
    uint32_t lkey = 0;
    bool is_box = false;
    Box32 box = {0, 0, 0, 0};
    uint32_t pt_off = 0, pt_cnt = 0;
};

struct CellRef {
    std::string target;
    int32_t target_id = -1;
    bool is_aref = false;
    bool reflect_x = false;
    double mag = 1.0, angle_deg = 0.0;
    int16_t cols = 1, rows = 1;
    int64_t x0 = 0, y0 = 0, x1 = 0, y1 = 0, x2 = 0, y2 = 0;
};

struct CellDef {
    std::string name;
    Box32 raw_bbox = Box32::empty_bb(); // Full cell bbox across ALL layers (even filtered-out outline layers!)
    std::vector<CellShape> shapes;
    std::vector<CellRef> refs;
};

// ============================================================================
// Main Entry Point: Parse & Parallel-Flatten a Binary GDSII File
// If wanted_keys is empty, flattens ALL (layer, datatype) pairs present.
// ============================================================================
inline FlattenedGDS read_and_flatten_gds(
    const std::string& gds_path,
    const std::string& top_override = "",
    const std::unordered_set<uint32_t>& wanted_keys = {},
    int num_threads = 0
) {
    FlattenedGDS res;
    FILE* f = std::fopen(gds_path.c_str(), "rb");
    if (!f) { res.error = "Cannot open GDSII: " + gds_path; return res; }
    std::fseek(f, 0, SEEK_END);
    long fsz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (fsz <= 0) { std::fclose(f); res.error = "Empty GDSII file"; return res; }
    std::vector<uint8_t> buf((size_t)fsz);
    if (std::fread(buf.data(), 1, (size_t)fsz, f) != (size_t)fsz) {
        std::fclose(f); res.error = "Short read on GDSII"; return res;
    }
    std::fclose(f);

    std::vector<CellDef> cells;
    std::unordered_map<std::string, int32_t> name_to_id;
    std::unordered_set<std::string> ref_targets;
    std::vector<Pt32> all_pts;
    all_pts.reserve(1 << 20);

    bool filter_layers = !wanted_keys.empty();
    int32_t cur_cid = -1;
    bool in_boundary = false, in_path = false, in_box = false, in_ref = false;
    bool saw_endlib = false;
    int16_t cur_layer = 0, cur_dtype = 0, cur_pathtype = 0;
    int32_t cur_width = 0, cur_bgnextn = 0, cur_endextn = 0;
    std::vector<Pt32> cur_xy;
    CellRef cur_ref;

    size_t pos = 0, len = buf.size();
    while (pos + 4 <= len) {
        uint16_t rlen = rd_u16(&buf[pos]);
        if (rlen < 4 || pos + rlen > len) { res.error = "Truncated GDSII record"; return res; }
        uint8_t rtype = buf[pos + 2];
        const uint8_t* pay = &buf[pos + 4];
        size_t plen = rlen - 4;

        switch (rtype) {
            case 0x03: // UNITS
                if (plen >= 16) {
                    double m_per_dbu = rd_real8(pay + 8);
                    double cand = m_per_dbu * 1e9;
                    if (!std::isfinite(cand) || cand <= 0.0 || cand > 1e6) {
                        res.error = "Corrupt GDSII UNITS (non-positive or non-finite DBU)";
                        return res;
                    }
                    res.dbu_nm = cand;
                }
                break;
            case 0x04: // ENDLIB
                saw_endlib = true;
                break;
            case 0x05: // BGNSTR
                cells.emplace_back();
                cur_cid = (int32_t)cells.size() - 1;
                break;
            case 0x06: // STRNAME
                if (cur_cid >= 0) {
                    size_t sl = plen;
                    while (sl > 0 && pay[sl - 1] == 0) sl--;
                    cells[cur_cid].name.assign((const char*)pay, sl);
                    name_to_id[cells[cur_cid].name] = cur_cid;
                }
                break;
            case 0x07: // ENDSTR
                cur_cid = -1;
                break;
            case 0x08: // BOUNDARY
                in_boundary = true; cur_layer = 0; cur_dtype = 0; cur_xy.clear();
                break;
            case 0x09: // PATH
                in_path = true; cur_layer = 0; cur_dtype = 0; cur_pathtype = 0;
                cur_width = 0; cur_bgnextn = 0; cur_endextn = 0; cur_xy.clear();
                break;
            case 0x2D: // BOX
                in_box = true; cur_layer = 0; cur_dtype = 0; cur_xy.clear();
                break;
            case 0x0A: // SREF
                in_ref = true; cur_ref = CellRef{}; cur_ref.is_aref = false; cur_xy.clear();
                break;
            case 0x0B: // AREF
                in_ref = true; cur_ref = CellRef{}; cur_ref.is_aref = true; cur_xy.clear();
                break;
            case 0x0D: // LAYER
                if (plen >= 2) cur_layer = rd_i16(pay);
                break;
            case 0x0E: // DATATYPE
            case 0x2E: // BOXTYPE
                if (plen >= 2) cur_dtype = rd_i16(pay);
                break;
            case 0x0F: // WIDTH
                if (plen >= 4) cur_width = rd_i32(pay);
                break;
            case 0x21: // PATHTYPE
                if (plen >= 2) cur_pathtype = rd_i16(pay);
                break;
            case 0x30: // BGNEXTN
                if (plen >= 4) cur_bgnextn = rd_i32(pay);
                break;
            case 0x31: // ENDEXTN
                if (plen >= 4) cur_endextn = rd_i32(pay);
                break;
            case 0x12: // SNAME
                if (in_ref) {
                    size_t sl = plen;
                    while (sl > 0 && pay[sl - 1] == 0) sl--;
                    cur_ref.target.assign((const char*)pay, sl);
                    ref_targets.insert(cur_ref.target);
                }
                break;
            case 0x1A: // STRANS
                if (in_ref && plen >= 2) cur_ref.reflect_x = (rd_u16(pay) & 0x8000u) != 0;
                break;
            case 0x1B: // MAG
                if (in_ref && plen >= 8) {
                    double mv = rd_real8(pay);
                    if (!std::isfinite(mv) || mv <= 0.0) { res.error = "Corrupt GDSII MAG"; return res; }
                    cur_ref.mag = mv;
                }
                break;
            case 0x1C: // ANGLE
                if (in_ref && plen >= 8) {
                    double av = rd_real8(pay);
                    if (!std::isfinite(av)) { res.error = "Corrupt GDSII ANGLE"; return res; }
                    cur_ref.angle_deg = av;
                }
                break;
            case 0x13: // COLROW
                if (in_ref && plen >= 4) {
                    cur_ref.cols = rd_i16(pay);
                    cur_ref.rows = rd_i16(pay + 2);
                }
                break;
            case 0x10: // XY
                if (in_boundary || in_path || in_box || in_ref) {
                    size_t npts = plen / 8;
                    cur_xy.reserve(cur_xy.size() + npts);
                    for (size_t i = 0; i < npts; ++i) {
                        cur_xy.push_back({rd_i32(pay + i * 8), rd_i32(pay + i * 8 + 4)});
                    }
                }
                break;
            case 0x11: // ENDEL
                if (cur_cid >= 0) {
                    if (in_boundary || in_box || in_path) {
                        uint32_t lk = layer_key(cur_layer, cur_dtype);
                        bool keep = (!filter_layers || wanted_keys.count(lk) > 0);
                        std::vector<Pt32> poly_pts;
                        if (in_path) {
                            expand_path_to_poly(cur_xy, cur_width, cur_pathtype, cur_bgnextn, cur_endextn, poly_pts);
                        } else {
                            poly_pts = cur_xy;
                        }
                        Box32 b{};
                        if (canonicalize_poly(poly_pts, b)) {
                            cells[cur_cid].raw_bbox.merge(b);
                            if (keep) {
                                CellShape cs; cs.lkey = lk; cs.is_box = true; cs.box = b;
                                cells[cur_cid].shapes.push_back(cs);
                            }
                        } else if (poly_pts.size() >= 3) {
                            for (const auto& p : poly_pts) cells[cur_cid].raw_bbox.expand(p.x, p.y);
                            if (keep) {
                                CellShape cs; cs.lkey = lk; cs.is_box = false;
                                cs.pt_off = (uint32_t)all_pts.size();
                                cs.pt_cnt = (uint32_t)poly_pts.size();
                                all_pts.insert(all_pts.end(), poly_pts.begin(), poly_pts.end());
                                cells[cur_cid].shapes.push_back(cs);
                            }
                        }
                    } else if (in_ref) {
                        bool ref_ok = !cur_xy.empty();
                        if (ref_ok) { cur_ref.x0 = cur_xy[0].x; cur_ref.y0 = cur_xy[0].y; }
                        if (cur_ref.is_aref) {
                            if (cur_ref.cols <= 0 || cur_ref.rows <= 0 || cur_xy.size() < 3) {
                                ref_ok = false; // reject malformed AREF
                            } else {
                                cur_ref.x1 = cur_xy[1].x; cur_ref.y1 = cur_xy[1].y;
                                cur_ref.x2 = cur_xy[2].x; cur_ref.y2 = cur_xy[2].y;
                            }
                        }
                        if (ref_ok) cells[cur_cid].refs.push_back(std::move(cur_ref));
                    }
                }
                in_boundary = in_path = in_box = in_ref = false;
                break;
            default:
                break;
        }
        pos += rlen;
        if (saw_endlib) break;
    }

    if (!saw_endlib || cells.empty()) {
        res.error = "Corrupt GDSII (missing ENDLIB or 0 cells)";
        return res;
    }

    // Resolve target cell IDs & find top cell
    for (auto& c : cells) {
        for (auto& r : c.refs) {
            auto it = name_to_id.find(r.target);
            r.target_id = (it != name_to_id.end()) ? it->second : -1;
        }
    }
    int32_t top_id = -1;
    if (!top_override.empty()) {
        auto it = name_to_id.find(top_override);
        if (it == name_to_id.end()) {
            res.error = "Requested top cell not found in GDSII: " + top_override;
            return res;
        }
        top_id = it->second;
    } else {
        for (int32_t i = 0; i < (int32_t)cells.size(); ++i) {
            if (!ref_targets.count(cells[i].name)) { top_id = i; break; }
        }
    }
    if (top_id < 0) top_id = (int32_t)cells.size() - 1;
    res.top_cell = cells[top_id].name;

    // Static cycle detection & max-depth check on cell hierarchy graph (blocks cyclic SREF/AREF infinite loops!)
    {
        std::vector<uint8_t> color(cells.size(), 0); // 0=unvisited, 1=visiting, 2=done
        bool has_cycle = false;
        std::vector<std::pair<int32_t, size_t>> dstack;
        dstack.push_back({top_id, 0});
        color[top_id] = 1;
        while (!dstack.empty() && !has_cycle) {
            auto& topf = dstack.back();
            int32_t u = topf.first;
            if (dstack.size() > 128) { has_cycle = true; break; }
            if (topf.second < cells[u].refs.size()) {
                int32_t v = cells[u].refs[topf.second++].target_id;
                if (v < 0) continue;
                if (color[v] == 1) { has_cycle = true; break; }
                if (color[v] == 0) { color[v] = 1; dstack.push_back({v, 0}); }
            } else {
                color[u] = 2;
                dstack.pop_back();
            }
        }
        if (has_cycle) {
            res.error = "Corrupt GDSII: cyclic or >128-deep cell hierarchy detected";
            return res;
        }
    }

    bool unit_dbu = (std::fabs(res.dbu_nm - 1.0) <= 1e-9);
    double dbu_nm = res.dbu_nm;

    // Build parallel work items from top_cell (with AREF amplification DoS cap!)
    static constexpr size_t MAX_WORK_ITEMS = 50000000ULL;
    struct WorkItem {
        int32_t cid;
        Affine2D xform;
        bool local_shapes_only;
    };
    std::vector<WorkItem> items;
    items.reserve(cells[top_id].refs.size() + 1);
    items.push_back({top_id, Affine2D{}, true});

    bool aref_overflow = false;
    auto push_ref_items = [&](const CellRef& r, const Affine2D& parent_xf, std::vector<WorkItem>& dst) {
        if (r.target_id < 0 || aref_overflow) return;
        if (!r.is_aref) {
            Affine2D cxf = Affine2D::from_ref(r.reflect_x, r.mag, r.angle_deg, r.x0, r.y0);
            dst.push_back({r.target_id, Affine2D::compose(parent_xf, cxf), false});
        } else if (r.cols > 0 && r.rows > 0) {
            size_t cnt = (size_t)r.cols * (size_t)r.rows;
            if (dst.size() + cnt > MAX_WORK_ITEMS) { aref_overflow = true; return; }
            double dxc = (double)(r.x1 - r.x0) / r.cols, dyc = (double)(r.y1 - r.y0) / r.cols;
            double dxr = (double)(r.x2 - r.x0) / r.rows, dyr = (double)(r.y2 - r.y0) / r.rows;
            for (int ri = 0; ri < r.rows; ++ri) {
                for (int ci = 0; ci < r.cols; ++ci) {
                    int64_t ix = r.x0 + std::llround(ci * dxc + ri * dxr);
                    int64_t iy = r.y0 + std::llround(ci * dyc + ri * dyr);
                    Affine2D cxf = Affine2D::from_ref(r.reflect_x, r.mag, r.angle_deg, ix, iy);
                    dst.push_back({r.target_id, Affine2D::compose(parent_xf, cxf), false});
                }
            }
        }
    };

    for (const auto& r : cells[top_id].refs) push_ref_items(r, Affine2D{}, items);
    if (aref_overflow) { res.error = "GDSII AREF instance limit exceeded"; return res; }
    // If top_cell has only 1-2 big wrapper cells (e.g. chip_core), expand 1 level deeper for load balancing!
    if (items.size() <= 16) {
        std::vector<WorkItem> expanded;
        expanded.reserve(1024);
        for (const auto& wi : items) {
            if (wi.local_shapes_only) { expanded.push_back(wi); continue; }
            expanded.push_back({wi.cid, wi.xform, true});
            for (const auto& r : cells[wi.cid].refs) push_ref_items(r, wi.xform, expanded);
        }
        if (aref_overflow) { res.error = "GDSII AREF instance limit exceeded"; return res; }
        items = std::move(expanded);
    }

    int nthr = (num_threads > 0) ? num_threads : (int)std::max(1u, std::thread::hardware_concurrency());
    if (nthr > (int)items.size()) nthr = (int)std::max<size_t>(1, items.size());

    std::vector<std::unordered_map<uint32_t, RawLayer>> tls_layers(nthr);
    std::vector<Box32> tls_bb(nthr, Box32::empty_bb());
    std::atomic<size_t> next_item{0};

    auto worker = [&](int tid) {
        auto& out_map = tls_layers[tid];
        Box32& lbb = tls_bb[tid];

        struct Frame { int32_t cid; Affine2D xf; bool local_only; };
        std::vector<Frame> stk;
        stk.reserve(64);
        std::vector<Pt32> tpoly;
        tpoly.reserve(32);

        while (true) {
            size_t idx = next_item.fetch_add(1, std::memory_order_relaxed);
            if (idx >= items.size()) break;
            stk.clear();
            stk.push_back({items[idx].cid, items[idx].xform, items[idx].local_shapes_only});

            while (!stk.empty()) {
                Frame fr = stk.back();
                stk.pop_back();
                const CellDef& cd = cells[fr.cid];
                // Always accumulate full cell raw_bbox (even filtered-out outline layers!) for exact KLayout top.bbox()!
                if (cd.raw_bbox.valid()) {
                    if (fr.xf.exact_ortho) {
                        lbb.merge(fr.xf.apply_box_nm(cd.raw_bbox, unit_dbu, dbu_nm));
                    } else {
                        Pt32 c0 = fr.xf.apply_nm(cd.raw_bbox.x0, cd.raw_bbox.y0, unit_dbu, dbu_nm);
                        Pt32 c1 = fr.xf.apply_nm(cd.raw_bbox.x1, cd.raw_bbox.y0, unit_dbu, dbu_nm);
                        Pt32 c2 = fr.xf.apply_nm(cd.raw_bbox.x1, cd.raw_bbox.y1, unit_dbu, dbu_nm);
                        Pt32 c3 = fr.xf.apply_nm(cd.raw_bbox.x0, cd.raw_bbox.y1, unit_dbu, dbu_nm);
                        lbb.expand(c0.x, c0.y); lbb.expand(c1.x, c1.y);
                        lbb.expand(c2.x, c2.y); lbb.expand(c3.x, c3.y);
                    }
                }

                for (const auto& sh : cd.shapes) {
                    RawLayer& rl = out_map[sh.lkey];
                    if (sh.is_box && fr.xf.exact_ortho) {
                        Box32 b = fr.xf.apply_box_nm(sh.box, unit_dbu, dbu_nm);
                        if (b.valid()) {
                            rl.boxes.push_back(b);
                            lbb.merge(b);
                        }
                    } else {
                        tpoly.clear();
                        if (sh.is_box) {
                            tpoly.push_back(fr.xf.apply_nm(sh.box.x0, sh.box.y0, unit_dbu, dbu_nm));
                            tpoly.push_back(fr.xf.apply_nm(sh.box.x1, sh.box.y0, unit_dbu, dbu_nm));
                            tpoly.push_back(fr.xf.apply_nm(sh.box.x1, sh.box.y1, unit_dbu, dbu_nm));
                            tpoly.push_back(fr.xf.apply_nm(sh.box.x0, sh.box.y1, unit_dbu, dbu_nm));
                        } else {
                            tpoly.reserve(sh.pt_cnt);
                            for (uint32_t k = 0; k < sh.pt_cnt; ++k) {
                                Pt32 p = all_pts[sh.pt_off + k];
                                tpoly.push_back(fr.xf.apply_nm(p.x, p.y, unit_dbu, dbu_nm));
                            }
                        }
                        Box32 b{};
                        if (canonicalize_poly(tpoly, b)) {
                            rl.boxes.push_back(b);
                            lbb.merge(b);
                        } else if (tpoly.size() >= 3) {
                            for (const auto& p : tpoly) lbb.expand(p.x, p.y);
                            rl.polys.push_back(tpoly);
                        }
                    }
                }

                if (!fr.local_only) {
                    for (const auto& r : cd.refs) {
                        if (r.target_id < 0) continue;
                        if (!r.is_aref) {
                            Affine2D cxf = Affine2D::from_ref(r.reflect_x, r.mag, r.angle_deg, r.x0, r.y0);
                            stk.push_back({r.target_id, Affine2D::compose(fr.xf, cxf), false});
                        } else if (r.cols > 0 && r.rows > 0 && (size_t)r.cols * (size_t)r.rows <= MAX_WORK_ITEMS) {
                            double dxc = (double)(r.x1 - r.x0) / r.cols, dyc = (double)(r.y1 - r.y0) / r.cols;
                            double dxr = (double)(r.x2 - r.x0) / r.rows, dyr = (double)(r.y2 - r.y0) / r.rows;
                            for (int ri = 0; ri < r.rows; ++ri) {
                                for (int ci = 0; ci < r.cols; ++ci) {
                                    int64_t ix = r.x0 + std::llround(ci * dxc + ri * dxr);
                                    int64_t iy = r.y0 + std::llround(ci * dyc + ri * dyr);
                                    Affine2D cxf = Affine2D::from_ref(r.reflect_x, r.mag, r.angle_deg, ix, iy);
                                    stk.push_back({r.target_id, Affine2D::compose(fr.xf, cxf), false});
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if (nthr == 1) {
        worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(nthr);
        for (int t = 0; t < nthr; ++t) threads.emplace_back(worker, t);
        for (auto& th : threads) th.join();
    }

    // Merge thread-local buckets
    for (int t = 0; t < nthr; ++t) {
        res.die_bbox.merge(tls_bb[t]);
        for (auto& kv : tls_layers[t]) {
            RawLayer& dst = res.layers[kv.first];
            auto& sb = kv.second.boxes;
            auto& sp = kv.second.polys;
            if (!sb.empty()) {
                dst.boxes.insert(dst.boxes.end(), sb.begin(), sb.end());
                res.total_boxes += sb.size();
            }
            if (!sp.empty()) {
                dst.polys.reserve(dst.polys.size() + sp.size());
                for (auto& p : sp) dst.polys.push_back(std::move(p));
                res.total_polys += sp.size();
            }
        }
    }
    res.ok = true;
    return res;
}

} // namespace gds
} // namespace irongpu
