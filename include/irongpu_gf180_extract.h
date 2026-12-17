#pragma once
// ============================================================================
// IronGPU-EDA: Zero-KLayout Native C++17 Complete GF180MCU (gf180mcuD) Extractor
// ============================================================================
// 100% algorithmic parity with extractors/extract_gf180_layers.py AND
// extractors/extract_antenna_3d.py — ZERO Python, ZERO KLayout!
//   - Covers ALL 35 polygon/via/connectivity official GF180MCU DRC decks +
//     density.rb (7 layers + DCF.1a) + 11-stage 3D Antenna (IG3A0001)!
//   - Exact 17-layer 3D electrical connectivity (fixing upstream dnwell_n & MIM-B)
//   - Exact DF.13/14 well-ID isolation + U-shaped non-box well geodesic reachability
//   - Parallel raw-layer merge, parallel derivation, and hardlink-dedup binary export!
// ============================================================================

#include "irongpu_edge_ops.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <map>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace irongpu {
namespace gf180 {

using gds::Pt32;
using gds::Box32;
using poly::Poly;
using poly::Region;
using poly::RelOp;
using poly::op_or;
using poly::op_and;
using poly::op_sub;
using poly::sized;
using poly::holes_only;
using poly::spatial_filter;
using poly::merge_region;
using edge::DirEdge;

struct ExtractOptions {
    std::string gds_path;
    std::string out_dir;
    std::string top_cell;       // empty = auto-detect top cell
    std::string antenna3d_path; // optional: emit IG3A0001 directly in the same pass!
    uint32_t metal_top = 11;    // 6, 9, 11, or 30
    int num_threads = 0;        // 0 = hardware_concurrency
    bool quiet = false;
};

struct ExtractStats {
    double flatten_ms = 0.0;
    double raw_merge_ms = 0.0;
    double conn_ms = 0.0;
    double derive_ms = 0.0;
    double write_ms = 0.0;
    double antenna_ms = 0.0;
    double total_ms = 0.0;
    uint32_t edge_layers_total = 0;
    uint32_t edge_layers_populated = 0;
    uint32_t via_layers_total = 0;
    uint32_t ant_nodes = 0;
    uint32_t ant_links = 0;
    bool ok = false;
    std::string error;
};

inline int32_t um_to_dbu(double val_um, double dbu_nm) {
    return (int32_t)llround(val_um * 1000.0 / dbu_nm);
}

inline const Region& empty_region() {
    static const Region E = []() { Region r; r.is_merged = true; return r; }();
    return E;
}

// Identity-preserving pointer-or-value helpers (mirroring extract_gf180_layers.py sub_r / identity reuse!)
inline Region sub_fast(const Region& a, const Region& b, int nthr) {
    if (a.empty()) return empty_region();
    if (b.empty()) return a;
    if (a.all_boxes && a.is_merged && a.polys.size() > 65536) return conn::box_array_bool_exact(a, b, false, nthr);
    return op_sub(a, b, nthr);
}
inline Region or_fast(const Region& a, const Region& b, int nthr) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    return op_or(a, b, nthr);
}
inline Region and_fast(const Region& a, const Region& b, int nthr) {
    if (a.empty() || b.empty()) return empty_region();
    if (a.all_boxes && a.is_merged && a.polys.size() > 65536) return conn::box_array_bool_exact(a, b, true, nthr);
    if (b.all_boxes && b.is_merged && b.polys.size() > 65536) return conn::box_array_bool_exact(b, a, true, nthr);
    return op_and(a, b, nthr);
}

inline Region rel_int(const Region& a, const Region& b, int nthr, int mn = 1, int mx = INT32_MAX) {
    if (a.empty() || b.empty()) return empty_region();
    return conn::fast_spatial_filter(a, b, RelOp::INTERACTING, mn, mx, nthr);
}
inline Region rel_not_int(const Region& a, const Region& b, int nthr, int mn = 1, int mx = INT32_MAX) {
    if (a.empty()) return empty_region();
    if (b.empty()) return a;
    return conn::fast_spatial_filter(a, b, RelOp::NOT_INTERACTING, mn, mx, nthr);
}
inline Region rel_ov(const Region& a, const Region& b, int nthr) {
    if (a.empty() || b.empty()) return empty_region();
    return conn::fast_spatial_filter(a, b, RelOp::OVERLAPPING, 1, INT32_MAX, nthr);
}
inline Region rel_not_ov(const Region& a, const Region& b, int nthr) {
    if (a.empty()) return empty_region();
    if (b.empty()) return a;
    return conn::fast_spatial_filter(a, b, RelOp::NOT_OVERLAPPING, 1, INT32_MAX, nthr);
}
inline Region rel_in(const Region& a, const Region& b, int nthr) {
    if (a.empty() || b.empty()) return empty_region();
    return conn::fast_spatial_filter(a, b, RelOp::INSIDE, 1, INT32_MAX, nthr);
}
inline Region rel_not_in(const Region& a, const Region& b, int nthr) {
    if (a.empty()) return empty_region();
    if (b.empty()) return a;
    return conn::fast_spatial_filter(a, b, RelOp::NOT_INSIDE, 1, INT32_MAX, nthr);
}
inline Region rel_out(const Region& a, const Region& b, int nthr) {
    if (a.empty()) return empty_region();
    if (b.empty()) return a;
    return conn::fast_spatial_filter(a, b, RelOp::OUTSIDE, 1, INT32_MAX, nthr);
}
inline Region rel_not_out(const Region& a, const Region& b, int nthr) {
    if (a.empty() || b.empty()) return empty_region();
    return conn::fast_spatial_filter(a, b, RelOp::OVERLAPPING, 1, INT32_MAX, nthr);
}
inline Region rel_cov(const Region& a, const Region& b, int nthr, int mn = 1, int mx = INT32_MAX) {
    if (a.empty() || b.empty()) return empty_region();
    return conn::fast_spatial_filter(a, b, RelOp::COVERING, mn, mx, nthr);
}

// Fast-path disjoint union: if merged A and merged B have ZERO touching/overlapping polygons,
// exact union is O(N) vector concatenation instead of full 2D rectilinear scanbeam sweep!
inline Region or_fast_disjoint(const Region& a, const Region& b, int nthr) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    if (a.is_merged && b.is_merged) {
        // Test whether any polygon in the smaller region touches/overlaps the larger region
        const Region& small_r = (a.polys.size() <= b.polys.size()) ? a : b;
        const Region& large_r = (a.polys.size() <= b.polys.size()) ? b : a;
        Region hits = conn::fast_spatial_filter(small_r, large_r, RelOp::INTERACTING, 1, INT32_MAX, nthr);
        if (hits.empty()) {
            Region out;
            out.polys.reserve(a.polys.size() + b.polys.size());
            out.polys.insert(out.polys.end(), a.polys.begin(), a.polys.end());
            out.polys.insert(out.polys.end(), b.polys.begin(), b.polys.end());
            out.bbox = a.bbox;
            out.bbox.merge(b.bbox);
            out.is_merged = true;
            out.all_ortho = a.all_ortho && b.all_ortho;
            out.all_boxes = a.all_boxes && b.all_boxes;
            return out;
        }
    }
    return op_or(a, b, nthr);
}

// Clip a merged region to only polygons whose bboxes intersect `win` inflated by `pad`!
inline Region filter_bbox_window(const Region& R, const Box32& win, int32_t pad) {
    if (R.empty() || !win.valid()) return empty_region();
    Box32 w{win.x0 - pad, win.y0 - pad, win.x1 + pad, win.y1 + pad};
    if (R.bbox.x1 < w.x0 || R.bbox.x0 > w.x1 || R.bbox.y1 < w.y0 || R.bbox.y0 > w.y1) return empty_region();
    Region out;
    out.is_merged = R.is_merged;
    out.all_ortho = true;
    out.all_boxes = true;
    for (const auto& p : R.polys) {
        if (p.bbox.x1 < w.x0 || p.bbox.x0 > w.x1 || p.bbox.y1 < w.y0 || p.bbox.y0 > w.y1) continue;
        out.polys.push_back(p);
        out.bbox.merge(p.bbox);
        if (!p.all_ortho) out.all_ortho = false;
        if (!p.is_box) out.all_boxes = false;
    }
    return out;
}
inline Region rel_not_cov(const Region& a, const Region& b, int nthr, int mn = 1, int mx = INT32_MAX) {
    if (a.empty()) return empty_region();
    if (b.empty()) return a;
    Region cov = rel_cov(a, b, nthr, mn, mx);
    return sub_fast(a, cov, nthr);
}

inline bool safe_link_or_copy(const std::string& src, const std::string& dst) {
    std::remove(dst.c_str());
#ifndef _WIN32
    if (::link(src.c_str(), dst.c_str()) == 0) return true;
#endif
    std::error_code ec;
    return std::filesystem::copy_file(src, dst, std::filesystem::copy_options::overwrite_existing, ec);
}

inline ExtractStats run_gf180_extract(const ExtractOptions& opt) {
    ExtractStats st;
    auto t_total0 = std::chrono::steady_clock::now();
    auto ms_from = [](std::chrono::steady_clock::time_point t0) -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    int nthr = (opt.num_threads > 0) ? opt.num_threads : (int)std::max(1u, std::thread::hardware_concurrency());
    std::error_code ec;
    std::filesystem::create_directories(opt.out_dir, ec);
    if (ec) {
        st.error = "Cannot create output directory " + opt.out_dir + ": " + ec.message();
        return st;
    }

    // 1. Native GDSII Read + Parallel Hierarchical Flattening
    auto t0 = std::chrono::steady_clock::now();
    // All 67 official GF180MCU raw (layer, dtype) pairs
    static const std::pair<int, int> RAW_SPECS[] = {
        {21,0}, {12,0}, {204,0}, {55,0}, {112,1}, {22,0}, {22,4}, {30,0}, {30,4},
        {31,0}, {32,0}, {49,0}, {24,0}, {24,5}, {5,0}, {62,0}, {75,0}, {96,1},
        {220,0}, {210,0}, {11,39}, {241,0}, {110,5}, {111,5}, {152,5}, {117,5},
        {166,5}, {151,5}, {127,5}, {118,5}, {167,5}, {173,5}, {122,5}, {88,17},
        {108,5}, {119,5}, {100,8}, {153,51}, {226,0}, {125,5}, {80,5}, {11,17},
        {86,17}, {37,0}, {183,0}, {184,0}, {185,0},
        {33,0}, {34,0}, {34,3}, {34,4}, {35,0}, {36,0}, {36,3}, {36,4}, {38,0},
        {42,0}, {42,3}, {42,4}, {40,0}, {46,0}, {46,3}, {46,4}, {41,0}, {81,0}, {81,3}, {81,4}
    };
    std::unordered_set<uint32_t> keep_keys;
    for (auto& sp : RAW_SPECS) keep_keys.insert(gds::layer_key(sp.first, sp.second));

    gds::FlattenedGDS flat = gds::read_and_flatten_gds(opt.gds_path, opt.top_cell, keep_keys, nthr);
    if (!flat.ok) {
        st.error = flat.error;
        return st;
    }
    st.flatten_ms = ms_from(t0);
    double dbu_nm = flat.dbu_nm;
    // NOTE: read_and_flatten_gds() ALREADY converts all coordinates & die_bbox to exact nanometers!
    // Never rescale by dbu_nm a second time; all internal thresholds and areas are in exact nm / nm^2.
    Box32 die_bb = flat.die_bbox;
    if (!die_bb.valid()) die_bb = {0, 0, 0, 0};
    auto um = [](double v) -> int32_t { return (int32_t)std::llround(v * 1000.0); };
    Box32 die_nm = die_bb;
    if (!opt.quiet) {
        printf("[IronGPU-Extract] %s | dbu=%.3f nm | die=(%d..%d, %d..%d) nm | threads=%d | flatten=%.1f ms\n",
               opt.gds_path.c_str(), dbu_nm, die_nm.x0, die_nm.x1, die_nm.y0, die_nm.y1, nthr, st.flatten_ms);
        fflush(stdout);
    }

    // 2. Parallel Raw Layer Merge across all populated raw layers!
    // Sort populated layers largest-first so heavy layers (Contact, Via3, Via4, M1) overlap concurrently!
    auto t1 = std::chrono::steady_clock::now();
    std::unordered_map<uint32_t, Region> raw_merged;
    std::vector<std::pair<size_t, uint32_t>> work_layers;
    for (const auto& kv : flat.layers) {
        size_t sz = kv.second.boxes.size() + kv.second.polys.size();
        if (sz > 0) work_layers.push_back({sz, kv.first});
    }
    std::sort(work_layers.begin(), work_layers.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<Region> merged_results(work_layers.size());
    {
        // Run up to 4 concurrent layer merges, each using nthr/4 threads (minimizes tail stalls & maximizes L3/RAM bw!)
        int conc = std::min<int>(4, std::max<int>(1, (int)work_layers.size()));
        if (nthr < 8) conc = 1;
        int sub_thr = std::max(1, nthr / conc);
        std::atomic<size_t> next_l{0};
        auto mworker = [&]() {
            while (true) {
                size_t wi = next_l.fetch_add(1, std::memory_order_relaxed);
                if (wi >= work_layers.size()) break;
                uint32_t lk = work_layers[wi].second;
                auto& raw = flat.layers.at(lk);
                Region r = Region::from_raw(raw);
                // Free raw vectors immediately to save RAM!
                raw.boxes.clear(); raw.boxes.shrink_to_fit();
                raw.polys.clear(); raw.polys.shrink_to_fit();
                merged_results[wi] = merge_region(r, sub_thr);
            }
        };
        std::vector<std::thread> ths;
        for (int c = 0; c < conc; ++c) ths.emplace_back(mworker);
        for (auto& th : ths) th.join();
    }
    for (size_t i = 0; i < work_layers.size(); ++i) {
        raw_merged.emplace(work_layers[i].second, std::move(merged_results[i]));
    }
    flat.layers.clear();
    st.raw_merge_ms = ms_from(t1);
    if (!opt.quiet) {
        printf("[IronGPU-Extract] Merged %zu populated raw layers in %.1f ms\n", work_layers.size(), st.raw_merge_ms);
        fflush(stdout);
    }

    auto L = [&](int l, int d = 0) -> const Region& {
        auto it = raw_merged.find(gds::layer_key(l, d));
        return (it == raw_merged.end()) ? empty_region() : it->second;
    };

    const Region& E              = empty_region();
    const Region& nwell          = L(21, 0);
    const Region& dnwell         = L(12, 0);
    const Region& lvpwell        = L(204, 0);
    const Region& dualgate       = L(55, 0);
    const Region& v5_xtor        = L(112, 1);
    const Region& comp           = L(22, 0);
    const Region& comp_dummy     = L(22, 4);
    const Region& poly2_drawn    = L(30, 0);
    const Region& poly2_dummy    = L(30, 4);
    const Region& pplus          = L(31, 0);
    const Region& nplus          = L(32, 0);
    const Region& sab            = L(49, 0);
    const Region& esd            = L(24, 0);
    const Region& esd_mk         = L(24, 5);
    const Region& nat            = L(5, 0);
    const Region& resistor       = L(62, 0);
    const Region& fusetop        = L(75, 0);
    const Region& fusewindow_d   = L(96, 1);
    const Region& polyfuse       = L(220, 0);
    const Region& mvsd           = L(210, 0);
    const Region& mvpsd          = L(11, 39);
    const Region& schottky_diode = L(241, 0);
    const Region& res_mk         = L(110, 5);
    const Region& ndmy           = L(111, 5);
    const Region& pmndmy         = L(152, 5);
    const Region& cap_mk         = L(117, 5);
    const Region& mos_cap_mk     = L(166, 5);
    const Region& ind_mk         = L(151, 5);
    const Region& drc_bjt        = L(127, 5);
    const Region& lvs_bjt        = L(118, 5);
    const Region& guard_ring_mk  = L(167, 5);
    const Region& otp_mk         = L(173, 5);
    const Region& mtpmark        = L(122, 5);
    const Region& neo_ee_mk      = L(88, 17);
    const Region& sramcore       = L(108, 5);
    const Region& lvs_io         = L(119, 5);
    const Region& lvs_source     = L(100, 8);
    const Region& ldmos_xtor     = L(226, 0);
    const Region& plfuse         = L(125, 5);
    const Region& efuse_mk       = L(80, 5);
    const Region& mcell_feol_mk  = L(11, 17);
    const Region& ymtp_mk        = L(86, 17);
    const Region& pad            = L(37, 0);
    const Region& ubmpperi       = L(183, 0);
    const Region& ubmparray      = L(184, 0);
    const Region& ubmeplate      = L(185, 0);

    const Region& contact        = L(33, 0);
    const Region& m1_drawn       = L(34, 0);
    const Region& m1_slot        = L(34, 3);
    const Region& m1_dummy       = L(34, 4);
    const Region& via1           = L(35, 0);
    const Region& m2_drawn       = L(36, 0);
    const Region& m2_slot        = L(36, 3);
    const Region& m2_dummy       = L(36, 4);
    const Region& via2           = L(38, 0);
    const Region& m3_drawn       = L(42, 0);
    const Region& m3_slot        = L(42, 3);
    const Region& m3_dummy       = L(42, 4);
    const Region& via3           = L(40, 0);
    const Region& m4_drawn       = L(46, 0);
    const Region& m4_slot        = L(46, 3);
    const Region& m4_dummy       = L(46, 4);
    const Region& via4           = L(41, 0);
    const Region& m5_drawn       = L(81, 0);
    const Region& m5_slot        = L(81, 3);
    const Region& m5_dummy       = L(81, 4);

    Region extent_reg = die_bb.valid() ? Region::from_box(die_bb) : E;

    // 3. Core Generic Layers (generic_layers.rb)
    const bool do_prof = (std::getenv("IRONGPU_PROFILE") != nullptr);
    auto prof_t = std::chrono::steady_clock::now();
    auto prof_mark = [&](const char* label) {
        if (!do_prof) return;
        double ms = ms_from(prof_t);
        printf("[PROFILE] %-26s : %9.1f ms\n", label, ms);
        fflush(stdout);
        prof_t = std::chrono::steady_clock::now();
    };
    auto t2 = std::chrono::steady_clock::now();
    // Launch all 7 density dummy unions + core COMP/Poly2 booleans IN PARALLEL!
    int t_par = std::max(1, nthr / 4);
    auto f_comp_all  = std::async(std::launch::async, [&]() { return comp_dummy.empty()  ? comp        : or_fast_disjoint(comp, comp_dummy, t_par); });
    auto f_poly2_all = std::async(std::launch::async, [&]() { return poly2_dummy.empty() ? poly2_drawn : or_fast_disjoint(poly2_drawn, poly2_dummy, t_par); });
    auto f_m1_all    = std::async(std::launch::async, [&]() { return m1_dummy.empty()    ? m1_drawn    : or_fast_disjoint(m1_drawn, m1_dummy, t_par); });
    auto f_m2_all    = std::async(std::launch::async, [&]() { return m2_dummy.empty()    ? m2_drawn    : or_fast_disjoint(m2_drawn, m2_dummy, t_par); });
    auto f_m3_all    = std::async(std::launch::async, [&]() { return m3_dummy.empty()    ? m3_drawn    : or_fast_disjoint(m3_drawn, m3_dummy, t_par); });
    auto f_m4_all    = std::async(std::launch::async, [&]() { return m4_dummy.empty()    ? m4_drawn    : or_fast_disjoint(m4_drawn, m4_dummy, t_par); });
    auto f_m5_all    = std::async(std::launch::async, [&]() { return m5_dummy.empty()    ? m5_drawn    : or_fast_disjoint(m5_drawn, m5_dummy, t_par); });

    auto f_ncomp = std::async(std::launch::async, [&]() { return and_fast(comp, nplus, t_par); });
    auto f_pcomp = std::async(std::launch::async, [&]() { return and_fast(comp, pplus, t_par); });
    auto f_tgate = std::async(std::launch::async, [&]() { return sub_fast(and_fast(poly2_drawn, comp, t_par), res_mk, t_par); });

    Region dnwell_n   = sub_fast(dnwell, lvpwell, t_par);
    Region dnwell_p   = and_fast(dnwell, lvpwell, t_par);
    Region all_nwell  = or_fast(dnwell_n, nwell, t_par);
    Region ncomp      = f_ncomp.get();
    Region pcomp      = f_pcomp.get();
    Region tgate      = f_tgate.get();
    auto f_ncomp_con  = std::async(std::launch::async, [&]() { return sub_fast(ncomp, poly2_drawn, t_par); });
    auto f_pcomp_con  = std::async(std::launch::async, [&]() { return sub_fast(pcomp, poly2_drawn, t_par); });
    Region nactive    = sub_fast(ncomp, all_nwell, t_par);
    Region pactive    = and_fast(pcomp, all_nwell, t_par);
    Region ncomp_con  = f_ncomp_con.get();
    Region pcomp_con  = f_pcomp_con.get();
    Region comp_all   = f_comp_all.get();
    Region poly2_all  = f_poly2_all.get();
    Region m1_all     = f_m1_all.get();
    Region m2_all     = f_m2_all.get();
    Region m3_all     = f_m3_all.get();
    Region m4_all     = f_m4_all.get();
    Region m5_all     = f_m5_all.get();

    auto f_ngate = std::async(std::launch::async, [&]() { return and_fast(nactive, tgate, t_par); });
    auto f_pgate = std::async(std::launch::async, [&]() { return and_fast(pactive, tgate, t_par); });
    Region ptap       = sub_fast(sub_fast(pcomp, all_nwell, t_par), res_mk, t_par);
    Region ntap       = sub_fast(and_fast(ncomp, all_nwell, t_par), res_mk, t_par);
    Region ngate      = f_ngate.get();
    Region pgate      = f_pgate.get();
    Region ntap_dn    = and_fast(ntap, dnwell_n, t_par);
    Region natcomp    = and_fast(nat, comp, t_par);
    Region natcomp_con = sub_fast(natcomp, poly2_drawn, t_par);

    Region mv_mask    = or_fast(dualgate, v5_xtor, nthr);
    Region dnwell_3p3v = rel_not_int(dnwell, mv_mask, nthr);
    Region dnwell_56v  = rel_int(dnwell, mv_mask, nthr);
    Region lvpwell_dn  = rel_int(lvpwell, dnwell, nthr);
    Region lvpwell_out = rel_not_int(lvpwell, dnwell, nthr);
    Region lvpwell_dn3p3v = and_fast(lvpwell, dnwell_3p3v, nthr);
    Region lvpwell_dn56v  = and_fast(lvpwell, dnwell_56v, nthr);
    Region nwell_dn    = rel_int(nwell, dnwell, nthr);
    Region nwell_n_dn  = rel_not_int(nwell, dnwell, nthr);

    Region v4_no_mim   = fusetop.empty() ? via4 : sub_fast(via4, fusetop, nthr);
    Region v4_mim      = fusetop.empty() ? E    : and_fast(via4, fusetop, nthr);

    // 4. Native 17-Layer 3D Electrical Connectivity (ASYNC — overlaps 100% with Step 5 derivation!)
    prof_mark("3_core_generic_layers");
    conn::GF180ConnectivityInput ci;
    ci.dnwell_n = &dnwell_n; ci.nwell = &nwell; ci.lvp_out = &lvpwell_out; ci.lvp_dn = &lvpwell_dn;
    ci.mvsd = &mvsd; ci.mvpsd = &mvpsd;
    ci.ncomp_con = &ncomp_con; ci.pcomp_con = &pcomp_con; ci.nat_con = &natcomp_con;
    ci.poly2 = &poly2_drawn; ci.contact = &contact;
    ci.m1 = &m1_drawn; ci.v1 = &via1; ci.m2 = &m2_drawn; ci.v2 = &via2;
    ci.m3 = &m3_drawn; ci.v3 = &via3; ci.m4 = &m4_drawn;
    ci.v4_no_mim = &v4_no_mim; ci.v4_mim = &v4_mim; ci.m5 = &m5_drawn; ci.fusetop = &fusetop;
    int conn_thr = std::max(1, nthr / 8);
    auto conn_fut = std::async(std::launch::async, [&, ci, conn_thr]() {
        auto tc0 = std::chrono::steady_clock::now();
        auto res = conn::extract_gf180_connectivity(ci, conn_thr);
        return std::make_pair(std::move(res), ms_from(tc0));
    });

    // Optional: Direct 11-Stage 3D Antenna IG3A0001 export — ASYNC, overlaps 100% with Step 5 derive & Step 8 export!
    int ant_thr = std::max(1, nthr / 4);
    std::future<std::tuple<bool, uint32_t, uint32_t, double>> ant_fut;
    if (!opt.antenna3d_path.empty()) {
        ant_fut = std::async(std::launch::async, [&, ant_thr]() -> std::tuple<bool, uint32_t, uint32_t, double> {
            auto ta0 = std::chrono::steady_clock::now();
            Region nom_gate   = sub_fast(tgate, dualgate, ant_thr);
            Region thick_gate = and_fast(tgate, dualgate, ant_thr);
            Region n_diode    = sub_fast(ncomp_con, nwell, ant_thr);
            Region p_diode    = and_fast(pcomp_con, nwell, ant_thr);
            conn::GF180AntennaInput ai;
            ai.nom_gate = &nom_gate; ai.thick_gate = &thick_gate;
            ai.n_diode = &n_diode; ai.p_diode = &p_diode;
            ai.nwell = &nwell; ai.ntap = &ntap; ai.poly2 = &poly2_drawn;
            ai.contact = &contact; ai.m1 = &m1_drawn; ai.v1 = &via1;
            ai.m2 = &m2_drawn; ai.v2 = &via2; ai.m3 = &m3_drawn; ai.v3 = &via3;
            ai.m4 = &m4_drawn; ai.fusetop = &fusetop; ai.v4_no_mim = &v4_no_mim; ai.v4_mim = &v4_mim; ai.m5 = &m5_drawn;
            ai.dbu_um = 0.001; // flat coordinates are already in exact nm!
            ai.metal_top = opt.metal_top;
            uint32_t an = 0, al = 0;
            bool ok = conn::write_gf180_antenna_3d_bin(ai, opt.antenna3d_path, &an, &al, ant_thr);
            return std::make_tuple(ok, an, al, ms_from(ta0));
        });
    }

    // =========================================================================
    // 5. FEOL & BEOL Parallel Derivation (overlaps MSLOT+DCF1a concurrently with FEOL!)
    // =========================================================================
    prof_t = std::chrono::steady_clock::now();
    int thr_hi = std::max(1, nthr / 8);
    int thr_q  = std::max(1, nthr / 16);

    // Background Stream A1: MSLOT 1..5 (via_s200 + metal slotting)
    struct MslotOut {
        Region top_dont_slot_raw, m4_dont_slot_raw;
        Region m1_slotted, m2_slotted, m3_slotted, m4_slotted, m5_slotted;
    };
    auto mslot_fut = std::async(std::launch::async, [&]() -> MslotOut {
        auto t_bg0 = std::chrono::steady_clock::now();
        MslotOut r;
        int32_t d5um = um(5.0), d200 = um(0.20);
        r.top_dont_slot_raw = or_fast(or_fast(or_fast(and_fast(m5_drawn, pad, thr_q), and_fast(m5_drawn, fusewindow_d, thr_q), thr_q),
                                              or_fast(and_fast(m5_drawn, ubmpperi, thr_q), and_fast(m5_drawn, ubmparray, thr_q), thr_q), thr_q),
                                      and_fast(m5_drawn, ubmeplate, thr_q), thr_q);
        r.m4_dont_slot_raw = fusetop.empty() ? E : and_fast(m4_drawn, fusetop, thr_q);
        // Exact Pigeonhole-Proved Wide-Metal MSLOT Filter (100% bit-exact for MAX_WIDTH 30000!):
        // Any polygon with min(w,h) <= 30 um can NEVER violate MAX_WIDTH 30000 after subtracting slots/vias;
        // furthermore, any 30 um disk/square MUST 100%-cover >=1 10x10 um grid tile!
        // Only tiles with >=98% metal coverage (+/- 35 um halo) ever need exact via_s200 subtraction!
        auto make_slotted = [&](const Region& mdr, const Region& msl, const Region& vb_raw, const Region& va_raw, const Region& dsr, int mt) -> Region {
            if (mdr.empty()) return E;
            const int32_t W30 = um(30.0);
            Region wide;
            wide.is_merged = mdr.is_merged;
            wide.all_ortho = true; wide.all_boxes = true;
            for (const auto& p : mdr.polys) {
                if (p.bbox.width() > W30 && p.bbox.height() > W30) {
                    wide.polys.push_back(p);
                    wide.bbox.merge(p.bbox);
                    if (!p.all_ortho) wide.all_ortho = false;
                    if (!p.is_box) wide.all_boxes = false;
                }
            }
            if (wide.empty()) return E;
            Region cur = msl.empty() ? wide : sub_fast(wide, msl, mt);
            if (!dsr.empty() && !cur.empty()) cur = sub_fast(cur, sized(dsr, d5um, true, mt), mt);
            if (cur.empty()) return E;

            // Exact 2x2 um tile + 13-cell '+'-cross coverage proof (works for BOTH ortho & 45-deg polygons!):
            // Any 30 um-diameter solid disk has horizontal & vertical chords >= 30 um through its center,
            // so it MUST 100%-cover >= 13 consecutive 2 um tiles horizontally (26 um) AND >= 13 vertically (26 um)!
            // Meanwhile 5 um PDN stripes and 25 um core rings cover <= 12 consecutive 2 um tiles (24 um < 26 um)
            // -> proved 100% clean in ~25 ms with 100% bit-exact MAX_WIDTH 30000 parity!
            if (cur.bbox.width() > um(100.0) && cur.bbox.height() > um(100.0)) {
                const int32_t CELL = um(2.0);
                int gx = (int)((cur.bbox.width()  + CELL - 1) / CELL);
                int gy = (int)((cur.bbox.height() + CELL - 1) / CELL);
                if (gx > 0 && gy > 0 && (int64_t)gx * gy <= 8000000) {
                    std::vector<float> tile_area((size_t)gx * gy, 0.0f);
                    std::vector<Box32> boxes;
                    std::vector<const Poly*> diag_polys;
                    for (const auto& p : cur.polys) {
                        if (p.is_box) boxes.push_back(p.bbox);
                        else if (p.all_ortho) conn::decompose_giant_ortho_to_boxes(p, boxes, mt);
                        else diag_polys.push_back(&p);
                    }
                    for (const auto& b : boxes) {
                        int x0 = std::max(0, (b.x0 - cur.bbox.x0) / CELL);
                        int x1 = std::min(gx - 1, (b.x1 - 1 - cur.bbox.x0) / CELL);
                        int y0 = std::max(0, (b.y0 - cur.bbox.y0) / CELL);
                        int y1 = std::min(gy - 1, (b.y1 - 1 - cur.bbox.y0) / CELL);
                        for (int ty = y0; ty <= y1; ++ty) {
                            int32_t cy0 = cur.bbox.y0 + ty * CELL, cy1 = cy0 + CELL;
                            int32_t oy = std::min(b.y1, cy1) - std::max(b.y0, cy0);
                            if (oy <= 0) continue;
                            for (int tx = x0; tx <= x1; ++tx) {
                                int32_t cx0 = cur.bbox.x0 + tx * CELL, cx1 = cx0 + CELL;
                                int32_t ox = std::min(b.x1, cx1) - std::max(b.x0, cx0);
                                if (ox > 0) tile_area[(size_t)ty * gx + tx] += (float)((double)ox * (double)oy);
                            }
                        }
                    }
                    for (const Poly* dp : diag_polys) {
                        struct Seg { double x0, y0, x1, y1; };
                        std::vector<Seg> segs;
                        auto add_r = [&](const std::vector<Pt32>& r) {
                            for (size_t i = 0; i < r.size(); ++i) {
                                Pt32 a = r[i], b = r[(i + 1) % r.size()];
                                if (a.y != b.y) segs.push_back({(double)a.x, (double)a.y, (double)b.x, (double)b.y});
                            }
                        };
                        add_r(dp->hull);
                        for (const auto& h : dp->holes) add_r(h);
                        int y0 = std::max(0, (dp->bbox.y0 - cur.bbox.y0) / CELL);
                        int y1 = std::min(gy - 1, (dp->bbox.y1 - 1 - cur.bbox.y0) / CELL);
                        std::vector<double> xs;
                        for (int ty = y0; ty <= y1; ++ty) {
                            double py = (double)(cur.bbox.y0 + ty * CELL) + 0.5 * (double)CELL;
                            xs.clear();
                            for (const auto& sg : segs) {
                                if ((sg.y0 <= py && sg.y1 > py) || (sg.y1 <= py && sg.y0 > py)) {
                                    xs.push_back(sg.x0 + (py - sg.y0) * (sg.x1 - sg.x0) / (sg.y1 - sg.y0));
                                }
                            }
                            if (xs.size() < 2) continue;
                            std::sort(xs.begin(), xs.end());
                            for (size_t k = 0; k + 1 < xs.size(); k += 2) {
                                double ax = xs[k], bx = xs[k + 1];
                                if (bx <= ax) continue;
                                int tx0 = std::max(0, (int)std::floor((ax - cur.bbox.x0) / CELL));
                                int tx1 = std::min(gx - 1, (int)std::floor((bx - cur.bbox.x0) / CELL));
                                for (int tx = tx0; tx <= tx1; ++tx) {
                                    double cx0 = cur.bbox.x0 + (double)tx * CELL, cx1 = cx0 + CELL;
                                    double ox = std::min(bx, cx1) - std::max(ax, cx0);
                                    if (ox > 0.0) tile_area[(size_t)ty * gx + tx] += (float)(ox * (double)CELL);
                                }
                            }
                        }
                    }
                    float thresh = (float)(0.95 * (double)CELL * (double)CELL);
                    // Build horizontal and vertical consecutive full-cell run lengths (O(gx*gy)!)
                    std::vector<uint16_t> hrun((size_t)gx * gy, 0), vrun((size_t)gx * gy, 0);
                    for (int ty = 0; ty < gy; ++ty) {
                        uint16_t run = 0;
                        for (int tx = 0; tx < gx; ++tx) {
                            size_t id = (size_t)ty * gx + tx;
                            run = (tile_area[id] >= thresh) ? (uint16_t)(run + 1) : 0;
                            hrun[id] = run;
                        }
                        // Propagate total run length back across the run!
                        for (int tx = gx - 2; tx >= 0; --tx) {
                            size_t id = (size_t)ty * gx + tx;
                            if (hrun[id] > 0 && hrun[id + 1] > hrun[id]) hrun[id] = hrun[id + 1];
                        }
                    }
                    for (int tx = 0; tx < gx; ++tx) {
                        uint16_t run = 0;
                        for (int ty = 0; ty < gy; ++ty) {
                            size_t id = (size_t)ty * gx + tx;
                            run = (tile_area[id] >= thresh) ? (uint16_t)(run + 1) : 0;
                            vrun[id] = run;
                        }
                        for (int ty = gy - 2; ty >= 0; --ty) {
                            size_t id = (size_t)ty * gx + tx;
                            if (vrun[id] > 0 && vrun[id + gx] > vrun[id]) vrun[id] = vrun[id + gx];
                        }
                    }
                    Region hot_boxes;
                    for (int ty = 0; ty < gy; ++ty) {
                        for (int tx = 0; tx < gx; ++tx) {
                            size_t id = (size_t)ty * gx + tx;
                            if (hrun[id] >= 13 && vrun[id] >= 13) {
                                int32_t hx0 = cur.bbox.x0 + tx * CELL - um(32.0);
                                int32_t hy0 = cur.bbox.y0 + ty * CELL - um(32.0);
                                hot_boxes.polys.push_back(Poly::from_box({hx0, hy0, hx0 + CELL + um(64.0), hy0 + CELL + um(64.0)}));
                            }
                        }
                    }
                    if (hot_boxes.empty()) return E; // Mathematically proved: ZERO 30 um solid regions anywhere!
                    hot_boxes.recompute_meta();
                    Region hot = merge_region(hot_boxes, mt);
                    int32_t grid_ox = cur.bbox.x0, grid_oy = cur.bbox.y0;
                    cur = and_fast(cur, hot, mt);
                    if (cur.empty()) return E;
                    Region hot_s = (!vb_raw.empty() || !va_raw.empty()) ? sized(hot, d200, true, mt) : E;
                    Region vb_loc = !vb_raw.empty() ? rel_ov(vb_raw, hot_s, mt) : E;
                    Region va_loc = !va_raw.empty() ? rel_ov(va_raw, hot_s, mt) : E;
                    // Exact Via-Perforation Pigeonhole Filter (proved in formal/FastTrapProof.lean!):
                    // Any 30 um solid disk/square MUST 100%-cover >=13 consecutive 2 um tiles horizontally
                    // and >=13 vertically with ZERO interior overlap with any sized(via, 200 nm) box!
                    if (!vb_loc.empty() || !va_loc.empty()) {
                        std::vector<uint8_t> has_hole((size_t)gx * gy, 0);
                        auto mark_vias = [&](const Region& vr) {
                            for (const auto& p : vr.polys) {
                                if (!p.is_box) continue; // conservative for non-box shapes
                                int64_t hx0 = (int64_t)p.bbox.x0 - d200, hy0 = (int64_t)p.bbox.y0 - d200;
                                int64_t hx1 = (int64_t)p.bbox.x1 + d200, hy1 = (int64_t)p.bbox.y1 + d200;
                                if (hx1 <= grid_ox || hy1 <= grid_oy) continue;
                                int x0 = std::max(0, (int)((hx0 - grid_ox) >= 0 ? (hx0 - grid_ox) / CELL : -((- (hx0 - grid_ox) + CELL - 1) / CELL)));
                                int x1 = std::min(gx - 1, (int)((hx1 - 1 - grid_ox) / CELL));
                                int y0 = std::max(0, (int)((hy0 - grid_oy) >= 0 ? (hy0 - grid_oy) / CELL : -((- (hy0 - grid_oy) + CELL - 1) / CELL)));
                                int y1 = std::min(gy - 1, (int)((hy1 - 1 - grid_oy) / CELL));
                                for (int ty = y0; ty <= y1; ++ty) {
                                    for (int tx = x0; tx <= x1; ++tx) has_hole[(size_t)ty * gx + tx] = 1;
                                }
                            }
                        };
                        mark_vias(vb_loc);
                        mark_vias(va_loc);
                        std::fill(hrun.begin(), hrun.end(), 0);
                        std::fill(vrun.begin(), vrun.end(), 0);
                        for (int ty = 0; ty < gy; ++ty) {
                            uint16_t run = 0;
                            for (int tx = 0; tx < gx; ++tx) {
                                size_t id = (size_t)ty * gx + tx;
                                run = (tile_area[id] >= thresh && !has_hole[id]) ? (uint16_t)(run + 1) : 0;
                                hrun[id] = run;
                            }
                            for (int tx = gx - 2; tx >= 0; --tx) {
                                size_t id = (size_t)ty * gx + tx;
                                if (hrun[id] > 0 && hrun[id + 1] > hrun[id]) hrun[id] = hrun[id + 1];
                            }
                        }
                        for (int tx = 0; tx < gx; ++tx) {
                            uint16_t run = 0;
                            for (int ty = 0; ty < gy; ++ty) {
                                size_t id = (size_t)ty * gx + tx;
                                run = (tile_area[id] >= thresh && !has_hole[id]) ? (uint16_t)(run + 1) : 0;
                                vrun[id] = run;
                            }
                            for (int ty = gy - 2; ty >= 0; --ty) {
                                size_t id = (size_t)ty * gx + tx;
                                if (vrun[id] > 0 && vrun[id + gx] > vrun[id]) vrun[id] = vrun[id + gx];
                            }
                        }
                        Region hot_boxes2;
                        for (int ty = 0; ty < gy; ++ty) {
                            for (int tx = 0; tx < gx; ++tx) {
                                size_t id = (size_t)ty * gx + tx;
                                if (hrun[id] >= 13 && vrun[id] >= 13) {
                                    int32_t hx0 = grid_ox + tx * CELL - um(32.0);
                                    int32_t hy0 = grid_oy + ty * CELL - um(32.0);
                                    hot_boxes2.polys.push_back(Poly::from_box({hx0, hy0, hx0 + CELL + um(64.0), hy0 + CELL + um(64.0)}));
                                }
                            }
                        }
                        if (hot_boxes2.empty()) return E; // Mathematically proved: ZERO 30 um solid regions after via perforation!
                        hot_boxes2.recompute_meta();
                        Region hot2 = merge_region(hot_boxes2, mt);
                        cur = and_fast(cur, hot2, mt);
                        if (cur.empty()) return E;
                        Region hot2_s = sized(hot2, d200, true, mt);
                        if (!vb_loc.empty()) vb_loc = rel_ov(vb_loc, hot2_s, mt);
                        if (!va_loc.empty()) va_loc = rel_ov(va_loc, hot2_s, mt);
                    }
                    if (!vb_loc.empty()) cur = sub_fast(cur, sized(vb_loc, d200, true, mt), mt);
                    if (!va_loc.empty() && !cur.empty()) cur = sub_fast(cur, sized(va_loc, d200, true, mt), mt);
                    return cur;
                }
            }
            if (!vb_raw.empty() && !cur.empty()) {
                Region vb_loc = filter_bbox_window(vb_raw, cur.bbox, d200);
                if (!vb_loc.empty()) cur = sub_fast(cur, sized(vb_loc, d200, true, mt), mt);
            }
            if (!va_raw.empty() && !cur.empty()) {
                Region va_loc = filter_bbox_window(va_raw, cur.bbox, d200);
                if (!va_loc.empty()) cur = sub_fast(cur, sized(va_loc, d200, true, mt), mt);
            }
            return cur;
        };
        auto fm1 = std::async(std::launch::async, [&]() { return make_slotted(m1_drawn, m1_slot, contact, via1, E, thr_q); });
        auto fm2 = std::async(std::launch::async, [&]() { return make_slotted(m2_drawn, m2_slot, via1,    via2, E, thr_q); });
        auto fm3 = std::async(std::launch::async, [&]() { return make_slotted(m3_drawn, m3_slot, via2,    via3, E, thr_q); });
        auto fm4 = std::async(std::launch::async, [&]() { return make_slotted(m4_drawn, m4_slot, via3,    via4, r.m4_dont_slot_raw, thr_q); });
        r.m5_slotted = make_slotted(m5_drawn, m5_slot, via4, E, r.top_dont_slot_raw, thr_q);
        r.m1_slotted = fm1.get();
        r.m2_slotted = fm2.get();
        r.m3_slotted = fm3.get();
        r.m4_slotted = fm4.get();
        if (do_prof) { printf("[PROFILE] BG_mslot_1_5               : %9.1f ms\n", ms_from(t_bg0)); fflush(stdout); }
        return r;
    });

    // Background Stream A2: DCF.1a keepout (runs concurrently with MSLOT + 5a + 5b + 5c + 5d!)
    auto dcf1a_fut = std::async(std::launch::async, [&]() -> Region {
        auto t_bg1 = std::chrono::steady_clock::now();
        int32_t d1u = um(1.0), d2u = um(2.0);
        int t_ring = std::max(2, thr_hi / 2);
        auto f_nw  = std::async(std::launch::async, [&]() { return nwell.empty()    ? E : sub_fast(sized(nwell,    d1u, true, t_ring), sized(nwell,    -d1u, true, t_ring), t_ring); });
        auto f_dn  = std::async(std::launch::async, [&]() { return dnwell.empty()   ? E : sub_fast(sized(dnwell,   d2u, true, t_ring), sized(dnwell,   -d2u, true, t_ring), t_ring); });
        auto f_lpw = std::async(std::launch::async, [&]() { return lvpwell.empty()  ? E : sub_fast(sized(lvpwell,  d1u, true, t_ring), sized(lvpwell,  -d1u, true, t_ring), t_ring); });
        Region dg_ring  = dualgate.empty() ? E : sub_fast(sized(dualgate, d1u, true, t_ring), sized(dualgate, -d1u, true, t_ring), t_ring);
        Region nw_ring  = f_nw.get();
        Region dn_ring  = f_dn.get();
        Region lpw_ring = f_lpw.get();
        Region dcf1a_keepout = or_fast(or_fast(or_fast(ndmy, res_mk, thr_hi), or_fast(pad, ind_mk, thr_hi), thr_hi),
                                       or_fast(or_fast(nw_ring, dn_ring, thr_hi), or_fast(lpw_ring, dg_ring, thr_hi), thr_hi), thr_hi);
        // Exact De Morgan identity: (extent \ comp_all) \ keepout == extent \ (comp_all U keepout) (avoids 2x giant Swiss-cheese sub!)
        Region out = sub_fast(extent_reg, or_fast(comp_all, dcf1a_keepout, thr_hi), thr_hi);
        if (do_prof) { printf("[PROFILE] BG_dcf1a                   : %9.1f ms\n", ms_from(t_bg1)); fflush(stdout); }
        return out;
    });

    // Background Stream A3: eFuse (runs concurrently with 5a + 5b + 5c + 5d — hides ~7.7s!)
    struct EfuseOut {
        Region ef_cathode, ef_anode, ef_plfuse, ef_cont_cat, ef_cont_ano, ef_excl_sep, ef_vio;
    };
    auto efuse_fut = std::async(std::launch::async, [&]() -> EfuseOut {
        auto t_ef = std::chrono::steady_clock::now();
        EfuseOut eo;
        if (!efuse_mk.empty() || !plfuse.empty()) {
            int t_ef_thr = std::max(2, nthr / 4);
            const int32_t ef_pad = um(5.0);
            Box32 ef_bb = Box32::empty_bb();
            if (!plfuse.empty()) ef_bb.merge(plfuse.bbox);
            if (!efuse_mk.empty()) ef_bb.merge(efuse_mk.bbox);
            Region poly_loc = filter_bbox_window(poly2_drawn, ef_bb, ef_pad);
            Region cont_loc = filter_bbox_window(contact, ef_bb, ef_pad);
            Region pp_loc   = filter_bbox_window(pplus, ef_bb, ef_pad);
            Region ef_mk_pp = and_fast(efuse_mk, pp_loc, t_ef_thr);
            eo.ef_plfuse    = and_fast(plfuse, efuse_mk, t_ef_thr);
            Region poly_ef  = and_fast(poly_loc, efuse_mk, t_ef_thr);
            eo.ef_cathode   = sub_fast(poly_ef, or_fast(lvs_source, plfuse, t_ef_thr), t_ef_thr);
            eo.ef_anode     = and_fast(poly_ef, lvs_source, t_ef_thr);
            eo.ef_cont_cat  = and_fast(cont_loc, eo.ef_cathode, t_ef_thr);
            eo.ef_cont_ano  = and_fast(cont_loc, eo.ef_anode, t_ef_thr);
            Region comp_ef  = filter_bbox_window(comp, ef_bb, ef_pad);
            Region np_ef    = filter_bbox_window(nplus, ef_bb, ef_pad);
            Region esd_ef   = filter_bbox_window(esd, ef_bb, ef_pad);
            Region sab_ef   = filter_bbox_window(sab, ef_bb, ef_pad);
            Region res_ef   = filter_bbox_window(resistor, ef_bb, ef_pad);
            eo.ef_excl_sep  = or_fast(or_fast(or_fast(comp_ef, np_ef, t_ef_thr), or_fast(esd_ef, sab_ef, t_ef_thr), t_ef_thr), res_ef, t_ef_thr);
            Region plf_ok2  = rel_int(plfuse, sub_fast(poly_loc, plfuse, t_ef_thr), t_ef_thr, 2, 2);
            eo.ef_vio = rel_not_in(rel_int(or_fast(poly_loc, plfuse, t_ef_thr), efuse_mk, t_ef_thr), ef_mk_pp, t_ef_thr);
            eo.ef_vio = or_fast(eo.ef_vio, rel_in(or_fast(sub_fast(plfuse, plf_ok2, t_ef_thr), sub_fast(plfuse, poly_loc, t_ef_thr), t_ef_thr), efuse_mk, t_ef_thr), t_ef_thr);
            eo.ef_vio = or_fast(eo.ef_vio, sub_fast(rel_int(sub_fast(poly_ef, plfuse, t_ef_thr), lvs_source, t_ef_thr), lvs_source, t_ef_thr), t_ef_thr);
            eo.ef_vio = or_fast(eo.ef_vio, and_fast(sub_fast(lvs_source, poly_loc, t_ef_thr), efuse_mk, t_ef_thr), t_ef_thr);
            eo.ef_vio = or_fast(eo.ef_vio, sub_fast(rel_not_out(lvs_source, efuse_mk, t_ef_thr), efuse_mk, t_ef_thr), t_ef_thr);
            eo.ef_vio = or_fast(eo.ef_vio, rel_int(plfuse, cont_loc, t_ef_thr), t_ef_thr);
            eo.ef_vio = or_fast(eo.ef_vio, rel_not_cov(eo.ef_cathode, cont_loc, t_ef_thr, 4, 4), t_ef_thr);
            eo.ef_vio = or_fast(eo.ef_vio, rel_not_cov(eo.ef_anode, cont_loc, t_ef_thr, 4, 4), t_ef_thr);
            Region m1_ef = filter_bbox_window(m1_all, ef_bb, um(1.0));
            Region m2_ef = filter_bbox_window(m2_all, ef_bb, um(1.0));
            Region plf_clean = rel_out(rel_out(rel_out(plfuse, eo.ef_excl_sep, t_ef_thr), m1_ef, t_ef_thr), m2_ef, t_ef_thr);
            eo.ef_vio = or_fast(eo.ef_vio, sub_fast(plfuse, plf_clean, t_ef_thr), t_ef_thr);
            if (do_prof) { printf("[PROFILE] BG_efuse                   : %9.1f ms\n", ms_from(t_ef)); fflush(stdout); }
        }
        return eo;
    });

    // Background Stream A4: GuardRing (runs concurrently with 5a + 5b + 5c + 5d — hides ~6.9s!)
    struct GuardRingOut {
        Region gr_comp, gr1_vio, gr3_vio, gr11_vio;
        Region gr_comp_out, gr_nw_out, gr_pl_out;
        Region gr_m1_out, gr_m2_out, gr_m3_out, gr_m4_out, gr_m5_out;
        Region gr_m1_in, gr_m2_in, gr_m3_in, gr_m4_in, gr_m5_in, gr_pcomp_in;
    };
    auto gr_fut = std::async(std::launch::async, [&]() -> GuardRingOut {
        auto t_gr = std::chrono::steady_clock::now();
        GuardRingOut g;
        if (!guard_ring_mk.empty()) {
            int t_gr_thr = std::max(2, nthr / 4);
            g.gr_comp     = rel_int(comp, guard_ring_mk, t_gr_thr);
            g.gr1_vio     = sub_fast(guard_ring_mk, g.gr_comp, t_gr_thr);
            g.gr3_vio     = sub_fast(g.gr_comp, pplus, t_gr_thr);
            g.gr11_vio    = rel_not_int(guard_ring_mk, pad, t_gr_thr);
            g.gr_comp_out = rel_out(comp, guard_ring_mk, t_gr_thr);
            g.gr_nw_out   = rel_out(nwell, guard_ring_mk, t_gr_thr);
            g.gr_pl_out   = rel_out(poly2_all, guard_ring_mk, t_gr_thr);
            g.gr_m1_out   = rel_out(m1_all, guard_ring_mk, t_gr_thr);
            g.gr_m2_out   = rel_out(m2_all, guard_ring_mk, t_gr_thr);
            g.gr_m3_out   = rel_out(m3_all, guard_ring_mk, t_gr_thr);
            g.gr_m4_out   = rel_out(m4_all, guard_ring_mk, t_gr_thr);
            g.gr_m5_out   = rel_out(m5_all, guard_ring_mk, t_gr_thr);
            g.gr_m1_in    = and_fast(m1_all, guard_ring_mk, t_gr_thr);
            g.gr_m2_in    = and_fast(m2_all, guard_ring_mk, t_gr_thr);
            g.gr_m3_in    = and_fast(m3_all, guard_ring_mk, t_gr_thr);
            g.gr_m4_in    = and_fast(m4_all, guard_ring_mk, t_gr_thr);
            g.gr_m5_in    = and_fast(m5_all, guard_ring_mk, t_gr_thr);
            g.gr_pcomp_in = and_fast(pcomp, guard_ring_mk, t_gr_thr);
            if (do_prof) { printf("[PROFILE] BG_guardring               : %9.1f ms\n", ms_from(t_gr)); fflush(stdout); }
        }
        return g;
    });

    // Background Stream B: Poly2 (poly2.rb) — launched EARLY (before 5a!) and internally split for 3x speedup!
    struct Poly2Out {
        Region poly2_lv, poly2_mv, poly2_pl1_lv, poly2_pl1_mv, poly2_pl1a_lv, poly2_pl1a_mv;
        Region gate_lv, ngate_56v, pgate_56v, gate_5v_n, gate_5v_p, gate_6v_n, gate_6v_p;
        Region pl2_lv_vio, pl2_5vn_vio, pl2_5vp_vio, pl2_6vn_vio, pl2_6vp_vio, poly_pl3a;
        Region poly_pl_lv, poly_pl_mv, comp_pl, pl4_lv_vio, pl4_mv_vio, poly_pl5a_mv;
        Region pl6_vio, pl7_lv_vio, pl7_mv_vio, pl9_vio, pl11_vio, pl12_vio;
    };
    int thr_p2 = std::max(4, nthr / 3);
    auto poly2_fut = std::async(std::launch::async, [&]() -> Poly2Out {
        auto t_p2 = std::chrono::steady_clock::now();
        Poly2Out o;
        // Run independent Poly2 sub-graphs (PL4, PL1/PL2_lv, PL2_mv, PL3a/PL6/PL9-12) in parallel!
        auto f_pl369 = std::async(std::launch::async, [&]() {
            Region p3a = sub_fast(or_fast(tgate, sub_fast(poly2_drawn, comp, thr_p2), thr_p2), otp_mk, thr_p2);
            Region p6  = edge::poly_90_corners_in_region(sub_fast(poly2_drawn, ymtp_mk, thr_p2), sub_fast(comp, ymtp_mk, thr_p2), thr_p2);
            Region p9  = dualgate.empty() ? E : rel_int(rel_int(poly2_drawn, sub_fast(poly2_drawn, mv_mask, thr_p2), thr_p2),
                                                        and_fast(poly2_drawn, dualgate, thr_p2), thr_p2);
            Region p11 = v5_xtor.empty() ? E : rel_not_int(v5_xtor, or_fast(dualgate, otp_mk, thr_p2), thr_p2);
            Region p12 = v5_xtor.empty() ? E : sub_fast(rel_int(rel_int(comp, poly2_drawn, thr_p2), v5_xtor, thr_p2), v5_xtor, thr_p2);
            return std::make_tuple(std::move(p3a), std::move(p6), std::move(p9), std::move(p11), std::move(p12));
        });
        auto f_pl2_mv = std::async(std::launch::async, [&]() {
            Region ng56 = and_fast(ngate, dualgate, thr_p2);
            Region pg56 = and_fast(pgate, dualgate, thr_p2);
            Region g5n  = and_fast(ng56, v5_xtor, thr_p2);
            Region g5p  = and_fast(pg56, v5_xtor, thr_p2);
            Region g6n  = sub_fast(ng56, v5_xtor, thr_p2);
            Region g6p  = sub_fast(pg56, v5_xtor, thr_p2);
            Region v5n  = edge::gate_len_vio(g5n, comp, um(0.60), thr_p2);
            Region v5p  = edge::gate_len_vio(g5p, comp, um(0.50), thr_p2);
            Region v6n  = edge::gate_len_vio(g6n, comp, um(0.70), thr_p2);
            Region v6p  = edge::gate_len_vio(g6p, comp, um(0.55), thr_p2);
            return std::make_tuple(std::move(ng56), std::move(pg56), std::move(g5n), std::move(g5p),
                                   std::move(g6n), std::move(g6p), std::move(v5n), std::move(v5p),
                                   std::move(v6n), std::move(v6p));
        });
        o.poly2_lv = rel_not_int(poly2_drawn, mv_mask, thr_p2);
        o.poly2_mv = rel_int(poly2_drawn, mv_mask, thr_p2);

        o.poly_pl_lv = rel_not_int(rel_not_int(o.poly2_lv, otp_mk, thr_p2), ymtp_mk, thr_p2);
        o.poly_pl_mv = rel_not_int(rel_not_int(o.poly2_mv, otp_mk, thr_p2), ymtp_mk, thr_p2);
        o.comp_pl    = rel_not_int(rel_not_int(comp, otp_mk, thr_p2), ymtp_mk, thr_p2);
        auto f_pl4 = std::async(std::launch::async, [&]() {
            int32_t d220 = um(0.22);
            auto comp_pl_e = (!o.poly_pl_lv.empty() || !o.poly_pl_mv.empty()) ? edge::region_to_edges(o.comp_pl) : std::vector<DirEdge>{};
            auto edges_all_ortho = [](const std::vector<DirEdge>& es) {
                for (const auto& e : es) if (e.a.x != e.b.x && e.a.y != e.b.y) return false;
                return true;
            };
            std::vector<DirEdge> ge_lv, ge_mv;
            if (!o.poly_pl_lv.empty() && !o.comp_pl.empty()) {
                ge_lv = edge::clip_edges_with_region(comp_pl_e, o.poly_pl_lv, 0, thr_p2);
            }
            if (!o.poly_pl_mv.empty() && !o.comp_pl.empty()) {
                auto ce_mv = edge::edges_outside_region(edge::edges_outside_region(comp_pl_e, mvsd, thr_p2), mvpsd, thr_p2);
                ge_mv = edge::clip_edges_with_region(ce_mv, o.poly_pl_mv, 0, thr_p2);
            }
            bool lv_ortho = edges_all_ortho(ge_lv);
            bool mv_ortho = edges_all_ortho(ge_mv);
            // Exact L_inf Minkowski identity (proved in formal/FastTrapProof.lean!):
            // Any orthogonal edge extended out by d220 is strictly inside comp_pl (+) [-d220, d220]^2,
            // so sized(comp_pl, d220) is ONLY needed when ge actually contains a non-orthogonal edge!
            Region comp_pl_s220 = (!lv_ortho || !mv_ortho) ? sized(o.comp_pl, d220, true, thr_p2) : E;
            Region p4l = E, p4m = E;
            if (!ge_lv.empty()) {
                Region ext = edge::edges_extended_out(ge_lv, d220, thr_p2);
                p4l = sub_fast(lv_ortho ? ext : and_fast(ext, comp_pl_s220, thr_p2), o.poly_pl_lv, thr_p2);
            }
            if (!ge_mv.empty()) {
                Region ext = edge::edges_extended_out(ge_mv, d220, thr_p2);
                p4m = sub_fast(mv_ortho ? ext : and_fast(ext, comp_pl_s220, thr_p2), o.poly_pl_mv, thr_p2);
            }
            return std::make_pair(std::move(p4l), std::move(p4m));
        });
        o.poly_pl5a_mv = rel_out(rel_out(rel_out(o.poly_pl_mv, sramcore, thr_p2), mvsd, thr_p2), mvpsd, thr_p2);

        o.poly2_pl1_lv  = sub_fast(rel_out(o.poly2_lv, plfuse, thr_p2), ymtp_mk, thr_p2);
        o.poly2_pl1_mv  = sub_fast(rel_out(o.poly2_mv, plfuse, thr_p2), ymtp_mk, thr_p2);
        o.poly2_pl1a_lv = plfuse.empty() ? E : rel_in(o.poly2_lv, plfuse, thr_p2);
        o.poly2_pl1a_mv = plfuse.empty() ? E : rel_in(o.poly2_mv, plfuse, thr_p2);

        o.gate_lv       = sub_fast(sub_fast(rel_int(tgate, o.poly2_lv, thr_p2), otp_mk, thr_p2), ymtp_mk, thr_p2);
        o.pl2_lv_vio    = edge::gate_len_vio(o.gate_lv, comp, um(0.28), thr_p2);

        o.pl7_lv_vio = E; o.pl7_mv_vio = E;
        if (!tgate.empty() && !tgate.all_ortho) {
            Region nom_g = sub_fast(tgate, dualgate, thr_p2);
            Region thk_g = and_fast(tgate, dualgate, thr_p2);
            auto check_pl7 = [&](const Region& g, int32_t minw) -> Region {
                if (g.empty() || g.all_ortho) return E;
                auto ge = edge::clip_edges_with_region(edge::region_to_edges(g), comp, 1, thr_p2);
                auto b1 = edge::edges_with_angle(ge, 25.0, 65.0, false, false);
                auto b2 = edge::edges_with_angle(ge, -65.0, -25.0, false, false);
                b1.insert(b1.end(), b2.begin(), b2.end());
                if (b1.empty()) return E;
                return edge::edges_to_boxes(edge::edges_width_check(b1, minw, thr_p2), 1, thr_p2);
            };
            o.pl7_lv_vio = check_pl7(nom_g, um(0.30));
            o.pl7_mv_vio = check_pl7(thk_g, um(0.70));
        }
        std::tie(o.pl4_lv_vio, o.pl4_mv_vio) = f_pl4.get();
        std::tie(o.ngate_56v, o.pgate_56v, o.gate_5v_n, o.gate_5v_p,
                 o.gate_6v_n, o.gate_6v_p, o.pl2_5vn_vio, o.pl2_5vp_vio,
                 o.pl2_6vn_vio, o.pl2_6vp_vio) = f_pl2_mv.get();
        std::tie(o.poly_pl3a, o.pl6_vio, o.pl9_vio, o.pl11_vio, o.pl12_vio) = f_pl369.get();
        if (do_prof) { printf("[PROFILE] BG_5c_poly2                : %9.1f ms\n", ms_from(t_p2)); fflush(stdout); }
        return o;
    });

    // 5a: Nwell + DN.3 + Dualgate IN PARALLEL!
    auto f_dg = std::async(std::launch::async, [&]() {
        Region comp_dv = sub_fast(comp, rel_out(rel_out(pcomp, nwell, thr_hi), dnwell, thr_hi), thr_hi);
        return std::make_tuple(
            rel_int(dnwell, dualgate, thr_hi),
            comp_dv,
            rel_int(comp_dv, dualgate, thr_hi),
            rel_out(comp, dualgate, thr_hi),
            rel_int(poly2_drawn, dualgate, thr_hi),
            dualgate.empty() ? E : sub_fast(rel_int(comp_dv, dualgate, thr_hi), dualgate, thr_hi),
            dualgate.empty() ? E : rel_cov(rel_cov(nwell, and_fast(pgate, dualgate, thr_hi), thr_hi),
                                           rel_not_in(pgate, mv_mask, thr_hi), thr_hi)
        );
    });
    auto f_dn3 = std::async(std::launch::async, [&]() -> Region {
        if (dnwell.empty()) return E;
        Region p_holes = sub_fast(holes_only(pcomp, thr_hi), pcomp, thr_hi);
        Region good_rings_raw = rel_int(p_holes, dnwell, thr_hi, 1, 1);
        Region good_rings;
        good_rings.polys.reserve(good_rings_raw.polys.size());
        for (const auto& p : good_rings_raw.polys) good_rings.polys.push_back(Poly::from_box(p.bbox));
        good_rings = merge_region(good_rings);
        Region other = rel_not_int(or_fast(or_fast(nat, ncomp, thr_hi), nwell, thr_hi), dnwell, thr_hi);
        Region bad_other = rel_cov(p_holes, other, thr_hi);
        return or_fast(rel_not_in(dnwell, good_rings, thr_hi), rel_in(dnwell, bad_other, thr_hi), thr_hi);
    });

    Region nwell_lv      = rel_not_int(nwell, mv_mask, thr_hi);
    Region nwell_mv      = rel_int(nwell, mv_mask, thr_hi);
    Region nwell_n_dn_lv = rel_not_int(nwell_n_dn, mv_mask, thr_hi);
    Region nwell_n_dn_mv = rel_int(nwell_n_dn, mv_mask, thr_hi);
    Region nwell_n_dn_lv_noymtp = sub_fast(nwell_n_dn_lv, ymtp_mk, thr_hi);
    Region nwell_n_dn_mv_noymtp = sub_fast(nwell_n_dn_mv, ymtp_mk, thr_hi);
    Region nw_res_mk     = res_mk.empty() ? E : rel_not_in(rel_int(res_mk, nwell, thr_hi), nwell, thr_hi);
    Region nwell_res_lv  = nw_res_mk.empty() ? E : and_fast(rel_out(nwell_lv, dnwell, thr_hi), nw_res_mk, thr_hi);
    Region nwell_res_mv  = nw_res_mk.empty() ? E : and_fast(rel_out(nwell_mv, dnwell, thr_hi), nw_res_mk, thr_hi);
    Region nwell_in_dn_lv = rel_int(nwell_lv, dnwell, thr_hi);
    Region nwell_in_dn_mv = rel_int(nwell_mv, dnwell, thr_hi);
    Region nw6_vio       = (res_mk.empty() || dnwell.empty()) ? E : and_fast(rel_int(nwell, res_mk, thr_hi), dnwell, thr_hi);
    Region lvp_dn_lv     = rel_not_int(lvpwell_dn, mv_mask, thr_hi);
    Region lvp_dn_mv     = rel_int(lvpwell_dn, mv_mask, thr_hi);
    Region lvp_out_dn    = rel_out(lvpwell, dnwell, thr_hi);
    Region lpw5_vio      = E;
    if (!res_mk.empty() && !lvpwell.empty()) {
        Region pwell_res = sub_fast(and_fast(rel_int(lvpwell, pcomp, thr_hi), res_mk, thr_hi),
                                    or_fast(or_fast(poly2_drawn, resistor, thr_hi), sab, thr_hi), thr_hi);
        lpw5_vio = sub_fast(pwell_res, dnwell, thr_hi);
    }
    Region dn3_vio = f_dn3.get();
    auto [dn_in_dg, comp_dv, comp_in_dg, comp_out_dg, poly_in_dg, dv7_vio, dv9_vio] = f_dg.get();

    // =========================================================================
    // 5b + 5d_nplus + 5d_pplus + Dummy — 100% CONCURRENT PARALLEL DAG!
    // =========================================================================
    prof_mark("5a_nwell_dn_lvp_dg");
    int t_feol = std::max(1, nthr / 8);
    int32_t d429 = um(0.429);
    int32_t d320 = um(0.32), d220_np = um(0.22), d160_np = um(0.16), d20_np = um(0.02);

    // Precompute shared edges, butted regions & 0.429 um well sizings in parallel (~1.5 s)
    auto f_nc_e  = std::async(std::launch::async, [&]() { return edge::region_to_edges(ncomp); });
    auto f_pc_e  = std::async(std::launch::async, [&]() { return edge::region_to_edges(pcomp); });
    auto f_np_e  = std::async(std::launch::async, [&]() { return edge::region_to_edges(nplus); });
    auto f_pp_e  = std::async(std::launch::async, [&]() { return edge::region_to_edges(pplus); });
    auto f_nc_b  = std::async(std::launch::async, [&]() { return rel_int(ncomp, pcomp, t_feol); });
    auto f_pc_b  = std::async(std::launch::async, [&]() { return rel_int(pcomp, ncomp, t_feol); });
    auto f_nw_o  = std::async(std::launch::async, [&]() { return nwell_n_dn.empty() ? E : sized(nwell_n_dn, d429, true, t_feol); });
    auto f_nw_i  = std::async(std::launch::async, [&]() { return nwell_n_dn.empty() ? E : sized(nwell_n_dn, -d429, true, t_feol); });
    auto f_lp_o  = std::async(std::launch::async, [&]() { return lvpwell_dn.empty() ? E : sized(lvpwell_dn, d429, true, t_feol); });
    auto f_lp_i  = std::async(std::launch::async, [&]() { return lvpwell_dn.empty() ? E : sized(lvpwell_dn, -d429, true, t_feol); });

    auto ncomp_edges   = f_nc_e.get();
    auto pcomp_edges   = f_pc_e.get();
    auto nplus_e       = f_np_e.get();
    auto pplus_e       = f_pp_e.get();
    Region ncomp_butted = f_nc_b.get();
    Region pcomp_butted = f_pc_b.get();
    Region nw_ndn_out  = f_nw_o.get();
    Region nw_ndn_in   = f_nw_i.get();
    Region lpw_dn_out  = f_lp_o.get();
    Region lpw_dn_in   = f_lp_i.get();

    auto f_npb_e = std::async(std::launch::async, [&]() { return edge::edges_and(nplus_e, pcomp_edges, t_feol); });
    auto f_ppb_e = std::async(std::launch::async, [&]() { return edge::edges_and(pplus_e, ncomp_edges, t_feol); });
    auto f_poly_e = std::async(std::launch::async, [&]() { return edge::region_to_edges(poly2_drawn); });
    auto nplus_butted_e = f_npb_e.get();
    auto pplus_butted_e = f_ppb_e.get();
    auto poly_e         = f_poly_e.get();

    // Stream 1: COMP (comp.rb) — runs concurrently with Nplus, Pplus, Poly2, Dummy, MSLOT, DCF1a!
    struct CompDfOut {
        Region comp_lv, comp_mv, comp_mv_nomv, comp_moscap, comp_nomoscap, comp_lv_nootp, comp_mv_nootp;
        std::vector<DirEdge> tgate_edges, butt_np_edges;
        Region df2a_lv_vio, df2a_mv_vio, df3b_vio, comp_bjt_lv, df3c_mv_vio;
        Region ntap_dn_lv, ntap_dn_mv, pcomp_dn_lv, pcomp_dn_mv, pcomp_dn_mv_nosr;
        Region ptap_dn_lv, ptap_dn_mv, ncomp_lpw_lv, ncomp_lpw_mv;
        Region sram_lv, sram_mv, nw_nosr_lv, nw_nosr_mv, pcomp_in_nw_lv, pcomp_in_nw_mv;
        Region df4d_nw_lv, df4d_nw_mv, ncomp_in_nw_lv, ncomp_in_nw_mv;
        Region df6_excl, comp_int_tg, comp_df6_lv, poly_df6_lv, comp_df6_mv, poly_df6_mv;
        Region comp_nootp, df11_vio, df12_vio;
        Region pactive_lv, pactive_mv, nactive_lv, nactive_mv;
        Region nactive_psub_lv, nactive_psub_mv, ptap_psub, nactive_lpw_lv, nactive_lpw_mv, ptap_lpw;
        Region ncomp_out_nw, pcomp_out_nw, ncomp_out_nw_lv, ncomp_out_nw_mv, pcomp_out_nw_lv, pcomp_out_nw_mv;
    };
    auto comp_df_fut = std::async(std::launch::async, [&]() -> CompDfOut {
        auto tc_df = std::chrono::steady_clock::now();
        CompDfOut c;
        int t_df = std::max(4, nthr / 3);
        // Sub-stream 1: DNWell & Nwell COMP subsets (100% independent of comp_lv/mv!)
        auto f_dn_nw = std::async(std::launch::async, [&]() {
            Region ntap_dn_lv   = and_fast(ntap_dn, dnwell_3p3v, t_df);
            Region ntap_dn_mv   = and_fast(ntap_dn, dnwell_56v, t_df);
            Region pcomp_dn_lv  = and_fast(pcomp, dnwell_3p3v, t_df);
            Region pcomp_dn_mv  = and_fast(pcomp, dnwell_56v, t_df);
            Region pcomp_dn_mv_nosr = sub_fast(pcomp_dn_mv, sramcore, t_df);
            Region ptap_dn_lv   = and_fast(ptap, lvpwell_dn3p3v, t_df);
            Region ptap_dn_mv   = and_fast(ptap, lvpwell_dn56v, t_df);
            Region ncomp_lpw_lv = and_fast(ncomp, lvpwell_dn3p3v, t_df);
            Region ncomp_lpw_mv = sub_fast(and_fast(ncomp, lvpwell_dn56v, t_df), sramcore, t_df);
            Region sram_lv = sramcore.empty() ? E : rel_not_ov(sramcore, v5_xtor, t_df);
            Region sram_mv = sramcore.empty() ? E : rel_ov(sramcore, v5_xtor, t_df);
            Region nw_nosr_lv = sub_fast(nwell_n_dn_lv, sramcore, t_df);
            Region nw_nosr_mv = sub_fast(nwell_n_dn_mv, sramcore, t_df);
            Region pcomp_in_nw_lv = rel_out(and_fast(pcomp, nw_nosr_lv, t_df), dnwell, t_df);
            Region pcomp_in_nw_mv = rel_out(and_fast(pcomp, nw_nosr_mv, t_df), dnwell, t_df);
            Region df4d_nw_lv = sub_fast(sub_fast(nwell_n_dn_lv, ymtp_mk, t_df), neo_ee_mk, t_df);
            Region df4d_nw_mv = sub_fast(sub_fast(nwell_n_dn_mv, ymtp_mk, t_df), neo_ee_mk, t_df);
            Region ncomp_in_nw_lv = rel_out(and_fast(ncomp, df4d_nw_lv, t_df), dnwell, t_df);
            Region ncomp_in_nw_mv = rel_out(and_fast(ncomp, df4d_nw_mv, t_df), dnwell, t_df);
            return std::make_tuple(std::move(ntap_dn_lv), std::move(ntap_dn_mv), std::move(pcomp_dn_lv),
                                   std::move(pcomp_dn_mv), std::move(pcomp_dn_mv_nosr), std::move(ptap_dn_lv),
                                   std::move(ptap_dn_mv), std::move(ncomp_lpw_lv), std::move(ncomp_lpw_mv),
                                   std::move(sram_lv), std::move(sram_mv), std::move(nw_nosr_lv), std::move(nw_nosr_mv),
                                   std::move(pcomp_in_nw_lv), std::move(pcomp_in_nw_mv), std::move(df4d_nw_lv),
                                   std::move(df4d_nw_mv), std::move(ncomp_in_nw_lv), std::move(ncomp_in_nw_mv));
        });
        // Sub-stream 2: DF.11/12 + Active/Out-NW subsets (100% independent of comp_lv/mv!)
        auto f_act_out = std::async(std::launch::async, [&]() {
            Region comp_nootp    = sub_fast(comp, otp_mk, t_df);
            auto butt_np_edges   = edge::edges_and(ncomp_edges, pcomp_edges, t_df);
            Region df11_vio      = edge::edges_to_boxes(edge::edges_with_length(butt_np_edges, 0.0, (double)um(0.30), false), 1, t_df);
            Region df12_vio      = sub_fast(sub_fast(rel_not_int(comp, schottky_diode, t_df), nplus, t_df), pplus, t_df);
            Region pactive_lv      = rel_not_int(pactive, mv_mask, t_df);
            Region pactive_mv      = rel_int(pactive, mv_mask, t_df);
            Region nactive_lv      = rel_not_int(nactive, mv_mask, t_df);
            Region nactive_mv      = rel_int(nactive, mv_mask, t_df);
            Region nactive_psub_lv = rel_out(nactive_lv, dnwell, t_df);
            Region nactive_psub_mv = rel_out(nactive_mv, dnwell, t_df);
            Region ptap_psub       = rel_out(ptap, dnwell, t_df);
            Region nactive_lpw_lv  = and_fast(nactive_lv, dnwell_p, t_df);
            Region nactive_lpw_mv  = and_fast(nactive_mv, dnwell_p, t_df);
            Region ptap_lpw        = and_fast(ptap, dnwell_p, t_df);
            Region ncomp_out_nw    = sub_fast(sub_fast(ncomp, nwell, t_df), dnwell, t_df);
            Region pcomp_out_nw    = sub_fast(sub_fast(pcomp, nwell, t_df), dnwell, t_df);
            Region ncomp_out_nw_lv = sub_fast(sub_fast(rel_not_int(ncomp_out_nw, mv_mask, t_df), ymtp_mk, t_df), sramcore, t_df);
            Region ncomp_out_nw_mv = sub_fast(sub_fast(rel_int(ncomp_out_nw, mv_mask, t_df), ymtp_mk, t_df), sramcore, t_df);
            Region pcomp_out_nw_lv = rel_not_int(pcomp_out_nw, mv_mask, t_df);
            Region pcomp_out_nw_mv = rel_int(pcomp_out_nw, mv_mask, t_df);
            return std::make_tuple(std::move(comp_nootp), std::move(butt_np_edges), std::move(df11_vio), std::move(df12_vio),
                                   std::move(pactive_lv), std::move(pactive_mv), std::move(nactive_lv), std::move(nactive_mv),
                                   std::move(nactive_psub_lv), std::move(nactive_psub_mv), std::move(ptap_psub),
                                   std::move(nactive_lpw_lv), std::move(nactive_lpw_mv), std::move(ptap_lpw),
                                   std::move(ncomp_out_nw), std::move(pcomp_out_nw), std::move(ncomp_out_nw_lv),
                                   std::move(ncomp_out_nw_mv), std::move(pcomp_out_nw_lv), std::move(pcomp_out_nw_mv));
        });

        c.comp_lv       = rel_not_int(comp, mv_mask, t_df);
        c.comp_mv       = rel_int(comp, mv_mask, t_df);
        c.comp_mv_nomv  = sub_fast(c.comp_mv, or_fast(mvsd, mvpsd, t_df), t_df);
        c.comp_moscap   = mos_cap_mk.empty() ? E : and_fast(comp, mos_cap_mk, t_df);
        c.comp_nomoscap = sub_fast(comp, mos_cap_mk, t_df);
        c.comp_lv_nootp = sub_fast(c.comp_lv, otp_mk, t_df);
        c.comp_mv_nootp = sub_fast(c.comp_mv, otp_mk, t_df);

        c.tgate_edges = edge::region_to_edges(tgate);
        auto f_df2a = std::async(std::launch::async, [&]() {
            Region d2l = E, d2m = E;
            if (!tgate.empty()) {
                auto lv_ce = edge::region_to_edges(sub_fast(c.comp_lv, poly2_drawn, t_df));
                d2l = edge::edges_to_boxes(edge::edges_with_length(edge::edges_and(lv_ce, c.tgate_edges, t_df), 0.0, (double)um(0.22), false), 1, t_df);
                if (!c.comp_mv.empty()) {
                    auto mv_ce = edge::region_to_edges(sub_fast(c.comp_mv, poly2_drawn, t_df));
                    d2m = edge::edges_to_boxes(edge::edges_with_length(edge::edges_and(mv_ce, c.tgate_edges, t_df), 0.0, (double)um(0.30), false), 1, t_df);
                }
            }
            return std::make_pair(std::move(d2l), std::move(d2m));
        });
        c.df3b_vio = and_fast(comp, or_fast(or_fast(rel_not_out(ntap, pactive, t_df), rel_not_out(ptap, nactive, t_df), t_df),
                                            mos_cap_mk.empty() ? E : and_fast(ncomp_butted, mos_cap_mk, t_df), t_df), t_df);
        c.comp_bjt_lv = drc_bjt.empty() ? E : and_fast(c.comp_lv, drc_bjt, t_df);
        c.df3c_mv_vio = drc_bjt.empty() ? E : and_fast(c.comp_mv, rel_int(drc_bjt, c.comp_mv, t_df, 2, INT32_MAX), t_df);

        c.df6_excl    = or_fast(or_fast(or_fast(otp_mk, ymtp_mk, t_df), or_fast(sramcore, mvsd, t_df), t_df), or_fast(mvpsd, res_mk, t_df), t_df);
        c.comp_int_tg = rel_int(comp, tgate, t_df);
        // Exact polygon-filter identity: c.comp_lv/mv are disjoint polygon subsets of merged comp,
        // so comp_lv & rel_int(comp, tgate) == rel_int(comp_lv, tgate)! (avoids 2 full-chip hybrid ANDs!)
        c.comp_df6_lv = sub_fast(rel_int(c.comp_lv, tgate, t_df), c.df6_excl, t_df);
        c.poly_df6_lv = rel_out(rel_int(poly2_drawn, c.comp_df6_lv, t_df), c.df6_excl, t_df);
        c.comp_df6_mv = sub_fast(rel_int(c.comp_mv, tgate, t_df), c.df6_excl, t_df);
        c.poly_df6_mv = rel_out(rel_int(poly2_drawn, c.comp_df6_mv, t_df), c.df6_excl, t_df);
        std::tie(c.df2a_lv_vio, c.df2a_mv_vio) = f_df2a.get();

        std::tie(c.ntap_dn_lv, c.ntap_dn_mv, c.pcomp_dn_lv, c.pcomp_dn_mv, c.pcomp_dn_mv_nosr,
                 c.ptap_dn_lv, c.ptap_dn_mv, c.ncomp_lpw_lv, c.ncomp_lpw_mv, c.sram_lv, c.sram_mv,
                 c.nw_nosr_lv, c.nw_nosr_mv, c.pcomp_in_nw_lv, c.pcomp_in_nw_mv, c.df4d_nw_lv,
                 c.df4d_nw_mv, c.ncomp_in_nw_lv, c.ncomp_in_nw_mv) = f_dn_nw.get();
        std::tie(c.comp_nootp, c.butt_np_edges, c.df11_vio, c.df12_vio, c.pactive_lv, c.pactive_mv,
                 c.nactive_lv, c.nactive_mv, c.nactive_psub_lv, c.nactive_psub_mv, c.ptap_psub,
                 c.nactive_lpw_lv, c.nactive_lpw_mv, c.ptap_lpw, c.ncomp_out_nw, c.pcomp_out_nw,
                 c.ncomp_out_nw_lv, c.ncomp_out_nw_mv, c.pcomp_out_nw_lv, c.pcomp_out_nw_mv) = f_act_out.get();
        if (do_prof) { printf("[PROFILE] BG_5b_comp_df              : %9.1f ms\n", ms_from(tc_df)); fflush(stdout); }
        return c;
    });

    // Stream 2: Nplus (nplus.rb) — 100% concurrent with COMP & Pplus!
    struct NplusOut {
        Region np3_nplus, np3a_pcomp, np3bi_nplus, np3bi_pcomp, np3bii_pcomp, np3c_nplus;
        Region np3ci_pcomp, np3cii_pcomp, np4a_vio, np4b_vio, np5b_vio;
        Region np5ci_vio, np5cii_vio, np5di_vio, np5dii_vio, np6_vio, np11_vio, np12_vio;
    };
    auto nplus_fut = std::async(std::launch::async, [&]() -> NplusOut {
        auto t_np0 = std::chrono::steady_clock::now();
        NplusOut o;
        auto f_pg320 = std::async(std::launch::async, [&]() { return (!pgate.empty() && !nplus.empty()) ? sized(pgate, d320, true, t_feol) : E; });
        auto f_pg319 = std::async(std::launch::async, [&]() { return pgate.empty() ? E : sized(pgate, d320 - 1, true, t_feol); });

        o.np3_nplus    = rel_not_int(nplus, ncomp_butted, t_feol);
        o.np3a_pcomp   = or_fast(and_fast(pcomp, nwell, t_feol), and_fast(sub_fast(pcomp, lvpwell, t_feol), dnwell, t_feol), t_feol);
        o.np3bi_nplus  = and_fast(o.np3_nplus, lvpwell_dn, t_feol);
        o.np3bi_pcomp  = and_fast(pcomp, sub_fast(lvpwell_dn, lpw_dn_in, t_feol), t_feol);
        o.np3bii_pcomp = and_fast(pcomp, lpw_dn_in, t_feol);
        o.np3c_nplus   = sub_fast(o.np3_nplus, dnwell, t_feol);
        Region pcomp_no_dn_nw = sub_fast(sub_fast(pcomp, dnwell, t_feol), nwell, t_feol);
        o.np3ci_pcomp  = and_fast(pcomp_no_dn_nw, nw_ndn_out, t_feol);
        o.np3cii_pcomp = sub_fast(pcomp_no_dn_nw, nw_ndn_out, t_feol);

        auto pgate_e = edge::region_to_edges(pgate);
        o.np4a_vio = pgate.empty() ? E : edge::edges_to_boxes(edge::edges_separation_check(nplus_butted_e, pgate_e, d320, true, t_feol), 1, t_feol);
        o.np4b_vio = E;
        if (!pgate.empty() && !nplus.empty()) {
            auto pe_sub = edge::edges_sub(pgate_e, pcomp_edges, t_feol);
            auto pe_int = edge::edges_centers(edge::edges_interacting_edges(poly_e, pe_sub), 0.0, 0.99);
            Region pg320 = f_pg320.get();
            auto np4b_pe = edge::clip_edges_with_region(pe_int, pg320, 0, t_feol);
            if (!np4b_pe.empty()) o.np4b_vio = edge::edges_to_boxes(edge::edges_separation_check(nplus_e, np4b_pe, d220_np, true, t_feol), 1, t_feol);
        } else { (void)f_pg320.get(); }

        o.np5b_vio = E;
        if (!ncomp.empty() && !nplus.empty()) {
            auto np_nb = edge::edges_sub(nplus_e, nplus_butted_e, t_feol);
            auto bg1 = edge::clip_edges_with_region(np_nb, lvpwell, 0, t_feol);
            auto bg2 = edge::clip_edges_with_region(edge::clip_edges_with_region(np_nb, nwell, 2, t_feol), dnwell, 2, t_feol);
            bg1.insert(bg1.end(), bg2.begin(), bg2.end());
            o.np5b_vio = edge::edges_to_boxes(edge::edges_enclosing_check(bg1, ncomp_edges, d160_np, true, false, t_feol), 1, t_feol);
        }
        o.np5ci_vio = E; o.np5cii_vio = E; o.np5di_vio = E; o.np5dii_vio = E;
        if (!ncomp.empty() && !nplus.empty()) {
            if (!dnwell.empty()) {
                auto bg = edge::region_to_edges(rel_in(rel_not_in(nplus, lvpwell, t_feol), dnwell, t_feol));
                auto fg = edge::edges_sub(edge::region_to_edges(rel_in(rel_not_in(ncomp, lvpwell, t_feol), dnwell, t_feol)), pplus_e, t_feol);
                if (!fg.empty()) {
                    o.np5ci_vio  = edge::edges_to_boxes(edge::edges_enclosing_check(bg, edge::clip_edges_with_region(fg, lpw_dn_out, 0, t_feol), d160_np, true, false, t_feol), 1, t_feol);
                    o.np5cii_vio = edge::edges_to_boxes(edge::edges_enclosing_check(bg, edge::clip_edges_with_region(fg, lpw_dn_out, 2, t_feol), d20_np, true, false, t_feol), 1, t_feol);
                }
            }
            if (!nwell_n_dn.empty()) {
                auto bg = edge::region_to_edges(rel_not_out(sub_fast(nplus, dnwell, t_feol), nwell, t_feol));
                auto fg = edge::edges_sub(edge::region_to_edges(rel_out(rel_not_out(ncomp, nwell, t_feol), dnwell, t_feol)), pplus_e, t_feol);
                if (!fg.empty()) {
                    o.np5di_vio  = edge::edges_to_boxes(edge::edges_enclosing_check(bg, edge::clip_edges_with_region(fg, sub_fast(nwell_n_dn, nw_ndn_in, t_feol), 0, t_feol), d160_np, true, false, t_feol), 1, t_feol);
                    o.np5dii_vio = edge::edges_to_boxes(edge::edges_enclosing_check(edge::edges_sub(bg, pplus_e, t_feol), edge::clip_edges_with_region(fg, nw_ndn_in, 0, t_feol), d20_np, false, false, t_feol), 1, t_feol);
                }
            }
        }
        o.np6_vio = ncomp_butted.empty() ? E : edge::edges_to_boxes(
            edge::edges_enclosing_check(edge::region_to_edges(rel_int(comp, nplus, t_feol)),
                                        edge::region_to_edges(rel_int(pcomp, nplus, t_feol)), d220_np, true, true, t_feol), 1, t_feol);
        auto np11_e1 = edge::clip_edges_with_region(nplus_butted_e, sub_fast(nw_ndn_out, nwell_n_dn, t_feol), 0, t_feol);
        auto np11_e2 = edge::clip_edges_with_region(nplus_butted_e, sub_fast(lvpwell_dn, lpw_dn_in, t_feol), 0, t_feol);
        np11_e1.insert(np11_e1.end(), np11_e2.begin(), np11_e2.end());
        o.np11_vio = edge::edges_to_boxes(np11_e1, 1, t_feol);
        Region pg319 = f_pg319.get();
        o.np12_vio = pgate.empty() ? E : rel_int(nplus, and_fast(pg319, poly2_drawn, t_feol), t_feol);
        if (do_prof) { printf("[PROFILE] BG_5d_nplus                : %9.1f ms\n", ms_from(t_np0)); fflush(stdout); }
        return o;
    });

    // Stream 3: Pplus (pplus.rb) — 100% concurrent with COMP & Nplus!
    struct PplusOut {
        Region pp3_pplus, pp3a_ncomp, pp3b_pplus, pp3bi_ncomp, pp3bii_ncomp, pp3c_pplus;
        Region pp3ci_ncomp, pp3cii_ncomp, pp4a_vio, pp4b_vio, pp5b_vio;
        Region pp5ci_vio, pp5cii_vio, pp5di_vio, pp5dii_vio, pp6_vio, pp11_vio, pp12_vio;
    };
    auto pplus_fut = std::async(std::launch::async, [&]() -> PplusOut {
        auto t_pp0 = std::chrono::steady_clock::now();
        PplusOut o;
        auto f_ng320 = std::async(std::launch::async, [&]() { return (!ngate.empty() && !pplus.empty()) ? sized(ngate, d320, true, t_feol) : E; });
        auto f_ng319 = std::async(std::launch::async, [&]() { return ngate.empty() ? E : sized(ngate, d320 - 1, true, t_feol); });

        o.pp3_pplus    = rel_not_int(pplus, pcomp_butted, t_feol);
        o.pp3a_ncomp   = or_fast(and_fast(ncomp, lvpwell, t_feol), sub_fast(sub_fast(ncomp, nwell_n_dn, t_feol), dnwell, t_feol), t_feol);
        o.pp3b_pplus   = and_fast(o.pp3_pplus, dnwell, t_feol);
        Region ncomp_in_dn = and_fast(ncomp, dnwell, t_feol);
        o.pp3bi_ncomp  = sub_fast(ncomp_in_dn, lpw_dn_out, t_feol);
        o.pp3bii_ncomp = and_fast(ncomp_in_dn, lpw_dn_out, t_feol);
        o.pp3c_pplus   = and_fast(o.pp3_pplus, nwell_n_dn, t_feol);
        Region ncomp_in_nw_ndn = and_fast(ncomp, nwell_n_dn, t_feol);
        o.pp3ci_ncomp  = and_fast(ncomp_in_nw_ndn, nw_ndn_in, t_feol);
        o.pp3cii_ncomp = and_fast(ncomp_in_nw_ndn, sub_fast(nwell_n_dn, nw_ndn_in, t_feol), t_feol);

        auto ngate_e = edge::region_to_edges(ngate);
        o.pp4a_vio = ngate.empty() ? E : edge::edges_to_boxes(edge::edges_separation_check(pplus_butted_e, ngate_e, d320, true, t_feol), 1, t_feol);
        o.pp4b_vio = E;
        if (!ngate.empty() && !pplus.empty()) {
            auto ne_sub = edge::edges_sub(ngate_e, ncomp_edges, t_feol);
            auto ne_int = edge::edges_centers(edge::edges_interacting_edges(poly_e, ne_sub), 0.0, 0.99);
            Region ng320 = f_ng320.get();
            auto pp4b_pe = edge::clip_edges_with_region(ne_int, ng320, 0, t_feol);
            if (!pp4b_pe.empty()) o.pp4b_vio = edge::edges_to_boxes(edge::edges_separation_check(pplus_e, pp4b_pe, d220_np, true, t_feol), 1, t_feol);
        } else { (void)f_ng320.get(); }

        o.pp5b_vio = E;
        if (!pcomp.empty() && !pplus.empty()) {
            auto pp_nb = edge::edges_sub(pplus_e, pplus_butted_e, t_feol);
            auto bg1 = edge::clip_edges_with_region(pp_nb, nwell, 0, t_feol);
            auto bg2 = edge::clip_edges_with_region(edge::clip_edges_with_region(pp_nb, lvpwell, 2, t_feol), dnwell, 0, t_feol);
            bg1.insert(bg1.end(), bg2.begin(), bg2.end());
            o.pp5b_vio = edge::edges_to_boxes(edge::edges_enclosing_check(bg1, pcomp_edges, d160_np, true, false, t_feol), 1, t_feol);
        }
        o.pp5ci_vio = E; o.pp5cii_vio = E; o.pp5di_vio = E; o.pp5dii_vio = E;
        if (!pcomp.empty() && !pplus.empty()) {
            if (!lvpwell_dn.empty()) {
                auto bg = edge::region_to_edges(rel_in(rel_not_out(pplus, lvpwell, t_feol), dnwell, t_feol));
                auto fg = edge::edges_sub(edge::region_to_edges(rel_in(rel_not_out(pcomp, lvpwell, t_feol), dnwell, t_feol)), nplus_e, t_feol);
                if (!fg.empty()) {
                    o.pp5ci_vio  = edge::edges_to_boxes(edge::edges_enclosing_check(edge::edges_sub(bg, nplus_e, t_feol), edge::clip_edges_with_region(fg, lpw_dn_in, 1, t_feol), d20_np, false, false, t_feol), 1, t_feol);
                    o.pp5cii_vio = edge::edges_to_boxes(edge::edges_enclosing_check(bg, edge::clip_edges_with_region(fg, sub_fast(lvpwell_dn, lpw_dn_in, t_feol), 0, t_feol), d160_np, true, false, t_feol), 1, t_feol);
                }
            }
            auto bg = edge::region_to_edges(rel_out(rel_not_int(pplus, guard_ring_mk, t_feol), dnwell, t_feol));
            auto fg = edge::edges_sub(edge::region_to_edges(rel_out(pcomp, dnwell, t_feol)), nplus_e, t_feol);
            if (!fg.empty()) {
                o.pp5di_vio  = edge::edges_to_boxes(edge::edges_enclosing_check(bg, edge::clip_edges_with_region(fg, nw_ndn_out, 2, t_feol), d20_np, true, false, t_feol), 1, t_feol);
                o.pp5dii_vio = edge::edges_to_boxes(edge::edges_enclosing_check(bg, edge::clip_edges_with_region(fg, nw_ndn_out, 0, t_feol), d160_np, true, false, t_feol), 1, t_feol);
            }
        }
        o.pp6_vio = pcomp_butted.empty() ? E : edge::edges_to_boxes(
            edge::edges_enclosing_check(edge::region_to_edges(rel_int(comp, pplus, t_feol)),
                                        edge::region_to_edges(rel_int(ncomp, pplus, t_feol)), d220_np, true, true, t_feol), 1, t_feol);
        auto pp11_e1 = edge::clip_edges_with_region(pplus_butted_e, sub_fast(nwell_n_dn, nw_ndn_in, t_feol), 0, t_feol);
        auto pp11_e2 = edge::clip_edges_with_region(pplus_butted_e, sub_fast(lpw_dn_out, lvpwell_dn, t_feol), 0, t_feol);
        pp11_e1.insert(pp11_e1.end(), pp11_e2.begin(), pp11_e2.end());
        o.pp11_vio = edge::edges_to_boxes(pp11_e1, 1, t_feol);
        Region ng319 = f_ng319.get();
        o.pp12_vio = ngate.empty() ? E : rel_int(pplus, and_fast(ng319, poly2_drawn, t_feol), t_feol);
        if (do_prof) { printf("[PROFILE] BG_5d_pplus                : %9.1f ms\n", ms_from(t_pp0)); fflush(stdout); }
        return o;
    });

    // Stream 4: Dummy COMP / Poly2 checks — launched concurrently with COMP/Nplus/Pplus!
    struct DummyOut {
        Region dpf1_vio, dm_keepout;
        Region dcf_in_nw, dcf_in_dn, dcf_in_lpw, dcf_in_dg;
        Region dpf_in_nw, dpf_in_dn, dpf_in_lpw, dpf_in_dg;
    };
    auto dummy_fut = std::async(std::launch::async, [&]() -> DummyOut {
        auto t_dm0 = std::chrono::steady_clock::now();
        DummyOut d;
        auto f_dpf1 = std::async(std::launch::async, [&]() { return poly2_dummy.empty() ? E : rel_not_cov(poly2_dummy, comp_dummy, t_feol); });
        auto f_dcnw = std::async(std::launch::async, [&]() { return (comp_dummy.empty() || nwell.empty())    ? E : rel_int(comp_dummy, nwell, t_feol); });
        auto f_dpnw = std::async(std::launch::async, [&]() { return (poly2_dummy.empty() || nwell.empty())   ? E : rel_int(poly2_dummy, nwell, t_feol); });
        d.dm_keepout = or_fast(or_fast(or_fast(fusetop, polyfuse, t_feol), or_fast(fusewindow_d, pmndmy, t_feol), t_feol),
                               or_fast(mtpmark, otp_mk, t_feol), t_feol);
        d.dcf_in_dn  = (comp_dummy.empty() || dnwell.empty())   ? E : rel_int(comp_dummy, dnwell, t_feol);
        d.dcf_in_lpw = (comp_dummy.empty() || lvpwell.empty())  ? E : rel_int(comp_dummy, lvpwell, t_feol);
        d.dcf_in_dg  = (comp_dummy.empty() || dualgate.empty()) ? E : rel_int(comp_dummy, dualgate, t_feol);
        d.dpf_in_dn  = (poly2_dummy.empty() || dnwell.empty())   ? E : rel_int(poly2_dummy, dnwell, t_feol);
        d.dpf_in_lpw = (poly2_dummy.empty() || lvpwell.empty())  ? E : rel_int(poly2_dummy, lvpwell, t_feol);
        d.dpf_in_dg  = (poly2_dummy.empty() || dualgate.empty()) ? E : rel_int(poly2_dummy, dualgate, t_feol);
        d.dpf1_vio   = f_dpf1.get();
        d.dcf_in_nw  = f_dcnw.get();
        d.dpf_in_nw  = f_dpnw.get();
        if (do_prof) { printf("[PROFILE] BG_dummy_comp_poly2        : %9.1f ms\n", ms_from(t_dm0)); fflush(stdout); }
        return d;
    });

    // Main thread concurrently executes SAB, ESD, NAT!
    Region poly_sab       = sab.empty() ? E : and_fast(poly2_drawn, sab, t_feol);
    Region poly_sab_nores = sab.empty() ? E : and_fast(rel_not_int(poly2_drawn, resistor, t_feol), sab, t_feol);
    Region comp_sab       = sab.empty() ? E : and_fast(comp, sab, t_feol);
    Region poly_sab_in_np = poly_sab.empty() ? E : rel_int(poly_sab, nplus, t_feol);
    Region poly_sab_in_pp = poly_sab_nores.empty() ? E : rel_int(poly_sab_nores, pplus, t_feol);
    Region comp_sab_in_np = comp_sab.empty() ? E : rel_int(comp_sab, nplus, t_feol);
    Region comp_sab_in_pp = comp_sab.empty() ? E : rel_int(comp_sab, pplus, t_feol);
    Region np7_poly_sab   = poly_sab.empty() ? E : rel_out(poly_sab, nplus, t_feol);
    Region pp7_poly_sab   = poly_sab.empty() ? E : rel_out(poly_sab, pplus, t_feol);

    // SAB
    Region sab_out_otp    = sab.empty() ? E : rel_out(sab, otp_mk, t_feol);
    Region sab_comp_out   = sab_out_otp.empty() ? E : rel_not_ov(comp, sab_out_otp, t_feol);
    Region sab_poly_field = sab_out_otp.empty() ? E : rel_not_ov(sub_fast(poly2_drawn, comp, t_feol), sab, t_feol);
    Region sab_poly_gate  = sab_out_otp.empty() ? E : and_fast(poly2_drawn, comp, t_feol);
    Region comp_int_sab   = sab.empty() ? E : rel_int(comp, sab, t_feol);
    Region poly_int_sab   = sab.empty() ? E : rel_int(poly2_drawn, sab, t_feol);
    Region sab_out_esd    = sab_out_otp.empty() ? E : rel_out(sab_out_otp, esd_mk, t_feol);
    Region sab_poly_np    = poly_sab.empty() ? E : and_fast(poly_sab, nplus, t_feol);
    Region sab_poly_pp    = poly_sab.empty() ? E : and_fast(poly_sab, pplus, t_feol);
    Region np_or_pp       = (!sab.empty() || !esd.empty()) ? or_fast(nplus, pplus, t_feol) : E;
    Region sab_np_out     = poly_sab.empty() ? E : rel_not_ov(np_or_pp, poly_sab, t_feol);
    Region sb15b_imp      = sab_out_otp.empty() ? E : rel_int(np_or_pp, rel_int(poly2_drawn, sab_out_otp, t_feol), t_feol);
    Region sb15b_poly     = sb15b_imp.empty() ? E : and_fast(rel_ov(poly2_drawn, sb15b_imp, t_feol), sab_out_otp, t_feol);
    Region sb16_vio       = sab_out_otp.empty() ? E : rel_int(rel_out(sab_out_otp, or_fast(lvs_io, esd_mk, t_feol), t_feol), tgate, t_feol);

    // ESD
    Region esd_ncomp_out = esd.empty() ? E : rel_out(ncomp, esd, t_feol);
    Region esd_ncomp_in  = esd.empty() ? E : rel_int(ncomp, esd, t_feol);
    Region esd_imp_out   = esd.empty() ? E : rel_out(np_or_pp, esd, t_feol);
    Region esd_gate      = esd.empty() ? E : rel_int(and_fast(tgate, dualgate, t_feol), esd, t_feol);
    Region esd_pl_vio    = edge::gate_len_vio(esd_gate, comp, um(0.80), t_feol);
    Region esd9_vio      = esd.empty() ? E : sub_fast(esd, dualgate, t_feol);
    Region esd10_vio     = esd.empty() ? E : sub_fast(and_fast(comp, esd, t_feol), lvs_io, t_feol);

    // NAT
    Region nat_ncomp_in       = nat.empty() ? E : rel_int(rel_out(ncomp, nwell, t_feol), nat, t_feol);
    Region nat_comp_out       = nat.empty() ? E : rel_out(comp, nat, t_feol);
    Region nat_gate_lv        = nat.empty() ? E : sub_fast(rel_not_int(and_fast(and_fast(poly2_drawn, nat, t_feol), ngate, t_feol), mv_mask, t_feol), nwell, t_feol);
    Region nat_gate_mv        = nat.empty() ? E : sub_fast(rel_int(and_fast(and_fast(poly2_drawn, nat, t_feol), ngate, t_feol), mv_mask, t_feol), nwell, t_feol);
    Region nat4_vio           = edge::gate_len_vio(nat_gate_lv, comp, um(1.80), t_feol);
    Region nat5_vio           = edge::gate_len_vio(nat_gate_mv, comp, um(1.80), t_feol);
    Region nat_multi          = nat.empty() ? E : rel_cov(nat, comp, t_feol, 2, INT32_MAX);
    Region nat_comp_con_multi = nat_multi.empty() ? E : rel_in(natcomp_con, nat_multi, t_feol);
    Region nat8_vio           = nat.empty() ? E : sub_fast(rel_not_out(nat, dualgate, t_feol), dualgate, t_feol);
    Region nat_poly_out       = nat.empty() ? E : rel_out(poly2_drawn, nat, t_feol);
    Region nat9a_vio          = nat.empty() ? E : rel_int(sub_fast(and_fast(poly2_drawn, nat, t_feol), ncomp, t_feol), and_fast(ngate, nat, t_feol), t_feol, 2, INT32_MAX);
    Region nat11_vio          = nat.empty() ? E : rel_not_int(and_fast(ncomp, nat, t_feol), poly2_drawn, t_feol);
    Region nat12_vio          = nat.empty() ? E : or_fast(rel_not_int(and_fast(poly2_drawn, nat, t_feol), comp, t_feol),
                                                          and_fast(and_fast(poly2_drawn, nat, t_feol), res_mk, t_feol), t_feol);

    // Join COMP, Nplus, Pplus streams
    CompDfOut c_res = comp_df_fut.get();
    Region& comp_lv         = c_res.comp_lv;         Region& comp_mv         = c_res.comp_mv;
    Region& comp_mv_nomv    = c_res.comp_mv_nomv;    Region& comp_moscap     = c_res.comp_moscap;
    Region& comp_nomoscap   = c_res.comp_nomoscap;   Region& comp_lv_nootp   = c_res.comp_lv_nootp;
    Region& comp_mv_nootp   = c_res.comp_mv_nootp;
    auto&   tgate_edges     = c_res.tgate_edges;     auto&   butt_np_edges   = c_res.butt_np_edges;
    Region& df2a_lv_vio     = c_res.df2a_lv_vio;     Region& df2a_mv_vio     = c_res.df2a_mv_vio;
    Region& df3b_vio        = c_res.df3b_vio;        Region& comp_bjt_lv     = c_res.comp_bjt_lv;
    Region& df3c_mv_vio     = c_res.df3c_mv_vio;
    Region& ntap_dn_lv      = c_res.ntap_dn_lv;      Region& ntap_dn_mv      = c_res.ntap_dn_mv;
    Region& pcomp_dn_lv     = c_res.pcomp_dn_lv;     Region& pcomp_dn_mv     = c_res.pcomp_dn_mv;
    Region& pcomp_dn_mv_nosr= c_res.pcomp_dn_mv_nosr;
    Region& ptap_dn_lv      = c_res.ptap_dn_lv;      Region& ptap_dn_mv      = c_res.ptap_dn_mv;
    Region& ncomp_lpw_lv    = c_res.ncomp_lpw_lv;    Region& ncomp_lpw_mv    = c_res.ncomp_lpw_mv;
    Region& sram_lv         = c_res.sram_lv;         Region& sram_mv         = c_res.sram_mv;
    Region& nw_nosr_lv      = c_res.nw_nosr_lv;      Region& nw_nosr_mv      = c_res.nw_nosr_mv;
    Region& pcomp_in_nw_lv  = c_res.pcomp_in_nw_lv;  Region& pcomp_in_nw_mv  = c_res.pcomp_in_nw_mv;
    Region& df4d_nw_lv      = c_res.df4d_nw_lv;      Region& df4d_nw_mv      = c_res.df4d_nw_mv;
    Region& ncomp_in_nw_lv  = c_res.ncomp_in_nw_lv;  Region& ncomp_in_nw_mv  = c_res.ncomp_in_nw_mv;
    Region& comp_df6_lv     = c_res.comp_df6_lv;     Region& poly_df6_lv     = c_res.poly_df6_lv;
    Region& comp_df6_mv     = c_res.comp_df6_mv;     Region& poly_df6_mv     = c_res.poly_df6_mv;
    Region& comp_nootp      = c_res.comp_nootp;      Region& df11_vio        = c_res.df11_vio;
    Region& df12_vio        = c_res.df12_vio;
    Region& pactive_lv      = c_res.pactive_lv;      Region& pactive_mv      = c_res.pactive_mv;
    Region& nactive_psub_lv = c_res.nactive_psub_lv; Region& nactive_psub_mv = c_res.nactive_psub_mv;
    Region& ptap_psub       = c_res.ptap_psub;       Region& nactive_lpw_lv  = c_res.nactive_lpw_lv;
    Region& nactive_lpw_mv  = c_res.nactive_lpw_mv;  Region& ptap_lpw        = c_res.ptap_lpw;
    Region& ncomp_out_nw_lv = c_res.ncomp_out_nw_lv; Region& ncomp_out_nw_mv = c_res.ncomp_out_nw_mv;
    Region& pcomp_out_nw    = c_res.pcomp_out_nw;
    Region& pcomp_out_nw_lv = c_res.pcomp_out_nw_lv; Region& pcomp_out_nw_mv = c_res.pcomp_out_nw_mv;

    NplusOut np_res = nplus_fut.get();
    Region& np3_nplus    = np_res.np3_nplus;
    Region& np3a_pcomp   = np_res.np3a_pcomp;   Region& np3bi_nplus  = np_res.np3bi_nplus;
    Region& np3bi_pcomp  = np_res.np3bi_pcomp;  Region& np3bii_pcomp = np_res.np3bii_pcomp;
    Region& np3c_nplus   = np_res.np3c_nplus;   Region& np3ci_pcomp  = np_res.np3ci_pcomp;
    Region& np3cii_pcomp = np_res.np3cii_pcomp; Region& np4a_vio     = np_res.np4a_vio;
    Region& np4b_vio     = np_res.np4b_vio;     Region& np5b_vio     = np_res.np5b_vio;
    Region& np5ci_vio    = np_res.np5ci_vio;    Region& np5cii_vio   = np_res.np5cii_vio;
    Region& np5di_vio    = np_res.np5di_vio;    Region& np5dii_vio   = np_res.np5dii_vio;
    Region& np6_vio      = np_res.np6_vio;      Region& np11_vio     = np_res.np11_vio;
    Region& np12_vio     = np_res.np12_vio;

    PplusOut pp_res = pplus_fut.get();
    Region& pp3_pplus    = pp_res.pp3_pplus;
    Region& pp3a_ncomp   = pp_res.pp3a_ncomp;   Region& pp3b_pplus   = pp_res.pp3b_pplus;
    Region& pp3bi_ncomp  = pp_res.pp3bi_ncomp;  Region& pp3bii_ncomp = pp_res.pp3bii_ncomp;
    Region& pp3c_pplus   = pp_res.pp3c_pplus;   Region& pp3ci_ncomp  = pp_res.pp3ci_ncomp;
    Region& pp3cii_ncomp = pp_res.pp3cii_ncomp; Region& pp4a_vio     = pp_res.pp4a_vio;
    Region& pp4b_vio     = pp_res.pp4b_vio;     Region& pp5b_vio     = pp_res.pp5b_vio;
    Region& pp5ci_vio    = pp_res.pp5ci_vio;    Region& pp5cii_vio   = pp_res.pp5cii_vio;
    Region& pp5di_vio    = pp_res.pp5di_vio;    Region& pp5dii_vio   = pp_res.pp5dii_vio;
    Region& pp6_vio      = pp_res.pp6_vio;      Region& pp11_vio     = pp_res.pp11_vio;
    Region& pp12_vio     = pp_res.pp12_vio;

    // =========================================================================
    // 6. BEOL, Contact, Via, MSlot, GuardRing, Dummy, MIM-B
    // =========================================================================
    prof_mark("5bcd_parallel_feol");
    auto f_co_nosr = std::async(std::launch::async, [&]() { return sub_fast(contact, sramcore, t_feol); });
    auto f_co_nolv = std::async(std::launch::async, [&]() { return sub_fast(contact, sram_lv, t_feol); });
    auto f_co_nb   = std::async(std::launch::async, [&]() { return rel_int(contact, ncomp_butted, t_feol); });
    auto f_co_pb   = std::async(std::launch::async, [&]() { return rel_int(contact, pcomp_butted, t_feol); });
    auto f_co7     = std::async(std::launch::async, [&]() { return sub_fast(and_fast(contact, comp, t_feol), otp_mk, t_feol); });
    auto f_co11    = std::async(std::launch::async, [&]() { return sub_fast(sub_fast(contact, poly2_drawn, t_feol), comp, t_feol); });
    Region contact_nosram  = f_co_nosr.get();
    Region contact_nosr_lv = f_co_nolv.get();
    auto f_co_cp   = std::async(std::launch::async, [&]() { return rel_int(contact_nosram, comp, t_feol); });
    auto f_co_pl   = std::async(std::launch::async, [&]() { return rel_int(contact_nosr_lv, poly2_drawn, t_feol); });
    Region contact_nbutt   = f_co_nb.get();
    Region contact_pbutt   = f_co_pb.get();
    Region contact_co7     = f_co7.get();
    Region poly_co7        = sub_fast(poly2_drawn, otp_mk, t_feol);
    Region co9_vio         = butt_np_edges.empty() ? E : rel_int(contact, edge::edges_to_boxes(butt_np_edges, 1, t_feol), t_feol);
    Region co11_vio        = f_co11.get();
    Region m1_nosram_lv    = sub_fast(m1_drawn, sram_lv, t_feol);
    Region contact_comp    = f_co_cp.get();
    Region contact_poly    = f_co_pl.get();

    // Collect background MSLOT + DCF.1a + Poly2 + Dummy results!
    prof_mark("6a_contact_beol");
    Poly2Out p2_res = poly2_fut.get();
    Region& poly2_lv      = p2_res.poly2_lv;      Region& poly2_mv      = p2_res.poly2_mv;
    Region& poly2_pl1_lv  = p2_res.poly2_pl1_lv;  Region& poly2_pl1_mv  = p2_res.poly2_pl1_mv;
    Region& poly2_pl1a_lv = p2_res.poly2_pl1a_lv; Region& poly2_pl1a_mv = p2_res.poly2_pl1a_mv;
    Region& pl2_lv_vio    = p2_res.pl2_lv_vio;    Region& pl2_5vn_vio   = p2_res.pl2_5vn_vio;
    Region& pl2_5vp_vio   = p2_res.pl2_5vp_vio;   Region& pl2_6vn_vio   = p2_res.pl2_6vn_vio;
    Region& pl2_6vp_vio   = p2_res.pl2_6vp_vio;   Region& poly_pl3a     = p2_res.poly_pl3a;
    Region& poly_pl_lv    = p2_res.poly_pl_lv;    Region& comp_pl       = p2_res.comp_pl;
    Region& pl4_lv_vio    = p2_res.pl4_lv_vio;    Region& pl4_mv_vio    = p2_res.pl4_mv_vio;
    Region& poly_pl5a_mv  = p2_res.poly_pl5a_mv;  Region& pl6_vio       = p2_res.pl6_vio;
    Region& pl7_lv_vio    = p2_res.pl7_lv_vio;    Region& pl7_mv_vio    = p2_res.pl7_mv_vio;
    Region& pl9_vio       = p2_res.pl9_vio;       Region& pl11_vio      = p2_res.pl11_vio;
    Region& pl12_vio      = p2_res.pl12_vio;
    MslotOut md_res = mslot_fut.get();
    Region dcf1a_unfilled = dcf1a_fut.get();
    DummyOut dm_res = dummy_fut.get();
    prof_mark("6b_wait_bg_futures");
    Region& top_dont_slot_raw = md_res.top_dont_slot_raw;
    Region& m4_dont_slot_raw  = md_res.m4_dont_slot_raw;
    Region& m1_slotted        = md_res.m1_slotted;
    Region& m2_slotted        = md_res.m2_slotted;
    Region& m3_slotted        = md_res.m3_slotted;
    Region& m4_slotted        = md_res.m4_slotted;
    Region& m5_slotted        = md_res.m5_slotted;
    Region& dpf1_vio          = dm_res.dpf1_vio;
    Region& dm_keepout        = dm_res.dm_keepout;
    Region& dcf_in_nw         = dm_res.dcf_in_nw;
    Region& dcf_in_dn         = dm_res.dcf_in_dn;
    Region& dcf_in_lpw        = dm_res.dcf_in_lpw;
    Region& dcf_in_dg         = dm_res.dcf_in_dg;
    Region& dpf_in_nw         = dm_res.dpf_in_nw;
    Region& dpf_in_dn         = dm_res.dpf_in_dn;
    Region& dpf_in_lpw        = dm_res.dpf_in_lpw;
    Region& dpf_in_dg         = dm_res.dpf_in_dg;

    // Guard Ring (computed concurrently in background Stream A4!)
    GuardRingOut gr_res = gr_fut.get();
    Region& gr_comp     = gr_res.gr_comp;
    Region& gr1_vio     = gr_res.gr1_vio;
    Region& gr3_vio     = gr_res.gr3_vio;
    Region& gr11_vio    = gr_res.gr11_vio;
    Region& gr_comp_out = gr_res.gr_comp_out;
    Region& gr_nw_out   = gr_res.gr_nw_out;
    Region& gr_pl_out   = gr_res.gr_pl_out;
    Region& gr_m1_out   = gr_res.gr_m1_out;
    Region& gr_m2_out   = gr_res.gr_m2_out;
    Region& gr_m3_out   = gr_res.gr_m3_out;
    Region& gr_m4_out   = gr_res.gr_m4_out;
    Region& gr_m5_out   = gr_res.gr_m5_out;
    Region& gr_m1_in    = gr_res.gr_m1_in;
    Region& gr_m2_in    = gr_res.gr_m2_in;
    Region& gr_m3_in    = gr_res.gr_m3_in;
    Region& gr_m4_in    = gr_res.gr_m4_in;
    Region& gr_m5_in    = gr_res.gr_m5_in;
    Region& gr_pcomp_in = gr_res.gr_pcomp_in;

    // MIM-B
    Region mim_vplate = E, mim_bplate = E, mim_via4 = E, mim_via4_in = E, mim_via4_bp = E, mim7_vio = E, mim11_vio = E;
    if (!fusetop.empty()) {
        mim_bplate  = rel_int(m4_drawn, fusetop, nthr);
        mim_vplate  = and_fast(sized(fusetop, um(1.06), true, nthr), mim_bplate, nthr);
        mim_via4    = rel_ov(via4, mim_vplate, nthr);
        mim_via4_in = rel_int(via4, fusetop, nthr);
        mim_via4_bp = rel_out(rel_int(via4, mim_bplate, nthr), fusetop, nthr);
        mim7_vio    = sub_fast(fusetop, cap_mk, nthr);
        double max_mim_a = 10000.0 * 1e6; // 10000 um^2 in nm^2
        Region m11;
        for (const auto& bp : mim_bplate.polys) {
            if (conn::poly_area_dbu2(bp) > max_mim_a) {
                Region one; one.polys.push_back(bp); one.recompute_meta(); one.is_merged = true;
                Region sf = and_fast(fusetop, one, 1);
                double fa = 0.0;
                for (const auto& fp : sf.polys) fa += conn::poly_area_dbu2(fp);
                if (fa > max_mim_a) { m11.polys.push_back(bp); }
            }
        }
        if (!m11.empty()) { m11.recompute_meta(); mim11_vio = merge_region(m11, nthr); }
    }

    // =========================================================================
    // 7. Analog / Special / SRAM / OTP / YMTP / eFuse / LDMOS
    // =========================================================================
    Region hres1_poly = (sab.empty() || res_mk.empty()) ? E : rel_int(rel_int(rel_int(poly2_drawn, pplus, nthr), sab, nthr), res_mk, nthr);
    Region hres_poly  = resistor.empty() ? E : rel_int(hres1_poly, resistor, nthr);
    Region hres_res   = hres1_poly.empty() ? E : rel_int(resistor, hres1_poly, nthr);
    Region hres_cont  = hres_poly.empty() ? E : and_fast(contact, hres_poly, nthr);
    Region hres9_sab  = hres_poly.empty() ? E : rel_int(rel_int(rel_int(sab, pplus, nthr), res_mk, nthr), resistor, nthr);
    Region poly_nosab = sab.empty() ? E : rel_not_int(poly2_drawn, sab, nthr);
    Region hres10_vio = E, hres12a_vio = E;
    if (!hres_poly.empty()) {
        hres10_vio = and_fast(rel_not_ov(pplus, sab, nthr), hres_poly, nthr);
        auto mk_e = edge::clip_edges_with_region(
            edge::edges_sub(edge::region_to_edges(res_mk), edge::region_to_edges(and_fast(sub_fast(poly2_drawn, pplus, nthr), sab, nthr)), nthr),
            poly2_drawn, 1, nthr);
        if (!mk_e.empty()) hres12a_vio = rel_int(rel_int(res_mk, resistor, nthr), edge::edges_to_boxes(mk_e, 1, nthr), nthr);
    }

    Region lres_poly  = (sab.empty() || res_mk.empty()) ? E : rel_int(rel_int(rel_int(poly2_drawn, nplus, nthr), sab, nthr), res_mk, nthr);
    Region lres_cont  = lres_poly.empty() ? E : and_fast(contact, lres_poly, nthr);
    Region lres9a_vio = E;
    if (!lres_poly.empty()) {
        auto mk_e = edge::clip_edges_with_region(
            edge::edges_sub(edge::region_to_edges(res_mk), edge::region_to_edges(and_fast(and_fast(poly2_drawn, nplus, nthr), sab, nthr)), nthr),
            poly2_drawn, 1, nthr);
        if (!mk_e.empty()) lres9a_vio = rel_int(rel_int(res_mk, lres_poly, nthr), edge::edges_to_boxes(mk_e, 1, nthr), nthr);
    }

    Region pres_poly  = (sab.empty() || res_mk.empty()) ? E : rel_not_int(rel_int(rel_int(rel_int(poly2_drawn, pplus, nthr), sab, nthr), res_mk, nthr), resistor, nthr);
    Region pres_cont  = pres_poly.empty() ? E : and_fast(contact, pres_poly, nthr);
    Region pres9a_vio = E;
    if (!pres_poly.empty()) {
        auto mk_e = edge::clip_edges_with_region(
            edge::edges_sub(edge::region_to_edges(res_mk), edge::region_to_edges(and_fast(and_fast(poly2_drawn, pplus, nthr), sab, nthr)), nthr),
            poly2_drawn, 1, nthr);
        if (!mk_e.empty()) pres9a_vio = rel_int(rel_int(res_mk, pres_poly, nthr), edge::edges_to_boxes(mk_e, 1, nthr), nthr);
    }

    Region res_mk_big = E;
    if (!res_mk.empty()) {
        double a15k = 15000.0 * 1e6; // 15000 um^2 in nm^2
        int32_t d80u = um(80.0);
        Region big;
        for (const auto& p : res_mk.polys) {
            if (conn::poly_area_dbu2(p) > a15k && std::min(p.bbox.width(), p.bbox.height()) > d80u) {
                big.polys.push_back(p);
            }
        }
        if (!big.empty()) { big.recompute_meta(); res_mk_big = merge_region(big, nthr); }
    }

    // DRC_BJT & LVS_BJT
    Region bjt1_vio = E, bjt2_vio = E, bjt_comp_out = E, lvs_bjt1_vio = E;
    if (!drc_bjt.empty()) {
        Region vnpn_e = and_fast(and_fast(and_fast(ncomp, lvs_bjt, nthr), dnwell, nthr), drc_bjt, nthr);
        Region vnpn_b = and_fast(and_fast(and_fast(pcomp, lvpwell, nthr), dnwell, nthr), drc_bjt, nthr);
        Region vnpn_c = and_fast(sub_fast(and_fast(ncomp, dnwell, nthr), lvs_bjt, nthr), drc_bjt, nthr);
        Region drc_bjt_npn = rel_int(rel_int(rel_int(drc_bjt, vnpn_e, nthr), vnpn_b, nthr), vnpn_c, nthr);
        bjt1_vio = sub_fast(rel_int(dnwell, drc_bjt_npn, nthr), drc_bjt_npn, nthr);
        bjt2_vio = sub_fast(rel_int(rel_out(pcomp, all_nwell, nthr), drc_bjt, nthr), drc_bjt, nthr);
        bjt_comp_out = rel_out(comp, drc_bjt, nthr);
    }
    if (!lvs_bjt.empty()) {
        Region vnpn_e2 = rel_in(rel_int(ncomp, lvs_bjt, nthr), dnwell, nthr);
        Region vpnp_e2 = rel_in(rel_int(pcomp, lvs_bjt, nthr), nwell, nthr);
        lvs_bjt1_vio = sub_fast(or_fast(vnpn_e2, vpnp_e2, nthr), lvs_bjt, nthr);
    }

    // eFuse (computed concurrently in background Stream A3!)
    EfuseOut ef_res = efuse_fut.get();
    Region& ef_cathode  = ef_res.ef_cathode;
    Region& ef_anode    = ef_res.ef_anode;
    Region& ef_plfuse   = ef_res.ef_plfuse;
    Region& ef_cont_cat = ef_res.ef_cont_cat;
    Region& ef_cont_ano = ef_res.ef_cont_ano;
    Region& ef_excl_sep = ef_res.ef_excl_sep;
    Region& ef_vio      = ef_res.ef_vio;

    // LDNMOS & LDPMOS
    Region ld_n = ldmos_xtor.empty() ? E : rel_int(ldmos_xtor, mvsd, nthr);
    Region ld_p = ldmos_xtor.empty() ? E : rel_int(ldmos_xtor, mvpsd, nthr);
    Region mdn_poly = E, mdn_ch = E, mdn_mvsd = E, mdn_pcomp_nb = E, mdn_pcomp_b = E, mdn_src = E;
    Region mdn_ncomp = E, mdn_ncomp_out = E, mdn_comp_mvsd = E, mdn_vio = E;
    if (!ld_n.empty() || !mvsd.empty()) {
        mdn_poly      = and_fast(and_fast(poly2_drawn, dualgate, nthr), ld_n, nthr);
        Region poly_mdn_c = and_fast(mdn_poly, ncomp, nthr);
        mdn_ch        = sub_fast(poly_mdn_c, mvsd, nthr);
        mdn_mvsd      = and_fast(and_fast(mvsd, dualgate, nthr), ld_n, nthr);
        Region pcomp_mdn = and_fast(and_fast(pcomp, ld_n, nthr), dualgate, nthr);
        mdn_pcomp_nb  = rel_not_int(pcomp_mdn, ncomp, nthr);
        mdn_pcomp_b   = rel_int(pcomp_mdn, ncomp, nthr);
        mdn_src       = sub_fast(rel_int(ncomp, and_fast(mdn_poly, mvsd, nthr), nthr), poly2_drawn, nthr);
        mdn_ncomp     = and_fast(ncomp, ld_n, nthr);
        mdn_ncomp_out = rel_not_int(ncomp, mvsd, nthr);
        mdn_comp_mvsd = and_fast(and_fast(and_fast(comp, ld_n, nthr), dualgate, nthr), mvsd, nthr);
        Region t1 = sub_fast(and_fast(or_fast(or_fast(ncomp, poly2_drawn, nthr), mvsd, nthr), ld_n, nthr), dualgate, nthr);
        Region t2 = sub_fast(and_fast(or_fast(or_fast(sub_fast(sub_fast(rel_int(ncomp, mvsd, nthr), poly2_drawn, nthr), mvsd, nthr),
                                                      sub_fast(rel_int(ngate, mvsd, nthr), mvsd, nthr), nthr),
                                              and_fast(ncomp, mvsd, nthr), nthr), dualgate, nthr), ld_n, nthr);
        Region t3 = or_fast(sub_fast(rel_not_out(dualgate, ld_n, nthr), ld_n, nthr), sub_fast(and_fast(dualgate, mvsd, nthr), ld_n, nthr), nthr);
        Region t4 = rel_int(sub_fast(mdn_poly, nplus, nthr), and_fast(mdn_poly, nplus, nthr), nthr, 2, INT32_MAX);
        Region t5 = rel_int(and_fast(poly2_drawn, ld_n, nthr), sub_fast(poly2_drawn, ld_n, nthr), nthr);
        Region t6 = or_fast(or_fast(rel_not_int(mdn_ch, mdn_src, nthr, 1, 1), rel_not_int(mdn_ch, mvsd, nthr, 1, 1), nthr),
                            rel_int(mdn_src, mvsd, nthr), nthr);
        Region t7 = sub_fast(rel_int(contact, and_fast(and_fast(mdn_ncomp, dualgate, nthr), mvsd, nthr), nthr), and_fast(ncomp, mvsd, nthr), nthr);
        Region t8 = rel_not_in(and_fast(or_fast(or_fast(mdn_ncomp, mdn_poly, nthr), mdn_mvsd, nthr), ld_n, nthr),
                               and_fast(holes_only(pcomp, nthr), ld_n, nthr), nthr);
        mdn_vio = or_fast(or_fast(or_fast(t1, t2, nthr), or_fast(t3, t4, nthr), nthr),
                          or_fast(or_fast(t5, t6, nthr), or_fast(t7, t8, nthr), nthr), nthr);
    }

    Region mdp_poly = E, mdp_ch = E, mdp_mvpsd = E, mdp_ncomp_nb = E, mdp_ncomp_b = E, mdp_ncomp_dn = E;
    Region mdp_pcomp_dn = E, mdp_pcomp_out = E, mdp_dn = E, mdp_nw_out = E, mdp_nc_out = E;
    Region mdp_comp_mvpsd = E, mdp_pcomp_mvpsd = E, mdp_ncomp_gap = E, mdp_pcomp_gap = E, mdp_vio = E, mdp_ncomp_in_dn = E;
    if (!ld_p.empty() || !mvpsd.empty()) {
        mdp_dn          = and_fast(and_fast(dnwell, dualgate, nthr), ld_p, nthr);
        mdp_poly        = rel_in(poly2_drawn, mdp_dn, nthr);
        Region poly_mdp_c = rel_in(rel_in(and_fast(poly2_drawn, pcomp, nthr), ld_p, nthr), dualgate, nthr);
        mdp_ch          = sub_fast(poly_mdp_c, mvpsd, nthr);
        mdp_mvpsd       = and_fast(and_fast(mvpsd, dualgate, nthr), ld_p, nthr);
        mdp_ncomp_nb    = and_fast(and_fast(rel_not_int(ncomp, pcomp, nthr), ld_p, nthr), dualgate, nthr);
        mdp_ncomp_b     = and_fast(and_fast(rel_int(ncomp, pcomp, nthr), ld_p, nthr), dualgate, nthr);
        mdp_ncomp_dn    = sub_fast(sub_fast(and_fast(and_fast(ncomp, ld_p, nthr), dualgate, nthr), poly2_drawn, nthr), mvpsd, nthr);
        mdp_pcomp_dn    = sub_fast(sub_fast(and_fast(pcomp, mdp_dn, nthr), poly2_drawn, nthr), mvpsd, nthr);
        mdp_pcomp_out   = rel_not_int(rel_in(rel_in(pcomp, ld_p, nthr), dualgate, nthr), mvpsd, nthr);
        mdp_nw_out      = rel_out(nwell, ld_p, nthr);
        mdp_nc_out      = rel_out(ncomp, ld_p, nthr);
        mdp_comp_mvpsd  = and_fast(and_fast(and_fast(comp, mvpsd, nthr), dualgate, nthr), ld_p, nthr);
        mdp_pcomp_mvpsd = and_fast(and_fast(rel_int(pcomp, mvpsd, nthr), ld_p, nthr), dualgate, nthr);
        mdp_ncomp_in_dn = rel_in(rel_in(ncomp, dualgate, nthr), ld_p, nthr);
        mdp_ncomp_gap   = sub_fast(rel_int(rel_int(ncomp, ld_p, nthr), dualgate, nthr), m1_all, nthr);
        mdp_pcomp_gap   = sub_fast(rel_int(rel_int(rel_not_int(pcomp, mvpsd, nthr), ld_p, nthr), dualgate, nthr), m1_all, nthr);
        Region mdp_src  = sub_fast(rel_int(pcomp, and_fast(poly_mdp_c, mvpsd, nthr), nthr), poly2_drawn, nthr);
        Region p_in_mv  = rel_in(pcomp, mvpsd, nthr);
        Region mdp_dn_h;
        for (const auto& p : mdp_dn.polys) if (!p.holes.empty()) { mdp_dn_h.polys.push_back(p); }
        mdp_dn_h.recompute_meta();
        mdp_dn_h.is_merged = true;
        Region t1 = sub_fast(and_fast(or_fast(or_fast(sub_fast(sub_fast(pcomp, poly2_drawn, nthr), mvpsd, nthr),
                                                      sub_fast(pgate, mvpsd, nthr), nthr),
                                              and_fast(pcomp, mvpsd, nthr), nthr), ld_p, nthr), dualgate, nthr);
        Region t2 = or_fast(rel_not_in(mvpsd, ld_p, nthr), sub_fast(ld_p, dualgate, nthr), nthr);
        Region pdl = and_fast(and_fast(poly2_drawn, dualgate, nthr), ld_p, nthr);
        Region t3 = rel_int(sub_fast(pdl, pplus, nthr), and_fast(pdl, pplus, nthr), nthr, 2, INT32_MAX);
        Region t4 = or_fast(or_fast(rel_not_int(mdp_ch, mdp_src, nthr, 1, 1), rel_not_int(mdp_ch, mvpsd, nthr, 1, 1), nthr),
                            rel_int(mdp_src, mvpsd, nthr), nthr);
        Region t5 = rel_not_in(rel_int(contact, and_fast(and_fast(p_in_mv, dualgate, nthr), ld_p, nthr), nthr), p_in_mv, nthr);
        Region t6 = rel_not_cov(mdp_dn_h, ncomp, nthr);
        mdp_vio = or_fast(or_fast(or_fast(t1, t2, nthr), or_fast(t3, t4, nthr), nthr), or_fast(t5, t6, nthr), nthr);
    }

    // SRAM 3.3V & 5.0V
    Region sram_nw_lv = sram_lv.empty() ? E : and_fast(nwell_n_dn, sram_lv, nthr);
    Region sram_pc_lv = sram_lv.empty() ? E : and_fast(rel_out(pcomp, dnwell, nthr), sram_lv, nthr);
    Region sram_nc_lv = sram_lv.empty() ? E : and_fast(rel_out(rel_out(ncomp, nwell, nthr), dnwell, nthr), sram_lv, nthr);
    Region sram_co_lv = sram_lv.empty() ? E : and_fast(contact, sram_lv, nthr);
    Region sram_co_pl_lv = sram_co_lv.empty() ? E : rel_int(sram_co_lv, poly2_drawn, nthr);
    Region sram_co_cp_lv = sram_co_lv.empty() ? E : rel_int(sram_co_lv, comp, nthr);
    Region sram_pl_lv = sram_lv.empty() ? E : and_fast(poly2_drawn, sram_lv, nthr);
    Region sram_cp_lv = sram_lv.empty() ? E : and_fast(comp, sram_lv, nthr);
    Region sram_m1_lv = sram_lv.empty() ? E : and_fast(m1_drawn, sram_lv, nthr);

    Region sram_nw_mv = sram_mv.empty() ? E : and_fast(nwell_n_dn, sram_mv, nthr);
    Region sram_pc_mv = sram_mv.empty() ? E : and_fast(rel_out(pcomp, dnwell, nthr), sram_mv, nthr);
    Region sram_nc_mv = sram_mv.empty() ? E : and_fast(rel_out(rel_out(ncomp, nwell, nthr), dnwell, nthr), sram_mv, nthr);
    Region sram_co_mv = sram_mv.empty() ? E : and_fast(contact, sram_mv, nthr);
    Region sram_co_cp_mv = sram_co_mv.empty() ? E : rel_int(sram_co_mv, comp, nthr);
    Region sram_pl_mv = sram_mv.empty() ? E : and_fast(poly2_drawn, sram_mv, nthr);
    Region sram_pl_mv_int = sram_mv.empty() ? E : rel_int(poly2_drawn, sram_mv, nthr);
    Region sram_cp_mv = sram_mv.empty() ? E : and_fast(comp, sram_mv, nthr);
    Region sram_lpw_mv = sram_mv.empty() ? E : and_fast(lvpwell_dn, sram_mv, nthr);
    Region sram_pc_dn_mv = sram_mv.empty() ? E : and_fast(rel_in(pcomp, dnwell, nthr), sram_mv, nthr);
    Region sram_nc_dn_mv = sram_mv.empty() ? E : and_fast(rel_in(ncomp, dnwell, nthr), sram_mv, nthr);
    Region sram_pl5a_mv = sram_pl_mv.empty() ? E : rel_not_ov(sram_pl_mv, sram_cp_mv, nthr);
    Region sram_pl5b_mv = sram_pl_mv.empty() ? E : rel_ov(sram_pl_mv, sram_cp_mv, nthr);

    // OTP_MK
    Region comp_otp      = otp_mk.empty() ? E : and_fast(comp, otp_mk, nthr);
    Region comp_otp_int  = otp_mk.empty() ? E : rel_int(comp, otp_mk, nthr);
    Region poly_otp      = otp_mk.empty() ? E : and_fast(poly2_drawn, otp_mk, nthr);
    Region poly_otp_int  = otp_mk.empty() ? E : rel_int(poly2_drawn, otp_mk, nthr);
    Region sab_otp       = otp_mk.empty() ? E : and_fast(sab, otp_mk, nthr);
    Region tgate_otp     = otp_mk.empty() ? E : and_fast(tgate, otp_mk, nthr);
    Region o_pl2_vio     = edge::gate_len_vio(tgate_otp, comp, um(0.22), nthr);
    Region poly_otp_pl3a = otp_mk.empty() ? E : and_fast(or_fast(tgate, sub_fast(poly2_drawn, comp, nthr), nthr), otp_mk, nthr);
    Region sab_otp_lv    = sab_otp.empty() ? E : rel_not_int(sab_otp, mv_mask, nthr);
    Region sab_otp_mv    = sab_otp.empty() ? E : and_fast(sab_otp, mv_mask, nthr);
    Region sab_otp_out_c = sab_otp.empty() ? E : and_fast(rel_out(sab, comp, nthr), otp_mk, nthr);
    Region comp_out_sab  = sab_otp.empty() ? E : rel_out(comp, sab, nthr);
    Region sab_otp_out_g = sab_otp_lv.empty() ? E : rel_out(sab_otp_lv, tgate, nthr);
    Region tgate_out_sab = sab_otp_lv.empty() ? E : rel_out(tgate, sab, nthr);
    Region cont_otp_comp = comp_otp.empty() ? E : rel_not_out(contact, comp_otp, nthr);
    Region o_pl_ort_vio  = E;
    if (!comp_otp.empty()) {
        auto ce = edge::edges_and(edge::region_to_edges(sub_fast(comp_otp, poly_otp, nthr)), tgate_edges, nthr);
        // KLayout with_angle(0.0, 0.1, True, True): inverse=true, absolute=true (0 deg legal, 90 deg & 45 deg flagged!)
        auto non_ort = edge::edges_with_angle(ce, 0.0, 0.1, true, true, true);
        if (!non_ort.empty()) o_pl_ort_vio = rel_not_int(edge::edges_to_boxes(non_ort, 1, nthr), mv_mask, nthr);
    }

    // YMTP_MK
    Region ymtp_lv = ymtp_mk.empty() ? E : rel_not_int(ymtp_mk, mv_mask, nthr);
    Region ymtp_mv = ymtp_mk.empty() ? E : rel_int(ymtp_mk, mv_mask, nthr);
    Region ymtp_nw_lv = ymtp_lv.empty() ? E : and_fast(nwell_n_dn, ymtp_lv, nthr);
    Region ymtp_nw_mv = ymtp_mv.empty() ? E : and_fast(nwell_n_dn, ymtp_mv, nthr);
    Region ymtp_cp_lv = ymtp_lv.empty() ? E : and_fast(comp, ymtp_lv, nthr);
    Region ymtp_cp_mv = ymtp_mv.empty() ? E : and_fast(comp, ymtp_mv, nthr);
    Region ymtp_cp_mv_int = ymtp_mv.empty() ? E : rel_int(comp, ymtp_mv, nthr);
    Region ymtp_cp_mv_nootp = ymtp_mv.empty() ? E : and_fast(sub_fast(comp, otp_mk, nthr), ymtp_mv, nthr);
    Region ymtp_pl_lv = ymtp_lv.empty() ? E : and_fast(poly2_drawn, ymtp_lv, nthr);
    Region ymtp_pl_mv = ymtp_mv.empty() ? E : and_fast(poly2_drawn, ymtp_mv, nthr);
    Region ymtp_pl_mv_int = ymtp_mv.empty() ? E : rel_int(poly2_drawn, ymtp_mv, nthr);
    Region ymtp_pl1_lv = ymtp_pl_lv.empty() ? E : rel_out(ymtp_pl_lv, plfuse, nthr);
    Region ymtp_g_lv = ymtp_lv.empty() ? E : sub_fast(and_fast(tgate, ymtp_lv, nthr), otp_mk, nthr);
    Region ymtp_g_mv = ymtp_mv.empty() ? E : sub_fast(and_fast(tgate, ymtp_mv, nthr), otp_mk, nthr);
    Region y_pl2_lv_vio = edge::gate_len_vio(ymtp_g_lv, comp, um(0.13), nthr);
    Region y_pl2_mv_vio = edge::gate_len_vio(ymtp_g_mv, comp, um(0.47), nthr);
    Region ymtp_nc_lv = ymtp_lv.empty() ? E : rel_out(and_fast(ncomp, ymtp_lv, nthr), all_nwell, nthr);
    Region ymtp_nc_mv = ymtp_mv.empty() ? E : rel_out(and_fast(ncomp, ymtp_mv, nthr), all_nwell, nthr);
    Region ymtp_pl5a_lv = ymtp_pl_lv.empty() ? E : rel_not_ov(ymtp_pl_lv, ymtp_cp_lv, nthr);
    Region ymtp_pl5b_lv = ymtp_pl_lv.empty() ? E : rel_ov(ymtp_pl_lv, ymtp_cp_lv, nthr);
    Region ymtp_pl5a_mv = ymtp_pl_mv.empty() ? E : rel_not_ov(ymtp_pl_mv, ymtp_cp_mv, nthr);
    Region ymtp_pl5b_mv = ymtp_pl_mv.empty() ? E : rel_ov(ymtp_pl_mv, ymtp_cp_mv, nthr);

    // Density DCF.1a computed concurrently in background Stream A!

    // Well-ID vectors & U-shaped non-box well geodesic reachability for DF.13 & DF.14!
    std::vector<uint32_t> all_nw_ids(all_nwell.polys.size());
    for (size_t i = 0; i < all_nw_ids.size(); ++i) all_nw_ids[i] = (uint32_t)(i + 1);
    std::vector<uint32_t> lpw_dn_ids(dnwell_p.polys.size());
    for (size_t i = 0; i < lpw_dn_ids.size(); ++i) lpw_dn_ids[i] = (uint32_t)(i + 1);

    prof_mark("7_special_sram_otp_ymtp");
    int32_t tap_20um = um(20.0);
    Region unr_pact_lv = edge::nonbox_geodesic_unreached(pactive_lv, ntap, all_nwell, tap_20um, nthr);
    Region unr_pact_mv = edge::nonbox_geodesic_unreached(pactive_mv, ntap, all_nwell, tap_20um, nthr);
    Region unr_nact_lv = edge::nonbox_geodesic_unreached(nactive_lpw_lv, ptap_lpw, dnwell_p, tap_20um, nthr);
    Region unr_nact_mv = edge::nonbox_geodesic_unreached(nactive_lpw_mv, ptap_lpw, dnwell_p, tap_20um, nthr);
    prof_mark("7b_geodesic_df13_df14");

    // Join async 3D connectivity future (already overlapped behind derivation!)
    auto conn_pair = conn_fut.get();
    auto conn_res  = std::move(conn_pair.first);
    st.conn_ms     = conn_pair.second;
    if (!opt.quiet) {
        printf("[IronGPU-Extract] 3D Connectivity: %u nodes, %u unique nets in %.1f ms (overlapped!)\n",
               conn_res.total_nodes, conn_res.unique_nets, st.conn_ms);
        fflush(stdout);
    }

    st.derive_ms = ms_from(t2) - st.antenna_ms;
    if (!opt.quiet) {
        printf("[IronGPU-Extract] Derived all 486-rule regions in %.1f ms; exporting binaries...\n", st.derive_ms);
        fflush(stdout);
    }

    // =========================================================================
    // 8. Export ALL Edge Layers, Net Sidecars & Via Layers (Parallel + Hardlink Dedup!)
    // =========================================================================
    auto t3 = std::chrono::steady_clock::now();
    enum class NetKind { NONE, CONN_NW, CONN_DN, CONN_LVP, CONN_MVSD, CONN_MVPSD, CONN_NAT, WELL_NW, WELL_LVP, WELL_ZERO };
    struct EdgeSpec {
        const char* name;
        const Region* reg;
        NetKind nkind = NetKind::NONE;
        const Region* unr = nullptr;
    };

    std::vector<EdgeSpec> specs = {
        // Density
        {"COMP_density", &comp_all}, {"Poly2_density", &poly2_all},
        {"Metal1_density", &m1_all}, {"Metal2_density", &m2_all}, {"Metal3_density", &m3_all},
        {"Metal4_density", &m4_all}, {"Metal5_density", &m5_all},
        {"DCF1a_unfilled", &dcf1a_unfilled},
        // Base & FEOL
        {"Nwell", &nwell, NetKind::CONN_NW}, {"Nwell_LV", &nwell_lv, NetKind::CONN_NW}, {"Nwell_MV", &nwell_mv, NetKind::CONN_NW},
        {"Nwell_n_DN_LV", &nwell_n_dn_lv, NetKind::CONN_NW}, {"Nwell_n_DN_MV", &nwell_n_dn_mv, NetKind::CONN_NW},
        {"Nwell_n_DN_LV_noYMTP", &nwell_n_dn_lv_noymtp, NetKind::CONN_NW}, {"Nwell_n_DN_MV_noYMTP", &nwell_n_dn_mv_noymtp, NetKind::CONN_NW},
        {"Nwell_res_LV", &nwell_res_lv}, {"Nwell_res_MV", &nwell_res_mv},
        {"Nwell_in_DN_LV", &nwell_in_dn_lv}, {"Nwell_in_DN_MV", &nwell_in_dn_mv}, {"NW6_vio", &nw6_vio},
        {"DNwell", &dnwell, NetKind::CONN_DN}, {"DNwell_3p3v", &dnwell_3p3v}, {"DNwell_56v", &dnwell_56v},
        {"DNwell_in_DG", &dn_in_dg}, {"DN3_vio", &dn3_vio},
        {"LVPwell", &lvpwell}, {"LVPwell_DN", &lvpwell_dn},
        {"LVPwell_DN_LV", &lvp_dn_lv, NetKind::CONN_LVP}, {"LVPwell_DN_MV", &lvp_dn_mv, NetKind::CONN_LVP},
        {"LVPwell_DN3p3v", &lvpwell_dn3p3v}, {"LVPwell_DN56v", &lvpwell_dn56v},
        {"LVPwell_out_DN", &lvp_out_dn}, {"LPW5_vio", &lpw5_vio},
        {"Dualgate", &dualgate}, {"COMP_in_DG", &comp_in_dg}, {"COMP_out_DG", &comp_out_dg},
        {"Poly2_in_DG", &poly_in_dg}, {"DV7_vio", &dv7_vio}, {"DV9_vio", &dv9_vio},
        {"COMP", &comp}, {"COMP_LV", &comp_lv}, {"COMP_MV", &comp_mv}, {"COMP_MV_noMVSD", &comp_mv_nomv},
        {"COMP_MOSCAP", &comp_moscap}, {"COMP_noMOSCAP", &comp_nomoscap},
        {"COMP_LV_noOTP", &comp_lv_nootp}, {"COMP_MV_noOTP", &comp_mv_nootp}, {"COMP_noOTP", &comp_nootp},
        {"DF2a_LV_vio", &df2a_lv_vio}, {"DF2a_MV_vio", &df2a_mv_vio}, {"DF3b_vio", &df3b_vio},
        {"COMP_BJT_LV", &comp_bjt_lv}, {"DF3c_MV_vio", &df3c_mv_vio},
        {"Ntap_DN_LV", &ntap_dn_lv}, {"Ntap_DN_MV", &ntap_dn_mv},
        {"PCOMP_DN_LV", &pcomp_dn_lv}, {"PCOMP_DN_MV", &pcomp_dn_mv}, {"PCOMP_DN_MV_noSR", &pcomp_dn_mv_nosr},
        {"Ptap_DN_LV", &ptap_dn_lv}, {"Ptap_DN_MV", &ptap_dn_mv},
        {"NCOMP_LPW_LV", &ncomp_lpw_lv}, {"NCOMP_LPW_MV", &ncomp_lpw_mv},
        {"NW_noSR_LV", &nw_nosr_lv}, {"NW_noSR_MV", &nw_nosr_mv},
        {"PCOMP_in_NW_LV", &pcomp_in_nw_lv}, {"PCOMP_in_NW_MV", &pcomp_in_nw_mv},
        {"DF4d_NW_LV", &df4d_nw_lv}, {"DF4d_NW_MV", &df4d_nw_mv},
        {"NCOMP_in_NW_LV", &ncomp_in_nw_lv}, {"NCOMP_in_NW_MV", &ncomp_in_nw_mv},
        {"COMP_DF6_LV", &comp_df6_lv}, {"Poly_DF6_LV", &poly_df6_lv},
        {"COMP_DF6_MV", &comp_df6_mv}, {"Poly_DF6_MV", &poly_df6_mv},
        {"DF11_vio", &df11_vio}, {"DF12_vio", &df12_vio},
        {"Pactive_LV", &pactive_lv, NetKind::WELL_NW, &unr_pact_lv},
        {"Pactive_MV", &pactive_mv, NetKind::WELL_NW, &unr_pact_mv},
        {"Ntap", &ntap, NetKind::WELL_NW},
        {"Nactive_Psub_LV", &nactive_psub_lv, NetKind::WELL_ZERO},
        {"Nactive_Psub_MV", &nactive_psub_mv, NetKind::WELL_ZERO},
        {"Ptap_Psub", &ptap_psub, NetKind::WELL_ZERO},
        {"Nactive_LPW_LV", &nactive_lpw_lv, NetKind::WELL_LVP, &unr_nact_lv},
        {"Nactive_LPW_MV", &nactive_lpw_mv, NetKind::WELL_LVP, &unr_nact_mv},
        {"Ptap_LPW", &ptap_lpw, NetKind::WELL_LVP},
        {"NCOMP", &ncomp}, {"PCOMP", &pcomp},
        {"NCOMP_out_NW_LV", &ncomp_out_nw_lv}, {"NCOMP_out_NW_MV", &ncomp_out_nw_mv},
        {"PCOMP_out_NW", &pcomp_out_nw}, {"PCOMP_out_NW_LV", &pcomp_out_nw_lv}, {"PCOMP_out_NW_MV", &pcomp_out_nw_mv},
        // Poly2
        {"Poly2", &poly2_drawn}, {"Poly2_LV", &poly2_lv}, {"Poly2_MV", &poly2_mv},
        {"Poly2_PL1_LV", &poly2_pl1_lv}, {"Poly2_PL1_MV", &poly2_pl1_mv},
        {"Poly2_PL1a_LV", &poly2_pl1a_lv}, {"Poly2_PL1a_MV", &poly2_pl1a_mv},
        {"Gate", &tgate}, {"PL2_LV_vio", &pl2_lv_vio},
        {"PL2_5VN_vio", &pl2_5vn_vio}, {"PL2_5VP_vio", &pl2_5vp_vio},
        {"PL2_6VN_vio", &pl2_6vn_vio}, {"PL2_6VP_vio", &pl2_6vp_vio},
        {"Poly_PL3a", &poly_pl3a}, {"PL4_LV_vio", &pl4_lv_vio}, {"PL4_MV_vio", &pl4_mv_vio},
        {"Poly_PL_LV", &poly_pl_lv}, {"Poly_PL5a_MV", &poly_pl5a_mv}, {"COMP_PL", &comp_pl},
        {"PL6_vio", &pl6_vio}, {"PL7_LV_vio", &pl7_lv_vio}, {"PL7_MV_vio", &pl7_mv_vio},
        {"PL9_vio", &pl9_vio}, {"PL11_vio", &pl11_vio}, {"PL12_vio", &pl12_vio},
        // Nplus / Pplus
        {"Nplus", &nplus}, {"Pplus", &pplus},
        {"NP3_Nplus", &np3_nplus}, {"NP3a_PCOMP", &np3a_pcomp},
        {"NP3bi_Nplus", &np3bi_nplus}, {"NP3bi_PCOMP", &np3bi_pcomp}, {"NP3bii_PCOMP", &np3bii_pcomp},
        {"NP3c_Nplus", &np3c_nplus}, {"NP3ci_PCOMP", &np3ci_pcomp}, {"NP3cii_PCOMP", &np3cii_pcomp},
        {"NP4a_vio", &np4a_vio}, {"PP4a_vio", &pp4a_vio}, {"NP4b_vio", &np4b_vio}, {"PP4b_vio", &pp4b_vio},
        {"Ngate", &ngate}, {"Pgate", &pgate},
        {"NP5b_vio", &np5b_vio}, {"PP5b_vio", &pp5b_vio},
        {"NP5ci_vio", &np5ci_vio}, {"NP5cii_vio", &np5cii_vio}, {"NP5di_vio", &np5di_vio}, {"NP5dii_vio", &np5dii_vio},
        {"PP5ci_vio", &pp5ci_vio}, {"PP5cii_vio", &pp5cii_vio}, {"PP5di_vio", &pp5di_vio}, {"PP5dii_vio", &pp5dii_vio},
        {"NP6_vio", &np6_vio}, {"PP6_vio", &pp6_vio},
        {"NP7_PolySAB", &np7_poly_sab}, {"PP7_PolySAB", &pp7_poly_sab},
        {"PolySAB_in_NP", &poly_sab_in_np}, {"PolySAB_in_PP", &poly_sab_in_pp},
        {"COMPSAB_in_NP", &comp_sab_in_np}, {"COMPSAB_in_PP", &comp_sab_in_pp},
        {"NP11_vio", &np11_vio}, {"PP11_vio", &pp11_vio}, {"NP12_vio", &np12_vio}, {"PP12_vio", &pp12_vio},
        {"PP3_Pplus", &pp3_pplus}, {"PP3a_NCOMP", &pp3a_ncomp},
        {"PP3b_Pplus", &pp3b_pplus}, {"PP3bi_NCOMP", &pp3bi_ncomp}, {"PP3bii_NCOMP", &pp3bii_ncomp},
        {"PP3c_Pplus", &pp3c_pplus}, {"PP3ci_NCOMP", &pp3ci_ncomp}, {"PP3cii_NCOMP", &pp3cii_ncomp},
        // SAB / ESD / NAT
        {"SAB", &sab}, {"SAB_out_OTP", &sab_out_otp}, {"SAB_COMP_out", &sab_comp_out},
        {"SAB_PolyField", &sab_poly_field}, {"SAB_PolyGate", &sab_poly_gate},
        {"COMP_int_SAB", &comp_int_sab}, {"Poly_int_SAB", &poly_int_sab}, {"SAB_out_ESD", &sab_out_esd},
        {"SAB_Poly_NP", &sab_poly_np}, {"SAB_Poly_PP", &sab_poly_pp}, {"SAB_Poly", &poly_sab},
        {"SAB_NP_out", &sab_np_out}, {"SB15b_Poly", &sb15b_poly}, {"SB15b_Imp", &sb15b_imp}, {"SB16_vio", &sb16_vio},
        {"ESD", &esd}, {"ESD_NCOMP_out", &esd_ncomp_out}, {"ESD_NCOMP_in", &esd_ncomp_in},
        {"ESD_Imp_out", &esd_imp_out}, {"ESD_pl_vio", &esd_pl_vio}, {"ESD9_vio", &esd9_vio}, {"ESD10_vio", &esd10_vio},
        {"NAT", &nat}, {"NAT_NCOMP_in", &nat_ncomp_in}, {"NAT_COMP_out", &nat_comp_out},
        {"NAT4_vio", &nat4_vio}, {"NAT5_vio", &nat5_vio}, {"NAT_COMP_con", &nat_comp_con_multi, NetKind::CONN_NAT},
        {"NAT8_vio", &nat8_vio}, {"NAT_Poly_out", &nat_poly_out}, {"NAT9a_vio", &nat9a_vio},
        {"NAT11_vio", &nat11_vio}, {"NAT12_vio", &nat12_vio},
        // Contact / Metal / Via / MSlot / GuardRing
        {"Contact", &contact}, {"Contact_COMP", &contact_comp}, {"Contact_Poly", &contact_poly},
        {"Contact_Nbutt", &contact_nbutt}, {"Contact_Pbutt", &contact_pbutt},
        {"Contact_CO7", &contact_co7}, {"Poly_CO7", &poly_co7}, {"CO9_vio", &co9_vio}, {"CO11_vio", &co11_vio},
        {"Metal1", &m1_drawn}, {"Metal1_noSR_LV", &m1_nosram_lv},
        {"Metal2", &m2_drawn}, {"Metal3", &m3_drawn}, {"Metal4", &m4_drawn}, {"Metal5", &m5_drawn},
        {"Via1", &via1}, {"Via2", &via2}, {"Via3", &via3}, {"Via4", &via4},
        {"M1_slot", &m1_slot}, {"M2_slot", &m2_slot}, {"M3_slot", &m3_slot}, {"M4_slot", &m4_slot}, {"M5_slot", &m5_slot},
        {"M1_slotted", &m1_slotted}, {"M2_slotted", &m2_slotted}, {"M3_slotted", &m3_slotted},
        {"M4_slotted", &m4_slotted}, {"M5_slotted", &m5_slotted},
        {"M4_dont_slot", &m4_dont_slot_raw}, {"M5_dont_slot", &top_dont_slot_raw},
        {"GuardRing_MK", &guard_ring_mk}, {"GR1_vio", &gr1_vio}, {"GR3_vio", &gr3_vio}, {"GR11_vio", &gr11_vio},
        {"GR_COMP_out", &gr_comp_out}, {"GR_NW_out", &gr_nw_out}, {"GR_PL_out", &gr_pl_out},
        {"GR_M1_out", &gr_m1_out}, {"GR_M2_out", &gr_m2_out}, {"GR_M3_out", &gr_m3_out},
        {"GR_M4_out", &gr_m4_out}, {"GR_M5_out", &gr_m5_out},
        {"GR_M1_in", &gr_m1_in}, {"GR_M2_in", &gr_m2_in}, {"GR_M3_in", &gr_m3_in},
        {"GR_M4_in", &gr_m4_in}, {"GR_M5_in", &gr_m5_in}, {"GR_PCOMP_in", &gr_pcomp_in},
        // Dummy & Exclude
        {"COMP_dummy", &comp_dummy}, {"Poly2_dummy", &poly2_dummy}, {"DPF1_vio", &dpf1_vio},
        {"DCF_in_NW", &dcf_in_nw}, {"DCF_in_DN", &dcf_in_dn}, {"DCF_in_LPW", &dcf_in_lpw}, {"DCF_in_DG", &dcf_in_dg},
        {"DPF_in_NW", &dpf_in_nw}, {"DPF_in_DN", &dpf_in_dn}, {"DPF_in_LPW", &dpf_in_lpw}, {"DPF_in_DG", &dpf_in_dg},
        {"M1_dummy", &m1_dummy}, {"M2_dummy", &m2_dummy}, {"M3_dummy", &m3_dummy}, {"M4_dummy", &m4_dummy}, {"M5_dummy", &m5_dummy},
        {"DM_keepout", &dm_keepout}, {"NDMY", &ndmy}, {"PMNDMY", &pmndmy},
        {"RES_MK", &res_mk}, {"IND_MK", &ind_mk}, {"PAD", &pad}, {"MTPMARK", &mtpmark},
        // MIM-B
        {"Fusetop", &fusetop}, {"MIM_vplate", &mim_vplate}, {"MIM_bplate", &mim_bplate},
        {"MIM_via4", &mim_via4}, {"MIM_via4_in", &mim_via4_in}, {"MIM_via4_bp", &mim_via4_bp},
        {"MIM7_vio", &mim7_vio}, {"MIM11_vio", &mim11_vio},
        // Resistors, BJT, MCell
        {"HRES_res", &hres_res}, {"HRES_poly", &hres_poly}, {"HRES_cont", &hres_cont}, {"HRES_sab", &hres9_sab},
        {"HRES10_vio", &hres10_vio}, {"HRES12a_vio", &hres12a_vio}, {"Poly_noSAB", &poly_nosab},
        {"LRES_poly", &lres_poly}, {"LRES_cont", &lres_cont}, {"LRES9a_vio", &lres9a_vio},
        {"PRES_poly", &pres_poly}, {"PRES_cont", &pres_cont}, {"PRES9a_vio", &pres9a_vio},
        {"RES_MK_big", &res_mk_big}, {"Resistor", &resistor},
        {"DRC_BJT", &drc_bjt}, {"BJT1_vio", &bjt1_vio}, {"BJT2_vio", &bjt2_vio},
        {"BJT_COMP_out", &bjt_comp_out}, {"LVS_BJT1_vio", &lvs_bjt1_vio},
        {"MCELL_MK", &mcell_feol_mk},
        // eFuse
        {"EFUSE_MK", &efuse_mk}, {"EF_plfuse", &ef_plfuse}, {"EF_cathode", &ef_cathode}, {"EF_anode", &ef_anode},
        {"EF_cont_cat", &ef_cont_cat}, {"EF_cont_ano", &ef_cont_ano}, {"EF_excl_sep", &ef_excl_sep}, {"EF_vio", &ef_vio},
        // LDMOS
        {"MVSD", &mvsd, NetKind::CONN_MVSD}, {"MVPSD", &mvpsd, NetKind::CONN_MVPSD},
        {"LD_N", &ld_n}, {"LD_P", &ld_p},
        {"MDN_poly", &mdn_poly}, {"MDN_ch", &mdn_ch}, {"MDN_mvsd", &mdn_mvsd},
        {"MDN_pcomp_nb", &mdn_pcomp_nb}, {"MDN_pcomp_b", &mdn_pcomp_b}, {"MDN_src", &mdn_src},
        {"MDN_ncomp", &mdn_ncomp}, {"MDN_ncomp_out", &mdn_ncomp_out}, {"MDN_comp_mvsd", &mdn_comp_mvsd}, {"MDN_vio", &mdn_vio},
        {"MDP_poly", &mdp_poly}, {"MDP_ch", &mdp_ch}, {"MDP_mvpsd", &mdp_mvpsd}, {"MDP_dn", &mdp_dn},
        {"MDP_ncomp_nb", &mdp_ncomp_nb}, {"MDP_ncomp_b", &mdp_ncomp_b},
        {"MDP_ncomp_dn", &mdp_ncomp_dn}, {"MDP_pcomp_dn", &mdp_pcomp_dn}, {"MDP_pcomp_out", &mdp_pcomp_out},
        {"MDP_nw_out", &mdp_nw_out}, {"MDP_nc_out", &mdp_nc_out},
        {"MDP_comp_mvpsd", &mdp_comp_mvpsd}, {"MDP_pcomp_mvpsd", &mdp_pcomp_mvpsd},
        {"MDP_ncomp_in_dn", &mdp_ncomp_in_dn}, {"MDP_ncomp_gap", &mdp_ncomp_gap}, {"MDP_pcomp_gap", &mdp_pcomp_gap},
        {"MDP_vio", &mdp_vio},
        // SRAM 3.3V & 5.0V
        {"SRAM_NW_LV", &sram_nw_lv}, {"SRAM_PC_LV", &sram_pc_lv}, {"SRAM_NC_LV", &sram_nc_lv},
        {"SRAM_CO_LV", &sram_co_lv}, {"SRAM_CO_PL_LV", &sram_co_pl_lv}, {"SRAM_CO_CP_LV", &sram_co_cp_lv},
        {"SRAM_PL_LV", &sram_pl_lv}, {"SRAM_CP_LV", &sram_cp_lv}, {"SRAM_M1_LV", &sram_m1_lv},
        {"SRAM_NW_MV", &sram_nw_mv}, {"SRAM_PC_MV", &sram_pc_mv}, {"SRAM_NC_MV", &sram_nc_mv},
        {"SRAM_CO_MV", &sram_co_mv}, {"SRAM_CO_CP_MV", &sram_co_cp_mv},
        {"SRAM_PL_MV", &sram_pl_mv}, {"SRAM_PL_MV_int", &sram_pl_mv_int}, {"SRAM_CP_MV", &sram_cp_mv},
        {"SRAM_LPW_MV", &sram_lpw_mv}, {"SRAM_PC_DN_MV", &sram_pc_dn_mv}, {"SRAM_NC_DN_MV", &sram_nc_dn_mv},
        {"SRAM_PL5a_MV", &sram_pl5a_mv}, {"SRAM_PL5b_MV", &sram_pl5b_mv},
        // OTP_MK
        {"OTP_COMP", &comp_otp}, {"OTP_COMP_int", &comp_otp_int},
        {"OTP_Poly", &poly_otp}, {"OTP_Poly_int", &poly_otp_int},
        {"OTP_SAB", &sab_otp}, {"OTP_Tgate", &tgate_otp}, {"O_PL2_vio", &o_pl2_vio},
        {"OTP_Poly3a", &poly_otp_pl3a}, {"OTP_SAB_LV", &sab_otp_lv}, {"OTP_SAB_MV", &sab_otp_mv},
        {"OTP_SAB_outC", &sab_otp_out_c}, {"COMP_out_SAB", &comp_out_sab},
        {"OTP_SAB_outG", &sab_otp_out_g}, {"Tgate_out_SAB", &tgate_out_sab},
        {"OTP_Cont_C", &cont_otp_comp}, {"O_PL_ORT_vio", &o_pl_ort_vio},
        // YMTP_MK
        {"YMTP_NW_LV", &ymtp_nw_lv, NetKind::CONN_NW}, {"YMTP_NW_MV", &ymtp_nw_mv, NetKind::CONN_NW},
        {"YMTP_CP_LV", &ymtp_cp_lv}, {"YMTP_CP_MV", &ymtp_cp_mv}, {"YMTP_CP_MV_int", &ymtp_cp_mv_int},
        {"YMTP_CP_MV_noOTP", &ymtp_cp_mv_nootp},
        {"YMTP_PL_LV", &ymtp_pl_lv}, {"YMTP_PL_MV", &ymtp_pl_mv}, {"YMTP_PL_MV_int", &ymtp_pl_mv_int},
        {"YMTP_PL1_LV", &ymtp_pl1_lv},
        {"Y_PL2_LV_vio", &y_pl2_lv_vio}, {"Y_PL2_MV_vio", &y_pl2_mv_vio},
        {"YMTP_NC_LV", &ymtp_nc_lv}, {"YMTP_NC_MV", &ymtp_nc_mv},
        {"YMTP_PL5a_LV", &ymtp_pl5a_lv}, {"YMTP_PL5b_LV", &ymtp_pl5b_lv},
        {"YMTP_PL5a_MV", &ymtp_pl5a_mv}, {"YMTP_PL5b_MV", &ymtp_pl5b_mv},
    };

    // Parallel export of all 392 edge layers (coordinates are ALREADY in exact nm from read_and_flatten_gds!)
    std::atomic<uint32_t> populated{0};
    std::atomic<size_t> next_sp{0};
    std::atomic<bool> io_ok{true};
    auto write_worker = [&]() {
        while (true) {
            size_t idx = next_sp.fetch_add(1, std::memory_order_relaxed);
            if (idx >= specs.size()) break;
            const auto& sp = specs[idx];
            std::string ep = opt.out_dir + "/" + sp.name + "_edges.bin";
            std::string np = (sp.nkind != NetKind::NONE) ? (opt.out_dir + "/" + sp.name + "_nets.bin") : "";
            const Region& R = *sp.reg;
            if (!R.empty()) populated.fetch_add(1, std::memory_order_relaxed);

            std::vector<uint32_t> nets;
            const std::vector<uint32_t>* nets_ptr = nullptr;
            if (sp.nkind != NetKind::NONE && !R.empty()) {
                if (sp.nkind == NetKind::CONN_NW) {
                    nets = (&R == &nwell) ? conn_res.nwell_nets : conn::project_net_ids(R, nwell, conn_res.nwell_nets, 1);
                } else if (sp.nkind == NetKind::CONN_DN) {
                    nets = conn::project_net_ids(R, dnwell_n, conn_res.dnwell_n_nets, 1);
                } else if (sp.nkind == NetKind::CONN_LVP) {
                    nets = (&R == &lvpwell_dn) ? conn_res.lvp_dn_nets : conn::project_net_ids(R, lvpwell_dn, conn_res.lvp_dn_nets, 1);
                } else if (sp.nkind == NetKind::CONN_MVSD) {
                    nets = conn_res.mvsd_nets;
                } else if (sp.nkind == NetKind::CONN_MVPSD) {
                    nets = conn_res.mvpsd_nets;
                } else if (sp.nkind == NetKind::CONN_NAT) {
                    nets = conn::project_net_ids(R, natcomp_con, conn_res.nat_con_nets, 1);
                } else if (sp.nkind == NetKind::WELL_NW) {
                    nets = conn::project_net_ids(R, all_nwell, all_nw_ids, 1, sp.unr);
                } else if (sp.nkind == NetKind::WELL_LVP) {
                    nets = conn::project_net_ids(R, dnwell_p, lpw_dn_ids, 1, sp.unr);
                } else if (sp.nkind == NetKind::WELL_ZERO) {
                    nets.assign(R.polys.size(), 0u);
                }
                nets_ptr = &nets;
            }
            if (!poly::write_region_edges_bin(R, ep, die_nm, nets_ptr, np.empty() ? nullptr : &np)) {
                io_ok.store(false, std::memory_order_relaxed);
            }
        }
    };
    {
        int wthr = std::min<int>(nthr, 12);
        std::vector<std::thread> ths;
        for (int t = 0; t < wthr; ++t) ths.emplace_back(write_worker);
        for (auto& th : ths) th.join();
    }

    // Export all 8 via layers (parallel!)
    struct ViaSpec { const char* name; const Region* reg; };
    std::vector<ViaSpec> vspecs = {
        {"Contact", &contact}, {"Contact_noSR", &contact_nosram}, {"Contact_noSR_LV", &contact_nosr_lv},
        {"SRAM_CO_LV", &sram_co_lv},
        {"Via1", &via1}, {"Via2", &via2}, {"Via3", &via3}, {"Via4", &via4},
    };
    {
        std::atomic<size_t> nv{0};
        auto vw = [&]() {
            while (true) {
                size_t i = nv.fetch_add(1, std::memory_order_relaxed);
                if (i >= vspecs.size()) break;
                std::string vp = opt.out_dir + "/" + vspecs[i].name + "_vias.bin";
                if (!poly::write_region_vias_bin(*vspecs[i].reg, vp, die_nm)) {
                    io_ok.store(false, std::memory_order_relaxed);
                }
            }
        };
        std::vector<std::thread> ths;
        for (int t = 0; t < std::min<int>(nthr, (int)vspecs.size()); ++t) ths.emplace_back(vw);
        for (auto& th : ths) th.join();
    }

    st.write_ms = ms_from(t3);
    if (ant_fut.valid()) {
        auto [aok, an, al, ams] = ant_fut.get();
        st.ant_nodes = an;
        st.ant_links = al;
        st.antenna_ms = ams;
        if (!aok) {
            st.error = "Failed writing Antenna3D binary: " + opt.antenna3d_path;
            return st;
        }
        if (!opt.quiet) {
            printf("[IronGPU-Extract] Antenna3D IG3A0001 (overlapped!): %u islands, %u links -> %s in %.1f ms\n",
                   st.ant_nodes, st.ant_links, opt.antenna3d_path.c_str(), st.antenna_ms);
            fflush(stdout);
        }
    }
    st.total_ms = ms_from(t_total0);
    st.edge_layers_total = (uint32_t)specs.size();
    st.edge_layers_populated = populated.load();
    st.via_layers_total = (uint32_t)vspecs.size();
    if (!io_ok.load()) {
        st.ok = false;
        st.error = "I/O failure while writing extracted layer binaries into " + opt.out_dir;
        return st;
    }
    st.ok = true;

    if (!opt.quiet) {
        printf("[IronGPU-Extract] Done: %u edge layers (%u populated), %u via layers | "
               "flatten=%.2fs merge=%.2fs conn=%.2fs derive=%.2fs ant=%.2fs write=%.2fs | TOTAL=%.2fs!\n",
               st.edge_layers_total, st.edge_layers_populated, st.via_layers_total,
               st.flatten_ms / 1e3, st.raw_merge_ms / 1e3, st.conn_ms / 1e3,
               st.derive_ms / 1e3, st.antenna_ms / 1e3, st.write_ms / 1e3, st.total_ms / 1e3);
        fflush(stdout);
    }
    return st;
}

} // namespace gf180
} // namespace irongpu
