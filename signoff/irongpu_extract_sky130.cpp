// ============================================================================
// IronGPU-Extract-SKY130: Zero-KLayout Native C++17 SkyWater SKY130B Extractor
// ============================================================================
// Cold .gds -> all 27 SKY130B FEOL/Implant/BEOL/Via/RDL/ReRAM DRC & Density
// edge layers + 6 via layers + optional 13-stage IG3A0001 3D Antenna graph
// (poly -> licon -> li1 -> mcon -> met1 -> via1 -> met2 -> via2 -> met3 ->
//  via3 -> met4 -> via4 -> met5) in ~10 seconds with ZERO Python and ZERO KLayout!
//
// Usage:
//   irongpu_extract_sky130 <ironse04_top.gds> <out_dir>
//                          [--top CELL] [--antenna3d OUT.bin] [--threads N] [--quiet]
// ============================================================================
#include "irongpu_edge_ops.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace irongpu;
using poly::Region;

static const Region& empty_reg() {
    static const Region E = []() { Region r; r.is_merged = true; return r; }();
    return E;
}

static bool write_sky130_antenna_3d_bin(
    const Region& nom_gate, const Region& thick_gate, const Region& diode,
    const Region& poly_r, const Region& licon, const Region& li1, const Region& mcon,
    const Region& met1, const Region& via1, const Region& met2, const Region& via2,
    const Region& met3, const Region& via3, const Region& met4, const Region& via4,
    const Region& met5,
    const std::string& out_path, uint32_t* out_nodes, uint32_t* out_links, int nthr
) {
    std::remove(out_path.c_str());
    const double dbu = 0.001; // exact nm -> um
    const double dbu2 = dbu * dbu;
    int sub_t = std::max(1, nthr / 2);

    std::vector<conn::DiskAntennaNode> nodes;
    auto materialize = [&](const Region& r, uint32_t stage, uint32_t flags) -> uint32_t {
        uint32_t base = (uint32_t)nodes.size();
        if (r.empty()) return base;
        size_t n = r.polys.size();
        nodes.resize(base + n);
        if (n < 8192 || nthr == 1) {
            for (size_t i = 0; i < n; ++i) {
                const poly::Poly& p = r.polys[i];
                nodes[base + i] = {stage, flags, conn::poly_area_dbu2(p) * dbu2, conn::poly_perimeter_dbu(p) * dbu};
            }
        } else {
            int mt = std::min(nthr, 16);
            std::vector<std::thread> ths;
            for (int t = 0; t < mt; ++t) {
                ths.emplace_back([&, t]() {
                    size_t i0 = (n * (size_t)t) / (size_t)mt;
                    size_t i1 = (n * (size_t)(t + 1)) / (size_t)mt;
                    for (size_t i = i0; i < i1; ++i) {
                        const poly::Poly& p = r.polys[i];
                        nodes[base + i] = {stage, flags, conn::poly_area_dbu2(p) * dbu2, conn::poly_perimeter_dbu(p) * dbu};
                    }
                });
            }
            for (auto& th : ths) th.join();
        }
        return base;
    };

    // SKY130B stages: 0=Gate, 1=Diode, 2=poly, 3=licon, 4=li1, 5=mcon,
    //                 6=met1, 7=via1, 8=met2, 9=via2, 10=met3, 11=via3, 12=met4, 13=via4, 14=met5
    uint32_t b_ng = materialize(nom_gate,   0, 0);
    uint32_t b_tg = materialize(thick_gate, 0, 1);
    uint32_t b_di = materialize(diode,      1, 0);
    uint32_t b_pl = materialize(poly_r,     2, 0);
    uint32_t b_lc = materialize(licon,      3, 0);
    uint32_t b_li = materialize(li1,        4, 0);
    uint32_t b_mc = materialize(mcon,       5, 0);
    uint32_t b_m1 = materialize(met1,       6, 0);
    uint32_t b_v1 = materialize(via1,       7, 0);
    uint32_t b_m2 = materialize(met2,       8, 0);
    uint32_t b_v2 = materialize(via2,       9, 0);
    uint32_t b_m3 = materialize(met3,      10, 0);
    uint32_t b_v3 = materialize(via3,      11, 0);
    uint32_t b_m4 = materialize(met4,      12, 0);
    uint32_t b_v4 = materialize(via4,      13, 0);
    uint32_t b_m5 = materialize(met5,      14, 0);

    std::vector<conn::Link3D> lk[7];
    auto run_task = [&](int idx, auto fn) {
        return std::async(std::launch::async, [&, idx, fn]() { fn(lk[idx]); });
    };

    // Task 0: poly <-> gates, licon <-> (poly, diode)
    auto f0 = run_task(0, [&](std::vector<conn::Link3D>& out) {
        if (!poly_r.empty()) {
            conn::SpatialRegionIndex idx_pl;
            idx_pl.build({{&poly_r, b_pl}}, sub_t);
            if (!nom_gate.empty())   conn::link_query_to_index_edges(nom_gate,   b_ng, idx_pl, false, 2, out, sub_t);
            if (!thick_gate.empty()) conn::link_query_to_index_edges(thick_gate, b_tg, idx_pl, false, 2, out, sub_t);
            if (!licon.empty())      conn::link_query_to_index_edges(licon,      b_lc, idx_pl, false, 3, out, sub_t);
        }
        if (!diode.empty() && !licon.empty()) {
            conn::SpatialRegionIndex idx_di;
            idx_di.build({{&diode, b_di}}, sub_t);
            conn::link_query_to_index_edges(licon, b_lc, idx_di, false, 3, out, sub_t);
        }
    });
    // Task 1: li1 <-> (licon, mcon)
    auto f1 = run_task(1, [&](std::vector<conn::Link3D>& out) {
        if (!li1.empty()) {
            conn::SpatialRegionIndex idx_li;
            idx_li.build({{&li1, b_li}}, sub_t);
            if (!licon.empty()) conn::link_query_to_index_edges(licon, b_lc, idx_li, false, 4, out, sub_t);
            if (!mcon.empty())  conn::link_query_to_index_edges(mcon,  b_mc, idx_li, false, 5, out, sub_t);
        }
    });
    // Task 2: met1 <-> (mcon, via1)
    auto f2 = run_task(2, [&](std::vector<conn::Link3D>& out) {
        if (!met1.empty()) {
            conn::SpatialRegionIndex idx_m1;
            idx_m1.build({{&met1, b_m1}}, sub_t);
            if (!mcon.empty()) conn::link_query_to_index_edges(mcon, b_mc, idx_m1, false, 6, out, sub_t);
            if (!via1.empty()) conn::link_query_to_index_edges(via1, b_v1, idx_m1, false, 7, out, sub_t);
        }
    });
    // Task 3: met2 <-> (via1, via2)
    auto f3 = run_task(3, [&](std::vector<conn::Link3D>& out) {
        if (!met2.empty()) {
            conn::SpatialRegionIndex idx_m2;
            idx_m2.build({{&met2, b_m2}}, sub_t);
            if (!via1.empty()) conn::link_query_to_index_edges(via1, b_v1, idx_m2, false, 8, out, sub_t);
            if (!via2.empty()) conn::link_query_to_index_edges(via2, b_v2, idx_m2, false, 9, out, sub_t);
        }
    });
    // Task 4: met3 <-> (via2, via3)
    auto f4 = run_task(4, [&](std::vector<conn::Link3D>& out) {
        if (!met3.empty()) {
            conn::SpatialRegionIndex idx_m3;
            idx_m3.build({{&met3, b_m3}}, sub_t);
            if (!via2.empty()) conn::link_query_to_index_edges(via2, b_v2, idx_m3, false, 10, out, sub_t);
            if (!via3.empty()) conn::link_query_to_index_edges(via3, b_v3, idx_m3, false, 11, out, sub_t);
        }
    });
    // Task 5: met4 <-> (via3, via4)
    auto f5 = run_task(5, [&](std::vector<conn::Link3D>& out) {
        if (!met4.empty()) {
            conn::SpatialRegionIndex idx_m4;
            idx_m4.build({{&met4, b_m4}}, sub_t);
            if (!via3.empty()) conn::link_query_to_index_edges(via3, b_v3, idx_m4, false, 12, out, sub_t);
            if (!via4.empty()) conn::link_query_to_index_edges(via4, b_v4, idx_m4, false, 13, out, sub_t);
        }
    });
    // Task 6: met5 <-> via4
    auto f6 = run_task(6, [&](std::vector<conn::Link3D>& out) {
        if (!met5.empty() && !via4.empty()) {
            conn::SpatialRegionIndex idx_m5;
            idx_m5.build({{&met5, b_m5}}, sub_t);
            conn::link_query_to_index_edges(via4, b_v4, idx_m5, false, 14, out, sub_t);
        }
    });
    f0.get(); f1.get(); f2.get(); f3.get(); f4.get(); f5.get(); f6.get();

    size_t tot_links = 0;
    for (int i = 0; i < 7; ++i) tot_links += lk[i].size();
    std::vector<conn::Link3D> links;
    links.reserve(tot_links);
    for (int i = 0; i < 7; ++i) links.insert(links.end(), lk[i].begin(), lk[i].end());

    FILE* f = fopen(out_path.c_str(), "wb");
    if (!f) return false;
    const char magic[8] = {'I','G','3','A','0','0','0','1'};
    uint32_t nn = (uint32_t)nodes.size();
    uint32_t nl = (uint32_t)links.size();
    uint32_t mode = 130u; // SkyWater SKY130B 13-stage mode!
    bool ok = (fwrite(magic, 1, 8, f) == 8) &&
              (fwrite(&nn, 4, 1, f) == 1) &&
              (fwrite(&nl, 4, 1, f) == 1) &&
              (fwrite(&mode, 4, 1, f) == 1) &&
              (nn == 0 || fwrite(nodes.data(), sizeof(conn::DiskAntennaNode), nn, f) == nn) &&
              (nl == 0 || fwrite(links.data(), sizeof(conn::Link3D), nl, f) == nl);
    fclose(f);
    if (out_nodes) *out_nodes = nn;
    if (out_links) *out_links = nl;
    return ok;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.gds> <out_dir> [--top CELL] [--antenna3d OUT.bin] [--threads N] [--quiet]\n", argv[0]);
        return 1;
    }
    std::string gds_path = argv[1];
    std::string out_dir  = argv[2];
    std::string top_cell;
    std::string antenna3d_path;
    int nthr = (int)std::max(1u, std::thread::hardware_concurrency());
    bool quiet = false;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--top" && i + 1 < argc) top_cell = argv[++i];
        else if (a == "--antenna3d" && i + 1 < argc) antenna3d_path = argv[++i];
        else if (a == "--threads" && i + 1 < argc) nthr = std::atoi(argv[++i]);
        else if (a == "--quiet" || a == "-q") quiet = true;
    }

    auto t_tot = std::chrono::steady_clock::now();
    auto ms_from = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    std::filesystem::create_directories(out_dir);

    // Official SkyWater SKY130B GDSII layer/datatype map
    static const std::pair<int, int> RAW_SPECS[] = {
        {64, 18},  // dnwell
        {64, 20},  // nwell
        {65, 20},  // diff
        {65, 44},  // tap
        {66, 20},  // poly
        {66, 44},  // licon
        {67, 20},  // li1
        {67, 44},  // mcon
        {68, 20},  // met1
        {68, 44},  // via1
        {69, 20},  // met2
        {69, 44},  // via2
        {70, 20},  // met3
        {70, 44},  // via3
        {71, 20},  // met4
        {71, 44},  // via4
        {72, 20},  // met5
        {74, 20},  // rdl (prohibited)
        {75, 20},  // hvi (5V thick-oxide marker)
        {78, 44},  // hvtp
        {93, 44},  // nsdm
        {94, 20},  // psdm
        {95, 20},  // npc
        {201, 20}, // HfOx ReRAM cell
        {235, 4},  // prBoundary
    };
    std::unordered_set<uint32_t> keep;
    for (auto& sp : RAW_SPECS) keep.insert(gds::layer_key(sp.first, sp.second));

    auto t0 = std::chrono::steady_clock::now();
    gds::FlattenedGDS flat = gds::read_and_flatten_gds(gds_path, top_cell, keep, nthr);
    if (!flat.ok) { fprintf(stderr, "[ERROR] Flatten failed: %s\n", flat.error.c_str()); return 1; }
    double flat_ms = ms_from(t0);
    gds::Box32 die_nm = flat.die_bbox.valid() ? flat.die_bbox : gds::Box32{0, 0, 0, 0};
    if (!quiet) {
        printf("[IronGPU-Extract-SKY130] %s | die=(%.1f x %.1f um) | flatten=%.1f ms\n",
               gds_path.c_str(), (die_nm.x1 - die_nm.x0) / 1000.0, (die_nm.y1 - die_nm.y0) / 1000.0, flat_ms);
        fflush(stdout);
    }

    // Parallel merge across all populated raw layers
    auto t1 = std::chrono::steady_clock::now();
    std::vector<std::pair<size_t, uint32_t>> work;
    for (const auto& kv : flat.layers) {
        size_t sz = kv.second.boxes.size() + kv.second.polys.size();
        if (sz > 0) work.push_back({sz, kv.first});
    }
    std::sort(work.begin(), work.end(), [](auto& a, auto& b) { return a.first > b.first; });
    std::vector<Region> merged(work.size());
    {
        int conc = std::min<int>(4, std::max<int>(1, (int)work.size()));
        int sub_thr = std::max(1, nthr / conc);
        std::atomic<size_t> next_l{0};
        auto worker = [&]() {
            while (true) {
                size_t i = next_l.fetch_add(1, std::memory_order_relaxed);
                if (i >= work.size()) break;
                auto& raw = flat.layers.at(work[i].second);
                Region r = Region::from_raw(raw);
                raw.boxes.clear(); raw.boxes.shrink_to_fit();
                raw.polys.clear(); raw.polys.shrink_to_fit();
                merged[i] = poly::merge_region(r, sub_thr);
            }
        };
        std::vector<std::thread> ths;
        for (int c = 0; c < conc; ++c) ths.emplace_back(worker);
        for (auto& th : ths) th.join();
    }
    std::unordered_map<uint32_t, Region> raw_m;
    for (size_t i = 0; i < work.size(); ++i) raw_m.emplace(work[i].second, std::move(merged[i]));
    flat.layers.clear();
    double merge_ms = ms_from(t1);

    auto L = [&](int l, int d) -> const Region& {
        auto it = raw_m.find(gds::layer_key(l, d));
        return (it == raw_m.end()) ? empty_reg() : it->second;
    };

    const Region& dnwell = L(64, 18);
    const Region& nwell  = L(64, 20);
    const Region& diff   = L(65, 20);
    const Region& tap    = L(65, 44);
    const Region& poly_r = L(66, 20);
    const Region& licon  = L(66, 44);
    const Region& li1    = L(67, 20);
    const Region& mcon   = L(67, 44);
    const Region& met1   = L(68, 20);
    const Region& via1   = L(68, 44);
    const Region& met2   = L(69, 20);
    const Region& via2   = L(69, 44);
    const Region& met3   = L(70, 20);
    const Region& via3   = L(70, 44);
    const Region& met4   = L(71, 20);
    const Region& via4   = L(71, 44);
    const Region& met5   = L(72, 20);
    const Region& rdl    = L(74, 20);
    const Region& hvi    = L(75, 20);
    const Region& hvtp   = L(78, 44);
    const Region& nsdm   = L(93, 44);
    const Region& psdm   = L(94, 20);
    const Region& npc    = L(95, 20);
    const Region& reram  = L(201, 20);

    // Launch 13-stage SKY130B 3D Antenna graph builder IN PARALLEL with derived layers + edge/via export!
    std::future<std::tuple<bool, uint32_t, uint32_t, double>> ant_fut;
    if (!antenna3d_path.empty()) {
        int ant_thr = std::max(4, nthr / 2);
        ant_fut = std::async(std::launch::async, [&, ant_thr]() {
            auto ta = std::chrono::steady_clock::now();
            Region gate       = poly::op_and(poly_r, diff, ant_thr);
            Region nom_gate   = hvi.empty() ? gate : poly::op_sub(gate, hvi, ant_thr);
            Region thick_gate = hvi.empty() ? empty_reg() : poly::op_and(gate, hvi, ant_thr);
            Region diode      = poly::op_sub(diff, poly_r, ant_thr);
            uint32_t an = 0, al = 0;
            bool aok = write_sky130_antenna_3d_bin(
                nom_gate, thick_gate, diode, poly_r, licon, li1, mcon,
                met1, via1, met2, via2, met3, via3, met4, via4, met5,
                antenna3d_path, &an, &al, ant_thr);
            return std::make_tuple(aok, an, al, ms_from(ta));
        });
    }

    // Derived contextual layers (runs concurrently with Antenna3D!)
    auto t2 = std::chrono::steady_clock::now();
    Region difftap    = poly::op_or(diff, tap, nthr);
    Region licon_diff = conn::fast_spatial_filter(licon, diff, poly::RelOp::INTERACTING, 1, INT32_MAX, nthr);
    Region licon_poly = conn::fast_spatial_filter(licon, poly_r, poly::RelOp::INTERACTING, 1, INT32_MAX, nthr);
    double drv_ms = ms_from(t2);

    // Parallel export of all 27 edge layers & 6 via layers
    auto t3 = std::chrono::steady_clock::now();
    struct Spec { const char* name; const Region* reg; };
    std::vector<Spec> especs = {
        {"dnwell", &dnwell}, {"nwell", &nwell}, {"diff", &diff}, {"tap", &tap}, {"difftap", &difftap},
        {"poly", &poly_r}, {"npc", &npc}, {"nsdm", &nsdm}, {"psdm", &psdm}, {"hvtp", &hvtp}, {"hvi", &hvi},
        {"licon", &licon}, {"licon_diff", &licon_diff}, {"licon_poly", &licon_poly},
        {"li1", &li1}, {"mcon", &mcon}, {"met1", &met1}, {"via1", &via1},
        {"met2", &met2}, {"via2", &via2}, {"met3", &met3}, {"via3", &via3},
        {"met4", &met4}, {"via4", &via4}, {"met5", &met5}, {"rdl", &rdl}, {"reram", &reram},
    };
    std::vector<Spec> vspecs = {
        {"licon", &licon}, {"mcon", &mcon}, {"via1", &via1},
        {"via2", &via2}, {"via3", &via3}, {"via4", &via4},
    };
    std::atomic<bool> ok{true};
    {
        std::atomic<size_t> ni{0};
        auto ew = [&]() {
            while (true) {
                size_t i = ni.fetch_add(1, std::memory_order_relaxed);
                if (i >= especs.size()) break;
                std::string ep = out_dir + "/" + especs[i].name + "_edges.bin";
                if (!poly::write_region_edges_bin(*especs[i].reg, ep, die_nm, nullptr, nullptr)) ok.store(false);
            }
        };
        std::vector<std::thread> ths;
        for (int t = 0; t < std::min<int>(nthr, 12); ++t) ths.emplace_back(ew);
        for (auto& th : ths) th.join();
    }
    {
        std::atomic<size_t> ni{0};
        auto vw = [&]() {
            while (true) {
                size_t i = ni.fetch_add(1, std::memory_order_relaxed);
                if (i >= vspecs.size()) break;
                std::string vp = out_dir + "/" + vspecs[i].name + "_vias.bin";
                if (!poly::write_region_vias_bin(*vspecs[i].reg, vp, die_nm)) ok.store(false);
            }
        };
        std::vector<std::thread> ths;
        for (int t = 0; t < std::min<int>(nthr, (int)vspecs.size()); ++t) ths.emplace_back(vw);
        for (auto& th : ths) th.join();
    }
    double wr_ms = ms_from(t3);

    if (!antenna3d_path.empty()) {
        auto [aok, an, al, ams] = ant_fut.get();
        if (!aok) { fprintf(stderr, "[ERROR] Failed writing SKY130B Antenna3D: %s\n", antenna3d_path.c_str()); return 1; }
        if (!quiet) {
            printf("[IronGPU-Extract-SKY130] Antenna3D IG3A0001 (mode=130): %u islands, %u links -> %s in %.1f ms\n",
                   an, al, antenna3d_path.c_str(), ams);
        }
    }
    if (!quiet) {
        printf("[IronGPU-Extract-SKY130] DONE in %.1f ms (flat=%.0f, merge=%.0f, drv=%.0f, write=%.0f, gpu_bool=%s) | %zu edge + %zu via layers\n",
               ms_from(t_tot), flat_ms, merge_ms, drv_ms, wr_ms,
               irongpu::poly_gpu::gpu_poly_available() ? "ON" : "CPU",
               especs.size(), vspecs.size());
    }
    if (std::getenv("IRONGPU_PROFILE")) irongpu::poly_gpu::gpu_poly_print_stats();
    return ok.load() ? 0 : 1;
}
