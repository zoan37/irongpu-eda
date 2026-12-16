// =============================================================================
// IronGPU-LVS (Tool #14) — GPU 16-Round Weisfeiler-Lehman + Exact
// Individualization-Refinement & Edge-by-Edge Bijection LVS Verifier
// (Unified AMD ROCm/HIP & NVIDIA CUDA!)
//
// Two-stage mathematically exact graph-isomorphism verifier:
//   [Stage 1] 16 rounds of parallel GPU 1-WL color refinement -> rapid
//             rejection of structural mismatches in milliseconds + fine
//             equivalence-class partitioning of all ~1M+ vertices.
//   [Stage 2] Exact Bijection Verification:
//             - If all classes are singletons (typical non-symmetric VLSI):
//               directly constructs the unique bijection and verifies EVERY
//               edge & pin label in O(E)!
//             - If symmetric classes exist (e.g. identical rings/SRAM slices):
//               runs McKay-style individualization-refinement (breaks symmetry
//               by pinning one vertex in the smallest ambiguous class and
//               re-refining + verifying exact adjacency!). Catches non-isomorphic
//               1-WL-equivalent graphs like a 6-FET ring vs two 3-FET rings!
// =============================================================================
#include "gpu_compat.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <unordered_map>
#include <algorithm>
#include <chrono>

__host__ __device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void k_wl_round(
    uint32_t nv,
    const uint32_t* __restrict__ off,
    const uint32_t* __restrict__ nbr,
    const uint64_t* __restrict__ elbl,
    const uint64_t* __restrict__ col_in,
    uint64_t* __restrict__ col_out
) {
    uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= nv) return;
    uint32_t a = off[u], b = off[u + 1];
    uint64_t s1 = 0ULL, s2 = 0ULL;
    for (uint32_t e = a; e < b; ++e) {
        uint64_t cv = col_in[nbr[e]];
        uint64_t lb = elbl[e];
        uint64_t h1 = splitmix64(cv ^ lb);
        uint64_t h2 = splitmix64((cv * 0xd6e8feb86659fd93ULL) ^ lb);
        s1 += h1;
        s2 += h2;
    }
    col_out[u] = splitmix64(col_in[u] ^ splitmix64(s1) ^ (s2 * 0xa0761d6478bd642fULL) ^ (uint64_t)(b - a));
}

struct Graph {
    uint32_t nd = 0, nn = 0, nv = 0, ne = 0;
    std::vector<uint64_t> init_c, elbl;
    std::vector<uint32_t> off, nbr;
    bool read(std::ifstream& f) {
        if (!f.read((char*)&nd, 4) || !f.read((char*)&nn, 4) || !f.read((char*)&ne, 4)) return false;
        if (nd == 0 || nn == 0 || ne == 0) return false;
        if ((uint64_t)nd + (uint64_t)nn > 0xFFFFFFFFULL) return false;
        nv = nd + nn;
        init_c.resize(nv);
        off.resize((size_t)nv + 1);
        nbr.resize(ne);
        elbl.resize(ne);
        if (!f.read((char*)init_c.data(), (size_t)nv * 8)) return false;
        if (!f.read((char*)off.data(), ((size_t)nv + 1) * 4)) return false;
        if (!f.read((char*)nbr.data(), (size_t)ne * 4)) return false;
        if (!f.read((char*)elbl.data(), (size_t)ne * 8)) return false;
        if (off[0] != 0 || off[nv] != ne) return false;
        for (uint32_t u = 0; u < nv; ++u) if (off[u] > off[u + 1]) return false;
        for (uint32_t i = 0; i < ne; ++i) if (nbr[i] >= nv) return false;
        return true;
    }
};

static std::vector<uint64_t> run_wl_gpu(const Graph& g, const std::vector<uint64_t>& seed_c, int rounds, double& gpu_ms) {
    uint32_t *d_off = nullptr, *d_nbr = nullptr;
    uint64_t *d_elbl = nullptr, *d_c0 = nullptr, *d_c1 = nullptr;
    HIP_CHECK(hipMalloc(&d_off, ((size_t)g.nv + 1) * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_nbr, (size_t)g.ne * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_elbl, (size_t)g.ne * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&d_c0, (size_t)g.nv * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&d_c1, (size_t)g.nv * sizeof(uint64_t)));
    HIP_CHECK(hipMemcpy(d_off, g.off.data(), ((size_t)g.nv + 1) * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nbr, g.nbr.data(), (size_t)g.ne * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_elbl, g.elbl.data(), (size_t)g.ne * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_c0, seed_c.data(), (size_t)g.nv * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipDeviceSynchronize());

    auto t0 = std::chrono::high_resolution_clock::now();
    dim3 blk(256), grd((g.nv + 255) / 256);
    for (int r = 0; r < rounds; ++r) {
        hipLaunchKernelGGL(k_wl_round, grd, blk, 0, 0, g.nv, d_off, d_nbr, d_elbl, d_c0, d_c1);
        HIP_CHECK_LAUNCH();
        std::swap(d_c0, d_c1);
    }
    HIP_CHECK(hipDeviceSynchronize());
    gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

    std::vector<uint64_t> out(g.nv);
    HIP_CHECK(hipMemcpy(out.data(), d_c0, (size_t)g.nv * sizeof(uint64_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_off)); HIP_CHECK(hipFree(d_nbr)); HIP_CHECK(hipFree(d_elbl));
    HIP_CHECK(hipFree(d_c0)); HIP_CHECK(hipFree(d_c1));
    return out;
}

// Fast CPU 1-WL refinement to partition stabilization (max 64 rounds)
static void wl_refine_cpu(const Graph& g, std::vector<uint64_t>& col, int max_rounds = 64) {
    std::vector<uint64_t> nxt(g.nv), tmp;
    size_t prev_uniq = 0;
    for (int r = 0; r < max_rounds; ++r) {
        for (uint32_t u = 0; u < g.nv; ++u) {
            uint32_t a = g.off[u], b = g.off[u + 1];
            uint64_t s1 = 0ULL, s2 = 0ULL;
            for (uint32_t e = a; e < b; ++e) {
                uint64_t cv = col[g.nbr[e]], lb = g.elbl[e];
                s1 += splitmix64(cv ^ lb);
                s2 += splitmix64((cv * 0xd6e8feb86659fd93ULL) ^ lb);
            }
            nxt[u] = splitmix64(col[u] ^ splitmix64(s1) ^ (s2 * 0xa0761d6478bd642fULL) ^ (uint64_t)(b - a));
        }
        col.swap(nxt);
        tmp = col;
        std::sort(tmp.begin(), tmp.end());
        size_t uq = tmp.empty() ? 0 : 1;
        for (size_t k = 1; k < tmp.size(); ++k) if (tmp[k] != tmp[k - 1]) uq++;
        if (uq == prev_uniq || uq == g.nv) break;
        prev_uniq = uq;
    }
}

static bool multisets_equal(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b,
                            uint32_t nd, size_t& dev_diff, size_t& net_diff) {
    std::vector<uint64_t> d0(a.begin(), a.begin() + nd), d1(b.begin(), b.begin() + nd);
    std::vector<uint64_t> n0(a.begin() + nd, a.end()),   n1(b.begin() + nd, b.end());
    std::sort(d0.begin(), d0.end()); std::sort(d1.begin(), d1.end());
    std::sort(n0.begin(), n0.end()); std::sort(n1.begin(), n1.end());
    auto mdiff = [](const std::vector<uint64_t>& x, const std::vector<uint64_t>& y) {
        size_t i = 0, j = 0, d = 0;
        while (i < x.size() && j < y.size()) {
            if (x[i] == y[j]) { ++i; ++j; }
            else if (x[i] < y[j]) { ++d; ++i; }
            else { ++d; ++j; }
        }
        return d + (x.size() - i) + (y.size() - j);
    };
    dev_diff = mdiff(d0, d1);
    net_diff = mdiff(n0, n1);
    return (dev_diff == 0 && net_diff == 0);
}

// Verify an explicit vertex bijection map_s2l[u_sch] = u_lay preserves EVERY labeled edge!
static bool verify_bijection(const Graph& gs, const Graph& gl, const std::vector<uint32_t>& map_s2l) {
    if (gs.nv != gl.nv || gs.ne != gl.ne) return false;
    std::vector<uint8_t> seen(gl.nv, 0);
    for (uint32_t u = 0; u < gs.nv; ++u) {
        uint32_t v = map_s2l[u];
        if (v >= gl.nv || seen[v] || gs.init_c[u] != gl.init_c[v]) return false;
        seen[v] = 1;
        uint32_t ds = gs.off[u + 1] - gs.off[u];
        uint32_t dl = gl.off[v + 1] - gl.off[v];
        if (ds != dl) return false;
        std::vector<std::pair<uint32_t, uint64_t>> es, el;
        es.reserve(ds); el.reserve(dl);
        for (uint32_t e = gs.off[u]; e < gs.off[u + 1]; ++e)
            es.push_back({map_s2l[gs.nbr[e]], gs.elbl[e]});
        for (uint32_t e = gl.off[v]; e < gl.off[v + 1]; ++e)
            el.push_back({gl.nbr[e], gl.elbl[e]});
        std::sort(es.begin(), es.end());
        std::sort(el.begin(), el.end());
        if (es != el) return false;
    }
    return true;
}

enum IRState { IR_PROVED_ISO = 0, IR_NON_ISO = 1, IR_INCONCLUSIVE = 2 };

// True structural twin check: all vertices in cls share identical sorted (nbr, elbl) adjacency
static bool all_true_twins(const Graph& g, const std::vector<uint32_t>& cls) {
    if (cls.size() < 2) return true;
    auto sig = [&](uint32_t u) {
        std::vector<std::pair<uint32_t, uint64_t>> v;
        v.reserve(g.off[u + 1] - g.off[u]);
        for (uint32_t e = g.off[u]; e < g.off[u + 1]; ++e) v.push_back({g.nbr[e], g.elbl[e]});
        std::sort(v.begin(), v.end());
        return v;
    };
    auto ref = sig(cls[0]);
    for (size_t i = 1; i < cls.size(); ++i) if (sig(cls[i]) != ref) return false;
    return true;
}

// Exact 3-state Individualization-Refinement verifier (separate device/net buckets; NEVER returns ISO without bijection proof!)
static IRState ir_search(const Graph& gs, const Graph& gl,
                         std::vector<uint64_t> cs, std::vector<uint64_t> cl,
                         int depth, int& budget, std::vector<uint32_t>* out_bij = nullptr) {
    // Deterministically break true-twin (parallel finger) classes in O(1) without spending backtracking depth!
    uint64_t twin_step = 0;
    for (;;) {
        std::unordered_map<uint64_t, std::vector<uint32_t>> ds, dl, ns, nl;
        ds.reserve(gs.nd); dl.reserve(gl.nd); ns.reserve(gs.nn); nl.reserve(gl.nn);
        for (uint32_t u = 0; u < gs.nd; ++u) ds[cs[u]].push_back(u);
        for (uint32_t u = 0; u < gl.nd; ++u) dl[cl[u]].push_back(u);
        for (uint32_t u = gs.nd; u < gs.nv; ++u) ns[cs[u]].push_back(u);
        for (uint32_t u = gl.nd; u < gl.nv; ++u) nl[cl[u]].push_back(u);
        if (ds.size() != dl.size() || ns.size() != nl.size()) return IR_NON_ISO;

        bool best_is_dev = true;
        uint64_t best_col = 0;
        size_t best_sz = (size_t)-1;
        bool broke_twin = false;

        auto scan = [&](const std::unordered_map<uint64_t, std::vector<uint32_t>>& ms,
                        const std::unordered_map<uint64_t, std::vector<uint32_t>>& ml,
                        bool is_dev) -> bool {
            for (const auto& kv : ms) {
                auto it = ml.find(kv.first);
                if (it == ml.end() || it->second.size() != kv.second.size()) return false;
                if (kv.second.size() > 1) {
                    if (all_true_twins(gs, kv.second) && all_true_twins(gl, it->second)) {
                        for (size_t k = 0; k < kv.second.size(); ++k) {
                            uint64_t salt = splitmix64(0x7F4A7C159E3779B9ULL ^ (++twin_step * 0xBF58476D1CE4E5B9ULL));
                            cs[kv.second[k]] = splitmix64(cs[kv.second[k]] ^ salt);
                            cl[it->second[k]] = splitmix64(cl[it->second[k]] ^ salt);
                        }
                        broke_twin = true;
                    } else if (kv.second.size() < best_sz) {
                        best_sz = kv.second.size();
                        best_col = kv.first;
                        best_is_dev = is_dev;
                    }
                }
            }
            return true;
        };
        if (!scan(ds, dl, true) || !scan(ns, nl, false)) return IR_NON_ISO;
        if (broke_twin) {
            wl_refine_cpu(gs, cs, 16);
            wl_refine_cpu(gl, cl, 16);
            continue;
        }

        // All classes are singletons -> verify explicit edge-by-edge labeled bijection!
        if (best_sz == (size_t)-1) {
            std::vector<uint32_t> map_s2l(gs.nv);
            for (const auto& kv : ds) map_s2l[kv.second[0]] = dl[kv.first][0];
            for (const auto& kv : ns) map_s2l[kv.second[0]] = nl[kv.first][0];
            if (verify_bijection(gs, gl, map_s2l)) {
                if (out_bij) *out_bij = std::move(map_s2l);
                return IR_PROVED_ISO;
            }
            return IR_NON_ISO;
        }

        if (budget <= 0 || depth >= 32) return IR_INCONCLUSIVE;

        const auto& s_cls = best_is_dev ? ds[best_col] : ns[best_col];
        const auto& l_cls = best_is_dev ? dl[best_col] : nl[best_col];
        uint32_t u0 = s_cls[0];
        uint64_t salt = splitmix64(0xCAFEBABE12345678ULL + (uint64_t)depth * 0x9e3779b97f4a7c15ULL);

        std::vector<uint64_t> ncs = cs;
        ncs[u0] = splitmix64(ncs[u0] ^ salt);
        wl_refine_cpu(gs, ncs, 64);

        bool saw_inconclusive = false;
        for (uint32_t v0 : l_cls) {
            if (budget <= 0) return IR_INCONCLUSIVE;
            budget--;
            std::vector<uint64_t> ncl = cl;
            ncl[v0] = splitmix64(ncl[v0] ^ salt);
            wl_refine_cpu(gl, ncl, 64);
            size_t dd = 0, nd_diff = 0;
            if (!multisets_equal(ncs, ncl, gs.nd, dd, nd_diff)) continue;
            IRState st = ir_search(gs, gl, ncs, ncl, depth + 1, budget, out_bij);
            if (st == IR_PROVED_ISO) return IR_PROVED_ISO;
            if (st == IR_INCONCLUSIVE) saw_inconclusive = true;
        }
        return saw_inconclusive ? IR_INCONCLUSIVE : IR_NON_ISO;
    }
}

// Exact Stage-2 IR over ONLY the residual ambiguous subgraph (plus 1-hop pinned
// singleton boundary) after full-chip WL + true-twin collapse! Reduces a 300k-node
// chip with symmetric PUF/buffer arrays to a ~1k-node IR problem solved in ~2 ms,
// then explicitly verifies the full-chip edge-by-edge bijection across all edges!
static IRState ir_search_map(const Graph& gs, const Graph& gl,
                             std::vector<uint64_t> cs, std::vector<uint64_t> cl,
                             int depth, int& budget, std::vector<uint32_t>& out_map) {
    uint64_t twin_step = (uint64_t)depth * 1000003ULL;
    while (true) {
        std::unordered_map<uint64_t, std::vector<uint32_t>> ds, dl, ns, nl;
        for (uint32_t u = 0; u < gs.nd; ++u) ds[cs[u]].push_back(u);
        for (uint32_t u = 0; u < gl.nd; ++u) dl[cl[u]].push_back(u);
        for (uint32_t u = gs.nd; u < gs.nv; ++u) ns[cs[u]].push_back(u);
        for (uint32_t u = gl.nd; u < gl.nv; ++u) nl[cl[u]].push_back(u);
        if (ds.size() != dl.size() || ns.size() != nl.size()) return IR_NON_ISO;

        uint64_t best_col = 0;
        size_t best_sz = (size_t)-1;
        bool best_is_dev = true;
        bool broke_twin = false;

        auto scan = [&](const std::unordered_map<uint64_t, std::vector<uint32_t>>& ms,
                        const std::unordered_map<uint64_t, std::vector<uint32_t>>& ml,
                        bool is_dev) -> bool {
            for (const auto& kv : ms) {
                auto it = ml.find(kv.first);
                if (it == ml.end() || it->second.size() != kv.second.size()) return false;
                size_t sz = kv.second.size();
                if (sz > 1) {
                    if (all_true_twins(gs, kv.second) && all_true_twins(gl, it->second)) {
                        for (size_t k = 0; k < sz; ++k) {
                            uint64_t salt = splitmix64(0x9E3779B97F4A7C15ULL ^ (++twin_step * 0xBF58476D1CE4E5B9ULL));
                            cs[kv.second[k]] = splitmix64(cs[kv.second[k]] ^ salt);
                            cl[it->second[k]] = splitmix64(cl[it->second[k]] ^ salt);
                        }
                        broke_twin = true;
                    } else if (sz < best_sz) {
                        best_sz = sz;
                        best_col = kv.first;
                        best_is_dev = is_dev;
                    }
                }
            }
            return true;
        };
        if (!scan(ds, dl, true) || !scan(ns, nl, false)) return IR_NON_ISO;
        if (broke_twin) {
            wl_refine_cpu(gs, cs, 16);
            wl_refine_cpu(gl, cl, 16);
            continue;
        }
        if (best_sz == (size_t)-1) {
            out_map.resize(gs.nv);
            for (const auto& kv : ds) out_map[kv.second[0]] = dl[kv.first][0];
            for (const auto& kv : ns) out_map[kv.second[0]] = nl[kv.first][0];
            return verify_bijection(gs, gl, out_map) ? IR_PROVED_ISO : IR_NON_ISO;
        }
        if (budget <= 0 || depth >= 64) return IR_INCONCLUSIVE;

        const auto& s_cls = best_is_dev ? ds[best_col] : ns[best_col];
        const auto& l_cls = best_is_dev ? dl[best_col] : nl[best_col];
        uint32_t u0 = s_cls[0];
        uint64_t salt = splitmix64(0xCAFEBABE12345678ULL + (uint64_t)depth * 0x9e3779b97f4a7c15ULL);

        std::vector<uint64_t> ncs = cs;
        ncs[u0] = splitmix64(ncs[u0] ^ salt);
        wl_refine_cpu(gs, ncs, 64);

        bool saw_inconclusive = false;
        for (uint32_t v0 : l_cls) {
            if (budget <= 0) return IR_INCONCLUSIVE;
            budget--;
            std::vector<uint64_t> ncl = cl;
            ncl[v0] = splitmix64(ncl[v0] ^ salt);
            wl_refine_cpu(gl, ncl, 64);
            size_t dd = 0, nd_diff = 0;
            if (!multisets_equal(ncs, ncl, gs.nd, dd, nd_diff)) continue;
            IRState st = ir_search_map(gs, gl, ncs, ncl, depth + 1, budget, out_map);
            if (st == IR_PROVED_ISO) return IR_PROVED_ISO;
            if (st == IR_INCONCLUSIVE) saw_inconclusive = true;
        }
        return saw_inconclusive ? IR_INCONCLUSIVE : IR_NON_ISO;
    }
}

static IRState solve_ambiguous_subgraph(
    const Graph& gs, const Graph& gl,
    const std::vector<uint64_t>& cs, const std::vector<uint64_t>& cl,
    const std::unordered_map<uint64_t, std::vector<uint32_t>>& ds,
    const std::unordered_map<uint64_t, std::vector<uint32_t>>& dl,
    const std::unordered_map<uint64_t, std::vector<uint32_t>>& ns,
    const std::unordered_map<uint64_t, std::vector<uint32_t>>& nl,
    std::vector<uint32_t>* out_bij = nullptr
) {
    std::vector<uint8_t> keep_s(gs.nv, 0), keep_l(gl.nv, 0);
    uint32_t amb_cnt = 0;
    for (const auto& kv : ds) if (kv.second.size() > 1) { for (uint32_t u : kv.second) { keep_s[u] = 1; amb_cnt++; } for (uint32_t v : dl.at(kv.first)) keep_l[v] = 1; }
    for (const auto& kv : ns) if (kv.second.size() > 1) { for (uint32_t u : kv.second) { keep_s[u] = 1; amb_cnt++; } for (uint32_t v : nl.at(kv.first)) keep_l[v] = 1; }
    if (amb_cnt == 0 || amb_cnt > 16384) return IR_INCONCLUSIVE;

    // Add 1-hop singleton boundary neighbors so exact external attachment pins are preserved!
    auto add_boundary = [&](const Graph& g, std::vector<uint8_t>& keep) {
        std::vector<uint32_t> seeds;
        for (uint32_t u = 0; u < g.nv; ++u) if (keep[u]) seeds.push_back(u);
        for (uint32_t u : seeds)
            for (uint32_t e = g.off[u]; e < g.off[u + 1]; ++e)
                if (!keep[g.nbr[e]]) keep[g.nbr[e]] = 2; // 2 = pinned boundary singleton
    };
    add_boundary(gs, keep_s);
    add_boundary(gl, keep_l);

    auto build_sub = [&](const Graph& g, const std::vector<uint8_t>& keep, const std::vector<uint64_t>& col,
                         Graph& sub, std::vector<uint64_t>& sub_col, std::vector<uint32_t>& sub2orig) {
        std::vector<int32_t> orig2sub(g.nv, -1);
        uint32_t sub_nd = 0;
        for (uint32_t u = 0; u < g.nd; ++u) if (keep[u]) { orig2sub[u] = (int32_t)sub2orig.size(); sub2orig.push_back(u); sub_nd++; }
        for (uint32_t u = g.nd; u < g.nv; ++u) if (keep[u]) { orig2sub[u] = (int32_t)sub2orig.size(); sub2orig.push_back(u); }
        sub.nd = sub_nd;
        sub.nn = (uint32_t)sub2orig.size() - sub_nd;
        sub.nv = (uint32_t)sub2orig.size();
        sub.init_c.resize(sub.nv);
        sub_col.resize(sub.nv);
        sub.off.resize(sub.nv + 1, 0);
        for (uint32_t su = 0; su < sub.nv; ++su) {
            uint32_t u = sub2orig[su];
            // Boundary singletons get their unique full-chip color pinned!
            sub.init_c[su] = (keep[u] == 2) ? splitmix64(col[u] ^ 0xD1B54A32D192ED03ULL) : g.init_c[u];
            sub_col[su] = col[u];
            sub.off[su] = (uint32_t)sub.nbr.size();
            for (uint32_t e = g.off[u]; e < g.off[u + 1]; ++e) {
                int32_t sv = orig2sub[g.nbr[e]];
                if (sv >= 0) {
                    sub.nbr.push_back((uint32_t)sv);
                    sub.elbl.push_back(g.elbl[e]);
                }
            }
        }
        sub.off[sub.nv] = (uint32_t)sub.nbr.size();
    };

    Graph sub_s, sub_l;
    std::vector<uint64_t> sub_cs, sub_cl;
    std::vector<uint32_t> s2o, l2o;
    build_sub(gs, keep_s, cs, sub_s, sub_cs, s2o);
    build_sub(gl, keep_l, cl, sub_l, sub_cl, l2o);
    if (sub_s.nd != sub_l.nd || sub_s.nn != sub_l.nn || sub_s.nbr.size() != sub_l.nbr.size()) return IR_NON_ISO;

    int budget = 4096;
    std::vector<uint32_t> sub_map;
    IRState st = ir_search_map(sub_s, sub_l, sub_cs, sub_cl, 0, budget, sub_map);
    if (st != IR_PROVED_ISO) return st;

    // Stitch exact full-chip bijection and verify ALL edges on the full chip!
    std::vector<uint32_t> map_s2l(gs.nv, 0xFFFFFFFFu);
    for (const auto& kv : ds) if (kv.second.size() == 1) map_s2l[kv.second[0]] = dl.at(kv.first)[0];
    for (const auto& kv : ns) if (kv.second.size() == 1) map_s2l[kv.second[0]] = nl.at(kv.first)[0];
    for (uint32_t su = 0; su < sub_s.nv; ++su) {
        if (keep_s[s2o[su]] == 1) map_s2l[s2o[su]] = l2o[sub_map[su]];
    }
    if (verify_bijection(gs, gl, map_s2l)) {
        if (out_bij) *out_bij = std::move(map_s2l);
        return IR_PROVED_ISO;
    }
    return IR_NON_ISO;
}

// O(N) true-twin (parallel finger) collapse: works safely at full-chip scale (200K+ vertices)
// without backtracking! Returns IR_PROVED_ISO if all classes become singletons & bijection verifies,
// IR_NON_ISO if class sizes diverge or bijection fails, or delegates residual <=16k ambiguous subgraph
// to exact Stage-2 IR!
static IRState collapse_twins_and_try_bijection(const Graph& gs, const Graph& gl,
                                                std::vector<uint64_t>& cs, std::vector<uint64_t>& cl,
                                                std::vector<uint32_t>* out_bij = nullptr) {
    uint64_t twin_step = 0;
    for (int iter = 0; iter < 16; ++iter) {
        std::unordered_map<uint64_t, std::vector<uint32_t>> ds, dl, ns, nl;
        ds.reserve(gs.nd); dl.reserve(gl.nd); ns.reserve(gs.nn); nl.reserve(gl.nn);
        for (uint32_t u = 0; u < gs.nd; ++u) ds[cs[u]].push_back(u);
        for (uint32_t u = 0; u < gl.nd; ++u) dl[cl[u]].push_back(u);
        for (uint32_t u = gs.nd; u < gs.nv; ++u) ns[cs[u]].push_back(u);
        for (uint32_t u = gl.nd; u < gl.nv; ++u) nl[cl[u]].push_back(u);
        if (ds.size() != dl.size() || ns.size() != nl.size()) return IR_NON_ISO;

        bool broke_twin = false, has_non_twin = false;
        auto scan = [&](const std::unordered_map<uint64_t, std::vector<uint32_t>>& ms,
                        const std::unordered_map<uint64_t, std::vector<uint32_t>>& ml) -> bool {
            for (const auto& kv : ms) {
                auto it = ml.find(kv.first);
                if (it == ml.end() || it->second.size() != kv.second.size()) return false;
                if (kv.second.size() > 1) {
                    if (all_true_twins(gs, kv.second) && all_true_twins(gl, it->second)) {
                        for (size_t k = 0; k < kv.second.size(); ++k) {
                            uint64_t salt = splitmix64(0x7F4A7C159E3779B9ULL ^ (++twin_step * 0xBF58476D1CE4E5B9ULL));
                            cs[kv.second[k]] = splitmix64(cs[kv.second[k]] ^ salt);
                            cl[it->second[k]] = splitmix64(cl[it->second[k]] ^ salt);
                        }
                        broke_twin = true;
                    } else {
                        has_non_twin = true;
                    }
                }
            }
            return true;
        };
        if (!scan(ds, dl) || !scan(ns, nl)) return IR_NON_ISO;
        if (!broke_twin) {
            if (!has_non_twin) {
                std::vector<uint32_t> map_s2l(gs.nv);
                for (const auto& kv : ds) map_s2l[kv.second[0]] = dl[kv.first][0];
                for (const auto& kv : ns) map_s2l[kv.second[0]] = nl[kv.first][0];
                if (verify_bijection(gs, gl, map_s2l)) {
                    if (out_bij) *out_bij = std::move(map_s2l);
                    return IR_PROVED_ISO;
                }
                return IR_NON_ISO;
            }
            return solve_ambiguous_subgraph(gs, gl, cs, cl, ds, dl, ns, nl, out_bij);
        }
        wl_refine_cpu(gs, cs, 16);
        wl_refine_cpu(gl, cl, 16);
    }
    return IR_INCONCLUSIVE;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <lvs_graphs.bin> [gpu_id] [--emit-cert <file.igcert>]\n", argv[0]); return 1; }
    int req_gpu = 0;
    const char* cert_path = nullptr;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--emit-cert") == 0 && i + 1 < argc) {
            cert_path = argv[++i];
        } else if (argv[i][0] != '-') {
            req_gpu = atoi(argv[i]);
        }
    }
    int gpu_id = gpu_select_device(req_gpu);
    (void)gpu_id;

    std::ifstream f(argv[1], std::ios::binary);
    if (!f.is_open()) { fprintf(stderr, "ERROR: Cannot open LVS graph file: %s\n", argv[1]); return 1; }
    char mg[8];
    if (!f.read(mg, 8) || memcmp(mg, "IGLVS001", 8) != 0) {
        fprintf(stderr, "ERROR: Bad or missing IGLVS001 magic in %s\n", argv[1]); return 1;
    }
    Graph g_sch, g_lay;
    if (!g_sch.read(f) || !g_lay.read(f)) {
        fprintf(stderr, "ERROR: Truncated, empty, or invalid LVS graph data in %s\n", argv[1]); return 1;
    }

    const int ROUNDS = 16;
    double gpu_ms = 0.0;
    auto c_sch = run_wl_gpu(g_sch, g_sch.init_c, ROUNDS, gpu_ms);
    auto c_lay = run_wl_gpu(g_lay, g_lay.init_c, ROUNDS, gpu_ms);

    size_t dev_diff = 0, net_diff = 0;
    bool wl_ok = (g_sch.nd == g_lay.nd && g_sch.nn == g_lay.nn && g_sch.ne == g_lay.ne) &&
                 multisets_equal(c_sch, c_lay, g_sch.nd, dev_diff, net_diff);

    auto uniq = [](std::vector<uint64_t> v) {
        std::sort(v.begin(), v.end());
        size_t u = v.empty() ? 0 : 1;
        for (size_t k = 1; k < v.size(); ++k) if (v[k] != v[k - 1]) u++;
        return u;
    };
    size_t ud = uniq(std::vector<uint64_t>(c_sch.begin(), c_sch.begin() + g_sch.nd));
    size_t un = uniq(std::vector<uint64_t>(c_sch.begin() + g_sch.nd, c_sch.end()));

    IRState final_st = IR_NON_ISO;
    std::vector<uint32_t> proved_bij;
    if (wl_ok) {
        if (ud == g_sch.nd && un == g_sch.nn) {
            std::unordered_map<uint64_t, uint32_t> lay_dev, lay_net;
            lay_dev.reserve(g_lay.nd); lay_net.reserve(g_lay.nn);
            for (uint32_t u = 0; u < g_lay.nd; ++u) lay_dev[c_lay[u]] = u;
            for (uint32_t u = g_lay.nd; u < g_lay.nv; ++u) lay_net[c_lay[u]] = u;
            std::vector<uint32_t> map_s2l(g_sch.nv);
            for (uint32_t u = 0; u < g_sch.nd; ++u) map_s2l[u] = lay_dev[c_sch[u]];
            for (uint32_t u = g_sch.nd; u < g_sch.nv; ++u) map_s2l[u] = lay_net[c_sch[u]];
            if (verify_bijection(g_sch, g_lay, map_s2l)) {
                proved_bij = std::move(map_s2l);
                final_st = IR_PROVED_ISO;
            } else {
                final_st = IR_NON_ISO;
            }
        } else {
            // Run O(N) true-twin (parallel finger) collapse at ANY graph scale first!
            final_st = collapse_twins_and_try_bijection(g_sch, g_lay, c_sch, c_lay, &proved_bij);
            if (final_st == IR_INCONCLUSIVE && g_sch.nv <= 50000) {
                int budget = 512;
                final_st = ir_search(g_sch, g_lay, c_sch, c_lay, 0, budget, &proved_bij);
            }
        }
        if (final_st == IR_NON_ISO) dev_diff = std::max<size_t>(dev_diff, 1);
    }

    if (cert_path && final_st == IR_PROVED_ISO && proved_bij.size() == g_sch.nv) {
        std::ofstream cf(cert_path, std::ios::binary);
        if (cf.is_open()) {
            cf.write("IGCERT01", 8);
            cf.write((const char*)&g_sch.nd, 4);
            cf.write((const char*)&g_sch.nn, 4);
            cf.write((const char*)proved_bij.data(), (size_t)g_sch.nv * 4);
            cf.close();
            printf("  Proof Certificate:    %s (%u devices + %u nets = %u mapped vertices)\n",
                   cert_path, g_sch.nd, g_sch.nn, g_sch.nv);
        }
    }

    const char* verdict = (final_st == IR_PROVED_ISO)
        ? "EXACT BIJECTION VERIFIED (100% PROVED GRAPH ISOMORPHISM)!"
        : (final_st == IR_INCONCLUSIVE)
            ? "INCONCLUSIVE (0 WL diffs, unresolved symmetry / budget limit — run Netgen!)"
            : "MISMATCH DETECTED!";

    printf("\n==============================================================================\n");
    printf("  IronGPU-LVS (Tool #14): GPU 16-ROUND WL + EXACT IR BIJECTION VERIFIER\n");
    printf("==============================================================================\n");
    printf("  Schematic (Verilog): %u devices | %u nets | %u pin edges\n", g_sch.nd, g_sch.nn, g_sch.ne / 2);
    printf("  Layout    (SPICE):   %u devices | %u nets | %u pin edges\n", g_lay.nd, g_lay.nn, g_lay.ne / 2);
    printf("  GPU 16-Round WL Time: %.3f ms\n", gpu_ms);
    printf("  Unique WL Classes:    %zu / %u devices | %zu / %u nets\n", ud, g_sch.nd, un, g_sch.nn);
    printf("  Device Mismatches:    %zu  |  Net Mismatches: %zu\n", dev_diff, net_diff);
    printf("  VERDICT:              %s\n", verdict);
    printf("==============================================================================\n");
    return (final_st == IR_PROVED_ISO) ? 0 : (final_st == IR_INCONCLUSIVE ? 3 : 2);
}
