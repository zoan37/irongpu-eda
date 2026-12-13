#pragma once
// ============================================================================
// IronGPU-DRCEngine (Apple Silicon Metal 3 & 4) — ALL 24 Foundry-Agnostic
// GPU Geometry Primitives + 32-bit Electrical Net ID Sidecar (IGNT0001)
// 1-for-1 functional parity with AMD ROCm/HIP & NVIDIA CUDA irongpu_drc_engine!
// ============================================================================
#include <fstream>
#include <sstream>
#include <cerrno>

static const char* METAL_SHADERS_DRC_ENGINE = R"MSL(
struct PolyBBox {
    int x0, y0, x1, y1;
};

inline void m_atomic_add_i64(device atomic_uint* lo, device atomic_uint* hi, uint idx, long val) {
    ulong u = as_type<ulong>(val);
    uint v_lo = (uint)(u & 0xFFFFFFFFUL);
    uint v_hi = (uint)(u >> 32);
    uint old_lo = atomic_fetch_add_explicit(&lo[idx], v_lo, memory_order_relaxed);
    uint carry = (old_lo + v_lo < old_lo) ? 1u : 0u;
    uint add_hi = v_hi + carry;
    if (add_hi != 0u) atomic_fetch_add_explicit(&hi[idx], add_hi, memory_order_relaxed);
}

inline long m_read_i64(device const uint* lo, device const uint* hi, uint idx) {
    ulong u = ((ulong)hi[idx] << 32) | (ulong)lo[idx];
    return as_type<long>(u);
}

inline bool m_de_pt_in_region_hit(
    float px_rel, float py_rel, long ref_x, long ref_y,
    device const Edge* edges, device const uint* cell_off, device const uint* cell_edges,
    int gx, int gy, int ox, int oy, int cell_nm, thread uint& out_pid
) {
    long dy_i = (long)floor(py_rel), dx_i = (long)floor(px_rel);
    long ref_y2 = ref_y + dy_i, ref_x2 = ref_x + dx_i;
    float py_f = (py_rel - (float)dy_i) + 1.13e-3f;
    float px_f = (px_rel - (float)dx_i);
    int cy_mid = m_floor_div(ref_y2 + (long)floor(py_f) - oy, cell_nm);
    int cx_start = m_floor_div(ref_x2 - ox, cell_nm);
    if (cy_mid < 0 || cy_mid >= gy || cx_start >= gx) return false;
    if (cx_start < 0) cx_start = 0;
    bool found = false, best_up = false;
    uint best_pid = 0u;
    float best_dx = 1e30f;
    for (int cx = cx_start; cx < gx; ++cx) {
        uint cid = (uint)(cy_mid * gx + cx);
        uint s = cell_off[cid], e = cell_off[cid + 1];
        for (uint k = s; k < e; ++k) {
            Edge ed = edges[cell_edges[k]];
            if (ed.y0 == ed.y1) continue;
            float ey0 = (float)((long)ed.y0 - ref_y2), ey1 = (float)((long)ed.y1 - ref_y2);
            if (py_f < min(ey0, ey1) || py_f >= max(ey0, ey1)) continue;
            float ex0 = (float)((long)ed.x0 - ref_x2), ex1 = (float)((long)ed.x1 - ref_x2);
            float x_hit = (ed.x0 == ed.x1) ? ex0 : (ex0 + (py_f - ey0) * (ex1 - ex0) / (ey1 - ey0));
            float dx_hit = x_hit - px_f;
            if (dx_hit > 0.0f && dx_hit < best_dx) {
                best_dx = dx_hit; best_up = (ed.y1 > ed.y0); best_pid = ed.poly_id; found = true;
            }
        }
        float cell_right_dx = (float)((long)ox + (long)(cx + 1) * (long)cell_nm - ref_x2) - px_f;
        if (found && best_dx <= cell_right_dx) break;
    }
    if (found && best_up) { out_pid = best_pid; return true; }
    return false;
}

inline bool m_de_pt_in_region(
    float px_rel, float py_rel, long ref_x, long ref_y, int filter_poly,
    device const Edge* edges, device const uint* cell_off, device const uint* cell_edges,
    int gx, int gy, int ox, int oy, int cell_nm
) {
    // Shift integer part into ref_x2/ref_y2 so +1.13e-3f NEVER vanishes in FP32 even at |py| >= 16.4 um!
    long dy_i = (long)floor(py_rel), dx_i = (long)floor(px_rel);
    long ref_y2 = ref_y + dy_i, ref_x2 = ref_x + dx_i;
    float py_f = (py_rel - (float)dy_i) + 1.13e-3f;
    float px_f = (px_rel - (float)dx_i);
    long py_floor = ref_y2 + (long)floor(py_f);
    long px_floor = ref_x2;
    int cy_mid = m_floor_div(py_floor - oy, cell_nm);
    int cx_start = m_floor_div(px_floor - ox, cell_nm);
    if (cy_mid < 0 || cy_mid >= gy || cx_start >= gx) return false;
    if (cx_start < 0) cx_start = 0;
    bool found = false, best_up = false;
    float best_dx = 1e30f;
    for (int cx = cx_start; cx < gx; ++cx) {
        uint cid = (uint)(cy_mid * gx + cx);
        uint s = cell_off[cid], e = cell_off[cid + 1];
        for (uint k = s; k < e; ++k) {
            Edge ed = edges[cell_edges[k]];
            if (filter_poly >= 0 && (int)ed.poly_id != filter_poly) continue;
            if (ed.y0 == ed.y1) continue;
            float ey0 = (float)((long)ed.y0 - ref_y2), ey1 = (float)((long)ed.y1 - ref_y2);
            float ey_lo = min(ey0, ey1), ey_hi = max(ey0, ey1);
            if (py_f < ey_lo || py_f >= ey_hi) continue;
            float ex0 = (float)((long)ed.x0 - ref_x2), ex1 = (float)((long)ed.x1 - ref_x2);
            float x_hit = (ed.x0 == ed.x1) ? ex0 : (ex0 + (py_f - ey0) * (ex1 - ex0) / (ey1 - ey0));
            float dx_hit = x_hit - px_f;
            if (dx_hit > 0.0f && dx_hit < best_dx) {
                best_dx = dx_hit; best_up = (ed.y1 > ed.y0); found = true;
            }
        }
        float cell_right_dx = (float)((long)ox + (long)(cx + 1) * (long)cell_nm - ref_x2) - px_f;
        if (found && best_dx <= cell_right_dx) break;
    }
    return (found && best_up);
}

inline void m_edge_inward_mid(Edge a, thread float& mx_rel, thread float& my_rel) {
    float dx = (float)((long)a.x1 - a.x0), dy = (float)((long)a.y1 - a.y0);
    mx_rel = 0.5f * dx; my_rel = 0.5f * dy;
    float len = sqrt(dx * dx + dy * dy);
    if (len > 0.0f) { mx_rel += (-dy / len) * 1.5f; my_rel += (dx / len) * 1.5f; }
}

inline bool m_de_segs_intersect(Edge a, Edge b) {
    long ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1), ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    long bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1), by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
    if (ax1 < bx0 || bx1 < ax0 || ay1 < by0 || by1 < ay0) return false;
    return m_segs_intersect_local(0.0f, 0.0f, (float)((long)a.x1 - a.x0), (float)((long)a.y1 - a.y0),
                                  (float)((long)b.x0 - a.x0), (float)((long)b.y0 - a.y0),
                                  (float)((long)b.x1 - a.x0), (float)((long)b.y1 - a.y0));
}

// [1, 2, 18] WIDTH / SPACE / NOTCH
struct DeWsPrm { uint n; int gx, gy, ox, oy, cell_nm, min_w, min_s, cw, cs, notch_only; };
kernel void k_de_width_space(
    device const Edge* edges      [[buffer(0)]],
    device const uint* cell_off   [[buffer(1)]],
    device const uint* cell_edges [[buffer(2)]],
    constant DeWsPrm& P           [[buffer(3)]],
    device atomic_uint* out_vios  [[buffer(4)]],
    uint ei [[thread_position_in_grid]]
) {
    if (ei >= P.n) return;
    Edge a = edges[ei];
    long ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1), ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    long rad = max(P.cw ? (long)P.min_w : 0L, P.cs ? (long)P.min_s : 0L);
    int cx0 = max(0, m_floor_div(ax0 - rad - P.ox, P.cell_nm));
    int cx1 = min(P.gx - 1, m_floor_div(ax1 + rad - P.ox, P.cell_nm));
    int cy0 = max(0, m_floor_div(ay0 - rad - P.oy, P.cell_nm));
    int cy1 = min(P.gy - 1, m_floor_div(ay1 + rad - P.oy, P.cell_nm));
    long mw2 = (long)P.min_w * P.min_w, ms2 = (long)P.min_s * P.min_s;
    bool hit = false;
    for (int cy = cy0; cy <= cy1 && !hit; ++cy) {
        for (int cx = cx0; cx <= cx1 && !hit; ++cx) {
            uint cid = (uint)(cy * P.gx + cx);
            for (uint k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                uint ej = cell_edges[k];
                if (ej == ei) continue;
                Edge b = edges[ej];
                if (a.poly_id != b.poly_id) {
                    if (!P.cs || P.notch_only || ej < ei) continue;
                    long bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1), by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                    long bdx = max(0L, max(ax0 - bx1, bx0 - ax1)), bdy = max(0L, max(ay0 - by1, by0 - ay1));
                    if (bdx * bdx + bdy * bdy >= ms2) continue;
                    if ((a.dir <= 3 && b.dir <= 3) || seg_seg_dist2_local(a, b) < (float)ms2) { hit = true; break; }
                } else {
                    if (ej <= ei) continue;
                    bool bowtie = (a.x0 == b.x0 && a.y0 == b.y0) || (a.x1 == b.x1 && a.y1 == b.y1);
                    if (bowtie) { if (P.cs || P.cw) { hit = true; break; } continue; }
                    bool consec_ab = (a.x1 == b.x0 && a.y1 == b.y0);
                    bool consec_ba = (b.x1 == a.x0 && b.y1 == a.y0);
                    if (consec_ab || consec_ba) {
                        float ux = consec_ab ? (float)((long)a.x1 - a.x0) : (float)((long)b.x1 - b.x0);
                        float uy = consec_ab ? (float)((long)a.y1 - a.y0) : (float)((long)b.y1 - b.y0);
                        float wx = consec_ab ? (float)((long)b.x1 - b.x0) : (float)((long)a.x1 - a.x0);
                        float wy = consec_ab ? (float)((long)b.y1 - b.y0) : (float)((long)a.y1 - a.y0);
                        if ((-ux) * wx + (-uy) * wy > 0.0f) {
                            float cr = ux * wy - uy * wx;
                            if (P.cw && cr > 0.0f) { hit = true; break; }
                            if (P.cs && cr < 0.0f) { hit = true; break; }
                        }
                        continue;
                    }
                    long bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1), by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                    long bdx = max(0L, max(ax0 - bx1, bx0 - ax1)), bdy = max(0L, max(ay0 - by1, by0 - ay1));
                    long mr2 = max(P.cw ? mw2 : 0L, P.cs ? ms2 : 0L);
                    if (bdx * bdx + bdy * bdy >= mr2) continue;
                    float pax, pay, pbx, pby;
                    float d2 = seg_seg_closest_local(a, b, pax, pay, pbx, pby);
                    if (d2 <= 0.0f || d2 >= (float)mr2) continue;
                    float nax = -(float)((long)a.y1 - a.y0), nay = (float)((long)a.x1 - a.x0);
                    float nbx = -(float)((long)b.y1 - b.y0), nby = (float)((long)b.x1 - b.x0);
                    float vx = pbx - pax, vy = pby - pay;
                    float sa = vx * nax + vy * nay, sb = (-vx) * nbx + (-vy) * nby;
                    if (P.cw && sa > 0.0f && sb > 0.0f && d2 < (float)mw2) {
                        float dl = sqrt(d2), px_o = (-vy / dl) * 0.05f, py_o = (vx / dl) * 0.05f;
                        float mx = 0.5f * (pax + pbx), my = 0.5f * (pay + pby);
                        long mxi = (long)floor(mx), myi = (long)floor(my);
                        float mxf = mx - (float)mxi, myf = my - (float)myi;
                        if (m_de_pt_in_region(mxf + px_o, myf + py_o, (long)a.x0 + mxi, (long)a.y0 + myi, (int)a.poly_id,
                                              edges, cell_off, cell_edges, P.gx, P.gy, P.ox, P.oy, P.cell_nm) &&
                            m_de_pt_in_region(mxf - px_o, myf - py_o, (long)a.x0 + mxi, (long)a.y0 + myi, (int)a.poly_id,
                                              edges, cell_off, cell_edges, P.gx, P.gy, P.ox, P.oy, P.cell_nm)) { hit = true; break; }
                    }
                    if (P.cs && sa < 0.0f && sb < 0.0f && d2 < (float)ms2) {
                        float dl = sqrt(d2), px_o = (-vy / dl) * 0.05f, py_o = (vx / dl) * 0.05f;
                        float mx = 0.5f * (pax + pbx), my = 0.5f * (pay + pby);
                        long mxi = (long)floor(mx), myi = (long)floor(my);
                        float mxf = mx - (float)mxi, myf = my - (float)myi;
                        if (!m_de_pt_in_region(mxf + px_o, myf + py_o, (long)a.x0 + mxi, (long)a.y0 + myi, (int)a.poly_id,
                                               edges, cell_off, cell_edges, P.gx, P.gy, P.ox, P.oy, P.cell_nm) &&
                            !m_de_pt_in_region(mxf - px_o, myf - py_o, (long)a.x0 + mxi, (long)a.y0 + myi, (int)a.poly_id,
                                               edges, cell_off, cell_edges, P.gx, P.gy, P.ox, P.oy, P.cell_nm)) { hit = true; break; }
                    }
                }
            }
        }
    }
    if (hit) atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed);
}

inline bool m_seg_hits_square_ws(Edge e, long rx, long ry, float sx0, float sy0, float sx1, float sy1) {
    float ex0 = (float)((long)min(e.x0, e.x1) - rx), ex1 = (float)((long)max(e.x0, e.x1) - rx);
    float ey0 = (float)((long)min(e.y0, e.y1) - ry), ey1 = (float)((long)max(e.y0, e.y1) - ry);
    if (ex1 <= sx0 || ex0 >= sx1 || ey1 <= sy0 || ey0 >= sy1) return false;
    float lx0 = (float)((long)e.x0 - rx), ly0 = (float)((long)e.y0 - ry);
    float dx = (float)((long)e.x1 - e.x0), dy = (float)((long)e.y1 - e.y0);
    float t0 = 0.0f, t1 = 1.0f;
    float ps[4] = {-dx, dx, -dy, dy};
    float qs[4] = {lx0 - sx0, sx1 - lx0, ly0 - sy0, sy1 - ly0};
    for (int k = 0; k < 4; ++k) {
        if (fabs(ps[k]) <= 1e-6f) { if (qs[k] <= 0.0f) return false; }
        else {
            float r = qs[k] / ps[k];
            if (ps[k] < 0.0f) { if (r > t1) return false; if (r > t0) t0 = r; }
            else              { if (r < t0) return false; if (r < t1) t1 = r; }
        }
    }
    float elen = sqrt(dx * dx + dy * dy);
    return (t1 > t0) && ((t1 - t0) * elen > 1e-3f);
}

inline bool m_ws_check_sq(
    float px_rel, float py_rel, long rx, long ry, uint pi,
    device const Edge* edges, device const uint* cell_off, device const uint* cell_edges,
    int gx, int gy, int ox, int oy, int cell_nm, int wide_nm
) {
    // Strict > wide_nm square (half_w = 0.5*wide_nm + 0.25 nm) so exact 10.000 um rails NEVER false-fire!
    float half_w = 0.5f * (float)wide_nm + 0.25f;
    long px_abs = rx + (long)round(px_rel), py_abs = ry + (long)round(py_rel);
    int ccx = m_floor_div(px_abs - ox, cell_nm), ccy = m_floor_div(py_abs - oy, cell_nm);
    if (ccx < 0 || ccx >= gx || ccy < 0 || ccy >= gy) return false;
    {
        uint ccid = (uint)(ccy * gx + ccx);
        for (uint k = cell_off[ccid]; k < cell_off[ccid + 1]; ++k) {
            Edge b = edges[cell_edges[k]];
            if (b.poly_id != pi) continue;
            if (m_seg_hits_square_ws(b, rx, ry, px_rel - half_w, py_rel - half_w, px_rel + half_w, py_rel + half_w)) return false;
        }
    }
    if (!m_de_pt_in_region(px_rel, py_rel, rx, ry, (int)pi, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm)) return false;
    long r_int = (wide_nm + 2) / 2 + 1;
    int cx0 = max(0, m_floor_div(px_abs - r_int - ox, cell_nm));
    int cx1 = min(gx - 1, m_floor_div(px_abs + r_int - ox, cell_nm));
    int cy0 = max(0, m_floor_div(py_abs - r_int - oy, cell_nm));
    int cy1 = min(gy - 1, m_floor_div(py_abs + r_int - oy, cell_nm));
    for (int cy = cy0; cy <= cy1; ++cy) {
        for (int cx = cx0; cx <= cx1; ++cx) {
            if (cx == ccx && cy == ccy) continue;
            uint cid = (uint)(cy * gx + cx);
            for (uint k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                Edge b = edges[cell_edges[k]];
                if (b.poly_id != pi) continue;
                if (m_seg_hits_square_ws(b, rx, ry, px_rel - half_w, py_rel - half_w, px_rel + half_w, py_rel + half_w)) return false;
            }
        }
    }
    return true;
}

inline bool m_ws_test_sq_b(
    Edge a, Edge b, float ws2, float h, float cx, float cy,
    device const Edge* edges, device const uint* cell_off, device const uint* cell_edges,
    int gx, int gy, int ox, int oy, int cell_nm, int wide_nm, thread int& any_wide_out
) {
    if (!m_ws_check_sq(cx, cy, (long)a.x0, (long)a.y0, a.poly_id, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, wide_nm))
        return false;
    any_wide_out = 1;
    float sx0 = cx - h - 1.0f, sx1 = cx + h + 1.0f, sy0 = cy - h - 1.0f, sy1 = cy + h + 1.0f;
    float t0 = 0.0f, t1 = 1.0f;
    float dx = (float)((long)a.x1 - a.x0), dy = (float)((long)a.y1 - a.y0);
    float ps[4] = {-dx, dx, -dy, dy};
    float qs[4] = {-sx0, sx1, -sy0, sy1};
    for (int k = 0; k < 4; ++k) {
        if (fabs(ps[k]) <= 1e-6f) { if (qs[k] < 0.0f) return false; }
        else {
            float r = qs[k] / ps[k];
            if (ps[k] < 0.0f) { if (r > t1) return false; if (r > t0) t0 = r; }
            else              { if (r < t0) return false; if (r < t1) t1 = r; }
        }
    }
    if (t1 < t0) return false;
    Edge sub_a = a;
    sub_a.x0 = (int)((long)a.x0 + (long)round(t0 * dx));
    sub_a.y0 = (int)((long)a.y0 + (long)round(t0 * dy));
    sub_a.x1 = (int)((long)a.x0 + (long)round(t1 * dx));
    sub_a.y1 = (int)((long)a.y0 + (long)round(t1 * dy));
    return seg_seg_dist2_local(sub_a, b) < ws2;
}

inline bool m_ws_check_short_wide(
    Edge a, Edge b, float ws2, float dax, float day, float len, float tx, float ty, float nx, float ny,
    long ax0, long ax1, long ay0, long ay1,
    device const Edge* edges, device const uint* cell_off, device const uint* cell_edges,
    int gx, int gy, int ox, int oy, int cell_nm, int wide_nm, thread int& any_wide_out
) {
    float h = 0.5f * (float)wide_nm + 0.5f;
    float mid_x = 0.5f * dax, mid_y = 0.5f * day;
    float mx0 = mid_x + nx * h, my0 = mid_y + ny * h;
    float sh = max(0.0f, h - 0.5f * len);
    if (m_ws_test_sq_b(a, b, ws2, h, mx0, my0, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, wide_nm, any_wide_out) ||
        m_ws_test_sq_b(a, b, ws2, h, mx0 + tx * sh, my0 + ty * sh, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, wide_nm, any_wide_out) ||
        m_ws_test_sq_b(a, b, ws2, h, mx0 - tx * sh, my0 - ty * sh, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, wide_nm, any_wide_out))
        return true;
    if (a.x0 != a.x1 && a.y0 != a.y1) {
        float dnx = (nx >= 0.0f) ? h : -h, dny = (ny >= 0.0f) ? h : -h;
        if (m_ws_test_sq_b(a, b, ws2, h, mid_x + dnx, mid_y + dny, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, wide_nm, any_wide_out) ||
            m_ws_test_sq_b(a, b, ws2, h, dnx, dny, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, wide_nm, any_wide_out) ||
            m_ws_test_sq_b(a, b, ws2, h, dax + dnx, day + dny, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, wide_nm, any_wide_out))
            return true;
    }
    if (a.x0 == a.x1 || a.y0 == a.y1) {
        bool blk[2] = {false, false};
        float in_dx = nx * ((float)wide_nm + 0.5f), in_dy = ny * ((float)wide_nm + 0.5f);
        for (int ep = 0; ep < 2; ++ep) {
            float sx = (ep == 0) ? (0.25f * tx) : (dax - 0.25f * tx);
            float sy = (ep == 0) ? (0.25f * ty) : (day - 0.25f * ty);
            float ex = sx + in_dx, ey = sy + in_dy;
            float rlo_x = min(sx, ex), rhi_x = max(sx, ex);
            float rlo_y = min(sy, ey), rhi_y = max(sy, ey);
            int rx0 = max(0, m_floor_div((long)a.x0 + (long)floor(rlo_x) - ox, cell_nm));
            int rx1 = min(gx - 1, m_floor_div((long)a.x0 + (long)ceil(rhi_x) - ox, cell_nm));
            int ry0 = max(0, m_floor_div((long)a.y0 + (long)floor(rlo_y) - oy, cell_nm));
            int ry1 = min(gy - 1, m_floor_div((long)a.y0 + (long)ceil(rhi_y) - oy, cell_nm));
            for (int ry = ry0; ry <= ry1 && !blk[ep]; ++ry) {
                for (int rx = rx0; rx <= rx1 && !blk[ep]; ++rx) {
                    uint rcid = (uint)(ry * gx + rx);
                    for (uint rk = cell_off[rcid]; rk < cell_off[rcid + 1]; ++rk) {
                        Edge c = edges[cell_edges[rk]];
                        if (c.poly_id != a.poly_id) continue;
                        if (a.x0 == a.x1) {
                            float cy0 = (float)((long)min(c.y0, c.y1) - a.y0), cy1 = (float)((long)max(c.y0, c.y1) - a.y0);
                            if (sy < cy0 || sy > cy1 || c.y0 == c.y1) continue;
                            float cx0f = (float)((long)c.x0 - a.x0), cx1f = (float)((long)c.x1 - a.x0);
                            float cy0f = (float)((long)c.y0 - a.y0), cy1f = (float)((long)c.y1 - a.y0);
                            float xh = (c.x0 == c.x1) ? cx0f : (cx0f + (sy - cy0f) * (cx1f - cx0f) / (cy1f - cy0f));
                            if (xh > rlo_x + 0.1f && xh < rhi_x - 0.1f) { blk[ep] = true; break; }
                        } else {
                            float cx0 = (float)((long)min(c.x0, c.x1) - a.x0), cx1 = (float)((long)max(c.x0, c.x1) - a.x0);
                            if (sx < cx0 || sx > cx1 || c.x0 == c.x1) continue;
                            float cx0f = (float)((long)c.x0 - a.x0), cx1f = (float)((long)c.x1 - a.x0);
                            float cy0f = (float)((long)c.y0 - a.y0), cy1f = (float)((long)c.y1 - a.y0);
                            float yh = (c.y0 == c.y1) ? cy0f : (cy0f + (sx - cx0f) * (cy1f - cy0f) / (cx1f - cx0f));
                            if (yh > rlo_y + 0.1f && yh < rhi_y - 0.1f) { blk[ep] = true; break; }
                        }
                    }
                }
            }
        }
        if (blk[0] && blk[1]) return false;
    }
    float h_lo_x = (a.y0 == a.y1) ? ((float)(ax0 - a.x0) - (float)wide_nm) : (mx0 - h);
    float h_hi_x = (a.y0 == a.y1) ? ((float)(ax1 - a.x0) + (float)wide_nm) : (mx0 + h);
    float h_lo_y = (a.x0 == a.x1) ? ((float)(ay0 - a.y0) - (float)wide_nm) : (my0 - h);
    float h_hi_y = (a.x0 == a.x1) ? ((float)(ay1 - a.y0) + (float)wide_nm) : (my0 + h);
    int sx0 = max(0, m_floor_div((long)a.x0 + (long)floor(h_lo_x) - ox, cell_nm));
    int sx1 = min(gx - 1, m_floor_div((long)a.x0 + (long)ceil(h_hi_x) - ox, cell_nm));
    int sy0 = max(0, m_floor_div((long)a.y0 + (long)floor(h_lo_y) - oy, cell_nm));
    int sy1 = min(gy - 1, m_floor_div((long)a.y0 + (long)ceil(h_hi_y) - oy, cell_nm));
    for (int scy = sy0; scy <= sy1; ++scy) {
        for (int scx = sx0; scx <= sx1; ++scx) {
            uint scid = (uint)(scy * gx + scx);
            for (uint sk = cell_off[scid]; sk < cell_off[scid + 1]; ++sk) {
                Edge c = edges[cell_edges[sk]];
                if (c.poly_id != a.poly_id) continue;
                if (a.y0 == a.y1 && c.x0 == c.x1) {
                    float cy0 = (float)((long)min(c.y0, c.y1) - a.y0), cy1 = (float)((long)max(c.y0, c.y1) - a.y0);
                    if (cy1 <= my0 - h || cy0 >= my0 + h) continue;
                    if (scy > sy0 && (long)min(c.y0, c.y1) < (long)oy + (long)scy * (long)cell_nm) continue;
                    float cand_xr = (float)((long)c.x0 - a.x0) + ((c.y1 < c.y0) ? h : -h);
                    long cand_xa = (long)a.x0 + (long)round(cand_xr);
                    if (cand_xa >= ax0 - (long)h - 1 && cand_xa <= ax1 + (long)h + 1 &&
                        m_ws_test_sq_b(a, b, ws2, h, cand_xr, my0, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, wide_nm, any_wide_out))
                        return true;
                } else if (a.x0 == a.x1 && c.y0 == c.y1) {
                    float cx0 = (float)((long)min(c.x0, c.x1) - a.x0), cx1 = (float)((long)max(c.x0, c.x1) - a.x0);
                    if (cx1 <= mx0 - h || cx0 >= mx0 + h) continue;
                    if (scx > sx0 && (long)min(c.x0, c.x1) < (long)ox + (long)scx * (long)cell_nm) continue;
                    float cand_yr = (float)((long)c.y0 - a.y0) + ((c.x1 > c.x0) ? h : -h);
                    long cand_ya = (long)a.y0 + (long)round(cand_yr);
                    if (cand_ya >= ay0 - (long)h - 1 && cand_ya <= ay1 + (long)h + 1 &&
                        m_ws_test_sq_b(a, b, ws2, h, mx0, cand_yr, edges, cell_off, cell_edges, gx, gy, ox, oy, cell_nm, wide_nm, any_wide_out))
                        return true;
                }
            }
        }
    }
    return false;
}

// [3] WIDE_SPACE (pbbox reject + lazy short-edge check + 2-stage thin-slice & local-window sweep!)
struct DeWidePrm { uint n; int gx, gy, ox, oy, cell_nm, wide_nm, wide_s_nm; };
kernel void k_de_wide_space(
    device const PolyBBox* pbbox  [[buffer(0)]],
    device const Edge* edges      [[buffer(1)]],
    device const uint* cell_off   [[buffer(2)]],
    device const uint* cell_edges [[buffer(3)]],
    constant DeWidePrm& P         [[buffer(4)]],
    device atomic_uint* out_vios  [[buffer(5)]],
    uint ei [[thread_position_in_grid]]
) {
    if (ei >= P.n) return;
    Edge a = edges[ei];
    PolyBBox bb = pbbox[a.poly_id];
    if ((long)bb.x1 - bb.x0 <= P.wide_nm || (long)bb.y1 - bb.y0 <= P.wide_nm) return;
    float dax = (float)((long)a.x1 - a.x0), day = (float)((long)a.y1 - a.y0);
    float len = sqrt(dax * dax + day * day);
    if (len <= 0.0f) return;
    float tx = dax / len, ty = day / len, nx = -ty, ny = tx;
    long ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1), ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    bool is_short = (len <= (float)P.wide_nm);
    int short_state = -1;
    int cx0 = max(0, m_floor_div(ax0 - P.wide_s_nm - P.ox, P.cell_nm));
    int cx1 = min(P.gx - 1, m_floor_div(ax1 + P.wide_s_nm - P.ox, P.cell_nm));
    int cy0 = max(0, m_floor_div(ay0 - P.wide_s_nm - P.oy, P.cell_nm));
    int cy1 = min(P.gy - 1, m_floor_div(ay1 + P.wide_s_nm - P.oy, P.cell_nm));
    float ws2 = (float)((long)P.wide_s_nm * (long)P.wide_s_nm);
    float in_x = nx * (float)P.wide_nm, in_y = ny * (float)P.wide_nm;
    float cached_blk_lo = 1.0f, cached_blk_hi = -1.0f;

    for (int cy = cy0; cy <= cy1; ++cy) {
        for (int cx = cx0; cx <= cx1; ++cx) {
            uint cid = (uint)(cy * P.gx + cx);
            for (uint k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                Edge b = edges[cell_edges[k]];
                long bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1), by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                long bdx = max(0L, max(ax0 - bx1, bx0 - ax1)), bdy = max(0L, max(ay0 - by1, by0 - ay1));
                if ((float)(bdx * bdx + bdy * bdy) >= ws2) continue;
                if (b.poly_id == a.poly_id) {
                    if ((a.x1 == b.x0 && a.y1 == b.y0) || (b.x1 == a.x0 && b.y1 == a.y0)) continue;
                    float pax, pay, pbx, pby;
                    float d2 = seg_seg_closest_local(a, b, pax, pay, pbx, pby);
                    if (d2 <= 0.0f || d2 >= ws2) continue;
                    float nbx = -(float)((long)b.y1 - b.y0), nby = (float)((long)b.x1 - b.x0);
                    float vx = pbx - pax, vy = pby - pay;
                    if (!(vx * nx + vy * ny < 0.0f && (-vx) * nbx + (-vy) * nby < 0.0f)) continue;
                    float dl = sqrt(d2), px_o = (-vy / dl) * 0.05f, py_o = (vx / dl) * 0.05f;
                    float mx = 0.5f * (pax + pbx), my = 0.5f * (pay + pby);
                    if (m_de_pt_in_region(mx + px_o, my + py_o, (long)a.x0, (long)a.y0, (int)a.poly_id, edges, cell_off, cell_edges, P.gx, P.gy, P.ox, P.oy, P.cell_nm) ||
                        m_de_pt_in_region(mx - px_o, my - py_o, (long)a.x0, (long)a.y0, (int)a.poly_id, edges, cell_off, cell_edges, P.gx, P.gy, P.ox, P.oy, P.cell_nm))
                        continue;
                } else {
                    if (seg_seg_dist2_local(a, b) >= ws2) continue;
                }
                if (is_short) {
                    if (short_state == 0) return;
                    int any_wide = 0;
                    if (m_ws_check_short_wide(
                            a, b, ws2, dax, day, len, tx, ty, nx, ny, ax0, ax1, ay0, ay1,
                            edges, cell_off, cell_edges, P.gx, P.gy, P.ox, P.oy, P.cell_nm, P.wide_nm, any_wide)) {
                        atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
                    }
                    if (!any_wide) { short_state = 0; return; }
                    continue;
                }
                float pb0 = (float)((long)b.x0 - a.x0) * tx + (float)((long)b.y0 - a.y0) * ty;
                float pb1 = (float)((long)b.x1 - a.x0) * tx + (float)((long)b.y1 - a.y0) * ty;
                float p_lo = max(0.0f, min(pb0, pb1) - (float)P.wide_s_nm);
                float p_hi = min(len,  max(pb0, pb1) + (float)P.wide_s_nm);
                if (p_lo >= cached_blk_lo && p_hi <= cached_blk_hi) continue;
                float t = p_lo;
                bool done = false;
                for (int guard = 0; guard < 65536; ++guard) {
                    if (t > p_hi) { done = true; break; }
                    if (t >= cached_blk_lo && t < cached_blk_hi) { t = cached_blk_hi + max(1e-2f, cached_blk_hi * 1e-6f); continue; }
                    float px_tr = t * tx, py_tr = t * ty;
                    float rqx0 = min(px_tr, px_tr + in_x) - 1.0f, rqx1 = max(px_tr, px_tr + in_x) + 1.0f;
                    float rqy0 = min(py_tr, py_tr + in_y) - 1.0f, rqy1 = max(py_tr, py_tr + in_y) + 1.0f;
                    int rcx0 = max(0, m_floor_div((long)a.x0 + (long)floor(rqx0) - P.ox, P.cell_nm));
                    int rcx1 = min(P.gx - 1, m_floor_div((long)a.x0 + (long)ceil(rqx1) - P.ox, P.cell_nm));
                    int rcy0 = max(0, m_floor_div((long)a.y0 + (long)floor(rqy0) - P.oy, P.cell_nm));
                    int rcy1 = min(P.gy - 1, m_floor_div((long)a.y0 + (long)ceil(rqy1) - P.oy, P.cell_nm));
                    float block_end = -1.0f;
                    for (int rcy = rcy0; rcy <= rcy1 && block_end <= p_hi; ++rcy) {
                        for (int rcx = rcx0; rcx <= rcx1 && block_end <= p_hi; ++rcx) {
                            uint rcid = (uint)(rcy * P.gx + rcx);
                            for (uint rk = cell_off[rcid]; rk < cell_off[rcid + 1]; ++rk) {
                                Edge c = edges[cell_edges[rk]];
                                if (c.poly_id != a.poly_id) continue;
                                float dcx = (float)((long)c.x1 - c.x0), dcy = (float)((long)c.y1 - c.y0);
                                float clen = sqrt(dcx * dcx + dcy * dcy);
                                if (clen <= 0.0f || (dcx * tx + dcy * ty) > -0.5f * clen) continue;
                                float d0 = (float)((long)c.x0 - a.x0) * nx + (float)((long)c.y0 - a.y0) * ny;
                                float d1 = (float)((long)c.x1 - a.x0) * nx + (float)((long)c.y1 - a.y0) * ny;
                                float s_lo = 0.0f, s_hi = 1.0f, dd = d1 - d0;
                                if (fabs(dd) <= 1e-6f) { if (d0 <= 0.0f || d0 > (float)P.wide_nm) continue; }
                                else {
                                    float r0 = (0.0f - d0) / dd, r1 = ((float)P.wide_nm - d0) / dd;
                                    if (r0 > r1) { float tmp = r0; r0 = r1; r1 = tmp; }
                                    s_lo = max(s_lo, r0); s_hi = min(s_hi, r1);
                                    if (s_hi <= s_lo) continue;
                                }
                                float cp0 = (float)((long)c.x0 - a.x0) * tx + (float)((long)c.y0 - a.y0) * ty;
                                float cp1 = (float)((long)c.x1 - a.x0) * tx + (float)((long)c.y1 - a.y0) * ty;
                                float q0 = cp0 + s_lo * (cp1 - cp0), q1 = cp0 + s_hi * (cp1 - cp0);
                                float ov0 = max(0.0f, min(q0, q1)), ov1 = min(len, max(q0, q1));
                                if (ov1 <= ov0) continue;
                                if (ov0 <= 0.0f && ov1 >= len) return;
                                if ((ov1 - ov0) > (cached_blk_hi - cached_blk_lo)) { cached_blk_lo = ov0; cached_blk_hi = ov1; }
                                if (ov0 <= t && t < ov1) { block_end = max(block_end, ov1); if (block_end > p_hi) break; }
                            }
                        }
                    }
                    if (block_end >= 0.0f) { t = block_end + max(1e-2f, block_end * 1e-6f); continue; }
                    float win_lo = max(0.0f, t - (float)P.wide_nm - 2.0f);
                    float win_hi = min(len,  t + (float)P.wide_nm + 2.0f);
                    float sx0 = win_lo * tx, sy0 = win_lo * ty, sx1 = win_hi * tx, sy1 = win_hi * ty;
                    float qx0_r = min(min(sx0, sx1), min(sx0 + in_x, sx1 + in_x));
                    float qx1_r = max(max(sx0, sx1), max(sx0 + in_x, sx1 + in_x));
                    float qy0_r = min(min(sy0, sy1), min(sy0 + in_y, sy1 + in_y));
                    float qy1_r = max(max(sy0, sy1), max(sy0 + in_y, sy1 + in_y));
                    int wcx0 = max(0, m_floor_div((long)a.x0 + (long)floor(qx0_r) - P.ox, P.cell_nm));
                    int wcx1 = min(P.gx - 1, m_floor_div((long)a.x0 + (long)ceil(qx1_r) - P.ox, P.cell_nm));
                    int wcy0 = max(0, m_floor_div((long)a.y0 + (long)floor(qy0_r) - P.oy, P.cell_nm));
                    int wcy1 = min(P.gy - 1, m_floor_div((long)a.y0 + (long)ceil(qy1_r) - P.oy, P.cell_nm));
                    float run_lo = win_lo, run_hi = win_hi;
                    for (int wcy = wcy0; wcy <= wcy1 && block_end <= p_hi; ++wcy) {
                        for (int wcx = wcx0; wcx <= wcx1 && block_end <= p_hi; ++wcx) {
                            uint wcid = (uint)(wcy * P.gx + wcx);
                            for (uint wk = cell_off[wcid]; wk < cell_off[wcid + 1]; ++wk) {
                                Edge c = edges[cell_edges[wk]];
                                if (c.poly_id != a.poly_id) continue;
                                float dcx = (float)((long)c.x1 - c.x0), dcy = (float)((long)c.y1 - c.y0);
                                float clen = sqrt(dcx * dcx + dcy * dcy);
                                if (clen <= 0.0f || (dcx * tx + dcy * ty) > -0.5f * clen) continue;
                                float d0 = (float)((long)c.x0 - a.x0) * nx + (float)((long)c.y0 - a.y0) * ny;
                                float d1 = (float)((long)c.x1 - a.x0) * nx + (float)((long)c.y1 - a.y0) * ny;
                                float s_lo = 0.0f, s_hi = 1.0f, dd = d1 - d0;
                                if (fabs(dd) <= 1e-6f) { if (d0 <= 0.0f || d0 > (float)P.wide_nm) continue; }
                                else {
                                    float r0 = (0.0f - d0) / dd, r1 = ((float)P.wide_nm - d0) / dd;
                                    if (r0 > r1) { float tmp = r0; r0 = r1; r1 = tmp; }
                                    s_lo = max(s_lo, r0); s_hi = min(s_hi, r1);
                                    if (s_hi <= s_lo) continue;
                                }
                                float cp0 = (float)((long)c.x0 - a.x0) * tx + (float)((long)c.y0 - a.y0) * ty;
                                float cp1 = (float)((long)c.x1 - a.x0) * tx + (float)((long)c.y1 - a.y0) * ty;
                                float q0 = cp0 + s_lo * (cp1 - cp0), q1 = cp0 + s_hi * (cp1 - cp0);
                                float ov0 = max(0.0f, min(q0, q1)), ov1 = min(len, max(q0, q1));
                                if (ov1 <= ov0) continue;
                                if (ov0 <= 0.0f && ov1 >= len) return;
                                if ((ov1 - ov0) > (cached_blk_hi - cached_blk_lo)) {
                                    cached_blk_lo = ov0; cached_blk_hi = ov1;
                                }
                                if (ov0 <= t && t < ov1) {
                                    block_end = max(block_end, ov1);
                                    if (block_end > p_hi) break;
                                }
                                else if (ov1 <= t) run_lo = max(run_lo, ov1);
                                else run_hi = min(run_hi, ov0);
                            }
                        }
                    }
                    if (block_end >= 0.0f) { t = block_end + max(1e-2f, block_end * 1e-6f); continue; }
                    if (run_hi - run_lo > (float)P.wide_nm) {
                        Edge sub_a = a;
                        sub_a.x0 = (int)((long)a.x0 + (long)round(run_lo * tx));
                        sub_a.y0 = (int)((long)a.y0 + (long)round(run_lo * ty));
                        sub_a.x1 = (int)((long)a.x0 + (long)round(run_hi * tx));
                        sub_a.y1 = (int)((long)a.y0 + (long)round(run_hi * ty));
                        if (seg_seg_dist2_local(sub_a, b) < ws2) {
                            atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
                        }
                    } else if (run_hi > run_lo && (run_lo <= 1e-3f || run_hi >= len - 1e-3f)) {
                        Edge sub_a = a;
                        sub_a.x0 = (int)((long)a.x0 + (long)round(run_lo * tx));
                        sub_a.y0 = (int)((long)a.y0 + (long)round(run_lo * ty));
                        sub_a.x1 = (int)((long)a.x0 + (long)round(run_hi * tx));
                        sub_a.y1 = (int)((long)a.y0 + (long)round(run_hi * ty));
                        if (seg_seg_dist2_local(sub_a, b) < ws2) {
                            long sax0 = min(sub_a.x0, sub_a.x1), sax1 = max(sub_a.x0, sub_a.x1);
                            long say0 = min(sub_a.y0, sub_a.y1), say1 = max(sub_a.y0, sub_a.y1);
                            float sdax = (float)((long)sub_a.x1 - sub_a.x0), sday = (float)((long)sub_a.y1 - sub_a.y0);
                            int dummy_any = 0;
                            if (m_ws_check_short_wide(sub_a, b, ws2, sdax, sday, run_hi - run_lo, tx, ty, nx, ny,
                                                      sax0, sax1, say0, say1, edges, cell_off, cell_edges,
                                                      P.gx, P.gy, P.ox, P.oy, P.cell_nm, P.wide_nm, dummy_any)) {
                                atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
                            }
                        }
                    }
                    if (run_hi >= p_hi) { done = true; break; }
                    t = run_hi + max(1e-2f, run_hi * 1e-6f);
                }
                if (!done) { atomic_fetch_add_explicit(&out_vios[1], 1u, memory_order_relaxed); return; }
            }
        }
    }
}

// [4, 9, 15, 16] MIN_AREA / MAX_AREA / MIN_HOLE_AREA / EXACT_DIM (bit-exact 64-bit Shoelace!)
struct DeAreaPrm { uint n; int ox, oy; };
kernel void k_de_poly_area_accum(
    device const Edge* edges [[buffer(0)]], constant DeAreaPrm& P [[buffer(1)]],
    device atomic_uint* alo  [[buffer(2)]], device atomic_uint* ahi [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= P.n) return;
    Edge e = edges[i];
    long term = ((long)e.x0 - P.ox) * ((long)e.y1 - P.oy) - ((long)e.x1 - P.ox) * ((long)e.y0 - P.oy);
    if (term != 0L) m_atomic_add_i64(alo, ahi, e.poly_id, term);
}

kernel void k_de_hole_area_accum(
    device const Edge* edges [[buffer(0)]], device const uint* hid [[buffer(1)]],
    constant DeAreaPrm& P    [[buffer(2)]], device atomic_uint* alo [[buffer(3)]], device atomic_uint* ahi [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= P.n) return;
    uint h = hid[i];
    if (h == 0xFFFFFFFFu) return;
    Edge e = edges[i];
    long term = ((long)e.x0 - P.ox) * ((long)e.y1 - P.oy) - ((long)e.x1 - P.ox) * ((long)e.y0 - P.oy);
    if (term != 0L) m_atomic_add_i64(alo, ahi, h, term);
}

struct DeAreaChkPrm { uint n; int aux; long p1, p2, p3; };
kernel void k_de_poly_area_check(
    device const uint* alo [[buffer(0)]], device const uint* ahi [[buffer(1)]],
    constant DeAreaChkPrm& P [[buffer(2)]], device atomic_uint* out_vios [[buffer(3)]],
    uint p [[thread_position_in_grid]]
) {
    if (p >= P.n) return;
    long a2 = m_read_i64(alo, ahi, p);
    if (a2 < 0L) a2 = -a2;
    if (a2 > 0L && a2 < P.p1) atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed);
}

kernel void k_de_poly_max_area_check(
    device const uint* alo [[buffer(0)]], device const uint* ahi [[buffer(1)]],
    device const PolyBBox* pb [[buffer(2)]], constant DeAreaChkPrm& P [[buffer(3)]],
    device atomic_uint* out_vios [[buffer(4)]], uint p [[thread_position_in_grid]]
) {
    if (p >= P.n) return;
    long a2 = m_read_i64(alo, ahi, p);
    if (a2 < 0L) a2 = -a2;
    if (a2 <= P.p1) return;
    if (P.aux > 0) {
        PolyBBox b = pb[p];
        long mn = min((long)b.x1 - b.x0, (long)b.y1 - b.y0);
        if (mn <= (long)P.aux) return;
    }
    atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed);
}

kernel void k_de_exact_dim(
    device const uint* alo [[buffer(0)]], device const uint* ahi [[buffer(1)]],
    device const PolyBBox* pb [[buffer(2)]], constant DeAreaChkPrm& P [[buffer(3)]],
    device atomic_uint* out_vios [[buffer(4)]], uint p [[thread_position_in_grid]]
) {
    if (p >= P.n) return;
    PolyBBox b = pb[p];
    long w = (long)b.x1 - b.x0, h = (long)b.y1 - b.y0;
    long mn = min(w, h), mx = max(w, h);
    long a2 = m_read_i64(alo, ahi, p); if (a2 < 0L) a2 = -a2;
    bool is_rect = (w > 0L && h > 0L && a2 == 2L * w * h);
    if (P.p1 < 0L) { if (!is_rect) atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); }
    else if (P.p2 == 0L && P.p3 == 0L) { if (!is_rect || mn < P.p1) atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); }
    else if (P.p2 == P.p3) { if (!is_rect || mn != P.p1 || mx != P.p2) atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); }
    else { if (!is_rect || mn < P.p1 || mx < P.p2 || mx > P.p3) atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); }
}

// [10] MAX_WIDTH (Euclidean disk or L_inf square)
inline bool m_seg_hits_square(Edge e, long ref_x, long ref_y, float sx0, float sy0, float sx1, float sy1) {
    float x0 = (float)((long)e.x0 - ref_x), y0 = (float)((long)e.y0 - ref_y);
    float x1 = (float)((long)e.x1 - ref_x), y1 = (float)((long)e.y1 - ref_y);
    if (max(x0, x1) <= sx0 || min(x0, x1) >= sx1 || max(y0, y1) <= sy0 || min(y0, y1) >= sy1) return false;
    float dx = x1 - x0, dy = y1 - y0, t0 = 0.0f, t1 = 1.0f;
    float ps[4] = {-dx, dx, -dy, dy};
    float qs[4] = {x0 - sx0, sx1 - x0, y0 - sy0, sy1 - y0};
    for (int k = 0; k < 4; ++k) {
        if (fabs(ps[k]) <= 1e-6f) { if (qs[k] <= 0.0f) return false; }
        else {
            float r = qs[k] / ps[k];
            if (ps[k] < 0.0f) { if (r > t1) return false; if (r > t0) t0 = r; }
            else              { if (r < t0) return false; if (r < t1) t1 = r; }
        }
    }
    float elen = sqrt(dx * dx + dy * dy);
    return (t1 > t0) && ((t1 - t0) * elen > 1e-3f);
}

struct DeMwPrm { uint n_edges; int gx, gy, ox, oy, cell_nm, max_w_nm, linf_mode, nx_pts, ny_pts, step_nm; };

inline bool m_mw_check_witness(
    float px_rel, float py_rel, long rx, long ry, uint pi,
    device const Edge* edges, device const uint* cell_off, device const uint* cell_edges,
    constant DeMwPrm& P
) {
    float half_w = 0.5f * (float)P.max_w_nm + 0.25f, half_w2 = half_w * half_w;
    long px_abs = rx + (long)round(px_rel), py_abs = ry + (long)round(py_rel);
    int ccx = m_floor_div(px_abs - P.ox, P.cell_nm), ccy = m_floor_div(py_abs - P.oy, P.cell_nm);
    if (ccx < 0 || ccx >= P.gx || ccy < 0 || ccy >= P.gy) return false;
    {
        uint ccid = (uint)(ccy * P.gx + ccx);
        for (uint k = cell_off[ccid]; k < cell_off[ccid + 1]; ++k) {
            Edge b = edges[cell_edges[k]];
            if (b.poly_id != pi) continue;
            if (P.linf_mode) {
                if (m_seg_hits_square(b, rx, ry, px_rel - half_w, py_rel - half_w, px_rel + half_w, py_rel + half_w))
                    return false;
            } else {
                float cx_t, cy_t;
                if (pt_seg_closest_f(px_rel, py_rel, (float)((long)b.x0 - rx), (float)((long)b.y0 - ry),
                                     (float)((long)b.x1 - rx), (float)((long)b.y1 - ry), cx_t, cy_t) <= half_w2)
                    return false;
            }
        }
    }
    if (!m_de_pt_in_region(px_rel, py_rel, rx, ry, (int)pi, edges, cell_off, cell_edges, P.gx, P.gy, P.ox, P.oy, P.cell_nm))
        return false;
    long r_int = (P.max_w_nm + 2) / 2 + 1;
    int cx0 = max(0, m_floor_div(px_abs - r_int - P.ox, P.cell_nm));
    int cx1 = min(P.gx - 1, m_floor_div(px_abs + r_int - P.ox, P.cell_nm));
    int cy0 = max(0, m_floor_div(py_abs - r_int - P.oy, P.cell_nm));
    int cy1 = min(P.gy - 1, m_floor_div(py_abs + r_int - P.oy, P.cell_nm));
    for (int cy = cy0; cy <= cy1; ++cy) {
        for (int cx = cx0; cx <= cx1; ++cx) {
            if (cx == ccx && cy == ccy) continue;
            uint cid = (uint)(cy * P.gx + cx);
            for (uint k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
                Edge b = edges[cell_edges[k]];
                if (b.poly_id != pi) continue;
                if (P.linf_mode) {
                    if (m_seg_hits_square(b, rx, ry, px_rel - half_w, py_rel - half_w, px_rel + half_w, py_rel + half_w))
                        return false;
                } else {
                    float cx_t, cy_t;
                    if (pt_seg_closest_f(px_rel, py_rel, (float)((long)b.x0 - rx), (float)((long)b.y0 - ry),
                                         (float)((long)b.x1 - rx), (float)((long)b.y1 - ry), cx_t, cy_t) <= half_w2)
                        return false;
                }
            }
        }
    }
    return true;
}

// Pass 1 (O(E) threads): Exact vertex/edge-offset + pruned rectilinear pair witnesses!
kernel void k_de_max_width_edges(
    device const PolyBBox* pbbox  [[buffer(0)]],
    device const Edge* edges      [[buffer(1)]],
    device const uint* cell_off   [[buffer(2)]],
    device const uint* cell_edges [[buffer(3)]],
    constant DeMwPrm& P           [[buffer(4)]],
    device atomic_uint* out_vios  [[buffer(5)]],
    uint ei [[thread_position_in_grid]]
) {
    if (ei >= P.n_edges) return;
    Edge e = edges[ei];
    PolyBBox bb = pbbox[e.poly_id];
    if ((long)bb.x1 - bb.x0 <= P.max_w_nm || (long)bb.y1 - bb.y0 <= P.max_w_nm) return;
    float h = 0.5f * (float)P.max_w_nm + 0.5f;
    if (ei == 0 || edges[ei - 1].poly_id != e.poly_id) {
        float bcx_r = 0.5f * (float)((long)bb.x0 + (long)bb.x1 - 2L * (long)e.x0);
        float bcy_r = 0.5f * (float)((long)bb.y0 + (long)bb.y1 - 2L * (long)e.y0);
        if (m_mw_check_witness(bcx_r, bcy_r, (long)e.x0, (long)e.y0, e.poly_id, edges, cell_off, cell_edges, P)) {
            atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
        }
    }
    const float sx[4] = {1.0f, -1.0f, 1.0f, -1.0f};
    const float sy[4] = {1.0f, 1.0f, -1.0f, -1.0f};
    for (int k = 0; k < 4; ++k) {
        float px_r = sx[k] * h, py_r = sy[k] * h;
        long px_a = (long)e.x0 + (long)round(px_r), py_a = (long)e.y0 + (long)round(py_r);
        if (px_a > bb.x0 && px_a < bb.x1 && py_a > bb.y0 && py_a < bb.y1) {
            if (m_mw_check_witness(px_r, py_r, (long)e.x0, (long)e.y0, e.poly_id, edges, cell_off, cell_edges, P)) {
                atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
            }
        }
    }
    if (e.x0 == e.x1) {
        float cx_r = (e.y1 < e.y0) ? h : -h;
        long cx_a = (long)e.x0 + (long)round(cx_r);
        if (cx_a > bb.x0 && cx_a < bb.x1) {
            long ey0 = min(e.y0, e.y1), ey1 = max(e.y0, e.y1);
            float x_lo_r = (e.y1 < e.y0) ? 0.0f : -((float)P.max_w_nm + 0.5f);
            float x_hi_r = (e.y1 < e.y0) ? ((float)P.max_w_nm + 0.5f) : 0.0f;
            long x_lo_a = (long)e.x0 + (long)floor(x_lo_r), x_hi_a = (long)e.x0 + (long)ceil(x_hi_r);
            bool can_bound = true;
            if (P.linf_mode && ey1 - ey0 <= P.max_w_nm) {
                int rx0 = max(0, m_floor_div(x_lo_a - P.ox, P.cell_nm));
                int rx1 = min(P.gx - 1, m_floor_div(x_hi_a - P.ox, P.cell_nm));
                bool blk[2] = {false, false};
                float ys2_r[2] = {(float)(ey0 - (long)e.y0) + 0.25f, (float)(ey1 - (long)e.y0) - 0.25f};
                long ys2_a[2] = {ey0, ey1 - 1};
                for (int ep = 0; ep < 2; ++ep) {
                    int ry = m_floor_div(ys2_a[ep] - P.oy, P.cell_nm);
                    if (ry < 0 || ry >= P.gy) { blk[ep] = true; continue; }
                    for (int rx = rx0; rx <= rx1 && !blk[ep]; ++rx) {
                        uint rcid = (uint)(ry * P.gx + rx);
                        for (uint rk = cell_off[rcid]; rk < cell_off[rcid + 1]; ++rk) {
                            Edge c = edges[cell_edges[rk]];
                            if (c.poly_id != e.poly_id || c.y0 == c.y1) continue;
                            float cy0 = (float)((long)min(c.y0, c.y1) - e.y0), cy1 = (float)((long)max(c.y0, c.y1) - e.y0);
                            if (ys2_r[ep] < cy0 || ys2_r[ep] > cy1) continue;
                            float cx0f = (float)((long)c.x0 - e.x0), cx1f = (float)((long)c.x1 - e.x0);
                            float cy0f = (float)((long)c.y0 - e.y0), cy1f = (float)((long)c.y1 - e.y0);
                            float xh = (c.x0 == c.x1) ? cx0f : (cx0f + (ys2_r[ep] - cy0f) * (cx1f - cx0f) / (cy1f - cy0f));
                            if (xh > x_lo_r + 0.1f && xh < x_hi_r - 0.1f) { blk[ep] = true; break; }
                        }
                    }
                }
                if (blk[0] && blk[1]) can_bound = false;
            }
            if (can_bound) {
                int sx0 = max(0, m_floor_div(x_lo_a - P.ox, P.cell_nm));
                int sx1 = min(P.gx - 1, m_floor_div(x_hi_a - P.ox, P.cell_nm));
                int sy0 = max(0, m_floor_div(ey0 - (long)P.max_w_nm - 1L - P.oy, P.cell_nm));
                int sy1 = min(P.gy - 1, m_floor_div(ey1 + (long)P.max_w_nm + 1L - P.oy, P.cell_nm));
                for (int scy = sy0; scy <= sy1; ++scy) {
                    for (int scx = sx0; scx <= sx1; ++scx) {
                        uint scid = (uint)(scy * P.gx + scx);
                        for (uint sk = cell_off[scid]; sk < cell_off[scid + 1]; ++sk) {
                            Edge b = edges[cell_edges[sk]];
                            if (b.poly_id != e.poly_id || b.y0 != b.y1) continue;
                            if (max(b.x0, b.x1) <= x_lo_a || min(b.x0, b.x1) >= x_hi_a) continue;
                            if (scx > sx0 && (long)min(b.x0, b.x1) < (long)P.ox + (long)scx * (long)P.cell_nm) continue;
                            float cy_r = (float)((long)b.y0 - e.y0) + ((b.x1 > b.x0) ? h : -h);
                            long cy_a = (long)e.y0 + (long)round(cy_r);
                            if (cy_a > bb.y0 && cy_a < bb.y1 && cy_a >= ey0 - (long)h - 1 && cy_a <= ey1 + (long)h + 1) {
                                if (m_mw_check_witness(cx_r, cy_r, (long)e.x0, (long)e.y0, e.poly_id, edges, cell_off, cell_edges, P)) {
                                    atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    float vx = (float)((long)e.x1 - e.x0), vy = (float)((long)e.y1 - e.y0);
    float len = sqrt(vx * vx + vy * vy);
    if (len > 0.0f) {
        float nx = -vy / len, ny = vx / len;
        float mx_r = 0.5f * vx + nx * h, my_r = 0.5f * vy + ny * h;
        long mx_a = (long)e.x0 + (long)round(mx_r), my_a = (long)e.y0 + (long)round(my_r);
        if (mx_a > bb.x0 && mx_a < bb.x1 && my_a > bb.y0 && my_a < bb.y1) {
            if (m_mw_check_witness(mx_r, my_r, (long)e.x0, (long)e.y0, e.poly_id, edges, cell_off, cell_edges, P)) {
                atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
            }
        }
        if (P.linf_mode && e.x0 != e.x1 && e.y0 != e.y1) {
            float dnx = (nx >= 0.0f) ? h : -h, dny = (ny >= 0.0f) ? h : -h;
            float dmx_r = 0.5f * vx + dnx, dmy_r = 0.5f * vy + dny;
            long dmx_a = (long)e.x0 + (long)round(dmx_r), dmy_a = (long)e.y0 + (long)round(dmy_r);
            if (dmx_a > bb.x0 && dmx_a < bb.x1 && dmy_a > bb.y0 && dmy_a < bb.y1 &&
                m_mw_check_witness(dmx_r, dmy_r, (long)e.x0, (long)e.y0, e.poly_id, edges, cell_off, cell_edges, P)) {
                atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
            }
        }
    }
}

// Pass 2 (Uncapped 2D GPU tile grid across die): zero blind spots on open interiors!
kernel void k_de_max_width_grid(
    device const PolyBBox* pbbox  [[buffer(0)]],
    device const Edge* edges      [[buffer(1)]],
    device const uint* cell_off   [[buffer(2)]],
    device const uint* cell_edges [[buffer(3)]],
    constant DeMwPrm& P           [[buffer(4)]],
    device atomic_uint* out_vios  [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int ix = (int)gid.x, iy = (int)gid.y;
    if (ix >= P.nx_pts || iy >= P.ny_pts) return;
    if (atomic_load_explicit(out_vios, memory_order_relaxed) > 0u) return;
    long rx = (long)P.ox + (long)ix * (long)P.step_nm;
    long ry = (long)P.oy + (long)iy * (long)P.step_nm;
    float px_r = 0.5f * (float)P.step_nm, py_r = 0.5f * (float)P.step_nm;
    long dy_i = (long)floor(py_r), dx_i = (long)floor(px_r);
    long ry2 = ry + dy_i, rx2 = rx + dx_i;
    float py_f = (py_r - (float)dy_i) + 1.13e-3f, px_f = (px_r - (float)dx_i);
    int cy_mid = m_floor_div(ry2 + (long)floor(py_f) - P.oy, P.cell_nm);
    int cx_start = m_floor_div(rx2 - P.ox, P.cell_nm);
    if (cy_mid < 0 || cy_mid >= P.gy || cx_start >= P.gx) return;
    if (cx_start < 0) cx_start = 0;
    bool found = false, best_up = false; uint hit_poly = 0u; float best_dx = 1e30f;
    for (int cx = cx_start; cx < P.gx; ++cx) {
        uint cid = (uint)(cy_mid * P.gx + cx);
        for (uint k = cell_off[cid]; k < cell_off[cid + 1]; ++k) {
            Edge ed = edges[cell_edges[k]];
            if (ed.y0 == ed.y1) continue;
            float ey0 = (float)((long)ed.y0 - ry2), ey1 = (float)((long)ed.y1 - ry2);
            if (py_f < min(ey0, ey1) || py_f >= max(ey0, ey1)) continue;
            float ex0 = (float)((long)ed.x0 - rx2), ex1 = (float)((long)ed.x1 - rx2);
            float x_hit = (ed.x0 == ed.x1) ? ex0 : (ex0 + (py_f - ey0) * (ex1 - ex0) / (ey1 - ey0));
            float dx_hit = x_hit - px_f;
            if (dx_hit > 0.0f && dx_hit < best_dx) { best_dx = dx_hit; best_up = (ed.y1 > ed.y0); hit_poly = ed.poly_id; found = true; }
        }
        float cell_right_dx = (float)((long)P.ox + (long)(cx + 1) * (long)P.cell_nm - rx2) - px_f;
        if (found && best_dx <= cell_right_dx) break;
    }
    if (!found || !best_up) return;
    PolyBBox bb = pbbox[hit_poly];
    if ((long)bb.x1 - bb.x0 <= P.max_w_nm || (long)bb.y1 - bb.y0 <= P.max_w_nm) return;
    if (m_mw_check_witness(px_r, py_r, rx, ry, hit_poly, edges, cell_off, cell_edges, P)) {
        atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed);
    }
}

// [5, 17, 20, 21, 22, 23] Cross-layer kernels: SEPARATION, PROJECTION_SEP, OVERLAP_MIN, ENCLOSING_EDGE, NET_SEP
struct DePairPrm {
    uint na; int gxa, gya, oxa, oya, cell_a;
    int gxb, gyb, oxb, oyb, cell_b;
    int p1, p2, mode; // mode: 0=SEP, 1=PROJ_SEP, 2=OVERLAP_MIN, 3=ENC_EDGE, 4=SAME_NET_SEP, 5=DIFF_NET_SEP
};

kernel void k_de_pair_ops(
    device const Edge* ea   [[buffer(0)]], device const uint* oa [[buffer(1)]], device const uint* ca [[buffer(2)]],
    device const uint* na_p [[buffer(3)]],
    device const Edge* eb   [[buffer(4)]], device const uint* ob [[buffer(5)]], device const uint* cb [[buffer(6)]],
    device const uint* nb_p [[buffer(7)]],
    constant DePairPrm& P   [[buffer(8)]], device atomic_uint* out_vios [[buffer(9)]],
    uint ei [[thread_position_in_grid]]
) {
    if (ei >= P.na) return;
    Edge a = ea[ei];
    long ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1), ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    int cx0 = max(0, m_floor_div(ax0 - P.p1 - P.oxb, P.cell_b));
    int cx1 = min(P.gxb - 1, m_floor_div(ax1 + P.p1 - P.oxb, P.cell_b));
    int cy0 = max(0, m_floor_div(ay0 - P.p1 - P.oyb, P.cell_b));
    int cy1 = min(P.gyb - 1, m_floor_div(ay1 + P.p1 - P.oyb, P.cell_b));
    float d_lim2 = (float)((long)P.p1 * (long)P.p1);
    float dax = (float)((long)a.x1 - a.x0), day = (float)((long)a.y1 - a.y0);
    float la2 = dax * dax + day * day;
    uint net_a = (P.mode >= 4) ? na_p[a.poly_id] : 0u;

    for (int cy = cy0; cy <= cy1; ++cy) {
        for (int cx = cx0; cx <= cx1; ++cx) {
            uint cid = (uint)(cy * P.gxb + cx);
            for (uint k = ob[cid]; k < ob[cid + 1]; ++k) {
                Edge b = eb[cb[k]];
                if (P.mode >= 4) {
                    uint net_b = nb_p[b.poly_id];
                    bool same = (net_a != 0u && net_b != 0u && net_a == net_b);
                    if ((P.mode == 4) ? !same : same) continue;
                }
                long bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1), by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                long bdx = max(0L, max(ax0 - bx1, bx0 - ax1)), bdy = max(0L, max(ay0 - by1, by0 - ay1));
                if ((float)(bdx * bdx + bdy * bdy) >= d_lim2) continue;

                float dbx = (float)((long)b.x1 - b.x0), dby = (float)((long)b.y1 - b.y0);
                float lb2 = dbx * dbx + dby * dby;
                float pax, pay, pbx, pby;

                if (P.mode == 1) { // PROJECTION_SEP
                    if (la2 <= 0.0f || lb2 <= 0.0f) continue;
                    float cross = dax * dby - day * dbx;
                    if (cross * cross > 1e-10f * la2 * lb2 || dax * dbx + day * dby >= 0.0f) continue;
                    float tb0 = ((float)((long)b.x0 - a.x0) * dax + (float)((long)b.y0 - a.y0) * day) / la2;
                    float tb1 = ((float)((long)b.x1 - a.x0) * dax + (float)((long)b.y1 - a.y0) * day) / la2;
                    float ov0 = max(0.0f, min(tb0, tb1)), ov1 = min(1.0f, max(tb0, tb1));
                    if (ov1 <= ov0 + 1e-6f) continue;
                    float tm = 0.5f * (ov0 + ov1);
                    pax = tm * dax; pay = tm * day;
                    float sd2 = pt_seg_closest_f(pax, pay, (float)((long)b.x0 - a.x0), (float)((long)b.y0 - a.y0),
                                                 (float)((long)b.x1 - a.x0), (float)((long)b.y1 - a.y0), pbx, pby);
                    if (sd2 >= d_lim2) continue;
                    if (sd2 <= 0.0f) { atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return; }
                    if (P.p2) {
                        float vx = pbx - pax, vy = pby - pay;
                        if (vx * day + vy * (-dax) <= 0.0f) continue;
                        if (m_de_pt_in_region(0.5f*(pax+pbx), 0.5f*(pay+pby), a.x0, a.y0, (int)a.poly_id, ea, oa, ca, P.gxa, P.gya, P.oxa, P.oya, P.cell_a)) continue;
                        if (m_de_pt_in_region(0.5f*(pax+pbx), 0.5f*(pay+pby), a.x0, a.y0, (int)b.poly_id, eb, ob, cb, P.gxb, P.gyb, P.oxb, P.oyb, P.cell_b)) continue;
                    }
                    atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
                }

                float sd2 = seg_seg_closest_local(a, b, pax, pay, pbx, pby);
                if (sd2 >= d_lim2) continue;

                if (P.mode == 2) { // OVERLAP_MIN
                    if (sd2 <= 0.0f) continue;
                    float vx = pbx - pax, vy = pby - pay;
                    if (vx * (-day) + vy * dax <= 0.0f || (-vx) * (-dby) + (-vy) * dbx <= 0.0f) continue;
                    if (m_de_pt_in_region(0.5f*(pax+pbx), 0.5f*(pay+pby), a.x0, a.y0, (int)a.poly_id, ea, oa, ca, P.gxa, P.gya, P.oxa, P.oya, P.cell_a) &&
                        m_de_pt_in_region(0.5f*(pax+pbx), 0.5f*(pay+pby), a.x0, a.y0, (int)b.poly_id, eb, ob, cb, P.gxb, P.gyb, P.oxb, P.oyb, P.cell_b)) {
                        atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
                    }
                } else if (P.mode == 3) { // ENCLOSING_EDGE (a = Inner, b = Outer)
                    if (P.p2) {
                        float cross = dax * dby - day * dbx;
                        if (cross * cross > 1e-10f * la2 * lb2 || dax * dbx + day * dby <= 0.0f) continue;
                        float tb0 = ((float)((long)b.x0 - a.x0) * dax + (float)((long)b.y0 - a.y0) * day) / la2;
                        float tb1 = ((float)((long)b.x1 - a.x0) * dax + (float)((long)b.y1 - a.y0) * day) / la2;
                        if (min(1.0f, max(tb0, tb1)) <= max(0.0f, min(tb0, tb1)) + 1e-6f) continue;
                    }
                    if (sd2 <= 0.0f) {
                        float cross = dax * dby - day * dbx;
                        if (cross * cross > 1e-10f * la2 * lb2 || dax * dbx + day * dby <= 0.0f) continue;
                        float tb0 = ((float)((long)b.x0 - a.x0) * dax + (float)((long)b.y0 - a.y0) * day) / la2;
                        float tb1 = ((float)((long)b.x1 - a.x0) * dax + (float)((long)b.y1 - a.y0) * day) / la2;
                        if (min(1.0f, max(tb0, tb1)) > max(0.0f, min(tb0, tb1)) + 1e-6f) {
                            atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
                        }
                        continue;
                    }
                    float vx = pbx - pax, vy = pby - pay;
                    if (vx * day + vy * (-dax) <= 0.0f || (-vx) * (-dby) + (-vy) * dbx <= 0.0f) continue;
                    if (!m_de_pt_in_region(0.5f*(pax+pbx), 0.5f*(pay+pby), a.x0, a.y0, (int)a.poly_id, ea, oa, ca, P.gxa, P.gya, P.oxa, P.oya, P.cell_a) &&
                         m_de_pt_in_region(0.5f*(pax+pbx), 0.5f*(pay+pby), a.x0, a.y0, (int)b.poly_id, eb, ob, cb, P.gxb, P.gyb, P.oxb, P.oyb, P.cell_b)) {
                        atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
                    }
                } else { // SEPARATION / SAME_NET_SEP / DIFF_NET_SEP
                    if (P.p2) {
                        if (sd2 <= 0.0f) {
                            if (m_de_segs_intersect(a, b)) continue;
                            float cross = dax * dby - day * dbx;
                            if (cross * cross <= 1e-10f * la2 * lb2) {
                                if (dax * dbx + day * dby >= 0.0f) continue;
                                atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
                            }
                            float amx, amy, bmx, bmy;
                            m_edge_inward_mid(a, amx, amy);
                            m_edge_inward_mid(b, bmx, bmy);
                            float la = sqrt(la2), lb = sqrt(lb2);
                            float tax = dax / la, tay = day / la, tbx = dbx / lb, tby = dby / lb;
                            float sa = ((pax * tax + pay * tay) < 0.5f * la) ? 1.0f : -1.0f;
                            float sb = (((pax - (float)((long)b.x0 - a.x0)) * tbx + (pay - (float)((long)b.y0 - a.y0)) * tby) < 0.5f * lb) ? 1.0f : -1.0f;
                            float st_a = min(0.25f, 0.25f * la), st_b = min(0.25f, 0.25f * lb);
                            float lax = pax + sa * st_a * tax - 0.1f * tay, lay = pay + sa * st_a * tay + 0.1f * tax;
                            float lbx = pax + sb * st_b * tbx - 0.1f * tby, lby = pay + sb * st_b * tby + 0.1f * tbx;
                            if (m_de_pt_in_region(amx, amy, a.x0, a.y0, (int)b.poly_id, eb, ob, cb, P.gxb, P.gyb, P.oxb, P.oyb, P.cell_b) ||
                                m_de_pt_in_region(bmx, bmy, b.x0, b.y0, (int)a.poly_id, ea, oa, ca, P.gxa, P.gya, P.oxa, P.oya, P.cell_a) ||
                                m_de_pt_in_region(lax, lay, a.x0, a.y0, (int)b.poly_id, eb, ob, cb, P.gxb, P.gyb, P.oxb, P.oyb, P.cell_b) ||
                                m_de_pt_in_region(lbx, lby, a.x0, a.y0, (int)a.poly_id, ea, oa, ca, P.gxa, P.gya, P.oxa, P.oya, P.cell_a)) continue;
                            atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
                        }
                        float vx = pbx - pax, vy = pby - pay;
                        if (vx * day + vy * (-dax) <= 0.0f || (-vx) * dby + (-vy) * (-dbx) <= 0.0f) continue;
                        if (m_de_pt_in_region(0.5f*(pax+pbx), 0.5f*(pay+pby), a.x0, a.y0, (int)a.poly_id, ea, oa, ca, P.gxa, P.gya, P.oxa, P.oya, P.cell_a)) continue;
                        if (m_de_pt_in_region(0.5f*(pax+pbx), 0.5f*(pay+pby), a.x0, a.y0, (int)b.poly_id, eb, ob, cb, P.gxb, P.gyb, P.oxb, P.oyb, P.cell_b)) continue;
                    }
                    atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
                }
            }
        }
    }
}

// [6, 7] ENCLOSING + FORBIDDEN_OVERLAP
struct DeEncPrm { uint na; int gx, gy, ox, oy, cell_nm, p1, p2, mode; };
kernel void k_de_enc_forbid(
    device const Edge* ea   [[buffer(0)]],
    device const Edge* eb   [[buffer(1)]], device const uint* ob [[buffer(2)]], device const uint* cb [[buffer(3)]],
    constant DeEncPrm& P    [[buffer(4)]], device atomic_uint* out_vios [[buffer(5)]],
    uint ei [[thread_position_in_grid]]
) {
    if (ei >= P.na) return;
    Edge a = ea[ei];
    if (P.mode == 2) { // outer_hole_in_inner
        if ((a.flags & 1u) == 0u) return;
        float mx = 0.5f * (float)((long)a.x1 - a.x0), my = 0.5f * (float)((long)a.y1 - a.y0);
        if (m_de_pt_in_region(mx, my, a.x0, a.y0, -1, eb, ob, cb, P.gx, P.gy, P.ox, P.oy, P.cell_nm))
            atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed);
        return;
    }
    float mx, my;
    m_edge_inward_mid(a, mx, my);
    bool in_b = m_de_pt_in_region(mx, my, a.x0, a.y0, -1, eb, ob, cb, P.gx, P.gy, P.ox, P.oy, P.cell_nm);
    if (P.mode == 0 && !in_b) { atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return; }
    if (P.mode == 1 &&  in_b) { atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return; }

    long ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1), ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    long rad = (P.mode == 0) ? max(1L, (long)max(P.p1, P.p2)) : 0L;
    int cx0 = max(0, m_floor_div(ax0 - rad - P.ox, P.cell_nm));
    int cx1 = min(P.gx - 1, m_floor_div(ax1 + rad - P.ox, P.cell_nm));
    int cy0 = max(0, m_floor_div(ay0 - rad - P.oy, P.cell_nm));
    int cy1 = min(P.gy - 1, m_floor_div(ay1 + rad - P.oy, P.cell_nm));
    long me2 = (long)P.p1 * (long)P.p1;
    for (int cy = cy0; cy <= cy1; ++cy) {
        for (int cx = cx0; cx <= cx1; ++cx) {
            uint cid = (uint)(cy * P.gx + cx);
            for (uint k = ob[cid]; k < ob[cid + 1]; ++k) {
                Edge b = eb[cb[k]];
                if (m_de_segs_intersect(a, b)) { atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return; }
                if (P.mode == 0 && P.p1 > 0) {
                    long bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1), by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                    long bdx = max(0L, max(ax0 - bx1, bx0 - ax1)), bdy = max(0L, max(ay0 - by1, by0 - ay1));
                    if (bdx * bdx + bdy * bdy >= me2) continue;
                    if ((a.dir <= 3 && b.dir <= 3) || seg_seg_dist2_local(a, b) < (float)me2) {
                        atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
                    }
                }
            }
        }
    }
}

struct DeNetForbPrm { uint na; int gx, gy, ox, oy, cell_nm, want_same; };
kernel void k_de_net_forbid(
    device const Edge* ea   [[buffer(0)]], device const uint* na_p [[buffer(1)]],
    device const Edge* eb   [[buffer(2)]], device const uint* nb_p [[buffer(3)]],
    device const uint* ob   [[buffer(4)]], device const uint* cb   [[buffer(5)]],
    constant DeNetForbPrm& P [[buffer(6)]], device atomic_uint* out_vios [[buffer(7)]],
    uint ei [[thread_position_in_grid]]
) {
    if (ei >= P.na) return;
    Edge a = ea[ei];
    uint net_a = na_p[a.poly_id];
    float mx, my;
    m_edge_inward_mid(a, mx, my);
    uint hit_pid = 0u;
    if (m_de_pt_in_region_hit(mx, my, a.x0, a.y0, eb, ob, cb, P.gx, P.gy, P.ox, P.oy, P.cell_nm, hit_pid)) {
        uint net_b = nb_p[hit_pid];
        bool same = (net_a != 0u && net_b != 0u && net_a == net_b);
        if (P.want_same ? same : !same) { atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return; }
    }
    long ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1), ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    int cx0 = max(0, m_floor_div(ax0 - P.ox, P.cell_nm));
    int cx1 = min(P.gx - 1, m_floor_div(ax1 - P.ox, P.cell_nm));
    int cy0 = max(0, m_floor_div(ay0 - P.oy, P.cell_nm));
    int cy1 = min(P.gy - 1, m_floor_div(ay1 - P.oy, P.cell_nm));
    for (int cy = cy0; cy <= cy1; ++cy) {
        for (int cx = cx0; cx <= cx1; ++cx) {
            uint cid = (uint)(cy * P.gx + cx);
            for (uint k = ob[cid]; k < ob[cid + 1]; ++k) {
                Edge b = eb[cb[k]];
                uint net_b = nb_p[b.poly_id];
                bool same = (net_a != 0u && net_b != 0u && net_a == net_b);
                if (P.want_same ? !same : same) continue;
                if (m_de_segs_intersect(a, b)) { atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return; }
            }
        }
    }
}

inline bool m_via_check_4x4_axis(
    bool transpose, ViaBox a, device const ViaBox* vias,
    thread const uint* q, int qt, thread const uint* tight_nbrs, int n_tight,
    int exact_nm, long link_gap
) {
    int row_v0[32], row_v1[32];
    int run_u0[32][4], run_u1[32][4];
    int row_rcnt[32];
    int n_rows = 0, max_rh = exact_nm + exact_nm / 2;
    for (int t = 0; t < qt; ++t) {
        ViaBox vb = vias[q[t]];
        int v0 = transpose ? vb.x0 : vb.y0, v1 = transpose ? vb.x1 : vb.y1;
        int ri = -1;
        for (int r = 0; r < n_rows; ++r) {
            if (!(v1 < row_v0[r] || v0 > row_v1[r]) &&
                (max(row_v1[r], v1) - min(row_v0[r], v0) <= max_rh)) { ri = r; break; }
        }
        if (ri < 0 && n_rows < 32) { row_v0[n_rows] = v0; row_v1[n_rows] = v1; n_rows++; }
        else if (ri >= 0) { row_v0[ri] = min(row_v0[ri], v0); row_v1[ri] = max(row_v1[ri], v1); }
    }
    if (n_rows < 4) return false;
    for (int r1 = 0; r1 < n_rows - 1; ++r1)
        for (int r2 = r1 + 1; r2 < n_rows; ++r2)
            if (row_v0[r2] < row_v0[r1]) {
                int tv0 = row_v0[r1]; row_v0[r1] = row_v0[r2]; row_v0[r2] = tv0;
                int tv1 = row_v1[r1]; row_v1[r1] = row_v1[r2]; row_v1[r2] = tv1;
            }
    for (int r = 0; r < n_rows; ++r) {
        row_rcnt[r] = 0;
        int us0[64], us1[64], cnt = 0;
        for (int t = 0; t < qt; ++t) {
            ViaBox vb = vias[q[t]];
            int v0 = transpose ? vb.x0 : vb.y0, v1 = transpose ? vb.x1 : vb.y1;
            if (!(v1 < row_v0[r] || v0 > row_v1[r])) {
                us0[cnt] = transpose ? vb.y0 : vb.x0;
                us1[cnt] = transpose ? vb.y1 : vb.x1;
                cnt++;
            }
        }
        if (cnt < 4) continue;
        for (int p = 0; p < cnt - 1; ++p)
            for (int q2 = p + 1; q2 < cnt; ++q2)
                if (us0[q2] < us0[p]) {
                    int t0 = us0[p]; us0[p] = us0[q2]; us0[q2] = t0;
                    int t1 = us1[p]; us1[p] = us1[q2]; us1[q2] = t1;
                }
        int run_start = 0, run_len = 1, cur_max_u1 = us1[0];
        for (int p = 1; p < cnt; ++p) {
            if ((long)us0[p] - cur_max_u1 <= link_gap) {
                run_len++;
                if (us1[p] > cur_max_u1) cur_max_u1 = us1[p];
            } else {
                if (run_len >= 4 && row_rcnt[r] < 4) {
                    int rc = row_rcnt[r]++;
                    run_u0[r][rc] = us0[run_start]; run_u1[r][rc] = cur_max_u1;
                }
                run_start = p; run_len = 1; cur_max_u1 = us1[p];
            }
        }
        if (run_len >= 4 && row_rcnt[r] < 4) {
            int rc = row_rcnt[r]++;
            run_u0[r][rc] = us0[run_start]; run_u1[r][rc] = cur_max_u1;
        }
    }
    int au0 = transpose ? a.y0 : a.x0, au1 = transpose ? a.y1 : a.x1;
    int av0 = transpose ? a.x0 : a.y0, av1 = transpose ? a.x1 : a.y1;
    for (int r0 = 0; r0 + 3 < n_rows; ++r0) {
        if (row_rcnt[r0] == 0 || row_rcnt[r0 + 1] == 0 || row_rcnt[r0 + 2] == 0 || row_rcnt[r0 + 3] == 0) continue;
        bool vgaps_ok = true;
        for (int d = 0; d < 3; ++d) {
            if ((long)row_v0[r0 + d + 1] - row_v1[r0 + d] > link_gap) { vgaps_ok = false; break; }
        }
        if (!vgaps_ok) continue;
        for (int k0 = 0; k0 < row_rcnt[r0]; ++k0) {
            for (int k1 = 0; k1 < row_rcnt[r0 + 1]; ++k1) {
                if ((long)min(run_u1[r0][k0], run_u1[r0 + 1][k1]) - max(run_u0[r0][k0], run_u0[r0 + 1][k1]) < (long)exact_nm * 2L) continue;
                for (int k2 = 0; k2 < row_rcnt[r0 + 2]; ++k2) {
                    if ((long)min(run_u1[r0 + 1][k1], run_u1[r0 + 2][k2]) - max(run_u0[r0 + 1][k1], run_u0[r0 + 2][k2]) < (long)exact_nm * 2L) continue;
                    for (int k3 = 0; k3 < row_rcnt[r0 + 3]; ++k3) {
                        if ((long)min(run_u1[r0 + 2][k2], run_u1[r0 + 3][k3]) - max(run_u0[r0 + 2][k2], run_u0[r0 + 3][k3]) < (long)exact_nm * 2L) continue;
                        int ks[4] = {k0, k1, k2, k3};
                        bool a_in = false;
                        for (int d = 0; d < 4; ++d) {
                            int rr = r0 + d, kk = ks[d];
                            if (!(av1 < row_v0[rr] || av0 > row_v1[rr]) && au0 >= run_u0[rr][kk] && au1 <= run_u1[rr][kk]) { a_in = true; break; }
                        }
                        if (!a_in) continue;
                        for (int ti = 0; ti < n_tight; ++ti) {
                            ViaBox tb = vias[tight_nbrs[ti]];
                            int tu0 = transpose ? tb.y0 : tb.x0, tu1 = transpose ? tb.y1 : tb.x1;
                            int tv0 = transpose ? tb.x0 : tb.y0, tv1 = transpose ? tb.x1 : tb.y1;
                            for (int d = 0; d < 4; ++d) {
                                int rr = r0 + d, kk = ks[d];
                                if (!(tv1 < row_v0[rr] || tv0 > row_v1[rr]) && tu0 >= run_u0[rr][kk] && tu1 <= run_u1[rr][kk]) return true;
                            }
                        }
                    }
                }
            }
        }
    }
    return false;
}

// [8] VIA_ARRAY (exact cut size + base spacing + symmetric 4-way BFS >=4x4 array!)
struct DeViaPrm { uint n; int gx, gy, ox, oy, cell_nm, exact_nm, min_s_nm, arr_s_nm, max_w, max_h; };
kernel void k_de_via_array(
    device const ViaBox* vias [[buffer(0)]], device const uint* off [[buffer(1)]], device const uint* idx [[buffer(2)]],
    constant DeViaPrm& P      [[buffer(3)]], device atomic_uint* out_vios [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= P.n) return;
    ViaBox a = vias[i];
    long w = (long)a.x1 - a.x0, h = (long)a.y1 - a.y0;
    uint vios = (w != P.exact_nm || h != P.exact_nm) ? 1u : 0u;
    int rad = max(P.min_s_nm, P.arr_s_nm);
    int cx0 = max(0, m_floor_div((long)a.x0 - rad - P.max_w - P.ox, P.cell_nm));
    int cx1 = min(P.gx - 1, m_floor_div((long)a.x1 + rad - P.ox, P.cell_nm));
    int cy0 = max(0, m_floor_div((long)a.y0 - rad - P.max_h - P.oy, P.cell_nm));
    int cy1 = min(P.gy - 1, m_floor_div((long)a.y1 + rad - P.oy, P.cell_nm));
    long ms2 = (long)P.min_s_nm * P.min_s_nm, as2 = (long)P.arr_s_nm * P.arr_s_nm;
    uint tight_nbrs[16];
    int n_tight = 0;
    for (int cy = cy0; cy <= cy1; ++cy) {
        for (int cx = cx0; cx <= cx1; ++cx) {
            uint cid = (uint)(cy * P.gx + cx);
            for (uint k = off[cid]; k < off[cid + 1]; ++k) {
                uint j = idx[k];
                if (j == i) continue;
                ViaBox b = vias[j];
                long dx = max(0L, max((long)a.x0 - b.x1, (long)b.x0 - a.x1));
                long dy = max(0L, max((long)a.y0 - b.y1, (long)b.y0 - a.y1));
                long d2 = dx * dx + dy * dy;
                if (j > i && d2 < ms2) vios++;
                if (d2 >= ms2 && d2 < as2) { if (n_tight < 16) tight_nbrs[n_tight++] = j; }
            }
        }
    }
    if (n_tight > 0 && P.arr_s_nm > P.min_s_nm) {
        long link_gap = P.arr_s_nm, lg2 = as2;
        uint q[64];
        int qh = 0, qt = 0;
        q[qt++] = i;
        bool arr = false;
        while (qh < qt && qt < 64) {
            ViaBox cur = vias[q[qh++]];
            int wx0 = max(0, m_floor_div((long)cur.x0 - P.arr_s_nm - P.max_w - P.ox, P.cell_nm));
            int wx1 = min(P.gx - 1, m_floor_div((long)cur.x1 + P.arr_s_nm - P.ox, P.cell_nm));
            int wy0 = max(0, m_floor_div((long)cur.y0 - P.arr_s_nm - P.max_h - P.oy, P.cell_nm));
            int wy1 = min(P.gy - 1, m_floor_div((long)cur.y1 + P.arr_s_nm - P.oy, P.cell_nm));
            for (int cy = wy0; cy <= wy1 && qt < 64; ++cy) {
                for (int cx = wx0; cx <= wx1 && qt < 64; ++cx) {
                    uint cid = (uint)(cy * P.gx + cx);
                    for (uint k = off[cid]; k < off[cid + 1] && qt < 64; ++k) {
                        uint j = idx[k];
                        bool seen = false;
                        for (int t = 0; t < qt; ++t) if (q[t] == j) { seen = true; break; }
                        if (seen) continue;
                        ViaBox b = vias[j];
                        long dx = max(0L, max((long)cur.x0 - b.x1, (long)b.x0 - cur.x1));
                        long dy = max(0L, max((long)cur.y0 - b.y1, (long)b.y0 - cur.y1));
                        if (dx * dx + dy * dy <= lg2) q[qt++] = j;
                    }
                }
            }
        }
        if (qt >= 16) {
            arr = m_via_check_4x4_axis(false, a, vias, q, qt, tight_nbrs, n_tight, P.exact_nm, link_gap) ||
                  m_via_check_4x4_axis(true,  a, vias, q, qt, tight_nbrs, n_tight, P.exact_nm, link_gap);
        }
        if (arr) vios++;
    }
    if (vios) atomic_fetch_add_explicit(out_vios, vios, memory_order_relaxed);
}

// [11] MAX_TAP_DIST (continuous 1D interval sweep + 32-bit well isolation)
inline bool m_tap_cover(float tx, float ty, float len, Edge a, Edge b, float R, thread float& lo, thread float& hi) {
    lo = 1e30f; hi = -1e30f;
    float R2 = R * R;
    float bx[2] = {(float)((long)b.x0 - a.x0), (float)((long)b.x1 - a.x0)};
    float by[2] = {(float)((long)b.y0 - a.y0), (float)((long)b.y1 - a.y0)};
    for (int k = 0; k < 2; ++k) {
        float dx = -bx[k], dy = -by[k];
        float B = dx * tx + dy * ty, C = dx * dx + dy * dy - R2, disc = B * B - C;
        if (disc >= 0.0f) {
            float sd = sqrt(disc);
            float t0 = max(0.0f, -B - sd), t1 = min(len, -B + sd);
            if (t1 >= t0) { lo = min(lo, t0); hi = max(hi, t1); }
        }
    }
    float dbx = bx[1] - bx[0], dby = by[1] - by[0];
    float blen = sqrt(dbx * dbx + dby * dby);
    if (blen > 0.0f) {
        float ux = dbx / blen, uy = dby / blen, vx = -uy, vy = ux;
        float u0 = (-bx[0]) * ux + (-by[0]) * uy, du = tx * ux + ty * uy;
        float v0 = (-bx[0]) * vx + (-by[0]) * vy, dv = tx * vx + ty * vy;
        float t0 = 0.0f, t1 = len;
        bool ok = true;
        if (fabs(du) <= 1e-6f) { if (u0 < 0.0f || u0 > blen) ok = false; }
        else { float r0 = -u0 / du, r1 = (blen - u0) / du; if (r0 > r1) { float tmp=r0; r0=r1; r1=tmp; } t0 = max(t0, r0); t1 = min(t1, r1); }
        if (ok) {
            if (fabs(dv) <= 1e-6f) { if (v0 < -R || v0 > R) ok = false; }
            else { float r0 = (-R - v0) / dv, r1 = (R - v0) / dv; if (r0 > r1) { float tmp=r0; r0=r1; r1=tmp; } t0 = max(t0, r0); t1 = min(t1, r1); }
        }
        if (ok && t1 >= t0) { lo = min(lo, t0); hi = max(hi, t1); }
    }
    return hi >= lo;
}

struct DeTapPrm { uint na; int gx, gy, ox, oy, cell_nm, max_dist_nm; };
kernel void k_de_max_tap_dist(
    device const Edge* ea   [[buffer(0)]], device const uint* na_p [[buffer(1)]],
    device const Edge* eb   [[buffer(2)]], device const uint* nb_p [[buffer(3)]],
    device const uint* ob   [[buffer(4)]], device const uint* cb   [[buffer(5)]],
    constant DeTapPrm& P    [[buffer(6)]], device atomic_uint* out_vios [[buffer(7)]],
    uint ei [[thread_position_in_grid]]
) {
    if (ei >= P.na) return;
    Edge a = ea[ei];
    uint wa = na_p[a.poly_id];
    float dax = (float)((long)a.x1 - a.x0), day = (float)((long)a.y1 - a.y0);
    float len = sqrt(dax * dax + day * day);
    if (len <= 0.0f) return;
    float tx = dax / len, ty = day / len, R = (float)P.max_dist_nm, cov = 0.0f;
    for (int iter = 0; iter < 65536 && cov < len - 0.25f; ++iter) {
        long px = a.x0 + (long)round(cov * tx), py = a.y0 + (long)round(cov * ty);
        int cx0 = max(0, m_floor_div(px - P.max_dist_nm - P.ox, P.cell_nm));
        int cx1 = min(P.gx - 1, m_floor_div(px + P.max_dist_nm - P.ox, P.cell_nm));
        int cy0 = max(0, m_floor_div(py - P.max_dist_nm - P.oy, P.cell_nm));
        int cy1 = min(P.gy - 1, m_floor_div(py + P.max_dist_nm - P.oy, P.cell_nm));
        float best = cov;
        for (int cy = cy0; cy <= cy1; ++cy) {
            for (int cx = cx0; cx <= cx1; ++cx) {
                uint cid = (uint)(cy * P.gx + cx);
                for (uint k = ob[cid]; k < ob[cid + 1]; ++k) {
                    Edge b = eb[cb[k]];
                    uint wb = nb_p[b.poly_id];
                    if (wa != 0u && wb != wa) continue;
                    // Compute exact local interval relative to current integer position (px, py)
                    // so FP32 precision is ALWAYS < 0.01 nm even on 5 mm edges (never 7 nm drift!)
                    float rem = len - cov;
                    Edge a_loc = a; a_loc.x0 = (int)px; a_loc.y0 = (int)py;
                    float llo, lhi;
                    if (m_tap_cover(tx, ty, rem + 1.0f, a_loc, b, R, llo, lhi) && llo <= 0.25f) {
                        float reach = min(len, cov + lhi);
                        if (reach > best) best = reach;
                    }
                }
            }
        }
        if (best <= cov + 0.25f) { atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return; }
        cov = best;
    }
    if (cov < len - 0.25f) atomic_fetch_add_explicit(&out_vios[1], 1u, memory_order_relaxed);
}

kernel void k_de_max_tap_poly_edges(
    device const Edge* ea   [[buffer(0)]], device const uint* na_p [[buffer(1)]],
    device const Edge* eb   [[buffer(2)]], device const uint* nb_p [[buffer(3)]],
    device const uint* ob   [[buffer(4)]], device const uint* cb   [[buffer(5)]],
    constant DeTapPrm& P    [[buffer(6)]], device atomic_uint* poly_ok [[buffer(7)]],
    uint ei [[thread_position_in_grid]]
) {
    if (ei >= P.na) return;
    Edge a = ea[ei];
    if (atomic_load_explicit(&poly_ok[a.poly_id], memory_order_relaxed) != 0u) return;
    uint wa = na_p[a.poly_id];
    long ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1), ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    int cx0 = max(0, m_floor_div(ax0 - P.max_dist_nm - P.ox, P.cell_nm));
    int cx1 = min(P.gx - 1, m_floor_div(ax1 + P.max_dist_nm - P.ox, P.cell_nm));
    int cy0 = max(0, m_floor_div(ay0 - P.max_dist_nm - P.oy, P.cell_nm));
    int cy1 = min(P.gy - 1, m_floor_div(ay1 + P.max_dist_nm - P.oy, P.cell_nm));
    float R2 = (float)P.max_dist_nm * (float)P.max_dist_nm;
    for (int cy = cy0; cy <= cy1; ++cy) {
        for (int cx = cx0; cx <= cx1; ++cx) {
            uint cid = (uint)(cy * P.gx + cx);
            for (uint k = ob[cid]; k < ob[cid + 1]; ++k) {
                Edge b = eb[cb[k]];
                if (nb_p[b.poly_id] != wa) continue;
                long bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1), by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                long dx = max(0L, max(ax0 - bx1, bx0 - ax1)), dy = max(0L, max(ay0 - by1, by0 - ay1));
                if ((float)(dx * dx + dy * dy) > R2) continue;
                if (seg_seg_dist2_local(a, b) <= R2) { atomic_store_explicit(&poly_ok[a.poly_id], 1u, memory_order_relaxed); return; }
            }
        }
    }
    if (atomic_load_explicit(&poly_ok[a.poly_id], memory_order_relaxed) == 0u) {
        float amx, amy;
        m_edge_inward_mid(a, amx, amy);
        uint hit_b = 0u;
        if (m_de_pt_in_region_hit(amx, amy, a.x0, a.y0, eb, ob, cb, P.gx, P.gy, P.ox, P.oy, P.cell_nm, hit_b)) {
            if (wa == nb_p[hit_b]) atomic_store_explicit(&poly_ok[a.poly_id], 1u, memory_order_relaxed);
        }
    }
}

kernel void k_de_max_tap_poly_inside(
    device const Edge* eb   [[buffer(0)]], device const uint* nb_p [[buffer(1)]],
    device const Edge* ea   [[buffer(2)]], device const uint* na_p [[buffer(3)]],
    device const uint* oa   [[buffer(4)]], device const uint* ca   [[buffer(5)]],
    constant DeTapPrm& P    [[buffer(6)]], device atomic_uint* poly_ok [[buffer(7)]],
    uint ei [[thread_position_in_grid]]
) {
    if (ei >= P.na) return;
    Edge b = eb[ei];
    float mx, my;
    m_edge_inward_mid(b, mx, my);
    uint hit_pid = 0u;
    if (m_de_pt_in_region_hit(mx, my, b.x0, b.y0, ea, oa, ca, P.gx, P.gy, P.ox, P.oy, P.cell_nm, hit_pid)) {
        uint wa = na_p[hit_pid], wb = nb_p[b.poly_id];
        if (wa == wb) atomic_store_explicit(&poly_ok[hit_pid], 1u, memory_order_relaxed);
    }
}

kernel void k_de_max_tap_poly_count(
    device const uint* poly_ok [[buffer(0)]], constant uint& n_polys [[buffer(1)]],
    device atomic_uint* out_vios [[buffer(2)]], uint p [[thread_position_in_grid]]
) {
    if (p < n_polys && poly_ok[p] == 0u) atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed);
}

struct DeTapIntPrm { uint npa; int gxa, gya, oxa, oya, ca, gxb, gyb, oxb, oyb, cb, max_dist_nm; };
inline bool m_tap_int_pt_ok(
    long x, long y, uint pi, uint wa, float R2,
    device const Edge* ea, device const uint* oa, device const uint* cea,
    device const Edge* eb, device const uint* nb_p, device const uint* ob, device const uint* ceb,
    constant DeTapIntPrm& P
) {
    if (!m_de_pt_in_region(0.0f, 0.0f, x, y, (int)pi, ea, oa, cea, P.gxa, P.gya, P.oxa, P.oya, P.ca)) return true;
    int cx0 = max(0, m_floor_div(x - P.max_dist_nm - P.oxb, P.cb));
    int cx1 = min(P.gxb - 1, m_floor_div(x + P.max_dist_nm - P.oxb, P.cb));
    int cy0 = max(0, m_floor_div(y - P.max_dist_nm - P.oyb, P.cb));
    int cy1 = min(P.gyb - 1, m_floor_div(y + P.max_dist_nm - P.oyb, P.cb));
    for (int cy = cy0; cy <= cy1; ++cy) {
        for (int cx = cx0; cx <= cx1; ++cx) {
            uint cid = (uint)(cy * P.gxb + cx);
            for (uint k = ob[cid]; k < ob[cid + 1]; ++k) {
                Edge b = eb[ceb[k]];
                if (wa != 0u && nb_p[b.poly_id] != wa) continue;
                float cx_t, cy_t;
                if (pt_seg_closest_f(0.0f, 0.0f, (float)((long)b.x0 - x), (float)((long)b.y0 - y),
                                     (float)((long)b.x1 - x), (float)((long)b.y1 - y), cx_t, cy_t) <= R2) return true;
            }
        }
    }
    return false;
}
kernel void k_de_max_tap_dist_interior(
    device const PolyBBox* pba [[buffer(0)]], device const uint* na_p [[buffer(1)]],
    device const Edge* ea      [[buffer(2)]], device const uint* oa   [[buffer(3)]], device const uint* cea [[buffer(4)]],
    device const Edge* eb      [[buffer(5)]], device const uint* nb_p [[buffer(6)]],
    device const uint* ob      [[buffer(7)]], device const uint* ceb  [[buffer(8)]],
    constant DeTapIntPrm& P    [[buffer(9)]], device atomic_uint* out_vios [[buffer(10)]],
    uint pi [[thread_position_in_grid]]
) {
    if (pi >= P.npa) return;
    PolyBBox bb = pba[pi];
    if (bb.x1 <= bb.x0 || bb.y1 <= bb.y0) return;
    uint wa = na_p[pi];
    float R2 = (float)P.max_dist_nm * (float)P.max_dist_nm;
    // Always probe exact bbox center (catches 30um square w/ 5.5um external tap ring immediately!)
    if (!m_tap_int_pt_ok(((long)bb.x0 + bb.x1) / 2L, ((long)bb.y0 + bb.y1) / 2L, pi, wa, R2, ea, oa, cea, eb, nb_p, ob, ceb, P)) {
        atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
    }
    long bw = (long)bb.x1 - bb.x0, bh = (long)bb.y1 - bb.y0;
    if (bw <= 2000L && bh <= 2000L) return;
    long step = min(2000L, max(500L, (long)P.max_dist_nm / 8));
    for (long y = (long)bb.y0 + step / 2; y < bb.y1; y += step) {
        for (long x = (long)bb.x0 + step / 2; x < bb.x1; x += step) {
            if (!m_tap_int_pt_ok(x, y, pi, wa, R2, ea, oa, cea, eb, nb_p, ob, ceb, P)) {
                atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
            }
        }
    }
}

// [13, 19] DIFF_NET_SPACE / SAME_NET_SPACE (full 32-bit net_id!)
struct DeNetSpPrm { uint n; int gx, gy, ox, oy, cell_nm, min_s_nm, want_same; };
kernel void k_de_net_space(
    device const Edge* edges [[buffer(0)]], device const uint* pnet [[buffer(1)]],
    device const uint* off   [[buffer(2)]], device const uint* ce   [[buffer(3)]],
    constant DeNetSpPrm& P   [[buffer(4)]], device atomic_uint* out_vios [[buffer(5)]],
    uint ei [[thread_position_in_grid]]
) {
    if (ei >= P.n) return;
    Edge a = edges[ei];
    uint net_a = pnet[a.poly_id];
    long ax0 = min(a.x0, a.x1), ax1 = max(a.x0, a.x1), ay0 = min(a.y0, a.y1), ay1 = max(a.y0, a.y1);
    int cx0 = max(0, m_floor_div(ax0 - P.min_s_nm - P.ox, P.cell_nm));
    int cx1 = min(P.gx - 1, m_floor_div(ax1 + P.min_s_nm - P.ox, P.cell_nm));
    int cy0 = max(0, m_floor_div(ay0 - P.min_s_nm - P.oy, P.cell_nm));
    int cy1 = min(P.gy - 1, m_floor_div(ay1 + P.min_s_nm - P.oy, P.cell_nm));
    long ds2 = (long)P.min_s_nm * (long)P.min_s_nm;
    for (int cy = cy0; cy <= cy1; ++cy) {
        for (int cx = cx0; cx <= cx1; ++cx) {
            uint cid = (uint)(cy * P.gx + cx);
            for (uint k = off[cid]; k < off[cid + 1]; ++k) {
                uint ej = ce[k];
                if (ej <= ei) continue;
                Edge b = edges[ej];
                if (b.poly_id == a.poly_id) {
                    if (!P.want_same) continue;
                    bool bowtie = (a.x0 == b.x0 && a.y0 == b.y0) || (a.x1 == b.x1 && a.y1 == b.y1);
                    if (bowtie) { atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return; }
                    if ((a.x1 == b.x0 && a.y1 == b.y0) || (b.x1 == a.x0 && b.y1 == a.y0)) continue;
                    float pax, pay, pbx, pby;
                    float d2 = seg_seg_closest_local(a, b, pax, pay, pbx, pby);
                    if (d2 <= 0.0f || d2 >= (float)ds2) continue;
                    float nax = -(float)((long)a.y1 - a.y0), nay = (float)((long)a.x1 - a.x0);
                    float nbx = -(float)((long)b.y1 - b.y0), nby = (float)((long)b.x1 - b.x0);
                    float vx = pbx - pax, vy = pby - pay;
                    float dl = sqrt(d2), px_o = (-vy / dl) * 0.05f, py_o = (vx / dl) * 0.05f;
                    float mx = 0.5f * (pax + pbx), my = 0.5f * (pay + pby);
                    if (vx * nax + vy * nay < 0.0f && (-vx) * nbx + (-vy) * nby < 0.0f &&
                        !m_de_pt_in_region(mx + px_o, my + py_o, a.x0, a.y0, (int)a.poly_id, edges, off, ce, P.gx, P.gy, P.ox, P.oy, P.cell_nm) &&
                        !m_de_pt_in_region(mx - px_o, my - py_o, a.x0, a.y0, (int)a.poly_id, edges, off, ce, P.gx, P.gy, P.ox, P.oy, P.cell_nm)) {
                        atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
                    }
                    continue;
                }
                uint net_b = pnet[b.poly_id];
                bool same = (net_a != 0u && net_b != 0u && net_a == net_b);
                if (P.want_same ? !same : same) continue;
                long bx0 = min(b.x0, b.x1), bx1 = max(b.x0, b.x1), by0 = min(b.y0, b.y1), by1 = max(b.y0, b.y1);
                long bdx = max(0L, max(ax0 - bx1, bx0 - ax1)), bdy = max(0L, max(ay0 - by1, by0 - ay1));
                if (bdx * bdx + bdy * bdy >= ds2) continue;
                if ((a.dir <= 3 && b.dir <= 3) || seg_seg_dist2_local(a, b) < (float)ds2) {
                    atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed); return;
                }
            }
        }
    }
}

// [14] NON_EMPTY & [24] MAX_EDGE_LEN
kernel void k_de_non_empty(constant uint& n [[buffer(0)]], device atomic_uint* out_vios [[buffer(1)]],
                           uint p [[thread_position_in_grid]]) {
    if (p < n) atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed);
}

struct DeEdgeLenPrm { uint n; uint _pad; long max_len_nm; };
kernel void k_de_max_edge_len(device const Edge* edges [[buffer(0)]], constant DeEdgeLenPrm& P [[buffer(1)]],
                              device atomic_uint* out_vios [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= P.n) return;
    Edge e = edges[i];
    long dx = (long)e.x1 - e.x0, dy = (long)e.y1 - e.y0;
    if (dx * dx + dy * dy > P.max_len_nm * P.max_len_nm) atomic_fetch_add_explicit(out_vios, 1u, memory_order_relaxed);
}
)MSL";

struct MetalPolyBBox { int32_t x0, y0, x1, y1; };
struct MetalRule { std::string id, op, layer_a, layer_b, desc; int64_t p1 = 0, p2 = 0, p3 = 0; };

struct MetalEdgeLayer {
    uint32_t n_edges = 0, n_polys = 0, n_holes = 0;
    int32_t dx0 = 0, dy0 = 0, dx1 = 0, dy1 = 0, gx = 0, gy = 0, cell_nm = 4000;
    id<MTLBuffer> b_edges = nil, b_off = nil, b_ce = nil, b_hid = nil, b_pb = nil, b_net = nil;
    bool loaded = false, corrupt = false, has_nets_sidecar = false;
};

struct MetalViaLayer {
    uint32_t n_vias = 0;
    int32_t dx0 = 0, dy0 = 0, dx1 = 0, dy1 = 0, gx = 0, gy = 0, cell_nm = 2000, max_w = 260, max_h = 260;
    id<MTLBuffer> b_vias = nil, b_off = nil, b_idx = nil;
    bool loaded = false, corrupt = false, has_nets_sidecar = false;
};

static MetalEdgeLayer* metal_load_edge(MetalCtx& M, std::unordered_map<std::string, MetalEdgeLayer>& cache,
                                       const std::string& dir, const std::string& name, bool& io_corrupt) {
    auto it = cache.find(name);
    if (it != cache.end()) { if (it->second.corrupt) io_corrupt = true; return it->second.loaded ? &it->second : nullptr; }
    MetalEdgeLayer& L = cache[name];
    std::string path = dir + "/" + name + "_edges.bin";
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { if (errno != ENOENT) { L.corrupt = true; io_corrupt = true; } return nullptr; }
    char mag[8];
    if (fread(mag,1,8,f)!=8 || memcmp(mag,"IGED0001",8)!=0 ||
        fread(&L.n_edges,4,1,f)!=1 || fread(&L.n_polys,4,1,f)!=1 ||
        fread(&L.dx0,4,1,f)!=1 || fread(&L.dy0,4,1,f)!=1 || fread(&L.dx1,4,1,f)!=1 || fread(&L.dy1,4,1,f)!=1) {
        fclose(f); L.corrupt = true; io_corrupt = true; return nullptr;
    }
    std::vector<Edge> he(L.n_edges);
    if (L.n_edges > 0 && fread(he.data(), sizeof(Edge), L.n_edges, f) != L.n_edges) { fclose(f); L.corrupt = true; io_corrupt = true; return nullptr; }
    fclose(f);
    if (L.n_edges > 0 && L.n_polys == 0) { L.corrupt = true; io_corrupt = true; return nullptr; }

    std::vector<uint32_t> hid(L.n_edges, 0xFFFFFFFFu), pnet(L.n_polys, 0u);
    std::vector<MetalPolyBBox> pb(L.n_polys, MetalPolyBBox{INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN});
    uint32_t cur_h = 0xFFFFFFFFu, prev_pid = 0xFFFFFFFFu;
    int32_t lsx = 0, lsy = 0, pex = 0, pey = 0; bool in_h = false;
    for (uint32_t i = 0; i < L.n_edges; ++i) {
        const Edge& e = he[i];
        if (e.poly_id >= L.n_polys) { L.corrupt = true; io_corrupt = true; return nullptr; }
        uint32_t nid = (uint32_t)(e.flags >> 1); if (nid) pnet[e.poly_id] = nid;
        MetalPolyBBox& b = pb[e.poly_id];
        b.x0 = std::min(b.x0, std::min(e.x0, e.x1)); b.x1 = std::max(b.x1, std::max(e.x0, e.x1));
        b.y0 = std::min(b.y0, std::min(e.y0, e.y1)); b.y1 = std::max(b.y1, std::max(e.y0, e.y1));
        if (e.flags & 1u) {
            if (!in_h || e.poly_id != prev_pid || e.x0 != pex || e.y0 != pey) { cur_h = L.n_holes++; lsx = e.x0; lsy = e.y0; in_h = true; }
            hid[i] = cur_h; prev_pid = e.poly_id; pex = e.x1; pey = e.y1;
            if (e.x1 == lsx && e.y1 == lsy) in_h = false;
        } else in_h = false;
    }
    std::string npath = dir + "/" + name + "_nets.bin";
    FILE* nf = fopen(npath.c_str(), "rb");
    if (nf) {
        char nmag[8]; uint32_t nnp = 0;
        if (fread(nmag,1,8,nf)!=8 || memcmp(nmag,"IGNT0001",8)!=0 || fread(&nnp,4,1,nf)!=1 || nnp != L.n_polys ||
            (nnp > 0 && fread(pnet.data(), 4, nnp, nf) != nnp)) {
            fclose(nf); L.corrupt = true; io_corrupt = true; return nullptr;
        }
        L.has_nets_sidecar = true;
        fclose(nf);
    }
    L.loaded = true;
    if (L.n_edges == 0) return &L;

    L.cell_nm = (name.find("Nwell") != std::string::npos || name.find("DNwell") != std::string::npos) ? 8000 : 4000;
    L.gx = std::max<int32_t>(1, (int32_t)(((int64_t)L.dx1 - L.dx0) / L.cell_nm + 2));
    L.gy = std::max<int32_t>(1, (int32_t)(((int64_t)L.dy1 - L.dy0) / L.cell_nm + 2));
    size_t nc = (size_t)L.gx * (size_t)L.gy;
    std::vector<uint32_t> cnt(nc, 0);
    for (uint32_t i = 0; i < L.n_edges; ++i) {
        const Edge& e = he[i];
        int cx0 = std::max(0, std::min(L.gx-1, host_floor_div((int64_t)std::min(e.x0, e.x1) - L.dx0, L.cell_nm)));
        int cx1 = std::max(0, std::min(L.gx-1, host_floor_div((int64_t)std::max(e.x0, e.x1) - L.dx0, L.cell_nm)));
        int cy0 = std::max(0, std::min(L.gy-1, host_floor_div((int64_t)std::min(e.y0, e.y1) - L.dy0, L.cell_nm)));
        int cy1 = std::max(0, std::min(L.gy-1, host_floor_div((int64_t)std::max(e.y0, e.y1) - L.dy0, L.cell_nm)));
        for (int cy=cy0; cy<=cy1; ++cy) for (int cx=cx0; cx<=cx1; ++cx) cnt[(size_t)cy*L.gx+cx]++;
    }
    std::vector<uint32_t> off(nc + 1, 0);
    for (size_t c = 0; c < nc; ++c) off[c + 1] = off[c] + cnt[c];
    std::vector<uint32_t> ce(std::max<size_t>(1, off[nc]), 0);
    auto cur = off;
    for (uint32_t i = 0; i < L.n_edges; ++i) {
        const Edge& e = he[i];
        int cx0 = std::max(0, std::min(L.gx-1, host_floor_div((int64_t)std::min(e.x0, e.x1) - L.dx0, L.cell_nm)));
        int cx1 = std::max(0, std::min(L.gx-1, host_floor_div((int64_t)std::max(e.x0, e.x1) - L.dx0, L.cell_nm)));
        int cy0 = std::max(0, std::min(L.gy-1, host_floor_div((int64_t)std::min(e.y0, e.y1) - L.dy0, L.cell_nm)));
        int cy1 = std::max(0, std::min(L.gy-1, host_floor_div((int64_t)std::max(e.y0, e.y1) - L.dy0, L.cell_nm)));
        for (int cy=cy0; cy<=cy1; ++cy) for (int cx=cx0; cx<=cx1; ++cx) ce[cur[(size_t)cy*L.gx+cx]++] = i;
    }
    L.b_edges = metal_buf_bytes(M.dev, he.data(), he.size()*sizeof(Edge), "de.e");
    L.b_off   = metal_buf_bytes(M.dev, off.data(), off.size()*4, "de.off");
    L.b_ce    = metal_buf_bytes(M.dev, ce.data(), ce.size()*4, "de.ce");
    L.b_hid   = metal_buf_bytes(M.dev, hid.data(), hid.size()*4, "de.hid");
    L.b_pb    = metal_buf_bytes(M.dev, pb.data(), std::max<size_t>(1, pb.size())*sizeof(MetalPolyBBox), "de.pb");
    L.b_net   = metal_buf_bytes(M.dev, pnet.data(), std::max<size_t>(1, pnet.size())*4, "de.net");
    return &L;
}

static MetalViaLayer* metal_load_via(MetalCtx& M, std::unordered_map<std::string, MetalViaLayer>& cache,
                                     const std::string& dir, const std::string& vdir, const std::string& name, bool& io_corrupt) {
    auto it = cache.find(name);
    if (it != cache.end()) { if (it->second.corrupt) io_corrupt = true; return it->second.loaded ? &it->second : nullptr; }
    MetalViaLayer& V = cache[name];
    std::string path = vdir + "/" + name + "_vias.bin";
    FILE* f = fopen(path.c_str(), "rb");
    if (!f && vdir != dir) { path = dir + "/" + name + "_vias.bin"; f = fopen(path.c_str(), "rb"); }
    if (!f) { if (errno != ENOENT) { V.corrupt = true; io_corrupt = true; } return nullptr; }
    char mag[8];
    if (fread(mag,1,8,f)!=8 || memcmp(mag,"IGVI0001",8)!=0 ||
        fread(&V.n_vias,4,1,f)!=1 || fread(&V.dx0,4,1,f)!=1 || fread(&V.dy0,4,1,f)!=1 ||
        fread(&V.dx1,4,1,f)!=1 || fread(&V.dy1,4,1,f)!=1) { fclose(f); V.corrupt = true; io_corrupt = true; return nullptr; }
    std::vector<ViaBox> hv(V.n_vias);
    if (V.n_vias > 0 && fread(hv.data(), sizeof(ViaBox), V.n_vias, f) != V.n_vias) { fclose(f); V.corrupt = true; io_corrupt = true; return nullptr; }
    fclose(f);
    V.loaded = true;
    if (V.n_vias == 0) return &V;
    for (const auto& vb : hv) {
        int64_t w = (int64_t)vb.x1 - vb.x0, h = (int64_t)vb.y1 - vb.y0;
        if (w > V.max_w && w <= 20000) V.max_w = (int32_t)w;
        if (h > V.max_h && h <= 20000) V.max_h = (int32_t)h;
    }
    V.gx = std::max<int32_t>(1, (int32_t)(((int64_t)V.dx1 - V.dx0) / V.cell_nm + 2));
    V.gy = std::max<int32_t>(1, (int32_t)(((int64_t)V.dy1 - V.dy0) / V.cell_nm + 2));
    size_t nc = (size_t)V.gx * (size_t)V.gy;
    std::vector<uint32_t> cnt(nc, 0);
    for (uint32_t i = 0; i < V.n_vias; ++i) {
        int cx = std::max(0, std::min(V.gx-1, host_floor_div((int64_t)hv[i].x0 - V.dx0, V.cell_nm)));
        int cy = std::max(0, std::min(V.gy-1, host_floor_div((int64_t)hv[i].y0 - V.dy0, V.cell_nm)));
        cnt[(size_t)cy * V.gx + cx]++;
    }
    std::vector<uint32_t> off(nc + 1, 0);
    for (size_t c = 0; c < nc; ++c) off[c + 1] = off[c] + cnt[c];
    std::vector<uint32_t> idx(std::max<size_t>(1, off[nc]), 0);
    auto cur = off;
    for (uint32_t i = 0; i < V.n_vias; ++i) {
        int cx = std::max(0, std::min(V.gx-1, host_floor_div((int64_t)hv[i].x0 - V.dx0, V.cell_nm)));
        int cy = std::max(0, std::min(V.gy-1, host_floor_div((int64_t)hv[i].y0 - V.dy0, V.cell_nm)));
        idx[cur[(size_t)cy * V.gx + cx]++] = i;
    }
    V.b_vias = metal_buf_bytes(M.dev, hv.data(), hv.size()*sizeof(ViaBox), "de.v");
    V.b_off  = metal_buf_bytes(M.dev, off.data(), off.size()*4, "de.voff");
    V.b_idx  = metal_buf_bytes(M.dev, idx.data(), idx.size()*4, "de.vidx");
    return &V;
}

static bool metal_parse_i64_strict(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    long long v = strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = (int64_t)v;
    return true;
}

static int run_drc_engine(MetalCtx& M, int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "Usage: %s drc_engine <deck> <layers_dir> [--vias-dir DIR] [--allow-missing-layers] [--require-nets]\n", argv[0]); return 1; }
    std::string deck_path = argv[2], dir = argv[3], vdir = dir;
    bool allow_missing = false, require_nets = false;
    for (int a = 4; a < argc; ++a) {
        std::string s = argv[a];
        if (s == "--vias-dir" && a + 1 < argc) vdir = argv[++a];
        else if (s == "--allow-missing-layers") allow_missing = true;
        else if (s == "--require-nets") require_nets = true;
    }
    std::ifstream f(deck_path);
    if (!f.is_open()) { fprintf(stderr, "ERROR: Cannot open deck %s\n", deck_path.c_str()); return 1; }
    std::vector<MetalRule> rules;
    std::string line; int lineno = 0;
    while (std::getline(f, line)) {
        lineno++;
        size_t hp = line.find('#');
        std::string code = (hp != std::string::npos) ? line.substr(0, hp) : line;
        std::istringstream ss(code);
        std::string tok0; if (!(ss >> tok0)) continue;
        MetalRule r; r.id = tok0; std::string sp1, sp2, extra;
        if (!(ss >> r.op >> r.layer_a >> r.layer_b >> sp1 >> sp2) || (ss >> extra)) {
            fprintf(stderr, "ERROR: Malformed rule line %d\n", lineno); return 1;
        }
        if (!metal_parse_i64_strict(sp1, r.p1)) {
            fprintf(stderr, "ERROR: Invalid numeric p1 '%s' on line %d\n", sp1.c_str(), lineno); return 1;
        }
        size_t col = sp2.find(':');
        if (col != std::string::npos) {
            if (!metal_parse_i64_strict(sp2.substr(0, col), r.p2) || !metal_parse_i64_strict(sp2.substr(col + 1), r.p3)) {
                fprintf(stderr, "ERROR: Invalid numeric p2:p3 '%s' on line %d\n", sp2.c_str(), lineno); return 1;
            }
        } else {
            if (!metal_parse_i64_strict(sp2, r.p2)) {
                fprintf(stderr, "ERROR: Invalid numeric p2 '%s' on line %d\n", sp2.c_str(), lineno); return 1;
            }
            r.p3 = r.p2;
        }
        rules.push_back(r);
    }
    if (rules.empty()) { fprintf(stderr, "ERROR: 0 rules in %s\n", deck_path.c_str()); return 1; }

    id<MTLComputePipelineState> p_ws   = M.pipe("k_de_width_space");
    id<MTLComputePipelineState> p_wide = M.pipe("k_de_wide_space");
    id<MTLComputePipelineState> p_pa   = M.pipe("k_de_poly_area_accum");
    id<MTLComputePipelineState> p_ha   = M.pipe("k_de_hole_area_accum");
    id<MTLComputePipelineState> p_ac   = M.pipe("k_de_poly_area_check");
    id<MTLComputePipelineState> p_mac  = M.pipe("k_de_poly_max_area_check");
    id<MTLComputePipelineState> p_dim  = M.pipe("k_de_exact_dim");
    id<MTLComputePipelineState> p_mwe  = M.pipe("k_de_max_width_edges");
    id<MTLComputePipelineState> p_mwg  = M.pipe("k_de_max_width_grid");
    id<MTLComputePipelineState> p_pair = M.pipe("k_de_pair_ops");
    id<MTLComputePipelineState> p_ef   = M.pipe("k_de_enc_forbid");
    id<MTLComputePipelineState> p_nef  = M.pipe("k_de_net_forbid");
    id<MTLComputePipelineState> p_eol  = M.pipe("enclose_kernel");
    id<MTLComputePipelineState> p_via  = M.pipe("k_de_via_array");
    id<MTLComputePipelineState> p_tap  = M.pipe("k_de_max_tap_dist");
    id<MTLComputePipelineState> p_tapi = M.pipe("k_de_max_tap_dist_interior");
    id<MTLComputePipelineState> p_tpe  = M.pipe("k_de_max_tap_poly_edges");
    id<MTLComputePipelineState> p_tpin = M.pipe("k_de_max_tap_poly_inside");
    id<MTLComputePipelineState> p_tpc  = M.pipe("k_de_max_tap_poly_count");
    id<MTLComputePipelineState> p_nsp  = M.pipe("k_de_net_space");
    id<MTLComputePipelineState> p_ne   = M.pipe("k_de_non_empty");
    id<MTLComputePipelineState> p_el   = M.pipe("k_de_max_edge_len");

    printf("==============================================================================\n");
    printf("  IronGPU-DRCEngine (Apple Silicon Metal): MULTI-PRIMITIVE GPU DRC (%zu RULES)\n", rules.size());
    printf("  Deck: %s | GPU: %s\n", deck_path.c_str(), [[M.dev name] UTF8String]);
    printf("==============================================================================\n");

    std::unordered_map<std::string, MetalEdgeLayer> ecache;
    std::unordered_map<std::string, MetalViaLayer> vcache;
    id<MTLBuffer> b_vios = metal_buf_len(M.dev, 8, "de.vios");
    id<MTLBuffer> b_dum1 = metal_buf_len(M.dev, 4, "de.d1");
    id<MTLBuffer> b_dum2 = metal_buf_len(M.dev, 4, "de.d2");

    double total_ms = 0.0; uint32_t total_vios = 0, executed = 0, skipped = 0, failed_rules = 0;
    bool io_corrupt = false;
    std::vector<std::string> skipped_ids;
    auto check_net_sidecar = [&](const MetalEdgeLayer* L, const std::string& lname, const std::string& rid) {
        if (!L || L->n_polys == 0 || L->has_nets_sidecar) return;
        if (require_nets || L->n_polys > 32767u) {
            fprintf(stderr, "ERROR: Missing required IGNT0001 net sidecar %s_nets.bin for rule %s (n_polys=%u)\n",
                    lname.c_str(), rid.c_str(), L->n_polys);
            io_corrupt = true;
        }
    };

    for (const auto& R : rules) {
        uint32_t hv = 0; double ms = 0.0;
        ((uint32_t*)[b_vios contents])[0] = 0;
        ((uint32_t*)[b_vios contents])[1] = 0;

        if (R.op == "VIA_ARRAY") {
            auto* V = metal_load_via(M, vcache, dir, vdir, R.layer_a, io_corrupt);
            if (!V) { skipped++; skipped_ids.push_back(R.id); continue; }
            executed++;
            if (V->n_vias > 0) {
                struct { uint32_t n; int32_t gx, gy, ox, oy, c, ex, ms, as, mw, mh; } prm =
                    {V->n_vias, V->gx, V->gy, V->dx0, V->dy0, V->cell_nm, (int32_t)R.p1, (int32_t)R.p2, (int32_t)R.p3, V->max_w, V->max_h};
                auto t0 = std::chrono::high_resolution_clock::now();
                id<MTLCommandBuffer> cb = [M.q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_via];
                [enc setBuffer:V->b_vias offset:0 atIndex:0]; [enc setBuffer:V->b_off offset:0 atIndex:1]; [enc setBuffer:V->b_idx offset:0 atIndex:2];
                [enc setBytes:&prm length:sizeof(prm) atIndex:3]; [enc setBuffer:b_vios offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(V->n_vias, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; metal_commit_check(cb, "de.via");
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                hv = ((uint32_t*)[b_vios contents])[0];
                if (((uint32_t*)[b_vios contents])[1] > 0) {
                    fprintf(stderr, "ERROR: Sweep iteration budget exceeded in %s (%s)\n", R.id.c_str(), R.op.c_str());
                    io_corrupt = true;
                }
            }
        } else if (R.op == "WIDTH" || R.op == "SPACE" || R.op == "NOTCH") {
            auto* A = metal_load_edge(M, ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id); continue; }
            executed++;
            if (A->n_edges > 0) {
                bool is_w = (R.op == "WIDTH"), is_s = (R.op == "SPACE" || R.op == "NOTCH");
                struct { uint32_t n; int32_t gx, gy, ox, oy, c, mw, ms, cw, cs, no; } prm =
                    {A->n_edges, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, is_w?(int32_t)R.p1:0, is_s?(int32_t)R.p1:0, is_w?1:0, is_s?1:0, R.op=="NOTCH"?1:0};
                auto t0 = std::chrono::high_resolution_clock::now();
                id<MTLCommandBuffer> cb = [M.q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_ws];
                [enc setBuffer:A->b_edges offset:0 atIndex:0]; [enc setBuffer:A->b_off offset:0 atIndex:1]; [enc setBuffer:A->b_ce offset:0 atIndex:2];
                [enc setBytes:&prm length:sizeof(prm) atIndex:3]; [enc setBuffer:b_vios offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(A->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; metal_commit_check(cb, "de.ws");
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                hv = ((uint32_t*)[b_vios contents])[0];
                if (((uint32_t*)[b_vios contents])[1] > 0) {
                    fprintf(stderr, "ERROR: Sweep iteration budget exceeded in %s (%s)\n", R.id.c_str(), R.op.c_str());
                    io_corrupt = true;
                }
            }
        } else if (R.op == "WIDE_SPACE") {
            auto* A = metal_load_edge(M, ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id); continue; }
            executed++;
            if (A->n_edges > 0) {
                struct { uint32_t n; int32_t gx, gy, ox, oy, c, w, s; } prm =
                    {A->n_edges, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, (int32_t)R.p1, (int32_t)R.p2};
                auto t0 = std::chrono::high_resolution_clock::now();
                id<MTLCommandBuffer> cb = [M.q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_wide];
                [enc setBuffer:A->b_pb offset:0 atIndex:0];
                [enc setBuffer:A->b_edges offset:0 atIndex:1]; [enc setBuffer:A->b_off offset:0 atIndex:2]; [enc setBuffer:A->b_ce offset:0 atIndex:3];
                [enc setBytes:&prm length:sizeof(prm) atIndex:4]; [enc setBuffer:b_vios offset:0 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(A->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; metal_commit_check(cb, "de.wide");
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                hv = ((uint32_t*)[b_vios contents])[0];
                if (((uint32_t*)[b_vios contents])[1] > 0) {
                    fprintf(stderr, "ERROR: Sweep iteration budget exceeded in %s (%s)\n", R.id.c_str(), R.op.c_str());
                    io_corrupt = true;
                }
            }
        } else if (R.op == "MIN_AREA" || R.op == "MAX_AREA" || R.op == "EXACT_DIM" || R.op == "MIN_HOLE_AREA") {
            auto* A = metal_load_edge(M, ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id); continue; }
            executed++;
            uint32_t cnt_n = (R.op == "MIN_HOLE_AREA") ? A->n_holes : A->n_polys;
            if (A->n_edges > 0 && cnt_n > 0) {
                id<MTLBuffer> blo = metal_buf_len(M.dev, (size_t)cnt_n * 4, "de.alo");
                id<MTLBuffer> bhi = metal_buf_len(M.dev, (size_t)cnt_n * 4, "de.ahi");
                memset([blo contents], 0, (size_t)cnt_n * 4); memset([bhi contents], 0, (size_t)cnt_n * 4);
                struct { uint32_t n; int32_t ox, oy; } aprm = {A->n_edges, A->dx0, A->dy0};
                auto t0 = std::chrono::high_resolution_clock::now();
                id<MTLCommandBuffer> cb = [M.q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (R.op == "MIN_HOLE_AREA") {
                    [enc setComputePipelineState:p_ha];
                    [enc setBuffer:A->b_edges offset:0 atIndex:0]; [enc setBuffer:A->b_hid offset:0 atIndex:1];
                    [enc setBytes:&aprm length:sizeof(aprm) atIndex:2]; [enc setBuffer:blo offset:0 atIndex:3]; [enc setBuffer:bhi offset:0 atIndex:4];
                } else {
                    [enc setComputePipelineState:p_pa];
                    [enc setBuffer:A->b_edges offset:0 atIndex:0]; [enc setBytes:&aprm length:sizeof(aprm) atIndex:1];
                    [enc setBuffer:blo offset:0 atIndex:2]; [enc setBuffer:bhi offset:0 atIndex:3];
                }
                [enc dispatchThreads:MTLSizeMake(A->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (R.op == "MIN_AREA" || R.op == "MIN_HOLE_AREA") {
                    struct { uint32_t n; int32_t aux; int64_t p1, p2, p3; } cprm = {cnt_n, 0, 2LL * R.p1, 0, 0};
                    [enc setComputePipelineState:p_ac];
                    [enc setBuffer:blo offset:0 atIndex:0]; [enc setBuffer:bhi offset:0 atIndex:1];
                    [enc setBytes:&cprm length:sizeof(cprm) atIndex:2]; [enc setBuffer:b_vios offset:0 atIndex:3];
                } else if (R.op == "MAX_AREA") {
                    struct { uint32_t n; int32_t aux; int64_t p1, p2, p3; } cprm = {cnt_n, (int32_t)R.p2, 2LL * R.p1, 0, 0};
                    [enc setComputePipelineState:p_mac];
                    [enc setBuffer:blo offset:0 atIndex:0]; [enc setBuffer:bhi offset:0 atIndex:1]; [enc setBuffer:A->b_pb offset:0 atIndex:2];
                    [enc setBytes:&cprm length:sizeof(cprm) atIndex:3]; [enc setBuffer:b_vios offset:0 atIndex:4];
                } else {
                    struct { uint32_t n; int32_t aux; int64_t p1, p2, p3; } cprm = {cnt_n, 0, R.p1, R.p2, R.p3};
                    [enc setComputePipelineState:p_dim];
                    [enc setBuffer:blo offset:0 atIndex:0]; [enc setBuffer:bhi offset:0 atIndex:1]; [enc setBuffer:A->b_pb offset:0 atIndex:2];
                    [enc setBytes:&cprm length:sizeof(cprm) atIndex:3]; [enc setBuffer:b_vios offset:0 atIndex:4];
                }
                [enc dispatchThreads:MTLSizeMake(cnt_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; metal_commit_check(cb, "de.area");
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                hv = ((uint32_t*)[b_vios contents])[0];
                if (((uint32_t*)[b_vios contents])[1] > 0) {
                    fprintf(stderr, "ERROR: Sweep iteration budget exceeded in %s (%s)\n", R.id.c_str(), R.op.c_str());
                    io_corrupt = true;
                }
            }
        } else if (R.op == "MAX_WIDTH") {
            auto* A = metal_load_edge(M, ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id); continue; }
            executed++;
            if (A->n_edges > 0 && A->n_polys > 0) {
                int32_t step_nm = std::max<int32_t>(2500, (int32_t)(R.p1 / 6));
                int32_t nx_pts = std::max<int32_t>(1, (int32_t)(((int64_t)A->dx1 - A->dx0 + step_nm - 1) / step_nm));
                int32_t ny_pts = std::max<int32_t>(1, (int32_t)(((int64_t)A->dy1 - A->dy0 + step_nm - 1) / step_nm));
                struct { uint32_t ne; int32_t gx, gy, ox, oy, c, mw, lm, nxp, nyp, st; } prm =
                    {A->n_edges, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, (int32_t)R.p1, (int32_t)R.p2, nx_pts, ny_pts, step_nm};
                auto t0 = std::chrono::high_resolution_clock::now();
                id<MTLCommandBuffer> cb = [M.q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_mwe];
                [enc setBuffer:A->b_pb offset:0 atIndex:0]; [enc setBuffer:A->b_edges offset:0 atIndex:1];
                [enc setBuffer:A->b_off offset:0 atIndex:2]; [enc setBuffer:A->b_ce offset:0 atIndex:3];
                [enc setBytes:&prm length:sizeof(prm) atIndex:4]; [enc setBuffer:b_vios offset:0 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(A->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:p_mwg];
                [enc setBuffer:A->b_pb offset:0 atIndex:0]; [enc setBuffer:A->b_edges offset:0 atIndex:1];
                [enc setBuffer:A->b_off offset:0 atIndex:2]; [enc setBuffer:A->b_ce offset:0 atIndex:3];
                [enc setBytes:&prm length:sizeof(prm) atIndex:4]; [enc setBuffer:b_vios offset:0 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(nx_pts, ny_pts, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [enc endEncoding]; metal_commit_check(cb, "de.mw");
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                hv = ((uint32_t*)[b_vios contents])[0];
                if (((uint32_t*)[b_vios contents])[1] > 0) {
                    fprintf(stderr, "ERROR: Sweep iteration budget exceeded in %s (%s)\n", R.id.c_str(), R.op.c_str());
                    io_corrupt = true;
                }
            }
        } else if (R.op == "SEPARATION" || R.op == "PROJECTION_SEP" || R.op == "OVERLAP_MIN" ||
                   R.op == "ENCLOSING_EDGE" || R.op == "SAME_NET_SEP" || R.op == "DIFF_NET_SEP") {
            auto* A = metal_load_edge(M, ecache, dir, (R.op == "ENCLOSING_EDGE") ? R.layer_b : R.layer_a, io_corrupt);
            auto* B = metal_load_edge(M, ecache, dir, (R.op == "ENCLOSING_EDGE") ? R.layer_a : R.layer_b, io_corrupt);
            if (!A || !B) { skipped++; skipped_ids.push_back(R.id); continue; }
            if (R.op == "SAME_NET_SEP" || R.op == "DIFF_NET_SEP") {
                check_net_sidecar(A, R.layer_a, R.id);
                check_net_sidecar(B, R.layer_b, R.id);
            }
            executed++;
            if (A->n_edges > 0 && B->n_edges > 0) {
                int mode = (R.op == "SEPARATION") ? 0 : (R.op == "PROJECTION_SEP") ? 1 : (R.op == "OVERLAP_MIN") ? 2
                         : (R.op == "ENCLOSING_EDGE") ? 3 : (R.op == "SAME_NET_SEP") ? 4 : 5;
                struct { uint32_t na; int32_t gxa, gya, oxa, oya, ca, gxb, gyb, oxb, oyb, cb, p1, p2, m; } prm =
                    {A->n_edges, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, B->gx, B->gy, B->dx0, B->dy0, B->cell_nm, (int32_t)R.p1, (int32_t)R.p2, mode};
                auto t0 = std::chrono::high_resolution_clock::now();
                id<MTLCommandBuffer> cb = [M.q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_pair];
                [enc setBuffer:A->b_edges offset:0 atIndex:0]; [enc setBuffer:A->b_off offset:0 atIndex:1]; [enc setBuffer:A->b_ce offset:0 atIndex:2]; [enc setBuffer:A->b_net offset:0 atIndex:3];
                [enc setBuffer:B->b_edges offset:0 atIndex:4]; [enc setBuffer:B->b_off offset:0 atIndex:5]; [enc setBuffer:B->b_ce offset:0 atIndex:6]; [enc setBuffer:B->b_net offset:0 atIndex:7];
                [enc setBytes:&prm length:sizeof(prm) atIndex:8]; [enc setBuffer:b_vios offset:0 atIndex:9];
                [enc dispatchThreads:MTLSizeMake(A->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (R.op == "SEPARATION" && R.p2 == 0) {
                    struct { uint32_t na; int32_t gx, gy, ox, oy, c, p1, p2, m; } pa = {A->n_edges, B->gx, B->gy, B->dx0, B->dy0, B->cell_nm, 0, 0, 1};
                    struct { uint32_t na; int32_t gx, gy, ox, oy, c, p1, p2, m; } pb = {B->n_edges, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, 0, 0, 1};
                    [enc setComputePipelineState:p_ef];
                    [enc setBuffer:A->b_edges offset:0 atIndex:0]; [enc setBuffer:B->b_edges offset:0 atIndex:1];
                    [enc setBuffer:B->b_off offset:0 atIndex:2]; [enc setBuffer:B->b_ce offset:0 atIndex:3];
                    [enc setBytes:&pa length:sizeof(pa) atIndex:4]; [enc setBuffer:b_vios offset:0 atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(A->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setBuffer:B->b_edges offset:0 atIndex:0]; [enc setBuffer:A->b_edges offset:0 atIndex:1];
                    [enc setBuffer:A->b_off offset:0 atIndex:2]; [enc setBuffer:A->b_ce offset:0 atIndex:3];
                    [enc setBytes:&pb length:sizeof(pb) atIndex:4]; [enc setBuffer:b_vios offset:0 atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(B->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if ((R.op == "SAME_NET_SEP" || R.op == "DIFF_NET_SEP") && R.p2 == 0) {
                    int ws = (R.op == "SAME_NET_SEP") ? 1 : 0;
                    struct { uint32_t na; int32_t gx, gy, ox, oy, c, ws; } pa = {A->n_edges, B->gx, B->gy, B->dx0, B->dy0, B->cell_nm, ws};
                    struct { uint32_t na; int32_t gx, gy, ox, oy, c, ws; } pb = {B->n_edges, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, ws};
                    [enc setComputePipelineState:p_nef];
                    [enc setBuffer:A->b_edges offset:0 atIndex:0]; [enc setBuffer:A->b_net offset:0 atIndex:1];
                    [enc setBuffer:B->b_edges offset:0 atIndex:2]; [enc setBuffer:B->b_net offset:0 atIndex:3];
                    [enc setBuffer:B->b_off offset:0 atIndex:4]; [enc setBuffer:B->b_ce offset:0 atIndex:5];
                    [enc setBytes:&pa length:sizeof(pa) atIndex:6]; [enc setBuffer:b_vios offset:0 atIndex:7];
                    [enc dispatchThreads:MTLSizeMake(A->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setBuffer:B->b_edges offset:0 atIndex:0]; [enc setBuffer:B->b_net offset:0 atIndex:1];
                    [enc setBuffer:A->b_edges offset:0 atIndex:2]; [enc setBuffer:A->b_net offset:0 atIndex:3];
                    [enc setBuffer:A->b_off offset:0 atIndex:4]; [enc setBuffer:A->b_ce offset:0 atIndex:5];
                    [enc setBytes:&pb length:sizeof(pb) atIndex:6]; [enc setBuffer:b_vios offset:0 atIndex:7];
                    [enc dispatchThreads:MTLSizeMake(B->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc endEncoding]; metal_commit_check(cb, "de.pair");
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                hv = ((uint32_t*)[b_vios contents])[0];
                if (((uint32_t*)[b_vios contents])[1] > 0) {
                    fprintf(stderr, "ERROR: Sweep iteration budget exceeded in %s (%s)\n", R.id.c_str(), R.op.c_str());
                    io_corrupt = true;
                }
            }
        } else if (R.op == "ENCLOSING") {
            auto* Outer = metal_load_edge(M, ecache, dir, R.layer_a, io_corrupt);
            auto* Inner = metal_load_edge(M, ecache, dir, R.layer_b, io_corrupt);
            if (!Outer || !Inner) { skipped++; skipped_ids.push_back(R.id); continue; }
            executed++;
            if (Inner->n_edges > 0) {
                if (Outer->n_edges == 0) { hv = Inner->n_polys; }
                else {
                    struct { uint32_t na; int32_t gx, gy, ox, oy, c, p1, p2, m; } p0 =
                        {Inner->n_edges, Outer->gx, Outer->gy, Outer->dx0, Outer->dy0, Outer->cell_nm, (int32_t)R.p1, (int32_t)R.p2, 0};
                    struct { uint32_t na; int32_t gx, gy, ox, oy, c, p1, p2, m; } p2 =
                        {Outer->n_edges, Inner->gx, Inner->gy, Inner->dx0, Inner->dy0, Inner->cell_nm, 0, 0, 2};
                    auto t0 = std::chrono::high_resolution_clock::now();
                    id<MTLCommandBuffer> cb = [M.q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p_ef];
                    [enc setBuffer:Inner->b_edges offset:0 atIndex:0]; [enc setBuffer:Outer->b_edges offset:0 atIndex:1];
                    [enc setBuffer:Outer->b_off offset:0 atIndex:2]; [enc setBuffer:Outer->b_ce offset:0 atIndex:3];
                    [enc setBytes:&p0 length:sizeof(p0) atIndex:4]; [enc setBuffer:b_vios offset:0 atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(Inner->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setBuffer:Outer->b_edges offset:0 atIndex:0]; [enc setBuffer:Inner->b_edges offset:0 atIndex:1];
                    [enc setBuffer:Inner->b_off offset:0 atIndex:2]; [enc setBuffer:Inner->b_ce offset:0 atIndex:3];
                    [enc setBytes:&p2 length:sizeof(p2) atIndex:4]; [enc setBuffer:b_vios offset:0 atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(Outer->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; metal_commit_check(cb, "de.enc");
                    ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                    hv = *(uint32_t*)[b_vios contents];
                }
            }
        } else if (R.op == "FORBIDDEN_OVERLAP") {
            auto* A = metal_load_edge(M, ecache, dir, R.layer_a, io_corrupt);
            auto* B = metal_load_edge(M, ecache, dir, R.layer_b, io_corrupt);
            if (!A || !B) { skipped++; skipped_ids.push_back(R.id); continue; }
            executed++;
            if (A->n_edges > 0 && B->n_edges > 0) {
                struct { uint32_t na; int32_t gx, gy, ox, oy, c, p1, p2, m; } pa = {A->n_edges, B->gx, B->gy, B->dx0, B->dy0, B->cell_nm, 0, 0, 1};
                struct { uint32_t na; int32_t gx, gy, ox, oy, c, p1, p2, m; } pb = {B->n_edges, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, 0, 0, 1};
                auto t0 = std::chrono::high_resolution_clock::now();
                id<MTLCommandBuffer> cb = [M.q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_ef];
                [enc setBuffer:A->b_edges offset:0 atIndex:0]; [enc setBuffer:B->b_edges offset:0 atIndex:1];
                [enc setBuffer:B->b_off offset:0 atIndex:2]; [enc setBuffer:B->b_ce offset:0 atIndex:3];
                [enc setBytes:&pa length:sizeof(pa) atIndex:4]; [enc setBuffer:b_vios offset:0 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(A->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:B->b_edges offset:0 atIndex:0]; [enc setBuffer:A->b_edges offset:0 atIndex:1];
                [enc setBuffer:A->b_off offset:0 atIndex:2]; [enc setBuffer:A->b_ce offset:0 atIndex:3];
                [enc setBytes:&pb length:sizeof(pb) atIndex:4]; [enc setBuffer:b_vios offset:0 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(B->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; metal_commit_check(cb, "de.forbid");
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                hv = ((uint32_t*)[b_vios contents])[0];
                if (((uint32_t*)[b_vios contents])[1] > 0) {
                    fprintf(stderr, "ERROR: Sweep iteration budget exceeded in %s (%s)\n", R.id.c_str(), R.op.c_str());
                    io_corrupt = true;
                }
            }
        } else if (R.op == "EXACT_EOL_ENCLOSING") {
            auto* Outer = metal_load_edge(M, ecache, dir, R.layer_a, io_corrupt);
            auto* Inner = metal_load_via(M, vcache, dir, vdir, R.layer_b, io_corrupt);
            if (!Outer || !Inner) { skipped++; skipped_ids.push_back(R.id); continue; }
            executed++;
            if (Inner->n_vias > 0) {
                if (Outer->n_edges == 0) { hv = Inner->n_vias; }
                else {
                    struct { uint32_t nv; int32_t gx, gy, ox, oy, c, me, ee; } prm =
                        {Inner->n_vias, Outer->gx, Outer->gy, Outer->dx0, Outer->dy0, Outer->cell_nm, (int32_t)R.p1, (int32_t)R.p2};
                    auto t0 = std::chrono::high_resolution_clock::now();
                    id<MTLCommandBuffer> cb = [M.q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p_eol];
                    [enc setBuffer:Inner->b_vias offset:0 atIndex:0]; [enc setBuffer:Outer->b_edges offset:0 atIndex:1];
                    [enc setBuffer:Outer->b_off offset:0 atIndex:2]; [enc setBuffer:Outer->b_ce offset:0 atIndex:3];
                    [enc setBytes:&prm length:sizeof(prm) atIndex:4]; [enc setBuffer:b_vios offset:0 atIndex:5];
                    [enc setBuffer:b_dum1 offset:0 atIndex:6]; [enc setBuffer:b_dum2 offset:0 atIndex:7];
                    [enc dispatchThreads:MTLSizeMake(Inner->n_vias, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; metal_commit_check(cb, "de.eol");
                    ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                    hv = *(uint32_t*)[b_vios contents];
                }
            }
        } else if (R.op == "MAX_TAP_DIST") {
            auto* A = metal_load_edge(M, ecache, dir, R.layer_a, io_corrupt);
            auto* B = metal_load_edge(M, ecache, dir, R.layer_b, io_corrupt);
            if (!A || !B) { skipped++; skipped_ids.push_back(R.id); continue; }
            check_net_sidecar(A, R.layer_a, R.id);
            check_net_sidecar(B, R.layer_b, R.id);
            executed++;
            if (A->n_edges > 0) {
                if (B->n_edges == 0) { hv = A->n_polys; }
                else if (R.p2 == 1) {
                    id<MTLBuffer> b_ok = metal_buf_len(M.dev, (size_t)A->n_polys * 4, "de.tap_ok");
                    memset([b_ok contents], 0, (size_t)A->n_polys * 4);
                    struct { uint32_t na; int32_t gx, gy, ox, oy, c, md; } prm =
                        {A->n_edges, B->gx, B->gy, B->dx0, B->dy0, B->cell_nm, (int32_t)R.p1};
                    struct { uint32_t nb; int32_t gx, gy, ox, oy, c, md; } prmb =
                        {B->n_edges, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, (int32_t)R.p1};
                    uint32_t npa = A->n_polys;
                    auto t0 = std::chrono::high_resolution_clock::now();
                    id<MTLCommandBuffer> cb = [M.q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p_tpe];
                    [enc setBuffer:A->b_edges offset:0 atIndex:0]; [enc setBuffer:A->b_net offset:0 atIndex:1];
                    [enc setBuffer:B->b_edges offset:0 atIndex:2]; [enc setBuffer:B->b_net offset:0 atIndex:3];
                    [enc setBuffer:B->b_off offset:0 atIndex:4]; [enc setBuffer:B->b_ce offset:0 atIndex:5];
                    [enc setBytes:&prm length:sizeof(prm) atIndex:6]; [enc setBuffer:b_ok offset:0 atIndex:7];
                    [enc dispatchThreads:MTLSizeMake(A->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:p_tpin];
                    [enc setBuffer:B->b_edges offset:0 atIndex:0]; [enc setBuffer:B->b_net offset:0 atIndex:1];
                    [enc setBuffer:A->b_edges offset:0 atIndex:2]; [enc setBuffer:A->b_net offset:0 atIndex:3];
                    [enc setBuffer:A->b_off offset:0 atIndex:4]; [enc setBuffer:A->b_ce offset:0 atIndex:5];
                    [enc setBytes:&prmb length:sizeof(prmb) atIndex:6]; [enc setBuffer:b_ok offset:0 atIndex:7];
                    [enc dispatchThreads:MTLSizeMake(B->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:p_tpc];
                    [enc setBuffer:b_ok offset:0 atIndex:0]; [enc setBytes:&npa length:4 atIndex:1]; [enc setBuffer:b_vios offset:0 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(A->n_polys, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; metal_commit_check(cb, "de.tap_poly");
                    ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                    hv = ((uint32_t*)[b_vios contents])[0];
                } else {
                    struct { uint32_t na; int32_t gx, gy, ox, oy, c, md; } prm =
                        {A->n_edges, B->gx, B->gy, B->dx0, B->dy0, B->cell_nm, (int32_t)R.p1};
                    struct { uint32_t npa; int32_t gxa, gya, oxa, oya, ca, gxb, gyb, oxb, oyb, cb, md; } prmi =
                        {A->n_polys, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, B->gx, B->gy, B->dx0, B->dy0, B->cell_nm, (int32_t)R.p1};
                    auto t0 = std::chrono::high_resolution_clock::now();
                    id<MTLCommandBuffer> cb = [M.q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p_tap];
                    [enc setBuffer:A->b_edges offset:0 atIndex:0]; [enc setBuffer:A->b_net offset:0 atIndex:1];
                    [enc setBuffer:B->b_edges offset:0 atIndex:2]; [enc setBuffer:B->b_net offset:0 atIndex:3];
                    [enc setBuffer:B->b_off offset:0 atIndex:4]; [enc setBuffer:B->b_ce offset:0 atIndex:5];
                    [enc setBytes:&prm length:sizeof(prm) atIndex:6]; [enc setBuffer:b_vios offset:0 atIndex:7];
                    [enc dispatchThreads:MTLSizeMake(A->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:p_tapi];
                    [enc setBuffer:A->b_pb offset:0 atIndex:0]; [enc setBuffer:A->b_net offset:0 atIndex:1];
                    [enc setBuffer:A->b_edges offset:0 atIndex:2]; [enc setBuffer:A->b_off offset:0 atIndex:3]; [enc setBuffer:A->b_ce offset:0 atIndex:4];
                    [enc setBuffer:B->b_edges offset:0 atIndex:5]; [enc setBuffer:B->b_net offset:0 atIndex:6];
                    [enc setBuffer:B->b_off offset:0 atIndex:7]; [enc setBuffer:B->b_ce offset:0 atIndex:8];
                    [enc setBytes:&prmi length:sizeof(prmi) atIndex:9]; [enc setBuffer:b_vios offset:0 atIndex:10];
                    [enc dispatchThreads:MTLSizeMake(A->n_polys, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; metal_commit_check(cb, "de.tap");
                    ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                    hv = ((uint32_t*)[b_vios contents])[0];
                    if (((uint32_t*)[b_vios contents])[1] > 0) {
                        fprintf(stderr, "ERROR: Sweep iteration budget exceeded in %s (MAX_TAP_DIST)\n", R.id.c_str());
                        io_corrupt = true;
                    }
                }
            }
        } else if (R.op == "DIFF_NET_SPACE" || R.op == "SAME_NET_SPACE") {
            auto* A = metal_load_edge(M, ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id); continue; }
            check_net_sidecar(A, R.layer_a, R.id);
            executed++;
            if (A->n_edges > 0) {
                struct { uint32_t n; int32_t gx, gy, ox, oy, c, ms, ws; } prm =
                    {A->n_edges, A->gx, A->gy, A->dx0, A->dy0, A->cell_nm, (int32_t)R.p1, (R.op == "SAME_NET_SPACE") ? 1 : 0};
                auto t0 = std::chrono::high_resolution_clock::now();
                id<MTLCommandBuffer> cb = [M.q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_nsp];
                [enc setBuffer:A->b_edges offset:0 atIndex:0]; [enc setBuffer:A->b_net offset:0 atIndex:1];
                [enc setBuffer:A->b_off offset:0 atIndex:2]; [enc setBuffer:A->b_ce offset:0 atIndex:3];
                [enc setBytes:&prm length:sizeof(prm) atIndex:4]; [enc setBuffer:b_vios offset:0 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(A->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; metal_commit_check(cb, "de.nsp");
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                hv = ((uint32_t*)[b_vios contents])[0];
                if (((uint32_t*)[b_vios contents])[1] > 0) {
                    fprintf(stderr, "ERROR: Sweep iteration budget exceeded in %s (%s)\n", R.id.c_str(), R.op.c_str());
                    io_corrupt = true;
                }
            }
        } else if (R.op == "NON_EMPTY") {
            auto* A = metal_load_edge(M, ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id); continue; }
            executed++;
            if (A->n_polys > 0) {
                uint32_t np = A->n_polys;
                auto t0 = std::chrono::high_resolution_clock::now();
                id<MTLCommandBuffer> cb = [M.q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_ne];
                [enc setBytes:&np length:4 atIndex:0]; [enc setBuffer:b_vios offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(np, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; metal_commit_check(cb, "de.ne");
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                hv = ((uint32_t*)[b_vios contents])[0];
                if (((uint32_t*)[b_vios contents])[1] > 0) {
                    fprintf(stderr, "ERROR: Sweep iteration budget exceeded in %s (%s)\n", R.id.c_str(), R.op.c_str());
                    io_corrupt = true;
                }
            }
        } else if (R.op == "MAX_EDGE_LEN") {
            auto* A = metal_load_edge(M, ecache, dir, R.layer_a, io_corrupt);
            if (!A) { skipped++; skipped_ids.push_back(R.id); continue; }
            executed++;
            if (A->n_edges > 0) {
                struct { uint32_t n, pad; int64_t ml; } prm = {A->n_edges, 0, R.p1};
                auto t0 = std::chrono::high_resolution_clock::now();
                id<MTLCommandBuffer> cb = [M.q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_el];
                [enc setBuffer:A->b_edges offset:0 atIndex:0]; [enc setBytes:&prm length:sizeof(prm) atIndex:1]; [enc setBuffer:b_vios offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(A->n_edges, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; metal_commit_check(cb, "de.el");
                ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                hv = ((uint32_t*)[b_vios contents])[0];
                if (((uint32_t*)[b_vios contents])[1] > 0) {
                    fprintf(stderr, "ERROR: Sweep iteration budget exceeded in %s (%s)\n", R.id.c_str(), R.op.c_str());
                    io_corrupt = true;
                }
            }
        } else {
            fprintf(stderr, "ERROR: Unknown rule op '%s' in %s\n", R.op.c_str(), R.id.c_str()); return 1;
        }
        total_ms += ms; total_vios += hv;
        if (hv > 0) failed_rules++;
        if (hv > 0 || ms >= 0.5)
            printf("  %-12s | %-17s | %-14s %-15s | vios=%6u | %6.2f ms\n",
                   R.id.c_str(), R.op.c_str(), R.layer_a.c_str(), R.layer_b.c_str(), hv, ms);
    }

    if (io_corrupt || executed == 0 || (skipped > 0 && !allow_missing)) {
        fprintf(stderr, "ERROR: DRC engine failed closed (corrupt=%d exec=%u skip=%u)\n", (int)io_corrupt, executed, skipped);
        return 1;
    }
    printf("==============================================================================\n");
    printf("  RULES EXECUTED: %u / %zu (SKIPPED: %u) | FAILED RULES: %u | TOTAL VIOS: %u | Metal GPU: %.2f ms!\n",
           executed, rules.size(), skipped, failed_rules, total_vios, total_ms);
    printf("  VERDICT: %s\n", total_vios == 0 ? "CLEAN (0 VIOLATIONS ACROSS ALL EXECUTED RULES!)" : "VIOLATIONS FOUND!");
    printf("==============================================================================\n");
    return total_vios == 0 ? 0 : 2;
}
