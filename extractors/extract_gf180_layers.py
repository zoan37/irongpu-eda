#!/usr/bin/env python3
"""
IronGPU-DRCEngine Complete Contextual & Connectivity Layer Extractor for GF180MCU (gf180mcuD)
Covers 100% of ALL 35 polygon/via/connectivity official GF180MCU DRC rule decks
(+ density.rb dummy/DCF.1a layers; geom.rb 98 layers run natively in irongpu_gds_audit):
  FEOL:   nwell, dnwell, lvpwell, dualgate, comp, poly2, nplus, pplus, sab, esd, nat
  BEOL:   contact, metal(1-4), metaltop(11K), via(1-4), mslot(1-5), guard_ring,
          dummy_comp, dummy_poly2, dummy_metal(1-5), dummy_exclude, mim_b
  ANALOG: hres, lres, pres, drc_bjt, lvs_bjt, mcell, efuse, ldnmos, ldpmos,
          sram_3p3, sram_5p0, otp_mk, ymtp_mk

Computes exact 32-bit electrical net IDs (IGNT0001 sidecar) via KLayout LayoutToNetlist
(fixing upstream connectivity.rb:14 dnwell_n bug) and short-circuits absent optional
device markers in microseconds so full-chip extraction stays fast.
"""
import os
import shutil
import struct
import sys
import time
try:
    import pya
except ImportError:
    import klayout.db as pya


def get_reg(ly, top, lnum, dnum, dss=None):
    li = ly.find_layer(lnum, dnum)
    if li is None or li < 0:
        return pya.Region()
    r = pya.Region(top.begin_shapes_rec(li), dss) if dss is not None else pya.Region(top.begin_shapes_rec(li))
    if dss is None:
        r.merge()
    return r


def um(val_um, dbu_nm):
    return int(round(val_um * 1000.0 / dbu_nm))


def emit_loop(pts, poly_id, edges_out, dbu_nm, flags=0):
    n = len(pts)
    if n < 3:
        return
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        x0 = int(round(p0.x * dbu_nm))
        y0 = int(round(p0.y * dbu_nm))
        x1 = int(round(p1.x * dbu_nm))
        y1 = int(round(p1.y * dbu_nm))
        if x0 == x1 and y0 == y1:
            continue
        if y0 == y1:
            d = 0 if x1 > x0 else 2
        elif x0 == x1:
            d = 1 if y1 > y0 else 3
        else:
            d = 4
        edges_out.append((x0, y0, x1, y1, poly_id, d, flags))


def _unlink_if_exists(path):
    """Break any stale hardlink before writing so reusing out_dir never corrupts sibling layers."""
    if path and os.path.lexists(path):
        os.unlink(path)


def _flatten_merge(reg):
    """Non-mutating flat merge: KLayout DeepRegion.merged() leaves identical overlapping
    shapes across sibling subcell instances unmerged unless flattened first."""
    reg_m = reg.dup()
    if reg_m.is_deep():
        reg_m.flatten()
    reg_m.merge()
    return reg_m


def size_inside_well(seed_reg, well_reg, dist_dbu, steps=40):
    """Exact GF180MCU comp.rb:568,591 incremental well-constrained geodesic propagation."""
    cur = seed_reg & well_reg
    if cur.is_empty():
        return cur
    step = max(1, (dist_dbu + steps - 1) // steps)
    rem = dist_dbu
    while rem > 0:
        d = min(step, rem)
        cur = cur.sized(d) & well_reg
        rem -= d
    return cur


def nonbox_geodesic_unreached(active_reg, tap_reg, well_reg, dist_dbu):
    """Return active polygons inside non-box (concave/U-shaped) wells unreachable by geodesic
    well-constrained tap propagation (convex/box wells have identical Euclidean & geodesic paths)."""
    if active_reg.is_empty() or well_reg.is_empty():
        return pya.Region()
    wm = _flatten_merge(well_reg)
    nonbox_polys = [p for p in wm.each() if not p.is_box()]
    if not nonbox_polys:
        return pya.Region()
    nonbox_w = pya.Region(nonbox_polys)
    act_nb = active_reg.interacting(nonbox_w)
    if act_nb.is_empty():
        return pya.Region()
    if tap_reg.is_empty():
        return act_nb
    reach = size_inside_well(tap_reg, nonbox_w, dist_dbu, steps=40)
    return act_nb.not_interacting(reach)


def build_well_index(well_reg):
    """Assign deterministic 1-based 32-bit well IDs to merged well polygons for cross-well isolation."""
    if well_reg.is_empty():
        return []
    wm = _flatten_merge(well_reg)
    out = []
    for idx, wp in enumerate(wm.each()):
        out.append((wp.bbox(), pya.Region(wp), idx + 1))
    return out


def find_region_id(poly, idx_list):
    if not idx_list:
        return 0
    pb = poly.bbox()
    preg = None
    for wb, wreg, wid in idx_list:
        if wb.overlaps(pb) or wb.touches(pb):
            if preg is None:
                preg = pya.Region(poly)
            if not (preg & wreg).is_empty():
                return wid
    return 0


def compute_connectivity_index(ly, top, layers_for_conn, dss):
    """
    Exact GF180MCU gf180mcuD connectivity via KLayout LayoutToNetlist (hierarchical DeepShapeStore!).
    Fixes upstream connectivity.rb:14 by connecting dnwell_n (= dnwell - lvpwell),
    NOT raw dnwell, to ncomp_con so NMOS S/D inside LVPWELL/DNWELL are never shorted to DNWELL.
    Returns dict: layer_key -> list of (bbox, pya.Region, net_id_u32).
    """
    needed_any = any(not layers_for_conn[k].is_empty()
                     for k in ("nwell", "dnwell_n", "lvpwell", "mvsd", "mvpsd", "natcomp_con"))
    if not needed_any:
        return {}

    # Dedicated DeepShapeStore for LayoutToNetlist so subsequent sized()/interacting() DRC ops
    # on the main dss NEVER mutate or invalidate l2n's internal connectivity hierarchy!
    l2n_dss = pya.DeepShapeStore()
    l2n_dss.threads = dss.threads
    g_l2n = lambda lnum, dnum=0: get_reg(ly, top, lnum, dnum, l2n_dss)
    c_dn = g_l2n(12, 0); c_nw = g_l2n(21, 0); c_lpw = g_l2n(204, 0)
    c_cp = g_l2n(22, 0); c_np = g_l2n(32, 0); c_pp = g_l2n(31, 0); c_pl = g_l2n(30, 0)
    c_nat = g_l2n(5, 0); c_mvsd = g_l2n(210, 0); c_mvpsd = g_l2n(11, 39)
    c_co = g_l2n(33, 0); c_m1 = g_l2n(34, 0); c_v1 = g_l2n(35, 0)
    c_m2 = g_l2n(36, 0); c_v2 = g_l2n(38, 0); c_m3 = g_l2n(42, 0); c_v3 = g_l2n(40, 0)
    c_m4 = g_l2n(46, 0); c_v4 = g_l2n(41, 0); c_m5 = g_l2n(81, 0); c_ft = g_l2n(75, 0)
    l2n = pya.LayoutToNetlist(l2n_dss)

    def reg_layer(name, r):
        if r.is_empty():
            return None
        return r

    l_dnwell_n   = reg_layer("dnwell_n", c_dn - c_lpw)
    l_nwell      = reg_layer("nwell", c_nw)
    l_lvp_out    = reg_layer("lvp_out", c_lpw.not_interacting(c_dn))
    l_lvp_dn     = reg_layer("lvp_dn", c_lpw.interacting(c_dn))
    l_mvsd       = reg_layer("mvsd", c_mvsd)
    l_mvpsd      = reg_layer("mvpsd", c_mvpsd)
    l_ncomp_con  = reg_layer("ncomp_con", (c_cp & c_np) - c_pl)
    l_pcomp_con  = reg_layer("pcomp_con", (c_cp & c_pp) - c_pl)
    l_nat_con    = reg_layer("nat_con", (c_nat & c_cp) - c_pl)
    l_poly2      = reg_layer("poly2", c_pl)
    l_contact    = reg_layer("contact", c_co)
    l_m1         = reg_layer("m1", c_m1)
    l_v1         = reg_layer("v1", c_v1)
    l_m2         = reg_layer("m2", c_m2)
    l_v2         = reg_layer("v2", c_v2)
    l_m3         = reg_layer("m3", c_m3)
    l_v3         = reg_layer("v3", c_v3)
    l_m4         = reg_layer("m4", c_m4)
    v4_no_mim    = (c_v4 - c_ft) if (not c_v4.is_empty() and not c_ft.is_empty()) else c_v4
    v4_mim       = (c_v4 & c_ft) if (not c_v4.is_empty() and not c_ft.is_empty()) else pya.Region()
    l_v4_nomim   = reg_layer("v4_nomim", v4_no_mim)
    l_v4_mim     = reg_layer("v4_mim", v4_mim)
    l_m5         = reg_layer("m5", c_m5)
    l_fusetop    = reg_layer("fusetop", c_ft)

    self_connected = set()

    def conn(a, b):
        # Always self-connect each non-empty layer once so abutting/overlapping shapes on the
        # same layer (e.g. fractured M1 rails) unify into a single electrical net!
        if a is not None and id(a) not in self_connected:
            l2n.connect(a)
            self_connected.add(id(a))
        if b is not None and id(b) not in self_connected:
            l2n.connect(b)
            self_connected.add(id(b))
        if a is not None and b is not None:
            l2n.connect(a, b)

    # Exact connectivity.rb stack for gf180mcuD (5LM, MIM-B) with dnwell_n & MIM-B Via4 fixes!
    conn(l_dnwell_n, l_ncomp_con)
    conn(l_nwell,    l_ncomp_con)
    conn(l_mvsd,     l_ncomp_con)
    conn(l_lvp_out,  l_pcomp_con)
    conn(l_lvp_dn,   l_pcomp_con)
    conn(l_mvpsd,    l_pcomp_con)
    conn(l_ncomp_con, l_contact)
    conn(l_pcomp_con, l_contact)
    conn(l_nat_con,   l_contact)
    conn(l_poly2,     l_contact)
    conn(l_contact,   l_m1)
    conn(l_m1,        l_v1)
    conn(l_v1,        l_m2)
    conn(l_m2,        l_v2)
    conn(l_v2,        l_m3)
    conn(l_m3,        l_v3)
    conn(l_v3,        l_m4)
    conn(l_m4,        l_v4_nomim)
    conn(l_v4_nomim,  l_m5)
    conn(l_fusetop,   l_v4_mim)
    conn(l_v4_mim,    l_m5)
    l2n.extract_netlist()

    nl = l2n.netlist()
    if nl is None or nl.top_circuit_count() == 0:
        return {}
    itop = l2n.internal_top_cell()
    itop_idx = itop.cell_index() if itop is not None else -1
    layers_map = {
        "nwell": l_nwell,
        "dnwell": l_dnwell_n,
        "lvpwell_dn": l_lvp_dn,
        "mvsd": l_mvsd,
        "mvpsd": l_mvpsd,
        "natcomp_con": l_nat_con,
    }
    layer_idx_map = {}
    for k, lr in layers_map.items():
        if lr is not None:
            layer_idx_map[k] = l2n.layer_of(lr)

    return {
        "l2n_dss": l2n_dss,
        "l2n": l2n,
        "itop": itop,
        "itop_idx": itop_idx,
        "key_to_id": {},
        "layers": layers_map,
        "layer_idx": layer_idx_map,
    }


def interior_probe_points(poly):
    """Return guaranteed strictly-interior probe point(s) for any simple, concave, or hollow polygon."""
    if poly.is_box():
        b = poly.bbox()
        return [pya.Point((b.left + b.right) // 2, (b.bottom + b.top) // 2)]
    pts = []
    # Decompose into trapezoids so concave/ring polygons NEVER probe inside a central hole!
    for t in pya.Region(poly).decompose_trapezoids_to_region().each():
        tb = t.bbox()
        if t.is_box():
            pts.append(pya.Point((tb.left + tb.right) // 2, (tb.bottom + tb.top) // 2))
        else:
            # Midpoint of horizontal trapezoid scanline at y = (bottom + top) // 2
            ym = (tb.bottom + tb.top) // 2
            xs = []
            for e in t.each_edge():
                if (e.p1.y <= ym < e.p2.y) or (e.p2.y <= ym < e.p1.y):
                    x_hit = e.p1.x + (e.p2.x - e.p1.x) * (ym - e.p1.y) / (e.p2.y - e.p1.y)
                    xs.append(x_hit)
            if len(xs) >= 2:
                xs.sort()
                pts.append(pya.Point(int(round(0.5 * (xs[0] + xs[1]))), ym))
            else:
                pts.append(pya.Point((tb.left + tb.right) // 2, ym))
        if len(pts) >= 3:
            break
    if not pts:
        b = poly.bbox()
        pts.append(pya.Point((b.left + b.right) // 2, (b.bottom + b.top) // 2))
    return pts


def probe_poly_net_id(poly, conn_ctx, layer_key):
    """
    O(1) globally unique 32-bit net ID probe across arbitrary hierarchy & concave/ring wells.
    Never aliases local subcircuit nets across distinct cell instances!
    """
    if not conn_ctx:
        return 0
    lreg = conn_ctx["layers"].get(layer_key)
    if lreg is None:
        return 0
    l2n = conn_ctx["l2n"]
    itop = conn_ctx["itop"]
    itop_idx = conn_ctx["itop_idx"]
    li = conn_ctx["layer_idx"].get(layer_key, -1)
    key_to_id = conn_ctx["key_to_id"]

    pts_to_try = []
    if layer_key == "dnwell":
        # DNwell is mapped to conductive dnwell_n = dnwell - lvpwell; probe strictly inside
        # the residual (poly & dnwell_n) so triple-well centered LVPwell holes never return None!
        try:
            sub = (pya.Region(poly) & lreg).merged()
            for sp in sub.each():
                pts_to_try.extend(interior_probe_points(sp))
                if len(pts_to_try) >= 6:
                    break
        except Exception:
            pass
    if not pts_to_try:
        pts_to_try = interior_probe_points(poly)

    for pt in pts_to_try:
        try:
            net = l2n.probe_net(lreg, pt)
            if net is None:
                continue
            nc = net.circuit()
            if nc.cell_index == itop_idx:
                gkey = ("TOP", net.cluster_id)
            else:
                gkey = None
                if itop is not None and li >= 0:
                    it = itop.begin_shapes_rec_touching(li, pya.Box(pt.x, pt.y, pt.x + 1, pt.y + 1))
                    while not it.at_end():
                        prefix = []
                        for pe in it.path():
                            ci = pe.cell_inst().cell_index
                            prefix.append((ci, str(pe.specific_trans())))
                            if ci == nc.cell_index:
                                gkey = (tuple(prefix), nc.cell_index, net.cluster_id)
                                break
                        if gkey is not None:
                            break
                        it.next()
                if gkey is None:
                    # Fallback: unique per-polygon key so distinct subcell instances NEVER alias
                    gkey = ("UNIQ", pt.x, pt.y, nc.cell_index, net.cluster_id)
            nid = key_to_id.get(gkey)
            if nid is None:
                nid = len(key_to_id) + 1
                key_to_id[gkey] = nid
            return nid
        except Exception:
            pass
    return 0


_EDGE_PACK = struct.Struct("<iiiiIHH").pack
_BOX4_PACK = struct.Struct("<iiiiIHHiiiiIHHiiiiIHHiiiiIHH").pack
_U32_PACK = struct.Struct("<I").pack


def sub_r(a, b):
    """Identity-preserving subtraction: avoids copying/re-serializing when b is empty."""
    return a if b.is_empty() else (a - b)


def write_region_edges(reg, out_path, dx0, dy0, dx1, dy1, dbu_nm, net_index=None, nets_path=None,
                       conn_ctx=None, conn_key=None, unreached_idx=None):
    _unlink_if_exists(out_path)
    if nets_path:
        _unlink_if_exists(nets_path)
    if reg.is_empty():
        with open(out_path, "wb") as f:
            f.write(struct.pack("<8sIIiiii", b"IGED0001", 0, 0, dx0, dy0, dx1, dy1))
        if nets_path:
            with open(nets_path, "wb") as nf:
                nf.write(struct.pack("<8sI", b"IGNT0001", 0))
        return 0, 0
    reg_m = _flatten_merge(reg)
    poly_nets = []
    pid = 0
    total_edges = 0
    need_conn = (conn_ctx is not None and conn_key is not None)
    need_widx = (not need_conn) and bool(net_index)
    need_unr = bool(unreached_idx)
    unit_dbu = (abs(dbu_nm - 1.0) < 1e-9)
    pack = _EDGE_PACK
    box4 = _BOX4_PACK
    buf = bytearray()
    FLUSH_BYTES = 16 * 1024 * 1024  # 16 MB streaming chunks -> tiny peak RAM even on 8.6M contacts!

    with open(out_path, "wb") as f:
        f.write(struct.pack("<8sIIiiii", b"IGED0001", 0, 0, dx0, dy0, dx1, dy1))
        for poly in reg_m.each():
            if need_conn:
                nid = probe_poly_net_id(poly, conn_ctx, conn_key)
            elif need_widx:
                nid = find_region_id(poly, net_index)
                if need_unr and find_region_id(poly, unreached_idx) != 0:
                    nid = 0x80000000 | ((pid + 1) & 0x7FFFFFFF)
            else:
                nid = 0
            if nets_path:
                poly_nets.append(nid)
            wflags = ((nid & 0x7FFF) << 1) if nid <= 0x7FFF else 0
            if poly.is_box():
                b = poly.bbox()
                if unit_dbu:
                    x0, y0, x1, y1 = b.left, b.bottom, b.right, b.top
                else:
                    x0 = int(round(b.left * dbu_nm)); y0 = int(round(b.bottom * dbu_nm))
                    x1 = int(round(b.right * dbu_nm)); y1 = int(round(b.top * dbu_nm))
                if x1 > x0 and y1 > y0:
                    buf += box4(
                        x0, y0, x1, y0, pid, 0, wflags,
                        x1, y0, x1, y1, pid, 1, wflags,
                        x1, y1, x0, y1, pid, 2, wflags,
                        x0, y1, x0, y0, pid, 3, wflags,
                    )
                    total_edges += 4
            else:
                edges = []
                hull = list(poly.each_point_hull())
                area2 = sum(hull[i].x * hull[(i + 1) % len(hull)].y - hull[(i + 1) % len(hull)].x * hull[i].y
                            for i in range(len(hull)))
                if area2 < 0:
                    hull.reverse()
                emit_loop(hull, pid, edges, dbu_nm, flags=wflags)
                for hi in range(poly.holes()):
                    hole = list(poly.each_point_hole(hi))
                    harea2 = sum(hole[i].x * hole[(i + 1) % len(hole)].y - hole[(i + 1) % len(hole)].x * hole[i].y
                                 for i in range(len(hole)))
                    if harea2 > 0:
                        hole.reverse()
                    emit_loop(hole, pid, edges, dbu_nm, flags=wflags | 1)
                if edges:
                    buf += b"".join(pack(*e) for e in edges)
                    total_edges += len(edges)
            pid += 1
            if len(buf) >= FLUSH_BYTES:
                f.write(buf)
                buf.clear()
        if buf:
            f.write(buf)
            buf.clear()
        f.seek(8)
        f.write(struct.pack("<II", total_edges, pid))
    if nets_path:
        with open(nets_path, "wb") as nf:
            nf.write(struct.pack("<8sI", b"IGNT0001", pid))
            if poly_nets:
                nf.write(struct.pack(f"<{pid}I", *poly_nets))
    return pid, total_edges


def write_region_vias(reg, out_path, dx0, dy0, dx1, dy1, dbu_nm):
    _unlink_if_exists(out_path)
    if reg.is_empty():
        with open(out_path, "wb") as f:
            f.write(struct.pack("<8sIiiii", b"IGVI0001", 0, dx0, dy0, dx1, dy1))
        return 0
    reg_m = _flatten_merge(reg)
    vias = []
    for p in reg_m.each():
        b = p.bbox()
        x0 = int(round(b.left * dbu_nm))
        y0 = int(round(b.bottom * dbu_nm))
        if not p.is_box():
            vias.append((x0, y0, x0 + 1, y0 + 1))
        else:
            vias.append((
                x0, y0,
                int(round(b.right * dbu_nm)),
                int(round(b.top * dbu_nm)),
            ))
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8sIiiii", b"IGVI0001", len(vias), dx0, dy0, dx1, dy1))
        for v in vias:
            f.write(struct.pack("<4i", *v))
    return len(vias)


def poly_90_corners_in_region(poly_reg, target_reg, dbu_nm):
    """
    Exact PL.6 (fixes upstream poly2.rb:153 100 nm edge blind spot!) using fast C++ KLayout corners():
    Finds ANY 90-deg (or -90-deg) vertex corner of poly_reg lying strictly inside target_reg (1 DBU box!).
    """
    if poly_reg.is_empty() or target_reg.is_empty():
        return pya.Region()
    ov = poly_reg & target_reg
    if ov.is_empty():
        return pya.Region()
    # C++ hierarchical corner extraction (1 DBU markers, NOT 100 nm bloat -> catches bends near COMP edge!)
    c_pos = poly_reg.corners(89.9, 90.1, 1)
    c_neg = poly_reg.corners(-90.1, -89.9, 1)
    c_all = c_pos | c_neg
    if c_all.is_empty():
        return pya.Region()
    return c_all.inside(target_reg)


def gate_len_vio(gate_reg, comp_reg, min_l_um, dbu_nm):
    """Exact channel-length check (poly2.rb PL.2, nat.rb NAT.4/5, esd.rb ESD.pl, OTP/YMTP):
    measures ONLY gate edges inside COMP, never confusing narrow channel width W with length L!"""
    if gate_reg.is_empty() or comp_reg.is_empty():
        return pya.Region()
    ge = gate_reg.edges().inside_part(comp_reg)
    if ge.is_empty():
        return pya.Region()
    return edges_to_boxes(ge.width_check(um(min_l_um, dbu_nm)).edges())


def edges_to_boxes(edges_obj, bloat=1):
    """Convert a pya.Edges selection into small marker polygons for NON_EMPTY GPU check."""
    if edges_obj.is_empty():
        return pya.Region()
    r = pya.Region()
    for e in edges_obj.each():
        b = e.bbox().enlarged(bloat, bloat)
        r.insert(b)
    r.merge()
    return r


def main():
    if len(sys.argv) < 3:
        print("Usage: extract_gf180_layers.py <chip_top.gds> <out_dir>")
        sys.exit(1)
    gds_path, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    ly = pya.Layout()
    ly.read(gds_path)
    top = ly.top_cell()
    dss = pya.DeepShapeStore()
    dss.threads = os.cpu_count() or 8
    dbu_nm = ly.dbu * 1000.0
    bb = top.bbox()
    dx0, dy0 = int(round(bb.left * dbu_nm)), int(round(bb.bottom * dbu_nm))
    dx1, dy1 = int(round(bb.right * dbu_nm)), int(round(bb.top * dbu_nm))
    extent_reg = pya.Region(bb)
    print(f"[GF180-Extract] {gds_path} | dbu={dbu_nm:.2f} nm | die=({dx0}..{dx1}, {dy0}..{dy1}) nm | deep threads={dss.threads}")

    # =========================================================================
    # 1. ALL Official GF180MCU (gf180mcuD, 5LM 11K MIM-B) Drawn Layers
    # =========================================================================
    nwell          = get_reg(ly, top, 21, 0, dss)
    dnwell         = get_reg(ly, top, 12, 0, dss)
    lvpwell        = get_reg(ly, top, 204, 0, dss)
    dualgate       = get_reg(ly, top, 55, 0, dss)
    v5_xtor        = get_reg(ly, top, 112, 1, dss)
    comp           = get_reg(ly, top, 22, 0, dss)
    comp_dummy     = get_reg(ly, top, 22, 4, dss)
    poly2_drawn    = get_reg(ly, top, 30, 0, dss)
    poly2_dummy    = get_reg(ly, top, 30, 4, dss)
    pplus          = get_reg(ly, top, 31, 0, dss)
    nplus          = get_reg(ly, top, 32, 0, dss)
    sab            = get_reg(ly, top, 49, 0, dss)
    esd            = get_reg(ly, top, 24, 0, dss)
    esd_mk         = get_reg(ly, top, 24, 5, dss)
    nat            = get_reg(ly, top, 5, 0, dss)
    resistor       = get_reg(ly, top, 62, 0, dss)
    fusetop        = get_reg(ly, top, 75, 0, dss)
    fusewindow_d   = get_reg(ly, top, 96, 1, dss)
    polyfuse       = get_reg(ly, top, 220, 0, dss)
    mvsd           = get_reg(ly, top, 210, 0, dss)
    mvpsd          = get_reg(ly, top, 11, 39, dss)
    schottky_diode = get_reg(ly, top, 241, 0, dss)
    res_mk         = get_reg(ly, top, 110, 5, dss)
    ndmy           = get_reg(ly, top, 111, 5, dss)
    pmndmy         = get_reg(ly, top, 152, 5, dss)
    cap_mk         = get_reg(ly, top, 117, 5, dss)
    mos_cap_mk     = get_reg(ly, top, 166, 5, dss)
    ind_mk         = get_reg(ly, top, 151, 5, dss)
    drc_bjt        = get_reg(ly, top, 127, 5, dss)
    lvs_bjt        = get_reg(ly, top, 118, 5, dss)
    guard_ring_mk  = get_reg(ly, top, 167, 5, dss)
    otp_mk         = get_reg(ly, top, 173, 5, dss)
    mtpmark        = get_reg(ly, top, 122, 5, dss)
    neo_ee_mk      = get_reg(ly, top, 88, 17, dss)
    sramcore       = get_reg(ly, top, 108, 5, dss)
    lvs_io         = get_reg(ly, top, 119, 5, dss)
    lvs_source     = get_reg(ly, top, 100, 8, dss)
    well_diode_mk  = get_reg(ly, top, 153, 51, dss)
    ldmos_xtor     = get_reg(ly, top, 226, 0, dss)
    plfuse         = get_reg(ly, top, 125, 5, dss)
    efuse_mk       = get_reg(ly, top, 80, 5, dss)
    mcell_feol_mk  = get_reg(ly, top, 11, 17, dss)
    ymtp_mk        = get_reg(ly, top, 86, 17, dss)
    pad            = get_reg(ly, top, 37, 0, dss)
    ubmpperi       = get_reg(ly, top, 183, 0, dss)
    ubmparray      = get_reg(ly, top, 184, 0, dss)
    ubmeplate      = get_reg(ly, top, 185, 0, dss)

    contact        = get_reg(ly, top, 33, 0, dss)
    m1_drawn       = get_reg(ly, top, 34, 0, dss)
    m1_slot        = get_reg(ly, top, 34, 3, dss)
    m1_dummy       = get_reg(ly, top, 34, 4, dss)
    via1           = get_reg(ly, top, 35, 0, dss)
    m2_drawn       = get_reg(ly, top, 36, 0, dss)
    m2_slot        = get_reg(ly, top, 36, 3, dss)
    m2_dummy       = get_reg(ly, top, 36, 4, dss)
    via2           = get_reg(ly, top, 38, 0, dss)
    m3_drawn       = get_reg(ly, top, 42, 0, dss)
    m3_slot        = get_reg(ly, top, 42, 3, dss)
    m3_dummy       = get_reg(ly, top, 42, 4, dss)
    via3           = get_reg(ly, top, 40, 0, dss)
    m4_drawn       = get_reg(ly, top, 46, 0, dss)
    m4_slot        = get_reg(ly, top, 46, 3, dss)
    m4_dummy       = get_reg(ly, top, 46, 4, dss)
    via4           = get_reg(ly, top, 41, 0, dss)
    m5_drawn       = get_reg(ly, top, 81, 0, dss)
    m5_slot        = get_reg(ly, top, 81, 3, dss)
    m5_dummy       = get_reg(ly, top, 81, 4, dss)

    E = pya.Region()

    # =========================================================================
    # 2. Core Generic Layers (generic_layers.rb)
    # =========================================================================
    comp_all   = comp | comp_dummy
    poly2_all  = poly2_drawn | poly2_dummy
    m1_all     = m1_drawn | m1_dummy
    m2_all     = m2_drawn | m2_dummy
    m3_all     = m3_drawn | m3_dummy
    m4_all     = m4_drawn | m4_dummy
    m5_all     = m5_drawn | m5_dummy

    dnwell_n   = dnwell - lvpwell
    dnwell_p   = dnwell & lvpwell
    all_nwell  = dnwell_n | nwell
    ncomp      = comp & nplus
    pcomp      = comp & pplus
    ncomp_con  = ncomp - poly2_drawn
    pcomp_con  = pcomp - poly2_drawn
    tgate      = (poly2_drawn & comp) - res_mk

    nactive    = ncomp - all_nwell
    ngate      = nactive & tgate
    ptap       = (pcomp - all_nwell) - res_mk
    pactive    = pcomp & all_nwell
    pgate      = pactive & tgate
    ntap       = (ncomp & all_nwell) - res_mk
    ntap_dn    = ntap & dnwell_n
    natcomp    = nat & comp
    natcomp_con = natcomp - poly2_drawn

    mv_mask    = dualgate | v5_xtor
    dnwell_3p3v = dnwell.not_interacting(mv_mask)
    dnwell_56v  = dnwell.interacting(mv_mask)
    lvpwell_dn  = lvpwell.interacting(dnwell)
    lvpwell_out = lvpwell.not_interacting(dnwell)
    lvpwell_dn3p3v = lvpwell & dnwell_3p3v
    lvpwell_dn56v  = lvpwell & dnwell_56v
    nwell_dn    = nwell.interacting(dnwell)
    nwell_n_dn  = nwell.not_interacting(dnwell)

    t_phase = time.perf_counter()
    # Exact 32-bit electrical connectivity for ALL 6 connectivity decks + YMTP fix!
    conn_idx = compute_connectivity_index(ly, top, {
        "dnwell_n": dnwell_n, "nwell": nwell, "lvpwell": lvpwell,
        "lvpwell_out": lvpwell_out, "lvpwell_dn": lvpwell_dn,
        "mvsd": mvsd, "mvpsd": mvpsd,
        "ncomp_con": ncomp_con, "pcomp_con": pcomp_con, "natcomp_con": natcomp_con,
        "poly2_drawn": poly2_drawn, "contact": contact,
        "metal1_drawn": m1_drawn, "via1": via1,
        "metal2_drawn": m2_drawn, "via2": via2,
        "metal3_drawn": m3_drawn, "via3": via3,
        "metal4_drawn": m4_drawn, "via4": via4,
        "metal5_drawn": m5_drawn, "fusetop": fusetop,
    }, dss)
    print(f"[GF180-Extract] Connectivity done in {time.perf_counter() - t_phase:.1f}s", flush=True)
    t_phase = time.perf_counter()

    # =========================================================================
    # 3. FEOL Decks (nwell, dnwell, lvpwell, dualgate, comp, poly2, nplus, pplus, sab, esd, nat)
    # =========================================================================
    nwell_lv      = nwell.not_interacting(mv_mask)
    nwell_mv      = nwell.interacting(mv_mask)
    nwell_n_dn_lv = nwell_n_dn.not_interacting(mv_mask)
    nwell_n_dn_mv = nwell_n_dn.interacting(mv_mask)
    nwell_n_dn_lv_noymtp = sub_r(nwell_n_dn_lv, ymtp_mk)
    nwell_n_dn_mv_noymtp = sub_r(nwell_n_dn_mv, ymtp_mk)
    nw_res_mk     = res_mk.interacting(nwell).not_inside(nwell) if not res_mk.is_empty() else E
    nwell_res_lv  = (nwell_lv.outside(dnwell) & nw_res_mk) if not nw_res_mk.is_empty() else E
    nwell_res_mv  = (nwell_mv.outside(dnwell) & nw_res_mk) if not nw_res_mk.is_empty() else E
    nwell_in_dn_lv = nwell_lv.interacting(dnwell)
    nwell_in_dn_mv = nwell_mv.interacting(dnwell)
    nw6_vio       = (nwell.interacting(res_mk) & dnwell) if (not res_mk.is_empty() and not dnwell.is_empty()) else E

    # DN.3: DNWELL must be enclosed by a PCOMP ring not enclosing unrelated NCOMP/NWELL/NAT
    # Exact KLayout dnwell.drc parity: pcomp.holes.not(pcomp).interacting(dnwell, 1..1).extents
    dn3_vio = E
    if not dnwell.is_empty():
        p_holes = pcomp.holes() - pcomp
        good_rings = p_holes.interacting(dnwell, 1, 1).extents()
        bad_other = p_holes.covering((nat | ncomp | nwell).not_interacting(dnwell))
        dn3_vio = dnwell.not_inside(good_rings) | dnwell.inside(bad_other)

    lvp_dn_lv = lvpwell_dn.not_interacting(mv_mask)
    lvp_dn_mv = lvpwell_dn.interacting(mv_mask)
    lvp_out_dn = lvpwell.outside(dnwell)
    lpw5_vio = E
    if not res_mk.is_empty() and not lvpwell.is_empty():
        pwell_res = (lvpwell.interacting(pcomp) & res_mk) - (poly2_drawn | resistor | sab)
        lpw5_vio = pwell_res - dnwell

    # Dualgate (fixing DV.6 .outside(dnwell) & DV.7 partial overlap!)
    dn_in_dg    = dnwell.interacting(dualgate)
    comp_dv     = comp - (pcomp.outside(nwell).outside(dnwell))
    comp_in_dg  = comp_dv.interacting(dualgate)
    comp_out_dg = comp.outside(dualgate)
    poly_in_dg  = poly2_drawn.interacting(dualgate)
    dv7_vio     = (comp_dv.interacting(dualgate) - dualgate) if not dualgate.is_empty() else E
    dv9_vio     = (nwell.covering(pgate & dualgate).covering(pgate.not_inside(mv_mask))) if not dualgate.is_empty() else E

    # COMP (comp.rb)
    comp_lv      = comp.not_interacting(mv_mask)
    comp_mv      = comp.interacting(mv_mask)
    comp_mv_nomv = sub_r(comp_mv, mvsd | mvpsd)
    comp_moscap  = (comp & mos_cap_mk) if not mos_cap_mk.is_empty() else E
    comp_nomoscap = sub_r(comp, mos_cap_mk)
    comp_lv_nootp = sub_r(comp_lv, otp_mk)
    comp_mv_nootp = sub_r(comp_mv, otp_mk)
    df2a_lv_vio  = edges_to_boxes(((comp_lv - poly2_drawn).edges() & tgate.edges()).with_length(0, um(0.22, dbu_nm), False)) if not tgate.is_empty() else E
    df2a_mv_vio  = edges_to_boxes(((comp_mv - poly2_drawn).edges() & tgate.edges()).with_length(0, um(0.30, dbu_nm), False)) if not tgate.is_empty() else E
    df3b_vio     = comp & ((ntap.not_outside(pactive) | ptap.not_outside(nactive)) | ((ncomp.interacting(pcomp) & mos_cap_mk) if not mos_cap_mk.is_empty() else E))
    comp_bjt_lv  = (comp_lv & drc_bjt) if not drc_bjt.is_empty() else E
    df3c_mv_vio  = (comp_mv & drc_bjt.interacting(comp_mv, 2)) if not drc_bjt.is_empty() else E

    ntap_dn_lv   = ntap_dn & dnwell_3p3v
    ntap_dn_mv   = ntap_dn & dnwell_56v
    pcomp_dn_lv  = pcomp & dnwell_3p3v
    pcomp_dn_mv  = pcomp & dnwell_56v
    pcomp_dn_mv_nosr = pcomp_dn_mv - sramcore
    ptap_dn_lv   = ptap & lvpwell_dn3p3v
    ptap_dn_mv   = ptap & lvpwell_dn56v
    ncomp_lpw_lv = ncomp & lvpwell_dn3p3v
    ncomp_lpw_mv = (ncomp & lvpwell_dn56v) - sramcore

    sram_lv      = sramcore.not_overlapping(v5_xtor) if not sramcore.is_empty() else E
    sram_mv      = sramcore.overlapping(v5_xtor) if not sramcore.is_empty() else E
    nw_nosr_lv   = nwell_n_dn_lv - sramcore
    nw_nosr_mv   = nwell_n_dn_mv - sramcore
    pcomp_in_nw_lv = (pcomp & nw_nosr_lv).outside(dnwell)
    pcomp_in_nw_mv = (pcomp & nw_nosr_mv).outside(dnwell)
    df4d_nw_lv   = nwell_n_dn_lv - ymtp_mk - neo_ee_mk
    df4d_nw_mv   = nwell_n_dn_mv - ymtp_mk - neo_ee_mk
    ncomp_in_nw_lv = (ncomp & df4d_nw_lv).outside(dnwell)
    ncomp_in_nw_mv = (ncomp & df4d_nw_mv).outside(dnwell)

    df6_excl     = otp_mk | ymtp_mk | sramcore | mvsd | mvpsd | res_mk
    comp_df6_lv  = (comp_lv & comp.interacting(tgate)) - df6_excl
    poly_df6_lv  = poly2_drawn.interacting(comp_df6_lv).outside(df6_excl)
    comp_df6_mv  = (comp_mv & comp.interacting(tgate)) - df6_excl
    poly_df6_mv  = poly2_drawn.interacting(comp_df6_mv).outside(df6_excl)

    comp_nootp   = comp - otp_mk
    df11_vio     = edges_to_boxes((ncomp.edges() & pcomp.edges()).with_length(0, um(0.30, dbu_nm), False))
    df12_vio     = comp.not_interacting(schottky_diode) - nplus - pplus

    # Latch-up tap distance (DF.13 & DF.14 — fixing DF.14 isolated LVPWELL cross-well leak!)
    pactive_lv   = pactive.not_interacting(mv_mask)
    pactive_mv   = pactive.interacting(mv_mask)
    nactive_lv   = nactive.not_interacting(mv_mask)
    nactive_mv   = nactive.interacting(mv_mask)
    nactive_psub_lv = nactive_lv.outside(dnwell)
    nactive_psub_mv = nactive_mv.outside(dnwell)
    ptap_psub    = ptap.outside(dnwell)
    nactive_lpw_lv = nactive_lv & dnwell_p
    nactive_lpw_mv = nactive_mv & dnwell_p
    ptap_lpw     = ptap & dnwell_p

    # DF.16..19
    ncomp_out_nw = (ncomp - nwell) - dnwell
    pcomp_out_nw = (pcomp - nwell) - dnwell
    ncomp_out_nw_lv = ncomp_out_nw.not_interacting(mv_mask) - ymtp_mk - sramcore
    ncomp_out_nw_mv = ncomp_out_nw.interacting(mv_mask) - ymtp_mk - sramcore
    pcomp_out_nw_lv = pcomp_out_nw.not_interacting(mv_mask)
    pcomp_out_nw_mv = pcomp_out_nw.interacting(mv_mask)

    # Poly2 (poly2.rb)
    poly2_lv      = poly2_drawn.not_interacting(mv_mask)
    poly2_mv      = poly2_drawn.interacting(mv_mask)
    poly2_pl1_lv  = poly2_lv.outside(plfuse) - ymtp_mk
    poly2_pl1_mv  = poly2_mv.outside(plfuse) - ymtp_mk
    poly2_pl1a_lv = (poly2_lv.inside(plfuse)) if not plfuse.is_empty() else E
    poly2_pl1a_mv = (poly2_mv.inside(plfuse)) if not plfuse.is_empty() else E

    gate_lv       = (tgate.interacting(poly2_lv) - otp_mk - ymtp_mk)
    ngate_56v     = ngate & dualgate
    pgate_56v     = pgate & dualgate
    gate_5v_n     = ngate_56v & v5_xtor
    gate_5v_p     = pgate_56v & v5_xtor
    gate_6v_n     = ngate_56v - v5_xtor
    gate_6v_p     = pgate_56v - v5_xtor
    pl2_lv_vio    = gate_len_vio(gate_lv, comp, 0.28, dbu_nm)
    pl2_5vn_vio   = gate_len_vio(gate_5v_n, comp, 0.60, dbu_nm)
    pl2_5vp_vio   = gate_len_vio(gate_5v_p, comp, 0.50, dbu_nm)
    pl2_6vn_vio   = gate_len_vio(gate_6v_n, comp, 0.70, dbu_nm)
    pl2_6vp_vio   = gate_len_vio(gate_6v_p, comp, 0.55, dbu_nm)
    poly_pl3a     = (tgate | (poly2_drawn - comp)) - otp_mk

    # PL.4_LV / PL.4_MV exact 220 nm gate endcap check (matches poly2.rb:106-119!)
    poly_pl_lv    = poly2_lv.not_interacting(otp_mk).not_interacting(ymtp_mk)
    poly_pl_mv    = poly2_mv.not_interacting(otp_mk).not_interacting(ymtp_mk)
    comp_pl       = comp.not_interacting(otp_mk).not_interacting(ymtp_mk)
    d220          = um(0.22, dbu_nm)
    pl4_lv_vio    = E
    if not poly_pl_lv.is_empty() and not comp_pl.is_empty():
        g_e = comp_pl.edges() & poly_pl_lv
        if not g_e.is_empty():
            pl4_lv_vio = (g_e.extended_out(d220) & comp_pl.sized(d220)) - poly_pl_lv
    pl4_mv_vio    = E
    if not poly_pl_mv.is_empty() and not comp_pl.is_empty():
        g_e = comp_pl.edges().outside(mvsd).outside(mvpsd) & poly_pl_mv
        if not g_e.is_empty():
            pl4_mv_vio = (g_e.extended_out(d220) & comp_pl.sized(d220)) - poly_pl_mv

    poly_pl5a_mv  = poly_pl_mv.outside(sramcore).outside(mvsd).outside(mvpsd)
    pl6_vio       = poly_90_corners_in_region(poly2_drawn - ymtp_mk, comp - ymtp_mk, dbu_nm)
    # PL.7 (both +45-deg and -45-deg bent gate min width 300/700nm)
    pl7_lv_vio    = E
    pl7_mv_vio    = E
    if not tgate.is_empty():
        nom_g = tgate - dualgate
        thk_g = tgate & dualgate
        be_lv_all = nom_g.edges().inside_part(comp)
        be_lv = be_lv_all.with_angle(25, 65, False) | be_lv_all.with_angle(-65, -25, False)
        if not be_lv.is_empty():
            pl7_lv_vio = edges_to_boxes(be_lv.width_check(um(0.30, dbu_nm)).edges())
        be_mv_all = thk_g.edges().inside_part(comp)
        be_mv = be_mv_all.with_angle(25, 65, False) | be_mv_all.with_angle(-65, -25, False)
        if not be_mv.is_empty():
            pl7_mv_vio = edges_to_boxes(be_mv.width_check(um(0.70, dbu_nm)).edges())
    pl9_vio       = poly2_drawn.interacting(poly2_drawn - mv_mask).interacting(poly2_drawn & dualgate) if not dualgate.is_empty() else E
    pl11_vio      = v5_xtor.not_interacting(dualgate | otp_mk) if not v5_xtor.is_empty() else E
    pl12_vio      = (comp.interacting(poly2_drawn).interacting(v5_xtor) - v5_xtor) if not v5_xtor.is_empty() else E

    # Nplus & Pplus (nplus.rb, pplus.rb — fixing PP.3a missing .not(dnwell)!)
    ncomp_butted  = ncomp.interacting(pcomp)
    pcomp_butted  = pcomp.interacting(ncomp)
    np3_nplus     = nplus.not_interacting(ncomp_butted)
    pp3_pplus     = pplus.not_interacting(pcomp_butted)
    d429          = um(0.429, dbu_nm)
    nw_ndn_out    = nwell_n_dn.sized(d429) if not nwell_n_dn.is_empty() else E
    nw_ndn_in     = nwell_n_dn.sized(-d429) if not nwell_n_dn.is_empty() else E
    lpw_dn_out    = lvpwell_dn.sized(d429) if not lvpwell_dn.is_empty() else E
    lpw_dn_in     = lvpwell_dn.sized(-d429) if not lvpwell_dn.is_empty() else E

    np3a_pcomp    = (pcomp & nwell) | ((pcomp - lvpwell) & dnwell)
    np3bi_nplus   = np3_nplus & lvpwell_dn
    np3bi_pcomp   = pcomp & (lvpwell_dn - lpw_dn_in)
    np3bii_pcomp  = pcomp & lpw_dn_in
    np3c_nplus    = np3_nplus - dnwell
    np3ci_pcomp   = (pcomp - dnwell - nwell) & nw_ndn_out
    np3cii_pcomp  = (pcomp - dnwell - nwell) - nw_ndn_out

    pp3a_ncomp    = (ncomp & lvpwell) | ((ncomp - nwell_n_dn) - dnwell)  # FIXED upstream pplus.rb:56!
    pp3b_pplus    = pp3_pplus & dnwell
    pp3bi_ncomp   = (ncomp & dnwell) - lpw_dn_out
    pp3bii_ncomp  = (ncomp & dnwell) & lpw_dn_out
    pp3c_pplus    = pp3_pplus & nwell_n_dn
    pp3ci_ncomp   = (ncomp & nwell_n_dn) & nw_ndn_in
    pp3cii_ncomp  = (ncomp & nwell_n_dn) & (nwell_n_dn - nw_ndn_in)

    # NP.4a/4b/5b/5ci/5cii/5di/5dii/6/11/12 & PP.4a/4b/5b/5ci/5cii/5di/5dii/6/11/12
    d320 = um(0.32, dbu_nm)
    d220_np = um(0.22, dbu_nm)
    d160_np = um(0.16, dbu_nm)
    d20_np  = um(0.02, dbu_nm)
    nplus_e = nplus.edges()
    pplus_e = pplus.edges()
    nplus_butted_e = nplus_e & pcomp.edges()
    pplus_butted_e = pplus_e & ncomp.edges()
    np4a_vio = edges_to_boxes(nplus_butted_e.separation_check(pgate.edges(), d320, False, pya.Region.Projection).edges()) if not pgate.is_empty() else E
    pp4a_vio = edges_to_boxes(pplus_butted_e.separation_check(ngate.edges(), d320, False, pya.Region.Projection).edges()) if not ngate.is_empty() else E
    np4b_vio = E
    if not pgate.is_empty() and not nplus.is_empty():
        np4b_pe = poly2_drawn.edges().interacting(pgate.edges() - pcomp.edges()).centers(0, 0.99) & pgate.sized(d320)
        if not np4b_pe.is_empty():
            np4b_vio = edges_to_boxes(nplus_e.separation_check(np4b_pe, d220_np, False, pya.Region.Projection).edges())
    pp4b_vio = E
    if not ngate.is_empty() and not pplus.is_empty():
        pp4b_pe = poly2_drawn.edges().interacting(ngate.edges() - ncomp.edges()).centers(0, 0.99) & ngate.sized(d320)
        if not pp4b_pe.is_empty():
            pp4b_vio = edges_to_boxes(pplus_e.separation_check(pp4b_pe, d220_np, False, pya.Region.Projection).edges())
    # NP.5b & PP.5b: exclude shared butted edges (exact nplus.rb:145-147 / pplus.rb:143-145!)
    np5b_np_e = (nplus_e - nplus_butted_e) & lvpwell
    np5b_np_e = np5b_np_e | ((nplus_e - nplus_butted_e) - nwell - dnwell)
    np5b_vio  = edges_to_boxes(ncomp.edges().enclosed_check(np5b_np_e, d160_np, False, pya.Region.Projection).edges()) if not ncomp.is_empty() else E
    pp5b_pp_e = (pplus_e - pplus_butted_e) & nwell
    pp5b_pp_e = pp5b_pp_e | (((pplus_e - pplus_butted_e) - lvpwell) & dnwell)
    pp5b_vio  = edges_to_boxes(pcomp.edges().enclosed_check(pp5b_pp_e, d160_np, False, pya.Region.Projection).edges()) if not pcomp.is_empty() else E
    # NP.5ci / 5cii / 5di / 5dii & PP.5ci / 5cii / 5di / 5dii
    np5ci_vio = E; np5cii_vio = E; np5di_vio = E; np5dii_vio = E
    if not ncomp.is_empty() and not nplus.is_empty():
        if not dnwell.is_empty():
            np5c_bg = nplus.not_inside(lvpwell).inside(dnwell).edges()
            np5c_fg_all = ncomp.not_inside(lvpwell).inside(dnwell).edges() - pplus_e
            if not np5c_fg_all.is_empty():
                np5ci_vio  = edges_to_boxes(np5c_bg.enclosing_check(np5c_fg_all & lpw_dn_out, d160_np, False, pya.Region.Projection).edges())
                np5cii_vio = edges_to_boxes(np5c_bg.enclosing_check(np5c_fg_all - lpw_dn_out, d20_np, False, pya.Region.Projection).edges())
        if not nwell_n_dn.is_empty():
            nplus_n_dn = nplus - dnwell
            np5d_bg = nplus_n_dn.not_outside(nwell).edges()
            np5d_fg_all = ncomp.not_outside(nwell).outside(dnwell).edges() - pplus_e
            if not np5d_fg_all.is_empty():
                np5di_vio  = edges_to_boxes(np5d_bg.enclosing_check(np5d_fg_all & (nwell_n_dn - nw_ndn_in), d160_np, False, pya.Region.Projection).edges())
                np5dii_vio = edges_to_boxes((np5d_bg - pplus_e).enclosing_check(np5d_fg_all & nw_ndn_in, d20_np, False, pya.Region.Euclidian).edges())
    pp5ci_vio = E; pp5cii_vio = E; pp5di_vio = E; pp5dii_vio = E
    if not pcomp.is_empty() and not pplus.is_empty():
        if not lvpwell_dn.is_empty():
            pp5c_bg = pplus.not_outside(lvpwell).inside(dnwell).edges()
            pp5c_fg_all = pcomp.not_outside(lvpwell).inside(dnwell).edges() - nplus_e
            if not pp5c_fg_all.is_empty():
                pp5ci_vio  = edges_to_boxes((pp5c_bg - nplus_e).enclosing_check(pp5c_fg_all.inside_part(lpw_dn_in), d20_np, False, pya.Region.Euclidian).edges())
                pp5cii_vio = edges_to_boxes(pp5c_bg.enclosing_check(pp5c_fg_all & (lvpwell_dn - lpw_dn_in), d160_np, False, pya.Region.Projection).edges())
        pp5d_bg = pplus.not_interacting(guard_ring_mk).outside(dnwell).edges()
        pp5d_fg_all = pcomp.outside(dnwell).edges() - nplus_e
        if not pp5d_fg_all.is_empty():
            pp5di_vio  = edges_to_boxes(pp5d_bg.enclosing_check(pp5d_fg_all - nw_ndn_out, d20_np, False, pya.Region.Projection).edges())
            pp5dii_vio = edges_to_boxes(pp5d_bg.enclosing_check(pp5d_fg_all & nw_ndn_out, d160_np, False, pya.Region.Projection).edges())
    # NP.6 & PP.6 (butted COMP overlap >= 0.22 um; use .polygons() with 0 bloat to ignore coinciding outer edges like nplus.rb:209!)
    np6_vio = comp.interacting(nplus).enclosing_check(pcomp.interacting(nplus), d220_np, False, pya.Region.Projection).polygons() if (not ncomp_butted.is_empty()) else E
    pp6_vio = comp.interacting(pplus).enclosing_check(ncomp.interacting(pplus), d220_np, False, pya.Region.Projection).polygons() if (not pcomp_butted.is_empty()) else E
    np11_vio = edges_to_boxes((nplus_butted_e & (nw_ndn_out - nwell_n_dn)) | (nplus_butted_e & (lvpwell_dn - lpw_dn_in)))
    pp11_vio = edges_to_boxes((pplus_butted_e & (nwell_n_dn - nw_ndn_in)) | (pplus_butted_e & (lpw_dn_out - lvpwell_dn)))
    np12_vio = (nplus.interacting(pgate.sized(d320 - 1) & poly2_drawn)) if not pgate.is_empty() else E
    pp12_vio = (pplus.interacting(ngate.sized(d320 - 1) & poly2_drawn)) if not ngate.is_empty() else E
    poly_sab = (poly2_drawn & sab) if not sab.is_empty() else E
    poly_sab_nores = (poly2_drawn.not_interacting(resistor) & sab) if not sab.is_empty() else E
    comp_sab = (comp & sab) if not sab.is_empty() else E
    poly_sab_in_np = poly_sab.interacting(nplus) if not poly_sab.is_empty() else E
    poly_sab_in_pp = poly_sab_nores.interacting(pplus) if not poly_sab_nores.is_empty() else E
    comp_sab_in_np = comp_sab.interacting(nplus) if not comp_sab.is_empty() else E
    comp_sab_in_pp = comp_sab.interacting(pplus) if not comp_sab.is_empty() else E
    np7_poly_sab   = poly_sab.outside(nplus) if not poly_sab.is_empty() else E
    pp7_poly_sab   = poly_sab.outside(pplus) if not poly_sab.is_empty() else E

    # SAB (sab.rb)
    sab_out_otp = sab.outside(otp_mk) if not sab.is_empty() else E
    sab_comp_out = comp.not_overlapping(sab_out_otp) if not sab_out_otp.is_empty() else E
    sab_poly_field = (poly2_drawn - comp).not_overlapping(sab) if not sab_out_otp.is_empty() else E
    sab_poly_gate  = (poly2_drawn & comp) if not sab_out_otp.is_empty() else E
    comp_int_sab   = comp.interacting(sab) if not sab.is_empty() else E
    poly_int_sab   = poly2_drawn.interacting(sab) if not sab.is_empty() else E
    sab_out_esd    = sab_out_otp.outside(esd_mk) if not sab_out_otp.is_empty() else E
    sab_poly_np    = (poly_sab & nplus) if not poly_sab.is_empty() else E
    sab_poly_pp    = (poly_sab & pplus) if not poly_sab.is_empty() else E
    sab_np_out     = (nplus | pplus).not_overlapping(poly_sab) if not poly_sab.is_empty() else E
    sb15b_imp      = (nplus | pplus).interacting(poly2_drawn.interacting(sab_out_otp)) if not sab_out_otp.is_empty() else E
    sb15b_poly     = (poly2_drawn.overlapping(sb15b_imp) & sab_out_otp) if not sb15b_imp.is_empty() else E
    sb16_vio       = (sab_out_otp.outside(lvs_io | esd_mk).interacting(tgate)) if not sab_out_otp.is_empty() else E

    # ESD (esd.rb — fixing ESD.8 0nm flush, ESD.9 & ESD.10 full containment, ESD.pl channel length!)
    esd_ncomp_out  = ncomp.outside(esd) if not esd.is_empty() else E
    esd_ncomp_in   = ncomp.interacting(esd) if not esd.is_empty() else E
    esd_imp_out    = (nplus | pplus).outside(esd) if not esd.is_empty() else E
    esd_gate       = (tgate & dualgate).interacting(esd) if not esd.is_empty() else E
    esd_pl_vio     = gate_len_vio(esd_gate, comp, 0.80, dbu_nm)
    esd9_vio       = (esd - dualgate) if not esd.is_empty() else E             # FIXED esd.rb:115!
    esd10_vio      = ((comp & esd) - lvs_io) if not esd.is_empty() else E      # FIXED esd.rb:122!

    # NAT (nat.rb — fixing NAT.4/5 channel length, NAT.6 single-xtor & connectivity, NAT.9 poly2.outside(nat)!)
    nat_ncomp_in   = (ncomp.outside(nwell).interacting(nat)) if not nat.is_empty() else E
    nat_comp_out   = comp.outside(nat) if not nat.is_empty() else E
    nat_gate_lv    = ((poly2_drawn & nat) & ngate).not_interacting(mv_mask) - nwell if not nat.is_empty() else E
    nat_gate_mv    = ((poly2_drawn & nat) & ngate).interacting(mv_mask) - nwell if not nat.is_empty() else E
    nat4_vio       = gate_len_vio(nat_gate_lv, comp, 1.80, dbu_nm)
    nat5_vio       = gate_len_vio(nat_gate_mv, comp, 1.80, dbu_nm)
    nat_multi      = nat.covering(comp, 2) if not nat.is_empty() else E
    nat_comp_con_multi = natcomp_con.inside(nat_multi) if not nat_multi.is_empty() else E
    nat8_vio       = (nat.not_outside(dualgate) - dualgate) if not nat.is_empty() else E
    nat_poly_out   = poly2_drawn.outside(nat) if not nat.is_empty() else E     # FIXED nat.rb:98!
    nat9a_vio      = (((poly2_drawn & nat) - ncomp).interacting(ngate & nat, 2)) if not nat.is_empty() else E
    nat11_vio      = ((ncomp & nat).not_interacting(poly2_drawn)) if not nat.is_empty() else E
    nat12_vio      = (((poly2_drawn & nat).not_interacting(comp)) | ((poly2_drawn & nat) & res_mk)) if not nat.is_empty() else E

    # =========================================================================
    # 4. BEOL, Contact, Via, MSlot, GuardRing, Dummy, MIM-B Decks
    # =========================================================================
    contact_nosram = sub_r(contact, sramcore)
    contact_nosr_lv = sub_r(contact, sram_lv)
    contact_comp   = contact_nosram.interacting(comp)
    contact_poly   = contact_nosr_lv.interacting(poly2_drawn)
    contact_nbutt  = contact.interacting(ncomp_butted)
    contact_pbutt  = contact.interacting(pcomp_butted)
    contact_co7    = sub_r(contact & comp, otp_mk)
    poly_co7       = sub_r(poly2_drawn, otp_mk)   # FIXED contact.rb:194 (full poly2_drawn, not just tgate!)
    co9_vio        = contact.interacting(edges_to_boxes(ncomp.edges() & pcomp.edges(), bloat=1))
    co11_vio       = contact - poly2_drawn - comp
    m1_nosram_lv   = sub_r(m1_drawn, sram_lv)

    # MSLOT 1..5 (fixing mslot.rb:31-36 double-sizing & inside-keepout!)
    d5um = um(5.0, dbu_nm)
    d200 = um(0.20, dbu_nm)
    top_dont_slot_raw = (m5_drawn & pad) | (m5_drawn & fusewindow_d) | (m5_drawn & ubmpperi) | (m5_drawn & ubmparray) | (m5_drawn & ubmeplate)
    m4_dont_slot_raw  = (m4_drawn & fusetop) if not fusetop.is_empty() else E
    m_slotted = {}
    for lvl, mdr, msl, vb, va, dsr in [
        (1, m1_drawn, m1_slot, contact, via1, E),
        (2, m2_drawn, m2_slot, via1,    via2, E),
        (3, m3_drawn, m3_slot, via2,    via3, E),
        (4, m4_drawn, m4_slot, via3,    via4, m4_dont_slot_raw),
        (5, m5_drawn, m5_slot, via4,    E,    top_dont_slot_raw),
    ]:
        # Unslotted metal area exceeding 30 um L_inf square (exempts slots, keepout, and via_below/above.sized(0.2)!)
        ex_r = msl
        if not dsr.is_empty():
            ex_r = ex_r | dsr.sized(d5um)
        if not vb.is_empty():
            ex_r = ex_r | vb.sized(d200)
        if not va.is_empty():
            ex_r = ex_r | va.sized(d200)
        m_slotted[lvl] = (mdr - ex_r) if not ex_r.is_empty() else mdr

    # Guard Ring (guard_ring.rb — fixing GR.3 exact-equality not_in bug!)
    gr_comp  = comp.interacting(guard_ring_mk) if not guard_ring_mk.is_empty() else E
    gr1_vio  = (guard_ring_mk - gr_comp) if not guard_ring_mk.is_empty() else E
    gr3_vio  = (gr_comp - pplus) if not guard_ring_mk.is_empty() else E  # FIXED guard_ring.rb:70!
    gr11_vio = (guard_ring_mk.not_interacting(pad)) if not guard_ring_mk.is_empty() else E
    gr_comp_out = comp.outside(guard_ring_mk) if not guard_ring_mk.is_empty() else E
    gr_nw_out   = nwell.outside(guard_ring_mk) if not guard_ring_mk.is_empty() else E
    gr_pl_out   = poly2_all.outside(guard_ring_mk) if not guard_ring_mk.is_empty() else E
    gr_m_out    = [m.outside(guard_ring_mk) if not guard_ring_mk.is_empty() else E for m in (m1_all, m2_all, m3_all, m4_all, m5_all)]
    gr_m_in     = [(m & guard_ring_mk) if not guard_ring_mk.is_empty() else E for m in (m1_all, m2_all, m3_all, m4_all, m5_all)]
    gr_pcomp_in = (pcomp & guard_ring_mk) if not guard_ring_mk.is_empty() else E

    # Dummy Comp / Poly2 / Metal (fixing keepout overlap & inside-well boundary bugs!)
    dpf1_vio    = (poly2_dummy.not_covering(comp_dummy)) if not poly2_dummy.is_empty() else E
    dm_keepout  = fusetop | polyfuse | fusewindow_d | pmndmy | mtpmark | otp_mk
    dcf_in_nw   = comp_dummy.interacting(nwell)    if (not comp_dummy.is_empty() and not nwell.is_empty()) else E
    dcf_in_dn   = comp_dummy.interacting(dnwell)   if (not comp_dummy.is_empty() and not dnwell.is_empty()) else E
    dcf_in_lpw  = comp_dummy.interacting(lvpwell)  if (not comp_dummy.is_empty() and not lvpwell.is_empty()) else E
    dcf_in_dg   = comp_dummy.interacting(dualgate) if (not comp_dummy.is_empty() and not dualgate.is_empty()) else E
    dpf_in_nw   = poly2_dummy.interacting(nwell)    if (not poly2_dummy.is_empty() and not nwell.is_empty()) else E
    dpf_in_dn   = poly2_dummy.interacting(dnwell)   if (not poly2_dummy.is_empty() and not dnwell.is_empty()) else E
    dpf_in_lpw  = poly2_dummy.interacting(lvpwell)  if (not poly2_dummy.is_empty() and not lvpwell.is_empty()) else E
    dpf_in_dg   = poly2_dummy.interacting(dualgate) if (not poly2_dummy.is_empty() and not dualgate.is_empty()) else E

    # MIM-B (mim_b.rb — fixing MIMTM.4/5 straddling Via4 & MIMTM.10 bottom-plate Via3 outside fusetop!)
    mim_vplate  = E
    mim_bplate  = E
    mim_via4    = E
    mim_via4_in = E
    mim_via4_bp = E
    mim7_vio    = E
    mim11_vio   = pya.Region()
    if not fusetop.is_empty():
        mim_bplate  = m4_drawn.interacting(fusetop)
        mim_vplate  = fusetop.sized(um(1.06, dbu_nm)) & mim_bplate
        mim_via4    = via4.overlapping(mim_vplate)
        mim_via4_in = via4.interacting(fusetop)  # catches straddling Via4 in MIMTM.4!
        mim_via4_bp = via4.interacting(mim_bplate).outside(fusetop)
        mim7_vio    = fusetop - cap_mk
        # MIMTM.11: total fusetop area on any single M4 bottom plate <= 10,000 um^2
        max_mim_a = 10000.0 / ((dbu_nm * 1e-3) ** 2)
        for bp in mim_bplate.merged().each():
            if bp.area() > max_mim_a:
                sub_f = fusetop & pya.Region(bp)
                if sub_f.area() > max_mim_a:
                    mim11_vio.insert(bp)
        mim11_vio.merge()

    # =========================================================================
    # 5. Analog / Special / SRAM / OTP / YMTP / eFuse / LDMOS Decks
    # =========================================================================
    # HRES / LRES / PRES (fixing LRES.5/PRES.5 dead code & HRES.12b/LRES.9b/PRES.9b!)
    hres1_poly = poly2_drawn.interacting(pplus).interacting(sab).interacting(res_mk) if (not sab.is_empty() and not res_mk.is_empty()) else E
    hres_poly  = hres1_poly.interacting(resistor) if not resistor.is_empty() else E
    hres_res   = resistor.interacting(hres1_poly) if not hres1_poly.is_empty() else E
    hres_cont  = (contact & hres_poly) if not hres_poly.is_empty() else E
    hres9_sab  = sab.interacting(pplus).interacting(res_mk).interacting(resistor) if not hres_poly.is_empty() else E
    poly_nosab = poly2_drawn.not_interacting(sab) if not sab.is_empty() else E
    hres10_vio = E
    hres12a_vio = E
    if not hres_poly.is_empty():
        hres10_vio = (pplus.not_overlapping(sab) & hres_poly)
        mk_e = (res_mk.edges() - ((poly2_drawn - pplus) & sab).edges()).inside_part(poly2_drawn)
        if not mk_e.is_empty():
            hres12a_vio = res_mk.interacting(resistor).interacting(edges_to_boxes(mk_e))

    lres_poly  = (poly2_drawn.interacting(nplus).interacting(sab).interacting(res_mk)) if (not sab.is_empty() and not res_mk.is_empty()) else E
    lres_cont  = (contact & lres_poly) if not lres_poly.is_empty() else E
    lres9a_vio = E
    if not lres_poly.is_empty():
        mk_e = (res_mk.edges() - ((poly2_drawn & nplus) & sab).edges()).inside_part(poly2_drawn)
        if not mk_e.is_empty():
            lres9a_vio = res_mk.interacting(lres_poly).interacting(edges_to_boxes(mk_e))

    pres_poly  = (poly2_drawn.interacting(pplus).interacting(sab).interacting(res_mk).not_interacting(resistor)) if (not sab.is_empty() and not res_mk.is_empty()) else E
    pres_cont  = (contact & pres_poly) if not pres_poly.is_empty() else E
    pres9a_vio = E
    if not pres_poly.is_empty():
        mk_e = (res_mk.edges() - ((poly2_drawn & pplus) & sab).edges()).inside_part(poly2_drawn)
        if not mk_e.is_empty():
            pres9a_vio = res_mk.interacting(pres_poly).interacting(edges_to_boxes(mk_e))

    # Fixed HRES.12b / LRES.9b / PRES.9b: res_mk polygons with area > 15,000 um^2 AND both X,Y > 80 um!
    res_mk_big = pya.Region()
    if not res_mk.is_empty():
        a15k = 15000.0 / ((dbu_nm * 1e-3) ** 2)
        d80u = um(80.0, dbu_nm)
        for p in res_mk.merged().each():
            pb = p.bbox()
            if p.area() > a15k and min(pb.width(), pb.height()) > d80u:
                res_mk_big.insert(p)
        res_mk_big.merge()

    # DRC_BJT & LVS_BJT (fixing BJT.1/BJT.2 partial protrusion!)
    bjt1_vio = E; bjt2_vio = E; bjt_comp_out = E; lvs_bjt1_vio = E
    if not drc_bjt.is_empty():
        vnpn_e = ncomp & lvs_bjt & dnwell & drc_bjt
        vnpn_b = pcomp & lvpwell & dnwell & drc_bjt
        vnpn_c = (ncomp & dnwell - lvs_bjt) & drc_bjt
        drc_bjt_npn = drc_bjt.interacting(vnpn_e).interacting(vnpn_b).interacting(vnpn_c)
        bjt1_vio = dnwell.interacting(drc_bjt_npn) - drc_bjt_npn
        bjt2_vio = pcomp.outside(all_nwell).interacting(drc_bjt) - drc_bjt
        bjt_comp_out = comp.outside(drc_bjt)
    if not lvs_bjt.is_empty():
        vnpn_e2 = ncomp.interacting(lvs_bjt).inside(dnwell)
        vpnp_e2 = pcomp.interacting(lvs_bjt).inside(nwell)
        lvs_bjt1_vio = (vnpn_e2 | vpnp_e2) - lvs_bjt

    # eFuse (efuse.rb — all 27 rules!)
    ef_cathode = E; ef_anode = E; ef_plfuse = E; ef_cont_cat = E; ef_cont_ano = E
    ef_excl_sep = E; ef_vio = E
    if not efuse_mk.is_empty() or not plfuse.is_empty():
        ef_mk_pp   = efuse_mk & pplus
        ef_plfuse  = plfuse & efuse_mk
        poly_ef    = poly2_drawn & efuse_mk
        ef_cathode = poly_ef - (lvs_source | plfuse)
        ef_anode   = poly_ef & lvs_source
        ef_cont_cat = contact & ef_cathode
        ef_cont_ano = contact & ef_anode
        ef_excl_sep = comp | nplus | esd | sab | resistor
        ef_vio = (
            (poly2_drawn | plfuse).interacting(efuse_mk).not_inside(ef_mk_pp)
            | ((plfuse.not_in(plfuse.interacting(poly2_drawn - plfuse, 2, 2)) | (plfuse - poly2_drawn)).inside(efuse_mk))
            | ((poly_ef - plfuse).interacting(lvs_source) - lvs_source)
            | ((lvs_source - poly2_drawn) & efuse_mk)
            | (lvs_source.not_outside(efuse_mk) - efuse_mk)
            | (plfuse.interacting(contact))
            | (ef_cathode.not_covering(contact, 4, 4))
            | (ef_anode.not_covering(contact, 4, 4))
            | (plfuse - plfuse.outside(ef_excl_sep | m1_all | m2_all))
        )

    # LDNMOS & LDPMOS (scoped to ld_n = ldmos_xtor.interacting(mvsd), ld_p = ldmos_xtor.interacting(mvpsd) — fixing cross-device leaks!)
    ld_n = ldmos_xtor.interacting(mvsd) if not ldmos_xtor.is_empty() else E
    ld_p = ldmos_xtor.interacting(mvpsd) if not ldmos_xtor.is_empty() else E
    mdn_poly = E; mdn_ch = E; mdn_mvsd = E; mdn_pcomp_nb = E; mdn_pcomp_b = E; mdn_src = E
    mdn_ncomp = E; mdn_ncomp_out = E; mdn_comp_mvsd = E; mdn_vio = E
    if not ld_n.is_empty() or not mvsd.is_empty():
        mdn_poly      = poly2_drawn & dualgate & ld_n
        poly_mdn_c    = mdn_poly & ncomp
        mdn_ch        = poly_mdn_c - mvsd
        mdn_mvsd      = mvsd & dualgate & ld_n
        pcomp_mdn     = pcomp & ld_n & dualgate
        mdn_pcomp_nb  = pcomp_mdn.not_interacting(ncomp)
        mdn_pcomp_b   = pcomp_mdn.interacting(ncomp)
        mdn_src       = ncomp.interacting(mdn_poly & mvsd) - poly2_drawn
        mdn_ncomp     = ncomp & ld_n
        mdn_ncomp_out = ncomp.not_interacting(mvsd)
        mdn_comp_mvsd = comp & ld_n & dualgate & mvsd
        mdn_vio = (
            (((ncomp | poly2_drawn | mvsd) & ld_n) - dualgate)
            | ((((ncomp.interacting(mvsd) - poly2_drawn - mvsd) | (ngate.interacting(mvsd) - mvsd) | (ncomp & mvsd)) & dualgate) - ld_n)
            | ((dualgate.not_outside(ld_n) - ld_n) | ((dualgate & mvsd) - ld_n))
            | ((mdn_poly - nplus).interacting(mdn_poly & nplus, 2))
            | ((poly2_drawn & ld_n).interacting(poly2_drawn - ld_n))
            | (mdn_ch.not_interacting(mdn_src, 1, 1) | mdn_ch.not_interacting(mvsd, 1, 1) | mdn_src.interacting(mvsd))
            | (contact.interacting(mdn_ncomp & dualgate & mvsd) - (ncomp & mvsd))
            | (((mdn_ncomp | mdn_poly | mdn_mvsd) & ld_n).not_inside(pcomp.holes() & ld_n))
        )

    mdp_poly = E; mdp_ch = E; mdp_mvpsd = E; mdp_ncomp_nb = E; mdp_ncomp_b = E; mdp_ncomp_dn = E
    mdp_pcomp_dn = E; mdp_pcomp_out = E; mdp_dn = E; mdp_nw_out = E; mdp_nc_out = E
    mdp_comp_mvpsd = E; mdp_pcomp_mvpsd = E; mdp_ncomp_gap = E; mdp_pcomp_gap = E; mdp_vio = E; mdp_ncomp_in_dn = E
    if not ld_p.is_empty() or not mvpsd.is_empty():
        mdp_dn        = dnwell & dualgate & ld_p
        mdp_poly      = poly2_drawn.inside(mdp_dn)
        poly_mdp_c    = (poly2_drawn & pcomp).inside(ld_p).inside(dualgate)
        mdp_ch        = poly_mdp_c - mvpsd
        mdp_mvpsd     = mvpsd & dualgate & ld_p
        mdp_ncomp_nb  = ncomp.not_interacting(pcomp) & ld_p & dualgate
        mdp_ncomp_b   = ncomp.interacting(pcomp) & ld_p & dualgate
        mdp_ncomp_dn  = (ncomp & ld_p & dualgate) - poly2_drawn - mvpsd
        mdp_pcomp_dn  = (pcomp & mdp_dn) - poly2_drawn - mvpsd
        mdp_pcomp_out = pcomp.inside(ld_p).inside(dualgate).not_interacting(mvpsd)
        mdp_nw_out    = nwell.outside(ld_p)
        mdp_nc_out    = ncomp.outside(ld_p)
        mdp_comp_mvpsd = comp & mvpsd & dualgate & ld_p
        mdp_pcomp_mvpsd = pcomp.interacting(mvpsd) & ld_p & dualgate
        mdp_ncomp_in_dn = ncomp.inside(dualgate).inside(ld_p)
        mdp_ncomp_gap = ncomp.interacting(ld_p).interacting(dualgate) - m1_all
        mdp_pcomp_gap = pcomp.not_interacting(mvpsd).interacting(ld_p).interacting(dualgate) - m1_all
        mdp_src       = pcomp.interacting(poly_mdp_c & mvpsd) - poly2_drawn
        mdp_vio = (
            (((pcomp - poly2_drawn - mvpsd) | (pgate - mvpsd) | (pcomp & mvpsd)) & ld_p - dualgate)
            | (mvpsd.not_inside(ld_p))
            | (ld_p - dualgate)
            | ((poly2_drawn & dualgate & ld_p - pplus).interacting(poly2_drawn & dualgate & ld_p & pplus, 2))
            | (mdp_ch.not_interacting(mdp_src, 1, 1) | mdp_ch.not_interacting(mvpsd, 1, 1) | mdp_src.interacting(mvpsd))
            | (contact.interacting(pcomp.inside(mvpsd) & dualgate & ld_p).not_inside(pcomp.inside(mvpsd)))
            | (mdp_dn.with_holes(1, None, False).not_covering(ncomp))
        )

    # SRAM 3.3V & 5.0V (fixing sram_5p0.rb:37 sramcore -> sram_mv & splitting Poly vs COMP contacts!)
    sram_nw_lv = (nwell_n_dn & sram_lv) if not sram_lv.is_empty() else E
    sram_pc_lv = (pcomp.outside(dnwell) & sram_lv) if not sram_lv.is_empty() else E
    sram_nc_lv = (ncomp.outside(nwell).outside(dnwell) & sram_lv) if not sram_lv.is_empty() else E
    sram_co_lv = (contact & sram_lv) if not sram_lv.is_empty() else E
    sram_co_pl_lv = sram_co_lv.interacting(poly2_drawn) if not sram_co_lv.is_empty() else E
    sram_co_cp_lv = sram_co_lv.interacting(comp) if not sram_co_lv.is_empty() else E
    sram_pl_lv = (poly2_drawn & sram_lv) if not sram_lv.is_empty() else E
    sram_cp_lv = (comp & sram_lv) if not sram_lv.is_empty() else E
    sram_m1_lv = (m1_drawn & sram_lv) if not sram_lv.is_empty() else E

    sram_nw_mv = (nwell_n_dn & sram_mv) if not sram_mv.is_empty() else E
    sram_pc_mv = (pcomp.outside(dnwell) & sram_mv) if not sram_mv.is_empty() else E
    sram_nc_mv = (ncomp.outside(nwell).outside(dnwell) & sram_mv) if not sram_mv.is_empty() else E
    sram_co_mv = (contact & sram_mv) if not sram_mv.is_empty() else E
    sram_co_cp_mv = sram_co_mv.interacting(comp) if not sram_co_mv.is_empty() else E
    sram_pl_mv = (poly2_drawn & sram_mv) if not sram_mv.is_empty() else E
    sram_pl_mv_int = poly2_drawn.interacting(sram_mv) if not sram_mv.is_empty() else E
    sram_cp_mv = (comp & sram_mv) if not sram_mv.is_empty() else E
    sram_lpw_mv = (lvpwell_dn & sram_mv) if not sram_mv.is_empty() else E
    sram_pc_dn_mv = (pcomp.inside(dnwell) & sram_mv) if not sram_mv.is_empty() else E
    sram_nc_dn_mv = (ncomp.inside(dnwell) & sram_mv) if not sram_mv.is_empty() else E  # FIXED sram_5p0.rb:37!
    sram_pl5a_mv = sram_pl_mv.not_overlapping(sram_cp_mv) if not sram_pl_mv.is_empty() else E
    sram_pl5b_mv = sram_pl_mv.overlapping(sram_cp_mv) if not sram_pl_mv.is_empty() else E

    # OTP_MK (otp_mk.rb — unclipped Inner for ENCLOSING_EDGE, exact gate length, & inverse=True for O.PL.ORT!)
    comp_otp = (comp & otp_mk) if not otp_mk.is_empty() else E
    comp_otp_int = comp.interacting(otp_mk) if not otp_mk.is_empty() else E
    poly_otp = (poly2_drawn & otp_mk) if not otp_mk.is_empty() else E
    poly_otp_int = poly2_drawn.interacting(otp_mk) if not otp_mk.is_empty() else E
    sab_otp  = (sab & otp_mk) if not otp_mk.is_empty() else E
    tgate_otp = (tgate & otp_mk) if not otp_mk.is_empty() else E
    o_pl2_vio = gate_len_vio(tgate_otp, comp, 0.22, dbu_nm)
    poly_otp_pl3a = ((tgate | (poly2_drawn - comp)) & otp_mk) if not otp_mk.is_empty() else E
    sab_otp_lv = sab_otp.not_interacting(mv_mask) if not sab_otp.is_empty() else E
    sab_otp_mv = (sab_otp & mv_mask) if not sab_otp.is_empty() else E
    sab_otp_out_c = (sab.outside(comp) & otp_mk) if not sab_otp.is_empty() else E
    comp_out_sab  = comp.outside(sab) if not sab_otp.is_empty() else E
    sab_otp_out_g = sab_otp_lv.outside(tgate) if not sab_otp_lv.is_empty() else E
    tgate_out_sab = tgate.outside(sab) if not sab_otp_lv.is_empty() else E
    cont_otp_comp = contact.not_outside(comp_otp) if not comp_otp.is_empty() else E
    o_pl_ort_vio  = edges_to_boxes((((comp_otp - poly_otp).edges() & tgate.edges()).with_angle(0.0, 0.1, True, True)).not_interacting(mv_mask)) if not comp_otp.is_empty() else E

    # YMTP_MK (ymtp_mk.rb — fixing Y.NW.2b connectivity, Y.PL.1_MV N/A, Y.PL.2 gate length, Y.PL.5a/5b!)
    ymtp_lv = ymtp_mk.not_interacting(mv_mask) if not ymtp_mk.is_empty() else E
    ymtp_mv = ymtp_mk.interacting(mv_mask) if not ymtp_mk.is_empty() else E
    ymtp_nw_lv = (nwell_n_dn & ymtp_lv) if not ymtp_lv.is_empty() else E
    ymtp_nw_mv = (nwell_n_dn & ymtp_mv) if not ymtp_mv.is_empty() else E
    ymtp_cp_lv = (comp & ymtp_lv) if not ymtp_lv.is_empty() else E
    ymtp_cp_mv = (comp & ymtp_mv) if not ymtp_mv.is_empty() else E
    ymtp_cp_mv_int = comp.interacting(ymtp_mv) if not ymtp_mv.is_empty() else E
    ymtp_cp_mv_nootp = ((comp - otp_mk) & ymtp_mv) if not ymtp_mv.is_empty() else E
    ymtp_pl_lv = (poly2_drawn & ymtp_lv) if not ymtp_lv.is_empty() else E
    ymtp_pl_mv = (poly2_drawn & ymtp_mv) if not ymtp_mv.is_empty() else E
    ymtp_pl_mv_int = poly2_drawn.interacting(ymtp_mv) if not ymtp_mv.is_empty() else E
    ymtp_pl1_lv = ymtp_pl_lv.outside(plfuse) if not ymtp_pl_lv.is_empty() else E
    ymtp_g_lv  = ((tgate & ymtp_lv) - otp_mk) if not ymtp_lv.is_empty() else E
    ymtp_g_mv  = ((tgate & ymtp_mv) - otp_mk) if not ymtp_mv.is_empty() else E
    y_pl2_lv_vio = gate_len_vio(ymtp_g_lv, comp, 0.13, dbu_nm)
    y_pl2_mv_vio = gate_len_vio(ymtp_g_mv, comp, 0.47, dbu_nm)
    ymtp_nc_lv = (ncomp & ymtp_lv).outside(all_nwell) if not ymtp_lv.is_empty() else E
    ymtp_nc_mv = (ncomp & ymtp_mv).outside(all_nwell) if not ymtp_mv.is_empty() else E
    ymtp_pl5a_lv = ymtp_pl_lv.not_overlapping(ymtp_cp_lv) if not ymtp_pl_lv.is_empty() else E
    ymtp_pl5b_lv = ymtp_pl_lv.overlapping(ymtp_cp_lv) if not ymtp_pl_lv.is_empty() else E
    ymtp_pl5a_mv = ymtp_pl_mv.not_overlapping(ymtp_cp_mv) if not ymtp_pl_mv.is_empty() else E
    ymtp_pl5b_mv = ymtp_pl_mv.overlapping(ymtp_cp_mv) if not ymtp_pl_mv.is_empty() else E

    # Density DCF.1a unfilled region (official density.rb lines 31-37!)
    d1u = um(1.0, dbu_nm); d2u = um(2.0, dbu_nm)
    nw_ring  = (nwell.sized(d1u) - nwell.sized(-d1u)) if not nwell.is_empty() else E
    dn_ring  = (dnwell.sized(d2u) - dnwell.sized(-d2u)) if not dnwell.is_empty() else E
    lpw_ring = (lvpwell.sized(d1u) - lvpwell.sized(-d1u)) if not lvpwell.is_empty() else E
    dg_ring  = (dualgate.sized(d1u) - dualgate.sized(-d1u)) if not dualgate.is_empty() else E
    dcf1a_keepout  = ndmy | res_mk | pad | ind_mk | nw_ring | dn_ring | lpw_ring | dg_ring
    dcf1a_unfilled = extent_reg - comp_all - dcf1a_keepout

    # Well-ID maps for DF.13 & DF.14 strict same-well isolation + non-box well geodesic reachability!
    all_nw_idx = build_well_index(all_nwell)
    lpw_dn_idx = build_well_index(dnwell_p)
    tap_20um = um(20.0, dbu_nm)
    unreached_idx_map = {
        "Pactive_LV":     build_well_index(nonbox_geodesic_unreached(pactive_lv, ntap, all_nwell, tap_20um)),
        "Pactive_MV":     build_well_index(nonbox_geodesic_unreached(pactive_mv, ntap, all_nwell, tap_20um)),
        "Nactive_LPW_LV": build_well_index(nonbox_geodesic_unreached(nactive_lpw_lv, ptap_lpw, dnwell_p, tap_20um)),
        "Nactive_LPW_MV": build_well_index(nonbox_geodesic_unreached(nactive_lpw_mv, ptap_lpw, dnwell_p, tap_20um)),
    }

    conn_key_map = {
        "Nwell": "nwell", "Nwell_LV": "nwell", "Nwell_MV": "nwell",
        "Nwell_n_DN_LV": "nwell", "Nwell_n_DN_MV": "nwell",
        "Nwell_n_DN_LV_noYMTP": "nwell", "Nwell_n_DN_MV_noYMTP": "nwell",
        "DNwell": "dnwell",
        "LVPwell_DN_LV": "lvpwell_dn", "LVPwell_DN_MV": "lvpwell_dn",
        "NAT_COMP_con": "natcomp_con",
        "MVSD": "mvsd", "MVPSD": "mvpsd",
        "YMTP_NW_LV": "nwell", "YMTP_NW_MV": "nwell",
    }
    well_idx_map = {
        "Pactive_LV": all_nw_idx, "Pactive_MV": all_nw_idx, "Ntap": all_nw_idx,
        "Nactive_Psub_LV": [], "Nactive_Psub_MV": [], "Ptap_Psub": [],
        "Nactive_LPW_LV": lpw_dn_idx, "Nactive_LPW_MV": lpw_dn_idx, "Ptap_LPW": lpw_dn_idx,
    }

    edge_layers = {
        # Density layers (including dummy fill + DCF.1a unfilled)
        "COMP_density": comp_all, "Poly2_density": poly2_all,
        "Metal1_density": m1_all, "Metal2_density": m2_all, "Metal3_density": m3_all,
        "Metal4_density": m4_all, "Metal5_density": m5_all,
        "DCF1a_unfilled": dcf1a_unfilled,
        # Base & FEOL
        "Nwell": nwell, "Nwell_LV": nwell_lv, "Nwell_MV": nwell_mv,
        "Nwell_n_DN_LV": nwell_n_dn_lv, "Nwell_n_DN_MV": nwell_n_dn_mv,
        "Nwell_n_DN_LV_noYMTP": nwell_n_dn_lv_noymtp, "Nwell_n_DN_MV_noYMTP": nwell_n_dn_mv_noymtp,
        "Nwell_res_LV": nwell_res_lv, "Nwell_res_MV": nwell_res_mv,
        "Nwell_in_DN_LV": nwell_in_dn_lv, "Nwell_in_DN_MV": nwell_in_dn_mv, "NW6_vio": nw6_vio,
        "DNwell": dnwell, "DNwell_3p3v": dnwell_3p3v, "DNwell_56v": dnwell_56v,
        "DNwell_in_DG": dn_in_dg, "DN3_vio": dn3_vio,
        "LVPwell": lvpwell, "LVPwell_DN": lvpwell_dn, "LVPwell_DN_LV": lvp_dn_lv, "LVPwell_DN_MV": lvp_dn_mv,
        "LVPwell_DN3p3v": lvpwell_dn3p3v, "LVPwell_DN56v": lvpwell_dn56v,
        "LVPwell_out_DN": lvp_out_dn, "LPW5_vio": lpw5_vio,
        "Dualgate": dualgate, "COMP_in_DG": comp_in_dg, "COMP_out_DG": comp_out_dg,
        "Poly2_in_DG": poly_in_dg, "DV7_vio": dv7_vio, "DV9_vio": dv9_vio,
        "COMP": comp, "COMP_LV": comp_lv, "COMP_MV": comp_mv, "COMP_MV_noMVSD": comp_mv_nomv,
        "COMP_MOSCAP": comp_moscap, "COMP_noMOSCAP": comp_nomoscap,
        "COMP_LV_noOTP": comp_lv_nootp, "COMP_MV_noOTP": comp_mv_nootp, "COMP_noOTP": comp_nootp,
        "DF2a_LV_vio": df2a_lv_vio, "DF2a_MV_vio": df2a_mv_vio, "DF3b_vio": df3b_vio,
        "COMP_BJT_LV": comp_bjt_lv, "DF3c_MV_vio": df3c_mv_vio,
        "Ntap_DN_LV": ntap_dn_lv, "Ntap_DN_MV": ntap_dn_mv,
        "PCOMP_DN_LV": pcomp_dn_lv, "PCOMP_DN_MV": pcomp_dn_mv, "PCOMP_DN_MV_noSR": pcomp_dn_mv_nosr,
        "Ptap_DN_LV": ptap_dn_lv, "Ptap_DN_MV": ptap_dn_mv,
        "NCOMP_LPW_LV": ncomp_lpw_lv, "NCOMP_LPW_MV": ncomp_lpw_mv,
        "NW_noSR_LV": nw_nosr_lv, "NW_noSR_MV": nw_nosr_mv,
        "PCOMP_in_NW_LV": pcomp_in_nw_lv, "PCOMP_in_NW_MV": pcomp_in_nw_mv,
        "DF4d_NW_LV": df4d_nw_lv, "DF4d_NW_MV": df4d_nw_mv,
        "NCOMP_in_NW_LV": ncomp_in_nw_lv, "NCOMP_in_NW_MV": ncomp_in_nw_mv,
        "COMP_DF6_LV": comp_df6_lv, "Poly_DF6_LV": poly_df6_lv,
        "COMP_DF6_MV": comp_df6_mv, "Poly_DF6_MV": poly_df6_mv,
        "DF11_vio": df11_vio, "DF12_vio": df12_vio,
        "Pactive_LV": pactive_lv, "Pactive_MV": pactive_mv, "Ntap": ntap,
        "Nactive_Psub_LV": nactive_psub_lv, "Nactive_Psub_MV": nactive_psub_mv, "Ptap_Psub": ptap_psub,
        "Nactive_LPW_LV": nactive_lpw_lv, "Nactive_LPW_MV": nactive_lpw_mv, "Ptap_LPW": ptap_lpw,
        "NCOMP": ncomp, "PCOMP": pcomp,
        "NCOMP_out_NW_LV": ncomp_out_nw_lv, "NCOMP_out_NW_MV": ncomp_out_nw_mv,
        "PCOMP_out_NW": pcomp_out_nw, "PCOMP_out_NW_LV": pcomp_out_nw_lv, "PCOMP_out_NW_MV": pcomp_out_nw_mv,
        # Poly2
        "Poly2": poly2_drawn, "Poly2_LV": poly2_lv, "Poly2_MV": poly2_mv,
        "Poly2_PL1_LV": poly2_pl1_lv, "Poly2_PL1_MV": poly2_pl1_mv,
        "Poly2_PL1a_LV": poly2_pl1a_lv, "Poly2_PL1a_MV": poly2_pl1a_mv,
        "Gate": tgate, "PL2_LV_vio": pl2_lv_vio,
        "PL2_5VN_vio": pl2_5vn_vio, "PL2_5VP_vio": pl2_5vp_vio,
        "PL2_6VN_vio": pl2_6vn_vio, "PL2_6VP_vio": pl2_6vp_vio,
        "Poly_PL3a": poly_pl3a, "PL4_LV_vio": pl4_lv_vio, "PL4_MV_vio": pl4_mv_vio,
        "Poly_PL_LV": poly_pl_lv, "Poly_PL5a_MV": poly_pl5a_mv, "COMP_PL": comp_pl,
        "PL6_vio": pl6_vio, "PL7_LV_vio": pl7_lv_vio, "PL7_MV_vio": pl7_mv_vio,
        "PL9_vio": pl9_vio, "PL11_vio": pl11_vio, "PL12_vio": pl12_vio,
        # Nplus / Pplus
        "Nplus": nplus, "Pplus": pplus,
        "NP3_Nplus": np3_nplus, "NP3a_PCOMP": np3a_pcomp,
        "NP3bi_Nplus": np3bi_nplus, "NP3bi_PCOMP": np3bi_pcomp, "NP3bii_PCOMP": np3bii_pcomp,
        "NP3c_Nplus": np3c_nplus, "NP3ci_PCOMP": np3ci_pcomp, "NP3cii_PCOMP": np3cii_pcomp,
        "NP4a_vio": np4a_vio, "PP4a_vio": pp4a_vio, "NP4b_vio": np4b_vio, "PP4b_vio": pp4b_vio,
        "Ngate": ngate, "Pgate": pgate,
        "NP5b_vio": np5b_vio, "PP5b_vio": pp5b_vio,
        "NP5ci_vio": np5ci_vio, "NP5cii_vio": np5cii_vio, "NP5di_vio": np5di_vio, "NP5dii_vio": np5dii_vio,
        "PP5ci_vio": pp5ci_vio, "PP5cii_vio": pp5cii_vio, "PP5di_vio": pp5di_vio, "PP5dii_vio": pp5dii_vio,
        "NP6_vio": np6_vio, "PP6_vio": pp6_vio,
        "NP7_PolySAB": np7_poly_sab, "PP7_PolySAB": pp7_poly_sab,
        "PolySAB_in_NP": poly_sab_in_np, "PolySAB_in_PP": poly_sab_in_pp,
        "COMPSAB_in_NP": comp_sab_in_np, "COMPSAB_in_PP": comp_sab_in_pp,
        "NP11_vio": np11_vio, "PP11_vio": pp11_vio, "NP12_vio": np12_vio, "PP12_vio": pp12_vio,
        "PP3_Pplus": pp3_pplus, "PP3a_NCOMP": pp3a_ncomp,
        "PP3b_Pplus": pp3b_pplus, "PP3bi_NCOMP": pp3bi_ncomp, "PP3bii_NCOMP": pp3bii_ncomp,
        "PP3c_Pplus": pp3c_pplus, "PP3ci_NCOMP": pp3ci_ncomp, "PP3cii_NCOMP": pp3cii_ncomp,
        # SAB / ESD / NAT
        "SAB": sab, "SAB_out_OTP": sab_out_otp, "SAB_COMP_out": sab_comp_out,
        "SAB_PolyField": sab_poly_field, "SAB_PolyGate": sab_poly_gate,
        "COMP_int_SAB": comp_int_sab, "Poly_int_SAB": poly_int_sab, "SAB_out_ESD": sab_out_esd,
        "SAB_Poly_NP": sab_poly_np, "SAB_Poly_PP": sab_poly_pp, "SAB_Poly": poly_sab,
        "SAB_NP_out": sab_np_out, "SB15b_Poly": sb15b_poly, "SB15b_Imp": sb15b_imp, "SB16_vio": sb16_vio,
        "ESD": esd, "ESD_NCOMP_out": esd_ncomp_out, "ESD_NCOMP_in": esd_ncomp_in,
        "ESD_Imp_out": esd_imp_out, "ESD_pl_vio": esd_pl_vio, "ESD9_vio": esd9_vio, "ESD10_vio": esd10_vio,
        "NAT": nat, "NAT_NCOMP_in": nat_ncomp_in, "NAT_COMP_out": nat_comp_out,
        "NAT4_vio": nat4_vio, "NAT5_vio": nat5_vio, "NAT_COMP_con": nat_comp_con_multi,
        "NAT8_vio": nat8_vio, "NAT_Poly_out": nat_poly_out, "NAT9a_vio": nat9a_vio,
        "NAT11_vio": nat11_vio, "NAT12_vio": nat12_vio,
        # Contact / Metal / Via / MSlot / GuardRing
        "Contact": contact, "Contact_COMP": contact_comp, "Contact_Poly": contact_poly,
        "Contact_Nbutt": contact_nbutt, "Contact_Pbutt": contact_pbutt,
        "Contact_CO7": contact_co7, "Poly_CO7": poly_co7, "CO9_vio": co9_vio, "CO11_vio": co11_vio,
        "Metal1": m1_drawn, "Metal1_noSR_LV": m1_nosram_lv,
        "Metal2": m2_drawn, "Metal3": m3_drawn, "Metal4": m4_drawn, "Metal5": m5_drawn,
        "Via1": via1, "Via2": via2, "Via3": via3, "Via4": via4,
        "M1_slot": m1_slot, "M2_slot": m2_slot, "M3_slot": m3_slot, "M4_slot": m4_slot, "M5_slot": m5_slot,
        "M1_slotted": m_slotted[1], "M2_slotted": m_slotted[2], "M3_slotted": m_slotted[3],
        "M4_slotted": m_slotted[4], "M5_slotted": m_slotted[5],
        "M4_dont_slot": m4_dont_slot_raw, "M5_dont_slot": top_dont_slot_raw,
        "GuardRing_MK": guard_ring_mk, "GR1_vio": gr1_vio, "GR3_vio": gr3_vio, "GR11_vio": gr11_vio,
        "GR_COMP_out": gr_comp_out, "GR_NW_out": gr_nw_out, "GR_PL_out": gr_pl_out,
        "GR_M1_out": gr_m_out[0], "GR_M2_out": gr_m_out[1], "GR_M3_out": gr_m_out[2],
        "GR_M4_out": gr_m_out[3], "GR_M5_out": gr_m_out[4],
        "GR_M1_in": gr_m_in[0], "GR_M2_in": gr_m_in[1], "GR_M3_in": gr_m_in[2],
        "GR_M4_in": gr_m_in[3], "GR_M5_in": gr_m_in[4], "GR_PCOMP_in": gr_pcomp_in,
        # Dummy & Exclude
        "COMP_dummy": comp_dummy, "Poly2_dummy": poly2_dummy, "DPF1_vio": dpf1_vio,
        "DCF_in_NW": dcf_in_nw, "DCF_in_DN": dcf_in_dn, "DCF_in_LPW": dcf_in_lpw, "DCF_in_DG": dcf_in_dg,
        "DPF_in_NW": dpf_in_nw, "DPF_in_DN": dpf_in_dn, "DPF_in_LPW": dpf_in_lpw, "DPF_in_DG": dpf_in_dg,
        "M1_dummy": m1_dummy, "M2_dummy": m2_dummy, "M3_dummy": m3_dummy, "M4_dummy": m4_dummy, "M5_dummy": m5_dummy,
        "DM_keepout": dm_keepout, "NDMY": ndmy, "PMNDMY": pmndmy,
        "RES_MK": res_mk, "IND_MK": ind_mk, "PAD": pad, "MTPMARK": mtpmark,
        # MIM-B
        "Fusetop": fusetop, "MIM_vplate": mim_vplate, "MIM_bplate": mim_bplate,
        "MIM_via4": mim_via4, "MIM_via4_in": mim_via4_in, "MIM_via4_bp": mim_via4_bp,
        "MIM7_vio": mim7_vio, "MIM11_vio": mim11_vio,
        # Resistors, BJT, MCell
        "HRES_res": hres_res, "HRES_poly": hres_poly, "HRES_cont": hres_cont, "HRES_sab": hres9_sab,
        "HRES10_vio": hres10_vio, "HRES12a_vio": hres12a_vio, "Poly_noSAB": poly_nosab,
        "LRES_poly": lres_poly, "LRES_cont": lres_cont, "LRES9a_vio": lres9a_vio,
        "PRES_poly": pres_poly, "PRES_cont": pres_cont, "PRES9a_vio": pres9a_vio,
        "RES_MK_big": res_mk_big, "Resistor": resistor,
        "DRC_BJT": drc_bjt, "BJT1_vio": bjt1_vio, "BJT2_vio": bjt2_vio,
        "BJT_COMP_out": bjt_comp_out, "LVS_BJT1_vio": lvs_bjt1_vio,
        "MCELL_MK": mcell_feol_mk,
        # eFuse
        "EFUSE_MK": efuse_mk, "EF_plfuse": ef_plfuse, "EF_cathode": ef_cathode, "EF_anode": ef_anode,
        "EF_cont_cat": ef_cont_cat, "EF_cont_ano": ef_cont_ano, "EF_excl_sep": ef_excl_sep, "EF_vio": ef_vio,
        # LDMOS
        "MVSD": mvsd, "MVPSD": mvpsd, "LD_N": ld_n, "LD_P": ld_p,
        "MDN_poly": mdn_poly, "MDN_ch": mdn_ch, "MDN_mvsd": mdn_mvsd,
        "MDN_pcomp_nb": mdn_pcomp_nb, "MDN_pcomp_b": mdn_pcomp_b, "MDN_src": mdn_src,
        "MDN_ncomp": mdn_ncomp, "MDN_ncomp_out": mdn_ncomp_out, "MDN_comp_mvsd": mdn_comp_mvsd, "MDN_vio": mdn_vio,
        "MDP_poly": mdp_poly, "MDP_ch": mdp_ch, "MDP_mvpsd": mdp_mvpsd, "MDP_dn": mdp_dn,
        "MDP_ncomp_nb": mdp_ncomp_nb, "MDP_ncomp_b": mdp_ncomp_b,
        "MDP_ncomp_dn": mdp_ncomp_dn, "MDP_pcomp_dn": mdp_pcomp_dn, "MDP_pcomp_out": mdp_pcomp_out,
        "MDP_nw_out": mdp_nw_out, "MDP_nc_out": mdp_nc_out,
        "MDP_comp_mvpsd": mdp_comp_mvpsd, "MDP_pcomp_mvpsd": mdp_pcomp_mvpsd,
        "MDP_ncomp_in_dn": mdp_ncomp_in_dn, "MDP_ncomp_gap": mdp_ncomp_gap, "MDP_pcomp_gap": mdp_pcomp_gap,
        "MDP_vio": mdp_vio,
        # SRAM 3.3V & 5.0V
        "SRAM_NW_LV": sram_nw_lv, "SRAM_PC_LV": sram_pc_lv, "SRAM_NC_LV": sram_nc_lv,
        "SRAM_CO_LV": sram_co_lv, "SRAM_CO_PL_LV": sram_co_pl_lv, "SRAM_CO_CP_LV": sram_co_cp_lv,
        "SRAM_PL_LV": sram_pl_lv, "SRAM_CP_LV": sram_cp_lv, "SRAM_M1_LV": sram_m1_lv,
        "SRAM_NW_MV": sram_nw_mv, "SRAM_PC_MV": sram_pc_mv, "SRAM_NC_MV": sram_nc_mv,
        "SRAM_CO_MV": sram_co_mv, "SRAM_CO_CP_MV": sram_co_cp_mv,
        "SRAM_PL_MV": sram_pl_mv, "SRAM_PL_MV_int": sram_pl_mv_int, "SRAM_CP_MV": sram_cp_mv,
        "SRAM_LPW_MV": sram_lpw_mv, "SRAM_PC_DN_MV": sram_pc_dn_mv, "SRAM_NC_DN_MV": sram_nc_dn_mv,
        "SRAM_PL5a_MV": sram_pl5a_mv, "SRAM_PL5b_MV": sram_pl5b_mv,
        # OTP_MK
        "OTP_COMP": comp_otp, "OTP_COMP_int": comp_otp_int,
        "OTP_Poly": poly_otp, "OTP_Poly_int": poly_otp_int,
        "OTP_SAB": sab_otp, "OTP_Tgate": tgate_otp, "O_PL2_vio": o_pl2_vio,
        "OTP_Poly3a": poly_otp_pl3a, "OTP_SAB_LV": sab_otp_lv, "OTP_SAB_MV": sab_otp_mv,
        "OTP_SAB_outC": sab_otp_out_c, "COMP_out_SAB": comp_out_sab,
        "OTP_SAB_outG": sab_otp_out_g, "Tgate_out_SAB": tgate_out_sab,
        "OTP_Cont_C": cont_otp_comp, "O_PL_ORT_vio": o_pl_ort_vio,
        # YMTP_MK
        "YMTP_NW_LV": ymtp_nw_lv, "YMTP_NW_MV": ymtp_nw_mv,
        "YMTP_CP_LV": ymtp_cp_lv, "YMTP_CP_MV": ymtp_cp_mv, "YMTP_CP_MV_int": ymtp_cp_mv_int,
        "YMTP_CP_MV_noOTP": ymtp_cp_mv_nootp,
        "YMTP_PL_LV": ymtp_pl_lv, "YMTP_PL_MV": ymtp_pl_mv, "YMTP_PL_MV_int": ymtp_pl_mv_int,
        "YMTP_PL1_LV": ymtp_pl1_lv,
        "Y_PL2_LV_vio": y_pl2_lv_vio, "Y_PL2_MV_vio": y_pl2_mv_vio,
        "YMTP_NC_LV": ymtp_nc_lv, "YMTP_NC_MV": ymtp_nc_mv,
        "YMTP_PL5a_LV": ymtp_pl5a_lv, "YMTP_PL5b_LV": ymtp_pl5b_lv,
        "YMTP_PL5a_MV": ymtp_pl5a_mv, "YMTP_PL5b_MV": ymtp_pl5b_mv,
    }

    print(f"[GF180-Extract] Derived regions done in {time.perf_counter() - t_phase:.1f}s; writing layers...", flush=True)
    t_phase = time.perf_counter()
    non_empty = 0
    written_cache = {}  # (id(reg), ckey, id(widx)) -> (out_path, npath, np_cnt, ne_cnt)
    for name, reg in edge_layers.items():
        ckey = conn_key_map.get(name)
        widx = well_idx_map.get(name)
        uidx = unreached_idx_map.get(name)
        npath = os.path.join(out_dir, f"{name}_nets.bin") if (ckey is not None or widx is not None) else None
        out_path = os.path.join(out_dir, f"{name}_edges.bin")
        cache_key = (id(reg), ckey, id(widx), id(uidx))
        prev = written_cache.get(cache_key)
        if prev is not None and not reg.is_empty():
            prev_ep, prev_np, np_cnt, ne_cnt = prev
            _unlink_if_exists(out_path)
            try:
                os.link(prev_ep, out_path)
            except OSError:
                shutil.copyfile(prev_ep, out_path)
            if npath and prev_np:
                _unlink_if_exists(npath)
                try:
                    os.link(prev_np, npath)
                except OSError:
                    shutil.copyfile(prev_np, npath)
            if np_cnt > 0:
                non_empty += 1
            continue
        np_cnt, ne_cnt = write_region_edges(reg, out_path,
                                            dx0, dy0, dx1, dy1, dbu_nm,
                                            net_index=widx, nets_path=npath,
                                            conn_ctx=(conn_idx if ckey else None), conn_key=ckey,
                                            unreached_idx=uidx)
        if not reg.is_empty():
            written_cache[cache_key] = (out_path, npath, np_cnt, ne_cnt)
        if np_cnt > 0:
            non_empty += 1
            print(f"  [EDGE] {name:22s}: {np_cnt:>8,} polys | {ne_cnt:>10,} edges", flush=True)

    via_layers = [
        ("Contact", contact), ("Contact_noSR", contact_nosram), ("Contact_noSR_LV", contact_nosr_lv),
        ("SRAM_CO_LV", sram_co_lv),
        ("Via1", via1), ("Via2", via2), ("Via3", via3), ("Via4", via4),
    ]
    via_cache = {}
    for name, reg in via_layers:
        out_vp = os.path.join(out_dir, f"{name}_vias.bin")
        prev_v = via_cache.get(id(reg))
        if prev_v is not None and not reg.is_empty():
            prev_vp, nv = prev_v
            _unlink_if_exists(out_vp)
            try:
                os.link(prev_vp, out_vp)
            except OSError:
                shutil.copyfile(prev_vp, out_vp)
            continue
        nv = write_region_vias(reg, out_vp, dx0, dy0, dx1, dy1, dbu_nm)
        if not reg.is_empty():
            via_cache[id(reg)] = (out_vp, nv)
        if nv > 0:
            print(f"  [VIA ] {name:22s}: {nv:>9,} cuts", flush=True)
    print(f"[GF180-Extract] Done: {len(edge_layers)} edge layers ({non_empty} populated), {len(via_layers)} via layers -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
