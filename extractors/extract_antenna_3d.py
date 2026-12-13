#!/usr/bin/env python3
"""
IronGPU-Antenna3D GDSII Extractor (IG3A0001)
Extracts true per-fabrication-layer disconnected polygon islands (area & perimeter)
and vertical layer-to-layer connectivity links from GDSII for bottom-up 11-stage
GPU Union-Find plasma-charging verification (exact GF180MCU antenna.rb physics!).

Uses KLayout hierarchical DeepShapeStore (multithreaded C++) and streams adjacent
fabrication stages with compact integer-box representation for cut layers so even
140 MB, 8.6M-contact tapeout GDSIIs extract cleanly with low RAM.
"""
import argparse
import os
import struct
import sys
try:
    import pya
except ImportError:
    import klayout.db as pya


def region_of(ly, top, layer, dtype=0, dss=None):
    li = ly.find_layer(layer, dtype)
    if li is None or li < 0:
        return pya.Region()
    r = pya.Region(top.begin_shapes_rec(li), dss) if dss is not None else pya.Region(top.begin_shapes_rec(li))
    if dss is None:
        r.merge()
    return r


def main():
    ap = argparse.ArgumentParser(description="Extract 3D fabrication-stage antenna graph (IG3A0001) from GDSII")
    ap.add_argument("gds_path")
    ap.add_argument("out_bin")
    ap.add_argument("--top", default=None)
    ap.add_argument("--metal-top", type=int, default=11, choices=[6, 9, 11, 30])
    args = ap.parse_args()

    ly = pya.Layout()
    ly.read(args.gds_path)
    top = ly.cell(args.top) if args.top else ly.top_cell()
    if top is None:
        sys.exit("ERROR: Top cell not found")
    dss = pya.DeepShapeStore()
    dss.threads = os.cpu_count() or 8
    dbu = ly.dbu  # um per DBU
    dbu2 = dbu * dbu

    comp     = region_of(ly, top, 22, 0, dss)
    poly2    = region_of(ly, top, 30, 0, dss)
    dualgate = region_of(ly, top, 55, 0, dss)
    nwell    = region_of(ly, top, 21, 0, dss)
    dnwell   = region_of(ly, top, 12, 0, dss)
    lvpwell  = region_of(ly, top, 204, 0, dss)
    nplus    = region_of(ly, top, 32, 0, dss)
    pplus    = region_of(ly, top, 31, 0, dss)
    res_mk   = region_of(ly, top, 110, 5, dss)
    fusetop  = region_of(ly, top, 75, 0, dss)
    contact  = region_of(ly, top, 33, 0, dss)
    m1       = region_of(ly, top, 34, 0, dss)
    v1       = region_of(ly, top, 35, 0, dss)
    m2       = region_of(ly, top, 36, 0, dss)
    v2       = region_of(ly, top, 38, 0, dss)
    m3       = region_of(ly, top, 42, 0, dss)
    v3       = region_of(ly, top, 40, 0, dss)
    m4       = region_of(ly, top, 46, 0, dss)
    v4       = region_of(ly, top, 41, 0, dss)
    m5       = region_of(ly, top, 81, 0, dss)

    # Exact generic_layers.rb + antenna.rb definitions for gf180mcuD (5LM 11K, mim_option=B):
    all_nwell = (dnwell - lvpwell) | nwell
    ncomp     = comp & nplus
    pcomp     = comp & pplus
    ncomp_con = ncomp - poly2
    pcomp_con = pcomp - poly2

    gate_all   = (comp & poly2) - res_mk
    nom_gate   = gate_all - dualgate
    thick_gate = gate_all & dualgate

    n_diode = ncomp_con - nwell
    p_diode = pcomp_con & nwell
    ntap    = (ncomp & all_nwell) - res_mk

    nodes = []       # (stage, flags, area_um2, perim_um)
    layer_data = {}  # key -> (is_cut, list of (nid, pya.Box, pya.Polygon_or_None))
    rtree_cache = {} # key -> (idx_ly, idx_cell, li, pid_to_nid)

    def materialize(key, region, stage, flags=0, zero_area=False, is_cut=False):
        lst = []
        if not region.is_empty():
            region.merge()
            for p in region.each():
                nid = len(nodes)
                area_um2 = 0.0 if zero_area else (p.area() * dbu2)
                perim_um = 0.0 if zero_area else (p.perimeter() * dbu)
                nodes.append((stage, flags, area_um2, perim_um))
                b = p.bbox()
                lst.append((nid, b, None if p.is_box() else p))
        layer_data[key] = (is_cut, lst)
        return lst

    def get_rtree(keys):
        if isinstance(keys, str):
            keys = (keys,)
        cached = rtree_cache.get(keys)
        if cached is not None:
            return cached
        idx_ly = pya.Layout()
        idx_ly.start_changes()
        idx_cell = idx_ly.create_cell("IDX")
        li = idx_ly.layer(0, 0)
        shapes = idx_cell.shapes(li)
        pid_to_nid = {}
        BoxWP = pya.BoxWithProperties
        PolyWP = pya.PolygonWithProperties
        for key in keys:
            _, lst = layer_data[key]
            for nid, b, p in lst:
                pid = idx_ly.properties_id({0: nid})
                pid_to_nid[pid] = nid
                if p is None:
                    shapes.insert(BoxWP(b, pid))
                elif p.num_points() <= 16 or b.area() <= 4 * p.area():
                    shapes.insert(PolyWP(p, pid))
                else:
                    # Decompose sparse/giant polygons (VDD/VSS power grids, sealrings) into tight trapezoids
                    for t in pya.Region(p).decompose_trapezoids_to_region().each():
                        if t.is_box():
                            shapes.insert(BoxWP(t.bbox(), pid))
                        else:
                            shapes.insert(PolyWP(t, pid))
        idx_ly.end_changes()
        val = (idx_ly, shapes, pid_to_nid)
        rtree_cache[keys] = val
        return val

    links = []

    def link_layers(k_a, k_b, link_stage):
        entry_a = layer_data.get(k_a)
        entry_b = layer_data.get(k_b)
        if not entry_a or not entry_b:
            return
        cut_a, la = entry_a
        cut_b, lb = entry_b
        if not la or not lb:
            return
        if cut_a and not cut_b:
            idx_keys, qry_lst, swapped = (k_b,), la, False
        elif cut_b and not cut_a:
            idx_keys, qry_lst, swapped = (k_a,), lb, True
        elif len(la) <= len(lb):
            idx_keys, qry_lst, swapped = (k_a,), lb, True
        else:
            idx_keys, qry_lst, swapped = (k_b,), la, False

        _, shapes, pid_to_nid = get_rtree(idx_keys)
        each_ov = shapes.each_overlapping
        for nq, bq, pq in qry_lst:
            hit_nids = None
            rq = None
            for s in each_ov(bq):
                ni = pid_to_nid[s.prop_id]
                if hit_nids is not None and ni in hit_nids:
                    continue
                if pq is None and s.is_box():
                    if hit_nids is None:
                        hit_nids = {ni}
                    else:
                        hit_nids.add(ni)
                else:
                    if rq is None:
                        rq = pya.Region(pq if pq is not None else bq)
                    rs = pya.Region(s.box if s.is_box() else s.polygon)
                    if not (rq & rs).is_empty():
                        if hit_nids is None:
                            hit_nids = {ni}
                        else:
                            hit_nids.add(ni)
            if hit_nids:
                if swapped:
                    for ni in hit_nids:
                        links.append((ni, nq, link_stage))
                else:
                    for ni in hit_nids:
                        links.append((nq, ni, link_stage))

    def link_many_to_cut(bottom_keys, cut_key, link_stage):
        valid_keys = tuple(k for k in bottom_keys if layer_data.get(k) and layer_data[k][1])
        entry_c = layer_data.get(cut_key)
        if not valid_keys or not entry_c or not entry_c[1]:
            return
        _, shapes, pid_to_nid = get_rtree(valid_keys)
        each_ov = shapes.each_overlapping
        for nq, bq, pq in entry_c[1]:
            hit_nids = None
            rq = None
            for s in each_ov(bq):
                ni = pid_to_nid[s.prop_id]
                if hit_nids is not None and ni in hit_nids:
                    continue
                if pq is None and s.is_box():
                    if hit_nids is None:
                        hit_nids = {ni}
                    else:
                        hit_nids.add(ni)
                else:
                    if rq is None:
                        rq = pya.Region(pq if pq is not None else bq)
                    rs = pya.Region(s.box if s.is_box() else s.polygon)
                    if not (rq & rs).is_empty():
                        if hit_nids is None:
                            hit_nids = {ni}
                        else:
                            hit_nids.add(ni)
            if hit_nids:
                for ni in hit_nids:
                    links.append((ni, nq, link_stage))

    def drop(key):
        layer_data.pop(key, None)
        for rk in [k for k in rtree_cache if key in k]:
            rtree_cache.pop(rk, None)

    # Stream bottom-up and free completed layers immediately to keep peak RAM low!
    materialize("nom_gate", nom_gate, 0, 0)
    materialize("thick_gate", thick_gate, 0, 1)
    materialize("poly2", poly2, 2, 0)
    link_layers("nom_gate", "poly2", 2)
    link_layers("thick_gate", "poly2", 2)
    drop("nom_gate"); drop("thick_gate")

    materialize("n_diode", n_diode, 1, 0)
    materialize("p_diode", p_diode, 1, 0)
    materialize("nwell", nwell, 1, 0)
    materialize("ntap", ntap, 1, 0, zero_area=True)
    link_layers("ntap", "nwell", 1)
    drop("nwell")

    materialize("contact", contact, 3, 0, is_cut=True)
    link_many_to_cut(["poly2", "n_diode", "p_diode", "ntap"], "contact", 3)
    drop("poly2"); drop("n_diode"); drop("p_diode"); drop("ntap")

    materialize("m1", m1, 4, 0)
    link_layers("contact", "m1", 4)
    drop("contact")

    materialize("v1", v1, 5, 0, is_cut=True)
    link_layers("m1", "v1", 5)
    drop("m1")

    materialize("m2", m2, 6, 0)
    link_layers("v1", "m2", 6)
    drop("v1")

    materialize("v2", v2, 7, 0, is_cut=True)
    link_layers("m2", "v2", 7)
    drop("m2")

    materialize("m3", m3, 8, 0)
    link_layers("v2", "m3", 8)
    drop("v2")

    materialize("v3", v3, 9, 0, is_cut=True)
    link_layers("m3", "v3", 9)
    drop("m3")

    materialize("m4", m4, 10, 0)
    link_layers("v3", "m4", 10)
    drop("v3")

    materialize("fusetop", fusetop, 0, 2)  # MIM-B capacitor top plate (mf=15)
    # Split Via4 into non-MIM (connects M4 <-> M5) vs MIM top-plate (connects Fusetop <-> M5 ONLY,
    # NEVER M4 bottom plate, preventing MIM capacitor shorting!)
    v4_no_mim = (v4 - fusetop) if not fusetop.is_empty() else v4
    v4_mim    = (v4 & fusetop) if not fusetop.is_empty() else pya.Region()
    materialize("v4_no_mim", v4_no_mim, 11, 0, is_cut=True)
    materialize("v4_mim",    v4_mim,    11, 0, is_cut=True)
    link_layers("m4",      "v4_no_mim", 11)
    link_layers("fusetop", "v4_mim",    11)
    drop("m4"); drop("fusetop")

    materialize("m5", m5, 12, 0)
    link_layers("v4_no_mim", "m5", 12)
    link_layers("v4_mim",    "m5", 12)
    drop("v4_no_mim"); drop("v4_mim"); drop("m5")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_bin)), exist_ok=True)
    with open(args.out_bin, "wb") as f:
        f.write(struct.pack("<8sIII", b"IG3A0001", len(nodes), len(links), args.metal_top))
        for st, fl, ar, pe in nodes:
            f.write(struct.pack("<IIdd", st, fl, ar, pe))
        for u, v, ls in links:
            f.write(struct.pack("<III", u, v, ls))
    print(f"[Antenna3D-Ext] Wrote {args.out_bin}: {len(nodes):,} islands, {len(links):,} vertical links")


if __name__ == "__main__":
    main()
