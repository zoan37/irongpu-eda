#!/usr/bin/env python3
"""
IronGPU-Antenna3D GDSII Extractor (IG3A0001)
Extracts true per-fabrication-layer disconnected polygon islands (area & perimeter)
and vertical layer-to-layer connectivity links from GDSII for bottom-up 11-stage
GPU Union-Find plasma-charging verification (exact GF180MCU antenna.rb physics!).
"""
import argparse
import os
import struct
import sys
import klayout.db as pya


def region_of(ly, top, layer, dtype=0):
    li = ly.find_layer(layer, dtype)
    if li is None or li < 0:
        return pya.Region()
    r = pya.Region(top.begin_shapes_rec(li))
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
    dbu = ly.dbu  # um per DBU

    comp = region_of(ly, top, 22, 0)
    poly2 = region_of(ly, top, 30, 0)
    dualgate = region_of(ly, top, 55, 0)
    nplus = region_of(ly, top, 32, 0)
    pplus = region_of(ly, top, 31, 0)
    contact = region_of(ly, top, 33, 0)
    m1 = region_of(ly, top, 34, 0)
    v1 = region_of(ly, top, 35, 0)
    m2 = region_of(ly, top, 36, 0)
    v2 = region_of(ly, top, 38, 0)
    m3 = region_of(ly, top, 42, 0)
    v3 = region_of(ly, top, 40, 0)
    m4 = region_of(ly, top, 46, 0)
    v4 = region_of(ly, top, 41, 0)
    m5 = region_of(ly, top, 81, 0)

    gate_all = (comp & poly2)
    gate_all.merge()
    nom_gate = (gate_all - dualgate)
    nom_gate.merge()
    thick_gate = (gate_all & dualgate)
    thick_gate.merge()

    diode_diff = (comp - poly2) & (nplus | pplus)
    diode_diff.merge()

    # Build node table & per-layer polygon lists (with bbox for fast overlap queries)
    nodes = []  # (stage, flags, area_um2, perim_um)
    layer_polys = {}  # key -> list of (node_id, pya.Polygon, pya.Box)

    def add_layer(key, region, stage, flags=0):
        lst = []
        for p in region.each():
            nid = len(nodes)
            area_um2 = p.area() * (dbu * dbu)
            perim_um = p.perimeter() * dbu
            nodes.append((stage, flags, area_um2, perim_um))
            lst.append((nid, p, p.bbox()))
        layer_polys[key] = lst

    add_layer("nom_gate", nom_gate, 0, 0)
    add_layer("thick_gate", thick_gate, 0, 1)
    add_layer("diode", diode_diff, 1, 0)
    add_layer("poly2", poly2, 2, 0)
    add_layer("contact", contact, 3, 0)
    add_layer("m1", m1, 4, 0)
    add_layer("v1", v1, 5, 0)
    add_layer("m2", m2, 6, 0)
    add_layer("v2", v2, 7, 0)
    add_layer("m3", m3, 8, 0)
    add_layer("v3", v3, 9, 0)
    add_layer("m4", m4, 10, 0)
    add_layer("v4", v4, 11, 0)
    add_layer("m5", m5, 12, 0)

    # Spatial grid hash for fast exact polygon overlap linking between adjacent vertical layers
    links = []
    def link_layers(k_a, k_b, link_stage):
        la = layer_polys.get(k_a, [])
        lb = layer_polys.get(k_b, [])
        if not la or not lb:
            return
        # Build 2D grid index on the smaller or larger list (choose la as grid)
        cell_sz = max(1, int(round(10.0 / dbu)))  # 10 um buckets
        grid = {}
        for idx_a, (na, pa, ba) in enumerate(la):
            gx0, gx1 = ba.left // cell_sz, ba.right // cell_sz
            gy0, gy1 = ba.bottom // cell_sz, ba.top // cell_sz
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    grid.setdefault((gx, gy), []).append(idx_a)
        seen_pairs = set()
        for nb, pb, bb in lb:
            gx0, gx1 = bb.left // cell_sz, bb.right // cell_sz
            gy0, gy1 = bb.bottom // cell_sz, bb.top // cell_sz
            cands = set()
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    bucket = grid.get((gx, gy))
                    if bucket:
                        cands.update(bucket)
            rb_single = None
            for idx_a in cands:
                na, pa, ba = la[idx_a]
                if not ba.overlaps(bb):
                    continue
                pair = (na, nb)
                if pair in seen_pairs:
                    continue
                if rb_single is None:
                    rb_single = pya.Region(pb)
                if not (pya.Region(pa) & rb_single).is_empty():
                    seen_pairs.add(pair)
                    links.append((na, nb, link_stage))

    link_layers("nom_gate", "poly2", 2)
    link_layers("thick_gate", "poly2", 2)
    link_layers("poly2", "contact", 3)
    link_layers("diode", "contact", 3)
    link_layers("contact", "m1", 4)
    link_layers("m1", "v1", 5)
    link_layers("v1", "m2", 6)
    link_layers("m2", "v2", 7)
    link_layers("v2", "m3", 8)
    link_layers("m3", "v3", 9)
    link_layers("v3", "m4", 10)
    link_layers("m4", "v4", 11)
    link_layers("v4", "m5", 12)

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
