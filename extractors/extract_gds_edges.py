#!/usr/bin/env python3
"""
IronGPU-DRC v2 Extractor — True Merged Polygon Boundary Edges (Zero Slice Artifacts!)
Extracts exact CCW-oriented outer/hole boundary edges from KLayout's merged polygons
for Metal1..Metal5 (and Via1..Via4) from a GF180MCU GDSII file.

Binary format per layer (IGED0001):
  Header: magic(8B) num_edges(u32) num_polys(u32) die_x0(i32) die_y0(i32) die_x1(i32) die_y1(i32)  (all nm!)
  Edge (24 bytes): int32 x0, y0, x1, y1 (nm, directed so material interior is to the LEFT!)
                   uint32 poly_id | uint16 dir (0=+X/bottom, 1=+Y/right, 2=-X/top, 3=-Y/left) | uint16 flags
"""
import os
import struct
import sys
import pya

LAYERS = [
    # Front-End-of-Line (FEOL) Transistor & Well Layers
    ("Nwell",  21, 0),
    ("COMP",   22, 0),
    ("Poly2",  30, 0),
    ("Pplus",  31, 0),
    ("Nplus",  32, 0),
    # Back-End-of-Line (BEOL) 5-Metal Interconnect Stack
    ("Metal1", 34, 0),
    ("Metal2", 36, 0),
    ("Metal3", 42, 0),
    ("Metal4", 46, 0),
    ("Metal5", 81, 0),
]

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
            d = 0 if x1 > x0 else 2  # 0: bottom edge (interior UP/+Y), 2: top edge (interior DOWN/-Y)
        elif x0 == x1:
            d = 1 if y1 > y0 else 3  # 1: right edge (interior LEFT/-X), 3: left edge (interior RIGHT/+X)
        else:
            d = 4  # diagonal / 45-deg edge (e.g. sealring chamfer)
        edges_out.append((x0, y0, x1, y1, poly_id, d, flags))

def main():
    if len(sys.argv) < 3:
        print("Usage: extract_gds_edges.py <chip_top.gds> <out_dir>")
        sys.exit(1)
    gds_path, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    ly = pya.Layout()
    ly.read(gds_path)
    top = ly.top_cell()
    dbu_nm = ly.dbu * 1000.0  # e.g. 0.001 um -> 1.0 nm; 0.005 um -> 5.0 nm
    bb = top.bbox()
    dx0, dy0 = int(round(bb.left * dbu_nm)), int(round(bb.bottom * dbu_nm))
    dx1, dy1 = int(round(bb.right * dbu_nm)), int(round(bb.top * dbu_nm))
    print(f"[Edges] Loaded {gds_path} | dbu={dbu_nm:.2f} nm | die=({dx0}..{dx1}, {dy0}..{dy1}) nm")

    include_dummy = ("--include-dummy" in sys.argv)
    for name, lnum, dnum in LAYERS:
        li = ly.find_layer(lnum, dnum)
        edges = []
        pid = 0
        reg = pya.Region()
        if li is not None and li >= 0:
            reg |= pya.Region(top.begin_shapes_rec(li))
        if include_dummy and name in ("COMP", "Poly2", "Metal1", "Metal2", "Metal3", "Metal4", "Metal5"):
            li_d = ly.find_layer(lnum, 4)
            if li_d is not None and li_d >= 0:
                reg |= pya.Region(top.begin_shapes_rec(li_d))
        if not reg.is_empty():
            reg.merge()
            for poly in reg.each():
                # KLayout merged polygons: hull is oriented CW or CCW; normalize hull to CCW (+area)
                # and holes to CW (-area) so material interior is ALWAYS strictly to the LEFT of every edge!
                hull = list(poly.each_point_hull())
                area2 = 0
                nh = len(hull)
                for i in range(nh):
                    p0, p1 = hull[i], hull[(i + 1) % nh]
                    area2 += p0.x * p1.y - p1.x * p0.y
                if area2 < 0:
                    hull.reverse()
                emit_loop(hull, pid, edges, dbu_nm, flags=0)
                for hi in range(poly.holes()):
                    hole = list(poly.each_point_hole(hi))
                    harea2 = 0
                    nk = len(hole)
                    for i in range(nk):
                        p0, p1 = hole[i], hole[(i + 1) % nk]
                        harea2 += p0.x * p1.y - p1.x * p0.y
                    if harea2 > 0:
                        hole.reverse()
                    emit_loop(hole, pid, edges, dbu_nm, flags=1)
                pid += 1

        out_p = os.path.join(out_dir, f"{name}_edges.bin")
        with open(out_p, "wb") as f:
            f.write(struct.pack("<8sIIiiii", b"IGED0001", len(edges), pid, dx0, dy0, dx1, dy1))
            for e in edges:
                f.write(struct.pack("<iiiiIHH", *e))
        print(f"  {name}: {pid:,} merged polygons -> {len(edges):,} exact boundary edges -> {out_p}")

if __name__ == "__main__":
    main()
