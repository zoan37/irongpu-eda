#!/usr/bin/env python3
"""
IronGPU-ViaDRC Extractor — Extract ALL Via1..Via4 & Contact squares from GF180MCU GDSII
for exact GPU foundry rule verification (V*.1 exact 260x260nm size, V*.2a min 260nm spacing,
CO.1 exact 220x220nm size, CO.2a min 250nm spacing).

Binary format per layer (IGVI0001):
  Header: magic(8B) num_vias(u32) die_x0(i32) die_y0(i32) die_x1(i32) die_y1(i32)  (nm)
  Via (16 bytes): int32 x0, y0, x1, y1 (nm)
"""
import os
import struct
import sys
import pya

VIA_LAYERS = [
    ("Contact", 33, 0),
    ("Via1",    35, 0),
    ("Via2",    38, 0),
    ("Via3",    40, 0),
    ("Via4",    41, 0),
]

def main():
    if len(sys.argv) < 3:
        print("Usage: extract_gds_vias.py <chip_top.gds> <out_dir>")
        sys.exit(1)
    gds_path, out_dir = sys.argv[1], sys.argv[2]
    req_top = None
    if "--top" in sys.argv:
        ti = sys.argv.index("--top")
        if ti + 1 < len(sys.argv):
            req_top = sys.argv[ti + 1]
    os.makedirs(out_dir, exist_ok=True)

    ly = pya.Layout()
    ly.read(gds_path)
    top = ly.cell(req_top) if req_top else ly.top_cell()
    if top is None:
        sys.exit(f"ERROR: Top cell '{req_top}' not found")
    dbu_nm = ly.dbu * 1000.0
    bb = top.bbox()
    dx0, dy0 = int(round(bb.left * dbu_nm)), int(round(bb.bottom * dbu_nm))
    dx1, dy1 = int(round(bb.right * dbu_nm)), int(round(bb.top * dbu_nm))
    print(f"[Vias] Loaded {gds_path} | dbu={dbu_nm:.2f} nm")

    for name, lnum, dnum in VIA_LAYERS:
        li = ly.find_layer(lnum, dnum)
        vias = []
        if li is not None and li >= 0:
            # Merge overlapping duplicate cuts first (matching KLayout via.rb!)
            reg = pya.Region(top.begin_shapes_rec(li))
            reg.merge()
            for p in reg.each():
                b = p.bbox()
                x0 = int(round(b.left * dbu_nm))
                y0 = int(round(b.bottom * dbu_nm))
                if not p.is_box():
                    # Non-rectangular cut (diamond/notched): emit invalid 1x1nm sentinel so ViaDRC flags it!
                    vias.append((x0, y0, x0 + 1, y0 + 1))
                else:
                    vias.append((
                        x0, y0,
                        int(round(b.right * dbu_nm)),
                        int(round(b.top * dbu_nm)),
                    ))
        out_p = os.path.join(out_dir, f"{name}_vias.bin")
        with open(out_p, "wb") as f:
            f.write(struct.pack("<8sIiiii", b"IGVI0001", len(vias), dx0, dy0, dx1, dy1))
            for v in vias:
                f.write(struct.pack("<4i", *v))
        print(f"  {name:7s}: {len(vias):>9,} exact merged via cuts -> {out_p}")

if __name__ == "__main__":
    main()
