import struct, sys, pya

gds_in, out_dir = sys.argv[1], sys.argv[2]
ly = pya.Layout()
ly.read(gds_in)
top = ly.top_cell()
dbu_nm = ly.dbu * 1000.0
LAYERS = {
    "Metal2": [(36, 0), (36, 4)],
    "Metal3": [(42, 0), (42, 4)],
    "Metal4": [(46, 0), (46, 4)],
    "Metal5": [(81, 0), (81, 4)],
}
for name, specs in LAYERS.items():
    reg = pya.Region()
    for lnum, dt in specs:
        li = ly.find_layer(lnum, dt)
        if li >= 0:
            reg += pya.Region(top.begin_shapes_rec(li))
    # Merge all touching/overlapping shapes so density is 100% exact (zero double-counting!)
    reg.merge()
    rects = []
    for p in reg.decompose_trapezoids_to_region(pya.Polygon.TD_htrapezoids).each():
        # Decompose every merged polygon into exact non-overlapping orthogonal boxes!
        bb = p.bbox()
        rects.append((int(round(bb.left * dbu_nm)), int(round(bb.bottom * dbu_nm)),
                      int(round(bb.right * dbu_nm)), int(round(bb.top * dbu_nm))))
    out_p = f"{out_dir}/{name}.bin"
    with open(out_p, "wb") as f:
        f.write(struct.pack("<I", len(rects)))
        for r in rects:
            f.write(struct.pack("<iiii", *r))
    print(f"[extract merged] {name}: {len(rects):,} exact non-overlapping rects -> {out_p}")
