#!/usr/bin/env python3
"""
IronGPU-DRT v2 OpenROAD ODB/DEF Wire Importer (IGWIR001 -> Routed .odb + .def)
==============================================================================
Reads real physical wire segments and vias emitted by `build/irongpu_drt_v2`
(`routed.igwires`) and encodes them directly into an OpenROAD `.odb` database
using `odb.dbWireEncoder`, producing a real routed `.odb` and `.def` ready for
OpenROAD DRC verification, STA, RCX, and KLayout GDSII StreamOut.

Usage:
    openroad -python -exit extractors/import_drt_to_odb.py \
        <in_postcts.odb> <routed.igwires> <out_routed.odb> [out_routed.def]
"""

import struct
import sys
import time
import odb


def import_wires(odb_in: str, wires_path: str, odb_out: str, def_out: str = None, db=None):
    t0 = time.time()
    if db is None:
        db = odb.dbDatabase.create()
        odb.read_db(db, odb_in)
    tech = db.getTech()
    block = db.getChip().getBlock()

    is_sky130 = tech.findLayer("met2") is not None
    prefix = "met" if is_sky130 else "Metal"
    layers = [None] + [tech.findLayer(f"{prefix}{i}") for i in range(1, 6)]
    # Default single-cut vias matching preferred routing directions:
    # M1(H)->M2(V), M2(V)->M3(H), M3(H)->M4(V), M4(V)->M5(H)
    via_names = (
        [None, "M1M2_PR", "M2M3_PR", "M3M4_PR", "M4M5_PR"]
        if is_sky130 else
        [None, "Via1_HV", "Via2_VH", "Via3_HV", "Via4_VH"]
    )
    vias = [None] + [tech.findVia(v) for v in via_names[1:]]
    for i in range(1, 5):
        if vias[i] is None:
            # Fallback to any default via bridging layer i -> i+1
            for tv in tech.getVias():
                if (tv.isDefault()
                        and tv.getBottomLayer().getName() == f"{prefix}{i}"
                        and tv.getTopLayer().getName() == f"{prefix}{i+1}"):
                    vias[i] = tv
                    break
        if vias[i] is None:
            for tv in tech.getVias():
                if (tv.getBottomLayer().getName() == f"{prefix}{i}"
                        and tv.getTopLayer().getName() == f"{prefix}{i+1}"):
                    vias[i] = tv
                    break
        assert vias[i] is not None, f"Missing tech via for {prefix}{i}->{prefix}{i+1}"

    with open(wires_path, "rb") as f:
        magic = f.read(8)
        assert magic == b"IGWIR001", f"Bad magic: {magic!r}"
        num_nets, num_segs, num_vias, name_bytes = struct.unpack("<IIII", f.read(16))

        # Per-net segment & via index ranges: (seg_off, seg_cnt, via_off, via_cnt) = 16 B/net
        net_meta = f.read(num_nets * 16)
        # Segs: (x0 i32, y0 i32, x1 i32, y1 i32, layer u8, pad u8, pad2 u16) = 20 B/seg
        seg_buf = f.read(num_segs * 20)
        # Vias: (x i32, y i32, via_idx u8, pad u8, pad2 u16) = 12 B/via
        via_buf = f.read(num_vias * 12)
        name_blob = f.read(name_bytes)

    names = name_blob.rstrip(b"\0").split(b"\0")
    assert len(names) == num_nets, f"Name count mismatch: {len(names)} != {num_nets}"

    enc = odb.dbWireEncoder()
    encoded_nets = 0
    total_segs_written = 0
    total_vias_written = 0

    unpack_meta = struct.Struct("<IIII").unpack_from
    unpack_seg = struct.Struct("<iiiiB").unpack_from
    unpack_via = struct.Struct("<iiB").unpack_from
    find_net = block.findNet
    create_wire = odb.dbWire.create
    enc_begin = enc.begin
    enc_end = enc.end
    enc_new_path = enc.newPath
    enc_add_point = enc.addPoint
    enc_add_via = enc.addTechVia

    for ni in range(num_nets):
        so, sc, vo, vc = unpack_meta(net_meta, ni * 16)
        if sc == 0 and vc == 0:
            continue
        net = find_net(names[ni].decode("utf-8"))
        if net is None:
            continue
        wire = net.getWire()
        if wire is None:
            wire = create_wire(net)
        enc_begin(wire)

        prev_li = -1
        prev_x = -2147483648
        prev_y = -2147483648
        off = so * 20
        end_off = off + sc * 20
        while off < end_off:
            x0, y0, x1, y1, li = unpack_seg(seg_buf, off)
            off += 20
            if li < 1 or li > 5:
                continue
            if li == prev_li and x0 == prev_x and y0 == prev_y:
                if x1 != x0 or y1 != y0:
                    enc_add_point(x1, y1)
                    prev_x, prev_y = x1, y1
            else:
                enc_new_path(layers[li], "ROUTED")
                enc_add_point(x0, y0)
                if x1 != x0 or y1 != y0:
                    enc_add_point(x1, y1)
                    prev_x, prev_y = x1, y1
                else:
                    prev_x, prev_y = x0, y0
                prev_li = li
            total_segs_written += 1

        voff = vo * 12
        vend_off = voff + vc * 12
        while voff < vend_off:
            vx, vy, vi = unpack_via(via_buf, voff)
            voff += 12
            if vi < 1 or vi > 4:
                continue
            enc_new_path(layers[vi], "ROUTED")
            enc_add_point(vx, vy)
            enc_add_via(vias[vi])
            total_vias_written += 1

        enc_end()
        encoded_nets += 1

    odb.write_db(db, odb_out)
    if def_out:
        odb.write_def(block, def_out)

    dt = time.time() - t0
    print(
        f"[IronGPU-DRT v2 Import] {wires_path} -> {odb_out} ({dt:.2f} s)\n"
        f"  Encoded Nets: {encoded_nets}/{num_nets} | Wire Segs: {total_segs_written} | Vias: {total_vias_written}"
    )


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: openroad -python -exit import_drt_to_odb.py <in.odb> <in.igwires> <out.odb> [out.def]")
        sys.exit(1)
    import_wires(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
