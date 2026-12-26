#!/usr/bin/env python3
"""
IronGPU-CTS: Apply GPU Zero-Skew DME Clock Tree directly into OpenROAD ODB
==========================================================================
Reads `tree.igcto` emitted by `build/irongpu_cts`, instantiates every physical
`clkbuf_8` / `clkbuf_16` node at its exact DME zero-skew `(x, y)` coordinate,
creates the hierarchical clock sub-nets, and reconnects every FF `CLK`/`CLKN`
pin cleanly to its balanced leaf clock buffer!

Usage:
    openroad -python -exit extractors/apply_cts_to_odb.py \
        <in.odb> <design.igcts.json> <tree.igcto> <out_cts.odb>
"""

import argparse
import json
import os
import struct
import sys
import time
import odb

CLK_MASTERS_GF180 = [
    "gf180mcu_fd_sc_mcu7t5v0__clkbuf_4",
    "gf180mcu_fd_sc_mcu7t5v0__clkbuf_8",
    "gf180mcu_fd_sc_mcu7t5v0__clkbuf_16",
]
CLK_MASTERS_SKY130 = [
    "sky130_fd_sc_hd__clkbuf_4",
    "sky130_fd_sc_hd__clkbuf_8",
    "sky130_fd_sc_hd__clkbuf_16",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("odb_in")
    ap.add_argument("meta_json")
    ap.add_argument("tree_igcto")
    ap.add_argument("odb_out")
    ap.add_argument("--legalize", action="store_true", help="Run OpenROAD detailed_placement in-memory before writing ODB")
    ap.add_argument("--pad", type=int, default=1)
    ap.add_argument("--max-disp", type=int, default=500)
    ap.add_argument("--extract-buffer", default=None, help="Also extract IGBF buffer candidates in-memory before exit")
    ap.add_argument("--max-fanout", type=int, default=16)
    ap.add_argument("--max-wire-um", type=float, default=650.0)
    args = ap.parse_args()

    t0 = time.time()
    meta = json.load(open(args.meta_json))
    dbu = float(meta["dbu"])
    clk_net_name = meta["clk_net"]
    sinks_meta = meta["sinks"]

    with open(args.tree_igcto, "rb") as f:
        magic = f.read(8)
        assert magic == b"IGCO0001", f"Bad IGCO magic: {magic}"
        n_sinks, n_nodes, depth = struct.unpack("<3I", f.read(12))
        nodes = [struct.unpack("<iffffII", f.read(28)) for _ in range(n_nodes)]
        sink_buf = list(struct.unpack(f"<{n_sinks}i", f.read(4 * n_sinks)))

    design = None
    tech = None
    if args.legalize:
        from openroad import Design, Tech
        tech = Tech()
        design = Design(tech)
        design.readDb(args.odb_in)
        block = design.getBlock()
        db = block.getDataBase()
    else:
        db = odb.dbDatabase.create()
        odb.read_db(db, args.odb_in)
        block = db.getChip().getBlock()

    masters = {}
    for lib in db.getLibs():
        for m in lib.getMasters():
            nm = m.getName()
            if nm in CLK_MASTERS_GF180 or nm in CLK_MASTERS_SKY130:
                masters[nm] = m
    is_sky130 = all(nm in masters for nm in CLK_MASTERS_SKY130)
    CLK_MASTERS = CLK_MASTERS_SKY130 if is_sky130 else CLK_MASTERS_GF180
    in_pin, out_pin = ("A", "X") if is_sky130 else ("I", "Z")
    cm = [masters[nm] for nm in CLK_MASTERS]

    root_net = block.findNet(clk_net_name)
    assert root_net is not None, f"Clock net {clk_net_name} not found!"

    # Step 1: Create all DME clock buffer instances + output clock sub-nets
    buf_insts = [None] * n_nodes
    buf_nets = [None] * n_nodes
    for nid, (parent, bx, by, sub_d, sub_c, dcls, lv) in enumerate(nodes):
        m = cm[min(2, dcls)]
        inst = odb.dbInst_create(block, m, f"igcts_L{lv}_{nid}")
        inst.setOrient("R0")
        inst.setLocation(int(round(bx * dbu)), int(round(by * dbu)))
        inst.setPlacementStatus("PLACED")
        cnet = odb.dbNet_create(block, f"igcts_net_L{lv}_{nid}")
        cnet.setSigType("CLOCK")
        inst.findITerm(out_pin).connect(cnet)
        buf_insts[nid] = inst
        buf_nets[nid] = cnet

    # Step 2: Wire each buffer input to its parent (root_net if parent == -1, else parent buffer's net)
    for nid, (parent, bx, by, sub_d, sub_c, dcls, lv) in enumerate(nodes):
        pnet = root_net if parent < 0 else buf_nets[parent]
        buf_insts[nid].findITerm(in_pin).connect(pnet)

    # Step 3: Reconnect every FF CLK/CLKN sink to its balanced leaf clock buffer!
    reconn = 0
    for si, bid in enumerate(sink_buf):
        iname, pname = sinks_meta[si]
        inst = block.findInst(iname)
        if inst is None:
            continue
        it = inst.findITerm(pname)
        if it is None:
            continue
        it.disconnect()
        it.connect(buf_nets[bid])
        reconn += 1

    if design is not None:
        t_leg0 = time.time()
        design.evalTclString(f"set_placement_padding -global -left {args.pad} -right {args.pad}")
        design.evalTclString(f"detailed_placement -max_displacement {args.max_disp}")
        t_leg = time.time() - t_leg0
        design.writeDb(args.odb_out)
        print(
            f"[IronGPU-CTS Apply+DPL] Inserted {n_nodes} DME clock buffers (depth={depth + 1}), "
            f"reconnected {reconn}/{n_sinks} FF CLK pins + DPL ({t_leg:.2f}s) in {time.time() - t0:.2f}s -> {args.odb_out}"
        )
    else:
        odb.write_db(db, args.odb_out)
        print(
            f"[IronGPU-CTS Apply] Inserted {n_nodes} DME clock buffers (depth={depth + 1}), "
            f"reconnected {reconn}/{n_sinks} FF CLK pins in {time.time() - t0:.2f}s -> {args.odb_out}"
        )


    if args.extract_buffer:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from extract_buffer_odb import extract_buffer_from_db
        extract_buffer_from_db(
            db, args.extract_buffer,
            max_fanout=args.max_fanout, max_wire_um=args.max_wire_um,
        )


if __name__ == "__main__":
    main()
