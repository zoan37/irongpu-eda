#!/usr/bin/env python3
"""
IronGPU-Buffer: Apply GPU Steiner Buffer Trees & Repeaters directly into OpenROAD ODB
=====================================================================================
Reads `plan.igbo` emitted by `build/irongpu_buffer` and inserts all physical
`gf180mcu_fd_sc_mcu7t5v0__buf_{4,8,12}` cells + sub-nets directly into an
OpenROAD `.odb` at their exact GPU-computed Steiner coordinates!

Usage:
    openroad -python -exit extractors/apply_buffer_to_odb.py \
        <in.odb> <design.igbf.json> <plan.igbo> <out_buffered.odb>
"""

import argparse
import json
import os
import struct
import sys
import time
import odb

BUF_MASTERS_GF180 = [
    "gf180mcu_fd_sc_mcu7t5v0__buf_4",
    "gf180mcu_fd_sc_mcu7t5v0__buf_8",
    "gf180mcu_fd_sc_mcu7t5v0__buf_12",
]
BUF_MASTERS_SKY130 = [
    "sky130_fd_sc_hd__buf_4",
    "sky130_fd_sc_hd__buf_8",
    "sky130_fd_sc_hd__buf_12",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("odb_in")
    ap.add_argument("meta_json")
    ap.add_argument("plan_igbo")
    ap.add_argument("odb_out")
    ap.add_argument("--legalize", action="store_true", help="Run OpenROAD detailed_placement in-memory before writing ODB")
    ap.add_argument("--pad", type=int, default=1)
    ap.add_argument("--max-disp", type=int, default=500)
    ap.add_argument("--extract-grt", default=None, help="Also extract IGGR 3D global routing input in-memory before exit")
    args = ap.parse_args()

    t0 = time.time()
    meta = json.load(open(args.meta_json))
    dbu = float(meta["dbu"])
    net_names = meta["net_names"]
    sink_off = meta["sink_off"]
    sinks_meta = meta["sinks"]

    with open(args.plan_igbo, "rb") as f:
        magic = f.read(8)
        assert magic == b"IGBO0001", f"Bad IGBO magic: {magic}"
        n_nets, n_sinks, n_bufs = struct.unpack("<3I", f.read(12))
        bufs = [struct.unpack("<IiffI", f.read(20)) for _ in range(n_bufs)]
        sparent = list(struct.unpack(f"<{n_sinks}i", f.read(4 * n_sinks))) if n_sinks else []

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
            if nm in BUF_MASTERS_GF180 or nm in BUF_MASTERS_SKY130:
                masters[nm] = m
    is_sky130 = all(nm in masters for nm in BUF_MASTERS_SKY130)
    BUF_MASTERS = BUF_MASTERS_SKY130 if is_sky130 else BUF_MASTERS_GF180
    in_pin, out_pin = ("A", "X") if is_sky130 else ("I", "Z")
    buf_m = [masters[nm] for nm in BUF_MASTERS]

    # Step 1: Create all new buffer dbInsts and their output dbNets!
    buf_insts = [None] * n_bufs
    buf_out_nets = [None] * n_bufs
    for bid, (ni, parent_b, bx, by, dcls) in enumerate(bufs):
        m = buf_m[min(2, dcls)]
        inst = odb.dbInst_create(block, m, f"igbuf_{ni}_{bid}")
        inst.setOrient("R0")
        inst.setLocation(int(round(bx * dbu)), int(round(by * dbu)))
        inst.setPlacementStatus("PLACED")
        out_net = odb.dbNet_create(block, f"igbuf_net_{ni}_{bid}")
        inst.findITerm(out_pin).connect(out_net)
        buf_insts[bid] = inst
        buf_out_nets[bid] = out_net

    # Step 2: Wire each buffer's input pin to its parent (either original net or parent buffer's out_net)
    orig_nets = [block.findNet(nm) for nm in net_names]
    for bid, (ni, parent_b, bx, by, dcls) in enumerate(bufs):
        pnet = orig_nets[ni] if parent_b < 0 else buf_out_nets[parent_b]
        buf_insts[bid].findITerm(in_pin).connect(pnet)

    # Step 3: Reconnect every reassigned sink pin to its leaf buffer's output net!
    reconnected = 0
    for sidx, pbuf in enumerate(sparent):
        if pbuf < 0:
            continue
        iname, pname = sinks_meta[sidx]
        inst = block.findInst(iname)
        if inst is None:
            continue
        it = inst.findITerm(pname)
        if it is None:
            continue
        it.disconnect()
        it.connect(buf_out_nets[pbuf])
        reconnected += 1

    if design is not None:
        t_leg0 = time.time()
        design.evalTclString(f"set_placement_padding -global -left {args.pad} -right {args.pad}")
        design.evalTclString(f"detailed_placement -max_displacement {args.max_disp}")
        t_leg = time.time() - t_leg0
        design.writeDb(args.odb_out)
        print(
            f"[IronGPU-Buffer Apply+DPL] Inserted {n_bufs} physical Steiner buffers, "
            f"reconnected {reconnected}/{n_sinks} sinks + DPL ({t_leg:.2f}s) in {time.time() - t0:.2f}s -> {args.odb_out}"
        )
    else:
        odb.write_db(db, args.odb_out)
        print(
            f"[IronGPU-Buffer Apply] Inserted {n_bufs} physical Steiner buffers, "
            f"reconnected {reconnected}/{n_sinks} sinks in {time.time() - t0:.2f}s -> {args.odb_out}"
        )


    if args.extract_grt:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from extract_openroad_grt import extract_odb_to_iggr
        extract_odb_to_iggr(args.odb_out, args.extract_grt, db=db)


if __name__ == "__main__":
    main()
