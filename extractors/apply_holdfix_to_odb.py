#!/usr/bin/env python3
"""
IronGPU-HoldFix: Insert Optimal GPU Delay-Cell Chains at Violating FF D Pins
============================================================================
Reads `plan.ighf` emitted by `build/irongpu_holdfix` and splices the exact
delay-cell chain (`buf_1`, `dlya_1`, `dlyb_1`, `dlyc_1`, `dlyd_1`) exclusively
onto each violating FF's `D` pin (leaving sibling fanouts untouched!) right
next to the target FF's physical `(x, y)` coordinates in OpenROAD `.odb`.

Usage:
    openroad -python -exit extractors/apply_holdfix_to_odb.py \
        <in.odb> <design.igsz.json> <plan.ighf> <out_holdfixed.odb>
"""

import argparse
import json
import struct
import time
import odb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("odb_in")
    ap.add_argument("meta_json")
    ap.add_argument("plan_ighf")
    ap.add_argument("odb_out")
    args = ap.parse_args()

    t0 = time.time()
    meta = json.load(open(args.meta_json))
    dbu = float(meta["dbu"])
    nodes = meta["nodes"]
    ff_xy = meta["ff_xy"]
    dly_masters = meta["dly_masters"]

    with open(args.plan_ighf, "rb") as f:
        magic = f.read(8)
        assert magic == b"IGHF0001", f"Bad IGHF magic: {magic}"
        (n_fixes,) = struct.unpack("<I", f.read(4))
        recs = [struct.unpack("<I8Bff", f.read(20)) for _ in range(n_fixes)]

    db = odb.dbDatabase.create()
    odb.read_db(db, args.odb_in)
    block = db.getChip().getBlock()

    master_map = {}
    for lib in db.getLibs():
        for m in lib.getMasters():
            if m.getName() in dly_masters:
                master_map[m.getName()] = m
    dm = [master_map[nm] for nm in dly_masters]

    spliced_ffs = 0
    total_cells = 0
    for rec in recs:
        fi = rec[0]
        n_cells = rec[1]
        cids = rec[2 : 2 + n_cells]
        ff_name = nodes[fi]
        ff_inst = block.findInst(ff_name)
        if ff_inst is None or n_cells == 0:
            continue
        d_iterm = ff_inst.findITerm("D")
        if d_iterm is None or d_iterm.getNet() is None:
            continue
        orig_net = d_iterm.getNet()
        fx, fy = ff_xy[fi]

        d_iterm.disconnect()
        cur_net = orig_net
        for step, cid in enumerate(cids):
            sfx = 0
            iname = f"ighold_{fi}_{step}"
            nname = f"ighold_net_{fi}_{step}"
            while block.findInst(iname) is not None or block.findNet(nname) is not None:
                sfx += 1
                iname = f"ighold_{fi}_{step}_p{sfx}"
                nname = f"ighold_net_{fi}_{step}_p{sfx}"
            inst = odb.dbInst_create(block, dm[cid], iname)
            inst.setOrient("R0")
            inst.setLocation(int(round(fx * dbu)), int(round(fy * dbu)))
            inst.setPlacementStatus("PLACED")
            nxt_net = odb.dbNet_create(block, nname)
            in_pin, out_pin = ("A", "X") if "sky130_" in dm[cid].getName() else ("I", "Z")
            inst.findITerm(in_pin).connect(cur_net)
            inst.findITerm(out_pin).connect(nxt_net)
            cur_net = nxt_net
            total_cells += 1
        d_iterm.connect(cur_net)
        spliced_ffs += 1

    odb.write_db(db, args.odb_out)
    print(
        f"[IronGPU-HoldFix Apply] Spliced {total_cells} delay cells onto {spliced_ffs}/{n_fixes} FF D pins "
        f"in {time.time() - t0:.2f}s -> {args.odb_out}"
    )


if __name__ == "__main__":
    main()
