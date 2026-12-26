#!/usr/bin/env python3
"""
IronGPU-CTS: OpenROAD ODB Clock-Sink Extractor (.odb -> design.igcts)
=====================================================================
Extracts the clock root driver `(rx, ry)`, all FF `CLK`/`CLKN` sink pins
`(sx, sy, inst_name, pin_name)`, core area bounds, and fixed macro blockages
from any placed OpenROAD `.odb` (e.g., post-GPL / post-DPL, BEFORE CTS!) into
`IGCT0001` binary format for `build/irongpu_cts` (native AMD ROCm/HIP & NVIDIA
CUDA zero-skew DME clock-tree synthesis engine).

Usage:
    openroad -python -exit extractors/extract_cts_odb.py \
        <in.odb> <out.igcts> [--clk-net clk_PAD2CORE] [--max-leaf-sinks 16]
"""

import argparse
import json
import struct
import time
import odb

FF_PREFIXES = ("dffq", "dffnq", "dffrnq", "dffsnq", "dffrsnq", "__df", "__sdf")


def inst_center_um(inst, dbu):
    bb = inst.getBBox()
    return 0.5 * (bb.xMin() + bb.xMax()) / dbu, 0.5 * (bb.yMin() + bb.yMax()) / dbu


def extract_cts_from_db(db, out_igcts, clk_net=None, max_leaf_sinks=16):
    t0 = time.time()
    tech = db.getTech()
    dbu = float(tech.getDbUnitsPerMicron())
    block = db.getChip().getBlock()

    core = block.getCoreArea()
    cx0, cy0, cx1, cy1 = core.xMin() / dbu, core.yMin() / dbu, core.xMax() / dbu, core.yMax() / dbu

    # Fixed macro blockages inside core
    blockages = []
    for inst in block.getInsts():
        m = inst.getMaster()
        mtype = m.getType()
        mname = m.getName()
        if mtype == "BLOCK" or "ironse03_" in mname or "ironse04_" in mname or "ws_ip__" in mname:
            bb = inst.getBBox()
            bx0, by0, bx1, by1 = bb.xMin() / dbu, bb.yMin() / dbu, bb.xMax() / dbu, bb.yMax() / dbu
            if bx1 > cx0 and bx0 < cx1 and by1 > cy0 and by0 < cy1:
                blockages.append((bx0 - 4.0, by0 - 4.0, bx1 + 4.0, by1 + 4.0))

    # Find dominant clock net feeding FFs if --clk-net not specified
    clk_counts = {}
    for inst in block.getInsts():
        mname = inst.getMaster().getName()
        if any(p in mname for p in FF_PREFIXES):
            for it in inst.getITerms():
                if it.getMTerm().getName() in ("CLK", "CLKN") and it.getNet():
                    nn = it.getNet().getName()
                    clk_counts[nn] = clk_counts.get(nn, 0) + 1

    if not clk_counts:
        raise RuntimeError("No flip-flop clock nets found in ODB!")

    clk_net_name = clk_net or max(clk_counts.items(), key=lambda kv: kv[1])[0]
    clk_net_obj = block.findNet(clk_net_name)
    if clk_net_obj is None:
        raise RuntimeError(f"Clock net {clk_net_name} not found!")

    # Locate clock root driver
    rx, ry = 0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1)
    root_drv_name = ""
    sinks_x, sinks_y, sinks_meta = [], [], []
    for it in clk_net_obj.getITerms():
        inst = it.getInst()
        io = it.getMTerm().getIoType()
        pn = it.getMTerm().getName()
        if io == "OUTPUT":
            rx, ry = inst_center_um(inst, dbu)
            root_drv_name = f"{inst.getName()}/{pn}"
        elif io == "INPUT":
            sx, sy = inst_center_um(inst, dbu)
            sinks_x.append(sx)
            sinks_y.append(sy)
            sinks_meta.append([inst.getName(), pn])

    n_sinks = len(sinks_x)
    n_blk = len(blockages)

    with open(out_igcts, "wb") as f:
        f.write(b"IGCT0001")
        f.write(struct.pack("<3I", n_sinks, n_blk, max_leaf_sinks))
        f.write(struct.pack("<6f", rx, ry, cx0, cy0, cx1, cy1))
        for b in blockages:
            f.write(struct.pack("<4f", *b))
        if n_sinks:
            f.write(struct.pack(f"<{n_sinks}f", *sinks_x))
            f.write(struct.pack(f"<{n_sinks}f", *sinks_y))

    with open(out_igcts + ".json", "w") as jf:
        json.dump({
            "dbu": dbu,
            "clk_net": clk_net_name,
            "root_driver": root_drv_name,
            "sinks": sinks_meta,
        }, jf)

    print(
        f"[IronGPU-CTS Extract] Done in {time.time() - t0:.2f}s -> {out_igcts}\n"
        f"  Clock net: {clk_net_name} (driver={root_drv_name} @ ({rx:.1f}, {ry:.1f}) um)\n"
        f"  FF clock sinks: {n_sinks} | Core: ({cx0:.0f},{cy0:.0f})..({cx1:.0f},{cy1:.0f}) um | Blockages: {n_blk}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("odb_in")
    ap.add_argument("out_igcts")
    ap.add_argument("--clk-net", default=None, help="Clock root net name (auto-detected if omitted)")
    ap.add_argument("--max-leaf-sinks", type=int, default=16)
    args = ap.parse_args()

    db = odb.dbDatabase.create()
    odb.read_db(db, args.odb_in)
    extract_cts_from_db(db, args.out_igcts, clk_net=args.clk_net, max_leaf_sinks=args.max_leaf_sinks)


if __name__ == "__main__":
    main()
