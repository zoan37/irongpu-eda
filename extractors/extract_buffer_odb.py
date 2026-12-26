#!/usr/bin/env python3
"""
IronGPU-Buffer: OpenROAD ODB High-Fanout & Long-Wire Net Extractor
==================================================================
Extracts all high-fanout (fanout > max_fanout) and long-wire (dist > max_wire_um)
standard-cell signal nets, exact pin (x, y) coordinates, core bounds, and fixed
macro blockages from an OpenROAD `.odb` into `IGBF0001` binary format for
`build/irongpu_buffer` (native AMD ROCm/HIP & NVIDIA CUDA Steiner buffer engine).

Usage:
    openroad -python -exit extractors/extract_buffer_odb.py \
        <in.odb> <out.igbf> [--max-fanout 8] [--max-wire-um 350.0] \
        [--dont-touch-rx '<regex>']
"""

import argparse
import json
import re
import struct
import time
import odb


FF_PREFIXES = ("dffq", "dffnq", "dffrnq", "dffsnq", "dffrsnq", "__df", "__sdf")


def inst_center_um(inst, dbu):
    bb = inst.getBBox()
    return 0.5 * (bb.xMin() + bb.xMax()) / dbu, 0.5 * (bb.yMin() + bb.yMax()) / dbu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("odb_in")
    ap.add_argument("out_igbf")
    ap.add_argument("--max-fanout", type=int, default=8)
    ap.add_argument("--max-wire-um", type=float, default=750.0)
    ap.add_argument("--buffer-pad-sinks", action="store_true",
                    help="Also buffer stdcell-driven nets feeding fd_io__ pad input pins (fixes pad max_slew!)")
    ap.add_argument("--dont-touch-rx", default=r".*(u_ro_inv|u_puf.*u_inv|u_puf.*\.n\[).*")
    args = ap.parse_args()

    t0 = time.time()
    db = odb.dbDatabase.create()
    odb.read_db(db, args.odb_in)
    tech = db.getTech()
    dbu = float(tech.getDbUnitsPerMicron())
    block = db.getChip().getBlock()
    dt_re = re.compile(args.dont_touch_rx) if args.dont_touch_rx else None

    core = block.getCoreArea()
    cx0, cy0, cx1, cy1 = core.xMin() / dbu, core.yMin() / dbu, core.xMax() / dbu, core.yMax() / dbu

    # Fixed macro blockages inside core so GPU buffers never overlap custom macros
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

    # Identify clock nets (O(N) BFS — avoids repeated O(D*N) scans over 200k+ cells!)
    clk_nets = set()
    clk_drv_in = {}
    for inst in block.getInsts():
        mname = inst.getMaster().getName()
        if any(p in mname for p in FF_PREFIXES):
            for it in inst.getITerms():
                if it.getMTerm().getName() in ("CLK", "CLKN") and it.getNet():
                    clk_nets.add(it.getNet().getName())
        elif "clkbuf" in mname or "clkinv" in mname or "clk" in inst.getName().lower():
            outs, ins = [], []
            for it in inst.getITerms():
                net = it.getNet()
                if not net:
                    continue
                io = it.getMTerm().getIoType()
                if io == "OUTPUT":
                    outs.append(net.getName())
                elif io == "INPUT":
                    ins.append(net.getName())
            for o in outs:
                clk_drv_in[o] = ins
    q = list(clk_nets)
    while q:
        cn = q.pop()
        for inp in clk_drv_in.get(cn, ()):
            if inp not in clk_nets:
                clk_nets.add(inp)
                q.append(inp)

    cand_nets = []
    net_names = []
    drv_x = []
    drv_y = []
    sink_off = [0]
    sink_x = []
    sink_y = []
    sink_meta = []  # flat list of [inst_name, pin_name] per sink

    n_total_sig = 0
    n_high_fo = 0
    n_long_wire = 0

    for net in block.getNets():
        if net.isSpecial():
            continue
        st = net.getSigType()
        if st in ("POWER", "GROUND", "CLOCK"):
            continue
        nname = net.getName()
        if nname in clk_nets:
            continue
        if dt_re and dt_re.search(nname):
            continue
        # Skip nets with top-level BTerms (pad-connected nets)
        if len(net.getBTerms()) > 0:
            continue

        drivers = []
        sinks = []
        has_pad_sink = False
        skip_net = False
        for it in net.getITerms():
            inst = it.getInst()
            iname = inst.getName()
            mname = inst.getMaster().getName()
            if dt_re and dt_re.search(iname):
                skip_net = True
                break
            if "ironse03_" in mname or "ironse04_" in mname or "ws_ip__" in mname:
                skip_net = True
                break
            io = it.getMTerm().getIoType()
            if "fd_io__" in mname:
                if args.buffer_pad_sinks and io == "INPUT":
                    sinks.append((inst, it))
                    has_pad_sink = True
                    continue
                skip_net = True
                break
            if io == "OUTPUT":
                drivers.append((inst, it))
            elif io == "INPUT":
                sinks.append((inst, it))
            else:
                skip_net = True
                break

        if skip_net or len(drivers) != 1 or len(sinks) == 0:
            continue
        n_total_sig += 1

        d_inst, _ = drivers[0]
        dx, dy = inst_center_um(d_inst, dbu)

        s_coords = []
        max_dist = 0.0
        for s_inst, s_it in sinks:
            sx, sy = inst_center_um(s_inst, dbu)
            s_coords.append((sx, sy, s_inst.getName(), s_it.getMTerm().getName()))
            d = abs(sx - dx) + abs(sy - dy)
            if d > max_dist:
                max_dist = d

        is_hf = len(sinks) > args.max_fanout
        is_lw = (max_dist > args.max_wire_um) or (has_pad_sink and max_dist > 150.0)
        if not (is_hf or is_lw):
            continue

        if is_hf:
            n_high_fo += 1
        if is_lw:
            n_long_wire += 1

        net_names.append(nname)
        drv_x.append(dx)
        drv_y.append(dy)
        for sx, sy, siname, spname in s_coords:
            sink_x.append(sx)
            sink_y.append(sy)
            sink_meta.append([siname, spname])
        sink_off.append(len(sink_x))

    n_nets = len(net_names)
    n_sinks = len(sink_x)
    n_blk = len(blockages)

    with open(args.out_igbf, "wb") as f:
        f.write(b"IGBF0001")
        f.write(struct.pack("<4I", n_nets, n_sinks, n_blk, args.max_fanout))
        f.write(struct.pack("<5f", cx0, cy0, cx1, cy1, args.max_wire_um))
        for b in blockages:
            f.write(struct.pack("<4f", *b))
        if n_nets:
            f.write(struct.pack(f"<{n_nets}f", *drv_x))
            f.write(struct.pack(f"<{n_nets}f", *drv_y))
        f.write(struct.pack(f"<{n_nets + 1}I", *sink_off))
        if n_sinks:
            f.write(struct.pack(f"<{n_sinks}f", *sink_x))
            f.write(struct.pack(f"<{n_sinks}f", *sink_y))

    with open(args.out_igbf + ".json", "w") as jf:
        json.dump({
            "dbu": dbu,
            "net_names": net_names,
            "sink_off": sink_off,
            "sinks": sink_meta,
        }, jf)

    print(
        f"[IronGPU-Buffer Extract] Done in {time.time() - t0:.2f}s -> {args.out_igbf}\n"
        f"  Candidate nets: {n_nets}/{n_total_sig} (high-fanout={n_high_fo}, long-wire={n_long_wire}, total sinks={n_sinks}, blockages={n_blk})"
    )


if __name__ == "__main__":
    main()
