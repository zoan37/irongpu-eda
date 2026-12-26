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


def extract_buffer_from_db(
    db,
    out_igbf,
    max_fanout=8,
    max_wire_um=750.0,
    buffer_pad_sinks=False,
    dont_touch_rx=r".*(u_ro_inv|u_puf.*u_inv|u_puf.*\.n\[).*",
):
    t0 = time.time()
    tech = db.getTech()
    dbu = float(tech.getDbUnitsPerMicron())
    block = db.getChip().getBlock()
    dt_re = None

    core = block.getCoreArea()
    cx0, cy0, cx1, cy1 = core.xMin() / dbu, core.yMin() / dbu, core.xMax() / dbu, core.yMax() / dbu

    # Single-pass O(N) instance pre-scan: macro blockages, clock net BFS, coords & skip flags
    blockages = []
    clk_nets = set()
    clk_drv_in = {}
    inst_xy = {}      # inst_id -> (cx_um, cy_um)
    inst_skip = set() # inst_id that cannot be buffered (macros, dont-touch)
    inst_io = set()   # inst_id of fd_io__ pad cells
    inv_dbu = 0.5 / dbu
    # Strip redundant leading/trailing .* so regex engine doesn't O(L^2) backtrack on every non-match
    raw_rx = dont_touch_rx
    if raw_rx:
        trimmed = raw_rx
        if trimmed.startswith(".*"):
            trimmed = trimmed[2:]
        if trimmed.endswith(".*"):
            trimmed = trimmed[:-2]
        dt_re = re.compile(trimmed) if trimmed else None

    for inst in block.getInsts():
        iid = inst.getId()
        m = inst.getMaster()
        mname = m.getName()
        mtype = m.getType()
        bb = inst.getBBox()
        cx = (bb.xMin() + bb.xMax()) * inv_dbu
        cy = (bb.yMin() + bb.yMax()) * inv_dbu
        inst_xy[iid] = (cx, cy)

        is_macro = (mtype == "BLOCK" or "ironse03_" in mname or "ironse04_" in mname or "ws_ip__" in mname)
        if is_macro:
            inst_skip.add(iid)
            bx0, by0, bx1, by1 = bb.xMin() / dbu, bb.yMin() / dbu, bb.xMax() / dbu, bb.yMax() / dbu
            if bx1 > cx0 and bx0 < cx1 and by1 > cy0 and by0 < cy1:
                blockages.append((bx0 - 4.0, by0 - 4.0, bx1 + 4.0, by1 + 4.0))
        elif "fd_io__" in mname:
            inst_io.add(iid)

        iname = inst.getName()
        if dt_re and dt_re.search(iname):
            inst_skip.add(iid)

        if any(p in mname for p in FF_PREFIXES):
            for it in inst.getITerms():
                if it.getMTerm().getName() in ("CLK", "CLKN") and it.getNet():
                    clk_nets.add(it.getNet().getName())
        elif "clkbuf" in mname or "clkinv" in mname or "clk" in iname.lower():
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
    max_fo = max_fanout
    max_wire = max_wire_um
    buf_pads = buffer_pad_sinks

    for net in block.getNets():
        if net.isSpecial():
            continue
        st = net.getSigType()
        if st in ("POWER", "GROUND", "CLOCK"):
            continue
        # Skip nets with top-level BTerms (pad-connected nets)
        if len(net.getBTerms()) > 0:
            continue
        nname = net.getName()
        if nname in clk_nets:
            continue

        drv_id = -1
        n_drv = 0
        sinks = []
        has_pad_sink = False
        skip_net = False
        for it in net.getITerms():
            inst = it.getInst()
            iid = inst.getId()
            if iid in inst_skip:
                skip_net = True
                break
            io = it.getMTerm().getIoType()
            if iid in inst_io:
                if buf_pads and io == "INPUT":
                    sinks.append((iid, inst, it))
                    has_pad_sink = True
                    continue
                skip_net = True
                break
            if io == "OUTPUT":
                n_drv += 1
                drv_id = iid
            elif io == "INPUT":
                sinks.append((iid, inst, it))
            else:
                skip_net = True
                break

        if skip_net or n_drv != 1 or not sinks:
            continue
        n_total_sig += 1

        dx, dy = inst_xy[drv_id]
        max_dist = 0.0
        for sid, _, _ in sinks:
            sx, sy = inst_xy[sid]
            d = abs(sx - dx) + abs(sy - dy)
            if d > max_dist:
                max_dist = d

        is_hf = len(sinks) > max_fo
        is_lw = (max_dist > max_wire) or (has_pad_sink and max_dist > 150.0)
        if not (is_hf or is_lw):
            continue
        if dt_re and dt_re.search(nname):
            continue

        if is_hf:
            n_high_fo += 1
        if is_lw:
            n_long_wire += 1

        net_names.append(nname)
        drv_x.append(dx)
        drv_y.append(dy)
        for sid, s_inst, s_it in sinks:
            sx, sy = inst_xy[sid]
            sink_x.append(sx)
            sink_y.append(sy)
            sink_meta.append([s_inst.getName(), s_it.getMTerm().getName()])
        sink_off.append(len(sink_x))

    n_nets = len(net_names)
    n_sinks = len(sink_x)
    n_blk = len(blockages)

    with open(out_igbf, "wb") as f:
        f.write(b"IGBF0001")
        f.write(struct.pack("<4I", n_nets, n_sinks, n_blk, max_fanout))
        f.write(struct.pack("<5f", cx0, cy0, cx1, cy1, max_wire_um))
        for b in blockages:
            f.write(struct.pack("<4f", *b))
        if n_nets:
            f.write(struct.pack(f"<{n_nets}f", *drv_x))
            f.write(struct.pack(f"<{n_nets}f", *drv_y))
        f.write(struct.pack(f"<{n_nets + 1}I", *sink_off))
        if n_sinks:
            f.write(struct.pack(f"<{n_sinks}f", *sink_x))
            f.write(struct.pack(f"<{n_sinks}f", *sink_y))

    with open(out_igbf + ".json", "w") as jf:
        json.dump({
            "dbu": dbu,
            "net_names": net_names,
            "sink_off": sink_off,
            "sinks": sink_meta,
        }, jf)

    print(
        f"[IronGPU-Buffer Extract] Done in {time.time() - t0:.2f}s -> {out_igbf}\n"
        f"  Candidate nets: {n_nets}/{n_total_sig} (high-fanout={n_high_fo}, long-wire={n_long_wire}, total sinks={n_sinks}, blockages={n_blk})"
    )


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

    db = odb.dbDatabase.create()
    odb.read_db(db, args.odb_in)
    extract_buffer_from_db(
        db,
        args.out_igbf,
        max_fanout=args.max_fanout,
        max_wire_um=args.max_wire_um,
        buffer_pad_sinks=args.buffer_pad_sinks,
        dont_touch_rx=args.dont_touch_rx,
    )


if __name__ == "__main__":
    main()
