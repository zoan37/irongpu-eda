#!/usr/bin/env python3
"""
IronGPU-ODB-Resident: Single-Container Persistent In-RAM OpenROAD Worker
========================================================================
Eliminates ALL redundant `podman run` boots, intermediate 100+ MB `.odb`
disk reads/writes, and intermediate `detailed_placement` passes across the
8-stage `IronGPU-Flow` pipeline!

Protocol (newline-delimited JSON RPC over stdin/stdout):
  - Startup: loads `in_odb` ONCE into a live `openroad.Design` + `odb::dbDatabase`,
    prints `__IGW_READY__` to stdout.
  - Each line on stdin is a JSON object `{"cmd": "...", ...}`:
      * `extract_place`  : in-RAM ODB -> `design.igpl`
      * `apply_place`    : `design.igpos` -> in-RAM ODB (+ optional DPL)
      * `extract_cts`    : in-RAM ODB -> `design.igcts` + `.json`
      * `apply_cts`      : `design.igcto` -> in-RAM ODB (+ optional DPL)
      * `extract_buffer` : in-RAM ODB -> `design.igbf` + `.json`
      * `apply_buffer`   : `design.igbo` -> in-RAM ODB (+ SINGLE final DPL!)
      * `extract_grt`    : in-RAM ODB -> `design.iggr`
      * `extract_drt`    : in-RAM ODB + `--wait-guide` -> `design.igdrt` (overlaps GRT!)
      * `extract_sizer`  : in-RAM ODB + `design.spef` -> `design.igsz`
      * `import_drt`     : `design.igwires` -> in-RAM ODB -> write final `05_routed.odb`
      * `save_db`        : write current in-RAM ODB to disk
      * `quit`           : clean exit
  - Replies with `__IGW_OK__ {"dt": ...}` or `__IGW_ERR__ <message>`.
"""

import json
import os
import struct
import sys
import time
import traceback

import odb
from openroad import Design, Tech

EXT_DIR = os.path.dirname(os.path.abspath(__file__))
if EXT_DIR not in sys.path:
    sys.path.insert(0, EXT_DIR)

from extract_openroad_place import extract_place
from extract_cts_odb import extract_cts_from_db
from extract_buffer_odb import extract_buffer_from_db
from extract_openroad_grt import extract_odb_to_iggr
from extract_openroad_drt import extract_drt
from import_drt_to_odb import import_wires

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


def run_dpl(design, pad: int, max_disp: int):
    t0 = time.time()
    design.evalTclString(f"set_placement_padding -global -left {pad} -right {pad}")
    design.evalTclString(f"detailed_placement -max_displacement [list {max_disp} {max_disp}]")
    design.evalTclString("check_placement")
    return time.time() - t0


def apply_place_in_ram(design, block, pos_path: str, legalize: bool, pad: int, max_disp: int):
    t0 = time.time()
    with open(pos_path, "rb") as f:
        magic = f.read(8)
        assert magic == b"IGPOS001", f"Bad magic: {magic!r}"
        num_nodes, name_bytes = struct.unpack("<II", f.read(8))
        pos_buf = f.read(num_nodes * 12)
        name_blob = f.read(name_bytes)
    names = name_blob.rstrip(b"\0").split(b"\0")
    assert len(names) == num_nodes
    unpack_pos = struct.Struct("<iiI").unpack_from
    find_inst = block.findInst
    applied = 0
    for i in range(num_nodes):
        x, y, moved = unpack_pos(pos_buf, i * 12)
        if not moved:
            continue
        inst = find_inst(names[i].decode("utf-8"))
        if inst is None or inst.getPlacementStatus() in ("FIRM", "LOCKED", "COVER"):
            continue
        inst.setLocation(x, y)
        inst.setPlacementStatus("PLACED")
        applied += 1
    dt_app = time.time() - t0
    if legalize:
        dt_leg = run_dpl(design, pad, max_disp)
        print(f"[ODB-Worker Place] Applied {applied:,} cells ({dt_app:.2f}s) + DPL ({dt_leg:.2f}s)", flush=True)
    else:
        print(f"[ODB-Worker Place] Applied {applied:,} cells in-RAM ({dt_app:.2f}s, deferred DPL)", flush=True)


def apply_cts_in_ram(design, db, block, meta_json: str, tree_igcto: str, legalize: bool, pad: int, max_disp: int):
    t0 = time.time()
    meta = json.load(open(meta_json))
    dbu = float(meta["dbu"])
    clk_net_name = meta["clk_net"]
    sinks_meta = meta["sinks"]
    with open(tree_igcto, "rb") as f:
        magic = f.read(8)
        assert magic == b"IGCO0001", f"Bad IGCO magic: {magic}"
        n_sinks, n_nodes, depth = struct.unpack("<3I", f.read(12))
        nodes = [struct.unpack("<iffffII", f.read(28)) for _ in range(n_nodes)]
        sink_buf = list(struct.unpack(f"<{n_sinks}i", f.read(4 * n_sinks)))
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
    for nid, (parent, bx, by, sub_d, sub_c, dcls, lv) in enumerate(nodes):
        pnet = root_net if parent < 0 else buf_nets[parent]
        buf_insts[nid].findITerm(in_pin).connect(pnet)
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
    dt_app = time.time() - t0
    if legalize:
        dt_leg = run_dpl(design, pad, max_disp)
        print(f"[ODB-Worker CTS] Inserted {n_nodes:,} clkbufs, reconnected {reconn:,} sinks ({dt_app:.2f}s) + DPL ({dt_leg:.2f}s)", flush=True)
    else:
        print(f"[ODB-Worker CTS] Inserted {n_nodes:,} clkbufs, reconnected {reconn:,} sinks in-RAM ({dt_app:.2f}s)", flush=True)


def apply_buffer_in_ram(design, db, block, meta_json: str, plan_igbo: str, legalize: bool, pad: int, max_disp: int):
    t0 = time.time()
    meta = json.load(open(meta_json))
    dbu = float(meta["dbu"])
    net_names = meta["net_names"]
    sinks_meta = meta["sinks"]
    with open(plan_igbo, "rb") as f:
        magic = f.read(8)
        assert magic == b"IGBO0001", f"Bad IGBO magic: {magic}"
        n_nets, n_sinks, n_bufs = struct.unpack("<3I", f.read(12))
        bufs = [struct.unpack("<IiffI", f.read(20)) for _ in range(n_bufs)]
        sparent = list(struct.unpack(f"<{n_sinks}i", f.read(4 * n_sinks))) if n_sinks else []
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
    orig_nets = [block.findNet(nm) for nm in net_names]
    for bid, (ni, parent_b, bx, by, dcls) in enumerate(bufs):
        pnet = orig_nets[ni] if parent_b < 0 else buf_out_nets[parent_b]
        buf_insts[bid].findITerm(in_pin).connect(pnet)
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
    dt_app = time.time() - t0
    if legalize:
        dt_leg = run_dpl(design, pad, max_disp)
        print(f"[ODB-Worker Buf] Inserted {n_bufs:,} bufs, reconnected {reconnected:,} sinks ({dt_app:.2f}s) + SINGLE DPL ({dt_leg:.2f}s)", flush=True)
    else:
        print(f"[ODB-Worker Buf] Inserted {n_bufs:,} bufs, reconnected {reconnected:,} sinks in-RAM ({dt_app:.2f}s)", flush=True)


def main():
    if len(sys.argv) < 2:
        print("Usage: openroad -python -exit irongpu_odb_worker.py <in.odb>", flush=True)
        sys.exit(1)
    in_odb = sys.argv[1]
    t0 = time.time()
    tech = Tech()
    design = Design(tech)
    design.readDb(in_odb)
    block = design.getBlock()
    db = block.getDataBase()
    print(f"[ODB-Worker] Loaded {in_odb} into RAM in {time.time()-t0:.2f}s", flush=True)
    print("__IGW_READY__", flush=True)

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        t_cmd = time.time()
        try:
            req = json.loads(raw)
            cmd = req["cmd"]
            if cmd == "quit":
                print("__IGW_OK__ " + json.dumps({"dt": 0.0}), flush=True)
                break
            elif cmd == "extract_place":
                extract_place(in_odb, req["out"], db=db)
            elif cmd == "apply_place":
                apply_place_in_ram(design, block, req["pos"], req.get("legalize", False),
                                   req.get("pad", 2), req.get("max_disp", 500))
            elif cmd == "extract_cts":
                extract_cts_from_db(db, req["out"])
            elif cmd == "apply_cts":
                apply_cts_in_ram(design, db, block, req["meta"], req["tree"],
                                 req.get("legalize", False), req.get("pad", 2), req.get("max_disp", 500))
            elif cmd == "extract_buffer":
                extract_buffer_from_db(db, req["out"],
                                       max_fanout=req.get("max_fanout", 16),
                                       max_wire_um=req.get("max_wire_um", 650.0))
            elif cmd == "apply_buffer":
                apply_buffer_in_ram(design, db, block, req["meta"], req["plan"],
                                    req.get("legalize", True), req.get("pad", 2), req.get("max_disp", 500))
            elif cmd == "extract_grt":
                extract_odb_to_iggr(in_odb, req["out"], db=db)
            elif cmd == "extract_drt":
                extract_drt(in_odb, req["guide"], req["out"],
                            wait_marker=req.get("wait_marker"), db=db)
            elif cmd == "import_drt":
                import_wires(in_odb, req["wires"], req["out"], req.get("def_out"), db=db)
            elif cmd == "extract_sizer":
                from extract_sizer_odb import extract_sizer_from_db
                extract_sizer_from_db(db, req["lib_dir"], req["out"],
                                      spef_path=req.get("spef"),
                                      clk_ns=req.get("clk_ns", 40.0),
                                      max_slew=req.get("max_slew", 1.5))
            elif cmd == "save_db":
                design.writeDb(req["out"])
            else:
                raise ValueError(f"Unknown cmd: {cmd}")
            print("__IGW_OK__ " + json.dumps({"dt": round(time.time() - t_cmd, 4)}), flush=True)
        except Exception as e:
            traceback.print_exc()
            print("__IGW_ERR__ " + str(e), flush=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
