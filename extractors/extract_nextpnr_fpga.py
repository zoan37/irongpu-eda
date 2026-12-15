#!/usr/bin/env python3
"""IronGPU-FPGA Bridge for nextpnr-himbaechel (Gowin GW2AR-18C / Tang Nano 20K).

Runs inside `nextpnr-himbaechel --pre-route extract_nextpnr_fpga.py` (or `--run`):
  1. Exports/caches the exact GW2AR-18C CSR Routing Resource Graph
     (525,771 wires, 8,116,982 directed PIPs) into `/tmp/gw2a18c_rrg.igrrg` (once!).
  2. Exports all unrouted signal nets + already-bound fixed wires (clocks/VCC/GND)
     into `/tmp/fpga_nets.igfnet`.
  3. Invokes `irongpu_fpga_route` on the AMD R9700 / NVIDIA GPU to route all nets
     with parallel PathFinder congestion negotiation directly on the exact Gowin PIP graph!
  4. Binds every GPU-routed PIP back into `nextpnr-himbaechel` via `ctx.bindPip(...)`
     so `nextpnr` verifies 0 shorts / 100% legal Gowin bitstream generation!
"""
import os
import pickle
import re
import struct
import subprocess
import time

RRG_CACHE   = os.environ.get("IRONGPU_FPGA_RRG", "/tmp/gw2a18c_rrg.igrrg")
NAMES_CACHE = os.environ.get("IRONGPU_FPGA_NAMES", "/tmp/gw2a18c_names.pkl")
NETS_PATH   = os.environ.get("IRONGPU_FPGA_NETS", "/tmp/fpga_nets.igfnet")
PIPS_PATH   = os.environ.get("IRONGPU_FPGA_PIPS", "/tmp/fpga_routed.igfpip")
GPU_BIN     = os.environ.get("IRONGPU_FPGA_BIN", "/home/zoan/irongpu-eda/build/irongpu_fpga_route")
GPU_ID      = os.environ.get("IRONGPU_FPGA_GPU", "0")
DO_BIND     = os.environ.get("IRONGPU_FPGA_BIND", "1") == "1"

XY_RE = re.compile(r"^X(\d+)Y(\d+)/")


def parse_wire_xy(wname: str):
    m = XY_RE.match(wname)
    if m:
        return int(m.group(1)), int(m.group(2))
    return 0, 0


def build_or_load_rrg(ctx):
    if os.path.exists(RRG_CACHE) and os.path.exists(NAMES_CACHE):
        t0 = time.perf_counter()
        with open(NAMES_CACHE, "rb") as f:
            wire_to_id, pip_names = pickle.load(f)
        print(f"[IronGPU-FPGA] Loaded cached GW2AR-18C RRG ({len(wire_to_id):,} wires, {len(pip_names):,} PIPs) in {time.perf_counter()-t0:.2f}s")
        return wire_to_id, pip_names

    t0 = time.perf_counter()
    print("[IronGPU-FPGA] Building GW2AR-18C CSR Routing Resource Graph cache (one-time)...")
    wires = list(ctx.getWires())
    n_wires = len(wires)
    wire_to_id = {w: i for i, w in enumerate(wires)}

    wx = bytearray(n_wires * 2)
    wy = bytearray(n_wires * 2)
    for i, w in enumerate(wires):
        x, y = parse_wire_xy(w)
        struct.pack_into("<h", wx, i * 2, x)
        struct.pack_into("<h", wy, i * 2, y)

    # Build CSR downhill adjacency directly from ctx.getPipsDownhill(w)
    row_off = bytearray((n_wires + 1) * 4)
    dst_list = []
    pip_names = []
    edge_idx = 0
    for i, w in enumerate(wires):
        struct.pack_into("<I", row_off, i * 4, edge_idx)
        for p in ctx.getPipsDownhill(w):
            if not ctx.checkPipAvail(p):
                continue
            dw = ctx.getPipDstWire(p)
            did = wire_to_id.get(dw, -1)
            if did >= 0:
                dst_list.append(did)
                pip_names.append(p)
                edge_idx += 1
    struct.pack_into("<I", row_off, n_wires * 4, edge_idx)
    n_pips = edge_idx

    with open(RRG_CACHE, "wb") as f:
        f.write(b"IGRRG001")
        f.write(struct.pack("<II", n_wires, n_pips))
        f.write(wx)
        f.write(wy)
        f.write(row_off)
        f.write(struct.pack(f"<{n_pips}I", *dst_list))

    with open(NAMES_CACHE, "wb") as f:
        pickle.dump((wire_to_id, pip_names), f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[IronGPU-FPGA] Cached GW2AR-18C RRG: {n_wires:,} wires, {n_pips:,} PIPs in {time.perf_counter()-t0:.2f}s -> {RRG_CACHE}")
    return wire_to_id, pip_names


def export_nets_and_route(ctx):
    t_all = time.perf_counter()
    wire_to_id, pip_names = build_or_load_rrg(ctx)
    n_wires = len(wire_to_id)

    # 1. Identify all wires already bound by pack/place/globals AND reserve Gowin GLOBAL_CLK + LW_TAP spine!
    blocked = bytearray(n_wires)
    n_clk_reserved = 0
    for w, wid in wire_to_id.items():
        wt = str(ctx.getWireType(w))
        if (not ctx.checkWireAvail(w)) or ("CLK" in wt) or ("TAP" in wt) or ("CLK" in w) or ("SPINE" in w):
            blocked[wid] = 1
            if ("CLK" in wt) or ("TAP" in wt):
                n_clk_reserved += 1
    print(f"[IronGPU-FPGA] Reserved {n_clk_reserved:,} Gowin GLOBAL_CLK + LW_TAP spine wires")

    # 2. Collect unrouted signal nets (skipping already-routed globals/VCC/GND/constant nets)
    net_names = []
    net_srcs = []
    net_sink_off = []
    net_sinks = []
    skipped_already = 0
    skipped_trivial = 0

    for nname, net in ctx.nets:
        if net.driver.cell is None or len(net.users) == 0:
            skipped_trivial += 1
            continue
        drv_bel = net.driver.cell.bel
        if not drv_bel:
            skipped_trivial += 1
            continue
        src_w = ctx.getBelPinWire(drv_bel, net.driver.port)
        if not src_w or src_w not in wire_to_id:
            skipped_trivial += 1
            continue
        if "CLK" in str(ctx.getWireType(src_w)):
            skipped_already += 1
            continue
        src_id = wire_to_id[src_w]

        # Collect only unrouted sinks (skip any net feeding a GLOBAL_CLK / BUFG clock pin!)
        sinks = []
        seen = {src_id}
        is_clk_net = False
        for u in net.users:
            if u.cell is None or not u.cell.bel:
                continue
            uw = ctx.getBelPinWire(u.cell.bel, u.port)
            if not uw or uw not in wire_to_id:
                continue
            if "CLK" in str(ctx.getWireType(uw)):
                is_clk_net = True
                break
            if uw in net.wires:
                continue
            uid = wire_to_id[uw]
            if uid not in seen:
                seen.add(uid)
                sinks.append(uid)

        if is_clk_net or not sinks or len(sinks) > 256:
            skipped_already += 1
            continue

        # Allow this net to touch its own source & sink BEL-pin wires
        blocked[src_id] = 0
        for uid in sinks:
            blocked[uid] = 0

        net_names.append(nname)
        net_srcs.append(src_id)
        net_sink_off.append(len(net_sinks))
        net_sinks.extend(sinks)

    net_sink_off.append(len(net_sinks))
    n_nets = len(net_names)
    n_sinks = len(net_sinks)

    with open(NETS_PATH, "wb") as f:
        f.write(b"IGFNET01")
        f.write(struct.pack("<III", n_wires, n_nets, n_sinks))
        f.write(blocked)
        if n_nets:
            f.write(struct.pack(f"<{n_nets}I", *net_srcs))
            f.write(struct.pack(f"<{n_nets + 1}I", *net_sink_off))
        if n_sinks:
            f.write(struct.pack(f"<{n_sinks}I", *net_sinks))

    print(f"[IronGPU-FPGA] Exported {n_nets:,} signal nets ({n_sinks:,} sinks; {skipped_already:,} pre-routed) -> {NETS_PATH}")

    # 3. Run native GPU Parallel PathFinder FPGA PIP Router!
    if os.path.exists(GPU_BIN):
        t_gpu = time.perf_counter()
        env = os.environ.copy()
        env.setdefault("HIP_VISIBLE_DEVICES", "1")
        cmd = [GPU_BIN, RRG_CACHE, NETS_PATH, PIPS_PATH, GPU_ID]
        res = subprocess.run(cmd, env=env, check=True)
        print(f"[IronGPU-FPGA] GPU Router finished in {time.perf_counter()-t_gpu:.2f}s (rc={res.returncode})")

        if DO_BIND and os.path.exists(PIPS_PATH):
            t_b = time.perf_counter()
            with open(PIPS_PATH, "rb") as f:
                magic = f.read(8)
                assert magic == b"IGFPIP01", f"bad magic {magic}"
                rn_nets, rn_edges = struct.unpack("<II", f.read(8))
                edge_off = struct.unpack(f"<{rn_nets + 1}I", f.read((rn_nets + 1) * 4))
                pip_ids = struct.unpack(f"<{rn_edges}I", f.read(rn_edges * 4))

            bound_nets = 0
            bound_pips = 0
            conflicts = 0
            for ni in range(rn_nets):
                nname = net_names[ni]
                net = ctx.nets[nname]
                p0, p1 = edge_off[ni], edge_off[ni + 1]
                if p0 == p1:
                    continue
                # Ensure source wire is bound to net
                src_w = ctx.getBelPinWire(net.driver.cell.bel, net.driver.port)
                if src_w not in net.wires and ctx.checkWireAvail(src_w):
                    ctx.bindWire(src_w, net, STRENGTH_STRONG)
                # Build adjacency from src_wire -> dst_wire so we bind PIPs strictly top-down (valid rooted tree!)
                adj = {}
                for k in range(p0, p1):
                    pname = pip_names[pip_ids[k]]
                    sw = ctx.getPipSrcWire(pname)
                    adj.setdefault(sw, []).append(pname)
                ok_net = True
                added = []
                q = [src_w]
                qi = 0
                while qi < len(q):
                    cw = q[qi]
                    qi += 1
                    for pname in adj.get(cw, ()):
                        dw = ctx.getPipDstWire(pname)
                        if dw in net.wires:
                            q.append(dw)
                            continue
                        if ctx.checkPipAvail(pname) and ctx.checkWireAvail(dw):
                            ctx.bindPip(pname, net, STRENGTH_STRONG)
                            added.append(pname)
                            bound_pips += 1
                            q.append(dw)
                        else:
                            ok_net = False
                            conflicts += 1
                            break
                    if not ok_net:
                        break
                # Verify all sinks of this net are actually reached in net.wires!
                if ok_net:
                    for u in net.users:
                        if u.cell is not None and u.cell.bel:
                            uw = ctx.getBelPinWire(u.cell.bel, u.port)
                            if uw and uw not in net.wires:
                                ok_net = False
                                break
                if ok_net:
                    bound_nets += 1
                else:
                    # Cleanly unbind partial net so fallback router finishes cleanly!
                    for pname in reversed(added):
                        ctx.unbindPip(pname)

            print(f"[IronGPU-FPGA] Bound {bound_nets:,}/{rn_nets:,} nets ({bound_pips:,} PIPs, {conflicts} conflicts) into nextpnr in {time.perf_counter()-t_b:.2f}s | Total={time.perf_counter()-t_all:.2f}s")


# Entry point when invoked via `nextpnr-himbaechel --pre-route extract_nextpnr_fpga.py`
if "ctx" in globals():
    export_nets_and_route(ctx)
