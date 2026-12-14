#!/usr/bin/env python3
"""
IronGPU-GateTVLA Netlist Compiler (GF180MCU Yosys JSON -> Levelized GPU .gnet)
==============================================================================
Compiles a synthesized GF180MCU standard-cell Yosys JSON netlist (e.g.
ironse03_sha256_masked, 26,676 mapped cells) into a compact, levelized,
glitch-arrival-annotated binary (.gnet) for bit-parallel 64-trace-per-lane
1st+2nd-order gate-level glitch TVLA on AMD ROCm/HIP GPUs.
"""
import json
import struct
import sys
from collections import defaultdict, deque

# Exact opcode table for all GF180MCU 5V combinational cells + pin ordering
CELL_SPECS = {
    "gf180mcu_fd_sc_mcu7t5v0__clkinv_1":  (0,  ["I"]),
    "gf180mcu_fd_sc_mcu7t5v0__inv_1":     (0,  ["I"]),
    "gf180mcu_fd_sc_mcu7t5v0__buf_1":     (1,  ["I"]),
    "gf180mcu_fd_sc_mcu7t5v0__and2_1":    (2,  ["A1", "A2"]),
    "gf180mcu_fd_sc_mcu7t5v0__and3_1":    (3,  ["A1", "A2", "A3"]),
    "gf180mcu_fd_sc_mcu7t5v0__and4_1":    (4,  ["A1", "A2", "A3", "A4"]),
    "gf180mcu_fd_sc_mcu7t5v0__nand2_1":   (5,  ["A1", "A2"]),
    "gf180mcu_fd_sc_mcu7t5v0__nand3_1":   (6,  ["A1", "A2", "A3"]),
    "gf180mcu_fd_sc_mcu7t5v0__nand4_1":   (7,  ["A1", "A2", "A3", "A4"]),
    "gf180mcu_fd_sc_mcu7t5v0__or2_1":     (8,  ["A1", "A2"]),
    "gf180mcu_fd_sc_mcu7t5v0__or3_1":     (9,  ["A1", "A2", "A3"]),
    "gf180mcu_fd_sc_mcu7t5v0__or4_1":     (10, ["A1", "A2", "A3", "A4"]),
    "gf180mcu_fd_sc_mcu7t5v0__nor2_1":    (11, ["A1", "A2"]),
    "gf180mcu_fd_sc_mcu7t5v0__nor3_1":    (12, ["A1", "A2", "A3"]),
    "gf180mcu_fd_sc_mcu7t5v0__nor4_1":    (13, ["A1", "A2", "A3", "A4"]),
    "gf180mcu_fd_sc_mcu7t5v0__xor2_1":    (14, ["A1", "A2"]),
    "gf180mcu_fd_sc_mcu7t5v0__xor3_1":    (15, ["A1", "A2", "A3"]),
    "gf180mcu_fd_sc_mcu7t5v0__xnor2_1":   (16, ["A1", "A2"]),
    "gf180mcu_fd_sc_mcu7t5v0__xnor3_1":   (17, ["A1", "A2", "A3"]),
    "gf180mcu_fd_sc_mcu7t5v0__mux2_1":    (18, ["I0", "I1", "S"]),
    "gf180mcu_fd_sc_mcu7t5v0__aoi21_1":   (19, ["A1", "A2", "B"]),
    "gf180mcu_fd_sc_mcu7t5v0__aoi22_1":   (20, ["A1", "A2", "B1", "B2"]),
    "gf180mcu_fd_sc_mcu7t5v0__aoi211_1":  (21, ["A1", "A2", "B", "C"]),
    "gf180mcu_fd_sc_mcu7t5v0__aoi221_1":  (22, ["A1", "A2", "B1", "B2", "C"]),
    "gf180mcu_fd_sc_mcu7t5v0__aoi222_1":  (23, ["A1", "A2", "B1", "B2", "C1", "C2"]),
    "gf180mcu_fd_sc_mcu7t5v0__oai21_1":   (24, ["A1", "A2", "B"]),
    "gf180mcu_fd_sc_mcu7t5v0__oai22_1":   (25, ["A1", "A2", "B1", "B2"]),
    "gf180mcu_fd_sc_mcu7t5v0__oai211_1":  (26, ["A1", "A2", "B", "C"]),
    "gf180mcu_fd_sc_mcu7t5v0__oai221_1":  (27, ["A1", "A2", "B1", "B2", "C"]),
    "gf180mcu_fd_sc_mcu7t5v0__oai222_1":  (28, ["A1", "A2", "B1", "B2", "C1", "C2"]),
    "gf180mcu_fd_sc_mcu7t5v0__oai31_1":   (29, ["A1", "A2", "A3", "B"]),
    "gf180mcu_fd_sc_mcu7t5v0__oai32_1":   (30, ["A1", "A2", "A3", "B1", "B2"]),
    "gf180mcu_fd_sc_mcu7t5v0__aoi31_1":   (31, ["A1", "A2", "A3", "B"]),
    "gf180mcu_fd_sc_mcu7t5v0__aoi32_1":   (32, ["A1", "A2", "A3", "B1", "B2"]),
}

OUT_PINS = {"Z", "ZN", "Q", "QN", "CO", "S"}


def compile_netlist(json_path: str, top_name: str, out_path: str):
    data = json.load(open(json_path))
    mod = data["modules"][top_name]
    cells = mod["cells"]
    ports = mod["ports"]

    # Map every Yosys bit token ("0", "1", "x", int) -> dense net index
    # Reserve net 0 = const 0, net 1 = const 1
    bit_to_net = {"0": 0, "1": 1, "x": 0, "z": 0}
    next_net = 2

    def get_net(b):
        nonlocal next_net
        if b in bit_to_net:
            return bit_to_net[b]
        bit_to_net[b] = next_net
        next_net += 1
        return next_net - 1

    # Register all port bits first
    port_nets = {}
    for pname, pd in ports.items():
        port_nets[pname] = [get_net(b) for b in pd["bits"]]

    dffs = []
    comb_gates = []  # (out_net, op, in_nets)
    net_driver_gate = {}  # net -> comb_gate_idx

    for cname, cd in cells.items():
        ctype = cd["type"]
        conns = cd["connections"]
        if "dff" in ctype.lower():
            d_net = get_net(conns["D"][0])
            q_net = get_net(conns["Q"][0])
            dffs.append((d_net, q_net))
        else:
            # Strip drive-strength suffix if e.g. _2/_4
            spec_key = ctype
            if spec_key not in CELL_SPECS:
                base = spec_key.rsplit("_", 1)[0] + "_1"
                if base in CELL_SPECS:
                    spec_key = base
                else:
                    raise ValueError(f"Unsupported GF180MCU cell type: {ctype} ({cname})")
            op, in_pin_names = CELL_SPECS[spec_key]
            pdirs = cd.get("port_directions", {})
            out_pin = next((p for p, d in pdirs.items() if d == "output"), None)
            if out_pin is None:
                out_pin = next(p for p in conns if p in {"Z", "ZN", "Q", "QN"})
            out_net = get_net(conns[out_pin][0])
            in_nets = [get_net(conns[p][0]) for p in in_pin_names]
            idx = len(comb_gates)
            comb_gates.append((out_net, op, in_nets))
            net_driver_gate[out_net] = idx

    # Topological sort (Kahn's algorithm) into exact logic levels!
    n_comb = len(comb_gates)
    indeg = [0] * n_comb
    adj = defaultdict(list)
    net_level = {0: 0, 1: 0}
    for pname, pd in ports.items():
        if pd["direction"] == "input":
            for n in port_nets[pname]:
                net_level[n] = 0
    for _, q_net in dffs:
        net_level[q_net] = 0

    for gi, (out_net, op, in_nets) in enumerate(comb_gates):
        seen_src = set()
        for inet in in_nets:
            if inet in net_driver_gate:
                src = net_driver_gate[inet]
                if src not in seen_src:
                    seen_src.add(src)
                    adj[src].append(gi)
                    indeg[gi] += 1

    q = deque(gi for gi in range(n_comb) if indeg[gi] == 0)
    gate_level = [0] * n_comb
    levels = defaultdict(list)
    visited = 0
    while q:
        gi = q.popleft()
        visited += 1
        out_net, op, in_nets = comb_gates[gi]
        in_lvls = [net_level.get(n, 0) for n in in_nets]
        lvl = max(in_lvls) + 1 if in_lvls else 1
        gate_level[gi] = lvl
        net_level[out_net] = lvl
        levels[lvl].append(gi)
        for nxt in adj[gi]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)

    if visited != n_comb:
        raise RuntimeError(f"Combinational loop detected! visited={visited} != {n_comb}")

    max_level = max(levels.keys()) if levels else 0
    sorted_gates = []
    level_ranges = []
    glitchable = 0

    for lvl in range(1, max_level + 1):
        start_idx = len(sorted_gates)
        for gi in levels[lvl]:
            out_net, op, in_nets = comb_gates[gi]
            in_lvls = [net_level.get(n, 0) for n in in_nets]
            max_in = max(in_lvls)
            early_mask = 0
            for k, il in enumerate(in_lvls):
                if il < max_in:
                    early_mask |= (1 << k)
            if early_mask != 0 and early_mask != ((1 << len(in_nets)) - 1):
                glitchable += 1
            padded_in = in_nets + [0] * (6 - len(in_nets))
            sorted_gates.append((out_net, op, len(in_nets), early_mask, padded_in))
        level_ranges.append((start_idx, len(sorted_gates) - start_idx))

    # Write compact binary .gnet
    # Port layout expected by irongpu_gate_tvla.hip (supports BOTH 512b parallel block_* AND 32b Wave 9 blk_word_*)
    if "blk_word_a" in port_nets:
        blk_ports = ["blk_word_a", "blk_word_b", "blk_word_c"]
    else:
        blk_ports = ["block_a", "block_b", "block_c"]
    ordered_ports = [
        "rst_n", "wipe", "start", "init_iv", "share_out_en", "unmask_en",
        *blk_ports, "trng_rand", "jitter_bits",
        "digest_a", "digest_b", "digest_c", "digest", "done", "busy",
    ]
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sIIII", b"GNET", next_net, len(dffs), len(level_ranges), len(sorted_gates)))
        for d_net, q_net in dffs:
            f.write(struct.pack("<II", d_net, q_net))
        for st, cnt in level_ranges:
            f.write(struct.pack("<II", st, cnt))
        for out_net, op, n_in, emask, ins in sorted_gates:
            f.write(struct.pack("<IBBBB6I", out_net, op, n_in, emask, 0, *ins))
        # Port table: width + net indices for each ordered port
        for pname in ordered_ports:
            arr = port_nets[pname]
            f.write(struct.pack("<I", len(arr)))
            f.write(struct.pack(f"<{len(arr)}I", *arr))

    print(f"[compile_gf180_netlist] {json_path} -> {out_path}")
    print(f"  Nets: {next_net} | DFFs: {len(dffs)} | Comb Gates: {len(sorted_gates)} | Logic Levels: {max_level}")
    print(f"  Skewed-arrival glitchable GF180MCU gates: {glitchable} / {len(sorted_gates)} ({100.0*glitchable/len(sorted_gates):.1f}%)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: compile_gf180_netlist.py <yosys.json> <top_module> <out.gnet>")
        sys.exit(1)
    compile_netlist(sys.argv[1], sys.argv[2], sys.argv[3])
