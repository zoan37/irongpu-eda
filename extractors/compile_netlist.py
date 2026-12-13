#!/usr/bin/env python3
"""
IronGPU-Sim Netlist Compiler
============================
Compiles a placed-and-routed GF180MCU gate-level Verilog netlist (chip_top.nl.v)
into a levelized flat binary graph for bit-sliced AMD ROCm/HIP GPU simulation.

Handles all GF180MCU 5V standard cells (gf180mcu_fd_sc_mcu7t5v0__*), I/O pads,
async-reset FFs (dffrnq), and cuts ring-oscillator loops cleanly at u_ro_head
so the entire ~60k-gate combinational fabric is a pure topological DAG.
"""
import collections
import json
import os
import re
import struct
import sys

# Opcodes matching irongpu_sim.hip
OP_CONST0 = 0
OP_CONST1 = 1
OP_BUF    = 2
OP_INV    = 3
OP_AND2   = 4
OP_AND3   = 5
OP_AND4   = 6
OP_OR2    = 7
OP_OR3    = 8
OP_OR4    = 9
OP_NAND2  = 10
OP_NAND3  = 11
OP_NAND4  = 12
OP_NOR2   = 13
OP_NOR3   = 14
OP_NOR4   = 15
OP_XOR2   = 16
OP_XOR3   = 17
OP_XNOR2  = 18
OP_XNOR3  = 19
OP_MUX2   = 20  # (I0, I1, S) -> (I0 & ~S) | (I1 & S)
OP_AOI21  = 21  # ~((A1 & A2) | B)
OP_AOI22  = 22  # ~((A1 & A2) | (B1 & B2))
OP_AOI211 = 23  # ~((A1 & A2) | B | C)
OP_AOI221 = 24  # ~((A1 & A2) | (B1 & B2) | C)
OP_AOI222 = 25  # ~((A1 & A2) | (B1 & B2) | (C1 & C2))
OP_OAI21  = 26  # ~((A1 | A2) & B)
OP_OAI22  = 27  # ~((A1 | A2) & (B1 | B2))
OP_OAI31  = 28  # ~((A1 | A2 | A3) & B)
OP_OAI32  = 29  # ~((A1 | A2 | A3) & (B1 | B2))
OP_OAI211 = 30  # ~((A1 | A2) & B & C)
OP_OAI221 = 31  # ~((A1 | A2) & (B1 | B2) & C)
OP_OAI222 = 32  # ~((A1 | A2) & (B1 | B2) & (C1 | C2))
OP_OAI33  = 33  # ~((A1 | A2 | A3) & (B1 | B2 | B3))

CELL_SPEC = {
    "tiel":   (OP_CONST0, [], "ZN"),
    "tieh":   (OP_CONST1, [], "Z"),
    "buf":    (OP_BUF,    ["I"], "Z"),
    "clkbuf": (OP_BUF,    ["I"], "Z"),
    "dlyd":   (OP_BUF,    ["I"], "Z"),
    "dlya":   (OP_BUF,    ["I"], "Z"),
    "dlyb":   (OP_BUF,    ["I"], "Z"),
    "dlyc":   (OP_BUF,    ["I"], "Z"),
    "inv":    (OP_INV,    ["I"], "ZN"),
    "clkinv": (OP_INV,    ["I"], "ZN"),
    "and2":   (OP_AND2,   ["A1", "A2"], "Z"),
    "and3":   (OP_AND3,   ["A1", "A2", "A3"], "Z"),
    "and4":   (OP_AND4,   ["A1", "A2", "A3", "A4"], "Z"),
    "or2":    (OP_OR2,    ["A1", "A2"], "Z"),
    "or3":    (OP_OR3,    ["A1", "A2", "A3"], "Z"),
    "or4":    (OP_OR4,    ["A1", "A2", "A3", "A4"], "Z"),
    "nand2":  (OP_NAND2,  ["A1", "A2"], "ZN"),
    "nand3":  (OP_NAND3,  ["A1", "A2", "A3"], "ZN"),
    "nand4":  (OP_NAND4,  ["A1", "A2", "A3", "A4"], "ZN"),
    "nor2":   (OP_NOR2,   ["A1", "A2"], "ZN"),
    "nor3":   (OP_NOR3,   ["A1", "A2", "A3"], "ZN"),
    "nor4":   (OP_NOR4,   ["A1", "A2", "A3", "A4"], "ZN"),
    "xor2":   (OP_XOR2,   ["A1", "A2"], "Z"),
    "xor3":   (OP_XOR3,   ["A1", "A2", "A3"], "Z"),
    "xnor2":  (OP_XNOR2,  ["A1", "A2"], "ZN"),
    "xnor3":  (OP_XNOR3,  ["A1", "A2", "A3"], "ZN"),
    "mux2":   (OP_MUX2,   ["I0", "I1", "S"], "Z"),
    "aoi21":  (OP_AOI21,  ["A1", "A2", "B"], "ZN"),
    "aoi22":  (OP_AOI22,  ["A1", "A2", "B1", "B2"], "ZN"),
    "aoi211": (OP_AOI211, ["A1", "A2", "B", "C"], "ZN"),
    "aoi221": (OP_AOI221, ["A1", "A2", "B1", "B2", "C"], "ZN"),
    "aoi222": (OP_AOI222, ["A1", "A2", "B1", "B2", "C1", "C2"], "ZN"),
    "oai21":  (OP_OAI21,  ["A1", "A2", "B"], "ZN"),
    "oai22":  (OP_OAI22,  ["A1", "A2", "B1", "B2"], "ZN"),
    "oai31":  (OP_OAI31,  ["A1", "A2", "A3", "B"], "ZN"),
    "oai32":  (OP_OAI32,  ["A1", "A2", "A3", "B1", "B2"], "ZN"),
    "oai211": (OP_OAI211, ["A1", "A2", "B", "C"], "ZN"),
    "oai221": (OP_OAI221, ["A1", "A2", "B1", "B2", "C"], "ZN"),
    "oai222": (OP_OAI222, ["A1", "A2", "B1", "B2", "C1", "C2"], "ZN"),
    "oai33":  (OP_OAI33,  ["A1", "A2", "A3", "B1", "B2", "B3"], "ZN"),
}

PASSIVE_PREFIXES = (
    "filltie", "fill", "endcap", "antenna",
    "gf180mcu_fd_io__fill", "gf180mcu_fd_io__dvdd", "gf180mcu_fd_io__dvss",
    "gf180mcu_fd_io__cor", "gf180mcu_fd_io__asig", "gf180mcu_ws_ip__",
)

def clean_name(s):
    s = s.strip()
    if s.startswith("\\"):
        s = s[1:].strip()
    return s

def parse_verilog_instances(nl_path):
    with open(nl_path, "r") as f:
        text = f.read()
    # Strip line comments
    text = re.sub(r"//[^\n]*", "", text)
    # Match module instantiations: <cell_type> <inst_name> ( <ports> );
    # Escaped identifiers start with \ and end with whitespace.
    inst_re = re.compile(
        r"(gf180mcu_\S+)\s+(\\[^\s]+\s+|\S+)\s*\(([^;]*?)\)\s*;",
        re.S,
    )
    pin_re = re.compile(r"\.([A-Za-z0-9_]+)\s*\(\s*([^)]*?)\s*\)")
    instances = []
    for m in inst_re.finditer(text):
        cell_type = m.group(1)
        inst_name = clean_name(m.group(2))
        pins = {}
        for pm in pin_re.finditer(m.group(3)):
            pname = pm.group(1)
            wnet = clean_name(pm.group(2))
            if wnet:
                pins[pname] = wnet
        instances.append((cell_type, inst_name, pins))
    return instances

def compile_netlist(nl_path, out_prefix, collapse_buffers=False):
    print(f"[compile] Parsing {nl_path}...")
    instances = parse_verilog_instances(nl_path)
    print(f"[compile] Parsed {len(instances)} total cell instances")

    wire_to_id = {"__CONST0__": 0, "__CONST1__": 1}
    id_to_wire = ["__CONST0__", "__CONST1__"]

    def wid(name):
        if not name or name in ("1'b0", "1'h0"):
            return 0
        if name in ("1'b1", "1'h1"):
            return 1
        i = wire_to_id.get(name)
        if i is None:
            i = len(id_to_wire)
            wire_to_id[name] = i
            id_to_wire.append(name)
        return i

    comb_gates = []   # (op, out_w, [in0..in5], inst_name)
    sync_ffs   = []   # (d_w, q_w, rn_w, inst_name, q_net_name)  rn_w=-1 if dffq
    async_ffs  = []   # dffnrnq (ripple counters)
    ro_heads   = []   # (inst_name, en_w, zn_w)
    pad_inputs = {}   # logical_name -> wire_id (PAD2CORE)
    pad_outputs = {}  # logical_name -> (a_w, oe_w)

    skipped_passive = 0
    unknown = collections.Counter()

    for cell_type, inst_name, pins in instances:
        # Check I/O pads
        if cell_type == "gf180mcu_fd_io__in_s":
            # clk_pad, rst_n_pad, inputs[0..3].pad
            y_net = pins.get("Y")
            if y_net:
                pad_inputs[inst_name] = wid(y_net)
            continue
        if cell_type == "gf180mcu_fd_io__bi_24t":
            y_net = pins.get("Y")
            a_net = pins.get("A")
            oe_net = pins.get("OE")
            if y_net:
                pad_inputs[inst_name] = wid(y_net)
            if a_net:
                pad_outputs[inst_name] = (wid(a_net), wid(oe_net) if oe_net else 0)
            continue

        if any(cell_type.startswith(p) for p in PASSIVE_PREFIXES):
            skipped_passive += 1
            continue

        if "sc_mcu7t5v0__" not in cell_type:
            unknown[cell_type] += 1
            continue

        base = re.sub(r"_\d+$", "", cell_type.split("__", 1)[1])
        if any(base.startswith(p) for p in ("fill", "endcap", "antenna")):
            skipped_passive += 1
            continue

        # Cut RO feedback loops cleanly at u_ro_head (driven as stimulus wires)
        if "u_ro_head" in inst_name:
            en_w = wid(pins.get("A1", ""))
            zn_w = wid(pins.get("ZN", ""))
            ro_heads.append((inst_name, en_w, zn_w))
            continue

        if base == "dffq":
            d_w = wid(pins["D"])
            q_net = pins["Q"]
            q_w = wid(q_net)
            sync_ffs.append((d_w, q_w, -1, inst_name, q_net))
            continue
        if base == "dffrnq":
            d_w = wid(pins["D"])
            q_net = pins["Q"]
            q_w = wid(q_net)
            rn_w = wid(pins["RN"])
            sync_ffs.append((d_w, q_w, rn_w, inst_name, q_net))
            continue
        if base == "dffnrnq":
            # Async ripple counter FFs (rmon, puf, canary prescalers):
            # Tie Q to stimulus-controllable wire (initially 0; canary/puf can toggle if desired)
            q_net = pins["Q"]
            q_w = wid(q_net)
            rn_w = wid(pins.get("RN", ""))
            async_ffs.append((q_w, rn_w, inst_name, q_net))
            continue

        spec = CELL_SPEC.get(base)
        if spec is None:
            unknown[base] += 1
            continue

        op, in_pins, out_pin = spec
        out_net = pins.get(out_pin)
        if not out_net:
            continue
        out_w = wid(out_net)
        in_ws = [wid(pins.get(p, "")) for p in in_pins]
        while len(in_ws) < 6:
            in_ws.append(0)
        comb_gates.append((op, out_w, in_ws, inst_name))

    if unknown:
        print(f"[ERROR] Unknown cell types: {unknown}")
        sys.exit(1)

    print(f"[compile] Active combinational gates: {len(comb_gates)}")
    print(f"[compile] Synchronous FFs (dffq+dffrnq): {len(sync_ffs)}")
    print(f"[compile] Async ripple FFs (dffnrnq): {len(async_ffs)}")
    print(f"[compile] Cut RO heads: {len(ro_heads)}")
    print(f"[compile] Skipped passive cells: {skipped_passive}")
    print(f"[compile] Total unique wires: {len(id_to_wire)}")

    # Optional: identify which wires are driven by comb_gates vs FFs/pads/ROs
    gate_by_out = {}
    for gi, (op, out_w, in_ws, inst_name) in enumerate(comb_gates):
        gate_by_out[out_w] = gi

    # Topological levelization (Kahn's algorithm)
    # Roots = constants (0,1), pad inputs, sync FF Qs, async FF Qs, RO head ZNs
    in_deg = [0] * len(comb_gates)
    consumers = collections.defaultdict(list)
    for gi, (op, out_w, in_ws, inst_name) in enumerate(comb_gates):
        # Determine actual arity from opcode
        arity = {
            OP_CONST0: 0, OP_CONST1: 0, OP_BUF: 1, OP_INV: 1,
            OP_AND2: 2, OP_OR2: 2, OP_NAND2: 2, OP_NOR2: 2, OP_XOR2: 2, OP_XNOR2: 2,
            OP_AND3: 3, OP_OR3: 3, OP_NAND3: 3, OP_NOR3: 3, OP_XOR3: 3, OP_XNOR3: 3,
            OP_MUX2: 3, OP_AOI21: 3, OP_OAI21: 3,
            OP_AND4: 4, OP_OR4: 4, OP_NAND4: 4, OP_NOR4: 4,
            OP_AOI22: 4, OP_AOI211: 4, OP_OAI22: 4, OP_OAI31: 4, OP_OAI211: 4,
            OP_AOI221: 5, OP_OAI32: 5, OP_OAI221: 5,
            OP_AOI222: 6, OP_OAI222: 6, OP_OAI33: 6,
        }[op]
        deps = set()
        for k in range(arity):
            w = in_ws[k]
            if w in gate_by_out and gate_by_out[w] != gi:
                deps.add(gate_by_out[w])
        in_deg[gi] = len(deps)
        for d in deps:
            consumers[d].append(gi)

    q = collections.deque([gi for gi, deg in enumerate(in_deg) if deg == 0])
    levels = []
    ordered_gates = []
    visited = 0
    while q:
        lvl_size = len(q)
        lvl_start = len(ordered_gates)
        for _ in range(lvl_size):
            gi = q.popleft()
            visited += 1
            ordered_gates.append(comb_gates[gi])
            for c in consumers[gi]:
                in_deg[c] -= 1
                if in_deg[c] == 0:
                    q.append(c)
        levels.append((lvl_start, len(ordered_gates)))

    if visited != len(comb_gates):
        rem = [comb_gates[gi][3] for gi, d in enumerate(in_deg) if d > 0]
        print(f"[ERROR] Combinational cycle detected! {len(rem)} gates unvisited, sample: {rem[:10]}")
        sys.exit(1)

    print(f"[compile] Topological DAG levelization SUCCESS: {len(levels)} logic levels, 0 cycles!")
    print(f"[compile] Max level width: {max(e - s for s, e in levels)} gates")

    # Save binary graph:
    # Header: magic(8B) num_wires(u32) num_gates(u32) num_levels(u32) num_sync_ffs(u32)
    # Levels: [start(u32), end(u32)] * num_levels
    # Gates:  [op(u32), out(u32), in0..in5(6*u32)] * num_gates  (32 bytes/gate)
    # SyncFFs:[d_w(u32), q_w(u32), rn_w(i32)] * num_sync_ffs    (12 bytes/ff)
    bin_path = out_prefix + ".bin"
    with open(bin_path, "wb") as f:
        f.write(b"IGSIM001")
        f.write(struct.pack("<IIII", len(id_to_wire), len(ordered_gates), len(levels), len(sync_ffs)))
        for s, e in levels:
            f.write(struct.pack("<II", s, e))
        for op, out_w, in_ws, _ in ordered_gates:
            f.write(struct.pack("<IIIIIIII", op, out_w, *in_ws))
        for d_w, q_w, rn_w, _, _ in sync_ffs:
            f.write(struct.pack("<IIi", d_w, q_w, rn_w))

    # Build JSON metadata for testbenches / fault-injection targeting
    # Index key security flip-flops & named signals
    ff_meta = []
    for idx, (d_w, q_w, rn_w, inst_name, q_net) in enumerate(sync_ffs):
        ff_meta.append({"idx": idx, "inst": inst_name, "net": q_net, "q_w": q_w, "d_w": d_w, "rn_w": rn_w})

    # Identify TRNG RO heads and canary prescaler Q wires
    trng_ro_wires = []
    canary_a_ro_w = -1
    canary_b_ro_w = -1
    for inst_name, en_w, zn_w in ro_heads:
        if "u_trng" in inst_name:
            trng_ro_wires.append({"inst": inst_name, "en_w": en_w, "zn_w": zn_w})
        elif "u_canary" in inst_name and "u_ro_a" in inst_name:
            canary_a_ro_w = zn_w
        elif "u_canary" in inst_name and "u_ro_b" in inst_name:
            canary_b_ro_w = zn_w

    canary_async_q = [
        {"inst": inst, "net": net, "q_w": q_w}
        for (q_w, rn_w, inst, net) in async_ffs
        if "u_canary" in net or "u_canary" in inst
    ]

    meta = {
        "num_wires": len(id_to_wire),
        "num_gates": len(ordered_gates),
        "num_levels": len(levels),
        "num_sync_ffs": len(sync_ffs),
        "pad_inputs": pad_inputs,
        "pad_outputs": {k: {"a_w": v[0], "oe_w": v[1]} for k, v in pad_outputs.items()},
        "trng_ro_wires": trng_ro_wires,
        "canary_a_ro_w": canary_a_ro_w,
        "canary_b_ro_w": canary_b_ro_w,
        "canary_async_q": canary_async_q,
        "sync_ffs": ff_meta,
    }
    meta_path = out_prefix + ".json"
    with open(meta_path, "w") as f:
        json.dump(meta, f)

    print(f"[compile] Wrote {bin_path} ({os.path.getsize(bin_path)/1e6:.2f} MB) and {meta_path} ({os.path.getsize(meta_path)/1e6:.2f} MB)")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: compile_netlist.py <chip_top.nl.v> <out_prefix>")
        sys.exit(1)
    compile_netlist(sys.argv[1], sys.argv[2])
