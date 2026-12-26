#!/usr/bin/env python3
"""
IronGPU-STA Graph & 6-Corner Real-SDF Timing Extractor
======================================================
Extracts the complete post-route timing graph from:
  - final/nl/chip_top.nl.v  (exact routed gate-level netlist)
  - final/def/chip_top.def  (exact physical (x, y) coordinates in microns)
  - final/sdf/<corner>/chip_top__<corner>.sdf (all 6 GF180MCU foundry corners)

Produces `sta_graph_rev24.bin` + `sta_graph_rev24.json` for `irongpu_sta.hip`
to run:
  1. Full 6-Corner GPU Static Timing Analysis (Setup & Hold)
  2. Per-Module Adversarial Clock-Glitch & Undervolt Race Proof
  3. 100,000-Die Full-Chip Spatial+Random Statistical STA (SSTA) on GPU
  4. Real-SDF Combinational Hazard / Glitch-Window Analysis
"""
import collections
import json
import os
import re
import struct
import sys
import time

CORNERS = [
    "nom_tt_025C_3v30",
    "max_ss_125C_3v00",
    "min_ff_n40C_3v60",
    "nom_tt_025C_5v00",
    "max_ss_125C_4v50",
    "min_ff_n40C_5v50",
]

# Subsystem categories for FFs
MOD_VAULT_UNLK     = 0
MOD_VAULT_LOCKSTEP = 1
MOD_VAULT_DATA     = 2
MOD_SHA256_HMAC    = 3
MOD_SPI            = 4
MOD_PUF_TRNG_CAN   = 5
MOD_TOP_OTHER      = 6

MOD_NAMES = [
    "VAULT_UNLOCK_PAIR",
    "VAULT_LOCKSTEP_60",
    "VAULT_DATA",
    "SHA256_HMAC",
    "SPI_SLAVE",
    "PUF_TRNG_CANARY",
    "TOP_OTHER",
]

MAX_FANIN = 6

COMB_OUT_PINS = {"Z", "ZN", "CO", "S", "X", "Y", "COUT", "SUM"}
FF_TYPES = (
    "dffq", "dffnq", "dffrnq", "dffsnq", "dffrsnq",
    "dfxtp", "dfrtp", "dfstp", "dfbbp", "dfrbp", "dfsbp", "dfxbp",
    "sdfxtp", "sdfrtp", "sdfstp", "sdfbbp", "sdfrbp", "sdfsbp",
)

PASSIVE_PREFIXES = (
    "filltie", "fill", "endcap", "antenna", "decap", "tapvpwrvgnd", "diode", "conb",
    "gf180mcu_fd_io__fill", "gf180mcu_fd_io__dvdd", "gf180mcu_fd_io__dvss",
    "gf180mcu_fd_io__cor", "gf180mcu_fd_io__asig", "gf180mcu_ws_ip__",
    "ironse04_reram_",
)

LOCKSTEP_SUBSTRS = (
    "state_m", "state_s", "sess_m", "sess_s", "prov_m", "prov_s",
    "unlk_m", "unlk_s", "att_m", "att_s", "attempts_m", "attempts_s",
    "cur_inner_op", "cur_op_s",
    "slot_idx[", "slot_idx_s", "target_slots[", "target_slots_s",
    "prov_restore_mode", "prov_restore_s",
    "nvm_fail_m", "nvm_fail_s",
    "rel_auth_m", "rel_auth_s",
)

def clean_name(s):
    s = s.strip()
    if s.startswith("\\"):
        s = s[1:].strip()
    return s

def unescape_sdf(s):
    # SDF escapes special chars like \[ \] \.
    return re.sub(r"\\(.)", r"\1", s)

def classify_ff(q_net):
    n = q_net.lower()
    if "u_sha" in n or "u_hmac" in n:
        return MOD_SHA256_HMAC
    if "u_vault." in n:
        if n.endswith("unlk_m") or n.endswith("unlk_s"):
            return MOD_VAULT_UNLK
        for sub in LOCKSTEP_SUBSTRS:
            if sub in n:
                return MOD_VAULT_LOCKSTEP
        return MOD_VAULT_DATA
    if "u_spi" in n:
        return MOD_SPI
    if "u_puf" in n or "u_trng" in n or "u_canary" in n or "ro_mon" in n:
        return MOD_PUF_TRNG_CAN
    return MOD_TOP_OTHER

def parse_def_positions(def_path):
    pos = {}
    dbu = 2000.0
    in_comp = False
    re_comp = re.compile(r"^\s*-\s+(\S+)\s+\S+.*?\(\s*(-?\d+)\s+(-?\d+)\s*\)")
    with open(def_path, "r") as f:
        for line in f:
            if line.startswith("UNITS DISTANCE MICRONS"):
                m = re.search(r"MICRONS\s+(\d+)", line)
                if m:
                    dbu = float(m.group(1))
            elif line.startswith("COMPONENTS"):
                in_comp = True
            elif in_comp and line.startswith("END COMPONENTS"):
                break
            elif in_comp and line.lstrip().startswith("- "):
                m = re_comp.match(line)
                if m:
                    inst = unescape_sdf(m.group(1))
                    pos[inst] = (float(m.group(2)) / dbu, float(m.group(3)) / dbu)
    return pos

def parse_netlist(nl_path):
    with open(nl_path, "r") as f:
        text = f.read()
    text = re.sub(r"//[^\n]*", "", text)
    inst_re = re.compile(r"((?:gf180mcu_|sky130_)\S+)\s+(\\[^\s]+\s+|\S+)\s*\(([^;]*?)\)\s*;", re.S)
    port_re = re.compile(r"\.(\w+)\s*\(\s*([^)]*?)\s*\)")

    cells = {}       # inst -> (cell_type, base, ports_dict)
    net_driver = {}  # net -> (inst, out_pin)

    for m in inst_re.finditer(text):
        ctype = m.group(1)
        inst = clean_name(m.group(2))
        if any(p in ctype for p in PASSIVE_PREFIXES):
            continue
        pbody = m.group(3)
        ports = {}
        for pm in port_re.finditer(pbody):
            pname = pm.group(1)
            pval = clean_name(pm.group(2))
            ports[pname] = pval
        base = ctype.split("__")[-1].rsplit("_", 1)[0] if "__" in ctype else ctype
        cells[inst] = (ctype, base, ports)

        if "gf180mcu_fd_io__" in ctype:
            if "Y" in ports and ports["Y"]:
                net_driver[ports["Y"]] = (inst, "Y")
        elif base in FF_TYPES:
            if "Q" in ports and ports["Q"]:
                net_driver[ports["Q"]] = (inst, "Q")
            if "QN" in ports and ports["QN"]:
                net_driver[ports["QN"]] = (inst, "QN")
        else:
            for op in COMB_OUT_PINS:
                if op in ports and ports[op]:
                    net_driver[ports[op]] = (inst, op)

    return cells, net_driver

def parse_sdf_corner(sdf_path):
    """Fast single-pass SDF 3.0 parser returning:
       wire_dly[(dst_inst, dst_pin)] = (min_ns, max_ns)
       cell_iopath[(inst, in_pin)]   = (min_ns, max_ns)
       ff_setup[inst] = max_setup_ns
       ff_hold[inst]  = max_hold_ns
    """
    wire_dly = {}
    cell_iopath = {}
    ff_setup = {}
    ff_hold = {}

    # Regexes
    re_ic = re.compile(r"\(INTERCONNECT\s+\S+\s+(\S+)\s+\(([^)]+)\)(?:\s+\(([^)]+)\))?")
    re_inst = re.compile(r"\(INSTANCE\s+([^)\s]+)\)")
    re_io = re.compile(r"\(IOPATH\s+(\w+)\s+(\w+)\s+\(([^)]*)\)(?:\s+\(([^)]*)\))?")
    re_su = re.compile(r"\(SETUP\b.*?\(([-0-9.]+):([-0-9.]+):([-0-9.]+)\)\)")
    re_hd = re.compile(r"\(HOLD\b.*?\(([-0-9.]+):([-0-9.]+):([-0-9.]+)\)\)")

    def parse_triple(s):
        if not s:
            return None
        parts = s.split(":")
        vals = [float(x) for x in parts if x]
        if not vals:
            return None
        return min(vals), max(vals)

    cur_inst = None
    with open(sdf_path, "r") as f:
        for line in f:
            ls = line.strip()
            if ls.startswith("(INTERCONNECT "):
                m = re_ic.match(ls)
                if m:
                    dst = unescape_sdf(m.group(1))
                    dot = dst.rfind(".")
                    if dot > 0:
                        d_inst, d_pin = dst[:dot], dst[dot+1:]
                        t1 = parse_triple(m.group(2))
                        t2 = parse_triple(m.group(3)) if m.group(3) else None
                        vals = []
                        if t1: vals.extend(t1)
                        if t2: vals.extend(t2)
                        if vals:
                            wire_dly[(d_inst, d_pin)] = (min(vals), max(vals))
            elif ls.startswith("(INSTANCE "):
                m = re_inst.match(ls)
                cur_inst = unescape_sdf(m.group(1)) if m else None
            elif ls.startswith("(INSTANCE)"):
                cur_inst = None
            elif cur_inst is not None:
                if "(IOPATH " in ls:
                    m = re_io.search(ls)
                    if m:
                        ipin = m.group(1)
                        t1 = parse_triple(m.group(3))
                        t2 = parse_triple(m.group(4)) if m.group(4) else None
                        vals = []
                        if t1: vals.extend(t1)
                        if t2: vals.extend(t2)
                        if vals:
                            k = (cur_inst, ipin)
                            lo, hi = min(vals), max(vals)
                            if k in cell_iopath:
                                prev_lo, prev_hi = cell_iopath[k]
                                cell_iopath[k] = (min(prev_lo, lo), max(prev_hi, hi))
                            else:
                                cell_iopath[k] = (lo, hi)
                elif ls.startswith("(SETUP "):
                    m = re_su.search(ls)
                    if m:
                        v = max(float(m.group(1)), float(m.group(2)), float(m.group(3)))
                        if cur_inst not in ff_setup or v > ff_setup[cur_inst]:
                            ff_setup[cur_inst] = v
                elif ls.startswith("(HOLD "):
                    m = re_hd.search(ls)
                    if m:
                        v = max(float(m.group(1)), float(m.group(2)), float(m.group(3)))
                        if cur_inst not in ff_hold or v > ff_hold[cur_inst]:
                            ff_hold[cur_inst] = v

    return wire_dly, cell_iopath, ff_setup, ff_hold

def trace_clk_tree(cells, net_driver, wire_dly, cell_iopath, clk_inst):
    """Trace clock arrival (min, max) from clk_pad/Y to every cell's CLK pin."""
    memo = {}
    def get_net_arr(net, depth=0):
        if net in memo:
            return memo[net]
        if depth > 40 or net not in net_driver:
            return (0.0, 0.0)
        drv_inst, drv_pin = net_driver[net]
        if drv_inst == clk_inst:
            memo[net] = (0.0, 0.0)
            return (0.0, 0.0)
        ctype, base, ports = cells[drv_inst]
        # Only trace pure clock buffers/inverters
        if base in ("clkbuf", "clkinv", "buf", "inv", "clkdlybuf4s15"):
            in_pin = "A" if "A" in ports else "I"
            in_net = ports.get(in_pin, "")
            parr = get_net_arr(in_net, depth + 1)
            if parr is None:
                memo[net] = None
                return None
            pmin, pmax = parr
            wmin, wmax = wire_dly.get((drv_inst, in_pin), (0.0, 0.0))
            cmin, cmax = cell_iopath.get((drv_inst, in_pin), (0.0, 0.0))
            res = (pmin + wmin + cmin, pmax + wmax + cmax)
            memo[net] = res
            return res
        memo[net] = None
        return None  # Async / RO-driven clock, not primary clk!

    ff_clk = {}
    for inst, (ctype, base, ports) in cells.items():
        if base in FF_TYPES:
            cnet = ports.get("CLK", "")
            arr = get_net_arr(cnet)
            if arr is not None:
                wmin, wmax = wire_dly.get((inst, "CLK"), (0.0, 0.0))
                ff_clk[inst] = (arr[0] + wmin, arr[1] + wmax)
    return ff_clk

def main():
    t0 = time.time()
    run_dir = os.path.expanduser(sys.argv[1]) if len(sys.argv) > 1 else os.path.expanduser(
        "~/ironse02-tapeout/ironse02/tapeout_gf180/librelane/runs/rev24_tapeout_1x0p5"
    )
    out_prefix = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
        "~/ironse02-tapeout/gpu_sim/sta_graph_rev24"
    )

    import glob as _glob
    nl_cands = sorted(_glob.glob(os.path.join(run_dir, "final/nl/*.nl.v")))
    def_cands = sorted(_glob.glob(os.path.join(run_dir, "final/def/*.def")))
    nl_path = os.path.join(run_dir, "final/nl/chip_top.nl.v") if os.path.exists(os.path.join(run_dir, "final/nl/chip_top.nl.v")) else nl_cands[0]
    def_path = os.path.join(run_dir, "final/def/chip_top.def") if os.path.exists(os.path.join(run_dir, "final/def/chip_top.def")) else def_cands[0]
    top_name = os.path.basename(nl_path).replace(".nl.v", "")

    print(f"[STA-Extract] Parsing netlist: {nl_path} (top={top_name})")
    cells, net_driver = parse_netlist(nl_path)
    print(f"  Parsed {len(cells)} active cells, {len(net_driver)} driven nets ({time.time()-t0:.2f}s)")

    print(f"[STA-Extract] Parsing DEF positions: {def_path}")
    pos = parse_def_positions(def_path)
    print(f"  Parsed {len(pos)} cell coordinates ({time.time()-t0:.2f}s)")

    has_clk_pad = "clk_pad" in cells
    # Identify all primary-clock synchronous FFs (either driven by clk_pad or top-level 'clk' port!)
    sync_ff_insts = []
    async_ff_insts = []
    def is_clk_pad_net(net, depth=0):
        if depth > 40:
            return False
        if not has_clk_pad and net == "clk":
            return True
        if net not in net_driver:
            return False
        drv, _ = net_driver[net]
        if drv == "clk_pad":
            return True
        _, base, ports = cells[drv]
        if base in ("clkbuf", "clkinv", "buf", "inv", "clkdlybuf4s15"):
            return is_clk_pad_net(ports.get("A", ports.get("I", "")), depth + 1)
        return False

    for inst, (ctype, base, ports) in sorted(cells.items()):
        if base in FF_TYPES:
            if is_clk_pad_net(ports.get("CLK", "")):
                sync_ff_insts.append(inst)
            else:
                async_ff_insts.append(inst)

    print(f"  Synchronous clk_PAD FFs: {len(sync_ff_insts)} | Async RO-divider FFs: {len(async_ff_insts)}")

    # Build pure combinational DAG for data paths (exclude RO loops, clk buffers, IO pads, async FFs)
    # Nodes:
    #   [0 .. N_FF-1]           = synchronous FF Q outputs (sources)
    #   [N_FF .. N_FF+N_GATE-1] = topological combinational gates
    #   -1                      = primary input / constant / cut RO head
    ff_idx = {inst: i for i, inst in enumerate(sync_ff_insts)}

    # Collect combinational cells reachable backwards from sync FF D pins
    comb_needed = set()
    stack = []
    for inst in sync_ff_insts:
        dnet = cells[inst][2].get("D", "")
        if dnet in net_driver:
            stack.append(net_driver[dnet][0])

    while stack:
        ci = stack.pop()
        if ci in comb_needed or ci in ff_idx:
            continue
        if ci not in cells:
            continue
        ctype, base, ports = cells[ci]
        if "gf180mcu_fd_io__" in ctype or base in FF_TYPES or "u_ro_head" in ci:
            continue
        if base in ("tiel", "tieh"):
            continue
        comb_needed.add(ci)
        for pn, net in ports.items():
            if pn in COMB_OUT_PINS or pn in ("VDD", "VSS", "VNW", "VPW"):
                continue
            if net in net_driver:
                drv = net_driver[net][0]
                if drv not in comb_needed and drv not in ff_idx:
                    stack.append(drv)

    # Topological levelization (Kahn's algorithm)
    in_deg = {}
    fanout = collections.defaultdict(list)
    gate_pins = {}  # ci -> list of (pin_name, src_inst_or_None)

    for ci in comb_needed:
        _, base, ports = cells[ci]
        pins = []
        deg = 0
        for pn, net in sorted(ports.items()):
            if pn in COMB_OUT_PINS or pn in ("VDD", "VSS", "VNW", "VPW"):
                continue
            if net in net_driver:
                drv = net_driver[net][0]
                if drv in comb_needed:
                    pins.append((pn, drv))
                    fanout[drv].append(ci)
                    deg += 1
                elif drv in ff_idx:
                    pins.append((pn, drv))
                else:
                    pins.append((pn, None))
            else:
                pins.append((pn, None))
        gate_pins[ci] = pins[:MAX_FANIN]
        in_deg[ci] = deg

    levels = []
    cur = sorted([ci for ci, d in in_deg.items() if d == 0])
    ordered_gates = []
    while cur:
        levels.append(cur)
        ordered_gates.extend(cur)
        nxt = []
        for ci in cur:
            for fo in fanout[ci]:
                in_deg[fo] -= 1
                if in_deg[fo] == 0:
                    nxt.append(fo)
        cur = sorted(nxt)

    if len(ordered_gates) != len(comb_needed):
        print(f"  WARNING: {len(comb_needed) - len(ordered_gates)} cells in comb cycles cut!")

    N_FF = len(sync_ff_insts)
    N_GATE = len(ordered_gates)
    N_LVL = len(levels)
    gate_idx = {ci: N_FF + i for i, ci in enumerate(ordered_gates)}

    print(f"  Data-path comb DAG: {N_GATE} gates across {N_LVL} topological levels")

    # Map each gate's inputs to node IDs (-1 for PI/const)
    gate_in_node = [[-1]*MAX_FANIN for _ in range(N_GATE)]
    gate_in_pin  = [[""]*MAX_FANIN for _ in range(N_GATE)]
    gate_n_in    = [0]*N_GATE
    for gi, ci in enumerate(ordered_gates):
        pins = gate_pins[ci]
        gate_n_in[gi] = len(pins)
        for p, (pn, drv) in enumerate(pins):
            gate_in_pin[gi][p] = pn
            if drv is None:
                gate_in_node[gi][p] = -1
            elif drv in ff_idx:
                gate_in_node[gi][p] = ff_idx[drv]
            elif drv in gate_idx:
                gate_in_node[gi][p] = gate_idx[drv]
            else:
                gate_in_node[gi][p] = -1

    # Map each FF's D pin to node ID
    ff_d_node = [-1]*N_FF
    ff_mod    = [0]*N_FF
    ff_q_names = []
    for fi, inst in enumerate(sync_ff_insts):
        ports = cells[inst][2]
        qnet = ports.get("Q", ports.get("QN", inst))
        ff_q_names.append(qnet)
        ff_mod[fi] = classify_ff(qnet)
        dnet = ports.get("D", "")
        if dnet in net_driver:
            drv = net_driver[dnet][0]
            if drv in gate_idx:
                ff_d_node[fi] = gate_idx[drv]
            elif drv in ff_idx:
                ff_d_node[fi] = ff_idx[drv]

    mod_counts = collections.Counter(ff_mod)
    print("  FF subsystem breakdown:")
    for mid, mname in enumerate(MOD_NAMES):
        print(f"    [{mid}] {mname:20s}: {mod_counts[mid]:5d} FFs")

    # Extract coordinates normalized to [-1, 1] for spatial OCV
    all_x = [pos.get(inst, (1966.0, 1265.0))[0] for inst in sync_ff_insts] + \
            [pos.get(ci, (1966.0, 1265.0))[0] for ci in ordered_gates]
    all_y = [pos.get(inst, (1966.0, 1265.0))[1] for inst in sync_ff_insts] + \
            [pos.get(ci, (1966.0, 1265.0))[1] for ci in ordered_gates]
    cx, cy = sum(all_x)/len(all_x), sum(all_y)/len(all_y)
    rx = max(1.0, max(abs(x - cx) for x in all_x))
    ry = max(1.0, max(abs(y - cy) for y in all_y))
    node_x = [(x - cx) / rx for x in all_x]
    node_y = [(y - cy) / ry for y in all_y]

    # Auto-detect SDF corners (6 GF180MCU corners or up to 6 SKY130B corners — matching irongpu_sta.hip!)
    sdf_root = os.path.join(run_dir, "final/sdf")
    if all(os.path.exists(os.path.join(sdf_root, c, f"{top_name}__{c}.sdf")) for c in CORNERS):
        active_corners = list(CORNERS)
    else:
        avail = sorted(d for d in os.listdir(sdf_root) if os.path.isdir(os.path.join(sdf_root, d)))
        # Prioritize nominal/max-SS/min-FF extremes (6 corners max for irongpu_sta.hip compatibility)
        pref = ["nom_tt_025C_1v80", "max_ss_100C_1v60", "min_ff_n40C_1v95",
                "nom_ss_100C_1v60", "nom_ff_n40C_1v95", "max_tt_025C_1v80"]
        active_corners = [c for c in pref if c in avail] + [c for c in avail if c not in pref]
        active_corners = active_corners[:6]
    N_CORNERS = len(active_corners)
    # Arrays per corner:
    # ff_clk_min/max[c][fi], ff_clk2q_min/max[c][fi], ff_setup[c][fi], ff_hold[c][fi], ff_dw_min/max[c][fi]
    # gate_arc_min/max[c][gi*MAX_FANIN + p]
    c_ff_clk_min  = []
    c_ff_clk_max  = []
    c_ff_c2q_min  = []
    c_ff_c2q_max  = []
    c_ff_setup    = []
    c_ff_hold     = []
    c_ff_dw_min   = []
    c_ff_dw_max   = []
    c_gate_d_min  = []
    c_gate_d_max  = []

    for ci_idx, cname in enumerate(active_corners):
        tc = time.time()
        sdf_path = os.path.join(run_dir, f"final/sdf/{cname}/{top_name}__{cname}.sdf")
        wire_dly, cell_iopath, ff_su, ff_hd = parse_sdf_corner(sdf_path)
        ff_clk = trace_clk_tree(cells, net_driver, wire_dly, cell_iopath, "clk_pad" if has_clk_pad else "__TOP_CLK__")

        f_cmin, f_cmax = [], []
        f_qmin, f_qmax = [], []
        f_su, f_hd = [], []
        f_dwmin, f_dwmax = [], []
        for inst in sync_ff_insts:
            cmn, cmx = ff_clk.get(inst, (0.0, 0.0))
            qmn, qmx = cell_iopath.get((inst, "CLK"), (0.5, 1.0))
            dwmn, dwmx = wire_dly.get((inst, "D"), (0.0, 0.0))
            f_cmin.append(cmn); f_cmax.append(cmx)
            f_qmin.append(qmn); f_qmax.append(qmx)
            f_su.append(ff_su.get(inst, 0.4))
            f_hd.append(ff_hd.get(inst, 0.05))
            f_dwmin.append(dwmn); f_dwmax.append(dwmx)

        g_dmin = [0.0]*(N_GATE*MAX_FANIN)
        g_dmax = [0.0]*(N_GATE*MAX_FANIN)
        for gi, inst in enumerate(ordered_gates):
            base = gi * MAX_FANIN
            for p in range(gate_n_in[gi]):
                pn = gate_in_pin[gi][p]
                wmn, wmx = wire_dly.get((inst, pn), (0.0, 0.0))
                imn, imx = cell_iopath.get((inst, pn), (0.1, 0.2))
                g_dmin[base + p] = wmn + imn
                g_dmax[base + p] = wmx + imx

        c_ff_clk_min.append(f_cmin); c_ff_clk_max.append(f_cmax)
        c_ff_c2q_min.append(f_qmin); c_ff_c2q_max.append(f_qmax)
        c_ff_setup.append(f_su);     c_ff_hold.append(f_hd)
        c_ff_dw_min.append(f_dwmin); c_ff_dw_max.append(f_dwmax)
        c_gate_d_min.append(g_dmin); c_gate_d_max.append(g_dmax)
        print(f"  Corner {cname:18s}: parsed in {time.time()-tc:.2f}s | clk_tree=[{min(f_cmin):.2f}..{max(f_cmax):.2f}]ns")

    # Write binary file
    bin_path = out_prefix + ".bin"
    lvl_starts = []
    off = 0
    for lv in levels:
        lvl_starts.append(off)
        off += len(lv)
    lvl_starts.append(off)

    with open(bin_path, "wb") as f:
        f.write(struct.pack("<6I", 0x53544131, N_FF, N_GATE, N_LVL, N_CORNERS, MAX_FANIN))
        f.write(struct.pack(f"<{N_LVL+1}I", *lvl_starts))
        f.write(struct.pack(f"<{N_FF}i", *ff_d_node))
        f.write(struct.pack(f"<{N_FF}I", *ff_mod))
        f.write(struct.pack(f"<{N_GATE}I", *gate_n_in))
        flat_in = [x for row in gate_in_node for x in row]
        f.write(struct.pack(f"<{N_GATE*MAX_FANIN}i", *flat_in))
        f.write(struct.pack(f"<{N_FF+N_GATE}f", *node_x))
        f.write(struct.pack(f"<{N_FF+N_GATE}f", *node_y))
        for c in range(N_CORNERS):
            f.write(struct.pack(f"<{N_FF}f", *c_ff_clk_min[c]))
            f.write(struct.pack(f"<{N_FF}f", *c_ff_clk_max[c]))
            f.write(struct.pack(f"<{N_FF}f", *c_ff_c2q_min[c]))
            f.write(struct.pack(f"<{N_FF}f", *c_ff_c2q_max[c]))
            f.write(struct.pack(f"<{N_FF}f", *c_ff_setup[c]))
            f.write(struct.pack(f"<{N_FF}f", *c_ff_hold[c]))
            f.write(struct.pack(f"<{N_FF}f", *c_ff_dw_min[c]))
            f.write(struct.pack(f"<{N_FF}f", *c_ff_dw_max[c]))
            f.write(struct.pack(f"<{N_GATE*MAX_FANIN}f", *c_gate_d_min[c]))
            f.write(struct.pack(f"<{N_GATE*MAX_FANIN}f", *c_gate_d_max[c]))

    json_path = out_prefix + ".json"
    with open(json_path, "w") as f:
        json.dump({
            "corners": active_corners,
            "mod_names": MOD_NAMES,
            "n_ff": N_FF,
            "n_gate": N_GATE,
            "n_lvl": N_LVL,
            "ff_insts": sync_ff_insts,
            "ff_q_names": ff_q_names,
            "ff_mod": ff_mod,
        }, f)

    print(f"[STA-Extract] Wrote {bin_path} ({os.path.getsize(bin_path)/1e6:.2f} MB) in {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
