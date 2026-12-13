#!/usr/bin/env python3
"""
IronGPU-LVS (Transistor-Level MOSFET Extractor) — Flatten BOTH Schematic (Verilog)
and Layout (Magic SPICE) ALL THE WAY DOWN to individual nfet_05v0 / pfet_05v0
MOSFET transistors with exact (type, W_nm, L_nm) property hashing and Netgen-exact
Drain<->Source pin symmetry (D/S -> 'DS', Gate -> 'G')!

Writes standard IGLVS001 bipartite CSR graph consumed directly by signoff/irongpu_lvs.hip
on BOTH AMD ROCm/HIP and NVIDIA CUDA!
"""
import os
import re
import struct
import sys

SKIP_PREFIXES = (
    "gf180mcu_fd_sc_mcu7t5v0__fill_",
    "gf180mcu_fd_sc_mcu7t5v0__filltie",
    "gf180mcu_fd_sc_mcu7t5v0__endcap",
    "gf180mcu_fd_sc_mcu7t5v0__antenna",
    "gf180mcu_fd_io__",
    "gf180mcu_ws_ip__",
)
PWR_NETS = {"VDD", "VSS", "VNW", "VPW", "DVDD", "DVSS"}


def fnv1a_64(s):
    h = 0xcbf29ce484222325
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def is_skipped(cell):
    return any(cell.startswith(p) for p in SKIP_PREFIXES)


def parse_spice_nm(v):
    v = v.strip().lower()
    if v.endswith("u"): return int(round(float(v[:-1]) * 1e3))
    if v.endswith("n"): return int(round(float(v[:-1])))
    if v.endswith("m"): return int(round(float(v[:-1]) * 1e6))
    return int(round(float(v) * 1e9))


def parse_pdk_mosfets(spice_path):
    """Parse .SUBCKT -> (port_list, list of (m_type, w_nm, l_nm, d_net, g_net, s_net, b_net))"""
    subckts = {}
    cur_name = None
    cur_ports = []
    cur_fets = []

    with open(spice_path) as f:
        lines = []
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("*"):
                continue
            if s.startswith("+") and lines:
                lines[-1] += " " + s[1:].strip()
            else:
                lines.append(s)

    for s in lines:
        up = s.upper()
        if up.startswith(".SUBCKT "):
            toks = s.split()
            cur_name = toks[1]
            cur_ports = toks[2:]
            cur_fets = []
        elif up.startswith(".ENDS"):
            if cur_name:
                subckts[cur_name] = (cur_ports, cur_fets)
            cur_name = None
        elif cur_name and (up.startswith("X") or up.startswith("M")):
            toks = s.split()
            # X_M51 D G S B nfet_05v0 W=7.1e-07 L=6e-07 ...
            if len(toks) < 6:
                continue
            d, g, sr, b, model = toks[1], toks[2], toks[3], toks[4], toks[5]
            w_nm = l_nm = 0
            for t in toks[6:]:
                tl = t.lower()
                if tl.startswith("w="):
                    w_nm = parse_spice_nm(tl.split("=", 1)[1])
                elif tl.startswith("l="):
                    l_nm = parse_spice_nm(tl.split("=", 1)[1])
            cur_fets.append((model, w_nm, l_nm, d, g, sr, b))
    return subckts


def expand_instances_to_mosfets(insts, pdk_subckts):
    """Flatten [(cell, {port: top_net}), ...] into individual MOSFETs & signal nets."""
    net_ids = {}
    next_net = 0
    fets = []  # (fet_color_hash, [(net_id, pin_hash), ...])
    h_ds = fnv1a_64("PIN:DS")
    h_g  = fnv1a_64("PIN:G")

    def get_net(name):
        nonlocal next_net
        nid = net_ids.get(name)
        if nid is None:
            nid = next_net
            net_ids[name] = nid
            next_net += 1
        return nid

    # Pre-hash (model, w_nm, l_nm) colors
    color_cache = {}
    for idx, (cell, pmap) in enumerate(insts):
        sub = pdk_subckts.get(cell)
        if not sub:
            continue
        _, cell_fets = sub
        # Internal cell nets get unique suffix per instance!
        for model, w_nm, l_nm, d, g, sr, b in cell_fets:
            key = (model, w_nm, l_nm)
            col = color_cache.get(key)
            if col is None:
                col = fnv1a_64(f"FET:{model}:W={w_nm}:L={l_nm}")
                color_cache[key] = col
            conns = []
            for local_n, ph in ((d, h_ds), (sr, h_ds), (g, h_g)):
                top_n = pmap.get(local_n)
                if top_n is None:
                    # Internal net inside this cell instance (skip power rails)
                    if local_n in PWR_NETS:
                        continue
                    top_n = f"__i{idx}_{local_n}"
                if top_n in PWR_NETS:
                    continue
                conns.append((get_net(top_n), ph))
            fets.append((col, conns))
    return fets, next_net


def parse_verilog_instances(nl_path):
    insts = []
    with open(nl_path) as f:
        for line in f:
            s = line.strip()
            if not s.startswith("gf180mcu_"):
                continue
            buf = s
            while ";" not in buf:
                buf += " " + next(f).strip()
            m = re.match(r"(\S+)\s+\S+\s*\((.*)\);", buf)
            if not m:
                continue
            cell, pins = m.group(1), m.group(2)
            if is_skipped(cell):
                continue
            pmap = {}
            for pn, nn in re.findall(r"\.(\w+)\s*\(([^)]+)\)", pins):
                pmap[pn] = nn.strip()
            insts.append((cell, pmap))
    return insts


def parse_spice_instances(spice_path, pdk_subckts):
    # Read subcircuit pin orders from chip_top.spice black-box headers first, fallback to PDK!
    bb_ports = {}
    insts = []
    lines = []
    with open(spice_path) as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("*"):
                continue
            if s.startswith("+") and lines:
                lines[-1] += " " + s[1:].strip()
            else:
                lines.append(s)

    in_top = False
    for s in lines:
        up = s.upper()
        if up.startswith(".SUBCKT "):
            toks = s.split()
            if toks[1] == "chip_top":
                in_top = True
            else:
                bb_ports[toks[1]] = toks[2:]
        elif up.startswith(".ENDS"):
            in_top = False
        elif in_top and up.startswith("X"):
            toks = s.split()
            cell = toks[-1]
            if is_skipped(cell):
                continue
            nets = toks[1:-1]
            ports = bb_ports.get(cell) or (pdk_subckts[cell][0] if cell in pdk_subckts else None)
            if not ports or len(ports) != len(nets):
                continue
            pmap = dict(zip(ports, nets))
            insts.append((cell, pmap))
    return insts


def build_csr(fets, n_nets):
    nd = len(fets)
    nv = nd + n_nets
    init_c = [0] * nv
    adj = [[] for _ in range(nv)]
    for d_id, (col, conns) in enumerate(fets):
        init_c[d_id] = col
        for nid, ph in conns:
            v_net = nd + nid
            adj[d_id].append((v_net, ph))
            adj[v_net].append((d_id, ph))
    for nid in range(n_nets):
        v = nd + nid
        init_c[v] = (0x517cc1b727220a95 ^ (len(adj[v]) * 0x9e3779b97f4a7c15)) & 0xFFFFFFFFFFFFFFFF
    off = [0] * (nv + 1)
    nbr = []
    elbl = []
    for u in range(nv):
        off[u] = len(nbr)
        for v, ph in adj[u]:
            nbr.append(v)
            elbl.append(ph)
    off[nv] = len(nbr)
    return nd, n_nets, init_c, off, nbr, elbl


def write_graph(f, nd, nn, init_c, off, nbr, elbl):
    nv = nd + nn
    ne = len(nbr)
    f.write(struct.pack("<III", nd, nn, ne))
    f.write(struct.pack(f"<{nv}Q", *init_c))
    f.write(struct.pack(f"<{nv+1}I", *off))
    f.write(struct.pack(f"<{ne}I", *nbr))
    f.write(struct.pack(f"<{ne}Q", *elbl))


def main():
    if len(sys.argv) < 4:
        print("Usage: extract_lvs_mosfet.py <final_dir> <pdk_dir> <out_bin>")
        sys.exit(1)
    final_dir, pdk_dir, out_bin = sys.argv[1], sys.argv[2], sys.argv[3]
    sc_spice = os.path.join(pdk_dir, "libs.ref/gf180mcu_fd_sc_mcu7t5v0/spice/gf180mcu_fd_sc_mcu7t5v0.spice")
    pdk_subckts = parse_pdk_mosfets(sc_spice)
    print(f"[Xtor-LVS] Loaded {len(pdk_subckts)} GF180MCU transistor-level subcircuits")

    v_insts = parse_verilog_instances(os.path.join(final_dir, "nl/chip_top.nl.v"))
    s_insts = parse_spice_instances(os.path.join(final_dir, "spice/chip_top.spice"), pdk_subckts)
    v_fets, v_nn = expand_instances_to_mosfets(v_insts, pdk_subckts)
    s_fets, s_nn = expand_instances_to_mosfets(s_insts, pdk_subckts)
    print(f"[Xtor-LVS] Schematic (Flattened MOSFETs): {len(v_fets):,} individual transistors, {v_nn:,} signal nets")
    print(f"[Xtor-LVS] Layout    (Flattened MOSFETs): {len(s_fets):,} individual transistors, {s_nn:,} signal nets")

    g1 = build_csr(v_fets, v_nn)
    g2 = build_csr(s_fets, s_nn)
    with open(out_bin, "wb") as f:
        f.write(b"IGLVS001")
        write_graph(f, *g1)
        write_graph(f, *g2)
    print(f"[Xtor-LVS] Wrote {out_bin} ({os.path.getsize(out_bin)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
