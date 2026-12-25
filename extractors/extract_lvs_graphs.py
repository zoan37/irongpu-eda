#!/usr/bin/env python3
"""
IronGPU-LVS (Tool #14) — Extract canonical bipartite device-net CSR graphs from
BOTH (1) the routed Verilog netlist (final/nl/chip_top.nl.v) and (2) the Magic
layout-extracted SPICE netlist (final/spice/chip_top.spice) for parallel GPU
Weisfeiler-Lehman graph-isomorphism LVS verification on AMD R9700!
"""
import os, re, struct, sys

SKIP_PREFIXES = (
    "gf180mcu_fd_sc_mcu7t5v0__fill_",
    "gf180mcu_fd_sc_mcu7t5v0__filltie",
    "gf180mcu_fd_sc_mcu7t5v0__endcap",
    "gf180mcu_fd_sc_mcu7t5v0__antenna",
    "gf180mcu_fd_io__fill",
    "gf180mcu_ws_ip__",
    "sky130_fd_sc_hd__fill_",
    "sky130_fd_sc_hd__decap_",
    "sky130_fd_sc_hd__tapvpwrvgnd_",
    "sky130_fd_sc_hd__diode_",
    "sky130_ef_sc_hd__decap_",
)
PWR_NETS = {"VDD", "VSS", "VNW", "VPW", "DVDD", "DVSS", "VPWR", "VGND", "VPB", "VNB"}

def canonical_pin(cell, pname):
    """Canonicalize commutative standard-cell input pins (exact Netgen permute rule)."""
    if any(k in cell for k in ("__and", "__nand", "__or", "__nor", "__xor", "__xnor")) and pname in ("A", "B", "C", "D", "A1", "A2", "A3", "A4"):
        return "A_SYM"
    if any(k in cell for k in ("__aoi22", "__oai22", "__a22o", "__o22a", "__a221", "__o221")):
        if pname in ("A1", "A2"): return "A_PAIR"
        if pname in ("B1", "B2"): return "B_PAIR"
        if pname in ("C1", "C2"): return "C_PAIR"
    if any(k in cell for k in ("__aoi21", "__oai21", "__a21o", "__o21a", "__a211", "__o211")):
        if pname in ("A1", "A2"): return "A_PAIR"
        if pname in ("B1", "B2"): return "B_PAIR"
    if any(k in cell for k in ("__aoi3", "__oai3", "__a31", "__a32", "__o31", "__o32")):
        if pname in ("A1", "A2", "A3"): return "A_GRP"
        if pname in ("B1", "B2", "B3"): return "B_GRP"
    return pname

def fnv1a_64(s):
    h = 0xcbf29ce484222325
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h

def is_skipped(cell):
    return any(cell.startswith(p) for p in SKIP_PREFIXES)

def parse_verilog_graph(nl_path):
    """Parse active cell & custom macro instances & signal-pin edges from chip_top.nl.v."""
    txt = open(nl_path).read()
    # Match ANY non-keyword Verilog module instantiation (stdcells, IO pads, AND custom macros!)
    kw = {"module", "endmodule", "wire", "reg", "input", "output", "inout",
          "assign", "supply0", "supply1", "parameter", "localparam"}
    inst_re = re.compile(r"^\s*([A-Za-z_]\w*)\s+([^\s(]+)\s*\((.*?)\);\s*$", re.M | re.S)
    pin_re  = re.compile(r"\.(\w+)\s*\(\s*([^)]*?)\s*\)")
    devs = [] # (cell_hash, [(pin_hash, net_name)])
    net_to_id = {}
    for cell, inst, body in inst_re.findall(txt):
        if cell in kw or is_skipped(cell): continue
        ch = fnv1a_64(cell)
        edges = []
        for pname, nval in pin_re.findall(body):
            if pname in PWR_NETS: continue
            nv = nval.strip()
            if not nv or nv in PWR_NETS: continue
            if nv.startswith("{") and nv.endswith("}"):
                # Expand Verilog bus concatenation {msb, ..., lsb} -> pname[N-1]..pname[0]
                elems = [e.strip() for e in nv[1:-1].split(",") if e.strip()]
                n_bits = len(elems)
                for idx_b, el in enumerate(elems):
                    if el in PWR_NETS: continue
                    bit_idx = n_bits - 1 - idx_b
                    bpname = f"{pname}[{bit_idx}]"
                    if el not in net_to_id: net_to_id[el] = len(net_to_id)
                    edges.append((fnv1a_64(canonical_pin(cell, bpname)), net_to_id[el]))
            else:
                if nv not in net_to_id: net_to_id[nv] = len(net_to_id)
                edges.append((fnv1a_64(canonical_pin(cell, pname)), net_to_id[nv]))
        if edges:
            devs.append((ch, edges))
    return devs, len(net_to_id)

def parse_spice_graph(spice_path, pdk_spice_files, top_name="chip_top"):
    """Parse subckt pin orders from PDK SPICE + chip_top.spice (custom macros) + X-instances."""
    pin_order = {}
    for sp in list(pdk_spice_files) + [spice_path]:
        if not os.path.exists(sp): continue
        lines = open(sp).read().splitlines()
        i = 0
        while i < len(lines):
            s = lines[i].strip()
            if s.lower().startswith(".subckt "):
                full = s
                while i + 1 < len(lines) and lines[i + 1].lstrip().startswith("+"):
                    i += 1
                    full += " " + lines[i].lstrip()[1:].strip()
                toks = full.split()
                pin_order[toks[1]] = toks[2:]
            i += 1

    # Parse top-level X-instances from Magic extracted SPICE
    lines = open(spice_path).read().splitlines()
    in_top = False
    top_hdr = f".subckt {top_name.lower()}"
    devs = []
    net_to_id = {}
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        sl = s.lower()
        if sl == top_hdr or sl.startswith(top_hdr + " "):
            in_top = True
            i += 1
            continue
        if in_top and s.lower().startswith(".ends"):
            break
        if in_top and s.startswith("X"):
            full = s
            while i + 1 < len(lines) and lines[i + 1].lstrip().startswith("+"):
                i += 1
                full += " " + lines[i].lstrip()[1:].strip()
            toks = full.split()
            cell = toks[-1]
            nets = toks[1:-1]
            if not is_skipped(cell):
                pnames = pin_order.get(cell, [f"P{k}" for k in range(len(nets))])
                ch = fnv1a_64(cell)
                edges = []
                for pn, nv in zip(pnames, nets):
                    if pn in PWR_NETS or nv in PWR_NETS: continue
                    if nv not in net_to_id: net_to_id[nv] = len(net_to_id)
                    edges.append((fnv1a_64(canonical_pin(cell, pn)), net_to_id[nv]))
                if edges:
                    devs.append((ch, edges))
        i += 1
    return devs, len(net_to_id)

def build_bipartite_csr(devs, num_nets):
    """Strip degree-1 floating/unconnected dummy nets (exact Netgen rule) and build CSR."""
    deg = [0] * num_nets
    for _, edges in devs:
        for _, nid in edges: deg[nid] += 1
    remap = {}
    for nid in range(num_nets):
        if deg[nid] >= 2: remap[nid] = len(remap)
    kept_nets = len(remap)
    nd = len(devs)
    nv = nd + kept_nets
    adj = [[] for _ in range(nv)]
    init_c = [0] * nv
    for d_id, (ch, edges) in enumerate(devs):
        init_c[d_id] = ch
        for ph, nid in edges:
            if nid not in remap: continue
            v_net = nd + remap[nid]
            adj[d_id].append((v_net, ph))
            adj[v_net].append((d_id, ph))
    for nid in range(kept_nets):
        v = nd + nid
        init_c[v] = (0x517cc1b727220a95 ^ (len(adj[v]) * 0x9e3779b97f4a7c15)) & 0xFFFFFFFFFFFFFFFF
    off = [0] * (nv + 1)
    nbr = []
    elbl = []
    for u in range(nv):
        off[u] = len(nbr)
        for v, ph in adj[u]:
            nbr.append(v); elbl.append(ph)
    off[nv] = len(nbr)
    return nd, kept_nets, init_c, off, nbr, elbl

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
        print("Usage: extract_lvs_graphs.py <final_dir> <pdk_dir> <out_bin> [--top CELL] [--extra-spice FILE]...")
        sys.exit(1)
    final_dir, pdk_dir, out_bin = sys.argv[1], sys.argv[2], sys.argv[3]
    top_name = "chip_top"
    extra_spices = []
    a = 4
    while a < len(sys.argv):
        if sys.argv[a] == "--top" and a + 1 < len(sys.argv):
            top_name = sys.argv[a + 1]; a += 2
        elif sys.argv[a] == "--extra-spice" and a + 1 < len(sys.argv):
            extra_spices.append(sys.argv[a + 1]); a += 2
        else:
            a += 1
    pdk_spices = [
        os.path.join(pdk_dir, "libs.ref/gf180mcu_fd_sc_mcu7t5v0/spice/gf180mcu_fd_sc_mcu7t5v0.spice"),
        os.path.join(pdk_dir, "libs.ref/gf180mcu_fd_io/spice/gf180mcu_fd_io.spice"),
        os.path.join(pdk_dir, "libs.ref/sky130_fd_sc_hd/spice/sky130_fd_sc_hd.spice"),
        os.path.join(pdk_dir, "libs.ref/sky130_fd_io/spice/sky130_fd_io.spice"),
    ] + extra_spices
    nl_devs, nl_nets = parse_verilog_graph(os.path.join(final_dir, f"nl/{top_name}.nl.v"))
    sp_devs, sp_nets = parse_spice_graph(os.path.join(final_dir, f"spice/{top_name}.spice"), pdk_spices, top_name=top_name)
    print(f"[LVS-Extract] Schematic (Verilog): {len(nl_devs)} active cells, {nl_nets} signal nets")
    print(f"[LVS-Extract] Layout    (SPICE):   {len(sp_devs)} active cells, {sp_nets} signal nets")
    g1 = build_bipartite_csr(nl_devs, nl_nets)
    g2 = build_bipartite_csr(sp_devs, sp_nets)
    with open(out_bin, "wb") as f:
        f.write(b"IGLVS001")
        write_graph(f, *g1)
        write_graph(f, *g2)
    print(f"[LVS-Extract] Wrote {out_bin} ({os.path.getsize(out_bin)/1e6:.2f} MB)")

if __name__ == "__main__":
    main()
