#!/usr/bin/env python3
"""
IronGPU-LVS (Transistor-Level MOSFET Extractor) — Independently flattens
Schematic (Verilog + PDK SPICE) and Layout (extracted Magic SPICE) down to
4-terminal (D, G, S, B) MOSFETs with exact (model, W_nm, L_nm, m*nf) expansion,
pinned external top-level ports + supply rails, and Netgen-exact D<->S symmetry!

Hardened soundness guarantees (Round 2 3-Engine Audited):
  - Two-pass hierarchical SPICE parser with recursive nested X-subcircuit expansion.
  - NEVER silently substitutes PDK bodies when a layout .SUBCKT has an empty body.
  - Parses m= and nf= device multipliers (expanding parallel fingers faithfully).
  - Rejects unexpected passive/short elements (R/C/D) and unknown/mismatched cells.
  - Pins BOTH declared external top-level ports AND supply rails (catches port swaps!).
  - Resolves Verilog `assign a = b;` net aliases and fails closed on omitted cell pins.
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
    "gf180mcu_fd_io__fill",
    "gf180mcu_fd_io__cor",
    "gf180mcu_fd_io__brk",
)
# Active IO pads & shuttle IP blocks are NEVER dropped: they are emitted as typed MACRO:<cell>
# devices with role-labeled PIN:<port> edges so swapped pads or broken pad wiring ALWAYS fail LVS!
MACRO_PREFIXES = (
    "gf180mcu_fd_io__",
    "gf180mcu_ws_ip__",
    "ironse03_",
)
PINNED_RAILS = {"VDD", "VSS", "VNW", "VPW", "DVDD", "DVSS"}


def fnv1a_64(s):
    h = 0xcbf29ce484222325
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def is_skipped(cell):
    return any(cell.startswith(p) for p in SKIP_PREFIXES)


def is_macro(cell):
    return (not is_skipped(cell)) and any(cell.startswith(p) for p in MACRO_PREFIXES)


def parse_spice_nm(v):
    v = v.strip().lower()
    for suf, scale in (("um", 1e3), ("nm", 1.0), ("mm", 1e6), ("pm", 1e-3),
                       ("u", 1e3), ("n", 1.0), ("m", 1e6), ("p", 1e-3)):
        if v.endswith(suf):
            return int(round(float(v[:-len(suf)]) * scale))
    return int(round(float(v) * 1e9))


def _read_joined_spice_lines(spice_path):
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
    # Normalize spaces around '=' (e.g. "m = 2", "w = 0.71u") so key=val tokens parse cleanly!
    return [re.sub(r"\s*=\s*", "=", ln) for ln in lines]


def _extract_x_mult(toks):
    mult = 1
    nf = 1
    for t in toks[1:]:
        if "=" not in t:
            continue
        k, val = t.split("=", 1)
        kl = k.lower()
        if kl == "m":
            mult = max(1, int(round(float(val))))
        elif kl == "nf":
            nf = max(1, int(round(float(val))))
    return mult * nf


def _is_fet_model(model):
    ml = model.lower()
    return ("fet" in ml or "nmos" in ml or "pmos" in ml)


def _parse_fet_line(toks, require_dims=True):
    """Parse an M... or GF180MCU X... FET line -> (model, w_nm, l_nm, mult, d, g, s, b) or None."""
    if len(toks) < 6:
        return None
    d, g, sr, b, model = toks[1], toks[2], toks[3], toks[4], toks[5]
    w_nm = l_nm = 0
    mult = 1
    nf = 1
    has_kv = False
    for t in toks[6:]:
        if "=" not in t:
            continue
        has_kv = True
        k, val = t.split("=", 1)
        kl = k.lower()
        if kl == "w":
            w_nm = parse_spice_nm(val)
        elif kl == "l":
            l_nm = parse_spice_nm(val)
        elif kl == "m":
            mult = max(1, int(round(float(val))))
        elif kl == "nf":
            nf = max(1, int(round(float(val))))
    if toks[0].upper().startswith("X") and not (_is_fet_model(model) and has_kv):
        return None
    if require_dims and (w_nm <= 0 or l_nm <= 0):
        raise ValueError(f"Invalid or zero MOSFET dimensions in line: {' '.join(toks)}")
    return (model.lower(), w_nm, l_nm, mult * nf, d, g, sr, b)


def parse_pdk_mosfets(spice_path):
    """Parse PDK .SUBCKT -> {name: (ports, fets, nested_x)}."""
    subckts = {}
    cur_name = None
    cur_ports = []
    cur_fets = []
    cur_x = []
    for s in _read_joined_spice_lines(spice_path):
        up = s.upper()
        if up.startswith(".SUBCKT "):
            toks = s.split()
            cur_name = toks[1]
            cur_ports = toks[2:]
            cur_fets = []
            cur_x = []
        elif up.startswith(".ENDS"):
            if cur_name:
                subckts[cur_name] = (cur_ports, cur_fets, cur_x)
            cur_name = None
        elif cur_name:
            toks = s.split()
            if up.startswith("M"):
                cur_fets.append(_parse_fet_line(toks, require_dims=True))
            elif up.startswith("X"):
                fet = _parse_fet_line(toks, require_dims=False)
                if fet is not None:
                    cur_fets.append(fet)
                else:
                    # Nested subcircuit call inside PDK cell (preserve m=/nf= multiplicity!)
                    pos_toks = [t for t in toks[1:] if "=" not in t]
                    if len(pos_toks) >= 2:
                        cur_x.append((pos_toks[-1], pos_toks[:-1], _extract_x_mult(toks)))
    return subckts


def parse_layout_spice(spice_path, pdk_subckts, top_name="chip_top", allow_pdk_fallback=False):
    """
    Two-pass hierarchical layout SPICE parser:
      - Collects ALL .SUBCKT definitions first (ordering-independent).
      - NEVER silently substitutes PDK bodies when a layout .SUBCKT exists with an empty body.
      - Rejects unexpected passive/short elements (R/C/D) instead of silently dropping them.
      - Captures direct top-level M/X-FET devices, top-level external ports, and nested X calls.
    """
    raw_subckts = {}
    cur_name = None
    cur_ports = []
    cur_lines = []

    for s in _read_joined_spice_lines(spice_path):
        up = s.upper()
        if up.startswith(".SUBCKT "):
            toks = s.split()
            cur_name = toks[1]
            cur_ports = toks[2:]
            cur_lines = []
        elif up.startswith(".ENDS"):
            if cur_name is not None:
                raw_subckts[cur_name] = (cur_ports, cur_lines)
            cur_name = None
        elif cur_name is not None:
            if not up.startswith("."):
                cur_lines.append(s)

    if top_name not in raw_subckts:
        raise ValueError(f"Top subcircuit '{top_name}' not found in {spice_path}")

    layout_subckts = {}
    for cname, (cports, clines) in raw_subckts.items():
        if cname == top_name:
            continue
        cfets = []
        cx = []
        for s in clines:
            up = s.upper()
            toks = s.split()
            if up.startswith("M"):
                cfets.append(_parse_fet_line(toks, require_dims=True))
            elif up.startswith("X"):
                fet = _parse_fet_line(toks, require_dims=False)
                if fet is not None:
                    if fet[1] <= 0 or fet[2] <= 0:
                        raise ValueError(f"Zero-dimension X-FET in layout subckt '{cname}': {s}")
                    cfets.append(fet)
                else:
                    pos_toks = [t for t in toks[1:] if "=" not in t]
                    if len(pos_toks) < 2:
                        raise ValueError(f"Malformed X instance in layout subckt '{cname}': {s}")
                    cx.append((pos_toks[-1], pos_toks[:-1], _extract_x_mult(toks)))
            elif up[0] in ("R", "C", "D", "L", "Q", "J", "V", "I"):
                raise ValueError(f"Unsupported layout element in '{cname}' (cannot silently drop): {s}")
        layout_subckts[cname] = (cports, cfets, cx)

    # Effective subcircuit map: layout definitions ALWAYS take precedence (even if empty!).
    # Strictly respect allow_pdk_fallback=False: NEVER fall back to PDK bodies when disabled!
    eff_subckts = dict(pdk_subckts) if allow_pdk_fallback else {}
    for cname, entry in layout_subckts.items():
        eff_subckts[cname] = entry

    top_ports, top_lines = raw_subckts[top_name]
    top_insts = []
    top_fets = []
    for s in top_lines:
        up = s.upper()
        toks = s.split()
        if up.startswith("M"):
            top_fets.append(_parse_fet_line(toks, require_dims=True))
        elif up.startswith("X"):
            fet = _parse_fet_line(toks, require_dims=False)
            if fet is not None:
                if fet[1] <= 0 or fet[2] <= 0:
                    raise ValueError(f"Zero-dimension top-level X-FET: {s}")
                top_fets.append(fet)
            else:
                pos_toks = [t for t in toks[1:] if "=" not in t]
                if len(pos_toks) == 1:
                    cell = pos_toks[0]
                    if is_skipped(cell) or (cell in eff_subckts and len(eff_subckts[cell][0]) == 0):
                        continue
                    raise ValueError(f"Malformed top-level X instance: {s}")
                if len(pos_toks) < 2:
                    raise ValueError(f"Malformed top-level X instance: {s}")
                cell = pos_toks[-1]
                nets = pos_toks[:-1]
                xmult = _extract_x_mult(toks)
                if is_skipped(cell):
                    continue
                if cell not in eff_subckts:
                    raise ValueError(f"Unknown layout subcircuit '{cell}' (fail-closed)")
                ports = eff_subckts[cell][0]
                if len(ports) != len(nets):
                    raise ValueError(f"Pin-count mismatch for '{cell}': expected {len(ports)}, got {len(nets)}")
                top_insts.append((cell, dict(zip(ports, nets)), xmult))
        elif up[0] in ("R", "C", "D", "L", "Q", "J", "V", "I"):
            raise ValueError(f"Unsupported top-level layout element (cannot silently drop): {s}")

    return top_ports, top_insts, top_fets, eff_subckts


def parse_verilog_netlist(nl_path):
    """Parse Verilog module ports (including [msb:lsb] buses), `assign` net aliases, and cell instances."""
    with open(nl_path) as f:
        text = f.read()
    # Strip // comments, /* */ comments, and Verilog (* attributes *)
    text = re.sub(r"//.*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"\(\*.*?\*\)", "", text, flags=re.S)

    # Parse bus width declarations for input/output/inout/wire/reg (preserving exact MSB:LSB direction!)
    bus_ranges = {}
    for m_b in re.finditer(
        r"\b(?:(?:input|output|inout)\s+(?:wire\s+|reg\s+)?|wire\s+|reg\s+)\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*"
        r"([A-Za-z_\\][A-Za-z0-9_$\\]*(?:\s*,\s*(?!(?:input|output|inout|wire|reg)\b)[A-Za-z_\\][A-Za-z0-9_$\\]*)*)",
        text
    ):
        msb, lsb = int(m_b.group(1)), int(m_b.group(2))
        for nm in m_b.group(3).split(","):
            nm_s = nm.strip()
            if nm_s and "[" not in nm_s:
                bus_ranges[nm_s.split()[-1]] = (msb, lsb)

    def bus_bits(name):
        msb, lsb = bus_ranges[name]
        step = -1 if msb >= lsb else 1
        return [f"{name}[{i}]" for i in range(msb, lsb + step, step)]

    raw_ports = []
    m_mod = re.search(r"\bmodule\s+\S+\s*\((.*?)\)\s*;", text, flags=re.S)
    if m_mod:
        for tok in m_mod.group(1).split(","):
            t = tok.strip()
            if t:
                raw_ports.append(t.split()[-1])

    top_ports = []
    for p in raw_ports:
        if p in bus_ranges:
            top_ports.extend(bus_bits(p))
        else:
            top_ports.append(p)
    top_port_set = set(top_ports)

    # Union-find for `assign a = b;` aliases
    parent = {}
    def uf_find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x
    def uf_union(a, b):
        ra, rb = uf_find(a), uf_find(b)
        if ra != rb:
            # Prefer external port or pinned rail as canonical representative
            if rb in PINNED_RAILS or rb in top_port_set:
                ra, rb = rb, ra
            parent[rb] = ra

    # Parse EVERY `assign ...;` statement cleanly (IEEE 1364 MSB-to-LSB bit order; fail closed on unhandled forms!)
    for m_a in re.finditer(r"\bassign\b([^;]*);", text, flags=re.S):
        body = m_a.group(1).strip()
        if "=" not in body or "{" in body or "}" in body or "," in body:
            raise ValueError(f"Unsupported Verilog assign form (fail-closed): assign {body[:120]};")
        lhs, rhs = [x.strip() for x in body.split("=", 1)]
        if not lhs or not rhs or " " in lhs or " " in rhs or ":" in lhs or ":" in rhs:
            raise ValueError(f"Unsupported Verilog assign form (fail-closed): assign {body[:120]};")
        if rhs in ("1'b0", "0"):
            rhs = "VSS"
        elif rhs in ("1'b1", "1"):
            rhs = "VDD"
        if lhs in bus_ranges:
            lbits = bus_bits(lhs)
            if rhs in bus_ranges:
                rbits = bus_bits(rhs)
                if len(lbits) != len(rbits):
                    raise ValueError(f"Bus width mismatch in assign {lhs} = {rhs}")
                for lb, rb in zip(lbits, rbits):
                    uf_union(lb, rb)
            elif rhs in ("VSS", "VDD"):
                for lb in lbits:
                    uf_union(lb, rhs)
            else:
                raise ValueError(f"Unsupported bus assign '{lhs} = {rhs}' (fail-closed)")
        else:
            if rhs in bus_ranges:
                raise ValueError(f"Scalar-to-bus assign '{lhs} = {rhs}' (fail-closed)")
            uf_union(lhs, rhs)

    insts = []
    kw = ("module", "endmodule", "wire", "reg", "input", "output", "inout",
          "assign", "supply0", "supply1", "parameter", "localparam")
    for stmt in text.split(";"):
        s = stmt.strip()
        if not s or "(" not in s:
            continue
        first = s.split()[0]
        if first in kw or first.startswith("`"):
            continue
        # Match both plain and escaped cell/instance identifiers (`cell u1 (...)` or `\INV \u.1 (...)`)!
        m = re.match(r"(\\\S+|[A-Za-z_]\w*)\s+([^\s(]+)\s*\((.*)\)$", s, flags=re.S)
        if not m:
            raise ValueError(f"Unrecognized Verilog instance statement (fail-closed): {s[:120]}")
        cell, pins = m.group(1), m.group(3)
        if not pins.strip():
            # 0-pin physical-only marker/logo/id instance
            continue
        if not re.search(r"(?:^|[,(\s])\.[A-Za-z_]\w*\s*\(", pins):
            raise ValueError(f"Unsupported positional Verilog instance (fail-closed): {s[:120]}")
        if is_skipped(cell):
            continue
        pmap = {}
        inst_uid = len(insts)
        for pn, nn in re.findall(r"\.(\w+)\s*\(([^)]*)\)", pins):
            n_clean = nn.strip()
            pmap[pn] = uf_find(n_clean) if n_clean else f"__NC_{inst_uid}_{pn}"
        if pmap:
            insts.append((cell, pmap, 1))

    # Preserve ALL original external port names mapped to their canonical net (so `assign Z = Y;`
    # never erases port Z's external identity!)
    port_bindings = [(p, uf_find(p)) for p in top_ports]
    return port_bindings, insts


def expand_instances_to_mosfets(insts, subckts, top_fets=None, strict=True, allow_implicit_outputs=False):
    """Recursively flatten instances + top-level FETs into 4-terminal MOSFETs with m*nf expansion."""
    net_ids = {}
    net_names = []
    fets = []
    h_ds = fnv1a_64("PIN:DS")
    h_g  = fnv1a_64("PIN:G")
    h_b  = fnv1a_64("PIN:B")

    def get_net(name):
        nid = net_ids.get(name)
        if nid is None:
            nid = len(net_names)
            net_ids[name] = nid
            net_names.append(name)
        return nid

    color_cache = {}
    inst_counter = [0]

    def emit_fet(model, w_nm, l_nm, mult, d_net, g_net, s_net, b_net):
        key = (model, w_nm, l_nm)
        col = color_cache.get(key)
        if col is None:
            col = fnv1a_64(f"FET:{model}:W={w_nm}:L={l_nm}")
            color_cache[key] = col
        conns = [
            (get_net(d_net), h_ds),
            (get_net(s_net), h_ds),
            (get_net(g_net), h_g),
            (get_net(b_net), h_b),
        ]
        for _ in range(max(1, mult)):
            fets.append((col, conns))

    def emit_macro(cell, pmap, mult):
        col = fnv1a_64(f"MACRO:{cell}")
        conns = []
        for pn in sorted(pmap.keys(), key=lambda s: s.upper()):
            conns.append((get_net(pmap[pn]), fnv1a_64(f"PIN:{pn.upper()}")))
        for _ in range(max(1, mult)):
            fets.append((col, conns))

    def expand_cell(cell, pmap, stack, mult_scale=1):
        if is_macro(cell):
            emit_macro(cell, pmap, mult_scale)
            return
        if cell in stack:
            raise ValueError(f"Cyclic subcircuit reference involving '{cell}'")
        sub = subckts.get(cell)
        if sub is None:
            if strict:
                raise ValueError(f"Unknown subcircuit '{cell}' (fail-closed)")
            return
        ports, cell_fets, cell_x = sub
        # Strict pin check: every declared subckt port must be bound in pmap!
        # Optional --allow-implicit-outputs binds omitted TritonCTS clkload Z/ZN/Q/QN pins
        # to unique isolated nets (matching Netgen's implicit-pin behavior while still
        # catching any layout short or missing real net!).
        uid = inst_counter[0]
        inst_counter[0] += 1
        pmap_ci = {k.upper(): v for k, v in pmap.items()}
        if strict:
            for p in ports:
                pu = p.upper()
                if p not in pmap and pu not in pmap_ci:
                    if allow_implicit_outputs and pu in ("Z", "ZN", "Q", "QN"):
                        pmap_ci[pu] = f"__IMPL_NC_{uid}_{p}"
                    else:
                        raise ValueError(f"Unconnected required port '{p}' on instance of '{cell}'")
        port_set = set(ports)
        port_set_ci = {p.upper() for p in ports}

        def resolve(local_n):
            if local_n in pmap:
                return pmap[local_n]
            if local_n.upper() in pmap_ci:
                return pmap_ci[local_n.upper()]
            if local_n in port_set or local_n.upper() in port_set_ci:
                raise ValueError(f"Unbound port '{local_n}' in '{cell}'")
            return f"__i{uid}_{local_n}"

        for model, w_nm, l_nm, mult, d, g, sr, b in cell_fets:
            emit_fet(model, w_nm, l_nm, mult * mult_scale, resolve(d), resolve(g), resolve(sr), resolve(b))

        stack.add(cell)
        for item in cell_x:
            sub_cell, sub_nets = item[0], item[1]
            sub_mult = item[2] if len(item) >= 3 else 1
            if is_skipped(sub_cell):
                continue
            if is_macro(sub_cell):
                sub_def = subckts.get(sub_cell)
                if sub_def is None:
                    raise ValueError(f"Unknown nested macro '{sub_cell}' inside '{cell}'")
                sub_ports = sub_def[0]
                if len(sub_ports) != len(sub_nets):
                    raise ValueError(f"Nested pin-count mismatch for '{sub_cell}' inside '{cell}'")
                sub_pmap = {sp: resolve(sn) for sp, sn in zip(sub_ports, sub_nets)}
                emit_macro(sub_cell, sub_pmap, sub_mult * mult_scale)
                continue
            sub_def = subckts.get(sub_cell)
            if sub_def is None:
                raise ValueError(f"Unknown nested subcircuit '{sub_cell}' inside '{cell}'")
            sub_ports = sub_def[0]
            if len(sub_ports) != len(sub_nets):
                raise ValueError(f"Nested pin-count mismatch for '{sub_cell}' inside '{cell}'")
            sub_pmap = {sp: resolve(sn) for sp, sn in zip(sub_ports, sub_nets)}
            expand_cell(sub_cell, sub_pmap, stack, mult_scale * sub_mult)
        stack.remove(cell)

    for item in insts:
        cell, pmap = item[0], item[1]
        imult = item[2] if len(item) >= 3 else 1
        expand_cell(cell, pmap, set(), imult)

    for model, w_nm, l_nm, mult, d, g, sr, b in (top_fets or []):
        emit_fet(model, w_nm, l_nm, mult, d, g, sr, b)

    return fets, net_names


def build_csr(fets, net_names, pinned_ports=None):
    n_nets = len(net_names)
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
    # Map canonical net name -> sorted list of ALL external ports aliased onto it!
    net_to_ports = {}
    for item in (pinned_ports or ()):
        if isinstance(item, tuple):
            orig_p, canon_n = item
        else:
            orig_p, canon_n = item, item
        net_to_ports.setdefault(canon_n, set()).add(orig_p)
    for nid, nname in enumerate(net_names):
        v = nd + nid
        up = nname.upper()
        aliased_ports = sorted(net_to_ports.get(nname, ()))
        if up in PINNED_RAILS:
            non_rail_ports = [p for p in aliased_ports if p.upper() not in PINNED_RAILS]
            if non_rail_ports:
                init_c[v] = fnv1a_64(f"RAIL:{up}:PORTS:{'|'.join(non_rail_ports)}")
            else:
                init_c[v] = fnv1a_64(f"RAIL:{up}")
        elif aliased_ports:
            init_c[v] = fnv1a_64(f"PORT:{'|'.join(aliased_ports)}")
        else:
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
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    allow_impl_out = "--allow-implicit-outputs" in flags
    if len(args) < 3:
        print("Usage: extract_lvs_mosfet.py <final_dir> <pdk_dir> <out_bin> [--allow-implicit-outputs]")
        sys.exit(1)
    final_dir, pdk_dir, out_bin = args[0], args[1], args[2]
    sc_spice = os.path.join(pdk_dir, "libs.ref/gf180mcu_fd_sc_mcu7t5v0/spice/gf180mcu_fd_sc_mcu7t5v0.spice")
    pdk_subckts = parse_pdk_mosfets(sc_spice)
    print(f"[Xtor-LVS] Loaded {len(pdk_subckts)} GF180MCU transistor-level subcircuits")

    # Prefer powered netlist (pnl/chip_top.pnl.v) when available; fall back to nl/chip_top.nl.v
    pnl_path = os.path.join(final_dir, "pnl/chip_top.pnl.v")
    nl_path = pnl_path if os.path.isfile(pnl_path) else os.path.join(final_dir, "nl/chip_top.nl.v")

    v_ports, v_insts = parse_verilog_netlist(nl_path)
    s_ports, s_insts, s_top_fets, lay_subckts = parse_layout_spice(
        os.path.join(final_dir, "spice/chip_top.spice"), pdk_subckts
    )
    v_fets, v_nets = expand_instances_to_mosfets(v_insts, pdk_subckts, strict=True, allow_implicit_outputs=allow_impl_out)
    s_fets, s_nets = expand_instances_to_mosfets(s_insts, lay_subckts, top_fets=s_top_fets, strict=True)
    print(f"[Xtor-LVS] Schematic (4-term MOSFETs): {len(v_fets):,} transistors, {len(v_nets):,} nets ({len(v_ports)} ports)")
    print(f"[Xtor-LVS] Layout    (4-term MOSFETs): {len(s_fets):,} transistors, {len(s_nets):,} nets ({len(s_ports)} ports)")

    g1 = build_csr(v_fets, v_nets, pinned_ports=v_ports)
    g2 = build_csr(s_fets, s_nets, pinned_ports=s_ports)
    with open(out_bin, "wb") as f:
        f.write(b"IGLVS001")
        write_graph(f, *g1)
        write_graph(f, *g2)
    print(f"[Xtor-LVS] Wrote {out_bin} ({os.path.getsize(out_bin)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
