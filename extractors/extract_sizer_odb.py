#!/usr/bin/env python3
"""
IronGPU-Sizer: OpenROAD ODB + 6-Corner Liberty NLDM + SPEF Extractor
====================================================================
Extracts a complete 6-corner NLDM timing & gate-sizing graph (`IGSZ0001`)
from any OpenROAD `.odb` + optional SPEF + GF180MCU `.lib` files for
`build/irongpu_sizer` (native AMD ROCm/HIP & NVIDIA CUDA 6-corner GPU sizer).

Usage:
    openroad -python -exit extractors/extract_sizer_odb.py \
        <in.odb> <pdk_lib_dir> <out.igsz> \
        [--spef <max.spef>] [--clk-ns 80.0] [--max-slew 6.5] \
        [--dont-touch-rx '<regex>']
"""

import argparse
import collections
import json
import math
import os
import re
import struct
import sys
import time
import odb

CORNERS_GF180 = [
    ("nom_tt_025C_3v30", "gf180mcu_fd_sc_mcu7t5v0__tt_025C_3v30.lib"),
    ("max_ss_125C_3v00", "gf180mcu_fd_sc_mcu7t5v0__ss_125C_3v00.lib"),
    ("min_ff_n40C_3v60", "gf180mcu_fd_sc_mcu7t5v0__ff_n40C_3v60.lib"),
    ("nom_tt_025C_5v00", "gf180mcu_fd_sc_mcu7t5v0__tt_025C_5v00.lib"),
    ("max_ss_125C_4v50", "gf180mcu_fd_sc_mcu7t5v0__ss_125C_4v50.lib"),
    ("min_ff_n40C_5v50", "gf180mcu_fd_sc_mcu7t5v0__ff_n40C_5v50.lib"),
]
CORNERS_SKY130 = [
    ("nom_tt_025C_1v80", "sky130_fd_sc_hd__tt_025C_1v80.lib"),
    ("max_ss_100C_1v60", "sky130_fd_sc_hd__ss_100C_1v60.lib"),
    ("min_ff_n40C_1v95", "sky130_fd_sc_hd__ff_n40C_1v95.lib"),
    ("nom_tt_100C_1v80", "sky130_fd_sc_hd__tt_100C_1v80.lib"),
    ("max_ss_n40C_1v60", "sky130_fd_sc_hd__ss_n40C_1v60.lib"),
    ("min_ff_100C_1v95", "sky130_fd_sc_hd__ff_100C_1v95.lib"),
]
CORNERS = CORNERS_GF180

MAX_FANIN = 6
N_LUT = 10
COMB_OUT_PINS = ("Z", "ZN", "CO", "S", "X", "Y", "COUT", "SUM")
FF_PREFIXES = (
    "dffq", "dffnq", "dffrnq", "dffsnq", "dffrsnq",
    "dfxtp", "dfrtp", "dfstp", "dfbbp", "dfrbp", "dfsbp", "dfxbp",
    "sdfxtp", "sdfrtp", "sdfstp", "sdfbbp", "sdfrbp", "sdfsbp",
)
PASSIVE_KEYS = (
    "filltie", "fillcap", "fill_", "endcap", "antenna", "tieh", "tiel",
    "conb", "decap", "tapvpwrvgnd", "diode",
    "fd_io__", "ws_ip__", "ironse03_", "ironse04_",
)
UNRESIZABLE_BASES = ("dly", "icgtp", "icgtn", "dlclkp", "latq", "addf", "addh", "fa", "ha")


def _extract_brace_block(txt, start_brace):
    depth = 0
    i = start_brace
    n = len(txt)
    while i < n:
        c = txt[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return n - 1


def _parse_num_list(s):
    return [float(x) for x in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", s)]


def _resample_1d(src, n_out):
    if not src:
        return [0.0] * n_out
    if len(src) == n_out:
        return list(src)
    if len(src) == 1:
        return [src[0]] * n_out
    out = []
    m = len(src) - 1
    for i in range(n_out):
        pos = i * m / (n_out - 1)
        lo = int(math.floor(pos))
        hi = min(m, lo + 1)
        t = pos - lo
        out.append(src[lo] * (1.0 - t) + src[hi] * t)
    return out


def _resample_2d(vals, r_in, c_in, n_out):
    if not vals or r_in <= 0 or c_in <= 0:
        return [0.0] * (n_out * n_out)
    if r_in == n_out and c_in == n_out and len(vals) >= n_out * n_out:
        return list(vals[: n_out * n_out])
    # Pad/clamp
    grid = []
    for r in range(r_in):
        row = vals[r * c_in : (r + 1) * c_in]
        if len(row) < c_in:
            row = row + [row[-1] if row else 0.0] * (c_in - len(row))
        grid.append(_resample_1d(row, n_out))
    out = []
    rm = max(1, r_in - 1)
    for ro in range(n_out):
        pos = ro * (r_in - 1) / (n_out - 1) if r_in > 1 else 0.0
        lo = int(math.floor(pos))
        hi = min(r_in - 1, lo + 1)
        t = pos - lo
        for co in range(n_out):
            out.append(grid[lo][co] * (1.0 - t) + grid[hi][co] * t)
    return out


def parse_liberty_file(lib_path):
    """Fast Liberty NLDM parser for gf180mcu_fd_sc_mcu7t5v0 standard cells."""
    txt = open(lib_path, "r").read()
    cells = {}
    re_cell = re.compile(r"\bcell\s*\(\s*\"?([A-Za-z0-9_]+)\"?\s*\)\s*\{")
    re_area = re.compile(r"\barea\s*:\s*([-+]?[0-9.eE+-]+)\s*;")
    re_pin = re.compile(r"\bpin\s*\(\s*\"?([A-Za-z0-9_]+)\"?\s*\)\s*\{")
    re_dir = re.compile(r"\bdirection\s*:\s*\"?(\w+)\"?\s*;")
    re_cap = re.compile(r"\bcapacitance\s*:\s*([-+]?[0-9.eE+-]+)\s*;")
    re_maxcap = re.compile(r"\bmax_capacitance\s*:\s*([-+]?[0-9.eE+-]+)\s*;")
    re_timing = re.compile(r"\btiming\s*\(\s*\)\s*\{")
    re_relpin = re.compile(r"\brelated_pin\s*:\s*\"([^\"]+)\"\s*;")
    re_ttype = re.compile(r"\btiming_type\s*:\s*\"?(\w+)\"?\s*;")
    re_tbl = re.compile(
        r"\b(cell_rise|cell_fall|rise_transition|fall_transition|rise_constraint|fall_constraint)\s*\([^)]*\)\s*\{"
    )
    re_idx1 = re.compile(r"\bindex_1\s*\(([^)]+)\)")
    re_idx2 = re.compile(r"\bindex_2\s*\(([^)]+)\)")
    re_vals = re.compile(r"\bvalues\s*\((.*?)\)\s*;", re.S)

    pos = 0
    while True:
        m = re_cell.search(txt, pos)
        if not m:
            break
        cname = m.group(1)
        end = _extract_brace_block(txt, m.end() - 1)
        pos = end + 1
        if any(k in cname for k in ("fill", "endcap", "antenna", "tieh", "tiel")):
            continue
        body = txt[m.end() : end]
        ma = re_area.search(body)
        area = float(ma.group(1)) if ma else 10.0

        in_pins = {}
        max_cap = 0.5
        idx1 = None
        idx2 = None
        dmax = None
        dmin = None
        smax = None
        setup_ns = 0.35
        hold_ns = 0.05

        ppos = 0
        while True:
            pm = re_pin.search(body, ppos)
            if not pm:
                break
            pname = pm.group(1)
            pend = _extract_brace_block(body, pm.end() - 1)
            ppos = pend + 1
            pbody = body[pm.end() : pend]
            md = re_dir.search(pbody)
            pdir = md.group(1) if md else "input"
            if pdir == "input":
                mc = re_cap.search(pbody)
                if mc:
                    in_pins[pname] = float(mc.group(1))
                # Parse setup/hold constraints on FF D pin
                if pname == "D":
                    tpos = 0
                    while True:
                        tm = re_timing.search(pbody, tpos)
                        if not tm:
                            break
                        tend = _extract_brace_block(pbody, tm.end() - 1)
                        tpos = tend + 1
                        tbody = pbody[tm.end() : tend]
                        mtt = re_ttype.search(tbody)
                        tt = mtt.group(1) if mtt else ""
                        if "setup" in tt or "hold" in tt:
                            for tbm in re_tbl.finditer(tbody):
                                tb_end = _extract_brace_block(tbody, tbm.end() - 1)
                                tb_body = tbody[tbm.end() : tb_end]
                                mv = re_vals.search(tb_body)
                                if mv:
                                    vs = _parse_num_list(mv.group(1))
                                    if vs:
                                        # Mid-slew representative value (conservative 75th percentile)
                                        vs_s = sorted(vs)
                                        val = vs_s[int(0.75 * (len(vs_s) - 1))]
                                        if "setup" in tt:
                                            setup_ns = max(setup_ns, val)
                                        else:
                                            hold_ns = max(hold_ns, val)
            elif pdir == "output" and pname in ("Z", "ZN", "Q", "QN", "CO", "S", "X", "Y", "COUT", "SUM"):
                mmc = re_maxcap.search(pbody)
                if mmc:
                    max_cap = float(mmc.group(1))
                tpos = 0
                while True:
                    tm = re_timing.search(pbody, tpos)
                    if not tm:
                        break
                    tend = _extract_brace_block(pbody, tm.end() - 1)
                    tpos = tend + 1
                    tbody = pbody[tm.end() : tend]
                    mrel = re_relpin.search(tbody)
                    rpin = mrel.group(1) if mrel else ""
                    # Skip async set/reset arcs on FFs (only CLK -> Q matters for synchronous paths)
                    if pname in ("Q", "QN") and rpin not in ("CLK", "CLKN"):
                        continue
                    for tbm in re_tbl.finditer(tbody):
                        tname = tbm.group(1)
                        if tname not in ("cell_rise", "cell_fall", "rise_transition", "fall_transition"):
                            continue
                        tb_end = _extract_brace_block(tbody, tbm.end() - 1)
                        tb_body = tbody[tbm.end() : tb_end]
                        mi1 = re_idx1.search(tb_body)
                        mi2 = re_idx2.search(tb_body)
                        mv = re_vals.search(tb_body)
                        if not (mi1 and mi2 and mv):
                            continue
                        i1 = _parse_num_list(mi1.group(1))
                        i2 = _parse_num_list(mi2.group(1))
                        vs = _parse_num_list(mv.group(1))
                        if len(i1) < 2 or len(i2) < 2 or len(vs) < len(i1) * len(i2):
                            continue
                        r_i1 = _resample_1d(i1, N_LUT)
                        r_i2 = _resample_1d(i2, N_LUT)
                        r_vs = _resample_2d(vs, len(i1), len(i2), N_LUT)
                        if idx1 is None:
                            idx1 = r_i1
                            idx2 = r_i2
                        if tname in ("cell_rise", "cell_fall"):
                            if dmax is None:
                                dmax = list(r_vs)
                                dmin = list(r_vs)
                            else:
                                for k in range(N_LUT * N_LUT):
                                    if r_vs[k] > dmax[k]:
                                        dmax[k] = r_vs[k]
                                    if r_vs[k] < dmin[k]:
                                        dmin[k] = r_vs[k]
                        else:
                            if smax is None:
                                smax = list(r_vs)
                            else:
                                for k in range(N_LUT * N_LUT):
                                    if r_vs[k] > smax[k]:
                                        smax[k] = r_vs[k]

        if idx1 is None:
            idx1 = [0.02 + 1.5 * k for k in range(N_LUT)]
            idx2 = [0.001 + 0.05 * k for k in range(N_LUT)]
            dmax = [0.25] * (N_LUT * N_LUT)
            dmin = [0.10] * (N_LUT * N_LUT)
            smax = [0.30] * (N_LUT * N_LUT)
        if smax is None:
            smax = [max(0.1, x * 1.1) for x in dmax]

        cells[cname] = {
            "area": area,
            "max_cap": max_cap,
            "in_pins": in_pins,
            "idx1": idx1,
            "idx2": idx2,
            "dmax": dmax,
            "dmin": dmin,
            "smax": smax,
            "setup": setup_ns,
            "hold": hold_ns,
        }
    return cells


def parse_spef_net_rc(spef_path):
    """Fast single-pass SPEF parser returning net_name -> (C_wire_pF, R_wire_kOhm)."""
    net_c = {}
    net_r = {}
    if not spef_path or not os.path.exists(spef_path):
        return net_c, net_r
    name_map = {}
    c_scale = 1.0  # to pF
    r_scale = 1.0  # to kOhm
    mode = 0  # 1=namemap, 2=cap, 3=res
    cur_net = None
    cur_r = 0.0

    with open(spef_path, "r") as f:
        for line in f:
            ls = line.strip()
            if not ls or ls.startswith("//"):
                continue
            if ls.startswith("*C_UNIT"):
                if "FF" in ls.upper():
                    c_scale = 1e-3
                elif "PF" in ls.upper():
                    c_scale = 1.0
            elif ls.startswith("*R_UNIT"):
                if "KOHM" in ls.upper():
                    r_scale = 1.0
                elif "OHM" in ls.upper():
                    r_scale = 1e-3
            elif ls.startswith("*NAME_MAP"):
                mode = 1
            elif ls.startswith("*D_NET "):
                if cur_net is not None:
                    net_r[cur_net] = cur_r
                parts = ls.split()
                raw = parts[1]
                cur_net = name_map.get(raw, raw)
                net_c[cur_net] = float(parts[2]) * c_scale
                cur_r = 0.0
                mode = 0
            elif ls.startswith("*END"):
                if cur_net is not None:
                    net_r[cur_net] = cur_r
                    cur_net = None
                mode = 0
            elif ls.startswith("*RES"):
                mode = 3
            elif ls.startswith("*CAP") or ls.startswith("*CONN"):
                mode = 2
            elif mode == 1 and ls.startswith("*"):
                sp = ls.split(None, 1)
                if len(sp) == 2:
                    name_map[sp[0]] = sp[1].replace("\\[", "[").replace("\\]", "]")
            elif mode == 3 and cur_net is not None:
                parts = ls.split()
                if len(parts) >= 4:
                    try:
                        cur_r += float(parts[3]) * r_scale
                    except ValueError:
                        pass
    if cur_net is not None:
        net_r[cur_net] = cur_r
    return net_c, net_r


def _eval_nldm_py(cd, slew_in, cap_load, field="dmax"):
    idx1 = cd["idx1"]
    idx2 = cd["idx2"]
    vals = cd[field]
    s = max(slew_in, idx1[0])
    c = max(cap_load, idx2[0])
    i = 0
    for k in range(N_LUT - 2):
        if s >= idx1[k + 1]:
            i = k + 1
    j = 0
    for k in range(N_LUT - 2):
        if c >= idx2[k + 1]:
            j = k + 1
    ds = idx1[i + 1] - idx1[i]
    dc = idx2[j + 1] - idx2[j]
    ts = max(0.0, min(4.0, (s - idx1[i]) / ds if ds > 1e-9 else 0.0))
    tc = max(0.0, min(6.0, (c - idx2[j]) / dc if dc > 1e-9 else 0.0))
    v00 = vals[i * N_LUT + j]
    v01 = vals[i * N_LUT + j + 1]
    v10 = vals[(i + 1) * N_LUT + j]
    v11 = vals[(i + 1) * N_LUT + j + 1]
    v0 = v00 + tc * (v01 - v00)
    v1 = v10 + tc * (v11 - v10)
    return max(0.005, v0 + ts * (v1 - v0))


def cell_family_and_drive(mname):
    if "__" not in mname:
        return None, 0
    suffix = mname.split("__", 1)[1]
    m = re.match(r"^([a-z0-9]+)_(\d+)$", suffix)
    if not m:
        return None, 0
    return m.group(1), int(m.group(2))


def extract_sizer_from_db(
    db,
    lib_dir,
    out_igsz,
    spef_path=None,
    clk_ns=80.0,
    max_slew=6.5,
    dont_touch_rx=r".*(u_ro_inv|u_puf.*u_inv|u_puf.*\.n\[).*",
):
    class _Args:
        pass
    a = _Args()
    a.odb_in = None
    a.lib_dir = lib_dir
    a.out_igsz = out_igsz
    a.spef = spef_path
    a.clk_ns = clk_ns
    a.max_slew = max_slew
    a.dont_touch_rx = dont_touch_rx
    return _run_extract(a, db=db)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("odb_in")
    ap.add_argument("lib_dir")
    ap.add_argument("out_igsz")
    ap.add_argument("--spef", default=None)
    ap.add_argument("--clk-ns", type=float, default=80.0)
    ap.add_argument("--max-slew", type=float, default=6.5)
    ap.add_argument("--dont-touch-rx", default=r".*(u_ro_inv|u_puf.*u_inv|u_puf.*\.n\[).*")
    args = ap.parse_args()
    return _run_extract(args, db=None)


def _run_extract(args, db=None):

    t0 = time.time()
    import hashlib, pickle
    is_sky130 = os.path.exists(os.path.join(args.lib_dir, CORNERS_SKY130[0][1]))
    active_corners = CORNERS_SKY130 if is_sky130 else CORNERS_GF180
    cache_dir = os.environ.get("IRONGPU_CACHE_DIR", "/tmp")
    os.makedirs(cache_dir, exist_ok=True)
    cache_key = hashlib.md5((os.path.abspath(args.lib_dir) + ":" + ("sky130" if is_sky130 else "gf180")).encode()).hexdigest()[:12]
    cache_path = os.path.join(cache_dir, f"irongpu_libcache_{cache_key}.pkl")
    corner_libs = None
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as cf:
                corner_libs = pickle.load(cf)
            print(f"[IronGPU-Sizer Extract] Loaded cached {len(active_corners)} {'SKY130B' if is_sky130 else 'GF180MCU'} Liberty corners ({len(corner_libs[0])} std cells) in {time.time() - t0:.2f}s")
        except Exception:
            corner_libs = None
    if corner_libs is None:
        print(f"[IronGPU-Sizer Extract] Parsing {len(active_corners)} {'SKY130B' if is_sky130 else 'GF180MCU'} Liberty corners from {args.lib_dir}...")
        corner_libs = []
        for cname, fname in active_corners:
            lp = os.path.join(args.lib_dir, fname)
            if not os.path.exists(lp):
                raise FileNotFoundError(lp)
            corner_libs.append(parse_liberty_file(lp))
        try:
            with open(cache_path, "wb") as cf:
                pickle.dump(corner_libs, cf, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            pass
        print(f"  Parsed {len(active_corners)} corners ({len(corner_libs[0])} std cells) in {time.time() - t0:.2f}s (cached -> {cache_path})")

    # Build canonical variant & drive-strength family tables
    all_masters = sorted(corner_libs[0].keys())
    var_id = {m: i for i, m in enumerate(all_masters)}
    n_variants = len(all_masters)

    fam_members = collections.defaultdict(list)
    for m in all_masters:
        base, drv = cell_family_and_drive(m)
        if base is None:
            continue
        if any(base.startswith(u) for u in UNRESIZABLE_BASES):
            continue
        # Only group variants with identical input pin sets!
        pin_sig = tuple(sorted(corner_libs[0][m]["in_pins"].keys()))
        fam_members[(base, pin_sig)].append((drv, corner_libs[0][m]["area"], m))

    fam_names = []
    fam_off = [0]
    fam_vars = []
    var_fam = [-1] * n_variants
    var_rank = [0] * n_variants
    # Reorder variants? No, keep var_id direct, store fam_var_ids table!
    fam_var_ids = []
    for (base, pin_sig), members in sorted(fam_members.items()):
        if len(members) < 2:
            continue
        members.sort(key=lambda x: (x[0], x[1]))
        fid = len(fam_names)
        fam_names.append(base)
        for rank, (_, _, m) in enumerate(members):
            vid = var_id[m]
            var_fam[vid] = fid
            var_rank[vid] = rank
            fam_var_ids.append(vid)
        fam_off.append(len(fam_var_ids))
    n_families = len(fam_names)
    print(f"  Built {n_families} resizable drive-strength families ({len(fam_var_ids)} variants)")

    # Canonical pin ordering per master (up to MAX_FANIN)
    master_in_pins = {}
    for m in all_masters:
        ps = sorted(corner_libs[0][m]["in_pins"].keys())
        master_in_pins[m] = ps[:MAX_FANIN]

    # Parse optional SPEF
    net_c_spef, net_r_spef = ({}, {})
    if args.spef:
        ts = time.time()
        net_c_spef, net_r_spef = parse_spef_net_rc(args.spef)
        print(f"  Parsed SPEF ({len(net_c_spef)} nets) in {time.time() - ts:.2f}s")

    # Load OpenROAD ODB (or reuse live resident db!)
    t1 = time.time()
    if db is None:
        db = odb.dbDatabase.create()
        odb.read_db(db, args.odb_in)
    tech = db.getTech()
    dbu = float(tech.getDbUnitsPerMicron())
    block = db.getChip().getBlock()
    raw_rx = args.dont_touch_rx
    if raw_rx:
        if raw_rx.startswith(".*"):
            raw_rx = raw_rx[2:]
        if raw_rx.endswith(".*"):
            raw_rx = raw_rx[:-2]
        dt_re = re.compile(raw_rx) if raw_rx else None
    else:
        dt_re = None

    # Classify instances: FFs vs Comb gates vs Clock Tree vs IO Pads
    ff_insts = []
    pi_insts = []
    po_insts = []
    comb_insts = []
    clk_tree_insts = {}  # out_net -> (inst, master, in_net)
    inst_info = {}  # inst_name -> dict
    net_driver = {}  # net_name -> inst_name

    # Identify clock nets (O(N) BFS — avoids O(D*N) scans over 200k+ instances!)
    clk_nets = set()
    clk_drv_in = {}
    for inst in block.getInsts():
        mname = inst.getMaster().getName()
        base, _ = cell_family_and_drive(mname)
        if base and base in FF_PREFIXES:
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

    buf4_vid = var_id.get("sky130_fd_sc_hd__buf_4" if is_sky130 else "gf180mcu_fd_sc_mcu7t5v0__buf_4", 0)
    for inst in block.getInsts():
        mname = inst.getMaster().getName()
        iname = inst.getName()
        # Capture IO pads as PI launch / PO capture pseudo-FFs (skip clk_pad & rst_pad)
        if "gf180mcu_fd_io__" in mname and ("__in_" in mname or "__bi_" in mname):
            if "clk" in iname.lower():
                continue
            y_net = None
            po_pins = []
            for it in inst.getITerms():
                net = it.getNet()
                if not net or net.isSpecial():
                    continue
                pn = it.getMTerm().getName()
                if pn == "Y":
                    y_net = net.getName()
                elif pn in ("A", "OE"):
                    po_pins.append((pn, net.getName()))
            if y_net and y_net not in clk_nets:
                pi_name = f"__PI__{iname}"
                inst_info[pi_name] = {
                    "inst": inst, "name": pi_name, "master": all_masters[buf4_vid], "vid": buf4_vid,
                    "is_ff": True, "is_pi": True, "is_po": False,
                    "out_net": y_net, "in_nets": {}, "dont_touch": 1,
                }
                net_driver[y_net] = pi_name
                pi_insts.append(pi_name)
            for pn, pnet in po_pins:
                po_name = f"__PO__{iname}__{pn}"
                inst_info[po_name] = {
                    "inst": inst, "name": po_name, "master": all_masters[buf4_vid], "vid": buf4_vid,
                    "is_ff": True, "is_pi": False, "is_po": True,
                    "out_net": None, "in_nets": {"D": pnet}, "dont_touch": 1,
                }
                po_insts.append(po_name)
            continue

        if any(k in mname for k in PASSIVE_KEYS):
            continue
        if mname not in var_id:
            continue
        base, _ = cell_family_and_drive(mname)
        is_ff = base in FF_PREFIXES if base else False
        # Record actual clock-tree buffers/inverters for exact 6-corner CTS arrival tracing!
        if not is_ff and any(
            it.getMTerm().getIoType() == "OUTPUT" and it.getNet() and it.getNet().getName() in clk_nets
            for it in inst.getITerms()
        ):
            out_n, in_n = None, None
            for it in inst.getITerms():
                if not it.getNet() or it.getNet().isSpecial():
                    continue
                if it.getMTerm().getIoType() == "OUTPUT":
                    out_n = it.getNet().getName()
                elif it.getMTerm().getIoType() == "INPUT":
                    in_n = it.getNet().getName()
            if out_n and in_n:
                clk_tree_insts[out_n] = (inst, mname, in_n)
            continue

        out_net = None
        in_nets = {}
        for it in inst.getITerms():
            net = it.getNet()
            if not net or net.isSpecial():
                continue
            pname = it.getMTerm().getName()
            io = it.getMTerm().getIoType()
            if io == "OUTPUT":
                if is_ff and pname in ("Q", "QN"):
                    if out_net is None or pname == "Q":
                        out_net = net.getName()
                elif not is_ff and pname in COMB_OUT_PINS:
                    out_net = net.getName()
            elif io == "INPUT":
                in_nets[pname] = net.getName()

        if out_net is None and not is_ff:
            continue
        is_dt = 0
        if var_fam[var_id[mname]] < 0:
            is_dt = 1
        elif dt_re and dt_re.search(iname):
            is_dt = 1
        elif inst.getPlacementStatus() in ("LOCKED", "FIRM", "COVER"):
            is_dt = 1

        rec = {
            "inst": inst,
            "name": iname,
            "master": mname,
            "vid": var_id[mname],
            "is_ff": is_ff,
            "out_net": out_net,
            "in_nets": in_nets,
            "dont_touch": is_dt,
        }
        inst_info[iname] = rec
        if out_net:
            net_driver[out_net] = iname
        if is_ff:
            ff_insts.append(iname)
        else:
            comb_insts.append(iname)

    # Topological levelization of combinational gates (Kahn's algorithm; breaks RO combinational loops cleanly)
    ff_set = set(ff_insts)
    comb_set = set(comb_insts)
    indeg = {g: 0 for g in comb_insts}
    adj = collections.defaultdict(list)
    for g in comb_insts:
        rec = inst_info[g]
        seen_src = set()
        for pn, nn in rec["in_nets"].items():
            drv = net_driver.get(nn)
            if drv and drv in comb_set and drv != g and drv not in seen_src:
                seen_src.add(drv)
                adj[drv].append(g)
                indeg[g] += 1

    levels = []
    cur = [g for g in comb_insts if indeg[g] == 0]
    visited = set()
    while cur:
        levels.append(cur)
        visited.update(cur)
        nxt = []
        for u in cur:
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    nxt.append(v)
        cur = nxt

    # Any remaining cyclic cells (e.g. RO rings) go into final level as dont_touch
    rem_cyc = [g for g in comb_insts if g not in visited]
    if rem_cyc:
        for g in rem_cyc:
            inst_info[g]["dont_touch"] = 1
        levels.append(rem_cyc)

    ordered_comb = [g for lv in levels for g in lv]
    n_real_ff = len(ff_insts)
    all_ff_nodes = ff_insts + pi_insts + po_insts
    n_ff = len(all_ff_nodes)
    n_gate = len(ordered_comb)
    n_node = n_ff + n_gate
    node_names = all_ff_nodes + ordered_comb
    name_to_node = {nm: i for i, nm in enumerate(node_names)}

    level_off = [0]
    for lv in levels:
        level_off.append(level_off[-1] + len(lv))
    n_levels = len(levels)

    # Compute per-net wire RC (from SPEF or Steiner HPWL fallback) and external load cap
    # GF180MCU M2/M3 typical: 0.00018 pF/um, 0.00022 kOhm/um (effective half-Elmore * 0.5)
    node_wire_c = [0.0] * n_node
    node_wire_r = [0.0] * n_node
    node_ext_c = [0.0] * n_node

    # Pre-index ODB nets for HPWL fallback
    odb_nets = {n.getName(): n for n in block.getNets()}
    spef_hits = 0
    for ni, nm in enumerate(node_names):
        on = inst_info[nm]["out_net"]
        if not on:
            continue
        norm_on = on.replace("\\[", "[").replace("\\]", "]")
        if norm_on in net_c_spef or on in net_c_spef:
            key = norm_on if norm_on in net_c_spef else on
            node_wire_c[ni] = net_c_spef[key]
            # Effective Elmore R for tree ~= 0.35 * total_R_sum (avoids overestimating multi-branch trees)
            node_wire_r[ni] = net_r_spef.get(key, 0.0) * 0.35
            spef_hits += 1
        else:
            dbn = odb_nets.get(on)
            if dbn:
                xs, ys = [], []
                for it in dbn.getITerms():
                    bb = it.getInst().getBBox()
                    xs.append(0.5 * (bb.xMin() + bb.xMax()) / dbu)
                    ys.append(0.5 * (bb.yMin() + bb.yMax()) / dbu)
                if xs:
                    hpwl = (max(xs) - min(xs)) + (max(ys) - min(ys))
                    n_pins = len(xs)
                    # Steiner factor ~ 1 + 0.12 * sqrt(fanout)
                    wl = hpwl * (1.0 + 0.10 * math.sqrt(max(1, n_pins - 1)))
                    node_wire_c[ni] = wl * 0.00018
                    node_wire_r[ni] = wl * 0.00010
        # Add fixed external pin caps (IO pads / macros / unmapped sinks)
        dbn = odb_nets.get(on)
        if dbn:
            for it in dbn.getITerms():
                if it.getMTerm().getIoType() != "INPUT":
                    continue
                siname = it.getInst().getName()
                if siname not in name_to_node:
                    sm = it.getInst().getMaster().getName()
                    if "fd_io__" in sm:
                        node_ext_c[ni] += 0.060
                    elif sm in corner_libs[0]:
                        node_ext_c[ni] += corner_libs[0][sm]["in_pins"].get(it.getMTerm().getName(), 0.006)
                    else:
                        node_ext_c[ni] += 0.010

    # Build inputs + fanout CSR (for BOTH comb gates and FF D pins!)
    node_var = [inst_info[nm]["vid"] for nm in node_names]
    node_dt = [inst_info[nm]["dont_touch"] for nm in node_names]
    node_n_in = [0] * n_node
    node_in_src = [-1] * (n_node * MAX_FANIN)
    node_in_pin = [0] * (n_node * MAX_FANIN)
    ff_d_src = [-1] * n_ff
    ff_d_pin = [0] * n_ff
    fanouts = [[] for _ in range(n_node)]  # driver_ni -> [(sink_ni, pin_slot)]

    for gi, gname in enumerate(ordered_comb):
        ni = n_ff + gi
        rec = inst_info[gname]
        plist = master_in_pins[rec["master"]]
        slot = 0
        for pslot, pname in enumerate(plist):
            nn = rec["in_nets"].get(pname)
            if not nn:
                continue
            drv_name = net_driver.get(nn)
            drv_ni = name_to_node.get(drv_name, -1) if drv_name else -1
            # Ignore back-edges inside RO cycles
            if drv_ni >= ni:
                drv_ni = -1
            node_in_src[ni * MAX_FANIN + slot] = drv_ni
            node_in_pin[ni * MAX_FANIN + slot] = pslot
            if drv_ni >= 0:
                fanouts[drv_ni].append((ni, pslot))
            slot += 1
            if slot >= MAX_FANIN:
                break
        node_n_in[ni] = slot

    for fi, fname in enumerate(all_ff_nodes):
        rec = inst_info[fname]
        plist = master_in_pins[rec["master"]]
        d_slot = plist.index("D") if "D" in plist else 0
        ff_d_pin[fi] = d_slot
        dn = rec["in_nets"].get("D")
        if dn:
            drv_name = net_driver.get(dn)
            drv_ni = name_to_node.get(drv_name, -1) if drv_name else -1
            ff_d_src[fi] = drv_ni
            if drv_ni >= 0:
                fanouts[drv_ni].append((fi, d_slot))

    fo_off = [0]
    fo_dst = []
    fo_pin = []
    for ni in range(n_node):
        for dst, ps in fanouts[ni]:
            fo_dst.append(dst)
            fo_pin.append(ps)
        fo_off.append(len(fo_dst))
    n_fo_edges = len(fo_dst)

    # Exact 6-corner CTS clock-tree arrival tracer + PI/PO pad timing!
    n_corners = len(CORNERS)
    # Precompute clock net loads & wire RC once
    clk_net_cap = {}
    clk_net_res = {}
    for cn in clk_nets:
        norm_cn = cn.replace("\\[", "[").replace("\\]", "]")
        wc = net_c_spef.get(norm_cn, net_c_spef.get(cn, 0.0))
        wr = net_r_spef.get(norm_cn, net_r_spef.get(cn, 0.0)) * 0.35
        dbn = odb_nets.get(cn)
        pc = 0.0
        if dbn:
            if wc == 0.0:
                xs, ys = [], []
                for it in dbn.getITerms():
                    bb = it.getInst().getBBox()
                    xs.append(0.5 * (bb.xMin() + bb.xMax()) / dbu)
                    ys.append(0.5 * (bb.yMin() + bb.yMax()) / dbu)
                if xs:
                    hpwl = (max(xs) - min(xs)) + (max(ys) - min(ys))
                    wl = hpwl * (1.0 + 0.10 * math.sqrt(max(1, len(xs) - 1)))
                    wc = wl * 0.00018
                    wr = wl * 0.00010
            for it in dbn.getITerms():
                if it.getMTerm().getIoType() == "INPUT":
                    sm = it.getInst().getMaster().getName()
                    if sm in corner_libs[0]:
                        pc += corner_libs[0][sm]["in_pins"].get(it.getMTerm().getName(), 0.008)
        clk_net_cap[cn] = wc + pc
        clk_net_res[cn] = wr

    # Pad input/output delays per corner (GF180MCU in_s / bi_24t typical across 3.0V-5.5V)
    # Corners: [tt_3v3, ss_3v0, ff_3v6, tt_5v0, ss_4v5, ff_5v5]
    pad_in_max = [2.2, 4.7, 1.3, 1.6, 3.0, 0.9]
    pad_in_min = [1.5, 2.8, 0.9, 1.1, 2.0, 0.6]
    pad_out_max = [8.5, 16.5, 5.2, 6.2, 11.2, 3.9]
    io_ext_delay = 0.20 * args.clk_ns  # 16.0 ns @ 80 ns period (matches chip_top.sdc!)

    ff_clk_min = [0.0] * (n_corners * n_ff)
    ff_clk_max = [0.0] * (n_corners * n_ff)
    ff_setup = [0.0] * (n_corners * n_ff)
    ff_hold = [0.0] * (n_corners * n_ff)
    for c in range(n_corners):
        clib = corner_libs[c]
        memo_clk = {}

        def trace_clk(cn, depth=0):
            if cn in memo_clk:
                return memo_clk[cn]
            if depth > 40 or cn not in clk_tree_insts:
                return (0.0, 0.0, 0.25)
            _, cm, in_n = clk_tree_insts[cn]
            pmin, pmax, pslew = trace_clk(in_n, depth + 1)
            cd = clib[cm]
            cl = clk_net_cap.get(cn, 0.02)
            el = clk_net_res.get(cn, 0.0) * cl
            dmx = _eval_nldm_py(cd, pslew, cl, "dmax") + el
            dmn = _eval_nldm_py(cd, pslew, cl, "dmin") + 0.5 * el
            smx = _eval_nldm_py(cd, pslew, cl, "smax")
            res = (pmin + dmn, pmax + dmx, smx)
            memo_clk[cn] = res
            return res

        buf4_d = _eval_nldm_py(clib[all_masters[buf4_vid]], 0.25, 0.05, "dmax")
        for fi, fname in enumerate(all_ff_nodes):
            rec = inst_info[fname]
            if rec.get("is_pi"):
                # PI launch: AT_max = io_ext_delay + pad_in_max, AT_min = 0.0 + pad_in_min
                ff_clk_max[c * n_ff + fi] = io_ext_delay + pad_in_max[c] - buf4_d
                ff_clk_min[c * n_ff + fi] = pad_in_min[c] - buf4_d
                ff_setup[c * n_ff + fi] = 0.0
                ff_hold[c * n_ff + fi] = -1000.0
            elif rec.get("is_po"):
                # PO capture: RT = clk_ns - io_ext_delay - pad_out_max (never triggers hold!)
                ff_clk_min[c * n_ff + fi] = -(io_ext_delay + pad_out_max[c])
                ff_clk_max[c * n_ff + fi] = 0.0
                ff_setup[c * n_ff + fi] = 0.25
                ff_hold[c * n_ff + fi] = -1000.0
            else:
                m = rec["master"]
                cnet = rec["in_nets"].get("CLK") or rec["in_nets"].get("CLKN")
                cmin, cmax, _ = trace_clk(cnet) if cnet else (0.0, 0.0, 0.25)
                # CRPR (Clock Reconvergence Pessimism Removal): shared clock spine has common latency c_nom;
                # only actual inter-FF skew + 0.15 ns clock uncertainty separates launch and capture!
                c_nom = 0.5 * (cmin + cmax)
                ff_clk_min[c * n_ff + fi] = c_nom
                ff_clk_max[c * n_ff + fi] = c_nom + 0.15
                ff_setup[c * n_ff + fi] = clib[m]["setup"] + 0.25
                ff_hold[c * n_ff + fi] = clib[m]["hold"] + 0.15

    # Pack variant tables
    var_area = [corner_libs[0][m]["area"] for m in all_masters]
    var_max_cap = [min(corner_libs[c][m]["max_cap"] for c in range(n_corners)) for m in all_masters]
    var_cin = []
    lut_idx1 = []
    lut_idx2 = []
    lut_dmax = []
    lut_dmin = []
    lut_smax = []
    for c in range(n_corners):
        clib = corner_libs[c]
        for m in all_masters:
            cd = clib[m]
            plist = master_in_pins[m]
            for s in range(MAX_FANIN):
                var_cin.append(cd["in_pins"].get(plist[s], 0.005) if s < len(plist) else 0.005)
            lut_idx1.extend(cd["idx1"])
            lut_idx2.extend(cd["idx2"])
            lut_dmax.extend(cd["dmax"])
            lut_dmin.extend(cd["dmin"])
            lut_smax.extend(cd["smax"])

    # Pack 5 hold-delay variant IDs into hdr[14..15] for IronGPU-HoldFix!
    dly_names = [
        "sky130_fd_sc_hd__buf_1",
        "sky130_fd_sc_hd__dlygate4sd1_1",
        "sky130_fd_sc_hd__dlygate4sd2_1",
        "sky130_fd_sc_hd__dlygate4sd3_1",
        "sky130_fd_sc_hd__dlymetal6s2s_1",
    ] if is_sky130 else [
        "gf180mcu_fd_sc_mcu7t5v0__buf_1",
        "gf180mcu_fd_sc_mcu7t5v0__dlya_1",
        "gf180mcu_fd_sc_mcu7t5v0__dlyb_1",
        "gf180mcu_fd_sc_mcu7t5v0__dlyc_1",
        "gf180mcu_fd_sc_mcu7t5v0__dlyd_1",
    ]
    dvids = [var_id.get(nm, 0) & 0xFF for nm in dly_names]
    pack_dly0 = dvids[0] | (dvids[1] << 8) | (dvids[2] << 16) | (dvids[3] << 24)
    pack_dly1 = dvids[4]

    # Write binary IGSZ0001
    with open(args.out_igsz, "wb") as f:
        f.write(b"IGSZ0001")
        hdr = [
            n_corners, n_variants, n_families, len(fam_var_ids),
            n_ff, n_gate, n_node, n_levels,
            MAX_FANIN, n_fo_edges, N_LUT,
            int(round(args.clk_ns * 1000.0)),
            int(round(args.max_slew * 1000.0)),
            n_real_ff, pack_dly0, pack_dly1,
        ]
        f.write(struct.pack("<16I", *hdr))
        f.write(struct.pack(f"<{n_families + 1}I", *fam_off))
        f.write(struct.pack(f"<{len(fam_var_ids)}I", *fam_var_ids))
        f.write(struct.pack(f"<{n_variants}i", *var_fam))
        f.write(struct.pack(f"<{n_variants}i", *var_rank))
        f.write(struct.pack(f"<{n_variants}f", *var_area))
        f.write(struct.pack(f"<{n_variants}f", *var_max_cap))
        f.write(struct.pack(f"<{len(var_cin)}f", *var_cin))
        f.write(struct.pack(f"<{len(lut_idx1)}f", *lut_idx1))
        f.write(struct.pack(f"<{len(lut_idx2)}f", *lut_idx2))
        f.write(struct.pack(f"<{len(lut_dmax)}f", *lut_dmax))
        f.write(struct.pack(f"<{len(lut_dmin)}f", *lut_dmin))
        f.write(struct.pack(f"<{len(lut_smax)}f", *lut_smax))

        f.write(struct.pack(f"<{n_levels + 1}I", *level_off))
        f.write(struct.pack(f"<{n_node}i", *node_var))
        f.write(bytes(node_dt))
        f.write(struct.pack(f"<{n_node}f", *node_wire_c))
        f.write(struct.pack(f"<{n_node}f", *node_wire_r))
        f.write(struct.pack(f"<{n_node}f", *node_ext_c))
        f.write(struct.pack(f"<{n_node}I", *node_n_in))
        f.write(struct.pack(f"<{len(node_in_src)}i", *node_in_src))
        f.write(bytes(node_in_pin))
        f.write(struct.pack(f"<{n_ff}i", *ff_d_src))
        f.write(bytes(ff_d_pin))
        f.write(struct.pack(f"<{len(ff_clk_min)}f", *ff_clk_min))
        f.write(struct.pack(f"<{len(ff_clk_max)}f", *ff_clk_max))
        f.write(struct.pack(f"<{len(ff_setup)}f", *ff_setup))
        f.write(struct.pack(f"<{len(ff_hold)}f", *ff_hold))
        f.write(struct.pack(f"<{n_node + 1}I", *fo_off))
        f.write(struct.pack(f"<{n_fo_edges}i", *fo_dst))
        f.write(bytes(fo_pin))

    ff_xy = []
    for fname in all_ff_nodes:
        bb = inst_info[fname]["inst"].getBBox()
        ff_xy.append([round(0.5 * (bb.xMin() + bb.xMax()) / dbu, 2), round(0.5 * (bb.yMin() + bb.yMax()) / dbu, 2)])

    meta_path = args.out_igsz + ".json"
    with open(meta_path, "w") as jf:
        json.dump({
            "dbu": dbu,
            "masters": all_masters,
            "nodes": node_names,
            "n_real_ff": n_real_ff,
            "n_ff": n_ff,
            "n_gate": n_gate,
            "ff_xy": ff_xy,
            "dly_masters": dly_names,
            "corners": [c[0] for c in active_corners],
            "clk_ns": args.clk_ns,
        }, jf)

    dt_cnt = sum(node_dt)
    print(f"[IronGPU-Sizer Extract] Done in {time.time() - t0:.2f}s -> {args.out_igsz}")
    print(f"  Nodes: {n_real_ff} FFs + {len(pi_insts)} PIs + {len(po_insts)} POs + {n_gate} Comb = {n_node} ({n_node - dt_cnt} resizable, {dt_cnt} dont_touch)")
    print(f"  CTS buffers traced: {len(clk_tree_insts)} | Levels: {n_levels} | Fanout edges: {n_fo_edges} | SPEF hits: {spef_hits}/{n_node}")


if __name__ == "__main__":
    main()
