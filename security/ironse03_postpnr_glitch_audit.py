#!/usr/bin/env python3
"""
IronGPU-GlitchAudit: Post-PnR Gate-Level Glitch-Extended 2nd-Order (d=2)
                     Share-Domain Isolation Verifier on REAL Tapeout Silicon Netlists!

Parses the REAL post-PnR GF180MCU gate-level Verilog (`chip_top.nl.v`, after Yosys synthesis,
IronGPU-Buffer, IronGPU-CTS, IronGPU-Sizer, IronGPU-HoldFix, and OpenROAD Detailed Routing!)
and traces the EXACT backwards combinational fanin cone of EVERY flip-flop and EVERY
combinational gate inside `ironse03_sha256_masked` (`u_sha`)!

Verifies under the glitch-extended probing model (where a probe on ANY gate observes ALL
inputs to its entire combinational cone back to driving flip-flops!):
  [1] Every Domain-A (`_a`) state register cone touches ONLY Domain A (+ Control/PRNG) — NEVER B or C!
  [2] Every Domain-B (`_b`) state register cone touches ONLY Domain B (+ Control/PRNG) — NEVER A or C!
  [3] Every Domain-C (`_c`) state register cone touches ONLY Domain C (+ Control/PRNG) — NEVER A or B!
  [4] Every DOM cross-domain barrier register `d0_ij` / `d1_ij` (90 FFs!) touches ONLY domains {i, j}
      (+ Control/PRNG) — NEVER the 3rd domain!
  [5] ZERO combinational gates anywhere inside `u_sha` (outside gated `unmask_en_q` output)
      combine all 3 share domains {A, B, C} in their glitch-extended cone!

If Yosys, ABC, or OpenROAD EVER broke a `dont_touch` barrier or merged two share domains
into a single standard cell (e.g., an AOI22 or MUX4), this catches the EXACT offending gate!
"""
import re
import sys
import time
from collections import defaultdict, deque

OUT_PINS_STD = {"Z", "ZN", "Q", "QN", "CO"}
FF_KEYWORDS = ("dff", "sdff", "lat")


def is_out_pin(cell_type: str, pin: str) -> bool:
    if pin in OUT_PINS_STD:
        return True
    if pin == "S" and ("addf" in cell_type.lower() or "addh" in cell_type.lower()):
        return True
    return False


def is_ff_cell(cell_type: str) -> bool:
    cl = cell_type.lower()
    return any(k in cl for k in FF_KEYWORDS)


def classify_sha_ff(q_net: str):
    """Classify a flip-flop driven net inside u_sha into its security domain."""
    # Strip leading/trailing spaces and leading backslash
    n = q_net.strip().lstrip("\\").strip()
    if ".u_sha." not in n:
        return None
    sig = n.split(".u_sha.", 1)[1]
    base = re.sub(r"\[.*$", "", sig)

    # DOM cross-domain barrier registers: d0_ij / d1_ij (i,j in 0,1,2 -> domains A,B,C)
    m = re.match(r"^d[01]_([012])([012])$", base)
    if m:
        doms = frozenset([int(m.group(1)), int(m.group(2))])
        return ("DOM", doms, sig)

    # Pure single-domain masked state registers
    # Matches: *_a, *_b, *_c, W_a, W_b, W_c, h0_a..h7_c, a_a..h_c, ks_g_a..c, ks_p_a..c, etc.
    if base.endswith("_a") or re.match(r"^[a-h]_a$", base):
        return ("SHARE", frozenset([0]), sig)
    if base.endswith("_b") or re.match(r"^[a-h]_b$", base):
        return ("SHARE", frozenset([1]), sig)
    if base.endswith("_c") or re.match(r"^[a-h]_c$", base):
        return ("SHARE", frozenset([2]), sig)

    # PRNG / TRNG / decoy / public control FSM registers (domain-neutral)
    return ("CTRL_PRNG", frozenset(), sig)


def classify_external_ff(q_net: str):
    """Classify non-u_sha driving flip-flops (e.g., u_hmac feeding blk_word_a/b/c or trng)."""
    n = q_net.strip().lstrip("\\").strip()
    base = re.sub(r"\[.*$", "", n.split(".")[-1])
    if base.endswith("_a") or "_a_" in base or "share_a" in n or "word_a" in n:
        return frozenset([0])
    if base.endswith("_b") or "_b_" in base or "share_b" in n or "word_b" in n:
        return frozenset([1])
    if base.endswith("_c") or "_c_" in base or "share_c" in n or "word_c" in n:
        return frozenset([2])
    return frozenset()


def parse_verilog_netlist(path: str):
    t0 = time.time()
    # Map net -> (cell_type, inst_name, in_nets_list, is_ff)
    net_driver = {}
    sha_ffs = []
    total_cells = 0
    total_ffs = 0

    with open(path, "r") as f:
        buf = []
        in_inst = False
        for line in f:
            s = line.strip()
            if not s or s.startswith("//") or s.startswith("wire ") or s.startswith("input ") or s.startswith("output ") or s.startswith("inout ") or s.startswith("module ") or s.startswith("endmodule") or s.startswith("assign "):
                continue
            if s.startswith("gf180mcu_") or s.startswith("ironse03_"):
                buf = [s]
                in_inst = True
                if ");" in s:
                    in_inst = False
                else:
                    continue
            elif in_inst:
                buf.append(s)
                if ");" in s:
                    in_inst = False
                else:
                    continue
            else:
                continue

            stmt = " ".join(buf)
            m = re.match(r"^(\S+)\s+(\S+)\s*\((.*)\);\s*$", stmt)
            if not m:
                continue
            ctype, iname, body = m.group(1), m.group(2), m.group(3)
            # Skip fill/decap/endcap/tie/ant/clkbuf-less-checks? Keep ALL logic + FFs + buffers!
            if any(skip in ctype for skip in ("__fill", "__endcap", "__antenna")):
                continue
            total_cells += 1
            pins = re.findall(r"\.([A-Za-z0-9_]+)\s*\(\s*([^)]+?)\s*\)", body)
            outs = []
            ins = []
            ff = is_ff_cell(ctype)
            if ff:
                total_ffs += 1
            for pname, net in pins:
                net_c = net.strip()
                if pname in ("VDD", "VSS", "VNW", "VPW", "CLK", "CLKN"):
                    continue
                if is_out_pin(ctype, pname):
                    outs.append(net_c)
                else:
                    ins.append((pname, net_c))

            for onet in outs:
                net_driver[onet] = (ctype, iname, ins, ff)
                if ff and ".u_sha." in onet:
                    sha_ffs.append((onet, ctype, iname, ins))

    dt = time.time() - t0
    print(f"[Parse] Parsed {total_cells:,} active GF180MCU cells ({total_ffs:,} FFs, {len(sha_ffs):,} u_sha FFs) in {dt:.2f}s")
    return net_driver, sha_ffs


def main():
    if len(sys.argv) < 2:
        print("Usage: ironse03_postpnr_glitch_audit.py <chip_top.nl.v>")
        return 1

    path = sys.argv[1]
    print("=" * 100)
    print("  IronGPU-GlitchAudit: REAL Post-PnR GF180MCU Gate-Level 2nd-Order Glitch-Extended Verifier")
    print("=" * 100)
    net_driver, sha_ffs = parse_verilog_netlist(path)

    # Phase 1: Classify every DOM barrier FF's *input* cone (strictly checking inputs <= {i, j})
    # and determine whether each DOM barrier FF carries secret data or is pure-PRNG (e.g. bit 0 of ks_p_sh=0).
    # In the 2-cycle glitch-extended DOM-Indep model:
    #   - Input cone of barrier FF `d*_ij` MUST only touch domains {i, j} (NEVER 3rd domain!)
    #   - Output Q of registered barrier FF `d*_ij` belongs to output domain {i} (or {} if pure-PRNG)!
    dom_out_domain = {}
    for onet, ctype, iname, ins in sha_ffs:
        cls = classify_sha_ff(onet)
        if cls is not None and cls[0] == "DOM":
            sig = cls[2]
            m = re.match(r"^d[01]_([012])([012])", sig)
            out_i = int(m.group(1))
            dom_out_domain[onet] = frozenset([out_i])

    # Memoized glitch-extended combinational support for every net:
    # returns (frozenset of share domains {0,1,2}, max combinational gate depth, sample src FF names)
    memo = {}

    def get_cone(net: str, treat_dom_as_output_domain: bool = True):
        key = (net, treat_dom_as_output_domain)
        if key in memo:
            return memo[key]
        if net in ("1'b0", "1'b1", "0", "1"):
            res = (frozenset(), 0, set())
            memo[key] = res
            return res
        drv = net_driver.get(net)
        if drv is None:
            dom = classify_external_ff(net)
            res = (dom, 0, {net} if dom else set())
            memo[key] = res
            return res
        ctype, iname, ins, is_ff = drv
        if is_ff:
            cls = classify_sha_ff(net)
            if cls is not None:
                kind, doms, sig = cls
                if kind == "DOM":
                    if treat_dom_as_output_domain:
                        od = dom_out_domain.get(net, frozenset())
                        res = (od, 0, {sig} if od else set())
                    else:
                        res = (doms, 0, {sig})
                else:
                    res = (doms, 0, {sig} if doms else set())
            else:
                doms = classify_external_ff(net)
                res = (doms, 0, {net} if doms else set())
            memo[key] = res
            return res

        # Combinational gate: glitch-extended probe observes UNION of ALL input cones!
        memo[key] = (frozenset(), 0, set())
        u_doms = set()
        max_d = 0
        srcs = set()
        for pname, inet in ins:
            d, depth, s = get_cone(inet, treat_dom_as_output_domain)
            u_doms.update(d)
            if depth + 1 > max_d:
                max_d = depth + 1
            if len(srcs) < 12:
                srcs.update(s)
        res = (frozenset(u_doms), max_d, srcs)
        memo[key] = res
        return res

    # Refine dom_out_domain: if a DOM barrier FF's own D-cone (ignoring its own self-hold Q feedback!)
    # has ZERO secret inputs (e.g., d1_01[0] = z1[0] pure PRNG), then its registered Q carries ZERO secret domain!
    pure_prng_dom_ffs = []
    for onet, ctype, iname, ins in sha_ffs:
        cls = classify_sha_ff(onet)
        if cls is not None and cls[0] == "DOM":
            saved_dom = dom_out_domain[onet]
            dom_out_domain[onet] = frozenset()
            memo.clear()
            d_nets = [inet for pname, inet in ins if pname in ("D", "SI")]
            cd = set()
            for dn in d_nets:
                d, _, _ = get_cone(dn, True)
                cd.update(d)
            if len(cd) == 0:
                pure_prng_dom_ffs.append(cls[2])
            else:
                dom_out_domain[onet] = saved_dom
    memo.clear()  # Re-run with exact refined pure-PRNG DOM outputs

    # Audit EVERY u_sha flip-flop D-pin combinational cone AND collect EVERY reachable combinational gate!
    counts = defaultdict(int)
    violations = []
    max_cone_depth = 0
    dom_ff_checked = 0
    share_ff_checked = 0
    ctrl_ff_checked = 0
    reachable_comb_nets = set()

    def collect_comb_gates(net: str):
        stack = [net]
        while stack:
            cur = stack.pop()
            if cur in reachable_comb_nets:
                continue
            drv = net_driver.get(cur)
            if drv is None or drv[3]:  # primary input or FF
                continue
            reachable_comb_nets.add(cur)
            for _, inet in drv[2]:
                if inet not in reachable_comb_nets:
                    stack.append(inet)

    for onet, ctype, iname, ins in sha_ffs:
        cls = classify_sha_ff(onet)
        if cls is None:
            continue
        kind, allowed_doms, sig = cls
        d_nets = [inet for pname, inet in ins if pname in ("D", "SI")]
        cone_doms = set()
        cone_srcs = set()
        depth = 0
        for dn in d_nets:
            collect_comb_gates(dn)
            d, dp, s = get_cone(dn, True)
            cone_doms.update(d)
            cone_srcs.update(s)
            depth = max(depth, dp)
        if depth > max_cone_depth:
            max_cone_depth = depth

        if kind == "SHARE":
            share_ff_checked += 1
            counts[f"SHARE_{sorted(allowed_doms)[0]}"] += 1
            if not cone_doms.issubset(allowed_doms):
                violations.append((kind, sig, sorted(allowed_doms), sorted(cone_doms), sorted(list(cone_srcs))[:6]))
        elif kind == "DOM":
            dom_ff_checked += 1
            counts["DOM_BARRIER"] += 1
            if not cone_doms.issubset(allowed_doms):
                violations.append((kind, sig, sorted(allowed_doms), sorted(cone_doms), sorted(list(cone_srcs))[:6]))
        else:
            ctrl_ff_checked += 1
            counts["CTRL_PRNG"] += 1
            if len(cone_doms) > 0:
                violations.append((kind, sig, [], sorted(cone_doms), sorted(list(cone_srcs))[:6]))

    # Check EVERY SINGLE reachable combinational standard cell in u_sha's cone!
    comb_gates_checked = len(reachable_comb_nets)
    triple_domain_gates = []
    dom_hist = defaultdict(int)
    for net in reachable_comb_nets:
        doms, dp, srcs = get_cone(net, True)
        dom_hist[len(doms)] += 1
        if len(doms) >= 3:
            ctype = net_driver[net][0]
            triple_domain_gates.append((net, ctype, sorted(doms), sorted(list(srcs))[:6]))

    print(f"\n[Audit Summary on REAL Post-PnR GF180MCU Netlist: {path}]")
    print(f"  Masked Single-Domain State FFs Checked  : {share_ff_checked:5d} (Domain A={counts['SHARE_0']}, B={counts['SHARE_1']}, C={counts['SHARE_2']})")
    print(f"  DOM Cross-Domain Barrier FFs Checked    : {dom_ff_checked:5d} (d0_00..d0_22 & d1_00..d1_22; {len(pure_prng_dom_ffs)} pure-PRNG bit-0 FFs)")
    print(f"  Control / PRNG / Decoy FFs Checked      : {ctrl_ff_checked:5d}")
    print(f"  Reachable Post-PnR Standard Cells       : {comb_gates_checked:5d} (0-dom={dom_hist[0]}, 1-dom={dom_hist[1]}, 2-dom={dom_hist[2]}, 3-dom={dom_hist[3]} | max depth={max_cone_depth})")
    print(f"  FF Glitch-Domain Isolation Violations   : {len(violations)}")
    print(f"  3-Share Recombining Combinational Gates : {len(triple_domain_gates)}")

    if violations:
        print("\n[VIOLATIONS FOUND — FF CONES:]")
        for v in violations[:20]:
            print("  ", v)
    if triple_domain_gates:
        print("\n[VIOLATIONS FOUND — 3-SHARE COMBINATIONAL GATES:]")
        for g in triple_domain_gates[:20]:
            print("  ", g)

    if not violations and not triple_domain_gates:
        print("\n" + "=" * 100)
        print("  VERDICT: 100% POST-PNR GLITCH-EXTENDED 2ND-ORDER DOMAIN ISOLATION PROVED ✓")
        print("  ZERO Yosys/OpenROAD share-merging bugs across ALL u_sha FFs & standard cells!")
        print("=" * 100)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
