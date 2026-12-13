#!/usr/bin/env python3
"""
IronGPU-Precheck v2 — 10-Stage Cross-Vendor GPU Pre-Flight Verifier
for wafer.space GF180MCU Tapeouts (AMD ROCm/HIP, NVIDIA CUDA, & Apple Silicon Metal!)

Runs fast GPU pre-flight geometry, DRC, via, enclosure, CMP density, plasma antenna,
1-WL LVS, crosstalk, and IR-drop checks in milliseconds during iterative design loops.
Always run official wafer.space KLayout/Magic/Netgen precheck as the final tapeout gate.
"""
import argparse
import os
import platform
import re
import subprocess
import sys
import time

# Official wafer.space GF180MCU slot dimensions from scripts/klayout/check_size.py:
#   USER_PROJECT = 3880 x 5070 um, SEAL_RING = 26 um, SAW_STREET = 60 um
#   USER_DIE     = 3932 x 5122 um
SLOTS = {
    "1x1":     (3932.0, 5122.0),
    "1x0p5":   (3932.0, 2531.0),
    "0p5x1":   (1936.0, 5122.0),
    "0p5x0p5": (1936.0, 2531.0),
}
MIN_PADS = {
    "1x1": 60,
    "1x0p5": 40,
    "0p5x1": 40,
    "0p5x0p5": 20,
}


def check_def_geometry(def_path, slot):
    t0 = time.perf_counter()
    if not os.path.isfile(def_path):
        return False, 0.0, f"missing DEF: {def_path}"
    dbu = 1000.0
    die_w = die_h = 0.0
    pads = 0
    ws_macros = set()
    in_comps = False
    with open(def_path) as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("UNITS DISTANCE MICRONS"):
                m = re.search(r"(\d+)", line)
                if m:
                    dbu = float(m.group(1))
            elif line.startswith("DIEAREA"):
                nums = [int(x) for x in re.findall(r"-?\d+", line)]
                if len(nums) >= 4:
                    xs = nums[0::2]
                    ys = nums[1::2]
                    die_w = (max(xs) - min(xs)) / dbu
                    die_h = (max(ys) - min(ys)) / dbu
            elif line.startswith("COMPONENTS "):
                in_comps = True
            elif line.startswith("END COMPONENTS"):
                in_comps = False
            elif in_comps and line.startswith("- "):
                toks = line.split()
                if len(toks) >= 3:
                    macro = toks[2]
                    if macro.startswith("gf180mcu_fd_io__") and not any(k in macro for k in ("__fill", "__cor", "__brk")):
                        pads += 1
                    elif macro.startswith("gf180mcu_ws_ip__"):
                        ws_macros.add(macro)
    exp_w, exp_h = SLOTS[slot]
    ok = (abs(die_w - exp_w) < 1.0 and abs(die_h - exp_h) < 1.0 and
          pads >= MIN_PADS[slot] and len(ws_macros) >= 2)
    return ok, (time.perf_counter() - t0) * 1000.0, f"{die_w:.1f}x{die_h:.1f} um, {pads} pads, {len(ws_macros)} ws_ip macros"


def main():
    ap = argparse.ArgumentParser(description="IronGPU-Precheck v2: Cross-Vendor GPU Pre-Flight Verifier")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gpu-dir", default="build", help="Directory containing compiled IronGPU binaries")
    ap.add_argument("--data-dir", default=None, help="Directory containing extracted *_edges_dir/*_vias_dir/*.bin (defaults to --gpu-dir)")
    ap.add_argument("--deck", default=None, help="Path to declarative .deck file (defaults to decks/gf180mcuD_5lm_11k.deck)")
    ap.add_argument("--top", default="chip_top", help="Expected top-level GDSII cell name")
    ap.add_argument("--prefix", default="rev27")
    ap.add_argument("--slot", default="1x0p5", choices=sorted(SLOTS.keys()))
    ap.add_argument("--cob-mask", default=None, help="Optional golden CoB mask GDSII for CheckPadMask")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--backend", default="auto", choices=["auto", "hip", "cuda", "metal"])
    ap.add_argument("--allow-stale", action="store_true", help="Allow extracted artifacts older than chip_top.gds/spice/verilog")
    ap.add_argument("--allow-partial-deck", action="store_true", help="Permit partial DRC deck execution if contextual layers are absent")
    ap.add_argument("--allow-antenna-v2", action="store_true", help="Allow fallback to antenna_v2 when antenna_3d.bin is absent")
    ap.add_argument("--extract", action="store_true", help="Run zero-KLayout native irongpu_extract directly from chip_top.gds before GPU stages")
    args = ap.parse_args()

    backend = args.backend
    if backend == "auto":
        sig_path = os.path.join(args.gpu_dir, ".build_sig")
        if platform.system() == "Darwin":
            backend = "metal"
        elif os.path.isfile(sig_path) and open(sig_path).read().strip().startswith("cuda:"):
            backend = "cuda"
        else:
            backend = "hip"

    def_path = os.path.join(args.run_dir, "final", "def", "chip_top.def")
    gds_path = os.path.join(args.run_dir, "final", "gds", "chip_top.gds")
    g = args.gpu_dir
    d = args.data_dir or g
    px = args.prefix
    gid = str(args.gpu)

    print("==============================================================================")
    print(f"  IronGPU-Precheck v2 ({backend.upper()}): GPU PRE-FLIGHT VERIFIER (wafer.space {args.slot})")
    print("==============================================================================")

    # Optional zero-KLayout native C++17 extraction directly from chip_top.gds!
    if args.extract:
        if not os.path.isfile(gds_path):
            print(f"  [FAIL] --extract requested but GDSII missing: {gds_path}")
            sys.exit(1)
        ctx_out = os.path.join(d, f"{px}_gf180_layers")
        ant_out = os.path.join(d, f"{px}_antenna_3d.bin")
        ext_cmd = ([os.path.join(g, "irongpu_metal"), "extract", gds_path, ctx_out, "--antenna3d", ant_out]
                   if backend == "metal"
                   else [os.path.join(g, "irongpu_extract"), gds_path, ctx_out, "--antenna3d", ant_out])
        if args.top:
            ext_cmd += ["--top", args.top]
        te0 = time.perf_counter()
        pe = subprocess.run(ext_cmd, capture_output=True, text=True, timeout=300)
        if pe.returncode != 0:
            print(f"  [FAIL] Native extractor failed (rc={pe.returncode}): {pe.stderr.strip()[:240]}")
            sys.exit(1)
        print(f"  [0/EXT] Zero-KLayout Native GDS Extract   PASS  ({(time.perf_counter()-te0):.2f} s)")

    # Freshness check: fail closed if ANY extracted artifact is older than chip_top.gds/spice/verilog!
    stale_files = []
    if os.path.isfile(gds_path):
        gds_mt = os.path.getmtime(gds_path)
        check_deps = [
            os.path.join(d, f"{px}_antenna_3d.bin"),
            os.path.join(d, f"{px}_antenna_v2.bin"),
            os.path.join(d, f"{px}_lvs_mosfet.bin"),
            os.path.join(d, f"{px}_xtalk.bin"),
            os.path.join(d, f"{px}_em.json"),
        ]
        for sub_dir in (f"{px}_gf180_layers", f"{px}_edges_dir", f"{px}_vias_dir"):
            pdir = os.path.join(d, sub_dir)
            if os.path.isdir(pdir):
                for fn in sorted(os.listdir(pdir)):
                    if fn.endswith(".bin"):
                        check_deps.append(os.path.join(pdir, fn))
        for dep in check_deps:
            if os.path.isfile(dep) and os.path.getmtime(dep) + 2.0 < gds_mt:
                stale_files.append(os.path.relpath(dep, d))
    lvs_bin = os.path.join(d, f"{px}_lvs_mosfet.bin")
    if os.path.isfile(lvs_bin):
        lvs_mt = os.path.getmtime(lvs_bin)
        for src in (
            os.path.join(args.run_dir, "final", "spice", "chip_top.spice"),
            os.path.join(args.run_dir, "final", "pnl", "chip_top.pnl.v"),
            os.path.join(args.run_dir, "final", "nl", "chip_top.nl.v"),
        ):
            if os.path.isfile(src) and lvs_mt + 2.0 < os.path.getmtime(src):
                stale_files.append(f"{os.path.basename(lvs_bin)}<older-than-{os.path.basename(src)}>")
    if stale_files:
        msg = f"Extracted artifacts older than inputs: {', '.join(stale_files[:8])}"
        if len(stale_files) > 8:
            msg += f" (+{len(stale_files) - 8} more)"
        if not args.allow_stale:
            print(f"  [FAIL] {msg} (re-run extractors or pass --allow-stale!)")
            sys.exit(1)
        print(f"  [WARN] {msg} (--allow-stale set)")

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    deck_path = args.deck or os.path.join(repo_root, "decks", "gf180mcuD_5lm_11k.deck")

    ok1, ms1, info1 = check_def_geometry(def_path, args.slot)
    ctx_dir = os.path.join(d, f"{px}_gf180_layers")
    has_ctx = os.path.isdir(ctx_dir)
    drc_dir = ctx_dir if has_ctx else os.path.join(d, f"{px}_edges_dir")
    dens_dir = ctx_dir if has_ctx else os.path.join(d, f"{px}_edges_dir")
    cob_args = ["--cob-mask", args.cob_mask] if args.cob_mask else []
    raw_stages = []
    if backend == "metal":
        mb = os.path.join(g, "irongpu_metal")
        vias_dir_arg = drc_dir if has_ctx else os.path.join(d, f"{px}_vias_dir")
        mdrc_cmd = [mb, "drc_engine", deck_path, drc_dir, "--vias-dir", vias_dir_arg]
        if has_ctx:
            mdrc_cmd.append("--require-nets")
        if args.allow_partial_deck:
            mdrc_cmd.append("--allow-missing-layers")
        raw_stages.append(("Raw GDSII + wafer.space Audit", [mb, "gds", gds_path, "--top", args.top, "--slot", args.slot, "--wafer-space"] + cob_args))
        if not has_ctx:
            # Legacy fallback when contextual *_gf180_layers extraction is absent
            raw_stages.append(("10-Layer FEOL+BEOL Euclidean DRC v2", [mb, "drc", os.path.join(d, f"{px}_edges_dir"), "--require-all-layers"]))
        raw_stages.append(("Declarative 486-Rule GF180MCU DRC", mdrc_cmd))
        if not has_ctx:
            raw_stages.append(("5-Layer Contact + Via1-4 DRC", [mb, "viadrc", os.path.join(d, f"{px}_vias_dir"), "--require-all-layers"]))
            raw_stages.append(("9-Rule 3D Via-in-Metal Enclosure", [mb, "enclose", os.path.join(d, f"{px}_vias_dir"), os.path.join(d, f"{px}_edges_dir"), "--require-all-layers"]))
        raw_stages.append(("7-Layer Green's-Theorem CMP Density", [mb, "density", dens_dir, "--wafer-space"]))
        if args.extract or not args.allow_antenna_v2:
            raw_stages.append(("Bottom-Up 11-Stage 3D Plasma Antenna", [mb, "antenna3d", os.path.join(d, f"{px}_antenna_3d.bin")]))
        else:
            raw_stages.append(("Diode-Clamped 3D Plasma Antenna v2", [mb, "antenna", os.path.join(d, f"{px}_antenna_v2.bin")]))
        raw_stages.append(("Exact IR+WL Graph LVS Verifier", [mb, "lvs", os.path.join(d, f"{px}_lvs_mosfet.bin")]))
    else:
        vias_dir_arg = drc_dir if has_ctx else os.path.join(d, f"{px}_vias_dir")
        drc_cmd = [os.path.join(g, "irongpu_drc_engine"), deck_path, drc_dir, "--gpu", gid,
                   "--vias-dir", vias_dir_arg]
        if has_ctx:
            drc_cmd.append("--require-nets")
        if args.allow_partial_deck:
            drc_cmd.append("--allow-missing-layers")
        raw_stages.append(("Raw GDSII + wafer.space Audit", [os.path.join(g, "irongpu_gds_audit"), gds_path, "--gpu", gid, "--top", args.top, "--slot", args.slot, "--wafer-space"] + cob_args))
        if not has_ctx:
            # Legacy fallback when contextual *_gf180_layers extraction is absent
            raw_stages.append(("10-Layer FEOL+BEOL Euclidean DRC v2", [os.path.join(g, "irongpu_drc_v2"), os.path.join(d, f"{px}_edges_dir"), gid, "--require-all-layers"]))
        raw_stages.append(("Declarative 486-Rule GF180MCU DRC", drc_cmd))
        if not has_ctx:
            raw_stages.append(("5-Layer Contact + Via1-4 DRC", [os.path.join(g, "irongpu_viadrc"), os.path.join(d, f"{px}_vias_dir"), gid, "--require-all-layers"]))
            raw_stages.append(("9-Rule 3D Via-in-Metal Enclosure", [os.path.join(g, "irongpu_enclose"), os.path.join(d, f"{px}_vias_dir"), os.path.join(d, f"{px}_edges_dir"), gid, "--require-all-layers"]))
        raw_stages.append(("7-Layer Green's-Theorem CMP Density", [os.path.join(g, "irongpu_density"), dens_dir, gid, "--wafer-space"]))
        if args.extract or not args.allow_antenna_v2:
            raw_stages.append(("Bottom-Up 11-Stage 3D Plasma Antenna", [os.path.join(g, "irongpu_antenna_3d"), os.path.join(d, f"{px}_antenna_3d.bin"), gid]))
        else:
            raw_stages.append(("Diode-Clamped 3D Plasma Antenna v2", [os.path.join(g, "irongpu_antenna_v2"), os.path.join(d, f"{px}_antenna_v2.bin"), gid]))
        raw_stages.append(("Exact IR+WL Graph LVS Verifier", [os.path.join(g, "irongpu_lvs"), os.path.join(d, f"{px}_lvs_mosfet.bin"), gid]))
        raw_stages.append(("M1-M5 Capacitive Crosstalk & RO Lock", [os.path.join(g, "irongpu_xtalk"), os.path.join(d, f"{px}_xtalk.bin"), gid]))
        raw_stages.append(("40K-Node 2D Power-Grid IR-Drop PDE", [os.path.join(g, "irongpu_ir"), os.path.join(d, f"{px}_em.json"), gid]))
    n_stages = 1 + len(raw_stages)
    stages = [(f"{i:2d}/{n_stages}", lbl, cmd) for i, (lbl, cmd) in enumerate(raw_stages, start=2)]
    print(f"  [ 1/{n_stages}] Slot & CoB Padframe Geometry         {'PASS' if ok1 else 'FAIL'}  ({ms1:6.1f} ms) | {info1}")

    all_ok = ok1
    gpu_ms_sum = 0.0
    for idx, label, cmd in stages:
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            ok = (p.returncode == 0)
            out = p.stdout
            err = p.stderr.strip()
        except FileNotFoundError:
            ok = False
            out = ""
            err = f"binary not found: {cmd[0]}"
        except subprocess.TimeoutExpired:
            ok = False
            out = ""
            err = "timed out after 180s"

        m = (re.search(r"(?:GPU Audit|Metal GPU)=([0-9.]+)\s*ms", out)
             or re.search(r"TOTAL[^:]*:.*?\|\s*([0-9.]+)\s*ms", out)
             or re.search(r"TIME[^:]*:\s*([0-9.]+)\s*ms", out)
             or re.search(r"GPU Runtime:\s*([0-9.]+)\s*ms", out)
             or re.search(r"Time:\s*([0-9.]+)\s*ms", out)
             or re.search(r"WL Time:\s*([0-9.]+)\s*ms", out))
        kms = float(m.group(1)) if m else 0.0
        gpu_ms_sum += kms
        verdict = ""
        for line in out.splitlines():
            if any(k in line for k in ("VERDICT:", "Verdict:", "Signoff Limit:", "Zero-Area Polygons")):
                verdict = line.strip()
                break
        if not ok and not verdict and err:
            verdict = err.splitlines()[0][:80]
        print(f"  [{idx}] {label:<38s} {'PASS' if ok else 'FAIL'}  (GPU {kms:6.2f} ms) | {verdict}")
        if not ok:
            all_ok = False

    n_stages = 1 + len(stages)
    if all_ok and args.allow_partial_deck:
        vstr = f"PARTIAL PASS ({n_stages}/{n_stages} stages; --allow-partial-deck enabled)"
    elif all_ok:
        vstr = f"ALL {n_stages}/{n_stages} PRE-FLIGHT STAGES PASS"
    else:
        vstr = "FAILED"
    print("==============================================================================")
    print(f"  IronGPU-Precheck v2 VERDICT: {vstr}")
    print(f"  TOTAL GPU KERNEL TIME: {gpu_ms_sum:.2f} ms (run official KLayout/Magic/Netgen for final tapeout gate)")
    print("==============================================================================")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
