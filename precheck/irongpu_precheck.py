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
    ap.add_argument("--prefix", default="rev27")
    ap.add_argument("--slot", default="1x0p5", choices=sorted(SLOTS.keys()))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--backend", default="auto", choices=["auto", "hip", "cuda", "metal"])
    args = ap.parse_args()

    backend = args.backend
    if backend == "auto":
        backend = "metal" if platform.system() == "Darwin" else "hip"

    def_path = os.path.join(args.run_dir, "final", "def", "chip_top.def")
    gds_path = os.path.join(args.run_dir, "final", "gds", "chip_top.gds")
    g = args.gpu_dir
    d = args.data_dir or g
    px = args.prefix
    gid = str(args.gpu)

    print("==============================================================================")
    print(f"  IronGPU-Precheck v2 ({backend.upper()}): GPU PRE-FLIGHT VERIFIER (wafer.space {args.slot})")
    print("==============================================================================")

    # Freshness check: warn if extracted binaries are older than chip_top.gds
    if os.path.isfile(gds_path):
        gds_mt = os.path.getmtime(gds_path)
        for dep in (os.path.join(d, f"{px}_edges_dir", "Metal1_edges.bin"),
                    os.path.join(d, f"{px}_vias_dir", "Via1_vias.bin")):
            if os.path.isfile(dep) and os.path.getmtime(dep) + 2.0 < gds_mt:
                print(f"  [WARN] Extracted artifact {os.path.basename(dep)} is older than chip_top.gds — re-run extractors!")

    ok1, ms1, info1 = check_def_geometry(def_path, args.slot)
    print(f"  [ 1/10] Slot & CoB Padframe Geometry         {'PASS' if ok1 else 'FAIL'}  ({ms1:6.1f} ms) | {info1}")

    if backend == "metal":
        mb = os.path.join(g, "irongpu_metal")
        stages = [
            (" 2/7", "Raw GDSII Audit (ZeroArea/Grid/Acute)", [mb, "gds", gds_path]),
            (" 3/7", "10-Layer FEOL+BEOL Euclidean DRC v2",   [mb, "drc", os.path.join(d, f"{px}_edges_dir")]),
            (" 4/7", "5-Layer Contact + Via1-4 DRC",          [mb, "viadrc", os.path.join(d, f"{px}_vias_dir")]),
            (" 5/7", "9-Rule 3D Via-in-Metal Enclosure",      [mb, "enclose", os.path.join(d, f"{px}_vias_dir"), os.path.join(d, f"{px}_edges_dir")]),
            (" 6/7", "Diode-Clamped 3D Plasma Antenna v2",    [mb, "antenna", os.path.join(d, f"{px}_antenna_v2.bin")]),
            (" 7/7", "16-Round WL Graph LVS Pre-Check",       [mb, "lvs", os.path.join(d, f"{px}_lvs_mosfet.bin")]),
        ]
    else:
        stages = [
            (" 2/10", "Raw GDSII Audit (ZeroArea/Grid/Acute)", [os.path.join(g, "irongpu_gds_audit"), gds_path, gid]),
            (" 3/10", "10-Layer FEOL+BEOL Euclidean DRC v2",   [os.path.join(g, "irongpu_drc_v2"), os.path.join(d, f"{px}_edges_dir"), gid]),
            (" 4/10", "5-Layer Contact + Via1-4 DRC",          [os.path.join(g, "irongpu_viadrc"), os.path.join(d, f"{px}_vias_dir"), gid]),
            (" 5/10", "9-Rule 3D Via-in-Metal Enclosure",      [os.path.join(g, "irongpu_enclose"), os.path.join(d, f"{px}_vias_dir"), os.path.join(d, f"{px}_edges_dir"), gid]),
            (" 6/10", "7-Layer Green's-Theorem CMP Density",   [os.path.join(g, "irongpu_density"), os.path.join(d, f"{px}_edges_dir"), gid]),
            (" 7/10", "Diode-Clamped 3D Plasma Antenna v2",    [os.path.join(g, "irongpu_antenna_v2"), os.path.join(d, f"{px}_antenna_v2.bin"), gid]),
            (" 8/10", "16-Round WL Graph LVS Pre-Check",       [os.path.join(g, "irongpu_lvs"), os.path.join(d, f"{px}_lvs_mosfet.bin"), gid]),
            (" 9/10", "M1-M5 Capacitive Crosstalk & RO Lock",  [os.path.join(g, "irongpu_xtalk"), os.path.join(d, f"{px}_xtalk.bin"), gid]),
            ("10/10", "40K-Node 2D Power-Grid IR-Drop PDE",    [os.path.join(g, "irongpu_ir"), os.path.join(d, f"{px}_em.json"), gid]),
        ]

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
    print("==============================================================================")
    print(f"  IronGPU-Precheck v2 VERDICT: {'ALL ' + str(n_stages) + '/' + str(n_stages) + ' PRE-FLIGHT STAGES PASS' if all_ok else 'FAILED'}")
    print(f"  TOTAL GPU KERNEL TIME: {gpu_ms_sum:.2f} ms (run official KLayout/Magic/Netgen for final tapeout gate)")
    print("==============================================================================")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
