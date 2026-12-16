#!/usr/bin/env python3
"""
IronGPU-EDA: One-Command Full GPU Timing-Closure Orchestrator
=============================================================
Replaces OpenROAD's CPU `repair_design` + `ResizerTimingPostCTS` +
`ResizerTimingPostGRT` + `repair_timing -hold` (~40 minutes single-threaded CPU)
with the millisecond GPU Timing-Closure Trio:
  1. IronGPU-Buffer  (GPU Morton-Z physical Steiner buffer trees + repeaters)
  2. IronGPU-Sizer   (6-corner 10x10 NLDM GPU Gate & FF Sizer w/ CRPR + PI/PO)
  3. IronGPU-HoldFix (6-corner GPU Hold-Time Solver w/ setup-guarded delay chains)

Usage:
    python3 scripts/irongpu_timing_closure.py \
        --odb-in <in.odb> --odb-out <out_closed.odb> \
        --pdk-lib-dir <gf180mcu_fd_sc_mcu7t5v0/lib> \
        [--spef <max.spef>] [--gpu 1] [--clk-ns 80.0] \
        [--run-buffer] [--max-fo 8] [--max-wire-um 750.0] \
        [--size-margin -4.0] [--hold-margin 0.15] \
        [--container ghcr.io/librelane/librelane:3.1.0rc1] \
        [--mount /host:/cont ...]
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time


def run_cmd(cmd, desc):
    t0 = time.time()
    print(f"\n>>> [{desc}]")
    res = subprocess.run(cmd, check=True)
    print(f"<<< [{desc}] done in {time.time() - t0:.2f}s")
    return res


def wrap_openroad(args_list, container=None, mounts=None):
    if not container:
        return args_list
    cmd = ["podman", "run", "--rm"]
    for m in (mounts or []):
        cmd.extend(["-v", m])
    cmd.append(container)
    cmd.extend(args_list)
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--odb-in", required=True)
    ap.add_argument("--odb-out", required=True)
    ap.add_argument("--pdk-lib-dir", required=True)
    ap.add_argument("--spef", default=None)
    ap.add_argument("--eda-dir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--eda-mount-path", default=None, help="Path to eda-dir inside container if containerized")
    ap.add_argument("--work-dir", default="/tmp/irongpu_tc")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--clk-ns", type=float, default=80.0)
    ap.add_argument("--max-slew", type=float, default=6.5)
    ap.add_argument("--run-buffer", action="store_true", help="Run IronGPU-Buffer (pre-CTS / post-GPL)")
    ap.add_argument("--run-cts", action="store_true", help="Run IronGPU-CTS (Quad-DME H-tree clock synthesis)")
    ap.add_argument("--max-leaf-sinks", type=int, default=16)
    ap.add_argument("--max-fo", type=int, default=8)
    ap.add_argument("--max-wire-um", type=float, default=750.0)
    ap.add_argument("--size-iters", type=int, default=100)
    ap.add_argument("--size-margin", type=float, default=-4.0)
    ap.add_argument("--hold-margin", type=float, default=0.15)
    ap.add_argument("--setup-guard", type=float, default=1.0)
    ap.add_argument("--skip-hold", action="store_true")
    ap.add_argument("--skip-legalize", action="store_true")
    ap.add_argument("--container", default=None)
    ap.add_argument("--mount", action="append", default=[])
    args = ap.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    eda_in = args.eda_mount_path or args.eda_dir
    build_dir = os.path.join(args.eda_dir, "build")

    t_all = time.time()
    cur_odb = args.odb_in

    # Stage 1 (Optional): IronGPU-Buffer (Morton-Z Steiner buffer trees + repeaters)
    if args.run_buffer:
        igbf = os.path.join(args.work_dir, "design.igbf")
        igbo = os.path.join(args.work_dir, "buffer_plan.igbo")
        buf_odb = os.path.join(args.work_dir, "step1_buffered.odb")
        run_cmd(
            wrap_openroad(
                [
                    "openroad", "-python", "-exit",
                    f"{eda_in}/extractors/extract_buffer_odb.py",
                    cur_odb, igbf,
                    "--max-fanout", str(args.max_fo),
                    "--max-wire-um", str(args.max_wire_um),
                ],
                args.container, args.mount,
            ),
            "Stage 1A: Extract Buffer ODB",
        )
        run_cmd(
            [os.path.join(build_dir, "irongpu_buffer"), igbf, igbo, str(args.gpu)],
            "Stage 1B: IronGPU-Buffer (GPU Steiner Buffer Trees)",
        )
        run_cmd(
            wrap_openroad(
                [
                    "openroad", "-python", "-exit",
                    f"{eda_in}/extractors/apply_buffer_to_odb.py",
                    cur_odb, igbf + ".json", igbo, buf_odb,
                ],
                args.container, args.mount,
            ),
            "Stage 1C: Apply GPU Buffers to ODB",
        )
        cur_odb = buf_odb

    # Stage 1.5 (Optional): IronGPU-CTS (Quad-DME Zero-Skew H-Tree Clock Synthesis)
    if args.run_cts:
        igcts = os.path.join(args.work_dir, "design.igcts")
        igcto = os.path.join(args.work_dir, "clock_tree.igcto")
        cts_odb = os.path.join(args.work_dir, "step1b_cts.odb")
        run_cmd(
            wrap_openroad(
                [
                    "openroad", "-python", "-exit",
                    f"{eda_in}/extractors/extract_cts_odb.py",
                    cur_odb, igcts,
                    "--max-leaf-sinks", str(args.max_leaf_sinks),
                ],
                args.container, args.mount,
            ),
            "Stage 1.5A: Extract Clock Sinks for IronGPU-CTS",
        )
        run_cmd(
            [os.path.join(build_dir, "irongpu_cts"), igcts, igcto, str(args.gpu)],
            "Stage 1.5B: IronGPU-CTS (GPU Quad-DME Zero-Skew H-Tree)",
        )
        run_cmd(
            wrap_openroad(
                [
                    "openroad", "-python", "-exit",
                    f"{eda_in}/extractors/apply_cts_to_odb.py",
                    cur_odb, igcts + ".json", igcto, cts_odb,
                ],
                args.container, args.mount,
            ),
            "Stage 1.5C: Apply GPU Clock Tree to ODB",
        )
        cur_odb = cts_odb

    # Stage 2: Extract 6-Corner NLDM + CRPR CTS + PI/PO Graph & Run IronGPU-Sizer
    igsz = os.path.join(args.work_dir, "design.igsz")
    sz_tcl = os.path.join(args.work_dir, "sizer_patch.tcl")
    sz_odb = os.path.join(args.work_dir, "step2_sized.odb")

    ext_cmd = [
        "openroad", "-python", "-exit",
        f"{eda_in}/extractors/extract_sizer_odb.py",
        cur_odb, args.pdk_lib_dir, igsz,
        "--clk-ns", str(args.clk_ns),
        "--max-slew", str(args.max_slew),
    ]
    if args.spef:
        ext_cmd.extend(["--spef", args.spef])
    run_cmd(wrap_openroad(ext_cmd, args.container, args.mount), "Stage 2A: Extract 6-Corner NLDM Graph")

    run_cmd(
        [
            os.path.join(build_dir, "irongpu_sizer"),
            igsz, sz_tcl, str(args.gpu), str(args.size_iters), str(args.size_margin), "0",
        ],
        f"Stage 2B: IronGPU-Sizer (6-Corner NLDM @ {args.clk_ns:.1f} ns)",
    )
    run_cmd(
        wrap_openroad(
            [
                "openroad", "-python", "-exit",
                f"{eda_in}/extractors/apply_sizer_to_odb.py",
                cur_odb, igsz + ".json", sz_tcl + ".diff", sz_odb,
                "--tcl-out", sz_tcl,
            ],
            args.container, args.mount,
        ),
        "Stage 2C: Apply GPU Gate/FF Sizing to ODB",
    )
    cur_odb = sz_odb

    # Stage 3: IronGPU-HoldFix (6-Corner Hold-Time Solver)
    if not args.skip_hold:
        ighf = os.path.join(args.work_dir, "holdfix_plan.ighf")
        hf_odb = os.path.join(args.work_dir, "step3_holdfixed.odb")
        run_cmd(
            [
                os.path.join(build_dir, "irongpu_holdfix"),
                igsz, ighf, str(args.gpu), str(args.hold_margin), str(args.setup_guard),
            ],
            "Stage 3A: IronGPU-HoldFix (6-Corner Hold Solver)",
        )
        run_cmd(
            wrap_openroad(
                [
                    "openroad", "-python", "-exit",
                    f"{eda_in}/extractors/apply_holdfix_to_odb.py",
                    cur_odb, igsz + ".json", ighf, hf_odb,
                ],
                args.container, args.mount,
            ),
            "Stage 3B: Apply GPU Hold Delay Chains to ODB",
        )
        cur_odb = hf_odb

    # Stage 4: OpenROAD Detailed Placement Legalization
    if not args.skip_legalize:
        leg_tcl = os.path.join(args.work_dir, "legalize.tcl")
        with open(leg_tcl, "w") as f:
            f.write(f"read_db {cur_odb}\n")
            f.write("detailed_placement\n")
            f.write("check_placement -verbose\n")
            f.write(f"write_db {args.odb_out}\n")
            f.write(f"write_verilog {args.odb_out}.nl.v\n")
        run_cmd(
            wrap_openroad(["openroad", "-exit", leg_tcl], args.container, args.mount),
            "Stage 4: OpenROAD DPL Legalization & Placement Check",
        )
    else:
        if cur_odb != args.odb_out:
            subprocess.run(["cp", cur_odb, args.odb_out], check=True)

    print(f"\n=== IronGPU Timing Closure COMPLETE in {time.time() - t_all:.2f}s -> {args.odb_out} ===")


if __name__ == "__main__":
    main()
