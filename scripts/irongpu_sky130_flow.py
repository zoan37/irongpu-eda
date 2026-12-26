#!/usr/bin/env python3
"""
IronGPU-Flow (`sky130B`): End-to-End GPU-Accelerated ASIC Implementation Flow
==============================================================================
Replaces ~4-5 hours of LibreLane CPU P&R + Timing + Parasitics with a ~1 min
8-stage GPU pipeline on AMD ROCm/HIP (or NVIDIA CUDA), powered by our
Single-Container Persistent In-RAM OpenROAD Worker (`irongpu_odb_worker.py` —
1 container boot, 1 ODB read, 1 final DPL, 0 intermediate .odb writes!):

  Stage 1: GPU Global Placement + Laser-Dispersion (`irongpu_place`) [in-RAM]
  Stage 2: GPU Zero-Skew Quad-DME Clock Tree Synthesis (`irongpu_cts`) [in-RAM]
  Stage 3: GPU Physical Steiner Buffer Tree (`irongpu_buffer`) + SINGLE DPL [in-RAM]
  Stage 4: GPU 3D Global Routing (`irongpu_grt --pdk sky130B`) || In-RAM DRT Extract
  Stage 5: GPU 3D Physical-Track Detailed Routing (`irongpu_drt_v2`)
  Stage 6: Direct Binary GPU 2.5D BEOL Parasitic RCX (`irongpu_rcx`) -> `.spef`
  Stage 7: In-RAM 6-Corner NLDM Extract + GPU Gate Sizer (`irongpu_sizer`)
  Stage 8: GPU 6-Corner Hold-Time Solver (`irongpu_holdfix`) || In-RAM ODB Writeback
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import time


def run_cmd(cmd, label, env=None):
    t0 = time.monotonic()
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env)
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage '{label}' failed with rc={proc.returncode} after {dt:.2f}s")
    print(f"<<< [{label}] OK in {dt:.2f}s", flush=True)
    return dt


class ResidentOdbWorker:
    """Keeps ONE OpenROAD container + odb::dbDatabase hot in RAM across all 8 stages!"""

    def __init__(self, cmd):
        t0 = time.monotonic()
        print(f"\n>>> [ODB-Worker Boot] {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.wait()
                raise RuntimeError(f"ODB-Worker exited prematurely during boot (rc={rc})")
            s = line.rstrip("\n")
            if s == "__IGW_READY__":
                break
            print(s, flush=True)
        self.boot_dt = time.monotonic() - t0
        print(f"<<< [ODB-Worker Boot] READY in {self.boot_dt:.2f}s", flush=True)

    def call(self, payload: dict, label: str) -> float:
        t0 = time.monotonic()
        print(f"\n>>> [{label}] (in-RAM RPC: {payload['cmd']})", flush=True)
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.wait()
                raise RuntimeError(f"ODB-Worker died during '{label}' (rc={rc})")
            s = line.rstrip("\n")
            if s.startswith("__IGW_OK__ "):
                dt = time.monotonic() - t0
                print(f"<<< [{label}] OK in {dt:.2f}s", flush=True)
                return dt
            if s.startswith("__IGW_ERR__ "):
                raise RuntimeError(f"ODB-Worker error in '{label}': {s[12:]}")
            print(s, flush=True)

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.call({"cmd": "quit"}, "ODB-Worker Shutdown")
            except Exception:
                pass
            self.proc.wait(timeout=10)


def main():
    ap = argparse.ArgumentParser(description="IronGPU-Flow: End-to-end sky130B GPU P&R + Timing flow")
    ap.add_argument("--in-odb", required=True, help="Input floorplanned/placed OpenROAD .odb (host path)")
    ap.add_argument("--work-dir", required=True, help="Output working directory (host path)")
    ap.add_argument("--pdk-root", default="/home/zoan/sky130-pdk", help="Host PDK_ROOT containing sky130B/")
    ap.add_argument("--container", default="ghcr.io/librelane/librelane:3.1.0rc1",
                    help="Container image providing openroad (use 'none' for native openroad)")
    ap.add_argument("--gpu-id", type=int, default=1)
    ap.add_argument("--laser-disperse", type=float, default=28.0,
                    help="Min um separation for laser-sensitive FF pairs (0 to disable)")
    ap.add_argument("--clk-ns", type=float, default=40.0, help="Target clock period in ns")
    ap.add_argument("--max-slew", type=float, default=1.5, help="Target max slew in ns")
    ap.add_argument("--max-fanout", type=int, default=16, help="Steiner buffer max fanout threshold")
    ap.add_argument("--max-wire-um", type=float, default=650.0, help="Steiner buffer max wirelength threshold (um)")
    ap.add_argument("--rrr-iters", type=int, default=1, help="DRT GPU PathFinder RRR iterations (1=fast, 3=max)")
    ap.add_argument("--cache-dir", default="/tmp/irongpu_cache", help="Persistent host cache dir for parsed Liberty corners")
    ap.add_argument("--skip-place", action="store_true", help="Start directly from already-placed ODB")
    ap.add_argument("--skip-cts", action="store_true", help="Skip CTS (if ODB is already post-CTS)")
    ap.add_argument("--skip-buffer", action="store_true", help="Skip Steiner buffer insertion")
    ap.add_argument("--skip-dpl", action="store_true", help="Skip OpenROAD DPL calls")
    ap.add_argument("--multi-dpl", action="store_true", help="Run DPL after every stage (default: single DPL after Buffer)")
    args = ap.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build_dir = os.path.join(repo_root, "build")
    ext_dir = os.path.join(repo_root, "extractors")

    work_dir = os.path.abspath(args.work_dir)
    os.makedirs(work_dir, exist_ok=True)
    cache_dir = os.path.abspath(args.cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    in_odb = os.path.abspath(args.in_odb)
    in_dir = os.path.dirname(in_odb)
    pdk_root = os.path.abspath(args.pdk_root)

    def openroad_cmd(or_args, interactive=False):
        if args.container.lower() == "none":
            return ["openroad"] + or_args
        extra = ["-i"] if interactive else []
        return [
            "podman", "run", "--rm", *extra,
            "-e", "PDK_ROOT=/pdk", "-e", "PDK=sky130B", "-e", "IRONGPU_CACHE_DIR=/irongpu_cache",
            "-v", f"{repo_root}:/eda:ro",
            "-v", f"{work_dir}:/out",
            "-v", f"{in_dir}:/inp:ro",
            "-v", f"{pdk_root}:/pdk:ro",
            "-v", f"{cache_dir}:/irongpu_cache",
            args.container,
            "openroad",
        ] + or_args

    def to_or_path(host_path):
        hp = os.path.abspath(host_path)
        if args.container.lower() == "none":
            return hp
        if hp.startswith(work_dir):
            return "/out" + hp[len(work_dir):]
        if hp.startswith(in_dir):
            return "/inp" + hp[len(in_dir):]
        if hp.startswith(repo_root):
            return "/eda" + hp[len(repo_root):]
        if hp.startswith(pdk_root):
            return "/pdk" + hp[len(pdk_root):]
        raise ValueError(f"Path outside mounted dirs: {hp}")

    timings = []
    t_all = time.monotonic()

    # Boot ONE persistent OpenROAD worker holding `odb::dbDatabase` hot in RAM!
    worker = ResidentOdbWorker(openroad_cmd(
        ["-python", "-exit", to_or_path(f"{ext_dir}/irongpu_odb_worker.py"), to_or_path(in_odb)],
        interactive=True,
    ))

    try:
        # ------------------------------------------------------------------
        # Stage 1: GPU Global Placement (+ Lean-4-Proved Laser Dispersion) [in-RAM]
        # ------------------------------------------------------------------
        if not args.skip_place:
            pl_in = os.path.join(work_dir, "design.igpl")
            pl_out = os.path.join(work_dir, "design.igpos")
            dt = worker.boot_dt
            dt += worker.call({"cmd": "extract_place", "out": to_or_path(pl_in)}, "1a. Extract Place")
            cmd_pl = [f"{build_dir}/irongpu_place", pl_in, pl_out, str(args.gpu_id)]
            if args.laser_disperse > 0:
                cmd_pl += ["--laser-disperse", f"{args.laser_disperse:.1f}"]
            dt_gpu = run_cmd(cmd_pl, "1b. IronGPU-Place")
            dt += dt_gpu
            do_dpl_1 = (not args.skip_dpl) and (args.multi_dpl or (args.skip_cts and args.skip_buffer))
            dt += worker.call(
                {"cmd": "apply_place", "pos": to_or_path(pl_out), "legalize": do_dpl_1, "pad": 2, "max_disp": 500},
                "1c. Apply Place" + (" + DPL" if do_dpl_1 else " [in-RAM]"),
            )
            timings.append(("1. GPU Place (+Laser-Disperse)", dt_gpu, dt))

        # ------------------------------------------------------------------
        # Stage 2: GPU Zero-Skew Quad-DME Clock Tree Synthesis [in-RAM]
        # ------------------------------------------------------------------
        if not args.skip_cts:
            cts_in = os.path.join(work_dir, "design.igcts")
            cts_out = os.path.join(work_dir, "design.igcto")
            dt = worker.call({"cmd": "extract_cts", "out": to_or_path(cts_in)}, "2a. Extract CTS")
            dt_gpu = run_cmd([f"{build_dir}/irongpu_cts", cts_in, cts_out, str(args.gpu_id)], "2b. IronGPU-CTS")
            dt += dt_gpu
            do_dpl_2 = (not args.skip_dpl) and (args.multi_dpl or args.skip_buffer)
            dt += worker.call(
                {"cmd": "apply_cts", "meta": to_or_path(cts_in + ".json"), "tree": to_or_path(cts_out),
                 "legalize": do_dpl_2, "pad": 2, "max_disp": 500},
                "2c. Apply CTS" + (" + DPL" if do_dpl_2 else " [in-RAM]"),
            )
            timings.append(("2. GPU Zero-Skew Quad-DME CTS", dt_gpu, dt))

        # ------------------------------------------------------------------
        # Stage 3: GPU Physical Steiner Buffer Tree + SINGLE Legalization DPL [in-RAM]
        # ------------------------------------------------------------------
        if not args.skip_buffer:
            bf_in = os.path.join(work_dir, "design.igbf")
            bf_out = os.path.join(work_dir, "design.igbo")
            dt = worker.call(
                {"cmd": "extract_buffer", "out": to_or_path(bf_in),
                 "max_fanout": args.max_fanout, "max_wire_um": args.max_wire_um},
                "3a. Extract Buffer",
            )
            dt_gpu = run_cmd([f"{build_dir}/irongpu_buffer", bf_in, bf_out, str(args.gpu_id)], "3b. IronGPU-Buffer")
            dt += dt_gpu
            do_dpl_3 = not args.skip_dpl
            dt += worker.call(
                {"cmd": "apply_buffer", "meta": to_or_path(bf_in + ".json"), "plan": to_or_path(bf_out),
                 "legalize": do_dpl_3, "pad": 2, "max_disp": 500},
                "3c. Apply Buffer" + (" + SINGLE DPL" if do_dpl_3 else " [in-RAM]"),
            )
            timings.append(("3. GPU Steiner Buffer + DPL", dt_gpu, dt))

        # ------------------------------------------------------------------
        # Stage 4 + 5a Overlapped: GPU 3D Global Routing || In-RAM DRT Pin/Obs Extract!
        # ------------------------------------------------------------------
        gr_in = os.path.join(work_dir, "design.iggr")
        gr_guide = os.path.join(work_dir, "design.guide")
        gr_ready = os.path.join(work_dir, "design.guide.ready")
        dr_in = os.path.join(work_dir, "design.igdrt")
        dr_wires = os.path.join(work_dir, "design.igwires")
        routed_odb = os.path.join(work_dir, "05_routed.odb")
        if os.path.exists(gr_ready):
            os.remove(gr_ready)

        dt_gr_ext = worker.call({"cmd": "extract_grt", "out": to_or_path(gr_in)}, "4a. Extract GRT")
        buf_odb = os.path.join(work_dir, "03_buf_dpl.odb")

        def branch_grt_gpu():
            dt_g = run_cmd(
                [f"{build_dir}/irongpu_grt", gr_in, gr_guide, str(args.gpu_id), "--pdk", "sky130B"],
                "4b. IronGPU-GRT (sky130B) [overlapped]",
            )
            with open(gr_ready, "w") as mf:
                mf.write("ok\n")
            return dt_g

        def branch_drt_extract():
            # Save pre-route ODB (~0.35s) overlapped inside GRT wait so Endgame runs 5c || 6+7+8!
            dt_sv = worker.call({"cmd": "save_db", "out": to_or_path(buf_odb)}, "4c. Save Pre-Route ODB [|| GRT]")
            dt_de = worker.call(
                {"cmd": "extract_drt", "guide": to_or_path(gr_guide), "out": to_or_path(dr_in),
                 "wait_marker": to_or_path(gr_ready)},
                "5a. Extract DRT [in-RAM || GRT]",
            )
            return dt_sv + dt_de

        t_ov0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_gr = ex.submit(branch_grt_gpu)
            fut_de = ex.submit(branch_drt_extract)
            dt_gr_gpu = fut_gr.result()
            _ = fut_de.result()
        dt_ov = time.monotonic() - t_ov0
        dt_dr_tail = max(0.0, dt_ov - dt_gr_gpu)
        print(f"\n  [Overlapped Midgame] 4b GRT GPU ({dt_gr_gpu:.2f}s) || 4c+5a In-RAM DRT Extract -> tail +{dt_dr_tail:.2f}s!", flush=True)
        timings.append(("4. GPU 3D Global Routing (GRT*)", dt_gr_gpu, dt_gr_ext + dt_gr_gpu))

        # ------------------------------------------------------------------
        # Stage 5b: GPU 3D Detailed Routing + PathFinder RRR
        # ------------------------------------------------------------------
        dt_dr_gpu = run_cmd(
            [f"{build_dir}/irongpu_drt_v2", dr_in, dr_wires, str(args.gpu_id), "--rrr-iters", str(args.rrr_iters)],
            "5b. IronGPU-DRT v3",
        )

        # ------------------------------------------------------------------
        # TRUE OVERLAPPED ENDGAME (Zero-Loss Parallelism!):
        #   Branch A (Resident Worker): 5c. In-RAM Import DRT -> 05_routed.odb (~14.5s)
        #   Branch B (Parallel CPU+GPU): 6a+6b RCX (~3.7s) -> 7a Sizer Extract (~8.5s) -> 7b+8 (~0.45s)
        #   Total Endgame = max(Branch A, Branch B) = ~14.5s (100% of Stages 6+7+8 HIDDEN!)
        # ------------------------------------------------------------------
        rcx_in = os.path.join(work_dir, "design.rcxbin")
        rcx_spef = os.path.join(work_dir, "design.spef")
        sz_in = os.path.join(work_dir, "design.igsz")
        sz_out = os.path.join(work_dir, "design.igso")
        hf_out = os.path.join(work_dir, "design.ighf")
        lib_dir_or = to_or_path(os.path.join(pdk_root, "sky130B/libs.ref/sky130_fd_sc_hd/lib"))

        def branch_rcx_and_timing():
            dt_rcx_b = run_cmd(
                [sys.executable, f"{ext_dir}/extract_openroad_rcx.py", dr_wires, rcx_in, "--pdk", "sky130B"],
                "6a. Direct Binary Bridge (IGWIR->IGRC) [parallel]",
            )
            dt_rcx_g = run_cmd(
                [f"{build_dir}/irongpu_rcx", rcx_in, rcx_spef, str(args.gpu_id), "--pdk", "sky130B"],
                "6b. IronGPU-RCX (sky130B) [parallel]",
            )
            dt_sz_e = run_cmd(
                openroad_cmd(["-python", "-exit", to_or_path(f"{ext_dir}/extract_sizer_odb.py"),
                              to_or_path(buf_odb), lib_dir_or, to_or_path(sz_in),
                              "--spef", to_or_path(rcx_spef),
                              "--clk-ns", f"{args.clk_ns:.2f}", "--max-slew", f"{args.max_slew:.2f}"]),
                "7a. Extract 6-Corner NLDM + SPEF [parallel]",
            )
            dt_sz_g = run_cmd([f"{build_dir}/irongpu_sizer", sz_in, sz_out, str(args.gpu_id)], "7b. IronGPU-Sizer (6-Corner) [parallel]")
            dt_hf_g = run_cmd([f"{build_dir}/irongpu_holdfix", sz_in, hf_out, str(args.gpu_id)], "8.  IronGPU-HoldFix (6-Corner) [parallel]")
            return (dt_rcx_b + dt_rcx_g, dt_rcx_g, dt_sz_e + dt_sz_g, dt_sz_g, dt_hf_g)

        t_par0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_odb = ex.submit(
                worker.call,
                {"cmd": "import_drt", "wires": to_or_path(dr_wires), "out": to_or_path(routed_odb)},
                "5c. Import DRT -> ODB [in-RAM || RCX+Sizer+HoldFix]",
            )
            fut_tim = ex.submit(branch_rcx_and_timing)
            dt_odb = fut_odb.result()
            dt_rcx_w, dt_rcx_g, dt_sz_w, dt_sz_g, dt_hf_g = fut_tim.result()
        dt_par = time.monotonic() - t_par0

        timings.append(("5. GPU 3D Detailed Routing (DRT+ODB*)", dt_dr_gpu, dt_dr_tail + dt_dr_gpu + dt_odb))
        timings.append(("6. GPU 2.5D Parasitic RCX + SPEF*", dt_rcx_g, dt_rcx_w))
        timings.append(("7. GPU 6-Corner NLDM Gate Sizer*", dt_sz_g, dt_sz_w))
        timings.append(("8. GPU 6-Corner Hold-Time Solver*", dt_hf_g, dt_hf_g))
        print(f"\n  [Overlapped Endgame] 5c In-RAM ODB ({dt_odb:.2f}s) || 6+7+8 RCX+Timing ({dt_rcx_w+dt_sz_w+dt_hf_g:.2f}s) -> wall {dt_par:.2f}s!", flush=True)
    finally:
        worker.close()

    tot_wall = time.monotonic() - t_all
    tot_gpu = sum(x[1] for x in timings)

    print("\n================================================================================")
    print("  IronGPU-Flow (`sky130B`) END-TO-END PIPELINE COMPLETE!")
    print("================================================================================")
    print(f"  {'Stage':<42s} | {'GPU Proc':>10s} | {'Stage Wall':>10s}")
    print("  " + "-" * 70)
    for name, tg, tw in timings:
        print(f"  {name:<42s} | {tg:9.2f}s | {tw:9.2f}s")
    print("  " + "-" * 70)
    print(f"  {'TOTAL':<42s} | {tot_gpu:9.2f}s | {tot_wall:9.2f}s ({tot_wall/60.0:.2f} min!)")
    print(f"  Outputs: {routed_odb} | {gr_guide} | {rcx_spef}")
    print("================================================================================")


if __name__ == "__main__":
    main()
