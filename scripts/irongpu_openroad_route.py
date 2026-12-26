#!/usr/bin/env python3
"""
IronGPU-GR Drop-In OpenROAD / LibreLane Routing Driver
======================================================
Replaces multi-hour CPU FastRoute global routing with a ~15-20s GPU pass
(`irongpu_grt`) and feeds the resulting `.guide` file directly into OpenROAD
`read_guides` -> `detailed_route` -> `check_antennas` -> routed `.odb`/`.def`.

Example:
  python3 scripts/irongpu_openroad_route.py \
    --odb runs/rev35_tapeout/34-openroad-cts/chip_top.odb \
    --out-dir /tmp/rev35_irongpu_routed \
    --eda-dir /home/zoan/irongpu-eda \
    --gpu 0 --threads 32
"""
import argparse
import os
import subprocess
import sys
import time


def run(cmd, env=None):
    print(f"[IronGPU-Route] $ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, env=env)
    dt = time.time() - t0
    if r.returncode != 0:
        print(f"[IronGPU-Route] FAILED (rc={r.returncode}) after {dt:.2f}s", file=sys.stderr)
        sys.exit(r.returncode)
    print(f"[IronGPU-Route] Done in {dt:.2f}s", flush=True)
    return dt


def main():
    ap = argparse.ArgumentParser(description="Drop-in IronGPU-GR + OpenROAD Detailed Route driver")
    ap.add_argument("--odb", required=True, help="Post-CTS OpenROAD .odb path")
    ap.add_argument("--out-dir", required=True, help="Output directory for guide, routed ODB/DEF, and logs")
    ap.add_argument("--eda-dir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help="Path to irongpu-eda repository")
    ap.add_argument("--openroad-bin", default="openroad", help="OpenROAD binary (or container wrapper)")
    ap.add_argument("--gpu", type=int, default=0, help="GPU device index for irongpu_grt")
    ap.add_argument("--pdk", default="gf180mcu", choices=["gf180mcu", "sky130B"], help="Target PDK (gf180mcu or sky130B)")
    ap.add_argument("--pdk-root", default="/home/zoan/sky130-pdk", help="Host PDK_ROOT when --container is set")
    ap.add_argument("--threads", type=int, default=16, help="CPU threads for OpenROAD detailed_route")
    ap.add_argument("--droute-end-iter", type=int, default=64, help="Max detailed_route iterations")
    ap.add_argument("--container", default="", help="Optional podman/docker image (e.g. ghcr.io/librelane/librelane:3.1.0rc1)")
    ap.add_argument("--mount", action="append", default=[], help="Extra -v host:cont mounts when --container is set")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    grt_bin = os.path.join(args.out_dir, "design.grtbin")
    guide_path = os.path.join(args.out_dir, "irongpu.guide")
    tcl_path = os.path.join(args.out_dir, "run_drt.tcl")
    out_odb = os.path.join(args.out_dir, "chip_top_routed.odb")
    out_def = os.path.join(args.out_dir, "chip_top_routed.def")

    def wrap_or(or_args):
        if not args.container:
            return [args.openroad_bin] + or_args
        cmd = ["podman", "run", "--rm"]
        if args.pdk == "sky130B":
            cmd += ["-e", "PDK_ROOT=/pdk", "-e", "PDK=sky130B", "-v", f"{os.path.abspath(args.pdk_root)}:/pdk:ro"]
        for m in args.mount:
            cmd += ["-v", m]
        cmd += ["-v", f"{args.eda_dir}:{args.eda_dir}", "-v", f"{args.out_dir}:{args.out_dir}"]
        odb_dir = os.path.dirname(os.path.abspath(args.odb))
        cmd += ["-v", f"{odb_dir}:{odb_dir}", args.container, "openroad"] + or_args
        return cmd

    t_total = time.time()
    # Step 1: Extract OpenROAD ODB -> IronGPU-GR binary
    t_ext = run(wrap_or(["-python", os.path.join(args.eda_dir, "extractors/extract_openroad_grt.py"),
                         os.path.abspath(args.odb), grt_bin]))

    # Step 2: Run 3D GPU Global Router (IronGPU-GR)
    grt_cmd = [os.path.join(args.eda_dir, "build/irongpu_grt"), grt_bin, guide_path, str(args.gpu)]
    if args.pdk == "sky130B":
        grt_cmd += ["--pdk", "sky130B"]
    t_grt = run(grt_cmd)

    # Step 3: Load IronGPU-GR guides into OpenROAD & run Detailed Route + Antenna Check!
    tcl = f"""
set_thread_count {args.threads}
read_db "{os.path.abspath(args.odb)}"
read_guides "{guide_path}"
detailed_route \\
  -output_drc "{os.path.join(args.out_dir, 'drt.drc')}" \\
  -output_maze "{os.path.join(args.out_dir, 'maze.log')}" \\
  -droute_end_iter {args.droute_end_iter} \\
  -verbose 1
check_antennas -report_file "{os.path.join(args.out_dir, 'antenna.rpt')}"
write_db "{out_odb}"
write_def "{out_def}"
exit
"""
    with open(tcl_path, "w") as f:
        f.write(tcl)

    t_drt = run(wrap_or(["-exit", "-no_splash", tcl_path]))
    print("=" * 74)
    print(f"  IronGPU-GR Drop-In Route Complete!")
    print(f"  Extract: {t_ext:.2f}s | IronGPU-GR (GPU): {t_grt:.2f}s | OpenROAD DRT: {t_drt:.2f}s | Total: {time.time()-t_total:.2f}s")
    print(f"  Routed ODB: {out_odb}")
    print(f"  Routed DEF: {out_def}")
    print("=" * 74)


if __name__ == "__main__":
    main()
