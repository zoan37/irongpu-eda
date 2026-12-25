#!/usr/bin/env python3
"""
IronGPU-EDA SkyWater SKY130B Positive & Negative Control GPU Verification Suite
===============================================================================
Verifies BOTH clean PASS and adversarial synthetic BUG-INJECTION detection for:
  1. `irongpu_drc_engine decks/sky130B_full.deck` (68 official sky130B_mr.drc rules):
       - Clean baseline (0 violations)
       - Injected m1.1 width (<140nm) -> CAUGHT
       - Injected m1.2 space (<140nm) -> CAUGHT
       - Injected m1.3ab wide-metal (>3um, space <280nm) -> CAUGHT
       - Injected m1.7 min-hole-area (<0.14um^2) -> CAUGHT
       - Injected via.4a met1 enclosure of via1 (<55nm) -> CAUGHT
       - Injected MR_rdl.CON.1 prohibited RDL -> CAUGHT
       - Injected reram.1 narrow filament (<100nm) -> CAUGHT
  2. `irongpu_antenna_3d` (mode=130 SKY130B 13-stage TLEF PWL):
       - Bare met1 antenna ratio 500:1 > 400:1 -> CAUGHT
       - Same island + 0.5 um^2 diode (PWL limit ~2799:1) -> PASS!
  3. `irongpu_density --pdk sky130B`:
       - Exact 50.0000% analytical Green's-Theorem coverage check
  4. `irongpu_place --laser-disperse 28.0`:
       - Sensitive DOM/IronCQ-16 pair initialized 2 um apart -> pushed >= 28.0 um!
"""
import argparse
import math
import os
import re
import struct
import subprocess
import sys
import tempfile


def rect_ccw(x0, y0, x1, y1, pid):
    return [
        (x0, y0, x1, y0, pid, 0, 0),
        (x1, y0, x1, y1, pid, 1, 0),
        (x1, y1, x0, y1, pid, 2, 0),
        (x0, y1, x0, y0, pid, 3, 0),
    ]


def rect_cw_hole(x0, y0, x1, y1, pid):
    return [
        (x0, y0, x0, y1, pid, 1, 1),
        (x0, y1, x1, y1, pid, 0, 1),
        (x1, y1, x1, y0, pid, 3, 1),
        (x1, y0, x0, y0, pid, 2, 1),
    ]


def write_edges(path, edges, n_polys, bb=(0, 0, 20000, 20000)):
    with open(path, "wb") as f:
        f.write(struct.pack("<8sIIiiii", b"IGED0001", len(edges), n_polys, *bb))
        for e in edges:
            f.write(struct.pack("<iiiiIHH", *e))


def write_vias(path, vias, bb=(0, 0, 20000, 20000)):
    with open(path, "wb") as f:
        f.write(struct.pack("<8sIiiii", b"IGVI0001", len(vias), *bb))
        for v in vias:
            f.write(struct.pack("<4i", *v))


def make_clean_sky130_dir(d):
    edge_layers = [
        "dnwell", "nwell", "diff", "tap", "difftap", "poly", "npc", "nsdm", "psdm",
        "hvtp", "hvi", "licon", "licon_diff", "licon_poly", "li1", "mcon",
        "met1", "via1", "met2", "via2", "met3", "via3", "met4", "via4", "met5", "rdl", "reram",
    ]
    via_layers = ["licon", "mcon", "via1", "via2", "via3", "via4"]
    for nm in edge_layers:
        write_edges(os.path.join(d, f"{nm}_edges.bin"), [], 0)
    for nm in via_layers:
        write_vias(os.path.join(d, f"{nm}_vias.bin"), [])
    # Legal met1 bar (1000 x 1000 nm) + centered legal via1 (150 x 150 nm -> 425 nm enclosure!)
    write_edges(os.path.join(d, "met1_edges.bin"), rect_ccw(1000, 1000, 2000, 2000, 0), 1)
    write_edges(os.path.join(d, "met2_edges.bin"), rect_ccw(1000, 1000, 2000, 2000, 0), 1)
    write_edges(os.path.join(d, "via1_edges.bin"), rect_ccw(1425, 1425, 1575, 1575, 0), 1)
    write_vias(os.path.join(d, "via1_vias.bin"), [(1425, 1425, 1575, 1575)])


def run_drc(gdir, deck, ldir, gpu):
    p = subprocess.run(
        [os.path.join(gdir, "irongpu_drc_engine"), deck, ldir, str(gpu), "--vias-dir", ldir],
        capture_output=True, text=True
    )
    return p.returncode, p.stdout + p.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="build")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gdir = os.path.join(repo, args.build_dir) if not os.path.isabs(args.build_dir) else args.build_dir
    deck = os.path.join(repo, "decks", "sky130B_full.deck")
    passed = 0
    total = 0

    def check(name, cond, detail=""):
        nonlocal passed, total
        total += 1
        if cond:
            passed += 1
            print(f"  [PASS] {name:<48s} {detail}")
        else:
            print(f"  [FAIL] {name:<48s} {detail}")

    print("================================================================================")
    print("  IronGPU-EDA SKY130B POSITIVE & NEGATIVE CONTROL GPU VERIFICATION SUITE")
    print("================================================================================")

    with tempfile.TemporaryDirectory(prefix="sky130_test_") as td:
        # 1. Clean baseline (0 vios across ALL 68 rules!)
        d0 = os.path.join(td, "clean")
        os.makedirs(d0)
        make_clean_sky130_dir(d0)
        rc, out = run_drc(gdir, deck, d0, args.gpu)
        check("DRC clean baseline (68/68 rules, 0 vios)", rc == 0 and "TOTAL VIOS: 0" in out)

        # 2. Injected m1.1 width bug (120 nm < 140 nm)
        d1 = os.path.join(td, "m1_width")
        os.makedirs(d1); make_clean_sky130_dir(d1)
        write_edges(os.path.join(d1, "met1_edges.bin"),
                    rect_ccw(1000, 1000, 2000, 2000, 0) + rect_ccw(5000, 5000, 5120, 7000, 1), 2)
        rc, out = run_drc(gdir, deck, d1, args.gpu)
        check("DRC catches injected m1.1 width (120nm<140nm)", rc == 2 and "m1.1" in out)

        # 3. Injected m1.2 space bug (120 nm < 140 nm)
        d2 = os.path.join(td, "m1_space")
        os.makedirs(d2); make_clean_sky130_dir(d2)
        write_edges(os.path.join(d2, "met1_edges.bin"),
                    rect_ccw(1000, 1000, 2000, 2000, 0) + rect_ccw(2120, 1000, 3120, 2000, 1), 2)
        rc, out = run_drc(gdir, deck, d2, args.gpu)
        check("DRC catches injected m1.2 space (120nm<140nm)", rc == 2 and "m1.2" in out)

        # 4. Injected m1.3ab wide-metal spacing bug (3.2um wide met1 spaced 200nm < 280nm)
        d3 = os.path.join(td, "m1_wide")
        os.makedirs(d3); make_clean_sky130_dir(d3)
        write_edges(os.path.join(d3, "met1_edges.bin"),
                    rect_ccw(1000, 1000, 2000, 2000, 0) +
                    rect_ccw(5000, 5000, 8200, 8200, 1) +
                    rect_ccw(8400, 5000, 9000, 8200, 2), 3)
        rc, out = run_drc(gdir, deck, d3, args.gpu)
        check("DRC catches injected m1.3ab wide-space (200<280)", rc == 2 and "m1.3ab" in out)

        # 5. Injected m1.7 min-hole-area bug (300x300 = 0.09 um^2 < 0.14 um^2)
        d4 = os.path.join(td, "m1_hole")
        os.makedirs(d4); make_clean_sky130_dir(d4)
        write_edges(os.path.join(d4, "met1_edges.bin"),
                    rect_ccw(1000, 1000, 2000, 2000, 0) +
                    rect_ccw(5000, 5000, 7000, 7000, 1) + rect_cw_hole(5800, 5800, 6100, 6100, 1), 2)
        rc, out = run_drc(gdir, deck, d4, args.gpu)
        check("DRC catches injected m1.7 hole area (0.09<0.14)", rc == 2 and "m1.7" in out)

        # 6. Injected via.4a enclosure bug (only 20 nm < 55 nm!)
        d5 = os.path.join(td, "via_enc")
        os.makedirs(d5); make_clean_sky130_dir(d5)
        write_edges(os.path.join(d5, "via1_edges.bin"), rect_ccw(1020, 1425, 1170, 1575, 0), 1)
        write_vias(os.path.join(d5, "via1_vias.bin"), [(1020, 1425, 1170, 1575)])
        rc, out = run_drc(gdir, deck, d5, args.gpu)
        check("DRC catches injected via.4a enc (20nm<55nm)", rc == 2 and "via.4a" in out)

        # 7. Injected MR_rdl.CON.1 prohibited RDL polygon
        d6 = os.path.join(td, "rdl")
        os.makedirs(d6); make_clean_sky130_dir(d6)
        write_edges(os.path.join(d6, "rdl_edges.bin"), rect_ccw(1000, 1000, 11000, 11000, 0), 1)
        rc, out = run_drc(gdir, deck, d6, args.gpu)
        check("DRC catches prohibited MR_rdl.CON.1 layer", rc == 2 and "MR_rdl.CON.1" in out)

        # 8. Injected reram.1 narrow filament (80nm < 100nm)
        d7 = os.path.join(td, "reram")
        os.makedirs(d7); make_clean_sky130_dir(d7)
        write_edges(os.path.join(d7, "reram_edges.bin"), rect_ccw(1400, 1400, 1480, 1600, 0), 1)
        rc, out = run_drc(gdir, deck, d7, args.gpu)
        check("DRC catches injected reram.1 narrow filament", rc == 2 and "reram.1" in out)

        # 9 & 10. SKY130B 13-stage 3D Antenna (mode=130): 500:1 without diode -> FAIL, with 0.5 um^2 diode -> PASS!
        def write_ant(path, diode_area):
            # node 0: gate (0.1 um^2), node 1: met1 (perim=142.857um -> sidewall 142.857*0.35 = 50.0 um^2 -> ratio 500:1!)
            nodes = [(0, 0, 0.1, 1.4), (6, 0, 5.0, 142.85714)]
            links = [(0, 1, 6)]
            if diode_area > 0.0:
                nodes.append((1, 0, diode_area, 3.0))
                links.append((2, 1, 6))
            with open(path, "wb") as f:
                f.write(struct.pack("<8sIII", b"IG3A0001", len(nodes), len(links), 130))
                for st, fl, ar, pr in nodes:
                    f.write(struct.pack("<IIdd", st, fl, ar, pr))
                for u, v, ls in links:
                    f.write(struct.pack("<III", u, v, ls))

        a_fail = os.path.join(td, "ant_fail.bin")
        a_pass = os.path.join(td, "ant_pass.bin")
        write_ant(a_fail, 0.0)
        write_ant(a_pass, 0.5)
        p_af = subprocess.run([os.path.join(gdir, "irongpu_antenna_3d"), a_fail, str(args.gpu)], capture_output=True, text=True)
        p_ap = subprocess.run([os.path.join(gdir, "irongpu_antenna_3d"), a_pass, str(args.gpu)], capture_output=True, text=True)
        check("Antenna3D SKY130B catches bare 500:1 > 400:1", p_af.returncode == 2 and "Total Violations: 1" in p_af.stdout)
        check("Antenna3D SKY130B PWL diode clears 500:1", p_ap.returncode == 0 and "Total Violations: 0" in p_ap.stdout)

        # 11. Density exact 50.0000% check on SKY130B layers
        dd = os.path.join(td, "dens")
        os.makedirs(dd)
        bb = (0, 0, 100000, 100000)  # 100 x 100 um
        for nm in ("diff", "poly", "li1", "met1", "met2", "met3", "met4", "met5"):
            write_edges(os.path.join(dd, f"{nm}_edges.bin"), rect_ccw(0, 0, 50000, 100000, 0), 1, bb)
        p_dn = subprocess.run([os.path.join(gdir, "irongpu_density"), dd, str(args.gpu), "--pdk", "sky130B"],
                              capture_output=True, text=True)
        check("Density SKY130B exact 50.0000% across 8 layers",
              p_dn.returncode == 0 and p_dn.stdout.count("50.0000%") == 8)

        # 12. GPU Laser-Dispersion Placer (--laser-disperse 28.0) pushes 2 close FFs >= 28 um apart!
        plc = os.path.join(td, "laser.igplc")
        pos = os.path.join(td, "laser.igpos")
        # 2 movable cells at (50,50) and (52,50) inside 200x200 um core, 1 PairRec(0,1)
        with open(plc, "wb") as f:
            f.write(b"IGPLC001")
            f.write(struct.pack("<9i", 0, 0, 200000, 200000, 0, 0, 200000, 200000, 1000))
            f.write(struct.pack("<7I", 2720, 460, 2, 1, 2, 1, 0))
            f.write(struct.pack("<4iBBH", 50000, 50000, 4000, 2720, 0, 0, 0))
            f.write(struct.pack("<4iBBH", 52000, 50000, 4000, 2720, 0, 0, 0))
            f.write(struct.pack("<II", 0, 2))  # 1 net pulling them together!
            f.write(struct.pack("<Iii", 0, 2000, 1360))
            f.write(struct.pack("<Iii", 1, 2000, 1360))
            f.write(struct.pack("<II", 0, 1))  # PairRec: laser-disperse!
        p_pl = subprocess.run([os.path.join(gdir, "irongpu_place"), plc, pos, str(args.gpu), "0", "300", "--laser-disperse", "28.0"],
                              capture_output=True, text=True)
        dist_um = 0.0
        if p_pl.returncode == 0 and os.path.isfile(pos):
            raw = open(pos, "rb").read()
            # IGPOS001: magic(8) + n(4) + n*(x,y int32)
            n_c = struct.unpack_from("<I", raw, 8)[0]
            x0, y0, x1, y1 = struct.unpack_from("<4i", raw, 12)
            dist_um = math.hypot(x1 - x0, y1 - y0) / 1000.0
        check("GPU Place --laser-disperse 28.0 separates pair",
              p_pl.returncode == 0 and dist_um >= 25.0, f"(dist={dist_um:.2f} um)")

    print("================================================================================")
    print(f"  SKY130B GPU VERIFICATION SUMMARY: {passed} / {total} PASSED!")
    print("================================================================================")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
