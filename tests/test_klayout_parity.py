#!/usr/bin/env python3
"""
IronGPU-EDA vs Official KLayout (wafer.space GF180MCU) Differential Parity Test Suite

Generates identical synthetic GF180MCU GDSII layouts (both clean passing and
deliberately violating single foundry rules), runs BOTH:
  1. Official wafer.space GF180MCU KLayout DRC / Antenna inside
     ghcr.io/wafer-space/gf180mcu-precheck:latest
  2. IronGPU-EDA GPU engines (irongpu_gds_audit, irongpu_drc_engine, irongpu_antenna_3d)
and asserts 100% PASS/FAIL parity with STRICT exit-code enforcement:
  - KLayout MUST exit 0 and emit a valid "DRC RESULT:" line (crashes fail!)
  - IronGPU MUST exit 0 on CLEAN and EXACTLY exit 2 on FAIL (infra errors rc=1 fail!)
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile


def gds_real8(val):
    if val == 0.0:
        return b"\x00" * 8
    sign = 0x80 if val < 0 else 0
    v = abs(val)
    exp = 0
    while v >= 1.0:
        v /= 16.0; exp += 1
    while v < 1.0 / 16.0:
        v *= 16.0; exp -= 1
    mant = int(round(v * (1 << 56)))
    if mant >= (1 << 56):
        mant >>= 4; exp += 1
    return bytes([sign | ((exp + 64) & 0x7F)]) + mant.to_bytes(7, "big")


def gds_rec(rtype, dtype, payload=b""):
    if len(payload) % 2 == 1:
        payload += b"\x00"
    return struct.pack(">HBB", 4 + len(payload), rtype, dtype) + payload


def make_gds(polys, top_name="chip_top", dbu_m=1e-9):
    out = bytearray()
    out += gds_rec(0x00, 0x02, struct.pack(">H", 600))
    out += gds_rec(0x01, 0x02, b"\x00" * 24)
    out += gds_rec(0x02, 0x06, b"PARITYLIB")
    out += gds_rec(0x03, 0x05, gds_real8(1e-3) + gds_real8(dbu_m))
    out += gds_rec(0x05, 0x02, b"\x00" * 24)
    out += gds_rec(0x06, 0x06, top_name.encode())
    for layer, dtype, pts in polys:
        out += gds_rec(0x08, 0x00)
        out += gds_rec(0x0D, 0x02, struct.pack(">h", layer))
        out += gds_rec(0x0E, 0x02, struct.pack(">h", dtype))
        xy = b"".join(struct.pack(">ii", x, y) for x, y in pts)
        out += gds_rec(0x10, 0x03, xy)
        out += gds_rec(0x11, 0x00)
    out += gds_rec(0x07, 0x00)
    out += gds_rec(0x04, 0x00)
    return bytes(out)


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def run_klayout_rule(container, gds_path, deck_tag, out_dir):
    cmd = [
        "podman", "run", "--rm", "--network=none",
        "-v", f"{os.path.dirname(gds_path)}:/in:ro",
        "-v", f"{out_dir}:/out",
        container,
        "klayout", "-b", "-zz",
        "-r", "/workspace/gf180mcu/gf180mcuD/libs.tech/klayout/tech/drc/gf180mcu.drc",
        "-rd", f"input=/in/{os.path.basename(gds_path)}",
        "-rd", "topcell=chip_top",
        "-rd", "report=/out/out.lyrdb",
        "-rd", f"decks={deck_tag}",
        "-rd", "variant=gf180mcuD",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    txt = p.stdout + p.stderr
    if p.returncode != 0 or "DRC RESULT:" not in txt:
        raise RuntimeError(f"KLayout execution failed (rc={p.returncode}): {txt[-400:]}")
    if "DRC RESULT: SUCCESS (0 violations)" in txt:
        return True, txt
    if "DRC RESULT: FAILURE" in txt:
        return False, txt
    raise RuntimeError(f"Unexpected KLayout output: {txt[-400:]}")


def main():
    ap = argparse.ArgumentParser(description="IronGPU-EDA vs Official KLayout Differential Parity Suite")
    ap.add_argument("--build-dir", default="build")
    ap.add_argument("--repo-dir", default=".")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--container", default="ghcr.io/wafer-space/gf180mcu-precheck:latest")
    args = ap.parse_args()

    # mode: "drc" -> extract_gf180_layers.py + irongpu_drc_engine
    #       "gds" -> irongpu_gds_audit
    #       "ant3d" -> extract_antenna_3d.py + irongpu_antenna_3d
    cases = [
        # --- BEOL Metal1 ---
        ("M1-CLEAN: 500nm Metal1 spaced 300nm", "drc", "metal1",
         "M1.1 WIDTH Metal1 - 230 0\nM1.2a SPACE Metal1 - 230 0\nM1.3 MIN_AREA Metal1 - 144400 0",
         [(34, 0, rect(0, 0, 500, 500)), (34, 0, rect(800, 0, 1300, 500))], True),

        ("M1-CORNER-FAIL: 141nm corner-to-corner < 230nm", "drc", "metal1",
         "M1.2a SPACE Metal1 - 230 0",
         [(34, 0, rect(0, 0, 500, 500)), (34, 0, rect(600, 600, 1100, 1100))], False),

        ("M1-WIDTH-FAIL: 200nm Metal1 < 230nm (M1.1)", "drc", "metal1",
         "M1.1 WIDTH Metal1 - 230 0",
         [(34, 0, rect(0, 0, 200, 2000))], False),

        ("M1-NECK-FAIL: Merged squares 70.7nm corner neck (M1.1)", "drc", "metal1",
         "M1.1 WIDTH Metal1 - 230 0",
         [(34, 0, rect(0, 0, 500, 500)), (34, 0, rect(450, 450, 950, 950))], False),

        ("M1-WIDE-FAIL: Two 11um squares spaced 250nm < 300nm (M1.2b)", "drc", "metal1",
         "M1.2b WIDE_SPACE Metal1 - 10000 300",
         [(34, 0, rect(0, 0, 11000, 11000)), (34, 0, rect(11250, 0, 22250, 11000))], False),

        ("M1-AREA-FAIL: 250x250nm island 0.0625 < 0.1444 um^2 (M1.3)", "drc", "metal1",
         "M1.3 MIN_AREA Metal1 - 144400 0",
         [(34, 0, rect(0, 0, 250, 250))], False),

        # --- BEOL MetalTop (11K Metal5) ---
        ("MT-WIDE-NARROW-FAIL: 11um + 1um Metal5 @ 500nm < 600nm", "drc", "metaltop",
         "MT.2b WIDE_SPACE Metal5 - 10000 600",
         [(81, 0, rect(0, 0, 11000, 11000)), (81, 0, rect(11500, 0, 12500, 11000))], False),

        ("MT-AREA-FAIL: 500x500nm Metal5 0.25 < 0.5625 um^2 (MT.4)", "drc", "metaltop",
         "MT.4 MIN_AREA Metal5 - 562500 0",
         [(81, 0, rect(0, 0, 500, 500))], False),

        # --- BEOL Via1 ---
        ("V1-4x4-ASYM-FAIL: 4x4 Via1 array (300nm H x 360nm V) (V1.2b)", "drc", "via1",
         "V1.1_2 VIA_ARRAY Via1 - 260 260:360",
         [(34, 0, rect(-200, -200, 3500, 3500)), (36, 0, rect(-200, -200, 3500, 3500))] +
         [(35, 0, rect(ix * 560, iy * 620, ix * 560 + 260, iy * 620 + 260)) for ix in range(4) for iy in range(4)],
         False),

        ("V1-FLOAT-FAIL: Floating Via1 outside Metal1/Metal2", "drc", "via1",
         "V1.3 EXACT_EOL_ENCLOSING Metal1 Via1 0 60\nV1.4 EXACT_EOL_ENCLOSING Metal2 Via1 10 60",
         [(34, 0, rect(0, 0, 1000, 1000)), (36, 0, rect(0, 0, 1000, 1000)),
          (35, 0, rect(5000, 5000, 5260, 5260))], False),

        ("V1-WIDE-CLEAN: Via1 w/ 55nm overlap in 370nm Metal1/Metal2", "drc", "via1",
         "V1.1_2 VIA_ARRAY Via1 - 260 260:360\nV1.3 EXACT_EOL_ENCLOSING Metal1 Via1 0 60\nV1.4 EXACT_EOL_ENCLOSING Metal2 Via1 10 60",
         [(34, 0, rect(0, 0, 370, 370)), (36, 0, rect(0, 0, 370, 370)),
          (35, 0, rect(55, 55, 315, 315))], True),

        ("V1-BOUNDARY-FAIL: Two Via1 cuts straddling x=2000nm @ 200nm", "drc", "via1",
         "V1.1_2 VIA_ARRAY Via1 - 260 260:360",
         # Anchor metal at x=0 so dx0=0 and x=1800 (cell 0) vs x=2260 (cell 1) genuinely straddles cell boundary!
         [(34, 0, rect(0, -200, 2800, 600)), (36, 0, rect(0, -200, 2800, 600)),
          (35, 0, rect(2260, 0, 2520, 260)), (35, 0, rect(1800, 0, 2060, 260))], False),

        # --- FEOL COMP & Contact (via full contextual extract_gf180_layers.py!) ---
        ("COMP-AREA-FAIL: 400x400nm COMP 0.16 < 0.2025 um^2 (DF.9)", "drc", "comp",
         "DF.9 MIN_AREA COMP - 202500 0",
         [(22, 0, rect(0, 0, 400, 400))], False),

        ("COMP-2HOLE-FAIL: Two 0.16um^2 holes in COMP (DF.10)", "drc", "comp",
         "DF.10 MIN_HOLE_AREA COMP - 260000 0",
         # Outer COMP [0..3000]x[0..2000] with TWO 400x400nm (0.16 um^2) holes!
         [(22, 0, rect(0, 0, 3000, 400)), (22, 0, rect(0, 800, 3000, 2000)),
          (22, 0, rect(0, 0, 400, 2000)), (22, 0, rect(800, 0, 1400, 2000)),
          (22, 0, rect(1800, 0, 3000, 2000))], False),

        ("CO-SIZE-FAIL: 200x200nm Contact != 220x220nm (CO.1)", "drc", "contact",
         "CO.1_2 VIA_ARRAY Contact - 220 250:280",
         [(22, 0, rect(0, 0, 1000, 1000)), (34, 0, rect(0, 0, 1000, 1000)),
          (33, 0, rect(300, 300, 500, 500))], False),

        ("CO-ENC-FAIL: COMP overlap of Contact 50nm < 70nm (CO.4)", "drc", "contact",
         "CO.4 ENCLOSING COMP Contact_COMP 70 70",
         [(22, 0, rect(0, 0, 1000, 1000)), (34, 0, rect(0, 0, 1000, 1000)),
          (33, 0, rect(50, 300, 270, 520))], False),

        # --- Geometry OFFGRID & ACUTE (non-45-deg) ---
        ("GEOM-OFFGRID-FAIL: 1nm off 5nm grid on Metal1 (OFFGRID)", "gds", "geom", "",
         [(34, 0, rect(1, 0, 501, 500))], False),

        ("GEOM-NON45-FAIL: Non-45-deg edge on Metal1 (ACUTE)", "gds", "geom", "",
         [(34, 0, [(0, 0), (1000, 0), (300, 500), (0, 0)])], False),

        ("GEOM-45DEG-CLEAN: Legal 45-deg chamfered Metal1 octagon", "gds", "geom", "",
         [(34, 0, [(200, 0), (800, 0), (1000, 200), (1000, 800),
                   (800, 1000), (200, 1000), (0, 800), (0, 200), (200, 0)])], True),

        # --- Bottom-Up 3D Plasma Antenna (official KLayout antenna.rb vs extract_antenna_3d + irongpu_antenna_3d!) ---
        ("ANT3D-M1-FAIL: Long floating M1 bar (540:1 > 400:1) on gate", "ant3d", "antenna", "",
         # Thin 3.3V gate: COMP [0..1000]x[0..1000] + Poly2 [300..800]x[-500..1500] -> gate = 0.50 um^2
         # Contact on Poly2 at [440..660]x[1100..1320], huge Metal1 bar 250um x 0.5um (perim=501um -> 501*0.54/0.5=541 > 400!)
         [(22, 0, rect(0, 0, 1000, 1000)),
          (30, 0, rect(300, -500, 800, 1500)),
          (33, 0, rect(440, 1100, 660, 1320)),
          (34, 0, rect(400, 1050, 250400, 1550))], False),

        ("ANT3D-M1-DIODE-CLEAN: Same M1 bar clamped by M1 N+ diode", "ant3d", "antenna", "",
         [(22, 0, rect(0, 0, 1000, 1000)),
          (30, 0, rect(300, -500, 800, 1500)),
          (33, 0, rect(440, 1100, 660, 1320)),
          # Protection N+ diode COMP [2000..4000]x[0..2000] (4.0 um^2) tied directly to Metal1!
          (22, 0, rect(2000, 0, 4000, 2000)),
          (32, 0, rect(1800, -200, 4200, 2200)),
          (33, 0, rect(2500, 1100, 2720, 1320)),
          (34, 0, rect(400, 1050, 250400, 1550))], True),

        # [22-26] Round 3 3-Engine Differential Parity Cases (Bowtie, Legal Corner Cuts, Clean NMOS, Straddling Contact!)
        ("M1-BOWTIE-FAIL (Corner-touching M1 pinch)", "drc", "metal1",
         "M1.2a SPACE Metal1 - 230 0",
         [(34, 0, rect(0, 0, 1000, 1000)), (34, 0, rect(1000, 1000, 2000, 2000))], False),
        ("M1-OUTERCUT-CLEAN (Legal 50x50 outer cut on 1um M1)", "drc", "metal1",
         "M1.1 WIDTH Metal1 - 230 0\nM1.2a SPACE Metal1 - 230 0",
         [(34, 0, rect(0, 0, 1000, 950)), (34, 0, rect(0, 0, 950, 1000))], True),
        ("M1-INNERSTEP-CLEAN (Legal 50x50 inner step on L-M1)", "drc", "metal1",
         "M1.1 WIDTH Metal1 - 230 0\nM1.2a SPACE Metal1 - 230 0",
         [(34, 0, rect(0, 0, 1000, 500)), (34, 0, rect(0, 0, 500, 1000)), (34, 0, rect(0, 0, 550, 550))], True),
        ("PL5A-NMOS-CLEAN (Clean 3.3V NMOS crossing Poly2/COMP)", "drc", "poly2",
         "PL.5a_LV SEPARATION Poly2_LV COMP_LV 100 1",
         [(22, 0, rect(0, 0, 1000, 1000)), (30, 0, rect(360, -220, 640, 1220))], True),
        ("CO-STRADDLE-FAIL (Contact straddling COMP & Poly2)", "drc", "contact",
         "CO.3 ENCLOSING Poly2 Contact_Poly 70 70\nCO.4 ENCLOSING COMP Contact_COMP 70 70",
         [(22, 0, rect(-1000, -1000, 60, 1000)), (30, 0, rect(160, -1000, 1000, 1000)),
          (33, 0, rect(0, 0, 220, 220)), (34, 0, rect(-100, -100, 320, 320))], False),

        # [27-29] Round 4 3-Engine Differential Parity Cases (0nm Touching DF.16, DNwell-Crossing DF.19, 45-deg Narrow M1!)
        ("DF16-TOUCH-FAIL (0nm Nwell touching outside NCOMP)", "drc", "comp",
         "DF.16_LV SEPARATION Nwell_LV NCOMP_out_NW_LV 430 1",
         [(21, 0, rect(0, 0, 10000, 10000)), (22, 0, rect(10000, 3000, 12000, 5000)),
          (32, 0, rect(9800, 2800, 12200, 5200))], False),
        ("DF19-CROSS-FAIL (NCOMP crossing DNwell boundary)", "drc", "comp",
         "DF.19_LV SEPARATION DNwell NCOMP_out_NW_LV 3200 1",
         [(12, 0, rect(0, 0, 20000, 20000)), (22, 0, rect(19000, 5000, 21000, 6000)),
          (32, 0, rect(18800, 4800, 21200, 6200))], False),
        ("M1-45RECT-FAIL (45-deg 141nm narrow M1 rectangle)", "drc", "metal1",
         "M1.1 WIDTH Metal1 - 230 0",
         [(34, 0, [(0, 1000), (1000, 0), (1100, 100), (100, 1100), (0, 1000)])], False),
    ]

    print("=" * 78)
    print("  IronGPU-EDA vs OFFICIAL KLAYOUT GF180MCU DIFFERENTIAL PARITY SUITE")
    print("=" * 78)

    passed = 0
    failed = 0
    with tempfile.TemporaryDirectory(prefix="irongpu_klayout_parity_") as tmp:
        for idx, (name, mode, kl_deck, ir_deck, polys, expect_clean) in enumerate(cases):
            cdir = os.path.join(tmp, f"case_{idx}")
            odir = os.path.join(cdir, "out")
            ldir = os.path.join(cdir, "layers")
            os.makedirs(odir); os.makedirs(ldir)
            gds = os.path.join(cdir, "test.gds")
            open(gds, "wb").write(make_gds(polys))

            # 1. Run official KLayout inside wafer.space container (raises on crash!)
            kl_clean, _ = run_klayout_rule(args.container, gds, kl_deck, odir)

            # 2. Run corresponding IronGPU engine & enforce STRICT exit code (0=CLEAN, 2=VIOLATION, 1=ERROR!)
            if mode == "gds":
                p_gpu = subprocess.run([os.path.join(args.build_dir, "irongpu_gds_audit"), gds, str(args.gpu)],
                                       capture_output=True, text=True, timeout=60)
                gpu_rc = p_gpu.returncode
            elif mode == "ant3d":
                subprocess.run([
                    "podman", "run", "--rm", "--network=none",
                    "-v", f"{cdir}:/c", "-v", f"{os.path.abspath(args.repo_dir)}:/repo:ro",
                    args.container, "bash", "-lc",
                    "python3 /repo/extractors/extract_antenna_3d.py /c/test.gds /c/ant3d.bin >/dev/null"
                ], check=True, timeout=60)
                p_gpu = subprocess.run([os.path.join(args.build_dir, "irongpu_antenna_3d"),
                                        os.path.join(cdir, "ant3d.bin"), str(args.gpu)],
                                       capture_output=True, text=True, timeout=60)
                gpu_rc = p_gpu.returncode
            else:
                subprocess.run([
                    "podman", "run", "--rm", "--network=none",
                    "-v", f"{cdir}:/c", "-v", f"{os.path.abspath(args.repo_dir)}:/repo:ro",
                    args.container, "bash", "-lc",
                    "python3 /repo/extractors/extract_gf180_layers.py /c/test.gds /c/layers >/dev/null"
                ], check=True, timeout=60)
                dp = os.path.join(cdir, "rule.deck")
                open(dp, "w").write(ir_deck + "\n")
                p_gpu = subprocess.run([os.path.join(args.build_dir, "irongpu_drc_engine"), dp, ldir, str(args.gpu)],
                                       capture_output=True, text=True, timeout=60)
                gpu_rc = p_gpu.returncode

            exp_rc = 0 if expect_clean else 2
            match = (kl_clean == expect_clean) and (gpu_rc == exp_rc)
            if match:
                print(f"  [MATCH] {name:<58s} KLayout={'CLEAN' if kl_clean else 'FAIL '} == GPU(rc={gpu_rc})")
                passed += 1
            else:
                print(f"  [DIFF!] {name:<58s} KLayout={'CLEAN' if kl_clean else 'FAIL '} vs GPU(rc={gpu_rc}, exp_rc={exp_rc})")
                if gpu_rc == 1:
                    print("          GPU STDERR:", p_gpu.stderr.strip()[:240])
                failed += 1

        # Bonus probe: Upstream GF180MCU metaltop.rb MT.2b wide-to-wide bug verification!
        bdir = os.path.join(tmp, "upstream_mt2b_bug")
        os.makedirs(os.path.join(bdir, "out")); os.makedirs(os.path.join(bdir, "layers"))
        bgds = os.path.join(bdir, "test.gds")
        open(bgds, "wb").write(make_gds([(81, 0, rect(0, 0, 11000, 11000)), (81, 0, rect(11500, 0, 22500, 11000))]))
        kl_b, _ = run_klayout_rule(args.container, bgds, "metaltop", os.path.join(bdir, "out"))
        subprocess.run([
            "podman", "run", "--rm", "--network=none",
            "-v", f"{bdir}:/c", "-v", f"{os.path.abspath(args.repo_dir)}:/repo:ro",
            args.container, "bash", "-lc",
            "python3 /repo/extractors/extract_gf180_layers.py /c/test.gds /c/layers >/dev/null"
        ], check=True, timeout=60)
        dp = os.path.join(bdir, "rule.deck")
        open(dp, "w").write("MT.2b WIDE_SPACE Metal5 - 10000 600\n")
        gpu_b_rc = subprocess.run([os.path.join(args.build_dir, "irongpu_drc_engine"), dp, os.path.join(bdir, "layers"), str(args.gpu)],
                                  capture_output=True, text=True, timeout=60).returncode
        print("  ----------------------------------------------------------------------------")
        print(f"  [INFO]  Upstream GF180MCU metaltop.rb MT.2b wide-to-wide probe (two 11um @ 500nm):")
        print(f"          Official KLayout={'CLEAN (upstream bug!)' if kl_b else 'FAIL'} | IronGPU={'FAIL (rc=2, caught!)' if gpu_b_rc == 2 else f'rc={gpu_b_rc}'}")

    print("=" * 78)
    print(f"  DIFFERENTIAL PARITY RESULT: {passed}/{passed + failed} EXACT KLAYOUT == IRONGPU MATCHES!")
    print("=" * 78)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
