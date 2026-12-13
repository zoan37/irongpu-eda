#!/usr/bin/env python3
"""
IronGPU-EDA vs Official KLayout (wafer.space GF180MCU) 100%-Deck Differential Parity Suite

Generates identical synthetic GF180MCU GDSII layouts spanning ALL 36 active GF180MCU
(gf180mcuD, 5LM 11K MIM-B) DRC decks + density.rb (DCF.1a & global) + antenna.rb
(LV/MV/ntap->nwell/MIM-B fusetop) + check_mask.drc (CoB pad mask) + zero_area.drc,
runs BOTH:
  1. Official wafer.space GF180MCU KLayout scripts inside
     ghcr.io/wafer-space/gf180mcu-precheck:latest
  2. IronGPU-EDA GPU engines (irongpu_gds_audit, irongpu_drc_engine,
     irongpu_density, irongpu_antenna_3d)
and asserts 100% PASS/FAIL parity with STRICT exit-code enforcement:
  - Official KLayout MUST execute cleanly (crashes fail!)
  - IronGPU MUST exit 0 on CLEAN and EXACTLY exit 2 on DRC/Audit/Antenna FAIL
    (or exit 1 on density violation; unexpected infra errors fail!).

Also runs 8 automated Upstream CPU Bug Verification Probes proving the genuine
defects documented in docs/UPSTREAM_GF180_BUGS.md are present in official KLayout
and fixed in IronGPU-EDA!
"""
import argparse
import concurrent.futures
import json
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
        v /= 16.0
        exp += 1
    while v < 1.0 / 16.0:
        v *= 16.0
        exp -= 1
    mant = int(round(v * (1 << 56)))
    if mant >= (1 << 56):
        mant >>= 4
        exp += 1
    return bytes([sign | ((exp + 64) & 0x7F)]) + mant.to_bytes(7, "big")


def gds_rec(rtype, dtype, payload=b""):
    if len(payload) % 2 == 1:
        payload += b"\x00"
    return struct.pack(">HBB", 4 + len(payload), rtype, dtype) + payload


def make_gds(polys, top_name="chip_top", dbu_m=1e-9, subcells=None, srefs=None, paths=None):
    out = bytearray()
    out += gds_rec(0x00, 0x02, struct.pack(">H", 600))
    out += gds_rec(0x01, 0x02, b"\x00" * 24)
    out += gds_rec(0x02, 0x06, b"PARITYLIB")
    out += gds_rec(0x03, 0x05, gds_real8(1e-3) + gds_real8(dbu_m))
    if subcells:
        for sc_name, sc_polys in subcells:
            out += gds_rec(0x05, 0x02, b"\x00" * 24)
            out += gds_rec(0x06, 0x06, sc_name.encode())
            for layer, dtype, pts in sc_polys:
                out += gds_rec(0x08, 0x00)
                out += gds_rec(0x0D, 0x02, struct.pack(">h", layer))
                out += gds_rec(0x0E, 0x02, struct.pack(">h", dtype))
                xy = b"".join(struct.pack(">ii", x, y) for x, y in pts)
                out += gds_rec(0x10, 0x03, xy)
                out += gds_rec(0x11, 0x00)
            out += gds_rec(0x07, 0x00)
    out += gds_rec(0x05, 0x02, b"\x00" * 24)
    out += gds_rec(0x06, 0x06, top_name.encode())
    for layer, dtype, pts in polys:
        out += gds_rec(0x08, 0x00)
        out += gds_rec(0x0D, 0x02, struct.pack(">h", layer))
        out += gds_rec(0x0E, 0x02, struct.pack(">h", dtype))
        xy = b"".join(struct.pack(">ii", x, y) for x, y in pts)
        out += gds_rec(0x10, 0x03, xy)
        out += gds_rec(0x11, 0x00)
    if paths:
        for layer, dtype, width, pts in paths:
            out += gds_rec(0x09, 0x00)
            out += gds_rec(0x0D, 0x02, struct.pack(">h", layer))
            out += gds_rec(0x0E, 0x02, struct.pack(">h", dtype))
            out += gds_rec(0x0F, 0x03, struct.pack(">i", width))
            xy = b"".join(struct.pack(">ii", x, y) for x, y in pts)
            out += gds_rec(0x10, 0x03, xy)
            out += gds_rec(0x11, 0x00)
    if srefs:
        for sc_name, sx, sy in srefs:
            out += gds_rec(0x0A, 0x00)
            out += gds_rec(0x12, 0x06, sc_name.encode())
            out += gds_rec(0x10, 0x03, struct.pack(">ii", sx, sy))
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


def run_klayout_check_mask(container, gds_path, mask_path, out_dir):
    cmd = [
        "podman", "run", "--rm", "--network=none",
        "-v", f"{os.path.dirname(gds_path)}:/in:ro",
        "-v", f"{out_dir}:/out",
        container,
        "klayout", "-b", "-zz",
        "-r", "/workspace/scripts/klayout/check_mask.drc",
        "-rd", f"input=/in/{os.path.basename(gds_path)}",
        "-rd", f"mask=/in/{os.path.basename(mask_path)}",
        "-rd", "output=/out/xor.gds",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    txt = p.stdout + p.stderr
    if p.returncode == 0 and "Success: Pad mask matches!" in txt:
        return True, txt
    if p.returncode == 1 and "Error: Pad mask does not match!" in txt:
        return False, txt
    raise RuntimeError(f"check_mask.drc unexpected (rc={p.returncode}): {txt[-400:]}")


def run_klayout_zero_area(container, gds_path, out_dir):
    cmd = [
        "podman", "run", "--rm", "--network=none",
        "-v", f"{os.path.dirname(gds_path)}:/in:ro",
        "-v", f"{out_dir}:/out",
        container,
        "klayout", "-b", "-zz",
        "-r", "/workspace/scripts/klayout/zero_area.drc",
        "-rd", f"input=/in/{os.path.basename(gds_path)}",
        "-rd", "topcell=chip_top",
        "-rd", "report=/out/zero.lyrdb",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"zero_area.drc failed (rc={p.returncode}): {p.stderr[-400:]}")
    rdb = open(os.path.join(out_dir, "zero.lyrdb"), "r").read()
    return ("<item>" not in rdb), rdb


def build_cases():
    # Tuple: (name, mode, kl_deck, ir_deck_or_extra, polys, expect_clean)
    return [
        # --- [1] NWELL (nwell.rb) ---
        ("NW-WIDTH-FAIL: 600nm Nwell < 860nm (NW.1a_LV)", "drc", "nwell",
         "NW.1a_LV WIDTH Nwell_LV - 860 0",
         [(21, 0, rect(0, 0, 600, 3000))], False),
        ("NW-LPW-OV-FAIL: Nwell overlapping LVPwell (NW.4)", "drc", "nwell",
         "NW.4 FORBIDDEN_OVERLAP Nwell LVPwell 0 0",
         [(21, 0, rect(0, 0, 2000, 2000)), (204, 0, rect(1500, 0, 3500, 2000))], False),

        # --- [2] DNWELL (dnwell.rb) ---
        ("DN-WIDTH-FAIL: 1000nm DNwell < 1700nm (DN.1)", "drc", "dnwell",
         "DN.1 WIDTH DNwell - 1700 0",
         [(12, 0, rect(0, 0, 1000, 5000))], False),

        # --- [3] LVPWELL (lvpwell.rb) ---
        ("LPW-ENC-FAIL: DNwell enc LVPwell 1000nm < 2500nm (LPW.3)", "drc", "lvpwell",
         "LPW.3 ENCLOSING DNwell LVPwell_DN 2500 2500",
         [(12, 0, rect(0, 0, 6000, 6000)), (204, 0, rect(1000, 1000, 5000, 5000))], False),

        # --- [4] DUALGATE (dualgate.rb) ---
        ("DV-WIDTH-FAIL: 400nm Dualgate < 700nm (DV.5)", "drc", "dualgate",
         "DV.5 WIDTH Dualgate - 700 0",
         [(55, 0, rect(0, 0, 400, 2000))], False),
        ("DV-SPACE-FAIL: Dualgate spaced 200nm < 440nm (DV.2)", "drc", "dualgate",
         "DV.2 SPACE Dualgate - 440 0",
         [(55, 0, rect(0, 0, 1000, 1000)), (55, 0, rect(1200, 0, 2200, 1000))], False),

        # --- [5] COMP (comp.rb) ---
        ("COMP-AREA-FAIL: 400x400nm COMP 0.16 < 0.2025 um^2 (DF.9)", "drc", "comp",
         "DF.9 MIN_AREA COMP_noOTP - 202500 0",
         [(22, 0, rect(0, 0, 400, 400))], False),
        ("COMP-2HOLE-FAIL: Two 0.16um^2 holes in COMP (DF.10)", "drc", "comp",
         "DF.10 MIN_HOLE_AREA COMP - 260000 0",
         [(22, 0, rect(0, 0, 3000, 400)), (22, 0, rect(0, 800, 3000, 2000)),
          (22, 0, rect(0, 0, 400, 2000)), (22, 0, rect(800, 0, 1400, 2000)),
          (22, 0, rect(1800, 0, 3000, 2000))], False),
        ("DF6-EXT-FAIL: COMP ext beyond Poly2 100nm < 240nm (DF.6_LV)", "drc", "comp",
         "DF.6_LV ENCLOSING_EDGE COMP_DF6_LV Poly_DF6_LV 240 0",
         [(22, 0, rect(0, 0, 1000, 1000)), (30, 0, rect(100, -400, 400, 1400)),
          (32, 0, rect(-300, -300, 1300, 1300))], False),
        ("DF16-TOUCH-FAIL: 0nm Nwell touching outside NCOMP (DF.16_LV)", "drc", "comp",
         "DF.16_LV SEPARATION Nwell_n_DN_LV_noYMTP NCOMP_out_NW_LV 430 1",
         [(21, 0, rect(0, 0, 10000, 10000)), (22, 0, rect(10000, 3000, 12000, 5000)),
          (32, 0, rect(9800, 2800, 12200, 5200))], False),
        ("DF19-CROSS-FAIL: NCOMP crossing DNwell boundary (DF.19_LV)", "drc", "comp",
         "DF.19_LV SEPARATION DNwell NCOMP_out_NW_LV 3200 1",
         [(12, 0, rect(0, 0, 20000, 20000)), (22, 0, rect(19000, 5000, 21000, 6000)),
          (32, 0, rect(18800, 4800, 21200, 6200))], False),

        # --- [6] POLY2 (poly2.rb) ---
        ("PL5A-NMOS-CLEAN: Clean 3.3V NMOS crossing Poly2/COMP", "drc", "poly2",
         "PL.5a_LV SEPARATION Poly_PL_LV COMP_PL 100 1",
         [(22, 0, rect(0, 0, 1000, 1000)), (30, 0, rect(360, -220, 640, 1220))], True),
        ("PL1-WIDTH-FAIL: 120nm Poly2 < 180nm (PL.1_LV)", "drc", "poly2",
         "PL.1_LV WIDTH Poly2_PL1_LV - 180 0",
         [(30, 0, rect(0, 0, 120, 2000))], False),
        ("PL2-GATE-FAIL: 200nm 3.3V gate < 280nm (PL.2_LV)", "drc", "poly2",
         "PL.2_LV NON_EMPTY PL2_LV_vio - 0 0",
         [(22, 0, rect(0, 0, 1000, 1000)), (30, 0, rect(400, -300, 600, 1300))], False),
        ("PL7-NEG45-FAIL: -45-deg bent Poly2 gate (PL.7)", "drc", "poly2",
         "PL.7_LV NON_EMPTY PL7_LV_vio - 0 0",
         [(22, 0, rect(0, 0, 4000, 4000)),
          (30, 0, [(500, 2000), (1500, 2000), (2500, 1000), (3500, 1000),
                   (3500, 1280), (2616, 1280), (1616, 2280), (500, 2280), (500, 2000)])], False),

        # --- [7] NPLUS (nplus.rb) ---
        ("NP1-WIDTH-FAIL: 300nm Nplus < 400nm (NP.1)", "drc", "nplus",
         "NP.1 WIDTH Nplus - 400 0",
         [(32, 0, rect(0, 0, 300, 2000))], False),
        ("NP8A-AREA-FAIL: 500x500nm Nplus < 0.35 um^2 (NP.8a)", "drc", "nplus",
         "NP.8a MIN_AREA Nplus - 350000 0",
         [(32, 0, rect(0, 0, 500, 500))], False),

        # --- [8] PPLUS (pplus.rb) ---
        ("PP1-WIDTH-FAIL: 300nm Pplus < 400nm (PP.1)", "drc", "pplus",
         "PP.1 WIDTH Pplus - 400 0",
         [(31, 0, rect(0, 0, 300, 2000))], False),
        ("PP3E-OV-FAIL: Pplus overlapping NCOMP (PP.3e)", "drc", "pplus",
         "PP.3e FORBIDDEN_OVERLAP Pplus NCOMP 0 0",
         [(22, 0, rect(0, 0, 1000, 1000)), (32, 0, rect(-200, -200, 1200, 1200)),
          (31, 0, rect(500, -200, 1800, 1200))], False),

        # --- [9] SAB (sab.rb) ---
        ("SB1-WIDTH-FAIL: 300nm SAB < 420nm (SB.1)", "drc", "sab",
         "SB.1 WIDTH SAB - 420 0",
         [(49, 0, rect(0, 0, 300, 8000))], False),
        ("SB8-CONT-FAIL: Contact inside SAB (SB.8)", "drc", "sab",
         "SB.8 FORBIDDEN_OVERLAP Contact SAB 0 0",
         [(49, 0, rect(0, 0, 2000, 2000)), (33, 0, rect(500, 500, 720, 720))], False),

        # --- [10] ESD (esd.rb) ---
        ("ESD1-WIDTH-FAIL: 400nm ESD < 600nm (ESD.1)", "drc", "esd",
         "ESD.1 WIDTH ESD - 600 0",
         [(24, 0, rect(0, 0, 400, 2000)), (55, 0, rect(-500, -500, 2000, 3000))], False),
        ("ESD7-PCOMP-FAIL: ESD overlapping PCOMP (ESD.7)", "drc", "esd",
         "ESD.7 FORBIDDEN_OVERLAP ESD PCOMP 0 0",
         [(24, 0, rect(0, 0, 2000, 2000)), (55, 0, rect(-500, -500, 3000, 3000)),
          (22, 0, rect(500, 500, 1500, 1500)), (31, 0, rect(300, 300, 1700, 1700))], False),

        # --- [11] NAT (nat.rb) ---
        ("NAT10-NW-FAIL: NAT overlapping Nwell (NAT.10)", "drc", "nat",
         "NAT.10 FORBIDDEN_OVERLAP Nwell NAT 0 0",
         [(5, 0, rect(0, 0, 5000, 5000)), (21, 0, rect(4000, 0, 9000, 5000))], False),
        ("NAT7-SPACE-FAIL: NAT spaced 400nm < 740nm (NAT.7)", "drc", "nat",
         "NAT.7 SPACE NAT - 740 0",
         [(5, 0, rect(0, 0, 3000, 3000)), (5, 0, rect(3400, 0, 6400, 3000))], False),

        # --- [12] CONTACT (contact.rb) ---
        ("CO-SIZE-FAIL: 200x200nm Contact != 220x220nm (CO.1)", "drc", "contact",
         "CO.1_2 VIA_ARRAY Contact - 220 250:280",
         [(22, 0, rect(0, 0, 1000, 1000)), (34, 0, rect(0, 0, 1000, 1000)),
          (33, 0, rect(300, 300, 500, 500))], False),
        ("CO-ENC-FAIL: COMP overlap of Contact 50nm < 70nm (CO.4)", "drc", "contact",
         "CO.4 ENCLOSING COMP Contact_COMP 70 70",
         [(22, 0, rect(0, 0, 1000, 1000)), (34, 0, rect(0, 0, 1000, 1000)),
          (33, 0, rect(50, 300, 270, 520))], False),
        ("CO-STRADDLE-FAIL: Contact straddling COMP & Poly2", "drc", "contact",
         "CO.3 ENCLOSING Poly2 Contact_Poly 70 70\nCO.4 ENCLOSING COMP Contact_COMP 70 70",
         [(22, 0, rect(-1000, -1000, 60, 1000)), (30, 0, rect(160, -1000, 1000, 1000)),
          (33, 0, rect(0, 0, 220, 220)), (34, 0, rect(-100, -100, 320, 320))], False),
        ("CO10-GATE-FAIL: Contact on Poly2 gate over COMP (CO.10)", "drc", "contact",
         "CO.10 FORBIDDEN_OVERLAP Contact Gate 0 0",
         [(22, 0, rect(0, 0, 2000, 2000)), (30, 0, rect(500, -400, 1500, 2400)),
          (34, 0, rect(0, 0, 2000, 2000)), (33, 0, rect(890, 890, 1110, 1110))], False),

        # --- [13] METAL1..METAL4 (metal.rb) ---
        ("M1-CLEAN: 500nm Metal1 spaced 300nm", "drc", "metal1",
         "M1.1 WIDTH Metal1_noSR_LV - 230 0\nM1.2a SPACE Metal1 - 230 0\nM1.3 MIN_AREA Metal1 - 144400 0",
         [(34, 0, rect(0, 0, 500, 500)), (34, 0, rect(800, 0, 1300, 500))], True),
        ("M1-CORNER-FAIL: 141nm corner-to-corner < 230nm (M1.2a)", "drc", "metal1",
         "M1.2a SPACE Metal1 - 230 0",
         [(34, 0, rect(0, 0, 500, 500)), (34, 0, rect(600, 600, 1100, 1100))], False),
        ("M1-WIDTH-FAIL: 200nm Metal1 < 230nm (M1.1)", "drc", "metal1",
         "M1.1 WIDTH Metal1_noSR_LV - 230 0",
         [(34, 0, rect(0, 0, 200, 2000))], False),
        ("M1-NECK-FAIL: Merged squares 70.7nm corner neck (M1.1)", "drc", "metal1",
         "M1.1 WIDTH Metal1_noSR_LV - 230 0",
         [(34, 0, rect(0, 0, 500, 500)), (34, 0, rect(450, 450, 950, 950))], False),
        ("M1-BOWTIE-FAIL: Corner-touching M1 pinch (M1.2a)", "drc", "metal1",
         "M1.2a SPACE Metal1 - 230 0",
         [(34, 0, rect(0, 0, 1000, 1000)), (34, 0, rect(1000, 1000, 2000, 2000))], False),
        ("M1-OUTERCUT-CLEAN: Legal 50x50 outer cut on 1um M1", "drc", "metal1",
         "M1.1 WIDTH Metal1_noSR_LV - 230 0\nM1.2a SPACE Metal1 - 230 0",
         [(34, 0, rect(0, 0, 1000, 950)), (34, 0, rect(0, 0, 950, 1000))], True),
        ("M1-INNERSTEP-CLEAN: Legal 50x50 inner step on L-M1", "drc", "metal1",
         "M1.1 WIDTH Metal1_noSR_LV - 230 0\nM1.2a SPACE Metal1 - 230 0",
         [(34, 0, rect(0, 0, 1000, 500)), (34, 0, rect(0, 0, 500, 1000)), (34, 0, rect(0, 0, 550, 550))], True),
        ("M1-45RECT-FAIL: 45-deg 141nm narrow M1 rectangle (M1.1)", "drc", "metal1",
         "M1.1 WIDTH Metal1_noSR_LV - 230 0",
         [(34, 0, [(0, 1000), (1000, 0), (1100, 100), (100, 1100), (0, 1000)])], False),
        ("M1-WIDE-FAIL: Two 11um squares spaced 250nm < 300nm (M1.2b)", "drc", "metal1",
         "M1.2b WIDE_SPACE Metal1 - 10000 300",
         [(34, 0, rect(0, 0, 11000, 11000)), (34, 0, rect(11250, 0, 22250, 11000))], False),
        ("M1-AREA-FAIL: 250x250nm island < 0.1444 um^2 (M1.3)", "drc", "metal1",
         "M1.3 MIN_AREA Metal1 - 144400 0",
         [(34, 0, rect(0, 0, 250, 250))], False),
        ("M2-WIDTH-FAIL: 200nm Metal2 < 280nm (M2.1)", "drc", "metal2",
         "M2.1 WIDTH Metal2 - 280 0",
         [(36, 0, rect(0, 0, 200, 2000))], False),
        ("M3-SPACE-FAIL: Metal3 spaced 200nm < 280nm (M3.2a)", "drc", "metal3",
         "M3.2a SPACE Metal3 - 280 0",
         [(42, 0, rect(0, 0, 600, 600)), (42, 0, rect(800, 0, 1400, 600))], False),
        ("M4-AREA-FAIL: 300x300nm Metal4 < 0.1444 um^2 (M4.3)", "drc", "metal4",
         "M4.3 MIN_AREA Metal4 - 144400 0",
         [(46, 0, rect(0, 0, 300, 300))], False),

        # --- [14] METALTOP 11K (metaltop.rb) ---
        ("MT-WIDTH-FAIL: 300nm Metal5 < 440nm (MT.1)", "drc", "metaltop",
         "MT.1 WIDTH Metal5 - 440 0",
         [(81, 0, rect(0, 0, 300, 3000))], False),
        ("MT-WIDE-NARROW-FAIL: 11um + 1um Metal5 @ 500nm < 600nm", "drc", "metaltop",
         "MT.2b WIDE_SPACE Metal5 - 10000 600",
         [(81, 0, rect(0, 0, 11000, 11000)), (81, 0, rect(11500, 0, 12500, 11000))], False),
        ("MT-AREA-FAIL: 500x500nm Metal5 < 0.5625 um^2 (MT.4)", "drc", "metaltop",
         "MT.4 MIN_AREA Metal5 - 562500 0",
         [(81, 0, rect(0, 0, 500, 500))], False),

        # --- [15] VIA1..VIA4 (via.rb) ---
        ("V1-4x4-ASYM-FAIL: 4x4 Via1 array 300x360nm (V1.2b)", "drc", "via1",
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
        ("V1-BOUNDARY-FAIL: Two Via1 cuts straddling x=2000 @ 200nm", "drc", "via1",
         "V1.1_2 VIA_ARRAY Via1 - 260 260:360",
         [(34, 0, rect(0, -200, 2800, 600)), (36, 0, rect(0, -200, 2800, 600)),
          (35, 0, rect(2260, 0, 2520, 260)), (35, 0, rect(1800, 0, 2060, 260))], False),
        ("V2-SIZE-FAIL: 200x200nm Via2 != 260nm (V2.1)", "drc", "via2",
         "V2.1_2 VIA_ARRAY Via2 - 260 260:360",
         [(36, 0, rect(0, 0, 1000, 1000)), (42, 0, rect(0, 0, 1000, 1000)),
          (38, 0, rect(300, 300, 500, 500))], False),
        ("V3-ENC-FAIL: M4 flush 0nm on Via3 < 10nm (V3.4)", "drc", "via3",
         "V3.4 EXACT_EOL_ENCLOSING Metal4 Via3 10 60",
         [(42, 0, rect(0, 0, 1000, 1000)), (46, 0, rect(100, 100, 1000, 1000)),
          (40, 0, rect(100, 200, 360, 460))], False),
        ("V4-ENC-FAIL: M5 flush 0nm on Via4 < 10nm (V4.4)", "drc", "via4",
         "V4.4 EXACT_EOL_ENCLOSING Metal5 Via4 10 60",
         [(46, 0, rect(0, 0, 1000, 1000)), (81, 0, rect(100, 100, 1000, 1000)),
          (41, 0, rect(100, 200, 360, 460))], False),

        # --- [16] MSLOT1..5 (mslot.rb) ---
        ("MSLOT1-MAXW-FAIL: Unslotted 35x35um M1 > 30um (MSLOT1.1)", "drc", "mslot1",
         "MSLOT1.1 MAX_WIDTH M1_slotted - 30000 1",
         [(34, 0, rect(0, 0, 35000, 35000))], False),
        ("MSLOT1-SPACE-FAIL: M1 slots spaced 5um < 10um (MSLOT1.4)", "drc", "mslot1",
         "MSLOT1.4 SPACE M1_slot - 10000 0",
         [(34, 0, rect(0, 0, 50000, 50000)),
          (34, 3, rect(15000, 15000, 17000, 30000)),
          (34, 3, rect(22000, 15000, 24000, 30000))], False),

        # --- [17] GUARD RING (guard_ring.rb) ---
        ("GR1-COMP-FAIL: GUARD_RING_MK without COMP (GR.1)", "drc", "guard_ring",
         "GR.1 NON_EMPTY GR1_vio - 0 0",
         [(167, 5, rect(0, 0, 20000, 20000))], False),
        ("GR6-WIDTH-FAIL: 10um GuardRing PCOMP < 16um (GR.6)", "drc", "guard_ring",
         "GR.6 WIDTH GR_PCOMP_in - 16000 0",
         [(167, 5, rect(0, 0, 10000, 40000)), (22, 0, rect(0, 0, 10000, 40000)),
          (31, 0, rect(0, 0, 10000, 40000)), (37, 0, rect(1000, 1000, 9000, 39000))], False),

        # --- [18] DUMMY COMP (dummy_comp.rb) ---
        ("DCF2B-SPACE-FAIL: COMP_dummy spaced 1.0um < 1.9um (DCF.2b)", "drc", "dummy_comp",
         "DCF.2b SPACE COMP_dummy - 1900 0",
         [(22, 4, rect(0, 0, 2000, 2000)), (22, 4, rect(3000, 0, 5000, 2000))], False),
        ("DCF4-SEP-FAIL: COMP_dummy to COMP 2.0um < 3.5um (DCF.4)", "drc", "dummy_comp",
         "DCF.4 SEPARATION COMP_dummy COMP 3500 0",
         [(22, 4, rect(0, 0, 2000, 2000)), (22, 0, rect(4000, 0, 6000, 2000))], False),

        # --- [19] DUMMY POLY2 (dummy_poly2.rb) ---
        ("DPF2B-SPACE-FAIL: Poly2_dummy spaced 0.5um < 1.1um (DPF.2b)", "drc", "dummy_poly2",
         "DPF.2b SPACE Poly2_dummy - 1100 0",
         [(30, 4, rect(0, 0, 2000, 2000)), (30, 4, rect(2500, 0, 4500, 2000))], False),

        # --- [20] DUMMY METAL1..5 (dummy_metal.rb) ---
        ("DM1-SPACE-FAIL: M1_dummy spaced 0.5um < 0.98um (DM1.2b)", "drc", "dummy_metal1",
         "DM1.2b SPACE M1_dummy - 980 0",
         [(34, 4, rect(0, 0, 2000, 2000)), (34, 4, rect(2500, 0, 4500, 2000))], False),
        ("DM5-SEP-FAIL: M5_dummy to M5 drawn 1.0um < 2.0um (DM5.3)", "drc", "dummy_metal5",
         "DM5.3 SEPARATION M5_dummy Metal5 2000 0",
         [(81, 4, rect(0, 0, 2000, 2000)), (81, 0, rect(3000, 0, 5000, 2000))], False),

        # --- [21] DUMMY EXCLUDE (dummy_exclude.rb) ---
        ("DE2-WIDTH-FAIL: 500nm NDMY < 800nm (DE.2)", "drc", "dummy_exclude",
         "DE.2_NDMY WIDTH NDMY - 800 0",
         [(111, 5, rect(0, 0, 500, 5000))], False),
        ("DE4-SPACE-FAIL: NDMY spaced 10um < 20um (DE.4)", "drc", "dummy_exclude",
         "DE.4 SPACE NDMY - 20000 0",
         [(111, 5, rect(0, 0, 5000, 5000)), (111, 5, rect(15000, 0, 20000, 5000))], False),

        # --- [22] MIM OPTION B (mim_b.rb) ---
        ("MIMTM6-SPACE-FAIL: Fusetop spaced 400nm < 600nm (MIMTM.6)", "drc", "mim_b",
         "MIMTM.6 SPACE Fusetop - 600 0",
         [(46, 0, rect(-1000, -1000, 14000, 8000)), (117, 5, rect(-1000, -1000, 14000, 8000)),
          (75, 0, rect(0, 0, 6000, 6000)), (75, 0, rect(6400, 0, 12400, 6000))], False),
        ("MIMTM8A-AREA-FAIL: 4x4um Fusetop 16 < 25 um^2 (MIMTM.8a)", "drc", "mim_b",
         "MIMTM.8a MIN_AREA Fusetop - 25000000 0",
         [(46, 0, rect(-1000, -1000, 6000, 6000)), (117, 5, rect(-1000, -1000, 6000, 6000)),
          (75, 0, rect(0, 0, 4000, 4000))], False),

        # --- [23] HRES (hres.rb) ---
        ("HRES2-WIDTH-FAIL: 600nm HRES Poly2 < 1000nm (HRES.2)", "drc", "hres",
         "HRES.2 WIDTH HRES_poly - 1000 0",
         [(62, 0, rect(0, 0, 5000, 5000)), (110, 5, rect(0, 0, 5000, 5000)),
          (49, 0, rect(0, 0, 5000, 5000)), (31, 0, rect(0, 0, 5000, 5000)),
          (30, 0, rect(1000, 1000, 1600, 4000))], False),

        # --- [24] LRES (lres.rb) ---
        ("LRES1-WIDTH-FAIL: 500nm LRES Poly2 < 800nm (LRES.1)", "drc", "lres",
         "LRES.1 WIDTH LRES_poly - 800 0",
         [(110, 5, rect(0, 0, 5000, 5000)), (49, 0, rect(0, 0, 5000, 5000)),
          (32, 0, rect(0, 0, 5000, 5000)), (30, 0, rect(1000, 1000, 1500, 4000))], False),

        # --- [25] PRES (pres.rb) ---
        ("PRES1-WIDTH-FAIL: 500nm PRES Poly2 < 800nm (PRES.1)", "drc", "pres",
         "PRES.1 WIDTH PRES_poly - 800 0",
         [(110, 5, rect(0, 0, 5000, 5000)), (49, 0, rect(0, 0, 5000, 5000)),
          (31, 0, rect(0, 0, 5000, 5000)), (30, 0, rect(1000, 1000, 1500, 4000))], False),

        # --- [26] DRC_BJT (drc_bjt.rb) ---
        ("BJT3-SEP-FAIL: COMP to DRC_BJT 50nm < 100nm (BJT.3)", "drc", "drc_bjt",
         "BJT.3 SEPARATION BJT_COMP_out DRC_BJT 100 1",
         [(127, 5, rect(0, 0, 5000, 5000)), (22, 0, rect(5050, 0, 7000, 2000))], False),

        # --- [27] LVS_BJT (lvs_bjt.rb) ---
        ("LVSBJT1-FAIL: LVS_BJT not enclosing NPN emitter (LVS_BJT.1)", "drc", "lvs_bjt",
         "LVS_BJT.1 NON_EMPTY LVS_BJT1_vio - 0 0",
         [(12, 0, rect(0, 0, 10000, 10000)), (204, 0, rect(2000, 2000, 8000, 8000)),
          (22, 0, rect(3000, 3000, 6000, 6000)), (32, 0, rect(2800, 2800, 6200, 6200)),
          (118, 5, rect(0, 0, 4000, 10000))], False),

        # --- [28] MCELL (mcell.rb) ---
        ("MC1-WIDTH-FAIL: 200nm MCELL_FEOL_MK < 400nm (MC.1)", "drc", "mcell",
         "MC.1 WIDTH MCELL_MK - 400 0",
         [(11, 17, rect(0, 0, 200, 3000))], False),

        # --- [29] EFUSE (efuse.rb) ---
        ("EF17-SPACE-FAIL: EFUSE_MK spaced 100nm < 260nm (EF.17)", "drc", "efuse",
         "EF.17 SPACE EFUSE_MK - 260 0",
         [(80, 5, rect(0, 0, 3000, 3000)), (80, 5, rect(3100, 0, 6100, 3000))], False),

        # --- [30] LDNMOS (ldnmos.rb) ---
        ("MDN1-WIDTH-FAIL: 600nm MVSD < 1000nm (MDN.1)", "drc", "ldnmos",
         "MDN.1 WIDTH MVSD - 1000 0",
         [(210, 0, rect(0, 0, 600, 5000))], False),

        # --- [31] LDPMOS (ldpmos.rb) ---
        ("MDP16A-WIDTH-FAIL: 150nm LDPMOS drain COMP < 220nm (MDP.16a)", "drc", "ldpmos",
         "MDP.16a WIDTH MDP_comp_mvpsd - 220 0",
         [(226, 0, rect(-1000, -1000, 6000, 6000)), (55, 0, rect(-1500, -1500, 6500, 6500)),
          (11, 39, rect(0, 0, 3000, 3000)),
          (22, 0, rect(500, 500, 650, 2500)), (31, 0, rect(300, 300, 1000, 2700))], False),

        # --- [32] SRAM 3.3V (sram_3p3.rb) ---
        ("SRAM33-M1-FAIL: 180nm 3.3V SRAM Metal1 < 220nm (S.M1.1_LV)", "drc", "sram_3p3",
         "S.M1.1_LV WIDTH SRAM_M1_LV - 220 0",
         [(108, 5, rect(0, 0, 5000, 5000)), (34, 0, rect(1000, 1000, 1180, 4000))], False),

        # --- [33] SRAM 5.0V (sram_5p0.rb) ---
        ("SRAM50-CO4-FAIL: 5V SRAM COMP enc Contact 10nm < 40nm", "drc", "sram_5p0",
         "S.CO.4_MV ENCLOSING SRAM_CP_MV SRAM_CO_CP_MV 40 40",
         [(108, 5, rect(0, 0, 5000, 5000)), (55, 0, rect(0, 0, 5000, 5000)),
          (112, 1, rect(0, 0, 5000, 5000)),
          (22, 0, rect(1000, 1000, 2000, 2000)), (33, 0, rect(1010, 1300, 1230, 1520))], False),

        # --- [34] OTP_MK (otp_mk.rb) ---
        ("OTP-DF3A-FAIL: OTP COMP spaced 150nm < 240nm (O.DF.3a)", "drc", "otp_mk",
         "O.DF.3a SPACE OTP_COMP - 240 0",
         [(173, 5, rect(0, 0, 5000, 5000)),
          (22, 0, rect(1000, 1000, 2000, 2000)), (22, 0, rect(2150, 1000, 3150, 2000))], False),

        # --- [35] YMTP_MK (ymtp_mk.rb) ---
        ("YMTP-PL1-FAIL: 100nm 3.3V YMTP Poly2 < 130nm (Y.PL.1_LV)", "drc", "ymtp_mk",
         "Y.PL.1_LV WIDTH YMTP_PL1_LV - 130 0",
         [(86, 17, rect(0, 0, 5000, 5000)), (30, 0, rect(1000, 1000, 1100, 4000))], False),

        # --- [36] GEOM (geom.rb) ---
        ("GEOM-OFFGRID-FAIL: 1nm off 5nm grid on Metal1 (OFFGRID)", "gds", "geom", "",
         [(34, 0, rect(1, 0, 501, 500))], False),
        ("GEOM-NON45-FAIL: Non-45-deg edge on Metal1 (ACUTE)", "gds", "geom", "",
         [(34, 0, [(0, 0), (1000, 0), (300, 500), (0, 0)])], False),
        ("GEOM-45DEG-CLEAN: Legal 45-deg chamfered Metal1 octagon", "gds", "geom", "",
         [(34, 0, [(200, 0), (800, 0), (1000, 200), (1000, 800),
                   (800, 1000), (200, 1000), (0, 800), (0, 200), (200, 0)])], True),

        # --- [37] DENSITY (density.rb: DCF.1a + global density!) ---
        # Isolated DCF.1a test: 40x40um die where ALL 7 global densities PASS (COMP=60.9%, Poly2/M1..M5=50%)
        # and ONLY the 25x25um unfilled COMP pocket at [0..25, 0..25] triggers DCF.1a!
        ("DENS-DCF1A-FAIL: Isolated 25x25um empty COMP gap (DCF.1a)", "density", "density", "",
         [(22, 0, rect(25000, 0, 40000, 40000)), (22, 0, rect(0, 25000, 25000, 40000)),
          (30, 0, rect(0, 0, 20000, 40000)),
          (34, 0, rect(0, 0, 20000, 40000)), (36, 0, rect(0, 0, 20000, 40000)),
          (42, 0, rect(0, 0, 20000, 40000)), (46, 0, rect(0, 0, 20000, 40000)),
          (81, 0, rect(0, 0, 20000, 40000))], False),
        ("DENS-GLOBAL-CLEAN: 60% COMP/Poly2/M1..M5 fill", "density", "density", "",
         [(22, 0, rect(0, 0, 16000, 16000)), (30, 0, rect(0, 0, 16000, 16000)),
          (34, 0, rect(0, 0, 16000, 16000)), (36, 0, rect(0, 0, 16000, 16000)),
          (42, 0, rect(0, 0, 16000, 16000)), (46, 0, rect(0, 0, 16000, 16000)),
          (81, 0, rect(0, 0, 16000, 16000)), (22, 0, rect(19000, 19000, 20000, 20000))], True),

        # --- [38] ANTENNA 3D (antenna.rb: LV, N+ diode, Ntap->Nwell diode, MIM-B fusetop!) ---
        ("ANT3D-M1-FAIL: Long floating M1 bar (540:1 > 400:1)", "ant3d", "antenna", "",
         [(22, 0, rect(0, 0, 1000, 1000)), (30, 0, rect(300, -500, 800, 1500)),
          (33, 0, rect(440, 1100, 660, 1320)), (34, 0, rect(400, 1050, 250400, 1550))], False),
        ("ANT3D-M1-DIODE-CLEAN: Same M1 bar clamped by M1 N+ diode", "ant3d", "antenna", "",
         [(22, 0, rect(0, 0, 1000, 1000)), (30, 0, rect(300, -500, 800, 1500)),
          (33, 0, rect(440, 1100, 660, 1320)), (22, 0, rect(2000, 0, 4000, 2000)),
          (32, 0, rect(1800, -200, 4200, 2200)), (33, 0, rect(2500, 1100, 2720, 1320)),
          (34, 0, rect(400, 1050, 250400, 1550))], True),
        ("ANT3D-NWELL-DIODE-CLEAN: M1 bar clamped by Ntap->Nwell diode", "ant3d", "antenna", "",
         [(22, 0, rect(0, 0, 1000, 1000)), (30, 0, rect(300, -500, 800, 1500)),
          (33, 0, rect(440, 1100, 660, 1320)),
          (21, 0, rect(5000, 0, 15000, 10000)), (22, 0, rect(6000, 1000, 7000, 2000)),
          (32, 0, rect(5800, 800, 7200, 2200)), (33, 0, rect(6200, 1100, 6420, 1320)),
          (34, 0, rect(400, 1050, 250400, 1550))], True),
        ("ANT3D-MIM-FAIL: Huge M5 bar on MIM-B fusetop (>400:1)", "ant3d", "antenna", "",
         [(75, 0, rect(0, 0, 5000, 5000)),
          (41, 0, rect(2000, 2000, 2260, 2260)),
          (81, 0, rect(1000, 1000, 4501000, 5000))], False),

        # --- [39] CHECK_MASK (check_mask.drc vs irongpu_gds_audit --cob-mask!) ---
        ("COBMASK-CLEAN: Exact CoB pad + hollow sealring frame match", "cob_mask", "check_mask",
         [(37, 0, rect(10000, 10000, 20000, 20000)),
          (37, 0, [(0, 0), (50000, 0), (50000, 50000), (0, 50000), (0, 2000),
                   (2000, 2000), (2000, 48000), (48000, 48000), (48000, 2000), (0, 2000), (0, 0)])],
         [(37, 0, rect(10000, 10000, 20000, 20000)),
          (37, 0, rect(30000, 30000, 35000, 35000)),  # extra center pad is legal!
          (37, 0, [(0, 0), (50000, 0), (50000, 50000), (0, 50000), (0, 2000),
                   (2000, 2000), (2000, 48000), (48000, 48000), (48000, 2000), (0, 2000), (0, 0)])], True),
        ("COBMASK-MISSING-FAIL: Missing required CoB pad", "cob_mask", "check_mask",
         [(37, 0, rect(10000, 10000, 20000, 20000)), (37, 0, rect(30000, 10000, 40000, 20000))],
         [(37, 0, rect(10000, 10000, 20000, 20000))], False),

        # --- [40] ZERO_AREA (zero_area.drc vs irongpu_gds_audit!) ---
        ("ZEROAREA-FAIL: Collinear zero-area Metal1 polygon", "zero_area", "zero_area", "",
         [(34, 0, [(0, 0), (1000, 0), (2000, 0), (0, 0)])], False),

        # --- [41] ROUND-1 AUDIT PARITY & FULL 486-RULE CLEAN SILICON REGRESSIONS! ---
        # (a) FULL 486-rule clean 3.3V NMOS (W=300nm/L=280nm + flush butted Ptap + 45-deg M1 + Via1/M2!)
        ("FULLDECK-NMOS33-CLEAN: 486-rule clean W=0.30/L=0.28 + tap", "full_drc",
         "nwell,dnwell,lvpwell,dualgate,comp,poly2,nplus,pplus,sab,contact,metal1,metal2,via1", "",
         [
             # Flush butted NMOS + Ptap (COMP 300nm tall across x=-600..1400 -> 0 violations on ALL 486 rules!)
             (22, 0, rect(-600, 0, 1400, 300)),
             (32, 0, rect(0, -300, 1700, 600)),
             (31, 0, rect(-900, -300, 0, 600)),
             (30, 0, rect(560, -250, 840, 550)),
             # Legal 45-deg chamfered M1 + Via1 + M2
             (34, 0, [(200, 2000), (1200, 2000), (1400, 2200), (1400, 3200),
                      (1200, 3400), (200, 3400), (0, 3200), (0, 2200), (200, 2000)]),
             (35, 0, rect(570, 2570, 830, 2830)),
             (36, 0, rect(200, 2200, 1200, 3200)),
         ], True),
        # (b) FULL 486-rule clean MIM-B capacitor (M4 + MIM_L_MK + Fusetop + Via4 + M5)
        ("FULLDECK-MIMB-CLEAN: 486-rule clean MIM-B cap", "full_drc",
         "mim_b,metal4,metaltop,via4", "",
         [
             (46, 0, rect(0, 0, 10000, 10000)),
             (117, 5, rect(0, 0, 10000, 10000)),
             (75, 0, rect(1000, 1000, 7000, 7000)),
             (41, 0, rect(3000, 3000, 3260, 3260)),
             (81, 0, rect(2000, 2000, 5000, 5000)),
         ], True),
        # (c) FULL 486-rule clean single Native transistor + legal P-sub tap (tests NAT.6 single-FET exemption!)
        ("FULLDECK-NAT-CLEAN: 486-rule clean single NAT FET", "full_drc",
         "nat,comp,poly2,nplus,pplus,dualgate", "",
         [
             (55, 0, rect(-2000, -2000, 12000, 12000)),
             (5, 0, rect(0, 0, 10000, 10000)),
             (22, 0, rect(2000, 2000, 8000, 4000)),
             (32, 0, rect(1500, 1500, 8500, 4500)),
             (30, 0, rect(4000, 1500, 6000, 4500)),
             # Legal P-substrate tap outside NAT/Dualgate within 15um (satisfies DF.14_MV!)
             (22, 0, rect(14000, 2000, 15000, 3000)),
             (31, 0, rect(13700, 1700, 15300, 3300)),
         ], True),
        # (d) MIM-B Via4 straddling Fusetop edge -> MUST FAIL on BOTH!
        ("MIM-STRADDLE-V4-FAIL: Via4 straddling Fusetop (MIMTM.4)", "drc", "mim_b",
         "MIMTM.4 ENCLOSING Fusetop MIM_via4_in 400 400",
         [(46, 0, rect(0, 0, 10000, 10000)), (117, 5, rect(0, 0, 10000, 10000)),
          (75, 0, rect(1000, 1000, 7000, 7000)),
          (41, 0, rect(6900, 3000, 7160, 3260)), (81, 0, rect(6500, 2500, 7500, 3500))], False),
        # (e) Mixed-voltage Nwell (LV + MV on different nets, 1000nm < 1700nm NW.2b_MIX) -> MUST FAIL!
        ("NW2B-MIX-FAIL: LV+MV Nwell diff-net 1000nm < 1700nm", "drc", "nwell",
         "NW.2b_MIX DIFF_NET_SEP Nwell_LV Nwell_MV 1700 1",
         [(21, 0, rect(0, 0, 3000, 3000)),
          (21, 0, rect(4000, 0, 7000, 3000)), (55, 0, rect(3500, -500, 7500, 3500))], False),
        # (f) New official NP.4b (Nplus 100nm < 220nm from P-channel gate extension within 320nm of channel!)
        ("NP4B-FAIL: Nplus to P-gate ext 100nm < 220nm (NP.4b)", "drc", "nplus",
         "NP.4b NON_EMPTY NP4b_vio - 0 0",
         [(21, 0, rect(-2000, -2000, 5000, 5000)),
          (22, 0, rect(0, 0, 2000, 1000)), (31, 0, rect(-300, -300, 2300, 1300)),
          (30, 0, rect(800, -500, 1200, 1500)),
          (32, 0, rect(1300, 1100, 2500, 2000))], False),
        ("OPL-ORT-FAIL: 45-deg OTP Poly2 gate (O.PL.ORT)", "drc", "otp_mk",
         "O.PL.ORT NON_EMPTY O_PL_ORT_vio - 0 0",
         [(173, 5, rect(-500, -500, 5000, 5000)), (22, 0, rect(0, 0, 4000, 4000)),
          (30, 0, [(500, 500), (2500, 2500), (2200, 2800), (200, 800), (500, 500)])], False),
        # (g) Hierarchical 2-instance subcell DNwell unconnected @ 4000nm < 5420nm (DN.2b)!
        ("DN2B-HIER-FAIL: 2 subcell DNwells diff-net 4um < 5.42um", "hier_drc", "dnwell",
         ("DN.2b DIFF_NET_SPACE DNwell - 5420 0",
          [("dn_sub", [(12, 0, rect(0, 0, 3000, 3000))])],
          [("dn_sub", 0, 0), ("dn_sub", 7000, 0)]),
         [], False),

        # --- [42] ROUND-2 3-ENGINE ADVERSARIAL OFFICIAL KLAYOUT PARITY REGRESSIONS! ---
        # (a) Two Nwells 800nm apart bridged by FRACTURED abutting Metal1 shapes -> SAME NET -> NW.2b CLEAN!
        ("R2-FRACTURED-NW-CLEAN: Fractured M1 bridge same-net NW", "drc", "nwell",
         "NW.2b_LV DIFF_NET_SPACE Nwell_LV - 1400 0",
         [(21, 0, rect(0, 0, 2000, 2000)), (21, 0, rect(2800, 0, 4800, 2000)),
          (22, 0, rect(400, 400, 1400, 1400)), (32, 0, rect(200, 200, 1600, 1600)),
          (22, 0, rect(3200, 400, 4200, 1400)), (32, 0, rect(3000, 200, 4400, 1600)),
          (33, 0, rect(700, 700, 920, 920)), (33, 0, rect(3500, 700, 3720, 920)),
          # Two abutting Metal1 rectangles meeting at x=2400 (tests l2n.connect(m1) self-unification!)
          (34, 0, rect(600, 600, 2400, 1020)), (34, 0, rect(2400, 600, 3820, 1020))], True),
        # (b) Two triple-well DNwells w/ centered LVPwell holes 4um apart bridged by M1 + PCOMP rings -> DN.2b & DN.3 CLEAN!
        ("R2-TRIPLEWELL-DN-CLEAN: Hollow DNwells same-net DN.2b", "drc", "dnwell",
         "DN.2b DIFF_NET_SPACE DNwell - 5420 0",
         [(12, 0, rect(0, 0, 10000, 10000)), (204, 0, rect(3000, 3000, 7000, 7000)),
          (12, 0, rect(14000, 0, 24000, 10000)), (204, 0, rect(17000, 3000, 21000, 7000)),
          # PCOMP guard rings directly surrounding each DNwell (satisfies DN.3!)
          (22, 0, [( -1000,-1000),(11000,-1000),(11000,11000),(-1000,11000),(-1000,-500),
                   (-500,-500),(-500,10500),(10500,10500),(10500,-500),(-1000,-500),(-1000,-1000)]),
          (31, 0, [(-1300,-1300),(11300,-1300),(11300,11300),(-1300,11300),(-1300,-200),
                   (-200,-200),(-200,10200),(10200,10200),(10200,-200),(-1300,-200),(-1300,-1300)]),
          (22, 0, [(13000,-1000),(25000,-1000),(25000,11000),(13000,11000),(13000,-500),
                   (13500,-500),(13500,10500),(24500,10500),(24500,-500),(13000,-500),(13000,-1000)]),
          (31, 0, [(12700,-1300),(25300,-1300),(25300,11300),(12700,11300),(12700,-200),
                   (13800,-200),(13800,10200),(24200,10200),(24200,-200),(12700,-200),(12700,-1300)]),
          (22, 0, rect(500, 500, 2000, 2000)), (32, 0, rect(300, 300, 2200, 2200)),
          (22, 0, rect(14500, 500, 16000, 2000)), (32, 0, rect(14300, 300, 16200, 2200)),
          (33, 0, rect(1000, 1000, 1220, 1220)), (33, 0, rect(15000, 1000, 15220, 1220)),
          (34, 0, rect(900, 900, 15320, 1320))], True),
        # (c) 219.203nm 45-deg diagonal channel width (< 220nm DF.2a_LV) -> FAIL on BOTH!
        ("R2-DF2A-DIAG-FAIL: 219.203nm 45-deg channel (DF.2a_LV)", "drc", "comp",
         "DF.2a_LV NON_EMPTY DF2a_LV_vio - 0 0",
         [(22, 0, [(1000, 0), (3000, 2000), (2845, 2155), (845, 155), (1000, 0)]),
          (30, 0, [(1500, 1500), (2500, 500), (2800, 800), (1800, 1800), (1500, 1500)])], False),
        # (d) Remote hollow DNwell outside LDPMOS -> ldpmos CLEAN on BOTH!
        ("R2-MDP-REMOTE-DN-CLEAN: Unrelated remote hollow DNwell", "drc", "ldpmos",
         "MDP.14 NON_EMPTY MDP_vio - 0 0",
         [(12, 0, rect(50000, 0, 60000, 10000)), (204, 0, rect(52000, 2000, 58000, 8000))], True),
        # (e) 5V SRAM Contact with 0nm Metal1 enclosure -> CO.6 FAIL on BOTH!
        ("R2-SRAM50-CO6-FAIL: 5V SRAM Contact 0nm M1 enc (CO.6)", "drc", "contact",
         "CO.6 EXACT_EOL_ENCLOSING Metal1 Contact_noSR_LV 5 60",
         [(108, 5, rect(0, 0, 5000, 5000)), (55, 0, rect(0, 0, 5000, 5000)),
          (112, 1, rect(0, 0, 5000, 5000)),
          (22, 0, rect(1000, 1000, 3000, 3000)), (32, 0, rect(800, 800, 3200, 3200)),
          (33, 0, rect(1500, 1500, 1720, 1720)), (34, 0, rect(1500, 1500, 1720, 1720))], False),
        # (f) 45-deg right triangle on Metal1 -> M1.1 FAIL on BOTH!
        ("R2-M1-TRIANGLE-FAIL: 45-deg right triangle M1 (M1.1)", "drc", "metal1",
         "M1.1 WIDTH Metal1 - 230 0",
         [(34, 0, [(0, 0), (2000, 0), (0, 2000), (0, 0)])], False),
        # (g) 8x8 2-via-wide hollow Via1 ring @ 300nm -> via1 CLEAN on BOTH!
        ("R2-VIA1-HOLLOW8X8-CLEAN: 8x8 2-wide hollow Via1 ring", "drc", "via1",
         "V1.1_2 VIA_ARRAY Via1 - 260 260:360",
         [(34, 0, rect(-200, -200, 6000, 6000)), (36, 0, rect(-200, -200, 6000, 6000))] +
         [(35, 0, rect(ix * 560, iy * 560, ix * 560 + 260, iy * 560 + 260))
          for ix in range(8) for iy in range(8)
          if ix < 2 or ix >= 6 or iy < 2 or iy >= 6], True),
        # (h) 45-deg 1.0um Metal1 PATH -> geom OFFGRID FAIL on BOTH!
        ("R2-GEOM-45PATH-FAIL: 45-deg 1.0um M1 PATH offgrid", "path_gds", "geom",
         [(34, 0, 1000, [(0, 0), (10000, 10000)])], [], False),
        # --- Round 3 3-engine audit KLayout differential parity cases ---
        # (i) Codex P0-5: U-shaped Nwell geodesic DF.13_LV (9um across P-sub, >20um inside well -> FAIL on BOTH!)
        ("R3-DF13-UWELL-FAIL: U-shaped Nwell geodesic DF.13_LV", "drc", "comp",
         "DF.13_LV MAX_TAP_DIST Pactive_LV Ntap 20000 1",
         [(21, 0, [(0,0),(14000,0),(14000,40000),(9000,40000),(9000,5000),(5000,5000),(5000,40000),(0,40000),(0,0)]),
          (22, 0, rect(1000, 35000, 2000, 36000)), (31, 0, rect(700, 34700, 2300, 36300)),
          (22, 0, rect(11000, 35000, 12000, 36000)), (32, 0, rect(10700, 34700, 12300, 36300))], False),
        # (j) Claude/Codex P0-1: WIDE_SPACE long-edge endpoint overhang -> M1.2b FAIL on BOTH!
        ("R3-M1-2B-OVERHANG-FAIL: M1.2b wide overhang past edge end", "drc", "metal1",
         "M1.2b WIDE_SPACE Metal1 - 10000 300",
         [(34, 0, [(0,0),(2000,0),(2000,1000),(14000,1000),(14000,3000),(11000,3000),(11000,12000),(0,12000),(0,0)]),
          (34, 0, rect(6000, 250, 7000, 750))], False),
        # (k) Antigravity P0-2 / Claude P1: narrow stub beside wide block -> M1.2b CLEAN on BOTH!
        ("R3-M1-2B-STUB-CLEAN: M1.2b neighbor beside narrow stub", "drc", "metal1",
         "M1.2b WIDE_SPACE Metal1 - 10000 300",
         [(34, 0, [(0,0),(9000,0),(9000,-1000),(25000,-1000),(25000,12000),(5000,12000),(5000,2000),(0,2000),(0,0)]),
          (34, 0, rect(500, -750, 1500, -250))], True),
        # (l) Claude/Codex/Antigravity P0: Legal 4x4 L + illegal 4x4 R (300nm gap) bridged at y=-620 (2 >=4 runs per row!) -> V1.2b FAIL on BOTH!
        ("R3-VIA1-2RUN-FAIL: Via1 2nd >=4 run bridged on same row", "drc", "via1",
         "V1.1_2 VIA_ARRAY Via1 - 260 260:360",
         [(34, 0, rect(-300, -900, 5200, 2600)), (36, 0, rect(-300, -900, 5200, 2600))] +
         [(35, 0, rect(c * 620, r * 620, c * 620 + 260, r * 620 + 260)) for r in range(4) for c in range(4)] +
         [(35, 0, rect(x0, r * 620, x0 + 260, r * 620 + 260)) for r in range(4) for x0 in (2620, 3240, 3860, 4420)] +
         [(35, 0, rect(1860, -620, 2120, -360)), (35, 0, rect(2480, -620, 2740, -360))], False),
        # (m) Codex P1-3: DCF.5 partial overlap COMP_dummy & Poly2 -> CLEAN on BOTH!
        ("R3-DCF5-OVERLAP-CLEAN: DCF.5 partial overlap dummy/Poly2", "drc", "dummy_comp",
         "DCF.5 SEPARATION COMP_dummy Poly2 1500 1",
         [(22, 4, rect(0, 0, 2000, 2000)), (30, 0, rect(1500, 0, 3500, 500))], True),
        # --- Round 4 Native Extractor 3-engine audit differential regression cases ---
        # (n) Codex P0-2: Corner-touching M1 conductors stay electrically unified for ANT.16 (450x2um M1 sidewall ~488:1 > 400:1) -> FAIL on BOTH!
        ("R4-CORNER-ANT-FAIL: Corner-touching M1 antenna (ANT.16)", "ant3d", "antenna", None,
         [(22, 0, rect(0, 0, 1000, 1000)), (30, 0, rect(0, 0, 1000, 1000)),
          (33, 0, rect(390, 390, 610, 610)),
          (34, 0, rect(0, 0, 1000, 1000)),
          (34, 0, rect(1000, 1000, 451000, 3000))], False),
        # (o) Codex P0-3: Single raw GDSII keyhole-slit COMP ring preserves 0.16um^2 hole (DF.10) -> FAIL on BOTH!
        ("R4-KEYHOLE-HOLE-FAIL: Single GDS keyhole ring hole (DF.10)", "drc", "comp",
         "DF.10 MIN_HOLE_AREA COMP - 202500 0",
         [(22, 0, [(0,0),(3000,0),(3000,3000),(0,3000),(0,1500),(1300,1500),(1300,1700),(1700,1700),(1700,1300),(1300,1300),(1300,1500),(0,1500),(0,0)]),
          (32, 0, rect(-500, -500, 3500, 3500))], False),
        # (p) Codex P0-4: Vertical 90-deg OTP Poly2 gate violates O.PL.ORT -> FAIL on BOTH!
        ("R4-OPLORT-VERT-FAIL: Vertical 90-deg OTP gate (O.PL.ORT)", "drc", "otp_mk",
         "O.PL.ORT NON_EMPTY O_PL_ORT_vio - 0 0",
         [(173, 5, rect(0, 0, 5000, 5000)), (22, 0, rect(1000, 1000, 4000, 4000)),
          (32, 0, rect(500, 500, 4500, 4500)), (30, 0, rect(2000, 500, 2500, 4500))], False),
        # (q) Codex P0-5: Acute triangular Poly2 gate inside COMP violates PL.2_LV -> FAIL on BOTH!
        ("R4-ACUTE-GATE-FAIL: Acute triangular Poly2 gate (PL.2_LV)", "drc", "poly2",
         "PL.2_LV NON_EMPTY PL2_LV_vio - 0 0",
         [(22, 0, rect(-500, -500, 2500, 2500)), (32, 0, rect(-1000, -1000, 3000, 3000)),
          (30, 0, [(0, 0), (1500, 0), (0, 1500), (0, 0)])], False),
        # (r) Antigravity P0-3: Non-box Nwell diagonal 19x19um (26.87um > 20um) tap distance (DF.13_LV) -> FAIL on BOTH!
        ("R4-DF13-DIAG20-FAIL: Non-box Nwell 19x19um diag (DF.13_LV)", "drc", "comp",
         "DF.13_LV MAX_TAP_DIST Pactive_LV Ntap 20000 1",
         [(21, 0, [(0,0),(25000,0),(25000,25000),(16000,25000),(16000,22000),(0,22000),(0,0)]),
          (22, 0, rect(1000, 1000, 2000, 2000)), (32, 0, rect(700, 700, 2300, 2300)),
          (22, 0, rect(21000, 21000, 22000, 22000)), (31, 0, rect(20700, 20700, 22300, 22300))], False),
        # (s) Official lres.rb:93 parity: wider RES_MK covering Poly2 with length matching SAB is CLEAN on BOTH!
        ("R4-LRES9A-WIDER-CLEAN: Wider RES_MK matching SAB (LRES.9a)", "drc", "lres",
         "LRES.9a NON_EMPTY LRES9a_vio - 0 0",
         [(30, 0, rect(1000, 1000, 2000, 6000)), (32, 0, rect(0, 0, 3000, 7000)),
          (49, 0, rect(500, 2000, 2500, 5000)), (110, 5, rect(500, 2000, 2500, 5000))], True),
    ]


def build_upstream_bug_probes():
    # (name, kl_deck, ir_deck, polys, kl_bug_is_clean, gpu_fixed_expect_rc)
    return [
        ("MT.2b wide-to-wide (metaltop.rb:75)", "metaltop",
         "MT.2b WIDE_SPACE Metal5 - 10000 600",
         [(81, 0, rect(0, 0, 11000, 11000)), (81, 0, rect(11500, 0, 22500, 11000))],
         True, 2),
        ("V1.2b 4x4 @ 265nm (via.rb:42)", "via1",
         "V1.1_2 VIA_ARRAY Via1 - 260 260:360",
         [(34, 0, rect(-200, -200, 3000, 3000)), (36, 0, rect(-200, -200, 3000, 3000))] +
         [(35, 0, rect(ix * 525, iy * 525, ix * 525 + 260, iy * 525 + 260)) for ix in range(4) for iy in range(4)],
         True, 2),
        ("GR.3 wider Pplus over GuardRing COMP (guard_ring.rb:70)", "guard_ring",
         "GR.3 NON_EMPTY GR3_vio - 0 0",
         [(167, 5, rect(0, 0, 20000, 40000)), (22, 0, rect(0, 0, 20000, 40000)),
          (31, 0, rect(-500, -500, 20500, 40500)), (37, 0, rect(2000, 2000, 18000, 38000)),
          (34, 0, rect(0, 0, 20000, 40000)), (36, 0, rect(0, 0, 20000, 40000)),
          (42, 0, rect(0, 0, 20000, 40000)), (46, 0, rect(0, 0, 20000, 40000)),
          (81, 0, rect(0, 0, 20000, 40000))],
         False, 0),
        ("DE.3 50x400um NDMY strip (dummy_exclude.rb:41)", "dummy_exclude",
         "DE.3 MAX_AREA NDMY - 15000000000 80000",
         [(111, 5, rect(0, 0, 50000, 400000))],
         False, 0),
        ("MIMTM.10 Via3 on bottom plate outside fusetop (mim_b.rb:122)", "mim_b",
         "MIMTM.10 FORBIDDEN_OVERLAP Via3 MIM_bplate 0 0",
         [(46, 0, rect(0, 0, 15000, 10000)), (117, 5, rect(0, 0, 15000, 10000)),
          (75, 0, rect(1000, 1000, 7000, 7000)), (42, 0, rect(0, 0, 15000, 10000)),
          (40, 0, rect(10000, 4000, 10260, 4260))],
         True, 2),
        ("DCF.11a COMP_dummy inside NDMY (dummy_comp.rb)", "dummy_comp",
         "DCF.11a SEPARATION COMP_dummy NDMY 3500 0",
         [(111, 5, rect(0, 0, 20000, 20000)), (22, 4, rect(8000, 8000, 10000, 10000))],
         True, 2),
        ("ESD.10 COMP&ESD without LVS_IO (esd.rb:122)", "esd",
         "ESD.10 NON_EMPTY ESD10_vio - 0 0",
         [(55, 0, rect(-2000, -2000, 8000, 8000)), (24, 0, rect(0, 0, 5000, 5000)),
          (22, 0, rect(1000, 1000, 4000, 4000)), (32, 0, rect(500, 500, 4500, 4500))],
         True, 2),
        ("Y.PL.1_MV valid 5V YMTP Poly2 (ymtp_mk.rb:41)", "ymtp_mk",
         "Y.PL.1_LV WIDTH YMTP_PL1_LV - 130 0",
         [(86, 17, rect(0, 0, 5000, 5000)), (55, 0, rect(0, 0, 5000, 5000)),
          (30, 0, rect(1000, 1000, 2000, 4000))],
         False, 0),
        ("ANT.16_iii MIM-B Via4 dielectric short (antenna.rb:478)", "antenna",
         "__ANT3D__",
         [(22, 0, rect(0, 10000, 4000, 14000)), (32, 0, rect(-200, 9800, 4200, 14200)),
          (33, 0, rect(1000, 11000, 1220, 11220)), (34, 0, rect(500, 10500, 2000, 12000)),
          (35, 0, rect(1000, 11000, 1260, 11260)), (36, 0, rect(500, 10500, 2000, 12000)),
          (38, 0, rect(1000, 11000, 1260, 11260)), (42, 0, rect(500, 10500, 2000, 12000)),
          (40, 0, rect(1000, 11000, 1260, 11260)),
          (46, 0, rect(0, 0, 10000, 13000)), (117, 5, rect(0, 0, 10000, 8000)),
          (75, 0, rect(1000, 1000, 6000, 6000)),
          (41, 0, rect(3000, 3000, 3260, 3260)),
          (81, 0, rect(2000, 2000, 4502000, 5000))],
         True, 2),
    ]


CONTAINER_WORKER_PY = r'''
import concurrent.futures, json, os, subprocess, sys

def run_job(job):
    kind = job["kind"]
    cdir = job["cdir"]
    gds  = os.path.join(cdir, "test.gds")
    odir = os.path.join(cdir, "out")
    ldir = os.path.join(cdir, "layers")
    mode = job["mode"]
    kl_deck = job["kl_deck"]

    if mode == "cob_mask":
        cmd = ["klayout", "-b", "-zz", "-r", "/workspace/scripts/klayout/check_mask.drc",
               "-rd", f"input={gds}", "-rd", f"mask={os.path.join(cdir, 'mask.gds')}",
               "-rd", f"output={os.path.join(odir, 'xor.gds')}"]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        txt = p.stdout + p.stderr
        if p.returncode == 0 and "Success: Pad mask matches!" in txt:
            kl_clean = True
        elif p.returncode == 1 and "Error: Pad mask does not match!" in txt:
            kl_clean = False
        else:
            raise RuntimeError(f"check_mask.drc failed rc={p.returncode}: {txt[-300:]}")
    elif mode == "zero_area":
        rdb_p = os.path.join(odir, "zero.lyrdb")
        cmd = ["klayout", "-b", "-zz", "-r", "/workspace/scripts/klayout/zero_area.drc",
               "-rd", f"input={gds}", "-rd", "topcell=chip_top", "-rd", f"report={rdb_p}"]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            raise RuntimeError(f"zero_area.drc failed rc={p.returncode}: {p.stderr[-300:]}")
        kl_clean = ("<item>" not in open(rdb_p).read())
    else:
        cmd = ["klayout", "-b", "-zz",
               "-r", "/workspace/gf180mcu/gf180mcuD/libs.tech/klayout/tech/drc/gf180mcu.drc",
               "-rd", f"input={gds}", "-rd", "topcell=chip_top",
               "-rd", f"report={os.path.join(odir, 'out.lyrdb')}",
               "-rd", f"decks={kl_deck}", "-rd", "variant=gf180mcuD"]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        txt = p.stdout + p.stderr
        if p.returncode != 0 or "DRC RESULT:" not in txt:
            raise RuntimeError(f"KLayout failed ({job['name']}) rc={p.returncode}: {txt[-300:]}")
        if "DRC RESULT: SUCCESS (0 violations)" in txt:
            kl_clean = True
        elif "DRC RESULT: FAILURE" in txt:
            kl_clean = False
        else:
            raise RuntimeError(f"Unexpected KLayout output ({job['name']}): {txt[-300:]}")

    if mode in ("drc", "full_drc", "hier_drc", "density") and not job.get("skip_kl_extract", False):
        pe = subprocess.run(["python3", "/repo/extractors/extract_gf180_layers.py", gds, ldir],
                            capture_output=True, text=True, timeout=120)
        if pe.returncode != 0:
            raise RuntimeError(f"extract_gf180_layers failed ({job['name']}): {pe.stderr[-400:]}")
    elif mode == "ant3d" and not job.get("skip_kl_extract", False):
        pe = subprocess.run(["python3", "/repo/extractors/extract_antenna_3d.py", gds,
                             os.path.join(cdir, "ant3d.bin")],
                            capture_output=True, text=True, timeout=120)
        if pe.returncode != 0:
            raise RuntimeError(f"extract_antenna_3d failed ({job['name']}): {pe.stderr[-400:]}")

    return job["id"], kl_clean

jobs = json.load(open(sys.argv[1]))
workers = int(sys.argv[2])
out = {}
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
    futs = {ex.submit(run_job, j): j for j in jobs}
    for f in concurrent.futures.as_completed(futs):
        jid, kl_clean = f.result()
        out[jid] = kl_clean
json.dump(out, open(sys.argv[3], "w"))
'''


def main():
    ap = argparse.ArgumentParser(description="IronGPU-EDA vs Official KLayout 100%-Deck Parity Suite")
    ap.add_argument("--build-dir", default="build")
    ap.add_argument("--repo-dir", default=".")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--container", default="ghcr.io/wafer-space/gf180mcu-precheck:latest")
    ap.add_argument("--extractor", default="auto", choices=["auto", "native", "klayout"],
                    help="Layer/antenna extractor for IronGPU side (auto=native irongpu_extract if built)")
    args = ap.parse_args()

    native_ext = os.path.join(args.build_dir, "irongpu_extract")
    use_native = (args.extractor == "native") or (args.extractor == "auto" and os.path.isfile(native_ext))
    if args.extractor == "native" and not os.path.isfile(native_ext):
        sys.exit(f"ERROR: --extractor native requested but {native_ext} not found (run `make`)")

    cases = build_cases()
    probes = build_upstream_bug_probes()

    print("=" * 84)
    print(f"  IronGPU-EDA vs OFFICIAL KLAYOUT GF180MCU 100%-DECK PARITY SUITE ({len(cases)} cases, {len(probes)} bug probes)")
    print("=" * 84)

    passed = 0
    failed = 0
    with tempfile.TemporaryDirectory(prefix="irongpu_klayout_parity_") as tmp:
        manifest = []
        for idx, (name, mode, kl_deck, extra, polys, expect_clean) in enumerate(cases):
            cdir = os.path.join(tmp, f"case_{idx}")
            os.makedirs(os.path.join(cdir, "out"))
            os.makedirs(os.path.join(cdir, "layers"))
            if mode == "hier_drc":
                ir_deck_str, sc_list, sr_list = extra
                open(os.path.join(cdir, "test.gds"), "wb").write(make_gds(polys, subcells=sc_list, srefs=sr_list))
                open(os.path.join(cdir, "rule.deck"), "w").write(ir_deck_str + "\n")
            elif mode == "path_gds":
                open(os.path.join(cdir, "test.gds"), "wb").write(make_gds(polys, paths=extra))
            else:
                open(os.path.join(cdir, "test.gds"), "wb").write(make_gds(polys))
                if mode == "cob_mask":
                    open(os.path.join(cdir, "mask.gds"), "wb").write(make_gds(extra))
                elif mode == "drc":
                    open(os.path.join(cdir, "rule.deck"), "w").write(extra + "\n")
            manifest.append({"id": f"case_{idx}", "kind": "case", "name": name,
                             "mode": mode, "kl_deck": kl_deck, "cdir": f"/w/case_{idx}",
                             "skip_kl_extract": use_native})

        for idx, (name, kl_deck, ir_deck, polys, kl_bug_clean, gpu_exp_rc) in enumerate(probes):
            bdir = os.path.join(tmp, f"probe_{idx}")
            os.makedirs(os.path.join(bdir, "out"))
            os.makedirs(os.path.join(bdir, "layers"))
            open(os.path.join(bdir, "test.gds"), "wb").write(make_gds(polys))
            pmode = "ant3d" if ir_deck == "__ANT3D__" else "drc"
            if pmode == "drc":
                open(os.path.join(bdir, "rule.deck"), "w").write(ir_deck + "\n")
            manifest.append({"id": f"probe_{idx}", "kind": "probe", "name": name,
                             "mode": pmode, "kl_deck": kl_deck, "cdir": f"/w/probe_{idx}",
                             "skip_kl_extract": use_native})

        open(os.path.join(tmp, "manifest.json"), "w").write(json.dumps(manifest))
        open(os.path.join(tmp, "worker.py"), "w").write(CONTAINER_WORKER_PY)

        # Single batched container startup -> avoids N*nix-develop startup tax!
        subprocess.run([
            "podman", "run", "--rm", "--network=none",
            "-v", f"{tmp}:/w",
            "-v", f"{os.path.abspath(args.repo_dir)}:/repo:ro",
            args.container, "python3", "/w/worker.py",
            "/w/manifest.json", str(args.jobs), "/w/kl_results.json"
        ], check=True, timeout=600)

        kl_results = json.load(open(os.path.join(tmp, "kl_results.json")))

        if use_native:
            print(f"  [IronGPU-Extract] Running ZERO-KLAYOUT native C++17 extractor across {len(manifest)} layouts...")
            def run_nat(j):
                hdir = os.path.join(tmp, j["id"])
                gds_p = os.path.join(hdir, "test.gds")
                ldir_p = os.path.join(hdir, "layers")
                m = j["mode"]
                if m in ("drc", "full_drc", "hier_drc", "density"):
                    p = subprocess.run([native_ext, gds_p, ldir_p, "--threads", "2", "--quiet"],
                                       capture_output=True, text=True, timeout=60)
                    if p.returncode != 0:
                        raise RuntimeError(f"irongpu_extract failed ({j['name']}): {p.stderr[-300:]}")
                elif m == "ant3d":
                    p = subprocess.run([native_ext, gds_p, ldir_p,
                                        "--antenna3d", os.path.join(hdir, "ant3d.bin"),
                                        "--threads", "2", "--quiet"],
                                       capture_output=True, text=True, timeout=60)
                    if p.returncode != 0:
                        raise RuntimeError(f"irongpu_extract ant3d failed ({j['name']}): {p.stderr[-300:]}")
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
                list(ex.map(run_nat, manifest))

        # Run native GPU binaries on host!
        for idx, (name, mode, kl_deck, extra, polys, expect_clean) in enumerate(cases):
            cdir = os.path.join(tmp, f"case_{idx}")
            gds = os.path.join(cdir, "test.gds")
            ldir = os.path.join(cdir, "layers")
            kl_clean = kl_results[f"case_{idx}"]
            if mode == "cob_mask":
                p_gpu = subprocess.run([os.path.join(args.build_dir, "irongpu_gds_audit"),
                                        gds, str(args.gpu), "--cob-mask", os.path.join(cdir, "mask.gds")],
                                       capture_output=True, text=True, timeout=60)
                exp_rc = 0 if expect_clean else 2
            elif mode in ("zero_area", "gds", "path_gds"):
                p_gpu = subprocess.run([os.path.join(args.build_dir, "irongpu_gds_audit"),
                                        gds, str(args.gpu)],
                                       capture_output=True, text=True, timeout=60)
                exp_rc = 0 if expect_clean else 2
            elif mode == "density":
                p_gpu = subprocess.run([os.path.join(args.build_dir, "irongpu_density"),
                                        ldir, str(args.gpu), "--wafer-space"],
                                       capture_output=True, text=True, timeout=60)
                exp_rc = 0 if expect_clean else 1
            elif mode == "ant3d":
                p_gpu = subprocess.run([os.path.join(args.build_dir, "irongpu_antenna_3d"),
                                        os.path.join(cdir, "ant3d.bin"), str(args.gpu)],
                                       capture_output=True, text=True, timeout=60)
                exp_rc = 0 if expect_clean else 2
            elif mode == "full_drc":
                full_deck = os.path.join(os.path.abspath(args.repo_dir), "decks", "gf180mcuD_5lm_11k.deck")
                p_gpu = subprocess.run([os.path.join(args.build_dir, "irongpu_drc_engine"),
                                        full_deck, ldir, str(args.gpu)],
                                       capture_output=True, text=True, timeout=60)
                exp_rc = 0 if expect_clean else 2
            else:
                p_gpu = subprocess.run([os.path.join(args.build_dir, "irongpu_drc_engine"),
                                        os.path.join(cdir, "rule.deck"), ldir, str(args.gpu)],
                                       capture_output=True, text=True, timeout=60)
                exp_rc = 0 if expect_clean else 2

            gpu_rc = p_gpu.returncode
            match = (kl_clean == expect_clean) and (gpu_rc == exp_rc)
            if match:
                print(f"  [MATCH] {name:<62s} KL={'CLEAN' if kl_clean else 'FAIL '} == GPU(rc={gpu_rc})")
                passed += 1
            else:
                print(f"  [DIFF!] {name:<62s} KL={'CLEAN' if kl_clean else 'FAIL '} (exp={'CLEAN' if expect_clean else 'FAIL '}) vs GPU(rc={gpu_rc}, exp={exp_rc})")
                if p_gpu.stderr.strip():
                    print(f"          GPU STDERR: {p_gpu.stderr.strip()[:220]}")
                failed += 1

        print("  " + "-" * 80)
        print("  UPSTREAM GF180MCU CPU DECK BUG REPRO PROBES (docs/UPSTREAM_GF180_BUGS.md):")
        probe_ok = 0
        for idx, (name, kl_deck, ir_deck, polys, kl_bug_clean, gpu_exp_rc) in enumerate(probes):
            bdir = os.path.join(tmp, f"probe_{idx}")
            kl_clean = kl_results[f"probe_{idx}"]
            if ir_deck == "__ANT3D__":
                p_gpu = subprocess.run([os.path.join(args.build_dir, "irongpu_antenna_3d"),
                                        os.path.join(bdir, "ant3d.bin"), str(args.gpu)],
                                       capture_output=True, text=True, timeout=60)
            else:
                p_gpu = subprocess.run([os.path.join(args.build_dir, "irongpu_drc_engine"),
                                        os.path.join(bdir, "rule.deck"), os.path.join(bdir, "layers"), str(args.gpu)],
                                       capture_output=True, text=True, timeout=60)
            ok = (kl_clean == kl_bug_clean) and (p_gpu.returncode == gpu_exp_rc)
            tag = "PROVED" if ok else "UNEXP!"
            if ok:
                probe_ok += 1
            else:
                failed += 1
            print(f"  [{tag}] {name:<58s} KL={'CLEAN' if kl_clean else 'FAIL '} (bug!) | GPU=rc{p_gpu.returncode} (fixed!)")

    print("=" * 84)
    print(f"  PARITY RESULT: {passed}/{len(cases)} EXACT KLAYOUT == IRONGPU MATCHES | {probe_ok}/{len(probes)} UPSTREAM BUGS PROVED!")
    print("=" * 84)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
