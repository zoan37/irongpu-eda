#!/usr/bin/env python3
"""
IronGPU-EDA Adversarial Self-Contained Regression & Verification Suite
Works identically across ALL 3 backends:
  - AMD ROCm/HIP        (--backend hip   --build-dir build)
  - NVIDIA CUDA         (--backend cuda  --build-dir build)
  - Apple Silicon Metal (--backend metal --build-dir build)

Verifies BOTH clean passing cases AND adversarial P0/P1 failure cases:
  - Corner-to-corner Euclidean DRC spacing & 45-deg narrow strips
  - Order-independent ViaDRC across spatial-hash boundaries & negative origins
  - Floating vias outside all metal AND vias inside metal holes
  - Diagonal-edge Green's-Theorem density & sliding-window enforcement
  - Truncated GDSII, acute triangles, diamond vias, 2nm DBU, off-grid SREFs
  - Diode-clamped ANT.16 without artificial 8000 floor
  - Reciprocal bipartite LVS wire swap & fail-closed missing/empty inputs
"""
import argparse
import os
import platform
import struct
import subprocess
import sys
import tempfile


def write_edges_bin(path, edges, n_polys, dx0, dy0, dx1, dy1):
    with open(path, "wb") as f:
        f.write(struct.pack("<8sIIiiii", b"IGED0001", len(edges), n_polys, dx0, dy0, dx1, dy1))
        for e in edges:
            f.write(struct.pack("<iiiiIHH", *e))


def rect_ccw_edges(x0, y0, x1, y1, poly_id):
    return [
        (x0, y0, x1, y0, poly_id, 0, 0),  # bottom (+X)
        (x1, y0, x1, y1, poly_id, 1, 0),  # right  (+Y)
        (x1, y1, x0, y1, poly_id, 2, 0),  # top    (-X)
        (x0, y1, x0, y0, poly_id, 3, 0),  # left   (-Y)
    ]


def rect_cw_hole_edges(x0, y0, x1, y1, poly_id):
    return [
        (x0, y0, x0, y1, poly_id, 1, 0),  # left of hole  (+Y, material LEFT = outside hole)
        (x0, y1, x1, y1, poly_id, 0, 0),  # top of hole   (+X, material UP   = outside hole)
        (x1, y1, x1, y0, poly_id, 3, 0),  # right of hole (-Y, material RIGHT= outside hole)
        (x1, y0, x0, y0, poly_id, 2, 0),  # bot of hole   (-X, material DOWN = outside hole)
    ]


def write_vias_bin(path, vias, dx0, dy0, dx1, dy1):
    with open(path, "wb") as f:
        f.write(struct.pack("<8sIiiii", b"IGVI0001", len(vias), dx0, dy0, dx1, dy1))
        for v in vias:
            f.write(struct.pack("<4i", *v))


def write_ant_bin(path, nets, n_diodes=0):
    with open(path, "wb") as f:
        f.write(struct.pack("<8sII", b"IGAN0002", len(nets), n_diodes))
        for n in nets:
            f.write(struct.pack("<7fI", *n))


def build_bipartite_graph(dev_types, edges_dn):
    """Build valid undirected CSR bipartite graph from device types and (dev, net, pin_lbl) tuples."""
    nd = len(dev_types)
    nn = max(n for _, n, _ in edges_dn) + 1
    nv = nd + nn
    adj = [[] for _ in range(nv)]
    for d, n, lbl in edges_dn:
        adj[d].append((nd + n, lbl))
        adj[nd + n].append((d, lbl ^ 0x100000000))
    init_c = [0x1000 + t for t in dev_types] + [0x9000 + i for i in range(nn)]
    off = [0]
    nbr = []
    elbl = []
    for u in range(nv):
        for v, l in adj[u]:
            nbr.append(v)
            elbl.append(l)
        off.append(len(nbr))
    return nd, nn, init_c, off, nbr, elbl


def write_lvs_bin(path, g_sch, g_lay):
    with open(path, "wb") as f:
        f.write(b"IGLVS001")
        for nd, nn, init_c, off, nbr, elbl in (g_sch, g_lay):
            f.write(struct.pack("<III", nd, nn, len(nbr)))
            f.write(struct.pack(f"<{len(init_c)}Q", *init_c))
            f.write(struct.pack(f"<{len(off)}I", *off))
            f.write(struct.pack(f"<{len(nbr)}I", *nbr))
            f.write(struct.pack(f"<{len(elbl)}Q", *elbl))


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
    b0 = sign | ((exp + 64) & 0x7F)
    return bytes([b0]) + mant.to_bytes(7, "big")


def gds_rec(rtype, dtype, payload=b""):
    if len(payload) % 2 == 1:
        payload += b"\x00"
    return struct.pack(">HBB", 4 + len(payload), rtype, dtype) + payload


def make_gds(polys, dbu_m=1e-9, sref_xy=None, include_endlib=True):
    """Build a minimal valid GDSII stream with given [(layer, dtype, [(x,y)...]), ...]."""
    out = bytearray()
    out += gds_rec(0x00, 0x02, struct.pack(">H", 600))  # HEADER
    out += gds_rec(0x01, 0x02, b"\x00" * 24)            # BGNLIB
    out += gds_rec(0x02, 0x06, b"TESTLIB")              # LIBNAME
    out += gds_rec(0x03, 0x05, gds_real8(1e-3) + gds_real8(dbu_m))  # UNITS
    out += gds_rec(0x05, 0x02, b"\x00" * 24)            # BGNSTR
    out += gds_rec(0x06, 0x06, b"chip_top")             # STRNAME
    for layer, dtype, pts in polys:
        out += gds_rec(0x08, 0x00)                      # BOUNDARY
        out += gds_rec(0x0D, 0x02, struct.pack(">h", layer))
        out += gds_rec(0x0E, 0x02, struct.pack(">h", dtype))
        xy = b"".join(struct.pack(">ii", x, y) for x, y in pts)
        out += gds_rec(0x10, 0x03, xy)
        out += gds_rec(0x11, 0x00)                      # ENDEL
    if sref_xy is not None:
        out += gds_rec(0x0A, 0x00)                      # SREF
        out += gds_rec(0x12, 0x06, b"subcell")          # SNAME
        out += gds_rec(0x10, 0x03, struct.pack(">ii", sref_xy[0], sref_xy[1]))
        out += gds_rec(0x11, 0x00)                      # ENDEL
    out += gds_rec(0x07, 0x00)                          # ENDSTR
    if include_endlib:
        out += gds_rec(0x04, 0x00)                      # ENDLIB
    return bytes(out)


def run_tool(backend, build_dir, gpu_id, tool, args):
    if backend == "metal":
        cmd = [os.path.join(build_dir, "irongpu_metal"), tool] + args
    else:
        bmap = {
            "gds": "irongpu_gds_audit",
            "drc": "irongpu_drc_v2",
            "viadrc": "irongpu_viadrc",
            "enclose": "irongpu_enclose",
            "density": "irongpu_density",
            "antenna": "irongpu_antenna_v2",
            "lvs": "irongpu_lvs",
        }
        cmd = [os.path.join(build_dir, bmap[tool])] + args + [str(gpu_id)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout + "\n" + p.stderr


def main():
    ap = argparse.ArgumentParser(description="IronGPU-EDA Adversarial Verification Suite")
    ap.add_argument("--build-dir", default="build")
    ap.add_argument("--backend", default="auto", choices=["auto", "hip", "cuda", "metal"])
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    backend = args.backend
    if backend == "auto":
        backend = "metal" if platform.system() == "Darwin" else "hip"

    passed = 0
    failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        if cond:
            print(f"  [PASS] {name:<36s} {detail}")
            passed += 1
        else:
            print(f"  [FAIL] {name:<36s} {detail}")
            failed += 1

    print("=" * 78)
    print(f"  IronGPU-EDA ADVERSARIAL REGRESSION SUITE (backend={backend.upper()}, dir={args.build_dir})")
    print("=" * 78)

    with tempfile.TemporaryDirectory(prefix="irongpu_test_") as tmp:
        empty_dir = os.path.join(tmp, "empty")
        os.makedirs(empty_dir)

        # ---- [1-4] DRC v2: clean, corner-to-corner Euclidean, 45-deg narrow strip, fail-closed ----
        d1 = os.path.join(tmp, "drc_clean")
        os.makedirs(d1)
        write_edges_bin(os.path.join(d1, "Metal1_edges.bin"),
                        rect_ccw_edges(0, 0, 500, 500, 0) + rect_ccw_edges(800, 0, 1300, 500, 1),
                        2, 0, 0, 2000, 2000)
        rc, out = run_tool(backend, args.build_dir, args.gpu, "drc", [d1])
        check("DRC-1: Clean Metal1 spacing", rc == 0, f"(rc={rc})")

        d2 = os.path.join(tmp, "drc_corner")
        os.makedirs(d2)
        write_edges_bin(os.path.join(d2, "Metal1_edges.bin"),
                        rect_ccw_edges(0, 0, 500, 500, 0) + rect_ccw_edges(600, 600, 1100, 1100, 1),
                        2, 0, 0, 2000, 2000)
        rc, out = run_tool(backend, args.build_dir, args.gpu, "drc", [d2])
        check("DRC-2: Corner-to-corner 141nm < 230", rc == 2, f"(rc={rc})")

        d3 = os.path.join(tmp, "drc_diag")
        os.makedirs(d3)
        # 45-deg rotated narrow strip: (0,100)->(500,600)->(600,500)->(100,0), width = 100*sqrt(2) = 141.4 nm < 230 nm
        diag_poly = [
            (100, 0, 600, 500, 0, 4, 0),
            (600, 500, 500, 600, 0, 4, 0),
            (500, 600, 0, 100, 0, 4, 0),
            (0, 100, 100, 0, 0, 4, 0),
        ]
        write_edges_bin(os.path.join(d3, "Metal1_edges.bin"), diag_poly, 1, 0, 0, 1000, 1000)
        rc, out = run_tool(backend, args.build_dir, args.gpu, "drc", [d3])
        check("DRC-3: 45-deg 141nm narrow strip", rc == 2, f"(rc={rc})")

        rc, out = run_tool(backend, args.build_dir, args.gpu, "drc", [empty_dir])
        check("DRC-4: Empty dir fails closed", rc == 1, f"(rc={rc})")

        # ---- [5-8] ViaDRC: clean, order-independent cell-boundary straddle + negative origin, fail-closed ----
        v1 = os.path.join(tmp, "via_clean")
        os.makedirs(v1)
        write_vias_bin(os.path.join(v1, "Via1_vias.bin"), [(0, 0, 260, 260), (600, 0, 860, 260)], 0, 0, 4000, 4000)
        rc, out = run_tool(backend, args.build_dir, args.gpu, "viadrc", [v1])
        check("VIA-1: Clean 260nm Via1 pair", rc == 0, f"(rc={rc})")

        v2a = os.path.join(tmp, "via_order_a")
        v2b = os.path.join(tmp, "via_order_b")
        os.makedirs(v2a); os.makedirs(v2b)
        # Straddles cell boundary x=2000 with 200nm illegal gap (< 260nm), shifted by -4000nm origin!
        write_vias_bin(os.path.join(v2a, "Via1_vias.bin"), [(2260, 0, 2520, 260), (1800, 0, 2060, 260)], -4000, -4000, 4000, 4000)
        write_vias_bin(os.path.join(v2b, "Via1_vias.bin"), [(1800, 0, 2060, 260), (2260, 0, 2520, 260)], -4000, -4000, 4000, 4000)
        rc_a, _ = run_tool(backend, args.build_dir, args.gpu, "viadrc", [v2a])
        rc_b, _ = run_tool(backend, args.build_dir, args.gpu, "viadrc", [v2b])
        check("VIA-2: Order-invariant boundary gap", rc_a == 2 and rc_b == 2, f"(rc_a={rc_a}, rc_b={rc_b})")

        rc, _ = run_tool(backend, args.build_dir, args.gpu, "viadrc", [empty_dir])
        check("VIA-3: Empty dir fails closed", rc == 1, f"(rc={rc})")

        # ---- [9-12] Enclosure: clean, floating via outside metal, via inside metal hole, fail-closed ----
        e_clean_v = os.path.join(tmp, "enc_cv"); e_clean_m = os.path.join(tmp, "enc_cm")
        os.makedirs(e_clean_v); os.makedirs(e_clean_m)
        write_vias_bin(os.path.join(e_clean_v, "Via1_vias.bin"), [(370, 370, 630, 630)], 0, 0, 2000, 2000)
        write_edges_bin(os.path.join(e_clean_m, "Metal1_edges.bin"), rect_ccw_edges(0, 0, 1000, 1000, 0), 1, 0, 0, 2000, 2000)
        write_edges_bin(os.path.join(e_clean_m, "Metal2_edges.bin"), rect_ccw_edges(0, 0, 1000, 1000, 0), 1, 0, 0, 2000, 2000)
        rc, _ = run_tool(backend, args.build_dir, args.gpu, "enclose", [e_clean_v, e_clean_m])
        check("ENC-1: Clean centered Via1 in M1/M2", rc == 0, f"(rc={rc})")

        e_float_v = os.path.join(tmp, "enc_fv")
        os.makedirs(e_float_v)
        write_vias_bin(os.path.join(e_float_v, "Via1_vias.bin"), [(8000, 8000, 8260, 8260)], 0, 0, 10000, 10000)
        rc, _ = run_tool(backend, args.build_dir, args.gpu, "enclose", [e_float_v, e_clean_m])
        check("ENC-2: Floating via outside metal", rc == 2, f"(rc={rc})")

        e_hole_v = os.path.join(tmp, "enc_hv"); e_hole_m = os.path.join(tmp, "enc_hm")
        os.makedirs(e_hole_v); os.makedirs(e_hole_m)
        # Outer metal [0,0..3000,3000] with CW hole [1000,1000..2000,2000]; via sits INSIDE the hole at [1370..1630]!
        plate_with_hole = rect_ccw_edges(0, 0, 3000, 3000, 0) + rect_cw_hole_edges(1000, 1000, 2000, 2000, 0)
        write_vias_bin(os.path.join(e_hole_v, "Via1_vias.bin"), [(1370, 1370, 1630, 1630)], 0, 0, 4000, 4000)
        write_edges_bin(os.path.join(e_hole_m, "Metal1_edges.bin"), plate_with_hole, 1, 0, 0, 4000, 4000)
        write_edges_bin(os.path.join(e_hole_m, "Metal2_edges.bin"), rect_ccw_edges(0, 0, 3000, 3000, 0), 1, 0, 0, 4000, 4000)
        rc, _ = run_tool(backend, args.build_dir, args.gpu, "enclose", [e_hole_v, e_hole_m])
        check("ENC-3: Via inside metal hole", rc == 2, f"(rc={rc})")

        rc, _ = run_tool(backend, args.build_dir, args.gpu, "enclose", [empty_dir, empty_dir])
        check("ENC-4: Empty dirs fail closed", rc == 1, f"(rc={rc})")

        # ---- [13-17] GDSAudit: clean, truncated, acute, diamond via, 2nm DBU offgrid, SREF offgrid ----
        g_clean = os.path.join(tmp, "clean.gds")
        open(g_clean, "wb").write(make_gds([
            (34, 0, [(0, 0), (1000, 0), (1000, 1000), (0, 1000), (0, 0)]),
            (35, 0, [(100, 100), (360, 100), (360, 360), (100, 360), (100, 100)]),
        ]))
        rc, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_clean])
        check("GDS-1: Clean synthetic GDSII", rc == 0, f"(rc={rc})")

        g_trunc = os.path.join(tmp, "trunc.gds")
        open(g_trunc, "wb").write(make_gds([
            (34, 0, [(0, 0), (1000, 0), (1000, 1000), (0, 1000), (0, 0)]),
        ], include_endlib=False))
        rc, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_trunc])
        check("GDS-2: Truncated GDSII rejected", rc == 1, f"(rc={rc})")

        g_acute = os.path.join(tmp, "acute.gds")
        open(g_acute, "wb").write(make_gds([
            (34, 0, [(0, 0), (1000, 0), (500, 500), (0, 0)]),
        ]))
        rc, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_acute])
        check("GDS-3: Acute triangle enforced", rc == 2, f"(rc={rc})")

        g_diamond = os.path.join(tmp, "diamond_via.gds")
        open(g_diamond, "wb").write(make_gds([
            (35, 0, [(130, 0), (260, 130), (130, 260), (0, 130), (130, 0)]),
        ]))
        rc, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_diamond])
        check("GDS-4: Diamond 260nm Via1 rejected", rc == 2, f"(rc={rc})")

        g_2nm = os.path.join(tmp, "dbu2nm.gds")
        # 2 nm DBU: coordinate x=1 -> 2 nm (off 5 nm grid!)
        open(g_2nm, "wb").write(make_gds([
            (34, 0, [(1, 0), (501, 0), (501, 500), (1, 500), (1, 0)]),
        ], dbu_m=2e-9))
        rc, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_2nm])
        check("GDS-5: 2nm DBU off-grid caught", rc == 2, f"(rc={rc})")

        g_sref = os.path.join(tmp, "sref_og.gds")
        open(g_sref, "wb").write(make_gds([
            (34, 0, [(0, 0), (1000, 0), (1000, 1000), (0, 1000), (0, 0)]),
        ], sref_xy=(1, 0)))
        rc, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_sref])
        check("GDS-6: 1nm off-grid SREF caught", rc == 2, f"(rc={rc})")

        # ---- [18-19] Antenna v2: 0.54um M1 catches 400um/1um2, no 8000 diode floor ----
        a1 = os.path.join(tmp, "ant_m1.bin")
        write_ant_bin(a1, [(400.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0)])
        rc, _ = run_tool(backend, args.build_dir, args.gpu, "antenna", [a1])
        check("ANT-1: 400um M1 (432:1 > 400:1)", rc == 2, f"(rc={rc})")

        a2 = os.path.join(tmp, "ant_diode_no_floor.bin")
        # diff=1.0 -> limit=2600:1; 3000um M1 -> 3240:1 > 2600:1 (even with flags=1!)
        write_ant_bin(a2, [(3000.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1)], n_diodes=1)
        rc, _ = run_tool(backend, args.build_dir, args.gpu, "antenna", [a2])
        check("ANT-2: No fake 8000 diode floor", rc == 2, f"(rc={rc})")

        # ---- [20-22] LVS: clean, valid reciprocal wire swap, fail-closed missing file ----
        g_base = build_bipartite_graph([1, 2, 3], [
            (0, 0, 10), (0, 1, 20),
            (1, 1, 10), (1, 2, 20),
            (2, 2, 10), (2, 3, 20),
        ])
        g_swap = build_bipartite_graph([1, 2, 3], [
            (0, 0, 10), (0, 2, 20),
            (1, 1, 10), (1, 1, 20),
            (2, 2, 10), (2, 3, 20),
        ])
        l1 = os.path.join(tmp, "lvs_clean.bin")
        write_lvs_bin(l1, g_base, g_base)
        rc, _ = run_tool(backend, args.build_dir, args.gpu, "lvs", [l1])
        check("LVS-1: Clean matching graph", rc == 0, f"(rc={rc})")

        l2 = os.path.join(tmp, "lvs_swap.bin")
        write_lvs_bin(l2, g_base, g_swap)
        rc, _ = run_tool(backend, args.build_dir, args.gpu, "lvs", [l2])
        check("LVS-2: Reciprocal wire swap caught", rc == 2, f"(rc={rc})")

        rc, _ = run_tool(backend, args.build_dir, args.gpu, "lvs", [os.path.join(tmp, "does_not_exist.bin")])
        check("LVS-3: Missing file fails closed", rc == 1, f"(rc={rc})")

        # ---- [23-25] Density v2 (HIP/CUDA): 45-deg diamond = 50%, half-die window fail, fail-closed ----
        if backend != "metal":
            dens_diag = os.path.join(tmp, "dens_diag")
            os.makedirs(dens_diag)
            # 400x400 um die with diamond (200,0)->(400,200)->(200,400)->(0,200) = EXACTLY 50% area!
            diamond = [
                (200000, 0, 400000, 200000, 0, 4, 0),
                (400000, 200000, 200000, 400000, 0, 4, 0),
                (200000, 400000, 0, 200000, 0, 4, 0),
                (0, 200000, 200000, 0, 0, 4, 0),
            ]
            write_edges_bin(os.path.join(dens_diag, "Metal1_edges.bin"), diamond, 1, 0, 0, 400000, 400000)
            rc, out = run_tool(backend, args.build_dir, args.gpu, "density", [dens_diag])
            check("DENS-1: 45-deg diamond 50% global+win", rc == 0 and "50.00%" in out, f"(rc={rc})")

            dens_half = os.path.join(tmp, "dens_half")
            os.makedirs(dens_half)
            # 800x400 um die with right half 100% filled, left half 0% filled -> 50% global, 0%..100% windows -> MUST FAIL!
            write_edges_bin(os.path.join(dens_half, "Metal1_edges.bin"),
                            rect_ccw_edges(400000, 0, 800000, 400000, 0), 1, 0, 0, 800000, 400000)
            rc, out = run_tool(backend, args.build_dir, args.gpu, "density", [dens_half])
            check("DENS-2: 0%..100% window violation", rc == 1, f"(rc={rc})")

            rc, _ = run_tool(backend, args.build_dir, args.gpu, "density", [empty_dir])
            check("DENS-3: Empty dir fails closed", rc == 1, f"(rc={rc})")

            # ---- [26-30] Foundry-Agnostic irongpu_drc_engine: Wide Metal, Min Area, 4x4 Via Array, CO.4/7/10, 5V MV ----
            eng_bin = os.path.join(args.build_dir, "irongpu_drc_engine")
            if os.path.isfile(eng_bin):
                def run_eng(deck_lines, ldir):
                    dp = os.path.join(ldir, "t.deck")
                    open(dp, "w").write("\n".join(deck_lines) + "\n")
                    p = subprocess.run([eng_bin, dp, ldir, str(args.gpu)], capture_output=True, text=True, timeout=60)
                    return p.returncode, p.stdout + p.stderr

                # ENG-1: Wide Metal M1.2b (>10um wide, 250nm gap < 300nm MUST FAIL; narrow 500nm @ 250nm MUST PASS!)
                w_fail = os.path.join(tmp, "eng_wide_fail"); os.makedirs(w_fail)
                write_edges_bin(os.path.join(w_fail, "Metal1_edges.bin"),
                                rect_ccw_edges(0, 0, 11000, 11000, 0) + rect_ccw_edges(11250, 0, 22250, 11000, 1),
                                2, 0, 0, 25000, 15000)
                rc_wf, _ = run_eng(["M1.2b WIDE_SPACE Metal1 - 10000 300"], w_fail)
                w_pass = os.path.join(tmp, "eng_wide_pass"); os.makedirs(w_pass)
                write_edges_bin(os.path.join(w_pass, "Metal1_edges.bin"),
                                rect_ccw_edges(0, 0, 500, 500, 0) + rect_ccw_edges(750, 0, 1250, 500, 1),
                                2, 0, 0, 4000, 4000)
                rc_wp, _ = run_eng(["M1.2b WIDE_SPACE Metal1 - 10000 300"], w_pass)
                check("ENG-1: M1.2b Wide Metal (>10um)", rc_wf == 2 and rc_wp == 0, f"(wide={rc_wf}, narrow={rc_wp})")

                # ENG-2: M1.3 Min Area (250x250nm = 62500 nm^2 < 144400 nm^2 MUST FAIL!)
                ma_d = os.path.join(tmp, "eng_minarea"); os.makedirs(ma_d)
                write_edges_bin(os.path.join(ma_d, "Metal1_edges.bin"),
                                rect_ccw_edges(0, 0, 250, 250, 0), 1, 0, 0, 2000, 2000)
                rc_ma, _ = run_eng(["M1.3 MIN_AREA Metal1 - 144400 0"], ma_d)
                check("ENG-2: M1.3 Min Area (0.0625<0.144)", rc_ma == 2, f"(rc={rc_ma})")

                # ENG-3: V1.2b 4x4 Via1 Array @ 300nm (<360nm MUST FAIL; 3x3 @ 300nm MUST PASS!)
                va_4 = os.path.join(tmp, "eng_va4"); os.makedirs(va_4)
                v4x4 = [(ix * 560, iy * 560, ix * 560 + 260, iy * 560 + 260) for ix in range(4) for iy in range(4)]
                write_vias_bin(os.path.join(va_4, "Via1_vias.bin"), v4x4, 0, 0, 5000, 5000)
                rc_v4, _ = run_eng(["V1.1_2 VIA_ARRAY Via1 - 260 260:360"], va_4)
                va_3 = os.path.join(tmp, "eng_va3"); os.makedirs(va_3)
                v3x3 = [(ix * 560, iy * 560, ix * 560 + 260, iy * 560 + 260) for ix in range(3) for iy in range(3)]
                write_vias_bin(os.path.join(va_3, "Via1_vias.bin"), v3x3, 0, 0, 5000, 5000)
                rc_v3, _ = run_eng(["V1.1_2 VIA_ARRAY Via1 - 260 260:360"], va_3)
                check("ENG-3: V1.2b 4x4 Via Array (300<360)", rc_v4 == 2 and rc_v3 == 0, f"(4x4={rc_v4}, 3x3={rc_v3})")

                # ENG-4: CO.4 Enclose (50<70nm), CO.7 Separation (100<150nm), CO.10 Forbidden Contact-on-Gate
                fe_d = os.path.join(tmp, "eng_feol"); os.makedirs(fe_d)
                write_edges_bin(os.path.join(fe_d, "COMP_edges.bin"), rect_ccw_edges(0, 0, 1000, 1000, 0), 1, 0, 0, 4000, 4000)
                write_edges_bin(os.path.join(fe_d, "Contact_COMP_edges.bin"), rect_ccw_edges(50, 200, 270, 420, 0), 1, 0, 0, 4000, 4000)
                write_edges_bin(os.path.join(fe_d, "Poly2_edges.bin"), rect_ccw_edges(370, 0, 650, 1000, 0), 1, 0, 0, 4000, 4000)
                write_edges_bin(os.path.join(fe_d, "Gate_edges.bin"), rect_ccw_edges(370, 0, 650, 1000, 0), 1, 0, 0, 4000, 4000)
                write_edges_bin(os.path.join(fe_d, "Contact_edges.bin"), rect_ccw_edges(400, 400, 620, 620, 0), 1, 0, 0, 4000, 4000)
                rc_c4, _  = run_eng(["CO.4 ENCLOSING COMP Contact_COMP 70 70"], fe_d)
                rc_c7, _  = run_eng(["CO.7 SEPARATION Contact_COMP Poly2 150 1"], fe_d)
                rc_c10, _ = run_eng(["CO.10 FORBIDDEN_OVERLAP Contact Gate 0 0"], fe_d)
                check("ENG-4: CO.4/CO.7/CO.10 FEOL rules", rc_c4 == 2 and rc_c7 == 2 and rc_c10 == 2,
                      f"(CO.4={rc_c4}, CO.7={rc_c7}, CO.10={rc_c10})")

                # ENG-5: DF.1a_MV 5V COMP width (250nm < 300nm MUST FAIL!)
                mv_d = os.path.join(tmp, "eng_5v"); os.makedirs(mv_d)
                write_edges_bin(os.path.join(mv_d, "COMP_MV_edges.bin"), rect_ccw_edges(0, 0, 250, 1000, 0), 1, 0, 0, 4000, 4000)
                rc_mv, _ = run_eng(["DF.1a_MV WIDTH COMP_MV - 300 0"], mv_d)
                check("ENG-5: DF.1a_MV 5V COMP (250<300nm)", rc_mv == 2, f"(rc={rc_mv})")

    print("=" * 78)
    print(f"  RESULT: {passed}/{passed + failed} ADVERSARIAL TESTS PASSED ({backend.upper()})!")
    print("=" * 78)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
