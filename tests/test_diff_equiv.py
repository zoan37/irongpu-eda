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


def rect_cw_hole_edges(x0, y0, x1, y1, poly_id, flags=1):
    return [
        (x0, y0, x0, y1, poly_id, 1, flags),  # left of hole  (+Y, material LEFT = outside hole)
        (x0, y1, x1, y1, poly_id, 0, flags),  # top of hole   (+X, material UP   = outside hole)
        (x1, y1, x1, y0, poly_id, 3, flags),  # right of hole (-Y, material RIGHT= outside hole)
        (x1, y0, x0, y0, poly_id, 2, flags),  # bot of hole   (-X, material DOWN = outside hole)
    ]


def poly_edges(pts, poly_id, flags=0):
    out = []
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        if x0 == x1 and y0 == y1:
            continue
        if y0 == y1:
            d = 0 if x1 > x0 else 2
        elif x0 == x1:
            d = 1 if y1 > y0 else 3
        else:
            d = 4
        out.append((x0, y0, x1, y1, poly_id, d, flags))
    return out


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

        # DRC-5: Merged-square 70.7nm corner neck & 45-deg V-notch 100nm neck (Claude+Codex Round 2!)
        d5a = os.path.join(tmp, "drc_neck"); os.makedirs(d5a)
        # Merged [0,0,500,500] U [450,450,950,950] CCW hull -> 70.7nm diagonal corner neck!
        neck_pts = [(0,0),(500,0),(500,450),(950,450),(950,950),(450,950),(450,500),(0,500)]
        neck_e = []
        for idx_p in range(len(neck_pts)):
            x0,y0 = neck_pts[idx_p]; x1,y1 = neck_pts[(idx_p+1)%len(neck_pts)]
            dd = (0 if x1>x0 else 2) if y0==y1 else ((1 if y1>y0 else 3) if x0==x1 else 4)
            neck_e.append((x0,y0,x1,y1,0,dd,0))
        write_edges_bin(os.path.join(d5a, "Metal1_edges.bin"), neck_e, 1, 0, 0, 2000, 2000)
        rc_n1, _ = run_tool(backend, args.build_dir, args.gpu, "drc", [d5a])
        d5b = os.path.join(tmp, "drc_vnotch"); os.makedirs(d5b)
        v_pts = [(0,0),(2000,0),(2000,1000),(1900,1000),(1000,100),(100,1000),(0,1000)]
        v_e = []
        for idx_p in range(len(v_pts)):
            x0,y0 = v_pts[idx_p]; x1,y1 = v_pts[(idx_p+1)%len(v_pts)]
            dd = (0 if x1>x0 else 2) if y0==y1 else ((1 if y1>y0 else 3) if x0==x1 else 4)
            v_e.append((x0,y0,x1,y1,0,dd,0))
        write_edges_bin(os.path.join(d5b, "Metal1_edges.bin"), v_e, 1, 0, 0, 3000, 2000)
        rc_n2, _ = run_tool(backend, args.build_dir, args.gpu, "drc", [d5b])
        check("DRC-5: 70.7nm neck & 45-deg V-notch", rc_n1 == 2 and rc_n2 == 2, f"(neck={rc_n1}, vnotch={rc_n2})")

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

        # ENC-5: Codex 45-deg clipped metal (x+y <= 1460) with Via1 [500,760]^2 protruding corner!
        e_clip_v = os.path.join(tmp, "enc_cv5"); e_clip_m = os.path.join(tmp, "enc_cm5")
        os.makedirs(e_clip_v); os.makedirs(e_clip_m)
        clip_pts = [(0,0),(1460,0),(0,1460)]
        clip_e = []
        for idx_p in range(3):
            x0,y0 = clip_pts[idx_p]; x1,y1 = clip_pts[(idx_p+1)%3]
            dd = (0 if x1>x0 else 2) if y0==y1 else ((1 if y1>y0 else 3) if x0==x1 else 4)
            clip_e.append((x0,y0,x1,y1,0,dd,0))
        write_vias_bin(os.path.join(e_clip_v, "Via1_vias.bin"), [(500, 500, 760, 760)], 0, 0, 2000, 2000)
        write_edges_bin(os.path.join(e_clip_m, "Metal1_edges.bin"), clip_e, 1, 0, 0, 2000, 2000)
        write_edges_bin(os.path.join(e_clip_m, "Metal2_edges.bin"), rect_ccw_edges(0, 0, 2000, 2000, 0), 1, 0, 0, 2000, 2000)
        rc_c5, _ = run_tool(backend, args.build_dir, args.gpu, "enclose", [e_clip_v, e_clip_m])
        check("ENC-5: 45-deg protruding via corner", rc_c5 == 2, f"(rc={rc_c5})")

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
            (34, 0, [(0, 0), (1000, 0), (300, 500), (0, 0)]),
        ]))
        rc, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_acute])
        check("GDS-3: Non-45-deg edge enforced", rc == 2, f"(rc={rc})")

        g_oct = os.path.join(tmp, "oct45.gds")
        open(g_oct, "wb").write(make_gds([
            (34, 0, [(200, 0), (800, 0), (1000, 200), (1000, 800),
                     (800, 1000), (200, 1000), (0, 800), (0, 200), (200, 0)]),
        ]))
        rc, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_oct])
        check("GDS-7: Legal 45-deg octagon passes", rc == 0, f"(rc={rc})")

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

        # GDS-8: Oversized 11um x 260nm Via1 (no blanket >10um exemption!) & undefined SREF!
        g_bigvia = os.path.join(tmp, "bigvia.gds")
        open(g_bigvia, "wb").write(make_gds([
            (35, 0, [(0, 0), (11000, 0), (11000, 260), (0, 260), (0, 0)]),
        ]))
        rc_bv, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_bigvia])
        g_undef = os.path.join(tmp, "undef_sref.gds")
        open(g_undef, "wb").write(make_gds([
            (34, 0, [(0, 0), (1000, 0), (1000, 1000), (0, 1000), (0, 0)]),
        ], sref_xy=(0, 0)))  # references undefined "subcell"!
        rc_un, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_undef])
        check("GDS-8: Oversized via & undef SREF", rc_bv == 2 and rc_un == 2, f"(bigvia={rc_bv}, undef={rc_un})")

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

        # LVS-4: Codex 1-WL counterexample: 6-MOSFET single ring vs TWO 3-MOSFET rings (identical 1-WL colors!)
        if True:
            # 6 identical FETs sharing gate net 0; D/S nets 1..6:
            #   Single 6-ring: FET i connects D->net(1+i), S->net(1+(i+1)%6)
            #   Two 3-rings:   FET 0..2 form ring on nets 1..3; FET 3..5 form ring on nets 4..6
            e_ring6 = []
            e_ring3x2 = []
            for idx in range(6):
                e_ring6.extend([(idx, 0, 1), (idx, 1 + idx, 2), (idx, 1 + ((idx + 1) % 6), 2)])
                base_r = 0 if idx < 3 else 3
                e_ring3x2.extend([(idx, 0, 1), (idx, 1 + idx, 2), (idx, 1 + base_r + ((idx - base_r + 1) % 3), 2)])
            g_r6 = build_bipartite_graph([7] * 6, e_ring6)
            g_r3 = build_bipartite_graph([7] * 6, e_ring3x2)
            # Make all non-gate nets share identical initial color so 1-WL cannot distinguish them!
            for g in (g_r6, g_r3):
                for ni in range(1, g[1]):
                    g[2][g[0] + ni] = 0x9001
            l4 = os.path.join(tmp, "lvs_6ring_vs_3x2.bin")
            write_lvs_bin(l4, g_r6, g_r3)
            rc_r, _ = run_tool(backend, args.build_dir, args.gpu, "lvs", [l4])
            check("LVS-4: 6-ring vs 2x3-ring (IR LVS!)", rc_r == 2, f"(rc={rc_r})")

            # LVS-5: 6-ring vs 2x3-ring + 16 twin pairs (parallel fingers!) MUST STILL FAIL (rc=2),
            # AND huge 300-ring vs 2x150-ring MUST NEVER exit 0 (must return rc=2 or rc=3 INCONCLUSIVE!)
            e_tw6 = list(e_ring6); e_tw3 = list(e_ring3x2)
            for t in range(16):
                d_a = 6 + 2 * t; d_b = d_a + 1
                n_s = 7 + t
                for lst in (e_tw6, e_tw3):
                    lst.extend([(d_a, 0, 1), (d_a, n_s, 2), (d_a, n_s, 2),
                                (d_b, 0, 1), (d_b, n_s, 2), (d_b, n_s, 2)])
            gt6 = build_bipartite_graph([7]*6 + [8]*32, e_tw6)
            gt3 = build_bipartite_graph([7]*6 + [8]*32, e_tw3)
            for g in (gt6, gt3):
                for ni in range(1, g[1]): g[2][g[0] + ni] = 0x9001
            l5a = os.path.join(tmp, "lvs_twins_ring.bin")
            write_lvs_bin(l5a, gt6, gt3)
            rc_t5a, _ = run_tool(backend, args.build_dir, args.gpu, "lvs", [l5a])

            # Huge 160-ring vs 2x80-ring (exhausts budget if needed -> MUST return rc=2 or rc=3, NEVER 0!)
            N_BIG = 160
            eb1, eb2 = [], []
            for idx in range(N_BIG):
                eb1.extend([(idx, 0, 1), (idx, 1 + idx, 2), (idx, 1 + ((idx + 1) % N_BIG), 2)])
                br = 0 if idx < N_BIG // 2 else N_BIG // 2
                eb2.extend([(idx, 0, 1), (idx, 1 + idx, 2), (idx, 1 + br + ((idx - br + 1) % (N_BIG // 2)), 2)])
            gb1 = build_bipartite_graph([7]*N_BIG, eb1)
            gb2 = build_bipartite_graph([7]*N_BIG, eb2)
            for g in (gb1, gb2):
                for ni in range(1, g[1]): g[2][g[0] + ni] = 0x9001
            l5b = os.path.join(tmp, "lvs_big_ring.bin")
            write_lvs_bin(l5b, gb1, gb2)
            rc_t5b, _ = run_tool(backend, args.build_dir, args.gpu, "lvs", [l5b])
            check("LVS-5: Twins+ring & no fake-pass IR", rc_t5a == 2 and rc_t5b in (2, 3), f"(twins={rc_t5a}, big={rc_t5b})")

        # LVS-EXT: Direct end-to-end CLI test of extract_lvs_mosfet.py (ALL 8 Round 1+2 Codex/Claude mutations!)
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ext_script = os.path.join(repo_root, "extractors", "extract_lvs_mosfet.py")
        assert os.path.isfile(ext_script), f"Missing required extractor: {ext_script}"
        if True:
            pdk_dir = os.path.join(tmp, "pdk_mock")
            sc_dir = os.path.join(pdk_dir, "libs.ref", "gf180mcu_fd_sc_mcu7t5v0", "spice")
            os.makedirs(sc_dir)
            open(os.path.join(sc_dir, "gf180mcu_fd_sc_mcu7t5v0.spice"), "w").write(
                ".subckt inv_1 A ZN VDD VNW VPW VSS\n"
                "M0 ZN A VSS VPW nfet_03v3 L=0.28u W=0.71u\n"
                "M1 ZN A VDD VNW pfet_03v3 L=0.28u W=1.42u\n"
                ".ends\n"
            )
            def run_ext_lvs(lay_txt, tag):
                fdir = os.path.join(tmp, f"final_{tag}")
                os.makedirs(os.path.join(fdir, "nl"))
                os.makedirs(os.path.join(fdir, "spice"))
                open(os.path.join(fdir, "nl", "chip_top.nl.v"), "w").write(
                    "module chip_top (IN, OUT, VDD, VSS);\n"
                    "  inv_1 u0 (.A(IN), .ZN(OUT), .VDD(VDD), .VNW(VDD), .VPW(VSS), .VSS(VSS));\n"
                    "endmodule\n"
                )
                open(os.path.join(fdir, "spice", "chip_top.spice"), "w").write(lay_txt)
                bp = os.path.join(tmp, f"lvs_{tag}.bin")
                pe = subprocess.run([sys.executable, ext_script, fdir, pdk_dir, bp],
                                    capture_output=True, text=True, timeout=30)
                if pe.returncode != 0:
                    return -1
                rc_l, _ = run_tool(backend, args.build_dir, args.gpu, "lvs", [bp])
                return rc_l

            # 0) Clean layout (uses layout's own .subckt body matching PDK) -> PASS (0)
            rc_clean = run_ext_lvs(
                ".subckt inv_1 A ZN VDD VNW VPW VSS\n"
                "M0 ZN A VSS VPW nfet_03v3 L=0.28u W=0.71u\n"
                "M1 ZN A VDD VNW pfet_03v3 L=0.28u W=1.42u\n"
                ".ends\n"
                ".subckt chip_top IN OUT VDD VSS\n"
                "X0 IN OUT VDD VDD VSS VSS inv_1\n"
                ".ends\n", "clean"
            )
            # 1) Layout W altered 0.71u -> 1.42u inside layout .subckt -> FAIL (2)
            rc_w = run_ext_lvs(
                ".subckt inv_1 A ZN VDD VNW VPW VSS\n"
                "M0 ZN A VSS VPW nfet_03v3 L=0.28u W=1.42u\n"
                "M1 ZN A VDD VNW pfet_03v3 L=0.28u W=1.42u\n"
                ".ends\n"
                ".subckt chip_top IN OUT VDD VSS\n"
                "X0 IN OUT VDD VDD VSS VSS inv_1\n"
                ".ends\n", "wmut"
            )
            # 2) Extra top-level M2 transistor in layout -> FAIL (2)
            rc_m2 = run_ext_lvs(
                ".subckt inv_1 A ZN VDD VNW VPW VSS\n"
                "M0 ZN A VSS VPW nfet_03v3 L=0.28u W=0.71u\n"
                "M1 ZN A VDD VNW pfet_03v3 L=0.28u W=1.42u\n"
                ".ends\n"
                ".subckt chip_top IN OUT VDD VSS\n"
                "X0 IN OUT VDD VDD VSS VSS inv_1\n"
                "M2 OUT IN VSS VSS nfet_03v3 L=0.28u W=0.71u\n"
                ".ends\n", "extram2"
            )
            # 3) Unknown cell in layout -> extractor MUST fail closed (-1)
            rc_unk = run_ext_lvs(
                ".subckt chip_top IN OUT VDD VSS\n"
                "X0 IN OUT VDD VSS mystery_cell\n"
                ".ends\n", "unk"
            )
            # 4) Bulk swapped VPW->VDD -> FAIL (2)
            rc_bulk = run_ext_lvs(
                ".subckt inv_1 A ZN VDD VNW VPW VSS\n"
                "M0 ZN A VSS VNW nfet_03v3 L=0.28u W=0.71u\n"
                "M1 ZN A VDD VNW pfet_03v3 L=0.28u W=1.42u\n"
                ".ends\n"
                ".subckt chip_top IN OUT VDD VSS\n"
                "X0 IN OUT VDD VDD VSS VSS inv_1\n"
                ".ends\n", "bulk"
            )
            # 5) Source tied to VDD instead of VSS -> FAIL (2)
            rc_rail = run_ext_lvs(
                ".subckt inv_1 A ZN VDD VNW VPW VSS\n"
                "M0 ZN A VDD VPW nfet_03v3 L=0.28u W=0.71u\n"
                "M1 ZN A VDD VNW pfet_03v3 L=0.28u W=1.42u\n"
                ".ends\n"
                ".subckt chip_top IN OUT VDD VSS\n"
                "X0 IN OUT VDD VDD VSS VSS inv_1\n"
                ".ends\n", "rail"
            )
            # 6) External top-level ports IN<->OUT swapped -> FAIL (2)
            rc_port = run_ext_lvs(
                ".subckt inv_1 A ZN VDD VNW VPW VSS\n"
                "M0 ZN A VSS VPW nfet_03v3 L=0.28u W=0.71u\n"
                "M1 ZN A VDD VNW pfet_03v3 L=0.28u W=1.42u\n"
                ".ends\n"
                ".subckt chip_top IN OUT VDD VSS\n"
                "X0 OUT IN VDD VDD VSS VSS inv_1\n"
                ".ends\n", "portswap"
            )
            # 7) Empty layout .subckt body (MUST NOT silently fall back to PDK!) -> FAIL (rc=1 empty or rc=2)
            rc_empty = run_ext_lvs(
                ".subckt inv_1 A ZN VDD VNW VPW VSS\n"
                ".ends\n"
                ".subckt chip_top IN OUT VDD VSS\n"
                "X0 IN OUT VDD VDD VSS VSS inv_1\n"
                ".ends\n", "emptybody"
            )
            # 8) Multiplier m=2 on NMOS -> FAIL (2)
            rc_mult = run_ext_lvs(
                ".subckt inv_1 A ZN VDD VNW VPW VSS\n"
                "M0 ZN A VSS VPW nfet_03v3 L=0.28u W=0.71u m=2\n"
                "M1 ZN A VDD VNW pfet_03v3 L=0.28u W=1.42u\n"
                ".ends\n"
                ".subckt chip_top IN OUT VDD VSS\n"
                "X0 IN OUT VDD VDD VSS VSS inv_1\n"
                ".ends\n", "mult"
            )
            check("LVS-EXT: 8 SPICE extractor mutations",
                  rc_clean == 0 and rc_w == 2 and rc_m2 == 2 and rc_unk == -1 and rc_bulk == 2 and
                  rc_rail == 2 and rc_port == 2 and rc_empty in (1, 2) and rc_mult == 2,
                  f"(ok={rc_clean}, W={rc_w}, M2={rc_m2}, unk={rc_unk}, bulk={rc_bulk}, rail={rc_rail}, port={rc_port}, emp={rc_empty}, m2={rc_mult})")

            # LVS-EXT-R3: Round 3 Codex/Claude/Antigravity extractor regressions:
            #   (a) Deleted layout .subckt -> MUST fail closed (-1, NO PDK fallback!)
            #   (b) Compact Verilog instance `inv_1 u0(.A(IN),.ZN(OUT),...);` -> PASS (0)
            #   (c) `m = 2` (with spaces) and `X0 ... inv_1 m=2` -> FAIL (2)
            #   (d) IO pad cells preserved (`gf180mcu_fd_io__in_c`): clean -> PASS (0), swapped .Y -> FAIL (2)
            #   (e) Verilog multi-bit bus ports `input [1:0] IN;` -> clean PASS (0), swapped IN[0]<->IN[1] FAIL (2)
            def run_ext_custom(ver_txt, lay_txt, tag):
                fdir = os.path.join(tmp, f"final_{tag}")
                os.makedirs(os.path.join(fdir, "nl"))
                os.makedirs(os.path.join(fdir, "spice"))
                open(os.path.join(fdir, "nl", "chip_top.nl.v"), "w").write(ver_txt)
                open(os.path.join(fdir, "spice", "chip_top.spice"), "w").write(lay_txt)
                bp = os.path.join(tmp, f"lvs_{tag}.bin")
                pe = subprocess.run([sys.executable, ext_script, fdir, pdk_dir, bp],
                                    capture_output=True, text=True, timeout=30)
                if pe.returncode != 0:
                    return -1
                rc_l, _ = run_tool(backend, args.build_dir, args.gpu, "lvs", [bp])
                return rc_l

            inv_sub = (".subckt inv_1 A ZN VDD VNW VPW VSS\n"
                       "M0 ZN A VSS VPW nfet_03v3 L=0.28u W=0.71u\n"
                       "M1 ZN A VDD VNW pfet_03v3 L=0.28u W=1.42u\n"
                       ".ends\n")
            rc_nofb = run_ext_lvs(".subckt chip_top IN OUT VDD VSS\nX0 IN OUT VDD VDD VSS VSS inv_1\n.ends\n", "nofb")
            rc_cmp = run_ext_custom(
                "module chip_top (IN, OUT, VDD, VSS);\n  inv_1 u0(.A(IN),.ZN(OUT),.VDD(VDD),.VNW(VDD),.VPW(VSS),.VSS(VSS));\nendmodule\n",
                inv_sub + ".subckt chip_top IN OUT VDD VSS\nX0 IN OUT VDD VDD VSS VSS inv_1\n.ends\n", "compact"
            )
            rc_msp = run_ext_lvs(
                ".subckt inv_1 A ZN VDD VNW VPW VSS\nM0 ZN A VSS VPW nfet_03v3 L=0.28u W=0.71u m = 2\n"
                "M1 ZN A VDD VNW pfet_03v3 L=0.28u W=1.42u\n.ends\n"
                ".subckt chip_top IN OUT VDD VSS\nX0 IN OUT VDD VDD VSS VSS inv_1\n.ends\n", "mspaced"
            )
            rc_xm2 = run_ext_lvs(
                inv_sub + ".subckt chip_top IN OUT VDD VSS\nX0 IN OUT VDD VDD VSS VSS inv_1 m=2\n.ends\n", "xmult"
            )
            io_sub = ".subckt gf180mcu_fd_io__in_c PAD Y VDD VSS\n.ends\n"
            io_ver = (
                "module chip_top (P0, P1, O0, O1, VDD, VSS);\n"
                "  gf180mcu_fd_io__in_c p0 (.PAD(P0), .Y(n0), .VDD(VDD), .VSS(VSS));\n"
                "  gf180mcu_fd_io__in_c p1 (.PAD(P1), .Y(n1), .VDD(VDD), .VSS(VSS));\n"
                "  inv_1 u0 (.A(n0), .ZN(O0), .VDD(VDD), .VNW(VDD), .VPW(VSS), .VSS(VSS));\n"
                "  inv_1 u1 (.A(n1), .ZN(O1), .VDD(VDD), .VNW(VDD), .VPW(VSS), .VSS(VSS));\n"
                "endmodule\n"
            )
            rc_io_ok = run_ext_custom(
                io_ver,
                inv_sub + io_sub + ".subckt chip_top P0 P1 O0 O1 VDD VSS\n"
                "Xp0 P0 n0 VDD VSS gf180mcu_fd_io__in_c\nXp1 P1 n1 VDD VSS gf180mcu_fd_io__in_c\n"
                "Xu0 n0 O0 VDD VDD VSS VSS inv_1\nXu1 n1 O1 VDD VDD VSS VSS inv_1\n.ends\n", "io_ok"
            )
            rc_io_sw = run_ext_custom(
                io_ver,
                inv_sub + io_sub + ".subckt chip_top P0 P1 O0 O1 VDD VSS\n"
                "Xp0 P0 n1 VDD VSS gf180mcu_fd_io__in_c\nXp1 P1 n0 VDD VSS gf180mcu_fd_io__in_c\n"
                "Xu0 n0 O0 VDD VDD VSS VSS inv_1\nXu1 n1 O1 VDD VDD VSS VSS inv_1\n.ends\n", "io_swap"
            )
            bus_ver = (
                "module chip_top (IN, OUT, VDD, VSS);\n  input [1:0] IN; output [1:0] OUT;\n"
                "  inv_1 u0 (.A(IN[0]), .ZN(OUT[0]), .VDD(VDD), .VNW(VDD), .VPW(VSS), .VSS(VSS));\n"
                "  inv_1 u1 (.A(IN[1]), .ZN(OUT[1]), .VDD(VDD), .VNW(VDD), .VPW(VSS), .VSS(VSS));\n"
                "endmodule\n"
            )
            rc_bus_ok = run_ext_custom(
                bus_ver,
                inv_sub + ".subckt chip_top IN[0] IN[1] OUT[0] OUT[1] VDD VSS\n"
                "Xu0 IN[0] OUT[0] VDD VDD VSS VSS inv_1\nXu1 IN[1] OUT[1] VDD VDD VSS VSS inv_1\n.ends\n", "bus_ok"
            )
            rc_bus_sw = run_ext_custom(
                bus_ver,
                inv_sub + ".subckt chip_top IN[0] IN[1] OUT[0] OUT[1] VDD VSS\n"
                "Xu0 IN[1] OUT[0] VDD VDD VSS VSS inv_1\nXu1 IN[0] OUT[1] VDD VDD VSS VSS inv_1\n.ends\n", "bus_sw"
            )
            check("LVS-EXT-R3: NoFB/Compact/Mult/IO/Bus",
                  rc_nofb == -1 and rc_cmp == 0 and rc_msp == 2 and rc_xm2 == 2 and
                  rc_io_ok == 0 and rc_io_sw == 2 and rc_bus_ok == 0 and rc_bus_sw == 2,
                  f"(nofb={rc_nofb},cmp={rc_cmp},msp={rc_msp},xm2={rc_xm2},io={rc_io_ok}/{rc_io_sw},bus={rc_bus_ok}/{rc_bus_sw})")

            # DRC-R3 (All 3 vendors: HIP, CUDA, Metal!):
            #   (a) Bowtie corner-touching figure-8 polygon -> FAIL (2)
            #   (b) Legal 50x50 outer corner cut on 1000x1000 M1 -> PASS (0)
            #   (c) Legal 50x50 inner corner step on 500nm L-shape M1 -> PASS (0)
            r3_bw = os.path.join(tmp, "drc_r3_bowtie"); os.makedirs(r3_bw)
            bowtie_edges = [
                (0, 0, 1000, 0, 0, 0, 0), (1000, 0, 1000, 1000, 0, 1, 0),
                (1000, 1000, 2000, 1000, 0, 0, 0), (2000, 1000, 2000, 2000, 0, 1, 0),
                (2000, 2000, 1000, 2000, 0, 2, 0), (1000, 2000, 1000, 1000, 0, 3, 0),
                (1000, 1000, 0, 1000, 0, 2, 0), (0, 1000, 0, 0, 0, 3, 0),
            ]
            write_edges_bin(os.path.join(r3_bw, "Metal1_edges.bin"), bowtie_edges, 1, 0, 0, 3000, 3000)
            rc_bw, _ = run_tool(backend, args.build_dir, args.gpu, "drc", [r3_bw])

            r3_oc = os.path.join(tmp, "drc_r3_outercut"); os.makedirs(r3_oc)
            oc_pts = [(0, 0), (1000, 0), (1000, 950), (950, 950), (950, 1000), (0, 1000)]
            oc_edges = poly_edges(oc_pts, 0)
            write_edges_bin(os.path.join(r3_oc, "Metal1_edges.bin"), oc_edges, 1, 0, 0, 2000, 2000)
            rc_oc, _ = run_tool(backend, args.build_dir, args.gpu, "drc", [r3_oc])

            r3_is = os.path.join(tmp, "drc_r3_innerstep"); os.makedirs(r3_is)
            is_pts = [(0, 0), (1000, 0), (1000, 500), (550, 500), (550, 550), (500, 550), (500, 1000), (0, 1000)]
            is_edges = poly_edges(is_pts, 0)
            write_edges_bin(os.path.join(r3_is, "Metal1_edges.bin"), is_edges, 1, 0, 0, 2000, 2000)
            rc_is, _ = run_tool(backend, args.build_dir, args.gpu, "drc", [r3_is])

            # ENC-R3: 45-deg V-notch ending 5nm above Via1 top side midpoint (Metal2 min_enc=10nm -> MUST FAIL!)
            r3_vn = os.path.join(tmp, "enc_r3_vnotch"); os.makedirs(r3_vn)
            # Via1 at [500, 500, 760, 760]; Metal2 [400, 400, 860, 900] with 45-deg V-notch tip at (630, 765) -> 5nm above y=760!
            vn_pts = [(400, 400), (860, 400), (860, 900), (765, 900), (630, 765), (495, 900), (400, 900)]
            write_edges_bin(os.path.join(r3_vn, "Metal2_edges.bin"), poly_edges(vn_pts, 0), 1, 0, 0, 2000, 2000)
            write_vias_bin(os.path.join(r3_vn, "Via1_vias.bin"), [(500, 500, 760, 760)], 0, 0, 2000, 2000)
            rc_vn, _ = run_tool(backend, args.build_dir, args.gpu, "enclose", [r3_vn, r3_vn])

            # GDS-R3: Spatial GUARD_RING_MK (unrelated 200x200 Via1 outside GUARD_RING_MK -> MUST FAIL!)
            #         AND odd-DBU PATH width (231nm -> half-width 115.5nm off 5nm grid -> MUST FAIL!)
            g_gr = os.path.join(tmp, "gds_r3_gr.gds")
            open(g_gr, "wb").write(make_gds([
                (167, 5, [(0, 0), (5000, 0), (5000, 5000), (0, 5000), (0, 0)]),
                (35, 0, [(20000, 20000), (20200, 20000), (20200, 20200), (20000, 20200), (20000, 20000)]),
            ]))
            rc_gr, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_gr])
            g_pw = os.path.join(tmp, "gds_r3_oddpath.gds")
            pw_bytes = bytearray()
            pw_bytes += gds_rec(0x00, 0x02, struct.pack(">H", 600))
            pw_bytes += gds_rec(0x01, 0x02, b"\x00" * 24)
            pw_bytes += gds_rec(0x02, 0x06, b"TESTLIB")
            pw_bytes += gds_rec(0x03, 0x05, gds_real8(1e-3) + gds_real8(1e-9))
            pw_bytes += gds_rec(0x05, 0x02, b"\x00" * 24)
            pw_bytes += gds_rec(0x06, 0x06, b"chip_top")
            pw_bytes += gds_rec(0x09, 0x00)
            pw_bytes += gds_rec(0x0D, 0x02, struct.pack(">h", 34))
            pw_bytes += gds_rec(0x0E, 0x02, struct.pack(">h", 0))
            pw_bytes += gds_rec(0x0F, 0x03, struct.pack(">i", 231))
            pw_bytes += gds_rec(0x10, 0x03, struct.pack(">iiii", 0, 1000, 5000, 1000))
            pw_bytes += gds_rec(0x11, 0x00)
            pw_bytes += gds_rec(0x07, 0x00) + gds_rec(0x04, 0x00)
            open(g_pw, "wb").write(bytes(pw_bytes))
            rc_pw, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_pw])
            check("R3-CORE: Bowtie/Cuts/VNotch/GR/OddPath",
                  rc_bw == 2 and rc_oc == 0 and rc_is == 0 and rc_vn == 2 and rc_gr == 2 and rc_pw == 2,
                  f"(bw={rc_bw},oc={rc_oc},is={rc_is},vn={rc_vn},gr={rc_gr},pw={rc_pw})")

            # R4-CORE (All 3 vendors: HIP, CUDA, Metal!):
            #   (a) 45-deg parallel narrow rect (0,1000)->(1000,0)->(1100,100)->(100,1100) (141.4nm < 230nm) -> FAIL (2)
            #   (b) Positional Verilog instance -> fail closed (-1)
            #   (c) `assign Z = Y;` port alias vs disconnected Z in layout -> FAIL (2)
            #   (d) ANSI multi-port bus header `input [1:0] IN, output [1:0] OUT, output Y` -> PASS (0)
            #   (e) L-shaped GUARD_RING_MK PATH with unrelated 200x200 Via1 in inner corner -> FAIL (2)
            r4_45 = os.path.join(tmp, "drc_r4_45rect"); os.makedirs(r4_45)
            pts45 = [(0, 1000), (1000, 0), (1100, 100), (100, 1100)]
            write_edges_bin(os.path.join(r4_45, "Metal1_edges.bin"), poly_edges(pts45, 0), 1, -500, -500, 2000, 2000)
            rc_45, _ = run_tool(backend, args.build_dir, args.gpu, "drc", [r4_45])

            rc_pos = run_ext_custom(
                "module chip_top (IN, OUT, VDD, VSS);\n  inv_1 u0(IN, OUT, VDD, VDD, VSS, VSS);\nendmodule\n",
                inv_sub + ".subckt chip_top IN OUT VDD VSS\nX0 IN OUT VDD VDD VSS VSS inv_1\n.ends\n", "pos_v"
            )
            rc_asgn = run_ext_custom(
                "module chip_top (IN, Y, Z, VDD, VSS);\n  assign Z = Y;\n"
                "  inv_1 u0 (.A(IN), .ZN(Y), .VDD(VDD), .VNW(VDD), .VPW(VSS), .VSS(VSS));\nendmodule\n",
                inv_sub + ".subckt chip_top IN Y Z VDD VSS\nX0 IN Y VDD VDD VSS VSS inv_1\n.ends\n", "asgn_port"
            )
            rc_basgn = run_ext_custom(
                "module chip_top (IN, Y, Z, VDD, VSS);\n  input [1:0] IN; output [1:0] Y; output [1:0] Z;\n  assign Z = Y;\n"
                "  inv_1 u0 (.A(IN[0]), .ZN(Y[0]), .VDD(VDD), .VNW(VDD), .VPW(VSS), .VSS(VSS));\n"
                "  inv_1 u1 (.A(IN[1]), .ZN(Y[1]), .VDD(VDD), .VNW(VDD), .VPW(VSS), .VSS(VSS));\nendmodule\n",
                inv_sub + ".subckt chip_top IN[0] IN[1] Y[0] Y[1] Z[0] Z[1] VDD VSS\n"
                "Xu0 IN[0] Y[0] VDD VDD VSS VSS inv_1\nXu1 IN[1] Y[1] VDD VDD VSS VSS inv_1\n.ends\n", "bus_asgn"
            )
            rc_epos = run_ext_custom(
                "module chip_top (IN, OUT, VDD, VSS);\n  inv_1 u0 (\\a.b , OUT, VDD, VDD, VSS, VSS);\nendmodule\n",
                inv_sub + ".subckt chip_top IN OUT VDD VSS\nX0 IN OUT VDD VDD VSS VSS inv_1\n.ends\n", "epos_v"
            )
            rc_ansi = run_ext_custom(
                "module chip_top (input [1:0] IN, output [1:0] OUT, output Y, input VDD, input VSS);\n"
                "  inv_1 u0 (.A(IN[0]), .ZN(OUT[0]), .VDD(VDD), .VNW(VDD), .VPW(VSS), .VSS(VSS));\n"
                "  inv_1 u1 (.A(IN[1]), .ZN(OUT[1]), .VDD(VDD), .VNW(VDD), .VPW(VSS), .VSS(VSS));\n"
                "  inv_1 u2 (.A(IN[0]), .ZN(Y), .VDD(VDD), .VNW(VDD), .VPW(VSS), .VSS(VSS));\nendmodule\n",
                inv_sub + ".subckt chip_top IN[0] IN[1] OUT[0] OUT[1] Y VDD VSS\n"
                "Xu0 IN[0] OUT[0] VDD VDD VSS VSS inv_1\nXu1 IN[1] OUT[1] VDD VDD VSS VSS inv_1\n"
                "Xu2 IN[0] Y VDD VDD VSS VSS inv_1\n.ends\n", "ansi_bus"
            )
            g_lgr = os.path.join(tmp, "gds_r4_lpath.gds")
            lp = bytearray()
            lp += gds_rec(0x00, 0x02, struct.pack(">H", 600)) + gds_rec(0x01, 0x02, b"\x00" * 24)
            lp += gds_rec(0x02, 0x06, b"TESTLIB") + gds_rec(0x03, 0x05, gds_real8(1e-3) + gds_real8(1e-9))
            lp += gds_rec(0x05, 0x02, b"\x00" * 24) + gds_rec(0x06, 0x06, b"chip_top")
            # L-shaped GUARD_RING_MK PATH along x=0 and y=0 (width 2000), bad 200x200 Via1 at (10000, 10000)!
            lp += gds_rec(0x09, 0x00) + gds_rec(0x0D, 0x02, struct.pack(">h", 167)) + gds_rec(0x0E, 0x02, struct.pack(">h", 5))
            lp += gds_rec(0x0F, 0x03, struct.pack(">i", 2000))
            lp += gds_rec(0x10, 0x03, struct.pack(">iiiiii", 0, 20000, 0, 0, 20000, 0)) + gds_rec(0x11, 0x00)
            lp += gds_rec(0x08, 0x00) + gds_rec(0x0D, 0x02, struct.pack(">h", 35)) + gds_rec(0x0E, 0x02, struct.pack(">h", 0))
            lp += gds_rec(0x10, 0x03, b"".join(struct.pack(">ii", x, y) for x, y in [(10000,10000),(10200,10000),(10200,10200),(10000,10200),(10000,10000)]))
            lp += gds_rec(0x11, 0x00) + gds_rec(0x07, 0x00) + gds_rec(0x04, 0x00)
            open(g_lgr, "wb").write(bytes(lp))
            rc_lgr, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_lgr])
            check("R4-CORE: 45Rect/PosV/Asgn/ANSI/LPathGR",
                  rc_45 == 2 and rc_pos == -1 and rc_epos == -1 and rc_asgn == 2 and rc_basgn == 2 and rc_ansi == 0 and rc_lgr == 2,
                  f"(r45={rc_45},pos={rc_pos}/{rc_epos},asgn={rc_asgn}/{rc_basgn},ansi={rc_ansi},lgr={rc_lgr})")

        # ---- [31] wafer.space Structural Audit (CheckTopLevel/CheckSize/Forbidden/Required) ----
        ws_ok = os.path.join(tmp, "ws_ok.gds")
        open(ws_ok, "wb").write(make_gds([
            (167, 5, [(0, 0), (3932000, 0), (3932000, 2531000), (0, 2531000), (0, 0)]),
            (34, 0, [(10000, 10000), (11000, 10000), (11000, 11000), (10000, 11000), (10000, 10000)]),
        ]))
        ws_bad_via5 = os.path.join(tmp, "ws_via5.gds")
        open(ws_bad_via5, "wb").write(make_gds([
            (167, 5, [(0, 0), (3932000, 0), (3932000, 2531000), (0, 2531000), (0, 0)]),
            (82, 0, [(10000, 10000), (11000, 10000), (11000, 11000), (10000, 11000), (10000, 10000)]),
        ]))
        ws_no_ring = os.path.join(tmp, "ws_noring.gds")
        open(ws_no_ring, "wb").write(make_gds([
            (34, 0, [(0, 0), (3932000, 0), (3932000, 2531000), (0, 2531000), (0, 0)]),
        ]))
        def run_ws_gds(gp):
            if backend == "metal":
                cmd = [os.path.join(args.build_dir, "irongpu_metal"), "gds", gp, "--top", "chip_top", "--slot", "1x0p5"]
            else:
                cmd = [os.path.join(args.build_dir, "irongpu_gds_audit"), gp, str(args.gpu), "--top", "chip_top", "--slot", "1x0p5"]
            return subprocess.run(cmd, capture_output=True, text=True, timeout=60).returncode
        rc_ws_ok, rc_ws_v5, rc_ws_nr = run_ws_gds(ws_ok), run_ws_gds(ws_bad_via5), run_ws_gds(ws_no_ring)
        check("WS-1: Top/Slot/Via5/GuardRing",
              rc_ws_ok == 0 and rc_ws_v5 == 2 and rc_ws_nr == 2,
              f"(ok={rc_ws_ok}, via5={rc_ws_v5}, noring={rc_ws_nr})")

        # ---- [23-35] Density v2, Foundry-Agnostic DRC Engine, & 3D Antenna (HIP/CUDA) ----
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

            # ---- [26-34] Foundry-Agnostic irongpu_drc_engine (REQUIRED — fail closed if missing!) ----
            eng_bin = os.path.join(args.build_dir, "irongpu_drc_engine")
            assert os.path.isfile(eng_bin), f"Missing required binary: {eng_bin}"
            if True:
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

                # ENG-6: MIN_HOLE_AREA (DF.10), MAX_WIDTH (MSLOT), MAX_TAP_DIST (DF.13), DIFF_NET_SPACE (NW.2b)
                adv_d = os.path.join(tmp, "eng_adv"); os.makedirs(adv_d)
                # COMP outer 2000x2000 with tiny 300x300 hole = 90000 nm^2 < 260000 nm^2 -> DF.10 FAIL!
                write_edges_bin(os.path.join(adv_d, "COMP_edges.bin"),
                                rect_ccw_edges(0, 0, 2000, 2000, 0) + rect_cw_hole_edges(500, 500, 800, 800, 0, flags=1),
                                1, 0, 0, 4000, 4000)
                # Unslotted 35um x 35um metal plate (> 30um MAX_WIDTH!) -> FAIL!
                write_edges_bin(os.path.join(adv_d, "Metal1_edges.bin"),
                                rect_ccw_edges(0, 0, 35000, 35000, 0), 1, 0, 0, 40000, 40000)
                # Active polygon at (0,0) with tap 25um away (> 15um DF.13_MV!) -> FAIL!
                write_edges_bin(os.path.join(adv_d, "PCOMP_in_NW_MV_edges.bin"),
                                rect_ccw_edges(0, 0, 500, 500, 0), 1, 0, 0, 30000, 5000)
                write_edges_bin(os.path.join(adv_d, "NCOMP_in_NW_MV_edges.bin"),
                                rect_ccw_edges(25000, 0, 25500, 500, 0), 1, 0, 0, 30000, 5000)
                # Two Nwells with DIFFERENT net_ids (flags=2 vs flags=4) spaced 1000nm (< 1700nm NW.2b_MV!) -> FAIL!
                nw_a = [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(0, 0, 2000, 2000, 0)]
                nw_b = [(x0, y0, x1, y1, pid, d, 4) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(3000, 0, 5000, 2000, 1)]
                write_edges_bin(os.path.join(adv_d, "Nwell_MV_edges.bin"), nw_a + nw_b, 2, 0, 0, 8000, 4000)
                rc_h, _ = run_eng(["DF.10 MIN_HOLE_AREA COMP - 260000 0"], adv_d)
                rc_mw, _ = run_eng(["MSLOT1.0 MAX_WIDTH Metal1 - 30000 0"], adv_d)
                rc_tp, _ = run_eng(["DF.13_MV MAX_TAP_DIST PCOMP_in_NW_MV NCOMP_in_NW_MV 15000 0"], adv_d)
                rc_dn, _ = run_eng(["NW.2b_MV DIFF_NET_SPACE Nwell_MV - 1700 0"], adv_d)
                check("ENG-6: Hole/MaxW/TapDist/DiffNet", rc_h == 2 and rc_mw == 2 and rc_tp == 2 and rc_dn == 2,
                      f"(hole={rc_h}, maxw={rc_mw}, tap={rc_tp}, diffnet={rc_dn})")

                # ENG-7: EXACT_EOL_ENCLOSING (Codex 370nm wide line w/ 55nm overlap -> PASS; narrow 10nm side + 30nm EOL -> FAIL!)
                eol_p = os.path.join(tmp, "eng_eol_pass"); os.makedirs(eol_p)
                write_edges_bin(os.path.join(eol_p, "Metal1_edges.bin"), rect_ccw_edges(0, 0, 370, 370, 0), 1, 0, 0, 2000, 2000)
                write_vias_bin(os.path.join(eol_p, "Via1_vias.bin"), [(55, 55, 315, 315)], 0, 0, 2000, 2000)
                rc_ep, _ = run_eng(["V1.3 EXACT_EOL_ENCLOSING Metal1 Via1 0 60"], eol_p)
                eol_f = os.path.join(tmp, "eng_eol_fail"); os.makedirs(eol_f)
                write_edges_bin(os.path.join(eol_f, "Metal1_edges.bin"), rect_ccw_edges(0, 0, 280, 320, 0), 1, 0, 0, 2000, 2000)
                write_vias_bin(os.path.join(eol_f, "Via1_vias.bin"), [(10, 30, 270, 290)], 0, 0, 2000, 2000)
                rc_ef, _ = run_eng(["V1.3 EXACT_EOL_ENCLOSING Metal1 Via1 0 60"], eol_f)
                check("ENG-7: Conditional V1.3 EOL rule", rc_ep == 0 and rc_ef == 2, f"(wide55={rc_ep}, narrow30={rc_ef})")

                # ENG-8: Partial execution fails closed (missing layer -> rc=1, NEVER 0!)
                rc_part, _ = run_eng(["M1.1 WIDTH Metal1 - 230 0", "DF.1a_MV WIDTH COMP_MV - 300 0"], eol_p)
                check("ENG-8: Partial deck fails closed", rc_part == 1, f"(rc={rc_part})")

                # ENG-9: Round 2 P0/P1 geometry counterexamples:
                #   (a) Two 0.16um^2 holes in same COMP poly -> DF.10 FAIL (rc=2)
                #   (b) B strictly inside A FORBIDDEN_OVERLAP -> SB.8 FAIL (rc=2)
                #   (c) 15um square ENCLOSING -> NW.5 FAIL (rc=2)
                #   (d) 50um plate with 500nm hole WIDE_SPACE & MAX_WIDTH -> FAIL (rc=2)
                #   (e) Asymmetric 300x360 4x4 VIA_ARRAY -> FAIL (rc=2), two 2x4 @ 400nm gap -> PASS (rc=0)
                #   (f) 40um bar MAX_TAP_DIST with midpoint tap -> FAIL (rc=2)
                r2d = os.path.join(tmp, "eng_r2"); os.makedirs(r2d)
                two_holes = (rect_ccw_edges(0, 0, 5000, 5000, 0) +
                             rect_cw_hole_edges(500, 500, 900, 900, 0, flags=1) +
                             rect_cw_hole_edges(2000, 500, 2400, 900, 0, flags=1))
                write_edges_bin(os.path.join(r2d, "COMP_edges.bin"), two_holes, 1, 0, 0, 6000, 6000)
                write_edges_bin(os.path.join(r2d, "SAB_edges.bin"), rect_ccw_edges(0, 0, 2000, 2000, 0), 1, 0, 0, 4000, 4000)
                write_edges_bin(os.path.join(r2d, "Contact_edges.bin"), rect_ccw_edges(500, 500, 720, 720, 0), 1, 0, 0, 4000, 4000)
                write_edges_bin(os.path.join(r2d, "DNwell_edges.bin"), rect_ccw_edges(0, 0, 15200, 15200, 0), 1, 0, 0, 20000, 20000)
                write_edges_bin(os.path.join(r2d, "Nwell_in_DN_edges.bin"), rect_ccw_edges(100, 100, 15100, 15100, 0), 1, 0, 0, 20000, 20000)
                plate_hole = (rect_ccw_edges(0, 0, 50000, 50000, 0) +
                              rect_cw_hole_edges(2000, 2000, 2500, 2500, 0, flags=1) +
                              rect_ccw_edges(50250, 0, 51000, 50000, 1))
                write_edges_bin(os.path.join(r2d, "Metal1_edges.bin"), plate_hole, 2, 0, 0, 55000, 55000)
                write_edges_bin(os.path.join(r2d, "PCOMP_in_NW_MV_edges.bin"), rect_ccw_edges(0, 0, 40000, 500, 0), 1, 0, 0, 45000, 2000)
                write_edges_bin(os.path.join(r2d, "NCOMP_in_NW_MV_edges.bin"), rect_ccw_edges(19750, 0, 20250, 500, 0), 1, 0, 0, 45000, 2000)
                # Asymmetric 4x4 Via1 (300nm H, 360nm V) -> MUST FAIL!
                va_asym = [(ix * 560, iy * 620, ix * 560 + 260, iy * 620 + 260) for ix in range(4) for iy in range(4)]
                write_vias_bin(os.path.join(r2d, "Via1_vias.bin"), va_asym, 0, 0, 6000, 6000)
                # Two separate 2x4 arrays separated by legal 400nm gap -> MUST PASS!
                r2v2 = os.path.join(tmp, "eng_r2_v24"); os.makedirs(r2v2)
                va_2x4 = ([(ix * 560, iy * 560, ix * 560 + 260, iy * 560 + 260) for ix in range(2) for iy in range(4)] +
                          [(1220 + ix * 560, iy * 560, 1220 + ix * 560 + 260, iy * 560 + 260) for ix in range(2) for iy in range(4)])
                write_vias_bin(os.path.join(r2v2, "Via1_vias.bin"), va_2x4, 0, 0, 6000, 6000)

                rc_2h, _  = run_eng(["DF.10 MIN_HOLE_AREA COMP - 260000 0"], r2d)
                rc_ba, _  = run_eng(["SB.8 FORBIDDEN_OVERLAP SAB Contact 0 0"], r2d)
                rc_15, _  = run_eng(["NW.5 ENCLOSING DNwell Nwell_in_DN 500 500"], r2d)
                rc_phw, _ = run_eng(["M1.2b WIDE_SPACE Metal1 - 10000 300"], r2d)
                rc_phm, _ = run_eng(["MSLOT1.0 MAX_WIDTH Metal1 - 30000 0"], r2d)
                rc_bar, _ = run_eng(["DF.13_MV MAX_TAP_DIST PCOMP_in_NW_MV NCOMP_in_NW_MV 15000 0"], r2d)
                rc_asy, _ = run_eng(["V1.1_2 VIA_ARRAY Via1 - 260 260:360"], r2d)
                rc_24p, _ = run_eng(["V1.1_2 VIA_ARRAY Via1 - 260 260:360"], r2v2)
                check("ENG-9: 8 Round-2 geometry regressions",
                      rc_2h == 2 and rc_ba == 2 and rc_15 == 2 and rc_phw == 2 and rc_phm == 2 and
                      rc_bar == 2 and rc_asy == 2 and rc_24p == 0,
                      f"(2h={rc_2h},BinA={rc_ba},15u={rc_15},wH={rc_phw},mH={rc_phm},tap={rc_bar},asym={rc_asy},2x4={rc_24p})")

                # ENG-10: Round 3 3-engine geometry regressions:
                #   (a) SB.3 SAB crossed by COMP1 with unrelated COMP2 at 100nm -> MUST FAIL (2)!
                #   (b) PL.5a clean NMOS (Poly2_field abutting COMP at gate edge) -> MUST PASS (0)!
                #   (c) WIDE_SPACE multi-run (100um plate with hole + neighbor beside shorter 40um run) -> FAIL (2)!
                #   (d) VIA_ARRAY non-uniform [360,360,300] AND [360,260,360] -> FAIL (2)!
                #   (e) MAX_WIDTH 50x50um plate with double midline holes (23,2)&(2,23) -> FAIL (2)!
                #   (f) MAX_TAP_DIST cross-well isolation (well_id=1 vs well_id=2 tap 5um away) -> FAIL (2)!
                r3e = os.path.join(tmp, "eng_r3"); os.makedirs(r3e)
                write_edges_bin(os.path.join(r3e, "SAB_edges.bin"), rect_ccw_edges(0, 0, 10000, 1000, 0), 1, -1000, -1000, 12000, 4000)
                write_edges_bin(os.path.join(r3e, "COMP_edges.bin"),
                                rect_ccw_edges(4500, -500, 5500, 1500, 0) + rect_ccw_edges(8000, 1100, 9000, 2000, 1),
                                2, -1000, -1000, 12000, 4000)
                write_edges_bin(os.path.join(r3e, "COMP_LV_edges.bin"), rect_ccw_edges(0, 0, 1000, 1000, 0), 1, -1000, -1000, 2000, 2000)
                write_edges_bin(os.path.join(r3e, "Poly2_LV_edges.bin"),
                                rect_ccw_edges(360, -220, 640, 1220, 0), 1, -1000, -1000, 2000, 2000)
                ws_mr = (rect_ccw_edges(0, 0, 100000, 30000, 0) +
                         rect_cw_hole_edges(40000, 5000, 52000, 17000, 0, flags=1) +
                         rect_ccw_edges(5000, -5250, 35000, -250, 1))
                write_edges_bin(os.path.join(r3e, "Metal1_edges.bin"), ws_mr, 2, -1000, -10000, 110000, 40000)
                mw_2h = (rect_ccw_edges(0, 0, 50000, 50000, 0) +
                         rect_cw_hole_edges(23000, 2000, 24000, 3000, 0, flags=1) +
                         rect_cw_hole_edges(2000, 23000, 3000, 24000, 0, flags=1))
                write_edges_bin(os.path.join(r3e, "Metal2_edges.bin"), mw_2h, 1, 0, 0, 55000, 55000)
                # Well ID=1 (flags=1<<1=2) for PCOMP, Well ID=2 (flags=2<<1=4) for tap 5um away -> MUST FAIL!
                p_w1 = [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(0, 0, 1000, 1000, 0)]
                t_w2 = [(x0, y0, x1, y1, pid, d, 4) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(6000, 0, 7000, 1000, 0)]
                write_edges_bin(os.path.join(r3e, "PCOMP_in_NW_LV_edges.bin"), p_w1, 1, 0, 0, 10000, 4000)
                write_edges_bin(os.path.join(r3e, "NCOMP_in_NW_LV_edges.bin"), t_w2, 1, 0, 0, 10000, 4000)
                # Non-uniform 4x4 Via1 arrays: [360,360,300] and [360,260,360]
                xs_a = [0, 620, 1240, 1800]
                va_300 = [(x, y, x + 260, y + 260) for x in xs_a for y in xs_a]
                write_vias_bin(os.path.join(r3e, "Via1_vias.bin"), va_300, 0, 0, 4000, 4000)
                xs_b = [0, 620, 1140, 1760]
                va_mid = [(x, iy * 620, x + 260, iy * 620 + 260) for x in xs_b for iy in range(4)]
                write_vias_bin(os.path.join(r3e, "Via2_vias.bin"), va_mid, 0, 0, 4000, 4000)

                rc_sb3, _ = run_eng(["SB.3 SEPARATION SAB COMP 220 1"], r3e)
                rc_pl5, _ = run_eng(["PL.5a_LV SEPARATION Poly2_LV COMP_LV 100 1"], r3e)
                rc_wmr, _ = run_eng(["M1.2b WIDE_SPACE Metal1 - 10000 300"], r3e)
                rc_m2h, _ = run_eng(["MSLOT2.0 MAX_WIDTH Metal2 - 30000 0"], r3e)
                rc_xwl, _ = run_eng(["DF.13_LV MAX_TAP_DIST PCOMP_in_NW_LV NCOMP_in_NW_LV 20000 0"], r3e)
                rc_va1, _ = run_eng(["V1.1_2 VIA_ARRAY Via1 - 260 260:360"], r3e)
                rc_va2, _ = run_eng(["V2.1_2 VIA_ARRAY Via2 - 260 260:360"], r3e)
                check("ENG-10: 7 Round-3 geometry regressions",
                      rc_sb3 == 2 and rc_pl5 == 0 and rc_wmr == 2 and rc_m2h == 2 and
                      rc_xwl == 2 and rc_va1 == 2 and rc_va2 == 2,
                      f"(SB3={rc_sb3},PL5={rc_pl5},wMR={rc_wmr},m2H={rc_m2h},xW={rc_xwl},va1={rc_va1},va2={rc_va2})")

                # ENG-11: Round 4 3-engine corner-case regressions:
                #   (a) 0nm touching Nwell + NCOMP -> DF.16_LV FAIL (2)!
                #   (b) 31x31um plate MAX_WIDTH 30000 -> FAIL (2)!
                #   (c) 20x20um plate w/ hole at (10.1,5) + neighbor 250nm below left run -> M1.2b FAIL (2)!
                #   (d) Two 45-deg 14.14um wide M1 squares spaced 247.5nm -> M1.2b FAIL (2)!
                #   (e) 4x1um active bar w/ same-well taps 19um beyond each end (midpoint 21um > 20um) -> DF.13 FAIL (2)!
                r4e = os.path.join(tmp, "eng_r4"); os.makedirs(r4e)
                write_edges_bin(os.path.join(r4e, "Nwell_LV_edges.bin"), rect_ccw_edges(0, 0, 10000, 10000, 0), 1, 0, 0, 15000, 15000)
                write_edges_bin(os.path.join(r4e, "NCOMP_out_NW_LV_edges.bin"), rect_ccw_edges(10000, 3000, 12000, 5000, 0), 1, 0, 0, 15000, 15000)
                write_edges_bin(os.path.join(r4e, "Metal3_edges.bin"), rect_ccw_edges(0, 0, 31000, 31000, 0), 1, 0, 0, 35000, 35000)
                ws101 = (rect_ccw_edges(0, 0, 20000, 20000, 0) +
                         rect_cw_hole_edges(10100, 5000, 11100, 6000, 0, flags=1) +
                         rect_ccw_edges(1000, -1250, 9000, -250, 1))
                write_edges_bin(os.path.join(r4e, "Metal1_edges.bin"), ws101, 2, -2000, -2000, 25000, 25000)
                sq45_a = poly_edges([(10000, 0), (20000, 10000), (10000, 20000), (0, 10000)], 0)
                sq45_b = poly_edges([(20350, 10000), (30350, 20000), (20350, 30000), (10350, 20000)], 1)
                write_edges_bin(os.path.join(r4e, "Metal4_edges.bin"), sq45_a + sq45_b, 2, 0, 0, 35000, 35000)
                bar4 = [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(20000, 0, 24000, 1000, 0)]
                taps2 = ([(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(0, 0, 1000, 1000, 0)] +
                         [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(43000, 0, 44000, 1000, 1)])
                write_edges_bin(os.path.join(r4e, "PCOMP_in_NW_LV_edges.bin"), bar4, 1, 0, 0, 50000, 4000)
                write_edges_bin(os.path.join(r4e, "NCOMP_in_NW_LV_edges.bin"), taps2, 2, 0, 0, 50000, 4000)

                rc_t0, _   = run_eng(["DF.16_LV SEPARATION Nwell_LV NCOMP_out_NW_LV 430 1"], r4e)
                rc_31, _   = run_eng(["MSLOT3.0 MAX_WIDTH Metal3 - 30000 0"], r4e)
                rc_101, _  = run_eng(["M1.2b WIDE_SPACE Metal1 - 10000 300"], r4e)
                rc_45w, _  = run_eng(["M4.2b WIDE_SPACE Metal4 - 10000 300"], r4e)
                rc_mid, _  = run_eng(["DF.13_LV MAX_TAP_DIST PCOMP_in_NW_LV NCOMP_in_NW_LV 20000 0"], r4e)
                check("ENG-11: 5 Round-4 corner regressions",
                      rc_t0 == 2 and rc_31 == 2 and rc_101 == 2 and rc_45w == 2 and rc_mid == 2,
                      f"(t0={rc_t0},mw31={rc_31},w101={rc_101},w45={rc_45w},tapMid={rc_mid})")

                # ENG-12: Round 5 exact-sweep regressions (Claude R5 P0-1 & P0-2):
                #   (a) 400x40um Metal5 strap w/ 16 slots + 500nm neighbor below solid right half -> MT.2b FAIL (2)!
                #   (b) 40.9x1um PCOMP bar w/ same-well taps 400nm beyond each end (max 20.85um > 20um) -> DF.13 FAIL (2)!
                #   (c) Exact boundary 40.0x1um PCOMP bar w/ taps abutting ends (max 20.00um <= 20um) -> DF.13 PASS (0)!
                r5e = os.path.join(tmp, "eng_r5"); os.makedirs(r5e)
                m5_16s = list(rect_ccw_edges(0, 0, 400000, 40000, 0))
                for s_i in range(16):
                    sx = 10000 + s_i * 10000
                    m5_16s += rect_cw_hole_edges(sx, 5000, sx + 4000, 35000, 0, flags=1)
                m5_16s += rect_ccw_edges(250000, -1000, 350000, -500, 1)  # 500nm < 600nm below solid metal!
                write_edges_bin(os.path.join(r5e, "Metal5_edges.bin"), m5_16s, 2, -2000, -2000, 410000, 45000)

                bar409 = [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(1000, 0, 41900, 1000, 0)]
                taps409 = ([(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(0, 0, 600, 1000, 0)] +
                           [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(42300, 0, 42900, 1000, 1)])
                write_edges_bin(os.path.join(r5e, "PCOMP_in_NW_LV_edges.bin"), bar409, 1, 0, 0, 45000, 4000)
                write_edges_bin(os.path.join(r5e, "NCOMP_in_NW_LV_edges.bin"), taps409, 2, 0, 0, 45000, 4000)

                r5ok = os.path.join(tmp, "eng_r5_ok"); os.makedirs(r5ok)
                bar400 = [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(1000, 0, 41000, 1000, 0)]
                taps400 = ([(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(0, 0, 1000, 1000, 0)] +
                           [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(41000, 0, 42000, 1000, 1)])
                write_edges_bin(os.path.join(r5ok, "PCOMP_in_NW_LV_edges.bin"), bar400, 1, 0, 0, 45000, 4000)
                write_edges_bin(os.path.join(r5ok, "NCOMP_in_NW_LV_edges.bin"), taps400, 2, 0, 0, 45000, 4000)

                rc_16s, _ = run_eng(["MT.2b WIDE_SPACE Metal5 - 10000 600"], r5e)
                rc_t409, _ = run_eng(["DF.13_LV MAX_TAP_DIST PCOMP_in_NW_LV NCOMP_in_NW_LV 20000 0"], r5e)
                rc_t400, _ = run_eng(["DF.13_LV MAX_TAP_DIST PCOMP_in_NW_LV NCOMP_in_NW_LV 20000 0"], r5ok)
                check("ENG-12: Exact-sweep 16-slot & 20.85um tap",
                      rc_16s == 2 and rc_t409 == 2 and rc_t400 == 0,
                      f"(slot16={rc_16s},tap409={rc_t409},tap400={rc_t400})")

            # ---- [35-36] Antenna3D (REQUIRED — fail closed if missing!) ----
            a3_bin = os.path.join(args.build_dir, "irongpu_antenna_3d")
            assert os.path.isfile(a3_bin), f"Missing required binary: {a3_bin}"
            if True:
                def write_a3(path, nodes, links):
                    with open(path, "wb") as f:
                        f.write(struct.pack("<8sIII", b"IG3A0001", len(nodes), len(links), 0))
                        for st, fl, ar, pe in nodes:
                            f.write(struct.pack("<IIdd", st, fl, ar, pe))
                        for u, v, ls in links:
                            f.write(struct.pack("<III", u, v, ls))
                # Nodes: 0=Gate(0.5 um^2, LV), 1=Diode(5.0 um^2), 2=M1(perim=500um -> 500*0.54/0.5=540>400), 3=M3
                # Case A: Diode links to M1 ONLY at stage 8 (Metal3) -> M1 is FLOATING at stage 4 -> MUST FAIL!
                p_a = os.path.join(tmp, "a3_float_m1.bin")
                write_a3(p_a, [(0, 0, 0.5, 0.0), (1, 0, 5.0, 0.0), (4, 0, 50.0, 500.0), (8, 0, 10.0, 20.0)],
                         [(0, 2, 4), (2, 3, 8), (3, 1, 8)])
                ra = subprocess.run([a3_bin, p_a, str(args.gpu)], capture_output=True, text=True, timeout=60).returncode
                # Case B: Same diode linked at stage 4 (Contact/M1) -> denom = 0.5 + 2*5.0 = 10.5 -> 270/10.5 = 25.7 <= 400 -> PASS!
                p_b = os.path.join(tmp, "a3_m1_diode.bin")
                write_a3(p_b, [(0, 0, 0.5, 0.0), (1, 0, 5.0, 0.0), (4, 0, 50.0, 500.0)],
                         [(0, 2, 4), (1, 2, 4)])
                rb = subprocess.run([a3_bin, p_b, str(args.gpu)], capture_output=True, text=True, timeout=60).returncode
                # Case C: Via1 area 15.0 um^2 on 0.5 um^2 gate (ratio 30:1 > 20:1) -> MUST FAIL!
                p_c = os.path.join(tmp, "a3_via1.bin")
                write_a3(p_c, [(0, 0, 0.5, 0.0), (4, 0, 2.0, 10.0), (5, 0, 15.0, 0.0)],
                         [(0, 1, 4), (1, 2, 5)])
                rc_v = subprocess.run([a3_bin, p_c, str(args.gpu)], capture_output=True, text=True, timeout=60).returncode
                check("ANT3D-1: Floating M1 / M1 Diode / Via1", ra == 2 and rb == 0 and rc_v == 2,
                      f"(floatM1={ra}, m1Diode={rb}, via1={rc_v})")

                # ANT3D-2: Exact 1.19um Metal5 11K thickness (350um perim / 1um^2 -> 416.5 > 400 FAIL) + OOB link rc=1!
                p_m5 = os.path.join(tmp, "a3_m5_119.bin")
                write_a3(p_m5, [(0, 0, 1.0, 0.0), (12, 0, 10.0, 350.0)], [(0, 1, 12)])
                rc_m5 = subprocess.run([a3_bin, p_m5, str(args.gpu)], capture_output=True, text=True, timeout=60).returncode
                p_oob = os.path.join(tmp, "a3_oob.bin")
                write_a3(p_oob, [(0, 0, 1.0, 0.0)], [(0, 99, 4)])
                rc_oob = subprocess.run([a3_bin, p_oob, str(args.gpu)], capture_output=True, text=True, timeout=60).returncode
                # Acausal link: M3 (stage 8) linked at stage 4 -> MUST fail closed (rc=1)!
                p_ac = os.path.join(tmp, "a3_acausal.bin")
                write_a3(p_ac, [(0, 0, 0.5, 0.0), (1, 0, 5.0, 0.0), (4, 0, 50.0, 500.0), (8, 0, 10.0, 20.0)],
                         [(0, 2, 4), (2, 3, 4), (3, 1, 4)])
                rc_ac = subprocess.run([a3_bin, p_ac, str(args.gpu)], capture_output=True, text=True, timeout=60).returncode
                check("ANT3D-2: 1.19um M5, OOB & Acausal fail-closed",
                      rc_m5 == 2 and rc_oob == 1 and rc_ac == 1, f"(m5={rc_m5}, oob={rc_oob}, acausal={rc_ac})")

    print("=" * 78)
    print(f"  RESULT: {passed}/{passed + failed} ADVERSARIAL TESTS PASSED ({backend.upper()})!")
    print("=" * 78)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
