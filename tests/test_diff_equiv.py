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

        # WS-2: FuseWindow_D (96/1) forbidden, 45-deg chamfered CoB pad mismatch (standalone --cob-mask!),
        #       and hierarchical child-cell via trench inside parent GUARD_RING_MK!
        ws_fw1 = os.path.join(tmp, "ws_fw1.gds")
        open(ws_fw1, "wb").write(make_gds([
            (167, 5, [(0, 0), (3932000, 0), (3932000, 2531000), (0, 2531000), (0, 0)]),
            (96, 1, [(10000, 10000), (15000, 10000), (15000, 15000), (10000, 15000), (10000, 10000)]),
        ]))
        rc_fw1 = run_ws_gds(ws_fw1)
        cob_mask = os.path.join(tmp, "cob_mask.gds")
        open(cob_mask, "wb").write(make_gds([
            (37, 0, [(10000, 10000), (20000, 10000), (20000, 20000), (10000, 20000), (10000, 10000)]),
        ]))
        cob_chamf = os.path.join(tmp, "cob_chamf.gds")
        # 45-deg chamfered corner missing triangle (10000,10000)-(12000,10000)-(10000,12000) -> MUST FAIL!
        open(cob_chamf, "wb").write(make_gds([
            (37, 0, [(12000, 10000), (20000, 10000), (20000, 20000), (10000, 20000), (10000, 12000), (12000, 10000)]),
        ]))
        cmd_cob = ([os.path.join(args.build_dir, "irongpu_metal"), "gds", cob_chamf, "--cob-mask", cob_mask]
                   if backend == "metal"
                   else [os.path.join(args.build_dir, "irongpu_gds_audit"), cob_chamf, str(args.gpu), "--cob-mask", cob_mask])
        rc_cob = subprocess.run(cmd_cob, capture_output=True, text=True, timeout=60).returncode
        # Hierarchical GUARD_RING_MK child-cell via trench (subcell has 500x5000 Via1, instanced inside parent GUARD_RING_MK!)
        g_hgr = os.path.join(tmp, "gds_hier_gr.gds")
        hb = bytearray()
        hb += gds_rec(0x00, 0x02, struct.pack(">H", 600)) + gds_rec(0x01, 0x02, b"\x00" * 24)
        hb += gds_rec(0x02, 0x06, b"TESTLIB") + gds_rec(0x03, 0x05, gds_real8(1e-3) + gds_real8(1e-9))
        hb += gds_rec(0x05, 0x02, b"\x00" * 24) + gds_rec(0x06, 0x06, b"gr_trench")
        hb += gds_rec(0x08, 0x00) + gds_rec(0x0D, 0x02, struct.pack(">h", 35)) + gds_rec(0x0E, 0x02, struct.pack(">h", 0))
        hb += gds_rec(0x10, 0x03, b"".join(struct.pack(">ii", x, y) for x, y in [(0,0),(500,0),(500,5000),(0,5000),(0,0)]))
        hb += gds_rec(0x11, 0x00) + gds_rec(0x07, 0x00)
        hb += gds_rec(0x05, 0x02, b"\x00" * 24) + gds_rec(0x06, 0x06, b"chip_top")
        hb += gds_rec(0x08, 0x00) + gds_rec(0x0D, 0x02, struct.pack(">h", 167)) + gds_rec(0x0E, 0x02, struct.pack(">h", 5))
        hb += gds_rec(0x10, 0x03, b"".join(struct.pack(">ii", x, y) for x, y in [(0,0),(10000,0),(10000,10000),(0,10000),(0,0)]))
        hb += gds_rec(0x11, 0x00)
        hb += gds_rec(0x0A, 0x00) + gds_rec(0x12, 0x06, b"gr_trench") + gds_rec(0x10, 0x03, struct.pack(">ii", 2000, 2000)) + gds_rec(0x11, 0x00)
        hb += gds_rec(0x07, 0x00) + gds_rec(0x04, 0x00)
        open(g_hgr, "wb").write(bytes(hb))
        rc_hgr, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_hgr])
        check("WS-2: FuseWin96/1, ChamfCoB, HierGR",
              rc_fw1 == 2 and rc_cob == 2 and rc_hgr == 0,
              f"(fw1={rc_fw1}, cob={rc_cob}, hierGR={rc_hgr})")

        # WS-3: Round-2 GDS Audit & CoB Mask regressions (ALL 3 VENDORS!):
        #   (a) 20nm diagonal CoB slit across 10x10um pad -> FAIL (2)!
        #   (b) Hollow sealring edge-crossing CoB pad -> PASS (0)!
        #   (c) 45-deg 1.0um Metal1 PATH -> OFFGRID FAIL (2)!
        #   (d) Via1 PATH -> FAIL (2)!
        #   (e) 2-col AREF of gr_trench escaping GUARD_RING_MK -> FAIL (2)!
        #   (f) Fake POWER_RAIL_COR cell w/ dummy 34/4 off-grid -> FAIL (2)!
        #   (g) PAD (37/0) drawn as PATH matching CoB mask -> PASS (0)!
        cob_slit = os.path.join(tmp, "cob_diag_slit.gds")
        open(cob_slit, "wb").write(make_gds([
            (37, 0, [(10000, 10000), (19980, 10000), (10000, 19980), (10000, 10000)]),
            (37, 0, [(20000, 10020), (20000, 20000), (10020, 20000), (20000, 10020)]),
        ]))
        cmd_slit = ([os.path.join(args.build_dir, "irongpu_metal"), "gds", cob_slit, "--cob-mask", cob_mask]
                    if backend == "metal"
                    else [os.path.join(args.build_dir, "irongpu_gds_audit"), cob_slit, str(args.gpu), "--cob-mask", cob_mask])
        rc_slit = subprocess.run(cmd_slit, capture_output=True, text=True, timeout=60).returncode

        cob_ring_m = os.path.join(tmp, "cob_ring_m.gds")
        open(cob_ring_m, "wb").write(make_gds([(37, 0, [(0, 20000), (2000, 20000), (2000, 30000), (0, 30000), (0, 20000)])]))
        cob_ring_c = os.path.join(tmp, "cob_ring_c.gds")
        open(cob_ring_c, "wb").write(make_gds([(37, 0, [(0, 0), (50000, 0), (50000, 50000), (0, 50000), (0, 2000),
                                                        (2000, 2000), (2000, 48000), (48000, 48000), (48000, 2000), (0, 2000), (0, 0)])]))
        cmd_ring = ([os.path.join(args.build_dir, "irongpu_metal"), "gds", cob_ring_c, "--cob-mask", cob_ring_m]
                    if backend == "metal"
                    else [os.path.join(args.build_dir, "irongpu_gds_audit"), cob_ring_c, str(args.gpu), "--cob-mask", cob_ring_m])
        rc_ring = subprocess.run(cmd_ring, capture_output=True, text=True, timeout=60).returncode

        def make_path_gds(layer, dtype, width, pts, cell="chip_top"):
            b = bytearray()
            b += gds_rec(0x00, 0x02, struct.pack(">H", 600)) + gds_rec(0x01, 0x02, b"\x00" * 24)
            b += gds_rec(0x02, 0x06, b"TESTLIB") + gds_rec(0x03, 0x05, gds_real8(1e-3) + gds_real8(1e-9))
            b += gds_rec(0x05, 0x02, b"\x00" * 24) + gds_rec(0x06, 0x06, cell.encode())
            b += gds_rec(0x09, 0x00) + gds_rec(0x0D, 0x02, struct.pack(">h", layer)) + gds_rec(0x0E, 0x02, struct.pack(">h", dtype))
            b += gds_rec(0x0F, 0x03, struct.pack(">i", width))
            b += gds_rec(0x10, 0x03, b"".join(struct.pack(">ii", x, y) for x, y in pts)) + gds_rec(0x11, 0x00)
            b += gds_rec(0x07, 0x00) + gds_rec(0x04, 0x00)
            return bytes(b)

        g_p45 = os.path.join(tmp, "gds_r2_p45.gds")
        open(g_p45, "wb").write(make_path_gds(34, 0, 1000, [(0, 0), (10000, 10000)]))
        rc_p45, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_p45])

        g_vp = os.path.join(tmp, "gds_r2_viapath.gds")
        open(g_vp, "wb").write(make_path_gds(35, 0, 260, [(0, 0), (260, 0)]))
        rc_vp, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_vp])

        # 2-col AREF of gr_trench where 2nd instance escapes GUARD_RING_MK -> MUST FAIL (2)!
        g_aref = os.path.join(tmp, "gds_r2_aref.gds")
        ab = bytearray()
        ab += gds_rec(0x00, 0x02, struct.pack(">H", 600)) + gds_rec(0x01, 0x02, b"\x00" * 24)
        ab += gds_rec(0x02, 0x06, b"TESTLIB") + gds_rec(0x03, 0x05, gds_real8(1e-3) + gds_real8(1e-9))
        ab += gds_rec(0x05, 0x02, b"\x00" * 24) + gds_rec(0x06, 0x06, b"gr_trench")
        ab += gds_rec(0x08, 0x00) + gds_rec(0x0D, 0x02, struct.pack(">h", 35)) + gds_rec(0x0E, 0x02, struct.pack(">h", 0))
        ab += gds_rec(0x10, 0x03, b"".join(struct.pack(">ii", x, y) for x, y in [(0,0),(500,0),(500,5000),(0,5000),(0,0)]))
        ab += gds_rec(0x11, 0x00) + gds_rec(0x07, 0x00)
        ab += gds_rec(0x05, 0x02, b"\x00" * 24) + gds_rec(0x06, 0x06, b"chip_top")
        ab += gds_rec(0x08, 0x00) + gds_rec(0x0D, 0x02, struct.pack(">h", 167)) + gds_rec(0x0E, 0x02, struct.pack(">h", 5))
        ab += gds_rec(0x10, 0x03, b"".join(struct.pack(">ii", x, y) for x, y in [(0,0),(10000,0),(10000,10000),(0,10000),(0,0)]))
        ab += gds_rec(0x11, 0x00)
        ab += gds_rec(0x0B, 0x00) + gds_rec(0x12, 0x06, b"gr_trench") + gds_rec(0x13, 0x02, struct.pack(">hh", 2, 1))
        ab += gds_rec(0x10, 0x03, struct.pack(">iiiiii", 2000, 2000, 42000, 2000, 2000, 2000)) + gds_rec(0x11, 0x00)
        ab += gds_rec(0x07, 0x00) + gds_rec(0x04, 0x00)
        open(g_aref, "wb").write(bytes(ab))
        rc_aref, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_aref])

        # Fake POWER_RAIL_COR cell w/ dummy 34/4 off-grid (NOT referenced by gf180mcu_fd_io__cor) -> FAIL (2)!
        g_cor = os.path.join(tmp, "gds_r2_fakecor.gds")
        fc = bytearray()
        fc += gds_rec(0x00, 0x02, struct.pack(">H", 600)) + gds_rec(0x01, 0x02, b"\x00" * 24)
        fc += gds_rec(0x02, 0x06, b"TESTLIB") + gds_rec(0x03, 0x05, gds_real8(1e-3) + gds_real8(1e-9))
        fc += gds_rec(0x05, 0x02, b"\x00" * 24) + gds_rec(0x06, 0x06, b"POWER_RAIL_COR")
        fc += gds_rec(0x08, 0x00) + gds_rec(0x0D, 0x02, struct.pack(">h", 34)) + gds_rec(0x0E, 0x02, struct.pack(">h", 4))
        fc += gds_rec(0x10, 0x03, b"".join(struct.pack(">ii", x, y) for x, y in [(1,0),(1001,0),(1001,1000),(1,1000),(1,0)]))
        fc += gds_rec(0x11, 0x00) + gds_rec(0x07, 0x00) + gds_rec(0x04, 0x00)
        open(g_cor, "wb").write(bytes(fc))
        rc_fcor, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_cor])

        # PAD (37/0) drawn as PATH matching 10x10um CoB mask -> PASS (0)!
        cob_path = os.path.join(tmp, "cob_pad_path.gds")
        open(cob_path, "wb").write(make_path_gds(37, 0, 10000, [(10000, 15000), (20000, 15000)]))
        cmd_cp = ([os.path.join(args.build_dir, "irongpu_metal"), "gds", cob_path, "--cob-mask", cob_mask]
                  if backend == "metal"
                  else [os.path.join(args.build_dir, "irongpu_gds_audit"), cob_path, str(args.gpu), "--cob-mask", cob_mask])
        rc_cp = subprocess.run(cmd_cp, capture_output=True, text=True, timeout=60).returncode

        check("WS-3: R2 DiagSlit/RingCoB/45Path/AREF/Cor",
              rc_slit == 2 and rc_ring == 0 and rc_p45 == 2 and rc_vp == 2 and rc_aref == 2 and rc_fcor == 2 and rc_cp == 0,
              f"(slit={rc_slit},ring={rc_ring},p45={rc_p45},vp={rc_vp},aref={rc_aref},fcor={rc_fcor},padP={rc_cp})")

        # ---- [23-42] Density v2, Foundry-Agnostic DRC Engine (24 Primitives), & 3D Antenna (ALL 3 VENDORS!) ----
        if True:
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
            rc, out = run_tool(backend, args.build_dir, args.gpu, "density", [dens_diag, "--allow-missing-layers"])
            check("DENS-1: 45-deg diamond 50% global+win", rc == 0 and "50.00%" in out, f"(rc={rc})")

            dens_half = os.path.join(tmp, "dens_half")
            os.makedirs(dens_half)
            # 800x400 um die with right half 100% filled, left half 0% filled -> 50% global, 0%..100% windows -> MUST FAIL!
            write_edges_bin(os.path.join(dens_half, "Metal1_edges.bin"),
                            rect_ccw_edges(400000, 0, 800000, 400000, 0), 1, 0, 0, 800000, 400000)
            rc, out = run_tool(backend, args.build_dir, args.gpu, "density", [dens_half, "--allow-missing-layers"])
            check("DENS-2: 0%..100% window violation", rc == 1, f"(rc={rc})")

            rc, _ = run_tool(backend, args.build_dir, args.gpu, "density", [empty_dir])
            check("DENS-3: Empty dir fails closed", rc == 1, f"(rc={rc})")

            # DENS-4: Strict fail-closed on missing density layers, corrupt DCF1a file, & 20.1um DCF.1a tail!
            rc_miss, _ = run_tool(backend, args.build_dir, args.gpu, "density", [dens_diag])
            dens_dcf = os.path.join(tmp, "dens_dcf_tail"); os.makedirs(dens_dcf)
            write_edges_bin(os.path.join(dens_dcf, "Metal1_edges.bin"), diamond, 1, 0, 0, 400000, 400000)
            write_edges_bin(os.path.join(dens_dcf, "DCF1a_unfilled_edges.bin"),
                            rect_ccw_edges(0, 0, 20100, 20100, 0), 1, 0, 0, 400000, 400000)
            rc_dcf, _ = run_tool(backend, args.build_dir, args.gpu, "density", [dens_dcf, "--allow-missing-layers"])
            dens_cor = os.path.join(tmp, "dens_dcf_corrupt"); os.makedirs(dens_cor)
            write_edges_bin(os.path.join(dens_cor, "Metal1_edges.bin"), diamond, 1, 0, 0, 400000, 400000)
            open(os.path.join(dens_cor, "DCF1a_unfilled_edges.bin"), "wb").write(b"BADMAGIC1234")
            rc_cor, _ = run_tool(backend, args.build_dir, args.gpu, "density", [dens_cor, "--allow-missing-layers"])
            check("DENS-4: Strict missing/DCF1a/20.1um",
                  rc_miss == 1 and rc_dcf == 1 and rc_cor == 1,
                  f"(miss={rc_miss}, dcf20.1={rc_dcf}, corrupt={rc_cor})")

            # DENS-5: Round-2 Density regressions (ALL 3 VENDORS!):
            #   (a) Codex pin(20010) 4-slot pinwheel DCF.1a -> FAIL (1)!
            #   (b) Exact 20.000um DCF.1a square at (1250,1250) -> PASS (0)!
            #   (c) Corrupt DCF1a (ne=4, np=0) -> fail closed (1)!
            #   (d) Exact 30.0000% global M1 density (3932000x2531000, x=55..1179655) -> PASS (0)!
            #   (e) Mixed density dir (COMP_density_edges + Metal1_edges) -> fail closed (1)!
            d5_pin = os.path.join(tmp, "dens_r2_pin"); os.makedirs(d5_pin)
            write_edges_bin(os.path.join(d5_pin, "Metal1_edges.bin"), diamond, 1, 0, 0, 400000, 400000)
            pin20 = (rect_ccw_edges(0, 0, 40020, 40020, 0) +
                     rect_cw_hole_edges(9005, 14000, 10005, 32000, 0, flags=1) +
                     rect_cw_hole_edges(8000, 9005, 26000, 10005, 0, flags=1) +
                     rect_cw_hole_edges(30015, 8000, 31015, 26000, 0, flags=1) +
                     rect_cw_hole_edges(14000, 30015, 32000, 31015, 0, flags=1))
            write_edges_bin(os.path.join(d5_pin, "DCF1a_unfilled_edges.bin"), pin20, 1, 0, 0, 400000, 400000)
            rc_dpin, _ = run_tool(backend, args.build_dir, args.gpu, "density", [d5_pin, "--allow-missing-layers", "--wafer-space"])

            d5_eq = os.path.join(tmp, "dens_r2_eq20"); os.makedirs(d5_eq)
            write_edges_bin(os.path.join(d5_eq, "Metal1_edges.bin"), diamond, 1, 0, 0, 400000, 400000)
            write_edges_bin(os.path.join(d5_eq, "DCF1a_unfilled_edges.bin"),
                            rect_ccw_edges(1250, 1250, 21250, 21250, 0), 1, 0, 0, 400000, 400000)
            rc_deq, _ = run_tool(backend, args.build_dir, args.gpu, "density", [d5_eq, "--allow-missing-layers", "--wafer-space"])

            d5_np0 = os.path.join(tmp, "dens_r2_np0"); os.makedirs(d5_np0)
            write_edges_bin(os.path.join(d5_np0, "Metal1_edges.bin"), diamond, 1, 0, 0, 400000, 400000)
            write_edges_bin(os.path.join(d5_np0, "DCF1a_unfilled_edges.bin"),
                            rect_ccw_edges(0, 0, 5000, 5000, 0), 0, 0, 0, 400000, 400000)
            rc_dnp0, _ = run_tool(backend, args.build_dir, args.gpu, "density", [d5_np0, "--allow-missing-layers", "--wafer-space"])

            d5_30 = os.path.join(tmp, "dens_r2_exact30"); os.makedirs(d5_30)
            # 1179600 / 3932000 = EXACTLY 30.0000000% (tests __int128 exact threshold vs binary64 rounding!)
            write_edges_bin(os.path.join(d5_30, "Metal1_edges.bin"),
                            rect_ccw_edges(55, 0, 1179655, 2531000, 0), 1, 0, 0, 3932000, 2531000)
            rc_d30, _ = run_tool(backend, args.build_dir, args.gpu, "density", [d5_30, "--allow-missing-layers", "--wafer-space"])

            d5_mix = os.path.join(tmp, "dens_r2_mix"); os.makedirs(d5_mix)
            write_edges_bin(os.path.join(d5_mix, "COMP_density_edges.bin"), diamond, 1, 0, 0, 400000, 400000)
            for lyr in ("Poly2", "Metal1", "Metal2", "Metal3", "Metal4", "Metal5"):
                write_edges_bin(os.path.join(d5_mix, f"{lyr}_edges.bin"), diamond, 1, 0, 0, 400000, 400000)
            rc_dmix, _ = run_tool(backend, args.build_dir, args.gpu, "density", [d5_mix, "--wafer-space"])

            check("DENS-5: R2 Pin20/Eq20/NP0/Exact30%/NoMix",
                  rc_dpin == 1 and rc_deq == 0 and rc_dnp0 == 1 and rc_d30 == 0 and rc_dmix == 1,
                  f"(pin={rc_dpin},eq20={rc_deq},np0={rc_dnp0},ex30={rc_d30},mix={rc_dmix})")

            # ---- [26-39] Foundry-Agnostic irongpu_drc_engine (ALL 3 VENDORS — fail closed if missing!) ----
            eng_bin = os.path.join(args.build_dir, "irongpu_metal" if backend == "metal" else "irongpu_drc_engine")
            assert os.path.isfile(eng_bin), f"Missing required binary: {eng_bin}"
            if True:
                def run_eng(deck_lines, ldir):
                    dp = os.path.join(ldir, "t.deck")
                    open(dp, "w").write("\n".join(deck_lines) + "\n")
                    cmd = ([eng_bin, "drc_engine", dp, ldir] if backend == "metal"
                           else [eng_bin, dp, ldir, str(args.gpu)])
                    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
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

                # ENG-13: New 100%-parity primitives (MAX_AREA w/ DE.3 strip fix, EXACT_DIM, OVERLAP_MIN, ENCLOSING_EDGE,
                #         PROJECTION_SEP, MAX_EDGE_LEN, SAME_NET_SPACE, SAME_NET_SEP/DIFF_NET_SEP, 32-bit IGNT0001 sidecar!)
                p24 = os.path.join(tmp, "eng_p24"); os.makedirs(p24)
                # DE.3: 50x400um strip (20000um^2, min_side=50um<=80um -> PASS) vs 150x150um square (22500um^2 -> FAIL!)
                write_edges_bin(os.path.join(p24, "NDMY_ok_edges.bin"), rect_ccw_edges(0, 0, 50000, 400000, 0), 1, 0, 0, 500000, 500000)
                write_edges_bin(os.path.join(p24, "NDMY_bad_edges.bin"), rect_ccw_edges(0, 0, 150000, 150000, 0), 1, 0, 0, 200000, 200000)
                # EXACT_DIM: 180x1260 eFuse pass vs 200x1260 fail
                write_edges_bin(os.path.join(p24, "EF_ok_edges.bin"), rect_ccw_edges(0, 0, 180, 1260, 0), 1, 0, 0, 4000, 4000)
                write_edges_bin(os.path.join(p24, "EF_bad_edges.bin"), rect_ccw_edges(0, 0, 200, 1260, 0), 1, 0, 0, 4000, 4000)
                # OVERLAP_MIN: SAB overlaps COMP by 100nm (<220nm -> FAIL) vs 300nm (PASS)
                write_edges_bin(os.path.join(p24, "OV_A_edges.bin"), rect_ccw_edges(0, 0, 1000, 1000, 0), 1, 0, 0, 4000, 4000)
                write_edges_bin(os.path.join(p24, "OV_B_bad_edges.bin"), rect_ccw_edges(900, 0, 2000, 1000, 0), 1, 0, 0, 4000, 4000)
                write_edges_bin(os.path.join(p24, "OV_B_ok_edges.bin"), rect_ccw_edges(700, 0, 2000, 1000, 0), 1, 0, 0, 4000, 4000)
                # ENCLOSING_EDGE: Gate crossing COMP (Poly [300,580] protrudes Y; COMP [0,780] has 200nm right < 240 -> FAIL; [0,880] has 300nm both sides -> PASS!)
                write_edges_bin(os.path.join(p24, "EE_comp_bad_edges.bin"), rect_ccw_edges(0, 0, 780, 1000, 0), 1, -1000, -1000, 4000, 4000)
                write_edges_bin(os.path.join(p24, "EE_comp_ok_edges.bin"), rect_ccw_edges(0, 0, 880, 1000, 0), 1, -1000, -1000, 4000, 4000)
                write_edges_bin(os.path.join(p24, "EE_poly_edges.bin"), rect_ccw_edges(300, -250, 580, 1250, 0), 1, -1000, -1000, 4000, 4000)
                # 32-bit IGNT0001 net sidecar (>65535 net IDs!) for SAME_NET_SPACE vs DIFF_NET_SPACE
                write_edges_bin(os.path.join(p24, "NW32_edges.bin"),
                                rect_ccw_edges(0, 0, 1000, 1000, 0) + rect_ccw_edges(2000, 0, 3000, 1000, 1),
                                2, 0, 0, 6000, 4000)
                with open(os.path.join(p24, "NW32_nets.bin"), "wb") as nf:
                    nf.write(struct.pack("<8sIII", b"IGNT0001", 2, 100001, 100001))  # same 32-bit net!
                rc_de3_ok, _  = run_eng(["DE.3 MAX_AREA NDMY_ok - 15000000000 80000"], p24)
                rc_de3_bad, _ = run_eng(["DE.3 MAX_AREA NDMY_bad - 15000000000 80000"], p24)
                rc_ef_ok, _   = run_eng(["EF.02 EXACT_DIM EF_ok - 180 1260:1260"], p24)
                rc_ef_bad, _  = run_eng(["EF.02 EXACT_DIM EF_bad - 180 1260:1260"], p24)
                rc_ov_ok, _   = run_eng(["SB.11 OVERLAP_MIN OV_A OV_B_ok 220 0"], p24)
                rc_ov_bad, _  = run_eng(["SB.11 OVERLAP_MIN OV_A OV_B_bad 220 0"], p24)
                rc_ee_ok, _   = run_eng(["DF.6 ENCLOSING_EDGE EE_comp_ok EE_poly 240 0"], p24)
                rc_ee_bad, _  = run_eng(["DF.6 ENCLOSING_EDGE EE_comp_bad EE_poly 240 0"], p24)
                rc_sn_ok, _   = run_eng(["NW.2a SAME_NET_SPACE NW32 - 600 0"], p24)
                rc_dn_ok, _   = run_eng(["NW.2b DIFF_NET_SPACE NW32 - 1400 0"], p24)
                rc_mel_bad, _ = run_eng(["MDN.13a MAX_EDGE_LEN NDMY_ok - 50000 0"], p24)
                check("ENG-13: 24-primitive & 32-bit net suite",
                      rc_de3_ok == 0 and rc_de3_bad == 2 and rc_ef_ok == 0 and rc_ef_bad == 2 and
                      rc_ov_ok == 0 and rc_ov_bad == 2 and rc_ee_ok == 0 and rc_ee_bad == 2 and
                      rc_sn_ok == 0 and rc_dn_ok == 0 and rc_mel_bad == 2,
                      f"(de3={rc_de3_ok}/{rc_de3_bad},ef={rc_ef_ok}/{rc_ef_bad},ov={rc_ov_ok}/{rc_ov_bad},"
                      f"ee={rc_ee_ok}/{rc_ee_bad},n32={rc_sn_ok}/{rc_dn_ok},mel={rc_mel_bad})")

                # ENG-14: Round-1 full-parity adversarial kernel regressions (ALL 3 VENDORS!):
                #   (a) 30.1um tail MAX_WIDTH (30000) -> FAIL (2)!
                #   (b) Legal 45-deg outer chamfer & 45-deg inner miter -> WIDTH/SPACE/SAME_NET_SPACE PASS (0)!
                #   (c) 1-wide & 2-wide L-shaped Via1 ring corners @ 300nm -> VIA_ARRAY PASS (0)!
                #   (d) Same-poly wide exterior notch (250nm < 300nm) & tapped wide rail -> WIDE_SPACE FAIL (2)!
                #   (e) Deep-interior SEPARATION (p2=0) overlap -> FAIL (2)!
                r14 = os.path.join(tmp, "eng_r14"); os.makedirs(r14)
                write_edges_bin(os.path.join(r14, "Tail301_edges.bin"), rect_ccw_edges(0, 0, 30100, 30100, 0), 1, 0, 0, 400000, 400000)
                oct_pts = [(100, 0), (900, 0), (1000, 100), (1000, 900), (900, 1000), (100, 1000), (0, 900), (0, 100)]
                write_edges_bin(os.path.join(r14, "Oct45_edges.bin"), poly_edges(oct_pts, 0), 1, 0, 0, 4000, 4000)
                miter_pts = [(0, 0), (1000, 0), (1000, 500), (600, 500), (500, 600), (500, 1000), (0, 1000)]
                write_edges_bin(os.path.join(r14, "Miter45_edges.bin"), poly_edges(miter_pts, 0), 1, 0, 0, 4000, 4000)
                # 1-wide L-shape (7 vias) and 2-wide L-shape (16 vias) @ 300nm gap -> NOT a 4x4 array!
                v_l1 = [(ix * 560, 0, ix * 560 + 260, 260) for ix in range(4)] + [(0, iy * 560, 260, iy * 560 + 260) for iy in range(1, 4)]
                v_l2 = ([(ix * 560, iy * 560, ix * 560 + 260, iy * 560 + 260) for ix in range(5) for iy in range(2)] +
                        [(ix * 560, iy * 560, ix * 560 + 260, iy * 560 + 260) for ix in range(2) for iy in range(2, 5)])
                write_vias_bin(os.path.join(r14, "ViaL1_vias.bin"), v_l1, 0, 0, 5000, 5000)
                write_vias_bin(os.path.join(r14, "ViaL2_vias.bin"), v_l2, 0, 0, 5000, 5000)
                # U-shaped wide single polygon: two 12um prongs joined at bottom, separated by 250nm notch!
                u_pts = [(0, 0), (24250, 0), (24250, 24000), (12250, 24000), (12250, 12000), (12000, 12000), (12000, 24000), (0, 24000)]
                write_edges_bin(os.path.join(r14, "WideU_edges.bin"), poly_edges(u_pts, 0), 1, 0, 0, 30000, 30000)
                # Tapped wide rail: 11x20um rail with 200nm tap splitting right edge + neighbor 250nm away!
                tap_pts = [(0, 0), (11000, 0), (11000, 9900), (11100, 9900), (11100, 10100), (11000, 10100), (11000, 20000), (0, 20000)]
                write_edges_bin(os.path.join(r14, "WideTap_edges.bin"),
                                poly_edges(tap_pts, 0) + rect_ccw_edges(11250, 0, 12000, 20000, 1),
                                2, 0, 0, 20000, 25000)
                # Deep-interior SEPARATION p2=0 overlap!
                write_edges_bin(os.path.join(r14, "BigA_edges.bin"), rect_ccw_edges(0, 0, 10000, 10000, 0), 1, 0, 0, 12000, 12000)
                write_edges_bin(os.path.join(r14, "InB_edges.bin"), rect_ccw_edges(4000, 4000, 5000, 5000, 0), 1, 0, 0, 12000, 12000)

                rc_t301, _ = run_eng(["MSLOT1.1 MAX_WIDTH Tail301 - 30000 1"], r14)
                rc_oct, _  = run_eng(["M1.1 WIDTH Oct45 - 230 0", "M1.2a SPACE Oct45 - 230 0", "M1.S SAME_NET_SPACE Oct45 - 230 0"], r14)
                rc_mit, _  = run_eng(["M1.1 WIDTH Miter45 - 230 0", "M1.2a SPACE Miter45 - 230 0"], r14)
                rc_vl1, _  = run_eng(["V1.1_2 VIA_ARRAY ViaL1 - 260 260:360"], r14)
                rc_vl2, _  = run_eng(["V1.1_2 VIA_ARRAY ViaL2 - 260 260:360"], r14)
                rc_wu, _   = run_eng(["M1.2b WIDE_SPACE WideU - 10000 300"], r14)
                rc_wtap, _ = run_eng(["M1.2b WIDE_SPACE WideTap - 10000 300"], r14)
                rc_dsep, _ = run_eng(["DCF.4 SEPARATION BigA InB 500 0"], r14)
                check("ENG-14: R1 Tail/45Chamf/ViaL/WideU/Sep",
                      rc_t301 == 2 and rc_oct == 0 and rc_mit == 0 and rc_vl1 == 0 and rc_vl2 == 0 and
                      rc_wu == 2 and rc_wtap == 2 and rc_dsep == 2,
                      f"(t301={rc_t301},oct={rc_oct},mit={rc_mit},vL={rc_vl1}/{rc_vl2},wU={rc_wu},wTap={rc_wtap},sep0={rc_dsep})")

                # ENG-15: Round-2 3-Engine Adversarial Kernel Regressions (ALL 3 VENDORS!):
                #   (a) Codex pin(30010) 4-slot pinwheel MAX_WIDTH -> FAIL (2); exact 30.000um L-shape -> PASS (0)!
                #   (b) Exact 10.000um rail WIDE_SPACE -> PASS (0); Claude stub-rail WIDE_SPACE -> FAIL (2)!
                #   (c) 6x6 & 8x8 2-wide hollow via rings @ 300nm -> PASS (0); staggered 4x4 array -> FAIL (2)!
                #   (d) 45-deg right triangle -> WIDTH FAIL (2)!
                #   (e) 30x30um square + 5.5um tap ring -> MAX_TAP_DIST FAIL (2); 1.4mm 5nm gap -> FAIL (2); 2500-tap sweep -> PASS (0)!
                #   (f) Net-aware DIFF_NET_SEP p2=0 same-net deep containment (PASS) vs diff-net (FAIL) & p2=1 crossing (PASS)!
                #   (g) Malformed "260:bad" deck param -> rc=1; >32767 polys missing _nets.bin -> rc=1!
                r15 = os.path.join(tmp, "eng_r15"); os.makedirs(r15)
                pin30 = (rect_ccw_edges(0, 0, 60020, 60020, 0) +
                         rect_cw_hole_edges(14005, 20000, 15005, 48000, 0, flags=1) +
                         rect_cw_hole_edges(12000, 14005, 40000, 15005, 0, flags=1) +
                         rect_cw_hole_edges(45015, 12000, 46015, 40000, 0, flags=1) +
                         rect_cw_hole_edges(20000, 45015, 48000, 46015, 0, flags=1))
                write_edges_bin(os.path.join(r15, "Pin30_edges.bin"), pin30, 1, 0, 0, 70000, 70000)
                l30 = [(0, 0), (60000, 0), (60000, 30000), (30000, 30000), (30000, 60000), (0, 60000)]
                write_edges_bin(os.path.join(r15, "Eq30L_edges.bin"), poly_edges(l30, 0), 1, 0, 0, 70000, 70000)
                write_edges_bin(os.path.join(r15, "Eq10W_edges.bin"),
                                rect_ccw_edges(0, 0, 10000, 20000, 0) + rect_ccw_edges(10250, 0, 11000, 20000, 1),
                                2, 0, 0, 20000, 25000)
                stub_pts = [(0, 0), (11000, 0), (11000, 5000), (11100, 5000), (11100, 5200), (11000, 5200), (11000, 11000), (0, 11000)]
                write_edges_bin(os.path.join(r15, "StubW_edges.bin"),
                                poly_edges(stub_pts, 0) + rect_ccw_edges(11250, 1000, 12000, 4000, 1),
                                2, 0, 0, 15000, 15000)
                def hollow_ring(n):
                    return [(ix * 560, iy * 560, ix * 560 + 260, iy * 560 + 260)
                            for ix in range(n) for iy in range(n)
                            if ix < 2 or ix >= n - 2 or iy < 2 or iy >= n - 2]
                write_vias_bin(os.path.join(r15, "Ring6_vias.bin"), hollow_ring(6), 0, 0, 10000, 10000)
                write_vias_bin(os.path.join(r15, "Ring8_vias.bin"), hollow_ring(8), 0, 0, 10000, 10000)
                stag4 = [(ix * 560 + iy * 150, iy * 560, ix * 560 + iy * 150 + 260, iy * 560 + 260)
                         for ix in range(4) for iy in range(4)]
                write_vias_bin(os.path.join(r15, "Stag4_vias.bin"), stag4, 0, 0, 10000, 10000)
                write_edges_bin(os.path.join(r15, "Tri45_edges.bin"), poly_edges([(0, 0), (2000, 0), (0, 2000)], 0), 1, 0, 0, 4000, 4000)
                # 30x30um square at [10000..40000]^2 + 4 external taps 5.5um outside (center at 20.5um > 20um -> FAIL!)
                sq30 = [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(10000, 10000, 40000, 40000, 0)]
                ring_taps = (
                    [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(3500, 3500, 4500, 46500, 0)] +
                    [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(45500, 3500, 46500, 46500, 1)] +
                    [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(3500, 3500, 46500, 4500, 2)] +
                    [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(3500, 45500, 46500, 46500, 3)]
                )
                write_edges_bin(os.path.join(r15, "TapSq30_edges.bin"), sq30, 1, 0, 0, 50000, 50000)
                write_edges_bin(os.path.join(r15, "TapRing_edges.bin"), ring_taps, 4, 0, 0, 50000, 50000)
                # 1.4mm active edge with 5nm tap gap at x=700000..700005 -> MUST FAIL on ALL 3 vendors (zero FP32 drift)!
                bar14 = [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(0, 0, 1400000, 1000, 0)]
                taps14 = ([(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(0, 0, 680000, 1000, 0)] +
                          [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(720005, 0, 1400000, 1000, 1)])
                write_edges_bin(os.path.join(r15, "Bar14_edges.bin"), bar14, 1, 0, 0, 1500000, 5000)
                write_edges_bin(os.path.join(r15, "Taps14_edges.bin"), taps14, 2, 0, 0, 1500000, 5000)
                # 2500-tap sweep (>1024 iterations!) -> MUST PASS (0)!
                bar25 = [(x0, y0, x1, y1, pid, d, 2) for (x0, y0, x1, y1, pid, d, _) in rect_ccw_edges(0, 0, 499900, 100, 0)]
                taps25 = []
                for ti in range(2500):
                    taps25 += [(x0, y0, x1, y1, ti, d, 2) for (x0, y0, x1, y1, _, d, _) in rect_ccw_edges(ti * 200, 0, ti * 200 + 100, 100, ti)]
                write_edges_bin(os.path.join(r15, "Bar25_edges.bin"), bar25, 1, 0, 0, 510000, 2000)
                write_edges_bin(os.path.join(r15, "Taps25_edges.bin"), taps25, 2500, 0, 0, 510000, 2000)
                # Net-aware DIFF_NET_SEP: same-net deep containment (PASS) vs diff-net deep containment (FAIL) vs p2=1 crossing (PASS)
                write_edges_bin(os.path.join(r15, "NS_A_edges.bin"), rect_ccw_edges(0, 0, 10000, 10000, 0), 1, 0, 0, 15000, 15000)
                with open(os.path.join(r15, "NS_A_nets.bin"), "wb") as nf:
                    nf.write(struct.pack("<8sII", b"IGNT0001", 1, 42))
                write_edges_bin(os.path.join(r15, "NS_B_same_edges.bin"), rect_ccw_edges(4000, 4000, 5000, 5000, 0), 1, 0, 0, 15000, 15000)
                with open(os.path.join(r15, "NS_B_same_nets.bin"), "wb") as nf:
                    nf.write(struct.pack("<8sII", b"IGNT0001", 1, 42))
                write_edges_bin(os.path.join(r15, "NS_B_diff_edges.bin"), rect_ccw_edges(4000, 4000, 5000, 5000, 0), 1, 0, 0, 15000, 15000)
                with open(os.path.join(r15, "NS_B_diff_nets.bin"), "wb") as nf:
                    nf.write(struct.pack("<8sII", b"IGNT0001", 1, 99))
                write_edges_bin(os.path.join(r15, "NS_B_cross_edges.bin"), rect_ccw_edges(4000, -1000, 5000, 11000, 0), 1, 0, -2000, 15000, 15000)
                with open(os.path.join(r15, "NS_B_cross_nets.bin"), "wb") as nf:
                    nf.write(struct.pack("<8sII", b"IGNT0001", 1, 99))
                # >32767 polys missing _nets.bin -> fail closed (rc=1)!
                many_e = []
                for pi in range(32770):
                    x = (pi % 200) * 1000; y = (pi // 200) * 1000
                    many_e += rect_ccw_edges(x, y, x + 200, y + 200, pi)
                write_edges_bin(os.path.join(r15, "ManyNoNet_edges.bin"), many_e, 32770, 0, 0, 210000, 210000)

                rc_p30, _   = run_eng(["MSLOT1.1 MAX_WIDTH Pin30 - 30000 1"], r15)
                rc_e30, _   = run_eng(["MSLOT1.1 MAX_WIDTH Eq30L - 30000 1"], r15)
                rc_e10, _   = run_eng(["M1.2b WIDE_SPACE Eq10W - 10000 300"], r15)
                rc_stb, _   = run_eng(["M1.2b WIDE_SPACE StubW - 10000 300"], r15)
                rc_rg6, _   = run_eng(["V1.1_2 VIA_ARRAY Ring6 - 260 260:360"], r15)
                rc_rg8, _   = run_eng(["V1.1_2 VIA_ARRAY Ring8 - 260 260:360"], r15)
                rc_st4, _   = run_eng(["V1.1_2 VIA_ARRAY Stag4 - 260 260:360"], r15)
                rc_tri, _   = run_eng(["M1.1 WIDTH Tri45 - 230 0"], r15)
                rc_tsq, _   = run_eng(["DF.13 MAX_TAP_DIST TapSq30 TapRing 20000 0"], r15)
                rc_t14, _   = run_eng(["DF.13 MAX_TAP_DIST Bar14 Taps14 20000 0"], r15)
                rc_t25, _   = run_eng(["DF.13 MAX_TAP_DIST Bar25 Taps25 100 0"], r15)
                rc_nss, _   = run_eng(["NS.0 DIFF_NET_SEP NS_A NS_B_same 500 0"], r15)
                rc_nsd, _   = run_eng(["NS.0 DIFF_NET_SEP NS_A NS_B_diff 500 0"], r15)
                rc_nsc, _   = run_eng(["NS.1 DIFF_NET_SEP NS_A NS_B_cross 500 1"], r15)
                rc_badp, _  = run_eng(["V1.BAD VIA_ARRAY Ring6 - 260 260:bad"], r15)
                rc_mnet, _  = run_eng(["NW.2b DIFF_NET_SPACE ManyNoNet - 1400 0"], r15)
                check("ENG-15: R2 Pin30/Stub/Ring8/Stag/Tri/Tap/Net",
                      rc_p30 == 2 and rc_e30 == 0 and rc_e10 == 0 and rc_stb == 2 and
                      rc_rg6 == 0 and rc_rg8 == 0 and rc_st4 == 2 and rc_tri == 2 and
                      rc_tsq == 2 and rc_t14 == 2 and rc_t25 == 0 and
                      rc_nss == 0 and rc_nsd == 2 and rc_nsc == 0 and rc_badp == 1 and rc_mnet == 1,
                      f"(p30={rc_p30},e30={rc_e30},e10={rc_e10},stb={rc_stb},rg={rc_rg6}/{rc_rg8},st4={rc_st4},"
                      f"tri={rc_tri},tap={rc_tsq}/{rc_t14}/{rc_t25},ns={rc_nss}/{rc_nsd}/{rc_nsc},bad={rc_badp}/{rc_mnet})")

                # ENG-16: Live-silicon parity checks:
                #  (a) MAX_TAP_DIST p2=1 (official polygon-level active.not_interacting(tap.sized(R)) + well-net isolation)
                #  (b) VIA_ARRAY tight 2-via pair beside a legal 4x4 array MUST NOT false-fire!
                r16 = os.path.join(tmp, "eng_r16")
                os.makedirs(r16, exist_ok=True)
                def _w16(name, edges, net_id):
                    write_edges_bin(os.path.join(r16, f"{name}_edges.bin"), edges, 1, 0, 0, 80000, 80000)
                    with open(os.path.join(r16, f"{name}_nets.bin"), "wb") as nf:
                        nf.write(struct.pack("<8sII", b"IGNT0001", 1, net_id))
                # 53.4 x 60.0 um IO output driver diffusion (well net 7)
                _w16("IOAct", rect_ccw_edges(0, 0, 53400, 60000, 0), 7)
                _w16("IOTapNearSame", rect_ccw_edges(54400, 0, 55400, 1000, 0), 7)
                _w16("IOTapNearDiff", rect_ccw_edges(54400, 0, 55400, 1000, 0), 9)
                _w16("IOTapFarSame",  rect_ccw_edges(74400, 0, 75400, 1000, 0), 7)
                _w16("IOTapInside",   rect_ccw_edges(26000, 29000, 27000, 30000, 0), 7)
                # Legal 4x4 array (220nm contacts, 280nm space = 500nm pitch) + separate 2-contact tight pair (380nm away, 250nm space)
                adj_pair = [(c * 500, r * 500, c * 500 + 220, r * 500 + 220)
                            for r in range(4) for c in range(4)]
                adj_pair += [(2100, 0, 2320, 220), (2100, 470, 2320, 690)]
                write_vias_bin(os.path.join(r16, "AdjPairArr_vias.bin"), adj_pair, 0, 0, 4000, 4000)
                bad_arr = [(c * 470, r * 470, c * 470 + 220, r * 470 + 220)
                           for r in range(4) for c in range(4)]
                write_vias_bin(os.path.join(r16, "BadArr4x4_vias.bin"), bad_arr, 0, 0, 4000, 4000)
                rc_p2_ok, _   = run_eng(["DF.13 MAX_TAP_DIST IOAct IOTapNearSame 20000 1"], r16)
                rc_p2_diff, _ = run_eng(["DF.13 MAX_TAP_DIST IOAct IOTapNearDiff 20000 1"], r16)
                rc_p2_far, _  = run_eng(["DF.13 MAX_TAP_DIST IOAct IOTapFarSame 20000 1"], r16)
                rc_p2_in, _   = run_eng(["DF.13 MAX_TAP_DIST IOAct IOTapInside 20000 1"], r16)
                rc_p0_fail, _ = run_eng(["DF.13 MAX_TAP_DIST IOAct IOTapNearSame 20000 0"], r16)
                rc_va_adj, _  = run_eng(["CO.1_2 VIA_ARRAY AdjPairArr - 220 250:280"], r16)
                rc_va_bad, _  = run_eng(["CO.1_2 VIA_ARRAY BadArr4x4 - 220 250:280"], r16)
                check("ENG-16: TapDist p2=1 IO & ViaArray AdjPair",
                      rc_p2_ok == 0 and rc_p2_diff == 2 and rc_p2_far == 2 and rc_p2_in == 0 and
                      rc_p0_fail == 2 and rc_va_adj == 0 and rc_va_bad == 2,
                      f"(p2ok={rc_p2_ok},diff={rc_p2_diff},far={rc_p2_far},in={rc_p2_in},"
                      f"p0={rc_p0_fail},va_adj={rc_va_adj},va_bad={rc_va_bad})")

                # ENG-17: Round-3 3-Engine Audit Regressions (Claude Opus + Codex + Antigravity — ALL 3 GPU VENDORS!):
                #  (1) WIDE_SPACE long-edge overhang (Claude P0-1 & Codex P0-1 -> rc=2)
                #  (2) WIDE_SPACE short 45-deg chamfer on wide metal (Claude P0-2 -> rc=2)
                #  (3) WIDE_SPACE short edge spanning wide block + narrow stub (Antigravity P0-2 / Claude P1 -> rc=0)
                #  (4) VIA_ARRAY 2nd >=4 run on same Y-row (Claude P0-3 / Codex P0-3 / Antigravity P0-1 -> rc=2)
                #  (5) VIA_ARRAY 90-deg rotated staggered 4x4 array (Codex P0-4 -> rc=2)
                #  (6) MAX_WIDTH 31x31um plate with 900nm 45-deg corner chamfers (Claude P0-5 -> rc=2)
                #  (7) MAX_WIDTH 45-deg diamond R=30010 (Codex P0-2 -> rc=2)
                #  (8) MAX_WIDTH Euclidean disk mode (linf_mode=0) notched 30002 plate (Antigravity P0-3 -> rc=2)
                #  (9) DCF.1a 45-deg diamond R=20010 in irongpu_density (Codex P0-2 -> rc=1)
                # (10) SEPARATION p2=1 partial overlap A=(0,0)-(2000,2000) & B=(1500,0)-(3500,500) (Codex P1-3 -> rc=0)
                # (11) GDS audit shared POWER_RAIL_COR under USER_BLOCK + gf180mcu_fd_io__cor (Codex P0-6 -> rc=2)
                r17 = os.path.join(tmp, "eng_r17"); os.makedirs(r17, exist_ok=True)
                # (1) Claude P0-1 & Codex P0-1 overhang
                p_ovh_c = [(0,0),(12000,0),(12000,-1000),(25000,-1000),(25000,12000),(7000,12000),(7000,2000),(0,2000)]
                write_edges_bin(os.path.join(r17, "WS_OvhC_edges.bin"),
                                poly_edges(p_ovh_c, 0) + rect_ccw_edges(8000, -750, 9000, -250, 1), 2, -2000, -2000, 30000, 15000)
                p_ovh_x = [(0,0),(2000,0),(2000,1000),(14000,1000),(14000,3000),(11000,3000),(11000,12000),(0,12000)]
                write_edges_bin(os.path.join(r17, "WS_OvhX_edges.bin"),
                                poly_edges(p_ovh_x, 0) + rect_ccw_edges(6000, 250, 7000, 750, 1), 2, -2000, -2000, 20000, 15000)
                # (2) Short 45-deg chamfer on wide metal
                p_chm = [(0,0),(17000,0),(20000,3000),(20000,20000),(0,20000)]
                write_edges_bin(os.path.join(r17, "WS_Chm_edges.bin"),
                                poly_edges(p_chm, 0) + rect_ccw_edges(18675, 825, 19175, 1325, 1), 2, -2000, -2000, 25000, 25000)
                # (3) Short edge spanning wide block + narrow stub (neighbor facing narrow stub ONLY -> PASS 0!)
                p_stb_ok = [(0,0),(9000,0),(9000,-1000),(25000,-1000),(25000,12000),(5000,12000),(5000,2000),(0,2000)]
                write_edges_bin(os.path.join(r17, "WS_StbOk_edges.bin"),
                                poly_edges(p_stb_ok, 0) + rect_ccw_edges(500, -750, 1500, -250, 1), 2, -2000, -2000, 30000, 15000)
                # (4) VIA_ARRAY 2 runs per row (left legal + right illegal bridged via row 1 -> FAIL 2!)
                va2r = ([(c * 620, 0, c * 620 + 260, 260) for c in range(4)] +
                        [(2500 + k * 520, 0, 2500 + k * 520 + 260, 260) for k in range(4)] +
                        [(1860, 620, 2120, 880)] +
                        [(2480 + k * 620, r * 620, 2480 + k * 620 + 260, r * 620 + 260) for r in (1, 2, 3) for k in range(4)])
                write_vias_bin(os.path.join(r17, "VA_2Run_vias.bin"), va2r, 0, 0, 6000, 4000)
                # (5) VIA_ARRAY 90-deg rotated staggered 4x4 array (Codex P0-4 -> FAIL 2!)
                va_rot = [(560 * j, 560 * i + 270 * (j % 2), 560 * j + 260, 560 * i + 270 * (j % 2) + 260)
                          for i in range(4) for j in range(4)]
                write_vias_bin(os.path.join(r17, "VA_Rot90_vias.bin"), va_rot, 0, 0, 4000, 4000)
                # (6) MAX_WIDTH 31x31um plate with 900nm 45-deg chamfers at (100000,100000)-(131000,131000)
                mw_chm = [(100900,100000),(130100,100000),(131000,100900),(131000,130100),
                          (130100,131000),(100900,131000),(100000,130100),(100000,100900)]
                write_edges_bin(os.path.join(r17, "MW_Chm_edges.bin"), poly_edges(mw_chm, 0), 1, 0, 0, 140000, 140000)
                # (7) MAX_WIDTH 45-deg diamond R=30010 (attached to narrow tail so bbox center is offset!)
                R_d = 30010
                mw_dia = [(R_d,0),(2*R_d,R_d),(R_d,2*R_d),(0,R_d)]
                write_edges_bin(os.path.join(r17, "MW_Dia_edges.bin"), poly_edges(mw_dia, 0), 1, 0, 0, 70000, 70000)
                # (8) MAX_WIDTH Euclidean disk mode (linf_mode=0) notched 30002x30002 plate
                mw_euc = [(5000,0),(28002,0),(28002,6500),(30002,6500),(30002,23000),(28002,23000),
                          (28002,28002),(25000,28002),(25000,30002),(2000,30002),(2000,22500),(0,22500),
                          (0,7000),(2000,7000),(2000,2000),(5000,2000)]
                write_edges_bin(os.path.join(r17, "MW_Euc_edges.bin"), poly_edges(mw_euc, 0), 1, 0, 0, 35000, 35000)
                # (9) DCF.1a 45-deg diamond R=20010 in irongpu_density
                r17_dens = os.path.join(tmp, "dens_r17_dia"); os.makedirs(r17_dens, exist_ok=True)
                for lname in ("COMP_density", "Poly2_density", "Metal1_density", "Metal2_density",
                              "Metal3_density", "Metal4_density", "Metal5_density"):
                    write_edges_bin(os.path.join(r17_dens, f"{lname}_edges.bin"),
                                    rect_ccw_edges(0, 0, 50000, 100000, 0), 1, 0, 0, 100000, 100000)
                R_dcf = 20010
                write_edges_bin(os.path.join(r17_dens, "DCF1a_unfilled_edges.bin"),
                                poly_edges([(R_dcf,0),(2*R_dcf,R_dcf),(R_dcf,2*R_dcf),(0,R_dcf)], 0), 1, 0, 0, 100000, 100000)
                r17_dbin = os.path.join(args.build_dir, "irongpu_metal" if backend == "metal" else "irongpu_density")
                rc_dcf_dia = subprocess.run(([r17_dbin, "density", r17_dens, "--wafer-space"] if backend == "metal"
                                             else [r17_dbin, r17_dens, str(args.gpu), "--wafer-space"]),
                                            capture_output=True, text=True, timeout=60).returncode
                # (10) SEPARATION p2=1 partial overlap (Codex P1-3 -> PASS 0!)
                write_edges_bin(os.path.join(r17, "SepOvlA_edges.bin"), rect_ccw_edges(0, 0, 2000, 2000, 0), 1, 0, 0, 5000, 5000)
                write_edges_bin(os.path.join(r17, "SepOvlB_edges.bin"), rect_ccw_edges(1500, 0, 3500, 500, 0), 1, 0, 0, 5000, 5000)
                # (11) GDS audit shared POWER_RAIL_COR under BOTH gf180mcu_fd_io__cor AND USER_BLOCK (Codex P0-6 -> FAIL 2!)
                g_sh = os.path.join(tmp, "gds_r17_shared_cor.gds")
                gs = bytearray()
                gs += gds_rec(0x00, 0x02, struct.pack(">H", 600)) + gds_rec(0x01, 0x02, b"\x00" * 24)
                gs += gds_rec(0x02, 0x06, b"TESTLIB") + gds_rec(0x03, 0x05, gds_real8(1e-3) + gds_real8(1e-9))
                # POWER_RAIL_COR with genuine 1nm off-grid vertex (101, 100) on 34/0
                gs += gds_rec(0x05, 0x02, b"\x00" * 24) + gds_rec(0x06, 0x06, b"POWER_RAIL_COR")
                gs += gds_rec(0x08, 0x00) + gds_rec(0x0D, 0x02, struct.pack(">h", 34)) + gds_rec(0x0E, 0x02, struct.pack(">h", 0))
                gs += gds_rec(0x10, 0x03, b"".join(struct.pack(">ii", x, y) for x, y in [(101,100),(500,100),(500,500),(101,500),(101,100)]))
                gs += gds_rec(0x11, 0x00) + gds_rec(0x07, 0x00)
                # gf180mcu_fd_io__cor -> POWER_RAIL_COR
                gs += gds_rec(0x05, 0x02, b"\x00" * 24) + gds_rec(0x06, 0x06, b"gf180mcu_fd_io__cor")
                gs += gds_rec(0x0A, 0x00) + gds_rec(0x12, 0x06, b"POWER_RAIL_COR") + gds_rec(0x10, 0x03, struct.pack(">ii", 0, 0)) + gds_rec(0x11, 0x00)
                gs += gds_rec(0x07, 0x00)
                # USER_BLOCK -> POWER_RAIL_COR
                gs += gds_rec(0x05, 0x02, b"\x00" * 24) + gds_rec(0x06, 0x06, b"USER_BLOCK")
                gs += gds_rec(0x0A, 0x00) + gds_rec(0x12, 0x06, b"POWER_RAIL_COR") + gds_rec(0x10, 0x03, struct.pack(">ii", 1000, 0)) + gds_rec(0x11, 0x00)
                gs += gds_rec(0x07, 0x00)
                # chip_top -> gf180mcu_fd_io__cor + USER_BLOCK + required ws layers (167/5 + slot bbox)
                gs += gds_rec(0x05, 0x02, b"\x00" * 24) + gds_rec(0x06, 0x06, b"chip_top")
                gs += gds_rec(0x0A, 0x00) + gds_rec(0x12, 0x06, b"gf180mcu_fd_io__cor") + gds_rec(0x10, 0x03, struct.pack(">ii", 0, 0)) + gds_rec(0x11, 0x00)
                gs += gds_rec(0x0A, 0x00) + gds_rec(0x12, 0x06, b"USER_BLOCK") + gds_rec(0x10, 0x03, struct.pack(">ii", 0, 0)) + gds_rec(0x11, 0x00)
                gs += gds_rec(0x08, 0x00) + gds_rec(0x0D, 0x02, struct.pack(">h", 167)) + gds_rec(0x0E, 0x02, struct.pack(">h", 5))
                gs += gds_rec(0x10, 0x03, b"".join(struct.pack(">ii", x, y) for x, y in [(0,0),(3932000,0),(3932000,2531000),(0,2531000),(0,0)]))
                gs += gds_rec(0x11, 0x00) + gds_rec(0x07, 0x00) + gds_rec(0x04, 0x00)
                open(g_sh, "wb").write(bytes(gs))
                rc_sh, _ = run_tool(backend, args.build_dir, args.gpu, "gds", [g_sh, "--top", "chip_top", "--slot", "1x0p5", "--wafer-space"])

                rc_ovhc, _ = run_eng(["M1.2b WIDE_SPACE WS_OvhC - 10000 300"], r17)
                rc_ovhx, _ = run_eng(["M1.2b WIDE_SPACE WS_OvhX - 10000 300"], r17)
                rc_chm, _  = run_eng(["M1.2b WIDE_SPACE WS_Chm - 10000 300"], r17)
                rc_stbo, _ = run_eng(["M1.2b WIDE_SPACE WS_StbOk - 10000 300"], r17)
                rc_va2r, _ = run_eng(["V1.1_2 VIA_ARRAY VA_2Run - 260 260:360"], r17)
                rc_var9, _ = run_eng(["V1.1_2 VIA_ARRAY VA_Rot90 - 260 260:360"], r17)
                rc_mwch, _ = run_eng(["MSLOT1.1 MAX_WIDTH MW_Chm - 30000 1"], r17)
                rc_mwdi, _ = run_eng(["MSLOT1.1 MAX_WIDTH MW_Dia - 30000 1"], r17)
                rc_mweu, _ = run_eng(["MW.EUC MAX_WIDTH MW_Euc - 30000 0"], r17)
                rc_sepo, _ = run_eng(["DCF.5 SEPARATION SepOvlA SepOvlB 1500 1"], r17)
                check("ENG-17: R3 Ovh/Chm/Stb/2Run/Rot90/Dia/Euc/ShCor",
                      rc_ovhc == 2 and rc_ovhx == 2 and rc_chm == 2 and rc_stbo == 0 and
                      rc_va2r == 2 and rc_var9 == 2 and rc_mwch == 2 and rc_mwdi == 2 and
                      rc_mweu == 2 and rc_dcf_dia == 1 and rc_sepo == 0 and rc_sh == 2,
                      f"(ovh={rc_ovhc}/{rc_ovhx},chm={rc_chm},stbo={rc_stbo},va={rc_va2r}/{rc_var9},"
                      f"mw={rc_mwch}/{rc_mwdi}/{rc_mweu},dcf={rc_dcf_dia},sepo={rc_sepo},sh={rc_sh})")

            # ---- [40-41] Antenna3D (ALL 3 VENDORS — fail closed if missing!) ----
            a3_bin = os.path.join(args.build_dir, "irongpu_metal" if backend == "metal" else "irongpu_antenna_3d")
            assert os.path.isfile(a3_bin), f"Missing required binary: {a3_bin}"
            if True:
                def run_a3(p):
                    cmd = ([a3_bin, "antenna3d", p] if backend == "metal" else [a3_bin, p, str(args.gpu)])
                    return subprocess.run(cmd, capture_output=True, text=True, timeout=60).returncode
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
                ra = run_a3(p_a)
                # Case B: Same diode linked at stage 4 (Contact/M1) -> lim = 400 + 2200*5 = 11400 -> PASS!
                p_b = os.path.join(tmp, "a3_m1_diode.bin")
                write_a3(p_b, [(0, 0, 0.5, 0.0), (1, 0, 5.0, 0.0), (4, 0, 50.0, 500.0)],
                         [(0, 2, 4), (1, 2, 4)])
                rb = run_a3(p_b)
                # Case C: Via1 area 15.0 um^2 on 0.5 um^2 gate (ratio 30:1 > 20:1) -> MUST FAIL!
                p_c = os.path.join(tmp, "a3_via1.bin")
                write_a3(p_c, [(0, 0, 0.5, 0.0), (4, 0, 2.0, 10.0), (5, 0, 15.0, 0.0)],
                         [(0, 1, 4), (1, 2, 5)])
                rc_v = run_a3(p_c)
                check("ANT3D-1: Floating M1 / M1 Diode / Via1", ra == 2 and rb == 0 and rc_v == 2,
                      f"(floatM1={ra}, m1Diode={rb}, via1={rc_v})")

                # ANT3D-2: Exact 1.19um Metal5 11K thickness (350um perim / 1um^2 -> 416.5 > 400 FAIL) + MIM-B fusetop + OOB + Acausal!
                p_m5 = os.path.join(tmp, "a3_m5_119.bin")
                write_a3(p_m5, [(0, 0, 1.0, 0.0), (12, 0, 10.0, 350.0)], [(0, 1, 12)])
                rc_m5 = run_a3(p_m5)
                p_mim = os.path.join(tmp, "a3_mim_b.bin")
                # MIM-B fusetop (flags=2, area=10 um^2) linked to Via4 (stage 11) + M5 (perim=4000um -> 4000*1.19/10=476 > 400 -> FAIL!)
                write_a3(p_mim, [(0, 2, 10.0, 0.0), (11, 0, 0.1, 0.0), (12, 0, 50.0, 4000.0)], [(0, 1, 11), (1, 2, 12)])
                rc_mim = run_a3(p_mim)
                p_oob = os.path.join(tmp, "a3_oob.bin")
                write_a3(p_oob, [(0, 0, 1.0, 0.0)], [(0, 99, 4)])
                rc_oob = run_a3(p_oob)
                p_ac = os.path.join(tmp, "a3_acausal.bin")
                write_a3(p_ac, [(0, 0, 0.5, 0.0), (1, 0, 5.0, 0.0), (4, 0, 50.0, 500.0), (8, 0, 10.0, 20.0)],
                         [(0, 2, 4), (2, 3, 4), (3, 1, 4)])
                rc_ac = run_a3(p_ac)
                check("ANT3D-2: 1.19um M5, MIM-B, OOB & Acausal",
                      rc_m5 == 2 and rc_mim == 2 and rc_oob == 1 and rc_ac == 1,
                      f"(m5={rc_m5}, mim={rc_mim}, oob={rc_oob}, acausal={rc_ac})")

                # ANT3D-3: Codex exact-integer 64-bit precision check (3,800 Via1 cuts = 256.88 um^2 / 12.843775 um^2 = 20.000350 > 20!)
                p_prec = os.path.join(tmp, "a3_via_prec.bin")
                prec_nodes = [(0, 0, 12.843775, 0.0), (4, 0, 100.0, 200.0)] + [(5, 0, 0.0676, 0.0) for _ in range(3800)]
                prec_links = [(0, 1, 4)] + [(1, 2 + k, 5) for k in range(3800)]
                write_a3(p_prec, prec_nodes, prec_links)
                rc_prec = run_a3(p_prec)
                check("ANT3D-3: Exact u64 3800-Via1 (20.00035)", rc_prec == 2, f"(rc={rc_prec})")

                # ANT3D-4: Round-2 exact 400.0000 boundary (0.108 um^2 LV gate, 80um M1 perim -> PASS!),
                #          unknown metal_top=7 -> rc=1, unknown gate flags=3 -> rc=1!
                p_eq400 = os.path.join(tmp, "a3_eq400.bin")
                write_a3(p_eq400, [(0, 0, 0.108, 0.0), (4, 0, 10.0, 80.0)], [(0, 1, 4)])
                rc_eq400 = run_a3(p_eq400)
                p_badmt = os.path.join(tmp, "a3_badmt.bin")
                with open(p_badmt, "wb") as f:
                    f.write(struct.pack("<8sIII", b"IG3A0001", 1, 0, 7))
                    f.write(struct.pack("<IIdd", 0, 0, 1.0, 0.0))
                rc_badmt = run_a3(p_badmt)
                p_badfl = os.path.join(tmp, "a3_badfl.bin")
                write_a3(p_badfl, [(0, 3, 1.0, 0.0)], [])
                rc_badfl = run_a3(p_badfl)
                check("ANT3D-4: Exact 400.0000 & Strict Header/Flags",
                      rc_eq400 == 0 and rc_badmt == 1 and rc_badfl == 1,
                      f"(eq400={rc_eq400}, badmt={rc_badmt}, badfl={rc_badfl})")

            # ---- [42-48] 100% GPU wafer.space Precheck Extensions (irongpu_gds_id, irongpu_render, Magic Deck, Multi-Deck) ----
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            gds_id_bin = os.path.join(args.build_dir, "irongpu_gds_id")
            render_bin = os.path.join(args.build_dir, "irongpu_render")
            ext_bin    = os.path.join(args.build_dir, "irongpu_extract")
            if backend != "metal" and os.path.isfile(gds_id_bin) and os.path.isfile(ext_bin):
                def _gds_rec(rtype, payload=b""):
                    return struct.pack(">HH", 4 + len(payload), rtype) + payload
                def _gds_str(rtype, s):
                    b = s.encode("ascii")
                    if len(b) % 2: b += b"\x00"
                    return _gds_rec(rtype, b)
                def _gds_box(layer, dtype, x0, y0, x1, y1):
                    xy = struct.pack(">10i", x0, y0, x1, y0, x1, y1, x0, y1, x0, y0)
                    return (_gds_rec(0x0800) + _gds_rec(0x0D02, struct.pack(">h", layer)) +
                            _gds_rec(0x0E02, struct.pack(">h", dtype)) + _gds_rec(0x1003, xy) + _gds_rec(0x1100))
                def _make_cob_gds(path, include_all_cob=True):
                    ts = struct.pack(">12h", 2026, 12, 16, 0, 0, 0, 2026, 12, 16, 0, 0, 0)
                    # IEEE-to-GDS real8 for 1e-3 (user units) and 1e-9 (1 nm DBU)
                    units = bytes.fromhex("3e4189374bc6a7ef3944b82fa09b5a52")
                    out = bytearray()
                    out += _gds_rec(0x0002, struct.pack(">h", 600))
                    out += _gds_rec(0x0102, ts)
                    out += _gds_str(0x0206, "TESTLIB")
                    out += _gds_rec(0x0305, units)
                    cob_cells = [
                        ("gf180mcu_ws_ip__qrcode_id",  142800, 142800,  26000,  26000),
                        ("gf180mcu_ws_ip__shuttle_id", 195500,  59500,  26000, 175600),
                        ("gf180mcu_ws_ip__project_id", 195500,  59500, 175600,  26000),
                        ("gf180mcu_ws_ip__marker",     245000, 245000, 400000, 400000),
                    ]
                    if not include_all_cob:
                        cob_cells = cob_cells[:2]
                    for cn, cw, ch, _, _ in cob_cells:
                        out += _gds_rec(0x0502, ts) + _gds_str(0x0606, cn) + _gds_box(0, 0, 0, 0, cw, ch) + _gds_rec(0x0700)
                    out += _gds_rec(0x0502, ts) + _gds_str(0x0606, "chip_top")
                    out += _gds_box(0, 0, 0, 0, 700000, 700000)
                    for cn, _, _, ox, oy in cob_cells:
                        out += _gds_rec(0x0A00) + _gds_str(0x1206, cn) + _gds_rec(0x1003, struct.pack(">2i", ox, oy)) + _gds_rec(0x1100)
                    out += _gds_rec(0x0700) + _gds_rec(0x0400)
                    open(path, "wb").write(out)

                cob_in  = os.path.join(tmp, "cob_in.gds")
                cob_out = os.path.join(tmp, "cob_out.gds")
                cob_inc = os.path.join(tmp, "cob_incomplete.gds")
                _make_cob_gds(cob_in, True)
                _make_cob_gds(cob_inc, False)

                # ID-1: Stamp 4/4 CoB ID/marker cells -> zero-error GDS audit + 486/486 DRC clean!
                p_id = subprocess.run([gds_id_bin, cob_in, cob_out, "--id", "1A2B3C4D", "--cob"], capture_output=True, text=True, timeout=30)
                cob_ldir = os.path.join(tmp, "cob_layers"); os.makedirs(cob_ldir)
                p_cext = subprocess.run([ext_bin, cob_out, cob_ldir, "--threads", "4", "--quiet"], capture_output=True, text=True, timeout=60)
                full_deck = os.path.join(repo_root, "decks", "gf180mcuD_5lm_11k.deck")
                p_cdrc = subprocess.run([eng_bin, full_deck, cob_ldir, str(args.gpu), "--require-nets"], capture_output=True, text=True, timeout=60)
                check("ID-1: irongpu_gds_id CoB 4/4 + 486 DRC",
                      p_id.returncode == 0 and "Cells Stamped=4/4" in p_id.stdout and p_cext.returncode == 0 and p_cdrc.returncode == 0,
                      f"(id={p_id.returncode}, ext={p_cext.returncode}, drc486={p_cdrc.returncode})")

                # ID-2: Fail-closed on invalid 7-char ID & missing CoB cells!
                p_badlen = subprocess.run([gds_id_bin, cob_in, os.path.join(tmp, "x1.gds"), "--id", "1234567"], capture_output=True, text=True, timeout=30)
                p_badcob = subprocess.run([gds_id_bin, cob_inc, os.path.join(tmp, "x2.gds"), "--id", "1A2B3C4D", "--cob"], capture_output=True, text=True, timeout=30)
                check("ID-2: irongpu_gds_id Fail-Closed ID/CoB",
                      p_badlen.returncode != 0 and p_badcob.returncode == 2,
                      f"(badlen={p_badlen.returncode}, badcob={p_badcob.returncode})")

                # REN-1 & REN-2: GPU SSAA Renderer (wafer-space + falsecolor PNG validity & distinct palettes)
                if os.path.isfile(render_bin):
                    png_ws = os.path.join(tmp, "ren_ws.png")
                    png_fc = os.path.join(tmp, "ren_fc.png")
                    p_r1 = subprocess.run([render_bin, cob_out, png_ws, "--res", "256", "--ssaa", "2", "--mode", "wafer-space", "--gpu", str(args.gpu)], capture_output=True, text=True, timeout=60)
                    p_r2 = subprocess.run([render_bin, cob_out, png_fc, "--res", "256", "--ssaa", "2", "--mode", "falsecolor", "--gpu", str(args.gpu)], capture_output=True, text=True, timeout=60)
                    b1 = open(png_ws, "rb").read() if os.path.isfile(png_ws) else b""
                    b2 = open(png_fc, "rb").read() if os.path.isfile(png_fc) else b""
                    ihdr1 = struct.unpack(">II", b1[16:24]) if len(b1) >= 24 else (0, 0)
                    ihdr2 = struct.unpack(">II", b2[16:24]) if len(b2) >= 24 else (0, 0)
                    check("REN-1: GPU Render wafer-space PNG",
                          p_r1.returncode == 0 and b1[:8] == b"\x89PNG\r\n\x1a\n" and ihdr1 == (256, 256),
                          f"(rc={p_r1.returncode}, dim={ihdr1}, bytes={len(b1)})")
                    check("REN-2: GPU Render falsecolor PNG",
                          p_r2.returncode == 0 and b2[:8] == b"\x89PNG\r\n\x1a\n" and ihdr2 == (256, 256) and b1 != b2,
                          f"(rc={p_r2.returncode}, dim={ihdr2}, diff={b1 != b2})")

                # MAG-1, MAG-2, MDECK-1: Magic 160-rule GPU deck + single-pass --extra-deck VRAM sharing
                mag_deck = os.path.join(repo_root, "decks", "gf180mcuD_magic.deck")
                if os.path.isfile(mag_deck):
                    p_m1 = subprocess.run([eng_bin, mag_deck, cob_ldir, str(args.gpu), "--require-nets"], capture_output=True, text=True, timeout=60)
                    check("MAG-1: Magic 160-Rule Deck Clean Pass", p_m1.returncode == 0 and "160 / 160" in p_m1.stdout, f"(rc={p_m1.returncode})")

                    # Mutate Metal1_noSR_LV width < 230nm -> Magic deck MUST catch M1.1 (rc=2)!
                    mag_bad = os.path.join(tmp, "mag_bad_m1"); os.makedirs(mag_bad)
                    write_edges_bin(os.path.join(mag_bad, "Metal1_noSR_LV_edges.bin"), rect_ccw_edges(0, 0, 150, 2000, 0), 1, 0, 0, 5000, 5000)
                    p_m2 = subprocess.run([eng_bin, mag_deck, mag_bad, str(args.gpu), "--allow-missing-layers"], capture_output=True, text=True, timeout=60)
                    check("MAG-2: Magic Deck Catches M1.1 Violation", p_m2.returncode == 2 and "M1.1" in p_m2.stdout, f"(rc={p_m2.returncode})")

                    # MDECK-1: Single-pass --extra-deck runs BOTH 486 + 160 = 646 rules with 2 DECK_SUMMARY lines!
                    p_md = subprocess.run([eng_bin, full_deck, cob_ldir, str(args.gpu), "--extra-deck", mag_deck, "--threads", "4", "--require-nets"], capture_output=True, text=True, timeout=60)
                    check("MDECK-1: Multi-Deck Shared-VRAM (646 Rules)",
                          p_md.returncode == 0 and "646 / 646" in p_md.stdout and p_md.stdout.count("DECK_SUMMARY:") == 2,
                          f"(rc={p_md.returncode}, summaries={p_md.stdout.count('DECK_SUMMARY:')})")

    print("=" * 78)
    print(f"  RESULT: {passed}/{passed + failed} ADVERSARIAL TESTS PASSED ({backend.upper()})!")
    print("=" * 78)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
