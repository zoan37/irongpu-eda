#!/usr/bin/env python3
"""IronGPU-FPGA-Place: Native GPU 64x64 2D-DCT Electrostatic Placer for Gowin GW2AR-18C!
Replaces `ctx.place()` (85s CPU HeAP+SA) with:
  1. Super-cell clustering (carry chains, ALU+BLOCKER_LUT, paired LUT+DFFs)
  2. `build/irongpu_fpga_place` (64x64 2D-DCT Neumann Electrostatics + WA-HPWL + Nesterov on GPU, ~100ms!)
  3. Exact Gowin CLS/Cluster spiral BEL legalizer (`getClusterPlacement` + `isBelLocationValid`, ~1.5s!)
"""
import collections
import os
import struct
import subprocess
import time

PLACE_IN  = os.environ.get("IRONGPU_FPGA_PL_IN",  "/tmp/fpga_place.igfpl")
PLACE_OUT = os.environ.get("IRONGPU_FPGA_PL_OUT", "/tmp/fpga_place.igfpo")
PLACE_BIN = os.environ.get("IRONGPU_FPGA_PL_BIN", "/home/zoan/irongpu-eda/build/irongpu_fpga_place")
GPU_ID    = os.environ.get("IRONGPU_FPGA_GPU",    "0")


def gpu_place(ctx):
    t0 = time.perf_counter()

    # 1. Index all BELs by (bucket, x, y) for O(1) spiral lookup!
    bels_by_bxy = collections.defaultdict(list)
    bucket_tiles = collections.defaultdict(set)
    valid_bels = set()
    max_x, max_y = 0, 0
    for b in ctx.getBels():
        valid_bels.add(b)
        loc = ctx.getBelLocation(b)
        max_x = max(max_x, loc.x)
        max_y = max(max_y, loc.y)
        bkt = str(ctx.getBelBucketForBel(b))
        bels_by_bxy[(bkt, loc.x, loc.y)].append(b)
        bucket_tiles[bkt].add((loc.x, loc.y))
    grid_w, grid_h = float(max_x + 1), float(max_y + 1)

    # 2. Group cells into super-cells (each cluster = 1 movable super-cell, standalone = 1 super-cell)
    cluster_members = collections.defaultdict(list)
    sc_list = []       # list of (key, root_cell_name, members_list, is_cluster)
    cell_to_sc = {}
    for cname, cell in ctx.cells:
        if cell.cluster:
            cluster_members[cell.cluster].append(cname)
        else:
            sc_id = len(sc_list)
            sc_list.append((cname, cname, [cname], False))
            cell_to_sc[cname] = sc_id
    for cl, members in cluster_members.items():
        root_c = ctx.getClusterRootCell(cl)
        rname = root_c.name if root_c is not None else members[0]
        sc_id = len(sc_list)
        sc_list.append((cl, rname, members, True))
        for m in members:
            cell_to_sc[m] = sc_id

    n_sc = len(sc_list)
    sc_x = [grid_w * 0.5] * n_sc
    sc_y = [grid_h * 0.5] * n_sc
    sc_area = [1.0] * n_sc
    sc_fixed = bytearray(n_sc)

    for i, (key, rname, members, is_cl) in enumerate(sc_list):
        rc = ctx.cells[rname]
        sc_area[i] = float(len(members))
        if rc.bel:
            loc = ctx.getBelLocation(rc.bel)
            sc_x[i] = float(loc.x)
            sc_y[i] = float(loc.y)
            sc_fixed[i] = 1
        else:
            # Deterministic spread around center so initial gradients are non-degenerate
            sc_x[i] = grid_w * 0.5 + (((i * 2654435761) & 1023) / 1024.0 - 0.5) * 6.0
            sc_y[i] = grid_h * 0.5 + ((((i * 2246822519) >> 8) & 1023) / 1024.0 - 0.5) * 6.0

    # 3. Export netlist CSR over super-cells
    net_off, net_cells = [0], []
    for nname, net in ctx.nets:
        if net.driver.cell is None or len(net.users) == 0:
            continue
        if net.driver.cell.type in ("BUFG", "GOWIN_VCC", "GOWIN_GND", "GSR"):
            continue
        pins = []
        seen = set()
        d_sc = cell_to_sc.get(net.driver.cell.name)
        if d_sc is not None:
            seen.add(d_sc)
            pins.append(d_sc)
        for u in net.users:
            if u.cell is not None:
                u_sc = cell_to_sc.get(u.cell.name)
                if u_sc is not None and u_sc not in seen:
                    seen.add(u_sc)
                    pins.append(u_sc)
        if 2 <= len(pins) <= 64:
            net_cells.extend(pins)
            net_off.append(len(net_cells))

    # Build 64x64 base_rho blockage map (IO edges & tiles without LUT4 BELs)
    M = 64
    base_rho = [0.0] * (M * M)
    lut_tiles = bucket_tiles.get(str(ctx.getBelBucketForCellType("LUT4")), set())
    for by in range(M):
        ty = min(max_y, int(by * grid_h / M))
        for bx in range(M):
            tx = min(max_x, int(bx * grid_w / M))
            if (tx, ty) not in lut_tiles:
                base_rho[by * M + bx] = 14.0

    n_nets = len(net_off) - 1
    n_pins = len(net_cells)
    with open(PLACE_IN, "wb") as f:
        f.write(b"IGFPL001")
        f.write(struct.pack("<IIIff", n_sc, n_nets, n_pins, grid_w, grid_h))
        f.write(struct.pack(f"<{n_sc}f", *sc_x))
        f.write(struct.pack(f"<{n_sc}f", *sc_y))
        f.write(struct.pack(f"<{n_sc}f", *sc_area))
        f.write(sc_fixed)
        f.write(struct.pack(f"<{n_nets + 1}I", *net_off))
        if n_pins:
            f.write(struct.pack(f"<{n_pins}I", *net_cells))
        f.write(struct.pack(f"<{M * M}f", *base_rho))

    # 4. Run 64x64 2D-DCT Electrostatic Global Placer on AMD R9700 / NVIDIA GPU (~100 ms!)
    env = os.environ.copy()
    env.setdefault("HIP_VISIBLE_DEVICES", "1")
    t_gpu = time.perf_counter()
    subprocess.run([PLACE_BIN, PLACE_IN, PLACE_OUT, GPU_ID, "260"], env=env, check=True)
    gpu_s = time.perf_counter() - t_gpu

    with open(PLACE_OUT, "rb") as f:
        assert f.read(8) == b"IGFPO001"
        rn = struct.unpack("<I", f.read(4))[0]
        assert rn == n_sc
        gx = struct.unpack(f"<{n_sc}f", f.read(n_sc * 4))
        gy = struct.unpack(f"<{n_sc}f", f.read(n_sc * 4))

    # 5. Legalize onto exact Gowin GW2AR-18C BELs (largest clusters first, then DFFs, then LUTs!)
    t_leg = time.perf_counter()
    # Precompute full-chip Manhattan spiral offsets up to max_x + max_y
    spiral = []
    for r in range(0, max_x + max_y + 1):
        if r == 0:
            spiral.append((0, 0))
        else:
            for dx in range(-r, r + 1):
                dy = r - abs(dx)
                spiral.append((dx, dy))
                if dy != 0:
                    spiral.append((dx, -dy))

    order = [i for i in range(n_sc) if not sc_fixed[i]]
    # Place singletons (BUFG/GSR/VCC/GND) first, then largest clusters, then DFFs, then LUTs
    def prio(i):
        _, rname, members, is_cl = sc_list[i]
        ct = ctx.cells[rname].type
        if ct in ("BUFG", "GSR", "GOWIN_VCC", "GOWIN_GND"):
            return (0, 0)
        if is_cl:
            return (1, -len(members))
        if ct.startswith("DFF"):
            return (2, 0)
        return (3, 0)
    order.sort(key=prio)

    placed_cells = 0
    failed_sc = 0
    pt_inserted = 0

    def needs_pt(cell_obj, bel_name, bound_map=None):
        """Gowin GW2AR-18C hardware rule: DFF{z}.D (XD{z}) ONLY has 1 uphill PIP (LUT{z}/ALU{z}.F -> XD{z})!"""
        if not cell_obj.type.startswith("DFF") or "/DFF" not in bel_name:
            return None
        d_port = cell_obj.ports["D"] if "D" in cell_obj.ports else None
        if d_port is None or d_port.net is None:
            return None
        drv = d_port.net.driver.cell
        tile, z = bel_name.split("/DFF")
        lut_bel = f"{tile}/LUT{z}"
        alu_bel = f"{tile}/ALU{z}"
        if drv is not None:
            drv_bel = bound_map.get(drv.name, drv.bel) if bound_map else drv.bel
            if drv_bel == lut_bel or drv_bel == alu_bel:
                return None
        return lut_bel

    def insert_pt(cell_obj, lut_bel):
        nonlocal pt_inserted
        d_net = cell_obj.ports["D"].net
        pt_name = f"{cell_obj.name}_passthrough_lut$"
        cn_name = f"{cell_obj.name}$conn$D"
        pt = ctx.createCell(pt_name, "LUT4")
        pt.addInput("I3")
        pt.addOutput("F")
        pt.setParam("INIT", "1111111100000000")  # 0xFF00: F = I3
        cn = ctx.createNet(cn_name)
        ctx.disconnectPort(cell_obj.name, "D")
        ctx.connectPort(d_net.name, pt_name, "I3")
        ctx.connectPort(cn_name, pt_name, "F")
        ctx.connectPort(cn_name, cell_obj.name, "D")
        ctx.bindBel(lut_bel, pt, STRENGTH_STRONG)
        pt_inserted += 1

    for i in order:
        cl_key, rname, members, is_cl = sc_list[i]
        rc = ctx.cells[rname]
        if rc.bel:
            continue
        bkt = str(ctx.getBelBucketForCellType(rc.type))
        tx0 = min(max_x, max(0, int(round(gx[i]))))
        ty0 = min(max_y, max(0, int(round(gy[i]))))
        done = False

        if not is_cl:
            for dx, dy in spiral:
                tx, ty = tx0 + dx, ty0 + dy
                if tx < 0 or tx > max_x or ty < 0 or ty > max_y:
                    continue
                blist = bels_by_bxy.get((bkt, tx, ty))
                if not blist:
                    continue
                for b in blist:
                    if not ctx.checkBelAvail(b):
                        continue
                    pt_bel = needs_pt(rc, b)
                    if pt_bel is not None and not ctx.checkBelAvail(pt_bel):
                        continue
                    ctx.bindBel(b, rc, STRENGTH_STRONG)
                    if ctx.isBelLocationValid(b, False):
                        if pt_bel is not None:
                            insert_pt(rc, pt_bel)
                        placed_cells += 1
                        done = True
                        break
                    ctx.unbindBel(b)
                if done:
                    break
        else:
            for dx, dy in spiral:
                tx, ty = tx0 + dx, ty0 + dy
                if tx < 0 or tx > max_x or ty < 0 or ty > max_y:
                    continue
                blist = bels_by_bxy.get((bkt, tx, ty))
                if not blist:
                    continue
                for b in blist:
                    if not ctx.checkBelAvail(b):
                        continue
                    placement = ctx.getClusterPlacement(cl_key, b)
                    if not placement or len(placement) != len(members):
                        continue
                    ok_all = True
                    seen_b = set()
                    bmap = {}
                    for cc, cb in placement:
                        if cb not in valid_bels or cb in seen_b:
                            ok_all = False; break
                        seen_b.add(cb)
                        c_obj = ctx.cells[cc] if isinstance(cc, str) else cc
                        bmap[c_obj.name] = cb
                        if c_obj.bel or not ctx.checkBelAvail(cb):
                            ok_all = False; break
                    if not ok_all:
                        continue
                    # Also verify any DFF in this cluster needing a passthrough LUT has its paired LUT{z} free!
                    pt_reqs = []
                    for cc, cb in placement:
                        c_obj = ctx.cells[cc] if isinstance(cc, str) else cc
                        pb = needs_pt(c_obj, cb, bmap)
                        if pb is not None:
                            if pb in seen_b or not ctx.checkBelAvail(pb):
                                ok_all = False; break
                            seen_b.add(pb)
                            pt_reqs.append((c_obj, pb))
                    if not ok_all:
                        continue
                    bound = []
                    valid = True
                    for cc, cb in placement:
                        c_obj = ctx.cells[cc] if isinstance(cc, str) else cc
                        ctx.bindBel(cb, c_obj, STRENGTH_STRONG)
                        bound.append(cb)
                    for cb in bound:
                        if not ctx.isBelLocationValid(cb, False):
                            valid = False
                            break
                    if valid:
                        for c_obj, pb in pt_reqs:
                            insert_pt(c_obj, pb)
                        placed_cells += len(bound)
                        done = True
                        break
                    for cb in reversed(bound):
                        ctx.unbindBel(cb)
                if done:
                    break
        if not done:
            failed_sc += 1

    # Compute exact legalized HPWL
    hpwl = 0
    for nname, net in ctx.nets:
        if net.driver.cell is None or not net.driver.cell.bel or len(net.users) == 0:
            continue
        if net.driver.cell.type in ("BUFG", "GOWIN_VCC", "GOWIN_GND", "GSR"):
            continue
        dl = ctx.getBelLocation(net.driver.cell.bel)
        x0 = x1 = dl.x; y0 = y1 = dl.y
        for u in net.users:
            if u.cell is not None and u.cell.bel:
                ul = ctx.getBelLocation(u.cell.bel)
                if ul.x < x0: x0 = ul.x
                if ul.x > x1: x1 = ul.x
                if ul.y < y0: y0 = ul.y
                if ul.y > y1: y1 = ul.y
        hpwl += (x1 - x0) + (y1 - y0)

    print(
        f"[IronGPU-FPGA-Place] Placed {placed_cells:,} cells + {pt_inserted:,} passthrough_lut$ ({failed_sc} failed) | "
        f"GPU={gpu_s:.2f}s | Legalize={time.perf_counter()-t_leg:.2f}s | "
        f"Total={time.perf_counter()-t0:.2f}s | Legalized HPWL={hpwl:,} tiles!"
    )
    return failed_sc == 0


if "ctx" in globals():
    ctx.pack()
    # Trigger Gowin prePlace() tile_status init in 0.002s via --placer static (skips 85s CPU HeAP+SA!)
    try:
        ctx.place()
    except Exception:
        pass
    for cname, c in ctx.cells:
        if c.bel and c.type not in ("IBUF", "OBUF"):
            ctx.unbindBel(c.bel)
    gpu_place(ctx)
