#!/usr/bin/env python3
"""
IronGPU-DRT v2 Real-Silicon Physical Extractor (OpenROAD ODB + Guide -> IGDRT001)
=================================================================================
Extracts exact GF180MCU physical routing grids, real pin access points (ITerms &
BTerms), bloated PDN/macro/cell obstacles, and global-route guide corridors from
any OpenROAD `.odb` + `.guide` into a compact binary `design.igdrt` for full-chip
3D physical-track GPU detailed routing in `signoff/irongpu_drt_v2.hip`.

Usage:
    openroad -python -exit extractors/extract_openroad_drt.py \
        <chip_top.odb> <route.guide> <out.igdrt>
"""

import os
import struct
import sys
import time
import odb


def extract_drt(odb_path: str, guide_path: str, out_path: str, wait_marker: str = None, db=None):
    t0 = time.time()
    if db is None:
        db = odb.dbDatabase.create()
        odb.read_db(db, odb_path)
    tech = db.getTech()
    block = db.getChip().getBlock()
    da = block.getDieArea()

    # Auto-detect PDK: GF180MCU (Metal1..5) vs SKY130B (li1 + met1..5)
    is_sky130 = tech.findLayer("met2") is not None
    layer_names = ["", "met1", "met2", "met3", "met4", "met5"] if is_sky130 else ["", "Metal1", "Metal2", "Metal3", "Metal4", "Metal5"]
    layer_idx = {name: i for i, name in enumerate(layer_names) if i > 0}
    if is_sky130:
        # SKY130B stdcell pins live on li1 (accessed on met1 via mcon)
        layer_idx["li1"] = 1

    tg_m2 = block.findTrackGrid(tech.findLayer(layer_names[2]))
    x0, nx, pitch_x = tg_m2.getGridPatternX(0)
    y0, ny, pitch_y = tg_m2.getGridPatternY(0)
    # On SKY130B, met2 X pitch (460 DBU) != met2/met1 Y pitch (340 DBU); support both cleanly!
    tg_m3 = block.findTrackGrid(tech.findLayer(layer_names[3]))
    if is_sky130 and tg_m3 is not None and tg_m3.getNumGridPatternsY() > 0:
        y0, ny, pitch_y = tg_m3.getGridPatternY(0)

    tg_m5 = block.findTrackGrid(tech.findLayer(layer_names[5]))
    m5_y0, m5_ny, m5_pitch = tg_m5.getGridPatternY(0)

    layer_width = {}
    layer_spc = {}
    for i in range(1, 6):
        l = tech.findLayer(layer_names[i])
        layer_width[i] = l.getWidth()
        layer_spc[i] = l.getSpacing()

    def to_tx_lo(x_dbu: int) -> int:
        # Lowest track index whose center >= x_dbu
        v = (x_dbu - x0 + pitch_x - 1) // pitch_x
        return 0 if v < 0 else (nx - 1 if v >= nx else v)

    def to_tx_hi(x_dbu: int) -> int:
        # Highest track index whose center <= x_dbu
        v = (x_dbu - x0) // pitch_x
        return 0 if v < 0 else (nx - 1 if v >= nx else v)

    def to_ty_lo(y_dbu: int) -> int:
        v = (y_dbu - y0 + pitch_y - 1) // pitch_y
        return 0 if v < 0 else (ny - 1 if v >= ny else v)

    def to_ty_hi(y_dbu: int) -> int:
        v = (y_dbu - y0) // pitch_y
        return 0 if v < 0 else (ny - 1 if v >= ny else v)

    def nearest_tx(x_dbu: int) -> int:
        v = (x_dbu - x0 + pitch_x // 2) // pitch_x
        return 0 if v < 0 else (nx - 1 if v >= nx else v)

    def nearest_ty(y_dbu: int) -> int:
        v = (y_dbu - y0 + pitch_y // 2) // pitch_y
        return 0 if v < 0 else (ny - 1 if v >= ny else v)

    # 1. Collect physical obstacles (bloated by wire_half_width + spacing so any unblocked track is DRC-clean!)
    # Format: (tx0, ty0, tx1, ty1, layer) inclusive track bounds
    obs_rects = []

    def add_obs_box(li: int, bx0: int, by0: int, bx1: int, by1: int, extra_margin: int = 0):
        # Conservative bloat: half-width of wire + min spacing (+ optional wide-metal spacing margin)
        w_box = min(bx1 - bx0, by1 - by0)
        spc = layer_spc[li]
        if is_sky130:
            # SKY130B wide-metal spacing (> 3 um = 3000 DBU -> 280/400 nm)
            if w_box > 3000 and spc < (400 if li >= 3 else 280):
                spc = 400 if li >= 3 else 280
        else:
            # GF180MCU wide-metal spacing (> 10 um = 20000 DBU -> 600 nm = 1200 DBU)
            if w_box > 20000 and spc < 1200:
                spc = 1200
        bloat = (layer_width[li] // 2) + spc + extra_margin
        # Any track center inside (bx0 - bloat, bx1 + bloat) violates spacing!
        tx0 = to_tx_lo(bx0 - bloat + 1)
        tx1 = to_tx_hi(bx1 + bloat - 1)
        ty0 = to_ty_lo(by0 - bloat + 1)
        ty1 = to_ty_hi(by1 + bloat - 1)
        if tx0 <= tx1 and ty0 <= ty1:
            obs_rects.append((tx0, ty0, tx1, ty1, li))

    # 1a. Block-level routing obstructions
    for obs in block.getObstructions():
        b = obs.getBBox()
        lyr = b.getTechLayer()
        if lyr and lyr.getName() in layer_idx:
            add_obs_box(layer_idx[lyr.getName()], b.xMin(), b.yMin(), b.xMax(), b.yMax())

    # 1b. PDN specialnets (VDD/VSS straps + vias!)
    pdn_box_cnt = 0
    for snet in block.getNets():
        if not snet.isSpecial():
            continue
        for swire in snet.getSWires():
            for sbox in swire.getWires():
                if sbox.isVia():
                    tv = sbox.getTechVia()
                    if tv:
                        vx, vy = sbox.getViaXY()
                        for vb in tv.getBoxes():
                            lyr = vb.getTechLayer()
                            if lyr and lyr.getName() in layer_idx:
                                add_obs_box(
                                    layer_idx[lyr.getName()],
                                    vx + vb.xMin(), vy + vb.yMin(),
                                    vx + vb.xMax(), vy + vb.yMax(),
                                )
                    continue
                lyr = sbox.getTechLayer()
                if lyr and lyr.getName() in layer_idx:
                    add_obs_box(
                        layer_idx[lyr.getName()],
                        sbox.xMin(), sbox.yMin(), sbox.xMax(), sbox.yMax(),
                    )
                    pdn_box_cnt += 1

    # 1c. Macro / Pad / Endcap / Core cell obstructions
    # Cache master obstructions in local coords
    master_obs_cache = {}
    for inst in block.getInsts():
        master = inst.getMaster()
        mid = master.getId()
        mtype = master.getType()
        if mid not in master_obs_cache:
            olist = []
            for obs in master.getObstructions():
                lyr = obs.getTechLayer()
                if lyr and lyr.getName() in layer_idx:
                    li = layer_idx[lyr.getName()]
                    # For CORE cells, only M2+ obstructions block inter-cell routing
                    if mtype == "CORE" and li == 1:
                        continue
                    olist.append((li, obs.xMin(), obs.yMin(), obs.xMax(), obs.yMax()))
            master_obs_cache[mid] = olist
        olist = master_obs_cache[mid]
        if not olist:
            continue
        xform = inst.getTransform()
        for li, ox0, oy0, ox1, oy1 in olist:
            p0 = odb.Point(ox0, oy0)
            p1 = odb.Point(ox1, oy1)
            xform.apply(p0)
            xform.apply(p1)
            ax0, ax1 = (p0.getX(), p1.getX()) if p0.getX() <= p1.getX() else (p1.getX(), p0.getX())
            ay0, ay1 = (p0.getY(), p1.getY()) if p0.getY() <= p1.getY() else (p1.getY(), p0.getY())
            add_obs_box(li, ax0, ay0, ax1, ay1)

    # 2. Extract every routable net and exact real on-grid pin access points!
    # Cache master mterm pin boxes in local coords
    mterm_boxes_cache = {}

    def get_mterm_local_boxes(mterm):
        tid = mterm.getId()
        if tid in mterm_boxes_cache:
            return mterm_boxes_cache[tid]
        boxes = []
        for mpin in mterm.getMPins():
            for geom in mpin.getGeometry():
                lyr = geom.getTechLayer()
                if lyr and lyr.getName() in layer_idx:
                    boxes.append((layer_idx[lyr.getName()], geom.xMin(), geom.yMin(), geom.xMax(), geom.yMax()))
        mterm_boxes_cache[tid] = boxes
        return boxes

    net_name_to_id = {}
    net_names = []
    # Each net has pins; each pin has 1 primary (tx, ty, layer, exact_x_dbu, exact_y_dbu)
    # stored as: (net_id, tx, ty, layer, px_dbu, py_dbu)
    net_pin_off_cnt = []
    all_pins = []

    # Cache fast integer placement geometry per instance (avoids ~2M SWIG odb.Point allocs!)
    inst_geom_cache = {}
    master_dim_cache = {}

    def get_inst_geom(inst):
        iid = inst.getId()
        g = inst_geom_cache.get(iid)
        if g is not None:
            return g
        m = inst.getMaster()
        mid = m.getId()
        md = master_dim_cache.get(mid)
        if md is None:
            ox_m, oy_m = m.getOrigin()
            md = (m.getWidth(), m.getHeight(), ox_m == 0 and oy_m == 0)
            master_dim_cache[mid] = md
        mw, mh, zero_orig = md
        ori = inst.getOrient()
        if zero_orig and ori in ("R0", "MY", "MX", "R180"):
            lx, ly = inst.getLocation()
            ocode = 0 if ori == "R0" else (1 if ori == "MY" else (2 if ori == "MX" else 3))
            g = (ocode, lx, ly, mw, mh, None)
        else:
            g = (-1, 0, 0, 0, 0, inst.getTransform())
        inst_geom_cache[iid] = g
        return g

    # ITerms (standard-cell & macro instance pins)
    for net in block.getNets():
        if net.isSpecial():
            continue
        if net.getSigType() in ("POWER", "GROUND"):
            continue

        pins_for_net = []

        # BTerms (top-level IO pins)
        for bterm in net.getBTerms():
            picked = None
            for bpin in bterm.getBPins():
                for box in bpin.getBoxes():
                    lyr = box.getTechLayer()
                    if lyr and lyr.getName() in layer_idx:
                        li = layer_idx[lyr.getName()]
                        cx = (box.xMin() + box.xMax()) // 2
                        cy = (box.yMin() + box.yMax()) // 2
                        tx = nearest_tx(cx)
                        ty = nearest_ty(cy)
                        tx_lo, tx_hi = to_tx_lo(box.xMin()), to_tx_hi(box.xMax())
                        ty_lo, ty_hi = to_ty_lo(box.yMin()), to_ty_hi(box.yMax())
                        if tx_lo <= tx_hi:
                            tx = (tx_lo + tx_hi) // 2
                        if ty_lo <= ty_hi:
                            ty = (ty_lo + ty_hi) // 2
                        picked = (tx, ty, li, cx, cy)
                        break
                if picked:
                    break
            if picked:
                pins_for_net.append(picked)

        # ITerms (standard-cell & macro instance pins) — pure-integer fast transform!
        for iterm in net.getITerms():
            inst = iterm.getInst()
            ocode, lx, ly, mw, mh, xform = get_inst_geom(inst)
            lboxes = get_mterm_local_boxes(iterm.getMTerm())
            best_ap = None
            best_score = -10**9
            for li, bx0, by0, bx1, by1 in lboxes:
                if ocode == 0:
                    ax0, ax1, ay0, ay1 = lx + bx0, lx + bx1, ly + by0, ly + by1
                elif ocode == 1:
                    ax0, ax1, ay0, ay1 = lx + mw - bx1, lx + mw - bx0, ly + by0, ly + by1
                elif ocode == 2:
                    ax0, ax1, ay0, ay1 = lx + bx0, lx + bx1, ly + mh - by1, ly + mh - by0
                elif ocode == 3:
                    ax0, ax1, ay0, ay1 = lx + mw - bx1, lx + mw - bx0, ly + mh - by1, ly + mh - by0
                else:
                    p0 = odb.Point(bx0, by0)
                    p1 = odb.Point(bx1, by1)
                    xform.apply(p0)
                    xform.apply(p1)
                    ax0, ax1 = (p0.getX(), p1.getX()) if p0.getX() <= p1.getX() else (p1.getX(), p0.getX())
                    ay0, ay1 = (p0.getY(), p1.getY()) if p0.getY() <= p1.getY() else (p1.getY(), p0.getY())
                cx = (ax0 + ax1) >> 1
                cy = (ay0 + ay1) >> 1
                tx_lo = (ax0 - x0 + pitch_x - 1) // pitch_x
                if tx_lo < 0: tx_lo = 0
                elif tx_lo >= nx: tx_lo = nx - 1
                tx_hi = (ax1 - x0) // pitch_x
                if tx_hi < 0: tx_hi = 0
                elif tx_hi >= nx: tx_hi = nx - 1
                ty_lo = (ay0 - y0 + pitch_y - 1) // pitch_y
                if ty_lo < 0: ty_lo = 0
                elif ty_lo >= ny: ty_lo = ny - 1
                ty_hi = (ay1 - y0) // pitch_y
                if ty_hi < 0: ty_hi = 0
                elif ty_hi >= ny: ty_hi = ny - 1
                on_x = tx_lo <= tx_hi
                on_y = ty_lo <= ty_hi
                if on_x:
                    tx = (tx_lo + tx_hi) >> 1
                else:
                    tx = (cx - x0 + (pitch_x >> 1)) // pitch_x
                    if tx < 0: tx = 0
                    elif tx >= nx: tx = nx - 1
                if on_y:
                    ty = (ty_lo + ty_hi) >> 1
                else:
                    ty = (cy - y0 + (pitch_y >> 1)) // pitch_y
                    if ty < 0: ty = 0
                    elif ty >= ny: ty = ny - 1
                score = (1000 if on_x else 0) + (1000 if on_y else 0) + li * 50 + min(500, (ax1 - ax0) // 10)
                if score > best_score:
                    gx_dbu = x0 + tx * pitch_x
                    gy_dbu = y0 + ty * pitch_y
                    px = ax0 if gx_dbu < ax0 else (ax1 if gx_dbu > ax1 else gx_dbu)
                    py = ay0 if gy_dbu < ay0 else (ay1 if gy_dbu > ay1 else gy_dbu)
                    best_score = score
                    best_ap = (tx, ty, li, px, py)
            if best_ap is not None:
                pins_for_net.append(best_ap)

        if len(pins_for_net) < 2:
            continue

        nid = len(net_names)
        name = net.getName()
        net_name_to_id[name] = nid
        net_names.append(name.encode("utf-8"))
        poff = len(all_pins)
        for tx, ty, li, px, py in pins_for_net:
            all_pins.append((nid, tx, ty, li, px, py))
        net_pin_off_cnt.append((poff, len(pins_for_net)))

    # 3. Parse global-route `.guide` file and map guide boxes to physical track coords!
    #    (Skipped cleanly when guide_path is "none"/"-" and DRT consumes binary `--guide-bin` directly!)
    guide_boxes = []  # (net_id, tx0, ty0, tx1, ty1, layer)
    net_guide_lists = [[] for _ in range(len(net_names))]
    skip_guide = (not guide_path) or (guide_path in ("none", "-"))
    if not skip_guide:
        if wait_marker:
            t_w0 = time.time()
            while not os.path.exists(wait_marker):
                time.sleep(0.05)
            if time.time() - t_w0 > 0.1:
                print(f"  [Overlap] ODB+Pins+Obs extracted in {t_w0 - t0:.2f}s; waited {time.time() - t_w0:.2f}s for GRT guide", flush=True)
        cur_nid = -1
        in_block = False
        with open(guide_path, "r") as gf:
            for line in gf:
                s = line.strip()
                if not s:
                    continue
                if s == "(":
                    in_block = True
                    continue
                if s == ")":
                    in_block = False
                    cur_nid = -1
                    continue
                if not in_block:
                    cur_nid = net_name_to_id.get(s, -1)
                elif cur_nid >= 0:
                    parts = s.split()
                    if len(parts) == 5:
                        li = layer_idx.get(parts[4], 0)
                        if li >= 1:
                            gx0, gy0, gx1, gy1 = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
                            tx0 = to_tx_lo(gx0)
                            ty0 = to_ty_lo(gy0)
                            tx1 = to_tx_hi(gx1)
                            ty1 = to_ty_hi(gy1)
                            if tx0 > tx1:
                                tx0 = tx1 = nearest_tx((gx0 + gx1) // 2)
                            if ty0 > ty1:
                                ty0 = ty1 = nearest_ty((gy0 + gy1) // 2)
                            net_guide_lists[cur_nid].append((tx0, ty0, tx1, ty1, li))

    net_guide_off_cnt = []
    for nid, glist in enumerate(net_guide_lists):
        goff = len(guide_boxes)
        for tx0, ty0, tx1, ty1, li in glist:
            guide_boxes.append((nid, tx0, ty0, tx1, ty1, li))
        net_guide_off_cnt.append((goff, len(glist)))

    # 4. Write binary IGDRT001 (square pitch) or IGDRT002 (explicit pitch_x + pitch_y for sky130B)
    name_blob = b"\0".join(net_names) + b"\0"
    with open(out_path, "wb") as f:
        if pitch_x == pitch_y:
            f.write(b"IGDRT001")
            f.write(struct.pack(
                "<IIIIIIIIIIIIIIII",
                nx, ny, x0, y0, pitch_x,
                m5_y0, m5_ny, m5_pitch,
                da.xMin(), da.yMin(), da.xMax(), da.yMax(),
                len(net_names), len(all_pins), len(obs_rects), len(guide_boxes),
            ))
            f.write(struct.pack("<I", len(name_blob)))
        else:
            f.write(b"IGDRT002")
            f.write(struct.pack(
                "<IIIIIIIIIIIIIIIIII",
                nx, ny, x0, y0, pitch_x,
                m5_y0, m5_ny, m5_pitch,
                da.xMin(), da.yMin(), da.xMax(), da.yMax(),
                len(net_names), len(all_pins), len(obs_rects), len(guide_boxes),
                len(name_blob), pitch_y,
            ))

        # Net table: (pin_off, pin_cnt, guide_off, guide_cnt) = 16 B/net
        nbuf = bytearray(len(net_names) * 16)
        for i in range(len(net_names)):
            po, pc = net_pin_off_cnt[i]
            go, gc = net_guide_off_cnt[i]
            struct.pack_into("<IIII", nbuf, i * 16, po, pc, go, gc)
        f.write(nbuf)

        # Pins: (net_id u32, tx u16, ty u16, layer u8, pad u8, pad2 u16, px_dbu i32, py_dbu i32) = 20 B/pin
        pbuf = bytearray(len(all_pins) * 20)
        for i, (nid, tx, ty, li, px, py) in enumerate(all_pins):
            struct.pack_into("<IHHBBHii", pbuf, i * 20, nid, tx, ty, li, 0, 0, px, py)
        f.write(pbuf)

        # Obstacles: (tx0 u16, ty0 u16, tx1 u16, ty1 u16, layer u8, pad u8, pad2 u16) = 12 B/obs
        obuf = bytearray(len(obs_rects) * 12)
        for i, (tx0, ty0, tx1, ty1, li) in enumerate(obs_rects):
            struct.pack_into("<HHHHBBH", obuf, i * 12, tx0, ty0, tx1, ty1, li, 0, 0)
        f.write(obuf)

        # Guide boxes: (net_id u32, tx0 u16, ty0 u16, tx1 u16, ty1 u16, layer u8, pad u8, pad2 u16) = 16 B/box
        gbuf = bytearray(len(guide_boxes) * 16)
        for i, (nid, tx0, ty0, tx1, ty1, li) in enumerate(guide_boxes):
            struct.pack_into("<IHHHHBBH", gbuf, i * 16, nid, tx0, ty0, tx1, ty1, li, 0, 0)
        f.write(gbuf)

        f.write(name_blob)

    dt = time.time() - t0
    print(
        f"[IronGPU-DRT v2 Extract] {odb_path} + {guide_path} -> {out_path} ({dt:.2f} s, PDK={'sky130B' if is_sky130 else 'gf180mcu'})\n"
        f"  Track Grid: {nx}x{ny} (origin={x0},{y0}, pitch={pitch_x}x{pitch_y} DBU | M5 y0={m5_y0} p={m5_pitch})\n"
        f"  Nets: {len(net_names)} | Real Pins: {len(all_pins)} | Obstacles: {len(obs_rects)} (PDN={pdn_box_cnt}) | Guides: {len(guide_boxes)}"
    )


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: openroad -python -exit extract_openroad_drt.py <chip.odb> <route.guide> <out.igdrt> [--wait-guide <marker>]")
        sys.exit(1)
    wait_m = None
    if "--wait-guide" in sys.argv[4:]:
        wait_m = sys.argv[4:][sys.argv[4:].index("--wait-guide") + 1]
    extract_drt(sys.argv[1], sys.argv[2], sys.argv[3], wait_m)
