#!/usr/bin/env python3
"""
IronGPU-GR (Stage 1) — Exact OpenROAD ODB Extractor for 3D GPU Global Routing.

Runs inside `openroad -python` on any placed/post-CTS `chip_top.odb`, extracting:
  - Exact 16800-DBU G-cell grid (matching OpenROAD FastRoute's 15-track pitch)
  - Exact per-tile 3D track capacities for Metal2 (V), Metal3 (H), Metal4 (V), Metal5 (H)
    with real macro obstructions + PDN specialnet wire blockages + 20% adjustment!
  - All signal & clock nets (>= 2 pins) with exact pin (gx, gy, layer) access coordinates
  - Rectilinear Minimum Spanning Tree (RMST) 2-pin subnets for massively parallel GPU routing

Binary format: IGGR0002
"""
import os
import struct
import sys

import odb


def extract_odb_to_iggr(odb_path: str, out_bin: str, tile_dbu: int = 16800, adjust_pct: float = 20.0):
    db = odb.dbDatabase.create()
    odb.read_db(db, odb_path)
    chip = db.getChip()
    block = chip.getBlock()
    tech = db.getTech()

    die = block.getDieArea()
    die_x0, die_y0, die_x1, die_y1 = die.xMin(), die.yMin(), die.xMax(), die.yMax()
    gx_n = (die_x1 - die_x0 + tile_dbu - 1) // tile_dbu
    gy_n = (die_y1 - die_y0 + tile_dbu - 1) // tile_dbu

    # Layer name -> index (1=Metal1 .. 5=Metal5)
    layer_idx = {}
    layer_pitch = {}
    for lyr in tech.getLayers():
        if lyr.getType() == "ROUTING":
            name = lyr.getName()
            if name.startswith("Metal"):
                try:
                    idx = int(name[5:])
                    layer_idx[name] = idx
                    layer_pitch[idx] = max(1, lyr.getPitch())
                except ValueError:
                    pass

    # Base track capacities per G-cell (with global adjustment, e.g. 20%)
    scale = (100.0 - adjust_pct) / 100.0
    base_cap = {}
    for l in (2, 3, 4, 5):
        p = layer_pitch.get(l, 1120 if l < 5 else 1800)
        base_cap[l] = max(1, int((tile_dbu // p) * scale))

    n_grid = gx_n * gy_n
    cap = {l: bytearray([base_cap[l]] * n_grid) for l in (2, 3, 4, 5)}

    def clamp_gx(x):
        g = (x - die_x0) // tile_dbu
        return 0 if g < 0 else (gx_n - 1 if g >= gx_n else g)

    def clamp_gy(y):
        g = (y - die_y0) // tile_dbu
        return 0 if g < 0 else (gy_n - 1 if g >= gy_n else g)

    # 1. Subtract macro obstructions from per-tile 3D capacity maps
    macro_count = 0
    for inst in block.getInsts():
        master = inst.getMaster()
        if master.getType() not in ("BLOCK", "PAD", "PAD_SPACER", "ENDCAP"):
            continue
        if master.getType() == "BLOCK":
            macro_count += 1
        xform = inst.getTransform()
        for obs in master.getObstructions():
            lyr = obs.getTechLayer()
            if not lyr:
                continue
            li = layer_idx.get(lyr.getName(), 0)
            if li not in cap:
                continue
            p0 = odb.Point(obs.xMin(), obs.yMin())
            p1 = odb.Point(obs.xMax(), obs.yMax())
            xform.apply(p0)
            xform.apply(p1)
            tx0, tx1 = clamp_gx(min(p0.getX(), p1.getX())), clamp_gx(max(p0.getX(), p1.getX()))
            ty0, ty1 = clamp_gy(min(p0.getY(), p1.getY())), clamp_gy(max(p0.getY(), p1.getY()))
            arr = cap[li]
            for gy in range(ty0, ty1 + 1):
                row_off = gy * gx_n
                for gx in range(tx0, tx1 + 1):
                    # Leave 1 emergency track on macro perimeter, 0 deep inside
                    if gx > tx0 and gx < tx1 and gy > ty0 and gy < ty1:
                        arr[row_off + gx] = 0
                    elif arr[row_off + gx] > 2:
                        arr[row_off + gx] = max(1, arr[row_off + gx] // 2)

    # 2. Subtract PDN specialnet stripes (M4/M5/M1 power straps) from per-tile capacities
    for snet in block.getNets():
        if not snet.isSpecial():
            continue
        for swire in snet.getSWires():
            for sbox in swire.getWires():
                if sbox.isVia():
                    continue
                lyr = sbox.getTechLayer()
                if not lyr:
                    continue
                li = layer_idx.get(lyr.getName(), 0)
                if li not in cap:
                    continue
                p = layer_pitch.get(li, 1120)
                tx0, tx1 = clamp_gx(sbox.xMin()), clamp_gx(sbox.xMax())
                ty0, ty1 = clamp_gy(sbox.yMin()), clamp_gy(sbox.yMax())
                # Vertical layer (M2/M4): horizontal width consumes tracks; Horizontal (M3/M5): vertical height consumes tracks
                if li in (2, 4):
                    used = max(1, (sbox.xMax() - sbox.xMin() + p - 1) // p)
                else:
                    used = max(1, (sbox.yMax() - sbox.yMin() + p - 1) // p)
                arr = cap[li]
                for gy in range(ty0, ty1 + 1):
                    row_off = gy * gx_n
                    for gx in range(tx0, tx1 + 1):
                        v = arr[row_off + gx] - used
                        arr[row_off + gx] = 0 if v < 0 else v

    # 3. Extract every routable signal/clock net (>= 2 pins)
    net_names = []
    net_meta = []   # (pin_off, pin_cnt, edge_off, edge_cnt)
    all_pins = []   # (gx, gy, layer_idx)
    all_edges = []  # (net_id, x0, y0, x1, y1)

    # Cache master mterm -> default pin layer
    mterm_layer_cache = {}

    def get_mterm_layer(mterm):
        key = mterm.getId()
        if key in mterm_layer_cache:
            return mterm_layer_cache[key]
        best = 0
        for mpin in mterm.getMPins():
            for geom in mpin.getGeometry():
                lyr = geom.getTechLayer()
                if lyr and lyr.getName() in layer_idx:
                    best = layer_idx[lyr.getName()]
                    break
            if best:
                break
        if best == 0:
            best = 1
        mterm_layer_cache[key] = best
        return best

    for net in block.getNets():
        if net.isSpecial():
            continue
        sig = net.getSigType()
        if sig in ("POWER", "GROUND"):
            continue

        pins_raw = []  # (gx, gy, layer)
        for bterm in net.getBTerms():
            for bpin in bterm.getBPins():
                for box in bpin.getBoxes():
                    lyr = box.getTechLayer()
                    li = layer_idx.get(lyr.getName(), 2) if lyr else 2
                    cx = (box.xMin() + box.xMax()) // 2
                    cy = (box.yMin() + box.yMax()) // 2
                    pins_raw.append((clamp_gx(cx), clamp_gy(cy), li))
                    break
                break

        for iterm in net.getITerms():
            ok, x, y = iterm.getAvgXY()
            if not ok:
                bb = iterm.getInst().getBBox()
                x = (bb.xMin() + bb.xMax()) // 2
                y = (bb.yMin() + bb.yMax()) // 2
            li = get_mterm_layer(iterm.getMTerm())
            pins_raw.append((clamp_gx(x), clamp_gy(y), li))

        if len(pins_raw) < 2:
            continue

        # Deduplicate exact (gx, gy, layer) pins while preserving all unique pin locations
        uniq_pins = list(dict.fromkeys(pins_raw))
        # Unique 2D tile coordinates for RMST
        pts_2d = list(dict.fromkeys((p[0], p[1]) for p in uniq_pins))

        net_id = len(net_names)
        net_names.append(net.getName().encode("utf-8"))
        pin_off = len(all_pins)
        all_pins.extend(uniq_pins)
        pin_cnt = len(uniq_pins)

        edge_off = len(all_edges)
        n = len(pts_2d)
        if n == 2:
            all_edges.append((net_id, pts_2d[0][0], pts_2d[0][1], pts_2d[1][0], pts_2d[1][1]))
        elif n > 2:
            # Prim's RMST
            used = [False] * n
            dist = [10**9] * n
            par = [-1] * n
            dist[0] = 0
            for _ in range(n):
                u = -1
                best = 10**9
                for i in range(n):
                    if not used[i] and dist[i] < best:
                        best = dist[i]
                        u = i
                used[u] = True
                if par[u] != -1:
                    p0, p1 = pts_2d[par[u]], pts_2d[u]
                    all_edges.append((net_id, p0[0], p0[1], p1[0], p1[1]))
                ux, uy = pts_2d[u]
                for v in range(n):
                    if not used[v]:
                        d = abs(pts_2d[v][0] - ux) + abs(pts_2d[v][1] - uy)
                        if d < dist[v]:
                            dist[v] = d
                            par[v] = u
        edge_cnt = len(all_edges) - edge_off
        net_meta.append((pin_off, pin_cnt, edge_off, edge_cnt))

    # Serialize binary IGGR0002
    name_blob = b"\0".join(net_names) + b"\0"
    with open(out_bin, "wb") as f:
        f.write(b"IGGR0002")
        f.write(struct.pack(
            "<IIIIIIIIIIII",
            gx_n, gy_n, tile_dbu, die_x0, die_y0, die_x1, die_y1,
            len(net_names), len(all_pins), len(all_edges), len(name_blob),
            base_cap[2] | (base_cap[3] << 8) | (base_cap[4] << 16) | (base_cap[5] << 24),
        ))
        for l in (2, 3, 4, 5):
            f.write(cap[l])
        # Net metadata (16 bytes per net)
        buf = bytearray(len(net_meta) * 16)
        for i, (po, pc, eo, ec) in enumerate(net_meta):
            struct.pack_into("<IIII", buf, i * 16, po, pc, eo, ec)
        f.write(buf)
        # Pins (6 bytes per pin: u16 gx, u16 gy, u16 layer)
        pbuf = bytearray(len(all_pins) * 6)
        for i, (gx, gy, li) in enumerate(all_pins):
            struct.pack_into("<HHH", pbuf, i * 6, gx, gy, li)
        f.write(pbuf)
        # Edges (12 bytes per edge: u32 net_id, u16 x0, u16 y0, u16 x1, u16 y1)
        ebuf = bytearray(len(all_edges) * 12)
        for i, (nid, x0, y0, x1, y1) in enumerate(all_edges):
            struct.pack_into("<IHHHH", ebuf, i * 12, nid, x0, y0, x1, y1)
        f.write(ebuf)
        f.write(name_blob)

    print(
        f"[IronGPU-GR Extract] {odb_path} -> {out_bin}\n"
        f"  Grid: {gx_n}x{gy_n} tiles ({tile_dbu} DBU), Macros: {macro_count}\n"
        f"  Base track caps/tile: M2(V)={base_cap[2]} M3(H)={base_cap[3]} M4(V)={base_cap[4]} M5(H)={base_cap[5]}\n"
        f"  Nets: {len(net_names)} | Pins: {len(all_pins)} | 2-pin RMST edges: {len(all_edges)}"
    )


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: openroad -python extract_openroad_grt.py <chip_top.odb> <out.iggr>")
        sys.exit(1)
    extract_odb_to_iggr(sys.argv[1], sys.argv[2])
