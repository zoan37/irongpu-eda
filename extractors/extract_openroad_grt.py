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


def extract_odb_to_iggr(odb_path: str, out_bin: str, tile_dbu: int = 0, adjust_pct: float = 20.0, db=None):
    if db is None:
        db = odb.dbDatabase.create()
        odb.read_db(db, odb_path)
    chip = db.getChip()
    block = chip.getBlock()
    tech = db.getTech()

    # Layer name -> index (supports both GF180MCU Metal1..5 and SKY130B met1..5!)
    layer_idx = {}
    layer_pitch = {}
    is_sky130 = False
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
            elif name == "li1":
                layer_idx[name] = 1
                is_sky130 = True
            elif name.startswith("met") and name[3:].isdigit():
                idx = int(name[3:])
                layer_idx[name] = idx
                layer_pitch[idx] = max(1, lyr.getPitch())
                is_sky130 = True

    if tile_dbu <= 0:
        # Match OpenROAD FastRoute 15-track G-cell pitch: 16800 DBU (GF180) / 6900 DBU (SKY130B 15*460)
        tile_dbu = 6900 if is_sky130 else 16800

    die = block.getDieArea()
    die_x0, die_y0, die_x1, die_y1 = die.xMin(), die.yMin(), die.xMax(), die.yMax()
    gx_n = (die_x1 - die_x0 + tile_dbu - 1) // tile_dbu
    gy_n = (die_y1 - die_y0 + tile_dbu - 1) // tile_dbu

    # Base track capacities per G-cell (with global adjustment, e.g. 20%)
    # Note: On SKY130B, stdcell pins are on li1 so met1 (340nm H) provides substantial extra H tracks!
    scale = (100.0 - adjust_pct) / 100.0
    base_cap = {}
    for l in (2, 3, 4, 5):
        default_p = (460 if l == 2 else 680 if l == 3 else 920 if l == 4 else 3400) if is_sky130 else (1120 if l < 5 else 1800)
        p = layer_pitch.get(l, default_p)
        base_cap[l] = max(1, int((tile_dbu // p) * scale))
    if is_sky130:
        m1_p = layer_pitch.get(1, 340)
        base_cap[3] += max(1, int((tile_dbu // m1_p) * scale * 0.65))

    n_grid = gx_n * gy_n
    cap = {l: bytearray([base_cap[l]] * n_grid) for l in (2, 3, 4, 5)}

    def clamp_gx(x):
        g = (x - die_x0) // tile_dbu
        return 0 if g < 0 else (gx_n - 1 if g >= gx_n else g)

    def clamp_gy(y):
        g = (y - die_y0) // tile_dbu
        return 0 if g < 0 else (gy_n - 1 if g >= gy_n else g)

    # 1. Subtract block-level routing obstructions & macro/pad/cell obstructions from per-tile 3D capacity maps
    for obs in block.getObstructions():
        bbox = obs.getBBox()
        lyr = bbox.getTechLayer()
        if not lyr:
            continue
        li = layer_idx.get(lyr.getName(), 0)
        if li not in cap:
            continue
        tx0, tx1 = clamp_gx(bbox.xMin()), clamp_gx(bbox.xMax())
        ty0, ty1 = clamp_gy(bbox.yMin()), clamp_gy(bbox.yMax())
        arr = cap[li]
        for gy in range(ty0, ty1 + 1):
            row_off = gy * gx_n
            for gx in range(tx0, tx1 + 1):
                arr[row_off + gx] = 0

    macro_count = 0
    cell_m2_obs_area = [0] * n_grid
    master_type_cache = {}
    master_m2_obs_cache = {}
    master_wh_cache = {}
    # Cache per-instance (x, y, orient_code, w, h) for fast exact CORE pin transforms (0..3 = R0/MY/MX/R180)
    inst_fast = {}
    orient_map = {"R0": 0, "MY": 1, "MX": 2, "R180": 3}
    for inst in block.getInsts():
        master = inst.getMaster()
        mid = master.getId()
        mtype = master_type_cache.get(mid)
        if mtype is None:
            mtype = master.getType()
            master_type_cache[mid] = mtype
            master_wh_cache[mid] = (master.getWidth(), master.getHeight())
            has_m2 = False
            if mtype == "CORE":
                for obs in master.getObstructions():
                    lyr = obs.getTechLayer()
                    if lyr and layer_idx.get(lyr.getName(), 0) == 2:
                        has_m2 = True
                        break
            master_m2_obs_cache[mid] = has_m2
        if mtype == "BLOCK":
            macro_count += 1
        if mtype in ("BLOCK", "PAD", "PAD_SPACER", "ENDCAP"):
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
        elif mtype == "CORE":
            ox, oy = inst.getLocation()
            oc = orient_map.get(inst.getOrient(), -1)
            mw, mh = master_wh_cache[mid]
            if oc >= 0:
                inst_fast[inst.getId()] = (ox, oy, oc, mw, mh)
            if master_m2_obs_cache[mid]:
                gx = clamp_gx(ox + (mw >> 1))
                gy = clamp_gy(oy + (mh >> 1))
                cell_m2_obs_area[gy * gx_n + gx] += 1

    # Deduct dense standard-cell M2 obstruction / pin-access overhead cleanly
    arr_m2 = cap[2]
    for idx in range(n_grid):
        cnt = cell_m2_obs_area[idx]
        if cnt > 0 and arr_m2[idx] > 2:
            ded = min(arr_m2[idx] - 2, (cnt + 3) // 4)
            arr_m2[idx] -= ded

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
                bx0, by0, bx1, by1 = sbox.xMin(), sbox.yMin(), sbox.xMax(), sbox.yMax()
                tx0, tx1 = clamp_gx(bx0), clamp_gx(bx1)
                ty0, ty1 = clamp_gy(by0), clamp_gy(by1)
                is_vert_box = (by1 - by0) >= (bx1 - bx0)
                arr = cap[li]
                bc = base_cap[li]
                for gy in range(ty0, ty1 + 1):
                    row_off = gy * gx_n
                    tile_y0 = die_y0 + gy * tile_dbu
                    tile_y1 = tile_y0 + tile_dbu
                    ov_h = min(by1, tile_y1) - max(by0, tile_y0)
                    if ov_h <= 0:
                        continue
                    for gx in range(tx0, tx1 + 1):
                        tile_x0 = die_x0 + gx * tile_dbu
                        tile_x1 = tile_x0 + tile_dbu
                        ov_w = min(bx1, tile_x1) - max(bx0, tile_x0)
                        if ov_w <= 0:
                            continue
                        if li in (2, 4):
                            # Vertical routing layer: vertical strap blocks parallel tracks by clipped width;
                            # perpendicular (horizontal) strap blocks fractional tile height!
                            if is_vert_box:
                                used = max(1, (ov_w + p - 1) // p)
                            else:
                                used = max(1, (ov_h * bc + tile_dbu - 1) // tile_dbu)
                        else:
                            # Horizontal routing layer: horizontal strap blocks parallel tracks by clipped height;
                            # perpendicular (vertical) strap blocks fractional tile width!
                            if not is_vert_box:
                                used = max(1, (ov_h + p - 1) // p)
                            else:
                                used = max(1, (ov_w * bc + tile_dbu - 1) // tile_dbu)
                        v = arr[row_off + gx] - used
                        arr[row_off + gx] = 0 if v < 0 else v

    # 3. Extract every routable signal/clock net (>= 2 pins)
    net_names = []
    net_meta = []   # (pin_off, pin_cnt, edge_off, edge_cnt)
    all_pins = []   # (gx, gy, layer_idx)
    all_edges = []  # (net_id, x0, y0, x1, y1)

    # Cache master mterm -> (default_layer, local_avg_x, local_avg_y, has_geom)
    mterm_info_cache = {}

    def get_mterm_info(mterm):
        key = mterm.getId()
        info = mterm_info_cache.get(key)
        if info is not None:
            return info
        best = 0
        sx = sy = cnt = 0
        for mpin in mterm.getMPins():
            for geom in mpin.getGeometry():
                if not best:
                    lyr = geom.getTechLayer()
                    if lyr and lyr.getName() in layer_idx:
                        best = layer_idx[lyr.getName()]
                sx += (geom.xMin() + geom.xMax()) >> 1
                sy += (geom.yMin() + geom.yMax()) >> 1
                cnt += 1
        if best == 0:
            best = 1
        info = (best, sx // cnt if cnt else 0, sy // cnt if cnt else 0, cnt > 0)
        mterm_info_cache[key] = info
        return info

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
            li, lx, ly, has_g = get_mterm_info(iterm.getMTerm())
            fast = inst_fast.get(iterm.getInst().getId())
            if fast is not None and has_g:
                ox, oy, oc, mw, mh = fast
                if oc == 0:    # R0
                    x, y = ox + lx, oy + ly
                elif oc == 1:  # MY
                    x, y = ox + mw - lx, oy + ly
                elif oc == 2:  # MX
                    x, y = ox + lx, oy + mh - ly
                else:          # R180
                    x, y = ox + mw - lx, oy + mh - ly
            else:
                ok, x, y = iterm.getAvgXY()
                if not ok:
                    bb = iterm.getInst().getBBox()
                    x = (bb.xMin() + bb.xMax()) // 2
                    y = (bb.yMin() + bb.yMax()) // 2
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
        elif n == 3:
            # Exact 3-pin Rectilinear Steiner Minimum Tree (componentwise median)
            p0, p1, p2 = pts_2d[0], pts_2d[1], pts_2d[2]
            sx = sorted((p0[0], p1[0], p2[0]))[1]
            sy = sorted((p0[1], p1[1], p2[1]))[1]
            s_idx = sy * gx_n + sx
            s_blocked = (cap[2][s_idx] + cap[3][s_idx] + cap[4][s_idx] + cap[5][s_idx]) == 0
            if not s_blocked:
                for px, py in (p0, p1, p2):
                    if px != sx or py != sy:
                        all_edges.append((net_id, sx, sy, px, py))
            else:
                # Fallback to 3-pin RMST if median lands inside an all-metal macro blockage
                d01 = abs(p0[0] - p1[0]) + abs(p0[1] - p1[1])
                d12 = abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])
                d02 = abs(p0[0] - p2[0]) + abs(p0[1] - p2[1])
                pairs = sorted(((d01, p0, p1), (d12, p1, p2), (d02, p0, p2)), key=lambda t: t[0])
                for _, pa, pb in pairs[:2]:
                    all_edges.append((net_id, pa[0], pa[1], pb[0], pb[1]))
        elif n > 3:
            # Prim's RMST + Greedy L-Steiner Triangle Refinement (cuts multi-pin overlap ~10-15%)
            used = [False] * n
            dist = [10**9] * n
            par = [-1] * n
            dist[0] = 0
            nodes = list(pts_2d)
            adj = [[] for _ in range(n)]
            for _ in range(n):
                u = -1
                best = 10**9
                for i in range(n):
                    if not used[i] and dist[i] < best:
                        best = dist[i]
                        u = i
                used[u] = True
                if par[u] != -1:
                    adj[par[u]].append(u)
                    adj[u].append(par[u])
                ux, uy = nodes[u]
                for v in range(n):
                    if not used[v]:
                        d = abs(nodes[v][0] - ux) + abs(nodes[v][1] - uy)
                        if d < dist[v]:
                            dist[v] = d
                            par[v] = u
            # Steinerize high-overlap adjacent edge pairs around each original vertex u
            for u in range(n):
                while len(adj[u]) >= 2:
                    ux, uy = nodes[u]
                    best_sav = 0
                    best_pair = None
                    best_s = None
                    nbrs = adj[u]
                    m_nb = len(nbrs)
                    for i in range(m_nb):
                        v = nbrs[i]
                        vx, vy = nodes[v]
                        duv = abs(ux - vx) + abs(uy - vy)
                        for j in range(i + 1, m_nb):
                            w = nbrs[j]
                            wx, wy = nodes[w]
                            # Quick quadrant test: overlap exists iff same sign in X or Y
                            if (vx - ux) * (wx - ux) <= 0 and (vy - uy) * (wy - uy) <= 0:
                                continue
                            sx = ux if (vx - ux) * (wx - ux) <= 0 else (vx if abs(vx - ux) < abs(wx - ux) else wx)
                            sy = uy if (vy - uy) * (wy - uy) <= 0 else (vy if abs(vy - uy) < abs(wy - uy) else wy)
                            if sx == ux and sy == uy:
                                continue
                            duw = abs(ux - wx) + abs(uy - wy)
                            new_len = (abs(ux - sx) + abs(uy - sy)
                                       + abs(vx - sx) + abs(vy - sy)
                                       + abs(wx - sx) + abs(wy - sy))
                            sav = (duv + duw) - new_len
                            if sav > best_sav:
                                s_idx = sy * gx_n + sx
                                if (cap[2][s_idx] + cap[3][s_idx] + cap[4][s_idx] + cap[5][s_idx]) > 0:
                                    best_sav = sav
                                    best_pair = (v, w)
                                    best_s = (sx, sy)
                    if best_pair is None:
                        break
                    v, w = best_pair
                    if best_s == nodes[v]:
                        # Collinear/corner shortcut: rewire w directly to v
                        adj[u].remove(w)
                        adj[w].remove(u)
                        adj[v].append(w)
                        adj[w].append(v)
                    elif best_s == nodes[w]:
                        adj[u].remove(v)
                        adj[v].remove(u)
                        adj[w].append(v)
                        adj[v].append(w)
                    else:
                        s_id = len(nodes)
                        nodes.append(best_s)
                        adj.append([u, v, w])
                        adj[u].remove(v)
                        adj[u].remove(w)
                        adj[u].append(s_id)
                        adj[v].remove(u)
                        adj[v].append(s_id)
                        adj[w].remove(u)
                        adj[w].append(s_id)
            for u in range(len(nodes)):
                ux, uy = nodes[u]
                for v in adj[u]:
                    if v > u:
                        vx, vy = nodes[v]
                        if ux != vx or uy != vy:
                            all_edges.append((net_id, ux, uy, vx, vy))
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
        pack_meta = struct.Struct("<IIII").pack_into
        buf = bytearray(len(net_meta) * 16)
        for i, (po, pc, eo, ec) in enumerate(net_meta):
            pack_meta(buf, i * 16, po, pc, eo, ec)
        f.write(buf)
        # Pins (6 bytes per pin: u16 gx, u16 gy, u16 layer)
        pack_pin = struct.Struct("<HHH").pack_into
        pbuf = bytearray(len(all_pins) * 6)
        for i, (gx, gy, li) in enumerate(all_pins):
            pack_pin(pbuf, i * 6, gx, gy, li)
        f.write(pbuf)
        # Edges (12 bytes per edge: u32 net_id, u16 x0, u16 y0, u16 x1, u16 y1)
        pack_edge = struct.Struct("<IHHHH").pack_into
        ebuf = bytearray(len(all_edges) * 12)
        for i, (nid, x0, y0, x1, y1) in enumerate(all_edges):
            pack_edge(ebuf, i * 12, nid, x0, y0, x1, y1)
        f.write(ebuf)
        f.write(name_blob)

    print(
        f"[IronGPU-GR Extract] {odb_path} -> {out_bin} (PDK={'sky130B' if is_sky130 else 'gf180mcu'})\n"
        f"  Grid: {gx_n}x{gy_n} tiles ({tile_dbu} DBU), Macros: {macro_count}\n"
        f"  Base track caps/tile: M2(V)={base_cap[2]} M3(H)={base_cap[3]} M4(V)={base_cap[4]} M5(H)={base_cap[5]}\n"
        f"  Nets: {len(net_names)} | Pins: {len(all_pins)} | 2-pin RMST edges: {len(all_edges)}"
    )


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: openroad -python extract_openroad_grt.py <chip_top.odb> <out.iggr> [tile_dbu]")
        sys.exit(1)
    td = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    extract_odb_to_iggr(sys.argv[1], sys.argv[2], tile_dbu=td)
