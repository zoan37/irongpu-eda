#!/usr/bin/env python3
"""
IronGPU-Place OpenROAD ODB Extractor (.odb -> design.igplc)
===========================================================
Extracts all movable standard cells, fixed macros/IO/tap/endcaps, signal nets,
exact pin offsets, core/die geometry, row height, and IronSE-03 dual-rail
lockstep security FF pairs from any OpenROAD `.odb` into `IGPLC001` binary
format for `build/irongpu_place` (native HIP/CUDA 2D-DCT electrostatics placer).

Usage:
    openroad -python -exit extractors/extract_openroad_place.py \
        <in_floorplan.odb> <out_design.igplc>
"""

import re
import struct
import sys
import time
import odb


LOCKSTEP_PAIRS = [
    ("fsm_m", "fsm_s"),
    ("prov_m", "prov_s"),
    ("unlk_m", "unlk_s"),
    ("lock_m", "lock_s"),
    ("sess_m", "sess_s"),
    ("puf_ok_m", "puf_ok_s"),
    ("pin_ok_m", "pin_ok_s"),
    ("pin_cmp_en_q", "pin_cmp_en_s"),
    ("pub_unmask_en_q", "pub_unmask_en_s"),
    ("enroll_m", "enroll_s"),
    ("stage_owner_m", "stage_owner_s"),
    ("b_m", "b_s"),
]


def extract_place(odb_in: str, out_path: str, db=None):
    t0 = time.time()
    if db is None:
        db = odb.dbDatabase.create()
        odb.read_db(db, odb_in)
    tech = db.getTech()
    dbu = int(tech.getDbUnitsPerMicron())
    block = db.getChip().getBlock()

    die = block.getDieArea()
    core = block.getCoreArea()
    rows = block.getRows()
    row_h = (rows[0].getBBox().yMax() - rows[0].getBBox().yMin()) if rows else int(3.92 * dbu)
    site_w = rows[0].getSite().getWidth() if rows else int(0.56 * dbu)

    insts = block.getInsts()
    inst_to_idx = {}
    # Node arrays: (x, y, w, h, fixed, sec_rail)
    nodes = []
    name_chunks = []
    rail_locs = {}

    for inst in insts:
        m = inst.getMaster()
        mname = m.getName()
        mtype = m.getType()
        st = inst.getPlacementStatus()
        is_fixed = 1 if (
            st in ("FIRM", "LOCKED", "COVER")
            or mtype in ("BLOCK", "PAD", "PAD_SPACER", "ENDCAP", "CORE_WELLTAP", "CORE_SPACER", "RING")
            or any(k in mname for k in ("filltie", "endcap", "fillcap", "fill_", "decap_", "tapvpwrvgnd_", "ws_ip__", "fd_io__", "ironse03_", "ironse04_"))
        ) else 0

        bb = inst.getBBox()
        w = m.getWidth()
        h = m.getHeight()
        if is_fixed:
            x = bb.xMin()
            y = bb.yMin()
            w = max(1, bb.xMax() - bb.xMin())
            h = max(1, bb.yMax() - bb.yMin())
        else:
            x = bb.xMin()
            y = bb.yMin()

        sec_rail = 0
        if not is_fixed and "dff" in mname.lower():
            for it in inst.getITerms():
                if it.getMTerm().getName() in ("Q", "QN") and it.getNet():
                    q_net = it.getNet().getName().replace("\\[", "[").replace("\\]", "]")
                    for a, b in LOCKSTEP_PAIRS:
                        ma = re.search(rf"(^|\.|_){a}(\[\d+\])?$", q_net)
                        if ma:
                            sec_rail = 1
                            rail_locs[(a, ma.group(2) or "")] = len(nodes)
                            break
                        mb = re.search(rf"(^|\.|_){b}(\[\d+\])?$", q_net)
                        if mb:
                            sec_rail = 2
                            rail_locs[(b, mb.group(2) or "")] = len(nodes)
                            break
                    if sec_rail:
                        break

        idx = len(nodes)
        inst_to_idx[inst.getName()] = idx
        nodes.append((x, y, w, h, is_fixed, sec_rail))
        name_chunks.append(inst.getName().encode("utf-8") + b"\0")

    # Build lockstep pairs (idx_m, idx_s)
    pairs = []
    for a, b in LOCKSTEP_PAIRS:
        bits = sorted({bit for (pat, bit) in rail_locs if pat in (a, b)})
        for bit in bits:
            if (a, bit) in rail_locs and (b, bit) in rail_locs:
                pairs.append((rail_locs[(a, bit)], rail_locs[(b, bit)]))

    # Also emit IronSE-04 / ED3 / ED4 physical laser-dispersion pairs:
    #   (1) DOM data<->tag pairs, (2) shadow *_inv FFs, (3) same-mod-16 IronCQ-16 FFs, (4) multi-share siblings!
    dom_data, dom_tag = {}, {}
    shadow_pri, shadow_inv = {}, {}
    cq_groups = {}
    share_groups = {}
    for idx, inst in enumerate(insts):
        if nodes[idx][4]:  # fixed
            continue
        mname = inst.getMaster().getName().lower()
        if "dff" not in mname and "dfxtp" not in mname and "dfrtp" not in mname and "dfstp" not in mname:
            continue
        for it in inst.getITerms():
            if it.getMTerm().getName() in ("Q", "QN") and it.getNet():
                qn = it.getNet().getName().replace("\\[", "[").replace("\\]", "]")
                md = re.search(r"u_dom_data\.(.+)", qn)
                mt = re.search(r"u_dom_tag\.(.+)", qn)
                if md: dom_data[md.group(1)] = idx
                elif mt: dom_tag[mt.group(1)] = idx
                mi = re.search(r"^(.*)_inv(\[\d+\])?$", qn)
                if mi:
                    shadow_inv[mi.group(1) + (mi.group(2) or "")] = idx
                else:
                    shadow_pri[qn] = idx
                mc = re.search(r"^(.*?(?:x[0-4]_s[0-4]|ip_in_s[0-4]|ip_out_s[0-4]))\[(\d+)\]$", qn)
                if mc:
                    base, bit = mc.group(1), int(mc.group(2))
                    cq_groups.setdefault((base, bit % 16), []).append(idx)
                    ms = re.match(r"^(.*)_s([0-4])$", base)
                    if ms:
                        share_groups.setdefault((ms.group(1), bit), []).append(idx)
                break
    for k, a_idx in dom_data.items():
        if k in dom_tag:
            pairs.append((a_idx, dom_tag[k]))
    for k, a_idx in shadow_inv.items():
        if k in shadow_pri:
            pairs.append((shadow_pri[k], a_idx))
    for lst in cq_groups.values():
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                pairs.append((lst[i], lst[j]))
    for lst in share_groups.values():
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                pairs.append((lst[i], lst[j]))

    # Extract signal nets (skip power/ground and mega-fanout nets > 256 pins like clk/reset!)
    net_pin_offs = []
    net_pin_cnts = []
    pin_cells = []
    pin_dxs = []
    pin_dys = []

    for net in block.getNets():
        st = net.getSigType()
        if st in ("POWER", "GROUND", "CLOCK"):
            continue
        iterms = net.getITerms()
        bterms = net.getBTerms()
        deg = len(iterms) + len(bterms)
        if deg < 2 or deg > 256:
            continue

        cur_pins = []
        seen = set()
        for it in iterms:
            inst = it.getInst()
            ci = inst_to_idx.get(inst.getName())
            if ci is None or ci in seen:
                continue
            seen.add(ci)
            # Pin offset relative to instance origin (approx center of master if unplaced)
            nx, ny, nw, nh, fx, _ = nodes[ci]
            if fx:
                # Use actual pin bbox center relative to fixed inst origin
                ok, px, py = it.getAvgXY()
                dx = (px - nx) if ok else (nw // 2)
                dy = (py - ny) if ok else (nh // 2)
            else:
                dx = nw // 2
                dy = nh // 2
            cur_pins.append((ci, dx, dy))

        if len(cur_pins) < 2:
            continue
        net_pin_offs.append(len(pin_cells))
        net_pin_cnts.append(len(cur_pins))
        for ci, dx, dy in cur_pins:
            pin_cells.append(ci)
            pin_dxs.append(dx)
            pin_dys.append(dy)

    name_blob = b"".join(name_chunks)
    num_nodes = len(nodes)
    num_movable = sum(1 for n in nodes if n[4] == 0)
    num_nets = len(net_pin_offs)
    num_pins = len(pin_cells)
    num_pairs = len(pairs)

    with open(out_path, "wb") as f:
        f.write(b"IGPLC001")
        # Header: 16 uint32/int32 values (64 bytes)
        f.write(struct.pack(
            "<iiiiiiiiiIIIIIII",
            die.xMin(), die.yMin(), die.xMax(), die.yMax(),
            core.xMin(), core.yMin(), core.xMax(), core.yMax(),
            dbu,
            row_h, site_w,
            num_nodes, num_nets, num_pins, num_pairs, len(name_blob),
        ))
        # Nodes: (x i32, y i32, w i32, h i32, fixed u8, sec_rail u8, pad u16) = 20 B/node
        nbuf = bytearray(num_nodes * 20)
        for i, (x, y, w, h, fx, sr) in enumerate(nodes):
            struct.pack_into("<iiiiBBH", nbuf, i * 20, x, y, w, h, fx, sr, 0)
        f.write(nbuf)

        # Nets: (pin_off u32, pin_cnt u32) = 8 B/net
        m_buf = bytearray(num_nets * 8)
        for i in range(num_nets):
            struct.pack_into("<II", m_buf, i * 8, net_pin_offs[i], net_pin_cnts[i])
        f.write(m_buf)

        # Pins: (cell_id u32, dx i32, dy i32) = 12 B/pin
        p_buf = bytearray(num_pins * 12)
        for i in range(num_pins):
            struct.pack_into("<Iii", p_buf, i * 12, pin_cells[i], pin_dxs[i], pin_dys[i])
        f.write(p_buf)

        # Security pairs: (idx_m u32, idx_s u32) = 8 B/pair
        s_buf = bytearray(num_pairs * 8)
        for i, (im, is_) in enumerate(pairs):
            struct.pack_into("<II", s_buf, i * 8, im, is_)
        f.write(s_buf)

        f.write(name_blob)

    dt = time.time() - t0
    print(
        f"[IronGPU-Place Extract] {odb_in} -> {out_path} ({dt:.2f} s)\n"
        f"  Core: ({core.xMin()/dbu:.1f}..{core.xMax()/dbu:.1f}, {core.yMin()/dbu:.1f}..{core.yMax()/dbu:.1f}) um | row_h={row_h/dbu:.2f} um\n"
        f"  Nodes: {num_nodes:,} ({num_movable:,} movable, {num_nodes-num_movable:,} fixed) | Nets: {num_nets:,} ({num_pins:,} pins) | Lockstep Pairs: {num_pairs}"
    )


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: openroad -python -exit extract_openroad_place.py <in.odb> <out.igplc>")
        sys.exit(1)
    extract_place(sys.argv[1], sys.argv[2])
