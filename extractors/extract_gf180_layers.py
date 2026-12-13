#!/usr/bin/env python3
"""
IronGPU-DRCEngine Contextual Layer Extractor for GF180MCU (gf180mcuD)
Extracts ALL drawn AND derived contextual layers (LV vs MV/5V, NCOMP/PCOMP,
Gate, Field Poly2, Contact_COMP, Contact_Poly, Metal1-5, Via1-4, Dualgate,
DNwell, LVPwell, SAB, ESD) into IGED0001 / IGVI0001 binaries for GPU DRC!
"""
import os
import struct
import sys
import pya


def get_reg(ly, top, lnum, dnum):
    li = ly.find_layer(lnum, dnum)
    if li is None or li < 0:
        return pya.Region()
    r = pya.Region(top.begin_shapes_rec(li))
    r.merge()
    return r


def emit_loop(pts, poly_id, edges_out, dbu_nm, flags=0):
    n = len(pts)
    if n < 3:
        return
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        x0 = int(round(p0.x * dbu_nm))
        y0 = int(round(p0.y * dbu_nm))
        x1 = int(round(p1.x * dbu_nm))
        y1 = int(round(p1.y * dbu_nm))
        if x0 == x1 and y0 == y1:
            continue
        if y0 == y1:
            d = 0 if x1 > x0 else 2
        elif x0 == x1:
            d = 1 if y1 > y0 else 3
        else:
            d = 4
        edges_out.append((x0, y0, x1, y1, poly_id, d, flags))


def build_well_index(well_reg):
    """Assign deterministic 1-based well IDs (1..32767) to merged well polygons for cross-well isolation."""
    if well_reg.is_empty():
        return []
    well_reg.merge()
    out = []
    for idx, wp in enumerate(well_reg.each()):
        if idx >= 32767:
            raise ValueError(f"Well count ({idx + 1}) exceeds 15-bit well_id capacity (32767); fail-closed")
        wid = idx + 1
        out.append((wp.bbox(), pya.Region(wp), wid))
    return out


def find_well_id(poly, well_index):
    if not well_index:
        return 0
    pb = poly.bbox()
    preg = None
    for wb, wreg, wid in well_index:
        if wb.overlaps(pb) or wb.touches(pb):
            if preg is None:
                preg = pya.Region(poly)
            if not (preg & wreg).is_empty():
                return wid
    return 0


def write_region_edges(reg, out_path, dx0, dy0, dx1, dy1, dbu_nm, well_index=None):
    if reg.is_empty():
        with open(out_path, "wb") as f:
            f.write(struct.pack("<8sIIiiii", b"IGED0001", 0, 0, dx0, dy0, dx1, dy1))
        return 0, 0
    reg.merge()
    edges = []
    pid = 0
    for poly in reg.each():
        wid = find_well_id(poly, well_index) if well_index else 0
        wflags = (wid & 0x7FFF) << 1
        hull = list(poly.each_point_hull())
        area2 = sum(hull[i].x * hull[(i + 1) % len(hull)].y - hull[(i + 1) % len(hull)].x * hull[i].y
                    for i in range(len(hull)))
        if area2 < 0:
            hull.reverse()
        emit_loop(hull, pid, edges, dbu_nm, flags=wflags)
        for hi in range(poly.holes()):
            hole = list(poly.each_point_hole(hi))
            harea2 = sum(hole[i].x * hole[(i + 1) % len(hole)].y - hole[(i + 1) % len(hole)].x * hole[i].y
                         for i in range(len(hole)))
            if harea2 > 0:
                hole.reverse()
            emit_loop(hole, pid, edges, dbu_nm, flags=wflags | 1)
        pid += 1
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8sIIiiii", b"IGED0001", len(edges), pid, dx0, dy0, dx1, dy1))
        for e in edges:
            f.write(struct.pack("<iiiiIHH", *e))
    return pid, len(edges)


def write_region_vias(reg, out_path, dx0, dy0, dx1, dy1, dbu_nm):
    reg.merge()
    vias = []
    for p in reg.each():
        b = p.bbox()
        x0 = int(round(b.left * dbu_nm))
        y0 = int(round(b.bottom * dbu_nm))
        if not p.is_box():
            vias.append((x0, y0, x0 + 1, y0 + 1))
        else:
            vias.append((
                x0, y0,
                int(round(b.right * dbu_nm)),
                int(round(b.top * dbu_nm)),
            ))
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8sIiiii", b"IGVI0001", len(vias), dx0, dy0, dx1, dy1))
        for v in vias:
            f.write(struct.pack("<4i", *v))
    return len(vias)


def main():
    if len(sys.argv) < 3:
        print("Usage: extract_gf180_layers.py <chip_top.gds> <out_dir>")
        sys.exit(1)
    gds_path, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    ly = pya.Layout()
    ly.read(gds_path)
    top = ly.top_cell()
    dbu_nm = ly.dbu * 1000.0
    bb = top.bbox()
    dx0, dy0 = int(round(bb.left * dbu_nm)), int(round(bb.bottom * dbu_nm))
    dx1, dy1 = int(round(bb.right * dbu_nm)), int(round(bb.top * dbu_nm))
    print(f"[GF180-Extract] {gds_path} | dbu={dbu_nm:.2f} nm | die=({dx0}..{dx1}, {dy0}..{dy1}) nm")

    # Drawn GF180MCU layers (official GDS layer/datatype map)
    nwell    = get_reg(ly, top, 21, 0)
    dnwell   = get_reg(ly, top, 12, 0)
    lvpwell  = get_reg(ly, top, 204, 0)
    dualgate = get_reg(ly, top, 55, 0)
    v5_xtor  = get_reg(ly, top, 112, 1)
    comp     = get_reg(ly, top, 22, 0)
    poly2    = get_reg(ly, top, 30, 0)
    pplus    = get_reg(ly, top, 31, 0)
    nplus    = get_reg(ly, top, 32, 0)
    sab      = get_reg(ly, top, 49, 0)
    esd      = get_reg(ly, top, 24, 0)
    contact  = get_reg(ly, top, 33, 0)
    metal1   = get_reg(ly, top, 34, 0)
    via1     = get_reg(ly, top, 35, 0)
    metal2   = get_reg(ly, top, 36, 0)
    via2     = get_reg(ly, top, 38, 0)
    metal3   = get_reg(ly, top, 42, 0)
    via3     = get_reg(ly, top, 40, 0)
    metal4   = get_reg(ly, top, 46, 0)
    via4     = get_reg(ly, top, 41, 0)
    metal5   = get_reg(ly, top, 81, 0)

    # Derived contextual FEOL layers matching official GF180MCU rule_decks!
    # Use complementary not_interacting(mv_mask) vs interacting(mv_mask) so NO polygon is ever dropped!
    mv_mask  = dualgate | v5_xtor
    nwell_lv = nwell.not_interacting(mv_mask)
    nwell_mv = nwell.interacting(mv_mask)
    nwell_in_dn = nwell & dnwell

    lvp_lv = lvpwell.not_interacting(mv_mask)
    lvp_mv = lvpwell.interacting(mv_mask)
    lvp_in_dn = lvpwell & dnwell
    lvp_out_dn = lvpwell.outside(dnwell)
    dn_in_dg = dnwell.interacting(dualgate)

    comp_lv = comp.not_interacting(mv_mask)
    comp_mv = comp.interacting(mv_mask)
    comp_out_dg = comp.outside(dualgate)
    ncomp = comp & nplus
    pcomp = comp & pplus
    pcomp_in_nw_lv = (pcomp & nwell_lv).outside(dnwell)
    pcomp_in_nw_mv = (pcomp & nwell_mv).outside(dnwell)
    ncomp_in_nw_lv = (ncomp & nwell_lv).outside(dnwell)
    ncomp_in_nw_mv = (ncomp & nwell_mv).outside(dnwell)
    # Subtract (not .outside()) so COMP crossing a Nwell/DNwell boundary abuts at 0nm and triggers DF.18/DF.19!
    ncomp_out_nw = (ncomp - nwell) - dnwell
    pcomp_out_nw = (pcomp - nwell) - dnwell
    ncomp_out_nw_lv = ncomp_out_nw.not_interacting(mv_mask)
    ncomp_out_nw_mv = ncomp_out_nw.interacting(mv_mask)
    pcomp_out_nw_lv = pcomp_out_nw.not_interacting(mv_mask)
    pcomp_out_nw_mv = pcomp_out_nw.interacting(mv_mask)

    gate = poly2 & comp
    gate_lv = gate.not_interacting(mv_mask)
    gate_mv = gate.interacting(mv_mask)
    gate_mv_pmos = gate_mv & pplus
    gate_mv_nmos = gate_mv & nplus
    poly2_lv = poly2.not_interacting(mv_mask)
    poly2_mv = poly2.interacting(mv_mask)
    poly2_field = poly2 - comp
    poly2_field_lv = poly2_field.not_interacting(mv_mask)
    poly2_field_mv = poly2_field.interacting(mv_mask)

    # Keep ALL contacts interacting with COMP or Poly2 (NEVER drop a contact straddling both!)
    contact_comp = contact.interacting(comp)
    contact_poly = contact.interacting(poly2)

    nw_lv_idx = build_well_index(nwell_lv)
    nw_mv_idx = build_well_index(nwell_mv)
    well_idx_map = {
        "PCOMP_in_NW_LV": nw_lv_idx,
        "NCOMP_in_NW_LV": nw_lv_idx,
        "PCOMP_in_NW_MV": nw_mv_idx,
        "NCOMP_in_NW_MV": nw_mv_idx,
    }

    edge_layers = {
        "Nwell": nwell, "Nwell_LV": nwell_lv, "Nwell_MV": nwell_mv, "Nwell_in_DN": nwell_in_dn,
        "DNwell": dnwell, "DNwell_in_DG": dn_in_dg,
        "LVPwell": lvpwell, "LVPwell_LV": lvp_lv, "LVPwell_MV": lvp_mv,
        "LVPwell_in_DN": lvp_in_dn, "LVPwell_out_DN": lvp_out_dn,
        "Dualgate": dualgate,
        "COMP": comp, "COMP_LV": comp_lv, "COMP_MV": comp_mv, "COMP_in_DG": comp_mv, "COMP_out_DG": comp_out_dg,
        "NCOMP": ncomp, "PCOMP": pcomp,
        "PCOMP_in_NW_LV": pcomp_in_nw_lv, "PCOMP_in_NW_MV": pcomp_in_nw_mv,
        "NCOMP_in_NW_LV": ncomp_in_nw_lv, "NCOMP_in_NW_MV": ncomp_in_nw_mv,
        "NCOMP_out_NW_LV": ncomp_out_nw_lv, "NCOMP_out_NW_MV": ncomp_out_nw_mv,
        "PCOMP_out_NW": pcomp_out_nw, "PCOMP_out_NW_LV": pcomp_out_nw_lv, "PCOMP_out_NW_MV": pcomp_out_nw_mv,
        "Gate": gate, "Gate_LV": gate_lv, "Gate_MV": gate_mv,
        "Gate_MV_PMOS": gate_mv_pmos, "Gate_MV_NMOS": gate_mv_nmos,
        "Poly2": poly2, "Poly2_LV": poly2_lv, "Poly2_MV": poly2_mv, "Poly2_in_DG": poly2_mv,
        "Poly2_field_LV": poly2_field_lv, "Poly2_field_MV": poly2_field_mv,
        "Nplus": nplus, "Pplus": pplus, "SAB": sab, "ESD": esd,
        "Contact": contact, "Contact_COMP": contact_comp, "Contact_Poly": contact_poly,
        "Metal1": metal1, "Metal2": metal2, "Metal3": metal3, "Metal4": metal4, "Metal5": metal5,
        "Via1": via1, "Via2": via2, "Via3": via3, "Via4": via4,
    }

    for name, reg in edge_layers.items():
        np, ne = write_region_edges(reg, os.path.join(out_dir, f"{name}_edges.bin"),
                                    dx0, dy0, dx1, dy1, dbu_nm, well_index=well_idx_map.get(name))
        if np > 0:
            print(f"  [EDGE] {name:18s}: {np:>8,} polys | {ne:>10,} edges")

    for name, reg in [("Contact", contact), ("Via1", via1), ("Via2", via2), ("Via3", via3), ("Via4", via4)]:
        nv = write_region_vias(reg, os.path.join(out_dir, f"{name}_vias.bin"), dx0, dy0, dx1, dy1, dbu_nm)
        print(f"  [VIA ] {name:18s}: {nv:>9,} cuts")


if __name__ == "__main__":
    main()
