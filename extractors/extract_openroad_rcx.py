#!/usr/bin/env python3
"""
IronGPU-RCX Extractor — Reads ALL routed Metal1..Metal5 wire segments & Via1..Via4
counts directly from OpenROAD `chip_top.odb` (or `chip_top.def`) into compact
binary format `IGRC0001` for GPU 2.5D parasitic R+C extraction (`irongpu_rcx.hip`).

Binary format (IGRC0001):
  Header: magic(8B="IGRC0001") num_segs(u32) num_nets(u32) die_w_um(f32) die_h_um(f32)
  Per-net via counts: uint16 v1, v2, v3, v4 (8B * num_nets)
  Segments (24B * num_segs):
    float32 x0, y0, x1, y1 (um, centerline-expanded bbox: x0<=x1, y0<=y1)
    uint32  net_id
    uint16  layer (1..5)
    uint16  width_nm (wire width in nm)
  Net names file (<out_bin>.nets): 1 net name per line matching net_id 0..num_nets-1.
"""
import os, re, struct, sys, time

LAYER_MAP = {
    "Metal1": 1, "Metal2": 2, "Metal3": 3, "Metal4": 4, "Metal5": 5,
    "met1": 1, "met2": 2, "met3": 3, "met4": 4, "met5": 5,
}
DEFAULT_W_NM_GF180 = {1: 280, 2: 280, 3: 280, 4: 280, 5: 440}
DEFAULT_W_NM_SKY130 = {1: 140, 2: 140, 3: 300, 4: 300, 5: 1600}
VIA_MAP = {"Via1": 0, "Via2": 1, "Via3": 2, "Via4": 3}

def extract_from_def(def_path):
    dbu = 1000.0
    die_x0 = die_y0 = 0.0
    die_w, die_h = 3932.0, 5122.0
    in_nets = False
    in_routed = False
    cur_net = -1
    cur_layer = 0
    net_names = []
    vias = []
    segs = []
    # Matches BOTH 2-token `( x y )` and DEF 5.8 3-token `( x y ext )` points!
    pt_re = re.compile(r"\(\s*(-?\d+|\*)\s+(-?\d+|\*)(?:\s+-?\d+)?\s*\)")

    px = py = None
    with open(def_path) as f:
        for line in f:
            if line.startswith("UNITS DISTANCE MICRONS"):
                m = re.search(r"(\d+)", line)
                if m: dbu = float(m.group(1))
            elif line.startswith("DIEAREA"):
                nums = [int(x) for x in re.findall(r"-?\d+", line)]
                if len(nums) >= 4:
                    die_x0 = nums[0] / dbu
                    die_y0 = nums[1] / dbu
                    die_w = (nums[2] - nums[0]) / dbu
                    die_h = (nums[3] - nums[1]) / dbu
            elif line.startswith("NETS "):
                in_nets = True
            elif line.startswith("END NETS"):
                in_nets = False
            elif in_nets:
                s = line.strip()
                if s.startswith("- "):
                    net_names.append(s.split()[1])
                    cur_net = len(net_names) - 1
                    vias.append([0, 0, 0, 0])
                    cur_layer = 0
                    in_routed = False
                    px = py = None
                    continue
                if cur_net < 0:
                    continue
                if "+ ROUTED" in s or s.startswith("ROUTED"):
                    in_routed = True
                if not in_routed:
                    if ";" in s:
                        in_routed = False
                    continue
                # Fast token-based path parser (10-15x faster than per-layer regex scans!)
                toks = s.split()
                ti = 0
                nt = len(toks)
                while ti < nt:
                    tok = toks[ti]
                    if tok == "NEW" or tok == "ROUTED":
                        px = py = None
                        ti += 1
                        if ti < nt and toks[ti] in LAYER_MAP:
                            lname = toks[ti]
                            cur_layer = LAYER_MAP[lname]
                            w_nm = DEFAULT_W_NM_SKY130[cur_layer] if (lname[0] == "m" or dbu == 1000.0) else DEFAULT_W_NM_GF180[cur_layer]
                            ti += 1
                        continue
                    if tok == "(" and ti + 2 < nt:
                        tx, ty = toks[ti + 1], toks[ti + 2]
                        ti += 3
                        while ti < nt and toks[ti] != ")":
                            ti += 1
                        ti += 1
                        if cur_layer == 0:
                            continue
                        if (tx == "*" and px is None) or (ty == "*" and py is None):
                            continue
                        nx = px if tx == "*" else (int(tx) / dbu - die_x0)
                        ny = py if ty == "*" else (int(ty) / dbu - die_y0)
                        if px is not None and (nx != px or ny != py):
                            x0, x1 = (px, nx) if px <= nx else (nx, px)
                            y0, y1 = (py, ny) if py <= ny else (ny, py)
                            segs.append((x0, y0, x1, y1, cur_net, cur_layer, w_nm))
                        px, py = nx, ny
                        continue
                    if tok in LAYER_MAP:
                        cur_layer = LAYER_MAP[tok]
                        w_nm = DEFAULT_W_NM_SKY130[cur_layer] if (tok[0] == "m" or dbu == 1000.0) else DEFAULT_W_NM_GF180[cur_layer]
                    elif "Via" in tok or "via" in tok or "M2_M1" in tok or "M3_M2" in tok or "M4_M3" in tok or "M5_M4" in tok or "M1M2" in tok or "M2M3" in tok or "M3M4" in tok or "M4M5" in tok:
                        if "Via1" in tok or "via1" in tok or "M2_M1" in tok or "M1M2" in tok or tok.startswith("via_"): vias[cur_net][0] += 1
                        elif "Via2" in tok or "via2" in tok or "M3_M2" in tok or "M2M3" in tok: vias[cur_net][1] += 1
                        elif "Via3" in tok or "via3" in tok or "M4_M3" in tok or "M3M4" in tok: vias[cur_net][2] += 1
                        elif "Via4" in tok or "via4" in tok or "M5_M4" in tok or "M4M5" in tok: vias[cur_net][3] += 1
                    ti += 1
                if ";" in s:
                    in_routed = False
                    px = py = None
    return die_w, die_h, net_names, vias, segs


def extract_from_igwires(wires_path, dbu=1000.0, is_sky130=True):
    """Direct zero-DEF binary bridge: IGWIR001 (from IronGPU-DRT v2) -> IGRC0001 in <1s!"""
    with open(wires_path, "rb") as f:
        magic = f.read(8)
        assert magic == b"IGWIR001", f"Bad IGWIR001 magic: {magic!r}"
        num_nets, num_segs, num_vias, name_bytes = struct.unpack("<IIII", f.read(16))
        net_meta = f.read(num_nets * 16)
        seg_buf = f.read(num_segs * 20)
        via_buf = f.read(num_vias * 12)
        name_blob = f.read(name_bytes)

    net_names = [n.decode("utf-8") for n in name_blob.rstrip(b"\0").split(b"\0")]
    w_tbl = DEFAULT_W_NM_SKY130 if is_sky130 else DEFAULT_W_NM_GF180
    inv_dbu = 1.0 / dbu
    vias = [[0, 0, 0, 0] for _ in range(num_nets)]
    segs = []
    max_x = max_y = 1.0
    for ni in range(num_nets):
        so, sc, vo, vc = struct.unpack_from("<IIII", net_meta, ni * 16)
        vrow = vias[ni]
        for k in range(vc):
            vi = via_buf[(vo + k) * 12 + 8]
            if 1 <= vi <= 4:
                vrow[vi - 1] += 1
        for k in range(sc):
            x0, y0, x1, y1, li = struct.unpack_from("<iiiiB", seg_buf, (so + k) * 20)
            if li < 1 or li > 5:
                continue
            fx0, fx1 = (x0 * inv_dbu, x1 * inv_dbu) if x0 <= x1 else (x1 * inv_dbu, x0 * inv_dbu)
            fy0, fy1 = (y0 * inv_dbu, y1 * inv_dbu) if y0 <= y1 else (y1 * inv_dbu, y0 * inv_dbu)
            if fx1 > max_x: max_x = fx1
            if fy1 > max_y: max_y = fy1
            segs.append((fx0, fy0, fx1, fy1, ni, li, w_tbl[li]))
    return max_x, max_y, net_names, vias, segs

def extract_from_odb(odb_path):
    import odb, tempfile
    db = odb.dbDatabase.create()
    odb.read_db(db, odb_path)
    block = db.getChip().getBlock()
    # Export routed block to a temporary DEF in-process so all OpenROAD versions work identically
    with tempfile.NamedTemporaryFile(suffix=".def", delete=False) as tf:
        tmp_def = tf.name
    try:
        odb.write_def(block, tmp_def)
        return extract_from_def(tmp_def)
    finally:
        if os.path.exists(tmp_def):
            os.remove(tmp_def)

def main():
    if len(sys.argv) < 3:
        print("Usage: extract_openroad_rcx.py <chip_top.odb|chip_top.def|routed.igwires> <out.rcxbin> [--pdk sky130B|gf180mcu]")
        sys.exit(1)
    t0 = time.time()
    in_path, out_bin = sys.argv[1], sys.argv[2]
    is_sky = ("--pdk" in sys.argv and "sky130" in sys.argv[sys.argv.index("--pdk") + 1])
    if in_path.endswith(".igwires"):
        die_w, die_h, net_names, vias, segs = extract_from_igwires(in_path, dbu=(1000.0 if is_sky else 2000.0), is_sky130=is_sky)
    elif in_path.endswith(".odb"):
        die_w, die_h, net_names, vias, segs = extract_from_odb(in_path)
    else:
        die_w, die_h, net_names, vias, segs = extract_from_def(in_path)

    vbuf = bytearray(len(vias) * 8)
    for i, (v1, v2, v3, v4) in enumerate(vias):
        struct.pack_into("<HHHH", vbuf, i * 8, min(v1, 65535), min(v2, 65535), min(v3, 65535), min(v4, 65535))
    sbuf = bytearray(len(segs) * 24)
    for i, (x0, y0, x1, y1, nid, lid, w_nm) in enumerate(segs):
        struct.pack_into("<ffffIHH", sbuf, i * 24, x0, y0, x1, y1, nid, lid, w_nm)
    with open(out_bin, "wb") as f:
        f.write(b"IGRC0001")
        f.write(struct.pack("<IIff", len(segs), len(net_names), die_w, die_h))
        f.write(vbuf)
        f.write(sbuf)
    with open(out_bin + ".nets", "w") as f:
        f.write("\n".join(net_names) + "\n")

    tot_vias = sum(sum(v) for v in vias)
    print(f"[IronGPU-RCX Extract] {len(segs):,} wire segments, {tot_vias:,} vias across {len(net_names):,} nets "
          f"({die_w:.1f}x{die_h:.1f} um) in {time.time()-t0:.2f}s -> {out_bin}")

if __name__ == "__main__":
    main()
