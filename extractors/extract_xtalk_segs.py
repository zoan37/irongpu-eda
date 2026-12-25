#!/usr/bin/env python3
"""
IronGPU-XTalk (Tool #17) — Extract ALL routed Metal1..Metal5 horizontal & vertical
wire segments from final/def/chip_top.def with per-net security/RO class tags!

Net classes:
  0 = Normal logic / data net
  1 = Lockstep security net (state_m/s, unlk_m/s, prov_m/s, att_m/s, rel_auth_m/s, ...)
  2 = TRNG / PUF / Canary Ring Oscillator net (u_ro_inv / u_ro_head / ro_stage!)
  3 = Clock net (clk_PAD / clknet)

Binary format (IGXT0001):
  Header: magic(8B) num_segs(u32) num_nets(u32) die_w_um(f32) die_h_um(f32)
  Seg:    float32 x0, y0, x1, y1 | uint32 net_id | uint16 layer(1..5) | uint16 net_class(0..3)
          (24 bytes / segment)
"""
import os, re, struct, sys

LAYER_MAP = {
    "Metal1": 1, "Metal2": 2, "Metal3": 3, "Metal4": 4, "Metal5": 5,
    "met1":   1, "met2":   2, "met3":   3, "met4":   4, "met5":   5,
}
LOCKSTEP_KEYS = ("state_m", "state_s", "unlk_m", "unlk_s", "prov_m", "prov_s",
                 "sess_m", "sess_s", "att_m", "att_s", "rel_auth_", "nvm_fail_", "cur_inner_op", "cur_op_s",
                 "ip_in_s", "ip_out_s", "kdev_s", "sq_s", "u_dom_", "u_ed3_", "u_ed4_", "x0_s", "x1_s", "x2_s", "x3_s", "x4_s")
RO_KEYS = ("u_trng.gen_ro", "u_puf.gen_puf_pair", "u_canary.u_canary_ro", "u_ro_mon", "ro_stage", "ro_raw", "trng_ro", "glitch_ro")

def classify_net(name):
    if "clknet" in name or name in ("clk_PAD", "clk_i", "clk") or "clk_PAD2CORE" in name:
        return 3
    if any(k in name for k in RO_KEYS):
        return 2
    if any(k in name for k in LOCKSTEP_KEYS):
        return 1
    return 0

def main():
    if len(sys.argv) < 3:
        print("Usage: extract_xtalk_segs.py <chip_top.def> <out_bin>")
        sys.exit(1)
    def_path, out_bin = sys.argv[1], sys.argv[2]

    dbu = 1000.0
    die_w, die_h = 3932.0, 2531.0
    in_nets = False
    cur_net = -1
    cur_cls = 0
    cur_layer = 0
    num_nets = 0
    segs = [] # (x0, y0, x1, y1, net_id, layer, cls)
    pt_re = re.compile(r"\(\s*(-?\d+|\*)\s+(-?\d+|\*)\s*\)")

    with open(def_path) as f:
        for line in f:
            if line.startswith("UNITS DISTANCE MICRONS"):
                m = re.search(r"(\d+)", line)
                if m: dbu = float(m.group(1))
            elif line.startswith("DIEAREA"):
                nums = [int(x) for x in re.findall(r"-?\d+", line)]
                if len(nums) >= 4:
                    die_w = (nums[2] - nums[0]) / dbu
                    die_h = (nums[3] - nums[1]) / dbu
            elif line.startswith("NETS "):
                in_nets = True
            elif line.startswith("END NETS"):
                in_nets = False
            elif in_nets:
                s = line.strip()
                if s.startswith("- "):
                    nname = s.split()[1]
                    cur_net = num_nets
                    num_nets += 1
                    cur_cls = classify_net(nname)
                    cur_layer = 0
                    continue
                if cur_net < 0: continue
                if "Metal" in s or "met" in s:
                    for lname, lid in LAYER_MAP.items():
                        if lname in s:
                            cur_layer = lid
                            break
                if cur_layer == 0: continue
                pts = pt_re.findall(s)
                if len(pts) >= 2:
                    px = py = None
                    for tx, ty in pts:
                        if tx == "*" and px is None: continue
                        if ty == "*" and py is None: continue
                        nx = px if tx == "*" else int(tx) / dbu
                        ny = py if ty == "*" else int(ty) / dbu
                        if px is not None and (nx != px or ny != py):
                            x0, x1 = (px, nx) if px <= nx else (nx, px)
                            y0, y1 = (py, ny) if py <= ny else (ny, py)
                            segs.append((x0, y0, x1, y1, cur_net, cur_layer, cur_cls))
                        px, py = nx, ny

    cnt_cls = [0, 0, 0, 0]
    for sg in segs: cnt_cls[sg[6]] += 1
    with open(out_bin, "wb") as out:
        out.write(b"IGXT0001")
        out.write(struct.pack("<IIff", len(segs), num_nets, die_w, die_h))
        for x0, y0, x1, y1, nid, lay, cls in segs:
            out.write(struct.pack("<ffffIHH", x0, y0, x1, y1, nid, lay, cls))
    print(f"[XTalk-Extract] Extracted {len(segs):,} routed Metal1-5 segments across {num_nets:,} nets "
          f"(Lockstep={cnt_cls[1]:,}, RO={cnt_cls[2]:,}, Clk={cnt_cls[3]:,}) -> {out_bin}")

if __name__ == "__main__":
    main()
