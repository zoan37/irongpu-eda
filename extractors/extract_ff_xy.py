#!/usr/bin/env python3
"""
IronGPU-LaserMap — Extract exact physical (x_um, y_um) coordinates for EVERY
synchronous flip-flop in the compiled IronGPU netlist from final/def/chip_top.def.

Outputs:
  <out_prefix>_ffxy.bin:
    Header: magic(8B "IGLM0001") num_ffs(u32) die_w_um(f32) die_h_um(f32)
    Body:   float32 x_um[num_ffs], float32 y_um[num_ffs]
"""
import json, os, re, struct, sys

def parse_def_xy(def_path):
    dbu = 1000.0
    die_w, die_h = 3932.0, 2531.0
    pos = {}
    in_comp = False
    comp_re = re.compile(r"^\s*-\s+(\S+)\s+\S+.*?\(\s*(-?\d+)\s+(-?\d+)\s*\)")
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
            elif line.startswith("COMPONENTS"):
                in_comp = True
            elif line.startswith("END COMPONENTS"):
                in_comp = False
            elif in_comp:
                m = comp_re.match(line)
                if m:
                    inst = m.group(1).replace("\\[", "[").replace("\\]", "]").replace("\\.", ".")
                    if inst.startswith("\\"): inst = inst[1:]
                    pos[inst] = (int(m.group(2)) / dbu, int(m.group(3)) / dbu)
    return pos, die_w, die_h

def main():
    if len(sys.argv) < 4:
        print("Usage: extract_ff_xy.py <def_path> <irongpu_json> <out_prefix>")
        sys.exit(1)
    def_path, ig_json, out_prefix = sys.argv[1], sys.argv[2], sys.argv[3]
    inst_xy, die_w, die_h = parse_def_xy(def_path)
    meta = json.load(open(ig_json))
    ffs = meta["sync_ffs"]
    xs, ys = [], []
    found = 0
    for f in ffs:
        inst = f["inst"].strip()
        if inst.startswith("\\"): inst = inst[1:]
        xy = inst_xy.get(inst) or inst_xy.get(inst.replace("\\[", "[").replace("\\]", "]"))
        if xy:
            xs.append(float(xy[0])); ys.append(float(xy[1])); found += 1
        else:
            xs.append(-1000.0); ys.append(-1000.0)
    out_path = out_prefix + "_ffxy.bin"
    with open(out_path, "wb") as out:
        out.write(b"IGLM0001")
        out.write(struct.pack("<Iff", len(ffs), die_w, die_h))
        out.write(struct.pack(f"<{len(ffs)}f", *xs))
        out.write(struct.pack(f"<{len(ffs)}f", *ys))
    print(f"[LaserMap-XY] Mapped {found}/{len(ffs)} physical FFs on {die_w:.1f}x{die_h:.1f} um die -> {out_path}")

if __name__ == "__main__":
    main()
