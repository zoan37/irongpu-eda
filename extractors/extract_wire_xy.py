#!/usr/bin/env python3
"""
IronGPU-EM — Extract exact physical (x, y) spatial grid bin for every wire in
the compiled IronGPU netlist from final/def/chip_top.def + final/nl/chip_top.nl.v.

Outputs:
  <out_prefix>_bins.bin:
    Header: magic(8B "IGEM0001") num_wires(u32) grid_x(u32) grid_y(u32)
            die_w_um(f32) die_h_um(f32)
    Body:   uint16 wire_bin[num_wires]  (0..grid_x*grid_y-1, or 0xFFFF if unplaced)
"""
import os, re, struct, sys

GRID_X = 32
GRID_Y = 20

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
        print("Usage: extract_wire_xy.py <final_dir> <irongpu_prefix> <out_prefix>")
        sys.exit(1)
    final_dir, ig_prefix, out_prefix = sys.argv[1], sys.argv[2], sys.argv[3]
    def_path = os.path.join(final_dir, "def", "chip_top.def")
    nl_path  = os.path.join(final_dir, "nl", "chip_top.nl.v")

    print(f"[EM-XY] Parsing DEF coordinates: {def_path}")
    inst_xy, die_w, die_h = parse_def_xy(def_path)
    print(f"  Loaded {len(inst_xy)} placed instances on {die_w:.1f} x {die_h:.1f} um die")

    # Re-run compile_netlist's exact wire table to get wire_id -> driver instance name
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import compile_netlist as cn, inspect
    src = inspect.getsource(cn.compile_netlist)
    ns = dict(cn.__dict__)
    exec(src.replace('print(f"[compile] Wrote', 'return id_to_wire, ordered_gates, sync_ffs; print(f"[compile] Wrote'), ns)
    id_to_wire, ordered_gates, sync_ffs = ns["compile_netlist"](nl_path, "/tmp/_em_dummy")

    num_wires = len(id_to_wire)
    wire_bin = [0xFFFF] * num_wires
    mapped = 0

    def lookup(inst_name):
        c = inst_name.strip()
        if c.startswith("\\"): c = c[1:]
        if c in inst_xy: return inst_xy[c]
        c2 = c.replace("\\[", "[").replace("\\]", "]")
        if c2 in inst_xy: return inst_xy[c2]
        return None

    for _, out_w, _, inst in ordered_gates:
        xy = lookup(inst)
        if xy is not None:
            bx = min(GRID_X - 1, max(0, int(xy[0] / die_w * GRID_X)))
            by = min(GRID_Y - 1, max(0, int(xy[1] / die_h * GRID_Y)))
            wire_bin[out_w] = by * GRID_X + bx
            mapped += 1
    for _, q_w, _, inst, _ in sync_ffs:
        xy = lookup(inst)
        if xy is not None:
            bx = min(GRID_X - 1, max(0, int(xy[0] / die_w * GRID_X)))
            by = min(GRID_Y - 1, max(0, int(xy[1] / die_h * GRID_Y)))
            wire_bin[q_w] = by * GRID_X + bx
            mapped += 1

    out_path = out_prefix + "_bins.bin"
    with open(out_path, "wb") as f:
        f.write(b"IGEM0001")
        f.write(struct.pack("<IIIff", num_wires, GRID_X, GRID_Y, die_w, die_h))
        f.write(struct.pack(f"<{num_wires}H", *wire_bin))
    print(f"[EM-XY] Mapped {mapped}/{num_wires} active wires into {GRID_X}x{GRID_Y}={GRID_X*GRID_Y} spatial bins -> {out_path}")

if __name__ == "__main__":
    main()
