#!/usr/bin/env python3
"""
IronGPU-Route (Tool #15) — Extract ALL placed multi-pin signal nets from
final/def/chip_top.def, decompose into 2-pin Rectilinear Minimum Spanning Tree
(RMST) subnets mapped onto a 128 x 80 G-cell grid for parallel GPU global routing!

Binary format (IGRT0001):
  Header: magic(8B) gx(u32) gy(u32) num_nets(u32) num_edges(u32) die_w_um(f32) die_h_um(f32)
  Body:   uint16 x0, y0, x1, y1 per 2-pin edge (8 bytes/edge)
"""
import os, re, struct, sys

GX, GY = 256, 160

def main():
    if len(sys.argv) < 3:
        print("Usage: extract_route_nets.py <chip_top.def> <out_bin>")
        sys.exit(1)
    def_path, out_bin = sys.argv[1], sys.argv[2]

    dbu = 1000.0
    die_w, die_h = 3932.0, 2531.0
    inst_xy = {}
    in_comp = False
    in_nets = False
    comp_re = re.compile(r"^\s*-\s+(\S+)\s+\S+.*?\(\s*(-?\d+)\s+(-?\d+)\s*\)")
    pin_re  = re.compile(r"\(\s*(\S+)\s+\S+\s*\)")

    cur_pts = []
    edges = [] # (x0, y0, x1, y1) in G-cell coords
    num_nets = 0
    total_def_nets = 0
    in_routed = False

    def flush_net():
        nonlocal num_nets
        if len(cur_pts) < 2:
            return
        # Deduplicate G-cell coords inside the same net
        pts = list(dict.fromkeys(cur_pts))
        if len(pts) < 2:
            return
        num_nets += 1
        # Fast Prim's RMST (for huge clock/reset nets > 128 pins, star from centroid to keep O(N))
        if len(pts) > 128:
            cx = sum(p[0] for p in pts) // len(pts)
            cy = sum(p[1] for p in pts) // len(pts)
            root = min(pts, key=lambda p: abs(p[0]-cx) + abs(p[1]-cy))
            for p in pts:
                if p != root:
                    edges.append((root[0], root[1], p[0], p[1]))
            return
        n = len(pts)
        used = [False] * n
        dist = [10**9] * n
        par  = [-1] * n
        dist[0] = 0
        for _ in range(n):
            u = -1; best = 10**9
            for i in range(n):
                if not used[i] and dist[i] < best:
                    best = dist[i]; u = i
            used[u] = True
            if par[u] != -1:
                p0, p1 = pts[par[u]], pts[u]
                edges.append((p0[0], p0[1], p1[0], p1[1]))
            ux, uy = pts[u]
            for v in range(n):
                if not used[v]:
                    d = abs(pts[v][0] - ux) + abs(pts[v][1] - uy)
                    if d < dist[v]:
                        dist[v] = d; par[v] = u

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
                    x = min(GX - 1, max(0, int(int(m.group(2)) / dbu / die_w * GX)))
                    y = min(GY - 1, max(0, int(int(m.group(3)) / dbu / die_h * GY)))
                    inst_xy[m.group(1)] = (x, y)
            elif line.startswith("NETS "):
                in_nets = True
            elif line.startswith("END NETS"):
                flush_net()
                in_nets = False
            elif in_nets:
                s = line.lstrip()
                if s.startswith("- "):
                    flush_net()
                    cur_pts = []
                    total_def_nets += 1
                    in_routed = False
                if "+ ROUTED" in s or "+ USE" in s or "+ FIXED" in s:
                    in_routed = True
                    continue
                if in_routed:
                    continue
                for inst in pin_re.findall(s):
                    if inst != "PIN" and inst in inst_xy:
                        cur_pts.append(inst_xy[inst])

    with open(out_bin, "wb") as out:
        out.write(b"IGRT0001")
        out.write(struct.pack("<IIIIff", GX, GY, num_nets, len(edges), die_w, die_h))
        for x0, y0, x1, y1 in edges:
            out.write(struct.pack("<HHHH", x0, y0, x1, y1))
    print(f"[Route-Extract] Scanned {total_def_nets} DEF nets -> {num_nets} inter-G-cell nets -> {len(edges)} 2-pin RMST subnets on {GX}x{GY} (15um) grid -> {out_bin}")

if __name__ == "__main__":
    main()
