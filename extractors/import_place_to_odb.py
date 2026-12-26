#!/usr/bin/env python3
"""
IronGPU-Place OpenROAD ODB Importer & Legalizer (placed.igpos -> Legal .odb)
============================================================================
Reads GPU-placed cell coordinates from `build/irongpu_place` (`IGPOS001`),
applies them to every movable instance in the OpenROAD `.odb`, and runs
OpenROAD's exact GF180MCU row legalizer (`detailed_placement`) + check!

Usage:
    openroad -python -exit extractors/import_place_to_odb.py \
        <in.odb> <placed.igpos> <out_placed.odb> [--legalize]
"""

import os
import struct
import sys
import time
import odb
from openroad import Design, Tech


def main():
    if len(sys.argv) < 4:
        print("Usage: openroad -python -exit import_place_to_odb.py <in.odb> <placed.igpos> <out.odb> [--legalize] [--pad N] [--max-disp N]")
        sys.exit(1)
    odb_in, pos_path, odb_out = sys.argv[1], sys.argv[2], sys.argv[3]
    extra = sys.argv[4:]
    do_legal = "--legalize" in extra
    pad = int(extra[extra.index("--pad") + 1]) if "--pad" in extra else 2
    max_disp = int(extra[extra.index("--max-disp") + 1]) if "--max-disp" in extra else 200
    ext_cts = extra[extra.index("--extract-cts") + 1] if "--extract-cts" in extra else None

    t0 = time.time()
    tech = Tech()
    design = Design(tech)
    design.readDb(odb_in)
    block = design.getBlock()

    with open(pos_path, "rb") as f:
        magic = f.read(8)
        assert magic == b"IGPOS001", f"Bad magic: {magic!r}"
        num_nodes, name_bytes = struct.unpack("<II", f.read(8))
        pos_buf = f.read(num_nodes * 12) # (x i32, y i32, moved u32)
        name_blob = f.read(name_bytes)

    names = name_blob.rstrip(b"\0").split(b"\0")
    assert len(names) == num_nodes

    applied = 0
    for i in range(num_nodes):
        x, y, moved = struct.unpack_from("<iiI", pos_buf, i * 12)
        if not moved:
            continue
        inst = block.findInst(names[i].decode("utf-8"))
        if inst is None or inst.getPlacementStatus() in ("FIRM", "LOCKED", "COVER"):
            continue
        inst.setLocation(x, y)
        inst.setPlacementStatus("PLACED")
        applied += 1

    t_apply = time.time() - t0
    if do_legal:
        t_leg0 = time.time()
        design.evalTclString(f"set_placement_padding -global -left {pad} -right {pad}")
        design.evalTclString(f"detailed_placement -max_displacement [list {max_disp} {max_disp}]")
        design.evalTclString("check_placement")
        t_leg = time.time() - t_leg0
        print(f"[IronGPU-Place Import] Applied {applied:,} GPU cells ({t_apply:.2f}s) + OpenROAD DPL legalized ({t_leg:.2f}s)")
    else:
        print(f"[IronGPU-Place Import] Applied {applied:,} GPU cells ({t_apply:.2f}s)")

    design.writeDb(odb_out)
    print(f"[IronGPU-Place Import] Wrote {odb_out} (total {time.time()-t0:.2f}s)")
    if ext_cts:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from extract_cts_odb import extract_cts_from_db
        extract_cts_from_db(block.getDataBase(), ext_cts)


if __name__ == "__main__":
    main()
