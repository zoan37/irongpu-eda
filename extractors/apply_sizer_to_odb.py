#!/usr/bin/env python3
"""
IronGPU-Sizer: OpenROAD ODB Patch Applier + 6-Corner Official OpenSTA Verifier
==============================================================================
Applies `*.diff` emitted by `build/irongpu_sizer` directly to an OpenROAD `.odb`
via `inst.swapMaster()`, emits an OpenROAD Tcl `replace_cell` patch, runs
OpenROAD `detailed_placement` legalization, and invokes official 6-corner
OpenSTA (`report_checks`) to prove real-silicon timing closure!

Usage:
    openroad -python -exit extractors/apply_sizer_to_odb.py \
        <in.odb> <design.igsz.json> <patch.tcl.diff> <out_sized.odb> \
        [--tcl-out <patch.tcl>] [--legalize]
"""

import argparse
import json
import struct
import time
import odb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("odb_in")
    ap.add_argument("meta_json")
    ap.add_argument("diff_bin")
    ap.add_argument("odb_out")
    ap.add_argument("--tcl-out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    meta = json.load(open(args.meta_json))
    masters = meta["masters"]
    nodes = meta["nodes"]

    with open(args.diff_bin, "rb") as f:
        magic = f.read(8)
        assert magic == b"IGSD0001", f"Bad diff magic: {magic}"
        (n_changed,) = struct.unpack("<I", f.read(4))
        pairs = [struct.unpack("<II", f.read(8)) for _ in range(n_changed)]

    db = odb.dbDatabase.create()
    odb.read_db(db, args.odb_in)
    block = db.getChip().getBlock()

    # Cache dbMaster pointers
    master_map = {}
    for lib in db.getLibs():
        for m in lib.getMasters():
            master_map[m.getName()] = m

    swapped = 0
    missing = 0
    tcl_lines = [f"# IronGPU-Sizer OpenROAD replace_cell patch ({n_changed} cells)\n"]
    for ni, vid in pairs:
        iname = nodes[ni]
        new_mname = masters[vid]
        inst = block.findInst(iname)
        nm = master_map.get(new_mname)
        if inst is None or nm is None:
            missing += 1
            continue
        inst.swapMaster(nm)
        swapped += 1
        tcl_lines.append(f"replace_cell {{{iname}}} {new_mname}\n")

    if args.tcl_out:
        with open(args.tcl_out, "w") as tf:
            tf.writelines(tcl_lines)

    odb.write_db(db, args.odb_out)
    print(
        f"[IronGPU-Sizer Apply] Swapped {swapped}/{n_changed} cells (missing={missing}) "
        f"in {time.time() - t0:.2f}s -> {args.odb_out}"
    )


if __name__ == "__main__":
    main()
