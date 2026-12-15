#!/usr/bin/env python3
"""Post-process nextpnr-himbaechel --write JSON after IronGPU-FPGA --run:
  1. Strip synthetic BLOCKER_LUT cells (used only during routing)
  2. Inject NEXTPNR_BEL + BEL_STRENGTH from IronGPU-FPGA-Place (when --placer static is used)
  3. Inject ROUTING strings from IronGPU-FPGA-Route (when ctx.route() is bypassed)
  4. Emit clean gowin_pack-ready JSON!

Usage:
  python3 extractors/pack_irongpu_fpga.py raw_pnr.json fpga_state.json final_pnr.json
  gowin_pack -d GW2A-18C -o design.fs final_pnr.json
"""
import json
import sys


def main():
    if len(sys.argv) != 4:
        print(f"Usage: {sys.argv[0]} <raw_pnr.json> <fpga_state.json> <out_pnr.json>", file=sys.stderr)
        sys.exit(2)

    raw_path, state_path, out_path = sys.argv[1:4]
    with open(raw_path) as f:
        d = json.load(f)
    with open(state_path) as f:
        st = json.load(f)

    rmap = st["routing"] if "routing" in st else st
    bmap = st.get("bels", {})

    top = d["modules"]["top"]
    cells = top["cells"]
    rem = [k for k, v in cells.items() if v.get("type") == "BLOCKER_LUT"]
    for k in rem:
        del cells[k]

    pbels = 0
    for cname, c in cells.items():
        if cname in bmap:
            bel, bs = bmap[cname]
            attrs = c.setdefault("attributes", {})
            attrs["NEXTPNR_BEL"] = bel
            attrs["BEL_STRENGTH"] = f"{int(bs):032b}"
            pbels += 1

    patched, blanked = 0, 0
    for nname, nd in top["netnames"].items():
        attrs = nd.setdefault("attributes", {})
        if nname in rmap:
            attrs["ROUTING"] = rmap[nname]
            patched += 1
        elif "ROUTING" not in attrs:
            attrs["ROUTING"] = " "
            blanked += 1

    with open(out_path, "w") as f:
        json.dump(d, f)

    print(
        f"[IronGPU-FPGA] Stripped {len(rem)} BLOCKER_LUTs | "
        f"Injected {pbels:,}/{len(cells):,} BELs + {patched:,}/{len(top['netnames']):,} ROUTINGs "
        f"(blanked {blanked}) -> {out_path}"
    )


if __name__ == "__main__":
    main()
