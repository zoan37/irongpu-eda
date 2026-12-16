#!/usr/bin/env python3
"""
Clotho v2.0 Batch CFG-Fixpoint Verifier for IronGPU-EDA Production Kernels
Compiles real IronGPU-EDA `.hip` engines to BOTH:
  - gfx1151 (AMD RDNA 3.5 / Strix Halo)
  - gfx1201 (AMD RDNA 4   / Radeon AI PRO R9700)
extracts every individual kernel `.s` block, and runs `clotho-chk` CFG-fixpoint
verification across every kernel!
"""
import os
import re
import subprocess
import sys
import tempfile

CLOTHO_BIN = os.path.expanduser("~/irongpu-eda/formal/clotho/.lake/build/bin/clotho-chk")
HIPCC = "/opt/rocm/bin/hipcc"
REPO = os.path.expanduser("~/irongpu-eda")

TARGETS = [
    ("signoff/irongpu_antenna_3d.hip",      [f"-I{REPO}/include"]),
    ("signoff/irongpu_buffer.hip",          [f"-I{REPO}/include"]),
    ("signoff/irongpu_cts.hip",             [f"-I{REPO}/include"]),
    ("signoff/irongpu_sizer.hip",           [f"-I{REPO}/include"]),
    ("signoff/irongpu_holdfix.hip",         [f"-I{REPO}/include"]),
    ("signoff/irongpu_maskverify.hip",      []),
    ("formal/clotho/gpu_search/clotho_gpu_search.hip", []),
    ("formal/clotho/hardware/flash_attn_tile.hip", []),
    ("formal/clotho/hardware/amd_dual_litmus.hip", []),
]

ARCHES = ["gfx1151", "gfx1201"]


def extract_kernels(asm_text: str):
    """Extract (kernel_name, kernel_asm_block) pairs from ROCm hipcc -S output."""
    kernels = []
    # Find each `.amdhsa_kernel <name> ... .end_amdhsa_kernel` block and match its preceding label `<name>:`
    lines = asm_text.splitlines()
    # Map label name -> line index
    label_pos = {}
    for idx, line in enumerate(lines):
        m = re.match(r'^([A-Za-z0-9_.$]+):', line)
        if m and not m.group(1).startswith(".L"):
            label_pos[m.group(1)] = idx

    i = 0
    while i < len(lines):
        m = re.match(r'^\s*\.amdhsa_kernel\s+(\S+)', lines[i])
        if m:
            kname = m.group(1)
            end_i = i
            while end_i < len(lines) and ".end_amdhsa_kernel" not in lines[end_i]:
                end_i += 1
            if kname in label_pos and label_pos[kname] < i:
                block_lines = lines[label_pos[kname]:end_i + 1]
                # Filter out non-code assembler directives that appear between instructions
                cleaned = []
                in_meta = False
                for bl in block_lines:
                    s = bl.strip()
                    if s.startswith(".amdhsa_kernel"):
                        in_meta = True
                        cleaned.append(bl)
                    elif s.startswith(".end_amdhsa_kernel"):
                        in_meta = False
                        cleaned.append(bl)
                    elif in_meta:
                        cleaned.append(bl)
                    elif s.startswith((".", ";")) and not s.startswith(".L"):
                        # Skip assembler metadata directives like .cfi_, .loc, .section, .p2align
                        continue
                    else:
                        cleaned.append(bl)
                kernels.append((kname, "\n".join(cleaned)))
            i = end_i + 1
        else:
            i += 1
    return kernels


def main():
    total_kernels = 0
    cfg_safe = 0
    parse_errs = 0
    cfg_faults = 0

    print("=" * 96)
    print("  Clotho v2.0 Batch Production Verification — Strix Halo (gfx1151) + R9700 (gfx1201)")
    print("=" * 96)

    with tempfile.TemporaryDirectory() as tmpdir:
        for rel_src, extra_flags in TARGETS:
            src_path = os.path.join(REPO, rel_src)
            if not os.path.exists(src_path):
                print(f"[SKIP] Missing {rel_src}")
                continue
            for arch in ARCHES:
                out_s = os.path.join(tmpdir, f"{os.path.basename(rel_src)}_{arch}.s")
                cmd = [HIPCC, "-I/opt/rocm/include", "-S", "-O2", "--cuda-device-only",
                       f"--offload-arch={arch}", *extra_flags, src_path, "-o", out_s]
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if res.returncode != 0:
                    print(f"[COMPILE ERR] {rel_src} [{arch}]: {res.stderr.splitlines()[-1] if res.stderr else ''}")
                    continue
                with open(out_s) as f:
                    asm = f.read()
                kernels = extract_kernels(asm)
                print(f"\n>>> {rel_src} [{arch}] — {len(kernels)} kernels extracted:")
                for kname, ktext in kernels:
                    total_kernels += 1
                    kfile = os.path.join(tmpdir, f"{kname}_{arch}.s")
                    with open(kfile, "w") as f:
                        f.write(ktext)
                    run = subprocess.run([CLOTHO_BIN, kfile], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    # Find the [3] verdict line
                    verdict_lines = [ln for ln in run.stdout.splitlines() if "[CFG-SAFE" in ln or "[CFG-FAULT" in ln or "[PARSE ERR]" in ln]
                    vline = verdict_lines[-1].strip() if verdict_lines else "NO OUTPUT"
                    if "[CFG-SAFE" in vline:
                        cfg_safe += 1
                    elif "[PARSE ERR]" in vline:
                        parse_errs += 1
                    else:
                        cfg_faults += 1
                    print(f"    {vline}")

    print("\n" + "=" * 96)
    print(f"  SUMMARY: {cfg_safe}/{total_kernels} CFG-SAFE ✓ | parse_errs={parse_errs} | cfg_faults={cfg_faults}")
    print("=" * 96)
    return 0 if (cfg_faults == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
