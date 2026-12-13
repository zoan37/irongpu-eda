# IronGPU-EDA

**Open-Source Cross-Vendor GPU-Accelerated EDA Signoff & Hardware-Security Verification Suite**
**(AMD ROCm/HIP · NVIDIA CUDA · Apple Silicon Metal 3/4)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`IronGPU-EDA` is a standalone, zero-bloat GPU-accelerated physical-verification, signoff pre-flight, and silicon-security verification suite written in C++17 with native **AMD ROCm/HIP**, **NVIDIA CUDA**, and **Apple Silicon Metal** backends. Built while taping out the open-source **IronSE-02** cryptographic secure element (`1,327,280` MOSFETs, `139.9 MB` GDSII) on GlobalFoundries `GF180MCU` (`wafer.space` `1x0p5`).

> **Honest Scope Note:** `IronGPU-EDA` is engineered as an **ultra-fast pre-flight verification & security-analysis engine** for rapid iterative RTL/layout loops (milliseconds instead of hours). Always run official foundry **KLayout DRC**, **Magic**, and **Netgen LVS** as your final tapeout signoff gate.

---

## Cross-Vendor Architecture

Write GPU EDA kernels once with `include/gpu_compat.h` (HIP/CUDA) plus our native Objective-C++/MSL engine (`metal/irongpu_metal.mm`) for Apple Silicon Unified Memory:

- **AMD ROCm / HIP** (`hipcc` — auto-detects all local GPUs via `rocm_agent_enumerator`, e.g., Radeon AI PRO R9700 `gfx1201`, Radeon 8060S `gfx1151`, MI300X)
- **NVIDIA CUDA** (`nvcc` — verified on NVIDIA DGX Spark `GB10` Blackwell, CUDA 13.0)
- **Apple Silicon Metal** (`clang++ -framework Metal` — verified on 40-core Apple M5 Max with Metal 4 Unified Memory, zero PCIe copy overhead)

---

## Verified 3-Vendor Benchmarks (`IronSE-02` Rev 2.7 Golden: `139.9 MB` GDSII, `23.68M` Edges, `24.54M` Vias, `1.33M` MOSFETs)

| Engine | Workload | AMD R9700 (`HIP`) | NVIDIA DGX Spark `GB10` (`CUDA`) | Apple M5 Max (`Metal 4`) |
| :--- | :--- | :---: | :---: | :---: |
| **`irongpu_gds_audit`** | Zero-dep `139.9 MB` raw GDSII parse + GPU audit (`4.10M` verts, `1.13M` SREFs) | `147.4 ms` (`1.22 ms` GPU) | Verified (`25/25` suite) | **`70.6 ms`** (`4.7 ms` GPU) |
| **`irongpu_drc_v2`** | 10-layer FEOL+BEOL Euclidean polygon-edge DRC (`23.68M` edges) | `219.31 ms` (`0` vios) | Verified (`25/25` suite) | `43.70 ms` (base) / hardened |
| **`irongpu_viadrc`** | 5-layer Contact + Via1–4 cut size & order-independent spacing (`24.54M` cuts) | **`8.18 ms`** (`0` vios) | Verified (`25/25` suite) | Native Metal 4 (`22/22` suite) |
| **`irongpu_enclose`** | 9-rule 3D Via-in-Metal enclosure + exact ray-cast containment (`24.54M` cuts) | `122.39 ms` (`0` vios) | Verified (`25/25` suite) | Native Metal 4 (`22/22` suite) |
| **`irongpu_density`** | 7-layer Green's-Theorem exact scanline + diagonal trapezoid CMP density | **`47.30 ms`** (`7/7` global) | Verified (`25/25` suite) | — (HIP/CUDA) |
| **`irongpu_antenna_v2`** | Diode-clamped GF180MCU ANT.16 (`68,119` routed nets, `362` diodes) | **`0.97 ms`** | Verified (`25/25` suite) | **`2.77 ms`** |
| **`irongpu_lvs`** | 16-round Weisfeiler-Lehman LVS pre-check (`1.33M` MOSFETs / `2.83M` edges) | **`12.40 ms`** (`0` diff) | Verified (`25/25` suite) | **`20.43 ms`** (`0` diff) |
| **`irongpu_fuzz`** | Post-route gate-level fuzzing (`4×` AMD R9700 multi-GPU peak) | **`7.07T` gate-evals/s** | Supported (`CUDA`) | — |
| **`irongpu_drc_engine`** | **Foundry-agnostic multi-primitive GPU DRC** (`98`-rule GF180MCU deck + SKY130 sample: `WIDTH`, `SPACE`, `WIDE_SPACE >10 µm`, `MIN_AREA`, `SEPARATION`, `ENCLOSING`, `FORBIDDEN_OVERLAP`, `≥4×4 VIA_ARRAY`) | **`492.95 ms`** (`0` vios, `33` live Rev 2.7 rules) | Verified (`30/30` suite) | — (HIP/CUDA) |
| **Adversarial Suite** | Self-contained `tests/test_diff_equiv.py` (clean + P0/P1 fault injection) | **`30 / 30 PASS`** | **`30 / 30 PASS`** | **`22 / 22 PASS`** |

---

## Tool Inventory (28 GPU Engines + Extractors + Orchestrator)

### Physical Verification & Signoff Pre-Flight (`signoff/`, `decks/`, `metal/`)
- **`irongpu_drc_engine`** — **Foundry-agnostic declarative GPU DRC engine** reading external `.deck` rule files (`decks/gf180mcuD_5lm_11k.deck` with 98 official GF180MCU rules; `decks/sky130A_sample.deck` for SkyWater SKY130). Executes 8 reusable GPU primitives (`WIDTH`, `SPACE`, `WIDE_SPACE >10 µm`, `MIN_AREA`, `SEPARATION`, `ENCLOSING`, `FORBIDDEN_OVERLAP`, `≥4×4 VIA_ARRAY`) with per-layer VRAM spatial-hash caching.
- **`irongpu_gds_audit`** — Zero-dependency native C++17 + GPU raw binary GDSII stream auditor (verifies `ENDLIB` integrity, picometer-exact `5 nm` manufacturing grid including SREF/AREF placements, origin-shifted zero-area polygons, acute angles, and exact rectangular Contact/Via1–4 cut shapes).
- **`irongpu_drc_v2`** — 10-layer FEOL+BEOL (`Nwell`, `COMP`, `Poly2`, `Pplus`, `Nplus`, `Metal1–5`) true merged polygon-edge DRC with full Euclidean segment-to-segment spacing (catching corner-to-corner and 45° diagonal violations) and same-polygon width/notch checks.
- **`irongpu_viadrc`** — 5-layer Contact & Via1–4 exact cut size (`CO.1`, `V1–4.1`) and order-independent boundary-safe Euclidean spacing (`CO.2a`, `V1–4.2a`).
- **`irongpu_enclose`** — 9-rule cross-layer 3D Via-in-Metal enclosure (`CO.6`, `V1.3–V4.4`) with exact nearest-edge-to-the-right ray-cast containment proof (catches floating vias outside all metal AND vias inside metal holes).
- **`irongpu_density`** — 7-layer exact Green's-Theorem scanline + diagonal-trapezoid CMP density with 2D integral-image `400×400 µm` sliding windows (including far-edge aligned margins).
- **`irongpu_antenna_v2`** — GF180MCU 5LM 11K (`{0.54, 0.55, 0.55, 0.55, 1.10} µm`) cumulative sidewall plasma-charging ANT.16 verifier with race-free GPU `atomicMax`.
- **`irongpu_lvs`** — 16-round GPU 1-WL (Weisfeiler-Lehman) bipartite graph color-refinement LVS pre-check.
- **`irongpu_sta` / `irongpu_mc` / `irongpu_clock` / `irongpu_ir` / `irongpu_temp` / `irongpu_xtalk` / `irongpu_aging` / `irongpu_radiation` / `irongpu_fib` / `irongpu_route` / `irongpu_synth` / `irongpu_place.py`** — Multi-corner STA, 1M-die Monte Carlo yield, 100K-die hold-clock skew, 40K-node Red-Black SOR IR-drop PDE, 3D thermal PDE, Metal1–5 capacitive crosstalk, 100-year HCI/BTI/EM aging, cosmic-ray SEU/SET, 3D FIB cone shielding, global routing congestion, and GPU synthesis/placement.

### Silicon-Security Verification (`security/`)
- **`irongpu_sim`** — Parallel gate-level FF×cycle and combinational-SET fault-injection simulator.
- **`irongpu_3laser`** — Exhaustive 3-beam simultaneous multi-spot laser fault injection across dual-rail security state.
- **`irongpu_lasermap`** — Physical `(x, y)` `2–250 µm` Gaussian laser-spot multi-FF upset mapper.
- **`irongpu_auth_audit`** — Exhaustive state-transition authentication & lockstep bypass verifier.
- **`irongpu_fuzz`** — Massive multi-die parallel post-route gate-level security fuzzer (scales linearly to `7.07T` gate-evals/s on 4× R9700).
- **`irongpu_em` / `irongpu_cpa` / `irongpu_sidechannel`** — 640-probe spatial Micro-EM TVLA, Hamming-distance CPA key-recovery attack, and switching side-channel leak auditor.

---

## Quick Start

### 1. Build (Auto-Detects AMD ROCm/HIP, NVIDIA CUDA, or Apple Silicon Metal)
```bash
git clone https://github.com/zoan37/irongpu-eda.git
cd irongpu-eda
make -j$(nproc)          # Linux: auto-selects hipcc or nvcc; macOS: auto-selects Metal
```
Explicit backend selection:
```bash
make BACKEND=hip   -j8   # AMD ROCm (auto-detects all local gfx* targets)
make BACKEND=cuda  -j8   # NVIDIA CUDA (override CUDA_ARCH=sm_89, etc. if needed)
make BACKEND=metal       # Apple Silicon macOS (builds build/irongpu_metal)
```

### 2. Run the Self-Contained Adversarial Regression Suite
No external PDK or GDSII required — synthesizes clean + adversarial mutant fixtures in a temporary directory and verifies every engine fails closed and catches every P0 geometry/stream/netlist fault:
```bash
# Linux (AMD HIP or NVIDIA CUDA)
python3 tests/test_diff_equiv.py --backend hip  --build-dir build --gpu 0
python3 tests/test_diff_equiv.py --backend cuda --build-dir build --gpu 0

# macOS (Apple Silicon Metal)
python3 tests/test_diff_equiv.py --backend metal --build-dir build
```

### 3. Run the Pre-Flight Orchestrator on a GF180MCU Tapeout Run
```bash
python3 precheck/irongpu_precheck.py \
  --run-dir /path/to/librelane/runs/my_tapeout \
  --gpu-dir build \
  --data-dir /path/to/extracted_bins \
  --prefix mychip \
  --slot 1x0p5 \
  --gpu 0
```
On macOS Apple Silicon:
```bash
./build/irongpu_metal gds     /path/to/chip_top.gds
./build/irongpu_metal drc     /path/to/edges_dir
./build/irongpu_metal viadrc  /path/to/vias_dir
./build/irongpu_metal enclose /path/to/vias_dir /path/to/edges_dir
./build/irongpu_metal antenna /path/to/antenna_v2.bin
./build/irongpu_metal lvs     /path/to/lvs.bin
```

---

## 3-Engine Adversarial Hardening

Prior to release, `irongpu-eda` underwent an independent 3-engine adversarial code, geometry, concurrency, and foundry-rule audit (Antigravity + Claude Code + Codex). Key hardened guarantees verified by `tests/test_diff_equiv.py`:
- **Fail-closed everywhere:** Missing/empty directories, truncated GDSII streams (missing `ENDLIB`), and missing/corrupt graph files exit non-zero (`rc=1`).
- **Floating-via & hole-via containment:** `irongpu_enclose` proves every via center lies strictly inside a merged metal region via exact nearest-edge-to-the-right ray casting before checking side/EOL/corner clearances.
- **Corner-to-corner & 45° Euclidean DRC:** `irongpu_drc_v2` expands spatial queries in both axes and checks exact Euclidean segment-to-segment distance across all edges (`dir 0..4`).
- **Order-independent via spacing:** `irongpu_viadrc` expands lower spatial hash bounds by `min_s_nm + max_via_dim` with negative-safe floor division (`gpu_floor_div`), eliminating hash-boundary blind zones regardless of input order or coordinate origin.
- **Diagonal-safe density & window enforcement:** `irongpu_density` splits diagonal edges into exact per-pixel trapezoids, aligns far-edge windows to cover right/top die margins, and enforces both global and window bounds.
- **Volta+ & Wave32/Wave64 safety:** `gpu_compat.h` uses `__activemask()` + active-leader election on CUDA, checks every kernel launch via `HIP_CHECK_LAUNCH()`, and compiles with zero warnings across `hipcc`, `nvcc`, and `clang++`.

---

## Known Limitations & Roadmap

- **Not a replacement for foundry signoff decks:** GF180MCU `gf180mcuD` contains 400+ contextual rules (voltage-dependent 5V `COMP`/`Poly2` rules, wide-metal `>10 µm` spacing, `≥4×4` dense via-array spacing, `Nwell` different-potential spacing, `CO.4`/`CO.5` FEOL contact enclosure, and per-layer disconnected-island antenna connectivity). Use `IronGPU-EDA` for instant engineering feedback and always gate final tapeouts with official `wafer.space` KLayout + Magic + Netgen.
- **1-WL LVS:** 16-round 1-WL catches practical netlist swaps/opens/shorts in milliseconds, but 1-WL is theoretically incomplete on highly regular symmetric rings without backtracking bijection verification; use Netgen for final LVS signoff.

---

## License

MIT License — see [LICENSE](LICENSE).
