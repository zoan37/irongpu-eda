# Clotho v2.0 — Dual-Architecture Formal GPU Verifier for AMD RDNA 3.5 (`gfx1151`, Strix Halo) & RDNA 4 (`gfx1201`, R9700) in Lean 4

> Inspired by [Lachesis](https://github.com/builtin-pb/Lachesis) (NVIDIA PTX in Lean 4) — **Clotho** (*the sister Fate who spins the thread*) is a **pure Lean 4 (`v4.20.0`, zero Mathlib bloat, builds in `<5 s`, zero `sorry`)** formal ISA, CFG-fixpoint abstract interpreter, scoped memory model, GPU-accelerated axiomatic search engine, WMMA matrix-core, and IEEE-754 error-bound verifier targeting **BOTH AMD Strix Halo (`gfx1151`, RDNA 3.5) and AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4)**.

## Headline Highlights

- **`66 / 66 (100.0%)` Production Kernels CFG-SAFE ✓** across **BOTH Strix Halo (`gfx1151`) and R9700 (`gfx1201`)** (`0` parse errors, `0` CFG faults) — including **`413`-inst FlashAttention (`2× WMMA + Softmax + 2× barriers`)**, **`2,121`-inst `irongpu_holdfix`**, **`2,019`-inst `irongpu_maskverify`**, **`1,946`-inst `irongpu_buffer`**, AND **self-hosting verification of `Clotho-GPU`'s own `5,571`-instruction (`77`-loop) axiomatic search kernel!**
- **Right-Aligned Hardware FIFO Lattice Join (`Clotho/CFG.lean`)**: Exact sound abstract interpretation of RDNA 3.5 `s_waitcnt vmcnt(k) lgkmcnt(k)` & RDNA 4 split `s_wait_loadcnt k`/`dscnt`/`kmcnt` across arbitrary diamond branches & loop back-edges (catches loop-carried back-edge RAW hazards that linear checkers miss!).
- **`Clotho-GPU` (`194.2 MILLION` Axiomatic Executions/sec on R9700, `81.2M/s` on Strix Halo)**: GPU-accelerated parallel 16-event Warshall transitive closure checking **18,662,400 candidate `(rf, co)` executions in `96.1 ms`** on R9700 (`gpu_search/clotho_gpu_search.hip`)!
- **Constructive IEEE-754 FP32, WMMA 16×16×16 & Two-Stage FlashAttention Error-Bound Proofs** ([FloatBound.lean](Clotho/FloatBound.lean), [FlashAttnBound.lean](Clotho/FlashAttnBound.lean)) — validated live on BOTH physical GPUs (`FlashAttention max_err = 8.522e-05 ≤ 5.045e-04` Lean 4 proven bound!).
- **Cross-Vendor Triad Verified**: Same `IronGPU-EDA` kernels formally verified on **AMD Strix Halo (`gfx1151`, Clotho)**, **AMD R9700 (`gfx1201`, Clotho)**, AND **NVIDIA Blackwell `GB10` (Lachesis PTX: `6/6` decoded + certified `clean, checked` in `71 ms`)**!

## Modules

| Module | What it models & proves |
|---|---|
| [Clotho/ISA.lean](Clotho/ISA.lean) & [Clotho/Parser.lean](Clotho/Parser.lean) | Unified dual-arch AST & verbatim ROCm `hipcc -S -O2` assembly parser for `gfx1151` & `gfx1201` (Wave32 `exec_lo`, RDNA 3.5 unified `s_waitcnt`/`s_barrier`, RDNA 4 split `s_wait_*cnt`/`s_barrier_signal`/`wait`, VOPD dual-issue `::`, FP32, WMMA `v_wmma_f32_16x16x16_f16/bf16`, `flat_*`, `scratch_*`, `ds_*`). |
| [Clotho/CFG.lean](Clotho/CFG.lean) | Worklist CFG fixpoint abstract interpreter with **right-aligned slot-by-slot hardware FIFO join** (`fifoJoin`), canonical sorted register sets (`regInsert`), loop-carried back-edge hazard detection, and soundness proofs (`absJoin_preserves_execDiv_left`, axioms `[propext]`). |
| [Clotho/MemModel.lean](Clotho/MemModel.lean) & [Clotho/Search.lean](Clotho/Search.lean) | AMD HSA scoped axiomatic memory model (`Wave < CU < SE < Dev < Sys`) + exhaustive `(rf, co)` litmus search engine (`searchLitmus`) with zero-`sorry` soundness theorems (`[propext, Quot.sound]`). |
| [Clotho/FloatBound.lean](Clotho/FloatBound.lean) & [Clotho/FlashAttnBound.lean](Clotho/FlashAttnBound.lean) | Constructive IEEE-754 FP32 FMA, 16×16×16 WMMA, `fused_adam_step` EMA, and two-stage FlashAttention (`Q·Kᵀ → Softmax → FP16 P·V WMMA`) error-bound proofs. |
| [Clotho/Proofs.lean](Clotho/Proofs.lean) | Zero-`sorry` proofs over 9 verbatim dual-arch kernels + CFG fixpoint proofs + 7 adversarial negative proofs (FIFO off-by-1 on both GPUs, WMMA `d16_hi` WAW, missing `lgkmcnt`/`dscnt`, divergent barrier, and loop-carried back-edge hazard). |
| [gpu_search/clotho_gpu_search.hip](gpu_search/clotho_gpu_search.hip) | GPU-accelerated parallel axiomatic execution search (`194.2M execs/s` on R9700, `81.2M execs/s` on Strix Halo). |
| [hardware/amd_litmus_stress.hip](hardware/amd_litmus_stress.hip), [hardware/amd_dual_litmus.hip](hardware/amd_dual_litmus.hip), [hardware/flash_attn_tile.hip](hardware/flash_attn_tile.hip) | Real-silicon validation harnesses across 12 stress concurrency litmus tests + FP32 FusedAdam + WMMA + FlashAttention on BOTH physical GPUs. |
| [scripts/verify_irongpu_clotho.py](scripts/verify_irongpu_clotho.py) | Batch dual-arch (`gfx1151` + `gfx1201`) compiler & CFG-fixpoint verifier across all production `IronGPU-EDA` engines (`66/66 CFG-SAFE ✓`). |

## Real-Silicon Validation Results (Both Physical GPUs on `bosgame`)

| Test | GPU #0: Strix Halo (`gfx1151`, RDNA 3.5) | GPU #1: R9700 (`gfx1201`, RDNA 4) | Clotho Lean 4 Model |
|---|---|---|---|
| `MP_ScopeDev` / `MP_FenceDev` (16K tight pairs) | `0` weak | `0` weak | `FORBIDDEN ✓` |
| `MP_LDS_WaveBarrier` (16K WGs) | `0` weak | `0` weak | `FORBIDDEN ✓` |
| `SB_SeqCst` / `LB_NoThinAir` / `CoRR` / `WRC_3WG` | `0` weak / `0` inv | `0` weak / `0` inv | `FORBIDDEN ✓` |
| `RMW_Add_Dev` (16,384 threads) & `RMW_CAS_Spinlock` (128 WGs) | `16384/16384`, `128/128` | `16384/16384`, `128/128` | `ATOMICITY / HB ✓` |
| `FusedAdam_FP32_Err` (4,096 elems) | `5.627e-08` | `5.627e-08` | `≤ 1.788e-07 ✓` |
| `WMMA_16x16x16_F16` (`v_wmma_f32_16x16x16_f16`) | `2.086e-07` (8-VGPR) | `1.788e-07` (4-VGPR) | `≤ 1.621e-05 ✓` |
| `FlashAttn_16x16x16` (`2× WMMA + Softmax`) | `8.522e-05` (400 insts) | `8.522e-05` (413 insts) | `≤ 5.045e-04 ✓` |
| `Clotho-GPU` 18.66M-Exec 7-WG Coherence Search | `229.8 ms` (`81.2M/s`) | `96.1 ms` (`194.2M/s`) | `10,886,400 adm, 0 races ✓` |

## Build & Run

```bash
cd formal/clotho
lake build
lake exe clotho-chk
# Batch-verify all IronGPU-EDA kernels across both Strix Halo (gfx1151) & R9700 (gfx1201):
python3 scripts/verify_irongpu_clotho.py
```
