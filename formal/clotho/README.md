# Clotho v1.0 — Dual-Architecture Formal Verifier for AMD RDNA 3.5 (`gfx1151`, Strix Halo) & RDNA 4 (`gfx1201`, R9700) in Lean 4

> Inspired by [Lachesis](https://github.com/builtin-pb/Lachesis) (NVIDIA PTX in Lean 4) — **Clotho** (*the sister Fate who spins the thread*) is a **pure Lean 4 (`v4.20.0`, zero Mathlib bloat, builds in `<5 s`, zero `sorry`)** formal ISA, scoped memory model, FIFO wait-counter, VOPD dual-issue, WMMA matrix-core, and IEEE-754 error-bound verifier targeting **BOTH AMD Strix Halo (`gfx1151`, RDNA 3.5) and AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4)**.

## Architecture & Modules

| Module | What it models & proves |
|---|---|
| [Clotho/ISA.lean](Clotho/ISA.lean) & [Clotho/Parser.lean](Clotho/Parser.lean) | Unified AST & verbatim ROCm `hipcc -S -O2` assembly parser for **both `gfx1151` and `gfx1201`**: Wave32 `exec_lo`, RDNA 3.5 `s_waitcnt vmcnt(N) lgkmcnt(M)` & `s_barrier` vs RDNA 4 split `s_wait_loadcnt`/`storecnt`/`dscnt`/`kmcnt` & `s_barrier_signal`/`wait`, **VOPD dual-issue (`::`)**, FP32 VALU/SALU, **WMMA 16×16×16 (`v_wmma_f32_16x16x16_f16/bf16`)**, and auto-arch detection. |
| [Clotho/MemModel.lean](Clotho/MemModel.lean) | AMD HSA / RDNA scoped axiomatic memory model (`Wave < CU < SE < Dev < Sys`), mutually-inclusive scoped synchronization, `SCPerLoc`, `Atomicity`, `NoThinAir`, heterogeneous scope `DataRace`, and `WaitCntHazard`. |
| [Clotho/Search.lean](Clotho/Search.lean) | Exhaustive automatic `(rf, co)` litmus execution search engine (`searchLitmus`) with zero-`sorry` soundness theorems (`searchLitmus_forbidden_sound`, `searchLitmus_faulty_sound`, `searchLitmus_safe_sound`, axioms `[propext, Quot.sound]` only!). |
| [Clotho/WaveSem.lean](Clotho/WaveSem.lean) | Exact **hardware FIFO wait-counter queues** (`drainFifo q k`, supporting partial waits like `vmcnt(3/2/1/0)` and `s_wait_loadcnt 0x4/0x3/0x2/0x1/0x0`), VOPD simultaneous source checking, RDNA 4 `d16_hi_b16` WAW hazard checking, arch-specific WMMA operand width checking (`8` VGPRs on `gfx1151` vs `4` VGPRs on `gfx1201`), and Wave32 operational interpreter. |
| [Clotho/FloatBound.lean](Clotho/FloatBound.lean) | Constructive IEEE-754 FP32 & 16×16×16 WMMA rounding error-bound proofs (`wmma_16x16x16_error_bound`, `fused_adam_ema_error_bound`, axioms `[propext, Quot.sound]` only!). |
| [Clotho/Proofs.lean](Clotho/Proofs.lean) | Zero-`sorry` proofs over **9 real compiled `hipcc -O2` kernels** across `gfx1151` & `gfx1201` (`drc_min_spacing`, `lds_reduce_sum` ×2, `irongpu_antenna_3d::k_uf_init` & `k_uf_compress` loop, `fused_adam_step` FP32 ×2, `wmma_gemm_16x16` ×2) + **6 adversarial negative proofs** (catching off-by-one FIFO wait-counter bugs, WMMA WAW races, missing `lgkmcnt`/`dscnt`, and divergent barriers). |
| [hardware/amd_dual_litmus.hip](hardware/amd_dual_litmus.hip) | Real-silicon validation harness run directly on **physical Strix Halo (`gfx1151`) AND physical R9700 (`gfx1201`)**. |

## Real-Silicon Validation Results (Both Physical GPUs on `bosgame`)

| Test | GPU #0: Strix Halo (`gfx1151`, RDNA 3.5) | GPU #1: R9700 (`gfx1201`, RDNA 4) | Clotho Lean 4 Model |
|---|---|---|---|
| `MP_ScopeDev_CrossWG` (65,536 WG pairs) | `0` weak (`34,741` sync) | `0` weak (`38,258` sync) | `FORBIDDEN ✓` |
| `MP_LDS_Barrier` (65,536 WGs) | `0` weak (`s_barrier`) | `0` weak (`s_barrier_signal/wait`) | `FORBIDDEN ✓` |
| `AtomicAdd_Dev` (8,192 threads) | `8192 / 8192` | `8192 / 8192` | `ATOMICITY ✓` |
| `FusedAdam_FP32_Err` (4,096 elems) | `5.627e-08` | `5.627e-08` | `≤ 1.788e-07 ✓` |
| `WMMA_16x16x16_F16` (`v_wmma_f32_16x16x16_f16`) | `2.086e-07` (8-VGPR) | `1.788e-07` (4-VGPR) | `≤ 1.621e-05 ✓` |
| `drc_min_spacing` Wave32 parity | `[1,0,1,0,1]` exact | `[1,0,1,0,1]` exact | `BIT-EXACT ✓` |

## Build & Run

```bash
cd formal/clotho
lake build
lake exe clotho-chk
# Verify any external ROCm hipcc -S --offload-arch=gfx1151 or gfx1201 .s file:
lake exe clotho-chk /path/to/kernel.s
```
