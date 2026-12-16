# Clotho — Formal Model of AMD RDNA 4 (`gfx1201`, Radeon AI PRO R9700) in Lean 4

> Inspired by [Lachesis](https://github.com/builtin-pb/Lachesis) (NVIDIA PTX in Lean 4) — **Clotho** (*the sister Fate who spins the thread*) formalizes **AMD RDNA 4 (`gfx1201`) Wave32 assembly & the AMD HSA scoped memory model** in pure Lean 4 (`v4.20.0`, zero Mathlib bloat, builds in `<5 seconds`, **zero `sorry`**).

## What Clotho Models & Proves

1. **RDNA 4 (`gfx1201`) ISA & Real ROCm Assembly Parser** ([Clotho/ISA.lean](Clotho/ISA.lean), [Clotho/Parser.lean](Clotho/Parser.lean)):
   - Parses real `.s` assembly emitted by `/opt/rocm/bin/hipcc -S -O2 --cuda-device-only --offload-arch=gfx1201`.
   - Models RDNA 4-specific hardware features:
     - **Wave32 lane masking** (`exec_lo`, `vcc_lo`, `v_cmpx_*`, `s_and_not1_b32 exec_lo`, `s_or_b32 exec_lo`)
     - **Split RDNA 4 wait counters** (`s_wait_kmcnt`, `s_wait_loadcnt`, `s_wait_storecnt`, `s_wait_dscnt`, `s_wait_loadcnt_dscnt`)
     - **Split RDNA 4 workgroup barriers** (`s_barrier_signal -1` / `s_barrier_wait -1`) and cache ops (`global_inv scope:SCOPE_SE`)
     - **Explicit HSA memory scopes** (`SCOPE_CU`, `SCOPE_SE`, `SCOPE_DEV`, `SCOPE_SYS`)

2. **AMD HSA / RDNA 4 Scoped Axiomatic Memory Model** ([Clotho/MemModel.lean](Clotho/MemModel.lean), [Clotho/Litmus.lean](Clotho/Litmus.lean)):
   - Formalizes mutually-inclusive scoped synchronization (`mutuallyInScope`), `SCPerLoc`, `Atomicity`, `NoThinAir`, `DataRace` (including heterogeneous `SCOPE_CU` cross-workgroup races!), and RDNA 4 `WaitCntHazard`.
   - Proves `checkSafeExecs_iff` (soundness & completeness of the decidable verifier) and decides **11 RDNA 4 concurrency & wait-counter litmus tests** with zero `sorry`.

3. **Real Physical R9700 (`gfx1201`) Hardware Validation** ([hardware/r9700_litmus.hip](hardware/r9700_litmus.hip)):
   - Cross-validates Clotho's Lean 4 litmus verdicts directly on a physical **AMD Radeon AI PRO R9700 (`gfx1201`)** across 65,536 concurrent workgroup pairs per test:
     - `MP_ScopeDev_CrossWG`: `0 / 65,536` weak outcomes (`VERIFIED`)
     - `MP_LDS_SplitBarrier`: `0 / 65,536` weak outcomes (`VERIFIED`)
     - `AtomicAdd_Dev_Coherence`: `8192 / 8192` exact (`0` lost updates)
     - `drc_min_spacing`: `[1,0,1,0,1]` bit-exact match with Clotho's Lean 4 Wave32 interpreter!

4. **Zero-`sorry` Proofs on Real Compiled `IronGPU-EDA` Kernels** ([Clotho/Proofs.lean](Clotho/Proofs.lean)):
   - `drc_min_spacing` (39 RDNA 4 insts): WaitCnt-safe, unbounded disjoint-store race-free (`∀ wg1 l1 wg2 l2`), OOB-free, bit-exact functional proof on real parsed machine code.
   - `lds_reduce_sum` (61 RDNA 4 insts): Proves convergent `exec_lo` restoration & `s_wait_dscnt` drainage before both `s_barrier_signal`/`s_barrier_wait` pairs, plus `SCOPE_DEV` atomic reduction.
   - `signoff/irongpu_antenna_3d.hip::k_uf_init` (20 insts) & `k_uf_compress` (39 insts, real Wave32 `s_and_not1_b32 exec_lo` pointer-chasing Union-Find loop!): Proved WaitCnt-safe, OOB-free, terminating, and functionally exact (`[1,2,3,3,5,5] → [3,3,3,3,5,5]`).
   - **3 Adversarial Negative Proofs**: Proves Clotho catches deleted `s_wait_loadcnt`, deleted `s_wait_dscnt`, and divergent `s_barrier_signal`/`s_barrier_wait` deadlocks!

## Build & Run

```bash
cd formal/clotho
lake build
lake exe clotho-chk
# Optional: check any external hipcc -S --offload-arch=gfx1201 .s kernel file:
lake exe clotho-chk /path/to/kernel_gfx1201.s
```
