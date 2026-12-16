import Clotho

open Clotho.ISA
open Clotho.Parser
open Clotho.MemModel
open Clotho.Search
open Clotho.WaveSem
open Clotho.CFG
open Clotho.Litmus
open Clotho.Proofs

#print axioms Clotho.Search.searchLitmus_forbidden_sound
#print axioms Clotho.Search.searchLitmus_faulty_sound
#print axioms Clotho.FloatBound.wmma_16x16x16_error_bound
#print axioms Clotho.FloatBound.fused_adam_ema_error_bound
#print axioms Clotho.FlashAttnBound.flash_attn_16x16_error_bound
#print axioms Clotho.CFG.absJoin_preserves_execDiv_left
#print axioms Clotho.Proofs.disjoint_linear_stores

def main (args : List String) : IO Unit := do
  IO.println "========================================================================="
  IO.println "  Clotho v2.0 — Dual-Arch CFG-Fixpoint Formal GPU Verifier in Lean 4"
  IO.println "  Targets: AMD RDNA 3.5 (gfx1151 Strix Halo) & RDNA 4 (gfx1201 R9700)"
  IO.println "========================================================================="
  IO.println ""
  IO.println "[1] Exhaustive Certified Litmus Search (Clotho.Search — all (rf,co) searched):"
  for spec in allSearchSpecs do
    match searchLitmus spec with
    | .forbidden n =>
      IO.println s!"  [FORBIDDEN ✓] {spec.name} (searched {n} execs, 0 admitted)"
    | .allowedSafe _ n =>
      IO.println s!"  [ALLOWED+SAFE] {spec.name} (searched {n} execs, witness certified)"
    | .allowedFaulty _ r wh n =>
      IO.println s!"  [FAULT CAUGHT ✗] {spec.name} (searched {n} execs, dataRace={r}, waitCntHaz={wh})"

  IO.println ""
  IO.println "[2] Real ROCm hipcc -O2 Compiled Kernels (Strix Halo gfx1151 + R9700 gfx1201):"
  let kernels : List (String × String) := [
    ("drc_min_spacing       [R9700 gfx1201]", drcMinSpacingAsm),
    ("lds_reduce_sum        [R9700 gfx1201]", ldsReduceSumGfx1201Asm),
    ("lds_reduce_sum        [Strix gfx1151]", ldsReduceSumGfx1151Asm),
    ("antenna_3d::k_uf_init [R9700 gfx1201]", antennaUfInitAsm),
    ("antenna_3d::compress  [R9700 gfx1201]", antennaUfCompressAsm),
    ("fused_adam_step FP32  [Strix gfx1151]", fusedAdamGfx1151Asm),
    ("fused_adam_step FP32  [R9700 gfx1201]", fusedAdamGfx1201Asm),
    ("wmma_gemm_16x16 F16   [Strix gfx1151]", wmmaGfx1151Asm),
    ("wmma_gemm_16x16 F16   [R9700 gfx1201]", wmmaGfx1201Asm),
    ("BROKEN: Adam FIFO off-by-1 [R9700 gfx1201]", brokenAdamGfx1201FifoAsm),
    ("BROKEN: Adam FIFO off-by-1 [Strix gfx1151]", brokenAdamGfx1151FifoAsm),
    ("BROKEN: WMMA d16_hi WAW    [R9700 gfx1201]", brokenWmmaGfx1201WawAsm),
    ("BROKEN: LDS no lgkmcnt(0)  [Strix gfx1151]", brokenLdsGfx1151NoWaitAsm),
    ("BROKEN: LDS no wait_dscnt  [R9700 gfx1201]", brokenLdsGfx1201NoWaitAsm),
    ("BROKEN: Divergent barrier  [Strix gfx1151]", brokenLdsGfx1151DivBarAsm)
  ]
  for (label, asm) in kernels do
    match parseKernel asm with
    | .error e => IO.println s!"  [PARSE ERR] {label}: {e}"
    | .ok k =>
      let r := verifyKernelSafety k
      let tag := if r.ok then "SAFE ✓" else "FAULT  ✗"
      IO.println s!"  [{tag}] {label} ({k.insts.size} insts, arch={r.arch.display}, bar={r.barriersChecked}, wmma={r.wmmaOpsChecked}, vopd={r.dualOpsChecked})"
      if !r.ok then
        IO.println s!"            loadHaz={r.loadHazards} wawHaz={r.wawHazards} barDs={r.barrierDscntErrs} barDiv={r.barrierDivErrs}"

  for path in args do
    IO.println ""
    IO.println s!"[3] External AMDGPU Assembly File CFG Fixpoint Check: {path}"
    let content ← IO.FS.readFile path
    match parseKernel content with
    | .error e => IO.println s!"  [PARSE ERR] {e}"
    | .ok k =>
      let r := verifyKernelSafety k
      let c := verifyKernelCFG k
      let tag := if c.ok then "CFG-SAFE ✓" else "CFG-FAULT ✗"
      IO.println s!"  [{tag}] {k.name}: {k.insts.size} insts, arch={c.arch.display}, iters={c.fixpointIters}, loops={c.backEdgesFound}, bar={r.barriersChecked}, wmma={r.wmmaOpsChecked}, vopd={r.dualOpsChecked}"
      if !c.ok then
        IO.println s!"            kmHaz={c.kmHazards} loadHaz={c.loadHazards} dsHaz={c.dsHazards} wawHaz={c.wawHazards} wmmaErr={c.wmmaWidthErrs} barDs={c.barrierDscntErrs} barDiv={c.barrierDivErrs}"
