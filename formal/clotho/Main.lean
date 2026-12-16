import Clotho

open Clotho.ISA
open Clotho.Parser
open Clotho.MemModel
open Clotho.WaveSem
open Clotho.Litmus
open Clotho.Proofs

def main (args : List String) : IO Unit := do
  IO.println "======================================================================"
  IO.println "  Clotho v0.1 — Formal Model of AMD RDNA 4 (gfx1201, R9700) in Lean 4"
  IO.println "======================================================================"
  IO.println ""
  IO.println "[1] RDNA 4 Scoped Memory Model Litmus Suite (11 formal verdicts):"
  for (name, ex, expect) in allLitmusTests do
    let adm := isAdmitted ex
    let race := hasDataRace ex
    let wcnt := hasWaitCntHazard ex
    let verdict :=
      if !adm then "FORBIDDEN"
      else if wcnt && race then "ADMITTED + WAITCNT_HAZARD + DATA_RACE"
      else if wcnt then "ADMITTED + WAITCNT_HAZARD"
      else if race then "ADMITTED + DATA_RACE"
      else "ADMITTED + SAFE"
    IO.println s!"  - {name}"
    IO.println s!"      Verdict: {verdict}   ({expect})"

  IO.println ""
  IO.println "[2] Real ROCm hipcc -O2 --offload-arch=gfx1201 Kernel Verification:"
  for (label, asm) in [
    ("drc_min_spacing (REAL R9700 .s)", drcMinSpacingAsm),
    ("lds_reduce_sum  (REAL R9700 .s)", ldsReduceSumAsm),
    ("irongpu_antenna_3d::k_uf_init     (REAL PROD R9700 .s)", antennaUfInitAsm),
    ("irongpu_antenna_3d::k_uf_compress (REAL PROD R9700 .s loop!)", antennaUfCompressAsm),
    ("BROKEN: drc_min_spacing missing s_wait_loadcnt", brokenNoWaitLoadcntAsm),
    ("BROKEN: lds_reduce_sum missing s_wait_dscnt", brokenNoWaitDscntAsm),
    ("BROKEN: lds_reduce_sum divergent barrier", brokenDivergentBarrierAsm)
  ] do
    match parseKernel asm with
    | .error e => IO.println s!"  [PARSE ERR] {label}: {e}"
    | .ok k =>
      let r := verifyRDNA4Safety k
      let tag := if r.ok then "SAFE ✓" else "FAULT CAUGHT ✗"
      IO.println s!"  [{tag}] {label} ({k.insts.size} RDNA4 insts, barriers={r.barriersChecked}, devAtomics={r.devAtomicsFound})"
      if !r.ok then
        IO.println s!"      kmHaz={r.kmHazards} loadHaz={r.loadHazards} dsHaz={r.dsHazards} barDs={r.barrierDscntErrs} barDiv={r.barrierDivErrs}"

  -- Optional CLI mode: pass a real `.s` file path to verify on the fly!
  for path in args do
    IO.println ""
    IO.println s!"[3] External RDNA 4 Assembly File Check: {path}"
    let content ← IO.FS.readFile path
    match parseKernel content with
    | .error e => IO.println s!"  [PARSE ERR] {e}"
    | .ok k =>
      let r := verifyRDNA4Safety k
      let tag := if r.ok then "SAFE ✓" else "FAULT CAUGHT ✗"
      IO.println s!"  [{tag}] {k.name}: {k.insts.size} insts, barriers={r.barriersChecked}, devAtomics={r.devAtomicsFound}"
      if !r.ok then
        IO.println s!"      kmHaz={r.kmHazards} loadHaz={r.loadHazards} dsHaz={r.dsHazards} barDs={r.barrierDscntErrs} barDiv={r.barrierDivErrs}"
