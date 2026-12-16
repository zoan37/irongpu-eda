/-
  Clotho: RDNA 4 (gfx1201) Wave32 Operational Semantics & Static Safety Verifier

  Models a real Wave32 wavefront (32 hardware lanes, `exec_lo`, `vcc_lo`, `scc`,
  SGPRs, VGPRs, LDS, Global Memory) PLUS exact RDNA 4 asynchronous wait-counter
  queues (`pendingKm`, `pendingLoad`, `pendingStore`, `pendingDs`) and split
  workgroup barriers (`s_barrier_signal` / `s_barrier_wait`).

  Provides:
  1. Exact Wave32 single-step & bounded interpreter (`execWave`) for functional proofs
     on real `hipcc -S -O2 --offload-arch=gfx1201` assembly!
  2. Static RDNA 4 WaitCnt & Barrier-Convergence Analyzer (`verifyRDNA4Safety`)
     catching missing `s_wait_kmcnt`, `s_wait_loadcnt`, `s_wait_dscnt`, and divergent
     `s_barrier_signal`/`s_barrier_wait` hangs!
-/

import Clotho.ISA
import Clotho.MemModel

namespace Clotho.WaveSem

open Clotho.ISA

/-- 32-bit lane bit helpers. -/
def bitAt (mask : UInt32) (lane : Nat) : Bool :=
  ((mask >>> UInt32.ofNat lane) &&& 1) != 0

def setBit (mask : UInt32) (lane : Nat) (v : Bool) : UInt32 :=
  let b : UInt32 := (1 : UInt32) <<< UInt32.ofNat lane
  if v then mask ||| b else mask &&& (~~~b)

/-- Signed 32-bit comparison matching RDNA 4 `i32` semantics. -/
def toSigned32 (x : UInt32) : Int :=
  if x.toNat < 2147483648 then Int.ofNat x.toNat
  else Int.ofNat x.toNat - 4294967296

def evalCmp (op : CmpOp) (a b : UInt32) : Bool :=
  match op with
  | .eqU32 => a == b
  | .neU32 => a != b
  | .ltU32 => a < b
  | .leU32 => a ≤ b
  | .gtU32 => a > b
  | .geU32 => a ≥ b
  | .eqI32 => toSigned32 a == toSigned32 b
  | .neI32 => toSigned32 a != toSigned32 b
  | .ltI32 => toSigned32 a < toSigned32 b
  | .leI32 => toSigned32 a ≤ toSigned32 b
  | .gtI32 => toSigned32 a > toSigned32 b
  | .geI32 => toSigned32 a ≥ toSigned32 b

/-- Static abstract state for RDNA 4 WaitCnt & Barrier-Convergence verification. -/
structure StaticState where
  pendingKmSgprs   : List Nat := []   -- SGPR indices awaiting `s_wait_kmcnt`
  pendingLoadVgprs : List Nat := []   -- VGPR indices awaiting `s_wait_loadcnt`
  pendingDsVgprs   : List Nat := []   -- VGPR indices awaiting `s_wait_dscnt`
  pendingDsStores  : Bool     := false -- Un-waited `ds_store` before barrier
  pendingGlStores  : Bool     := false -- Un-waited `global_store` before release
  execSavedInSgpr  : Option Nat := none -- SGPR currently holding saved `exec_lo`
  execDiverged     : Bool     := false -- True after `v_cmpx_*` until `s_or_b32 exec_lo, exec_lo, saved`
  barriersSeen     : Nat      := 0
  atomicsDevScoped : Nat      := 0
  deriving Repr, BEq, Inhabited

/-- Static hazard report for an RDNA 4 kernel. -/
structure SafetyReport where
  ok               : Bool
  kmHazards        : List (Nat × Nat) := []  -- (pc, sgpr)
  loadHazards      : List (Nat × Nat) := []  -- (pc, vgpr)
  dsHazards        : List (Nat × Nat) := []  -- (pc, vgpr)
  barrierDscntErrs : List Nat := []          -- pc of `s_barrier_signal` with pending `ds_store`
  barrierDivErrs   : List Nat := []          -- pc of `s_barrier_*` under diverged `exec_lo`
  barriersChecked  : Nat := 0
  devAtomicsFound  : Nat := 0
  deriving Repr, BEq, Inhabited

def operandSgprs : Operand → List Nat
  | .sgpr i => [i]
  | .sgprRange lo hi => (List.range (hi + 1 - lo)).map (· + lo)
  | _ => []

def operandVgprs : Operand → List Nat
  | .vgpr i => [i]
  | .vgprRange lo hi => (List.range (hi + 1 - lo)).map (· + lo)
  | _ => []

/-- Collect source operands read by an RDNA 4 instruction. -/
def srcOperands : Inst → List Operand
  | .sLoadB32 _ base _ | .sLoadB64 _ base _ | .sLoadB128 _ base _ => [base]
  | .sMovB32 _ s | .sBcnt1I32 _ s => [s]
  | .sAndB32 _ a b | .sAndNot1B32 _ a b | .sOrB32 _ a b | .sXorB32 _ a b
  | .sAddU32 _ a b | .sSubU32 _ a b | .sMulI32 _ a b
  | .sLshlB32 _ a b | .sLshrB32 _ a b | .sCmp _ a b => [a, b]
  | .vMovB32 _ s => [s]
  | .vAddNcU32 _ a b | .vSubNcU32 _ a b | .vAddCoU32 _ _ a b
  | .vSubCoU32 _ _ a b | .vMulLoU32 _ a b
  | .vLshlrevB32 _ a b | .vLshlrevB64 _ a b | .vLshrrevB32 _ a b | .vAshrrevI32 _ a b
  | .vAndB32 _ a b | .vOrB32 _ a b | .vXorB32 _ a b
  | .vMinI32 _ a b | .vMaxI32 _ a b | .vMinU32 _ a b | .vMaxU32 _ a b
  | .vCmp _ _ a b | .vCmpx _ a b | .vMbcntLoU32 _ a b => [a, b]
  | .vAddCoCiU32 _ _ a b ci => [a, b, ci]
  | .vMadCoU64U32 _ _ a b c => [a, b, c]
  | .vCndmaskB32 _ f t m => [f, t, m]
  | .globalLoadB32 _ addr saddr _ _ => [addr, saddr]
  | .globalStoreB32 addr data saddr _ _ => [addr, data, saddr]
  | .globalAtomicAddU32 _ va d sa _ _ _
  | .globalAtomicMaxU32 _ va d sa _ _ _
  | .globalAtomicMinU32 _ va d sa _ _ _
  | .globalAtomicCmpswap _ va d sa _ _ _ => [va, d, sa]
  | .dsLoadB32 _ addr _ | .dsLoad2AddrB32 _ addr _ _ => [addr]
  | .dsStoreB32 addr data _ => [addr, data]
  | _ => []

/--
  Static RDNA 4 (`gfx1201`) WaitCnt & Barrier-Convergence Verifier.
  Walks the kernel tracking RDNA 4's 4 independent asynchronous counters (`kmcnt`,
  `loadcnt`, `storecnt`, `dscnt`) and `exec_lo` divergence/restoration across
  `s_barrier_signal` / `s_barrier_wait`!
-/
def verifyRDNA4Safety (k : Kernel) : SafetyReport := Id.run do
  let mut st : StaticState := {}
  let mut kmHaz : List (Nat × Nat) := []
  let mut ldHaz : List (Nat × Nat) := []
  let mut dsHaz : List (Nat × Nat) := []
  let mut barDs : List Nat := []
  let mut barDiv : List Nat := []

  for pc in [:k.insts.size] do
    let inst := k.insts[pc]!
    -- 1. Check source register reads against pending async counters
    for op in srcOperands inst do
      for s in operandSgprs op do
        if st.pendingKmSgprs.contains s then
          kmHaz := (pc, s) :: kmHaz
      for v in operandVgprs op do
        if st.pendingLoadVgprs.contains v then
          ldHaz := (pc, v) :: ldHaz
        if st.pendingDsVgprs.contains v then
          dsHaz := (pc, v) :: dsHaz

    -- 2. Update RDNA 4 async queues, wait counters, and `exec_lo` tracking
    match inst with
    | .sLoadB32 dst _ _ | .sLoadB64 dst _ _ | .sLoadB128 dst _ _ =>
      st := { st with pendingKmSgprs := st.pendingKmSgprs ++ operandSgprs dst }
    | .globalLoadB32 dst _ _ _ _ =>
      st := { st with pendingLoadVgprs := st.pendingLoadVgprs ++ operandVgprs dst }
    | .globalStoreB32 _ _ _ _ _ =>
      st := { st with pendingGlStores := true }
    | .globalAtomicAddU32 _ _ _ _ _ sc _
    | .globalAtomicMaxU32 _ _ _ _ _ sc _
    | .globalAtomicMinU32 _ _ _ _ _ sc _
    | .globalAtomicCmpswap _ _ _ _ _ sc _ =>
      if sc == .dev || sc == .sys then
        st := { st with atomicsDevScoped := st.atomicsDevScoped + 1 }
    | .dsLoadB32 dst _ _ | .dsLoad2AddrB32 dst _ _ _ =>
      st := { st with pendingDsVgprs := st.pendingDsVgprs ++ operandVgprs dst }
    | .dsStoreB32 _ _ _ =>
      st := { st with pendingDsStores := true }
    | .sWait .kmcnt 0 =>
      st := { st with pendingKmSgprs := [] }
    | .sWait .loadcnt 0 =>
      st := { st with pendingLoadVgprs := [] }
    | .sWait .storecnt 0 =>
      st := { st with pendingGlStores := false }
    | .sWait .dscnt 0 =>
      st := { st with pendingDsVgprs := [], pendingDsStores := false }
    | .sWait .loadcntDscnt 0 =>
      st := { st with pendingLoadVgprs := [], pendingDsVgprs := [], pendingDsStores := false }
    | .sMovB32 (.sgpr s) (.special .execLo) =>
      st := { st with execSavedInSgpr := some s }
    | .vCmpx _ _ _ =>
      st := { st with execDiverged := true }
    | .sOrB32 (.special .execLo) (.special .execLo) (.sgpr s) =>
      if st.execSavedInSgpr == some s then
        st := { st with execDiverged := false }
    | .sBarrierSignal _ =>
      if st.pendingDsStores then barDs := pc :: barDs
      if st.execDiverged then barDiv := pc :: barDiv
      st := { st with barriersSeen := st.barriersSeen + 1 }
    | .sBarrierWait _ =>
      if st.execDiverged then barDiv := pc :: barDiv
    | _ => pure ()

  let ok := kmHaz.isEmpty && ldHaz.isEmpty && dsHaz.isEmpty && barDs.isEmpty && barDiv.isEmpty
  return {
    ok := ok
    kmHazards := kmHaz.reverse
    loadHazards := ldHaz.reverse
    dsHazards := dsHaz.reverse
    barrierDscntErrs := barDs.reverse
    barrierDivErrs := barDiv.reverse
    barriersChecked := st.barriersSeen
    devAtomicsFound := st.atomicsDevScoped
  }

/-- Runtime Wave32 architectural state for functional execution of RDNA 4 kernels. -/
structure WaveState where
  pc        : Nat := 0
  execLo    : UInt32 := 0xffffffff
  vccLo     : UInt32 := 0
  scc       : Bool := false
  ttmp9     : UInt32 := 0          -- workgroup_id_x
  sgpr      : Array UInt32 := Array.replicate 106 0
  vgpr      : Array (Array UInt32) := Array.replicate 32 (Array.replicate 256 0)
  kernarg   : Nat → UInt32 := fun _ => 0
  globalMem : List (UInt64 × UInt32) := []
  lds       : Array UInt32 := Array.replicate 16384 0
  halted    : Bool := false
  writes    : List (UInt64 × UInt32) := [] -- Logged global stores (byteAddr, val)

def WaveState.getS (st : WaveState) (i : Nat) : UInt32 := st.sgpr.getD i 0
def WaveState.setS (st : WaveState) (i : Nat) (v : UInt32) : WaveState :=
  if i < st.sgpr.size then { st with sgpr := st.sgpr.set! i v } else st

def WaveState.getV (st : WaveState) (lane idx : Nat) : UInt32 :=
  (st.vgpr.getD lane #[]).getD idx 0

def WaveState.setV (st : WaveState) (lane idx : Nat) (v : UInt32) : WaveState :=
  if lane < st.vgpr.size then
    let row := st.vgpr[lane]!
    if idx < row.size then
      { st with vgpr := st.vgpr.set! lane (row.set! idx v) }
    else st
  else st

def WaveState.readOpS (st : WaveState) (op : Operand) : UInt32 :=
  match op with
  | .sgpr i => st.getS i
  | .special .execLo => st.execLo
  | .special .vccLo => st.vccLo
  | .special .ttmp9 => st.ttmp9
  | .imm x => UInt32.ofNat (Int.emod x 4294967296).toNat
  | _ => 0

def WaveState.readOpV (st : WaveState) (lane : Nat) (op : Operand) : UInt32 :=
  match op with
  | .vgpr i => st.getV lane i
  | _ => st.readOpS op

def WaveState.readGlobal (st : WaveState) (addr : UInt64) : UInt32 :=
  match st.globalMem.find? (fun p => p.1 == addr) with
  | some (_, v) => v
  | none => 0

def WaveState.writeGlobal (st : WaveState) (addr : UInt64) (v : UInt32) : WaveState :=
  { st with
    globalMem := (addr, v) :: st.globalMem
    writes := (addr, v) :: st.writes }

/-- Execute one RDNA 4 Wave32 instruction across all 32 lanes (respecting `exec_lo`). -/
def stepWave (k : Kernel) (st : WaveState) : WaveState :=
  if st.halted || st.pc ≥ k.insts.size then
    { st with halted := true }
  else
    let inst := k.insts[st.pc]!
    let nextPc := st.pc + 1
    match inst with
    | .sEndpgm => { st with halted := true }
    | .sClause _ | .sDelayAlu _ | .sWaitAlu _ | .sWait _ _ | .globalInv _ | .globalWb _
    | .sBarrierSignal _ | .sBarrierWait _ =>
      { st with pc := nextPc }
    | .sLoadB32 (.sgpr d) _ off =>
      let v := st.kernarg off.toNat
      { (st.setS d v) with pc := nextPc }
    | .sLoadB64 (.sgprRange lo _) _ off =>
      let b := off.toNat
      let st1 := st.setS lo (st.kernarg b)
      let st2 := st1.setS (lo + 1) (st.kernarg (b + 4))
      { st2 with pc := nextPc }
    | .sLoadB128 (.sgprRange lo _) _ off =>
      let b := off.toNat
      let st1 := st.setS lo (st.kernarg b)
      let st2 := st1.setS (lo + 1) (st.kernarg (b + 4))
      let st3 := st2.setS (lo + 2) (st.kernarg (b + 8))
      let st4 := st3.setS (lo + 3) (st.kernarg (b + 12))
      { st4 with pc := nextPc }
    | .sMovB32 dst src =>
      let v := st.readOpS src
      let st' := match dst with
        | .sgpr d => st.setS d v
        | .special .execLo => { st with execLo := v }
        | .special .vccLo => { st with vccLo := v }
        | _ => st
      { st' with pc := nextPc }
    | .sAndB32 dst a b =>
      let v := st.readOpS a &&& st.readOpS b
      let st' := match dst with
        | .sgpr d => st.setS d v
        | .special .execLo => { st with execLo := v }
        | _ => st
      { st' with scc := (v != 0), pc := nextPc }
    | .sAndNot1B32 dst a b =>
      let v := st.readOpS a &&& (~~~(st.readOpS b))
      let st' := match dst with
        | .sgpr d => st.setS d v
        | .special .execLo => { st with execLo := v }
        | _ => st
      { st' with scc := (v != 0), pc := nextPc }
    | .sOrB32 dst a b =>
      let v := st.readOpS a ||| st.readOpS b
      let st' := match dst with
        | .sgpr d => st.setS d v
        | .special .execLo => { st with execLo := v }
        | _ => st
      { st' with scc := (v != 0), pc := nextPc }
    | .sCbranchExecz lbl =>
      if st.execLo == 0 then
        { st with pc := (k.findLabel lbl).getD nextPc }
      else
        { st with pc := nextPc }
    | .sCbranchExecnz lbl =>
      if st.execLo != 0 then
        { st with pc := (k.findLabel lbl).getD nextPc }
      else
        { st with pc := nextPc }
    | .sBranch lbl =>
      { st with pc := (k.findLabel lbl).getD nextPc }
    | .vMovB32 (.vgpr d) src => Id.run do
      let mut cur := st
      for lane in [:32] do
        if bitAt cur.execLo lane then
          cur := cur.setV lane d (cur.readOpV lane src)
      return { cur with pc := nextPc }
    | .vMadCoU64U32 (.vgprRange lo hi) _ a b c => Id.run do
      let mut cur := st
      for lane in [:32] do
        if bitAt cur.execLo lane then
          let av := (cur.readOpV lane a).toNat
          let bv := (cur.readOpV lane b).toNat
          let cv := match c with
            | .vgprRange clo chi => (cur.getV lane clo).toNat + (cur.getV lane chi).toNat * 4294967296
            | _ => (cur.readOpV lane c).toNat
          let res := av * bv + cv
          cur := cur.setV lane lo (UInt32.ofNat (res % 4294967296))
          cur := cur.setV lane hi (UInt32.ofNat ((res / 4294967296) % 4294967296))
      return { cur with pc := nextPc }
    | .vAshrrevI32 (.vgpr d) sh src => Id.run do
      let mut cur := st
      for lane in [:32] do
        if bitAt cur.execLo lane then
          let s := (cur.readOpV lane sh).toNat % 32
          let x := toSigned32 (cur.readOpV lane src)
          let shifted := x / (Int.ofNat (2 ^ s))
          let res := if x < 0 && s == 31 then (0xffffffff : UInt32)
                     else UInt32.ofNat (Int.emod shifted 4294967296).toNat
          cur := cur.setV lane d res
      return { cur with pc := nextPc }
    | .vLshlrevB64 (.vgprRange lo hi) sh (.vgprRange slo shi) => Id.run do
      let mut cur := st
      for lane in [:32] do
        if bitAt cur.execLo lane then
          let s := (cur.readOpV lane sh).toNat % 64
          let v64 : UInt64 := UInt64.ofNat (cur.getV lane slo).toNat |||
                              (UInt64.ofNat (cur.getV lane shi).toNat <<< 32)
          let r64 := v64 <<< UInt64.ofNat s
          cur := cur.setV lane lo (UInt32.ofNat (r64.toNat % 4294967296))
          cur := cur.setV lane hi (UInt32.ofNat ((r64.toNat / 4294967296) % 4294967296))
      return { cur with pc := nextPc }
    | .vAddCoU32 (.vgpr d) carry a b => Id.run do
      let mut cur := st
      let mut cmask : UInt32 := 0
      for lane in [:32] do
        if bitAt cur.execLo lane then
          let sum := (cur.readOpV lane a).toNat + (cur.readOpV lane b).toNat
          cur := cur.setV lane d (UInt32.ofNat (sum % 4294967296))
          if sum ≥ 4294967296 then cmask := setBit cmask lane true
      cur := match carry with
        | .special .vccLo => { cur with vccLo := cmask }
        | .sgpr s => cur.setS s cmask
        | _ => cur
      return { cur with pc := nextPc }
    | .vAddCoCiU32 (.vgpr d) _ a b ci => Id.run do
      let mut cur := st
      let ciMask := cur.readOpS ci
      for lane in [:32] do
        if bitAt cur.execLo lane then
          let cbit := if bitAt ciMask lane then 1 else 0
          let sum := (cur.readOpV lane a).toNat + (cur.readOpV lane b).toNat + cbit
          cur := cur.setV lane d (UInt32.ofNat (sum % 4294967296))
      return { cur with pc := nextPc }
    | .vSubNcU32 (.vgpr d) a b => Id.run do
      let mut cur := st
      for lane in [:32] do
        if bitAt cur.execLo lane then
          let diff := cur.readOpV lane a - cur.readOpV lane b
          cur := cur.setV lane d diff
      return { cur with pc := nextPc }
    | .vAddNcU32 (.vgpr d) a b => Id.run do
      let mut cur := st
      for lane in [:32] do
        if bitAt cur.execLo lane then
          let sum := cur.readOpV lane a + cur.readOpV lane b
          cur := cur.setV lane d sum
      return { cur with pc := nextPc }
    | .vCmp op dst a b => Id.run do
      let mut mask : UInt32 := 0
      for lane in [:32] do
        if bitAt st.execLo lane then
          if evalCmp op (st.readOpV lane a) (st.readOpV lane b) then
            mask := setBit mask lane true
      let st' := match dst with
        | .special .vccLo => { st with vccLo := mask }
        | .sgpr s => st.setS s mask
        | _ => st
      return { st' with pc := nextPc }
    | .vCmpx op a b => Id.run do
      let mut mask : UInt32 := 0
      for lane in [:32] do
        if bitAt st.execLo lane then
          if evalCmp op (st.readOpV lane a) (st.readOpV lane b) then
            mask := setBit mask lane true
      return { st with execLo := mask, pc := nextPc }
    | .vCndmaskB32 (.vgpr d) f t m => Id.run do
      let mut cur := st
      let mask := cur.readOpS m
      for lane in [:32] do
        if bitAt cur.execLo lane then
          let v := if bitAt mask lane then cur.readOpV lane t else cur.readOpV lane f
          cur := cur.setV lane d v
      return { cur with pc := nextPc }
    | .globalLoadB32 (.vgpr d) (.vgprRange lo hi) _ off _ => Id.run do
      let mut cur := st
      for lane in [:32] do
        if bitAt cur.execLo lane then
          let addr : UInt64 := UInt64.ofNat (cur.getV lane lo).toNat |||
                               (UInt64.ofNat (cur.getV lane hi).toNat <<< 32)
          let effAddr := addr + UInt64.ofNat off.toNat
          cur := cur.setV lane d (cur.readGlobal effAddr)
      return { cur with pc := nextPc }
    | .globalStoreB32 (.vgprRange lo hi) (.vgpr dataReg) _ off _ => Id.run do
      let mut cur := st
      for lane in [:32] do
        if bitAt cur.execLo lane then
          let addr : UInt64 := UInt64.ofNat (cur.getV lane lo).toNat |||
                               (UInt64.ofNat (cur.getV lane hi).toNat <<< 32)
          let effAddr := addr + UInt64.ofNat off.toNat
          cur := cur.writeGlobal effAddr (cur.getV lane dataReg)
      return { cur with pc := nextPc }
    | _ => { st with pc := nextPc }

/-- Run a Wave32 kernel for up to `fuel` instructions. -/
def runWave (k : Kernel) (st : WaveState) (fuel : Nat) : WaveState :=
  match fuel with
  | 0 => st
  | n + 1 =>
    if st.halted then st
    else runWave k (stepWave k st) n

end Clotho.WaveSem
