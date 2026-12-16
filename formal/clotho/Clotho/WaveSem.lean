/-
  Clotho v1.0: Dual-Architecture RDNA 3.5 (`gfx1151`) & RDNA 4 (`gfx1201`)
               Exact FIFO Wait-Counter, Barrier, VOPD & WMMA Verifier + Wave32 Interpreter

  Models real hardware FIFO queues for asynchronous memory operations:
  - `kmFifo`   : SMEM scalar loads (`s_load_*`), drained by `s_wait_kmcnt k` (gfx1201) or `s_waitcnt lgkmcnt(k)` (gfx1151)
  - `loadFifo` : Global VMEM loads (`global_load_*`), drained by `s_wait_loadcnt k` (gfx1201) or `s_waitcnt vmcnt(k)` (gfx1151)
  - `dsFifo`   : LDS operations (`ds_load_*`, `ds_store_*`), drained by `s_wait_dscnt k` (gfx1201) or `s_waitcnt lgkmcnt(k)` (gfx1151)
  - `pendingGlStores` : Global stores tracked by `s_wait_storecnt` (gfx1201) / `s_waitcnt_vscnt` (gfx1151)

  Exact FIFO drain rule:
    `drainFifo q k := if q.length ≤ k then q else q.drop (q.length - k)`
  So if 4 loads `[v6], [v7], [v8], [v9]` are in flight:
    - `s_wait_loadcnt 0x3` (or `vmcnt(3)`) releases `[v6]`, leaving `[v7], [v8], [v9]` pending!
    - Reading `v7` right after `s_wait_loadcnt 0x3` is CAUGHT as an exact off-by-one FIFO hazard!
-/

import Clotho.ISA
import Clotho.MemModel

namespace Clotho.WaveSem

open Clotho.ISA

def bitAt (mask : UInt32) (lane : Nat) : Bool :=
  ((mask >>> UInt32.ofNat lane) &&& 1) != 0

def setBit (mask : UInt32) (lane : Nat) (v : Bool) : UInt32 :=
  let b : UInt32 := (1 : UInt32) <<< UInt32.ofNat lane
  if v then mask ||| b else mask &&& (~~~b)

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
  | _ => false

/-- Exact hardware FIFO wait-counter draining: keeps only the `k` most-recently issued ops. -/
def drainFifo {α : Type} (q : List α) (k : Nat) : List α :=
  if q.length ≤ k then q else q.drop (q.length - k)

theorem drainFifo_zero {α : Type} (q : List α) : drainFifo q 0 = [] := by
  unfold drainFifo
  by_cases h : q.length ≤ 0
  · have hnil : q = [] := List.eq_nil_of_length_eq_zero (Nat.eq_zero_of_le_zero h)
    subst hnil; rfl
  · simp [h]

theorem drainFifo_length_le {α : Type} (q : List α) (k : Nat) :
    (drainFifo q k).length ≤ k := by
  unfold drainFifo
  by_cases h : q.length ≤ k
  · simp [h]
  · simp [h]
    omega

/-- Flatten pending registers from an in-flight hardware FIFO queue. -/
def fifoRegs (q : List (List Nat)) : List Nat :=
  q.foldl (fun acc regs => acc ++ regs) []

/-- Exact hardware static state for RDNA 3.5 (`gfx1151`) & RDNA 4 (`gfx1201`) verification. -/
structure StaticState where
  kmFifo           : List (List Nat) := []  -- SMEM FIFO (sgpr list per in-flight s_load)
  loadFifo         : List (List Nat) := []  -- VMEM load FIFO (vgpr list per in-flight global_load)
  dsFifo           : List (List Nat) := []  -- LDS FIFO (vgpr list per in-flight ds_load; [] for ds_store)
  dsStoreCount     : Nat             := 0   -- Un-drained LDS stores
  pendingGlStores  : Bool            := false
  execSavedInSgpr  : Option Nat      := none
  execDiverged     : Bool            := false
  barriersSeen     : Nat             := 0
  atomicsDevScoped : Nat             := 0
  wmmaOpsSeen      : Nat             := 0
  dualOpsSeen      : Nat             := 0
  deriving Repr, BEq, Inhabited

/-- Comprehensive dual-arch hazard & capability report. -/
structure SafetyReport where
  ok               : Bool
  arch             : Arch
  kmHazards        : List (Nat × Nat) := []  -- (pc, sgpr)
  loadHazards      : List (Nat × Nat) := []  -- (pc, vgpr)
  dsHazards        : List (Nat × Nat) := []  -- (pc, vgpr)
  wawHazards       : List (Nat × Nat) := []  -- (pc, vgpr) WAW on gfx1201 d16_hi without partial waitcnt!
  wmmaWidthErrs    : List Nat         := []  -- pc of WMMA with wrong operand VGPR width for arch!
  barrierDscntErrs : List Nat         := []  -- pc of barrier with un-drained LDS stores
  barrierDivErrs   : List Nat         := []  -- pc of barrier under diverged `exec_lo`
  barriersChecked  : Nat := 0
  devAtomicsFound  : Nat := 0
  wmmaOpsChecked   : Nat := 0
  dualOpsChecked   : Nat := 0
  deriving Repr, BEq, Inhabited

def operandSgprs : Operand → List Nat
  | .sgpr i => [i]
  | .sgprRange lo hi => (List.range (hi + 1 - lo)).map (· + lo)
  | .neg inner => operandSgprs inner
  | _ => []

def operandVgprs : Operand → List Nat
  | .vgpr i => [i]
  | .vgprRange lo hi => (List.range (hi + 1 - lo)).map (· + lo)
  | .neg inner => operandVgprs inner
  | _ => []

/-- Collect ALL source operands read by an RDNA 3.5 / RDNA 4 instruction (including VOPD `::` & WMMA). -/
def srcOperands : Inst → List Operand
  | .sLoadB32 _ base _ | .sLoadB64 _ base _ | .sLoadB128 _ base _ | .sLoadB256 _ base _ => [base]
  | .sMovB32 _ s | .sBcnt1I32 _ s => [s]
  | .sAndB32 _ a b | .sAndNot1B32 _ a b | .sOrB32 _ a b | .sXorB32 _ a b
  | .sAddU32 _ a b | .sSubU32 _ a b | .sMulI32 _ a b
  | .sLshlB32 _ a b | .sLshrB32 _ a b | .sCmp _ a b
  | .sAddF32 _ a b | .sSubF32 _ a b | .sMulF32 _ a b => [a, b]
  | .vMovB32 _ s | .vSqrtF32 _ s | .vRcpF32 _ s | .vExpF32 _ s => [s]
  | .vAddNcU32 _ a b | .vSubNcU32 _ a b | .vAddCoU32 _ _ a b
  | .vSubCoU32 _ _ a b | .vMulLoU32 _ a b
  | .vLshlrevB32 _ a b | .vLshlrevB64 _ a b | .vLshrrevB32 _ a b | .vAshrrevI32 _ a b
  | .vAndB32 _ a b | .vOrB32 _ a b | .vXorB32 _ a b
  | .vMinI32 _ a b | .vMaxI32 _ a b | .vMinU32 _ a b | .vMaxU32 _ a b
  | .vCmp _ _ a b | .vCmpx _ a b | .vMbcntLoU32 _ a b
  | .vAddF32 _ a b | .vSubF32 _ a b | .vMulF32 _ a b
  | .vMaxF32 _ a b | .vMinF32 _ a b => [a, b]
  | .vFmacF32 dst a b => [dst, a, b] -- Accumulator `dst` is ALSO read!
  | .vFmaF32 _ a b c | .vDivFmasF32 _ a b c | .vDivFixupF32 _ a b c
  | .vDivScaleF32 _ _ a b c | .vWmmaF32F16 _ a b c | .vWmmaF32BF16 _ a b c => [a, b, c]
  | .vAddCoCiU32 _ _ a b ci => [a, b, ci]
  | .vMadCoU64U32 _ _ a b c => [a, b, c]
  | .vCndmaskB32 _ f t m => [f, t, m]
  | .vDual lhs rhs => srcOperands lhs ++ srcOperands rhs
  | .globalLoad _ _ addr saddr _ _ | .scratchLoad _ addr saddr _ => [addr, saddr]
  | .globalStore _ addr data saddr _ _ | .scratchStore addr data saddr _ => [addr, data, saddr]
  | .globalAtomicAddU32 _ va d sa _ _ _
  | .globalAtomicMaxU32 _ va d sa _ _ _
  | .globalAtomicMinU32 _ va d sa _ _ _
  | .globalAtomicCmpswap _ va d sa _ _ _ => [va, d, sa]
  | .dsLoadB32 _ addr _ | .dsLoadB64 _ addr _ | .dsLoadB128 _ addr _ | .dsLoad2AddrB32 _ addr _ _ => [addr]
  | .dsStoreB32 addr data _ | .dsStoreB64 addr data _ | .dsStoreB128 addr data _ => [addr, data]
  | .dsStore2AddrB32 addr d0 d1 _ _ => [addr, d0, d1]
  | .vAlu mnem dst srcs =>
    -- Accumulating `*_fmac_*` / `*_mixhi_*` instructions also read `dst`!
    if (mnem.splitOn "fmac").length > 1 || (mnem.splitOn "mixhi").length > 1 then dst :: srcs else srcs
  | .sAlu _ _ srcs => srcs
  | _ => []

/-- Check WMMA operand VGPR width conforms to target architecture (`8` on gfx1151, `4` on gfx1201). -/
def wmmaWidthOk (arch : Arch) (dst a b : Operand) : Bool :=
  let dLen := (operandVgprs dst).length
  let aLen := (operandVgprs a).length
  let bLen := (operandVgprs b).length
  match arch with
  | .gfx1151 => dLen == 8 && aLen == 8 && bLen == 8
  | .gfx1201 => dLen == 8 && aLen == 4 && bLen == 4

/--
  Dual-Architecture RDNA 3.5 (`gfx1151`) & RDNA 4 (`gfx1201`) Static Verifier:
  1. Tracks exact FIFO queues for SMEM, VMEM loads, and LDS ops (including partial wait counts!).
  2. Checks all source operands (including VOPD `::` parallel pairs and WMMA matrix inputs).
  3. Checks gfx1201 WAW safety on `global_load_d16_hi_b16` (ensuring prior `u16`/`d16` drained!).
  4. Checks architecture-specific WMMA VGPR register widths (`8` on Strix Halo vs `4` on R9700).
  5. Checks both `s_barrier` (gfx1151) and `s_barrier_signal`/`s_barrier_wait` (gfx1201) for
     LDS drainage and convergent `exec_lo`.
-/
def verifyKernelSafety (k : Kernel) : SafetyReport := Id.run do
  let arch := k.meta.arch
  let mut st : StaticState := {}
  let mut kmHaz : List (Nat × Nat) := []
  let mut ldHaz : List (Nat × Nat) := []
  let mut dsHaz : List (Nat × Nat) := []
  let mut wawHaz : List (Nat × Nat) := []
  let mut wmmaErr : List Nat := []
  let mut barDs : List Nat := []
  let mut barDiv : List Nat := []

  for pc in [:k.insts.size] do
    let inst := k.insts[pc]!
    let pendKm := fifoRegs st.kmFifo
    let pendLd := fifoRegs st.loadFifo
    let pendDs := fifoRegs st.dsFifo

    -- 1. Check ALL source register reads against exact in-flight FIFOs
    for op in srcOperands inst do
      for s in operandSgprs op do
        if pendKm.contains s then kmHaz := (pc, s) :: kmHaz
      for v in operandVgprs op do
        if pendLd.contains v then ldHaz := (pc, v) :: ldHaz
        if pendDs.contains v then dsHaz := (pc, v) :: dsHaz

    -- 2. Update FIFOs, wait counters, WAW checks, WMMA checks, and barrier tracking
    match inst with
    | .sLoadB32 dst _ _ | .sLoadB64 dst _ _ | .sLoadB128 dst _ _ | .sLoadB256 dst _ _ =>
      st := { st with kmFifo := st.kmFifo ++ [operandSgprs dst] }
    | .globalLoad w dst _ _ _ _ =>
      -- On RDNA 4 (gfx1201), writing upper half (`d16_hi_b16`) while lower half (`u16`) is still
      -- pending in `loadFifo` is a WAW race unless drained with partial `s_wait_loadcnt`!
      if arch == .gfx1201 && w == .d16Hi then
        for v in operandVgprs dst do
          if pendLd.contains v then wawHaz := (pc, v) :: wawHaz
      st := { st with loadFifo := st.loadFifo ++ [operandVgprs dst] }
    | .scratchLoad dst _ _ _ =>
      st := { st with loadFifo := st.loadFifo ++ [operandVgprs dst] }
    | .scratchStore _ _ _ _ =>
      st := { st with pendingGlStores := true }
    | .globalStore _ _ _ _ _ _ =>
      st := { st with pendingGlStores := true }
    | .globalAtomicAddU32 _ _ _ _ _ sc _
    | .globalAtomicMaxU32 _ _ _ _ _ sc _
    | .globalAtomicMinU32 _ _ _ _ _ sc _
    | .globalAtomicCmpswap _ _ _ _ _ sc _ =>
      if sc == .dev || sc == .sys then
        st := { st with atomicsDevScoped := st.atomicsDevScoped + 1 }
    | .dsLoadB32 dst _ _ | .dsLoadB64 dst _ _ | .dsLoadB128 dst _ _ | .dsLoad2AddrB32 dst _ _ _ =>
      st := { st with dsFifo := st.dsFifo ++ [operandVgprs dst] }
    | .dsStoreB32 _ _ _ | .dsStoreB64 _ _ _ | .dsStoreB128 _ _ _ | .dsStore2AddrB32 _ _ _ _ _ =>
      st := { st with dsFifo := st.dsFifo ++ [[]], dsStoreCount := st.dsStoreCount + 1 }

    -- RDNA 4 (`gfx1201`) split wait counters (exact FIFO partial draining!)
    | .sWait .kmcnt cnt =>
      st := { st with kmFifo := drainFifo st.kmFifo cnt }
    | .sWait .loadcnt cnt =>
      st := { st with loadFifo := drainFifo st.loadFifo cnt }
    | .sWait .storecnt 0 =>
      st := { st with pendingGlStores := false }
    | .sWait .dscnt cnt =>
      let ds' := drainFifo st.dsFifo cnt
      st := { st with dsFifo := ds', dsStoreCount := if cnt == 0 then 0 else min st.dsStoreCount cnt }
    | .sWait .loadcntDscnt cnt =>
      let ld' := drainFifo st.loadFifo cnt
      let ds' := drainFifo st.dsFifo cnt
      st := { st with loadFifo := ld', dsFifo := ds', dsStoreCount := if cnt == 0 then 0 else min st.dsStoreCount cnt }

    -- RDNA 3.5 (`gfx1151`) unified wait counters (exact FIFO partial draining!)
    | .sWaitcnt vm? lgkm? _ =>
      let ld' := match vm? with | some c => drainFifo st.loadFifo c | none => st.loadFifo
      let (km', ds', dsSt') := match lgkm? with
        | some c => (drainFifo st.kmFifo c, drainFifo st.dsFifo c, if c == 0 then 0 else min st.dsStoreCount c)
        | none   => (st.kmFifo, st.dsFifo, st.dsStoreCount)
      st := { st with loadFifo := ld', kmFifo := km', dsFifo := ds', dsStoreCount := dsSt' }
    | .sWaitcntVscnt 0 =>
      st := { st with pendingGlStores := false }

    -- Wave32 `exec_lo` divergence & restoration tracking
    | .sMovB32 (.sgpr s) (.special .execLo) =>
      st := { st with execSavedInSgpr := some s }
    | .vCmpx _ _ _ =>
      st := { st with execDiverged := true }
    | .sOrB32 (.special .execLo) (.special .execLo) (.sgpr s) =>
      if st.execSavedInSgpr == some s then
        st := { st with execDiverged := false }

    -- Barriers (unified `s_barrier` on gfx1151, split `s_barrier_signal`/`wait` on gfx1201)
    | .sBarrier =>
      if st.dsStoreCount > 0 then barDs := pc :: barDs
      if st.execDiverged then barDiv := pc :: barDiv
      st := { st with barriersSeen := st.barriersSeen + 1 }
    | .sBarrierSignal _ =>
      if st.dsStoreCount > 0 then barDs := pc :: barDs
      if st.execDiverged then barDiv := pc :: barDiv
      st := { st with barriersSeen := st.barriersSeen + 1 }
    | .sBarrierWait _ =>
      if st.execDiverged then barDiv := pc :: barDiv

    -- WMMA & VOPD dual-issue accounting
    | .vWmmaF32F16 dst a b _ | .vWmmaF32BF16 dst a b _ =>
      if !wmmaWidthOk arch dst a b then wmmaErr := pc :: wmmaErr
      st := { st with wmmaOpsSeen := st.wmmaOpsSeen + 1 }
    | .vDual _ _ =>
      st := { st with dualOpsSeen := st.dualOpsSeen + 1 }
    | _ => pure ()

  let ok := kmHaz.isEmpty && ldHaz.isEmpty && dsHaz.isEmpty && wawHaz.isEmpty &&
            wmmaErr.isEmpty && barDs.isEmpty && barDiv.isEmpty
  return {
    ok := ok
    arch := arch
    kmHazards := kmHaz.reverse
    loadHazards := ldHaz.reverse
    dsHazards := dsHaz.reverse
    wawHazards := wawHaz.reverse
    wmmaWidthErrs := wmmaErr.reverse
    barrierDscntErrs := barDs.reverse
    barrierDivErrs := barDiv.reverse
    barriersChecked := st.barriersSeen
    devAtomicsFound := st.atomicsDevScoped
    wmmaOpsChecked := st.wmmaOpsSeen
    dualOpsChecked := st.dualOpsSeen
  }

/-- Backward-compatible alias for `verifyKernelSafety`. -/
abbrev verifyRDNA4Safety := verifyKernelSafety

/-- Runtime Wave32 architectural state for functional execution of RDNA 3.5 / RDNA 4 kernels. -/
structure WaveState where
  pc        : Nat := 0
  execLo    : UInt32 := 0xffffffff
  vccLo     : UInt32 := 0
  scc       : Bool := false
  ttmp9     : UInt32 := 0
  sgpr      : Array UInt32 := Array.replicate 106 0
  vgpr      : Array (Array UInt32) := Array.replicate 32 (Array.replicate 256 0)
  kernarg   : Nat → UInt32 := fun _ => 0
  globalMem : List (UInt64 × UInt32) := []
  lds       : Array UInt32 := Array.replicate 16384 0
  halted    : Bool := false
  writes    : List (UInt64 × UInt32) := []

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

/-- Execute one RDNA 3.5 / RDNA 4 Wave32 instruction across all 32 lanes (respecting `exec_lo`). -/
def stepWave (k : Kernel) (st : WaveState) : WaveState :=
  if st.halted || st.pc ≥ k.insts.size then
    { st with halted := true }
  else
    let inst := k.insts[st.pc]!
    let nextPc := st.pc + 1
    match inst with
    | .sEndpgm => { st with halted := true }
    | .sClause _ | .sDelayAlu _ | .sWaitAlu _ | .sWait _ _ | .sWaitcnt _ _ _ | .sWaitcntVscnt _
    | .sBarrier | .sBarrierSignal _ | .sBarrierWait _
    | .bufferGl0Inv | .bufferGl1Inv | .globalInv _ | .globalWb _ =>
      { st with pc := nextPc }
    | .sLoadB32 (.sgpr d) _ off =>
      { (st.setS d (st.kernarg off.toNat)) with pc := nextPc }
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
      if st.execLo == 0 then { st with pc := (k.findLabel lbl).getD nextPc }
      else { st with pc := nextPc }
    | .sCbranchExecnz lbl =>
      if st.execLo != 0 then { st with pc := (k.findLabel lbl).getD nextPc }
      else { st with pc := nextPc }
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
          cur := cur.setV lane d (cur.readOpV lane a - cur.readOpV lane b)
      return { cur with pc := nextPc }
    | .vAddNcU32 (.vgpr d) a b => Id.run do
      let mut cur := st
      for lane in [:32] do
        if bitAt cur.execLo lane then
          cur := cur.setV lane d (cur.readOpV lane a + cur.readOpV lane b)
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
    | .globalLoad .b32 (.vgpr d) (.vgprRange lo hi) _ off _ => Id.run do
      let mut cur := st
      for lane in [:32] do
        if bitAt cur.execLo lane then
          let addr : UInt64 := UInt64.ofNat (cur.getV lane lo).toNat |||
                               (UInt64.ofNat (cur.getV lane hi).toNat <<< 32)
          cur := cur.setV lane d (cur.readGlobal (addr + UInt64.ofNat off.toNat))
      return { cur with pc := nextPc }
    | .globalStore .b32 (.vgprRange lo hi) (.vgpr dataReg) _ off _ => Id.run do
      let mut cur := st
      for lane in [:32] do
        if bitAt cur.execLo lane then
          let addr : UInt64 := UInt64.ofNat (cur.getV lane lo).toNat |||
                               (UInt64.ofNat (cur.getV lane hi).toNat <<< 32)
          cur := cur.writeGlobal (addr + UInt64.ofNat off.toNat) (cur.getV lane dataReg)
      return { cur with pc := nextPc }
    | _ => { st with pc := nextPc }

def runWave (k : Kernel) (st : WaveState) (fuel : Nat) : WaveState :=
  match fuel with
  | 0 => st
  | n + 1 =>
    if st.halted then st
    else runWave k (stepWave k st) n

end Clotho.WaveSem
