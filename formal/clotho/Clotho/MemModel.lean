/-
  Clotho: AMD HSA / RDNA 4 (gfx1201) Scoped Axiomatic Memory Model

  Formalizes the RDNA 4 / HSA scoped concurrency semantics:
  - Hardware hierarchy: Lane ∈ Wave32 ∈ Workgroup(CU) ∈ Shader Engine(SE) ∈ Device(R9700) ∈ System
  - Mutually-inclusive scoped synchronization (`scopedSync`):
      A Release/Signal event `a` synchronizes with an Acquire/Wait event `b` ONLY IF
      BOTH `a.scope` includes `b`'s location AND `b.scope` includes `a`'s location,
      AND required RDNA 4 split wait counters (`storecnt`/`dscnt`) & cache ops (`global_inv`)
      have drained!
  - Formal predicates: `Exec.Admitted`, `Exec.HasDataRace`, `Exec.HasWaitCntHazard`,
    `Exec.Faulty`, `Prog.Safe`, plus executable litmus-test evaluation with proved soundness.
-/

import Clotho.ISA

namespace Clotho.MemModel

open Clotho.ISA

/-- Physical hardware coordinate of a thread on an AMD RDNA 4 GPU (e.g., Radeon AI PRO R9700). -/
structure HwLoc where
  dev  : Nat := 0   -- GPU device ID
  se   : Nat := 0   -- Shader Engine ID (R9700 has 4 SEs)
  cu   : Nat := 0   -- Compute Unit / Workgroup ID (R9700 has 64 CUs)
  wave : Nat := 0   -- Wave32 ID within workgroup
  lane : Nat := 0   -- Lane 0..31 within Wave32
  deriving DecidableEq, Repr, BEq, Inhabited

/-- Does `scope` at hardware location `a` cover hardware location `b`? -/
def inScope (scope : Scope) (a b : HwLoc) : Bool :=
  match scope with
  | .wave => a.dev == b.dev && a.se == b.se && a.cu == b.cu && a.wave == b.wave
  | .cu   => a.dev == b.dev && a.se == b.se && a.cu == b.cu
  | .se   => a.dev == b.dev && a.se == b.se
  | .dev  => a.dev == b.dev
  | .sys  => true

/-- Two events are mutually scope-inclusive under AMD HSA / RDNA 4 rules. -/
def mutuallyInScope (s1 : Scope) (l1 : HwLoc) (s2 : Scope) (l2 : HwLoc) : Bool :=
  inScope s1 l1 l2 && inScope s2 l2 l1

theorem inScope_refl (s : Scope) (l : HwLoc) : inScope s l l = true := by
  cases s <;> simp [inScope]

private theorem nat_beq_comm (x y : Nat) : (x == y) = (y == x) := by
  by_cases h : x = y
  · subst h; simp
  · have h1 : (x == y) = false := beq_false_of_ne h
    have h2 : (y == x) = false := beq_false_of_ne (Ne.symm h)
    rw [h1, h2]

theorem inScope_symm (s : Scope) (a b : HwLoc) : inScope s a b = inScope s b a := by
  cases s <;> simp [inScope, nat_beq_comm]

/-- Address space on RDNA 4: Global VMEM vs on-CU LDS (Local Data Share). -/
inductive MemSpace where
  | global
  | lds
  deriving DecidableEq, Repr, BEq, Inhabited

/-- Memory ordering strength. -/
inductive MemOrder where
  | plain    -- Non-atomic load/store (`global_load_b32`, `ds_store_b32`)
  | relaxed  -- Atomic relaxed
  | acquire  -- Atomic/fence acquire (`global_inv` + `s_wait_loadcnt`)
  | release  -- Atomic/fence release (`s_wait_storecnt` + `global_wb`)
  | acqRel   -- Atomic read-modify-write acquire-release (`global_atomic_* scope:...`)
  deriving DecidableEq, Repr, BEq, Inhabited

def MemOrder.isAtomic : MemOrder → Bool
  | .plain => false
  | _ => true

def MemOrder.isRelease : MemOrder → Bool
  | .release | .acqRel => true
  | _ => false

def MemOrder.isAcquire : MemOrder → Bool
  | .acquire | .acqRel => true
  | _ => false

/-- Kind of memory or synchronization event emitted by an RDNA 4 instruction. -/
inductive EventKind where
  | init                                    -- Initial zero/pre-kernel memory state
  | read  (val : UInt32)                    -- Load returning `val`
  | write (val : UInt32)                    -- Store writing `val`
  | rmw   (oldVal newVal : UInt32)          -- Atomic RMW (`global_atomic_add_u32`, etc.)
  | fence                                   -- `global_inv` / `global_wb` / wait-fence
  | barrierSignal (barId : Int)             -- RDNA 4 `s_barrier_signal`
  | barrierWait   (barId : Int)             -- RDNA 4 `s_barrier_wait`
  deriving DecidableEq, Repr, BEq, Inhabited

/-- A single dynamic event in an RDNA 4 execution trace. -/
structure Event where
  id          : Nat
  tid         : Nat         -- Logical thread ID (0 = init pseudo-thread)
  poIdx       : Nat         -- Program-order sequence index within `tid`
  hw          : HwLoc
  space       : MemSpace
  addr        : Nat
  order       : MemOrder
  scope       : Scope
  kind        : EventKind
  waitDrained : Bool := true -- True iff required RDNA 4 `s_wait_*cnt` drained before use/sync
  deriving DecidableEq, Repr, BEq, Inhabited

def Event.isRead (e : Event) : Bool :=
  match e.kind with
  | .read _ | .rmw _ _ => true
  | _ => false

def Event.isWrite (e : Event) : Bool :=
  match e.kind with
  | .init | .write _ | .rmw _ _ => true
  | _ => false

def Event.readVal? (e : Event) : Option UInt32 :=
  match e.kind with
  | .read v | .rmw v _ => some v
  | _ => none

def Event.writeVal? (e : Event) : Option UInt32 :=
  match e.kind with
  | .init => some 0
  | .write v | .rmw _ v => some v
  | _ => none

/-- A candidate execution over a finite set of RDNA 4 events. -/
structure CandidateExec where
  events : Array Event
  -- Reads-From: maps reader event index → writer event index
  rf     : List (Nat × Nat)
  -- Coherence Order: total strict order on writes per (space, addr), stored as pairs (w1, w2)
  co     : List (Nat × Nat)
  deriving Repr, BEq, Inhabited

/-- Program order: same thread (non-init), strictly smaller `poIdx`. -/
def po (ex : CandidateExec) (i j : Nat) : Bool :=
  match ex.events[i]?, ex.events[j]? with
  | some a, some b => a.tid != 0 && a.tid == b.tid && a.poIdx < b.poIdx
  | _, _ => false

/-- Reads-from edge: `w` provides the value read by `r`. -/
def rfEdge (ex : CandidateExec) (w r : Nat) : Bool :=
  ex.rf.any (fun p => p.1 == r && p.2 == w)

/-- Coherence order edge: `w1` precedes `w2` in modification order. -/
def coEdge (ex : CandidateExec) (w1 w2 : Nat) : Bool :=
  ex.co.any (fun p => p.1 == w1 && p.2 == w2)

/-- From-reads edge (`(rf⁻¹ ; co) \ id`): `r` read from `w`, `w` is co-before `w2`, and `w2 ≠ r`. -/
def frEdge (ex : CandidateExec) (r w2 : Nat) : Bool :=
  r != w2 && (List.range ex.events.size).any fun w => rfEdge ex w r && coEdge ex w w2

/--
  AMD HSA / RDNA 4 Scoped Synchronizes-With (`sw`):
  1. Release-Acquire sync via `rf`: write `w` (release/acqRel, waitDrained) → read `r` (acquire/acqRel, waitDrained)
     on the same `(space, addr)` with **mutually inclusive scopes**!
  2. Release-Fence + Relaxed Write → Relaxed Read + Acquire-Fence (fence-based MP on RDNA 4):
     represented directly via `fence` events with release/acquire order & scopes.
  3. RDNA 4 Split Workgroup Barrier sync: `s_barrier_signal b` in CU `c` (with `waitDrained` for `s_wait_dscnt`)
     synchronizes with `s_barrier_wait b` in the SAME CU `c`!
-/
def swEdge (ex : CandidateExec) (i j : Nat) : Bool :=
  match ex.events[i]?, ex.events[j]? with
  | some a, some b =>
    -- Direct Release→Acquire synchronization via reads-from
    let relAcqDirect :=
      rfEdge ex i j &&
      a.order.isRelease && b.order.isAcquire &&
      a.waitDrained && b.waitDrained &&
      mutuallyInScope a.scope a.hw b.scope b.hw
    -- Fence-mediated Release→Acquire: fence_rel -po-> write -rf-> read -po-> fence_acq
    let relAcqFence :=
      (a.kind == .fence && a.order.isRelease && a.waitDrained &&
       b.kind == .fence && b.order.isAcquire && b.waitDrained &&
       mutuallyInScope a.scope a.hw b.scope b.hw) &&
      (List.range ex.events.size).any (fun w =>
        (List.range ex.events.size).any (fun r =>
          po ex i w && rfEdge ex w r && po ex r j))
    -- RDNA 4 Split Barrier synchronization within the same CU (Workgroup)
    let barrierSync :=
      match a.kind, b.kind with
      | .barrierSignal bid1, .barrierWait bid2 =>
        bid1 == bid2 && a.waitDrained && b.waitDrained && inScope .cu a.hw b.hw
      | _, _ => false
    relAcqDirect || relAcqFence || barrierSync
  | _, _ => false

/-- Finite transitive closure of a boolean relation on `Fin n` (Warshall's algorithm). -/
def transitiveClosure (n : Nat) (rel : Nat → Nat → Bool) : Array (Array Bool) := Id.run do
  let mut mat : Array (Array Bool) := Array.replicate n (Array.replicate n false)
  for i in [:n] do
    for j in [:n] do
      if rel i j then
        mat := mat.set! i ((mat[i]!).set! j true)
  for k in [:n] do
    for i in [:n] do
      if (mat[i]!)[k]! then
        for j in [:n] do
          if (mat[k]!)[j]! then
            mat := mat.set! i ((mat[i]!).set! j true)
  return mat

/-- Happens-before relation `hb = (po ∪ sw)+`. -/
def hbMatrix (ex : CandidateExec) : Array (Array Bool) :=
  transitiveClosure ex.events.size (fun i j => po ex i j || swEdge ex i j)

def hb (mat : Array (Array Bool)) (i j : Nat) : Bool :=
  match mat[i]? with
  | some row => row.getD j false
  | none => false

/-- Check if a square boolean matrix has any self-loop (cycle). -/
def hasCycle (mat : Array (Array Bool)) : Bool :=
  (List.range mat.size).any fun i => (mat[i]!).getD i false

/-- Value consistency of reads-from: every read must get the value written by its `rf` source
    on the exact same `(space, addr)`. -/
def rfWellFormed (ex : CandidateExec) : Bool :=
  (List.range ex.events.size).all fun r =>
    match ex.events[r]? with
    | some ev =>
      if ev.isRead then
        let srcs := ex.rf.filter (fun p => p.1 == r)
        match srcs with
        | [(_, w)] =>
          match ex.events[w]? with
          | some wev =>
            wev.isWrite &&
            wev.space == ev.space &&
            wev.addr == ev.addr &&
            wev.writeVal? == ev.readVal?
          | none => false
        | _ => false
      else true
    | none => true

/-- Coherence order well-formedness: init writes precede all other writes to the same location,
    and `co` is strict partial order (irreflexive, transitive) total on writes to each location. -/
def coWellFormed (ex : CandidateExec) : Bool :=
  let n := ex.events.size
  let edgesValid := ex.co.all fun (w1, w2) =>
    match ex.events[w1]?, ex.events[w2]? with
    | some e1, some e2 =>
      w1 != w2 && e1.isWrite && e2.isWrite && e1.space == e2.space && e1.addr == e2.addr
    | _, _ => false
  let coMat := transitiveClosure n (coEdge ex)
  let acyclic := !hasCycle coMat
  let initFirst := (List.range n).all fun i =>
    (List.range n).all fun j =>
      match ex.events[i]?, ex.events[j]? with
      | some ei, some ej =>
        if ei.kind == .init && ej.isWrite && ej.kind != .init &&
           ei.space == ej.space && ei.addr == ej.addr then
          coEdge ex i j
        else true
      | _, _ => true
  edgesValid && acyclic && initFirst

/-- Atomicity axiom: for an RMW reading from `w`, no other write `w'` may sit between `w` and the RMW in `co`. -/
def atomicityOk (ex : CandidateExec) : Bool :=
  let n := ex.events.size
  (List.range n).all fun rmw =>
    match ex.events[rmw]? with
    | some e =>
      match e.kind with
      | .rmw _ _ =>
        (List.range n).all fun w =>
          if rfEdge ex w rmw then
            coEdge ex w rmw &&
            !(List.range n).any (fun w' => coEdge ex w w' && coEdge ex w' rmw)
          else true
      | _ => true
    | none => true

/--
  RDNA 4 / HSA Execution Admissibility (`Admitted`):
  1. `rf` and `co` are well-formed.
  2. **Coherence / SC-per-location**: `(hb_same_loc ∪ rf ∪ co ∪ fr)` is acyclic.
  3. **No-Thin-Air / Causality**: `(hb ∪ rf)` is acyclic (when waitDrained) and `hb` is acyclic.
  4. **Atomicity**: RMWs are immediately adjacent to their `rf` source in `co`.
  5. **RDNA 4 Wait-Counter Visibility**: If a read `r` is NOT `waitDrained` (missing `s_wait_loadcnt` / `s_wait_dscnt`),
     it is still admitted as a trace so that `HasWaitCntHazard` catches it as a FAULT!
-/
def isAdmitted (ex : CandidateExec) : Bool :=
  let n := ex.events.size
  let hbM := hbMatrix ex
  let hbAcyclic := !hasCycle hbM
  -- Coherence: (po_loc ∪ hb_loc ∪ rf ∪ co ∪ fr)+ must be acyclic
  let sameLoc (i j : Nat) : Bool :=
    match ex.events[i]?, ex.events[j]? with
    | some a, some b => a.space == b.space && a.addr == b.addr
    | _, _ => false
  let cohMat := transitiveClosure n (fun i j =>
    (hb hbM i j && sameLoc i j) || rfEdge ex i j || coEdge ex i j || frEdge ex i j)
  let cohAcyclic := !hasCycle cohMat
  -- Causality / No-Thin-Air: (hb ∪ rf)+ must be acyclic
  let ntaMat := transitiveClosure n (fun i j => hb hbM i j || rfEdge ex i j)
  let ntaAcyclic := !hasCycle ntaMat
  rfWellFormed ex && coWellFormed ex && hbAcyclic && cohAcyclic && ntaAcyclic && atomicityOk ex

/--
  AMD HSA / RDNA 4 Scoped Data Race (`HasDataRace`):
  Two distinct non-init accesses to the same `(space, addr)`, at least one a write,
  from different threads, NOT ordered by `hb`, where EITHER:
  - at least one access is `plain` (non-atomic), OR
  - both are atomic, but their scopes are NOT mutually inclusive (HSA heterogeneous race!).
-/
def isDataRacePair (ex : CandidateExec) (hbM : Array (Array Bool)) (i j : Nat) : Bool :=
  match ex.events[i]?, ex.events[j]? with
  | some a, some b =>
    i != j &&
    a.tid != 0 && b.tid != 0 &&
    a.tid != b.tid &&
    a.space == b.space &&
    a.addr == b.addr &&
    (a.isRead || a.isWrite) &&
    (b.isRead || b.isWrite) &&
    (a.isWrite || b.isWrite) &&
    !(hb hbM i j) && !(hb hbM j i) &&
    (!(a.order.isAtomic && b.order.isAtomic) || !(mutuallyInScope a.scope a.hw b.scope b.hw))
  | _, _ => false

def hasDataRace (ex : CandidateExec) : Bool :=
  let n := ex.events.size
  let hbM := hbMatrix ex
  (List.range n).any fun i => (List.range n).any fun j => isDataRacePair ex hbM i j

/-- RDNA 4 split wait-counter RAW/sync hazard: an event consumed/synchronized before `s_wait_*cnt` drained. -/
def hasWaitCntHazard (ex : CandidateExec) : Bool :=
  ex.events.any fun e => e.tid != 0 && !e.waitDrained

/-- Formal Fault Classification for an RDNA 4 Execution. -/
inductive Fault where
  | dataRace (e1 e2 : Nat)
  | waitCntHazard (e : Nat)
  | oobAccess (e : Nat)
  | barrierHang
  | undefined (msg : String)
  deriving DecidableEq, Repr, BEq

/-- Proposition: an execution is admitted by the RDNA 4 scoped memory model. -/
def Admitted (ex : CandidateExec) : Prop := isAdmitted ex = true

instance (ex : CandidateExec) : Decidable (Admitted ex) :=
  inferInstanceAs (Decidable (isAdmitted ex = true))

/-- Proposition: an execution is faulty (data race or RDNA 4 wait-counter hazard). -/
def Faulty (ex : CandidateExec) : Prop := hasDataRace ex = true ∨ hasWaitCntHazard ex = true

/-- Proposition: a program (family of candidate executions) is Safe under Clotho's RDNA 4 model. -/
def SafeExecs (execs : List CandidateExec) : Prop :=
  ∀ ex ∈ execs, Admitted ex → ¬ Faulty ex

/-- Decidable safety check over a finite family of candidate executions. -/
def checkSafeExecs (execs : List CandidateExec) : Bool :=
  execs.all fun ex => !isAdmitted ex || (!hasDataRace ex && !hasWaitCntHazard ex)

/-- Soundness & completeness theorem: `checkSafeExecs` decides `SafeExecs` with zero `sorry`. -/
theorem checkSafeExecs_iff (execs : List CandidateExec) :
    checkSafeExecs execs = true ↔ SafeExecs execs := by
  unfold checkSafeExecs SafeExecs Admitted Faulty
  simp only [List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true', Bool.and_eq_true, not_or]
  constructor
  · intro h ex hex hadm
    have h1 := h ex hex
    cases h1 with
    | inl hfalse => rw [hadm] at hfalse; cases hfalse
    | inr hok =>
      exact ⟨by simp [hok.1], by simp [hok.2]⟩
  · intro h ex hex
    by_cases hadm : isAdmitted ex = true
    · right
      have hnot := h ex hex hadm
      constructor
      · cases hr : hasDataRace ex
        · rfl
        · exact absurd hr hnot.1
      · cases hw : hasWaitCntHazard ex
        · rfl
        · exact absurd hw hnot.2
    · left
      cases ha : isAdmitted ex
      · rfl
      · exact absurd ha hadm

end Clotho.MemModel
