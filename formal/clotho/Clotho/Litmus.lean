/-
  Clotho: RDNA 4 (gfx1201) Concurrency & Split-WaitCnt Litmus Test Suite

  Zero-`sorry` Lean 4 proofs deciding classic GPU concurrency & RDNA 4 hardware
  litmus tests under `Clotho.MemModel` — to be cross-validated against real
  physical AMD Radeon AI PRO R9700 (`gfx1201`) hardware execution on `bosgame`!
-/

import Clotho.MemModel
import Clotho.Search

namespace Clotho.Litmus

open Clotho.ISA
open Clotho.MemModel
open Clotho.Search

def hwCU0 : HwLoc := { dev := 0, se := 0, cu := 0, wave := 0, lane := 0 }
def hwCU1 : HwLoc := { dev := 0, se := 1, cu := 1, wave := 0, lane := 0 } -- Different CU & SE, same R9700
def hwCU0Wave1 : HwLoc := { dev := 0, se := 0, cu := 0, wave := 1, lane := 0 } -- Same CU, different Wave32

/-- Address constants: `addrData = 0`, `addrFlag = 1`. -/
def addrData : Nat := 0
def addrFlag : Nat := 1

/--
  Litmus 1: `MP_Plain_CrossWG` (Message Passing across two workgroups, plain non-atomic stores/loads).
  CU0: data := 42; flag := 1
  CU1: r1 := flag (reads 1); r2 := data (reads stale 0!)
  Expected on RDNA 4: Weak outcome ADMITTED, and FLAGGED AS DATA RACE.
-/
def mpPlainWeak : CandidateExec := {
  events := #[
    { id := 0, tid := 0, poIdx := 0, hw := hwCU0, space := .global, addr := addrData, order := .plain, scope := .dev, kind := .init },
    { id := 1, tid := 0, poIdx := 1, hw := hwCU0, space := .global, addr := addrFlag, order := .plain, scope := .dev, kind := .init },
    { id := 2, tid := 1, poIdx := 0, hw := hwCU0, space := .global, addr := addrData, order := .plain, scope := .cu, kind := .write 42 },
    { id := 3, tid := 1, poIdx := 1, hw := hwCU0, space := .global, addr := addrFlag, order := .plain, scope := .cu, kind := .write 1 },
    { id := 4, tid := 2, poIdx := 0, hw := hwCU1, space := .global, addr := addrFlag, order := .plain, scope := .cu, kind := .read 1 },
    { id := 5, tid := 2, poIdx := 1, hw := hwCU1, space := .global, addr := addrData, order := .plain, scope := .cu, kind := .read 0 }
  ],
  rf := [(4, 3), (5, 0)],
  co := [(0, 2), (1, 3)]
}

theorem mpPlainWeak_admitted_and_racy :
    Admitted mpPlainWeak ∧ hasDataRace mpPlainWeak = true := by
  constructor <;> native_decide

/--
  Litmus 2: `MP_ScopeCU_CrossWG` (Classic AMD HSA Scope Mismatch Bug!).
  CU0 releases flag with `SCOPE_CU`, CU1 acquires flag with `SCOPE_CU` across DIFFERENT CUs.
  Because `SCOPE_CU` does not cover a different CU on RDNA 4, NO `sw` edge forms!
  Expected: Weak outcome (`r1=1, r2=0`) ADMITTED and FLAGGED AS HETEROGENEOUS DATA RACE!
-/
def mpScopeCuBug : CandidateExec := {
  events := #[
    { id := 0, tid := 0, poIdx := 0, hw := hwCU0, space := .global, addr := addrData, order := .plain, scope := .dev, kind := .init },
    { id := 1, tid := 0, poIdx := 1, hw := hwCU0, space := .global, addr := addrFlag, order := .plain, scope := .dev, kind := .init },
    { id := 2, tid := 1, poIdx := 0, hw := hwCU0, space := .global, addr := addrData, order := .plain, scope := .dev, kind := .write 42 },
    { id := 3, tid := 1, poIdx := 1, hw := hwCU0, space := .global, addr := addrFlag, order := .release, scope := .cu, kind := .write 1 },
    { id := 4, tid := 2, poIdx := 0, hw := hwCU1, space := .global, addr := addrFlag, order := .acquire, scope := .cu, kind := .read 1 },
    { id := 5, tid := 2, poIdx := 1, hw := hwCU1, space := .global, addr := addrData, order := .plain, scope := .dev, kind := .read 0 }
  ],
  rf := [(4, 3), (5, 0)],
  co := [(0, 2), (1, 3)]
}

theorem mpScopeCuBug_admitted_and_racy :
    Admitted mpScopeCuBug ∧ hasDataRace mpScopeCuBug = true := by
  constructor <;> native_decide

/--
  Litmus 3: `MP_ScopeDev_CrossWG` (Proper RDNA 4 Cross-WG Message Passing!).
  CU0 writes `data := 42`, drains `s_wait_storecnt`, releases `flag := 1` at `SCOPE_DEV`.
  CU1 acquires `flag` at `SCOPE_DEV` (seeing `1`), drains `s_wait_loadcnt`, reads `data`.
  1. Weak outcome (`data == 0`) is FORBIDDEN (`¬ Admitted`).
  2. Synchronized outcome (`data == 42`) is ADMITTED and RACE-FREE (`SafeExecs`)!
-/
def mpScopeDevWeak : CandidateExec := {
  events := #[
    { id := 0, tid := 0, poIdx := 0, hw := hwCU0, space := .global, addr := addrData, order := .plain, scope := .dev, kind := .init },
    { id := 1, tid := 0, poIdx := 1, hw := hwCU0, space := .global, addr := addrFlag, order := .plain, scope := .dev, kind := .init },
    { id := 2, tid := 1, poIdx := 0, hw := hwCU0, space := .global, addr := addrData, order := .plain, scope := .dev, kind := .write 42 },
    { id := 3, tid := 1, poIdx := 1, hw := hwCU0, space := .global, addr := addrFlag, order := .release, scope := .dev, kind := .write 1 },
    { id := 4, tid := 2, poIdx := 0, hw := hwCU1, space := .global, addr := addrFlag, order := .acquire, scope := .dev, kind := .read 1 },
    { id := 5, tid := 2, poIdx := 1, hw := hwCU1, space := .global, addr := addrData, order := .plain, scope := .dev, kind := .read 0 }
  ],
  rf := [(4, 3), (5, 0)],
  co := [(0, 2), (1, 3)]
}

def mpScopeDevGood : CandidateExec := {
  events := #[
    { id := 0, tid := 0, poIdx := 0, hw := hwCU0, space := .global, addr := addrData, order := .plain, scope := .dev, kind := .init },
    { id := 1, tid := 0, poIdx := 1, hw := hwCU0, space := .global, addr := addrFlag, order := .plain, scope := .dev, kind := .init },
    { id := 2, tid := 1, poIdx := 0, hw := hwCU0, space := .global, addr := addrData, order := .plain, scope := .dev, kind := .write 42 },
    { id := 3, tid := 1, poIdx := 1, hw := hwCU0, space := .global, addr := addrFlag, order := .release, scope := .dev, kind := .write 1 },
    { id := 4, tid := 2, poIdx := 0, hw := hwCU1, space := .global, addr := addrFlag, order := .acquire, scope := .dev, kind := .read 1 },
    { id := 5, tid := 2, poIdx := 1, hw := hwCU1, space := .global, addr := addrData, order := .plain, scope := .dev, kind := .read 42 }
  ],
  rf := [(4, 3), (5, 2)],
  co := [(0, 2), (1, 3)]
}

theorem mpScopeDev_weak_forbidden : ¬ Admitted mpScopeDevWeak := by
  unfold Admitted
  intro h
  have hfalse : isAdmitted mpScopeDevWeak = false := by native_decide
  rw [hfalse] at h
  cases h

theorem mpScopeDev_safe : SafeExecs [mpScopeDevWeak, mpScopeDevGood] := by
  rw [← checkSafeExecs_iff]
  native_decide

/--
  Litmus 4: `MP_LDS_SplitBarrier` (RDNA 4 Same-CU LDS Communication via `s_wait_dscnt` +
  `s_barrier_signal -1` / `s_barrier_wait -1`).
  1. Weak outcome (`r == 0` after barrier) is FORBIDDEN!
  2. Synchronized outcome (`r == 99`) is ADMITTED and RACE-FREE!
-/
def mpLdsBarrierWeak : CandidateExec := {
  events := #[
    { id := 0, tid := 0, poIdx := 0, hw := hwCU0, space := .lds, addr := 0, order := .plain, scope := .cu, kind := .init },
    { id := 1, tid := 1, poIdx := 0, hw := hwCU0, space := .lds, addr := 0, order := .plain, scope := .cu, kind := .write 99 },
    { id := 2, tid := 1, poIdx := 1, hw := hwCU0, space := .lds, addr := 0, order := .release, scope := .cu, kind := .barrierSignal (-1), waitDrained := true },
    { id := 3, tid := 2, poIdx := 0, hw := hwCU0Wave1, space := .lds, addr := 0, order := .acquire, scope := .cu, kind := .barrierWait (-1), waitDrained := true },
    { id := 4, tid := 2, poIdx := 1, hw := hwCU0Wave1, space := .lds, addr := 0, order := .plain, scope := .cu, kind := .read 0 }
  ],
  rf := [(4, 0)],
  co := [(0, 1)]
}

def mpLdsBarrierGood : CandidateExec := {
  events := #[
    { id := 0, tid := 0, poIdx := 0, hw := hwCU0, space := .lds, addr := 0, order := .plain, scope := .cu, kind := .init },
    { id := 1, tid := 1, poIdx := 0, hw := hwCU0, space := .lds, addr := 0, order := .plain, scope := .cu, kind := .write 99 },
    { id := 2, tid := 1, poIdx := 1, hw := hwCU0, space := .lds, addr := 0, order := .release, scope := .cu, kind := .barrierSignal (-1), waitDrained := true },
    { id := 3, tid := 2, poIdx := 0, hw := hwCU0Wave1, space := .lds, addr := 0, order := .acquire, scope := .cu, kind := .barrierWait (-1), waitDrained := true },
    { id := 4, tid := 2, poIdx := 1, hw := hwCU0Wave1, space := .lds, addr := 0, order := .plain, scope := .cu, kind := .read 99 }
  ],
  rf := [(4, 1)],
  co := [(0, 1)]
}

theorem mpLdsBarrier_weak_forbidden : ¬ Admitted mpLdsBarrierWeak := by
  unfold Admitted
  intro h
  have hfalse : isAdmitted mpLdsBarrierWeak = false := by native_decide
  rw [hfalse] at h
  cases h

theorem mpLdsBarrier_safe : SafeExecs [mpLdsBarrierWeak, mpLdsBarrierGood] := by
  rw [← checkSafeExecs_iff]
  native_decide

/--
  Litmus 5: `MP_LDS_MissingDscnt` (RDNA 4 Specific Bug: `s_barrier_signal` WITHOUT `s_wait_dscnt 0`!).
  Because `waitDrained = false`, barrier does NOT flush pending LDS stores: weak outcome is ADMITTED
  AND flagged as BOTH `WaitCntHazard` AND `DataRace`!
-/
def mpLdsMissingDscnt : CandidateExec := {
  events := #[
    { id := 0, tid := 0, poIdx := 0, hw := hwCU0, space := .lds, addr := 0, order := .plain, scope := .cu, kind := .init },
    { id := 1, tid := 1, poIdx := 0, hw := hwCU0, space := .lds, addr := 0, order := .plain, scope := .cu, kind := .write 99 },
    { id := 2, tid := 1, poIdx := 1, hw := hwCU0, space := .lds, addr := 0, order := .release, scope := .cu, kind := .barrierSignal (-1), waitDrained := false },
    { id := 3, tid := 2, poIdx := 0, hw := hwCU0Wave1, space := .lds, addr := 0, order := .acquire, scope := .cu, kind := .barrierWait (-1), waitDrained := true },
    { id := 4, tid := 2, poIdx := 1, hw := hwCU0Wave1, space := .lds, addr := 0, order := .plain, scope := .cu, kind := .read 0 }
  ],
  rf := [(4, 0)],
  co := [(0, 1)]
}

theorem mpLdsMissingDscnt_faulty :
    Admitted mpLdsMissingDscnt ∧ hasWaitCntHazard mpLdsMissingDscnt = true ∧ hasDataRace mpLdsMissingDscnt = true := by
  refine ⟨?_, ?_, ?_⟩ <;> native_decide

/--
  Litmus 6: `SB_CrossWG_Relaxed` (Store Buffering across two CUs with relaxed atomics).
  CU0: x := 1; r1 := y (0)
  CU1: y := 1; r2 := x (0)
  Under RDNA 4 relaxed memory, both threads CAN observe `0` (admitted, no data race since both are `SCOPE_DEV` atomics!).
-/
def sbRelaxedWeak : CandidateExec := {
  events := #[
    { id := 0, tid := 0, poIdx := 0, hw := hwCU0, space := .global, addr := 0, order := .plain, scope := .dev, kind := .init },
    { id := 1, tid := 0, poIdx := 1, hw := hwCU0, space := .global, addr := 1, order := .plain, scope := .dev, kind := .init },
    { id := 2, tid := 1, poIdx := 0, hw := hwCU0, space := .global, addr := 0, order := .relaxed, scope := .dev, kind := .write 1 },
    { id := 3, tid := 1, poIdx := 1, hw := hwCU0, space := .global, addr := 1, order := .relaxed, scope := .dev, kind := .read 0 },
    { id := 4, tid := 2, poIdx := 0, hw := hwCU1, space := .global, addr := 1, order := .relaxed, scope := .dev, kind := .write 1 },
    { id := 5, tid := 2, poIdx := 1, hw := hwCU1, space := .global, addr := 0, order := .relaxed, scope := .dev, kind := .read 0 }
  ],
  rf := [(3, 1), (5, 0)],
  co := [(0, 2), (1, 4)]
}

theorem sbRelaxedWeak_admitted_racefree :
    Admitted sbRelaxedWeak ∧ hasDataRace sbRelaxedWeak = false := by
  constructor <;> native_decide

/--
  Litmus 7: `AtomicAdd_Dev_Coherence` (Two CUs doing `global_atomic_add_u32 ... scope:SCOPE_DEV`).
  1. Lost-update execution (both read `0` and write `1`) is FORBIDDEN by `atomicityOk`!
  2. Linearized execution (`0 → 1`, `1 → 2`) is ADMITTED and RACE-FREE!
-/
def atomicAddLostUpdate : CandidateExec := {
  events := #[
    { id := 0, tid := 0, poIdx := 0, hw := hwCU0, space := .global, addr := 0, order := .plain, scope := .dev, kind := .init },
    { id := 1, tid := 1, poIdx := 0, hw := hwCU0, space := .global, addr := 0, order := .acqRel, scope := .dev, kind := .rmw 0 1 },
    { id := 2, tid := 2, poIdx := 0, hw := hwCU1, space := .global, addr := 0, order := .acqRel, scope := .dev, kind := .rmw 0 1 }
  ],
  rf := [(1, 0), (2, 0)],
  co := [(0, 1), (1, 2), (0, 2)]
}

def atomicAddLinearized : CandidateExec := {
  events := #[
    { id := 0, tid := 0, poIdx := 0, hw := hwCU0, space := .global, addr := 0, order := .plain, scope := .dev, kind := .init },
    { id := 1, tid := 1, poIdx := 0, hw := hwCU0, space := .global, addr := 0, order := .acqRel, scope := .dev, kind := .rmw 0 1 },
    { id := 2, tid := 2, poIdx := 0, hw := hwCU1, space := .global, addr := 0, order := .acqRel, scope := .dev, kind := .rmw 1 2 }
  ],
  rf := [(1, 0), (2, 1)],
  co := [(0, 1), (1, 2), (0, 2)]
}

theorem atomicAdd_lost_update_forbidden : ¬ Admitted atomicAddLostUpdate := by
  unfold Admitted
  intro h
  have hfalse : isAdmitted atomicAddLostUpdate = false := by native_decide
  rw [hfalse] at h
  cases h

theorem atomicAdd_dev_safe : SafeExecs [atomicAddLostUpdate, atomicAddLinearized] := by
  rw [← checkSafeExecs_iff]
  native_decide

/--
  Litmus 8: `AtomicAdd_CU_CrossWG_Race` (Two CUs doing `global_atomic_add_u32` scoped only to `SCOPE_CU`).
  Even though both ops are RMWs, `SCOPE_CU` is NOT mutually inclusive across two CUs → HSA Data Race!
-/
def atomicAddScopeCuRace : CandidateExec := {
  events := #[
    { id := 0, tid := 0, poIdx := 0, hw := hwCU0, space := .global, addr := 0, order := .plain, scope := .dev, kind := .init },
    { id := 1, tid := 1, poIdx := 0, hw := hwCU0, space := .global, addr := 0, order := .acqRel, scope := .cu, kind := .rmw 0 1 },
    { id := 2, tid := 2, poIdx := 0, hw := hwCU1, space := .global, addr := 0, order := .acqRel, scope := .cu, kind := .rmw 1 2 }
  ],
  rf := [(1, 0), (2, 1)],
  co := [(0, 1), (1, 2), (0, 2)]
}

theorem atomicAddScopeCuRace_caught :
    Admitted atomicAddScopeCuRace ∧ hasDataRace atomicAddScopeCuRace = true := by
  constructor <;> native_decide

/-- Summary catalog for `clotho-chk` CLI reporting. -/
def allLitmusTests : List (String × CandidateExec × String) := [
  ("MP_Plain_CrossWG (weak r1=1,r2=0)",        mpPlainWeak,          "EXPECT: ADMITTED + DATA_RACE"),
  ("MP_ScopeCU_CrossWG (HSA scope bug)",       mpScopeCuBug,         "EXPECT: ADMITTED + DATA_RACE"),
  ("MP_ScopeDev_CrossWG (weak r1=1,r2=0)",     mpScopeDevWeak,       "EXPECT: FORBIDDEN"),
  ("MP_ScopeDev_CrossWG (sync r1=1,r2=42)",    mpScopeDevGood,       "EXPECT: ADMITTED + SAFE"),
  ("MP_LDS_SplitBarrier (weak r=0)",           mpLdsBarrierWeak,     "EXPECT: FORBIDDEN"),
  ("MP_LDS_SplitBarrier (sync r=99)",          mpLdsBarrierGood,     "EXPECT: ADMITTED + SAFE"),
  ("MP_LDS_MissingDscnt (no s_wait_dscnt)",    mpLdsMissingDscnt,    "EXPECT: ADMITTED + WAITCNT_HAZARD + DATA_RACE"),
  ("SB_CrossWG_Relaxed (weak r1=0,r2=0)",      sbRelaxedWeak,        "EXPECT: ADMITTED + SAFE (weak store buf)"),
  ("AtomicAdd_Dev (lost update 0->1,0->1)",    atomicAddLostUpdate,  "EXPECT: FORBIDDEN (atomicity)"),
  ("AtomicAdd_Dev (linearized 0->1->2)",       atomicAddLinearized,  "EXPECT: ADMITTED + SAFE"),
  ("AtomicAdd_ScopeCU_CrossWG (scope bug)",    atomicAddScopeCuRace, "EXPECT: ADMITTED + DATA_RACE")
]

/-- Exhaustive Search Litmus Specs (automatically enumerating ALL `(rf, co)` executions via `Clotho.Search`!). -/
def specMpScopeDevWeak : LitmusSpec := {
  name := "SEARCH: MP_ScopeDev_CrossWG (target weak r1=1, r2=0)"
  events := mpScopeDevWeak.events
  wantReads := [(4, 1), (5, 0)]
}

def specMpScopeCuWeak : LitmusSpec := {
  name := "SEARCH: MP_ScopeCU_CrossWG (HSA scope bug, target r1=1, r2=0)"
  events := mpScopeCuBug.events
  wantReads := [(4, 1), (5, 0)]
}

def specMpLdsBarrierWeak : LitmusSpec := {
  name := "SEARCH: MP_LDS_SplitBarrier (target weak r=0)"
  events := mpLdsBarrierWeak.events
  wantReads := [(4, 0)]
}

def specSbRelaxedWeak : LitmusSpec := {
  name := "SEARCH: SB_CrossWG_Relaxed (target weak r1=0, r2=0)"
  events := sbRelaxedWeak.events
  wantReads := [(3, 0), (5, 0)]
}

def specAtomicAddLost : LitmusSpec := {
  name := "SEARCH: AtomicAdd_Dev (target lost-update r1=0, r2=0)"
  events := atomicAddLostUpdate.events
  wantReads := [(1, 0), (2, 0)]
}

/-- Exhaustive certified proofs via `searchLitmus` (all `(rf, co)` executions searched!): -/
theorem search_mp_scope_dev_forbidden :
    (match searchLitmus specMpScopeDevWeak with | .forbidden _ => true | _ => false) = true := by
  native_decide

theorem search_mp_scope_cu_faulty :
    (match searchLitmus specMpScopeCuWeak with | .allowedFaulty _ true false _ => true | _ => false) = true := by
  native_decide

theorem search_mp_lds_barrier_forbidden :
    (match searchLitmus specMpLdsBarrierWeak with | .forbidden _ => true | _ => false) = true := by
  native_decide

theorem search_sb_relaxed_allowed_safe :
    (match searchLitmus specSbRelaxedWeak with | .allowedSafe _ _ => true | _ => false) = true := by
  native_decide

theorem search_atomic_add_lost_forbidden :
    (match searchLitmus specAtomicAddLost with | .forbidden _ => true | _ => false) = true := by
  native_decide

def allSearchSpecs : List LitmusSpec := [
  specMpScopeDevWeak,
  specMpScopeCuWeak,
  specMpLdsBarrierWeak,
  specSbRelaxedWeak,
  specAtomicAddLost
]

end Clotho.Litmus
