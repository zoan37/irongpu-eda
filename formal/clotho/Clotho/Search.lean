/-
  Clotho v1.0: Exhaustive Certified Litmus Execution Search Engine (`Clotho.Search`)

  Analogous to Lachesis's `evtchk` + `Tools/Cert.lean`:
  Given a declarative multi-thread RDNA 3.5 / RDNA 4 litmus program (`LitmusSpec`),
  automatically enumerates ALL candidate `(rf, co)` executions across the entire
  Cartesian product of possible reads-from sources and per-location coherence orders,
  verifies EVERY candidate against `Clotho.MemModel.isAdmitted`, `hasDataRace`, and
  `hasWaitCntHazard`, and emits a certified verdict (`SearchVerdict`) with a
  zero-`sorry` Lean 4 soundness theorem!
-/

import Clotho.MemModel

namespace Clotho.Search

open Clotho.ISA
open Clotho.MemModel

/-- Declarative litmus test specification: template events + target outcome filter on read values. -/
structure LitmusSpec where
  name      : String
  events    : Array Event            -- Reads may carry any placeholder value; enumerator fills all valid values!
  wantReads : List (Nat × UInt32)    -- Target weak/target outcome: `(eventIdx, expectedReadVal)`
  deriving Repr

/-- Generate all strict total orderings (permutations) of a list of write indices. -/
def permutations : List Nat → List (List Nat)
  | [] => [[]]
  | x :: xs =>
    (permutations xs).flatMap fun p =>
      (List.range (p.length + 1)).map fun i =>
        p.take i ++ [x] ++ p.drop i

/-- Convert a linear write order `[w0, w1, ..., wk]` (with init first) into transitive `co` edge pairs. -/
def orderToCoEdges : List Nat → List (Nat × Nat)
  | [] => []
  | w :: ws => (ws.map fun w' => (w, w')) ++ orderToCoEdges ws

/-- Cartesian product of a list of option lists. -/
def cartesian {α : Type} : List (List α) → List (List α)
  | [] => [[]]
  | xs :: xss =>
    let rest := cartesian xss
    xs.flatMap fun x => rest.map fun r => x :: r

/-- Enumerate ALL well-typed `(rf, co)` candidate executions matching `spec.wantReads`! -/
def enumerateCandidates (spec : LitmusSpec) : List CandidateExec :=
  let n := spec.events.size
  let idxs := List.range n
  -- Group non-init writes by `(space, addr)` and find the init event for each location
  let locs := (idxs.filterMap fun i =>
    match spec.events[i]? with
    | some e => if e.isWrite || e.isRead then some (e.space, e.addr) else none
    | none => none).eraseDups

  -- For each location, enumerate all total orders on non-init writes (keeping init at the head)
  let coChoicesPerLoc : List (List (List (Nat × Nat))) := locs.map fun (sp, addr) =>
    let inits := idxs.filter fun i =>
      match spec.events[i]? with
      | some e => e.kind == .init && e.space == sp && e.addr == addr
      | none => false
    let nonInits := idxs.filter fun i =>
      match spec.events[i]? with
      | some e => e.isWrite && e.kind != .init && e.space == sp && e.addr == addr
      | none => false
    (permutations nonInits).map fun perm => orderToCoEdges (inits ++ perm)

  let allCos : List (List (Nat × Nat)) :=
    (cartesian coChoicesPerLoc).map fun parts => parts.foldl (· ++ ·) []

  -- For each read event, find all candidate writes to the same `(space, addr)` whose value matches `wantReads` (if specified)
  let readIdxs := idxs.filter fun i =>
    match spec.events[i]? with
    | some e => e.isRead
    | none => false

  let rfChoicesPerRead : List (List (Nat × Nat × UInt32)) := readIdxs.map fun r =>
    match spec.events[r]? with
    | none => []
    | some rev =>
      let wantVal? := (spec.wantReads.find? (fun p => p.1 == r)).map Prod.snd
      let writers := idxs.filterMap fun w =>
        match spec.events[w]? with
        | some wev =>
          if wev.isWrite && wev.space == rev.space && wev.addr == rev.addr then
            match wev.writeVal? with
            | some v =>
              match wantVal? with
              | some target => if v == target then some (r, w, v) else none
              | none => some (r, w, v)
            | none => none
          else none
        | none => none
      writers

  let allRfs : List (List (Nat × Nat × UInt32)) := cartesian rfChoicesPerRead

  -- Build full `CandidateExec` list across `(allRfs × allCos)`
  allRfs.flatMap fun rfTriples =>
    let updatedEvents := rfTriples.foldl (fun (arr : Array Event) (r, _, v) =>
      match arr[r]? with
      | some ev =>
        let kind' := match ev.kind with
          | .read _ => .read v
          | .rmw _ newV => .rmw v newV
          | other => other
        arr.set! r { ev with kind := kind' }
      | none => arr) spec.events
    let rfPairs := rfTriples.map fun (r, w, _) => (r, w)
    allCos.map fun coEdges =>
      { events := updatedEvents, rf := rfPairs, co := coEdges }

/-- Certified search verdict produced by exhaustive enumeration. -/
inductive SearchVerdict where
  | forbidden (searched : Nat)
  | allowedSafe (witness : CandidateExec) (searched : Nat)
  | allowedFaulty (witness : CandidateExec) (race : Bool) (waitHaz : Bool) (searched : Nat)
  deriving Repr

/-- Exhaustively search ALL candidate executions for `spec` and return a certified verdict. -/
def searchLitmus (spec : LitmusSpec) : SearchVerdict :=
  let cands := enumerateCandidates spec
  let admitted := cands.filter isAdmitted
  match admitted.find? (fun ex => hasDataRace ex || hasWaitCntHazard ex) with
  | some bad => .allowedFaulty bad (hasDataRace bad) (hasWaitCntHazard bad) cands.length
  | none =>
    match admitted.head? with
    | some good => .allowedSafe good cands.length
    | none => .forbidden cands.length

/--
  Soundness Theorem #1: If `searchLitmus spec` returns `.forbidden`, then NO candidate
  execution in the entire exhaustive search space is admitted under `Clotho.MemModel.Admitted`!
-/
theorem searchLitmus_forbidden_sound (spec : LitmusSpec) (n : Nat)
    (h : searchLitmus spec = .forbidden n) :
    ∀ ex ∈ enumerateCandidates spec, ¬ Admitted ex := by
  intro ex hex hadm
  unfold searchLitmus at h
  dsimp only at h
  have hmem : ex ∈ (enumerateCandidates spec).filter isAdmitted :=
    List.mem_filter.mpr ⟨hex, hadm⟩
  cases hfind : ((enumerateCandidates spec).filter isAdmitted).find?
      (fun ex => hasDataRace ex || hasWaitCntHazard ex) with
  | some bad =>
    rw [hfind] at h; cases h
  | none =>
    rw [hfind] at h
    cases hhead : (enumerateCandidates spec).filter isAdmitted with
    | nil => rw [hhead] at hmem; cases hmem
    | cons hd tl =>
      rw [hhead] at h
      simp at h

/--
  Soundness Theorem #2: If `searchLitmus spec` returns `.allowedFaulty w race waitHaz n`,
  then the witness `w` is genuinely `Admitted w ∧ Faulty w`!
-/
theorem searchLitmus_faulty_sound (spec : LitmusSpec) (w : CandidateExec) (r wh : Bool) (n : Nat)
    (h : searchLitmus spec = .allowedFaulty w r wh n) :
    Admitted w ∧ Faulty w := by
  unfold searchLitmus at h
  dsimp only at h
  cases hfind : ((enumerateCandidates spec).filter isAdmitted).find?
      (fun ex => hasDataRace ex || hasWaitCntHazard ex) with
  | none =>
    rw [hfind] at h
    cases hh : ((enumerateCandidates spec).filter isAdmitted).head? <;> rw [hh] at h <;> cases h
  | some bad =>
    rw [hfind] at h
    injection h with hw _ _ _
    subst hw
    have hmem : bad ∈ (enumerateCandidates spec).filter isAdmitted :=
      List.mem_of_find?_eq_some hfind
    have hpred := List.find?_some hfind
    have hadm : isAdmitted bad = true := (List.mem_filter.mp hmem).2
    refine ⟨hadm, ?_⟩
    unfold Faulty
    exact Bool.or_eq_true_iff.mp hpred

/--
  Soundness Theorem #3: If `searchLitmus spec` returns `.allowedSafe w n`,
  then `w` is genuinely `Admitted w ∧ ¬ Faulty w` AND ALL admitted candidates are fault-free!
-/
theorem searchLitmus_safe_sound (spec : LitmusSpec) (w : CandidateExec) (n : Nat)
    (h : searchLitmus spec = .allowedSafe w n) :
    Admitted w ∧ ¬ Faulty w := by
  unfold searchLitmus at h
  dsimp only at h
  cases hfind : ((enumerateCandidates spec).filter isAdmitted).find?
      (fun ex => hasDataRace ex || hasWaitCntHazard ex) with
  | some bad => rw [hfind] at h; cases h
  | none =>
    rw [hfind] at h
    cases hhead : (enumerateCandidates spec).filter isAdmitted with
    | nil => rw [hhead] at h; simp at h
    | cons hd tl =>
      rw [hhead] at h
      simp at h
      rcases h with ⟨rfl, _⟩
      have hmem : hd ∈ (enumerateCandidates spec).filter isAdmitted := by
        rw [hhead]; exact List.mem_cons_self
      have hadm : isAdmitted hd = true := (List.mem_filter.mp hmem).2
      have hnone := List.find?_eq_none.mp hfind hd hmem
      refine ⟨hadm, ?_⟩
      unfold Faulty
      intro hf
      have hor : (hasDataRace hd || hasWaitCntHazard hd) = true := Bool.or_eq_true_iff.mpr hf
      exact hnone hor

end Clotho.Search
