/-
  Clotho: A Formal Model of AMD RDNA 4 (gfx1201, Radeon AI PRO R9700) in Lean 4
  Part 1: RDNA 4 Wave32 Instruction Set Architecture (ISA) AST

  Models the exact AMDGPU gfx1201 assembly emitted by ROCm `hipcc -S --offload-arch=gfx1201`:
  - Wave32 execution model (32 lanes, `exec_lo`, `vcc_lo`, `scc`)
  - Split RDNA 4 wait counters (`s_wait_kmcnt`, `s_wait_loadcnt`, `s_wait_storecnt`,
    `s_wait_dscnt`, `s_wait_loadcnt_dscnt`, `s_wait_alu`)
  - Split RDNA 4 workgroup barriers (`s_barrier_signal`, `s_barrier_wait`)
  - Explicit HSA memory scopes (`SCOPE_CU`, `SCOPE_SE`, `SCOPE_DEV`, `SCOPE_SYS`)
  - Global VMEM, LDS (Local Data Share), SALU, VALU, and Atomic operations
-/

namespace Clotho.ISA

/-- AMD HSA / RDNA 4 memory synchronization scopes (ordered by hardware inclusion). -/
inductive Scope where
  | wave   -- Single Wave32 (32 lanes)
  | cu     -- Workgroup / Compute Unit (SCOPE_CU)
  | se     -- Shader Engine (SCOPE_SE)
  | dev    -- GPU Device (SCOPE_DEV, e.g., entire Radeon AI PRO R9700)
  | sys    -- System-wide coherent (SCOPE_SYS, host + GPU)
  deriving DecidableEq, Repr, BEq, Inhabited

/-- Ordering rank of RDNA 4 memory scopes. -/
def Scope.rank : Scope → Nat
  | .wave => 0
  | .cu   => 1
  | .se   => 2
  | .dev  => 3
  | .sys  => 4

def Scope.le (a b : Scope) : Bool := a.rank ≤ b.rank

/-- RDNA 4 temporal / cache policy hints (`th:TH_*`). -/
inductive TemporalHint where
  | nt          -- Non-temporal / default
  | atomicRet   -- TH_ATOMIC_RETURN (returns old value)
  | atomicNoRet -- Default no-return atomic
  | coherent    -- Coherent bypass
  deriving DecidableEq, Repr, BEq, Inhabited

/-- Special hardware registers on RDNA 4 Wave32. -/
inductive SpecialReg where
  | execLo  -- Wave32 active-lane mask (32-bit)
  | vccLo   -- Wave32 vector condition code / carry mask (32-bit)
  | scc     -- Scalar condition code (1-bit)
  | ttmp9   -- Workgroup ID X (on gfx1201 AMDHSA)
  | null    -- Discard / zero sink
  | off     -- Zero offset sentinel in global_load/store
  deriving DecidableEq, Repr, BEq, Inhabited

/-- General operand in RDNA 4 assembly. -/
inductive Operand where
  | sgpr (idx : Nat)                -- s0..s105
  | sgprRange (lo hi : Nat)         -- s[lo:hi]
  | vgpr (idx : Nat)                -- v0..v255
  | vgprRange (lo hi : Nat)         -- v[lo:hi]
  | special (r : SpecialReg)        -- exec_lo, vcc_lo, ttmp9, null, off
  | imm (val : Int)                 -- Decimal or hex literal
  deriving DecidableEq, Repr, BEq, Inhabited

/-- Signed/unsigned comparison predicates for `v_cmp_*` / `v_cmpx_*` / `s_cmp_*`. -/
inductive CmpOp where
  | eqU32 | neU32 | ltU32 | leU32 | gtU32 | geU32
  | eqI32 | neI32 | ltI32 | leI32 | gtI32 | geI32
  deriving DecidableEq, Repr, BEq, Inhabited

/-- RDNA 4 split asynchronous wait counter kinds (new in gfx12 / RDNA 4). -/
inductive WaitKind where
  | kmcnt        -- Scalar / constant memory (`s_load_*`)
  | loadcnt      -- Global VMEM loads (`global_load_*`)
  | storecnt     -- Global VMEM stores (`global_store_*`)
  | dscnt        -- Local Data Share (`ds_load_*`, `ds_store_*`)
  | loadcntDscnt -- Combined VMEM load + LDS wait (`s_wait_loadcnt_dscnt`)
  | bvhcnt       -- Raytracing BVH counter
  deriving DecidableEq, Repr, BEq, Inhabited

/-- RDNA 4 (`gfx1201`) machine instructions. -/
inductive Inst where
  -- Scalar memory (SMEM, tracked by `kmcnt`)
  | sLoadB32  (dst : Operand) (base : Operand) (offset : Int)
  | sLoadB64  (dst : Operand) (base : Operand) (offset : Int)
  | sLoadB128 (dst : Operand) (base : Operand) (offset : Int)

  -- Scalar ALU (SALU)
  | sMovB32    (dst src : Operand)
  | sAndB32    (dst a b : Operand)
  | sAndNot1B32 (dst a b : Operand) -- dst := a &&& (~~~b) (RDNA4 wave loop-exit lane mask!)
  | sOrB32     (dst a b : Operand)
  | sXorB32    (dst a b : Operand)
  | sAddU32    (dst a b : Operand)
  | sSubU32    (dst a b : Operand)
  | sMulI32    (dst a b : Operand)
  | sLshlB32   (dst a b : Operand)
  | sLshrB32   (dst a b : Operand)
  | sBcnt1I32  (dst src : Operand)
  | sCmp       (op : CmpOp) (a b : Operand)

  -- Control flow
  | sCbranchExecz  (label : String)
  | sCbranchExecnz (label : String)
  | sCbranchScc0   (label : String)
  | sCbranchScc1   (label : String)
  | sBranch        (label : String)
  | sEndpgm

  -- RDNA 4 Split Wait Counters, Pipeline Hints & Clauses
  | sWait       (kind : WaitKind) (count : Nat)
  | sWaitAlu    (mask : Nat)
  | sDelayAlu   (hint : String)
  | sClause     (count : Nat)

  -- RDNA 4 Split Barriers & Cache Coherence
  | sBarrierSignal (barrierId : Int)
  | sBarrierWait   (barrierId : Int)
  | globalInv      (scope : Scope)
  | globalWb       (scope : Scope)

  -- Vector ALU (VALU, executed per active lane in `exec_lo`)
  | vMovB32       (dst src : Operand)
  | vAddNcU32     (dst a b : Operand)
  | vSubNcU32     (dst a b : Operand)
  | vAddCoU32     (dst carry a b : Operand)
  | vAddCoCiU32   (dst carryOut a b carryIn : Operand)
  | vSubCoU32     (dst borrow a b : Operand)
  | vMadCoU64U32  (dst carry a b c : Operand)
  | vMulLoU32     (dst a b : Operand)
  | vLshlrevB32   (dst shift src : Operand)
  | vLshlrevB64   (dst shift src : Operand)
  | vLshrrevB32   (dst shift src : Operand)
  | vAshrrevI32   (dst shift src : Operand)
  | vAndB32       (dst a b : Operand)
  | vOrB32        (dst a b : Operand)
  | vXorB32       (dst a b : Operand)
  | vMinI32       (dst a b : Operand)
  | vMaxI32       (dst a b : Operand)
  | vMinU32       (dst a b : Operand)
  | vMaxU32       (dst a b : Operand)
  | vCmp          (op : CmpOp) (dst a b : Operand)
  | vCmpx         (op : CmpOp) (a b : Operand) -- Writes `exec_lo` directly
  | vCndmaskB32   (dst falseVal trueVal mask : Operand)
  | vMbcntLoU32   (dst mask acc : Operand)

  -- Global Vector Memory (VMEM, tracked by `loadcnt` / `storecnt`)
  | globalLoadB32       (dst addr saddr : Operand) (offset : Int) (scope : Scope)
  | globalStoreB32      (addr data saddr : Operand) (offset : Int) (scope : Scope)
  | globalAtomicAddU32  (dstOpt : Option Operand) (vaddr data saddr : Operand)
                        (offset : Int) (scope : Scope) (th : TemporalHint)
  | globalAtomicMaxU32  (dstOpt : Option Operand) (vaddr data saddr : Operand)
                        (offset : Int) (scope : Scope) (th : TemporalHint)
  | globalAtomicMinU32  (dstOpt : Option Operand) (vaddr data saddr : Operand)
                        (offset : Int) (scope : Scope) (th : TemporalHint)
  | globalAtomicCmpswap (dstOpt : Option Operand) (vaddr data saddr : Operand)
                        (offset : Int) (scope : Scope) (th : TemporalHint)

  -- Local Data Share (LDS, tracked by `dscnt`)
  | dsLoadB32       (dst addr : Operand) (offset : Int)
  | dsLoad2AddrB32  (dst addr : Operand) (offset0 offset1 : Int)
  | dsStoreB32      (addr data : Operand) (offset : Int)
  deriving Repr, BEq

instance : Inhabited Inst := ⟨.sEndpgm⟩

/-- AMDHSA kernel descriptor metadata parsed from `.amdhsa_kernel ... .end_amdhsa_kernel`. -/
structure KernelMeta where
  name                  : String
  groupSegmentFixedSize : Nat := 0
  kernargSize           : Nat := 0
  wavefrontSize32       : Bool := true
  nextFreeVgpr          : Nat := 0
  nextFreeSgpr          : Nat := 0
  memoryOrdered         : Bool := true
  forwardProgress       : Bool := true
  deriving DecidableEq, Repr, BEq, Inhabited

/-- A parsed RDNA 4 (`gfx1201`) GPU kernel program. -/
structure Kernel where
  name   : String
  meta   : KernelMeta
  insts  : Array Inst
  labels : List (String × Nat) -- label name → instruction index
  deriving Repr, BEq, Inhabited

/-- Resolve a branch label to an instruction PC. -/
def Kernel.findLabel (k : Kernel) (lbl : String) : Option Nat :=
  (k.labels.find? (fun p => p.1 == lbl)).map Prod.snd

end Clotho.ISA
