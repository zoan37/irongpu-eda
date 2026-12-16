/-
  Clotho v1.0: A Formal Model of AMD RDNA 3.5 (gfx1151, Strix Halo) &
               AMD RDNA 4 (gfx1201, Radeon AI PRO R9700) in Lean 4
  Part 1: Dual-Architecture Wave32 Instruction Set Architecture (ISA) AST

  Supports the real AMDGPU assembly emitted by ROCm `hipcc -S -O2 --cuda-device-only`
  targeting BOTH:
  - `gfx1151` (RDNA 3.5 / Strix Halo Radeon 8060S):
      `s_waitcnt vmcnt(N) lgkmcnt(M)`, `s_waitcnt_vscnt`, `s_barrier`, `buffer_gl0_inv`,
      8-VGPR `v_wmma_f32_16x16x16_f16`, `v_mad_u64_u32`, VOPD dual-issue (`::`)
  - `gfx1201` (RDNA 4 / Radeon AI PRO R9700):
      split wait counters (`s_wait_kmcnt`, `s_wait_loadcnt`, `s_wait_storecnt`, `s_wait_dscnt`,
      `s_wait_loadcnt_dscnt`), split barriers (`s_barrier_signal`/`s_barrier_wait`),
      `global_inv scope:SCOPE_*`, 4-VGPR `v_wmma_f32_16x16x16_f16`, `v_mad_co_u64_u32`, VOPD (`::`)
-/

namespace Clotho.ISA

/-- Target AMD GPU microarchitecture supported by Clotho. -/
inductive Arch where
  | gfx1151  -- RDNA 3.5 (Strix Halo / Radeon 8060S, unified 128 GB memory, Wave32)
  | gfx1201  -- RDNA 4   (Radeon AI PRO R9700, 32 GB GDDR6, Wave32)
  deriving DecidableEq, Repr, BEq, Inhabited

def Arch.display : Arch → String
  | .gfx1151 => "gfx1151 (RDNA 3.5 / Strix Halo)"
  | .gfx1201 => "gfx1201 (RDNA 4 / R9700)"

/-- AMD HSA / RDNA memory synchronization scopes (ordered by hardware inclusion). -/
inductive Scope where
  | wave   -- Single Wave32 (32 lanes)
  | cu     -- Workgroup / Compute Unit (SCOPE_CU)
  | se     -- Shader Engine (SCOPE_SE)
  | dev    -- GPU Device (SCOPE_DEV: entire R9700 or Strix Halo)
  | sys    -- System-wide coherent (SCOPE_SYS: unified host+GPU on Strix Halo / PCIe on R9700)
  deriving DecidableEq, Repr, BEq, Inhabited

def Scope.rank : Scope → Nat
  | .wave => 0
  | .cu   => 1
  | .se   => 2
  | .dev  => 3
  | .sys  => 4

def Scope.le (a b : Scope) : Bool := a.rank ≤ b.rank

/-- RDNA 4 temporal / cache policy hints (`th:TH_*`). -/
inductive TemporalHint where
  | nt
  | atomicRet
  | atomicNoRet
  | coherent
  deriving DecidableEq, Repr, BEq, Inhabited

/-- Special hardware registers on RDNA 3.5 / RDNA 4 Wave32. -/
inductive SpecialReg where
  | execLo  -- Wave32 active-lane mask (32-bit)
  | vccLo   -- Wave32 vector condition code / carry mask (32-bit)
  | scc     -- Scalar condition code (1-bit)
  | ttmp9   -- Workgroup ID X (on gfx1201 AMDHSA)
  | null    -- Discard / zero sink
  | off     -- Zero offset sentinel in global_load/store
  deriving DecidableEq, Repr, BEq, Inhabited

/-- General operand in RDNA 3.5 / RDNA 4 assembly (including negated VGPR/SGPR & FP literals). -/
inductive Operand where
  | sgpr (idx : Nat)
  | sgprRange (lo hi : Nat)
  | vgpr (idx : Nat)
  | vgprRange (lo hi : Nat)
  | special (r : SpecialReg)
  | imm (val : Int)
  | fimm (text : String)      -- FP literal like `1.0`, `0.5`, `-1.0`
  | neg (inner : Operand)     -- Source negation modifier like `-v12`, `-v11`
  deriving Repr, BEq, Inhabited

/-- Signed, unsigned, 64-bit, and IEEE-754 FP32 comparison predicates. -/
inductive CmpOp where
  | eqU32 | neU32 | ltU32 | leU32 | gtU32 | geU32
  | eqI32 | neI32 | ltI32 | leI32 | gtI32 | geI32
  | eqU64 | neU64 | ltU64 | leU64 | gtU64 | geU64
  | eqI64 | neI64 | ltI64 | leI64 | gtI64 | geI64
  | eqF32 | neF32 | ltF32 | leF32 | gtF32 | geF32 | classF32
  deriving DecidableEq, Repr, BEq, Inhabited

/-- RDNA 4 (`gfx1201`) split asynchronous wait counter kinds. -/
inductive WaitKind where
  | kmcnt        -- Scalar / constant memory (`s_load_*`)
  | loadcnt      -- Global VMEM loads (`global_load_*`)
  | storecnt     -- Global VMEM stores (`global_store_*`)
  | dscnt        -- Local Data Share (`ds_load_*`, `ds_store_*`)
  | loadcntDscnt -- Combined VMEM load + LDS wait (`s_wait_loadcnt_dscnt`)
  | bvhcnt       -- Raytracing BVH counter
  deriving DecidableEq, Repr, BEq, Inhabited

/-- Global memory access bit-width / half-packing mode. -/
inductive MemWidth where
  | b32 | b64 | b128 | u16 | d16Lo | d16Hi
  deriving DecidableEq, Repr, BEq, Inhabited

/-- Unified RDNA 3.5 (`gfx1151`) & RDNA 4 (`gfx1201`) machine instructions. -/
inductive Inst where
  -- Scalar memory (SMEM, tracked by `lgkmcnt` on gfx1151, `kmcnt` on gfx1201)
  | sLoadB32  (dst base : Operand) (offset : Int)
  | sLoadB64  (dst base : Operand) (offset : Int)
  | sLoadB128 (dst base : Operand) (offset : Int)
  | sLoadB256 (dst base : Operand) (offset : Int)

  -- Scalar ALU (SALU — integer & FP32)
  | sMovB32    (dst src : Operand)
  | sAndB32    (dst a b : Operand)
  | sAndNot1B32 (dst a b : Operand)
  | sOrB32     (dst a b : Operand)
  | sXorB32    (dst a b : Operand)
  | sAddU32    (dst a b : Operand)
  | sSubU32    (dst a b : Operand)
  | sMulI32    (dst a b : Operand)
  | sLshlB32   (dst a b : Operand)
  | sLshrB32   (dst a b : Operand)
  | sBcnt1I32  (dst src : Operand)
  | sCmp       (op : CmpOp) (a b : Operand)
  | sAddF32    (dst a b : Operand)
  | sSubF32    (dst a b : Operand)
  | sMulF32    (dst a b : Operand)

  -- Control flow
  | sCbranchExecz  (label : String)
  | sCbranchExecnz (label : String)
  | sCbranchVccz   (label : String)
  | sCbranchVccnz  (label : String)
  | sCbranchScc0   (label : String)
  | sCbranchScc1   (label : String)
  | sBranch        (label : String)
  | sEndpgm

  -- RDNA 4 (`gfx1201`) split wait counters
  | sWait       (kind : WaitKind) (count : Nat)
  -- RDNA 3.5 (`gfx1151`) unified wait counters (`s_waitcnt vmcnt(N) lgkmcnt(M)`, `s_waitcnt_vscnt`)
  | sWaitcnt    (vmcnt? lgkmcnt? expcnt? : Option Nat)
  | sWaitcntVscnt (count : Nat)
  -- Pipeline scheduling hints & clauses (both architectures)
  | sWaitAlu    (mask : Nat)
  | sDelayAlu   (hint : String)
  | sClause     (count : Nat)

  -- Barriers & Cache Coherence (RDNA 3.5 unified vs RDNA 4 split)
  | sBarrier                       -- gfx1151 unified workgroup barrier
  | sBarrierSignal (barrierId : Int) -- gfx1201 split barrier signal
  | sBarrierWait   (barrierId : Int) -- gfx1201 split barrier wait
  | bufferGl0Inv                   -- gfx1151 L0 cache invalidate
  | bufferGl1Inv                   -- gfx1151 L1 cache invalidate
  | globalInv      (scope : Scope) -- gfx1201 scoped cache invalidate
  | globalWb       (scope : Scope) -- gfx1201 scoped cache writeback

  -- Integer Vector ALU (VALU, executed per active lane in `exec_lo`)
  | vMovB32       (dst src : Operand)
  | vAddNcU32     (dst a b : Operand)
  | vSubNcU32     (dst a b : Operand)
  | vAddCoU32     (dst carry a b : Operand)
  | vAddCoCiU32   (dst carryOut a b carryIn : Operand)
  | vSubCoU32     (dst borrow a b : Operand)
  | vMadCoU64U32  (dst carry a b c : Operand) -- Covers both gfx1151 `v_mad_u64_u32` and gfx1201 `v_mad_co_u64_u32`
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
  | vCmpx         (op : CmpOp) (a b : Operand)
  | vCndmaskB32   (dst falseVal trueVal mask : Operand)
  | vMbcntLoU32   (dst mask acc : Operand)

  -- IEEE-754 FP32 Vector ALU (both gfx1151 & gfx1201)
  | vAddF32       (dst a b : Operand)
  | vSubF32       (dst a b : Operand)
  | vMulF32       (dst a b : Operand)
  | vFmaF32       (dst a b c : Operand)
  | vFmacF32      (dst a b : Operand)        -- dst := fma(a, b, dst)
  | vMaxF32       (dst a b : Operand)
  | vMinF32       (dst a b : Operand)
  | vSqrtF32      (dst src : Operand)
  | vRcpF32       (dst src : Operand)
  | vExpF32       (dst src : Operand)
  | vDivScaleF32  (dst vccOut a b c : Operand)
  | vDivFmasF32   (dst a b c : Operand)
  | vDivFixupF32  (dst a b c : Operand)

  -- RDNA 3.5 / RDNA 4 VOPD Dual-Issue Parallel Pair (`opX :: opY`)
  -- Hardware reads ALL source operands of BOTH `lhs` and `rhs` BEFORE either writes!
  | vDual         (lhs rhs : Inst)

  -- RDNA 3.5 / RDNA 4 Wave32 Matrix Core (WMMA 16×16×16)
  | vWmmaF32F16   (dst a b c : Operand)
  | vWmmaF32BF16  (dst a b c : Operand)

  -- Global Vector Memory (VMEM, tracked by `vmcnt`/`vscnt` on gfx1151, `loadcnt`/`storecnt` on gfx1201)
  | globalLoad    (w : MemWidth) (dst addr saddr : Operand) (offset : Int) (scope : Scope)
  | globalStore   (w : MemWidth) (addr data saddr : Operand) (offset : Int) (scope : Scope)
  | globalAtomicAddU32  (dstOpt : Option Operand) (vaddr data saddr : Operand)
                        (offset : Int) (scope : Scope) (th : TemporalHint)
  | globalAtomicMaxU32  (dstOpt : Option Operand) (vaddr data saddr : Operand)
                        (offset : Int) (scope : Scope) (th : TemporalHint)
  | globalAtomicMinU32  (dstOpt : Option Operand) (vaddr data saddr : Operand)
                        (offset : Int) (scope : Scope) (th : TemporalHint)
  | globalAtomicCmpswap (dstOpt : Option Operand) (vaddr data saddr : Operand)
                        (offset : Int) (scope : Scope) (th : TemporalHint)

  -- Local Data Share (LDS, tracked by `lgkmcnt` on gfx1151, `dscnt` on gfx1201)
  | dsLoadB32       (dst addr : Operand) (offset : Int)
  | dsLoadB64       (dst addr : Operand) (offset : Int)
  | dsLoadB128      (dst addr : Operand) (offset : Int)
  | dsLoad2AddrB32  (dst addr : Operand) (offset0 offset1 : Int)
  | dsStoreB32      (addr data : Operand) (offset : Int)
  | dsStoreB64      (addr data : Operand) (offset : Int)
  | dsStoreB128     (addr data : Operand) (offset : Int)
  | dsStore2AddrB32 (addr d0 d1 : Operand) (offset0 offset1 : Int)

  -- Per-lane Private Scratchpad Memory (tracked by `vmcnt` / `loadcnt` / `storecnt`)
  | scratchLoad     (dst addr saddr : Operand) (offset : Int)
  | scratchStore    (addr data saddr : Operand) (offset : Int)

  -- General pure-register VALU / SALU instructions (tracks 100% of src/dst deps!)
  | vAlu            (mnem : String) (dst : Operand) (srcs : List Operand)
  | sAlu            (mnem : String) (dst : Operand) (srcs : List Operand)
  deriving Repr, BEq

instance : Inhabited Inst := ⟨.sEndpgm⟩

/-- AMDHSA kernel descriptor metadata parsed from `.amdhsa_kernel ... .end_amdhsa_kernel`. -/
structure KernelMeta where
  name                  : String
  arch                  : Arch := .gfx1201
  groupSegmentFixedSize : Nat := 0
  kernargSize           : Nat := 0
  wavefrontSize32       : Bool := true
  nextFreeVgpr          : Nat := 0
  nextFreeSgpr          : Nat := 0
  memoryOrdered         : Bool := true
  forwardProgress       : Bool := true
  deriving DecidableEq, Repr, BEq, Inhabited

/-- A parsed RDNA 3.5 (`gfx1151`) or RDNA 4 (`gfx1201`) GPU kernel program. -/
structure Kernel where
  name   : String
  meta   : KernelMeta
  insts  : Array Inst
  labels : List (String × Nat)
  deriving Repr, BEq, Inhabited

def Kernel.findLabel (k : Kernel) (lbl : String) : Option Nat :=
  (k.labels.find? (fun p => p.1 == lbl)).map Prod.snd

end Clotho.ISA
