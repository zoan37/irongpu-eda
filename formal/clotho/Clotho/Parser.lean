/-
  Clotho: RDNA 4 (gfx1201) AMDGPU Assembly Frontend Parser

  Directly parses `.s` assembly emitted by ROCm `hipcc -S -O2 --cuda-device-only --offload-arch=gfx1201`
  into `Clotho.ISA.Kernel`, including `.amdhsa_kernel` metadata, labels, register ranges,
  RDNA 4 split wait counters, split barriers, and explicit `scope:SCOPE_*` / `th:TH_*` modifiers.
-/

import Clotho.ISA

namespace Clotho.Parser

open Clotho.ISA

/-- Strip `; ...` line comments and trim surrounding whitespace. -/
def stripComment (line : String) : String :=
  match line.splitOn ";" with
  | [] => ""
  | h :: _ => h.trim

/-- Parse a decimal or `0x`-prefixed hex integer (possibly signed). -/
def parseIntLit (s : String) : Option Int :=
  let s := s.trim
  if s.startsWith "-0x" || s.startsWith "-0X" then
    let hex := s.drop 3
    let val? := hex.foldl (fun acc c =>
      acc.bind fun n =>
        if '0' ≤ c && c ≤ '9' then some (n * 16 + (c.toNat - '0'.toNat))
        else if 'a' ≤ c && c ≤ 'f' then some (n * 16 + 10 + (c.toNat - 'a'.toNat))
        else if 'A' ≤ c && c ≤ 'F' then some (n * 16 + 10 + (c.toNat - 'A'.toNat))
        else none) (some 0)
    val?.map (fun n => -(Int.ofNat n))
  else if s.startsWith "0x" || s.startsWith "0X" then
    let hex := s.drop 2
    let val? := hex.foldl (fun acc c =>
      acc.bind fun n =>
        if '0' ≤ c && c ≤ '9' then some (n * 16 + (c.toNat - '0'.toNat))
        else if 'a' ≤ c && c ≤ 'f' then some (n * 16 + 10 + (c.toNat - 'a'.toNat))
        else if 'A' ≤ c && c ≤ 'F' then some (n * 16 + 10 + (c.toNat - 'A'.toNat))
        else none) (some 0)
    val?.map Int.ofNat
  else
    s.toInt?

/-- Parse an RDNA 4 operand (`s0`, `s[0:1]`, `v2`, `v[2:3]`, `exec_lo`, `vcc_lo`, `ttmp9`, `null`, `off`, immediates). -/
def parseOperand (raw : String) : Except String Operand :=
  let s := raw.trim
  if s == "exec_lo" || s == "exec" then .ok (.special .execLo)
  else if s == "vcc_lo" || s == "vcc" then .ok (.special .vccLo)
  else if s == "scc" then .ok (.special .scc)
  else if s == "ttmp9" then .ok (.special .ttmp9)
  else if s == "null" then .ok (.special .null)
  else if s == "off" then .ok (.special .off)
  else if s.startsWith "s[" && s.endsWith "]" then
    let inner := (s.drop 2).dropRight 1
    match inner.splitOn ":" with
    | [a, b] =>
      match a.toNat?, b.toNat? with
      | some lo, some hi => .ok (.sgprRange lo hi)
      | _, _ => .error s!"bad sgpr range: {s}"
    | _ => .error s!"bad sgpr range: {s}"
  else if s.startsWith "v[" && s.endsWith "]" then
    let inner := (s.drop 2).dropRight 1
    match inner.splitOn ":" with
    | [a, b] =>
      match a.toNat?, b.toNat? with
      | some lo, some hi => .ok (.vgprRange lo hi)
      | _, _ => .error s!"bad vgpr range: {s}"
    | _ => .error s!"bad vgpr range: {s}"
  else if s.startsWith "s" then
    match (s.drop 1).toNat? with
    | some n => .ok (.sgpr n)
    | none => .error s!"bad sgpr: {s}"
  else if s.startsWith "v" then
    match (s.drop 1).toNat? with
    | some n => .ok (.vgpr n)
    | none => .error s!"bad vgpr: {s}"
  else
    match parseIntLit s with
    | some i => .ok (.imm i)
    | none => .error s!"unknown operand: {s}"

/-- Split instruction arguments on commas, and peel trailing whitespace-separated modifiers
    like `scope:SCOPE_DEV`, `th:TH_ATOMIC_RETURN`, `offset:16`, `offset1:16`. -/
def splitOperandsAndMods (rest : String) : List String × List String :=
  let commaParts := (rest.splitOn ",").map String.trim |>.filter (fun s => !s.isEmpty)
  match commaParts.reverse with
  | [] => ([], [])
  | lastPart :: initRev =>
    let tokens := (lastPart.splitOn " ").filter (fun s => !s.isEmpty)
    match tokens with
    | [] => (initRev.reverse, [])
    | firstTok :: modToks =>
      if firstTok.contains ':' && !(firstTok.contains '[') then
        (initRev.reverse, tokens)
      else
        ((firstTok :: initRev).reverse, modToks)

def parseScopeMod (mods : List String) (defaultScope : Scope := .cu) : Scope :=
  mods.foldl (fun acc m =>
    if m == "scope:SCOPE_CU" then .cu
    else if m == "scope:SCOPE_SE" then .se
    else if m == "scope:SCOPE_DEV" then .dev
    else if m == "scope:SCOPE_SYS" then .sys
    else acc) defaultScope

def parseThMod (mods : List String) : TemporalHint :=
  mods.foldl (fun acc m =>
    if m == "th:TH_ATOMIC_RETURN" then .atomicRet
    else if m == "th:TH_LOAD_NT" || m == "th:TH_STORE_NT" then .nt
    else acc) .atomicNoRet

def parseOffsetMod (mods : List String) (key : String := "offset:") : Int :=
  mods.foldl (fun acc m =>
    if m.startsWith key then
      match parseIntLit (m.drop key.length) with
      | some v => v
      | none => acc
    else acc) 0

/-- Strip `_e32` / `_e64` encoding suffixes used by LLVM AMDGPU. -/
def stripEncSuffix (mnem : String) : String :=
  if mnem.endsWith "_e32" || mnem.endsWith "_e64" then
    mnem.dropRight 4
  else
    mnem

def parseCmpSuffix (s : String) : Option CmpOp :=
  match s with
  | "eq_u32" => some .eqU32
  | "ne_u32" | "lg_u32" => some .neU32
  | "lt_u32" => some .ltU32
  | "le_u32" => some .leU32
  | "gt_u32" => some .gtU32
  | "ge_u32" => some .geU32
  | "eq_i32" => some .eqI32
  | "ne_i32" | "lg_i32" => some .neI32
  | "lt_i32" => some .ltI32
  | "le_i32" => some .leI32
  | "gt_i32" => some .gtI32
  | "ge_i32" => some .geI32
  | _ => none

/-- Parse a single RDNA 4 (`gfx1201`) assembly instruction line. -/
def parseInst (line : String) : Except String Inst := do
  let trimmed := line.trim
  let splitIdx := trimmed.posOf ' '
  let tabIdx := trimmed.posOf '\t'
  let sepPos := if splitIdx.byteIdx < tabIdx.byteIdx then splitIdx else tabIdx
  let rawMnem := (trimmed.extract 0 sepPos).trim
  let rest := (trimmed.extract sepPos trimmed.endPos).trim
  let mnem := stripEncSuffix rawMnem
  let (args, mods) := splitOperandsAndMods rest

  -- Zero-operand & control flow
  if mnem == "s_endpgm" then return .sEndpgm
  if mnem == "s_cbranch_execz" then return .sCbranchExecz rest
  if mnem == "s_cbranch_execnz" then return .sCbranchExecnz rest
  if mnem == "s_cbranch_scc0" then return .sCbranchScc0 rest
  if mnem == "s_cbranch_scc1" then return .sCbranchScc1 rest
  if mnem == "s_branch" then return .sBranch rest
  if mnem == "s_delay_alu" then return .sDelayAlu rest

  -- Split wait counters & clauses
  if mnem == "s_wait_kmcnt" then
    match parseIntLit rest with
    | some n => return .sWait .kmcnt n.toNat
    | none => throw s!"bad s_wait_kmcnt arg: {rest}"
  if mnem == "s_wait_loadcnt" then
    match parseIntLit rest with
    | some n => return .sWait .loadcnt n.toNat
    | none => throw s!"bad s_wait_loadcnt arg: {rest}"
  if mnem == "s_wait_storecnt" then
    match parseIntLit rest with
    | some n => return .sWait .storecnt n.toNat
    | none => throw s!"bad s_wait_storecnt arg: {rest}"
  if mnem == "s_wait_dscnt" then
    match parseIntLit rest with
    | some n => return .sWait .dscnt n.toNat
    | none => throw s!"bad s_wait_dscnt arg: {rest}"
  if mnem == "s_wait_loadcnt_dscnt" then
    match parseIntLit rest with
    | some n => return .sWait .loadcntDscnt n.toNat
    | none => throw s!"bad s_wait_loadcnt_dscnt arg: {rest}"
  if mnem == "s_wait_alu" then
    match parseIntLit rest with
    | some n => return .sWaitAlu n.toNat
    | none => throw s!"bad s_wait_alu arg: {rest}"
  if mnem == "s_clause" then
    match parseIntLit rest with
    | some n => return .sClause n.toNat
    | none => throw s!"bad s_clause arg: {rest}"

  -- Split barriers & cache ops
  if mnem == "s_barrier_signal" then
    match parseIntLit rest with
    | some n => return .sBarrierSignal n
    | none => throw s!"bad s_barrier_signal arg: {rest}"
  if mnem == "s_barrier_wait" then
    match parseIntLit rest with
    | some n => return .sBarrierWait n
    | none => throw s!"bad s_barrier_wait arg: {rest}"
  if mnem == "global_inv" then
    return .globalInv (parseScopeMod (rest.splitOn " ") .cu)
  if mnem == "global_wb" then
    return .globalWb (parseScopeMod (rest.splitOn " ") .cu)

  -- Compare instructions: v_cmpx_*, v_cmp_*, s_cmp_*
  if mnem.startsWith "v_cmpx_" then
    let suff := mnem.drop 7
    match parseCmpSuffix suff, args with
    | some op, [a, b] => return .vCmpx op (← parseOperand a) (← parseOperand b)
    | _, _ => throw s!"unsupported v_cmpx: {line}"
  if mnem.startsWith "v_cmp_" then
    let suff := mnem.drop 6
    match parseCmpSuffix suff, args with
    | some op, [d, a, b] => return .vCmp op (← parseOperand d) (← parseOperand a) (← parseOperand b)
    | some op, [a, b] => return .vCmp op (.special .vccLo) (← parseOperand a) (← parseOperand b)
    | _, _ => throw s!"unsupported v_cmp: {line}"
  if mnem.startsWith "s_cmp_" then
    let suff := mnem.drop 6
    match parseCmpSuffix suff, args with
    | some op, [a, b] => return .sCmp op (← parseOperand a) (← parseOperand b)
    | _, _ => throw s!"unsupported s_cmp: {line}"

  -- Scalar memory loads
  if mnem == "s_load_b32" || mnem == "s_load_b64" || mnem == "s_load_b128" then
    match args with
    | [d, b, off] =>
      let dst ← parseOperand d
      let base ← parseOperand b
      let offInt ← match parseIntLit off with | some v => .ok v | none => .error s!"bad offset: {off}"
      if mnem == "s_load_b32" then return .sLoadB32 dst base offInt
      else if mnem == "s_load_b64" then return .sLoadB64 dst base offInt
      else return .sLoadB128 dst base offInt
    | _ => throw s!"bad s_load args: {line}"

  -- SALU
  match mnem, args with
  | "s_mov_b32", [d, s] => return .sMovB32 (← parseOperand d) (← parseOperand s)
  | "s_and_b32", [d, a, b] => return .sAndB32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "s_and_not1_b32", [d, a, b] => return .sAndNot1B32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "s_or_b32",  [d, a, b] => return .sOrB32  (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "s_xor_b32", [d, a, b] => return .sXorB32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "s_add_u32", [d, a, b] => return .sAddU32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "s_sub_u32", [d, a, b] => return .sSubU32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "s_mul_i32", [d, a, b] => return .sMulI32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "s_lshl_b32", [d, a, b] => return .sLshlB32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "s_lshr_b32", [d, a, b] => return .sLshrB32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "s_bcnt1_i32_b32", [d, s] => return .sBcnt1I32 (← parseOperand d) (← parseOperand s)

  -- VALU
  | "v_mov_b32", [d, s] => return .vMovB32 (← parseOperand d) (← parseOperand s)
  | "v_add_nc_u32", [d, a, b] => return .vAddNcU32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_sub_nc_u32", [d, a, b] => return .vSubNcU32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_add_co_u32", [d, c, a, b] =>
    return .vAddCoU32 (← parseOperand d) (← parseOperand c) (← parseOperand a) (← parseOperand b)
  | "v_add_co_ci_u32", [d, co, a, b, ci] =>
    return .vAddCoCiU32 (← parseOperand d) (← parseOperand co) (← parseOperand a) (← parseOperand b) (← parseOperand ci)
  | "v_sub_co_u32", [d, c, a, b] =>
    return .vSubCoU32 (← parseOperand d) (← parseOperand c) (← parseOperand a) (← parseOperand b)
  | "v_mad_co_u64_u32", [d, c, a, b, k] =>
    return .vMadCoU64U32 (← parseOperand d) (← parseOperand c) (← parseOperand a) (← parseOperand b) (← parseOperand k)
  | "v_mul_lo_u32", [d, a, b] => return .vMulLoU32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_lshlrev_b32", [d, sh, s] => return .vLshlrevB32 (← parseOperand d) (← parseOperand sh) (← parseOperand s)
  | "v_lshlrev_b64", [d, sh, s] => return .vLshlrevB64 (← parseOperand d) (← parseOperand sh) (← parseOperand s)
  | "v_lshrrev_b32", [d, sh, s] => return .vLshrrevB32 (← parseOperand d) (← parseOperand sh) (← parseOperand s)
  | "v_ashrrev_i32", [d, sh, s] => return .vAshrrevI32 (← parseOperand d) (← parseOperand sh) (← parseOperand s)
  | "v_and_b32", [d, a, b] => return .vAndB32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_or_b32",  [d, a, b] => return .vOrB32  (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_xor_b32", [d, a, b] => return .vXorB32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_min_i32", [d, a, b] => return .vMinI32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_max_i32", [d, a, b] => return .vMaxI32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_min_u32", [d, a, b] => return .vMinU32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_max_u32", [d, a, b] => return .vMaxU32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_cndmask_b32", [d, f, t, m] =>
    return .vCndmaskB32 (← parseOperand d) (← parseOperand f) (← parseOperand t) (← parseOperand m)
  | "v_mbcnt_lo_u32_b32", [d, m, a] =>
    return .vMbcntLoU32 (← parseOperand d) (← parseOperand m) (← parseOperand a)

  -- Global VMEM
  | "global_load_b32", [d, a, sa] =>
    return .globalLoadB32 (← parseOperand d) (← parseOperand a) (← parseOperand sa)
      (parseOffsetMod mods) (parseScopeMod mods .cu)
  | "global_store_b32", [a, v, sa] =>
    return .globalStoreB32 (← parseOperand a) (← parseOperand v) (← parseOperand sa)
      (parseOffsetMod mods) (parseScopeMod mods .cu)
  | "global_atomic_add_u32", [va, d, sa] =>
    return .globalAtomicAddU32 none (← parseOperand va) (← parseOperand d) (← parseOperand sa)
      (parseOffsetMod mods) (parseScopeMod mods .dev) (parseThMod mods)
  | "global_atomic_add_u32", [dst, va, d, sa] =>
    return .globalAtomicAddU32 (some (← parseOperand dst)) (← parseOperand va) (← parseOperand d) (← parseOperand sa)
      (parseOffsetMod mods) (parseScopeMod mods .dev) (parseThMod mods)
  | "global_atomic_max_u32", [va, d, sa] =>
    return .globalAtomicMaxU32 none (← parseOperand va) (← parseOperand d) (← parseOperand sa)
      (parseOffsetMod mods) (parseScopeMod mods .dev) (parseThMod mods)
  | "global_atomic_min_u32", [va, d, sa] =>
    return .globalAtomicMinU32 none (← parseOperand va) (← parseOperand d) (← parseOperand sa)
      (parseOffsetMod mods) (parseScopeMod mods .dev) (parseThMod mods)
  | "global_atomic_cmpswap_b32", [dst, va, d, sa] =>
    return .globalAtomicCmpswap (some (← parseOperand dst)) (← parseOperand va) (← parseOperand d) (← parseOperand sa)
      (parseOffsetMod mods) (parseScopeMod mods .dev) (parseThMod mods)

  -- LDS
  | "ds_load_b32", [d, a] =>
    return .dsLoadB32 (← parseOperand d) (← parseOperand a) (parseOffsetMod mods)
  | "ds_load_2addr_b32", [d, a] =>
    return .dsLoad2AddrB32 (← parseOperand d) (← parseOperand a)
      (parseOffsetMod mods "offset0:") (parseOffsetMod mods "offset1:")
  | "ds_store_b32", [a, d] =>
    return .dsStoreB32 (← parseOperand a) (← parseOperand d) (parseOffsetMod mods)

  | _, _ => throw s!"unsupported RDNA 4 instruction: {line}"

/-- Parse a complete RDNA 4 (`gfx1201`) kernel block from `hipcc -S` output. -/
def parseKernel (text : String) : Except String Kernel := do
  let lines := text.splitOn "\n"
  let mut kname := ""
  let mut kmeta : KernelMeta := { name := "" }
  let mut insts : Array Inst := #[]
  let mut labels : List (String × Nat) := []
  let mut inMeta := false

  for rawLine in lines do
    let line := stripComment rawLine
    if line.isEmpty then
      continue
    else if line.startsWith ".amdhsa_kernel " then
      inMeta := true
      let nm := (line.drop 15).trim
      kmeta := { kmeta with name := nm }
      if kname.isEmpty then kname := nm
    else if line.startsWith ".end_amdhsa_kernel" then
      inMeta := false
    else if inMeta then
      if line.startsWith ".amdhsa_group_segment_fixed_size " then
        match (line.drop 33).trim.toNat? with
        | some v => kmeta := { kmeta with groupSegmentFixedSize := v }
        | none => pure ()
      else if line.startsWith ".amdhsa_kernarg_size " then
        match (line.drop 21).trim.toNat? with
        | some v => kmeta := { kmeta with kernargSize := v }
        | none => pure ()
      else if line.startsWith ".amdhsa_wavefront_size32 " then
        kmeta := { kmeta with wavefrontSize32 := ((line.drop 25).trim == "1") }
      else if line.startsWith ".amdhsa_next_free_vgpr " then
        match (line.drop 23).trim.toNat? with
        | some v => kmeta := { kmeta with nextFreeVgpr := v }
        | none => pure ()
      else if line.startsWith ".amdhsa_next_free_sgpr " then
        match (line.drop 23).trim.toNat? with
        | some v => kmeta := { kmeta with nextFreeSgpr := v }
        | none => pure ()
    else if line.startsWith ".section" || line.startsWith ".p2align" || line.startsWith ".text"
         || line.startsWith ".globl" || line.startsWith ".type" || line.startsWith ".size" then
      continue
    else if line.endsWith ":" then
      let lbl := (line.dropRight 1).trim
      if kname.isEmpty && !lbl.startsWith "." then
        kname := lbl
        kmeta := { kmeta with name := lbl }
      labels := (lbl, insts.size) :: labels
    else
      let inst ← parseInst line
      insts := insts.push inst

  return { name := kname, meta := kmeta, insts := insts, labels := labels.reverse }

end Clotho.Parser
