/-
  Clotho v1.0: Dual-Architecture RDNA 3.5 (`gfx1151`) & RDNA 4 (`gfx1201`) Assembly Parser

  Directly parses verbatim ROCm `hipcc -S -O2 --cuda-device-only` assembly for BOTH
  Strix Halo (`gfx1151`) and Radeon AI PRO R9700 (`gfx1201`), including:
  - VOPD dual-issue parallel instructions (`v_dual_* :: v_dual_*`)
  - RDNA 3.5 `s_waitcnt vmcnt(N) lgkmcnt(M)` & `s_barrier` & `buffer_gl0_inv`
  - RDNA 4 `s_wait_loadcnt` / `s_wait_storecnt` / `s_wait_dscnt` / `s_wait_kmcnt` & split barriers
  - FP32 VALU/SALU ops, negated operands (`-v12`), FP literals (`1.0`), `s_load_b256`
  - RDNA 3.5 & RDNA 4 WMMA Matrix Core ops (`v_wmma_f32_16x16x16_f16/bf16`)
  - Global load/store widths (`b32`, `b64`, `b128`, `u16`, `d16_b16`, `d16_hi_b16`)
-/

import Clotho.ISA

namespace Clotho.Parser

open Clotho.ISA

def stripComment (line : String) : String :=
  match line.splitOn ";" with
  | [] => ""
  | h :: _ => h.trim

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

/-- Parse an RDNA 3.5 / RDNA 4 operand, including negated registers (`-v12`) and FP literals (`1.0`). -/
partial def parseOperand (raw : String) : Except String Operand :=
  let s := raw.trim
  if s == "exec_lo" || s == "exec" then .ok (.special .execLo)
  else if s == "vcc_lo" || s == "vcc" then .ok (.special .vccLo)
  else if s == "scc" then .ok (.special .scc)
  else if s == "ttmp9" then .ok (.special .ttmp9)
  else if s == "null" then .ok (.special .null)
  else if s == "off" then .ok (.special .off)
  else if s.startsWith "-v" || s.startsWith "-s" then
    (parseOperand (s.drop 1)).map .neg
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
    | none =>
      if s.contains '.' then .ok (.fimm s)
      else .error s!"unknown operand: {s}"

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
    else if m == "glc" || m == "slc" then .dev -- gfx1151 coherent bypass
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
  | "eq_f32" => some .eqF32
  | "ne_f32" | "lg_f32" | "neq_f32" => some .neF32
  | "lt_f32" => some .ltF32
  | "le_f32" => some .leF32
  | "gt_f32" => some .gtF32
  | "ge_f32" => some .geF32
  | "class_f32" => some .classF32
  | _ => none

/-- Parse RDNA 3.5 (`gfx1151`) `s_waitcnt vmcnt(N) lgkmcnt(M) expcnt(K)` argument list. -/
def parseWaitcntArgs (rest : String) : Except String Inst := do
  let toks := (rest.splitOn " ").filter (fun s => !s.isEmpty)
  let mut vm? : Option Nat := none
  let mut lgkm? : Option Nat := none
  let mut exp? : Option Nat := none
  for tok in toks do
    if tok.startsWith "vmcnt(" && tok.endsWith ")" then
      let inner := (tok.drop 6).dropRight 1
      match inner.toNat? with
      | some n => vm? := some n
      | none => throw s!"bad vmcnt: {tok}"
    else if tok.startsWith "lgkmcnt(" && tok.endsWith ")" then
      let inner := (tok.drop 8).dropRight 1
      match inner.toNat? with
      | some n => lgkm? := some n
      | none => throw s!"bad lgkmcnt: {tok}"
    else if tok.startsWith "expcnt(" && tok.endsWith ")" then
      let inner := (tok.drop 7).dropRight 1
      match inner.toNat? with
      | some n => exp? := some n
      | none => throw s!"bad expcnt: {tok}"
    else
      throw s!"unknown s_waitcnt arg: {tok}"
  return .sWaitcnt vm? lgkm? exp?

/-- Parse a single (possibly VOPD dual-issue `::`) RDNA 3.5 / RDNA 4 instruction. -/
partial def parseInst (line : String) : Except String Inst := do
  let trimmed := line.trim
  -- Check for VOPD dual-issue separator `::`
  match trimmed.splitOn "::" with
  | [lhs, rhs] =>
    let il ← parseInst lhs.trim
    let ir ← parseInst rhs.trim
    return .vDual il ir
  | _ => pure ()

  let splitIdx := trimmed.posOf ' '
  let tabIdx := trimmed.posOf '\t'
  let sepPos := if splitIdx.byteIdx < tabIdx.byteIdx then splitIdx else tabIdx
  let rawMnem := (trimmed.extract 0 sepPos).trim
  let rest := (trimmed.extract sepPos trimmed.endPos).trim
  let mnem := stripEncSuffix rawMnem
  let (args, mods) := splitOperandsAndMods rest

  -- Zero-operand & control flow
  if mnem == "s_endpgm" then return .sEndpgm
  if mnem == "s_barrier" then return .sBarrier
  if mnem == "buffer_gl0_inv" then return .bufferGl0Inv
  if mnem == "buffer_gl1_inv" then return .bufferGl1Inv
  if mnem == "s_cbranch_execz" then return .sCbranchExecz rest
  if mnem == "s_cbranch_execnz" then return .sCbranchExecnz rest
  if mnem == "s_cbranch_scc0" then return .sCbranchScc0 rest
  if mnem == "s_cbranch_scc1" then return .sCbranchScc1 rest
  if mnem == "s_branch" then return .sBranch rest
  if mnem == "s_delay_alu" then return .sDelayAlu rest

  -- RDNA 3.5 unified waitcnt
  if mnem == "s_waitcnt" then return ← parseWaitcntArgs rest
  if mnem == "s_waitcnt_vscnt" then
    match args with
    | [_, cntStr] =>
      match parseIntLit cntStr with
      | some n => return .sWaitcntVscnt n.toNat
      | none => throw s!"bad s_waitcnt_vscnt: {rest}"
    | _ => throw s!"bad s_waitcnt_vscnt: {line}"

  -- RDNA 4 split wait counters & clauses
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

  -- RDNA 4 split barriers & cache ops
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

  -- Scalar memory loads (`s_load_b32/b64/b128/b256`)
  if mnem == "s_load_b32" || mnem == "s_load_b64" || mnem == "s_load_b128" || mnem == "s_load_b256" then
    match args with
    | [d, b, off] =>
      let dst ← parseOperand d
      let base ← parseOperand b
      let offInt ← match parseIntLit off with | some v => .ok v | none => .error s!"bad offset: {off}"
      if mnem == "s_load_b32" then return .sLoadB32 dst base offInt
      else if mnem == "s_load_b64" then return .sLoadB64 dst base offInt
      else if mnem == "s_load_b128" then return .sLoadB128 dst base offInt
      else return .sLoadB256 dst base offInt
    | _ => throw s!"bad s_load args: {line}"

  -- Normalize VOPD `v_dual_*` sub-instruction names
  let normMnem :=
    if mnem.startsWith "v_dual_" then "v_" ++ mnem.drop 7 else mnem

  -- SALU & VALU & FP32 & WMMA & Global & LDS
  match normMnem, args with
  -- SALU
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
  | "s_add_f32", [d, a, b] => return .sAddF32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "s_sub_f32", [d, a, b] => return .sSubF32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "s_mul_f32", [d, a, b] => return .sMulF32 (← parseOperand d) (← parseOperand a) (← parseOperand b)

  -- Integer VALU
  | "v_mov_b32", [d, s] => return .vMovB32 (← parseOperand d) (← parseOperand s)
  | "v_add_nc_u32", [d, a, b] => return .vAddNcU32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_sub_nc_u32", [d, a, b] => return .vSubNcU32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_add_co_u32", [d, c, a, b] =>
    return .vAddCoU32 (← parseOperand d) (← parseOperand c) (← parseOperand a) (← parseOperand b)
  | "v_add_co_ci_u32", [d, co, a, b, ci] =>
    return .vAddCoCiU32 (← parseOperand d) (← parseOperand co) (← parseOperand a) (← parseOperand b) (← parseOperand ci)
  | "v_sub_co_u32", [d, c, a, b] =>
    return .vSubCoU32 (← parseOperand d) (← parseOperand c) (← parseOperand a) (← parseOperand b)
  | "v_mad_co_u64_u32", [d, c, a, b, k]
  | "v_mad_u64_u32",    [d, c, a, b, k] =>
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
  | "v_cndmask_b32", [d, f, t] => -- VOPD `v_dual_cndmask_b32` implicitly uses `vcc_lo`!
    return .vCndmaskB32 (← parseOperand d) (← parseOperand f) (← parseOperand t) (.special .vccLo)
  | "v_mbcnt_lo_u32_b32", [d, m, a] =>
    return .vMbcntLoU32 (← parseOperand d) (← parseOperand m) (← parseOperand a)

  -- FP32 VALU
  | "v_add_f32", [d, a, b] => return .vAddF32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_sub_f32", [d, a, b] => return .vSubF32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_mul_f32", [d, a, b] => return .vMulF32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_fma_f32", [d, a, b, c] =>
    return .vFmaF32 (← parseOperand d) (← parseOperand a) (← parseOperand b) (← parseOperand c)
  | "v_fmac_f32", [d, a, b] =>
    return .vFmacF32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_max_f32", [d, a, b] => return .vMaxF32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_min_f32", [d, a, b] => return .vMinF32 (← parseOperand d) (← parseOperand a) (← parseOperand b)
  | "v_sqrt_f32", [d, s] => return .vSqrtF32 (← parseOperand d) (← parseOperand s)
  | "v_rcp_f32",  [d, s] => return .vRcpF32  (← parseOperand d) (← parseOperand s)
  | "v_exp_f32",  [d, s] => return .vExpF32  (← parseOperand d) (← parseOperand s)
  | "v_div_scale_f32", [d, vo, a, b, c] =>
    return .vDivScaleF32 (← parseOperand d) (← parseOperand vo) (← parseOperand a) (← parseOperand b) (← parseOperand c)
  | "v_div_fmas_f32", [d, a, b, c] =>
    return .vDivFmasF32 (← parseOperand d) (← parseOperand a) (← parseOperand b) (← parseOperand c)
  | "v_div_fixup_f32", [d, a, b, c] =>
    return .vDivFixupF32 (← parseOperand d) (← parseOperand a) (← parseOperand b) (← parseOperand c)

  -- RDNA 3.5 / RDNA 4 WMMA Matrix Core Instructions
  | "v_wmma_f32_16x16x16_f16", [d, a, b, c] =>
    return .vWmmaF32F16 (← parseOperand d) (← parseOperand a) (← parseOperand b) (← parseOperand c)
  | "v_wmma_f32_16x16x16_bf16", [d, a, b, c] =>
    return .vWmmaF32BF16 (← parseOperand d) (← parseOperand a) (← parseOperand b) (← parseOperand c)

  -- Global VMEM (all widths: b32, b64, b128, u16, d16_b16, d16_hi_b16)
  | "global_load_b32", [d, a, sa] =>
    return .globalLoad .b32 (← parseOperand d) (← parseOperand a) (← parseOperand sa)
      (parseOffsetMod mods) (parseScopeMod mods .cu)
  | "global_load_b64", [d, a, sa] =>
    return .globalLoad .b64 (← parseOperand d) (← parseOperand a) (← parseOperand sa)
      (parseOffsetMod mods) (parseScopeMod mods .cu)
  | "global_load_b128", [d, a, sa] =>
    return .globalLoad .b128 (← parseOperand d) (← parseOperand a) (← parseOperand sa)
      (parseOffsetMod mods) (parseScopeMod mods .cu)
  | "global_load_u16", [d, a, sa] =>
    return .globalLoad .u16 (← parseOperand d) (← parseOperand a) (← parseOperand sa)
      (parseOffsetMod mods) (parseScopeMod mods .cu)
  | "global_load_d16_b16", [d, a, sa] =>
    return .globalLoad .d16Lo (← parseOperand d) (← parseOperand a) (← parseOperand sa)
      (parseOffsetMod mods) (parseScopeMod mods .cu)
  | "global_load_d16_hi_b16", [d, a, sa] =>
    return .globalLoad .d16Hi (← parseOperand d) (← parseOperand a) (← parseOperand sa)
      (parseOffsetMod mods) (parseScopeMod mods .cu)

  | "global_store_b32", [a, v, sa] =>
    return .globalStore .b32 (← parseOperand a) (← parseOperand v) (← parseOperand sa)
      (parseOffsetMod mods) (parseScopeMod mods .cu)
  | "global_store_b64", [a, v, sa] =>
    return .globalStore .b64 (← parseOperand a) (← parseOperand v) (← parseOperand sa)
      (parseOffsetMod mods) (parseScopeMod mods .cu)
  | "global_store_b128", [a, v, sa] =>
    return .globalStore .b128 (← parseOperand a) (← parseOperand v) (← parseOperand sa)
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

  | _, _ => throw s!"unsupported RDNA 3.5/4 instruction: {line}"

/-- Auto-detect whether a parsed kernel targets RDNA 3.5 (`gfx1151`) or RDNA 4 (`gfx1201`). -/
def detectArch (insts : Array Inst) : Arch :=
  let hasGfx11 := insts.any fun i =>
    match i with
    | .sWaitcnt _ _ _ | .sWaitcntVscnt _ | .sBarrier | .bufferGl0Inv | .bufferGl1Inv => true
    | _ => false
  let hasGfx12 := insts.any fun i =>
    match i with
    | .sWait _ _ | .sBarrierSignal _ | .sBarrierWait _ | .globalInv _ | .globalWb _ => true
    | _ => false
  if hasGfx11 && !hasGfx12 then .gfx1151 else .gfx1201

/-- Parse a complete RDNA 3.5 (`gfx1151`) or RDNA 4 (`gfx1201`) kernel block from `hipcc -S` output. -/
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

  let detected := detectArch insts
  kmeta := { kmeta with arch := detected }
  return { name := kname, meta := kmeta, insts := insts, labels := labels.reverse }

end Clotho.Parser
