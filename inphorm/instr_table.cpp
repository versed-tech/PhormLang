#include <inphorm/instr_table.h>

#include <inphorm/ir_ops.h>   // MAX_OPS
#include <inphorm/x64_regs.h>

#include <cstring>
#include <stdexcept>
#include <string>

// ============================================================================
// Instruction Table — one row per Op
// ============================================================================
//
// Each row's `op` field is asserted at run-time to match its index. Rows
// authored in the same order as the `Op` enum in `ir_ops.h`; the
// `static_assert` on `kInstrTableSize == NUM_OPS` (in the test fixture)
// catches a missing row.
//
// The table's structural invariants (row count, row->index agreement,
// mnemonic uniqueness, `is_pure => !has_side_effects`) are tested in
// `conphorm/test_instr_table.cpp`.

// Constraint helpers: precomputed platform-aware bitmasks
// referenced from constrained rows below. constexpr-evaluated at table
// init so the per-row source stays short.
namespace {

constexpr PhysRegSet kRaxMask    = {physGpr(x64::RAX)};
constexpr PhysRegSet kRdxMask    = {physGpr(x64::RDX)};
constexpr PhysRegSet kRaxRdxMask = {physGpr(x64::RAX), physGpr(x64::RDX)};
constexpr PhysRegSet kRcxMask    = {physGpr(x64::RCX)};
// The string instructions' fixed registers: `rep movs` advances RSI and RDI and counts RCX
// down; `rep stos` advances RDI, counts RCX down and reads the value in RAX.
constexpr PhysRegSet kRepMovsMask = {physGpr(x64::RCX), physGpr(x64::RSI), physGpr(x64::RDI)};
constexpr PhysRegSet kRepStosDefs = {physGpr(x64::RCX), physGpr(x64::RDI)};
constexpr PhysRegSet kRepStosUses = {physGpr(x64::RAX), physGpr(x64::RCX), physGpr(x64::RDI)};
// What `ret` implicitly READS -- i.e. which registers still have to hold a
// value when control leaves. RAX everywhere, and RDX as well on SysV, because
// SysV returns a 9..16-byte INTEGER,INTEGER aggregate in the PAIR RAX:RDX.
// Win64 returns any aggregate over 8 bytes through a hidden pointer, so RDX is
// never a return register there.
//
// Without RDX here nothing declares the high eightbyte live at the return, and
// the store into it is deletable: peephole's dead-MOV sweep would remove the
// `mov rdx, <hi>` that IRGen emits for the pair, so the aggregate returns
// whatever RDX happens to hold. Declared here rather than in one pass because
// the fact is ABI truth that every pass consulting implicitUses needs, not a
// peephole special case.
//
// Conservative for a scalar or void return, which merely keeps one dead move
// alive -- the same trade the XMM arm's readsXmmRetReg already documents.
#ifdef _WIN32
constexpr PhysRegSet kRetImplicitUses = {physGpr(x64::RAX)};
#else
constexpr PhysRegSet kRetImplicitUses = {physGpr(x64::RAX), physGpr(x64::RDX)};
#endif
// LEAVE_FRAME is runtime-registered ; its implicit-RAX+RBP read is set
// directly in op_registry's leaveFrameDesc().

} // namespace

// Macros stringify the enum name directly via `#OP`, so every
// mnemonic uniformly matches its Op (e.g. `X86_JE` -> "X86_JE", not
// "JE").
//
// ROW:         defaults all constraint columns to zero / -1, fasm to
//              nullptr/UNSUPPORTED (prephorm skips).
// ROW_FASM:    like ROW plus FASM mnemonic + FasmKind for prephorm.
//              FASM_K is bare (e.g. RR_SINGLE) -- macro prepends
//              `InstrDesc::FasmKind::`.
// ROW_SHIFT_RR: shift-by-register; rs2 hints to RCX. (Runtime RCX
//              clobber when rs1 != RCX is added in the wrapper.)
// ROW_DIV / ROW_MOD: IDIV/UDIV / IMOD/UMOD; rd hints differ.
// ROW_RET:     X86_RET, implicit RAX read.
//
// All non-ROW_FASM variants default fasm_mnemonic/fasm_kind to
// nullptr/UNSUPPORTED -- upgrade a row to ROW_FASM when its
// prephorm inference path lands.
//
// Every row is a DESIGNATED initializer naming only the columns it changes (in
// InstrDesc's declaration order, as C++20 requires); the rest keep InstrDesc's
// defaults. ROW_HEAD is the four columns every row gives.
#define ROW_HEAD(OP, SFX, PURE) \
    .op = Op::OP, .mnemonic = #OP, .has_side_effects = (SFX), .is_pure = (PURE)
#define ROW(OP, SFX, PURE) \
    { ROW_HEAD(OP, SFX, PURE) }
#define ROW_FASM(OP, SFX, PURE, FASM_MN, FASM_K) \
    { ROW_HEAD(OP, SFX, PURE), \
      .fasm_mnemonic = FASM_MN, .fasm_kind = InstrDesc::FasmKind::FASM_K }
// ROW_FASM_BASE_RD : a memory-only op (`push qword [rd]`, `stmxcsr [rd]`) whose rd is the
// address's base, only read.
#define ROW_FASM_BASE_RD(OP, SFX, PURE, FASM_MN, FASM_K) \
    { ROW_HEAD(OP, SFX, PURE), \
      .fasm_mnemonic = FASM_MN, .fasm_kind = InstrDesc::FasmKind::FASM_K, .is_rd_use = true }
#define ROW_SHIFT_RR(OP) \
    { ROW_HEAD(OP, false, true), .rs2_hint_physreg = x64::RCX }
#define ROW_SHIFT_RR_FASM(OP, FASM_MN) \
    { ROW_HEAD(OP, false, true), .rs2_hint_physreg = x64::RCX, \
      .fasm_mnemonic = FASM_MN, .fasm_kind = InstrDesc::FasmKind::SHIFT_BY_SIZE }
#define ROW_DIV(OP) \
    { ROW_HEAD(OP, false, true), .rd_hint_physreg = x64::RAX, .rs1_hint_physreg = x64::RAX, \
      .rs2_forbidden = kRaxRdxMask, .clobbers = kRaxRdxMask }
#define ROW_MOD(OP) \
    { ROW_HEAD(OP, false, true), .rd_hint_physreg = x64::RDX, .rs1_hint_physreg = x64::RAX, \
      .rs2_forbidden = kRaxRdxMask, .clobbers = kRaxRdxMask }
#define ROW_RET \
    { ROW_HEAD(X86_RET, true, false), .implicit_uses = kRetImplicitUses, \
      .fasm_mnemonic = "ret", .fasm_kind = InstrDesc::FasmKind::RET_TRIVIAL, \
      .is_no_def = true }
// ---- Class-aware implicit-operand variants ------------------------------
//
// Naming convention -- the suffix encodes which column(s) this row
// sets to non-default. _FW writes RFLAGS ; _FU reads RFLAGS ; _X1
// flags rs1 as an XMM use ; _X3 flags rs1+rs2 as XMM uses. Compose
// (e.g. _X3_FW for UCOMISD : reads two XMMs, writes flags). The
// _FASM tail attaches a prephorm row like the existing ROW_FASM
// pattern.
//
// ROW_ASM is the prephorm pair (FASM mnemonic, bare FasmKind).
#define ROW_ASM(FASM_MN, FASM_K) \
    .fasm_mnemonic = FASM_MN, .fasm_kind = InstrDesc::FasmKind::FASM_K
// ROW_ASM for an op whose EVEX form has its own name (InstrDesc::evex_mnemonic, D7).
#define ROW_ASM_EVEX(FASM_MN, EVEX_MN, FASM_K) \
    ROW_ASM(FASM_MN, FASM_K), .evex_mnemonic = EVEX_MN
// ROW_FW : GPR arith op that writes RFLAGS. Default self_emit_kind
// stays DISPATCH (table-driven via encode_row).
#define ROW_FW(OP, SFX, PURE) \
    { ROW_HEAD(OP, SFX, PURE), .opcode_flag_defs = rflag::ALL }
// ROW_FW_FASM : GPR op that clobbers ALL of RFLAGS (add/sub/and/or/xor/
// cmp/test/neg/imul/shl/shr/sar). Ops that PRESERVE some flag (inc/dec keep
// CF ; rol/ror touch only CF+OF) use ROW_FW_MASK_FASM with an explicit mask.
#define ROW_FW_FASM(OP, SFX, PURE, FASM_MN, FASM_K) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .opcode_flag_defs = rflag::ALL }
// ROW_FW_FASM_IMPLICIT : a one-operand `div r` / `mul r`: the GPRs it writes (CLOB) and reads
// (USES) are implicit (RDX:RAX), and its operand slot `r` is only read (is_rd_use).
#define ROW_FW_FASM_IMPLICIT(OP, SFX, PURE, FASM_MN, FASM_K, CLOB, USES) \
    { ROW_HEAD(OP, SFX, PURE), .clobbers = CLOB, .implicit_uses = USES, \
      ROW_ASM(FASM_MN, FASM_K), .opcode_flag_defs = rflag::ALL, .is_rd_use = true }
// ROW_FW_MASK_FASM : GPR flag writer with an EXPLICIT def mask (no rd def
// change). For ops that preserve part of RFLAGS : inc/dec (ZF|SF|OF|PF,
// CF preserved), rol/ror imm (CF|OF, ZF/SF/PF preserved).
#define ROW_FW_MASK_FASM(OP, SFX, PURE, FASM_MN, FASM_K, FD) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .opcode_flag_defs = (FD) }
// ROW_FWU_MASK_FASM : op that both WRITES and READS flags (ADC : writes
// all, reads CF). Explicit def + use masks.
#define ROW_FWU_MASK_FASM(OP, SFX, PURE, FASM_MN, FASM_K, FD, FU) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), \
      .opcode_flag_defs = (FD), .opcode_flag_uses = (FU) }
// ROW_FASM_FW : ROW_FASM plus an explicit flag def mask, for flag-writing
// ops that otherwise ride the bare ROW_FASM (BMI : blsr/tzcnt/lzcnt/popcnt).
#define ROW_FASM_FW(OP, SFX, PURE, FASM_MN, FASM_K, FD) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .opcode_flag_defs = (FD) }
// ROW_FU_FASM : SETcc family. Reads the condition flags named by FU
// (per-condition mask), produces rd via SETCC_ZEXT
// (`setcc r8 ; movzx r64, r8`).
#define ROW_FU_FASM(OP, SFX, PURE, FASM_MN, FASM_K, FU) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .opcode_flag_uses = (FU), \
      .self_emit_kind = SelfEmitKind::SETCC_ZEXT }
// ROW_FU_RR_FASM : CMOVcc family. Like ROW_FASM (rd = conditional copy of
// rs1) but READS the condition flags named by FU. CMOVcc writes no flags.
#define ROW_FU_RR_FASM(OP, SFX, PURE, FASM_MN, FASM_K, FU) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .opcode_flag_uses = (FU) }
#define ROW_X1_FASM_A(OP, SFX, PURE, ASM) \
    { ROW_HEAD(OP, SFX, PURE), ASM, .xmm_use_slots = 0b01 }
#define ROW_X1_FASM(OP, SFX, PURE, FASM_MN, FASM_K) \
    ROW_X1_FASM_A(OP, SFX, PURE, ROW_ASM(FASM_MN, FASM_K))
#define ROW_X1_FASM_EVEX(OP, SFX, PURE, FASM_MN, EVEX_MN, FASM_K) \
    ROW_X1_FASM_A(OP, SFX, PURE, ROW_ASM_EVEX(FASM_MN, EVEX_MN, FASM_K))
// USES: xmm_use_slots, bit 0 rs1, bit 1 rs2, bit 2 rs3.
// The _A forms take the mnemonic clause (ROW_ASM / ROW_ASM_EVEX) whole, so a row whose EVEX
// form has its own name is the same macro with ROW_ASM_EVEX.
#define ROW_XU_FASM_A(OP, SFX, PURE, ASM, USES) \
    { ROW_HEAD(OP, SFX, PURE), ASM, .xmm_use_slots = (USES) }
#define ROW_XU_FASM(OP, SFX, PURE, FASM_MN, FASM_K, USES) \
    ROW_XU_FASM_A(OP, SFX, PURE, ROW_ASM(FASM_MN, FASM_K), USES)
#define ROW_X3_FASM(OP, SFX, PURE, FASM_MN, FASM_K) ROW_XU_FASM(OP, SFX, PURE, FASM_MN, FASM_K, 0b11)
#define ROW_X3_FASM_EVEX(OP, SFX, PURE, FASM_MN, EVEX_MN, FASM_K) \
    ROW_XU_FASM_A(OP, SFX, PURE, ROW_ASM_EVEX(FASM_MN, EVEX_MN, FASM_K), 0b11)
// A pure XMM pseudo reading the XMM source slots in USES (bit 0 rs1, bit 1 rs2,
// bit 2 rs3): the fused multiply-add pseudos, lowered before encoding, so no FASM
// mnemonic.
#define ROW_X_PSEUDO(OP, USES) \
    { ROW_HEAD(OP, false, true), .xmm_use_slots = (USES) }
#define ROW_X3_FW_FASM(OP, SFX, PURE, FASM_MN, FASM_K) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), \
      .xmm_use_slots = 0b11, .opcode_flag_defs = rflag::ALL }
// Shifts write flags AND hint rs2 to RCX. The shift-by-register encoding
// is `mov cl, <count>; <op> rd, cl` (rs2's low byte materialized into CL
// when rs2 isn't already RCX). Both `rd` (value/dest, 2-addr) and `rs1`
// (value source) are forbidden from RCX :
//
//   - rd forbid : if rd ends up in RCX, the count-mov clobbers it before
//     the shift reads.
//   - rs1 forbid : if rs1 == RCX but rd != RCX, regalloc may produce the
//     `SHL_RR rd, RCX, rd` swap shape (rs1 in RCX, rs2 coalesced with rd).
//     The swap branch needs a scratch register to triple-mov the count
//     out of rd, value out of RCX, count back into RCX -- and the scratch
//     picker is liveness-blind, so it can stomp a live vreg.
//
// With both forbidden, every reachable case of normalize_var_shift falls
// through to a no-scratch branch. The scratch paths become unreachable
// from regalloc -- kept as a guarded tripwire so any path that builds a
// shift with rd=RCX or rs1=RCX (a hand-built stub, an AOT thunk) fails
// loudly rather than miscompiling.
//
// The cost is narrow: two freshly-(use-or-)defined vregs each lose one
// colour.
#define ROW_SHIFT_RR_FW_FASM(OP, FASM_MN) \
    { ROW_HEAD(OP, false, true), .rs2_hint_physreg = x64::RCX, \
      .rd_forbidden = kRcxMask, .rs1_forbidden = kRcxMask, \
      ROW_ASM(FASM_MN, SHIFT_BY_SIZE), .opcode_flag_defs = rflag::ALL, \
      .clobbers_by_operand = true }
// Shift-by-CL with an EXPLICIT flag def mask -- rol/ror touch only CF+OF
// (ZF/SF/PF preserved), unlike shl/shr/sar which clobber all.
#define ROW_SHIFT_RR_FW_MASK_FASM(OP, FASM_MN, FD) \
    { ROW_HEAD(OP, false, true), .rs2_hint_physreg = x64::RCX, \
      .rd_forbidden = kRcxMask, .rs1_forbidden = kRcxMask, \
      ROW_ASM(FASM_MN, SHIFT_BY_SIZE), .opcode_flag_defs = (FD), \
      .clobbers_by_operand = true }
// DIV / MOD : SelfEmitKind::DIVMOD handles the RAX/RDX shuffle. RD_HINT is the
// result's register (RAX for the quotient, RDX for the remainder / high half).
#define ROW_DIVMOD_FW(OP, RD_HINT) \
    { ROW_HEAD(OP, false, true), .rd_hint_physreg = RD_HINT, .rs1_hint_physreg = x64::RAX, \
      .rs2_forbidden = kRaxRdxMask, .clobbers = kRaxRdxMask, .opcode_flag_defs = rflag::ALL, \
      .self_emit_kind = SelfEmitKind::DIVMOD, .may_trap = true }
#define ROW_DIV_FW(OP) ROW_DIVMOD_FW(OP, x64::RAX)
#define ROW_MOD_FW(OP) ROW_DIVMOD_FW(OP, x64::RDX)
// High multiply (SMULH_RR / UMULH_RR), DIVMOD's other shape: rs1 in RAX, the product's
// high half out of RDX. rs2 must not be RAX (the move-in overwrites it); RDX is fine,
// the multiply reads rs2 before writing RDX.
#define ROW_MULH_FW(OP) ROW_DIVMOD_FW(OP, x64::RDX)

// ---- Operand-role classification variants -----------------------------
//
// Add is_rd_use / is_no_def / mem_base_pos to rows that need them.
// Convention : suffix `_NODEF` = is_no_def true ; `_RDUSE` = is_rd_use
// true ; `_LD` = mem_base_pos Rs1 (load) ; `_ST` = mem_base_pos Rd
// (store) ; `_RM` = mem_base_pos Rs2 (load-fused arith). Compose with
// the F-suffix dimensions.

#define ROW_NODEF(OP, SFX, PURE) \
    { ROW_HEAD(OP, SFX, PURE), .is_no_def = true }
#define ROW_NODEF_FASM(OP, SFX, PURE, FASM_MN, FASM_K) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .is_no_def = true }
#define ROW_FW_NODEF_FASM(OP, SFX, PURE, FASM_MN, FASM_K) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .opcode_flag_defs = rflag::ALL, \
      .is_no_def = true }
// ROW_FU_NODEF_FASM : Jcc family (only consumer). Reads the condition
// flags named by FU (per-condition mask), no rd def, dispatch via
// SelfEmitKind::JCC (opcode + rel32 use).
#define ROW_FU_NODEF_FASM(OP, SFX, PURE, FASM_MN, FASM_K, FU) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .opcode_flag_uses = (FU), \
      .is_no_def = true, .self_emit_kind = SelfEmitKind::JCC }
#define ROW_X3_FW_NODEF_FASM(OP, SFX, PURE, FASM_MN, FASM_K) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .xmm_use_slots = 0b11, \
      .opcode_flag_defs = rflag::ALL, .is_no_def = true }

// Memory base = Rs1 (loads + LEA), no XMM operand-slot use.
#define ROW_FASM_LD_A(OP, SFX, PURE, ASM) \
    { ROW_HEAD(OP, SFX, PURE), ASM, .mem_base_pos = MemBasePos::Rs1 }
#define ROW_FASM_LD(OP, SFX, PURE, FASM_MN, FASM_K) \
    ROW_FASM_LD_A(OP, SFX, PURE, ROW_ASM(FASM_MN, FASM_K))
#define ROW_FASM_LD_EVEX(OP, SFX, PURE, FASM_MN, EVEX_MN, FASM_K) \
    ROW_FASM_LD_A(OP, SFX, PURE, ROW_ASM_EVEX(FASM_MN, EVEX_MN, FASM_K))

// Memory base = Rd (stores), is_rd_use=true. Two flavours -- pure GPR
// and "rs1 is XMM" (the SSE/AVX store-MR family).
#define ROW_FASM_ST(OP, SFX, PURE, FASM_MN, FASM_K) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .is_rd_use = true, \
      .mem_base_pos = MemBasePos::Rd }
#define ROW_X1_FASM_ST_A(OP, SFX, PURE, ASM) \
    { ROW_HEAD(OP, SFX, PURE), ASM, .xmm_use_slots = 0b01, \
      .is_rd_use = true, .mem_base_pos = MemBasePos::Rd }
#define ROW_X1_FASM_ST(OP, SFX, PURE, FASM_MN, FASM_K) \
    ROW_X1_FASM_ST_A(OP, SFX, PURE, ROW_ASM(FASM_MN, FASM_K))
#define ROW_X1_FASM_ST_EVEX(OP, SFX, PURE, FASM_MN, EVEX_MN, FASM_K) \
    ROW_X1_FASM_ST_A(OP, SFX, PURE, ROW_ASM_EVEX(FASM_MN, EVEX_MN, FASM_K))
// Store-shaped FLAG WRITER : mem base in rd (is_rd_use), reg source in rs1,
// writes RFLAGS. The memory-destination ALU family (ADD_MR / AND_MR / ...) and
// the atomic RMWs (XADD_MR / CMPXCHG_MR). is_no_def stays FALSE even though the
// architectural destination is memory, because xadd/cmpxchg also write rs1 --
// and for the plain ALU rows rd is the base (is_rd_use), so nothing is
// mis-declared as a def either way.
// A masked store: the store layout (base rd, value rs1) with the mask in rs3, both XMM.
#define ROW_X_MASK_ST(OP, FASM_MN) \
    { ROW_HEAD(OP, true, false), ROW_ASM(FASM_MN, AVX_MASK_MEM_STORE), .xmm_use_slots = 0b101, \
      .is_rd_use = true, .mem_base_pos = MemBasePos::Rd }
#define ROW_FASM_ST_FW(OP, SFX, PURE, FASM_MN, FASM_K, FD) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .opcode_flag_defs = (FD), \
      .is_rd_use = true, .mem_base_pos = MemBasePos::Rd }

// Zero-operand fixed-byte instruction (MFENCE / LFENCE / SFENCE). No register
// slots, no memory operand, no flags. has_side_effects=true and pure=false:
// a fence's entire purpose is an effect the register model cannot see, so
// every "is anything reading this?" question must answer yes or DCE deletes it.
//
// Reuses RET_TRIVIAL, which is a general 1..3-fixed-byte no-operand kind
// despite its name (infer_trivial already probes the mnemonic and handles
// FWAIT / VZEROUPPER). is_no_def=true : there is no register destination.
#define ROW_FENCE(OP, FASM_MN) \
    { ROW_HEAD(OP, true, false), ROW_ASM(FASM_MN, RET_TRIVIAL), .is_no_def = true }

// A prefetch : a load's address in rs1 and rs2, loading into nothing. The side effect
// keeps it from DCE, as it does a fence.
#define ROW_PREFETCH(OP, FASM_MN) \
    { ROW_HEAD(OP, true, false), ROW_ASM(FASM_MN, MEM_ONLY_FIXED_DIGIT), .is_no_def = true, \
      .mem_base_pos = MemBasePos::Rs1 }

// A fixed instruction spelled out in full (`cqo`, `movzx eax, ah`): no operand slots, the
// text IS the instruction, FASM assembles it and RET_TRIVIAL keeps its 1..3 bytes. For
// emit-time-only rows the register model cannot name (AH), like REP_MOVSB's. CLOB / USES
// are the GPRs the fixed text writes and reads (`cdq`: RDX from RAX): #asm surfaces some of
// these rows and derives its clobbers from them.
#define ROW_TRIVIAL_TEXT(OP, FASM_TEXT, CLOB, USES) \
    { ROW_HEAD(OP, false, false), .clobbers = CLOB, .implicit_uses = USES, \
      ROW_ASM(FASM_TEXT, RET_TRIVIAL) }

// Store-ORDER NO_DEF flag writer : mem base in rd (is_rd_use), no register
// def (is_no_def), reads memory + writes flags. Same slot layout as
// ROW_FASM_ST (base=rd, reg=rs1) but is_no_def -- NOTHING is written here,
// neither a register nor the memory the address points at.
//
// Used by BT_MR (`bt [mem], reg` : store-shaped bit test, writes CF (the
// tested bit), leaves ZF UNAFFECTED and SF/OF/PF undefined) and by CMP_MR
// (`cmp [mem], reg` : writes ALL flags). The two differ in nothing but the
// flag set, so that is the parameter.
#define ROW_FW_NODEF_FASM_ST(OP, SFX, PURE, FASM_MN, FASM_K, FD) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .opcode_flag_defs = (FD), \
      .is_rd_use = true, .is_no_def = true, .mem_base_pos = MemBasePos::Rd }

// Memory base = Rs2 (ARITH_RM load-fused). Pure GPR (writes flags) and
// SSE (rs1 = XMM) variants.
#define ROW_FW_FASM_RM(OP, SFX, PURE, FASM_MN, FASM_K) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .opcode_flag_defs = rflag::ALL, \
      .mem_base_pos = MemBasePos::Rs2 }
// CMP_RM / TEST_RM : NO_DEF (flag-only writers) load-fused. Mem base in
// rs2 like ARITH_RM, but is_no_def=true and no rd accumulator.
#define ROW_FW_NODEF_FASM_RM(OP, SFX, PURE, FASM_MN, FASM_K) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .opcode_flag_defs = rflag::ALL, \
      .is_no_def = true, .mem_base_pos = MemBasePos::Rs2 }
// ROW_X1_FASM_RM : SSE load-fused arith (ADDSD/SUBSD/MULSD/DIVSD_RM) on the FP
// constant pool. Self-emit handler SSE_RM_FP_CONST: this row with a RIP operand.
#define ROW_X1_FASM_RM(OP, SFX, PURE, FASM_MN, FASM_K) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .xmm_use_slots = 0b01, \
      .mem_base_pos = MemBasePos::Rs2, .self_emit_kind = SelfEmitKind::SSE_RM_FP_CONST }

// ROW_X_FASM_RM_MEM : an XMM op with a GENERAL memory operand: rs1 = XMM use
// (0b01), base = Rs2 -- rs2/rs3 are GPR base/index, not XMM. MemBasePos::Rs2
// (like all other _RM_MEM ops) tells the encoder to canonicalise rs2/rs3 into
// the rs1/rs2 slots before byte emission. SEK is the self-emit handler.
#define ROW_X_FASM_RM_MEM_A(OP, SFX, PURE, ASM, SEK) \
    { ROW_HEAD(OP, SFX, PURE), ASM, .xmm_use_slots = 0b01, \
      .mem_base_pos = MemBasePos::Rs2, .self_emit_kind = SelfEmitKind::SEK }
#define ROW_X_FASM_RM_MEM(OP, SFX, PURE, FASM_MN, FASM_K, SEK) \
    ROW_X_FASM_RM_MEM_A(OP, SFX, PURE, ROW_ASM(FASM_MN, FASM_K), SEK)

// ROW_X1_FASM_RM_MEM : SSE load-fused arith (ADDSD_RM_MEM..). Same shape as
// ROW_X1_FASM_RM but the self-emit handler is SSE_RM_MEM (general SIB), not
// the rip-relative const-pool form.
#define ROW_X1_FASM_RM_MEM(OP, SFX, PURE, FASM_MN, FASM_K) \
    ROW_X_FASM_RM_MEM(OP, SFX, PURE, FASM_MN, FASM_K, SSE_RM_MEM)

// ROW_X3_FASM_RM_MEM : VEX-encoded 3-operand scalar with a memory operand as
// src2 (VFMADD213/231 SS/SD memory form), rs1 via vvvv.
// DISPATCH routes through encode_row, which handles the VEX prefix + memory
// ModR/M + SIB + disp32 uniformly per the row's data.
#define ROW_X3_FASM_RM_MEM(OP, SFX, PURE, FASM_MN, FASM_K) \
    ROW_X_FASM_RM_MEM(OP, SFX, PURE, FASM_MN, FASM_K, DISPATCH)
#define ROW_X3_FASM_RM_MEM_EVEX(OP, SFX, PURE, FASM_MN, EVEX_MN, FASM_K) \
    ROW_X_FASM_RM_MEM_A(OP, SFX, PURE, ROW_ASM_EVEX(FASM_MN, EVEX_MN, FASM_K), DISPATCH)
// ROW_GATHER : ROW_X3_FASM_RM_MEM for a gather, which zeroes its mask register.
#define ROW_GATHER(OP, FASM_MN, FASM_K) \
    { ROW_HEAD(OP, true, false), ROW_ASM(FASM_MN, FASM_K), .xmm_use_slots = 0b01, \
      .mem_base_pos = MemBasePos::Rs2, .self_emit_kind = SelfEmitKind::DISPATCH, \
      .clobbers_by_operand = true }

// ---- Multi-kind macros need an SE parameter -------------------------
// These macros are used across rows that map to different SE kinds
// (e.g. ROW_NODEF is used for SKIP, INVARIANT_VIOLATION, and DISPATCH
// ops). Their SE-parameterised variants take the kind explicitly.

// ROW_SE : like ROW but with explicit SelfEmitKind.
#define ROW_SE(OP, SFX, PURE, SE_KIND) \
    { ROW_HEAD(OP, SFX, PURE), .self_emit_kind = SelfEmitKind::SE_KIND }
// ROW_NODEF_SE : like ROW_NODEF but with explicit SelfEmitKind.
#define ROW_NODEF_SE(OP, SFX, PURE, SE_KIND) \
    { ROW_HEAD(OP, SFX, PURE), .is_no_def = true, .self_emit_kind = SelfEmitKind::SE_KIND }
// ROW_NODEF_SE_FASM : like ROW_NODEF_FASM but with explicit SelfEmitKind.
#define ROW_NODEF_SE_FASM(OP, SFX, PURE, FASM_MN, FASM_K, SE_KIND) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .is_no_def = true, \
      .self_emit_kind = SelfEmitKind::SE_KIND }
// ROW_X1_FASM_SE : ROW_X1_FASM with explicit SelfEmitKind (for the
// MOVSD_RR / MOVSS_RR MOV_COALESCE cases).
#define ROW_X1_FASM_SE(OP, SFX, PURE, FASM_MN, FASM_K, SE_KIND) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .xmm_use_slots = 0b01, \
      .self_emit_kind = SelfEmitKind::SE_KIND }
// ROW_X3_FASM_SE : ROW_X3_FASM with explicit SelfEmitKind (for the
// SUBSD/SUBSS/DIVSD/DIVSS_RR SSE_NONCOMM_RR cases).
#define ROW_X3_FASM_SE(OP, SFX, PURE, FASM_MN, FASM_K, SE_KIND) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .xmm_use_slots = 0b11, \
      .self_emit_kind = SelfEmitKind::SE_KIND }
// ROW_FASM_LD_SE : ROW_FASM_LD with explicit SelfEmitKind (LEA_R ->
// LEA_COALESCE).
#define ROW_FASM_LD_SE(OP, SFX, PURE, FASM_MN, FASM_K, SE_KIND) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .mem_base_pos = MemBasePos::Rs1, \
      .self_emit_kind = SelfEmitKind::SE_KIND }
// ROW_FASM_SE : ROW_FASM with explicit SelfEmitKind (MOV_RR ->
// MOV_COALESCE).
#define ROW_FASM_SE(OP, SFX, PURE, FASM_MN, FASM_K, SE_KIND) \
    { ROW_HEAD(OP, SFX, PURE), ROW_ASM(FASM_MN, FASM_K), .self_emit_kind = SelfEmitKind::SE_KIND }

// constexpr (its header declaration keeps it external): builtinOpFacts reads it at compile time.
constexpr InstrDesc kInstrTable[] = {
    // Index 0 sentinel : Op::UNINIT. The default-constructed Instruction has
    // op=UNINIT ; any path that reaches the encoder/interpreter with this
    // value is an upstream bug. INVARIANT_VIOLATION makes the byte emitter
    // abort loudly instead of mis-encoding zeros.
    ROW_NODEF_SE(UNINIT,    true,  false, INVARIANT_VIOLATION),

    // NOP / PHI / SPILL / RELOAD / RETURN are runtime-registered through
    // OpRegistry.

    // ---- Calls ----------------------------------------------------------
    // CALL / CALL_INDIRECT : runtime-registered through OpRegistry.
    // CALL_R : `call rd` -- the actual x86 primitive. Full caller-saved
    // clobber ; encoding is dispatcher-driven.
    { ROW_HEAD(CALL_R, true, false), .is_full_clobber_call = true,
      .clobbers = x64::kCallerSavedRegs, ROW_ASM("call", INDIRECT_BR_R), .opcode_flag_defs = 1,
      .is_rd_use = true },
    // FUNC_ADDR : runtime-registered through OpRegistry.

    // ---- Frame / stack-slot / cleanup -----------------------------------
    // ALLOC_LOCALS / STACK_ALLOC / SCOPE_BEGIN / SCOPE_END / CONSUME_SLOT
    // and DROP are runtime-registered through OpRegistry.

    // ---- Debug / coroutine ----------------------------------------------
    // DEBUG_BOUNDS_CHECK and CORO_YIELD are runtime-registered
    // through OpRegistry.

    // ---- Globals / rodata addresses --------------------------------------
    // GLOBAL_ADDR / RODATA_ADDR : runtime-registered through
    // OpRegistry.

    // ---- Regalloc-internal data movement --------------------------------
    ROW_SE(COPY,            false, true,  MOV_COALESCE),
    ROW_FASM_SE(MOV_RR,     false, true,  "mov", RR_BY_SIZE, MOV_COALESCE),
    // MOVE_OWNERSHIP is runtime-registered through OpRegistry.
    ROW_FASM(MOV_RI,        false, true,  "mov", MOV_RI_REG_IMM_WITH_IMM32SX),
    // Plain sized memory load (DISPATCH = table-driven encode_row) : the
    // HONEST x86 `mov` -- byte/word partial-register write, dword zero-ext,
    // qword full. Sub-quad sign/zero EXTEND is MOVX_RM (its own row, appended
    // at the end).
    ROW_FASM_LD(MOV_RM,     false, false, "mov", MEM_LOAD_BY_SIZE),
    // Sized memory store: side effect (memory write).
    ROW_FASM_ST(MOV_MR,     true,  false, "mov", MEM_STORE_BY_SIZE),

    // ---- GPR arithmetic -------------------------------------------------
    ROW_FW_FASM(ADD_RR,     false, true,  "add", RR_BY_SIZE),
    ROW_FW_FASM(ADD_RI,     false, true,  "add", RI_BY_SIZE_GROUP1),
    // ADC. Same RI_BY_SIZE_GROUP1 shape as ADD ; the
    // opcode-group /digit differs (2 for ADC vs 0 for ADD) but the
    // FASM probe picks that up transparently.
    ROW_FWU_MASK_FASM(ADC_RI, false, true, "adc", RI_BY_SIZE_GROUP1, rflag::ALL, rflag::CF),
    ROW_FW_FASM(SUB_RR,     false, true,  "sub", RR_BY_SIZE),
    ROW_FW_FASM(SUB_RI,     false, true,  "sub", RI_BY_SIZE_GROUP1),
    ROW_FW_FASM(IMUL_RR,    false, true,  "imul", IMUL_RR_2OP),
    ROW_FW_FASM(IMUL_RI,    false, true,  "imul", IMUL_RI_3OP),
    ROW_DIV_FW(IDIV_RR),
    ROW_MOD_FW(IMOD_RR),
    ROW_DIV_FW(UDIV_RR),
    ROW_MOD_FW(UMOD_RR),
    ROW_FW_FASM(NEG_R,      false, true,  "neg", UNARY_BY_SIZE),
    ROW_FW_MASK_FASM(INC_R, false, true,  "inc", UNARY_BY_SIZE, rflag::ZF | rflag::SF | rflag::OF | rflag::PF),
    ROW_FW_MASK_FASM(DEC_R, false, true,  "dec", UNARY_BY_SIZE, rflag::ZF | rflag::SF | rflag::OF | rflag::PF),

    // ---- GPR bitwise / shift / rotate -----------------------------------
    ROW_FW_FASM(AND_RR,     false, true,  "and", RR_BY_SIZE),
    ROW_FW_FASM(AND_RI,     false, true,  "and", RI_BY_SIZE_GROUP1),
    ROW_FW_FASM(OR_RR,      false, true,  "or",  RR_BY_SIZE),
    ROW_FW_FASM(OR_RI,      false, true,  "or",  RI_BY_SIZE_GROUP1),
    ROW_FW_FASM(XOR_RR,     false, true,  "xor", RR_BY_SIZE),
    ROW_FW_FASM(XOR_RI,     false, true,  "xor", RI_BY_SIZE_GROUP1),
    ROW_FW_FASM(NOT_R,      false, true,  "not", UNARY_BY_SIZE),
    ROW_SHIFT_RR_FW_FASM(SHL_RR, "shl"),
    ROW_FW_FASM(SHL_RI,     false, true,  "shl", SHIFT_BY_SIZE_IMM),
    ROW_SHIFT_RR_FW_FASM(SHR_RR, "shr"),
    ROW_FW_FASM(SHR_RI,     false, true,  "shr", SHIFT_BY_SIZE_IMM),
    ROW_SHIFT_RR_FW_FASM(SAR_RR, "sar"),
    ROW_FW_FASM(SAR_RI,     false, true,  "sar", SHIFT_BY_SIZE_IMM),
    ROW_SHIFT_RR_FW_MASK_FASM(ROL_RR, "rol", rflag::CF | rflag::OF),
    ROW_FW_MASK_FASM(ROL_RI, false, true,  "rol", SHIFT_BY_SIZE_IMM, rflag::CF | rflag::OF),
    ROW_SHIFT_RR_FW_MASK_FASM(ROR_RR, "ror", rflag::CF | rflag::OF),
    ROW_FW_MASK_FASM(ROR_RI, false, true,  "ror", SHIFT_BY_SIZE_IMM, rflag::CF | rflag::OF),

    // ---- GPR arith with memory source (RMW load) ------------------------
    // Not pure (reads memory) but side-effect-free.
    ROW_FW_FASM_RM(ADD_RM,  false, false, "add",  MEM_LOAD_BY_SIZE),
    ROW_FW_FASM_RM(SUB_RM,  false, false, "sub",  MEM_LOAD_BY_SIZE),
    // IMUL_RM has no size=1 form (the 2-operand `imul r, r/m` doesn't
    // exist for byte operands; only the 1-operand AL-implicit form does).
    ROW_FW_FASM_RM(IMUL_RM, false, false, "imul", MEM_LOAD_BY_SIZE_NO_BYTE),
    ROW_FW_FASM_RM(AND_RM,  false, false, "and",  MEM_LOAD_BY_SIZE),
    ROW_FW_FASM_RM(OR_RM,   false, false, "or",   MEM_LOAD_BY_SIZE),
    ROW_FW_FASM_RM(XOR_RM,  false, false, "xor",  MEM_LOAD_BY_SIZE),

    // ---- GPR comparison (sets flags = side effect ; no rd def) ----------
    ROW_FW_NODEF_FASM(CMP_RR,  true,  false, "cmp",  RR_BY_SIZE),
    ROW_FW_NODEF_FASM(CMP_RI,  true,  false, "cmp",  RI_BY_SIZE_GROUP1),
    ROW_FW_NODEF_FASM_RM(CMP_RM,  true, false, "cmp",  MEM_LOAD_BY_SIZE),
    ROW_FW_NODEF_FASM(TEST_RR, true,  false, "test", RR_BY_SIZE),
    ROW_FW_NODEF_FASM(TEST_RI, true,  false, "test", RI_BY_SIZE),
    ROW_FW_NODEF_FASM_RM(TEST_RM, true, false, "test", MEM_LOAD_BY_SIZE),

    // ---- Conditional jumps (control flow ; read RFLAGS, no rd def) ------
    ROW_FU_NODEF_FASM(X86_JE,  true,  false, "je",  JCC_REL32, rflag::ZF),
    ROW_FU_NODEF_FASM(X86_JNE, true,  false, "jne", JCC_REL32, rflag::ZF),
    ROW_FU_NODEF_FASM(X86_JL,  true,  false, "jl",  JCC_REL32, rflag::SF | rflag::OF),
    ROW_FU_NODEF_FASM(X86_JLE, true,  false, "jle", JCC_REL32, rflag::ZF | rflag::SF | rflag::OF),
    ROW_FU_NODEF_FASM(X86_JG,  true,  false, "jg",  JCC_REL32, rflag::ZF | rflag::SF | rflag::OF),
    ROW_FU_NODEF_FASM(X86_JGE, true,  false, "jge", JCC_REL32, rflag::SF | rflag::OF),
    ROW_FU_NODEF_FASM(X86_JB,  true,  false, "jb",  JCC_REL32, rflag::CF),
    ROW_FU_NODEF_FASM(X86_JBE, true,  false, "jbe", JCC_REL32, rflag::CF | rflag::ZF),
    ROW_FU_NODEF_FASM(X86_JA,  true,  false, "ja",  JCC_REL32, rflag::CF | rflag::ZF),
    ROW_FU_NODEF_FASM(X86_JAE, true,  false, "jae", JCC_REL32, rflag::CF),
    ROW_FU_NODEF_FASM(X86_JS,  true,  false, "js",  JCC_REL32, rflag::SF),
    ROW_FU_NODEF_FASM(X86_JNS, true,  false, "jns", JCC_REL32, rflag::SF),

    // ---- Conditional set (reads RFLAGS) ---------------------------------
    ROW_FU_FASM(SETE_R,     false, false, "sete",  SETCC, rflag::ZF),
    ROW_FU_FASM(SETNE_R,    false, false, "setne", SETCC, rflag::ZF),
    ROW_FU_FASM(SETL_R,     false, false, "setl",  SETCC, rflag::SF | rflag::OF),
    ROW_FU_FASM(SETLE_R,    false, false, "setle", SETCC, rflag::ZF | rflag::SF | rflag::OF),
    ROW_FU_FASM(SETG_R,     false, false, "setg",  SETCC, rflag::ZF | rflag::SF | rflag::OF),
    ROW_FU_FASM(SETGE_R,    false, false, "setge", SETCC, rflag::SF | rflag::OF),
    ROW_FU_FASM(SETB_R,     false, false, "setb",  SETCC, rflag::CF),
    ROW_FU_FASM(SETBE_R,    false, false, "setbe", SETCC, rflag::CF | rflag::ZF),
    ROW_FU_FASM(SETA_R,     false, false, "seta",  SETCC, rflag::CF | rflag::ZF),
    ROW_FU_FASM(SETAE_R,    false, false, "setae", SETCC, rflag::CF),

    // ---- Address calculation (mem base in Rs1, SE = LEA_COALESCE) -------
    ROW_FASM_LD_SE(LEA_R,   false, true,  "lea", MEM_LOAD_BY_SIZE_NO_BYTE, LEA_COALESCE),

    // ---- Unconditional control flow / stack ops -------------------------
    ROW_NODEF_SE_FASM(X86_JMP, true, false, "jmp", JMP_REL32, JMP),
    ROW_RET,  // SE = DISPATCH (default ; X86_RET goes through encode_row)
    ROW_NODEF_FASM(PUSH_R,  true,  false, "push", PUSH_POP_R),
    ROW_FASM(POP_R,         false, true,  "pop",  PUSH_POP_R),
    ROW_FASM_BASE_RD(PUSH_M,    true,  false, "push qword", MEM_ONLY_FIXED_DIGIT),

    // ---- SSE / x87 control-word save & restore (context-switch stub) ----
    ROW_FASM_BASE_RD(STMXCSR_M, true,  false, "stmxcsr", MEM_ONLY_FIXED_DIGIT),
    ROW_FASM_BASE_RD(LDMXCSR_M, false, false, "ldmxcsr", MEM_ONLY_FIXED_DIGIT),
    ROW_FASM_BASE_RD(FNSTCW_M,  true,  false, "fnstcw",  MEM_ONLY_FIXED_DIGIT),
    ROW_FASM_BASE_RD(FLDCW_M,   false, false, "fldcw",   MEM_ONLY_FIXED_DIGIT),

    // ---- SSE scalar double ----------------------------------------------
    ROW_X1_FASM_SE(MOVSD_RR, false, true,  "movsd", SSE_SD_RR, MOV_COALESCE),
    ROW_FASM_LD(MOVSD_RM,    false, false, "movsd", SSE_SD_MEM_LOAD),  // load : rs1=GPR base
    ROW_X1_FASM_ST(MOVSD_MR, true,  false, "movsd", SSE_SD_MEM_STORE), // store : rs1=XMM, rd=GPR base
    ROW_X3_FASM(ADDSD_RR,    false, true,  "addsd", SSE_SD_RR),
    ROW_X3_FASM_SE(SUBSD_RR, false, true,  "subsd", SSE_SD_RR, SSE_NONCOMM_RR),
    ROW_X3_FASM(MULSD_RR,    false, true,  "mulsd", SSE_SD_RR),
    ROW_X3_FASM_SE(DIVSD_RR, false, true,  "divsd", SSE_SD_RR, SSE_NONCOMM_RR),
    ROW_X1_FASM_RM(ADDSD_RM, false, false, "addsd", SSE_SD_MEM_LOAD),  // load-fused : rs1=XMM, rs2=base
    ROW_X1_FASM_RM(SUBSD_RM, false, false, "subsd", SSE_SD_MEM_LOAD),
    ROW_X1_FASM_RM(MULSD_RM, false, false, "mulsd", SSE_SD_MEM_LOAD),
    ROW_X1_FASM_RM(DIVSD_RM, false, false, "divsd", SSE_SD_MEM_LOAD),
    ROW_X1_FASM(SQRTSD_RR,   false, true,  "sqrtsd",  SSE_SD_RR),
    ROW_X3_FW_NODEF_FASM(UCOMISD_RR, true, false, "ucomisd", SSE_PD_RR),

    // ---- SSE scalar single ----------------------------------------------
    ROW_X1_FASM_SE(MOVSS_RR, false, true,  "movss", SSE_SS_RR, MOV_COALESCE),
    // MOVSS_RM is a memory load -- side-effect-free but not pure (LICM
    // would otherwise hoist a load that races with concurrent stores).
    ROW_FASM_LD(MOVSS_RM,    false, false, "movss", SSE_SS_MEM_LOAD),  // load : rs1=GPR base
    ROW_X1_FASM_ST(MOVSS_MR, true,  false, "movss", SSE_SS_MEM_STORE), // store : rs1=XMM, rd=GPR base
    ROW_X3_FASM(ADDSS_RR,    false, true,  "addss",   SSE_SS_RR),
    ROW_X3_FASM_SE(SUBSS_RR, false, true,  "subss",   SSE_SS_RR, SSE_NONCOMM_RR),
    ROW_X3_FASM(MULSS_RR,    false, true,  "mulss",   SSE_SS_RR),
    ROW_X3_FASM_SE(DIVSS_RR, false, true,  "divss",   SSE_SS_RR, SSE_NONCOMM_RR),
    ROW_X1_FASM(SQRTSS_RR,   false, true,  "sqrtss",  SSE_SS_RR),
    ROW_X3_FW_NODEF_FASM(UCOMISS_RR, true, false, "ucomiss", SSE_NP_RR),

    // ---- GPR <-> XMM bitcast --------------------------------------------
    ROW_FASM(MOVD_XR,        false, true,  "movd", XMM_FROM_GPR),     // rs1=GPR, rd=XMM
    ROW_X1_FASM(MOVD_RX,     false, true,  "movd", GPR_FROM_XMM),     // rs1=XMM, rd=GPR
    ROW_FASM(MOVQ_XR,        false, true,  "movq", XMM_FROM_GPR),
    ROW_X1_FASM(MOVQ_RX,     false, true,  "movq", GPR_FROM_XMM),

    // ---- SSE packed double ----------------------------------------------
    ROW_X1_FASM(MOVAPD_RR,   true,  false, "movapd", SSE_PD_RR),
    ROW_FASM_LD(MOVAPD_RM,   false, false, "movapd", SSE_PD_MEM_LOAD),   // a load, as MOV_RM
    ROW_X1_FASM_ST(MOVAPD_MR, true, false, "movapd", SSE_PD_MEM_STORE),
    ROW_X3_FASM(ADDPD_RR,    true,  false, "addpd", SSE_PD_RR),
    ROW_X3_FASM(SUBPD_RR,    true,  false, "subpd", SSE_PD_RR),
    ROW_X3_FASM(MULPD_RR,    true,  false, "mulpd", SSE_PD_RR),
    ROW_X3_FASM(DIVPD_RR,    true,  false, "divpd", SSE_PD_RR),

    // ---- SSE packed single ----------------------------------------------
    ROW_X1_FASM(MOVAPS_RR,   true,  false, "movaps", SSE_NP_RR),
    ROW_FASM_LD(MOVAPS_RM,   false, false, "movaps", SSE_NP_MEM_LOAD),   // a load, as MOV_RM
    ROW_X1_FASM_ST(MOVAPS_MR, true, false, "movaps", SSE_NP_MEM_STORE),
    ROW_X3_FASM(ADDPS_RR,    true,  false, "addps", SSE_NP_RR),
    ROW_X3_FASM(SUBPS_RR,    true,  false, "subps", SSE_NP_RR),
    ROW_X3_FASM(MULPS_RR,    true,  false, "mulps", SSE_NP_RR),
    ROW_X3_FASM(DIVPS_RR,    true,  false, "divps", SSE_NP_RR),
    // Dependency-breaking zero idiom (`xorps xd, xd`). Encode shape is two
    // xmm, no prefix (mnemonic supplies the 0F 57 opcode; FasmKind + the op's
    // operand shape drive the operand classes, not the xmm-use mask). The
    // xmm-use mask is deliberately 0 (ROW_FASM, not
    // ROW_X1_FASM): the idiom is a PURE DEFINITION of rd — it does not really
    // read rd, even though the encoding is `xorps rd, rd`. Marking rs1 as a
    // use would make the post-alloc verifier flag a read of an as-yet-
    // undefined (callee-saved) register (invalid-reg-use). getXmmDef still
    // returns rd via isRdFP.
    ROW_FASM(XORPS_RR,       true,  false, "xorps", SSE_NP_RR),

    // ---- AVX 256-bit packed double --------------------------------------
    // The VEX register-to-register value ops (moves, sqrt, round, converts, scalar
    // arithmetic, bitwise, max / min) write only their destination: pure, as their legacy
    // and packed-arithmetic siblings are. Inside an #asm body that is moot, but the vectorizer
    // and the ymm-region rewrite emit them into the IR, where a side-effect flag would keep a
    // dead `vandpd` alive and an invariant `vsqrtpd` in its loop. A VEX op reading memory (`_RM_MEM`) is a load: no side effect,
    // not pure. A gather also writes its mask register, so it keeps its side effect.
    ROW_X1_FASM(VMOVAPD_RR,  false, true,  "vmovapd", AVX_2OP_RR),
    ROW_FASM_LD(VMOVAPD_RM,  false, false, "vmovapd", AVX_MEM_LOAD),   // a load, as MOV_RM
    ROW_X1_FASM_ST(VMOVAPD_MR, true, false, "vmovapd", AVX_MEM_STORE),
    // The packed ALU ops are pure, as their scalar forms are: the vectorizer emits them, and
    // DCE / CSE / LICM treat them like any ALU op.
    ROW_X3_FASM(VADDPD_RR,   false, true,  "vaddpd",  AVX_3OP_RR),
    ROW_X3_FASM(VSUBPD_RR,   false, true,  "vsubpd",  AVX_3OP_RR),
    ROW_X3_FASM(VMULPD_RR,   false, true,  "vmulpd",  AVX_3OP_RR),
    ROW_X3_FASM(VDIVPD_RR,   false, true,  "vdivpd",  AVX_3OP_RR),

    // ---- AVX 256-bit packed single --------------------------------------
    ROW_X1_FASM(VMOVAPS_RR,  false, true,  "vmovaps", AVX_2OP_RR),   // pure: VMOVAPD_RR's note
    ROW_FASM_LD(VMOVAPS_RM,  false, false, "vmovaps", AVX_MEM_LOAD),   // a load, as MOV_RM
    ROW_X1_FASM_ST(VMOVAPS_MR, true, false, "vmovaps", AVX_MEM_STORE),
    ROW_X3_FASM(VADDPS_RR,   false, true,  "vaddps",  AVX_3OP_RR),
    ROW_X3_FASM(VSUBPS_RR,   false, true,  "vsubps",  AVX_3OP_RR),
    ROW_X3_FASM(VMULPS_RR,   false, true,  "vmulps",  AVX_3OP_RR),
    ROW_X3_FASM(VDIVPS_RR,   false, true,  "vdivps",  AVX_3OP_RR),

    // ---- Type conversions -----------------------------------------------
    ROW_FASM(CVTSI2SD_RR,    false, true,  "cvtsi2sd",  CVT_TO_FP),    // rs1=GPR int -> XMM
    ROW_X1_FASM(CVTTSD2SI_RR, false, true,  "cvttsd2si", CVT_FROM_FP), // rs1=XMM
    ROW_X1_FASM(CVTSD2SI_RR,  false, true,  "cvtsd2si",  CVT_FROM_FP), // round per MXCSR
    ROW_FASM(CVTSI2SS_RR,    false, true,  "cvtsi2ss",  CVT_TO_FP),
    ROW_X1_FASM(CVTTSS2SI_RR, false, true,  "cvttss2si", CVT_FROM_FP),
    ROW_X1_FASM(CVTSS2SI_RR,  false, true,  "cvtss2si",  CVT_FROM_FP), // round per MXCSR
    ROW_X1_FASM(CVTSD2SS_RR,  false, true,  "cvtsd2ss",  CVT_FP_FP),
    ROW_X1_FASM(CVTSS2SD_RR,  false, true,  "cvtss2sd",  CVT_FP_FP),

    // ---- Sign/zero extension --------------------------------------------
    // MOVX_RR carries (src_size, signed) in the IR; each sub-row uses
    // a different FASM mnemonic, so the table mnemonic is just a tag.
    ROW_FASM(MOVX_RR,       false, true,  "movx", MOVX_RR_SIGNED),

    // ---- BMI1 single-source GPR (F3 prefix + REX.W) ---------------------
    // TZCNT_RR : count trailing zeros. Pure (no flags-output dependency
    // visible to the IR — we don't model EFLAGS as a separate operand),
    // no side effects. The vectorizers' scans emit it on a match mask, so a
    // bitmap walk is a single 1-cycle instruction, not an external CALL.
    ROW_FASM_FW(TZCNT_RR,   false, true,  "tzcnt", BMI_RR_F3_64, rflag::ALL),

    // Load-fused SSE scalar-double arith with a general memory operand.
    ROW_X1_FASM_RM_MEM(ADDSD_RM_MEM, false, false, "addsd", SSE_SD_MEM_LOAD),
    ROW_X1_FASM_RM_MEM(SUBSD_RM_MEM, false, false, "subsd", SSE_SD_MEM_LOAD),
    ROW_X1_FASM_RM_MEM(MULSD_RM_MEM, false, false, "mulsd", SSE_SD_MEM_LOAD),
    ROW_X1_FASM_RM_MEM(DIVSD_RM_MEM, false, false, "divsd", SSE_SD_MEM_LOAD),
    // Single-precision siblings. Same load-fused SSE arith shape as
    // the SD forms above ; encoder differs only in the F3 prefix (vs F2)
    // which fasm_kind SSE_SS_MEM_LOAD selects.
    ROW_X1_FASM_RM_MEM(ADDSS_RM_MEM, false, false, "addss", SSE_SS_MEM_LOAD),
    ROW_X1_FASM_RM_MEM(SUBSS_RM_MEM, false, false, "subss", SSE_SS_MEM_LOAD),
    ROW_X1_FASM_RM_MEM(MULSS_RM_MEM, false, false, "mulss", SSE_SS_MEM_LOAD),
    ROW_X1_FASM_RM_MEM(DIVSS_RM_MEM, false, false, "divss", SSE_SS_MEM_LOAD),

    // UCOMISS / UCOMISD memory-operand form. Same wire shape as
    // ROW_X1_FASM_RM_MEM (rs1 = XMM src1, rs2 = GPR base, rs3 = GPR
    // index, scale, disp), except this is a pure flag-writer (no rd)
    // so flag_defs = 1. Mnemonics reuse the FASM probe (`ucomiss xmm1,
    // [rax]`) that discovers the encoder's opcode + prefix pattern.
    // Note NP (no prefix) for UCOMISS vs 66 for UCOMISD -- probe handles.
    { ROW_HEAD(UCOMISS_RM_MEM, false, false), ROW_ASM("ucomiss", SSE_NP_MEM_LOAD),
      .xmm_use_slots = 0b01, .opcode_flag_defs = 1, .mem_base_pos = MemBasePos::Rs2,
      .self_emit_kind = SelfEmitKind::SSE_RM_MEM },
    { ROW_HEAD(UCOMISD_RM_MEM, false, false), ROW_ASM("ucomisd", SSE_PD_MEM_LOAD),
      .xmm_use_slots = 0b01, .opcode_flag_defs = 1, .mem_base_pos = MemBasePos::Rs2,
      .self_emit_kind = SelfEmitKind::SSE_RM_MEM },

    // JMP_R : `jmp rd` (FF /4) -- the CALL_R sibling, used only by the TCO
    // tail-call lowering. A control-transfer TERMINATOR : unlike CALL_R it does
    // NOT clobber (control leaves the function), so no caller-saved masks and no
    // flag def. Encoding is dispatcher-driven (INDIRECT_BR_R + "jmp" -> FF /4).
    // Position-indexed : enum-order neighbour of DIVSD_RM_MEM (below) and
    // ASM_BLOCK (above) ; the row sits between them here.
    { ROW_HEAD(JMP_R, true, false), ROW_ASM("jmp", INDIRECT_BR_R), .is_rd_use = true },

    // Inline assembly. ASM_BLOCK carries an
    // `asmBlockPayloadIdx` into the host Function's side table holding the
    // user-supplied register constraints + the pre-decoded inner instructions.
    // PURE=false (clobbers physical regs declared in the payload's def-set).
    // HAS_SIDE_EFFECTS=true (do not DCE / CSE / LICM the block).
    // SelfEmitKind::ASM_BLOCK : the byte emitter walks
    // `payload.instructions` and routes each EncoderInstruction through
    // emit_instr. Size prediction throws at inphorm -- callers detect
    // Op::ASM_BLOCK and route through `transphorm::asmBlockEmitSize`.
    // No flag defs in the row: whether a block writes the flags is per INSTANCE
    // (its payload's clobberFlags), so InstrAccess answers it from the instruction
    // and refuses to answer from the opcode alone.
    ROW_NODEF_SE(ASM_BLOCK, true, false, ASM_BLOCK),

    // ASM_LABEL_DEF : label-definition pseudo-op appearing only
    // inside an ASM_BLOCK's payload. Zero-byte emit ; the ASM_BLOCK
    // emit loop translates it into `MachBuffer::bind()`. SelfEmitKind
    // SKIP tells the row emitter to write nothing (matches ALLOC_LOCALS
    // / SCOPE_BEGIN / SCOPE_END). Pure/side-effects don't matter --
    // this op only reaches SelfEmitKind resolution inside the ASM_BLOCK
    // emit loop, which special-cases it before dispatch. Row exists so
    // `kInstrTable[Op::ASM_LABEL_DEF]` is a valid lookup for anyone
    // asking (e.g. size prediction).
    ROW_NODEF_SE(ASM_LABEL_DEF, false, false, SKIP),
    // ASM_ALIGN : `ALIGN n[, budget]` in an ASM_BLOCK payload. The emit loop
    // special-cases it (`MachBuffer::align`) exactly as it does ASM_LABEL_DEF;
    // the row exists for the same reason that one does.
    ROW_NODEF_SE(ASM_ALIGN, false, false, SKIP),

    // Broader #asm op coverage. Each row mirrors its
    // closest analog (SQRTSD_RR for the SSE_SD_RR family,
    // MULPD_RR for the SSE_PD_RR family). Position order MUST match the
    // ir_ops.h enum order (the `kInstrTable[i].op == i` invariant).
    ROW_X3_FASM(MAXSD_RR, false, true, "maxsd", SSE_SD_RR),
    ROW_X3_FASM(MINSD_RR, false, true, "minsd", SSE_SD_RR),
    // The FP bitwise ops and ROUNDSS / ROUNDSD below are pure value ops: IRGen emits them
    // (negation, math's fabs / copysign / the roundings), and a pass must be free to fold,
    // hoist, CSE, widen or delete them. Inside an #asm body they are payload, which no pass
    // reads.
    ROW_X3_FASM(ANDPD_RR, false, true,  "andpd", SSE_PD_RR),
    // The rest of the SSE bitwise/min-max family.
    // Order MUST match ir_ops.h's enum order (kInstrTable[i].op == i).
    ROW_X3_FASM(MAXSS_RR, false, true, "maxss", SSE_SS_RR),
    ROW_X3_FASM(MINSS_RR, false, true, "minss", SSE_SS_RR),
    // Packed-double bitwise (66 prefix, SSE_PD_RR FasmKind).
    ROW_X3_FASM(ORPD_RR,   false, true, "orpd",   SSE_PD_RR),
    ROW_X3_FASM(XORPD_RR,  false, true, "xorpd",  SSE_PD_RR),
    ROW_X3_FASM(ANDNPD_RR, false, true, "andnpd", SSE_PD_RR),
    // Packed-single bitwise (no prefix, SSE_NP_RR FasmKind).
    // XORPS_RR's row is above, as the zero-idiom `xorps xd, xd`.
    ROW_X3_FASM(ANDPS_RR,  false, true, "andps",  SSE_NP_RR),
    ROW_X3_FASM(ORPS_RR,   false, true, "orps",   SSE_NP_RR),
    ROW_X3_FASM(ANDNPS_RR, false, true, "andnps", SSE_NP_RR),
    // Packed-integer bitwise (66 prefix, integer-SIMD encoding).
    // PXOR/PAND/POR are bit-identical to XORPD/ANDPD/ORPD at the byte
    // level on most uarchs but have integer-SIMD opcodes ; prephorm
    // generates the correct bytes from the FASM source either way.
    ROW_X3_FASM(PXOR_RR,   true, false, "pxor",   SSE_PD_RR),
    ROW_X3_FASM(PAND_RR,   true, false, "pand",   SSE_PD_RR),
    ROW_X3_FASM(POR_RR,    true, false, "por",    SSE_PD_RR),
    ROW_X3_FASM(PANDN_RR,  true, false, "pandn",  SSE_PD_RR),
    // BMI1 single-source GPR (F3 prefix + REX.W, non-RMW).
    ROW_FASM_FW(POPCNT_RR, false, true, "popcnt", BMI_RR_F3_64, rflag::ALL),
    ROW_FASM_FW(LZCNT_RR,  false, true, "lzcnt",  BMI_RR_F3_64, rflag::ALL),
    // Byte-swap GPR. Unary RMW (`rd = bswap(rd)`) with the
    // BSWAP_R64 FasmKind that prephorm's infer_bswap_r consumes.
    ROW_FASM(BSWAP_R,   false, true, "bswap",  BSWAP_R64),
    // CMOVcc family. 16 conditional moves -- one Op per
    // condition code, all sharing the CMOVCC_RR FasmKind (prephorm's
    // infer_cmovcc_rr generates the EncRow per variant from the FASM
    // mnemonic). RMW with RFLAGS read. Position order MUST match the
    // ir_ops.h enum order (kInstrTable[i].op == i invariant).
    ROW_FU_RR_FASM(CMOVE_RR,  false, true, "cmove",  CMOVCC_RR, rflag::ZF),
    ROW_FU_RR_FASM(CMOVNE_RR, false, true, "cmovne", CMOVCC_RR, rflag::ZF),
    ROW_FU_RR_FASM(CMOVL_RR,  false, true, "cmovl",  CMOVCC_RR, rflag::SF | rflag::OF),
    ROW_FU_RR_FASM(CMOVLE_RR, false, true, "cmovle", CMOVCC_RR, rflag::ZF | rflag::SF | rflag::OF),
    ROW_FU_RR_FASM(CMOVG_RR,  false, true, "cmovg",  CMOVCC_RR, rflag::ZF | rflag::SF | rflag::OF),
    ROW_FU_RR_FASM(CMOVGE_RR, false, true, "cmovge", CMOVCC_RR, rflag::SF | rflag::OF),
    ROW_FU_RR_FASM(CMOVB_RR,  false, true, "cmovb",  CMOVCC_RR, rflag::CF),
    ROW_FU_RR_FASM(CMOVBE_RR, false, true, "cmovbe", CMOVCC_RR, rflag::CF | rflag::ZF),
    ROW_FU_RR_FASM(CMOVA_RR,  false, true, "cmova",  CMOVCC_RR, rflag::CF | rflag::ZF),
    ROW_FU_RR_FASM(CMOVAE_RR, false, true, "cmovae", CMOVCC_RR, rflag::CF),
    ROW_FU_RR_FASM(CMOVS_RR,  false, true, "cmovs",  CMOVCC_RR, rflag::SF),
    ROW_FU_RR_FASM(CMOVNS_RR, false, true, "cmovns", CMOVCC_RR, rflag::SF),
    ROW_FU_RR_FASM(CMOVO_RR,  false, true, "cmovo",  CMOVCC_RR, rflag::OF),
    ROW_FU_RR_FASM(CMOVNO_RR, false, true, "cmovno", CMOVCC_RR, rflag::OF),
    ROW_FU_RR_FASM(CMOVP_RR,  false, true, "cmovp",  CMOVCC_RR, rflag::PF),
    ROW_FU_RR_FASM(CMOVNP_RR, false, true, "cmovnp", CMOVCC_RR, rflag::PF),
    // SSE2 packed integer compare-equal (66 prefix, RMW). Lane width
    // per suffix ; reuses SSE_PD_RR FasmKind. PCMPEQQ is SSE4.1 ;
    // prephorm's FASM probe handles the encoding from the mnemonic.
    ROW_X3_FASM(PCMPEQB_RR, true, false, "pcmpeqb", SSE_PD_RR),
    ROW_X3_FASM(PCMPEQW_RR, true, false, "pcmpeqw", SSE_PD_RR),
    ROW_X3_FASM(PCMPEQD_RR, true, false, "pcmpeqd", SSE_PD_RR),
    ROW_X3_FASM(PCMPEQQ_RR, true, false, "pcmpeqq", SSE_PD_RR),
    // Signed packed compare-greater (SSE2 for B/W/D ; SSE4.2 for Q).
    ROW_X3_FASM(PCMPGTB_RR, true, false, "pcmpgtb", SSE_PD_RR),
    ROW_X3_FASM(PCMPGTW_RR, true, false, "pcmpgtw", SSE_PD_RR),
    ROW_X3_FASM(PCMPGTD_RR, true, false, "pcmpgtd", SSE_PD_RR),
    ROW_X3_FASM(PCMPGTQ_RR, true, false, "pcmpgtq", SSE_PD_RR),
    // Packed byte mask extract (GPR <- XMM). Differs from MOVD_RX in
    // that the GPR is in the ModR/M REG field (not RM), so it CANNOT
    // reuse FasmKind::GPR_FROM_XMM (which assumes the FASM swap form).
    // Own FasmKind PMOVMSKB_R : 66 prefix, no REX.W, standard reg/r/m.
    ROW_X1_FASM(PMOVMSKB_RR, false, true, "pmovmskb", PMOVMSKB_R),
    // PSHUFB : RMW XMM byte-shuffle. 3-byte opcode under the 66 prefix,
    // reuses SSE_PD_RR FasmKind (the 3-byte-opcode shape works
    // transparently, as for PCMPEQQ).
    ROW_X3_FASM(PSHUFB_RR, true, false, "pshufb", SSE_PD_RR),
    // PSHUFD : non-RMW XMM with imm8 selector. Own FasmKind PSHUFD_RI
    // (a reg-reg-imm shape).
    ROW_X3_FASM(PSHUFD_RI, true, false, "pshufd", PSHUFD_RI),
    // PALIGNR : RMW XMM concatenate-and-shift with imm8 byte count.
    // 3-byte opcode (`66 0F 3A 0F /r ib`) ; FasmKind PALIGNR_RI.
    ROW_X3_FASM(PALIGNR_RI, true, false, "palignr", PALIGNR_RI),
    // SSE2 imm8 shift family. All 10 share SSE_SHIFT_IMM_RI
    // ; prephorm's infer extracts the per-mnemonic opcode_byte + digit.
    ROW_X3_FASM(PSLLDQ_RI, true, false, "pslldq", SSE_SHIFT_IMM_RI),
    ROW_X3_FASM(PSRLDQ_RI, true, false, "psrldq", SSE_SHIFT_IMM_RI),
    ROW_X3_FASM(PSLLW_RI,  true, false, "psllw",  SSE_SHIFT_IMM_RI),
    ROW_X3_FASM(PSRLW_RI,  true, false, "psrlw",  SSE_SHIFT_IMM_RI),
    ROW_X3_FASM(PSRAW_RI,  true, false, "psraw",  SSE_SHIFT_IMM_RI),
    ROW_X3_FASM(PSLLD_RI,  true, false, "pslld",  SSE_SHIFT_IMM_RI),
    ROW_X3_FASM(PSRLD_RI,  true, false, "psrld",  SSE_SHIFT_IMM_RI),
    ROW_X3_FASM(PSRAD_RI,  true, false, "psrad",  SSE_SHIFT_IMM_RI),
    ROW_X3_FASM(PSLLQ_RI,  true, false, "psllq",  SSE_SHIFT_IMM_RI),
    ROW_X3_FASM(PSRLQ_RI,  true, false, "psrlq",  SSE_SHIFT_IMM_RI),
    // PSHUFLW / PSHUFHW : same shape as PSHUFD with different prefix.
    // Reuse FasmKind PSHUFD_RI ; prephorm's infer records whatever
    // prefix FASM emits per mnemonic.
    ROW_X3_FASM(PSHUFLW_RI, true, false, "pshuflw", PSHUFD_RI),
    ROW_X3_FASM(PSHUFHW_RI, true, false, "pshufhw", PSHUFD_RI),
    // BMI1/2 VEX-encoded 3-operand GPR family. Mandatory
    // prefix (pp) is per-op ; prephorm's infer reads it from FASM.
    ROW_FASM(ANDN_RR, false, true, "andn", BMI_VEX_3OP_RR),
    ROW_FASM(PEXT_RR, false, true, "pext", BMI_VEX_3OP_RR),
    ROW_FASM(PDEP_RR, false, true, "pdep", BMI_VEX_3OP_RR),
    ROW_FASM(SHLX_RR, false, true, "shlx", BMI_VEX_3OP_RR),
    ROW_FASM(SHRX_RR, false, true, "shrx", BMI_VEX_3OP_RR),
    ROW_FASM(SARX_RR, false, true, "sarx", BMI_VEX_3OP_RR),
    // AVX2 packed integer 3-op family. All YMM 256-bit
    // forms ; share AVX_3OP_RR FasmKind. VPCMPEQQ + VPCMPGTQ use the
    // 0F38 escape which prephorm's parse_vex captures via the mmmmm
    // field.
    // All pure: the mask-build idiom and the vectorizer emit them, and a pass may CSE,
    // sink or delete them like any ALU op.
    ROW_X3_FASM(VPADDB_RR,   false, true, "vpaddb",   AVX_3OP_RR),
    ROW_X3_FASM(VPADDW_RR,   false, true, "vpaddw",   AVX_3OP_RR),
    ROW_X3_FASM(VPADDD_RR,   false, true, "vpaddd",   AVX_3OP_RR),
    ROW_X3_FASM(VPADDQ_RR,   false, true, "vpaddq",   AVX_3OP_RR),
    ROW_X3_FASM(VPSUBB_RR,   false, true, "vpsubb",   AVX_3OP_RR),
    ROW_X3_FASM(VPSUBW_RR,   false, true, "vpsubw",   AVX_3OP_RR),
    ROW_X3_FASM(VPSUBD_RR,   false, true, "vpsubd",   AVX_3OP_RR),
    ROW_X3_FASM(VPSUBQ_RR,   false, true, "vpsubq",   AVX_3OP_RR),
    ROW_X3_FASM(VPMULLD_RR,  false, true, "vpmulld",  AVX_3OP_RR),
    // EVEX names a lane width for these (D7); with no mask the q and d forms are one
    // operation, so q until masking (P4) picks by lane.
    ROW_X3_FASM_EVEX(VPAND_RR,  false, true, "vpand",  "vpandq",  AVX_3OP_RR),
    ROW_X3_FASM_EVEX(VPANDN_RR, false, true, "vpandn", "vpandnq", AVX_3OP_RR),
    ROW_X3_FASM_EVEX(VPOR_RR,   false, true, "vpor",   "vporq",   AVX_3OP_RR),
    ROW_X3_FASM_EVEX(VPXOR_RR,  false, true, "vpxor",  "vpxorq",  AVX_3OP_RR),
    ROW_X3_FASM(VPCMPEQB_RR, false, true, "vpcmpeqb", AVX_3OP_RR),
    ROW_X3_FASM(VPCMPEQW_RR, false, true, "vpcmpeqw", AVX_3OP_RR),
    ROW_X3_FASM(VPCMPEQD_RR, false, true, "vpcmpeqd", AVX_3OP_RR),
    ROW_X3_FASM(VPCMPEQQ_RR, false, true, "vpcmpeqq", AVX_3OP_RR),
    ROW_X3_FASM(VPCMPGTB_RR, false, true, "vpcmpgtb", AVX_3OP_RR),
    ROW_X3_FASM(VPCMPGTW_RR, false, true, "vpcmpgtw", AVX_3OP_RR),
    ROW_X3_FASM(VPCMPGTD_RR, false, true, "vpcmpgtd", AVX_3OP_RR),
    ROW_X3_FASM(VPCMPGTQ_RR, false, true, "vpcmpgtq", AVX_3OP_RR),

    // ---- AVX 256-bit unaligned move -------------------------------------
    // Same shape as VMOVAPD/PS (RR/RM/MR); prephorm probes the opcode-byte
    // difference (0F 10/11 for unaligned vs 0F 28/29 for aligned) into the
    // EncRow bytes. Software has no alignment check so the interpreter
    // handlers are functionally identical to the aligned forms.
    ROW_X1_FASM(VMOVUPD_RR,   false, true, "vmovupd", AVX_2OP_RR),
    ROW_FASM_LD(VMOVUPD_RM,   false, false, "vmovupd", AVX_MEM_LOAD),   // a load, as MOV_RM
    ROW_X1_FASM_ST(VMOVUPD_MR, true, false, "vmovupd", AVX_MEM_STORE),
    ROW_X1_FASM(VMOVUPS_RR,   false, true, "vmovups", AVX_2OP_RR),
    ROW_FASM_LD(VMOVUPS_RM,   false, false, "vmovups", AVX_MEM_LOAD),   // a load, as MOV_RM
    ROW_X1_FASM_ST(VMOVUPS_MR, true, false, "vmovups", AVX_MEM_STORE),

    // ---- AVX/AVX2 broadcast ---------------------------------------------
    // Memory-source (AVX) : reuse AVX_MEM_LOAD (probe shape matches --
    // `<mn> ymm1, [rcx+disp]`). Prephorm picks up the 0F38 escape byte
    // from the FASM probe transparently.
    // Register-source (AVX2) : FasmKind AVX_BROADCAST_RR
    // (probe `<mn> ymm1, xmm0`).
    ROW_FASM_LD(VBROADCASTSS_RM, false, false, "vbroadcastss", AVX_MEM_LOAD),   // a load, as MOV_RM
    ROW_FASM_LD(VBROADCASTSD_RM, false, false, "vbroadcastsd", AVX_MEM_LOAD),   // a load, as MOV_RM
    ROW_X1_FASM(VBROADCASTSS_RR, false, true, "vbroadcastss", AVX_BROADCAST_RR),
    ROW_X1_FASM(VBROADCASTSD_RR, false, true, "vbroadcastsd", AVX_BROADCAST_RR),

    // ---- FMA3 fused multiply-add ----------------------------------------
    // Encoding shape is identical to AVX 3-op RR (VEX + 0F38 escape +
    // opcode) ; the row's mmmmm field covers the 0F38 escape
    // transparently. Semantically RMW : rd is both read (as one of
    // the multiplicands / the addend) and written (as the sum).
    ROW_X3_FASM(VFMADD213PS_RR, true, false, "vfmadd213ps", AVX_3OP_RR),
    ROW_X3_FASM(VFMADD213PD_RR, true, false, "vfmadd213pd", AVX_3OP_RR),
    ROW_X3_FASM(VFMADD231PS_RR, true, false, "vfmadd231ps", AVX_3OP_RR),
    ROW_X3_FASM(VFMADD231PD_RR, true, false, "vfmadd231pd", AVX_3OP_RR),

    // ---- AVX square root ------------------------------------------------
    // Packed YMM forms reuse AVX_2OP_RR (`<mn> ymm, ymm` probe shape).
    // Scalar XMM forms use FasmKind AVX_SCALAR_3OP_RR with probe
    // `<mn> xmm1, xmm3, xmm0` -- FASM rejects ymm width for scalar
    // SS/SD variants.
    ROW_X1_FASM(VSQRTPS_RR, false, true, "vsqrtps", AVX_2OP_RR),
    ROW_X1_FASM(VSQRTPD_RR, false, true, "vsqrtpd", AVX_2OP_RR),
    ROW_X3_FASM(VSQRTSS_RR, false, true, "vsqrtss", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VSQRTSD_RR, false, true, "vsqrtsd", AVX_SCALAR_3OP_RR),

    // ---- AVX float <-> int32 conversions --------------------------------
    // All 2-op YMM ; prephorm's probe picks up the 66/NP/F3 prefix
    // discriminator via vex_info's pp field. No FasmKind of their own.
    ROW_X1_FASM(VCVTPS2DQ_RR,  false, true, "vcvtps2dq",  AVX_2OP_RR),
    ROW_X1_FASM(VCVTDQ2PS_RR,  false, true, "vcvtdq2ps",  AVX_2OP_RR),
    ROW_X1_FASM(VCVTTPS2DQ_RR, false, true, "vcvttps2dq", AVX_2OP_RR),
    // Scalar XMM variant of VCVTDQ2PS. Same mnemonic ;
    // the resolver picks this row when the operands are XMM (L=0).
    ROW_X1_FASM(VCVTDQ2PS_XMM_RR, false, true, "vcvtdq2ps", AVX_2OP_RR_XMM),

    // ---- AVX rounding ---------------------------------------------------
    // 2 registers + imm8 mode. FasmKind AVX_2OP_RRI (probe
    // `<mn> ymm1, ymm0, 0`). The EVEX form is VRNDSCALEPS / PD (the same 0F3A opcode byte; its
    // imm8's low four bits are VROUND's, its high four a scale where VROUND reserves them: so the
    // op defines the low four alone, imm_defined_bits).
    { ROW_HEAD(VROUNDPS_RI, false, true), ROW_ASM_EVEX("vroundps", "vrndscaleps", AVX_2OP_RRI),
      .xmm_use_slots = 0b01, .imm_defined_bits = 4 },
    { ROW_HEAD(VROUNDPD_RI, false, true), ROW_ASM_EVEX("vroundpd", "vrndscalepd", AVX_2OP_RRI),
      .xmm_use_slots = 0b01, .imm_defined_bits = 4 },

    // ---- AVX variable blend ---------------------------------------------
    // 4 registers ; the 4th (mask) is encoded in the trailing imm8's
    // upper nibble via kMaskInImm4. Emit-time path in encode_row.cpp
    // synthesizes imm8 = (rs3.low4 << 4) when the flag is set. Pure: if-conversion's FP
    // select emits VBLENDVPD, and a blend whose result nobody reads is dead.
    // The mask (rs3) is an XMM read as well: without it, a post-allocation consumer of these
    // uses would take the mask's register for dead before the blend.
    ROW_XU_FASM(VBLENDVPS_RR, false, true, "vblendvps", AVX_BLENDV_RR, 0b111),
    ROW_XU_FASM(VBLENDVPD_RR, false, true, "vblendvpd", AVX_BLENDV_RR, 0b111),

    // ---- CVT r32 variants -----------------------------------------------
    // Same mnemonic as the r64 forms above ; the #asm mnemonic resolver
    // (type_checker.cpp) disambiguates by GPR operand width via the
    // Slot.width field. Encoding shape identical to the r64 forms
    // minus REX.W ; FasmKinds CVT_TO_FP_R32 / CVT_FROM_FP_R32
    // probe with eax/ecx/r9d.
    ROW_FASM(CVTSI2SS_R32_RR,   false, true, "cvtsi2ss",  CVT_TO_FP_R32),
    ROW_FASM(CVTSI2SD_R32_RR,   false, true, "cvtsi2sd",  CVT_TO_FP_R32),
    ROW_X1_FASM(CVTTSS2SI_R32_RR, false, true, "cvttss2si", CVT_FROM_FP_R32),
    ROW_X1_FASM(CVTTSD2SI_R32_RR, false, true, "cvttsd2si", CVT_FROM_FP_R32),
    ROW_X1_FASM(CVTSS2SI_R32_RR,  false, true, "cvtss2si",  CVT_FROM_FP_R32), // round per MXCSR
    ROW_X1_FASM(CVTSD2SI_R32_RR,  false, true, "cvtsd2si",  CVT_FROM_FP_R32),

    // ---- Scalar SSE round : ROUNDSS / ROUNDSD (SSE4.1) ------------------
    // Shape : `<mn> xd, xs1, imm8` -- reuses PALIGNR_RI FasmKind (same
    // "3-byte-opcode 66 0F 3A xx" family with imm8 trailing). imm8 low
    // bits pick the rounding mode :
    //   0 = round-to-nearest-even        3 = truncate (round toward zero)
    //   1 = round toward -inf (floor)    4-7 = MXCSR-current mode
    //   2 = round toward +inf (ceil)
    // Result stays in the low XMM lane ; upper lanes preserved from rs1
    // (the vvvv slot in the future AVX-encoded VROUNDSS variant ; the
    // SSE form here just uses xs1 as the input directly).
    ROW_X1_FASM(ROUNDSS_RRI, false, true, "roundss", PALIGNR_RI),   // pure: see ANDPD_RR's row
    ROW_X1_FASM(ROUNDSD_RRI, false, true, "roundsd", PALIGNR_RI),

    // ---- Scalar FMA ----------------------------------------------------
    // AVX_SCALAR_3OP_RR : VEX-encoded 3-operand scalar with
    // vvvv-carried src1. Same shape as VSQRTSS but with FMA semantic
    // (rd is RMW). Probe : `<mn> xmm1, xmm3, xmm0`.
    ROW_X3_FASM(VFMADD213SS_RR, true, false, "vfmadd213ss", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VFMADD213SD_RR, true, false, "vfmadd213sd", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VFMADD231SS_RR, true, false, "vfmadd231ss", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VFMADD231SD_RR, true, false, "vfmadd231sd", AVX_SCALAR_3OP_RR),
    // Memory-operand scalar FMA. Same mnemonic
    // as the RR forms above ; type checker picks this row when the
    // #asm operand list includes a MEM operand (rowIsMem+opsHaveMem).
    ROW_X3_FASM_RM_MEM(VFMADD213SS_RM_MEM, true, false, "vfmadd213ss", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFMADD213SD_RM_MEM, true, false, "vfmadd213sd", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFMADD231SS_RM_MEM, true, false, "vfmadd231ss", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFMADD231SD_RM_MEM, true, false, "vfmadd231sd", AVX_SCALAR_3OP_RM_MEM),
    // Scalar FMSUB. Same FasmKind ; different opcode
    // (AB/BB instead of A9/B9) picked up transparently by the probe.
    ROW_X3_FASM(VFMSUB213SS_RR, true, false, "vfmsub213ss", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VFMSUB213SD_RR, true, false, "vfmsub213sd", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VFMSUB231SS_RR, true, false, "vfmsub231ss", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VFMSUB231SD_RR, true, false, "vfmsub231sd", AVX_SCALAR_3OP_RR),

    // 3-op VEX scalar SSE add/sub/mul/div. Same AVX_SCALAR_3OP_RR
    // FasmKind ; prephorm's FASM probe discovers each mnemonic's specific
    // opcode bytes independently. Non-RMW (rd is pure-write).
    ROW_X3_FASM(VMULSS_RRR, false, true, "vmulss", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VMULSD_RRR, false, true, "vmulsd", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VADDSS_RRR, false, true, "vaddss", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VADDSD_RRR, false, true, "vaddsd", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VSUBSS_RRR, false, true, "vsubss", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VSUBSD_RRR, false, true, "vsubsd", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VDIVSS_RRR, false, true, "vdivss", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VDIVSD_RRR, false, true, "vdivsd", AVX_SCALAR_3OP_RR),

    // AVX packed FP bitwise + MAX/MIN, YMM (4x f64 / 8x f32).
    // 3-op non-RMW, AVX_3OP_RR FasmKind (same as VADDPD/VMULPD YMM). prephorm
    // picks up the PD (66 prefix) vs PS (no prefix) split from the FASM probe.
    ROW_X3_FASM(VANDPD_RR, false, true, "vandpd", AVX_3OP_RR),
    ROW_X3_FASM(VORPD_RR,  false, true, "vorpd",  AVX_3OP_RR),
    ROW_X3_FASM(VXORPD_RR, false, true, "vxorpd", AVX_3OP_RR),
    ROW_X3_FASM(VANDPS_RR, false, true, "vandps", AVX_3OP_RR),
    ROW_X3_FASM(VORPS_RR,  false, true, "vorps",  AVX_3OP_RR),
    ROW_X3_FASM(VXORPS_RR, false, true, "vxorps", AVX_3OP_RR),
    ROW_X3_FASM(VMAXPD_RR, false, true, "vmaxpd", AVX_3OP_RR),
    ROW_X3_FASM(VMINPD_RR, false, true, "vminpd", AVX_3OP_RR),
    ROW_X3_FASM(VMAXPS_RR, false, true, "vmaxps", AVX_3OP_RR),
    ROW_X3_FASM(VMINPS_RR, false, true, "vminps", AVX_3OP_RR),

    // PSADBW (SSE2 RMW 2-op) + VPSADBW (AVX2 3-op).
    // PSADBW is SSE_PD_RR shape (RMW, 66 prefix, 2-byte opcode 0F F6).
    // VPSADBW is AVX_3OP_RR (same as VPADDB YMM), non-RMW.
    ROW_X3_FASM(PSADBW_RR,  true, false, "psadbw",  SSE_PD_RR),
    ROW_X3_FASM(VPSADBW_RR, false, true, "vpsadbw", AVX_3OP_RR),

    // Asymmetric-width packed float/double conversions. Position-matched
    // to the enum entries at the tail of ir_ops.h so kInstrTable[i].op == i
    // holds.
    ROW_X1_FASM(VCVTPS2PD_RR, false, true, "vcvtps2pd", AVX_WIDEN_RR),
    ROW_X1_FASM(VCVTPD2PS_RR, false, true, "vcvtpd2ps", AVX_2OP_ASYM_XMM_YMM),
    ROW_X1_FASM(VCVTTPD2DQ_RR, false, true, "vcvttpd2dq", AVX_2OP_ASYM_XMM_YMM),

    // Packed move ops (6 families x 3 forms = 18 ops). Same shape as
    // MOVAPD/MOVAPS/VMOVAPD/VMOVAPS/VMOVUPD/VMOVUPS -- reuse the same
    // EncKinds. Prefix comes from the mnemonic (NP=movups, 66=movupd/movdqa,
    // F3=movdqu). AVX variants let the encoder auto-select VEX.L=0 (xmm)
    // vs L=1 (ymm) from the operand register class per FASM's probe.
    ROW_X1_FASM(MOVUPS_RR,     true, false, "movups",   SSE_NP_RR),
    ROW_FASM_LD(MOVUPS_RM,     false, false, "movups",   SSE_NP_MEM_LOAD),   // a load, as MOV_RM
    ROW_X1_FASM_ST(MOVUPS_MR,  true, false, "movups",   SSE_NP_MEM_STORE),
    ROW_X1_FASM(MOVUPD_RR,     true, false, "movupd",   SSE_PD_RR),
    ROW_FASM_LD(MOVUPD_RM,     false, false, "movupd",   SSE_PD_MEM_LOAD),   // a load, as MOV_RM
    ROW_X1_FASM_ST(MOVUPD_MR,  true, false, "movupd",   SSE_PD_MEM_STORE),
    ROW_X1_FASM(MOVDQA_RR,     true, false, "movdqa",   SSE_PD_RR),
    ROW_FASM_LD(MOVDQA_RM,     false, false, "movdqa",   SSE_PD_MEM_LOAD),   // a load, as MOV_RM
    ROW_X1_FASM_ST(MOVDQA_MR,  true, false, "movdqa",   SSE_PD_MEM_STORE),
    ROW_X1_FASM(MOVDQU_RR,     true, false, "movdqu",   SSE_SS_RR),
    ROW_FASM_LD(MOVDQU_RM,     false, false, "movdqu",   SSE_SS_MEM_LOAD),   // a load, as MOV_RM
    ROW_X1_FASM_ST(MOVDQU_MR,  true, false, "movdqu",   SSE_SS_MEM_STORE),
    ROW_X1_FASM_EVEX(VMOVDQA_RR, false, true, "vmovdqa", "vmovdqa64", AVX_2OP_RR),
    ROW_FASM_LD_EVEX(VMOVDQA_RM, false, false, "vmovdqa", "vmovdqa64", AVX_MEM_LOAD),   // a load, as MOV_RM
    ROW_X1_FASM_ST_EVEX(VMOVDQA_MR, true, false, "vmovdqa", "vmovdqa64", AVX_MEM_STORE),
    ROW_X1_FASM_EVEX(VMOVDQU_RR, false, true, "vmovdqu", "vmovdqu64", AVX_2OP_RR),
    ROW_FASM_LD_EVEX(VMOVDQU_RM, false, false, "vmovdqu", "vmovdqu64", AVX_MEM_LOAD),   // a load, as MOV_RM
    ROW_X1_FASM_ST_EVEX(VMOVDQU_MR, true, false, "vmovdqu", "vmovdqu64", AVX_MEM_STORE),

    // VPGATHER family. ROW_GATHER has ROW_X3_FASM_RM_MEM's
    // 3-op VEX vvvv-from-rs1 wiring, MemBasePos::Rs2, and a memory
    // operand ; the AVX_GATHER_RM_MEM EncKind's infer probes the VSIB
    // form and pulls the SIB index/scale bits per that layout.
    ROW_GATHER(VGATHERDPS_RM, "vgatherdps", AVX_GATHER_RM_MEM),
    ROW_GATHER(VGATHERDPD_RM, "vgatherdpd", AVX_GATHER_RM_MEM),
    ROW_GATHER(VGATHERQPD_RM, "vgatherqpd", AVX_GATHER_RM_MEM),

    // VEX 3-op scalar SSE with memory source (companion to the RRR forms
    // above). Same shape as VFMADD213SD_RM_MEM : rd = XMM def, rs1 =
    // XMM src (VEX.vvvv), rs2 = GPR base, rs3 = GPR index, disp + scale +
    // size. Not RMW (rd is pure-def): preserving rs1 is what lets the
    // rewrite pass that produces these ops (MOVAPD + <op>SD_RM_MEM ->
    // V<op>SD_RM_MEM) drop the rename.
    ROW_X3_FASM_RM_MEM(VMULSS_RM_MEM, false, false, "vmulss", AVX_SCALAR_3OP_RM_MEM),   // loads, as ADDSD_RM_MEM
    ROW_X3_FASM_RM_MEM(VMULSD_RM_MEM, false, false, "vmulsd", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VADDSS_RM_MEM, false, false, "vaddss", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VADDSD_RM_MEM, false, false, "vaddsd", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VSUBSS_RM_MEM, false, false, "vsubss", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VSUBSD_RM_MEM, false, false, "vsubsd", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VDIVSS_RM_MEM, false, false, "vdivss", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VDIVSD_RM_MEM, false, false, "vdivsd", AVX_SCALAR_3OP_RM_MEM),

    // Per-lane shifts by imm8, one op per lane; `size` is the vector width.
    ROW_X1_FASM(VPSLLW_RRI, false, true, "vpsllw", AVX_SHIFT_IMM_RRI),
    ROW_X1_FASM(VPSLLD_RRI, false, true, "vpslld", AVX_SHIFT_IMM_RRI),
    ROW_X1_FASM(VPSLLQ_RRI, false, true, "vpsllq", AVX_SHIFT_IMM_RRI),
    ROW_X1_FASM(VPSRLW_RRI, false, true, "vpsrlw", AVX_SHIFT_IMM_RRI),
    ROW_X1_FASM(VPSRLD_RRI, false, true, "vpsrld", AVX_SHIFT_IMM_RRI),
    ROW_X1_FASM(VPSRLQ_RRI, false, true, "vpsrlq", AVX_SHIFT_IMM_RRI),
    ROW_X1_FASM(VPSRAW_RRI, false, true, "vpsraw", AVX_SHIFT_IMM_RRI),
    ROW_X1_FASM(VPSRAD_RRI, false, true, "vpsrad", AVX_SHIFT_IMM_RRI),

    // AVX2 byte broadcast + YMM-source byte-mask extract. Enables a
    // Phorm-side AVX2 memchr / memmem inner loop. VPBROADCASTB reuses
    // AVX_BROADCAST_RR (probe `<mn> ymm1, xmm0` -- FASM's ymm/xmm shape
    // matches VBROADCASTSS's) ; VPMOVMSKB (r32, ymm) needs the
    // AVX_PMOVMSKB_YMM_R FasmKind because no other kind pairs a GPR
    // dest with a YMM source (SSE PMOVMSKB uses xmm).
    ROW_X1_FASM(VPBROADCASTB_RR,  false, true,  "vpbroadcastb", AVX_BROADCAST_RR),
    ROW_X1_FASM(VPMOVMSKB_YMM_RR, false, true,  "vpmovmskb",    AVX_PMOVMSKB_YMM_R),

    // AVX2 VZEROUPPER : zero-argument (C5 F8 77). RET_TRIVIAL captures
    // the fixed bytes ; zero operands means no ROW_* macro plumbing.
    // has_side_effects: it zeroes bits 128-255 of every ymm, which no operand
    // shows -- without the flag a no-def, no-use instruction reads as dead.
    { ROW_HEAD(VZEROUPPER, true, false), ROW_ASM("vzeroupper", RET_TRIVIAL) },

    // rep movsb : copy RCX bytes [RSI]->[RDI] (F3 A4). has_side_effects=true
    // (writes memory) ; zero explicit operands, so RET_TRIVIAL captures the
    // fixed 2 bytes and prephorm assembles "rep movsb". Emitted only by
    // lower_mem_copy post-regalloc ; the implicit RSI/RDI/RCX regs are set up
    // + saved/restored by the lowering. Declared here all the same, so what
    // reads the table for a written register (the emit-time clobber checks)
    // sees them.
    { ROW_HEAD(REP_MOVSB, true, false), .clobbers = kRepMovsMask, .implicit_uses = kRepMovsMask,
      ROW_ASM("rep movsb", RET_TRIVIAL) },

    // DIVMOD's expansion (see ir_ops.h). The fixed rows are RET_TRIVIAL, FASM-learned
    // from the literal text. Emit-time-only, so no IR pass reads their purity / flag fields;
    // #asm surfaces the sign extensions and (i)div (isAsmSurfaced) and reads the
    // flag defs and implicit GPRs.
    ROW_TRIVIAL_TEXT(CBW,          "cbw",           kRaxMask, kRaxMask),
    ROW_TRIVIAL_TEXT(CWD,          "cwd",           kRdxMask, kRaxMask),
    ROW_TRIVIAL_TEXT(CDQ,          "cdq",           kRdxMask, kRaxMask),
    ROW_TRIVIAL_TEXT(CQO,          "cqo",           kRdxMask, kRaxMask),
    ROW_TRIVIAL_TEXT(XOR_AH_AH,    "xor ah, ah",    kRaxMask, kRaxMask),
    ROW_TRIVIAL_TEXT(MOVZX_EAX_AH, "movzx eax, ah", kRaxMask, kRaxMask),
    // (i)div r: RDX:RAX / r -> quotient RAX, remainder RDX.
    ROW_FW_FASM_IMPLICIT(IDIV_R, true, false, "idiv", UNARY_BY_SIZE, kRaxRdxMask, kRaxRdxMask),
    ROW_FW_FASM_IMPLICIT(DIV_R,  true, false, "div",  UNARY_BY_SIZE, kRaxRdxMask, kRaxRdxMask),
    ROW_FASM_ST_FW(OR_MI, true, false, "or", MI_BY_SIZE_GROUP1, rflag::ALL),

    // Sized memory load WITH sub-quad extend : the memory-source sibling of
    // MOVX_RR, and like it (size, FLAG_SIGNED)-indexed (BY_SIZE_SIGNED): movzx /
    // movsx at 1 and 2 bytes, `mov r32` / movsxd at 4. There is no 8-byte cell;
    // a qword load is plain MOV_RM. Each cell names its own FASM mnemonic, so
    // the table's is a tag.
    ROW_FASM_LD(MOVX_RM, false, false, "movx", MEM_LOAD_EXTEND),

    // AVX2 VEX.256 byte shuffle : `vpshufb ymm, ymm, ymm`. Same AVX_3OP_RR
    // machinery as VPAND / VPCMPEQB (vvvv = rs1 table, rm = rs2 control) ;
    // prephorm infers the bytes from FASM. The Teddy nibble-table lookup.
    ROW_X3_FASM(VPSHUFB_RR, false, true, "vpshufb", AVX_3OP_RR),

    // AVX2 128->256 broadcast load : `vbroadcasti128 ymm, [mem]`. Mem-source
    // AVX_MEM_LOAD (base in rs1), same shape as VBROADCASTSS_RM ; loads 16B and
    // splats into both YMM lanes. prephorm infers the bytes from FASM.
    ROW_FASM_LD_EVEX(VBROADCASTI128_RM, false, false, "vbroadcasti128", "vbroadcasti32x4", AVX_MEM_LOAD),   // a load, as MOV_RM

    // bt [rd+disp], rs1 : bit-test a memory bit string, CF = tested bit.
    // Store-SHAPED (mem-first `bt [mem], reg`) NODEF flag writer : base in
    // rd, bit-index reg in rs1 -- the MOV_MR store family + is_no_def +
    // flags, with a no-byte FasmKind (BT has no 8-bit form ; only the
    // `bt [mem], reg` operand order assembles).
    ROW_FW_NODEF_FASM_ST(BT_MR, true, false, "bt", MEM_STORE_BY_SIZE_NO_BYTE,
                         (rflag::CF | rflag::SF | rflag::OF | rflag::PF)),

    // BLSR : reset lowest set bit. 2-op VEX GPR, dest in vvvv, src in r/m,
    // /1 group extension. Pure (rd = rs1 & (rs1-1)) ; W from instr.size.
    // Enum order : must follow BT_MR (kInstrTable is indexed by Op value).
    ROW_FASM_FW(BLSR_RR, false, true, "blsr", BMI_VEX_2OP_DIGIT_RR, rflag::ALL),
    // BZHI : BMI2, SHLX's operand layout (the index in vvvv). Must follow BLSR_RR.
    ROW_FASM_FW(BZHI_RR, false, true, "bzhi", BMI_VEX_3OP_RR, rflag::ALL),

    // AVX2 packed 256-bit compare/logic with a memory source -- load-fused
    // siblings of VPCMPEQB_RR / VPOR_RR (share their fasm mnemonic ; the
    // memory-form row is selected by resolveAsmMnemonic when a MEM operand is
    // present, keyed on the opshape `disp` flag). ROW_X3_FASM_RM_MEM gives
    // xmm_uses=0b01 (rs1 only ; rs2/rs3 are GPR mem base/index) +
    // MemBasePos::Rs2. Enum order : must follow BZHI_RR (kInstrTable is
    // indexed by Op value).
    // Loads, as ADDSD_RM_MEM: no side effect, not pure (the vector load fold
    // produces them).
    ROW_X3_FASM_RM_MEM(VPCMPEQB_RM_MEM, false, false, "vpcmpeqb", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM_EVEX(VPOR_RM_MEM, false, false, "vpor", "vporq", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VMASKMOVPD_RM,   false, false, "vmaskmovpd", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VMASKMOVPS_RM,   false, false, "vmaskmovps", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VPMASKMOVD_RM,   false, false, "vpmaskmovd", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VPMASKMOVQ_RM,   false, false, "vpmaskmovq", AVX_PACKED_3OP_RM_MEM),

    // ---- Memory-destination ALU + atomic RMW --------------------------------
    //
    // Same shape as MOV_MR (rd = mem base via MemBasePos::Rd, rs1 = source
    // register), so they reuse MEM_STORE_BY_SIZE -- whose inference is generic
    // over the mnemonic, which is why none of these needs prephorm work.
    //
    // has_side_effects = true: the destination is MEMORY, so these are never
    // dead even when nothing reads a register afterwards. pure = false for the
    // same reason.
    //
    // The ALU five write RFLAGS; xadd and cmpxchg do too (cmpxchg's ZF is the
    // success signal a compare-exchange loop branches on). xchg does NOT touch
    // flags -- it is a pure swap.
    //
    // Enum order : must follow VPOR_RM_MEM (kInstrTable is indexed by Op value).
    ROW_FASM_ST_FW(ADD_MR,  true, false, "add",  MEM_STORE_BY_SIZE, rflag::ALL),
    ROW_FASM_ST_FW(SUB_MR,  true, false, "sub",  MEM_STORE_BY_SIZE, rflag::ALL),
    ROW_FASM_ST_FW(AND_MR,  true, false, "and",  MEM_STORE_BY_SIZE, rflag::ALL),
    ROW_FASM_ST_FW(OR_MR,   true, false, "or",   MEM_STORE_BY_SIZE, rflag::ALL),
    ROW_FASM_ST_FW(XOR_MR,  true, false, "xor",  MEM_STORE_BY_SIZE, rflag::ALL),
    // xadd/cmpxchg WRITE rs1 as well as memory (xadd returns the old value in
    // rs1; cmpxchg loads the current value into RAX on failure), so rs1 is a
    // read-modify-write register operand, not a pure use.
    ROW_FASM_ST_FW(XADD_MR,    true, false, "xadd",    MEM_STORE_BY_SIZE, rflag::ALL),
    ROW_FASM_ST_FW(CMPXCHG_MR, true, false, "cmpxchg", MEM_STORE_BY_SIZE, rflag::ALL),
    ROW_FASM_ST(XCHG_MR,       true, false, "xchg",    MEM_STORE_BY_SIZE),

    // ---- Memory-destination IMMEDIATE ---------------------------------------
    // `<mn> <size> [base + idx*s + disp], imm`. No register source: ModR/M.reg
    // is a fixed /digit and the immediate trails the displacement. MemBasePos
    // is Rd, as for the _MR family above.
    //
    // MOV_MI stores to memory and does NOT touch flags -> ROW_FASM_ST (the
    // XCHG_MR shape).
    //
    // The two CMP forms are the reverse: they READ memory and their only
    // output is RFLAGS. Nothing is written -- not a register, not the memory
    // the address points at -- so both take the is_no_def store-shaped
    // flag-writer row, the same one BT_MR uses, with rflag::ALL.
    // CMP_MR (`cmp [mem], reg`, opcode 39) is the store-ORDER sibling of the
    // load-fused CMP_RM (`cmp reg, [mem]`, 3B). The order is not cosmetic:
    // `cmp a, b` sets flags from a-b, so resolving one to the other inverts
    // every signed branch that follows.
    //
    // Enum order : must follow XCHG_MR and precede MFENCE.
    ROW_FASM_ST(MOV_MI,        true, false, "mov",     MI_BY_SIZE),
    ROW_FW_NODEF_FASM_ST(CMP_MI, true, false, "cmp",   MI_BY_SIZE_GROUP1, rflag::ALL),
    ROW_FW_NODEF_FASM_ST(CMP_MR, true, false, "cmp",   MEM_STORE_BY_SIZE,  rflag::ALL),

    // ---- Fences -------------------------------------------------------------
    // No operands, fixed bytes (0F AE F0/E8/F8), learned from a probe by
    // RET_TRIVIAL (see ROW_FENCE).
    ROW_FENCE(MFENCE, "mfence"),
    ROW_FENCE(LFENCE, "lfence"),
    ROW_FENCE(SFENCE, "sfence"),

    // Memory-destination ALU with an immediate. ROW_FASM_ST_FW, NOT the no-def
    // form CMP_MI uses: these WRITE the memory they address as well as writing
    // flags, exactly like their ADD_MR / SUB_MR siblings above, so is_no_def
    // stays false. MI_BY_SIZE_GROUP1 supplies the 0x83 imm8 shortform.
    //
    // Enum order: must follow SFENCE and precede NUM_OPS. kInstrTable is
    // POSITION-indexed by Op value, so these rows sit last because the enum
    // entries do (prephorm FATAL-checks kInstrTable[i].op == i).
    ROW_FASM_ST_FW(ADD_MI,  true, false, "add",  MI_BY_SIZE_GROUP1, rflag::ALL),
    ROW_FASM_ST_FW(SUB_MI,  true, false, "sub",  MI_BY_SIZE_GROUP1, rflag::ALL),

    // Direct call (see ir_ops.h). Emit-time-only, so no pass reads its purity / clobber
    // fields; the call it encodes is the CALL_R the IR carried.
    ROW_NODEF_FASM(CALL_REL32, true, false, "call", CALL_REL32),

    // Register bit test (see ir_ops.h). Flag writer, no def; RR_SINGLE because only the
    // 64-bit form is emitted. Enum order: follows CALL_REL32, precedes NUM_OPS.
    ROW_FW_NODEF_FASM(BT_RR, true, false, "bt", RR_SINGLE),

    // rep stos{b,w,d,q} (see ir_ops.h): REP_MOVSB's shape -- has_side_effects (writes
    // memory), zero explicit operands, RET_TRIVIAL keeps the fixed 2-3 bytes prephorm
    // assembles from the text. Enum order: follows BT_RR, precedes NUM_OPS.
#define ROW_REP_STOS(OP, TEXT) \
    { ROW_HEAD(OP, true, false), .clobbers = kRepStosDefs, .implicit_uses = kRepStosUses, \
      ROW_ASM(TEXT, RET_TRIVIAL) }
    ROW_REP_STOS(REP_STOSB, "rep stosb"),
    ROW_REP_STOS(REP_STOSW, "rep stosw"),
    ROW_REP_STOS(REP_STOSD, "rep stosd"),
    ROW_REP_STOS(REP_STOSQ, "rep stosq"),
#undef ROW_REP_STOS

    // Vectorization: VEX forms, so AVX code never
    // issues legacy SSE. Width is `size` (VEX.L) where a ymm form exists.
    ROW_FASM(VMOVD_XR,            false, true,  "vmovd",        AVX_XMM_FROM_GPR),
    ROW_FASM(VMOVQ_XR,            false, true,  "vmovq",        AVX_XMM_FROM_GPR),
    ROW_X3_FASM(VPMINUB_RR,       false, true,  "vpminub",      AVX_3OP_RR),
    ROW_X3_FASM(VPMAXUB_RR,       false, true,  "vpmaxub",      AVX_3OP_RR),
    ROW_X3_FASM(VPSUBUSB_RR,      false, true,  "vpsubusb",     AVX_3OP_RR),
    ROW_X3_FASM(VUNPCKHPD_RR,     false, true,  "vunpckhpd",    AVX_3OP_RR),
    ROW_X3_FASM(VSHUFPS_RRRI,     false, true,  "vshufps",      AVX_3OP_RRI),
    ROW_X1_FASM(VEXTRACTF128_RRI, false, true,  "vextractf128", AVX_EXTRACT_RRI),
    ROW_FASM_LD(VMOVSD_RM,        false, false, "vmovsd",       AVX_SCALAR_MEM_LOAD),   // load : rs1=GPR base
    ROW_X1_FASM_ST(VMOVSD_MR,     true,  false, "vmovsd",       AVX_SCALAR_MEM_STORE),  // store: rs1=XMM, rd=base
    ROW_FASM_LD(VMOVSS_RM,        false, false, "vmovss",       AVX_SCALAR_MEM_LOAD),
    ROW_X1_FASM_ST(VMOVSS_MR,     true,  false, "vmovss",       AVX_SCALAR_MEM_STORE),
    ROW_X_MASK_ST(VMASKMOVPD_MR,  "vmaskmovpd"),
    ROW_X_MASK_ST(VMASKMOVPS_MR,  "vmaskmovps"),
    ROW_X_MASK_ST(VPMASKMOVD_MR,  "vpmaskmovd"),
    ROW_X_MASK_ST(VPMASKMOVQ_MR,  "vpmaskmovq"),
    ROW_X3_FASM(VCMPSD_RRRI,      false, true,  "vcmpsd",       AVX_SCALAR_3OP_RRI),
    ROW_X3_FASM(VCMPSS_RRRI,      false, true,  "vcmpss",       AVX_SCALAR_3OP_RRI),
    ROW_X3_FASM(VCMPPD_RRRI,      false, true,  "vcmppd",       AVX_3OP_RRI),
    ROW_X3_FASM(VCMPPS_RRRI,      false, true,  "vcmpps",       AVX_3OP_RRI),
    ROW_X1_FASM_RM(ADDSS_RM,      false, false, "addss",        SSE_SS_MEM_LOAD),
    ROW_X1_FASM_RM(SUBSS_RM,      false, false, "subss",        SSE_SS_MEM_LOAD),
    ROW_X1_FASM_RM(MULSS_RM,      false, false, "mulss",        SSE_SS_MEM_LOAD),
    ROW_X1_FASM_RM(DIVSS_RM,      false, false, "divss",        SSE_SS_MEM_LOAD),

    // Fused multiply-add pseudos: three XMM sources (rs1 + rs2 + rs3), no encoding of
    // their own -- emit2AddrConvert lowers them to VFMADD/VFMSUB 231 or 213.
    ROW_X_PSEUDO(FMA_SD_RRR, 0b111),
    ROW_X_PSEUDO(FMA_SS_RRR, 0b111),
    ROW_X_PSEUDO(FMS_SD_RRR, 0b111),
    ROW_X_PSEUDO(FMS_SS_RRR, 0b111),

    // Fused multiply-add with a pool constant: the VEX memory row read RIP-relative
    // through the constant-pool emit path (ADDSD_RM's), then the pseudos.
    ROW_X_FASM_RM_MEM(VFMADD213SD_RC, false, false, "vfmadd213sd", AVX_SCALAR_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VFMADD213SS_RC, false, false, "vfmadd213ss", AVX_SCALAR_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VFMADD231SD_RC, false, false, "vfmadd231sd", AVX_SCALAR_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VFMADD231SS_RC, false, false, "vfmadd231ss", AVX_SCALAR_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_PSEUDO(FMA_SD_RCA, 0b110),
    ROW_X_PSEUDO(FMA_SS_RCA, 0b110),
    ROW_X_PSEUDO(FMA_SD_RCM, 0b011),
    ROW_X_PSEUDO(FMA_SS_RCM, 0b011),
    ROW_X3_FASM_RM_MEM(VFMSUB213SS_RM_MEM, true, false, "vfmsub213ss", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFMSUB213SD_RM_MEM, true, false, "vfmsub213sd", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFMSUB231SS_RM_MEM, true, false, "vfmsub231ss", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFMSUB231SD_RM_MEM, true, false, "vfmsub231sd", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM(VFMSUB213PS_RR, true, false, "vfmsub213ps", AVX_3OP_RR),
    ROW_X3_FASM(VFMSUB213PD_RR, true, false, "vfmsub213pd", AVX_3OP_RR),
    ROW_X3_FASM(VFMSUB231PS_RR, true, false, "vfmsub231ps", AVX_3OP_RR),
    ROW_X3_FASM(VFMSUB231PD_RR, true, false, "vfmsub231pd", AVX_3OP_RR),
    ROW_X3_FASM(VFNMADD231PS_RR, true, false, "vfnmadd231ps", AVX_3OP_RR),
    ROW_X3_FASM(VFNMADD231PD_RR, true, false, "vfnmadd231pd", AVX_3OP_RR),
    ROW_X_PSEUDO(FMA_PD_RRR, 0b111),
    ROW_X_PSEUDO(FMA_PS_RRR, 0b111),
    ROW_X_PSEUDO(FMS_PD_RRR, 0b111),
    ROW_X_PSEUDO(FMS_PS_RRR, 0b111),
    ROW_X3_FASM_RM_MEM(VFMADD213PD_RM_MEM, true, false, "vfmadd213pd", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFMADD213PS_RM_MEM, true, false, "vfmadd213ps", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFMADD231PD_RM_MEM, true, false, "vfmadd231pd", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFMADD231PS_RM_MEM, true, false, "vfmadd231ps", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFMSUB213PD_RM_MEM, true, false, "vfmsub213pd", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFMSUB213PS_RM_MEM, true, false, "vfmsub213ps", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFMSUB231PD_RM_MEM, true, false, "vfmsub231pd", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFMSUB231PS_RM_MEM, true, false, "vfmsub231ps", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFNMADD231PD_RM_MEM, true, false, "vfnmadd231pd", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFNMADD231PS_RM_MEM, true, false, "vfnmadd231ps", AVX_PACKED_3OP_RM_MEM),
    ROW_FASM_LD(VPMOVZXBD_RM, false, false, "vpmovzxbd", AVX_MEM_LOAD),   // a load, as MOV_RM
    ROW_FASM_LD(VPMOVSXBD_RM, false, false, "vpmovsxbd", AVX_MEM_LOAD),
    ROW_FASM_LD(VPMOVZXDQ_RM, false, false, "vpmovzxdq", AVX_MEM_LOAD),
    ROW_FASM_LD(VPMOVSXDQ_RM, false, false, "vpmovsxdq", AVX_MEM_LOAD),
    ROW_FASM_LD(VCVTDQ2PD_RM, false, false, "vcvtdq2pd", AVX_MEM_LOAD),
    ROW_X1_FASM(VPMOVZXDQ_RR, false, true, "vpmovzxdq", AVX_WIDEN_RR),
    ROW_X1_FASM(VPMOVSXDQ_RR, false, true, "vpmovsxdq", AVX_WIDEN_RR),
    ROW_X3_FASM(VUNPCKLPD_RR, false, true, "vunpcklpd", AVX_3OP_RR),
    ROW_X1_FASM(VPERMPD_RRI,  false, true, "vpermpd",   AVX_2OP_RRI),
    ROW_X3_FASM(VPMULUDQ_RR,  false, true, "vpmuludq",  AVX_3OP_RR),
    ROW_X3_FASM(VPMULDQ_RR,   false, true, "vpmuldq",   AVX_3OP_RR),
    ROW_X1_FASM(VCVTDQ2PD_RR, false, true, "vcvtdq2pd", AVX_WIDEN_RR),
    ROW_X3_FASM(VPMAXSD_RR,   false, true, "vpmaxsd",   AVX_3OP_RR),
    ROW_X3_FASM(VPMINSD_RR,   false, true, "vpminsd",   AVX_3OP_RR),
    ROW_X3_FASM(VPMAXUD_RR,   false, true, "vpmaxud",   AVX_3OP_RR),
    ROW_X3_FASM(VPMINUD_RR,   false, true, "vpminud",   AVX_3OP_RR),
    ROW_X3_FASM(VPMAXSQ_RR,   false, true, "vpmaxsq",   EVEX_3OP_RR),
    ROW_X3_FASM(VPMINSQ_RR,   false, true, "vpminsq",   EVEX_3OP_RR),
    ROW_X3_FASM(VPMAXUQ_RR,   false, true, "vpmaxuq",   EVEX_3OP_RR),
    ROW_X3_FASM(VPMINUQ_RR,   false, true, "vpminuq",   EVEX_3OP_RR),
    ROW_X1_FASM(VPABSD_RR,    false, true, "vpabsd",    AVX_2OP_RR),
    ROW_X_PSEUDO(VPMULQ_RR, 0b11),   // lowered before allocation (Ssa::LowerVecMulQ)
    ROW_GATHER(VPGATHERDD_RM, "vpgatherdd", AVX_GATHER_RM_MEM),
    ROW_X3_FASM(VPBLENDD_RRRI, false, true, "vpblendd", AVX_3OP_RRI),
    // A GPR swap. Codegen emits it only where a copy cycle has neither a free register
    // nor a memory break (CopyEliminationSsa's post-pipeline run): as a general cycle
    // break it measured neutral against a stack-slot break on regex_bench, and V8 removed it from its swap moves after a >20% hot-loop regression ("xchg
    // stalls the pipeline" on Intel; 3 uops where a mov is 1, often eliminated). It
    // writes BOTH operands, so it carries side effects: nothing may judge it dead
    // because one of its two results looks unread.
    ROW_FASM(XCHG_RR,         true, false, "xchg", XCHG_RR_64),
    // The sign pair of the SETcc rows above, for #asm (a reference compiler's `sets`).
    ROW_FU_FASM(SETS_R,     false, false, "sets",  SETCC, rflag::SF),
    ROW_FU_FASM(SETNS_R,    false, false, "setns", SETCC, rflag::SF),
    // The VEX twins of MOVD_RX / MOVQ_RX: lane 0 into a GPR where the upper halves may be
    // dirty, without the legacy-SSE transition.
    ROW_X1_FASM(VMOVD_RX,   false, true,  "vmovd", AVX_GPR_FROM_XMM),
    ROW_X1_FASM(VMOVQ_RX,   false, true,  "vmovq", AVX_GPR_FROM_XMM),
    // The VEX twins of the scalar converts, for the same reason. rs1 (vvvv) of the
    // int -> fp and fp -> fp forms supplies the upper lanes.
    ROW_X1_FASM(VCVTSI2SD_RR,      false, true, "vcvtsi2sd",  AVX_CVT_TO_FP),
    ROW_X1_FASM(VCVTSI2SS_RR,      false, true, "vcvtsi2ss",  AVX_CVT_TO_FP),
    ROW_X1_FASM(VCVTSI2SD_R32_RR,  false, true, "vcvtsi2sd",  AVX_CVT_TO_FP_R32),
    ROW_X1_FASM(VCVTSI2SS_R32_RR,  false, true, "vcvtsi2ss",  AVX_CVT_TO_FP_R32),
    ROW_X1_FASM(VCVTTSD2SI_RR,     false, true, "vcvttsd2si", AVX_CVT_FROM_FP),
    ROW_X1_FASM(VCVTSD2SI_RR,      false, true, "vcvtsd2si",  AVX_CVT_FROM_FP),   // round per MXCSR
    ROW_X1_FASM(VCVTTSS2SI_RR,     false, true, "vcvttss2si", AVX_CVT_FROM_FP),
    ROW_X1_FASM(VCVTSS2SI_RR,      false, true, "vcvtss2si",  AVX_CVT_FROM_FP),   // round per MXCSR
    ROW_X1_FASM(VCVTTSD2SI_R32_RR, false, true, "vcvttsd2si", AVX_CVT_FROM_FP_R32),
    ROW_X1_FASM(VCVTSD2SI_R32_RR,  false, true, "vcvtsd2si",  AVX_CVT_FROM_FP_R32),
    ROW_X1_FASM(VCVTTSS2SI_R32_RR, false, true, "vcvttss2si", AVX_CVT_FROM_FP_R32),
    ROW_X1_FASM(VCVTSS2SI_R32_RR,  false, true, "vcvtss2si",  AVX_CVT_FROM_FP_R32),
    ROW_X3_FASM(VCVTSD2SS_RR,      false, true, "vcvtsd2ss",  AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VCVTSS2SD_RR,      false, true, "vcvtss2sd",  AVX_SCALAR_3OP_RR),
    // The compares, 2-operand after emit_prepare's shift (rd <- rs1, rs1 <- rs2).
    ROW_X3_FW_NODEF_FASM(VUCOMISD_RR, true, false, "vucomisd", AVX_2OP_RR_XMM),
    ROW_X3_FW_NODEF_FASM(VUCOMISS_RR, true, false, "vucomiss", AVX_2OP_RR_XMM),
    // The zero idiom, xmm-use mask 0 as XORPS_RR's: rs1 and rs2 name rd for the encoding
    // only, so a register undefined before it is not read.
    ROW_FASM(VXORPS_ZERO_RR, true, false, "vxorps", AVX_3OP_RR),
    ROW_X1_FASM(VPBROADCASTD_RR,  false, true,  "vpbroadcastd", AVX_BROADCAST_RR),
    ROW_X1_FASM(VEXTRACTI128_RRI, false, true,  "vextracti128", AVX_EXTRACT_RRI),
    ROW_X1_FASM(VEXTRACTI64X4_RRI, false, true, "vextracti64x4", EVEX_EXTRACT_256_RRI),
    ROW_X1_FASM(VEXTRACTF64X4_RRI, false, true, "vextractf64x4", EVEX_EXTRACT_256_RRI),
    ROW_X3_FASM(VINSERTF64X4_RRRI, false, true, "vinsertf64x4", EVEX_INSERT_256_RRI),
    ROW_X1_FASM(VPSRAQ_RRI, false, true, "vpsraq", EVEX_SHIFT_IMM_RRI),
    ROW_X3_FASM(VPERMT2PD_RR, true, false, "vpermt2pd", EVEX_3OP_RR),   // RMW: rd the first table
    ROW_X3_FASM(VPERMT2PS_RR, true, false, "vpermt2ps", EVEX_3OP_RR),
    ROW_X3_FASM(VPERMI2PD_RR, true, false, "vpermi2pd", EVEX_3OP_RR),   // RMW: rd the index
    ROW_X3_FASM(VPERMI2PS_RR, true, false, "vpermi2ps", EVEX_3OP_RR),
    ROW_X_PSEUDO(PERMT2_PD_RRR, 0b111),
    ROW_X_PSEUDO(PERMT2_PS_RRR, 0b111),
    ROW_FASM(KMOVQ_KR, false, true, "kmovq", KMASK_FROM_GPR),
    ROW_FASM(KMOVQ_RK, false, true, "kmovq", GPR_FROM_KMASK),
    ROW_FASM(KMOVQ_KK, false, true, "kmovq", KMASK_RR),
    ROW_FASM_LD(KMOVQ_KM, false, false, "kmovq", KMASK_MEM_LOAD),   // load : rs1 = base
    ROW_FASM_ST(KMOVQ_MK, true, false, "kmovq", KMASK_MEM_STORE),   // store: rs1 = k, rd = base
    ROW_FASM(KANDQ_KKK,  false, true, "kandq",  KMASK_3OP),
    ROW_FASM(KANDNQ_KKK, false, true, "kandnq", KMASK_3OP),
    ROW_FASM(KORQ_KKK,   false, true, "korq",   KMASK_3OP),
    ROW_FASM(KXORQ_KKK,  false, true, "kxorq",  KMASK_3OP),
    ROW_FASM(KNOTQ_KK,   false, true, "knotq",  KMASK_RR),
    ROW_FASM(KSHIFTRQ_KKI, false, true, "kshiftrq", KMASK_RRI),
    ROW_FASM(KSHIFTLQ_KKI, false, true, "kshiftlq", KMASK_RRI),
    ROW_FW_NODEF_FASM(KORTESTB_KK, true, false, "kortestb", KMASK_TEST_RR),
    ROW_FW_NODEF_FASM(KORTESTW_KK, true, false, "kortestw", KMASK_TEST_RR),
    ROW_X3_FASM(VPCMPQ_KRRI,  false, true, "vpcmpq",  EVEX_CMP_K_RRI),
    ROW_X3_FASM(VPCMPUQ_KRRI, false, true, "vpcmpuq", EVEX_CMP_K_RRI),
    ROW_X3_FASM(VPCMPD_KRRI,  false, true, "vpcmpd",  EVEX_CMP_K_RRI),
    ROW_X3_FASM(VPCMPUD_KRRI, false, true, "vpcmpud", EVEX_CMP_K_RRI),
    ROW_X3_FASM(VPCMPB_KRRI,  false, true, "vpcmpb",  EVEX_CMP_K_RRI),
    ROW_X3_FASM(VPCMPUB_KRRI, false, true, "vpcmpub", EVEX_CMP_K_RRI),
    ROW_X3_FASM_RM_MEM(VPCMPQ_KRMI,  false, false, "vpcmpq",  EVEX_CMP_K_RMI),
    ROW_X3_FASM_RM_MEM(VPCMPUQ_KRMI, false, false, "vpcmpuq", EVEX_CMP_K_RMI),
    ROW_X3_FASM_RM_MEM(VPCMPD_KRMI,  false, false, "vpcmpd",  EVEX_CMP_K_RMI),
    ROW_X3_FASM_RM_MEM(VPCMPUD_KRMI, false, false, "vpcmpud", EVEX_CMP_K_RMI),
    ROW_X3_FASM_RM_MEM(VPCMPB_KRMI,  false, false, "vpcmpb",  EVEX_CMP_K_RMI),
    ROW_X3_FASM_RM_MEM(VPCMPUB_KRMI, false, false, "vpcmpub", EVEX_CMP_K_RMI),
    ROW_X3_FASM_RM_MEM(VCMPPD_KRMI,  false, false, "vcmppd",  EVEX_CMP_K_RMI),
    ROW_X3_FASM_RM_MEM(VCMPPS_KRMI,  false, false, "vcmpps",  EVEX_CMP_K_RMI),
    ROW_X3_FASM(VCMPPD_KRRI,  false, true, "vcmppd",  EVEX_CMP_K_RRI),
    ROW_X3_FASM(VCMPPS_KRRI,  false, true, "vcmpps",  EVEX_CMP_K_RRI),
    ROW_X3_FASM(VBLENDMPD_RR, false, true, "vblendmpd", EVEX_3OP_RR),
    ROW_X3_FASM(VBLENDMPS_RR, false, true, "vblendmps", EVEX_3OP_RR),
    ROW_X3_FASM(VPBLENDMQ_RR, false, true, "vpblendmq", EVEX_3OP_RR),
    ROW_X3_FASM(VPBLENDMD_RR, false, true, "vpblendmd", EVEX_3OP_RR),
    ROW_FASM(VPMOVM2Q_RK, false, true, "vpmovm2q", EVEX_VEC_FROM_K),
    ROW_FASM(VPMOVM2D_RK, false, true, "vpmovm2d", EVEX_VEC_FROM_K),
    ROW_FASM_LD_EVEX(VMOVDQU8_RM, false, false, "vmovdqu", "vmovdqu8", AVX_MEM_LOAD),
    ROW_X1_FASM_ST_EVEX(VMOVDQU8_MR, true, false, "vmovdqu", "vmovdqu8", AVX_MEM_STORE),
    ROW_GATHER(VGATHERDPS_K, "vgatherdps", EVEX_GATHER),
    ROW_GATHER(VGATHERDPD_K, "vgatherdpd", EVEX_GATHER_HALF_INDEX),
    ROW_GATHER(VGATHERQPD_K, "vgatherqpd", EVEX_GATHER),
    ROW_GATHER(VPGATHERDD_K, "vpgatherdd", EVEX_GATHER),
    ROW_X1_FASM(VPSHUFD_RI,       false, true,  "vpshufd",      AVX_2OP_RRI),
    ROW_FASM_LD(VCVTTSD2SI_RM,    false, false, "vcvttsd2si",   AVX_CVT_FROM_FP_MEM),   // a load
    ROW_X3_FASM(VUNPCKLPS_RR,     false, true,  "vunpcklps",    AVX_3OP_RR),
    ROW_X3_FASM(VUNPCKHPS_RR,     false, true,  "vunpckhps",    AVX_3OP_RR),
    ROW_X3_FASM(VPERMD_RR,        false, true,  "vpermd",       AVX_3OP_RR),   // VEX.256 only
    ROW_X3_FASM(VINSERTF128_RRRI, false, true,  "vinsertf128",  AVX_INSERT_RRI),
    // The pool-constant forms' VEX twins, encoded as the VFMADD..._RC rows are.
    ROW_X_FASM_RM_MEM(VADDSD_RC, false, false, "vaddsd", AVX_SCALAR_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VSUBSD_RC, false, false, "vsubsd", AVX_SCALAR_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VMULSD_RC, false, false, "vmulsd", AVX_SCALAR_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VDIVSD_RC, false, false, "vdivsd", AVX_SCALAR_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VADDSS_RC, false, false, "vaddss", AVX_SCALAR_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VSUBSS_RC, false, false, "vsubss", AVX_SCALAR_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VMULSS_RC, false, false, "vmulss", AVX_SCALAR_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VDIVSS_RC, false, false, "vdivss", AVX_SCALAR_3OP_RM_MEM, SSE_RM_FP_CONST),
    // The cross-lane byte shift (#asm only): vperm2i128 pairs the previous chunk's high half
    // with this one's low half, and vpalignr shifts bytes in across both lanes.
    ROW_X3_FASM(VPALIGNR_RRRI,   false, true, "vpalignr",   AVX_3OP_RRI),
    ROW_X3_FASM(VPERM2I128_RRRI, false, true, "vperm2i128", AVX_3OP_RRI),
    // The VEX scalar max / min: the VADDSD_RRR family's shape.
    ROW_X3_FASM(VMAXSD_RRR, false, true, "vmaxsd", AVX_SCALAR_3OP_RR),   // pure: VMOVAPD_RR's note
    ROW_X3_FASM(VMINSD_RRR, false, true, "vminsd", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VMAXSS_RRR, false, true, "vmaxss", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VMINSS_RRR, false, true, "vminss", AVX_SCALAR_3OP_RR),
    // The VEX scalar round: VCMPSD_RRRI's shape (three xmm and an imm8).
    ROW_X3_FASM(VROUNDSD_RRRI, false, true, "vroundsd", AVX_SCALAR_3OP_RRI),
    ROW_X3_FASM(VROUNDSS_RRRI, false, true, "vroundss", AVX_SCALAR_3OP_RRI),
    // The broadcast of a pool constant: VBROADCASTSD_RM's row with a RIP operand on the FP
    // constant pool (SSE_RM_FP_CONST). Pure, unlike a load: the pool is never written.
    ROW_FASM_LD_SE(VBROADCASTSD_RC, false, true, "vbroadcastsd", AVX_MEM_LOAD, SSE_RM_FP_CONST),
    ROW_FASM_LD_SE(VBROADCASTSS_RC, false, true, "vbroadcastss", AVX_MEM_LOAD, SSE_RM_FP_CONST),
    // A scalar pool constant: VMOVSD_RM's row with the pool's RIP operand. Pure, as above.
    ROW_FASM_LD_SE(VMOVSD_RC, false, true, "vmovsd", AVX_SCALAR_MEM_LOAD, SSE_RM_FP_CONST),
    ROW_FASM_LD_SE(VMOVSS_RC, false, true, "vmovss", AVX_SCALAR_MEM_LOAD, SSE_RM_FP_CONST),
    // A packed op on a pool vector: the packed memory row read RIP-relative through the
    // constant-pool emit path, at the vector pool's 32-byte entries. Pure: the pool is never
    // written (VBROADCASTSD_RC's note).
    ROW_X_FASM_RM_MEM(VADDPD_RC, false, true, "vaddpd", AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VSUBPD_RC, false, true, "vsubpd", AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VMULPD_RC, false, true, "vmulpd", AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),
    // The bitwise three carry their EVEX names (vpandq / vporq / vpxorq), as their register
    // forms do: without them a folded pool operand (foldPoolBroadcasts, after the spiller) held
    // the op's registers below 16, a seat the spiller had not budgeted (options at v4/256).
    ROW_X_FASM_RM_MEM_A(VPAND_RC, false, true, ROW_ASM_EVEX("vpand", "vpandq", AVX_PACKED_3OP_RM_MEM), SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM_A(VPOR_RC,  false, true, ROW_ASM_EVEX("vpor",  "vporq",  AVX_PACKED_3OP_RM_MEM), SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM_A(VPXOR_RC, false, true, ROW_ASM_EVEX("vpxor", "vpxorq", AVX_PACKED_3OP_RM_MEM), SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VPADDQ_RC, false, true, "vpaddq", AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VPSUBQ_RC, false, true, "vpsubq", AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_PSEUDO(FMA_PD_RCA, 0b110),
    ROW_X_PSEUDO(FMA_PD_RCM, 0b011),
    ROW_X_FASM_RM_MEM(VFMADD213PD_RC, false, true, "vfmadd213pd", AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VFMADD231PD_RC, false, true, "vfmadd231pd", AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),
    // The packed register ops with a memory source: VPOR_RM_MEM's row (loads, not pure).
    ROW_X3_FASM_RM_MEM(VADDPD_RM_MEM,   false, false, "vaddpd",   AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VSUBPD_RM_MEM,   false, false, "vsubpd",   AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VMULPD_RM_MEM,   false, false, "vmulpd",   AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VADDPS_RM_MEM,   false, false, "vaddps",   AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VSUBPS_RM_MEM,   false, false, "vsubps",   AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VMULPS_RM_MEM,   false, false, "vmulps",   AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM_EVEX(VPAND_RM_MEM, false, false, "vpand", "vpandq", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM_EVEX(VPXOR_RM_MEM, false, false, "vpxor", "vpxorq", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VPADDQ_RM_MEM,   false, false, "vpaddq",   AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VPSUBQ_RM_MEM,   false, false, "vpsubq",   AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VPCMPGTQ_RM_MEM, false, false, "vpcmpgtq", AVX_PACKED_3OP_RM_MEM),
    // A flag-only compare of two ymm: VUCOMISD_RR's no-def row at the ymm-probed 2-op kind.
    ROW_X3_FW_NODEF_FASM(VPTEST_RR, true, false, "vptest", AVX_2OP_RR),
    // The third packed FMA order with a memory source: VFMADD213PD_RM_MEM's row.
    ROW_X3_FASM_RM_MEM(VFMADD132PD_RM_MEM, true, false, "vfmadd132pd", AVX_PACKED_3OP_RM_MEM),
    // VPEXTRQ: VMOVQ_RX's row with an imm8. The two loads: memory rows, not pure.
    ROW_X1_FASM(VPEXTRQ_RRI, false, true, "vpextrq", AVX_GPR_FROM_XMM_RI),
    ROW_X3_FASM_RM_MEM(VINSERTF128_RM_MEM, false, false, "vinsertf128", AVX_INSERT_RM_MEM_I),
    ROW_X3_FASM_RM_MEM(VMOVHPD_RM_MEM, false, false, "vmovhpd", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VPERMD_RM_MEM, false, false, "vpermd", AVX_PACKED_3OP_RM_MEM_YMM),
    // The f32 / dword pool-operand ops: VADDPD_RC's rows.
    ROW_X_FASM_RM_MEM(VADDPS_RC,   false, true, "vaddps",   AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VSUBPS_RC,   false, true, "vsubps",   AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VMULPS_RC,   false, true, "vmulps",   AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VPADDD_RC,   false, true, "vpaddd",   AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VPSUBD_RC,   false, true, "vpsubd",   AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VPCMPGTD_RC, false, true, "vpcmpgtd", AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_PSEUDO(FMA_PS_RCA, 0b110),
    ROW_X_PSEUDO(FMA_PS_RCM, 0b011),
    ROW_X_FASM_RM_MEM(VFMADD213PS_RC, false, true, "vfmadd213ps", AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),
    ROW_X_FASM_RM_MEM(VFMADD231PS_RC, false, true, "vfmadd231ps", AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),
    // Fused negated multiply-add: the pseudos, then the VFNMADD forms they lower to (the
    // FMSUB rows' FasmKinds; the probe learns each opcode).
    ROW_X_PSEUDO(FNMA_SD_RRR, 0b111),
    ROW_X_PSEUDO(FNMA_SS_RRR, 0b111),
    ROW_X_PSEUDO(FNMA_PD_RRR, 0b111),
    ROW_X_PSEUDO(FNMA_PS_RRR, 0b111),
    ROW_X3_FASM(VFNMADD213SS_RR, true, false, "vfnmadd213ss", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VFNMADD213SD_RR, true, false, "vfnmadd213sd", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VFNMADD231SS_RR, true, false, "vfnmadd231ss", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VFNMADD231SD_RR, true, false, "vfnmadd231sd", AVX_SCALAR_3OP_RR),
    ROW_X3_FASM(VFNMADD213PS_RR, true, false, "vfnmadd213ps", AVX_3OP_RR),
    ROW_X3_FASM(VFNMADD213PD_RR, true, false, "vfnmadd213pd", AVX_3OP_RR),
    ROW_X3_FASM_RM_MEM(VFNMADD213SS_RM_MEM, true, false, "vfnmadd213ss", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFNMADD213SD_RM_MEM, true, false, "vfnmadd213sd", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFNMADD231SS_RM_MEM, true, false, "vfnmadd231ss", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFNMADD231SD_RM_MEM, true, false, "vfnmadd231sd", AVX_SCALAR_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFNMADD213PD_RM_MEM, true, false, "vfnmadd213pd", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM_RM_MEM(VFNMADD213PS_RM_MEM, true, false, "vfnmadd213ps", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM(VPERM2F128_RRRI, false, true, "vperm2f128", AVX_3OP_RRI),
    ROW_MULH_FW(SMULH_RR),
    ROW_MULH_FW(UMULH_RR),
    // (i)mul r: RDX:RAX = RAX * r. Emit-time-only, the high multiply's piece.
    ROW_FW_FASM_IMPLICIT(IMUL_R, true, false, "imul", UNARY_BY_SIZE, kRaxRdxMask, kRaxMask),
    ROW_FW_FASM_IMPLICIT(MUL_R,  true, false, "mul",  UNARY_BY_SIZE, kRaxRdxMask, kRaxMask),
    // The half-width extending byte loads of a double-lane conversion (m32 -> 4 x i32 at 16 bytes,
    // m64 -> 8 x i32 at 32 at a 512-bit width): packed loads, their length the size.
    ROW_FASM_LD(VPMOVZXBD_X_RM, false, false, "vpmovzxbd", AVX_MEM_LOAD),
    ROW_FASM_LD(VPMOVSXBD_X_RM, false, false, "vpmovsxbd", AVX_MEM_LOAD),
    ROW_FASM_LD(VPMOVZXBQ_RM, false, false, "vpmovzxbq", AVX_MEM_LOAD),
    ROW_FASM_LD(VPMOVSXBQ_RM, false, false, "vpmovsxbq", AVX_MEM_LOAD),
    ROW_FASM_LD(VPMOVZXWD_RM, false, false, "vpmovzxwd", AVX_MEM_LOAD),
    ROW_FASM_LD(VPMOVSXWD_RM, false, false, "vpmovsxwd", AVX_MEM_LOAD),
    ROW_FASM_LD(VPMOVZXWQ_RM, false, false, "vpmovzxwq", AVX_MEM_LOAD),
    ROW_FASM_LD(VPMOVSXWQ_RM, false, false, "vpmovsxwq", AVX_MEM_LOAD),

    // VFMADD213SD_RM_MEM's row in the 132 order; VMOVDDUP the 2-op register form (VMOVAPD_RR's).
    ROW_X3_FASM_RM_MEM(VFMADD132SD_RM_MEM, true, false, "vfmadd132sd", AVX_SCALAR_3OP_RM_MEM),
    ROW_X1_FASM(VMOVDDUP_RR, false, true, "vmovddup", AVX_2OP_RR),

    // The byte selects: VBLENDVPS's and VPBLENDMD's rows at byte lanes.
    ROW_XU_FASM(VPBLENDVB_RR, false, true, "vpblendvb", AVX_BLENDV_RR, 0b111),
    ROW_X3_FASM(VPBLENDMB_RR, false, true, "vpblendmb", EVEX_3OP_RR),

    // A zmm's 128-bit lanes: VEXTRACTF128 / VINSERTF128 one size up, as the 64X4 pair is.
    ROW_X1_FASM(VEXTRACTF32X4_RRI, false, true, "vextractf32x4", EVEX_EXTRACT_128_RRI),
    ROW_X3_FASM(VINSERTF32X4_RRRI, false, true, "vinsertf32x4", EVEX_INSERT_128_RRI),
    ROW_X3_FASM(VSHUFF64X2_RRRI, false, true, "vshuff64x2", EVEX_3OP_RRI),
    // Lanes negated by a pool entry of sign bits: VADDPS_RC's row.
    ROW_X_FASM_RM_MEM(VXORPS_SIGNS_RC, false, true, "vxorps", AVX_PACKED_3OP_RM_MEM, SSE_RM_FP_CONST),

    // A lane mask's bits: VPMOVMSKB_YMM_RR's row a lane at a time.
    ROW_X1_FASM(VMOVMSKPS_YMM_RR, false, true, "vmovmskps", AVX_PMOVMSKB_YMM_R),
    ROW_X1_FASM(VMOVMSKPD_YMM_RR, false, true, "vmovmskpd", AVX_PMOVMSKB_YMM_R),
    // A pool table's address: LEA_R's row on the constant pool.
    ROW_FASM_LD_SE(LEA_TABLE_RC, false, true, "lea", MEM_LOAD_BY_SIZE_NO_BYTE, SSE_RM_FP_CONST),
    // A mask's lanes moved to the bottom.
    ROW_X1_FASM(VPCOMPRESSD_RR, false, true, "vpcompressd", EVEX_COMPRESS_RR),
    ROW_X1_FASM(VPCOMPRESSQ_RR, false, true, "vpcompressq", EVEX_COMPRESS_RR),
    // Word lanes: VPBROADCASTD_RR's row and VPMULLD_RR's.
    ROW_X1_FASM(VPBROADCASTW_RR, false, true, "vpbroadcastw", AVX_BROADCAST_RR),
    ROW_X3_FASM(VPMULLW_RR, false, true, "vpmullw", AVX_3OP_RR),
    // The byte dot product: VFMADD231PS's rows. FASM writes only its EVEX form, so the VEX one
    // is asked for by name (kVexSpelling).
    ROW_X3_FASM_EVEX(VPDPBUSD_RR, true, false, "{vex} vpdpbusd", "vpdpbusd", AVX_3OP_RR),
    ROW_X3_FASM_RM_MEM_EVEX(VPDPBUSD_RM_MEM, true, false, "{vex} vpdpbusd", "vpdpbusd", AVX_PACKED_3OP_RM_MEM),
    // The neighbours' dot products: VPMULLD_RR's row, and VMULPS_RM_MEM's.
    ROW_X3_FASM(VPMADDUBSW_RR, false, true, "vpmaddubsw", AVX_3OP_RR),
    ROW_X3_FASM_RM_MEM(VPMADDUBSW_RM_MEM, false, false, "vpmaddubsw", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM(VPMADDWD_RR, false, true, "vpmaddwd", AVX_3OP_RR),
    ROW_X3_FASM_RM_MEM(VPMADDWD_RM_MEM, false, false, "vpmaddwd", AVX_PACKED_3OP_RM_MEM),
    // Half floats widened: VCVTPS2PD_RR's row and VPMOVZXWD_RM's.
    ROW_X1_FASM(VCVTPH2PS_RR, false, true, "vcvtph2ps", AVX_WIDEN_RR),
    ROW_FASM_LD(VCVTPH2PS_RM, false, false, "vcvtph2ps", AVX_MEM_LOAD),
    ROW_FENCE(PAUSE, "pause"),
    ROW_PREFETCH(PREFETCHT0_M,  "prefetcht0"),
    ROW_PREFETCH(PREFETCHT1_M,  "prefetcht1"),
    ROW_PREFETCH(PREFETCHT2_M,  "prefetcht2"),
    ROW_PREFETCH(PREFETCHNTA_M, "prefetchnta"),
    // The saturating packs: VPMADDWD's rows.
    ROW_X3_FASM(VPACKSSWB_RR, false, true, "vpacksswb", AVX_3OP_RR),
    ROW_X3_FASM_RM_MEM(VPACKSSWB_RM_MEM, false, false, "vpacksswb", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM(VPACKSSDW_RR, false, true, "vpackssdw", AVX_3OP_RR),
    ROW_X3_FASM_RM_MEM(VPACKSSDW_RM_MEM, false, false, "vpackssdw", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM(VPACKUSWB_RR, false, true, "vpackuswb", AVX_3OP_RR),
    ROW_X3_FASM_RM_MEM(VPACKUSWB_RM_MEM, false, false, "vpackuswb", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM(VPACKUSDW_RR, false, true, "vpackusdw", AVX_3OP_RR),
    ROW_X3_FASM_RM_MEM(VPACKUSDW_RM_MEM, false, false, "vpackusdw", AVX_PACKED_3OP_RM_MEM),
    ROW_X3_FASM(VANDNPS_RR, false, true, "vandnps", AVX_3OP_RR),
    ROW_X3_FASM_RM_MEM(VANDNPS_RM_MEM, false, false, "vandnps", AVX_PACKED_3OP_RM_MEM),
    // Half floats from f32: VEXTRACTF128_RRI's row, and VMOVUPS_MR's with an imm8.
    ROW_X1_FASM(VCVTPS2PH_RRI, false, true, "vcvtps2ph", AVX_NARROW_RRI),
    ROW_X1_FASM_ST(VCVTPS2PH_MRI, true, false, "vcvtps2ph", AVX_NARROW_STORE_I),

    // Super-instructions (ENTER_FRAME / LEAVE_FRAME / CMP_RI_J* / TEST_RR_J*)
    // are runtime-registered via OpRegistry ; their InstrDesc
    // rows live in the runtime extension table, not here.
};

#undef ROW
#undef ROW_FASM
#undef ROW_SHIFT_RR
#undef ROW_SHIFT_RR_FASM
#undef ROW_DIV
#undef ROW_MOD
#undef ROW_RET
#undef ROW_FW
#undef ROW_FW_FASM
#undef ROW_FU_FASM
#undef ROW_X1_FASM
#undef ROW_X3_FASM
#undef ROW_X3_FW_FASM
#undef ROW_SHIFT_RR_FW_FASM
#undef ROW_DIV_FW
#undef ROW_MOD_FW
#undef ROW_NODEF
#undef ROW_NODEF_FASM
#undef ROW_FW_NODEF_FASM
#undef ROW_FU_NODEF_FASM
#undef ROW_X3_FW_NODEF_FASM
#undef ROW_FASM_LD
#undef ROW_FASM_ST
#undef ROW_X1_FASM_ST
#undef ROW_FW_FASM_RM
#undef ROW_FW_NODEF_FASM_RM
#undef ROW_X1_FASM_RM
#undef ROW_X1_FASM_RM_MEM
#undef ROW_SE
#undef ROW_NODEF_SE
#undef ROW_NODEF_SE_FASM
#undef ROW_X1_FASM_SE
#undef ROW_X3_FASM_SE
#undef ROW_FASM_LD_SE
#undef ROW_FASM_SE
#undef ROW_DIVMOD_FW
#undef ROW_MULH_FW
#undef ROW_ASM
#undef ROW_HEAD

const size_t kInstrTableSize = sizeof(kInstrTable) / sizeof(kInstrTable[0]);

bool isEmitTimeOnly(Op op) {
    return op == Op::REP_MOVSB ||
           op == Op::REP_STOSB || op == Op::REP_STOSW ||
           op == Op::REP_STOSD || op == Op::REP_STOSQ ||
           op == Op::CBW || op == Op::CWD || op == Op::CDQ || op == Op::CQO ||
           op == Op::XOR_AH_AH || op == Op::MOVZX_EAX_AH ||
           op == Op::IDIV_R || op == Op::DIV_R || op == Op::OR_MI ||
           op == Op::IMUL_R || op == Op::MUL_R ||
           op == Op::CALL_REL32;
}

bool isAsmSurfaced(Op op) {
    return op == Op::CBW || op == Op::CWD || op == Op::CDQ || op == Op::CQO ||
           op == Op::IDIV_R || op == Op::DIV_R || op == Op::IMUL_R || op == Op::MUL_R;
}

// Position-invariant self-check.
//
// The consumer contract for kInstrTable is `kInstrTable[i].op == static_cast<Op>(i)`
// -- the enum entry order in `ir_ops.h` MUST mirror the ROW_* macro order in
// this file. Any mismatch shifts every op after the first divergence, and the
// resolver (asm mnemonic lookup, opcode dispatch, everything) silently returns
// the wrong row.
//
// A static init walks the table and throws a precise diagnostic on the first
// mismatch. It fires with every binary invocation (phorm.exe, conphorm.exe,
// prephorm.exe), so an op that drifts positions is caught immediately. (An
// X-macro would make the positions identical by construction, but fits the
// many non-uniform ops -- SSE / BMI / VEX / bespoke -- badly.)
namespace {
struct PositionInvariantCheck {
    PositionInvariantCheck() {
        for (size_t i = 0; i < kInstrTableSize; ++i) {
            Op expected = static_cast<Op>(i);
            if (kInstrTable[i].op != expected) {
                char buf[512];
                std::snprintf(buf, sizeof(buf),
                    "inphorm::kInstrTable position-invariant violated at index %zu : "
                    "row.op = %d (mnemonic='%s') but expected Op enum value %zu. "
                    "The enum entry order in inphorm/ir_ops.h MUST mirror the "
                    "ROW_* macro order in inphorm/instr_table.cpp -- add / reorder "
                    "the offending op in both files.",
                    i, static_cast<int>(kInstrTable[i].op),
                    kInstrTable[i].mnemonic ? kInstrTable[i].mnemonic : "?",
                    i);
                throw std::runtime_error(buf);
            }
        }
    }
};
static PositionInvariantCheck _pos_check;
} // anonymous namespace

// ============================================================================
// Runtime-registered Ops
// ============================================================================
//
// Extension table holding descriptors for consumer-registered Ops. Empty at
// startup; populated by `registerInstr` calls (typically once at compiler
// startup before any IR generation runs). Indexed by `op - RUNTIME_OPS_BEGIN`.
//
// A fixed array rather than a growable one: the Op range already bounds it, and
// desc(), inline in the header, reads it on every query of a runtime Op (PHI and
// COPY among them, so every pass), which a function-local static's init guard
// and a call into this library made a measurable cost of the whole compile.
// Zero-initialised, so it needs no dynamic init.
InstrDesc g_runtimeInstrs[MAX_OPS - MAX_BUILTIN_OPS];
size_t g_runtimeInstrCount = 0;

// The OpFact bits of one row.
static constexpr uint16_t factsOf(const InstrDesc& d) {
    uint32_t f = kOpKnown;
    if (d.is_rd_use) f |= kOpRdUse;
    if (d.is_no_def) f |= kOpNoDef;
    if (d.is_pure) f |= kOpPure;
    if (d.has_side_effects || d.may_trap) f |= kOpSideEffects;
    if (d.is_full_clobber_call) f |= kOpFullClobber;
    if (!d.clobbers.empty() || d.clobbers_by_operand) f |= kOpImplicitDefs;
    if (!d.implicit_uses.empty()) f |= kOpImplicitUses;
    f |= static_cast<uint32_t>(d.mem_base_pos) << kOpMemBaseShift;
    return static_cast<uint16_t>(f);
}

static constexpr OpFactTable builtinOpFacts() {
    OpFactTable t{};
    for (size_t i = 0; i < MAX_BUILTIN_OPS; ++i) t.of[i] = factsOf(kInstrTable[i]);
    return t;
}

constinit OpFactTable g_opFacts = builtinOpFacts();

Op registerInstr(InstrDesc d) {
    // Runtime-registered Ops must declare a self_emit_kind the byte emitter
    // knows how to handle without consulting inphorm's static byte tables.
    // Three kinds qualify :
    //   INVARIANT_VIOLATION -- the consumer routes the Op before encoding
    //                          (e.g. transphorm's fused super-instructions).
    //   SKIP                -- the byte emitter emits nothing (IR-pipeline
    //                          markers that have no machine-code shape :
    //                          NOP, PHI, SPILL, RELOAD, SCOPE_BEGIN, etc.).
    //   MOV_COALESCE        -- a full-register move with no EncRow of its own.
    //                          The emitter elides the self-move and otherwise
    //                          LOWERS to a concrete MOV_RR / MOVAPD_RR and
    //                          dispatches THAT, so it never looks this Op up in
    //                          the static tables -- which is the property this
    //                          guard is actually protecting. MOVE_OWNERSHIP is
    //                          the case: it defines a register and the
    //                          interpreter moves the value, so SKIP would
    //                          silently drop the move whenever the allocator
    //                          gives rd and rs1 different registers.
    if (d.self_emit_kind != SelfEmitKind::INVARIANT_VIOLATION &&
        d.self_emit_kind != SelfEmitKind::SKIP &&
        d.self_emit_kind != SelfEmitKind::MOV_COALESCE) {
        throw std::runtime_error(
            "inphorm::registerInstr: runtime-registered Ops must declare "
            "self_emit_kind=INVARIANT_VIOLATION (consumer routes before "
            "encoding) or SKIP (no machine-code shape)");
    }
    const size_t cap = MAX_OPS - MAX_BUILTIN_OPS;
    if (g_runtimeInstrCount >= cap) {
        throw std::runtime_error(
            "inphorm::registerInstr: runtime extension table full (cap = "
            + std::to_string(cap)
            + "). Raise MAX_OPS in instr_table.h to grow the runtime range.");
    }
    const Op assigned = static_cast<Op>(
        static_cast<size_t>(RUNTIME_OPS_BEGIN) + g_runtimeInstrCount);
    d.op = assigned;
    g_runtimeInstrs[g_runtimeInstrCount] = d;
    g_opFacts.of[static_cast<size_t>(assigned)] = factsOf(d);
    ++g_runtimeInstrCount;
    return assigned;
}

void resetRuntimeInstrs() {
    for (size_t i = 0; i < g_runtimeInstrCount; ++i) {
        g_runtimeInstrs[i] = InstrDesc{};
        g_opFacts.of[MAX_BUILTIN_OPS + i] = 0;
    }
    g_runtimeInstrCount = 0;
}

size_t numRuntimeInstrs() {
    return g_runtimeInstrCount;
}

uint8_t latencyOf(Op op) {
    switch (op) {
        // ---- Divide: dominates everything else by an order of magnitude, and
        // varies enormously even within ONE uarch (Skylake: DIV32 76, IDIV32
        // 102). The exact figure matters far less than being unmistakably huge.
        case Op::IDIV_RR: case Op::IMOD_RR:
            return 100;

        // ---- Multiply: 3, measured with a dependent `imul r64, r64, imm` chain
        // against a dependent `add` chain on Alder Lake P-cores, and what LLVM's
        // Alder Lake, Skylake and Zen 3/4 models carry. The Gracemont E-cores
        // measure 5; this models the P-core.
        case Op::IMUL_RR: case Op::IMUL_RI: case Op::IMUL_RM:
            return 3;
        // The one-operand form's high half (RDX) arrives a cycle after the low half:
        // 4 on Alder Lake P-cores, Skylake and Zen 3/4 (uops.info, `imul r64` / `mul r64`).
        case Op::SMULH_RR: case Op::UMULH_RR:
            return 4;

        // ---- L1 load: 5 on Intel (Haswell..Ice Lake), 4 on Zen. This is the
        // LOAD-USE latency and assumes an L1 hit; a miss is not modellable here
        // and is the caller's problem.
        case Op::MOV_RM: case Op::MOVX_RM:
            return 5;

        // ---- popcnt: 3 on Intel, 1 on Zen.
        case Op::POPCNT_RR:
            return 3;

        // ---- Shift/rotate BY CL: 3 on Sandy Bridge..Ice Lake, 2 on
        // Alder/Lunar Lake, 1 on Zen. Distinct from the by-immediate forms
        // below, which are 1 -- the CL forms are multi-uop on Intel because of
        // the flags-preservation rule when the count is zero.
        case Op::SHL_RR: case Op::SHR_RR: case Op::SAR_RR:
        case Op::ROL_RR: case Op::ROR_RR:
            return 3;

        // ---- Rotate BY IMMEDIATE: 2 on Sandy Bridge, 1 on Haswell through Ice
        // Lake, then 2 AGAIN on Alder Lake and Lunar Lake. Non-monotonic over
        // time, so "newer is faster" is not a safe assumption here; take 2.
        case Op::ROL_RI: case Op::ROR_RI:
            return 2;

        // Everything else -- simple ALU, shifts by immediate, moves, bswap,
        // lea, compares -- is 1 cycle on every x86-64 microarchitecture
        // measured, and has been for fifteen years.
        default:
            return kAluLatency;
    }
}

bool immWithinDefinedBits(Op op, int64_t imm) {
    const uint8_t bits = desc(op).imm_defined_bits;
    return bits == 0 || (static_cast<uint64_t>(imm) >> bits) == 0;
}

const char* asmMnemonic(const InstrDesc& row) {
    const char* m = row.fasm_mnemonic;
    constexpr size_t n = sizeof(kVexSpelling) - 1;
    return m && std::strncmp(m, kVexSpelling, n) == 0 ? m + n : m;
}

// desc()'s fast path, inline in the header, tests against MAX_BUILTIN_OPS.
static_assert(sizeof(kInstrTable) / sizeof(kInstrTable[0]) == MAX_BUILTIN_OPS,
              "kInstrTable has one row per builtin Op");

void descOutOfRange(Op op) {
    const size_t i = static_cast<size_t>(op);
    throw std::runtime_error(
        "inphorm::desc: Op value " + std::to_string(i)
        + " is out of range (builtin range [0, "
        + std::to_string(kInstrTableSize)
        + "); runtime range ["
        + std::to_string(static_cast<size_t>(RUNTIME_OPS_BEGIN))
        + ", " + std::to_string(static_cast<size_t>(RUNTIME_OPS_BEGIN) + g_runtimeInstrCount)
        + "))");
}

// ============================================================================
// SelfEmitKind classification -- the byte emitter's per-Op lookup.
// ============================================================================
//
// SelfEmitKind is a column on InstrDesc. Each row authors its own kind ; the default
// is DISPATCH. Adding a new Op means picking the right kind on the
// row, never editing the emitter.
SelfEmitKind selfEmitKindFor(Op op) {
    return desc(op).self_emit_kind;
}

uint8_t maskLaneBytes(Op op) {
    switch (op) {
        // Doubles and qwords (EVEX.W1): the moves, the arithmetic, the min / max and the FMAs.
        case Op::VMOVUPD_RM: case Op::VMOVUPD_MR: case Op::VMOVDQU_RM: case Op::VMOVDQU_MR:
        case Op::VADDPD_RR: case Op::VSUBPD_RR: case Op::VMULPD_RR: case Op::VDIVPD_RR:
        case Op::VMAXPD_RR: case Op::VMINPD_RR:
        case Op::VPADDQ_RR: case Op::VPSUBQ_RR:
        case Op::VPMAXSQ_RR: case Op::VPMINSQ_RR: case Op::VPMAXUQ_RR: case Op::VPMINUQ_RR:
        case Op::FMA_PD_RRR: case Op::VFMADD213PD_RR: case Op::VFMADD231PD_RR:
        case Op::VBLENDMPD_RR: case Op::VPBLENDMQ_RR: case Op::VPCOMPRESSQ_RR:
            return 8;
        // Floats and dwords (EVEX.W0).
        case Op::VMOVUPS_RM: case Op::VMOVUPS_MR:
        case Op::VADDPS_RR: case Op::VSUBPS_RR: case Op::VMULPS_RR: case Op::VDIVPS_RR:
        case Op::VMAXPS_RR: case Op::VMINPS_RR:
        case Op::VPADDD_RR: case Op::VPSUBD_RR: case Op::VPMULLD_RR:
        case Op::VPMAXSD_RR: case Op::VPMINSD_RR: case Op::VPMAXUD_RR: case Op::VPMINUD_RR:
        case Op::FMA_PS_RRR: case Op::VFMADD213PS_RR: case Op::VFMADD231PS_RR:
        case Op::VBLENDMPS_RR: case Op::VPBLENDMD_RR: case Op::VPCOMPRESSD_RR:
            return 4;
        // Bytes (AVX-512BW).
        case Op::VMOVDQU8_RM: case Op::VMOVDQU8_MR: case Op::VPBLENDMB_RR:
            return 1;
        default:
            return 0;
    }
}
