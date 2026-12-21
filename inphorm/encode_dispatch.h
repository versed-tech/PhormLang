#pragma once

// ============================================================================
// Encode Dispatcher — IR Instruction → machine bytes via MachBuffer
// ============================================================================
//
// One hand-written function (`encode()`) reads the per-Op encoding row
// out of `kEncTable[]` and emits the bytes through MachBuffer. The
// row's rule bits (REX, ModR-M, SIB) drive a few small helpers
// (`build_rex`, `build_modrm`, `build_sib`).
//
// For testing the dispatcher independent of the table, `encode_row()`
// accepts an explicit `EncRow` — the unit tests build EncRows by hand
// and verify the byte output without touching the table.

#include <inphorm/encoder_instruction.h>
#include <inphorm/instr_table.h>    // SelfEmitKind
#include <inphorm/mach_buffer.h>   // LabelId, RelKind, MachBuffer

struct EncRow;
struct PhysRegSet;

// The JIT's clobber audit (transphorm/jit_emitter_self.cpp, under PHORM_VERIFY): while set, each
// instruction this file encodes adds the registers it writes -- rd unless the row reads it, and
// the table's implicit defs -- except a call's, which a clobber mask counts through its callee's
// own. Per thread: a compile thread emits one function at a time.
extern thread_local PhysRegSet* g_encodeWriteSink;

// Encode `instr` into `mb` using the row from the global encoding table
// (`kEncTable[instr.op]`). Short-circuits on `EncKind::NONE`.
void encode(const EncoderInstruction& instr, MachBuffer& mb);

// Lower an explicit EncRow + Instruction to bytes. Used by tests to
// verify the dispatcher independently of the generated table.
//
// `mem_base_pos` names the row's
// semantic memory-base slot (Rs1 for loads / LEA, Rd for stores, Rs2
// for ARITH_RM's load-fused form). encode_row canonicalises the slot
// layout (rs1=base, rs2=index) internally before running the byte
// emitter. Non-mem ops pass MemBasePos::None -- no shift. NO DEFAULT
// value: a call site that silently inherits None instead of the row's
// declared MemBasePos produces wrong SIB bytes (e.g. for CMP_RM), so
// every call site must state the slot.
void encode_row(const EncRow& row, const EncoderInstruction& instr, MachBuffer& mb,
                MemBasePos mem_base_pos);

// encode_row, after adding what `instr` writes to g_encodeWriteSink when one is set: what
// every emitter calls rather than encode_row, so the clobber audit sees each instruction.
void encode_emit(const EncRow& row, const EncoderInstruction& instr, MachBuffer& mb,
                 MemBasePos mem_base_pos);

// Emit ops the per-function self-emitter and the hand-written stubs
// (trampoline template in transphorm's JitCompiler, context_switch in
// platphorm's coroutine runtime, future AOT thunks, ...) both call to
// lay down a single fixed-shape instruction without going through the
// per-function IR dispatch.
//
// Pick the EncRow sub-row from `kEncTable[instr.op]`'s pool that matches
// `instr` (variant predicate walk). Returns nullptr for pseudo-ops
// (EncKind::NONE). Public because per-function emitters that need to
// short-circuit on a missing row (BAIL) call row_for + encode_row
// directly rather than going through emit_instr.
const EncRow* row_for(const EncoderInstruction& instr);

// Whether `instr` can be encoded only with EVEX: a 64-byte
// (zmm) width, or a physical register above 15 (xmm16..31) in any operand. The dispatcher
// then encodes from the op's EVEX cell, and refuses an op that has none.
bool needsEvex(const EncoderInstruction& instr);

// Whether `instr` has an EVEX encoding at its width, so its vector operands may be registers
// 16..31 (D7): the op has an EVEX cell, its size is a vector width (an EVEX row's length is
// the width, never a default), and the row has that length (not Evex::kNo128 / kNo256). A
// pseudo-op (EncKind::NONE) answers what its lowering can encode: false for the VEX-only ones
// (pseudoLowersToVexOnly), true for the rest (a COPY lowers to an EVEX-capable move, a packed
// FMA pseudo to a packed FMA). A fixed-128 cell (a scalar, a GPR <-> xmm move) has its one
// length at any size up to 16. Reads the op, size and flags only.
bool evexEncodable(const InstrCore& instr);

// Whether `instr`'s vector operands may be registers 16..31: it is a register copy (isFpRegMove,
// which transphorm's YmmFinalize makes a VMOVAPS / VMOVAPD there), it is evexEncodable, or its
// VEX twin (vexTwinOf) is at the width the rewrite gives it (its own, else 16).
bool reachesHighVecRegs(const InstrCore& instr);

// The one-byte displacement `row` encodes for `instr`'s `disp`: the displacement itself,
// or for an EVEX row disp / N (its disp8*N compression: Evex::kN128Mask / kNScales at the
// instruction's length). False when there is none: it does not fit a byte, or for EVEX is not
// a multiple of N. The disp8 predicate and the emitter both read this, so they cannot disagree.
bool disp8Of(const EncRow& row, const EncoderInstruction& instr, int8_t& disp8);

// The vector length `instr` encodes, in bytes: 16 (xmm), 32 (ymm) or 64 (zmm, EVEX only).
// Its size when that is a vector width; otherwise `row`'s default, probed when the table
// was generated (VEX.L; 16 with no row). The other sizes that reach here are 0 (JIT
// synthesis and peephole carry no width) and the lane width the element-size BY_SIZE ops
// carry (1, 2, 4, 8), which only a VEX row may take a default for; any other throws. The
// encoder, the listing and the interpreter all read this, so none disagrees with the bytes.
uint32_t vecLengthBytes(const EncRow* row, const EncoderInstruction& instr);

// The row for an instruction whose immediate or displacement is a FIXUP: a value not
// known when the bytes are written. Variant selection reads that value (IMM_FITS_I32,
// DISP_FITS_I8, ...) and would pick a short form for the placeholder; this returns the
// cell's last variant, which the table requires to be Predicate::ALWAYS -- the full-width
// form, whose field size does not depend on the value. nullptr when the op has no row.
const EncRow* row_for_fixup(const EncoderInstruction& instr);

// emit_synth : positional-args form. Build a transient
// EncoderInstruction from the args and route it through row_for + encode_row.
// Returns true on success ; false if no matching row exists
// (encoder fell off the table -- caller bails).
bool emit_synth(Op op, VReg rd, VReg rs1, VReg rs2, int64_t imm,
                int64_t disp, uint8_t size, MachBuffer& mb);

// emit_instr : pre-built EncoderInstruction form. Used by ops whose
// Instr::xxx factory captures more state than emit_synth's positional
// args (scale, flags, ...) -- caller builds the EncoderInstruction
// once and hands it in.
bool emit_instr(const EncoderInstruction& instr, MachBuffer& mb);

// emit_rip_label : encode `instr`, whose memory operand is `[rip + rel32]`
// (instr.ripRelative), through its own table row, with the rel32 pointing
// at `lbl` -- `lea rax, [rip -> resume]` for the context-switch stub, an
// SSE op on the FP constant pool. MachBuffer patches the rel32 at
// finalize(); the caller binds `lbl`. Returns false when the op has no row.
bool emit_rip_label(const EncoderInstruction& instr, LabelId lbl, MachBuffer& mb);

// emit_jcc_label : a jcc / jmp `jccOp` to `lbl`, rel32. The op's row emits only the opcode
// bytes; the rel32 placeholder and its fixup come from MachBuffer::use. For hand-built stubs
// (the marshal stub, the preserve thunk); the per-function emitter relaxes its own branches.
// Returns false when the op has no row.
bool emit_jcc_label(Op jccOp, LabelId lbl, MachBuffer& mb);

// instr_emit_size : calculate the EXACT byte count `instr` will emit.
// Deterministic ; throws on inputs that don't have enough information
// to calculate (table-registration inconsistencies, runtime ops the
// lowering pass missed). No fuzzy fallbacks.
//
// Routes by SelfEmitKind (the same dispatch the byte emitter uses) :
//   SKIP                  -> 0
//   MOV_COALESCE          -> 0 (self-move elision) | 3
//   LEA_COALESCE          -> 0 (degenerate elision) | encode_row
//   SETCC_ZEXT            -> 7  (setcc r8 + movzx r64,r8)
//   DIVMOD                -> 13
//   SSE_NONCOMM_RR        -> 4
//   SSE_RM_FP_CONST,
//   SSE_RM_MEM            -> predict_row_size (the row only, for now)
//   JCC, JMP              -> 6 / 5 (BASE size only ; caller adds erratum
//                            pad + JMP elision)
//   DISPATCH              -> predict_row_size on the EncRow
//   INVARIANT_VIOLATION,
//   BAIL                  -> throw
//
// Drift between this function and the byte emitter is a hard failure :
// jit_emitter_self.cpp's per-instruction loop cross-checks via
// `PHORM_TRACE_INSTR_SIZE` and emit_jcc_shorten depends on agreement.
// MachBuffer::finalize THROWS on a Rel8 displacement overflow rather
// than silently truncating, so any new drift surfaces immediately as a
// `[self-emit] FINALIZE THREW` followed by a `Rel8 displacement OUT OF
// RANGE` error.
size_t instr_emit_size(const EncoderInstruction& instr);

// predict_instr_size : conservative wrapper around `instr_emit_size`.
// Returns 5 (the `call rel32` heuristic) for runtime ops with
// SelfEmitKind::INVARIANT_VIOLATION instead of throwing -- so SHARED-
// pipeline consumers (block_layout's loop-size gate at the
// 96-byte threshold, etc.) can call this BEFORE the JIT-time lowering
// pass has run. The 5-byte fallback is tight enough that the gate's
// heuristic decision doesn't break. JIT-time consumers should call
// `instr_emit_size` directly so missed lowerings surface as throws.
size_t predict_instr_size(const EncoderInstruction& instr);

// Byte size for a NONE-kind op, given its SelfEmitKind + operand shape.
// Each kind's case mirrors the corresponding handler in
// jit_emitter_self.cpp ; the emitter cross-checks via assert that the
// bytes it wrote match this function's return.
size_t self_emit_kind_size(SelfEmitKind kind, const EncoderInstruction& instr);
