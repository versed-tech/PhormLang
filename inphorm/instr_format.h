#pragma once

// ============================================================================
// inphorm::formatInstr -- textual (FASM-style) rendering of one instruction
// ============================================================================
//
// Single source of truth for the human-readable listing, driven by the SAME
// kInstrTable metadata that drives encoding (InstrDesc::fasm_mnemonic +
// fasm_kind + self_emit_kind). Because it reads the table, it cannot go
// stale the way a hand-maintained per-op switch would.
//
// Operand layout note: fasm_kind is the ENCODING shape; a few ops reuse a
// kind but carry a different operand-field layout (the _RM_MEM load-fold ops
// share SSE_SD_MEM_LOAD's kind but put base in rs2 / index in rs3). Those are
// disambiguated via self_emit_kind == SSE_RM_MEM.
//
// Control-flow targets (Jcc / JMP) are NOT in EncoderInstruction (the
// BasicBlock* lives compiler-side), so formatInstr renders the bare mnemonic
// for those; the caller appends the resolved label.
//
// Physical registers (0-15) render as their x86 names; virtual registers
// (>=16, i.e. pre-regalloc IR) render as `vN` / `xN`.
//
// SETCC_ZEXT: the listing always uses the
// byte reg name (encoding width), and when `instr.size` is the zext result
// width it appends ` ; size=N (zext result)` so a dump cannot imply a
// non-byte encoding that `build_rex` would not emit.

#include <inphorm/encoder_instruction.h>

#include <string>

namespace inphorm {

// Render one pure x86 instruction as a textual asm listing line. THROWS if `op`
// has no listing shape -- a real gap to fill, never silent. Precondition: the
// caller has already routed pseudos / Phorm-specific / special-emit ops (those
// with `desc(op).fasm_kind == InstrDesc::FasmKind::UNSUPPORTED`) elsewhere; they
// carry compiler-side state (targets, names, FP class) inphorm cannot see.
//
// Two readers want different truths from the same instruction. An IR dump shows
// the INSTRUCTION's meaning: `add rd, rs1, [mem]` is a real 3-address op before
// emit_prepare. The machine listing shows what the ENCODER writes: that same record
// is `add rd, [mem]` (a `mov rd, rs1` precedes it), and a size-8 MOVX_RR is encoded
// from its 4-byte row. Every caller says which.
enum class InstrView { Ir, Machine };
std::string formatInstr(const EncoderInstruction& in, InstrView view);

// Sized, lowercase x86 GPR name (rax..r15 for sz 8, eax.. for 4, etc.), the
// same convention formatInstr uses internally. Exposed so runtime-op listing
// renderers (transphorm) render registers identically to the machine-op lines
// beside them. Physregs 0-15 -> names; a virtual (>=16) -> `vN`.
std::string gname(VReg r, uint8_t sz);

} // namespace inphorm
