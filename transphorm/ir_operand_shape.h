#pragma once

// ============================================================================
// IR-level operand-shape metadata — the single authority for "what operands
// does this Op have, and what is each one's dataflow role / register class".
// ============================================================================
//
// The .pmod serializer (ir_serialization.cpp getInstrEncoding), the
// post-cc-lowering validity verifier (cfg/pipeline.cpp), and the dataflow
// classifiers getUses / getXmmUses / getXmmDef / getDef / isRdUse
// (cfg/ir_access.cpp) that regalloc builds on all derive from
// `operandShape(op)`, so they cannot drift apart.
//
// IR-level, NOT encoding-level. inphorm's FasmKind classifies the *encoding*
// (post-emit-prepare, 2-address: `addsd xd, xs`). This describes the *IR*
// (3-address: `ADDSD rd, rs1, rs2`; `XORPS_RR` rs1 is present-but-not-a-use).
// The two are deliberately separate layers.
//
// A parity self-check (conphorm [operand_shape]) holds them to it: for every
// Op, deriveEncoding(operandShape(op)) must equal getInstrEncoding(op), and
// the dataflow derivers must equal the ir_access results.

#include <inphorm/ir_ops.h>
#include <inphorm/vreg.h>                 // RegCls: rdCls / rs1Cls

#include <transphorm/instr_encoding.h>    // InstrEncoding

#include <cstdint>

struct InstrCore;   // inphorm/encoder_instruction.h -- rdIsXmm / rs1IsXmm read its op and flags

namespace opshape {

// Dataflow role of a register operand slot.
enum class Role : uint8_t {
    None,    // slot unused (NO_REG)
    Def,     // writes the register (a pure definition)
    Use,     // reads the register's VALUE
    UseDef,  // reads then writes (2-address RMW: neg/not/inc/dec, imul-2op)
    Present, // encoded/serialized but value-irrelevant — NOT a dataflow use or
             // def (the XORPS_RR zero idiom's rs1: `xorps xd,xd`, xd^xd=0)
};

// Register class of a slot. Dynamic = resolved per-instruction from the register
// in the slot, at query time (a COPY, and the registry's ops). Mask: an AVX-512 opmask
// register, k1..k7 (the KMOV ops' k operand).
enum class Cls : uint8_t { Gpr, Xmm, Dynamic, Mask };

struct Slot {
    Role role = Role::None;
    Cls  cls  = Cls::Gpr;
    // Preferred operand width in bytes (0 = any, otherwise specific).
    // GPR widths : 1/2/4/8. XMM widths : 16 (xmm) or 32 (ymm) --
    // both are AsmRegClass::XMM in the parser but with different
    // widths (see parser.cpp's xmm vs ymm branches). Used by the #asm
    // mnemonic resolver to disambiguate between rows with the same
    // mnemonic that differ only by operand size -- e.g.
    // CVTSI2SS_R32_RR vs CVTSI2SS_RR (r32 vs r64 source) and
    // VCVTDQ2PS_XMM_RR vs VCVTDQ2PS_RR (xmm vs ymm).
    uint8_t width = 0;

    bool present() const { return role != Role::None; }
    bool isDef()  const { return role == Role::Def || role == Role::UseDef; }
    bool isUse()  const { return role == Role::Use || role == Role::UseDef; }
};

// Per-Op operand shape. Register slots rd/rs1/rs2/rs3 plus scalar/aux operand
// presence. The serializer reads presence; the verifier and dataflow
// classifiers read roles + class.
struct OperandShape {
    Slot rd, rs1, rs2, rs3;

    bool imm   = false;
    bool disp  = false;
    bool size  = false;   // sized variant (size:u8 in the wire form)
    bool flags = false;   // flags byte in the wire form
    bool scale = false;   // SIB scale (ENC_ARITH_RM, or ENC_MEM when the
                          // index lives in rs2 rather than rs3 -- LEA_R)

    // Aux forms that select a dedicated ENC_* category.
    bool callArgs    = false;  // CALL / CALL_INDIRECT / PHI arg vector
    bool retValue    = false;  // RETURN
    bool blockTarget = false;  // branch target block index
    bool nameId      = false;  // FUNC_ADDR symbol id

    // Marks the handful of runtime-registered / special Ops whose wire form is
    // bespoke and not a pure function of the slot/aux bits above (CALL,
    // CALL_INDIRECT, DROP, RETURN, fused CMP/TEST-Jcc, ENTER/LEAVE, the slot
    // pseudo-ops). deriveEncoding defers to the explicit category for these.
    InstrEncoding bespoke = InstrEncoding::ENC_NONE;
    bool hasBespoke = false;

    // False for transient / non-serializable Ops (PHI, SPILL, RELOAD, and the
    // other pseudo-ops that must be eliminated before the .pmod writer). The
    // serializer throws on these rather than emitting a malformed record.
    bool serializable = true;
};

// The authority. Returns the IR operand shape for `op`. Each op's answer is kept once worked out.
OperandShape operandShape(Op op);

// The source slots of `op` whose role is Present -- encoded, but no value is read there -- as
// kSlot bits. What a walk over an instruction's uses needs of the shape. Kept per op, as shapes are.
constexpr uint32_t kSlotRs1 = 1u;
constexpr uint32_t kSlotRs2 = 2u;
constexpr uint32_t kSlotRs3 = 4u;
uint32_t valuelessSources(Op op);

// Forget every kept answer: the runtime ops were registered again (initOpRegistry after a test's
// reset), so an Op value may now name another op.
void clearOperandShapeCache();

// The register file `op` fixes for its rd / rs1, from operandShape: Dynamic when the op leaves
// it to the instruction (a COPY, an op past the static range). What Instruction::isRdFP /
// isRsFP answer before they read a flag. A table built once; constant time.
Cls fixedRdClass(Op op);
Cls fixedRs1Class(Op op);

// Whether an instruction's rd / rs1 is an XMM: the class its op fixes, else the register's own
// file. For any instruction, a compiler one (Instruction::isRdFP / isRsFP) or an #asm block's
// encoder instructions.
bool rdIsXmm(const InstrCore& in);
bool rs1IsXmm(const InstrCore& in);
// Their three-way form, a mask register's file its own: the register file a slot of class
// `fixed` holding `r` names (Xmm is RegCls::Vec), `fixed` where the op fixes one, else the
// register's own (RegCls::Invalid for an absent one). rdCls / rs1Cls ask it of rd / rs1.
RegCls slotRegCls(Cls fixed, VReg r);
RegCls rdCls(const InstrCore& in);
RegCls rs1Cls(const InstrCore& in);

// Throws, naming `who`, unless `op` fixes rd and rs1 as XMM: for a site that builds an XMM op
// it was handed.
void requireXmmRdRs1(Op op, const char* who);

// Serialization deriver: the .pmod wire-format category implied by the shape.
// Parity invariant: deriveEncoding(operandShape(op)) == getInstrEncoding(op).
InstrEncoding deriveEncoding(const OperandShape& s);

} // namespace opshape
