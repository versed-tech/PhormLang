#pragma once

// ============================================================================
// Encode Primitives — shared emit/predict encoding rules (table-free)
// ============================================================================
//
// The self-emitter maintains two views of every encoding rule: the
// encoder (`encode_row`) WRITES the bytes and the size predictor
// (`predict_row_size`) COUNTS them, and `MachBuffer::finalize` throws
// when the two disagree (Rel8 / cursor drift). That gate only works if
// both sides implement the SAME rules. This TU is the single home for
// those rules — mem-slot canonicalization, the REX decision, auto-SIB
// ModR/M+SIB packing, VEX prefix length — so emit/predict drift is a
// link-time impossibility rather than a "must stay in lock-step"
// comment contract.
//
// CONSTRAINT (load-bearing for the build split): everything here must
// be TABLE-FREE — no `enc()`, no `kEncTable`, no `row_for`. EncRow
// VALUES may be passed in as parameters; looking up rows by Op inside
// this TU is forbidden. This file compiles into cophorm.lib, which
// prephorm links to regenerate `enc_table.gen.cpp` -- a table lookup
// here would make the generator depend on the table it generates.
//
// cophorm-internal.

#include <inphorm/enc_table.h>      // RexBit / ModRm rule-bit namespaces (no table use)
#include <inphorm/encoder_instruction.h>
#include <inphorm/mem_access.h>     // MemBasePos, memBaseReg / memIndexReg

// ModR/M `mod` field bits for a rule's addressing mode.
inline uint8_t mod_field_bits(ModRm::Mod m) {
    switch (m) {
        case ModRm::Mod::RegReg:    return 0b11;
        case ModRm::Mod::MemNoDisp: return 0b00;
        case ModRm::Mod::MemDisp8:  return 0b01;
        case ModRm::Mod::MemDisp32: return 0b10;
    }
    return 0;
}

// Pack a ModR/M byte -- also the SIB byte's layout (scale[7:6]
// index[5:3] base[2:0] packs identically).
inline uint8_t modrm_byte(uint8_t mod_bits, uint8_t reg_bits, uint8_t rm_bits) {
    return static_cast<uint8_t>(
        ((mod_bits & 0x03) << 6) | ((reg_bits & 0x07) << 3) | (rm_bits & 0x07));
}

// SIB scale field encoding : x1/x2/x4/x8 -> 0/1/2/3 (unset defaults x1).
inline uint8_t sib_scale_bits(uint8_t scale) {
    switch (scale) {
        case 2:  return 0b01;
        case 4:  return 0b10;
        case 8:  return 0b11;
        default: return 0b00;
    }
}

// Whether the dispatcher may press rs2 into service as an auto-SIB
// index for this row: memory-form ModR/M without an explicit SIB.
// Feeds both the REX.X decision (build_rex) and the SIB byte
// accounting; emit and predict derive it through this ONE helper.
bool may_use_auto_sib_index(bool has_modrm, uint8_t modrm_rule);

// Compute the REX byte from an EncRow's rex_rule + the instruction's
// operands. Returns 0 when no REX byte is needed. The encoder emits
// the returned byte; the predictor asks `build_rex(...) != 0`. The
// load-bearing Force / size=1 SPL-BPL-SIL-DIL / auto-SIB.X rules live
// in the one definition (see enc_table.h `namespace RexBit` for the
// rule bit layout).
//
// `mem_base_pos` selects which VRegs are *byte data* operands for the
// size=1 Force rule: address components (base/index) never need the
// SPL/AH disambiguation REX — only ModR/M register operands do.
// Pass MemBasePos::None for non-mem ops. Call after canonicalize for
// MemBasePos::Rs2 (encoder-canonical slots).
uint8_t build_rex(uint8_t rule, const EncoderInstruction& i,
                  bool may_auto_sib_index, MemBasePos mem_base_pos);

// Auto-SIB decision for a memory-form row without an explicit SIB in
// its rule: x86 forces a SIB byte when there is a scaled index, and
// ALSO when the base register's low3 is 0b100 (RSP/R12 -- rm=100 is
// the "SIB follows" sentinel, so omitting the SIB would misdecode the
// trailing disp as one). The caller picks WHICH VRegs are base/index/
// reg (legacy vs VEX operand selection stays at the call sites); this
// decides + packs the bytes, and the predictor consults `needed` for
// its byte count -- one rule, three consumers.
//
// It also decides the RIP-relative form (`rip_relative`), the other operand
// whose ModR/M the row's rule cannot describe: mod=00 + rm=101, no SIB.
struct AutoSibDecision {
    bool needed;       // emit a SIB on the auto path at all
    bool for_index;    // index-driven vs base-only (rsp/r12) SIB
    bool rip;          // RIP-relative: emit `modrm` alone, no SIB
    uint8_t modrm;     // packed ModR/M: rm=100 when needed, rm=101 when rip
    uint8_t sib;       // packed SIB byte            (valid iff needed)
    // The absolute (no-base) form -- mod=00 + SIB.base=101 -- and the RIP form
    // both make a disp32 MANDATORY. The row the dispatcher picked may carry
    // disp8 or no disp at all (its predicate only saw the displacement VALUE),
    // so the emitter has to override the width rather than trust row.disp_size.
    bool disp32_forced;
};

AutoSibDecision plan_auto_sib(ModRm::Mod mod, uint8_t reg_bits,
                              VReg base, VReg index, uint8_t scale,
                              bool explicit_sib_already, bool rip_relative);

// The register that lands in ModR/M's r/m field for a VEX row, per the
// row's vvvv-source mapping. Feeds the REX.B half of the 2-byte vs
// 3-byte VEX form decision (and the emit path's byte packing).
VReg vex_rm_operand(uint16_t vex_info, const EncRow& row,
                    const EncoderInstruction& i);

// VEX prefix byte count (2 or 3) for this row + instruction. 3-byte
// VEX is forced by REX.B (rm operand in r8-r15), REX.X (SIB index in
// r8-r15), W=1, or a non-0F opcode map (mmmmm != 1). The encoder's
// form choice and the predictor's byte count both come from here.
size_t vex_prefix_len(const EncRow& row, const EncoderInstruction& i,
                      MemBasePos mem_base_pos);

// The VEX.W bit this row + instruction encode: the row's probed W, or with
// Vex::kWFromSize the operand width (size 4 -> W=0, otherwise W=1). The encoder and the
// size predictor both read W from here.
bool vex_w(const EncRow& row, const EncoderInstruction& i);

// Shift a mem-form instruction's semantic slot layout (per the row's
// declared MemBasePos) into the encoder's canonical shape
// (rs1=base, rs2=index, rs3=NO_REG). Called by BOTH encode_row (before
// byte emission) and the predict paths (variant selection + size
// prediction) so all three see the same layout. VEX rows skip the
// shift at every call site (see the rationale in encode_row.cpp).
void canonicalize_mem_slots(EncoderInstruction& i, MemBasePos pos);
