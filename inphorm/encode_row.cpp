#include <inphorm/enc_table.h>
#include <inphorm/encode_dispatch.h>
#include <inphorm/encode_primitives.h> // shared emit/predict encoding rules
#include <inphorm/encoder_instruction.h>
#include <inphorm/instr_table.h>       // MemBasePos
#include <inphorm/mach_buffer.h>
#include <inphorm/vreg.h>                // vecWidth: VEX.L from a vector width

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>   // LOCK-on-VEX is a compiler bug, not a droppable flag
#include <string>      // std::to_string in the empty-row diagnostic

// The mem-slot canonicalization (semantic MemBasePos layout ->
// encoder canonical rs1=base/rs2=index) lives in encode_primitives.cpp,
// shared with the predict paths in encode_dispatch.cpp.

// ============================================================================
// encode_row() — the table-free byte-emitting workhorse
// ============================================================================
//
// Given an explicit EncRow + Instruction, emits prefix / REX / opcode /
// ModR-M / SIB / disp / imm into the MachBuffer. NO dependency on
// `kEncTable[]` -- the row is passed in.
//
// Lives in its own TU (split from encode_dispatch.cpp) so prephorm
// can link against this WITHOUT pulling in the generated
// `kEncTable[]` array. That's what enables prephorm to use the
// dispatcher for its self-check (re-encode probe operands and
// byte-diff vs FASM) while still being a build-time prerequisite for
// the very file that defines `kEncTable[]`.
//
// `encode()` (the table-driven entry point) lives in
// `encode_dispatch.cpp`, inphorm-side, alongside this file. The
// boundaries are:
//   - inphorm.lib:  the complete self-emit byte encoder --
//                   instr_table, enc_table.gen, encode_dispatch
//                   (`encode()`), encode_row (THIS FILE), mach_buffer,
//                   ir_ops, operand_constraints, instr_format. No FASM,
//                   no runtime JIT driver.
//   - transphorm:   consumes inphorm.lib for JIT codegen (jit_emitter_self).
//   - prephorm:     build-time generator -- links inphorm.lib + its own
//                   FASM driver to (re)derive enc_table.gen.cpp.

// The REX prefix builder (build_rex) lives in encode_primitives.cpp,
// shared with the size predictor's REX-byte decision.

// ----------------------------------------------------------------------------
// ModR/M byte builder
// ----------------------------------------------------------------------------
//
// Layout: mod[7:6] reg[5:3] rm[2:0].
//   - mod field: selected by ModRm::Mod (RegReg=11 / MemNoDisp=00 /
//     MemDisp8=01 / MemDisp32=10).
//   - reg field: either rd's / rs1's low 3 bits (per `kRegFromRs1`),
//     or a literal /digit extension (controlled by kRegIsExtBit).
//   - r/m field: the other register's low 3 bits. (mod=00,r/m=101 is
//     RIP-relative; plan_auto_sib builds that form.)

// The byte for `rule` once the caller has chosen which registers fill the reg
// and r/m fields (a /digit row takes its reg field from the rule instead).
static uint8_t build_modrm_from(uint8_t rule, VReg reg_src, VReg rm_src) {
    ModRm::Mod m = static_cast<ModRm::Mod>(rule & ModRm::kModMask);

    uint8_t reg_bits;
    if (rule & ModRm::kRegIsExtBit) {
        reg_bits = static_cast<uint8_t>(
            (rule & ModRm::kRegExtMask) >> ModRm::kRegExtShift);
    } else {
        reg_bits = (reg_src != NO_REG) ? (encIndex(reg_src) & 0x07) : 0;
    }

    uint8_t rm_bits = (rm_src != NO_REG) ? (encIndex(rm_src) & 0x07) : 0;

    return modrm_byte(mod_field_bits(m), reg_bits, rm_bits);
}

static uint8_t build_modrm(uint8_t rule, const EncoderInstruction& i) {
    // Default register-field assignment: reg=rd, rm=rs1. The
    // `kRegFromRs1` bit flips it for FASM's `r/m, reg` form opcodes.
    bool swapped = (rule & ModRm::kRegFromRs1) != 0;
    return build_modrm_from(rule, swapped ? i.rs1 : i.rd, swapped ? i.rd : i.rs1);
}

// ----------------------------------------------------------------------------
// SIB byte builder
// ----------------------------------------------------------------------------
//
// SIB layout: scale[7:6] index[5:3] base[2:0].
// Phorm's addressing model (today) uses scale=1 (no shift) by default;
// `instr.scale` selects 1/2/4/8 (encoded as 0/1/2/3 in the scale
// field). instr.rs2 is the index register; instr.rs1 is the base.

// SIB.index = 100 (RSP's slot) is the ISA's "no index" encoding; SIB.base =
// 101 combined with ModRM.mod = 00 is its "no base, disp32 follows" encoding.
constexpr uint8_t kSibNoIndex = 0x04;
constexpr uint8_t kSibNoBase  = 0x05;

static uint8_t build_sib(const EncoderInstruction& i) {
    // A missing index is NOT register 0 -- rax is a perfectly good index, so
    // the ISA spends RSP's slot (100) on the "none" encoding instead.
    uint8_t index_bits = (i.rs2 != NO_REG) ? (encIndex(i.rs2) & 0x07)
                                           : kSibNoIndex;
    // Same for a missing base: 000 means rax, so absolute addressing
    // (`gs:[0x1480 + 8*idx]`, which threadlocal's TCB reads need) uses base =
    // 101 with mod = 00 and a disp32.
    uint8_t base_bits  = (i.rs1 != NO_REG) ? (encIndex(i.rs1) & 0x07)
                                           : kSibNoBase;
    return modrm_byte(sib_scale_bits(i.scale), index_bits, base_bits);
}

// ----------------------------------------------------------------------------
// encode_row -- dispatcher's per-row inner loop. Public; tests call
// this directly with hand-built EncRows.
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// VEX prefix emission
// ----------------------------------------------------------------------------
//
// Picks 2-byte VEX (0xC5 + 1 byte) when possible, falling back to
// 3-byte VEX (0xC4 + 2 bytes) when REX.X, REX.B, or REX.W is needed
// (i.e. the rm operand is r8-r15, the SIB index is r8-r15, or W=1).
// `mmmmm` (the opcode map) comes from the row.
//
// vvvv source: when Vex::kVvvvFromRs1 is set the 3rd operand is rs1
// and the rm operand becomes rs2; otherwise it's a 2-op form and
// vvvv reads all-ones (i.e. 0b1111 raw, the "no source" sentinel).
// The rm-operand mapping (vex_rm_operand) lives in
// encode_primitives.cpp, shared with the predictor's VEX prefix-length
// accounting.

static VReg vex_reg_operand(uint16_t vex_info, const EncRow& row,
                            const EncoderInstruction& i) {
    if (row.modrm_rule & ModRm::kRegFromRs1) return i.rs1;
    // AVX2 shift-imm (VPSLLW_RRI etc.) puts the /digit in the
    // ModR/M.reg slot AND the destination in VEX.vvvv -- there's no
    // register in the reg slot, so REX.R = 0. Returning NO_REG makes
    // reg_hi read 0 below. Scoped to kVvvvFromRd rows so legacy
    // /digit rows (SSE_SHIFT_IMM_RI, RI_BY_SIZE, ...) keep reading
    // i.rd -- they're not VEX-encoded and never go through this
    // function, but the guard is here to keep the intent explicit.
    if (vex_info & Vex::kVvvvFromRd) return NO_REG;
    return i.rd;
}

// memIndexReg / memBaseReg (MemBasePos -> semantic slot mapping for VEX
// mem-form rows) live in mem_access.cpp, shared with the size predictor's
// VEX auto-SIB accounting and with every compiler pass.

uint32_t vecLengthBytes(const EncRow* row, const EncoderInstruction& instr) {
    if (row && (row->evex_info & Evex::kFixed128)) {
        if (instr.size > 16)
            throw std::runtime_error(std::string("encode : ") + desc(instr.op).mnemonic +
                                     " has the 128-bit EVEX form only, not size " +
                                     std::to_string(static_cast<unsigned>(instr.size)));
        return 16;
    }
    switch (instr.size) {
    case 0: case 1: case 2: case 4: case 8:
        if (row && (row->evex_info & Evex::kIsEvex))
            throw std::runtime_error("encode : an EVEX row's vector length is the instruction's width, "
                                     "and this one has size " + std::to_string(static_cast<unsigned>(instr.size)));
        if (row && (row->vex_info & Vex::kSizedLength))
            throw std::runtime_error(std::string("encode : ") + desc(instr.op).mnemonic +
                                     " is a packed op whose size is its vector width (16, 32 or 64), not " +
                                     std::to_string(static_cast<unsigned>(instr.size)));
        return row && (row->vex_info & Vex::kL) ? 32u : 16u;   // the probed length: one it has
    case 64:
        return 64;
    default: {
        const uint32_t len = vecWidth(instr.size);
        const bool evex = row && (row->evex_info & Evex::kIsEvex);
        const bool missing = row && (len == 16 ? (evex ? row->evex_info & Evex::kNo128 : row->vex_info & Vex::kNo128)
                                               : (evex ? row->evex_info & Evex::kNo256 : row->vex_info & Vex::kNo256));
        if (missing)
            throw std::runtime_error(std::string("encode : ") + desc(instr.op).mnemonic + " has no " +
                                     std::to_string(len * 8) + "-bit " + (evex ? "EVEX" : "VEX") + " form");
        return len;
    }
    }
}

bool disp8Of(const EncRow& row, const EncoderInstruction& instr, int8_t& disp8) {
    int64_t units = instr.disp;
    if (row.evex_info & Evex::kIsEvex) {
        int64_t n = int64_t{1} << ((row.evex_info & Evex::kN128Mask) >> Evex::kN128Shift);
        if (row.evex_info & Evex::kNScales) n *= vecLengthBytes(&row, instr) / 16;
        if (units % n != 0) return false;
        units /= n;
    }
    if (units < -128 || units > 127) return false;
    disp8 = static_cast<int8_t>(units);
    return true;
}

// The register a VEX / EVEX row puts in vvvv, by its routing bits; NO_REG for a 2-op form.
static VReg vex_vvvv_operand(uint16_t vex_info, const EncoderInstruction& instr) {
    return (vex_info & Vex::kVvvvFromRs1) ? instr.rs1
         : (vex_info & Vex::kVvvvFromRs2) ? instr.rs2
         : (vex_info & Vex::kVvvvFromRs3) ? instr.rs3
         : (vex_info & Vex::kVvvvFromRd)  ? instr.rd
                                          : NO_REG;
}

static void emit_vex(const EncRow& row, const EncoderInstruction& instr,
                     MachBuffer& mb, MemBasePos mem_base_pos) {
    uint16_t info = row.vex_info;
    const uint32_t len = vecLengthBytes(&row, instr);
    if (len == 64)
        throw std::runtime_error("emit_vex : a 64-byte vector has no VEX encoding (it is EVEX's)");
    bool    L    = len == 32;
    bool    W    = vex_w(row, instr);
    uint8_t pp   = static_cast<uint8_t>((info & Vex::kPpMask) >> Vex::kPpShift);

    VReg reg_op  = vex_reg_operand(info, row, instr);
    VReg rm_op   = vex_rm_operand(info, row, instr);
    VReg vvvv_op = vex_vvvv_operand(info, instr);
    // VEX has four bits for a register; registers 16..31 are EVEX's. Masking the fifth bit
    // away would encode a different register.
    for (VReg r : {reg_op, rm_op, vvvv_op, memIndexReg(mem_base_pos, instr)})
        if (r != NO_REG && r.num() < kFirstVirtualNum && encIndex(r) > 15)
            throw std::runtime_error("emit_vex : register " + std::to_string(encIndex(r)) +
                                     " has no VEX encoding (16..31 are EVEX's)");

    uint8_t reg_hi   = (reg_op != NO_REG && (encIndex(reg_op) & 0x08)) ? 1 : 0;
    uint8_t rm_hi    = (rm_op  != NO_REG && (encIndex(rm_op)  & 0x08)) ? 1 : 0;
    // SIB index extension (REX.X). For any VEX mem-form row with a
    // scaled index (`[base + index*scale + disp]`), pull REX.X from
    // the index register's high bit. The semantic index slot depends
    // on MemBasePos : rs2 for loads/stores (Rs1/Rd), rs3 for VEX 3-op
    // mem (Rs2).
    ModRm::Mod _vex_mod  = static_cast<ModRm::Mod>(row.modrm_rule & ModRm::kModMask);
    bool     _vex_mem    = (_vex_mod != ModRm::Mod::RegReg);
    VReg     _idx_reg    = memIndexReg(mem_base_pos, instr);
    bool     _vex_idx    = _vex_mem && (_idx_reg != NO_REG);
    uint8_t  sib_x       = (_vex_idx && (encIndex(_idx_reg) & 0x08)) ? 1 : 0;
    // vvvv_raw is the SOURCE register index (uninverted). 0 maps to
    // both "no source" (2-op form) and "ymm0/xmm0 as source", which
    // happen to produce the same encoded VEX bits -- the ~vvvv field
    // in the VEX byte will be 0xF either way. That's intentional per
    // the Intel manual.
    uint8_t vvvv_raw = (vvvv_op != NO_REG)
                       ? (encIndex(vvvv_op) & 0x0F)
                       : 0x00;

    // mmmmm : VEX opcode-map selector, a per-row 2-bit field in
    // vex_info holding mmmmm - 1 (BMI PEXT / PDEP / ANDN / SHLX / SHRX /
    // SARX = 0F38 = 2 ; RORX = 0F3A = 3). The field's default 0
    // (kMmmmm0F) emits mmmmm=1 = 0F escape.
    uint8_t mmmmm_field = static_cast<uint8_t>(
        (info & Vex::kMmmmmMask) >> Vex::kMmmmmShift);
    uint8_t mmmmm = static_cast<uint8_t>(mmmmm_field + 1);  // 0->1, 1->2, 2->3

    // 2-byte vs 3-byte form comes from the shared rule (REX.B / REX.X
    // / W / mmmmm != 1 force 3-byte) so the predictor's byte count is
    // the encoder's by construction; the bit extraction above stays
    // local because byte PACKING needs the individual bits either way.
    bool need_three_byte = (vex_prefix_len(row, instr, mem_base_pos) == 3);

    if (!need_three_byte) {
        // 2-byte VEX: 0xC5 | [~R][~vvvv (4)][L][pp (2)]
        uint8_t b1 = static_cast<uint8_t>(
            (((~reg_hi) & 0x01) << 7) |
            (((~vvvv_raw) & 0x0F) << 3) |
            (static_cast<uint8_t>(L) << 2) |
            (pp & 0x03));
        mb.emit_u8(0xC5);
        mb.emit_u8(b1);
    } else {
        // 3-byte VEX: 0xC4 | [~R~X~B mmmmm] | [W ~vvvv L pp]
        uint8_t b1 = static_cast<uint8_t>(
            (((~reg_hi) & 0x01) << 7) |
            (((~sib_x)  & 0x01) << 6) |
            (((~rm_hi)  & 0x01) << 5) |
            mmmmm);
        uint8_t b2 = static_cast<uint8_t>(
            (static_cast<uint8_t>(W) << 7) |
            (((~vvvv_raw) & 0x0F) << 3) |
            (static_cast<uint8_t>(L) << 2) |
            (pp & 0x03));
        mb.emit_u8(0xC4);
        mb.emit_u8(b1);
        mb.emit_u8(b2);
    }
}

// ----------------------------------------------------------------------------
// EVEX prefix emission (Intel SDM vol. 2A, 2.7.1)
// ----------------------------------------------------------------------------
//
//   62 | P0: ~R ~X ~B ~R' 0 m m m | P1: W ~vvvv 1 pp | P2: z L'L b ~V' aaa
//
// Every register field is five bits: ModR/M.reg's high bits are R (bit 3) and R' (bit 4);
// in the register-direct form r/m's are B (bit 3) and X (bit 4); vvvv's fifth bit is V'.
// A memory operand's base takes B and its SIB index X, as REX.B / REX.X do; the one-byte
// displacement after it is compressed by the tuple type (disp8Of). The length is the
// instruction's width (16 / 32 / 64 -> L'L 0 / 1 / 2). aaa is the write mask's k register (0,
// no mask, when the instruction has none) and z its zeroing bit (InstrCore::mask / evexBits);
// broadcast (b) is not encoded yet.

static uint8_t evex_reg_bit(VReg r, int bit) {
    return (r != NO_REG && (encIndex(r) >> bit) & 1) ? 1 : 0;
}

static void emit_evex(const EncRow& row, const EncoderInstruction& instr, MachBuffer& mb,
                      MemBasePos mem_base_pos) {
    const uint16_t ev = row.evex_info;
    const bool mem = static_cast<ModRm::Mod>(row.modrm_rule & ModRm::kModMask) != ModRm::Mod::RegReg;
    const uint32_t len = vecLengthBytes(&row, instr);
    const uint8_t LL = len == 64 ? 2 : len == 32 ? 1 : 0;
    const VReg reg_op  = vex_reg_operand(row.vex_info, row, instr);
    const VReg rm_op   = vex_rm_operand(row.vex_info, row, instr);
    const VReg vvvv_op = vex_vvvv_operand(row.vex_info, instr);
    // X: the r/m register's bit 4 in the register form, the SIB index's bit 3 in a memory one.
    // B: the r/m register's bit 3, or in a memory form the base's, wherever the row keeps it (a
    // gather's routing names no r/m operand: its base is rs2).
    const uint8_t x = mem ? evex_reg_bit(memIndexReg(mem_base_pos, instr), 3) : evex_reg_bit(rm_op, 4);
    const VReg b_op = mem ? memBaseReg(mem_base_pos, instr) : rm_op;
    const uint8_t vvvv = vvvv_op != NO_REG ? static_cast<uint8_t>(encIndex(vvvv_op) & 0x1F) : 0;
    const uint8_t map  = static_cast<uint8_t>((ev & Evex::kMapMask) >> Evex::kMapShift);
    const uint8_t pp   = static_cast<uint8_t>((ev & Evex::kPpMask) >> Evex::kPpShift);
    const uint8_t p0 = static_cast<uint8_t>(((evex_reg_bit(reg_op, 3) ^ 1) << 7) |
                                            ((x ^ 1) << 6) |
                                            ((evex_reg_bit(b_op, 3) ^ 1) << 5) |
                                            ((evex_reg_bit(reg_op, 4) ^ 1) << 4) |
                                            (map & 0x07));
    const uint8_t p1 = static_cast<uint8_t>(((ev & Evex::kW) ? 0x80 : 0) |
                                            (((~vvvv) & 0x0F) << 3) | 0x04 | (pp & 0x03));
    uint8_t aaa = 0, z = 0;
    if (instr.mask != NO_REG) {
        if (!inRegFile(RegCls::Mask, instr.mask.num()) || hwIndex(instr.mask) == 0)
            throw std::runtime_error("encode : a write mask that is not k1..k7 (register number " +
                                     std::to_string(instr.mask.num()) + ")");
        aaa = static_cast<uint8_t>(hwIndex(instr.mask) & 0x07);
        z = (instr.evexBits & kEvexZeroing) ? 1 : 0;
    } else if (instr.evexBits != 0) {
        throw std::runtime_error("encode : EVEX operand bits on an unmasked instruction");
    }
    // V' is vvvv's fifth bit, or with no vvvv operand a VSIB index's (a gather's vector of
    // offsets, registers 16..31); a GPR index has no fifth bit, so either reads 0 there.
    const VReg index = mem ? memIndexReg(mem_base_pos, instr) : NO_REG;
    const uint8_t vPrime = static_cast<uint8_t>(((vvvv >> 4) & 1) | evex_reg_bit(index, 4));
    const uint8_t p2 = static_cast<uint8_t>((z << 7) | (LL << 5) | ((vPrime ^ 1) << 3) | aaa);
    mb.emit_u8(0x62);
    mb.emit_u8(p0);
    mb.emit_u8(p1);
    mb.emit_u8(p2);
}

// ----------------------------------------------------------------------------
// ModR/M builder variant for VEX 3-operand forms.
// ----------------------------------------------------------------------------
//
// 3-operand AVX puts rs1 in vvvv and rs2 in r/m, so the generic
// build_modrm's operand choice (rs1 for the rm field) does not apply:
// choose the operands from the VEX mapping, then build the same byte.

static uint8_t build_modrm_vex(uint8_t modrm_rule, const EncoderInstruction& i,
                               uint16_t vex_info) {
    bool swapped = (modrm_rule & ModRm::kRegFromRs1) != 0;
    VReg reg_src;
    VReg rm_src;
    if (vex_info & Vex::kVvvvFromRs1) {
        // 3-operand AVX : reg=rd, rm=rs2 (rs1 is in vvvv, not ModR/M).
        reg_src = i.rd;
        rm_src  = i.rs2;
    } else if (vex_info & Vex::kVvvvFromRs2) {
        // BMI shift family : reg=rd, rm=rs1 (rs2 is the count, in vvvv).
        reg_src = i.rd;
        rm_src  = i.rs1;
    } else if (vex_info & Vex::kVvvvFromRd) {
        // AVX2 shift-imm : reg=/digit (extension), rm=rs1 (source), rd is
        // in vvvv (destination). reg_src is unused for /digit rows -- the
        // kRegIsExtBit branch below reads the digit from row.modrm_rule
        // regardless of what reg_src holds -- but set it to NO_REG for
        // hygiene so any accidental reg_bits fallback reads 0.
        reg_src = NO_REG;
        rm_src  = i.rs1;
    } else {
        // 2-operand AVX : reg=rd, rm=rs1 (or swapped).
        reg_src = swapped ? i.rs1 : i.rd;
        rm_src  = swapped ? i.rd  : i.rs1;
    }
    return build_modrm_from(modrm_rule, reg_src, rm_src);
}


static void encode_row_bytes(const EncRow& row, const EncoderInstruction& instr_in,
                             MachBuffer& mb, MemBasePos mem_base_pos);

// The row's trailing immediate. For rows flagged kMaskInImm4 (VBLENDVPS/PD) the imm8 is
// synthesized as `(rs3.low4 << 4)` -- rs3 supplies the 4th register (the mask) in the "Is4"
// convention. A 4-byte immediate on a 64-bit operation is SIGN-EXTENDED by the CPU, so a
// value outside int32 is not representable: writing its low 32 bits would encode a
// different instruction (`add r13, 4294967296` would become `add r13, 0`). That is a caller bug
// -- the lowering must put such a constant in a register -- so it throws. A 32-bit
// operation takes the low 32 bits of the immediate by definition, and is not checked.
static void emit_row_imm(const EncRow& row, const EncoderInstruction& instr, MachBuffer& mb) {
    if (!row.imm_size) return;
    int64_t imm_val = instr.imm;
    if ((row.vex_info & Vex::kMaskInImm4) && row.imm_size == 1) {
        imm_val = static_cast<int64_t>((static_cast<uint32_t>(encIndex(instr.rs3)) & 0x0F) << 4);
    }
    const uint8_t opSize = instr.size ? instr.size : 8;
    if (row.imm_size == 4 && opSize == 8 && !fitsSigned(imm_val, 4)) {
        throw std::runtime_error("encode_row: immediate " + std::to_string(imm_val) +
                                 " does not fit the sign-extended imm32 of a 64-bit op " +
                                 std::to_string(static_cast<int>(instr.op)) +
                                 " -- the constant must be materialized in a register");
    }
    mb.emit_int(imm_val, row.imm_size);
}

// Every table-encoded instruction passes through here, so this is where the emit log
// records it: the bytes just written are `instr`.
void encode_row(const EncRow& row, const EncoderInstruction& instr,
                MachBuffer& mb, MemBasePos mem_base_pos) {
    const size_t start = mb.cursor();
    encode_row_bytes(row, instr, mb, mem_base_pos);
    mb.record(instr, start);
}

static void encode_row_bytes(const EncRow& row, const EncoderInstruction& instr_in,
                             MachBuffer& mb, MemBasePos mem_base_pos) {
    // AN EMPTY ROW IS A BUG UPSTREAM, NEVER "nothing to emit". The generator writes
    // opcode_len = 0 for an (op, size) FASM produced no encoding for -- `LEA_R
    // size=1`, say, because x86-64 has no `lea r8, [...]`. Emitting ZERO bytes and
    // carrying on would lose an unencodable instruction silently (a byte-width
    // `add sil, cl` folded into `lea sil, [al + cl]` simply disappears). Nothing in this encoder
    // ever tests for an empty row, so it is not an availability signal -- reaching
    // one means a caller asked for an instruction the ISA does not have.
    if (row.opcode_len == 0) {
        throw std::runtime_error(
            "encode_row : EMPTY EncRow for op " +
            std::to_string(static_cast<int>(instr_in.op)) + " size " +
            std::to_string(static_cast<unsigned>(instr_in.size)) +
            " -- this (op, size) has no encoding, so a lowering built an"
            " instruction the ISA does not have");
    }
    // A rel8 branch must have selected its short row; any other row is followed by a
    // 4-byte displacement slot, so MachBuffer's 1-byte use would truncate it.
    if (instr_in.rel8 && !predicate_has(row.predicate, Predicate::REL8)) {
        throw std::runtime_error(
            "encode_row : rel8 requested for op " +
            std::to_string(static_cast<int>(instr_in.op)) + ", which has no short form");
    }
    // Canonicalise semantic slot layout (per row's declared MemBasePos)
    // to encoder canonical form (rs1=base, rs2=index) before running the
    // byte emission. See canonicalize_mem_slots's header comment.
    //
    // VEX-encoded rows skip the shift : `vex_rm_operand` already reads
    // rm from rs2 (semantic base slot) for kVvvvFromRs1 3-op forms, so
    // no shift is needed to route the mem base correctly. Shifting WOULD
    // corrupt vvvv (which reads from rs1 for the XMM src) by promoting
    // the GPR base index into rs1: `VFMADD213SS xmm0, xmm1, [rcx]` would
    // encode as `VFMADD213SS xmm0, xmm1, xmm1`.
    EncoderInstruction instr = instr_in;
    const bool is_vex = rowIsVexOrEvex(row);
    if (!is_vex) {
        canonicalize_mem_slots(instr, mem_base_pos);
    }

    if (is_vex) {
        // Legacy prefixes precede the VEX bytes. This branch returns before
        // the legacy path's segment override, so it emits its own: without
        // it a `gs:`/`fs:` VEX operand silently addresses DS -- a wrong
        // ADDRESS, not a decode failure -- while instr_emit_size counts the
        // byte anyway, breaking emit/predict lockstep by one.
        //
        // LOCK is not merely absent here but illegal: x86 has no valid
        // LOCK + VEX encoding, so a VEX row carrying FLAG_LOCK is a compiler
        // bug upstream, and is not dropped silently.
        if (instr.hasFlag(FLAG_LOCK)) {
            throw std::runtime_error(
                "encode_row : FLAG_LOCK on a VEX-encoded row -- x86 has no "
                "LOCK + VEX encoding");
        }
        if (instr.segOverride) mb.emit_u8(instr.segOverride);
        // VEX / EVEX path : the prefix absorbs the mandatory prefix, REX, and
        // the 0x0F escape. We emit its bytes, then the single opcode byte, then
        // ModR/M (using the VEX-aware builder), then SIB/disp/imm.
        if (row.evex_info & Evex::kIsEvex) emit_evex(row, instr, mb, mem_base_pos);
        else                               emit_vex(row, instr, mb, mem_base_pos);
        // VEX opcode is just opcode[0] (no 0x0F escape).
        mb.emit_u8(row.opcode[0]);
        // Hoisted so the displacement step can see whether this turned out to
        // be the absolute (no-base) or RIP form, which force a disp32 -- the
        // same rule the legacy path below applies.
        AutoSibDecision vex_sib{};
        if (row.has_modrm) {
            // Auto-SIB path for VEX mem-form rows with a scaled index
            // (`[base + index*scale + disp]`). The VEX 3-op mem-form rows
            // (VFMADD213SS_RM_MEM et al.) are inferred from
            // `[rcx + 0x10000]` -- no index register -- so the row's
            // modrm_rule doesn't have kHasSib. When the caller passes an
            // index register (rs3 for kVvvvFromRs1 3-op VEX with
            // MemBasePos::Rs2 : rs1=vvvv, rs2=base, rs3=index), the
            // encoder must force rm=100 (SIB-follows sentinel) and emit
            // a SIB byte encoding the index + base + scale; otherwise
            // `VFMADD213SS xmm0, xmm6, [r10+rdx*4]` emits `[r10 + disp32]`
            // and the rdx*4 index is silently dropped.
            ModRm::Mod m = static_cast<ModRm::Mod>(row.modrm_rule & ModRm::kModMask);
            bool explicit_sib  = (row.modrm_rule & ModRm::kHasSib) != 0;
            // Operand pick is VEX-semantic (only the byte
            // packing is shared) : base/index from the semantic slots
            // per MemBasePos, the reg field from the same slot
            // vex_reg_operand picks (rd for kVvvvFromRs1 3-op VEX,
            // rs1 for kRegFromRs1 stores, ...), routed through the
            // standard helper so any future row shape addition is
            // tracked automatically.
            VReg vex_idx_reg   = memIndexReg(mem_base_pos, instr);
            VReg vex_base_reg  = memBaseReg(mem_base_pos, instr);
            VReg reg_src = vex_reg_operand(row.vex_info, row, instr);
            uint8_t reg_bits = (reg_src != NO_REG)
                               ? (encIndex(reg_src) & 0x07)
                               : 0;
            vex_sib = plan_auto_sib(m, reg_bits, vex_base_reg,
                                    vex_idx_reg, instr.scale,
                                    explicit_sib, instr.ripRelative);
            if (explicit_sib) {
                mb.emit_u8(build_modrm_vex(row.modrm_rule, instr, row.vex_info));
                mb.emit_u8(build_sib(instr));
            } else if (vex_sib.needed) {
                mb.emit_u8(vex_sib.modrm);
                mb.emit_u8(vex_sib.sib);
            } else if (vex_sib.rip) {
                mb.emit_u8(vex_sib.modrm);
            } else {
                mb.emit_u8(build_modrm_vex(row.modrm_rule, instr, row.vex_info));
            }
        }
        // The absolute and RIP forms override the row's width here exactly as
        // on the legacy path: both make a disp32 MANDATORY. Emitting the row's
        // width instead is not a size mispredict, it is a truncated instruction
        // -- with a disp_size==0 row the CPU would consume the following
        // instruction's first four bytes as the displacement.
        if (vex_sib.disp32_forced) {
            mb.emit_int(instr.disp, 4);
        } else if (row.disp_size == 1) {
            // EVEX compresses a one-byte displacement by N (disp8Of); the row was selected
            // only where it encodes, so a miss here is a selection bug.
            int8_t disp8;
            if (!disp8Of(row, instr, disp8))
                throw std::runtime_error("encode_row : displacement " + std::to_string(instr.disp) +
                                         " has no one-byte form for this row");
            mb.emit_u8(static_cast<uint8_t>(disp8));
        } else if (row.disp_size) {
            mb.emit_int(instr.disp, row.disp_size);
        }
        emit_row_imm(row, instr, mb);
        return;
    }

    // 0. Legacy prefixes, which precede the mandatory prefix AND REX.
    //
    // x86 prefix order is fixed by the ISA and getting it wrong mis-encodes
    // SILENTLY -- the bytes still decode, just to something else -- so the
    // order here is load-bearing:
    //
    //     [LOCK 0xF0][segment 0x64/0x65][mandatory 0x66/F2/F3][REX][opcode]
    //
    // REX in particular must be LAST of the prefixes: it has to sit directly
    // ahead of the opcode, so any legacy prefix emitted after it would be
    // decoded as a separate (no-op) prefix and REX itself would be ignored.
    if (instr.hasFlag(FLAG_LOCK)) mb.emit_u8(0xF0);
    if (instr.segOverride)        mb.emit_u8(instr.segOverride);

    // 1. Mandatory prefix (0x66 for 16-bit, 0xF2/F3 for SSE, ...).
    if (row.prefix) mb.emit_u8(row.prefix);

    // 2. REX prefix (computed from rule + operands). Memory-form rows
    //    that the dispatcher will auto-SIB on rs2 need REX.X from rs2's
    //    high bit -- pass that hint through.
    bool may_auto_sib_index =
        may_use_auto_sib_index(row.has_modrm, row.modrm_rule);
    // After canonicalize above, mem_base_pos::Rs2 slots are encoder-
    // canonical (rs1=base). Pass the *original* semantic pos so the
    // size=1 Force rule still knows this is a mem form (data in rd).
    uint8_t rex = build_rex(row.rex_rule, instr, may_auto_sib_index,
                            mem_base_pos);
    if (rex) mb.emit_u8(rex);

    // 3. Opcode bytes. Reg-in-opcode ops (`mov r64, imm64` family)
    //    pack rd's low 3 bits into the last opcode byte.
    if (row.reg_in_opcode) {
        if (row.opcode_len > 1) {
            mb.emit(row.opcode, row.opcode_len - 1);
        }
        uint8_t rd_low = (instr.rd != NO_REG) ? (encIndex(instr.rd) & 0x07) : 0;
        mb.emit_u8(static_cast<uint8_t>(row.opcode[row.opcode_len - 1] | rd_low));
    } else {
        mb.emit(row.opcode, row.opcode_len);
    }

    // 4. ModR/M byte + optional SIB. There are five cases:
    //
    //   (a) row.modrm_rule has kHasSib explicitly set : the EncRow opts
    //       in to scaled-index addressing using `instr.scale` and the
    //       baked-in build_sib() pattern.
    //   (b) memory form (mod != 11) + instr.rs2 != NO_REG : auto-emit
    //       a SIB byte with rs2 as the index. The base goes from
    //       rs1/rd per swap ; rm field of ModR/M is forced to 0b100
    //       (the "SIB follows" sentinel).
    //   (c) memory form + base.low3 == 0b100 (RSP / R12) : auto-emit
    //       a base-only SIB (no index) -- x86 reserves rm=100 in the
    //       memory mods as "SIB follows".
    //   (d) neither -- plain ModR/M(rm=base.low3), no SIB.
    //   (e) RIP-relative -- ModR/M(mod=00, rm=101) alone, then a disp32.
    // Hoisted so the displacement step below can see whether this turned out
    // to be the absolute (no-base) or RIP form, which force a disp32.
    AutoSibDecision sib_decision{};
    if (row.has_modrm) {
        ModRm::Mod m = static_cast<ModRm::Mod>(row.modrm_rule & ModRm::kModMask);
        // Operand pick is legacy-canonical (post-canonicalize_mem_slots):
        // base in rs1 (rd for kRegFromRs1 stores), index in rs2, reg
        // field from rd (rs1 for stores) or the rule's /digit extension.
        bool swap = (row.modrm_rule & ModRm::kRegFromRs1) != 0;
        VReg base_reg = swap ? instr.rd : instr.rs1;
        bool explicit_sib = (row.modrm_rule & ModRm::kHasSib) != 0;
        uint8_t reg_bits;
        if (row.modrm_rule & ModRm::kRegIsExtBit) {
            reg_bits = static_cast<uint8_t>(
                (row.modrm_rule & ModRm::kRegExtMask) >> ModRm::kRegExtShift);
        } else {
            VReg reg_src = swap ? instr.rs1 : instr.rd;
            reg_bits = (reg_src != NO_REG)
                       ? (encIndex(reg_src) & 0x07)
                       : 0;
        }
        AutoSibDecision sib = plan_auto_sib(m, reg_bits, base_reg,
                                            instr.rs2, instr.scale,
                                            explicit_sib, instr.ripRelative);
        sib_decision = sib;
        if (explicit_sib) {
            mb.emit_u8(build_modrm(row.modrm_rule, instr));
            mb.emit_u8(build_sib(instr));
        } else if (sib.needed) {
            mb.emit_u8(sib.modrm);
            mb.emit_u8(sib.sib);
        } else if (sib.rip) {
            mb.emit_u8(sib.modrm);
        } else {
            // Plain ModR/M (no SIB).
            mb.emit_u8(build_modrm(row.modrm_rule, instr));
        }
    }

    // 6. Trailing displacement. The absolute and RIP forms override the row's
    //    width: both make a disp32 mandatory, and the row may have been
    //    selected for a disp8 (or none) because its predicate only inspected
    //    the displacement's magnitude.
    if (sib_decision.disp32_forced)  mb.emit_int(instr.disp, 4);
    else if (row.disp_size)          mb.emit_int(instr.disp, row.disp_size);

    // 7. Trailing immediate.
    emit_row_imm(row, instr, mb);
}

// predict_instr_size + its helper predict_row_size live in encode_dispatch.cpp:
// they read kEncTable / enc() / enc_row() and so are TABLE-dependent. The
// table-free encode_row() stays here (cophorm) ; the size predictor belongs with
// the dispatcher (inphorm), which owns the generated table.
