// Shared emit/predict encoding primitives — see encode_primitives.h for
// the lockstep rationale and the table-free constraint.

#include <inphorm/encode_primitives.h>

#include <inphorm/enc_table.h>    // RexBit / ModRm rule-bit namespaces (no table use)

#include <stdexcept>
#include <string>

// The semantic base / index register of a memory-form instruction is
// memBaseReg / memIndexReg (mem_access.h), keyed on the row's declared
// MemBasePos. VEX rows skip the SSE canonicalize_mem_slots shift, so
// semantic and encoder slot layouts coincide there.

VReg vex_rm_operand(uint16_t vex_info, const EncRow& row, const EncoderInstruction& i) {
    // 3-operand mappings :
    //  - kVvvvFromRs1 : vvvv = rs1, r/m = rs2 (standard AVX / BMI 3-op)
    //  - kVvvvFromRs2 : vvvv = rs2, r/m = rs1 (BMI shift family : SHLX
    //                                          / SHRX / SARX, where the
    //                                          third Intel operand is
    //                                          the count and goes in vvvv)
    //  - kVvvvFromRd  : vvvv = rd,  r/m = rs1 (AVX2 shift-imm : VPSLLW
    //                                          / VPSRLW / ... where the
    //                                          destination lives in vvvv
    //                                          instead of the reg slot)
    // 2-op : rs1 is rm unless modrm_rule has kRegFromRs1 set.
    if (vex_info & Vex::kVvvvFromRs1) {
        return i.rs2;
    }
    if (vex_info & Vex::kVvvvFromRs2) {
        return i.rs1;
    }
    if (vex_info & Vex::kVvvvFromRd) {
        return i.rs1;
    }
    if (row.modrm_rule & ModRm::kRegFromRs1) {
        return i.rd;
    }
    return i.rs1;
}

bool vex_w(const EncRow& row, const EncoderInstruction& i) {
    if (row.vex_info & Vex::kWFromSize) return i.size != 4;
    return (row.vex_info & Vex::kW) != 0;
}

size_t vex_prefix_len(const EncRow& row, const EncoderInstruction& i,
                      MemBasePos mem_base_pos) {
    uint16_t info = row.vex_info;
    VReg rm_op = vex_rm_operand(info, row, i);
    bool rm_hi = (rm_op != NO_REG) && (encIndex(rm_op) & 0x08);
    ModRm::Mod mod = static_cast<ModRm::Mod>(row.modrm_rule & ModRm::kModMask);
    bool is_mem_form = (mod != ModRm::Mod::RegReg);
    VReg idx = memIndexReg(mem_base_pos, i);
    bool sib_x = is_mem_form && (idx != NO_REG)
                 && (encIndex(idx) & 0x08);
    bool W = vex_w(row, i);
    // mmmmm != 1 (a non-0F opcode map : 0F38 / 0F3A) only encodes in
    // the 3-byte form -- 2-byte VEX implies mmmmm = 1.
    uint8_t mmmmm_field = static_cast<uint8_t>(
        (info & Vex::kMmmmmMask) >> Vex::kMmmmmShift);
    bool need_three_byte = rm_hi || sib_x || W || (mmmmm_field + 1 != 1);
    return need_three_byte ? 3 : 2;
}

AutoSibDecision plan_auto_sib(ModRm::Mod mod, uint8_t reg_bits,
                              VReg base, VReg index, uint8_t scale,
                              bool explicit_sib_already, bool rip_relative) {
    AutoSibDecision d{};
    bool is_mem_form = (mod != ModRm::Mod::RegReg);
    // RIP-relative: mod=00 + rm=101 means `[rip + disp32]` in long mode. It has no
    // base or index to encode, and x86 has no RIP form with a SIB.
    if (rip_relative) {
        if (!is_mem_form || explicit_sib_already || base != NO_REG || index != NO_REG) {
            throw std::runtime_error(
                "plan_auto_sib: a RIP-relative operand needs a memory-form row with no "
                "explicit SIB, and no base or index register");
        }
        d.rip = true;
        d.modrm = modrm_byte(0b00, reg_bits, 0b101);
        d.disp32_forced = true;
        return d;
    }
    bool sib_for_index = is_mem_form && !explicit_sib_already
                         && (index != NO_REG);
    uint8_t base_low3 = (base != NO_REG)
                        ? (encIndex(base) & 0x07)
                        : 0;
    // Base rsp/r12/r13-class (low3 == 0b100) with NO index still needs
    // a SIB : rm=100 is the SIB-follows sentinel, so a no-SIB encoding
    // would let the trailing disp bytes be misdecoded as a SIB -- a
    // phantom rax index + garbage disp, i.e. an AV at runtime.
    bool sib_for_rsp = is_mem_form && !explicit_sib_already
                       && !sib_for_index
                       && (base != NO_REG) && (base_low3 == 0b100);
    // ABSOLUTE form -- no base register at all (`gs:[0x1480]`,
    // `gs:[0x1480 + rcx*8]`). The ISA has no "base absent" bit: it is
    // ModRM.mod=00 + rm=100 (SIB follows) + SIB.base=101 + a disp32. So it
    // ALWAYS needs a SIB, including when there is no index either, and it
    // always needs mod=00 -- a mod=01/10 encoding with SIB.base=101 means
    // "[rbp + disp]", a completely different address.
    //
    // Without this the base slot reads as register 0 and the operand
    // silently becomes `[rax + disp]`.
    bool sib_for_absolute = is_mem_form && !explicit_sib_already
                            && (base == NO_REG);
    d.needed = sib_for_index || sib_for_rsp || sib_for_absolute;
    d.for_index = sib_for_index;
    if (!d.needed) return d;

    // mod=00 for the absolute form regardless of what the row asked for;
    // the disp32 is mandatory there rather than optional.
    uint8_t mod_bits = sib_for_absolute ? 0b00 : mod_field_bits(mod);
    d.modrm = modrm_byte(mod_bits, reg_bits, 0b100);
    uint8_t index_bits = sib_for_index
                         ? (encIndex(index) & 0x07)
                         : 0b100;     // 0b100 = no index (sib_for_rsp)
    uint8_t sib_base_bits = sib_for_absolute ? 0b101 : base_low3;
    d.sib = modrm_byte(sib_scale_bits(scale), index_bits, sib_base_bits);
    d.disp32_forced = sib_for_absolute;
    return d;
}

bool may_use_auto_sib_index(bool has_modrm, uint8_t modrm_rule) {
    ModRm::Mod m = static_cast<ModRm::Mod>(modrm_rule & ModRm::kModMask);
    bool is_mem_form = has_modrm && (m != ModRm::Mod::RegReg);
    return is_mem_form && !(modrm_rule & ModRm::kHasSib);
}

uint8_t build_rex(uint8_t rule, const EncoderInstruction& i,
                  bool may_auto_sib_index, MemBasePos mem_base_pos) {
    uint8_t rex_w = 0;
    uint8_t rex_r = 0;
    uint8_t rex_x = 0;
    uint8_t rex_b = 0;

    if (rule & RexBit::W) rex_w = 1;
    else if ((rule & RexBit::W_from_size) && i.size == 8) rex_w = 1;

    if ((rule & RexBit::R_rd)  && i.rd  != NO_REG &&
        (encIndex(i.rd)  & 0x08)) rex_r = 1;
    if ((rule & RexBit::R_rs1) && i.rs1 != NO_REG &&
        (encIndex(i.rs1) & 0x08)) rex_r = 1;
    if ((rule & RexBit::X_rs2) && i.rs2 != NO_REG &&
        (encIndex(i.rs2) & 0x08)) rex_x = 1;
    if ((rule & RexBit::B_rs1) && i.rs1 != NO_REG &&
        (encIndex(i.rs1) & 0x08)) rex_b = 1;
    if ((rule & RexBit::B_rd)  && i.rd  != NO_REG &&
        (encIndex(i.rd)  & 0x08)) rex_b = 1;

    // Auto-add REX.X when the dispatcher will use rs2 as a SIB index
    // for a memory-form row (caller computed may_auto_sib_index).
    // Auto-add REX.X is needed so r8-r15 indices encode correctly.
    if (may_auto_sib_index && i.rs2 != NO_REG &&
        (encIndex(i.rs2) & 0x08)) {
        rex_x = 1;
    }

    uint8_t rex = static_cast<uint8_t>(
        (rex_w << 3) | (rex_r << 2) | (rex_x << 1) | rex_b);

    // Force REX when a size=1 op uses a low-byte *data* register whose
    // low3 is in [4, 7] : without REX, byte registers 4-7 encode
    // AH/CH/DH/BH (legacy high-byte) ; WITH REX they encode
    // SPL/BPL/SIL/DIL. Address components (mem base/index) are never
    // subject to that ambiguity — `mov al, [rsp+16]` must NOT emit a
    // redundant 0x40 (FASM omits it; empty REX is valid but diverges
    // from the oracle and from predict/emit lockstep if only one side
    // forced). Key the check on mem_base_pos so only ModR/M register
    // operands participate. (Inference probes rcx/rdx only, so EncRows
    // never carry RexBit::Force for this case — runtime detection.)
    bool force_rex = (rule & RexBit::Force) != 0;
    if (!force_rex && i.size == 1) {
        auto needs_force = [](VReg r) {
            if (r == NO_REG) return false;
            uint8_t low3 = encIndex(r) & 0x07;
            return low3 >= 4 && low3 <= 7;
        };
        switch (mem_base_pos) {
            case MemBasePos::None:
                // Reg-reg / unary / RI / shift: rd and rs1 are GPRs.
                force_rex = needs_force(i.rd) || needs_force(i.rs1);
                break;
            case MemBasePos::Rs1:
            case MemBasePos::Rs2:
                // Load / LEA / arith-RM (canonical: rs1=base): data/acc in rd.
                force_rex = needs_force(i.rd);
                break;
            case MemBasePos::Rd:
                // Store (canonical: rd=base): data GPR in rs1.
                force_rex = needs_force(i.rs1);
                break;
        }
    }

    if (rex == 0 && !force_rex) return 0;
    return static_cast<uint8_t>(0x40 | rex);
}

// Each mem-form Op declares its semantic memory-base slot via
// InstrDesc::mem_base_pos (Rs1 for loads / LEA, Rd for stores, Rs2 for
// ARITH_RM's load-fused form). The encoder shifts the slots itself,
// keyed on the row's declared MemBasePos, so no producer (emit_prepare,
// an `#asm` block, a hand-built stub) has to pre-shift them.
//
// encode_row, the predict variant-selection walk, and predict_row_size
// all call this ONE helper to canonicalise the semantic layout to the
// encoder's expected shape, so the three cannot drift.
void canonicalize_mem_slots(EncoderInstruction& i, MemBasePos pos) {
    if (pos == MemBasePos::Rs2) {
        // Semantic : rs1 = accumulator (XMM for SSE, GPR for GPR ops),
        //            rs2 = base GPR, rs3 = index GPR (optional).
        // Encoder  : rs1 = base, rs2 = index, rs3 = NO_REG.
        // The accumulator source in the semantic form is discarded here ;
        // the compiler-side `normalize_arith_rm` (and its SSE sibling)
        // still emits a prefix MOV/MOVAPD when the accumulator source
        // isn't already colocated with rd, so by the time we reach the
        // encoder rd holds the accumulator.
        i.rs1 = i.rs2;
        i.rs2 = i.rs3;
        i.rs3 = NO_REG;
        // The encoder consumes FLAG_SIGNED and nothing else, and each
        // register carries its own file: nothing else to move here.
    }
    // MemBasePos::Rs1 (loads / LEA) and MemBasePos::Rd (stores via
    // ModR/M's kRegFromRs1 swap) are already in canonical form.
    // MemBasePos::None is a non-mem op ; nothing to shift.
}
