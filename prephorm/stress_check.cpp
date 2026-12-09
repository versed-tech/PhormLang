// ============================================================================
// Byte-REX stress checks -- see stress_check.h
// ============================================================================

#include <prephorm/stress_check.h>

#include <inphorm/enc_table.h>
#include <inphorm/encode_dispatch.h>
#include <inphorm/encoder_instruction.h>
#include <inphorm/mach_buffer.h>
#include <inphorm/x64_regs.h>

#include <prephorm/fasm_driver.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct TrapReg {
    int8_t      idx;
    const char* byte_name;  // spl / bpl / sil / dil
};

constexpr TrapReg kTrapRegs[] = {
    { x64::RSP, "spl" },
    { x64::RBP, "bpl" },
    { x64::RSI, "sil" },
    { x64::RDI, "dil" },
};

const SubInfer* find_size1(const InferResult& ir) {
    for (const auto& sub : ir.subs) {
        if (sub.size == 1) return &sub;
    }
    // SETCC / some kinds use size=0 or a single sub — take first if it
    // has variants (SETCC records size=1 via infer_unary_at_size).
    if (!ir.subs.empty() && !ir.subs[0].variants.empty()) {
        return &ir.subs[0];
    }
    return nullptr;
}

// Pick the ALWAYS (last) variant — catch-all for size=1 RI/RR/unary.
const EncRow& always_row(const SubInfer& sub) {
    return sub.variants.back();
}

bool diff_encode(const char* mnemonic, const EncRow& row, MemBasePos mbp,
                 EncoderInstruction instr, const std::vector<uint8_t>& fasm_bytes,
                 const std::string& snippet, std::string& error) {
    MachBuffer mb;
    encode_row(row, instr, mb, mbp);
    std::vector<uint8_t> got(mb.data(), mb.data() + mb.size());
    if (got == fasm_bytes) return true;
    char msg[512];
    std::snprintf(msg, sizeof(msg),
        "`%s` byte-REX stress: snippet `%s` FASM=[%s] encode_row=[%s]",
        mnemonic, snippet.c_str(),
        hex_bytes(fasm_bytes).c_str(), hex_bytes(got).c_str());
    error = msg;
    return false;
}

// `<mn> <trap byte reg><operand_suffix>` for every trap register, FASM against encode_row of
// the size=1 ALWAYS row with rd = the trap register and the given rs1 / imm.
bool stress_trap_regs(const InstrDesc& d, const SubInfer& sub, const char* operand_suffix,
                      VReg rs1, int64_t imm, std::string& error) {
    const EncRow& row = always_row(sub);
    for (const TrapReg& tr : kTrapRegs) {
        std::string snippet = std::string(d.fasm_mnemonic) + " " + tr.byte_name + operand_suffix;
        std::vector<uint8_t> fasm_bytes;
        if (!fasm_assemble(snippet, fasm_bytes, error)) return false;

        EncoderInstruction instr;
        instr.op = d.op;
        instr.rd = physGpr(tr.idx);
        instr.rs1 = rs1;
        instr.imm = imm;
        instr.size = 1;
        if (!diff_encode(d.mnemonic, row, d.mem_base_pos, instr, fasm_bytes,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

// prephorm cannot call emit_instr (it needs inphorm's kEncTable), so this
// proves the size=8 hazard still exists at encode_row level for trap regs,
// so emit_instr's size->1 force remains load-bearing. Conphorm [setcc] pins
// the real emit_instr entry point.
bool stress_setcc_zext_hazard(const InstrDesc& d, const SubInfer& sub,
                              std::string& error) {
    if (d.self_emit_kind != SelfEmitKind::SETCC_ZEXT) return true;
    const EncRow& row = always_row(sub);
    // One trap reg is enough to pin the hazard (dil).
    std::string snippet = std::string(d.fasm_mnemonic) + " dil";
    std::vector<uint8_t> fasm_bytes;
    if (!fasm_assemble(snippet, fasm_bytes, error)) return false;

    EncoderInstruction instr;
    instr.op = d.op;
    instr.rd = physGpr(x64::RDI);
    instr.size = 8;   // production SETCC_ZEXT width — must NOT match FASM
    MachBuffer mb;
    encode_row(row, instr, mb, d.mem_base_pos);
    std::vector<uint8_t> got(mb.data(), mb.data() + mb.size());
    if (got == fasm_bytes) {
        error = "`" + std::string(d.mnemonic) +
            "` SETCC_ZEXT hazard gone: encode_row(size=8,dil) unexpectedly "
            "matches FASM(`" + snippet + "`). If build_rex now Forces on "
            "size!=1, update this check + confirm emit_instr still forces "
            "size=1 for documentation; conphorm [setcc] remains the oracle.";
        return false;
    }
    // Expected wrong encoding is the legacy high-byte form (no 0x40 REX).
    if (!got.empty() && got[0] == 0x40) {
        error = "`" + std::string(d.mnemonic) +
            "` SETCC_ZEXT hazard shape changed: encode_row(size=8,dil) "
            "emits a REX but still mismatches FASM — investigate.";
        return false;
    }
    return true;
}

bool stresscheck_byte_rex(const InstrDesc& d, const InferResult& ir,
                          std::string& error) {
    error.clear();
    if (!ir.ok) return true;

    using FK = InstrDesc::FasmKind;
    switch (d.fasm_kind) {
        case FK::SETCC:
        case FK::UNARY_BY_SIZE:
        case FK::RR_BY_SIZE:
        case FK::RI_BY_SIZE:
        case FK::RI_BY_SIZE_GROUP1:
        case FK::SHIFT_BY_SIZE:
        case FK::SHIFT_BY_SIZE_IMM:
            break;
        default:
            return true;  // not a size=1 GPR byte-operand kind
    }

    const SubInfer* sub = find_size1(ir);
    if (!sub || sub->variants.empty()) {
        error = "byte-REX stress: no size=1 EncRow sub to stress";
        return false;
    }

    bool ok = false;
    switch (d.fasm_kind) {
        case FK::SETCC:
        case FK::UNARY_BY_SIZE:
            // SETCC / NEG / NOT / INC / DEC: `<mn> dil`
            ok = stress_trap_regs(d, *sub, "", NO_REG, 0, error);
            break;
        case FK::RR_BY_SIZE:
            // `<mn> dil, cl` (rs1 = rcx -- low bank, no Force of its own)
            ok = stress_trap_regs(d, *sub, ", cl", physGpr(x64::RCX), 0, error);
            break;
        case FK::RI_BY_SIZE:
        case FK::RI_BY_SIZE_GROUP1:
            // `<mn> dil, 0x42` (same imm the inference probes use)
            ok = stress_trap_regs(d, *sub, ", 0x42", NO_REG, 0x42, error);
            break;
        case FK::SHIFT_BY_SIZE:
            // `<mn> dil, cl`: the count register is implicit, so rs1 stays empty
            ok = stress_trap_regs(d, *sub, ", cl", NO_REG, 0, error);
            break;
        case FK::SHIFT_BY_SIZE_IMM:
            // `<mn> dil, 5` (imm=1 selects FASM's D0 shift-by-1 short form; inference +
            // EncRow use the C0+imm8 form with imm=5)
            ok = stress_trap_regs(d, *sub, ", 5", NO_REG, 5, error);
            break;
        default:
            return true;
    }
    if (!ok) return false;

    if (d.fasm_kind == FK::SETCC) {
        if (!stress_setcc_zext_hazard(d, *sub, error)) return false;
    }
    return true;
}
