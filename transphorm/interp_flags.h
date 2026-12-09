#pragma once
// RFLAGS as the interpreter models them: how a compare or test sets them, and
// how a condition reads them. Shared by the plain CMP/TEST/Jcc handlers and the
// fused compare-and-branch super-instructions, which must leave the same flags
// as the pair they replace -- a later block may read them.

#include <transphorm/execution_context.h>
#include <transphorm/op_registry.h>

#include <stdexcept>
#include <string>

// x86 CMP/TEST set flags at the operand width. A sub-64-bit op (size 1/2/4)
// MUST compute flags on the truncated operands: comparing the full 64-bit
// register is wrong whenever the upper bits aren't the sign-extension of the
// low bits. The canonical trigger is an extern DWORD return of 0xFFFFFFFF
// (INVALID_FILE_ATTRIBUTES) landing in RAX as 0x00000000FFFFFFFF, then
// `cmp eax, -1`: EQUAL at 32-bit, but a 64-bit compare vs -1 (0xFFFF..FFFF)
// says not-equal. CMP_RM/TEST_RM honor instr.size the same way.
static inline void setCmpFlags(CPUState& cpu, int64_t a, int64_t b, uint8_t sz) {
    if (sz == 0 || sz >= 8) {
        int64_t diff = static_cast<int64_t>(
            static_cast<uint64_t>(a) - static_cast<uint64_t>(b));
        cpu.flags.ZF = (diff == 0);
        cpu.flags.SF = (diff < 0);
        cpu.flags.CF = (static_cast<uint64_t>(a) < static_cast<uint64_t>(b));
        cpu.flags.OF = ((a ^ b) & (a ^ diff)) < 0;
        return;
    }
    unsigned bits = sz * 8u;
    uint64_t mask = (1ull << bits) - 1;
    uint64_t sign = 1ull << (bits - 1);
    uint64_t ua = static_cast<uint64_t>(a) & mask;
    uint64_t ub = static_cast<uint64_t>(b) & mask;
    uint64_t ud = (ua - ub) & mask;
    cpu.flags.ZF = (ud == 0);
    cpu.flags.SF = (ud & sign) != 0;
    cpu.flags.CF = (ua < ub);
    cpu.flags.OF = ((ua ^ ub) & (ua ^ ud) & sign) != 0;
}
// x86 INC/DEC: the flags of `src + delta` (delta = +1 / -1) at the operand
// width, CF UNCHANGED. ADD/SUB's flags are CMP's, and `src + 1` is `src - (-1)`,
// whose OF fires exactly at the width's maximum as INC's does. Without this an
// `#asm` `DEC ecx ; JNZ top` loop reads a stale ZF and runs once.
static inline void setIncDecFlags(CPUState& cpu, int64_t src, int64_t delta, uint8_t sz) {
    const bool cf = cpu.flags.CF;
    setCmpFlags(cpu, src, -delta, sz);
    cpu.flags.CF = cf;
}
static inline void setLogicFlags(CPUState& cpu, int64_t r, uint8_t sz) {
    uint64_t v = static_cast<uint64_t>(r);
    if (sz != 0 && sz < 8) {
        unsigned bits = sz * 8u;
        v &= (1ull << bits) - 1;
        cpu.flags.SF = (v & (1ull << (bits - 1))) != 0;
    } else {
        cpu.flags.SF = (static_cast<int64_t>(v) < 0);
    }
    cpu.flags.ZF = (v == 0);
    cpu.flags.OF = false;
    cpu.flags.CF = false;
}

// Single source of truth for x86 condition-code predicates. Every
// flag-consuming op family (Jcc, SETcc, CMOVcc, #asm inner Jcc) routes
// through here so a condition can't drift between families. Grouped by
// condition, not by family: E/NE (ZF), L/LE/G/GE (signed: SF vs OF),
// B/BE/A/AE (unsigned: CF), S/NS (SF), O/NO (OF), P/NP (PF).
static inline bool evalCond(const RFlags& f, Op op) {
    switch (op) {
        case Op::X86_JE:  case Op::SETE_R:  case Op::CMOVE_RR:
            return f.ZF;
        case Op::X86_JNE: case Op::SETNE_R: case Op::CMOVNE_RR:
            return !f.ZF;
        case Op::X86_JL:  case Op::SETL_R:  case Op::CMOVL_RR:
            return f.SF != f.OF;
        case Op::X86_JLE: case Op::SETLE_R: case Op::CMOVLE_RR:
            return f.ZF || (f.SF != f.OF);
        case Op::X86_JG:  case Op::SETG_R:  case Op::CMOVG_RR:
            return !f.ZF && (f.SF == f.OF);
        case Op::X86_JGE: case Op::SETGE_R: case Op::CMOVGE_RR:
            return f.SF == f.OF;
        case Op::X86_JB:  case Op::SETB_R:  case Op::CMOVB_RR:
            return f.CF;
        case Op::X86_JBE: case Op::SETBE_R: case Op::CMOVBE_RR:
            return f.CF || f.ZF;
        case Op::X86_JA:  case Op::SETA_R:  case Op::CMOVA_RR:
            return !f.CF && !f.ZF;
        case Op::X86_JAE: case Op::SETAE_R: case Op::CMOVAE_RR:
            return !f.CF;
        case Op::X86_JS:  case Op::SETS_R:  case Op::CMOVS_RR:
            return f.SF;
        case Op::X86_JNS: case Op::SETNS_R: case Op::CMOVNS_RR:
            return !f.SF;
        case Op::CMOVO_RR:
            return f.OF;
        case Op::CMOVNO_RR:
            return !f.OF;
        case Op::CMOVP_RR:
            return f.PF;
        case Op::CMOVNP_RR:
            return !f.PF;
        default:
            throw std::runtime_error("evalCond: unexpected op " +
                std::string(opToString(op)));
    }
}
