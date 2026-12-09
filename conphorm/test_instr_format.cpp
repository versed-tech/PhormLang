// inphorm::formatInstr + code-dump listing completeness.
//
// The `dump-code=asm` listing is metadata-driven: pure x86 ops go through
// inphorm::formatInstr (which THROWS on an op with no shape), and the
// transphorm caller handles fasm_kind==UNSUPPORTED ops. Two failure modes we
// guard against here:
//   - a missing shape  -> formatInstr throws  -> dump contains an error / aborts
//   - a wrong operand slot (e.g. reading rd on a no-def CMP) -> "<none>" leaks
// A clean dump of a representative corpus must contain NEITHER. This catches a
// newly-added op that nobody taught the formatter.

#include <inphorm/encoder_instruction.h>   // EncoderInstruction
#include <inphorm/instr_format.h>          // inphorm::formatInstr
#include <inphorm/ir_ops.h>                // Op
#include <inphorm/vreg.h>                  // physGpr / physVec

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>                 // codeDumpOf

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {
void requireCleanListing(const std::string& s) {
    REQUIRE(!s.empty());
    REQUIRE(s.find("ERROR") == std::string::npos);          // compile failed
    REQUIRE(s.find("<none>") == std::string::npos);         // operand in wrong slot
    REQUIRE(s.find("int3") == std::string::npos);           // legacy unsupported-op
    REQUIRE(s.find("no listing shape") == std::string::npos); // formatInstr threw
    REQUIRE(s.find("unsupported op") == std::string::npos);
}
} // namespace

TEST_CASE("formatInstr: integer arithmetic + control flow listing is clean", "[instr_format]") {
    requireCleanListing(codeDumpOf(
        "function f(int a, int b) -> int { int t = 0; "
        "for 0..10 : i { if (a > b) { t = t + a * 3 - b; } else { t = t - int(i); } } return t; } "
        "function main() -> int { return f(7, 2); }", "asm"));
}

TEST_CASE("formatInstr: scalar FP listing is clean", "[instr_format]") {
    requireCleanListing(codeDumpOf(
        "function fp(double a, double b) -> double { double s = 0.0; "
        "for 0..8 : i { s = s + a * b - b / a; } return s; } "
        "function main() -> int { return int(fp(2.0, 3.0)); }", "asm"));
}

TEST_CASE("formatInstr: pointer/memory load-store listing is clean", "[instr_format]") {
    requireCleanListing(codeDumpOf(
        "function saxpy(double* C, double* B, double a, int n) -> void { "
        "for 0..n : j { *(C +@ j) = *(C +@ j) + a * *(B +@ j); } } "
        "function main() -> int { return 0; }", "asm"));
}

TEST_CASE("formatInstr: exact rendering of representative ops", "[instr_format]") {
    auto mk = [](Op op) { EncoderInstruction in; in.op = op; in.size = 8; return in; };
    auto fmt = [](const EncoderInstruction& in) {
        return inphorm::formatInstr(in, inphorm::InstrView::Ir);
    };

    {   // add rax, rcx
        EncoderInstruction in = mk(Op::ADD_RR); in.rd = physGpr(0); in.rs1 = physGpr(1);
        REQUIRE(fmt(in) == "add rax, rcx");
    }
    {   // imul ecx, edx -- 2-address coalesced rd==rs1; rs2 is the real
        // multiplier (the `n` in `i*n`). Must NOT render `imul ecx, ecx`.
        EncoderInstruction in = mk(Op::IMUL_RR); in.size = 4; in.rd = physGpr(1); in.rs1 = physGpr(1); in.rs2 = physGpr(2);
        REQUIRE(fmt(in) == "imul ecx, edx");
    }
    {   // add rax, rcx -- commutative op coalesced rd==rs2; the non-rd source
        // is rs1. Must NOT render `add rax, rax`.
        EncoderInstruction in = mk(Op::ADD_RR); in.rd = physGpr(0); in.rs1 = physGpr(1); in.rs2 = physGpr(0);
        REQUIRE(fmt(in) == "add rax, rcx");
    }
    {   // cmp rax, rcx  (PRE-emit_prepare is_no_def: operands in rs1/rs2,
        // rd unused -- the SSA IR shape)
        EncoderInstruction in = mk(Op::CMP_RR); in.rs1 = physGpr(0); in.rs2 = physGpr(1);
        REQUIRE(fmt(in) == "cmp rax, rcx");
    }
    {   // cmp esi, edi  (POST-emit_prepare: normalize_cmp_test_rr moved the
        // operands to rd/rs1 and cleared rs2 -- the dispatcher's `cmp rd, rs1`
        // convention. The asm dump renders this form; must NOT show `<none>`.)
        EncoderInstruction in = mk(Op::CMP_RR); in.size = 4; in.rd = physGpr(6); in.rs1 = physGpr(7);
        REQUIRE(fmt(in) == "cmp esi, edi");
    }
    {   // mov rax, 5
        EncoderInstruction in = mk(Op::MOV_RI); in.rd = physGpr(0); in.imm = 5;
        REQUIRE(fmt(in) == "mov rax, 5");
    }
    {   // push rbx  (register in rs1, not rd)
        EncoderInstruction in = mk(Op::PUSH_R); in.rs1 = physGpr(3);
        REQUIRE(fmt(in) == "push rbx");
    }
    {   // movsd xmm0, [rax + rcx*8 + 0]  (SSE load: base=rs1, index=rs2)
        EncoderInstruction in = mk(Op::MOVSD_RM); in.rd = physVec(0); in.rs1 = physGpr(0); in.rs2 = physGpr(1); in.scale = 8;
        REQUIRE(fmt(in) == "movsd xmm0, [rax + rcx*8 + 0]");
    }
    {   // mulsd xmm0, [rcx + rdx*8 + 0]  (_RM_MEM load-fold: base=rs2, index=rs3)
        EncoderInstruction in = mk(Op::MULSD_RM_MEM); in.rd = physVec(0); in.rs1 = physVec(0); in.rs2 = physGpr(1); in.rs3 = physGpr(2); in.scale = 8;
        REQUIRE(fmt(in) == "mulsd xmm0, [rcx + rdx*8 + 0]");
    }
    {   // tzcnt rax, rcx  (BMI single-source GPR ; rd is pure dest, not RMW
        // -- must NOT be rendered via the RR_SINGLE coalesce-source path).
        EncoderInstruction in = mk(Op::TZCNT_RR); in.rd = physGpr(0); in.rs1 = physGpr(1);
        REQUIRE(fmt(in) == "tzcnt rax, rcx");
    }
}

// The machine view renders what the ENCODER writes, which is where it differs from the
// IR view; each case below is a listing line an independent decoder can disagree with.
TEST_CASE("formatInstr: the machine view renders the encoded instruction", "[instr_format]") {
    auto mk = [](Op op) { EncoderInstruction in; in.op = op; in.size = 8; return in; };
    auto machine = [](const EncoderInstruction& in) {
        return inphorm::formatInstr(in, inphorm::InstrView::Machine);
    };
    {   // Load-fused ALU: 3-address in the IR, 2-address in the bytes.
        EncoderInstruction in = mk(Op::ADD_RM); in.rd = physGpr(0); in.rs1 = physGpr(12); in.rs2 = physGpr(3);
        REQUIRE(inphorm::formatInstr(in, inphorm::InstrView::Ir) == "add rax, r12, [rbx + 0]");
        REQUIRE(machine(in) == "add rax, qword [rbx + 0]");
    }
    {   // An atomic RMW shows its lock prefix, in both views.
        EncoderInstruction in = mk(Op::XADD_MR); in.rd = physGpr(1); in.rs1 = physGpr(0); in.flags = FLAG_LOCK;
        REQUIRE(machine(in) == "lock xadd qword [rcx + 0], rax");
        REQUIRE(inphorm::formatInstr(in, inphorm::InstrView::Ir) == "lock xadd qword [rcx + 0], rax");
    }
    {   // cvttsd2si r64 is REX.W whatever the IR size.
        EncoderInstruction in = mk(Op::CVTTSD2SI_RR); in.size = 4; in.rd = physGpr(0); in.rs1 = physVec(0);
        REQUIRE(machine(in) == "cvttsd2si rax, xmm0");
    }
    {   // movq / movd move the OP's width.
        EncoderInstruction q = mk(Op::MOVQ_RX); q.size = 4; q.rd = physGpr(0); q.rs1 = physVec(0);
        REQUIRE(machine(q) == "movq rax, xmm0");
        EncoderInstruction d = mk(Op::MOVD_XR); d.size = 8; d.rd = physVec(0); d.rs1 = physGpr(8);
        REQUIRE(machine(d) == "movd xmm0, r8d");
    }
    {   // An extend's size is its SOURCE width: 4 bytes, signed, is movsxd.
        EncoderInstruction in = mk(Op::MOVX_RR); in.size = 4; in.rd = physGpr(1); in.rs1 = physGpr(1);
        in.flags = FLAG_SIGNED;
        REQUIRE(machine(in) == "movsxd rcx, ecx");
    }
}

TEST_CASE("formatInstr: SETCC_ZEXT lists the byte register the encoding writes",
          "[instr_format][setcc]") {
    // Production SETCC_ZEXT: the encoding is always the byte setcc (emit_instr
    // forces size=1), whatever `size` says. Must print dil (not rdi). The zero
    // extension is a SEPARATE instruction with its own listing line,
    // so nothing is annotated here.
    auto fmt = [](const EncoderInstruction& in) {
        return inphorm::formatInstr(in, inphorm::InstrView::Machine);
    };
    {
        EncoderInstruction in;
        in.op = Op::SETE_R;
        in.rd = physGpr(7);   // rdi -> dil
        in.size = 8;
        REQUIRE(fmt(in) == "sete dil");
    }
    {
        EncoderInstruction in;
        in.op = Op::SETNE_R;
        in.rd = physGpr(4);   // rsp -> spl
        in.size = 8;
        REQUIRE(fmt(in) == "setne spl");
    }
    {
        EncoderInstruction in;
        in.op = Op::SETE_R;
        in.rd = physGpr(7);
        in.size = 1;
        REQUIRE(fmt(in) == "sete dil");
    }
    // Must never render the wide name from instr.size.
    {
        EncoderInstruction in;
        in.op = Op::SETE_R;
        in.rd = physGpr(7);
        in.size = 8;
        std::string s = fmt(in);
        REQUIRE(s.find("rdi") == std::string::npos);
        REQUIRE(s.find("dil") != std::string::npos);
    }
}
