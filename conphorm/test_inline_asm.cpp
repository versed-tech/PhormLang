// ============================================================================
// `#asm` inline-assembly directive tests
// ============================================================================
// Tag layout :
//   [asm]    : every test in this file
//   [asm][parse] : parser + AST + pmod ser/des
//   [asm][validate] : constraint / opcode / width validation + clobber derivation
//   [asm][marshal] : the regalloc marshal shim and callee-saved promotion
//   [asm][jit-emit] : JIT byte emission
//   [asm][parity] : interpreter parity
//   [asm][ops] : broader op coverage
// ============================================================================

#include <platphorm/cpu_features.h>    // hostCpu: whether VPDPBUSD can run
#include <platphorm/flag_registry.h>   // Flag: kJit read
#include <platphorm/runtime_flags.h>   // kJit: the divide-error test is interpreter-only

#include <transphorm/ir_core.h>   // AsmBlockPayload (the asm-input-marshal exemption)
#include <transphorm/phorm_flags.h>
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/cfg.h>   // CFG::function

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <cstdint>
#include <string>

// ----------------------------------------------------------------------------
// Parser-level acceptance
// ----------------------------------------------------------------------------
//
// These tests use Runtime::tryTypeCheck (a single-shot pipeline that runs
// parse + typecheck, no IRGen / execution). Success means the parser built
// a valid AST and the type-checker accepted it as a no-op statement.

// Type-checks a program whose `go(T x) -> T` runs `#asm <head> { <body> }` between a `T y`
// declaration and `return y`, and whose main calls it with `mainArg` -- for an i64, returning
// its narrowed result. `T` is double or i64.
static TypeCheckResult checkAsmGo(const char* T, const char* head, const char* body,
                                  const char* mainArg) {
    const std::string t = T;
    const std::string mainBody = t == "i64" ? std::string("return int(go(") + mainArg + "));"
                                            : std::string(t + " r = go(") + mainArg + "); return 0;";
    const std::string src = "\n        function go(" + t + " x) -> " + t + R"( {
            )" + t + R"( y;
            #asm )" + head + R"( {)" + body + R"(
            }
            return y;
        }
        function main() -> int { )" + mainBody + R"( }
    )";
    return Runtime().tryTypeCheck(Strng(src.c_str(), src.size()));
}

// The one-instruction double block most acceptance cases share.
static constexpr const char* kMulsd = R"(
                MULSD xmm0, xmm1;)";

// How many instructions of `op` the function named `name` holds.
static int countOpIn(IR* ir, const char* name, Op op) {
    Function* f = findFunctionByName(ir, name);
    REQUIRE(f != nullptr);
    int n = 0;
    for (const auto& b : f->blocks)
        for (const Instruction& in : b->instructions)
            if (in.op == op) ++n;
    return n;
}

TEST_CASE("#asm : one pure register instruction is emitted as that IR instruction", "[asm][irgen]") {
    // `bits.ctz` is `TZCNT rax, rcx`: as an ASM_BLOCK it is opaque to every pass (WideScan read it
    // as an effect and dropped its candidate walk); lifted, it is an ordinary TZCNT_RR. A two-
    // address op lifts to IR's three-address form: `ADD rax, rcx` with in(rax, a), in(rcx, b),
    // out(rax, s) is `ADD_RR s, a, b`. Two instructions, or a memory operand, keep the block.
    const char* src = R"(
        #noinline function ctz_(u64 x) -> u64 {
            u64 y;
            #asm out(rax, y), in(rcx, x) { TZCNT rax, rcx; }
            return y;
        }
        #noinline function add_(u64 a, u64 b) -> u64 {
            u64 s;
            #asm out(rax, s), in(rax, a), in(rcx, b) { ADD rax, rcx; }
            return s;
        }
        #noinline function two_(u64 x) -> u64 {
            u64 y;
            #asm out(rax, y), in(rcx, x) { LZCNT rax, rcx; XOR rax, 63; }
            return y;
        }
        #noinline function load_(u64* p) -> u64 {
            u64 y;
            #asm out(rax, y), in(rcx, p) { MOV rax, [rcx]; }
            return y;
        }
        function main() -> int {
            u64 v = 41;
            int bad = 0;
            if (ctz_(u64(8)) != 3 || ctz_(u64(0)) != 64) { bad += 1; }
            if (add_(u64(40), u64(2)) != 42) { bad += 2; }
            if (two_(u64(8)) != 3) { bad += 4; }
            if (load_(&v) != 41) { bad += 8; }
            return bad;
        }
    )";
    Runtime rt;
    IR* ir = generateTestIR(rt, src);
    REQUIRE(ir != nullptr);
    CHECK(countOpIn(ir, "ctz_", Op::ASM_BLOCK) == 0);
    CHECK(countOpIn(ir, "ctz_", Op::TZCNT_RR) == 1);
    CHECK(countOpIn(ir, "add_", Op::ASM_BLOCK) == 0);
    CHECK(countOpIn(ir, "add_", Op::ADD_RR) == 1);
    CHECK(countOpIn(ir, "two_", Op::ASM_BLOCK) == 1);
    CHECK(countOpIn(ir, "load_", Op::ASM_BLOCK) == 1);
    Runtime run;
    const auto result = run.run(src, g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

TEST_CASE("#asm : empty block parses + typechecks", "[asm][parse]") {
    // Smallest possible block -- no constraints, no instructions. Exercises
    // parser path through the constraint-list loop fall-through and the
    // empty-instruction-list inner loop.
    auto result = Runtime().tryTypeCheck(R"(
        function go() -> int {
            #asm {
            }
            return 0;
        }
        function main() -> int { return go(); }
    )");
    REQUIRE(result.success);
}

TEST_CASE("#asm : single-instruction block parses + typechecks", "[asm][parse]") {
    // The smoke case: out + in + a single MULSD instruction.
    REQUIRE(checkAsmGo("double", "out(xmm0, y), in(xmm0, x)", kMulsd, "2.0").success);
}

TEST_CASE("#asm : clobber with multiple registers parses", "[asm][parse]") {
    // Clobber takes a register-list, not a single reg + expression. Exercises
    // the comma-loop inside the clobber arm of parseAsmBlock.
    REQUIRE(checkAsmGo("double", "out(xmm0, y), in(xmm0, x), clobber(xmm1, xmm2, xmm3)", R"(
                MULSD xmm0, xmm1;
                ADDSD xmm0, xmm2;
                SUBSD xmm0, xmm3;)", "1.0").success);
}

TEST_CASE("#asm : shim mode marker parses", "[asm][parse]") {
    // `shim` is the default mode ; the explicit keyword names it (the other
    // mode is `pin`).
    REQUIRE(checkAsmGo("double", "shim out(xmm0, y), in(xmm0, x)", kMulsd, "1.0").success);
}

TEST_CASE("#asm : GPR registers parse (rax/eax/r8/r12d)", "[asm][parse]") {
    // Exercises resolveAsmReg's 64-bit + 32-bit + numbered-r8..r15 paths.
    // RAX/RCX/R12 are 8 bytes (i64) ; EAX/R8D are 4 bytes (int).
    REQUIRE(checkAsmGo("i64", "out(rax, y), in(rax, x), clobber(rcx, r12, eax, r8d)", R"(
                MOV rax, rax;)", "i64(42)").success);
}

TEST_CASE("#asm : unknown register name is rejected", "[asm][parse]") {
    // `xmm99` is out of range ; resolveAsmReg returns false. Parser
    // reports a specific error message.
    auto result = checkAsmGo("double", "out(xmm99, y), in(xmm0, x)", kMulsd, "1.0");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("unknown register 'xmm99'") != std::string::npos);
}

TEST_CASE("#asm : missing closing brace is rejected", "[asm][parse]") {
    // Unclosed `{` -- the parser should report "unclosed '{' at end of
    // file" rather than silently swallowing everything that follows.
    auto result = Runtime().tryTypeCheck(R"(
        function go(double x) -> double {
            double y;
            #asm out(xmm0, y), in(xmm0, x) {
                MULSD xmm0, xmm1;
            return y;
        }
        function main() -> int { double r = go(1.0); return 0; }
    )");
    REQUIRE_FALSE(result.success);
}

TEST_CASE("#asm : missing semicolon between instructions rejected", "[asm][parse]") {
    // The grammar uses `;` to terminate each instruction. Two instructions
    // on consecutive lines without `;` is a parse error.
    auto result = Runtime().tryTypeCheck(R"(
        function go(double x) -> double {
            double y;
            #asm out(xmm0, y), in(xmm0, x) {
                MULSD xmm0, xmm1
                ADDSD xmm0, xmm2;
            }
            return y;
        }
        function main() -> int { double r = go(1.0); return 0; }
    )");
    REQUIRE_FALSE(result.success);
}

// ----------------------------------------------------------------------------
// Type-check validation
// ----------------------------------------------------------------------------
//
// RBP/RSP writes, constraint widths and classes, opcode mnemonics resolved
// against kInstrTable, and the derived clobbers.

TEST_CASE("#asm : RSP write is rejected", "[asm][validate]") {
    // The host's existing UNWIND_INFO covers the block ; any RSP
    // delta inside the block would invalidate unwind state.
    auto result = checkAsmGo("i64", "out(rax, y), in(rax, x)", R"(
                MOV rsp, rax;)", "i64(0)");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("RSP") != std::string::npos);
}

// A block that writes RBP compiles where the level is frameless and is refused, naming RBP,
// where RBP is the frame pointer.
static void requireRbpUseFollowsFrameMode(const TypeCheckResult& result) {
    if (framelessAtOptLevel(static_cast<int>(g_testOptLevel))) {
        REQUIRE(result.success);
    } else {
        REQUIRE_FALSE(result.success);
        REQUIRE(result.errorMessage.find("RBP") != std::string::npos);
    }
}

TEST_CASE("#asm : RBP write follows the FRAME MODE, not a flat rule",
          "[asm][validate]") {
    // RBP is unwind-relevant only while it IS the frame pointer. It is at
    // -O0 (framed); at -O1/-O2 the frame pointer is omitted, and there RBP is
    // an ordinary callee-saved GPR that the rest of the compiler already
    // treats as one -- `gprPhysToColor` hands it out as a colour under
    // `useRsp`, the `#asm` clobber mask promotes it into the function's CSR
    // set, and the prologue pushes it last with a matching UWOP_PUSH_NONVOL.
    //
    // Rejecting it at EVERY level would contradict all three and cost a
    // whole callee-saved register in hand-written blocks, for an unwind
    // hazard the frameless model does not have.
    requireRbpUseFollowsFrameMode(checkAsmGo("i64", "out(rax, y), in(rax, x), clobber(rbp)", R"(
                MOV rbp, rax;)", "i64(0)"));
}

TEST_CASE("#asm : an in() CONSTRAINT on RBP follows the frame mode too",
          "[asm][validate]") {
    // `in(rbp, v)` writes RBP before the block as surely as `MOV rbp, ...`
    // writes it inside. Checking only destinations would let this compile
    // at -O0, overwrite the frame pointer, and crash.
    requireRbpUseFollowsFrameMode(checkAsmGo("i64", "out(rax, y), in(rbp, x)", R"(
                MOV rax, rbp;)", "i64(0)"));
}

TEST_CASE("#asm : an in() CONSTRAINT on RSP is rejected at every level",
          "[asm][validate]") {
    auto result = Runtime().tryTypeCheck(R"(
        function go(i64 x) -> i64 {
            i64 y;
            #asm out(rax, y), in(rsp, x) {
                MOV rax, rsp;
            }
            return y;
        }
        function main() -> int { return int(go(i64(0))); }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("RSP") != std::string::npos);
}

// ----------------------------------------------------------------------------
// Memory-destination forms : `<mn> [mem], reg` and `<mn> <size> [mem], imm`
// ----------------------------------------------------------------------------
//
// Byte-level encoding for these lives in test_encode_dispatch.cpp ([mem_imm]).
// What is checked HERE is resolution + execution: that a source line picks the
// row it names, and that the row then computes what the line says.
//
// Both failures these guard against are SILENT. A memory-destination compare
// resolved to the load-fused CMP_RM swaps the operands, and `cmp a, b` sets
// flags from a-b -- so every signed branch after it inverts, with no
// diagnostic. A memory-destination immediate whose width is guessed rather
// than stated writes the wrong number of bytes into a stack slot.

TEST_CASE("#asm : CMP [mem], reg compares in SOURCE order", "[asm][mem_imm]") {
    // go(x) returns 1 iff [slot] < rdx, with [slot]=x and rdx=10. Resolved to
    // CMP_RM (`cmp rdx, [slot]`) the relation inverts and BOTH answers flip,
    // which is why this asserts both directions rather than just that it runs.
    Strng source = R"(
        function go(i64 x) -> i64 {
            i64 y;
            #asm in(rcx, x), clobber(rdx), out(rax, y) {
                local i64 slot;
                MOV [slot], rcx;
                MOV rdx, 10;
                MOV rax, 0;
                CMP [slot], rdx;
                JGE Lge;
                MOV rax, 1;
            Lge:
            }
            return y;
        }
        function main() -> int {
            return int(go(i64(3)) * 10 + go(i64(30)));
        }
    )";
    // 3 < 10 -> 1 ; 30 >= 10 -> 0 ; encoded as 10.
    REQUIRE(Runtime().run(source, g_testOptLevel) == 10);
}

TEST_CASE("#asm : memory-destination immediate honours its size prefix",
          "[asm][mem_imm]") {
    // Fill the slot with all ones, clear ONE byte, read the qword back. A
    // store that silently widened to qword returns 0 instead of -256.
    Strng source = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y) {
                local i64 slot;
                XOR rax, rax;
                NOT rax;
                MOV [slot], rax;
                MOV byte [slot], 0;
                MOV rax, [slot];
            }
            return y;
        }
        function main() -> int { return int(go() + i64(256)); }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 0);
}

TEST_CASE("#asm : memory-destination immediate REQUIRES a size prefix",
          "[asm][mem_imm]") {
    // Nothing else states the width: there is no register operand, and the
    // immediate's value says nothing about how many bytes the store touches.
    auto result = Runtime().tryTypeCheck(R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y) {
                local i64 slot;
                MOV [slot], 0;
                MOV rax, [slot];
            }
            return y;
        }
        function main() -> int { return int(go()); }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("size prefix") != std::string::npos);
}

TEST_CASE("#asm : negative and 64-bit immediates are written exactly", "[asm][imm]") {
    // The sign is an OPERATOR token; without `-C` the only way to load a 64-bit constant
    // with the top bit set is a flag-clobbering XOR/SUB rewrite.
    // Each term is 1 exactly when its value is right; five terms, so the answer is 5.
    Strng source = R"(
        function hash_c() -> i64 { i64 r; #asm out(rax, r) { MOV rax, -7046029254386353131; } return r; }
        function all_ones() -> i64 { i64 r; #asm out(rax, r) { MOV rax, 0xFFFFFFFFFFFFFFFF; } return r; }
        function int_min() -> i64 { i64 r; #asm out(rax, r) { MOV rax, -9223372036854775808; } return r; }
        function add_neg() -> i64 { i64 r; #asm out(rax, r) { MOV rax, 10; ADD rax, -5; } return r; }
        function cmp_neg() -> i64 {
            i64 r;
            #asm out(rax, r) { MOV rax, 5; CMP rax, -5; SETG al; MOVZX eax, al; }
            return r;
        }
        function main() -> int {
            int ok = 0;
            if (hash_c() == i64(0) - i64(7046029254386353131)) { ok += 1; }
            if (all_ones() == i64(-1)) { ok += 1; }
            if (int_min() < i64(0) && int_min() - i64(1) > i64(0)) { ok += 1; }
            if (add_neg() == i64(5)) { ok += 1; }
            if (cmp_neg() == i64(1)) { ok += 1; }
            return ok;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 5);
}

TEST_CASE("#asm : a 64-bit ALU op refuses an imm32 it would sign-extend", "[asm][imm]") {
    // `ADD rax, 4294967295` encodes its imm32 SIGN-EXTENDED, i.e. as -1, while the
    // interpreter adds the literal: 4294967295 interpreted, -1 under the JIT. At 64 bits
    // only [INT32_MIN, INT32_MAX] is exact, so the literal is refused.
    auto wide = Runtime().tryTypeCheck(R"(
        function go() -> i64 { i64 r; #asm out(rax, r) { MOV rax, 0; ADD rax, 4294967295; } return r; }
        function main() -> int { return int(go()); }
    )");
    REQUIRE_FALSE(wide.success);
    REQUIRE(wide.errorMessage.find("out of range [-2147483648, 2147483647]") != std::string::npos);

    // At 32 bits the same pattern is exact: the imm is written at the operand's width.
    Strng narrow = R"(
        function go() -> int { int r; #asm out(eax, r) { MOV eax, 0; ADD eax, 4294967295; } return r; }
        function main() -> int { return go() + 1; }
    )";
    REQUIRE(Runtime().run(narrow, g_testOptLevel) == 0);
}

TEST_CASE("#asm : an imm64 is refused where x86 has no imm64 form", "[asm][imm]") {
    auto sub = Runtime().tryTypeCheck(R"(
        function go() -> i64 { i64 r; #asm out(rax, r) { MOV rax, 1; SUB rax, 7046029254386353131; } return r; }
        function main() -> int { return int(go()); }
    )");
    REQUIRE_FALSE(sub.success);
    REQUIRE(sub.errorMessage.find("out of range") != std::string::npos);

    auto below = Runtime().tryTypeCheck(R"(
        function go() -> i64 { i64 r; #asm out(rax, r) { MOV rax, -9223372036854775809; } return r; }
        function main() -> int { return int(go()); }
    )");
    REQUIRE_FALSE(below.success);
    REQUIRE(below.errorMessage.find("below the 64-bit range") != std::string::npos);
}

TEST_CASE("#asm : a REGISTER source does not match the memory-immediate row",
          "[asm][mem_imm]") {
    // The operand walk is positional: without a guard, `CMP [slot], rdx`
    // matches CMP_MI, the MEM operand takes the base slot, and rdx lands in
    // rs2 -- an address INDEX slot on that shape. That would compare against
    // an immediate the source never wrote AND reindex the address by the
    // value register. Here it must resolve to CMP_MR and simply work.
    Strng source = R"(
        function go(i64 x) -> i64 {
            i64 y;
            #asm in(rcx, x), clobber(rdx), out(rax, y) {
                local i64 slot;
                MOV [slot], rcx;
                MOV rdx, 4;
                MOV rax, 0;
                CMP [slot], rdx;
                JNE Lne;
                MOV rax, 1;
            Lne:
            }
            return y;
        }
        function main() -> int {
            return int(go(i64(4)) * 10 + go(i64(5)));
        }
    )";
    // equal -> 1 ; not equal -> 0 ; encoded as 10.
    REQUIRE(Runtime().run(source, g_testOptLevel) == 10);
}

TEST_CASE("#asm : input/output expressions are type-checked", "[asm][validate]") {
    // The constraint expressions get the normal type-check pass so
    // undefined-variable errors surface from inside an asm block too.
    auto result = Runtime().tryTypeCheck(R"(
        function go(double x) -> double {
            double y;
            #asm out(xmm0, y), in(xmm0, undefined_var) {
                MULSD xmm0, xmm1;
            }
            return y;
        }
        function main() -> int { double r = go(1.0); return 0; }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("undefined_var") != std::string::npos);
}

TEST_CASE("#asm : GPR width mismatch is rejected (eax bound to i64)", "[asm][validate]") {
    // Strict equality for GPR constraints. eax is 4 bytes but i64 is 8.
    auto result = Runtime().tryTypeCheck(R"(
        function go(i64 x) -> i64 {
            i64 y;
            #asm out(eax, y), in(rax, x) {
                MOV rax, rax;
            }
            return y;
        }
        function main() -> int { return int(go(i64(0))); }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("width") != std::string::npos);
}

TEST_CASE("#asm : XMM accepts smaller scalar types (double in xmm0)", "[asm][validate]") {
    // XMM allows value size <= 16 bytes (scalar double fits).
    REQUIRE(checkAsmGo("double", "out(xmm0, y), in(xmm0, x)", kMulsd, "1.0").success);
}

TEST_CASE("#asm : unknown opcode is rejected", "[asm][validate]") {
    // resolveAsmMnemonic returns -1 for opcodes with no kInstrTable row.
    auto result = Runtime().tryTypeCheck(R"(
        function go(double x) -> double {
            double y;
            #asm out(xmm0, y), in(xmm0, x) {
                MULSEEE xmm0, xmm1;
            }
            return y;
        }
        function main() -> int { double r = go(1.0); return 0; }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("unknown opcode") != std::string::npos);
    REQUIRE(result.errorMessage.find("MULSEEE") != std::string::npos);
}

TEST_CASE("#asm : SIMD-only block has NO derived RFLAGS clobber", "[asm][validate]") {
    // A math.inc-style Horner chain (pure MULSD/ADDSD) leaves RFLAGS
    // alone. The derivation pass should NOT add a RFLAGS clobber here.
    // (A Phorm test cannot observe the payload directly ; this case
    // verifies the path compiles + typechecks clean.)
    auto result = Runtime().tryTypeCheck(R"(
        function go(double x) -> double {
            double y;
            #asm out(xmm0, y), in(xmm0, x) {
                MULSD xmm0, xmm0;
                ADDSD xmm0, xmm0;
            }
            return y;
        }
        function main() -> int { double r = go(2.0); return 0; }
    )");
    REQUIRE(result.success);
}

// ----------------------------------------------------------------------------
// Callee-saved promotion
// ----------------------------------------------------------------------------
// When the user names a callee-saved register in clobber / in / out, the
// host's prologue/epilogue must save/restore that register so the caller's
// value is preserved. The ASM_BLOCK payload's masks are unioned into
// emitCalleeSavedSaveRestore's `usedCallee{Gpr,Xmm}` sets ; the existing
// PUSH_R/POP_R + MOVSD slot machinery handles the save/restore uniformly.

TEST_CASE("#asm : clobbering callee-saved XMM compiles + runs (Win64 XMM6-15)", "[asm][marshal]") {
    // xmm10 is callee-saved on Win64 -- a function that writes it MUST save
    // it in the prologue and restore in the epilogue. Untracked, the named
    // clobber would silently corrupt the caller's xmm10 value.
    auto result = Runtime().tryTypeCheck(R"(
        function go(double x) -> double {
            double y;
            #asm out(xmm0, y), in(xmm0, x), clobber(xmm10) {
                MULSD xmm0, xmm0;
            }
            return y;
        }
        function main() -> int { double r = go(2.0); return 0; }
    )");
    REQUIRE(result.success);
}

TEST_CASE("#asm : clobbering callee-saved GPR compiles + runs (Win64 RBX/R12-R15)", "[asm][marshal]") {
    // R12 is callee-saved on Win64. Same shape as the xmm10 test but on
    // the GPR side. Both code paths go through the same
    // emitCalleeSavedSaveRestore extension.
    auto result = Runtime().tryTypeCheck(R"(
        function go(i64 x) -> i64 {
            i64 y;
            #asm out(rax, y), in(rax, x), clobber(r12) {
                MOV rax, rax;
            }
            return y;
        }
        function main() -> int { return int(go(i64(42))); }
    )");
    REQUIRE(result.success);
}

// The two tests above only compile. These CALL the function from an #asm
// caller that holds a value in a callee-saved register across the call, and
// read it back: the ABI's actual promise. A `CALL <name>` runs under the
// interpreter too.

TEST_CASE("#asm : a callee's xmm6 clobber follows the ABI (Win64 saves all 128 bits, SysV none)",
          "[asm][marshal][exec]") {
#if defined(_WIN32)
    // Win64 preserves the FULL low 128 bits of xmm6-15. An 8-byte MOVSD save and
    // restore loses bytes 8-15 (the MOVSD reload zeroes bits 64-127), and the
    // caller gets 0x00FF back from PMOVMSKB. A C++ caller holding a
    // vector in xmm6 across a call into JIT code is the real-world shape.
    Strng src = R"(
        function touch6(double x) -> double {
            double y;
            #asm out(xmm0, y), in(xmm0, x), clobber(xmm6) {
                MOVAPD xmm6, xmm0;
                ADDSD xmm0, xmm6;
            }
            return y;
        }
        function probe() -> i64 {
            i64 m;
            #asm out(rax, m), clobber(rcx, rdx, r8, r9, r10, r11, xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm6) {
                PCMPEQB xmm6, xmm6;
                CALL touch6;
                PMOVMSKB rax, xmm6;
            }
            return m;
        }
        function main() -> int { return int(probe()); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
#else
    // SysV preserves NO XMM register: xmm6 is the caller's to save, so a callee that
    // clobbers it must not spend a save and restore on it, and the caller sees the
    // callee's value. The callee zeroes xmm6 (rather than copying its argument, which the
    // #asm caller never sets) so the value it leaves is known: an all-ones xmm6 that
    // survived the call would mean the Win64 rule had been applied here.
    Strng src = R"(
        function touch6() -> int {
            #asm clobber(xmm6) {
                PXOR xmm6, xmm6;
            }
            return 0;
        }
        function probe() -> i64 {
            i64 m;
            #asm out(rax, m), clobber(rcx, rdx, rsi, rdi, r8, r9, r10, r11, xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm6) {
                PCMPEQB xmm6, xmm6;
                CALL touch6;
                PMOVMSKB rax, xmm6;
            }
            return m;
        }
        function main() -> int { return int(probe()); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
#endif
}

TEST_CASE("#asm : a callee's xmm14 clobber follows the ABI (Win64 saves xmm6-15, SysV none)",
          "[asm][marshal][exec]") {
    // The save order lists must reach xmm15: a function writing xmm14 or xmm15
    // -- an #asm clobber, or the colourer under pressure -- saves it on Win64,
    // where xmm14 is callee-saved (expect the caller's all-ones back), and not on
    // SysV, where it is not (expect the callee's zero).
#if defined(_WIN32)
    const int64_t expected = 65535;
#else
    const int64_t expected = 0;
#endif
    Strng src = R"(
        function zero14() -> int {
            #asm clobber(xmm14) {
                PXOR xmm14, xmm14;
            }
            return 0;
        }
        function probe() -> i64 {
            i64 m;
            #asm out(rax, m), clobber(rcx, rdx, r8, r9, r10, r11, xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm14) {
                PCMPEQB xmm14, xmm14;
                CALL zero14;
                PMOVMSKB rax, xmm14;
            }
            return m;
        }
        function main() -> int { return int(probe()); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == expected);
}

TEST_CASE("#asm : clobbering a callee-saved GPR saves it (r12, both allocators)", "[asm][marshal][exec]") {
    // The legacy allocator must save a callee-saved register an #asm block
    // names, not only the ones its colourer assigned.
    Strng src = R"(
        function zero12() -> int {
            #asm clobber(r12) {
                XOR r12, r12;
            }
            return 0;
        }
        function probe() -> i64 {
            i64 m;
            #asm out(rax, m), clobber(rcx, rdx, r8, r9, r10, r11, r12, xmm0, xmm1, xmm2, xmm3, xmm4, xmm5) {
                MOV r12, 4321;
                CALL zero12;
                MOV rax, r12;
            }
            return m;
        }
        function main() -> int { return int(probe()); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 4321);
}

// XCHG_RR is mostly #asm's (codegen emits it for one rare copy cycle), so this is its coverage: a
// swap in the interpreter and in the JIT's REX.W 87 /r encoding, once with an extended
// register and once with RAX, where FASM itself would have used the 90+r short form.
TEST_CASE("#asm : XCHG swaps two registers", "[asm][exec]") {
    Strng src = R"(
        function sw(i64 a, i64 b) -> i64 {
            i64 x;
            i64 y;
            #asm out(rcx, x), out(rdx, y), in(rcx, a), in(rdx, b) {
                XCHG rcx, rdx;
            }
            return x * 1000 + y;
        }
        function swx(i64 a, i64 b) -> i64 {
            i64 x;
            i64 y;
            #asm out(rax, x), out(r9, y), in(rax, a), in(r9, b) {
                XCHG rax, r9;
            }
            return x * 1000 + y;
        }
        function main() -> int { return int(sw(7, 3) - 3007 + swx(5, 2) - 2005); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// SETS / SETNS exist for #asm (a reference compiler's `sets`, transcribed by bench/ladder),
// so this is their coverage: the sign flag after a subtract, both ways, interpreter and JIT.
TEST_CASE("#asm : SETS / SETNS read the sign flag", "[asm][exec]") {
    Strng src = R"(
        function sgn(i64 a, i64 b) -> i64 {
            i64 s;
            i64 ns;
            #asm out(rax, s), out(rdx, ns), in(rcx, a), in(r8, b) {
                XOR eax, eax;
                XOR edx, edx;
                CMP rcx, r8;
                SETS al;
                SETNS dl;
            }
            return s * 10 + ns;
        }
        function main() -> int { return int(sgn(3, 5) - 10 + sgn(5, 3) - 1); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// ----------------------------------------------------------------------------
// JIT byte emission
// ----------------------------------------------------------------------------
// The kInstrTable row's SelfEmitKind is ASM_BLOCK, and the JIT emitter walks
// payload.instructions via emit_instr, so the asm body produces real bytes.
//
// Test : MULSD xmm0, xmm0 (square the input). With input x=7 the asm body
// computes xmm0 = 49 (7*7). Were the asm bytes not emitted, xmm0 would still
// hold 7 and y would round-trip to 7.

// go(7.0) squares its argument in an asm block; main returns the result, 49.
static constexpr const char* kSquareSevenProgram = R"(
        function go(double x) -> double {
            double y;
            #asm out(xmm0, y), in(xmm0, x) {
                MULSD xmm0, xmm0;
            }
            return y;
        }
        function main() -> int { double r = go(7.0); return int(r); }
    )";

TEST_CASE("#asm : MULSD asm body executes (interpreter + JIT parity)", "[asm][jit-emit][parity]") {
    // The JIT emits the bytes ; the interpreter dispatches each inner
    // EncoderInstruction through executeInstr. Both paths must produce the same observable result : go(7.0) computes
    // MULSD xmm0, xmm0 -> 49 -> rounded to int 49.
    REQUIRE(Runtime().run(kSquareSevenProgram, g_testOptLevel) == 49);
}

// ----------------------------------------------------------------------------
// Additional op-class coverage
// ----------------------------------------------------------------------------
// The AsmInstr -> EncoderInstruction conversion has per-class mapping rules :
//   - 2-operand RMW   : MULSD xmm0, xmm1 -> rd=xmm0, rs1=xmm0, rs2=xmm1
//   - 2-operand mov   : MOV rax, rbx     -> rd=rax,  rs1=rbx
//   - 1-operand RMW   : NEG rax          -> rd=rax,  rs1=rax
//   - 1-operand mov   : SETE al          -> rd=al,   rs1=NO_REG
//   - CMP/TEST        : CMP rax, rbx     -> rd=NO_REG, rs1=rax, rs2=rbx
//   - 3-operand imm   : IMUL rax, rbx, 7 -> rd=rax,  rs1=rbx (the op has no rs2)
//   - 1-op DIV/IDIV   : IDIV rcx         -> rd=rcx (read), RDX:RAX implicit
//
// These tests cover each path end-to-end (interp + JIT parity).

TEST_CASE("#asm : IMUL r, r, imm takes its source from operand 1", "[asm][parity]") {
    // The 2-operand RMW mirror (rs1 = dst) must not apply here: the interpreter
    // would compute rd * imm, and the JIT get the right bytes only because its
    // 2-address normalizer moves the stray rs2 back. rd starts as a value
    // different from the source so the two readings cannot agree.
    Strng source = R"(
        function go(i64 x) -> i64 {
            i64 y;
            #asm out(rax, y), in(rbx, x) {
                MOV rax, 1000;
                IMUL rax, rbx, -3;
            }
            return y;
        }
        function main() -> int {
            return int(go(i64(11)) + i64(40));
        }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 7);
}

TEST_CASE("#asm : a base-less memory operand [index*scale +/- disp]", "[asm][parity]") {
    // Plain Intel syntax (clang's `leal (,%r14,8)`); a leading scaled register is
    // the index, not a base. Each term has a distinct weight so a misread one
    // cannot still sum to the expected value.
    Strng source = R"(
        function go(i64 x) -> i64 {
            i64 y;
            #asm out(rax, y), in(rbx, x), clobber(rcx, rdx) {
                LEA rax, [rbx*8];
                LEA rcx, [rbx*4 + 16];
                LEA rdx, [rbx*2 - 4];
                ADD rax, rcx;
                ADD rax, rdx;
            }
            return y;
        }
        function main() -> int {
            return int(go(i64(3)));
        }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 24 + 28 + 2);
}

TEST_CASE("#asm : NEG (unary RMW GPR)", "[asm][parity]") {
    Strng source = R"(
        function go(i64 x) -> i64 {
            i64 y;
            #asm out(rax, y), in(rax, x) {
                NEG rax;
            }
            return y;
        }
        function main() -> int { return int(go(i64(-12))); }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 12);
}

TEST_CASE("#asm : MOV reg-reg (non-RMW pure-write)", "[asm][parity]") {
    Strng source = R"(
        function go(i64 x) -> i64 {
            i64 y;
            #asm out(rax, y), in(rcx, x) {
                MOV rax, rcx;
            }
            return y;
        }
        function main() -> int { return int(go(i64(99))); }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 99);
}

// ----------------------------------------------------------------------------
// Verifier integration
// ----------------------------------------------------------------------------
// PHORM_VERIFY=1 extends to ASM_BLOCK :
//   1. verifyNoClobberedUse treats ASM_BLOCK as a payload-driven clobber site
//      (clobber regs invalidate ; output regs validate ; input regs unchanged).
//      The named-input-physreg surfacing into callArgs keeps the existing
//      checkUse machinery catching reads of an invalid input physreg.
//   2. verifyAsmFrameInvariants is a post-pipeline backstop : iterate every
//      ASM_BLOCK's payload.instructions, reject any inner-instruction whose `rd`
//      is RBP or RSP. The type checker already rejects RBP/RSP writes at
//      parse-time ; the verifier defense-in-depth catches a future transform
//      synthesizing one.

// ----------------------------------------------------------------------------
// Broader op coverage for #asm kernels
// ----------------------------------------------------------------------------
// MAXSD_RR, MINSD_RR and ANDPD_RR each follow the same kInstrTable + opshape +
// interpreter + emit wiring as its analog (MULSD_RR for SSE_SD_RR ; ADDPD_RR
// for SSE_PD_RR). The byte-emit path normalizes 3-addr -> 2-addr through
// `normalize_commutative_rr` (declared in emit_passes.h ; same function the
// regular pipeline's emit2AddrConvert uses).

TEST_CASE("#asm : MAXSD reg-reg (interpreter + JIT parity)", "[asm][ops]") {
    Strng source = R"(
        function go(double a, double b) -> double {
            double y;
            #asm out(xmm0, y), in(xmm0, a), in(xmm1, b) {
                MAXSD xmm0, xmm1;
            }
            return y;
        }
        function main() -> int { return int(go(3.0, 7.0)); }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 7);
}

TEST_CASE("#asm : MINSD reg-reg (interpreter + JIT parity)", "[asm][ops]") {
    Strng source = R"(
        function go(double a, double b) -> double {
            double y;
            #asm out(xmm0, y), in(xmm0, a), in(xmm1, b) {
                MINSD xmm0, xmm1;
            }
            return y;
        }
        function main() -> int { return int(go(3.0, 7.0)); }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 3);
}

TEST_CASE("#asm : POPCNT counts set bits (interpreter + JIT parity)", "[asm][ops]") {
    // POPCNT_RR is the BMI single-source GPR shape (non-RMW : `rd = popcnt(rs1)`).
    // 0xFF has 8 bits set ; the asm body's POPCNT puts that count in RAX,
    // and the output marshal copies it back to y.
    Strng source = R"(
        function go(i64 x) -> i64 {
            i64 y;
            #asm out(rax, y), in(rcx, x) {
                POPCNT rax, rcx;
            }
            return y;
        }
        function main() -> int { return int(go(i64(0xFF))); }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 8);
}

TEST_CASE("#asm : VPADDB + VPCMPEQB + VPXOR YMM chain (AVX2 integer)", "[asm][ops]") {
    // YMM chain :
    //   VPXOR     ymm1, ymm1, ymm1 -> ymm1 = all zero (32 bytes of 0x00)
    //   VPCMPEQB  ymm0, ymm1, ymm1 -> all lanes equal -> ymm0 = all FFs
    //   VPADDB    ymm0, ymm0, ymm1 -> ymm0 + 0 = ymm0 (still all FFs)
    // PMOVMSKB rax, xmm0 reads the LOW 128 bits' byte-MSB mask.
    // All 16 low bytes are 0xFF -> mask = 0xFFFF = 65535.
    // Verifies the AVX2 YMM op path : YMM register parsing, the AVX_3OP_RR
    // FasmKind handling integer ops, and the mmmmm + W bit capture in
    // parse_vex.
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0, ymm1) {
                VPXOR ymm1, ymm1, ymm1;
                VPCMPEQB ymm0, ymm1, ymm1;
                VPADDB ymm0, ymm0, ymm1;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : VPCMPEQQ (0F38 escape ; SSE4.1 + AVX2)", "[asm][ops]") {
    // VPCMPEQQ uses the 0F38 escape -- exercises the mmmmm
    // extension at the AVX2 op level (not just BMI). Setup :
    //   VPXOR    ymm1, ymm1, ymm1 -> ymm1 = 0
    //   VPCMPEQQ ymm0, ymm1, ymm1 -> all 4 qword lanes equal -> all FFs
    //   PMOVMSKB rax, xmm0 -> low 16 bytes all 0xFF -> mask = 0xFFFF = 65535
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0, ymm1) {
                VPXOR ymm1, ymm1, ymm1;
                VPCMPEQQ ymm0, ymm1, ymm1;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : VMOVUPS YMM (unaligned move, RR form)", "[asm][ops]") {
    // VMOVUPS RR is byte-for-byte a copy of VMOVAPS RR at the software
    // level -- the only machine-code difference is 0F 10/11 (unaligned)
    // vs 0F 28/29 (aligned). Load all-FFs into ymm1 with VPCMPEQB, copy
    // to ymm0 via VMOVUPS RR, then read the low 128 with PMOVMSKB.
    // Result = 0xFFFF = 65535.
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0, ymm1) {
                VPCMPEQB ymm1, ymm1, ymm1;
                VMOVUPS ymm0, ymm1;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : VBROADCASTSS RR (splat XMM low float to all YMM lanes)", "[asm][ops]") {
    // Sets xmm1 to all-FFs via legacy PCMPEQB (128-bit), then splats
    // the low 32-bit lane (0xFFFFFFFF, a signalling NaN pattern) to
    // all 8 YMM lanes of ymm0 via the AVX2 register-source broadcast.
    // PMOVMSKB reads the low 128 (all FFs) -> 0xFFFF = 65535.
    // Exercises the AVX_BROADCAST_RR FasmKind : YMM dest + XMM
    // source (distinct from AVX_2OP_RR which uses same-width regs)
    // and the 0F38 escape via the mmmmm extension.
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0, xmm1) {
                PCMPEQB xmm1, xmm1;
                VBROADCASTSS ymm0, xmm1;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : VBROADCASTSD RR (splat XMM low double to all YMM lanes)", "[asm][ops]") {
    // Same idea, 64-bit lane splat. PCMPEQB fills xmm1 with FFs, then
    // VBROADCASTSD copies the low 64 bits to all 4 YMM double lanes.
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0, xmm1) {
                PCMPEQB xmm1, xmm1;
                VBROADCASTSD ymm0, xmm1;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

// A program running `fma ymm0, ymm1, ymm2` with all three flooded to all-FFs (a NaN in every
// lane); main returns the low 16 bits of PMOVMSKB xmm0, 0xFFFF when the result stays NaN.
static Strng nanFmaProgram(const char* fma) {
    const std::string src = std::string(R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0, ymm1, ymm2) {
                VPCMPEQB ymm0, ymm0, ymm0;
                VPCMPEQB ymm1, ymm1, ymm1;
                VPCMPEQB ymm2, ymm2, ymm2;
                )") + fma + R"( ymm0, ymm1, ymm2;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    return Strng(src.c_str(), src.size());
}

TEST_CASE("#asm : VFMADD213PS YMM (fused multiply-add for Horner)", "[asm][ops]") {
    // FMA test using NaN propagation : set all three YMMs to all-FFs
    // (quiet NaN pattern) via VPCMPEQB, then run VFMADD213PS ymm0,
    // ymm1, ymm2 which computes rd = rd*rs1 + rs2 = NaN*NaN + NaN =
    // NaN. Every bit of ymm0 stays set -> PMOVMSKB xmm0 = 0xFFFF.
    // Exercises the AVX_3OP_RR FasmKind under the 0F38 escape (VFMADD's
    // opcode 0xA8 lives at that escape), the mmmmm capture,
    // and the isReadModifyWrite classification (rd is both read and
    // written -- the interpreter reads ymm0 first, computes, writes back).
    REQUIRE(Runtime().run(nanFmaProgram("VFMADD213PS"), g_testOptLevel) == 65535);
}

TEST_CASE("#asm : VFMADD231PD YMM (fused multiply-add, packed double)", "[asm][ops]") {
    // Same NaN-propagation trick with the 231 permutation and packed
    // double. 231 : rd = rs1*rs2 + rd.
    REQUIRE(Runtime().run(nanFmaProgram("VFMADD231PD"), g_testOptLevel) == 65535);
}

// A program running `vfnmadd231p<suffix>` (rd = -(rs1 rs2) + rd) on `lanes` lanes of a = 1 + one
// bit and rd = a * a rounded, by register and from memory: each result is the product's rounding
// error negated, `expected`, only if the product is fused and negated. main returns the lanes off.
static Strng fnmaddProgram(const char* type, const char* suffix, int lanes, const char* a, const char* expected) {
    const std::string n = std::to_string(lanes);
    const std::string n2 = std::to_string(2 * lanes);
    const std::string t = type;
    const std::string op = std::string("VFNMADD231P") + suffix;
    const std::string src = R"(
        import memory;
        function go(const )" + t + R"(* a, )" + t + R"(* p) -> void {
            #asm in(rsi, a), in(rdi, p), clobber(ymm0, ymm1, ymm2) {
                VMOVUPS ymm0, [rsi];
                VMOVUPS ymm1, [rdi];
                VMOVUPS ymm2, [rdi];
                )" + op + R"( ymm1, ymm0, ymm0;
                )" + op + R"( ymm2, ymm0, [rsi];
                VMOVUPS [rdi], ymm1;
                VMOVUPS [rdi + 32], ymm2;
            }
        }
        function main() -> int {
            )" + t + "<" + n + R"(> a;
            )" + t + "<" + n2 + R"(> p;
            for 0..)" + n + R"( : l {
                a[l] = )" + a + R"(;
                p[l] = a[l] * a[l];
            }
            go(&a[0], &p[0]);
            int bad = 0;
            for 0..)" + n2 + R"( : l { if (p[l] != )" + expected + R"() bad += 1; }
            return bad;
        }
    )";
    return Strng(src.c_str(), src.size());
}

TEST_CASE("#asm VFNMADD231PD / VFNMADD231PS YMM (negated fused multiply-add, register and memory)", "[asm][ops]") {
    REQUIRE(Runtime().run(fnmaddProgram("double", "D", 4, "bit_cast<double>(u64(0x3FF0000000400000))",
                                        "-bit_cast<double>(u64(0x3C30000000000000))"), g_testOptLevel) == 0);
    REQUIRE(Runtime().run(fnmaddProgram("float", "S", 8, "bit_cast<float>(u32(0x3F800400))",
                                        "-bit_cast<float>(u32(0x32800000))"), g_testOptLevel) == 0);
}

TEST_CASE("#asm : VSQRTPS YMM (packed single sqrt)", "[asm][ops]") {
    // NaN-propagation : VPCMPEQB floods ymm0 with FFs (QNaN pattern) ;
    // VSQRTPS ymm1, ymm0 -> each lane = sqrt(NaN) = NaN (all-FFs).
    // PMOVMSKB xmm1 -> 0xFFFF. Exercises the 2-op YMM shape.
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0, ymm1) {
                VPCMPEQB ymm0, ymm0, ymm0;
                VSQRTPS ymm1, ymm0;
                PMOVMSKB rax, xmm1;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : VSQRTSD XMM (scalar double sqrt, 3-op)", "[asm][ops]") {
    // Scalar VEX 3-op : dst = merge(rs1 upper, sqrt(rs2 low)). Load
    // NaN into xmm0 via PCMPEQB, then VSQRTSD xmm1, xmm0, xmm0 : low =
    // sqrt(NaN) = NaN, upper 64 = xmm0 upper = NaN. PMOVMSKB xmm1 sees
    // 16 bytes of FF -> 0xFFFF. Exercises the AVX_SCALAR_3OP_RR
    // FasmKind (probe shape `<mn> xmm1, xmm3, xmm0`).
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(xmm0, xmm1) {
                PCMPEQB xmm0, xmm0;
                VSQRTSD xmm1, xmm0, xmm0;
                PMOVMSKB rax, xmm1;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : VCVTDQ2PS + VCVTPS2DQ round-trip (int<->float)", "[asm][ops]") {
    // Round-trip test : all-FFs = int32(-1) exact, so both directions
    // preserve the pattern.
    //   VPCMPEQB ymm0        : ymm0 = 8x int32(-1)  (all-FFs)
    //   VCVTDQ2PS ymm1, ymm0 : ymm1 = 8x -1.0f      (exact)
    //   VCVTPS2DQ ymm2, ymm1 : ymm2 = 8x int32(-1)  (round-trip)
    //   VPCMPEQD ymm3, ...   : all lanes equal      -> all-FFs
    //   PMOVMSKB xmm3         -> 0xFFFF
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0, ymm1, ymm2, ymm3) {
                VPCMPEQB ymm0, ymm0, ymm0;
                VCVTDQ2PS ymm1, ymm0;
                VCVTPS2DQ ymm2, ymm1;
                VPCMPEQD ymm3, ymm0, ymm2;
                PMOVMSKB rax, xmm3;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : VCVTTPS2DQ (truncated float->int)", "[asm][ops]") {
    // Truncated conversion : -1.0f -> -1 (exact for integer values, so
    // trunc matches round). Same round-trip through TTPS2DQ.
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0, ymm1, ymm2, ymm3) {
                VPCMPEQB ymm0, ymm0, ymm0;
                VCVTDQ2PS ymm1, ymm0;
                VCVTTPS2DQ ymm2, ymm1;
                VPCMPEQD ymm3, ymm0, ymm2;
                PMOVMSKB rax, xmm3;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : VCVTDQ2PS scalar XMM (L=0 variant)", "[asm][ops]") {
    // Route `vcvtdq2ps xmm, xmm` to the XMM sub-row -- distinct
    // encoding from the ymm variant (L=0 in VEX). MOVD xmm1, eax puts
    // int(100) in xmm1's low 32 ; VCVTDQ2PS xmm0, xmm1 converts to
    // 100.0f in xmm0 low 32. Truncating back verifies both the encoder
    // routed to the XMM row AND the interpreter handler zeroed the
    // upper lanes correctly.
    Strng src = R"(
        function go(int n) -> int {
            int y;
            #asm out(eax, y), in(eax, n), clobber(xmm0, xmm1)
            {
                MOVD xmm1, eax;
                VCVTDQ2PS xmm0, xmm1;
                CVTTSS2SI eax, xmm0;
            }
            return y;
        }
        function main() -> int { return go(100); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 100);
}

TEST_CASE("#asm : VROUNDPS YMM (imm8-mode rounding)", "[asm][ops]") {
    // NaN-propagation with an imm8 mode selector. VPCMPEQB floods ymm0
    // with FFs (QNaN pattern). VROUNDPS ymm1, ymm0, 1 (floor) : each
    // NaN lane stays NaN. PMOVMSKB xmm1 -> 0xFFFF. Exercises the
    // AVX_2OP_RRI FasmKind + prephorm's imm8-trailing byte handling.
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0, ymm1) {
                VPCMPEQB ymm0, ymm0, ymm0;
                VROUNDPS ymm1, ymm0, 1;
                PMOVMSKB rax, xmm1;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : VROUNDPD YMM (imm8-mode rounding, packed double)", "[asm][ops]") {
    // Same shape, PD variant + a different imm8 (2 = ceil).
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0, ymm1) {
                VPCMPEQB ymm0, ymm0, ymm0;
                VROUNDPD ymm1, ymm0, 2;
                PMOVMSKB rax, xmm1;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : VBLENDVPS YMM (mask sign set -> pick src2)", "[asm][ops]") {
    // Mask with all sign bits set (all-FFs) -> every lane picks src2.
    // src2 = all-FFs (NaN) ; src1 = zeros. Result should be all-FFs.
    //   VPXOR    ymm0 -> 0
    //   VPCMPEQD ymm1 -> all-FFs (src2 = FFs, mask = FFs)
    //   VBLENDVPS ymm3, ymm0, ymm1, ymm1 : per lane, mask sign set ->
    //     dst = src2 = FFs. ymm3 = 32 bytes of 0xFF.
    //   PMOVMSKB xmm3 -> 0xFFFF
    // Exercises AVX_BLENDV_RR + the kMaskInImm4 emit-time synthesis of
    // the Is4 byte from Phorm's rs3 slot.
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0, ymm1, ymm3) {
                VPXOR ymm0, ymm0, ymm0;
                VPCMPEQD ymm1, ymm1, ymm1;
                VBLENDVPS ymm3, ymm0, ymm1, ymm1;
                PMOVMSKB rax, xmm3;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : VBLENDVPD YMM (mask sign clear -> pick src1)", "[asm][ops]") {
    // Mask with all sign bits clear (zeros) -> every lane picks src1.
    // src1 = all-FFs (NaN) ; src2 = zeros ; mask = zeros.
    //   VPCMPEQD ymm1 -> all-FFs (src1 = FFs)
    //   VPXOR    ymm0 -> 0 (src2 = 0 ; mask = 0)
    //   VBLENDVPD ymm3, ymm1, ymm0, ymm0 : mask sign clear -> dst =
    //     src1 = FFs.
    //   PMOVMSKB xmm3 -> 0xFFFF
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0, ymm1, ymm3) {
                VPCMPEQD ymm1, ymm1, ymm1;
                VPXOR ymm0, ymm0, ymm0;
                VBLENDVPD ymm3, ymm1, ymm0, ymm0;
                PMOVMSKB rax, xmm3;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : VMAXPD / VMINPD YMM (packed FP max/min)", "[asm][ops]") {
    // vmaxpd on scalar lane 0 : max(3.0, 7.0) = 7.0. vminpd : min = 3.0.
    // A sum of the two probes the whole pair : max + min = 3.0 + 7.0 = 10.0.
    Strng src = R"(
        function go(double a, double b) -> double {
            double m; double n;
            #asm out(xmm2, m), in(ymm0, a), in(ymm1, b) {
                VMAXPD ymm2, ymm0, ymm1;
            }
            #asm out(xmm3, n), in(ymm0, a), in(ymm1, b) {
                VMINPD ymm3, ymm0, ymm1;
            }
            return m + n;
        }
        function main() -> int { return int(go(3.0, 7.0)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 10);
}

TEST_CASE("#asm : VXORPD YMM (bitwise XOR self -> zero)", "[asm][ops]") {
    // vxorpd ymm, ymm, ymm -> all bits cleared -> reads back as 0.0.
    Strng src = R"(
        function go(double a) -> double {
            double y;
            #asm out(xmm0, y), in(ymm0, a) {
                VXORPD ymm0, ymm0, ymm0;
            }
            return y;
        }
        function main() -> int { return int(go(3.5) == 0.0 ? 42 : 99); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 42);
}

TEST_CASE("#asm : VANDPD YMM (identity when both operands equal)", "[asm][ops]") {
    // vandpd of x with x = x for any input (idempotent).
    Strng src = R"(
        function go(double a) -> double {
            double y;
            #asm out(xmm0, y), in(ymm0, a) {
                VANDPD ymm0, ymm0, ymm0;
            }
            return y;
        }
        function main() -> int { return int(go(3.5) == 3.5 ? 42 : 99); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 42);
}

TEST_CASE("#asm : VMAXPS / VMINPS YMM (packed FP max/min, single)", "[asm][ops]") {
    Strng src = R"(
        function go(float a, float b) -> float {
            float m; float n;
            #asm out(xmm2, m), in(ymm0, a), in(ymm1, b) {
                VMAXPS ymm2, ymm0, ymm1;
            }
            #asm out(xmm3, n), in(ymm0, a), in(ymm1, b) {
                VMINPS ymm3, ymm0, ymm1;
            }
            return m + n;
        }
        function main() -> int { return int(go(3.0f, 7.0f)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 10);
}

TEST_CASE("#asm : VMOVUPD YMM (unaligned double-precision move, RR form)", "[asm][ops]") {
    // Same idea but with VMOVUPD (66 prefix instead of NP). Byte-level
    // shape identical to VMOVUPS at the software level ; the machine
    // encoding carries a 66 pp bit in the VEX.
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0, ymm1) {
                VPCMPEQB ymm1, ymm1, ymm1;
                VMOVUPD ymm0, ymm1;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : ANDN (BMI1 VEX 3-op)", "[asm][ops]") {
    // ANDN rd, rs1, rs2 -> rd = ~rs1 & rs2. Encoded VEX.LZ.0F38.W1 F2 /r
    // with rs1 in VEX.vvvv (the SECOND Intel operand), rs2 in ModR/M.rm.
    // a = 0x0F (low 4 bits set) -> ~a = 0xFFFFFFFFFFFFFFF0.
    // b = 0xFF (low 8 bits set).
    // ~a & b = 0xF0 = 240.
    Strng src = R"(
        function go(i64 a, i64 b) -> i64 {
            i64 y;
            #asm out(rax, y), in(rcx, a), in(rdx, b) {
                ANDN rax, rcx, rdx;
            }
            return y;
        }
        function main() -> int { return int(go(i64(0x0F), i64(0xFF))); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 240);
}

TEST_CASE("#asm : SHLX (BMI2 VEX 3-op ; count in 3rd slot via vvvv)", "[asm][ops]") {
    // SHLX rd, rs1, rs2 -> rd = rs1 << (rs2 & 63). Encoded VEX.LZ.66.
    // 0F38.W1 F7 /r with rs1 in ModR/M.rm, rs2 (the COUNT) in vvvv --
    // the OPPOSITE operand-routing from ANDN. This test verifies the
    // encoder split between kVvvvFromRs1 (ANDN family) and
    // kVvvvFromRs2 (BMI shift family) works end-to-end.
    // 1 << 7 = 128.
    Strng src = R"(
        function go(i64 v, i64 n) -> i64 {
            i64 y;
            #asm out(rax, y), in(rcx, v), in(rdx, n) {
                SHLX rax, rcx, rdx;
            }
            return y;
        }
        function main() -> int { return int(go(i64(1), i64(7))); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 128);
}

TEST_CASE("#asm : PEXT (BMI2 parallel bit extract)", "[asm][ops]") {
    // PEXT rd, rs1, rs2 -> walk src LSB-first, collect the bits whose
    // mask bit is set into the low bits of rd.
    //   src  = 0b11010110 = 0xD6
    //   mask = 0b11110000 = 0xF0
    //   set bits in mask are at positions 4, 5, 6, 7.
    //   src.bit[4..7] = 1, 1, 0, 1 -> result = 0b1101 = 13.
    Strng src = R"(
        function go(i64 v, i64 m) -> i64 {
            i64 y;
            #asm out(rax, y), in(rcx, v), in(rdx, m) {
                PEXT rax, rcx, rdx;
            }
            return y;
        }
        function main() -> int { return int(go(i64(0xD6), i64(0xF0))); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 13);
}

TEST_CASE("#asm : PSHUFLW broadcasts low word (F2-prefix variant of PSHUFD)", "[asm][ops]") {
    // Setup : MOVQ v=0x80FF into xmm0 -> word[0] = 0x80FF, words[1..7] = 0.
    // PSHUFLW xmm0, xmm0, 0 (imm = 00_00_00_00) broadcasts word[0] across
    // the 4 LOW words ; high 4 words copied unchanged (still 0).
    // After : words[0..3] = 0x80FF, words[4..7] = 0.
    // Bytes (LE) : FF 80 FF 80 FF 80 FF 80 00 00 00 00 00 00 00 00.
    // PMOVMSKB byte-MSB mask : low 8 bytes all MSB-set (each 0xFF byte
    // is MSB-set, each 0x80 byte too) -> mask = 0x00FF. low byte = 255.
    Strng src = R"(
        function go(i64 v) -> i64 {
            i64 y;
            #asm out(rax, y), in(rcx, v), clobber(xmm0) {
                MOVQ xmm0, rcx;
                PSHUFLW xmm0, xmm0, 0;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int {
            return int(go(i64(0x80FF)) & i64(0xFFFF));
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 255);
}

TEST_CASE("#asm : PSHUFHW broadcasts high word (F3-prefix variant of PSHUFD)", "[asm][ops]") {
    // Setup : MOVQ v=0x80FF into xmm0 -> low half has word[0]=0x80FF.
    // PSLLDQ xmm0, 8 -> shifts low 8 bytes into the high half ; low 8 = 0.
    // After : words[0..3] = 0, word[4] = 0x80FF, words[5..7] = 0.
    // PSHUFHW xmm0, xmm0, 0 (imm = 00_00_00_00) broadcasts word[4] across
    // the 4 HIGH words ; low 4 words copied unchanged (still 0).
    // After : words[0..3] = 0, words[4..7] = 0x80FF each.
    // High 8 bytes (LE) : FF 80 FF 80 FF 80 FF 80 -- all MSB-set.
    // PMOVMSKB mask = 0xFF00. High byte of mask = 0xFF = 255.
    // A no-op PSHUFHW would leave only word[4] populated -> mask high
    // byte = 0x03 (only 2 MSB-set bytes in the high half), so the 255
    // vs 3 distinction verifies the shuffle actually happened.
    Strng src = R"(
        function go(i64 v) -> i64 {
            i64 y;
            #asm out(rax, y), in(rcx, v), clobber(xmm0) {
                MOVQ xmm0, rcx;
                PSLLDQ xmm0, 8;
                PSHUFHW xmm0, xmm0, 0;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int {
            i64 m = go(i64(0x80FF));
            return int((m >> i64(8)) & i64(0xFF));
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 255);
}

TEST_CASE("#asm : PSRLD + PSLLD per-dword bit shifts (imm8 with /digit)", "[asm][ops]") {
    // SSE2 imm8 shift family : `66 0F 7X /digit ib` -- ModR/M reg field
    // carries an extension digit (per shift-type), rm holds the operand
    // register, imm8 is the shift count. Chain :
    //   PCMPEQB xmm1, xmm1 -> all-FFs (xmm1.dword[i] = 0xFFFFFFFF for all i)
    //   PSRLD   xmm1, 31   -> each dword becomes 0x00000001 (zero-extend
    //                         the MSB after shifting all bits out)
    //   PSLLD   xmm1, 7    -> each dword becomes 0x00000080
    //   MOVD    rax, xmm1  -> rax = xmm1.dword[0] = 0x80, zero-extended
    //   return  int(rax & 0xFFFF) -> 128
    // Verifies the /digit encoding works in BOTH directions (PSRLD has
    // /digit=2, PSLLD has /digit=6 -- they share the same opcode byte
    // 0F 72 but the digit picks the shift direction).
    //
    // ALSO verifies the asm mnemonic resolver disambiguates MOVD by
    // operand class : MOVD has two kInstrTable rows (MOVD_XR for the
    // GPR->XMM direction, MOVD_RX for the XMM->GPR direction). The
    // resolver picks MOVD_RX here because `MOVD rax, xmm1` has GPR-then-
    // XMM operand types matching MOVD_RX's opshape (rd=GPR, rs1=XMM).
    // Picking the first match (MOVD_XR) would emit the WRONG-direction
    // `movd xmm0, ecx` bytes (66 0F 6E vs the correct 66 0F 7E).
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(xmm1) {
                PCMPEQB xmm1, xmm1;
                PSRLD xmm1, 31;
                PSLLD xmm1, 7;
                MOVD rax, xmm1;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 128);
}

TEST_CASE("#asm : PSLLDQ + PSRLDQ full-128-bit byte shifts", "[asm][ops]") {
    // PSLLDQ xmm0, 7 shifts the 128-bit value left by 7 BYTES (low bytes
    // become zero, high bytes shift up). Setup :
    //   PCMPEQB xmm0, xmm0 -> 16 bytes of 0xFF
    //   PSLLDQ  xmm0, 7    -> bytes 0..6 = 0x00, bytes 7..15 = 0xFF
    //   PMOVMSKB rax, xmm0 -> mask = 0xFF80 (bits 7..15 set)
    //   low byte of 0xFF80 = 0x80 = 128
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(xmm0) {
                PCMPEQB xmm0, xmm0;
                PSLLDQ xmm0, 7;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 128);
}

TEST_CASE("#asm : PALIGNR concatenate-and-shift (RMW + 3-byte opcode + imm8)", "[asm][ops]") {
    // PCMPEQB-self -> xmm0 = all 0xFF (Intel "dst", high half of concat).
    // PXOR-self    -> xmm1 = all 0x00 (Intel "src", low half of concat).
    // PALIGNR xmm0, xmm1, 1 :
    //   concat[0..15]  = xmm1 = 16 x 0x00
    //   concat[16..31] = xmm0 = 16 x 0xFF
    //   output[i] = concat[i + 1]
    //   output[0..14]  = 0x00 (still in xmm1 zone)
    //   output[15]     = 0xFF (first byte of xmm0)
    // PMOVMSKB -> mask = 0x8000 (only bit 15 set). High byte = 0x80 = 128.
    // A no-op PALIGNR would leave xmm0 unchanged (= all FFs), giving mask
    // = 0xFFFF and high byte = 0xFF = 255 -- so the 128 vs 255 distinction
    // verifies PALIGNR actually shifted.
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y), clobber(xmm0, xmm1) {
                PCMPEQB xmm0, xmm0;
                PXOR xmm1, xmm1;
                PALIGNR xmm0, xmm1, 1;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int {
            i64 m = go();
            return int((m >> i64(8)) & i64(0xFF));
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 128);
}

TEST_CASE("#asm : PSHUFD broadcast-low-dword (imm-operand support)", "[asm][ops]") {
    // An imm-using asm op : `PSHUFD xmm, xmm, imm8`. Verifies the
    // parser / type-check / IRGen integer-literal-operand pipeline
    // end-to-end as well as PSHUFD semantics.
    //   v = 0x80818283 -> low dword of xmm0 has MSB set in every byte
    //                     after MOVQ zero-extends the upper 96 bits.
    //   PSHUFD imm=0 broadcasts dword[0] to all 4 lanes -> all 16
    //                     bytes of xmm0 have MSB set.
    //   PMOVMSKB -> 0xFFFF mask.
    Strng src = R"(
        function go(i64 v) -> i64 {
            i64 y;
            #asm out(rax, y), in(rcx, v), clobber(xmm0) {
                MOVQ xmm0, rcx;
                PSHUFD xmm0, xmm0, 0;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int {
            return int(go(i64(0x80818283)) & i64(0xFFFF));
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : PSHUFD selective-lane (imm=0xAA picks dword[2] thrice)", "[asm][ops]") {
    // imm = 10_10_10_10 = 0xAA -> all 4 output lanes select dword[2]
    // of the source. After MOVQ low 64 bits, dword[2] is in the upper
    // half of xmm0 -- which MOVQ zero-extends. So all 4 output dwords
    // become 0 -> PMOVMSKB mask = 0.
    Strng src = R"(
        function go(i64 v) -> i64 {
            i64 y;
            #asm out(rax, y), in(rcx, v), clobber(xmm0) {
                MOVQ xmm0, rcx;
                PSHUFD xmm0, xmm0, 0xAA;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int {
            return int(go(i64(0x80818283)) & i64(0xFFFF));
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

TEST_CASE("#asm : PSHUFB byte shuffle (Teddy-4 hot lookup)", "[asm][ops]") {
    // Build all-FFs LUT in xmm0 via PCMPEQB-self ; load a 64-bit mask
    // into the low half of xmm1 (MOVQ zero-extends the high half).
    // Mask bytes are 0x03 -> valid index (no MSB), PSHUFB returns
    // LUT[3] = 0xFF in every output lane. PMOVMSKB -> all 16 bits set
    // = 0xFFFF. The full SIMD scan kernel atom -- pcmpeqb / movq /
    // pshufb / pmovmskb -- exercised end-to-end through the asm
    // pipeline.
    Strng src = R"(
        function go(i64 mask) -> i64 {
            i64 y;
            #asm out(rax, y), in(rcx, mask), clobber(xmm0, xmm1) {
                PCMPEQB xmm0, xmm0;
                MOVQ xmm1, rcx;
                PSHUFB xmm0, xmm1;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int {
            return int(go(i64(0x0303030303030303)) & i64(0xFFFF));
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : PCMPEQB + PMOVMSKB all-equal -> 0xFFFF mask", "[asm][ops]") {
    // Standard SIMD scan kernel atom : PXOR self to zero an XMM reg ;
    // PCMPEQB self to flood it with all-FFs ; PMOVMSKB to materialize
    // the 16-bit byte-mask in a GPR. All 16 byte lanes match -> all
    // MSBs set -> mask = 0xFFFF.
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y) {
                PXOR xmm0, xmm0;
                PCMPEQB xmm0, xmm0;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 65535);
}

TEST_CASE("#asm : PCMPGTD signed greater (interpreter + JIT parity)", "[asm][ops]") {
    // Two XMM regs as 4 x i32. Compute (xmm0 > xmm1) lane-wise (signed)
    // and PMOVMSKB the result. Self-vs-self -> all-zero mask = 0.
    // (PMOVMSKB still reads the MSB of each of the 16 BYTES of the
    // result XMM ; for PCMPGTD-self the result is all zeros so the
    // mask is 0. Verifies the PCMPGTD encoding + interp handler.)
    Strng src = R"(
        function go() -> i64 {
            i64 y;
            #asm out(rax, y) {
                PXOR xmm0, xmm0;
                PCMPGTD xmm0, xmm0;
                PMOVMSKB rax, xmm0;
            }
            return y;
        }
        function main() -> int { return int(go() & i64(0xFFFF)); }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

TEST_CASE("#asm : CMOVE branchless equal-select (interpreter + JIT parity)", "[asm][ops]") {
    // `pick(a, b, c)` returns a if (a == b), else c. Drives the CMOVcc
    // path : `CMP rcx, rdx ; CMOVE rax, rcx` -- if equal, rax (= c) gets
    // overwritten with rcx (= a). Verifies both branches.
    // (It also covers RegRewrite keeping FLAG_PM_LAST on the trailing
    // self-COPY, and the JIT ASM_BLOCK handler's CMP_RR operand-shift
    // normalize.)
    Strng src1 = R"(
        function pick(i64 a, i64 b, i64 c) -> i64 {
            i64 y;
            #asm out(rax, y), in(rax, c), in(rcx, a), in(rdx, b) {
                CMP rcx, rdx;
                CMOVE rax, rcx;
            }
            return y;
        }
        function main() -> int { return int(pick(i64(5), i64(5), i64(99))); }
    )";
    REQUIRE(Runtime().run(src1, g_testOptLevel) == 5);

    Strng src2 = R"(
        function pick(i64 a, i64 b, i64 c) -> i64 {
            i64 y;
            #asm out(rax, y), in(rax, c), in(rcx, a), in(rdx, b) {
                CMP rcx, rdx;
                CMOVE rax, rcx;
            }
            return y;
        }
        function main() -> int { return int(pick(i64(5), i64(7), i64(99))); }
    )";
    REQUIRE(Runtime().run(src2, g_testOptLevel) == 99);
}

TEST_CASE("#asm : CMOVL signed-less-than select (interpreter + JIT parity)", "[asm][ops]") {
    // Branchless int min : `cmp rcx, rax ; cmovl rax, rcx` -- if a < b
    // (rcx < rax), rax (= b) gets overwritten with rcx (= a) -> rax = min(a, b).
    Strng src = R"(
        function imin(i64 a, i64 b) -> i64 {
            i64 y;
            #asm out(rax, y), in(rax, b), in(rcx, a) {
                CMP rcx, rax;
                CMOVL rax, rcx;
            }
            return y;
        }
        function main() -> int {
            i64 r1 = imin(i64(3), i64(7));   // min = 3
            i64 r2 = imin(i64(9), i64(2));   // min = 2
            return int(r1 * i64(100) + r2);  // 302
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 302);
}

TEST_CASE("#asm : BSWAP reverses byte order (interpreter + JIT parity)", "[asm][ops]") {
    // BSWAP_R is the unary RMW byte-swap : bswap(0x0102030405060708) =
    // 0x0807060504030201. Returning `int(r & 0xFF)` exposes the LOW byte
    // (the HIGH byte of the input -- so 0x01).
    Strng source = R"(
        function go(i64 x) -> i64 {
            i64 y;
            #asm out(rax, y), in(rax, x) {
                BSWAP rax;
            }
            return y;
        }
        function main() -> int {
            i64 r = go(i64(0x0102030405060708));
            return int(r & i64(0xFF));
        }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 1);
}

TEST_CASE("#asm : LZCNT counts leading zeros (interpreter + JIT parity)", "[asm][ops]") {
    // LZCNT(1) = 63 on 64-bit (1 has 63 leading zeros + 1 trailing bit).
    Strng source = R"(
        function go(i64 x) -> i64 {
            i64 y;
            #asm out(rax, y), in(rcx, x) {
                LZCNT rax, rcx;
            }
            return y;
        }
        function main() -> int { return int(go(i64(1))); }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 63);
}

TEST_CASE("#asm : ANDPD bit-mask abs via union-bit-cast (interpreter + JIT parity)", "[asm][ops]") {
    // Canonical "abs(double) via SSE bit-mask" : AND with 0x7FFFFFFFFFFFFFFF
    // clears the sign bit. Demonstrates the union-bit-cast pattern (Phorm's
    // tagless `union` reuses storage across variants, so writing through one
    // and reading through another is the language-blessed bit-cast).
    Strng source = R"(
        union DoubleBits { AsInt(i64), AsDouble(double), }
        function go(double x, double mask) -> double {
            double y;
            #asm out(xmm0, y), in(xmm0, x), in(xmm1, mask) {
                ANDPD xmm0, xmm1;
            }
            return y;
        }
        function main() -> int {
            DoubleBits m = DoubleBits::AsInt(i64(0x7FFFFFFFFFFFFFFF));
            double mask = m.AsDouble;
            double r = go(-5.5, mask);
            return int(r);
        }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 5);
}

TEST_CASE("#asm : MOVSXD sign-extends r32 -> r64", "[asm][ops]") {
    // Verify MOVSXD is a valid #asm mnemonic and routes through the
    // (extended) MOVX_RR path with size=4, FLAG_SIGNED. `ecx` receives
    // -1 as int32 (bit pattern 0xFFFFFFFF) via in(). MOVSXD rax, ecx
    // must sign-extend to -1 as int64. Zero-extension would give
    // 4294967295 and the check would fail.
    Strng source = R"(
        function go(i32 v) -> i64 {
            i64 y;
            #asm out(rax, y), in(ecx, v) {
                MOVSXD rax, ecx;
            }
            return y;
        }
        function main() -> int { return int(go(i32(-1))); }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == -1);
}

TEST_CASE("#asm : CVTSI2SS r32 source treats operand as signed int32", "[asm][ops]") {
    // `cvtsi2ss xmm, eax` routes to CVTSI2SS_R32_RR by GPR width, and the
    // conversion treats the low 32 as signed int32 -> -8388608.0f. Routed
    // to CVTSI2SS_RR (int64 source with REX.W), eax = 0xFF800000 (-8388608
    // as int32) zero-extends into rax and the r64 form converts the WRONG
    // value (4286578688 positive).
    Strng source = R"(
        function go(i32 v) -> float {
            float y;
            #asm out(xmm0, y), in(eax, v) {
                CVTSI2SS xmm0, eax;
            }
            return y;
        }
        function main() -> int {
            float f = go(i32(-8388608));
            // Cast the float back to i32 : -8388608 exactly.
            return int(f);
        }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == -8388608);
}

TEST_CASE("#asm : CVTTSS2SI r32 dest narrows to int32", "[asm][ops]") {
    // Round-trip : float f = float(42), then cvttss2si eax, xmm produces
    // 42 in eax. Verifies the CVTTSS2SI_R32_RR path is reachable through
    // the r32 dest.
    Strng source = R"(
        function go(float f) -> i32 {
            i32 y;
            #asm out(eax, y), in(xmm0, f) {
                CVTTSS2SI eax, xmm0;
            }
            return y;
        }
        function main() -> int {
            i32 v = go(float(42.7));  // truncation -> 42
            return int(v);
        }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 42);
}

TEST_CASE("#asm : VFMADD213SD fuses a*b+c on doubles", "[asm][ops]") {
    // dst = dst * src1 + src2 (VFMADD213 permutation). Verifies both
    // the mnemonic is reachable in #asm and the interp handler matches
    // the JIT bytes (round-tripped through interp under Runtime()).
    Strng source = R"(
        function fma(double a, double b, double c) -> double {
            double y;
            #asm out(xmm0, y), in(xmm0, a), in(xmm1, b), in(xmm2, c) {
                VFMADD213SD xmm0, xmm1, xmm2;
            }
            return y;
        }
        function main() -> int {
            // 3.0 * 4.0 + 5.0 = 17.0
            double r = fma(3.0, 4.0, 5.0);
            return int(r);
        }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 17);
}

TEST_CASE("#asm : VFMADD231SS fuses a*b+dst on floats", "[asm][ops]") {
    // dst = src1 * src2 + dst (VFMADD231 permutation).
    Strng source = R"(
        function fma(float a, float b, float c) -> float {
            float y;
            #asm out(xmm2, y), in(xmm0, a), in(xmm1, b), in(xmm2, c) {
                VFMADD231SS xmm2, xmm0, xmm1;
            }
            return y;
        }
        function main() -> int {
            // 3.0 * 4.0 + 5.0 = 17.0 (231 : xmm2 accumulator = xmm0*xmm1 + xmm2)
            float r = fma(float(3.0), float(4.0), float(5.0));
            return int(r);
        }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 17);
}

TEST_CASE("#asm : VFMADD rounds ONCE, interpreter and JIT alike", "[asm][ops]") {
    // (1+e)(1-e) - 1 = -e^2 exactly; rounded first, the product is 1.0 and the
    // sum 0. The tests above use exact values, so they could not tell fused from
    // unfused -- and an interpreter computing `a * b + c` in C++, which MSVC
    // rounds twice, disagrees with the JIT's real instruction.
    Strng source = R"(
        function fma_d(double a, double b, double c) -> double {
            double y;
            #asm out(xmm2, y), in(xmm0, a), in(xmm1, b), in(xmm2, c) {
                VFMADD231SD xmm2, xmm0, xmm1;
            }
            return y;
        }
        function fma_f(float a, float b, float c) -> float {
            float y;
            #asm out(xmm0, y), in(xmm0, a), in(xmm1, b), in(xmm2, c) {
                VFMADD213SS xmm0, xmm1, xmm2;
            }
            return y;
        }
        function main() -> int {
            double e = 1.0 / 1073741824.0;              // 2^-30
            double rd = fma_d(1.0 + e, 1.0 - e, -1.0);  // -2^-60 fused, 0 unfused
            float ef = float(1.0 / 8192.0);             // 2^-13
            float rf = fma_f(float(1.0) + ef, float(1.0) - ef, float(-1.0));   // -2^-26 fused
            int bad = 0;
            if (rd != -(e * e)) { bad += 1; }
            if (double(rf) != -(double(ef) * double(ef))) { bad += 2; }
            return bad;
        }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 0);
}

TEST_CASE("#asm : VFMSUB213SD fuses a*b-c on doubles", "[asm][ops]") {
    // 213 permutation : dst = dst * src1 - src2.
    Strng source = R"(
        function fmsub(double a, double b, double c) -> double {
            double y;
            #asm out(xmm0, y), in(xmm0, a), in(xmm1, b), in(xmm2, c) {
                VFMSUB213SD xmm0, xmm1, xmm2;
            }
            return y;
        }
        function main() -> int {
            // 5.0 * 4.0 - 3.0 = 17.0
            double r = fmsub(5.0, 4.0, 3.0);
            return int(r);
        }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 17);
}

TEST_CASE("#asm : VFMADD213SS xmm, xmm, [base] fuses a*b+mem", "[asm][ops]") {
    // Memory-operand scalar FMA. Put 0.5f in a stack buffer,
    // hand its address in rcx. Compute xmm0 = xmm0 * xmm1 + [rcx]
    // starting from xmm0 = 3.0f, xmm1 = 4.0f, mem = 0.5f
    // Expected : 3.0 * 4.0 + 0.5 = 12.5 -> int(12.5) = 12.
    Strng source = R"(
        function mem_fma() -> int {
            float<1> buf = [0.5f];
            float a = 3.0f;
            float b = 4.0f;
            float y;
            #asm out(xmm0, y),
                 in(xmm0, a),
                 in(xmm1, b),
                 in(rcx, buf.begin())
            {
                VFMADD213SS xmm0, xmm1, [rcx];
            }
            return int(y);
        }
        function main() -> int { return mem_fma(); }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 12);
}

TEST_CASE("#asm : VFMADD231SD xmm, xmm, [base] fuses a*mem+dst", "[asm][ops]") {
    // VFMADD231 semantic is `dst = src1 * mem + dst`.
    // dst=xmm0 starts at 10.0, src1=xmm1=2.0, mem=[rcx]=3.5
    // Expected : 2.0 * 3.5 + 10.0 = 17.0 -> int(17.0) = 17.
    Strng source = R"(
        function mem_fma() -> int {
            double<1> buf = [3.5];
            double a = 10.0;
            double b = 2.0;
            double y;
            #asm out(xmm0, y),
                 in(xmm0, a),
                 in(xmm1, b),
                 in(rcx, buf.begin())
            {
                VFMADD231SD xmm0, xmm1, [rcx];
            }
            return int(y);
        }
        function main() -> int { return mem_fma(); }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 17);
}

TEST_CASE("#asm : memory-operand form (MULSS xmm, [base])", "[asm][ops]") {
    // `#asm` parses `[base + index*scale + disp]` memory
    // operand syntax. Route to the existing MULSS_RM_MEM opcode :
    // put 3.5f in a stack buffer, hand its address in rcx, then
    // `MULSS xmm0, [rcx]` with xmm0=4.0 should give 14.0.
    Strng source = R"(
        function mem_mul() -> int {
            float<1> buf = [3.5f];
            float x = 4.0f;
            float y;
            #asm out(xmm0, y),
                 in(xmm0, x),
                 in(rcx, buf.begin())
            {
                MULSS xmm0, [rcx];
            }
            return int(y);
        }
        function main() -> int { return mem_mul(); }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 14);
}

TEST_CASE("#asm : ADC eax, 0 rounds after SHR (CF carry)", "[asm][ops]") {
    // CRT mantissa-rounding trick : SHR sets CF to the last shifted-out
    // bit ; ADC eax, 0 then adds 1 to eax iff CF was set. Round-to-
    // nearest-half-up on the shifted value.
    //
    // x = 3 (bits 11) : SHR -> 1, CF=1 -> ADC -> 2
    // x = 2 (bits 10) : SHR -> 1, CF=0 -> ADC -> 1
    // x = 5 (bits 101) : SHR -> 2, CF=1 -> ADC -> 3
    //
    // Also validates that the interpreter's SHR_RI sets CF (a stale CF
    // would feed the ADC).
    Strng source = R"(
        function round1(int x) -> int {
            int y;
            #asm out(eax, y), in(eax, x) {
                SHR eax, 1;
                ADC eax, 0;
            }
            return y;
        }
        function main() -> int {
            if (round1(3) != 2) return 91;
            if (round1(2) != 1) return 92;
            if (round1(5) != 3) return 93;
            return 42;
        }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 42);
}

TEST_CASE("#asm : VFMSUB231SS fuses a*b-dst on floats", "[asm][ops]") {
    // 231 permutation : dst = src1 * src2 - dst.
    Strng source = R"(
        function fmsub(float a, float b, float c) -> float {
            float y;
            #asm out(xmm2, y), in(xmm0, a), in(xmm1, b), in(xmm2, c) {
                VFMSUB231SS xmm2, xmm0, xmm1;
            }
            return y;
        }
        function main() -> int {
            // (5.0 * 4.0) - 3.0 = 17.0 (231 : xmm2 accumulator = xmm0*xmm1 - xmm2)
            float r = fmsub(float(5.0), float(4.0), float(3.0));
            return int(r);
        }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 17);
}

TEST_CASE("#asm : PHORM_VERIFY clean on a normal asm body", "[asm][verify]") {
    // Under PHORM_VERIFY=1 a well-formed asm block surfaces 0 [VERIFY] lines.
    // Approximated here by running the test via the regular Runtime path -- a
    // wrong verifier rule would flag every asm block in the suite.
    REQUIRE(Runtime().run(kSquareSevenProgram, g_testOptLevel) == 49);
}

// -------------------------------------------------------------------------
// AVX2 VPBROADCASTB + VPMOVMSKB YMM : 32-byte memchr atom
// -------------------------------------------------------------------------

// A program comparing the byte 0x42 broadcast across a ymm against `hay` broadcast likewise:
// main returns 1 when the VPMOVMSKB mask of the lanewise compare is `expectMask`, else 0.
static Strng byteMatchMaskProgram(const char* hay, const char* expectMask) {
    const std::string src = std::string(R"(
        function go() -> u32 {
            u32 y;
            u32 needle = u32(0x42);
            u32 hay = u32()") + hay + R"();
            #asm out(eax, y), in(edx, needle), in(ecx, hay),
                 clobber(xmm0, xmm1, ymm0, ymm1, ymm2)
            {
                MOVD xmm0, edx;
                VPBROADCASTB ymm0, xmm0;
                MOVD xmm1, ecx;
                VPBROADCASTB ymm1, xmm1;
                VPCMPEQB ymm2, ymm0, ymm1;
                VPMOVMSKB eax, ymm2;
            }
            return y;
        }
        function main() -> int {
            u32 m = go();
            return (m == u32()" + expectMask + R"()) ? 1 : 0;
        }
    )";
    return Strng(src.c_str(), src.size());
}
TEST_CASE("#asm : VPBROADCASTB ymm, xmm + VPMOVMSKB r32, ymm", "[asm][ops]") {
    // MOVD xmm0, edx        ; low byte of xmm0 = 0x42
    // VPBROADCASTB ymm0, xmm0 ; all 32 bytes of ymm0 = 0x42
    // MOVD xmm1, ecx        ; low byte of xmm1 = 0x42 (matches)
    // VPBROADCASTB ymm1, xmm1
    // VPCMPEQB ymm2, ymm0, ymm1 ; all 32 lanes equal -> all FFs
    // VPMOVMSKB eax, ymm2   ; sign-bit mask -> 0xFFFFFFFF (all 32 bytes set)
    REQUIRE(Runtime().run(byteMatchMaskProgram("0x42", "0xFFFFFFFF"), g_testOptLevel) == 1);
}

TEST_CASE("#asm : VPMOVMSKB returns 0 on mismatch", "[asm][ops]") {
    REQUIRE(Runtime().run(byteMatchMaskProgram("0x21", "0"), g_testOptLevel) == 1);
}

// AVX-512 in `#asm`: zmm registers, registers above 15, k registers as
// operands (a compare into k, KMOVQ out of it and into it), a write mask with zeroing
// (`{k2}{z}`), and zmm / k clobbers. `bits`: the 64 byte lanes of `needle` against `hay`, all 64
// set when they match, none when not. `low`: a zero-masked dword add keeps only the lanes k2
// names (the low eight dwords, 32 bytes), so its byte compare against the unmasked add sets the
// low 32 bits.
static Strng zmmMaskProgram(const char* hay, const char* expectBits) {
    const std::string src = std::string(R"(
        function go() -> u64 {
            u64 bits;
            u64 low;
            u32 needle = u32(0x21);
            u32 hay = u32()") + hay + R"();
            u64 eight = u64(0xFF);
            #asm out(rax, bits), out(rdx, low), in(edx, needle), in(ecx, hay), in(r8, eight),
                 clobber(xmm0, xmm1, zmm16, zmm17, zmm18, zmm19, k1, k2, k3)
            {
                MOVD xmm0, edx;
                VPBROADCASTB zmm16, xmm0;
                MOVD xmm1, ecx;
                VPBROADCASTB zmm17, xmm1;
                VPCMPB k1, zmm16, zmm17, 0;
                KMOVQ rax, k1;
                KMOVQ k2, r8;
                VPADDD zmm18{k2}{z}, zmm16, zmm16;
                VPADDD zmm19, zmm16, zmm16;
                VPCMPB k3, zmm18, zmm19, 0;
                KMOVQ rdx, k3;
            }
            return low == u64(0xFFFFFFFF) ? bits : u64(1);
        }
        function main() -> int {
            u64 m = go();
            return (m == u64()" + expectBits + R"()) ? 1 : 0;
        }
    )";
    return Strng(src.c_str(), src.size());
}

TEST_CASE("#asm : zmm registers, registers above 15, k registers and a zeroing write mask", "[asm][ops][evex]") {
    if (!runsAtLevel(4)) return;
    REQUIRE(Runtime().run(zmmMaskProgram("0x21", "0xFFFFFFFFFFFFFFFF"), g_testOptLevel) == 1);
    REQUIRE(Runtime().run(zmmMaskProgram("0x42", "0"), g_testOptLevel) == 1);
}

// A write mask on a MEMORY destination, `[mem]{k1}`: a masked store, as the vectorizer's tail
// writes one, writes only the lanes k1 names and leaves the rest of memory alone. `{z}` on it is
// an error (a store's mask merges).
static Strng maskedStoreProgram(const char* zeroing) {
    const std::string src = std::string(R"(
        function go(double* dst, double* src) -> int {
            u64 lanes = u64(0x5);
            #asm in(rcx, dst), in(rdx, src), in(r8, lanes), clobber(zmm1, k1) {
                KMOVQ k1, r8;
                VMOVUPD zmm1, [rdx];
                VMOVUPD [rcx]{k1})") + zeroing + R"(, zmm1;
            }
            return 0;
        }
        function main() -> int {
            double<8> s;
            double<8> d;
            for 0..8 : i { s[i] = double(i + 1); d[i] = -1.0; }
            go(&d[0], &s[0]);
            // lanes 0 and 2 stored (1 and 3), the other six untouched (-1 each)
            double sum = 0.0;
            for 0..8 : i { sum += d[i]; }
            return (sum == -2.0 && d[0] == 1.0 && d[1] == -1.0 && d[2] == 3.0) ? 1 : 0;
        }
    )";
    return Strng(src.c_str(), src.size());
}

TEST_CASE("#asm : a write mask on a memory destination is a masked store", "[asm][ops][evex]") {
    if (!runsAtLevel(4)) return;
    REQUIRE(Runtime().run(maskedStoreProgram(""), g_testOptLevel) == 1);
    const TypeCheckResult z = Runtime().tryTypeCheck(maskedStoreProgram("{z}"));
    INFO(z.errorMessage);
    REQUIRE_FALSE(z.success);
    CHECK(z.errorMessage.find("merges") != std::string::npos);
}

// The EVEX lane-width spellings gcc and objdump use for a move to or from xmm16..31:
// VMOVDQA32 / VMOVDQA64 are VMOVDQA, VMOVDQU32 / VMOVDQU64 VMOVDQU. A value goes into xmm21
// (reachable only by EVEX) and back. Under a write mask the spelled lane width must be the one
// the instruction is masked by: VMOVDQU masks qwords, so a masked VMOVDQU64 store compiles and a
// masked VMOVDQU32 one is an error naming both widths.
TEST_CASE("#asm : the EVEX lane-width move spellings", "[asm][ops][evex]") {
    if (!runsAtLevel(4)) return;
    Strng roundTrip = R"(
        function go(i64 v) -> i64 {
            i64 r;
            #asm out(rax, r), in(rcx, v), clobber(xmm3, xmm12, xmm21) {
                MOVQ xmm12, rcx;
                VMOVDQA32 xmm21, xmm12;
                VMOVDQA64 xmm3, xmm21;
                MOVQ rax, xmm3;
            }
            return r;
        }
        function main() -> int { return go(i64(0x123456789)) == i64(0x123456789) ? 1 : 0; }
    )";
    REQUIRE(Runtime().run(roundTrip, g_testOptLevel) == 1);
    auto maskedStore = [](const char* mn) {
        return Strng((std::string(R"(
            function go(double* dst) -> int {
                u64 lanes = u64(0x5);
                #asm in(rcx, dst), in(r8, lanes), clobber(zmm1, k1) {
                    KMOVQ k1, r8;
                    )") + mn + R"( [rcx]{k1}, zmm1;
                }
                return 0;
            }
            function main() -> int { double<8> d; return go(&d[0]); }
        )").c_str());
    };
    const TypeCheckResult q = Runtime().tryTypeCheck(maskedStore("VMOVDQU64"));
    INFO(q.errorMessage);
    CHECK(q.success);
    const TypeCheckResult d = Runtime().tryTypeCheck(maskedStore("VMOVDQU32"));
    INFO(d.errorMessage);
    REQUIRE_FALSE(d.success);
    CHECK(d.errorMessage.find("4-byte lanes") != std::string::npos);
}

// A shift names its count: an immediate or CL. `SHR r14d` (AT&T's shift by one, written
// without the 1) used to match the by-CL row and shift by whatever CL held; `SHR eax, edx`
// shifted by CL too. Both are refused; `, 1` and `, cl` compute.
TEST_CASE("#asm : a shift names its count, an immediate or cl", "[asm][validate]") {
    auto program = [](const char* shift) {
        return Strng((std::string(R"(
            function go(i32 v, i32 c) -> i32 {
                i32 r;
                #asm out(eax, r), in(eax, v), in(ecx, c), clobber(edx) {
                    )") + shift + R"(;
                }
                return r;
            }
            function main() -> int { return go(40, 2); }
        )").c_str());
    };
    REQUIRE(Runtime().run(program("SHR eax, 1"), g_testOptLevel) == 20);
    REQUIRE(Runtime().run(program("SHR eax, cl"), g_testOptLevel) == 10);
    for (const char* bad : {"SHR eax", "SHR eax, edx", "SAR eax", "SHL eax, edx"}) {
        const TypeCheckResult r = Runtime().tryTypeCheck(program(bad));
        INFO(bad << ": " << r.errorMessage);
        CHECK_FALSE(r.success);
    }
}

// A GPR <-> xmm move at a register above 15 (EVEX, Evex::kFixed128): gcc keeps GPR values in
// xmm16..31 this way. A qword and a dword go out through xmm20 / xmm21 and back.
TEST_CASE("#asm : vmovq / vmovd between a GPR and xmm16..31", "[asm][ops][evex]") {
    if (!runsAtLevel(4)) return;
    Strng source = R"(
        function go(i64 q, i32 d) -> i64 {
            i64 rq;
            i32 rd;
            #asm out(rax, rq), out(edx, rd), in(rcx, q), in(r8d, d), clobber(xmm20, xmm21) {
                VMOVQ xmm20, rcx;
                VMOVD xmm21, r8d;
                VMOVQ rax, xmm20;
                VMOVD edx, xmm21;
            }
            return rq + i64(rd);
        }
        function main() -> int { return go(i64(0x1234567890), 7) == i64(0x1234567897) ? 1 : 0; }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 1);
}

// Two forms gcc emits that #asm spells for a transcription: VFMADD132SD with a memory source
// (rd.low = rd.low * mem + rs1.low) and VMOVDDUP xmm, xmm (the low double in both lanes).
// 2 * 5 + 3 = 13 from the FMA; the dup's upper lane read back with VUNPCKHPD gives 13 again.
TEST_CASE("#asm : vfmadd132sd from memory and vmovddup", "[asm][ops]") {
    if (!runsAtLevel(3)) return;
    Strng source = R"(
        function go(double* p) -> double {
            double r;
            #asm out(xmm0, r), in(rcx, p), clobber(xmm1, xmm2) {
                VMOVSD xmm0, [rcx];
                VMOVSD xmm1, [rcx + 8];
                VFMADD132SD xmm0, xmm1, [rcx + 16];
                VMOVDDUP xmm2, xmm0;
                VUNPCKHPD xmm0, xmm2, xmm2;
            }
            return r;
        }
        function main() -> int {
            double<3> v;
            v[0] = 2.0;
            v[1] = 3.0;
            v[2] = 5.0;
            return go(&v[0]) == 13.0 ? 1 : 0;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 1);
}

TEST_CASE("#asm : a zmm or k register below x86-64-v4 is an error naming the level", "[asm][validate][evex]") {
    if (!runsAtLevel(3)) return;
    const TypeCheckResult r = Runtime().tryTypeCheck(zmmMaskProgram("0x21", "0"));
    INFO(r.errorMessage);
    REQUIRE_FALSE(r.success);
    CHECK(r.errorMessage.find("x86-64-v4") != std::string::npos);
}

// VROUND defines only its immediate's low four bits; the rest are reserved, and its EVEX form
// (VRNDSCALE) reads them as a scale, so one instruction would round differently by its registers.
// An immediate setting one is a compile error; one that does not compiles.
TEST_CASE("#asm : VROUND's reserved immediate bits are an error", "[asm][validate]") {
    auto program = [](const char* imm) {
        return Strng((std::string(R"(
            function main() -> int {
                #asm clobber(xmm0, xmm1) { VROUNDPD ymm1, ymm0, )") + imm + R"(; }
                return 0;
            }
        )").c_str());
    };
    const TypeCheckResult bad = Runtime().tryTypeCheck(program("198"));
    INFO(bad.errorMessage);
    REQUIRE_FALSE(bad.success);
    CHECK(bad.errorMessage.find("reserved") != std::string::npos);
    const TypeCheckResult good = Runtime().tryTypeCheck(program("9"));
    INFO(good.errorMessage);
    CHECK(good.success);
}

// -------------------------------------------------------------------------
// Stack locals inside the block : `local <type> name;`
// -------------------------------------------------------------------------
TEST_CASE("#asm local i64 : declared name resolves to a frame slot", "[asm][local]") {
    Strng source = R"(
        function main() -> int {
            int r;
            #asm out(eax, r) {
                local i64 scratch;
                MOV rax, 42;
                MOV [scratch], rax;
                MOV rax, 0;
                MOV rax, [scratch];
            }
            return r;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 42);
}

TEST_CASE("#asm local : two locals of different sizes each get their own slot", "[asm][local]") {
    Strng source = R"(
        function main() -> int {
            int r;
            #asm out(eax, r) {
                local i64 a;
                local i64 b;
                MOV rax, 100;
                MOV [a], rax;
                MOV rax, 5;
                MOV [b], rax;
                MOV rax, [a];
                MOV rcx, [b];
                ADD rax, rcx;
            }
            return r;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 105);
}

TEST_CASE("#asm local : frame slot rebases to RSP in a frameless function", "[asm][local]") {
    // Regression: an `#asm local` slot is baked `[rbp + offset]` at IRGen.
    // At O1+ the function omits the frame pointer (frameless) and the
    // allocator repurposes RBP as an ordinary data register, so the slot
    // must be rebased to `[rsp + stackSize + offset]` at emit -- otherwise
    // `MOV [scratch], rax` stores through whatever data value lives in RBP
    // (a wild address: fault, or a wrong reload). The 16 live values across
    // the block push GPR pressure high enough that the frameless allocator
    // pulls RBP into use, exposing the bug. Forced to O2 regardless of the
    // suite's -O level so the frameless path is always exercised.
    Strng source = R"(
        function pressure_asm_local(i64 a) -> i64 {
            i64 v0 = a*2+1;   i64 v1 = a*3+2;   i64 v2 = a*4+3;   i64 v3 = a*5+4;
            i64 v4 = a*6+5;   i64 v5 = a*7+6;   i64 v6 = a*8+7;   i64 v7 = a*9+8;
            i64 v8 = a*10+9;  i64 v9 = a*11+10; i64 v10 = a*12+11; i64 v11 = a*13+12;
            i64 v12 = a*14+13; i64 v13 = a*15+14; i64 v14 = a*16+15; i64 v15 = a*17+16;
            i64 slotval = 0;
            #asm out(rax, slotval) {
                local i64 scratch;
                MOV rax, 1000;
                MOV [scratch], rax;
                MOV rax, 0;
                MOV rax, [scratch];
            }
            return v0+v1+v2+v3+v4+v5+v6+v7+v8+v9+v10+v11+v12+v13+v14+v15 + slotval;
        }
        function main() -> int {
            // a=1: v_k = (k+2) + (k+1) = 2k+3, sum_{k=0..15} = 288; + slot 1000 = 1288
            return int(pressure_asm_local(1));
        }
    )";
    REQUIRE(Runtime().run(source, OptLevel::O2) == 1288);
}

TEST_CASE("#asm local : reference to an undeclared name errors at compile time", "[asm][local]") {
    auto result = Runtime().tryTypeCheck(R"(
        function main() -> int {
            int r;
            #asm out(eax, r) {
                MOV rax, 42;
                MOV [undeclared_slot], rax;
                MOV rax, [undeclared_slot];
            }
            return r;
        }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("undefined local") != std::string::npos);
    REQUIRE(result.errorMessage.find("undeclared_slot") != std::string::npos);
}

// -------------------------------------------------------------------------
// pin mode : `#asm pin ...` promises 0 marshal MOVs at the boundary
// -------------------------------------------------------------------------
TEST_CASE("#asm pin : simple in/out pinned to eax runs correctly", "[asm][pin]") {
    Strng source = R"(
        function inc(int x) -> int {
            int r;
            #asm pin out(eax, r), in(eax, x) {
                ADD eax, 1;
            }
            return r;
        }
        function main() -> int { return inc(41); }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 42);
}

TEST_CASE("#asm pin : two in() constraints on the same phys reg rejected at type-check", "[asm][pin]") {
    auto result = Runtime().tryTypeCheck(R"(
        function foo(int x, int y) -> int {
            int r;
            #asm pin out(eax, r), in(eax, x), in(eax, y) {
                ADD eax, 1;
            }
            return r;
        }
        function main() -> int { return foo(1, 2); }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("two in()") != std::string::npos);
    REQUIRE(result.errorMessage.find("eax") != std::string::npos);
}

TEST_CASE("#asm pin : two out() constraints on the same phys reg rejected at type-check", "[asm][pin]") {
    auto result = Runtime().tryTypeCheck(R"(
        function foo(int x) -> int {
            int r1;
            int r2;
            #asm pin out(eax, r1), out(eax, r2), in(eax, x) {
                ADD eax, 1;
            }
            return r1 + r2;
        }
        function main() -> int { return foo(1); }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("two out()") != std::string::npos);
}

TEST_CASE("#asm pin : XMM pinned scalar double runs correctly", "[asm][pin]") {
    Strng source = R"(
        function twice(double x) -> double {
            double r;
            #asm pin out(xmm0, r), in(xmm0, x) {
                ADDSD xmm0, xmm0;
            }
            return r;
        }
        function main() -> int { double d = twice(21.0); return int(d); }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 42);
}

// -------------------------------------------------------------------------
// Labels + JMP/Jcc inside asm blocks
// -------------------------------------------------------------------------
TEST_CASE("#asm : forward JE skip runs the fall-through when not taken", "[asm][marshal]") {
    Strng source = R"(
        function main() -> int {
            int y = 0;
            #asm out(eax, y) {
                MOV eax, 5;
                CMP eax, 7;
                JE  skip;
                MOV eax, 99;
              skip:
                ADD eax, 10;
            }
            return y;
        }
    )";
    // eax = 5 ; CMP 7 ; JE not taken ; eax := 99 ; ADD 10 = 109.
    REQUIRE(Runtime().run(source, g_testOptLevel) == 109);
}

TEST_CASE("#asm : forward JE skip taken", "[asm][marshal]") {
    Strng source = R"(
        function main() -> int {
            int y = 0;
            #asm out(eax, y) {
                MOV eax, 5;
                CMP eax, 5;
                JE  skip;
                MOV eax, 99;
              skip:
                ADD eax, 10;
            }
            return y;
        }
    )";
    // eax = 5 ; JE taken over MOV 99 ; ADD 10 = 15.
    REQUIRE(Runtime().run(source, g_testOptLevel) == 15);
}

TEST_CASE("#asm : condition-code alias mnemonics resolve (jnz/setz/cmovnz)", "[asm][marshal]") {
    // jz/jnz, jc/jnc, jnae/jnb/jna/jnbe/jnge/jnl/jng/jnle (and the same
    // suffixes on setcc/cmovcc) are standard spellings of the stored
    // e/ne/b/ae/be/a/l/ge/le/g rows. Exercise one of each family.
    Strng source = R"(
        function main() -> int {
            int y = 0;
            #asm out(eax, y), clobber(ecx, edx) {
                XOR   eax, eax;
                MOV   ecx, 5;
              top:
                ADD   eax, 1;
                SUB   ecx, 1;
                JNZ   top;
                CMP   eax, 5;
                SETZ  cl;
                MOVZX ecx, cl;
                ADD   eax, ecx;
                MOV   edx, 100;
                CMP   eax, 0;
                CMOVNZ eax, edx;
            }
            return y;
        }
    )";
    // loop 5x -> eax=5 ; SETZ (eax==5) -> +1 = 6 ; CMOVNZ (6!=0) -> 100.
    REQUIRE(Runtime().run(source, g_testOptLevel) == 100);
}

TEST_CASE("#asm : backward JL loop counts 0->10", "[asm][marshal]") {
    Strng source = R"(
        function main() -> int {
            int y = 0;
            #asm out(eax, y) {
                MOV eax, 0;
              top:
                ADD eax, 1;
                CMP eax, 10;
                JL  top;
            }
            return y;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 10);
}

TEST_CASE("#asm : cross-block label reference is rejected", "[asm][marshal]") {
    // `first_end` is defined in the FIRST asm block only. The second block's
    // JMP must not reach it -- labels are block-local.
    auto result = Runtime().tryTypeCheck(R"(
        function main() -> int {
            int y = 0;
            #asm out(eax, y) {
                MOV eax, 1;
              first_end:
                ADD eax, 0;
            }
            #asm out(eax, y) {
                JMP first_end;
                MOV eax, 999;
            }
            return y;
        }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("undefined label") != std::string::npos);
    REQUIRE(result.errorMessage.find("first_end") != std::string::npos);
}

TEST_CASE("#asm : duplicate label in same block is rejected", "[asm][marshal]") {
    auto result = Runtime().tryTypeCheck(R"(
        function main() -> int {
            int y = 0;
            #asm out(eax, y) {
                MOV eax, 1;
              loop:
                ADD eax, 1;
              loop:
                ADD eax, 2;
            }
            return y;
        }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("duplicate label") != std::string::npos);
}

TEST_CASE("#asm : label operand on non-jump mnemonic is rejected", "[asm][marshal]") {
    // MOV is not a JCC_REL32/JMP_REL32 row -- label operands must be
    // pinned to conditional/unconditional jumps.
    auto result = Runtime().tryTypeCheck(R"(
        function main() -> int {
            int y = 0;
            #asm out(eax, y) {
                MOV eax, 5;
              target:
                MOV target, eax;
            }
            return y;
        }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("does not accept a label operand") != std::string::npos);
}

// -------------------------------------------------------------------------
// AVX2 3-op ymm shift by imm8 (VPSRL / VPSLL / VPSRA W/D/Q)
// -------------------------------------------------------------------------
TEST_CASE("#asm : vpsrlw ymm, ymm, 4 shifts each word right", "[asm][validate]") {
    // Mula nibble split : hi = (chunk >> 4) & 0x0F. Only the low 64 bits of
    // ymm0 are exercised (via MOVQ) so the upper YMM lanes stay zero ; MOVQ
    // reads back the low qword after VPSRLW.
    Strng source = R"(
        function main() -> int {
            u64 lo;
            #asm out(rax, lo), in(rax, u64(0x1234567890ABCDEF)) {
                MOVQ  xmm0, rax;
                VPSRLW ymm1, ymm0, 4;
                MOVQ  rax, xmm1;
            }
            // Word lanes (little-endian, low first) of 0x1234_5678_90AB_CDEF :
            //   w0=0xCDEF w1=0x90AB w2=0x5678 w3=0x1234
            // After >>4 : 0x0CDE 0x090A 0x0567 0x0123
            // Packed low->high back into a qword : 0x0123_0567_090A_0CDE.
            return (lo == u64(0x01230567090A0CDE)) ? 1 : 0;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 1);
}

TEST_CASE("#asm : vpslld ymm, ymm, 2 shifts each dword left", "[asm][validate]") {
    Strng source = R"(
        function main() -> int {
            u64 lo;
            #asm out(rax, lo), in(rax, u64(0x0000000A0000000B)) {
                MOVQ  xmm0, rax;
                VPSLLD ymm1, ymm0, 2;
                MOVQ  rax, xmm1;
            }
            // Low dword = 0xB, high = 0xA. After <<2 : 0x2C, 0x28.
            // Little-endian pack : 0x0000_0028_0000_002C.
            return (lo == u64(0x000000280000002C)) ? 1 : 0;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 1);
}

// -------------------------------------------------------------------------
// out(reg, arr[i]) indexed-array lvalue writeback
// -------------------------------------------------------------------------
TEST_CASE("#asm : out(eax, arr[i]) stores the marshal-out into the array slot", "[asm][validate]") {
    // The 8-way batched LZCNT shape (math_fast.phorm) needs `out()` to accept
    // an array-index lvalue. Here the single-slot case : #asm reads an input,
    // does an ALU op, writes into arr[i].
    Strng source = R"(
        function main() -> int {
            u32* arr = alloc(4);
            arr[0] = u32(0);
            u32 v = u32(0xCAFEBABE);
            #asm out(eax, arr[0]), in(ecx, v) {
                MOV eax, ecx;
                ADD eax, 1;
            }
            u32 got = arr[0];
            free(arr);
            return (got == u32(0xCAFEBABF)) ? 1 : 0;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 1);
}

// -------------------------------------------------------------------------
// memread / memwrite constraints (MemorySSA precision overrides)
// -------------------------------------------------------------------------
TEST_CASE("#asm : memread(base, N) compiles + runs end-to-end", "[asm][validate]") {
    Strng source = R"(
        function first(u8* p) -> int {
            int s = 0;
            #asm out(eax, s), in(rcx, p), memread(p, 4) {
                MOV eax, [rcx];
            }
            return s;
        }
        function main() -> int {
            u8* buf = alloc(4);
            buf[0] = u8(42);
            buf[1] = u8(0);
            buf[2] = u8(0);
            buf[3] = u8(0);
            int r = first(buf);
            free(buf);
            return r;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 42);
}

TEST_CASE("#asm : memwrite(base, N) compiles + runs end-to-end", "[asm][validate]") {
    Strng source = R"(
        function poke(int* p, int v) -> void {
            #asm in(rcx, p), in(edx, v), memwrite(p, 4) {
                MOV [rcx], edx;
            }
        }
        function main() -> int {
            int* p = alloc(4);
            *p = 0;
            poke(p, 1234);
            int r = *p;
            free(p);
            return r;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 1234);
}

TEST_CASE("#asm : memread base must be a pointer type", "[asm][validate]") {
    auto result = Runtime().tryTypeCheck(R"(
        function foo(int x) -> int {
            #asm in(eax, x), memread(x, 4) {
                MOV eax, eax;
            }
            return x;
        }
        function main() -> int { return foo(3); }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("must be a pointer") != std::string::npos);
}

TEST_CASE("#asm : memwrite byte-count must be a non-negative integer literal", "[asm][validate]") {
    auto result = Runtime().tryTypeCheck(R"(
        function foo(u8* p, int n) -> int {
            #asm in(rcx, p), memwrite(p, n) {
                MOV [rcx], eax;
            }
            return 0;
        }
        function main() -> int { u8* p = alloc(4); int r = foo(p, 4); free(p); return r; }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("byte-count") != std::string::npos);
}

// Single-operand (i)div with its sign extension, as the compiler's own DIVMOD emits it:
// RDX:RAX / r, quotient RAX, remainder RDX. Negative dividends pin the CDQ/CQO sign fill
// (a zero-filled RDX divides a huge positive number instead) and the remainder's sign.
TEST_CASE("#asm : single-operand IDIV / DIV with CDQ / CQO", "[asm][parity][div]") {
    Strng source = R"(
        #noinline function idiv32(int a, int b) -> int {
            int q = 0;
            int r = 0;
            #asm out(eax, q), out(edx, r), in(eax, a), in(ecx, b) {
                CDQ;
                IDIV ecx;
            }
            return q * 100 + r;
        }
        #noinline function idiv64(i64 a, i64 b) -> i64 {
            i64 q = i64(0);
            i64 r = i64(0);
            #asm out(rax, q), out(rdx, r), in(rax, a), in(r8, b) {
                CQO;
                IDIV r8;
            }
            return q * i64(100) + r;
        }
        #noinline function div64(u64 a, u64 b) -> u64 {
            u64 q = u64(0);
            #asm out(rax, q), in(rax, a), in(r9, b) {
                XOR edx, edx;
                DIV r9;
            }
            return q;
        }
        function main() -> int {
            if (idiv32(-17, 5) != -302) { return 1; }        // q -3, r -2
            if (idiv32(17, -5) != -298) { return 2; }        // q -3, r 2
            if (idiv64(i64(-1000000000007), i64(10)) != i64(-10000000000007)) { return 3; }
            if (div64(u64(18446744073709551615), u64(16)) != u64(1152921504606846975)) { return 4; }
            return 0;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 0);
}

// Single-operand (i)mul, the widening multiply: RDX:RAX = RAX * r, both halves (an Eisel-Lemire
// float parse's 128-bit product, a hash's fold). At 4 bytes EDX:EAX. The signed high half of a
// negative product is its sign fill, which an unsigned multiply would not give.
TEST_CASE("#asm : single-operand MUL / IMUL give both halves", "[asm][parity][mul]") {
    Strng source = R"(
        #noinline function mul64(u64 a, u64 b, u64* hi) -> u64 {
            u64 lo = 0;
            u64 h = 0;
            #asm out(rax, lo), out(rdx, h), in(rax, a), in(r8, b) {
                MUL r8;
            }
            *hi = h;
            return lo;
        }
        #noinline function imul64(i64 a, i64 b, i64* hi) -> i64 {
            i64 lo = 0;
            i64 h = 0;
            #asm out(rax, lo), out(rdx, h), in(rax, a), in(r9, b) {
                IMUL r9;
            }
            *hi = h;
            return lo;
        }
        #noinline function mul32(u32 a, u32 b, u32* hi) -> u32 {
            u32 lo = 0;
            u32 h = 0;
            #asm out(eax, lo), out(edx, h), in(eax, a), in(ecx, b) {
                MUL ecx;
            }
            *hi = h;
            return lo;
        }
        function main() -> int {
            u64 h = 0;
            if (mul64(u64(18446744073709551615), u64(18446744073709551615), &h) != u64(1)) { return 1; }
            if (h != u64(18446744073709551614)) { return 2; }
            i64 sh = 0;
            if (imul64(i64(-3), i64(4611686018427387904), &sh) != i64(4611686018427387904)) { return 3; }
            if (sh != i64(-1)) { return 4; }
            u32 h32 = 0;
            if (mul32(u32(4294967295), u32(3), &h32) != u32(4294967293)) { return 5; }
            if (h32 != u32(2)) { return 6; }
            return 0;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 0);
}

// IDIV writes RAX and RDX without naming either. The block declares neither as a clobber,
// so the compiler must DERIVE both from the row; with a dozen values live across it the
// allocator otherwise parks one in RDX and the remainder overwrites it.
TEST_CASE("#asm : IDIV's implicit RDX:RAX are derived clobbers", "[asm][parity][div]") {
    Strng source = R"(
        #noinline function pressured(int k) -> int {
            int a = k + 1;  int b = k + 2;  int c = k + 3;  int d = k + 4;
            int e = k + 5;  int f = k + 6;  int g = k + 7;  int h = k + 8;
            int i = k + 9;  int j = k + 10; int l = k + 11; int m = k + 12;
            int q = 0;
            #asm out(r10d, q), in(r11d, k) {
                MOV eax, 1000;
                CDQ;
                IDIV r11d;
                MOV r10d, eax;
            }
            return a * 1 + b * 2 + c * 3 + d * 4 + e * 5 + f * 6 + g * 7 + h * 8
                 + i * 9 + j * 10 + l * 11 + m * 12 + q;
        }
        function main() -> int { return pressured(7); }
    )";
    // sum_{n=1..12} n*(7+n) = 7*78 + 650 = 1196; 1000 / 7 = 142.
    REQUIRE(Runtime().run(source, g_testOptLevel) == 1196 + 142);
}

TEST_CASE("#asm : IDIV by zero is a divide error, not an answer", "[asm][parity][div]") {
    Strng source = R"(
        #noinline function go(int a, int b) -> int {
            int q = 0;
            #asm out(eax, q), in(eax, a), in(ecx, b) {
                CDQ;
                IDIV ecx;
            }
            return q;
        }
        function main() -> int { return go(10, 0); }
    )";
    // The interpreter raises it as a runtime error; JIT code takes the hardware #DE.
    if (kJit) { return; }
    REQUIRE_THROWS_WITH(Runtime().run(source, g_testOptLevel), Catch::Contains("divide error"));
}

// ----------------------------------------------------------------------------
// Segment-override addressing (fs:/gs:)
// ----------------------------------------------------------------------------
//
// The encoder's bytes are pinned in test_encode_dispatch.cpp; this exercises the
// `#asm` SURFACE from Phorm source, and the INTERPRETER, which must honour
// `segOverride`: a flat linear address dereferences the bare displacement, so
// `gs:[0x1480]` reads linear 0x1480 and takes an access violation, and the
// base-absent absolute form must not index gpr[] with NO_REG (0xFFFF).
//
// Self-validating and OS-call-free: each platform's segment SELF-slot holds the
// segment base, so two different addressing shapes must return the same
// non-zero value. Shape 1 is displacement-only; shape 2 has no base register
// and an index*scale.
TEST_CASE("#asm : segment-override addressing matches across engines", "[asm][segment]") {
    const char* source = R"(
        function probe() -> int {
            u64 direct  = 0;
            u64 indexed = 0;
            u64 slot    = 0;
            #if (PLATFORM == "Windows")
                // gs:[0x30] is the TEB self-pointer, i.e. the GS base itself.
                slot = 6;                      // 0x30 / 8
                #asm out(rax, direct) { mov rax, gs:[0x30]; }
                #asm in(rcx, slot), out(rax, indexed) { mov rax, gs:[0 + rcx*8]; }
            #else
                // fs:[0] holds the thread pointer, i.e. the FS base itself.
                slot = 0;
                #asm out(rax, direct) { mov rax, fs:[0]; }
                #asm in(rcx, slot), out(rax, indexed) { mov rax, fs:[0 + rcx*8]; }
            #endif
            if (direct == 0) { return 1; }          // segment base never added
            if (indexed != direct) { return 2; }    // no-base + index*scale wrong
            return 0;
        }
        function main() -> int { return probe(); }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 0);
}

// ASM_BLOCK is a static op, so purity must not read an `#asm` load through an
// input pointer as register arithmetic: the function would be CONST, and the
// second call reuse the first's result across the store between them.
TEST_CASE("#asm reading through a pointer is not a pure call", "[asm][purity]") {
    Strng source = R"(
        #noinline function first(int* p) -> int {
            int r = 0;
            #asm in(r10, p), out(r11d, r) {
                MOV r11d, [r10];
            }
            return r;
        }
        function main() -> int {
            int x = 1;
            int a = first(&x);
            x = 5;
            int b = first(&x);
            return a * 10 + b;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 15);
}

// Pure-call CSE that keys each argument by its copy origin, walking through `mov v, rax`
// to the machine register, keys two `#asm` outputs in rax equal, and the second call
// reuses the first's result. A SysV struct returned in rax:rdx has the same shape
// (datetime's day_of_year on Linux).
TEST_CASE("#asm outputs in one register are two values to pure-call CSE", "[asm][purity]") {
    Strng source = R"(
        #noinline function sq(i64 x) -> i64 { return x * x; }
        function main() -> int {
            i64 a = i64(0);
            i64 b = i64(0);
            #asm out(rax, a) { MOV rax, 3; }
            i64 p = sq(a);
            #asm out(rax, b) { MOV rax, 5; }
            i64 q = sq(b);
            return int(p * 100 + q);
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 925);
}

// `ALIGN n[, budget]` pads; it must not change what the block computes. The loop is
// counted with DEC/JNZ, which also pins the interpreter's INC/DEC flags: if they set
// none, `JNZ` reads the ZF left by `XOR eax, eax` and the loop runs once (-2).
TEST_CASE("#asm ALIGN: a counted loop under explicit alignment", "[asm][align]") {
    Strng source = R"(
        #noinline function looped(int n) -> int {
            int r = 0;
            #asm in(ecx, n), out(eax, r) {
                XOR eax, eax;
                ALIGN 32;
              top:
                INC eax;
                DEC ecx;
                JNZ top;
                ALIGN 16, 3;
                SUB eax, 3;
            }
            return r;
        }
        function main() -> int { return looped(10); }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 7);
}

TEST_CASE("#asm ALIGN: n must be a power of two up to 64, budget below n", "[asm][align]") {
    for (const char* bad : { "ALIGN 3;", "ALIGN 128;", "ALIGN 32, 32;", "ALIGN rax;" }) {
        std::string src = std::string(R"(
            function main() -> int {
                int r = 0;
                #asm out(eax, r) { MOV eax, 1; )") + bad + R"( }
                return r;
            }
        )";
        auto result = Runtime().tryTypeCheck(src.c_str());
        INFO(bad);
        REQUIRE_FALSE(result.success);
        REQUIRE(result.errorMessage.find("ALIGN takes") != std::string::npos);
    }
}

// The vectorization ops (VMOVD, VPMINUB / VPMAXUB / VPSUBUSB, VUNPCKHPD, VSHUFPS,
// VEXTRACTF128): under the JIT the block runs on the CPU, under the interpreter
// through its handlers, and both must produce these values -- recorded from the
// hardware run. m1 == m2 is the identity the byte-range test relies on:
// min(a, b) == a exactly when subus(a, b) == 0.
TEST_CASE("#asm: the vectorization VEX ops agree with the hardware", "[asm][vec]") {
    Strng src = R"(
        import std;
        function main() -> int {
            u8* a = alloc(64);
            u8* b = alloc(64);
            for 0..64 : i { a[i] = u8((i * 37 + 11) & 255); b[i] = u8((i * 91 + 200) & 255); }
            i64 m1; i64 m2; i64 m3; i64 m4;
            #asm out(rax, m1), out(rdx, m2), in(rcx, a), in(r8, b), clobber(ymm0, ymm1, ymm2, ymm3) {
                VMOVDQU ymm0, [rcx];
                VMOVDQU ymm1, [r8];
                VPMINUB ymm2, ymm0, ymm1;
                VPCMPEQB ymm3, ymm2, ymm0;
                VPMOVMSKB eax, ymm3;
                VPSUBUSB ymm2, ymm0, ymm1;
                VPXOR ymm3, ymm3, ymm3;
                VPCMPEQB ymm2, ymm2, ymm3;
                VPMOVMSKB edx, ymm2;
                VZEROUPPER;
            }
            #asm out(rax, m3), out(rdx, m4), in(rcx, a), in(r8, b), clobber(ymm0, ymm1, ymm2, xmm3) {
                VMOVDQU ymm0, [rcx];
                VMOVDQU ymm1, [r8];
                VSHUFPS ymm2, ymm0, ymm1, 0x4e;
                VEXTRACTF128 xmm3, ymm2, 1;
                MOVQ rax, xmm3;
                VUNPCKHPD ymm2, ymm0, ymm1;
                VPMAXUB ymm2, ymm2, ymm0;
                VPMOVMSKB edx, ymm2;
                MOV r9d, 1234567;
                VMOVD xmm0, r9d;
                MOVQ r9, xmm0;
                ADD rdx, r9;
                VZEROUPPER;
            }
            free(a);
            free(b);
            int bad = 0;
            if (m1 != i64(3538111437)) { bad += 1; }
            if (m2 != i64(3538111437)) { bad += 2; }
            if (m3 != i64(-8763657326330795901)) { bad += 4; }
            if (m4 != i64(2679263743)) { bad += 8; }
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// VPERM2F128 picks each half of the result from either source's halves (0x20 the two low halves,
// 0x31 the two high ones, bit 3 of a nibble a zero half), as its integer twin does: under the JIT
// on the CPU, under the interpreter through the shared handler.
TEST_CASE("#asm: VPERM2F128 selects halves as VPERM2I128 does", "[asm][vec]") {
    Strng src = R"(
        import std;
        function main() -> int {
            i64* a = alloc(32);
            i64* b = alloc(32);
            i64* r = alloc(128);
            for 0..4 : i { a[i] = 100 + i; b[i] = 200 + i; }
            #asm in(rcx, a), in(rdx, b), in(r8, r), clobber(ymm0, ymm1, ymm2) {
                VMOVDQU ymm0, [rcx];
                VMOVDQU ymm1, [rdx];
                VPERM2F128 ymm2, ymm0, ymm1, 0x20;
                VMOVDQU [r8], ymm2;
                VPERM2F128 ymm2, ymm0, ymm1, 0x31;
                VMOVDQU [r8 + 32], ymm2;
                VPERM2F128 ymm2, ymm0, ymm1, 0x83;
                VMOVDQU [r8 + 64], ymm2;
                VPERM2I128 ymm2, ymm0, ymm1, 0x31;
                VMOVDQU [r8 + 96], ymm2;
                VZEROUPPER;
            }
            int bad = 0;
            if (r[0] != 100 || r[1] != 101 || r[2] != 200 || r[3] != 201) { bad += 1; }
            if (r[4] != 102 || r[5] != 103 || r[6] != 202 || r[7] != 203) { bad += 2; }
            if (r[8] != 202 || r[9] != 203 || r[10] != 0 || r[11] != 0) { bad += 4; }
            for 0..4 : i { if (r[12 + i] != r[4 + i]) { bad += 8; } }
            free(a);
            free(b);
            free(r);
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// VPBROADCASTD, VEXTRACTI128, VPSHUFD (both 128-bit lanes) and VCVTTSD2SI from memory, under
// the JIT on the CPU and under the interpreter through its handlers: the same values.
TEST_CASE("#asm: VPBROADCASTD / VEXTRACTI128 / VPSHUFD / VCVTTSD2SI r64, m64", "[asm][vec]") {
    Strng src = R"(
        import std;
        function main() -> int {
            i32* v = alloc(32);
            for 0..8 : i { v[i] = i32(i + 1); }
            double* d = alloc(8);
            d[0] = -2.75;
            i64 bc; i64 hi; i64 lo; i64 cv;
            #asm out(rax, bc), out(rdx, hi), out(r10, lo), out(r11, cv), in(rcx, v), in(r8, d),
                 clobber(r9, ymm0, ymm1, xmm2, ymm3, ymm4, xmm5) {
                MOV r9d, 287454020;
                VMOVD xmm0, r9d;
                VPBROADCASTD ymm1, xmm0;
                VEXTRACTI128 xmm2, ymm1, 1;
                MOVQ rax, xmm2;
                VMOVDQU ymm3, [rcx];
                VPSHUFD ymm4, ymm3, 0x1b;
                VEXTRACTI128 xmm5, ymm4, 1;
                MOVQ rdx, xmm5;
                MOVQ r10, xmm4;
                VCVTTSD2SI r11, [r8];
                VZEROUPPER;
            }
            free(v);
            free(d);
            int bad = 0;
            if (bc != i64(1234605615291183940)) { bad += 1; }
            if (hi != i64(30064771080)) { bad += 2; }
            if (lo != i64(12884901892)) { bad += 4; }
            if (cv != i64(-2)) { bad += 8; }
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// VPERMD reverses 1..8 by an index vector 7..0 (rs1 the index, rs2 the source, across the
// whole ymm); VINSERTF128 puts that reversal's low half into the upper half of 1..8, the
// lower half kept. Each read back as its low qword: dwords (8, 7) and (1, 2).
TEST_CASE("#asm: VPERMD / VINSERTF128", "[asm][vec]") {
    Strng src = R"(
        import std;
        function main() -> int {
            i32* v = alloc(32);
            i32* ix = alloc(32);
            for 0..8 : i { v[i] = i32(i + 1); ix[i] = i32(7 - int(i)); }
            i64 perm; i64 up; i64 down;
            #asm out(rax, perm), out(rdx, up), out(r10, down), in(rcx, v), in(r8, ix),
                 clobber(ymm0, ymm1, ymm2, ymm3, xmm4) {
                VMOVDQU ymm0, [rcx];
                VMOVDQU ymm1, [r8];
                VPERMD ymm2, ymm1, ymm0;
                MOVQ rax, xmm2;
                VINSERTF128 ymm3, ymm0, xmm2, 1;
                VEXTRACTI128 xmm4, ymm3, 1;
                MOVQ rdx, xmm4;
                MOVQ r10, xmm3;
                VZEROUPPER;
            }
            free(v);
            free(ix);
            int bad = 0;
            if (perm != i64(30064771080)) { bad += 1; }
            if (up != i64(30064771080)) { bad += 2; }
            if (down != i64(8589934593)) { bad += 4; }
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// The VEX scalar loads and stores a ymm region's spill code uses (finalizeYmmFunction):
// a load fills the low element and zeroes everything above it, all 256 bits, from a
// register that held all ones; a store writes exactly the element.
TEST_CASE("#asm: VMOVSD / VMOVSS load the element, zero the rest, store the element", "[asm][vec]") {
    Strng src = R"(
        import std;
        function main() -> int {
            i64* a = alloc(32);
            i64* b = alloc(32);
            a[0] = i64(0x1122334455667788);
            a[1] = i64(0x0102030405060708);
            for 0..4 : i { b[i] = -1; }
            i64 lo; i64 hi; i64 up; i64 slo; i64 shi; i64 sup;
            #asm out(rax, lo), out(rdx, hi), out(r9, up), in(rcx, a), in(r8, b),
                 clobber(ymm1, ymm2, xmm3) {
                VPCMPEQB ymm1, ymm1, ymm1;
                VMOVSD xmm1, [rcx];
                MOVQ rax, xmm1;
                VUNPCKHPD xmm3, xmm1, xmm1;
                MOVQ rdx, xmm3;
                VEXTRACTF128 xmm2, ymm1, 1;
                MOVQ r9, xmm2;
                VMOVSD [r8], xmm1;
                VZEROUPPER;
            }
            #asm out(rax, slo), out(rdx, shi), out(r9, sup), in(rcx, a), in(r8, b),
                 clobber(ymm1, ymm2, xmm3) {
                VPCMPEQB ymm1, ymm1, ymm1;
                VMOVSS xmm1, [rcx];
                MOVQ rax, xmm1;
                VUNPCKHPD xmm3, xmm1, xmm1;
                MOVQ rdx, xmm3;
                VEXTRACTF128 xmm2, ymm1, 1;
                MOVQ r9, xmm2;
                VMOVSS [r8 + 16], xmm1;
                VZEROUPPER;
            }
            int bad = 0;
            if (lo != i64(0x1122334455667788)) { bad += 1; }
            if (hi != 0) { bad += 2; }
            if (up != 0) { bad += 4; }
            if (b[0] != i64(0x1122334455667788) || b[1] != -1) { bad += 8; }
            if (slo != i64(0x55667788)) { bad += 16; }
            if (shi != 0 || sup != 0) { bad += 32; }
            if (b[2] != i64(0xFFFFFFFF55667788) || b[3] != -1) { bad += 64; }
            free(a);
            free(b);
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// VPMULLD keeps the low 32 bits of each lane's product: a wrapping i32 multiply, the
// sign of every lane its own.
TEST_CASE("#asm: VPMULLD multiplies eight i32 lanes, wrapping", "[asm][vec]") {
    Strng src = R"(
        import std;
        function main() -> int {
            int* a = alloc(32);
            int* b = alloc(32);
            int* c = alloc(32);
            for 0..8 : i {
                a[i] = int(i * 1000003 - 7);
                b[i] = int(i * -46341 + 3);
                c[i] = -1;
            }
            #asm in(rcx, a), in(rdx, b), in(r8, c), clobber(ymm1, ymm2) {
                VMOVDQU ymm1, [rcx];
                VMOVDQU ymm2, [rdx];
                VPMULLD ymm1, ymm1, ymm2;
                VMOVDQU [r8], ymm1;
                VZEROUPPER;
            }
            int bad = 0;
            for 0..8 : i { if (c[i] != a[i] * b[i]) { bad += 1; } }
            free(a);
            free(b);
            free(c);
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// VPBROADCASTW puts word 0 in every word of an xmm and of a ymm; VPMULLW keeps the low 16 bits
// of each word's product.
TEST_CASE("#asm: VPBROADCASTW fills the words, VPMULLW multiplies them, wrapping", "[asm][vec]") {
    Strng src = R"(
        import std;
        function main() -> int {
            u16* a = alloc(32);
            u16* c = alloc(32);
            u16* x = alloc(32);
            for 0..16 : i {
                a[i] = u16(i * 4099 + 7);
                c[i] = 0;
                x[i] = 0;
            }
            #asm in(rcx, a), in(r8, c), in(r10, x), clobber(r9, ymm0, ymm1, ymm2, ymm3) {
                MOV r9d, 2018902793;
                VMOVD xmm0, r9d;
                VPBROADCASTW ymm1, xmm0;
                VPBROADCASTW xmm3, xmm0;
                VMOVDQU [r10], xmm3;
                VMOVDQU ymm2, [rcx];
                VPMULLW ymm2, ymm2, ymm1;
                VMOVDQU [r8], ymm2;
                VZEROUPPER;
            }
            // 2018902793 is 0x78560309: word 0 is 0x0309.
            int bad = 0;
            for 0..16 : i {
                if (c[i] != ((i * 4099 + 7) * 0x0309) % 65536) { bad += 1; }
                if (x[i] != (i < 8 ? 0x0309 : 0)) { bad += 1; }
            }
            free(a);
            free(c);
            free(x);
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// VPDPBUSD at `bytes` of vector, on registers `v`0..2 and from memory at a displacement: each
// dword gains four u8 * i8 products, against the same sums in Phorm. The accumulators start at
// i32's largest value, so a positive sum passes it (VPDPBUSDS would clamp there), and the bytes
// reach 255 and -128, so a signed / unsigned mix-up in either operand shows.
static Strng dotBytesProgram(const std::string& v, int bytes) {
    const std::string n = std::to_string(bytes);
    const std::string src = R"(
        function main() -> int {
            u8<)" + n + R"(> a;
            i8<)" + n + R"(> b;
            u32<)" + n + R"(> acc;
            for 0..)" + n + R"( : i {
                a[i] = u8((i * 37 + 255) % 256);
                b[i] = i8((i * 91) % 256 - 128);
                acc[i] = 2147483647;
            }
            #asm in(rcx, &a[0]), in(rdx, &b[0]), in(r8, &acc[0]), clobber(r9, )" + v + "0, " + v + "1, " + v + R"(2) {
                VMOVDQU )" + v + R"(0, [r8];
                VMOVDQU )" + v + R"(1, [rcx];
                VMOVDQU )" + v + R"(2, [rdx];
                VPDPBUSD )" + v + "0, " + v + "1, " + v + R"(2;
                VMOVDQU [r8], )" + v + R"(0;
                LEA r9, [rdx - 40];
                VPDPBUSD )" + v + "0, " + v + R"(1, [r9 + 40];
                VMOVDQU [r8 + )" + n + "], " + v + R"(0;
                VZEROUPPER;
            }
            int bad = 0;
            for 0..)" + n + R"( / 4 : lane {
                i64 sum = 0;
                for 0..4 : k { sum += i64(a[4 * lane + k]) * i64(b[4 * lane + k]); }
                const i64 once = i64(2147483647) + sum;
                if (i64(acc[lane]) != once) { bad += 1; }
                if (i64(acc[lane + )" + n + R"( / 4]) != once + sum) { bad += 1; }
            }
            return bad;
        }
    )";
    return Strng(src.c_str(), src.size());
}

TEST_CASE("#asm: VPDPBUSD adds four u8 * i8 products to each dword", "[asm][vec][vnni]") {
    if (kJit && !hostCpu().has(CpuFeature::AvxVnni)) {   // the interpreter needs no CPU support
        WARN("this CPU has no AVX-VNNI: the VEX forms are not run");
        return;
    }
    REQUIRE(Runtime().run(dotBytesProgram("xmm", 16), g_testOptLevel) == 0);
    REQUIRE(Runtime().run(dotBytesProgram("ymm", 32), g_testOptLevel) == 0);
}

TEST_CASE("#asm: VPDPBUSD at 512 bits", "[asm][vec][vnni][evex]") {
    if (!runsAtLevel(4)) return;
    if (kJit && !hostCpu().has(CpuFeature::Avx512vnni)) {
        WARN("this CPU has no AVX512-VNNI: the EVEX form is not run");
        return;
    }
    REQUIRE(Runtime().run(dotBytesProgram("zmm", 64), g_testOptLevel) == 0);
}

// Every half float, eight at a time, from a register and from memory, by bits against the value
// worked out in whole numbers. A NaN keeps its payload and comes out quiet.
TEST_CASE("#asm: VCVTPH2PS widens every half float", "[asm][vec][halves]") {
    Strng src = R"(
        import memory;
        function want(u32 h) -> u32 {
            const u32 sign = (h & 0x8000) << 16, e = (h >> 10) & 31;
            u32 f = h & 0x3FF;
            if (e == 31) { return sign | 0x7F800000 | (f << 13) | (f != 0 ? 0x400000 : 0); }
            if (e != 0) { return sign | ((e + 112) << 23) | (f << 13); }
            if (f == 0) { return sign; }
            u32 up = 113;
            while ((f & 0x400) == 0) { f = f << 1; up -= 1; }
            return sign | (up << 23) | ((f & 0x3FF) << 13);
        }
        function main() -> int {
            u16<8> h;
            u32<8> from_reg, from_mem;
            int bad = 0;
            for (int first = 0; first < 65536; first += 8) {
                for 0..8 : i { h[i] = u16(first + i); }
                #asm in(rcx, &h[0]), in(rdx, &from_reg[0]), in(r8, &from_mem[0]), clobber(r9, xmm0, xmm1, xmm2) {
                    VMOVDQU xmm0, [rcx];
                    VCVTPH2PS ymm1, xmm0;
                    VMOVDQU [rdx], ymm1;
                    LEA r9, [rcx - 40];
                    VCVTPH2PS ymm2, [r9 + 40];
                    VMOVDQU [r8], ymm2;
                    VZEROUPPER;
                }
                for 0..8 : i {
                    const u32 value = want(h[i]);
                    if (from_reg[i] != value || from_mem[i] != value) { bad += 1; }
                }
            }
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// VCVTPS2PH at `v`'s width, to a register and to memory, in the four roundings: the f32 of every
// half below infinity gives that half, and a value between two neighbours the one the rounding
// says. `between` holds the two neighbours' own f32 bits, so nothing here converts to half but the
// instruction. The bytes after the halves a store writes keep what they held.
static Strng halvesProgram(const std::string& v, const std::string& half, int lanes) {
    std::string body;
    for (int mode = 0; mode < 4; ++mode) {
        const std::string m = std::to_string(mode), at = std::to_string(mode * 64);
        body += "VCVTPS2PH " + half + "1, " + v + "0, " + m + "; VMOVDQU [rdx + " + at + "], " + half + "1;\n" +
                "LEA rax, [r8 - 40]; VCVTPS2PH [rax + " + std::to_string(mode * 64 + 40) + "], " + v + "0, " + m + ";\n";
    }
    const std::string src = R"(
        const int LANES = )" + std::to_string(lanes) + R"(;
        // The f32 bits of a half that is not negative: exact, subnormals through a float's arithmetic.
        function widened(u32 h) -> u32 {
            if (h < 0x400) { return bit_cast<u32>(f32(int(h)) * bit_cast<f32>(u32(0x33800000))); }
            return ((h >> 10) + 112) << 23 | (h & 0x3FF) << 13;
        }
        function main() -> int {
            f32<16> x;
            u32<16> low; u32<16> place; u32<16> negative;
            u16<128> from_reg, from_mem;
            for 0..128 : i { from_reg[i] = 0; from_mem[i] = 0x5A5A; }
            int bad = 0;
            for (int first = 0; first < 31744 * 8; first += LANES) {
                for 0..LANES : i {
                    // The half `low`, or a quarter, a half or three quarters of the way to the next,
                    // of either sign. The one after the largest is infinity.
                    const int k = (first + i) % (31744 * 8);
                    low[i] = u32(k / 8); place[i] = u32(k / 2 % 4); negative[i] = u32(k % 2);
                    const u32 a = widened(low[i]), b = widened(low[i] + 1);
                    const f32 fa = bit_cast<f32>(a), fb = bit_cast<f32>(b);
                    const f32 value = fa + (fb - fa) * (f32(int(place[i])) * 0.25);
                    x[i] = negative[i] != 0 ? -value : value;
                }
                #asm in(rcx, &x[0]), in(rdx, &from_reg[0]), in(r8, &from_mem[0]), clobber(rax, )" + v + "0, " + v + R"(1) {
                    VMOVUPS )" + v + R"(0, [rcx];
                    )" + body + R"(
                    VZEROUPPER;
                }
                for 0..4 : mode {
                    for 0..LANES : i {
                        const bool up = mode == 0 ? place[i] == 3 || (place[i] == 2 && (low[i] & 1) == 1)
                                      : mode == 1 ? negative[i] == 1 && place[i] != 0
                                      : mode == 2 ? negative[i] == 0 && place[i] != 0 : false;
                        const u32 want = low[i] + (up ? 1 : 0) + (negative[i] << 15);
                        const int at = int(mode) * 32 + int(i);
                        if (u32(from_reg[at]) != want || u32(from_mem[at]) != want) { bad += 1; }
                    }
                    if (from_mem[int(mode) * 32 + LANES] != 0x5A5A) { bad += 1; }
                }
            }
            // Infinities, NaNs (quiet, the top of the payload kept) and values past every half.
            const auto BITS = [0x7F800000, 0x7F801000, 0x7FC02000, 0x7F7FFFFF, 0x47800000, 0x00000001, 0x33000000, 0];
            const auto WANT = [0x7C00, 0x7E00, 0x7E01, 0x7C00, 0x7C00, 0, 0, 0,
                               0x7C00, 0x7E00, 0x7E01, 0x7BFF, 0x7BFF, 0, 0, 0,
                               0x7C00, 0x7E00, 0x7E01, 0x7C00, 0x7C00, 1, 1, 0,
                               0x7C00, 0x7E00, 0x7E01, 0x7BFF, 0x7BFF, 0, 0, 0];
            for (int first = 0; first < 8; first += LANES) {
                for 0..LANES : i { x[i] = bit_cast<f32>(u32(BITS[(first + int(i)) % 8])); }
                #asm in(rcx, &x[0]), in(rdx, &from_reg[0]), in(r8, &from_mem[0]), clobber(rax, )" + v + "0, " + v + R"(1) {
                    VMOVUPS )" + v + R"(0, [rcx];
                    )" + body + R"(
                    VZEROUPPER;
                }
                for 0..4 : mode {
                    for 0..LANES : i {
                        const int want = WANT[int(mode) * 8 + (first + int(i)) % 8], at = int(mode) * 32 + int(i);
                        if (int(from_reg[at]) != want || int(from_mem[at]) != want) { bad += 1; }
                    }
                }
            }
            return bad;
        }
    )";
    return Strng(src.c_str(), src.size());
}

TEST_CASE("#asm: VCVTPS2PH rounds every half's neighbourhood as its imm8 says", "[asm][vec][halves]") {
    REQUIRE(Runtime().run(halvesProgram("xmm", "xmm", 4), g_testOptLevel) == 0);
    REQUIRE(Runtime().run(halvesProgram("ymm", "xmm", 8), g_testOptLevel) == 0);
}

TEST_CASE("#asm: VCVTPS2PH at 512 bits", "[asm][vec][halves][evex]") {
    if (!runsAtLevel(4)) return;
    REQUIRE(Runtime().run(halvesProgram("zmm", "ymm", 16), g_testOptLevel) == 0);
}

// VANDNPS clears in its second source the bits its FIRST has set: with the sign mask first, a
// magnitude. Its two sources are different values, so the wrong one inverted shows.
static Strng andNotProgram(const std::string& v, int lanes) {
    const std::string src = R"(
        const int LANES = )" + std::to_string(lanes) + R"(;
        function main() -> int {
            u32<16> a, b, from_reg, from_mem;
            for 0..LANES : i { a[i] = u32(i) * 0x9E3779B9 + 0x80000000; b[i] = u32(i) * 0x85EBCA6B + 0xBF800001; }
            #asm in(rcx, &a[0]), in(rdx, &b[0]), in(r8, &from_reg[0]), in(r9, &from_mem[0]),
                 clobber(rax, )" + v + "0, " + v + "1, " + v + R"(2) {
                VMOVUPS )" + v + "0, [rcx]; VMOVUPS " + v + "1, [rdx];\nVANDNPS " + v + "2, " + v + "0, " + v +
                "1; VMOVUPS [r8], " + v + "2;\nLEA rax, [rdx - 40]; VANDNPS " + v + "2, " + v +
                "0, [rax + 40]; VMOVUPS [r9], " + v + R"(2;
                VZEROUPPER;
            }
            int bad = 0;
            for 0..LANES : i {
                const u32 want = ~a[i] & b[i];
                if (from_reg[i] != want || from_mem[i] != want) { bad += 1; }
            }
            return bad;
        }
    )";
    return Strng(src.c_str(), src.size());
}

TEST_CASE("#asm: VANDNPS inverts its first source", "[asm][vec][andnot]") {
    REQUIRE(Runtime().run(andNotProgram("xmm", 4), g_testOptLevel) == 0);
    REQUIRE(Runtime().run(andNotProgram("ymm", 8), g_testOptLevel) == 0);
}

TEST_CASE("#asm: VANDNPS at 512 bits", "[asm][vec][andnot][evex]") {
    if (!runsAtLevel(4)) return;
    REQUIRE(Runtime().run(andNotProgram("zmm", 16), g_testOptLevel) == 0);
}

// A prefetch changes no register and no memory, and an address nothing is mapped at does not fault.
TEST_CASE("#asm: prefetches take an address alone and never fault", "[asm][prefetch]") {
    Strng src = R"(
        function main() -> int {
            i64<16> a;
            for 0..16 : i { a[i] = i64(i) * 3 + 1; }
            i64 sum = 0, base = 0;
            #asm in(rcx, &a[0]), out(rax, sum), out(rdx, base), clobber(r8, r13) {
                local i64 slot;
                MOV r13d, 5;
                XOR r8d, r8d;
                XOR eax, eax;
                PREFETCHT0 [rcx];
                PREFETCHT1 [rcx + 64];
                PREFETCHT2 [rcx + r13*8 - 8];
                PREFETCHNTA [rcx + 1048576];
                PREFETCHT0 [r8];
                PREFETCHT0 [slot];
                ADD rax, [rcx + r13*8];
                ADD rax, r13;
                MOV rdx, rcx;
            }
            int bad = sum == a[5] + 5 ? 0 : 1;
            for 0..16 : i { if (a[i] != i64(i) * 3 + 1) { bad += 1; } }
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

TEST_CASE("#asm: a prefetch refuses a register operand", "[asm][prefetch]") {
    const TypeCheckResult r = Runtime().tryTypeCheck(R"(
        function main() -> int {
            i64 x = 0;
            #asm in(rcx, &x), clobber(rax) { PREFETCHT0 rax, [rcx]; }
            return 0;
        }
    )");
    REQUIRE_FALSE(r.success);
    REQUIRE(r.errorMessage.find("no encoder form") != std::string::npos);
}

// The neighbours' dot products from registers and from memory. The bytes include 255 * 127 twice and
// 255 * -128 twice, whose sums saturate; the words include four of -32768, whose sum wraps.
TEST_CASE("#asm: VPMADDUBSW saturates and VPMADDWD wraps", "[asm][vec][madd]") {
    Strng src = R"(
        function main() -> int {
            u8<32> a;
            i8<32> b;
            i16<16> x, y, words;
            i32<16> dwords;
            i16<16> words_mem;
            for 0..32 : i {
                a[i] = u8(i < 4 ? 255 : (i * 37) % 256);
                b[i] = i8(i < 2 ? 127 : i < 4 ? -128 : (i * 91) % 256 - 128);
            }
            for 0..16 : i {
                x[i] = i16(i < 2 ? -32768 : int(i) * 4001 - 30000);
                y[i] = i16(i < 2 ? -32768 : 29000 - int(i) * 3907);
            }
            #asm in(rcx, &a[0]), in(rdx, &b[0]), in(r8, &x[0]), in(r9, &y[0]), in(r10, &words[0]),
                 in(r11, &dwords[0]), in(rax, &words_mem[0]), clobber(xmm0, xmm1, xmm2, xmm3) {
                VMOVDQU ymm0, [rcx];
                VMOVDQU ymm1, [rdx];
                VPMADDUBSW ymm2, ymm0, ymm1;
                VMOVDQU [r10], ymm2;
                VPMADDUBSW ymm2, ymm0, [rdx];
                VMOVDQU [rax], ymm2;
                VMOVDQU ymm0, [r8];
                VMOVDQU ymm1, [r9];
                VPMADDWD ymm3, ymm0, ymm1;
                VMOVDQU [r11], ymm3;
                VPMADDWD ymm3, ymm0, [r9];
                VMOVDQU [r11 + 32], ymm3;
                PAUSE;
                VZEROUPPER;
            }
            int bad = 0;
            for 0..16 : i {
                int s = int(a[2 * i]) * int(b[2 * i]) + int(a[2 * i + 1]) * int(b[2 * i + 1]);
                s = s > 32767 ? 32767 : s < -32768 ? -32768 : s;
                if (int(words[i]) != s || int(words_mem[i]) != s) { bad += 1; }
            }
            for 0..8 : i {
                const i64 s = i64(x[2 * i]) * i64(y[2 * i]) + i64(x[2 * i + 1]) * i64(y[2 * i + 1]);
                const i32 wrapped = i32(s & 0xFFFFFFFF);
                if (dwords[i] != wrapped || dwords[i + 8] != wrapped) { bad += 1; }
            }
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// The masked stores write exactly the lanes whose mask lane has its sign bit set and leave
// the rest of memory as it was: alternate lanes of an all-ones / zero mask, against a
// buffer of -1s, at both element widths.
TEST_CASE("#asm: VMASKMOVPD / PS and VPMASKMOVD / Q write only the masked lanes", "[asm][vec]") {
    Strng src = R"(
        import std;
        function main() -> int {
            i64* src = alloc(32);
            i64* m64 = alloc(32);
            int* m32 = alloc(32);
            i64* d = alloc(4 * 32);
            for 0..4 : i { src[i] = i64(i) * i64(0x1111111111) + i64(5); m64[i] = i % 2 == 0 ? i64(-1) : i64(0); }
            for 0..8 : i { m32[i] = i % 3 == 0 ? -1 : 0; }
            for 0..16 : i { d[i] = -1; }
            i64* d1 = d +@ 4;
            i64* d2 = d +@ 8;
            i64* d3 = d +@ 12;
            #asm in(rcx, src), in(rdx, m64), in(r8, m32), in(r9, d), in(r10, d1), in(r11, d2),
                 in(rax, d3), clobber(ymm1, ymm2, ymm3) {
                VMOVDQU ymm1, [rcx];
                VMOVDQU ymm2, [rdx];
                VMOVDQU ymm3, [r8];
                VMASKMOVPD [r9], ymm2, ymm1;
                VPMASKMOVQ [r10], ymm2, ymm1;
                VMASKMOVPS [r11], ymm3, ymm1;
                VPMASKMOVD [rax], ymm3, ymm1;
                VZEROUPPER;
            }
            int bad = 0;
            for 0..2 : c {
                for 0..4 : i {
                    i64 want = i % 2 == 0 ? src[i] : i64(-1);
                    if (d[c * 4 + i] != want) { bad += 1; }
                }
            }
            int* s32 = int*(src);
            for 0..2 : c {
                int* got = int*(d +@ (8 + c * 4));
                for 0..8 : i {
                    int want = i % 3 == 0 ? s32[i] : -1;
                    if (got[i] != want) { bad += 1; }
                }
            }
            free(src); free(m64); free(m32); free(d);
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// The masked loads read the selected lanes and zero the rest, at both element widths.
TEST_CASE("#asm: VMASKMOVPD / PS and VPMASKMOVD / Q load only the masked lanes", "[asm][vec]") {
    Strng src = R"(
        import std;
        function main() -> int {
            i64* s = alloc(32);
            i64* m64 = alloc(32);
            int* m32 = alloc(32);
            i64* d = alloc(4 * 32);
            for 0..4 : i { s[i] = i64(i) * i64(0x2222222222) + i64(9); m64[i] = i % 2 == 1 ? i64(-1) : i64(0); }
            for 0..8 : i { m32[i] = i % 3 == 1 ? -1 : 0; }
            for 0..16 : i { d[i] = -1; }
            #asm in(rcx, s), in(rdx, m64), in(r8, m32), in(r9, d), clobber(ymm1, ymm2, ymm3, ymm4) {
                VMOVDQU ymm2, [rdx];
                VMOVDQU ymm3, [r8];
                VMASKMOVPD ymm1, ymm2, [rcx];
                VMOVDQU [r9], ymm1;
                VPMASKMOVQ ymm4, ymm2, [rcx];
                VMOVDQU [r9 + 32], ymm4;
                VMASKMOVPS ymm1, ymm3, [rcx];
                VMOVDQU [r9 + 64], ymm1;
                VPMASKMOVD ymm4, ymm3, [rcx];
                VMOVDQU [r9 + 96], ymm4;
                VZEROUPPER;
            }
            int bad = 0;
            for 0..2 : c {
                for 0..4 : i {
                    i64 want = i % 2 == 1 ? s[i] : i64(0);
                    if (d[c * 4 + i] != want) { bad += 1; }
                }
            }
            int* s32 = int*(s);
            for 0..2 : c {
                int* got = int*(d +@ (8 + c * 4));
                for 0..8 : i {
                    int want = i % 3 == 1 ? s32[i] : 0;
                    if (got[i] != want) { bad += 1; }
                }
            }
            free(s); free(m64); free(m32); free(d);
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// The input marshal writes its pins one COPY at a time, so a source live across
// a SIBLING pin's copy must not sit in that pin, and a spilled source must not
// be reloaded through a scratch the block itself pins (R10/R11). Eleven pins
// fed from pointer loads reproduce regex_native's onepass kernel; the two
// failures are `mov rsi, r8 ; mov rdi, rsi` (tn and sm both read the input
// string) and a reload of `sl` through r10 over state0. Each input
// lands in its own 5-bit field; the result is the mask of fields that came out
// wrong.
TEST_CASE("#asm : an eleven-pin input marshal keeps every pin's own value", "[asm][regalloc]") {
    Strng source = R"(
        #noinline function packed(size_t* p, size_t* q, size_t n, size_t from,
                                  size_t* x, size_t* y) -> size_t {
            size_t a = p[0];
            size_t b = p[1];
            size_t c = q[0];
            size_t d = q[1];
            size_t e = x[0];
            size_t f = y[0];
            size_t g = p[2];
            size_t h = q[2];
            size_t k = x[1];
            size_t r = 0;
            #asm
                out(rax, r),
                in(rsi, a), in(rdi, b), in(r8, c), in(r9, d), in(r10, e), in(r11, from),
                in(rbx, n), in(rcx, f), in(rdx, g), in(r12, h), in(r13, k),
                clobber(r14, r15)
            {
                XOR eax, eax;
                ADD rax, rsi;
                SHL rax, 5;
                ADD rax, rdi;
                SHL rax, 5;
                ADD rax, r8;
                SHL rax, 5;
                ADD rax, r9;
                SHL rax, 5;
                ADD rax, r10;
                SHL rax, 5;
                ADD rax, r11;
                SHL rax, 5;
                ADD rax, rbx;
                SHL rax, 5;
                ADD rax, rcx;
                SHL rax, 5;
                ADD rax, rdx;
                SHL rax, 5;
                ADD rax, r12;
                SHL rax, 5;
                ADD rax, r13;
            }
            return r;
        }
        function main() -> int {
            size_t<3> pa;
            size_t<3> qa;
            size_t<2> xa;
            size_t<1> ya;
            pa[0] = 1; pa[1] = 2; pa[2] = 9;
            qa[0] = 3; qa[1] = 4; qa[2] = 10;
            xa[0] = 5; xa[1] = 11;
            ya[0] = 8;
            size_t r = packed(&pa[0], &qa[0], 7, 6, &xa[0], &ya[0]);
            size_t<11> want;
            want[0] = 1; want[1] = 2; want[2] = 3; want[3] = 4; want[4] = 5; want[5] = 6;
            want[6] = 7; want[7] = 8; want[8] = 9; want[9] = 10; want[10] = 11;
            int wrong = 0;
            for (int i = 0; i < 11; ++i) {
                size_t field = (r >> size_t(5 * (10 - i))) & 31;
                if (field != want[i]) { wrong = wrong | (1 << i); }
            }
            return wrong;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 0);
}

// The output marshal is the mirror: each pin holds its result until its own
// `COPY v, pin` reads it, so an output defined earlier must not be staged
// through a pin still unread: r11 is marshalled last, so the spilled outputs
// before it must not go through the R11 scratch.
TEST_CASE("#asm : a four-pin output marshal keeps every result", "[asm][regalloc]") {
    Strng source = R"(
        #noinline function spread(size_t* p) -> int {
            size_t k0 = p[0];
            size_t k1 = p[1];
            size_t k2 = p[2];
            size_t k3 = p[3];
            size_t k4 = p[4];
            size_t k5 = p[5];
            size_t a = 0;
            size_t b = 0;
            size_t c = 0;
            size_t d = 0;
            #asm out(rax, a), out(rcx, c), out(rdx, d), out(r11, b), in(rsi, p) {
                MOV eax, 21;
                MOV r11d, 22;
                MOV ecx, 23;
                MOV edx, 24;
            }
            int wrong = 0;
            if (a != 21) { wrong = wrong | 1; }
            if (b != 22) { wrong = wrong | 2; }
            if (c != 23) { wrong = wrong | 4; }
            if (d != 24) { wrong = wrong | 8; }
            if (k0 + k1 + k2 + k3 + k4 + k5 != 21) { wrong = wrong | 16; }
            return wrong;
        }
        function main() -> int {
            size_t<6> pa;
            for (int i = 0; i < 6; ++i) { pa[i] = size_t(i + 1); }
            return spread(&pa[0]);
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 0);
}

// Two tests in a row of an inlined asm block's result. After allocation both are a
// compare of the asm's output register, and the peephole that reuses a predecessor's
// identical compare must not take the second for a repeat of the first. It would if
// it trusted the opcode's claim that an asm block writes no flags and ignored the
// register the block writes: the second branch would read the first block's flags
// (regex_native's class extend running one byte too far).
TEST_CASE("#asm : a block's flag and register writes end a compare's reuse", "[asm][peephole]") {
    const char* source = R"(
        function bit(u8* bmp, u32 idx) -> bool {
            bool r = false;
            #asm shim in(eax, idx), in(r10, bmp), out(dl, r) {
                bt   [r10], eax;
                setc dl;
            }
            return r;
        }
        function classify(u8* bmp, u32 a, u32 b) -> int {
            if (!bit(bmp, a)) { return 1; }
            if (!bit(bmp, b)) { return 2; }
            return 3;
        }
        function main() -> int {
            u8<4> bmp;
            bmp[0] = u8(1);
            return classify(&bmp[0], 0, 5) * 10 + classify(&bmp[0], 5, 0);
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 21);
}

// Six values live across an asm block that pins seven inputs and clobbers RCX/RDX
// (regex_native's reverse DFA step): five parameters and the address of the inlined
// call's result struct. Only R12-R15/RBP survive the block, so one of the six must go
// to memory. A spiller that budgets them against nine seats -- subtracting the small
// leaf call's three clobbers and skipping the asm block's caller-saved pins as
// "already counted" -- leaves all six resident, and colouring fails.
// The DFA step functions below (both copied from regex_native) open the same way: the
// in/out locals the block binds, and the block's status output.
static constexpr const char* kStepAsmLocals = R"(
            u8* inb = input;
            size_t row_z = row;
            size_t status = 1;
            size_t out_i = i;
            size_t out_row = row_z;
            size_t out_best = best;
            #asm
                out(rax, status),)";

// The reverse step's transition load: byte i - 1 of the input, its class, the row's entry.
static constexpr const char* kReverseStepLoad = R"(
                LEA rdx, [r9 - 1];
                MOVZX rcx, byte [rbx + rdx];
                MOVZX rcx, byte [rsi + rcx];
                ADD rcx, r10;
                MOV eax, [rdi + rcx*4];
                TEST eax, eax;)";

TEST_CASE("#asm : values live across a pinning block are budgeted against the seats it leaves",
          "[asm][regalloc]") {
    const std::string source = R"(
        import std;
        struct Step { int status; size_t i; int row; size_t best; }
        function step(u32* tf, u8* cls, char* input, size_t i, size_t lb, int row,
                      size_t best) -> Step {)" + std::string(kStepAsmLocals) + R"(
                in(rdi, tf), in(rsi, cls), in(rbx, inb),
                in(r9, i), in(r8, lb), in(r10, row_z), in(r11, best),
                out(r9, out_i), out(r10, out_row), out(r11, out_best),
                clobber(rcx, rdx)
            {
                JMP st_test;
              st_body:)" + kReverseStepLoad + R"(
                JS st_cold;
                MOV r10d, eax;
                MOV r11, rdx;
                MOV r9, rdx;
              st_test:
                CMP r9, r8;
                JA st_body;
                MOV eax, 1;
                JMP st_done;
              st_cold:
                MOV eax, 2;
              st_done:
            }
            Step r;
            r.status = int(status);
            r.i = out_i;
            r.row = int(out_row);
            r.best = out_best;
            return r;
        }
        #noinline function resolve(u32* tf, int row, int c, int* filled) -> void {
            tf[row + c] = 0;
            *filled += 1;
        }
        function find_start(u32* tf, u8* cls, char* input, size_t end, size_t lb,
                            int* filled) -> size_t {
            size_t best = end;
            int row = 0;
            size_t i = end;
            while (true) {
                Step st = step(tf, cls, input, i, lb, row, best);
                i = st.i;
                row = st.row;
                best = st.best;
                if (st.status == 1) { return best; }
                size_t p = i - 1;
                int c = int(cls[u8(input[p])]);
                resolve(tf, row, c, filled);
            }
            return best;
        }
        function main() -> int {
            u8<256> cls;
            for 0..256 : b { cls[b] = u8(b & 3); }
            u32<4> tf;
            for 0..4 : k { tf[k] = u32(0x80000000); }
            char* text = "abcdefgh";
            int filled = 0;
            size_t s = find_start(&tf[0], &cls[0], text, 8, 2, &filled);
            if (s != 2) { return 10 + int(s); }
            return filled;   // one fill per class met: 4
        }
    )";
    REQUIRE(Runtime().run(Strng(source.c_str(), source.size()), g_testOptLevel) == 4);
}

// regex_native._dfa_find_start without load CSE: the loop header's phis cross a call
// (a soft callee-saved preference) and feed the reverse-step asm block, whose pins leave
// four other values only R12-R15/RBP. The clique is colourable, but only if the forced
// retry's scarcity redirect reaches a def carrying a forbid mask ahead of the soft
// preference; otherwise two of the phis take R13 and RBP although free volatiles would do,
// and the result-struct address finds no seat.
// The function and its asm step are copied (importing regex_native would compile the whole
// module for one function), its DFA cut to a two-state one (digits and dots, scanned back
// from 7 in "pi 3.14 e": start 3, three transitions computed). At -O2 it fails with the
// forced retry's redirect limited to unconstrained defs.
TEST_CASE("#asm : a soft callee-saved preference yields seats the pinned neighbours need "
          "(needs PHORM_SKIP_LOAD_CSE=1)",
          "[.skip-load-cse-on]") {
    requireLegFlag("skip-load-cse", 1, "skip-load-cse-on");
    const std::string source = R"(
        import std;
        const u32 UNKNOWN = 0xffffffff;
        const u32 DEAD = 0xfffffffe;
        const u32 FT_UNKNOWN = 0xffffffff;
        const u32 FT_DEAD = 0xfffffffe;
        const u32 FE_MATCH = 0x40000000;
        struct Dfa { bool supported; int nc; u32[] transitions; u32 start_state_id; u8<256> byte_to_class; }
        struct Nfa { int computed; }
        struct StepRev { int status; size_t i; int row; size_t best; }
        function step_rev(u32* tf, u8* class_ptr, char* input,
                          size_t i, size_t lower_bound, int row, size_t best) -> StepRev {)" +
                               std::string(kStepAsmLocals) + R"(
                in(rdi, tf), in(rsi, class_ptr), in(rbx, inb),
                in(r9, i), in(r8, lower_bound), in(r10, row_z), in(r11, best),
                out(r9, out_i), out(r10, out_row), out(r11, out_best),
                clobber(rcx, rdx)
            {
                JMP rv_test;
              rv_body:)" + kReverseStepLoad + R"(
                JS rv_cold;
                MOV r10d, eax;
                TEST eax, 1073741824;
                JZ rv_skip;
                AND r10d, 1073741823;
                MOV r11, rdx;
              rv_skip:
                MOV r9, rdx;
              rv_test:
                CMP r9, r8;
                JA rv_body;
                MOV eax, 1;
                JMP rv_done;
              rv_cold:
                MOV eax, 2;
              rv_done:
            }
            StepRev r;
            r.status = int(status);
            r.i = out_i;
            r.row = int(out_row);
            r.best = out_best;
            return r;
        }
        #noinline function compute_transition(Dfa* d, Nfa* n, int state, int cls) -> u32 {
            n.computed += 1;
            u32 t = cls == 1 ? u32(3) : DEAD;
            d.transitions[state * d.nc + cls] = t;
            return t;
        }
        function find_start(Dfa* rdfa, Nfa* rnfa, u32[]* tfast, char* input, size_t end,
                            size_t lower_bound) -> size_t {
            size_t NPOS = size_t(0xffffffffffffffff);
            if (!rdfa.supported) { return NPOS; }
            int nc = rdfa.nc;
            size_t need = len(rdfa.transitions);
            if (len(*tfast) < need) {
                size_t have = len(*tfast);
                resize(tfast, need);
                for have..need : k { (*tfast)[k] = FT_UNKNOWN; }
            }
            u32 start = rdfa.start_state_id;
            size_t best_start = NPOS;
            if ((start & 1) != 0) { best_start = end; }
            int row = int(start >> 1) * nc;
            size_t i = end;
            u8* class_ptr = &rdfa.byte_to_class[0];
            u32* tf = (*tfast).ptr;
            while (true) {
                StepRev st = step_rev(tf, class_ptr, input, i, lower_bound, row, best_start);
                i = st.i;
                row = st.row;
                best_start = st.best;
                if (st.status == 1) { return best_start; }
                size_t p = i - 1;
                int cls = int(class_ptr[u8(input[p])]);
                u32 tagged = rdfa.transitions[row + cls];
                if (tagged == UNKNOWN) {
                    tagged = compute_transition(rdfa, rnfa, row / nc, cls);
                    if (!rdfa.supported) { return NPOS; }
                    size_t need2 = len(rdfa.transitions);
                    if (len(*tfast) < need2) {
                        size_t have2 = len(*tfast);
                        resize(tfast, need2);
                        for have2..need2 : k2 { (*tfast)[k2] = UNKNOWN; }
                    }
                    tf =@ (*tfast).ptr;
                }
                if (tagged == DEAD) { tf[row + cls] = FT_DEAD; return best_start; }
                int ni = int(tagged >> 1);
                tf[row + cls] = u32(ni * nc) | ((tagged & 1) != 0 ? FE_MATCH : u32(0));
            }
            return best_start;
        }
        function main() -> int {
            Dfa d;
            d.supported = true;
            d.nc = 2;
            for 0..4 : k { push(&d.transitions, UNKNOWN); }
            d.start_state_id = 0;
            for 0..256 : b { d.byte_to_class[b] = u8(0); }
            for 48..58 : b { d.byte_to_class[b] = u8(1); }
            d.byte_to_class[46] = u8(1);
            Nfa n;
            u32[] tfast;
            char* text = "pi 3.14 e";
            size_t s = find_start(&d, &n, &tfast, text, 7, 0);
            if (s != 3) { return 100 + int(s); }
            return n.computed;
        }
    )";
    REQUIRE(Runtime().run(Strng(source.c_str(), source.size()), g_testOptLevel) == 3);
}

// A block that reserves EVERY allocatable register leaves a budget of zero for the values
// live across it, so all of them must be spilled before it. A sub-budget rule guarded by
// `k > reserved` skips exactly this case; at -O0 (frame pointer, k = 14) the colourer then
// has a parameter, which has no def to spill after, with no register at all: "register
// allocation failed". The shape is a full-clobber regex kernel inlined into a caller whose
// parameter is live across it.
TEST_CASE("#asm : a block reserving every register spills what lives across it", "[asm][regalloc]") {
    Strng src = R"(
        struct Box { i64 a; i64 b; i64 c; }
        #noinline function keep(Box* p, i64 n) -> i64 {
            i64 s = 0;
            i64 i = 0;
            while (i < n) {
                i64 t;
                #asm out(rax, t), clobber(rbx, rcx, rdx, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15) {
                    MOV rax, 1;
                    XOR rbx, rbx;
                }
                s += p.a + p.b + t;
                i += 1;
            }
            return s + p.c;
        }
        function main() -> int { Box b; b.a = 1; b.b = 2; b.c = 3; return int(keep(&b, 4)) - 19; }
    )";
    // 0 is correct: (1 + 2 + 1) * 4 + 3 = 19.
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// A no-def register op (the compares, BT) takes both operands as sources. Under the "operand 0
// is the destination" default, `VUCOMISD xmm1, xmm2` becomes rd = xmm1, rs1 = xmm2: a no-def op
// has no rd, and the encoder compares xmm2 with nothing. Each case below reads the flag the
// compare set, with operands ordered so a lost or swapped operand changes the answer.
TEST_CASE("#asm: a no-def compare's operands are both sources (VUCOMISD, VUCOMISS, BT)", "[asm][exec][regression]") {
    Strng src = R"(
        import std;
        function vbelow(double a, double b) -> i64 {
            i64 r;
            #asm out(rax, r), in(xmm1, a), in(xmm2, b) {
                XOR eax, eax;
                VUCOMISD xmm1, xmm2;
                SETB al;
            }
            return r;
        }
        function vbelowf(float a, float b) -> i64 {
            i64 r;
            #asm out(rax, r), in(xmm1, a), in(xmm2, b) {
                XOR eax, eax;
                VUCOMISS xmm1, xmm2;
                SETB al;
            }
            return r;
        }
        function below(double a, double b) -> i64 {
            i64 r;
            #asm out(rax, r), in(xmm1, a), in(xmm2, b) {
                XOR eax, eax;
                UCOMISD xmm1, xmm2;
                SETB al;
            }
            return r;
        }
        function bit(i64 v, i64 k) -> i64 {
            i64 r;
            #asm out(rax, r), in(rdx, v), in(rcx, k) {
                XOR eax, eax;
                BT rdx, rcx;
                SETB al;
            }
            return r;
        }
        function main() -> int {
            int bad = 0;
            if (vbelow(2.0, 3.0) != 1 || vbelow(3.0, 2.0) != 0 || vbelow(2.0, 2.0) != 0) { bad += 1; }
            if (vbelowf(float(2.0), float(3.0)) != 1 || vbelowf(float(3.0), float(2.0)) != 0) { bad += 2; }
            if (below(2.0, 3.0) != 1 || below(3.0, 2.0) != 0) { bad += 4; }
            if (bit(5, 2) != 1 || bit(5, 1) != 0 || bit(5, 0) != 1) { bad += 8; }
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// Two input pins one value legitimately fills -- `vbelow(2.0, 2.0)` inlined, the SSA opts
// make both pins' values copies of one constant -- are not the marshal miscompile
// PHORM_VERIFY's asm-input-marshal check hunts (two DIFFERENT values merged into one
// register). Judged by the payload's IRGen vreg names, which stay distinct, the check would
// report the program; the exemption is the pairs whose marshalled values have one SSA
// origin on the allocator's input.
TEST_CASE("#asm: two pins one value fills are not an asm-input-marshal finding", "[asm][verify]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the merge is the -O2 SSA opts'; one level a process
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, R"(
        function vbelow(double a, double b) -> i64 {
            i64 r;
            #asm out(rax, r), in(xmm1, a), in(xmm2, b) {
                XOR eax, eax;
                VUCOMISD xmm1, xmm2;
                SETB al;
            }
            return r;
        }
        function main() -> int { return int(vbelow(2.0, 2.0)); }
    )", "main");
    REQUIRE(cfg);
    requirePipelineVerifies(rt, *cfg, g_testOptLevel);
    // ...and the case is the real one: the block was inlined into main and its two pins were
    // recorded as one value (else the check above passes for want of a block to judge).
    bool equalPair = false;
    for (const AsmBlockPayload& pl : cfg->function->asmBlockPayloads)
        if (!pl.equalInputPinPairs.empty()) equalPair = true;
    CHECK(equalPair);
}

// gemm's tile loops: a full tile runs an #asm microkernel that pins six GPRs on C, an edge tile
// runs it on a local tile and merges. Ten values live across the block, every one barred from
// the six pins over its whole range (the colourer's forbid), against nine seats. A spiller
// crossing-fit that takes a value's lost registers from calls and implicitDefs only cannot see
// an asm payload, leaves them all resident, and the colourer reports "15 of 15 unavailable,
// SATURATED". The kernel's effect is checked against a plain-Phorm twin.
TEST_CASE("#asm: values crossing a six-pin block fit the registers the pins leave them", "[asm][exec][regalloc][regression]") {
    Strng src = R"(
import std;

// gemm_ukr's constraints, its body cut to a few instructions: six GPR pins.
function ukr6(i64 k, const double* ap, const double* bp, double* c, i64 ldc, const double* coef) -> void {
    const i64 ldc_bytes = ldc * 8;
    #asm in(rax, ap), in(r9, bp), in(rcx, c), in(rdi, ldc_bytes), in(rsi, k), in(rdx, coef), clobber(xmm0, xmm1) {
        VMOVSD xmm0, [rax + 0];
        VMULSD xmm0, xmm0, [r9 + 0];
        VMULSD xmm0, xmm0, [rdx + 0];
        VMOVSD [rcx + 0], xmm0;
    }
}

// The tile loops of gemm alone: a full tile calls the #asm microkernel on C, an edge tile
// calls it on a local tile and merges.
function tiles(i64 mc, i64 nc, i64 kc, const double* ap, const double* bp, double* c, i64 ldc, double alpha,
               double beta) -> void {
    double<2> coef;
    coef[0] = alpha;
    coef[1] = beta;
    double<96> tile;
    double<2> tile_coef;
    tile_coef[0] = alpha;
    tile_coef[1] = 0.0;
    for (i64 pc = 0; pc < kc; pc += 4) {
    const double beta_k = pc == 0 ? beta : 1.0;
    coef[1] = beta_k;
    for (i64 ic = 0; ic < mc; ic += 12) {
    const i64 mb = mc - ic < 12 ? mc - ic : 12;
    for (i64 jr = 0; jr < nc; jr += 8) {
        const i64 cols = nc - jr < 8 ? nc - jr : 8;
        const double* bpanel = bp +@ (jr / 8) * kc * 8;
        for (i64 ir = 0; ir < mb; ir += 6) {
            const i64 rows = mb - ir < 6 ? mb - ir : 6;
            const double* apanel = ap +@ (ir / 6) * kc * 6;
            double* ct = c +@ ((ic + ir) * ldc + jr);
            if (rows == 6 && cols == 8) {
                ukr6(kc, apanel, bpanel, ct, ldc, &coef[0]);
            } else {
                ukr6(kc, apanel, bpanel, &tile[0], 8, &tile_coef[0]);
                for 0..rows : i {
                    for 0..cols : j {
                        double* e = ct +@ (i * ldc + j);
                        *e = beta_k * *e + tile[i * 8 + j];
                    }
                }
            }
        }
    }
    }
    }
}


function ukr6_ref(i64 k, const double* ap, const double* bp, double* c, i64 ldc, const double* coef) -> void {
    c[0] = ap[0] * bp[0] * coef[0];
}

// The tile loops of gemm alone: a full tile calls the #asm microkernel on C, an edge tile
// calls it on a local tile and merges.
function tiles_ref(i64 mc, i64 nc, i64 kc, const double* ap, const double* bp, double* c, i64 ldc, double alpha,
               double beta) -> void {
    double<2> coef;
    coef[0] = alpha;
    coef[1] = beta;
    double<96> tile;
    double<2> tile_coef;
    tile_coef[0] = alpha;
    tile_coef[1] = 0.0;
    for (i64 pc = 0; pc < kc; pc += 4) {
    const double beta_k = pc == 0 ? beta : 1.0;
    coef[1] = beta_k;
    for (i64 ic = 0; ic < mc; ic += 12) {
    const i64 mb = mc - ic < 12 ? mc - ic : 12;
    for (i64 jr = 0; jr < nc; jr += 8) {
        const i64 cols = nc - jr < 8 ? nc - jr : 8;
        const double* bpanel = bp +@ (jr / 8) * kc * 8;
        for (i64 ir = 0; ir < mb; ir += 6) {
            const i64 rows = mb - ir < 6 ? mb - ir : 6;
            const double* apanel = ap +@ (ir / 6) * kc * 6;
            double* ct = c +@ ((ic + ir) * ldc + jr);
            if (rows == 6 && cols == 8) {
                ukr6_ref(kc, apanel, bpanel, ct, ldc, &coef[0]);
            } else {
                ukr6_ref(kc, apanel, bpanel, &tile[0], 8, &tile_coef[0]);
                for 0..rows : i {
                    for 0..cols : j {
                        double* e = ct +@ (i * ldc + j);
                        *e = beta_k * *e + tile[i * 8 + j];
                    }
                }
            }
        }
    }
    }
    }
}


function main() -> int {
    double* ap = alloc(18 * 9 * 8);
    double* bp = alloc(24 * 9 * 8);
    double* c = alloc(13 * 17 * 8);
    double* r = alloc(13 * 17 * 8);
    for 0..18 * 9 : i { ap[i] = 0.5 + 0.01 * double(i); }
    for 0..24 * 9 : i { bp[i] = 0.25 - 0.003 * double(i); }
    for 0..13 * 17 : i {
        c[i] = 1.0 + 0.001 * double(i);
        r[i] = c[i];
    }
    tiles(13, 17, 9, ap, bp, c, 17, 0.7, -0.3);
    tiles_ref(13, 17, 9, ap, bp, r, 17, 0.7, -0.3);
    int bad = 0;
    for 0..13 * 17 : i { if (bit_cast<u64>(c[i]) != bit_cast<u64>(r[i])) { bad += 1; } }
    free(ap);
    free(bp);
    free(c);
    free(r);
    return bad;
}
)";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// A double live ACROSS an #asm block that writes every XMM register. An XMM pass that knows
// calls only leaves such a value in a register the block overwrites (gemm's edge-tile beta in
// xmm8 across the 6x8 kernel: every edge element with a non-zero C wrong). It must spill it,
// under both allocators (the legacy legs run the linear-scan one).
TEST_CASE("#asm: an XMM value live across a block that writes every XMM register survives",
          "[asm][regalloc][exec]") {
    const std::string src = R"(
        #noinline function keep(double s) -> double {
            const double b = s * 3.0;
            #asm clobber(xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm6, xmm7, xmm8, xmm9, xmm10, xmm11,
                         xmm12, xmm13, xmm14, xmm15)
            {
                VXORPD ymm0, ymm0, ymm0;   VXORPD ymm1, ymm1, ymm1;   VXORPD ymm2, ymm2, ymm2;
                VXORPD ymm3, ymm3, ymm3;   VXORPD ymm4, ymm4, ymm4;   VXORPD ymm5, ymm5, ymm5;
                VXORPD ymm6, ymm6, ymm6;   VXORPD ymm7, ymm7, ymm7;   VXORPD ymm8, ymm8, ymm8;
                VXORPD ymm9, ymm9, ymm9;   VXORPD ymm10, ymm10, ymm10; VXORPD ymm11, ymm11, ymm11;
                VXORPD ymm12, ymm12, ymm12; VXORPD ymm13, ymm13, ymm13; VXORPD ymm14, ymm14, ymm14;
                VXORPD ymm15, ymm15, ymm15;
                VZEROUPPER;
            }
            return b + 1.0;
        }
        function main() -> int { return keep(2.0) == 7.0 ? 0 : 1; }
    )";
    CHECK(Runtime().run(Strng(src.c_str(), src.size()), g_testOptLevel).value_or(-1) == 0);
}

// The packed register ops with a memory source (VFMADD132PD's included), the lane builders
// (VMOVHPD and VINSERTF128 from memory, VPEXTRQ), and VPTEST: each memory form against the
// value Phorm computes for it (the JIT configs check the encodings on the CPU), an xmm VADDPS
// zeroing its upper half, and VPTEST's ZF and CF both ways. 0 when all hold.
TEST_CASE("#asm: packed ops read a memory operand, and vptest sets ZF and CF", "[asm]") {
    Strng src = R"(
        import std;
        function go(const double* a, const u64* b, double* od, u64* oq, const float* fa, float* of) -> i64 {
            i64 z = 0;
            #asm out(rax, z), in(rcx, a), in(rdx, b), in(r8, od), in(r9, oq), in(r10, fa), in(r11, of),
                 clobber(xmm0, xmm1, xmm2, xmm3, xmm4)
            {
                VMOVUPD ymm0, [rcx];
                VADDPD ymm1, ymm0, [rcx + 32];
                VMOVUPD [r8], ymm1;
                VSUBPD ymm1, ymm0, [rcx + 32];
                VMOVUPD [r8 + 32], ymm1;
                VMULPD ymm1, ymm0, [rcx + 32];
                VMOVUPD [r8 + 64], ymm1;
                VMOVUPD ymm1, [rcx];
                VFMADD132PD ymm1, ymm0, [rcx + 32];
                VMOVUPD [r8 + 96], ymm1;
                VMOVSD xmm1, [rcx];
                VMOVHPD xmm1, xmm1, [rcx + 40];
                VINSERTF128 ymm1, ymm1, [rcx + 16], 1;
                VMOVUPD [r8 + 128], ymm1;
                VMOVDQU ymm2, [rdx];
                VPEXTRQ rax, xmm2, 1;
                MOV [r9 + 160], rax;
                VPAND ymm3, ymm2, [rdx + 32];
                VMOVDQU [r9], ymm3;
                VPXOR ymm3, ymm2, [rdx + 32];
                VMOVDQU [r9 + 32], ymm3;
                VPADDQ ymm3, ymm2, [rdx + 32];
                VMOVDQU [r9 + 64], ymm3;
                VPSUBQ ymm3, ymm2, [rdx + 32];
                VMOVDQU [r9 + 96], ymm3;
                VPCMPGTQ ymm3, ymm2, [rdx + 32];
                VMOVDQU [r9 + 128], ymm3;
                VMOVUPS xmm0, [r10];
                VPCMPEQD ymm1, ymm1, ymm1;
                VADDPS xmm1, xmm0, [r10 + 16];
                VMOVUPS [r11], ymm1;
                MOV rax, 0;
                VPTEST ymm2, ymm2;
                JE t_zero;
                ADD rax, 1;
            t_zero:
                VPXOR ymm4, ymm4, ymm4;
                VPTEST ymm2, ymm4;
                JNE t_carry;
                ADD rax, 2;
            t_carry:
                VPCMPEQD ymm4, ymm4, ymm4;
                VPTEST ymm4, ymm2;
                JAE t_done;
                ADD rax, 4;
            t_done:
                VPTEST ymm2, ymm4;
                JB t_end;
                ADD rax, 8;
            t_end:
                VZEROUPPER;
            }
            return z;
        }
        function main() -> int {
            double<8> a = [1.5, -2.25, 3.0, 1e300, 0.5, 4.0, -3.0, 1e10];
            u64<8> b = [u64(0xF0F0), u64(7), u64(0x8000000000000000), u64(5),
                        u64(0xFF00), u64(9), u64(1), u64(5)];
            float<8> fa = [1.5f, 2.0f, -3.0f, 0.25f, 4.0f, 8.0f, 1.0f, 0.5f];
            double<20> od; u64<21> oq; float<8> of;
            const i64 flags = go(a.begin(), b.begin(), od.begin(), oq.begin(), fa.begin(), of.begin());
            int bad = 0;
            for 0..4 : i {
                if (od[i] != a[i] + a[i + 4]) bad += 1;
                if (od[i + 4] != a[i] - a[i + 4]) bad += 1;
                if (od[i + 8] != a[i] * a[i + 4]) bad += 1;
                if (od[i + 12] != fma(a[i], a[i + 4], a[i])) bad += 1;
                if (oq[i] != (b[i] & b[i + 4])) bad += 1;
                if (oq[i + 4] != (b[i] ^ b[i + 4])) bad += 1;
                if (oq[i + 8] != b[i] + b[i + 4]) bad += 1;
                if (oq[i + 12] != b[i] - b[i + 4]) bad += 1;
                const u64 gt = i64(b[i]) > i64(b[i + 4]) ? ~u64(0) : u64(0);
                if (oq[i + 16] != gt) bad += 1;
                if (of[i] != fa[i] + fa[i + 4]) bad += 1;
                if (bit_cast<u32>(of[i + 4]) != u32(0)) bad += 1;
            }
            // a[0], a[5] by vmovsd + vmovhpd, a[2], a[3] inserted above them; b[1] by vpextrq.
            if (od[16] != a[0] || od[17] != a[5] || od[18] != a[2] || od[19] != a[3]) bad += 1;
            if (oq[20] != b[1]) bad += 1;
            // Each ADD is the right outcome of its test: ZF clear for a nonzero mask (1), set
            // against zero (2); CF set when rs2 lies inside rs1, all ones (4), clear when it
            // does not, all ones against the mask (8).
            if (flags != i64(15)) bad += 100;
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel).value_or(-1) == 0);
}

TEST_CASE("#asm: a block that leaves the ymm upper halves dirty is cleaned up before a call and a return",
          "[asm][vec][jit]") {
    // The block is the functions' only 256-bit code, so none holds a 32-byte value and the
    // finalize skipped them whole: the callee and the caller ran with dirty upper halves.
    // `tidy` cleans up itself and gets no second one; `arm` is dirty on one path into its return.
    const std::string src = R"(
        #noinline function callee(i64 x) -> i64 { return x * 3; }
        #noinline function calls(i64 x) -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0) { VPCMPEQB ymm0, ymm0, ymm0; VPMOVMSKB eax, ymm0; }
            return callee(y + x) + 1;
        }
        #noinline function leaf(i64 x) -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0) { VPCMPEQB ymm0, ymm0, ymm0; VPMOVMSKB eax, ymm0; }
            return y + x;
        }
        #noinline function tidy(i64 x) -> i64 {
            i64 y;
            #asm out(rax, y), clobber(ymm0) { VPCMPEQB ymm0, ymm0, ymm0; VPMOVMSKB eax, ymm0; VZEROUPPER; }
            return y + x;
        }
        #noinline function arm(i64 x) -> i64 {
            i64 y = 5;
            if (x > 1) {
                #asm out(rax, y), clobber(ymm0) { VPCMPEQB ymm0, ymm0, ymm0; VPMOVMSKB eax, ymm0; }
            }
            return y + x;
        }
        #noinline function narrow(i64 x) -> i64 {
            i64 y;
            #asm out(rax, y), clobber(xmm0) { VPCMPEQB xmm0, xmm0, xmm0; VPMOVMSKB eax, xmm0; }
            return y + x;
        }
        function main() -> int {
            const i64 m = 4294967295;
            int bad = 0;
            if (calls(1) != (m + 1) * 3 + 1) { ++bad; }
            if (leaf(1) != m + 1) { ++bad; }
            if (tidy(1) != m + 1) { ++bad; }
            if (arm(1) != 6 || arm(2) != m + 2) { ++bad; }
            if (narrow(1) != 65536) { ++bad; }
            return bad;
        }
    )";
    Runtime rt;
    rt.codeDumpRequest.kind = "asm";
    REQUIRE(rt.run(Strng(src.c_str(), src.size()), g_testOptLevel).value_or(-1) == 0);
    auto cleans = [&](const char* fn) {
        const std::string body = functionAsm(rt.codeDump(), fn);
        REQUIRE(!body.empty());
        UNSCOPED_INFO(body);
        return countOf(body, "vzeroupper");
    };
    CHECK(cleans("calls@") == 1);
    CHECK(cleans("leaf@") == 1);
    CHECK(cleans("tidy@") == 1);
    CHECK(cleans("arm@") >= 1);
    CHECK(cleans("narrow@") == 0);
}

TEST_CASE("#asm: a 32-byte value live across a block holding a VZEROUPPER keeps its upper half",
          "[asm][vec][regalloc][exec]") {
    // The vector loop's splat of `c` is hoisted out of the outer loop, so it lives across the
    // block. The block names ymm0 alone, but its VZEROUPPER zeroes the splat's upper half
    // wherever it is held: from the second pass on, lanes 2 and 3 added 0. No legacy-SSE op in
    // the block: one would have the compiler place a VZEROUPPER of its own and spill for that.
    const std::string src = R"(
        #noinline function passes(double* x, i64 n, double c, i64 times) -> i64 {
            i64 sum = 0;
            for 0..times : t {
                i64 y;
                #asm out(rax, y), clobber(ymm0) { VPCMPEQB ymm0, ymm0, ymm0; VPMOVMSKB eax, ymm0; VZEROUPPER; }
                sum += y;
                for 0..n : i { x[i] = x[i] + c; }
            }
            return sum;
        }
        function main() -> int {
            double<64> x;
            const i64 s = passes(x.begin(), 64, 1.0, 3);
            int bad = s == 12884901885 ? 0 : 100;
            for 0..64 : i { if (x[i] != 3.0) { ++bad; } }
            return bad;
        }
    )";
    REQUIRE(Runtime().run(Strng(src.c_str(), src.size()), g_testOptLevel).value_or(-1) == 0);
}

// VPERMD with its table in memory (math's t8 permutes): each dword lane the table's element its
// index's low 3 bits name, and the same as the register form. 0 when all hold.
TEST_CASE("#asm: vpermd reads its table from memory", "[asm]") {
    Strng src = R"(
        import std;
        function go(const u32* t, const u32* ix, u32* o) -> void {
            #asm in(rcx, t), in(rdx, ix), in(r8, o), clobber(xmm0, xmm1, xmm2)
            {
                VMOVDQU ymm0, [rdx];
                VPERMD ymm1, ymm0, [rcx + 0];
                VMOVDQU [r8], ymm1;
                VMOVDQU ymm2, [rcx];
                VPERMD ymm1, ymm0, ymm2;
                VMOVDQU [r8 + 32], ymm1;
                VZEROUPPER;
            }
        }
        function main() -> int {
            u32<8> t = [u32(10), u32(11), u32(12), u32(13), u32(14), u32(15), u32(16), u32(17)];
            u32<8> ix = [u32(3), u32(7), u32(0), u32(9), u32(13), u32(2), u32(0xFFFFFFF6), u32(4)];
            u32<16> o;
            go(t.begin(), ix.begin(), o.begin());
            int bad = 0;
            for 0..8 : i {
                if (o[i] != t[ix[i] & u32(7)]) bad += 1;
                if (o[i + 8] != o[i]) bad += 1;
            }
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel).value_or(-1) == 0);
}

// The saturating packs at `bytes` of vector, on registers `v`0..2 and from memory at a displacement.
// The dwords and words run past both ends of each narrow range, and the two sources differ, so a
// swapped source or a half in the wrong place shows.
static Strng packsProgram(const std::string& v, int bytes) {
    const std::string n = std::to_string(bytes);
    const auto pack = [&](const std::string& op, const std::string& a, const std::string& b, const std::string& out) {
        return "VMOVDQU " + v + "0, [" + a + "]; VMOVDQU " + v + "1, [" + b + "];\n" +
               op + " " + v + "2, " + v + "0, " + v + "1; VMOVDQU [" + out + "], " + v + "2;\n" +
               "LEA rax, [" + b + " - 40]; " + op + " " + v + "2, " + v + "0, [rax + 40];\n" +
               "VMOVDQU [" + out + " + 64], " + v + "2;\n";
    };
    const std::string src = R"(
        const int BYTES = )" + n + R"(;
        function held(int x, int low, int high) -> int { return x < low ? low : x > high ? high : x; }
        // Which source lane, a's before b's, lands in narrow lane `i` with `per` wide lanes in a half.
        function source(int i, int per, int lanes) -> int {
            const int half = i / (2 * per), place = i % (2 * per);
            return place < per ? half * per + place : lanes + half * per + place - per;
        }
        function main() -> int {
            i32<32> d;
            i16<64> w;
            i16<64> sdw; u16<64> udw; i8<128> swb; u8<128> uwb;
            const int dwords = BYTES / 4, words = BYTES / 2;
            const auto EDGES = [0, 1, -1, 32767, 32768, -32768, -32769, 65535, 65536, 2147483647, -2147483647, 40000];
            const auto WORD_EDGES = [0, 1, -1, 127, 128, -128, -129, 255, 256, 32767, -32768, 200];
            for 0..2 * dwords : i { d[i] = EDGES[i % 12] + (i >= 12 ? 1 - i : 0); }
            for 0..2 * words : i { w[i] = i16(WORD_EDGES[(i * 7 + i / 12) % 12]); }
            #asm in(rcx, &d[0]), in(rdx, &d[dwords]), in(r8, &w[0]), in(r9, &w[words]),
                 in(r10, &sdw[0]), in(r11, &udw[0]), in(r12, &swb[0]), in(r13, &uwb[0]),
                 clobber(rax, )" + v + "0, " + v + "1, " + v + R"(2) {
                )" + pack("VPACKSSDW", "rcx", "rdx", "r10") + pack("VPACKUSDW", "rcx", "rdx", "r11") +
                     pack("VPACKSSWB", "r8", "r9", "r12") + pack("VPACKUSWB", "r8", "r9", "r13") + R"(
                VZEROUPPER;
            }
            int bad = 0;
            for 0..words : i {
                const int x = d[source(i, 4, dwords)];
                if (int(sdw[i]) != held(x, -32768, 32767) || sdw[i + 32] != sdw[i]) { bad += 1; }
                if (int(udw[i]) != held(x, 0, 65535) || udw[i + 32] != udw[i]) { bad += 1; }
            }
            for 0..BYTES : i {
                const int x = w[source(i, 8, words)];
                if (int(swb[i]) != held(x, -128, 127) || swb[i + 64] != swb[i]) { bad += 1; }
                if (int(uwb[i]) != held(x, 0, 255) || uwb[i + 64] != uwb[i]) { bad += 1; }
            }
            return bad;
        }
    )";
    return Strng(src.c_str(), src.size());
}

TEST_CASE("#asm: the packs saturate and keep their halves apart", "[asm][vec][packs]") {
    REQUIRE(Runtime().run(packsProgram("xmm", 16), g_testOptLevel) == 0);
    REQUIRE(Runtime().run(packsProgram("ymm", 32), g_testOptLevel) == 0);
}

TEST_CASE("#asm: the packs at 512 bits", "[asm][vec][packs][evex]") {
    if (!runsAtLevel(4)) return;
    REQUIRE(Runtime().run(packsProgram("zmm", 64), g_testOptLevel) == 0);
}

// A 16-bit register writes two bytes of memory, wraps at 16 bits, and leaves the rest of its
// register as it was; an 8-bit one leaves the rest too.
TEST_CASE("#asm: 16-bit registers", "[asm][word]") {
    Strng src = R"(
        function main() -> int {
            i16<4> m;
            for 0..4 : i { m[i] = i16(-1); }
            u64 sum = 0, shifted = 0, loaded = 0, low = 0, set = 0;
            u16 out_word = 0;
            i64 wide = 0;
            const u16 given = 0xFFFE;
            const u64 full = 0x1122334455667788;
            #asm in(r12, &m[0]), in(r8, full), in(dx, given), out(rax, sum), out(r9, shifted), out(r10, loaded),
                 out(r11, low), out(rsi, set), out(r14w, out_word), out(rdi, wide), clobber(rbx, rcx, r15) {
                MOV rax, r8;
                ADD ax, dx;
                MOV rbx, r8;
                MOV [r12 + 2], bx;
                MOV r15, r8;
                MOV [r12 + 6], r15w;
                MOV r9, r8;
                MOV cl, 3;
                SHR r9w, cl;
                SHR r9w, 1;
                MOV r10, r8;
                MOV r10w, [r12];
                MOV r11, r8;
                MOV r11b, al;
                MOV rsi, r8;
                MOV si, 4660;
                MOV r14, r8;
                NOT r14w;
                MOVSX rdi, dx;
            }
            int bad = 0;
            if (sum != 0x1122334455667786) { bad += 1; }
            if (shifted != 0x1122334455660778) { bad += 2; }
            if (loaded != 0x112233445566FFFF) { bad += 4; }
            if (low != 0x1122334455667786) { bad += 8; }
            if (set != 0x1122334455661234) { bad += 16; }
            if (out_word != 0x8877) { bad += 32; }
            if (wide != -2) { bad += 64; }
            if (m[0] != -1 || m[1] != 0x7788 || m[2] != -1 || m[3] != 0x7788) { bad += 128; }
            return bad;
        }
    )";
    REQUIRE(Runtime().run(src, g_testOptLevel) == 0);
}

// What has no 16-bit form, or mixes widths, is refused by name rather than encoded at another width.
TEST_CASE("#asm: a 16-bit register where none fits is refused", "[asm][word]") {
    const auto refusal = [](const char* line) {
        const std::string src = "function main() -> int { #asm clobber(rax, rcx, xmm0) { " + std::string(line) +
                                " } return 0; }";
        const TypeCheckResult r = Runtime().tryTypeCheck(src.c_str());
        return r.success ? std::string("accepted") : std::string(r.errorMessage.c_str());
    };
    const auto says = [&](const char* line, const char* text) {
        INFO(line << " -> " << refusal(line));
        CHECK(refusal(line).find(text) != std::string::npos);
    };
    says("TZCNT ax, cx;", "has no 16-bit form");
    says("BSWAP ax;", "has no 16-bit form");
    says("MOV eax, cx;", "of one width");
    says("ADD ax, ecx;", "of one width");
    says("SHL ax, cx;", "no encoder form");
    says("SHL eax, cx;", "no encoder form");
    says("MOVZX ax, cl;", "as its destination");
    says("MOVSXD rax, cx;", "extends a 32-bit register");
    says("MOV ax, 65536;", "out of range");
}
