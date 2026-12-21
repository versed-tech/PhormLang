// The asm listing renders exactly the bytes emitted.
//
// Two halves. The MachBuffer cases prove the emit log's TILING check fires: a byte written
// without a record, or claimed by two, is reported -- the property that keeps the listing
// from drifting from the bytes (an unlisted movzx after a SETcc, say). The end-to-end cases
// compile one function per expanding emit kind and assert that the listing shows every
// machine instruction the kind writes, not one line per IR instruction.
#include <inphorm/encode_dispatch.h>
#include <inphorm/mach_buffer.h>

#include <transphorm/opt_level.h>             // OptLevel: VexScalarEverywhere's level
#include <transphorm/phorm_flags.h>           // ssaRegallocAtOptLevel

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>                 // codeDumpOf, g_testOptLevel

#include <cstring>
#include <regex>
#include <string>

static EncoderInstruction retInstr() {
    EncoderInstruction t{};
    t.op = Op::X86_RET;
    return t;
}

TEST_CASE("Listing fidelity - records tile the bytes an encoder writes", "[listing][mach_buffer]") {
    MachBuffer mb;
    mb.set_logging(true);
    REQUIRE(emit_instr(retInstr(), mb));
    mb.align(16, 15);
    REQUIRE(mb.records().size() == 2);
    REQUIRE(mb.records()[1].kind == EmitRecord::Kind::Pad);
    REQUIRE_FALSE(mb.first_gap().found);
}

TEST_CASE("Listing fidelity - a raw byte with no record is reported", "[listing][mach_buffer]") {
    MachBuffer mb;
    mb.set_logging(true);
    REQUIRE(emit_instr(retInstr(), mb));
    mb.emit_u8(0x90);                       // written behind the log's back
    REQUIRE(emit_instr(retInstr(), mb));
    const MachBuffer::Gap g = mb.first_gap();
    REQUIRE(g.found);
    REQUIRE_FALSE(g.twice);
    REQUIRE(g.start == 1);
    REQUIRE(g.end == 2);
}

TEST_CASE("Listing fidelity - bytes claimed by two records are reported", "[listing][mach_buffer]") {
    MachBuffer mb;
    mb.set_logging(true);
    REQUIRE(emit_instr(retInstr(), mb));
    mb.record(retInstr(), 0);               // the same byte again
    const MachBuffer::Gap g = mb.first_gap();
    REQUIRE(g.found);
    REQUIRE(g.twice);
}

TEST_CASE("Listing fidelity - a label use extends the record it follows", "[listing][mach_buffer]") {
    // A branch's displacement is written by use(), after encode_row recorded the opcode.
    MachBuffer mb;
    mb.set_logging(true);
    const LabelId target = mb.label();
    const size_t start = mb.cursor();
    mb.emit_u8(0xEB);                       // jmp rel8 opcode
    EncoderInstruction jmp{};
    jmp.op = Op::X86_JMP;
    mb.record(jmp, start);
    mb.use(target, RelKind::Rel8);
    mb.bind(target);
    REQUIRE(mb.records().size() == 1);
    REQUIRE(mb.records()[0].length == 2);
    REQUIRE_FALSE(mb.first_gap().found);
}

TEST_CASE("Listing fidelity - reset clears the log with the bytes", "[listing][mach_buffer]") {
    // Branch relaxation re-emits the whole function per round into one buffer.
    MachBuffer mb;
    mb.set_logging(true);
    REQUIRE(emit_instr(retInstr(), mb));
    mb.reset();
    REQUIRE(mb.records().empty());
    REQUIRE(emit_instr(retInstr(), mb));
    REQUIRE(mb.records().size() == 1);
    REQUIRE_FALSE(mb.first_gap().found);
}

// One function per expanding kind. Registers are matched loosely (`r\w+`) so a register
// allocation change does not break the test; the INSTRUCTION SEQUENCE is the assertion.
static const char* kExpandingKinds = R"(
import std;
#noinline function lt(int a, int b) -> bool { return a < b; }
#noinline function div64(i64 a, i64 b) -> i64 { return a / b + a % b; }
#noinline function div32(int a, int b) -> int { return a / b + a % b; }
#noinline function div16(i16 a, i16 b) -> i16 { return a / b; }
#noinline function udiv64(u64 a, u64 b) -> u64 { return a / b; }
#noinline function urem8(u8 a, u8 b) -> u8 { return a % b; }
#noinline function fpconst(double x) -> double { return x + 9.9; }
#noinline function fpsub(double a, double b) -> double { return b - a; }
// Indices known only at run time (k is 3): written and read at constants, the buffer is
// optimized away and the frame has no page to probe.
#noinline function bigframe(int k) -> int {
    u8<8192> buf;
    buf[k - 3] = u8(k);
    buf[8191 * (k - 2)] = u8(k + 1);
    return int(buf[0]) + int(buf[8191]);
}
#noinline function asmloop() -> i64 {
    i64 r = 0;
    #asm out(rax, r) { MOV rax, 0; again: ADD rax, 1; CMP rax, 5; JL again; }
    return r;
}
#noinline function asmalign() -> i64 {
    i64 r = 0;
    #asm out(rax, r) { MOV rax, 0; ALIGN 16; again: ADD rax, 1; CMP rax, 5; JL again; ALIGN 64, 0; ADD rax, 1; }
    return r;
}
function main() -> int {
    int s = 0;
    if (lt(1, 2)) { s += 1; }
    s += int(div64(i64(17), i64(5))) + div32(17, 5) + int(div16(i16(17), i16(5)));
    s += int(udiv64(u64(17), u64(5))) + int(urem8(u8(17), u8(5)));
    s += int(fpconst(1.0)) + int(fpsub(1.0, 4.0)) + bigframe(3) + int(asmloop()) + int(asmalign());
    return s;
}
)";

static std::string listingOf(const std::string& all, const char* fn) {
    const size_t at = all.find(std::string("; ===== ") + fn + "@");
    if (at == std::string::npos) return "";
    const size_t next = all.find("\n; =====", at + 1);
    return all.substr(at, next == std::string::npos ? std::string::npos : next - at);
}

static bool has(const std::string& listing, const char* pattern) {
    return std::regex_search(listing, std::regex(pattern));
}

TEST_CASE("Listing fidelity - every expanding kind shows each machine instruction",
          "[listing][dump_code]") {
    const std::string all = codeDumpOf(kExpandingKinds, "asm");
    INFO(all);
    REQUIRE(all.rfind("ERROR:", 0) != 0);
    REQUIRE(all.find("self-emit listing") == std::string::npos);

    // SETcc: the byte set AND what makes it a whole register, either the zero-extend after
    // it or the register zeroed ahead of the compare (setcc-prezero).
    CHECK((has(listingOf(all, "lt"), R"(\n  set\w+ \w+\n  movzx r\w+, \w+\n)") ||
           has(listingOf(all, "lt"), R"(\n  xor (\w+), \1\n  cmp \w+, \w+\n  set\w+ \w+\n)")));
    // Signed divides: the dividend's sign extension, then the divide.
    // The divisor's register depends on the ABI (Win64 moves it off rdx into r8+, SysV
    // passes it in rsi), so match any register of the operand's WIDTH.
    CHECK(has(listingOf(all, "div64"), R"(\n  cqo\n  idiv (r[a-z]{2}|r\d+)\n)"));
    CHECK(has(listingOf(all, "div32"), R"(\n  cdq\n  idiv (e[a-z]{2}|r\d+d)\n)"));
    CHECK(has(listingOf(all, "div16"), R"(\n  cwd\n  idiv ([a-z]{2}|r\d+w)\n)"));
    // Unsigned: RDX zeroed, then div; the 8-bit remainder comes back out of AH.
    CHECK(has(listingOf(all, "udiv64"), R"(\n  xor rdx, rdx\n  div (r[a-z]{2}|r\d+)\n)"));
    CHECK(has(listingOf(all, "urem8"), R"(\n  xor ah, ah\n  div \w+\n  movzx eax, ah\n)"));
    // The two FP kinds exist only in SSA-allocated code: the legacy -O0 allocator loads the
    // constant through a GPR (`mov r, imm64; movq`) and never puts fpsub's result in its
    // second source, so there is no pool and no spill to render.
    if (ssaRegallocAtOptLevel(static_cast<int>(g_testOptLevel))) {
        // FP constant: the RIP-relative op, then the pool -- padding and the 8 data bytes.
        const std::string fp = listingOf(all, "fpconst");
        // Its displacement is patched at finalize(), so the operand names its target. Scalar FP
        // takes its 3-operand VEX form from O1 (VexScalarEverywhere's level); O0 keeps legacy SSE.
        const bool vex = g_testOptLevel >= OptLevel::O1;
        CHECK(has(fp, vex ? R"(\n  vaddsd xmm\d+, xmm\d+, \[rip -> const pool\]\n)"
                          : R"(\n  addsd xmm\d+, \[rip -> const pool\]\n)"));
        CHECK(has(fp, R"(\n  db( 0x[0-9A-F]{2},){7} 0x[0-9A-F]{2}\n)"));
        // A non-commutative op whose result lands in its second source: the 3-operand VEX form
        // writes it directly at every level, legacy SSE included (every target has AVX: isa
        // v3 or v4), so no scratch store to the stack.
        const std::string sub = listingOf(all, "fpsub");
        CHECK(has(sub, R"(\n  vsubsd xmm\d+, xmm\d+, xmm\d+\n)"));
        CHECK_FALSE(has(sub, R"(movsd \[rsp)"));
    }
    // Stack probe: all eight instructions, branch targets as offsets.
    CHECK(has(listingOf(all, "bigframe"),
              R"(\n  lea r11, \[rsp \+ -\d+\]\n  mov rax, rsp\n  sub rax, 4096\n  cmp rax, r11\n)"
              R"(  jbe -> 0x[0-9a-f]+\n  or qword \[rax \+ 0\], 0\n  jmp -> 0x[0-9a-f]+\n)"
              R"(  or qword \[r11 \+ 0\], 0\n)"));
    // #asm: a loop head's pad (present unless the offset is already aligned) renders
    // BEFORE the label it precedes, as in the bytes -- never after it.
    const std::string loop = listingOf(all, "asmloop");
    CHECK(has(loop, R"(\n(  nop x\d+  ; align 32 \(budget \d+\)\n)?  \.L0:\n  add rax, 1\n)"
                    R"(  cmp rax, 5\n  jl -> \.L0\n)"));
    CHECK_FALSE(has(loop, R"(\.L0:\n  nop x)"));
    // #asm ALIGN: the block's own `ALIGN 16` pads before the label (unless already
    // aligned), the automatic 32-byte loop-head pad is OFF for a block that states
    // its alignment, and `ALIGN 64, 0` -- a zero budget -- never pads.
    const std::string al = listingOf(all, "asmalign");
    CHECK(has(al, R"(\n(  nop x\d+  ; align 16 \(budget 15\)\n)?  \.L0:\n  add rax, 1\n)"));
    CHECK_FALSE(has(al, R"(align 32)"));
    CHECK_FALSE(has(al, R"(align 64)"));
}
