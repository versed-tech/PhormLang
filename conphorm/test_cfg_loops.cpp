#include <inphorm/x64_regs.h>

#include <platphorm/flag_registry.h>    // FlagOverride

#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/dominating_condition.h>
#include <transphorm/cfg/transforms/loop_invariance.h>   // buildDefInstrMap
#include <transphorm/cfg/verify.h>   // phorm_verify::begin / results

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <iterator>
#include <memory>
#include <regex>
#include <string>

// ============================================================================
// Loop Analysis Tests
// ============================================================================

TEST_CASE("CFG: Loop detection - simple while loop", "[cfg][loops]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kCountToTenMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.getResult<LoopAnalysis>(*cfg);

    REQUIRE(cfg->loops.size() >= 1);
    REQUIRE(cfg->loops[0]->header != nullptr);
    REQUIRE(cfg->loops[0]->header->isLoopHeader);
}

TEST_CASE("CFG: Loop detection - no loops", "[cfg][loops]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 10;
            if (x > 5) {
                x = 20;
            }
            return x;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.getResult<LoopAnalysis>(*cfg);

    REQUIRE(cfg->loops.empty());
}

TEST_CASE("CFG: Loop detection - nested loops", "[cfg][loops]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, nestedLoopMain("sum + 1").c_str());
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.getResult<LoopAnalysis>(*cfg);

    REQUIRE(cfg->loops.size() >= 2);
}

// Loop unswitching on a guard that tests a PARAMETER. A stack-passed argument has no
// defining instruction yet when the pass runs, and reading "no def" as "varies"
// declines every such guard -- regex's _batch_region tests its `mode` argument on every
// window. The loop must be cloned (the `unswitch` blocks), and both copies must still
// compute the right thing. Under `unswitch-param-guards`, which is default OFF until
// spill priority stops the clone costing an enclosing hot loop its registers.
TEST_CASE("CFG: unswitching on a parameter-fed guard", "[cfg][loops][unswitch]") {
    const std::string src = R"(
        import std;
        #noinline function step(int* a, int n, int x, int y, size_t mode) -> void {
            for 0..n : i {
                if (mode == 1) { a[i] = a[i] + x; } else { a[i] = a[i] * y; }
            }
        }
        function main() -> int {
            int* a = int*(alloc(64 * 4));
            for 0..64 : i { a[i] = int(i); }
            step(a, 64, 7, 3, 1);
            step(a, 64, 7, 3, 0);
            int s = 0;
            for 0..64 : i { s += a[i]; }
            free(a);
            return s == 7392 ? 0 : 1;
        }
    )";
    Runtime rt;
    REQUIRE(rt.run(Strng(src.c_str(), src.size()), g_testOptLevel) == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // unswitching is an -O2 pass
    const std::string body = functionAsm(codeDumpOf(src, "asm"), "step@");
    REQUIRE(!body.empty());
    UNSCOPED_INFO(body);
    CHECK(countOf(body, "unswitch") >= 1);
}

// A sign extension past a test that sends a negative value out of the loop is a zero
// extension (zext-nonneg, LLVM's CorrelatedValuePropagation `sext` -> `zext nneg`). regex's
// DFA step widens its row `int(v)` there, and a `movsxd` would sit on the row -> index -> load
// chain every byte; `mov r32, r32` is eliminated at rename. Without the guard the widen
// must stay signed: `sum_signed` adds int(0xFFFFFFFF) as -1.
TEST_CASE("CFG: a compare of a value with itself decides its own branch", "[cfg][codegen]") {
    // `cmp v, v; jcc` with no guard above it: x - x is 0, so each condition has the
    // outcome it has on two equal numbers. regex's `_find_all` emitted `cmp r9, r9; jne`.
    struct Case { Instruction (*jcc)(BasicBlock*); bool taken; };
    const Case cases[] = {
        { Instr::je, true },  { Instr::jne, false }, { Instr::jl, false }, { Instr::jle, true },
        { Instr::jg, false }, { Instr::jge, true },  { Instr::jb, false }, { Instr::jbe, true },
        { Instr::ja, false }, { Instr::jae, true },
    };
    // `same`: compare one register with itself, else two distinct ones.
    auto decide = [](bool same, Instruction (*jccOf)(BasicBlock*), bool& taken) {
        Function fn{ISymbol::intern("self_compare_test"), nullptr};
        const VReg a = fn.mintGpr(8, false);
        const VReg b = same ? a : fn.mintGpr(8, false);
        for (const char* name : { "entry", "yes", "no" })
            fn.blocks.push_back(std::make_unique<BasicBlock>(ISymbol::intern(name)));
        BasicBlock* yes = fn.blocks[1].get();
        BasicBlock* no = fn.blocks[2].get();
        fn.blocks[0]->instructions = { Instr::cmp_rr(a, b), jccOf(yes), Instr::jmp(no) };
        yes->instructions = { Instr::ret() };
        no->instructions = { Instr::ret() };
        fn.entryBlock = fn.blocks[0].get();
        auto cfg = CFG::build(fn);
        const DefInstrMap defIns = buildDefInstrMap(*cfg);
        const auto& ins = fn.blocks[0]->instructions;
        return decidedByDominatingGuard(fn, cfg->blocks[0].get(), ins[0], ins[1].op, defIns, taken);
    };
    for (const Case& c : cases) {
        bool taken = !c.taken;
        REQUIRE(decide(true, c.jcc, taken));
        CHECK(taken == c.taken);
    }
    bool taken = false;
    CHECK_FALSE(decide(false, Instr::jne, taken));   // two values: nothing is known
}

// A main's opening for the DFA-step tests: a 16-entry transition table `tf` and a 64-byte
// input `in` of byte classes.
static const char* const kDfaTables = R"(
            u32* tf = u32*(alloc(16 * 4));
            for 0..16 : k { tf[k] = u32((k * 5 + 3) % 8); }
            u8* in = alloc(64);
            for 0..64 : k { in[k] = u8(k % 3); })";

// A signed byte loaded, used unsigned and stored: neither the load's sign nor the sum's extension
// is read, so the load zero-extends and nothing follows it. Returned at 64 bits, the sum keeps its
// extension. scripts/selftests/unread_ext_selftest.phorm runs every byte value.
TEST_CASE("CFG: an extension nothing reads past its source's bytes is dropped", "[cfg][codegen]") {
    const std::string dump = asmOfZeroExit(R"(
        #noinline function stored(i8* p, u8 lo, u8 delta) -> void {
            const u8 c = u8(*p);
            const u8 add = c - lo < 26 ? delta : 0;
            *p = i8(c + add);
        }
        #noinline function returned(i8* p, u8 delta) -> i64 {
            const i8 s = i8(u8(*p) + delta);
            *p = s;
            return s;
        }
        function main() -> int {
            i8 b = 70;
            stored(&b, 65, 100);                      // 170 is -86
            const int bad = b == -86 ? 0 : 1;
            return returned(&b, 10) == -76 ? bad : 2;
        }
    )");
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string stored = functionAsm(dump, "stored@");
    INFO(stored);
    CHECK(stored.find("movsx") == std::string::npos);
    const std::string returned = functionAsm(dump, "returned@");
    INFO(returned);
    CHECK(returned.find("movsx") != std::string::npos);
}

// A u32 loaded, its flag stripped on the arm that saw it, then an index: zero-extended on both
// arms and around the loop, so nothing widens it again (`mov r8d, r8d`). The arm that takes a
// 64-bit value's low half keeps its widen. scripts/selftests/joined_ext_selftest.phorm runs the
// values.
TEST_CASE("CFG: a widen after a join is dropped when every arm zero-extended", "[cfg][codegen]") {
    const std::string dump = asmOfZeroExit(R"(
        #noinline function steps(const u32* t, i64 n) -> i64 {
            i64 last = 0;
            i64 pos = n;
            u32 b = 0;
            while (pos > 0) {
                u32 a = t[i64(b) + (pos & 3)];
                if ((a & 0x40000000) != 0) { last = pos; a = a & 7; }
                b = t[i64(a) + (pos & 3)];
                if ((b & 0x40000000) != 0) { last = pos; b = b & 7; }
                --pos;
            }
            return last * 8 + b;
        }
        #noinline function low_half(const u32* p, i64 wide, bool pick) -> i64 {
            u32 v = *p;
            if (pick) { v = u32(wide); }
            return i64(v) + 1;
        }
        function main() -> int {
            u32<12> t;
            for u32(0)..u32(12) : i { t[i] = (i * 5 + 3) % 8; }
            t[6] = 0x40000002;
            if (low_half(t.begin(), 0x500000007, true) != 8) { return 1; }
            return steps(t.begin(), 9) >= 0 ? 0 : 2;
        }
    )");
    if (g_testOptLevel != OptLevel::O2) return;
    // `mov r, r` at 32 bits: the zero-extension of a register in place.
    static const std::regex selfMove(R"(mov (e[a-z]+|r\d+d), \1\b)");
    const std::string steps = functionAsm(dump, "steps@");
    INFO(steps);
    CHECK_FALSE(std::regex_search(steps, selfMove));
    const std::string lowHalf = functionAsm(dump, "low_half@");
    INFO(lowHalf);
    CHECK(std::regex_search(lowHalf, std::regex(R"(mov (e[a-z]+|r\d+d), (e[a-z]+|r\d+d)\b)")));
}

TEST_CASE("CFG: a sign extension past a sign-bit test is a zero extension", "[cfg][loops][codegen]") {
    const std::string src = R"(
        import std;
        #noinline function step(u32* tf, u8* in, size_t n) -> size_t {
            size_t row = 0;
            size_t i = 0;
            while (i < n) {
                u32 v = tf[row + size_t(in[i])];
                if ((v & 0x80000000) != 0) { return i + 1000; }
                i += 1;
                row = size_t(int(v));
            }
            return row;
        }
        #noinline function sum_signed(u32* tf, size_t n) -> size_t {
            size_t acc = 0;
            for 0..n : i {
                u32 v = tf[i];
                acc += size_t(int(v));
            }
            return acc;
        }
        function main() -> int {)" + std::string(kDfaTables) + R"(
            tf[13] = u32(0x80000000);
            int bad = 0;
            size_t row = 0;
            size_t stop = 0;
            for 0..64 : i {
                u32 v = tf[row + size_t(in[i])];
                if ((v & 0x80000000) != 0) { stop = i + 1000; break; }
                row = size_t(v);
            }
            if (step(tf, in, 64) != (stop != 0 ? stop : row)) { bad += 1; }
            tf[2] = u32(0xFFFFFFFF);
            size_t s = 0;
            for 0..16 : k { s += tf[k] >= u32(0x80000000) ? size_t(i64(int(tf[k]))) : size_t(tf[k]); }
            if (sum_signed(tf, 16) != s) { bad += 2; }
            free(in);
            free(tf);
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string stepBody = functionAsm(dump, "step@");
    const std::string sumBody = functionAsm(dump, "sum_signed@");
    REQUIRE(!stepBody.empty());
    REQUIRE(!sumBody.empty());
    UNSCOPED_INFO(stepBody);
    CHECK(countOf(stepBody, "movsxd") == 0);
    CHECK(countOf(sumBody, "movsxd") >= 1);
}

// A 4-byte load zero-fills the register's upper half, so widening the u32 it loaded is
// a copy, not a `mov r32, r32`: the lazy DFA's step `trans[size_t(a) + class]`, with `a`
// still live for the xor, carried one such mov on its load chain per byte.
TEST_CASE("CFG: widening a loaded u32 is not a 32-bit move", "[cfg][loops][codegen]") {
    const std::string src = R"(
        import std;
        #noinline function step2(u32* tf, u8* in, size_t n) -> u32 {
            size_t row = 0;
            size_t i = 0;
            u32 seen = 0;
            while (i + 2 <= n) {
                u32 a = tf[row + size_t(in[i])];
                u32 b = tf[size_t(a) + size_t(in[i + 1])];
                seen |= a ^ b;
                row = size_t(b);
                i += 2;
            }
            return seen + u32(row);
        }
        function main() -> int {)" + std::string(kDfaTables) + R"(
            size_t row = 0;
            u32 seen = 0;
            for 0..32 : j {
                u32 a = tf[row + size_t(in[2 * j])];
                u32 b = tf[size_t(a) + size_t(in[2 * j + 1])];
                seen |= a ^ b;
                row = size_t(b);
            }
            int bad = step2(tf, in, 64) != seen + u32(row) ? 1 : 0;
            free(in);
            free(tf);
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string body = functionAsm(dump, "step2@");
    REQUIRE(!body.empty());
    UNSCOPED_INFO(body);
    const std::regex mov32(R"(\bmov (e[a-z]{2}|r\d+d), (e[a-z]{2}|r\d+d)\b)");
    CHECK(std::distance(std::sregex_iterator(body.begin(), body.end(), mov32), std::sregex_iterator()) == 0);
}

// A value and its widening must not share a register while both are live. With the
// widening written to a fresh register (coerce-widen-value), `size_t idx = i` over an
// `int` loop counter is a `movsxd` that ElimRedundantExt turns into a COPY crossing a
// class change (u8 <- i4); were valueCopySource to exempt COPY from its same-class rule,
// the colourer would call the two one value and give them one register -- which a
// narrow reload of the counter would truncate under the widened name. PHORM_VERIFY
// reports it as interfering-same-color.
TEST_CASE("CFG: a widened loop counter keeps its own register", "[cfg][loops][regalloc]") {
    const std::string src = R"(
        import std;
        #noinline function sink1(size_t x) -> size_t { return x + 1; }
        #noinline function sink2(size_t x) -> size_t { return x + 2; }
        #noinline function sink3(size_t x) -> size_t { return x + 3; }
        #noinline function count() -> size_t { return 9; }
        function main() -> int {
            size_t n = count();
            size_t t = 0;
            for 0..int(n) : i {
                size_t idx = i;
                t += sink1(idx);
                t += sink2(idx);
                t += sink3(idx);
            }
            return t == 3 * 36 + 9 * 6 ? 0 : 1;
        }
    )";
    phorm_verify::begin();
    Runtime rt;
    auto r = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    size_t sameColor = 0;
    for (const auto& v : phorm_verify::results())
        if (v.invariant == "interfering-same-color") ++sameColor;
    phorm_verify::end();
    REQUIRE(r.has_value());
    CHECK(*r == 0);
    CHECK(sameColor == 0);
}

// A range-for's compares take its index type's signedness, and an inclusive range may end at
// the type's largest value. Comparing every range signed, a `u8` range across 127 would
// never end (127 -> -128 is still <= the bound), and with unsigned compares alone
// `lo..=255` would wrap to 0 and never end either. Each case sets one bit when it miscounts.
TEST_CASE("RangeFor: unsigned bounds and an inclusive end at the type maximum terminate",
          "[cfg][loops][exec][regression]") {
    const std::string src = R"(
        function main() -> int {
            int bad = 0;
            int n = 0;
            u8 lo = 0; u8 mid = 127; u8 hi = 255;
            for lo..=mid : b { ++n; if (n > 1000) { break; } }
            if (n != 128) { bad += 1; }
            n = 0;
            for lo..=hi : b { ++n; if (n > 1000) { break; } }
            if (n != 256) { bad += 2; }
            n = 0;
            u8 x0 = 100; u8 x1 = 200;
            for x0..x1 : b { ++n; if (n > 1000) { break; } }
            if (n != 100) { bad += 4; }
            n = 0;
            u8 five = 5; u8 three = 3;
            for five..=three : b { ++n; }
            if (n != 0) { bad += 8; }
            n = 0;
            u32 below = 4294967290; u32 top = 4294967295;
            for below..=top : x { ++n; if (n > 100) { break; } }
            if (n != 6) { bad += 16; }
            n = 0;
            size_t last = 99;
            for 10..=0 : x { ++n; last = x; }
            if (n != 11 || last != 0) { bad += 32; }
            n = 0;
            i8 a = -3; i8 c = 2;
            for a..=c : x { ++n; }
            if (n != 6) { bad += 64; }
            n = 0;
            for 0..=4 : x { if (x == 2) { continue; } ++n; }
            if (n != 4) { bad += 128; }
            return bad;
        }
    )";
    requireRunsClean(Strng(src.c_str(), src.size()), 0);
}

// A range's start may be parenthesized: `for (2 * h)..n : j` is not a C-style header
// ("Expected identifier in for loop init"). Told apart by the C header's `;` directly inside
// the parentheses; a C header whose init holds parentheses of its own still parses as one.
TEST_CASE("RangeFor: a parenthesized start is a range, not a C-style header", "[cfg][loops][exec]") {
    const std::string src = R"(
        function f(i64 v) -> i64 { return v; }
        function main() -> int {
            int bad = 0;
            const i64 h = 3;
            const i64 n = 10;
            i64 s = 0;
            for (2 * h)..n : j { s += j; }          // 6 + 7 + 8 + 9
            if (s != 30) { bad += 1; }
            s = 0;
            for (h)..(n - 5) : j { s += j; }        // 3 + 4
            if (s != 7) { bad += 2; }
            s = 0;
            for (h + 1)..=n : j { s += 1; }         // 4..10
            if (s != 7) { bad += 4; }
            s = 0;
            for (i64 i = f(2); i < f(5); ++i) { s += i; }   // 2 + 3 + 4
            if (s != 9) { bad += 8; }
            s = 0;
            for (;;) { s += 1; if (s == 3) { break; } }
            if (s != 3) { bad += 16; }
            return bad;
        }
    )";
    requireRunsClean(Strng(src.c_str(), src.size()), 0);
    // And the IR every pass leaves verifies: dead-loop deletion retargeting the rotated
    // C-style loop's guard `jge exit ; jmp header` to `jge exit ; jmp exit` would leave two
    // edges into the exit (parallel-edge, from Ssa::DeadLoopDelete on).
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, src.c_str(), "main");
    REQUIRE(cfg);
    requirePipelineVerifies(rt, *cfg, OptLevel::O2);
}

// A runtime-unrolled loop is entered when its U-way bound `n - (U-1)*step` admits it. On an
// UNSIGNED latch -- every size_t range-for -- that bound wraps for a short n and reads as huge,
// so the U-way loop would run past n (and crash: no byte past n is safe). The guard sends an n
// under (U-1)*step (stepping down: one over the type's maximum less it) to the rolled loop.
// Every n from 0 to 9, both directions, against a canary.
TEST_CASE("Unroll: an unsigned-latch loop with fewer than U iterations stays in bounds",
          "[cfg][loops][unroll][exec][regression]") {
    const std::string src = R"(
        import std;
        #noinline function fill(u8* p, size_t n, u8 v) -> void {
            for 0..n : i { p[i] = v; }
        }
        #noinline function fill_down(u8* p, size_t n, u8 v) -> void {
            for (size_t i = n; i > 0; --i) { p[i - 1] = v; }
        }
        function main() -> int {
            int bad = 0;
            u8* p = alloc(32);
            for 0..10 : n {
                for 0..32 : k { p[k] = 0xEE; }
                fill(p, n, 0x11);
                for 0..32 : k { if (p[k] != (k < n ? 0x11 : 0xEE)) { ++bad; } }
                for 0..32 : k { p[k] = 0xEE; }
                fill_down(p, n, 0x22);
                for 0..32 : k { if (p[k] != (k < n ? 0x22 : 0xEE)) { bad += 100; } }
            }
            free(p);
            return bad;
        }
    )";
    requireRunsClean(Strng(src.c_str(), src.size()), 0);
}

// A loop testing the IV plus a constant, `while (i + 2 <= n)` (rotated: `cmp i_next + 2, n`), is
// a counted loop (unroll-offset-latch: the compared value gets its own IV phi); declined by the
// affine-IV analysis, and with it the unroller and the vectorizer, it runs one element a trip. Every
// n 0..24, remainder included.
TEST_CASE("Unroll: a loop testing i + K <= n is a counted loop",
          "[cfg][loops][unroll][exec]") {
    const std::string src = R"(
        #noinline function k(double* a, i64 n) -> void {
            i64 i = 0;
            while (i + 2 <= n) {
                a[i] = a[i] * 3.0 + 1.0;
                ++i;
            }
        }
        function main() -> int {
            int bad = 0;
            for 0..25 : n {
                double<26> a;
                for 0..26 : j { a[j] = double(j); }
                k(&a[0], n);
                for 0..26 : j {
                    const double want = j + 1 < n ? double(j) * 3.0 + 1.0 : double(j);
                    if (a[j] != want) { ++bad; }
                }
            }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string fn = functionAsm(dump, "k@");
    INFO(fn);
    CHECK(countOf(innermostLoopLines(fn), "], ") >= 2);   // stores a trip, over every innermost loop
}

// A latch that EXITS on its taken branch, `cmp ; jae exit ; jmp body`: what SSA rotation
// leaves for a loop IRGen did not rotate (here: more than 14 outer locals in the body), with
// an 8-byte cursor step. A runtime unroller retargeting only a trailing JMP to the
// remainder would let the U-way loop exit straight past it and the last `n mod U` entries
// never run (a frozen-image relocation table, 68 entries, missing its last 4). Every n 0..20.
TEST_CASE("Unroll: a latch exiting on its taken branch still runs the remainder",
          "[cfg][loops][unroll][exec][regression]") {
    const std::string src = R"(
        import std;
        struct Pair { u32 a; u32 b; }
        #noinline function reloc(Pair* cur, Pair* end, i64* out, i64 k) -> void {
            i64 k0 = k; i64 k1 = k + 1; i64 k2 = k + 2; i64 k3 = k + 3; i64 k4 = k + 4;
            i64 k5 = k + 5; i64 k6 = k + 6; i64 k7 = k + 7; i64 k8 = k + 8; i64 k9 = k + 9;
            i64 k10 = k + 10; i64 k11 = k + 11; i64 k12 = k + 12; i64 k13 = k + 13; i64 k14 = k + 14;
            while (cur <@ end) {
                out[cur.a] = i64(cur.b) + (k0 ^ k1 ^ k2 ^ k3 ^ k4 ^ k5 ^ k6 ^ k7 ^ k8 ^ k9 ^ k10 ^ k11 ^ k12 ^ k13 ^ k14);
                cur =@ cur +@ 1;
            }
        }
        function main() -> int {
            Pair* t = alloc(8 * 20);
            i64* o = alloc(8 * 20);
            i64 x = 0;
            for 0..15 : q { x = x ^ i64(q); }
            int bad = 0;
            for 0..21 : n {
                for 0..n : i { t[i].a = u32(i); t[i].b = u32(i * 3 + 1); }
                for 0..20 : i { o[i] = -1; }
                reloc(t, t +@ n, o, 0);
                for 0..20 : i { if (o[i] != (i < n ? i64(i * 3 + 1) + x : -1)) { ++bad; } }
            }
            free(t); free(o);
            return bad;
        }
    )";
    requireRunsClean(Strng(src.c_str(), src.size()), 0);
}

// A flag tested around a sqrt and again behind a polynomial (asin's `big`): every way into the
// second test's block decides it, so the block is copied for its predecessors though it is past
// jump-thread-dup-max -- the copy splits the paths at no dynamic cost (jump-thread-dup-max-split).
// Values against a form that branches once; one compare left.
TEST_CASE("JumpThread: a merge every predecessor decides is split past the copy bound",
          "[cfg][jump-thread][exec]") {
    const std::string src = R"(
        import math;
        #noinline function twice(double x) -> double {
            const bool big = x > 0.5;
            double s = x;
            if (big) { s = sqrt((1.0 - x) * 0.5); }
            const double w = s * s;
            const double p = fma(fma(fma(fma(fma(0.03, w, 0.04), w, 0.05), w, 0.07), w, 0.075), w, 0.17);
            double v = 0.0;
            // A divide in one arm: if-conversion leaves it behind its branch, as asin's tail is.
            if (big) { v = 1.5707963267948966 - 2.0 * (s + s * w * p) / (1.0 + w); } else { v = s + s * w * p; }
            return v;
        }
        #noinline function once(double x) -> double {
            if (x > 0.5) {
                const double s = sqrt((1.0 - x) * 0.5);
                const double w = s * s;
                const double p = fma(fma(fma(fma(fma(0.03, w, 0.04), w, 0.05), w, 0.07), w, 0.075), w, 0.17);
                return 1.5707963267948966 - 2.0 * (s + s * w * p) / (1.0 + w);
            }
            const double w = x * x;
            const double p = fma(fma(fma(fma(fma(0.03, w, 0.04), w, 0.05), w, 0.07), w, 0.075), w, 0.17);
            return x + x * w * p;
        }
        function main() -> int {
            int bad = 0;
            for 0..40 : i {
                const double x = double(i) / 40.0;
                if (bit_cast<u64>(twice(x)) != bit_cast<u64>(once(x))) { bad += 1; }
            }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !testUsesSsaRegalloc()) return;
    const std::string fn = functionAsm(all, "twice@");
    INFO(fn);
    CHECK(countOf(fn, "comisd") == 1);
}

// Jump threading must not take the inner loop's exit test `p >= n` for a fact on every
// path through its exit block: that block is also reached by the `is_cont` exit, where
// p < n -- so after the first identifier the outer loop's `pos < n` would be threaded
// to its exit (syntax.highlight emitting one span). A guard's fact holds only where its
// EDGE dominates, not merely its target block.
TEST_CASE("JumpThread: a loop exit block reached two ways proves neither exit's test",
          "[cfg][loops][jump-thread][exec][regression]") {
    const std::string src = R"(
        import std;
        struct G { string extra; int seen; }
        function is_start(char c) -> bool { return c >= 'a' && c <= 'z'; }
        function is_cont(G* g, char c) -> bool {
            if (c >= 'a' && c <= 'z') { return true; }
            for 0..len(g.extra) : k { if (charAt(g.extra, k) == c) { return true; } }
            return false;
        }
        function note(size_t[]* out, size_t at, size_t n) -> void {
            push(out, at);
            push(out, n);
        }
        function runs(G* g, string_view src) -> size_t[] {
            size_t[] out;
            size_t n = len(src);
            size_t pos = 0;
            while (pos < n) {
                char c = charAt(src, pos);
                if (is_start(c)) {
                    size_t p = pos;
                    while (p < n && is_cont(g, charAt(src, p))) { ++p; }
                    string word = string(subview(src, pos, p - pos));
                    g.seen += int(len(word));
                    note(&out, pos, p - pos);
                    pos = p;
                    continue;
                }
                note(&out, pos, 1);
                pos += 1;
            }
            return out;
        }
        function main() -> int {
            G g;
            g.extra = "_";
            string s = "ab c  d_e";
            size_t[] r = runs(&g, string_view(s));
            if (len(r) != 12) { return 100 + int(len(r)); }   // six runs, two numbers each
            if (r[10] != 6 || r[11] != 3) { return 2; }
            return 0;
        }
    )";
    requireRunsClean(Strng(src.c_str(), src.size()), 0);
}
