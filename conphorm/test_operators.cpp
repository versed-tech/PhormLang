// test_operators.cpp - compile-artifact operator cases only.
//
// The runtime behavior of user-defined operators (operator[] read/write/multi-
// index/large-return/auto-ref, operator() functors, user infix + - *, #operator
// custom ops with associativity/precedence/prefix/struct operands, generic
// operators, and per-slot fixity merge) is in
// scripts/selftests/operators_selftest.phorm.
//
// What stays here can't be expressed by a running program: the [error] cases
// and the fixity-conflict case assert the program fails to COMPILE, and the
// [fixity][pmod] case round-trips a user operator's fixity through a real .pmod
// on disk (a module-serialization contract, not a value).
#include <platphorm/flag_registry.h>     // FlagOverride: the opt-in pointer warnings
#include <transphorm/ir_core.h>          // IR / Function::typeOf: the cast result's class
#include <transphorm/module_loader.h>
#include <transphorm/op_registry.h>      // renderInstr
#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <filesystem>
#include <fstream>

// ===========================================================================
// Error Cases
// ===========================================================================

TEST_CASE("operator[] - wrong index type is error", "[operators][subscript][error]") {
    Runtime rt;
    // Use bool index where int is expected - should fail type check
    auto result = rt.run(R"(
struct Vec2 { int x; int y; };
operator [] (Vec2 v, int i) -> int* {
    if (i == 0) { return &v.x; }
    return &v.y;
}
function main() -> int {
    Vec2 v = Vec2{1, 2};
    bool b = true;
    return v[b];
}
)", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("Compound assignment - a float right side widens into a double once",
          "[operators][compound][float][regression][exec]") {
    // The right side is generated against the target's type, which already widens it; the
    // compound arithmetic then widened it again from its source type, so a float became a
    // double and was read once more as a float: `s += f` added the low half of the double,
    // 0 for 0.5f. Integers survived only because a second widening of an XMM value they
    // never matched was a no-op.
    Runtime rt;
    auto result = rt.run(R"(
import array;
function main() -> int {
    const float f = 0.5f;
    float[] a = [0.25f, 4.0f];
    double s = 1.0;
    s += f;                    // 1.5
    s -= a[0];                 // 1.25
    s *= a[1];                 // 5
    s /= f;                    // 10
    double[] v = [1.0, 2.0];
    for v : d { d += f; }      // through the auto-deref binding: 1.5, 2.5
    i32 n = -3;
    u32 m = 4000000000;
    double w = 0.0;
    w += n;
    w += m;                    // integers still widen from their own type
    int bad = 0;
    if (s != 10.0) { bad += 1; }
    if (v[0] != 1.5 || v[1] != 2.5) { bad += 10; }
    if (w != 3999999997.0) { bad += 100; }
    return bad;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

TEST_CASE("#operator - using undefined custom op is error", "[operators][custom-op][error]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    return 1 $$ 2;
}
)", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("#operator - filled fixity slot still conflicts",
          "[operators][custom-op][fixity-merge]") {
    // Same lexeme + same fixity from two registrations should still
    // be a conflict (i.e., the merge only fires for EMPTY slots).
    // This guards against the merge being too permissive.
    Runtime rt;
    auto result = rt.run(R"(
        #operator "@@", infix, 5, left
        #operator "@@", infix, 7, left
        operator @@ (int a, int b) -> int { return a + b; }
        function main() -> int { return 1 @@ 2; }
    )", g_testOptLevel);
    // Expect a compile-time conflict diagnostic; main never runs.
    REQUIRE(!result.has_value());
}

TEST_CASE("Operator fixity round-trips through pmod (ambiguous prefix/postfix lexeme)",
          "[operators][fixity][pmod]") {
    // Fixity is stored in FunctionFlags. A pmod loader inferring it from
    // param count + operator-syntax precedence:
    //   - 2 params -> INFIX
    //   - 1 param + postfix precedence set -> POSTFIX, else PREFIX
    // would, for ambiguous lexemes (`!`, `++`, `--`) where both prefix and
    // postfix precedences are set, always pick POSTFIX -- wrong for the
    // user-defined prefix `!T` form, so prefix call sites in the consumer
    // could not find a matching overload.
    //
    // This test defines a prefix `operator !(Token t) -> int` in a
    // library module, imports it, and uses the prefix form across the
    // module boundary. Without fixity storage, this would silently
    // re-register as POSTFIX and the call site would fail to resolve.
    Runtime rt;
    std::string tempDir = testTempDir().string();
    std::string moduleSrc = tempDir + "/test_op_fixity_lib.phorm";
    {
        std::ofstream f(moduleSrc);
        f << R"(
            export struct Token { int v; }
            export operator !(Token t) -> int { return t.v + 1; }
        )";
    }
    rt.addModuleSearchPath(tempDir);
    ModuleLoader::clear();
    auto result = rt.run(R"(
        import test_op_fixity_lib;
        function main() -> int {
            Token t; t.v = 41;
            return !t;   // prefix form — expects 42
        }
    )", g_testOptLevel);
    std::filesystem::remove(moduleSrc);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Operator fixity - a postfix ! does not answer a prefix use",
          "[operators][fixity][error]") {
    // `!` is the one lexeme declared on BOTH sides -- prefix is logical NOT,
    // postfix is error propagation -- so the side a declaration claims must be
    // compared against the side a use is written on. Two separate gaps would
    // make a mismatch invisible:
    //
    //   - a one-operand declaration with NO WAY to say which side it binds, and a
    //     tiebreak picking PREFIX whenever the lexeme allows it -- registering
    //     every propagation operator in the standard modules as prefix;
    //   - resolution consulting fixity only in its scored step, because the exact
    //     and generic steps match on mangled name and argument types, neither of
    //     which carries position.
    //
    // The two cancel out. What they cancel INTO is the dangerous part:
    // `!someResult`, which reads as "did it fail", resolves to the propagation
    // operator and means "unwrap it, or return its error from the enclosing
    // function" -- a compile error where that function returns void, and SILENT
    // where it returns a Result, inverting the test.
    Runtime rt;

    // THE NEGATIVE: a prefix use must not reach the postfix operator. It falls
    // through to the builtin `!`, which wants a bool.
    auto wrongSide = rt.run(R"(
        struct Box { int v; }
        operator postfix !(Box b) -> int { return b.v; }
        function main() -> int {
            Box b; b.v = 7;
            return !b;
        }
    )", g_testOptLevel);
    REQUIRE_FALSE(wrongSide.has_value());

    // THE POSITIVE, and it is not decoration: without it the case above would pass
    // just as well if `operator postfix` failed to parse, or registered nothing at
    // all. The same declaration must still answer the side it claimed.
    Runtime rt2;
    auto rightSide = rt2.run(R"(
        struct Box { int v; }
        operator postfix !(Box b) -> int { return b.v; }
        function main() -> int {
            Box b; b.v = 7;
            return b!;
        }
    )", g_testOptLevel);
    REQUIRE(rightSide.has_value());
    REQUIRE(*rightSide == 7);
}

TEST_CASE("Operator fixity - a GENERIC postfix ! does not answer a prefix use",
          "[operators][fixity][error]") {
    // THE CASE THE MANGLED NAME CANNOT CATCH, which is why the resolution filter
    // is needed even though the name carries the side.
    //
    // A non-generic operator is found by exact mangled name, and that name includes
    // the side -- a prefix query literally cannot spell a postfix definition. A
    // GENERIC one is not: the specialization step looks its template up by lexeme
    // and argument types, neither of which says which side, and only then mints a
    // specialization. So the two mechanisms cover different steps, and this case is
    // the one that fails if the filter is removed.
    Runtime rt;
    auto wrongSide = rt.run(R"(
        struct Box { int v; }
        enum<T> Wrap : u8 { none, some(T) };
        #inline operator<T> postfix ! (Wrap<T> w) -> T { return w.some; }
        function main() -> int {
            Wrap<int> w = Wrap<int>::some(7);
            return !w;
        }
    )", g_testOptLevel);
    REQUIRE_FALSE(wrongSide.has_value());

    // NOT EVEN MINTED. Rejecting the specialization after the fact would still
    // report its body's errors: a propagation body checked against an int-returning
    // caller says "#return_type resolves to non-enum type 'int'" at a line in the
    // template, ahead of the one real error, and the condition piles on "must be bool".
    Runtime rt3;
    auto notMinted = rt3.run(R"(
        enum<T> Wrap : u8 { none, some(T) };
        #inline operator<T> postfix ! (Wrap<T> w) -> T {
            if (w.tag == Wrap<T>::none) { #return #return_type::none; }
            return w.some;
        }
        function main() -> int {
            Wrap<int> w = Wrap<int>::some(7);
            if (!w) { return 1; }
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE_FALSE(notMinted.has_value());
    REQUIRE(rt3.diag.hasError("Unary ! requires bool"));
    CHECK_FALSE(rt3.diag.hasError("#return_type"));
    CHECK(rt3.diag.numErrors() == 1);

    Runtime rt2;
    auto rightSide = rt2.run(R"(
        enum<T> Wrap : u8 { none, some(T) };
        #inline operator<T> postfix ! (Wrap<T> w) -> T { return w.some; }
        function main() -> int {
            Wrap<int> w = Wrap<int>::some(7);
            return w!;
        }
    )", g_testOptLevel);
    REQUIRE(rightSide.has_value());
    REQUIRE(*rightSide == 7);
}

TEST_CASE("Operator fixity - a side on a binary operator is refused",
          "[operators][fixity][error]") {
    // A misunderstanding rather than a harmless extra word: the writer expected
    // something the declaration cannot express, and accepting it silently would
    // leave them believing it did.
    Runtime rt;
    auto result = rt.run(R"(
        struct Box { int v; }
        operator prefix +(Box a, Box b) -> int { return a.v + b.v; }
        function main() -> int { return 0; }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

// ===========================================================================
// C-aligned shift-width + literal-magnitude rules
// ===========================================================================
// A shift's width is the LEFT operand's type (consuming context does not
// flow in), and a CONSTANT count outside [0, width) is a compile ERROR --
// C calls the oversized case UB and warns; Phorm rejects it outright. The
// runtime (masked-count) semantics live in
// scripts/selftests/unsigned_overflow_selftest.phorm section 9.

TEST_CASE("Shift - constant count >= int width is a compile error",
          "[operators][shift][error]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    int x = 1 << 40;
    return x;
}
)", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("Shift - int-typed shift in a size_t expression still errors on count 40",
          "[operators][shift][error]") {
    // `f | (1 << 40)`: the OR's size_t context does NOT reach inside the
    // shift subexpression (C rule) -- the shift is int-typed, count 40 >= 32.
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    size_t f = 0;
    f = f | (1 << 40);
    return int(f);
}
)", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("Shift - negative constant count is a compile error",
          "[operators][shift][error]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    int x = 1 << -1;
    return x;
}
)", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

// `x >> 3` of a negative int loaded from memory: the 32-bit `sar` reads the low 32 bits.
// A load feeding only 32-bit ops is a plain zero-extending `mov`, so the slot's upper
// half is zero; an interpreter shifting all 64 bits gives 536870849 for -500 >> 3.
TEST_CASE("Shift - arithmetic right shift of a loaded negative int", "[operators][shift]") {
    Runtime rt;
    auto result = rt.run(R"(
import std;
function main() -> int {
    int* a = alloc(4 * 8);
    for 0..8 : k { a[k] = int(k) * 7 - 500; }
    int bad = 0;
    for 0..8 : k {
        int x = a[k];
        int floorDiv = x / 8 - (x % 8 != 0 ? 1 : 0);
        if ((x >> 3) != floorDiv) { bad += 1; }
    }
    free(a);
    return bad;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("Shift - 64-bit operand takes counts up to 63",
          "[operators][shift]") {
    // Positive control: widening the BASE (C's `1ULL << 40` shape) makes the
    // count legal, and the decl-context polymorphic literal form is a 64-bit
    // shift too.
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    u64 one = 1;
    u64 a = one << 40;
    size_t b = 1 << 40;
    return (a == b && a == 1099511627776) ? 42 : 0;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Shift - the count's type does not widen the shift", "[operators][shift][error]") {
    // Were any of the three an i64, its int would be refused as a narrowing.
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    int v = 3;
    i64 n = 4;
    size_t m = 1;
    int a = v << n;
    int b = 1 << n;
    int c = a >> m;
    return a + b + c;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 48 + 16 + 24);
}

TEST_CASE("Literal - magnitude typing keeps >32-bit literals exact",
          "[operators][literal]") {
    // C's rule: a literal gets the first of {int, i64, u64} that fits it.
    // With every literal `int`, the comparison canonicalization would truncate
    // 1099511627776 to its low 32 bits.
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    size_t g = 1099511627776;
    u64 m = 0xFFFFFFFFFFFFFFFF;
    return (g == 1099511627776 && (m >> 63) == 1) ? 42 : 0;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Literal - value that does not fit the target type is a compile error",
          "[operators][literal][error]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    int x = 1099511627776;
    return x;
}
)", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

// A cast's result is a value of the TARGET type, so its register class is the target's: `u8(c)` of
// a char is an unsigned byte, zero-extended by its MOVZX. With the char's signed class instead, a
// spill around a clobber reloaded it with MOVSX, and every byte from 128 up came back negative
// (regex's OnePass `find` skipped the Cyrillic match its table index read past).
TEST_CASE("Operators: a narrowing or sign-changing cast's result has the target type's register class",
          "[operators][cast]") {
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
#noinline function to_u8(char c) -> int { u8 b = u8(c); return int(b); }
#noinline function to_i8(u8 b) -> int { i8 s = i8(b); return int(s); }
function main() -> int { return to_u8(char(65)) + to_i8(u8(1)) - 66; }
)");
    REQUIRE(ir);
    size_t casts = 0;
    for (auto& f : ir->functions) {
        const bool toU8 = f->name == ISYM("to_u8@char"), toI8 = f->name == ISYM("to_i8@u8");
        if (!toU8 && !toI8) continue;
        for (auto& b : f->blocks)
            for (const Instruction& in : b->instructions) {
                // The cast into a fresh value. `int(b)` widens into one too (as an implicit widening
                // does), but its result is wider than the byte it reads; a cast's is the byte.
                if (in.op != Op::MOVX_RR || in.size != 1 || in.rd == in.rs1) continue;
                const Function::VRegType t = f->typeOf(in.rd);
                if (t.known && t.bytes > in.size) continue;
                ++casts;
                INFO(f->name.c_str() << ": " << renderInstr(in));
                CHECK(t.known);
                CHECK(t.bytes == 1);
                CHECK(t.isSigned == toI8);
            }
    }
    CHECK(casts == 2);
}

// A float or double outside an integer's range, or a NaN, converts to that integer's indefinite
// value (its most negative), as every x86 cvt / cvtt does -- the JIT's answer. The interpreter
// must not convert with a C++ cast, undefined there (and on MSVC a double past i32 truncates
// through an i64, giving its low bits). Each bit of the result one conversion that missed.
TEST_CASE("Operators: a float or double past an integer's range converts to its indefinite value, as x86 does",
          "[operators][cast]") {
    Runtime rt;
    auto result = rt.run(R"(
#noinline function i32f(float x) -> i32 { return i32(x); }
#noinline function i32d(double x) -> i32 { return i32(x); }
#noinline function i64f(float x) -> i64 { return i64(x); }
#noinline function i64d(double x) -> i64 { return i64(x); }
#noinline function nanOf(double z) -> double { return z / z; }
function main() -> int {
    const i32 min32 = i32(-2147483647) - i32(1);
    const i64 min64 = i64(-9223372036854775807) - i64(1);
    const double nan = nanOf(0.0);
    int bad = 0;
    if (i32f(3.0e9f) != min32) bad += 1;
    if (i32d(-3.0e9) != min32) bad += 2;
    if (i32d(nan) != min32) bad += 4;
    if (i32f(float(nan)) != min32) bad += 8;
    if (i64d(1.0e19) != min64) bad += 16;
    if (i64f(float(nan)) != min64) bad += 32;
    if (i32d(2147483647.0) != i32(2147483647)) bad += 64;
    if (i32d(-2147483648.9) != min32) bad += 128;
    if (i64d(-9.0e18) != i64(-9000000000000000000)) bad += 256;
    return bad;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("Literal - explicit narrowing cast of unfitting literal truncates",
          "[operators][literal]") {
    // u8(1001) is the sanctioned truncation request (websocket close-code
    // idiom: low byte of 1001 == 233). Only implicit adaptation errors.
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    u8 lo = u8(1001);
    return (lo == u8(233)) ? 1 : 0;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 1);
}

// `p = v` through a `T*` auto-derefs only when v is exactly T: a value that widens to T
// (`u16* p; p = some_u8`) must not fall through to a pointer-vs-value comparison and be refused
// as "Cannot assign 'u8' to 'u16*'". It converts as an assignment to a T would --
// widening (sign-extending a signed source), and refusing a narrowing with the cast hint.
TEST_CASE("Operators: assigning through a pointer widens as an assignment to its pointee does",
          "[operators][assign]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    u16 a = 0;
    u16* p = &a;
    u8 x = 200;
    p = x;
    i32 s = 0;
    i32* q = &s;
    i8 m = -5;
    q = m;
    i64 big = 0;
    i64* r = &big;
    r = a;
    if (a != 200) { return 1; }
    if (s != -5) { return 2; }
    if (big != 200) { return 3; }
    return 0;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
    Runtime narrowing;
    auto refused = narrowing.run(R"(
function main() -> int {
    u8 a = 0;
    u8* p = &a;
    u16 x = 300;
    p = x;
    return 0;
}
)", g_testOptLevel);
    REQUIRE_FALSE(refused.has_value());
}

// `p = q` between two pointers reads through BOTH, whatever they point to: the value q points at
// is assigned to the value p points at, under the rules of an assignment to that value, and p
// keeps pointing where it did. Only `=@` rebinds. `u8*` converting to any `T*` used to slip past
// the read-through (whose rule asked for the same pointee on both sides), so `p = alloc(...)`
// silently rebound while `p = q` of the same type copied, and a null pointer field given `=`
// from an exact `T*` crashed. The same rule refused `int* = const int*` (a valid copy of an int)
// as "Cannot assign 'const int*' to 'int*'".
TEST_CASE("Operators: '=' between two pointers reads through both, whatever they point to",
          "[operators][assign]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    u16 a = 1;
    u8 b = 200;
    u16* p = &a;
    u8* q = &b;
    p = q;
    if (a != 200) { return 1; }
    if (!(p ==@ &a)) { return 2; }
    int c = 1;
    int d = 5;
    int* r = &c;
    const int* s = &d;
    r = s;
    if (c != 5) { return 3; }
    if (!(r ==@ &c)) { return 4; }
    return 0;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
    CHECK(rt.diag.hasWarning("Likely typo: '=' against pointer lvalue auto-derefs"));

    const char* refused[] = {
        "struct S { int v; }\n"
        "function main() -> int { S a; S* p = &a; u8* raw = alloc(16); p = raw; free(raw); return 0; }\n",
        "struct S { int v; }\n"
        "function main() -> int { S a; u8 b = 0; u8* p = &b; S* q = &a; p = q; return 0; }\n",
    };
    for (const char* src : refused) {
        INFO(src);
        Runtime bad;
        CHECK_FALSE(bad.run(src, g_testOptLevel).has_value());
        CHECK(bad.diag.hasError("Use '=@' to rebind the pointer"));
    }

    Runtime narrowing;
    CHECK_FALSE(narrowing.run(
        "function main() -> int { int a = 0; i64 b = 1; int* p = &a; i64* q = &b; p = q; return 0; }\n",
        g_testOptLevel).has_value());
    CHECK(narrowing.diag.hasError("Cannot implicitly narrow 'i64' to 'int'"));

    Runtime toNull;
    CHECK_FALSE(toNull.run(
        "struct S { int v; }\n"
        "function main() -> int { S a; S* p = &a; p = null; return 0; }\n",
        g_testOptLevel).has_value());
    CHECK(toNull.diag.hasError("Use '=@ null'"));

    Runtime rebind;
    auto rebound = rebind.run(R"(
struct S { int v; }
struct B { S* p; }
function main() -> int {
    B b;
    b.p =@ alloc(sizeof<S>());
    b.p.v = 3;
    int v = b.p.v;
    free(b.p);
    b.p =@ null;
    return v;
}
)", g_testOptLevel);
    REQUIRE(rebound.has_value());
    CHECK(*rebound == 3);
    CHECK_FALSE(rebind.diag.hasWarnings());
}

// `++p` / `p--` on a `T*` step the value it points at, as `p += 1` does; `++@p` steps the
// pointer. Were the plain form to step the pointer variable by one byte, a callee counting
// through a `size_t*` would leave the caller's count at 0 (run_selftests' failure tally,
// passing a timed-out test).
TEST_CASE("Operators: ++ and -- through a pointer step the value it points at",
          "[operators][incdec]") {
    Runtime rt;
    auto result = rt.run(R"(
function bump(size_t* n) -> void { ++n; }
function bump_post(size_t* n) -> void { n++; }
function drop(int* n) -> int { return --n; }
function drop_post(int* n) -> int { return n--; }
function halve_up(double* d) -> void { ++d; }
function main() -> int {
    size_t a = 0;
    bump(&a);
    bump_post(&a);
    int b = 5;
    int pre = drop(&b);
    int post = drop_post(&b);
    double d = 0.5;
    halve_up(&d);
    int<2> xs;
    xs[0] = 10;
    xs[1] = 20;
    int* p = &xs[0];
    ++@p;
    if (a != 2) { return 1; }
    if (b != 3 || pre != 4 || post != 4) { return 2; }
    if (d != 1.5) { return 3; }
    if (*p != 20) { return 4; }
    return 0;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

// An integer comparison of two different types compares at their promoted type (C's
// integer promotion: a u8 against an int compares as int), never at the left operand's.
// Each pair in both orders, a register and a literal right-hand side, values at and past
// each narrow type's edges; the reference widens both sides to i64 explicitly. A narrow
// value computed by an op sits zero-extended in its register, so `t` is computed too.
TEST_CASE("Operators: a mixed-width integer comparison compares at the promoted type",
          "[operators][comparison]") {
    Runtime rt;
    auto result = rt.run(R"(
import std;
function<A, B> six(A a, B b) -> int {
    i64 x = i64(a);
    i64 y = i64(b);
    int bad = 0;
    if ((a < b) != (x < y)) { bad += 1; }
    if ((a <= b) != (x <= y)) { bad += 1; }
    if ((a > b) != (x > y)) { bad += 1; }
    if ((a >= b) != (x >= y)) { bad += 1; }
    if ((a == b) != (x == y)) { bad += 1; }
    if ((a != b) != (x != y)) { bad += 1; }
    if ((b < a) != (y < x)) { bad += 1; }
    if ((b > a) != (y > x)) { bad += 1; }
    if ((b == a) != (y == x)) { bad += 1; }
    return bad;
}
#noinline function lits_u8(u8 a) -> int {
    i64 x = i64(a);
    int bad = 0;
    if ((a > -1) != (x > -1)) { bad += 1; }
    if ((a == 261) != (x == 261)) { bad += 1; }
    if ((a < 300) != (x < 300)) { bad += 1; }
    if ((a >= -200) != (x >= -200)) { bad += 1; }
    return bad;
}
#noinline function lits_i8(i8 a) -> int {
    i64 x = i64(a);
    int bad = 0;
    if ((a > -200) != (x > -200)) { bad += 1; }
    if ((a < 200) != (x < 200)) { bad += 1; }
    if ((a == 251) != (x == 251)) { bad += 1; }
    return bad;
}
#noinline function computed(int k) -> int {
    int t = k - 6;
    u8 b = u8(5);
    return (b > t ? 0 : 1) + (b >= t ? 0 : 1) + (b != t ? 0 : 1);
}
// A u32 against an int compares as u32 (one width: unsigned wins), not as int.
#noinline function u32_max(u32 m, int one) -> int {
    int bad = 0;
    if (!(m > 1)) { bad += 1; }
    if (!(1 < m)) { bad += 1; }
    if (!(m >= 2)) { bad += 1; }
    if (!(m > one)) { bad += 1; }
    if (!(one < m)) { bad += 1; }
    if (m == 1) { bad += 1; }
    bool gt = m > one;
    if (!gt) { bad += 1; }
    return bad;
}
function main() -> int {
    i64<14> vals = [-40000, -200, -129, -128, -5, -1, 0, 1, 5, 127, 128, 255, 256, 70000];
    int bad = 0;
    for 0..14 : i {
        i64 v = vals[i];
        for 0..14 : j {
            i64 w = vals[j];
            bool u8v = v >= 0 && v <= 255;
            bool i8v = v >= -128 && v <= 127;
            bool u16v = v >= 0 && v <= 65535;
            bool i16v = v >= -32768 && v <= 32767;
            int wi = int(w);
            if (u8v) { bad += six(u8(v), wi) + six(u8(v), w) + six(u8(v), i8(w)); }
            if (i8v) { bad += six(i8(v), wi) + six(i8(v), w); }
            if (u16v) { bad += six(u16(v), wi) + six(u16(v), w); }
            if (i16v) { bad += six(i16(v), wi) + six(i16(v), w); }
            if (v >= 0) { bad += six(u32(v), w); }
            bad += six(int(v), w);
        }
        if (v >= 0 && v <= 255) { bad += lits_u8(u8(v)); }
        if (v >= -128 && v <= 127) { bad += lits_i8(i8(v)); }
    }
    return bad + computed(5) + u32_max(u32(4294967295), 1);
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

// Built-in comparisons: numeric types, a PLAIN enum (all six, by declaration order)
// and a function pointer (== and != only). Everything else needs a user operator:
// accepting any comparison between two values of one type and comparing their
// registers -- an ADDRESS for a struct over 8 bytes or a buffer, raw bytes for a
// small struct -- would be silently wrong.
TEST_CASE("Operators: a plain enum orders by declaration; a function pointer compares by identity",
          "[operators][comparison]") {
    Runtime rt;
    auto result = rt.run(R"(
enum D : u8 { allow, ask, deny };
function f(int x) -> int { return x; }
function g(int x) -> int { return x + 1; }
function main() -> int {
    D a = D::deny;
    D b = D::ask;
    function_ptr(int) -> int p = f;
    function_ptr(int) -> int q = g;
    int r = 0;
    if (a > b && a >= b && b < a && b <= a && a != b && !(a == b)) { r += 1; }
    if (p == p && p != q && !(p == q)) { r += 10; }
    return r;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 11);
}

// The built-in comparisons of a payload-free enum are the language's; a user operator
// with the same signature is refused, and the error names the built-in, not a duplicate.
// A payload enum has no built-in comparisons, so its user operator is ordinary.
TEST_CASE("Operators: a plain enum's built-in comparison cannot be redefined",
          "[operators][comparison]") {
    {
        Runtime rt;
        auto result = rt.run(R"(
enum D : u8 { allow, ask, deny };
operator < (D a, D b) -> bool { return false; }
function main() -> int { return (D::allow < D::deny) ? 1 : 0; }
)", g_testOptLevel);
        CHECK_FALSE(result.has_value());
        CHECK(rt.diag.hasError("is a built-in operator and cannot be redefined"));
        CHECK(rt.diag.hasError("compares by declaration order"));
        CHECK_FALSE(rt.diag.hasError("Duplicate definition"));
    }
    {
        Runtime rt;
        auto result = rt.run(R"(
enum E { empty, num(int) };
operator == (E a, E b) -> bool { return a.tag == b.tag; }
function main() -> int { return (E::num(1) == E::num(2)) ? 1 : 0; }
)", g_testOptLevel);
        REQUIRE(result.has_value());
        CHECK(*result == 1);
    }
}

// The built-in overloads are BUILTIN's, so a redefinition in a script never met the own-module
// duplicate check: it was accepted, and only a use failed, as an ambiguity between the two. A new
// operator on the same primitive types is not a redefinition.
TEST_CASE("Operators: a built-in operator on primitives cannot be redefined", "[operators]") {
    {
        Runtime rt;
        auto result = rt.run(R"(
operator + (int a, int b) -> int { return 0; }
function main() -> int { return 0; }
)", g_testOptLevel);
        CHECK_FALSE(result.has_value());
        CHECK(rt.diag.hasError("'+(int, int) -> int' is a built-in operator and cannot be redefined"));
    }
    {
        Runtime rt;
        auto result = rt.run(R"(
#operator "**", infix, 21, right;
operator ** (int a, int b) -> int { int r = 1; for 0..b : i { r *= a; } return r; }
function main() -> int { return 2 ** 3 ** 2; }
)", g_testOptLevel);
        REQUIRE(result.has_value());
        CHECK(*result == 512);
    }
}

// Unary `+` is registered as a prefix operator and was refused as unknown. A number only.
TEST_CASE("Operators: unary + on a number is the number, and refused on anything else", "[operators]") {
    {
        Runtime rt;
        auto result = rt.run(R"(
function main() -> int { int x = 5; double d = +1.5; return +x + int(d); }
)", g_testOptLevel);
        REQUIRE(result.has_value());
        CHECK(*result == 6);
    }
    {
        Runtime rt;
        auto result = rt.run(R"(
function main() -> int { bool b = true; bool c = +b; return 0; }
)", g_testOptLevel);
        CHECK_FALSE(result.has_value());
        CHECK(rt.diag.hasError("Unary + requires numeric type"));
    }
}

// A string literal where an index is wanted reads as its first character (`arr["i"]` is
// arr[105]), unchecked: warned as a call argument or an initializer is, through a user
// `operator []` and through built-in buffer indexing alike.
TEST_CASE("Operators: a string literal index is warned", "[operators][index]") {
    Runtime rt;
    auto result = rt.run(R"(
import array_min;
function main() -> int {
    Array<int> arr;
    push(arr, 1);
    int<200> b;
    int v = 0;
    if (len(arr) > 5) { v = arr["index"] + b["i"]; }
    return v;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(rt.diag.count() == 2);
    CHECK(rt.diag.hasWarning("a string literal given for a value of type 'size_t' reads as its first character, 'i'"));
}

// A value operator on two pointers reads the pointees. The warning names that for every
// such operator, offers the `@` form only where one takes two pointers (a comparison:
// `+@` takes a pointer and an integer), and says outright that `+` does not join two
// `char*` strings: `"a" + "b"` adds the two first characters.
TEST_CASE("Operators: a value operator on two pointers is warned with its real meaning",
          "[operators][warnings]") {
    const FlagOverride warned("warn-pointer-ops", "1");
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    char* a = "x";
    char* b = "y";
    char c = a + b;
    if (a == b) { return 1; }
    return c == char(int('x') + int('y')) ? 0 : 1;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
    CHECK(rt.diag.hasWarning("Using value operator '+' with two pointers ('char*' and 'char*') "
                             "operates on the values they point to, not on the pointers. Use explicit "
                             "dereference (e.g., '*p + *q') to suppress this warning. '+' does not join "
                             "two 'char*' strings: build a string, e.g. string(a) + b."));
    CHECK(rt.diag.hasWarning("Using value operator '==' with two pointers ('char*' and 'char*') "
                             "operates on the values they point to, not on the pointers. Use '==@' to "
                             "compare the pointer addresses, or use explicit dereference (e.g., "
                             "'*p == *q') to suppress this warning."));
}

// Indexing a pointer to a struct with an `operator []` indexes what it points to, where a
// pointer's `[]` is `*(p +@ i)`: warned under warn-pointer-index, unless the dereference is
// written.
TEST_CASE("Operators: indexing a pointer to an indexable struct is warned when asked",
          "[operators][warnings]") {
    const FlagOverride warned("warn-pointer-index", "1");
    Runtime rt;
    auto result = rt.run(R"(
import array;
function first(int[]* xs) -> int { return xs[0]; }
function main() -> int {
    int[] v = [4, 5];
    return first(&v) == 4 ? 0 : 1;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
    CHECK(rt.diag.hasWarning("Indexing 'Array<int>*' indexes the 'Array<int>' it points to with its "
                             "operator [], not the pointer (as a pointer's '[]' would, '*(p +@ i)'). Write "
                             "'(*p)[i]' to say so."));

    Runtime written;
    auto deref = written.run(R"(
import array;
function second(int[]* xs) -> int { return (*xs)[1]; }
function main() -> int {
    int[] v = [4, 5];
    return second(&v) == 5 ? 0 : 1;
}
)", g_testOptLevel);
    REQUIRE(deref.has_value());
    CHECK(*deref == 0);
    CHECK(!written.diag.hasWarning("Indexing '"));
}

// Both are opt-in: the natural code indexes through such pointers, and compares and adds what
// two pointers point to.
TEST_CASE("Operators: the pointer warnings are off by default", "[operators][warnings]") {
    Runtime rt;
    auto result = rt.run(R"(
import array;
function first(int[]* xs) -> int { return xs[0]; }
function main() -> int {
    int[] v = [4, 5];
    int a = 4;
    int b = 4;
    int* p = &a;
    int* q = &b;
    return first(&v) == 4 && p == q ? 0 : 1;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
    CHECK(!rt.diag.hasWarning("Indexing '"));
    CHECK(!rt.diag.hasWarning("with two pointers"));
}

TEST_CASE("Operators: comparing aggregates without a user operator does not compile",
          "[operators][comparison]") {
    const char* shapes[] = {
        "struct S3 { int a; int b; int c; }\n"
        "function main() -> int { S3 x; S3 y; return (x == y) ? 1 : 0; }\n",
        "struct S2 { int a; int b; }\n"
        "function main() -> int { S2 x; S2 y; return (x == y) ? 1 : 0; }\n",
        "struct S3 { int a; int b; int c; }\n"
        "function main() -> int { S3 x; S3 y; return (x < y) ? 1 : 0; }\n",
        "function main() -> int { u8<4> a; u8<4> b; return (a == b) ? 1 : 0; }\n",
        "function main() -> int { u8<16> a; u8<16> b; return (a != b) ? 1 : 0; }\n",
        "enum E { empty, num(int) }\n"
        "function main() -> int { E a = E::num(1); E b = E::num(1); return (a == b) ? 1 : 0; }\n",
        "function f(int x) -> int { return x; }\n"
        "function main() -> int { function_ptr(int) -> int p = f; return (p < p) ? 1 : 0; }\n",
    };
    for (const char* src : shapes) {
        INFO(src);
        Runtime rt;
        auto result = rt.run(src, g_testOptLevel);
        CHECK_FALSE(result.has_value());
    }
}

// A `#return` past a function's NRVO local. The local's only
// `return` gives it the return slot, and the `#return` -- in an #inline body, so the NRVO analysis
// never saw it -- built its value there over the local, which leaked. The local is now destroyed
// first, its value read before that where the `#return` reads it, and not touched when it is not
// yet declared. Each program runs under the allocation tracker: a leak or a double drop fails it.
TEST_CASE("Operators: a #return past an NRVO local drops the local", "[operators][inline][leak]") {
    SECTION("an #inline body's #return over the function's NRVO local") {
        requireRunsCleanNoLeak(R"(
            import string;
            import result;
            #inline function bail() -> void { #return #return_type::error("bailed"); }
            #noinline function f() -> bool! {
                bool! m = bool!::error(string("the first error, a string long enough to live on the heap"));
                bail();
                return m;
            }
            function main() -> int {
                bool! r = f();
                return r.tag == bool!::error && r.error == "bailed" ? 0 : 1;
            }
        )", 0);
    }
    SECTION("`!` on the NRVO local itself: its error read before it is dropped") {
        requireRunsCleanNoLeak(R"(
            import string;
            import result;
            #noinline function f(int x) -> bool! {
                bool! m = x > 0 ? bool!::error(string("the local's own error, long enough to live on the heap"))
                                : bool!::ok(true);
                bool ok = m!;
                return m;
            }
            function main() -> int {
                bool! r = f(1);
                return r.tag == bool!::error && r.error == "the local's own error, long enough to live on the heap" ? 0 : 1;
            }
        )", 0);
    }
    SECTION("a #return before the NRVO local is declared drops nothing") {
        requireRunsCleanNoLeak(R"(
            import string;
            import result;
            #inline function bail() -> void { #return #return_type::error("bailed early, before the local"); }
            #noinline function f(int x) -> bool! {
                if (x > 0) { bail(); }
                bool! m = bool!::error(string("the local, made after the #return, long enough for the heap"));
                return m;
            }
            function main() -> int {
                bool! a = f(1);
                bool! b = f(0);
                return a.error == "bailed early, before the local" && b.tag == bool!::error ? 0 : 1;
            }
        )", 0);
    }
    SECTION("the function inlined into its caller: the expansion's NRVO local") {
        requireRunsCleanNoLeak(R"(
            import string;
            import result;
            #inline function bail() -> void { #return #return_type::error("bailed"); }
            function inner(int x) -> bool! {
                if (x > 0) { return bool!::error(string("inner's error, a string long enough to live on the heap")); }
                return bool!::ok(true);
            }
            function outer(int x) -> bool! {
                const bool! m = inner(x);
                if (m.tag != bool!::ok) { bail(); }
                return m;
            }
            function main() -> int {
                const bool! r = outer(1);
                return r.tag == bool!::error && r.error == "bailed" ? 0 : 1;
            }
        )", 0);
    }
    SECTION("many #returns past the local share their temporary, each path dropping it once") {
        requireRunsCleanNoLeak(R"(
            import string;
            import result;
            #inline function bail_if(bool b, int i) -> void {
                if (b) { #return #return_type::error(`bailed at {i}, a message long enough to live on the heap`); }
            }
            #noinline function f(int at) -> bool! {
                bool! m = bool!::error(string("the local, a string long enough to live on the heap"));
                bail_if(at == 1, 1); bail_if(at == 2, 2); bail_if(at == 3, 3); bail_if(at == 4, 4);
                bail_if(at == 5, 5); bail_if(at == 6, 6); bail_if(at == 7, 7); bail_if(at == 8, 8);
                return m;
            }
            function main() -> int {
                int bad = 0;
                for 0..10 : i {
                    bool! r = f(int(i));
                    const bool want = i >= 1 && i <= 8;
                    if (want && r.error != `bailed at {i}, a message long enough to live on the heap`) { ++bad; }
                    if (!want && r.error != "the local, a string long enough to live on the heap") { ++bad; }
                }
                return bad;
            }
        )", 0);
    }
}
