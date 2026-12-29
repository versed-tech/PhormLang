// Integer literal spellings: a leading 0 makes a literal octal, as in C. Because that
// silently changes a number for anyone who did not mean it, a literal whose octal and
// decimal readings differ warns, and a digit 8 or 9 after the leading 0 is an error
// (a base-0 parse stops there: `09` would compile to 0 and `0778` to 63).

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <iterator>
#include <string>

TEST_CASE("Int literal - leading 0 is octal, and warns", "[literals][octal]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    return 010 + 0100;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 72);
    REQUIRE(rt.diag.hasWarning("'010' is an octal literal with value 8"));
    REQUIRE(rt.diag.hasWarning("'0100' is an octal literal with value 64"));
    REQUIRE(rt.diag.count() == 2);
}

TEST_CASE("Int literal - an octal literal warns once through a speculative parse",
          "[literals][octal]") {
    // `a < 010` opens the explicit-generic-argument trial and `[011, ...]` the
    // buffer-literal trial. A trial that lexed the literal and then backtracked
    // without rewinding the diagnostics would warn twice.
    Runtime rt;
    auto result = rt.run(R"(
import std;
function main() -> int {
    int a = 5;
    int[] c = [011, 2];
    if (a < 010) { return c[0]; }
    return 0;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 9);
    REQUIRE(rt.diag.count() == 2);
}

TEST_CASE("Int literal - 00..07, 0 and hex read the same in both bases: no warning",
          "[literals][octal]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    return 007 + 00 + 0 + 0x10;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 23);
    REQUIRE(rt.diag.count() == 0);
}

TEST_CASE("Int literal - a digit 8 or 9 in an octal literal is an error", "[literals][octal]") {
    Runtime rt09;
    REQUIRE_FALSE(rt09.run(R"(
function main() -> int { return 09; }
)", g_testOptLevel).has_value());
    REQUIRE(rt09.diag.hasError("invalid digit '9' in octal literal '09'"));

    Runtime rt0778;
    REQUIRE_FALSE(rt0778.run(R"(
function main() -> int { return 0778; }
)", g_testOptLevel).has_value());
    REQUIRE(rt0778.diag.hasError("invalid digit '8' in octal literal '0778'"));
}

// `f < 1.5` with f a float compares in single precision when the double literal is exactly
// a float: widening a float is exact and keeps the order, so every compare must agree with
// the same compare on double(f), NaN, infinities and signed zeros included. A literal a float
// does not hold (0.1, 2^24 + 1, one past FLT_MAX) stays a double compare. Each literal is
// tried on the right and on the left, as a branch and as a value.
TEST_CASE("Float compare against a double literal - single precision, the same answer", "[literals][fp]") {
    // A literal no float holds is compared as its float neighbour on the side the operator needs, so
    // the values tested include those neighbours: 0.1's, 1e-8's, the least and the greatest float.
    const char* literals[] = {"1.5", "-2.75", "0.0", "-0.0", "0.1", "-0.1", "1.0e-8", "-1.0e-8", "1.0e-300", "-1.0e-300",
                              "3.4028235e38", "3.5e38", "-3.5e38", "16777217.0",
                              "1000000000000000000000000000000000000000000.0"};
    std::string src = "import std;\n";
    auto body = [&](const std::string& t, const std::string& lit, const std::string& fn) {
        src += "#noinline function " + fn + "(" + t + " x) -> int {\n    int m = 0;\n";
        const char* ops[] = {"<", "<=", ">", ">=", "==", "!="};
        for (int i = 0; i < 6; ++i) {
            const std::string bit = std::to_string(1 << i), bit2 = std::to_string(1 << (i + 6));
            src += "    if (x " + std::string(ops[i]) + " " + lit + ") { m |= " + bit + "; }\n";
            src += "    bool b" + std::to_string(i) + " = " + lit + " " + ops[i] + " x;\n";
            src += "    if (b" + std::to_string(i) + ") { m |= " + bit2 + "; }\n";
        }
        src += "    return m;\n}\n";
    };
    for (size_t k = 0; k < std::size(literals); ++k) {
        body("float", literals[k], "narrow" + std::to_string(k));
        body("double", literals[k], "wide" + std::to_string(k));
    }
    src += "function main() -> int {\n"
           "    float zero = float(0.0);\n"
           "    float[] xs;\n"
           "    push(xs, float(1.5)); push(xs, float(-2.75)); push(xs, float(0.1)); push(xs, zero);\n"
           "    push(xs, -zero); push(xs, zero / zero); push(xs, float(1.0) / zero);\n"
           "    push(xs, float(-1.0) / zero); push(xs, float(16777216.0)); push(xs, float(1.4999999));\n"
           "    const u32<10> near = [0x3DCCCCCC, 0x3DCCCCCD, 0x3DCCCCCE, 0x322BCC76, 0x322BCC77, 0x322BCC78, 1, 0x7F7FFFFF, 0x7F7FFFFE, 0x4B800001];\n"
           "    for near : b { push(xs, bit_cast<float>(*b)); push(xs, -bit_cast<float>(*b)); }\n"
           "    int bad = 0;\n"
           "    for 0..len(xs) : i {\n"
           "        float x = xs[i];\n";
    for (size_t k = 0; k < std::size(literals); ++k) {
        const std::string n = std::to_string(k);
        src += "        if (narrow" + n + "(x) != wide" + n + "(double(x))) { bad += 1; }\n";
    }
    src += "    }\n    return bad;\n}\n";
    Runtime rt;
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("Int literal - a leading 0 on a floating-point literal is decimal",
          "[literals][octal]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    double d = 09.5;
    return int(d * 2.0);
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 19);
    REQUIRE(rt.diag.count() == 0);
}

// A literal operand takes the other operand's type when that is at least int's width:
// `k + 3` on a u32 is a u32 (C's unsigned + int), not an int. With the (u32, u32) and
// (int, int) overloads tied it would come out int, so the sum widens with its sign, `/`
// divides signed and an index sign-extends. The wrong values differ from the right ones
// by 2^32, so each is returned from above bit 32 (`>> 16`), where they differ.
TEST_CASE("Int literal - a literal operand of a u32 is a u32", "[literals]") {
    Runtime rt;
    auto result = rt.run(R"(
function widened(u32 k) -> u64 { return u64(k + 3); }
function main() -> int {
    return int(widened(u32(0xFFFFFFF0)) >> 16);
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 65535);
}

TEST_CASE("Int literal - a u32 plus a literal divides unsigned", "[literals]") {
    Runtime rt;
    auto result = rt.run(R"(
function quarter(u32 k) -> u32 { return (k + 3) / 4; }
function main() -> int {
    return int(quarter(u32(0xFFFFFFF0)));
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 1073741820);
}

TEST_CASE("Int literal - a u32 index plus a literal is not sign-extended", "[literals]") {
    Runtime rt;
    auto result = rt.run(R"(
function offset(u8* base, u32 s) -> u64 { return u64(&base[s + 3] -@ base); }
function main() -> int {
    u8 b = 0;
    return int(offset(&b, u32(0x80000000)) >> 16);
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 32768);
}

// What the rule leaves alone: a narrower operand is still promoted to int (C's), and a
// literal its operand cannot hold keeps its own type.
TEST_CASE("Int literal - narrow operands and oversized literals keep their types", "[literals]") {
    Runtime rt;
    auto result = rt.run(R"(
function sum8(u8 b) -> int { return b + 100 > 300 ? 1 : 0; }
function sum32(int x) -> i64 { return x + 2147483648; }
function main() -> int {
    return (sum8(u8(250)) - 1) + int(sum32(1) - i64(2147483649));
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// Where the result goes does not change an INTEGER operation: with `i64 i`, the literal in
// `double d = i % 7` is an i64 (taking double from the declaration, `%` would have no
// overload), and so is the one in `double d = i + 2`, an integer sum converted once -- as a
// double sum it rounds differently above 2^53: i = 2^53 + 1 gives 2^53 + 4 as integers and
// 2^53 + 2 as doubles. The same through an assignment, and for a shift.
TEST_CASE("Int literal - a floating destination does not make an integer operand's literal floating", "[literals]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    i64 i = 10;
    double m = i % 7;
    double s = i << 1;
    double a = 0.0;
    a = i % 4;
    i64 big = 9007199254740993;
    double sum = big + 2;
    int bad = 0;
    if (m != 3.0) { bad += 1; }
    if (s != 20.0) { bad += 2; }
    if (a != 2.0) { bad += 4; }
    if (sum != 9007199254740996.0) { bad += 8; }
    return bad;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// The floating side of the rule: a literal beside a float operand is a float, signed or not,
// so `a * 0.5 - 6.0 + -1.5 * a` returned as a float is no narrowing. Were every literal there a
// double, the whole expression would be too and the return refused, where a lone
// `a * 0.5` takes float from the declared type.
TEST_CASE("Float literal - a literal operand of a float is a float, signed or not", "[literals][fp]") {
    Runtime rt;
    auto result = rt.run(R"(
function scaled(float a) -> float { return a * 0.5 - 6.0 + -1.5 * a; }
function main() -> int {
    return scaled(4.0) == -10.0 ? 0 : 1;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    REQUIRE(rt.diag.count() == 0);
}

// The same for arithmetic over literals alone: `y - (360.0 - 24.0)` on a float is a float, as
// `y - 336.0` is. The operand test took a single literal only, so the parenthesised sum was
// checked with no context, typed double, and the result refused as a narrowing (mma's world
// test, a pillar placed a body's width above the bottom edge); an integer sum passed only
// because integer literals resize later.
TEST_CASE("Float literal - arithmetic over literals beside a float is a float", "[literals][fp]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    float y = 400.0;
    float a = y - (360.0 - 24.0);
    float b = y * (2.0 + 1.0) / -(4.0 * 2.0);
    return a == 64.0 && b == -150.0 ? 0 : 1;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    REQUIRE(rt.diag.count() == 0);
}

// A comparison keeps the real number's answer: 0.1 rounded to a float is above 0.1, so a
// float holding it is not below 0.1 but is above it (IRGen compares in single precision
// only where the literal is exact, the test above).
TEST_CASE("Float literal - a comparison takes no float context", "[literals][fp]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    float x = 0.1;
    return (x < 0.1 ? 1 : 0) + (x > 0.1 ? 0 : 2);
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// A literal a float cannot hold is an error naming it, in a declaration and beside a float
// operand -- not a compiler death on `float y = 1e42;` ("stof argument out of range").
TEST_CASE("Float literal - one beyond a float's range is an error", "[literals][fp]") {
    for (const char* src : {"function main() -> int { float y = 1e42; return 0; }",
                            "function main() -> int { float a = 2.0; float b = a * -1e42; return 0; }"}) {
        Runtime rt;
        auto result = rt.run(src, g_testOptLevel);
        CHECK_FALSE(result.has_value());
        CHECK(rt.diag.count() >= 1);
    }
}

// Escapes: \xHH is one byte of any value (ill-formed UTF-8 on purpose), \u{H...} a Unicode
// scalar written as its UTF-8 bytes; both in char literals too, where \u{...} must be one
// byte. 0 when every byte is as written.
TEST_CASE("Escapes - hex and Unicode escapes give the bytes written", "[literals][escapes]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    char* s = "\x41\xff\u{430}\u{20AC}\u{1F600}";
    int<11> want = [0x41, 0xFF, 0xD0, 0xB0, 0xE2, 0x82, 0xAC, 0xF0, 0x9F, 0x98, 0x80];
    u8* b = u8*(s);
    int bad = 0;
    for 0..11 : i {
        if (int(b[i]) != want[i]) { ++bad; }
    }
    if (b[11] != 0) { ++bad; }
    char c = '\x7f';
    char d = '\u{41}';
    char e = '\xA0';
    return bad + (int(u8(c)) - 127) + (int(d) - 65) + (int(u8(e)) - 160);
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("Escapes - malformed hex and Unicode escapes are errors", "[literals][escapes]") {
    struct Case { const char* src; const char* message; };
    Case cases[] = {
        {R"(function main() -> int { char* s = "\x4g"; return 0; })", "takes exactly two hex digits"},
        {R"(function main() -> int { char* s = "\u41"; return 0; })", "takes its scalar in braces"},
        {R"(function main() -> int { char* s = "\u{}"; return 0; })", "takes 1 to 6 hex digits"},
        {R"(function main() -> int { char* s = "\u{1234567}"; return 0; })", "takes 1 to 6 hex digits"},
        {R"(function main() -> int { char* s = "\u{D800}"; return 0; })", "must be a Unicode scalar value"},
        {R"(function main() -> int { char* s = "\u{110000}"; return 0; })", "must be a Unicode scalar value"},
        {R"(function main() -> int { char c = '\u{430}'; return 0; })", "A character literal is one byte"},
        {R"(import string; function main() -> int { string s = `a\x4g`; return 0; })", "takes exactly two hex digits"},
        {R"(import string; function main() -> int { string s = `{1}\u41`; return 0; })", "takes its scalar in braces"},
        {R"(import string; function main() -> int { string s = `\x4`; return 0; })", "takes exactly two hex digits"},
        {R"(import string; function main() -> int { string s = `\u{}`; return 0; })", "takes 1 to 6 hex digits"},
        {R"(import string; function main() -> int { string s = `\u{41`; return 0; })", "takes 1 to 6 hex digits"},
        {R"(import string; function main() -> int { string s = `\u{4g}`; return 0; })", "takes 1 to 6 hex digits"},
        {R"(import string; function main() -> int { string s = `\u{1234567}`; return 0; })", "takes 1 to 6 hex digits"},
        {R"(import string; function main() -> int { string s = `\u{D800}`; return 0; })", "must be a Unicode scalar value"},
        {R"(import string; function main() -> int { string s = `\u{110000}`; return 0; })", "must be a Unicode scalar value"},
    };
    for (const Case& c : cases) {
        INFO(c.src);
        Runtime rt;
        auto result = rt.run(c.src, g_testOptLevel);
        REQUIRE(!result.has_value());
        REQUIRE(rt.diag.hasError(c.message));
    }
}

// Two NON-literal integral operands of one width and different signedness are refused, the
// error asking for a cast. `u32 a; int b; a + b` would tie (u32, u32) with (int, int) and
// come out int by the tie: a signed `/`, a sum widened with its sign. A LITERAL
// operand still adopts the other operand's type, a shift's count may be either signedness,
// and plain `=` is a conversion, not a mix.
TEST_CASE("Mixed signedness - two non-literal operands of one width are refused",
          "[literals][signedness]") {
    const char* refused[] = {
        R"(function main() -> int { u32 a = 7; int b = 2; u32 c = a + b; return 0; })",
        R"(function main() -> int { u32 a = 7; int b = 2; int c = b / a; return 0; })",
        // A range over two literals binds size_t; beside an i64 it is a mix (cast a bound).
        R"(function main() -> int { i64 o = 16; i64 s = 0; for 0..4 : i { s += o + i; } return 0; })",
        R"(function main() -> int { size_t a = 7; i64 b = 2; a -= b; return 0; })",
        R"(function main() -> int { u32 a = 7; int b = 2; u32 c = a & b; return 0; })",
    };
    for (const char* src : refused) {
        INFO(src);
        Runtime rt;
        auto result = rt.run(src, g_testOptLevel);
        REQUIRE(!result.has_value());
        CHECK(rt.diag.hasError("different signedness"));
    }
    const char* accepted[] = {
        R"(function main() -> int { u32 a = 7; u32 c = a + 5; return int(c) - 12; })",
        R"(function main() -> int { u32 a = 7; int b = 2; u32 c = a + u32(b); return int(c) - 9; })",
        R"(function main() -> int { int a = 7; i64 b = 2; i64 c = a + b; return int(c) - 9; })",
        R"(function main() -> int { u32 a = 7; int b = 2; u32 c = a << b; return int(c) - 28; })",
        R"(function main() -> int { int b = 2; u32 c = 0; c = b; return int(c) - 2; })",
        // Comparisons keep C's rule (unsigned wins): not refused.
        R"(function main() -> int { u64 a = 7; i64 b = 2; return a < b ? 1 : 0; })",
        // A constant folded from literals is a literal.
        R"(function main() -> int { u32 a = 7; u32 c = a + (3 + 4); return int(c) - 14; })",
        // The range idiom with one bound cast.
        R"(function main() -> int { i64 o = 16; i64 s = 0; for 0..i64(4) : i { s += o + i; } return int(s) - 70; })",
        // Narrower than int: both promote to int without loss, one arithmetic.
        R"(function main() -> int { u8 a = u8(0xFF); i8 b = i8(-1); return a - b - 256; })",
    };
    for (const char* src : accepted) {
        INFO(src);
        Runtime rt;
        auto result = rt.run(src, g_testOptLevel);
        REQUIRE(result.has_value());
        CHECK(*result == 0);
    }
}

// A global array literal of NUMBER constants is laid out as data, not built by code. Built
// through Array's converting ctor from T<N> as a stack temporary filled one element per
// instruction, then copied to the heap, `__phorm_init` grows with the element count (4,018
// instructions for 2,000 elements) and its compile is superlinear in it (100,000 elements:
// 378 s, then a failure). So a buffer literal of number constants handed to a
// `const T<N>` parameter (Array's converting ctor declares one) is read-only data: the ctor
// reads it straight from rodata, and the compiler knows nothing of Array's layout. A local
// initialized the same way takes the same path.
TEST_CASE("Array literal globals - constant elements are data, not init code",
          "[literals][globals]") {
    std::string big;
    for (int i = 0; i < 400; ++i) big += (i ? ", " : "") + std::to_string(i * 7 + 3);
    const std::string src = std::string(R"(
        import std;
        u32[] BIG = [)") + big + R"(];
        const i64[] SIGNED = [-5, 7, 9223372036854775807, -9223372036854775807];
        double[] REALS = [1.5, -2.25, 1e300];
        u8[] BYTES = [0, 255, 128];
        function main() -> int {
            u64 sum = 0;
            for BIG : v { sum += u64(*v); }
            int bad = 0;
            if (sum != u64(400 * 399 / 2 * 7 + 400 * 3)) { bad += 1; }
            if (len(BIG) != 400 || BIG[399] != u32(399 * 7 + 3)) { bad += 2; }
            if (SIGNED[0] != i64(-5) || SIGNED[2] != i64(9223372036854775807)) { bad += 4; }
            if (REALS[1] != -2.25 || REALS[2] != 1e300) { bad += 8; }
            if (BYTES[1] != u8(255) || len(BYTES) != 3) { bad += 16; }
            BIG[0] = u32(11);   // a mutable global: its own copy, writable
            push(BIG, u32(5));
            if (BIG[0] != u32(11) || len(BIG) != 401) { bad += 32; }
            u32[] loc = [)" + big + R"(];
            loc[1] = u32(4);    // a local's own copy too: the rodata stays intact
            u32[] again = [)" + big + R"(];
            if (len(loc) != 400 || loc[1] != u32(4) || again[1] != u32(10)) { bad += 64; }
            return bad;
        }
    )";
    {
        Runtime rt;
        auto r = rt.run(src.c_str(), g_testOptLevel);
        REQUIRE(r.has_value());
        CHECK(*r == 0);
    }
    {
        Runtime rt;
        IR* ir = generateTestIR(rt, src.c_str());
        REQUIRE(ir);
        size_t initInstrs = 0;
        if (ir->initFunction)
            for (auto& b : ir->initFunction->blocks) initInstrs += b->instructions.size();
        // Fewer instructions than BIG has elements: one store per element would be 400+. A
        // fixed bound sat close to what inlined helpers add (a constant, not per element), and
        // a change to the inliner's limits crossed it with the elements still data.
        INFO("__phorm_init instructions: " << initInstrs);
        CHECK(initInstrs < 400);
        // main builds two 400-element locals: one store per element would be 800+.
        size_t mainInstrs = 0;
        for (auto& f : ir->functions)
            if (f->name == ISYM("main"))
                for (auto& b : f->blocks) mainInstrs += b->instructions.size();
        INFO("main instructions: " << mainInstrs);
        CHECK(mainInstrs > 0);
        CHECK(mainInstrs < 800);
    }
}

// A subnormal literal is a value: strtod rounds it correctly and glibc flags the underflow
// with ERANGE, which std::stod turns into an exception, so through it `5e-324` would not
// compile on Linux ("Error: stod"). The smallest subnormal of each width, its
// half rounding to zero, and the literal folded at compile time as well as emitted.
TEST_CASE("Float literal - a subnormal literal is its value", "[literals][fp]") {
    Runtime rt;
    auto result = rt.run(R"(
#noinline function half(double x) -> double { return x / 2.0; }
#noinline function halff(float x) -> float { return x / float(2.0); }
function main() -> int {
    const double d = 5e-324;
    const float f = float(1e-45);
    int bad = 0;
    if (!(d > 0.0) || half(d) != 0.0) { bad += 1; }
    if (!(f > float(0.0)) || halff(f) != float(0.0)) { bad += 2; }
    if (5e-324 * 2.0 != 1e-323) { bad += 4; }
    return bad;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("Float literal - one past the largest double is refused, naming it", "[literals][fp]") {
    Runtime rt;
    REQUIRE_THROWS_WITH(rt.run(R"(
function main() -> int { double d = 1e309; return d > 0.0 ? 0 : 1; }
)", g_testOptLevel), Catch::Contains("floating-point literal '1e309' is too large for its type at line 2:"));
}

// Binary literals: `0b` / `0B` and 0s and 1s, any width up to 64 bits. The token keeps its
// spelling; the literal's value is read as hex (Lexer::intLiteralText), so every consumer of a
// literal's text takes it, a buffer length included.
TEST_CASE("Int literal - 0b is binary", "[literals][binary]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    int a = 0b1100;
    int b = 0B1010;
    u64 all = 0b1111111111111111111111111111111111111111111111111111111111111111;
    int<0b100> buf;
    int bad = 0;
    if ((a & b) != 8 || (a | b) != 14) { bad += 1; }
    if (all != u64(18446744073709551615)) { bad += 2; }
    if (sizeof<int<0b100>>() != 16) { bad += 4; }
    return bad;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    CHECK(rt.diag.count() == 0);
}

TEST_CASE("Int literal - a binary literal wider than 64 bits is refused", "[literals][binary]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int { u64 x = 0b11111111111111111111111111111111111111111111111111111111111111111; return 0; }
)", g_testOptLevel);
    CHECK(!result.has_value());
    CHECK(rt.diag.hasError("is wider than 64 bits"));
}
