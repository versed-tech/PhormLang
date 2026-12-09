// IRGen Switch Statement Tests -- compile-artifact cases only.
//
// The runtime behavior of switch (int/char/expr/call scrutinee, default, multi-
// value cases, explicit fallthrough, enum switch, payload switch-on-tag,
// control flow, edge cases, enum destructuring, and the fallthrough-accumulator
// register-allocation regression) is in
// scripts/selftests/switch_selftest.phorm.
//
// What stays here can't be expressed by a running program: the exhaustiveness
// cases assert that a non-exhaustive enum switch (without a default) fails to
// TYPE-CHECK, and that an exhaustive one (or one with a default) is accepted.

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// ============================================================================
// Exhaustiveness Checking (type-checker)
// ============================================================================

// Type-checks `enum Color { Red, Green, Blue }` and a main switching on Color::Green over
// `cases` (with `extra` declared before the switch), then running `after`.
static TypeCheckResult checkColorSwitch(const char* extra, const char* cases, const char* after) {
    const std::string src = std::string(R"(
        enum Color { Red, Green, Blue };

        function main() -> int {
            Color c = Color::Green;)") + extra + R"(
            switch (c) {)" + cases + R"(
            })" + after + R"(
        }
    )";
    return Runtime().tryTypeCheck(Strng(src.c_str(), src.size()));
}

// The three cases returning 1, 2 and 3: every variant covered.
static constexpr const char* kAllColorCases = R"(
                case Color::Red:
                    return 1;
                case Color::Green:
                    return 2;
                case Color::Blue:
                    return 3;)";

TEST_CASE("Switch - Non-exhaustive enum switch rejected", "[switch][typechecker]") {
    auto result = checkColorSwitch("", R"(
                case Color::Red:
                    return 1;
                case Color::Green:
                    return 2;
                // Missing Blue - should fail)", R"(
            return 0;)");

    REQUIRE_FALSE(result.success);
}

TEST_CASE("Switch - Exhaustive enum switch accepted", "[switch][typechecker]") {
    REQUIRE(checkColorSwitch("", kAllColorCases, R"(
            return 0;)").success);
}

TEST_CASE("Switch - Non-exhaustive with default accepted", "[switch][typechecker]") {
    auto result = checkColorSwitch("", R"(
                case Color::Red:
                    return 1;
                default:
                    return 99;)", R"(
            return 0;)");

    REQUIRE(result.success);
}

// A default no tag can select: every variant already has a case.
TEST_CASE("Switch - Exhaustive enum switch with default rejected", "[switch][typechecker]") {
    auto result = checkColorSwitch("", (std::string(kAllColorCases) + R"(
                default:
                    return 99;)").c_str(), "");

    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("is unreachable: every variant has a case") != std::string::npos);
}

// The Duff's-device shape: the default is reached by falling into it.
TEST_CASE("Switch - Exhaustive enum switch with default reached by fallthrough accepted",
          "[switch][typechecker]") {
    auto result = checkColorSwitch(R"(
            int k = 0;)", R"(
                case Color::Red:
                    k += 1;
                case Color::Green:
                    k += 2;
                case Color::Blue:
                    k += 4;
                    fallthrough;
                default:
                    k += 8;)", R"(
            return k;)");

    REQUIRE(result.success);
}

// Every case returns and the switch covers every variant, so the function cannot reach
// its end: no trailing return is needed (and a default would be rejected, above).
TEST_CASE("Switch - Exhaustive enum switch returning on every case ends a function",
          "[switch][typechecker]") {
    const std::string src = std::string(R"(
        enum Color { Red, Green, Blue };

        function code(Color c) -> int {
            switch (c) {)") + kAllColorCases + R"(
            }
        }

        function main() -> int { return code(Color::Blue); }
    )";
    auto result = Runtime().tryTypeCheck(Strng(src.c_str(), src.size()));

    REQUIRE(result.success);
}

TEST_CASE("Switch - Multiple missing variants rejected", "[switch][typechecker]") {
    Runtime rt;

    auto result = rt.tryTypeCheck(R"(
        enum Direction { North, South, East, West };

        function main() -> int {
            Direction d = Direction::North;
            switch (d) {
                case Direction::North:
                    return 1;
                // Missing South, East, West - should fail
            }
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
}

// A payload variant named without parentheses in a switch on the VALUE matches its tag and
// binds nothing: destructuring is optional. Its run-time behaviour is in switch_selftest;
// these pin what the checker accepts and still refuses.
static TypeCheckResult checkShapeSwitch(const char* cases) {
    const std::string src = std::string(R"(
        enum Other : u8 { a(int), b };
        enum Shape : u8 { rect(int), circle(float), dot };

        function main() -> int {
            Shape s = Shape::circle(2.0);
            switch (s) {)") + cases + R"(
            }
            return 0;
        }
    )";
    return Runtime().tryTypeCheck(Strng(src.c_str(), src.size()));
}

TEST_CASE("Switch - bare payload variants cover a value switch", "[switch][typechecker]") {
    auto result = checkShapeSwitch(R"(
                case Shape::rect: return 1;
                case Shape::circle, Shape::dot: return 2;)");
    INFO(result.errorMessage);
    REQUIRE(result.success);
}

TEST_CASE("Switch - bare payload variants are still checked for exhaustiveness", "[switch][typechecker]") {
    auto result = checkShapeSwitch(R"(
                case Shape::rect, Shape::dot: return 1;)");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("Missing variants: 'circle'") != std::string::npos);
}

// A payload binding is the payload IN the subject (switch_binding_selftest), so the binding of
// a const subject is const: a write through it would change what the caller promised not to.
static TypeCheckResult checkConstSubject(const char* params, const char* subject, const char* body) {
    const std::string src = std::string(R"(
        struct Pair { int a; int b; };
        enum Small : u8 { num(int), pair(Pair), none };
        function f()") + params + R"() -> int {
            switch ()" + subject + R"() {
                case Small::num(n): )" + body + R"(
                case Small::pair, Small::none: {}
            }
            return 0;
        }
        function main() -> int { return 0; }
    )";
    return Runtime().tryTypeCheck(Strng(src.c_str(), src.size()));
}

TEST_CASE("Switch - the binding of a const subject cannot be written", "[switch][typechecker][const]") {
    SECTION("a const value") {
        REQUIRE_FALSE(checkConstSubject("const Small s", "s", "n = 5;").success);
    }
    SECTION("through a pointer to const") {
        REQUIRE_FALSE(checkConstSubject("const Small* p", "p", "n = 5;").success);
    }
    SECTION("reading it is fine") {
        auto result = checkConstSubject("const Small s", "s", "return n;");
        INFO(result.errorMessage);
        REQUIRE(result.success);
    }
}

TEST_CASE("Switch - a bare variant of another enum is not a case of this one", "[switch][typechecker]") {
    auto result = checkShapeSwitch(R"(
                case Other::a: return 1;
                default: return 0;)");
    REQUIRE_FALSE(result.success);
}

// ============================================================================
// A dense switch whose arms only pick a constant
// ============================================================================

// The constants are a table indexed by the case, and a small one is one 64-bit immediate:
// `lowest value + ((K >> (index * bits)) & mask)` behind one range check, where the compare
// chain is a branch per case (switch_const: 22.5x behind clang's table). A switch whose arms
// do work, with under four cases, or with values too wide for the immediate stays a chain.
// Eight dense cases on `op` picking `v`, and a default: the body both lookups below share.
static const char* const kEightConstantCases = R"(
                int v = 0;
                switch (op) {
                case 0: v = 13;
                case 1: v = 29;
                case 2: v = 31;
                case 3: v = 47;
                case 4: v = 53;
                case 5: v = 67;
                case 6: v = 71;
                case 7: v = 83;
                default: v = 5;
                })";

TEST_CASE("Switch - a dense switch of constants is one lookup, not a compare chain", "[switch][cfg][switchtable][exec]") {
    const std::string src = std::string(R"(
        #noinline function pick8(int op) -> int {)") + kEightConstantCases + R"(
            return v;
        }
        // Every value of the scrutinee is a case: no range check.
        #noinline function sum8(u8* prog, int n) -> int {
            int sum = 0;
            for 0..n : i {
                int op = prog[i] & 7;)" + kEightConstantCases + R"(
                sum += v;
            }
            return sum;
        })" + R"(
        // Cases that do not start at zero, a negative value, and a 64-bit scrutinee.
        #noinline function offset(i64 k) -> i64 {
            i64 v = 0;
            switch (k) {
            case 10: v = -5;
            case 11: v = 100;
            case 12: v = 7;
            case 13: v = 300;
            default: v = -1;
            }
            return v;
        }
        // Holes take the default's constant; one bit a case.
        #noinline function vowel(int c) -> int {
            int v = 0;
            switch (c) {
            case 0: v = 1;
            case 4: v = 1;
            case 8: v = 1;
            case 14: v = 1;
            case 20: v = 1;
            default: v = 0;
            }
            return v;
        }
        // A one-byte scrutinee: an enum's tag (no default: every variant is a case), a char.
        enum Color : u8 { Red, Green, Blue, Cyan, Gold }
        #noinline function weight(Color c) -> int {
            int v = 0;
            switch (c) {
            case Color::Red: v = 3;
            case Color::Green: v = 7;
            case Color::Blue: v = 9;
            case Color::Cyan: v = 12;
            case Color::Gold: v = 40;
            }
            return v;
        }
        #noinline function digit_class(char c) -> int {
            int v = 0;
            switch (c) {
            case '0': v = 1;
            case '1': v = 1;
            case '2': v = 2;
            case '3': v = 2;
            case '7': v = 5;
            default: v = 0;
            }
            return v;
        }
        // Arms that RETURN their constant: no merge, the same code to the function's end on
        // each constant. Several values to a case, and an enum with every variant a case.
        #noinline function days(int month) -> int {
            switch (month) {
                case 1, 3, 5, 7, 8, 10, 12:
                    return 31;
                case 4, 6, 9, 11:
                    return 30;
                case 2:
                    return 28;
                default:
                    return 0;
            }
        }
        enum Tok : u8 { Plus, Minus, Star, Slash, Caret, Num }
        #noinline function prec(Tok t) -> int {
            switch (t) {
                case Tok::Plus: return 1;
                case Tok::Minus: return 1;
                case Tok::Star: return 2;
                case Tok::Slash: return 2;
                case Tok::Caret: return 3;
                case Tok::Num: return 0;
            }
        }
        // Stay chains: an arm that computes, three cases, values 20 bits apart.
        #noinline function works(int op, int x) -> int {
            int v = 0;
            switch (op) {
            case 0: v = 11;
            case 1: v = 23;
            case 2: v = x + 1;
            case 3: v = 41;
            default: v = 3;
            }
            return v;
        }
        #noinline function three(int op) -> int {
            int v = 0;
            switch (op) {
            case 0: v = 11;
            case 1: v = 23;
            case 2: v = 37;
            default: v = 3;
            }
            return v;
        }
        #noinline function wide(int op) -> int {
            int v = 0;
            switch (op) {
            case 0: v = 1;
            case 1: v = 1000000;
            case 2: v = 37;
            case 3: v = 41;
            default: v = 3;
            }
            return v;
        }

        function main() -> int {
            int bad = 0;
            int<8> want;
            want[0] = 13; want[1] = 29; want[2] = 31; want[3] = 47; want[4] = 53; want[5] = 67; want[6] = 71; want[7] = 83;
            for 0..8 : i { if (pick8(int(i)) != want[i]) { bad |= 1; } }
            if (pick8(8) != 5 || pick8(-1) != 5 || pick8(1000000) != 5 || pick8(-2147483647) != 5 || pick8(64) != 5) { bad |= 2; }
            u8<64> prog;
            int total = 0;
            for 0..64 : i { prog[i] = u8(int(i) * 37 % 256); total += want[int(i) * 37 % 8]; }
            if (sum8(&prog[0], 64) != total || sum8(&prog[0], 0) != 0) { bad |= 4; }
            if (offset(10) != -5 || offset(11) != 100 || offset(12) != 7 || offset(13) != 300) { bad |= 8; }
            if (offset(9) != -1 || offset(14) != -1 || offset(0) != -1 || offset(-9223372036854775807) != -1 || offset(4294967306) != -1) { bad |= 16; }
            for 0..26 : c {
                const int v = (c == 0 || c == 4 || c == 8 || c == 14 || c == 20) ? 1 : 0;
                if (vowel(int(c)) != v) { bad |= 32; }
            }
            if (vowel(21) != 0 || vowel(-1) != 0 || vowel(84) != 0) { bad |= 32; }
            if (weight(Color::Red) != 3 || weight(Color::Green) != 7 || weight(Color::Blue) != 9 ||
                weight(Color::Cyan) != 12 || weight(Color::Gold) != 40) { bad |= 1024; }
            if (digit_class('0') != 1 || digit_class('1') != 1 || digit_class('2') != 2 || digit_class('3') != 2 ||
                digit_class('7') != 5) { bad |= 2048; }
            if (digit_class('4') != 0 || digit_class('8') != 0 || digit_class('/') != 0 || digit_class('a') != 0 ||
                digit_class(char(200)) != 0 || digit_class(char(0)) != 0) { bad |= 4096; }
            int<13> month;
            month[0] = 0; month[1] = 31; month[2] = 28; month[3] = 31; month[4] = 30; month[5] = 31; month[6] = 30;
            month[7] = 31; month[8] = 31; month[9] = 30; month[10] = 31; month[11] = 30; month[12] = 31;
            for 0..13 : m { if (days(int(m)) != month[m]) { bad |= 8192; } }
            if (days(13) != 0 || days(-1) != 0 || days(100000) != 0) { bad |= 8192; }
            if (prec(Tok::Plus) != 1 || prec(Tok::Minus) != 1 || prec(Tok::Star) != 2 || prec(Tok::Slash) != 2 ||
                prec(Tok::Caret) != 3 || prec(Tok::Num) != 0) { bad |= 16384; }
            if (works(0, 9) != 11 || works(2, 9) != 10 || works(3, 9) != 41 || works(7, 9) != 3) { bad |= 64; }
            if (three(0) != 11 || three(2) != 37 || three(3) != 3 || three(-1) != 3) { bad |= 128; }
            if (wide(0) != 1 || wide(1) != 1000000 || wide(3) != 41 || wide(4) != 3) { bad |= 256; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the switch is lowered in SSA at -O2
    for (const char* fn : { "pick8@", "sum8@", "offset@", "vowel@", "weight@", "digit_class@", "days@", "prec@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "  je ") == 0);
        // The lookup's one shift, BMI2's by default (bmi2-shifts) and never a shift by cl beside it.
        CHECK(countOf(body, "  shrx ") == 1);
        CHECK(countOf(body, "  shr ") == 0);
    }
    // sum8's `& 7` makes every opcode a case: the loop has its own exit test and no other.
    const std::string loop = functionAsm(dump, "sum8@");
    CHECK(countOf(loop, "  jae ") == 0);
    // Its table is loaded once, ahead of the loop (switch-table-hoist: `shrx` leaves it in its
    // register), and its eight 8-bit entries fill the immediate, so the count `(op & 7) * 8`
    // is `op * 8` wrapped by the shift itself and the mask is gone (switch-table-wrap-count).
    const std::string trip = innermostLoopLines(loop);
    INFO(loop);
    CHECK(countOf(trip, "  shrx ") == 1);
    CHECK(countOf(trip, "  mov ") == 0);
    CHECK(countOf(trip, ", 7\n") == 0);
    for (const char* fn : { "works@", "three@", "wide@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "  shr ") + countOf(body, "  shrx ") == 0);
        CHECK(countOf(body, "  je ") >= 2);
    }
}
