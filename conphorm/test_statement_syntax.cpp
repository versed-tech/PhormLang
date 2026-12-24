// Statement forms checked at compile time: a loop's `name:` label and what `break name;` /
// `continue name;` may name, and a comma declaration (`int a = 1, b;`). What they DO at run time
// is scripts/selftests/loop_labels_selftest.phorm and comma_declarations_selftest.phorm.

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <string>

static std::string diagnosticsOf(const char* source) {
    Runtime rt;
    typeCheckProgram(rt, source);
    return allDiagnostics(rt);
}

TEST_CASE("Loop labels: a label no enclosing loop has is refused", "[parser][loops]") {
    const std::string all = diagnosticsOf(R"(
function main() -> int {
    for 0..3 : i { break nowhere; }
    return 0;
}
)");
    CHECK(diagnosticsHave(all, "'break nowhere' names no enclosing loop"));
}

TEST_CASE("Loop labels: a closure cannot leave a loop around it", "[parser][loops]") {
    const std::string all = diagnosticsOf(R"(
function main() -> int {
    outer: for 0..2 : i {
        closure() -> void f = closure() -> void { for 0..2 : j { continue outer; } };
    }
    return 0;
}
)");
    CHECK(diagnosticsHave(all, "'continue outer' names no enclosing loop"));
}

TEST_CASE("Loop labels: an unlabeled break inside a closure inside a loop is refused", "[parser][loops]") {
    const std::string all = diagnosticsOf(R"(
function main() -> int {
    for 0..2 : i {
        closure() -> void f = closure() -> void { break; };
    }
    return 0;
}
)");
    CHECK(diagnosticsHave(all, "'break' statement outside loop"));
}

// `break outer;` from a nested loop leaves the outer `while (true)`, which can therefore complete:
// the function runs off its end. A walker that let the nested loop own every break missed it.
TEST_CASE("Loop labels: a labeled break out of an infinite loop needs a return after it", "[parser][loops]") {
    const std::string all = diagnosticsOf(R"(
function f(int n) -> int {
    outer: while (true) { while (true) { if (n > 0) { break outer; } return 1; } }
}
function main() -> int { return f(5); }
)");
    CHECK(diagnosticsHave(all, "can reach the end of its body without returning"));
}

TEST_CASE("Loop labels: a label names any enclosing loop, not only the innermost", "[parser][loops]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
function main() -> int {
    a: while (true) { b: do { c: for (int i = 0; i < 2; ++i) { if (i == 1) { continue b; } break a; } } while (false); }
    return 0;
}
)");
    CHECK(rt.diag.count() == 0);
}

TEST_CASE("Comma declarations: declared in order, a later one seeing an earlier one", "[parser][declarations]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    int a = 2, b = a * 3, c;
    return a + b + c;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 8);
}

TEST_CASE("Comma declarations: a for's names end with the loop", "[parser][declarations]") {
    const std::string all = diagnosticsOf(R"(
function main() -> int {
    for (int i = 0, n = 3; i < n; ++i) { }
    return n;
}
)");
    CHECK(diagnosticsHave(all, "Undefined variable 'n'"));
}

TEST_CASE("Comma declarations: a field list takes no initializer and no repeated name", "[parser][declarations]") {
    CHECK(diagnosticsHave(diagnosticsOf("struct P { int x, y = 2; }\nfunction main() -> int { return 0; }\n"),
                          "Expected ';', got '='"));
    CHECK(diagnosticsHave(diagnosticsOf("struct P { int x, x; }\nfunction main() -> int { return 0; }\n"),
                          "struct 'P' already has a field 'x'"));
    CHECK(diagnosticsHave(diagnosticsOf("struct<T> G { T y; int y; }\nfunction main() -> int { return 0; }\n"),
                          "struct 'G' already has a field 'y'"));
}

// Each of these keeps one declaration, so the names after the first would be lost without a word.
TEST_CASE("Comma declarations: refused where only one declaration can stand", "[parser][declarations]") {
    CHECK(diagnosticsHave(diagnosticsOf("function main() -> int { if (true) int a = 1, b = 2; return 0; }\n"),
                          "must be a statement of a block"));
    CHECK(diagnosticsHave(diagnosticsOf(R"(
import std;
#graft parse_stmt("int a = 1, b = 2;");
function main() -> int { return a; }
)"),
                          "this declares several names"));
    CHECK(diagnosticsHave(diagnosticsOf(R"(
import std;
function keep(Syntax d) -> Syntax { return d; }
@keep int a = 1, b = 2;
function main() -> int { return a; }
)"),
                          "a decorator decorates one declaration"));
}

// print takes anything that has a to_string: a user type with its own, and the primitives the
// string module renders. The second form ends with the given string instead of a newline.
TEST_CASE("print: anything with a to_string", "[print]") {
    Runtime rt;
    RunResult r = runCaptured(rt, R"(
import string;
struct P { int x; int y; }
function to_string(const P p) -> string { return `({p.x}, {p.y})`; }
function main() -> int {
    P p;
    p.x = 1;
    p.y = 2;
    print(p);
    print(42);
    print(1.5, "");
    print(" end");
    print(true);
    return 0;
}
)", g_testOptLevel);
    REQUIRE(r.value.has_value());
    CHECK(r.output == "(1, 2)\n42\n1.5 end\ntrue\n");
}

// ---- flow warnings (flow_warnings.cpp) ----

// The diagnostics of type-checking `body` after `import std;`, which must have no errors.
static std::string flowWarningsOf(const char* body) {
    Runtime rt;
    typeCheckProgram(rt, (std::string("import std;\n") + body).c_str());
    REQUIRE(!rt.diag.hasErrors());
    return allDiagnostics(rt);
}

TEST_CASE("Flow warnings: a local only some paths assign", "[warnings][flow]") {
    const std::string all = flowWarningsOf(R"(
function f(bool c) -> int { int x; if (c) { x = 5; } return x; }
function last(int[] xs) -> int { int v; for xs : p { if (*p > 2) { v = *p; } } return v; }
function main() -> int { return 0; }
)");
    CHECK(diagnosticsHave(all, "'x' may still be zero here"));
    CHECK(diagnosticsHave(all, "'v' may still be zero here"));
}

TEST_CASE("Flow warnings: no warning where every reaching path assigns, or none does", "[warnings][flow]") {
    const std::string all = flowWarningsOf(R"(
enum MaybeInt : u8 { None, Some(int) }
function never() -> int { int x; return x; }
function both(bool c) -> int { int x; if (c) { x = 1; } else { x = 2; } return x; }
function counter(int[] xs) -> int { int n; for xs : p { if (*p > 1) { ++n; } } return n; }
function flag(int[] xs) -> int {
    int idx;
    bool found = false;
    for xs : p, i { if (*p == 3) { idx = int(i); found = true; break; } }
    if (found) { return idx; }
    return -1;
}
function got(MaybeInt o) -> int { int v; if (try_get(o.Some, &v) && v > 0) { return v; } return 0; }
function out(int* p) -> void { *p = 1; }
function escaped(bool c) -> int { int x; if (c) { x = 2; } out(&x); return x; }
function piecewise(bool c) -> int { int<4> b; if (c) { b[0] = 1; } return b[0]; }
function main() -> int { return 0; }
)");
    CHECK_FALSE(diagnosticsHave(all, "may still be zero"));
}

// A range whose bounds are constants and not empty runs its body at least once, so a local the
// body assigns is assigned after it: no zero-iteration path exists. The bound may be a literal,
// a const local or a const global of the unit; a parameter of the same name as a const global
// is the parameter, a runtime bound.
TEST_CASE("Flow warnings: a constant non-empty range runs its body", "[warnings][flow]") {
    const std::string all = flowWarningsOf(R"(
const i64 FILE_N = 2000;
const i64 EMPTY_N = 0;
function lit() -> i64 { i64 a; for 0..3 : i { a = i; } return a; }
function incl() -> i64 { i64 b; for 0..=0 : i { b = i + 1; } return b; }
function local() -> i64 { const i64 n = 2000; i64 c; for 0..n : i { c = i; } return c; }
function glob() -> i64 { i64 d; for 0..FILE_N : i { d = i; } return d; }
function expr() -> i64 { i64 e; for 1..FILE_N * 2 : i { e = i; } return e; }
function empty() -> i64 { i64 z1; for 0..EMPTY_N : i { z1 = i; } return z1; }
function shadow(i64 FILE_N) -> i64 { i64 z2; for 0..FILE_N : i { z2 = i; } return z2; }
function runtime(i64 n) -> i64 { i64 z3; for 0..n : i { z3 = i; } return z3; }
function main() -> int { return 0; }
)");
    for (const char* name : {"'a'", "'b'", "'c'", "'d'", "'e'"})
        CHECK_FALSE(diagnosticsHave(all, (std::string(name) + " may still be zero").c_str()));
    for (const char* name : {"'z1'", "'z2'", "'z3'"})
        CHECK(diagnosticsHave(all, (std::string(name) + " may still be zero").c_str()));
}

TEST_CASE("Flow warnings: a pointer dereferenced where no path assigned it", "[warnings][flow]") {
    const std::string all = flowWarningsOf(R"(
function f() -> int { int* p; return *p; }
function guarded() -> int { int* q; if (q !=@ null) { return *q; } return 0; }
function main() -> int { return 0; }
)");
    CHECK(diagnosticsHave(all, "'p' is null here"));
    CHECK_FALSE(diagnosticsHave(all, "'q' is null here"));
}

TEST_CASE("Flow warnings: a statement after one that never completes", "[warnings][flow]") {
    const std::string all = flowWarningsOf(R"(
function f() -> int { return 1; print("never"); }
function g() -> int { while (true) { return 2; } return 3; }
function h(int n) -> int { outer: while (true) { while (true) { if (n > 0) { break outer; } return 1; } } return 4; }
function main() -> int { return 0; }
)");
    CHECK(diagnosticsHave(all, "unreachable code"));
    // h's `return 4;` is reached through `break outer;`: one warning each for f and g only.
    size_t count = 0;
    for (size_t at = all.find("unreachable code"); at != std::string::npos; at = all.find("unreachable code", at + 1))
        ++count;
    CHECK(count == 2);
}

// A resolved `#if` leaves only its taken branch, so `both<int>`'s `return 0;` follows a return.
// It is reached by `both<double>` and is not unreachable; a statement after a return INSIDE the
// branch is dead in every instantiation and still is.
TEST_CASE("Flow warnings: the statement after a resolved #if is reached in another build", "[warnings][flow]") {
    const std::string all = flowWarningsOf(R"(
function<T> both(T v) -> int {
    #if (T == int)
        return 1;
    #endif
    return 0;
}
function<T> inner(T v) -> int {
    #if (T == int)
        return 1;
        print("dead");
    #endif
    return 0;
}
function main() -> int { return both(1) + both(1.5) + inner(2); }
)");
    size_t count = 0;
    for (size_t at = all.find("unreachable code"); at != std::string::npos; at = all.find("unreachable code", at + 1))
        ++count;
    // The `print` only; before the splice was marked, `both<int>`'s `return 0;` made it 2.
    CHECK(count == 1);
}

// An assignment is an expression with its target's value after the store (reference ch04,
// "Type of the left-hand side"). It made no value at all: `(z = 5) + 1` read a garbage register
// under the JIT and stopped the interpreter.
TEST_CASE("Assignment: its value is the target's after the store", "[assignment]") {
    Runtime rt;
    RunResult r = runCaptured(rt, R"(
import string;
function main() -> int {
    int z;
    int w = (z = 5) + 1;
    int a;
    int b;
    a = b = 7;
    double d;
    double e = (d = 1.5) * 2.0;
    int* p = &a;
    int* q = (p =@ &b);
    string s;
    string t = (s = "hi");
    int c = 3;
    int g = (c += 4);
    while ((c = c - 1) > 5) {}
    print(`{w} {a} {b} {e} {*q} {t} {g} {c}`);
    return 0;
}
)", g_testOptLevel);
    REQUIRE(r.value.has_value());
    CHECK(r.output == "6 7 7 3 7 hi 7 5\n");
}

// A block expression's local shadows an enclosing one of the same name only inside the block.
// It rebound the enclosing name: after `{ int s = 5; s }` the outer `s` read 5.
TEST_CASE("Block expression: a local shadows an enclosing one only inside it", "[blockexpr]") {
    Runtime rt;
    RunResult r = runCaptured(rt, R"(
import string;
function main() -> int {
    int s = 1;
    int b = { int s = 5; s };
    int t = 0;
    for 0..2 : i { int c = { int t = 5; t }; t += c; }
    print(`{b} {s} {t}`);
    return 0;
}
)", g_testOptLevel);
    REQUIRE(r.value.has_value());
    CHECK(r.output == "5 1 10\n");
}

// A nested comprehension: the inner one is an argument of the outer's generic push, and takes
// its type from the parameter the first argument deduces (TypeChecker::deducedSlotType). Its own
// `__comp_result` shadows the outer's (the block-expression scope above).
TEST_CASE("Comprehension: nested", "[comprehension]") {
    Runtime rt;
    RunResult r = runCaptured(rt, R"(
import std;
function main() -> int {
    int[][] g = [[int(i + j) for 0..3 : j] for 0..3 : i];
    print(`{len(g)} {len(g[1])} {g[2][1]}`);
    return 0;
}
)", g_testOptLevel);
    REQUIRE(r.value.has_value());
    CHECK(r.output == "3 3 3\n");
}

// ---- a pointer is not a number (Marc, 2026-12-09) ----
//
// A numeric cast of a pointer is refused, naming what each use has instead: `T(*p)` for the
// value, `p %@ n` for alignment, `q -@ p` for a distance, `bit_cast<size_t>(p)` for the address.
// It read as a conversion and silently gave the address: `size_t(key(it))` summed addresses.
TEST_CASE("Pointer casts: a numeric cast of a pointer is refused", "[casts][pointer]") {
    const std::string all = diagnosticsOf(R"(
function main() -> int {
    int x = 1;
    int* p = &x;
    size_t a = size_t(p);
    return 0;
}
)");
    CHECK(diagnosticsHave(all, "a pointer does not convert to a number"));
    CHECK(diagnosticsHave(all, "bit_cast<size_t>(p)"));
}

TEST_CASE("Pointer casts: bit_cast, %@ and -@ say what the address is for", "[casts][pointer]") {
    Runtime rt;
    RunResult r = runCaptured(rt, R"(
import std;
function main() -> int {
    int<4> b;
    int* p = &b[0];
    print(`{bit_cast<size_t>(p) != 0} {(p +@ 3) -@ p} {p %@ 4} {(p +@ 1) %@ 4}`);
    return 0;
}
)", g_testOptLevel);
    REQUIRE(r.value.has_value());
    CHECK(r.output == "true 3 0 0\n");
}

TEST_CASE("Pointer casts: bit_cast has no reverse", "[casts][pointer]") {
    const std::string all = diagnosticsOf(R"(
function main() -> int { int* q = bit_cast<int*>(u64(5)); return 0; }
)");
    CHECK(diagnosticsHave(all, "does not become a pointer"));
}

// The pairs bit_cast takes are a float and an integer of its size, and a pointer to a 64-bit
// integer. Each other pair is refused at the call, by name.
TEST_CASE("bit_cast refuses a pair of another size or kind", "[casts][pointer]") {
    const char* const refused[][2] = {
        {"bit_cast<u32>(1.5)", "'double' has no bits to read as 'u32'"},
        {"bit_cast<u64>(1.5f)", "'float' has no bits to read as 'u64'"},
        {"bit_cast<double>(u32(5))", "'u32' has no bits to read as 'double'"},
        {"bit_cast<float>(u64(5))", "'u64' has no bits to read as 'float'"},
        {"bit_cast<double>(1.5f)", "'float' has no bits to read as 'double'"},
        {"bit_cast<i64>(u64(5))", "'u64' has no bits to read as 'i64'"},
        {"bit_cast<u32>(&x)", "'int*' has no bits to read as 'u32'"},
        {"bit_cast<double>(&x)", "'int*' has no bits to read as 'double'"},
        {"bit_cast<u8*>(&x)", "does not become a pointer"},
        {"bit_cast(1.5)", "bit_cast<T>(v)"},
        {"bit_cast<u64>(1.5, 2.5)", "bit_cast<T>(v)"},
        {"5 %@ 2", "'%@'"},
    };
    for (const auto& [call, message] : refused) {
        const std::string source =
            std::string("function main() -> int { int x = 1; auto y = ") + call + "; return 0; }\n";
        const std::string all = diagnosticsOf(source.c_str());
        INFO(call << "\n" << all);
        CHECK(diagnosticsHave(all, message));
    }
}

// An `#assert` in the branch of a body `#if` a specialization does not take is not evaluated.
// Substitution walked both branches before the `#if` was resolved, so it fired for every T.
// The condition itself is substituted first: it may name `T::element_type`.
TEST_CASE("Comptime: an #assert in an #if branch not taken does not fire", "[comptime][generics]") {
    Runtime rt;
    auto result = rt.run(R"(
function<T> guard(T v) -> int {
    #if (is_pointer<T>())
        #assert(false, "a pointer");
    #endif
    return 5;
}
function<T> elem_is_ptr(T arr) -> int {
    #if (is_pointer<T::element_type>()) return 1; #else return 0; #endif
}
function main() -> int {
    int x = 3;
    int*<2> ps;
    return guard(x) * 10 + elem_is_ptr(ps);
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 51);
}
