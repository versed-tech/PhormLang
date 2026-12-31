// test_generics.cpp - generics/union/nttp/trait/typesuffix COMPILE-ARTIFACT
// and harness-specific cases only. All runtime-behavioral generic cases live
// in scripts/selftests/generics_selftest.phorm. Here: union
// .tag/no-payload/tag-only compile-errors, the generic-alias unknown-target
// diagnostic, lazy-ir field-dtor + comptime-sigil-init regressions, the
// [argv] main-signature section (needs harness programArgs injection), and
// the #typesuffix pmod-roundtrip + parse-error cases.
#include <inphorm/x64_regs.h>

#include <transphorm/ast.h>   // Program
#include <transphorm/ir_access.h>
#include <transphorm/op_registry.h>   // renderInstr
#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <filesystem>
#include <fstream>
#include <string>

TEST_CASE("Union: .tag access is compile error", "[union]") {
    Runtime rt;
    auto result = rt.run(R"(
union Value { i(int), d(double) };
function main() -> int {
    Value v = Value::i(42);
    int t = v.tag;
    return t;
}
)", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("Union: variant without payload is compile error", "[union]") {
    Runtime rt;
    auto result = rt.run(R"(
union Bad { a, b(int) };
function main() -> int { return 0; }
)", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("Union: tag-only variant reference is compile error", "[union]") {
    Runtime rt;
    auto result = rt.run(R"(
union Value { i(int), d(double) };
function main() -> int {
    Value v = Value::i;
    return 0;
}
)", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

// The alias's type is parsed at its declaration, so an unknown one is reported there, once,
// naming it: not as a misleading "Expected type" at every use, and not followed by the rest
// of the declaration (`<T>;`) read as an expression.
TEST_CASE("Generic type alias to unknown target names the target", "[generic][alias][diagnostic]") {
    Runtime rt;
    auto ast = parseProgram(rt, R"(
using<T> MyAlias = NoSuchType<T>;
function main() -> int { return 0; }
)", "<input>", ISymbol{});
    REQUIRE(rt.diag.hasError("Unknown type 'NoSuchType'"));
    REQUIRE(rt.diag.numErrors() == 1);
}

// Two specializations that both match, neither more specific than the other, are an error
// naming the application, as C++'s ambiguous partial specializations are.
TEST_CASE("Generic alias - two equally specific matching specializations are an error",
          "[generic][alias][diagnostic]") {
    Runtime rt;
    auto result = rt.run(R"(
using<A, B> p = u8<1>;
using<A, B> p<A*, B> = u8<2>;
using<A, B> p<A, B*> = u8<3>;
function main() -> int { return int(sizeof<p<int*, int*>>()); }
)", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(rt.diag.hasError("neither more specific"));
}

// A specialization belongs to an alias declared before it in the same file.
TEST_CASE("Generic alias - a specialization with no alias declared before it is an error",
          "[generic][alias][diagnostic]") {
    Runtime rt;
    auto result = rt.run(R"(
using<T> nope<T*> = T;
function main() -> int { return 0; }
)", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(rt.diag.hasError("needs its generic alias declared before it"));
}

// The alias names V<float>, which binds T before the literals are typed: they are floats, as
// they are in V<float>(0.5, 0.25). They used to stay doubles and match no constructor.
TEST_CASE("Generic - a constructor called through an alias types its literals from the alias",
          "[generic][alias][literal]") {
    Runtime rt;
    auto result = rt.run(R"(
struct<T> V { T x; T y; }
function<T> V(T x, T y) -> V<T> { V<T> r; r.x = x; r.y = y; return r; }
using Vf = V<float>;
function main() -> int {
    Vf a = Vf(0.5, 0.25);
    V<float> b = V<float>(0.5, 0.25);
    return int((a.x + a.y + b.x + b.y) * 4.0f);
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 6);
}

TEST_CASE("Generic - global string-field dtor linked under lazy import", "[generic][lazy-ir]") {
    Runtime rt;
    auto result = rt.run(R"(
import string;
struct<T> GBox { T value; };
GBox<string> g = GBox<string>{"hello"};
function main() -> int { return int(len(g.value)); }
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 5);
}

TEST_CASE("Generic - global ctor + comptime sigil handler (init demand-compile)", "[generic][comptime]") {
    Runtime rt;
    auto result = rt.run(R"(
struct<T> Box { T value; };
function Box(int v) -> Box<int> { Box<int> r; r.value = v + 100; return r; }
Box<int> g = Box(5);
#literal lit // lambda (char* body, char* suffix) -> Syntax { return quote { 42 }; }
function main() -> int { int s = lit/x/; return g.value + s; }
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 147);   // g.value (5+100) + s (42)
}

TEST_CASE("Argv - main with no params (no regression)", "[argv]") {
    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
    return 42;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Argv - main(int argc, char** argv) with script name only", "[argv]") {
    Runtime rt;
    rt.programArgs = {"test_script"};
    auto result = rt.run(R"(
import array;
import string;
function main(int argc, char** argv) -> int {
    string[] args;
    for (int i = 0; i < argc; ++i) { push(args, string(argv[i])); }
    return argc * 1000 + int(len(args));
}
)", g_testOptLevel);
    rt.programArgs.clear();
    REQUIRE(result.has_value());
    // Encodes BOTH halves, so a failure names which one broke: argc never reaching main
    // (the interpreter sets RCX/RDX only when mainAcceptsArgs) reads as 0, while argc
    // arriving with the array not growing reads as 1000. Asserting len alone cannot tell
    // those apart, and they point at completely different subsystems.
    REQUIRE(*result == 1001);
}

TEST_CASE("Argv - main(int argc, char** argv) with user args", "[argv]") {
    Runtime rt;
    rt.programArgs = {"test_script", "hello", "world"};
    auto [result, output] = runCaptured(rt, R"(
import array;
import string;
function main(int argc, char** argv) -> int {
    string[] args;
    for (int i = 0; i < argc; ++i) { push(args, string(argv[i])); }
    print(args[0]);
    print(args[1]);
    print(args[2]);
    return int(len(args));
}
)", g_testOptLevel);
    rt.programArgs.clear();
    REQUIRE(result.has_value());
    REQUIRE(*result == 3);
    REQUIRE(output == "test_script\nhello\nworld\n");
}

TEST_CASE("Argv - main(int x) is type error", "[argv]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
function main(int x) -> int {
    return x;
}
)");
    REQUIRE_FALSE(result.success);
}

TEST_CASE("Argv - main(string[] a, int b) is type error", "[argv]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
import array;
import string;
function main(string[] a, int b) -> int {
    return b;
}
)");
    REQUIRE_FALSE(result.success);
}

TEST_CASE("typesuffix - visible across module import (pmod interface round-trip)", "[generics][typesuffix]") {
    // The module declares `#typesuffix T $ = Array<T>;` and exports tsmod_marker(). Importing it
    // must make `$` parseable here -- exercises the .pmod interface serialize/deserialize +
    // load-time registration (parse-time visibility). Uses `$` rather than `!` (owned by the
    // `result` module, as `T! = Result<string,T>`) so the two suffixes don't collide.
    const std::filesystem::path dir = testTempDir() / "typesuffix_src";
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / "typesuffix_mod.phorm");
        out << R"PH(
            import array;
            #typesuffix T $ = Array<T>;
            export function tsmod_marker() -> int { return 1; }
        )PH";
    }
    Runtime rt;
    rt.addModuleSearchPath(dir.string());
    auto result = rt.run(R"(
        import typesuffix_mod;
        function main() -> int {
            int$ a = [1, 2, 3, 4];
            return int(len(a)) + tsmod_marker();   // 4 + 1
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 5);
}

TEST_CASE("typesuffix - a conflict names the program and points at its own directive", "[generics][typesuffix]") {
    // `result` binds `!` to Result<string, T>; the program binds it again. The error said
    // "module '?'" for the program, and pointed at the NEXT line: the parser registers after
    // consuming the directive, and the registry's throw was reported at the current token.
    auto result = Runtime().tryTypeCheck(R"(import result;
#typesuffix T ! = Array<T>;
#typesuffix T $ = Array<T>;
function main() -> int { return 0; }
)");
    REQUIRE_FALSE(result.success);
    INFO(result.errorMessage);
    REQUIRE(result.errorMessage.find("but the program binds it") != std::string::npos);
    REQUIRE(result.errorMessage.find("module '?'") == std::string::npos);
    REQUIRE(result.errorMessage.find("line 2:1") != std::string::npos);
    REQUIRE(result.errorMessage.find("line 3:") == std::string::npos);
}

TEST_CASE("typesuffix - unknown suffix is a parse error", "[generics][typesuffix]") {
    // Fresh (non-shared) runtime so no prior #typesuffix registration is in
    // scope: `int!` with no directive must not parse as a type.
    auto result = Runtime().tryTypeCheck(R"(
        function main() -> int {
            int! a = [1, 2, 3];
            return 0;
        }
    )");
    REQUIRE_FALSE(result.success);
}

// The type parameters after the name, not after `function`. A marker or a hook in front of a
// declaration that does not parse has nothing to mark: it crashed the compiler.
TEST_CASE("a marked function that does not parse is an error, not a crash", "[generics][parser]") {
    for (const char* marker : {"#inline", "#noinline", "#nodiscard", "export #inline",
                               "#on_entry", "#on_exit"}) {
        const std::string source = std::string(marker) +
            " function f<T>(T a) -> T { return a; }\nfunction main() -> int { return 0; }\n";
        INFO(source);
        auto result = Runtime().tryTypeCheck(source.c_str());
        REQUIRE_FALSE(result.success);
        INFO(result.errorMessage);
        REQUIRE(result.errorMessage.find("line 1:") != std::string::npos);
    }
}

// `const` on a GENERIC parameter. Two halves, and both are load-bearing: the
// first is the capability, the second is the reason the capability is safe.
//
// Compile-artifact cases, so they belong here rather than in
// generics_selftest.phorm -- the negative half cannot be a selftest at all,
// because a selftest that fails to compile fails the sweep.

TEST_CASE("const on a generic parameter accepts a non-const argument",
          "[generics][const]") {
    Runtime rt;
    auto result = rt.run(R"(
import array;
struct<T> View { T* ptr; size_t length; };
function<T> sum2(const View<T> v) -> T { return v.ptr[0] + v.ptr[1]; }
function main() -> int {
    int[] xs; push(xs, 10); push(xs, 20);
    View<int> v; v.ptr =@ &xs[0]; v.length = 2;
    return sum2(v);
}
)", g_testOptLevel);
    // Deduction strips the parameter's const and substituteType rebuilds it;
    // otherwise the concrete signature stays generic and scores -1 ("No matching
    // overload ... Available: sum2(const View<$0>)").
    REQUIRE(result.has_value());
    REQUIRE(*result == 30);
}

// The parameter's own fields: const is shallow, so `v.ptr[0] = ...` writes what the view
// points at and is allowed, as through C++'s `const std::span<T>`.
TEST_CASE("a const generic parameter still rejects writes to it",
          "[generics][const]") {
    Runtime rt;
    auto result = rt.run(R"(
import array;
struct<T> View { T* ptr; size_t length; };
function<T> bad_write(const View<T> v) -> void { v.length = 1; }
function main() -> int {
    int[] xs; push(xs, 1); push(xs, 2);
    View<int> v; v.ptr =@ &xs[0]; v.length = 2;
    bad_write(v);
    return 0;
}
)", g_testOptLevel);
    // The call is what instantiates T=int; an uninstantiated generic body is
    // never checked, so a version of this test that does not CALL bad_write
    // passes whether or not const is enforced.
    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("const on an unresolved type is a diagnostic, not a compiler crash",
          "[generics][const]") {
    // `registerConst` builds its symbol from `base->name`, so `parseType` must
    // null-check `base` BEFORE calling it: otherwise a const type whose base did
    // not resolve null-dereferences inside the compiler (`ISymbol::c_str`) merely
    // by being DECLARED -- no error, no location, no recovery. A builtin always
    // resolves, so `const int` cannot show it.
    //
    // Uses a deliberately unknown type name, and does not need to call the
    // function: declaring it is enough.
    auto result = Runtime().tryTypeCheck(R"(
        function f(const NoSuchTypeHere s) -> int { return 1; }
        function main() -> int { return 0; }
    )");
    REQUIRE_FALSE(result.success);
}

// ---------------------------------------------------------------------------
// Non-type template parameters on STRUCTS: `struct<T, size_t N>`.
//
// Functions take a value param (`function<T, size_t N> f(T<N> buf)`), where N
// is INFERRED from an argument's length. A struct is given N directly, a
// different binding direction with its own wiring. The value
// travels as a type (a VALUE_CONST) so that every specialization cache, mangled
// name and genericTypeArgs list keeps working on vector<TypeInfo*> unchanged.
// ---------------------------------------------------------------------------

// A specialization's value parameter is a local of its body (an injected `size_t N = 3;`),
// so a script global of the same name must not reach it. IRGen's constant fold looked the
// bare name up among the unit's globals and took the script's `const i64 N = 37`, so the
// loop bound became 37: here a sum over three elements, and array's `Array(const T<N>)`,
// which a global string array's initializer calls, copied 37 strings out of a 3-element
// buffer (findings_queue 2026-11-03).
TEST_CASE("a value parameter shadows a script const of the same name", "[generics][nttp]") {
    Runtime rt;
    auto result = rt.run(R"(
import std;
const i64 N = 37;
const string[] WORDS = ["vadd", "vsub", "vmul"];
function<size_t N> count_to(int<N> buf) -> int {
    int s = 0;
    for (size_t i = 0; i < N; ++i) { s += buf[i]; }
    return s;
}
function main() -> int {
    int<3> b;
    b[0] = 1;
    b[1] = 2;
    b[2] = 4;
    if (count_to(b) != 7) { return 1; }
    if (len(WORDS) != 3 || WORDS[2] != "vmul") { return 2; }
    return int(N) - 37;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("a struct takes a non-type parameter and lays out its buffer",
          "[generics][nttp]") {
    Runtime rt;
    auto result = rt.run(R"(
struct<T, size_t N> Box { T<N> items; size_t count; };
function main() -> int {
    Box<int, 4> b;
    b.items[0] = 11;
    b.items[3] = 44;
    return b.items[0] + b.items[3];
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 55);
}

TEST_CASE("the value argument is part of the TYPE, not erased",
          "[generics][nttp]") {
    Runtime rt;
    auto result = rt.run(R"(
struct<T, size_t N> Box { T<N> items; size_t count; };
function main() -> int {
    return int(sizeof<Box<int, 8>>() - sizeof<Box<int, 4>>());
}
)", g_testOptLevel);
    // Two specializations differing only in the VALUE must be distinct types
    // with distinct layouts. 8 ints vs 4 ints is a 16-byte difference; an erased
    // or shared specialization would make this 0.
    REQUIRE(result.has_value());
    REQUIRE(*result == 16);
}

TEST_CASE("a generic function deduces a struct's value parameter",
          "[generics][nttp]") {
    Runtime rt;
    auto result = rt.run(R"(
struct<T, size_t N> Box { T<N> items; size_t count; };
function<T, size_t N> cap(Box<T, N>* b) -> size_t { return N; }
function main() -> int {
    Box<int, 4> b;
    Box<int, 8> c;
    return int(cap(b) * 10 + cap(c));
}
)", g_testOptLevel);
    // Deduction pairs `Box<$0, $vp:0>` against `Box<int, 4>` through the ordinary
    // genericTypeArgs recursion; N is then injected into the body as a comptime
    // const, so it is usable as a VALUE and not merely as a buffer length.
    REQUIRE(result.has_value());
    REQUIRE(*result == 48);
}

// `null` converts to every pointer, so it settles no type parameter: a T* given null takes T
// from the other arguments. Unifying T with null's pointee (void) would refuse the call, unless
// an earlier call had already specialized the generic for the same T -- whether the call
// compiles would depend on what came before it.
TEST_CASE("a generic's T* takes null, T deduced from the other arguments", "[generics]") {
    Runtime rt;
    auto result = rt.run(R"(
struct Box { int v; }
function<T> one(T a, T* work) -> int { return work ==@ null ? 1 : 2; }
function<T, O> two(O op, T a, T* work) -> int { return work ==@ null ? 10 : 20; }
function main() -> int {
    Box b;
    double d = 1.0;
    return one(1.0, null) + two(b, 1.0, null) + two(b, 1.0, &d);
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 1 + 10 + 20);
}

TEST_CASE("a generic's T* given only null cannot deduce T", "[generics]") {
    Runtime rt;
    auto result = rt.run(R"(
function<T> only(T* p) -> int { return p ==@ null ? 1 : 2; }
function main() -> int { return only(null); }
)", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

// A generic DESTRUCTOR over an NTTP struct is covered by
// `scripts/selftests/pool_selftest.phorm` rather than here. It asserts the real
// property -- a pool of 50 strings returns `alloc_live_count` to its baseline --
// across every gate configuration, which is stronger than counting destructor
// calls.
//
// What it pins: the ctor/dtor templates bind a TYPE-side value param, or the
// user destructor never specializes and the type silently gets only the
// compiler's automatic field cleanup, leaking every heap shelf; and the user
// destructor must NOT also destroy the inline buffer, which is a managed field
// the compiler already cleans up (doing both destroys those elements twice and
// crashes).

TEST_CASE("an operator can take a struct's value parameter",
          "[generics][nttp]") {
    Runtime rt;
    auto result = rt.run(R"(
struct<T, size_t N> Bag { T<N> items; size_t n; };
operator<T, size_t N> [] (Bag<T, N>* b, size_t i) -> T* {
    return T*(&b.items) +@ i;
}
function main() -> int {
    Bag<int, 4> b;
    b[2] = 77;
    return b[2];
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 77);
}

TEST_CASE("member access through a pointer-to-const struct",
          "[structs][const]") {
    Runtime rt;
    auto result = rt.run(R"(
struct Plain { size_t n; };
function readit(const Plain* p) -> size_t { return p.n; }
function main() -> int {
    Plain p; p.n = 7;
    return int(readit(&p));
}
)", g_testOptLevel);
    // Nothing generic here. IRGen must unwrap a const on a POINTER's pointee as
    // on the OBJECT: otherwise `const Plain*` reaches the struct/enum kind checks
    // as CONST_ and every field access on it dies as "Member access on
    // non-struct/non-enum type" -- with nothing in the message naming const. A
    // const parameter taken BY VALUE is covered by the top-level unwrap.
    REQUIRE(result.has_value());
    REQUIRE(*result == 7);
}

TEST_CASE("a zero-length buffer field is complete, not incomplete",
          "[structs][buffers]") {
    Runtime rt;
    auto result = rt.run(R"(
struct Z { int<0> b; size_t n; };
function main() -> int {
    Z z; z.n = 5;
    return int(sizeof<Z>()) * 100 + int(z.n);
}
)", g_testOptLevel);
    // Treating ANY field of size 0 as an unfinished type, `finalizeStruct` would
    // defer a struct holding a `T<0>` forever: it never gets a size (sizeof 0
    // despite the size_t) and stays in `deferredTypes_` past the end of the
    // compile, leaving a raw TypeInfo* that the next registry reset frees and
    // the next finalize writes through.
    //
    // Size 0 alone cannot decide it, because size 0 is also the sentinel for a
    // buffer whose length is not known YET; the discriminators are
    // `valueParamIndex` and `sizeExpr`, which mark exactly those cases.
    //
    // Nothing generic here -- a plain struct reproduces it.
    REQUIRE(result.has_value());
    REQUIRE(*result == 805);
}

TEST_CASE("an enum takes a non-type parameter too",
          "[generics][nttp]") {
    Runtime rt;
    auto result = rt.run(R"(
enum<T, size_t N> Buf { empty, filled(T<N>) };
function main() -> int {
    Buf<int, 4> b = Buf<int, 4>::empty();
    int distinct = (sizeof<Buf<int,4>>() != sizeof<Buf<int,8>>()) ? 1 : 0;
    int tagok = (b.tag == Buf<int,4>::empty) ? 1 : 0;
    return distinct * 10 + tagok;
}
)", g_testOptLevel);
    // `enum<T, size_t N>` parses as `struct<T, size_t N>` does, rather than
    // failing with "Expected '>' after type parameters", which names the wrong
    // thing entirely. The sizeof
    // half matters as much as the parse half -- it is what shows the value
    // reached type identity rather than being accepted and dropped.
    REQUIRE(result.has_value());
    REQUIRE(*result == 11);
}

TEST_CASE("an NTTP generic nests inside another NTTP generic",
          "[generics][nttp]") {
    Runtime rt;
    auto result = rt.run(R"(
struct<T, size_t N> Inner { T<N> buf; u8 pad; };
struct<T, size_t N> Outer { Inner<T, N> in; u8 info; };
function<T, size_t N> cap(Outer<T, N>* o) -> size_t { return N; }
function main() -> int {
    Outer<int, 4> o;
    o.in.buf[2] = 42;
    int sized    = (sizeof<Outer<int,4>>() > 0) ? 1 : 0;
    int distinct = (sizeof<Outer<int,4>>() != sizeof<Outer<int,16>>()) ? 1 : 0;
    int deduced  = (cap(o) == 4) ? 1 : 0;
    return sized * 100 + distinct * 10 + deduced + o.in.buf[2];
}
)", g_testOptLevel);
    // A struct records its value params in the shared TYPE-param space as `$1`,
    // so inside a struct body `Inner<T, N>` must not resolve N through
    // valueParamScope_ to the FUNCTION-side placeholder `$vp:1`: substitution
    // would look up a key the bindings never carry, leave `Inner<int, $vp:1>`
    // partial at size 0, and the outer struct the same way. Silent: no
    // diagnostic, just a zero-size type.
    //
    // Enums and unions behave identically, which shows it is about the NESTING
    // rather than the aggregate kind.
    REQUIRE(result.has_value());
    REQUIRE(*result == 153);   // 100 + 10 + 1 + 42
}

// Generic unions. A union is an enum with no tag, so these ride the same
// machinery generic enums already used; the union-specific COMPILE ERRORS have
// to keep applying to the generic form, which is what these pin. They live here
// rather than in the selftest because a selftest that fails to compile fails the
// sweep.

TEST_CASE("Union: generic union .tag access is still a compile error", "[union][generics]") {
    Runtime rt;
    auto result = rt.run(R"(
union<T> Value { i(T), d(double) };
function main() -> int {
    Value<int> v = Value<int>::i(42);
    int t = v.tag;
    return t;
}
)", g_testOptLevel);
    // A union has no tag by construction, generic or not.
    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("Union: generic variant without payload is still a compile error", "[union][generics]") {
    Runtime rt;
    auto result = rt.run(R"(
union<T> Bad { a, b(T) };
function main() -> int { return 0; }
)", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("a generic union overlays its arms", "[union][generics]") {
    Runtime rt;
    auto result = rt.run(R"(
union<T> U { a(T), b(i64) };
function main() -> int {
    U<i64> u = U<i64>::a(i64(0));
    u.b = i64(1234);
    // Same bytes: writing `b` must be visible through `a`. An enum would keep a
    // tag and these would be independent.
    return (u.a == i64(1234)) ? 1 : 0;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 1);
}

TEST_CASE("a function keeps its vreg classes when another body is generated in its middle",
          "[generics][irgen]") {
    // A lambda's body is generated nested inside main's, the same way a specialization
    // built on demand is. IRGen classes every vreg it mints, so after IRGen every virtual
    // register main mentions must have a class. A nested body carrying off the outer
    // function's classes at its own finalize would leave main without its early ones;
    // for an on-demand specialization, whether that happens in a parallel compile
    // depends on whether another thread built the spec first.
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
function main() -> int {
    int a = 3;
    int b = a * 7;
    auto inc = lambda(int x) -> int { return x + 1; };
    int c = inc(b);
    return c == 22 ? 0 : 1;
}
)");
    REQUIRE(ir);
    REQUIRE(ir->mainFunction);
    const Function& main = *ir->mainFunction;
    int mentioned = 0;
    int unclassed = 0;
    std::string firstUnclassed;
    for (const auto& block : main.blocks) {
        for (const Instruction& in : block->instructions) {
            VRegList regs;
            InstrAccess::getUses(in, regs);
            regs.push_back(InstrAccess::getDef(in));
            for (VReg v : regs) {
                if (v == NO_REG || !x64::isVirtualReg(v)) continue;
                ++mentioned;
                if (main.typeOf(v).known) continue;
                if (unclassed++ == 0)
                    firstUnclassed = "v" + std::to_string(v.num()) + " in " + renderInstr(in);
            }
        }
    }
    INFO("first unclassed: " << firstUnclassed);
    CHECK(mentioned > 0);
    CHECK(unclassed == 0);
}

// A generic function whose `<...>` does not parse as template arguments: the parser reads a
// comparison and leaves the bare name, which must not be reported as "Undefined variable"
// (advising a declaration that exists). The error names the generic and the reason.
TEST_CASE("a generic function used with unreadable template arguments says so",
          "[generics][diagnostic]") {
    Runtime rt;
    auto result = rt.run(R"(
        #noinline function<size_t N> total(i64 base) -> i64 { return base + i64(N); }
        function main() -> int { i64 side = 4; return int(total<side>(10)); }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    CHECK(rt.diag.hasError("'total' is a generic function, used without template arguments"));
    CHECK_FALSE(rt.diag.hasError("Undefined variable 'total'"));
}

// A generic called with explicit template arguments ABOVE its definition, as an ordinary
// function may be. `name<` is read as template arguments only for a known generic, so the
// parser learns every generic's name first: known only once its declaration is parsed, the call
// would become a comparison and fail as a cascade of "Expected ')'".
TEST_CASE("a generic is callable with template arguments before its definition", "[generics]") {
    auto result = Runtime().run(R"(
        function first(i64 x) -> i64 { return later<i64, 3>(x) + later<i64, 4>(x); }
        function<T, size_t N> later(T x) -> T { return x * T(N); }
        function main() -> int { return int(first(5)) - 35; }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// A named integer constant is a value template argument wherever a literal is: a buffer
// length, an explicit argument, an #if. Declared after its use (as any global may be) and
// derived from another constant.
TEST_CASE("a named constant is a value template argument", "[generics][comptime]") {
    auto result = Runtime().run(R"(
        const i64 TWICE = SIDE * 2;
        #noinline function<size_t N> total(i64 base) -> i64 { return base + i64(N); }
        #if (SIDE == 4)
        function side_seen() -> int { return 0; }
        #else
        function side_seen() -> int { return 100; }
        #endif
        function main() -> int {
            double<SIDE> buf;
            buf[3] = 1.5;
            const i64 a = total<SIDE>(10);
            const i64 b = total<LATER>(0);
            const i64 c = total<TWICE>(0);
            return int(a - 14) + int(b - 5) + int(c - 8) + side_seen()
                 + int(sizeof<double<SIDE> >()) - 32 + int(sizeof<i64<TWICE> >()) - 64
                 + (buf[3] == 1.5 ? 0 : 1000);
        }
        const i64 LATER = 5;
        const i64 SIDE = 4;
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// A buffer's `len` is its element count, which is in its type, so it is a constant wherever one
// is needed: a struct field's buffer sized by the table it parallels, in an expression, the table
// declared before the struct and after it, and in an #assert. The tables are buffers (a language
// type), never an Array (a library one, of which the compiler knows nothing).
TEST_CASE("len of a const buffer is a constant", "[generics][comptime]") {
    auto result = Runtime().run(R"(
        struct P { int a; }
        const P<3> PS = [P{1}, P{2}, P{3}];
        const char*<2> NAMES = ["a", "b"];
        struct R {
            int<len(PS)> xs;
            int<len(PS) * len(NAMES)> grid;
            int tail;
        }
        struct Early {
            i64<len(LATE) + 1> ys;
        }
        const int<2> LATE = [4, 5];
        #assert(len(PS) * len(NAMES) == 6);
        function main() -> int {
            R r;
            r.xs[2] = 7;
            r.grid[5] = 8;
            r.tail = 9;
            return int(sizeof<R>()) - 40 + int(sizeof<Early>()) - 24
                 + (r.xs[2] == 7 && r.grid[5] == 8 && r.tail == 9 ? 0 : 100);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// An imported const buffer's `len`, qualified and not, as a buffer length: its type comes from
// the module's interface.
TEST_CASE("len of an imported const buffer is a constant", "[generics][comptime][module]") {
    const std::string modPath = (testTempDir() / "named_buffer_mod.pmod").string();
    REQUIRE(compileModuleFromSource(R"(
        export const int<4> TABLE = [1, 2, 3, 4];
    )", "named_buffer_mod", modPath, g_testOptLevel));
    Runtime rt;
    rt.addModuleSearchPath(testTempDir());
    auto result = rt.run(R"(
        import named_buffer_mod;
        struct R {
            double<len(TABLE)> a;
            double<len(named_buffer_mod.TABLE)> b;
        }
        function main() -> int { return int(sizeof<R>()) - 64; }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// A const auto table of another module's constants, qualified and not, sizes a struct field.
TEST_CASE("len of a const auto table of imported constants is a constant", "[generics][comptime][module]") {
    const std::string modPath = (testTempDir() / "named_terms_mod.pmod").string();
    REQUIRE(compileModuleFromSource(R"(
        export const i64 K_ONE = 22;
        export const i64 K_TWO = 25;
    )", "named_terms_mod", modPath, g_testOptLevel));
    Runtime rt;
    rt.addModuleSearchPath(testTempDir());
    auto result = rt.run(R"(
        import named_terms_mod;
        const auto TERMS = [K_ONE, K_TWO, named_terms_mod.K_ONE];
        struct R { double<len(TERMS)> of; }
        function main() -> int { return int(sizeof<R>()) - 24 + int(TERMS[1]) - 25 + int(TERMS[2]) - 22; }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// A struct field whose buffer length does not fold is reported, as a variable's is, never left
// a struct of no size (sizeof read 0 and every write to it ran out of bounds).
TEST_CASE("a struct field's buffer length that does not fold is an error", "[generics][comptime]") {
    auto result = Runtime().run(R"(
        int notConst = 3;
        struct R {
            int<notConst> xs;
            int tail;
        }
        function main() -> int { R r; return 0; }
    )", g_testOptLevel);
    CHECK_FALSE(result.has_value());
}

// The same for an enum's payload, and for the inner length of a nested buffer: neither was
// folded or reported, and the declaration had no size.
TEST_CASE("an enum payload's and a nested buffer's length that does not fold is an error", "[generics][comptime]") {
    const char* decls[] = {
        "enum Bad { none, some(double<n>) }",
        "double<2><n> grid;",
        "struct R { double<2><n> grid; }",
    };
    for (const char* decl : decls) {
        CAPTURE(decl);
        const std::string src = std::string("int n = 3;\n") + decl + "\nfunction main() -> int { return 0; }\n";
        CHECK_FALSE(Runtime().run(src.c_str(), g_testOptLevel).has_value());
    }
}

// Nested lengths across a module's interface: a generic's, folded in the importer; a constant's;
// and an enum payload sized by an auto table, typed only in the checker's pass.
TEST_CASE("nested buffer lengths cross a module boundary", "[generics][comptime][module]") {
    const std::string modPath = (testTempDir() / "nested_length_mod.pmod").string();
    REQUIRE(compileModuleFromSource(R"(
        export const int N = 4;
        const auto TABLE = [1.0, 2.0, 3.0];
        export struct<T, size_t C> Grid { T<3><C> cell; T<2><C + 1> edge; T tail; }
        export struct Fixed { double<3><N + 1> cell; double tail; }
        export enum Held { none, some(double<2><len(TABLE)>) }
        export function last(const double<3><N + 1>* a) -> double { return a[0][2][4]; }
    )", "nested_length_mod", modPath, g_testOptLevel));
    Runtime rt;
    rt.addModuleSearchPath(testTempDir());
    auto result = rt.run(R"(
        import nested_length_mod;
        enum Same { none, some(double<2><3>) }
        function main() -> int {
            Grid<double, 5> g;
            g.tail = 7.0;
            g.cell[2][4] = 1.0;
            g.edge[1][5] = 2.0;
            Fixed f;
            f.tail = 7.0;
            f.cell[2][4] = 3.0;
            const bool kept = g.tail == 7.0 && f.tail == 7.0 && g.cell[2][4] == 1.0 && last(&f.cell) == 3.0;
            return int(sizeof<Grid<double, 5>>()) - 224 + int(sizeof<Fixed>()) - 128
                 + int(sizeof<Held>()) - int(sizeof<Same>()) + (kept ? 0 : 1000);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// An imported constant, qualified and not, as a value argument and as a buffer length --
// including one written inside the module's generic and folded in the importer. A constant
// the module did not export reaches the module's own code (its generic, specialized here)
// and nothing else: the importer naming it is an error.
TEST_CASE("an imported named constant is a value template argument", "[generics][comptime][module]") {
    const std::string modPath = (testTempDir() / "named_const_mod.pmod").string();
    REQUIRE(compileModuleFromSource(R"(
        export const i64 TILE = 6;
        const i64 HIDDEN = 3;
        export function<size_t N> scaled(i64 x) -> i64 { return x * i64(N); }
        export function<T> tile_bytes(T v) -> i64 {
            T<TILE> t;
            T<HIDDEN> h;
            return i64(sizeof<T<TILE> >()) + i64(sizeof<T<HIDDEN> >()) * 100;
        }
    )", "named_const_mod", modPath, g_testOptLevel));
    {
        Runtime rt;
        rt.addModuleSearchPath(testTempDir());
        auto result = rt.run(R"(
            import named_const_mod;
            function main() -> int {
                double<TILE> a;
                double<named_const_mod.TILE> b;
                const i64 x = scaled<TILE>(2);
                const i64 y = scaled<named_const_mod.TILE>(1);
                return int(x - 12) + int(y - 6) + int(sizeof<double<TILE> >()) - 48
                     + int(tile_bytes(i64(1)) - 2448);
            }
        )", g_testOptLevel);
        REQUIRE(result.has_value());
        CHECK(result.value() == 0);
    }
    {
        Runtime rt;
        rt.addModuleSearchPath(testTempDir());
        auto result = rt.run(R"(
            import named_const_mod;
            function main() -> int { double<HIDDEN> h; return 0; }
        )", g_testOptLevel);
        CHECK_FALSE(result.has_value());
    }
}

// A constant made of the length of the module's auto table (`len(EDGES) + 1`): the parser cannot
// fold it (the table is typed only by the checker), so its value reached no interface, and the
// importer's `double<BUY_INS>` was "not a compile-time constant".
TEST_CASE("an imported constant of an auto table's length sizes a buffer", "[generics][comptime][module]") {
    const std::string modPath = (testTempDir() / "auto_len_const_mod.pmod").string();
    REQUIRE(compileModuleFromSource(R"(
        const auto EDGES = [30.0, 50.0, 90.0, 110.0];
        export const size_t BUY_INS = len(EDGES) + 1;
    )", "auto_len_const_mod", modPath, g_testOptLevel));
    Runtime rt;
    rt.addModuleSearchPath(testTempDir());
    auto result = rt.run(R"(
        import auto_len_const_mod;
        struct Seating { double<BUY_INS> share; }
        function main() -> int {
            Seating s;
            i64<BUY_INS * 2> both;
            return int(len(s.share)) - 5 + int(len(both)) - 10;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// A generic struct's CONVERTING constructor has a type parameter of its own: U comes from the
// argument, never from `Box<double>`. Specializing the struct's constructors from each
// `Box<...>`'s own type arguments alone would leave this one with `$1` and its body failing to
// check ("Cannot cast 'const $1' to 'double'") at a declaration that never calls it.
TEST_CASE("a generic struct's converting constructor deduces its own type parameter", "[generics]") {
    auto result = Runtime().run(R"(
        struct<T> Box { T v; }
        function<T, U> Box(const Box<U>* src) -> Box<T> { Box<T> r; r.v = T(src.v); return r; }
        function main() -> int {
            Box<double> a;
            a.v = 2.75;
            Box<float> b = Box<float>(&a);
            Box<i64> c = Box<i64>(&a);
            return (b.v == 2.75f ? 0 : 1) + (c.v == 2 ? 0 : 2);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// Explicit type arguments to a name with several generic overloads in one module: the
// arguments choose, as without explicit arguments. Constructors and plain functions alike,
// including an overload the explicit arguments bind completely beside one they bind in part.
// Not "Ambiguous generic function 'Box' defined in modules: (local), (local)".
TEST_CASE("explicit type arguments choose among a module's generic overloads", "[generics]") {
    auto result = Runtime().run(R"(
        struct<T> Box { T v; }
        function<T> Box(i64 n) -> Box<T> { Box<T> r; r.v = T(n); return r; }
        function<T, U> Box(const Box<U>* src) -> Box<T> { Box<T> r; r.v = T(src.v) + T(1); return r; }
        function<T> make(i64 n) -> T { return T(n) * T(2); }
        function<T, U> make(const Box<U>* src) -> T { return T(src.v) * T(3); }
        function main() -> int {
            const Box<double> a = Box<double>(4);
            const Box<float> b = Box<float>(&a);
            const double m = make<double>(5);
            const i64 n = make<i64>(&a);
            return (a.v == 4.0 ? 0 : 1) + (b.v == 5.0f ? 0 : 2) + (m == 10.0 ? 0 : 4) + (n == 12 ? 0 : 8);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// A call with explicit type arguments binds its arguments as any other call does. The
// specialization was committed unchecked, so a fixed buffer reached a T* parameter: no
// buffer-to-pointer conversion exists, the argument lowered to a null pointer, and the
// callee's first store faulted at address 0 (store<double>(buf, ...) with double<48> buf).
TEST_CASE("explicit type arguments do not bind a buffer to a pointer parameter", "[generics][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        function<T> store(T* buf, i64 b, T v) -> void { buf[b] = v; }
        function main() -> int {
            double<8> cfrc;
            store<double>(cfrc, 1, 2.0);
            return 0;
        }
    )");
    REQUIRE(rt.diag.hasError("Argument type mismatch: expected 'double*' but got 'double<8>'"));
}

// The overloads must be ONE module's for the arguments to choose: two modules' generics of
// one name, called unqualified with explicit arguments, are still ambiguous.
TEST_CASE("explicit type arguments do not choose between two modules' generics", "[generics][module]") {
    const std::string pathA = (testTempDir() / "explicit_overload_a.pmod").string();
    const std::string pathB = (testTempDir() / "explicit_overload_b.pmod").string();
    REQUIRE(compileModuleFromSource(R"(
        export function<T> pick(i64 n) -> T { return T(n); }
    )", "explicit_overload_a", pathA, g_testOptLevel));
    REQUIRE(compileModuleFromSource(R"(
        export function<T> pick(i64 n) -> T { return T(n) + T(1); }
    )", "explicit_overload_b", pathB, g_testOptLevel));
    Runtime rt;
    rt.addModuleSearchPath(testTempDir());
    auto result = rt.run(R"(
        import explicit_overload_a;
        import explicit_overload_b;
        function main() -> int { return int(pick<i64>(3)); }
    )", g_testOptLevel);
    CHECK_FALSE(result.has_value());
}

// A bare call that two modules' generics fit equally well is ambiguous, as two modules' plain
// functions are, and so is one the unit's own generic and an import's fit. A qualified call is
// answered by the generic it names. A better fit in one module is no tie.
TEST_CASE("a bare call to two modules' generics is ambiguous", "[generics][module]") {
    const std::string pathA = (testTempDir() / "generic_tie_a.pmod").string();
    const std::string pathB = (testTempDir() / "generic_tie_b.pmod").string();
    REQUIRE(compileModuleFromSource(R"(
        export function<T> scaled(const T x) -> T { return x * 3; }
        export function<T> depth(const T x) -> int { return 1; }
        export function<T, U> widen(const U x) -> T { return T(x) + T(1); }
        export struct TieBox { int v; }
        export operator<T> + (const TieBox b, const T x) -> int { return b.v; }
    )", "generic_tie_a", pathA, g_testOptLevel));
    REQUIRE(compileModuleFromSource(R"(
        export function<T> scaled(const T x) -> T { return x * 4; }
        export function<T> depth(T* x) -> int { return 2; }
        export function<T, U> widen(const U x) -> T { return T(x) + T(2); }
    )", "generic_tie_b", pathB, g_testOptLevel));
    auto runWith = [](const std::string& program, std::string& err) {
        Runtime rt;
        rt.addModuleSearchPath(testTempDir());
        OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
        auto result = rt.run(program.c_str(), g_testOptLevel);
        err = capture.err();
        return result;
    };
    const std::string both = "import generic_tie_a;\nimport generic_tie_b;\n";
    const std::string own = "import generic_tie_a;\nfunction<T> scaled(const T x) -> T { return x * 5; }\n";
    std::string err;
    SECTION("two imports") {
        auto result = runWith(both + "function main() -> int { return scaled(2); }", err);
        INFO(err);
        REQUIRE_FALSE(result.has_value());
        CHECK(err.find("Ambiguous call to 'scaled'") != std::string::npos);
        CHECK(err.find("[generic_tie_a]") != std::string::npos);
        CHECK(err.find("[generic_tie_b]") != std::string::npos);
        CHECK(err.find("Ambiguous") == err.rfind("Ambiguous"));   // reported once
    }
    SECTION("the unit's own and an import") {
        auto result = runWith(own + "function main() -> int { return scaled(2); }", err);
        INFO(err);
        REQUIRE_FALSE(result.has_value());
        CHECK(err.find("Ambiguous call to 'scaled'") != std::string::npos);
    }
    SECTION("leading type arguments given, the rest deduced") {
        auto result = runWith(both + "function main() -> int { return int(widen<i64>(2)); }", err);
        INFO(err);
        REQUIRE_FALSE(result.has_value());
        CHECK(err.find("Ambiguous generic function 'widen'") != std::string::npos);
    }
    SECTION("an operator") {
        auto result = runWith("import generic_tie_a;\n"
                              "operator<T> + (const TieBox b, const T x) -> int { return b.v + 1; }\n"
                              "function main() -> int { TieBox b; return b + 3; }", err);
        INFO(err);
        REQUIRE_FALSE(result.has_value());
        CHECK(err.find("Ambiguous") != std::string::npos);
    }
    SECTION("each named by its module") {
        auto result = runWith(both + "function main() -> int { return generic_tie_a.scaled(2) * 100 + "
                                     "generic_tie_b.scaled(2); }", err);
        INFO(err);
        REQUIRE(result.has_value());
        CHECK(*result == 608);
    }
    SECTION("the unit's own by a leading dot, the import's by its module") {
        auto result = runWith(own + "function main() -> int { return .scaled(2) * 100 + "
                                    "generic_tie_a.scaled(2); }", err);
        INFO(err);
        REQUIRE(result.has_value());
        CHECK(*result == 1006);
    }
    SECTION("explicit type arguments on a named one") {
        auto result = runWith(both + "function main() -> int { return int(generic_tie_a.widen<i64>(2)) * 100 + "
                                     "int(generic_tie_b.widen<i64>(2)) * 10 + generic_tie_b.scaled<int>(2); }", err);
        INFO(err);
        REQUIRE(result.has_value());
        CHECK(*result == 348);
    }
    SECTION("explicit type arguments through an alias and a leading dot, and a comparison left alone") {
        auto result = runWith("import generic_tie_a as ta;\nfunction<T> scaled(const T x) -> T { return x * 5; }\n"
                              "struct Pair { int widen; }\n"
                              "function main() -> int { Pair p; p.widen = 1; int n = p.widen < 2 ? 1000 : 0; "
                              "return n + .scaled<int>(2) * 10 + ta.scaled<int>(2); }", err);
        INFO(err);
        REQUIRE(result.has_value());
        CHECK(*result == 1106);
    }
    SECTION("the qualifier holds inside a backtick string") {
        auto result = runWith("import string;\n" + own +
                              "function main() -> int { string s = `{.scaled(2)} {generic_tie_a.scaled(2)}`; "
                              "return s == \"10 6\" ? 1 : 0; }", err);
        INFO(err);
        REQUIRE(result.has_value());
        CHECK(*result == 1);
    }
    SECTION("the more specialized of two modules' is chosen") {
        auto result = runWith(both + "function main() -> int { int v = 1; int* p = &v; return depth(p) * 10 + "
                                     "generic_tie_a.depth(p); }", err);
        INFO(err);
        REQUIRE(result.has_value());
        CHECK(*result == 21);
    }
}

// A specialized ctor whose body holds a backtick string drains the pending ctor/dtor queue from
// inside the drain (the `#literal` handler's operand is checked first), and that inner drain
// must not meet the entries the outer one has already taken out of the queue: Box's ctor queued
// behind Holder<double>'s Array<double> lifecycle would crash the checker.
TEST_CASE("a ctor specialized behind others may hold a backtick string", "[generics][exec]") {
    auto result = Runtime().run(R"(
        import std;
        struct<T> Box { T[] v; }
        function<T> Box(T zero, double mu) -> Box<T> {
            if (mu < 0.0) { panic(`Box: mu {mu}`); }
            Box<T> b;
            push(b.v, zero);
            return b;
        }
        struct<T> Holder { T[] a; Box<T> b; }
        function main() -> int {
            Holder<double> h;
            h.b = Box(7.0, 0.5);
            return int(h.b.v[0]);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 7);
}

// `T x = T();` runs T's default constructor (reference ch06, "Universal Zero-Initialization"),
// and in a generic body it did not parse: `T(` was taken for a cast, which needs an operand.
// At a struct it is the struct's default constructor; at a number, bool, char or pointer it
// is the zero `T x;` gives, there being no constructor to call.
TEST_CASE("T() in a generic body is T's default value", "[generics][exec]") {
    auto result = Runtime().run(R"(
        struct Cell { int a; }
        function Cell() -> Cell { Cell c; c.a = 5; return c; }
        function<T> fresh() -> T { T v = T(); return v; }
        function main() -> int {
            int n = fresh<int>();
            double d = fresh<double>();
            bool b = fresh<bool>();
            int* p = fresh<int*>();
            Cell c = fresh<Cell>();
            if (n != 0 || d != 0.0 || b || p !=@ null) { return 1; }
            return c.a;   // 5: the constructor ran
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 5);
}

// A simple enum is a tag in a register, and its zero is its first variant, as `T x;` gives:
// json_derive reads an array of enums into `T()` elements (mma's `Element[]`).
TEST_CASE("T() at a simple enum is its first variant", "[generics][exec]") {
    auto result = Runtime().run(R"(
        import array;
        enum Mode : u8 { once, loop, pingpong }
        function<T> fresh() -> T { T v = T(); return v; }
        function<T> overwrite(T* v) -> void { *v = T(); }
        function main() -> int {
            Mode m = fresh<Mode>();
            if (m != Mode::once) { return 1; }
            Mode n = Mode::pingpong;
            overwrite(&n);
            if (n != Mode::once) { return 2; }
            Mode[] ms;
            ms.push(Mode::loop);
            ms.push(fresh<Mode>());
            return ms[1] == Mode::once ? 0 : 3;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// An enum with a payload is an aggregate, not a register value: refused, naming what has one.
TEST_CASE("T() at a payload enum names what has a default value", "[generics]") {
    Runtime rt;
    auto result = rt.run(R"(
        enum Shape : u8 { dot, circle(int) }
        function<T> fresh() -> T { T v = T(); return v; }
        function main() -> int { Shape s = fresh<Shape>(); return 0; }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    CHECK(rt.diag.hasError("has no default value: only a struct, a number, bool, char, an enum without "
                           "payloads or a pointer does"));
}

// A generic an overload resolution considers and does not choose leaves no diagnostic: it is
// ranked by its signature and specialized only if picked. Specialized to be ranked, its body
// was checked, and a body that refuses its type (`#assert(false, ...)` as a "no overload for
// this type" guard) failed a call the concrete overload answered. A non-const argument to a
// `const` parameter is what makes the concrete one inexact, so the generic is ranked at all.
TEST_CASE("a generic overload the call does not choose is not specialized", "[generics][exec]") {
    auto result = Runtime().run(R"(
        struct Doc { int n; }
        function read(const Doc d, int* out) -> int { *out = d.n; return 1; }
        function<T> read(const Doc d, const T* out) -> int {
            #switch (T) {
                default:
                    #assert(false, "read: no reader for this type");
            }
            return 0;
        }
        function main() -> int {
            Doc d;
            d.n = 7;
            int n = 0;
            return read(d, &n) * 10 + n;   // 17: the concrete overload
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 17);
}

// `at < -cap`, `at` a local and also array's exported generic: the parser first tries `at<...>`
// as type arguments, fails on `-`, and backs up. It restored the lexer and the current token
// but not the PREVIOUS one, which decides whether the next operator is prefix or infix, so
// `<` (left as `previous` by the failed try) put `<` in prefix position, and "Expected ';',
// got '<'". `at < cap` passed only because the try had left an operand (`cap`) there.
TEST_CASE("a local named like a generic compares with a negative operand", "[generics][parser]") {
    auto result = Runtime().run(R"(
        import array;
        function main() -> int {
            float at = 5.0;
            float cap = 3.0;
            float lo = at < -cap ? 1.0 : 0.0;
            float r = at > cap ? cap : (at < -cap ? -cap : at);
            return int(r) * 10 + int(lo);   // 30
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 30);
}

// A string literal is a `char*`, and `char*` into a concrete `const char*` parameter costs 1, so
// the generic `append<T>(string*, T)` -- exact at 0 -- took every `append(s, "lit")` and built a
// temporary string to append (`append(s, to_string(x))`), where `append(string*, const char*)`
// exists to copy the bytes directly. Adding const to a pointee now ranks after concrete-over-
// generic, so the concrete overload is called and no `char*` specialization is made.
TEST_CASE("a literal appended to a string binds append(string*, const char*), not the generic",
          "[generics][overload][irgen]") {
    const char* src = R"(
import string;
function main() -> int {
    string s;
    append(&s, "lit");
    return len(s) == 3 ? 0 : 1;
}
)";
    Runtime rt;
    IR* ir = runZeroThenIR(rt, src);
    REQUIRE(ir);
    CHECK(countCalls(*ir, ISYM("string.append$char*@string*@char*")) == 0);
    CHECK(countCalls(*ir, ISYM("string.to_string@const char*")) == 0);   // no temporary built
}
