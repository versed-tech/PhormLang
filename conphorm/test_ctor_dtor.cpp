// Constructor & Destructor Lifecycle Tests -- compile-artifact case only.
//
// The runtime lifecycle behavior (ctor/dtor call order via scope exit / LIFO /
// nested scopes / loops / reassignment / return NRVO, container-field ctor+dtor,
// global-struct ctors, overloaded / converting / explicit ctors, auto-deref of
// a T* arg into a value ctor, and the string / string_view converting-ctor
// bridge) is in scripts/selftests/ctor_dtor_selftest.phorm, which records the
// call sequence in an in-language log.
//
// What stays here can't be expressed by a running program: the T -> T bridge
// guard asserts that `string(string)` FAILS TO TYPE-CHECK (it must not resolve
// by round-tripping through string_view); it inspects the diagnostics directly.

#include <transphorm/ast.h>   // Program
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

TEST_CASE("Ctor: bridge does NOT convert T -> T via intermediate roundtrip", "[lifecycle][ctor_lift][regression]") {
    // `string(s)` where s is `string` must still
    // fail (no direct string(string) ctor -- caller must use copy /
    // move / `&s` explicitly). Without the `a != structType` guard,
    // the bridge would find `string(string_view)` via the
    // `string_view(string)` ctor -- silently succeeding by round-
    // tripping through `string_view`. This regression test locks in
    // the guard : "make a T from another T" NEVER routes through a
    // ctor bridge, only through the T's own direct copy/move paths.
    Runtime rt;
    auto ast = parseProgram(rt, R"(
        import string;
        function main() -> int {
            string s = "x";
            string t = string(s);   // should FAIL: no string(string) ctor
            return int(len(t));
        }
    )", "<input>", ISymbol{});
    REQUIRE(ast != nullptr);
    rt.typeCheck(*ast);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("No matching constructor for 'string'"));
}

TEST_CASE("Temporaries: a nested statement must not destroy an enclosing "
          "expression's argument", "[lifecycle][temporaries][exec][regression]") {
    // Statement temporaries are destroyed at statement end. Statements NEST
    // inside expressions -- a backtick interpolation expands to a BLOCK
    // EXPRESSION -- so an argument built for the enclosing call is still
    // pending while the interpolation's own inner statements run, and none of
    // those may end by draining the WHOLE pending list, or the call reads freed
    // memory.
    //
    // It is quiet rather than fatal: the outer array header and any SSO string
    // still read correctly, so only the heap-backed nested field comes back
    // empty (bench/codegen_compare's `--dump-ir` CFG for the gcc side printing
    // 21 blocks with the right names, zero instructions, zero edges).
    //
    // THE SHAPE: the argument must be a TEMPORARY (a call result, not a named
    // local), its type must have a heap-backed nested field, and a LATER
    // argument must be an inline interpolation. Binding either one to a local
    // first hides it -- all three of those variants pass against a broken
    // compiler.
    auto result = Runtime().run(R"(
        import std;

        struct Blk { string name; string[] ins; }

        function mk() -> Blk[] {
            Blk[] o;
            Blk b;
            b.name = string("n0");
            push(b.ins, string("i0"));
            push(b.ins, string("i1"));
            push(o, b);
            return o;
        }

        function total(Blk[] bs, string t) -> int {
            int n = 0;
            for bs : b { n += int(len(b.ins)); }
            return n + int(len(t)) - int(len(t));
        }

        function main() -> int {
            return total(mk(), `inline title`);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    // 2 = the nested array's real contents. The bug reads it as 0.
    CHECK(result.value() == 2);
}

TEST_CASE("Ctor: T() is NOT synthesized for a NEEDS_INIT type",
          "[lifecycle][ctor][regression]") {
    // A struct that declares no zero-arg constructor gets one synthesized, so
    // `T()` means "the zero value" -- the same bytes `T x;` produces, reachable
    // in expression position. NEEDS_INIT is the opt-out from precisely that:
    // the trait declares all-zero bytes are NOT a valid value of T, which is
    // why bare `T x;` is rejected for it. Synthesizing a zero-returning ctor
    // would hand back the value the trait forbids and re-open the hole the
    // bare-declaration check closes, so synthesis is refused and the
    // unresolved-constructor error stands.
    //
    // The runtime half (the zero value, reset in expression position, a managed
    // field, and a hand-written T() not being shadowed) lives in
    // scripts/selftests/ctor_dtor_selftest.phorm, per this file's header.
    Runtime rt;
    auto ast = parseProgram(rt, R"(
        struct Needy { size_t a; }
        #addTrait Needy "NEEDS_INIT";
        function main() -> int {
            Needy n = Needy();   // must FAIL: no synthesis for NEEDS_INIT
            return int(n.a);
        }
    )", "<input>", ISymbol{});
    REQUIRE(ast != nullptr);
    rt.typeCheck(*ast);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("No matching constructor for 'Needy'"));
}

// Lifecycle glue belongs to the VALUE type. isBuffer / isEnum see through `&&` and `const`,
// so a lifecycle sweep asking them would give `string<2>&&` its own (empty) `__dtor_` /
// `__copy_` / `__move_` glue and the lifecycle trait bits -- which a pmod then carries, and
// every importer rebuilds the glue from them.
TEST_CASE("Lifecycle: a reference to a buffer gets no glue of its own", "[lifecycle][regression]") {
    const char* src = R"(
import std;
function take(string<2>&& b) -> int { return int(len(b[0])); }
function main() -> int {
    string<2> b;
    b[0] = "abc";
    return take(move(b));
}
)";
    auto result = Runtime().run(src, g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 3);
    // Compiled but not run: a JIT run frees the compile context before main.
    Runtime rt;
    REQUIRE(generateTestIR(rt, src));
    CHECK(rt.callables.get(ISYM("__dtor_string<2>"), ISYM("string")) != nullptr);
    CHECK(rt.callables.get(ISYM("__dtor_string<2>&&"), ISYM("string")) == nullptr);
    CHECK(rt.callables.get(ISYM("__copy_string<2>&&"), ISYM("string")) == nullptr);
    CHECK(rt.callables.get(ISYM("__move_string<2>&&"), ISYM("string")) == nullptr);
}

// An overloaded function name passed to a constructor is chosen by the constructor's
// parameter, as for any call. Checking each argument with no expected type, the constructor
// call would find no constructor for `F(dbl)` over two `dbl`s: "Invalid initializer" for
// `F g = F(dbl)`, and `fs[0] = F(dbl)` reaching IRGen untyped ("callee is not a callable
// type").
TEST_CASE("Ctor: an overloaded function name argument is chosen by the parameter", "[ctor][regression]") {
    auto result = Runtime().run(R"(
struct F { function_ptr(i64) -> i64 g; }
function dbl(i64 n) -> i64 { return 2 * n; }
function dbl(double n) -> double { return 2.0 * n; }
function F(function_ptr(i64) -> i64 g) -> F { F f; f.g = g; return f; }
function main() -> int {
    F a = F(dbl);
    F<1> fs;
    fs[0] = F(dbl);
    return int(a.g(5)) + int(fs[0].g(6)) - 22;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

// A constructor call types and converts its arguments as an ordinary call does: a literal
// from the parameter type the constructors agree on, then the converting constructors that
// lift a buffer literal into a container parameter or a char* into a string: as `g([4])`
// binds `g(i64[] const)`, `Box2([4])` finds its constructor, though the literal reaches it
// as an `int<1>` -- a constructor path trying exact matches only would find none.
TEST_CASE("Ctor: a constructor call converts its arguments as an ordinary call does", "[ctor][regression]") {
    auto result = Runtime().run(R"(
import array;
import string;
struct Box { i64 v; }
function Box(const string s, i64[] const d) -> Box {
    Box b;
    b.v = i64(len(s)) * 10 + d[0] + d[1];
    return b;
}
struct Box2 { i64 v; }
function Box2(i64[] const d) -> Box2 {
    Box2 b;
    b.v = d[0];
    return b;
}
function main() -> int {
    Box2 b2 = Box2([4]);
    Box b = Box("abc", [4, 5]);
    return b.v == 39 && b2.v == 4 ? 0 : 1;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

// A value converted where it is returned, through a constructor whose parameter the value itself
// converts to: `return name;` of a `const char* name` where a Holder is wanted passes over
// Holder(char*) (const does not drop) for Holder(string), reached through string(const char*).
// The char* is converted to the string first, as a declaration's initializer is; it used to be
// handed to the constructor as the string itself, which read its characters as a string's
// pointer (uge's section_zone, 2026-11-26: a crash in ProfileZone(string)).
TEST_CASE("Ctor: a return converts through a constructor whose parameter needs a conversion of its own", "[ctor][regression]") {
    auto result = Runtime().run(R"(
import string;
struct Holder { i64 n; }
function Holder(char* name) -> Holder {
    Holder h;
    h.n = 1;
    return h;
}
function Holder(string name) -> Holder {
    Holder h;
    h.n = i64(len(name));
    return h;
}
function from_param(const char* name) -> Holder { return name; }
function main() -> int {
    Holder h = from_param("test: open");
    return h.n == 10 ? 0 : 1;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

// Choosing among overloads that each take a buffer literal through a converting constructor:
// the literal lifts directly into `Array<char*>` but needs every element converted for
// `Array<string>`, so `f(char*[])` is the better match and wins whatever order the two are
// declared in. Scoring a candidate must not retype the literal either: a probe re-checking it
// against each candidate in turn leaves it typed for the last one probed while the pick goes
// to the first, and IRGen finds "No converting constructor from 'char* const<3>' to
// 'Array<string>'" (fs's `join(["a", "b", "c"])`).
TEST_CASE("Ctor: a buffer literal argument picks the overload it lifts into directly", "[ctor][regression]") {
    for (const char* order : {"sf", "fs"}) {
        const std::string strs = "function f(string[] const v) -> int { return 10 + int(len(v)); }\n";
        const std::string ptrs = "function f(char*[] const v) -> int { return 20 + int(len(v)); }\n";
        const std::string src = std::string("import array;\nimport string;\n") +
            (order[0] == 's' ? strs + ptrs : ptrs + strs) +
            "function g(string[] const v) -> int { return int(len(v[2])); }\n"
            "function main() -> int { return f([\"a\", \"b\", \"c\"]) * 10 + g([\"x\", \"y\", \"zz\"]) - 232; }\n";
        INFO("declaration order " << order);
        auto result = Runtime().run(src.c_str(), g_testOptLevel);
        REQUIRE(result.has_value());
        CHECK(*result == 0);
    }
}

// Two overloads that both take the buffer literal through the converting constructor, and differ
// in a later parameter only one of them accepts. Probing the first specializes the converting
// constructor, after which the plain check accepts the second: it was then skipped as "scored
// already" though it never had been, and the call had no candidate at all (process's
// `run_to_log(["git", ...], dir, log)` beside `run_to_log(argv, RunOpts, log)`).
TEST_CASE("Ctor: a buffer literal argument reaches every overload it converts for", "[ctor][regression]") {
    for (const char* order : {"od", "do"}) {
        const std::string byOpts = "function f(string[] a, Opts o, const string log) -> int { return 1; }\n";
        const std::string byDir = "function f(string[] a, const string dir, const string log) -> int { return int(len(a)) * 10; }\n";
        const std::string src = std::string("import array;\nimport string;\nstruct Opts { string cwd; };\n") +
            (order[0] == 'o' ? byOpts + byDir : byDir + byOpts) +
            "function main() -> int { const string dir = \"d\"; string log = \"l\"; return f([\"a\", \"b\"], dir, log) - 20; }\n";
        INFO("declaration order " << order);
        auto result = Runtime().run(src.c_str(), g_testOptLevel);
        REQUIRE(result.has_value());
        CHECK(*result == 0);
    }
}
