// IRGen Struct Tests -- compile-artifact cases only.
//
// The runtime behavior of structs (field access/assignment, pointers, small/
// large by-value params, nested structs, returns incl. the hidden-return-
// pointer offset regression, arrays of structs, user-defined operators, float/
// double fields, clone independence) is in
// scripts/selftests/structs_selftest.phorm.
//
// What stays here can't be expressed by a running program: the [clone] cases
// inspect the generated IR for the presence/absence of a clone/copy-ctor CALL,
// and the unresolved-function_ptr-field cases assert the program fails to
// COMPILE cleanly (rather than crashing the compiler).

#include <platphorm/flag_registry.h>   // FlagOverride

#include <transphorm/ast.h>   // Program
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>    // snapshotCodegenFlags: the frame model under test
#include <transphorm/phorm_runtime.h>
#include <transphorm/sysv_abi.h>      // sysv::classify / argInRegisterPair / isAggregate

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>
#include <conphorm/vec3_args_sources.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_map>

// ============================================================================
// Clone Verification Tests for Structs
// ============================================================================

TEST_CASE("Structs - No clone when struct has only value fields", "[structs][clone]") {
    Runtime rt;

    // Struct with only primitive fields - no clone needed
    IR* ir = generateTestIR(rt, R"(
        struct Point { int x; int y; };

        function main() -> int {
            Point p = Point{1, 2};
            return p.x;
        }
    )");

    REQUIRE(ir != nullptr);
    REQUIRE(ir->mainFunction != nullptr);

    // Should NOT have CALL to clone
    REQUIRE_FALSE(mainHasCall(*ir, ISYM("clone")));
}

TEST_CASE("Structs - No clone when struct literal has array literal field", "[structs][clone]") {
    Runtime rt;

    // Struct with array literal field - literal is owned, no clone needed
    IR* ir = generateTestIR(rt, R"(
        import array;
        struct Data { int[] values; };

        function main() -> int {
            Data d = Data{[1, 2, 3]};
            return d.values[0];
        }
    )");

    REQUIRE(ir != nullptr);
    REQUIRE(ir->mainFunction != nullptr);

    // Should NOT have CALL to clone (array literal is owned)
    REQUIRE_FALSE(mainHasCall(*ir, ISYM("clone")));
}

TEST_CASE("Structs - Copy ctor when struct field is borrowed array", "[structs][clone]") {
    Runtime rt;

    // Struct with borrowed array field - needs copy constructor
    IR* ir = generateTestIR(rt, R"(
        import array;
        struct Data { int[] values; };

        function main() -> int {
            int[] arr = [1, 2, 3];
            Data d = Data{arr};
            return d.values[0];
        }
    )");

    REQUIRE(ir != nullptr);
    REQUIRE(ir->mainFunction != nullptr);

    // Should have CALL to copy constructor (arr is borrowed, needs deep
    // copy). New-form copy ctor: `function<T> Array(const Array<T>* src) ->
    // Array<T>` mangles as `Array@const Array<int>*` after specialization
    // for T=int.
    bool foundCopyCtor = false;
    for (const auto& block : ir->mainFunction->blocks) {
        for (const auto& instr : block->instructions) {
            if (instr.op == OpRegistry::CALL &&
                std::string(instr.funcName().c_str()).find("Array@const Array<int>*") != std::string::npos) {
                foundCopyCtor = true;
                break;
            }
        }
        if (foundCopyCtor) break;
    }
    REQUIRE(foundCopyCtor);
}

// ===========================================================================
// Script-local `.Name` qualifier + ambiguity-is-an-error. A local name that matches an export of
// an imported module (datetime's Time; string's trim) collides.
// ===========================================================================

TEST_CASE("Disambig - unqualified type colliding with an import is ambiguous", "[structs][disambig][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import datetime;
        struct Time { int hour; int minute; };
        function main() -> int { Time t; return t.hour; }
    )");
    REQUIRE_FALSE(result.success);  // bare `Time` = local + datetime -> ambiguous
}

TEST_CASE("Disambig - unqualified call colliding with an import is ambiguous", "[structs][disambig][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import string;
        function trim(const string s) -> int { return 777; }
        function main() -> int { string x = "hi"; return trim(x); }
    )");
    // local trim vs string.trim, the same signature -> ambiguous. `const`, as string's is: a
    // by-value string is a borrow, so `trim(string)` beside `trim(const string)` is a
    // distinct overload (C++'s `T&` beside `const T&`) and would not collide.
    REQUIRE_FALSE(result.success);
}

TEST_CASE("Disambig - .Type resolves the script-local type", "[structs][disambig]") {
    Runtime rt;
    auto result = rt.run(R"(
        import datetime;
        struct Time { int hour; int minute; };
        function main() -> int { .Time t; t.hour = 5; return t.hour; }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 5);
}

TEST_CASE("Disambig - .name(args) resolves the script-local function", "[structs][disambig]") {
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        function trim(string s) -> int { return 777; }
        function main() -> int { string x = "hi"; return .trim(x); }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 777);
}

// Regression: a struct field whose type is an unresolved
// function_ptr -- i.e. one whose param or return type identifier
// can't be resolved -- produces a clean compile error, not a null
// dereference inside TypeRegistry::registerFunctionPointer (the
// parser hands `{}` after the upstream resolution failure, and
// the registry would read `fields[0]->name` OOB).
TEST_CASE("Struct - field type with unresolved function_ptr param does not crash", "[structs]") {
    Runtime rt;
    auto result = rt.run(R"(
struct S {
    function_ptr(NotAType) -> int handler;
    int x;
};
function main() -> int { return 0; }
)", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("Struct - field type with unresolved function_ptr return does not crash", "[structs]") {
    Runtime rt;
    auto result = rt.run(R"(
struct S {
    function_ptr(int) -> NotAType handler;
    int x;
};
function main() -> int { return 0; }
)", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

// `obj.name(args)` is ambiguous by construction: it can mean "call the callable
// field `name`" or "UFCS, call the free function `name(obj, args)`". The rewrite
// resolves it in favour of a callable FIELD when one exists, judged by the
// CALLABLE trait bit, which registerFunctionPointer, registerLambda AND
// registerClosure all set. Testing `kind == FUNCTION_PTR` would cover one of the
// three callable field kinds, and a closure field would lose to UFCS, reporting
// "Undefined variable '<field>'".
//
// The runtime side (a closure field actually being callable, capturing, through a
// generic receiver) lives in scripts/selftests/ufcs_selftest.phorm. What stays
// here is the pair that cannot: the DIAGNOSTIC when neither reading succeeds.
TEST_CASE("UFCS - unresolvable member call does not report an undefined VARIABLE", "[structs][ufcs][diagnostic]") {
    Runtime rt;
    auto ast = parseProgram(rt, R"(
struct Plain { int x; };
function main() -> int {
    Plain p;
    return p.no_such_method(3);
}
)", "<input>", ISymbol{});
    REQUIRE(ast != nullptr);
    // The UFCS rewrite and this diagnostic both live in the TYPE CHECKER, so
    // parsing alone reports nothing.
    rt.typeCheck(*ast);
    REQUIRE(rt.diag.hasErrors());
    // The user wrote a member call. Naming it an undefined variable describes
    // neither the source text nor the failure, and the generic help ("Did you mean
    // to declare it first?") is advice for a different mistake entirely.
    REQUIRE_FALSE(rt.diag.hasError("Undefined variable"));
    REQUIRE(rt.diag.hasError("no_such_method"));
    REQUIRE(rt.diag.hasError("member call"));
}

TEST_CASE("UFCS - a plain undefined identifier still reports an undefined variable", "[structs][ufcs][diagnostic]") {
    Runtime rt;
    auto ast = parseProgram(rt, R"(
function main() -> int { return no_such_name; }
)", "<input>", ISymbol{});
    REQUIRE(ast != nullptr);
    rt.typeCheck(*ast);
    REQUIRE(rt.diag.hasErrors());
    // The UFCS-specific wording must not leak onto ordinary identifier lookup:
    // the marker is set only on the node the rewrite synthesizes.
    REQUIRE(rt.diag.hasError("Undefined variable"));
    REQUIRE(rt.diag.hasError("no_such_name"));
}

// ============================================================================
// Forward declarations -- what is refused. What works runs in
// scripts/selftests/forward_decl_selftest.phorm.
// ============================================================================

TEST_CASE("Forward declarations - each misuse is refused by name", "[structs][forward_decl][diagnostic]") {
    auto errorsOf = [](const char* source) {
        Runtime rt;
        auto ast = parseProgram(rt, source, "<input>", ISymbol{});
        return allDiagnostics(rt);
    };
    auto has = diagnosticsHave;
    SECTION("declared but never defined") {
        const std::string all = errorsOf("struct Ghost;\nfunction main() -> int { return 0; }\n");
        CHECK(has(all, "struct 'Ghost' is declared here but never defined"));
    }
    SECTION("defined as another kind") {
        const std::string all = errorsOf("union U;\nstruct U { int a; };\nfunction main() -> int { return 0; }\n");
        CHECK(has(all, "'U' was forward-declared as a union, and is defined here as a struct"));
    }
    SECTION("forward-declared again as another kind") {
        const std::string all = errorsOf("struct S;\nenum S;\nstruct S { int a; };\nfunction main() -> int { return 0; }\n");
        CHECK(has(all, "enum 'S' was forward-declared as a struct already"));
    }
    SECTION("after a definition of another kind") {
        const std::string all = errorsOf("struct S { int a; };\nunion S;\nfunction main() -> int { return 0; }\n");
        CHECK(has(all, "union 'S' names a type already defined as something else"));
    }
    SECTION("inside a function") {
        const std::string all = errorsOf("function main() -> int {\n    struct Local;\n    return 0;\n}\n");
        CHECK(has(all, "the forward declaration of struct 'Local' is not at the top level of a module"));
    }
    SECTION("generic") {
        const std::string all = errorsOf("struct<T> Box;\nfunction main() -> int { return 0; }\n");
        CHECK(has(all, "a generic struct cannot be forward-declared"));
    }
    SECTION("defined generic after a plain forward declaration") {
        const std::string all = errorsOf("struct Box;\nstruct<T> Box { T v; };\nfunction main() -> int { return 0; }\n");
        CHECK(has(all, "'Box' was forward-declared without type parameters, and is defined here with them"));
    }
    SECTION("exported") {
        const std::string all = errorsOf("export struct S;\nstruct S { int a; };\nfunction main() -> int { return 0; }\n");
        CHECK(has(all, "`export` goes on the type's definition, not on its forward declaration"));
    }
}

// A struct declared bare and then given every field by the statements right after it is
// not zero-filled first (padding has no defined value; IRGen::fieldwiseInitialized). The
// values each shape computes are structs_selftest's; this pins which shapes keep the fill.
TEST_CASE("Structs - no zero fill before every field is assigned", "[structs][init]") {
    const std::string src = R"(
        import std;
        struct P { int a; size_t b; u32 c; }
        struct Owned { string s; int n; }
        #noinline function full(int x, size_t y) -> P { P r; r.c = 7; r.a = x; r.b = y; return r; }
        #noinline function partial(int x) -> P { P r; r.a = x; r.c = 1; return r; }
        #noinline function reads_itself(int x) -> P { P r; r.a = x; r.b = size_t(r.c); r.c = 2; return r; }
        #noinline function owned(int x) -> Owned { Owned o; o.n = x; o.s = "k"; return o; }
        #noinline function local(int x) -> int { P r; r.b = 1; r.a = x; r.c = 3; return r.a + int(r.b); }
        function main() -> int {
            return full(1, 2).a + partial(3).a + reads_itself(4).a + owned(5).n + local(6) - 26;
        }
    )";
    const std::string ir = codeDumpOf(src, "ir");
    auto fills = [&](const char* fn) {
        const std::string body = functionAsm(ir, fn);
        REQUIRE(!body.empty());
        UNSCOPED_INFO(body);
        return countOf(body, "mem_zero");
    };
    CHECK(fills("full@") == 0);
    CHECK(fills("local@") == 0);
    CHECK(fills("partial@") == 1);        // b is never assigned: it reads zero
    CHECK(fills("reads_itself@") == 1);   // r.c is read before it is assigned
    CHECK(fills("owned@") >= 1);          // assigning `s` drops the old string
}

#ifndef _WIN32
// A 12-byte struct crosses a call as an eightbyte of 8 bytes and one of 4. The second is loaded and
// stored as 4: a load of 8 read past the object, and waited for the 4-byte store of its last field.
// The bytes each size computes are struct_sizes_selftest's; this pins the widths.
TEST_CASE("Structs - a partial last eightbyte is loaded at its own width", "[structs][abi]") {
    const std::string src = R"(
        struct F3 { float x; float y; float z; }
        struct I3 { int a; int b; int c; }
        #noinline function sumF(const F3 v) -> float { return v.x + v.y + v.z; }
        #noinline function sumI(const I3 v) -> int { return v.a + v.b + v.c; }
        #noinline function passF(const F3* p) -> float { return sumF(*p); }
        #noinline function passI(const I3* p) -> int { return sumI(*p); }
        #noinline function giveF(const F3* p) -> F3 { return *p; }
        #noinline function giveI(const I3* p) -> I3 { return *p; }
        function main() -> int {
            F3 f = F3{1.0, 2.0, 3.0}; I3 i = I3{1, 2, 3};
            return int(passF(&f)) + passI(&i) + int(giveF(&f).z) + giveI(&i).c - 18;
        }
    )";
    const std::string code = codeDumpOf(src, "asm");
    for (const char* fn : {"passF@", "passI@", "giveF@", "giveI@"}) {
        const std::string body = functionAsm(code, fn);
        REQUIRE(!body.empty());
        INFO(body);
        size_t wide = 0, seen = 0;
        std::istringstream lines(body);
        for (std::string line; std::getline(lines, line);) {
            if (line.find(" + 8]") == std::string::npos) continue;
            ++seen;
            if (line.find("qword") != std::string::npos || line.find("movsd") != std::string::npos) ++wide;
        }
        CHECK(seen > 0);
        CHECK(wide == 0);
    }
}
#endif

// A const aggregate has its base's layout, so the System V classifier gives it the same class:
// a `const string_view` argument of a `string(string_view)` call is a register pair, as the
// callee's parameter is. Classified as no aggregate, the caller passed the view's address in the
// pair's first register (on Linux, `const string first = words[0]` read garbage).
TEST_CASE("Structs - a const aggregate is classified as its base for the System V ABI", "[structs][abi]") {
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        struct Pair16 { i64 a; i64 b; }
        function main() -> int { Pair16 p; p.a = 1; p.b = 2; return int(p.a + p.b) - 3; }
    )");
    REQUIRE(ir);
    TypeInfo::ConstPointer t = rt.types.get(ISYM("Pair16"), sym::NO_MODULE);
    REQUIRE(t);
    TypeInfo::ConstPointer ct = rt.types.registerConst(t);
    CHECK(sysv::isAggregate(ct));
#ifndef _WIN32
    // Win64 passes a 16-byte aggregate by address, so the pair is a SysV question only.
    CHECK(sysv::argInRegisterPair(rt.types, t));
    CHECK(sysv::argInRegisterPair(rt.types, ct));
#endif
    const sysv::Aggregate a = sysv::classify(rt.types, t), b = sysv::classify(rt.types, ct);
    CHECK(a.count == b.count);
    CHECK(a.inRegisters() == b.inRegisters());
}

// A const 16-byte struct argument whose registers ran out travels by value on the stack under
// System V, as an unwrapped one does: the SSA pass that spills a call's stack arguments must
// classify it through the const too (with cc_lowering's classifier). Missed, it stored the struct's
// address over its staged bytes and gave each later stack argument one slot, so `enters` and
// `tail` read garbage (on Linux, every uge draw: "what an object enters with is null").
TEST_CASE("Structs - a const 16-byte struct on the stack keeps the stack arguments after it", "[structs][abi]") {
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        struct Pos { bool from_bottom; i64 n; }
        #noinline
        function nine(i64 a, i64 b, i64 c, i64 d, i64 e, const Pos p, i64 enters, i64 tail, i64 last) -> i64 {
            return a + b + c + d + e + p.n * 10 + enters * 100 + tail * 1000 + last * 10000;
        }
        function main() -> int {
            Pos p;
            p.n = 6;
            return int(nine(1, 1, 1, 1, 1, p, 7, 8, 9) - 98765);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// The outgoing area runs to the END of a call's last stack argument, counting a by-value object's
// every slot. Sized as "arguments past the six register slots" it was one short here: the struct
// takes slots 0-1 and the four after it 2-5, so the last stack argument overwrote the caller's
// first local -- a value kept there for after the call (every uge engine test at -O2 on Linux:
// "transfer_object: no object 3589..."). Whether that corrupts a value depends on what the
// allocator keeps in the slot, so the test is the compile itself: FrameLayout refuses a call
// whose stack arguments do not fit the area its frame reserves.
TEST_CASE("Structs - a by-value stack struct widens the outgoing area past the caller's locals", "[structs][abi]") {
    Runtime rt;
    auto result = rt.run(R"(
        struct Pos { i64 r; i64 c; }
        #noinline function seed() -> i64 { return 1; }
        #noinline
        function relocate(i64 a, i64 b, i64 c, i64 d, i64 e, i64 f, const Pos p, i64 g, i64 h, i64 i, i64 j) -> i64 {
            return a + b * 2 + c * 3 + d * 4 + e * 5 + f * 6 + p.r * 7 + p.c * 8 + g * 9 + h * 10 + i * 11 + j * 12;
        }
        function main() -> int {
            i64 k = seed();
            i64 l0 = 101 * k; i64 l1 = 103 * k; i64 l2 = 107 * k; i64 l3 = 109 * k; i64 l4 = 113 * k;
            i64 l5 = 127 * k; i64 l6 = 131 * k; i64 l7 = 137 * k; i64 l8 = 139 * k; i64 l9 = 149 * k;
            i64 l10 = 151 * k; i64 l11 = 157 * k; i64 l12 = 163 * k; i64 l13 = 167 * k; i64 l14 = 173 * k;
            Pos p; p.r = 7 * k; p.c = 8 * k;
            i64 w = relocate(k, 2 * k, 3 * k, 4 * k, 5 * k, 6 * k, p, 9 * k, 10 * k, 11 * k, 12 * k);
            i64 after = l0 + l1 + l2 + l3 + l4 + l5 + l6 + l7 + l8 + l9 + l10 + l11 + l12 + l13 + l14;
            return int(w + after - 650 - 2027);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// A by-value struct of 2 KiB or more is 256 stack slots or more. The slot count and the ordinals
// were 8 bits wide, so a 3304-byte struct counted as 157 slots and the arguments after it were
// staged and read inside it: `b` from byte 1256 of `a`, `c` from byte 1160 (a physics engine's
// mass matrix, built from a call taking its model and kinematics by value, ran its loop once).
TEST_CASE("Structs - by-value structs past 255 stack slots keep the arguments after them", "[structs][abi]") {
    Runtime rt;
    auto result = rt.run(R"(
        struct Big { i64 head; double<411> pad; i64 tail; }
        struct Mid { i64 head; double<242> pad; i64 tail; }
        struct Small { i64 x; i64 y; i64 z; }
        #noinline
        function take(const Big a, const Mid b, i64 k, const Small c) -> i64 {
            return a.head + a.tail * 10 + b.head * 100 + b.tail * 1000 + k * 10000 + c.x * 100000 + c.z * 1000000;
        }
        function main() -> int {
            Big a; a.head = 1; a.tail = 2;
            Mid b; b.head = 3; b.tail = 4;
            Small c; c.x = 6; c.z = 7;
            return int(take(a, b, 5, c) - 7654321);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// Lifecycle tests are in test_ctor_dtor.cpp

// A struct of 8 bytes or fewer passed by value arrives in a register, and reading a field of
// it is a shift and a move at the field's width. Spilling the whole struct to a slot of its own
// for each read (a store and a load per field) is what a function too large to inline paid
// for every member access. Only for a struct that arrived in a register: an inlined callee's
// parameter is a copy SRA takes apart (LoopVec's struct-argument tests).
TEST_CASE("Structs - a field of a register-held struct is read without a slot", "[structs][codegen]") {
    const char* src = R"(
        struct P2 { int x; int y; }
        struct Mix { i8 a; u8 b; i16 c; u32 d; }
        struct Fp { int k; float f; }
        struct D1 { double d; }
        struct In3 { u8 r; u8 g; u8 b; }
        struct Out7 { u16 tag; In3 rgb; u8 z; u8 w; }
        struct S3 { u8 a; i8 b; u8 c; }
        
        #noinline function p2_len2(P2 p) -> int { return p.x * p.x + p.y * p.y; }
        #noinline function mix_sum(Mix m) -> i64 { i64 a = m.a; i64 b = m.b; i64 c = m.c; i64 d = m.d; return a + b + c + d; }
        #noinline function fp_get(Fp v) -> float { return v.f + float(v.k); }
        #noinline function d1_get(D1 v) -> double { return v.d * 2.0; }
        #noinline function nested(Out7 o) -> int { return int(o.tag) + int(o.rgb.r) + int(o.rgb.g) * 2 + int(o.rgb.b) * 3 + int(o.z) + int(o.w); }
        #noinline function s3_sum(S3 s) -> int { return int(s.a) + int(s.b) + int(s.c); }
        #noinline function captured(P2 p) -> int {
            closure(int) -> int f = closure(int k) -> int { return p.x * k + p.y; };
            return f(3);
        }
        
        function main() -> int {
            int bad = 0;
            P2 p; p.x = -3; p.y = 4;
            if (p2_len2(p) != 25) { bad += 1; }
            Mix m; m.a = -5; m.b = 200; m.c = -30000; m.d = 4000000000;
            if (mix_sum(m) != -5 + 200 - 30000 + 4000000000) { bad += 2; }
            Fp v; v.k = 2; v.f = 1.5f;
            if (fp_get(v) != 3.5f) { bad += 4; }
            D1 d; d.d = -1.25;
            if (d1_get(d) != -2.5) { bad += 8; }
            Out7 o; o.tag = 1000; o.rgb.r = 1; o.rgb.g = 2; o.rgb.b = 3; o.z = 4; o.w = 5;
            if (nested(o) != 1000 + 1 + 4 + 9 + 4 + 5) { bad += 16; }
            S3 s; s.a = 250; s.b = -7; s.c = 9;
            if (s3_sum(s) != 252) { bad += 32; }
            if (captured(p) != -5) { bad += 64; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel == OptLevel::O0) return;   // -O0 keeps the frame it built
    for (const char* fn : { "p2_len2@", "mix_sum@", "nested@", "s3_sum@", "fp_get@", "d1_get@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        // No instruction reads or writes memory. A framed build's prologue forms its frame
        // pointer with an LEA, which names an address and touches nothing.
        size_t memoryOperands = 0;
        for (size_t at = body.find('['); at != std::string::npos; at = body.find('[', at + 1)) {
            const size_t lineStart = body.rfind('\n', at) + 1;
            if (body.compare(lineStart, 6, "  lea ") != 0) ++memoryOperands;
        }
        CHECK(memoryOperands == 0);
    }
}

// A by-value struct copied into a call's outgoing argument area is stored there directly,
// [rsp + C], with no `lea` forming the address first. The copy is a MEM_COPY until the
// emitter lowers it, so LeaBaseFold marks the lea (FLAG_FOLD_AFTER_LOWERING) and the
// emitter folds it into the moves the lowering made. fwd hands three 24-byte structs to
// each of two calls: six outgoing areas, each written by three qword stores.
TEST_CASE("Structs - a by-value struct is stored into the outgoing area without a lea", "[structs][codegen]") {
    const std::string dump = asmOfZeroExit(kVec3ArgsSrcForward);
    if (g_testOptLevel == OptLevel::O0) return;   // LeaBaseFold runs from -O1
#ifndef _WIN32
    // Win64 passes a 24-byte aggregate by address, so there is no outgoing copy to fold.
    const std::string body = functionAsm(dump, "fwd@");
    INFO(body);
    REQUIRE(!body.empty());
    if (countOf(body, "push rbp") != 0) return;   // framed: slots are RBP-relative, no fold
    for (const char* area : { "qword [rsp + 0], ", "qword [rsp + 24], ", "qword [rsp + 48], " })
        CHECK(countOf(body, area) == 2);
#endif
}

// A by-value argument is copied once, from the parameter to the outgoing area. IRGen copies it
// into a temporary first (against a later argument changing it) and the temporary into the
// area; CopyForward has the second copy read the parameter and drops the first. fwd passes
// three 24-byte structs to each of two calls: 18 qword stores, where the temporaries made 36.
// Stores only: a call through the table (nodirectcall) adds a qword load of its target. The
// outgoing area is the callee's, so the stores into
// it must also survive dead-store elimination once SRA has made them plain stores (main):
// the zero exit checks that.
TEST_CASE("Structs - a by-value argument is copied once, parameter to outgoing area", "[structs][codegen]") {
    const std::string dump = asmOfZeroExit(kVec3ArgsSrcForward);
    if (g_testOptLevel != OptLevel::O2) return;   // CopyForward runs at -O2
#ifndef _WIN32
    // Win64 passes a 24-byte aggregate by address: no outgoing copy at all.
    const std::string body = functionAsm(dump, "fwd@");
    INFO(body);
    REQUIRE(!body.empty());
    CHECK(countOf(body, "mov qword [") == 18);
#endif
}

// The temporaries a by-value argument was staged from leave nothing behind once the outgoing
// copies read the parameter directly: no address of them is computed (a stack-placed argument's
// pointer is dropped before colouring, whatever the argument count) and the locals area ends at
// the deepest byte still reached, so fwd's frame is its outgoing area alone, 72 bytes and the
// least alignment pad: the return address, the pushes (rbp with a frame pointer, a callee-saved
// register holding a word across the calls) and the SUB together a multiple of 16, rounded
// once (frame-align-once: `push rbx; sub rsp, 80`, where rounding twice made it 96).
// Without a frame pointer det3, a leaf reading its arguments from the caller's area, keeps no
// frame either: the elision rebases those reads instead of refusing. (With one, the parameter
// and outgoing-area addresses stay LEAs: LeaBaseFold folds RSP-based ones; those are not a
// temporary's, which would be RBP-negative.)
// Under Win64 det3 has seven doubles live against six volatile xmm registers, so its seventh
// takes xmm6, which the ABI makes it save: a frame of the save alone, `sub rsp, 24` and a
// `movaps` each way, exactly what clang emits for the same function under the Windows ABI. So
// there the frame may hold callee-saved xmm saves and nothing else.
TEST_CASE("Structs - a by-value argument's temporaries leave no frame behind", "[structs][codegen]") {
    const std::string dump = asmOfZeroExit(kVec3ArgsSrcForward);
    if (g_testOptLevel != OptLevel::O2) return;   // CopyForward runs at -O2
    const bool frameless = snapshotCodegenFlags(static_cast<int>(g_testOptLevel)).omitFp;
    const std::string leaf = functionAsm(dump, "det3@");
    INFO(leaf);
    REQUIRE(!leaf.empty());
#ifdef _WIN32
    if (frameless) {
        // Every rsp reference is the SUB/ADD of the save area or a save or restore of xmm6..15,
        // and the area is the saves plus the pad that aligns them.
        size_t saves = 0, restores = 0, others = 0, area = 0;
        std::istringstream lines(leaf);
        std::string line;
        while (std::getline(lines, line)) {
            if (line.find("rsp") == std::string::npos) continue;
            size_t reg = 0;
            unsigned n = 0;
            if (std::sscanf(line.c_str(), " sub rsp, %u", &n) == 1) area = n;
            else if (std::sscanf(line.c_str(), " add rsp, %u", &n) == 1 && n == area) {}
            else if (std::sscanf(line.c_str(), " movaps [rsp + %*u], xmm%zu", &reg) == 1 && reg >= 6) ++saves;
            else if (std::sscanf(line.c_str(), " movaps xmm%zu, [rsp + %*u]", &reg) == 1 && reg >= 6) ++restores;
            else ++others;
        }
        CHECK(others == 0);
        CHECK(saves == restores);
        CHECK(area == (saves == 0 ? 0 : 16 * saves + 8));
    }
#else
    if (frameless) CHECK(countOf(leaf, "rsp, ") == 0);
#endif
#ifndef _WIN32
    const std::string body = functionAsm(dump, "fwd@");
    INFO(body);
    REQUIRE(!body.empty());
    CHECK(countOf(body, "[rbp + -") == 0);
    CHECK(countOf(body, "[rbp - ") == 0);
    if (frameless) CHECK(countOf(body, "lea ") == 0);
    const size_t pushes = countOf(body, "  push ");
    size_t frame = 72;
    while ((8 + 8 * pushes + frame) % 16 != 0) frame += 8;
    const std::string sub = "sub rsp, " + std::to_string(frame) + "\n";
    INFO(sub);
    CHECK(countOf(body, sub.c_str()) == 1);
#endif
}

// A by-value struct of doubles small enough for the scalar copy tier is staged into the
// outgoing area as qword moves (arg-word-staging), each a value scalar replacement keeps: fwd
// reads its nine words once and holds them across the first call for the second, as gcc's
// IPA-RA does (vec3_forward 868 -> 761 us). SLP pairs none of the stores into 16-byte ones
// (slp-call-arg-stores): det3 reads its arguments as qwords, and a 16-byte store under
// two qword loads loses the store forwarding (833 us paired).
TEST_CASE("Structs - a by-value struct of doubles is staged as qwords held across the calls", "[structs][codegen]") {
    const std::string dump = asmOfZeroExit(kVec3ArgsSrcForward);
    if (g_testOptLevel != OptLevel::O2) return;   // SRA and the per-callee clobbers are -O2's
#ifndef _WIN32
    // Win64 passes a 24-byte aggregate by address: nothing is staged.
    const std::string body = functionAsm(dump, "fwd@");
    INFO(body);
    REQUIRE(!body.empty());
    // Each parameter word loaded once, from the caller's area (off RSP, or RBP when the frame
    // pointer is kept); a call through the table (nodirectcall) adds a load of its target
    // through another base.
    CHECK(countOf(body, ", qword [rsp + ") + countOf(body, ", qword [rbp + ") == 9);
    CHECK(countOf(body, "mov qword [") == 18);
    CHECK(countOf(body, "vmovdqu") == 0);
    CHECK(countOf(body, "vmovup") == 0);
#endif
}

// A by-value struct of doubles BUILT in the caller (an inlined constructor returning it) is
// staged as qword moves too, and its words reach the outgoing area as the doubles they are:
// `movsd [rsp + N], x`, with no temporary in between. Staging reads the argument's temporary
// as qwords where the constructor stored doubles; scalar replacement takes such a qword access
// of a double's full width as the double's bits (the same rule for the copy split as for the
// promotion: before, the split refused the two classes, and both temporaries stayed in memory,
// copied qword by qword), and the store fold stores the double itself where its bits were
// moved to a GPR only to be stored (`movq r, x; mov qword [m], r`). The GJK twin's kernels pass
// such arguments: gjk_s2d was 296 instructions against 87 with the block copy.
TEST_CASE("Structs - a by-value struct built from doubles reaches the outgoing area as doubles", "[structs][codegen]") {
    const std::string src = R"(
struct V3 { double x; double y; double z; }
function v3(double x, double y, double z) -> V3 {
    V3 r;
    r.x = x;
    r.y = y;
    r.z = z;
    return r;
}
function pointAt(const double* st, i64 i) -> V3 { return v3(st[i], st[i + 1], st[i + 2]); }
#noinline function dist2(const V3 a, const V3 b) -> double {
    const double dx = b.x - a.x;
    const double dy = b.y - a.y;
    const double dz = b.z - a.z;
    return dx * dx + dy * dy + dz * dz;
}
#noinline function sumPairs(const double* st, i64 n) -> double {
    double s = 0.0;
    for 0..n : i { s += dist2(pointAt(st, i * 6), pointAt(st, i * 6 + 3)); }
    return s;
}
function main() -> int {
    double<12> st;
    for 0..12 : k { st[k] = 0.5 * double(k); }
    // Each pair is 1.5 apart in every coordinate: 3 * 2.25, twice.
    return sumPairs(&st[0], 2) == 13.5 ? 0 : 1;
}
)";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // SRA and the store folds are -O2's
#ifndef _WIN32
    // Win64 passes a 24-byte aggregate by address: nothing is staged.
    const std::string body = functionAsm(dump, "sumPairs@");
    INFO(body);
    REQUIRE(!body.empty());
    CHECK(countOf(body, "movq r") == 0);
    CHECK(countOf(body, "mov qword [") == 0);
    CHECK(countOf(body, "movsd [") >= 6);   // the outgoing area's base may be a hoisted lea of rsp
#endif
}

// With the frame pointer kept, a stack-passed argument is read straight off RBP, as frameless
// reads it off RSP. LeaBaseFold left framed functions alone, so det3 held each argument's
// address in RDI, RSI and RDX, IPA-RA reported those clobbered to fwd, and fwd took four
// callee-saved registers for the words it holds across the calls. A local's lea stays: the
// uninit-slot verifier reads a local's validity from it.
TEST_CASE("Structs - a framed function reads its stack arguments off RBP with no lea", "[structs][codegen]") {
    if (g_testOptLevel != OptLevel::O2) return;
#ifndef _WIN32
    const FlagOverride framed("omit-fp", "0");
    const std::string dump = asmOfZeroExit(kVec3ArgsSrcForward);
    const std::string det3 = functionAsm(dump, "det3@");
    INFO(det3);
    REQUIRE(!det3.empty());
    CHECK(countOf(det3, "  lea ") == countOf(det3, "  lea rbp, "));   // the frame pointer's own
    CHECK(countOf(det3, "[rbp + ") >= 9);
    const std::string fwd = functionAsm(dump, "fwd@");
    INFO(fwd);
    REQUIRE(!fwd.empty());
    CHECK(countOf(fwd, "  push ") - countOf(fwd, "  push rbp") <= 1);
#endif
}

// The stores in `body` (one function's listing) of a qword just loaded from the caller's
// argument area to anywhere but the outgoing area ([rsp + 0..47], six words), each as its
// line. A load is from the caller's area when it reads above the return address: off RBP
// at +16 and up with a frame pointer, off RSP past the frame, the pushes and the return
// address without one. SysV only, as its one caller: Win64 passes such a struct by address.
#ifndef _WIN32
static std::string incomingWordSpills(const std::string& body) {
    const size_t pushes = countOf(body, "  push ");
    const size_t subAt = body.find("sub rsp, ");
    const long frame = subAt == std::string::npos ? 0 : std::strtol(body.c_str() + subAt + 9, nullptr, 10);
    const bool framed = countOf(body, "push rbp") != 0 && countOf(body, "mov rbp, rsp") != 0;
    const long incomingBase = frame + 8 * static_cast<long>(pushes) + 8;
    auto dispAfter = [](const std::string& s, const char* base) -> long {
        const size_t at = s.find(base);
        return at == std::string::npos ? -1 : std::strtol(s.c_str() + at + std::strlen(base), nullptr, 10);
    };
    auto fromIncoming = [&](const std::string& src) {
        if (framed) return dispAfter(src, "qword [rbp + ") >= 16;
        return dispAfter(src, "qword [rsp + ") >= incomingBase;
    };
    std::unordered_map<std::string, bool> heldIncoming;
    std::string found;
    std::istringstream lines(body);
    std::string line;
    while (std::getline(lines, line)) {
        const size_t op = line.find_first_not_of(' ');
        if (op == std::string::npos) continue;
        const size_t sp = line.find(' ', op);
        if (sp == std::string::npos) continue;
        const std::string mnem = line.substr(op, sp - op);
        const std::string operands = line.substr(sp + 1);
        const size_t comma = operands.find(", ");
        if (comma == std::string::npos) continue;
        const std::string dst = operands.substr(0, comma);
        const std::string src = operands.substr(comma + 2);
        // A spill goes into the frame; a store through any other base is the program's own.
        if (mnem == "mov" && dst.rfind("qword [", 0) == 0) {
            const bool inFrame = dst.find("[rsp ") == 6 || dst.find("[rbp ") == 6;
            const long out = dispAfter(dst, "qword [rsp + ");
            const bool outgoing = out >= 0 && out < 48 && dst.find("[rsp + ") == 6;
            if (inFrame && !outgoing && heldIncoming[src]) found += line + "\n";
            continue;
        }
        if (dst.find('[') != std::string::npos) continue;
        // A write under a narrower name (eax, r8d) redefines the whole register.
        std::string reg = dst;
        if (reg.size() == 3 && reg[0] == 'e') reg[0] = 'r';
        else if (reg.size() >= 3 && reg[0] == 'r' && (reg.back() == 'd' || reg.back() == 'w' || reg.back() == 'b'))
            reg.pop_back();
        heldIncoming[reg] = mnem == "mov" && fromIncoming(src);
    }
    return found;
}
#endif

// A word of a stack-passed by-value struct is never spilled: nothing in tri writes its
// arguments and their addresses never leave it, so a word evicted across a call is
// loaded again from the caller's area where it is next used, as a spill would be
// reloaded, with no store and no slot (remat-invariant-arg-loads; gcc's S2D, the GJK
// solver this has the shape of, reads them the same way). Before, the staged words that
// load CSE merged were spilled to the frame and reloaded across the calls.
TEST_CASE("Structs - a stack-passed struct's words are reloaded from the caller's area and never spilled", "[structs][codegen]") {
    const std::string src = R"(
struct V3 { double x; double y; double z; }
#noinline function seg(double* lam, V3* p, const V3 a, const V3 b) -> i64 {
    const double dx = b.x - a.x;
    const double dy = b.y - a.y;
    const double dz = b.z - a.z;
    const double t = -(a.x * dx + a.y * dy + a.z * dz) / (dx * dx + dy * dy + dz * dz);
    lam[0] = 1.0 - t;
    lam[1] = t;
    p.x = a.x + t * dx;
    p.y = a.y + t * dy;
    p.z = a.z + t * dz;
    return t > 0.0 && t < 1.0 ? 2 : 1;
}
#noinline function tri(double* bary, V3* pOut, const V3 s1, const V3 s2, const V3 s3) -> i64 {
    double dmin = 1.0e300;
    i64 best = 0;
    V3 bestP;
    {
        double<4> lam;
        V3 p;
        const i64 dim = seg(&lam[0], &p, s2, s3);
        const double x = s2.x * lam[0] + s3.x * lam[1];
        const double y = s2.y * lam[0] + s3.y * lam[1];
        const double z = s2.z * lam[0] + s3.z * lam[1];
        dmin = x * x + y * y + z * z;
        bary[0] = 0.0; bary[1] = lam[0]; bary[2] = lam[1];
        best = dim;
        bestP = p;
    }
    {
        double<4> lam;
        V3 p;
        const i64 dim = seg(&lam[0], &p, s1, s3);
        const double x = s1.x * lam[0] + s3.x * lam[1];
        const double y = s1.y * lam[0] + s3.y * lam[1];
        const double z = s1.z * lam[0] + s3.z * lam[1];
        const double d = x * x + y * y + z * z;
        if (d < dmin) {
            bary[0] = lam[0]; bary[1] = 0.0; bary[2] = lam[1];
            dmin = d;
            best = dim;
            bestP = p;
        }
    }
    {
        double<4> lam;
        V3 p;
        const i64 dim = seg(&lam[0], &p, s1, s2);
        const double x = s1.x * lam[0] + s2.x * lam[1];
        const double y = s1.y * lam[0] + s2.y * lam[1];
        const double z = s1.z * lam[0] + s2.z * lam[1];
        const double d = x * x + y * y + z * z;
        if (d < dmin) {
            bary[0] = lam[0]; bary[1] = lam[1]; bary[2] = 0.0;
            best = dim;
            bestP = p;
        }
    }
    *pOut = bestP;
    return best;
}
function main() -> int {
    V3 a; a.x = 1.0; a.y = -1.0; a.z = 0.5;
    V3 b; b.x = -1.0; b.y = -1.0; b.z = 0.5;
    V3 c; c.x = 0.0; c.y = -3.0; c.z = 0.5;
    double<4> bary;
    V3 p;
    const i64 dim = tri(&bary[0], &p, a, b, c);
    // The nearest edge to the origin is a-b at y = -1: t = 0.5, p = (0, -1, 0.5), squared
    // distance 1.25 against 2.05 on the other two.
    return dim == 2 && p.x == 0.0 && p.y == -1.0 && p.z == 0.5 && bary[2] == 0.0 ? 0 : 1;
}
)";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the staged words are held from -O2's load CSE
#ifndef _WIN32
    // Win64 passes a 24-byte aggregate by address: there is no caller's copy to reload.
    const std::string body = functionAsm(dump, "tri@");
    INFO(body);
    REQUIRE(!body.empty());
    CHECK(incomingWordSpills(body) == std::string());
#endif
}

// The VEX.128 copy tier writes 16-byte chunks, then an 8 and a 4, no byte twice
// (vec128-no-overlap). An overlapping final chunk at n - 16 made a later 16-byte load of
// the copy overlap two stores in part, which store forwarding cannot serve.
TEST_CASE("Structs - a 40-byte copy is 16 + 16 + 8 bytes with no overlap", "[structs][codegen]") {
    const std::string src = R"(
struct S40 { i64 a; i64 b; i64 c; i64 d; i64 e; }
#noinline function cp(S40* d, const S40* s) { d = s; }
function main() -> int {
    S40 x;
    x.a = 1; x.b = 2; x.c = 3; x.d = 4; x.e = 5;
    S40 y;
    cp(&y, &x);
    return y.a + y.b + y.c + y.d + y.e == 15 ? 0 : 1;
}
)";
    const std::string body = functionAsm(asmOfZeroExit(src), "cp@");
    INFO(body);
    REQUIRE(!body.empty());
    CHECK(countOf(body, "vmovdqu [") == 2);   // the stores, at + 0 and + 16
    CHECK(countOf(body, " + 16], xmm") == 1);
    CHECK(countOf(body, "vmovsd [") == 1);    // and the 8-byte tail at + 32
    CHECK(countOf(body, " + 32], xmm") == 1);
    CHECK(countOf(body, "+ 24]") == 0);
}

// A by-value struct copied into the outgoing area with VEX moves is stored there directly,
// [rsp + C], as a qword copy is: LeaBaseFold folds the lea'd base into the VEX loads and
// stores too (lea-fold-vex-moves). Kept, the callee's loads no longer matched the stores by
// rsp and displacement (vec3_forward 550 us against 465).
TEST_CASE("Structs - a VEX copy into the outgoing area is stored without a lea", "[structs][codegen]") {
    const std::string src = R"(
struct S40 { i64 a; i64 b; i64 c; i64 d; i64 e; }
#noinline function sum(S40 s) -> i64 { return s.a + s.b + s.c + s.d + s.e; }
#noinline function pass(const S40* p) -> i64 { return sum(*p); }
function main() -> int {
    S40 x;
    x.a = 1; x.b = 2; x.c = 3; x.d = 4; x.e = 5;
    return pass(&x) == 15 ? 0 : 1;
}
)";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel == OptLevel::O0) return;   // LeaBaseFold runs from -O1
#ifndef _WIN32
    // Win64 passes a 40-byte aggregate by address: no outgoing copy.
    const std::string body = functionAsm(dump, "pass@");
    INFO(body);
    REQUIRE(!body.empty());
    if (countOf(body, "push rbp") != 0) return;   // framed: slots are RBP-relative, no fold
    CHECK(countOf(body, "lea ") == 0);
    CHECK(countOf(body, "vmovdqu [rsp + 0], ") == 1);
    CHECK(countOf(body, "vmovdqu [rsp + 16], ") == 1);
    CHECK(countOf(body, "vmovsd [rsp + 32], ") == 1);
#endif
}
