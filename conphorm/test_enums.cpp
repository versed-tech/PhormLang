// IRGen Enum Tests -- compile-artifact cases only.
//
// The runtime behavior of enums (construction, payload access, tag-based
// control flow, params/returns, arrays of enums, struct<->enum nesting,
// try_get, float/double payloads, destructible/managed payloads, rvalue-
// temporary payload access, ownership transfer) is in
// scripts/selftests/enums_selftest.phorm.
//
// What stays here can't be expressed by a running program: the [clone] cases
// inspect the generated IR for the presence/absence of a clone/copy-ctor CALL,
// and the wrong-variant cases assert a runtime THROW is raised (via
// REQUIRE_THROWS_WITH) that must unwind cleanly through the JIT frame and a
// callee-saved-using SSA frame -- an unwind-metadata contract, not a value.

#include <transphorm/op_registry.h>
#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// ============================================================================
// Clone Verification Tests for Enums
// ============================================================================

TEST_CASE("Enums - No clone when payload is literal", "[enums][clone]") {
    Runtime rt;

    // Enum with array literal payload - literal is owned, no clone needed
    IR* ir = generateTestIR(rt, R"(
        import array;
        enum Container { Data(int[]), Empty };

        function main() -> int {
            Container c = Container::Data([1, 2, 3]);
            return c.Data[0];
        }
    )");

    REQUIRE(ir != nullptr);
    REQUIRE(ir->mainFunction != nullptr);

    // Should NOT have CALL to clone (array literal is owned)
    REQUIRE_FALSE(mainHasCall(*ir, ISYM("clone")));
}

TEST_CASE("Enums - Clone when payload is borrowed array", "[enums][clone]") {
    Runtime rt;

    // Enum with borrowed array payload - needs clone
    IR* ir = generateTestIR(rt, R"(
        import array;
        enum Container { Data(int[]), Empty };

        function main() -> int {
            int[] arr = [1, 2, 3];
            Container c = Container::Data(arr);
            return c.Data[0];
        }
    )");

    REQUIRE(ir != nullptr);
    REQUIRE(ir->mainFunction != nullptr);

    // Should have CALL to copy constructor (arr is borrowed, needs deep
    // copy). Array<T>'s copy ctor is named after the type (`Array`), mangled as `Array@const Array<int>*` after
    // specialization for T=int.
    bool foundDeepCopy = false;
    for (const auto& block : ir->mainFunction->blocks) {
        for (const auto& instr : block->instructions) {
            if (instr.op == OpRegistry::CALL &&
                (instr.funcName() == ISYM("clone") ||
                 std::string(instr.funcName().c_str()).find("Array@const Array<") != std::string::npos)) {
                foundDeepCopy = true;
                break;
            }
        }
        if (foundDeepCopy) break;
    }
    REQUIRE(foundDeepCopy);
}

// ============================================================================
// Wrong-variant access -- runtime throw + unwind-metadata contract
// ============================================================================

TEST_CASE("Enums - wrong-variant access propagates as throw in both modes",
          "[enums][exec]") {
    // Without unwind metadata the JIT path silently SEGVs: RtlVirtualUnwind
    // fails walking past the JIT main frame (no .pdata) when
    // phorm_enum_wrong_variant throws. With per-function unwind
    // metadata registered via RtlAddFunctionTable, the throw walks
    // cleanly through the JIT frame to whatever C++ caller catches
    // it (Catch2's REQUIRE_THROWS_WITH harness here).
    //
    // The same shape applies to any runtime helper that throws -- we
    // pin the contract via wrong-variant since it has the simplest
    // user-level repro.
    //
    Runtime rt;
    REQUIRE_THROWS_WITH(
        rt.run(R"(
            enum Option { Some(int), None };
            function main() -> int {
                Option opt = Option::None();
                return opt.Some;     // wrong-variant — throws
            }
        )", g_testOptLevel),
        Catch::Contains("wrong variant"));
}

TEST_CASE("Enums - wrong-variant throw unwinds through callee-saved-using frame",
          "[enums][exec][ssa][unwind]") {
    // Validates that the SSA allocator's emitted
    // UWOP_SAVE_NONVOL codes (one per Function::gprSaveSlots
    // entry) drive RtlVirtualUnwind correctly across a SEGV-or-throw walk.
    //
    // The repro forces callee-saved register allocation by keeping many
    // values live across multiple CALL sites — the colourer pushes
    // them into RBX/RSI/RDI/R12-R15 since the caller-saved budget is
    // gone post-CALL. The SSA pipeline's emitCalleeSavedSaveRestore
    // step then writes MOV_MR slot-stores after ALLOC_LOCALS and the
    // matching restores at LEAVE_FRAME, and publishes the slot offsets
    // on Function::gprSaveSlots.
    //
    // The JIT unwind module reads gprSaveSlots and emits one
    // UWOP_SAVE_NONVOL per entry. If those codes get the reg or offset
    // wrong, the OS unwinder restores garbage into the caller's
    // callee-saves and Catch2's REQUIRE_THROWS_WITH harness — whose
    // stack frame definitely uses RBX/RSI/RDI — walks into corrupted
    // state and either crashes or fails the assertion.
    //
    // This exercises the SSA emission path (the default allocator); the
    // legacy reg_alloc path proves itself via the [enums][exec] case above.
    Runtime rt;
    REQUIRE_THROWS_WITH(
        rt.run(R"(
            import string;
            enum Option { Some(int), None };

            // Helper: forces values to be live across a CALL so the
            // SSA colourer pushes them into callee-saved physregs.
            function noisy(int v) -> int {
                print(`noisy got {v}`);
                return v + 1;
            }

            function compute(int a, int b, int c, int d, int e) -> int {
                // Five values, each used after a call — they can't all
                // sit in caller-saved across the calls, so the colourer
                // is forced into callee-saved (RBX/RSI/RDI/R12-R15).
                int va = noisy(a);
                int vb = noisy(b);
                int vc = noisy(c);
                int vd = noisy(d);
                int ve = noisy(e);
                return va + vb + vc + vd + ve;
            }

            function main() -> int {
                int s = compute(1, 2, 3, 4, 5);
                Option opt = Option::None();
                // Wrong-variant access after a callee-saved-using region.
                // The throw walks back through compute()'s SSA frame —
                // the unwinder MUST restore RBX/RSI/RDI/R12-R15 from
                // their RBP-relative slots before crossing into main()
                // and ultimately into Catch2's frame.
                return s + opt.Some;
            }
        )", g_testOptLevel),
        Catch::Contains("wrong variant"));
}

// ============================================================================
// Typecheck diagnostics — bare unit / payload variants in value context
// ============================================================================

TEST_CASE("Enums - bare unit variant in value context suggests ()",
          "[enums][typecheck]") {
    Strng source = R"(
        enum Option : u8 { None, Some(int) }
        function main() -> int {
            Option o = Option::None;
            return 0;
        }
    )";

    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("is a tag"));
    REQUIRE(rt.diag.hasError("Option::None()' to construct"));
}

// No operation outside raw memory may produce a tag that names no variant: that is what
// lets an exhaustive switch drop its default edge. These are the two such paths outside raw
// memory, a direct `.tag` write and a foreign function handing back an enum.
TEST_CASE("Enums - assigning to .tag rejected", "[enums][typecheck]") {
    Strng source = R"(
        enum Option : u8 { None, Some(int) }
        function main() -> int {
            Option o = Option::None();
            o.tag = u8(7);
            return 0;
        }
    )";

    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE(rt.diag.hasError("Cannot assign to an enum's '.tag'"));
}

TEST_CASE("Enums - extern function returning an enum rejected", "[enums][typecheck]") {
    Strng source = R"(
        enum E { A, B, C }
        #from "ucrtbase" { extern function abs(int x) -> E; }
        function main() -> int { return 0; }
    )";

    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE(rt.diag.hasError("foreign code can produce a tag that names no variant"));
}

TEST_CASE("Enums - bare payload variant in value context suggests (...)",
          "[enums][typecheck]") {
    Strng source = R"(
        enum Option : u8 { None, Some(int) }
        function main() -> int {
            Option o = Option::Some;
            return 0;
        }
    )";

    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("requires a payload"));
    REQUIRE(rt.diag.hasError("Option::Some(...)' to construct"));
}

TEST_CASE("Enums - bare unit variant remains valid as tag compare",
          "[enums][typecheck]") {
    Strng source = R"(
        enum Option : u8 { None, Some(int) }
        function main() -> int {
            Option o = Option::None();
            return (o.tag == Option::None) ? 1 : 0;
        }
    )";

    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE_FALSE(rt.diag.hasErrors());
}

// The packed layout (reference ch03): the payload directly after the tag, a total of 8 bytes or
// less rounded up to a power of two, a larger one exactly tag plus payload. Natural alignment
// (enum-natural-align=1) was measured and declined as the default.
TEST_CASE("Enums - a payload sits directly after the tag", "[enums][layout][exec]") {
    Strng source = R"(
        import std;
        enum OptI : u8 { SomeI(int), NoneI };
        enum OptD : u8 { SomeD(double), NoneD };
        enum OptS : u8 { SomeS(string), NoneS };
        enum OptB : u8 { SomeB(bool), NoneB };
        enum Wide : u32 { W(u8), V };
        function main() -> int {
            int bad = 0;
            if (sizeof<OptI>() != 8) { bad += 1; }
            if (sizeof<OptD>() != 9) { bad += 2; }
            if (sizeof<OptS>() != 17) { bad += 4; }
            if (sizeof<OptB>() != 2) { bad += 8; }
            if (sizeof<Wide>() != 8) { bad += 16; }
            OptD d = OptD::SomeD(2.5);
            const double* at1 = double*(u8*(&d) +@ 1);
            if (*at1 != 2.5) { bad += 32; }
            OptS s = OptS::SomeS(string("hello"));
            if (s.tag != OptS::SomeS || len(s.SomeS) != 5) { bad += 64; }
            OptI i = OptI::SomeI(-7);
            if (i.SomeI != -7) { bad += 128; }
            return bad;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 0);
}

// A payload read is guarded by a tag test that calls __enum_wrong_variant. Where the source
// has just tested the same tag, the guard repeats that test, and CFG simplification folds a
// branch a dominating guard on the same condition decided: the same condition means the same
// width, so the guard compares at the tag's width, as `x.tag == V` does. Without the fold
// each of these functions keeps a call it never makes, and with it a frame.
TEST_CASE("Enums - a payload read under its own tag test keeps no variant guard", "[enums][cfg]") {
    const char* src = R"(
        enum Opt : u8 { NoneI, SomeI(int) };
        enum OptL : u8 { NoneL, SomeL(i64) };
        enum OptW : u32 { NoneW, SomeW(int) };
        #noinline function by_ptr(Opt* o) -> int {
            if (o.tag == Opt::SomeI) { return o.SomeI; }
            return -1;
        }
        #noinline function by_value(OptL o) -> i64 {
            if (o.tag == OptL::SomeL) { return o.SomeL; }
            return -1;
        }
        #noinline function wide_tag(OptW* o) -> int {
            if (o.tag == OptW::SomeW) { return o.SomeW; }
            return -1;
        }
        function main() -> int {
            int bad = 0;
            Opt a = Opt::SomeI(41);
            Opt n = Opt::NoneI();
            if (by_ptr(&a) != 41 || by_ptr(&n) != -1) { bad += 1; }
            OptL l = OptL::SomeL(7);
            OptL ln = OptL::NoneL();
            if (by_value(l) != 7 || by_value(ln) != -1) { bad += 2; }
            OptW w = OptW::SomeW(9);
            OptW wn = OptW::NoneW();
            if (wide_tag(&w) != 9 || wide_tag(&wn) != -1) { bad += 4; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the dominating-guard fold is -O2's
    for (const char* fn : { "by_ptr@", "by_value@", "wide_tag@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "__enum_wrong_variant") == 0);
    }
}

// The library's `!` on a Result tests the tag for `ok` and then reads `.ok`: the test and the
// payload's guard are one condition, so the success path keeps no guard. Tested for `error`
// instead, the guard asks something the test never answered (that a tag which is not `error`
// is `ok`) and every `x!` keeps a compare, a branch and a call it never makes. A
// `Result<string, T>`, which is what `T!` names: one passed by address, its tag read once.
TEST_CASE("Enums - Result's ! keeps no variant guard on the ok path", "[enums][cfg][result]") {
    const char* src = R"(
        import string;
        import result;

        #noinline function parse_pos(int x) -> Result<string, int> {
            if (x < 0) { return Result<string, int>::error(string("negative")); }
            return Result<string, int>::ok(x);
        }
        #noinline function chain(int x) -> Result<string, int> {
            int v = parse_pos(x)!;
            return Result<string, int>::ok(v + 1);
        }
        #noinline function named(int x) -> Result<string, int> {
            Result<string, int> r = parse_pos(x);
            int v = r!;
            return Result<string, int>::ok(v * 2);
        }
        function main() -> int {
            int bad = 0;
            Result<string, int> a = chain(5);
            if (a.tag != Result<string, int>::ok || a.ok != 6) { bad += 1; }
            Result<string, int> b = chain(-4);
            if (b.tag != Result<string, int>::error || len(b.error) != 8) { bad += 2; }
            Result<string, int> c = named(7);
            if (c.tag != Result<string, int>::ok || c.ok != 14) { bad += 4; }
            Result<string, int> d = named(-3);
            if (d.tag != Result<string, int>::error || len(d.error) != 8) { bad += 8; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the dominating-guard fold is -O2's
    // Each has two paths and one guard left, and it is the error path's: that one reads
    // `.error` under a test for `ok`, which decides nothing about `error`. So the guard
    // that survives tests the tag for `error` (0), not for `ok` (1).
    for (const char* fn : { "chain@", "named@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "name=__enum_wrong_variant ") == 1);   // the calls, however encoded
        const size_t jump = body.find("-> enum_ok");
        REQUIRE(jump != std::string::npos);
        const size_t jumpLine = body.rfind('\n', jump);
        REQUIRE(jumpLine != std::string::npos);
        REQUIRE(jumpLine > 0);
        const size_t guardLine = body.rfind('\n', jumpLine - 1) + 1;
        const std::string guard = body.substr(guardLine, jumpLine - guardLine);
        INFO(guard);
        CHECK(guard.find(", 1") == std::string::npos);
    }
}

// `??` reads one payload, so it has one test to make: for the variant it reads. Tested for the
// other one (`none`, `error`), the read's guard asks what the test never answered and every
// `x ?? d` keeps a compare, a branch and a call to __enum_wrong_variant it never makes.
TEST_CASE("Enums - ?? keeps no variant guard", "[enums][cfg][result][optional]") {
    const char* src = R"(
        import string;
        import result;
        import optional;

        #noinline function or_default(i64?* o, i64 d) -> i64 { return *o ?? d; }
        #noinline function ok_or(Result<string, int>* r, int d) -> int { return *r ?? d; }
        // One that arrives in a register: its tag is read twice, each a narrow copy of it.
        #noinline function by_value(int? o, int d) -> int { return o ?? d; }
        function main() -> int {
            int bad = 0;
            int? five = Optional<int>::value(-5);
            int? none = Optional<int>::none();
            if (by_value(five, 3) != -5 || by_value(none, 3) != 3) { bad |= 4; }
            i64? some = Optional<i64>::value(70);
            i64? nothing = Optional<i64>::none();
            if (or_default(&some, 3) != 70 || or_default(&nothing, 3) != 3) { bad |= 1; }
            Result<string, int> good = Result<string, int>::ok(9);
            Result<string, int> failed = Result<string, int>::error(string("no"));
            if (ok_or(&good, 4) != 9 || ok_or(&failed, 4) != 4) { bad |= 2; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the dominating-guard fold is -O2's
    for (const char* fn : { "or_default@", "ok_or@", "by_value@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "__enum_wrong_variant") == 0);
    }
}

// A field read straight off `!` (`f()!.field`): the unwrapped value is a temporary, not storage,
// so IRGen materialises it as it does a call result. It asked for the address of the unary `!`
// instead and stopped ("only a dereference has one"), after the checker had accepted the
// program. Both a small payload (returned in a register) and one owning a string are read.
TEST_CASE("Enums - a field read off a ! result", "[enums][result][exec]") {
    Strng source = R"(
        import std;
        struct Small { int a; int b; };
        struct Big { string s; int n; };
        function small(bool ok) -> Result<string, Small> {
            if (!ok) { return Result<string, Small>::error("no"); }
            Small v;
            v.a = 3;
            v.b = 4;
            return Result<string, Small>::ok(v);
        }
        function big() -> Result<string, Big> {
            Big v;
            v.s = "hello";
            v.n = 7;
            return Result<string, Big>::ok(v);
        }
        function use() -> Result<string, int> {
            const int b = small(true)!.b;
            const string s = big()!.s;
            const int n = big()!.n;
            const int never = small(false)!.a;
            return Result<string, int>::ok(b + n + never);
        }
        function sum() -> Result<string, int> {
            return Result<string, int>::ok(small(true)!.b * 100 + big()!.n * 10 + int(len(big()!.s)));
        }
        function main() -> int {
            int bad = 0;
            const Result<string, int> u = use();
            if (u.tag != Result<string, int>::error || u.error != "no") { bad += 1; }
            const Result<string, int> s = sum();
            if (s.tag != Result<string, int>::ok || s.ok != 475) { bad += 2; }
            return bad;
        }
    )";
    REQUIRE(Runtime().run(source, g_testOptLevel) == 0);
}
