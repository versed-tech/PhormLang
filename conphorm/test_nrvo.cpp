// NRVO (Named Return Value Optimization) Tests
// Tests that returning a single named local variable on all paths
// constructs the value directly in the caller's memory (no copy).
//
// NRVO only applies when:
//   - Return type size > 8 (hidden return pointer exists)
//   - Return type needsCleanup
//   - ALL return paths return the same named local variable
//   - Variable is not a parameter or global
//
// The observable-behavior cases (dtor counts, string/array/struct results)
// live in scripts/selftests/nrvo_selftest.phorm. What remains here inspects the
// compiler's output directly and cannot be expressed as a Phorm value check:
// the DROP-count trace for the small-struct (no-NRVO) case, and the three
// "elides memcpy" cases that assert the emitted function has no memcpy call.

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// ============================================================================
// Small struct (≤8 bytes) — NRVO does not apply (no hidden return pointer).
// Count DROP executions in the IR trace to prove the return-consumed local is
// not double-dropped.
// ============================================================================

TEST_CASE("NRVO - small struct with dtor (Array, no NRVO)", "[nrvo][exec]") {
    // Array<T> is 8 bytes (thin pointer) — no hidden return pointer, NRVO can't apply.
    // Count DROP executions: expect drops for the array in both makeArray and main.
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        import array;
        function makeArray() -> int[] {
            int[] result = [10, 20, 30];
            return result;
        }
        function main() -> int {
            int total = 0;
            {
                int[] a = makeArray();
                total = a[0] + a[1] + a[2];
            }
            return total;
        }
    )");
    REQUIRE(ir);
    rt.runPipeline(*ir, g_testOptLevel);
    std::string trace = executeWithTrace(*ir);
    int drops = countExecutedDrops(trace);
    // makeArray: local consumed by return (no DROP) + main: a gets DROP at scope exit = 1
    REQUIRE(drops == 1);
}

// ============================================================================
// Return expression elision — return someFunc(...) / ternary / literal writes
// directly to the hidden return pointer, no temp + memcpy.
// ============================================================================

TEST_CASE("NRVO - return CALL expression elides memcpy", "[nrvo][ir]") {
    // return concat(a, b) should write directly to hidden return pointer
    // without an intermediate temp + memcpy. `wrapper` is #noinline: called once, it would
    // expand into main and lose its own body.
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        import string;
        #noinline function wrapper() -> string {
            return concat("hello", " world");
        }
        function main() -> int {
            string s = wrapper();
            return int(len(s));
        }
    )");
    REQUIRE(ir);
    rt.runPipeline(*ir, g_testOptLevel);

    Function* func = findFunctionByName(ir, "wrapper");
    REQUIRE(func);

    // The wrapper should NOT contain a memcpy call — concat writes directly
    // to the hidden return pointer via preAllocatedRetReg_.
    REQUIRE_FALSE(functionHasCall(func, "memcpy"));
}

TEST_CASE("NRVO - return ternary elides memcpy", "[nrvo][ir]") {
    // Ternary branches construct string directly at the hidden return pointer
    // via destAddr threading through genExpr → applyAutoDeref → emitConvertingConstruct.
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        import string;
        function yesno(bool b) -> string {
            return b ? "yes" : "no";
        }
        function main() -> int {
            string s = yesno(true);
            return int(len(s));
        }
    )");
    REQUIRE(ir);
    rt.runPipeline(*ir, g_testOptLevel);

    Function* func = findFunctionByName(ir, "yesno");
    REQUIRE(func);

    // No memcpy — converting constructor writes directly to hidden return pointer
    REQUIRE_FALSE(functionHasCall(func, "memcpy"));
}

TEST_CASE("NRVO - return string literal elides memcpy", "[nrvo][ir]") {
    // return "literal" constructs string directly at hidden return pointer
    // via destAddr threading through genExpr → applyAutoDeref → emitConvertingConstruct.
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        import string;
        function make() -> string {
            return "hello";
        }
        function main() -> int {
            string s = make();
            return int(len(s));
        }
    )");
    REQUIRE(ir);
    rt.runPipeline(*ir, g_testOptLevel);

    Function* func = findFunctionByName(ir, "make");
    REQUIRE(func);

    // No memcpy — converting constructor writes directly to hidden return pointer
    REQUIRE_FALSE(functionHasCall(func, "memcpy"));
}

// Regression: a struct-valued ternary (`cond ? lvalue : T(...)`) whose result
// type is a >8-byte aggregate that does NOT need cleanup -- e.g. a 16-byte
// string_view -- must not go through genIfExpr's SCALAR merge (a single
// mov_rr). A >8-byte struct is returned BY ADDRESS, so only the address would
// move; the caller's binding slot would never be populated (0xCC garbage under
// the interpreter), and reading it (string(l)) dereferences a poison pointer /
// absurd length. The `ownedToDest` gate fires on `needsCleanup || size > 8`,
// so each branch materializes its value directly into the dest slot (deep-copy
// for the lvalue branch, move for the temp branch).
TEST_CASE("NRVO - struct-valued ternary (string_view) materializes into dest",
          "[nrvo][exec][ternary]") {
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        import string;
        function main() -> int {
            string_view[] arr;
            push(arr, string_view("hello world, a reasonably long line"));
            int k = 0;
            int nr = 1;
            // then-branch: an lvalue array element (deep-copied);
            // else-branch: a constructed temporary (moved).
            string_view l = (k < nr) ? arr[k] : string_view("");
            string s = string(l);   // materialize the viewed bytes
            return int(len(s));     // 35 if l was copied correctly
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 35);
}

// Regression: a struct-valued ternary whose result is a >8-byte POD with NO
// user copy constructor (a plain multi-field struct). genIfExpr's
// materializeOwnedIntoDest copies a borrow/lvalue branch via emitCopyConstruct
// and must not ignore its return value: for a type with no copy ctor that call
// emits nothing and returns false, so the destination slot would never be
// written and the binding read 0xCC garbage (the string_view test above cannot
// show it: string_view HAS a copy ctor). It falls back to the structural
// emitInlineCopy (+ field copy) the same way emitStoreGlobal does. Both branches
// are plain lvalues, so both take the borrow/copy path.
TEST_CASE("NRVO - ternary of a >8 POD with no copy ctor deep-copies into dest",
          "[nrvo][exec][ternary]") {
    Runtime rt;

    auto result = rt.run(R"(
        struct I3 { int a; int b; int c; };
        function I3(int a, int b, int c) -> I3 { I3 v; v.a = a; v.b = b; v.c = c; return v; }
        function main() -> int {
            I3 x = I3(1, 2, 3);
            I3 y = I3(4, 5, 6);
            bool c = true;
            I3 r = c ? x : y;              // 12-byte POD, no copy ctor, borrow branches
            return r.a * 100 + r.b * 10 + r.c;   // 123 if x was deep-copied
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 123);
}

// Regression: a >8-byte struct produced by a BLOCK expression whose trailing
// value is a constructor call -- `POD d = { stmt; POD(...) };`. genVarDecl
// threads currentDestSlot_ (d's slot) into the block-expr, and genCall's
// constructor path must honour it rather than build into a fresh temp, or d's
// slot stays uninitialized (garbage). A DIRECT `POD d = POD(...)` cannot show
// it, because genVarDecl routes that through its own convertCtor path; a ctor
// in any other value position (block-expr trailing, ...) reaches genCall, which
// honours currentDestSlot_ exactly as prepareCallResult does for regular calls.
TEST_CASE("NRVO - block-expr trailing ctor of a >8 struct builds into the binding",
          "[nrvo][exec][blockexpr]") {
    Runtime rt;

    auto result = rt.run(R"(
        struct I3 { int a; int b; int c; };
        function I3(int a, int b, int c) -> I3 { I3 v; v.a = a; v.b = b; v.c = c; return v; }
        function main() -> int {
            I3 d = { int t = 10; I3(t, 20, 30) };   // trailing ctor value
            return d.a + d.b + d.c;                  // 60 if built into d
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 60);
}

// Regression: a struct LITERAL `T{...}` as a block-expr trailing value -- the
// sibling of the ctor-call case. genStructLiteral, like genCall's ctor path,
// must not allocate its own slot and ignore currentDestSlot_, or the value never
// reaches the binding. Both route through the shared acquireValueSlot, which
// honours the caller's destination for size > 8 (the single place that keeps
// value-producers from dropping the destination).
TEST_CASE("NRVO - block-expr trailing struct literal of a >8 struct builds into the binding",
          "[nrvo][exec][blockexpr]") {
    Runtime rt;

    auto result = rt.run(R"(
        struct I3 { int a; int b; int c; };
        function main() -> int {
            I3 d = { int t = 1; I3{t, 2, 3} };   // trailing struct literal
            return d.a * 100 + d.b * 10 + d.c;    // 123 if built into d
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 123);
}
