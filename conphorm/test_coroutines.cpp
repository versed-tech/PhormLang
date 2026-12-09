// test_coroutines.cpp - per-suspend-point cleanup (leak) cases only.
//
// The runtime behavior of coroutines (yield/resume/try_get, ExecutableResult
// Value/Done tags, dead/suspended status, capture, conditional yield, send/recv
// across int/i64/double/string/enum, typed yields, and the `coroutine name(...)`
// declaration form) is in scripts/selftests/coroutines_selftest.phorm.
//
// What stays here needs the C++ allocation tracker: `requireRunsCleanNoLeak`
// reads phorm_live_alloc_count()/_bytes() (count-returning runtime helpers that
// are NOT Phorm intrinsics -- Phorm only has the print-only `dump_allocs()`) and
// asserts a SCOPED before/after delta of zero around the snippet. That per-
// suspend frame-dtor guarantee (a coroutine dropped mid-yield frees its owned
// fiber-frame locals) can't be self-asserted by a running program. Neither can a
// compile-time refusal, which is the other thing kept here.

#include <platphorm/runtime_helpers.h>   // phorm_alloc_tracker_enabled / counters

#include <transphorm/ast.h>             // Program (parseProgram's result)
#include <transphorm/phorm_runtime.h>   // Runtime, its diagnostics

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// =========================================================================
// Per-suspend-point cleanup
// =========================================================================
// Coroutines that yield while owning Phorm-level resources (string, Array,
// owned struct handles) on their fiber stack would leak those when the handle
// is dropped without resuming -- the fiber stack just going back to the pool
// with the locals' destructors never run. Drop-elab records, per
// CORO_YIELD, which owned slots are alive; IRGen synthesizes
// __frame_dtor_<bodyName>(suspendId, framePtr), and phorm_coro_destroy invokes
// it when status == Suspended. These pin that the cleanup path runs.

TEST_CASE("Coroutine - destroyed mid-yield runs frame dtor for owned string",
          "[coroutine][cleanup][exec]") {
    // String "alpha" is heap-allocated by the body, alive on the fiber
    // stack at the yield, then never resumed. Without per-suspend
    // cleanup the string's heap buffer leaks. With it, the frame dtor
    // calls string's destructor and the alloc count comes back to zero.
    requireRunsCleanNoLeak(R"(
import string;
function main() -> int {
    auto coro = coroutine() -> int {
        string s = "alpha";
        yield 1;
        return 0;
    };
    auto r = resume(coro);
    // Drop coro here without resuming again. The body is parked at the
    // first yield; `s` is still alive on its fiber frame.
    return r.Value;
}
)", 1);
}

TEST_CASE("Coroutine - resumed past yield leaves currentSuspendId clean",
          "[coroutine][cleanup][exec]") {
    // After a successful resume past a yield, the body owns its locals
    // again and its own epilogue destroys them. The post-suspend
    // __set_suspend(-1) cleared currentSuspendId so the destroy path
    // does NOT re-run the frame dtor (which would double-destroy the
    // already-cleaned slots). r2 is Done (tag != Value) once the body
    // has returned, so we only read r1.Value to get the yield value.
    requireRunsCleanNoLeak(R"(
import string;
function main() -> int {
    auto coro = coroutine() -> int {
        string s = "beta";
        yield 7;
        return 0;
    };
    auto r1 = resume(coro);
    auto r2 = resume(coro);  // body returns past s's scope-end
    return r1.Value;
}
)", 7);
}

// A coroutine literal evaluates straight to a handle that nothing calls, so a parameter could
// never receive a value. Accepted, it would be undeclared in the body ("Undefined variable")
// and have no type for IRGen to give it.
TEST_CASE("Coroutine literal - a parameter list is refused with a pointer to captures",
          "[coroutines][parsing][diagnostic]") {
    Runtime rt;
    auto program = parseProgram(rt, R"(
function main() -> int {
    auto co = coroutine(double x) -> int { yield 1; };
    return 0;
}
)", "<input>", ISymbol{});
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("A coroutine literal takes no parameters"));
}
