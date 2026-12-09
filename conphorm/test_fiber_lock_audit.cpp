// ============================================================================
// Fiber lock audit -- mechanism tests.
//
// These validate the audit BOOKKEEPING directly (the functions are compiled in
// every config; only the instrumentation call sites are gated behind
// PHORM_FIBER_LOCK_AUDIT). They stand in for the fiber_fault_return checkpoint:
// `phorm_fiber_lock_checkpoint` is exactly what that trampoline calls, and a
// non-empty held-set there is the stranded-lock / dump_allocs-deadlock class.
//
// The real end-to-end path (an actor/coro fiber actually stranding a lock via
// Mechanism B) is covered by http_conformance in the gate (which hangs on a
// stranded lock) and, positively, by the instrumented ASan gate config
// where phorm_fiber_lock_audit_violations() must stay zero across the actor +
// TRACK_ALLOCS runs.
// ============================================================================

#include <platphorm/fiber_lock_audit.h>
#include <platphorm/runtime_helpers.h>    // phorm_alloc_tracker_enabled, phorm_dump_allocs

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>              // g_testOptLevel

// RAII scope: the enclosed program DELIBERATELY trips a trackFree diagnostic
// (a double-free) as the thing under test, so the runtime tags that stderr line
// "[TRACK_ALLOCS_EXPECTED]" and the gate's alert scan does not count it as a
// regression. Exception-safe: the interp coroutine path lets the diagnostic
// throw propagate out of run, and ~ExpectedAllocAlert still pops the scope.
struct ExpectedAllocAlert {
    ExpectedAllocAlert()  { phorm_expect_alloc_alert(1); }
    ~ExpectedAllocAlert() { phorm_expect_alloc_alert(0); }
};

TEST_CASE("fiber lock audit - clean acquire/release leaves no strand",
          "[fiber_seh][fiber_lock_audit]") {
    phorm_fiber_lock_audit_reset();
    int m1 = 0, m2 = 0;   // stand-in lock addresses
    phorm_fiber_lock_acquired(&m1);
    phorm_fiber_lock_acquired(&m2);
    phorm_fiber_lock_released(&m2);
    phorm_fiber_lock_released(&m1);
    // Everything released before the checkpoint (the unlock-before-throw
    // invariant): fiber_fault_return would see an empty set -- no violation.
    REQUIRE(phorm_fiber_lock_checkpoint("test-clean") == 0);
    REQUIRE(phorm_fiber_lock_audit_violations() == 0);
}

TEST_CASE("fiber lock audit - a lock held at the checkpoint is flagged + counted",
          "[fiber_seh][fiber_lock_audit]") {
    phorm_fiber_lock_audit_reset();
    int held = 0;
    phorm_fiber_lock_acquired(&held);
    // Simulate Mechanism B abandoning the C++ stack with `held` still locked:
    // the release never runs, so the checkpoint reports exactly one stranded
    // lock and counts it. (This prints a [FIBER_LOCK_AUDIT] line to stderr.)
    REQUIRE(phorm_fiber_lock_checkpoint("test-strand") == 1);
    REQUIRE(phorm_fiber_lock_audit_violations() == 1);
    // The checkpoint clears the abandoned set so it can't leak into the next
    // fiber that reuses this worker thread.
    REQUIRE(phorm_fiber_lock_checkpoint("test-after-clear") == 0);
    REQUIRE(phorm_fiber_lock_audit_violations() == 1);  // cumulative, unchanged
    phorm_fiber_lock_audit_reset();
}

TEST_CASE("fiber lock audit - nested locks: only the unreleased ones strand",
          "[fiber_seh][fiber_lock_audit]") {
    phorm_fiber_lock_audit_reset();
    int a = 0, b = 0, c = 0;
    phorm_fiber_lock_acquired(&a);
    phorm_fiber_lock_acquired(&b);
    phorm_fiber_lock_acquired(&c);
    phorm_fiber_lock_released(&b);   // released out of LIFO order — tolerated
    REQUIRE(phorm_fiber_lock_checkpoint("test-nested") == 2);  // a + c remain
    REQUIRE(phorm_fiber_lock_audit_violations() == 2);
    phorm_fiber_lock_audit_reset();
}

// ============================================================================
// End-to-end instance regression: a TRACK_ALLOCS diagnostic throw
// fired ON A REAL actor / coroutine FIBER must not strand the tracker's per-entry
// lock. This is the http_conformance dump_allocs hang in miniature, exercising
// the actual fiber_seh Mechanism B path (VEH → fiber_fault_return → the audit
// checkpoint) rather than the bookkeeping stand-ins above.
//
// A double-free trips trackFree's diagnostic throw; trackFree audit-releases and
// unlocks info->mtx BEFORE the throw propagates, so the checkpoint at
// fiber_fault_return sees an empty held-set and dump_allocs (which locks each
// info.mtx) completes instead of blocking forever. Tracker-gated: without
// PHORM_TRACK_ALLOCS there is no diagnostic throw AND a raw double-free would
// corrupt the heap, so the scenario only makes sense with the tracker on.
// ============================================================================

TEST_CASE("fiber lock audit - actor double-free throw leaves tracker unstranded",
          "[fiber_seh][fiber_lock_audit][actors][exec]") {
    if (!phorm_alloc_tracker_enabled()) { SUCCEED("tracker disabled in this config"); return; }
    phorm_fiber_lock_audit_reset();
    Runtime rt;
    // The actor double-frees on its fiber: the second free trips trackFree's
    // diagnostic throw -> fiber_seh Mechanism B abandons the C++ stack. The
    // double-free is deliberate (the thing under test), so mark it expected.
    ExpectedAllocAlert _expectDoubleFree;
    auto result = rt.run(R"(
        actor dbl() receives int {
            int m = receive();
            u8* p = alloc(64);
            free(p);
            free(p);   // double-free -> diagnostic throw on the actor fiber
        }
        function main() -> int {
            actor<dbl>* a = spawn(dbl);
            send(a, 1);
            wait_for_actor(a, 5000);
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    // The motivating hang: if info->mtx were stranded, this blocks forever.
    phorm_dump_allocs();
    // Direct invariant proof: the checkpoint saw no C++ lock still held at any
    // fiber_fault_return during the run.
    REQUIRE(phorm_fiber_lock_audit_violations() == 0);
}

TEST_CASE("fiber lock audit - coroutine double-free throw leaves tracker unstranded",
          "[fiber_seh][fiber_lock_audit][coroutine][exec]") {
    if (!phorm_alloc_tracker_enabled()) { SUCCEED("tracker disabled in this config"); return; }
    phorm_fiber_lock_audit_reset();
    Runtime rt;
    // A coroutine double-frees while resume() drives its body. How the fault is
    // handled differs by config, but the tracker invariant is the same in both:
    //   - JIT: the body runs on the coro fiber and its C++ throw cannot unwind the
    //     JIT frames, so fiber_seh abandons the coro via Mechanism B (coro_fault_
    //     return) and resume() returns with the coro dead -> main returns 0.
    //   - Interp: the body's C++ EH unwinds normally (no JIT frames) and the throw
    //     propagates to the resumer (Mechanism A intent), surfacing out of
    //     run.
    // EITHER way trackFree released info->mtx before the throw, so the per-entry
    // lock is never stranded. Tolerate the config-dependent program outcome and
    // assert only that invariant.
    const char* src = R"(
        function main() -> int {
            auto c = coroutine() -> int {
                u8* p = alloc(64);
                free(p);
                free(p);   // double-free -> diagnostic throw on the coro body
                return 0;
            };
            auto r = resume(c);
            return 0;
        }
    )";
    try {
        ExpectedAllocAlert _expectDoubleFree;   // deliberate double-free under test
        auto result = rt.run(src, g_testOptLevel);
        (void)result;   // JIT path: coro dies, main returns 0
    } catch (...) {
        // Interp path: the coro body exception propagates to the resumer.
    }
    // The motivating hang: if info->mtx were stranded, this blocks forever.
    phorm_dump_allocs();
    // Direct invariant proof: no C++ lock was still held at any fiber_fault_return.
    REQUIRE(phorm_fiber_lock_audit_violations() == 0);
}

// NOTE: there is no "tight-stack" variant of the double-free tests; it would be
// inherently brittle. The tracker's double-free DIAGNOSTIC path is itself
// stack-heavy (std::string history building + formatSiteOrAddr ->
// initRuntimeSymbols symbol resolution, all on the fiber): under JIT it overflows
// a spawn<8> (8 KB) actor fiber and survives from spawn<12> up (default is 16 KB).
// A stack overflow HW-faults and kills the process regardless of lock discipline,
// which is a DIFFERENT problem from the stranded-lock one guarded here -- and the
// only survivable-but-reduced window sits right at a threshold that shifts if the
// diagnostic's footprint changes, i.e. a future-flaky test. The no-strand property
// is gated by the two default-stack double-free tests above (each calls
// phorm_dump_allocs -- which would hang on a stranded AllocInfo::mtx -- and asserts
// violations()==0) plus the always-on Release audit (PHORM_FIBER_LOCK_AUDIT is a
// compile define in platphorm.vcxproj).
