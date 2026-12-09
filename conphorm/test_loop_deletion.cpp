// Exit-value replacement + dead-loop deletion.
//
// Structural tests run the full O2 pipeline on one function in ISOLATION and
// count the surviving loop-test compares -- 0 means the loop was deleted.
//
// They are HIDDEN (a leading `.` in the tag) and take their flags from the
// ENVIRONMENT, because `loop-delete` and `full-unroll` are read into
// function-local statics: the value latches on the first read anywhere in the
// process, so a scoped FlagOverride is inert after that and the test silently
// measures the wrong configuration. The gate runs each hidden tag in its
// own process with the value set before anything reads it, as it does for
// [.loop-rotate] and [.actor-stack-off].

#include <platphorm/flag_registry.h>

#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>      // Op::CMP_RR / CMP_RI
#include <transphorm/phorm_runtime.h>    // optLevelToConfig

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>     // runPipeline, PipelineConfig

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <string>

namespace {

struct Shape { int compares = -1; int loops = -1; };

// Compile `fn`, run the full O2 pipeline in isolation with loop-delete forced
// on/off, and report the surviving loop-test compares + recognized loops.
Shape measure(Runtime& rt, const char* src, const char* fn) {
    Shape s;
    auto cfg = buildCFGForFunction(rt, src, fn);   // parse + CFG only (no module load)
    if (!cfg || !cfg->function) return s;
    const PipelineConfig config = optLevelToConfig(OptLevel::O2);
    // NO FlagOverride. `loop-delete` and `full-unroll` are read into function-local
    // statics, so the value is latched on the FIRST read anywhere in the process and
    // a scoped override cannot change it afterwards. Both flags come from the
    // ENVIRONMENT instead, set by the gate before anything reads them; the cases
    // below are hidden so no default run picks them up. `full-unroll` has to be off
    // for these counts to mean anything, because a constant-trip `while (i < 10)` is
    // unrolled away entirely and takes the loop structure the assertions inspect
    // with it.
    runPipeline(rt.callables, *cfg, config);
    int cmps = 0;
    for (auto& b : cfg->blocks) {
        if (!b || !b->irBlock) continue;
        for (auto& in : b->irBlock->instructions)
            if (in.op == Op::CMP_RR || in.op == Op::CMP_RI) ++cmps;
    }
    s.compares = cmps;
    s.loops = static_cast<int>(cfg->loops.size());
    return s;
}

// A side-effect-free constant-trip loop whose only output is its final counter:
// exit-value replacement folds `return i` to `return 10`, then the loop is dead
// and deleted.
const char* kConstLoop = R"(
function f() -> int { int i = 0; while (i < 10) { i = i + 1; } return i; }
function main() -> int { return 0; }
)";

// An accumulator loop: `s` is a live-out reduction defined inside the loop, and
// the loop is deleted only through `s`'s closed form.
const char* kAccum = R"(
function f() -> int { int s = 0; int i = 0; while (i < 10) { s = s + i; i = i + 1; } return s; }
function main() -> int { return 0; }
)";

} // namespace

// HIDDEN (leading `.`), and SPLIT IN TWO. This claim is a comparison between the
// pass on and the pass off. Two `measure` calls in one process with a scoped
// override between them cannot make it: the flag is read into a static, so both
// calls see whichever value was latched first and the comparison silently becomes
// "off vs off" or "on vs on". Neither half can move to the other's process, so the
// two halves are two tests, each asserting only what its own process can observe,
// and the gate runs each with the flag in the environment, as for `[.loop-rotate]`.
//
// Loop deletion is O2-only (it needs loop rotation, which is O2-gated, and the isolated
// pipeline reads the ambient opt level), so the gate passes -O2; the exec case
// below covers correctness at every level and stays in the default run.
TEST_CASE("loop deletion: without deletion the constant loop's test survives (needs PHORM_LOOP_DELETE=0 PHORM_FULL_UNROLL=0)",
          "[.loop-delete-off]") {
    requireLegFlag("loop-delete", 0, "loop-delete-off");
    requireLegFlag("full-unroll", 0, "loop-delete-off");
    if (g_testOptLevel != OptLevel::O2) return;
    Runtime rt;
    Shape off = measure(rt, kConstLoop, "f");
    CHECK(off.compares >= 1);
}

TEST_CASE("loop deletion: dead constant loop is deleted (exit value folded) (needs PHORM_LOOP_DELETE=1 PHORM_FULL_UNROLL=0)",
          "[.loop-delete-on]") {
    requireLegFlag("loop-delete", 1, "loop-delete-on");
    requireLegFlag("full-unroll", 0, "loop-delete-on");
    if (g_testOptLevel != OptLevel::O2) return;
    Runtime rt;
    Shape on = measure(rt, kConstLoop, "f");
    CHECK(on.compares == 0);      // with deletion the whole loop is gone
    CHECK(on.loops == 0);
}

TEST_CASE("loop deletion: accumulator loop (live-out reduction) IS deleted via its closed form (needs PHORM_LOOP_DELETE=1 PHORM_FULL_UNROLL=0)",
          "[.loop-delete-on]") {
    requireLegFlag("loop-delete", 1, "loop-delete-on");
    requireLegFlag("full-unroll", 0, "loop-delete-on");
    if (g_testOptLevel != OptLevel::O2) return;
    Runtime rt;
    Shape on = measure(rt, kAccum, "f");
    // `s` is live-out, and that is no reason for the loop to stay: the degree-2
    // chrec closes `s += i` to the triangular form, the merge-exit rewrite
    // replaces the live-out use with it, and the loop is then dead. The live-out
    // is the thing being replaced.
    //
    // Being live-out still has to mean the VALUE survives, and that is
    // deliberately NOT asserted here: the exec case below runs this exact shape
    // (`h_acc()` = 45) through the default pipeline, so structure and value are
    // checked by separate tests rather than one standing in for the other.
    CHECK(on.compares == 0);
    CHECK(on.loops == 0);
}

// `s += c` with c not changing in the loop is start + trips * c: one multiply, and a select
// for the loop that does not run. It stayed a loop (unrolled for a constant c, vectorized
// for a parameter, 78 instructions), the closed form covering only the counter and a sum of
// the counter. The value is checked at every level; the shape at -O2, where the loop passes run.
TEST_CASE("exit values: an accumulator of a loop-invariant addend is one multiply",
          "[scev][loop-delete][exec]") {
    const char* src = R"(
        #noinline function add_param(int n, i64 c) -> i64 {
            i64 s = 0;
            for 0..n : _ { s += c; }
            return s;
        }
        #noinline function add_const(int n) -> i64 {
            i64 s = 0;
            for 0..n : _ { s += 7; }
            return s;
        }
        function main() -> int {
            if (add_param(10, 9) != 90) { return 1; }
            if (add_param(0, 9) != 0) { return 2; }
            if (add_param(-3, 9) != 0) { return 3; }
            if (add_const(10) != 70) { return 4; }
            if (add_const(0) != 0) { return 5; }
            return 0;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;
    for (const char* fn : {"add_param@", "add_const@"}) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "imul") == 1);
        CHECK(countOf(body, " -> ") == 0);   // no jump: no loop, and no branch round one
    }
}

// Exec: every counted-loop shape stays correct under the default (loop-delete ON)
// pipeline -- const replace+delete, descending, symbolic-not-entered (kept),
// symbolic-dead-IV (deleted), and a live-out accumulator (kept).
TEST_CASE("loop deletion: counted-loop shapes stay correct with deletion",
          "[scev][loop-delete][exec]") {
    Runtime rt;
    const char* src = R"(
        function f_const() -> int { int i=0; while (i<10){i=i+1;} return i; }   // 10
        function f_desc()  -> int { int i=10; while (i>0){i=i-1;} return i; }   // 0
        function f_sym(int n) -> int { int i=0; while (i<n){i=i+1;} return i; } // f(0)=0, f(7)=7
        function g_dead(int n) -> int { int i=0; while (i<n){i=i+1;} return 42; } // 42
        function h_acc()   -> int { int s=0; int i=0; while (i<10){s=s+i;i=i+1;} return s; } // 45
        function main() -> int {
            return f_const() + f_desc() + f_sym(0) + f_sym(7) + g_dead(3) + h_acc();
            // 10 + 0 + 0 + 7 + 42 + 45 = 104
        }
    )";
    auto r = rt.run(src, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 104);
}
