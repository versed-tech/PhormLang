// Tail Call Optimization Tests
// Structural tests verify the transform correctly marks tail calls.
// Execution tests verify the program still computes correct results.

#include <inphorm/ir_ops.h>

#include <transphorm/interpreter.h>     // Interpreter, g_materializeImportedFn
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>   // kTre (TRE consumes self tail calls before TCO sees them), kSsaRegalloc
#include <transphorm/phorm_runtime.h>
#include <transphorm/program_image.h>

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/tail_call.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// Helper: find function by base name in IR
static Function* findFunc(IR* ir, const char* baseName) {
    for (auto& f : ir->functions) {
        if (f && std::string(f->name.c_str()).starts_with(baseName)) {
            return f.get();
        }
    }
    return nullptr;
}

// Helper: was the tail call recognized? Either a marked tail CALL (pre-lowering,
// e.g. at -O0 where kTco is off so runPipeline leaves the CALL) OR a lowered
// TAIL_JMP (at -O1/-O2 where kTco is on by default, so runPipeline's late pass
// already rewrote CALL;RETURN -> epilogue;TAIL_JMP). Accepting both keeps the
// marking tests opt-level-agnostic since lowering runs in the default pipeline.
static bool hasTailCall(Function* func) {
    for (auto& block : func->blocks) {
        for (auto& instr : block->instructions) {
            if ((instr.op == OpRegistry::CALL && instr.isTailCall()) ||
                instr.op == OpRegistry::TAIL_JMP) {
                return true;
            }
        }
    }
    return false;
}

// Helper: does any block in `func` contain an instruction with op `op`?
static bool hasOp(Function* func, Op op) {
    for (auto& block : func->blocks) {
        for (auto& instr : block->instructions) {
            if (instr.op == op) return true;
        }
    }
    return false;
}

// Helper: run pipeline then TCO on a named function
static bool runTCO(Runtime& rt, IR* ir, const char* funcName) {
    rt.runPipeline(*ir, g_testOptLevel);
    Function* func = findFunc(ir, funcName);
    if (!func) return false;
    auto cfg = CFG::build(*func);
    if (!cfg) return false;
    AnalysisManager am(rt.callables);
    am.getResult<ReachabilityAnalysis>(*cfg);
    TailCallOptimization tco;
    tco.run(*cfg, am);
    return hasTailCall(func);
}

// ============================================================================
// Structural Tests
// ============================================================================

// SELF tail recursion is claimed by TRE first when `tre` is on: the call becomes
// a loop back edge, so there is no call left for TCO to mark. That is the
// intended division of labour (a loop keeps the frame; a sibcall rebuilds it),
// not a regression -- so assert TCO here only when TRE is not competing for the
// same call. Mutual and ordinary tail calls, which TRE never takes, keep
// exercising TCO unconditionally below.
TEST_CASE("TCO: Simple tail recursion", "[cfg][tco]") {
    if (kTre.asBool()) { SUCCEED("self tail call claimed by TRE (tre=1)"); return; }
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        function factorial(int n, int acc) -> int {
            if (n <= 1) {
                return acc;
            }
            return factorial(n - 1, n * acc);
        }

        function main() -> int {
            return factorial(5, 1);
        }
    )");
    REQUIRE(ir);
    REQUIRE(runTCO(rt, ir, "factorial"));
}

TEST_CASE("TCO: Non-tail call not marked", "[cfg][tco]") {
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        function helper() -> int {
            return 42;
        }

        function test() -> int {
            int x = helper();
            return x + 1;
        }

        function main() -> int {
            return test();
        }
    )");
    REQUIRE(ir);
    REQUIRE_FALSE(runTCO(rt, ir, "test"));
}

TEST_CASE("TCO: Void tail call not applied", "[cfg][tco]") {
    // Void calls are excluded from TCO — there's no return value to pass
    // through, and frame reuse can corrupt stack-addressed parameters the
    // callee still references (e.g., move constructors calling memset).
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        function helper() -> void {
        }

        function test() -> void {
            helper();
        }

        function main() -> int {
            test();
            return 0;
        }
    )");
    REQUIRE(ir);
    REQUIRE_FALSE(runTCO(rt, ir, "test"));
}

TEST_CASE("TCO: Small struct by value allows TCO", "[cfg][tco]") {
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        struct Point { int x; int y; };

        // readPoint has to survive inlining for main's call to it to be the tail call
        // under test, and it is declined on price rather than on shape: over five
        // statements keeps it off the always-inline path, a body that grows by more
        // than the call sequence it replaces loses the depth-0 price, and the second
        // call site denies it the called-once shrink.
        function readPoint(Point p) -> int {
            int acc = p.x;
            acc += p.y;
            acc += p.x * p.y;
            acc += p.x - p.y;
            acc += p.x + p.y;
            acc += p.x * 3;
            acc += p.y * 7;
            return acc;
        }

        function readPointTwice(Point a, Point b) -> int {
            return readPoint(a) + readPoint(b);
        }

        function main() -> int {
            Point pt = Point{10, 20};
            return readPoint(pt);
        }
    )");
    REQUIRE(ir);
    REQUIRE(runTCO(rt, ir, "main"));
}

TEST_CASE("TCO: Small enum passed by value allows TCO", "[cfg][tco]") {
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        enum Option : u8 { Some(int), None };

        // Kept outlined the same way readPoint above is: too big for the always-inline
        // path, net growth at depth 0, and a second call site against the shrink.
        function getValue(Option opt) -> int {
            if (opt.tag == Option::None) {
                return -1;
            }
            int acc = opt.Some;
            acc += acc * 2;
            acc += acc - 1;
            acc += 3;
            acc += 5;
            acc += 7;
            acc += 11;
            return acc;
        }

        function getValueTwice(Option a, Option b) -> int {
            return getValue(a) + getValue(b);
        }

        function main() -> int {
            Option a = Option::Some(55);
            return getValue(a);
        }
    )");
    REQUIRE(ir);
    // Small enum fits in a register (passed by value, not by address)
    REQUIRE(runTCO(rt, ir, "main"));
}

TEST_CASE("TCO: Large enum passed by address prevents TCO", "[cfg][tco]") {
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        struct BigPayload { int a; int b; int c; };
        enum Result { Ok(BigPayload), Err(int) };

        function process(Result r) -> int {
            if (r.tag == Result::Ok) {
                return r.Ok.a;
            }
            return r.Err;
        }

        function main() -> int {
            Result r = Result::Ok(BigPayload{1, 2, 3});
            return process(r);
        }
    )");
    REQUIRE(ir);
    // Large enum (>8 bytes) is passed by address (LEA_R), blocking TCO
    REQUIRE_FALSE(runTCO(rt, ir, "main"));
}

TEST_CASE("TCO: Array arg prevents TCO", "[cfg][tco]") {
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        import array;
        function sumFirst(int[] arr) -> int {
            return arr[0];
        }

        function main() -> int {
            int[] data = [1, 2, 3];
            return sumFirst(data);
        }
    )");
    REQUIRE(ir);
    // A by-value array needs cleanup, so it is borrowed (passed by address): blocks TCO
    REQUIRE_FALSE(runTCO(rt, ir, "main"));
}

// ============================================================================
// Execution Tests
// ============================================================================

TEST_CASE("TCO Exec: Tail-recursive factorial produces correct result", "[cfg][tco][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function factorial(int n, int acc) -> int {
            if (n <= 1) {
                return acc;
            }
            return factorial(n - 1, n * acc);
        }

        function main() -> int {
            return factorial(10, 1);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 3628800);  // 10!
}

TEST_CASE("TCO Exec: Non-tail call preserves correct result", "[cfg][tco][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function helper(int x) -> int {
            return x * 2;
        }

        function test(int n) -> int {
            int x = helper(n);
            return x + 1;
        }

        function main() -> int {
            return test(10);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 21);  // 10*2 + 1
}

TEST_CASE("TCO Exec: Mutual tail calls", "[cfg][tco][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function isEven(int n) -> int {
            if (n == 0) { return 1; }
            return isOdd(n - 1);
        }

        function isOdd(int n) -> int {
            if (n == 0) { return 0; }
            return isEven(n - 1);
        }

        function main() -> int {
            return isEven(10) + isOdd(7);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 2);  // isEven(10)=1, isOdd(7)=1
}

TEST_CASE("TCO Exec: Tail call with multiple branches", "[cfg][tco][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function gcd(int a, int b) -> int {
            if (b == 0) { return a; }
            return gcd(b, a % b);
        }

        function main() -> int {
            return gcd(48, 18) + gcd(100, 75);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 6 + 25);  // gcd(48,18)=6, gcd(100,75)=25
}

// ============================================================================
// Frame-reuse lowering + execution (the TAIL_JMP path).
//
// The above tests cover the MARKING (FLAG_TAIL_CALL) and that results stay
// correct. These cover the actual frame-reuse: the late lowering rewrites the
// tail call to TAIL_JMP, and deep / mutual tail recursion runs in O(1) stack
// instead of overflowing. kTco is opt-aware (off @O0), so these run at the
// gate's -O1/-O2 legs (frameless, interp + JIT) and skip at -O0.
// ============================================================================

TEST_CASE("TCO Lowering: tail call rewritten to TAIL_JMP", "[cfg][tco]") {
    // Rely on the opt-aware default (kTco on @O1/O2).
    if (g_testOptLevel == OptLevel::O0) { SUCCEED("TCO off at -O0 (opt-aware default)"); return; }
    if (kTre.asBool()) { SUCCEED("self tail call claimed by TRE (tre=1)"); return; }
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        function count_down(int n, int acc) -> int {
            if (n == 0) { return acc; }
            return count_down(n - 1, acc + 1);
        }
        function main() -> int { return count_down(5, 0); }
    )");
    REQUIRE(ir);
    rt.runPipeline(*ir, g_testOptLevel);
    Function* func = findFunc(ir, "count_down");
    REQUIRE(func);
    // The late pass replaced the tail `CALL ; RETURN` with `epilogue ; TAIL_JMP`,
    // so the function has a TAIL_JMP terminator and no remaining CALL (the sole
    // call site was the tail call).
    REQUIRE(hasOp(func, OpRegistry::TAIL_JMP));
    REQUIRE_FALSE(hasOp(func, OpRegistry::CALL));
}

// A self tail recursion 1e6 deep, accumulating its depth: must return 1000000.
static void requireCountsDownAMillion() {
    Runtime rt;
    auto result = rt.run(R"(
        function count_down(int n, int acc) -> int {
            if (n == 0) { return acc; }
            return count_down(n - 1, acc + 1);
        }
        function main() -> int { return count_down(1000000, 0); }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 1000000);
}

// The exec tests rely on the OPT-AWARE DEFAULT (kTco on at -O1/-O2). At -O0 TCO
// is off by design, so the deep cases (which require frame reuse to not
// overflow) skip there.
TEST_CASE("TCO Exec: deep self tail recursion runs in O(1) stack", "[cfg][tco][exec]") {
    if (g_testOptLevel == OptLevel::O0) { SUCCEED("TCO off at -O0 (opt-aware default)"); return; }
    // 1e6 deep: overflows the modeled call stack WITHOUT frame reuse, returns the
    // accumulated count WITH it. (Self-recursion -> direct E9 jmp under JIT.)
    requireCountsDownAMillion();
}

TEST_CASE("TCO Exec: overflow-arg tail call stays correct (not frame-reused)", "[cfg][tco][exec]") {
    if (g_testOptLevel == OptLevel::O0) { SUCCEED("TCO off at -O0 (opt-aware default)"); return; }
    Runtime rt;
    // The 5th arg is stack-passed (Win64) -> it lives in MAIN's frame. TCO must
    // NOT reuse the frame here (the teardown would zero the 5th arg); the call
    // stays a normal call. Without the overflow guard it returns 25 instead of 35.
    auto result = rt.run(R"(
        function add5(int a, int b, int c, int d, int e) -> int { return a + b + c + d + e; }
        function main() -> int { return add5(1, 2, 3, 4, 5); }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 15);
}

TEST_CASE("TCO Exec: dead trailing call doesn't hijack a saved-value return", "[cfg][tco][exec]") {
    if (g_testOptLevel == OptLevel::O0) { SUCCEED("TCO off at -O0 (opt-aware default)"); return; }
    Runtime rt;
    // r1 is returned but two unused calls follow it. The optimizer keeps the dead
    // calls (an #inline #return guard makes them non-trivially removable), and
    // `return r1` lowers to `MOVX RAX, RBX`. The detector must NOT mistake the
    // dead TRAILING call for the tail call (that would return its result / segfault).
    auto result = rt.run(R"(
        #inline function require_positive(int x) -> void { if (x <= 0) { #return -1; } }
        function compute(int a, int b) -> int { require_positive(a); require_positive(b); return a + b; }
        function main() -> int {
            int r1 = compute(10, 20);
            int r2 = compute(-1, 20);
            int r3 = compute(10, -5);
            return r1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 30);
}

TEST_CASE("TCO Exec: deep mutual tail recursion (cross-function transfer)", "[cfg][tco][exec]") {
    if (g_testOptLevel == OptLevel::O0) { SUCCEED("TCO off at -O0 (opt-aware default)"); return; }
    Runtime rt;
    // Mutual recursion exercises the transfer to a DIFFERENT function's entry
    // (each call is a tail call). 1e6 deep -> O(1) stack only with frame reuse.
    auto result = rt.run(R"(
        function is_odd(int n) -> int { if (n == 0) { return 0; } return is_even(n - 1); }
        function is_even(int n) -> int { if (n == 0) { return 1; } return is_odd(n - 1); }
        function main() -> int { return is_even(1000000); }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 1);
}

// A TAIL_JMP to a callee whose body is not linked yet must pull it through the
// lazy materialization hook, exactly as a CALL does. Module compiles materialize
// imported bodies on demand, and a cold parallel build can reach a comptime eval
// while the body it needs is still unpublished; the CALL path retries through
// the hook, and a TAIL_JMP that did not would throw "function body not linked".
// The comptime Syntax
// wrapper is `{ return handler(body, suffix); }`, so at -O1/-O2 every backtick
// literal reaches its handler through a TAIL_JMP.
//
// Reproduced deterministically by unlinking a TAIL_JMP's target after the
// pipeline and serving it only from the hook.
TEST_CASE("TCO Exec: TAIL_JMP materializes an unlinked callee through the lazy hook", "[cfg][tco][exec]") {
    if (g_testOptLevel == OptLevel::O0) { SUCCEED("TCO off at -O0 (opt-aware default)"); return; }
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        function is_odd(int n) -> int { if (n == 0) { return 0; } return is_even(n - 1); }
        function is_even(int n) -> int { if (n == 0) { return 1; } return is_odd(n - 1); }
        function main() -> int { return is_even(10); }
    )");
    REQUIRE(ir);
    rt.runPipeline(*ir, g_testOptLevel);
    const Instruction* tailJmp =
        findInstr(*ir, [](const Instruction& in) { return in.op == OpRegistry::TAIL_JMP; });
    REQUIRE(tailJmp);
    CallableInfo* target = const_cast<CallableInfo*>(tailJmp->callTarget);
    REQUIRE(target);
    Function* body = target->function;
    REQUIRE(body);
    target->function = nullptr;

    int served = 0;
    auto saved = std::move(g_materializeImportedFn);
    g_materializeImportedFn = [&](CallableInfo* ci) -> Function* {
        if (ci != target) return nullptr;
        ++served;
        ci->function = body;
        return body;
    };
    ProgramImage image;
    Interpreter interp(*ir, image);
    std::string error;
    try { interp.run(false); } catch (const std::exception& e) { error = e.what(); }
    g_materializeImportedFn = std::move(saved);
    target->function = body;

    REQUIRE(error == "");
    REQUIRE(served == 1);
    REQUIRE(interp.getReturnValue() == 1);
}

// ============================================================================
// Frame-address escape: the address of a local must survive the sibcall
// ============================================================================
// A frame address formed in an EARLIER block and marshalled into an argument
// register in the call's block is invisible to a hasStackArgs whose def scan
// stops at the block boundary -- and a `T*` argument carrying it is not a
// by-value aggregate, so the type check does not fire either. The call would be
// lowered to a frame-tearing TAIL_JMP and the callee's own frame land on top of
// the local its caller passed a pointer to, so the deepest activation would
// read back its OWN `local` instead of its caller's.
//
// walk(5, &top) writes n into the caller's slot at every level and reads the
// caller's slot at the base, so the answer is the `local` of the n==1
// activation: 1. Frame reuse makes every activation share one slot, and the
// base case reads the 0 it had just written itself.

TEST_CASE("TCO Exec: frame address from an earlier block blocks the sibcall (struct)",
          "[cfg][tco][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        struct Box { int v; };
        function walk(int n, Box* out) -> int {
            Box local;
            local.v = n;
            if (n == 0) { return out.v; }
            out.v = n;
            return walk(n - 1, &local);
        }
        function main() -> int {
            Box top;
            top.v = -1;
            return walk(5, &top);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 1);
}

// The scalar spelling of the same shape. `int local` needs no cleanup, so it
// carries no STACK_ALLOC marker -- the blunt function-wide frame-address gate
// in tail_recursion has nothing to match on but the slot-form LEA, which is
// the only form an `&local` takes before FrameFinalize resolves the slot.
// `walk(n, out)` declares `frameLocal`, then recurses with `out = <nextOut>` (an address in
// its own frame) until n == 0, writing n through `out` on the way: main walks from 5 and
// gets 1 back -- only if no recursion reused the frame `out` points into.
static void requireWalkReturnsOne(const char* frameLocal, const char* nextOut) {
    const std::string src = std::string(R"(
        function walk(int n, int* out) -> int {)") + frameLocal + R"(
            if (n == 0) { return out[0]; }
            out[0] = n;
            return walk(n - 1, )" + nextOut + R"();
        }
        function main() -> int {
            int top = -1;
            return walk(5, &top);
        }
    )";
    Runtime rt;
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 1);
}

TEST_CASE("TCO Exec: frame address from an earlier block blocks the sibcall (scalar)",
          "[cfg][tco][exec]") {
    requireWalkReturnsOne(R"(
            int local = n;)", "&local");
}

// An address-taken scalar has nothing to clean up, so IRGen must not emit the
// STACK_ALLOC marker: drop elaboration reads the marker as an allocation and
// synthesizes a DROP on every return path. Each DROP lowers to nothing at emit
// time, but until then it keeps a load of the slot live -- two dead 8-byte
// loads of a 4-byte int in tre_escape, each immediately overwritten.
TEST_CASE("IRGen: address-taken scalar local gets no STACK_ALLOC marker",
          "[cfg][tco][irgen]") {
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        function sink(int* p) -> int { return p[0]; }
        function taker(int n) -> int {
            int local = n;
            return sink(&local);
        }
        function main() -> int { return taker(7); }
    )");
    REQUIRE(ir);
    Function* func = findFunc(ir, "taker");
    REQUIRE(func);
    REQUIRE_FALSE(hasOp(func, OpRegistry::STACK_ALLOC));
}

// A FLOAT local whose address is taken on one path only. Given an XMM home at its
// declaration without asking scanForByRefVars, it would be spilled to its slot only at the
// &-site, and the read after the branch take the slot on every path: with the branch not
// taken, an uninitialised slot (0xCC in the interpreter, garbage in the JIT). The integer
// path homes such a local to its slot from the declaration.
TEST_CASE("IRGen: a float local address-taken on one path keeps its value on the other",
          "[irgen][exec]") {
    const char* fns = R"(
        function bump(double* x) -> void { *x = *x + 1.0; }
        function bumpf(float* x) -> void { *x = *x + 1.0; }
        function d(bool go) -> double { double a = 7.0; if (go) { bump(&a); } return a; }
        function f(bool go) -> float { float a = 5.0; if (go) { bumpf(&a); } return a; }
        function zero(bool go) -> double { double z; if (go) { bump(&z); } return z; }
        function loop(double* v, i64 n) -> double {
            double best = v[0];
            for 1..n : i {
                if (v[i] > 1000.0) { bump(&best); }
            }
            return best;
        }
    )";
    struct Case { const char* expr; int expected; };
    const Case cases[] = {
        {"int(d(false))", 7}, {"int(d(true))", 8}, {"int(f(false))", 5}, {"int(f(true))", 6},
        {"int(zero(false))", 0}, {"int(zero(true))", 1},
        {"int(loop(&v[0], 3))", 9},
    };
    for (const Case& c : cases) {
        Runtime rt;
        const std::string src = std::string(fns) +
            "function main() -> int { double<3> v; v[0] = 9.0; v[1] = 2.0; v[2] = 3.0; return " +
            c.expr + "; }\n";
        auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
        INFO(c.expr);
        REQUIRE(result.has_value());
        REQUIRE(*result == c.expected);
    }
}

// The address-of-element spelling, which reaches the call as arithmetic on a
// frame base rather than a bare LEA. Its hazard is at -O1: the late lowering
// pass runs POST-REGALLOC, where chasing an argument register back to its
// origin is unsound -- both argument registers can trace to a single RAX whose
// nearest def before the call is an unrelated `sub eax, 1`, so no stack
// address is seen. No per-argument refinement fixes that; the
// function-wide gate does.
TEST_CASE("TCO Exec: frame address reaching a call as arithmetic blocks the sibcall",
          "[cfg][tco][exec]") {
    requireWalkReturnsOne(R"(
            int<4> buf;
            buf[1] = n;)", "&buf[1]");
}

// TRE, unlike TCO, has no opt-level gate -- so this runs at -O0 too, which is
// the point. Every function is framed at -O0 (`push rbp ; sub rsp,N ; lea
// rbp,[rsp+N]`), and an entry split recognizing only the RSP adjust would stop
// the scan at instruction 0 and leave the whole prologue INSIDE the loop. Each
// back edge would then push RBP again and re-derive it from an ever-lower RSP,
// walking the frame down the stack until a local reads back garbage. At this
// depth that is unmissable: a per-iteration push exhausts the stack.
TEST_CASE("TRE Exec: deep self tail recursion is a loop in framed mode too",
          "[cfg][tco][tre][exec]") {
    // TRE lives in the SSA pipeline (it creates phis), and the legacy
    // linear-scan allocator is an -O0-only fast path that does not run it. So
    // the recursion legitimately stands there and 1e6 frames overflow -- the
    // documented "worse code" of that path, the same way TCO is off at -O0.
    if (!kSsaRegalloc.asBool()) {
        SUCCEED("TRE is SSA-pipeline-only; legacy linear-scan does not run it");
        return;
    }
    requireCountsDownAMillion();
}
