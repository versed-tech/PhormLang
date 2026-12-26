// ============================================================================
// Compile-time actor stack budget analysis
// ============================================================================
//
// Tests go through the REAL diagnostic path (stderr from a whole-program
// compile) rather than calling analyzeActorStacks directly, for two reasons:
// the program IR is private to Runtime, and the message an author reads is
// itself part of the contract -- a bound that is right but unreadable has not
// done its job.
//
// Descriptor-layer capture because the analysis writes with fprintf(stderr),
// which the Stream layer (std::cerr rdbuf) does not intercept.

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <filesystem>
#include <fstream>
#include <string>

// The 20 KB frame these tests set against a 16 KB budget: a zeroed buffer written at indices
// known only at run time, so the program needs all of it. Written and read at constant indices,
// the optimizer forwarded the reads and dropped the buffer once its zero fill stopped being a
// `memset` call. `v` names an `int` in scope, 1 wherever the program runs: the writes then land
// at 0 and 19999, so `buf[0] + buf[19999]` after it is 3.
static std::string bigFrame(const char* v) {
    const std::string s(v);
    return "u8<20000> buf;\n"
           "            buf[" + s + " - 1] = u8(" + s + ");\n"
           "            buf[19999 * " + s + "] = u8(" + s + " + 1);\n";
}

// Compile+run `src` in `rt` and return what the compiler wrote to stderr. An error finding stops
// the compile by throwing (the CLI prints it and exits 1); its report is already on stderr, which
// is what these tests read, so the throw is the expected end of such a compile.
static std::string stackDiagIn(Runtime& rt, const char* src) {
    OutputCapture cap(OutputCapture::Both, OutputCapture::Layer::Descriptor);
    try {
        (void)rt.run(src, g_testOptLevel);
    } catch (const std::runtime_error&) {
    }
    return cap.err();
}

static std::string stackDiagOf(const char* src) {
    Runtime rt;
    return stackDiagIn(rt, src);
}

// The same, with `moduleDir` on the module search path.
static std::string stackDiagOf(const char* src, const std::filesystem::path& moduleDir) {
    Runtime rt;
    rt.addModuleSearchPath(moduleDir.string());
    return stackDiagIn(rt, src);
}

// The stack diagnostics of a program whose actor `actorName` calls a helper with 20 KB of
// locals (against the 16 KB default budget), ending in `helperTail`.
static std::string bigCalleeDiag(const char* actorName, const char* helperTail) {
    const std::string src = std::string(R"(
        import std;
        int g_sink = 0;
        function deep_helper(int seed) -> int {
            )") + bigFrame("seed") + helperTail + R"(
        }
        actor )" + actorName + R"((int n) { g_sink = g_sink + deep_helper(n); }
        function main() -> int { return 0; }
    )";
    return stackDiagOf(src.c_str());
}

TEST_CASE("actor stack: a small actor is silent", "[actors][stack]") {
    const char* src = R"(
        import std;
        int g_sink = 0;
        actor tiny(int n) { g_sink = g_sink + n; }
        function main() -> int {
            actor<tiny>* h = spawn(tiny, 1);
            wait_for_actor(h, 5000);
            return 0;
        }
    )";
    const std::string diag = stackDiagOf(src);
    CHECK(diag.find("actor tiny") == std::string::npos);
}

TEST_CASE("actor stack: an oversized frame is reported with its path",
          "[actors][stack]") {
    // 20 KB of locals against the 16 KB default budget. Kept in a CALLEE so
    // the finding has to come from the call graph, not just the entry frame --
    // though auto-inline may fold it back in, which is equally correct.
    const std::string diag = bigCalleeDiag("over_budget", R"(
            return int(buf[0]) + int(buf[19999]);)");
    INFO(diag);
    CHECK(diag.find("actor over_budget") != std::string::npos);
    CHECK(diag.find("error") != std::string::npos);
    // The budget must be named, and the bound must exceed it.
    CHECK(diag.find("16 KB stack") != std::string::npos);
}

// An error finding fails the compile. It used to be printed and then ignored, so the program ran
// and the actor died of the StackOverflow the compiler had just proved.
TEST_CASE("actor stack: an error finding stops the program from running", "[actors][stack]") {
    Runtime rt;
    OutputCapture cap(OutputCapture::Both, OutputCapture::Layer::Descriptor);
    std::string thrown;
    try {
        const std::string src = std::string(R"(
        import std;
        int g_sink = 0;
        function deep_helper(int seed) -> int {
            )") + bigFrame("seed") + R"(
            return int(buf[0]) + int(buf[19999]);
        }
        actor over_budget(int n) { g_sink = g_sink + deep_helper(n); }
        function main() -> int {
            actor<over_budget>* h = spawn(over_budget, 1);
            wait_for_actor(h, 5000);
            return 7;
        }
        )";
        (void)rt.run(src.c_str(), g_testOptLevel);
    } catch (const std::runtime_error& e) {
        thrown = e.what();
    }
    const std::string err = cap.err();
    INFO(err);
    CHECK(err.find("error: actor over_budget") != std::string::npos);
    CHECK(thrown.find("stack is too small") != std::string::npos);
    CHECK(err.find("StackOverflow") == std::string::npos);
}

TEST_CASE("actor stack: recursion is reported as having no static bound",
          "[actors][stack]") {
    // Loop-free recursion: the runtime guard in phorm_actor_check_preempt
    // catches the overflow only when it happens (at each cycle member's entry),
    // so this diagnostic is the only warning an author gets AHEAD of it.
    //
    // MUTUAL recursion specifically. Tail-recursion elimination (`tre`,
    // default on) rewrites a SELF tail call into a loop, and an actor whose
    // recursion became a loop genuinely has a bounded stack -- so there the
    // warning is correctly absent, which the next case pins down. TRE does not
    // cross function boundaries, so a ping/pong chain still costs a frame per
    // level and still needs the diagnostic. A self-recursive body here would
    // only pass with TRE forced off: it would be asserting a warning in a
    // configuration nobody runs.
    const char* src = R"(
        import std;
        int g_sink = 0;
        function pong_(int n) -> int { if (n <= 0) { return 0; } return 1 + ping_(n - 1); }
        function ping_(int n) -> int { if (n <= 0) { return 0; } return 1 + pong_(n - 1); }
        actor mutually_recursive(int n) { g_sink = g_sink + ping_(n); }
        function main() -> int { return 0; }
    )";
    const std::string diag = stackDiagOf(src);
    INFO(diag);
    CHECK(diag.find("actor mutually_recursive") != std::string::npos);
    CHECK(diag.find("no static stack bound") != std::string::npos);
    CHECK(diag.find("recursion") != std::string::npos);
}

TEST_CASE("actor stack: a recursion TRE turned into a loop is not warned about",
          "[actors][stack]") {
    // The other half of that contract, and the reason the case above is
    // MUTUAL recursion. `tre` rewrites this self tail call into a loop, so the
    // actor stops consuming a frame per level and there is nothing left to
    // warn about -- silence is the RIGHT answer here, not a missed diagnostic.
    //
    // TRE lives in the SSA pipeline (it creates phis), and the legacy
    // linear-scan allocator is an -O0-only fast path that does not run it, so
    // the recursion legitimately stands there and the warning legitimately
    // fires. A FlagOverride cannot bridge that: the flag does not put the pass
    // back into a pipeline that never runs it.
    if (!testUsesSsaRegalloc()) {
        SUCCEED("TRE is SSA-pipeline-only; legacy linear-scan does not run it");
        return;
    }
    const char* src = R"(
        import std;
        int g_sink = 0;
        function recurse_self(int n) -> int {
            if (n <= 0) { return 0; }
            return 1 + recurse_self(n - 1);
        }
        actor self_recursive(int n) { g_sink = g_sink + recurse_self(n); }
        function main() -> int { return 0; }
    )";
    const std::string diag = stackDiagOf(src);
    INFO(diag);
    CHECK(diag.find("actor self_recursive") == std::string::npos);
}

TEST_CASE("actor stack: spawn<N> raises the budget", "[actors][stack]") {
    // The same ~20 KB body that errors at the 16 KB default must NOT error
    // when every spawn site asks for 32 KB. Guards the side table that carries
    // the per-site budget: without it this would be a false error refusing a
    // correct program.
    const std::string src = std::string(R"(
        import std;
        int g_sink = 0;
        actor big_actor(int n) {
            )") + bigFrame("n") + R"(
            g_sink = g_sink + int(buf[0]) + int(buf[19999]);
        }
        function main() -> int {
            actor<big_actor>* h = spawn<32>(big_actor, 1);
            wait_for_actor(h, 5000);
            return 0;
        }
    )";
    const std::string diag = stackDiagOf(src.c_str());
    INFO(diag);
    CHECK(diag.find("32 KB stack") != std::string::npos);
    CHECK(diag.find("error: actor big_actor") == std::string::npos);
}

// Write `source` as the module `name` in a fresh directory under the test temp dir, and return the
// directory: the first program importing it compiles it, every later one loads its pmod.
static std::filesystem::path stackTestModule(const char* name, const char* source) {
    const std::filesystem::path dir = testTempDir() / (std::string(name) + "_src");
    std::filesystem::create_directories(dir);
    std::ofstream(dir / (std::string(name) + ".phorm")) << source;
    return dir;
}

// How many times `needle` occurs in `hay`.
static size_t occurrences(const std::string& hay, const std::string& needle) {
    size_t n = 0;
    for (size_t at = hay.find(needle); at != std::string::npos; at = hay.find(needle, at + 1)) ++n;
    return n;
}

TEST_CASE("actor stack: a module's spawn<N> is its actor's budget, reported at its compile", "[actors][stack]") {
    // The module spawns its own actor with spawn<32>, its ~20 KB frame over the 16 KB default and
    // inside the 32 KB. The budget used to be recorded under the actor's bare name and read under
    // its qualified one: a module actor was measured against the 16 KB default. The finding is
    // the module's alone, so it is reported when the module is compiled (the first run) and not
    // in a program that loads its pmod (the second).
    const std::filesystem::path dir = stackTestModule("actor_stack_mod", (std::string(R"PH(
        int g_mod_sink = 0;
        actor mod_big_actor(int n) {
            )PH") + bigFrame("n") + R"PH(
            g_mod_sink = g_mod_sink + buf[0] + buf[19999];
        }
        export function run_mod_big_actor() -> int {
            actor<mod_big_actor>* h = spawn<32>(mod_big_actor, 1);
            wait_for_actor(h, 5000);
            return g_mod_sink;
        }
    )PH").c_str());
    const char* src = R"(
        import actor_stack_mod;
        function main() -> int { return run_mod_big_actor() == 3 ? 0 : 1; }
    )";
    const std::string compiled = stackDiagOf(src, dir);
    INFO("compiled: " << compiled);
    CHECK(occurrences(compiled, "actor_stack_mod.mod_big_actor (32 KB stack)") == 1);
    CHECK(compiled.find("16 KB stack") == std::string::npos);
    CHECK(compiled.find("error: actor") == std::string::npos);
    const std::string cached = stackDiagOf(src, dir);
    INFO("cached: " << cached);
    CHECK(cached.find("mod_big_actor") == std::string::npos);
}

TEST_CASE("actor stack: a spawn naming no size holds the budget to the default", "[actors][stack]") {
    // The module spawns its ~20 KB actor with spawn<64> and plainly. The plain one runs on the
    // default 16 KB, so that is the budget: the plain site used to be skipped, and the actor was
    // measured against the 64 KB it gets only at the other.
    const std::filesystem::path dir = stackTestModule("actor_stack_mixed_mod", (std::string(R"PH(
        int g_mixed_sink = 0;
        actor mixed_actor(int n) {
            )PH") + bigFrame("n") + R"PH(
            g_mixed_sink = g_mixed_sink + buf[0] + buf[19999];
        }
        export function run_mixed_actor(int which) -> int {
            if (which > 0) { actor<mixed_actor>* big = spawn<64>(mixed_actor, 1); wait_for_actor(big, 5000); }
            else { actor<mixed_actor>* small = spawn(mixed_actor, 1); wait_for_actor(small, 5000); }
            return g_mixed_sink;
        }
    )PH").c_str());
    const char* src = R"(
        import actor_stack_mixed_mod;
        function main() -> int { return run_mixed_actor(1) == 3 ? 0 : 1; }
    )";
    const std::string diag = stackDiagOf(src, dir);
    INFO(diag);
    CHECK(occurrences(diag, "error: actor actor_stack_mixed_mod.mixed_actor (16 KB stack)") == 1);
}

TEST_CASE("actor stack: a module's recursion is reported at its compile, not in its importers",
          "[actors][stack]") {
    // The cycle is the module's own code, which only the module's author can change: warned once,
    // when the module is compiled, and not in every program importing it.
    const std::filesystem::path dir = stackTestModule("actor_stack_rec_mod", R"PH(
        int g_rec_sink = 0;
        function rpong(int n) -> int { if (n <= 0) { return 0; } return 1 + rping(n - 1); }
        function rping(int n) -> int { if (n <= 0) { return 0; } return 1 + rpong(n - 1); }
        actor rec_actor(int n) { g_rec_sink = g_rec_sink + rping(n); }
        export function run_rec_actor() -> int {
            actor<rec_actor>* h = spawn(rec_actor, 3);
            wait_for_actor(h, 5000);
            return g_rec_sink;
        }
    )PH");
    const char* src = R"(
        import actor_stack_rec_mod;
        function main() -> int { return run_rec_actor() == 3 ? 0 : 1; }
    )";
    const std::string compiled = stackDiagOf(src, dir);
    INFO("compiled: " << compiled);
    CHECK(occurrences(compiled, "actor actor_stack_rec_mod.rec_actor") == 1);
    CHECK(compiled.find("no static stack bound") != std::string::npos);
    const std::string cached = stackDiagOf(src, dir);
    INFO("cached: " << cached);
    CHECK(cached.find("rec_actor") == std::string::npos);
}

// A module `callerName` beside `calleeDir`'s module, whose actor calls `call` (a function of that
// module), spawned with a 32 KB stack by its exported run_<callerName>. Returns the program's
// compile diagnostics, the caller compiled with its import already built.
static std::string summarizedCalleeDiag(const std::filesystem::path& calleeDir, const char* calleeModule,
                                        const char* callerName, const char* call) {
    const std::string caller = std::string("import ") + calleeModule + R"(;
        int g_sum_sink = 0;
        actor sum_caller(int n) { g_sum_sink = g_sum_sink + )" + call + R"(; }
        export function run_)" + callerName + R"(() -> int {
            actor<sum_caller>* h = spawn<32>(sum_caller, 1);
            wait_for_actor(h, 5000);
            return g_sum_sink;
        }
    )";
    std::ofstream(calleeDir / (std::string(callerName) + ".phorm")) << caller;
    const std::string src = std::string("import ") + callerName + ";\n" +
                            "function main() -> int { return run_" + callerName + "() >= 0 ? 0 : 1; }\n";
    return stackDiagOf(src.c_str(), calleeDir);
}

TEST_CASE("actor stack: a call into another module counts the stack that module recorded for it",
          "[actors][stack]") {
    // The module's actor calls an imported function with a 20 KB frame. Its compile does not
    // have that body, and counted nothing for it, so the 20 KB went unreported. The imported
    // module records each exported function's deepest stack in its image, and the actor's
    // compile counts the call at it: over half the 32 KB budget, so a warning naming the callee.
    const std::filesystem::path dir = stackTestModule("stack_sum_callee", (std::string(R"PH(
        export #noinline function sum_big_frame(int seed) -> int {
            )PH") + bigFrame("seed") + R"PH(
            return buf[0] + buf[19999];
        }
    )PH").c_str());
    const std::string diag = summarizedCalleeDiag(dir, "stack_sum_callee", "stack_sum_caller",
                                                  "sum_big_frame(n)");
    INFO(diag);
    CHECK(occurrences(diag, "actor stack_sum_caller.sum_caller (32 KB stack) reaches") == 1);
    CHECK(diag.find("sum_big_frame") != std::string::npos);
    CHECK(diag.find("its module's bound") != std::string::npos);
    CHECK(diag.find("whose frames are not counted") == std::string::npos);
}

TEST_CASE("actor stack: a call into another module's recursion has no static bound",
          "[actors][stack]") {
    // The callee module's recursion is recorded as having no bound, so an actor calling into it
    // has none either, named as the other module's.
    const std::filesystem::path dir = stackTestModule("stack_sum_rec_callee", R"PH(
        function sum_pong(int n) -> int { if (n <= 0) { return 0; } return 1 + sum_ping(n - 1); }
        function sum_ping(int n) -> int { if (n <= 0) { return 0; } return 1 + sum_pong(n - 1); }
        export #noinline function sum_rec(int n) -> int { return sum_ping(n); }
    )PH");
    const std::string diag = summarizedCalleeDiag(dir, "stack_sum_rec_callee", "stack_sum_rec_caller",
                                                  "sum_rec(n)");
    INFO(diag);
    CHECK(occurrences(diag, "actor stack_sum_rec_caller.sum_caller (32 KB stack) has no static stack bound") == 1);
    CHECK(diag.find("of another module, which recorded it as having none") != std::string::npos);
}

TEST_CASE("actor stack: a module's actor is reported in the program whose callback is on its path",
          "[actors][stack]") {
    // The module's actor calls through a function pointer the program sets. In the program, the
    // widened call reaches the program's 20 KB function, so the finding is the program's: reported
    // in its build, the module's pmod cached or not. The module alone has no candidate, and its
    // compile is silent.
    const std::filesystem::path dir = stackTestModule("actor_stack_cb_mod", R"PH(
        int g_cb_sink = 0;
        function_ptr(int) -> int g_step;
        actor cb_actor(int n) { g_cb_sink = g_cb_sink + g_step(n); }
        export function run_cb_actor(function_ptr(int) -> int step) -> int {
            g_step = step;
            actor<cb_actor>* h = spawn(cb_actor, 1);
            wait_for_actor(h, 5000);
            return g_cb_sink;
        }
    )PH");
    // Never run: the actor would overflow. main only has to reach it.
    const std::string src = std::string(R"(
        import actor_stack_cb_mod;
        int g_never = 0;
        function heavy_step(int n) -> int {
            )") + bigFrame("n") + R"(
            return int(buf[0]) + int(buf[19999]);
        }
        function main() -> int {
            if (g_never > 0) { return run_cb_actor(heavy_step); }
            return 0;
        }
    )";
    for (int pass = 0; pass < 2; ++pass) {
        const std::string diag = stackDiagOf(src.c_str(), dir);
        INFO("pass " << pass << ": " << diag);
        CHECK(occurrences(diag, "actor actor_stack_cb_mod.cb_actor") == 1);
        CHECK(diag.find("heavy_step") != std::string::npos);
    }
}

TEST_CASE("actor stack: a module's actor is reported in the program that spawns it",
          "[actors][stack]") {
    // The program's spawn sets the budget, so the finding is the program's, the module's pmod
    // cached or not. The module never spawns the actor, and its own compile reports it once.
    const std::filesystem::path dir = stackTestModule("actor_stack_sp_mod", (std::string(R"PH(
        int g_sp_sink = 0;
        export actor sp_big(int n) {
            )PH") + bigFrame("n") + R"PH(
            g_sp_sink = g_sp_sink + buf[0] + buf[19999];
        }
    )PH").c_str());
    const char* src = R"(
        import actor_stack_sp_mod;
        int g_never = 0;
        function main() -> int {
            if (g_never > 0) { actor<sp_big>* h = spawn<8>(sp_big, 1); }
            return 0;
        }
    )";
    const std::string compiled = stackDiagOf(src, dir);
    INFO("compiled: " << compiled);
    CHECK(occurrences(compiled, "actor actor_stack_sp_mod.sp_big (16 KB stack)") == 1);
    CHECK(occurrences(compiled, "actor actor_stack_sp_mod.sp_big (8 KB stack)") == 1);
    const std::string cached = stackDiagOf(src, dir);
    INFO("cached: " << cached);
    CHECK(cached.find("sp_big (16 KB stack)") == std::string::npos);
    CHECK(occurrences(cached, "actor actor_stack_sp_mod.sp_big (8 KB stack)") == 1);
}

TEST_CASE("actor stack: an indirect call is widened to its candidates",
          "[actors][stack]") {
    // The big body is reachable ONLY through a function pointer. Giving up here
    // would turn a computable 20 KB overflow into "no static bound" -- a shrug an author ships past. Widening by signature
    // finds heavy_impl and reports the real number.
    //
    // Warning rather than error on purpose: the max is over every
    // signature-matched candidate, so it may name a target this program never
    // reaches through that pointer.
    const std::string src = std::string(R"(
        import std;
        int g_sink = 0;
        function heavy_impl(int n) -> int {
            )") + bigFrame("n") + R"(
            return int(buf[0]) + int(buf[19999]);
        }
        function light_impl(int n) -> int { return n + 1; }
        actor via_indirect(int n) {
            function_ptr(int) -> int fp = heavy_impl;
            if (n > 1000) { fp = light_impl; }
            g_sink = g_sink + fp(n);
        }
        function main() -> int { return 0; }
    )";
    const std::string diag = stackDiagOf(src.c_str());
    INFO(diag);
    CHECK(diag.find("actor via_indirect") != std::string::npos);
    // A real bound, not a shrug.
    CHECK(diag.find("no static stack bound") == std::string::npos);
    CHECK(diag.find("heavy_impl") != std::string::npos);
    CHECK(diag.find("widened") != std::string::npos);
    // Must NOT report the actor as recursive: the actor's own signature also
    // matches `(int)`, and without the not-an-actor filter the widening would
    // build a self-edge and call it recursion.
    CHECK(diag.find("recursion") == std::string::npos);
}

TEST_CASE("actor stack: an FFI call on the path is disclosed", "[actors][stack]") {
    // An extern's frame lands on the actor's fiber stack but has no body to
    // measure, so the bound UNDER-counts. The finding has to say so rather
    // than present itself as complete.
    const std::string src = std::string(R"(
        import std;
        #if (PLATFORM == "Windows")
        #from "kernel32" { extern function Sleep(u32 ms) -> void; }
        #else
        #from "libc.so.6" { extern function usleep(u32 us) -> int; }
        #endif
        int g_sink = 0;
        function big_then_ffi(int n) -> int {
            )") + bigFrame("n") + R"(
        #if (PLATFORM == "Windows")
            Sleep(u32(0));
        #else
            usleep(u32(0));
        #endif
            return int(buf[0]);
        }
        actor uses_ffi(int n) { g_sink = g_sink + big_then_ffi(n); }
        function main() -> int { return 0; }
    )";
    const std::string diag = stackDiagOf(src.c_str());
    INFO(diag);
    CHECK(diag.find("actor uses_ffi") != std::string::npos);
    CHECK(diag.find("extern (FFI) call") != std::string::npos);
}

TEST_CASE("actor stack: the FFI note stays off when there is no FFI",
          "[actors][stack]") {
    // Guards the narrowing: flagging every bodyless callee would put this note on
    // essentially every actor, since __check_preempt alone would trigger it.
    // Only user FFI is a genuine blind spot; intrinsics are ours and bounded.
    const std::string diag = bigCalleeDiag("no_ffi", R"(
            return int(buf[0]);)");
    INFO(diag);
    CHECK(diag.find("actor no_ffi") != std::string::npos);
    CHECK(diag.find("extern (FFI) call") == std::string::npos);
}

// HIDDEN (leading `.`): this asserts the GATE is off, and the gate is read once
// per process into a static, so it cannot be observed in a run where any other
// test has already read it as on -- every sibling test above needs it ON. The
// gate script runs this one explicitly with PHORM_ACTOR_STACK_CHECK=0; a
// FlagOverride here would be inert.
TEST_CASE("actor stack: the check can be turned off (needs PHORM_ACTOR_STACK_CHECK=0)", "[.actor-stack-off]") {
    requireLegFlag("actor-stack-check", 0, "actor-stack-off");
    const std::string diag = bigCalleeDiag("over_budget", R"(
            return int(buf[0]);)");
    CHECK(diag.find("actor over_budget") == std::string::npos);
}
