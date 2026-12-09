#include <platphorm/flag_registry.h>

#include <transphorm/compile_timing.h>   // enable job-record capture so printTimings() dumps a per-run summary
#include <transphorm/comptime_defines.h>
#include <transphorm/executable_path.h>
#include <transphorm/execution_stats.h>  // g_profiling_enabled
#include <transphorm/irgen.h>            // g_dump_ir / g_dump_trace
#include <transphorm/module_format.h>    // setCompilerHashExecutable
#include <transphorm/module_loader.h>    // CompileSession: one module store for the whole suite
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>                    // kOptLevel (seeds g_testOptLevel)
#include <transphorm/phorm_runtime.h>
#include <transphorm/symbols.h>          // sym::NO_MODULE for the per-test-case Other scope
#include <transphorm/target_isa.h>       // the once-per-process target

#include <memory>                           // std::unique_ptr (per-test-case timing scope)

// Include tools.h BEFORE catch.hpp to avoid Windows macro conflicts
// (tools.h includes phorm_runtime.h and declares extern g_testOptLevel)
#include <conphorm/tools.h>

#define CATCH_CONFIG_RUNNER
#include <conphorm/catch.hpp>

#include <cstring>
#include <cstdlib>   // std::getenv (crash-diagnostics self-check)

// Definition of g_testOptLevel (declared extern in tools.h)
OptLevel g_testOptLevel = OptLevel::O0;

// Self-check for the crash diagnostics (crash_diag / fiber_seh). HIDDEN ([.]) so
// it never runs in the normal suite; arm it with CRASHDIAG_SELFCHECK to
// deliberately fault and confirm the [CRASH] dump + backtrace + interp state fire
// UNDER conphorm. This is the standing proof that Catch2's own SEH handler
// (disabled project-wide via CATCH_CONFIG_NO_WINDOWS_SEH) does not swallow the
// fault before ours reports it. NON-PHORM_ env name on purpose: the FlagRegistry
// consumes every PHORM_* var (raw getenv would return null) and rejects unknown
// ones as a hard error. Usage:
//   CRASHDIAG_SELFCHECK=1 conphorm.exe "crash diagnostics self-check*"
TEST_CASE("crash diagnostics self-check (deliberate fault)", "[.crashdiag]") {
    if (std::getenv("CRASHDIAG_SELFCHECK")) {
        volatile int* p = nullptr;
        *p = 0xC0FFEE;   // access violation -> expect the [CRASH] report on stderr
    }
    SUCCEED("armed by CRASHDIAG_SELFCHECK");
}

#include <platphorm/image_run.h>        // phorm_exit_status
#include <platphorm/runtime_helpers.h>
#include <transphorm/crash_diagnostics.h>   // crash_diag::install() -- crash/hang diagnostics
#include <transphorm/cfg/verify.h>          // phorm_verify::setContext -- name the case on a finding

struct LeakListener : Catch::TestEventListenerBase {
    using TestEventListenerBase::TestEventListenerBase;

    int64_t beforeCount = 0;
    int64_t beforeBytes = 0;

    // Per-test-case job scope (JobKind::Other): books all NON-compile/execute per-test work --
    // the test body's source-building + assertions + Catch2 machinery -- as `Other`, so the
    // whole-suite aggregate's
    // `unaccounted` (wall in no job) drops to ~0. Nests the per-test Main/Execute jobs; its own
    // exclusive time is exactly the harness. Only alive when timing capture is on.
    std::unique_ptr<compile_timing::JobScope> caseScope;

    void testCaseStarting(Catch::TestCaseInfo const& info) override {
        if (compile_timing::enabled())
            caseScope = std::make_unique<compile_timing::JobScope>(
                compile_timing::JobKind::Other, sym::NO_MODULE, sym::NO_MODULE, 0u);
        TestEventListenerBase::testCaseStarting(info);
        // Name this case on any PHORM_VERIFY finding it produces. A finding names
        // the compiled FUNCTION, and hundreds of these snippets compile a function
        // called `main`, so without this the only way to attribute one is to
        // bisect the suite by tag.
        phorm_verify::setContext(info.name);
        // Signal forward progress to the hang watchdog (PHORM_WATCHDOG_MS): it
        // fires only if a SINGLE test wedges longer than the budget. No-op cost
        // when the watchdog isn't armed.
        crash_diag::watchdogPet();
        if (phorm_alloc_tracker_enabled()) {
            // NOTE: the compile-origin filter (phorm_live_runtime_alloc_*) is
            // present but intentionally NOT used here -- swapping these two calls
            // to the _runtime_ variants excludes allocations made inside compile-
            // pool jobs from the per-test verdict. Left on the raw totals so a real
            // compile-time (comptime) leak is still caught.
            beforeCount = phorm_live_alloc_count();
            beforeBytes = phorm_live_alloc_bytes();
        }
    }

    void testCaseEnded(Catch::TestCaseStats const& stats) override {
        if (phorm_alloc_tracker_enabled() && stats.totals.assertions.failed == 0) {
            int64_t dc = phorm_live_alloc_count() - beforeCount;
            int64_t db = phorm_live_alloc_bytes() - beforeBytes;
            if (dc > 0 || db > 0) {
                fprintf(stderr, "[LEAK] %s: +%lld allocs, +%lld bytes\n",
                        stats.testInfo.name.c_str(),
                        (long long)dc, (long long)db);
                phorm_dump_allocs();
            }
        }
        TestEventListenerBase::testCaseEnded(stats);
        caseScope.reset();   // close the per-case Other scope last, so it spans the whole case
    }
};
CATCH_REGISTER_LISTENER(LeakListener)

static void printHelp(const char* programName) {
    printf("PhormLang IRGen Test Suite\n\n");
    printf("Usage: %s [options] [Catch2 options]\n\n", programName);
    printf("Optimization levels:\n");
    printf("  -O0              No optimization (default)\n");
    printf("  -O1              Basic optimizations (CC Lowering + Copy Elim)\n");
    printf("  -O2              Full optimizations (+ Register Allocation)\n\n");
    printf("Debug options:\n");
    printf("  --help           Show this help message\n\n");
    printf("Environment variables:\n");
    printf("  DUMP_IR=1        Enable IR dumping\n");
    printf("  DUMP_TRACE=1     Enable execution tracing\n");
    printf("  CFG_DEBUG=1      Enable verbose CFG pipeline output\n\n");
    printf("Examples:\n");
    printf("  %s                          Run all tests\n", programName);
    printf("  %s \"[irgen2][exec]\"         Run only execution tests\n", programName);
    printf("  DUMP_IR=1 %s \"[irgen2][basic]\"  Dump IR for basic tests\n", programName);
    printf("  DUMP_TRACE=1 %s -O2         Full optimization with tracing\n\n", programName);
    printf("For Catch2 options, run: %s -?\n", programName);
}

int main(int argc, char* argv[]) {
    // Flag registry: consume --flag/--flags/--list-flags + env, hand the residual
    // argv to Catch (-O level + tags below). First thing in main.
    std::vector<char*> flagResidual = FlagRegistry::instance().init(argc, argv);
    argc = static_cast<int>(flagResidual.size());
    argv = flagResidual.data();

    // Unknown-PHORM_* validation: a stray/typo'd PHORM_* env var is a hard error
    // rather than a silent no-op.
    FlagRegistry::instance().validateEnv(/*asError=*/true);

    // The target, resolved once as phorm's main does: a test then cannot override `isa` /
    // `vector-width` in-process (they freeze here).
    targetIsa();

    // The harness runs the compiler in-process, so its pmods are the compiler's: keyed by the
    // phorm executable beside it (a build dependency of this one), not by this binary, so a
    // module phorm built is one the suite loads and the other way round.
#if defined(_WIN32)
    const char* compilerExe = "phorm.exe";
#else
    const char* compilerExe = "phorm";
#endif
    setCompilerHashExecutable((executablePath().parent_path() / compilerExe).string());

    // Build the comptime define registry (host platform default + any --define /
    // config) so #if define-gated modules compile correctly under the harness,
    // mirroring phorm/main.cpp.
    ComptimeDefineRegistry::instance().rebuildFromFlags();

    // Config flags -> runtime-mode globals (can't read a flag at static-init).
    g_dump_ir = kDumpIr.asBool();
    g_dump_trace = kDumpTrace.asBool();
    g_profiling_enabled = kProfile.asBool();

    // Tests that touch OpRegistry::* before constructing a
    // Runtime (e.g. test_implicit_operands) need the runtime-Op IDs to be
    // assigned. Runtime's constructor calls this too ; the function is
    // idempotent so a double init is harmless.
    initOpRegistry();

    // Install crash/hang diagnostics for the WHOLE suite (SEH crash dumper +
    // interp-state + JIT-named backtrace + watchdog), from this (main run)
    // thread so the watchdog targets it. On a fault it prints a symbolized
    // [CRASH] report to stderr before Catch2 reports SIGSEGV -- so an
    // intermittent segfault is diagnosable from captured stderr, no debugger.
    crash_diag::install();

    // Check for --help first
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0) {
            printHelp(argv[0]);
            return 0;
        }
    }

    printf("PhormLang IRGen Test Suite\n");
    printf("Phorm heap: %s\n", phorm_heap_name());

    // Report debug flags from environment
    if (g_dump_ir) {
        printf("IR dumping: enabled (DUMP_IR)\n");
    }
    if (g_dump_trace) {
        printf("Execution tracing: enabled (DUMP_TRACE)\n");
    }

    Catch::Session session;

    // Seed the level from `--flag opt-level=N` / PHORM_OPT_LEVEL; an explicit
    // -O0/-O1/-O2 below still wins, so the level is set the way every other knob is.
    // The level is fixed for the whole run: one opt level per process (kOptLevel).
    // Reported only if no CLI -O follows, so the log shows the level actually
    // used rather than the seed and then the override.
    const int seededOptLevel = kOptLevel.asInt();
    if (seededOptLevel >= 0)
        g_testOptLevel = static_cast<OptLevel>(seededOptLevel > 2 ? 2 : seededOptLevel);
    bool cliSetOptLevel = false;

    // Parse our custom flags before Catch processes args
    // Remove them from argv so Catch doesn't complain about unknown options
    std::vector<char*> filteredArgs;
    filteredArgs.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-O0") == 0) {
            g_testOptLevel = OptLevel::O0;
            cliSetOptLevel = true;
            printf("Optimization level: O0 (none)\n");
        } else if (strcmp(argv[i], "-O1") == 0) {
            g_testOptLevel = OptLevel::O1;
            cliSetOptLevel = true;
            printf("Optimization level: O1 (basic)\n");
        } else if (strcmp(argv[i], "-O2") == 0) {
            g_testOptLevel = OptLevel::O2;
            cliSetOptLevel = true;
            printf("Optimization level: O2 (full)\n");
        } else {
            filteredArgs.push_back(argv[i]);
        }
    }
    if (seededOptLevel >= 0 && !cliSetOptLevel)
        printf("Optimization level: O%d (from opt-level flag)\n",
               static_cast<int>(g_testOptLevel));

    int filteredArgc = static_cast<int>(filteredArgs.size());
    int returnCode = session.applyCommandLine(filteredArgc, filteredArgs.data());
    if (returnCode != 0) return returnCode;

    // Capture compile job-records across the whole test run so printTimings() below
    // dumps a WHOLE-SUITE aggregate in the gate log. No reset anywhere: records
    // only accumulate after this enable, so every test's Main-job compile folds into one
    // aggregate. The enable is sticky in Runtime::run so the Runtime().run() test paths
    // don't turn it back off.
    compile_timing::setEnabled(true);
    int result = 0;
    {
        // One module store for the whole suite: tests compile the same imports over and
        // over, and keeping them built between tests is what the store is for. Closed
        // before the temp-dir cleanup, since a module the store still holds would keep
        // its pmod open.
        CompileSession compileSession;
        result = session.run();
        Runtime::printTimings();
    }
    // Every fixture scratch file of this run lives under one per-process directory,
    // so the whole run cleans up in one call. Last, after the module store is closed:
    // a module it still holds open would keep that pmod locked.
    removeTestTempDir();
    // A test whose panic left actors or threads running kept their memory: leave without
    // the static destructors they may still be using.
    return phorm_exit_status(result);
}
