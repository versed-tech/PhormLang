#include <platphorm/image_run.h>

#include <platphorm/flag_registry.h>     // kRunPhases
#include <platphorm/jit_unwind.h>        // registerImageEhFrames, deregisterImageEhFrames
#include <platphorm/runtime_flags.h>     // kFatalStopMs
#include <platphorm/runtime_helpers.h>   // phorm_set_fatal_shutdown_hook
#include <platphorm/stack_danger.h>      // phormRaiseStackDangerLevel: the image's level
#include <platphorm/tls_runtime.h>       // the image's per-thread block, the preemption slots

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>   // std::_Exit
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>

Flag kRunPhases{"run-phases", FlagTier::Debug, CacheImpact::RuntimeOnly, false,
    "print each phase of a run (compile, init, main, the actor and thread stops, exit hooks, teardown, exit) with the milliseconds since process start"};

// Process start, near enough: static initialization runs before main.
static const std::chrono::steady_clock::time_point g_processStart = std::chrono::steady_clock::now();

void phorm_run_phase(const char* what) {
    static const bool on = kRunPhases.asBool();
    if (!on) return;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_processStart).count();
    std::fprintf(stderr, "[run-phase] %9.1f ms  %s\n", ms, what);
    std::fflush(stderr);
}

static std::atomic<int (*)(bool, int)> g_actorShutdown{nullptr};
static std::atomic<int (*)(bool, int)> g_threadShutdown{nullptr};
static std::atomic<uint64_t> g_teardownKeptMemoryRuns{0};

static std::atomic<void (*)()> g_faultHandlerRemoval{nullptr};
static std::atomic<void (*)()> g_throwCleanup{nullptr};

void phorm_register_actor_shutdown(int (*shutdown)(bool fatal, int budgetMs)) { g_actorShutdown.store(shutdown); }
void phorm_register_thread_shutdown(int (*shutdown)(bool fatal, int budgetMs)) { g_threadShutdown.store(shutdown); }
void phorm_register_fault_handler_removal(void (*remove)()) { g_faultHandlerRemoval.store(remove); }
void phorm_register_throw_cleanup(void (*cleanup)()) { g_throwCleanup.store(cleanup); }

void phorm_remove_fault_handler() {
    if (void (*f)() = g_faultHandlerRemoval.load()) f();
}

void phorm_run_throw_cleanup() {
    if (void (*f)() = g_throwCleanup.load()) f();
}

// What main returned, for the #on_exit hooks; written by the stop, before the hooks run.
static std::atomic<int> g_mainResult{0};

extern "C" int phorm_main_result() { return g_mainResult.load(); }

int phorm_stop_runtimes(bool fatal, int mainResult, const std::function<void()>& exitHooks) {
    g_mainResult.store(mainResult);
    static const int budgetMs = static_cast<int>(kFatalStopMs.asInt());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(budgetMs);
    auto msLeft = [&deadline] {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        return left > 0 ? static_cast<int>(left) : 0;
    };
    // Unregistered is the never-started case: nothing to stop.
    int actorsBusy = 0, threadsRunning = 0;
    if (int (*f)(bool, int) = g_actorShutdown.load()) actorsBusy = f(fatal, msLeft());
    phorm_run_phase("actor runtime stopped");
    if (fatal) exitHooks();
    if (int (*f)(bool, int) = g_threadShutdown.load()) threadsRunning = f(fatal, msLeft());
    phorm_run_phase("threads stopped");
    if (!fatal) exitHooks();
    phorm_run_phase("exit hooks run");
    const int left = actorsBusy + threadsRunning;
    if (left > 0) {
        g_teardownKeptMemoryRuns.fetch_add(1);
        std::fprintf(stderr,
            "[PANIC] %d actor worker(s) and %d thread(s) still running %d ms after the panic: "
            "global destructors are skipped and the program's memory is kept (leaked) rather "
            "than freed under them\n", actorsBusy, threadsRunning, budgetMs);
        std::fflush(stderr);
    }
    return left;
}

uint64_t phorm_teardown_kept_memory_runs() { return g_teardownKeptMemoryRuns.load(); }

int phorm_exit_status(int rc) {
    phorm_run_phase("process exiting");
    if (g_teardownKeptMemoryRuns.load() == 0) return rc;
    std::fflush(nullptr);
    std::_Exit(rc);
}

void runShutdownStep(bool fatal, const char* what, const std::function<void()>& step) {
    if (!fatal) { step(); return; }
    try {
        step();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s threw during fatal shutdown: %s\n", what, e.what());
    } catch (...) {
        std::fprintf(stderr, "%s threw during fatal shutdown\n", what);
    }
}

// The image this thread is running, for the fatal-shutdown hook (a plain function pointer that
// carries no context). Saved and restored around a run, since a run can start another.
static thread_local ImageRun* t_imageRun = nullptr;

static void callEntry(void* p) { reinterpret_cast<void (*)()>(p)(); }

// The #on_exit hooks, once, whichever path (normal or fatal) gets there first.
static void runExitHooks(ImageRun& run, bool fatal) {
    if (run.exitRan) return;
    run.exitRan = true;
    for (uint64_t i = 0; i < run.entries->exitCount; ++i) {
        void* p = run.entries->exit[i];
        runShutdownStep(fatal, "[on_exit] hook", [p] { callEntry(p); });
    }
}

void phorm_image_stop(ImageRun& run, bool fatal, int mainResult) {
    if (run.stopRan) return;
    run.stopRan = true;
    // Something still running can reach the globals: then __phorm_fini must not run.
    if (phorm_stop_runtimes(fatal, mainResult, [&run, fatal] { runExitHooks(run, fatal); }) > 0) return;
    if (run.finiRan) return;
    run.finiRan = true;
    runShutdownStep(fatal, "[fini] global teardown", [&run] {
        for (uint64_t i = 0; i < run.entries->finiCount; ++i) callEntry(run.entries->fini[i]);
    });
    phorm_run_phase("global teardown run");
}

static void imageFatalShutdownHook() {
    if (t_imageRun) {
        phorm_image_stop(*t_imageRun, /*fatal=*/true, kPhormFatalMainResult);
        return;
    }
    phorm_stop_runtimes(/*fatal=*/true, kPhormFatalMainResult, [] {});
}

// One of the optional startup steps: run when the image set it, refused when the image has
// `count` things for it to bind and did not.
static void runBindStep(void (*step)(const PhormImageEntries*), uint64_t count,
                        const PhormImageEntries& e, const char* what) {
    if (step) {
        step(&e);
        return;
    }
    if (count != 0)
        throw std::runtime_error(std::string("image: ") + std::to_string(count) + " " + what +
                                 " but no step to bind them");
}

// An AOT image's dispatch table, made live: each extern bound to its library's symbol (or the
// trap), the table published, the frame destructors registered -- what a JIT run's
// JitFunctionTable::buildFromIR does for its own table.
static void publishImageDispatch(const PhormImageEntries& e) {
    if (e.dispatchCapacity < e.dispatchCount)
        throw std::runtime_error("image: the dispatch table's capacity is below its count");
    // Checked here, since the steps are C entry points and cannot throw.
    for (uint64_t i = 0; i < e.externCount; ++i)
        if (e.externs[i].funcId >= e.dispatchCount)
            throw std::runtime_error(std::string("image: extern '") + e.externs[i].symbol +
                                     "' has a funcId past the dispatch table");
    for (uint64_t i = 0; i < e.foreignSiteCount; ++i)
        if (e.foreignSites[i] >= e.dispatchCount)
            throw std::runtime_error("image: an F(addr) site has a funcId past the dispatch table");
    runBindStep(e.bindExterns, e.externCount, e, "externs");
#ifndef _WIN32
    for (uint64_t i = 0; i < e.ehFrameCount; ++i) registerImageEhFrames(e.ehFrames[i]);
#endif
    runBindStep(e.bindForeignSites, e.foreignSiteCount, e, "F(addr) sites");
    phorm_set_jit_dispatch_table(e.dispatch, static_cast<uint32_t>(e.dispatchCount));
    phorm_clear_frame_dtor_map();
    for (uint64_t i = 0; i < e.frameDtorCount; ++i)
        phorm_set_frame_dtor(static_cast<uint32_t>(e.frameDtors[i].body),
                             static_cast<uint32_t>(e.frameDtors[i].dtor));
}

// The per-thread block: the slot reserved (which sets the displacement an image's TLS_ADDR
// reads), the main thread's block allocated, each module's destructor registered, in place of
// any an earlier run in this process registered. For every image -- a JIT run's view too, which
// has no dispatch table of its own to publish.
static void armImageThreadlocals(const PhormImageEntries& e) {
    phorm_tls_clear_dtors();
    if (!e.tlsBlockSize) return;
    phorm_tls_init_process(static_cast<size_t>(e.tlsBlockSize));
    for (uint64_t i = 0; i < e.tlsDtorCount; ++i)
        phorm_tls_register_dtor(static_cast<unsigned>(e.tlsDtors[i].funcId),
                                static_cast<size_t>(e.tlsDtors[i].base));
}

// The image's own functions (PhormImageFunction), ascending by start: what the diagnostics' symbol
// lookup searches in an image, which has no JIT to ask.
static const PhormImageFunction* s_imageFunctions = nullptr;
static uint64_t s_imageFunctionCount = 0;

// The image function holding `addr` and the offset into it, or null for an address in none.
static const char* imageFunctionLookup(void* addr, long long* outOffset) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(addr);
    uint64_t lo = 0;
    uint64_t hi = s_imageFunctionCount;
    while (lo < hi) {   // the first function starting after `a`
        const uint64_t mid = lo + (hi - lo) / 2;
        if (reinterpret_cast<uintptr_t>(s_imageFunctions[mid].start) <= a) lo = mid + 1;
        else hi = mid;
    }
    if (lo == 0) return nullptr;
    const PhormImageFunction& f = s_imageFunctions[lo - 1];
    const uintptr_t start = reinterpret_cast<uintptr_t>(f.start);
    if (a >= start + f.size) return nullptr;
    if (outOffset) *outOffset = static_cast<long long>(a - start);
    return f.name;
}

// The diagnostics' symbol lookup over the image's own functions, unless one is registered (a JIT
// run registers its own).
static void registerImageFunctions(const PhormImageEntries& e) {
    if (!e.functionCount || phorm_get_jit_func_lookup()) return;
    s_imageFunctions = e.functions;
    s_imageFunctionCount = e.functionCount;
    phorm_set_jit_func_lookup(&imageFunctionLookup);
}

void phorm_image_start(const PhormImageEntries& e) {
    // Before any fiber stack: the margin the image's preserving thunk needs.
    if (e.isaLevel < 3 || e.isaLevel > 4)
        throw std::runtime_error("phorm_image_start: the image records x86-64 level " +
                                 std::to_string(e.isaLevel) + " (3 or 4 expected)");
    phormRaiseStackDangerLevel(static_cast<int>(e.isaLevel));
    if (e.dispatch) publishImageDispatch(e);
    registerImageFunctions(e);
    armImageThreadlocals(e);
    // Before any of the image's code: an inline preemption check reads the slots' displacements
    // from variables this sets, and a zero there would charge gs:[0] (the TEB's SEH chain).
    phorm_preempt_slots_reserve();
    for (uint64_t i = 0; i < e.initCount; ++i) callEntry(e.init[i]);
    for (uint64_t i = 0; i < e.thawCount; ++i) callEntry(e.thaw[i]);
    for (uint64_t i = 0; i < e.entryCount; ++i) callEntry(e.entry[i]);
}

int64_t phorm_run_image(const PhormImageEntries& e, int argc, const char* const* argv) {
    ImageRun run{&e};
    ImageRun* outer = t_imageRun;
    t_imageRun = &run;
    struct Restore { ImageRun* outer; ~Restore() { t_imageRun = outer; } } restore{outer};

    phorm_run_phase("image starting (compile done)");
    phorm_image_start(e);
    phorm_run_phase("image init run, main starting");

#ifndef _WIN32
    // Undoes publishImageDispatch's registration, after the stop on either path: an exception
    // escaping main has left the image's frames by the time this frame's destructors run. Not
    // while something still runs (the fini was skipped).
    struct EhFrameRelease {
        const ImageRun& run;
        ~EhFrameRelease() {
            const PhormImageEntries& e = *run.entries;
            if (!e.dispatch || !run.finiRan) return;
            for (uint64_t i = 0; i < e.ehFrameCount; ++i) deregisterImageEhFrames(e.ehFrames[i]);
        }
    } ehFrameRelease{run};
#endif

    // A panic runs the shutdown at its throw site through this hook: an exception thrown from
    // native frames carries no unwind path out to the guard below.
    phorm_set_fatal_shutdown_hook(&imageFatalShutdownHook);
    struct FatalShutdown {
        ImageRun& run;
        bool armed = true;
        ~FatalShutdown() {
            if (armed) phorm_image_stop(run, /*fatal=*/true, kPhormFatalMainResult);
        }
    } fatalShutdown{run};

    // main returns `int` in EAX; the ABI promises nothing above it, so sign-extend here.
    auto mainFn = reinterpret_cast<int64_t (*)(int64_t, int64_t)>(e.main);
    const bool withArgs = e.mainAcceptsArgs != 0;
    const int64_t result = static_cast<int64_t>(static_cast<int32_t>(mainFn(
        withArgs ? static_cast<int64_t>(argc) : 0,
        withArgs ? reinterpret_cast<int64_t>(argv) : 0)));
    phorm_run_phase("main returned");

    fatalShutdown.armed = false;
    phorm_image_stop(run, /*fatal=*/false, static_cast<int>(result));
    return result;
}
