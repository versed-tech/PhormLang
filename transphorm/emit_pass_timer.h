#pragma once

#include <transphorm/ISymbol.h>
#include <transphorm/phorm_flags.h>   // kEmitTimings

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

// Per-MODULE, per-STEP timing for the self-emit JIT compile path.
//
// Mirrors cfg_pass_timer's scoped-RAII shape, but with two differences forced
// by WHERE the emitter runs:
//
//   * The CFG passes run inside per-function backend jobs, each of which
//     installs its own accumulator (cfg_pass_timer::Scoped) around runPipeline. The self-emit
//     JIT runs LATER, at program-assembly time (JitCompiler::compileAll), over
//     EVERY function at once with no per-module scope. So instead of a caller-
//     installed map we key a PROCESS-GLOBAL accumulator by the function's
//     defining module (func.callable->module), set per-function via ModuleScope.
//   * compileAll may run on actor worker threads, so the global map is mutex-
//     guarded. The lock is only taken when PHORM_EMIT_TIMINGS is set; disabled
//     (the default) every Scope is a single bool check -- no clock read, no lock.
//
// Gated by PHORM_EMIT_TIMINGS. Printed by Runtime::printTimings as a per-module
// table mirroring the PHORM_TIMINGS_DETAIL CFG breakdown.

namespace emit_pass_timer {

inline bool enabled() {
    static const bool e = kEmitTimings.asBool();
    return e;
}

// module -> (step-name -> accumulated ns), plus per-module function count.
struct Accum {
    std::mutex mtx;
    std::map<ISymbol, std::map<std::string, uint64_t>> byModule;
    std::map<ISymbol, uint64_t> funcCount;
};
inline Accum& accum() {
    static Accum a;
    return a;
}

// The module of the function currently being self-emitted. thread_local so an
// off-thread actor compile stays attributed to its own function's module.
inline thread_local ISymbol g_curModule{};

inline uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::high_resolution_clock::now().time_since_epoch())
        .count();
}

// Sets the active module for one function's compile (RAII), and counts the func.
struct ModuleScope {
    ISymbol prev;
    bool active;
    explicit ModuleScope(ISymbol m) : prev{}, active(enabled()) {
        if (active) {
            prev = g_curModule;
            g_curModule = m;
            auto& a = accum();
            std::lock_guard<std::mutex> lk(a.mtx);
            a.funcCount[m] += 1;
        }
    }
    ~ModuleScope() {
        if (active) g_curModule = prev;
    }
    ModuleScope(const ModuleScope&) = delete;
    ModuleScope& operator=(const ModuleScope&) = delete;
};

// One timed emitter step, attributed to the active module under `name`.
// Nesting DIFFERENT names gives inclusive sub-breakdowns (same as CFG_PASS_TIME).
struct Scope {
    const char* name;
    uint64_t start_ns;
    bool active;
    explicit Scope(const char* n) : name(n), start_ns(0), active(enabled()) {
        if (active) start_ns = now_ns();
    }
    ~Scope() {
        if (active) {
            uint64_t dt = now_ns() - start_ns;
            auto& a = accum();
            std::lock_guard<std::mutex> lk(a.mtx);
            a.byModule[g_curModule][name] += dt;
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

// Manual timing for regions that span variable declarations or wrap a large
// loop, where a single RAII Scope would force re-indentation of the body.
// start() returns a timestamp (0 if disabled); stop() records elapsed under
// `name` against the active module.
inline uint64_t start() { return enabled() ? now_ns() : 0; }
inline void stop(const char* name, uint64_t t0) {
    if (!enabled()) return;
    uint64_t dt = now_ns() - t0;
    auto& a = accum();
    std::lock_guard<std::mutex> lk(a.mtx);
    a.byModule[g_curModule][name] += dt;
}

}  // namespace emit_pass_timer

#define EMIT_PASS_CAT_(a, b) a##b
#define EMIT_PASS_CAT(a, b) EMIT_PASS_CAT_(a, b)

// Time the enclosing scope under `name`, attributing to the active module
// (no-op unless PHORM_EMIT_TIMINGS is set).
#define EMIT_TIME(name) \
    emit_pass_timer::Scope EMIT_PASS_CAT(_ept_, __LINE__)(name)
