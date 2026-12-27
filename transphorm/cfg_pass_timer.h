#pragma once

#ifdef PHORM_HEAP_STATS
#include <transphorm/compile_timing.h>   // the thread's heap counters

#include <intrin.h>                      // __rdtsc
#endif

#include <chrono>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

// Per-function CFG-pass timing: attributes per-pass compile time to a SPECIFIC
// function's backend job (and through it to its module).
//
// This deliberately does NOT use the process-global PROFILE registry
// (profile_scope.h): that keeps exactly one cumulative total per label across
// the whole process, so it can tell you "SpillColor cost 4.2s" but not "...in
// ast". The shape needed here is one breakdown PER FUNCTION JOB.
//
// Mechanism (mirrors PROFILE's scoped-RAII timer, but redirectable): each
// CFG_PASS_TIME(name) scope adds its inclusive elapsed time to a CALLER-
// INSTALLED accumulator map. Under PHORM_COMPILE_TIMINGS each per-function
// backend job (Runtime::pipelineOneFunctionTimed, and pipelineInitFunction for
// a module's init) installs a local map around its runPipeline (via Scoped),
// then publishes it into the whole-compile per-pass total and onto that
// function's own Backend job record. With no accumulator installed the scopes
// are no-ops -- one null-pointer check, no clock read. The pointer is
// thread_local because those jobs run in parallel on the compile pool: each
// worker accumulates only into the map of the job it is running.

namespace cfg_pass_timer {

// Active accumulator: pass-name -> accumulated nanoseconds. null = disabled.
inline thread_local std::map<std::string, uint64_t>* g_accum = nullptr;

// Active-scope name stack (maintained only while timing is active, so zero
// production overhead when disabled). Lets a diagnostic attribute work to the
// CFG pass currently executing -- e.g. which consumer triggered a liveness build.
// A function's thread_local rather than an `inline thread_local` variable: one needing
// construction gets a TLS init function in every file that uses it, which MinGW's gcc does
// not merge ("multiple definition of TLS init function"), and a function-local one has none.
inline std::vector<const char*>& scopeStack() {
    thread_local std::vector<const char*> stack;
    return stack;
}
inline const char* currentScope() {
    return scopeStack().empty() ? "" : scopeStack().back();
}

inline std::map<std::string, uint64_t>* install(
        std::map<std::string, uint64_t>* target) {
    auto* prev = g_accum;
    g_accum = target;
    return prev;
}

// RAII installer: routes CFG_PASS_TIME scopes into `target` for the lifetime
// of a region (one function's pipeline), restoring whatever was active before.
struct Scoped {
    std::map<std::string, uint64_t>* prev;
    explicit Scoped(std::map<std::string, uint64_t>* target) {
        prev = install(target);
    }
    ~Scoped() { install(prev); }
    Scoped(const Scoped&) = delete;
    Scoped& operator=(const Scoped&) = delete;
};

inline uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::high_resolution_clock::now().time_since_epoch())
        .count();
}

// One timed pass. Records inclusive wall time under `name`. Nesting DIFFERENT
// names (e.g. an outer SsaRegalloc wrapping an inner SpillColor) is intended —
// each key totals independently, giving inclusive sub-breakdowns. Same-name
// self-nesting would double-count, but no CFG pass re-enters itself under one
// label, so no depth guard is needed.
struct Scope {
    const char* name;
    uint64_t start_ns;
    bool active;
#ifdef PHORM_HEAP_STATS
    // A -DPHORM_HEAP_STATS build adds, per name and as counts: the allocations made inside,
    // the thousands of TSC cycles they and the frees took, and those the whole scope took.
    compile_timing::HeapCounters heap0{0, 0, 0, 0};
    uint64_t tsc0 = 0;
    void recordHeap() {
        const compile_timing::HeapCounters now = compile_timing::threadHeapCounters();
        const compile_timing::HeapCounters d = compile_timing::heapDelta(heap0, now);
        const std::string n(name);
        (*g_accum)[n + " #allocs(1ms=1)"] += d.allocs * 1000000;
        (*g_accum)[n + " #heap-kcyc(1ms=1)"] += d.cycles * 1000;
        (*g_accum)[n + " #kcyc(1ms=1)"] += (__rdtsc() - tsc0) * 1000;
    }
#endif
    explicit Scope(const char* n)
        : name(n), start_ns(0), active(g_accum != nullptr) {
        if (active) { start_ns = now_ns(); scopeStack().push_back(n); }
#ifdef PHORM_HEAP_STATS
        if (active) { heap0 = compile_timing::threadHeapCounters(); tsc0 = __rdtsc(); }
#endif
    }
    ~Scope() {
        if (active && g_accum) {
#ifdef PHORM_HEAP_STATS
            const compile_timing::HeapCounters own = compile_timing::threadHeapCounters();
            recordHeap();
#endif
            (*g_accum)[name] += (now_ns() - start_ns);
            if (!scopeStack().empty()) scopeStack().pop_back();
#ifdef PHORM_HEAP_STATS
            compile_timing::restoreThreadHeapCounters(own);
#endif
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

// A count under `name`, by the table's convention for counts: n is added as n ms, and the
// name says so ("...(1ms=1)"). No-op with no accumulator installed.
inline void count(const char* name, uint64_t n) {
    if (g_accum) (*g_accum)[name] += n * 1000000;
}

}  // namespace cfg_pass_timer

#define CFG_PASS_COUNT(name, n) cfg_pass_timer::count(name, n)

#define CFG_PASS_CAT_(a, b) a##b
#define CFG_PASS_CAT(a, b) CFG_PASS_CAT_(a, b)

// Time the enclosing scope under `name`, attributing to the currently
// installed per-function accumulator (no-op if none installed).
#define CFG_PASS_TIME(name) \
    cfg_pass_timer::Scope CFG_PASS_CAT(_cpt_, __LINE__)(name)
