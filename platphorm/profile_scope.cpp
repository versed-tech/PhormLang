#include <platphorm/profile_scope.h>

#include <platphorm/runtime_flags.h>   // kProfileCompiler

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

// Function-local static avoids static-init-order issues — registry is
// created on first profile_get_entry() call, even from another translation
// unit's static initializer. profile_set_enabled() touches this BEFORE it
// registers the atexit dump, so the registry is constructed first and thus
// destroyed LAST (after the dump) -- see the note there.
std::vector<ProfileEntry*>& registry() {
    static std::vector<ProfileEntry*> r;
    return r;
}

bool& enabled_flag() {
    static bool e = false;
    return e;
}

bool& atexit_registered() {
    static bool r = false;
    return r;
}

uint64_t now_ns() {
    auto t = std::chrono::high_resolution_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t).count();
}

// Per-thread stack of currently-active PROFILE() scopes. Each scope adds
// its wall delta to its parent's child_ns on destruction so the parent's
// self_ns = inclusive - sum(children) is accurate. thread_local: under
// parallel compile each worker gets its own stack, and the shared per-label
// totals are atomics (fetch_add) so cross-thread accumulation is a correct
// CPU-sum, not a lost-update race.
std::vector<ProfileScope*>& active_stack() {
    static thread_local std::vector<ProfileScope*> s;
    return s;
}

// Per-thread, per-label recursion depth. Recursion is a property of ONE
// thread's own call stack (label X calling itself), so it must be tracked
// per-thread: a shared depth counter would treat a second worker entering
// the same label as a recursive re-entry of the first and drop its count +
// inclusive time (the 462-calls-serial -> 13-at-N=8 miscount). Keyed by the
// stable ProfileEntry* the macro caches.
std::unordered_map<const ProfileEntry*, int>& thread_depths() {
    static thread_local std::unordered_map<const ProfileEntry*, int> d;
    return d;
}

void atexit_dump() {
    profile_dump();
}

} // namespace

ProfileEntry* profile_get_entry(const char* name) {
    // The registry is a PROCESS-GLOBAL vector, and under parallel compilation
    // many front-end worker threads hit PROFILE() sites concurrently -- each first-execution races on
    // this scan + push_back (a vector realloc under another thread's read is a heap AV, seen as
    // profile_get_entry -> _Emplace_reallocate in loadDependencies on a pool worker). The profiler
    // predates parallel compile and assumed single-threaded access; serialize it. Cost is one lock per
    // PROFILE site's FIRST execution only -- the macro caches the returned pointer in a static.
    static std::mutex s_regMtx;
    std::lock_guard<std::mutex> lk(s_regMtx);
    // Lazy-init the env-var auto-activate on first call, not in a file-scope
    // static initializer: the MS linker's /OPT:REF (default in Release)
    // dead-strips unnamed-namespace statics that no external symbol references,
    // and profile_scope.cpp exposes only function symbols (profile_get_entry /
    // dump / reset / set_enabled), so PHORM_PROFILE_COMPILER=1 would silently
    // produce no dump. Doing it here piggybacks on profile_get_entry's strong cross-TU ref
    // chain (the PROFILE() macro calls it from every callsite); the bool guard
    // keeps the cost to one branch on the hot path after the first call.
    static bool s_envChecked = false;
    if (!s_envChecked) {
        s_envChecked = true;
        if (kProfileCompiler) {
            profile_set_enabled(true);
        }
    }
    auto& reg = registry();
    for (auto* e : reg) {
        if (e->name == name || std::strcmp(e->name, name) == 0) {
            return e;
        }
    }
    auto* e = new ProfileEntry{};   // value-init zeroes the atomic totals
    e->name = name;
    reg.push_back(e);
    return e;
}

ProfileScope::ProfileScope(ProfileEntry* e)
    : entry(e), start_ns(0), child_ns(0), is_outermost(false) {
    if (!enabled_flag()) return;
    // Suppress recursive same-label re-entries from inflating inclusive_ns
    // (an outer call's wall already includes the inner call's wall). The
    // inner one still runs through the stack so its wall delta correctly
    // contributes to ITS parent's child_ns — only its own entry's
    // inclusive/self/count are skipped at destruction.
    int& d = thread_depths()[entry];
    is_outermost = (d == 0);
    d++;
    start_ns = now_ns();
    active_stack().push_back(this);
}

ProfileScope::~ProfileScope() {
    if (!enabled_flag()) return;
    uint64_t delta = now_ns() - start_ns;
    auto& stk = active_stack();
    // Pop ourselves before handing wall-delta to the parent so the parent
    // we see at .back() is the lexically-enclosing scope, not us.
    if (!stk.empty() && stk.back() == this) stk.pop_back();
    if (!stk.empty()) {
        stk.back()->child_ns += delta;
    }
    if (int* d = &thread_depths()[entry]; *d > 0) (*d)--;
    // Self time is accumulated on every invocation, recursive or not, so
    // that the sum of every label's self time equals the wall time at the
    // outermost scope (sum-to-100 % accounting, single-threaded; a CPU-sum
    // across threads under parallelism). Inclusive only ticks on the
    // outermost invocation — the inner call's wall is already contained
    // within the outer's, and double-counting it would make inclusive
    // misleading. Count likewise tracks outermost only — the intuitive
    // "this is how many times the function ran from the outside" —
    // recursive re-entries instead push into recursive_count so they aren't
    // lost. Atomic fetch_add: concurrent workers accumulate the same label's
    // totals without lost updates (relaxed — the profiler needs no ordering,
    // only a correct sum).
    uint64_t self_delta = (delta > child_ns) ? (delta - child_ns) : 0;
    entry->self_ns.fetch_add(self_delta, std::memory_order_relaxed);
    if (is_outermost) {
        entry->inclusive_ns.fetch_add(delta, std::memory_order_relaxed);
        entry->count.fetch_add(1, std::memory_order_relaxed);
    } else {
        entry->recursive_count.fetch_add(1, std::memory_order_relaxed);
    }
}

void profile_reset() {
    for (auto* e : registry()) {
        e->inclusive_ns.store(0, std::memory_order_relaxed);
        e->self_ns.store(0, std::memory_order_relaxed);
        e->count.store(0, std::memory_order_relaxed);
        e->recursive_count.store(0, std::memory_order_relaxed);
    }
    thread_depths().clear();   // no scopes active at a reset point
}

void profile_set_enabled(bool on) {
    enabled_flag() = on;
    if (on && !atexit_registered()) {
        // Construct the registry BEFORE registering the atexit dump. Statics are
        // destroyed in reverse order of construction, and static dtors run before
        // an atexit fn registered earlier. If registry() were first touched later
        // (in get_entry, after this call), it would be destroyed BEFORE the dump
        // runs -- the dump would read an empty, already-destructed vector. Touching
        // it here guarantees registry outlives profile_dump().
        (void)registry();
        std::atexit(atexit_dump);
        atexit_registered() = true;
    }
}

bool profile_is_enabled() {
    return enabled_flag();
}

void profile_dump() {
    auto& reg = registry();
    if (reg.empty()) return;

    // Sort descending by SELF time — that's the "where is the wall time
    // actually being spent" view. Inclusive is shown alongside so you can
    // see where the subtree budget went, but self is the one you sum to
    // get back to the wall-clock total (every wall µs is exactly one
    // scope's self time).
    std::vector<ProfileEntry*> sorted(reg.begin(), reg.end());
    std::sort(sorted.begin(), sorted.end(),
              [](const ProfileEntry* a, const ProfileEntry* b) {
                  return a->self_ns.load(std::memory_order_relaxed)
                       > b->self_ns.load(std::memory_order_relaxed);
              });

    // Sum of self times across all entries. Single-threaded, this is the wall
    // time of the outermost PROFILE() scope (everything inside it broken down
    // here). Under parallel compile it is a CPU-SUM across every worker, so it
    // exceeds wall by roughly the effective parallelism. Used for the % column.
    uint64_t totalSelf = 0;
    for (const auto* e : sorted) totalSelf += e->self_ns.load(std::memory_order_relaxed);

    std::fprintf(stderr, "\n=== Compiler Profile Report ===\n");
    std::fprintf(stderr, "%-40s %12s %12s %8s %12s %12s\n",
                 "Scope", "Self (ms)", "Incl (ms)", "Self %", "Calls", "Self avg (us)");
    std::fprintf(stderr, "%-40s %12s %12s %8s %12s %12s\n",
                 "----------------------------------------",
                 "------------", "------------", "--------",
                 "------------", "-------------");
    for (const auto* e : sorted) {
        uint64_t cnt = e->count.load(std::memory_order_relaxed);
        if (cnt == 0) continue;
        uint64_t self = e->self_ns.load(std::memory_order_relaxed);
        uint64_t incl = e->inclusive_ns.load(std::memory_order_relaxed);
        double self_ms = self / 1e6;
        double incl_ms = incl / 1e6;
        double pct = totalSelf > 0 ? (100.0 * self / totalSelf) : 0.0;
        double self_avg_us = cnt > 0 ? (self / 1000.0 / (double)cnt) : 0.0;
        std::fprintf(stderr, "%-40s %12.3f %12.3f %7.2f%% %12llu %12.2f\n",
                     e->name, self_ms, incl_ms, pct,
                     (unsigned long long)cnt, self_avg_us);
    }
    if (totalSelf > 0) {
        std::fprintf(stderr, "%-40s %12.3f\n",
                     "TOTAL (sum of self)", totalSelf / 1e6);
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

// Auto-activate from environment variable at static init time.
// Compiler self-profiling (PHORM_PROFILE_COMPILER / --flag profile-compiler) is
// enabled lazily on first ProfileScope use (the s_envChecked gate above) -- a flag
// can't be read at static-init time, so there is no eager static initializer here.
