#pragma once

#include <cstdint>
#include <atomic>

// Lightweight in-process profiler for compiler hot paths.
//
// Usage:
//     void hotFunction() {
//         PROFILE("hot_function");
//         // ... work ...
//     }
//
// Each PROFILE() scope records BOTH inclusive and self time:
//
//   * inclusive_ns — time spent in this scope across all outermost
//                    invocations (recursive re-entry on the same label is
//                    suppressed so the outer's wall isn't double-counted by
//                    the inner)
//   * self_ns      — inclusive minus the wall time of every direct child
//                    PROFILE() scope. The sum of every label's self_ns
//                    across one SINGLE-THREADED compile equals the wall
//                    time of the outermost scope, so the dump adds up to
//                    100 % with no unaccounted-for time.
//   * count        — number of outermost invocations
//
// THREADS: the totals aggregate across EVERY thread (a per-worker
// front-end/backend job hits the same PROFILE labels). Recursion
// suppression is per-thread (a thread's own call stack — see the
// thread_local depth map in the .cpp), so concurrent entries on the same
// label from different workers each count as their own outermost
// invocation rather than one thread's re-entry. self_ns/inclusive_ns are
// therefore a CPU-SUM across threads: under N-way parallelism their TOTAL
// exceeds the wall clock, and TOTAL / wall is the effective parallelism.
// The fields are atomic because workers accumulate into them concurrently.
//
// Enabled by setting env var PHORM_PROFILE_COMPILER=1 before running.
// Results dump to stderr at process exit via std::atexit.

struct ProfileEntry {
    const char* name;
    std::atomic<uint64_t> inclusive_ns;     // CPU-sum across threads (per outermost invocation)
    std::atomic<uint64_t> self_ns;          // CPU-sum across threads; inclusive minus child PROFILE() wall,
                                            // accumulated on EVERY invocation (outermost AND recursive re-entry)
    std::atomic<uint64_t> count;            // outermost invocations across threads
    std::atomic<uint64_t> recursive_count;  // suppressed-from-inclusive same-label re-entries (per-thread)
    // Nesting depth is NOT here: it is a per-THREAD property (each thread's own
    // recursion), tracked in a thread_local map in the .cpp. A shared depth
    // would misclassify concurrent same-label entries from different workers as
    // recursive re-entries and drop their count/inclusive.
};

// Look up or create an entry for `name`. Safe to call during static init.
// Returns a stable pointer; the registry owns the entry.
ProfileEntry* profile_get_entry(const char* name);

void profile_reset();
void profile_dump();
void profile_set_enabled(bool on);
bool profile_is_enabled();

// Set by profile_set_enabled; every scope reads it inline, so a scope costs a branch when off
// (two sit on the actor scheduler's per-message path).
extern bool g_profileScopesOn;

struct ProfileScope {
    ProfileEntry* entry;
    uint64_t      start_ns;
    uint64_t      child_ns;    // wall time accumulated by direct children
    bool          is_outermost;

    explicit ProfileScope(ProfileEntry* e) : entry(e), start_ns(0), child_ns(0), is_outermost(false) {
        if (g_profileScopesOn) begin();
    }
    ~ProfileScope() {
        if (g_profileScopesOn) end();
    }

    // Non-copyable, non-movable — stack-allocated only.
    ProfileScope(const ProfileScope&) = delete;
    ProfileScope& operator=(const ProfileScope&) = delete;

private:
    void begin();
    void end();
};

#define PROFILE_CAT_INNER(a, b) a##b
#define PROFILE_CAT(a, b) PROFILE_CAT_INNER(a, b)

#define PROFILE(name)                                                     \
    static ProfileEntry* PROFILE_CAT(_ps_e_, __LINE__) =                  \
        profile_get_entry(name);                                          \
    ProfileScope PROFILE_CAT(_ps_, __LINE__)(                             \
        PROFILE_CAT(_ps_e_, __LINE__))
