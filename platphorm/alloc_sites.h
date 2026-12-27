#pragma once

#include <atomic>
#include <cstddef>

// ============================================================================
// Sampled allocation-site tracking for the C++ heap (`--flag alloc-sites=N`).
//
// Answers "who allocated the memory that is still alive" -- what a heap walk
// cannot: a block's size names a type at best, never its owner -- and "who
// allocates most often", which a sampling profiler folds into operator new. The executable's
// replacement operator new/delete (phorm/main.cpp) call in here; every N-th
// allocation records its call stack, a delete forgets it, and the report groups
// the still-live samples by stack, scaled by N.
//
// Built for a compile that allocates gigabytes, where UMDH (+ust), which records
// EVERY allocation, is too slow to finish.
// Sampling keeps the recording cost at 1/N; the map lookup on delete is the cost
// that remains, paid only while tracking is on.
//
// Windows only (RtlCaptureStackBackTrace); elsewhere it records nothing.
// ============================================================================

// True while tracking is on. The only cost operator new pays when it is off, so it is one inline load.
extern std::atomic<bool> g_allocSitesActive;
inline bool phorm_alloc_sites_active() { return g_allocSitesActive.load(std::memory_order_relaxed); }

// Turn tracking on, sampling one allocation in `rate` (0 = stay off). Call once,
// early, before the allocations of interest; there is no turning it off, since a
// block recorded while on must still be forgotten when it is freed.
void phorm_alloc_sites_enable(int rate);

// Called by the replacement operator new / delete.
void phorm_alloc_site_record(void* p, size_t size);
void phorm_alloc_site_forget(void* p);

// Print the `top` call stacks holding the most live sampled bytes, scaled by the
// sampling rate, to stderr, naming up to `frames` non-allocator frames of each;
// then the same for allocations MADE, freed or not (the churn the allocator's time
// follows), each also inclusive by function, and the allocations made by source line with
// the sizes asked for. Prints nothing when tracking is off.
void phorm_alloc_sites_report(int top, int frames);
