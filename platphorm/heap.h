#pragma once

// ============================================================================
// The Phorm heap's seams (heap.cpp): what the allocation tracker and the comptime freeze arena
// plug into, so that neither is linked by the heap itself.
// ============================================================================

#include <cstddef>
#include <cstdint>

// What the allocation tracker does for the heap (alloc_tracker.cpp). The tracker installs it from
// a static initializer when it is linked, so it is in place before any allocation; an image that
// does not link the tracker allocates with no tracking at all.
struct PhormAllocTracker {
    // Whether track-allocs is on. Off, the heap calls none of the per-allocation hooks below
    // (track, untrack, release): it asks once, at its first allocation or free, as the tracker
    // itself fixes the flag's value then.
    bool (*on)();
    // Records an allocation of `bytes` at `ptr` from `site`.
    void (*track)(void* ptr, size_t bytes, void* site, bool external);
    // Forgets `ptr`: the size of the live allocation it matched, or 0 when tracking is off. A
    // double free or a free of a pointer never allocated throws.
    size_t (*untrack)(void* ptr, void* site);
    // Forgets `ptr` and releases it -- under fill-freed, filled and quarantined instead.
    void (*release)(void* ptr, void* site, bool aligned);
    // Whether fill-freed is on: a freed block is filled and held back.
    bool (*fillFreed)();
    // fill-freed's release of an already-forgotten block of `bytes`.
    void (*fillAndQuarantine)(void* ptr, size_t bytes, bool aligned);
    // `site` as "module:line (func)" into `buf`, for the size guard's report.
    void (*formatSite)(void* site, char* buf, size_t bufSize);
    // The live tracked allocations: their count and bytes.
    void (*live)(int64_t* count, int64_t* bytes);
};
void phorm_install_alloc_tracker(const PhormAllocTracker* tracker);
// The live tracked allocations, for a diagnostic that reports them without naming the tracker
// (the runtime-stats dump): zero when the tracker is not linked, as nothing is tracked then.
void phorm_heap_tracked_live(int64_t* count, int64_t* bytes);

// A thread's allocations redirected elsewhere: the comptime freeze arena (runtime_helpers.cpp),
// active on a thread while a capture runs. Its blocks are released as a unit, never one by one.
struct PhormAllocRedirect {
    virtual ~PhormAllocRedirect() = default;
    // `size` bytes aligned to `align`, zeroed.
    virtual void* bump(size_t size, size_t align) = 0;
    // The size of the block at `ptr` when this redirect made it, else 0.
    virtual size_t blockSize(void* ptr) = 0;
};
extern thread_local PhormAllocRedirect* g_alloc_redirect;

// The allocator under the entry points: PhormAllocator, or the CRT in an ASan build. `aligned`
// says the block came from phorm_malloc_aligned.
void phorm_heap_release(void* ptr, bool aligned);
