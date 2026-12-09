#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

// Thread-safe: each thread allocates from its own heap, and a block may be freed (or
// realloc'd) on any thread.
void* phorm_allocator_alloc(size_t n);
void  phorm_allocator_free(void* p);
// realloc semantics: null `p` allocates, zero `n` frees; in place while the block holds `n`.
void* phorm_allocator_realloc(void* p, size_t n);
// The bytes usable at `p` (its size class, or its HUGE region): what realloc grows into in place.
size_t phorm_allocator_usable_size(void* p);

// Running counts of the calling thread's heap, for measuring the allocator's own decisions.
// Each thread allocates from its own heap; a heap adopted from an exited thread brings its
// counts with it.
struct PhormAllocatorStats {
    size_t slabFresh;          // slab blocks created (each a span of its segment)
    size_t slabReleased;       // empty slab blocks whose span went back to its segment
    size_t largeAllocs;        // 128 KB..16 MB objects, each a span of a segment
    size_t hugeAllocs;         // objects over 16 MB, each its own OS region
    size_t segmentsReserved;   // 32 MB segments reserved from the OS
    size_t segmentsReleased;   // segments given back to the OS, entirely free and idle
    size_t bytesDecommitted;   // free pages given back to the OS after the release delay
    size_t reallocInPlace;
    size_t reallocMoved;
    size_t reallocBytesCopied;
    size_t remoteFreesApplied; // frees made by other threads, applied by this heap
};
PhormAllocatorStats phorm_allocator_stats();

// Whether `base` is the start of one of the allocator's OS regions (a segment), for memory
// reports that attribute the process's private commit by allocation base.
bool phorm_allocator_owns_region(const void* base);
// Whether `p` lies in one of the allocator's segments: a block it handed out, or nothing a free
// may be given. One bit test.
bool phorm_allocator_owns(const void* p);

// The calling thread's heap, now: applies frees other threads made into it (otherwise
// applied when it next runs short of free slots) and releases what has been idle for the
// release delay (otherwise checked on frees). For a thread going idle, or before measuring.
void phorm_allocator_collect();

// How long freed memory keeps its pages for reuse before they go back to the OS (decommitted;
// an entirely free segment is released). Default 1000 ms; 0 releases at the next free.
void phorm_allocator_set_release_after_ms(int64_t ms);
// Whether a block of 64 KB and up is placed so its offset mod 4096 differs from the recent
// large blocks' (default on), so arrays used together do not share cache sets.
void phorm_allocator_set_large_placement(bool on);
// Whether a placed block that must move takes the free residue farthest from the recent ones
// (on, the heap's default via `alloc-place-spread`) or the lowest free one (off).
void phorm_allocator_set_placement_spread(bool on);
// Marks every slot of the calling thread's heap free (bump mode's bulk reclaim).
void  phorm_allocator_reset();

// Bump mode (process-wide): when enabled, phorm_allocator_free() is a no-op and memory is
// reclaimed in bulk by phorm_allocator_reset(). Used to arena-allocate the
// AST during a single compilation.
void  phorm_allocator_set_bump_mode(bool on);
bool  phorm_allocator_is_bump_mode();

// Allocate an uninitialized T[n] from the arena and copy `n` elements from
// `src` into it. Trivially copyable element types only. Returns nullptr if
// n == 0.
template<typename T>
T* phorm_arena_copy_n(const T* src, size_t n) {
    static_assert(std::is_trivially_copyable<T>::value,
                  "phorm_arena_copy_n only supports trivially copyable types");
    if (n == 0) return nullptr;
    void* mem = phorm_allocator_alloc(sizeof(T) * n);
    std::memcpy(mem, src, sizeof(T) * n);
    return static_cast<T*>(mem);
}
