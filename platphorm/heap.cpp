// The Phorm heap's entry points: phorm_alloc and its family, over PhormAllocator.
//
// Apart from runtime_helpers.cpp so that a program that allocates links the heap and not the
// rest of the runtime's helpers. The allocation tracker and the comptime
// freeze arena plug in through heap.h; the heap names neither, so an AOT image without the tracker
// links no tracker, no symbolization and no freeze code.

#include <platphorm/heap.h>

#include <platphorm/allocator.h>       // PhormAllocator, the Phorm heap
#include <platphorm/phorm_asan.h>      // PHORM_ASAN_BUILD: the Phorm heap stays on the CRT
#include <platphorm/runtime_flags.h>   // kAllocLimitMb, kAllocJitter, kFillFreed
#include <platphorm/runtime_helpers.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>   // std::size
#include <stdexcept>

#ifdef _MSC_VER
#include <intrin.h>   // _ReturnAddress, for getCallSite
#endif

thread_local PhormAllocRedirect* g_alloc_redirect = nullptr;

// The interpreter sets this to &instr before each intrinsic_alloc/malloc/
// realloc call so the tracker can group by IR location rather than by the
// (collapsed) C++ return address inside intrinsic_alloc. Defined regardless
// of PHORM_TRACK_ALLOCS so the transphorm setter can be linked unconditionally;
// when tracking is disabled the variable is set but never read.
static thread_local void* g_alloc_source_hint = nullptr;

extern "C" void phorm_set_alloc_source_hint(void* hint) {
    g_alloc_source_hint = hint;
}

extern "C" void* phorm_get_alloc_source_hint() {
    return g_alloc_source_hint;
}

// Defined UNCONDITIONALLY (not under PHORM_TRACK_ALLOCS): the absurd-size
// guard's getCallSite() macro expands to a call to this on every alloc,
// even in builds where alloc tracking is compiled out (e.g. Debug, which
// does not define PHORM_TRACK_ALLOCS) -- so it must always link. Its only
// dependency, g_alloc_source_hint above, is likewise unconditional. (When
// tracking is off, the macro at the call site captures _ReturnAddress() and
// passes it as `fallback`; we just prefer the thread-local hint if set.)
extern "C" void* _phorm_call_site_impl(void* fallback) {
    if (g_alloc_source_hint) return g_alloc_source_hint;
    return fallback;
}

static std::atomic<const PhormAllocTracker*> g_allocTracker{nullptr};

void phorm_install_alloc_tracker(const PhormAllocTracker* tracker) { g_allocTracker.store(tracker); }

static const PhormAllocTracker* allocTracker() {
    return g_allocTracker.load(std::memory_order_relaxed);
}

// The tracker whose per-allocation hooks run: the linked one while track-allocs is on, else
// null, so an allocation or free with tracking off makes no call into it (two calls and a flag
// read per free, measured at 0.6% of an HTTP server's samples). Fixed at the first use, as
// the tracker's own allocTrackingOn is.
static const PhormAllocTracker* activeTracker() {
    static const PhormAllocTracker* const active = [] () -> const PhormAllocTracker* {
        const PhormAllocTracker* t = allocTracker();
        return t && t->on() ? t : nullptr;
    }();
    return active;
}

void phorm_heap_tracked_live(int64_t* count, int64_t* bytes) {
    *count = 0;
    *bytes = 0;
    if (const PhormAllocTracker* t = allocTracker()) t->live(count, bytes);
}

// Absurd-size guard shared by every allocation intrinsic. A legitimate
// Phorm allocation over 4 GiB is almost always a compiler bug (e.g.
// garbage upper bits in a size_t argument from a sub-64-bit call result
// or a stale-equiv chain-MOV substitution that pulled in a clobbered
// register). Throw with context -- the enclosing try/catch surfaces the
// originating Phorm call site, which is far more useful than an OOM
// abort with a bizarre byte count and no stack trace.
//
// The Phorm-side caller is resolved through the tracker's site formatter
// (symbol_resolve) when the tracker is linked, so the diagnostic names the site and its callers,
//   phorm_realloc: absurd size 5187746778385 bytes (> 4 GiB) at
//     array._grow_uninit@... <- array.push@... <- main
// which points straight at the offending IRGen / regalloc / peephole bug.
// Without the tracker (an AOT image built without it) the site is its address.
// Allocation sanity limit, in bytes. Default 4 GiB -- a larger single Phorm
// allocation is almost always a corrupted size_t. Tunable DOWN via
// PHORM_ALLOC_LIMIT_MB to catch pathological-but-under-4GiB allocations (e.g.
// an O(n^2) buffer growth, or a runaway reserve) with the offending Phorm call
// site, which is far more useful than an eventual OOM. Read once, lazily (a flag cannot be read at
// static-init time), into a plain global rather than a function-local static: every allocation
// reads it, and a local static's guard is checked on each read (0.16% of an HTTP server's samples).
// Relaxed, a plain load on x86; two threads resolving it at once store the same value.
static std::atomic<size_t> g_allocSizeLimit{0};   // 0 unread, else the limit

static size_t allocSizeLimitBytesSlow() {
    const long mb = kAllocLimitMb.asInt();
    const size_t lim = mb > 0 ? static_cast<size_t>(mb) << 20 : size_t(1) << 32;   // 4 GiB default
    g_allocSizeLimit.store(lim, std::memory_order_relaxed);
    return lim;
}

static size_t allocSizeLimitBytes() {
    const size_t lim = g_allocSizeLimit.load(std::memory_order_relaxed);
    return lim != 0 ? lim : allocSizeLimitBytesSlow();
}
[[noreturn]] static void absurdSize(const char* who, size_t bytes, void* returnAddress) {
    void* callSite = _phorm_call_site_impl(returnAddress);
    char site[1024] = "<unknown>";   // the site and the chain of its callers
    if (callSite) {
        if (const PhormAllocTracker* t = allocTracker())
            t->formatSite(callSite, site, sizeof(site));
        else
            std::snprintf(site, sizeof(site), "%p", callSite);
    }
    char buf[1280];
    std::snprintf(buf, sizeof(buf),
                  "%s: absurd size %zu bytes (> limit %zu MiB) at %s -- likely corrupted size argument",
                  who, bytes, allocSizeLimitBytes() >> 20, site);
    // Report before throwing: this throw is raised from a runtime helper called
    // by JIT code, which cannot be unwound through, so it never reaches a
    // handler -- it becomes an unwind fault and then a stack overflow, losing
    // the message exactly when it matters.
    std::fprintf(stderr, "[ALLOC-GUARD] %s\n", buf);
    throw std::runtime_error(buf);
}
// `ret` is the entry point's callerReturnAddress(): every heap entry captures that, and resolves
// it to a site (the caller's hint, else the address) only where a site is used.
#define checkAllocSize(who, bytes, ret) \
    do { if ((bytes) > allocSizeLimitBytes()) absurdSize((who), (bytes), (ret)); } while (0)

// The Phorm heap: PhormAllocator, except in an ASan build, which
// keeps it on the CRT -- ASan puts redzones only on the allocations it intercepts, and
// PhormAllocator's blocks have none, so an ASan run there would check nothing.
namespace {

#if defined(PHORM_ASAN_BUILD)
void* heapAlloc(size_t n) { return malloc(n); }
void* heapGrow(void* p, size_t n) { return realloc(p, n); }
void  heapRelease(void* ptr) { free(ptr); }
#else
// phorm_allocator_alloc(0) is null; a zero-length Phorm allocation needs a unique pointer
// (null reads as out of memory), as malloc(0) gives, so 0 asks for 1.
void* heapAlloc(size_t n) { return phorm_allocator_alloc(n ? n : 1); }
void* heapGrow(void* p, size_t n) { return phorm_allocator_realloc(p, n); }
void  heapRelease(void* ptr) { phorm_allocator_free(ptr); }
#endif

// After an allocation: recorded while tracking is on.
void track(void* ptr, size_t bytes, void* ret) {
    if (const PhormAllocTracker* t = activeTracker())
        t->track(ptr, bytes, _phorm_call_site_impl(ret), /*external=*/false);
}

// A free: through the tracker while tracking is on, else straight to the allocator -- where
// fill-freed cannot work, since only the tracker knows a freed block's size.
void release(void* ptr, void* ret, bool aligned) {
    if (const PhormAllocTracker* t = activeTracker()) {
        t->release(ptr, _phorm_call_site_impl(ret), aligned);
        return;
    }
    static const bool fillWithoutTracker = kFillFreed.asBool();
    if (fillWithoutTracker)
        throw std::runtime_error("fill-freed needs track-allocs: only the tracker knows a freed block's size "
                                 "(and an image without the tracker linked has none)");
    phorm_heap_release(ptr, aligned);
}

}  // namespace

void phorm_heap_release(void* ptr, bool aligned) {
    // phorm_malloc_aligned's blocks are the CRT's, never PhormAllocator's.
#ifdef _WIN32
    if (aligned) { _aligned_free(ptr); return; }
#else
    if (aligned) { free(ptr); return; }
#endif
    heapRelease(ptr);
}

extern "C" void phorm_heap_init(void) {
    phorm_allocator_set_large_placement(kAllocJitter.asBool());
    phorm_allocator_set_placement_spread(kAllocPlaceSpread.asBool());
}

extern "C" const char* phorm_heap_name(void) {
#if defined(PHORM_ASAN_BUILD)
    return "CRT (ASan)";
#else
    return "PhormAllocator";
#endif
}

extern "C" void* phorm_alloc(size_t bytes) {
    if (g_alloc_redirect) [[unlikely]]
        return g_alloc_redirect->bump(bytes, 16);
    void* const ret = callerReturnAddress();
    checkAllocSize("phorm_alloc", bytes, ret);
    void* ptr = heapAlloc(bytes);
    if (!ptr) { std::fprintf(stderr, "phorm_alloc: out of memory (%zu bytes)\n", bytes); std::abort(); }
    std::memset(ptr, 0, bytes);
    track(ptr, bytes, ret);
    return ptr;
}

extern "C" void* phorm_malloc(size_t bytes) {
    if (g_alloc_redirect) [[unlikely]]
        return g_alloc_redirect->bump(bytes, 16);
    void* const ret = callerReturnAddress();
    checkAllocSize("phorm_malloc", bytes, ret);
    void* ptr = heapAlloc(bytes);
    if (!ptr) { std::fprintf(stderr, "phorm_malloc: out of memory (%zu bytes)\n", bytes); std::abort(); }
    track(ptr, bytes, ret);
    return ptr;
}

extern "C" void phorm_free(void* ptr) {
    if (!ptr) return;
    if (g_alloc_redirect) [[unlikely]] return;   // arena freed/handed off as a unit
    // Capture the site HERE, not inside the tracker -- _ReturnAddress()
    // there would give an address inside phorm_free, collapsing every
    // free under `phorm_free+offset` in leak reports.
    release(ptr, callerReturnAddress(), /*aligned=*/false);
}

extern "C" void* phorm_realloc(void* ptr, size_t newSize) {
    if (PhormAllocRedirect* r = g_alloc_redirect) [[unlikely]] {
        if (!ptr) return r->bump(newSize, 16);  // realloc(NULL,n)==malloc(n)
        if (const size_t oldSize = r->blockSize(ptr)) {
            void* np = r->bump(newSize, 16);
            std::memcpy(np, ptr, oldSize < newSize ? oldSize : newSize);
            return np;                                          // old = dead arena slack
        }
        // Foreign (non-arena) pointer realloc'd mid-capture is out of
        // the value model's scope (its taint rule rejects genuinely
        // foreign pointer flow); fall through to the real allocator so
        // we never over-read an unknown-size block.
    }
    void* const ret = callerReturnAddress();
    // Same absurd-size guard as phorm_alloc. realloc is the most common
    // place for the symptom to surface (capacity-doubling growth in
    // Array<T> / string `_grow` is the typical site that gets fed a
    // corrupt cap from a sub-64-bit chain-MOV substitution bug).
    checkAllocSize("phorm_realloc", newSize, ret);
    const PhormAllocTracker* t = activeTracker();
    void* const callSite = t ? _phorm_call_site_impl(ret) : nullptr;
    if (t && ptr && t->fillFreed()) {
        // Always move, so the old block is filled like any other free: a pointer kept
        // across a growth is exactly the stale pointer this mode exists to expose.
        const size_t oldBytes = t->untrack(ptr, callSite);
        void* moved = heapAlloc(newSize);
        if (!moved && newSize > 0) { std::fprintf(stderr, "phorm_realloc: out of memory (%zu bytes)\n", newSize); std::abort(); }
        std::memcpy(moved, ptr, oldBytes < newSize ? oldBytes : newSize);
        t->fillAndQuarantine(ptr, oldBytes, /*aligned=*/false);
        t->track(moved, newSize, callSite, /*external=*/false);
        return moved;
    }
    if (t && ptr) t->untrack(ptr, callSite);
    void* result = heapGrow(ptr, newSize);
    if (!result && newSize > 0) { std::fprintf(stderr, "phorm_realloc: out of memory (%zu bytes)\n", newSize); std::abort(); }
    if (t && result) t->track(result, newSize, callSite, /*external=*/false);
    return result;
}

extern "C" void* phorm_malloc_aligned(size_t bytes, size_t alignment) {
    if (g_alloc_redirect) [[unlikely]]
        return g_alloc_redirect->bump(bytes, alignment ? alignment : 16);
    void* const ret = callerReturnAddress();
    checkAllocSize("phorm_malloc_aligned", bytes, ret);
#ifdef _WIN32
    void* ptr = _aligned_malloc(bytes, alignment);
#else
    void* ptr = nullptr;
    // POSIX: posix_memalign requires alignment >= sizeof(void*) and a
    // power of two. aligned_alloc requires size to be a multiple of
    // alignment. posix_memalign is the safer contract.
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
    if (posix_memalign(&ptr, alignment, bytes) != 0) ptr = nullptr;
#endif
    if (!ptr) {
        std::fprintf(stderr, "phorm_malloc_aligned: out of memory (%zu bytes, align=%zu)\n",
                     bytes, alignment);
        std::abort();
    }
    track(ptr, bytes, ret);
    return ptr;
}

extern "C" void phorm_free_aligned(void* ptr) {
    if (!ptr) return;
    if (g_alloc_redirect) [[unlikely]] return;   // arena freed/handed off as a unit
    release(ptr, callerReturnAddress(), /*aligned=*/true);
}

extern "C" void phorm_track_external_alloc(void* ptr, size_t bytes) {
    if (!ptr) return;
    if (const PhormAllocTracker* t = activeTracker()) t->track(ptr, bytes, getCallSite(), /*external=*/true);
}

extern "C" void phorm_track_external_free(void* ptr) {
    if (!ptr) return;
    if (const PhormAllocTracker* t = activeTracker()) t->untrack(ptr, getCallSite());
}

static const RuntimeSymbol kHeapSymbols[] = {
    PHORM_RUNTIME_SYMBOL(phorm_alloc),
    PHORM_RUNTIME_SYMBOL(phorm_malloc),
    PHORM_RUNTIME_SYMBOL(phorm_free),
    PHORM_RUNTIME_SYMBOL(phorm_realloc),
    PHORM_RUNTIME_SYMBOL(phorm_malloc_aligned),
    PHORM_RUNTIME_SYMBOL(phorm_free_aligned),
    PHORM_RUNTIME_SYMBOL(phorm_track_external_alloc),
    PHORM_RUNTIME_SYMBOL(phorm_track_external_free),
    PHORM_RUNTIME_SYMBOL(phorm_set_alloc_source_hint),
};
static RuntimeSymbolList s_heapSymbols(kHeapSymbols, std::size(kHeapSymbols));
