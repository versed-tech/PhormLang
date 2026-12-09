#include <platphorm/context_switch.h>

#include <platphorm/context_switch_blob.h>
#include <platphorm/fiber_seh.h>            // install: a fiber's faults need the handler
#include <platphorm/phorm_asan.h>           // PHORM_ASAN_BUILD, PHORM_ASAN_UNPOISON
#include <platphorm/runtime_flags.h>        // kStackBisect
#include <platphorm/runtime_helpers.h>
#include <platphorm/stack_danger.h>         // phormStackDangerBytes: the fiber stack limit
#include <platphorm/tagged_free_list.h>

#include <atomic>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#else
#include <sys/mman.h>
#endif

// Why the pool unpoisons (PHORM_ASAN_UNPOISON, phorm_asan.h). The fiber-stack pool
// recycles stacks across coroutine / actor lifetimes; if a previous
// coroutine yielded but was destroyed before resuming, the C++ helper
// frames suspended on the fiber (phorm_coro_yield, phorm_coro_recv,
// phorm_coro_entry) leave their ASan-poisoned redzones (f1/f3/f8 shadow
// bytes) in place. The next coroutine to acquire the recycled stack
// trips a stack-buffer-overflow when its own writes land on those stale
// shadow bytes, even though the underlying memory is fully addressable.
//
// (Compiling every suspending helper with no_sanitize_address would
// prevent the poisoning at the source but lose ASan coverage.)
// Calling __asan_unpoison_memory_region on pool release is narrowly scoped to the pool teardown path,
// touches only the fiber-stack range that the pool owns, and matches
// the pool semantics (parked stacks are "free" and any prior content
// is dead by definition). Doesn't suppress ASan's protection during
// the next coroutine's run — the new coroutine's helpers will poison
// their own frames as they execute.

// ============================================================================
// Global State
// ============================================================================

// The stub is frozen: its bytes are committed (context_switch_blob.gen.cpp)
// and linked into an executable section, so the pointer is already the blob.
// Installing it at static initialization is what lets the first
// phorm_context_switch run without jit_compiler.cpp having called init.
static ContextSwitchFn s_contextSwitch = reinterpret_cast<ContextSwitchFn>(
    const_cast<unsigned char*>(phormContextSwitchBlob()));

// ============================================================================
// JIT Stack Allocation (pooled, per-size-class)
// ============================================================================
//
// Fiber stacks are expensive to mint: the raw path needs _aligned_malloc
// + memset + VirtualProtect (or mmap + mprotect on POSIX), and
// VirtualProtect serializes in the kernel, which flattens JIT-mode actor
// throughput at 8 workers. Pooling the stacks moves the
// VirtualProtect cost to the first allocation of each distinct slot —
// after warm-up, every acquire/release hits a lock-free Treiber stack.
//
// One pool per power-of-2 size class so callers can ask for any size
// (rounded up). The pool for size class i holds stacks of exactly
// `1 << i` bytes of usable body (plus one OS page of guard at the
// bottom). 32 entries is overkill (2^31 = 2GB stacks) but cheap — the
// atomic pointers sum to 256 bytes.
//
// Note on the tracker: pooled stacks go through phorm_malloc_aligned
// (or phorm_track_external_alloc on POSIX) once, on first mint; they
// are never freed to the tracker afterwards. The allocation appears as
// long-lived. drainJitStackPools() at shutdown frees everything so
// no late leaks show up in phorm_dump_allocs.

size_t getPageSize() {
    // Cached: the page size cannot change during a process, and GetSystemInfo
    // is not free. This is called once per coroutine create (and per fiber
    // stack alloc/free); profiling coroutine create/destroy measured the
    // uncached call at ~900 cycles, the single largest item in the lifecycle --
    // larger than the stack pool and the whole registry combined.
    static const size_t kPageSize = []() -> size_t {
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return si.dwPageSize;
#else
        return 4096;
#endif
    }();
    return kPageSize;
}

// The lowest stack address a fiber may reach before its overflow is reported: the end of the
// guard page plus the danger margin (stack_danger.h). The check compares the stack against it
// (inline, against the limit slot the scheduler loads from this), and the slow path re-tests it.
uintptr_t phormFiberStackLimit(const uint8_t* stackBase) {
    return reinterpret_cast<uintptr_t>(stackBase) + getPageSize() + phormStackDangerBytes();
}

namespace {

// ------- raw alloc/free (slow path, cold after warmup) -------------------

uint8_t* rawAllocStack(size_t size) {
    size_t pageSize = getPageSize();
    size_t totalSize = size + pageSize;

#if defined(_WIN32) && defined(PHORM_ASAN_BUILD)
    // ASan build ONLY: heap-allocate and zero the whole range, so ASan tracks
    // shadow bytes for writes from JIT'd fiber code. Raw VirtualAlloc pages give
    // ASan stale shadow state and produce false positives, and diagnostic
    // fidelity is the entire point of this configuration -- ASan numbers are not
    // measurements, so a heavier stack here costs nothing that matters.
    uint8_t* base = static_cast<uint8_t*>(
        phorm_malloc_aligned(totalSize, pageSize));
    if (!base) return nullptr;
    std::memset(base, 0, totalSize);
#elif defined(_WIN32)
    // Release: RESERVE+COMMIT and do NOT touch the pages.
    //
    // Windows commits demand-zero: MEM_COMMIT reserves backing store but a page
    // becomes RESIDENT only when it is first written. A memset would touch every
    // page, making all 16 KB of every fiber stack resident the moment an actor
    // spawned, no matter how shallow it stayed. Untouched, residency tracks the
    // depth the actor actually reaches.
    //
    // The Linux path in this same function does the same (mmap, no memset,
    // commit on demand). Tracking is preserved the same way Linux preserves it,
    // via phorm_track_external_alloc, so PHORM_TRACK_ALLOCS still sees the
    // allocation.
    //
    // NOT zeroed, and that is fine: an uninitialised stack is normal, and the
    // interpreter deliberately poisons its CallStack with 0xCC for exactly this
    // reason -- to surface uninit-slot bugs rather than hide them behind zeros.
    uint8_t* base = static_cast<uint8_t*>(
        VirtualAlloc(NULL, totalSize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!base) return nullptr;
    phorm_track_external_alloc(base, totalSize);
    DWORD oldProtect;
    // PAGE_GUARD (not PAGE_NOACCESS): a fiber stack overflow must stay RECOVERABLE.
    // With PAGE_NOACCESS the overflowing store faults, but the kernel then can't
    // write the exception/context records below rsp (they land in the same
    // no-access page) -> the dispatch itself faults -> the thread is torn down
    // before any handler runs (a hard crash). PAGE_GUARD instead raises
    // STATUS_GUARD_PAGE_VIOLATION on first touch AND clears the guard bit, leaving
    // the page writable so the kernel can dispatch the fault and the fiber SEH
    // handler can run (recognize the overflow, kill just the actor). The guard is
    // one-shot: a stack that has overflowed must be re-armed or freed before reuse
    // (see freeJitStack / the pool), never pooled with a spent guard.
    VirtualProtect(base, pageSize, PAGE_READWRITE | PAGE_GUARD, &oldProtect);
#else
    // Linux/macOS: page-aligned mmap is the right tool (guard-page
    // protection, no CRT header overhead). Registered with the tracker
    // via phorm_track_external_alloc so leaks show up in phorm_dump_allocs
    // alongside malloc-based allocations.
    uint8_t* base = static_cast<uint8_t*>(
        mmap(NULL, totalSize, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_STACK, -1, 0));
    if (base == MAP_FAILED) return nullptr;
    mprotect(base, pageSize, PROT_NONE);
    phorm_track_external_alloc(base, totalSize);
    // ASan does not track mmap, so this region carries whatever shadow its
    // address range last had -- if ASan's allocator previously owned it, JIT'd
    // fiber code writing here trips false positives on stale poison. Unpoison
    // the USABLE range (past the guard page) to match reality. This mirrors what
    // jit_compiler.cpp does for hand-managed executable pages.
    //
    // Deliberately NOT the Windows arm's approach of heap-allocating instead,
    // which is wrong here: mprotect'ing a guard page inside an ASan heap
    // block splits the VMA, and ASan's own munmap of that region then fails --
    // "AddressSanitizer failed to deallocate 0x10000 bytes (error code: 22)".
    // Windows gets away with it because it has no mmap to split.
    PHORM_ASAN_UNPOISON(base + pageSize, size);
#endif

    return base;
}

void rawFreeStack(uint8_t* base, size_t stackSize) {
    if (!base) return;
#if defined(_WIN32) && defined(PHORM_ASAN_BUILD)
    (void)stackSize;
    // Restore guard page to read/write before freeing (VirtualProtect
    // on _aligned_malloc pages requires the page to be accessible).
    size_t pageSize = getPageSize();
    DWORD oldProtect;
    VirtualProtect(base, pageSize, PAGE_READWRITE, &oldProtect);
    phorm_free_aligned(base);
#elif defined(_WIN32)
    // Mirrors the RESERVE+COMMIT path in rawAllocStack. MEM_RELEASE takes the
    // base pointer and a size of 0, and drops the guard page with the rest of
    // the reservation -- no VirtualProtect needed first.
    (void)stackSize;
    phorm_track_external_free(base);
    VirtualFree(base, 0, MEM_RELEASE);
#else
    size_t pageSize = getPageSize();
    phorm_track_external_free(base);
    munmap(base, stackSize + pageSize);
#endif
}

// ------- Treiber pool for one size class ---------------------------------

class JitStackPool {
    const size_t stackSize_;
    const size_t pageSize_;
    // The "next" pointer in the freelist is embedded in the first 8
    // usable bytes of the stack (just past the guard page). Guard page
    // itself is PAGE_NOACCESS, so we can't touch the allocation base.
    TaggedFreeList free_;

public:
    explicit JitStackPool(size_t stackSize)
        : stackSize_(stackSize), pageSize_(getPageSize()), free_(pageSize_) {}

    uint8_t* acquire() {
        uint8_t* s = free_.pop();
        if (!s) {
            // Pool empty — mint a new stack (pays VirtualProtect
            // cost once for this slot; all future acquires of
            // the returned pointer are free-list pops).
            // rawAllocStack already registers with the alloc tracker.
            return rawAllocStack(stackSize_);
        }
        // Re-register the recycled stack with the tracker.
        // release() un-registered it on park; this restores the
        // bookkeeping so the per-test alloc-delta detector sees
        // a balanced acquire/release pair within each test that
        // uses a pooled stack, instead of treating pool retention
        // as a leak.
        phorm_track_external_alloc(s, stackSize_ + pageSize_);
        return s;
    }

    void release(uint8_t* s) {
        // Wipe ASan poison left behind by suspended-and-abandoned C++
        // helper frames — see the file-top comment for the full story.
        // Range is the usable stack body, past the guard page.
        PHORM_ASAN_UNPOISON(s + pageSize_, stackSize_);

        // Un-register from the alloc tracker while the stack is parked
        // in the pool. The OS allocation stays alive; only the tracker's
        // accounting is corrected so that a pool-retained stack doesn't
        // count as a leak in the per-test alloc-delta. drainJitStackPools
        // at runtime shutdown calls rawFreeStack which performs the real
        // phorm_free_aligned (and a final tracker untrack — but by then
        // we've already untracked, so phorm_free_aligned's untrack is
        // a no-op for an already-untracked pointer).
        phorm_track_external_free(s);
        free_.push(s);
    }

    // Free every pooled stack. Call only after the last possible
    // concurrent acquire/release — i.e. from drainJitStackPools during
    // runtime shutdown.
    void drain() {
        uint8_t* s = free_.takeAll();
        while (s) {
            uint8_t* next = free_.next(s);   // read before the stack is freed
            // Re-track before freeing: release() untracked when this
            // stack was parked, so phorm_free_aligned (called by
            // rawFreeStack) would otherwise see an already-untracked
            // pointer and report a double-free. Retracking pairs the
            // free correctly.
            phorm_track_external_alloc(s, stackSize_ + pageSize_);
            rawFreeStack(s, stackSize_);
            s = next;
        }
    }
};

// ------- Per-size-class registry ------------------------------------------

// 32 slots covers 2^0 … 2^31; only a handful (2^14 … 2^18 typically)
// are ever populated. Lazy-initialized via CAS so concurrent first-
// allocations at the same size class settle on a single pool.
constexpr int N_SIZE_CLASSES = 32;
std::atomic<JitStackPool*> s_pools[N_SIZE_CLASSES] = {};

// log2(roundUpPow2(size)). Returns i s.t. 2^i is the smallest power of
// 2 ≥ size. size==0 → 0, size==1 → 0.
int sizeClassOf(size_t size) {
    if (size <= 1) return 0;
#ifdef _MSC_VER
    unsigned long idx;
    _BitScanReverse64(&idx, static_cast<unsigned long long>(size - 1));
    return static_cast<int>(idx) + 1;
#else
    return 64 - __builtin_clzll(static_cast<unsigned long long>(size - 1));
#endif
}

JitStackPool* getOrCreatePool(size_t size) {
    int sc = sizeClassOf(size);
    if (sc < 0 || sc >= N_SIZE_CLASSES) return nullptr;
    JitStackPool* p = s_pools[sc].load(std::memory_order_acquire);
    if (p) return p;
    // First allocation at this size class. Create and CAS-install.
    size_t poolStackSize = size_t(1) << sc;
    auto* newPool = new JitStackPool(poolStackSize);
    JitStackPool* expected = nullptr;
    if (s_pools[sc].compare_exchange_strong(expected, newPool,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
        return newPool;
    }
    // Lost the race — use the winner's pool, drop ours.
    delete newPool;
    return expected;
}

} // anonymous namespace

// ===== BISECTION: pre-allocated slot array (no CAS, no pooling) =====
// Enabled via PHORM_STACK_BISECT=1. Pre-allocates 20k slots on first
// call, hands them out via atomic fetch_add, frees are no-ops (leaks).
// Isolates "is the Treiber CAS the spawn-path bottleneck?" cleanly.
namespace {
constexpr size_t BISECT_N = 20000;
static std::atomic<uint8_t**> s_bisectSlots{nullptr};
static std::atomic<size_t>    s_bisectIdx{0};
static std::atomic<bool>      s_bisectInit{false};

bool bisectEnabled() {
    static const bool on = [] {
        bool e = kStackBisect.asBool();
        if (e) std::fprintf(stderr, "[bisect] stack-bisect set -- pre-alloc slots, no-op free\n");
        return e;
    }();
    return on;
}

uint8_t* bisectAcquire(size_t size) {
    uint8_t** slots = s_bisectSlots.load(std::memory_order_acquire);
    if (!slots) {
        bool expected = false;
        if (s_bisectInit.compare_exchange_strong(expected, true)) {
            auto* p = new uint8_t*[BISECT_N];
            for (size_t i = 0; i < BISECT_N; ++i) p[i] = rawAllocStack(size);
            s_bisectSlots.store(p, std::memory_order_release);
            slots = p;
        } else {
            while ((slots = s_bisectSlots.load(std::memory_order_acquire)) == nullptr) { /* spin */ }
        }
    }
    size_t i = s_bisectIdx.fetch_add(1, std::memory_order_relaxed);
    if (i >= BISECT_N) { std::fprintf(stderr, "[bisect] slots exhausted\n"); std::abort(); }
    return slots[i];
}
} // namespace

uint8_t* allocateJitStack(size_t size) {
    // A fault or a C++ throw on the fiber ends that actor or coroutine, through the handler.
    fiber_seh::install();
    if (bisectEnabled()) return bisectAcquire(size);
    JitStackPool* pool = getOrCreatePool(size);
    if (!pool) return nullptr;
    return pool->acquire();
}

void freeJitStackUnpooled(uint8_t* stackBase, size_t stackSize) {
    if (!stackBase) return;
    if (bisectEnabled()) return;  // leak during bisection
    // Bypass the pool: release the pages outright. rawFreeStack restores the
    // guard page to RW before freeing, so a spent OR re-armed guard is fine.
    rawFreeStack(stackBase, stackSize);
}

void freeJitStack(uint8_t* stackBase, size_t stackSize) {
    if (!stackBase) return;
    if (bisectEnabled()) return;  // leak during bisection

    // Use the same size class the caller allocated under. If the caller
    // passes a size slightly different from allocate() but in the same
    // 2^N class, it still routes to the right pool.
    JitStackPool* pool = getOrCreatePool(stackSize);
    if (!pool) {
        // No matching size class (e.g. size > 2^31). Fall back to the
        // raw path with the exact size.
        rawFreeStack(stackBase, stackSize);
        return;
    }
    pool->release(stackBase);
}

void drainJitStackPools() {
    // Called from ActorRuntime::stop() after workers are joined, so no
    // concurrent acquire/release is possible. Frees every pooled stack
    // and resets the registry. Idempotent — re-invocation is a no-op.
    for (int i = 0; i < N_SIZE_CLASSES; ++i) {
        JitStackPool* p = s_pools[i].exchange(nullptr, std::memory_order_acq_rel);
        if (p) {
            p->drain();
            delete p;
        }
    }
}

// ============================================================================
// Context Switch Stub
// ============================================================================

bool phorm_context_switch_init() {
    // Nothing to emit: the stub is frozen and installed at static init. Kept
    // because jit_compiler.cpp calls it, and because an install that somehow
    // did not happen should still be reportable.
    return s_contextSwitch != nullptr;
}

// Install a different stub. Production does not use this -- the frozen blob is
// already in place -- but a test that wants to swap the implementation needs a
// way in, so this overrides rather than deferring to whatever is installed.
bool phorm_context_switch_init_precompiled(void* code) {
    if (!code) return false;
    s_contextSwitch = reinterpret_cast<ContextSwitchFn>(code);
    return true;
}

void phorm_context_switch(SwitchContext* from, SwitchContext* to) {
    s_contextSwitch(from, to);
}

