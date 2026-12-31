// The allocation tracker (PHORM_TRACK_ALLOCS): every phorm-heap alloc and free recorded with its
// call site, for the leak report, double-free and free-of-never-allocated detection, fill-freed,
// and the live / peak / cumulative counters.
//
// Apart from the heap (heap.cpp) so that it is linked only where something asks for it:
// the compiler's executables reference it (the intrinsic table, the
// test harness's leak check), an AOT image only when built with --flag aot-track-allocs=1 or when
// its code asks the tracker something. Linked, it installs itself into the heap before main.
//
// Define PHORM_TRACK_ALLOCS at build time to compile in a hashmap-based
// allocation tracker. Every phorm_alloc / phorm_malloc / phorm_realloc /
// phorm_free participates: the map is keyed by allocation pointer, valued
// with size and the C++-level return address of the call site. Call
// phorm_dump_allocs() at any point (e.g. via a Phorm intrinsic, signal
// handler, or atexit) to print one line per surviving allocation grouped
// by call site.
//
// Useful for hunting per-iteration leaks where the CRT debug heap isn't
// available (Release builds, or Debug builds where ASan intercepts malloc
// and bypasses CRT's tracking).
//
// When PHORM_TRACK_ALLOCS is *not* defined, nothing installs itself and every
// alloc/free path is the plain allocator call, behind one load of the tracker
// pointer.

#include <platphorm/fiber_lock_audit.h>
#include <platphorm/flag_registry.h>     // kAllocChainSite
#include <platphorm/heap.h>
#include <platphorm/runtime_flags.h>     // kTrackAllocs, kFullAllocHistory, kFreeDebug, kFillFreed
#include <platphorm/runtime_helpers.h>
#include <platphorm/sharded_map.h>
#include <platphorm/small_vector.h>
#include <platphorm/symbol_resolve.h>     // formatSymbol: the size guard's site

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>   // std::size
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Depth of "a deliberate allocator diagnostic is expected here" scopes (see
// phorm_expect_alloc_alert in the header). PROCESS-GLOBAL atomic, NOT
// thread_local: the diagnostic fires on whatever fiber/worker thread runs the
// offending free (an actor's worker thread, a coroutine fiber), while the test
// that owns the scope sets this from its own thread -- the cross-thread read is
// why it is atomic. Defined unconditionally so the setter links in tracker-off
// builds; only trackFree (under PHORM_TRACK_ALLOCS) reads it.
static std::atomic<int> g_expected_alloc_alert{0};

extern "C" void phorm_expect_alloc_alert(int on) {
    if (on) g_expected_alloc_alert.fetch_add(1, std::memory_order_relaxed);
    else    g_expected_alloc_alert.fetch_sub(1, std::memory_order_relaxed);
}

#ifdef PHORM_TRACK_ALLOCS

namespace {

struct AllocInfo {
    // Alloc / free event history for this pointer. Leaked allocations stay
    // visible even after their address is recycled, because a new alloc
    // appends rather than overwriting a single slot. Double-free and
    // free-of-never-allocated fall out without a `freed` flag.
    //
    // Each alloc records its corresponding size so a leak report can sum
    // the sizes of the unmatched allocs precisely.
    //
    // TWO RETENTION MODES, selected by PHORM_FULL_ALLOC_HISTORY:
    //
    //  * compact (default) -- a free CANCELS the most recent unmatched alloc:
    //    its allocSites/allocBytes entry is popped and no freeSites entry is
    //    added. So allocSites holds exactly the UNMATCHED allocs and freeSites
    //    holds exactly the UNMATCHABLE frees. A matched pair carries no
    //    diagnostic information (the leak report sums only unmatched allocs),
    //    and retaining them would make a POOLED pointer's vectors grow without
    //    bound as the pool recycles the same address (~1200 cycles per
    //    coroutine fiber-stack acquire, the dominant term in coroutine
    //    create/destroy). LIFO matters: if an address leaks at X, is recycled,
    //    allocated at Y and properly freed, popping the MOST RECENT leaves X as
    //    the leak, which is the correct attribution.
    //
    //  * full -- every event is retained. For inspecting a
    //    pointer's complete trace.
    //
    // liveCount is maintained identically in both modes and is THE liveness
    // signal. A size-difference test is only correct in full mode.
    //
    // Per-entry mutex used only in the split-lock variant (see below).
    // In the shard-lock-only variant, the outer shard mutex covers all
    // accesses so this field is unused but still cheap to carry.
#ifdef PHORM_ALLOC_TRACKER_SPLIT
    std::mutex          mtx;
#endif
    // ONE ELEMENT INLINE: a pointer has one live allocation at a time (compact retention
    // cancels each matched pair), so its lists need no heap block of their own. As two
    // std::vectors they were two C-runtime allocations for every NEW address, which made the
    // tracker's cost grow with the live count (csv_parse of 30 K rows, 870 K live strings:
    // 2.72 s tracked against 0.25 s untracked). SmallVector's moves are O(1) and allocation-
    // free, as trackFree's swap under the entry lock needs.
    SmallVector<void*, 1>  allocSites;
    SmallVector<size_t, 1> allocBytes;
#if PHORM_LEAK_COMPILE_FILTER  // leak-filter (disabled)
    std::vector<char>   allocCompile;   // 1 == alloc made inside a compile-pool job (compile-origin)
#endif
    std::vector<void*>  freeSites;      // full retention only: compact never adds one

    // Allocs not yet matched by a free. The liveness signal in BOTH modes.
    int32_t             liveCount = 0;

    // Compact mode drops a matched pair from the vectors, but a query about an
    // already-freed pointer (phorm_dbg_query_code_ptr's stale-JIT-code report)
    // still wants to name both ends of it. Retaining the most recent completed
    // pair in fixed slots answers that in O(1) space.
    void*               lastPairAllocSite = nullptr;
    void*               lastPairFreeSite  = nullptr;
    size_t              lastPairBytes     = 0;
    // External allocations (JIT code-cache pages via phorm_track_external_alloc)
    // are registered so ASan/the tracker can see JIT memory, but they live for
    // the whole process by design (executable code is never freed). They are
    // NOT leaks, so phorm_dump_allocs hides them to keep the leak report free of
    // false positives. A pointer is external XOR normal (code pages come from a
    // separate allocator, so their addresses never collide with normal allocs).
    bool                external = false;
};

// Retention mode, resolved once. Read through a function-local static rather
// than Flag::asBool() per event: asBool does a singleton access, an
// initialized() check and two variant ops with a throw path -- fine at a gate,
// far too much inside the tracker's hot path. First call happens well after
// FlagRegistry::init(), which is what makes the lazy read safe.
inline bool fullAllocHistory() {
    static const bool v = kFullAllocHistory.asBool();
    return v;
}

// Sharded map: 64 per-shard mutexes rather than one global mutex
// serializing every alloc and free. The alloc tracker never erases
// entries; a recycled pointer reuses its entry (compact mode cancels the
// matched pair, full mode appends).
//
// Two locking strategies are compiled behind PHORM_ALLOC_TRACKER_SPLIT:
//
//   Unset (default) — shard-lock-only: every trackAlloc / trackFree
//     holds the shard mutex through both the map lookup AND the vector
//     append. Simple, correctness obvious, ~64x less contention than
//     one global mutex.
//
//   Defined — split-lock: shard mutex is held only for the lookup +
//     handing off AllocInfo::mtx. Vector pushes happen under the per-
//     entry mutex. Reduces shard contention further when vector
//     push_back triggers a capacity grow (realloc happens under per-
//     entry mutex only, so other pointers on the same shard are not
//     blocked). Per-entry contention is near-zero for the alloc tracker
//     (alloc and free of the same ptr are sequential within one actor's
//     lifecycle), so the marginal win depends on push_back realloc rate.
ShardedMap<void*, AllocInfo> g_alloc_map;
// Runtime gate, layered UNDER the PHORM_TRACK_ALLOCS compile-time define: when
// the define is absent this function does not exist and neither do its callers,
// so a build without the tracker carries no branch in the alloc path at all.
// When the define IS set, this decides per process whether to record anything.
//
// Read once into a function-local static: the flag cannot change mid-run, and
// the tracker sits on the hottest path in the runtime, so re-reading the
// registry per allocation would cost more than the check saves. Same pattern as
// computeActorStackSize.
static bool allocTrackingOn() {
    static const bool on = kTrackAllocs.asBool();
    return on;
}

// Each counter gets its own cache line. EVERY alloc and free does an atomic RMW
// on all three from every thread, so sharing one line would add contention on
// top of the traffic each already draws. alignas removes only that
// false-sharing component -- a single counter written by N threads is genuinely
// shared and its line still migrates. Invisible single-threaded.
alignas(64) std::atomic<int64_t> g_alloc_total_bytes{0};
alignas(64) std::atomic<int64_t> g_alloc_total_count{0};
// High-water mark of g_alloc_total_bytes, and the monotonic byte total.
//
// The live byte count answers "what is held right now"; neither of those answers
// "how much did this ever need at once", which is the question a growth factor
// or a container's over-allocation is actually about. Peak is that number, and
// it is not derivable after the fact from any of the others.
//
// Kept next to the counters above and bumped in the same guarded block, so the
// bisection define that compiles those out compiles these out too.
alignas(64) std::atomic<int64_t> g_alloc_peak_bytes{0};
alignas(64) std::atomic<int64_t> g_alloc_cumulative_bytes{0};
// Cumulative (monotonic) allocation counter: bumped on every trackAlloc,
// NEVER decremented on free. Where g_alloc_total_count is the live/net count
// (a leak signal), this is the process-lifetime total -- the metric a
// before/after snapshot around a hot loop needs, because it also counts the
// transient temporaries that are allocated AND freed within the window (e.g.
// per-request lookup-key strings), which the live count is blind to.
alignas(64) std::atomic<int64_t> g_alloc_cumulative_count{0};
#if PHORM_LEAK_COMPILE_FILTER  // leak-filter (disabled): live totals excluding compile-origin allocations
std::atomic<int64_t> g_alloc_runtime_bytes{0};
std::atomic<int64_t> g_alloc_runtime_count{0};
#endif

// Format a call site as a symbolic name. Returns nullptr when no source
// (JIT, IR, or runtime-symbol) matches — the dump_allocs loop uses that to
// drop the trailing annotation. Other callers use `formatSiteOrAddr` below
// which falls back to a raw %p.
const char* resolveSiteName(void* site, char* buf, size_t bufSize) {
    if (!site) return "(unknown)";
    long long offset = 0;
    if (PhormJitFuncLookupFn jitLookup = phorm_get_jit_func_lookup()) {
        const char* name = jitLookup(site, &offset);
        if (name) {
            std::snprintf(buf, bufSize, "%s+0x%llx", name, (unsigned long long)offset);
            return buf;
        }
    }
    if (PhormIrInstrLookupFn irLookup = phorm_get_ir_instr_lookup()) {
        const char* name = irLookup(site);
        if (name) return name;
    }
    if (const RuntimeSymbol* sym = lookupRuntimeSymbol(site)) {
        auto off = reinterpret_cast<uintptr_t>(site)
                 - reinterpret_cast<uintptr_t>(sym->addr);
        std::snprintf(buf, bufSize, "%s+0x%llx", sym->name, (unsigned long long)off);
        return buf;
    }
    return nullptr;
}

const char* formatSiteOrAddr(void* site, char* buf, size_t bufSize) {
    const char* name = resolveSiteName(site, buf, bufSize);
    if (name) return name;
    std::snprintf(buf, bufSize, "%p", site);
    return buf;
}

// Function-local static, not a file-scope one: a file-scope initializer runs at
// static-init time, which is BEFORE the command line and environment have been
// parsed, so it would latch the flag's default and the trace could never be
// turned on. Read once on first allocation instead, by which point flags are up.
bool traceAllocEvents() {
    static const bool on = kFreeDebug.asBool();
    return on;
}

// ============================================================================
// Cold paths of the tracker, deliberately OUT OF LINE
// ============================================================================
//
// These bodies fire only on a double-free, a free-of-never-allocated, or
// free-debug tracing. Inline in trackAlloc / trackFree, their diagnostic buffers
// would make trackFree's frame ~1.6 KB, and MSVC allocates a frame in the
// PROLOGUE, before the `allocTrackingOn()` gate, so every non-null phorm_free
// would pay that stack whether tracking is on or off.
//
// That is charged to the CALLER's stack, and an actor's caller stack is its
// fiber: 16 KB by default.
//
// Note what this is NOT: no `noinline`. These are multi-hundred-byte bodies with
// their own EH scopes, far outside /Ob2's budget, and there is no LTCG in this
// build (platphorm.vcxproj WholeProgramOptimization=false), so the split holds
// on its own. The frame size is verified by `.fnent` rather than asserted by an
// attribute -- re-measure it if this function grows.

// The tag/report/throw tail, shared by both diagnostics because they are the
// only two and the gate's alert scan keys on that exact tag: two copies could
// drift and make one diagnostic invisible to the gate.
[[noreturn]] static void emitAllocDiagnostic(const std::string& diagnostic) {
    // A test that DELIBERATELY induces this diagnostic (fiber_lock_audit's
    // double-free-throw cases) pushes an expected-alert scope; tag the line so
    // the gate's "[TRACK_ALLOCS]" alert scan skips it. The THROW below -- the
    // behavior under test -- is identical either way.
    const char* tag = g_expected_alloc_alert.load(std::memory_order_relaxed) > 0
                      ? "[TRACK_ALLOCS_EXPECTED]" : "[TRACK_ALLOCS]";
    std::fprintf(stderr, "%s %s\n", tag, diagnostic.c_str());
    std::fflush(stderr);
    throw std::runtime_error(diagnostic);
}

// FLUSHED, both of them. This trace exists to say what the heap was doing just before a
// crash, and the events immediately before it are the ones that matter -- but stderr
// redirected to a file is FULLY buffered, so a process that dies by SEH or abort loses up to a
// bufferful of exactly those lines. A diagnostic truncated precisely when it is read is worse
// than none, because the gap reads as evidence that nothing happened. This path runs only under
// free-debug, so the cost is irrelevant.
static void traceAllocEvent(void* ptr, size_t bytes, void* callSite, bool external) {
    char nameBuf[256];
    std::fprintf(stderr, "[ALLOCTRACE] alloc ptr=%p bytes=%zu%s site=%s\n",
                 ptr, bytes, external ? " external" : "",
                 formatSiteOrAddr(callSite, nameBuf, sizeof(nameBuf)));
    std::fflush(stderr);
}

static void traceFreeEvent(void* ptr, void* freeCallSite) {
    char nameBuf[256];
    std::fprintf(stderr, "[ALLOCTRACE] free  ptr=%p site=%s\n",
                 ptr, formatSiteOrAddr(freeCallSite, nameBuf, sizeof(nameBuf)));
    std::fflush(stderr);
}

static void formatSiteWithCallers(void* site, char* buf, size_t bufSize);

// Free-of-never-allocated: no entry to inspect, just report, the site with every caller, native
// ones included. The site alone is often a destructor (`string.destructor@string*+0x24`), which
// says what was freed but not who dropped it: uge's poker service on the droplet freed 0x4, 0x8,
// 0xc... as strings, from a destructor the runtime called.
[[noreturn]] static void reportNeverAllocated(void* ptr, void* freeCallSite) {
    char freeBuf[1024];
    formatSiteWithCallers(freeCallSite, freeBuf, sizeof(freeBuf));
    const char* freeSite = freeBuf;
    char msg[1400];
    std::snprintf(msg, sizeof(msg),
        "phorm_free: pointer %p was never allocated (free from %s)",
        ptr, freeSite);
    emitAllocDiagnostic(msg);
}

// Builds the double-free report from the event history the locked region swapped
// out. Runs OUTSIDE every lock: all the formatSiteOrAddr symbol
// resolution and string growth happens here on the unlocked path. A
// stack-overflow fault here abandons the fiber with no lock held. Events are
// interleaved alloc[0], free[0], alloc[1], free[1]... (LIFO by position),
// matching how the liveness model pairs them.
[[noreturn]] static void reportDoubleFree(void* ptr, void* freeCallSite,
                                          const SmallVector<void*, 1>&  allocSites,
                                          const SmallVector<size_t, 1>& allocBytes,
                                          const std::vector<void*>&     freeSites,
                                          void* lastAllocSite, void* lastFreeSite,
                                          size_t lastBytes) {
    std::string history;
    char siteBuf[256];
    size_t n = allocSites.size();
    size_t m = freeSites.size();
    size_t pairs = (n < m) ? n : m;
    for (size_t i = 0; i < pairs; ++i) {
        const char* a = formatSiteOrAddr(allocSites[i], siteBuf, sizeof(siteBuf));
        history += "    alloc#" + std::to_string(i + 1) + " (" +
                   std::to_string(allocBytes[i]) + "B) at: " + a + "\n";
        const char* f = formatSiteOrAddr(freeSites[i], siteBuf, sizeof(siteBuf));
        history += "    free#"  + std::to_string(i + 1) + " at:        " + f + "\n";
    }
    // Unmatched tail (extra allocs, or extra frees beyond what pairs up).
    for (size_t i = pairs; i < n; ++i) {
        const char* a = formatSiteOrAddr(allocSites[i], siteBuf, sizeof(siteBuf));
        history += "    alloc#" + std::to_string(i + 1) + " (" +
                   std::to_string(allocBytes[i]) + "B) at: " + a + "\n";
    }
    for (size_t i = pairs; i < m; ++i) {
        const char* f = formatSiteOrAddr(freeSites[i], siteBuf, sizeof(siteBuf));
        history += "    free#"  + std::to_string(i + 1) + " at:        " + f + "\n";
    }
    // Compact retention cancels matched pairs, so for the common
    // alloc/free/free the loops above produced nothing. The retained
    // last-pair record is then the only account of where the block came
    // from and who released it first -- the two facts a double-free
    // report exists to supply.
    if (lastAllocSite || lastFreeSite) {
        if (lastAllocSite) {
            const char* a = formatSiteOrAddr(lastAllocSite, siteBuf, sizeof(siteBuf));
            history += "    alloc (" + std::to_string(lastBytes) + "B) at: ";
            history += a;
            history += "\n";
        }
        if (lastFreeSite) {
            const char* f = formatSiteOrAddr(lastFreeSite, siteBuf, sizeof(siteBuf));
            history += "    first free at:  ";
            history += f;
            history += "\n";
        }
    }
    char thisFreeBuf[256];
    const char* thisFree = formatSiteOrAddr(freeCallSite, thisFreeBuf, sizeof(thisFreeBuf));
    std::string diagnostic = "phorm_free: double-free of ";
    char ptrBuf[32];
    std::snprintf(ptrBuf, sizeof(ptrBuf), "%p", ptr);
    diagnostic += ptrBuf;
    // The counts are the full history's; in the compact mode it is empty and the record below is
    // the last allocation and its free, so a count of 0 would contradict the lines it heads.
    diagnostic += n + m > 0 ? "\n  history (" + std::to_string(n) + " allocs / " + std::to_string(m) +
                                  " frees, ordered):\n"
                            : std::string("\n  the block's last allocation and free:\n");
    diagnostic += history;
    diagnostic += "    offending free at: ";
    diagnostic += thisFree;
    emitAllocDiagnostic(diagnostic);
}

// --flag alloc-chain-site=TEXT: each allocation made at a site whose name holds TEXT keeps its
// whole call chain while it lives, printed beside it in the leak report. The report names only
// a leaked block's own site -- a copy constructor, `_grow` -- and free-debug's chain for every
// event is too slow for a long run (a server test's bot lost its timing under it).
Flag kAllocChainSite {"alloc-chain-site", FlagTier::Debug, CacheImpact::RuntimeOnly, "",
                      "keep the call chain of each allocation made at a site whose name holds this text while it lives, and print it beside the block in the leak report"};
static void noteAllocChain(void* ptr, void* callSite);
static void forgetAllocChain(void* ptr);
static const std::string* allocChainOf(void* ptr, std::string* out);

void trackAlloc(void* ptr, size_t bytes, void* callSite, bool external) {
    if (!ptr) return;
    // Gate here rather than at each of the ~8 phorm_alloc/malloc/realloc/
    // aligned/external entry points, so no caller can be missed.
    if (!allocTrackingOn()) return;
    // BISECTION: PHORM_ALLOC_BISECT_NO_TRACK no-ops the whole tracker (map AND
    // counters), giving the bare-allocator ceiling to measure the other two
    // variants against. Both track functions must be disabled together, or
    // trackFree consults a map trackAlloc never populated and reports every
    // free as free-of-never-allocated. Measurement build only.

    // Paired alloc/free tracing. The leak report already attributes what was
    // never freed; what it cannot show is who freed the SIBLING that did get
    // reclaimed, which is the question every "one of these two was leaked"
    // investigation actually asks. Emitted here, at the tracker, so it covers
    // every phorm_alloc/free, MODULE code included -- which is where the std
    // containers live.
    //
    // Outside every lock, deliberately: formatSiteOrAddr resolves symbols and
    // allocates, while the tracker keeps its locked regions O(1) and
    // allocation-free so a fault on a fiber cannot strand a shard mutex.
    if (traceAllocEvents()) traceAllocEvent(ptr, bytes, callSite, external);
    if (!external) noteAllocChain(ptr, callSite);
#ifdef PHORM_ALLOC_BISECT_NO_TRACK
    (void)bytes; (void)callSite; (void)external;
    return;
#endif
#if PHORM_LEAK_COMPILE_FILTER  // leak-filter (disabled): compile-origin tag, recorded per alloc event
    const char compileOrigin = (g_in_compile_job > 0) ? 1 : 0;
#endif
#ifdef PHORM_ALLOC_TRACKER_SPLIT
    // Split-lock: acquire per-entry mutex while shard mutex is still held
    // (inside the visitOrInsert callback), release shard by exit from the
    // callback, then do the vector pushes under the per-entry mutex only.
    // Locking order shard -> entry prevents a concurrent trackFree from
    // observing an inserted-but-not-yet-populated entry.
    AllocInfo* info = nullptr;
    std::unique_lock<std::mutex> entryLock;
    g_alloc_map.visitOrInsert(ptr, [&](AllocInfo& v) {
        info = &v;
        v.external = external;
        entryLock = std::unique_lock<std::mutex>(v.mtx);
    });
    // shard released; entryLock held. These vector growths can throw bad_alloc
    // IMPLICITLY while entryLock is held; on an actor/coro fiber Mechanism B
    // abandons the C++ stack, so the unique_lock destructor never runs and
    // info->mtx strands (the trackFree deadlock class). Unlock before the throw
    // propagates (the catch below). The only residual is a HW fault (stack
    // overflow) landing exactly on one of these 1-3 push_backs — but a push_back
    // consumes ~no stack (its growth is a heap realloc, not a deep call), so a
    // fault here is not a realistic window; it cannot be lifted out of the CS
    // without redesigning visitOrInsert (the entry does not exist until the
    // insert), so it is an accepted residual.
    PHORM_FIBER_AUDIT_ACQUIRE(info->mtx);
    try {
        info->allocSites.push_back(callSite);
        info->allocBytes.push_back(bytes);
#if PHORM_LEAK_COMPILE_FILTER  // leak-filter (disabled)
        info->allocCompile.push_back(compileOrigin);
#endif
        ++info->liveCount;
    } catch (...) {
        PHORM_FIBER_AUDIT_RELEASE(info->mtx);
        if (entryLock.owns_lock()) entryLock.unlock();
        throw;
    }
    PHORM_FIBER_AUDIT_RELEASE(info->mtx);
    entryLock.unlock();
#else
    // Shard-lock-only (non-shipped fallback): the growth runs INSIDE the
    // visitOrInsert callback under ShardedMap's own shard lock, which cannot be
    // released from within the callback. An implicit bad_alloc / fault here
    // strands the shard lock on a fiber. Residual for this config only (the
    // shipped Release build defines PHORM_ALLOC_TRACKER_SPLIT).
    g_alloc_map.visitOrInsert(ptr, [&](AllocInfo& v) {
        v.external = external;
        v.allocSites.push_back(callSite);
        v.allocBytes.push_back(bytes);
#if PHORM_LEAK_COMPILE_FILTER  // leak-filter (disabled)
        v.allocCompile.push_back(compileOrigin);
#endif
        ++v.liveCount;
    });
#endif
    // BISECTION: define PHORM_ALLOC_BISECT_NO_COUNTERS to compile out the three
    // global counter RMWs and attribute the tracker's multi-thread cost between
    // them and the ShardedMap visit above. Leak counts go wrong under it, so it
    // is a measurement build only, never a shipping config. Safe in the sense
    // that nothing throws: only the reported totals are affected.
#ifndef PHORM_ALLOC_BISECT_NO_COUNTERS
    const int64_t liveBytes =
        g_alloc_total_bytes.fetch_add(static_cast<int64_t>(bytes), std::memory_order_relaxed)
        + static_cast<int64_t>(bytes);
    g_alloc_total_count.fetch_add(1, std::memory_order_relaxed);
    g_alloc_cumulative_count.fetch_add(1, std::memory_order_relaxed);  // monotonic: no matching sub in trackFree
    g_alloc_cumulative_bytes.fetch_add(static_cast<int64_t>(bytes), std::memory_order_relaxed);
    // Peak: a relaxed compare-exchange loop rather than a plain store, so
    // concurrent allocators cannot walk the high-water mark backwards. Contended
    // only while the peak is actually rising, which is a vanishing fraction of a
    // steady-state run.
    int64_t prevPeak = g_alloc_peak_bytes.load(std::memory_order_relaxed);
    while (liveBytes > prevPeak &&
           !g_alloc_peak_bytes.compare_exchange_weak(prevPeak, liveBytes,
                                                     std::memory_order_relaxed)) {
        // prevPeak refreshed by the failed exchange; loop re-tests the guard.
    }
#endif
#if PHORM_LEAK_COMPILE_FILTER  // leak-filter (disabled): bump the runtime-only counters for non-compile allocs
    if (!compileOrigin) {
        g_alloc_runtime_bytes.fetch_add(static_cast<int64_t>(bytes), std::memory_order_relaxed);
        g_alloc_runtime_count.fetch_add(1, std::memory_order_relaxed);
    }
#endif
}

// Free tracking. Returns on success; throws std::runtime_error on detected
// misuse so the enclosing test/runtime can report it without aborting the
// whole process. Callers (phorm_free / phorm_realloc) must release the
// free-map state before throwing, which is why we do the diagnostic string
// assembly outside the mutex lock where possible.
//
// Liveness model: info->liveCount is allocs not yet matched by a free.
// - > 0 → ptr has that many live allocations
// - == 0 → ptr was freed and not recycled; a free here is a double-free
// - no entry at all → free-of-never-allocated
// liveCount is the signal in BOTH retention modes; the vector sizes are not
// (compact retention cancels matched pairs out of them).
// Returns the size of the live allocation this free matched, or 0 when nothing was
// matched (tracking off); a double free and a never-allocated free throw instead.
size_t trackFree(void* ptr, void* freeCallSite) {
    if (!ptr) return 0;
    // Must mirror trackAlloc's gate exactly. If tracking is off, nothing was
    // recorded, so consulting the map would report every free as a
    // free-of-never-allocated.
    if (!allocTrackingOn()) return 0;
    // The free half of the pair; see the note in trackAlloc. Printed before any
    // lock is taken, for the same reason.
    if (traceAllocEvents()) traceFreeEvent(ptr, freeCallSite);
    forgetAllocChain(ptr);
    // BISECTION: paired with the guard in trackAlloc; see the note there.
#ifdef PHORM_ALLOC_BISECT_NO_TRACK
    (void)freeCallSite;
    return 0;
#endif

    AllocInfo* info = nullptr;
    size_t freedBytes = 0;

    // Double-free path only: the entry's event vectors are swapped out (O(1),
    // allocation-free) under the lock, and the diagnostic string is BUILT from
    // these locals AFTER the lock is released (see the post-lock block below).
    // Formatting the history under the entry (or shard) mutex would be unsafe:
    // on an actor/coro fiber a stack-overflow HW fault mid-format cannot be
    // caught by the try/catch below (only C++ throws are), and Mechanism B
    // would then strand the lock. Keeping the locked region to an O(1)
    // noexcept swap removes that window entirely.
    bool sawDoubleFree = false;
    SmallVector<void*, 1>  dfAllocSites;
    SmallVector<size_t, 1> dfAllocBytes;
    std::vector<void*>     dfFreeSites;
    // Under compact retention the matched pair has been cancelled out of the
    // vectors, so the swapped-out history for a simple alloc/free/free is
    // EMPTY. The retained last-pair record is then the only thing that can say
    // where the pointer came from and who freed it first -- which is the whole
    // point of a double-free report.
    void*  dfLastAllocSite = nullptr;
    void*  dfLastFreeSite  = nullptr;
    size_t dfLastBytes     = 0;

    // Work body — reads/mutates info's vectors. Caller must hold the
    // appropriate lock (shard mutex in variant A, AllocInfo::mtx in
    // variant B) before invoking. Captures by reference. Does NO string
    // formatting: on a double-free it swaps the event history out for the
    // caller to format unlocked.
    auto doFreeWork = [&]() {
        if (info->liveCount <= 0) {
            // Every alloc so far has been matched by a free — another free is a
            // double-free. Hand the full event history to the unlocked formatter
            // via O(1) swaps. This drains the entry's vectors (leaves it empty);
            // we are about to throw a fatal double-free diagnostic for this ptr,
            // so the drained entry is moot.
            sawDoubleFree = true;
            std::swap(dfAllocSites, info->allocSites);
            std::swap(dfAllocBytes, info->allocBytes);
            std::swap(dfFreeSites,  info->freeSites);
            dfLastAllocSite = info->lastPairAllocSite;
            dfLastFreeSite  = info->lastPairFreeSite;
            dfLastBytes     = info->lastPairBytes;
        } else {
            // Match this free against the most recent unmatched alloc. In both
            // modes that alloc is at index (allocSites.size() - liveCount):
            // compact holds only unmatched allocs (index 0 when liveCount is 1),
            // full holds every alloc (index == freeSites.size()).
            size_t matchIdx = info->allocSites.size() - static_cast<size_t>(info->liveCount);
            size_t bytes = info->allocBytes[matchIdx];
            freedBytes = bytes;
            // BISECTION: see the matching guard in trackAlloc.
#ifndef PHORM_ALLOC_BISECT_NO_COUNTERS
            g_alloc_total_bytes.fetch_sub(static_cast<int64_t>(bytes),
                                          std::memory_order_relaxed);
            g_alloc_total_count.fetch_sub(1, std::memory_order_relaxed);
#endif
#if PHORM_LEAK_COMPILE_FILTER  // leak-filter (disabled): decrement runtime counters for runtime-origin allocs
            // Mirrors trackAlloc so the two stay balanced regardless of which thread
            // frees it (cross-thread actor free reconciles against the global store).
            const bool compileOrigin =
                matchIdx < info->allocCompile.size() && info->allocCompile[matchIdx];
            if (!compileOrigin) {
                g_alloc_runtime_bytes.fetch_sub(static_cast<int64_t>(bytes),
                                                std::memory_order_relaxed);
                g_alloc_runtime_count.fetch_sub(1, std::memory_order_relaxed);
            }
#endif
            if (fullAllocHistory()) {
                info->freeSites.push_back(freeCallSite);
            } else {
                // Cancel the pair. Retain it in the fixed single-pair slots so a
                // later query about this (now freed) pointer can still name both
                // ends. pop_back is noexcept, so unlike the push_back it cannot
                // throw bad_alloc while the entry mutex is held — one fewer
                // fiber-strand window than the full-history path (see the
                // trackAlloc comment on that hazard).
                info->lastPairAllocSite = info->allocSites[matchIdx];
                info->lastPairFreeSite  = freeCallSite;
                info->lastPairBytes     = bytes;
                info->allocSites.pop_back();
                info->allocBytes.pop_back();
#if PHORM_LEAK_COMPILE_FILTER  // leak-filter (disabled)
                if (!info->allocCompile.empty()) info->allocCompile.pop_back();
#endif
            }
            --info->liveCount;
        }
    };

#ifdef PHORM_ALLOC_TRACKER_SPLIT
    // Split-lock: shard mutex only for the lookup + handing off
    // AllocInfo::mtx, then release shard. doFreeWork runs under the
    // per-entry mutex only. Race-safe because trackAlloc uses the same
    // shard -> entry locking order.
    std::unique_lock<std::mutex> entryLock;
    g_alloc_map.visit(ptr, [&](AllocInfo& v) {
        info = &v;
        entryLock = std::unique_lock<std::mutex>(v.mtx);
    });
    if (info) {
        // doFreeWork records the matched free (freeSites.push_back — can throw
        // bad_alloc implicitly); on a double-free it only swaps the event
        // history out (O(1), noexcept) for the unlocked formatter below. The one
        // remaining implicit throw (the matched-free push_back) fires while
        // entryLock is held, and Mechanism B would strand info->mtx on a fiber —
        // unlock before it propagates. The double-free diagnostic string is
        // built AFTER this unlock, so no deep formatting or symbol resolution
        // runs under the lock.
        PHORM_FIBER_AUDIT_ACQUIRE(info->mtx);
        try {
            doFreeWork();
        } catch (...) {
            PHORM_FIBER_AUDIT_RELEASE(info->mtx);
            if (entryLock.owns_lock()) entryLock.unlock();
            throw;
        }
        PHORM_FIBER_AUDIT_RELEASE(info->mtx);
    }
    // CRITICAL: drop AllocInfo::mtx BEFORE any throw. Actor/coro fibers
    // recover C++ exceptions (0xE06D7363) via fiber_seh Mechanism B —
    // VEH rewrites Rip → fiber_fault_return and CONTINUE_EXECUTION, so
    // C++ EH never runs and RAII destructors (this unique_lock) would
    // NOT unlock. A stranded per-entry mutex then hangs phorm_dump_allocs
    // forever. Shard-lock-only is safe here
    // because visit() already released the shard before we throw.
    if (entryLock.owns_lock()) entryLock.unlock();
#else
    // Shard-lock-only (non-shipped fallback): doFreeWork runs inside visit's
    // callback under the shard mutex, but does only the O(1) history swap on
    // a double-free (no formatting) -- the diagnostic string is built after the
    // callback returns and the shard is released (the block below). The
    // *explicit* diagnostic throw (bottom) is likewise safe, the shard released
    // by then. The one residual is an implicit bad_alloc from the matched-free
    // push_back inside the callback, which cannot be unlocked from within it;
    // the shipped build is SPLIT, where that push_back is under the
    // unlock-before-throw try/catch instead.
    g_alloc_map.visit(ptr, [&](AllocInfo& v) {
        info = &v;
        doFreeWork();
    });
#endif

    // The unlocked-diagnostic reasoning is on reportDoubleFree, which is where
    // the formatting it describes happens.
    // Both reporters THROW, so the diagnostic string and its buffers never
    // live in this frame.
    if (sawDoubleFree) {
        reportDoubleFree(ptr, freeCallSite, dfAllocSites, dfAllocBytes, dfFreeSites,
                         dfLastAllocSite, dfLastFreeSite, dfLastBytes);
    }
    if (!info) {
        reportNeverAllocated(ptr, freeCallSite);
    }
    return freedBytes;
}

// `fill-freed`: the pattern a freed block is filled with. As a pointer it is non-canonical
// on x86-64, so dereferencing a stale one faults rather than reading a recycled block.
constexpr int kFreedFill = 0xDD;

bool fillFreedOn() {
    static const bool on = [] {
        const bool want = kFillFreed.asBool();
        if (want && !allocTrackingOn())
            throw std::runtime_error("fill-freed needs track-allocs: only the tracker knows a freed block's size");
        return want;
    }();
    return on;
}

// `fill-freed` quarantine. A fill alone is not enough: the allocator writes its free-list
// link into a freed block's FIRST word (measured: word 0 read back a heap address while
// words 1-2 read the pattern), which is where a struct keeps its heap pointer, and it may
// hand the block out again before the stale read. So a filled block is held back, FIFO,
// until the quarantine passes its byte cap -- ASan's quarantine, MSVC's delayed free.
// The ring is allocated once, outside the lock: a free can run on a fiber stack, where a
// throw under a held lock strands it.
struct FreedQuarantine {
    struct Entry { void* ptr; size_t bytes; bool aligned; };
    static constexpr size_t kMaxBytes   = size_t(256) << 20;   // ASan's default quarantine
    static constexpr size_t kMaxEntries = size_t(1) << 20;
    std::vector<Entry> ring = std::vector<Entry>(kMaxEntries);
    size_t head = 0, count = 0, bytes = 0;
    std::mutex mtx;

    void hold(void* ptr, size_t n, bool aligned) {
        Entry evicted[8];
        size_t nEvicted = 0;
        {
            std::lock_guard<std::mutex> lock(mtx);
            while (count > 0 && nEvicted < 8 && (count == kMaxEntries || bytes + n > kMaxBytes)) {
                evicted[nEvicted++] = ring[head];
                bytes -= ring[head].bytes;
                head = (head + 1) % kMaxEntries;
                --count;
            }
            // A full ring always evicted at least one entry above, so there is room.
            ring[(head + count) % kMaxEntries] = {ptr, n, aligned};
            ++count;
            bytes += n;
        }
        for (size_t i = 0; i < nEvicted; ++i) phorm_heap_release(evicted[i].ptr, evicted[i].aligned);
    }
};

// Never destroyed: a free can still come while the process exits, after the statics' destructors,
// and LeakSanitizer finds the held blocks only through the ring.
FreedQuarantine& freedQuarantine() {
    static FreedQuarantine* const q = new FreedQuarantine;
    return *q;
}

// fill-freed's release of an already-untracked block of `bytes`.
void fillAndQuarantine(void* ptr, size_t bytes, bool aligned) {
    std::memset(ptr, kFreedFill, bytes);
    freedQuarantine().hold(ptr, bytes, aligned);
}

// Untracks `ptr` and releases it: under fill-freed, filled and quarantined; otherwise
// straight to the allocator.
void releaseTracked(void* ptr, void* freeCallSite, bool aligned) {
    const size_t bytes = trackFree(ptr, freeCallSite);
    if (bytes && fillFreedOn()) { fillAndQuarantine(ptr, bytes, aligned); return; }
    phorm_heap_release(ptr, aligned);
}

// The functions a site in JIT (or AOT image) code was called from, appended to `buf` as the
// interpreter's call chain spells its own (" <- caller" per frame), outward from the site's frame
// to the first frame that is not Phorm code: the host that entered it -- or, `throughHost`, past
// it, each native frame named by the platform's symbols or as module+offset (a destructor's
// caller is often the runtime: an actor's frame teardown drops its locals from C++). Nothing for
// a site outside Phorm code -- an interpreted site's name is already its whole chain.
static void appendCallerChain(void* site, char* buf, size_t bufSize, bool throughHost) {
    PhormJitFuncLookupFn jitLookup = phorm_get_jit_func_lookup();
    long long offset = 0;
    if (!jitLookup || !jitLookup(site, &offset)) return;
    void* frames[64];
    const int n = captureNativeStack(frames, static_cast<int>(std::size(frames)));
    int at = 0;
    while (at < n && frames[at] != site) ++at;
    size_t used = std::strlen(buf);
    if (at == n) {
        std::snprintf(buf + used, bufSize - used, " <- (the site is not on this thread's stack)");
        return;
    }
    for (int i = at + 1; i < n && used + 1 < bufSize; ++i) {
        // A return address can be the first byte after its function when the call is the last
        // instruction (a call to a noreturn function); one byte back is inside the call.
        void* inCall = static_cast<char*>(frames[i]) - 1;
        const char* caller = jitLookup(inCall, &offset);
        char native[256];
        if (!caller) {
            if (!throughHost) break;
            // The platform's symbols, falling back to module+offset: not the runtime's symbol list,
            // which names an address by the nearest registered symbol below it, whatever function
            // it is really in (a test's image read `phorm_set_jit_func_lookup+0x5fe`).
            formatSymbol(inCall, native, sizeof(native));
            caller = native;
        }
        const int w = std::snprintf(buf + used, bufSize - used, " <- %s", caller);
        if (w < 0) break;
        used = std::min(used + static_cast<size_t>(w), bufSize - 1);
    }
}

// A site with every caller on its stack, the native ones too: for a report whose site alone does
// not say who is at fault (a free of something never allocated, from a destructor).
static void formatSiteWithCallers(void* site, char* buf, size_t bufSize) {
    const char* name = resolveSiteName(site, buf, bufSize);
    if (!name) { formatSymbol(site, buf, bufSize); return; }
    if (name != buf) std::snprintf(buf, bufSize, "%s", name);
    appendCallerChain(site, buf, bufSize, true);
}

// The size guard's site, as the symbol it is in: resolved as an allocation's site is (JIT code,
// an interpreted instruction, a runtime symbol), else by dbghelp for native code. dbghelp alone
// named every Phorm site "? (0x...)": JIT code and interpreter instructions have no PDB symbol.
// A site in JIT code is followed by its callers, as an interpreted one is.
void formatSiteSymbol(void* site, char* buf, size_t bufSize) {
    const char* name = resolveSiteName(site, buf, bufSize);
    if (!name) { formatSymbol(site, buf, bufSize); return; }
    if (name != buf) std::snprintf(buf, bufSize, "%s", name);
    appendCallerChain(site, buf, bufSize, false);
}

// alloc-chain-site's records: its own mutex and maps, apart from the tracker's shards (whose
// locked regions stay O(1) and allocation-free); a debug instrument, off unless named.
static std::mutex g_chainMutex;
static std::unordered_map<void*, bool> g_chainSiteMatches;   // call site -> its name holds the text
static std::unordered_map<void*, std::string> g_allocChains; // live block -> its call chain
static thread_local bool t_inAllocChain = false;            // the hook's own allocations pass

static const std::string& allocChainText() {
    static const std::string text = kAllocChainSite.asStr();   // read after the flags are up
    return text;
}

static void noteAllocChain(void* ptr, void* callSite) {
    const std::string& want = allocChainText();
    if (want.empty() || t_inAllocChain) return;
    t_inAllocChain = true;
    std::lock_guard<std::mutex> held(g_chainMutex);
    auto it = g_chainSiteMatches.find(callSite);
    if (it == g_chainSiteMatches.end()) {
        char name[512];
        const char* site = formatSiteOrAddr(callSite, name, sizeof(name));
        it = g_chainSiteMatches.emplace(callSite, std::strstr(site, want.c_str()) != nullptr).first;
    }
    if (it->second) {
        char chain[2048];
        formatSiteSymbol(callSite, chain, sizeof(chain));
        g_allocChains[ptr] = chain;
    }
    t_inAllocChain = false;
}

static void forgetAllocChain(void* ptr) {
    if (allocChainText().empty() || t_inAllocChain) return;
    t_inAllocChain = true;
    {
        std::lock_guard<std::mutex> held(g_chainMutex);
        g_allocChains.erase(ptr);
    }
    t_inAllocChain = false;
}

// The chain alloc-chain-site kept for live block `ptr`, copied into `out`; null for none.
static const std::string* allocChainOf(void* ptr, std::string* out) {
    if (allocChainText().empty()) return nullptr;
    std::lock_guard<std::mutex> held(g_chainMutex);
    auto it = g_allocChains.find(ptr);
    if (it == g_allocChains.end()) return nullptr;
    *out = it->second;
    return out;
}

void liveTracked(int64_t* count, int64_t* bytes) {
    *count = g_alloc_total_count.load(std::memory_order_relaxed);
    *bytes = g_alloc_total_bytes.load(std::memory_order_relaxed);
}

const PhormAllocTracker kAllocTracker = {
    &allocTrackingOn, &trackAlloc, &trackFree, &releaseTracked, &fillFreedOn, &fillAndQuarantine, &formatSiteSymbol,
    &liveTracked,
};

// Installed before main (or, in a shared library, before any export runs): no allocation can
// precede it, since one made before would be freed through the tracker unrecorded.
const bool g_allocTrackerInstalled = (phorm_install_alloc_tracker(&kAllocTracker), true);

} // namespace

#endif // PHORM_TRACK_ALLOCS

extern "C" int64_t phorm_live_alloc_count() {
#ifdef PHORM_TRACK_ALLOCS
    return g_alloc_total_count.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}

extern "C" int64_t phorm_live_alloc_bytes() {
#ifdef PHORM_TRACK_ALLOCS
    return g_alloc_total_bytes.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}
// High-water mark of live bytes over the process lifetime. The metric for
// "how much did this ever need AT ONCE" -- over-allocation, growth factors,
// transient doubling during a realloc -- none of which the live or cumulative
// totals can reconstruct afterwards.
extern "C" int64_t phorm_alloc_peak_bytes() {
#ifdef PHORM_TRACK_ALLOCS
    return g_alloc_peak_bytes.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}

// Cumulative (monotonic) allocated bytes -- the byte analogue of
// phorm_alloc_cumulative_count. A before/after delta gives true bytes-per-
// iteration including transients that were freed again inside the window.
extern "C" int64_t phorm_alloc_cumulative_bytes() {
#ifdef PHORM_TRACK_ALLOCS
    return g_alloc_cumulative_bytes.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}

// Cumulative (monotonic, process-lifetime) allocation count -- every trackAlloc
// ever, including allocations already freed. A before/after delta over a hot
// loop yields true allocations-per-iteration, transients included. Returns 0
// when PHORM_TRACK_ALLOCS is not compiled in.
extern "C" int64_t phorm_alloc_cumulative_count() {
#ifdef PHORM_TRACK_ALLOCS
    return g_alloc_cumulative_count.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}

#if PHORM_LEAK_COMPILE_FILTER  // leak-filter (disabled): live totals excluding compile-origin allocations
extern "C" int64_t phorm_live_runtime_alloc_count() {
#ifdef PHORM_TRACK_ALLOCS
    return g_alloc_runtime_count.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}

extern "C" int64_t phorm_live_runtime_alloc_bytes() {
#ifdef PHORM_TRACK_ALLOCS
    return g_alloc_runtime_bytes.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}
#endif  // leak-filter

extern "C" int phorm_alloc_tracker_enabled() {
#ifdef PHORM_TRACK_ALLOCS
    // Must reflect BOTH gates. Callers (the [memleak] harness, conphorm's
    // per-test delta listener) use this to decide whether an alloc delta is
    // meaningful; reporting 1 while the runtime flag is off would turn every
    // such assertion into a false failure.
    return allocTrackingOn() ? 1 : 0;
#else
    return 0;
#endif
}

extern "C" void phorm_dump_allocs() {
    // With the tracker off nothing was recorded, and "live=0" would read as a clean run: a
    // leak check that turned it on through the environment, under a config file saying
    // track-allocs=0 (a config beats the environment), passed every leaking test so.
    if (!phorm_alloc_tracker_enabled()) {
        std::fprintf(stderr, "[ALLOC] not tracked: track-allocs is off, so this run says nothing about leaks\n");
        return;
    }
#ifdef PHORM_TRACK_ALLOCS
    // Group by call site so a single leaking site doesn't drown us in lines.
    // A pointer's LIVE allocs are the last `liveCount` entries of allocSites.
    // Pointer-recycling leaks remain visible here: a leaked alloc is never
    // matched by a free, so it stays in allocSites under either retention mode
    // (compact cancels against the MOST RECENT alloc, leaving the older leak).
    //
    // External entries (JIT code-cache pages via phorm_track_external_alloc)
    // are skipped: they are permanent by design, so counting them would fill
    // the leak report with false positives. This is the report's whole point —
    // flag ACTUAL leaks, nothing that is assumed to live until process exit.
    // Because they are hidden here, the live count/bytes are computed from the
    // walked (non-external) entries rather than the global counters, so the
    // summary line and the per-site breakdown always agree.
    //
    // forEach holds each shard lock in turn. Under the split-lock variant
    // we also take the per-entry mutex so a concurrent trackAlloc /
    // trackFree on the same ptr (which released shard already and is
    // working under AllocInfo::mtx) waits. Under shard-lock-only the
    // shard lock alone is sufficient. Weakly consistent either way — new
    // inserts into a not-yet-walked shard during this dump may or may
    // not be visible.
    // Fiber fault-window: under each entry's mtx do ONLY a
    // push_back of POD live-records into a pre-reserved flat buffer — no map
    // rehash, no formatting, and (thanks to the reserve) no reallocation. All
    // aggregation and formatting below run with NO tracker lock held, so a fault
    // there cannot strand info.mtx under Mechanism B. g_alloc_total_count is the
    // live-allocation count (an upper bound on the records we push); the slack
    // covers entries a concurrent alloc adds mid-walk (a rare over-reserve push
    // would grow once, still bounded and correct).
    struct LiveRec { void* block; void* site; size_t bytes; bool external; };
    std::vector<LiveRec> liveRecs;
    liveRecs.reserve(
        static_cast<size_t>(g_alloc_total_count.load(std::memory_order_relaxed)) + 16);
    g_alloc_map.forEach([&](void* ptr, AllocInfo& info) {
#ifdef PHORM_ALLOC_TRACKER_SPLIT
        std::lock_guard<std::mutex> lock(info.mtx);
#endif
        // External entries are COLLECTED, not skipped, and reported in their own
        // section below. Skipping them would make this report contradict the
        // verdict it exists to explain: conphorm's per-test leak check is computed
        // from the global counters, which INCLUDE externals, so a retained fiber
        // stack would print "[LEAK] ... +69632 bytes" directly above a dump
        // reading "live=0 allocations, 0 unique call sites".
        //
        // They stay a SEPARATE section rather than merged: a retained JIT code
        // page is normally by design, while a retained fiber stack is a leak, and
        // only the reader can tell which.
        if (info.liveCount <= 0) return;
        size_t live  = static_cast<size_t>(info.liveCount);
        size_t start = info.allocSites.size() - live;
        for (size_t i = start; i < info.allocSites.size(); ++i)
            liveRecs.push_back({ptr, info.allocSites[i], info.allocBytes[i], info.external});
    });

    // --- aggregate + format with no tracker lock held ---
    std::unordered_map<void*, std::pair<size_t, size_t>> bySite;
    std::unordered_map<void*, std::pair<size_t, size_t>> byExternalSite;
    long long liveCount = 0;
    long long liveBytes = 0;
    long long extCount  = 0;
    long long extBytes  = 0;
    // Live block pointers (the record's block IS the live allocation address) so
    // we can show a byte preview per leak -- for the common string/buffer leak the
    // content names the culprit outright. Capped so a large leak set doesn't
    // flood; the collected pointers stay valid because the tracker never erases.
    std::vector<std::pair<void*, size_t>> liveBlocks;
    constexpr size_t kMaxPreview = 64;
    for (const LiveRec& r : liveRecs) {
        if (r.external) {
            auto& e = byExternalSite[r.site];
            e.first  += 1;
            e.second += r.bytes;
            extCount += 1;
            extBytes += static_cast<long long>(r.bytes);
            // NO byte preview for an external block. A fiber stack's registered
            // base IS its guard page (PROT_NONE / PAGE_GUARD), so reading the
            // first bytes to preview them would fault -- in the leak reporter,
            // which is the last place that can afford to crash.
            continue;
        }
        auto& s = bySite[r.site];
        s.first  += 1;
        s.second += r.bytes;
        liveCount += 1;
        liveBytes += static_cast<long long>(r.bytes);
        if (liveBlocks.size() < kMaxPreview)
            liveBlocks.emplace_back(r.block, r.bytes);
    }
    // Report BOTH populations on the summary line. phorm_live_alloc_count() is
    // the sum of the two, so a reader (or a per-test delta) can reconcile this
    // report against that counter instead of finding them silently disagreeing.
    std::fprintf(stderr, "[ALLOC] live=%lld allocations, %lld bytes"
                         " (+%lld external, %lld bytes)\n",
        liveCount, liveBytes, extCount, extBytes);
    char siteBuf[256];
    auto printSites = [&](const std::unordered_map<void*, std::pair<size_t, size_t>>& sites) {
        for (auto& kv : sites) {
            const char* name = resolveSiteName(kv.first, siteBuf, sizeof(siteBuf));
            if (name) {
                std::fprintf(stderr, "  site=%p (%s) count=%zu bytes=%zu\n",
                    kv.first, name, kv.second.first, kv.second.second);
            } else {
                std::fprintf(stderr, "  site=%p count=%zu bytes=%zu\n",
                    kv.first, kv.second.first, kv.second.second);
            }
        }
    };
    std::fprintf(stderr, "[ALLOC] %zu unique call sites:\n", bySite.size());
    printSites(bySite);
    // Externally-tracked memory: registered with the tracker but allocated by
    // something else, so the tracker does not own its lifetime. A JIT code page
    // retained here is ordinary; a fiber stack retained here is a leak. Labelled
    // rather than judged, because this function cannot tell the two apart -- but
    // it must SHOW them, since the counter the leak verdict reads counts them.
    if (extCount > 0) {
        std::fprintf(stderr,
            "[ALLOC] external live=%lld allocations, %lld bytes"
            " -- JIT code pages (retained by design) and fiber stacks (pooled:"
            " a retained one IS a leak)\n", extCount, extBytes);
        std::fprintf(stderr, "[ALLOC] %zu unique external call sites:\n",
            byExternalSite.size());
        printSites(byExternalSite);
    }
    // Byte preview of each live block: for a leaked string/buffer the content
    // usually identifies the culprit directly. Printable ASCII verbatim, other
    // bytes as '.', capped at kMaxPreview bytes per block.
    if (!liveBlocks.empty()) {
        std::fprintf(stderr, "[ALLOC] live block previews:\n");
        for (auto& blk : liveBlocks) {
            size_t n = blk.second < kMaxPreview ? blk.second : kMaxPreview;
            std::fprintf(stderr, "  ptr=%p bytes=%zu \"", blk.first, blk.second);
            const unsigned char* b = static_cast<const unsigned char*>(blk.first);
            for (size_t i = 0; i < n; ++i)
                std::fputc((b[i] >= 0x20 && b[i] < 0x7f) ? b[i] : '.', stderr);
            std::fprintf(stderr, "%s\"\n", blk.second > n ? "..." : "");
            std::string chain;
            if (allocChainOf(blk.first, &chain)) std::fprintf(stderr, "    allocated at %s\n", chain.c_str());
        }
    }
    std::fflush(stderr);
#else
    std::fprintf(stderr, "[ALLOC] tracking not compiled in (rebuild with PHORM_TRACK_ALLOCS)\n");
#endif
}

// Range-lookup a (possibly mid-page) code pointer against the alloc tracker: given a
// pointer into a JIT code page, find the tracked page containing it and report whether
// it is currently live or freed. On a freed (stale) hit it prints the page plus the
// resolved alloc call-site (which compile produced it) AND the free call-site (which
// CodeCache::freeAll released it) -- turning "executing stale JIT code" into a named
// alloc/free pair. Returns 0=untracked, 1=live, 2=freed(stale). Diagnostic aid for
// JIT use-after-free; no-op returning 0 unless built with PHORM_TRACK_ALLOCS.
extern "C" int phorm_dbg_query_code_ptr(void* ptr) {
#ifdef PHORM_TRACK_ALLOCS
    if (!ptr) return 0;
    uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    int status = 0; void* base = nullptr; size_t sz = 0;
    void* allocSite = nullptr; void* freeSite = nullptr;
    g_alloc_map.forEach([&](void* key, AllocInfo& info) {
        if (status) return;                         // first containing page wins
        // Size of this address's current mapping. Under compact retention a
        // fully-freed pointer has no allocBytes left, so fall back to the
        // retained last-pair record -- which is exactly the freed-page case
        // this query exists to report.
        size_t s = !info.allocBytes.empty() ? info.allocBytes.back()
                                            : info.lastPairBytes;
        if (s == 0) return;
        uintptr_t b = reinterpret_cast<uintptr_t>(key);
        if (p >= b && p < b + s) {
            status = (info.liveCount > 0) ? 1 : 2;
            base = key; sz = s;
            allocSite = !info.allocSites.empty() ? info.allocSites.back()
                                                 : info.lastPairAllocSite;
            freeSite  = !info.freeSites.empty()  ? info.freeSites.back()
                                                 : info.lastPairFreeSite;
        }
    });
    if (status == 2) {
        char ab[256], fb[256];
        const char* an = allocSite ? resolveSiteName(allocSite, ab, sizeof(ab)) : nullptr;
        const char* fn = freeSite  ? resolveSiteName(freeSite,  fb, sizeof(fb)) : nullptr;
        std::fprintf(stderr,
            "[codeptr] STALE %p in FREED page [%p+%zu] alloc-site=%p(%s) free-site=%p(%s)\n",
            ptr, base, sz, allocSite, an ? an : "?", freeSite, fn ? fn : "?");
        std::fflush(stderr);
    }
    return status;
#else
    (void)ptr; return 0;
#endif
}

static const RuntimeSymbol kAllocTrackerSymbols[] = {
    PHORM_RUNTIME_SYMBOL(phorm_dump_allocs),
};
static RuntimeSymbolList s_allocTrackerSymbols(kAllocTrackerSymbols, std::size(kAllocTrackerSymbols));
