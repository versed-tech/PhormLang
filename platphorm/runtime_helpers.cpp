#include <platphorm/runtime_helpers.h>

#include <platphorm/actor_runtime.h>    // g_currentActorState: a panic on an actor kills only it
#include <platphorm/allocator.h>        // phorm_allocator_owns_region
#include <platphorm/comptime_debug.h>   // COMPTIME_LOG — freeze provenance barrier
#include <platphorm/heap.h>             // g_alloc_redirect: the freeze arena redirects the heap

#include <algorithm>
#include <iterator>   // std::size
#include <atomic>
#include <cerrno>     // phorm_sleep_us: nanosleep's EINTR
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>      // g_print_mutex: one print, one write
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#else
#include <sys/mman.h>   // mincore: the freeze barrier's mapped-address test
#include <time.h>
// `write(2, ...)` for the panic reporter, which cannot use the CRT: see phorm_panic.
#include <unistd.h>
#endif

#ifdef _MSC_VER
#include <intrin.h>
#endif

// ============================================================================
// Compile-origin leak filter -- DISABLED (kept behind #if 0 for a future where
// comptime runs on compile-pool workers). It tags every phorm_alloc made while a
// thread executes a compile-pool job (PhormCompileJobScope bumps g_in_compile_job)
// and maintains a second "runtime-only" live counter that excludes those, so a
// per-test leak check can ignore a worker's in-flight comptime allocation that the
// single process-global tracker would otherwise misattribute. Compiled out for zero
// overhead. To re-enable: set PHORM_LEAK_COMPILE_FILTER to 1 (runtime_helpers.h) --
// that flips every `#if PHORM_LEAK_COMPILE_FILTER  // leak-filter` block here, in
// runtime_helpers.h, and in work_stealing_pool.h at once -- then re-point the
// consumers (test_main LeakListener, requireRunsCleanNoLeak, test_memory_leaks) at
// the phorm_live_runtime_alloc_* getters. The store stays global either way, so
// cross-thread actor alloc/free pairs still reconcile.
// ============================================================================
#if PHORM_LEAK_COMPILE_FILTER  // leak-filter (disabled)
static thread_local int g_in_compile_job = 0;

PhormCompileJobScope::PhormCompileJobScope()  { ++g_in_compile_job; }
PhormCompileJobScope::~PhormCompileJobScope() { --g_in_compile_job; }
#endif

// This file's own helpers.
static const RuntimeSymbol kRuntimeHelperSymbols[] = {
    PHORM_RUNTIME_SYMBOL(phorm_memcpy),
    PHORM_RUNTIME_SYMBOL(phorm_memset),
    PHORM_RUNTIME_SYMBOL(phorm_memmove),
    PHORM_RUNTIME_SYMBOL(phorm_memcpy_charging),
    PHORM_RUNTIME_SYMBOL(phorm_memset_charging),
    PHORM_RUNTIME_SYMBOL(phorm_memmove_charging),
    PHORM_RUNTIME_SYMBOL(phorm_memcmp),
    PHORM_RUNTIME_SYMBOL(phorm_timer_start),
    PHORM_RUNTIME_SYMBOL(phorm_timer_elapsed_us),
    PHORM_RUNTIME_SYMBOL(phorm_timer_elapsed_ms),
    PHORM_RUNTIME_SYMBOL(phorm_timer_elapsed_s),
    PHORM_RUNTIME_SYMBOL(phorm_sleep_ms),
    PHORM_RUNTIME_SYMBOL(phorm_closure_create),
    PHORM_RUNTIME_SYMBOL(phorm_destroy_closure),
    PHORM_RUNTIME_SYMBOL(phorm_copy_closure),
    PHORM_RUNTIME_SYMBOL(phorm_set_autoflush),
    PHORM_RUNTIME_SYMBOL(phorm_print),
    PHORM_RUNTIME_SYMBOL(phorm_eprint),
    PHORM_RUNTIME_SYMBOL(phorm_panic),
    PHORM_RUNTIME_SYMBOL(phorm_print2),
    PHORM_RUNTIME_SYMBOL(phorm_enum_wrong_variant),
    PHORM_RUNTIME_SYMBOL(phorm_env_alloc),
    PHORM_RUNTIME_SYMBOL(phorm_trace_drop),
    PHORM_RUNTIME_SYMBOL(phorm_argc),
    PHORM_RUNTIME_SYMBOL(phorm_argv),
};
static RuntimeSymbolList s_runtimeHelperSymbols(kRuntimeHelperSymbols,
                                                std::size(kRuntimeHelperSymbols));

extern "C" void phorm_process_memory(size_t* rssKB, size_t* peakRssKB,
                                     size_t* privateKB) {
    *rssKB = 0;
    *peakRssKB = 0;
    *privateKB = 0;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(),
                             reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),
                             sizeof(pmc))) {
        *rssKB     = pmc.WorkingSetSize     / 1024;
        *peakRssKB = pmc.PeakWorkingSetSize / 1024;
        *privateKB = pmc.PrivateUsage       / 1024;
    }
#else
    // VmRSS / VmHWM are the working-set pair; RssAnon is anonymous resident
    // memory, the nearest Linux has to Windows' private commit.
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) { return; }
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        size_t kb = 0;
        if (std::sscanf(line, "VmRSS: %zu", &kb) == 1)   { *rssKB = kb; }
        if (std::sscanf(line, "VmHWM: %zu", &kb) == 1)   { *peakRssKB = kb; }
        if (std::sscanf(line, "RssAnon: %zu", &kb) == 1) { *privateKB = kb; }
    }
    std::fclose(f);
#endif
}

extern "C" void phorm_dump_private_regions(int topN) {
#ifdef _WIN32
    struct Block { uintptr_t base; size_t committed; size_t resident; bool heap; bool exec; };
    std::vector<HANDLE> heaps(256);
    DWORD heapCount = GetProcessHeaps(DWORD(heaps.size()), heaps.data());
    heaps.resize(heapCount < heaps.size() ? heapCount : heaps.size());
    // Heap region bases, so a block can be labelled as a heap segment. Busy
    // bytes against committed bytes per heap is the fragmentation reading.
    std::vector<uintptr_t> heapRegions;
    for (HANDLE h : heaps) {
        if (!HeapLock(h)) { continue; }
        size_t busy = 0, committed = 0, bigBusy = 0;
        // Busy bytes by exact block size: a retained object type shows up as
        // its sizeof, which names it where a total cannot.
        std::unordered_map<size_t, std::pair<size_t, size_t>> bySize;
        PROCESS_HEAP_ENTRY e{};
        while (HeapWalk(h, &e)) {
            if (e.wFlags & PROCESS_HEAP_REGION) {
                heapRegions.push_back(uintptr_t(e.lpData));
                committed += e.Region.dwCommittedSize;
            } else if (e.wFlags & PROCESS_HEAP_ENTRY_BUSY) {
                busy += e.cbData;
                if (e.cbData >= 512 * 1024) { bigBusy += e.cbData; }
                auto& s = bySize[e.cbData];
                ++s.first;
                s.second += e.cbData;
            }
        }
        HeapUnlock(h);
        std::fprintf(stderr, "[mem-regions] heap %p: busy=%zu MB (of which >=512KB blocks %zu MB), "
            "region commit=%zu MB\n", (void*)h, busy >> 20, bigBusy >> 20, committed >> 20);
        std::vector<std::pair<size_t, std::pair<size_t, size_t>>> sizes(bySize.begin(), bySize.end());
        std::sort(sizes.begin(), sizes.end(),
                  [](const auto& a, const auto& b) { return a.second.second > b.second.second; });
        for (size_t i = 0; i < 30 && i < sizes.size(); ++i) {
            std::fprintf(stderr, "[mem-regions]   size %zu: %zu blocks, %zu KB\n",
                sizes[i].first, sizes[i].second.first, sizes[i].second.second >> 10);
        }
    }
    std::vector<Block> blocks;
    uintptr_t addr = 0;
    MEMORY_BASIC_INFORMATION mbi{};
    while (VirtualQuery(reinterpret_cast<void*>(addr), &mbi, sizeof(mbi)) == sizeof(mbi)) {
        if (mbi.State == MEM_COMMIT && mbi.Type == MEM_PRIVATE) {
            uintptr_t base = uintptr_t(mbi.AllocationBase);
            if (blocks.empty() || blocks.back().base != base) {
                blocks.push_back(Block{base, 0, 0, false, false});
            }
            blocks.back().committed += mbi.RegionSize;
            if (mbi.Protect & (PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY))
                blocks.back().exec = true;
            size_t pages = mbi.RegionSize / 4096;
            std::vector<PSAPI_WORKING_SET_EX_INFORMATION> ws(pages);
            for (size_t i = 0; i < pages; ++i) {
                ws[i].VirtualAddress = reinterpret_cast<char*>(mbi.BaseAddress) + i * 4096;
            }
            if (pages && QueryWorkingSetEx(GetCurrentProcess(), ws.data(),
                                           DWORD(pages * sizeof(ws[0])))) {
                for (const auto& w : ws) {
                    if (w.VirtualAttributes.Valid) { blocks.back().resident += 4096; }
                }
            }
        }
        uintptr_t next = uintptr_t(mbi.BaseAddress) + mbi.RegionSize;
        if (next <= addr) { break; }
        addr = next;
    }
    auto isPhormHeap = [](uintptr_t base) {
        return phorm_allocator_owns_region(reinterpret_cast<const void*>(base));
    };
    size_t total = 0, totalRes = 0, heapCommit = 0, heapRes = 0, phCommit = 0, phRes = 0;
    for (Block& b : blocks) {
        for (HANDLE h : heaps) { if (uintptr_t(h) == b.base) { b.heap = true; } }
        for (uintptr_t r : heapRegions) {
            MEMORY_BASIC_INFORMATION rm{};
            if (VirtualQuery(reinterpret_cast<void*>(r), &rm, sizeof(rm)) == sizeof(rm)
                && uintptr_t(rm.AllocationBase) == b.base) { b.heap = true; }
        }
        total += b.committed;
        totalRes += b.resident;
        if (b.heap) { heapCommit += b.committed; heapRes += b.resident; }
        if (isPhormHeap(b.base)) { phCommit += b.committed; phRes += b.resident; }
    }
    std::sort(blocks.begin(), blocks.end(),
              [](const Block& a, const Block& b) { return a.committed > b.committed; });
    std::fprintf(stderr, "[mem-regions] private commit %zu MB in %zu allocations, resident %zu MB; "
        "heap segments %zu MB (resident %zu MB); phorm-heap %zu MB (resident %zu MB)\n",
        total >> 20, blocks.size(), totalRes >> 20, heapCommit >> 20, heapRes >> 20,
        phCommit >> 20, phRes >> 20);
    for (int i = 0; i < topN && size_t(i) < blocks.size(); ++i) {
        const Block& b = blocks[i];
        std::fprintf(stderr, "[mem-regions]   %p commit=%zu KB resident=%zu KB%s%s%s\n",
            (void*)b.base, b.committed >> 10, b.resident >> 10, b.heap ? " heap" : "",
            b.exec ? " exec" : "", isPhormHeap(b.base) ? " phorm-heap" : "");
    }
#else
    (void)topN;
#endif
}

extern "C" size_t phorm_process_peak_private_kb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(),
                             reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc)))
        return pmc.PeakPagefileUsage / 1024;
    return 0;
#else
    size_t rss = 0, peak = 0, priv = 0;
    phorm_process_memory(&rss, &peak, &priv);
    return peak;
#endif
}


// ============================================================================
// Comptime freeze arena (comptime value materialization)
// ============================================================================
//
// A compiler-owned chunked bump allocator. While active on a thread,
// the phorm_* allocation family routes here instead of the real heap.
// Chunks are std::malloc'd and never moved/freed until phorm_freeze_end,
// so every pointer handed back stays valid for the whole bounded
// capture run. Bookkeeping containers themselves use the real heap
// (only the phorm_* wrappers are redirected — no recursion).

// Is `p` an address the process has mapped? A pointer always is; an integer that happens to be
// stored pointer-width (an element count, a capacity) almost never is, which is what lets the
// barrier below tell a borrowed pointer from leaf data without knowing the store's type.
static bool addressIsMapped(const void* p) {
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION mbi{};
    return VirtualQuery(p, &mbi, sizeof(mbi)) == sizeof(mbi) && mbi.State == MEM_COMMIT;
#else
    const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    unsigned char resident = 0;
    void* base = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(p) & ~(page - 1));
    return mincore(base, 1, &resident) == 0;   // ENOMEM: not mapped
#endif
}

struct FreezeArena : PhormAllocRedirect {
    struct Rec { void* ptr; size_t size; };
    // Reloc kinds (symbolic (allocId,off) resolution deferred to
    // serialization; here we record/propagate by provenance only):
    //   1 = class-1: arena slot holds a pointer to an arena target
    //                (absolute `target`); rebased by image base at thaw.
    //   2 = class-2: arena slot holds a pointer into parent-IR rodata
    //                (`roff`); rebased by rodataBase at thaw (reuses
    //                the compiler's existing rodata rebase).
    struct Reloc { int kind; void* slot; void* target; size_t roff; };
    std::vector<void*>                chunks;     // owned blocks
    std::vector<Rec>                  recs;       // allocId == index
    std::unordered_map<void*, size_t> ptrToRec;   // ptr -> recs index
    std::vector<Reloc>                relocs;     // class-1 + class-2
    // class-3 (rejected): typed pointer stores whose target is neither
    // arena (owned) nor rodata (static) — a non-owned/borrowed/code
    // pointer that cannot cross the comptime→runtime boundary.
    std::vector<std::pair<void*,void*>> class3;   // (slot, val)
    const uint8_t*                    roBase = nullptr;  // parent rodata
    size_t                            roSize = 0;
    uint8_t*                          cur  = nullptr;  // bump cursor
    size_t                            left = 0;        // bytes left in chunk
    static constexpr size_t CHUNK = size_t(64) * 1024;
    // Nothing maps below 64KB (page-zero), so a stored value under it is
    // leaf data without asking. At or above it, a value that is neither
    // arena nor rodata is a borrowed pointer (class-3) only if it is a MAPPED
    // address: a >=64KB integer field -- an Array of 65536 elements has one
    // in its header -- is not one, and must not be rejected as a pointer.
    static constexpr uintptr_t PTR_FLOOR = 0x10000;

    void newChunk(size_t need) {
        size_t cap = need > CHUNK ? need : CHUNK;
        void* blk = malloc(cap);
        if (!blk) { std::fprintf(stderr, "freeze arena: OOM (%zu bytes)\n", cap); std::abort(); }
        chunks.push_back(blk);
        cur  = static_cast<uint8_t*>(blk);
        left = cap;
    }

    // Bump `size` bytes aligned to `align` (power of two). std::malloc
    // returns max_align'd chunk bases, sufficient for the <=16-byte
    // alignments the value model uses.
    //
    // ALWAYS zeroed, whichever allocator it stands in for: finalize() copies every allocation
    // verbatim into the image, so a byte the frozen value never writes (padding, an enum's
    // unused payload arm, a realloc'd tail) would carry whatever the chunk's malloc memory held
    // -- often a freed interpreter stack's 0xCC poison or a stale pointer -- into pmod RODATA,
    // different in every compile.
    void* bump(size_t size, size_t align) override {
        if (size  == 0) size  = 1;
        if (align == 0) align = 1;
        for (;;) {
            uintptr_t base    = reinterpret_cast<uintptr_t>(cur);
            uintptr_t aligned = (base + (align - 1)) & ~(uintptr_t(align) - 1);
            size_t    pad     = cur ? size_t(aligned - base) : 0;
            if (cur && pad + size <= left) { cur += pad; left -= pad; break; }
            newChunk(size + align);   // +align headroom for in-chunk alignment
        }
        void* p = cur;
        cur += size; left -= size;
        std::memset(p, 0, size);
        size_t id = recs.size();
        recs.push_back({ p, size });
        ptrToRec[p] = id;
        return p;
    }

    const Rec* find(void* p) const {
        auto it = ptrToRec.find(p);
        return it == ptrToRec.end() ? nullptr : &recs[it->second];
    }

    // A block bump made is never 0 bytes (bump asks for at least 1), so 0 means not ours.
    size_t blockSize(void* p) override {
        const Rec* r = find(p);
        return r ? r->size : 0;
    }

    // Is absolute address `p` inside any arena allocation [ptr,ptr+size)?
    // Interior addresses (base+fieldOffset) must match, so this is a
    // range scan, not the exact-base ptrToRec lookup. Linear over recs —
    // the capture run is bounded; revisit only if profiling says so.
    bool contains(const void* p) const {
        auto a = reinterpret_cast<uintptr_t>(p);
        for (const Rec& r : recs) {
            auto b = reinterpret_cast<uintptr_t>(r.ptr);
            if (a >= b && a < b + r.size) return true;
        }
        return false;
    }

    bool inRodata(const void* p) const {
        if (!roBase) return false;
        auto a = reinterpret_cast<uintptr_t>(p);
        auto b = reinterpret_cast<uintptr_t>(roBase);
        return a >= b && a < b + roSize;
    }

    // Provenance barrier: a typed pointer-width store of `val` into
    // `dst`. Pointer-ness comes from the observed typed store, never a
    // bit pattern. The slot must be in the arena (part of the frozen
    // image); the target is classified by where it points.
    void noteStore(void* dst, void* val) {
        if (!contains(dst)) return;                  // slot not in image
        if (contains(val)) {                         // class-1: arena
            relocs.push_back({ 1, dst, val, 0 });
            COMPTIME_LOG("reloc[class1] slot=0x%llx -> target=0x%llx (#%zu)\n",
                         (unsigned long long)reinterpret_cast<uintptr_t>(dst),
                         (unsigned long long)reinterpret_cast<uintptr_t>(val),
                         relocs.size());
            return;
        }
        if (inRodata(val)) {                          // class-2: rodata (2B)
            size_t off = reinterpret_cast<uintptr_t>(val) -
                         reinterpret_cast<uintptr_t>(roBase);
            relocs.push_back({ 2, dst, nullptr, off });
            COMPTIME_LOG("reloc[class2] slot=0x%llx -> rodata+0x%zx (#%zu)\n",
                         (unsigned long long)reinterpret_cast<uintptr_t>(dst),
                         off, relocs.size());
            return;
        }
        if (reinterpret_cast<uintptr_t>(val) >= PTR_FLOOR && addressIsMapped(val)) {  // class-3: 3B
            class3.push_back({ dst, val });
            COMPTIME_LOG("reloc[class3-REJECT] slot=0x%llx val=0x%llx "
                         "(non-owned/borrowed/code pointer)\n",
                         (unsigned long long)reinterpret_cast<uintptr_t>(dst),
                         (unsigned long long)reinterpret_cast<uintptr_t>(val));
            return;
        }
        // Under PTR_FLOOR, null, or an unmapped value: not a pointer -- leaf
        // data, frozen verbatim, no reloc, no error.
    }

    // memcpy/memmove propagation: a bulk copy relocates bytes, it does
    // not create pointers. If the source range is arena, every recorded
    // reloc whose slot lies in [src,src+n) is reproduced at the shifted
    // destination slot (same target) — pure offset math, no value scan.
    // A non-arena source is leaf data: frozen verbatim, nothing to do
    // (no taint validator — see the design doc).
    void noteCopy(void* dst, const void* src, size_t n) {
        auto s = reinterpret_cast<uintptr_t>(src);
        auto d = reinterpret_cast<uintptr_t>(dst);
        if (!contains(src)) return;             // leaf data — verbatim
        size_t base = relocs.size();            // don't re-scan new ones
        for (size_t i = 0; i < base; ++i) {
            auto sl = reinterpret_cast<uintptr_t>(relocs[i].slot);
            if (sl >= s && sl + sizeof(void*) <= s + n) {
                Reloc r = relocs[i];            // same kind/target/roff
                r.slot  = reinterpret_cast<void*>(d + (sl - s));
                relocs.push_back(r);
                COMPTIME_LOG("reloc[class%d,propagated] slot=0x%llx (#%zu)\n",
                             r.kind, (unsigned long long)(d + (sl - s)),
                             relocs.size());
            }
        }
    }

    // ---- Serialize the arena into one linear image + a
    // symbolic relocation table (resolved to image offsets). ----
    struct REnt { int kind; size_t slotOff; size_t targetOff; };
    std::vector<size_t>  allocOff;   // linear image offset per allocId
    std::vector<uint8_t> image;      // contiguous frozen bytes
    std::vector<REnt>    rtable;     // resolved relocs (image offsets)
    bool                 finalized = false;

    // Absolute address -> (allocId, offset within that allocation), or
    // false if not in any arena allocation.
    bool resolve(const void* p, size_t& id, size_t& off) const {
        auto a = reinterpret_cast<uintptr_t>(p);
        for (size_t i = 0; i < recs.size(); ++i) {
            auto b = reinterpret_cast<uintptr_t>(recs[i].ptr);
            if (a >= b && a < b + recs[i].size) { id = i; off = a - b; return true; }
        }
        return false;
    }

    // Lay allocations out in allocId order (root = allocId 0 → image
    // offset 0), 16-aligned, copy each allocation's bytes into its
    // linear slot, and resolve every reloc's absolute slot/target to
    // image offsets (class-1) or leave the rodata offset as-is
    // (class-2). Idempotent.
    void finalize() {
        if (finalized) return;
        allocOff.assign(recs.size(), 0);
        size_t pos = 0;
        for (size_t i = 0; i < recs.size(); ++i) {
            allocOff[i] = pos;
            pos += (recs[i].size + 15) & ~size_t(15);
        }
        image.assign(pos, 0);
        for (size_t i = 0; i < recs.size(); ++i)
            std::memcpy(image.data() + allocOff[i], recs[i].ptr, recs[i].size);
        rtable.clear();
        for (const Reloc& r : relocs) {
            size_t sid, soff;
            if (!resolve(r.slot, sid, soff)) continue;   // slot must be in image
            size_t simg = allocOff[sid] + soff;
            if (r.kind == 1) {
                size_t tid, toff;
                if (!resolve(r.target, tid, toff)) continue;
                rtable.push_back({ 1, simg, allocOff[tid] + toff });
            } else if (r.kind == 2) {
                rtable.push_back({ 2, simg, r.roff });
            }
        }
        // A relocated slot still holds the ARENA address it was copied with, so the image --
        // and the pmod RODATA it lands in -- would depend on the compiler's heap layout.
        // __phorm_thaw overwrites every
        // such slot at startup, so its content never matters at run time; write the relocation
        // itself instead (target offset, top bit set for a rodata target). The image is then a
        // pure function of the frozen value, and the content-dedup rodata applies to it stays
        // sound: equal bytes mean an equal pointer graph.
        for (const REnt& e : rtable) {
            const uint64_t enc = static_cast<uint64_t>(e.targetOff)
                               | (e.kind == 2 ? (uint64_t(1) << 63) : 0);
            std::memcpy(image.data() + e.slotOff, &enc, sizeof(enc));
        }
        finalized = true;
    }

    void destroy() {
        for (void* c : chunks) free(c);
        chunks.clear(); recs.clear(); ptrToRec.clear(); relocs.clear();
        class3.clear(); roBase = nullptr; roSize = 0;
        allocOff.clear(); image.clear(); rtable.clear(); finalized = false;
        cur = nullptr; left = 0;
    }
};

// The thread's active arena, or null. The heap's redirect pointer (heap.h) IS the arena's
// state -- one thread_local serves as the heap's redirect flag and this file's handle -- and
// nothing but phorm_freeze_begin installs a redirect, so the cast is exact.
FreezeArena* activeFreezeArena() { return static_cast<FreezeArena*>(g_alloc_redirect); }

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4297) // intentional invariant-violation throw (extern "C" nothrow)
#endif
extern "C" void phorm_freeze_begin() {
    if (g_alloc_redirect)
        throw std::runtime_error("phorm_freeze_begin: freeze arena already "
                                 "active on this thread (nesting unsupported)");
    g_alloc_redirect = new FreezeArena();
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

extern "C" void phorm_freeze_end() {
    FreezeArena* a = activeFreezeArena();
    if (!a) return;
    g_alloc_redirect = nullptr;   // clear first so destroy()'s frees are real
    size_t c1 = 0, c2 = 0;
    for (const auto& r : a->relocs) { if (r.kind == 1) ++c1; else if (r.kind == 2) ++c2; }
    COMPTIME_LOG("freeze-end: %zu allocs, %zu relocs (class1=%zu class2=%zu), "
                 "%zu class3-reject\n",
                 a->recs.size(), a->relocs.size(), c1, c2, a->class3.size());
    // Verification dump: the serialized linear image + resolved
    // reloc table.
    if (a->finalized) {
        COMPTIME_LOG("freeze-image: %zu bytes, root@0x0, %zu reloc-table entries\n",
                     a->image.size(), a->rtable.size());
        for (size_t i = 0; i < a->rtable.size(); ++i) {
            const auto& e = a->rtable[i];
            COMPTIME_LOG("  rtable[%zu] class%d image+0x%zx -> %s0x%zx\n",
                         i, e.kind, e.slotOff,
                         e.kind == 2 ? "rodata+" : "image+", e.targetOff);
        }
        // Which allocation each image byte came from, and the bytes themselves: two compiles'
        // logs diff row by row, and a differing row names its allocation.
        for (size_t i = 0; i < a->recs.size(); ++i)
            COMPTIME_LOG("  alloc[%zu] image+0x%zx size %zu\n", i, a->allocOff[i], a->recs[i].size);
        for (size_t row = 0; row < a->image.size(); row += 32) {
            char hex[32 * 2 + 1];
            size_t n = a->image.size() - row < 32 ? a->image.size() - row : 32;
            for (size_t k = 0; k < n; ++k)
                std::snprintf(hex + 2 * k, 3, "%02x", a->image[row + k]);
            hex[2 * n] = 0;
            COMPTIME_LOG("  image+0x%05zx %s\n", row, hex);
        }
    }
    a->destroy();
    delete a;
}

extern "C" int phorm_freeze_active() { return activeFreezeArena() ? 1 : 0; }

extern "C" size_t phorm_freeze_reloc_count() {
    return activeFreezeArena() ? activeFreezeArena()->relocs.size() : 0;
}

// Serialize the arena into one linear image + resolved reloc
// table. Call after the capture run, before phorm_freeze_end. The
// image/table stay valid until phorm_freeze_end.
extern "C" void phorm_freeze_finalize() {
    if (activeFreezeArena()) activeFreezeArena()->finalize();
}
extern "C" size_t phorm_freeze_image_size() {
    return activeFreezeArena() ? activeFreezeArena()->image.size() : 0;
}
extern "C" const void* phorm_freeze_image_data() {
    return activeFreezeArena() ? activeFreezeArena()->image.data() : nullptr;
}
// Image offset of the value root (allocId 0 = the caller's
// phorm_alloc(sizeof(T)) under freeze → laid out first → 0).
extern "C" size_t phorm_freeze_root_offset() {
    return (activeFreezeArena() && !activeFreezeArena()->allocOff.empty())
               ? activeFreezeArena()->allocOff[0] : 0;
}
extern "C" size_t phorm_freeze_reloc_table_count() {
    return activeFreezeArena() ? activeFreezeArena()->rtable.size() : 0;
}
// Returns the reloc kind (1=image-internal, 2=parent-rodata) and fills
// the image slot offset + target (image offset for class-1, rodata
// offset for class-2). -1 if out of range / inactive.
extern "C" int phorm_freeze_reloc_entry(size_t i, size_t* slotOff, size_t* targetOff) {
    if (!activeFreezeArena() || i >= activeFreezeArena()->rtable.size()) return -1;
    const auto& e = activeFreezeArena()->rtable[i];
    if (slotOff)   *slotOff   = e.slotOff;
    if (targetOff) *targetOff = e.targetOff;
    return e.kind;
}

// Parent-IR rodata range, set by the caller after phorm_freeze_begin so
// the barrier can classify a stored pointer into rodata as class-2 (2B).
extern "C" void phorm_freeze_set_rodata(const void* base, size_t size) {
    if (activeFreezeArena()) {
        activeFreezeArena()->roBase = static_cast<const uint8_t*>(base);
        activeFreezeArena()->roSize = size;
    }
}

// 3B: returns a diagnostic string (into a thread_local buffer that
// outlives phorm_freeze_end) iff the freeze run observed a typed store
// of a non-owned/borrowed/code pointer — i.e. the value is not
// RAII-sound / not fully owned and cannot cross the comptime→runtime
// boundary. nullptr when clean. Query before phorm_freeze_end.
extern "C" const char* phorm_freeze_error() {
    static thread_local std::string msg;
    if (!activeFreezeArena() || activeFreezeArena()->class3.empty()) return nullptr;
    auto& c3 = activeFreezeArena()->class3;
    char buf[320];
    std::snprintf(buf, sizeof(buf),
        "#run value holds a non-owned/borrowed/code pointer (%zu site%s) — "
        "not RAII-sound / not freezable (e.g. a raw pointer into comptime "
        "heap/stack, a closure, or a function pointer). Use owning types "
        "(string/Array/struct) so the value is fully owned.",
        c3.size(), c3.size() == 1 ? "" : "s");
    msg = buf;
    return msg.c_str();
}

// Provenance barrier entry points — called from the interpreter store
// path (MOV_MR, sz==8) and the memcpy/memmove intrinsics, only while a
// freeze arena is active on this thread. No-ops when inactive.
extern "C" void phorm_freeze_note_store(void* dst, void* val) {
    if (activeFreezeArena()) [[unlikely]] activeFreezeArena()->noteStore(dst, val);
}

extern "C" void phorm_freeze_note_copy(void* dst, const void* src, size_t n) {
    if (activeFreezeArena()) [[unlikely]] activeFreezeArena()->noteCopy(dst, src, n);
}

// Stack headroom below the caller's frame. See runtime_helpers.h for why the
// compiler's recursion guards measure bytes instead of counting depth.
// MSVC lacks __has_feature; the 0-returning fallback keeps the probe below a
// well-formed preprocessor expression. Clang defines it as a builtin, so the
// #ifndef leaves it alone there. (clang does NOT define __SANITIZE_ADDRESS__ --
// measured on clang 21 -- so both probes are needed.)
#ifndef __has_feature
#  define __has_feature(x) 0
#endif

extern "C" size_t phorm_stack_headroom(void) {
#if defined(__SANITIZE_ADDRESS__) || __has_feature(address_sanitizer)
    // UNMEASURABLE under ASan, so report "plenty" and let every caller's guard
    // become a no-op -- the same answer the unknown-platform branch gives, for
    // the same reason.
    //
    // ASan's detect_stack_use_after_return (on by default) allocates locals on a
    // HEAP "fake stack", so the address of a local is nowhere near the thread's
    // real stack and `sp - low` below is arithmetic on unrelated pointers. It
    // would come out as no-headroom, and the parser's recursion guard would
    // reject an ordinary declaration as "expression nesting too deep".
    //
    // Turning the fake stack off would also "fix" it, by giving up a real bug
    // class to keep a guard that only exists to convert a stack overflow into a
    // tidy message. Under ASan that trade is backwards: a genuine overflow gets
    // reported as stack-overflow with a stack trace, which is strictly better
    // than the message this guard would have printed.
    return SIZE_MAX;
#elif defined(_WIN32)
    // GetCurrentThreadStackLimits reports the RESERVED range, so this is the
    // real distance to the guard page and not merely to the committed portion.
    ULONG_PTR low = 0, high = 0;
    GetCurrentThreadStackLimits(&low, &high);
    if (low == 0) return SIZE_MAX;
    // `&low` is a local, so its address is within a hair of the current SP --
    // close enough for a guard whose threshold is measured in hundreds of KB.
    const uintptr_t sp = reinterpret_cast<uintptr_t>(&low);
    if (sp <= static_cast<uintptr_t>(low)) return 0;
    return static_cast<size_t>(sp - static_cast<uintptr_t>(low));
#elif defined(__linux__)
    // Read once per thread: a thread's stack range does not change, and for the main thread
    // glibc's pthread_getattr_np parses /proc/self/maps on every call. The recursion guards ask
    // at every level, which made a cold serial std+ast compile spend ~2.5 s of its 3.7 s in the
    // kernel formatting that file (2026-12-08).
    static thread_local uintptr_t t_low = 0;      // the stack's low end, once read
    static thread_local bool t_unknown = false;   // pthread could not say
    if (t_low == 0 && !t_unknown) {
        pthread_attr_t attr;
        void*  base = nullptr;
        size_t size = 0;
        if (pthread_getattr_np(pthread_self(), &attr) != 0) {
            t_unknown = true;
        } else {
            const int rc = pthread_attr_getstack(&attr, &base, &size);
            pthread_attr_destroy(&attr);
            if (rc != 0 || base == nullptr) t_unknown = true;
            else t_low = reinterpret_cast<uintptr_t>(base);
        }
    }
    if (t_unknown) return SIZE_MAX;
    const uintptr_t sp = reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
    if (sp <= t_low) return 0;
    return static_cast<size_t>(sp - t_low);
#else
    // Unknown platform: report "plenty" so every guard is a no-op rather than a
    // false positive that would reject valid programs.
    return SIZE_MAX;
#endif
}

// Bulk memory traffic is charged HERE rather than by the loop-body cost,
// because `n` is a runtime argument: a 256KB copy and a 16-byte copy are the
// same instruction to every static model. Without this an actor looping on a
// 256KB memcpy would hold its worker for 86us per quantum while other actors
// get ~1us.
//
// Which copy charges is chosen by the BUILD, not tested at run time: the pipeline
// (chargeRuntimeCopies, ahead of register allocation) retargets the copies of actor code (an actor body, a function an actor reaches, a charging
// build's version) to the _charging forms, and plain code calls the plain ones, which never
// look for an actor -- so a program with no actors pays no actor test on any copy. A charging
// form bumps the budget but never yields: the next preemption check at a loop head does that,
// at a point the compiler already proved safe.
//
// NOTE these are not the small-copy path. Aggregate copies go through
// classifyCopyTier / emitInlineCopy and are emitted inline; what reaches here
// is an explicit memcpy() call or a copy too large to inline.
// Declared here, unguarded, because the callers below are unguarded. The other
// declaration of this lives in the `#ifdef PHORM_TRACK_ALLOCS` block near the
// top of the file, which is default-ON in Windows Release and OFF on the Linux
// gate build -- so relying on it compiles on MSVC and breaks clang.
extern "C" void phorm_actor_bump_bytes(size_t);

extern "C" void* phorm_memcpy(void* dst, const void* src, size_t n) {
    return std::memcpy(dst, src, n);
}

extern "C" void* phorm_memset(void* dst, int val, size_t n) {
    return std::memset(dst, val, n);
}

extern "C" void phorm_memmove(void* dst, const void* src, size_t n) {
    std::memmove(dst, src, n);
}

extern "C" void* phorm_memcpy_charging(void* dst, const void* src, size_t n) {
    phorm_actor_bump_bytes(n);
    return std::memcpy(dst, src, n);
}

extern "C" void* phorm_memset_charging(void* dst, int val, size_t n) {
    phorm_actor_bump_bytes(n);
    return std::memset(dst, val, n);
}

extern "C" void phorm_memmove_charging(void* dst, const void* src, size_t n) {
    phorm_actor_bump_bytes(n);
    std::memmove(dst, src, n);
}

extern "C" int phorm_memcmp(const void* a, const void* b, size_t n) {
    return std::memcmp(a, b, n);
}

// ============================================================================
// Timer Operations
// ============================================================================

#ifdef _WIN32

static LARGE_INTEGER g_timerFrequency = {};
static bool g_timerInitialized = false;

static void initTimer() {
    if (!g_timerInitialized) {
        QueryPerformanceFrequency(&g_timerFrequency);
        g_timerInitialized = true;
    }
}

static int64_t getTimerValue() {
    initTimer();
    LARGE_INTEGER counter;
    QueryPerformanceCounter(&counter);
    return counter.QuadPart;
}

static double timerTicksToSeconds(int64_t ticks) {
    initTimer();
    return static_cast<double>(ticks) / static_cast<double>(g_timerFrequency.QuadPart);
}

#else

static int64_t getTimerValue() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + static_cast<int64_t>(ts.tv_nsec);
}

static double timerTicksToSeconds(int64_t ticks) {
    return static_cast<double>(ticks) / 1000000000.0;
}

#endif

extern "C" int64_t phorm_timer_start() {
    return getTimerValue();
}

// User-side profile module hooks: phorm_actor_profile_get /
// phorm_actor_profile_set live in actor_state.cpp where the
// ActorState definition is in scope. Forward-declared in
// runtime_helpers.h so the REG() table below picks them up.

extern "C" double phorm_timer_elapsed_us(int64_t start) {
    int64_t now = getTimerValue();
    return timerTicksToSeconds(now - start) * 1000000.0;
}

extern "C" double phorm_timer_elapsed_ms(int64_t start) {
    int64_t now = getTimerValue();
    return timerTicksToSeconds(now - start) * 1000.0;
}

extern "C" double phorm_timer_elapsed_s(int64_t start) {
    int64_t now = getTimerValue();
    return timerTicksToSeconds(now - start);
}

extern "C" void phorm_sleep_ms(int64_t ms) {
    if (ms <= 0) return;
    phorm_sleep_us(ms * 1000);
}

#ifdef _WIN32
// The calling thread's high-resolution waitable timer, made on its first sleep and closed
// at thread exit.
struct ThreadSleepTimer {
    HANDLE handle = nullptr;
    ~ThreadSleepTimer() { if (handle) CloseHandle(handle); }
};
#endif

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4297) // a sleep that cannot be timed precisely fails loudly (extern "C" nothrow)
#endif
extern "C" void phorm_sleep_us(int64_t us) {
    if (us <= 0) return;
#ifdef _WIN32
    // A high-resolution waitable timer (Windows 10 1803+): ~100 us precision per thread,
    // without raising the global timer period (timeBeginPeriod). Plain Sleep and
    // std::this_thread::sleep_for round up to the timer tick, ~15.6 ms by default, so there
    // is no fallback to them: a sleep 75x too long is a wrong answer, not a slow one.
    static thread_local ThreadSleepTimer t_timer;
    if (!t_timer.handle) {
        t_timer.handle = CreateWaitableTimerExW(
            nullptr, nullptr,
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION | CREATE_WAITABLE_TIMER_MANUAL_RESET,
            TIMER_ALL_ACCESS);
        if (!t_timer.handle) {
            throw std::runtime_error("phorm_sleep_us: CreateWaitableTimerExW (high resolution) failed, error "
                                     + std::to_string(GetLastError()));
        }
    }
    LARGE_INTEGER due;
    due.QuadPart = -(us * 10LL);   // negative = relative, in 100 ns units
    if (!SetWaitableTimer(t_timer.handle, &due, 0, nullptr, nullptr, FALSE)) {
        throw std::runtime_error("phorm_sleep_us: SetWaitableTimer failed, error "
                                 + std::to_string(GetLastError()));
    }
    if (WaitForSingleObject(t_timer.handle, INFINITE) != WAIT_OBJECT_0) {
        throw std::runtime_error("phorm_sleep_us: WaitForSingleObject failed, error "
                                 + std::to_string(GetLastError()));
    }
#else
    struct timespec ts;
    ts.tv_sec = static_cast<time_t>(us / 1000000);
    ts.tv_nsec = static_cast<long>((us % 1000000) * 1000);
    // A signal ends the sleep early with the remainder in ts: sleep the rest.
    while (nanosleep(&ts, &ts) != 0) {
        if (errno != EINTR) {
            throw std::runtime_error(std::string("phorm_sleep_us: nanosleep failed: ") + std::strerror(errno));
        }
    }
#endif
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

// ============================================================================
// Program arguments (argv) -- backs the __argc / __argv intrinsics that
// os::args() wraps. Set once by the runtime (phorm_set_program_args) before
// init/main, so a module's #on_entry hook (which runs in __phorm_init, ahead of
// main) can read them too. The strings are owned here; __argv hands back stable
// pointers into them.
// ============================================================================
static std::vector<std::string> g_phorm_program_args;

extern "C" void phorm_set_program_args(int argc, const char* const* argv) {
    g_phorm_program_args.assign(argv, argv + argc);
}

extern "C" int64_t phorm_argc() {
    return static_cast<int64_t>(g_phorm_program_args.size());
}

extern "C" char* phorm_argv(int64_t i) {
    if (i < 0 || static_cast<size_t>(i) >= g_phorm_program_args.size()) {
        return nullptr;
    }
    return const_cast<char*>(g_phorm_program_args[static_cast<size_t>(i)].c_str());
}

// Hash operations live in scripts/modules/hash.phorm (splitmix64), not here. A
// bare golden-ratio multiply (Fibonacci hashing) is only correct if the consumer
// reads the HIGH bits; umap masks the LOW ones, where a product carries no
// information about the high input bits.

// ============================================================================
// Closure Create
// ============================================================================

// Closure create with owning-capture support. The env drop/copy fn
// pointers are generated per closure literal by IRGen and describe how
// the env's needsCleanup slots should be cloned and destroyed. They may
// be null when the env holds only primitive captures (no per-slot
// cleanup needed) — phorm_destroy_closure / phorm_copy_closure fall
// back to a flat free / memcpy path in that case.
extern "C" int64_t phorm_closure_create(int64_t funcAddr, int64_t envPtr, int64_t envSize,
                                         int64_t envDropFn, int64_t envCopyFn) {
    int64_t closurePtr = reinterpret_cast<int64_t>(phorm_alloc(CLOSURE_SIZE));
    int64_t* closureData = reinterpret_cast<int64_t*>(closurePtr);
    closureData[0] = funcAddr;
    closureData[1] = envPtr;
    closureData[2] = envSize;
    closureData[3] = envDropFn;
    closureData[4] = envCopyFn;
    return closurePtr;
}

// ============================================================================
// RAII Cleanup
// ============================================================================

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4297) // intentional invariant-violation throw from the two
                               // JIT-dispatch closure helpers below (extern "C" nothrow)
#endif
extern "C" void phorm_destroy_closure(int64_t selfAddr) {
    if (selfAddr == 0) return;
    int64_t closurePtr = *reinterpret_cast<int64_t*>(selfAddr);
    if (closurePtr == 0) return;
#ifdef PHORM_TRACK_ALLOCS
    AllocSourceHintGuard hg(getCallSite());
#endif
    int64_t* closureData = reinterpret_cast<int64_t*>(closurePtr);
    phorm_run_env_drop(closureData[1], closureData[3], "phorm_destroy_closure");
    phorm_free(reinterpret_cast<void*>(closurePtr));
}

extern "C" void phorm_run_drop_fn(void* addr, int64_t dropFn, const char* who) {
    if (dropFn == 0) return;
    // A funcId, dispatched through the shared table -- ONE path, because a JIT-off run
    // publishes that table as trampolines into the interpreter. No entry is a broken
    // invariant: what it owns would be freed without being dropped.
    void* native = phorm_jit_dispatch_entry(static_cast<uint32_t>(dropFn));
    if (!native) {
        // Throwing (rather than aborting) lets the interpreter's per-instruction
        // try/catch surface this as a test failure in conphorm instead of crashing the
        // whole process. Matches PHORM_TRACK_ALLOCS' double-free diagnostic path.
        char msg[160];
        std::snprintf(msg, sizeof(msg), "%s: no dispatch entry for drop fn (funcId=%llu)",
                      who, (unsigned long long)dropFn);
        throw std::runtime_error(msg);
    }
    using DropFn = void (*)(void*);
    reinterpret_cast<DropFn>(native)(addr);
}

extern "C" void phorm_run_env_drop(int64_t envPtr, int64_t envDropFn, const char* who) {
    if (envPtr == 0) return;
    phorm_run_drop_fn(reinterpret_cast<void*>(envPtr), envDropFn, who);
    // phorm_free (not std::free) so PHORM_TRACK_ALLOCS sees the matching release for
    // the phorm_malloc behind every env allocation.
    phorm_free(reinterpret_cast<void*>(envPtr));
}

extern "C" void phorm_drop_unreceived_message(int64_t value, int64_t dropFn, bool boxed, const char* who) {
    if (boxed) {
        phorm_run_env_drop(value, dropFn, who);
    } else {
        int64_t word = value;
        phorm_run_drop_fn(&word, dropFn, who);
    }
}

// New-form copy ctor: `function closure(closure* src) -> closure`. Takes
// a pointer to the source closure handle (8-byte heap pointer) and
// returns the new closure handle by value (in RAX under MSVC ABI), so
// emitCtorToAddr's small-type path stores it correctly.
extern "C" int64_t phorm_copy_closure(int64_t srcAddr) {
    if (srcAddr == 0) return 0;
    int64_t srcClosurePtr = *reinterpret_cast<int64_t*>(srcAddr);
    if (srcClosurePtr == 0) return 0;
#ifdef PHORM_TRACK_ALLOCS
    AllocSourceHintGuard hg(getCallSite());
#endif
    int64_t* srcData = reinterpret_cast<int64_t*>(srcClosurePtr);
    int64_t funcPtr   = srcData[0];
    int64_t srcEnvPtr = srcData[1];
    int64_t envSize   = srcData[2];
    int64_t envDropFn = srcData[3];
    int64_t envCopyFn = srcData[4];

    // Allocate new closure struct via phorm_alloc (zero-inits, tracked).
    void* newClosure = phorm_alloc(CLOSURE_SIZE);
    int64_t* destData = reinterpret_cast<int64_t*>(newClosure);
    destData[0] = funcPtr;
    destData[2] = envSize;
    destData[3] = envDropFn;
    destData[4] = envCopyFn;

    // Duplicate the env buffer. Two paths:
    //  - Owning captures present (envCopyFn set): dispatch the per-
    //    literal generated copy fn, which allocates a fresh env,
    //    memcpy's the primitive slots, and calls the right copy ctor
    //    for each owning slot. Returns the new envPtr.
    //  - Pure primitives: flat phorm_malloc + memcpy is sufficient.
    //
    // Dispatch mirrors phorm_destroy_closure: one path through the shared table,
    // throw if the entry does not resolve.
    if (srcEnvPtr != 0 && envSize > 0) {
        int64_t newEnv = 0;
        if (envCopyFn != 0) {
            void* native = phorm_jit_dispatch_entry(static_cast<uint32_t>(envCopyFn));
            if (!native) {
                char msg[160];
                std::snprintf(msg, sizeof(msg),
                    "phorm_copy_closure: no dispatch entry for "
                    "env_copy_fn (funcId=%llu)",
                    (unsigned long long)envCopyFn);
                throw std::runtime_error(msg);
            }
            using CopyFn = int64_t (*)(int64_t);
            newEnv = reinterpret_cast<CopyFn>(native)(srcEnvPtr);
        } else {
            void* buf = phorm_malloc(static_cast<size_t>(envSize));
            std::memcpy(buf, reinterpret_cast<void*>(srcEnvPtr),
                        static_cast<size_t>(envSize));
            newEnv = reinterpret_cast<int64_t>(buf);
        }
        destData[1] = newEnv;
    }

    return reinterpret_cast<int64_t>(newClosure);
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

// ============================================================================
// I/O and String Helpers
// ============================================================================

static bool g_print_autoflush = true;

extern "C" void phorm_set_autoflush(int enabled) {
    g_print_autoflush = (enabled != 0);
}

// One print is one write: the text and its ending go out together, under a lock, since every
// worker thread writes these streams. Written as two, two actors printing at once ran their lines
// together ("...as they arepoker trace: ..."). No fiber switch happens inside, so the lock is
// never held across one.
static std::mutex g_print_mutex;

static void writePrint(std::ostream& out, const char* str, const char* ending, bool flush) {
    std::string text = str ? str : "";
    if (ending) text += ending;
    std::lock_guard<std::mutex> held(g_print_mutex);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (flush) out.flush();
}

extern "C" void phorm_print(const char* str) { writePrint(std::cout, str, "\n", g_print_autoflush); }

// Diagnostic print — writes to stderr (NOT stdout) so it doesn't
// pollute protocol streams like the LSP server's stdio framing.
// Always flushes; cheap because diagnostic output is low-volume.
extern "C" void phorm_eprint(const char* str) { writePrint(std::cerr, str, "\n", true); }

extern "C" void phorm_print2(const char* str, const char* ending) { writePrint(std::cout, str, ending, g_print_autoflush); }

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4297) // function assumed not to throw but does
#endif
extern "C" void phorm_enum_wrong_variant() {
    throw std::runtime_error("Enum variant access error: attempted to access payload of wrong variant");
}

// Unrecoverable program error, raised by the Phorm-level `panic(msg)`.
//
// THROWS rather than abort()s, matching phorm_enum_wrong_variant above and the
// allocator's diagnostics. abort() would take the process down without running
// the harness's error path, which breaks ASan and Catch2 -- and a panic that
// cannot be observed by a test is a panic that cannot be tested.
//
// The stderr line is emitted BEFORE the throw so the message survives even if
// something upstream swallows or re-wraps the exception; the allocator's
// fatal path does the same for the same reason.
// WRITTEN WITHOUT THE CRT, and not as a micro-optimisation.
//
// `std::fprintf` faults -- inside `fputs`, on a 0xC0000005 -- whenever the caller's
// stack is not 16-byte aligned, because the CRT's formatting uses aligned SSE stores.
// A JIT frame that is off by 8 would therefore turn every panic into an ACCESS VIOLATION
// WITH NO MESSAGE inside the reporter, hiding the real fault.
//
// So the fatal path does its own formatting and its own write: a byte loop into a
// fixed buffer and one raw handle write. No varargs, no SSE, no allocation, nothing that
// can fail on a stack this function did not choose.
//
// THIS DOES NOT FIX A MISALIGNMENT: a pmod-loaded generic specialization can still call
// a runtime helper with RSP off by 8, and any OTHER helper that reaches the CRT from such
// a frame can still fault. What it guarantees is that the report survives to name the
// problem.
static void panic_write_raw(const char* text) {
    char buf[512];
    size_t k = 0;
    const char* prefix = "[PANIC] ";
    while (*prefix && k < sizeof(buf) - 2) { buf[k++] = *prefix++; }
    // BOUNDED, and it stops at the buffer rather than at the string: a panic can be
    // raised with a pointer that is itself suspect, and walking it unbounded is how a
    // reporter becomes a second crash.
    while (text && *text && k < sizeof(buf) - 2) { buf[k++] = *text++; }
    buf[k++] = '\n';
#ifdef _WIN32
    DWORD wrote = 0;
    WriteFile(GetStdHandle(STD_ERROR_HANDLE), buf, static_cast<DWORD>(k), &wrote, nullptr);
#else
    ssize_t ignored = write(2, buf, k);
    (void)ignored;
#endif
}

extern "C" void phorm_panic(const char* msg) {
    const char* text = msg ? msg : "(no message)";
    panic_write_raw(text);

    // RUN THE SHUTDOWN BEFORE THROWING, rather than relying on the throw to trigger it.
    //
    // The runtime's `FatalShutdown` guard exists so that "anything escaping main still
    // has to run the exit hooks", and it works by unwinding -- which is exactly what a
    // JIT frame cannot do, since it carries no EH `.pdata`. So under the JIT the hooks
    // would be silently skipped and a panicking program would leave its terminal, files
    // and globals untouched.
    //
    // Doing it HERE needs no dispatch, so it is correct in both. The throw is still
    // raised -- a panic stays observable to whoever CAN catch it, and the interpreter
    // still reports it -- and the hook is idempotent, so the guard running the same
    // sequence afterwards is a no-op rather than a second teardown.
    //
    // Deliberately NOT conditional on "is this catchable": that cannot be known here,
    // and guessing it wrong is worse in both directions (conphorm JITs main too, and the
    // throw propagates fine there).
    //
    // EXCEPT ON AN ACTOR. An actor's panic kills that actor and nothing else: the throw
    // ends it at its entry's catch with exit reason Exception and this message, its
    // monitors are told, and main and the other actors run on -- a monitor may panic in
    // turn, respawn, or ask the user. Running the PROCESS's fatal teardown here, on the
    // actor's own worker, would kill every actor and stop the runtime while main kept
    // running: it would wait on the worker it is standing on, give up, and leave a
    // half-stopped runtime that main's exit then crashes on.
    if (g_currentActorState == nullptr) phorm_run_fatal_shutdown_hook();

    throw std::runtime_error(std::string("panic: ") + text);
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

// ============================================================================
// JIT Trace Helpers
// ============================================================================

// ============================================================================
// Environment Operations
// ============================================================================

extern "C" int64_t phorm_env_alloc(int64_t size) {
    // phorm_alloc (not std::calloc) so the buffer participates in
    // PHORM_TRACK_ALLOCS. phorm_destroy_closure frees it via phorm_free;
    // without this pairing the tracker would see an untracked alloc paired
    // with a free-of-unknown and throw.
    return reinterpret_cast<int64_t>(phorm_alloc(static_cast<size_t>(size)));
}

// phorm_destroy_actor lives in actor_runtime.cpp (has access to process-global actor state)

extern "C" void phorm_trace_drop() {
    std::cout << "  DROP" << std::endl;
}

