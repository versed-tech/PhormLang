#pragma once
// The code half of a ProgramImage: executable pages and the dispatch
// table whose base emitted code bakes. Implemented in jit_compiler.cpp, their producer.

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

struct IR;

// ============================================================================
// CodeCache - Executable Memory Pool
// ============================================================================

struct CodeCache {
    struct Page {
        void* base = nullptr;
        size_t size = 0;
        size_t used = 0;
        bool fromArena = false;   // committed inside arenaBase_ (vs standalone)
    };

    std::vector<Page> pages;
    static constexpr size_t PAGE_SIZE = 64 * 1024; // 64KB pages

    // Small code model: every code page is committed inside ONE up-front
    // address-space reservation, so the whole code cache spans well under 2 GB
    // and any in-module `call rel32` patchDirectCalls writes is guaranteed to
    // reach its target -- its "rel32 out of range" throw becomes unreachable for
    // realistic code volume. Without this, per-page allocations could land
    // > 2 GB apart (allocator/layout dependent -- ASan and a fragmented heap
    // make it routine).
    //
    // Reserved lazily on the first allocate (address space only; pages committed
    // on demand) and released by freeAll. If the reservation fails or fills,
    // allocate() falls back to standalone executable pages -- those may sit
    // > 2 GB away, so the patcher still guards the out-of-range case (correctness
    // holds; only the optimization is lost for that pathological volume).
    void* arenaBase_ = nullptr;
    size_t arenaReserved_ = 0;
    size_t arenaCommitted_ = 0;   // bump offset of committed bytes within the arena
    static constexpr size_t ARENA_RESERVE = 512ull * 1024 * 1024; // 512 MB << 2 GB

    // Guards the page bump + lazy arena reserve/commit when Loop B (emit) runs on
    // worker threads. Uncontended in the serial
    // path; the OS VirtualAlloc commit is itself thread-safe -- this only serialises
    // the `pages` vector + bump-cursor mutation. freeAll runs post-join
    // (single-threaded), so it is intentionally unguarded.
    std::mutex allocMutex_;

    // Allocate executable memory for code of given size, at the function-base
    // alignment. `layoutKey` identifies the code for func-base-salt (0 = never salted).
    void* allocate(size_t codeSize, uint64_t layoutKey);

    // Free all allocated pages
    void freeAll();

    // The shared arena reservation base (nullptr before the first allocate or if
    // the reservation failed). Used as the single RtlAddFunctionTable base for
    // batched unwind registration.
    void* arenaBase() const { return arenaBase_; }

    // True if `p` points inside the committed arena [arenaBase_, +arenaCommitted_).
    // Standalone-page fallback functions are NOT in the arena and register unwind
    // individually rather than joining the batch.
    bool inArena(const void* p) const {
        auto a = reinterpret_cast<uintptr_t>(arenaBase_);
        auto x = reinterpret_cast<uintptr_t>(p);
        return arenaBase_ != nullptr && x >= a && x < a + arenaCommitted_;
    }

    ~CodeCache();

    // Non-copyable
    CodeCache() = default;
    CodeCache(const CodeCache&) = delete;
    CodeCache& operator=(const CodeCache&) = delete;
};

// ============================================================================
// StableSlotArray - dispatch-table storage whose BASE NEVER MOVES
// ============================================================================
//
// Emitted code bakes addresses derived from this array as absolute immediates,
// in two shapes:
//   CALL_INDIRECT           bakes the BASE            (indexed by a runtime funcId)
//   CALL / coro_yield /     bake base + funcId*8, a specific SLOT
//   tail_jmp / drop-dtor
// A funcId can be minted at RUNTIME, so a growable vector would dangle every
// baked immediate at its first reallocation -- not just the base.
//
// Baking the address of a base pointer and loading through it would fix only
// CALL_INDIRECT; extending it to direct calls would put a load on the hottest
// path. A stable base fixes both shapes and costs nothing at call time.
//
// Same technique CodeCache already uses for the small code model: reserve a
// large span of ADDRESS SPACE once (no committed pages, so it is nearly free),
// commit into it as the table grows. Slots past the logical end stay ASan-
// poisoned, so an out-of-range write is caught by the sanitizer rather than
// relying solely on the bind path's bounds check.
struct StableSlotArray {
    // 64 MB of address space is 8M slots -- far past any real funcId count,
    // and it costs no committed pages until used.
    static constexpr size_t RESERVE_BYTES = 64ull * 1024 * 1024;
    static constexpr size_t COMMIT_CHUNK  = 64ull * 1024;   // matches Windows granularity

    StableSlotArray() = default;
    ~StableSlotArray();
    StableSlotArray(const StableSlotArray&) = delete;
    StableSlotArray& operator=(const StableSlotArray&) = delete;

    // Grow (or shrink) the logical size, committing pages as needed. New slots
    // are set to `fill`. Shrinking keeps the pages committed; it only moves the
    // logical end, which is all any caller here wants.
    void resize(size_t n, void* fill);

    size_t size() const { return size_; }
    void** data() { return slots_; }
    void*& operator[](size_t i) { return slots_[i]; }
    void* const& operator[](size_t i) const { return slots_[i]; }

    void** slots_ = nullptr;
    size_t size_ = 0;             // logical entry count
    size_t committedBytes_ = 0;
    size_t reservedBytes_ = 0;
};

// ============================================================================
// JitFunctionTable - Dispatch Table
// ============================================================================

struct JitFunctionTable {
    JitFunctionTable() = default;
    // Unpublishes itself if it is the table emitted code is currently dispatching through.
    ~JitFunctionTable();
    JitFunctionTable(const JitFunctionTable&) = delete;
    JitFunctionTable& operator=(const JitFunctionTable&) = delete;

    // [funcId] -> code pointer (native or nullptr). STABLE BASE: emitted code
    // bakes this array's address, so it must not be a std::vector.
    StableSlotArray entries;
    // [funcId] -> the funcId an actor's indirect call reaches: its charging version's
    // (CallableInfo::actorCharging), else itself. Each
    // slot holds the id as an integer. Grown with `entries` by resize, so a funcId minted at run
    // time maps to itself.
    StableSlotArray actorIds;

    // Grows both arrays: a new dispatch slot gets `fill`, a new actor-id slot its own id.
    void resize(size_t n, void* fill);

    // Build the dispatch table from IR. Reads funcIds from CallableRegistry; an INTRINSIC's
    // native comes from findIntrinsicNative (intrinsic_natives.h).
    void buildFromIR(IR& ir);

    // Get entry for a function ID (nullptr if not assigned)
    void* getEntry(uint32_t funcId) const;

    // Set entry for a function ID
    void setEntry(uint32_t funcId, void* code);

    // Get base address of the entries array (stable pointer for JIT code)
    void** basePtr();
    void** actorIdsPtr() { return actorIds.data(); }

    // Number of entries
    size_t size() const { return entries.size(); }
};
