// ============================================================================
// JIT-stack allocation strategy microbench
// ============================================================================
//
// Compares four strategies for the per-actor / per-coroutine stack
// allocation pattern (64KB body + one guard page):
//
//   1. NAKED      — _aligned_malloc + memset + VirtualProtect + matching free.
//                   What platphorm/context_switch.cpp does to mint a stack.
//   2. MUTEX POOL — shared vector of ready-to-use stacks, std::mutex.
//                   Alloc = pop; release = push. Slow path (pool empty)
//                   falls through to the naked path.
//   3. TREIBER    — lock-free Treiber stack. "Next" pointer embedded in
//                   the first usable bytes of a pooled stack (past the
//                   guard page). 128-bit tagged CAS for ABA safety.
//   4. VYUKOV     — lock-free bounded MPMC ring-buffer queue (Dmitry
//                   Vyukov, 2011). Per-slot sequence counter + atomic
//                   head/tail cursors. No CAS on the data pointer —
//                   CAS only on the cursor, and the per-slot sequence
//                   protects against ABA. Same "missing spot → fall
//                   back to naked" semantics as the other pools.
//
// Each thread does N acquire/release cycles. We sweep N_THREADS ∈
// {1, 2, 4, 8} and report ops/sec per strategy.
//
// Expected ordering: NAKED << MUTEX POOL ≤ TREIBER ≲ VYUKOV, with the
// naked path capped by VirtualProtect's kernel-level serialization,
// MUTEX POOL capped by the std::mutex, and the two lock-free designs
// bounded only by cache-line contention on the shared cursors.
// ============================================================================

#include <platphorm/tagged_free_list.h>

#include <conphorm/catch.hpp>

#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

constexpr size_t BODY_SIZE = 64 * 1024;            // 64KB usable stack
constexpr size_t GUARD_SIZE = 4096;                // one OS page
constexpr size_t TOTAL_SIZE = BODY_SIZE + GUARD_SIZE;
constexpr int    OPS_PER_THREAD = 4000;            // per-thread work

// ----------------------------------------------------------------------------
// Strategy 1: NAKED alloc/free. Mirrors platphorm/context_switch.cpp.
// ----------------------------------------------------------------------------

uint8_t* nakedAlloc() {
#ifdef _WIN32
    uint8_t* base = static_cast<uint8_t*>(_aligned_malloc(TOTAL_SIZE, GUARD_SIZE));
    if (!base) return nullptr;
    std::memset(base, 0, TOTAL_SIZE);
    DWORD oldProtect;
    VirtualProtect(base, GUARD_SIZE, PAGE_NOACCESS, &oldProtect);
#else
    uint8_t* base = static_cast<uint8_t*>(
        mmap(nullptr, TOTAL_SIZE, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (base == MAP_FAILED) return nullptr;
    mprotect(base, GUARD_SIZE, PROT_NONE);
#endif
    return base;
}

void nakedFree(uint8_t* base) {
    if (!base) return;
#ifdef _WIN32
    DWORD oldProtect;
    VirtualProtect(base, GUARD_SIZE, PAGE_READWRITE, &oldProtect);
    _aligned_free(base);
#else
    munmap(base, TOTAL_SIZE);
#endif
}

// ----------------------------------------------------------------------------
// Strategy 2: MUTEX POOL.
// ----------------------------------------------------------------------------

class MutexPool {
    std::mutex mtx_;
    std::vector<uint8_t*> free_;
public:
    uint8_t* acquire() {
        {
            std::lock_guard<std::mutex> g(mtx_);
            if (!free_.empty()) {
                uint8_t* s = free_.back();
                free_.pop_back();
                return s;
            }
        }
        // Slow path: mint a new stack (hits VirtualProtect once per
        // distinct slot, never again for this slot).
        return nakedAlloc();
    }
    void release(uint8_t* s) {
        std::lock_guard<std::mutex> g(mtx_);
        free_.push_back(s);
    }
    void drain() {
        std::lock_guard<std::mutex> g(mtx_);
        for (uint8_t* s : free_) nakedFree(s);
        free_.clear();
    }
};

// ----------------------------------------------------------------------------
// Strategy 3: TREIBER stack (lock-free).
// ----------------------------------------------------------------------------
//
// Classic Treiber design with ABA-prevention via tagged 128-bit CAS
// (x86-64 supports this natively via CMPXCHG16B). The "next" pointer
// for each pooled stack is stored in the first 8 bytes of the stack's
// USABLE region (past the guard page) — the guard page itself is
// PAGE_NOACCESS so we can't touch it.
//
// Alloc (CAS-pop):
//   cur = head
//   next = load 8 bytes from cur+GUARD_SIZE   // stash in the body
//   CAS head : (cur, tag) -> (next, tag+1)
//
// Free (CAS-push):
//   cur = head
//   store cur into freed stack's body
//   CAS head : (cur, tag) -> (freed, tag+1)
//
// Tag protects against ABA: two pops + one push in between, same ptr
// re-appears at the head but with a new tag, so a stale CAS fails.
//
// The production pool's own list (platphorm/tagged_free_list.h), so this strategy
// measures what the runtime runs.
class TreiberPool {
    TaggedFreeList free_{GUARD_SIZE};   // the next pointer: first byte past the guard

public:
    uint8_t* acquire() {
        uint8_t* s = free_.pop();
        // Pool empty — mint a new stack.
        return s ? s : nakedAlloc();
    }

    void release(uint8_t* s) { free_.push(s); }

    void drain() {
        uint8_t* s = free_.takeAll();
        while (s) {
            uint8_t* next = free_.next(s);
            nakedFree(s);
            s = next;
        }
    }
};

// ----------------------------------------------------------------------------
// Strategy 4: VYUKOV bounded MPMC queue (lock-free).
// ----------------------------------------------------------------------------
//
// Ring buffer of POW2 slots. Each slot carries an atomic sequence
// counter + the payload. Enqueue races on the write cursor only,
// dequeue races on the read cursor only — never on slot payload.
// The sequence counter sequences access to each cell: producer waits
// for seq == pos, consumer waits for seq == pos+1.
//
// Compared with Treiber: no 128-bit CAS, no ABA concern (seq counter
// is per-slot and monotone), no embedded-next-pointer trick — slot
// holds the payload directly. Harder to grok but typically faster in
// practice at medium contention.

class VyukovMPMCPool {
    struct alignas(64) Slot {
        std::atomic<size_t> seq;
        uint8_t* ptr;
    };

    const size_t capacity_;
    const size_t mask_;
    std::unique_ptr<Slot[]> slots_;
    alignas(64) std::atomic<size_t> writePos_{0};
    alignas(64) std::atomic<size_t> readPos_{0};

public:
    // Capacity scales with worker count: 256 × numWorkers (rounded up
    // to the next power of 2). 256 per worker gives plenty of headroom
    // for bursty workloads without wasting RAM at low thread counts.
    explicit VyukovMPMCPool(int numWorkers)
        // A power of 2 so indexing is a bit-mask instead of a modulo.
        : capacity_(std::bit_ceil(256u * static_cast<size_t>(numWorkers))),
          mask_(capacity_ - 1),
          slots_(new Slot[capacity_]) {
        // Seed each cell's sequence == its index so the first enqueue
        // to slot i (at writePos==i) sees seq-pos == 0 and succeeds.
        for (size_t i = 0; i < capacity_; ++i) {
            slots_[i].seq.store(i, std::memory_order_relaxed);
            slots_[i].ptr = nullptr;
        }
    }

    // Try to push `s` into the ring. Returns false if full.
    bool tryPush(uint8_t* s) {
        size_t pos = writePos_.load(std::memory_order_relaxed);
        for (;;) {
            Slot& slot = slots_[pos & mask_];
            size_t seq = slot.seq.load(std::memory_order_acquire);
            intptr_t diff = static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos);
            if (diff == 0) {
                if (writePos_.compare_exchange_weak(pos, pos + 1,
                                                     std::memory_order_relaxed)) {
                    slot.ptr = s;
                    // Publish — consumer sees seq==pos+1 and reads ptr.
                    slot.seq.store(pos + 1, std::memory_order_release);
                    return true;
                }
            } else if (diff < 0) {
                return false;  // full
            } else {
                pos = writePos_.load(std::memory_order_relaxed);
            }
        }
    }

    // Try to pop. Returns nullptr if empty.
    uint8_t* tryPop() {
        size_t pos = readPos_.load(std::memory_order_relaxed);
        for (;;) {
            Slot& slot = slots_[pos & mask_];
            size_t seq = slot.seq.load(std::memory_order_acquire);
            intptr_t diff = static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos + 1);
            if (diff == 0) {
                if (readPos_.compare_exchange_weak(pos, pos + 1,
                                                    std::memory_order_relaxed)) {
                    uint8_t* s = slot.ptr;
                    // Release the cell for the producer N rounds later
                    // (pos + capacity_, not pos + 1, so the next producer
                    // using this cell sees seq == their pos).
                    slot.seq.store(pos + capacity_, std::memory_order_release);
                    return s;
                }
            } else if (diff < 0) {
                return nullptr;  // empty
            } else {
                pos = readPos_.load(std::memory_order_relaxed);
            }
        }
    }

    uint8_t* acquire() {
        if (uint8_t* s = tryPop()) return s;
        return nakedAlloc();
    }

    void release(uint8_t* s) {
        if (tryPush(s)) return;
        // Ring full — free the stack rather than block. In steady
        // state this basically never happens because the ring holds
        // capacity_ stacks (256 × numWorkers after rounding) and we're
        // at most capacity_ concurrent actors.
        nakedFree(s);
    }

    void drain() {
        while (uint8_t* s = tryPop()) nakedFree(s);
    }
};

// ----------------------------------------------------------------------------
// Driver — run N threads, each doing acquire/release cycles, measure
// wall time, report ops/sec.
// ----------------------------------------------------------------------------

template <typename Acq, typename Rel>
double runBench(int nThreads, Acq&& acquire, Rel&& release) {
    std::vector<std::thread> workers;
    workers.reserve(nThreads);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < nThreads; ++i) {
        workers.emplace_back([&]() {
            for (int k = 0; k < OPS_PER_THREAD; ++k) {
                uint8_t* s = acquire();
                // Touch the first byte past the guard so the OS has
                // actually committed the page (mimics what a fiber
                // does on entry). Otherwise the OS lazily commits
                // and naked alloc looks artificially fast.
                *(s + GUARD_SIZE) = 0;
                release(s);
            }
        });
    }
    for (auto& w : workers) w.join();
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return static_cast<double>(nThreads) * OPS_PER_THREAD / (ms / 1000.0);
}

void printRow(const char* name, int threads, double opsPerSec) {
    std::printf("  %-12s threads=%d  %12.0f ops/s\n", name, threads, opsPerSec);
    std::fflush(stdout);
}

TEST_CASE("Stack pool bench: naked / mutex pool / treiber",
          "[.benchmark][stack-pool]") {
    const int threadCounts[] = {1, 2, 4, 8};
    std::printf("\n[stack-pool bench — %zu-byte stacks, %d ops/thread]\n",
                TOTAL_SIZE, OPS_PER_THREAD);
    std::printf("  Treiber is_always_lock_free = %d\n",
                TaggedFreeList::kHeadLockFree ? 1 : 0);
    for (int nt : threadCounts) {
        double naked = runBench(nt, []() { return nakedAlloc(); },
                                    [](uint8_t* s) { nakedFree(s); });
        printRow("naked", nt, naked);

        MutexPool mp;
        double mutex = runBench(nt, [&mp]() { return mp.acquire(); },
                                    [&mp](uint8_t* s) { mp.release(s); });
        printRow("mutex-pool", nt, mutex);
        mp.drain();

        TreiberPool tp;
        double treiber = runBench(nt, [&tp]() { return tp.acquire(); },
                                      [&tp](uint8_t* s) { tp.release(s); });
        printRow("treiber", nt, treiber);
        tp.drain();

        VyukovMPMCPool vp(nt);
        double vyukov = runBench(nt, [&vp]() { return vp.acquire(); },
                                     [&vp](uint8_t* s) { vp.release(s); });
        printRow("vyukov", nt, vyukov);
        vp.drain();

        std::printf("\n");
    }
}
