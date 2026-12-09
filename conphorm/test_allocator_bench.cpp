// Allocator benchmark: the CRT heap and PhormAllocator, in one process, on the operations the
// Phorm heap performs (platphorm/runtime_helpers.cpp): phorm_alloc = alloc + zero fill,
// phorm_free = free, phorm_realloc = realloc. PhormAllocator serves that heap; the CRT is
// what it would be without it. (Against mimalloc, PhormAllocator measured as fast or faster
// on every row but lifecycle, 1.09x.)
//
// Every workload replays a size sequence generated once, outside the timing, so every heap
// sees identical requests. Repetitions rotate the heaps and each keeps its fastest, so clock
// drift lands on all of them and a one-off stall on none.
//
//   conphorm.exe "[allocator]"        (Release; an ASan build times ASan's own allocator)

#include <platphorm/allocator.h>   // PhormAllocator

#include <conphorm/catch.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <set>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>                      // GetProcessMemoryInfo: page faults per workload
#pragma comment(lib, "psapi.lib")
#else
#include <sys/resource.h>               // getrusage: page faults per workload
#endif

namespace {

struct Heap {
    const char* name;
    void* (*alloc)(size_t);                    // zero-filled, as phorm_alloc
    void  (*release)(void*);
    void* (*grow)(void*, size_t oldBytes, size_t newBytes);
    bool  threadSafe;                          // may a block be freed on another thread
};

void* checked(void* p, size_t n) {
    if (!p) throw std::runtime_error("allocator bench: out of memory (" + std::to_string(n) + " bytes)");
    return p;
}

const Heap kCrt{
    "CRT",
    [](size_t n) { void* p = checked(std::malloc(n), n); std::memset(p, 0, n); return p; },
    [](void* p) { std::free(p); },
    [](void* p, size_t, size_t n) { return checked(std::realloc(p, n), n); },
    true,
};
// PhormAllocator (platphorm/allocator.cpp): per-thread heaps of size-class slabs and large
// spans in 32 MB segments, an O(1) free, and remote frees for another thread's blocks.
const Heap kPhormAllocator{
    "PhormAlloc",
    [](size_t n) { void* p = checked(phorm_allocator_alloc(n), n); std::memset(p, 0, n); return p; },
    [](void* p) { phorm_allocator_free(p); },
    [](void* p, size_t, size_t n) { return checked(phorm_allocator_realloc(p, n), n); },
    true,
};

// Sizes as Phorm code requests them: mostly small (string bodies, nodes, closures), a tail
// of larger buffers. Log-uniform between lo and hi, 8-byte granular.
std::vector<size_t> sizeSequence(size_t count, size_t lo, size_t hi, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(std::log2(double(lo)), std::log2(double(hi)));
    std::vector<size_t> out(count);
    for (size_t& s : out) s = (size_t(std::exp2(u(rng))) + 7) & ~size_t(7);
    return out;
}

using Clock = std::chrono::steady_clock;

struct Workload {
    const char* name;
    const char* models;
    size_t ops;                                    // allocator calls per run
    void (*run)(const Heap&, const void* input);
    const void* input;
    bool crossThread;                              // frees on a thread other than the allocator's
};

// 1. Alloc, touch, free at once: a temporary string or a short-lived node.
struct ChurnInput { std::vector<size_t> sizes; };
void runChurn(const Heap& h, const void* in) {
    const auto& c = *static_cast<const ChurnInput*>(in);
    for (size_t s : c.sizes) {
        auto* p = static_cast<volatile char*>(h.alloc(s));
        p[0] = 1;
        h.release(const_cast<char*>(p));
    }
}

// 2. Build a container's worth of live objects, then free them: in reverse (scope exit),
// then again in a shuffled order (a map's nodes).
struct LifecycleInput { std::vector<size_t> sizes; std::vector<uint32_t> order; };
void runLifecycle(const Heap& h, const void* in) {
    const auto& c = *static_cast<const LifecycleInput*>(in);
    std::vector<void*> live(c.sizes.size());
    for (size_t i = 0; i < c.sizes.size(); ++i) live[i] = h.alloc(c.sizes[i]);
    for (size_t i = live.size(); i-- > 0;) h.release(live[i]);
    for (size_t i = 0; i < c.sizes.size(); ++i) live[i] = h.alloc(c.sizes[i]);
    for (uint32_t i : c.order) h.release(live[i]);
}

// 3. Capacity doubling through realloc, as Array<T> push and string append grow.
struct GrowthInput { size_t buffers; size_t finalBytes; };
void runGrowth(const Heap& h, const void* in) {
    const auto& c = *static_cast<const GrowthInput*>(in);
    std::vector<void*> bufs(c.buffers);
    for (size_t b = 0; b < c.buffers; ++b) {
        size_t cap = 16;
        void* p = h.alloc(cap);
        while (cap < c.finalBytes) {
            p = h.grow(p, cap, cap * 2);
            cap *= 2;
            static_cast<char*>(p)[cap - 1] = 1;
        }
        bufs[b] = p;
    }
    for (void* p : bufs) h.release(p);
}

// 4. A long-running program's steady state: a fixed pool of live blocks, each step replaces
// a random one with a block of a new size. Fragmentation and free-list reuse.
struct SteadyInput { size_t slots; std::vector<size_t> sizes; std::vector<uint32_t> victims; };
void runSteady(const Heap& h, const void* in) {
    const auto& c = *static_cast<const SteadyInput*>(in);
    std::vector<void*> pool(c.slots);
    for (size_t i = 0; i < c.slots; ++i) pool[i] = h.alloc(c.sizes[i]);
    for (size_t i = c.slots; i < c.sizes.size(); ++i) {
        void*& slot = pool[c.victims[i - c.slots]];
        h.release(slot);
        slot = h.alloc(c.sizes[i]);
    }
    for (void* p : pool) h.release(p);
}

// 5. Large buffers (file contents, matrices). The zero fill is part of phorm_alloc, so it
// is timed too.
struct LargeInput { std::vector<size_t> sizes; };
void runLarge(const Heap& h, const void* in) {
    const auto& c = *static_cast<const LargeInput*>(in);
    for (size_t s : c.sizes) h.release(h.alloc(s));
}

// 6. Allocated on one thread, freed on another: a message an actor sends and its receiver
// drops. Batches of 256 pass through a mutex-guarded queue.
struct CrossThreadInput { std::vector<size_t> sizes; };
void runCrossThread(const Heap& h, const void* in) {
    const auto& c = *static_cast<const CrossThreadInput*>(in);
    constexpr size_t kBatch = 256;
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::vector<void*>> queue;
    bool done = false;
    std::thread consumer([&] {
        for (;;) {
            std::vector<void*> batch;
            {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return !queue.empty() || done; });
                if (queue.empty()) return;
                batch = std::move(queue.front());
                queue.pop_front();
            }
            for (void* p : batch) h.release(p);
        }
    });
    std::vector<void*> batch;
    batch.reserve(kBatch);
    for (size_t s : c.sizes) {
        batch.push_back(h.alloc(s));
        if (batch.size() == kBatch) {
            { std::lock_guard<std::mutex> lk(m); queue.push_back(std::move(batch)); }
            cv.notify_one();
            batch = {};
            batch.reserve(kBatch);
        }
    }
    {
        std::lock_guard<std::mutex> lk(m);
        if (!batch.empty()) queue.push_back(std::move(batch));
        done = true;
    }
    cv.notify_one();
    consumer.join();
}

uint64_t pageFaults() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        throw std::runtime_error("allocator bench: GetProcessMemoryInfo failed");
    return pmc.PageFaultCount;
#else
    rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) throw std::runtime_error("allocator bench: getrusage failed");
    return uint64_t(ru.ru_minflt) + uint64_t(ru.ru_majflt);
#endif
}

// One run: its wall time, and the page faults it took (a heap that returns memory to the OS
// pays a fault per page it touches again).
struct RunCost { double seconds; uint64_t faults; };
RunCost costOf(const Workload& w, const Heap& h) {
    const uint64_t f0 = pageFaults();
    auto t0 = Clock::now();
    w.run(h, w.input);
    const double s = std::chrono::duration<double>(Clock::now() - t0).count();
    return {s, pageFaults() - f0};
}

// Every workload's replayed sequences, generated once.
struct BenchInputs {
    ChurnInput       churn;
    LifecycleInput   life;
    GrowthInput      growth;
    SteadyInput      steady;
    LargeInput       large;
    CrossThreadInput cross;
};

BenchInputs makeInputs() {
    BenchInputs in;
    in.churn = {sizeSequence(2'000'000, 16, 256, 1)};
    in.life = {sizeSequence(200'000, 16, 512, 2), {}};
    in.life.order.resize(in.life.sizes.size());
    for (uint32_t i = 0; i < in.life.order.size(); ++i) in.life.order[i] = i;
    std::shuffle(in.life.order.begin(), in.life.order.end(), std::mt19937(3));
    in.growth = {20'000, 64 * 1024};
    in.steady = {16'384, sizeSequence(16'384 + 2'000'000, 16, 16 * 1024, 4), {}};
    std::mt19937 rng(5);
    std::uniform_int_distribution<uint32_t> pick(0, uint32_t(in.steady.slots - 1));
    in.steady.victims.resize(in.steady.sizes.size() - in.steady.slots);
    for (uint32_t& v : in.steady.victims) v = pick(rng);
    in.large = {sizeSequence(4'000, 64 * 1024, 4 * 1024 * 1024, 6)};
    in.cross = {sizeSequence(2'000'000, 16, 256, 7)};
    return in;
}

// The benchmark's rows, in order. 13 doublings take 16 B to 64 KB: one alloc, 12 reallocs,
// one free per buffer.
std::vector<Workload> benchWorkloads(const BenchInputs& in) {
    return {
        {"churn",       "temporary 16-256 B",             2 * in.churn.sizes.size(),  runChurn,       &in.churn,  false},
        {"lifecycle",   "200k live 16-512 B, then freed", 4 * in.life.sizes.size(),   runLifecycle,   &in.life,   false},
        {"growth",      "realloc doubling 16 B -> 64 KB", 14 * in.growth.buffers,     runGrowth,      &in.growth, false},
        {"steady",      "16k live, replace 16 B-16 KB",   2 * in.steady.sizes.size(), runSteady,      &in.steady, false},
        {"large",       "64 KB-4 MB, zero-filled",        2 * in.large.sizes.size(),  runLarge,       &in.large,  false},
        {"crossthread", "alloc here, free on a thread",   2 * in.cross.sizes.size(),  runCrossThread, &in.cross,  true},
    };
}

}  // namespace

TEST_CASE("Allocator: CRT vs PhormAllocator on Phorm heap operations", "[.benchmark][allocator]") {
    constexpr int kReps = 9;

    const BenchInputs inputs = makeInputs();
    const std::vector<Workload> workloads = benchWorkloads(inputs);
    const Heap* heaps[] = {&kCrt, &kPhormAllocator};
    constexpr size_t kHeaps = std::size(heaps);

    std::printf("\n=== Allocator: ns per operation (min of %d interleaved reps), page faults per op ===\n", kReps);
    std::printf("%-12s %-32s", "workload", "models");
    for (const Heap* h : heaps) std::printf(" %10s", h->name);
    for (const Heap* h : heaps) std::printf(" %7s/crt", h == &kCrt ? "" : h->name);
    std::printf("   faults/op:");
    for (const Heap* h : heaps) std::printf(" %10s", h->name);
    std::printf("\n");
    bool anySkipped = false;
    for (const Workload& w : workloads) {
        bool runs[kHeaps];
        double best[kHeaps];
        uint64_t faults[kHeaps] = {};
        for (size_t i = 0; i < kHeaps; ++i) {
            runs[i] = heaps[i]->threadSafe || !w.crossThread;
            anySkipped = anySkipped || !runs[i];
            best[i] = 1e30;
            if (runs[i]) costOf(w, *heaps[i]);    // warm each heap to this workload's sizes
        }
        for (int r = 0; r < kReps; ++r) {
            // Rotate the order, so no heap always runs right after another's frees.
            for (size_t k = 0; k < kHeaps; ++k) {
                const size_t i = (k + size_t(r)) % kHeaps;
                if (!runs[i]) continue;
                const RunCost c = costOf(w, *heaps[i]);
                best[i] = std::min(best[i], c.seconds);
                faults[i] += c.faults;
            }
        }
        const size_t crt = 0;   // heaps[0] is the CRT, the column every ratio is against
        auto nsOf = [&](size_t i) { return best[i] * 1e9 / double(w.ops); };
        std::printf("%-12s %-32s", w.name, w.models);
        for (size_t i = 0; i < kHeaps; ++i) {
            if (runs[i]) std::printf(" %10.1f", nsOf(i));
            else         std::printf(" %10s", "n/a");
        }
        for (size_t i = 0; i < kHeaps; ++i) {
            if (runs[i]) std::printf(" %10.2fx", nsOf(i) / nsOf(crt));
            else         std::printf(" %11s", "n/a");
        }
        std::printf("             ");
        for (size_t i = 0; i < kHeaps; ++i) {
            if (runs[i]) std::printf(" %10.3f", double(faults[i]) / (double(w.ops) * kReps));
            else         std::printf(" %10s", "n/a");
        }
        std::printf("\n");
        for (size_t i = 0; i < kHeaps; ++i) if (runs[i]) REQUIRE(best[i] > 0);
    }
    if (anySkipped)
        std::printf("n/a: the allocator is not thread-safe, so a free on another thread is a data race.\n");
}
// Distinct addresses a PhormAllocator run hands out: how many separate places its memory
// cycles through, so how cold a zero fill lands.
std::set<void*> g_seenAddresses;
const Heap kPhormAllocatorTraced{
    "PhormAlloc",
    [](size_t n) {
        void* p = kPhormAllocator.alloc(n);
        g_seenAddresses.insert(p);
        return p;
    },
    kPhormAllocator.release, kPhormAllocator.grow, kPhormAllocator.threadSafe,
};

// What PhormAllocator decides, in the benchmark's own context: the same workloads in the same
// order, each heap warmed and the heaps rotated as there, with every PhormAllocator run's
// slab and span traffic, segments, decommits, realloc copies and distinct addresses printed.
// Counts per run; the timings are a single run's, not the benchmark's best of nine.
TEST_CASE("Allocator: PhormAllocator decisions in the benchmark's context",
          "[.benchmark][allocator-stats]") {
    constexpr int kReps = 3;
    const BenchInputs inputs = makeInputs();
    const std::vector<Workload> workloads = benchWorkloads(inputs);
    const Heap* heaps[] = {&kCrt, &kPhormAllocatorTraced};
    constexpr size_t kHeaps = std::size(heaps);
    for (const Workload& w : workloads) {
        for (const Heap* h : heaps) costOf(w, *h);   // warm each heap, as the benchmark does
        for (int r = 0; r < kReps; ++r) {
            for (size_t k = 0; k < kHeaps; ++k) {
                const Heap& h = *heaps[(k + size_t(r)) % kHeaps];
                const bool phorm = &h == &kPhormAllocatorTraced;
                g_seenAddresses.clear();
                const PhormAllocatorStats a = phorm_allocator_stats();
                const RunCost c = costOf(w, h);
                const PhormAllocatorStats b = phorm_allocator_stats();
                if (!phorm) {
                    std::printf("%-11s rep %d %-10s %8.0f ns/op %.3f faults/op\n", w.name, r,
                                h.name, c.seconds * 1e9 / double(w.ops),
                                double(c.faults) / double(w.ops));
                    continue;
                }
                std::printf("%-11s rep %d %-10s %8.0f ns/op %.3f faults/op | distinct %zu | "
                            "slab +%zu -%zu | large %zu huge %zu | segments +%zu -%zu | "
                            "decommitted %.1f MB | realloc in place %zu moved %zu copied %.1f MB\n",
                            w.name, r, h.name, c.seconds * 1e9 / double(w.ops),
                            double(c.faults) / double(w.ops), g_seenAddresses.size(),
                            b.slabFresh - a.slabFresh, b.slabReleased - a.slabReleased,
                            b.largeAllocs - a.largeAllocs, b.hugeAllocs - a.hugeAllocs,
                            b.segmentsReserved - a.segmentsReserved,
                            b.segmentsReleased - a.segmentsReleased,
                            double(b.bytesDecommitted - a.bytesDecommitted) / (1024.0 * 1024.0),
                            b.reallocInPlace - a.reallocInPlace, b.reallocMoved - a.reallocMoved,
                            double(b.reallocBytesCopied - a.reallocBytesCopied) / (1024.0 * 1024.0));
            }
        }
    }
    REQUIRE(true);
}
