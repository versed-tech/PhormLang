// test_work_stealing.cpp -- standalone unit tests for the Chase-Lev
// work-stealing pool (platphorm/work_stealing_pool.{h,cpp}). These exercise the
// pool in isolation, apart from the compile pipeline:
//   - parallel_for correctness (disjoint writes, atomic reduction, edge counts)
//   - deep recursive join (deadlock / stack-growth stress + numeric result)
//   - heavy fan-out to force stealing across workers
//   - the per-worker thread_local BumpArena: reset-per-task + cross-thread
//     isolation (a shared arena would corrupt results or crash)
//
// The suite's CompileSession holds the pool for the whole run, so tests reuse the
// same instance; a test that needs its own pool constructs one.

#include <transphorm/bump_arena.h>
#include <transphorm/ir_core.h>   // FunctionJobKey
#include <transphorm/work_stealing_pool.h>

#include <conphorm/catch.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------
// Ranked jobs
// ---------------------------------------------------------------------------

TEST_CASE("RankedJobs: highest rank first, then the one queued first", "[work_stealing]") {
    const uint64_t ranks[] = {3, 9, 1, 9, 3};
    const int expected[] = {1, 3, 0, 4, 2};
    WorkStealingJob jobs[5];
    RankedJobs queue;
    REQUIRE(queue.pop() == nullptr);
    for (int i = 0; i < 5; ++i) {
        jobs[i].rank = ranks[i];
        queue.push(&jobs[i]);
    }
    REQUIRE(queue.count() == 5);
    for (int want : expected) REQUIRE(queue.pop() == &jobs[want]);
    REQUIRE(queue.pop() == nullptr);
    REQUIRE(queue.count() == 0);
}

TEST_CASE("WorkStealingPool: every ranked spawn runs once", "[work_stealing]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    const int N = 2000;
    std::vector<std::atomic<int>> runs(N);
    std::atomic<int> left{N};
    for (int i = 0; i < N; ++i)
        pool.spawnRanked(static_cast<uint64_t>(i % 7), [&runs, &left, i]() {
            runs[i].fetch_add(1);
            left.fetch_sub(1);
        });
    pool.helpUntil([&left]() { return left.load() == 0; });
    for (int i = 0; i < N; ++i) REQUIRE(runs[i].load() == 1);
}

// ---------------------------------------------------------------------------
// parallel_for
// ---------------------------------------------------------------------------

TEST_CASE("WorkStealingPool: parallel_for disjoint writes", "[work_stealing]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    const int64_t N = 10000;
    std::vector<int64_t> out(N, -1);
    pool.parallel_for(N, [&](int64_t i) { out[i] = i * 2; });
    for (int64_t i = 0; i < N; ++i) REQUIRE(out[i] == i * 2);
}

TEST_CASE("WorkStealingPool: parallel_for atomic reduction", "[work_stealing]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    const int64_t N = 50000;
    std::atomic<int64_t> sum{0};
    pool.parallel_for(N, [&](int64_t i) {
        sum.fetch_add(i, std::memory_order_relaxed);
    });
    REQUIRE(sum.load() == N * (N - 1) / 2);
}

TEST_CASE("WorkStealingPool: parallel_for edge counts", "[work_stealing]") {
    WorkStealingPool& pool = WorkStealingPool::instance();

    std::atomic<int64_t> calls{0};
    pool.parallel_for(0, [&](int64_t) { calls.fetch_add(1); });
    REQUIRE(calls.load() == 0);

    calls.store(0);
    pool.parallel_for(1, [&](int64_t i) {
        REQUIRE(i == 0);
        calls.fetch_add(1);
    });
    REQUIRE(calls.load() == 1);

    // Grain larger than count: still exactly `count` invocations.
    calls.store(0);
    pool.parallel_for(7, [&](int64_t) { calls.fetch_add(1); }, /*grain=*/64);
    REQUIRE(calls.load() == 7);
}

TEST_CASE("WorkStealingPool: parallel_for covers every index exactly once",
          "[work_stealing]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    const int64_t N = 20000;
    std::vector<std::atomic<int>> hits(N);
    for (auto& h : hits) h.store(0);
    pool.parallel_for(N, [&](int64_t i) {
        hits[i].fetch_add(1, std::memory_order_relaxed);
    });
    for (int64_t i = 0; i < N; ++i) REQUIRE(hits[i].load() == 1);
}

// ---------------------------------------------------------------------------
// Recursive join -- deadlock / stack stress + correctness
// ---------------------------------------------------------------------------

static int64_t treeSum(WorkStealingPool& pool, int64_t lo, int64_t hi) {
    if (hi - lo <= 1) return lo;   // single element contributes its index
    int64_t mid = lo + (hi - lo) / 2;
    int64_t a = 0, b = 0;
    pool.join([&]() { a = treeSum(pool, lo, mid); },
              [&]() { b = treeSum(pool, mid, hi); });
    return a + b;
}

TEST_CASE("WorkStealingPool: deep recursive join sum", "[work_stealing]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    const int64_t N = 100000;   // ~17 join levels; stresses nesting + steals
    int64_t s = treeSum(pool, 0, N);
    REQUIRE(s == N * (N - 1) / 2);
}

TEST_CASE("WorkStealingPool: repeated nested join is stable", "[work_stealing]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    // Run many rounds to shake out deque-growth / steal-race regressions that
    // a single pass can miss.
    for (int round = 0; round < 50; ++round) {
        const int64_t N = 4096;
        int64_t s = treeSum(pool, 0, N);
        REQUIRE(s == N * (N - 1) / 2);
    }
}

TEST_CASE("WorkStealingPool: heavy fan-out forces stealing", "[work_stealing]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    const int64_t N = 1 << 16;   // 65536 tiny tasks
    std::atomic<int64_t> count{0};
    pool.parallel_for(N, [&](int64_t) {
        count.fetch_add(1, std::memory_order_relaxed);
    });
    REQUIRE(count.load() == N);
}

// ---------------------------------------------------------------------------
// Per-worker arena: reset-per-task + cross-thread isolation
// ---------------------------------------------------------------------------

TEST_CASE("WorkStealingPool: per-worker arena reset-per-task", "[work_stealing]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    const int64_t N = 5000;
    std::atomic<int64_t> good{0};

    // NOTE: Catch2 assertion macros are not thread-safe -- never call REQUIRE
    // from a worker body. Accumulate into atomics and assert on return.
    pool.parallel_for(N, [&](int64_t i) {
        BumpArena& ar = pool.workerArena();
        ArenaScope scope(ar);   // reclaimed at end of this task

        // Allocate a per-task buffer, fill with an i-dependent pattern, and
        // sum it back. If two threads shared one arena (no thread_local), the
        // buffers would alias and the checksum would diverge or crash.
        int n = 16 + static_cast<int>(i % 48);
        int64_t* buf = ar.allocate_n<int64_t>(static_cast<size_t>(n));
        if (!buf) return;
        for (int k = 0; k < n; ++k) buf[k] = i + k;

        int64_t sum = 0;
        for (int k = 0; k < n; ++k) sum += buf[k];
        int64_t expect = int64_t(n) * i + int64_t(n) * (n - 1) / 2;
        if (sum == expect) good.fetch_add(1, std::memory_order_relaxed);
    });

    REQUIRE(good.load() == N);
}

// ---------------------------------------------------------------------------
// Race torture: maximize pop/steal contention and deque growth so the narrow
// Chase-Lev windows fire. Run this tag under PHORM_POOL_PERTURB=1 (tiny deques
// + yields at the lock-free windows) and Release+ASan: a fence bug shows up
// either as a wrong sum / double-hit (the assertions) or, if a stolen Job
// outlives its join frame, as a stack-use-after-return (ASan). Correctness must
// hold identically perturbed or not.
// ---------------------------------------------------------------------------
TEST_CASE("WorkStealingPool: race torture - contention + growth", "[work_stealing][race]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    const int ROUNDS = 20;
    for (int round = 0; round < ROUNDS; ++round) {
        // Deep recursive join: under perturb (cap=2) the ~13-deep left-spine
        // descent forces repeated deque growth + retire, and near-empty deques
        // keep pop/steal fighting over the last element.
        const int64_t N = 8192;
        int64_t s = treeSum(pool, 0, N);
        REQUIRE(s == N * (N - 1) / 2);

        // Exactly-once coverage: a lost or duplicated task from a bad fence
        // shows up here even when the numeric sum happens to survive.
        std::vector<std::atomic<int>> hits(N);
        for (auto& h : hits) h.store(0);
        pool.parallel_for(N, [&](int64_t i) {
            hits[i].fetch_add(1, std::memory_order_relaxed);
        });
        for (int64_t i = 0; i < N; ++i) REQUIRE(hits[i].load() == 1);
    }
}

// ---------------------------------------------------------------------------
// Keyed per-function backend jobs -- stealJobFor CAS mechanism. A keyed job may be run by a normal deque stealer OR driven early by
// stealJobFor(); the CAS-claim must make it run EXACTLY once under either or both.
// Lifetime: a job run early by stealJobFor still occupies its deque slot until a
// worker steals + CAS-skips it; that unique pop self-reclaims the job (erases its
// map entry), so `keyedQuiescent()` (the map having fully drained) is the signal
// that every keyed job has landed. No bulk free.
// ---------------------------------------------------------------------------

TEST_CASE("WorkStealingPool: spawnKeyed + stealJobFor runs each job exactly once",
          "[work_stealing]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    const int N = 3000;
    std::vector<std::atomic<int>> hits(N);
    for (auto& h : hits) h.store(0);

    for (int i = 0; i < N; ++i)
        pool.spawnKeyed(static_cast<uint64_t>(i), [&hits, i]() {
            hits[i].fetch_add(1, std::memory_order_relaxed);
        });

    // Drive every job: unclaimed -> run on this thread; already claimed by a worker
    // -> wait its completion latch. Either way the body runs exactly once.
    for (int i = 0; i < N; ++i) pool.stealJobFor(static_cast<uint64_t>(i));

    // Drain the deque slots stealJobFor ran early (each still pending a CAS-skip steal);
    // that pop self-reclaims the job, so the map drains to empty (keyedQuiescent).
    pool.helpUntil([&]() { return pool.keyedQuiescent(); });
    for (int i = 0; i < N; ++i) REQUIRE(hits[i].load() == 1);
    REQUIRE(pool.keyedQuiescent());
}

TEST_CASE("WorkStealingPool: stealJobFor on an absent key is a no-op",
          "[work_stealing]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    pool.helpUntil([&]() { return pool.keyedQuiescent(); });   // map drained
    pool.stealJobFor(0xABCDEF01u);            // absent -> return immediately, no crash/hang
    REQUIRE(pool.keyedQuiescent());
}

TEST_CASE("WorkStealingPool: repeated stealJobFor never re-runs a keyed job",
          "[work_stealing]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    std::atomic<int> runs{0};
    pool.spawnKeyed(777u, [&runs]() { runs.fetch_add(1, std::memory_order_relaxed); });
    pool.stealJobFor(777u);
    pool.stealJobFor(777u);                   // already done -> latch already set, no re-run
    pool.stealJobFor(777u);
    pool.helpUntil([&]() { return pool.keyedQuiescent(); });
    REQUIRE(runs.load() == 1);
    REQUIRE(pool.keyedQuiescent());
}

// The keys the pool's per-function jobs use (see "a key with a live job refuses a second
// job"): fresh for every function, a copy included, so a function at a freed one's address
// never inherits its key.
TEST_CASE("FunctionJobKey: every function, and every copy, has its own key", "[work_stealing]") {
    std::vector<uint64_t> seen;
    for (int i = 0; i < 64; ++i) {
        auto k = std::make_unique<FunctionJobKey>();   // freed and reallocated: often the same address
        seen.push_back(k->value);
        FunctionJobKey copy(*k);
        seen.push_back(copy.value);
        REQUIRE(copy.value != k->value);
        REQUIRE(k->value != 0);                         // 0 is "no producer" to a SpecEntry
    }
    std::sort(seen.begin(), seen.end());
    REQUIRE(std::adjacent_find(seen.begin(), seen.end()) == seen.end());
}

// A topLevelOnly job queued by a running job, which then helps until it is done: the
// helper would pop it from its own deque (LIFO) and run it nested -- the shape in which a
// job waiting on its outer frame never finishes (specstore's spec-hold-job under load).
// It must be handed to a thread outside every job body instead.
TEST_CASE("WorkStealingPool: a topLevelOnly job never runs nested inside another job",
          "[work_stealing]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    if (pool.workerThreadCount() == 0) return;   // no other thread to hand it to
    for (int round = 0; round < 50; ++round) {
        std::atomic<bool> outerDone{false};
        std::thread::id outerTid, innerTid;
        const uint64_t key = 0x7E570000u + static_cast<uint64_t>(round);
        pool.spawn([&]() {
            outerTid = std::this_thread::get_id();
            std::atomic<bool> innerDone{false};
            WorkStealingPool::Job* k = pool.registerKeyed(key, [&]() {
                innerTid = std::this_thread::get_id();
                innerDone.store(true, std::memory_order_release);
            });
            k->topLevelOnly = true;
            pool.queueKeyed(k);
            pool.helpUntil([&]() { return innerDone.load(std::memory_order_acquire); });
            outerDone.store(true, std::memory_order_release);
        });
        pool.helpUntil([&]() { return outerDone.load(std::memory_order_acquire); });
        REQUIRE(innerTid != outerTid);
    }
    pool.helpUntil([&]() { return pool.keyedQuiescent(); });
    REQUIRE(pool.keyedQuiescent());
}

TEST_CASE("WorkStealingPool: keyed jobs run exactly once under concurrent stealJobFor",
          "[work_stealing][race]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    const int ROUNDS = 20;
    for (int round = 0; round < ROUNDS; ++round) {
        const int N = 1500;
        std::vector<std::atomic<int>> hits(N);
        for (auto& h : hits) h.store(0);

        for (int i = 0; i < N; ++i)
            pool.spawnKeyed(static_cast<uint64_t>(i), [&hits, i]() {
                hits[i].fetch_add(1, std::memory_order_relaxed);
            });

        // Many participants race stealJobFor against each other AND the deque
        // stealers -- maximal CAS-claim contention. A lost CAS (double run) shows
        // as hits[i]==2; a botched latch (skipped run) as hits[i]==0.
        pool.parallel_for(N, [&](int64_t i) { pool.stealJobFor(static_cast<uint64_t>(i)); });

        pool.helpUntil([&]() { return pool.keyedQuiescent(); });
        for (int i = 0; i < N; ++i) REQUIRE(hits[i].load() == 1);
        REQUIRE(pool.keyedQuiescent());
    }
}

TEST_CASE("WorkStealingPool: arena high-water stays bounded across tasks",
          "[work_stealing]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    // Each task allocates then resets; reserved memory should track the
    // largest single task, not the sum of all tasks. We can't read another
    // thread's arena, but we can assert the calling thread's arena is modest
    // after participating: reset-per-task keeps it from growing unboundedly.
    const int64_t N = 20000;
    std::atomic<int64_t> allocFail{0};
    pool.parallel_for(N, [&](int64_t i) {
        BumpArena& ar = pool.workerArena();
        ArenaScope scope(ar);
        size_t bytes = 256 + static_cast<size_t>(i % 1024);
        void* p = ar.allocate(bytes, 16);
        if (!p) allocFail.fetch_add(1, std::memory_order_relaxed);
    });
    REQUIRE(allocFail.load() == 0);
    // Calling thread's arena: a handful of slabs at most (largest task was
    // ~1 KB; default slab is 64 KB), never N slabs.
    BumpArena& mine = pool.workerArena();
    REQUIRE(mine.slab_count() <= 4u);
}

// ---------------------------------------------------------------------------
// Re-spawning a key whose previous job is still queued
// ---------------------------------------------------------------------------

// A key names ONE live job: a second live job under a key is refused, and keys are
// FunctionJobKey, never reused. What either alternative does:
//
//   * `keyedJobs_[key] = job` EVICTING the live entry frees a Job still in a deque
//     (`bad_weak_ptr` out of `shared_from_this()` at its pop), and its keyedLive_ +1 is
//     never matched, so keyedQuiescent() is never true again and the next drain spins.
//   * A multimap lets stealJobFor pick EITHER job. With keys that can be reused (Function
//     addresses: a new function at a freed one's address, while the old job, run early by
//     a steal, still holds its entry), the steal is answered with the old FINISHED job: it
//     waits on it and returns with the new function never run, and a module `#run` reads
//     "function body not linked".
//
// The first job is registered without queueing, so it holds its key for certain; the
// refused spawn must evict nothing (the first still runs, once) and leave the count honest.
// BOUNDED DRAIN: a leaked keyedLive_ is permanent and process-wide, and several tests above
// drain as a PRECONDITION, so a regression must report rather than hang.
TEST_CASE("WorkStealingPool: a key with a live job refuses a second job", "[work_stealing]") {
    WorkStealingPool& pool = WorkStealingPool::instance();
    pool.helpUntil([&]() { return pool.keyedQuiescent(); });   // start drained
    REQUIRE(pool.keyedQuiescent());
    std::atomic<int> runs{0};
    WorkStealingPool::Job* first =
        pool.registerKeyed(4242u, [&runs]() { runs.fetch_add(1, std::memory_order_relaxed); });
    REQUIRE_THROWS_WITH(pool.spawnKeyed(4242u, [&runs]() { runs.fetch_add(10, std::memory_order_relaxed); }),
                        Catch::Contains("already has a live job"));
    pool.queueKeyed(first);
    pool.stealJobFor(4242u);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    pool.helpUntil([&]() {
        return pool.keyedQuiescent() || std::chrono::steady_clock::now() > deadline;
    });
    CHECK(pool.keyedQuiescent());
    CHECK(runs.load() == 1);
}

// A pool lives only while something compiles (holds counted by CompileSession and
// compilePoolDispatch), so a thread outlives pools: the test thread joins one, the pool goes
// -- freeing the deque it handed that thread -- and the next pool must give the thread a deque
// of its own rather than reuse the dead registration. The registration is checked directly: the
// deque the thread holds is the one the new pool publishes at its index.
TEST_CASE("WorkStealingPool: a thread that used one pool registers afresh with the next", "[work_stealing]") {
    std::atomic<int64_t> sum{0};
    auto first = std::make_unique<WorkStealingPool>();
    first->parallel_for(64, [&](int64_t i) { sum.fetch_add(i, std::memory_order_relaxed); });
    first.reset();
    WorkStealingPool second;
    WorkStealingPool::Tls& mine = second.registerThisThread();
    REQUIRE(mine.index >= 0);
    REQUIRE(second.deques_[mine.index].load(std::memory_order_acquire) == mine.deque);
    second.parallel_for(64, [&](int64_t i) { sum.fetch_add(i, std::memory_order_relaxed); });
    REQUIRE(sum.load() == 2 * (64 * 63 / 2));
}
