#include <transphorm/work_stealing_pool.h>

#include <platphorm/phorm_trace.h>     // getCurrentThreadId

#include <transphorm/compile_timing.h>  // idle-spin accounting (helpUntil no-work path)
#include <transphorm/compile_trace.h>   // compileTrace (shared PHORM_COMPILE_TRACE emitter)
#include <transphorm/phorm_flags.h>     // kParallelThreads, kPoolPerturb, kPoolStallAbortMs

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>    // std::_Exit -- a stall past its bound
#include <stdexcept>
#include <string>

// --- Job lifecycle tracker -------------------------------------------------
// Compiled in ONLY under -DPHORM_POOL_JOB_TRACK (a deliberate debug/torture
// build). runAndReclaim / Job::run verify each Job's magic canary and count
// reclaim entries so a double-consume -- two threads reaching runAndReclaim for
// the same Job -- is REPORTED with both thread ids instead of silently
// corrupting the heap. Absent + zero-cost in a normal build. Takes primitives (not Job&) so it needn't name the private type.
#ifdef PHORM_POOL_JOB_TRACK
static void reportJobAnomaly(const char* what, const void* j, uint32_t magicSeen,
                             uint32_t reclaimCount, int detached, int claimable,
                             uint64_t key, unsigned long firstTid) {
    fprintf(stderr,
            "[POOL_JOB_TRACK] %s\n"
            "    job=%p magic=0x%08X reclaimEnter=%u detached=%d claimable=%d key=%llu\n"
            "    firstReclaimTid=%lu thisTid=%lu\n",
            what, j, magicSeen, reclaimCount, detached, claimable,
            (unsigned long long)key, firstTid, getCurrentThreadId());
    fflush(stderr);
}
#endif

// Torture-mode yield for the deque's HOT lock-free windows (per pop/steal). A
// bare yield() reorders execution cheaply without the multi-ms blow-up a sleep
// would cause when it fires on every near-empty pop. Only compiled into the
// branch under kPoolPerturb; a no-op cost when off (the caller guards on the
// captured `perturb_` bool). See WorkStealingPool::perturbYield for the rare
// (per-thread / per-sleep) windows, which sleep to widen harder.
static inline void wsHotPerturbYield() { std::this_thread::yield(); }

// How many job bodies (Job::run) are on this thread's stack. A topLevelOnly job runs
// only at depth 0 (runAndReclaim defers it, findWork hands it back there).
static thread_local int t_jobRunDepth = 0;

// ============================================================================
// WsDeque -- growable Chase-Lev deque (Le/Pop/Cohen/Zappa-Nardelli 2013)
// ============================================================================

WorkStealingPool::WsDeque::WsDeque(int64_t initialCap, bool perturb)
    : perturb_(perturb) {
    ring_.store(new Ring(initialCap), std::memory_order_relaxed);
}

WorkStealingPool::WsDeque::~WsDeque() {
    delete ring_.load(std::memory_order_relaxed);
    for (Ring* r : retired_) delete r;
}

void WorkStealingPool::WsDeque::push(Job* j) {
    int64_t b = bottom_.load(std::memory_order_relaxed);
    int64_t t = top_.load(std::memory_order_acquire);
    Ring* r = ring_.load(std::memory_order_relaxed);

    if (b - t > r->cap - 1) {
        // Full: grow. The owner is the only writer of `ring_`/`retired_`, so
        // no lock is needed; thieves that still hold the old ring finish their
        // in-flight steal against valid memory (the old ring is retired, not
        // freed, until pool teardown).
        Ring* grown = r->grownCopy(b, t);
        retired_.push_back(r);
        if (perturb_) wsHotPerturbYield();   // widen the ring-pointer flip vs in-flight thieves
        ring_.store(grown, std::memory_order_release);
        r = grown;
    }

    r->put(b, j);
    std::atomic_thread_fence(std::memory_order_release);
    bottom_.store(b + 1, std::memory_order_relaxed);
}

WorkStealingPool::Job* WorkStealingPool::WsDeque::pop() {
    int64_t b = bottom_.load(std::memory_order_relaxed) - 1;
    Ring* r = ring_.load(std::memory_order_relaxed);
    bottom_.store(b, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    int64_t t = top_.load(std::memory_order_relaxed);

    if (t > b) {
        // Empty. Restore bottom.
        bottom_.store(b + 1, std::memory_order_relaxed);
        return nullptr;
    }

    Job* x = r->get(b);
    if (t != b) {
        return x;   // more than one element: no race with steal
    }

    // Exactly one element: race a concurrent steal for it via CAS on top.
    if (perturb_) wsHotPerturbYield();   // widen the last-element pop/steal CAS window
    if (!top_.compare_exchange_strong(t, t + 1, std::memory_order_seq_cst,
                                      std::memory_order_relaxed)) {
        x = nullptr;   // lost to a thief
    }
    bottom_.store(b + 1, std::memory_order_relaxed);
    return x;
}

WorkStealingPool::Job* WorkStealingPool::WsDeque::steal() {
    int64_t t = top_.load(std::memory_order_acquire);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    int64_t b = bottom_.load(std::memory_order_acquire);

    if (t >= b) return nullptr;   // empty

    Ring* r = ring_.load(std::memory_order_acquire);
    if (perturb_) wsHotPerturbYield();   // widen the ring-load..get window vs a concurrent grow
    Job* x = r->get(t);
    if (perturb_) wsHotPerturbYield();   // widen the steal CAS window vs the owner's pop
    if (!top_.compare_exchange_strong(t, t + 1, std::memory_order_seq_cst,
                                      std::memory_order_relaxed)) {
        return nullptr;   // lost race with owner pop or another thief
    }
    return x;
}

// ============================================================================
// WorkStealingPool
// ============================================================================

std::atomic<uint64_t> WorkStealingPool::nextGeneration_{1};
std::mutex WorkStealingPool::holdMutex_;
int WorkStealingPool::holds_ = 0;
std::atomic<WorkStealingPool*> WorkStealingPool::live_{nullptr};

WorkStealingPool& WorkStealingPool::instance() {
    WorkStealingPool* p = live_.load(std::memory_order_acquire);
    if (!p) {
        throw std::logic_error("WorkStealingPool::instance: no pool is live -- the caller holds no "
                               "CompileSession or WorkStealingPoolScope");
    }
    return *p;
}

void WorkStealingPool::acquire() {
    std::lock_guard<std::mutex> lk(holdMutex_);
    if (holds_ == 0) live_.store(new WorkStealingPool(), std::memory_order_release);
    ++holds_;
}

void WorkStealingPool::release() {
    std::lock_guard<std::mutex> lk(holdMutex_);
    if (holds_ <= 0) throw std::logic_error("WorkStealingPool::release without a matching acquire");
    if (--holds_ > 0) return;
    // The last hold: nothing is compiling. The destructor joins the workers.
    delete live_.exchange(nullptr, std::memory_order_acq_rel);
}

// Cached rather than read in the member-init list: a Flag's value is never read
// at a use site, and a pool can be constructed more than once per process.
static bool poolPerturbFlag() {
    static const bool on = kPoolPerturb.asBool();
    return on;
}
static bool fePriorityFlag() {
    static const bool on = kFePriority.asBool();
    return on;
}

extern Flag kRankJobs;
static bool rankJobsFlag() {
    static const bool on = kRankJobs.asBool();
    return on;
}

void RankedJobs::push(WorkStealingJob* j) {
    std::lock_guard<std::mutex> lk(mtx_);
    queue_.push(Entry{j->rank, nextSequence_++, j});
    count_.fetch_add(1, std::memory_order_release);
}

WorkStealingJob* RankedJobs::pop() {
    if (count() == 0) return nullptr;
    std::lock_guard<std::mutex> lk(mtx_);
    if (queue_.empty()) return nullptr;
    WorkStealingJob* j = queue_.top().job;
    queue_.pop();
    count_.fetch_sub(1, std::memory_order_relaxed);
    return j;
}

WorkStealingPool::WorkStealingPool()
    : perturb_(poolPerturbFlag()), fePrio_(fePriorityFlag()), rankJobs_(rankJobsFlag()),
      generation_(nextGeneration_.fetch_add(1, std::memory_order_relaxed)) {
    // kParallelThreads is the TOTAL participant count (the main thread + background
    // workers), NOT the worker count. The calling (main) thread always participates --
    // it drives work via join/parallel_for/helpUntil, and work-first join means it
    // never idles -- so we spawn total-1 background workers. Hence total==1 means ZERO
    // worker threads: every pool task runs on the calling thread (true single-threaded
    // / serial execution), which the work-first join makes deadlock-free by
    // construction. -1 (unset) => HALF the logical cores (see below).
    static const int parallelThreadsFlag = kParallelThreads.asInt();
    int total = parallelThreadsFlag;
    if (total <= 0) {
        // Default (unset): half the logical cores. Compilation is compute-bound, so the second SMT
        // thread on each physical core adds contention (shared execution units, L1/L2) more than
        // throughput -- half-logical tracks physical-core count on 2-way-SMT machines and leaves
        // headroom for the OS + the actor runtime. Explicit PHORM_PARALLEL_THREADS overrides.
        unsigned hc = std::thread::hardware_concurrency();
        total = hc > 0 ? static_cast<int>(hc) / 2 : 2;
        if (total < 1) total = 1;
    }
    int workers = total - 1;
    if (workers < 0) workers = 0;

    threads_.reserve(workers);
    for (int i = 0; i < workers; ++i) {
        threads_.emplace_back(&WorkStealingPool::workerMain, this);
    }

#ifdef PHORM_POOL_JOB_TRACK
    fprintf(stderr, "[POOL_JOB_TRACK] tracker COMPILED IN: workers=%d participants=%d "
            "perturb=%d\n", workers, workers + 1, (int)perturb_);
    fflush(stderr);
#endif
}

WorkStealingPool::~WorkStealingPool() {
    shutdown_.store(true, std::memory_order_release);
    {
        // Take idleMtx_ to close the check-then-wait window, then wake EVERYONE (shutdown is the one
        // case that must wake all sleepers, not a bounded count). The wait predicate reads shutdown_.
        std::lock_guard<std::mutex> lk(idleMtx_);
    }
    idleCv_.notify_all();
    for (std::thread& t : threads_) {
        if (t.joinable()) t.join();
    }
    // Reclaim every registered deque (workers + external participants).
    int high = dequeHigh_.load(std::memory_order_acquire);
    for (int i = 0; i < high && i < kMaxDeques; ++i) {
        delete deques_[i].load(std::memory_order_acquire);
    }
}

WorkStealingPool::Tls& WorkStealingPool::registerThisThread() {
    // One Tls per participating thread, for the lifetime of that thread. Its deque is this
    // pool's only while the generations match: an earlier pool freed the deque it handed out.
    static thread_local Tls tls;
    if (tls.deque && tls.generation == generation_) return tls;

    tls.deque = new WsDeque(perturb_ ? kPerturbInitialCap : kInitialCap, perturb_);
    tls.generation = generation_;
    int idx = dequeHigh_.fetch_add(1, std::memory_order_acq_rel);
    if (idx >= kMaxDeques) {
        throw std::runtime_error(
            "WorkStealingPool::registerThisThread : participant count exceeds kMaxDeques");
    }
    tls.index = idx;
    // Torture window: the slot is published AFTER dequeHigh_ counts it, so a
    // scanner can see the bumped high with a still-null slot. Widen that gap.
    perturbYield();
    deques_[idx].store(tls.deque, std::memory_order_release);
    return tls;
}

void WorkStealingPool::perturbYield() {
    // Rare (per-thread / per-sleep) windows: sleep to widen harder than the
    // per-op yield in the deque hot path. No-op when torture mode is off.
    if (perturb_) std::this_thread::sleep_for(std::chrono::microseconds(50));
}

BumpArena& WorkStealingPool::workerArena() {
    return registerThisThread().arena;
}

WorkStealingPool::Job* WorkStealingPool::findWork(Tls& self) {
    // FE-priority: critical-path FE/Load module jobs first, ahead of local/stolen backend work. The
    // atomic count keeps this a single lock-free load when the (usually empty) HP queue has nothing.
    if (fePrio_ && hpCount_.load(std::memory_order_acquire) > 0) {
        std::lock_guard<std::mutex> lk(hpMtx_);
        if (!hpQueue_.empty()) {
            Job* j = hpQueue_.front();
            hpQueue_.pop_front();
            hpCount_.fetch_sub(1, std::memory_order_relaxed);
            return j;
        }
    }
    // Local work first (LIFO -- cache-hot).
    if (Job* j = self.deque->pop()) return j;

    // A deferred topLevelOnly job, only where it may run: outside every job body.
    if (t_jobRunDepth == 0 && deferredCount_.load(std::memory_order_acquire) > 0) {
        std::lock_guard<std::mutex> lk(deferredMtx_);
        if (!deferred_.empty()) {
            Job* j = deferred_.front();
            deferred_.pop_front();
            deferredCount_.fetch_sub(1, std::memory_order_relaxed);
            return j;
        }
    }

    if (Job* j = ranked_.pop()) return j;

    // Then steal-scan the other deques, starting past our own index to spread
    // thief contention across victims.
    int high = dequeHigh_.load(std::memory_order_acquire);
    if (high <= 1) return nullptr;
    for (int k = 1; k <= high; ++k) {
        int i = (self.index + k) % high;
        WsDeque* d = deques_[i].load(std::memory_order_acquire);
        if (!d || d == self.deque) continue;
        if (Job* j = d->steal()) return j;
    }
    return nullptr;
}

void WorkStealingPool::notifyWorkers(int n) {
    if (n <= 0) return;
    // Fast path: nobody is asleep -> awake/spinning workers pick the new work off the deque, no wake needed.
    if (sleepers_.load(std::memory_order_acquire) == 0) return;
    int toWake;
    {
        std::lock_guard<std::mutex> lk(idleMtx_);
        // Only ever have as many outstanding tokens as sleepers, so a token can't linger and spuriously
        // wake a future sleep. room = sleepers not already promised a token.
        int room = sleepers_.load(std::memory_order_relaxed) - pendingWakes_;
        toWake = (room <= 0) ? 0 : (n < room ? n : room);
        pendingWakes_ += toWake;
    }
    for (int i = 0; i < toWake; ++i) idleCv_.notify_one();
}

void WorkStealingPool::workerMain() {
    Tls& self = registerThisThread();
    int spins = 0;
    compileTrace("[t%lu] worker.start idx=%d", getCurrentThreadId(), self.index);

    while (!shutdown_.load(std::memory_order_acquire)) {
        Job* j = findWork(self);
        if (j) {
            compileTrace("[t%lu] worker.run   job=%p claimable=%d", getCurrentThreadId(),
                         (void*)j, (int)j->claimable);
            runAndReclaim(j);
            spins = 0;
            continue;
        }

        if (++spins < kSpinLimit) {
            std::this_thread::yield();
            continue;
        }

        // Torture window: between "found no work" and going to sleep, a push +
        // notify can race the sleep -> lost wakeup (bounded by the timed wait
        // below, which this widens to exercise).
        perturbYield();

        // Nothing to do for a while: sleep until woken by new work. A short
        // timed wait bounds any lost wakeup -- the worker re-scans within the
        // timeout even if a push's notify raced its sleep.
        std::unique_lock<std::mutex> lk(idleMtx_);
        if (shutdown_.load(std::memory_order_acquire)) break;
        sleepers_.fetch_add(1, std::memory_order_acq_rel);
        idleCv_.wait_for(lk, std::chrono::milliseconds(1), [this]() {
            return pendingWakes_ > 0 || shutdown_.load(std::memory_order_acquire);
        });
        // Consume the token that woke us. On a bare timeout (no token) there's nothing to consume -- we
        // just re-scan. shutdown breaks above; the token count is irrelevant then.
        if (pendingWakes_ > 0) --pendingWakes_;
        sleepers_.fetch_sub(1, std::memory_order_acq_rel);
        spins = 0;
    }
    compileTrace("[t%lu] worker.exit  idx=%d", getCurrentThreadId(), self.index);
}

// ---------------------------------------------------------------------------
// parallel_for -- recursive range split over join(). Divide-and-conquer keeps
// at most O(log count) join frames live per thread and load-balances via the
// same steal path as everything else.
// ---------------------------------------------------------------------------
namespace {
void parForRange(WorkStealingPool& pool, int64_t lo, int64_t hi,
                 const std::function<void(int64_t)>& body, int64_t grain) {
    int64_t n = hi - lo;
    if (n <= grain) {
        for (int64_t i = lo; i < hi; ++i) body(i);
        return;
    }
    int64_t mid = lo + n / 2;
    pool.join(
        [&pool, lo, mid, &body, grain]() { parForRange(pool, lo, mid, body, grain); },
        [&pool, mid, hi, &body, grain]() { parForRange(pool, mid, hi, body, grain); });
}
}  // namespace

void WorkStealingPool::parallel_for(int64_t count,
                                    const std::function<void(int64_t)>& body,
                                    int64_t grain) {
    if (count <= 0) return;
    if (grain < 1) grain = 1;
    if (count <= grain) {
        for (int64_t i = 0; i < count; ++i) body(i);
        return;
    }
    registerThisThread();
    parForRange(*this, 0, count, body, grain);
}

// ---------------------------------------------------------------------------
// dumpStallDiagnostic -- why is helpUntil still spinning? (see the header)
// ---------------------------------------------------------------------------
void WorkStealingPool::dumpStallDiagnostic(uint64_t stalledMs, size_t helped) {
    fprintf(stderr,
            "[POOL_STALL] helpUntil has found no work for %llu ms and its predicate is still\n"
            "    false. tid=%lu helped=%zu workers=%d\n",
            (unsigned long long)stalledMs, getCurrentThreadId(), helped,
            static_cast<int>(threads_.size()));

    // Keyed state first: a keyed job that is claimed-and-done yet still mapped means its
    // pop never happened, and keys=0 with live>0 means a decrement was lost.
    {
        std::lock_guard<std::mutex> lk(keyedMtx_);
        fprintf(stderr, "    keyedLive_=%llu  keyedJobs_.size()=%zu\n",
                (unsigned long long)keyedLive_.load(std::memory_order_acquire),
                keyedJobs_.size());
        for (const auto& kv : keyedJobs_) {
            const Job* j = kv.second.get();
            fprintf(stderr, "      key=%llu job=%p claimed=%d done=%d refs=%ld\n",
                    (unsigned long long)kv.first, (const void*)j,
                    j->claimed.load(std::memory_order_acquire) ? 1 : 0,
                    j->done.load(std::memory_order_acquire) ? 1 : 0,
                    static_cast<long>(kv.second.use_count()));
        }
    }

    // Then the deques: queued work with every worker parked is a lost wakeup, whereas
    // all-empty with an unsatisfied predicate points at the predicate's own state.
    const int high = dequeHigh_.load(std::memory_order_acquire);
    int64_t queued = 0;
    for (int i = 0; i < high && i < kMaxDeques; ++i) {
        WsDeque* d = deques_[i].load(std::memory_order_acquire);
        if (!d) continue;
        const int64_t n = d->sizeApprox();
        queued += n > 0 ? n : 0;
        if (n != 0) fprintf(stderr, "      deque[%d] approx=%lld\n", i, (long long)n);
    }
    {
        std::lock_guard<std::mutex> lk(idleMtx_);
        fprintf(stderr,
                "    deques=%d queuedApprox=%lld hpCount=%d ranked=%d sleepers=%d pendingWakes=%d "
                "shutdown=%d\n",
                high, (long long)queued, hpCount_.load(std::memory_order_acquire), ranked_.count(),
                sleepers_.load(std::memory_order_acquire), pendingWakes_,
                shutdown_.load(std::memory_order_acquire) ? 1 : 0);
    }
    fflush(stderr);
}

// ---------------------------------------------------------------------------
// helpUntil -- standalone help-on-wait (join()'s inner loop, factored out).
// ---------------------------------------------------------------------------
// Stall self-diagnosis thresholds. DELIBERATELY NOT FLAG-GATED: a flag that has to be
// on beforehand is precisely what an intermittent hang never has, and by the time the
// watchdog fires the state is gone. The clock is sampled once per kStallClockMask+1
// no-work iterations so the wait path stays a yield loop; the first dump is well short
// of a 120s watchdog, and re-dumps show whether anything is moving at all.
static constexpr size_t   kStallClockMask   = 1023;
static constexpr uint64_t kStallFirstDumpMs = 10000;
static constexpr uint64_t kStallRedumpMs    = 20000;

// A stall that outlives kPoolStallAbortMs ends the process: the job it waits on is running
// a body that never returns (a pass that does not converge), so waiting longer only turns a
// compiler bug into an hour-long run. `std::_Exit`, not a throw: unwinding reaches the
// pool's destructor, which joins the worker still inside that body, and hangs again.
static constexpr int kStallExitCode = 124;   // the code `timeout` reports for a bound reached

void WorkStealingPool::helpUntil(const std::function<bool()>& done) {
    static const uint64_t abortMs = static_cast<uint64_t>(kPoolStallAbortMs.asInt());
    Tls& self = registerThisThread();
    compileTrace("[t%lu] helpUntil.enter", getCurrentThreadId());
    size_t helped = 0;
    const bool timing = compile_timing::enabled();
    bool stallTimed = false;         // is stallBaseNs a real reading yet
    uint64_t stallBaseNs = 0;        // when this no-progress streak started
    uint64_t nextDumpMs = kStallFirstDumpMs;
    size_t noWorkIters = 0;
    while (!done()) {
        // Time the no-work iteration (find-work search that came up empty + the yield) as idle-spin --
        // main-thread slack waiting for the pool, distinct from cascade/dispatch work (which happens on
        // the found-work path, inside the job's own scope). See compile_timing::addIdleSpinNs.
        uint64_t t0 = timing ? compile_timing::now_ns() : 0;
        Job* w = findWork(self);
        if (w) {
            ++helped;
            // Running something is progress, so the stall clock restarts: a long
            // helpUntil that is steadily draining work is not the shape being caught.
            stallTimed = false;
            noWorkIters = 0;
            nextDumpMs = kStallFirstDumpMs;
            runAndReclaim(w);
        } else {
            std::this_thread::yield();
            if (timing) compile_timing::addIdleSpinNs(compile_timing::now_ns() - t0);
            if ((++noWorkIters & kStallClockMask) == 0) {
                const uint64_t nowNs = compile_timing::now_ns();
                if (!stallTimed) {
                    stallTimed = true;
                    stallBaseNs = nowNs;
                } else {
                    const uint64_t ms = (nowNs - stallBaseNs) / 1000000ull;
                    if (abortMs != 0 && ms >= abortMs) {
                        dumpStallDiagnostic(ms, helped);
                        fprintf(stderr, "[POOL_STALL] no progress for %llu ms (pool-stall-abort-ms): "
                                        "ending the process with code %d\n",
                                (unsigned long long)ms, kStallExitCode);
                        fflush(stdout);
                        fflush(stderr);
                        std::_Exit(kStallExitCode);
                    }
                    if (ms >= nextDumpMs) {
                        dumpStallDiagnostic(ms, helped);
                        nextDumpMs = ms + kStallRedumpMs;
                    }
                }
            }
        }
    }
    compileTrace("[t%lu] helpUntil.exit  helped=%zu", getCurrentThreadId(), helped);
}

// ---------------------------------------------------------------------------
// spawn -- detached fire-and-forget task (across-module dispatch).
// ---------------------------------------------------------------------------
void WorkStealingPool::spawn(std::function<void()> fn) {
    Tls& self = registerThisThread();
    Job* j = new Job();
    j->fn = std::move(fn);
    j->detached = true;
    self.deque->push(j);
    compileTrace("[t%lu] spawn      detached job=%p onto idx=%d", getCurrentThreadId(),
                 (void*)j, self.index);
    notifyWorkers(1);   // one task -> wake at most one worker
}

void WorkStealingPool::spawnHP(std::function<void()> fn) {
    if (!fePrio_) { spawn(std::move(fn)); return; }   // priority off -> normal per-thread deque
    registerThisThread();
    Job* j = new Job();
    j->fn = std::move(fn);
    j->detached = true;
    { std::lock_guard<std::mutex> lk(hpMtx_); hpQueue_.push_back(j); }
    hpCount_.fetch_add(1, std::memory_order_release);
    notifyWorkers(1);
}

void WorkStealingPool::spawnRanked(uint64_t rank, std::function<void()> fn) {
    Job* j = new Job();
    j->fn = std::move(fn);
    j->detached = true;
    j->rank = rank;
    ranked_.push(j);
    notifyWorkers(1);
}

// ---------------------------------------------------------------------------
// Job::run / runAndReclaim -- the run primitives (out-of-line; not header-inline).
// ---------------------------------------------------------------------------

// Run the body, capturing any exception, then set the completion latch. `error`
// is written BEFORE `done` (release) so a joiner that reads done (acquire) sees
// it -- an exception escaping run() on a stolen job's worker thread would
// std::terminate the process, so it is stashed and rethrown at the owning join.
void WorkStealingJob::run() {
#ifdef PHORM_POOL_JOB_TRACK
    if (magic != kMagicLive) {
        reportJobAnomaly("Job::run() on a non-live Job (freed/corrupt before run)",
                         this, magic, reclaimEnter.load(std::memory_order_relaxed),
                         (int)detached, (int)claimable, key,
                         (unsigned long)firstReclaimTid.load(std::memory_order_relaxed));
    }
#endif
    ++t_jobRunDepth;
    try {
#if PHORM_LEAK_COMPILE_FILTER  // leak-filter (disabled; see runtime_helpers.h): tag job allocs compile-origin
        { PhormCompileJobScope cj; fn(); }
#else
        fn();
#endif
    } catch (...) {
        error = std::current_exception();
    }
    --t_jobRunDepth;
    // Release the completion latch. For a keyed job this write can land AFTER fn()
    // dropped BackendJobState::remaining, but the Job cannot be freed underneath it:
    // the caller (runAndReclaim / stealJobFor) holds a shared_ptr across run(), and
    // the map entry is only erased AFTER run() returns. No bulk reclaim races here.
    //
    // `claimable` is read BEFORE the store: a stack (join) Job may be destroyed the instant
    // `done` flips, so nothing on it may be touched after. A keyed Job is pinned by its
    // toucher's shared_ptr, so its notify is safe -- and it is the only kind anything blocks
    // on (runOrAwaitJobFor).
    const bool wakeBlockedWaiters = claimable;
    done.store(true, std::memory_order_release);
    if (wakeBlockedWaiters) done.notify_all();
}

// Run a found job, then reclaim it. Uniform at every run site (workerMain /
// helpUntil / join): a stack join Job has detached=false so it is only run, never
// freed. A claimable (keyed) job is CAS-claimed first -- if a stealJobFor already
// claimed it, this stealer skips the body (single execution). Either way THIS pop
// is the keyed job's unique Chase-Lev removal, so it reclaims the job here: erase
// the map entry (dropping the map's strong ref) and let shared_ptr free it once the
// last toucher drops. No bulk clear, no drain barrier.
void WorkStealingPool::runAndReclaim(Job* j) {
    // Before the tracker: a deferred job reaches runAndReclaim again at its real pop.
    if (j->topLevelOnly && t_jobRunDepth > 0) {
        {
            std::lock_guard<std::mutex> lk(deferredMtx_);
            deferred_.push_back(j);
        }
        deferredCount_.fetch_add(1, std::memory_order_release);
        compileTrace("[t%lu] defer      topLevelOnly job=%p depth=%d", getCurrentThreadId(),
                     (void*)j, t_jobRunDepth);
        notifyWorkers(1);
        return;
    }
#ifdef PHORM_POOL_JOB_TRACK
    {
        // Canary + double-consume detector. reclaimEnter's fetch_add is the smoking
        // gun: prev != 0 means a SECOND thread reached runAndReclaim for this same
        // Job -- the double-free. A magic mismatch here (without a second reclaim)
        // instead means the Job was corrupted/freed by some OTHER path before we got
        // here. Detached Jobs are canary-poisoned just before the free below, so a
        // racing second consumer reads kMagicDead (concurrent) or trips ASan's
        // use-after-free at this read (sequential) with alloc/free stacks.
        if (j->magic != Job::kMagicLive)
            reportJobAnomaly("runAndReclaim on a non-live Job (UAF/corruption)",
                             j, j->magic, j->reclaimEnter.load(std::memory_order_relaxed),
                             (int)j->detached, (int)j->claimable, j->key,
                             (unsigned long)j->firstReclaimTid.load(std::memory_order_relaxed));
        uint32_t prev = j->reclaimEnter.fetch_add(1, std::memory_order_acq_rel);
        if (prev == 0)
            j->firstReclaimTid.store(getCurrentThreadId(), std::memory_order_relaxed);
        else
            reportJobAnomaly("DOUBLE-CONSUME: a second runAndReclaim entered the same Job",
                             j, j->magic, prev + 1, (int)j->detached, (int)j->claimable,
                             j->key,
                             (unsigned long)j->firstReclaimTid.load(std::memory_order_relaxed));
    }
#endif
    if (j->claimable) {
        // Pin the keyed Job for the duration of our access. We just popped it off a
        // deque; its map entry has not been erased yet (that happens below, at this
        // pop), so shared_from_this() is live. Holding `keep` past the CAS / run() /
        // erase keeps run()'s done.store safe even as the map ref goes away.
        std::shared_ptr<Job> keep = j->shared_from_this();
        // Torture window: after reading the claim as free, before the CAS, a
        // concurrent stealJobFor can race the same claim. Widen it under perturb.
        if (perturb_) std::this_thread::yield();
        bool expected = false;
        if (j->claimed.compare_exchange_strong(expected, true,
                                               std::memory_order_acq_rel)) {
            j->run();   // won the claim -- run the body (PhormCompileJobScope is inside run())
            reclaimKeyed(j);   // the run's vote
        }
        reclaimKeyed(j);       // the pop's vote
        return;   // `keep` drops here; Job frees when the last toucher's ref drops
    }
    // `detached` MUST be captured BEFORE run(). run()'s final `done.store(true)` is the
    // signal a stack (join) Job's owner waits on (`while (!jb.done) ...`) before it
    // returns and destroys the stack frame -- so the instant run() returns, j may
    // ALREADY be a destroyed stack slot. Reading j->detached (or anything on j) after
    // run() is then a use-after-free: a freed stack `jb` whose bytes read as detached!=0
    // would have a stack address deleted. A DETACHED (spawn) Job is
    // pool-owned -- only runAndReclaim frees it and nobody waits on its `done` to
    // reclaim -- so it stays live across run(), and only that branch may touch j after.
    const bool detached = j->detached;
    if (detached) {
        j->run();
#ifdef PHORM_POOL_JOB_TRACK
        j->magic = Job::kMagicDead;   // pool-owned: j still live here
#endif
        delete j;
    } else {
        j->run();
        // Stack (join) Job: j is potentially dangling from here on -- DO NOT touch it.
        // The perturb yield widens this window so any future post-run j-access
        // regression faults under pool-perturb instead of slipping through by luck.
        if (perturb_) wsHotPerturbYield();
    }
}

// ---------------------------------------------------------------------------
// spawnKeyed / stealJobFor -- claimable per-function backend jobs (a dependent's
// front-end comptime that executes a dep's concrete
// function drives THAT function's backend job to completion via stealJobFor, then
// serializes it). CAS-claim guarantees single execution when a normal deque stealer
// and a stealJobFor caller race for the same job; each job self-reclaims (its map
// entry erased) at its unique deque pop -- see runAndReclaim.
// ---------------------------------------------------------------------------
void WorkStealingPool::spawnKeyed(uint64_t key, std::function<void()> fn) {
    queueKeyed(registerKeyed(key, std::move(fn)));
}

std::shared_ptr<WorkStealingPool::Job> WorkStealingPool::makeKeyedJob(uint64_t key, std::function<void()> fn,
                                                                      bool claimed) {
    auto j = std::make_shared<Job>();   // shared-owned: map is the strong owner
    j->fn = std::move(fn);
    j->claimable = true;   // NOT detached: the map owns it until its pop reclaims it
    j->claimed.store(claimed, std::memory_order_relaxed);
    j->key = key;          // so runAndReclaim can erase THIS entry at the pop
    return j;
}

std::shared_ptr<WorkStealingPool::Job> WorkStealingPool::insertKeyed(const std::shared_ptr<Job>& j) {
    {
        std::lock_guard<std::mutex> lk(keyedMtx_);
        // A key is one function's (FunctionJobKey): a second job under it would make
        // stealJobFor's answer depend on which of the two `find` returns.
        if (auto it = keyedJobs_.find(j->key); it != keyedJobs_.end()) return it->second;
        // emplace, NEVER `keyedJobs_[key] = ...`: assigning would EVICT a live entry and
        // drop the map's only strong ref to a job whose raw pointer is still queued, which
        // frees it under the deque (see the keyedJobs_ comment in the header).
        keyedJobs_.emplace(j->key, j);
    }
    keyedLive_.fetch_add(1, std::memory_order_acq_rel);
    return nullptr;
}

WorkStealingPool::Job* WorkStealingPool::registerKeyed(uint64_t key, std::function<void()> fn) {
    std::shared_ptr<Job> j = makeKeyedJob(key, std::move(fn), false);
    if (std::shared_ptr<Job> live = insertKeyed(j))
        throw std::logic_error("WorkStealingPool::registerKeyed: key " + std::to_string(key) +
                               " already has a live job (claimed=" +
                               std::to_string((int)live->claimed.load()) + " done=" +
                               std::to_string((int)live->done.load()) + ")");
    return j.get();   // live until popped AND run: reclaimKeyed erases on the second of the two
}

void WorkStealingPool::queueKeyed(Job* j) {
    Tls& self = registerThisThread();
    // Read before the push: once j is on the deque a thief can pop, run and reclaim it, and
    // the map's ref is then the last, so j is freed before this thread reads it again.
    const uint64_t key = j->key;
    // Either queue carries the raw ptr; the map keeps the job alive.
    if (rankJobs_) ranked_.push(j);
    else           self.deque->push(j);
    if (perturb_) wsHotPerturbYield();   // widen the window in which a thief runs and frees j
    compileTrace("[t%lu] spawnKeyed key=%p job=%p live=%zu", getCurrentThreadId(),
                 (void*)key, (void*)j, keyedLive_.load(std::memory_order_relaxed));
    notifyWorkers(1);   // one task -> wake at most one worker
}

WorkStealingPool::StealOutcome WorkStealingPool::runKeyedHere(uint64_t key, std::function<void()> fn) {
    // Claimed before it is findable: no other thread can run it.
    std::shared_ptr<Job> j = makeKeyedJob(key, std::move(fn), true);
    if (insertKeyed(j)) return stealJobFor(key);
    compileTrace("[t%lu] runKeyedHere key=%p job=%p", getCurrentThreadId(), (void*)key, (void*)j.get());
    j->run();
    reclaimKeyed(j.get());   // the run's vote
    reclaimKeyed(j.get());   // and the pop's: it is never queued
    if (j->error) std::rethrow_exception(j->error);
    return StealOutcome::ClaimedAndRan;
}

// Take a strong ref under the map lock: it keeps the Job alive across the CAS, run(),
// AND any wait on its done latch, even if the job's pop erases the map's ref meanwhile.
std::shared_ptr<WorkStealingPool::Job> WorkStealingPool::findKeyedJob(uint64_t key) {
    std::lock_guard<std::mutex> lk(keyedMtx_);
    auto it = keyedJobs_.find(key);
    return it != keyedJobs_.end() ? it->second : nullptr;
}

bool WorkStealingPool::claimAndRunKeyed(Job& j) {
    if (perturb_) wsHotPerturbYield();   // widen the claim race vs a concurrent deque stealer
    bool expected = false;
    if (!j.claimed.compare_exchange_strong(expected, true, std::memory_order_acq_rel))
        return false;
    j.run();   // won the claim: pipeline this function on the calling thread
    reclaimKeyed(&j);   // the run's vote; the caller's shared_ptr keeps j alive
    return true;
}

// Identity-MATCHED erase, because a key may carry several in-flight jobs and each must erase
// its own entry rather than whichever one `find` happens to return.
//
// THE DECREMENT IS UNCONDITIONAL once the second vote lands. keyedLive_ is +1 per
// registerKeyed and every keyed job is popped exactly once and run exactly once, so the second
// vote is exactly-once by construction and needs no guard. Inside the identity guard, a job
// that was no longer the map's entry for its key would lose its decrement forever,
// keyedQuiescent() could never be true again, and the next
// `helpUntil([]{ return keyedQuiescent(); })` would spin until the watchdog killed the run.
void WorkStealingPool::reclaimKeyed(Job* j) {
    if (j->reclaimVotes.fetch_add(1, std::memory_order_acq_rel) != 1) return;
    std::lock_guard<std::mutex> lk(keyedMtx_);
    auto range = keyedJobs_.equal_range(j->key);
    for (auto it = range.first; it != range.second; ++it) {
        if (it->second.get() != j) continue;
        keyedJobs_.erase(it);
        break;
    }
    keyedLive_.fetch_sub(1, std::memory_order_acq_rel);
}

WorkStealingPool::StealOutcome WorkStealingPool::runOrAwaitJobFor(uint64_t key) {
    std::shared_ptr<Job> j = findKeyedJob(key);
    if (!j) return StealOutcome::Absent;
    if (claimAndRunKeyed(*j)) return StealOutcome::ClaimedAndRan;
    j->done.wait(false, std::memory_order_acquire);
    return StealOutcome::WaitedForOther;
}

WorkStealingPool::StealOutcome WorkStealingPool::stealJobFor(uint64_t key) {
    const unsigned long tid = getCurrentThreadId();
    std::shared_ptr<Job> j = findKeyedJob(key);
    if (!j) {
        // Never keyed under this key, or popped AND run already (a job claimed elsewhere stays
        // findable until its run finishes -- see reclaimKeyed). This is the diagnostic outcome:
        // a serve caller that gets Absent while its target is still un-pipelined hit the
        // never-keyed-yet race (owner's backend flood has not spawned this on-demand
        // specialization's job) -- see IRGen::awaitSpecPayload.
        compileTrace("[t%lu] stealJobFor key=%p -> ABSENT (never keyed)", tid, (void*)key);
        return StealOutcome::Absent;
    }
    if (claimAndRunKeyed(*j)) {
        compileTrace("[t%lu] stealJobFor key=%p -> CLAIM+RAN job=%p", tid, (void*)key, (void*)j.get());
        return StealOutcome::ClaimedAndRan;
    }
    // A worker (or another stealJobFor) is mid-run; help other work until it lands.
    compileTrace("[t%lu] stealJobFor key=%p -> WAIT (other owns job=%p done=%d)", tid, (void*)key,
                 (void*)j.get(), (int)j->done.load(std::memory_order_acquire));
    // Capture the shared_ptr (not a raw j) so the Job outlives its pop-reclaim
    // while we spin on its done latch.
    helpUntil([j]() { return j->done.load(std::memory_order_acquire); });
    compileTrace("[t%lu] stealJobFor key=%p -> WAIT done", tid, (void*)key);
    return StealOutcome::WaitedForOther;
}

// ---------------------------------------------------------------------------
// compilePoolDispatch -- the compile pipeline's Loop A/B fan-out entry point.
// ---------------------------------------------------------------------------
// Marks "this thread is currently inside a compile-pool job". Keyed on the JOB,
// deliberately not on thread identity: a thread already running comptime can
// join the pool via stealJobFor/helpUntil to unblock a dependency, so an
// identity check would misfire on a comptime thread that is merely helping.
// What must never happen is a TLS_ADDR executing while inside a backend job --
// pool threads get no Phorm TLS block, so the read would go through an unmapped
// slot.
thread_local int g_inCompilePoolJob = 0;

void compilePoolDispatch(int64_t count, const std::function<void(int64_t)>& body) {
    // A fan-out may run outside every CompileSession (the JIT's emit, after the program's
    // session closed), so it holds the pool itself; inside a session the hold is a count.
    WorkStealingPoolScope hold;
    WorkStealingPool::instance().parallel_for(count, [&body](int64_t i) {
        ++g_inCompilePoolJob;
        struct Leave { ~Leave() { --g_inCompilePoolJob; } } leave;
        body(i);
    });
}
