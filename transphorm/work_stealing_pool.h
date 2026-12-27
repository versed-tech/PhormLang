#pragma once

#include <transphorm/bump_arena.h>   // transphorm/bump_arena.h -- per-worker scratch arena

#include <array>
#include <atomic>
#include <cstdint>
#include <condition_variable>
#include <deque>       // shared FE-priority queue (spawnHP)
#include <exception>   // std::exception_ptr for Job exception capture
#include <functional>
#include <memory>      // std::shared_ptr / enable_shared_from_this -- keyed-job lifetime
#include <mutex>
#include <queue>       // std::priority_queue (RankedJobs)
#include <thread>
#include <unordered_map>
#include <vector>

// ============================================================================
// WorkStealingPool -- Chase-Lev work-stealing thread pool with work-first join
// ============================================================================
//
// The engine behind two-tier parallel compilation. One pool at a time carries BOTH
// across-module (Tier 1) and within-module (Tier 2) tasks; a task that waits
// on its own fan-out helps other work instead of idling, so a nested
// fork-join never parks a worker.
//
//   - **The pool lives while something is compiling.** Holds are counted
//     (acquire / release, WorkStealingPoolScope): the first creates the pool
//     and its threads, nested and concurrent compiles share it, and the LAST
//     release joins the threads and destroys it. Every CompileSession holds
//     one, and so does a fan-out (compilePoolDispatch) run outside a session,
//     such as the JIT's emit. So the program a compile produced never runs
//     beside idle workers: a sleeping worker re-scans on a 1 ms timeout, which
//     costs about a core across the workers of a process-lifetime pool.
//
//   - **Per-worker Chase-Lev deque.** Owner pushes/pops the bottom; thieves
//     steal the top. Lock-free; on x86-TSO the fence requirements are minimal
//     (one seq_cst fence in pop / one in steal). Reference: Le, Pop, Cohen &
//     Zappa Nardelli, "Correct and Efficient Work-Stealing for Weak Memory
//     Models" (2013); Chase & Lev (2005).
//
//   - **Work-first join(a, b) (Cilk / Rayon semantics).** Runs `a` inline on
//     the calling thread and advertises `b` on the local deque. If `b` is not
//     stolen it runs inline too (cheap, cache-hot). If a thief took it, the
//     caller does not idle -- it steals and runs OTHER tasks until `b`
//     completes. Balanced nesting means no cyclic waits => deadlock-free by
//     construction.
//
//   - **parallel_for = recursive range split over join.** Divide-and-conquer
//     halving down to a grain; naturally load-balances and keeps at most
//     O(log n) join frames live per thread. It is the compile pipeline's Loop
//     A/B fan-out primitive (via compilePoolDispatch).
//
//   - **Per-worker thread_local BumpArena.** Every participating thread owns
//     one arena for per-task compile scratch. The POOL never resets it -- the
//     task body owns the lifecycle (`ArenaScope scope(pool.workerArena());`
//     at the top of a per-function / per-module task). Because the arena is
//     thread_local, a stealer resetting its own arena never disturbs another
//     thread's. Correctness rule: nothing bump-allocated may outlive the task
//     (no arena pointer escapes into the persistent IR / pmod).
//
// Threads participating in the pool: the N pool worker threads plus any
// external thread that calls join()/parallel_for() (e.g. the main compile
// thread). Each registers its own deque lazily on first use, and the pool frees
// every registered deque when it is destroyed. A thread's registration names the
// pool it is for (its generation, not its address, which a later pool can reuse),
// so a thread that outlives one pool registers afresh with the next. Its arena is
// the thread's own and stays.

// --------------------------------------------------------------------
// Job: a unit of stealable work + a completion latch. Stack-allocated in
// the join() frame that owns it; the help-wait loop guarantees the frame
// outlives any thief running it.
// --------------------------------------------------------------------
// enable_shared_from_this so a worker touching a KEYED job (deque runner or
// stealJobFor waiter) can take a shared_ptr for the duration of its access:
// keyed jobs are shared_ptr-owned (the keyedJobs_ map is the strong owner). At
// the job's unique Chase-Lev pop, runAndReclaim erases the map entry (dropping
// the map's ref); the Job then dies with the LAST toucher, so a worker still in
// run()'s done.store (or a stealJobFor waiter on the done latch) keeps it alive.
// Stack join / detached spawn jobs are NOT shared-managed and never call
// shared_from_this(); the base is inert for them.
struct WorkStealingJob : public std::enable_shared_from_this<WorkStealingJob> {
    std::function<void()> fn;
    std::atomic<bool> done{false};
    // Task exceptions are CAPTURED here, never allowed to escape run() --
    // an exception escaping a stolen job's run() on a worker thread would
    // std::terminate the process (C++ rule: an exception leaving a thread's
    // top-level function). Job::run() stashes it; the owning join() rethrows
    // it at the join point on the joiner's thread, so a compiler-internal
    // `throw` surfaces as a normal diagnostic (and can be caught / fall back
    // to the interpreter) instead of a non-deterministic FAST_FAIL.
    std::exception_ptr error;
    // Detached (spawn()) jobs are heap-owned and self-free after running; a
    // structured join() Job is stack-owned (detached=false, never freed here).
    bool detached = false;
    // Claimable (spawnKeyed()) jobs may be run by a normal deque stealer OR by
    // stealJobFor(); `claimed` is the CAS both take before running, so exactly one
    // wins. Claimable jobs are never detached -- the pool's keyed map owns them.
    bool claimable = false;
    std::atomic<bool> claimed{false};
    // Never run nested inside another job's body on this thread: a thread that pops it
    // while inside one hands it to the deferred queue for a thread at job depth 0.
    // Set for a job that waits on another party (a test rendezvous), which can be the
    // very job under it on this stack.
    bool topLevelOnly = false;
    // Map key (spawnKeyed sets it) so reclaimKeyed can erase THIS job's entry --
    // identity-checked, so a re-spawn under the same key is never clobbered. Zero
    // for non-keyed jobs.
    uint64_t key = 0;
    // The work left on the longest chain of jobs that starts with this one, in the unit its
    // producer uses for all of them; read only where the pool ranks its jobs (rank-jobs).
    uint64_t rank = 0;
    // A keyed job's map entry goes when BOTH its unique pop and its single run have
    // happened; each casts one vote here and the second erases. Erasing at the pop
    // alone would drop a job that another thread had CLAIMED and was still running, so
    // stealJobFor would answer Absent ("never keyed") for work in progress.
    std::atomic<uint8_t> reclaimVotes{0};
    // Job lifecycle tracker, compiled in ONLY under -DPHORM_POOL_JOB_TRACK (a
    // deliberate debug/torture build -- absent, zero-size, zero-cost otherwise).
    // `magic` is a canary set at construction and stamped kMagicDead just before a
    // detached Job is freed; a run()/runAndReclaim seeing anything but kMagicLive
    // means the Job was freed-and-reused or its memory corrupted. `reclaimEnter`
    // counts threads reaching runAndReclaim for this Job: >1 is a double-consume.
    // Build with the macro + PHORM_POOL_PERTURB under Release+ASan to surface a
    // use-after-free of a Job (e.g. reading a stack Job after run() released its
    // owner to unwind the frame).
#ifdef PHORM_POOL_JOB_TRACK
    static constexpr uint32_t kMagicLive = 0x4A4F424CU;  // 'JOBL'
    static constexpr uint32_t kMagicDead = 0xDEADD00DU;
    uint32_t magic = kMagicLive;
    std::atomic<uint32_t> reclaimEnter{0};
    std::atomic<uint64_t> firstReclaimTid{0};
#endif
    // Run the body, capturing any exception, then set the completion latch.
    // Out-of-line in the .cpp (PhormCompileJobScope leak-tag).
    void run();
};

// Queued jobs, the highest rank first and, of equal ranks, the one queued first. A job is popped
// exactly once, as from a deque. Any thread may push and pop.
class RankedJobs {
public:
    void push(WorkStealingJob* j);
    WorkStealingJob* pop();   // nullptr when empty
    int count() const { return count_.load(std::memory_order_acquire); }

private:
    struct Entry {
        uint64_t rank;
        uint64_t sequence;
        WorkStealingJob* job;
        bool operator<(const Entry& o) const {
            return rank != o.rank ? rank < o.rank : sequence > o.sequence;
        }
    };
    std::mutex mtx_;
    std::priority_queue<Entry> queue_;
    uint64_t nextSequence_ = 0;
    std::atomic<int> count_{0};   // keeps the empty case a single load
};

class WorkStealingPool {
public:
    using Job = WorkStealingJob;   // namespace-scope, so a holder of Job* can forward-declare it

    // The live pool. Throws when no hold is open: a caller outside every compile
    // would otherwise use a pool the last release may be destroying.
    static WorkStealingPool& instance();
    // Counted holds on the pool's lifetime (see the header comment).
    static void acquire();
    static void release();

    // Run `a` and `b` potentially in parallel; return once both are done.
    // Work-first: `a` runs inline on the caller, `b` is advertised for
    // stealing and helped-to-completion. Callables are any void()-invocable.
    template <typename A, typename B>
    void join(A&& a, B&& b);

    // body(i) for each i in [0, count). Blocks until all complete; the
    // calling thread participates. `grain` is the sequential cutoff (a range
    // of <= grain items runs in a plain loop). grain==1 maximizes parallelism
    // and suits coarse per-function/per-module compile tasks.
    void parallel_for(int64_t count, const std::function<void(int64_t)>& body,
                      int64_t grain);

    // Dispatch a DETACHED, fire-and-forget task onto the pool -- the primitive
    // behind the Tier-1 across-module readiness scheduler.
    // Unlike join/parallel_for (structured fork-join, caller blocks), a spawned task
    // outlives this call: it is stolen and run by any participant, then self-frees.
    // The caller does not wait on it here -- completion is tracked by the scheduler's
    // own counters and drained via helpUntil. The task body must not outlive the state
    // it captures; the scheduler keeps that state alive until its helpUntil returns.
    void spawn(std::function<void()> fn);
    // Spawn a HIGH-PRIORITY task (a critical-path FE / Load / may-suspend module job): findWork picks it
    // ahead of local/stolen backend work, so the DAG's serial FE spine doesn't starve behind the abundant
    // backend flood. Falls back to spawn() (no priority) unless the fe-priority flag (PHORM_FE_PRIORITY) is set.
    void spawnHP(std::function<void()> fn);
    // The rank-jobs flag, read once: keyed jobs then wait in one queue every thread takes the
    // highest rank from, and a producer spawns its other jobs with spawnRanked. A thread's own
    // deque keeps what it must get back itself, join branches and plain spawns.
    bool ranksJobs() const { return rankJobs_; }
    void spawnRanked(uint64_t rank, std::function<void()> fn);

    // Keyed (claimable) per-function backend jobs -- the `stealJobFor(f)` mechanism
    // a comptime uses to drive one. `spawnKeyed` floods a
    // module's per-function backend jobs onto the pool like spawn(), but each carries
    // an opaque `key` (the compiler passes the Function* as a uintptr_t) and is
    // registered in a key->Job map. A worker running it (normal steal) and a
    // `stealJobFor(key)` caller both CAS-claim it first, so it runs EXACTLY once even
    // when a comptime drives it out of deque order. Lifetime: keyed jobs are shared_ptr
    // owned (the map is the strong owner) and SELF-RECLAIM at their unique deque pop,
    // which erases the map entry -- a `stealJobFor` waiter holds its own shared_ptr, so
    // the Job outlives the run. No bulk free.
    void spawnKeyed(uint64_t key, std::function<void()> fn);
    // How a stealJobFor(key) resolved -- returned so the caller can log WHICH path
    // fired with its own context (module/function names). `Absent` is the diagnostic
    // one: a keyed job stays in the map until its pop reclaims it, so `Absent` means the
    // key was never spawned (or already reclaimed) -- distinct from Ran/Waited where a job existed.
    // A serve that finds the target still un-pipelined AND got `Absent` is the
    // never-keyed-yet race (owner's backend flood hasn't reached this on-demand
    // specialization), not the benign already-ran case.
    enum class StealOutcome { Absent, ClaimedAndRan, WaitedForOther };
    // Ensure the job for `key` has completed: CAS-claim + run it on the calling thread
    // if unclaimed (-> ClaimedAndRan); else `helpUntil` its completion latch
    // (-> WaitedForOther); returns Absent if no job is keyed under `key`. Deadlock-free:
    // a stealJobFor target is always a DAG dependency of the caller, and the module
    // graph is acyclic.
    StealOutcome stealJobFor(uint64_t key);
    // stealJobFor WITHOUT the help: claim + run inline if unclaimed, else BLOCK until the
    // owner finishes, running nothing else meanwhile. For a caller whose correctness
    // depends on no unrelated job being nested above it on this stack while it waits --
    // the clobber-mask drive, where a helped-in CALLER of a job already on this stack
    // could only skip that callee and allocate against the conservative set instead,
    // making the output depend on scheduling. Deadlock-free on the same DAG precondition
    // as stealJobFor: the owner is running the target, and the target only ever waits
    // further DOWN the graph.
    StealOutcome runOrAwaitJobFor(uint64_t key);
    // spawnKeyed split in two, for a flood whose jobs must all be CLAIMABLE at once but may
    // only be QUEUED in dependency order. registerKeyed makes the job findable by
    // stealJobFor immediately; queueKeyed later pushes it for workers to pop. Every
    // registered job MUST be queued exactly once -- its pop is its reclaim, so an unqueued
    // one would stay in the map and keyedQuiescent() would never hold again.
    Job* registerKeyed(uint64_t key, std::function<void()> fn);
    void queueKeyed(Job* j);
    // A keyed job the CALLING thread runs at once: findable under `key` while it runs, so a
    // stealJobFor caller waits for it (WaitedForOther) instead of finding nothing. It enters
    // the map already claimed and is never queued, so no other thread can run it, and its run
    // casts both reclaim votes. If `key` already has a live job, that job is stolen instead
    // (stealJobFor) and `fn` is not run. Rethrows what `fn` threw.
    StealOutcome runKeyedHere(uint64_t key, std::function<void()> fn);
    // True once every keyed job has been reclaimed -- i.e. taken off its deque (the
    // unique Chase-Lev pop) and erased from the map. Keyed jobs SELF-RECLAIM at that
    // pop (runAndReclaim erases the entry, shared_ptr frees when the last toucher
    // drops), so there is no bulk free: the map drains itself. This is a drained-state
    // query for tests / a producer that wants to know its keyed batch fully landed --
    // NOT a precondition for freeing anything.
    bool keyedQuiescent() const {
        return keyedLive_.load(std::memory_order_acquire) == 0;
    }

    // Convenience: grain == 1.
    void parallel_for(int64_t count, const std::function<void(int64_t)>& body) {
        parallel_for(count, body, 1);
    }

    // Run other ready tasks until `done()` returns true -- the standalone form
    // of join()'s help-on-wait. A thread waiting on an external condition (e.g.
    // a DAG dependency being compiled by another worker) calls this to stay
    // productive instead of idling or burning a worker. This is the primitive
    // that makes dynamic dependency-graph scheduling (Tier-1) pool-native:
    // a task that loses the race to compile a shared dep helps instead of
    // blocking. Safe from any participating thread; registers the caller.
    void helpUntil(const std::function<bool()>& done);

    // The calling thread's per-worker scratch arena. Registers the thread on
    // first use. The caller owns reset()/ArenaScope; the pool never resets it.
    BumpArena& workerArena();

    // Number of pool worker threads (excludes external participants).
    int workerThreadCount() const { return static_cast<int>(threads_.size()); }

    // Approximate participant count (pool workers + calling thread).
    int participantCount() const { return static_cast<int>(threads_.size()) + 1; }

    WorkStealingPool();
    ~WorkStealingPool();

    WorkStealingPool(const WorkStealingPool&) = delete;
    WorkStealingPool& operator=(const WorkStealingPool&) = delete;

    // Run a found job, then reclaim it if it was a detached spawn. Uniform at every
    // run site (workerMain / helpUntil / join). Out-of-line in the .cpp.
    void runAndReclaim(Job* j);

    // The shared front half of stealJobFor / runOrAwaitJobFor: a strong ref to a job keyed
    // under `key` (nullptr = never keyed, or already popped AND run), and the claim
    // CAS that runs it on the calling thread when won.
    std::shared_ptr<Job> findKeyedJob(uint64_t key);
    // A keyed job for `fn` under `key`, already claimed when `claimed` (runKeyedHere's).
    std::shared_ptr<Job> makeKeyedJob(uint64_t key, std::function<void()> fn, bool claimed);
    // Make `j` findable under its key: nullptr when it went in, else the live job the key
    // already has (left in place).
    std::shared_ptr<Job> insertKeyed(const std::shared_ptr<Job>& j);
    bool claimAndRunKeyed(Job& j);
    // One reclaim vote (see Job::reclaimVotes); the second erases the entry and drops
    // keyedLive_. The caller must hold a strong ref to `j`.
    void reclaimKeyed(Job* j);

    // --------------------------------------------------------------------
    // WsDeque: growable Chase-Lev deque of Job*. Single owner (push/pop from
    // bottom); any number of thieves (steal from top).
    // --------------------------------------------------------------------
    class WsDeque {
    public:
        // `perturb` = torture mode (kPoolPerturb): insert yields at the narrow
        // lock-free windows so Chase-Lev races widen enough to fire under test.
        WsDeque(int64_t initialCap, bool perturb);
        ~WsDeque();

        void push(Job* j);   // owner only
        Job* pop();          // owner only; nullptr if empty / lost last-item race
        Job* steal();        // any thief; nullptr if empty / lost race

        // Approximate queued count, for DIAGNOSTICS ONLY (dumpStallDiagnostic).
        // bottom_ and top_ are read independently and move concurrently, so this is a
        // snapshot of neither instant, and it can even read negative while a thief's
        // speculative top_ increment is in flight. Never gate behavior on it -- the
        // question it answers is "is queued work sitting here with nobody running it",
        // where being off by one changes nothing.
        int64_t sizeApprox() const {
            return bottom_.load(std::memory_order_relaxed) -
                   top_.load(std::memory_order_relaxed);
        }

    private:
        const bool perturb_;
        struct Ring {
            int64_t cap;
            int64_t mask;
            std::atomic<Job*>* slots;
            explicit Ring(int64_t c)
                : cap(c), mask(c - 1), slots(new std::atomic<Job*>[c]) {}
            ~Ring() { delete[] slots; }
            Job* get(int64_t i) const {
                return slots[i & mask].load(std::memory_order_relaxed);
            }
            void put(int64_t i, Job* x) {
                slots[i & mask].store(x, std::memory_order_relaxed);
            }
            Ring* grownCopy(int64_t bottom, int64_t top) const {
                Ring* r = new Ring(cap * 2);
                for (int64_t i = top; i < bottom; ++i) r->put(i, get(i));
                return r;
            }
        };

        std::atomic<int64_t> top_{0};
        std::atomic<int64_t> bottom_{0};
        std::atomic<Ring*> ring_;
        std::vector<Ring*> retired_;   // grown-out rings, freed at destruction
    };

    // Thread-local participation state.
    struct Tls {
        WsDeque* deque = nullptr;
        int index = -1;
        uint64_t generation = 0;   // the pool `deque` belongs to; 0 = none yet
        BumpArena arena;
    };

    Tls& registerThisThread();     // idempotent per thread
    Job* findWork(Tls& self);      // local pop, else steal-scan
    void notifyWorkers(int n);     // wake up to n sleepers (bounded to the work just enqueued)
    void workerMain();
    void perturbYield();           // torture-mode yield at pool-level windows

    // Print the pool's whole scheduling state to stderr after helpUntil has spun for
    // `stalledMs` with no work found and its predicate still false -- i.e. a hang. The
    // watchdog's thread dump shows only that this frame is spinning; it cannot say WHY.
    // The fields are chosen to SEPARATE the candidate
    // causes rather than to describe the symptom: keyed jobs still mapped (with each
    // one's claimed/done flags), every deque's approximate depth, and the sleeper /
    // wake-token counts. A leaked keyedLive_ reads as keys=0 with live>0; a lost wakeup
    // reads as a non-empty deque with every worker asleep; a job whose body never
    // returns reads as claimed=1 done=0. Called at most once per re-dump interval.
    void dumpStallDiagnostic(uint64_t stalledMs, size_t helped);

    // Race-torture mode (kPoolPerturb), captured once at construction so the
    // per-task paths test a plain bool. When on: deques start tiny (constant
    // growth + last-element pop/steal contention) and yields widen every
    // narrow lock-free window. Off in production => no deque overhead, dead
    // branches.
    const bool perturb_;
    // FE-priority: route critical-path FE/Load/may-suspend module jobs to hpQueue_ (findWork drains it
    // first) so the DAG serial FE spine is not starved behind the backend flood. Cached from kFePriority
    // at pool construction (after flag-init) -> a plain bool read in the hot findWork/spawnHP paths.
    const bool fePrio_;
    const bool rankJobs_;   // ranksJobs()
    // This pool's number, unique in the process (from 1); a thread's Tls is valid
    // only for the generation it registered with.
    const uint64_t generation_;
    static std::atomic<uint64_t> nextGeneration_;
    // The lifetime holds: their count and the pool they keep, changed only under
    // holdMutex_, which the last release keeps while it destroys the pool -- so an
    // acquire racing it waits and then builds a new one rather than sharing a dying
    // one. live_ is written only under the lock; instance() reads it without.
    static std::mutex holdMutex_;
    static int holds_;
    static std::atomic<WorkStealingPool*> live_;
    static constexpr int64_t kInitialCap        = 1024;
    static constexpr int64_t kPerturbInitialCap = 2;   // force growth + 0/1-elem races

    std::vector<std::thread> threads_;

    // Published deques of all participating threads. A slot is written before
    // its index is counted usable; scanners null-check.
    static constexpr int kMaxDeques = 512;
    std::array<std::atomic<WsDeque*>, kMaxDeques> deques_{};
    std::atomic<int> dequeHigh_{0};

    // Idle/wake coordination (sleeping-pool pattern; timed wait bounds any
    // lost wakeup so a race can never wedge the pool).
    std::mutex idleMtx_;
    std::condition_variable idleCv_;
    std::atomic<int> sleepers_{0};
    // Wake tokens (guarded by idleMtx_). notifyWorkers(n) adds up to n tokens (capped so the total never
    // exceeds sleepers_ -- no stale token that spuriously wakes a future sleep); a worker woken by a token
    // consumes exactly one, so notify_one is a reliable per-task wake -- waking exactly as many workers as
    // there is new work, instead of notify_all's wake-everyone storm.
    int pendingWakes_ = 0;
    std::atomic<bool> shutdown_{false};

    // Keyed per-function backend jobs (stealJobFor). Populated by spawnKeyed, read by
    // stealJobFor, and SELF-RECLAIMED at each job's unique deque pop (runAndReclaim
    // erases the entry) -- no bulk free.
    std::mutex keyedMtx_;
    // shared_ptr owner: the map's ref keeps a keyed Job alive until its pop erases the
    // entry. The deque stores the raw Job* (lock-free); a keyed raw pointer is popped
    // exactly once (Chase-Lev), and that pop is what drops the map ref -- so the raw
    // pointer is consumed before the map ref goes, and concurrent touchers (the
    // stealJobFor claimer / latch-waiter) hold their own shared_ptr across the window.
    // MULTIMAP, so a key may carry more than one IN-FLIGHT job. With a plain map,
    // `keyedJobs_[key] = job` would EVICT a live entry, dropping the map's only strong ref
    // while that job's raw pointer still sits in a deque -- breaking the invariant above
    // and freeing a queued Job (a `bad_weak_ptr` out of `shared_from_this()` in
    // runAndReclaim).
    //
    // Keys are FunctionJobKey, never reused, so registerKeyed refuses a key that already
    // has a job: a reused key (a freed Function's address coming back for a new one) would
    // let stealJobFor find the old, finished job and return with the new function never
    // built. The multimap stays so the ownership argument above holds with no exceptions.
    std::unordered_multimap<uint64_t, std::shared_ptr<Job>> keyedJobs_;
    // Live keyed-job count: +1 per spawnKeyed, -1 at each job's unique pop. A keyed raw
    // pointer is popped exactly once, so the two are one-to-one BY CONSTRUCTION -- which
    // is why the decrement in runAndReclaim must NOT share the erase's identity guard.
    // Zero => the keyed map has fully drained (keyedQuiescent).
    std::atomic<uint64_t> keyedLive_{0};

    // FE-priority (fe-priority flag): critical-path FE/Load/may-suspend module jobs go here via spawnHP so a
    // free worker prefers one over an abundant backend job. Few (~one per module) -> a mutex FIFO is
    // fine; hpCount_ keeps findWork lock-free (a single atomic load) when the queue is empty.
    std::mutex hpMtx_;
    std::deque<Job*> hpQueue_;
    std::atomic<int> hpCount_{0};
    RankedJobs ranked_;   // empty unless ranksJobs() or spawnRanked
    // topLevelOnly jobs popped by a thread inside another job's body, waiting for a thread
    // at job depth 0 (findWork). deferredCount_ keeps the common empty case a single load.
    std::mutex deferredMtx_;
    std::deque<Job*> deferred_;
    std::atomic<int> deferredCount_{0};

    static constexpr int kSpinLimit = 2048;
};

// RAII hold on the pool's lifetime (WorkStealingPool::acquire / release).
struct WorkStealingPoolScope {
    WorkStealingPoolScope() { WorkStealingPool::acquire(); }
    ~WorkStealingPoolScope() { WorkStealingPool::release(); }
    WorkStealingPoolScope(const WorkStealingPoolScope&) = delete;
    WorkStealingPoolScope& operator=(const WorkStealingPoolScope&) = delete;
};

// ---------------------------------------------------------------------------
// compilePoolDispatch -- the compile pipeline's fan-out entry point for Loop A
// (per-function CFG+regalloc) and Loop B (per-function emit). Runs the fan-out on
// the work-stealing pool; the calling thread participates and blocks until every
// item completes.
// ---------------------------------------------------------------------------
void compilePoolDispatch(int64_t count, const std::function<void(int64_t)>& body);

// Nonzero while this thread is executing a compile-pool JOB (not merely while
// it is a pool participant -- see the definition). Read by the interpreter's
// TLS_ADDR handler, which must never fire inside one: pool threads get no
// Phorm TLS block.
extern thread_local int g_inCompilePoolJob;

// ---------------------------------------------------------------------------
// join() -- header-inline so the callables are not type-erased on the hot
// (unstolen) path.
// ---------------------------------------------------------------------------
template <typename A, typename B>
void WorkStealingPool::join(A&& a, B&& b) {
    Tls& self = registerThisThread();

    Job jb;
    jb.fn = std::function<void()>(std::forward<B>(b));
    self.deque->push(&jb);
    notifyWorkers(1);   // one advertised branch -> wake at most one helper

    // Run the first branch inline. Capture (don't propagate yet): `jb` may be
    // in flight on a worker whose run writes into our stack Job, so we MUST let
    // b finish before unwinding past `jb`. Rethrow after the join below.
    std::exception_ptr aErr;
    try {
        std::forward<A>(a)();
    } catch (...) {
        aErr = std::current_exception();
    }

    // Reclaim the advertised branch.
    Job* popped = self.deque->pop();
    if (popped == &jb) {
        jb.run();                 // never stolen -- run inline (stack Job, no reclaim)
    } else {
        if (popped) runAndReclaim(popped);   // defensive: some other job surfaced

        // `jb` was stolen (or we drained past it): help until it finishes.
        while (!jb.done.load(std::memory_order_acquire)) {
            Job* w = findWork(self);
            if (w) runAndReclaim(w);
            else   std::this_thread::yield();
        }
    }

    // Both branches are complete and `jb` is no longer referenced by any worker,
    // so unwinding is now safe. Propagate a's exception first (it ran first),
    // else b's captured one.
    if (aErr)     std::rethrow_exception(aErr);
    if (jb.error) std::rethrow_exception(jb.error);
}
