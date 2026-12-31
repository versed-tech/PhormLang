// Uncomment to compile in the __rdtsc spawn/schedule/cleanup instrumentation.
// Dumps [spawn-timing] / [sched-timing] / [sched-hits] / [cleanup-timing] to
// stderr from phorm_actor_shutdown. It is NOT enabled by any build config;
// this comment is the switch.
// #define PHORM_SPAWN_TIMING

#include <platphorm/actor_runtime.h>

#include <platphorm/actor_io_stats.h>   // the I/O path's counters and timings (actor-io-stats)
#include <platphorm/context_switch.h>
#include <platphorm/coroutine_runtime.h>   // g_currentCoro: carried with the actor across workers
#include <platphorm/fiber_seh.h>
#include <platphorm/flag_registry.h>     // kActorInvariants
#include <platphorm/heap.h>          // phorm_heap_tracked_live: the stats dump
#include <platphorm/image_run.h>          // phorm_register_actor_shutdown
#include <platphorm/noinline.h>           // PHORM_NOINLINE: reclaimDead, out of the run's gate
#include <platphorm/phorm_asan.h>         // PHORM_ASAN_BUILD; fiber switch and no-return annotations
#include <platphorm/profile_scope.h>
#include <platphorm/race_perturb.h>
#include <platphorm/runtime_callbacks.h>
#include <platphorm/runtime_flags.h>
#include <platphorm/runtime_helpers.h>
#include <platphorm/stack_danger.h>   // phormStackDangerBytes: the preemption slow path's overflow test
#include <platphorm/steady_ms.h>
#include <platphorm/symbol_resolve.h>
#include <platphorm/tls_runtime.h>   // per-worker Phorm TLS block

#include <iterator>   // std::size
#include <new>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#ifdef _MSC_VER
#include <intrin.h>   // _AddressOfReturnAddress, _mm_pause
#else
#include <immintrin.h>   // _mm_pause (spin-wait hint) on GCC/Clang
#endif
#ifdef _WIN32
#include <windows.h>
#endif

#ifdef _MSC_VER
#pragma warning (disable:4101)
#endif

// #define DEBUG_RUNTIME  // Uncomment for debug output

#ifdef DEBUG_RUNTIME
#define RUNTIME_DEBUG(fmt, ...) do { fprintf(stderr, "[RUNTIME] " fmt "\n", ##__VA_ARGS__); fflush(stderr); } while(0)
#else
#define RUNTIME_DEBUG(fmt, ...) ((void)0)
#endif

// ============================================================================
// Memory diagnostics
// ============================================================================
//
// `PHORM_DUMP_RUNTIME_STATS` env var, parsed once on first lookup:
//   unset / 0  → no dumps
//   1          → dump on shutdown only
//   N >= 2     → dump every N actor exits + on shutdown
//
// Dump shape: a single line per event with all the relevant counters,
// to make grep/awk parsing trivial. Each call captures (in order):
//   - tag          — what triggered the dump
//   - rss          — process working set (Win32) in KB
//   - peak_rss     — peak working set in KB
//   - private      — process private bytes in KB (commit charge)
//   - tracked_b    — phorm_alloc tracker live bytes
//   - tracked_n    — phorm_alloc tracker live count
//   - actors       — live actors_ map size
//   - graveyard    — graveyard_ map size (monotonic -- every actor that died abnormally adds one)
//   - exits        — cumulative actor-exit counter (monotonic)
//
// All numbers are point-in-time at the dump call; cheap to capture (no
// shard locks taken to read counts, only relaxed loads).
static std::atomic<int64_t> s_actorExitCount{0};

// Returns the dump period: 0 = none, >0 = every N actor exits + shutdown.
static int dumpPeriod() {
    // PHORM_DUMP_RUNTIME_STATS / --flag dump-runtime-stats
    static const int v = kDumpRuntimeStats.asInt();
    return v > 0 ? v : 0;
}

static void dumpRuntimeStats(ActorRuntime* rt, const char* tag) {
    size_t actorsCount = 0, graveyardCount = 0;
    if (rt) {
        actorsCount = rt->actors_.size();
        std::lock_guard<std::mutex> gl(rt->graveyardMutex_);
        graveyardCount = rt->graveyard_.size();
    }
    int64_t exits = s_actorExitCount.load(std::memory_order_relaxed);
    int64_t trackedN = 0, trackedB = 0;
    phorm_heap_tracked_live(&trackedN, &trackedB);   // the tracker's, without linking it

    size_t rssKB = 0, peakRssKB = 0, privateKB = 0;
    phorm_process_memory(&rssKB, &peakRssKB, &privateKB);

    std::fprintf(stderr,
        "[runtime-stats] tag=%s rss=%zuKB peak_rss=%zuKB private=%zuKB "
        "tracked_b=%lld tracked_n=%lld actors=%zu graveyard=%zu exits=%lld\n",
        tag, rssKB, peakRssKB, privateKB,
        (long long)trackedB, (long long)trackedN,
        actorsCount, graveyardCount, (long long)exits);
    std::fflush(stderr);
}

// Hook called from the worker exit-path after each actor cleanup. Bumps
// the exit counter and dumps stats if PHORM_DUMP_RUNTIME_STATS=N tells
// us to (every Nth exit, where N>=2; N=1 means dump every exit).
static void onActorExited(ActorRuntime* rt) {
    int64_t cnt = s_actorExitCount.fetch_add(1, std::memory_order_relaxed) + 1;
    int period = dumpPeriod();
    if (period >= 2 && (cnt % period) == 0) {
        dumpRuntimeStats(rt, "periodic");
    }
}

// ============================================================================
// Process-Global Actor State (decoupled from Interpreter); g_currentActorState
// is actor_state.cpp's
// ============================================================================

// Phorm code receives RuntimeActor* cast to int64_t — no map lookups on API boundary.
static ActorRuntime* s_runtime = nullptr;
static bool s_runtimeStarted = false;
// Run-queue shard owned by this thread, or -1 on any non-worker thread (main,
// I/O completion callers, spawning threads). Consumed by scheduleActor to keep
// a rescheduled actor on the worker that was just running it.
static thread_local int t_homeShard = -1;
// When this worker last ran its maintenance (a tick or a park's poll, steady ms), and whether a
// tick is due at its next return to the drain loop (keepsWorkerAfterSpentBudget, maintenanceTick).
static thread_local int64_t t_lastTickMs = 0;
static thread_local bool t_tickDue = false;
// The worker's NEXT SLOT (tokio's LIFO slot): the actor that the actor running here last woke,
// run by this worker as soon as the waker yields, with no queue, no lock and no wake -- a request
// and its reply between two actors stay on one core. It holds a reference on the actor. Taken at
// most kNextSlotRuns times in a row, then sent to the queue, so a ping-pong pair cannot starve the
// queue behind it (tokio caps it at 3 too).
static thread_local RuntimeActor* t_nextSlot = nullptr;
static thread_local int t_nextSlotRuns = 0;
static constexpr int kNextSlotRuns = 3;
// Whether this worker is inside its own I/O poll (parkAndPoll, maintenanceTick). The first actor
// that poll wakes takes the next slot, as tokio's driver wakes take the LIFO slot: it resumes on
// the worker that saw its readiness, not stealable, and nobody is woken for it. A second and later
// go to the shard, and one other worker is woken after the poll (wakeAfterPoll).
static thread_local bool t_inPoll = false;
// The second and later actors a poll wakes, queued on this worker's shard in one batch as the poll
// returns (flushPollBatch): one shard lock a poll rather than one a wake (13 wakes a poll at 16
// connections on a worker), as Go's netpoll injects its list. Each holds its queue entry's
// reference, taken as it joins.
static constexpr int kPollBatchMax = 64;
static thread_local RuntimeActor* t_pollBatch[kPollBatchMax];
static thread_local int t_pollBatchLen = 0;
struct InPollScope {
    ActorRuntime* rt;
    explicit InPollScope(ActorRuntime* r) : rt(r) { t_inPoll = true; }
    ~InPollScope() {
        t_inPoll = false;
        rt->flushPollBatch();
    }
};
// Whether this worker holds a searching_ count its waker took for it (wakeIdleSleeper): it was
// posted off the idle semaphore and has not reached the queues yet, so a push meanwhile wakes
// nobody else. Dropped at its first pop, or when its drain finds nothing (tokio's pre-counted
// searcher, Go's nmspinning).
static thread_local bool t_preCounted = false;
static void dropPreCount(std::atomic<int>& searching) {
    if (!t_preCounted) return;
    t_preCounted = false;
    searching.fetch_sub(1, std::memory_order_seq_cst);
}
// Whether the last actor this worker ran parked on I/O. Its next work is then a completion, which
// a POLL delivers: spinning on the run queues first only delays that poll (the reviews measured
// the spin finding work a third of the time on the echo path).
static thread_local bool t_lastParkedOnIo = false;
// Worker count the last start() resolved. Sticky across phorm_actor_shutdown
// (which deletes the runtime), so a test or diagnostic can still ask how many
// workers a finished run actually used.
static int s_startedWorkerCount = 0;


// Default actor stack size (both modes)
// Default actor stack size (16 KB). Override at launch with the
// PHORM_ACTOR_STACK_KB env var — useful for operators running heavy-
// recursion actors (higher) or tight-memory deployments with many
// concurrent actors (lower). Accepted range: 4 KB .. 1024 KB.
// Allocator rounds up to the next power of 2, so PHORM_ACTOR_STACK_KB=24
// lands in the 32 KB Treiber pool.
// An actor's death, however it dies: drop the arguments its environment owns (the body
// binds them borrowed), then free it.
static void dropActorEnv(ActorState* state) {
    phorm_run_env_drop(state->environmentPtr, state->envDropFn, "actor death");
    state->environmentPtr = 0;
    state->envDropFn = 0;
}

// Why the actor died, in words: the message its catch recorded, else what the fiber's SEH
// copied out of a C++ exception crossing JIT frames (`thrownWhat`, where a JIT actor's panic
// lands), else nothing. ONE answer for the death report, the graveyard and every monitor --
// the monitors read `exitMessage` alone and told a JIT actor's watchers an empty message
// while the report beside them printed the panic.
static std::string deathMessage(const ActorState* state) {
    if (!state->exitMessage.empty()) return state->exitMessage;
    return std::string(state->thrownWhat);
}

// One line on stderr for an actor that died of an exception or a fault, monitored or not:
// Erlang's error report. A return or a kill is not reported. Both teardown paths call it;
// it reports once. Runs on a worker or the main thread, never the dead fiber, so it may
// symbolize the fault address.
static void reportAbnormalDeath(ActorState* state) {
    if (state->deathReported) return;
    state->deathReported = true;
    if (state->exitReason != ExitReason::Exception &&
        state->exitReason != ExitReason::StackOverflow)
        return;
    char fault[600] = "";
    if (state->faultRip) {
        char sym[512];
        fiber_seh::formatModuleOffset(state->faultRip, sym, sizeof(sym));
#ifdef _WIN32
        std::snprintf(fault, sizeof(fault), " (exception 0x%08X at %s)",
                      (unsigned)state->faultCode, sym);
#else
        std::snprintf(fault, sizeof(fault), " (signal %u at %s)", (unsigned)state->faultCode, sym);
#endif
    }
    // A stack overflow needs no message (the guard in phorm_actor_check_preempt records none);
    // an exception with neither a message nor a fault says so.
    const std::string said = deathMessage(state);
    const char* message = !said.empty() ? said.c_str()
                        : state->faultRip || state->exitReason == ExitReason::StackOverflow
                                          ? nullptr
                                          : "no message was recorded";
    std::fprintf(stderr, "[actor] %s died: %s%s%s%s\n", state->name, toString(state->exitReason),
                 message ? ": " : "", message ? message : "", fault);
    std::fflush(stderr);
}

// Lazily computed + cached on first spawn (post-FlagRegistry::init): a flag can't
// be read at static-init time, so this is a function-local static, NOT a static-init
// global. First call reads kActorStackKb once and memoizes.
static size_t computeActorStackSize() {
    static const size_t sz = []() -> size_t {
        // ASan instrumentation roughly doubles per-frame stack usage (redzones,
        // shadow maintenance, longer prologues). 16 KB is enough for plain
        // builds but causes silent stack overflows in non-trivial actors under
        // ASan — bump to 64 KB so ASan builds run the same workloads. Memory
        // tradeoff is acceptable for diagnostic configurations.
#ifdef PHORM_ASAN_BUILD
        constexpr size_t DEFAULT_KB = 64;
#else
        constexpr size_t DEFAULT_KB = 16;
#endif
        constexpr size_t MIN_KB = 4;
        constexpr size_t MAX_KB = 1024;
        // PHORM_ACTOR_STACK_KB / --flag actor-stack-kb
        static const int kb = kActorStackKb.asInt();
        if (kb < 0) return DEFAULT_KB * 1024;
        if (kb < static_cast<int>(MIN_KB) || kb > static_cast<int>(MAX_KB)) {
            std::fprintf(stderr,
                "[actor-runtime] actor-stack-kb=%d out of range [%zu, %zu]; "
                "using default %zu KB\n",
                kb, MIN_KB, MAX_KB, DEFAULT_KB);
            return DEFAULT_KB * 1024;
        }
        std::fprintf(stderr,
            "[actor-runtime] actor-stack-kb=%d (override of %zu KB default)\n",
            kb, DEFAULT_KB);
        return static_cast<size_t>(kb) * 1024;
    }();
    return sz;
}

// Resolve the "auto" worker count. Single definition so the call site and
// ActorRuntime::start's own <= 0 branch cannot drift into two different
// policies. A drift there is invisible to correctness tests: actors pinned to
// one worker still compute the right answers, just serialized.
//
// Half of hardware concurrency, matching PHORM_PARALLEL_THREADS: the actor pool
// and the compile pool can both be live in one process, and neither should
// claim every core on its own.
// Run-queue policy. Compact (default) follows BEAM's default (+scl "compaction
// of load"): keep load on as few workers as possible and wake another only once
// a run queue actually builds up. Spread round-robins every non-worker push across all shards and wakes a parked
// worker whenever the target shard was EMPTY.
//
// Both axes are inverted between them: spread pushes work outward and wakes
// when a queue has least reason for another worker; compact keeps work put and
// wakes when a queue is growing. Compact is the default because spreading only
// pays when there is enough work per actor to cover the migration, and a burst
// of short-lived actors is the opposite of that -- measured on spawn+wait at 8
// workers, compact ~480k actors/s vs spread ~385k, while compute-bound 8-actor
// scaling is unchanged within noise. Spread is kept because compaction trades
// ramp-up latency for throughput, the same reason BEAM still ships +scl false.
// See erl_cmd's +scl / +swt / +sbwt.
enum class SchedPolicy { Spread, Compact };

static SchedPolicy schedPolicy() {
    static const SchedPolicy p = []() -> SchedPolicy {
        const std::string& s = kActorSched.asStr();
        if (s == "spread") return SchedPolicy::Spread;
        return SchedPolicy::Compact;   // empty / "compact" / anything else
    }();
    return p;
}

static int resolveAutoWorkerCount() {
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) return 2;              // unknowable concurrency: a modest pair
    int half = static_cast<int>(hc / 2);
    return half > 0 ? half : 1;
}

// PHORM_DEBUG_LOCKS / --flag debug-locks -- cold lock-trace gate. A function (not
// a static-init global): a flag can't be read at static-init time.
inline bool g_debugLocks() {
    static const bool on = kDebugLocks.asBool();
    return on;
}

// PHORM_ACTOR_STACK_PAINT -- 0xCD fill of each JIT fiber stack, the thing that
// makes the high-water mark readable. Same shape as g_debugLocks and for the
// same reason: a flag cannot be read at static-init time.
inline bool g_actorStackPaint() {
    static const bool on = kActorStackPaint.asBool();
    return on;
}

Flag kActorNextSlot{"actor-next-slot", FlagTier::Internal, CacheImpact::RuntimeOnly, true,
    "an actor woken by the actor running on a worker runs next on that worker, before its queue. Default ON"};

Flag kActorPollNextSlot{"actor-poll-next-slot", FlagTier::Internal, CacheImpact::RuntimeOnly, true,
    "an actor woken by a worker's own I/O poll runs next on that worker, in its next slot. Default ON"};
Flag kActorPollers{"actor-pollers", FlagTier::Internal, CacheImpact::RuntimeOnly, 0,
    "most idle workers asleep in the I/O poll at once; the rest sleep on a semaphore. 0 (default): all"};
Flag kActorIdleSleepMs{"actor-idle-sleep-ms", FlagTier::Internal, CacheImpact::RuntimeOnly, 10,
    "actor-pollers: longest a worker sleeps on the semaphore before it tries to poll again (ms)"};

Flag kActorInvariants{"actor-invariants", FlagTier::Debug, CacheImpact::RuntimeOnly, false,
    "check the actor scheduler's invariants at every switch, park, wake, entry and stack free, printing [actor-invariant] with the actor's last lifecycle events when one breaks"};

// PHORM_ACTOR_INVARIANTS -- the invariant checks and the lifecycle ring they report (below). Off,
// each site costs one predictable branch. Independent of actor-trace on purpose: a race the
// trace's per-step formatting hides still shows with the checks alone.
//
// A plain global read lazily, NOT a function-local static: it is read about ten times per message,
// and a function-local static's thread-safe initialization checks a per-thread epoch on every
// read. Relaxed, a plain load on x86; two threads resolving it at once both store the same value.
// The inline read is g_actorInvariants (actor_runtime.h).
std::atomic<int> g_actorInvariantsState{-1};   // -1 unread, else the flag

bool actorInvariantsResolve() {
    const int v = kActorInvariants.asBool() ? 1 : 0;
    g_actorInvariantsState.store(v, std::memory_order_relaxed);
    return v != 0;
}

// Race-window perturbation lives in race_perturb.h, shared with runtime_io.cpp
// (the io_select park path) so the "PERTURB ACTIVE" banner prints once, not
// once per TU.

// Trace files are per-thread to avoid interleaved output from unlocked
// multi-thread fprintf. Shared infrastructure lives in phorm_trace.h —
// runtime gated on PHORM_ACTOR_TRACE, compile-time gated on
// PHORM_TRACE_COMPILED. Filename pattern:
// <dir>/actor_trace.<pid>.<tid>.log. Multiple phorm.exe processes can
// trace concurrently without clobbering.
#include <platphorm/phorm_trace.h>
TraceCategory g_actorTraceCategory(kActorTrace, "actor_trace", /*flushEachWrite=*/false);

// Runtime toggle: call from anywhere (e.g., a single test's setup) to
// enable actor tracing for just that scope without setting PHORM_ACTOR_TRACE
// at process start. Read TraceCategory::setEnabled doc for the cache caveat.
extern "C" void phorm_actor_trace_set_enabled(int on) {
    g_actorTraceCategory.setEnabled(on != 0);
}

class TracedLock {
    std::unique_lock<std::mutex> lock_;
    const char* name_;
    const void* ptr_;
public:
    TracedLock(std::mutex& m, const char* name, const void* ptr) : name_(name), ptr_(ptr) {
        if (g_debugLocks()) actorTrace("L %s(%p) acquiring", name_, ptr_);
        lock_ = std::unique_lock<std::mutex>(m);
        if (g_debugLocks()) actorTrace("L %s(%p) acquired", name_, ptr_);
    }
    ~TracedLock() {
        if (g_debugLocks()) actorTrace("L %s(%p) released", name_, ptr_);
    }
};


// --flag actor-preempt-stats: each spent budget, by whether another actor was runnable when it
// ran out, and the time from then until the actor resumed. Printed by ActorRuntime::stop.
struct PreemptExpiryStats {
    std::atomic<int64_t> kept{};       // re-armed in place, nothing else to run (always counted)
    // not kept: no actor / stopping / not Running / queued work / the worker's maintenance due
    std::atomic<int64_t> refused[5]{};
    std::atomic<int> lastStatus{-1};
    std::atomic<int64_t> count[2]{};   // switched: [0] nothing runnable, [1] another actor runnable
    std::atomic<int64_t> ns[2]{};
};
PreemptExpiryStats g_preemptExpiryStats;

extern "C" int64_t phorm_actor_budgets_kept() {
    return g_preemptExpiryStats.kept.load(std::memory_order_relaxed);
}

extern "C" int64_t phorm_actor_budgets_ended_for_maintenance() {
    return g_preemptExpiryStats.refused[4].load(std::memory_order_relaxed);
}

ActorRuntime::ActorRuntime() {
    // IoBackend is a direct member, no initialization needed here
}

ActorRuntime::~ActorRuntime() {
    stop();
}

// Userspace-buffered fprintf is used deliberately: a per-event fflush adds
// ~50-200us of synchronization, enough to mask the races this trace exists
// to find. The buffer flushes
// automatically when full and on atexit / SEH via TraceFileRegistry.

void actorTraceWrite(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    g_actorTraceCategory.write(fmt, args);
    va_end(args);
}

// One lifecycle event of `a` into its ring (ActorDiag::life); noteLife checks the gate inline.
static void noteLifeOn(RuntimeActor* a, char what, char site) {
    ActorDiag& d = *a->diag;
    const uint32_t at = d.lifeNext.fetch_add(1, std::memory_order_relaxed);
    ActorDiag::LifeEvent& e = d.life[at % ActorDiag::kLifeEvents];
    e.what = what;
    e.site = site;
    e.tid = getCurrentThreadId();
    e.tsc = __rdtsc();
}
static inline void noteLife(RuntimeActor* a, char what, char site) {
    if (g_actorInvariants()) noteLifeOn(a, what, site);
}

// =============================================================================
// The actor framework's invariants, checked where each can break
// =============================================================================
//
// Off unless actor-invariants is set (g_actorInvariants), when each site costs one branch and an
// actor carries one null pointer (RuntimeActor::diag). On, each check compares state already at
// hand and reports nothing until it fails, and what it costs is the compares, the on-CPU mark's
// exchange at each switch, the lifecycle ring's locked increment and timestamp at each event
// (ActorDiag::life), an ActorDiag (~1.1 KB) per actor, and a global lock at every JIT fiber
// stack's allocation and free (the stack registry below). On against off on message passing
// measured within noise (+0.56% +-1.56 on one core, 2026-11-23).
//
// A failure is an [actor-invariant] line: the invariant, the thread, up to three numbers the
// invariant names, then the actor's lifecycle ring. Only the first 20 report: a broken invariant
// cascades, and the first is the one to read. None is expected; each is a runtime bug.
//
// Checks are fixed-shape (a description and three numbers, no formatting at the check) because
// some run on an actor's or a coroutine's fiber, whose 16 KB stack a formatted print could
// overflow. A failure on a fiber is queued and printed by a worker on its own stack, as soon as
// the fiber switches back (actorDrainInvariants); one on a worker prints at once.
struct InvariantReport {
    RuntimeActor* actor;
    const char* what;
    const char* where;   // a static name (the switch, entry, write or drop), or null
    uint64_t x, y, z;
    unsigned long tid;
    int n;
    std::atomic<bool> ready;
};
static constexpr int kInvariantReports = 20;
static std::atomic<int> g_invariantFailures{0};
static InvariantReport g_invariantQueue[kInvariantReports];
static std::atomic<int> g_invariantsPrinted{0};

// None without actor-invariants: an always-on check (the I/O late write) reports with no ring.
static void printLife(RuntimeActor* a) {
    if (!a->diag) return;
    const ActorDiag& d = *a->diag;
    const uint32_t next = d.lifeNext.load(std::memory_order_relaxed);
    const uint32_t from = next > ActorDiag::kLifeEvents ? next - ActorDiag::kLifeEvents : 0;
    for (uint32_t i = from; i < next; ++i) {
        const ActorDiag::LifeEvent& e = d.life[i % ActorDiag::kLifeEvents];
        std::fprintf(stderr, "[actor-invariant]   #%u %c%c thread %lu tsc %llu\n", i, e.what, e.site ? e.site : ' ',
                     e.tid, (unsigned long long)e.tsc);
    }
}

static void printInvariant(const InvariantReport& r) {
    std::fprintf(stderr,
                 "[actor-invariant] #%d on thread %lu, actor %p: %s [%s] (x=%llu/0x%llx y=%llu/0x%llx z=%llu/0x%llx)\n",
                 r.n, r.tid, (void*)r.actor, r.what, r.where ? r.where : "-", (unsigned long long)r.x,
                 (unsigned long long)r.x, (unsigned long long)r.y, (unsigned long long)r.y, (unsigned long long)r.z,
                 (unsigned long long)r.z);
    if (r.actor) printLife(r.actor);
    std::fflush(stderr);
    actorTrace("INVARIANT #%d actor %p: %s x=%llu y=%llu z=%llu", r.n, r.actor, r.what, (unsigned long long)r.x,
               (unsigned long long)r.y, (unsigned long long)r.z);
}

// Whether the calling code runs on an actor's or a coroutine's fiber stack rather than a thread's own.
static bool onFiberStack() {
    const uint8_t* here = reinterpret_cast<const uint8_t*>(&here);
    if (const ActorState* s = currentActorStateNow()) {
        if (!s->interpState && s->stackBase && here >= s->stackBase && here < s->stackTop) return true;
    }
    if (const CoroutineContext* c = currentCoroNow()) {
        if (c->stackBase && here >= c->stackBase && here < c->stackBase + getPageSize() + c->stackSize) return true;
    }
    return false;
}

// Prints every queued report not printed yet, in order. Workers call it once a fiber has switched
// back; the crash handler, so a report queued just before a fault is not lost.
void actorDrainInvariants() {
    const int queued = std::min(g_invariantFailures.load(std::memory_order_acquire), kInvariantReports);
    int printed = g_invariantsPrinted.load(std::memory_order_acquire);
    if (printed >= queued) return;
    while (printed < queued) {
        if (!g_invariantQueue[printed].ready.load(std::memory_order_acquire)) return;   // still being written
        if (g_invariantsPrinted.compare_exchange_strong(printed, printed + 1, std::memory_order_acq_rel)) {
            printInvariant(g_invariantQueue[printed]);
            ++printed;
        }
    }
    flushAllTraceFiles();
}

void actorInvariant(RuntimeActor* a, const char* what, const char* where, uint64_t x, uint64_t y, uint64_t z) {
    const int n = g_invariantFailures.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (n > kInvariantReports) return;
    InvariantReport& r = g_invariantQueue[n - 1];
    r.actor = a;
    r.what = what;
    r.where = where;
    r.x = x;
    r.y = y;
    r.z = z;
    r.tid = getCurrentThreadId();
    r.n = n;
    r.ready.store(true, std::memory_order_release);
    if (!onFiberStack()) actorDrainInvariants();
}

// The site that just made `a` Runnable, for the double-run detector (ActorDiag::onCpu).
static void noteRunnable(RuntimeActor* a, int site) {
    if (!g_actorInvariants()) return;
    a->diag->runnableSite.store(site, std::memory_order_relaxed);
    a->diag->runnableTid.store(getCurrentThreadId(), std::memory_order_relaxed);
    noteLife(a, 'R', char('0' + site));
    // Runnable means a worker may switch it in: never while one still has it switched in.
    const unsigned long on = a->diag->onCpu.load(std::memory_order_acquire);
    if (on != 0) {
        actorInvariant(a, "made Runnable while switched in (x: the site, 1 spawn 2 park probe 3 preemption 4 wake; y: the "
                          "thread it is switched in on)",
                       nullptr, uint64_t(site), on, 0);
    }
}

// Which owner (an ActorState or a CoroutineContext) holds each fiber stack in use: a stack handed
// to a second live owner, or freed by one that does not hold it, is two fibers sharing one stack.
static std::mutex g_stackOwnersMutex;
static std::unordered_map<const uint8_t*, const void*> g_stackOwners;

void claimFiberStack(const uint8_t* base, const void* owner) {
    if (!g_actorInvariants()) return;
    std::lock_guard<std::mutex> lock(g_stackOwnersMutex);
    auto [it, fresh] = g_stackOwners.emplace(base, owner);
    if (!fresh) {
        actorInvariant(nullptr, "a fiber stack handed to a second owner while the first still holds it (x: the stack; y: "
                                "the new owner; z: the old)",
                       nullptr, uint64_t(uintptr_t(base)), uint64_t(uintptr_t(owner)), uint64_t(uintptr_t(it->second)));
        it->second = owner;
    }
}

void releaseFiberStack(const uint8_t* base, const void* owner) {
    if (!g_actorInvariants()) return;
    std::lock_guard<std::mutex> lock(g_stackOwnersMutex);
    auto it = g_stackOwners.find(base);
    if (it == g_stackOwners.end()) {
        actorInvariant(nullptr, "a fiber stack freed that no owner holds, freed twice? (x: the stack; y: the freeing owner)",
                       nullptr, uint64_t(uintptr_t(base)), uint64_t(uintptr_t(owner)), 0);
        return;
    }
    if (it->second != owner) {
        actorInvariant(nullptr, "a fiber stack freed by an owner that does not hold it (x: the stack; y: the freeing "
                                "owner; z: the holder)",
                       nullptr, uint64_t(uintptr_t(base)), uint64_t(uintptr_t(owner)), uint64_t(uintptr_t(it->second)));
    }
    g_stackOwners.erase(it);
}

// Whether `rsp` lies on the actor's own stack, or on the stack of the coroutine it is inside: an
// actor that yields inside a coroutine switches out with its saved rsp on the coroutine's stack.
static bool rspOnActorStacks(const ActorState* s, const uint8_t* rsp) {
    if (rsp >= s->stackBase && rsp <= s->stackBase + s->stackSize + getPageSize()) return true;
    const CoroutineContext* c = s->currentCoro;
    return c && c->stackBase && rsp >= c->stackBase && rsp <= c->stackBase + c->stackSize + getPageSize();
}

// `a` is switched in on the calling thread; `what` describes the failure, with x this thread and y
// the one `a` is on.
static void checkOnItsThread(const RuntimeActor* a, const char* what, const char* where) {
    const unsigned long on = a->diag->onCpu.load(std::memory_order_acquire);
    const unsigned long me = getCurrentThreadId();
    if (on != me) actorInvariant(const_cast<RuntimeActor*>(a), what, where, me, on, 0);
}

// What a fiber holds as it switches back to its worker, checked at every yield and death switch:
// it runs on the thread that switched it in, it is the thread's current actor, and it is Running
// (Dead on a death or a kill).
void actorSwitchOutCheckOn(const ActorState* s, const char* where) {
    if (!s || !s->runtimeActor) return;
    RuntimeActor* a = s->runtimeActor;
    checkOnItsThread(a, "switches out on a thread other than the one that switched it in (x: this thread; y: that one)",
                     where);
    if (currentActorStateNow() != s) {
        actorInvariant(a, "switches out while the thread's current actor is another (x: the current actor's state; y: "
                          "its own)",
                       where, uint64_t(uintptr_t(currentActorStateNow())), uint64_t(uintptr_t(s)), 0);
    }
    const ActorStatus st = a->status.load(std::memory_order_acquire);
    if (st != ActorStatus::Running && st != ActorStatus::Dead) {
        actorInvariant(a, "switches out while neither Running nor Dead (x: the status, as ActorStatus)", where,
                       uint64_t(st), 0, 0);
    }
}

// The actor the calling fiber is, checked at a runtime entry: it must be switched in on this
// thread. A stale or foreign state (one read through another thread's TLS block) names the culprit
// here, before it arms, parks or switches out through another actor.
void actorEntryCheckOn(const ActorState* s, const char* where) {
    if (!s || !s->runtimeActor) return;
    checkOnItsThread(s->runtimeActor, "a runtime entry on a thread the actor is not switched in on (x: this thread; y: "
                                      "the one it is on)",
                     where);
}

// A write to an actor's wait state, which only its own fiber (or, for an interpreted actor, its
// worker) makes: the thread must be the one it is switched in on.
void actorWaitOwnerCheckOn(const RuntimeActor* a, const char* where) {
    if (!a) return;
    checkOnItsThread(a, "its wait state written from a thread it is not switched in on (x: this thread; y: the one it "
                        "is on)",
                     where);
}

// A reference drop that must not take the count below zero: the count before it, and (when
// `statusAtDrop` is given) the status at that same instant, from the one life word.
static int dropQueueRef(RuntimeActor* a, const char* where, ActorStatus* statusAtDrop) {
    ActorStatus st = ActorStatus::Created;
    const int prev = a->queueRefs.dropRef(&st);
    if (statusAtDrop) *statusAtDrop = st;
    if (prev <= 0) {
        actorInvariant(a, "a queue reference dropped below zero (x: the count before)", where, uint64_t(int64_t(prev)), 0,
                       0);
    }
    return prev;
}

// TEMPORARY (the destroy-while-suspended clobber): the same 8-qword window
// below a suspended frame's rbp, dumped at every site that could be the writer.
// One function so the three dumps are byte-comparable.
// TEMPORARY companion to the 0xCD fill at spawn: how deep the run has gone SO FAR.
// Sampling it at each checkpoint turns one total into a per-segment profile -- the
// jump between two checkpoints is what the code between them cost, which is the only
// way to attribute depth spent inside Win32/C++ frames that no Phorm hook can see.
static const uint8_t* stackWatermark(const uint8_t* stackBase, const uint8_t* stackTop) {
    const uint8_t* p = stackBase + getPageSize();
    while (p < stackTop && *p == 0xCD) ++p;
    return p;
}

void traceStackWatermark(const char* tag, const uint8_t* stackBase,
                         const uint8_t* stackTop, int detail) {
    // Requires the paint: on an unpainted stack the scan stops at the first byte
    // and would print "100% used" as though it had measured something.
    // Deliberately NOT gated on actor-trace and NOT routed through actorTrace:
    // the trace's own fiber-side fprintf frames land in the region being
    // measured, so a watermark reported under it is inflated by the instrument.
    if (!g_actorStackPaint() || !stackBase || !stackTop) return;
    const uint8_t* lo = stackBase + getPageSize();
    const uint8_t* p  = stackWatermark(stackBase, stackTop);
    std::fprintf(stderr, "[stack] %s watermark used=%lld of %lld (%.1f%%) (%d)\n",
                 tag, (long long)(stackTop - p), (long long)(stackTop - lo),
                 100.0 * (double)(stackTop - p) / (double)(stackTop - lo), detail);
}

// TEMPORARY companion to traceStackWatermark: WHICH frames own the depth. The
// consumers can be C++/Win32 frames whose only record is the return addresses
// they left behind. Keeping the qwords that point at EXECUTABLE pages is a backtrace
// that needs no unwind info. It deliberately OVER-reports -- a stale return
// address from a call that already returned still reads as code -- because the
// opposite bias would silently omit the frame being hunted.
//
// MUST run on the worker stack (the reclaim path), never from a checkpoint on
// the fiber itself: VirtualQuery plus dbghelp would push the watermark deeper
// and corrupt the very measurement this annotates.
void traceStackFrames(const char* tag, const uint8_t* stackBase,
                      const uint8_t* stackTop, int detail) {
#ifdef _WIN32
    if (!g_actorStackPaint() || !stackBase || !stackTop) return;
    const uint8_t* mark = stackWatermark(stackBase, stackTop);
    const uint8_t* p = stackTop - (reinterpret_cast<uintptr_t>(stackTop) & 7);
    for (p -= 8; p >= mark; p -= 8) {
        void* v = nullptr;
        std::memcpy(&v, p, sizeof(v));
        if (!v) continue;
        MEMORY_BASIC_INFORMATION mbi;
        if (!VirtualQuery(v, &mbi, sizeof(mbi))) continue;
        if (mbi.State != MEM_COMMIT) continue;
        const DWORD kExec = PAGE_EXECUTE | PAGE_EXECUTE_READ |
                            PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
        if ((mbi.Protect & kExec) == 0) continue;
        char sym[256];
        fiber_seh::formatModuleOffset(v, sym, sizeof(sym));
        std::fprintf(stderr, "[stack] %s frame depth=%lld ret=%p %s (%d)\n",
                     tag, (long long)(stackTop - p), v, sym, detail);
    }
#else
    // POSIX has no VirtualQuery; the executable-page test would have to come
    // from /proc/self/maps or dladdr. SAY the attribution is missing rather than
    // print nothing: an empty frame list beside a real watermark reads as "no
    // frames own this depth", which is the opposite of the truth.
    if (!g_actorStackPaint() || !stackBase || !stackTop) return;
    std::fprintf(stderr,
                 "[stack] %s frame attribution not implemented on this platform"
                 " (needs /proc/self/maps or dladdr) (%d)\n", tag, detail);
#endif
}

void traceFrameWindow(const char* tag, void* rbp) {
    if (!g_actorTraceCategory.enabled() || !rbp) return;
    for (int off = -8; off >= -64; off -= 8) {
        void* v = nullptr;
        std::memcpy(&v, static_cast<char*>(rbp) + off, sizeof(v));
        actorTrace("%s   slot[%d] = %p", tag, off, v);
    }
}

// SEH vectored handler factored into fiber_seh.{h,cpp} — actor and
// coroutine runtimes share it. install()/remove() are called from
// ActorRuntime::start / ::stop below.

// faultingOnActorFiber / faultingOnCoroutineFiber, the C++ exception
// code recognition, and the vectored handler itself all live in
// fiber_seh.cpp.


bool ActorRuntime::start(int numWorkers) {
    if (running_) return true;
    // Before any worker runs an actor: its switch-in loads them.
    phorm_preempt_slots_reserve();
    // The fiber-SEH VEH is NOT installed here anymore. It is the process-wide
    // crash chokepoint, brought up once at Runtime construction (and by the
    // conphorm harness) and kept for the process lifetime. Installing it on
    // actor start / removing it on actor stop armed diagnostics only while
    // actors ran and disarmed them process-wide afterwards.

    // Ensure I/O backend is initialized (singleton manages its own lifetime)
    if (!IoBackend::ensureInitialized()) {
        RUNTIME_DEBUG("Failed to initialize I/O backend: %s",
                      IoBackend::getErrorMessage(IoBackend::getLastError()));
        return false;
    }

    running_ = true;
    shuttingDown_ = false;

    // Determine number of workers. Same resolver the flag path uses, so
    // start(0) from any other caller cannot mean something different from
    // the default-configured runtime.
    if (numWorkers <= 0) {
        numWorkers = resolveAutoWorkerCount();
    }

    RUNTIME_DEBUG("Starting actor runtime with %d workers", numWorkers);

    // No separate I/O thread — workers poll IOCP directly (Erlang/Go model).

    // One run-queue shard per worker.
    runShards_.clear();
    runShards_.reserve(static_cast<size_t>(numWorkers));
    for (int i = 0; i < numWorkers; ++i) {
        runShards_.emplace_back(std::make_unique<RunQueueShard>());
    }

    // Start worker threads
    workersExited_ = 0;
    {
        const int k = kActorPollers.asInt();
        pollerSlots_ = k > 0 && k < numWorkers ? k : 0;
    }
    workerBusy_ = std::make_unique<WorkerBusy[]>(static_cast<size_t>(numWorkers));
    workers_.reserve(numWorkers);
    for (int i = 0; i < numWorkers; i++) {
        workers_.emplace_back(&ActorRuntime::workerLoop, this, i);
    }

    s_startedWorkerCount = numWorkers;
    return true;
}

// Everything an actor's state holds, released at its death: its argument env, the frame
// destructor's drop of the body's live locals (a JIT actor; an interpreter actor's own teardown
// does it), its stack, the state itself. The worker's reclaim and stop() both come here: an actor
// killed just before shutdown is reaped by stop(), and its locals are as live as any other's.
// It runs Phorm code (the env's drops, the frame destructor), so it runs with NO actors_ shard
// lock held: a destructor that asks about an actor in the same shard (the dying one included)
// would lock a mutex its own thread holds. It reads no RuntimeActor, which may be gone by then.
static void releaseActorState(ActorState* state) {
    dropActorEnv(state);

    // TEMPORARY: how much of the fiber stack was actually used,
    // measured rather than inferred, and WHICH frames spent it.
    // Both run here, off the fiber, where the fiber's stack
    // image is final and reading it perturbs nothing.
    // JIT actors ONLY. An interpreter actor's stackBase/stackTop
    // point at its heap CallStack, which the spawn path never
    // paints (the 0xCD fill lives in the jitMode arm) and which
    // the interpreter poisons 0xCC instead -- so the scan would
    // stop at the first byte and report "100% used" as though it
    // had measured something. And an interpreter actor's native
    // frames run on the WORKER's ~1 MB thread stack, so there is
    // no fiber budget to measure.
    if (!state->interpState) {
        traceStackWatermark("STACK_WATERMARK", state->stackBase,
                            state->stackTop, (int)state->exitReason);
        traceStackFrames("STACK_WATERMARK", state->stackBase,
                         state->stackTop, (int)state->exitReason);
    }
    if (state->interpState) {
        auto* cbs = getRuntimeCallbacks();
        if (cbs && cbs->actorDestroyInterp) {
            cbs->actorDestroyInterp(*state);
        }
    } else if (state->stackBase) {
        // Per-suspend / crash-checkpoint cleanup.
        // Natural-return death already cleared
        // currentSuspendId to -1 in the epilogue.
        phorm_actor_invoke_frame_dtor(state);
        releaseFiberStack(state->stackBase, state);
        // Overflowed stack: release outright, never re-pool
        // (spent guard + scribbled region).
        if (state->exitReason == ExitReason::StackOverflow) {
            freeJitStackUnpooled(state->stackBase, state->stackSize);
        } else {
            freeJitStack(state->stackBase, state->stackSize);
        }
    }
    state->canary = 0xDEADDEAD;
    state->~ActorState();
    phorm_free(state);
}

void ActorRuntime::stop() {
    // NOT `!running_`, for the reason stopWithin gives: a fatal stop that gave up at its
    // deadline cleared it with the workers unjoined, and the caller then deletes the runtime.
    if (!running_ && workers_.empty()) return;
    beginStop();
    for (auto& worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    finishStop();
    if (kActorPreemptStats.asBool()) {
        const PreemptExpiryStats& s = g_preemptExpiryStats;
        std::fprintf(stderr, "preempt-stats kept running: %lld spent budgets re-armed in place\n",
                     (long long)s.kept.load());
        std::fprintf(stderr, "preempt-stats not kept: %lld no actor, %lld stopping, %lld not Running (last status %d), "
                     "%lld work queued, %lld maintenance due\n", (long long)s.refused[0].load(),
                     (long long)s.refused[1].load(), (long long)s.refused[2].load(), s.lastStatus.load(),
                     (long long)s.refused[3].load(), (long long)s.refused[4].load());
        for (int w = 0; w < 2; ++w) {
            const int64_t c = s.count[w].load();
            const int64_t ns = s.ns[w].load();
            std::fprintf(stderr, "preempt-stats %s: %lld spent budgets, %.3f ms switched out, %.2f us each\n",
                         w ? "another actor runnable" : "nothing runnable", (long long)c, ns / 1e6,
                         c ? ns / 1e3 / double(c) : 0.0);
        }
    }
}

bool ActorRuntime::stopWithin(std::chrono::steady_clock::time_point deadline, int& stillBusy) {
    stillBusy = 0;
    // NOT `!running_`: an earlier stop that gave up at its deadline has already cleared it
    // and left the workers unjoined. Returning true then let the caller delete the runtime
    // over joinable std::threads -- std::terminate, after an actor's panic ran a fatal stop
    // from its own worker (which cannot wait for itself) and main later exited normally.
    if (!running_ && workers_.empty()) return true;
    // Kill first, so a parked actor is reaped instead of waited on and a running
    // one leaves at its next yield point; then the ordinary stop, with the joins
    // put behind the deadline.
    actors_.forEach([this](int64_t /*id*/, std::unique_ptr<RuntimeActor>& slot) {
        RuntimeActor* actor = slot.get();
        auto* state = static_cast<ActorState*>(actor->userData);
        if (state && state->canary != ActorState::CANARY) return;   // already cleaned up
        killActor(actor, /*unwind=*/false);
    });
    beginStop();
    const int workerCount = static_cast<int>(workers_.size());
    while (workersExited_.load(std::memory_order_acquire) < workerCount &&
           std::chrono::steady_clock::now() < deadline) {
        ioStatCount(IoStat::WakeAtStop);
        IoBackend::wakeup();   // a worker idle in its poll sees !running_ now, not at its timeout
        while (wakeIdleSleeper()) {}
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    stillBusy = workerCount - workersExited_.load(std::memory_order_acquire);
    if (stillBusy > 0) return false;
    // Every worker has left its loop, so these joins wait only for the threads to end.
    for (auto& worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    finishStop();
    return true;
}

void ActorRuntime::beginStop() {
    RUNTIME_DEBUG("Stopping actor runtime");

    // Do NOT remove the fiber-SEH vectored handler here. It is the process-wide
    // crash chokepoint, installed once at Runtime construction (crash_diag::
    // install()) and by the conphorm harness. Tearing it down on actor stop
    // would disarm crash diagnostics for everything that runs AFTER any actor
    // test: a later non-actor fault (e.g. a work-stealing compile-pool worker)
    // would die with no stack and no minidump. The handler is idempotent and cheap
    // when idle (it bails to CONTINUE_SEARCH once no actor/coro fiber is
    // current), so it stays installed for the whole process.

    shuttingDown_ = true;
    running_ = false;

    // Workers will exit on next poll timeout (100ms max) when they see !running_. The idle
    // sleepers now: a sleeper registering after this sees !running_ (parkAndPoll).
    while (wakeIdleSleeper()) {}
}

// After every worker is joined.
void ActorRuntime::finishStop() {
    workers_.clear();

    // I/O backend is a singleton - no manual shutdown needed

    // Clean up actors. Workers are joined, so we're the sole accessor (no
    // need to lock actorsMutex_): free ActorState+resources for any
    // tombstoned actors before dropping the RuntimeActor unique_ptrs, else
    // actors whose status was Dead-but-worker-cleanup-didn't-run orphan their
    // state. forEach+clear still runs under the (uncontended) per-shard locks.
    // Every mailbox's messages too, dropped once the shard locks are released.
    std::vector<Message> unreceived;
    // Each state, released after the shard locks are: releaseActorState runs Phorm code.
    std::vector<ActorState*> released;
    // The I/O ops still with the backend: withdrawn, and the kernel done with each, before the
    // actors that hold them (and the stacks their buffers are on) are freed.
    std::vector<ActorIoOp*> inFlight;
    actors_.forEach([&](int64_t /*id*/, std::unique_ptr<RuntimeActor>& actor) {
        if (actor->io.pending.load(std::memory_order_acquire)) inFlight.push_back(&actor->io);
    });
    if (!inFlight.empty()) IoBackend::actorAbandonAtShutdown(inFlight);
    actors_.forEach([&](int64_t /*id*/, std::unique_ptr<RuntimeActor>& actor) {
        actor->mailbox.drainInto(unreceived);
        auto* state = static_cast<ActorState*>(actor->userData);
        if (!state) return;
        reportAbnormalDeath(state);
        released.push_back(state);
        actor->userData = nullptr;
    });
    for (ActorState* state : released) releaseActorState(state);
    actors_.clear();
    for (const Message& m : unreceived) phorm_drop_unreceived_message(m.value, m.dropFn, m.boxed, "a mailbox at shutdown");

    // Final stats dump BEFORE clearing the graveyard / actors_ — captures
    // their peak sizes so we can compare against periodic dumps and see
    // tail-end accumulation. Comprehensive shape lives in
    // dumpRuntimeStats() at the file top.
    if (dumpPeriod() > 0) {
        dumpRuntimeStats(this, "shutdown");
    }
    // The workers have stopped: their I/O counters are final.
    ioStatsDump();

    // Drop the exit-reason graveyard along with the actor map. Without
    // this, entries from every prior actor that ever ran would carry into
    // the next run in the same process.
    {
        std::lock_guard<std::mutex> gl(graveyardMutex_);
        graveyard_.clear();
    }

    // Release every pooled fiber stack now that no worker can still
    // hand one out or take one in. Done here rather than at static
    // destruction so it's ordered against PHORM_TRACK_ALLOCS — otherwise
    // the tracker would either report the pools as "leaks" at exit or
    // die trying to free them after itself.
    drainJitStackPools();

    RUNTIME_DEBUG("Actor runtime stopped");
}

void ActorRuntime::waitForCompletion() {
    // BISECTION: when PHORM_SKIP_SCHEDULE=1, actors never run so waiting
    // for them to die would hang. Short-circuit.
    if (kSkipSchedule) return;
    // Wait until no live actors remain. anyOf stops as soon as it finds
    // a non-Dead entry, so an empty map or a fully-dead map exits fast;
    // any single live actor keeps us spinning. Weakly consistent across
    // shards — fine because we loop with a sleep, transient misobserves
    // are caught on the next pass.
    while (true) {
        bool anyAlive = actors_.anyOf([](int64_t /*id*/,
                                          std::unique_ptr<RuntimeActor>& actor) {
            return actor->status.load() != ActorStatus::Dead;
        });
        if (!anyAlive) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

#ifdef PHORM_SPAWN_TIMING
// Sub-phases of spawnActor, which the coarse breakdown showed is the single
// largest slice of a spawn (34%). Split three ways because they have completely
// different fixes: constructing RuntimeActor is object cost (two mutexes and a
// condition_variable; the mailbox ring allocates only at the first send), the
// field stores, and the map insert is a sharded lock.
struct SpawnActorSubTotals {
    uint64_t make_cy = 0;     // make_unique<RuntimeActor>
    uint64_t fields_cy = 0;   // status / userData
    uint64_t insert_cy = 0;   // actors_.insertOrAssign
    uint64_t count = 0;
};
static thread_local SpawnActorSubTotals g_spawnActorSub;
#endif

RuntimeActor* ActorRuntime::spawnActor(void* userData) {
    PROFILE("ActorRuntime::spawnActor");
#ifdef PHORM_SPAWN_TIMING
    uint64_t s0 = __rdtsc();
#endif
    auto actor = std::make_unique<RuntimeActor>();
#ifdef PHORM_SPAWN_TIMING
    uint64_t s1 = __rdtsc();
#endif
    actor->status.store(ActorStatus::Runnable);
    if (g_actorInvariants()) actor->diag = std::make_unique<ActorDiag>();
    noteRunnable(actor.get(), 1);
    actor->userData = userData;
    actor->io.owner = actor.get();
    actor->wait.owner = actor.get();
#ifdef PHORM_SPAWN_TIMING
    uint64_t s2 = __rdtsc();
#endif

    RuntimeActor* rawPtr = actor.get();
    rawPtr->id = nextActorId_.fetch_add(1, std::memory_order_relaxed);

    {
        PROFILE("ActorRuntime::spawnActor:mapInsert");
        actors_.insertOrAssign(rawPtr->id, std::move(actor));
    }
#ifdef PHORM_SPAWN_TIMING
    {
        uint64_t s3 = __rdtsc();
        g_spawnActorSub.make_cy   += (s1 - s0);
        g_spawnActorSub.fields_cy += (s2 - s1);
        g_spawnActorSub.insert_cy += (s3 - s2);
        g_spawnActorSub.count++;
    }
#endif

    RUNTIME_DEBUG("Spawned actor %p", rawPtr);

    // NOTE: caller is responsible for calling scheduleActor(rawPtr) once
    // any userData cross-links (e.g. ActorState::runtimeActor) are set.
    // Auto-scheduling here would race with another worker popping and
    // running the actor before the caller finishes wiring up state.
    return rawPtr;
}

void ActorRuntime::killActor(RuntimeActor* actor, bool unwind) {
    if (!actor) return;
    // actor-kill-unwind: a live actor that has run is woken to unwind through its
    // own drops -- its frames own what the kill must free -- and then ends as any actor does, with
    // Killed as its reason. One that never ran has no frames, and dies here as below.
    if (unwind && actorKillUnwinds()) {
        auto* state = static_cast<ActorState*>(actor->userData);
        const ActorStatus st = actor->status.load(std::memory_order_acquire);
        if (state && state->canary == ActorState::CANARY && !state->firstRun &&
            st != ActorStatus::Dead && st != ActorStatus::Created) {
            if (state->killRequested.exchange(true, std::memory_order_acq_rel)) return;   // unwinding already
            if (state->exitReason == ExitReason::Unknown) state->exitReason = ExitReason::Killed;
            actorTrace("KILL actor %p from=%s: unwinds", actor, toString(st));
            notifyActor(actor, WaitSet::Bits::Kill);
            return;
        }
    }
    // Transition to Dead from any live state — Running included. The
    // subtle race this opens (worker is mid-body when main kills) is
    // contained by the worker's park, a CAS Running→Suspended in
    // settleAfterRun after the switch: once Dead is set, that CAS fails,
    // nothing clobbers it back to Suspended, and the worker sees Dead
    // and runs cleanup. Were the Running case a
    // no-op, the actor would park in Suspended forever (a
    // waitForCompletion hang).
    //
    // ONE CAS loop from whatever status we last observed. Trying each live status in
    // a fixed order is not atomic over the set: a body that parks (Running ->
    // Suspended) between the Suspended attempt and the Running attempt fails all of
    // them, and the kill is silently lost.
    //
    // A reference is held ACROSS the transition and becomes the cleanup entry's.
    // Taken after the CAS instead, the count could reach zero between Dead and the
    // entry: the worker holding the actor sees Dead and drops the last reference,
    // then the entry's pop drops it to zero again -- two reclaimers, the second
    // freeing a stale ActorState (spawn_move's double free). Released after
    // scheduling instead, the entry's pop can drop first: not the last reference,
    // so it does not reclaim, and the release reaches zero on this thread, which
    // never reclaims -- no frame_dtor runs and a LockGuard on the killed actor's
    // fiber stays locked (a hang under load).
    //
    // The invariant: once Dead, the count never rises from zero, so exactly one
    // holder's drop reaches it. Dead with no references means that holder is already
    // reclaiming; there is nothing to kill or schedule. Live with no references is a
    // parked actor, and nothing but this kill can make it Dead meanwhile (no fiber
    // runs it; a wake makes it Runnable). Our caller holds the actor's shard lock,
    // so no reclaimer erases it while we look.
    // The reference and the Dead status are taken in ONE atomic step on the actor's life word, so
    // no reclaim can fall between them.
    ActorStatus expected = ActorStatus::Created;
    if (!actor->queueRefs.addRefAndKill(&expected)) {
        actorTrace("KILL actor %p no-op (Dead, reclaim pending)", actor);
        return;
    }
    if (expected != ActorStatus::Dead) {
        actorTrace("KILL actor %p from=%s", actor, toString(expected));
        // Stamp the reason BEFORE waking waiters / scheduling cleanup
        // so any observer that wakes on Dead sees Killed rather than
        // the default Unknown.
        auto* state = static_cast<ActorState*>(actor->userData);
        if (state && state->canary == ActorState::CANARY &&
            state->exitReason == ExitReason::Unknown) {
            state->exitReason = ExitReason::Killed;
        }
        // Wake any C++ receive() waiter — predicate reads status==Dead.
        actor->mailboxCV.notify_all();
        // Schedule a cleanup pop so a worker reaps the dead actor. This
        // is mandatory for a Suspended (parked) actor — nothing else
        // references it — and harmless for Runnable/Running, where it
        // merely adds one more run-queue entry. The RuntimeActor is
        // reclaimed by whichever holder drops the LAST live reference
        // (see RuntimeActor::queueRefs and the worker-loop reclamation
        // gate), so an extra entry can neither double-free nor leave a
        // dangling pointer.
        scheduleActorWithHeldRef(actor);
        return;
    }
    // Already Dead, so already on a cleanup path -- but a reclaimer that dropped the
    // last reference may have seen our reserve under the shard lock and backed off,
    // leaving the reaping to whoever holds the next reference. That is this entry.
    actorTrace("KILL actor %p (already Dead): cleanup entry only", actor);
    actor->mailboxCV.notify_all();
    scheduleActorWithHeldRef(actor);
}

ExitReason ActorRuntime::graveReason(int64_t id, std::string* message) {
    {
        std::lock_guard<std::mutex> gl(graveyardMutex_);
        auto it = graveyard_.find(id);
        if (it != graveyard_.end()) {
            *message = it->second.message;
            return it->second.reason;
        }
    }
    return (id > 0 && id < nextActorId_.load(std::memory_order_acquire)) ? ExitReason::Normal : ExitReason::Unknown;
}

bool ActorRuntime::isActorAlive(RuntimeActor* actor) {
    if (!actor) return false;
    return actor->status.load() != ActorStatus::Dead;
}

void ActorRuntime::send(RuntimeActor* actor, const Message& message) {
    if (!actor) return;

    {
        std::lock_guard<std::mutex> lock(actor->mailboxMutex);
        actor->mailbox.push_back(message);
    }
    // Wake a C++ thread blocked in the synchronous `receive()` path (a non-actor receiver), if
    // one waits. Independent of the actor's WaitSet wake below -- actor receivers go through the
    // WaitSet path. A waiter counts itself under the mutex before it checks the mailbox, so one
    // that checked before this push is counted by now, and one that checks after sees the push.
    if (actor->syncReceivers.load(std::memory_order_acquire) > 0) actor->mailboxCV.notify_one();

    // Route the wake through notifyActor: if the actor is parked on a
    // WaitSet that includes the Message bit, wake it; if it's parked
    // on something else (IO-only, for instance) the Message bit is
    // recorded in readyMask and the message simply sits in the mailbox
    // until the actor's resume path next checks it. Either way, no
    // stray wake-then-stale-receive bug.
    notifyActor(actor, WaitSet::Bits::Message);
}

void MessageRing::grow() {
    // Doubled (8 at the first send), the messages moved to the front in order.
    std::vector<Message> bigger(buf_.empty() ? 8 : buf_.size() * 2);
    for (size_t i = 0; i < count_; ++i) bigger[i] = buf_[(head_ + i) & (buf_.size() - 1)];
    buf_.swap(bigger);
    head_ = 0;
}

// The mailbox's oldest message, taken. Caller holds mailboxMutex and has seen it non-empty.
static void takeOldest(RuntimeActor* actor, Message& message) {
    message = actor->mailbox.front();
    actor->mailbox.pop_front();
}

bool ActorRuntime::tryReceive(RuntimeActor* actor, Message& message) {
    if (!actor) return false;

    std::lock_guard<std::mutex> lock(actor->mailboxMutex);
    if (actor->mailbox.empty()) {
        return false;
    }
    takeOldest(actor, message);
    return true;
}

bool ActorRuntime::tryReceiveOrSuspend(RuntimeActor* actor, Message& message) {
    if (!actor) return false;

    std::lock_guard<std::mutex> lock(actor->mailboxMutex);
    if (actor->mailbox.empty()) {
        // Arm the wait on Message only; the status stays Running. The fiber parks
        // when the caller switches back to its worker, and only the worker, once
        // that switch has saved the fiber's registers, moves Running to Suspended
        // (settleAfterRun). Suspended is what lets a send schedule the actor, so
        // setting it here, before the switch, let a send in between schedule it
        // and a second worker resume a context not yet saved: two threads on one
        // stack. A send before the worker's park finds the actor Running, fails
        // its Suspended->Runnable claim and leaves its bit in readyMask, which
        // the worker's park reads and reschedules on.
        actor->wait.arm(uint32_t(WaitSet::Bits::Message), 0);
        return false;
    }
    takeOldest(actor, message);
    return true;
}

bool ActorRuntime::tryReceiveOrSuspendWithTimeout(RuntimeActor* actor,
                                                    Message& message,
                                                    int64_t timeout_ms) {
    if (!actor) return false;

    // Conventional poll/wait timeout semantics (POSIX poll, Windows
    // WaitForSingleObject, Erlang `receive ... after`):
    //   timeout < 0  → block forever (= plain tryReceiveOrSuspend).
    //   timeout == 0 → non-blocking poll: probe the mailbox once and
    //                  pre-set the Timer bit in readyMask so the
    //                  caller's resume path observes a timeout without
    //                  ever context-switching back to the worker.
    //   timeout > 0  → wait up to that many ms via the deadline-tracked
    //                  suspend path below.
    if (timeout_ms < 0) {
        return tryReceiveOrSuspend(actor, message);
    }
    if (timeout_ms == 0) {
        if (tryReceive(actor, message)) return true;
        // Stage the timeout: the caller's probe (receiveTimedOut) finds Timer
        // and bails without parking. Armed as this call's wait with its
        // deadline already consumed, so the probe counts the bit as this call's.
        {
            auto tlock = timerMutexLock(timerMutex_);
            actor->wait.arm(uint32_t(WaitSet::Bits::Timer), 0);
        }
        actor->wait.readyMask.fetch_or(uint32_t(WaitSet::Bits::Timer),
                                        std::memory_order_acq_rel);
        return false;
    }

    std::lock_guard<std::mutex> lock(actor->mailboxMutex);
    if (actor->mailbox.empty()) {
        // The deadline is the CALL's, not this pass's: a wake is advisory and
        // the callers (the JIT loop, the interpreter's re-execution) come back
        // here on a spurious resume, which must not restart the timeout. Every
        // completed wait clears enabledMask, so a Timer still armed is this
        // call's own wait. Decided under timerMutex_, which the timer path
        // holds while it consumes a deadline (timerDeadline = 0).
        const uint32_t waitBits = uint32_t(WaitSet::Bits::Message) | uint32_t(WaitSet::Bits::Timer);
        auto tlock = timerMutexLock(timerMutex_);
        const bool resumed = (actor->wait.enabledMask & uint32_t(WaitSet::Bits::Timer)) != 0;
        if (resumed && actor->wait.timerDeadline == 0) {
            // The timer has fired for this call and its Timer bit and wake are
            // on the way: stay armed as we are and park for them. A Message bit
            // here is stale (the mailbox is empty under mailboxMutex, and a later
            // push notifies after it); left set, the worker's park probe would
            // reschedule at once and the actor bounce until the Timer bit lands.
            actor->wait.readyMask.fetch_and(~uint32_t(WaitSet::Bits::Message),
                                            std::memory_order_acq_rel);
            return false;
        }
        const int64_t deadline = resumed ? actor->wait.timerDeadline : steadyNowMs() + timeout_ms;
        // Arm the wait on Message+Timer; the status stays Running until the
        // worker parks the actor after the switch (tryReceiveOrSuspend says why).
        // A resumed call keeps its deadline, and its timers_ entry, which is
        // erased only by expiring, still names it.
        actor->wait.arm(waitBits, deadline);
        if (!resumed) addTimerLocked(actor, deadline, TimerKind::Receive, 0);
        return false;
    }
    takeOldest(actor, message);
    return true;
}

bool ActorRuntime::receiveTimedOut(RuntimeActor* actor) {
    WaitSet& w = actor->wait;
    if ((w.readyMask.load(std::memory_order_acquire) & uint32_t(WaitSet::Bits::Timer)) == 0) {
        return false;
    }
    // The timer consumes a deadline (timerDeadline = 0) under timerMutex_ and
    // publishes Timer only afterwards, outside it, so a message can win the call
    // in between and the bit land later, on the next wait or on none. Decided
    // here, under timerMutex_: while this call's deadline is unconsumed, its own
    // Timer bit cannot have been published, so any bit present is stale and
    // clearing it loses nothing.
    auto tlock = timerMutexLock(timerMutex_);
    if ((w.enabledMask & uint32_t(WaitSet::Bits::Timer)) != 0 && w.timerDeadline == 0) {
        return true;
    }
    w.readyMask.fetch_and(~uint32_t(WaitSet::Bits::Timer), std::memory_order_acq_rel);
    return false;
}

void ActorRuntime::armSleep(RuntimeActor* actor, int64_t deadline) {
    actorWaitOwnerCheck(actor, "arming a sleep");
    // As tryReceiveOrSuspendWithTimeout arms its deadline, under timerMutex_ (which the timer
    // path holds while it consumes one); Timer alone, so a send leaves the sleep parked.
    auto tlock = timerMutexLock(timerMutex_);
    actor->wait.arm(uint32_t(WaitSet::Bits::Timer), deadline);
    addTimerLocked(actor, deadline, TimerKind::Receive, 0);
}

bool ActorRuntime::addDeathWaiter(int64_t target, int64_t waiter) {
    bool present = false;
    actors_.visit(target, [&](std::unique_ptr<RuntimeActor>& slot) {
        // Registered even when Dead but not yet reclaimed: the reclaim drains the list and wakes it.
        std::lock_guard<std::mutex> ml(slot->monitorsMutex);
        slot->deathWaiters.push_back(waiter);
        present = true;
    });
    return present;
}

void ActorRuntime::armDeathWait(RuntimeActor* actor, int64_t deadline, bool first) {
    actorWaitOwnerCheck(actor, "arming a wait for an actor's end");
    // As armSleep, under timerMutex_: Death, and Timer with a deadline. A message does not end it.
    auto tlock = timerMutexLock(timerMutex_);
    const uint32_t bits = uint32_t(WaitSet::Bits::Death) | (deadline > 0 ? uint32_t(WaitSet::Bits::Timer) : 0u);
    actor->wait.arm(bits, deadline);
    if (first && deadline > 0) addTimerLocked(actor, deadline, TimerKind::Receive, 0);
}

void ActorRuntime::removeDeathWaiter(int64_t target, int64_t waiter) {
    actors_.visit(target, [&](std::unique_ptr<RuntimeActor>& slot) {
        std::lock_guard<std::mutex> ml(slot->monitorsMutex);
        auto& w = slot->deathWaiters;
        auto it = std::find(w.begin(), w.end(), waiter);
        if (it != w.end()) w.erase(it);
    });
}

int64_t ActorRuntime::earliestDeadlineMs() {
    return earliestDeadline_.load(std::memory_order_acquire);
}

void ActorRuntime::noteEarliestLocked() {
    earliestDeadline_.store(timers_.empty() ? 0 : timers_.begin()->first, std::memory_order_release);
}

void ActorRuntime::dropTimerLocked(RuntimeActor* actor) {
    const int64_t key = actor->timerKey.load(std::memory_order_relaxed);
    if (key == 0) return;
    timers_.erase({key, actor});
    actor->timerKey.store(0, std::memory_order_release);
    noteEarliestLocked();
}

void ActorRuntime::dropTimer(RuntimeActor* actor) {
    auto lock = timerMutexLock(timerMutex_);
    dropTimerLocked(actor);
}

void ActorRuntime::addTimerLocked(RuntimeActor* actor, int64_t deadline, TimerKind kind, uint64_t seq) {
    dropTimerLocked(actor);
    const int64_t was = earliestDeadline_.load(std::memory_order_relaxed);
    timers_.emplace(deadline, actor);
    actor->timerKey.store(deadline, std::memory_order_release);
    actor->timerKind = static_cast<uint8_t>(kind);
    actor->timerSeq = seq;
    noteEarliestLocked();
    // A parked worker's poll is clamped to the earliest deadline it saw when it parked: one
    // earlier than that would wait out the later one. Wake one to clamp again: a poller, else an
    // idle sleeper (it runs the expired timers when it wakes).
    if ((was == 0 || deadline < was) && parkedWorkers_.load(std::memory_order_acquire) > 0) {
        ioStatCount(IoStat::WakeByTimer);
        if (pollers_.load(std::memory_order_acquire) > 0 || !wakeIdleSleeper()) IoBackend::wakeup();
    }
}

void ActorRuntime::maintenanceTick(std::vector<IoCompletion>& completions) {
    t_lastTickMs = steadyNowMs();
    processExpiredTimers();   // returns at once when nothing is due
    // An actor op's completion is delivered inside the poll; `completions` holds only the
    // io_*_async API's, which no actor waits for.
    {
        InPollScope inPoll(this);
        IoBackend::poll(completions, 0);
    }
    wakeAfterPoll(static_cast<size_t>(t_homeShard));   // only a worker ticks: a shard of its own
    // A wake it took was for a parked worker, which this one is not: passed on.
    for (int w = IoBackend::lastPollWakes(); w > 0; --w) {
        ioStatCount(IoStat::WakePassedOn);
        IoBackend::wakeup();
    }
}

void ActorRuntime::processExpiredTimers() {
    int64_t now = steadyNowMs();
    // Nothing due: decided without the lock (every park comes here, most with no deadline due).
    const int64_t due = earliestDeadlineMs();
    if (due == 0 || due > now) return;
    // Each fired timer's actor; we drain timers_ under lock, then wake outside it to avoid
    // holding timerMutex_ across scheduleActor. A timer only publishes Timer and wakes: the actor
    // withdraws its own I/O op if it has one (only the owner cancels; actorIoStep).
    // `actorId` is taken here, while the entry's reference keeps the actor alive, so the
    // perturb-build detector below can ask whether it is still live without reading it.
    struct Fired { RuntimeActor* actor; int64_t actorId; };
    std::vector<Fired> fired;
    // Every entry in `fired` has its deadline consumed and holds a reference on its actor, so
    // each must be woken once and its reference dropped once. The passes below do both; if
    // anything throws on the way (in practice an allocation), this guard finishes them for the
    // entries not yet done: publish Timer and wake (a duplicate wake of a park is a spurious one,
    // which every waiter tolerates), then hand each reference to a run-queue entry (the worker
    // releases it, and reclaims a Dead actor) rather than reclaim here, where a monitor thunk
    // could run. A throw inside the guard itself ends the process, loudly, rather than strand
    // an actor whose deadline is consumed.
    struct FiredGuard {
        ActorRuntime* rt;
        const std::vector<Fired>& fired;
        size_t woken = 0;
        size_t dropped = 0;
        ~FiredGuard() {
            for (; woken < fired.size(); ++woken) {
                fired[woken].actor->wait.readyMask.fetch_or(uint32_t(WaitSet::Bits::Timer),
                                                            std::memory_order_acq_rel);
                rt->wakeIfParked(fired[woken].actor, WaitSet::Bits::Timer);
            }
            for (; dropped < fired.size(); ++dropped) rt->scheduleActorWithHeldRef(fired[dropped].actor);
        }
    } guard{this, fired};
    {
        auto lock = timerMutexLock(timerMutex_);
        while (!timers_.empty() && timers_.begin()->first <= now) {
            auto it = timers_.begin();
            const int64_t entryDeadline = it->first;
            RuntimeActor* a = it->second;
            timers_.erase(it);
            a->timerKey.store(0, std::memory_order_release);

            // An entry is dropped when its wait ends (WaitSet::reset), so it is its actor's
            // current deadline; these two checks are what a wait re-armed without a reset would
            // need. The deadline: a resumed timed receive keeps its own across a spurious wake.
            if (a->wait.timerDeadline != entryDeadline) {
                continue;
            }
            // A Read entry names the I/O registration it was made for. It must come BEFORE the
            // timerDeadline clear below: consuming the deadline on behalf of a stale entry would
            // leave the LIVE wait with no deadline, and it would never time out.
            if (a->timerKind == uint8_t(TimerKind::Read) && a->wait.deadlineSeq != a->timerSeq) {
                actorTrace("TIMER stale entry actor %p deadline=%lld registered=%llu current=%llu (skipped)",
                           a, (long long)entryDeadline,
                           (unsigned long long)a->timerSeq, (unsigned long long)a->wait.deadlineSeq);
                continue;
            }
            // Keep the actor alive past the lock: everything below runs
            // outside it, where a send or kill can wake the actor, it can
            // finish, and another worker reclaim it. A reference taken
            // here, under timerMutex_, is seen by the reclaimer's final
            // check (made under timerMutex_ too), which then backs off; our
            // drop through reapIfLast reclaims instead. Dead with no
            // references is a reclamation already under way: skip it.
            // The entry is pushed FIRST, so a failed push holds no reference.
            fired.push_back({a, a->id});
            racePerturbYield();  // expose a kill and reclaim before the claim
            if (!a->queueRefs.addRefUnlessReclaiming()) {
                fired.pop_back();
                continue;
            }
            // Mark the deadline consumed so concurrent IO completion's
            // resume path (or a duplicate timer entry) treats subsequent
            // events as stale.
            a->wait.timerDeadline = 0;
        }
        noteEarliestLocked();
    }
    // For each fired timer: publish Timer and wake. An actor with an I/O op in flight withdraws
    // it itself once it runs (actorIoStep), and waits for the op's completion when one is still
    // coming, so the Timer bit is always there to explain an abort it caused.
    // A fired entry's actor must still be live when this loop touches it outside timerMutex_:
    // gone from the map means reclaimed, and the touch is a use after free. The actor is not
    // read, only named, since it may be gone.
    auto reportIfReclaimed = [this](const Fired& f, const char* where) {
        if (g_actorInvariants() && !actors_.visit(f.actorId, [](std::unique_ptr<RuntimeActor>&) {})) {
            actorInvariant(nullptr, "a fired timer's actor was reclaimed while the timer still held it (x: the actor; y: "
                                    "its id)",
                           where, uint64_t(uintptr_t(f.actor)), uint64_t(f.actorId), 0);
        }
    };
    for (; guard.woken < fired.size(); ++guard.woken) {
        const Fired& f = fired[guard.woken];
        reportIfReclaimed(f, "the Timer publish");
        racePerturbYield();  // expose a message winning after the deadline was consumed
        // notifyActor's rule: only the source which actually set the bit owns the wake.
        const uint32_t prev = f.actor->wait.readyMask.fetch_or(
            uint32_t(WaitSet::Bits::Timer), std::memory_order_acq_rel);
        racePerturbYield();  // expose the wake-after-re-arm window
        reportIfReclaimed(f, "the wake");
        if (!(prev & uint32_t(WaitSet::Bits::Timer))) {
            wakeIfParked(f.actor, WaitSet::Bits::Timer);
        }
    }
    // The references, after every wake: reclaiming here can run an actor's monitor thunks,
    // which would otherwise delay the wakes still to come.
    // The index advances BEFORE the drop: reapIfLast's decrement comes first, so a throw from
    // its cleanup must not leave this reference for the guard to release a second time.
    while (guard.dropped < fired.size()) reapIfLast(fired[guard.dropped++].actor);
}


void ActorRuntime::registerReadDeadline(RuntimeActor* actor, int64_t deadline_ms) {
    actorWaitOwnerCheck(actor, "registering a read deadline");
    // The wait is armed (IoComplete); Timer goes on top. The fields are written under
    // timerMutex_, which the timer reads them under: a wait armed and timed out before this
    // returns is still told apart by its seq.
    const uint64_t seq = ++actor->deadlineSeqDrawn;
    auto lock = timerMutexLock(timerMutex_);
    actor->wait.enabledMask |= uint32_t(WaitSet::Bits::Timer);
    actor->wait.deadlineSeq = seq;
    actor->wait.timerDeadline = deadline_ms;
    addTimerLocked(actor, deadline_ms, TimerKind::Read, seq);
}

Message ActorRuntime::receive(RuntimeActor* actor) {
    if (!actor) return Message();

    std::unique_lock<std::mutex> lock(actor->mailboxMutex);

    // Counted under the mutex, before the first check (send says why that ordering matters).
    actor->syncReceivers.fetch_add(1, std::memory_order_acq_rel);
    actor->mailboxCV.wait(lock, [actor]() {
        return !actor->mailbox.empty() || actor->status.load() == ActorStatus::Dead;
    });
    actor->syncReceivers.fetch_sub(1, std::memory_order_acq_rel);

    if (actor->status.load() == ActorStatus::Dead || actor->mailbox.empty()) {
        return Message();
    }

    Message message = actor->mailbox.front();
    actor->mailbox.pop_front();
    return message;
}

void ActorRuntime::closeSocket(SocketHandle socket) {
    IoBackend::closeSocket(socket);
}

// Synchronous I/O operations (for non-actor contexts)
// Delegate to IoBackend

SocketHandle ActorRuntime::syncAccept(SocketHandle listenSocket) {
    return IoBackend::syncAccept(listenSocket);
}

size_t ActorRuntime::pendingIoCount() const {
    return pendingIo_.load();
}

#ifdef PHORM_SPAWN_TIMING
// ---- Schedule/cleanup counters (see phorm_schedule_timing_dump) ----
// Per-producer thread totals for scheduleActor (push + wake fast paths).
struct ScheduleSubTotals {
    // Time buckets (rdtsc deltas).
    uint64_t shardLock_cy = 0;      // push into run-queue shard
    uint64_t wakeupSkip_cy = 0;     // took a fast-path skip (any of 3 reasons)
    uint64_t wakeupPost_cy = 0;     // actually called IoBackend::wakeup()

    // Hit counters (no timing — tells us which fast-path ran).
    uint64_t pushCount = 0;
    uint64_t wasEmptyHits = 0;      // shard was empty → candidate for wake
    uint64_t parkedZeroSkips = 0;   // wasEmpty but no worker parked
    uint64_t dedupeSkips = 0;       // wasEmpty, parked>0, but pending already
    uint64_t posts = 0;             // wasEmpty, parked>0, claimed → syscall
};
static thread_local ScheduleSubTotals g_schedTotals;

// Cross-thread worker-side cleanup totals. Scheduled from workers, so
// aggregated via atomics across all worker threads.
static std::atomic<uint64_t> g_cleanup_visitErase{0};
// onActorExited alone. Split out because "visitErase" is really
// total-minus-freeState -- a catch-all that also covers the monitor-thunk loop
// and this hook, so it cannot be read as "the map erase costs X".
static std::atomic<uint64_t> g_cleanup_exitHook{0};
static std::atomic<uint64_t> g_cleanup_freeState{0};
static std::atomic<uint64_t> g_cleanup_count{0};
#endif

static void actorRuntimeCallback(RuntimeActor& runtimeActor);   // an actor's run: switch in, and back

void ActorRuntime::workerLoop(int workerId) {
    RUNTIME_DEBUG("Worker %d started", workerId);
    // Counted on the way out, however the loop is left, for stopWithin.
    struct ExitMark {
        std::atomic<int>& exited;
        ~ExitMark() { exited.fetch_add(1, std::memory_order_release); }
    } exitMark{workersExited_};
    // Publish our shard so reschedules issued FROM this worker land back here
    // instead of round-robinning to an arbitrary shard. See scheduleActor.
    t_homeShard = static_cast<int>(static_cast<size_t>(workerId) % runShards_.size());
    // A worker runs JIT actor/coroutine fibers; give it its own signal alt stack
    // so the fiber-fault crash handler can run even when a fiber overflows or a
    // JIT frame corrupts RSP (else the fault is delivered with no stack -> the
    // process dies silently without a report). See fiber_seh::installThreadAltStack.
    fiber_seh::installThreadAltStack();
    ioStatMarkWorkerThread();

    // This worker's Phorm TLS block, held for the whole worker lifetime.
    // Allocated HERE rather than lazily on first TLS_ADDR: an actor fiber that
    // has not touched a threadlocal yet must still find a valid block the
    // moment it starts running on this worker. A `threadlocal` follows the
    // WORKER, so a fiber that yields and resumes elsewhere legitimately sees a
    // different instance -- that is the intended resource-local meaning, not a
    // bug.
    struct TlsWorkerScope {
        TlsWorkerScope()  { phorm_tls_thread_enter(); }
        ~TlsWorkerScope() { phorm_tls_thread_exit(); }
    } tlsScope;

    // WARM THE ALLOCATOR ON THIS WORKER'S OWN STACK, before any fiber runs on it.
    // The first heap allocation on a thread builds that thread's PhormAllocator heap
    // (a ThreadHeap, its first segment reserved and committed through the OS). Left
    // lazy it lands on whichever ACTOR FIBER allocates first, which pays it out of a
    // 16 KB budget rather than this thread's ~1 MB. Spending it here makes that cost
    // the pool's, once.
    // Two distinct lazy initialisations, both per-thread, both otherwise charged
    // to the first fiber: the Phorm allocator's heap (above), and the UCRT's
    // per-thread data, allocated on the first CRT call: another ~900 bytes of stack.
    // snprintf is the cheapest call that touches it.
    {
        void* warm = phorm_alloc(64);
        phorm_free(warm);
        char crtWarm[32];
        std::snprintf(crtWarm, sizeof(crtWarm), "%d", workerId);
    }

    std::vector<IoCompletion> completions;
    completions.reserve(64);

    const size_t numShards = runShards_.size();
    const size_t homeShard = static_cast<size_t>(workerId) % numShards;
    int popsSinceTick = 0;
    t_lastTickMs = steadyNowMs();   // nothing is overdue at a worker's start

    while (running_ && !shuttingDown_) {
        // Drain the run queue — run all ready actors before polling I/O.
        // Sharded: each worker has its own home shard; when that's empty
        // it scans outward (home, home+1, ...) and steals from the first
        // non-empty shard it finds.
        while (running_) {
            size_t fromShard = homeShard;
            if (++popsSinceTick >= kTickPops || t_tickDue) {
                popsSinceTick = 0;
                t_tickDue = false;
                maintenanceTick(completions);
            }
            RuntimeActor* actor = takeNextSlot();
            if (actor) {
                actorTrace("POP actor %p from the next slot", actor);
                dropPreCount(searching_);
            } else {
                actor = popRunnable(homeShard, fromShard);
                if (!actor) {
                    if (t_preCounted) ioStatCount(IoStat::IdleWokenFoundNothing);
                    dropPreCount(searching_);
                    break;
                }
                actorTrace("POP actor %p from queue", actor);
                dropPreCount(searching_);   // before the pass-on: a woken worker wakes the next
                wakeForQueuedWork(fromShard);
            }

            // CAS: Runnable → Running. Only one worker succeeds.
            ActorStatus expected = ActorStatus::Runnable;
            bool killedBeforeRun = false;
            if (actor->status.compare_exchange_strong(expected, ActorStatus::Running)) {
                if (g_actorInvariants()) actor->diag->runTid.store(getCurrentThreadId(), std::memory_order_release);
                noteLife(actor, 'X', 0);
            } else {
                actorTrace("CAS FAIL actor %p (status=%s)", actor, toString(expected));
                if (expected != ActorStatus::Dead) {
                    // Another worker owns this actor (Running) or it was
                    // requeued — release the reference this run-queue entry
                    // carried and move on. The owner, or a later entry,
                    // reaches the reclamation gate at its own last drop.
                    dropQueueRef(actor, "a run entry for an actor not Runnable", nullptr);
                    continue;
                }
                // Actor was killed externally (killActor pushed a Dead actor
                // onto the queue for cleanup). Skip its run and fall
                // through to the cleanup branch below.
                killedBeforeRun = true;
            }

            if (!killedBeforeRun) {
                workerBusy_[workerId].running.store(true, std::memory_order_relaxed);
                // The run, here in the loop's frame with actorRuntimeCallback (static, called
                // once) in it: the switch back from the actor returns into the loop itself, one
                // mispredicted return where a run function and the callback each added one. A
                // worker never changes threads, so its thread_local reads around the switch are
                // safe in one frame.
                actorTrace("RUN actor %p", actor);
                try {
                    PROFILE("ActorRuntime::runCallback");
                    actorRuntimeCallback(*actor);
                } catch (const std::exception& e) {
                    actorTrace("EXCEPTION actor %p: %s", actor, e.what());
                    // Stamp the reason BEFORE the status transition so any observer that wakes on
                    // Dead (a future monitor() etc.) sees a populated exitReason. The interpreter
                    // path already stamps inside its own catch, but JIT-mode actors that throw
                    // past their fiber land here without having been touched: the catch-all.
                    auto* thrown = static_cast<ActorState*>(actor->userData);
                    if (thrown && thrown->canary == ActorState::CANARY &&
                        thrown->exitReason == ExitReason::Unknown) {
                        thrown->exitReason = ExitReason::Exception;
                        thrown->exitMessage = e.what();
                    }
                    actor->status.store(ActorStatus::Dead);
                }
                workerBusy_[workerId].running.store(false, std::memory_order_release);
            }

            auto* state = static_cast<ActorState*>(actor->userData);
            if (state && state->canary != ActorState::CANARY) {
                actorInvariant(actor, "its state's canary is dead after its run (x: the worker's index)", nullptr,
                               uint64_t(workerId), 0, 0);
                actor->status.store(ActorStatus::Dead);
                // Corrupt ActorState — skip the cleanup teardown (it would
                // deref the dead-canary state) but still release this entry's
                // reference. "Should never happen" diagnostic path.
                dropQueueRef(actor, "a dead canary", nullptr);
                continue;
            }
            settleAfterRun(actor, killedBeforeRun);
            reapIfLast(actor);
        }

        if (!running_) break;
        if (!t_lastParkedOnIo && spinForWork(homeShard)) continue;  // back to drain loop
        parkAndPoll(workerId, homeShard, completions);
    }
    dropPreCount(searching_);   // woken at stop
    // An actor left in the next slot goes back to a queue, with the slot's reference.
    if (RuntimeActor* left = t_nextSlot) {
        t_nextSlot = nullptr;
        pushRunEntry(left, false);
    }

    RUNTIME_DEBUG("Worker %d stopped", workerId);
}

RuntimeActor* ActorRuntime::takeNextSlot() {
    RuntimeActor* actor = t_nextSlot;
    if (!actor) {
        t_nextSlotRuns = 0;
        return nullptr;
    }
    t_nextSlot = nullptr;
    if (t_nextSlotRuns < kNextSlotRuns) {
        ++t_nextSlotRuns;
        return actor;
    }
    // Its turn is used up: to the back of this worker's queue (the slot's reference with it).
    t_nextSlotRuns = 0;
    pushRunEntry(actor, false);
    return nullptr;
}

void ActorRuntime::scheduleWoken(RuntimeActor* actor, bool heldRef) {
    static const bool slotOn = kActorNextSlot.asBool();
    static const bool pollSlotOn = kActorPollNextSlot.asBool();
    // A wake made by this worker's own poll: the first takes the empty slot (t_inPoll says why),
    // the rest join the poll's batch for this worker's shard.
    if (pollSlotOn && t_inPoll && t_homeShard >= 0) {
        if (!heldRef) actor->queueRefs.fetch_add(1, std::memory_order_acq_rel);   // the slot's or the queue entry's
        if (t_nextSlot == nullptr) {
            t_nextSlot = actor;
            actorTrace("NEXT_SLOT actor %p (from this worker's poll)", actor);
            return;
        }
        if (t_pollBatchLen == kPollBatchMax) flushPollBatch();
        t_pollBatch[t_pollBatchLen++] = actor;
        actorTrace("POLL_BATCH actor %p", actor);
        return;
    }
    // Otherwise only for a wake made by an actor body on a worker: a wake from a timer or a
    // thread outside the runtime has no actor about to yield here. A spawn never comes here (a
    // spawned actor must not wait for its spawner to yield: pushRunEntry says why).
    if (!slotOn || g_currentActorState == nullptr || t_homeShard < 0) {
        if (heldRef)
            scheduleActorWithHeldRef(actor);
        else
            scheduleActor(actor);
        return;
    }
    if (!heldRef) actor->queueRefs.fetch_add(1, std::memory_order_acq_rel);   // the slot's reference
    RuntimeActor* displaced = t_nextSlot;
    t_nextSlot = actor;
    actorTrace("NEXT_SLOT actor %p (displaced %p)", actor, displaced);
    // The one it displaces is queued where any worker can take it, with the slot's reference.
    if (displaced) pushRunEntry(displaced, false);
}

// The next runnable actor: the home shard first, then outward (home, home+1, ...),
// stealing from the first non-empty shard; null when every shard is empty. `fromShard`:
// the shard it came from.
RuntimeActor* ActorRuntime::popRunnable(size_t homeShard, size_t& fromShard) {
    const size_t numShards = runShards_.size();
    for (size_t step = 0; step < numShards; ++step) {
        size_t idx = (homeShard + step) % numShards;
        RunQueueShard& s = *runShards_[idx];
        // Lock-free reject first. Taking s.mtx merely to observe that a
        // shard is EMPTY would make every idle worker acquire all N shard
        // mutexes per scan pass, so N workers scanning produce N*N
        // acquisitions per pass against a producer trying to push.
        // size_ is the hint maintained under the same
        // mutex on push and pop; a stale read costs at most one missed
        // pass (we re-scan immediately), and the authoritative
        // emptiness check still happens below under the lock.
        if (s.size_.load(std::memory_order_acquire) <= 0) continue;
        auto lock = shardMutexLock(s.mtx);
        if (s.queue.empty()) continue;
        RuntimeActor* actor = s.queue.front();
        s.queue.pop_front();
        s.size_.store(static_cast<int>(s.queue.size()), std::memory_order_release);
        // Pop-side scaling-bottleneck amplifier (active under
        // PHORM_RACE_PERTURB). Pair with the push-side yield
        // in scheduleActor().
        racePerturbYield();
        fromShard = idx;
        return actor;
    }
    return nullptr;
}

// Wake one parked worker when work is still queued in ANY shard after a pop. A burst of pushes
// posts one wakeup between them (wakePending_), so it wakes ONE worker, and the pushes that
// skipped theirs count on that worker to drain them -- which it does not when the actor it takes
// never blocks: the rest would wait out a parked worker's 100 ms poll. So every pop carries the wake
// on, the hand-offs the reference schedulers make:
//   a worker that just came off the idle path (spin or park) took its first actor: a woken
//     worker passes the wake on, and a burst wakes as many workers as it has actors (Go:
//     resetspinning -> wakep);
//   a running worker popped again (a preempted actor resumed, the next in its queue): work is
//     waiting somewhere while workers sleep (BEAM: wakeup_other). Its own pushes skip the wake
//     (pushedToOwnShard), and so does a compact push while any worker is awake -- awake is not
//     free: a worker running an actor that never blocks pops only its own shard, and a burst
//     pushed to the others just after its off-idle check would wait out that actor. Its own
//     shard alone is not the question.
// One actor preempted over and over, with every shard empty, wakes nobody: the storm the
// own-shard skip exists to prevent does not arise.
void ActorRuntime::wakeForQueuedWork(size_t fromShard) {
    // The cheap reasons first, before the scan: nobody to wake, or a worker already searching.
    const int parked = parkedWorkers_.load(std::memory_order_acquire);
    if (parked == 0 || searching_.load(std::memory_order_acquire) > 0) return;
    bool queued = false;
    for (size_t k = 0; !queued && k < runShards_.size(); ++k)
        queued = runShards_[k]->size_.load(std::memory_order_acquire) > 0;
    actorTrace("WAKE_CHECK from=%zu queued=%d parked=%d", fromShard, (int)queued, parked);
    if (!queued) return;
    postWake(IoStat::WakeForQueued);
}

bool ActorRuntime::postWake(IoStat site) {
    if (wakeIdleSleeper()) {
        actorTrace("WAKE_POST idle sleeper");
        ioStatCount(site);
        return true;
    }
    // No sleeper registered: the pollers. None either, and the parked worker this wake is for
    // registers after this load, so its rescan sees the work (the members' comment says why).
    if (pollerSlots_ > 0 && pollers_.load(std::memory_order_seq_cst) == 0) return false;
    if (wakePending_.exchange(true, std::memory_order_acq_rel)) {
        actorTrace("WAKE_SKIP pending");
        return false;
    }
    actorTrace("WAKE_POST");
    ioStatCount(site);
    IoBackend::wakeup();
    return true;
}

bool ActorRuntime::wakeIdleSleeper() {
    int n = idleSleepers_.load(std::memory_order_seq_cst);
    while (n > 0) {
        if (idleSleepers_.compare_exchange_weak(n, n - 1, std::memory_order_seq_cst)) {
            searching_.fetch_add(1, std::memory_order_seq_cst);   // the sleeper's, until it pops
            ioStatCount(IoStat::IdleSemPosts);
            idleSem_.post();
            return true;
        }
    }
    return false;
}

bool ActorRuntime::takePollerSlot() {
    if (pollerSlots_ <= 0) {
        pollers_.fetch_add(1, std::memory_order_seq_cst);
        return true;
    }
    int n = pollers_.load(std::memory_order_relaxed);
    while (n < pollerSlots_) {
        if (pollers_.compare_exchange_weak(n, n + 1, std::memory_order_seq_cst)) return true;
    }
    return false;
}

// A registered sleeper leaving without a post of its own: its registration if a waker has not
// claimed every one, else the post claimed for it, which comes with a searching_ count.
void ActorRuntime::leaveIdleSleep() {
    int n = idleSleepers_.load(std::memory_order_seq_cst);
    while (n > 0) {
        if (idleSleepers_.compare_exchange_weak(n, n - 1, std::memory_order_seq_cst)) return;
    }
    idleSem_.waitFor(-1);
    t_preCounted = true;
}

void ActorRuntime::sleepIdle(int timeoutMs) {
    static const int boundFlag = kActorIdleSleepMs.asInt();
    const int bound = boundFlag > 0 ? boundFlag : 10;
    if (idleSem_.waitFor(timeoutMs < bound ? timeoutMs : bound)) {
        t_preCounted = true;
    } else {
        ioStatCount(IoStat::IdleSemTimeouts);
        leaveIdleSleep();
    }
}

// After this worker's own poll: the first actor it woke is in the next slot, and wakes nobody;
// any more it woke are on its shard, so one other worker is woken for them (tokio notifies
// another worker only when more than one task is queued).
// The poll's batch onto this worker's shard, under one lock. No wake here: a worker's push to its
// own shard wakes nobody (pushRunEntry, fast path 0), and wakeAfterPoll wakes one other worker
// for what the poll queued.
void ActorRuntime::flushPollBatch() {
    const int n = t_pollBatchLen;
    if (n == 0) return;
    t_pollBatchLen = 0;
    RunQueueShard& s = *runShards_[static_cast<size_t>(t_homeShard)];
    {
        auto lock = shardMutexLock(s.mtx);
        for (int i = 0; i < n; ++i) s.queue.push_back(t_pollBatch[i]);
        // Sequentially consistent, as pushRunEntry's size store (it says why).
        s.size_.store(static_cast<int>(s.queue.size()), std::memory_order_seq_cst);
        racePerturbYield();
    }
    actorTrace("PUSH_BATCH %d actors shard=%d", n, t_homeShard);
}

void ActorRuntime::wakeAfterPoll(size_t homeShard) {
    static const bool pollSlotOn = kActorPollNextSlot.asBool();
    if (!pollSlotOn) return;
    if (runShards_[homeShard]->size_.load(std::memory_order_acquire) > 0) wakeForQueuedWork(homeShard);
}

// The actor's state after its run: dead (completed or killed), parked on its WaitSet,
// rescheduled after a preemption.
void ActorRuntime::settleAfterRun(RuntimeActor* actor, bool killedBeforeRun) {
    auto* state = static_cast<ActorState*>(actor->userData);
    // Settled only once its fiber is off every CPU: the worker that ran it cleared the mark as the
    // switch came back.
    if (g_actorInvariants() && !killedBeforeRun) {
        actorDrainInvariants();   // what the fiber queued during the run, printed on this worker's stack
        const unsigned long on = actor->diag->onCpu.load(std::memory_order_acquire);
        if (on != 0) {
            actorInvariant(actor, "settled after its run while switched in (y: the thread it is on)", nullptr, 0, on, 0);
        }
        // Settled by the worker that ran it: another worker here is acting on a run it never made.
        const unsigned long ran = actor->diag->runTid.load(std::memory_order_acquire);
        const unsigned long me = getCurrentThreadId();
        if (ran != me) {
            actorInvariant(actor, "settled by a worker other than the one that ran it (x: this thread; y: that one)",
                           nullptr, me, ran, 0);
        }
    }
    // Snapshot the WaitSet state. If the actor parked itself
    // inside its run (via tryReceiveOrSuspend* or the
    // io_read_tmo submit path), enabledMask is non-zero.
    uint32_t enabled = actor->wait.enabledMask;
    t_lastParkedOnIo = !killedBeforeRun && (enabled & uint32_t(WaitSet::Bits::IoComplete)) != 0;

    if (killedBeforeRun) {
        // Status already Dead (killActor). Fall through to the
        // cleanup branch.
    } else if (state && state->completed) {
        actorTrace("DEAD actor %p (completed)", actor);
        actor->status.store(ActorStatus::Dead);
    } else if (enabled != 0) {
        // Actor is parked on a WaitSet. Three concurrent races
        // matter here:
        //
        //   (A) A wake source (send / IO completion / timer)
        //       fired DURING its run. The submit-side helper
        //       set enabledMask but the actor is still Running,
        //       so notifyActor's Suspended->Runnable CAS failed --
        //       readyMask carries the bit and we observe it now.
        //
        //   (B) A wake source fires AFTER we park (CAS to
        //       Suspended below). notifyActor handles it: bit
        //       OR'd into readyMask, Suspended->Runnable CAS
        //       succeeds, scheduleActor called. We do nothing.
        //
        //   (C) A wake source fires CONCURRENTLY with our park
        //       CAS. Two sub-cases:
        //       - Wake's CAS sees Running, fails (bit recorded
        //         in readyMask). Our park CAS succeeds. We then
        //         observe readyMask non-zero and self-wake.
        //       - Our park CAS happens first (Suspended). Wake's
        //         CAS sees Suspended, succeeds, schedules. Our
        //         self-wake probe finds status already Runnable
        //         and skips (CAS Suspended->Runnable fails).
        //
        // The kill race carries through: if killActor flipped
        // status to Dead, our Running->Suspended CAS fails and
        // we leave status as Dead for the cleanup branch below.
        actorTrace("PARK actor %p enabled=0x%x", actor, enabled);
        racePerturbYield();  // expose a wake landing before the worker parks the actor
        ActorStatus parkExpected = ActorStatus::Running;
        bool wonPark = actor->status.compare_exchange_strong(
            parkExpected, ActorStatus::Suspended);
        if (!wonPark && parkExpected != ActorStatus::Dead) {
            // Only a kill (Dead) moves a Running actor while its worker settles it: Runnable or
            // Suspended here means another worker or a waker acted on an actor this one still ran.
            actorInvariant(actor, "its park found it neither Running nor Dead (x: the status, as ActorStatus)", nullptr,
                           uint64_t(parkExpected), 0, 0);
        }
        if (wonPark) {
            noteLife(actor, 'S', 0);
            // Probe readyMask for case (A) / (C-first). If a bit
            // we care about is set, we own the Suspended->Runnable
            // wake.
            uint32_t fired =
                actor->wait.readyMask.load(std::memory_order_acquire) & enabled;
            // A kill (actor-kill-unwind) whose flag the fiber missed before it parked: the
            // CAS above orders this read after the park, and a flag set later is followed by its
            // Kill wake, which finds the actor Suspended. So a park site reads the flag plainly.
            const bool killed = state && state->killRequested.load(std::memory_order_acquire);
            if (fired != 0 || killed) {
                ActorStatus expected2 = ActorStatus::Suspended;
                if (actor->status.compare_exchange_strong(
                        expected2, ActorStatus::Runnable)) {
                    noteRunnable(actor, 2);
                    scheduleActor(actor);
                }
            }
        }
        // If wonPark is false, status is already Runnable (a
        // notifyActor beat us and scheduled) or Dead (killed).
        // Nothing else to do.
    } else if (state && state->needsReschedule) {
        state->needsReschedule = false;
        // Preempted: still Running, both engines (only this worker, after the
        // switch, may make it schedulable). A kill that landed while the body
        // ran left it Dead, and a store here would resurrect it; Dead falls
        // through to the cleanup below.
        ActorStatus cur = actor->status.load();
        while (cur != ActorStatus::Dead &&
               !actor->status.compare_exchange_weak(cur, ActorStatus::Runnable)) {
        }
        if (cur != ActorStatus::Dead) {
            noteRunnable(actor, 3);
            scheduleActor(actor);
        }
    } else if (actor->status.load() == ActorStatus::Suspended) {
        // Only this function parks an actor, and only with a wait armed: a
        // Suspended actor with nothing armed was parked by someone else, before
        // its switch, which is the two-workers-on-one-fiber bug.
        throw std::logic_error("settleAfterRun: an actor Suspended with no wait armed");
    } else {
        // Nothing armed, not completed, not preempted: dead by elimination. A run that ends in an
        // exception or a kill is already Dead; anything else here switched back with nothing to
        // wait for and its fiber still live, and its stack is about to be freed under it.
        const ActorStatus was = actor->status.exchange(ActorStatus::Dead);
        if (was != ActorStatus::Dead && !killedBeforeRun && state) {
            actorInvariant(actor, "marked Dead after a run that switched back with nothing armed, not completed and not "
                                  "preempted (x: its status, as ActorStatus)",
                           nullptr, uint64_t(was), 0, 0);
        }
    }
}

void ActorRuntime::reapIfLast(RuntimeActor* actor) {
    auto* state = static_cast<ActorState*>(actor->userData);
    // Read while this holder's reference keeps the actor alive: after the drop below, another
    // holder may have reclaimed it, and the erase looks it up by this id, never by the object.
    const int64_t id = actor->id;
    // Clean up dead actors -- free state AND erase from actors_ map.
    // The ENTIRE cleanup runs under actorsMutex_: Phorm callers
    // (phorm_actor_alive / phorm_actor_kill / phorm_actor_send)
    // hold the same lock across their RuntimeActor and
    // actor->userData reads, so any of their dereferences during
    // cleanup would race on freed memory unless we serialize. Locking
    // only the erase would let a Phorm caller hit a freed state pointer
    // between clearing userData and the lock.
    //
    // RECLAMATION GATE: release this iteration's live-reference (the
    // push that produced our popped entry acquired it; the pop
    // transferred it to us -- see RuntimeActor::queueRefs). We reclaim
    // the RuntimeActor ONLY when our drop takes the count to zero --
    // no other run-queue entry references it and no other worker is
    // processing it -- AND it is Dead. If the count is still positive,
    // another holder (a duplicate entry, or a worker that parked the
    // actor while a kill scheduled a cleanup pop) reaches this gate at
    // its own last drop and frees it then. Deferring the free past
    // every live reference is what stops a dangling entry's
    // Runnable->Running CAS, a racing worker, or a kill-scheduled extra
    // pop from touching freed memory. The last holder
    // always reaches here, so a killed actor is still reliably reaped.
    //
    // Dead is taken AT the drop, from the same atomic step (ActorLifeWord::dropRef), never read
    // after it: read after, a worker that parked the actor (Suspended) and dropped to zero could
    // see a kill's Dead -- and the kill's own cleanup pop reaches zero too, so two holders would
    // reclaim, the second through a stale state pointer. Once Dead the count never rises from zero
    // (killActor will not take a reference on a Dead actor with none; every reschedule is a CAS
    // that fails on Dead), so exactly one holder's drop reaches zero on a Dead actor.
    const bool deadBeforeDrop = actor->status.load() == ActorStatus::Dead;
    // A DEAD actor's I/O op still with the backend holds a reference that only its completion
    // drops, and a read on a quiet socket may never complete: withdrawn here, by the holder that
    // would otherwise leave the op's reference as the last. `pending` implies the op's reference,
    // so two references are exactly this holder's and the op's: no worker runs the actor and
    // none will. Withdrawn, the op drops its reference (Linux); cancelled, its completion comes
    // and drops it (Windows), and the actor -- whose stack the op may be writing into -- is
    // reclaimed only then. A second holder doing the same finds nothing to withdraw.
    if (deadBeforeDrop && actor->io.pending.load(std::memory_order_acquire) &&
        actor->queueRefs.load(std::memory_order_acquire) == 2) {
        actorTrace("CLEANUP actor %p withdraws its I/O op", actor);
        IoBackend::actorWithdraw(&actor->io);
    }
    racePerturbYield();  // expose a death between the status read and the drop
    // The drop and the status at its instant, in one atomic step (ActorLifeWord). The last drop
    // of a Dead actor reclaims it: whatever killed it or ran it to completion meanwhile, every
    // other reference is gone, so this drop must. The last drop of a LIVE actor (a parked one)
    // does not, and reads nothing after: any later death brings a new reference (a kill takes
    // one, a run is scheduled with one), whose holder reclaims -- and may already have freed
    // the actor, which a status read after the drop would then touch. The decision is made
    // again under the shard lock below, so two holders cannot both reclaim.
    ActorStatus atDrop = ActorStatus::Created;
    if (dropQueueRef(actor, "the reclamation gate", &atDrop) != 1 || atDrop != ActorStatus::Dead) return;
    reclaimDead(actor, id, state);
}

// The reclamation, at the last drop of a Dead actor (reapIfLast's gate). Out of line: every run
// passes the gate, and this part's locals (the monitor and mailbox snapshots, the visit's
// captures) made that function's frame ~320 bytes, its set-up a quarter of its cost.
PHORM_NOINLINE void ActorRuntime::reclaimDead(RuntimeActor* actor, int64_t id, ActorState* state) {
    PROFILE("ActorRuntime::cleanupDead");
    actorTrace("CLEANUP actor %p", actor);
    if (g_actorInvariants()) {
        const unsigned long on = actor->diag->onCpu.load(std::memory_order_acquire);
        if (on != 0) actorInvariant(actor, "reclaimed while switched in (y: the thread it is on)", nullptr, 0, on, 0);
    }
    // Race amplifier (test_actor_races.cpp's Bug 1/2): yield
    // BEFORE taking the shard lock so a Phorm caller mid-gap
    // between its own lock release and field deref would race
    // ahead into a UAF. They visit the same shard lock, so this
    // surfaces regressions.
    racePerturbYield();
    // visitAndErase holds the shard lock across both the
    // cleanup callback and the erase, so phorm_actor_alive /
    // _kill / _send on this actor serialize with us on the
    // same shard mutex and can't deref freed state.
#ifdef PHORM_SPAWN_TIMING
    uint64_t cu0 = __rdtsc();
    uint64_t cu_free_start = 0;
    uint64_t cu_free_end = 0;
#endif
    // Snapshot pending monitors before teardown so
    // we can invoke their thunks AFTER releasing the
    // shard lock. Holding it across thunk invocation is
    // unsafe -- the thunks call back into Phorm
    // (`phorm_actor_send` for the watcher), which takes
    // its own shard lock and could deadlock if the
    // watcher hashes to the same shard.
    std::vector<MonitorEntry> pendingMonitors;
    std::vector<int64_t> pendingDeathWaiters;   // ids of the actors parked in wait_for_actor on it
    int pendingExitReason = (int)ExitReason::Unknown;
    std::string pendingExitMessage;
    // The messages its mailbox still holds, the mailbox's to drop -- after the shard lock, for
    // the same reason: a drop function is Phorm code.
    std::vector<Message> unreceived;

    const bool erased = actors_.visitAndMaybeErase(id,
            [&](std::unique_ptr<RuntimeActor>& /*slot*/) -> bool {
        // RE-CHECK the reference count under the shard lock. Our
        // last-ref drop (the fetch_sub above) is lock-free, so a
        // kill that ran between it and this lock acquisition would
        // have re-referenced the actor (fetch_add + scheduleActor,
        // all under THIS shard lock via phorm_actor_kill's visit).
        // If the count is no longer zero, bail without erasing --
        // leave the actor intact for that kill's cleanup pop to
        // reap at its own last drop. Otherwise we are unambiguously
        // the last holder and reclaim now.
        if (actor->queueRefs.load(std::memory_order_acquire) != 0) {
            return false;
        }
        // Dead, and its state as it is now: a second holder that reached the
        // reclaim (see the gate above) finds the actor erased (its id is never
        // reused, so the visit misses), and the first holder to take this lock
        // reclaims it once.
        if (actor->status.load() != ActorStatus::Dead) {
            return false;
        }
        state = static_cast<ActorState*>(actor->userData);
        // Drop this actor's timer entries, and decide finally, under
        // timerMutex_, BEFORE any teardown. The timer path takes a
        // reference on each entry it pops while holding timerMutex_ and
        // not this shard lock, so a reference can appear after the check
        // above; checking again under timerMutex_ orders the two: either
        // the timer path's reference came first and we back off (its own
        // drop through reapIfLast reclaims), or the erase came first and
        // it never sees the entry. Nothing else removes an entry: one is
        // erased only by EXPIRING, so a park that resolved by message or
        // bytes leaves its entry behind, and once the actor is reclaimed
        // that leftover would hold a dangling RuntimeActor* (the staleness
        // check in processExpiredTimers IS the dereference). timerMutex_
        // is a leaf (held only across timers_ container ops), so taking
        // it under the shard lock adds no ordering hazard.
        {
            auto tlock = timerMutexLock(timerMutex_);
            if (actor->queueRefs.load(std::memory_order_acquire) != 0) {
                return false;
            }
            dropTimerLocked(actor);
        }
        // Snapshot the exit reason into the graveyard
        // BEFORE we tear ActorState down. Phorm callers
        // will query through phorm_actor_exit_reason after
        // wait_for_actor returns true; once the erase at
        // the bottom of this lambda lands, future visits
        // miss and the graveyard is the only source.
        // Only a death that was NOT normal is recorded: an id the runtime issued that is neither
        // live nor in the graveyard ended normally (graveReason), so the common death costs no
        // entry. Recording every one grew the map by ~70 bytes per actor ever spawned.
        if (state && state->canary == ActorState::CANARY) {
            if (state->exitReason != ExitReason::Normal) {
                std::lock_guard<std::mutex> gl(graveyardMutex_);
                graveyard_[id] = GraveEntry{state->exitReason, deathMessage(state)};
            }
            reportAbnormalDeath(state);
        }
        // Drain the monitor list under monitorsMutex while
        // we still own a stable reference to the actor.
        // The mutex is dropped before the actor's outer
        // shard lock so the thunks-after-erase phase
        // doesn't double-hold.
        {
            std::lock_guard<std::mutex> mb(actor->mailboxMutex);
            actor->mailbox.drainInto(unreceived);
        }
        {
            std::lock_guard<std::mutex> ml(actor->monitorsMutex);
            pendingDeathWaiters = std::move(actor->deathWaiters);
            actor->deathWaiters.clear();
            if (!actor->monitors.empty()) {
                pendingMonitors = std::move(actor->monitors);
                actor->monitors.clear();
                if (state && state->canary == ActorState::CANARY) {
                    pendingExitReason  = (int)state->exitReason;
                    pendingExitMessage = deathMessage(state);
                }
            }
        }
        // A stack is freed only once its fiber is gone: Dead, and switched in nowhere. Checked
        // here, while the RuntimeActor is held; the release itself runs after the erase.
        if (g_actorInvariants() && state && !state->interpState && state->stackBase) {
            const unsigned long on = actor->diag->onCpu.load(std::memory_order_acquire);
            if (on != 0) {
                actorInvariant(actor, "its stack freed while switched in (x: the stack; y: the thread it is on)",
                               nullptr, uint64_t(uintptr_t(state->stackBase)), on, 0);
            }
            const ActorStatus st = actor->status.load();
            if (st != ActorStatus::Dead) {
                actorInvariant(actor, "its stack freed while not Dead (x: the stack; y: the status, as ActorStatus)",
                               nullptr, uint64_t(uintptr_t(state->stackBase)), uint64_t(st), 0);
            }
        }
        actor->userData = nullptr;
        return true;  // erase the entry; the state is released below, outside the lock
    });

    // The death notifications below run only if we actually
    // reclaimed the actor. If `erased` is false a concurrent
    // kill re-referenced it (see the re-check above); that kill's
    // cleanup pop will run these when it reaps the actor.
    if (!erased) return;
    // The state's teardown runs Phorm code (argument and frame destructors), so it runs here,
    // after the erase and with no shard lock held, as the mailbox drop and the monitor thunks
    // below do: under the lock, a destructor asking about an actor in this shard (the dying one
    // included) would lock a mutex this thread holds.
    if (state) {
#ifdef PHORM_SPAWN_TIMING
        cu_free_start = __rdtsc();
#endif
        releaseActorState(state);
#ifdef PHORM_SPAWN_TIMING
        cu_free_end = __rdtsc();
#endif
    }
    for (const Message& m : unreceived) phorm_drop_unreceived_message(m.value, m.dropFn, m.boxed, "an ended actor's mailbox");
    // Now that the target's shard lock is released, run
    // each watcher's thunk. The thunk pulls the
    // closureValue, calls the user closure, packs the
    // result `M`, sends to `watcher`, and drops the
    // closure. A zero funcId shouldn't happen (install
    // rejects it) but dispatchMonitorThunk skips defensively.
    // Each actor parked in wait_for_actor on this one, woken on Death: looked up by id under its
    // shard lock as a send looks up its receiver (gone, it misses; killed while it waited, the
    // wake finds it Dead and does nothing). After the erase above, so the waiter's own check
    // (isDead, a miss) agrees with the wake.
    for (int64_t waiter : pendingDeathWaiters) {
        racePerturbYield();  // expose the waiter parking, or ending its wait, before its wake
        actors_.visit(waiter, [&](std::unique_ptr<RuntimeActor>& slot) {
            notifyActor(slot.get(), WaitSet::Bits::Death);
        });
    }
    for (auto& e : pendingMonitors) {
        dispatchMonitorThunk(e.thunkFuncId, e.closureValue,
                             e.monitorRef,
                             pendingExitReason,
                             pendingExitMessage.c_str(),
                             pendingExitMessage.size(),
                             e.watcherId);
    }

    // Memory-diagnostic hook: bump exit count + maybe dump.
#ifdef PHORM_SPAWN_TIMING
    uint64_t cu_hook_start = __rdtsc();
#endif
    onActorExited(this);
#ifdef PHORM_SPAWN_TIMING
    g_cleanup_exitHook.fetch_add(__rdtsc() - cu_hook_start,
                                 std::memory_order_relaxed);
#endif
#ifdef PHORM_SPAWN_TIMING
    uint64_t cu1 = __rdtsc();
    uint64_t total = cu1 - cu0;
    uint64_t freePart = (cu_free_end > cu_free_start) ? (cu_free_end - cu_free_start) : 0;
    uint64_t visitPart = (total > freePart) ? (total - freePart) : 0;
    g_cleanup_visitErase.fetch_add(visitPart, std::memory_order_relaxed);
    g_cleanup_freeState.fetch_add(freePart, std::memory_order_relaxed);
    g_cleanup_count.fetch_add(1, std::memory_order_relaxed);
#endif
    // Synchronize-with any wait_for_actor caller whose
    // isDead-check saw this actor as still present before we
    // erased it: they hold actorsMutex_ while checking +
    // sleeping. Taking and releasing actorsMutex_ here
    // happens-before our deathCV_.notify_all, so their CV
    // wait re-check observes the erase.
    { std::lock_guard<std::mutex> lock(actorsMutex_); }
    deathCV_.notify_all();
}

// True when a shard has work before the spin runs out: the cheap lock-free rescan before
// paying for the park.
bool ActorRuntime::spinForWork(size_t homeShard) {
    const size_t numShards = runShards_.size();
    // Spin-before-park: cheap lock-free rescan of shard size hints
    // before paying the IOCP-poll syscall. At sustained spawn rates
    // (spawns every few us) workers would otherwise park and wake
    // thousands of times per second; most of those wakes end up
    // being IoBackend::wakeup syscalls that dominate scheduleActor
    // cost at W>=4. A brief spin with _mm_pause lets us catch the
    // incoming push without a syscall.
    //
    // The size_ hint is maintained under each shard's mtx (on push
    // and pop), so a stale-read race at worst costs us one extra
    // spin iteration -- we'll see the update on the next load. If
    // the spin times out, the under-lock drain loop at the top of
    // the outer loop still does an authoritative check on every
    // shard before we actually park.
    //
    // Default 64 (~400ns of _mm_pause) balances catching bursty pushes
    // without parking against the interference a spinning worker
    // inflicts on everyone else. Raising it is NOT free even at low
    // worker counts: measured at 2048 it removed the park/unpark
    // syscalls entirely (wake posts 3295 -> 0) and still cut spawn+wait
    // throughput at EVERY worker count, W=1 included (441k -> 169k/s),
    // because the spinner steals issue slots from the producer thread.
    // Tunable via actor-spin-iters (BEAM's +sbwt analogue) rather than
    // a rebuild, since the right value is host- and workload-dependent.
    static const int spinItersFlag = kActorSpinIters.asInt();
    const int kSpinIters = spinItersFlag >= 0 ? spinItersFlag : 64;
    const bool stats = ioStatsOn();
    const uint64_t t0 = stats ? ioStatNow() : 0;
    // Counted as searching while it spins: a push meanwhile skips its wake. Sequentially
    // consistent with the push's queue-size store and parkAndPoll's rescan (pushRunEntry says
    // why that ordering is what makes the skip safe).
    searching_.fetch_add(1, std::memory_order_seq_cst);
    // actor-io-stats: the spin's count, whether it found work, and its cycles.
    auto account = [&](bool found) {
        searching_.fetch_sub(1, std::memory_order_seq_cst);
        if (!stats) return found;
        ioStatAdd(IoStat::SpinCalls, 1);
        if (found) ioStatAdd(IoStat::SpinFoundWork, 1);
        ioStatAdd(IoStat::SpinCycles, ioStatNow() - t0);
        return found;
    };
    for (int spin = 0; spin < kSpinIters; ++spin) {
        for (size_t step = 0; step < numShards; ++step) {
            size_t idx = (homeShard + step) % numShards;
            if (runShards_[idx]->size_.load(std::memory_order_acquire) > 0)
                return account(true);
        }
        _mm_pause();
    }
    return account(false);
}

// Declare this worker parked and poll I/O, the timeout clamped to the next timed-receive
// deadline; then handle the completions and the expired timers.
//
// Run queue empty -- all workers poll IOCP directly.
// Timeout is long (100ms) because scheduleActor posts a sentinel
// completion via IoBackend::wakeup() that returns the worker to
// the run-queue drain loop immediately. Without the sentinel, this
// would be the latency floor; IOCP honors only system-timer
// granularity (~15ms on Windows default) for short timeouts.
void ActorRuntime::parkAndPoll(int workerId, size_t homeShard,
                               std::vector<IoCompletion>& completions) {
    const size_t numShards = runShards_.size();
    // Spin exhausted -- declare ourselves parked and enter IOCP
    // poll. The fetch_add/fetch_sub bracket is what scheduleActor
    // observes to decide whether a syscall wakeup is needed.
    // We rescan one more time under each shard lock after the
    // fetch_add to close the lost-wakeup race with producers that
    // already loaded parkedWorkers_ (saw 0) before we incremented.
    // The rescan reads the size hints with no lock: the count and the reads are sequentially
    // consistent with a push's size store and its loads of the counts (pushRunEntry says why
    // that is enough). It took every shard's lock, eleven a request on Linux's echo.
    parkedWorkers_.fetch_add(1, std::memory_order_seq_cst);
    ioStatCount(IoStat::ParkPollCalls);
    // The role, registered BEFORE the rescan as the count is: a poller slot, else the idle
    // semaphore (actor-pollers). A stop after registering is seen here or claims the sleeper.
    const bool poller = takePollerSlot();
    if (!poller) {
        ioStatCount(IoStat::PollerSlotMisses);
        idleSleepers_.fetch_add(1, std::memory_order_seq_cst);
    }
    bool haveWork = !running_.load(std::memory_order_seq_cst);
    for (size_t step = 0; !haveWork && step < numShards; ++step) {
        size_t idx = (homeShard + step) % numShards;
        ioStatCount(IoStat::ParkRescans);
        if (runShards_[idx]->size_.load(std::memory_order_seq_cst) > 0) haveWork = true;
    }
    if (haveWork) {
        ioStatCount(IoStat::ParkFoundWork);
        if (poller) pollers_.fetch_sub(1, std::memory_order_acq_rel);
        else leaveIdleSleep();
        parkedWorkers_.fetch_sub(1, std::memory_order_acq_rel);
        return;
    }

    // Clamp the poll timeout to the next pending timed-receive
    // deadline so we wake in time to honor it. The 100ms ceiling
    // remains the upper bound (existing latency floor for sentinel
    // wakeups). Floor at 1ms if the deadline has already expired --
    // a 0-timeout poll on Windows IOCP is a non-blocking call which
    // would burn CPU if any timer is overdue.
    int pollTimeoutMs = 100;
    int64_t earliest = earliestDeadlineMs();
    if (earliest > 0) {
        int64_t until = earliest - steadyNowMs();
        if (until < 1) until = 1;
        if (until < pollTimeoutMs) pollTimeoutMs = static_cast<int>(until);
    }

    if (!poller) {
        sleepIdle(pollTimeoutMs);
        parkedWorkers_.fetch_sub(1, std::memory_order_acq_rel);
        processExpiredTimers();
        return;
    }

    // An actor op's completion is delivered inside the poll, on this thread (actorIoComplete); its
    // wake pushes to this worker's own shard, which it drains next. `completions` holds only the
    // io_*_async API's, which no actor waits for.
    actorTrace("IOCP_POLL_ENTER worker=%d timeout=%d", workerId, pollTimeoutMs);
    int count = 0;
    {
        InPollScope inPoll(this);
        count = IoBackend::poll(completions, pollTimeoutMs);
    }
    actorTrace("IOCP_POLL_EXIT worker=%d count=%d", workerId, count);
    // The slot first: the next worker to go idle polls while this one runs what it woke.
    pollers_.fetch_sub(1, std::memory_order_acq_rel);
    parkedWorkers_.fetch_sub(1, std::memory_order_acq_rel);
    // Clear so the next producer can claim a fresh wake window.
    // Must happen AFTER the fetch_sub so a producer observing
    // wakePending_=false also sees parkedWorkers_ at its new
    // (decremented) value.
    wakePending_.store(false, std::memory_order_release);
    actorTrace("PENDING_CLEAR worker=%d", workerId);
    wakeAfterPoll(homeShard);
    // After the poll returns (whether due to IO completion, the
    // sentinel wakeup, or our deadline-clamped timeout), drain any
    // expired timed-receive entries so their actors wake with
    // `receiveTimedOut=true` and bail from receive(timeout) cleanly.
    processExpiredTimers();
    t_lastTickMs = steadyNowMs();   // this was the maintenance a tick does
}

extern "C" void phorm_schedule_timing_dump() {
#ifdef PHORM_SPAWN_TIMING
    auto& s = g_schedTotals;
    uint64_t schedTotal = s.shardLock_cy + s.wakeupSkip_cy + s.wakeupPost_cy;
    if (schedTotal > 0) {
        std::fprintf(stderr,
            "[sched-timing] total=%.1fMcy  shardLock=%.1f%% wakeupSkip=%.1f%% wakeupPost=%.1f%%\n",
            schedTotal / 1e6,
            100.0 * s.shardLock_cy / schedTotal,
            100.0 * s.wakeupSkip_cy / schedTotal,
            100.0 * s.wakeupPost_cy / schedTotal);
        std::fprintf(stderr,
            "[sched-hits]   push=%llu wasEmpty=%llu (%.1f%%) parked=0-skip=%llu dedupe-skip=%llu posts=%llu\n",
            (unsigned long long)s.pushCount,
            (unsigned long long)s.wasEmptyHits,
            s.pushCount ? 100.0 * s.wasEmptyHits / s.pushCount : 0.0,
            (unsigned long long)s.parkedZeroSkips,
            (unsigned long long)s.dedupeSkips,
            (unsigned long long)s.posts);
    }
    uint64_t cCount = g_cleanup_count.load();
    if (cCount > 0) {
        uint64_t ve = g_cleanup_visitErase.load();
        uint64_t fs = g_cleanup_freeState.load();
        uint64_t cTotal = ve + fs;
        uint64_t hk = g_cleanup_exitHook.load();
        // "rest" is the map visit/erase plus the monitor-thunk loop; the hook
        // is timed on its own so it does not hide in that figure.
        uint64_t rest = ve > hk ? ve - hk : 0;
        std::fprintf(stderr,
            "[cleanup-timing] n=%llu total=%.1fMcy  visit+monitors=%.1f%% "
            "exitHook=%.1f%% freeState=%.1f%%  | per-actor: visit+mon=%llucy "
            "exitHook=%llucy freeState=%llucy\n",
            (unsigned long long)cCount, cTotal / 1e6,
            100.0 * rest / cTotal, 100.0 * hk / cTotal, 100.0 * fs / cTotal,
            (unsigned long long)(rest / cCount),
            (unsigned long long)(hk / cCount),
            (unsigned long long)(fs / cCount));
    }
#endif
}

void ActorRuntime::scheduleActor(RuntimeActor* actor) { pushRunEntry(actor, true); }

void ActorRuntime::scheduleActorWithHeldRef(RuntimeActor* actor) { pushRunEntry(actor, false); }

void ActorRuntime::pushRunEntry(RuntimeActor* actor, bool takeRef) {
    PROFILE("ActorRuntime::scheduleActor");
    if (!actor) return;
    // BISECTION: PHORM_SKIP_SCHEDULE=1 makes schedule a no-op. Actors
    // never run — use only for isolated "measure spawn cost" runs.
    static const bool skipSchedule = kSkipSchedule.asBool();
    if (skipSchedule) {
        static bool warned = false;
        if (!warned) { warned = true; std::fprintf(stderr, "[bisect] skip-schedule set -- actors never run\n"); }
        return;
    }
    actorTrace("SCHEDULE actor %p", actor);
    // Shard choice is affinity-first, round-robin otherwise.
    //
    // A worker rescheduling an actor (the preemption path fires at every loop
    // head, so this is by far the highest-frequency producer) pushes to its OWN
    // shard, and its drain loop scans home-first — so the actor normally
    // resumes on the same core, with its fiber stack and working set still
    // warm. Round-robinning every push instead would hand a preempting actor to
    // a different worker on nearly every preemption, a migration cost that
    // scales with worker count (a SINGLE actor 3.7x slower on 8 workers than on
    // 1). Balance is not lost: an idle worker still steals from the
    // first non-empty shard it finds, which is the mechanism that is supposed
    // to redistribute, rather than pre-scattering work that has an owner.
    //
    // Producers with no shard of their own (main, spawning threads, I/O
    // completions) keep the round-robin counter so a burst of spawns still
    // fans out across workers instead of piling onto one queue.
    //
    // A worker that is RUNNING AN ACTOR BODY is such a producer too. Its own
    // shard is drained only once that body yields, and fast path 0 below skips
    // the wake on the premise that the pusher returns to its drain loop next --
    // true for a reschedule after the slice, false for an actor that spawns or
    // wakes another and keeps running. Pushed to its own shard, a spawned actor
    // would wait for its spawner: pblas.pgemm's helper actors, spawned from an
    // actor, ran 21 of 220 tiles (the caller the other 199) against 165 of 220
    // when spawned from main.
    size_t idx;
    const bool pushedToOwnShard =
        t_homeShard >= 0 && static_cast<size_t>(t_homeShard) < runShards_.size() &&
        g_currentActorState == nullptr;
    if (pushedToOwnShard) {
        idx = static_cast<size_t>(t_homeShard);
    } else if (schedPolicy() == SchedPolicy::Compact) {
        // Compact: aim every non-worker push at shard 0 and only move outward
        // when it has actually backed up, so a burst of short-lived actors is
        // served by one warm worker instead of being scattered across all of
        // them. Probe for the first shard under the wake-depth threshold.
        //
        // The probe is BOUNDED (actor-sched-probes, 0 = unbounded): an
        // unbounded walk is O(worker count) atomic loads on every push, which
        // is nothing at 8 workers but 64 loads per spawn on a 128-thread host,
        // against spread's single fetch_add. When every probed shard is at or
        // over the threshold we fall back to the round-robin counter rather
        // than piling onto the last shard probed -- under sustained load
        // spreading IS the right answer, so compact degrades into spread
        // exactly when the work justifies it.
        static const int wakeDepthFlag = kActorSchedWakeDepth.asInt();
        static const int probesFlagRaw = kActorSchedProbes.asInt();
        const int depth  = wakeDepthFlag > 0 ? wakeDepthFlag : 1;
        const int probesFlag = probesFlagRaw;
        size_t probes = (probesFlag <= 0) ? runShards_.size()
                                          : std::min(static_cast<size_t>(probesFlag), runShards_.size());
        bool placed = false;
        idx = 0;
        for (size_t k = 0; k < probes; ++k) {
            if (runShards_[k]->size_.load(std::memory_order_acquire) < depth) {
                idx = k;
                placed = true;
                break;
            }
        }
        if (!placed) {
            idx = runShardPushCounter_.fetch_add(1, std::memory_order_relaxed)
                  % runShards_.size();
        }
    } else {
        idx = runShardPushCounter_.fetch_add(1, std::memory_order_relaxed)
              % runShards_.size();
    }
    RunQueueShard& s = *runShards_[idx];
#ifdef PHORM_SPAWN_TIMING
    uint64_t a0 = __rdtsc();
#endif
    bool wasEmpty;
    {
        auto lock = shardMutexLock(s.mtx);
        wasEmpty = s.queue.empty();
        // Acquire a live-reference for this queue entry BEFORE it becomes
        // visible to a popping worker. Released when the worker that pops
        // this entry finishes its iteration. See RuntimeActor::queueRefs.
        if (takeRef) actor->queueRefs.fetch_add(1, std::memory_order_relaxed);
        s.queue.push_back(actor);
        // The size hint, read lock-free by spinning and parking workers. SEQUENTIALLY CONSISTENT,
        // as the searching_ and parkedWorkers_ loads below and a parking worker's increment then
        // rescan are: in that one order either this push sees the worker counted (searching,
        // so it will find the push; or parked, so it is woken), or the worker's rescan, after
        // its count, sees this size. A release store and an acquire load could each miss the
        // other (a store-load reorder), and a worker would sleep its full poll on queued work.
        s.size_.store(static_cast<int>(s.queue.size()), std::memory_order_seq_cst);
        // Push side of the run-queue scaling-bottleneck amplifier; see
        // the workerLoop pop-side comment for what this measures.
        racePerturbYield();
    }
    actorTrace("PUSH actor %p shard=%zu own=%d wasEmpty=%d parked=%d pending=%d", actor, idx, (int)pushedToOwnShard,
               (int)wasEmpty, parkedWorkers_.load(std::memory_order_acquire),
               (int)wakePending_.load(std::memory_order_acquire));
#ifdef PHORM_SPAWN_TIMING
    uint64_t a1 = __rdtsc();
    g_schedTotals.shardLock_cy += (a1 - a0);
    g_schedTotals.pushCount++;
#endif
    // Wake a worker that may be parked in IoBackend::poll(). Without
    // this, scheduling latency is bounded by the poll timeout, which
    // Windows rounds up to system-timer granularity (~15ms default).
    //
    // Fast paths, in order:
    //   0) We ARE a worker and pushed to our own shard → skip: we return to
    //      our drain loop next, and it scans home first, so this push already
    //      has a servicer. Waking anyone here only produces a worker that
    //      finds the queue empty (we re-popped it) and parks again. The
    //      preemption path reschedules at every loop head -- on the order of
    //      a million times per second -- so without this the run turns into a
    //      wakeup storm: measured 6.4 cores burned to run ONE actor on 8
    //      workers, versus 1.2 cores on 1, which also drags the all-core
    //      clock down and makes the actor itself slower.
    //   1) Shard was already non-empty → skip: a worker is already
    //      running and draining this shard, or is about to. No wake
    //      atomics touched at all — this is the hot-burst steady state.
    //   2) No worker parked → skip: workers all in drain loops.
    //   3) A wake is already pending → skip: an earlier producer's
    //      post will drain our push too (workers rescan on park).
    //   4) Otherwise claim the window (exchange false→true) and post.
    //
    // The worker clears wakePending_ when it returns from poll, so the
    // next producer can claim the next window. Turns per-spawn syscalls
    // into a handful per second even under sustained spawn bursts.
    // Compact: wake only once this shard has ACCUMULATED work past the
    // threshold -- BEAM's "won't wake up new schedulers unless some overload
    // has accumulated". Spread's gate is the opposite: it wakes exactly when
    // the shard was empty, i.e. when there is least reason to add a worker.
    if (schedPolicy() == SchedPolicy::Compact) {
        static const int wakeDepthFlag2 = kActorSchedWakeDepth.asInt();
        const int depth = wakeDepthFlag2 > 0 ? wakeDepthFlag2 : 1;
        // "Don't wake an ADDITIONAL worker below the threshold" is only safe
        // while SOME worker is awake to service the push. If every worker is
        // parked, the depth test would skip the wake and the actor would sit
        // until a 100ms poll timeout expired -- burst workloads hide this
        // because depth climbs past the threshold immediately, but a lone
        // spawn into a fully idle runtime would stall.
        //
        // Awake is not free either: a push from inside an ACTOR BODY (a spawn, a
        // send waking another actor) cannot count on an awake worker serving it --
        // its own worker is running that body, and the rest may be running theirs.
        // Skipping its wake would leave the work to wakeForQueuedWork at the
        // pusher's next preemption, a chain of wakes behind it. Such a push takes
        // the ordinary wake below.
        // A worker's own push (pushedToOwnShard) is served by that worker's next drain; any other
        // needs an awake worker that is FREE, not merely awake.
        const bool noFree = !pushedToOwnShard && noFreeWorker();
        if (pushSkipsWake(true, pushedToOwnShard, g_currentActorState != nullptr, noFree, wasEmpty,
                          runShards_[idx]->size_.load(std::memory_order_acquire), depth)) {
#ifdef PHORM_SPAWN_TIMING
            uint64_t a2 = __rdtsc();
            g_schedTotals.wakeupSkip_cy += (a2 - a1);
#endif
            return;
        }
    } else if (pushSkipsWake(false, pushedToOwnShard, g_currentActorState != nullptr,
                             !pushedToOwnShard && noFreeWorker(), wasEmpty, 0, 0)) {
#ifdef PHORM_SPAWN_TIMING
        uint64_t a2 = __rdtsc();
        g_schedTotals.wakeupSkip_cy += (a2 - a1);
#endif
        return;
    }
#ifdef PHORM_SPAWN_TIMING
    g_schedTotals.wasEmptyHits++;
#endif
    // A worker searching (spinForWork) will find this push, or count itself parked and rescan
    // after: no wake needed (the size store above says why the ordering makes this safe).
    if (searching_.load(std::memory_order_seq_cst) > 0) {
        actorTrace("PUSH_WAKE_SKIP searching actor %p", actor);
        return;
    }
    if (parkedWorkers_.load(std::memory_order_seq_cst) == 0) {
#ifdef PHORM_SPAWN_TIMING
        uint64_t a2 = __rdtsc();
        g_schedTotals.wakeupSkip_cy += (a2 - a1);
        g_schedTotals.parkedZeroSkips++;
#endif
        return;
    }
    actorTrace("PUSH_WAKE actor %p", actor);
    const bool posted = postWake(IoStat::WakeByPush);
#ifdef PHORM_SPAWN_TIMING
    uint64_t a2 = __rdtsc();
    g_schedTotals.wakeupPost_cy += (a2 - a1);
    if (posted) g_schedTotals.posts++;
    else g_schedTotals.dedupeSkips++;
#else
    (void)posted;
#endif
}

bool ActorRuntime::pushSkipsWake(bool compact, bool ownShard, bool fromActorBody, bool noFreeWorker, bool wasEmpty,
                                 int shardSize, int depth) {
    if (fromActorBody) return false;
    if (compact) return !noFreeWorker && (ownShard || shardSize <= depth);
    return ownShard || (!wasEmpty && !noFreeWorker);
}

bool ActorRuntime::noFreeWorker() const {
    const int n = static_cast<int>(workers_.size());
    int running = 0;
    for (int i = 0; i < n; ++i)
        if (workerBusy_[i].running.load(std::memory_order_acquire)) ++running;
    return parkedWorkers_.load(std::memory_order_acquire) + running >= n;
}

int ActorRuntime::runnableApprox() const {
    int n = 0;
    for (const auto& shard : runShards_) n += shard->size_.load(std::memory_order_relaxed);
    return n;
}

bool ActorRuntime::keepsWorkerAfterSpentBudget(const RuntimeActor* self) {
    static const bool enabled = kActorKeepWorker.asBool();
    if (!enabled) return false;
    // An actor kept in place never returns to its worker's drain loop, whose tick is the only
    // thing besides a parked worker that runs the passed deadlines and the waiting completions.
    // So a keep is refused, and the drain loop ticks at once (t_tickDue), when that work is
    // there: a deadline has passed, or no worker is polling to deliver completions (a worker
    // asleep on the idle semaphore does not) and this one has not ticked for kTickMs. Not run here: this is the actor's fiber, and a completion or a
    // deadline can reclaim a dead actor, which runs its destructors. Only these refuse: a switch
    // per budget costs a lone actor 8-10% (the keep's own test).
    auto maintenanceDue = [this]() {
        const int64_t now = steadyNowMs();
        const int64_t due = earliestDeadlineMs();
        if (due > 0 && due <= now) return true;
        return pollers_.load(std::memory_order_acquire) == 0 && now - t_lastTickMs >= kTickMs;
    };
    const int why = !self ? 0
                  : !running_.load(std::memory_order_acquire) ? 1
                  : self->status.load(std::memory_order_acquire) != ActorStatus::Running ? 2
                  : runnableApprox() != 0 || t_nextSlot != nullptr ? 3
                  : maintenanceDue() ? 4 : -1;
    if (why == 4) t_tickDue = true;
    if (why >= 0) {
        g_preemptExpiryStats.refused[why].fetch_add(1, std::memory_order_relaxed);
        if (why == 2) g_preemptExpiryStats.lastStatus.store(static_cast<int>(self->status.load()));
        return false;
    }
    g_preemptExpiryStats.kept.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// notifyActor's publish: OR the fired bit in; false when it was already set, in which case another
// source (or a duplicate firing of this source) has already handled the wake. Then perturb window
// 5: the same gap as window 4, on the non-timer sources -- the bit is published but the wake has
// not fired, so the actor's fiber has room to consume the mask and re-arm underneath us.
static inline bool publishWakeBit(RuntimeActor* actor, WaitSet::Bits bit) {
    const uint32_t prev = actor->wait.readyMask.fetch_or(uint32_t(bit), std::memory_order_acq_rel);
    if (prev & uint32_t(bit)) return false;
    racePerturbYield();  // expose the wake-after-re-arm window
    return true;
}

void ActorRuntime::notifyActor(RuntimeActor* actor, WaitSet::Bits bit) {
    if (actor && publishWakeBit(actor, bit)) wakeIfParked(actor, bit);
}

void ActorRuntime::wakeIfParked(RuntimeActor* actor, WaitSet::Bits bit) {
    if (actor && claimWake(actor, bit)) scheduleWoken(actor, false);
}

// A/B switch for step M cut (e) (docs/plans/actor_io_linux.md, step M).
Flag kActorIoRefHandover{"actor-io-ref-handover", FlagTier::Debug, CacheImpact::RuntimeOnly, true,
    "an I/O completion that wins its actor's wake hands the op's queue reference to the run-queue entry"};

bool ActorRuntime::completeIoWake(RuntimeActor* actor) {
    static const bool handover = kActorIoRefHandover.asBool();
    if (!publishWakeBit(actor, WaitSet::Bits::IoComplete)) return false;
    if (!claimWake(actor, WaitSet::Bits::IoComplete)) return false;
    // The wake is won: the actor will run, so the op's reference -- whose only job was to keep the
    // actor alive until this completion -- can be the run-queue entry's, sparing a take here and a
    // drop in the caller.
    scheduleWoken(actor, handover);
    return handover;
}

bool ActorRuntime::claimWake(RuntimeActor* actor, WaitSet::Bits bit) {
    // The actor must be parked on this bit for it to count as a wake;
    // otherwise we're a stale event (the actor finished waiting on this
    // condition already, or never asked for it). Recording in readyMask
    // is still correct — if the actor re-parks with the same bit
    // enabled, it'll see the bit pre-set on the next park and avoid
    // sleeping. Resume paths must clear readyMask + enabledMask after
    // consuming.
    if ((actor->wait.enabledMask & uint32_t(bit)) == 0) return false;
    racePerturbYield();  // expose a wake stalled between its check and its claim

    // Race the wake. Multiple sources could be firing concurrently
    // (e.g. message arrived at the same instant as IO completed); the
    // first one to flip Suspended→Runnable owns the schedule call,
    // the others have already OR'd their bits into readyMask so the
    // resume path sees them when it drains the mask.
    ActorStatus expected = ActorStatus::Suspended;
    if (!actor->status.compare_exchange_strong(expected, ActorStatus::Runnable,
                                               std::memory_order_acq_rel)) {
        return false;
    }
    noteRunnable(actor, 4);
    // We have just claimed the wake, so this actor WILL be resumed. If no
    // enabled bit is set, we are scheduling a park with nothing to decode:
    // every caller reaches us having just OR'd `bit` into readyMask, so an
    // empty mask here means the actor's own fiber ran readyMask.store(0) in
    // between -- it consumed the mask, returned from its wait primitive and
    // re-armed underneath us.
    //
    // This is NOT an error and is not fixable here. Wakes are advisory:
    // `status` and `readyMask` are separate words, so publishing a bit and
    // claiming the wake can never be one atomic step, and any re-check added
    // here is just a narrower instance of the same check-then-act. The waiter
    // is where it has to be handled, and every wait primitive re-checks its own
    // predicate on resume (actorAsyncIoYield re-parks; the receive primitives
    // loop). Traced rather than printed because it is ordinary: a run of the
    // idle-timeout repro logs this tens of times with no failure.
    if ((actor->wait.readyMask.load(std::memory_order_acquire)
         & actor->wait.enabledMask) == 0) {
        actorTrace("WAKE actor %p bit=0x%x lands on a re-armed park (mask=0x0 enabled=0x%x)",
                   actor, uint32_t(bit), actor->wait.enabledMask);
    }
    return true;
}


// ============================================================================
// extern "C" Actor API Implementation
// ============================================================================

// Interpreter context switch is in interpreter_runtime.cpp

// An actor's stack limit (phormFiberStackLimit, context_switch.h); 0 for an actor without a fiber
// stack of its own (an interpreted one).
static uintptr_t actorStackLimit(const ActorState* state) {
    if (!state->stackBase || state->stackSize == 0) return 0;
    return phormFiberStackLimit(state->stackBase);
}

// What a thread running no actor holds in its budget slot: never spent by any loop it runs.
static constexpr int64_t kIdleBudget = INT64_MAX / 4;

// The switch-in / switch-out of the preemption slots (tls_runtime.h): while an actor runs, its
// remaining budget lives in the WORKER's budget slot, where checks decrement it in place; between
// runs it lives in ActorState::reductionsLeft. The previous values are restored on the way out,
// so a thread running no actor is left with an idle budget and a zero limit. The scope lives on
// the worker's frame, which the post-switch check holds to this thread, so the slots' addresses
// are taken once and stay this thread's for the whole run.
struct PreemptSlotScope {
    ActorState* state;
    int64_t* budget;
    int64_t* limit;
    int64_t prevBudget;
    int64_t prevLimit;
    explicit PreemptSlotScope(ActorState* s)
        : state(s),
          budget(phorm_preempt_slot_addr(PHORM_PREEMPT_BUDGET)),
          limit(phorm_preempt_slot_addr(PHORM_PREEMPT_STACK_LIMIT)),
          prevBudget(*budget),
          prevLimit(*limit) {
        *budget = state->reductionsLeft;
        state->runBudget = budget;
        // The limit it ran with: a coroutine's, when it was preempted inside one.
        *limit = state->stackLimitNow ? state->stackLimitNow : static_cast<int64_t>(actorStackLimit(state));
        // The frame slot (actor-kill-unwind) is zero but while a killed actor runs: set for one
        // switched in killed, so its unwind edges fire from its first instruction.
        if (state->killRequested.load(std::memory_order_acquire)) phorm_preempt_slot_write(PHORM_PREEMPT_FRAMES, 1);
    }
    ~PreemptSlotScope() {
        state->runBudget = nullptr;
        state->reductionsLeft = static_cast<int>(*budget);
        state->stackLimitNow = *limit;
        *budget = prevBudget > 0 ? prevBudget : kIdleBudget;
        *limit = prevLimit;
        if (state->killRequested.load(std::memory_order_acquire)) phorm_preempt_slot_write(PHORM_PREEMPT_FRAMES, 0);
    }
};

// Unified callback for ActorRuntime — handles both JIT and interpreter modes
static void actorRuntimeCallback(RuntimeActor& runtimeActor) {
    auto* state = static_cast<ActorState*>(runtimeActor.userData);
    if (!state) return;

    ActorState* savedState = g_currentActorState;
    // The worker's current actor is this one for the callback and none after it, on every
    // exit: an interpreted actor's exception passes through here to the worker loop's
    // catch, and a hand-written restore before each return left the dead actor current.
    struct CurrentActorScope {
        ActorState* saved;
        ~CurrentActorScope() { g_currentActorState = saved; }
    } currentScope{savedState};
    g_currentActorState = state;

    if (state->completed) {
        runtimeActor.status.store(ActorStatus::Dead);
        return;
    }
    // Its budget and stack limit into this worker's preemption slots for the run, and the
    // budget back out after it (whichever way the run ends).
    PreemptSlotScope preemptSlots(state);
    // Its current coroutine likewise: in for the run, back out after (ActorState::currentCoro).
    // Runs on this worker frame, which the post-switch check holds to this thread.
    struct CurrentCoroScope {
        ActorState* s;
        CoroutineContext* worker;
        ~CurrentCoroScope() {
            s->currentCoro = g_currentCoro;
            g_currentCoro = worker;
        }
    } currentCoroScope{state, g_currentCoro};
    g_currentCoro = state->currentCoro;

    // A fiber is on one worker at a time. A second worker arriving while the first is still
    // switched in is two workers on one stack, which crashes later somewhere unrelated: name
    // it here, with the site that last made the actor Runnable.
    const bool checks = g_actorInvariants();
    const unsigned long me = checks ? getCurrentThreadId() : 0;
    const unsigned long already = checks ? runtimeActor.diag->onCpu.exchange(me, std::memory_order_acq_rel) : 0;
    noteLife(&runtimeActor, 'E', 0);
    // The worker that runs it popped it Runnable -> Running; only a kill (Dead) changes that before
    // the switch.
    if (checks) {
        const ActorStatus s = runtimeActor.status.load();
        if (s != ActorStatus::Running && s != ActorStatus::Dead) {
            actorInvariant(&runtimeActor, "switched in neither Running nor Dead (x: the status, as ActorStatus)", nullptr,
                           uint64_t(s), 0, 0);
        }
    }
    if (checks && state->runtimeActor != &runtimeActor) {
        actorInvariant(&runtimeActor, "switched in through a state that names another actor (x: the state's actor)",
                       nullptr, uint64_t(uintptr_t(state->runtimeActor)), 0, 0);
    }
    if (already != 0) {
        actorInvariant(&runtimeActor, "DOUBLE RUN: switched in while still switched in on another worker (x: this "
                                      "thread; y: the other; z: the site that last made it Runnable, 1 spawn 2 park "
                                      "probe 3 preemption 4 wake, whose thread is in the ring)",
                       nullptr, me, already, uint64_t(runtimeActor.diag->runnableSite.load()));
    }
    struct OnCpuScope {
        RuntimeActor& a;
        bool on;
        ~OnCpuScope() {
            if (!on) return;
            noteLife(&a, 'L', char('0' + int(a.status.load())));
            a.diag->onCpu.store(0, std::memory_order_release);
        }
    } onCpuScope{runtimeActor, checks};

    if (!state->interpState) {
        // --- JIT mode: real stack context switch ---
        actorTrace("JIT_ENTER actor %p rip=%p rsp=%p",
            state->runtimeActor, (void*)state->actorCtx.rip, (void*)state->actorCtx.rsp);
        // Validate actor context before switching
        if (state->actorCtx.rip == 0) {
            actorInvariant(&runtimeActor, "its saved rip is null as it is switched in", nullptr, 0, 0, 0);
            runtimeActor.status.store(ActorStatus::Dead);
            state->completed = true;
            return;
        }
        if (state->actorCtx.rsp == 0) {
            actorInvariant(&runtimeActor, "its saved rsp is null as it is switched in", nullptr, 0, 0, 0);
            runtimeActor.status.store(ActorStatus::Dead);
            state->completed = true;
            return;
        }
        // Check stack pointer is within the allocated stack
        // (or on the stack of the coroutine it yielded inside: rspOnActorStacks).
        if (state->stackBase && state->stackSize > 0) {
            auto rsp = (uint8_t*)state->actorCtx.rsp;
            if (!rspOnActorStacks(state, rsp)) {
                actorInvariant(&runtimeActor, "its saved rsp is outside its stack and its coroutine's as it is switched in "
                                              "(x: the rsp; y: its stack's base)",
                               nullptr, uint64_t(uintptr_t(rsp)), uint64_t(uintptr_t(state->stackBase)), 0);
                runtimeActor.status.store(ActorStatus::Dead);
                state->completed = true;
                return;
            }
        }
        // Worker entering actor: tell ASan we're switching from the
        // worker thread's main stack into the actor's fiber stack.
        // On return: if the actor died (oneway bounce — VEH / entry
        // death / stack-overflow), finish with nullptr to match the
        // dying fiber's start(fake_stack_save=nullptr). A normal yield
        // uses paired start on the actor side, so finish(fss) restores
        // the worker fake-stack saved at enter.
#ifdef PHORM_ASAN_BUILD
        {
            void* fss = nullptr;
            __sanitizer_start_switch_fiber(
                &fss,
                state->stackBase + getPageSize(),
                state->stackSize);
            phorm_context_switch(&state->workerCtx, &state->actorCtx);
            if (state->completed) {
                __sanitizer_finish_switch_fiber(nullptr, nullptr, nullptr);
            } else {
                __sanitizer_finish_switch_fiber(fss, nullptr, nullptr);
            }
        }
#else
        phorm_context_switch(&state->workerCtx, &state->actorCtx);
#endif
        if (checks && !state->completed && state->stackBase && state->stackSize > 0) {
            auto* rsp = reinterpret_cast<uint8_t*>(state->actorCtx.rsp);
            if (!rspOnActorStacks(state, rsp)) {
                actorInvariant(&runtimeActor, "it switched out with its saved rsp outside its stack and its coroutine's "
                                              "(x: the rsp; y: its stack's base)",
                               nullptr, uint64_t(uintptr_t(rsp)), uint64_t(uintptr_t(state->stackBase)), 0);
            }
        }
        actorTrace("JIT_EXIT actor %p completed=%d",
            state->runtimeActor, state->completed);
    } else {
        // --- Interpreter mode: delegate to callback ---
        auto* cbs = getRuntimeCallbacks();
        if (cbs && cbs->actorRun) {
            cbs->actorRun(nullptr, &runtimeActor, *state);
        }
    }

    // Back from the actor, either engine: this frame must be resumed by the thread that switched in
    // from it (another thread here returned through a worker context that was not its own), with the
    // actor still marked as switched in by it and the thread's current actor unchanged. Direct TLS
    // reads are right here only because this checks the thread is the same.
    if (checks) {
        const unsigned long back = getCurrentThreadId();
        if (back != me) {
            actorInvariant(&runtimeActor, "the worker frame that switched it in resumed on another thread (x: the "
                                          "thread that switched in; y: this one)",
                           nullptr, me, back, 0);
        }
        const unsigned long onNow = runtimeActor.diag->onCpu.load(std::memory_order_acquire);
        if (onNow != me) {
            actorInvariant(&runtimeActor, "switched back, but marked switched in on another thread (x: this worker's "
                                          "thread; y: the mark)",
                           nullptr, me, onNow, 0);
        }
        if (currentActorStateNow() != state) {
            actorInvariant(&runtimeActor, "the thread's current actor changed during the run (x: the current actor's "
                                          "state; y: its own)",
                           nullptr, uint64_t(uintptr_t(currentActorStateNow())), uint64_t(uintptr_t(state)), 0);
        }
        actorDrainInvariants();   // what the fiber queued, printed here on the worker's own stack
    }

    // Don't transition status here: we're still inside the actor's run.
    // The worker loop handles all status transitions after the run returns.
    // state->completed is checked by the worker loop.

}

static ActorRuntime* ensureRuntime() {
    if (!s_runtime) {
        s_runtime = new ActorRuntime();
        // kWorkers defaults to -1 = auto; anything <= 0 resolves the same way.
        static const int workersFlag = kWorkers.asInt();
        int workers = workersFlag;
        if (workers <= 0) workers = resolveAutoWorkerCount();
        s_runtime->start(workers);
        s_runtimeStarted = true;
        // The run's end waits for the actors through this, so it names no actor code
        // (image_run.h).
        phorm_register_actor_shutdown(&phorm_actor_shutdown);
    }
    return s_runtime;
}

// Explicit kill intrinsic exposed to Phorm as `kill(a)`. Actor handles
// are weak references (like Erlang PIDs / Akka ActorRefs / Tokio
// JoinHandles) — spawn() returns actor<T>*, a raw pointer with no
// destructor. Dropping the pointer does nothing; callers must invoke
// kill() to force termination before the body returns naturally.
//
// Takes the handle value (an int64 that's actually a RuntimeActor*).
// Safe to call with 0 or a stale handle (validates via the shard lock +
// map lookup + canary before touching state).
extern "C" void phorm_actor_kill(int64_t rawVal) {
    if (rawVal == 0) return;
    if (!s_runtime) return;

    actorTrace("KILL-EXPLICIT actor id %lld", (long long)rawVal);
    // Hold the actor's shard lock across BOTH the map lookup AND the
    // subsequent RuntimeActor dereferences. Releasing between the two
    // lets the worker loop's cleanup path erase the actor (freeing
    // RuntimeActor) and turn the next deref into a UAF — the race that
    // the Bug 1 test reproduces under PHORM_RACE_PERTURB. visit holds
    // the shard lock for the duration of the callback, and cleanupDead
    // visits the same shard for erase, so the two serialize.
    s_runtime->actors_.visit(rawVal, [&](std::unique_ptr<RuntimeActor>& slot) {
        RuntimeActor* actor = slot.get();
        racePerturbYield();  // expose Bug 1 window; safe — shard lock held
        auto* state = static_cast<ActorState*>(actor->userData);
        if (state && state->canary != ActorState::CANARY) return;  // already cleaned up
        s_runtime->killActor(actor, /*unwind=*/true);
        // State cleanup is handled by the worker loop or shutdown.
    });
}

// JIT entry trampoline — called on first context switch into an actor.
// Resolves funcId → native code, calls the body, marks dead, switches back.
extern "C" void phorm_actor_entry();

// ============================================================================
// Spawn Phase Timing
// ============================================================================
//
// Per-phase rdtsc instrumentation for phorm_actor_spawn. Compiled in only
// when PHORM_SPAWN_TIMING is defined (add it to the Release preprocessor
// defines in platphorm.vcxproj). Useful for diagnosing which part of the
// spawn hot path (malloc, init, stack alloc, actors_ insert, run-queue
// push) costs what at different worker counts.
//
// phorm_spawn_timing_dump() emits a single summary line to stderr. Call
// it from shutdown or from a Phorm intrinsic. Per-thread totals; for a
// single-producer bench (main spawns everything) that's sufficient.

#ifdef PHORM_SPAWN_TIMING
struct SpawnPhaseTotals {
    uint64_t malloc_cy = 0;
    uint64_t init_cy = 0;
    uint64_t allocStack_cy = 0;
    uint64_t spawnActor_cy = 0;
    uint64_t scheduleActor_cy = 0;
    uint64_t count = 0;
};
static thread_local SpawnPhaseTotals g_spawnTotals;
#endif // PHORM_SPAWN_TIMING

extern "C" void phorm_spawn_timing_dump() {
#ifdef PHORM_SPAWN_TIMING
    if (g_spawnTotals.count == 0) return;
    auto& t = g_spawnTotals;
    uint64_t total = t.malloc_cy + t.init_cy + t.allocStack_cy + t.spawnActor_cy + t.scheduleActor_cy;
    std::fprintf(stderr,
        "[spawn-timing] n=%llu total=%.1fMcy  malloc=%.1f%% init=%.1f%% allocStack=%.1f%% spawnActor=%.1f%% scheduleActor=%.1f%%\n",
        (unsigned long long)t.count, total / 1e6,
        100.0 * t.malloc_cy / total,
        100.0 * t.init_cy / total,
        100.0 * t.allocStack_cy / total,
        100.0 * t.spawnActor_cy / total,
        100.0 * t.scheduleActor_cy / total);

    // Sub-breakdown of the largest slice.
    auto& s = g_spawnActorSub;
    if (s.count > 0) {
        uint64_t st = s.make_cy + s.fields_cy + s.insert_cy;
        std::fprintf(stderr,
            "[spawnActor-sub] n=%llu total=%.1fMcy (%.1f%% of spawn)  "
            "makeRuntimeActor=%.1f%% fields=%.1f%% mapInsert=%.1f%%  "
            "| per-spawn: make=%llucy fields=%llucy insert=%llucy\n",
            (unsigned long long)s.count, st / 1e6, 100.0 * st / total,
            100.0 * s.make_cy / st, 100.0 * s.fields_cy / st, 100.0 * s.insert_cy / st,
            (unsigned long long)(s.make_cy / s.count),
            (unsigned long long)(s.fields_cy / s.count),
            (unsigned long long)(s.insert_cy / s.count));
    }
    // Absolute per-spawn cycles for every coarse phase, so a percentage of a
    // shrinking total cannot be mistaken for an improvement.
    std::fprintf(stderr,
        "[spawn-cycles]  per-spawn total=%llucy  malloc=%llu init=%llu "
        "allocStack=%llu spawnActor=%llu scheduleActor=%llu\n",
        (unsigned long long)(total / t.count),
        (unsigned long long)(t.malloc_cy / t.count),
        (unsigned long long)(t.init_cy / t.count),
        (unsigned long long)(t.allocStack_cy / t.count),
        (unsigned long long)(t.spawnActor_cy / t.count),
        (unsigned long long)(t.scheduleActor_cy / t.count));
#endif
}

extern "C" int64_t phorm_actor_spawn(void* funcPtr, void* interp, void* env, int64_t envDropFn, int64_t stackKB, const char* name) {
#ifdef PHORM_SPAWN_TIMING
    uint64_t t0 = __rdtsc();
#endif

    // Per-spawn stack size from `spawn<N>(...)`. 0 means use the runtime
    // default. Range is enforced by the parser/type-checker (4..1024); any
    // out-of-range value here is treated as "use default" so a stale .pmod
    // can't crash the runtime.
    if (!name) {
        fprintf(stderr, "phorm_actor_spawn: the spawn site passed no actor name\n");
        phorm_run_env_drop(reinterpret_cast<int64_t>(env), envDropFn, "phorm_actor_spawn");
        return 0;
    }
    size_t actorStack = computeActorStackSize();
    if (stackKB >= 4 && stackKB <= 1024) {
        actorStack = static_cast<size_t>(stackKB) * 1024;
    }

    // Allocate via phorm_malloc so PHORM_TRACK_ALLOCS sees the ActorState
    // under the caller's Phorm source hint (interpreter) or the JIT return
    // address (JIT).
    void* stateMem = phorm_malloc(sizeof(ActorState));
    auto* state = new (stateMem) ActorState();
    state->function = funcPtr;
    state->name = name;
    state->firstRun = true;
    state->completed = false;

#ifdef PHORM_SPAWN_TIMING
    uint64_t t1 = __rdtsc();
#endif

    // The arguments' env: the actor's from here, dropped and freed at its death.
    state->environmentPtr = reinterpret_cast<int64_t>(env);
    state->envDropFn = envDropFn;

    std::memset(&state->workerCtx, 0, sizeof(SwitchContext));
    std::memset(&state->actorCtx, 0, sizeof(SwitchContext));
    state->actorCtx.mxcsr = 0x1F80;
    state->actorCtx.x87cw = 0x037F;

#ifdef PHORM_SPAWN_TIMING
    uint64_t t2 = __rdtsc();
#endif

    bool jitMode = (interp == nullptr && phorm_get_jit_dispatch_table() != nullptr);

    if (jitMode) {
        state->stackSize = actorStack;
        state->stackBase = allocateJitStack(actorStack);
        if (!state->stackBase) {
            dropActorEnv(state);
            state->~ActorState();
            phorm_free(state);
            fprintf(stderr, "phorm_actor_spawn: failed to allocate actor stack\n");
            return 0;
        }
        claimFiberStack(state->stackBase, state);
        size_t guardSize = getPageSize();
        state->stackTop = state->stackBase + guardSize + actorStack;

        // TEMPORARY: paint the usable stack so the
        // reclaim path can report a HIGH-WATER MARK. The preempt hook cannot answer
        // this -- it only runs in JIT'd Phorm code, and the suspicion is that the
        // depth is spent in Win32/C++ frames (CreateProcessW and friends) where no
        // Phorm code runs at all. A fill plus a scan has no such blind spot.
        if (g_actorStackPaint())
            std::memset(state->stackBase + guardSize, 0xCD, actorStack);

        uintptr_t sp = reinterpret_cast<uintptr_t>(state->stackTop);
        sp &= ~static_cast<uintptr_t>(15);
        sp -= 40;
        state->actorCtx.rsp = static_cast<int64_t>(sp);
        state->actorCtx.rip = reinterpret_cast<int64_t>(&phorm_actor_entry);
    } else {
        auto* cbs = getRuntimeCallbacks();
        if (cbs && cbs->actorInitInterp) {
            cbs->actorInitInterp(interp, *state, actorStack);
        }
        state->stackSize = actorStack;
    }

#ifdef PHORM_SPAWN_TIMING
    uint64_t t3 = __rdtsc();
#endif

    auto* runtime = ensureRuntime();
    RuntimeActor* actor = runtime->spawnActor(state);
    state->runtimeActor = actor;
    // The handle, read before the actor is scheduled: from then on another worker may run it
    // to its end and reclaim it before this function returns.
    const int64_t handle = actor->id;

#ifdef PHORM_SPAWN_TIMING
    uint64_t t4 = __rdtsc();
#endif

    // Schedule only after runtimeActor is wired up so no other worker
    // can pop and run the actor with an uninitialized back-pointer.
    runtime->scheduleActor(actor);

#ifdef PHORM_SPAWN_TIMING
    uint64_t t5 = __rdtsc();
    g_spawnTotals.malloc_cy        += (t1 - t0);
    g_spawnTotals.init_cy          += (t2 - t1);
    g_spawnTotals.allocStack_cy    += (t3 - t2);
    g_spawnTotals.spawnActor_cy    += (t4 - t3);
    g_spawnTotals.scheduleActor_cy += (t5 - t4);
    g_spawnTotals.count++;
#endif

    RUNTIME_DEBUG("Spawned actor id %lld (%s)", (long long)handle, jitMode ? "JIT" : "interp");
    return handle;
}

extern "C" void phorm_actor_send(int64_t actorId, int64_t messageValue, int64_t dropFn, int64_t boxed) {
    // Hold the actor's shard lock across the entire send: the worker
    // loop's cleanup path visits the same shard before erasing, so
    // while the visit callback is running the actor's mailbox /
    // mailboxMutex / mailboxCV can't be destructed underneath us.
    // Without this, send() would be a UAF on both actor->status.load() and
    // actor->mailboxMutex.lock().
    bool delivered = false;
    if (s_runtime && actorId != 0) {
        s_runtime->actors_.visit(actorId, [&](std::unique_ptr<RuntimeActor>& slot) {
            RuntimeActor* actor = slot.get();
            if (actor->status.load() == ActorStatus::Dead) return;
            racePerturbYield();  // expose Bug 2 window; safe — shard lock held

            s_runtime->send(actor, Message(messageValue, dropFn, boxed != 0));
            delivered = true;
        });
    }
    // Sent to an actor that has ended (or never was): the sender gave the message up, so it is
    // dropped here -- after the shard lock, since a drop function is Phorm code.
    if (!delivered) phorm_drop_unreceived_message(messageValue, dropFn, boxed != 0, "send to an ended actor");
}

extern "C" int64_t phorm_actor_self() {
    if (!g_currentActorState) return 0;
    return g_currentActorState->runtimeActor->id;
}

// Records the suspend point an actor body is parked at. Called from
// the IR drop-elaboration inserts immediately before every actor
// suspend op (__actor_receive, __actor_receive_tmo, __check_preempt,
// or any CALL into a may-suspend Phorm function — see
// drop_elaboration.cpp::collectSuspendPoints). The frame destructor
// that the kill / death-cleanup path eventually invokes uses this ID
// to pick the per-suspend live-slot set, and `frameRbp` to base the
// per-slot offsets.
//
// Captures caller's RBP via _AddressOfReturnAddress: with the standard
// `push rbp; mov rbp, rsp` prologue, the saved-RBP slot lives at
// _AddressOfReturnAddress() - 8 of the helper's own frame, and the
// value there is the caller's RBP — i.e. the body's RBP. This works
// for indirect suspends (e.g. body → net.io_read → _io_read) where
// actorCtx.rbp would otherwise point deep into the runtime helper
// chain rather than at the body frame.
// Caller passes RBP explicitly: under MSVC's frame-pointer omission in
// Release, `*(_AddressOfReturnAddress()-8)` does not hold the caller's
// saved RBP but whatever the caller most recently spilled near
// top-of-stack. IRGen emits `__actor_set_suspend(N, rbp)` with RBP loaded
// into the second arg register before the CALL.
// Never inlined: phorm_coro_resume_marked_on calls it after a resume that may have moved the actor
// to another worker, and its read of g_currentActorState must be that thread's (noinline.h).
void actorTraceSuspendRecord(const ActorState* s, int32_t suspendId, void* rbp) {
    // The checkpoint HISTORY is what a missed drop needs: the frame dtor drops
    // the live-set of whichever checkpoint was last recorded, so seeing only
    // the final value cannot distinguish "never advanced past the coroutine's
    // creation" from "advanced and then cleared".
    actorTrace("SET_SUSPEND id=%d rbp=%p (was id=%d)", suspendId, rbp, s->currentSuspendId);
    // THE PRODUCER HALF of the frame window the dtor prints. The dtor showing
    // garbage answers nothing on its own: a slot can be garbage because it was
    // never initialised, or because it was valid here and got overwritten later.
    // Only the same window at both ends separates those, which is why this is
    // paired with the FRAME_DTOR dump rather than left to inference.
    // NO watermark sample here. This runs ON the fiber, so the sampling call and
    // the trace fprintf beside it deepen the mark they are reporting. Depth
    // attribution comes from traceStackFrames on the reclaim path, which runs on
    // the worker stack and perturbs nothing.
    traceFrameWindow("SET_SUSPEND", rbp);
}

extern "C" void phorm_actor_set_suspend(int32_t suspendId, void* rbp) {
    if (g_currentActorState) actorRecordSuspend(g_currentActorState, suspendId, rbp);
}

void phorm_actor_invoke_frame_dtor(ActorState* state) {
    if (!state || state->currentSuspendId < 0 || state->frameRbp == nullptr) {
        // The early return is silent, so trace it: "no cleanup ran" and "cleanup
        // ran but dropped nothing" are different bugs that look identical from
        // the outside (a stranded fiber stack either way).
        actorTrace("FRAME_DTOR skip state=%p suspendId=%d frameRbp=%p",
                   (void*)state, state ? state->currentSuspendId : -1,
                   state ? state->frameRbp : nullptr);
        return;
    }
    uint32_t bodyFuncId = static_cast<uint32_t>(
        reinterpret_cast<uintptr_t>(state->function));
    uint32_t dtorId = phorm_get_frame_dtor(bodyFuncId);
    // suspendId selects WHICH suspend/crash checkpoint's live-set the frame
    // destructor drops, so a dtor that runs at the wrong checkpoint frees
    // nothing while still reporting as having run.
    // Also read the slot the dtor is about to drop THROUGH. The dtor reading a
    // clobbered frame and the dtor running at the wrong checkpoint both present
    // as "ran, freed nothing"; the slot's value separates them.
    void* slot = nullptr;
    if (state->frameRbp) {
        std::memcpy(&slot, static_cast<char*>(state->frameRbp) - 8, sizeof(slot));
    }
    actorTrace("FRAME_DTOR enter state=%p suspendId=%d frameRbp=%p body=%u dtor=%u slot[-8]=%p exitReason=%d",
               (void*)state, state->currentSuspendId, state->frameRbp,
               bodyFuncId, dtorId, slot, (int)state->exitReason);
    // IS THE FRAME EVEN INSIDE THE ACTOR'S OWN STACK? The dtor reads offsets from
    // frameRbp on the assumption that it addresses the suspended body's frame on
    // this actor's fiber stack, which the caller has not freed yet. If frameRbp is
    // outside [stackBase, stackBase+stackSize) then the assumption is already gone
    // and every offset below is someone else's memory -- a different bug from the
    // frame being stale, and only the bounds distinguish them.
    // Bounds are [stackBase + guardPage, stackTop): allocateJitStack hands back the
    // ALLOCATION base, and the spawn path sets stackTop = stackBase + guardSize +
    // requested (a guard page sits below the usable region). Testing against
    // stackBase+stackSize instead reports every healthy frame as OUTSIDE, which is
    // the wrong alarm to raise.
    {
        const char* base = reinterpret_cast<const char*>(state->stackBase);
        const char* top  = reinterpret_cast<const char*>(state->stackTop);
        const char* rbpc = reinterpret_cast<const char*>(state->frameRbp);
        const bool inside = base && top && rbpc > base && rbpc <= top;
        actorTrace("FRAME_DTOR   stackBase=%p stackTop=%p frameRbp %s (bytes below top %lld)",
                   (void*)base, (void*)top,
                   inside ? "inside" : "*** OUTSIDE ***",
                   top ? (long long)(top - rbpc) : 0LL);
    }
    // THE WHOLE FRAME WINDOW, not just slot[-8]. One slot answers "is the frame
    // clobbered"; it cannot answer "is this the right checkpoint", which is the
    // other half of the split this trace exists to make.
    traceFrameWindow("FRAME_DTOR", state->frameRbp);
    void** jitTable = phorm_get_jit_dispatch_table();
    if (dtorId != UINT32_MAX) {
        DISPATCH_TRACE("actor_frame_dtor", jitTable && jitTable[dtorId]);
    }
    if (dtorId != UINT32_MAX && jitTable) {
        void* dtorAddr = jitTable[dtorId];
        if (dtorAddr) {
            using DtorFn = void(*)(int32_t, void*);
            reinterpret_cast<DtorFn>(dtorAddr)(state->currentSuspendId, state->frameRbp);
        }
    }
    state->currentSuspendId = -1;
    state->frameRbp = nullptr;
}

extern "C" int phorm_actor_alive(int64_t actorId) {
    if (!s_runtime || actorId == 0) {
        actorTrace("ALIVE id=0x%llx (early-return 0: runtime=%p actorId=%lld)",
                   (unsigned long long)actorId, (void*)s_runtime, (long long)actorId);
        return 0;
    }
    // Validate the handle is still a known actor under the shard lock —
    // without this, the worker loop may have erased the entry and
    // freed the RuntimeActor, making the dereferences below a UAF.
    int result = 0;
    bool visited = false;
    int rawStatus = -1;
    s_runtime->actors_.visit(actorId, [&](std::unique_ptr<RuntimeActor>& slot) {
        RuntimeActor* actor = slot.get();
        visited = true;
        rawStatus = static_cast<int>(actor->status.load());
        result = (actor->status.load() != ActorStatus::Dead) ? 1 : 0;
    });
    actorTrace("ALIVE actor id %lld visited=%d status=%d result=%d",
               (long long)actorId, visited ? 1 : 0, rawStatus, result);
    return result;
}

// Read the actor's stamped ExitReason. Returns the u8 tag value of
// `enum class ExitReason` (see platphorm/actor_runtime.h) — or
// `ExitReason::Unknown` (0) when the actor handle is null, the runtime
// is gone, or the actor has already been erased from the map.
//
// Race window: cleanup eventually erases the dying actor from
// `actors_` and frees ActorState. Calling this AFTER cleanup ran for
// the target actor returns Unknown (the visit miss). In practice
// callers query right after `wait_for_actor` returns true, when the
// status flipped to Dead but cleanup hasn't yet run on a worker, so
// the visit hits and the reason is correct.
extern "C" int phorm_actor_exit_reason(int64_t actorId) {
    if (!s_runtime || actorId == 0) return (int)ExitReason::Unknown;
    // First try the live actor map: if the actor's still in there (the
    // narrow window between status->Dead and cleanup), pull the reason
    // straight from ActorState. After cleanup the visit misses, so fall
    // through to the graveyard, which cleanupDead populated atomically
    // before tearing the state down.
    int result = (int)ExitReason::Unknown;
    bool found = false;
    s_runtime->actors_.visit(actorId, [&](std::unique_ptr<RuntimeActor>& slot) {
        auto* state = static_cast<ActorState*>(slot->userData);
        if (state && state->canary == ActorState::CANARY) {
            result = (int)state->exitReason;
            found = true;
        }
    });
    if (!found) {
        std::string unusedMessage;
        result = (int)s_runtime->graveReason(actorId, &unusedMessage);
    }
    return result;
}

// Whether actor `actorId` has ended: erased, or Dead and not yet reclaimed.
static bool actorEnded(int64_t actorId) {
    bool dead = true;
    s_runtime->actors_.visit(actorId, [&](std::unique_ptr<RuntimeActor>& slot) {
        dead = (slot->status.load() == ActorStatus::Dead);
    });
    return dead;
}

// wait_for_actor on a compiled actor: the actor parks on its target's end (WaitSet Death, woken
// by the target's reclaim) and on its deadline, and its worker runs other actors meanwhile, as
// actor_sleep_ms frees it. The thread wait below held the worker instead, so on one worker the
// actor waited for never ran and every wait ran to its limit (uge's poker lobby, stopping its
// tables, house bots and tournaments one at a time, each its whole 10 or 30 s, on the droplet's
// one vCPU). Armed before each check, so an end between the check and the park publishes Death
// for the worker's park probe; armed again after every wake, since arm clears what a wake left.
bool actorDeathWaitBegin(ActorState* state, int64_t target) {
    return s_runtime->addDeathWaiter(target, state->runtimeActor->id);
}

DeathWaitStep actorDeathWaitStep(ActorState* state, int64_t target, int64_t deadline, bool first) {
    s_runtime->armDeathWait(state->runtimeActor, deadline, first);
    racePerturbYield();  // expose an end landing between the arm and the check
    if (actorEnded(target)) return DeathWaitStep::Ended;
    // A timer fires only once its deadline has passed, so a deadline checked after the arm
    // cannot have fired unseen.
    if (deadline > 0 && steadyNowMs() >= deadline) return DeathWaitStep::TimedOut;
    if (actorKilledNow(state)) return DeathWaitStep::TimedOut;
    return DeathWaitStep::Park;
}

void actorDeathWaitEnd(ActorState* state, int64_t target) {
    state->runtimeActor->wait.reset();
    s_runtime->removeDeathWaiter(target, state->runtimeActor->id);
}

static int actorWaitForEnd(ActorState* state, int64_t actorId, int64_t timeoutMs) {
    actorEntryCheck(state, "wait_for_actor");
    if (!actorDeathWaitBegin(state, actorId)) return 1;
    const int64_t deadline = timeoutMs > 0 ? steadyNowMs() + timeoutMs : 0;
    DeathWaitStep step = actorDeathWaitStep(state, actorId, deadline, true);
    while (step == DeathWaitStep::Park) {
        actorSwitchOutCheck(state, "wait_for_actor");
        PHORM_PAIRED_TO_PEER(&state->actorCtx, &state->workerCtx, state->workerPeer);
        step = actorDeathWaitStep(state, actorId, deadline, false);
    }
    actorDeathWaitEnd(state, actorId);
    return step == DeathWaitStep::Ended ? 1 : 0;
}

// Block until the actor dies or timeoutMs elapses. Returns:
//   1  — actor has died (erased or status==Dead)
//   0  — timed out, actor still alive
// timeoutMs < 0  → wait forever
// timeoutMs == 0 → non-blocking poll
// On a compiled actor it parks the actor rather than its worker's thread (actorWaitForEnd); an
// interpreted actor's is the interpreter's intercept (the same steps), so here only with a zero
// timeout; off an actor it waits on the thread.
extern "C" int phorm_actor_wait(int64_t actorId, int64_t timeoutMs) {
    if (!s_runtime || actorId == 0) return 1;  // null handle treated as dead
    ActorState* state = g_currentActorState;
    if (state && !state->interpState && timeoutMs != 0) return actorWaitForEnd(state, actorId, timeoutMs);
    std::unique_lock<std::mutex> lock(s_runtime->actorsMutex_);
    // The wait ends at the actor's RECLAIM -- its entry erased (cleanupDead, which notifies
    // deathCV_ after the erase) -- as the in-actor wait (actorWaitForEnd) does, not when a kill
    // marks it Dead. A kill cannot stop a body that is running (a straight-line one runs to its
    // end; a loop's preemption check stops it), and the reclaim comes only once the worker running
    // it has let it go: a wait ending at the mark let the body write after it (spawn_move_selftest's
    // hang: a killed actor's late write over the next one's flag).
    auto isDead = [&]() { return !s_runtime->actors_.visit(actorId, [](std::unique_ptr<RuntimeActor>&) {}); };
    if (isDead()) return 1;
    if (timeoutMs == 0) return 0;
    if (timeoutMs < 0) {
        s_runtime->deathCV_.wait(lock, isDead);
        return 1;
    }
    bool died = s_runtime->deathCV_.wait_for(
        lock, std::chrono::milliseconds(timeoutMs), isDead);
    return died ? 1 : 0;
}

// ============================================================================
// Monitor / Demonitor C entry points
// ============================================================================
//
//   - MonitorRef is opaque i64, sourced from ActorRuntime::nextMonitorRef_.
//   - Each MonitorEntry stores an IRGen-synthesised thunk identified by
//     funcId; dispatchMonitorThunk routes it through the JIT dispatch
//     table or the RuntimeCallbacks interpreter bridge.
//   - On target death, cleanupDead drains the entry list (under
//     monitorsMutex, then drops the lock) and invokes each thunk.
//   - On monitor-install for an already-Dead target, the thunk runs
//     synchronously here, no entry persists, return 0.

// Resolve a monitor thunk's funcId to native code via the JIT dispatch
// table; if no native code is registered, fall back to the interpreter
// callback. Mirrors the env-drop / env-copy pattern in thread_runtime
// (see runtime_callbacks.h::closureEnvDrop) so MonitorEntry can stay
// uniform across JIT and interpreter modes.
void dispatchMonitorThunk(int64_t thunkFuncId,
                          int64_t closureValue,
                          int64_t monitorRef,
                          int     exitReason,
                          const char* exitMessage,
                          size_t  exitMessageLen,
                          int64_t watcherId) {
    if (thunkFuncId == 0) return;
    void* native = phorm_jit_dispatch_entry(static_cast<uint32_t>(thunkFuncId));
    if (!native) {
        // Runs on the death path of an actor, where a throw would abandon the
        // rest of the teardown. Report instead -- a monitor that silently never
        // fires is indistinguishable from a target that never died.
        std::fprintf(stderr,
            "phorm monitor: no dispatch entry for thunk (funcId=%lld)"
            " -- death notification not delivered\n", (long long)thunkFuncId);
        return;
    }
    using ThunkFn = void (*)(int64_t, int64_t, int, const char*, size_t, int64_t);
    reinterpret_cast<ThunkFn>(native)(
        closureValue, monitorRef, exitReason,
        exitMessage, exitMessageLen, watcherId);
}

extern "C" int64_t phorm_actor_monitor_install(
    int64_t targetActorId,
    int64_t watcherActorId,
    int64_t thunkFuncId,
    int64_t closureValue) {
    if (!s_runtime || targetActorId == 0 || thunkFuncId == 0) return 0;

    // Reserve a fresh ref up-front so the synchronous-delivery path
    // (target already dead) and the install path agree on the same
    // value. The caller never reads it back when we return 0, but
    // having a single allocation site keeps the lifecycle obvious.
    int64_t ref = s_runtime->nextMonitorRef_.fetch_add(
        1, std::memory_order_relaxed);

    // Two outcomes: (a) target alive → push entry under shard lock +
    // monitorsMutex; (b) target dead/erased → invoke the thunk
    // synchronously and return 0 so the caller doesn't think there's
    // an entry to demonitor later.
    bool installed = false;
    int  exitReasonInt = (int)ExitReason::Unknown;
    std::string exitMessage;

    s_runtime->actors_.visit(targetActorId,
        [&](std::unique_ptr<RuntimeActor>& slot) {
        RuntimeActor* target = slot.get();
        if (target->status.load() == ActorStatus::Dead) {
            // Already-Dead-but-still-in-map window. Snapshot the
            // reason so we can fire synchronously after we drop the
            // shard lock. Don't add an entry — cleanupDead would
            // never visit it (we're already past the death point).
            auto* state = static_cast<ActorState*>(target->userData);
            if (state && state->canary == ActorState::CANARY) {
                exitReasonInt = (int)state->exitReason;
                exitMessage   = deathMessage(state);
            }
            return;
        }
        std::lock_guard<std::mutex> ml(target->monitorsMutex);
        MonitorEntry e;
        e.watcherId    = watcherActorId;
        e.monitorRef   = ref;
        e.thunkFuncId  = thunkFuncId;
        e.closureValue = closureValue;
        target->monitors.push_back(std::move(e));
        installed = true;
    });

    if (installed) return ref;

    // Synchronous-delivery path. If the visit missed entirely,
    // also try the graveyard so a freshly-cleaned-up target still
    // produces a useful reason for the watcher (Item 1's invariant).
    if (exitReasonInt == (int)ExitReason::Unknown) {
        exitReasonInt = (int)s_runtime->graveReason(targetActorId, &exitMessage);
    }
    dispatchMonitorThunk(thunkFuncId, closureValue, ref,
                         exitReasonInt, exitMessage.c_str(), exitMessage.size(),
                         watcherActorId);
    return 0;
}

extern "C" int32_t phorm_actor_demonitor(
    int64_t targetActorId,
    int64_t monitorRef,
    int64_t* outClosureValue) {
    if (outClosureValue) *outClosureValue = 0;
    if (!s_runtime || targetActorId == 0 || monitorRef == 0) return 0;

    int32_t found = 0;
    s_runtime->actors_.visit(targetActorId,
        [&](std::unique_ptr<RuntimeActor>& slot) {
        RuntimeActor* target = slot.get();
        std::lock_guard<std::mutex> ml(target->monitorsMutex);
        for (auto it = target->monitors.begin();
             it != target->monitors.end(); ++it) {
            if (it->monitorRef == monitorRef) {
                if (outClosureValue) *outClosureValue = it->closureValue;
                target->monitors.erase(it);
                found = 1;
                return;
            }
        }
    });
    return found;
}

// ============================================================================
// JIT Entry Trampoline
// ============================================================================
//
// When a JIT actor is first resumed, the context switch jumps here.
// Resolves funcId → native code via dispatch table, calls the body,
// marks dead on return, context-switches back to worker.

extern "C" void phorm_actor_entry() {
    ActorState* state = g_currentActorState;
    if (!state) std::abort();
    // First-time arrival on this fiber's stack — clear ASan's
    // stack_switching_ flag set by the worker's start_switch_fiber and
    // capture the worker's stack range so future actor→worker switches
    // can restore it as ASan's tracked stack instead of NULL/0.
#ifdef PHORM_ASAN_BUILD
    phorm_fiber_entry_finish(&state->workerPeer);
#else
    phorm_fiber_entry_finish();
#endif

    // Resolve funcId → native code via the shared JIT dispatch table
    auto funcId = reinterpret_cast<uintptr_t>(state->function);
    void** dtab = phorm_get_jit_dispatch_table();
    void* nativeCode = dtab[funcId];

    // Fiber faults (HW + C++ 0xE06D7363) are recovered by Mechanism B
    // in fiber_seh.cpp: VEH rewrites Rip → fiber_fault_return and
    // CONTINUE_EXECUTION — this catch is not the primary path for JIT
    // fiber throws (EH never starts). Keep the try/catch as a safety
    // net for any throw that somehow completes unwind onto entry
    // (Mechanism A shape; needs correct JIT .pdata).
    //
    // The body takes one argument, its environment (null when it has no parameters):
    // genActorFunctionDecl binds the declared parameters from it.
    try {
        using BodyFn = void (*)(void*);
        // From here the actor has frames: a kill unwinds them (killActor) rather than dropping it.
        state->firstRun = false;
        reinterpret_cast<BodyFn>(nativeCode)(reinterpret_cast<void*>(state->environmentPtr));
        // Body returned — actor is dead. Stamp Normal here on the JIT path;
        // the interpreter's equivalent sites in interpreter_actors.cpp do the
        // same on their three return-detection branches.
        state->completed = true;
        // A killed actor ends here too, once it has unwound (actor-kill-unwind).
        state->exitReason = state->killRequested.load(std::memory_order_acquire) ? ExitReason::Killed
                                                                                 : ExitReason::Normal;
    } catch (const std::exception& e) {
        state->completed = true;
        if (state->exitReason == ExitReason::Unknown) {
            state->exitReason = ExitReason::Exception;
            state->exitMessage = e.what();
        }
        if (state->runtimeActor) {
            state->runtimeActor->status.store(ActorStatus::Dead);
        }
        // Phorm locals: worker death-cleanup runs frame_dtor. C++ frames
        // above already unwound through this catch.
    } catch (...) {
        state->completed = true;
        if (state->exitReason == ExitReason::Unknown) {
            state->exitReason = ExitReason::Exception;
        }
        if (state->runtimeActor) {
            state->runtimeActor->status.store(ActorStatus::Dead);
        }
    }
#ifdef PHORM_ASAN_BUILD
    // Abandoning this fiber without unwinding — scrub ASan frame redzones.
    __asan_handle_no_return();
#endif
    // Dying fiber: oneway (ASan start with fake_stack_save=nullptr). The
    // worker's enter path finishes with nullptr when it sees completed.
    actorSwitchOutCheck(state, "death");
    phorm_context_switch_oneway(&state->actorCtx, &state->workerCtx,
                                 PHORM_PEER_BOTTOM(state->workerPeer),
                                 PHORM_PEER_SIZE(state->workerPeer));
    std::abort();  // Should never reach here
}

// ============================================================================
// JIT Receive — blocks actor by context-switching back to worker
// ============================================================================

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4297)  // throw in extern "C" — intentional for programming errors
#endif
void WaitSet::dropOwnerTimer() {
    if (s_runtime) s_runtime->dropTimer(owner);
}

// Both receive primitives hand back the message WORD as sent: the value itself for
// a message of <= 8 bytes, the address of the sender's heap cell for a larger one.
// The receiving IR takes it from there (irgen genRecvIntrinsic's shape), so drop
// elaboration sees who owns the message.
extern "C" int64_t phorm_actor_receive() {
    ActorState* state = g_currentActorState;
    if (!state) {
        throw std::runtime_error("phorm_actor_receive: not in actor context");
    }
    actorEntryCheck(state, "receive");

    while (true) {
        Message message;
        if (s_runtime->tryReceiveOrSuspend(state->runtimeActor, message)) {
            state->runtimeActor->wait.reset();
            return message.value;
        }
        racePerturbYield();  // expose a send between arming the receive and the switch out
        // Killed: no message, and the receiving frame's unwind edge drops what it owns.
        if (actorKilledNow(state)) {
            state->runtimeActor->wait.reset();
            return 0;
        }
        // No message — actor parked on Message. Context-switch back to
        // worker thread (paired: actor will resume when a message
        // arrives via notifyActor(Message)).
        actorSwitchOutCheck(state, "receive");
        PHORM_PAIRED_TO_PEER(&state->actorCtx, &state->workerCtx,
                              state->workerPeer);
        // Resumed — loop and try again. The Message bit in readyMask
        // tells us a send arrived; try_receive will succeed next.
    }
}

extern "C" int32_t phorm_actor_receive_tmo(int64_t* wordOut, int64_t timeout_ms) {
    ActorState* state = g_currentActorState;
    if (!state) {
        throw std::runtime_error("phorm_actor_receive_tmo: not in actor context");
    }
    actorEntryCheck(state, "receive with a timeout");
    auto* actor = state->runtimeActor;

    while (true) {
        // Resume probe: did the timer fire? (Either processExpiredTimers
        // woke us, or the inline timeout==0 short-circuit pre-set the
        // bit before suspending was even attempted.) Timer beats Message
        // for the receive_tmo primitive: a timeout overrides any
        // concurrent send.
        if (s_runtime->receiveTimedOut(actor)) {
            actor->wait.reset();
            return 0;
        }
        Message message;
        if (s_runtime->tryReceiveOrSuspendWithTimeout(actor, message, timeout_ms)) {
            *wordOut = message.value;
            actor->wait.reset();
            return 1;
        }
        // Two states post-call: (a) actor parked on Message+Timer
        // (timeout > 0), (b) timeout == 0 pre-set the Timer bit and the
        // actor is still Running. Re-probe so case (b) bails without an
        // erroneous context switch.
        if (s_runtime->receiveTimedOut(actor)) {
            actor->wait.reset();
            return 0;
        }
        racePerturbYield();  // expose a send between arming the receive and the switch out
        if (actorKilledNow(state)) {   // as a timeout: no message
            actor->wait.reset();
            return 0;
        }
        // Paired: actor will resume when Message or Timer fires.
        actorSwitchOutCheck(state, "receive with a timeout");
        PHORM_PAIRED_TO_PEER(&state->actorCtx, &state->workerCtx,
                              state->workerPeer);
    }
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

// actor_sleep_ms: `ms` milliseconds of waiting that, on an actor, parks the actor on a timer and
// frees its worker, where sleep_ms blocks the worker's thread for the duration. From any function,
// as receive(&m, ms) is not (only an actor's body may receive). Messages do not end it; they wait
// in the mailbox. Off an actor, and on an interpreted actor (whose code runs on the worker's own
// stack, with nothing to park), it is sleep_ms.
extern "C" void phorm_actor_sleep_ms(int64_t ms) {
    if (ms <= 0) return;
    ActorState* state = g_currentActorState;
    if (!state || state->interpState || !s_runtime) {
        phorm_sleep_ms(ms);
        return;
    }
    actorEntryCheck(state, "actor_sleep_ms");
    RuntimeActor* actor = state->runtimeActor;
    s_runtime->armSleep(actor, steadyNowMs() + ms);
    // Parked until this wait's own timer fires: receiveTimedOut tells it from a late Timer bit
    // of an earlier wait (which it clears), and a wake without one parks again, still armed.
    while (!s_runtime->receiveTimedOut(actor) && !actorKilledNow(state)) {
        actorSwitchOutCheck(state, "actor_sleep_ms");
        PHORM_PAIRED_TO_PEER(&state->actorCtx, &state->workerCtx, state->workerPeer);
    }
    actor->wait.reset();
}

// ============================================================================
// JIT Preemption Check — yields to scheduler when budget exhausted
// ============================================================================

extern "C" void phorm_actor_check_preempt(int32_t cost) { phorm_actor_preempt_slow(cost); }

// Recorded before the slow path, not only before a preemption: a stack overflow there ends the
// actor, and its frame destructor drops the live set of the suspend id it finds. After it, the id
// from before the check comes back -- what a check that does not preempt leaves -- not -1: an
// actor preempted here that dies before its next checkpoint still drops what it owns.
extern "C" void phorm_actor_preempt_cold(int64_t suspendId, void* frame) {
    const bool bracket = suspendId >= 0;
    const ActorState* before = g_currentActorState;
    const int32_t priorId = before ? before->currentSuspendId : -1;
    if (bracket) phorm_actor_set_suspend(static_cast<int32_t>(suspendId), frame);
    phorm_actor_preempt_slow(0);
    if (bracket) phorm_actor_set_suspend(priorId, frame);
}

// A preemption check's work beyond its fast path: charge `cost` to the budget slot (0 when the
// inline check has already charged it), then report an imminent stack overflow, or preempt when
// the budget is spent. On a thread running no actor nothing preempts: a spent budget there (an
// inline check that ran out, or a thread that never set its slot) is re-armed.
extern "C" void phorm_actor_preempt_slow(int64_t cost) {
    ActorState* state = g_currentActorState;
    if (!state) {
        // The slots exist if any inline check could have reached here; the legacy CALL path can
        // arrive first, on a thread whose slots no one has reserved yet.
        phorm_preempt_slots_reserve();
        const int64_t left = phorm_preempt_slot_read(PHORM_PREEMPT_BUDGET) - cost;
        phorm_preempt_slot_write(PHORM_PREEMPT_BUDGET, left > 0 ? left : kIdleBudget);
        return;
    }
    actorEntryCheck(state, "preemption");

    // Proactive stack-depth guard. Read the current SP (this frame's address);
    // if it's within DANGER_BYTES of the guard page, the actor is
    // about to walk off the bottom of its fiber stack on the next deep call.
    // The SEH fallback (above, in actorCrashHandler) is unreliable when the
    // overflow is large enough that the handler itself has no stack to run
    // on — Windows ends up terminating the whole process. Catching it here
    // (synchronously, on a stack that's still functional) lets us stamp
    // StackOverflow and yield to the worker for a graceful actor death.
    //
    // Reached at every __check_preempt: loop heads in actor bodies and in the
    // functions they reach, and the entry of a reachable function on a call
    // cycle, so loop-free recursion
    // passes it once per level. Not under the legacy linear-scan allocator,
    // which inserts only the actor body's own checks; there the SEH path is
    // the only signal, best-effort given the stack-space-for-handler problem.
    if (state->stackBase && state->stackSize > 0) {
#ifdef _MSC_VER
        volatile char dummy;
        uintptr_t rsp = reinterpret_cast<uintptr_t>(&dummy);
#else
        // Not a local's address: ASan keeps such a local off the stack (its fake stack, on by
        // default on Linux), so the test below never matched there.
        uintptr_t rsp = reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
#endif
        uintptr_t base = reinterpret_cast<uintptr_t>(state->stackBase);
        // The limit the inline check compared against: the slot's, so a coroutine's while the actor
        // runs inside one (its stack is not the actor's), and that stack's guard page below it.
        const uintptr_t limit = static_cast<uintptr_t>(phorm_preempt_slot_read(PHORM_PREEMPT_STACK_LIMIT));
        const uintptr_t guardEnd = limit - phormStackDangerBytes();
        if (limit != 0 && rsp >= guardEnd && rsp < limit) {
            // Overflow imminent. Mark the actor dead with the right
            // reason and yield. The worker resumes on workerCtx, sees
            // Dead, and runs cleanup (which includes graveyard stash).
            // THE THIRD PROBE POINT: is the suspended frame still intact HERE, at the
            // moment the fiber is abandoned? Intact here and garbage at FRAME_DTOR
            // means the writer is in the worker's cleanup; already garbage here means
            // it is the deep call chain that ran between the checkpoint and this
            // check, and the offsets are not what they are assumed to be.
            actorTrace("STACK_GUARD abandon rsp=%p used=%lld of %lld suspendId=%d rbp=%p",
                       (void*)rsp,
                       (long long)(reinterpret_cast<uintptr_t>(state->stackTop) - rsp),
                       (long long)(reinterpret_cast<uintptr_t>(state->stackTop) - base),
                       state->currentSuspendId, state->frameRbp);
            traceFrameWindow("STACK_GUARD", state->frameRbp);
            state->exitReason = ExitReason::StackOverflow;
            state->completed = true;
            if (state->runtimeActor) {
                state->runtimeActor->status.store(ActorStatus::Dead);
            }
            // Dying fiber — oneway; worker finishes ASan with nullptr.
            actorSwitchOutCheck(state, "death by stack overflow");
            phorm_context_switch_oneway(&state->actorCtx, &state->workerCtx,
                                         PHORM_PEER_BOTTOM(state->workerPeer),
                                         PHORM_PEER_SIZE(state->workerPeer));
            // Should never return — actor is dead.
            return;
        }
    }

    // The charge is the caller's: it varies per loop. The interpreter's own intercept
    // (interpreter_actors.cpp) charges the SAME slot by the same rule -- the two accounting
    // paths must stay in step or the engines diverge silently.
    const int64_t left = phorm_preempt_slot_read(PHORM_PREEMPT_BUDGET) - cost;
    phorm_preempt_slot_write(PHORM_PREEMPT_BUDGET, left);
    // Killed while it ran (actor-kill-unwind): no switch -- the check's unwind edge, on its
    // cold path, reads the frame slot set here and the actor returns through its drops.
    if (actorKilledNow(state)) {
        if (left <= 0) phorm_preempt_slot_write(PHORM_PREEMPT_BUDGET, actorReductionBudget());
        return;
    }
    if (left <= 0) {
        state->preemptionCount++;
        phorm_preempt_slot_write(PHORM_PREEMPT_BUDGET, actorReductionBudget());
        static const bool stats = kActorPreemptStats.asBool();
        // Nothing else to run: a fresh budget and on, no switch. Switching anyway cost a fiber
        // round trip and a scheduler pass per budget (0.3-0.4 us; 8-10% of an undersubscribed
        // training at 35000, measured with actor-preempt-stats). A push after this point waits
        // at most one more budget.
        if (s_runtime && s_runtime->keepsWorkerAfterSpentBudget(state->runtimeActor)) return;
        state->needsReschedule = true;

        const int waiting = (stats && s_runtime && s_runtime->runnableApprox() > 0) ? 1 : 0;
        const auto t0 = stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // Paired: actor will resume next time the worker schedules it.
        actorSwitchOutCheck(state, "preemption");
        PHORM_PAIRED_TO_PEER(&state->actorCtx, &state->workerCtx,
                              state->workerPeer);
        if (stats) {
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count();
            g_preemptExpiryStats.count[waiting].fetch_add(1, std::memory_order_relaxed);
            g_preemptExpiryStats.ns[waiting].fetch_add(ns, std::memory_order_relaxed);
        }
    }
}

// ============================================================================
// Dispatch Table
// ============================================================================

extern "C" int phorm_actor_shutdown(bool fatal, int budgetMs) {
    actorTrace("SHUTDOWN_ENTER s_runtime=%p fatal=%d", (void*)s_runtime, (int)fatal);
    if (s_runtime) {
        if (fatal) {
            int stillBusy = 0;
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::milliseconds(budgetMs);
            if (!s_runtime->stopWithin(deadline, stillBusy)) {
                // Left running: deleting it would free what its busy workers are using.
                actorTrace("SHUTDOWN_FATAL %d worker(s) still busy; runtime kept", stillBusy);
                return stillBusy;
            }
        } else {
            actorTrace("SHUTDOWN_WAIT");
            s_runtime->waitForCompletion();
            actorTrace("SHUTDOWN_STOP");
            s_runtime->stop();
        }
        actorTrace("SHUTDOWN_DELETE");
        delete s_runtime;
        s_runtime = nullptr;
        s_runtimeStarted = false;
    }
    actorTrace("SHUTDOWN_DONE");
#ifdef PHORM_SPAWN_TIMING
    phorm_spawn_timing_dump();
    phorm_schedule_timing_dump();
#endif
    return 0;
}

extern "C" int phorm_actor_preemption_count(int64_t actorId) {
    if (!s_runtime || actorId == 0) return -1;
    int count = -1;
    s_runtime->actors_.visit(actorId, [&](std::unique_ptr<RuntimeActor>& slot) {
        auto* state = static_cast<ActorState*>(slot->userData);
        if (state && state->canary == ActorState::CANARY) { count = state->preemptionCount; }
    });
    return count;
}

extern "C" void* phorm_actor_runtime() {
    return s_runtime;
}

extern "C" int phorm_actor_started_worker_count() {
    return s_startedWorkerCount;
}

#ifdef _MSC_VER
#pragma warning (default: 4101)
#endif

// This file's helpers, named for leak-report call sites (runtime_helpers.h).
static const RuntimeSymbol kActorRuntimeSymbols[] = {
    PHORM_RUNTIME_SYMBOL(phorm_actor_kill),
    PHORM_RUNTIME_SYMBOL(phorm_actor_spawn),
    PHORM_RUNTIME_SYMBOL(phorm_actor_send),
    PHORM_RUNTIME_SYMBOL(phorm_actor_self),
    PHORM_RUNTIME_SYMBOL(phorm_actor_alive),
    PHORM_RUNTIME_SYMBOL(phorm_actor_wait),
    PHORM_RUNTIME_SYMBOL(phorm_actor_exit_reason),
    PHORM_RUNTIME_SYMBOL(phorm_actor_monitor_install),
    PHORM_RUNTIME_SYMBOL(phorm_actor_demonitor),
    PHORM_RUNTIME_SYMBOL(phorm_actor_entry),
    PHORM_RUNTIME_SYMBOL(phorm_actor_receive),
    PHORM_RUNTIME_SYMBOL(phorm_actor_receive_tmo),
    PHORM_RUNTIME_SYMBOL(phorm_actor_sleep_ms),
    PHORM_RUNTIME_SYMBOL(phorm_actor_check_preempt),
    PHORM_RUNTIME_SYMBOL(phorm_actor_set_suspend),
    PHORM_RUNTIME_SYMBOL(phorm_actor_shutdown),
    PHORM_RUNTIME_SYMBOL(phorm_actor_preemption_count),
    PHORM_RUNTIME_SYMBOL(phorm_actor_runtime),
};
static RuntimeSymbolList s_actorRuntimeSymbols(kActorRuntimeSymbols, std::size(kActorRuntimeSymbols));
