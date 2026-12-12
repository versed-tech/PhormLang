#include <platphorm/actor_io_stats.h>

#include <platphorm/flag_registry.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>    // malloc: a thread's counters (see threadStats)
#include <cstring>    // strstr
#include <iterator>   // std::size
#include <new>        // placement new, bad_alloc
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>   // __rdtsc
#else
#include <x86intrin.h>   // __rdtsc
#endif

Flag kActorIoStats{"actor-io-stats", FlagTier::Debug, CacheImpact::RuntimeOnly, 0,
    "count and time the actor runtime's I/O path per op and per request, printed as [actor-io-stats] at shutdown (2: also probe each submit's readiness)"};

std::atomic<int> g_ioStatsLevel{-1};

static constexpr size_t kStatCount = static_cast<size_t>(IoStat::Count);

static const char* const kIoStatNames[] = {
    "actor_read", "actor_write", "actor_accept", "read_inline", "write_inline", "try_would_block", "try_skipped",
    "probe_read_ready", "probe_read_empty", "probe_write_ready", "probe_write_full",
    "epoll_ctl", "epoll_ctl_add", "poll_calls", "poll_events", "poll_empty", "poll_cycles",
    "submit_syscalls", "submit_syscall_cycles", "op_syscalls", "op_eagain_requeue",
    "wakeup_posts",
    "wake_by_push", "wake_for_queued", "wake_by_timer", "wake_passed_on", "wake_at_stop",
    "io_mutex_acq", "io_mutex_contended", "io_mutex_wait_cycles", "io_mutex_hold_cycles",
    "timer_mutex_acq", "timer_mutex_contended", "timer_mutex_wait_cycles",
    "shard_mutex_acq", "shard_mutex_contended", "shard_mutex_wait_cycles",
    "io_parks", "spin_calls", "spin_found_work", "spin_cycles",
    "park_poll_calls", "park_rescans", "park_found_work",
    "poller_slot_misses", "idle_sem_posts", "idle_sem_timeouts", "idle_woken_found_nothing",
    "heap_new", "heap_delete",
    "read_done", "read_polled_elsewhere", "read_resumed_elsewhere", "read_resumed_on_poller",
    "read_submit_cycles", "read_wait_cycles", "read_syscall_cycles", "read_wake_cycles",
    "write_done", "write_polled_elsewhere", "write_resumed_elsewhere", "write_resumed_on_poller",
    "write_submit_cycles", "write_wait_cycles", "write_syscall_cycles", "write_wake_cycles",
};
static_assert(std::size(kIoStatNames) == kStatCount, "kIoStatNames names every IoStat, in order");

// A thread's counters. Each thread writes only its own; the dump reads them all after the workers
// have stopped. Never freed: a thread's counts outlive it until the dump.
struct ThreadStats {
    uint64_t v[kStatCount] = {};
};

static std::mutex g_threadsMutex;
static std::vector<ThreadStats*> g_threads;
static std::atomic<int> g_nextThread{0};
static thread_local ThreadStats* t_stats = nullptr;
static thread_local int t_thread = -1;
static thread_local bool t_worker = false;

// The TSC and the wall clock when the first counter was touched, for the TSC rate at the dump.
static std::atomic<uint64_t> g_tsc0{0};
static std::chrono::steady_clock::time_point g_wall0;

int ioStatsLevelSlow() {
    int v = static_cast<int>(kActorIoStats.asInt());
    if (v < 0) v = 0;
    if (v > 0) {
        uint64_t expected = 0;
        const uint64_t now = __rdtsc();
        if (g_tsc0.compare_exchange_strong(expected, now)) g_wall0 = std::chrono::steady_clock::now();
    }
    g_ioStatsLevel.store(v, std::memory_order_relaxed);
    return v;
}

uint64_t ioStatNow() { return __rdtsc(); }

int ioStatThread() {
    if (t_thread < 0) t_thread = g_nextThread.fetch_add(1, std::memory_order_relaxed);
    return t_thread;
}

static ThreadStats& threadStats() {
    if (!t_stats) {
        // malloc, not new: operator new counts a worker's heap calls through here, so new would
        // recurse into a thread's first count.
        void* mem = std::malloc(sizeof(ThreadStats));
        if (!mem) throw std::bad_alloc();
        t_stats = ::new (mem) ThreadStats();
        std::lock_guard<std::mutex> lock(g_threadsMutex);
        g_threads.push_back(t_stats);
    }
    return *t_stats;
}

void ioStatAdd(IoStat s, uint64_t n) { threadStats().v[static_cast<size_t>(s)] += n; }

void ioStatOpResumed(IoOpStamp& st) {
    if (!ioStatsOn() || st.tSubmitted == 0) { st = IoOpStamp{}; return; }
    const uint64_t now = ioStatNow();
    const int here = ioStatThread();
    const bool w = st.write;
    ioStatAdd(w ? IoStat::WriteDone : IoStat::ReadDone, 1);
    ioStatAdd(w ? IoStat::WriteSubmitCycles : IoStat::ReadSubmitCycles, st.tSubmitted - st.tArm);
    if (st.tReady != 0 && st.tDone != 0) {
        ioStatAdd(w ? IoStat::WriteWaitCycles : IoStat::ReadWaitCycles, st.tReady - st.tSubmitted);
        ioStatAdd(w ? IoStat::WriteSyscallCycles : IoStat::ReadSyscallCycles, st.tDone - st.tReady);
        ioStatAdd(w ? IoStat::WriteWakeCycles : IoStat::ReadWakeCycles, now - st.tDone);
    }
    if (st.pollThread >= 0 && st.pollThread != st.submitThread)
        ioStatAdd(w ? IoStat::WritePolledElsewhere : IoStat::ReadPolledElsewhere, 1);
    if (here != st.submitThread) ioStatAdd(w ? IoStat::WriteResumedElsewhere : IoStat::ReadResumedElsewhere, 1);
    if (here == st.pollThread) ioStatAdd(w ? IoStat::WriteResumedOnPoller : IoStat::ReadResumedOnPoller, 1);
    st = IoOpStamp{};
}

void ioStatMarkWorkerThread() { t_worker = true; }

IoCompletionStamp& ioStatCurrentCompletion() {
    static thread_local IoCompletionStamp current;
    return current;
}

extern "C" void phorm_io_stats_note_heap(bool alloc) {
    if (!t_worker || !ioStatsKnownOn()) return;
    ioStatAdd(alloc ? IoStat::HeapNew : IoStat::HeapDelete, 1);
}

void ioStatsDump() {
    if (!ioStatsOn()) return;
    uint64_t total[kStatCount] = {};
    size_t threads = 0;
    {
        std::lock_guard<std::mutex> lock(g_threadsMutex);
        threads = g_threads.size();
        for (const ThreadStats* t : g_threads)
            for (size_t i = 0; i < kStatCount; ++i) total[i] += t->v[i];
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_wall0).count();
    const double tscPerNs = secs > 0 ? double(__rdtsc() - g_tsc0.load()) / (secs * 1e9) : 0;
    auto at = [&](IoStat s) { return total[static_cast<size_t>(s)]; };
    // Per op: per actor read + write + accept, parked or inline. Per request: per actor write
    // (one per request in the HTTP servers), parked or inline; 0 when the run wrote nothing.
    const uint64_t ops = at(IoStat::ActorRead) + at(IoStat::ActorWrite) + at(IoStat::ActorAccept) +
                         at(IoStat::ReadInline) + at(IoStat::WriteInline);
    const uint64_t reqs = at(IoStat::ActorWrite) + at(IoStat::WriteInline);
    std::fprintf(stderr, "[actor-io-stats] threads=%zu ops=%llu requests(writes)=%llu tsc=%.3f/ns wall=%.2fs\n",
                 threads, (unsigned long long)ops, (unsigned long long)reqs, tscPerNs, secs);
    std::fprintf(stderr, "[actor-io-stats] %-26s %14s %12s %12s\n", "counter", "total", "per op", "per request");
    for (size_t i = 0; i < kStatCount; ++i) {
        const bool cycles = std::strstr(kIoStatNames[i], "_cycles") != nullptr;
        // Cycles print as nanoseconds, the rest as counts.
        const double scale = cycles && tscPerNs > 0 ? 1.0 / tscPerNs : 1.0;
        const double v = double(total[i]) * scale;
        std::fprintf(stderr, "[actor-io-stats] %-26s %14.0f %12.3f %12.3f%s\n",
                     kIoStatNames[i], v, ops ? v / double(ops) : 0.0, reqs ? v / double(reqs) : 0.0,
                     cycles ? "  (ns)" : "");
    }
    // The per-op timings as means per completed read / write.
    auto mean = [&](IoStat sum, IoStat n) {
        return at(n) && tscPerNs > 0 ? double(at(sum)) / tscPerNs / double(at(n)) : 0.0;
    };
    std::fprintf(stderr, "[actor-io-stats] read  mean ns: submit %.0f  wait %.0f  syscall %.0f  wake %.0f\n",
                 mean(IoStat::ReadSubmitCycles, IoStat::ReadDone), mean(IoStat::ReadWaitCycles, IoStat::ReadDone),
                 mean(IoStat::ReadSyscallCycles, IoStat::ReadDone), mean(IoStat::ReadWakeCycles, IoStat::ReadDone));
    std::fprintf(stderr, "[actor-io-stats] write mean ns: submit %.0f  wait %.0f  syscall %.0f  wake %.0f\n",
                 mean(IoStat::WriteSubmitCycles, IoStat::WriteDone), mean(IoStat::WriteWaitCycles, IoStat::WriteDone),
                 mean(IoStat::WriteSyscallCycles, IoStat::WriteDone), mean(IoStat::WriteWakeCycles, IoStat::WriteDone));
}
