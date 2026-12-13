#pragma once

// actor-io-stats: what the actor runtime's I/O path does per operation and per request, counted
// and timed per thread and printed as [actor-io-stats] when the runtime shuts down. Built to check
// a code read of the Linux path (docs/plans/actor_io_linux.md) point by point. Off, each site is
// one relaxed load of a global. =1 counts and times; =2 also probes, at each submit, whether the
// operation would have completed without waiting -- a syscall each, so not in a timing run.

#include <atomic>
#include <cstdint>
#include <mutex>

// The counters: a closed set, named by kIoStatNames in the .cpp in this order.
enum class IoStat : int {
    // The actor-side operations (runtime_io.cpp), by kind: those parked, and the reads / writes
    // the Linux try completed without parking; a try that would have blocked, then parked; a try
    // skipped because a short transfer had drained the fd at the current edge.
    ActorRead, ActorWrite, ActorAccept, ReadInline, WriteInline, TryWouldBlock, TrySkipped,
    // =2: at a park, would a non-blocking read / write have completed?
    ProbeReadReady, ProbeReadEmpty, ProbeWriteReady, ProbeWriteFull,
    // The backend's syscalls. epoll_ctl is epoll's; a poll is epoll_wait or IOCP's
    // GetQueuedCompletionStatusEx; a submit syscall is IOCP's WSARecv / WSASend / AcceptEx /
    // ConnectEx for an actor; an op syscall is the syscall per completed op (epoll's read / write
    // for the io_*_async API, IOCP's WSAGetOverlappedResult); a wake post is the eventfd write or
    // PostQueuedCompletionStatus.
    EpollCtl, EpollCtlAdd, PollCalls, PollEvents, PollEmpty, PollCycles,
    SubmitSyscalls, SubmitSyscallCycles, OpSyscalls, OpEagainRequeue,
    WakeupPosts,
    // The scheduler's wake posts by reason: a push to a shard, work queued while workers sleep
    // (wakeForQueuedWork), an earlier timer deadline, a wake passed on by a tick, stop.
    WakeByPush, WakeForQueued, WakeByTimer, WakePassedOn, WakeAtStop,
    // Locks: acquisitions, the ones that found the lock held, cycles spent waiting for it. The
    // io mutex is the backend's lock for the io_*_async ops and EXTERNAL channels: epoll's
    // ioMutex_, IOCP's opMutex_ (an actor's op takes neither).
    IoMutexAcq, IoMutexContended, IoMutexWaitCycles, IoMutexHoldCycles,
    TimerMutexAcq, TimerMutexContended, TimerMutexWaitCycles,
    ShardMutexAcq, ShardMutexContended, ShardMutexWaitCycles,
    // The scheduler's per-park work.
    IoParks, SpinCalls, SpinFoundWork, SpinCycles,
    ParkPollCalls, ParkRescans, ParkFoundWork,
    // actor-pollers: parks that found every poller slot taken and slept on the idle semaphore,
    // its posts, its sleeps that timed out, and woken sleepers whose drain found nothing.
    PollerSlotMisses, IdleSemPosts, IdleSemTimeouts, IdleWokenFoundNothing,
    // C++ heap calls (operator new / delete) on worker threads.
    HeapNew, HeapDelete,
    // Per parked actor read / write: which threads it crossed, and where its time went: submit
    // (arm to submit end), wait (submit end to the poll returning it), syscall (the poll's own
    // work for it: IOCP's result fetch; epoll's edge count and wake), wake (to the actor running
    // again).
    ReadDone, ReadPolledElsewhere, ReadResumedElsewhere, ReadResumedOnPoller,
    ReadSubmitCycles, ReadWaitCycles, ReadSyscallCycles, ReadWakeCycles,
    WriteDone, WritePolledElsewhere, WriteResumedElsewhere, WriteResumedOnPoller,
    WriteSubmitCycles, WriteWaitCycles, WriteSyscallCycles, WriteWakeCycles,
    Count
};

// 0 off, 1 counts and timings, 2 with the readiness probes. Read once, lazily (a flag cannot be
// read at static-init time); a plain global rather than a function-local static, whose guard
// would be checked on every read.
extern std::atomic<int> g_ioStatsLevel;
int ioStatsLevelSlow();
inline int ioStatsLevel() {
    const int v = g_ioStatsLevel.load(std::memory_order_relaxed);
    return v >= 0 ? v : ioStatsLevelSlow();
}
inline bool ioStatsOn() { return ioStatsLevel() > 0; }

void ioStatAdd(IoStat s, uint64_t n);
inline void ioStatCount(IoStat s) { if (ioStatsOn()) ioStatAdd(s, 1); }
uint64_t ioStatNow();          // the TSC
int ioStatThread();            // this thread's small index, assigned on first use

// The poll that produced the completion being handled on this thread: set by the backend for the
// completion it hands out, read by the actor's completion callback. Zero when not known.
struct IoCompletionStamp {
    uint64_t tReady = 0;   // epoll_wait returned it
    uint64_t tDone = 0;    // its syscall finished
    int pollThread = -1;
};
// This thread's: set around a completion's callback (handleIoCompletion), read inside it.
IoCompletionStamp& ioStatCurrentCompletion();

// Whether the level is already known to be on, never resolving it: for operator new, which runs
// before main, when reading a flag throws.
inline bool ioStatsKnownOn() { return g_ioStatsLevel.load(std::memory_order_relaxed) > 0; }

// What an actor's in-flight operation carries from its submit to its resume.
struct IoOpStamp {
    uint64_t tArm = 0, tSubmitted = 0, tReady = 0, tDone = 0;
    int submitThread = -1, pollThread = -1;
    bool write = false;
};
// The actor resumed: account the op the stamp describes, then clear it.
void ioStatOpResumed(IoOpStamp& stamp);

// A lock guard that counts acquisitions, contention and the wait (and, with `holdStat`, the hold).
// Off, a plain lock.
template <typename Mutex>
class IoStatLock {
public:
    IoStatLock(Mutex& m, IoStat acq, IoStat contended, IoStat waitCycles, IoStat holdCycles)
        : m_(m), hold_(holdCycles) {
        if (!ioStatsOn()) { m_.lock(); return; }
        on_ = true;
        ioStatAdd(acq, 1);
        if (!m_.try_lock()) {
            const uint64_t t0 = ioStatNow();
            m_.lock();
            ioStatAdd(contended, 1);
            ioStatAdd(waitCycles, ioStatNow() - t0);
        }
        tHeld_ = ioStatNow();
    }
    ~IoStatLock() {
        if (!released_) unlock();
    }
    // Release before the end of the scope, as unique_lock::unlock (IOCP's doPoll drops the lock
    // once its op is its own).
    void unlock() {
        if (on_ && hold_ != IoStat::Count) ioStatAdd(hold_, ioStatNow() - tHeld_);
        m_.unlock();
        released_ = true;
    }
    IoStatLock(const IoStatLock&) = delete;
    IoStatLock& operator=(const IoStatLock&) = delete;
private:
    Mutex& m_;
    IoStat hold_;
    bool on_ = false;
    bool released_ = false;
    uint64_t tHeld_ = 0;
};

// The backend's one mutex, the timer mutex and a run-queue shard's, each with its counters.
inline IoStatLock<std::mutex> ioMutexLock(std::mutex& m) {
    return IoStatLock<std::mutex>(m, IoStat::IoMutexAcq, IoStat::IoMutexContended, IoStat::IoMutexWaitCycles,
                                  IoStat::IoMutexHoldCycles);
}
inline IoStatLock<std::mutex> timerMutexLock(std::mutex& m) {
    return IoStatLock<std::mutex>(m, IoStat::TimerMutexAcq, IoStat::TimerMutexContended,
                                  IoStat::TimerMutexWaitCycles, IoStat::Count);
}
inline IoStatLock<std::mutex> shardMutexLock(std::mutex& m) {
    return IoStatLock<std::mutex>(m, IoStat::ShardMutexAcq, IoStat::ShardMutexContended,
                                  IoStat::ShardMutexWaitCycles, IoStat::Count);
}

// The calling thread is an actor worker: its C++ heap calls are counted (HeapNew / HeapDelete).
void ioStatMarkWorkerThread();
// From operator new / delete; counts only on a worker thread.
extern "C" void phorm_io_stats_note_heap(bool alloc);

// Print the totals ([actor-io-stats]); the runtime calls it at shutdown.
void ioStatsDump();
