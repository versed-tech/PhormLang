#pragma once

#include <platphorm/actor_io_stats.h>   // IoOpStamp: RuntimeActor::ioStamp
#include <platphorm/context_switch.h>
#include <platphorm/executable_status.h>
#include <platphorm/idle_semaphore.h>
#include <platphorm/io_backend.h>
#include <platphorm/noinline.h>
#include <platphorm/phorm_asan.h>   // PHORM_ASAN_BUILD: the worker's peer stack
#include <platphorm/phorm_trace.h>  // TraceCategory: actorTrace's gate, inline
#include <platphorm/sharded_map.h>

#include <vector>
#include <deque>
#include <set>
#include <utility>   // std::pair: a timer entry's key
#include <unordered_map>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>

// No interpreter forward declarations — runtime is interpreter-independent

/**
 * Message — a value in an actor's mailbox.
 *
 * The int64 payload: for message types of size <= 8 the value inline,
 * for larger types the heap cell the sender moved it into. The receiver
 * knows the type from its own `receives M`, so a delivered message needs
 * nothing else. One nobody receives (sent to an ended actor, or left in
 * the mailbox of one that ends) is the mailbox's to drop, and only the
 * SENDER is sure of its type -- the receiver may be reclaimed before the
 * send runs -- so the sender supplies its drop function (0 for nothing to
 * drop) and whether `value` is a heap cell (freed after), as a coroutine's
 * send does (phorm_drop_unreceived_message).
 */
struct Message {
    int64_t value;
    int64_t dropFn;
    bool boxed;

    Message() : value(0), dropFn(0), boxed(false) {}
    Message(int64_t v, int64_t drop, bool cell) : value(v), dropFn(drop), boxed(cell) {}
};

// An actor's mailbox: a ring of messages under the actor's mailboxMutex, grown by doubling and
// never shrunk, so a send allocates only when the ring grows. A std::deque allocated a block per
// push on MSVC (its blocks hold 16 bytes, a Message is 24) and one more at construction.
class MessageRing {
public:
    bool empty() const { return count_ == 0; }
    size_t size() const { return count_; }
    const Message& front() const { return buf_[head_]; }
    void push_back(const Message& m) {
        if (count_ == buf_.size()) grow();
        buf_[(head_ + count_) & (buf_.size() - 1)] = m;
        ++count_;
    }
    void pop_front() {
        head_ = (head_ + 1) & (buf_.size() - 1);
        --count_;
    }
    // Every message, oldest first, appended to `out`; the ring left empty.
    void drainInto(std::vector<Message>& out) {
        for (; count_ > 0; --count_) {
            out.push_back(buf_[head_]);
            head_ = (head_ + 1) & (buf_.size() - 1);
        }
        head_ = 0;
    }

private:
    void grow();   // actor_runtime.cpp
    std::vector<Message> buf_;   // a power of two long (0 before the first send)
    size_t head_ = 0;
    size_t count_ = 0;
};

// Forward decl — defined later in this header.
struct RuntimeActor;
struct CoroutineContext;   // coroutine_runtime.h

/**
 * MonitorEntry — one watcher waiting on this actor's death.
 *
 * Created by `phorm_actor_monitor_install`. The IRGen-synthesised thunk identified by `thunkFuncId`
 * knows how to invoke the watcher's closure with the right ABI,
 * pack the result `M`, route it to `watcher` via
 * `phorm_actor_send`, and drop the closure afterwards.
 *
 * Storing the thunk as a funcId rather than a native pointer keeps
 * one MonitorEntry shape across JIT and interpreter modes. The
 * `dispatchMonitorThunk` helper resolves the funcId through
 * `phorm_get_jit_dispatch_table` (JIT path: direct
 * reinterpret_cast call) or the `RuntimeCallbacks::
 * monitorThunkInvoke` callback (interpreter fallback). Mirrors the
 * `closureEnvDrop` / `closureEnvCopy` pattern in `thread_runtime`.
 */
struct MonitorEntry {
    int64_t       watcherId     = 0;  // the watcher's handle (RuntimeActor::id), never its address
    int64_t       monitorRef    = 0;
    int64_t       thunkFuncId   = 0;  // resolves via dispatch table or RuntimeCallbacks
    int64_t       closureValue  = 0;  // 64-bit closure handle (opaque)
};

// Resolve a MonitorEntry's thunkFuncId to native code (JIT) or invoke
// it through the interpreter callback (otherwise) and run it with the
// canonical 5-arg signature. Defined in actor_runtime.cpp.
// The message crosses as a POINTER AND A LENGTH, not as a Phorm `string`:
// the compiler does not know what a string is, so the thunk hands the
// closure the raw bytes and Phorm code wraps them however it wants.
void dispatchMonitorThunk(int64_t thunkFuncId,
                          int64_t closureValue,
                          int64_t monitorRef,
                          int     exitReason,
                          const char* exitMessage,
                          size_t  exitMessageLen,
                          int64_t watcherId);

// Forward declarations
// Actor scheduling state machine. Transitions are guarded by CAS to prevent
// two workers from running the same actor simultaneously.
//
// State transitions:
//   Created   → Runnable  (spawn enqueues)
//   Runnable  → Running   (worker CAS on pickup)
//   Running   → Suspended (actor yields for receive / I/O — see WaitSet; made by the
//                          worker after the switch back, never on the fiber)
//   Running   → Runnable  (preempted; also by the worker after the switch back)
//   Running   → Dead      (actor returns)
//   Suspended → Runnable  (any wake source via notifyActor: send, IO completion, timer)
//
// Every parked actor (regardless of what it's waiting on) is Suspended,
// with the wait condition encoded in WaitSet::enabledMask.
enum class ActorStatus : uint8_t {
    Created    = 0,
    Runnable   = 1,  // In run queue, safe for any worker to pick up
    Running    = 2,  // Executing on a worker — no other worker may touch it
    Suspended  = 3,  // Parked on a WaitSet (mailbox / IO / timer / any combination)
    Dead       = 4
};

inline const char* toString(ActorStatus s) {
    switch (s) {
        case ActorStatus::Created:   return "Created";
        case ActorStatus::Runnable:  return "Runnable";
        case ActorStatus::Running:   return "Running";
        case ActorStatus::Suspended: return "Suspended";
        case ActorStatus::Dead:      return "Dead";
        default:                     return "Unknown";
    }
}

// Why an actor reached the Dead state.
//
// Erlang-style: every actor that transitions to Dead carries a reason
// the runtime can hand back to anyone watching. `Normal` covers the
// natural completion path (the actor function returned, ctx.pc became
// nullptr after the sentinel-return-point pop). `Killed` covers
// explicit kill(). The two abnormal cases are `Exception` for caught
// std::exception (with the message captured into ActorState) and
// `StackOverflow` for fiber-stack-overflow signals.
//
// `Unknown` is the conservative default for any path that doesn't
// explicitly stamp a reason — surviving instances of this in the wild
// would mean we missed a death-causing site, so it's an actionable
// signal in its own right.
enum class ExitReason : uint8_t {
    Unknown       = 0,   // Death path didn't set a reason — bug
    Normal        = 1,   // Actor function returned, ctx.pc became null
    Killed        = 2,   // Explicit kill(actor) from another actor
    Exception     = 3,   // std::exception caught in worker / interpreter
    StackOverflow = 4,   // Best-effort: SEH stack-overflow handler fired
};

inline const char* toString(ExitReason r) {
    switch (r) {
        case ExitReason::Unknown:       return "Unknown";
        case ExitReason::Normal:        return "Normal";
        case ExitReason::Killed:        return "Killed";
        case ExitReason::Exception:     return "Exception";
        case ExitReason::StackOverflow: return "StackOverflow";
        default:                         return "?";
    }
}

// File-based trace for concurrent debugging (writes to trace/actor_trace.log)
extern TraceCategory g_actorTraceCategory;
// Whether actorTrace writes anything: gate work done only to build its arguments.
inline bool actorTraceEnabled() { return g_actorTraceCategory.enabled(); }
// Formats and writes one event; call actorTrace, which checks the gate first.
void actorTraceWrite(const char* fmt, ...);
// The gate is checked at the call site, so a disabled trace on the request path costs a
// load and a branch rather than a varargs call.
template <typename... Args>
inline void actorTrace(const char* fmt, Args... args) {
    if (actorTraceEnabled()) actorTraceWrite(fmt, args...);
}

class ActorRuntime;

// Reduction budget: the work an actor may do before the scheduler preempts it.
// The unit is real -- roughly "instructions of work" -- so this is a latency
// knob rather than a magic number: a bigger budget means longer quanta and
// fewer context switches.
//
// One definition, three consumers that must agree: the initial value below, the
// re-arm in phorm_actor_check_preempt (JIT), and the re-arm in the interpreter's
// intercept.
//
// Calibration: BEAM's CONTEXT_REDS is 4000 against a timeslice of roughly ONE
// MILLISECOND. The principled way to pick a value is to choose a target quantum
// in wall time and derive the budget from it.
//
// The flag `actor-reduction-budget` (runtime_flags.cpp has its default and why), read once.
int actorReductionBudget();
// The charge for an I/O op that finished without waiting, in one bump: a hundredth of a budget,
// plus `bytes` at the copy rate (phorm_actor_bump_bytes's). `state` is the actor charged, the one
// running: its run's budget slot needs no thread_local read.
struct ActorState;
void actorChargeIoNow(ActorState* state, size_t bytes);
// The running actor `state` was killed to unwind (actor-kill-unwind): its frame slot set, so the
// compiled unwind edges fire, and true -- a park site then returns at once rather than park. A
// plain read: a flag the fiber misses here, settleAfterRun's park re-reads.
bool actorKilledNow(ActorState* state);
// The kill unwinds the actor (actor-kill-unwind) rather than discarding its frames.
bool actorKillUnwinds();
// wait_for_actor in an actor parks it on its target's end and its deadline (steady ms, 0 none):
// the JIT's loop and the interpreter's intercept, run again at each resume, both. Begin registers
// the waiter (false: the target has already ended); each step arms the wait (`first`: with its
// deadline's timer) and says whether it is over -- a kill ends it as a timeout -- or the actor
// parks; end withdraws it.
enum class DeathWaitStep { Ended, TimedOut, Park };
bool actorDeathWaitBegin(ActorState* state, int64_t target);
DeathWaitStep actorDeathWaitStep(ActorState* state, int64_t target, int64_t deadline, bool first);
void actorDeathWaitEnd(ActorState* state, int64_t target);

/**
 * ActorState - Per-actor interpreter execution state
 *
 * Stored in RuntimeActor::userData. Each actor has its own execution context
 * to allow concurrent execution on worker threads.
 */
struct ActorState {
    static constexpr uint64_t CANARY = 0xACDCACDC12345678ULL;
    uint64_t canary = CANARY;     // Cleared on delete, checked on access
    struct RuntimeActor* runtimeActor = nullptr;  // Direct pointer (no map lookup)
    void* function;               // Actor function (Function* for interpreter, native code/funcId for JIT)
    // The actor's arguments: the environment its spawn built (null for none), the body's one
    // argument. The ENV owns the arguments (the body binds them borrowed): at the actor's death,
    // however it dies, releaseActorState runs envDropFn on it (0 = none), then frees it.
    int64_t environmentPtr = 0;
    int64_t envDropFn = 0;

    // Context switch state (both JIT and interpreter modes)
    SwitchContext workerCtx;          // Saved worker thread state
    SwitchContext actorCtx;           // Saved actor state
    uint8_t* stackBase = nullptr;    // Stack allocation base (JIT: VirtualAlloc)
    uint8_t* stackTop = nullptr;     // Stack top
    size_t stackSize = 0;            // Stack size (for freeJitStack)

#ifdef PHORM_ASAN_BUILD
    // Worker thread's stack range, captured at first entry into the actor
    // fiber via __sanitizer_finish_switch_fiber's bottom_old/size_old
    // outputs. Passed back as the destination range on every actor→worker
    // switch so ASan's per-thread stack tracking restores the worker's
    // real stack instead of being clobbered to NULL/0.
    PeerStack workerPeer = { nullptr, 0 };
#endif

    // Interpreter-mode state (opaque to runtime, managed by interpreter_runtime.cpp).
    // Null in JIT mode. Contains interpreter handle, CallStack, saved pc/instrIndex, etc.
    void* interpState = nullptr;

    // Scheduling
    int reductionsLeft = actorReductionBudget();
    // The stack-limit slot's value when the actor last switched out, reloaded at switch-in, as
    // reductionsLeft is for the budget: a coroutine's own limit while the actor runs inside one
    // (phorm_coro_resume), else the actor's. 0 until the first switch-out.
    int64_t stackLimitNow = 0;
    // The budget slot of the worker running it, for the length of one run: set at switch-in
    // (PreemptSlotScope), null after switch-out. Every charge between the two runs on that worker's
    // thread, so the charge writes through it instead of looking the thread's slot up each time.
    int64_t* runBudget = nullptr;
    // The coroutine the actor's fiber is inside when it switched out (g_currentCoro), reloaded at
    // switch-in for the same reason: g_currentCoro is per thread, and an actor that yields inside a
    // coroutine can resume on another worker, whose g_currentCoro is not its.
    CoroutineContext* currentCoro = nullptr;
    // Killed, to unwind (actor-kill-unwind): set by killActor, then a Kill wake. Read at
    // switch-in (the frame slot the compiled unwind edges test) and by every park site, which
    // returns at once instead of parking (actorKilledNow).
    std::atomic<bool> killRequested{false};
    int preemptionCount = 0;

    // Execution flags
    bool firstRun = true;
    bool completed = false;

    // Index of the suspend point the body is currently parked at (-1 if
    // never suspended). Written by the body's IR via `__set_suspend(N)`
    // immediately before every CORO_YIELD / __actor_receive(_tmo) /
    // __check_preempt / I/O suspend. Read by the kill / death-cleanup
    // paths so the body's per-suspend frame destructor knows which
    // slots are alive on `frameRbp` and need their destructors run.
    int32_t currentSuspendId = -1;

    // The body's RBP at the moment of its most recent suspend-id
    // write — captured by phorm_actor_set_suspend via
    // _AddressOfReturnAddress so it equals the body's frame regardless
    // of how deep the suspend goes. Direct suspends (receive,
    // check_preempt) park actorCtx.rbp at the body's frame too, so
    // they'd work either way; indirect suspends (e.g. body calls
    // net.io_read which calls _io_read which yields) park actorCtx.rbp
    // deep in the runtime helper chain — frameRbp is the only correct
    // base for the frame destructor in that case.
    void* frameRbp = nullptr;

    // Why the actor reached Dead. Stamped by each death-causing path:
    //   - completed via natural return -> Normal (set on the
    //     ctx.pc==nullptr branch in interpreter_actors.cpp /
    //     actor_runtime.cpp's actorRuntimeCallback returns)
    //   - kill() -> Killed (set by phorm_actor_kill before status
    //     transitions to Dead)
    //   - std::exception -> Exception, with exitMessage = e.what()
    //     (set by worker loop's catch in actor_runtime.cpp:719 and
    //     interpreter's catch in interpreter_actors.cpp:322)
    //   - SEH stack overflow -> StackOverflow (best-effort; the
    //     vectored handler in actor_runtime.cpp:182 doesn't always
    //     fire for fiber-stack overflow)
    //
    // Read via `actor_exit_info(handle)` once the actor is Dead. While
    // the actor is alive these fields are meaningless and shouldn't be
    // observed.
    ExitReason exitReason = ExitReason::Unknown;
    std::string exitMessage;  // empty unless reason == Exception

    // The actor's source name, from the spawn site (rodata, outlives the actor), and the
    // raw hardware fault a fiber fault died of. The fault handler runs on the faulting
    // fiber's stack and may not format, so it stores these and reportAbnormalDeath
    // renders them on the worker's.
    const char* name = nullptr;
    uint32_t faultCode = 0;   // Windows exception code / POSIX signal; 0 = not a fault
    void* faultRip = nullptr;
    // A C++ exception's what(), copied by the Windows fault handler when the throw leaves
    // JIT frames it cannot unwind (exitMessage is a std::string the handler may not build).
    char thrownWhat[192] = {};
    bool deathReported = false;

    // True when the actor needs rescheduling after its run (actorRuntimeCallback) returns.
    // Set by actorRuntimeCallback for preemption/receive, consumed by worker loop.
    bool needsReschedule = false;

    // Per-actor scratch slot for the user-side profile module
    // (scripts/modules/profile.phorm). The runtime stores the pointer
    // and swaps it implicitly via g_currentActorState on context
    // switch; the profile module owns the pointee (typically a
    // Phorm-side ProfileProducer struct allocated on first
    // ProfileZone in this actor's context). Read/written from
    // Phorm via the phorm_actor_profile_{get,set} extern "C"
    // intrinsics; the runtime never dereferences it. See
    // scripts/modules/profile.phorm for the consumer.
    void* profileProducer = nullptr;
};

// The suspend record's trace (actor-trace), out of line: the id and frame window being recorded.
void actorTraceSuspendRecord(const ActorState* s, int32_t suspendId, void* rbp);
// Record that `s`'s body is at suspend point `suspendId` with frame base `rbp` (the frame destructor
// drops that point's live set). Inline: a resume in a generator loop records twice an iteration.
inline void actorRecordSuspend(ActorState* s, int32_t suspendId, void* rbp) {
    if (actorTraceEnabled()) actorTraceSuspendRecord(s, suspendId, rbp);
    s->currentSuspendId = suspendId;
    if (suspendId >= 0) s->frameRbp = rbp;
}

/**
 * Actor - A lightweight concurrent execution unit
 *
 * Actors communicate via message passing and can perform async I/O.
 * They are scheduled cooperatively on worker threads.
 */
// ---------------------------------------------------------------------------
// WaitSet — unified parking model for actors waiting on any combination of
// {mailbox message, async I/O completion, deadline timer}. A single
// Suspended state covers every wait shape, including select_read_msg.
//
// Usage protocol:
//   1. Park: actor sets `enabledMask` to the bits it's waiting on, sets
//      any per-condition payload (timerDeadline, pendingIoOp, ioResult slot),
//      and switches back to its worker; the WORKER then CAS's the status
//      Running→Suspended and re-probes readyMask (settleAfterRun). Never on
//      the fiber: Suspended lets a wake schedule the actor, and a second
//      worker would resume a context the switch has not saved yet.
//   2. Wake: any source (IO completion / send / timer expiry) calls
//      ActorRuntime::notifyActor(actor, bit), which OR's the bit into
//      readyMask, and if (a) we transitioned the bit 0→1 AND (b) the bit
//      is in enabledMask AND (c) we win the Suspended→Runnable CAS,
//      schedules the actor.
//   3. Resume: actor reads readyMask, picks the highest-priority fired
//      bit (Message > IoComplete > Timer — Erlang-style selective receive
//      intuition), consumes the corresponding payload, clears
//      enabledMask + readyMask before the next park.
// ---------------------------------------------------------------------------
struct WaitSet {
    enum Bits : uint32_t {
        None       = 0,
        Message    = 1u << 0,   // mailbox push observed
        IoComplete = 1u << 1,   // pending I/O op completed (or errored)
        Timer      = 1u << 2,   // deadline expired
        Death      = 1u << 3,   // an actor this one waits for (wait_for_actor) ended
        Kill       = 1u << 4,   // the actor was killed: it resumes and unwinds (actor-kill-unwind)
    };

    std::atomic<uint32_t> readyMask{0};   // OR'd by event sources, drained on resume
    uint32_t              enabledMask = 0; // what we're parked on; written before park, read on wake
    RuntimeActor*         owner = nullptr; // the actor this is the wait of: reset() drops its timer

    // Per-condition payloads; only valid when the corresponding bit is in enabledMask.
    int64_t  timerDeadline = 0;    // steady_clock ms; 0 = no timer
    // The I/O wait's deadline registration (registerReadDeadline), 0 for none: a timer entry
    // fires only for the registration it was made for. A per-actor count, never reused while the
    // actor lives (a timer entry never outlives its actor), so a leftover entry from an earlier
    // wait with the same deadline value is told apart exactly.
    uint64_t deadlineSeq   = 0;
    int64_t  ioResult      = 0;    // bytes/return value, written by the op's completion

    // Nothing waited on and nothing ready: the state a wait primitive leaves once it has
    // consumed its outcome, so the next one starts from a known state. Every payload goes
    // with it -- a field one site forgot would read as a stale result to the next primitive.
    // Inline (below RuntimeActor, whose timer key it reads): a resumed read arms and resets on
    // every request.
    inline void reset();
    // Park on `enabled` (with a timer deadline, 0 = none): the same clean slate, then the
    // conditions. Must be visible before the worker's CAS to Suspended. Every park ends on a kill
    // too (Kill); a cleared wait (enabled 0: reset) stays 0, which settleAfterRun reads as not
    // parked.
    void arm(uint32_t enabled, int64_t deadline) {
        enabledMask = enabled != 0 ? enabled | uint32_t(Kill) : 0;
        readyMask.store(0, std::memory_order_release);
        timerDeadline = deadline;
        deadlineSeq   = 0;
        ioResult      = 0;
    }

private:
    // reset's rare half: the owner still has a timer entry, dropped from the runtime's timers.
    void dropOwnerTimer();
};

struct RuntimeActor;

// A broken invariant of the actor framework (actor_runtime.cpp says how they report): `what`
// describes it and what x, y and z hold, `where` is a static name of the site or null.
void actorInvariant(RuntimeActor* a, const char* what, const char* where, uint64_t x, uint64_t y, uint64_t z);
// Prints the reports a fiber queued; workers call it on their own stack, the crash handler too.
void actorDrainInvariants();

// --flag actor-invariants, read lazily: -1 unread, else the flag (actor_runtime.cpp).
extern std::atomic<int> g_actorInvariantsState;
bool actorInvariantsResolve();
// Whether the invariant checks run: one relaxed load at each site, so a check that is off costs
// a branch rather than a call.
inline bool g_actorInvariants() {
    const int v = g_actorInvariantsState.load(std::memory_order_relaxed);
    return v >= 0 ? v != 0 : actorInvariantsResolve();
}

// The checks below, run when g_actorInvariants is on.
void actorSwitchOutCheckOn(const ActorState* s, const char* where);
void actorEntryCheckOn(const ActorState* s, const char* where);
void actorWaitOwnerCheckOn(const RuntimeActor* a, const char* where);
// Checked as an actor's fiber switches back to its worker: the thread, the current actor, the
// status. `where` names the switch.
inline void actorSwitchOutCheck(const ActorState* s, const char* where) {
    if (g_actorInvariants()) actorSwitchOutCheckOn(s, where);
}
// Checked at a runtime entry that takes the actor from g_currentActorState: it is switched in on
// this thread.
inline void actorEntryCheck(const ActorState* s, const char* where) {
    if (g_actorInvariants()) actorEntryCheckOn(s, where);
}
// Checked at every write to an actor's wait state: it comes from the thread the actor is on.
inline void actorWaitOwnerCheck(const RuntimeActor* a, const char* where) {
    if (g_actorInvariants()) actorWaitOwnerCheckOn(a, where);
}
// The fiber-stack registry: an actor's or a coroutine's stack, claimed at allocation by its
// owner and released at its free.
void claimFiberStack(const uint8_t* base, const void* owner);
void releaseFiberStack(const uint8_t* base, const void* owner);

// The actor I/O calls (one per Phorm intrinsic) and what one carries.
enum class ActorIoCall : uint8_t { Accept, Read, ReadTmo, Write, Connect, Select, Park };
struct ActorIoRequest {
    ActorIoCall call;
    ActorIoArgs args;     // Connect's socket is made by the first step; Park's sock is its token
    int64_t timeoutMs;    // ReadTmo, Select, Park: < 0 for none
};

// One step of an actor's I/O call, for BOTH engines (runtime_io.cpp): Done with the call's
// result in *out, or Park, after which the actor switches out and, once woken, calls it again
// with the same request (the JIT loops; the interpreter re-executes its CALL). The state between
// steps lives in the actor (RuntimeActor::io, ioPhase), so a step can be re-entered from either.
enum class ActorIoStepResult : uint8_t { Done, Park };
ActorIoStepResult actorIoStep(RuntimeActor* actor, const ActorIoRequest& req, int64_t* out);
// A call's request from its arguments, as each intrinsic takes them (unused ones zero / null /
// -1): `sock` the socket, or the token for Park; host / port for Connect. Inline: built once per
// read and write, and its constant call folds the switch away.
inline ActorIoRequest actorIoRequest(ActorIoCall call, int64_t sock, void* buf, size_t size, int64_t timeoutMs,
                                     const char* host, int port) {
    ActorIoRequest r{};
    r.call = call;
    switch (call) {
        case ActorIoCall::Accept: r.args.kind = ActorIoKind::Accept; break;
        case ActorIoCall::Read:
        case ActorIoCall::ReadTmo:
        case ActorIoCall::Select: r.args.kind = ActorIoKind::Read; break;
        case ActorIoCall::Write: r.args.kind = ActorIoKind::Write; break;
        case ActorIoCall::Connect: r.args.kind = ActorIoKind::Connect; break;
        case ActorIoCall::Park: r.args.kind = ActorIoKind::Ready; break;
    }
    r.args.sock = static_cast<SocketHandle>(sock);
    r.args.buf = buf;
    r.args.size = size;
    r.args.host = host;
    r.args.port = static_cast<uint16_t>(port);
    r.timeoutMs = timeoutMs;
    return r;
}

// What the actor-invariants checks keep per actor (actor_runtime.cpp's invariants section), in a
// RuntimeActor only when the flag is on (RuntimeActor::diag).
struct ActorDiag {
    // Detector for a fiber run by two workers at once: the thread whose worker is switched into
    // this actor (0 when none), and the last site to make it Runnable with the thread that did
    // (1 spawn, 2 the park probe, 3 a preemption reschedule, 4 a wake). A second entry while
    // onCpu is set is an [actor-invariant] report.
    std::atomic<unsigned long> onCpu{0};
    std::atomic<int> runnableSite{0};
    std::atomic<unsigned long> runnableTid{0};
    // The thread that popped it Runnable -> Running for its current run: the one that settles it.
    std::atomic<unsigned long> runTid{0};
    // The actor's last lifecycle events, for the reports: what, on which thread, when (TSC).
    // Written without a lock, so an entry being written as a report reads it can be torn; the
    // order of the rest is the order of `next`.
    struct LifeEvent {
        char what;            // R Runnable (site 1-4), X Running (pop), S Suspended (park),
        char site;            // E switched in, L switched out (site: the status, as ActorStatus)
        unsigned long tid;
        uint64_t tsc;
    };
    static constexpr uint32_t kLifeEvents = 64;
    LifeEvent life[kLifeEvents] = {};
    std::atomic<uint32_t> lifeNext{0};
};

// AN ACTOR'S STATUS AND ITS LIVE-REFERENCE COUNT ARE ONE ATOMIC WORD: the status in the low 8
// bits, the count above them. The reclamation decision -- the last reference dropped while the
// actor is Dead -- is then the drop itself (dropRef returns both at that instant), never a status
// read after the drop, by which time a kill and its reclaim could have freed the actor. The two
// views below give each half std::atomic's operations, so the sites that use one alone read as
// before; a status write keeps the count, and a count change keeps the status.
// docs/plans/actor_io_linux.md, step 4.
struct ActorLifeWord {
    static constexpr uint64_t kStatusBits = 0xFF;
    static constexpr int kRefShift = 8;
    std::atomic<uint64_t> word{uint64_t(ActorStatus::Created)};
};

class ActorStatusView {
public:
    explicit ActorStatusView(std::atomic<uint64_t>& w) : w_(w) {}
    ActorStatusView(const ActorStatusView&) = delete;
    ActorStatusView& operator=(const ActorStatusView&) = delete;
    ActorStatus load() const { return of(w_.load(std::memory_order_seq_cst)); }
    ActorStatus load(std::memory_order) const { return load(); }
    void store(ActorStatus s) { exchange(s); }
    ActorStatus exchange(ActorStatus s) {
        uint64_t w = w_.load(std::memory_order_acquire);
        while (!w_.compare_exchange_weak(w, with(w, s), std::memory_order_acq_rel)) {
        }
        return of(w);
    }
    // Fails only when the status is not `expected` (which then receives it): a count change
    // meanwhile is retried, never reported as a failure.
    bool compare_exchange_strong(ActorStatus& expected, ActorStatus desired) {
        uint64_t w = w_.load(std::memory_order_acquire);
        for (;;) {
            if (of(w) != expected) {
                expected = of(w);
                return false;
            }
            if (w_.compare_exchange_weak(w, with(w, desired), std::memory_order_acq_rel)) return true;
        }
    }
    bool compare_exchange_strong(ActorStatus& expected, ActorStatus desired, std::memory_order) {
        return compare_exchange_strong(expected, desired);
    }
    bool compare_exchange_weak(ActorStatus& expected, ActorStatus desired) {
        return compare_exchange_strong(expected, desired);
    }

private:
    static ActorStatus of(uint64_t w) { return static_cast<ActorStatus>(w & ActorLifeWord::kStatusBits); }
    static uint64_t with(uint64_t w, ActorStatus s) { return (w & ~ActorLifeWord::kStatusBits) | uint64_t(s); }
    std::atomic<uint64_t>& w_;
};

class ActorRefsView {
public:
    explicit ActorRefsView(std::atomic<uint64_t>& w) : w_(w) {}
    ActorRefsView(const ActorRefsView&) = delete;
    ActorRefsView& operator=(const ActorRefsView&) = delete;
    int load(std::memory_order) const { return refsOf(w_.load(std::memory_order_seq_cst)); }
    int fetch_add(int n, std::memory_order) {
        return refsOf(w_.fetch_add(uint64_t(n) << ActorLifeWord::kRefShift, std::memory_order_acq_rel));
    }
    int fetch_sub(int n, std::memory_order) {
        return refsOf(w_.fetch_sub(uint64_t(n) << ActorLifeWord::kRefShift, std::memory_order_acq_rel));
    }
    // Fails only when the count is not `expected` (which then receives it).
    bool compare_exchange_weak(int& expected, int desired, std::memory_order) {
        uint64_t w = w_.load(std::memory_order_acquire);
        for (;;) {
            if (refsOf(w) != expected) {
                expected = refsOf(w);
                return false;
            }
            const uint64_t next = (uint64_t(desired) << ActorLifeWord::kRefShift) | (w & ActorLifeWord::kStatusBits);
            if (w_.compare_exchange_weak(w, next, std::memory_order_acq_rel)) return true;
        }
    }
    // Drop one reference; the count before the drop, and the status at that instant.
    int dropRef(ActorStatus* statusAtDrop) {
        const uint64_t w = w_.fetch_sub(uint64_t(1) << ActorLifeWord::kRefShift, std::memory_order_acq_rel);
        *statusAtDrop = static_cast<ActorStatus>(w & ActorLifeWord::kStatusBits);
        return refsOf(w);
    }
    // Take one reference unless the actor is Dead with none (a reclamation is then under way):
    // one atomic step, where a count read and a status read could straddle that reclamation.
    bool addRefUnlessReclaiming() {
        uint64_t w = w_.load(std::memory_order_acquire);
        for (;;) {
            if (refsOf(w) == 0 && (w & ActorLifeWord::kStatusBits) == uint64_t(ActorStatus::Dead)) return false;
            if (w_.compare_exchange_weak(w, w + (uint64_t(1) << ActorLifeWord::kRefShift),
                                         std::memory_order_acq_rel)) {
                return true;
            }
        }
    }
    // Kill: a reference taken and the status made Dead, in one step, unless the actor is Dead
    // with no references (being reclaimed: nothing to do, false). `was` receives the status before.
    bool addRefAndKill(ActorStatus* was) {
        uint64_t w = w_.load(std::memory_order_acquire);
        for (;;) {
            *was = static_cast<ActorStatus>(w & ActorLifeWord::kStatusBits);
            if (refsOf(w) == 0 && *was == ActorStatus::Dead) return false;
            const uint64_t next = (((w >> ActorLifeWord::kRefShift) + 1) << ActorLifeWord::kRefShift) |
                                  uint64_t(ActorStatus::Dead);
            if (w_.compare_exchange_weak(w, next, std::memory_order_acq_rel)) return true;
        }
    }

private:
    static int refsOf(uint64_t w) { return static_cast<int>(w >> ActorLifeWord::kRefShift); }
    std::atomic<uint64_t>& w_;
};

struct RuntimeActor {
    // THE HANDLE Phorm code holds: unique for the runtime's life, never reused. It was the
    // object's address, and a later actor allocated at a dead one's address then answered for
    // it (alive, send, monitor). Every API call resolves a handle through `actors_` by this id,
    // so a dead actor's handle finds nothing.
    int64_t id = 0;

    // The status and the live-reference count: one word (ActorLifeWord), two views.
    //
    // A reference is held by (a) each entry currently in a run-queue shard (or a next slot),
    // (b) the worker currently processing the actor (the pop TRANSFERS the entry's reference to
    // the worker -- no inc/dec on pop), (c) an I/O op the backend holds, (d) a fired timer until
    // its wake. The RuntimeActor is freed ONLY by the holder whose drop takes the count to 0
    // while the status is Dead (reapIfLast), so it outlives every run-queue entry, worker, op and
    // timer that can still touch it. Reclamation is deferred to the last holder rather than done
    // eagerly on the first Dead observation.
    ActorLifeWord lifeWord;
    ActorStatusView status{lifeWord.word};
    ActorRefsView queueRefs{lifeWord.word};

    // v1.2 unified parking state. See WaitSet above. Used by every
    // wait primitive (receive, receive_tmo, io_read_tmo, select).
    WaitSet wait;

    // actor-io-stats: the in-flight I/O op's threads and times, from submit to resume.
    IoOpStamp ioStamp;

    // Its one I/O operation (io_backend.h, ActorIoOp), and actorIoStep's state between steps:
    // the phase (idle, waiting, withdrawing), the call's deadline (steady ms, 0 none), the socket a
    // connect made, and the last deadline registration drawn (WaitSet::deadlineSeq).
    ActorIoOp io;
    uint8_t ioPhase = 0;
    int64_t ioDeadline = 0;
    // An interpreted wait_for_actor's deadline across its resumes (steady ms, 0 none).
    int64_t deathWaitDeadline = 0;
    SocketHandle ioConnectSock = INVALID_SOCKET_HANDLE;
    uint64_t deadlineSeqDrawn = 0;

    // Its one timer entry (ActorRuntime::timers_), written under timerMutex_: the deadline it is
    // filed under (0: none; read without the lock to skip it), its kind, and for a Read entry the
    // I/O deadline registration it was made for.
    std::atomic<int64_t> timerKey{0};
    uint8_t timerKind = 0;
    uint64_t timerSeq = 0;

    // Message queue (mailbox) - stores typed messages
    MessageRing mailbox;
    std::mutex mailboxMutex;
    // For a thread outside the runtime blocked in the synchronous receive() (an actor parks on its
    // WaitSet instead), and how many are: a send notifies only when one waits (under the mutex).
    std::condition_variable mailboxCV;
    std::atomic<int> syncReceivers{0};

    // User data / continuation (for interpreter integration)
    void* userData = nullptr;

    // Watchers. Populated by `phorm_actor_monitor_install`, drained
    // (under monitorsMutex) by the death path in cleanupDead, which
    // invokes each entry's thunk to deliver the synthesised message.
    // Kept distinct from mailboxMutex so a watcher's send-back doesn't
    // contend with the dying actor's last-message cleanup.
    std::vector<MonitorEntry> monitors;
    std::mutex                monitorsMutex;
    // The actors parked in wait_for_actor on this one, by id (never address: a waiter may be
    // killed while it waits), under monitorsMutex. The death path drains them with the monitors
    // and wakes each on WaitSet::Bits::Death.
    std::vector<int64_t>      deathWaiters;

    // What the invariant checks keep per actor (ActorDiag), allocated at spawn only under
    // actor-invariants: off, an actor carries this pointer and nothing else of theirs. Last, so
    // the hot fields keep their offsets (between status and queueRefs it split their shared
    // 8-byte slot and moved everything after them 16 bytes).
    std::unique_ptr<ActorDiag> diag;
};

// A wait that ends takes its timer entry with it: left, it would sit in timers_ until its deadline
// (a select loop with a long idle timeout files one per message).
inline void WaitSet::reset() {
    if (owner && owner->timerKey.load(std::memory_order_acquire) != 0) dropOwnerTimer();
    arm(0, 0);
}

/**
 * ActorRuntime - High-performance actor scheduler with async I/O
 *
 * Features:
 * - M:N scheduling: many actors on few OS threads
 * - Non-blocking I/O via platform-specific backend (IOCP, epoll, etc.)
 * - Lock-free message passing between actors
 * - Work-stealing for load balancing (future)
 */
class ActorRuntime {
public:
    ActorRuntime();
    ~ActorRuntime();

    // Lifecycle
    bool start(int numWorkers);  // <= 0 = auto (hardware_concurrency/2)
    void stop();
    // The fatal path's stop: every live actor killed, then the workers given until
    // `deadline` to leave their loops. True once the runtime is stopped as stop()
    // leaves it; false, with the runtime left running, when a worker is still inside
    // an actor body (one that never reaches a yield point) at the deadline -- its
    // body can still reach everything the program owns. Returns the number of
    // workers still busy through `stillBusy`.
    bool stopWithin(std::chrono::steady_clock::time_point deadline, int& stillBusy);
    void waitForCompletion();  // Wait for all actors to finish

    // Actor management
    // Its run is always actorRuntimeCallback (actor_runtime.cpp), called directly: a worker
    // returning through fewer frames after the actor switches back mispredicts fewer returns.
    RuntimeActor* spawnActor(void* userData);
    // `unwind`: the actor returns through its frames' drops (a program's kill(), under
    // actor-kill-unwind); else it is discarded where it stands (a fatal stop: the process is ending,
    // and its workers may no longer run what a kill would wake).
    void killActor(RuntimeActor* actor, bool unwind);
    bool isActorAlive(RuntimeActor* actor);

    // Message passing (typed) — all take RuntimeActor* directly. send
    // routes through notifyActor(Message), which respects WaitSet's
    // enabledMask: an actor that's parked on IO-only is left alone, the
    // message just sits in the mailbox until the actor next runs.
    void send(RuntimeActor* actor, const Message& message);
    bool tryReceive(RuntimeActor* actor, Message& message);
    // Returns true (and populates `message`) if a mailbox entry was
    // available immediately; otherwise it arms the wait on Message, the
    // status still Running, and the dispatcher must context-switch back
    // to the worker, which parks the actor (an inbound send then wakes it
    // through notifyActor, or leaves its bit for the worker's park probe).
    bool tryReceiveOrSuspend(RuntimeActor* actor, Message& message);
    // Adds a Timer bit to enabledMask and inserts the deadline into
    // timers_; a deadline expiry calls notifyActor(Timer), which the
    // resume path observes as a timeout. timeout_ms<0 forwards to plain
    // tryReceiveOrSuspend; timeout_ms==0 short-circuits with the Timer
    // bit pre-set in readyMask so the resume path bails without ever
    // suspending.
    bool tryReceiveOrSuspendWithTimeout(RuntimeActor* actor, Message& message, int64_t timeout_ms);
    // The timed receive's one timeout test, for both engines: true if a Timer bit
    // is set AND belongs to this call (the call armed Timer and the timer consumed
    // its deadline). A bit that does not is a late publish from an earlier call
    // (its message won after the timer consumed its deadline): cleared, false.
    bool receiveTimedOut(RuntimeActor* actor);

    // phorm_actor_sleep_ms's wait: `actor` armed on Timer alone until `deadline` (steady ms),
    // with the deadline's timer entry, as a timed receive arms one; a message does not end it.
    void armSleep(RuntimeActor* actor, int64_t deadline);

    // wait_for_actor on an actor (phorm_actor_wait): `waiter` registered on `target` (false when
    // the target is already gone), the wait armed on Death and, with a `deadline` (steady ms, 0
    // for none), Timer, its timer entry added on the first arm only (a re-arm after a spurious
    // wake keeps the entry, as a resumed timed receive does), and the waiter unregistered when
    // its wait ends (a timed-out waiter left on a long-lived target would grow its list).
    bool addDeathWaiter(int64_t target, int64_t waiter);
    void armDeathWait(RuntimeActor* actor, int64_t deadline, bool first);
    void removeDeathWaiter(int64_t target, int64_t waiter);
    Message receive(RuntimeActor* actor);

    // A deadline for the actor's I/O wait: Timer added to the armed wait, wait.timerDeadline
    // and wait.deadlineSeq stamped, the timer entry inserted. On expiry processExpiredTimers
    // publishes Timer and wakes the actor, which withdraws its own op (only the owner cancels;
    // actorIoStep). A wait that ends first leaves the entry stale (its seq no longer matches).
    void registerReadDeadline(RuntimeActor* actor, int64_t deadline_ms);

    // Earliest pending deadline (in steady_clock ms), or 0 if no actor
    // is currently waiting on a timer. Workers use this to clamp the
    // poll timeout so we wake in time to honor the deadline. Lock-free
    // (earliestDeadline_), so the drain loop's tick can ask it per tick.
    int64_t earliestDeadlineMs();
    // Pop expired entries from `timers_` and, for each whose
    // `wait.timerDeadline` still matches, publish Timer and wake the
    // actor (notifyActor's rule). The actor's resume path observes the
    // Timer bit in readyMask and surfaces the timeout to its caller.
    void processExpiredTimers();
    // The drain loop's maintenance, every kTickPops pops: the deadlines that have passed, and the
    // I/O completions already waiting (a zero-timeout poll). Without it both run only when a
    // worker parks, and a worker whose actors never park -- their I/O completing inline --
    // would starve them (BEAM checks every 2 x CONTEXT_REDS, tokio every 61 ticks).
    void maintenanceTick(std::vector<IoCompletion>& completions);
    static constexpr int kTickPops = 61;
    // With no worker parked, a worker whose actor keeps it over spent budgets ticks at least this
    // often (ms; about BEAM's every 2 x CONTEXT_REDS).
    static constexpr int64_t kTickMs = 2;

    // Async I/O operations (suspends actor until complete)
    void closeSocket(SocketHandle socket);

    // Synchronous I/O operations (for non-actor contexts)
    SocketHandle syncAccept(SocketHandle listenSocket);

    // Statistics
    size_t pendingIoCount() const;

    // Scheduling (used by actor-aware I/O in runtime_io.cpp)
    void scheduleActor(RuntimeActor* actor);
    // Whether a run-queue push may skip waking a parked worker (pushRunEntry's policy
    // gate; the parked == 0 and pending-wake checks come after it): `compact` the run
    // queue policy, `ownShard` the pusher's own shard, `fromActorBody` pushed by running
    // actor code (a spawn, a send's wake) rather than the worker loop, `noFreeWorker` no
    // awake worker free (noFreeWorker()), `shardSize` the target shard's size after the
    // push. A push from an actor body never skips: no awake worker is known to be free to
    // serve it; nor does one when none is.
    static bool pushSkipsWake(bool compact, bool ownShard, bool fromActorBody, bool noFreeWorker, bool wasEmpty,
                              int shardSize, int depth);
    // Push a run-queue entry that owns a reference the caller already holds (a kill's
    // reserve), rather than taking a new one: the entry's pop is then the drop that
    // can reach zero, so the actor cannot be left with no holder to reclaim it.
    void scheduleActorWithHeldRef(RuntimeActor* actor);

    // The push behind both: `takeRef` acquires the entry's reference under the shard
    // lock; false when the caller's reference becomes the entry's.
    void pushRunEntry(RuntimeActor* actor, bool takeRef);

    // A parked actor woken (wakeIfParked): into the waking worker's next slot when an actor body
    // there woke it, else scheduled. actor_runtime.cpp's t_nextSlot says what the slot is.
    // `heldRef`: the caller hands over a queue reference it holds, instead of one taken here.
    void scheduleWoken(RuntimeActor* actor, bool heldRef);
    // wakeIfParked's claim: the actor parked on `bit`, and this caller won its Suspended ->
    // Runnable CAS (it must then schedule it).
    bool claimWake(RuntimeActor* actor, WaitSet::Bits bit);
    // The drain loop's: the next slot's actor, or null (its turns used up, it is queued).
    RuntimeActor* takeNextSlot();
    // Workers in spinForWork, looking for work: a push skips the wake while one is (it will find
    // the push, or park after a rescan that does), as Go's spinning count.
    std::atomic<int> searching_{0};

    // Unified wakeup helper. Called by every event source
    // (IO completion, send, timer expiry) once the relevant condition
    // has fired. Sets `bit` in the actor's WaitSet::readyMask, and if
    //   (a) we transitioned the bit 0→1 AND
    //   (b) the bit is in actor->wait.enabledMask AND
    //   (c) we win the Suspended→Runnable CAS,
    // calls scheduleActor(actor). Otherwise the bit is just recorded
    // for the next resume and we leave the actor alone (either it's
    // already awake, parked on a different mask, or another source
    // beat us to the wake CAS). Idempotent w.r.t. duplicate calls
    // with the same bit.
    void notifyActor(RuntimeActor* actor, WaitSet::Bits bit);

    // The wake half of notifyActor, without the readyMask fetch_or. Split out
    // for processExpiredTimers, which must publish the Timer bit BEFORE it
    // cancels the in-flight read (so the cancellation's IoComplete is never
    // observed without the Timer that caused it) yet must not let the actor
    // resume until AFTER the cancel (or it re-enters select and submits a
    // second read on the same socket while the first is still in flight).
    // Callers pass the fetch_or's previous value so the "someone else already
    // owns this wake" early-out is preserved.
    void wakeIfParked(RuntimeActor* actor, WaitSet::Bits bit);

    // An I/O completion's wake (notifyActor's for IoComplete, in one call): true when the op's
    // queue reference became the woken actor's run-queue entry's (actor-io-ref-handover), so the
    // caller must not drop it; false when the caller still holds it.
    bool completeIoWake(RuntimeActor* actor);

    // Owns all actors; entry erased by worker cleanup after an actor
    // reaches Dead. ShardedMap keeps spawn / send / kill / alive /
    // cleanup from serializing on a single mutex.
    ShardedMap<int64_t, std::unique_ptr<RuntimeActor>> actors_;

    // The next actor's id (RuntimeActor::id). 0 is the null handle.
    std::atomic<int64_t> nextActorId_{1};

    // Companion mutex for deathCV_. ShardedMap's per-shard mutexes
    // guard map operations; the condvar needs its own stable mutex to
    // serialize sleep/wake. cleanupDead briefly takes and releases this
    // mutex after the (sharded) erase to synchronize-with waiters on
    // wait_for_actor, then broadcasts on deathCV_.
    std::mutex actorsMutex_;

    // Broadcast whenever an actor transitions to Dead and/or is erased
    // from actors_. wait_for_actor() uses this with actorsMutex_ so
    // callers wake immediately on actor death instead of polling
    // alive()+sleep_ms.
    std::condition_variable deathCV_;

    // Exit-reason graveyard. Populated by cleanupDead just before the
    // ActorState destructor runs, queried by phorm_actor_exit_reason
    // after the actor has been erased from actors_. Without it, a
    // Phorm caller doing `wait_for_actor(h, tmo); actor_exit_reason(h)`
    // racily sees Unknown when cleanup runs between the two calls
    // (which is the common timing — wait returns the moment status
    // hits Dead, and the worker that observed Dead immediately
    // proceeds to cleanup on the same loop iteration). Entries
    // accumulate over the runtime's lifetime; for typical programs
    // the count is bounded by total-actors-spawned and the per-entry
    // cost (the actor's id + ExitReason u8, and the message of an abnormal death) is
    // trivial. clear() on ActorRuntime teardown.
    //
    // THE MESSAGE TOO: a monitor installed after the target was cleaned up is answered
    // from here, and with the reason alone it would be told `Exception` and an empty message --
    // under the JIT a panicking actor is usually gone before the monitor() after its spawn.
    // The reclaimed actors that did NOT end normally: their reason and message, by id.
    struct GraveEntry { ExitReason reason; std::string message; };
    std::mutex graveyardMutex_;
    std::unordered_map<int64_t, GraveEntry> graveyard_;
    // A reclaimed actor's exit reason (and message into *message): its grave's, or Normal for an
    // id this runtime issued that has none (a normal death leaves no entry); Unknown for an id it
    // never issued.
    ExitReason graveReason(int64_t id, std::string* message);

    // Monitor reference id source. Each `phorm_actor_monitor_install`
    // call atomically post-increments to get a fresh ref. 0 is reserved
    // as "invalid" so callers can sentinel-check return values from
    // demonitor / lookup paths. Wrap-around at i64 max is theoretical
    // — even at a billion monitors per second we wouldn't roll for
    // 292 years; the runtime won't outlive that.
    std::atomic<int64_t> nextMonitorRef_{1};

    void workerLoop(int workerId);
    // workerLoop's phases: take a runnable actor, run it, move it to its next state,
    // reap it at its last reference; and with the queues empty, spin, then park on I/O.
    RuntimeActor* popRunnable(size_t homeShard, size_t& fromShard);
    void wakeForQueuedWork(size_t fromShard);
    void wakeAfterPoll(size_t homeShard);
    // The actors this worker's poll woke after the first, onto its shard in one batch.
    void flushPollBatch();
    void settleAfterRun(RuntimeActor* actor, bool killedBeforeRun);
    void reapIfLast(RuntimeActor* actor);
    // reapIfLast's reclamation, once its gate finds the last reference to a Dead actor.
    void reclaimDead(RuntimeActor* actor, int64_t id, ActorState* state);
    bool spinForWork(size_t homeShard);
    void parkAndPoll(int workerId, size_t homeShard, std::vector<IoCompletion>& completions);

    // Run queue: sharded per worker. One std::deque + std::mutex per
    // shard, sized to numWorkers at start(). Producers round-robin
    // across shards via an atomic counter; workers start at their
    // home shard and scan outward, first non-empty shard wins.
    // size_ is 64-byte aligned so producers that acquire mtx + write
    // size_ don't share a cacheline with workers doing lock-free size_
    // reads in their spin-wait. alignas(64) on the member also forces
    // the struct's alignment up to 64 and pads its size to 64×N bytes,
    // so adjacent shards in the runShards_ vector don't share lines
    // either. Net: ping-pong is confined to the single size_ line.
    struct RunQueueShard {
        std::mutex mtx;
        std::deque<RuntimeActor*> queue;
        // Lock-free best-effort size hint. Maintained under mtx on every
        // push/pop, read without the lock during workerLoop's spin-wait.
        // Approximate — a stale read at worst costs us one extra spin
        // iteration; the drain loop does the authoritative under-lock
        // check. Purely an optimization hint to avoid parking the worker
        // (→ IOCP syscall) when work is about to land.
        alignas(64) std::atomic<int> size_{0};
    };
    std::vector<std::unique_ptr<RunQueueShard>> runShards_;
    std::atomic<size_t> runShardPushCounter_{0};

    // Wakeup coalescer for IoBackend::wakeup syscalls.
    //
    // parkedWorkers_ counts workers currently blocked in IoBackend::poll.
    // Workers increment before entering poll, decrement on return.
    //
    // wakePending_ dedupes kernel-side posts within a single wake window.
    // scheduleActor exchange()s it false→true to claim responsibility for
    // a post — if the exchange returns false, we post; if true, another
    // producer already posted and the same wake will drain our push too.
    // A worker returning from poll resets wakePending_ so the next
    // producer can claim the next window. This turns 10k producer calls
    // into a handful of syscalls even when workers park between spawns.
    //
    // Each is on its own cacheline: parkedWorkers_ is RMW'd by every
    // park/unpark on every worker; wakePending_ is exchanged by every
    // producer. Sharing a line would ping them between producer and
    // consumer cores on every scheduleActor.
    alignas(64) std::atomic<int>  parkedWorkers_{0};
    alignas(64) std::atomic<bool> wakePending_{false};

    // Few pollers (flag actor-pollers): at most pollerSlots_ parked workers sleep in
    // IoBackend::poll; the rest sleep on idleSem_, each woken by its own post. 0: every parked
    // worker polls. A parked worker registers its role (pollers_ or idleSleepers_) before its
    // rescan, sequentially consistent with a push's size store and the waker's loads, as the
    // parked count is (pushRunEntry). idleSleepers_ counts the registered sleepers no waker has
    // claimed yet; a waker claims one, counts it as searching (it is on its way to the queues)
    // and posts. A sleeper leaving on its own (rescan found work, timeout) unregisters itself if
    // one is unclaimed, else takes the post that was claimed for it.
    int pollerSlots_ = 0;
    alignas(64) std::atomic<int> pollers_{0};
    alignas(64) std::atomic<int> idleSleepers_{0};
    IdleSemaphore idleSem_;
    bool takePollerSlot();
    bool wakeIdleSleeper();
    void leaveIdleSleep();
    void sleepIdle(int timeoutMs);
    // A wake for queued work: an idle sleeper if one is registered, else the pollers' wakeup,
    // deduped by wakePending_. `site`: the reason, counted. Whether a wake was sent.
    bool postWake(IoStat site);

    // Per worker: whether it is inside an actor body right now. Awake is not free: a worker
    // running a body that does not yield (a long extern call) serves no push until it returns,
    // so a push that skips its wake on the strength of "a worker is awake" can wait out a
    // parked worker's poll timeout. Each flag is its own cache line, stored by its worker only
    // (one uncontended store per run); a push from a non-actor thread reads them all.
    struct alignas(64) WorkerBusy { std::atomic<bool> running{false}; };
    std::unique_ptr<WorkerBusy[]> workerBusy_;
    // Whether every awake worker is running an actor body (or none is awake).
    bool noFreeWorker() const;
    // Actors waiting in the run queues, from the shards' lock-free size hints (approximate).
    int runnableApprox() const;
    // Whether `self`, whose budget is spent, keeps its worker: no actor is queued, the runtime
    // is not stopping, `self` is still Running (a kill marks it Dead in place) and the worker's
    // maintenance is not due. Counted either way (phorm_actor_budgets_kept,
    // phorm_actor_budgets_ended_for_maintenance). Both engines' spent-budget paths ask this.
    bool keepsWorkerAfterSpentBudget(const RuntimeActor* self);

    // Pending deadlines, sorted ascending by deadline_ms. Multimap
    // because two actors can share a deadline; iterator stability
    // doesn't matter — entries are popped and validated against the
    // actor's current `wait.timerDeadline` on every drain (stale
    // entries are silently skipped). The TimerKind discriminator
    // lets processExpiredTimers cancel a pending IO op for Read-kind
    // timers — Receive-kind timers don't have an IO op to cancel.
    // (The select primitive uses Read kind too, since it has
    // an in-flight IO that must be cancelled on timer expiry.)
    // An actor has at most ONE deadline at a time (its current wait's), so the pending deadlines
    // are a set of (deadline, actor), and the actor holds its entry's key (RuntimeActor::timerKey):
    // a new wait's deadline replaces the old entry, a wait that ends drops its entry
    // (WaitSet::reset), and a reclaimed actor's goes in O(log n). An entry so never outlives its
    // wait. Read kind: an I/O wait's, matched to its registration by WaitSet::deadlineSeq.
    enum class TimerKind : uint8_t { Receive, Read };
    // Drop `actor`'s timer entry, if it has one: its wait ended (WaitSet::reset).
    void dropTimer(RuntimeActor* actor);
    std::mutex timerMutex_;
    std::set<std::pair<int64_t, RuntimeActor*>> timers_;
    // timers_'s first deadline (0 when empty), kept under timerMutex_ beside it and read without
    // it, so a worker can ask whether anything is due without taking the lock.
    std::atomic<int64_t> earliestDeadline_{0};
    // timerMutex_ held: file `actor`'s deadline (replacing its entry, if any), and wake a parked
    // worker when it is now the earliest, whose poll was clamped to a later one.
    void addTimerLocked(RuntimeActor* actor, int64_t deadline, TimerKind kind, uint64_t seq);
    // timerMutex_ held: drop `actor`'s entry, if any.
    void dropTimerLocked(RuntimeActor* actor);
    // timerMutex_ held: earliestDeadline_ from timers_.
    void noteEarliestLocked();

    // Worker threads
    std::vector<std::thread> workers_;
    // Workers that have left workerLoop since start(): what stopWithin waits on, since a
    // std::thread cannot be joined against a deadline.
    std::atomic<int> workersExited_{0};
    std::atomic<bool> running_{false};
    std::atomic<bool> shuttingDown_{false};
    // stop()'s halves, shared with stopWithin.
    void beginStop();
    void finishStop();

    // Statistics
    std::atomic<size_t> pendingIo_{0};

};

// Thread-local current actor state (like g_currentCoro for coroutines)
extern thread_local ActorState* g_currentActorState;

// g_currentActorState read through a call, on the thread executing it: for code that has switched
// fibers since it last read it, which may now run on another worker (noinline.h).
PHORM_NOINLINE ActorState* currentActorStateNow();

// Interpreter-mode context switch is in interpreter_runtime.cpp

// ============================================================================
// extern "C" Actor API — Decoupled from Interpreter
// ============================================================================
//
// Process-global actor state, callable from both interpreter and JIT.
// Follows the same pattern as the coroutine runtime (coroutine_runtime.h).

#ifdef __cplusplus
extern "C" {
#endif

// Explicit kill intrinsic exposed to Phorm as `kill(a)`. Takes the
// actor handle value (int64 cast of RuntimeActor*). Weak-reference
// model — handles have no destructor, so users must call kill()
// explicitly to force an actor to stop before its body returns.
void     phorm_actor_kill(int64_t rawVal);

// Spawn an actor. funcPtr is a Function* (interpreter) or funcId (JIT).
// interp is the Interpreter* for executeInstr callback.
// env: the actor's arguments, a phorm_malloc'd environment the spawner built (IRGen
// genSpawnExpr), or null for none; the body is called with it alone. envDropFn: the funcId of
// its drop helper (0 = none). Ownership of both transfers to the actor here: at its death,
// however it dies, the runtime runs the helper on the env and frees it. Returns the actor ID.
int64_t  phorm_actor_spawn(void* funcPtr, void* interp, void* env, int64_t envDropFn, int64_t stackKB, const char* name);

// Send a message to an actor: its word, and how to drop it if it is never received (`dropFn`,
// 0 for nothing; `boxed`: the word is a heap cell). One sent to an ended actor is dropped at
// once; one left in a mailbox is dropped at its actor's death (see Message).
void     phorm_actor_send(int64_t actorId, int64_t messageValue, int64_t dropFn, int64_t boxed);

// Get current actor's ID (reads g_currentActorState).
int64_t  phorm_actor_self();

// Record the suspend point the body is parked at. Drop-elab inserts
// a CALL to this immediately before every actor suspend op so the
// runtime knows which suspend ID currently identifies the body's
// live slots; consumed by the frame destructor invocation path.
void     phorm_actor_set_suspend(int32_t suspendId, void* rbp);

// Check if an actor is alive.
int      phorm_actor_alive(int64_t actorId);

// Block until actor dies or timeoutMs elapses. Returns 1 if dead, 0 on timeout.
// timeoutMs < 0 waits forever; == 0 is a non-blocking poll.
int      phorm_actor_wait(int64_t actorId, int64_t timeoutMs);

// Read the actor's stamped ExitReason as a u8 tag (see `enum class
// ExitReason` above). Returns Unknown (0) when the handle is null,
// the runtime is gone, or the actor has already been erased from
// the actor map. The race window between status->Dead and
// cleanup-erase is accepted.
int      phorm_actor_exit_reason(int64_t actorId);

// Install a monitor on `targetActorId`. On the target's death, the
// runtime invokes `thunkFn(closureValue, monitorRef, exitReason,
// exitMessage, exitMessageLen, watcherActorId)`, which is responsible for invoking
// the user closure, packing the result into a Message, sending it
// to the watcher, and dropping the closure.
//
// Returns the fresh monitor ref (always > 0) on success, or 0 if
// the runtime is gone or `targetActorId == 0`. If the target is
// already Dead, the thunk is invoked synchronously here and 0 is
// returned (no entry to keep, no entry to demonitor).
int64_t  phorm_actor_monitor_install(int64_t targetActorId,
                                      int64_t watcherActorId,
                                      int64_t thunkFuncId,
                                      int64_t closureValue);

// Cancel a previously installed monitor. Idempotent — returns 1 if
// the entry was found and removed, 0 if not (target dead/erased,
// ref unknown). When this returns 1 the caller is responsible for
// dropping the closure that was passed to monitor_install; the
// runtime hands the closureValue back via the out-parameter so the
// caller's IRGen-emitted demonitor lowering can route to the right
// closure-destroy thunk.
int32_t  phorm_actor_demonitor(int64_t targetActorId,
                                int64_t monitorRef,
                                int64_t* outClosureValue);

// Receive the next message's word as sent: the value for a message of <= 8
// bytes, the sender's heap cell for a larger one (the caller owns and frees
// it). Blocks/suspends until a message is available. JIT mode: context-
// switches back to worker thread if no message.
int64_t  phorm_actor_receive();

// Receive with deadline. Returns 1 and writes the word to `*wordOut` if a
// message was received within timeout_ms, 0 if the deadline expired (in
// which case `*wordOut` is left untouched).
int32_t  phorm_actor_receive_tmo(int64_t* wordOut, int64_t timeout_ms);
// actor_sleep_ms: on an actor, parks it on a timer for `ms` (its worker serves others); else sleep_ms.
void     phorm_actor_sleep_ms(int64_t ms);

// Check preemption budget and yield to scheduler if exhausted.
// JIT mode: context switches back to worker thread.
//
// `cost` is what this crossing charges against the actor's reduction budget.
// IRGen passes it (Win64: RCX), so a per-loop body cost is charged without
// the runtime knowing how it was computed.
void     phorm_actor_check_preempt(int32_t cost);
// The check's slow path: charge `cost` (0 when an inline check
// already did), then report an imminent stack overflow or preempt; re-arms a thread's idle budget.
void     phorm_actor_preempt_slow(int64_t cost);
// An inline check's cold path (PREEMPT_CHECK): the slow path, already charged, with the check's
// suspend id (-1 for none) recorded around it at `frame`, as the set-suspend bracket drop
// elaboration placed around the check did before the compiler folded it into the op.
void     phorm_actor_preempt_cold(int64_t suspendId, void* frame);
// Charge work whose cost is a runtime ARGUMENT (bulk primitives). Bumps the
// budget without yielding; the next check_preempt does the yielding.
void     phorm_actor_bump_reductions(int64_t units);
// Bulk-byte form, called by actor code's copies (phorm_memcpy_charging and its siblings).
void     phorm_actor_bump_bytes(size_t n);

// Shutdown at the end of a run. Normal (`fatal` false): wait for every actor to
// finish, stop the runtime, free its state; `budgetMs` is unused. Fatal (a panic
// escaping main): kill every actor and give the workers `budgetMs` to stop. Returns
// how many workers are still inside an actor body -- 0 means the runtime is gone;
// otherwise it is left running, since its workers cannot be joined without a hang.
int      phorm_actor_shutdown(bool fatal, int budgetMs);

// Get actor preemption count (for testing): the budgets the actor spent, switched out or not.
int      phorm_actor_preemption_count(int64_t actorId);

// Spent budgets re-armed in place, process-wide, because nothing else was runnable (for testing).
int64_t  phorm_actor_budgets_kept();
// Spent budgets that gave the worker up, process-wide, because its maintenance was due: a deadline
// had passed, or no worker was polling and this one had not ticked for kTickMs (for testing).
int64_t  phorm_actor_budgets_ended_for_maintenance();

// Get the process-global ActorRuntime* (nullptr if not started).
// Used by runActorFromRuntime for receive/send on the runtime's mailbox.
void*    phorm_actor_runtime();

// Worker count the most recent start() actually spun up; 0 if the runtime has
// never started. Deliberately NOT cleared by phorm_actor_shutdown, which
// deletes the runtime at program end -- a caller that wants to check how many
// workers a completed run used has nothing left to query otherwise.
//
// Exists because the worker-count default is invisible to correctness tests:
// actors compute identical results on one worker, just strictly serialized, so
// a resolver bug that pins the runtime to a single thread passes every
// behavioral test while removing all actor parallelism.
int      phorm_actor_started_worker_count();


#ifdef __cplusplus
}

// Run the body's synthesized __frame_dtor for live slots at
// currentSuspendId, then clear the checkpoint. Safe no-op when
// currentSuspendId < 0 or frameRbp is null. Used by worker death
// cleanup and by the fiber SEH swallow path (HW faults) so Phorm
// RAII runs before the fiber stack is abandoned/recycled.
void phorm_actor_invoke_frame_dtor(ActorState* state);
#endif
