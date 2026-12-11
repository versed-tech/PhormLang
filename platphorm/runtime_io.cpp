#include <platphorm/runtime_io.h>

#include <platphorm/actor_io_stats.h>
#include <platphorm/actor_runtime.h>
#include <platphorm/context_switch.h>
#include <platphorm/io_backend.h>
#include <platphorm/race_perturb.h>
#include <platphorm/runtime_helpers.h>   // RuntimeSymbolList
#include <platphorm/steady_ms.h>

#include <iterator>   // std::size
#include <cstdio>
#include <cstring>
#include <cstdarg>       // va_start / va_end
#include <cerrno>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#define access _access
#define F_OK 0
#else
#include <unistd.h>
#include <poll.h>
#include <sys/socket.h>   // recv: actor-io-stats' read probe
#endif

// ============================================================================
// File I/O
// ============================================================================

extern "C" void* phorm_file_open(const char* path, const char* mode) {
    // Defensive null/empty guard. `data(string(""))` in Phorm returns
    // nullptr (empty SSO strings have no backing buffer), and
    // `fopen(NULL, ...)` is undefined behaviour -- on Windows it
    // aborts the process with no diagnostic. Return a null handle so
    // the Phorm-level wrapper (`io.phorm::file_open`) reports a
    // `File::error("Invalid argument")` like any other open failure.
    if (!path || !*path || !mode) {
        errno = EINVAL;
        return nullptr;
    }
    return (void*)fopen(path, mode);
}

extern "C" int32_t phorm_file_read(void* fp, void* buf, size_t size) {
    if (!fp) return -EBADF;
    size_t n = fread(buf, 1, size, (FILE*)fp);
    if (ferror((FILE*)fp)) {
        int err = errno;
        clearerr((FILE*)fp);
        return -err;
    }
    return (int32_t)n;
}

extern "C" int32_t phorm_stdin_read(void* buf, size_t size) {
    size_t n = fread(buf, 1, size, stdin);
    if (ferror(stdin)) {
        int err = errno;
        clearerr(stdin);
        return -err;
    }
    return (int32_t)n;
}

// Switch stdin/stdout to binary mode on Windows. The LSP framing
// (`Content-Length: N\r\n\r\n<JSON-N-bytes>`) is corrupted by Windows'
// default text-mode CRLF translation: `\r\n` reads come back as `\n`,
// then the parser can't match exact byte counts and hangs waiting for
// a frame boundary that never arrives. Servers must call this once at
// startup before reading from stdin or writing to stdout. No-op on
// POSIX (file descriptors are always binary there).
extern "C" void phorm_set_stdio_binary() {
#ifdef _WIN32
    _setmode(_fileno(stdin),  _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
}

extern "C" int32_t phorm_file_write(void* fp, const void* buf, size_t size) {
    if (!fp) return -EBADF;
    size_t n = fwrite(buf, 1, size, (FILE*)fp);
    if (ferror((FILE*)fp)) {
        int err = errno;
        clearerr((FILE*)fp);
        return -err;
    }
    return (int32_t)n;
}

extern "C" void phorm_file_close(void* fp) {
    if (fp) fclose((FILE*)fp);
}

extern "C" int32_t phorm_file_exists(const char* path) {
    if (!path || !*path) { return 0; }
    return (access(path, F_OK) == 0) ? 1 : 0;
}

extern "C" int64_t phorm_file_size(void* fp) {
    if (!fp) return -EBADF;
    FILE* f = (FILE*)fp;
    long pos = ftell(f);
    if (fseek(f, 0, SEEK_END) != 0) return -errno;
    long size = ftell(f);
    fseek(f, pos, SEEK_SET);
    return (int64_t)size;
}

extern "C" int32_t phorm_file_errno() {
    return errno;
}

extern "C" const char* phorm_strerror(int errnum) {
    return strerror(errnum);
}

extern "C" const char* phorm_io_strerror(int errorCode) {
    return IoBackend::getErrorMessage(errorCode);
}

// ============================================================================
// Actor Async I/O Helpers
// ============================================================================

// Set up the actor's WaitSet for an in-flight IO op. Caller submits
// IO immediately after; the completion callback writes wait.ioResult
// and notifies. The actor stays Running until the worker loop CASes
// to Suspended after runCallback returns. The Timer bit, if relevant,
// is layered on by registerReadDeadline AFTER this call.
//
// Returns the op's generation TOKEN; the IO submit's completion-
// callback closure captures it and validates against the actor's current
// ioGeneration when firing, so stale completions from cancelled ops can't write
// into the next op's result slot -- nor into a different actor's.
//
// One process-wide source of I/O generation tokens. Starts at 1 so 0 stays
// available as "no op in flight" (a zero-initialised WaitSet never matches a
// real token). See the WaitSet::ioGeneration comment for why this must not be
// per-actor: a recycled RuntimeActor address plus a per-actor counter would give
// two different actors the same token, landing a dead actor's abort on a live
// one.
static std::atomic<uint64_t> g_nextIoGenerationToken{1};

uint64_t nextIoGenerationToken() {
    ioStatCount(IoStat::GenTokens);
    return g_nextIoGenerationToken.fetch_add(1, std::memory_order_relaxed);
}

static uint64_t actorIoSetWaiting(RuntimeActor* actor) {
    actorWaitOwnerCheck(actor, "arming an I/O wait");
    actor->wait.arm(uint32_t(WaitSet::Bits::IoComplete), 0);
    const uint64_t token = nextIoGenerationToken();
    actor->wait.ioGeneration.store(token, std::memory_order_release);
    return token;
}

// Yield the JIT actor back to the worker thread, return I/O result on resume.
// Caller is responsible for clearing the WaitSet via clearWaitSet (in
// actor_runtime.cpp) — it's done by the per-primitive resume code so
// io_read_tmo can read the Timer bit before the clear.
static int64_t actorAsyncIoYield(ActorState* state, const char* op) {
    RuntimeActor* actor = state->runtimeActor;
    actorTrace("JIT_IO_YIELD actor %p op=%s", actor, op);
    // Park, and RE-PARK on a wake that carries no event.
    //
    // A wake is advisory, not exact. Every source publishes its bit into
    // readyMask and wakes as two separate steps, so an actor that consumes the
    // mask and re-arms in between gets scheduled for a park that has nothing to
    // decode. The timer path widens that window on purpose: it cancels the
    // in-flight read BETWEEN the publish and the wake, and that cancel's abort
    // completion is itself a wake route, so the actor can decode Timer, run a
    // whole select cycle and re-arm before the timer's own wake lands on the
    // new park.
    //
    // So every waiter must re-check its own predicate on resume. The mailbox
    // primitives (phorm_actor_receive / _tmo) loop; the three IO primitives that
    // share this yield loop here. Returning on a spurious wake would turn it
    // into a wrong answer -- for select a result the Phorm wrapper has no
    // sentinel for, for the plain read paths an ioResult of 0, which a caller
    // reads as EOF on a healthy socket.
    //
    // Wakes race by construction here (status and readyMask are separate
    // words), so the waiter is the only place the check can be exact.
    //
    // A killed actor cannot spin: the worker's Runnable->Running CAS fails for
    // a Dead actor and it skips runCallback entirely, so the fiber is never
    // resumed to go round again.
    for (;;) {
        actorSwitchOutCheck(state, op);
        ioStatCount(IoStat::IoParks);
        PHORM_PAIRED_TO_PEER(&state->actorCtx, &state->workerCtx, state->workerPeer);
        const uint32_t mask = actor->wait.readyMask.load(std::memory_order_acquire);
        if ((mask & actor->wait.enabledMask) != 0) break;
        actorTrace("JIT_IO_RESUME actor %p op=%s SPURIOUS mask=0x%x enabled=0x%x, re-parking",
            actor, op, mask, actor->wait.enabledMask);
    }
    int64_t result = actor->wait.ioResult;
    actorTrace("JIT_IO_RESUME actor %p op=%s result=%lld",
        actor, op, (long long)result);
    return result;
}

// Async IO completion landing point. The completion lambda
// (makeActorCompletion below) captures `RuntimeActor*` by value at
// submit time and forwards here when the IO finishes.
//
// Lifetime safety: a freshly-completed IO can race actor teardown.
// The worker's exit path takes the actors_ shard lock for
// visitAndErase before destroying the unique_ptr<RuntimeActor>; we
// look the actor up through the same shard lock here, so this
// callback either runs before the erase (lambda fires, sees a live
// actor) or after (visit misses, completion is dropped silently).
// Crucially we must NOT dereference `actor` outside the visit
// lambda — the bare pointer may already dangle by the time we get
// here.
//
// The actor is named by its id (RuntimeActor::id), captured at submit time while the actor
// was alive: an id is never reused, so a completion that outlives its actor finds nothing,
// where a captured address could have found a later actor allocated there. Within one actor,
// opGen tells this op from a later one: it is compared against the actor's CURRENT token,
// never against 0. See WaitSet::ioGeneration.
static void actorIoCallback(int64_t actorId, uint64_t opGen, int64_t resultValue) {
    auto* runtime = static_cast<ActorRuntime*>(phorm_actor_runtime());
    if (!runtime || actorId == 0) return;
    ioStatCount(IoStat::ActorsVisit);
    runtime->actors_.visit(actorId, [&](std::unique_ptr<RuntimeActor>& slot) {
        RuntimeActor& a = *slot;
        uint64_t curGen = a.wait.ioGeneration.load(std::memory_order_acquire);
        if (curGen != opGen) {
            actorTrace("IO_COMPLETE actor id %lld stale gen=%llu current=%llu (discarded)",
                       (long long)actorId, (unsigned long long)opGen, (unsigned long long)curGen);
            // Bytes discarded here are lost to the stream: no wait that abandons a read may
            // retire it before its completion (abandonInFlightRead).
            if (resultValue > 0) {
                actorTrace("IO_COMPLETE actor id %lld STALE completion with %lld bytes discarded",
                           (long long)actorId, (long long)resultValue);
            }
            return;
        }
        // Widen the gap between PASSING the gen-guard and acting on it. The
        // guard is a check-then-act: by the time the write below lands, the
        // actor may have decoded its result, cleared the WaitSet and retired
        // this very generation, and nothing re-tests the token. Retiring the
        // token earlier cannot close that -- this callback already decided.
        racePerturbYield();

        // A negative result that PASSES the gen-guard is the interesting
        // case: it means we are about to publish an error/abort status as
        // this actor's current I/O result. Naming the op and generation is
        // what distinguishes "a genuine socket error" from "our own
        // cancellation landing on a generation that still matches".
        if (resultValue < 0) {
            actorTrace("IO_COMPLETE accepted NEGATIVE actor %p gen=%llu result=%lld "
                       "pendingOp=%llu enabled=0x%x readyMask=0x%x",
                       (void*)&a, (unsigned long long)opGen, (long long)resultValue,
                       (unsigned long long)a.wait.pendingIoOp, a.wait.enabledMask,
                       a.wait.readyMask.load(std::memory_order_acquire));
        }
        // actor-io-stats: the poll that produced this completion, for the op's account at resume.
        if (ioStatsOn()) {
            const IoCompletionStamp& c = ioStatCurrentCompletion();
            a.ioStamp.tReady = c.tReady;
            a.ioStamp.tDone = c.tDone;
            a.ioStamp.pollThread = c.pollThread;
        }
        // Result lives on the WaitSet, not the per-actor state, so the
        // resume path can read it without dereferencing through ActorState.
        a.wait.ioResult = resultValue;
        runtime->notifyActor(&a, WaitSet::Bits::IoComplete);

        // Did the actor retire this generation while we were between the guard
        // and the write above? If so we have just published a result -- and an
        // IoComplete bit -- into a WaitSet that belongs to a LATER wait than
        // the op we are completing. That is the check-then-act hole the
        // gen-guard cannot close by itself, and it is what leaves a stale
        // ioResult of -995 to be read as the next select's byte count.
        const uint64_t afterGen = a.wait.ioGeneration.load(std::memory_order_acquire);
        if (afterGen != opGen) {
            actorInvariant(&a, "an I/O result was written across the retire of its wait (x: the op's generation; y: the "
                               "current; z: the result)",
                           nullptr, opGen, afterGen, uint64_t(resultValue));
        }
        actorTrace("IO_COMPLETE actor id %lld result=%lld gen=%llu",
                   (long long)actorId, (long long)resultValue, (unsigned long long)opGen);
    });
}

// ============================================================================
// Socket I/O
// ============================================================================

extern "C" int64_t phorm_listen(const char* address, int port) {
    IoBackend::ensureInitialized();
    auto sock = IoBackend::createListenSocket(address, static_cast<uint16_t>(port),
                                              IoBackend::kDefaultListenBacklog);
    if (sock == INVALID_SOCKET_HANDLE) return -static_cast<int64_t>(IoBackend::getLastError());
    return static_cast<int64_t>(sock);
}

// Helper: if an async I/O submit fails synchronously (e.g., socket allocation
// exhaustion, AcceptEx immediate error), no callback will ever fire. Without
// intervention the actor is parked forever and the worker slot is leaked
// (server hangs once the bug triggers enough times).
//
// So: stage the failure as if a completion arrived -- write the error into
// wait.ioResult and OR IoComplete into readyMask (no notifyActor needed
// because the actor is still Running — its CAS Suspended→Runnable would
// fail anyway). Then yield normally. The worker's post-yield logic sees
// enabled=IoComplete and readyMask containing IoComplete, so it self-wakes
// and the actor resumes immediately with the error in wait.ioResult.
//
// Important: we cannot return an error synchronously without yielding. The
// actor's Phorm code typically handles the error by looping (e.g., _acceptor
// just calls accept() again), and without a yield the worker thread spins
// inside the actor's runCallback forever, starving all other actors and the
// IOCP poll — the whole server hangs. Yielding hands control back to the
// worker even when the submit failed.
static void stageIoSubmitFailure(ActorState* state, RuntimeActor* actor, const char* op) {
    (void)state;
    int err = IoBackend::getLastError();
    if (err == 0) err = 1;
    actor->wait.ioResult = -static_cast<int64_t>(err);
    actor->wait.readyMask.fetch_or(uint32_t(WaitSet::Bits::IoComplete),
                                    std::memory_order_release);
    actorTrace("JIT_IO_SUBMIT_FAIL actor %p op=%s err=%d", actor, op, err);
}

// Encode an IoResult error as a negative int64 so the actor's
// resume path can distinguish success (>=0) from error (<0) on the
// same return register.
static int64_t encodeIoError(const IoResult& r) {
    return -static_cast<int64_t>(r.errorCode ? r.errorCode : 1);
}

// Construct the standard actor I/O completion callback. `okExtract`
// pulls the success-side int64 out of an IoResult — for read/write
// it's bytesTransferred, for accept it's acceptedSocket, for connect
// it's typically the pre-allocated client socket captured by the
// caller. Centralising this keeps the success/error branch and
// actorIoCallback wiring in one place.
//
// opGen is captured by value at submit time so the eventual completion
// can validate against the actor's current generation (see actorIoCallback).
template <typename OkExtract>
static auto makeActorCompletion(RuntimeActor* actor, uint64_t opGen, OkExtract okExtract) {
    const int64_t actorId = actor->id;   // read here, by the submitting actor, while it is alive
    return [actorId, opGen, okExtract](IoOpType type, IoResult result, void*) {
        // A read that fails with bytes, or succeeds with none, is where a cancel racing the data
        // shows (a zero-byte success is also an ordinary end of stream).
        if (type == IoOpType::READ && !result.success && result.bytesTransferred > 0) {
            actorTrace("IO_COMPLETE actor id %lld READ failed (error %d) carrying %llu bytes",
                       (long long)actorId, result.errorCode, (unsigned long long)result.bytesTransferred);
        } else if (type == IoOpType::READ && result.success && result.bytesTransferred == 0) {
            actorTrace("IO_COMPLETE actor id %lld READ succeeded with 0 bytes", (long long)actorId);
        }
        int64_t val = result.success ? okExtract(result) : encodeIoError(result);
        actorIoCallback(actorId, opGen, val);
    };
}

// Per-op submit wrappers. Each takes the actor + opGen + the IoBackend
// args, builds the completion callback, and submits. Returns true if
// the IO is in flight (i.e. ready to be yielded on). All four follow
// the same shape so callers are pure data: pick the right submit, pick
// the right success extractor.
static bool actorSubmitAccept(RuntimeActor* actor, uint64_t opGen, int64_t sock) {
    return IoBackend::submitAccept(
        static_cast<SocketHandle>(sock),
        makeActorCompletion(actor, opGen,
            [](const IoResult& r) { return static_cast<int64_t>(r.acceptedSocket); }),
        nullptr);
}
static bool actorSubmitRead(RuntimeActor* actor, uint64_t opGen, int64_t sock, void* buf, size_t size) {
    return IoBackend::submitRead(
        static_cast<SocketHandle>(sock), buf, size,
        makeActorCompletion(actor, opGen,
            [](const IoResult& r) { return static_cast<int64_t>(r.bytesTransferred); }),
        nullptr);
}
static bool actorSubmitWrite(RuntimeActor* actor, uint64_t opGen, int64_t sock, const void* buf, size_t size) {
    return IoBackend::submitWrite(
        static_cast<SocketHandle>(sock), buf, size,
        makeActorCompletion(actor, opGen,
            [](const IoResult& r) { return static_cast<int64_t>(r.bytesTransferred); }),
        nullptr);
}
// Connect needs the pre-allocated client socket so the success branch
// can return it (IoResult itself doesn't carry the connecting-side
// socket). Caller is responsible for creating the socket beforehand.
static bool actorSubmitConnect(RuntimeActor* actor, uint64_t opGen, SocketHandle clientSock,
                                const char* host, int port) {
    return IoBackend::submitConnect(
        clientSock, host, static_cast<uint16_t>(port),
        makeActorCompletion(actor, opGen,
            [clientSock](const IoResult&) { return static_cast<int64_t>(clientSock); }),
        nullptr);
}

// Submit a cancellable read AND register the deadline. Returns true
// on submit success; the IO is in flight and (if timeout_ms >= 0) the
// timer is registered. Caller drives the actual fiber yield: the JIT
// path uses actorAsyncIoYield, the interpreter does it via
// interpActorContextSwitch at the IR-dispatch boundary (it can't
// yield inside a C++ frame — see runtime_io / interpreter_actors for
// the structural reason). Both paths share this helper for the part
// that's identical between them.
static bool actorSubmitReadCancellable(RuntimeActor* actor, uint64_t opGen,
                                       int64_t sock, void* buf, size_t size,
                                       int64_t timeout_ms) {
    auto* runtime = static_cast<ActorRuntime*>(phorm_actor_runtime());
    if (!runtime) return false;
    uint64_t opId = 0;
    bool submitted = IoBackend::submitReadCancellable(
        static_cast<SocketHandle>(sock), buf, size,
        makeActorCompletion(actor, opGen,
            [](const IoResult& r) { return static_cast<int64_t>(r.bytesTransferred); }),
        nullptr, &opId);
    if (!submitted) return false;
    // Recorded with or without a deadline: a select with no idle timeout is still abandoned
    // when a message wins, and abandonInFlightRead needs the id to cancel the read.
    actor->wait.pendingIoOp = opId;
    if (timeout_ms >= 0) {
        runtime->registerReadDeadline(actor, opId, steadyNowMs() + timeout_ms);
    }
    return true;
}

void abandonInFlightRead(RuntimeActor* actor) {
    actorWaitOwnerCheck(actor, "abandoning a read");
    if (!actor->wait.pendingIoOp) {
        // Every cancellable read records its id at submit, and a failed submit stages its
        // IoComplete at once, so a read in flight with no id is a broken invariant: waiting
        // for it would park until the peer happened to send.
        throw std::runtime_error("abandonInFlightRead: a read in flight with no cancellation id");
    }
    // The deadline path has already cancelled it; a second cancel by the same id misses.
    IoBackend::cancelOp(actor->wait.pendingIoOp);
    actor->wait.enabledMask = uint32_t(WaitSet::Bits::IoComplete);
}

bool readAbortedUnasked(uint32_t ready, int64_t readResult) {
#ifdef _WIN32
    const int64_t aborted = -static_cast<int64_t>(ERROR_OPERATION_ABORTED);
#else
    const int64_t aborted = -static_cast<int64_t>(ECANCELED);
#endif
    const uint32_t askers = uint32_t(WaitSet::Bits::Message) | uint32_t(WaitSet::Bits::Timer);
    return readResult == aborted && (ready & askers) == 0;
}

int64_t decodeSettledRead(uint32_t ready, int64_t readResult, bool takesMessage) {
    if (readResult > 0) return readResult;
    if (takesMessage && (ready & uint32_t(WaitSet::Bits::Message))) return -1;
    if (ready & uint32_t(WaitSet::Bits::Timer)) return -2;
    return readResult;
}

// Clear the actor's WaitSet — called by every JIT IO resume path
// once the per-op result has been observed. Idempotent w.r.t. the
// on-park clear in actorIoSetWaiting.
void clearActorWaitSetForIo(RuntimeActor* actor) {
    actorWaitOwnerCheck(actor, "clearing an I/O wait");
    // Retire the generation token FIRST, before anything else is cleared.
    //
    // Every caller reaches here having already observed its result, so by
    // definition it wants nothing further for that op. What it may still have
    // outstanding is an abort: both cancellation sites (the Message branch of
    // select_read, and processExpiredTimers on a deadline) ask IOCP to cancel
    // a read that is still in flight, and the resulting
    // ERROR_OPERATION_ABORTED completion lands at an arbitrary later moment.
    // actorIoCallback drops such a completion only once ioGeneration stops
    // matching the token the op carries -- so until the retire lands it is
    // still free to write ioResult and OR IoComplete into readyMask.
    //
    // Clearing before retiring therefore leaves a window in which the abort
    // lands on an already-cleared WaitSet and just stays there. The actor's
    // NEXT wait then resumes instantly on IoComplete alone, carrying
    // ioResult = -995, and returns that as a byte count -- a
    // SelectResult::Error on a socket that is perfectly healthy.
    //
    // Publishing the Timer bit before cancelling (processExpiredTimers) does
    // not cover this. That orders the two bits WITHIN one wait cycle; this
    // window delivers the abort into the cycle AFTER the one that cancelled,
    // where no Timer bit survives to explain it.
    //
    // Doing it here rather than at the call sites is deliberate: folded in, the
    // ordering cannot be got wrong by a caller (phorm_io_read_tmo's read, for
    // one, is ALWAYS cancelled on timeout).
    //
    // Draw a FRESH token rather than incrementing: an increment can land on a
    // value some other in-flight op is carrying, which is the whole reason
    // these tokens come from one global counter.
    // Serialize against actorIoCallback by taking the SAME shard lock it runs
    // under (actors_.visit holds it for the whole callback). Ordering the
    // retire before the clear is not sufficient on its own: the gen-guard is a
    // check-then-act, so a completion that had already passed the guard would
    // still go on to write ioResult and OR IoComplete into a WaitSet we had
    // since cleared, handing the actor's NEXT wait a stale -995 to read as a
    // byte count.
    //
    // With both sides under the shard lock the hole closes, because the guard
    // itself is inside the lock: a callback that blocks here re-reads the
    // retired generation when it acquires and discards, and one that got in
    // first completes its write before the clear wipes it. Lock order is shard
    // -> (run queue, via notifyActor); this path takes the shard lock and does
    // nothing but plain stores, so it introduces no cycle.
    auto doClear = [](RuntimeActor* a) {
        a->wait.ioGeneration.store(nextIoGenerationToken(), std::memory_order_release);
        a->wait.reset();
    };
    auto* runtime = static_cast<ActorRuntime*>(phorm_actor_runtime());
    if (runtime) {
        // The actor clears its own WaitSet, so it is alive and its id is safe to read.
        ioStatCount(IoStat::ActorsVisit);
        runtime->actors_.visit(actor->id, [&](std::unique_ptr<RuntimeActor>&) { doClear(actor); });
    } else {
        // No runtime (teardown, or a non-actor caller): nothing can be racing
        // the WaitSet, so clear directly rather than skip the clear entirely.
        doClear(actor);
    }
}

// JIT-path wrapper for plain (no-deadline) IO ops: setWaiting + submit
// + (failure → stage error) + fiber yield + return I/O result + clear
// WaitSet, so the per-op fns are just "pick a submit and label".
// `submit` is a callable that takes the runtime actor + the per-op
// generation token (captured by the completion callback for staleness
// validation) and returns true on submit success.
//
// Note: phorm_io_read_tmo does NOT use this wrapper — it needs to
// inspect the Timer bit in readyMask BEFORE clearing, to distinguish
// a real completion from a timer-cancelled one.
//
// `kind` is the op's actor-io-stats counter (ActorRead / ActorWrite / ActorAccept), IoStat::Count
// for one the stats do not count (connect).
template <typename Submit>
static int64_t actorJitIoOp(ActorState* state, const char* op, IoStat kind, Submit submit) {
    actorEntryCheck(state, op);
    RuntimeActor* actor = state->runtimeActor;
    const bool stats = kind != IoStat::Count && ioStatsOn();
    if (stats) {
        ioStatAdd(kind, 1);
        actor->ioStamp = IoOpStamp{};
        actor->ioStamp.tArm = ioStatNow();
        actor->ioStamp.submitThread = ioStatThread();
        actor->ioStamp.write = kind == IoStat::ActorWrite;
    }
    uint64_t opGen = actorIoSetWaiting(actor);
    if (!submit(actor, opGen)) {
        stageIoSubmitFailure(state, actor, op);
    }
    if (stats) actor->ioStamp.tSubmitted = ioStatNow();
    int64_t result = actorAsyncIoYield(state, op);
    if (stats && kind != IoStat::ActorAccept) ioStatOpResumed(actor->ioStamp);
    clearActorWaitSetForIo(actor);
    return result;
}

// recv / send with MSG_DONTWAIT, not read / write on an O_NONBLOCK fd: a socket from the sync
// accept or connect is blocking and can reach an actor, and O_NONBLOCK cannot be flipped (the
// sync waits branch on it, and TLS reads the fd itself). ENOTSOCK lands in "failed": not eligible.
bool actorTryIoNow(int64_t sock, const void* buf, size_t size, bool write, int64_t* result) {
#ifdef _WIN32
    (void)sock;
    (void)buf;
    (void)size;
    (void)write;
    (void)result;
    return false;
#else
    const int fd = static_cast<int>(sock);
    ssize_t n;
    do {
        // A read's buffer is the caller's writable one; the parameter is const for the write.
        n = write ? ::send(fd, buf, size, MSG_DONTWAIT) : ::recv(fd, const_cast<void*>(buf), size, MSG_DONTWAIT);
    } while (n < 0 && errno == EINTR);
    if (n < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK) ioStatCount(IoStat::TryWouldBlock);
        return false;
    }
    ioStatCount(write ? IoStat::WriteInline : IoStat::ReadInline);
    phorm_actor_bump_reductions(actorReductionBudget() / 100);
    phorm_actor_bump_bytes(static_cast<size_t>(n));
    *result = n;
    return true;
#endif
}

// actor-io-stats=2: would this read / write have completed without waiting? A syscall each, so
// only at level 2, out of a timing run. Linux only: the question is the epoll backend's.
static void probeReadiness(int64_t sock, bool write) {
    if (ioStatsLevel() < 2) return;
#ifndef _WIN32
    const int fd = static_cast<int>(sock);
    if (write) {
        pollfd p{fd, POLLOUT, 0};
        const bool ready = ::poll(&p, 1, 0) == 1 && (p.revents & POLLOUT);
        ioStatAdd(ready ? IoStat::ProbeWriteReady : IoStat::ProbeWriteFull, 1);
    } else {
        char c;
        const bool ready = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT) > 0;
        ioStatAdd(ready ? IoStat::ProbeReadReady : IoStat::ProbeReadEmpty, 1);
    }
#else
    (void)sock;
    (void)write;
#endif
}

extern "C" int64_t phorm_connect(const char* host, int port) {
    IoBackend::ensureInitialized();
    ActorState* state = g_currentActorState;
    if (state && !state->interpState) {
        // JIT actor context: async connect + yield. Create the client
        // socket up-front so the success extractor in actorSubmitConnect
        // can return it (IoResult itself doesn't carry the socket).
        auto clientSock = IoBackend::createSocket();
        if (clientSock == INVALID_SOCKET_HANDLE) return -static_cast<int64_t>(IoBackend::getLastError());
        return actorJitIoOp(state, "connect", IoStat::Count, [&](RuntimeActor* a, uint64_t g) {
            bool ok = actorSubmitConnect(a, g, clientSock, host, port);
            if (!ok) IoBackend::closeSocket(clientSock);
            return ok;
        });
    }
    auto sock = IoBackend::syncConnect(host, static_cast<uint16_t>(port));
    if (sock == INVALID_SOCKET_HANDLE) return -static_cast<int64_t>(IoBackend::getLastError());
    return static_cast<int64_t>(sock);
}

extern "C" int64_t phorm_accept(int64_t sock) {
    ActorState* state = g_currentActorState;
    if (state && !state->interpState) {
        actorTrace("JIT_ACCEPT actor %p sock=%lld", state->runtimeActor, (long long)sock);
        return actorJitIoOp(state, "accept", IoStat::ActorAccept, [sock](RuntimeActor* a, uint64_t g) {
            return actorSubmitAccept(a, g, sock);
        });
    }
    auto client = IoBackend::syncAccept(static_cast<SocketHandle>(sock));
    if (client == INVALID_SOCKET_HANDLE) return -static_cast<int64_t>(IoBackend::getLastError());
    return static_cast<int64_t>(client);
}

extern "C" int32_t phorm_io_read(int64_t sock, void* buf, size_t size) {
    ActorState* state = g_currentActorState;
    if (state && !state->interpState) {
        actorTrace("JIT_READ actor %p sock=%lld size=%llu", state->runtimeActor,
                   (long long)sock, (unsigned long long)size);
        int64_t now = 0;
        if (actorTryIoNow(sock, buf, size, /*write=*/false, &now)) return static_cast<int32_t>(now);
        probeReadiness(sock, /*write=*/false);
        return static_cast<int32_t>(actorJitIoOp(state, "read", IoStat::ActorRead, [sock, buf, size](RuntimeActor* a, uint64_t g) {
            return actorSubmitRead(a, g, sock, buf, size);
        }));
    }
    // Bytes, or the error negated: phorm_io_read's own encoding.
    return static_cast<int32_t>(IoBackend::syncRead(static_cast<SocketHandle>(sock), buf, size));
}

// io_read with deadline. Same shape as phorm_io_read but additionally
// adds a Timer bit to the actor's WaitSet. Returns:
//   >= 0 → bytes read (a deadline that raced a read holding bytes loses to them).
//   -1   → submit failure (sentinel matching phorm_io_read's error path).
//   -2   → the deadline fired first: processExpiredTimers cancelled the
//          in-flight read, and its completion came back aborted (waited for,
//          see abandonInFlightRead). Caller surfaces this as
//          SocketRW::timeout in the Phorm-side wrapper.
// Negative values other than -1/-2 carry the underlying socket errno
// (the regular phorm_io_read encoding).
extern "C" int32_t phorm_io_read_tmo(int64_t sock, void* buf, size_t size, int64_t timeout_ms) {
    // A negative timeout means "no deadline" — plain blocking read, on
    // every path (matches the io.phorm wrapper's documented contract).
    if (timeout_ms < 0) {
        return phorm_io_read(sock, buf, size);
    }
    ActorState* state = g_currentActorState;
    // No actor scheduler to register a deadline with (synchronous caller
    // or interpreter): honor the timeout at the syscall level by poll()ing
    // the fd first, so synchronous clients (e.g. the WebSocket client's
    // keepalive) get a real timeout, surfaced as -2 just like the actor path.
    if (!state || state->interpState) {
#ifdef _WIN32
        WSAPOLLFD pfd;
        pfd.fd = static_cast<SOCKET>(sock);
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = WSAPoll(&pfd, 1, static_cast<INT>(timeout_ms));
        if (pr < 0) { return -static_cast<int32_t>(WSAGetLastError()); }
#else
        struct pollfd pfd;
        pfd.fd = static_cast<int>(sock);
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = ::poll(&pfd, 1, static_cast<int>(timeout_ms));
        if (pr < 0) { return -static_cast<int32_t>(errno); }
#endif
        if (pr == 0) { return -2; }            // deadline expired with no data
        // Readable (or EOF / error — phorm_io_read's recv reports it).
        return phorm_io_read(sock, buf, size);
    }

    actorTrace("JIT_READ_TMO actor %p sock=%lld size=%llu timeout=%lld",
               state->runtimeActor, (long long)sock,
               (unsigned long long)size, (long long)timeout_ms);

    // Inline actorJitIoOp's submit+yield steps so we can probe the
    // Timer bit BEFORE clearing the WaitSet. The plain-op wrapper
    // would clear unconditionally, losing the timer signal.
    actorEntryCheck(state, "io_read_tmo");
    RuntimeActor* actor = state->runtimeActor;
    // Bytes already there beat the deadline: read them without arming anything.
    if (int64_t now = 0; actorTryIoNow(sock, buf, size, /*write=*/false, &now)) return static_cast<int32_t>(now);
    // A loop over `state` and `actor`, never a call of this function: phorm_actor_select_read says
    // why (a thread_local read again after the actor has moved threads).
    for (;;) {
    uint64_t opGen = actorIoSetWaiting(actor);
    if (!actorSubmitReadCancellable(actor, opGen, sock, buf, size, timeout_ms)) {
        stageIoSubmitFailure(state, actor, "read_tmo");
    }
    actorAsyncIoYield(state, "read_tmo");
    uint32_t mask = actor->wait.readyMask.load(std::memory_order_acquire);
    if (!(mask & uint32_t(WaitSet::Bits::IoComplete))) {
        // The deadline won while the read is in flight: wait for the read, which may hold bytes.
        abandonInFlightRead(actor);
        actorAsyncIoYield(state, "read_tmo abandoned");
        mask = actor->wait.readyMask.load(std::memory_order_acquire);
    }
    // After the mask that shows IoComplete, as in phorm_actor_select_read.
    const int64_t raw = actor->wait.ioResult;
    if (readAbortedUnasked(mask, raw)) {
        // An abort nothing asked for (readAbortedUnasked): read again. The deadline starts over,
        // which can only lengthen a wait that this rare event interrupted.
        actorTrace("JIT_READ_TMO unasked abort of op %llu: reading again", (unsigned long long)actor->wait.pendingIoOp);
        clearActorWaitSetForIo(actor);
        continue;
    }
    const int32_t ret = static_cast<int32_t>(decodeSettledRead(mask, raw, false));
    clearActorWaitSetForIo(actor);
    return ret;
    }
}

// ---------------------------------------------------------------------------
// Caller-issued I/O parking
// ---------------------------------------------------------------------------
//
// THE RUNTIME DOES NOT KNOW WHAT THE I/O IS. A library opens its own handle,
// issues its own overlapped call (Windows) or its own read (Linux), and uses
// these three only to wait without blocking a worker. Directory watching, pipe
// reads and device ioctls are all the same three calls here, which is what
// keeps ReadDirectoryChangesW in fs.phorm where it belongs.
//
// Attach this actor as the waiter for `token` and register any deadline.
// Shared by the JIT entry below and the interpreter's intercept, which differ
// only in how they yield -- the interpreter cannot suspend inside a C++ frame,
// so it returns to the IR dispatch boundary to do it. Duplicating the claim
// logic across the two is how they would drift.
//
//   2 = already complete; *outResult holds it and there is nothing to wait for
//   1 = attached; the caller should park
//   0 = failed
static int32_t parkAttach(RuntimeActor* actor, uint64_t opGen, int64_t token,
                          int64_t timeout_ms, int64_t* outResult) {
    auto* runtime = static_cast<ActorRuntime*>(phorm_actor_runtime());
    if (!runtime) return 0;
    uint64_t opId = 0;
    auto completion = makeActorCompletion(actor, opGen,
        [](const IoResult& r) { return static_cast<int64_t>(r.bytesTransferred); });

#ifdef _WIN32
    // Claim-or-collect, ATOMICALLY. The caller issued its own I/O before
    // reaching here, so it may already have finished; testing first and
    // attaching after leaves the window where a fast completion lands in
    // between and the actor then parks on something that will never fire again.
    int claim = IoBackend::claimExternal(reinterpret_cast<void*>(token),
                                         completion, outResult, &opId);
    if (claim != 1) return static_cast<int32_t>(claim);   // 2 = collected, 0 = unknown
#else
    // No claim-or-collect here: epoll readiness is not a completion, so there is
    // nothing that can already be done by the time we attach and this path never
    // returns 2. `outResult` therefore has no use on Linux -- named as unused
    // rather than left to trip -Wunused-parameter, which is an error under the
    // Linux build's -Werror.
    (void)outResult;
    if (!IoBackend::submitReady(token, completion, nullptr, &opId)) return 0;
#endif

    if (timeout_ms >= 0) {
        runtime->registerReadDeadline(actor, opId, steadyNowMs() + timeout_ms);
    }
    return 1;
}

// Interpreter-path submit for _io_park_wait, mirroring
// phorm_actor_submit_read_tmo. Same three-way return as parkAttach; on 2 the
// result is staged in the WaitSet the way a completion would have left it, so
// the intercept's resume path reads it without a special case.
extern "C" int32_t phorm_actor_submit_park(int64_t token, int64_t timeout_ms,
                                           int64_t actorPtr) {
    auto* actor = reinterpret_cast<RuntimeActor*>(actorPtr);
    actorTrace("IO_SUBMIT park actor %p token=%lld tmo=%lld", actor,
               (long long)token, (long long)timeout_ms);
    uint64_t opGen = actorIoSetWaiting(actor);
    int64_t already = 0;
    int32_t st = parkAttach(actor, opGen, token, timeout_ms, &already);
    if (st == 2) {
        actor->wait.ioResult = already;
        actor->wait.readyMask.fetch_or(uint32_t(WaitSet::Bits::IoComplete),
                                       std::memory_order_release);
        return 2;
    }
    if (st == 0) {
        int err = IoBackend::getLastError();
        if (err == 0) err = 1;
        actor->wait.ioResult = -static_cast<int64_t>(err);
        actor->wait.readyMask.fetch_or(uint32_t(WaitSet::Bits::IoComplete),
                                       std::memory_order_release);
        return 0;
    }
    return 1;
}

// After a timeout: the deadline cancelled the in-flight I/O and its aborted
// completion is still to come. Drop it, or the token's NEXT waiter collects
// that abort as though it were its own result. Exposed as a runtime function
// so the interpreter's intercept does not need IoBackend directly.
extern "C" void phorm_io_park_discard(int64_t token) {
#ifdef _WIN32
    IoBackend::discardExternalCompletion(reinterpret_cast<void*>(token));
#else
    (void)token;
#endif
}

// Obtain a wait token for `handle`. Windows: an OVERLAPPED bound to the
// completion port, to be passed to the caller's own Win32 call. Linux: the fd
// itself -- there is nothing to prepare, because the caller reads only after
// being told the fd is readable. Returns 0 on failure.
extern "C" int64_t phorm_io_park_prepare(int64_t handle) {
#ifdef _WIN32
    return reinterpret_cast<int64_t>(IoBackend::prepareExternal(handle));
#else
    return handle;
#endif
}

// Cancel the read in flight against `token`, waking whoever is parked on it NOW rather
// than at their deadline. Returns 1 if a cancellation was issued, 0 on a clean miss.
//
// CALLED BY A DIFFERENT FIBER FROM THE ONE PARKED, which is the whole point: a parked
// actor cannot poll a flag, because it is parked. Cooperative cancellation works for a
// callee that loops; it cannot interrupt a blocking wait, and the only thing that can is
// making the I/O complete.
//
// The woken read reports ZERO BYTES, indistinguishable from end of file at this layer --
// deliberately, because the kernel does not distinguish them either. A caller that needs
// to tell the two apart raises its own flag before cancelling and checks it after.
extern "C" int32_t phorm_io_park_cancel(int64_t token) {
    if (!token) return 0;
    return IoBackend::cancelExternal(token) ? 1 : 0;
}

// See the header. The socket counterpart of phorm_io_park_cancel, for a read the
// runtime submitted itself (io_read, and the TLS reads under it), which hands its
// caller no token.
extern "C" int32_t phorm_io_cancel_socket(int64_t sock) {
    return IoBackend::cancelSocketIo(sock) ? 1 : 0;
}

// Release a token from phorm_io_park_prepare. No I/O may be in flight against
// it; cancel and let the completion drain first.
extern "C" void phorm_io_park_release(int64_t token) {
#ifdef _WIN32
    IoBackend::releaseExternal(reinterpret_cast<void*>(token));
#else
    (void)token;
#endif
}

// Park the calling actor until the token's I/O completes (Windows) or its fd
// becomes readable (Linux). Return encoding matches phorm_io_read_tmo so the
// Phorm wrappers read alike:
//   >= 0  Windows: bytes transferred. Linux: 0, meaning "readable now" -- the
//         caller does its own read next, and 0 here is NOT end-of-file.
//   -2    deadline expired
//   kIoParkNotAnActor  called outside an actor
//   other negative  -(OS error) of a failed submit or completion; -1 when the OS
//         reported none
//
// OUTSIDE AN ACTOR this reports kIoParkNotAnActor rather than pretending: there is
// no worker to free and no scheduler to hold a deadline. Callers with no scheduler
// poll instead, which is what the non-parking path exists for. It has its own code
// because it is a usage mistake, not an I/O failure: sharing -1 with a failed
// submit would make a watch whose directory was deleted report "requires an actor".
extern "C" int32_t phorm_io_park_wait(int64_t token, int64_t timeout_ms) {
    ActorState* state = g_currentActorState;
    if (!state || state->interpState) {
        return kIoParkNotAnActor;
    }
    actorTrace("JIT_PARK_WAIT actor %p token=%lld tmo=%lld",
               state->runtimeActor, (long long)token, (long long)timeout_ms);
    actorEntryCheck(state, "park_wait");

    RuntimeActor* actor = state->runtimeActor;
    uint64_t opGen = actorIoSetWaiting(actor);
    int64_t already = 0;
    int32_t st = parkAttach(actor, opGen, token, timeout_ms, &already);
    if (st == 2) {
        // Finished before we got here. Not an error and not a park.
        clearActorWaitSetForIo(actor);
        return static_cast<int32_t>(already);
    }
    if (st == 0) {
        stageIoSubmitFailure(state, actor, "park_wait");
    }

    int64_t raw = actorAsyncIoYield(state, "park_wait");

    // Timer BEFORE the clear, as in phorm_io_read_tmo: clearing first would
    // make a timed-out wait indistinguishable from one that completed empty.
    uint32_t mask = actor->wait.readyMask.load(std::memory_order_acquire);
    const bool timedOut = (mask & uint32_t(WaitSet::Bits::Timer)) != 0;
    if (timedOut) { phorm_io_park_discard(token); }
    int32_t ret = timedOut ? int32_t(-2) : static_cast<int32_t>(raw);
    clearActorWaitSetForIo(actor);
    return ret;
}

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4297)  // throw in extern "C" -- intentional invariant violation
#endif
// phorm_actor_select_read — wait on any of: bytes arriving on `sock`,
// a message in the actor's mailbox, or `idle_ms` elapsing. The first
// of these three to fire wins; the result encodes which one, with
// any read bytes delivered into `buf`.
//
// Encoding (int32 return):
//    > 0  bytes read into buf (Bytes variant)
//    = 0  EOF / connection closed (still Bytes-like; Phorm wrapper
//         maps this to a Closed variant)
//    = -1 a mailbox message arrived (Message variant). Caller's next
//         step is `receive()`. Any pending IO was cancelled.
//    = -2 idle deadline expired (Timeout variant). Any pending IO was
//         cancelled by the timer's processExpiredTimers path.
//    < -2 (-errno) — IO error
//
// Priority on simultaneous readiness: IoComplete > Message > Timer.
// IoComplete first means we never drop bytes the kernel already
// transferred. If both IoComplete and Timer fired (timer cancelled
// the read mid-flight), Timer wins because the read was aborted —
// the cancellation completion's byte count is meaningless.
//
// Eager mailbox probe: before submitting any IO, check the mailbox
// under lock. If non-empty, return Message immediately without
// touching IoBackend — saves a submit/cancel churn cycle on the
// common "user actor handles a backlog of broadcasts" path.
//
// idle_ms < 0 disables the timer (Message + IoComplete only).
//
// Both select submit paths (this one and the interpreter's
// phorm_actor_submit_select_read) RE-PROBE the mailbox after arming. The eager
// probe ran BEFORE actorIoSetWaiting, and that call does `readyMask.store(0)`,
// so a send landing in between records its Message bit into readyMask and then
// has it wiped by the arm. Nothing sets Message again (the send is long done),
// so the actor would sleep on the idle deadline and select would return Timeout
// with the message sitting in the mailbox. Re-probing after the read is in
// flight is what makes it safe: notifying Message with the read submitted is
// the ordinary mailbox-arrived-first case, and both resume paths cancel the
// in-flight read on that branch. It can only ever ADD a wakeup.
static void reprobeMailboxAfterSelectArm(RuntimeActor* actor) {
    std::lock_guard<std::mutex> lock(actor->mailboxMutex);
    if (!actor->mailbox.empty()) {
        actorTrace("SELECT_READ post-arm probe HIT, notifying Message (mailbox-len=%zu)",
                   actor->mailbox.size());
        if (auto* rt = static_cast<ActorRuntime*>(phorm_actor_runtime()))
            rt->notifyActor(actor, WaitSet::Bits::Message);
    }
}

extern "C" int32_t phorm_actor_select_read(int64_t sock, void* buf, size_t size,
                                            int64_t idle_ms) {
    ActorState* state = g_currentActorState;
    if (!state || state->interpState) {
        actorTrace("SELECT_READ degenerate (non-actor or interp) sock=%lld",
                   (long long)sock);
        // Non-actor context (or interpreter, which intercepts the CALL
        // at IR dispatch — see interpreter_actors.cpp). Degenerate:
        // plain blocking read. We intentionally don't try to honor the
        // mailbox/timer semantics outside an actor — there's no
        // mailbox and no scheduler timer wheel to register against.
        return phorm_io_read(sock, buf, size);
    }

    actorEntryCheck(state, "io_select");
    RuntimeActor* actor = state->runtimeActor;
    actorTrace("SELECT_READ enter actor %p sock=%lld size=%llu idle=%lld",
               actor, (long long)sock, (unsigned long long)size, (long long)idle_ms);

    // One pass per read; a pass ends in a return, or goes round again after an abort nothing asked
    // for (readAbortedUnasked). A loop over `state` and `actor`, NEVER a call of this function:
    // `g_currentActorState` is a thread_local, the actor may resume on another thread after a
    // yield, and the compiler turns a self-call into a jump that keeps the FIRST thread's
    // thread-local block. A retry written as a call read whichever actor that thread ran by then,
    // and parked and switched out through that actor's state: an actor run on two workers.
    for (;;) {
    // Eager mailbox probe. mailboxMutex serialises with send(); if the
    // mailbox is non-empty here, send() either already pushed or hasn't
    // pushed yet — either way returning Message is correct (caller
    // will receive() and consume; the next select call sees an empty
    // mailbox and parks normally).
    {
        std::lock_guard<std::mutex> lock(actor->mailboxMutex);
        if (!actor->mailbox.empty()) {
            actorTrace("SELECT_READ eager-probe HIT, return Message (mailbox-len=%zu)",
                       actor->mailbox.size());
            return -1;
        }
    }
    // Bytes already there: IoComplete outranks the timer, and the mailbox was just found empty.
    if (int64_t now = 0; actorTryIoNow(sock, buf, size, /*write=*/false, &now)) return static_cast<int32_t>(now);

    // Perturb window 1: probe said empty, we have not parked yet. A send or an
    // inbound byte landing in here is the "just missed it" case.
    racePerturbYield();

    // Park on Message + IoComplete (+ Timer if idle_ms>=0). The submit
    // helper bumps ioGeneration and writes the IoComplete-only setup;
    // we OR Message in afterward. The ordering matters: a concurrent
    // send between actorIoSetWaiting and the OR-Message-in is benign,
    // because the worker's post-yield probe checks readyMask & enabled
    // (with the final enabled mask) and self-wakes if anything fired.
    uint64_t opGen = actorIoSetWaiting(actor);
    // Perturb window 2: THE window the comment above describes -- waiting is
    // published but Message is not yet enabled. Claimed benign because the
    // worker's post-yield probe re-checks against the final mask; this widens
    // it so that claim is tested rather than asserted.
    racePerturbYield();
    actor->wait.enabledMask |= uint32_t(WaitSet::Bits::Message);
    actorTrace("SELECT_READ submit actor %p opGen=%u enabled=0x%x",
               actor, opGen, actor->wait.enabledMask);

    // Perturb window 3: enabled mask is final but the read is not submitted,
    // so a completion for a PRIOR cancelled op has room to be mismatched to
    // this generation.
    racePerturbYield();

    if (!actorSubmitReadCancellable(actor, opGen, sock, buf, size, idle_ms)) {
        actorTrace("SELECT_READ submit FAILED, staging error");
        // Submit failed synchronously — no callback will fire. Stage
        // an IoComplete with the error and return after the yield.
        stageIoSubmitFailure(state, actor, "select_read");
    }

    reprobeMailboxAfterSelectArm(actor);

    actorAsyncIoYield(state, "select_read");
    uint32_t mask = actor->wait.readyMask.load(std::memory_order_acquire);
    actorTrace("SELECT_READ resume mask=0x%x", mask);
    if (!(mask & uint32_t(WaitSet::Bits::IoComplete))) {
        // A message or the deadline won while the read is in flight: wait for the read, which
        // may hold bytes (abandonInFlightRead says why they cannot be dropped).
        actorTrace("SELECT_READ abandon pendingIoOp=%llu", (unsigned long long)actor->wait.pendingIoOp);
        abandonInFlightRead(actor);
        actorAsyncIoYield(state, "select_read abandoned");
        mask = actor->wait.readyMask.load(std::memory_order_acquire);
    }
    // The result only now: the read writes it before publishing IoComplete, so it is valid only
    // once a mask showing the bit has been read. Taken at the wake, before that, a read landing
    // between the wake and the mask load would be decoded from the empty result it replaced.
    const int64_t raw = actor->wait.ioResult;
    if (readAbortedUnasked(mask, raw)) {
        // Nothing asked for this abort (readAbortedUnasked says where it comes from) and it took
        // nothing: select again.
        actorTrace("SELECT_READ unasked abort of op %llu: selecting again", (unsigned long long)actor->wait.pendingIoOp);
        clearActorWaitSetForIo(actor);
        continue;
    }
    const int32_t ret = static_cast<int32_t>(decodeSettledRead(mask, raw, true));
    actorTrace("SELECT_READ decode=%d mask=0x%x raw=%lld", ret, mask, (long long)raw);
    // A negative result that no message or deadline explains is a status out of the read
    // itself: a real socket error. Announce it.
    if (ret < -2) {
        std::fprintf(stderr,
            "[select-diag] read error with no message or deadline: raw=%lld (idle_ms=%lld, mask=0x%x)\n",
            (long long)raw, (long long)idle_ms, mask);
        std::fflush(stderr);
    }

    // The read has completed, so nothing of this wait is still in flight to land on the next.
    clearActorWaitSetForIo(actor);
    actorTrace("SELECT_READ return %d", ret);
    return ret;
    }
}

#ifdef _MSC_VER
#pragma warning(pop)
#endif

extern "C" int32_t phorm_io_write(int64_t sock, const void* buf, size_t size) {
    ActorState* state = g_currentActorState;
    if (state && !state->interpState) {
        actorTrace("JIT_WRITE actor %p sock=%lld size=%llu", state->runtimeActor,
                   (long long)sock, (unsigned long long)size);
        int64_t now = 0;
        if (actorTryIoNow(sock, buf, size, /*write=*/true, &now)) return static_cast<int32_t>(now);
        probeReadiness(sock, /*write=*/true);
        return static_cast<int32_t>(actorJitIoOp(state, "write", IoStat::ActorWrite, [sock, buf, size](RuntimeActor* a, uint64_t g) {
            return actorSubmitWrite(a, g, sock, buf, size);
        }));
    }
    // Bytes, or the error negated: phorm_io_write's own encoding.
    return static_cast<int32_t>(IoBackend::syncWrite(static_cast<SocketHandle>(sock), buf, size));
}

extern "C" void phorm_close_socket(int64_t sock) {
    if (sock >= 0) IoBackend::closeSocket(static_cast<SocketHandle>(sock));
}

extern "C" void phorm_shutdown_socket(int64_t sock, int how) {
    // how: 0=SD_RECEIVE, 1=SD_SEND, 2=SD_BOTH
    if (sock < 0) return;
#ifdef _WIN32
    shutdown(static_cast<SOCKET>(sock), how);
#else
    ::shutdown(static_cast<int>(sock), how);
#endif
}

extern "C" int32_t phorm_setsockopt(int64_t sock, int level, int optname, uint8_t* optval, int optlen) {
    if (sock < 0) return -1;
#ifdef _WIN32
    return setsockopt(static_cast<SOCKET>(sock), level, optname,
                      reinterpret_cast<const char*>(optval), optlen);
#else
    return setsockopt(static_cast<int>(sock), level, optname,
                      reinterpret_cast<const void*>(optval), static_cast<socklen_t>(optlen));
#endif
}

// ============================================================================
// Async I/O
// ============================================================================

extern "C" int32_t phorm_io_accept_async(int64_t sock) {
    if (sock < 0) return 0;
    return IoBackend::submitAccept(static_cast<SocketHandle>(sock), nullptr, nullptr) ? 1 : 0;
}

extern "C" int32_t phorm_io_read_async(int64_t sock, void* buf, size_t size) {
    if (!buf || sock < 0) return 0;
    return IoBackend::submitRead(static_cast<SocketHandle>(sock), buf, size, nullptr, nullptr) ? 1 : 0;
}

extern "C" int32_t phorm_io_write_async(int64_t sock, const void* buf, size_t size) {
    if (!buf || sock < 0) return 0;
    return IoBackend::submitWrite(static_cast<SocketHandle>(sock), buf, size, nullptr, nullptr) ? 1 : 0;
}

// ============================================================================
// Async I/O Poll
// ============================================================================

// Thread-local poll results buffer
static thread_local std::vector<IoCompletion> s_pollResults;

extern "C" size_t phorm_io_poll_start(int timeoutMs) {
    s_pollResults.clear();
    IoBackend::poll(s_pollResults, timeoutMs);
    return s_pollResults.size();
}

extern "C" uint8_t phorm_io_poll_tag(size_t index) {
    if (index >= s_pollResults.size()) return 0;
    auto& comp = s_pollResults[index];
    // Tag mapping matches IoCompletion enum variants:
    // Accept=0, AcceptError=1, Read=2, ReadError=3, Write=4, WriteError=5,
    // Connect=6, ConnectError=7, Close=8
    switch (comp.type) {
        case IoOpType::ACCEPT:  return comp.result.success ? IO_TAG_ACCEPT : IO_TAG_ACCEPT_ERROR;
        case IoOpType::READ:
            return (comp.result.success && comp.result.bytesTransferred > 0) ? IO_TAG_READ : IO_TAG_READ_ERROR;
        case IoOpType::WRITE:   return comp.result.success ? IO_TAG_WRITE : IO_TAG_WRITE_ERROR;
        case IoOpType::CONNECT: return comp.result.success ? IO_TAG_CONNECT : IO_TAG_CONNECT_ERROR;
        case IoOpType::CLOSE:   return IO_TAG_CLOSE;
        default: return 0;
    }
}

extern "C" int64_t phorm_io_poll_socket(size_t index) {
    if (index >= s_pollResults.size()) return 0;
    auto& comp = s_pollResults[index];
    if (comp.type == IoOpType::ACCEPT && comp.result.success) {
        return static_cast<int64_t>(comp.result.acceptedSocket);
    }
    return static_cast<int64_t>(comp.result.socket);
}

extern "C" int32_t phorm_io_poll_bytes(size_t index) {
    if (index >= s_pollResults.size()) return 0;
    return static_cast<int32_t>(s_pollResults[index].result.bytesTransferred);
}

// ============================================================================
// Actor Async I/O Submission (used by interpreter actor interception)
// ============================================================================
// These submit async I/O and set up a completion callback that stores the
// result in ActorState and reschedules the actor. The caller (runActorFromRuntime)
// is responsible for suspending the actor after a successful submit.

// Interpreter-path helper: set up the actor's WaitSet for an IO op,
// invoke the submit function with the freshly-bumped opGen, and stage
// a failure if submit returns false. Returns 1 on submit success, 0
// on synchronous failure (the failure is pre-staged in the WaitSet so
// the interpreter's resume probe sees IoComplete + negative ioResult).
template <typename Submit>
static int32_t interpSubmitIo(RuntimeActor* actor, const char* op, Submit submit) {
    uint64_t opGen = actorIoSetWaiting(actor);
    if (!submit(actor, opGen)) {
        // Stage as a completion so the interpreter's resume probe
        // surfaces the error without an unnecessary yield round-trip.
        int err = IoBackend::getLastError();
        if (err == 0) err = 1;
        actor->wait.ioResult = -static_cast<int64_t>(err);
        actor->wait.readyMask.fetch_or(uint32_t(WaitSet::Bits::IoComplete),
                                        std::memory_order_release);
        actorTrace("IO_SUBMIT_FAIL actor %p op=%s err=%d", actor, op, err);
        return 0;
    }
    return 1;
}

extern "C" int32_t phorm_actor_submit_accept(int64_t sock, int64_t actorPtr) {
    auto* actor = reinterpret_cast<RuntimeActor*>(actorPtr);
    actorTrace("IO_SUBMIT accept actor %p sock=%lld", actor, (long long)sock);
    return interpSubmitIo(actor, "accept", [sock](RuntimeActor* a, uint64_t g) {
        return actorSubmitAccept(a, g, sock);
    });
}

extern "C" int32_t phorm_actor_submit_read(int64_t sock, void* buf, size_t size, int64_t actorPtr) {
    auto* actor = reinterpret_cast<RuntimeActor*>(actorPtr);
    actorTrace("IO_SUBMIT read actor %p sock=%lld size=%llu", actor,
               (long long)sock, (unsigned long long)size);
    return interpSubmitIo(actor, "read", [sock, buf, size](RuntimeActor* a, uint64_t g) {
        return actorSubmitRead(a, g, sock, buf, size);
    });
}

// Submit a cancellable read AND register the deadline. Used by the
// interpreter's actor-IO interception path for io_read_tmo (the JIT
// path uses phorm_io_read_tmo, which is a thin wrapper over
// actorIoSetWaiting + actorSubmitReadCancellable).
extern "C" int32_t phorm_actor_submit_read_tmo(int64_t sock, void* buf, size_t size,
                                                int64_t timeout_ms, int64_t actorPtr) {
    auto* actor = reinterpret_cast<RuntimeActor*>(actorPtr);
    actorTrace("IO_SUBMIT read_tmo actor %p sock=%lld size=%llu tmo=%lld",
               actor, (long long)sock, (unsigned long long)size, (long long)timeout_ms);
    return interpSubmitIo(actor, "read_tmo", [sock, buf, size, timeout_ms](RuntimeActor* a, uint64_t g) {
        return actorSubmitReadCancellable(a, g, sock, buf, size, timeout_ms);
    });
}

// Submit-side helper for the interpreter's select primitive
// interception. Eagerly probes the mailbox; if a message is already
// pending, returns 2 to signal "no IO submitted, return Message
// immediately". Otherwise sets up WaitSet for Message+IoComplete
// (Timer added by registerReadDeadline if idle_ms>=0), submits the
// cancellable read, and returns 1 on success / 0 on submit failure
// (failure is staged in the WaitSet via interpSubmitIo).
//
// Return encoding lets the interpreter intercept dispatch on a
// single int:
//   2 = mailbox already has a message; skip yield, return Message (-1)
//   1 = IO in flight; yield and resume on any of {Message, IO, Timer}
//   0 = submit failed synchronously; stage error and return via the
//       same resume path the interpreter uses for plain IO
extern "C" int32_t phorm_actor_submit_select_read(int64_t sock, void* buf, size_t size,
                                                    int64_t idle_ms, int64_t actorPtr) {
    auto* actor = reinterpret_cast<RuntimeActor*>(actorPtr);
    actorTrace("IO_SUBMIT select_read actor %p sock=%lld size=%llu idle=%lld",
               actor, (long long)sock, (unsigned long long)size, (long long)idle_ms);

    // Eager mailbox probe — same as the JIT path. Saves a submit/cancel
    // churn cycle when a backlog of messages is queued.
    {
        std::lock_guard<std::mutex> lock(actor->mailboxMutex);
        if (!actor->mailbox.empty()) {
            return 2;
        }
    }
    racePerturbYield();  // expose a send between the eager probe and the arm

    int32_t r = interpSubmitIo(actor, "select_read",
        [sock, buf, size, idle_ms](RuntimeActor* a, uint64_t g) {
            return actorSubmitReadCancellable(a, g, sock, buf, size, idle_ms);
        });
    // Layer Message onto enabledMask AFTER interpSubmitIo's setWaiting
    // (which set it to IoComplete) and the submit path's Timer OR-in.
    // A concurrent send between setWaiting and this OR is benign — the
    // worker's post-yield probe checks readyMask & final-enabledMask
    // and self-wakes if anything fired.
    actor->wait.enabledMask |= uint32_t(WaitSet::Bits::Message);
    // A send between the eager probe above and the arm lost its bit.
    if (r) reprobeMailboxAfterSelectArm(actor);
    return r;
}

extern "C" int32_t phorm_actor_submit_write(int64_t sock, const void* buf, size_t size, int64_t actorPtr) {
    auto* actor = reinterpret_cast<RuntimeActor*>(actorPtr);
    actorTrace("IO_SUBMIT write actor %p sock=%lld size=%llu", actor,
               (long long)sock, (unsigned long long)size);
    return interpSubmitIo(actor, "write", [sock, buf, size](RuntimeActor* a, uint64_t g) {
        return actorSubmitWrite(a, g, sock, buf, size);
    });
}

extern "C" int32_t phorm_actor_submit_connect(const char* host, int port, int64_t actorPtr) {
    auto* actor = reinterpret_cast<RuntimeActor*>(actorPtr);
    IoBackend::ensureInitialized();
    auto clientSock = IoBackend::createSocket();
    if (clientSock == INVALID_SOCKET_HANDLE) {
        // Pre-stage as failed-completion so the interpreter resume
        // probe surfaces the error consistently with successful
        // synchronous failures from interpSubmitIo.
        actorIoSetWaiting(actor);
        actor->wait.ioResult = -1;
        actor->wait.readyMask.fetch_or(uint32_t(WaitSet::Bits::IoComplete),
                                        std::memory_order_release);
        return 0;
    }
    return interpSubmitIo(actor, "connect", [clientSock, host, port](RuntimeActor* a, uint64_t g) {
        if (!actorSubmitConnect(a, g, clientSock, host, port)) {
            IoBackend::closeSocket(clientSock);
            return false;
        }
        return true;
    });
}

// This file's helpers, named for leak-report call sites (runtime_helpers.h).
static const RuntimeSymbol kRuntimeIoSymbols[] = {
    PHORM_RUNTIME_SYMBOL(phorm_file_open),
    PHORM_RUNTIME_SYMBOL(phorm_file_read),
    PHORM_RUNTIME_SYMBOL(phorm_stdin_read),
    PHORM_RUNTIME_SYMBOL(phorm_set_stdio_binary),
    PHORM_RUNTIME_SYMBOL(phorm_file_write),
    PHORM_RUNTIME_SYMBOL(phorm_file_close),
    PHORM_RUNTIME_SYMBOL(phorm_file_exists),
    PHORM_RUNTIME_SYMBOL(phorm_file_size),
    PHORM_RUNTIME_SYMBOL(phorm_file_errno),
    PHORM_RUNTIME_SYMBOL(phorm_listen),
    PHORM_RUNTIME_SYMBOL(phorm_connect),
    PHORM_RUNTIME_SYMBOL(phorm_accept),
    PHORM_RUNTIME_SYMBOL(phorm_io_read),
    PHORM_RUNTIME_SYMBOL(phorm_io_write),
    PHORM_RUNTIME_SYMBOL(phorm_close_socket),
    PHORM_RUNTIME_SYMBOL(phorm_shutdown_socket),
    PHORM_RUNTIME_SYMBOL(phorm_setsockopt),
    PHORM_RUNTIME_SYMBOL(phorm_io_accept_async),
    PHORM_RUNTIME_SYMBOL(phorm_io_read_async),
    PHORM_RUNTIME_SYMBOL(phorm_io_write_async),
    PHORM_RUNTIME_SYMBOL(phorm_io_poll_start),
    PHORM_RUNTIME_SYMBOL(phorm_io_poll_tag),
    PHORM_RUNTIME_SYMBOL(phorm_io_poll_socket),
    PHORM_RUNTIME_SYMBOL(phorm_io_poll_bytes),
    PHORM_RUNTIME_SYMBOL(phorm_actor_submit_accept),
    PHORM_RUNTIME_SYMBOL(phorm_actor_submit_read),
    PHORM_RUNTIME_SYMBOL(phorm_actor_submit_write),
    PHORM_RUNTIME_SYMBOL(phorm_actor_submit_connect),
};
static RuntimeSymbolList s_runtimeIoSymbols(kRuntimeIoSymbols, std::size(kRuntimeIoSymbols));
