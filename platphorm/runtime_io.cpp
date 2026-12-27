#include <platphorm/runtime_io.h>

#include <platphorm/actor_io_stats.h>
#include <platphorm/actor_runtime.h>
#include <platphorm/context_switch.h>
#include <platphorm/flag_registry.h>   // kActorIoResumeInPlace
#include <platphorm/io_backend.h>
#include <platphorm/noinline.h>
#include <platphorm/race_perturb.h>
#include <platphorm/runtime_helpers.h>   // RuntimeSymbolList
#include <platphorm/steady_ms.h>

#include <iterator>   // std::size
#include <cstdio>
#include <cstring>
#include <cstdarg>       // va_start / va_end
#include <cerrno>
#include <cstdint>
#include <stdexcept>
#include <string>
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
    // the Phorm-level wrapper (`fs.phorm::file_open`) reports a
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
// An actor's I/O (docs/plans/actor_io_linux.md, "Steps 2 + 3")
// ============================================================================
//
// An actor has ONE op (RuntimeActor::io, io_backend.h's ActorIoOp) and ONE state machine,
// actorIoStep, for both engines: the JIT loops on it around its switch-out, the interpreter
// re-executes its CALL after the switch. The op holds a reference on its actor while the backend
// has it, so a completion reaches the actor with no lookup and no generation check: an actor has
// at most one op, and it always waits for that op's completion before the next (an op it gives up
// on is withdrawn, or waited for when a completion is still coming). Only the owner cancels its
// op, so the timer that ends a wait only wakes the actor.

static ActorRuntime* actorRuntimeNow() { return static_cast<ActorRuntime*>(phorm_actor_runtime()); }

void actorIoHold(ActorIoOp* op) {
    op->owner->queueRefs.fetch_add(1, std::memory_order_acq_rel);
    op->pending.store(true, std::memory_order_release);
}

void actorIoUnhold(ActorIoOp* op) {
    op->pending.store(false, std::memory_order_release);
    // Never the last reference: the owner is running, or the holder withdrawing for it holds one.
    if (op->owner->queueRefs.fetch_sub(1, std::memory_order_acq_rel) <= 1) {
        throw std::logic_error("actorIoUnhold: the op held its actor's last reference");
    }
}

void actorIoComplete(ActorIoOp* op, int64_t result) {
    RuntimeActor* a = op->owner;
    // actor-io-stats: the poll that produced this completion, for the op's account at resume.
    if (ioStatsOn()) {
        const IoCompletionStamp& c = ioStatCurrentCompletion();
        a->ioStamp.tReady = c.tReady;
        a->ioStamp.tDone = c.tDone;
        a->ioStamp.pollThread = c.pollThread;
    }
    // Written before IoComplete is published: the owner reads it only after seeing the bit.
    a->wait.ioResult = result;
    // Cleared before the wake: the woken owner may begin its next op, which sets it again.
    op->pending.store(false, std::memory_order_release);
    actorTrace("IO_COMPLETE actor %p result=%lld", a, (long long)result);
    ActorRuntime* runtime = actorRuntimeNow();
    // The op's reference: handed to the woken actor's run-queue entry when this wake won, else
    // dropped here.
    if (!runtime->completeIoWake(a)) runtime->reapIfLast(a);
}

// What a read with a message or a deadline in its wait resolves to once the read has completed
// (`ready` holds IoComplete): its bytes when it took any; else -1 when a message won
// (`takesMessage`: select only); else -2 when the deadline did; else the read's own result (0 at
// end of stream, or a negative error).
static int64_t decodeSettledRead(uint32_t ready, int64_t readResult, bool takesMessage) {
    if (readResult > 0) return readResult;
    if (takesMessage && (ready & uint32_t(WaitSet::Bits::Message))) return -1;
    if (ready & uint32_t(WaitSet::Bits::Timer)) return -2;
    return readResult;
}

// What an I/O call a kill ended returns (actor-kill-unwind): an error, which the calling
// frame never reads -- its unwind edge follows the call.
static constexpr int64_t kIoKilled = -static_cast<int64_t>(ECANCELED);

// The same with no I/O result at all: the op was withdrawn before it moved anything.
static int64_t settledWithoutIo(uint32_t ready, bool takesMessage) {
    if (takesMessage && (ready & uint32_t(WaitSet::Bits::Message))) return -1;
    if (ready & uint32_t(WaitSet::Bits::Timer)) return -2;
    if (ready & uint32_t(WaitSet::Bits::Kill)) return kIoKilled;
    throw std::logic_error("settledWithoutIo: an op withdrawn with no message, deadline or kill to ask for it");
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

// Both select paths RE-PROBE the mailbox after arming: the eager probe ran before the arm, and
// the arm's `readyMask.store(0)` wipes a Message bit a send recorded in between. Nothing sets it
// again (the send is long done), so select would sleep on the idle deadline with the message
// sitting in the mailbox. Notifying Message with the read submitted is the ordinary
// mailbox-arrived-first case. It can only ever ADD a wakeup.
static void reprobeMailboxAfterSelectArm(RuntimeActor* actor) {
    std::lock_guard<std::mutex> lock(actor->mailboxMutex);
    if (!actor->mailbox.empty()) {
        actorTrace("SELECT_READ post-arm probe HIT, notifying Message (mailbox-len=%zu)",
                   actor->mailbox.size());
        if (auto* rt = actorRuntimeNow()) rt->notifyActor(actor, WaitSet::Bits::Message);
    }
}

static constexpr uint8_t kIoIdle = 0;
static constexpr uint8_t kIoWaiting = 1;
static constexpr uint8_t kIoWithdrawing = 2;

static bool movesBytes(ActorIoCall c) {
    return c == ActorIoCall::Read || c == ActorIoCall::ReadTmo || c == ActorIoCall::Select || c == ActorIoCall::Write;
}

// The actor-io-stats counter for a call's parked op, IoStat::Count for one not counted.
static IoStat statOf(ActorIoCall c) {
    switch (c) {
        case ActorIoCall::Read:
        case ActorIoCall::ReadTmo:
        case ActorIoCall::Select: return IoStat::ActorRead;
        case ActorIoCall::Write: return IoStat::ActorWrite;
        case ActorIoCall::Accept: return IoStat::ActorAccept;
        case ActorIoCall::Connect:
        case ActorIoCall::Park: return IoStat::Count;
    }
    throw std::logic_error("statOf: an unknown ActorIoCall");
}

// The call is over: the wait cleared and the I/O idle again, the result handed back. A connect's
// socket is the caller's now when it connected, and closed when it did not.
static ActorIoStepResult ioDone(RuntimeActor* a, const ActorIoRequest& req, int64_t result, int64_t* out) {
    a->wait.reset();
    a->ioPhase = kIoIdle;
#ifdef _WIN32
    a->io.cancelled = false;
#endif
    if (req.call == ActorIoCall::Connect) {
        if (result < 0) IoBackend::closeSocket(a->ioConnectSock);
        a->ioConnectSock = INVALID_SOCKET_HANDLE;
    }
    *out = result;
    return ActorIoStepResult::Done;
}

// The op finished without waiting: charged, so an actor whose I/O is always ready still reaches a
// preemption check. A failure is reported after one yield, as a completion would be: an actor
// retrying a failing accept in a loop would otherwise never give its worker up.
static ActorIoStepResult ioFinishedNow(RuntimeActor* a, const ActorIoRequest& req, int64_t r, int64_t* out) {
    if (r >= 0) {
        actorChargeIoNow(static_cast<ActorState*>(a->userData), movesBytes(req.call) ? static_cast<size_t>(r) : 0);
        return ioDone(a, req, r, out);
    }
    actorTrace("IO_FAILED_NOW actor %p call=%d result=%lld", a, int(req.call), (long long)r);
    a->wait.arm(uint32_t(WaitSet::Bits::IoComplete), 0);
    a->wait.ioResult = r;
    a->wait.readyMask.fetch_or(uint32_t(WaitSet::Bits::IoComplete), std::memory_order_release);
    a->ioPhase = kIoWaiting;
    return ActorIoStepResult::Park;
}

// The op has been tried (`tried`, with its result `r` when Done); when it would block, arm the
// wait and hand it to the backend.
static ActorIoStepResult ioAfterTry(RuntimeActor* a, const ActorIoRequest& req, const ActorIoArgs& args,
                                    ActorIoBegin tried, int64_t r, int64_t* out) {
    ActorIoOp* op = &a->io;
    const uint32_t enabled = uint32_t(WaitSet::Bits::IoComplete) |
                             (req.call == ActorIoCall::Select ? uint32_t(WaitSet::Bits::Message) : 0u);
    for (;;) {
        if (tried == ActorIoBegin::Done) return ioFinishedNow(a, req, r, out);
        racePerturbYield();  // would block, not yet armed: a send or a byte landing now is "just missed"
        // Armed BEFORE the submit: its completion can arrive on another thread at once.
        a->wait.arm(enabled, 0);
        const ActorIoBegin b = IoBackend::actorSubmit(op, args, &r);
        if (b == ActorIoBegin::Pending) break;
        a->wait.reset();
        if (b == ActorIoBegin::Done) return ioFinishedNow(a, req, r, out);
        // Retry: an edge arrived since the try.
        tried = IoBackend::actorTry(op, args, &r);
    }
    if (a->ioDeadline > 0) actorRuntimeNow()->registerReadDeadline(a, a->ioDeadline);
    if (req.call == ActorIoCall::Select) reprobeMailboxAfterSelectArm(a);
    a->ioPhase = kIoWaiting;
    const IoStat kind = statOf(req.call);
    if (kind != IoStat::Count && ioStatsOn()) {
        ioStatAdd(kind, 1);
        a->ioStamp = IoOpStamp{};
        a->ioStamp.tArm = a->ioStamp.tSubmitted = ioStatNow();
        a->ioStamp.submitThread = ioStatThread();
        a->ioStamp.write = req.call == ActorIoCall::Write;
        if (movesBytes(req.call)) probeReadiness(args.sock, req.call == ActorIoCall::Write);
    }
    actorTrace("IO_PARK actor %p call=%d enabled=0x%x", a, int(req.call), a->wait.enabledMask);
    return ActorIoStepResult::Park;
}

#ifndef _WIN32
// A read or write try's result as the try's verdict: -EAGAIN would block, anything else is done.
static ActorIoBegin transferBegin(int64_t r) {
    return r == -static_cast<int64_t>(EAGAIN) ? ActorIoBegin::Pending : ActorIoBegin::Done;
}
#endif

// Try the op; when it would block, arm the wait and hand it to the backend. A Linux read or write
// (a resumed one included: its fd became ready) tries straight through the backend's transfer.
static ActorIoStepResult ioAttempt(RuntimeActor* a, const ActorIoRequest& req, const ActorIoArgs& args,
                                   int64_t* out) {
#ifndef _WIN32
    if (args.kind == ActorIoKind::Read || args.kind == ActorIoKind::Write) {
        const int64_t r = IoBackend::actorTransferTry(&a->io, static_cast<int>(args.sock), args.buf, args.size,
                                                      args.kind == ActorIoKind::Write);
        return ioAfterTry(a, req, args, transferBegin(r), r, out);
    }
#endif
    int64_t r = 0;
    const ActorIoBegin tried = IoBackend::actorTry(&a->io, args, &r);
    return ioAfterTry(a, req, args, tried, r, out);
}

// Woken (or re-entered) with the op out: decode what fired.
static ActorIoStepResult ioResume(RuntimeActor* a, const ActorIoRequest& req, const ActorIoArgs& args, int64_t* out) {
    ActorIoOp* op = &a->io;
    // A wake is advisory, not exact: every source publishes its bit and wakes as two separate
    // steps, so a wake can land on a park with nothing to decode. Park again.
    const uint32_t mask = a->wait.readyMask.load(std::memory_order_acquire);
    if ((mask & a->wait.enabledMask) == 0) {
        actorTrace("IO_RESUME actor %p SPURIOUS mask=0x%x enabled=0x%x", a, mask, a->wait.enabledMask);
        return ActorIoStepResult::Park;
    }
    const bool takesMessage = req.call == ActorIoCall::Select;
    // What may end the call without its I/O: the deadline, and a message only for a select. A
    // send ORs Message into readyMask whatever the wait enabled, so a plain read or write can find
    // it here; counted, a retry whose try would block (a passed baton, a second edge) settled the
    // read with no reason to give and threw on the fiber.
    // A kill asks as the deadline does (actor-kill-unwind).
    const uint32_t askers =
        mask & ((takesMessage ? uint32_t(WaitSet::Bits::Message) : 0u) | uint32_t(WaitSet::Bits::Timer) |
                uint32_t(WaitSet::Bits::Kill));
    if (!(mask & uint32_t(WaitSet::Bits::IoComplete))) {
        // A message or the deadline won with the op still out: the owner withdraws it. Withdrawn,
        // it moved nothing. When its completion is still coming (Windows always: a cancelled op
        // completes, aborted or with what it already moved), wait for it -- it may hold bytes,
        // and dropping them would misread everything after them on the stream.
        if (IoBackend::actorWithdraw(op)) return ioDone(a, req, settledWithoutIo(mask, takesMessage), out);
        a->wait.enabledMask = uint32_t(WaitSet::Bits::IoComplete);
        a->ioPhase = kIoWithdrawing;
        return ActorIoStepResult::Park;
    }
    // The result only now: the completion writes it before publishing IoComplete.
    const int64_t r = a->wait.ioResult;
    if (ioStatsOn() && a->ioStamp.tArm != 0 && movesBytes(req.call)) ioStatOpResumed(a->ioStamp);
    if (r == kActorIoRetry) {
        // Linux: the fd became ready, and the actor does the syscall itself.
        if (askers == 0) {
            a->wait.reset();
            return ioAttempt(a, req, args, out);
        }
        // A message or the deadline came too: what the fd holds now still wins over them.
        int64_t now = 0;
        if (IoBackend::actorTry(op, args, &now) == ActorIoBegin::Done) return ioFinishedNow(a, req, now, out);
        return ioDone(a, req, settledWithoutIo(mask, takesMessage), out);
    }
#ifdef _WIN32
    // Windows: after a cancel that loses to the data (the cancel reports success, the read
    // completes with its bytes anyway), the socket's following receives can complete aborted
    // though nothing cancelled them -- measured two in a row (2026-12-11, the select stream
    // self-test). They took nothing, so the data is still in the socket: read again, until a read
    // completes. Only then -- any other abort nobody here asked for is a caller's
    // io_cancel_socket, and is reported.
    const int64_t aborted = -static_cast<int64_t>(ERROR_OPERATION_ABORTED);
    if (r == aborted && askers == 0 && !op->cancelled && op->cancelLost) {
        actorTrace("IO_RESUME actor %p: an abort after a lost cancel, reading again", a);
        a->wait.reset();
        return ioAttempt(a, req, args, out);
    }
    if (req.args.kind == ActorIoKind::Read) op->cancelLost = op->cancelled && r > 0;
#endif
    const bool settles = req.call == ActorIoCall::ReadTmo || req.call == ActorIoCall::Select ||
                         req.call == ActorIoCall::Park;
    const int64_t result = settles ? decodeSettledRead(mask, r, takesMessage) : r;
    // A negative select result that no message or deadline explains is a status out of the read
    // itself: a real socket error. Announced.
    if (takesMessage && result < -2) {
        std::fprintf(stderr, "[select-diag] read error with no message or deadline: raw=%lld (mask=0x%x)\n",
                     (long long)r, mask);
        std::fflush(stderr);
    }
    return ioDone(a, req, result, out);
}

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4297)  // throw in extern "C" -- intentional invariant violation
#endif

// The deadline a call's first step sets: 0 for none.
static int64_t ioDeadlineOf(const ActorIoRequest& req) {
    return req.timeoutMs >= 0 ? steadyNowMs() + req.timeoutMs : 0;
}

// A connect's step: its socket is made by the first step and kept in the actor, so its args are a
// copy carrying that socket. Its own function so the other calls' steps need no copy.
static PHORM_NOINLINE ActorIoStepResult connectStep(RuntimeActor* a, const ActorIoRequest& req, int64_t* out) {
    ActorIoArgs args = req.args;
    if (a->ioPhase != kIoIdle) {
        args.sock = a->ioConnectSock;
        return ioResume(a, req, args, out);
    }
    IoBackend::ensureInitialized();
    a->ioConnectSock = IoBackend::createSocket();
    if (a->ioConnectSock == INVALID_SOCKET_HANDLE) {
        *out = -static_cast<int64_t>(IoBackend::getLastError());
        return ActorIoStepResult::Done;
    }
    args.sock = a->ioConnectSock;
    a->ioDeadline = ioDeadlineOf(req);
    return ioAttempt(a, req, args, out);
}

// Select's eager mailbox probe. mailboxMutex serialises with send(); a message already there is
// returned without touching the socket (the caller receive()s, and its next select parks).
static PHORM_NOINLINE bool mailboxHasMessage(RuntimeActor* a) {
    std::lock_guard<std::mutex> lock(a->mailboxMutex);
    return !a->mailbox.empty();
}

ActorIoStepResult actorIoStep(RuntimeActor* a, const ActorIoRequest& req, int64_t* out) {
    actorWaitOwnerCheck(a, "an I/O step");
    if (req.call == ActorIoCall::Connect) return connectStep(a, req, out);
    if (a->ioPhase != kIoIdle) return ioResume(a, req, req.args, out);
    if (req.call == ActorIoCall::Select && mailboxHasMessage(a)) {
        *out = -1;
        return ActorIoStepResult::Done;
    }
    a->ioDeadline = ioDeadlineOf(req);
    return ioAttempt(a, req, req.args, out);
}

#ifdef _MSC_VER
#pragma warning(pop)
#endif

// The JIT's actor I/O: step, and switch out to the worker on Park. A loop over `state` and its
// actor, NEVER a call of the same function again: `g_currentActorState` is a thread_local, the
// actor may resume on another thread after a switch, and a self-call compiled as a jump would keep
// the FIRST thread's thread-local block.
// Inline in its callers, each of them a noinline frame reading no thread_local: after a resume the
// fiber returns through that one frame, not this one too. `resume(&out)` is the step after each
// switch back (actorIoStep, or a read or write's own resumeTransfer).
template <typename Resume>
static PHORM_ALWAYS_INLINE int64_t ioParkLoop(ActorState* state, const char* what, ActorIoStepResult step,
                                              int64_t out, Resume resume) {
    while (step == ActorIoStepResult::Park) {
        // Killed (actor-kill-unwind) with the op out: no park. The Kill bit a wake would
        // have published is published here, and the resume withdraws the op as for a deadline --
        // a withdraw that must wait for the op's completion parks for it, Kill no longer enabled.
        RuntimeActor* a = state->runtimeActor;
        if ((a->wait.enabledMask & uint32_t(WaitSet::Bits::Kill)) && actorKilledNow(state)) {
            a->wait.readyMask.fetch_or(uint32_t(WaitSet::Bits::Kill), std::memory_order_acq_rel);
            step = resume(&out);
            continue;
        }
        actorSwitchOutCheck(state, what);
        ioStatCount(IoStat::IoParks);
        PHORM_PAIRED_TO_PEER(&state->actorCtx, &state->workerCtx, state->workerPeer);
        step = resume(&out);
    }
    return out;
}

static PHORM_NOINLINE int64_t actorIoRun(ActorState* state, const ActorIoRequest& req, const char* what) {
    actorEntryCheck(state, what);
    RuntimeActor* a = state->runtimeActor;
    int64_t out = 0;
    const ActorIoStepResult step = actorIoStep(a, req, &out);
    return ioParkLoop(state, what, step, out, [&](int64_t* o) { return actorIoStep(a, req, o); });
}

// The JIT actor running this call, or null: outside an actor, or an interpreted one (the
// interpreter intercepts these calls at its dispatch, interpreter_actors.cpp).
static ActorState* jitActorHere() {
    ActorState* state = g_currentActorState;
    return (state && !state->interpState) ? state : nullptr;
}

#ifndef _WIN32
// The invariant checks of a read or write's first step (Linux), behind one test of the switch: the
// entry and wait-owner checks every step makes, and the state a completed call leaves -- phase
// idle and no timer -- on which a try that completes skips ioDone's resets.
static PHORM_NOINLINE void transferChecksOn(const ActorState* state, const RuntimeActor* a, const char* what) {
    actorEntryCheckOn(state, what);
    actorWaitOwnerCheckOn(a, "an I/O step");
    if (a->ioPhase != kIoIdle || a->timerKey.load(std::memory_order_acquire) != 0)
        throw std::logic_error("an actor's read or write began with its I/O phase or a wait timer still set (actor " +
                               std::to_string(reinterpret_cast<uintptr_t>(a)) + ")");
}

// The rest of a read or write whose try would block (-EAGAIN) or failed (another -errno): the
// steps from after the try, then the park loop, in this one frame. Its own frame, so the try's
// caller builds no request; six register arguments and an int32 result, so the read and write
// entries reach it by a tail call and a resumed fiber returns straight to the Phorm caller. The
// deadline is this call's own (none): ioDone leaves an earlier io_read_tmo's behind.
// A/B switch for step M1 (docs/plans/actor_io_linux.md, step M).
Flag kActorIoResumeInPlace{"actor-io-resume-in-place", FlagTier::Debug, CacheImpact::RuntimeOnly, true,
    "a parked actor read or write woken by its own fd retries in the frame that parked it"};

// One resume of a parked read or write. Its own fd's wake -- IoComplete with kActorIoRetry, the
// steady state of a server -- is retried here: reset the wait, try, and finish on success; a try
// that would block or failed goes on after the try (ioAfterTry), as the first try did, never back
// through actorIoStep (which would repeat the syscall). Message is no reason to settle a plain
// transfer and a Timer cannot be set for one (no deadline), so the test ignores both. Every other
// wake (spurious, a withdraw, a failure reported after one yield) is actorIoStep's.
static inline ActorIoStepResult resumeTransfer(ActorState* state, RuntimeActor* a, const ActorIoRequest& req,
                                               int64_t* out) {
    static const bool inPlace = kActorIoResumeInPlace.asBool();
    if (inPlace && a->ioPhase == kIoWaiting &&
        (a->wait.readyMask.load(std::memory_order_acquire) & uint32_t(WaitSet::Bits::IoComplete)) &&
        a->wait.ioResult == kActorIoRetry) {
        if (g_actorInvariants()) actorWaitOwnerCheckOn(a, "an I/O step");
        if (ioStatsOn() && a->ioStamp.tArm != 0) ioStatOpResumed(a->ioStamp);
        a->wait.reset();
        const int64_t r = IoBackend::actorTransferTry(&a->io, static_cast<int>(req.args.sock), req.args.buf,
                                                      req.args.size, req.args.kind == ActorIoKind::Write);
        if (r >= 0) {
            a->ioPhase = kIoIdle;
            actorChargeIoNow(state, static_cast<size_t>(r));
            *out = r;
            return ActorIoStepResult::Done;
        }
        return ioAfterTry(a, req, req.args, transferBegin(r), r, out);
    }
    return actorIoStep(a, req, out);
}

static PHORM_NOINLINE int32_t actorTransferSlow(ActorState* state, ActorIoCall call, int64_t sock, void* buf,
                                                size_t size, int64_t tried) {
    RuntimeActor* a = state->runtimeActor;
    const ActorIoRequest req = actorIoRequest(call, sock, buf, size, -1, nullptr, 0);
    a->ioDeadline = ioDeadlineOf(req);
    int64_t out = 0;
    const ActorIoStepResult step = ioAfterTry(a, req, req.args, transferBegin(tried), tried, &out);
    return static_cast<int32_t>(ioParkLoop(state, call == ActorIoCall::Write ? "write" : "read", step, out,
                                           [&](int64_t* o) { return resumeTransfer(state, a, req, o); }));
}
#endif

// An actor's read or write (JIT). On Linux the syscall is tried first, two frames deep (this one
// and the backend's), and the step machinery entered only when it would block or fails: about
// half the reads and nearly every write complete in the try. Windows has nothing to try before
// its submit.
static inline int32_t actorTransfer(ActorState* state, ActorIoCall call, int64_t sock, void* buf, size_t size) {
    const char* what = call == ActorIoCall::Write ? "write" : "read";
#ifdef _WIN32
    return static_cast<int32_t>(actorIoRun(state, actorIoRequest(call, sock, buf, size, -1, nullptr, 0), what));
#else
    RuntimeActor* a = state->runtimeActor;
    if (g_actorInvariants()) transferChecksOn(state, a, what);
    const int64_t r =
        IoBackend::actorTransferTry(&a->io, static_cast<int>(sock), buf, size, call == ActorIoCall::Write);
    if (r >= 0) {
        actorChargeIoNow(state, static_cast<size_t>(r));
        return static_cast<int32_t>(r);
    }
    return actorTransferSlow(state, call, sock, buf, size, r);
#endif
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

extern "C" int64_t phorm_connect(const char* host, int port) {
    IoBackend::ensureInitialized();
    if (ActorState* state = jitActorHere()) {
        return actorIoRun(state, actorIoRequest(ActorIoCall::Connect, -1, nullptr, 0, -1, host, port), "connect");
    }
    auto sock = IoBackend::syncConnect(host, static_cast<uint16_t>(port));
    if (sock == INVALID_SOCKET_HANDLE) return -static_cast<int64_t>(IoBackend::getLastError());
    return static_cast<int64_t>(sock);
}

extern "C" int64_t phorm_accept(int64_t sock) {
    if (ActorState* state = jitActorHere()) {
        return actorIoRun(state, actorIoRequest(ActorIoCall::Accept, sock, nullptr, 0, -1, nullptr, 0), "accept");
    }
    auto client = IoBackend::syncAccept(static_cast<SocketHandle>(sock));
    if (client == INVALID_SOCKET_HANDLE) return -static_cast<int64_t>(IoBackend::getLastError());
    return static_cast<int64_t>(client);
}

extern "C" int32_t phorm_io_read(int64_t sock, void* buf, size_t size) {
    if (ActorState* state = jitActorHere()) {
        return actorTransfer(state, ActorIoCall::Read, sock, buf, size);
    }
    // Bytes, or the error negated: phorm_io_read's own encoding.
    return static_cast<int32_t>(IoBackend::syncRead(static_cast<SocketHandle>(sock), buf, size));
}

// io_read with deadline. Returns:
//   >= 0 -> bytes read (a deadline that raced a read holding bytes loses to them).
//   -2   -> the deadline came first, with nothing read. The Phorm-side wrapper surfaces this as
//           SocketRW::timeout.
// Other negative values carry the underlying socket error (the regular phorm_io_read encoding).
extern "C" int32_t phorm_io_read_tmo(int64_t sock, void* buf, size_t size, int64_t timeout_ms) {
    // A negative timeout means "no deadline" -- plain blocking read, on
    // every path (matches the net.phorm wrapper's documented contract).
    if (timeout_ms < 0) {
        return phorm_io_read(sock, buf, size);
    }
    if (ActorState* state = jitActorHere()) {
        return static_cast<int32_t>(
            actorIoRun(state, actorIoRequest(ActorIoCall::ReadTmo, sock, buf, size, timeout_ms, nullptr, 0),
                       "io_read_tmo"));
    }
    // No actor scheduler to register a deadline with (synchronous caller): honor the timeout at
    // the syscall level by poll()ing the fd first, so synchronous clients (e.g. the WebSocket
    // client's keepalive) get a real timeout, surfaced as -2 just like the actor path.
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
    // Readable (or EOF / error -- phorm_io_read's recv reports it).
    return phorm_io_read(sock, buf, size);
}

// ---------------------------------------------------------------------------
// Caller-issued I/O parking
// ---------------------------------------------------------------------------
//
// THE RUNTIME DOES NOT KNOW WHAT THE I/O IS. A library opens its own handle,
// issues its own overlapped call (Windows) or its own read (Linux), and uses
// these only to wait without blocking a worker. Directory watching, pipe
// reads and device ioctls are all the same calls here, which is what
// keeps ReadDirectoryChangesW in fs.phorm where it belongs.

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
//   -2    deadline expired. The caller's own I/O is cancelled first and its completion waited
//         for (Windows), so nothing is in flight against the token when this returns, and bytes
//         that beat the deadline are returned rather than lost.
//   kIoParkNotAnActor  called outside an actor
//   other negative  -(OS error) of a failed completion
//
// OUTSIDE AN ACTOR this reports kIoParkNotAnActor rather than pretending: there is
// no worker to free and no scheduler to hold a deadline. Callers with no scheduler
// poll instead, which is what the non-parking path exists for. It has its own code
// because it is a usage mistake, not an I/O failure: sharing -1 with a failed
// submit would make a watch whose directory was deleted report "requires an actor".
extern "C" int32_t phorm_io_park_wait(int64_t token, int64_t timeout_ms) {
    ActorState* state = jitActorHere();
    if (!state) return kIoParkNotAnActor;
    return static_cast<int32_t>(
        actorIoRun(state, actorIoRequest(ActorIoCall::Park, token, nullptr, 0, timeout_ms, nullptr, 0), "park_wait"));
}

// phorm_actor_select_read -- wait on any of: bytes arriving on `sock`, a message in the actor's
// mailbox, or `idle_ms` elapsing. The first to fire wins; the result encodes which one, with any
// read bytes delivered into `buf`.
//
// Encoding (int32 return):
//    > 0  bytes read into buf (Bytes variant)
//    = 0  EOF / connection closed (the Phorm wrapper maps this to a Closed variant)
//    = -1 a mailbox message arrived (Message variant). Caller's next step is `receive()`.
//    = -2 idle deadline expired (Timeout variant)
//    < -2 (-errno) -- IO error
//
// Priority on simultaneous readiness: bytes > Message > Timer, so bytes the kernel already
// transferred are never dropped. idle_ms < 0 disables the timer.
extern "C" int32_t phorm_actor_select_read(int64_t sock, void* buf, size_t size, int64_t idle_ms) {
    ActorState* state = jitActorHere();
    if (!state) {
        // Non-actor context (or the interpreter, which intercepts the CALL at its dispatch).
        // Degenerate: a plain blocking read -- no mailbox and no scheduler timer outside an actor.
        return phorm_io_read(sock, buf, size);
    }
    return static_cast<int32_t>(
        actorIoRun(state, actorIoRequest(ActorIoCall::Select, sock, buf, size, idle_ms, nullptr, 0), "io_select"));
}

extern "C" int32_t phorm_io_write(int64_t sock, const void* buf, size_t size) {
    if (ActorState* state = jitActorHere()) {
        // The request's buffer is writable for a read's sake; a write only reads it.
        return actorTransfer(state, ActorIoCall::Write, sock, const_cast<void*>(buf), size);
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
    return IoBackend::submitAccept(static_cast<SocketHandle>(sock)) ? 1 : 0;
}

extern "C" int32_t phorm_io_read_async(int64_t sock, void* buf, size_t size) {
    if (!buf || sock < 0) return 0;
    return IoBackend::submitRead(static_cast<SocketHandle>(sock), buf, size) ? 1 : 0;
}

extern "C" int32_t phorm_io_write_async(int64_t sock, const void* buf, size_t size) {
    if (!buf || sock < 0) return 0;
    return IoBackend::submitWrite(static_cast<SocketHandle>(sock), buf, size) ? 1 : 0;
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
};
static RuntimeSymbolList s_runtimeIoSymbols(kRuntimeIoSymbols, std::size(kRuntimeIoSymbols));
