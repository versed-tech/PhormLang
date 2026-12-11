// Linux epoll implementation of IoBackend (see io_backend.h). Compiles only on
// non-Windows; the Windows IOCP counterpart is io_backend_iocp.cpp.
//
// IOCP is a *proactor* (completion-based): you submit an operation and later
// receive a completion carrying the transferred bytes. epoll is a *reactor*
// (readiness-based): it only tells you a fd is ready. We emulate proactor
// semantics on top of epoll: a submit arms the fd (EPOLLIN for read/accept,
// EPOLLOUT for write/connect) with EPOLLONESHOT, and doPoll performs the actual
// syscall the moment epoll reports readiness, packaging the result into the same
// IoCompletion the IOCP path produces. EPOLLONESHOT delivers each ready event to
// exactly one concurrently-polling worker (mirroring IOCP's single-dequeue), and
// the fd is re-armed by the next submit (or by doPoll if the other direction is
// still pending). An eventfd, itself armed EPOLLONESHOT, is the wakeup() channel.

#include <platphorm/io_backend.h>

#ifndef _WIN32

#include <platphorm/actor_io_stats.h>

#ifndef _GNU_SOURCE
#define _GNU_SOURCE   // accept4
#endif

#include <sys/socket.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>
#include <errno.h>
#include <sys/time.h>  // timeval, for the SO_RCVTIMEO/SO_SNDTIMEO readback
#include <algorithm>   // find_if, for locating a cancelled op within an fd's queue
#include <chrono>      // steady_clock, for waitFdReady's EINTR-proof deadline
#include <cstdio>      // snprintf, for getaddrinfo's service string
#include <cstring>

// Arm (or re-arm) fd in the epoll interest list with the given event mask.
// EPOLLONESHOT is expected to be part of `events`. Tries MOD first (the fd is
// usually already registered but disarmed after its last oneshot fire); falls
// back to ADD when the fd is not yet in the interest list. Caller holds ioMutex_.
static bool armFd(int epollFd, int fd, uint32_t events, int& lastError) {
    epoll_event ee{};
    ee.events = events;
    ee.data.fd = fd;
    ioStatCount(IoStat::EpollCtl);
    if (epoll_ctl(epollFd, EPOLL_CTL_MOD, fd, &ee) < 0) {
        if (errno == ENOENT) {
            ioStatCount(IoStat::EpollCtlAdd);
            if (epoll_ctl(epollFd, EPOLL_CTL_ADD, fd, &ee) < 0) {
                lastError = errno;
                return false;
            }
        } else {
            lastError = errno;
            return false;
        }
    }
    return true;
}

// Perform the syscall a readiness event unblocked and package it as an
// IoCompletion matching the IOCP path's field conventions. Runs OUTSIDE the
// lock (the op was already removed from its map), so blocking is impossible --
// the fd is ready.
static IoCompletion performEpollOp(const EpollOp& op, int& lastError) {
    IoCompletion c{};
    c.type = op.type;
    c.userData = op.userData;
    c.callback = op.callback;
    c.result.socket = op.socket;

    int fd = static_cast<int>(op.socket);
    switch (op.type) {
        case IoOpType::ACCEPT: {
            int client = accept4(fd, nullptr, nullptr, SOCK_NONBLOCK);
            if (client < 0) {
                c.result.success = false;
                c.result.errorCode = errno;
                lastError = errno;
            } else {
                int nodelay = 1;
                setsockopt(client, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
                c.result.success = true;
                c.result.acceptedSocket = static_cast<SocketHandle>(client);
            }
            break;
        }
        case IoOpType::EXTERNAL: {
            // Readiness only. The caller does its own read -- it knows what the
            // fd is (an inotify record stream, a pipe) and this backend does
            // not. Reporting 0 bytes is not EOF here; nothing was read.
            c.result.success = true;
            c.result.bytesTransferred = 0;
            break;
        }
        case IoOpType::READ:
        case IoOpType::WRITE: {
            ssize_t nb = op.type == IoOpType::READ ? read(fd, op.buffer, op.bufferSize)
                                                   : write(fd, op.buffer, op.bufferSize);
            if (nb < 0) {
                c.result.success = false;
                c.result.errorCode = errno;
                lastError = errno;
            } else {
                c.result.success = true;
                c.result.bytesTransferred = nb;
            }
            break;
        }
        case IoOpType::CONNECT: {
            // Async connect result: SO_ERROR is 0 on success, else the failure code.
            int soErr = 0;
            socklen_t len = sizeof(soErr);
            getsockopt(fd, SOL_SOCKET, SO_ERROR, &soErr, &len);
            if (soErr != 0) {
                c.result.success = false;
                c.result.errorCode = soErr;
                lastError = soErr;
            } else {
                c.result.success = true;
            }
            break;
        }
        default:
            c.result.success = false;
            break;
    }
    return c;
}

IoBackend::IoBackend()  { initialize(); }
IoBackend::~IoBackend() { shutdown(); }

const char* IoBackend::getErrorMessage(int errorCode) {
    return strerror(errorCode);
}

bool IoBackend::initialize() {
    if (initialized_) return true;

    epollFd_ = epoll_create1(EPOLL_CLOEXEC);
    if (epollFd_ < 0) {
        lastError_ = errno;
        return false;
    }

    // eventfd for wakeup(): a worker blocked in epoll_wait returns when another
    // thread posts here. Armed EPOLLONESHOT so a single wakeup() releases exactly
    // one worker (IOCP PostQueuedCompletionStatus semantics); doPoll re-arms it
    // after draining. A wakeup() that races the disarmed window is not lost -- the
    // eventfd counter stays nonzero, so the MOD re-arm fires immediately.
    wakeEventFd_ = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (wakeEventFd_ < 0) {
        lastError_ = errno;
        close(epollFd_);
        epollFd_ = -1;
        return false;
    }
    if (!armFd(epollFd_, wakeEventFd_, EPOLLIN | EPOLLONESHOT, lastError_)) {
        close(wakeEventFd_);
        close(epollFd_);
        wakeEventFd_ = -1;
        epollFd_ = -1;
        return false;
    }

    initialized_ = true;
    return true;
}

void IoBackend::shutdown() {
    if (!initialized_) return;
    {
        auto lock = ioMutexLock(ioMutex_);
        readOps_.clear();
        writeOps_.clear();
        cancellableReadIds_.clear();
    }
    if (wakeEventFd_ >= 0) { close(wakeEventFd_); wakeEventFd_ = -1; }
    if (epollFd_ >= 0)     { close(epollFd_);     epollFd_ = -1; }
    initialized_ = false;
}

SocketHandle IoBackend::doCreateListenSocket(const char* address, uint16_t port, int backlog) {
    sockaddr_in addr;
    if (!listenAddressIpv4(address, port, addr)) {
        lastError_ = EINVAL;
        return INVALID_SOCKET_HANDLE;
    }

    int sock = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    if (sock < 0) {
        lastError_ = errno;
        return INVALID_SOCKET_HANDLE;
    }

    int optval = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &optval, sizeof(optval));

    if (bind(sock, (sockaddr*)&addr, sizeof(addr)) < 0) {
        lastError_ = errno;
        close(sock);
        return INVALID_SOCKET_HANDLE;
    }

    if (::listen(sock, backlog) < 0) {
        lastError_ = errno;
        close(sock);
        return INVALID_SOCKET_HANDLE;
    }

    return static_cast<SocketHandle>(sock);
}

SocketHandle IoBackend::doCreateSocket() {
    int sock = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    if (sock < 0) {
        lastError_ = errno;
        return INVALID_SOCKET_HANDLE;
    }
    return static_cast<SocketHandle>(sock);
}

void IoBackend::doCloseSocket(SocketHandle socket) {
    if (socket == INVALID_SOCKET_HANDLE) return;
    int fd = static_cast<int>(socket);
    // Cancel any in-flight op on this fd. A parked actor waiting on an async
    // accept/read/write would otherwise NEVER resume: close() silently drops the
    // fd from the epoll interest list with no event (unlike IOCP, where
    // closesocket completes the pending op with ERROR_OPERATION_ABORTED). Without
    // this, closing a listen socket to unblock the acceptor (webserver shutdown)
    // leaks the acceptor actor -> ActorRuntime::waitForCompletion hangs forever.
    // Synthesize a cancelled completion (ECANCELED) for each pending direction and
    // wake a polling worker so it resumes the actor on its own thread; the actor's
    // accept()/io_read() then returns an error and it can observe shutdown + exit.
    bool wake = false;
    {
        auto lock = ioMutexLock(ioMutex_);
        auto cancelOne = [&](const EpollOp& o) {
            IoCompletion c{};
            c.type = o.type;
            c.userData = o.userData;
            c.callback = o.callback;
            c.result.socket = o.socket;
            c.result.success = false;
            c.result.errorCode = ECANCELED;
            pendingCompletions_.push_back(c);
            if (o.opId) cancellableReadIds_.erase(o.opId);
            wake = true;
        };
        // EVERY queued reader, not just one. Closing the fd invalidates all of
        // them, and releasing only the first would leave the rest parked on a
        // socket that no longer exists -- the very leak this cancellation
        // exists to prevent, just harder to see once several actors can wait on
        // one listener.
        if (auto it = readOps_.find(fd); it != readOps_.end()) {
            for (const EpollOp& o : it->second) cancelOne(o);
            readOps_.erase(it);
        }
        if (auto it = writeOps_.find(fd); it != writeOps_.end()) {
            cancelOne(it->second);
            writeOps_.erase(it);
        }
    }
    // close() removes the fd from the epoll set (no dup outstanding), so no
    // EPOLL_CTL_DEL is needed. Close before waking so the fd is already gone.
    close(fd);
    if (wake) doWakeup();
}

// Undo the most recent push_back on an fd's read queue, dropping the fd's
// entry if that emptied it.
//
// The empty-entry erase is not tidiness: `readOps_.count(fd)` is what the
// submit paths and doPoll's re-arm decision read as "this fd has a pending
// read", and an fd left mapped to an empty queue would answer yes forever --
// re-arming EPOLLIN for a waiter that does not exist.
//
// Caller must hold ioMutex_.
void IoBackend::popBackReadOp(int fd) {
    auto it = readOps_.find(fd);
    if (it == readOps_.end()) return;
    if (!it->second.empty()) it->second.pop_back();
    if (it->second.empty()) readOps_.erase(it);
}

bool IoBackend::armWriteOp(int fd, const EpollOp& op) {
    writeOps_[fd] = op;
    uint32_t mask = EPOLLONESHOT | EPOLLOUT | (readOps_.count(fd) ? uint32_t(EPOLLIN) : 0u);
    if (!armFd(epollFd_, fd, mask, lastError_)) {
        writeOps_.erase(fd);
        return false;
    }
    return true;
}

bool IoBackend::doSubmitAccept(SocketHandle listenSocket, IoCallback callback, void* userData) {
    int fd = static_cast<int>(listenSocket);
    auto lock = ioMutexLock(ioMutex_);
    EpollOp op{};
    op.type = IoOpType::ACCEPT;
    op.socket = listenSocket;
    op.userData = userData;
    op.callback = callback;
    // QUEUE, do not replace: another actor may already be accepting on this
    // same listener, and overwriting its op would park it forever.
    readOps_[fd].push_back(op);
    uint32_t mask = EPOLLONESHOT | EPOLLIN | (writeOps_.count(fd) ? uint32_t(EPOLLOUT) : 0u);
    if (!armFd(epollFd_, fd, mask, lastError_)) {
        popBackReadOp(fd);
        return false;
    }
    return true;
}

bool IoBackend::doSubmitRead(SocketHandle socket, void* buffer, size_t bufferSize,
                             IoCallback callback, void* userData, uint64_t* outOpId) {
    int fd = static_cast<int>(socket);
    auto lock = ioMutexLock(ioMutex_);
    EpollOp op{};
    op.opId = outOpId ? nextOpId() : 0;   // 0 = not cancellable
    op.type = IoOpType::READ;
    op.socket = socket;
    op.buffer = static_cast<char*>(buffer);
    op.bufferSize = bufferSize;
    op.userData = userData;
    op.callback = callback;
    readOps_[fd].push_back(op);
    // The cancel token is the never-reused opId, NOT the fd. fd numbers are
    // recycled by the OS the instant a socket closes, so an fd token that lost
    // the race to the completion could abort whatever op had since taken that
    // fd. It is also
    // why cancellation resolves an op WITHIN the fd's queue by id rather than
    // taking whatever is at the front.
    if (op.opId) {
        cancellableReadIds_[op.opId] = fd;
        *outOpId = op.opId;
    }
    uint32_t mask = EPOLLONESHOT | EPOLLIN | (writeOps_.count(fd) ? uint32_t(EPOLLOUT) : 0u);
    if (!armFd(epollFd_, fd, mask, lastError_)) {
        popBackReadOp(fd);
        if (op.opId) cancellableReadIds_.erase(op.opId);
        if (outOpId) *outOpId = 0;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Caller-issued operations
// ---------------------------------------------------------------------------
//
// Cheap here, and not by accident: this backend is a reactor emulating a
// proactor, so "tell me when this fd is readable and let the caller do the
// read" is the emulation with its last step removed. A buffer of size 0 marks
// it -- the EXTERNAL completion below skips the read entirely rather than
// issuing a zero-length one, which would be indistinguishable from EOF.
//
// THE LIMIT that does not appear on Windows: epoll only accepts a POLLABLE fd.
// A regular file always reports ready, so file reads cannot park here and stay
// synchronous until io_uring. Passing one is a caller error this layer cannot
// detect.
bool IoBackend::doSubmitReady(int64_t fd, IoCallback callback, void* userData,
                              uint64_t* outOpId) {
    int rawFd = static_cast<int>(fd);
    auto lock = ioMutexLock(ioMutex_);
    EpollOp op{};
    op.opId = outOpId ? nextOpId() : 0;
    op.type = IoOpType::EXTERNAL;
    op.socket = static_cast<SocketHandle>(fd);
    op.buffer = nullptr;        // the CALLER reads; see the EXTERNAL case in doPoll
    op.bufferSize = 0;
    op.userData = userData;
    op.callback = callback;
    readOps_[rawFd].push_back(op);
    if (op.opId) {
        cancellableReadIds_[op.opId] = rawFd;
        *outOpId = op.opId;
    }
    uint32_t mask = EPOLLONESHOT | EPOLLIN | (writeOps_.count(rawFd) ? uint32_t(EPOLLOUT) : 0u);
    if (!armFd(epollFd_, rawFd, mask, lastError_)) {
        popBackReadOp(rawFd);
        if (op.opId) cancellableReadIds_.erase(op.opId);
        if (outOpId) *outOpId = 0;
        return false;
    }
    return true;
}

bool IoBackend::doSubmitWrite(SocketHandle socket, const void* buffer, size_t bufferSize,
                              IoCallback callback, void* userData) {
    int fd = static_cast<int>(socket);
    auto lock = ioMutexLock(ioMutex_);
    EpollOp op{};
    op.type = IoOpType::WRITE;
    op.socket = socket;
    op.buffer = const_cast<char*>(static_cast<const char*>(buffer));
    op.bufferSize = bufferSize;
    op.userData = userData;
    op.callback = callback;
    return armWriteOp(fd, op);
}

bool IoBackend::doSubmitConnect(SocketHandle socket, const char* host, uint16_t port,
                                IoCallback callback, void* userData) {
    int fd = static_cast<int>(socket);

    sockaddr_in addr = {};
    if (!resolveIpv4(host, port, addr)) {
        lastError_ = EINVAL;
        return false;
    }

    // The socket is non-blocking (createSocket uses SOCK_NONBLOCK), so connect
    // returns EINPROGRESS; completion is signalled by EPOLLOUT. An immediate
    // success (r == 0, e.g. loopback) still becomes writable right away.
    int r = ::connect(fd, (sockaddr*)&addr, sizeof(addr));
    if (r < 0 && errno != EINPROGRESS) {
        lastError_ = errno;
        return false;
    }

    auto lock = ioMutexLock(ioMutex_);
    EpollOp op{};
    op.type = IoOpType::CONNECT;
    op.socket = socket;
    op.userData = userData;
    op.callback = callback;
    return armWriteOp(fd, op);
}

// Cancel the readiness wait in flight against this token, so a parked waiter is released
// now instead of at its deadline.
//
// THE TOKEN IS THE fd HERE, not an OVERLAPPED -- `phorm_io_park_prepare` hands the fd back
// unchanged on this platform, because epoll is a reactor and there is nothing to prepare.
//
// RESOLVED TO AN opId AND DELEGATED, rather than unqueued here: `doCancelOp` already
// delivers the ECANCELED completion, re-arms the fd correctly when OTHER waiters remain,
// and drops it from epoll when none do. A second copy of that would be a second chance to
// get the re-arm wrong.
//
// The id lookup and the cancel are two lock acquisitions, and that is safe for the reason
// ids are never reused: if the op drains in between, `doCancelOp` misses cleanly instead
// of cancelling whatever inherited its place.
bool IoBackend::cancelSocketIo(SocketHandle sock) {
    if (sock == INVALID_SOCKET_HANDLE) return false;
    // shutdown, not close: the descriptor stays its owner's to close, so it cannot be reused
    // under a reader. A read queued on epoll sees the fd readable at end of stream; a blocking
    // recv (OpenSSL's) returns 0.
    return ::shutdown(static_cast<int>(sock), SHUT_RDWR) == 0;
}

bool IoBackend::doCancelExternal(int64_t token) {
    uint64_t opId = 0;
    {
        auto lock = ioMutexLock(ioMutex_);
        auto it = readOps_.find(static_cast<int>(token));
        if (it == readOps_.end()) return false;
        for (const auto& e : it->second) {
            if (e.type == IoOpType::EXTERNAL && e.opId) { opId = e.opId; break; }
        }
    }
    if (!opId) return false;
    return doCancelOp(opId);
}

bool IoBackend::doCancelOp(uint64_t opId) {
    if (!opId) return false;
    auto lock = ioMutexLock(ioMutex_);
    // Resolve the ID to an fd. Lost race: the read already completed and
    // drained in doPoll, the ID was retired with it, and because IDs are never
    // reused this misses cleanly instead of resolving to a recycled fd.
    auto idIt = cancellableReadIds_.find(opId);
    if (idIt == cancellableReadIds_.end()) return false;
    int fd = idIt->second;
    auto it = readOps_.find(fd);
    if (it == readOps_.end()) { cancellableReadIds_.erase(idIt); return false; }
    // Find the op CARRYING THIS ID within the fd's queue. Several waiters can
    // be queued on one fd, so the front is not necessarily the one named --
    // cancelling by position would release a stranger and leave the caller's
    // own op pending. Belt and braces against a missed retire too: an fd may
    // host a different op entirely (closed, reopened, resubmitted), and then no
    // element matches and this is a clean miss.
    auto& q = it->second;
    auto opIt = std::find_if(q.begin(), q.end(),
                             [opId](const EpollOp& e) { return e.opId == opId; });
    if (opIt == q.end()) { cancellableReadIds_.erase(idIt); return false; }

    // Deliver a cancellation completion (bytes==0, ECANCELED) so the waiter is
    // released, mirroring the Windows CancelIoEx aborted-completion contract.
    EpollOp op = *opIt;
    q.erase(opIt);
    if (q.empty()) readOps_.erase(it);
    cancellableReadIds_.erase(idIt);
    // Only drop EPOLLIN if this was the LAST reader; other queued waiters still
    // need the fd armed.
    const bool stillR = readOps_.count(fd) != 0;
    uint32_t mask = (stillR ? (EPOLLONESHOT | EPOLLIN) : 0)
                  | (writeOps_.count(fd) ? (EPOLLONESHOT | EPOLLOUT) : 0);
    if (mask) {
        armFd(epollFd_, fd, mask, lastError_);
    } else {
        epoll_event ee{};
        epoll_ctl(epollFd_, EPOLL_CTL_DEL, fd, &ee);
    }
    // NOTE: the completion is delivered synchronously by the canceller here; the
    // op is gone from the map so doPoll will not double-report it.
    IoCompletion c{};
    c.type = IoOpType::READ;
    c.userData = op.userData;
    c.callback = op.callback;
    c.result.socket = op.socket;
    c.result.success = false;
    c.result.errorCode = ECANCELED;
    if (c.callback) c.callback(c.type, c.result, c.userData);
    return true;
}

// Milliseconds a wait in `events`' direction may take, from the fd's own
// SO_RCVTIMEO/SO_SNDTIMEO, or -1 for "no bound". The kernel option is the only
// source of truth: io.phorm's set_recv_timeout calls setsockopt directly, so
// there is no runtime-side copy of the deadline to consult.
static int fdWaitBudgetMs(int fd, short events) {
    const int optname = (events & POLLOUT) != 0 ? SO_SNDTIMEO : SO_RCVTIMEO;
    struct timeval tv = {};
    socklen_t len = sizeof(tv);
    if (getsockopt(fd, SOL_SOCKET, optname, &tv, &len) != 0) return -1;
    if (tv.tv_sec == 0 && tv.tv_usec == 0) return -1;
    const int64_t ms = static_cast<int64_t>(tv.tv_sec) * 1000 + tv.tv_usec / 1000;
    // A sub-millisecond budget is still a request to wait, not to spin.
    return ms > 0 ? static_cast<int>(ms) : 1;
}

// The sync* helpers run a blocking-style syscall on fds epoll keeps in
// non-blocking mode (SOCK_NONBLOCK, see doCreateListenSocket/doCreateSocket).
// A not-ready fd reports EAGAIN/EWOULDBLOCK immediately; block in poll(2) for
// the requested direction and retry so the helper is truly synchronous whatever
// the fd's O_NONBLOCK flag. Returns false when the caller should stop retrying
// and surface the errno: a hard poll() error, or an expired budget.
//
// Two kinds of fd reach this, and only one of them should wait here at all.
// doSyncConnect hands back a *blocking* fd, where the kernel applies
// SO_RCVTIMEO to the read itself and reports its expiry as EAGAIN -- the same
// errno a non-blocking fd uses for "not ready yet". Polling that is wrong twice
// over: it waits a second full budget, and when no timeout is set (the only
// other way a blocking syscall could have returned EAGAIN, which is to say
// never) it would wait forever. So a blocking fd stops here: its syscall has
// already done the waiting.
static bool waitFdReady(int fd, short events) {
    const int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0 && (flags & O_NONBLOCK) == 0) { errno = EAGAIN; return false; }
    // fcntl only fails on a bad fd, which poll() reports as POLLNVAL and the
    // retried syscall surfaces as EBADF -- fall through rather than guess.

    const int budgetMs = fdWaitBudgetMs(fd, events);
    const std::chrono::steady_clock::time_point deadline =
        std::chrono::steady_clock::now() +
        std::chrono::milliseconds(budgetMs < 0 ? 0 : budgetMs);

    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = events;
    int waitMs = budgetMs;
    for (;;) {
        pfd.revents = 0;
        const int r = poll(&pfd, 1, waitMs);
        if (r > 0) return true;
        if (r == 0) { errno = EAGAIN; return false; }
        if (errno != EINTR) return false;
        if (budgetMs < 0) continue;
        // Resume against the original deadline, so repeated interruptions
        // cannot stretch the budget the caller asked for.
        const int64_t left = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) { errno = EAGAIN; return false; }
        waitMs = static_cast<int>(left);
    }
}

SocketHandle IoBackend::doSyncAccept(SocketHandle listenSocket) {
    const int fd = static_cast<int>(listenSocket);
    for (;;) {
        int clientFd = accept(fd, nullptr, nullptr);
        if (clientFd >= 0) return static_cast<SocketHandle>(clientFd);
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (waitFdReady(fd, POLLIN)) continue;
        }
        lastError_ = errno;
        return INVALID_SOCKET_HANDLE;
    }
}

int64_t IoBackend::doSyncRead(SocketHandle socket, void* buffer, size_t size) {
    const int fd = static_cast<int>(socket);
    for (;;) {
        ssize_t result = read(fd, buffer, size);
        if (result >= 0) return static_cast<int64_t>(result);
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (waitFdReady(fd, POLLIN)) continue;
        }
        lastError_ = errno;
        return static_cast<int64_t>(result);
    }
}

int64_t IoBackend::doSyncWrite(SocketHandle socket, const void* buffer, size_t size) {
    const int fd = static_cast<int>(socket);
    for (;;) {
        ssize_t result = write(fd, buffer, size);
        if (result >= 0) return static_cast<int64_t>(result);
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (waitFdReady(fd, POLLOUT)) continue;
        }
        lastError_ = errno;
        return static_cast<int64_t>(result);
    }
}

SocketHandle IoBackend::doSyncConnect(const char* host, uint16_t port) {
    int sock = socket(AF_INET, SOCK_STREAM, 0);
    if (sock < 0) {
        lastError_ = errno;
        return INVALID_SOCKET_HANDLE;
    }

    sockaddr_in serverAddr = {};
    if (!resolveIpv4(host, port, serverAddr)) {
        close(sock);
        lastError_ = EINVAL;
        return INVALID_SOCKET_HANDLE;
    }

    if (::connect(sock, (sockaddr*)&serverAddr, sizeof(serverAddr)) < 0) {
        lastError_ = errno;
        close(sock);
        return INVALID_SOCKET_HANDLE;
    }

    return static_cast<SocketHandle>(sock);
}

int IoBackend::doPoll(std::vector<IoCompletion>& completions, int timeoutMs) {
    completions.clear();

    // Hand back any synthetic completions queued by doCloseSocket (cancelled ops
    // on a closed fd) before blocking: a closed fd never produces an epoll event,
    // so waiting for one would strand the parked actor. Return them immediately.
    {
        auto lock = ioMutexLock(ioMutex_);
        if (!pendingCompletions_.empty()) {
            completions.swap(pendingCompletions_);
            return static_cast<int>(completions.size());
        }
    }

    epoll_event events[64];
    // epoll_wait uses -1 for an infinite wait, which is exactly the timeoutMs<0
    // convention the callers already pass.
    const bool stats = ioStatsOn();
    const uint64_t tWait = stats ? ioStatNow() : 0;
    int n = epoll_wait(epollFd_, events, 64, timeoutMs);
    const uint64_t tReady = stats ? ioStatNow() : 0;
    if (stats) {
        ioStatAdd(IoStat::EpollWaitCalls, 1);
        ioStatAdd(IoStat::EpollWaitCycles, tReady - tWait);
        if (n > 0) ioStatAdd(IoStat::EpollWaitEvents, static_cast<uint64_t>(n));
        else if (n == 0) ioStatAdd(IoStat::EpollWaitEmpty, 1);
    }
    if (n < 0) {
        if (errno == EINTR) return 0;
        lastError_ = errno;
        return -1;
    }
    // A completion's stamp: when the wait returned it and when its syscall finished, on this thread.
    auto stamp = [&](IoCompletion& c) {
        if (!stats) return;
        c.tReady = tReady;
        c.tDone = ioStatNow();
        c.pollThread = ioStatThread();
    };

    completions.reserve(n);
    for (int i = 0; i < n; i++) {
        int fd = events[i].data.fd;
        uint32_t ev = events[i].events;

        if (fd == wakeEventFd_) {
            uint64_t drain;
            for (;;) {
                ioStatCount(IoStat::EventfdReads);
                if (read(wakeEventFd_, &drain, sizeof(drain)) != static_cast<ssize_t>(sizeof(drain))) {
                    ioStatCount(IoStat::EventfdReadMiss);
                    break;
                }
            }
            auto lock = ioMutexLock(ioMutex_);
            ioStatCount(IoStat::EventfdRearm);
            armFd(epollFd_, wakeEventFd_, EPOLLIN | EPOLLONESHOT, lastError_);
            continue;
        }

        // EPOLLERR/EPOLLHUP unblock whichever direction is pending so the waiter
        // sees the failure (the syscall in performEpollOp then reports it).
        bool fireRead  = (ev & (EPOLLIN  | EPOLLERR | EPOLLHUP)) != 0;
        bool fireWrite = (ev & (EPOLLOUT | EPOLLERR | EPOLLHUP)) != 0;

        EpollOp rop{}, wop{};
        bool haveR = false, haveW = false;
        {
            auto lock = ioMutexLock(ioMutex_);
            if (fireRead) {
                auto it = readOps_.find(fd);
                if (it != readOps_.end() && !it->second.empty()) {
                    // ONE waiter per readiness event, oldest first. A readiness
                    // notification says a single operation can now proceed, not
                    // that every queued one can -- draining the whole queue here
                    // would have the others' accept/read block or spuriously
                    // fail. Any that remain keep the fd armed via `stillR`
                    // below, so the next event serves the next waiter.
                    rop = it->second.front(); haveR = true;
                    // Retire the cancellation ID with the op, so a cancel
                    // naming it from here on is a clean miss.
                    if (rop.opId) cancellableReadIds_.erase(rop.opId);
                    it->second.pop_front();
                    if (it->second.empty()) readOps_.erase(it);
                }
            }
            if (fireWrite) {
                auto it = writeOps_.find(fd);
                if (it != writeOps_.end()) { wop = it->second; haveW = true; writeOps_.erase(it); }
            }
            // Re-arm the fd if the other direction still has a pending op.
            bool stillR = readOps_.count(fd) != 0;
            bool stillW = writeOps_.count(fd) != 0;
            if (stillR || stillW) {
                uint32_t mask = EPOLLONESHOT | (stillR ? uint32_t(EPOLLIN) : 0u) | (stillW ? uint32_t(EPOLLOUT) : 0u);
                armFd(epollFd_, fd, mask, lastError_);
            }
        }

        if (haveR) {
            IoCompletion c = performEpollOp(rop, lastError_);
            ioStatCount(IoStat::OpSyscalls);
            stamp(c);
            // A WAKE THAT FOUND NOTHING IS NOT A FAILURE once an fd can have
            // several waiters. Readiness says one operation may proceed; by the
            // time this waiter runs the syscall, another may already have taken
            // the connection or the bytes, and accept/read then reports EAGAIN.
            // With a queue that is the ordinary race, and surfacing it would fail an actor that simply lost. Requeue at
            // the FRONT -- this waiter was next in line and has not been served
            // -- and re-arm so the next event reaches it.
            //
            // EXTERNAL is excluded: it reports readiness and performs no
            // syscall, so it cannot see EAGAIN.
            const bool wouldBlock =
                !c.result.success &&
                (c.result.errorCode == EAGAIN || c.result.errorCode == EWOULDBLOCK) &&
                (rop.type == IoOpType::ACCEPT || rop.type == IoOpType::READ);
            if (wouldBlock) {
                ioStatCount(IoStat::OpEagainRequeue);
                auto lock = ioMutexLock(ioMutex_);
                readOps_[fd].push_front(rop);
                // The pop retired this op's cancel id; it is pending again.
                if (rop.opId) cancellableReadIds_[rop.opId] = fd;
                uint32_t mask = EPOLLONESHOT | EPOLLIN
                              | (writeOps_.count(fd) ? uint32_t(EPOLLOUT) : 0u);
                armFd(epollFd_, fd, mask, lastError_);
            } else {
                completions.push_back(c);
            }
        }
        if (haveW) {
            IoCompletion c = performEpollOp(wop, lastError_);
            ioStatCount(IoStat::OpSyscalls);
            stamp(c);
            completions.push_back(c);
        }
    }

    return static_cast<int>(completions.size());
}

void IoBackend::doWakeup() {
    if (wakeEventFd_ < 0) return;
    uint64_t one = 1;
    ioStatCount(IoStat::WakeupWrites);
    ssize_t w = write(wakeEventFd_, &one, sizeof(one));
    (void)w;  // best-effort: if the counter is saturated the pending wake suffices
}

#endif // !_WIN32
