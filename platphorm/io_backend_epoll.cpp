// Linux epoll implementation of IoBackend (see io_backend.h). Compiles only on
// non-Windows; the Windows IOCP counterpart is io_backend_iocp.cpp.
//
// AN ACTOR'S I/O IS READINESS-BASED, as Go's and tokio's: the actor issues the non-blocking
// syscall itself, and only when it would block does it wait for the fd's next readiness edge,
// then tries again. Each fd has a slot (FdSlot): its generation, whether the backend owns the fd,
// a count of readiness edges per direction, and the actors waiting per direction. A socket the
// backend made is registered once, edge-triggered for both directions; the poller bumps the
// edge count and wakes the front waiter, and performs no syscall. The lost-wakeup rule: the
// actor notes the edge count BEFORE its syscall and queues itself only if, under the slot's
// lock, no edge has arrived since (else it tries again). An fd the backend did not make (a
// library's park token) is armed one-shot per wait instead: its owner may close it without us.
//
// The io_*_async API (a program driving its own io_poll loop) keeps the proactor emulation:
// a submit arms the fd EPOLLONESHOT and doPoll performs the syscall when it is ready.
// An eventfd, itself armed EPOLLONESHOT, is the wakeup() channel.

#include <platphorm/io_backend.h>

#ifndef _WIN32

#include <platphorm/actor_io_stats.h>
#include <platphorm/flag_registry.h>   // the step M A/B switches
#include <platphorm/noinline.h>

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
#include <sys/syscall.h>   // SYS_futex: SlotLock's sleep and wake
#include <linux/futex.h>   // FUTEX_WAIT_PRIVATE / FUTEX_WAKE_PRIVATE
#include <immintrin.h>     // _mm_pause: SlotLock's spin
#include <atomic>
#include <mutex>
#include <chrono>      // steady_clock, for waitFdReady's EINTR-proof deadline
#include <cstdio>      // snprintf, for getaddrinfo's service string
#include <cstring>
#include <stdexcept>

// ---------------------------------------------------------------------------
// The fd slots
// ---------------------------------------------------------------------------

// A slot registration's epoll data: this bit, the generation, the fd. An io_*_async arm carries
// the bare fd (the high word zero), which is how the poller tells the two apart.
static constexpr uint64_t kSlotTag = uint64_t(1) << 63;

// A/B switches for step M3 and cut (a) (docs/plans/actor_io_linux.md, step M).
Flag kIoSlotInlineLock{"io-slot-inline-lock", FlagTier::Debug, CacheImpact::RuntimeOnly, true,
    "lock an epoll fd slot with an inline futex lock instead of std::mutex"};
Flag kIoSlotPlainCounters{"io-slot-plain-counters", FlagTier::Debug, CacheImpact::RuntimeOnly, true,
    "write an epoll fd slot's waiter and edge counters, held under its lock, as a load and a store"};
Flag kIoPendingFlag{"io-pending-flag", FlagTier::Debug, CacheImpact::RuntimeOnly, true,
    "doPoll takes ioMutex_ for the synthetic completions only when their atomic flag is set"};

static bool slotInlineLock() {
    static const bool on = kIoSlotInlineLock.asBool();
    return on;
}
static bool slotPlainCounters() {
    static const bool on = kIoSlotPlainCounters.asBool();
    return on;
}

// An fd slot's lock. Held across a few list operations, and sometimes across epoll_ctl (a socket's
// first wait, every wait of a foreign fd), which can sleep in the kernel: so a contended taker
// spins briefly, then sleeps on a futex rather than spinning through that. Drepper's three-state
// futex mutex ("Futexes Are Tricky", mutex 3): 0 free, 1 held, 2 held with sleepers. Inline, one
// atomic each way uncontended, where std::mutex is a call into glibc each way. The std::mutex
// beside it serves the A/B switch.
class SlotLock {
public:
    void lock() {
        if (!slotInlineLock()) {
            mutex_.lock();
            return;
        }
        int c = 0;
        if (!word_.compare_exchange_strong(c, 1, std::memory_order_acquire)) lockSlow();
    }
    void unlock() {
        if (!slotInlineLock()) {
            mutex_.unlock();
            return;
        }
        if (word_.exchange(0, std::memory_order_release) == 2) wake();
    }

private:
    PHORM_NOINLINE void lockSlow() {
        // A short hold (the list operations) ends while we spin; a long one (epoll_ctl) sleeps us.
        for (int spin = 0; spin < 100; ++spin) {
            _mm_pause();
            int c = 0;
            if (word_.load(std::memory_order_relaxed) == 0 &&
                word_.compare_exchange_strong(c, 1, std::memory_order_acquire))
                return;
        }
        int c = word_.exchange(2, std::memory_order_acquire);
        while (c != 0) {
            syscall(SYS_futex, reinterpret_cast<int*>(&word_), FUTEX_WAIT_PRIVATE, 2, nullptr, nullptr, 0);
            c = word_.exchange(2, std::memory_order_acquire);
        }
    }
    PHORM_NOINLINE void wake() {
        syscall(SYS_futex, reinterpret_cast<int*>(&word_), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
    }

    std::atomic<int> word_{0};
    std::mutex mutex_;
};

// `v += d` for a counter written only under its slot's lock: a plain load and store (lock-free
// readers load it), or the atomic add under the A/B switch.
template <typename T>
static inline void addUnderSlotLock(std::atomic<T>& v, T d) {
    if (slotPlainCounters())
        v.store(v.load(std::memory_order_relaxed) + d, std::memory_order_release);
    else
        v.fetch_add(d, std::memory_order_acq_rel);
}

struct EpollFdSlot {
    SlotLock lock;
    // Moved by a close: an event or a waiter from before it is recognised and dropped.
    std::atomic<uint32_t> gen{1};
    bool owned = false;        // the backend made the fd (registered once, edge-triggered)
    bool registered = false;   // in the epoll set as the owned registration
    // Readiness edges seen per direction (0: read, accept, a token's readability; 1: write,
    // connect), and the actors waiting per direction, oldest first.
    std::atomic<uint64_t> edges[2];
    std::atomic<int> waiting[2];
    // Per direction, 1 + the edge count at which a transfer moved fewer bytes than it asked for
    // (0: none): the fd was drained then, so until another edge a try would only return EAGAIN,
    // and it goes to the submit without the syscall (tokio's PollEvented clears its readiness
    // the same way). Any edge since makes the mark stale; the submit's recheck of the edge
    // under the lock covers bytes that landed after the short transfer.
    std::atomic<uint64_t> drainedAt[2];
    // The peer closed its half, or the connection is over: no edge need come after the one that
    // said so, which may have been the last bytes' too, so a short transfer marks nothing drained
    // from then on. Set before that edge is counted, so a try that saw the edge sees this.
    std::atomic<bool> peerEnded{false};
    ActorIoOp* head[2] = {nullptr, nullptr};
    ActorIoOp* tail[2] = {nullptr, nullptr};
    EpollFdSlot() {
        for (int d = 0; d < 2; ++d) {
            edges[d].store(0, std::memory_order_relaxed);
            waiting[d].store(0, std::memory_order_relaxed);
            drainedAt[d].store(0, std::memory_order_relaxed);
        }
    }
    // A new socket on this fd number: nothing is known drained, or ended.
    void forgetDrained() {
        for (int d = 0; d < 2; ++d) drainedAt[d].store(0, std::memory_order_relaxed);
        peerEnded.store(false, std::memory_order_relaxed);
    }
};

// The slots, by fd: segments of 4096 allocated on first use and kept for the process's life.
static constexpr int kSegmentBits = 12;
static constexpr int kSegments = 256;   // fds below 1 << 20
static std::atomic<EpollFdSlot*> g_segments[kSegments];

// The first use of a segment, or an fd beyond the table.
static PHORM_NOINLINE EpollFdSlot& slotForSlow(int fd) {
    const int seg = fd >> kSegmentBits;
    if (fd < 0 || seg >= kSegments) throw std::runtime_error("io backend: an fd beyond the slot table");
    EpollFdSlot* s = g_segments[seg].load(std::memory_order_acquire);
    if (!s) {
        EpollFdSlot* fresh = new EpollFdSlot[size_t(1) << kSegmentBits];
        if (g_segments[seg].compare_exchange_strong(s, fresh, std::memory_order_acq_rel)) {
            s = fresh;
        } else {
            delete[] fresh;
        }
    }
    return s[fd & ((1 << kSegmentBits) - 1)];
}

// Inline: several lookups an op, each a load and an index once the segment exists.
static inline EpollFdSlot& slotFor(int fd) {
    const unsigned seg = static_cast<unsigned>(fd) >> kSegmentBits;   // a negative fd lands past the table
    if (seg < unsigned(kSegments)) {
        if (EpollFdSlot* s = g_segments[seg].load(std::memory_order_acquire)) return s[fd & ((1 << kSegmentBits) - 1)];
    }
    return slotForSlow(fd);
}

static int directionOf(ActorIoKind k) {
    return (k == ActorIoKind::Write || k == ActorIoKind::Connect) ? 1 : 0;
}

// The three list operations run under the slot's lock.
static void pushWaiter(EpollFdSlot& s, int dir, ActorIoOp* op) {
    op->next = nullptr;
    if (s.tail[dir]) s.tail[dir]->next = op; else s.head[dir] = op;
    s.tail[dir] = op;
    op->queued = true;
    addUnderSlotLock(s.waiting[dir], 1);
}

static ActorIoOp* popWaiter(EpollFdSlot& s, int dir) {
    ActorIoOp* op = s.head[dir];
    if (!op) return nullptr;
    s.head[dir] = op->next;
    if (!s.head[dir]) s.tail[dir] = nullptr;
    op->next = nullptr;
    op->queued = false;
    addUnderSlotLock(s.waiting[dir], -1);
    return op;
}

static bool unlinkWaiter(EpollFdSlot& s, int dir, ActorIoOp* op) {
    ActorIoOp* prev = nullptr;
    for (ActorIoOp* p = s.head[dir]; p; prev = p, p = p->next) {
        if (p != op) continue;
        if (prev) prev->next = p->next; else s.head[dir] = p->next;
        if (s.tail[dir] == p) s.tail[dir] = prev;
        p->next = nullptr;
        p->queued = false;
        addUnderSlotLock(s.waiting[dir], -1);
        return true;
    }
    return false;
}

// The fd is the backend's from now: its first wait registers it once, edge-triggered.
static void adoptFd(int fd) {
    EpollFdSlot& s = slotFor(fd);
    std::lock_guard<SlotLock> g(s.lock);
    s.owned = true;
    s.registered = false;
    s.forgetDrained();
}

// TCP_NODELAY on every connection, accepted or made: a small message would otherwise wait for the
// peer's ACK of the one before it under Nagle, and the peer holds that back about 40 ms.
static void noDelay(int fd) {
    int nodelay = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
}

// A socket an accept produced, made ready to serve and adopted as the backend's. Every accept
// path's, sync, actor and io_*_async alike.
static int acceptedSocket(int client) {
    noDelay(client);
    adoptFd(client);
    return client;
}

// A successful op on an fd others still wait on, in its direction: the edge that woke this one
// may have readied more than it took (two connections, one edge), and edge-triggered readiness
// does not say so again. The next waiter is woken to try (Go's baton).
static void passBaton(EpollFdSlot& s, int dir) {
    if (s.waiting[dir].load(std::memory_order_relaxed) == 0) return;
    ActorIoOp* next;
    {
        std::lock_guard<SlotLock> g(s.lock);
        next = popWaiter(s, dir);
    }
    if (next) actorIoComplete(next, kActorIoRetry);
}

// Arm (or re-arm) fd in the epoll interest list with the given event mask and data. Tries MOD
// first (the fd is usually already registered but disarmed after its last oneshot fire); falls
// back to ADD when the fd is not yet in the interest list.
static bool armFd(int epollFd, int fd, uint32_t events, uint64_t data, int& lastError) {
    epoll_event ee{};
    ee.events = events;
    ee.data.u64 = data;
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

// Perform the syscall a readiness event unblocked for an io_*_async op and package it as an
// IoCompletion matching the IOCP path's field conventions. Runs OUTSIDE the lock (the op was
// already removed from its map), so blocking is impossible -- the fd is ready.
static IoCompletion performEpollOp(const EpollOp& op, int& lastError) {
    IoCompletion c{};
    c.type = op.type;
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
                c.result.success = true;
                c.result.acceptedSocket = static_cast<SocketHandle>(acceptedSocket(client));
            }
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
        case IoOpType::CONNECT:
        case IoOpType::CLOSE:
        case IoOpType::EXTERNAL:
            throw std::logic_error("performEpollOp: not an io_*_async op type");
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

    // eventfd for wakeup(): a worker blocked in epoll_wait returns when another thread writes
    // here. Registered ONCE, edge-triggered, and never read (mio's form): every write is an edge,
    // and an edge is delivered to one waiter, as IOCP's PostQueuedCompletionStatus wakes one. So
    // a wake costs the write alone, where a one-shot arm cost a drain read and an epoll_ctl to
    // re-arm per wake. Writes that land before a waiter takes the edge coalesce into it, as they
    // did into the one-shot's. (The counter saturates only after 2^64 - 2 writes.)
    wakeEventFd_ = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (wakeEventFd_ < 0) {
        lastError_ = errno;
        close(epollFd_);
        epollFd_ = -1;
        return false;
    }
    if (!armFd(epollFd_, wakeEventFd_, EPOLLIN | EPOLLET, static_cast<uint64_t>(wakeEventFd_), lastError_)) {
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

    adoptFd(sock);
    return static_cast<SocketHandle>(sock);
}

SocketHandle IoBackend::doCreateSocket() {
    int sock = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    if (sock < 0) {
        lastError_ = errno;
        return INVALID_SOCKET_HANDLE;
    }
    adoptFd(sock);
    return static_cast<SocketHandle>(sock);
}

void IoBackend::doCloseSocket(SocketHandle socket) {
    if (socket == INVALID_SOCKET_HANDLE) return;
    int fd = static_cast<int>(socket);
    // Every actor waiting on the fd is released with ECANCELED: close() drops the fd from the
    // epoll set with NO event (unlike IOCP, where closesocket completes the pending op aborted),
    // so a waiter would otherwise never resume -- closing a listen socket to unblock its
    // acceptor (a server's shutdown) would leak the acceptor and hang waitForCompletion. The
    // generation moves under the slot's lock, so an actor between its try and its queueing sees
    // the close there instead of queueing on an fd number the next socket may take.
    ActorIoOp* released = nullptr;
    {
        EpollFdSlot& s = slotFor(fd);
        std::lock_guard<SlotLock> g(s.lock);
        s.gen.fetch_add(1, std::memory_order_acq_rel);
        s.owned = false;
        s.registered = false;
        s.forgetDrained();
        for (int d = 0; d < 2; ++d) {
            while (ActorIoOp* op = popWaiter(s, d)) {
                op->next = released;
                released = op;
            }
        }
    }
    // The io_*_async ops parked on it the same way, as synthetic ECANCELED completions.
    bool wake = false;
    {
        auto lock = ioMutexLock(ioMutex_);
        auto cancelOne = [&](const EpollOp& o) {
            IoCompletion c{};
            c.type = o.type;
            c.result.socket = o.socket;
            c.result.success = false;
            c.result.errorCode = ECANCELED;
            pendingCompletions_.push_back(c);
            pendingAny_.store(true, std::memory_order_release);
            wake = true;
        };
        if (auto it = readOps_.find(fd); it != readOps_.end()) {
            for (const EpollOp& o : it->second) cancelOne(o);
            readOps_.erase(it);
        }
        if (auto it = writeOps_.find(fd); it != writeOps_.end()) {
            cancelOne(it->second);
            writeOps_.erase(it);
        }
    }
    // close() removes the fd from the epoll set (no dup outstanding), so no EPOLL_CTL_DEL is
    // needed. Closed before the waiters are woken, so the fd is already gone when they run.
    close(fd);
    while (released) {
        ActorIoOp* op = released;
        released = op->next;
        op->next = nullptr;
        actorIoComplete(op, -static_cast<int64_t>(ECANCELED));
    }
    if (wake) doWakeup();
}

// Undo the most recent push_back on an fd's read queue, dropping the fd's entry if that
// emptied it: `readOps_.count(fd)` is what the re-arm decision reads as "this fd has a pending
// read", and an fd left mapped to an empty queue would answer yes forever. Caller must hold
// ioMutex_.
void IoBackend::popBackReadOp(int fd) {
    auto it = readOps_.find(fd);
    if (it == readOps_.end()) return;
    if (!it->second.empty()) it->second.pop_back();
    if (it->second.empty()) readOps_.erase(it);
}

// The io_*_async API's arm mask for `fd`: EPOLLONESHOT and each direction with an op pending.
// Caller holds ioMutex_.
static uint32_t asyncArmMask(bool reads, bool writes) {
    return EPOLLONESHOT | (reads ? uint32_t(EPOLLIN) : 0u) | (writes ? uint32_t(EPOLLOUT) : 0u);
}

bool IoBackend::doSubmitAccept(SocketHandle listenSocket) {
    int fd = static_cast<int>(listenSocket);
    auto lock = ioMutexLock(ioMutex_);
    EpollOp op{};
    op.type = IoOpType::ACCEPT;
    op.socket = listenSocket;
    // QUEUE, do not replace: another caller may already be accepting on this listener.
    readOps_[fd].push_back(op);
    if (!armFd(epollFd_, fd, asyncArmMask(true, writeOps_.count(fd) != 0), static_cast<uint64_t>(fd), lastError_)) {
        popBackReadOp(fd);
        return false;
    }
    return true;
}

bool IoBackend::doSubmitRead(SocketHandle socket, void* buffer, size_t bufferSize) {
    int fd = static_cast<int>(socket);
    auto lock = ioMutexLock(ioMutex_);
    EpollOp op{};
    op.type = IoOpType::READ;
    op.socket = socket;
    op.buffer = static_cast<char*>(buffer);
    op.bufferSize = bufferSize;
    readOps_[fd].push_back(op);
    if (!armFd(epollFd_, fd, asyncArmMask(true, writeOps_.count(fd) != 0), static_cast<uint64_t>(fd), lastError_)) {
        popBackReadOp(fd);
        return false;
    }
    return true;
}

bool IoBackend::doSubmitWrite(SocketHandle socket, const void* buffer, size_t bufferSize) {
    int fd = static_cast<int>(socket);
    auto lock = ioMutexLock(ioMutex_);
    EpollOp op{};
    op.type = IoOpType::WRITE;
    op.socket = socket;
    op.buffer = const_cast<char*>(static_cast<const char*>(buffer));
    op.bufferSize = bufferSize;
    writeOps_[fd] = op;
    if (!armFd(epollFd_, fd, asyncArmMask(readOps_.count(fd) != 0, true), static_cast<uint64_t>(fd), lastError_)) {
        writeOps_.erase(fd);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// An actor's operation
// ---------------------------------------------------------------------------

// `fd` readable / writable now (or hung up, or in error: the syscall after reports which).
static bool fdReadyNow(int fd, short events) {
    pollfd p{fd, events, 0};
    return ::poll(&p, 1, 0) == 1 && p.revents != 0;
}

// Not a socket (a pipe, a tty): it cannot take MSG_DONTWAIT, so ask first, and move bytes only
// once it is ready. The count, or -errno.
static PHORM_NOINLINE int64_t transferNotSocket(int fd, void* buf, size_t size, bool write) {
    for (;;) {
        if (!fdReadyNow(fd, write ? POLLOUT : POLLIN)) return -static_cast<int64_t>(EAGAIN);
        const ssize_t m = write ? ::write(fd, buf, size) : ::read(fd, buf, size);
        if (m >= 0) return m;
        if (errno != EINTR) return -static_cast<int64_t>(errno);
    }
}

// The syscall's result: the count, or -errno. EINTR is retried.
static int64_t transferNow(int fd, void* buf, size_t size, bool write) {
    for (;;) {
        // recv / send with MSG_DONTWAIT, not read / write on an O_NONBLOCK fd: a socket from the
        // sync accept or connect is blocking and can reach an actor, and its O_NONBLOCK cannot
        // be flipped (the sync waits branch on it, and TLS reads the fd itself).
        const ssize_t n = write ? ::send(fd, buf, size, MSG_DONTWAIT) : ::recv(fd, buf, size, MSG_DONTWAIT);
        if (n >= 0) return n;
        if (errno == EINTR) continue;
        if (errno != ENOTSOCK) return -static_cast<int64_t>(errno);
        return transferNotSocket(fd, buf, size, write);
    }
}

// A try of an accept, a connect or a readiness wait: the count / socket / 0, or -errno. Its own
// function so the reads and writes, nearly every try, keep a small frame.
static PHORM_NOINLINE int64_t tryOtherNow(int fd, const ActorIoArgs& args) {
    switch (args.kind) {
        case ActorIoKind::Accept: {
            int client;
            do { client = accept4(fd, nullptr, nullptr, SOCK_NONBLOCK); } while (client < 0 && errno == EINTR);
            if (client < 0) return -static_cast<int64_t>(errno);
            return acceptedSocket(client);
        }
        case ActorIoKind::Connect: {
            // The first try starts the connect; a later one (after a write edge) reads its result.
            int soErr = 0;
            socklen_t len = sizeof(soErr);
            if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &soErr, &len) == 0 && soErr != 0) return -static_cast<int64_t>(soErr);
            sockaddr_in addr = {};
            if (!resolveIpv4(args.host, args.port, addr)) return -static_cast<int64_t>(EINVAL);
            noDelay(fd);
            if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0 || errno == EISCONN) return fd;
            if (errno == EINPROGRESS || errno == EALREADY || errno == EINTR) return -static_cast<int64_t>(EAGAIN);
            return -static_cast<int64_t>(errno);
        }
        case ActorIoKind::Ready:
            return fdReadyNow(fd, POLLIN) ? 0 : -static_cast<int64_t>(EAGAIN);
        case ActorIoKind::Read:
        case ActorIoKind::Write:
            break;
    }
    throw std::logic_error("tryOtherNow: a read or write, which transferNow tries");
}

// A try's bookkeeping before its syscall: the op names the fd, and notes its generation and its
// direction's edge count BEFORE the syscall, so an edge from here on is either seen by the
// syscall or makes the submit try again.
static inline EpollFdSlot& beginTry(ActorIoOp* op, int fd, ActorIoKind kind) {
    EpollFdSlot& s = slotFor(fd);
    op->fd = fd;
    op->kind = kind;
    op->gen = s.gen.load(std::memory_order_acquire);
    op->edge = s.edges[directionOf(kind)].load(std::memory_order_acquire);
    return s;
}

// And after it: a success passes the baton to the fd's next waiter, a would-block (normalized to
// -EAGAIN) is counted. The result, normalized.
static inline int64_t endTry(EpollFdSlot& s, ActorIoKind kind, int64_t r) {
    if (r >= 0) {
        if (kind == ActorIoKind::Read) ioStatCount(IoStat::ReadInline);
        if (kind == ActorIoKind::Write) ioStatCount(IoStat::WriteInline);
        passBaton(s, directionOf(kind));
        return r;
    }
    if (r == -static_cast<int64_t>(EAGAIN) || r == -static_cast<int64_t>(EWOULDBLOCK)) {
        ioStatCount(IoStat::TryWouldBlock);
        return -static_cast<int64_t>(EAGAIN);
    }
    return r;
}

int64_t IoBackend::actorTransferTry(ActorIoOp* op, int fd, void* buf, size_t size, bool write) {
    const ActorIoKind kind = write ? ActorIoKind::Write : ActorIoKind::Read;
    const int dir = write ? 1 : 0;
    EpollFdSlot& s = beginTry(op, fd, kind);
    // Drained at this very edge: the syscall could only say EAGAIN.
    if (s.drainedAt[dir].load(std::memory_order_relaxed) == op->edge + 1) {
        ioStatCount(IoStat::TrySkipped);
        return -static_cast<int64_t>(EAGAIN);
    }
    const int64_t r = endTry(s, kind, transferNow(fd, buf, size, write));
    // Fewer bytes than asked: the fd had no more at that moment. Not on 0 (end of stream: a read
    // there answers 0 again, and no edge would come to wake one that waited instead), nor once the
    // peer has ended, whose edge may be the one these bytes came with.
    if (r > 0 && static_cast<size_t>(r) < size && !s.peerEnded.load(std::memory_order_relaxed))
        s.drainedAt[dir].store(op->edge + 1, std::memory_order_relaxed);
    return r;
}

ActorIoBegin IoBackend::doActorTry(ActorIoOp* op, const ActorIoArgs& args, int64_t* result) {
    const int fd = static_cast<int>(args.sock);
    int64_t r;
    if (args.kind == ActorIoKind::Read || args.kind == ActorIoKind::Write) {
        r = actorTransferTry(op, fd, args.buf, args.size, args.kind == ActorIoKind::Write);
    } else {
        EpollFdSlot& s = beginTry(op, fd, args.kind);
        r = endTry(s, args.kind, tryOtherNow(fd, args));
    }
    if (r == -static_cast<int64_t>(EAGAIN)) return ActorIoBegin::Pending;
    *result = r;
    return ActorIoBegin::Done;
}

ActorIoBegin IoBackend::doActorSubmit(ActorIoOp* op, const ActorIoArgs& args, int64_t* result) {
    const int dir = directionOf(args.kind);
    EpollFdSlot& s = slotFor(op->fd);
    std::lock_guard<SlotLock> g(s.lock);
    if (s.gen.load(std::memory_order_relaxed) != op->gen) {
        // Closed since the try.
        *result = -static_cast<int64_t>(ECANCELED);
        return ActorIoBegin::Done;
    }
    const uint64_t data = kSlotTag | (uint64_t(op->gen) << 32) | uint32_t(op->fd);
    if (s.owned && !s.registered) {
        // Once, for both directions, edge-triggered. Registering reports the fd's state at that
        // moment, so readiness that came before it is not lost.
        epoll_event ee{};
        ee.events = EPOLLIN | EPOLLOUT | EPOLLRDHUP | EPOLLET;
        ee.data.u64 = data;
        ioStatCount(IoStat::EpollCtl);
        ioStatCount(IoStat::EpollCtlAdd);
        if (epoll_ctl(epollFd_, EPOLL_CTL_ADD, op->fd, &ee) < 0 && errno != EEXIST) {
            *result = -static_cast<int64_t>(errno);
            return ActorIoBegin::Done;
        }
        s.registered = true;
    }
    if (s.edges[dir].load(std::memory_order_relaxed) != op->edge) return ActorIoBegin::Retry;
    actorIoHold(op);
    pushWaiter(s, dir, op);
    if (!s.owned) {
        // A foreign fd, armed for this wait (level-triggered, one shot), with both directions'
        // waiters in the mask.
        const uint32_t events = EPOLLONESHOT | (s.head[0] ? uint32_t(EPOLLIN | EPOLLRDHUP) : 0u) |
                                (s.head[1] ? uint32_t(EPOLLOUT) : 0u);
        int err = 0;
        if (!armFd(epollFd_, op->fd, events, data, err)) {
            unlinkWaiter(s, dir, op);
            actorIoUnhold(op);
            *result = -static_cast<int64_t>(err);
            return ActorIoBegin::Done;
        }
    }
    return ActorIoBegin::Pending;
}

bool IoBackend::doActorWithdraw(ActorIoOp* op) {
    EpollFdSlot& s = slotFor(op->fd);
    {
        std::lock_guard<SlotLock> g(s.lock);
        if (!op->queued || !unlinkWaiter(s, directionOf(op->kind), op)) return false;
    }
    // Nothing was moved: a readiness wait carries no bytes, so giving it up loses none.
    actorIoUnhold(op);
    return true;
}

void IoBackend::doActorAbandonAtShutdown(const std::vector<ActorIoOp*>& ops) {
    // The workers are joined: no wake is in flight, and a queued op is only a list entry.
    for (ActorIoOp* op : ops) {
        EpollFdSlot& s = slotFor(op->fd);
        std::lock_guard<SlotLock> g(s.lock);
        if (op->queued) unlinkWaiter(s, directionOf(op->kind), op);
        op->pending.store(false, std::memory_order_release);
    }
}

// Release the actors parked on this token now instead of at their deadline. The token is the
// fd here: phorm_io_park_prepare hands it back unchanged, there being nothing to prepare for a
// reactor. They report ECANCELED, as an fd's close does.
bool IoBackend::doCancelExternal(int64_t token) {
    const int fd = static_cast<int>(token);
    ActorIoOp* released = nullptr;
    {
        EpollFdSlot& s = slotFor(fd);
        std::lock_guard<SlotLock> g(s.lock);
        while (ActorIoOp* op = popWaiter(s, 0)) {
            op->next = released;
            released = op;
        }
    }
    const bool any = released != nullptr;
    while (released) {
        ActorIoOp* op = released;
        released = op->next;
        op->next = nullptr;
        actorIoComplete(op, -static_cast<int64_t>(ECANCELED));
    }
    return any;
}

bool IoBackend::cancelSocketIo(SocketHandle sock) {
    if (sock == INVALID_SOCKET_HANDLE) return false;
    // shutdown, not close: the descriptor stays its owner's to close, so it cannot be reused
    // under a reader. A waiting reader sees the fd readable at end of stream; a blocking recv
    // (OpenSSL's) returns 0.
    return ::shutdown(static_cast<int>(sock), SHUT_RDWR) == 0;
}

// ---------------------------------------------------------------------------
// Sync paths
// ---------------------------------------------------------------------------

// Milliseconds a wait in `events`' direction may take, from the fd's own
// SO_RCVTIMEO/SO_SNDTIMEO, or -1 for "no bound". The kernel option is the only
// source of truth: net.phorm's set_recv_timeout calls setsockopt directly, so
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
        if (clientFd >= 0) return static_cast<SocketHandle>(acceptedSocket(clientFd));
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (waitFdReady(fd, POLLIN)) continue;
        }
        lastError_ = errno;
        return INVALID_SOCKET_HANDLE;
    }
}

int64_t IoBackend::syncRead(SocketHandle socket, void* buffer, size_t size) {
    const int fd = static_cast<int>(socket);
    for (;;) {
        ssize_t result = read(fd, buffer, size);
        if (result >= 0) return static_cast<int64_t>(result);
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (waitFdReady(fd, POLLIN)) continue;
        }
        return -static_cast<int64_t>(errno);
    }
}

int64_t IoBackend::syncWrite(SocketHandle socket, const void* buffer, size_t size) {
    const int fd = static_cast<int>(socket);
    for (;;) {
        ssize_t result = write(fd, buffer, size);
        if (result >= 0) return static_cast<int64_t>(result);
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (waitFdReady(fd, POLLOUT)) continue;
        }
        return -static_cast<int64_t>(errno);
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

    noDelay(sock);
    if (::connect(sock, (sockaddr*)&serverAddr, sizeof(serverAddr)) < 0) {
        lastError_ = errno;
        close(sock);
        return INVALID_SOCKET_HANDLE;
    }

    adoptFd(sock);
    return static_cast<SocketHandle>(sock);
}

// ---------------------------------------------------------------------------
// The poll
// ---------------------------------------------------------------------------

// The wakeup() events this thread's last poll took (lastPollWakes).
static thread_local int t_pollWakes = 0;

int IoBackend::lastPollWakes() { return t_pollWakes; }

int IoBackend::doPoll(std::vector<IoCompletion>& completions, int timeoutMs) {
    completions.clear();
    t_pollWakes = 0;

    // Hand back any synthetic completions queued by doCloseSocket (cancelled ops
    // on a closed fd) before blocking: a closed fd never produces an epoll event,
    // so waiting for one would strand the waiter. Return them immediately.
    // The lock only when the flag says there is something (a push that sets it after this load
    // is followed by a wake, so the next poll takes it).
    static const bool flagged = kIoPendingFlag.asBool();
    if (!flagged || pendingAny_.load(std::memory_order_acquire)) {
        auto lock = ioMutexLock(ioMutex_);
        if (!pendingCompletions_.empty()) {
            pendingAny_.store(false, std::memory_order_relaxed);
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
        ioStatAdd(IoStat::PollCalls, 1);
        ioStatAdd(IoStat::PollCycles, tReady - tWait);
        if (n > 0) ioStatAdd(IoStat::PollEvents, static_cast<uint64_t>(n));
        else if (n == 0) ioStatAdd(IoStat::PollEmpty, 1);
    }
    if (n < 0) {
        if (errno == EINTR) return 0;
        lastError_ = errno;
        return -1;
    }

    completions.reserve(n);
    for (int i = 0; i < n; i++) {
        const uint64_t data = events[i].data.u64;
        const uint32_t ev = events[i].events;

        if (data & kSlotTag) {
            // An actor's fd: count the edge, wake the front waiter of each ready direction. The
            // waiter does the syscall itself.
            const int fd = static_cast<int>(data & 0xFFFFFFFFu);
            const uint32_t gen = static_cast<uint32_t>((data >> 32) & 0x7FFFFFFFu);
            const bool ready[2] = {(ev & (EPOLLIN | EPOLLERR | EPOLLHUP | EPOLLRDHUP)) != 0,
                                   (ev & (EPOLLOUT | EPOLLERR | EPOLLHUP)) != 0};
            ActorIoOp* woken[2] = {nullptr, nullptr};
            {
                EpollFdSlot& s = slotFor(fd);
                std::lock_guard<SlotLock> g(s.lock);
                if (s.gen.load(std::memory_order_relaxed) != gen) continue;   // closed since
                if (ev & (EPOLLRDHUP | EPOLLHUP | EPOLLERR)) s.peerEnded.store(true, std::memory_order_relaxed);
                for (int d = 0; d < 2; ++d) {
                    if (!ready[d]) continue;
                    addUnderSlotLock(s.edges[d], uint64_t(1));
                    woken[d] = popWaiter(s, d);
                }
                if (!s.owned && (s.head[0] || s.head[1])) {
                    // A foreign fd's one shot is spent: armed again for the waiters left.
                    const uint32_t again = EPOLLONESHOT | (s.head[0] ? uint32_t(EPOLLIN | EPOLLRDHUP) : 0u) |
                                           (s.head[1] ? uint32_t(EPOLLOUT) : 0u);
                    armFd(epollFd_, fd, again, data, lastError_);
                }
            }
            for (ActorIoOp* op : woken) {
                if (!op) continue;
                if (stats) {
                    IoCompletionStamp& stamp = ioStatCurrentCompletion();
                    stamp.tReady = tReady;
                    stamp.tDone = ioStatNow();
                    stamp.pollThread = ioStatThread();
                }
                actorIoComplete(op, kActorIoRetry);
                if (stats) ioStatCurrentCompletion() = IoCompletionStamp{};
            }
            continue;
        }

        const int fd = static_cast<int>(data);
        if (fd == wakeEventFd_) {
            ++t_pollWakes;   // a wakeup(): it only had to end the wait (never read; initialize says why)
            continue;
        }

        // An io_*_async op. EPOLLERR/EPOLLHUP unblock whichever direction is pending so the
        // caller sees the failure (the syscall in performEpollOp then reports it).
        bool fireRead  = (ev & (EPOLLIN  | EPOLLERR | EPOLLHUP)) != 0;
        bool fireWrite = (ev & (EPOLLOUT | EPOLLERR | EPOLLHUP)) != 0;

        EpollOp rop{}, wop{};
        bool haveR = false, haveW = false;
        {
            auto lock = ioMutexLock(ioMutex_);
            if (fireRead) {
                auto it = readOps_.find(fd);
                if (it != readOps_.end() && !it->second.empty()) {
                    // ONE op per readiness event, oldest first: readiness says a single
                    // operation can proceed. Any that remain keep the fd armed below.
                    rop = it->second.front(); haveR = true;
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
            if (stillR || stillW) armFd(epollFd_, fd, asyncArmMask(stillR, stillW), static_cast<uint64_t>(fd), lastError_);
        }

        if (haveR) {
            IoCompletion c = performEpollOp(rop, lastError_);
            ioStatCount(IoStat::OpSyscalls);
            // A wake that found nothing is not a failure once an fd can have several ops: another
            // may already have taken the connection or the bytes. Requeue at the FRONT -- this op
            // was next in line -- and re-arm so the next event reaches it.
            const bool wouldBlock = !c.result.success &&
                                    (c.result.errorCode == EAGAIN || c.result.errorCode == EWOULDBLOCK);
            if (wouldBlock) {
                ioStatCount(IoStat::OpEagainRequeue);
                auto lock = ioMutexLock(ioMutex_);
                readOps_[fd].push_front(rop);
                armFd(epollFd_, fd, asyncArmMask(true, writeOps_.count(fd) != 0), static_cast<uint64_t>(fd),
                      lastError_);
            } else {
                completions.push_back(c);
            }
        }
        if (haveW) {
            IoCompletion c = performEpollOp(wop, lastError_);
            ioStatCount(IoStat::OpSyscalls);
            completions.push_back(c);
        }
    }

    return static_cast<int>(completions.size());
}

void IoBackend::doWakeup() {
    if (wakeEventFd_ < 0) return;
    uint64_t one = 1;
    ioStatCount(IoStat::WakeupPosts);
    ssize_t w = write(wakeEventFd_, &one, sizeof(one));
    (void)w;  // best-effort: if the counter is saturated the pending wake suffices
}

#endif // !_WIN32
