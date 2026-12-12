#pragma once

// Unified I/O Backend (Singleton) -- INTERFACE ONLY.
// Platform implementations live in sibling .cpp files (one compiles per platform):
//   io_backend_iocp.cpp   (#ifdef _WIN32)  -- Windows IOCP / Winsock2 proactor
//   io_backend_epoll.cpp  (#ifndef _WIN32) -- Linux epoll proactor-over-reactor
// The header keeps only the common types, the platform member state (behind
// #ifdef -- the two backends need different state), and the thin static
// forwarders; every method with real logic is declared here and defined in the
// matching platform .cpp.

#include <atomic>        // nextOpId's counter
#include <cstdint>
#include <cstdio>        // snprintf -- resolveIpv4's port string
#include <cstring>       // strerror (libstdc++ does not pull it in transitively); memcpy
#include <memory>
#include <vector>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <mutex>
#include <string>
#include <utility>       // std::pair: the quarantine

// Platform headers
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <WinSock2.h>
#include <WS2tcpip.h>
#include <MSWSock.h>
#include <Windows.h>
#pragma comment(lib, "Ws2_32.lib")
// Undefine Windows macros that conflict with common identifiers
#undef ERROR
#undef WARNING
#undef min
#undef max
#else
// The epoll implementation lives in io_backend_epoll.cpp, but the socket types
// used in the public signatures (and pulled in transitively by dependents such
// as runtime_io.cpp) are declared here, mirroring the WinSock2 drag above.
#include <sys/socket.h>
#include <sys/epoll.h>
#include <netinet/in.h>
#include <netdb.h>       // getaddrinfo -- resolveIpv4
#include <arpa/inet.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#endif

// =============================================================================
// Common Types
// =============================================================================

using SocketHandle = int64_t;

// The IPv4 address a listen socket binds: dotted-quad `address`, `port`. False for a
// missing or malformed address.
inline bool listenAddressIpv4(const char* address, uint16_t port, sockaddr_in& addr) {
    addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    return address && inet_pton(AF_INET, address, &addr.sin_addr) == 1;
}

// The address a connect goes to: `host` (a DNS NAME or a literal IPv4 address) and `port`,
// through getaddrinfo. False when it does not resolve; the caller reports its platform's code.
//
// Not `inet_pton` alone: it parses a literal address and nothing else, so every hostname
// would come back EINVAL and there would be no DNS at all.
//
// getaddrinfo accepts a literal address too, so the IP case needs no separate branch. Still
// AF_INET: IPv6 is a wider change (both backends hardcode it, and the sockaddr_in plumbing
// assumes v4), and asking for AF_UNSPEC would hand back a v6 result this struct cannot carry.
inline bool resolveIpv4(const char* host, uint16_t port, sockaddr_in& out) {
    addrinfo hints = {};
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    char portStr[8];
    std::snprintf(portStr, sizeof(portStr), "%u", static_cast<unsigned>(port));

    addrinfo* res = nullptr;
    if (getaddrinfo(host, portStr, &hints, &res) != 0 || !res) {
        if (res) freeaddrinfo(res);
        return false;
    }
    std::memcpy(&out, res->ai_addr, sizeof(sockaddr_in));
    freeaddrinfo(res);
    return true;
}
constexpr SocketHandle INVALID_SOCKET_HANDLE = -1;

enum class IoOpType {
    ACCEPT,
    READ,
    WRITE,
    CONNECT,
    CLOSE,
    // An operation the CALLER issues itself against an OVERLAPPED this backend
    // supplies (Windows), or a bare readiness wait on an fd (Linux). The
    // backend deliberately does not know what I/O it is: a directory watch, a
    // pipe read and a device ioctl are all this one type, which is what keeps
    // ReadDirectoryChangesW and friends in the library where they belong.
    EXTERNAL
};

struct IoResult {
    bool success = false;
    int64_t bytesTransferred = 0;
    int errorCode = 0;
    SocketHandle acceptedSocket = INVALID_SOCKET_HANDLE;  // For ACCEPT: the new client socket
    SocketHandle socket = INVALID_SOCKET_HANDLE;          // The socket this operation was on
};

// A completion of the io_*_async API, handed back by poll() for io_poll to read.
struct IoCompletion {
    IoOpType type;
    IoResult result;
};

// =============================================================================
// An actor's I/O operation
// =============================================================================
//
// THE ONE OPERATION AN ACTOR HAS IN FLIGHT, embedded in its RuntimeActor (actor_runtime.h). One
// suffices: an actor parks on its op, and an op it gives up on (a message or a deadline won) is
// waited for before the next. So the record needs no allocation, and its address names it.
//
// The op HOLDS A REFERENCE ON ITS ACTOR while the backend has it (actorIoHold, runtime_io.cpp),
// so a completion reaches the actor directly: no lookup, no generation, no lock. Only the
// actor cancels its own op (actorWithdraw), or the holder reclaiming it once it is dead.
// docs/plans/actor_io_linux.md, "Steps 2 + 3".

struct RuntimeActor;

enum class ActorIoKind : uint8_t {
    Accept,
    Read,
    Write,
    Connect,
    // Wait for a caller-owned handle: its overlapped I/O to complete (Windows: the token is an
    // OVERLAPPED from prepareExternal) or its fd to be readable (Linux: the token is the fd).
    Ready,
};

// What an actor op asks for. `sock` is the token for Ready; host / port are Connect's.
struct ActorIoArgs {
    ActorIoKind kind;
    SocketHandle sock;
    void* buf;
    size_t size;
    const char* host;
    uint16_t port;
};

// What a try or a submit did: finished (the result is in *result: bytes, a socket, or -error),
// handed to the backend (a completion will call actorIoComplete), or -- Linux -- a readiness
// edge arrived between the try and the queueing, so try again.
enum class ActorIoBegin : uint8_t { Done, Pending, Retry };

// A completion's result for a Linux readiness wake: the fd is ready, the actor does the syscall.
constexpr int64_t kActorIoRetry = INT64_MIN;

#ifdef _WIN32

// Told apart from an IoOperation by the word after the OVERLAPPED, for a packet on a socket.
constexpr uint32_t kActorIoTag = 0x4F497661u;     // "avIO"
constexpr uint32_t kBackendIoTag = 0x4F496B62u;   // "bkIO"

struct ActorIoOp {
    OVERLAPPED ov;                // first: the poller recovers the op from the packet's OVERLAPPED
    uint32_t tag = kActorIoTag;
    ActorIoKind kind = ActorIoKind::Read;
    // The owner cancelled this op; and a cancelled read came back with its bytes anyway, after
    // which Windows can complete the socket's following receives aborted though nothing cancelled
    // them -- those aborts, until a read completes, and only they, are read again (runtime_io.cpp).
    bool cancelled = false;
    bool cancelLost = false;
    std::atomic<bool> pending{false};   // the backend has it (and its reference on the actor)
    RuntimeActor* owner = nullptr;
    SOCKET sock = INVALID_SOCKET;
    SOCKET acceptSock = INVALID_SOCKET;
    void* external = nullptr;     // Ready: the IoOperation its token names
    char acceptBuffer[2 * (sizeof(sockaddr_in6) + 16)] = {};
};

// The io_*_async API's per-operation context, and the persistent channel an EXTERNAL handle
// gets from prepareExternal. OVERLAPPED first, the tag after it, as ActorIoOp.
struct IoOperation {
    OVERLAPPED overlapped;
    uint32_t tag = kBackendIoTag;
    IoOpType type;
    SOCKET socket;
    // Set instead of `socket` for EXTERNAL. Kept as its own field rather than
    // punning through `socket`: the two are the same width, which is exactly
    // why a pun would let a non-socket handle reach WSAGetOverlappedResult
    // with no diagnostic.
    HANDLE fileHandle;
    // EXTERNAL only. The caller issues its I/O and only THEN parks, so a
    // completion can arrive before there is anyone to hand it to. The result is
    // buffered here in that window and collected by the eventual waiter; without
    // it, an I/O that completed quickly would park an actor forever.
    bool completed;
    int64_t extResult;
    // EXTERNAL only: the actor parked on this handle's I/O, or null.
    ActorIoOp* waiter;
    // A socket op that completed inside its submit, its packet queued by the backend (no error).
    bool completedInline;
    // Released while an I/O was still in flight. The op cannot be freed at that
    // moment -- the kernel still owns the OVERLAPPED -- so it stays registered
    // and doPoll destroys it when the cancellation lands.
    bool released;
    SOCKET acceptSocket;    // For accept operations
    char* buffer;
    size_t bufferSize;
    char acceptBuffer[2 * (sizeof(sockaddr_in6) + 16)];  // AcceptEx buffer
};

#else

struct ActorIoOp {
    ActorIoOp* next = nullptr;    // its fd slot's waiter list
    int fd = -1;
    uint32_t gen = 0;             // the slot's generation when the op began: a close moves it
    uint64_t edge = 0;            // the slot's edge count for the op's direction, before its try
    ActorIoKind kind = ActorIoKind::Read;
    bool queued = false;          // on its slot's list (under the slot's lock)
    std::atomic<bool> pending{false};   // the backend has it (and its reference on the actor)
    RuntimeActor* owner = nullptr;
};

// The io_*_async API's op for the epoll proactor emulation. One in-flight op per
// (fd, direction): read/accept wait on EPOLLIN, write on EPOLLOUT.
// io_backend_epoll.cpp keeps two fd->EpollOp maps (in / out).
struct EpollOp {
    IoOpType type;
    SocketHandle socket;
    char* buffer;
    size_t bufferSize;
};

#endif

// Defined in runtime_io.cpp; the backends call them for an actor op.
// The op is about to be the backend's: a reference on its actor, and `pending`.
void actorIoHold(ActorIoOp* op);
// The backend gave it back without a completion (an inline result, a withdrawal): the reverse.
void actorIoUnhold(ActorIoOp* op);
// Its completion: the result to the actor, the actor woken, the reference dropped.
void actorIoComplete(ActorIoOp* op, int64_t result);

// =============================================================================
// IoBackend Singleton
// =============================================================================

class IoBackend {
public:
    IoBackend(const IoBackend&) = delete;
    IoBackend& operator=(const IoBackend&) = delete;

    // Access the singleton instance (lazy-initialized on first use).
    static IoBackend& instance() {
        static IoBackend inst;
        return inst;
    }

    // ==========================================================================
    // Lifecycle
    // ==========================================================================

    static bool ensureInitialized() { return instance().initialize(); }
    bool isInitialized() const { return initialized_; }

    // ==========================================================================
    // Static convenience wrappers (delegate to the singleton)
    // ==========================================================================

    // The pending-connection queue depth a listener asks for when the caller has
    // no reason to want a different one. Named rather than left as a default
    // argument so every listen site states the depth it is choosing. Deep enough
    // for a burst a busy acceptor has not reached yet -- every client reconnecting
    // after a restart -- which 128 was not (a load run's 160 new connections were
    // refused from the 129th). The OS clamps it: Linux to net.core.somaxconn,
    // Windows (asked through SOMAXCONN_HINT) to 200..65535.
    static constexpr int kDefaultListenBacklog = 4096;

    // A listener binds one interface, a NUMERIC IPv4 address ("0.0.0.0" = every one).
    // Loopback is reachable only locally, which is also why it raises no Windows
    // firewall prompt -- what a test server wants.
    static constexpr const char* kListenLoopback = "127.0.0.1";

    // Fails (INVALID_SOCKET_HANDLE, getLastError = EINVAL / WSAEINVAL) for an address that
    // is not a numeric IPv4 one: a listener binds an interface, not a name to resolve.
    static SocketHandle createListenSocket(const char* address, uint16_t port, int backlog) {
        return instance().doCreateListenSocket(address, port, backlog);
    }
    static SocketHandle createSocket() { return instance().doCreateSocket(); }
    static void closeSocket(SocketHandle socket) { instance().doCloseSocket(socket); }

    // The io_*_async API: submit, and collect the completion from poll(). For a program driving
    // its own loop with io_poll, not for an actor (an actor's I/O is the actor ops below).
    static bool submitAccept(SocketHandle listenSocket) {
        return instance().doSubmitAccept(listenSocket);
    }
    static bool submitRead(SocketHandle socket, void* buffer, size_t bufferSize) {
        return instance().doSubmitRead(socket, buffer, bufferSize);
    }

    // ==========================================================================
    // An actor's operation (ActorIoOp above; runtime_io.cpp's actorIoStep drives them)
    // ==========================================================================
    //
    // Try it now, without waiting: Linux issues the syscall (recv / send / accept, a connect's
    // result, a token fd's readiness) and is Done unless it would block, noting the fd's edge
    // count first for the submit's recheck. Windows has nothing to try apart from the submit
    // itself and answers Pending.
    static ActorIoBegin actorTry(ActorIoOp* op, const ActorIoArgs& args, int64_t* result) {
        return instance().doActorTry(op, args, result);
    }
#ifndef _WIN32
    // Linux: actorTry's read or write half, for the read and write calls' own fast path: the
    // count, or -errno, -EAGAIN when it would block. A result rather than an out-parameter, and no
    // singleton (the try touches no backend member), so its callers keep a small frame.
    static int64_t actorTransferTry(ActorIoOp* op, int fd, void* buf, size_t size, bool write);
#endif
    // Hand it to the backend; the actor has armed its wait first. Windows issues the overlapped
    // call and is Done when it completed inline (a socket skips the port on success); Linux
    // queues the waiter on the fd's slot, or answers Retry when an edge arrived since the try.
    static ActorIoBegin actorSubmit(ActorIoOp* op, const ActorIoArgs& args, int64_t* result) {
        return instance().doActorSubmit(op, args, result);
    }
    // The owner gives up on its pending op (a message or its deadline won; or it is dead). True:
    // withdrawn, no completion will come. False: one will (Windows always: the cancelled op
    // completes, aborted or with what it already moved), and the owner waits for it.
    static bool actorWithdraw(ActorIoOp* op) { return instance().doActorWithdraw(op); }
    // Shutdown, the workers joined: the given ops are withdrawn, and the kernel is done with
    // each (Windows: their packets taken off the port), before their actors are freed.
    static void actorAbandonAtShutdown(const std::vector<ActorIoOp*>& ops) {
        instance().doActorAbandonAtShutdown(ops);
    }

    // ==========================================================================
    // Caller-issued operations
    // ==========================================================================
    //
    // The primitive a LIBRARY needs in order to park on I/O this backend knows
    // nothing about. Windows and Linux differ in shape because the platforms
    // do: IOCP is a proactor (the caller starts the I/O and the completion
    // arrives), epoll is a reactor (readiness arrives and the caller then does
    // the I/O). Papering over that would mean this layer performing the read,
    // which is precisely the knowledge it must not have.
    //
    // PLATFORM REACH DIFFERS and callers must know it: IOCP takes any handle
    // opened FILE_FLAG_OVERLAPPED, so files and pipes both work. epoll takes
    // any POLLABLE fd -- pipes, inotify, eventfd, timerfd -- but a REGULAR FILE
    // is never pollable (it always reports ready), so file reads cannot park on
    // Linux and stay synchronous there until io_uring.

#ifdef _WIN32
    // Hand out an OVERLAPPED bound to this backend's completion port for
    // `handle`, for the caller to pass to a Win32 overlapped API of its own
    // choosing. The returned pointer stays valid until releaseExternal.
    // Returns nullptr on failure (association failed).
    static void* prepareExternal(int64_t handle) {
        return instance().doPrepareExternal(handle);
    }
    // Release an OVERLAPPED obtained from prepareExternal. Must not be called
    // while an I/O against it is still in flight -- cancel and let the
    // completion drain first, exactly as with any OVERLAPPED.
    static void releaseExternal(void* overlapped) {
        instance().doReleaseExternal(overlapped);
    }
#endif

    // Cancel whatever read is in flight against `token`, releasing a waiter parked on it.
    //
    // BY TOKEN RATHER THAN BY opId, because the opId is minted inside the park and the
    // canceller is a DIFFERENT fiber holding only the token -- making it learn the id
    // first would be a race against the very park it is trying to interrupt.
    //
    // PLATFORM-NEUTRAL BY DESIGN, unlike the external helpers above: the token is an
    // OVERLAPPED on Windows and an fd on Linux, and each backend knows which it has. The
    // caller never does.
    //
    // Returns false when nothing was in flight, which is a clean MISS rather than an
    // error: a read that already completed needs no cancelling, and a canceller racing a
    // completion is the ordinary case.
    static bool cancelExternal(int64_t token) {
        return instance().doCancelExternal(token);
    }

    // End every I/O in flight on `sock` NOW, for a caller abandoning the connection: from a
    // DIFFERENT actor or thread than the one waiting, since a waiter cannot poll a flag.
    // Windows: CancelIoEx on the socket with no OVERLAPPED, aborting every overlapped op on it
    // (an actor's read, Schannel's reads under it); the aborted completions drain normally, and
    // no op address is touched, so the recycled-address race doCancelOp guards does not arise.
    // Linux: shutdown(SHUT_RDWR), which wakes a blocking recv (OpenSSL's) and makes an epoll
    // waiter see end of stream. The socket stays open: its owner still closes it. Returns true
    // when the cancellation was issued.
    static bool cancelSocketIo(SocketHandle sock);

    static bool submitWrite(SocketHandle socket, const void* buffer, size_t bufferSize) {
        return instance().doSubmitWrite(socket, buffer, bufferSize);
    }

    static SocketHandle syncAccept(SocketHandle listenSocket) {
        return instance().doSyncAccept(listenSocket);
    }
    // A blocking read / write on a socket, for a thread that is not an actor: the bytes moved,
    // or the platform's error code negated. Stateless -- no instance(), whose guard every call
    // would check, and no lastError_, one member every thread would write: this is the
    // per-request path of a thread-per-connection server.
    static int64_t syncRead(SocketHandle socket, void* buffer, size_t size);
    static int64_t syncWrite(SocketHandle socket, const void* buffer, size_t size);
    static SocketHandle syncConnect(const char* host, uint16_t port) {
        return instance().doSyncConnect(host, port);
    }

    // Wait up to `timeoutMs` (-1: forever) for completions. An actor op's is delivered here, on
    // this thread (actorIoComplete); `completions` receives the io_*_async ones, for io_poll.
    // Returns how many it received, or -1 on a failed wait.
    static int poll(std::vector<IoCompletion>& completions, int timeoutMs) {
        return instance().doPoll(completions, timeoutMs);
    }
    // How many wakeup()s this thread's last poll consumed. A poller that does not need one (the
    // drain loop's tick, which polls without parking) passes it on with wakeup(), or the parked
    // worker it was for sleeps on.
    static int lastPollWakes();

    // Post a sentinel completion to wake a worker blocked in poll(). The
    // sentinel produces no IoCompletion -- it just makes poll() return so the
    // caller can re-check shared state (e.g. the run queue) without paying the
    // poll timeout granularity. IOCP: PostQueuedCompletionStatus. Linux: an
    // eventfd registered with epoll.
    static void wakeup() { instance().doWakeup(); }

    // ==========================================================================
    // Error Handling
    // ==========================================================================

    static int getLastError() { return instance().lastError_; }
    static const char* getErrorMessage(int errorCode);   // platform-specific (.cpp)
    static std::string getLastErrorMessage() {
        return std::string(getErrorMessage(getLastError()));
    }

private:
    IoBackend();
    ~IoBackend();

    bool initialize();
    void shutdown();

    SocketHandle doCreateListenSocket(const char* address, uint16_t port, int backlog);
    SocketHandle doCreateSocket();
    void         doCloseSocket(SocketHandle socket);
    bool doSubmitAccept(SocketHandle listenSocket);
    bool doSubmitRead(SocketHandle socket, void* buffer, size_t bufferSize);
    bool doSubmitWrite(SocketHandle socket, const void* buffer, size_t bufferSize);
    ActorIoBegin doActorTry(ActorIoOp* op, const ActorIoArgs& args, int64_t* result);
    ActorIoBegin doActorSubmit(ActorIoOp* op, const ActorIoArgs& args, int64_t* result);
    bool doActorWithdraw(ActorIoOp* op);
    void doActorAbandonAtShutdown(const std::vector<ActorIoOp*>& ops);
#ifdef _WIN32
    // An io_*_async op of `type` on `sock`, OVERLAPPED zeroed; the caller sets what its submit
    // adds (buffer, accept socket).
    IoOperation* newSocketOp(IoOpType type, SOCKET sock);
    // A finished io_*_async socket op's completion (err: 0, or the op's error), the op freed.
    IoCompletion finishSocketOp(IoOperation* op, DWORD bytes, DWORD err);
    // An io_*_async read or write (`type`) on `sock`: the op, its WSARecv / WSASend.
    bool submitTransfer(IoOpType type, SOCKET sock, char* buffer, size_t bufferSize);
    // An io_*_async op that completed inside its submit: a socket skips the port on success, so
    // no packet comes, and the op queues its own.
    void completeInline(IoOperation* op, DWORD bytes);
    // Bind a socket the backend made (created, accepted, connected) to the completion port, so
    // its overlapped ops complete there, and have an op that completes inline skip the port.
    // 0, or the error when it cannot (returned, not left in the shared lastError_ for a caller
    // on another path to misread); the caller then closes it. Every socket the backend hands out
    // comes through here.
    DWORD bindSocketToPort(SOCKET sock);
    // A socket a sync call hands out (created, accepted, connected): bound to the port, or
    // closed with lastError_ set and INVALID_SOCKET_HANDLE returned.
    SocketHandle handOutBound(SOCKET sock);
    // A socket a sync accept or connect hands out: NOT bound -- a thread program's blocking
    // recv / send on a socket bound to the port cost a thread-per-connection server 2-3%
    // (docs/plans/actor_io_linux.md) -- but recorded, so the first overlapped op on it binds it
    // (bindIfUnbound). io-bind-sync-accepted=1 binds it at once instead, for an A/B.
    SocketHandle handOutUnbound(SOCKET sock);
    // Before an overlapped op on `sock`: 0 when it is bound -- one relaxed load while no socket is
    // unbound -- else it is bound now, 0 or the error.
    DWORD bindIfUnbound(SOCKET sock);
    // An accept's new socket once AcceptEx is done with it: its context, TCP_NODELAY, bound to
    // the port. 0, or the error (the socket then closed).
    DWORD finishAccepted(SOCKET listenSock, SOCKET accepted);
    // An actor op's result from its finished OVERLAPPED: bytes, the accepted or connected
    // socket, or -error.
    int64_t actorOpResult(ActorIoOp* op, DWORD bytes, DWORD err);
    bool  associateHandle(HANDLE h);          // once per handle; see io_backend_iocp.cpp
    void  forgetHandleAssociation(HANDLE h);  // drop one ref; MUST outlive nothing
    void* doPrepareExternal(int64_t handle);
    void  doReleaseExternal(void* overlapped);
    // opMutex_ held: keep a released EXTERNAL channel allocated for kQuarantineMs, freeing the
    // ones whose time is up (doReleaseExternal says why).
    void  quarantineLocked(IoOperation* op);
    static constexpr uint64_t kQuarantineMs = 1000;
#else
    // Undo the last push onto an fd's read queue, erasing the fd entry if it
    // empties. Caller holds ioMutex_.
    void popBackReadOp(int fd);
#endif
    bool doCancelExternal(int64_t token);   // see cancelExternal
    SocketHandle doSyncAccept(SocketHandle listenSocket);
    SocketHandle doSyncConnect(const char* host, uint16_t port);
    int          doPoll(std::vector<IoCompletion>& completions, int timeoutMs);
    void         doWakeup();

    bool initialized_ = false;
    int  lastError_ = 0;

#ifdef _WIN32
    HANDLE completionPort_ = nullptr;
    LPFN_ACCEPTEX acceptExFn_ = nullptr;
    LPFN_CONNECTEX connectExFn_ = nullptr;
    // Whether a socket op that completes inside its call skips the port: only when every TCP
    // provider is an IFS one (a layered provider posts a packet anyway, and the op would
    // complete twice). Checked once, at initialize.
    bool skipPortOnSuccess_ = false;
    // The EXTERNAL channels (a socket op, an actor's or the io_*_async API's, is in no map: its
    // packet names it).
    std::mutex opMutex_;
    std::unordered_map<OVERLAPPED*, IoOperation*> pendingOps_;
    // Released EXTERNAL channels and when (GetTickCount64), freed a second later.
    std::vector<std::pair<IoOperation*, uint64_t>> quarantine_;
    // Handles already associated with completionPort_. CreateIoCompletionPort
    // FAILS on a second association of the same handle, so this is not a cache
    // -- re-associating is an error, not a redundant call. Sockets are absent
    // from this: they associate at create/accept time on their own path.
    std::unordered_map<HANDLE, int> associatedHandles_;
    // The sockets handOutUnbound handed out and no overlapped op has bound yet, and how many: a
    // submit looks its socket up only while the count is not 0. A socket leaves at its first
    // overlapped op or its close -- the close matters, as Windows reissues socket values.
    std::mutex unboundMutex_;
    std::unordered_set<SOCKET> unboundSockets_;
    std::atomic<size_t> unboundCount_{0};
#else
    int epollFd_ = -1;
    int wakeEventFd_ = -1;                    // eventfd registered with epoll for wakeup()
    // The io_*_async ops' maps (an actor's op waits in its fd's slot, io_backend_epoll.cpp).
    std::mutex ioMutex_;
    // EPOLLIN-armed ops (read / accept), MANY PER FD, oldest served first: FIFO so the
    // longest-waiting acceptor takes the next connection. INVARIANT: an fd's entry is erased
    // when its last op leaves, so `readOps_.count(fd)` means "this fd has a pending read".
    std::unordered_map<int, std::deque<EpollOp>> readOps_;
    std::unordered_map<int, EpollOp> writeOps_;  // EPOLLOUT-armed ops (write)
    // Synthetic completions to hand back from doPoll without an epoll event --
    // used by doCloseSocket to cancel a parked op on a closing fd (close() drops
    // the fd from epoll with NO event, unlike IOCP's closesocket cancellation).
    std::vector<IoCompletion> pendingCompletions_;
    // Set under ioMutex_ with a push to pendingCompletions_, cleared under it with their hand-back:
    // doPoll takes the lock only when it is set (rare: a close cancelling io_*_async ops).
    std::atomic<bool> pendingAny_{false};
#endif
};
