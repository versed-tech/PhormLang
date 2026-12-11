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
#include <functional>
#include <memory>
#include <vector>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <mutex>
#include <string>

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

// Callback signature: (opType, result, userData)
using IoCallback = std::function<void(IoOpType opType, IoResult result, void* userData)>;

struct IoCompletion {
    IoOpType type;
    IoResult result;
    void* userData;
    IoCallback callback;
    // actor-io-stats: when the poll returned it, when its syscall finished, and which thread polled
    // (ioStatNow / ioStatThread). Zero / -1 when stats are off or the backend does not stamp.
    uint64_t tReady = 0;
    uint64_t tDone = 0;
    int pollThread = -1;
};

// =============================================================================
// Per-operation context
// =============================================================================

#ifdef _WIN32

// Per-operation context for IOCP. OVERLAPPED must be the first member.
struct IoOperation {
    OVERLAPPED overlapped;  // Must be first member for IOCP
    // Cancellation identity. Non-zero only for ops submitted through
    // submitReadCancellable. See the cancelOp contract: the op's ADDRESS cannot
    // serve as its identity, because the op is deleted on completion and the
    // allocator hands the same address to the next op.
    uint64_t opId;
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
    // Completions to throw away before buffering any more. A timeout cancels
    // the in-flight I/O, and its ERROR_OPERATION_ABORTED completion lands at an
    // arbitrary later moment -- after the waiter has already given up and
    // returned. Without this the op's NEXT waiter would collect that abort as
    // its own result.
    int pendingDiscard;
    // Released while an I/O was still in flight. The op cannot be freed at that
    // moment -- the kernel still owns the OVERLAPPED -- so it stays registered
    // and doPoll destroys it when the cancellation lands.
    bool released;
    SOCKET acceptSocket;    // For accept operations
    char* buffer;
    size_t bufferSize;
    void* userData;
    IoCallback callback;
    char acceptBuffer[2 * (sizeof(sockaddr_in6) + 16)];  // AcceptEx buffer
};

#else

// Per-operation context for the epoll proactor emulation. One in-flight op per
// (fd, direction): read/accept wait on EPOLLIN, write/connect on EPOLLOUT --
// which matches the actor model (an actor submits one op, parks, resumes on the
// completion). io_backend_epoll.cpp keeps two fd->EpollOp maps (in / out).
struct EpollOp {
    // Cancellation identity; see IoOperation::opId. The epoll side needs it for
    // the same reason with a different recycler: it keyed cancellation on the
    // raw fd, and the OS reuses fd numbers aggressively.
    uint64_t opId;
    IoOpType type;
    SocketHandle socket;
    char* buffer;
    size_t bufferSize;
    void* userData;
    IoCallback callback;
};

#endif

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

    static bool submitAccept(SocketHandle listenSocket, IoCallback callback, void* userData) {
        return instance().doSubmitAccept(listenSocket, callback, userData);
    }
    static bool submitRead(SocketHandle socket, void* buffer, size_t bufferSize,
                           IoCallback callback, void* userData) {
        return instance().doSubmitRead(socket, buffer, bufferSize, callback, userData,
                                       /*outOpId=*/nullptr);   // not cancellable
    }

    // Same as submitRead but stores a cancellation ID in *outOpId on success.
    // Pass the ID to cancelOp() to abort the in-flight read; the completion
    // callback fires regardless (with bytes==0 and a non-zero errorCode --
    // WSAEINTR / ERROR_OPERATION_ABORTED on Windows, ECANCELED on Linux).
    //
    // The ID is process-globally unique and is NEVER reused, so it stays SAFE to
    // pass after the op has completed: cancelOp simply returns false.
    //
    // A pointer or an fd would not be: `&op->overlapped` and the raw fd are both
    // recycled (the op is deleted on completion and the allocator reissues the
    // address; the OS reissues fd numbers), so a cancel racing the completion
    // could abort a DIFFERENT op that had taken over the identity -- a window
    // callers cannot reliably observe, since they hold a cancel handle precisely
    // because the op is still in flight.
    static bool submitReadCancellable(SocketHandle socket, void* buffer, size_t bufferSize,
                                       IoCallback callback, void* userData,
                                       uint64_t* outOpId) {
        return instance().doSubmitRead(socket, buffer, bufferSize, callback, userData,
                                       outOpId);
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
    // Attach a waiter to an external op, atomically with the check for a
    // completion that already arrived. Returns:
    //   1  waiter installed; the caller should park. *outOpId is the cancel ID.
    //   2  already complete; *outResult holds it and no park is needed.
    //   0  unknown OVERLAPPED.
    // The two must be one step: testing first and installing after leaves the
    // window where a fast I/O completes in between and the actor parks forever.
    static int claimExternal(void* overlapped, IoCallback callback,
                             int64_t* outResult, uint64_t* outOpId) {
        return instance().doClaimExternal(overlapped, callback, outResult, outOpId);
    }
    // Drop the NEXT completion to arrive on this op (or a buffered one, if it
    // has already landed). Used after a timeout cancel: the aborted completion
    // arrives at an arbitrary later moment, and buffering it would hand the
    // op's next waiter an abort as though it were that wait's own result.
    static void discardExternalCompletion(void* overlapped) {
        instance().doDiscardExternalCompletion(overlapped);
    }
#else
    // Arm a one-shot readiness wait on `fd`. The completion carries no bytes:
    // the caller does its own read once notified.
    static bool submitReady(int64_t fd, IoCallback callback, void* userData,
                            uint64_t* outOpId) {
        return instance().doSubmitReady(fd, callback, userData, outOpId);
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

    // Cancel an in-flight operation submitted via submitReadCancellable.
    // Returns true if cancellation was issued, false if the op had already
    // completed (race), was never cancellable, or the ID is 0 / unknown. The
    // caller's completion callback still fires -- distinguishable by errorCode.
    // Safe to call with a stale ID: it can only ever match the op it named.
    static bool cancelOp(uint64_t opId) {
        return instance().doCancelOp(opId);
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

    // Draw a fresh cancellation ID. Monotonic across the process; 0 is reserved
    // for "not cancellable / no op".
    static uint64_t nextOpId() {
        static std::atomic<uint64_t> counter{1};
        return counter.fetch_add(1, std::memory_order_relaxed);
    }
    static bool submitWrite(SocketHandle socket, const void* buffer, size_t bufferSize,
                            IoCallback callback, void* userData) {
        return instance().doSubmitWrite(socket, buffer, bufferSize, callback, userData);
    }
    static bool submitConnect(SocketHandle socket, const char* host, uint16_t port,
                              IoCallback callback, void* userData) {
        return instance().doSubmitConnect(socket, host, port, callback, userData);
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

    static int poll(std::vector<IoCompletion>& completions, int timeoutMs) {
        return instance().doPoll(completions, timeoutMs);
    }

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
    bool doSubmitAccept(SocketHandle listenSocket, IoCallback callback, void* userData);
    bool doSubmitRead(SocketHandle socket, void* buffer, size_t bufferSize,
                      IoCallback callback, void* userData, uint64_t* outOpId);
#ifdef _WIN32
    // A socket submit's op of `type` on `sock`, OVERLAPPED zeroed; the caller sets what its
    // submit adds (buffer, accept socket, opId).
    IoOperation* newSocketOp(IoOpType type, SOCKET sock, IoCallback callback, void* userData);
    // Register `op` BEFORE its submit: the completion can arrive on another thread at once.
    // pendingOps_ always, cancellableOps_ when it has an opId.
    void trackOp(IoOperation* op);
    // Withdraw and free an op whose submit failed.
    void dropFailedOp(IoOperation* op);
    // Bind a socket the backend made (created, accepted, connected) to the completion port, so
    // an actor's overlapped ops on it complete there. 0, or the error when it cannot (returned,
    // not left in the shared lastError_ for a caller on another path to misread); the caller
    // then closes it. Every socket the backend hands out comes through here.
    DWORD bindSocketToPort(SOCKET sock);
    // A socket a sync call hands out (created, accepted, connected): bound to the port, or
    // closed with lastError_ set and INVALID_SOCKET_HANDLE returned.
    SocketHandle handOutBound(SOCKET sock);
    bool  associateHandle(HANDLE h);          // once per handle; see io_backend_iocp.cpp
    void  forgetHandleAssociation(HANDLE h);  // drop one ref; MUST outlive nothing
    void* doPrepareExternal(int64_t handle);
    void  doReleaseExternal(void* overlapped);
    int   doClaimExternal(void* overlapped, IoCallback callback,
                          int64_t* outResult, uint64_t* outOpId);
    void  doDiscardExternalCompletion(void* overlapped);
#else
    bool doSubmitReady(int64_t fd, IoCallback callback, void* userData,
                       uint64_t* outOpId);
    // Undo the last push onto an fd's read queue, erasing the fd entry if it
    // empties. Caller holds ioMutex_.
    void popBackReadOp(int fd);
    // Park `op` as fd's write-side op (a write or a connect) and arm EPOLLOUT, keeping any
    // armed read; false, the op withdrawn, when arming fails. Caller holds ioMutex_.
    bool armWriteOp(int fd, const EpollOp& op);
#endif
    bool doSubmitWrite(SocketHandle socket, const void* buffer, size_t bufferSize,
                       IoCallback callback, void* userData);
    bool doSubmitConnect(SocketHandle socket, const char* host, uint16_t port,
                         IoCallback callback, void* userData);
    bool doCancelOp(uint64_t opId);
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
    std::mutex opMutex_;
    std::unordered_map<OVERLAPPED*, IoOperation*> pendingOps_;
    // Cancellation index for ops submitted via submitReadCancellable. Keyed by
    // the never-reused opId, so a stale cancel misses instead of hitting
    // whichever op inherited the recycled OVERLAPPED address.
    std::unordered_map<uint64_t, IoOperation*> cancellableOps_;
    // Handles already associated with completionPort_. CreateIoCompletionPort
    // FAILS on a second association of the same handle, so this is not a cache
    // -- re-associating is an error, not a redundant call. Sockets are absent
    // from this: they associate at create/accept time on their own path.
    std::unordered_map<HANDLE, int> associatedHandles_;
#else
    int epollFd_ = -1;
    int wakeEventFd_ = -1;                    // eventfd registered with epoll for wakeup()
    std::mutex ioMutex_;                       // guards the pending-op maps + epoll registration
    // EPOLLIN-armed ops (read / accept), MANY PER FD, oldest served first.
    //
    // One op per fd would silently discard the previous waiter when two actors
    // wait on the SAME fd, which is exactly what several actors accepting on
    // one listening socket do: the first would park forever, with no timer to
    // rescue it, because accept carries no timeout. (IOCP carries an OVERLAPPED
    // per operation, so N concurrent accepts on one listener are ordinary there.)
    //
    // A deque rather than a vector because the natural discipline is FIFO --
    // the longest-waiting acceptor should take the next connection -- and both
    // ends are used: doPoll pops the front, a failed arm pops the back.
    //
    // INVARIANT: an fd's entry is erased when its last op leaves, so
    // `readOps_.count(fd)` still means "this fd has a pending read", which is
    // what the re-arm decision in doPoll keys on.
    std::unordered_map<int, std::deque<EpollOp>> readOps_;
    // opId -> fd for cancellable reads. Same role as the Windows
    // cancellableOps_: the fd alone is not an identity because the OS reuses fd
    // numbers, so cancelOp resolves the id and then re-checks the op's own opId.
    std::unordered_map<uint64_t, int> cancellableReadIds_;
    std::unordered_map<int, EpollOp> writeOps_;  // EPOLLOUT-armed ops (write / connect)
    // Synthetic completions to hand back from doPoll without an epoll event --
    // used by doCloseSocket to cancel a parked op on a closing fd (close() drops
    // the fd from epoll with NO event, unlike IOCP's closesocket cancellation).
    std::vector<IoCompletion> pendingCompletions_;
#endif
};
