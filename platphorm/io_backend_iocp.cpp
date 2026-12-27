// Windows IOCP implementation of IoBackend (see io_backend.h). Compiles only on
// Windows; the Linux epoll counterpart is io_backend_epoll.cpp.
//
// Two kinds of operation share the completion port:
//   - an ACTOR's op (ActorIoOp, embedded in its RuntimeActor): no allocation, no map, no lock.
//     The packet's OVERLAPPED is the op, which holds a reference on its actor until its
//     completion is delivered (actorIoComplete).
//   - the io_*_async API's IoOperation (allocated per op, tracked in pendingOps_ under
//     opMutex_), and the EXTERNAL channel a library gets from prepareExternal.
// A socket is bound with the key kSocketKey; a packet with it is an ActorIoOp or a socket
// IoOperation, told apart by the tag after the OVERLAPPED. Only a socket packet's tag is read:
// an EXTERNAL op (its handle's own key) can be freed by release while a late packet for it is
// still queued, and its packet is looked up instead.

#include <platphorm/actor_io_stats.h>   // actor-io-stats: opMutex_, the submit and poll syscalls
#include <platphorm/flag_registry.h>    // Flag: kIoBindSyncAccepted
#include <platphorm/io_backend.h>
#include <platphorm/race_perturb.h>     // racePerturbYield -- widens the doPoll/release window

#ifdef _WIN32

#include <stdexcept>
#include <unordered_set>

// Winsock's backlog hint (ws2def.h), missing from MinGW's headers: a negative backlog asks for
// that depth exactly.
#ifndef SOMAXCONN_HINT
#define SOMAXCONN_HINT(b) (-(b))
#endif

extern Flag kIoBindSyncAccepted;   // runtime_flags.cpp; read only here

// The completion key every socket is bound with. Never a handle value (handles are multiples
// of 4), which an EXTERNAL handle's key is.
static constexpr ULONG_PTR kSocketKey = 1;

IoBackend::IoBackend()  { initialize(); }
IoBackend::~IoBackend() { shutdown(); }

const char* IoBackend::getErrorMessage(int errorCode) {
    thread_local char buf[256];
    FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                   nullptr, errorCode, 0, buf, sizeof(buf), nullptr);
    return buf;
}

// Whether every TCP/IPv4 provider is an IFS one: only then does an op that completes inside its
// call skip the port reliably (libuv makes the same check). A layered provider without IFS
// handles queues a packet even then, and the op would complete twice.
static bool allTcpProvidersAreIfs() {
    int protocols[] = {IPPROTO_TCP, 0};
    DWORD size = 0;
    if (WSAEnumProtocolsW(protocols, nullptr, &size) != SOCKET_ERROR || WSAGetLastError() != WSAENOBUFS) {
        return false;
    }
    std::vector<char> buf(size);
    auto* infos = reinterpret_cast<WSAPROTOCOL_INFOW*>(buf.data());
    const int n = WSAEnumProtocolsW(protocols, infos, &size);
    if (n == SOCKET_ERROR) return false;
    for (int i = 0; i < n; ++i) {
        if (infos[i].iAddressFamily == AF_INET && (infos[i].dwServiceFlags1 & XP1_IFS_HANDLES) == 0) return false;
    }
    return true;
}

bool IoBackend::initialize() {
    if (initialized_) return true;

    // Initialize Winsock
    WSADATA wsaData;
    int result = WSAStartup(MAKEWORD(2, 2), &wsaData);
    if (result != 0) {
        lastError_ = result;
        return false;
    }

    // Create I/O completion port
    completionPort_ = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 0);
    if (completionPort_ == nullptr) {
        lastError_ = GetLastError();
        WSACleanup();
        return false;
    }

    // AcceptEx and ConnectEx, fetched once: the pointers are the provider's, the same for every
    // socket of it.
    SOCKET tempSocket = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (tempSocket != INVALID_SOCKET) {
        GUID acceptExGuid = WSAID_ACCEPTEX;
        GUID connectExGuid = WSAID_CONNECTEX;
        DWORD bytes;
        WSAIoctl(tempSocket, SIO_GET_EXTENSION_FUNCTION_POINTER,
                 &acceptExGuid, sizeof(acceptExGuid),
                 &acceptExFn_, sizeof(acceptExFn_),
                 &bytes, nullptr, nullptr);
        WSAIoctl(tempSocket, SIO_GET_EXTENSION_FUNCTION_POINTER,
                 &connectExGuid, sizeof(connectExGuid),
                 &connectExFn_, sizeof(connectExFn_),
                 &bytes, nullptr, nullptr);
        closesocket(tempSocket);
    }
    skipPortOnSuccess_ = allTcpProvidersAreIfs();

    initialized_ = true;
    return true;
}

void IoBackend::shutdown() {
    if (!initialized_) return;

    // Clean up pending operations
    {
        auto lock = ioMutexLock(opMutex_);
        for (auto& [key, op] : pendingOps_) {
            delete op;
        }
        pendingOps_.clear();
        for (auto& [op, when] : quarantine_) delete op;
        quarantine_.clear();
    }

    if (completionPort_) {
        CloseHandle(completionPort_);
        completionPort_ = nullptr;
    }

    WSACleanup();
    initialized_ = false;
}

SocketHandle IoBackend::doCreateListenSocket(const char* address, uint16_t port, int backlog) {
    sockaddr_in addr;
    if (!listenAddressIpv4(address, port, addr)) {
        lastError_ = WSAEINVAL;
        return INVALID_SOCKET_HANDLE;
    }

    // An overlapped socket, already associated with the completion port (which any time
    // after creation is a valid moment for).
    const SocketHandle handle = doCreateSocket();
    if (handle == INVALID_SOCKET_HANDLE) return INVALID_SOCKET_HANDLE;
    SOCKET sock = static_cast<SOCKET>(handle);

    // EXCLUSIVE, not SO_REUSEADDR. On Windows SO_REUSEADDR does not mean what it means on
    // POSIX (rebind past TIME_WAIT): it lets a second socket bind a port another one is
    // actively LISTENING on, and the kernel then splits incoming connections between the
    // two, so concurrent conphorm legs that draw the same test port would accept each
    // other's clients and hang in accept. SO_EXCLUSIVEADDRUSE (Microsoft's
    // guidance for a server socket) makes that second listen fail instead.
    int optval = 1;
    setsockopt(sock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (char*)&optval, sizeof(optval));

    if (bind(sock, (sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
        lastError_ = WSAGetLastError();
        closesocket(sock);
        return INVALID_SOCKET_HANDLE;
    }

    // Start listening. A plain backlog is held to about 200 by Winsock; only the
    // hint form asks for the depth given.
    if (::listen(sock, SOMAXCONN_HINT(backlog)) == SOCKET_ERROR) {
        lastError_ = WSAGetLastError();
        closesocket(sock);
        return INVALID_SOCKET_HANDLE;
    }

    return handle;
}

SocketHandle IoBackend::doCreateSocket() {
    SOCKET sock = WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP,
                              nullptr, 0, WSA_FLAG_OVERLAPPED);
    if (sock == INVALID_SOCKET) {
        lastError_ = WSAGetLastError();
        return INVALID_SOCKET_HANDLE;
    }
    return handOutBound(sock);
}

DWORD IoBackend::bindSocketToPort(SOCKET sock) {
    if (CreateIoCompletionPort(reinterpret_cast<HANDLE>(sock), completionPort_, kSocketKey, 0) == nullptr) {
        return GetLastError();
    }
    if (skipPortOnSuccess_ &&
        !SetFileCompletionNotificationModes(reinterpret_cast<HANDLE>(sock),
                                            FILE_SKIP_COMPLETION_PORT_ON_SUCCESS | FILE_SKIP_SET_EVENT_ON_HANDLE)) {
        return GetLastError();
    }
    return 0;
}

SocketHandle IoBackend::handOutBound(SOCKET sock) {
    if (const DWORD err = bindSocketToPort(sock)) {
        lastError_ = static_cast<int>(err);
        closesocket(sock);
        return INVALID_SOCKET_HANDLE;
    }
    return static_cast<SocketHandle>(sock);
}

SocketHandle IoBackend::handOutUnbound(SOCKET sock) {
    static const bool eager = kIoBindSyncAccepted.asBool();
    if (eager) return handOutBound(sock);
    std::lock_guard<std::mutex> lock(unboundMutex_);
    if (unboundSockets_.insert(sock).second) unboundCount_.fetch_add(1, std::memory_order_release);
    return static_cast<SocketHandle>(sock);
}

DWORD IoBackend::bindIfUnbound(SOCKET sock) {
    if (unboundCount_.load(std::memory_order_acquire) == 0) return 0;
    std::lock_guard<std::mutex> lock(unboundMutex_);
    if (unboundSockets_.erase(sock) == 0) return 0;
    unboundCount_.fetch_sub(1, std::memory_order_release);
    return bindSocketToPort(sock);
}

// TCP_NODELAY on every connection, accepted or made: a small message would otherwise wait for the
// peer's ACK of the one before it under Nagle. Every path's, sync and overlapped alike.
static void noDelay(SOCKET sock) {
    int nodelay = 1;
    setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
}

DWORD IoBackend::finishAccepted(SOCKET listenSock, SOCKET accepted) {
    setsockopt(accepted, SOL_SOCKET, SO_UPDATE_ACCEPT_CONTEXT,
               reinterpret_cast<const char*>(&listenSock), sizeof(listenSock));
    noDelay(accepted);
    // Unbound, every overlapped op on it would park forever: a failed accept.
    if (const DWORD err = bindSocketToPort(accepted)) {
        closesocket(accepted);
        return err;
    }
    return 0;
}

void IoBackend::doCloseSocket(SocketHandle socket) {
    if (socket == INVALID_SOCKET_HANDLE) return;
    if (unboundCount_.load(std::memory_order_acquire) != 0) {
        std::lock_guard<std::mutex> lock(unboundMutex_);
        if (unboundSockets_.erase(static_cast<SOCKET>(socket)) != 0)
            unboundCount_.fetch_sub(1, std::memory_order_release);
    }
    closesocket(static_cast<SOCKET>(socket));
}

// ---------------------------------------------------------------------------
// The io_*_async API
// ---------------------------------------------------------------------------

// A socket op is in no map: its packet carries the socket key, and the tag after its OVERLAPPED
// names it (only an EXTERNAL channel, which release can free under a late packet, is looked up).
IoOperation* IoBackend::newSocketOp(IoOpType type, SOCKET sock) {
    auto* op = new IoOperation();
    ZeroMemory(&op->overlapped, sizeof(OVERLAPPED));
    op->type = type;
    op->socket = sock;
    op->acceptSocket = INVALID_SOCKET;
    return op;
}

void IoBackend::completeInline(IoOperation* op, DWORD bytes) {
    // Queued as the kernel would have queued it, so any poller waiting takes it at once.
    op->completedInline = true;
    if (!PostQueuedCompletionStatus(completionPort_, bytes, kSocketKey, &op->overlapped)) {
        throw std::runtime_error("io backend: cannot queue an inline completion on the port");
    }
}

bool IoBackend::doSubmitAccept(SocketHandle listenSocket) {
    SOCKET listenSock = static_cast<SOCKET>(listenSocket);

    // Create socket for incoming connection
    SOCKET acceptSock = WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP,
                                    nullptr, 0, WSA_FLAG_OVERLAPPED);
    if (acceptSock == INVALID_SOCKET) {
        lastError_ = WSAGetLastError();
        return false;
    }

    IoOperation* op = newSocketOp(IoOpType::ACCEPT, listenSock);
    op->acceptSocket = acceptSock;

    DWORD bytesReceived = 0;
    BOOL result = acceptExFn_(listenSock, acceptSock,
                               op->acceptBuffer, 0,
                               sizeof(sockaddr_in6) + 16,
                               sizeof(sockaddr_in6) + 16,
                               &bytesReceived, &op->overlapped);

    if (result && skipPortOnSuccess_) {
        completeInline(op, bytesReceived);
        return true;
    }
    if (!result && WSAGetLastError() != ERROR_IO_PENDING) {
        lastError_ = WSAGetLastError();
        closesocket(acceptSock);
        delete op;
        return false;
    }

    return true;
}

bool IoBackend::submitTransfer(IoOpType type, SOCKET sock, char* buffer, size_t bufferSize) {
    if (const DWORD err = bindIfUnbound(sock)) {
        lastError_ = static_cast<int>(err);
        return false;
    }
    IoOperation* op = newSocketOp(type, sock);
    op->buffer = buffer;
    op->bufferSize = bufferSize;

    WSABUF wsaBuf;
    wsaBuf.buf = op->buffer;
    wsaBuf.len = static_cast<ULONG>(op->bufferSize);

    DWORD bytes = 0;
    DWORD flags = 0;
    int result = type == IoOpType::READ ? WSARecv(sock, &wsaBuf, 1, &bytes, &flags, &op->overlapped, nullptr)
                                        : WSASend(sock, &wsaBuf, 1, &bytes, 0, &op->overlapped, nullptr);
    if (result == 0 && skipPortOnSuccess_) {
        completeInline(op, bytes);
        return true;
    }
    if (result == SOCKET_ERROR && WSAGetLastError() != WSA_IO_PENDING) {
        lastError_ = WSAGetLastError();
        delete op;
        return false;
    }
    return true;
}

bool IoBackend::doSubmitRead(SocketHandle socket, void* buffer, size_t bufferSize) {
    return submitTransfer(IoOpType::READ, static_cast<SOCKET>(socket), static_cast<char*>(buffer), bufferSize);
}

bool IoBackend::doSubmitWrite(SocketHandle socket, const void* buffer, size_t bufferSize) {
    // The const goes for the WSABUF's sake; a send only reads it.
    return submitTransfer(IoOpType::WRITE, static_cast<SOCKET>(socket),
                          const_cast<char*>(static_cast<const char*>(buffer)), bufferSize);
}

// ---------------------------------------------------------------------------
// Non-socket handle reads
// ---------------------------------------------------------------------------

// Bind `h` to the completion port, once per handle.
//
// THE CACHE IS REFCOUNTED AND MUST BE, because WINDOWS RECYCLES HANDLE VALUES. In a set
// that nothing erased, a handle value left behind by a CLOSED pipe would stay marked as
// associated forever; the next pipe handed that value would be reported as already bound,
// CreateIoCompletionPort skipped, and NOTHING EVER DELIVERED for it: its first parked read
// waits out its entire timeout and reports zero bytes for a child that already wrote. It
// needs a handle to be closed and its value reissued, so it grows commoner the longer a
// program runs, and a watcher that prepares one handle and keeps it never sees it.
//
// The count, not a bare erase: one handle may back more than one op, and dropping the
// binding while another op still reads through it would break that op instead.
// A SECOND association of the same handle FAILS (ERROR_INVALID_PARAMETER), so this is a
// correctness record and not a cache. Caller holds opMutex_.
bool IoBackend::associateHandle(HANDLE h) {
    auto it = associatedHandles_.find(h);
    if (it != associatedHandles_.end()) {
        ++it->second;
        return true;
    }
    if (CreateIoCompletionPort(h, completionPort_, reinterpret_cast<ULONG_PTR>(h), 0)
            == nullptr) {
        lastError_ = GetLastError();
        return false;
    }
    associatedHandles_[h] = 1;
    return true;
}

// Drop one reference to `h`'s binding, forgetting it at zero.
//
// The forgetting is what matters: the entry must not outlive the handle, or the next
// handle to inherit that value is mistaken for this one. Nothing is closed here -- the
// handle belongs to the caller, and a port association ends when the handle does.
//
// Re-preparing a handle that is STILL OPEN after its last release is not supported and
// fails loudly at CreateIoCompletionPort rather than being papered over: every caller
// releases as it closes, and an arm that swallowed ERROR_INVALID_PARAMETER would be a
// guess about which of the two situations it was in.
void IoBackend::forgetHandleAssociation(HANDLE h) {
    auto it = associatedHandles_.find(h);
    if (it == associatedHandles_.end()) return;
    if (--it->second <= 0) { associatedHandles_.erase(it); }
}

// Hand out an OVERLAPPED wired to the completion port. The caller then issues
// whatever overlapped API it likes against it -- ReadDirectoryChangesW,
// ReadFile on a pipe, DeviceIoControl -- and this backend never learns which.
//
// The op is a PERSISTENT CHANNEL for the handle, not a per-operation record: it
// stays in pendingOps_ across completions so the caller can re-issue against
// the same OVERLAPPED (which is what a watch loop does), and it is destroyed
// only by doReleaseExternal. That is why doPoll neither erases nor deletes an
// EXTERNAL op, unlike every other type.
void* IoBackend::doPrepareExternal(int64_t handle) {
    HANDLE h = reinterpret_cast<HANDLE>(handle);
    auto* op = new IoOperation();
    ZeroMemory(&op->overlapped, sizeof(OVERLAPPED));
    op->type = IoOpType::EXTERNAL;
    op->socket = INVALID_SOCKET;    // not a socket op; see IoOperation::fileHandle
    op->fileHandle = h;
    op->acceptSocket = INVALID_SOCKET;

    auto lock = ioMutexLock(opMutex_);
    if (!associateHandle(h)) {
        delete op;
        return nullptr;
    }
    pendingOps_[&op->overlapped] = op;
    return &op->overlapped;
}

// Cancel the read in flight against this token, so a parked waiter is released now
// instead of at its deadline.
//
// THE LOCK SPANS THE CancelIoEx: what is acted on is `&op->overlapped`, and doPoll and
// release must take the same lock to free the op, so holding it is what stops the address
// being freed underneath the call. CancelIoEx does not wait for the completion -- it queues an
// aborted one and returns -- so nothing blocks here.
//
// The aborted completion then travels the ordinary doPoll path and wakes the waiter with
// ERROR_OPERATION_ABORTED, which `read_some_parked` already maps to zero bytes. A caller
// that needs to tell "cancelled" from "end of file" does so by its own flag, because the
// two are genuinely indistinguishable at this layer.
bool IoBackend::cancelSocketIo(SocketHandle sock) {
    if (sock == INVALID_SOCKET_HANDLE) return false;
    // No OVERLAPPED: every op in flight on the socket, whoever issued it. A miss
    // (ERROR_NOT_FOUND, nothing in flight) is false, not an error.
    return CancelIoEx(reinterpret_cast<HANDLE>(static_cast<SOCKET>(sock)), nullptr) != FALSE;
}

bool IoBackend::doCancelExternal(int64_t token) {
    if (!token) return false;
    auto lock = ioMutexLock(opMutex_);
    auto it = pendingOps_.find(reinterpret_cast<OVERLAPPED*>(token));
    if (it == pendingOps_.end()) return false;
    IoOperation* op = it->second;
    if (op->type != IoOpType::EXTERNAL) return false;
    if (op->released) return false;          // already being torn down
    return CancelIoEx(op->fileHandle, &op->overlapped) != 0;
}

// Release a token. THE CALLER MAY STILL HAVE I/O IN FLIGHT -- a watch loop
// re-arms after every batch, so the common case at close time is an armed read.
//
// The caller cannot do this itself: the obvious
// `CancelIoEx` + `GetOverlappedResult(wait)` never returns here, because a
// port-associated handle delivers its completion to the PORT and this
// OVERLAPPED carries no hEvent, so there is nothing for that wait to be woken
// by. With one worker it hangs the worker inside the close.
//
// So: cancel, and free only once the KERNEL is done with the OVERLAPPED.
// HasOverlappedIoCompleted is that test. If a packet is still queued to the
// port after it, deleting is still safe -- the kernel has finished writing, and
// doPoll's lookup simply misses.
void IoBackend::doReleaseExternal(void* overlapped) {
    if (!overlapped) return;
    IoOperation* op = nullptr;
    {
        auto lock = ioMutexLock(opMutex_);
        auto it = pendingOps_.find(static_cast<OVERLAPPED*>(overlapped));
        if (it == pendingOps_.end()) return;
        op = it->second;
        if (op->waiter) {
            // The token's owner releases it, so no actor of its waits on it. An actor still
            // installed here would wait for a completion nobody delivers.
            throw std::logic_error("releaseExternal: an actor is still parked on the token");
        }

        CancelIoEx(op->fileHandle, &op->overlapped);
        if (!HasOverlappedIoCompleted(&op->overlapped)) {
            // Still the kernel's. doPoll frees it when the abort arrives (that packet is its last).
            op->released = true;
            return;
        }
        pendingOps_.erase(it);
        // The binding is dropped with the op, so a later handle that inherits this
        // value gets bound instead of being mistaken for this one.
        forgetHandleAssociation(op->fileHandle);
        // The kernel is done with the OVERLAPPED, but its last packet may still be queued: freed
        // now, a channel prepared next at the same address would be matched to that packet. Out
        // of the map, a late packet finds nothing; held a while, the address is not reused under
        // it (quarantineLocked).
        quarantineLocked(op);
    }
}

void IoBackend::quarantineLocked(IoOperation* op) {
    const uint64_t now = GetTickCount64();
    // The ones whose time is up go first, so the list holds only the last second's releases.
    size_t keep = 0;
    for (size_t i = 0; i < quarantine_.size(); ++i) {
        if (now - quarantine_[i].second >= kQuarantineMs) {
            delete quarantine_[i].first;
        } else {
            quarantine_[keep++] = quarantine_[i];
        }
    }
    quarantine_.resize(keep);
    quarantine_.push_back({op, now});
}

// ---------------------------------------------------------------------------
// An actor's operation
// ---------------------------------------------------------------------------

int64_t IoBackend::actorOpResult(ActorIoOp* op, DWORD bytes, DWORD err) {
    if (err != 0) {
        // A failed accept still owns the socket AcceptEx was given; nothing else ever sees it,
        // so it is closed here or never.
        if (op->kind == ActorIoKind::Accept) {
            closesocket(op->acceptSock);
            op->acceptSock = INVALID_SOCKET;
        }
        return -static_cast<int64_t>(err);
    }
    switch (op->kind) {
        case ActorIoKind::Accept: {
            const SOCKET accepted = op->acceptSock;
            op->acceptSock = INVALID_SOCKET;
            if (const DWORD bindErr = finishAccepted(op->sock, accepted)) return -static_cast<int64_t>(bindErr);
            return static_cast<int64_t>(accepted);
        }
        case ActorIoKind::Connect:
            // ConnectEx leaves the socket without its connected context (getpeername, shutdown).
            setsockopt(op->sock, SOL_SOCKET, SO_UPDATE_CONNECT_CONTEXT, nullptr, 0);
            return static_cast<int64_t>(op->sock);
        case ActorIoKind::Read:
        case ActorIoKind::Write:
            return static_cast<int64_t>(bytes);
        case ActorIoKind::Ready:
            break;
    }
    throw std::logic_error("actorOpResult: a Ready op has no socket result");
}

// Nothing to try before the submit: the overlapped call is the try (an op that completes inside
// it returns there, the socket skipping the port).
ActorIoBegin IoBackend::doActorTry(ActorIoOp*, const ActorIoArgs&, int64_t*) {
    return ActorIoBegin::Pending;
}

// A connect to a closed LOOPBACK port is refused at once, as on Linux. Windows answers the
// peer's reset by sending the SYN again, by design, and reports the refusal only after its
// retries: 2 s measured, for every program asking whether a local server is up. A SYN cannot
// be lost on loopback, so there the retries buy nothing; on a real network they cover a lost
// SYN and stay.
static void refuseLoopbackAtOnce(SOCKET sock, const sockaddr_in& to) {
    if ((ntohl(to.sin_addr.s_addr) >> 24) != 127) return;
    const DWORD on = 1;
    setsockopt(sock, IPPROTO_TCP, TCP_NOSYNRETRIES, reinterpret_cast<const char*>(&on), sizeof(on));
}

ActorIoBegin IoBackend::doActorSubmit(ActorIoOp* op, const ActorIoArgs& args, int64_t* result) {
    ZeroMemory(&op->ov, sizeof(OVERLAPPED));
    op->kind = args.kind;
    op->cancelled = false;
    op->sock = static_cast<SOCKET>(args.sock);
    if (args.kind == ActorIoKind::Ready) {
        // Claim the token's completion, or install the actor as its waiter: one step under the
        // lock, or a completion landing between a check and an install parks the actor forever.
        auto lock = ioMutexLock(opMutex_);
        auto it = pendingOps_.find(reinterpret_cast<OVERLAPPED*>(args.sock));
        if (it == pendingOps_.end() || it->second->type != IoOpType::EXTERNAL) {
            lastError_ = ERROR_INVALID_PARAMETER;
            *result = -static_cast<int64_t>(ERROR_INVALID_PARAMETER);
            return ActorIoBegin::Done;
        }
        IoOperation* ext = it->second;
        if (ext->completed) {
            ext->completed = false;
            *result = ext->extResult;
            ext->extResult = 0;
            return ActorIoBegin::Done;
        }
        op->external = ext;
        actorIoHold(op);
        ext->waiter = op;
        return ActorIoBegin::Pending;
    }

    // A socket a sync accept or connect handed out joins the port at its first overlapped op.
    if (const DWORD bindErr = bindIfUnbound(op->sock)) {
        *result = -static_cast<int64_t>(bindErr);
        return ActorIoBegin::Done;
    }
    DWORD bytes = 0;
    BOOL inlineDone = FALSE;
    DWORD err = 0;
    const uint64_t tSys = ioStatsOn() ? ioStatNow() : 0;
    switch (args.kind) {
        case ActorIoKind::Read:
        case ActorIoKind::Write: {
            WSABUF wsaBuf;
            wsaBuf.buf = static_cast<char*>(args.buf);
            wsaBuf.len = static_cast<ULONG>(args.size);
            actorIoHold(op);
            int r;
            if (args.kind == ActorIoKind::Read) {
                DWORD flags = 0;
                r = WSARecv(op->sock, &wsaBuf, 1, &bytes, &flags, &op->ov, nullptr);
            } else {
                r = WSASend(op->sock, &wsaBuf, 1, &bytes, 0, &op->ov, nullptr);
            }
            inlineDone = r == 0;
            if (r != 0) err = static_cast<DWORD>(WSAGetLastError());
            break;
        }
        case ActorIoKind::Accept: {
            op->acceptSock = WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP, nullptr, 0, WSA_FLAG_OVERLAPPED);
            if (op->acceptSock == INVALID_SOCKET) {
                *result = -static_cast<int64_t>(WSAGetLastError());
                return ActorIoBegin::Done;
            }
            actorIoHold(op);
            inlineDone = acceptExFn_(op->sock, op->acceptSock, op->acceptBuffer, 0, sizeof(sockaddr_in6) + 16,
                                     sizeof(sockaddr_in6) + 16, &bytes, &op->ov);
            if (!inlineDone) err = static_cast<DWORD>(WSAGetLastError());
            break;
        }
        case ActorIoKind::Connect: {
            // ConnectEx requires the socket to be bound first.
            sockaddr_in localAddr = {};
            localAddr.sin_family = AF_INET;
            localAddr.sin_addr.s_addr = INADDR_ANY;
            localAddr.sin_port = 0;
            sockaddr_in remoteAddr = {};
            if (bind(op->sock, (sockaddr*)&localAddr, sizeof(localAddr)) == SOCKET_ERROR) {
                *result = -static_cast<int64_t>(WSAGetLastError());
                return ActorIoBegin::Done;
            }
            // Resolve host. getaddrinfo, NOT inet_pton: inet_pton parses a numeric address and
            // NOTHING ELSE, so a hostname would leave sin_addr zeroed and the failure would
            // travel as a connect to 0.0.0.0, surfacing as WSAEADDRNOTAVAIL from ConnectEx,
            // which names neither DNS nor the host.
            if (!resolveIpv4(args.host, args.port, remoteAddr)) {
                const int e = WSAGetLastError();
                *result = -static_cast<int64_t>(e ? e : WSAHOST_NOT_FOUND);
                return ActorIoBegin::Done;
            }
            refuseLoopbackAtOnce(op->sock, remoteAddr);
            noDelay(op->sock);
            if (!connectExFn_) {
                *result = -static_cast<int64_t>(WSAEOPNOTSUPP);
                return ActorIoBegin::Done;
            }
            actorIoHold(op);
            inlineDone = connectExFn_(op->sock, (sockaddr*)&remoteAddr, sizeof(remoteAddr), nullptr, 0, nullptr,
                                      &op->ov);
            if (!inlineDone) err = static_cast<DWORD>(WSAGetLastError());
            break;
        }
        case ActorIoKind::Ready:
            break;
    }
    if (tSys) {
        ioStatAdd(IoStat::SubmitSyscalls, 1);
        ioStatAdd(IoStat::SubmitSyscallCycles, ioStatNow() - tSys);
    }
    if (inlineDone && skipPortOnSuccess_) {
        // Done inside the call, and no packet comes: the op is the actor's again.
        actorIoUnhold(op);
        *result = actorOpResult(op, bytes, 0);
        return ActorIoBegin::Done;
    }
    if (inlineDone || err == WSA_IO_PENDING || err == ERROR_IO_PENDING) return ActorIoBegin::Pending;
    // Failed in the call: nothing was queued.
    actorIoUnhold(op);
    *result = actorOpResult(op, 0, err);
    return ActorIoBegin::Done;
}

bool IoBackend::doActorWithdraw(ActorIoOp* op) {
    if (op->kind == ActorIoKind::Ready) {
        // The caller's own I/O against the token is what is in flight: cancelled, its completion
        // (aborted, or with what it already moved) still comes to this waiter, which waits for it.
        // Ending the wait without it would leave the caller re-issuing on an OVERLAPPED the kernel
        // still owns.
        auto lock = ioMutexLock(opMutex_);
        auto* ext = static_cast<IoOperation*>(op->external);
        if (ext->waiter == op) CancelIoEx(ext->fileHandle, &ext->overlapped);
        return false;
    }
    // The socket the op is on (the listener, for an accept); its own OVERLAPPED, which no other op
    // uses while this one is pending. The completion always comes.
    op->cancelled = true;
    CancelIoEx(reinterpret_cast<HANDLE>(op->sock), &op->ov);
    return false;
}

void IoBackend::doActorAbandonAtShutdown(const std::vector<ActorIoOp*>& ops) {
    // A pending socket op's packet is still to come and names the op; it must be off the port
    // before the actor holding the op is freed, or a later poll reads freed memory.
    std::unordered_set<OVERLAPPED*> expected;
    for (ActorIoOp* op : ops) {
        if (op->kind == ActorIoKind::Ready) {
            auto lock = ioMutexLock(opMutex_);
            auto* ext = static_cast<IoOperation*>(op->external);
            if (ext->waiter == op) ext->waiter = nullptr;
        } else {
            CancelIoEx(reinterpret_cast<HANDLE>(op->sock), &op->ov);
            expected.insert(&op->ov);
        }
        op->pending.store(false, std::memory_order_release);
    }
    std::vector<OVERLAPPED_ENTRY> others;
    while (!expected.empty()) {
        OVERLAPPED_ENTRY entries[64];
        ULONG n = 0;
        if (!GetQueuedCompletionStatusEx(completionPort_, entries, 64, &n, 100, FALSE)) continue;
        for (ULONG i = 0; i < n; ++i) {
            if (expected.erase(entries[i].lpOverlapped) == 0) others.push_back(entries[i]);
        }
    }
    // Everything else goes back, for whoever polls next (a wake packet is dropped: no worker
    // waits for it).
    for (const OVERLAPPED_ENTRY& e : others) {
        if (e.lpOverlapped) {
            PostQueuedCompletionStatus(completionPort_, e.dwNumberOfBytesTransferred, e.lpCompletionKey,
                                       e.lpOverlapped);
        }
    }
}

// ---------------------------------------------------------------------------
// Sync paths
// ---------------------------------------------------------------------------

SocketHandle IoBackend::doSyncAccept(SocketHandle listenSocket) {
    SOCKET clientSock = accept(static_cast<SOCKET>(listenSocket), nullptr, nullptr);
    if (clientSock == INVALID_SOCKET) {
        lastError_ = WSAGetLastError();
        return INVALID_SOCKET_HANDLE;
    }
    noDelay(clientSock);
    return handOutUnbound(clientSock);
}

int64_t IoBackend::syncRead(SocketHandle socket, void* buffer, size_t size) {
    int result = recv(static_cast<SOCKET>(socket), static_cast<char*>(buffer),
                      static_cast<int>(size), 0);
    if (result == SOCKET_ERROR) return -static_cast<int64_t>(WSAGetLastError());
    return static_cast<int64_t>(result);
}

int64_t IoBackend::syncWrite(SocketHandle socket, const void* buffer, size_t size) {
    int result = ::send(static_cast<SOCKET>(socket), static_cast<const char*>(buffer),
                        static_cast<int>(size), 0);
    if (result == SOCKET_ERROR) return -static_cast<int64_t>(WSAGetLastError());
    return static_cast<int64_t>(result);
}

SocketHandle IoBackend::doSyncConnect(const char* host, uint16_t port) {
    // DNS resolution via getaddrinfo (handles both hostnames and IP addresses)
    sockaddr_in remoteAddr = {};
    if (!resolveIpv4(host, port, remoteAddr)) {
        lastError_ = WSAGetLastError();
        return INVALID_SOCKET_HANDLE;
    }

    SOCKET sock = WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP,
                              nullptr, 0, WSA_FLAG_OVERLAPPED);
    if (sock == INVALID_SOCKET) {
        lastError_ = WSAGetLastError();
        return INVALID_SOCKET_HANDLE;
    }

    refuseLoopbackAtOnce(sock, remoteAddr);
    noDelay(sock);
    if (::connect(sock, reinterpret_cast<const sockaddr*>(&remoteAddr),
                  static_cast<int>(sizeof(remoteAddr))) == SOCKET_ERROR) {
        lastError_ = WSAGetLastError();
        closesocket(sock);
        return INVALID_SOCKET_HANDLE;
    }
    // Handed out like the accepted ones: unbound until its first overlapped op binds it, so a
    // connected socket handed to an actor still completes there, and a thread's blocking calls
    // on it pay for no port.
    return handOutUnbound(sock);
}

// ---------------------------------------------------------------------------
// The poll
// ---------------------------------------------------------------------------

// The wakeup() packets this thread's last poll took (lastPollWakes).
static thread_local int t_pollWakes = 0;

int IoBackend::lastPollWakes() { return t_pollWakes; }

int IoBackend::doPoll(std::vector<IoCompletion>& completions, int timeoutMs) {
    completions.clear();
    t_pollWakes = 0;
    DWORD timeout = (timeoutMs < 0) ? INFINITE : static_cast<DWORD>(timeoutMs);

    OVERLAPPED_ENTRY entries[64];
    ULONG numEntries = 0;

    const bool stats = ioStatsOn();
    const uint64_t tWait = stats ? ioStatNow() : 0;
    BOOL result = GetQueuedCompletionStatusEx(completionPort_, entries, 64,
                                               &numEntries, timeout, FALSE);
    const uint64_t tReady = stats ? ioStatNow() : 0;
    if (stats) {
        ioStatAdd(IoStat::PollCalls, 1);
        ioStatAdd(IoStat::PollCycles, tReady - tWait);
        if (result) ioStatAdd(IoStat::PollEvents, numEntries);
        else ioStatAdd(IoStat::PollEmpty, 1);
    }

    if (!result) {
        DWORD err = GetLastError();
        if (err == WAIT_TIMEOUT) {
            return 0;
        }
        lastError_ = err;
        return -1;
    }

    completions.reserve(numEntries);

    for (ULONG i = 0; i < numEntries; i++) {
        OVERLAPPED* overlapped = entries[i].lpOverlapped;
        if (!overlapped) {
            ++t_pollWakes;   // a wakeup(): it only had to end the wait
            continue;
        }
        DWORD bytesTransferred = entries[i].dwNumberOfBytesTransferred;

        if (entries[i].lpCompletionKey == kSocketKey) {
            auto* tag = reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(overlapped) + sizeof(OVERLAPPED));
            if (*tag == kBackendIoTag) {
                // An io_*_async socket op: in no map, so this loop owns it outright.
                auto* op = reinterpret_cast<IoOperation*>(overlapped);
                DWORD flags = 0;
                const DWORD err =
                    op->completedInline ||
                            WSAGetOverlappedResult(op->socket, overlapped, &bytesTransferred, FALSE, &flags)
                        ? 0
                        : static_cast<DWORD>(WSAGetLastError());
                completions.push_back(finishSocketOp(op, bytesTransferred, err));
                continue;
            }
            if (*tag == kActorIoTag) {
                // An actor's op: the packet names it, and its reference keeps the actor alive.
                auto* op = reinterpret_cast<ActorIoOp*>(overlapped);
                DWORD flags = 0;
                const DWORD err = WSAGetOverlappedResult(op->sock, overlapped, &bytesTransferred, FALSE, &flags)
                                      ? 0
                                      : static_cast<DWORD>(WSAGetLastError());
                const int64_t r = actorOpResult(op, bytesTransferred, err);
                if (stats) {
                    ioStatAdd(IoStat::OpSyscalls, 1);
                    IoCompletionStamp& stamp = ioStatCurrentCompletion();
                    stamp.tReady = tReady;
                    stamp.tDone = ioStatNow();
                    stamp.pollThread = ioStatThread();
                }
                actorIoComplete(op, r);
                if (stats) ioStatCurrentCompletion() = IoCompletionStamp{};
                continue;
            }
            throw std::logic_error("doPoll: a socket packet whose OVERLAPPED is neither op kind");
        }

        // An EXTERNAL channel's packet (its handle's own key).
        //
        // HELD FROM THE LOOKUP THROUGH THE LAST USE OF `op`: an EXTERNAL op is deliberately NOT
        // erased below -- it is a durable channel owned by prepare/release -- so it stays
        // reachable by `doReleaseExternal`, which erases and deletes it. Releasing this lock
        // after the lookup would let release free an op this loop is still reading.
        auto lock = ioMutexLock(opMutex_);
        auto it = pendingOps_.find(overlapped);
        if (it == pendingOps_.end()) continue;   // released, and freed once the kernel was done
        IoOperation* op = it->second;
        if (op->released) {
            // Released mid-flight; this is the cancellation it was waiting for. The kernel is done
            // with the OVERLAPPED now, so the op can finally go, and its binding with it (a cache
            // entry that outlives the handle silently unbinds the next handle to reuse its value).
            pendingOps_.erase(it);
            forgetHandleAssociation(op->fileHandle);
            delete op;
            continue;
        }
        ActorIoOp* waiter = op->waiter;   // taken under the lock; completed outside it
        op->waiter = nullptr;

        // THE USE-AFTER-FREE WINDOW: between finding `op` and reading it. Holding the lock
        // across this point is what closes it; a yield here is the falsifier.
        racePerturbYield();  // expose the doPoll/doReleaseExternal window

        // A NON-SOCKET op must not go through the WSA form: it reports a plain handle's failure
        // with an unrelated Winsock error.
        DWORD moved = 0;
        const int64_t r = GetOverlappedResult(op->fileHandle, overlapped, &moved, FALSE)
                              ? static_cast<int64_t>(moved)
                              : -static_cast<int64_t>(GetLastError());
        if (!waiter) {
            // The caller issues its I/O and only then parks, so the completion can land before
            // the waiter: buffered for it, never dropped (dropped, a fast I/O parks its actor
            // forever).
            op->completed = true;
            op->extResult = r;
            continue;
        }
        lock.unlock();
        actorIoComplete(waiter, r);
    }

    return static_cast<int>(completions.size());
}

IoCompletion IoBackend::finishSocketOp(IoOperation* op, DWORD bytesTransferred, DWORD err) {
    IoCompletion completion{};
    completion.type = op->type;
    completion.result.bytesTransferred = bytesTransferred;
    completion.result.socket = static_cast<SocketHandle>(op->socket);
    if (err == 0) {
        completion.result.success = true;
        if (op->type == IoOpType::ACCEPT) {
            if (const DWORD bindErr = finishAccepted(op->socket, op->acceptSocket)) {
                completion.result.success = false;
                completion.result.errorCode = static_cast<int>(bindErr);
            } else {
                completion.result.acceptedSocket = static_cast<SocketHandle>(op->acceptSocket);
            }
        }
    } else {
        completion.result.success = false;
        completion.result.errorCode = static_cast<int>(err);
        // A failed accept still owns the socket AcceptEx was given; nothing else ever sees it,
        // so it is closed here or never.
        if (op->type == IoOpType::ACCEPT) closesocket(op->acceptSocket);
    }
    delete op;
    return completion;
}

void IoBackend::doWakeup() {
    if (!completionPort_) return;
    // Null OVERLAPPED: GetQueuedCompletionStatusEx returns, and doPoll skips it.
    ioStatCount(IoStat::WakeupPosts);
    PostQueuedCompletionStatus(completionPort_, 0, 0, nullptr);
}

#endif // _WIN32
