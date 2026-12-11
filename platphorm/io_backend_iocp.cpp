// Windows IOCP implementation of IoBackend (see io_backend.h). Compiles only on
// Windows; the Linux epoll counterpart is io_backend_epoll.cpp.

#include <platphorm/io_backend.h>
#include <platphorm/actor_io_stats.h>   // actor-io-stats: opMutex_, the submit and poll syscalls
#include <platphorm/race_perturb.h>   // racePerturbYield -- widens the doPoll/release window

#ifdef _WIN32

// Winsock's backlog hint (ws2def.h), missing from MinGW's headers: a negative backlog asks for
// that depth exactly.
#ifndef SOMAXCONN_HINT
#define SOMAXCONN_HINT(b) (-(b))
#endif

IoBackend::IoBackend()  { initialize(); }
IoBackend::~IoBackend() { shutdown(); }

const char* IoBackend::getErrorMessage(int errorCode) {
    thread_local char buf[256];
    FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                   nullptr, errorCode, 0, buf, sizeof(buf), nullptr);
    return buf;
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

    // Load AcceptEx function pointer
    SOCKET tempSocket = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (tempSocket != INVALID_SOCKET) {
        GUID acceptExGuid = WSAID_ACCEPTEX;
        DWORD bytes;
        WSAIoctl(tempSocket, SIO_GET_EXTENSION_FUNCTION_POINTER,
                 &acceptExGuid, sizeof(acceptExGuid),
                 &acceptExFn_, sizeof(acceptExFn_),
                 &bytes, nullptr, nullptr);
        closesocket(tempSocket);
    }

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
        cancellableOps_.clear();   // aliases the same ops, already deleted above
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
    if (CreateIoCompletionPort(reinterpret_cast<HANDLE>(sock), completionPort_, static_cast<ULONG_PTR>(sock), 0) ==
        nullptr) {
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

void IoBackend::doCloseSocket(SocketHandle socket) {
    if (socket == INVALID_SOCKET_HANDLE) return;
    closesocket(static_cast<SOCKET>(socket));
}

IoOperation* IoBackend::newSocketOp(IoOpType type, SOCKET sock, IoCallback callback,
                                    void* userData) {
    auto* op = new IoOperation();
    ZeroMemory(&op->overlapped, sizeof(OVERLAPPED));
    op->type = type;
    op->socket = sock;
    op->callback = callback;
    op->userData = userData;
    return op;
}

void IoBackend::trackOp(IoOperation* op) {
    auto lock = ioMutexLock(opMutex_);
    pendingOps_[&op->overlapped] = op;
    if (op->opId) cancellableOps_[op->opId] = op;
}

void IoBackend::dropFailedOp(IoOperation* op) {
    {
        auto lock = ioMutexLock(opMutex_);
        pendingOps_.erase(&op->overlapped);
        if (op->opId) cancellableOps_.erase(op->opId);
    }
    delete op;
}

bool IoBackend::doSubmitAccept(SocketHandle listenSocket, IoCallback callback, void* userData) {
    SOCKET listenSock = static_cast<SOCKET>(listenSocket);

    // Create socket for incoming connection
    SOCKET acceptSock = WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP,
                                    nullptr, 0, WSA_FLAG_OVERLAPPED);
    if (acceptSock == INVALID_SOCKET) {
        lastError_ = WSAGetLastError();
        return false;
    }

    IoOperation* op = newSocketOp(IoOpType::ACCEPT, listenSock, callback, userData);
    op->acceptSocket = acceptSock;
    trackOp(op);

    DWORD bytesReceived;
    BOOL result = acceptExFn_(listenSock, acceptSock,
                               op->acceptBuffer, 0,
                               sizeof(sockaddr_in6) + 16,
                               sizeof(sockaddr_in6) + 16,
                               &bytesReceived, &op->overlapped);

    if (!result && WSAGetLastError() != ERROR_IO_PENDING) {
        lastError_ = WSAGetLastError();
        closesocket(acceptSock);
        dropFailedOp(op);
        return false;
    }

    return true;
}

bool IoBackend::doSubmitRead(SocketHandle socket, void* buffer, size_t bufferSize,
                             IoCallback callback, void* userData, uint64_t* outOpId) {
    SOCKET sock = static_cast<SOCKET>(socket);

    IoOperation* op = newSocketOp(IoOpType::READ, sock, callback, userData);
    op->opId = outOpId ? nextOpId() : 0;   // 0 = not cancellable
    op->buffer = static_cast<char*>(buffer);
    op->bufferSize = bufferSize;

    WSABUF wsaBuf;
    wsaBuf.buf = op->buffer;
    wsaBuf.len = static_cast<ULONG>(op->bufferSize);

    // Track BEFORE submit. pendingOps_ is keyed by the OVERLAPPED address
    // because that is what IOCP hands back on completion; cancellableOps_ is
    // keyed by the never-reused opId because that is what a CALLER holds, and a
    // caller's copy can outlive the op.
    trackOp(op);
    if (outOpId) {
        *outOpId = op->opId;
    }

    DWORD flags = 0;
    const uint64_t tSys = ioStatsOn() ? ioStatNow() : 0;
    int result = WSARecv(sock, &wsaBuf, 1, nullptr, &flags, &op->overlapped, nullptr);
    if (tSys) {
        ioStatAdd(IoStat::SubmitSyscalls, 1);
        ioStatAdd(IoStat::SubmitSyscallCycles, ioStatNow() - tSys);
    }

    if (result == SOCKET_ERROR && WSAGetLastError() != WSA_IO_PENDING) {
        lastError_ = WSAGetLastError();
        if (outOpId) { *outOpId = 0; }
        dropFailedOp(op);
        return false;
    }

    return true;
}

// ---------------------------------------------------------------------------
// Non-socket handle reads
// ---------------------------------------------------------------------------

// Associate a handle with the completion port, once. A SECOND association of
// the same handle FAILS (ERROR_INVALID_PARAMETER), so this is a correctness
// record and not a cache -- dropping it turns the second submit on a handle
// into a hard error. Caller holds opMutex_.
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
    op->opId = nextOpId();          // ALWAYS cancellable: a park needs a timeout
    op->type = IoOpType::EXTERNAL;
    op->socket = INVALID_SOCKET;    // not a socket op; see IoOperation::fileHandle
    op->fileHandle = h;
    op->buffer = nullptr;           // the CALLER owns the buffer it reads into
    op->bufferSize = 0;
    op->userData = nullptr;
    op->completed = false;
    op->extResult = 0;
    op->pendingDiscard = 0;
    op->released = false;

    auto lock = ioMutexLock(opMutex_);
    if (!associateHandle(h)) {
        delete op;
        return nullptr;
    }
    pendingOps_[&op->overlapped] = op;
    cancellableOps_[op->opId] = op;
    return &op->overlapped;
}

int IoBackend::doClaimExternal(void* overlapped, IoCallback callback,
                               int64_t* outResult, uint64_t* outOpId) {
    auto lock = ioMutexLock(opMutex_);
    auto it = pendingOps_.find(static_cast<OVERLAPPED*>(overlapped));
    if (it == pendingOps_.end()) return 0;
    IoOperation* op = it->second;
    if (op->completed) {
        // Already landed while the caller was between issuing its I/O and
        // getting here. Hand it over and re-arm the buffer for next time.
        op->completed = false;
        if (outResult) *outResult = op->extResult;
        op->extResult = 0;
        return 2;
    }
    op->callback = callback;
    if (outOpId) *outOpId = op->opId;
    return 1;
}

// Cancel the read in flight against this token, so a parked waiter is released now
// instead of at its deadline.
//
// THE LOCK SPANS THE CancelIoEx for the reason `doCancelOp` spells out at length: what is
// acted on is `&op->overlapped`, and doPoll must take the same lock to erase and delete an
// op, so holding it is what stops the address being freed underneath the call. CancelIoEx
// does not wait for the completion -- it queues an aborted one and returns -- so nothing
// blocks here.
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

void IoBackend::doDiscardExternalCompletion(void* overlapped) {
    auto lock = ioMutexLock(opMutex_);
    auto it = pendingOps_.find(static_cast<OVERLAPPED*>(overlapped));
    if (it == pendingOps_.end()) return;
    IoOperation* op = it->second;
    // Drop the waiter first: it has given up, and leaving it installed would
    // let the abort wake an actor that is no longer parked on this.
    op->callback = nullptr;
    if (op->completed) {
        op->completed = false;      // already here -- discard it in place
        op->extResult = 0;
    } else {
        ++op->pendingDiscard;       // still in flight -- drop it on arrival
    }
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
        op->callback = nullptr;     // nobody is waiting on this any more

        CancelIoEx(op->fileHandle, &op->overlapped);
        if (!HasOverlappedIoCompleted(&op->overlapped)) {
            // Still the kernel's. doPoll frees it when the abort arrives.
            op->released = true;
            return;
        }
        pendingOps_.erase(it);
        cancellableOps_.erase(op->opId);
        // The binding is dropped with the op, so a later handle that inherits this
        // value gets bound instead of being mistaken for this one.
        forgetHandleAssociation(op->fileHandle);
    }
    delete op;
}

bool IoBackend::doSubmitWrite(SocketHandle socket, const void* buffer, size_t bufferSize,
                              IoCallback callback, void* userData) {
    SOCKET sock = static_cast<SOCKET>(socket);

    IoOperation* op = newSocketOp(IoOpType::WRITE, sock, callback, userData);
    op->buffer = const_cast<char*>(static_cast<const char*>(buffer));
    op->bufferSize = bufferSize;

    WSABUF wsaBuf;
    wsaBuf.buf = op->buffer;
    wsaBuf.len = static_cast<ULONG>(op->bufferSize);

    trackOp(op);

    const uint64_t tSys = ioStatsOn() ? ioStatNow() : 0;
    int result = WSASend(sock, &wsaBuf, 1, nullptr, 0, &op->overlapped, nullptr);
    if (tSys) {
        ioStatAdd(IoStat::SubmitSyscalls, 1);
        ioStatAdd(IoStat::SubmitSyscallCycles, ioStatNow() - tSys);
    }

    if (result == SOCKET_ERROR && WSAGetLastError() != WSA_IO_PENDING) {
        lastError_ = WSAGetLastError();
        dropFailedOp(op);
        return false;
    }

    return true;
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

bool IoBackend::doSubmitConnect(SocketHandle socket, const char* host, uint16_t port,
                                IoCallback callback, void* userData) {
    SOCKET sock = static_cast<SOCKET>(socket);

    // ConnectEx requires the socket to be bound first
    sockaddr_in localAddr = {};
    localAddr.sin_family = AF_INET;
    localAddr.sin_addr.s_addr = INADDR_ANY;
    localAddr.sin_port = 0;
    if (bind(sock, (sockaddr*)&localAddr, sizeof(localAddr)) == SOCKET_ERROR) {
        lastError_ = WSAGetLastError();
        return false;
    }

    // Resolve host. getaddrinfo, NOT inet_pton: inet_pton parses a numeric address and
    // NOTHING ELSE, so a hostname would leave sin_addr zeroed and the failure would travel
    // as a connect to 0.0.0.0, surfacing as WSAEADDRNOTAVAIL from ConnectEx, which names
    // neither DNS nor the host. Only a connect from an ACTOR takes this path; one from
    // `main` goes through doSyncConnect below.
    sockaddr_in remoteAddr = {};
    if (!resolveIpv4(host, port, remoteAddr)) {
        lastError_ = WSAGetLastError();
        return false;
    }
    refuseLoopbackAtOnce(sock, remoteAddr);

    IoOperation* op = newSocketOp(IoOpType::CONNECT, sock, callback, userData);

    // Get ConnectEx function pointer
    LPFN_CONNECTEX connectExFn = nullptr;
    GUID connectExGuid = WSAID_CONNECTEX;
    DWORD bytes;
    WSAIoctl(sock, SIO_GET_EXTENSION_FUNCTION_POINTER,
             &connectExGuid, sizeof(connectExGuid),
             &connectExFn, sizeof(connectExFn),
             &bytes, nullptr, nullptr);

    if (!connectExFn) {
        lastError_ = WSAGetLastError();
        delete op;
        return false;
    }

    trackOp(op);

    BOOL result = connectExFn(sock, (sockaddr*)&remoteAddr, sizeof(remoteAddr),
                               nullptr, 0, nullptr, &op->overlapped);

    if (!result && WSAGetLastError() != ERROR_IO_PENDING) {
        lastError_ = WSAGetLastError();
        dropFailedOp(op);
        return false;
    }

    return true;
}

bool IoBackend::doCancelOp(uint64_t opId) {
    if (!opId) return false;
    // The lock spans the CancelIoEx. Resolving the ID under the lock and then
    // acting on the result outside it is NOT enough, because what we act on is
    // &op->overlapped -- a recycled address, and the one identity in this path
    // that is still recycled.
    //
    //   doCancelOp                    doPoll                    actor fiber
    //   lock; find opId; ov = &op->overlapped
    //   UNLOCK ------------------->   erase, delete op
    //                                 (address returned to the allocator)
    //                                                           re-arm: new
    //                                                           IoOperation at
    //                                                           the SAME address
    //   CancelIoEx(sock, ov) ------------------------------->   aborts THAT op
    //
    // The victim is a live read that was submitted after the cancel was
    // decided, so its abort carries a matching generation and is accepted:
    // io_select sees IoComplete with no Timer to explain it and returns the
    // -995 abort status as a byte count. Keying the LOOKUP by a never-reused ID
    // (which is what made a lost race a clean miss) does nothing about it,
    // because the hazard is in the pointer the lookup hands back.
    //
    // Holding opMutex_ across the call closes it: doPoll must take the same
    // lock to erase the op, and it only deletes after that erase, so the op
    // cannot be freed underneath us. CancelIoEx does not wait for the
    // completion -- it queues an aborted one and returns -- so nothing blocks
    // here. The epoll backend holds its ioMutex_ for the whole of its
    // doCancelOp for the same reason.
    auto lock = ioMutexLock(opMutex_);
    // Look up by ID, not by the OVERLAPPED address.
    // Lost race: completion already drained, the entry is gone, and because
    // IDs are never reused this MISSES rather than resolving to whichever
    // op inherited the recycled address. Caller treats false as "no
    // cancellation needed" and proceeds with what the completion delivered.
    auto it = cancellableOps_.find(opId);
    if (it == cancellableOps_.end()) return false;
    // Don't remove from pendingOps_ here -- let the IOCP completion drain
    // naturally. CancelIoEx posts an aborted completion to the IOCP queue; the
    // regular doPoll path will erase the entry.
    // A handle op stores its handle in fileHandle, not socket -- `socket` is
    // INVALID_SOCKET there, and cancelling on that silently cancels nothing.
    IoOperation* op = it->second;
    HANDLE target = (op->type == IoOpType::EXTERNAL)
        ? op->fileHandle
        : reinterpret_cast<HANDLE>(op->socket);
    BOOL ok = CancelIoEx(target, &op->overlapped);
    return ok != FALSE;
}

SocketHandle IoBackend::doSyncAccept(SocketHandle listenSocket) {
    SOCKET clientSock = accept(static_cast<SOCKET>(listenSocket), nullptr, nullptr);
    if (clientSock == INVALID_SOCKET) {
        lastError_ = WSAGetLastError();
        return INVALID_SOCKET_HANDLE;
    }
    return handOutBound(clientSock);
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
    if (::connect(sock, reinterpret_cast<const sockaddr*>(&remoteAddr),
                  static_cast<int>(sizeof(remoteAddr))) == SOCKET_ERROR) {
        lastError_ = WSAGetLastError();
        closesocket(sock);
        return INVALID_SOCKET_HANDLE;
    }
    // Bound like the accepted ones: a connected socket handed to an actor would otherwise park
    // its first read forever, the completion going nowhere.
    return handOutBound(sock);
}

int IoBackend::doPoll(std::vector<IoCompletion>& completions, int timeoutMs) {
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

    completions.clear();
    completions.reserve(numEntries);

    for (ULONG i = 0; i < numEntries; i++) {
        OVERLAPPED* overlapped = entries[i].lpOverlapped;
        DWORD bytesTransferred = entries[i].dwNumberOfBytesTransferred;

        IoOperation* op = nullptr;
        bool isExternal = false;
        IoCallback extCallback;      // taken under the lock; invoked outside it
        // HELD FROM THE LOOKUP THROUGH THE LAST USE OF `op`, which is why it is a
        // unique_lock out here rather than a lock_guard scoped to the lookup.
        //
        // An EXTERNAL op is deliberately NOT erased below -- it is a durable channel
        // owned by prepare/release -- so it stays reachable by
        // `doReleaseExternal`, which erases it and `delete`s it. Releasing this lock
        // after the lookup would leave a window in which release could free an op
        // this loop is still reading (the read at `op->pendingDiscard` below).
        //
        // `doReleaseExternal`'s own comment argues the free is safe because "doPoll's
        // lookup simply misses" -- true for a lookup that has not happened yet, and
        // not for one already in flight. A NON-external op is unaffected: it is erased
        // from `pendingOps_` under this lock, so release cannot find it and this loop
        // owns it outright from that point.
        auto lock = ioMutexLock(opMutex_);
        {
            auto it = pendingOps_.find(overlapped);
            if (it != pendingOps_.end()) {
                op = it->second;
                isExternal = (op->type == IoOpType::EXTERNAL);
                if (isExternal && op->released) {
                    // Released mid-flight; this is the cancellation it was
                    // waiting for. The kernel is done with the OVERLAPPED now,
                    // so the op can finally go.
                    pendingOps_.erase(it);
                    cancellableOps_.erase(op->opId);
                    // The binding goes WITH the op. This is the deferred half of
                    // doReleaseExternal, so it is the second place a handle can stop
                    // being used, and a cache entry that outlives the handle is what
                    // silently unbinds the next handle to reuse its value.
                    forgetHandleAssociation(op->fileHandle);
                    delete op;
                    continue;
                }
                if (isExternal) {
                    // NOT erased and NOT retired: an EXTERNAL op is a durable
                    // channel owned by prepare/release, and the caller may
                    // re-issue against this same OVERLAPPED. Erasing here would
                    // make the second completion arrive with no op to find it.
                    //
                    // The waiter may not exist yet -- the caller issues its I/O
                    // and only then parks -- so an unclaimed completion is
                    // BUFFERED on the op instead of dropped. Dropping it is the
                    // shape that parks an actor forever on a fast I/O.
                    extCallback = op->callback;
                    op->callback = nullptr;
                } else {
                    pendingOps_.erase(it);
                    // Retire the cancellation ID with the op. From here a cancel
                    // naming it is a clean miss -- which is the point: the op is
                    // about to be deleted and its address reissued.
                    if (op->opId) cancellableOps_.erase(op->opId);
                }
            }
        }

        // THE USE-AFTER-FREE WINDOW: between finding `op` and reading it. Were the
        // lookup lock released here, `doReleaseExternal` could take it, erase an
        // EXTERNAL op and delete it before the reads below. Holding the lock across
        // this point is what closes it, and a yield here is
        // the falsifier: with the lock dropped a perturb build reproduces the free
        // on demand, and with it held release simply waits.
        racePerturbYield();  // expose the doPoll/doReleaseExternal window


        if (op) {
            IoCompletion completion;
            completion.type = op->type;
            completion.result.bytesTransferred = bytesTransferred;
            completion.userData = op->userData;
            completion.callback = op->callback;

            // Store the socket this operation was on (for all operation types)
            completion.result.socket = static_cast<SocketHandle>(op->socket);

            // A NON-SOCKET op must not go through the WSA form. Both take the
            // same-width first argument and the WSA form does not reject a
            // plain handle loudly -- it reports a failure with a Winsock error
            // that has nothing to do with what happened, which would surface as
            // a spurious I/O error on every completed watch.
            if (isExternal) {
                completion.result.socket = static_cast<SocketHandle>(
                    reinterpret_cast<intptr_t>(op->fileHandle));
                DWORD moved = 0;
                if (GetOverlappedResult(op->fileHandle, overlapped, &moved, FALSE)) {
                    completion.result.success = true;
                    completion.result.errorCode = 0;
                    completion.result.bytesTransferred = moved;
                } else {
                    completion.result.success = false;
                    completion.result.errorCode = static_cast<int>(GetLastError());
                }
                if (extCallback) {
                    completion.callback = extCallback;
                } else {
                    // Already holding `opMutex_` -- see the note at the lookup.
                    // Re-acquiring it would open a gap in which release could free
                    // `op` underneath this read.
                    if (op->pendingDiscard > 0) {
                        // A waiter timed out and cancelled; this is that abort
                        // arriving. Dropping it is the whole point.
                        --op->pendingDiscard;
                    } else {
                        op->completed = true;
                        op->extResult = completion.result.success
                            ? static_cast<int64_t>(completion.result.bytesTransferred)
                            : -static_cast<int64_t>(completion.result.errorCode);
                    }
                }
                completions.push_back(completion);
                continue;       // NOT deleted: release owns this op
            }

            // From here the op is NON-external and was erased from `pendingOps_`
            // above, so nothing else can find it and this loop owns it. Dropping the
            // lock keeps the socket path's blocking-shaped calls off it.
            lock.unlock();

            // Check for errors
            DWORD flags;
            if (WSAGetOverlappedResult(op->socket, overlapped, &bytesTransferred, FALSE, &flags)) {
                completion.result.success = true;
                completion.result.errorCode = 0;

                // For accept, associate new socket with completion port and return it
                if (op->type == IoOpType::ACCEPT) {
                    setsockopt(op->acceptSocket, SOL_SOCKET, SO_UPDATE_ACCEPT_CONTEXT,
                               (char*)&op->socket, sizeof(op->socket));
                    int nodelay = 1;
                    setsockopt(op->acceptSocket, IPPROTO_TCP, TCP_NODELAY,
                               (char*)&nodelay, sizeof(nodelay));
                    if (const DWORD err = bindSocketToPort(op->acceptSocket)) {
                        // Unbound, every overlapped op on it would park forever: a failed accept.
                        completion.result.success = false;
                        completion.result.errorCode = static_cast<int>(err);
                        closesocket(op->acceptSocket);
                    } else {
                        completion.result.acceptedSocket = static_cast<SocketHandle>(op->acceptSocket);
                    }
                }
            } else {
                completion.result.success = false;
                completion.result.errorCode = WSAGetLastError();
                // A failed accept still owns the socket AcceptEx was given; nothing else
                // ever sees it, so it is closed here or never.
                if (op->type == IoOpType::ACCEPT) closesocket(op->acceptSocket);
            }
            // actor-io-stats: this completion's stamp (dequeued at tReady, settled now, here).
            if (stats) {
                ioStatAdd(IoStat::OpSyscalls, 1);
                completion.tReady = tReady;
                completion.tDone = ioStatNow();
                completion.pollThread = ioStatThread();
            }

            completions.push_back(completion);
            delete op;
        }
    }

    return static_cast<int>(completions.size());
}

void IoBackend::doWakeup() {
    if (!completionPort_) return;
    // Null OVERLAPPED + key 0: doPoll's pendingOps_ lookup misses, so no
    // completion gets pushed; but GetQueuedCompletionStatusEx returns
    // immediately. One post per blocked worker is enough.
    ioStatCount(IoStat::WakeupPosts);
    PostQueuedCompletionStatus(completionPort_, 0, 0, nullptr);
}

#endif // _WIN32
