// ============================================================================
// IO Backend Tests for IRGen
// Progressive echo server tests:
// 1. Pure C++ sync echo server with C++ client
// 2. Pure C++ async echo server with C++ client
// 3. Phorm sync echo server with C++ client (via IRGen)
// 4. Phorm async echo server with C++ client (via IRGen)
// ============================================================================

#include <platphorm/io_backend.h>

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <thread>
#include <chrono>
#include <atomic>
#include <cerrno>
#include <iterator>   // std::size
#include <string>
#include <type_traits>   // std::remove_cv_t
#include <vector>
#include <iostream>
#ifndef _WIN32
#include <sys/time.h>   // timeval for SO_RCVTIMEO (readWithDeadline)
#else
#include <windows.h>    // GetProcessHandleCount: the failed-accept leak test
#endif

// ============================================================================
// Test Infrastructure
// ============================================================================

// How long the client keeps trying to reach a server that is not listening YET. The
// server is a Phorm program its thread must compile first. A refused loopback connect
// fails after ~2 s on Windows (the SYN is retried), so ONE connect after a fixed sleep
// races a cold compile; the client waits for the listener, not the clock.
// A failed run alone waits this long, so it allows for a compile under ASan.
static constexpr auto kClientConnectWindow = std::chrono::milliseconds(60000);

// The calling thread's last socket error, for a failure's reason.
static int lastSocketError() {
#ifdef _WIN32
    return WSAGetLastError();
#else
    return errno;
#endif
}

// A plain BSD socket for the C++ side of these tests.
#ifdef _WIN32
using TestSock = SOCKET;
static const TestSock kNoTestSock = INVALID_SOCKET;
static void closeTestSock(TestSock s) { closesocket(s); }
#else
using TestSock = int;
static const TestSock kNoTestSock = -1;
static void closeTestSock(TestSock s) { close(s); }
#endif

// 127.0.0.1:`port`.
static sockaddr_in loopbackAddr(uint16_t port) {
    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    return addr;
}

// C++ test client - connects (retrying until the server listens), sends data, receives
// echo, verifies. `why` says what happened -- the step that failed and its socket error, or
// "echoed" -- so a caller's INFO can name it: a bare success flag could not tell a refused
// connect from a server that accepted and then went away.
static bool runTestClient(uint16_t port, const std::string& testMessage,
                          std::atomic<bool>& success, std::atomic<bool>& done,
                          std::string& why) {
    const auto connectDeadline = std::chrono::steady_clock::now() + kClientConnectWindow;
#ifdef _WIN32
    WSADATA wsaData;
    if (WSAStartup(MAKEWORD(2, 2), &wsaData) != 0) {
        why = "WSAStartup failed";
        success = false;
        done = true;
        return false;
    }
#endif
    auto finish = [&](bool ok, const std::string& reason) {
#ifdef _WIN32
        WSACleanup();
#endif
        why = reason;
        success = ok;
        done = true;
        return ok;
    };

    const sockaddr_in serverAddr = loopbackAddr(port);

    // A fresh socket per attempt: one whose connect failed is not portably reusable.
    TestSock clientSock = kNoTestSock;
    int attempts = 0;
    while (true) {
        clientSock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (clientSock == kNoTestSock)
            return finish(false, "socket() failed, error " + std::to_string(lastSocketError()));
        ++attempts;
        if (connect(clientSock, (sockaddr*)&serverAddr, sizeof(serverAddr)) == 0) break;
        const int err = lastSocketError();
        closeTestSock(clientSock);
        if (std::chrono::steady_clock::now() >= connectDeadline)
            return finish(false, "connect to port " + std::to_string(port) + " failed for " +
                                 std::to_string(attempts) + " attempts, last error " +
                                 std::to_string(err));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    // Send test message
    const auto sent = ::send(clientSock, testMessage.c_str(),
                             static_cast<int>(testMessage.size()), 0);
    if (sent != static_cast<std::remove_cv_t<decltype(sent)>>(testMessage.size())) {
        const int err = lastSocketError();
        closeTestSock(clientSock);
        return finish(false, "send wrote " + std::to_string(sent) + " of " +
                             std::to_string(testMessage.size()) + " bytes, error " +
                             std::to_string(err));
    }

    // Receive echo
    char recvBuffer[1024];
    const auto received = recv(clientSock, recvBuffer, sizeof(recvBuffer), 0);
    const int recvErr = lastSocketError();
    closeTestSock(clientSock);

    // Verify echo matches
    if (received == static_cast<std::remove_cv_t<decltype(received)>>(testMessage.size()) &&
        std::string(recvBuffer, static_cast<size_t>(received)) == testMessage)
        return finish(true, "echoed");
    if (received <= 0)
        return finish(false, "connected after " + std::to_string(attempts) +
                             " attempts and sent, but recv returned " + std::to_string(received) +
                             " (error " + std::to_string(recvErr) + "): the server never echoed");
    return finish(false, "recv returned " + std::to_string(received) + " bytes that are not the echo");
}

// Bind a test listen socket, retrying briefly before giving up.
//
// allocTestPort() probes a candidate by binding it and then CLOSING it, so
// between that probe and the bind here the port can be taken -- by a second
// conphorm (two gates on one machine), or by the OS handing it out as an
// ephemeral port for one of this suite's own outbound connections. That TOCTOU
// window is inherent to probe-then-release and cannot be closed without handing
// the already-bound socket to the server.
//
// Retrying absorbs the race; a genuinely unavailable port still fails, just not
// on the first unlucky millisecond -- as that one case (requireServerListening),
// not by taking the process down with it.
static SocketHandle openTestListenSocket(uint16_t port) {
    for (int attempt = 0; attempt < 20; ++attempt) {
        SocketHandle s = IoBackend::createListenSocket(IoBackend::kListenLoopback, port,
                                                       IoBackend::kDefaultListenBacklog);
        if (s != INVALID_SOCKET_HANDLE) return s;
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    return INVALID_SOCKET_HANDLE;
}

// Waits up to 5 s for a test's server thread to listen. When it never does -- its listen
// failed (serverDone: another process took the port between allocTestPort's check and the
// bind), or the wait ran out -- the thread is joined BEFORE the test fails: a REQUIRE that
// throws past a joinable std::thread terminates the process (0xC0000409), ending the
// whole run instead of this one case.
static void requireServerListening(std::thread& serverThread, const std::atomic<bool>& serverReady,
                                   const std::atomic<bool>& serverDone, uint16_t port) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!serverReady && !serverDone && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (serverReady) return;
    const bool gaveUp = serverDone;
    serverThread.join();
    FAIL("the server never listened on port " << port
         << (gaveUp ? " (it could not open the port)" : " within 5 s"));
}

// How long a server helper waits for its client before giving up. Deliberately
// LONGER than the 20s the tests allow their clients: the server must not be the
// first to quit, or a slow-but-working client would be reported as a server
// failure.
static constexpr int kAcceptDeadlineSeconds = 30;

// Accept, but BOUNDED.
//
// `IoBackend::syncAccept` blocks forever, so a server helper built on it can
// only return once a client actually connects -- and every test here joins its
// server thread UNCONDITIONALLY. That pair turns any client-side failure into a
// permanent HANG of the whole suite rather than a reported failure, with no
// diagnosis and a manual kill needed. The tests compute deadlines for their own
// waits; this is what makes those deadlines mean something, because a deadline
// followed by an unconditional join is decorative.
//
// Built on the backend's own async path -- submitAccept + poll -- because that
// is where the timeout already lives (IOCP on Windows, epoll on Linux), and it
// is the idiom the async server helper below already uses.
//
// Expiry yields INVALID_SOCKET_HANDLE, which needs no new handling anywhere:
// every call site already treats that as "close up and set serverDone".
static SocketHandle acceptWithDeadline(SocketHandle listenSock, int seconds) {
    if (!IoBackend::submitAccept(listenSock)) {
        return INVALID_SOCKET_HANDLE;
    }
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    std::vector<IoCompletion> completions;
    while (std::chrono::steady_clock::now() < deadline) {
        // Sliced rather than one long poll, so the LOOP owns the deadline: a
        // completion for some other operation must not extend the wait.
        IoBackend::poll(completions, 100);
        for (const auto& c : completions) {
            if (c.type != IoOpType::ACCEPT) continue;
            return c.result.success ? c.result.acceptedSocket
                                    : INVALID_SOCKET_HANDLE;
        }
    }
    return INVALID_SOCKET_HANDLE;
}

// Read, but BOUNDED -- acceptWithDeadline's sibling, for the same reason. `syncRead` blocks
// forever, so a peer that never writes would hang the run with no case recorded and no
// diagnosis. Expiry returns <= 0 and the caller's REQUIRE fails, naming what it waited on.
//
// A socket receive timeout, NOT the async read + poll acceptWithDeadline uses: a server
// thread and the test thread both draining IoBackend::poll would each discard the other's
// completions. SO_RCVTIMEO bounds the plain recv on Windows; on Linux the epoll backend's
// syncRead waits by the same option (fdWaitBudgetMs).
static int64_t readWithDeadline(SocketHandle sock, void* buffer, size_t size, int seconds) {
#ifdef _WIN32
    const DWORD ms = static_cast<DWORD>(seconds) * 1000;
    setsockopt(static_cast<SOCKET>(sock), SOL_SOCKET, SO_RCVTIMEO,
               reinterpret_cast<const char*>(&ms), sizeof(ms));
#else
    timeval tv{};
    tv.tv_sec = seconds;
    setsockopt(static_cast<int>(sock), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
    return IoBackend::syncRead(sock, buffer, size);
}

// Waits for `flag` up to `limit`, polling every 10 ms.
static void waitFor(const std::atomic<bool>& flag, std::chrono::seconds limit) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!flag && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

// runTestClient on a thread of its own, waited for up to `limit` and joined.
static void runTestClientThread(uint16_t port, const std::string& testMessage,
                                std::atomic<bool>& success, std::atomic<bool>& done,
                                std::string& why, std::chrono::seconds limit) {
    std::thread clientThread([&]() { runTestClient(port, testMessage, success, done, why); });
    waitFor(done, limit);
    clientThread.join();
}

// A server or client thread's body: runs `source` on a Runtime of its own and stores main's
// return in `result` (-100 when it did not return, the exception named on stderr as `who`'s).
static void runPhormProgram(const Strng& source, const char* who, std::atomic<int>& result,
                            std::atomic<bool>& done) {
    try {
        Runtime rt;
        auto r = rt.run(source.c_str(), g_testOptLevel);
        result = r.has_value() ? static_cast<int>(*r) : -100;
    } catch (const std::exception& e) {
        std::cerr << who << " exception: " << e.what() << std::endl;
        result = -100;
    }
    done = true;
}

// ============================================================================
// Part 1: Pure C++ Synchronous Echo Server
// ============================================================================

// Sync echo server using IoBackend's sync methods: echoes up to `messages` reads from one
// client, adding each echo's size to `bytesEchoed`.
static void runCppSyncEchoServer(uint16_t port,
                                  std::atomic<bool>& serverReady,
                                  std::atomic<bool>& serverDone,
                                  std::atomic<int>& bytesEchoed,
                                  int messages) {
    if (!IoBackend::ensureInitialized()) {
        serverDone = true;
        return;
    }

    SocketHandle listenSock = openTestListenSocket(port);
    if (listenSock == INVALID_SOCKET_HANDLE) {
        // singleton manages shutdown
        serverDone = true;
        return;
    }

    serverReady = true;

    // Bounded accept: a client that never arrives must not wedge the suite.
    SocketHandle clientSock = acceptWithDeadline(listenSock, kAcceptDeadlineSeconds);
    if (clientSock == INVALID_SOCKET_HANDLE) {
        IoBackend::closeSocket(listenSock);
        // singleton manages shutdown
        serverDone = true;
        return;
    }

    // Read/echo loop
    char buffer[1024];
    for (int i = 0; i < messages; i++) {
        int64_t bytesRead = readWithDeadline(clientSock, buffer, sizeof(buffer),
                                             kAcceptDeadlineSeconds);
        if (bytesRead <= 0) break;

        int64_t bytesWritten = IoBackend::syncWrite(clientSock, buffer, static_cast<size_t>(bytesRead));
        if (bytesWritten > 0) {
            bytesEchoed += static_cast<int>(bytesWritten);
        }
    }

    IoBackend::closeSocket(clientSock);
    IoBackend::closeSocket(listenSock);
    // singleton manages shutdown
    serverDone = true;
}

// A one-message runCppSyncEchoServer on a thread of its own, REQUIREd to be listening once
// constructed. The test joins `thread`.
struct CppEchoServer {
    std::atomic<bool> ready{false};
    std::atomic<bool> done{false};
    std::atomic<int> bytesEchoed{0};
    std::thread thread;
    explicit CppEchoServer(uint16_t port)
        : thread([this, port]() { runCppSyncEchoServer(port, ready, done, bytesEchoed, 1); }) {
        requireServerListening(thread, ready, done, port);
    }
};

TEST_CASE("IO - C++ sync echo server single client", "[io_backend][sync][cpp][exec]") {
    const uint16_t TEST_PORT = static_cast<uint16_t>(allocTestPort());

    // Start server in background thread
    CppEchoServer server(TEST_PORT);

    // Run client
    std::atomic<bool> clientSuccess{false};
    std::atomic<bool> clientDone{false};
    std::string clientWhy;
    std::string testMessage = "Hello from C++ sync test!";
    runTestClientThread(TEST_PORT, testMessage, clientSuccess, clientDone, clientWhy,
                        std::chrono::seconds(5));
    server.thread.join();

    INFO("client: " << clientWhy);
    REQUIRE(clientDone);
    REQUIRE(clientSuccess);
    REQUIRE(server.done);
    REQUIRE(server.bytesEchoed == static_cast<int>(testMessage.size()));
}

// A burst of connections to a listener that has not accepted them yet (a busy server's acceptor,
// or every client reconnecting after a restart) waits in its pending queue rather than being
// refused. The queue was 128 deep, and Windows holds a plain backlog to about 200: uge's
// poker_load stepping from 40 tables to 80 was refused from its 263rd connection. Stops at the
// first refusal: a refused loopback connect takes Windows seconds to give up.
TEST_CASE("IO - a listener queues a burst of connections it has not accepted", "[io_backend][sync][cpp][exec]") {
    const uint16_t port = static_cast<uint16_t>(allocTestPort());
    SocketHandle listener = openTestListenSocket(port);
    REQUIRE(listener != INVALID_SOCKET_HANDLE);
    constexpr int kBurst = 400;
    std::vector<SocketHandle> clients;
    for (int i = 0; i < kBurst; ++i) {
        SocketHandle c = IoBackend::syncConnect(IoBackend::kListenLoopback, port);
        if (c == INVALID_SOCKET_HANDLE) break;
        clients.push_back(c);
    }
    const size_t queued = clients.size();
    for (SocketHandle c : clients) IoBackend::closeSocket(c);
    IoBackend::closeSocket(listener);
    INFO(queued << " of " << kBurst << " connections queued before one was refused");
    REQUIRE(queued == static_cast<size_t>(kBurst));
}

TEST_CASE("IO - C++ sync echo server multiple messages", "[io_backend][sync][cpp][exec]") {
    const uint16_t TEST_PORT = static_cast<uint16_t>(allocTestPort());
    const int NUM_MESSAGES = 3;

    std::atomic<bool> serverReady{false};
    std::atomic<bool> serverDone{false};
    std::atomic<int> totalBytesEchoed{0};

    // Server that handles multiple sequential reads/writes
    std::thread serverThread([&]() {
        runCppSyncEchoServer(TEST_PORT, serverReady, serverDone, totalBytesEchoed, NUM_MESSAGES);
    });

    requireServerListening(serverThread, serverReady, serverDone, TEST_PORT);

    // Client sends multiple messages
    int totalBytesSent = 0;
    int successfulEchoes = 0;

#ifdef _WIN32
    WSADATA wsaData;
    REQUIRE(WSAStartup(MAKEWORD(2, 2), &wsaData) == 0);
#endif
    TestSock clientSock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    REQUIRE(clientSock != kNoTestSock);

    sockaddr_in serverAddr = loopbackAddr(TEST_PORT);
    REQUIRE(connect(clientSock, (sockaddr*)&serverAddr, sizeof(serverAddr)) == 0);

    for (int i = 0; i < NUM_MESSAGES; i++) {
        std::string msg = "Message " + std::to_string(i);
        const auto sent = ::send(clientSock, msg.c_str(), static_cast<int>(msg.size()), 0);
        if (sent == static_cast<std::remove_cv_t<decltype(sent)>>(msg.size())) {
            totalBytesSent += static_cast<int>(sent);

            char recvBuffer[1024];
            const auto received = recv(clientSock, recvBuffer, sizeof(recvBuffer), 0);

            if (received == static_cast<std::remove_cv_t<decltype(received)>>(msg.size()) &&
                std::string(recvBuffer, static_cast<size_t>(received)) == msg) {
                successfulEchoes++;
            }
        }
    }

    closeTestSock(clientSock);
#ifdef _WIN32
    WSACleanup();
#endif

    serverThread.join();

    REQUIRE(successfulEchoes == NUM_MESSAGES);
    REQUIRE(serverDone);
    REQUIRE(totalBytesEchoed == totalBytesSent);
}

// ============================================================================
// Part 2: Pure C++ Asynchronous Echo Server
// ============================================================================

// State for async echo server
struct CppAsyncEchoState {
    SocketHandle listenSocket;
    SocketHandle clientSocket = INVALID_SOCKET_HANDLE;
    char buffer[1024];
    int64_t lastBytesRead = 0;
    std::atomic<bool>* serverReady;
    std::atomic<bool>* serverDone;
    std::atomic<int>* bytesEchoed;

    enum class Phase { ACCEPTING, READING, WRITING, DONE };
    Phase phase = Phase::ACCEPTING;
};

// A completion, for a server's `why`: which operation, on which socket, and how it ended.
static std::string describeCompletion(const IoCompletion& c, SocketHandle listenSock,
                                      SocketHandle clientSock) {
    static const char* const kTypes[] = {"ACCEPT", "READ", "WRITE", "CONNECT", "CLOSE", "EXTERNAL"};
    const size_t t = static_cast<size_t>(c.type);
    std::string s = t < std::size(kTypes) ? kTypes[t] : "op#" + std::to_string(t);
    s += c.result.success ? " ok" : " failed (error " + std::to_string(c.result.errorCode) + ")";
    s += ", " + std::to_string(c.result.bytesTransferred) + " bytes, on ";
    if (c.result.socket == listenSock) s += "the listen socket";
    else if (c.result.socket == clientSock) s += "the accepted socket";
    else s += "ANOTHER socket (" + std::to_string(static_cast<int64_t>(c.result.socket)) + ")";
    return s;
}

// `why` says how the server finished: the completion that ended it, or a setup step that
// failed, so a test's INFO can tell a server that never listened from one that quit early.
static void runCppAsyncEchoServer(uint16_t port,
                                   std::atomic<bool>& serverReady,
                                   std::atomic<bool>& serverDone,
                                   std::atomic<int>& bytesEchoed,
                                   std::string& why) {
    if (!IoBackend::ensureInitialized()) {
        why = "IoBackend did not initialize";
        serverDone = true;
        return;
    }

    SocketHandle listenSock = openTestListenSocket(port);
    if (listenSock == INVALID_SOCKET_HANDLE) {
        why = "could not listen on port " + std::to_string(port) + ", error " +
              std::to_string(IoBackend::getLastError());
        // singleton manages shutdown
        serverDone = true;
        return;
    }

    CppAsyncEchoState state;

    state.listenSocket = listenSock;
    state.serverReady = &serverReady;
    state.serverDone = &serverDone;
    state.bytesEchoed = &bytesEchoed;

    // Submit initial async accept
    if (!IoBackend::submitAccept(listenSock)) {
        why = "submitAccept failed, error " + std::to_string(IoBackend::getLastError());
        IoBackend::closeSocket(listenSock);
        // singleton manages shutdown
        serverDone = true;
        return;
    }

    serverReady = true;

    std::vector<IoCompletion> completions;

    // Event loop
    while (state.phase != CppAsyncEchoState::Phase::DONE) {
        IoBackend::poll(completions, 100);

        for (const auto& completion : completions) {
            switch (state.phase) {
                case CppAsyncEchoState::Phase::ACCEPTING:
                    if (completion.type == IoOpType::ACCEPT && completion.result.success) {
                        state.clientSocket = completion.result.acceptedSocket;
                        // Submit async read
                        IoBackend::submitRead(state.clientSocket, state.buffer, sizeof(state.buffer));
                        state.phase = CppAsyncEchoState::Phase::READING;
                    } else {
                        why = "accepting, ended by " +
                              describeCompletion(completion, listenSock, state.clientSocket);
                        state.phase = CppAsyncEchoState::Phase::DONE;
                    }
                    break;

                case CppAsyncEchoState::Phase::READING:
                    if (completion.type == IoOpType::READ) {
                        if (completion.result.success && completion.result.bytesTransferred > 0) {
                            state.lastBytesRead = completion.result.bytesTransferred;
                            // Submit async write (echo)
                            IoBackend::submitWrite(state.clientSocket, state.buffer,
                                               static_cast<size_t>(state.lastBytesRead));
                            state.phase = CppAsyncEchoState::Phase::WRITING;
                        } else {
                            why = "reading, ended by " +
                                  describeCompletion(completion, listenSock, state.clientSocket);
                            state.phase = CppAsyncEchoState::Phase::DONE;
                        }
                    }
                    break;

                case CppAsyncEchoState::Phase::WRITING:
                    if (completion.type == IoOpType::WRITE) {
                        if (completion.result.success) {
                            bytesEchoed = static_cast<int>(completion.result.bytesTransferred);
                        }
                        why = "writing, ended by " +
                              describeCompletion(completion, listenSock, state.clientSocket);
                        state.phase = CppAsyncEchoState::Phase::DONE;
                    }
                    break;

                case CppAsyncEchoState::Phase::DONE:
                    break;
            }
        }
    }

    // Cleanup
    if (state.clientSocket != INVALID_SOCKET_HANDLE) {
        IoBackend::closeSocket(state.clientSocket);
    }
    IoBackend::closeSocket(listenSock);
    // singleton manages shutdown
    serverDone = true;
}

TEST_CASE("IO - C++ async echo server single client", "[io_backend][async][cpp][exec]") {
    const uint16_t TEST_PORT = static_cast<uint16_t>(allocTestPort());

    std::atomic<bool> serverReady{false};
    std::atomic<bool> serverDone{false};
    std::atomic<int> bytesEchoed{0};
    std::string serverWhy;

    // Start async server in background thread
    std::thread serverThread([&]() {
        runCppAsyncEchoServer(TEST_PORT, serverReady, serverDone, bytesEchoed, serverWhy);
    });

    requireServerListening(serverThread, serverReady, serverDone, TEST_PORT);

    // Run client
    std::atomic<bool> clientSuccess{false};
    std::atomic<bool> clientDone{false};
    std::string clientWhy;
    std::string testMessage = "Hello from C++ async test!";
    runTestClientThread(TEST_PORT, testMessage, clientSuccess, clientDone, clientWhy,
                        std::chrono::seconds(5));
    serverThread.join();

    INFO("client: " << clientWhy);
    INFO("server: " << serverWhy);
    REQUIRE(clientDone);
    REQUIRE(clientSuccess);
    REQUIRE(serverDone);
    REQUIRE(bytesEchoed == static_cast<int>(testMessage.size()));
}

TEST_CASE("IO - C++ async echo server multiple clients", "[io_backend][async][cpp][exec]") {
    const int NUM_CLIENTS = 3;

    // For multiple clients, we need a more sophisticated server
    // This test spawns multiple sequential server instances
    std::atomic<int> totalBytesEchoed{0};
    std::atomic<int> clientsCompleted{0};
    // Per client: what its client and its server reported, for the failure message.
    std::string outcomes;

    for (int i = 0; i < NUM_CLIENTS; i++) {
        // Each server's port is ALLOCATED (probed free), not TEST_PORT + i: a neighbour of an
        // allocated port is never checked, and another concurrent process can hold it -- the
        // collision tools.h describes.
        const uint16_t port = static_cast<uint16_t>(allocTestPort());

        std::atomic<bool> serverReady{false};
        std::atomic<bool> serverDone{false};
        std::atomic<int> bytesEchoed{0};
        std::string serverWhy;
        std::string clientWhy = "never ran: the server was not ready within 5 s";

        std::thread serverThread([&, port]() {
            runCppAsyncEchoServer(port, serverReady, serverDone, bytesEchoed, serverWhy);
        });

        // Wait for server ready
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!serverReady && !serverDone &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        if (serverReady) {
            std::atomic<bool> clientSuccess{false};
            std::atomic<bool> clientDone{false};
            const std::string testMessage = "Client " + std::to_string(i) + " message";
            runTestClientThread(port, testMessage, clientSuccess, clientDone, clientWhy,
                                std::chrono::seconds(5));

            if (clientSuccess) {
                clientsCompleted++;
                totalBytesEchoed += bytesEchoed;
            }
        }

        serverThread.join();
        outcomes += "\n  client " + std::to_string(i) + " (port " + std::to_string(port) + "): " +
                    clientWhy + "; server: " + serverWhy;
    }

    INFO("per client:" << outcomes);
    REQUIRE(clientsCompleted == NUM_CLIENTS);
    REQUIRE(totalBytesEchoed > 0);
}

// ============================================================================
// Part 3: Phorm Synchronous Echo Server with C++ Client
// ============================================================================

// A Phorm server on `port` that accepts one client and echoes one read of up to `bufSize`
// bytes. Returns the bytes written back, or a negative code naming the step that failed.
static Strng phormSyncEchoServer(uint16_t port, int bufSize) {
    const std::string buf = std::to_string(bufSize);
    const std::string src = R"(
        import net;
        function main() -> int {
            // Create listen socket - returns Socket enum
            Socket listenSock = listen_on("127.0.0.1", __PORT__);
            if (listenSock.tag == Socket::error) {
                return -1;
            }

            // Accept a connection (blocking) - returns Socket enum
            Socket clientSock = accept(listenSock);
            if (clientSock.tag == Socket::error) {
                close_socket(listenSock);
                return -2;
            }

            // Allocate buffer for I/O
            Array<char> buffer;
            reserve(buffer, )" + buf + R"();

            // Read data from client - returns SocketRW enum
            SocketRW readResult = io_read(clientSock, begin(buffer), )" + buf + R"();
            if (readResult.tag == SocketRW::error) {
                close_socket(clientSock);
                close_socket(listenSock);
                return -3;
            }
            int bytesRead = readResult.bytes;
            if (bytesRead <= 0) {
                close_socket(clientSock);
                close_socket(listenSock);
                return -4;
            }

            // Echo data back to client - returns SocketRW enum
            SocketRW writeResult = io_write(clientSock, begin(buffer), bytesRead);
            if (writeResult.tag == SocketRW::error) {
                close_socket(clientSock);
                close_socket(listenSock);
                return -5;
            }
            int bytesWritten = writeResult.bytes;

            // Cleanup
            close_socket(clientSock);
            close_socket(listenSock);

            return bytesWritten;
        }
    )";
    return portedSource(src.c_str(), port);
}

// A Phorm client that connects to `port`, sends `message` and reads the echo back. Returns
// the bytes received when as many came back as were sent, or a negative code naming the
// step that failed.
static Strng phormEchoClient(uint16_t port, const std::string& message) {
    std::string pushes;
    for (char c : message) pushes += std::string("            push(buffer, '") + c + "');\n";
    const std::string src = R"(
        import net;
        function main() -> int {
            // The server may still be compiling: wait for its listener.
            Socket sock = connect_when_listening(__PORT__, )" + std::to_string(kClientConnectWindow.count()) + R"();
            if (sock.tag == Socket::error) {
                return -1;
            }

            // Prepare buffer with the test message
            Array<char> buffer;
            reserve(buffer, 1024);
)" + pushes + R"(
            // Send to server
            SocketRW writeResult = io_write(sock, begin(buffer), )" + std::to_string(message.size()) + R"();
            if (writeResult.tag == SocketRW::error) {
                close_socket(sock);
                return -2;
            }
            int bytesSent = writeResult.bytes;

            // Read echo back
            Array<char> recvBuffer;
            reserve(recvBuffer, 1024);

            SocketRW readResult = io_read(sock, begin(recvBuffer), 1024);
            if (readResult.tag == SocketRW::error) {
                close_socket(sock);
                return -3;
            }
            int bytesReceived = readResult.bytes;

            close_socket(sock);

            // Return received bytes if matches sent
            if (bytesReceived == bytesSent) {
                return bytesReceived;
            }
            return -4;
        }
    )";
    return portedSource(src.c_str(), port);
}

TEST_CASE("IO - Phorm sync echo server with C++ client", "[io_backend][sync][phorm][exec]") {
    const uint16_t TEST_PORT = static_cast<uint16_t>(allocTestPort());

    Strng source = phormSyncEchoServer(TEST_PORT, 1024);

    std::atomic<bool> serverDone{false};
    std::atomic<int> serverResult{0};

    // Start Phorm server in background thread
    std::thread serverThread([&]() {
        runPhormProgram(source, "Phorm sync server", serverResult, serverDone);
    });

    // Give server time to compile + start listening
    std::this_thread::sleep_for(std::chrono::milliseconds(250));

    // Run C++ client
    std::atomic<bool> clientSuccess{false};
    std::atomic<bool> clientDone{false};
    std::string clientWhy;
    std::string testMessage = "Hello from C++ to Phorm sync server!";
    runTestClientThread(TEST_PORT, testMessage, clientSuccess, clientDone, clientWhy,
                        std::chrono::seconds(20));
    serverThread.join();

    INFO("Server result: " << serverResult.load());
    REQUIRE(serverDone);
    INFO("client: " << clientWhy);
    REQUIRE(clientDone);
    REQUIRE(clientSuccess);
    REQUIRE(serverResult == static_cast<int>(testMessage.size()));
}

TEST_CASE("IO - Phorm sync echo server handles long message", "[io_backend][sync][phorm][exec]") {
    const uint16_t TEST_PORT = static_cast<uint16_t>(allocTestPort());

    Strng source = phormSyncEchoServer(TEST_PORT, 2048);

    std::atomic<bool> serverDone{false};
    std::atomic<int> serverResult{0};

    std::thread serverThread([&]() {
        runPhormProgram(source, "Phorm sync server", serverResult, serverDone);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(250));

    // Create a longer message
    std::string testMessage(500, 'A');
    testMessage += " END";

    std::atomic<bool> clientSuccess{false};
    std::atomic<bool> clientDone{false};
    std::string clientWhy;
    runTestClientThread(TEST_PORT, testMessage, clientSuccess, clientDone, clientWhy,
                        std::chrono::seconds(20));
    serverThread.join();

    REQUIRE(serverDone);
    INFO("client: " << clientWhy);
    REQUIRE(clientDone);
    REQUIRE(clientSuccess);
    REQUIRE(serverResult == static_cast<int>(testMessage.size()));
}

// ============================================================================
// Part 4: Phorm Asynchronous Echo Server with C++ Client
// ============================================================================

// A Phorm server on `port` that listens and submits an async accept (-1 / -2 when either
// fails), then runs `rest`, the remainder of main.
static Strng phormAsyncServer(uint16_t port, const char* rest) {
    const std::string src = std::string(R"(
        import net;
        function main() -> int {
            // Create listen socket - returns Socket enum
            Socket listenSock = listen_on("127.0.0.1", __PORT__);
            if (listenSock.tag == Socket::error) {
                return -1;
            }

            // Submit async accept (takes Socket enum)
            bool acceptSubmitted = io_accept_async(listenSock);
            if (!acceptSubmitted) {
                close_socket(listenSock);
                return -2;
            }
)") + rest + "\n        }\n";
    return portedSource(src.c_str(), port);
}

TEST_CASE("IO - Phorm async echo server with C++ client", "[io_backend][async][phorm][exec]") {
    const uint16_t TEST_PORT = static_cast<uint16_t>(allocTestPort());

    // Phorm async echo server using io_accept_async, io_read_async, io_write_async, io_poll
    // Note: listen() returns Socket enum, but async read/write take int handles from completions
    Strng source = phormAsyncServer(TEST_PORT, R"(
            // Poll for accept completion
            Array<IoCompletion> acceptCompletions = io_poll(5000);
            if (len(acceptCompletions) == 0) {
                close_socket(listenSock);
                return -3;
            }

            IoCompletion acceptComp = acceptCompletions[0];
            if (acceptComp.tag != IoCompletion::Accept) {
                close_socket(listenSock);
                return -4;
            }
            // Client socket from completion payload
            int clientSock = acceptComp.Accept;
            if (clientSock < 0) {
                close_socket(listenSock);
                return -5;
            }

            // Allocate buffer for I/O
            Array<char> buffer;
            reserve(buffer, 1024);

            // Submit async read (takes int socket handle)
            bool readSubmitted = io_read_async(clientSock, begin(buffer), 1024);
            if (!readSubmitted) {
                close_socket(listenSock);
                return -6;
            }

            // Poll for read completion
            Array<IoCompletion> readCompletions = io_poll(5000);
            if (len(readCompletions) == 0) {
                close_socket(listenSock);
                return -7;
            }

            IoCompletion readComp = readCompletions[0];
            if (readComp.tag != IoCompletion::Read) {
                close_socket(listenSock);
                return -8;
            }
            IoRWResult readResult = readComp.Read;
            int bytesRead = readResult.bytesTransferred;

            // Submit async write (echo) - takes int socket handle
            bool writeSubmitted = io_write_async(clientSock, begin(buffer), bytesRead);
            if (!writeSubmitted) {
                close_socket(listenSock);
                return -9;
            }

            // Poll for write completion
            Array<IoCompletion> writeCompletions = io_poll(5000);
            if (len(writeCompletions) == 0) {
                close_socket(listenSock);
                return -10;
            }

            IoCompletion writeComp = writeCompletions[0];
            if (writeComp.tag != IoCompletion::Write) {
                close_socket(listenSock);
                return -11;
            }
            IoRWResult writeResult = writeComp.Write;
            int bytesWritten = writeResult.bytesTransferred;

            // Cleanup
            close_socket(listenSock);

            return bytesWritten;)");

    std::atomic<bool> serverDone{false};
    std::atomic<int> serverResult{0};

    std::thread serverThread([&]() {
        runPhormProgram(source, "Phorm async server", serverResult, serverDone);
    });

    // Give server time to compile + start and submit async accept
    std::this_thread::sleep_for(std::chrono::milliseconds(1000));

    // Run C++ client
    std::atomic<bool> clientSuccess{false};
    std::atomic<bool> clientDone{false};
    std::string clientWhy;
    std::string testMessage = "Hello from C++ to Phorm async server!";
    runTestClientThread(TEST_PORT, testMessage, clientSuccess, clientDone, clientWhy,
                        std::chrono::seconds(20));
    serverThread.join();

    INFO("Async server result: " << serverResult.load());
    REQUIRE(serverDone);
    INFO("client: " << clientWhy);
    REQUIRE(clientDone);
    REQUIRE(clientSuccess);
    REQUIRE(serverResult == static_cast<int>(testMessage.size()));
}

TEST_CASE("IO - Phorm async echo server error handling", "[io_backend][async][phorm][exec]") {
    const uint16_t TEST_PORT = static_cast<uint16_t>(allocTestPort());

    // Test that async server handles errors gracefully
    Strng source = phormAsyncServer(TEST_PORT, R"(
            // Poll with short timeout - should get a completion when client connects
            Array<IoCompletion> completions = io_poll(5000);
            if (len(completions) == 0) {
                close_socket(listenSock);
                return -3;
            }

            IoCompletion comp = completions[0];
            if (comp.tag != IoCompletion::Accept) {
                close_socket(listenSock);
                return -4;
            }

            int clientSock = comp.Accept;

            Array<char> buffer;
            reserve(buffer, 1024);

            io_read_async(clientSock, begin(buffer), 1024);
            Array<IoCompletion> readComps = io_poll(5000);

            if (len(readComps) > 0) {
                IoCompletion readComp = readComps[0];
                if (readComp.tag == IoCompletion::Read) {
                    IoRWResult readResult = readComp.Read;
                    int bytesRead = readResult.bytesTransferred;

                    io_write_async(clientSock, begin(buffer), bytesRead);
                    Array<IoCompletion> writeComps = io_poll(5000);

                    close_socket(listenSock);

                    if (len(writeComps) > 0 && writeComps[0].tag == IoCompletion::Write) {
                        IoRWResult writeResult = writeComps[0].Write;
                        return writeResult.bytesTransferred;
                    }
                }
            }

            close_socket(listenSock);
            return -5;)");

    std::atomic<bool> serverDone{false};
    std::atomic<int> serverResult{0};

    std::thread serverThread([&]() {
        runPhormProgram(source, "Phorm async server", serverResult, serverDone);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(250));

    std::atomic<bool> clientSuccess{false};
    std::atomic<bool> clientDone{false};
    std::string clientWhy;
    std::string testMessage = "Test error handling!";
    runTestClientThread(TEST_PORT, testMessage, clientSuccess, clientDone, clientWhy,
                        std::chrono::seconds(20));
    serverThread.join();

    // The server's exit path names what went wrong when the client fails: -3 the accept
    // never arrived, -4 something else did, -5 the read or write did not complete.
    INFO("serverResult=" << serverResult.load());
    REQUIRE(serverDone);
    INFO("client: " << clientWhy);
    REQUIRE(clientDone);
    REQUIRE(clientSuccess);
    REQUIRE(serverResult == static_cast<int>(testMessage.size()));
}

// ============================================================================
// Basic IoBackend Unit Tests
// ============================================================================

TEST_CASE("IO - IoBackend initialization", "[io_backend][unit][exec]") {
    // Singleton auto-initializes on first access
    REQUIRE(IoBackend::ensureInitialized());
    REQUIRE(IoBackend::instance().isInitialized());

    // ensureInitialized() is idempotent
    REQUIRE(IoBackend::ensureInitialized());
    REQUIRE(IoBackend::instance().isInitialized());
}

TEST_CASE("IO - IoBackend create listen socket", "[io_backend][unit][exec]") {
    REQUIRE(IoBackend::ensureInitialized());

    // Allocated, not a fixed literal: a literal collides with any other process
    // (a second conphorm, another checkout) that happens to hold it, and TCP
    // ports are host-global, not per-checkout.
    SocketHandle socket = openTestListenSocket(static_cast<uint16_t>(allocTestPort()));
    REQUIRE(socket != INVALID_SOCKET_HANDLE);

    IoBackend::closeSocket(socket);
    // singleton manages shutdown
}

#ifdef _WIN32
// IOCP's accept creates the client socket up front (AcceptEx needs one). An accept that fails --
// its listener closed under it, a reset -- must close that socket: it was left open, one handle
// leaked per failed accept. Each round parks an accept, closes the listener (the accept completes
// aborted) and collects the completion; with the leak the handle count rises by one a round.
TEST_CASE("IO - an accept that fails closes the socket it prepared", "[io_backend][unit][exec]") {
    REQUIRE(IoBackend::ensureInitialized());
    constexpr int kRounds = 64;
    DWORD before = 0;
    REQUIRE(GetProcessHandleCount(GetCurrentProcess(), &before));
    int failed = 0;
    std::vector<IoCompletion> completions;
    for (int round = 0; round < kRounds; ++round) {
        SocketHandle listener = openTestListenSocket(static_cast<uint16_t>(allocTestPort()));
        REQUIRE(listener != INVALID_SOCKET_HANDLE);
        REQUIRE(IoBackend::submitAccept(listener));
        IoBackend::closeSocket(listener);
        bool got = false;
        for (int wait = 0; wait < 50 && !got; ++wait) {
            IoBackend::poll(completions, 100);
            for (const IoCompletion& c : completions) {
                if (c.type != IoOpType::ACCEPT) continue;
                got = true;
                if (!c.result.success) ++failed;
                else IoBackend::closeSocket(c.result.acceptedSocket);
            }
        }
        REQUIRE(got);
    }
    DWORD after = 0;
    REQUIRE(GetProcessHandleCount(GetCurrentProcess(), &after));
    INFO("handles before " << before << ", after " << after << ", over " << kRounds << " failed accepts");
    CHECK(failed == kRounds);
    CHECK(after < before + kRounds / 2);
}
#endif

// A loopback connection made by the sync calls (a listener, a sync connect, a sync accept),
// closed at scope end.
struct SyncPair {
    SocketHandle listener = INVALID_SOCKET_HANDLE;
    SocketHandle client = INVALID_SOCKET_HANDLE;
    SocketHandle server = INVALID_SOCKET_HANDLE;
    SyncPair() {
        REQUIRE(IoBackend::ensureInitialized());
        const uint16_t port = static_cast<uint16_t>(allocTestPort());
        listener = openTestListenSocket(port);
        REQUIRE(listener != INVALID_SOCKET_HANDLE);
        client = IoBackend::syncConnect("127.0.0.1", port);
        REQUIRE(client != INVALID_SOCKET_HANDLE);
        server = IoBackend::syncAccept(listener);
        REQUIRE(server != INVALID_SOCKET_HANDLE);
    }
    ~SyncPair() {
        IoBackend::closeSocket(server);
        IoBackend::closeSocket(client);
        IoBackend::closeSocket(listener);
    }
};

// Whether an async read submitted on `sock` completes successfully within two seconds.
static bool asyncReadCompletes(SocketHandle sock) {
    std::vector<IoCompletion> completions;
    for (int wait = 0; wait < 20; ++wait) {
        IoBackend::poll(completions, 100);
        for (const IoCompletion& c : completions)
            if (c.type == IoOpType::READ && c.result.socket == sock) return c.result.success;
    }
    return false;
}

// A socket from the sync connect can be handed to an actor, whose reads are async: its read's
// completion must arrive. On Windows the sync connect once left the socket unbound to the
// completion port with nothing to bind it later, so an actor's first read on it parked forever.
TEST_CASE("IO - an async read on a sync-connected socket completes", "[io_backend][unit][exec]") {
    SyncPair pair;
    const char byte = 'x';
    REQUIRE(IoBackend::syncWrite(pair.server, &byte, 1) == 1);
    char got = 0;
    REQUIRE(IoBackend::submitRead(pair.client, &got, 1));
    CHECK(asyncReadCompletes(pair.client));
    CHECK(got == 'x');
}

// A sync accept hands its socket out unbound to the completion port (a thread's blocking calls on
// a bound socket cost a thread-per-connection server 2-3%), and its first overlapped op binds it.
// So the same socket used first by blocking calls, then by an async read -- a thread handing a
// connection to an actor -- must still get that read's completion.
TEST_CASE("IO - a sync-accepted socket used by blocking calls, then by an async read",
          "[io_backend][unit][exec]") {
    SyncPair pair;
    // Blocking calls first, while the socket is unbound.
    const char first = 'a';
    REQUIRE(IoBackend::syncWrite(pair.client, &first, 1) == 1);
    char got = 0;
    REQUIRE(IoBackend::syncRead(pair.server, &got, 1) == 1);
    CHECK(got == 'a');
    // Then an async read on the same socket.
    const char second = 'b';
    REQUIRE(IoBackend::syncWrite(pair.client, &second, 1) == 1);
    got = 0;
    REQUIRE(IoBackend::submitRead(pair.server, &got, 1));
    CHECK(asyncReadCompletes(pair.server));
    CHECK(got == 'b');
}

TEST_CASE("IO - IoBackend poll with no pending ops returns 0", "[io_backend][unit][exec]") {
    REQUIRE(IoBackend::ensureInitialized());

    std::vector<IoCompletion> completions;
    int count = IoBackend::poll(completions, 0);  // Non-blocking
    REQUIRE(count == 0);

    // singleton manages shutdown
}

// ============================================================================
// Part 5: C++ Echo Server with Phorm Client
// ============================================================================

TEST_CASE("IO - Phorm client connects to C++ server", "[io_backend][client][phorm][exec]") {
    const uint16_t TEST_PORT = static_cast<uint16_t>(allocTestPort());

    // Start C++ server in background thread
    CppEchoServer server(TEST_PORT);

    // Run Phorm client
    Strng source = phormEchoClient(TEST_PORT, "Hello");

    std::atomic<bool> clientDone{false};
    std::atomic<int> clientResult{0};

    std::thread clientThread([&]() {
        runPhormProgram(source, "Phorm client", clientResult, clientDone);
    });

    // Wait for client
    waitFor(clientDone, std::chrono::seconds(20));
    clientThread.join();
    server.thread.join();

    INFO("Client result: " << clientResult.load());
    INFO("Server echoed: " << server.bytesEchoed.load());
    REQUIRE(clientDone);
    REQUIRE(server.done);
    REQUIRE(clientResult == 5);  // "Hello" = 5 bytes
    REQUIRE(server.bytesEchoed == 5);
}

// ============================================================================
// Part 6: Phorm Server with Phorm Client
// ============================================================================

TEST_CASE("IO - Phorm client connects to Phorm server", "[io_backend][client][phorm][exec]") {
    // Both halves are Phorm here, so the port has to be allocated ONCE and
    // handed to both -- two freshPortSource calls would hand out two different
    // ports and the client would never reach the server.
    const uint16_t TEST_PORT = static_cast<uint16_t>(allocTestPort());

    // Phorm echo server, and a Phorm client sending "Test123" = 7 bytes
    Strng serverSource = phormSyncEchoServer(TEST_PORT, 1024);
    Strng clientSource = phormEchoClient(TEST_PORT, "Test123");

    std::atomic<bool> serverDone{false};
    std::atomic<int> serverResult{0};

    // Start Phorm server
    std::thread serverThread([&]() {
        runPhormProgram(serverSource, "Phorm server", serverResult, serverDone);
    });

    std::atomic<bool> clientDone{false};
    std::atomic<int> clientResult{0};

    // Start Phorm client: it waits for the server's listener itself
    std::thread clientThread([&]() {
        runPhormProgram(clientSource, "Phorm client", clientResult, clientDone);
    });
    clientThread.join();

    // The server's accept has no deadline. A client that never reached it would leave the join
    // below waiting forever, so another one releases the server and the checks report the failure.
    if (clientResult < 0 && !serverDone) {
        std::atomic<bool> released{false}, releaseDone{false};
        std::string why;
        runTestClient(TEST_PORT, "x", released, releaseDone, why);
    }
    serverThread.join();

    INFO("Server result: " << serverResult.load());
    INFO("Client result: " << clientResult.load());
    REQUIRE(serverDone);
    REQUIRE(clientDone);
    REQUIRE(serverResult == 7);  // Server echoed 7 bytes
    REQUIRE(clientResult == 7);  // Client received 7 bytes
}

TEST_CASE("IO - IoBackend syncConnect basic", "[io_backend][client][unit][exec]") {
    const uint16_t TEST_PORT = static_cast<uint16_t>(allocTestPort());

    // Start echo server
    CppEchoServer server(TEST_PORT);

    // Test syncConnect directly
    REQUIRE(IoBackend::ensureInitialized());

    INFO("port " << TEST_PORT);
    SocketHandle clientSock = IoBackend::syncConnect("127.0.0.1", TEST_PORT);
    REQUIRE(clientSock != INVALID_SOCKET_HANDLE);

    // Send test message
    const char* testMsg = "Direct";
    int64_t sent = IoBackend::syncWrite(clientSock, testMsg, 6);
    REQUIRE(sent == 6);

    // Receive echo -- bounded: a peer that never answers fails here, naming the port.
    char buffer[64];
    int64_t received = readWithDeadline(clientSock, buffer, sizeof(buffer), 20);
    REQUIRE(received == 6);

    IoBackend::closeSocket(clientSock);
    // singleton manages shutdown

    server.thread.join();

    REQUIRE(server.done);
    REQUIRE(server.bytesEchoed == 6);
}

// A write to a socket whose peer closed is an ERROR the program sees. On Linux an
// unguarded write() raises SIGPIPE and kills the process (status 141) -- the whole
// conphorm run, here -- so the Runtime ignores SIGPIPE (phorm_signal_process_init).
TEST_CASE("IO - write to a closed peer fails instead of killing the process",
          "[io_backend][phorm][exec]") {
    Strng source = freshPortSource(R"(
        import std;

        function main() -> int {
            Socket l = listen_on("127.0.0.1", __PORT__);
            if (l.tag == Socket::error) { return 91; }
            Socket c = connect("127.0.0.1", __PORT__);
            if (c.tag == Socket::error) { return 92; }
            Socket s = accept(l);
            if (s.tag == Socket::error) { return 93; }
            close_socket(s);
            sleep_ms(50);
            u8<64> buf;
            int errors = 0;
            for (int i = 0; i < 20; ++i) {
                SocketRW w = io_write(c, &buf[0], 64);
                if (w.tag == SocketRW::error) { ++errors; }
            }
            close_socket(c);
            close_socket(l);
            return errors > 0 ? 0 : 1;
        }
    )");
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 0);
}
