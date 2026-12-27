// ============================================================================
// Actor select primitive regression tests
// ============================================================================
//
// Coverage for the multiplex primitive `_actor_select_read` /
// `io_select`. Each test exercises one of the four event sources (Bytes /
// Message / Timeout / Error). The race-coverage tests at the bottom
// hammer withdraw-then-resubmit cycles -- a completion from an op the actor
// gave up on must not write into the next op's result slot.
//
// Timing rationale: we deliberately do NOT sleep_ms() to "give the
// actor time to park" before main acts. Two facts make sleeps
// unnecessary:
//   1. The kernel buffers writes — if the client writes before the
//      server enters select, the bytes are queued in the socket's
//      receive buffer and IOCP delivers them as soon as the read is
//      submitted.
//   2. select's eager-mailbox-probe takes mailboxMutex under lock and
//      checks for a pending message before submitting any IO — so a
//      send that lands before the actor parks short-circuits with the
//      Message bit pre-fired and the actor never has to suspend.
// Both orderings (main-first or actor-first) reach the same outcome,
// so we just let the scheduler do its thing without artificial
// serialization. Total suite cost stays under ~250ms.
//
// See platphorm/actor_runtime.h's `WaitSet` struct comment for the parking
// semantics each branch validates.
// ============================================================================

#include <platphorm/runtime_helpers.h>

#include <transphorm/phorm_runtime.h>  // Runtime (OutputCapture for the warning-text checks is in tools.h)

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>


// Substitutes a freshly allocated __PORT__ before running. Every case here
// binds a listener, and TCP ports are host-global -- a second conphorm (another
// worktree, another shard) using the same fixed literal would have its client
// connect to OUR listener, which surfaces as a socket behaving subtly wrong
// rather than a clean bind failure.
static void requireSelectReturns(const std::string& source, int64_t expectedReturn) {
    const std::string src = withFreshPort(source.c_str());
    Runtime rt;
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == expectedReturn);
}

// A program declaring `globals`, an actor `server(listen_sock)` that accepts one client
// (running `onAcceptFail` and closing the listener when that fails) and runs `serve` with
// `client`, `l` and a 256-byte `buf` in scope before closing both, and a main that listens on
// __PORT__ (91 when it cannot), spawns the server, connects (92 when it cannot), runs `drive`,
// waits for the server, closes its socket and returns `result`.
static std::string selectServerProgram(const char* globals, const char* onAcceptFail,
                                       const char* serve, const char* drive, const char* result) {
    return std::string(R"(
        import net;
)") + globals + R"(
        actor server(int listen_sock) receives string {
            Socket l = Socket::handle(listen_sock);
            Socket client = accept(l);
            if (client.tag == Socket::error) { )" + onAcceptFail + R"(close_socket(l); return; }
            u8<256> buf;)" + serve + R"(
            close_socket(client);
            close_socket(l);
        }

        function main() -> int {
            Socket lsock = listen_on("127.0.0.1", __PORT__);
            if (lsock.tag == Socket::error) { return 91; }
            actor<server>* a = spawn(server, lsock.handle);
            Socket csock = connect("127.0.0.1", __PORT__);
            if (csock.tag == Socket::error) { return 92; })" + drive + R"(
            while (alive(a)) {}
            close_socket(csock);
            return )" + result + R"(;
        }
    )";
}

// ============================================================================
// Branch tests — one event source per test
// ============================================================================

// Bytes: client writes; server's select returns Bytes regardless of
// who got there first (kernel buffers if write-before-select; IOCP
// completion fires if select-before-write). Validates the IoComplete-
// only path and that wait.ioResult is correctly threaded from the
// IOCP callback through the resume path.
TEST_CASE("io_select: Bytes branch — client writes during park", "[actor][select]") {
    // The listen socket is accepting from the moment listen() returned; no need to wait for
    // the server actor to call accept(). connect() -> write happen immediately; the kernel
    // buffers the 13 bytes until the server reads them. 2s idle is plenty under any
    // plausible CI timing -- the only valid wake source is the client's write.
    requireSelectReturns(selectServerProgram("        int g_bytes = -99;", "g_bytes = -1; ", R"(
            SelectResult r = io_select(client, &buf[0], 256, 2000);
            if (r.tag == SelectResult::Bytes) { g_bytes = r.Bytes; })", R"(
            string msg = "hello world!!";
            io_write(csock, u8*(data(msg)), len(msg));)", "g_bytes"), 13);  // length of "hello world!!"
}

// Message: main sends a mailbox message; the Message bit fires (either
// via eager-probe short-circuit if send-before-park, or via
// notifyActor(Message) if send-after-park). Returns -1 sentinel which
// io_select wraps as SelectResult::Message. Validates the cancel-on-
// Message path: the in-flight read (if any) is cancelled so no stale
// completion writes into the WaitSet on the next select call.
TEST_CASE("io_select: Message branch — mailbox send during park", "[actor][select]") {
    // The server verifies the message body is exactly what main sent -- makes sure it
    // consumes the right mailbox entry, not a stale one from somewhere else.
    requireSelectReturns(selectServerProgram("        int g_result = -99;", "g_result = -1; ", R"(
            SelectResult r = io_select(client, &buf[0], 256, 2000);
            if (r.tag == SelectResult::Message) {
                string m = receive();
                if (m == "ping") { g_result = 1; }
                else { g_result = 99; }
            })", R"(
            send(a, "ping");)", "g_result"), 1);
}

// Timeout: nobody writes, nobody sends; the 30ms idle deadline expires
// while the actor is parked. processExpiredTimers wakes it with Timer, and
// the actor withdraws its own read (Windows: cancels it and waits for the
// aborted completion) -- Timer, or IoComplete+Timer, surfaces as Timeout.
TEST_CASE("io_select: Timeout branch - idle deadline expiry", "[actor][select]") {
    // No write, no send -- main lets the 30ms idle fire.
    requireSelectReturns(selectServerProgram("        int g_result = -99;", "g_result = -1; ", R"(
            SelectResult r = io_select(client, &buf[0], 256, 30);
            if (r.tag == SelectResult::Timeout) { g_result = 1; })", "", "g_result"), 1);
}

// Error: socket has tag Socket::error before io_select is even called.
// The Phorm-side wrapper short-circuits with SelectResult::Error("invalid
// socket") without invoking the runtime primitive. Mostly a wrapper
// sanity check; the wrapper is the user's first line of defense before
// the runtime call.
// A reader killed while its read is still with the backend. The read holds a reference on its
// actor, so the actor -- and the stack the read's buffer is on -- is reclaimed only after the read
// is withdrawn (Linux: unqueued) or cancelled and its completion waited for (Windows). Bytes that
// arrive after the kill then land in nothing freed. Before, kill freed the stack under a pending
// WSARecv, and the late bytes were written into it.
// A program declaring `decls` whose main makes a connected pair on __PORT__ -- `l` the listener,
// `c` the client, `srv` the accepted end (91 / 92 / 93 when one fails) -- runs `body`, closes the
// three, and returns `result`.
static std::string connectedPairProgram(const char* decls, const char* body, const char* result) {
    return std::string(R"(
        import net;
)") + decls + R"(
        function main() -> int {
            Socket l = listen_on("127.0.0.1", __PORT__);
            if (l.tag == Socket::error) { return 91; }
            Socket c = connect("127.0.0.1", __PORT__);
            if (c.tag == Socket::error) { return 92; }
            Socket srv = accept(l);
            if (srv.tag == Socket::error) { return 93; })" + body + R"(
            close_socket(c);
            close_socket(srv);
            close_socket(l);
            return )" + result + R"(;
        }
    )";
}

TEST_CASE("io: an actor killed in a pending read is reclaimed after its read", "[actor][select]") {
    requireSelectReturns(connectedPairProgram(R"(
        actor reader(int sock) receives int {
            Socket s = Socket::handle(sock);
            u8<256> buf;
            SocketRW r = io_read(s, &buf[0], 256);
        })", R"(
            actor<reader>* a = spawn(reader, srv.handle);
            sleep_ms(20);   // the reader parks in its read
            kill(a);
            wait_for_actor(a, 5000);
            string msg = "late bytes for a dead reader";
            io_write(c, u8*(data(msg)), len(msg));
            sleep_ms(50);   // a read still writing into a freed stack would land now)",
        "actor_exit_reason(a) == ExitReason::Killed ? 1 : 2"), 1);
}

// A plain read is not a select: a message sent to its actor while it is parked does not end the
// read. Two actors read one socket. The second is sent a message while both are parked; four
// bytes complete the first, whose success passes a retry to the second (Linux: passBaton), and the
// second's retry finds nothing. That retry used to count the message as a reason to settle and
// threw on the fiber ("an op withdrawn with no message or deadline"); the read now parks again,
// takes the next five bytes, and the message waits in the mailbox.
TEST_CASE("io: a plain read sent a message while parked keeps reading", "[actor][select]") {
    requireSelectReturns(connectedPairProgram(R"(
        int g_first = -99;
        int g_second = -99;

        actor first_reader(int sock) receives int {
            u8<64> buf;
            SocketRW r = io_read(Socket::handle(sock), &buf[0], 64);
            if (r.tag == SocketRW::bytes) { g_first = r.bytes; }
        }

        actor second_reader(int sock) receives string {
            u8<64> buf;
            SocketRW r = io_read(Socket::handle(sock), &buf[0], 64);
            if (r.tag == SocketRW::bytes) { g_second = r.bytes; }
            string m = receive();
            if (m != "ping") { g_second = -2; }
        })", R"(
            actor<first_reader>* a = spawn(first_reader, srv.handle);
            sleep_ms(30);   // the first parks in its read, first in the socket's queue
            actor<second_reader>* b = spawn(second_reader, srv.handle);
            sleep_ms(30);   // the second parks behind it
            send(b, "ping");
            sleep_ms(30);
            string four = "four";
            io_write(c, u8*(data(four)), len(four));
            sleep_ms(30);   // the first reads them; the second is retried and finds nothing
            string five = "five!";
            io_write(c, u8*(data(five)), len(five));
            wait_for_actor(a, 5000);
            wait_for_actor(b, 5000);)",
        "g_first * 10 + g_second"), 45);
}

TEST_CASE("io_select: Error branch — invalid Socket short-circuit", "[actor][select]") {
    requireSelectReturns(R"(
        import net;

        int g_result = -99;

        actor solo() receives string {
            u8<32> buf;
            SelectResult r = io_select(Socket::error("test"), &buf[0], 32, 100);
            if (r.tag == SelectResult::Error) { g_result = 1; }
        }

        function main() -> int {
            actor<solo>* a = spawn(solo);
            while (alive(a)) {}
            return g_result;
        }
    )", 1);
}

// ============================================================================
// Withdraw-then-resubmit regression
// ============================================================================
//
// Stress the withdraw-then-resubmit loop. Each iteration:
//   1. Server enters select with 2s idle, a real connected client, no data.
//   2. Main sends a mailbox message; eager-probe-or-wake returns Message.
//   3. The server withdraws its own pending read (Windows: cancels it and waits
//      for its completion).
//   4. Server calls receive(), then loops back into select.
// A withdrawn read whose completion still arrived after the next iteration's
// arm would overwrite the new wait's ioResult or fire a spurious IoComplete.
// The owner waiting for every op it gives up on is what rules that out.
//
// The test passes if the loop completes the configured iteration count
// AND each iteration's receive() consumes its expected message — a
// mismatched message would indicate cross-iteration contamination
// from a stale wake.
TEST_CASE("io_select: cancel-then-resubmit cycle (withdraw regression)",
          "[actor][select][race]") {
    // Main bursts all 50 messages back-to-back: per-iteration withdrawals race with the next
    // send/receive cycle.
    // A Timer, Bytes or Error result breaks the server out, so the test exits with a clear
    // non-50 iteration count rather than hanging. The pass condition is encoded as
    // 1000*iters - mismatches: 50 iters, 0 mismatches -> 50000.
    requireSelectReturns(selectServerProgram(R"(
        int g_iters_done = 0;
        int g_mismatch = 0;)", "", R"(
            int i = 0;
            while (i < 50) {
                SelectResult r = io_select(client, &buf[0], 256, 1000);
                if (r.tag == SelectResult::Message) {
                    string m = receive();
                    string expected = `ping{i}`;
                    if (m != expected) { g_mismatch = g_mismatch + 1; }
                    ++i;
                    g_iters_done = i;
                } else {
                    return;
                }
            })", R"(
            int i = 0;
            while (i < 50) {
                string m = `ping{i}`;
                send(a, move(m));
                ++i;
            })", "g_iters_done * 1000 - g_mismatch"), 50000);
}

// Variant: alternates Message and Timeout iterations to stress both
// withdrawal causes (a message AND the deadline) in the same actor
// lifetime. Each reaches the withdrawal through its own wake source; a
// regression that only affected one of them would slip through the prior
// test.
//
// Strategy without sleeps: spawn a separate "ticker" actor whose only
// job is to send a message every other iteration, paced by mailbox
// round-trips with the server. Even iterations: ticker sends a ping
// before server's idle expires (Message wins). Odd iterations: ticker
// holds back its send until the server has timed out (server signals
// completion via mailbox to ticker, ticker waits for that signal).
// Net effect: deterministic alternation without wall-clock sleeps.
TEST_CASE("io_select: alternating Message/Timeout iterations",
          "[actor][select][race]") {
    // Main sends 5 messages -- they queue up in the mailbox. The server's first 5 iterations
    // consume them (eager-probe makes each select call return Message immediately). After the
    // mailbox is drained, the next 5 iterations have nothing to consume and reliably hit the
    // 30ms idle timer.
    //
    // Expected: 5 messages, 5 timeouts -> 505, unchanged on success because both diagnostic
    // terms are zero (g_odd_iter stays -1, so the +1 makes its contribution 0).
    //
    // On failure the value decodes as  II K MM TT :
    //   II = 1-based index of the first odd iteration
    //   K  = 1 Bytes n>0, 2 Error, 3 Bytes n==0 (peer closed)
    //   MM = messages seen, TT = timeouts seen
    // e.g. 810504 = iteration 8 returned Bytes with data, 5 messages and 4 timeouts. K
    // separates the three candidate causes: 1 means something actually wrote to this socket,
    // 3 means the peer closed, 2 means select itself errored. II says whether it landed in
    // the message half of the loop or the timeout half.
    //
    // For K=1, the port is the thing to suspect. The port comes from allocTestPort
    // (withFreshPort), whose band is capped below 49152 so the OS does not hand the same port
    // to one of this test's own outbound connect() calls (an ephemeral range overlapping it
    // would); if K=1 appears, check `netsh int ipv4 show dynamicport tcp` on the host before
    // suspecting select itself.
    requireSelectReturns(selectServerProgram(R"(
        int g_messages = 0;
        int g_timeouts = 0;
        // Diagnostics for the branches this test does NOT expect. Without
        // them a failure reports only a wrong count (e.g. 504 vs 505), which
        // says an iteration resolved as neither Message nor Timeout but not
        // which branch it took or when -- so a rare reproduction teaches
        // nothing and has to be caught again.
        // 0 none, 1 Bytes with n > 0 (something actually wrote to us),
        // 2 Error, 3 Bytes with n == 0 (readable-at-EOF: the peer closed).
        // Splitting Bytes on n matters -- a foreign writer and a closed peer
        // are different bugs and both land on the same enum branch.
        int g_odd_kind = 0;
        int g_odd_iter = -1;   // 0-based index of the first odd iteration
)", "", R"(
            // Server alternates: 5 message iterations, 5 timeout iterations.
            // The pattern is encoded in the iteration index, not in timing.
            int i = 0;
            while (i < 10) {
                // 30ms idle: even-i iterations always have a message
                // delivered before the deadline (main sends them
                // immediately on each loop iteration); odd-i iterations
                // have no message in mailbox so they reliably time out.
                SelectResult r = io_select(client, &buf[0], 256, 30);
                if (r.tag == SelectResult::Message) {
                    receive();
                    g_messages = g_messages + 1;
                } else if (r.tag == SelectResult::Timeout) {
                    g_timeouts = g_timeouts + 1;
                } else if (g_odd_iter < 0) {
                    // Record the FIRST unexpected branch only, so the encoded
                    // return stays readable.
                    g_odd_iter = i;
                    if (r.tag == SelectResult::Bytes) {
                        if (r.Bytes > 0) { g_odd_kind = 1; } else { g_odd_kind = 3; }
                        print(`[io_select] iter {i}: Bytes({r.Bytes})`);
                    } else {
                        g_odd_kind = 2;
                        // PRINT the errno description. SelectResult::Error
                        // carries it and the encoded return cannot -- a K=2 on
                        // its own says select failed and nothing about why,
                        // which is one investigation short of an answer. The
                        // gate archives this log on failure, so a single
                        // reproduction is now self-explaining.
                        print(`[io_select] iter {i}: Error: {r.Error}`);
                    }
                }
                ++i;
            })", R"(
            int i = 0;
            while (i < 5) {
                send(a, "ping");
                ++i;
            })", R"(g_messages * 100 + g_timeouts
                 + g_odd_kind * 10000
                 + (g_odd_iter + 1) * 100000)"), 505);
}

// Sustained idle-timeout loop. Every iteration is one timer-fire + withdrawal +
// re-arm cycle, driven 100 times per run, and three hazards live in that cycle:
//
//   1. A wake is advisory -- the source publishes its bit into readyMask and
//      claims the wake as two steps, so the actor can decode Timeout, re-arm,
//      and re-park before the timer's own wake lands on the NEW park, which
//      then resumes with nothing set. The wait must park again rather than
//      decode it: decoded, select returns a status the Phorm wrapper has no
//      sentinel for, and it surfaces as SelectResult::Error on a socket read.
//   2. The withdrawn read's completion (Windows) must be waited for, not left
//      to land in the next park's wait as its result.
//   3. A timers_ entry that outlived its park (a select resolved by message or
//      bytes) would fire against the next park, which re-arms the same timeout
//      within the same millisecond: a staleness check comparing the millisecond
//      VALUE cannot tell them apart. A wait now drops its entry as it ends.
//
// None of the three is deterministic, so this is a stress, not a proof. It runs
// SIX select actors rather than one: the window needs the timer thread to be
// preempted between publishing its bit and claiming the wake, so it wants
// runnable threads competing (a single-actor 100-iteration version passes 12
// runs out of 12 without the re-park fix, a four-actor one fails 1 in 8).
//
// Counters are per-actor slots in a buffer, not one shared global: actors share
// the heap and globals are unsynchronised, so four actors incrementing one
// counter would lose increments and fail this test for a reason that has
// nothing to do with select.
TEST_CASE("io_select: sustained idle-timeout loop", "[actor][select][race]") {
    requireSelectReturns(R"(
        import net;

        int<6> g_timeouts;

        actor server(int listen_sock, int idx) receives string {
            Socket l = Socket::handle(listen_sock);
            Socket client = accept(l);
            if (client.tag == Socket::error) { return; }
            u8<256> buf;
            // No peer ever writes or sends, so every one of these must resolve
            // as Timeout. Anything else is a defect in the cancel/re-arm cycle,
            // not a property of the workload.
            for 0..200 : i {
                SelectResult r = io_select(client, &buf[0], 256, 2);
                if (r.tag == SelectResult::Timeout) {
                    g_timeouts[idx] += 1;
                } else if (r.tag == SelectResult::Error) {
                    print(`[io_select] idle-loop actor {idx} iter {i}: Error: {r.Error}`);
                } else {
                    print(`[io_select] idle-loop actor {idx} iter {i}: unexpected branch`);
                }
            }
            close_socket(client);
        }

        function main() -> int {
            Socket lsock = listen_on("127.0.0.1", __PORT__);
            if (lsock.tag == Socket::error) { return 91; }
            // Four actors accept off the one listener; the OS hands each a
            // distinct connection, so they contend for workers without needing
            // four ports (withFreshPort substitutes a single __PORT__).
            actor<server>* a0 = spawn(server, lsock.handle, 0);
            actor<server>* a1 = spawn(server, lsock.handle, 1);
            actor<server>* a2 = spawn(server, lsock.handle, 2);
            actor<server>* a3 = spawn(server, lsock.handle, 3);
            actor<server>* a4 = spawn(server, lsock.handle, 4);
            actor<server>* a5 = spawn(server, lsock.handle, 5);
            Socket c0 = connect("127.0.0.1", __PORT__);
            Socket c1 = connect("127.0.0.1", __PORT__);
            Socket c2 = connect("127.0.0.1", __PORT__);
            Socket c3 = connect("127.0.0.1", __PORT__);
            Socket c4 = connect("127.0.0.1", __PORT__);
            Socket c5 = connect("127.0.0.1", __PORT__);
            if (c0.tag == Socket::error || c1.tag == Socket::error ||
                c2.tag == Socket::error || c3.tag == Socket::error ||
                c4.tag == Socket::error || c5.tag == Socket::error) { return 92; }
            while (alive(a0) || alive(a1) || alive(a2) ||
                   alive(a3) || alive(a4) || alive(a5)) {}
            close_socket(c0); close_socket(c1); close_socket(c2);
            close_socket(c3); close_socket(c4); close_socket(c5);
            close_socket(lsock);
            // 1200 on success. A shortfall is the number of iterations that
            // resolved as something other than Timeout, and each printed its
            // branch (and errno text, for Error) above. An actor killed by the
            // unreachable-branch throw in phorm_actor_select_read stops
            // counting, so that shows up here too.
            return g_timeouts[0] + g_timeouts[1] + g_timeouts[2]
                 + g_timeouts[3] + g_timeouts[4] + g_timeouts[5];
        }
    )", 1200);
}

// ============================================================================
// Compiler regression tests for actor-handle support
// ============================================================================

// Regression: a top-level `actor<X>* g;` declaration must reach
// parseGlobalVarDecl (the parser peeks for `<` after the `actor` keyword in
// type context). Falling through the keyword dispatcher instead produces a
// local VAR_DECL at module scope, which IRGen never registers, surfacing as
// "IRGen: Unknown variable: g" at first use.
TEST_CASE("compile: actor<X>* global var compiles + runs", "[compile][actor]") {
    Runtime rt;
    auto result = rt.run(R"(
        actor counter() receives int { int x = receive(); }
        actor<counter>* g_target;
        function main() -> int {
            actor<counter>* a = spawn(counter);
            g_target =@ a;
            send(g_target, 42);
            while (alive(a)) {}
            return 7;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 7);
}

// Regression: `=` between two handle pointers auto-derefs both sides
// (per Phorm's pointer assignment semantics) and copy-assigns the
// pointee -- but actor / coroutine / generator types have no meaningful
// copy, and the runtime would silently hang or crash. Typecheck surfaces
// it as a warning recommending `=@`.
// The warnings (stderr) of a program whose setter stores an actor handle into a global by
// `assign`; the program must compile and return 0 (a warning is non-fatal).
static std::string handleSetterWarnings(const char* assign) {
    Runtime rt;
    // Stream layer: DiagnosticEngine warnings are written to std::cerr.
    OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
    const std::string src = std::string(R"(
        actor counter() receives int { int x = receive(); }
        actor<counter>* g_target;
        function set(actor<counter>* a) -> void { g_target )") + assign + R"( a; }
        function main() -> int { return 0; }
    )";
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    auto err = capture.err();   // stops the capture before the assertions below
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    return err;
}

TEST_CASE("compile: handle-pointer '=' produces typo warning",
          "[compile][actor][warning]") {
    const std::string err = handleSetterWarnings("=");
    // Diagnostic surfaces the typo + the suggested operator.
    REQUIRE(err.find("Likely typo") != std::string::npos);
    REQUIRE(err.find("'=@'") != std::string::npos);
}

// Counterpart: the warning is silent for the correct `=@` form.
TEST_CASE("compile: handle-pointer '=@' is silent",
          "[compile][actor][warning]") {
    REQUIRE(handleSetterWarnings("=@").find("Likely typo") == std::string::npos);
}
