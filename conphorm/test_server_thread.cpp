// ============================================================================
// Server-in-thread shutdown regression
// ============================================================================
//
// Running webserver.serve() from a spawn_thread-created thread and
// hitting /quit from main must not trip PHORM_TRACK_ALLOCS's free-of-
// never-allocated detector on teardown (a string destructor fired on
// a small-integer pointer: an SSO string's inline buffer read as a heap
// pointer). The same holds without the thread, running serve()
// directly with PHORM_AUTO_SHUTDOWN_SEC.
//
// The hazard: serve() passing `routes` (Array<Route>) by value into
// spawn(_acceptor, ..., routes, ...) leaves the caller's routes and
// serve's sharing one backing buffer. The spawn path's implicit move
// zeroes serve's copy, but the caller's copy stays "valid" with a
// pointer to the buffer the actor later frees; the caller's scope exit
// then double-frees / reads freed memory and the string destructor
// runs on garbage.
//
// So webserver._acceptor / _connection take Route[]* instead of
// Route[]. Both actors' lifetimes are bounded by serve()'s call
// (shutdown cascade finishes every spawned actor before serve
// returns), and serve() runs within the caller's scope, so a pointer
// to the caller's routes is always valid. No move/clone needed.
// ============================================================================

#include <platphorm/runtime_helpers.h>

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <string>

// Both cases bind a real listener on `__PORT__`, which freshPortSource replaces
// with a freshly allocated port: TCP ports are host-global, so a fixed literal
// collides with any second conphorm on the machine (another worktree, another
// shard).

// main's opening: run_server() on a spawned thread `st`, then poll connect() (up to ~2s)
// until the acceptor is listening.
static constexpr const char* kStartServerThread = R"(
            Thread st = spawn_thread(closure() -> void { run_server(); });

            // Wait (up to ~2s) for the acceptor to be listening.
            int tries = 0;
            while (tries < 200) {
                Socket s = connect("127.0.0.1", __PORT__);
                if (s.tag == Socket::handle) { close_socket(s); break; }
                sleep_ms(10);
                ++tries;
            })";

// main's close: a single /quit request drives request_shutdown(), which unblocks the
// serve() call on the server thread so it returns; then join it and return 0.
static constexpr const char* kQuitAndJoin = R"(
            Socket q = connect("127.0.0.1", __PORT__);
            if (q.tag == Socket::handle) {
                set_recv_timeout(q, 5000);
                string qr = "GET /quit HTTP/1.0\r\n\r\n";
                io_write_all(q, u8*(data(qr)), len(qr));
                u8<256> b;
                io_read(q, u8*(begin(b)), size_t(256));
                close_socket(q);
            }

            if (st.tag == Thread::ok) { join(st.ok); }
            return 0;
        }
    )";

// Webserver request/response round-trip: GET /hello returns a body, then
// /quit shuts down. Exercises serve()'s inner loop end-to-end (not just
// the quit path) so the LeakListener around every TEST_CASE catches
// leaks introduced by the request-handling path itself, not just by
// startup + shutdown. Default test_main.cpp listener auto-reports any
// surviving allocations to stderr and asserts the testCaseEnded delta.
TEST_CASE("Webserver in spawn_thread: real request round-trip + clean shutdown",
          "[webserver][thread][memleak]") {
    requireRunsClean(freshPortSource((std::string(R"(
        import webserver;
        import http_proto;
        import thread;
        import net;

        function handle_hello(HttpRequestView req) -> HttpResponse {
            return ok("hello world");
        }
        function handle_quit(HttpRequestView req) -> HttpResponse {
            request_shutdown();
            return ok("bye");
        }

        function run_server() -> void {
            Route[] routes = [
                get("/hello", handle_hello),
                get("/quit",  handle_quit)
            ];
            ServerConfig cfg;
            cfg.port = __PORT__;
            cfg.bind_address = "127.0.0.1";
            serve(cfg, routes);
        }

        function main() -> int {)") + kStartServerThread + R"(

            // Real request: GET /hello with a body read-back. This
            // exercises route dispatch, response building, and the
            // string allocations in the headers / body path.
            Socket c = connect("127.0.0.1", __PORT__);
            if (c.tag == Socket::handle) {
                set_recv_timeout(c, 5000);
                string req = "GET /hello HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n";
                io_write_all(c, u8*(data(req)), len(req));
                u8<512> b;
                io_read(c, u8*(begin(b)), size_t(512));
                close_socket(c);
            }
)" + kQuitAndJoin).c_str()), 0);
}

// Regression test: with routes passed by value (see the header), this fires
// a free-of-never-allocated in the string destructor on shutdown.
TEST_CASE("Webserver in spawn_thread: clean /quit shutdown",
          "[server_shutdown][thread][shutdown]") {
    // The Phorm program below:
    //  1. Spawns a thread that calls webserver.serve() with a single
    //     /quit route. serve() runs the acceptor actor and blocks until
    //     request_shutdown() is invoked from a handler.
    //  2. Polls connect() from main until the server is up.
    //  3. Sends a single GET /quit, which triggers request_shutdown().
    //  4. Joins the server thread.
    //
    // Expected: main returns 0 with no tracker diagnostics.
    //
    // On failure: during the thread's teardown a string destructor frees a
    // pointer that was never returned by phorm_alloc / phorm_malloc.
    // PHORM_TRACK_ALLOCS catches this and throws, surfacing as a
    // non-zero return / missing result from run.
    requireRunsClean(freshPortSource((std::string(R"(
        import webserver;
        import http_proto;
        import thread;
        import net;

        function handle_quit(HttpRequestView req) -> HttpResponse {
            request_shutdown();
            return ok("bye");
        }

        function run_server() -> void {
            Route[] routes = [get("/quit", handle_quit)];
            ServerConfig cfg;
            cfg.port = __PORT__;
            cfg.bind_address = "127.0.0.1";
            serve(cfg, routes);
        }

        function main() -> int {)") + kStartServerThread + kQuitAndJoin).c_str()), 0);
}
