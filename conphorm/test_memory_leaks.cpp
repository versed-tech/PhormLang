// ============================================================================
// Memory Leak Tests — Phorm Allocation Tracker
// ============================================================================
//
// Every test here compiles and runs a small Phorm program under the shared
// Runtime, then asserts the net live-allocation delta is zero: every heap
// allocation made during the run must be matched by a free before main()
// returns. The goal is coverage: each test exercises a distinct Phorm
// construct that allocates on the Phorm heap (closures, coroutines,
// actors, strings, arrays, maps, sets, enum payloads, structs with
// managed fields, reassignment paths, …), so a regression in any one
// drop-elab or capture path shows up as a live-count delta.
//
// The tests only run when the allocation tracker is actually compiled
// into the linked platphorm runtime (PHORM_TRACK_ALLOCS on). They query
// that at runtime via phorm_alloc_tracker_enabled() — not via a macro
// in this TU — so configurations that don't enable the tracker
// (e.g. Release+ASan, which uses ASan for memory safety instead)
// still build and link the tests, they just short-circuit to a
// trivial pass before doing any work.
//
// The tracker's own getters, phorm_live_alloc_count and
// phorm_live_alloc_bytes, are exposed in runtime_helpers.h.
// ============================================================================

#include <platphorm/context_switch.h>
#include <platphorm/phorm_trace.h>  // for flushAllTraceFiles in the watchdog
#include <platphorm/runtime_helpers.h>

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

// Compile and run a Phorm source snippet on a fresh Runtime,
// asserting:
//   1. main() returned successfully,
//   2. main() returned `expectedReturn`,
//   3. the tracker shows zero net growth in live allocations (both
//      count and bytes) over the run — every phorm_alloc /
//      phorm_malloc / phorm_realloc during the run was matched by
//      a phorm_free before main exited.
//
// The delta is measured against a snapshot taken immediately before
// the run, so baseline noise (std state, prior test residue)
// doesn't affect the assertion. Any non-zero delta means something
// allocated during this run wasn't freed by drop elaboration or an
// explicit cleanup path, which is exactly the per-iteration leak
// shape we care about.
//
// When the tracker isn't compiled in, return immediately without
// touching anything -- no Runtime creation, no parse, nothing.
// The test becomes a trivial pass; the work it would do is meaningful
// only in tracker-enabled builds.
void requireNoLeak(const Strng& source, int64_t expectedReturn = 0) {
    if (!phorm_alloc_tracker_enabled()) return;
    requireRunsCleanNoLeak(source, expectedReturn);
}

} // namespace

// ============================================================================
// Baseline / sanity
// ============================================================================

TEST_CASE("Leak: empty main", "[leak][memleak]") {
    requireNoLeak(R"(
        function main() -> int { return 0; }
    )");
}

TEST_CASE("Leak: explicit alloc/free balanced", "[leak][memleak]") {
    requireNoLeak(R"(
        function main() -> int {
            u8* p1 = alloc(size_t(100));
            u8* p2 = alloc(size_t(200));
            u8* p3 = alloc(size_t(300));
            free(p2);
            free(p1);
            free(p3);
            return 0;
        }
    )");
}

// ============================================================================
// Strings — heap-backed (non-SSO) content
// ============================================================================

TEST_CASE("Leak: string local, heap-sized", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        function main() -> int {
            string s = "this string is definitely longer than sso";
            if (len(s) == size_t(0)) { return 1; }
            return 0;
        }
    )");
}

TEST_CASE("Leak: string interpolation in a loop", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        function main() -> int {
            int i = 0;
            while (i < 50) {
                string s = `iteration {i} body longer than sso`;
                if (len(s) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

TEST_CASE("Leak: string reassignment in a loop", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        function main() -> int {
            string s = "initial heap-sized string value";
            int i = 0;
            while (i < 50) {
                s = "reassigned heap-sized string value";
                ++i;
            }
            return 0;
        }
    )");
}

// Self-overwriting assignment through a deref'd pointer:
//   `*s = func(*s)` where s is string* aliased to a heap string.
// storeToLValue's UNARY (deref) path, like genAssignmentOp's auto-deref
// path (`s = func(s)` where s is T* and rhs is T), must save the old
// value, copy-construct, then destroy the saved one (emitSaveOldValue /
// emitDestroySavedValue): a copy ctor onto the destination without that
// leaks one heap buffer per iteration.
// 20 rounds of refilling a 64-byte heap string `buf` and running `overwrite` with `s`
// pointing at it.
static std::string selfOverwriteProgram(const char* overwrite) {
    return std::string(R"(
        import string;
        function main() -> int {
            string buf = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
            string* s = &buf;
            for (int i = 0; i < 20; ++i) {
                buf = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
                )") + overwrite + R"(
            }
            return 0;
        }
    )";
}

TEST_CASE("Leak: *s = func(*s) self-overwriting deref assignment", "[leak][memleak]") {
    requireNoLeak(selfOverwriteProgram("*s = substr(*s, 32);").c_str());
}

TEST_CASE("Leak: s = func(s) self-overwriting auto-deref assignment", "[leak][memleak]") {
    requireNoLeak(selfOverwriteProgram("s = substr(s, 32);").c_str());
}

TEST_CASE("Leak: append building a heap string", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        function main() -> int {
            int i = 0;
            while (i < 20) {
                string s;
                append(&s, "chunk one longer than sso limit ");
                append(&s, "chunk two");
                append(&s, "chunk three also long enough to force heap");
                if (len(s) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

// ============================================================================
// Array<T>
// ============================================================================

TEST_CASE("Leak: Array<int> literal and push", "[leak][memleak]") {
    requireNoLeak(R"(
        import array;
        function main() -> int {
            int[] xs = [1, 2, 3];
            push(xs, 4);
            push(xs, 5);
            if (len(xs) == size_t(0)) { return 1; }
            return 0;
        }
    )");
}

TEST_CASE("Leak: Array<string> of heap-sized strings", "[leak][memleak]") {
    requireNoLeak(R"(
        import array;
        import string;
        function main() -> int {
            string[] xs = [
                string("alpha longer than sso"),
                string("beta longer than sso"),
                string("gamma longer than sso"),
            ];
            push(xs, string("delta longer than sso"));
            if (len(xs) == size_t(0)) { return 1; }
            return 0;
        }
    )");
}

// The opening of a main whose `xs` holds three strings too long for SSO.
static constexpr const char* kThreeHeapStringsMain = R"(
        import array;
        import string;
        function main() -> int {
            string[] xs = [
                string("first heap element"),
                string("second heap element"),
                string("third heap element"),
            ];)";

TEST_CASE("Leak: for-each over Array<string>", "[leak][memleak]") {
    requireNoLeak((kThreeHeapStringsMain + std::string(R"(
            int count = 0;
            for xs: s {
                if (len(s) > size_t(0)) { ++count; }
            }
            if (count == 0) { return 1; }
            return 0;
        }
    )")).c_str());
}

// A consuming loop (`for move(xs): s`) moves each element out and destroys the container
// with the rest when it ends: an early `break` must still free the elements never reached,
// and an element the body kept must not be freed a second time with the container.
TEST_CASE("Leak: consuming for-each with break and a kept element", "[leak][memleak]") {
    requireNoLeak((kThreeHeapStringsMain + std::string(R"(
            string kept;
            for move(xs): s {
                if (len(kept) == size_t(0)) { kept = move(s); continue; }
                break;
            }
            if (len(kept) == size_t(0)) { return 1; }
            return 0;
        }
    )")).c_str());
}

// A MOVE IN A BRANCH THAT RETURNS reaches nothing after it, so the value is still owned on the
// path that did not take it: used there, and dropped once, by whichever path ends with it. Moves
// are tracked per branch, so that use is not a use of a moved variable.
TEST_CASE("Leak: a move in a returning branch leaves the value owned on the other path", "[leak][memleak][move]") {
    requireNoLeak(R"(
        import string;
        function pick(bool take) -> string {
            string s = "a heap string, longer than the small-string buffer";
            if (take) { return move(s); }
            s += " and still owned on this path";
            return s;
        }
        function main() -> int {
            string a = pick(true);
            string b = pick(false);
            if (len(a) != size_t(50)) { return 1; }
            if (len(b) != size_t(79)) { return 2; }
            return 0;
        }
    )");
}

// The two arms of an `if` are different paths: a move in one is not a move in the other.
TEST_CASE("Leak: a move in one arm, a use in the other", "[leak][memleak][move]") {
    requireNoLeak(R"(
        import string;
        function split(bool take) -> int {
            string s = "a heap string, longer than the small-string buffer";
            string t;
            if (take) { t = move(s); } else { s += "!"; t = s; }
            return int(len(t));
        }
        function main() -> int {
            if (split(true) != 50) { return 1; }
            if (split(false) != 51) { return 2; }
            return 0;
        }
    )");
}

// The cases of a `switch` are paths as an `if`'s arms are: a case that returns takes its move
// with it, and a move in one case is not a move in another.
TEST_CASE("Leak: a move in a returning case leaves the value owned after the switch", "[leak][memleak][move]") {
    requireNoLeak(R"(
        import string;
        function pick(int k) -> string {
            string s = "a heap string, longer than the small-string buffer";
            switch (k) {
                case 0: return move(s);
                case 1: { string t = move(s); return t; }
                default: {}
            }
            s += " and still owned after the switch";
            return s;
        }
        function main() -> int {
            if (len(pick(0)) != size_t(50)) { return 1; }
            if (len(pick(1)) != size_t(50)) { return 2; }
            if (len(pick(2)) != size_t(83)) { return 3; }
            return 0;
        }
    )");
}

TEST_CASE("Leak: a move in one case, a use in another", "[leak][memleak][move]") {
    requireNoLeak(R"(
        import string;
        function split(int k) -> int {
            string s = "a heap string, longer than the small-string buffer";
            string t;
            switch (k) {
                case 0: t = move(s);
                default: { s += "!"; t = s; }
            }
            return int(len(t));
        }
        function main() -> int {
            if (split(0) != 50) { return 1; }
            if (split(1) != 51) { return 2; }
            return 0;
        }
    )");
}

// A returned variant's payload moves out of a local (a return moves what it owns), and in a
// case that returns, that move reaches nothing after the switch: the value is filled in and
// returned on the path that goes on.
TEST_CASE("Leak: a Result returned from a case moves its payload only on that path", "[leak][memleak][move]") {
    requireNoLeak(R"(
        import string;
        import result;
        struct Grid { string name; int n; };
        function grid(int kind) -> Result<string, Grid> {
            Grid g;
            g.name = "a heap string, longer than the small-string buffer";
            switch (kind) {
                case 0: return Result<string, Grid>::ok(g);
                default: {}
            }
            g.n = 7;
            g.name += "!";
            return Result<string, Grid>::ok(g);
        }
        function main() -> int {
            Result<string, Grid> a = grid(0);
            Result<string, Grid> b = grid(1);
            if (a.ok.n != 0 || len(a.ok.name) != size_t(50)) { return 1; }
            if (b.ok.n != 7 || len(b.ok.name) != size_t(51)) { return 2; }
            return 0;
        }
    )");
}

// A consuming loop needs a sequence container; anything else is refused rather than
// silently iterated as a copy (which would accept `move` while moving nothing).
TEST_CASE("Consuming for-each over a non-sequence container is refused", "[leak][foreach]") {
    Runtime rt;
    OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
    auto result = rt.run(R"(
        import std;
        function main() -> int {
            umap<int, int> m;
            set(m, 1, 2);
            int n = 0;
            for move(m): k, v { n += k + v; }
            return n;
        }
    )", g_testOptLevel);
    auto err = capture.err();   // stops the capture before the assertions below
    INFO(err);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(err.find("a consuming for-each") != std::string::npos);
}

TEST_CASE("Leak: Array<string> returned from a function", "[leak][memleak]") {
    requireNoLeak(R"(
        import array;
        import string;
        function make_names() -> string[] {
            string[] xs;
            push(xs, string("alice longer than sso"));
            push(xs, string("bob longer than sso"));
            return xs;
        }
        function main() -> int {
            int i = 0;
            while (i < 20) {
                string[] names = make_names();
                if (len(names) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

// `return mk().ok`: a payload read off a call's temporary is deep-copied into the return
// value, so the temporary still owns its own and must be dropped. If finishReturnTransfer
// consumes the slot advertised for the base temporary as if the value had been moved out of
// it, nothing drops it (`return json_parse(s).ok;` is this shape).
TEST_CASE("Leak: an enum payload of a call's temporary, returned", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        import result;
        enum R { error(string), ok(string) };
        function mk(int i) -> R { return R::ok(string("a payload longer than sso ") + to_string(i)); }
        #noinline function mk_out(int i) -> R { return R::ok(string("an out-of-line payload ") + to_string(i)); }
        function mk_res(int i) -> Result<string, string> {
            return Result<string, string>::ok(string("a Result payload past sso ") + to_string(i));
        }
        function inl(int i) -> string { return mk(i).ok; }
        function outl(int i) -> string { return mk_out(i).ok; }
        function res(int i) -> string { return mk_res(i).ok; }
        function main() -> int {
            size_t total = 0;
            for 0..20 : i {
                string a = inl(int(i));
                string b = outl(int(i));
                string c = res(int(i));
                total += len(a) + len(b) + len(c);
            }
            return total > size_t(0) ? 0 : 1;
        }
    )");
}

// ============================================================================
// umap<K,V> — heap-backed hash map
// ============================================================================

TEST_CASE("Leak: umap local, populated and dropped", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        import umap;
        function main() -> int {
            int i = 0;
            while (i < 20) {
                umap<string, string> m;
                set(m, string("Host"), string("example.com"));
                set(m, string("Connection"), string("keep-alive"));
                set(m, string("Content-Length"), string("0"));
                if (len(m) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

TEST_CASE("Leak: umap returned from a function", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        import umap;
        function make_headers() -> umap<string, string> {
            umap<string, string> m;
            set(m, string("Host"), string("example.com"));
            set(m, string("Content-Type"), string("application/json"));
            return m;
        }
        function main() -> int {
            int i = 0;
            while (i < 20) {
                umap<string, string> m = make_headers();
                if (len(m) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

// A `Bag` (a umap field and a string field) and `make_bag(i)`, which fills both, its
// headers with "Host" and, when `twoHeaders`, "Connection" too.
static std::string bagDecls(bool twoHeaders) {
    return std::string(R"(
        import string;
        import umap;
        struct Bag {
            umap<string, string> headers;
            string body;
        };
        function make_bag(int i) -> Bag {
            Bag b;
            set(b.headers, string("Host"), string("example.com"));)") +
           (twoHeaders ? R"(
            set(b.headers, string("Connection"), string("keep-alive"));)" : "") + R"(
            b.body = `body iter {i}`;
            return b;
        })";
}

TEST_CASE("Leak: umap as struct field, struct-in-loop", "[leak][memleak]") {
    requireNoLeak((bagDecls(true) + R"(
        function main() -> int {
            int i = 0;
            while (i < 20) {
                Bag b = make_bag(i);
                if (len(b.body) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )").c_str());
}

TEST_CASE("Leak: umap struct field reassigned each iteration", "[leak][memleak]") {
    requireNoLeak((bagDecls(false) + R"(
        function main() -> int {
            Bag b;
            int i = 0;
            while (i < 20) {
                b = make_bag(i);
                if (len(b.body) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )").c_str());
}

// ============================================================================
// Explicit constructor-call assignments (STACK_ALLOC gap regression tests)
// ============================================================================

TEST_CASE("Leak: explicit constructor call assigned to field", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        import umap;
        struct Req {
            string method;
            string url;
            umap<string, string> headers;
        };
        function main() -> int {
            int i = 0;
            while (i < 20) {
                Req r;
                r.method = string("POST request method");
                r.url = string("/some/url/longer/than/sso");
                set(r.headers, string("Host"), string("example.com"));
                if (len(r.url) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

TEST_CASE("Leak: constructor call used directly as function arg", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        function main() -> int {
            int i = 0;
            while (i < 20) {
                if (len(string("inline heap string longer than sso")) == size_t(0)) {
                    return 1;
                }
                ++i;
            }
            return 0;
        }
    )");
}

TEST_CASE("Leak: struct local reassigned via explicit constructor call", "[leak][memleak]") {
    // Reassigning a whole struct local (with a user constructor and an
    // owning field) must drop the prior value before overwriting.
    requireNoLeak(R"(
        import string;
        struct HolderCtor {
            string s;
        };
        function HolderCtor(string v) -> HolderCtor {
            HolderCtor result;
            result.s = v;
            return result;
        }
        function main() -> int {
            HolderCtor hc = HolderCtor(string("ctor initial longer than sso"));
            int i = 0;
            while (i < 20) {
                hc = HolderCtor(string("ctor reassigned longer than sso"));
                ++i;
            }
            return 0;
        }
    )");
}

TEST_CASE("Leak: struct local reassigned via struct literal", "[leak][memleak]") {
    // Struct-literal reassignment is the same pattern as the constructor
    // call above — the compiler must emit a DROP of the old value before
    // the literal overwrites the slot.
    requireNoLeak(R"(
        import string;
        struct HolderLit {
            string s;
        };
        function main() -> int {
            HolderLit hl = HolderLit{string("literal initial longer than sso")};
            int i = 0;
            while (i < 20) {
                hl = HolderLit{string("literal reassigned longer than sso")};
                ++i;
            }
            return 0;
        }
    )");
}

// ============================================================================
// Enum payloads
// ============================================================================

TEST_CASE("Leak: enum with heap string payload, returned from function", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        enum MyResult : u8 {
            ok(int),
            error(string)
        };
        function make_error() -> MyResult {
            return MyResult::error("this string is longer than sso");
        }
        function transform(MyResult x) -> MyResult {
            if (x.tag == MyResult::error) {
                return MyResult::error("failed because of something");
            }
            return MyResult::ok(0);
        }
        function main() -> int {
            int i = 0;
            while (i < 100) {
                MyResult r = transform(make_error());
                if (r.tag == MyResult::error) {
                    if (len(r.error) == size_t(0)) { return 1; }
                }
                ++i;
            }
            return 0;
        }
    )");
}

TEST_CASE("Leak: enum variant reassignment", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        enum Msg {
            Empty,
            Payload(string)
        };
        function main() -> int {
            Msg m = Msg::Empty();
            int i = 0;
            while (i < 50) {
                m = Msg::Payload("heap payload longer than sso");
                ++i;
            }
            return 0;
        }
    )");
}

// ============================================================================
// Closures
// ============================================================================

TEST_CASE("Leak: closure with no captures, created and called", "[leak][closure][memleak]") {
    requireNoLeak(R"(
        function main() -> int {
            closure() -> int c = closure() -> int { return 42; };
            if (c() != 42) { return 1; }
            return 0;
        }
    )");
}

TEST_CASE("Leak: closure capturing primitive int", "[leak][closure][memleak]") {
    requireNoLeak(R"(
        function main() -> int {
            int x = 42;
            closure() -> int c = closure() -> int { return x; };
            if (c() != 42) { return 1; }
            return 0;
        }
    )");
}

TEST_CASE("Leak: closure variable reassignment", "[leak][closure][memleak]") {
    requireNoLeak(R"(
        function main() -> int {
            int x = 1;
            closure() -> int c = closure() -> int { return x; };
            int i = 0;
            while (i < 20) {
                c = closure() -> int { return x + 1; };
                ++i;
            }
            return 0;
        }
    )");
}

TEST_CASE("Leak: closure captures another closure (1 level)", "[leak][closure][memleak]") {
    requireNoLeak(R"(
        function handler(int x) -> int { return x + 1; }
        function main() -> int {
            closure(int) -> int a = closure(int r) -> int { return handler(r); };
            closure(int) -> int b = closure(int r) -> int { return a(r) + 1; };
            if (b(10) != 12) { return 1; }
            return 0;
        }
    )");
}

TEST_CASE("Leak: closure captures a chain of closures (3 levels)", "[leak][closure][memleak]") {
    requireNoLeak(R"(
        function handler(int x) -> int { return x + 1; }
        function main() -> int {
            closure(int) -> int a = closure(int r) -> int { return handler(r); };
            closure(int) -> int b = closure(int r) -> int { return a(r) + 1; };
            closure(int) -> int c = closure(int r) -> int { return b(r) + 1; };
            if (c(10) != 13) { return 1; }
            return 0;
        }
    )");
}

TEST_CASE("Leak: middleware chain — loop + closure-capturing-closure", "[leak][closure][memleak]") {
    requireNoLeak(R"(
        function handler(int x) -> int { return x + 1; }
        function make_chain() -> int {
            closure(int) -> int current = closure(int r) -> int {
                return handler(r);
            };
            int i = 10;
            while (i > 0) {
                closure(int) -> int prev = current;
                current = closure(int r) -> int {
                    return prev(r) + 1;
                };
                --i;
            }
            return current(0);
        }
        function main() -> int {
            int total = 0;
            int j = 0;
            while (j < 20) {
                total = total + make_chain();
                ++j;
            }
            return 0;
        }
    )");
}

TEST_CASE("Leak: closure passed as function argument", "[leak][closure][memleak]") {
    requireNoLeak(R"(
        function apply(int x, closure(int) -> int f) -> int {
            return f(x);
        }
        function main() -> int {
            int i = 0;
            while (i < 30) {
                int r = apply(i, closure(int v) -> int { return v * 2; });
                if (r < 0) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

TEST_CASE("Leak: closure stored in struct field", "[leak][closure][memleak]") {
    requireNoLeak(R"(
        struct Holder {
            closure() -> int cb;
        };
        function main() -> int {
            int captured = 7;
            Holder h;
            h.cb = closure() -> int { return captured; };
            int i = 0;
            while (i < 30) {
                h.cb = closure() -> int { return captured + 1; };
                ++i;
            }
            return 0;
        }
    )");
}

// ============================================================================
// Actors — spawn + body execution + cleanup
// ============================================================================

TEST_CASE("Leak: actor spawn with primitive arg", "[leak][actor][memleak]") {
    requireNoLeak(R"(
        actor worker(int n) {
            int i = 0;
            while (i < n) { ++i; }
        }
        function main() -> int {
            int i = 0;
            while (i < 5) {
                actor<worker>* a = spawn(worker, 10);
                while (alive(a)) { sleep_ms(1); }
                ++i;
            }
            return 0;
        }
    )");
}

TEST_CASE("Leak: actor spawn with cloned Array<int> arg", "[leak][actor][memleak]") {
    requireNoLeak(R"(
        import array;
        import memory;
        actor worker(int[] data) {
            if (len(data) > size_t(0)) {
                int first = data[0];
                if (first < 0) { return; }
            }
        }
        function main() -> int {
            int[] src = [10, 20, 30];
            int i = 0;
            while (i < 5) {
                actor<worker>* a = spawn(worker, clone(src));
                while (alive(a)) { sleep_ms(1); }
                ++i;
            }
            return 0;
        }
    )");
}

// Tagged [spawn-arg] -- the same spawn-arg ownership hazard as the dedicated
// test in test_actor_races.cpp: `spawn(worker, clone(src))` with a size-8
// handle type (Array<string>) must not leave both the caller's temp and the
// actor's heap cell holding the same handle, or the caller's DROP is a UAF.
TEST_CASE("Leak: actor spawn with cloned Array<string> arg", "[leak][actor][memleak][spawn-arg]") {
    // Watchdog: a duplicate IDF reconstruction phi for the spilled loop
    // counter (ssa_rename.cpp placePhisAtIDF) hangs this test in a
    // state-polluted run under SSA regalloc, so it is a loud-fail guard:
    // on a hang, abort with a non-zero exit after 10s instead of hanging CI
    // forever. To diagnose, run with PHORM_ACTOR_TRACE=1 (the standard gated
    // actor-trace mechanism) -- the watchdog flushes trace files before
    // exiting. It adds no instrumentation inside the Phorm program (which
    // would shift regalloc and mask the bug); it runs on a sidecar thread.
    // Joined on every exit, a failed REQUIRE's throw included: a joinable
    // std::thread destroyed during unwinding calls std::terminate.
    struct Watchdog {
        std::atomic<bool> done{false};
        std::thread thread;
        Watchdog() : thread([this]{
            for (int waited = 0; waited < 100 && !done.load(); ++waited) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (!done.load()) {
                std::fprintf(stderr,
                    "[watchdog] TEST HUNG > 10s -- aborting suite to allow bisection\n");
                std::fflush(stderr);
                flushAllTraceFiles();
                std::_Exit(2);
            }
        }) {}
        ~Watchdog() { done = true; thread.join(); }
    } watchdog;
    requireNoLeak(spawnClonedStringsProgram(5, "while (alive(a)) { sleep_ms(1); }").c_str());
}

TEST_CASE("Leak: actor body allocates umap-in-struct per iteration", "[leak][actor][memleak]") {
    requireNoLeak((bagDecls(false) + R"(
        actor worker(int n) {
            int i = 0;
            while (i < n) {
                Bag b = make_bag(i);
                if (len(b.body) == size_t(0)) { return; }
                ++i;
            }
        }
        function main() -> int {
            actor<worker>* a = spawn(worker, 20);
            while (alive(a)) { sleep_ms(1); }
            return 0;
        }
    )").c_str());
}

TEST_CASE("Leak: actor builds string by iterating umap keys + try_get + append", "[leak][actor][memleak]") {
    // Mirrors a hand-rolled HTTP response builder: walk headers via keys(),
    // extract each value via try_get(), append to a result string. Exercises
    // umap-in-struct ownership crossing actor boundaries combined with the
    // keys()/try_get()/append() traversal idiom.
    requireNoLeak(R"(
        import array;
        import string;
        import umap;
        struct Resp {
            umap<string, string> headers;
            string body;
        };
        function build_response(Resp resp) -> string {
            string r;
            append(&r, "prefix ");
            string[] hkeys = keys(resp.headers);
            int i = 0;
            while (i < int(len(hkeys))) {
                string hname = hkeys[i];
                string hval;
                try_get(resp.headers, hname, &hval);
                append(&r, hname);
                append(&r, ": ");
                append(&r, hval);
                append(&r, "\r\n");
                i = i + 1;
            }
            return r;
        }
        actor worker(int iter) {
            Resp resp;
            set(resp.headers, string("Host"), string("example.com"));
            set(resp.headers, string("Type"), string("text/html"));
            string out = build_response(resp);
            if (empty(out) || !empty(out)) { return; }
        }
        function main() -> int {
            int n = 0;
            while (n < 10) {
                actor<worker>* a = spawn(worker, n);
                while (alive(a)) { sleep_ms(1); }
                n = n + 1;
            }
            return 0;
        }
    )");
}

// ============================================================================
// Tracker self-tests: the diagnostics themselves
// ============================================================================
//
// Everything above asserts the tracker reports NO leak for correct programs.
// These assert the tracker still REPORTS the two faults it exists to catch.
// Without them the detection paths have no coverage at all: a green suite
// never double-frees, so a regression that silently disabled detection -- or
// merely degraded the message to the point of uselessness -- would pass.
//
// Compact retention (the default, which cancels a matched alloc/free pair out
// of the history instead of appending both) can empty the double-free report's
// history to "0 allocs / 0 frees" with the whole suite green -- still detected,
// but no longer able to say where the block came from or who freed it first.
// Hence the site assertions below, not just the throw.
//
// The diagnostic is raised by throwing from phorm_free, and prints a
// "[TRACK_ALLOCS]" stderr line that the gate's alert scan treats as a
// regression -- so the scope below retags it EXPECTED for the duration.
//
// The fault is induced from PHORM source through run, not by calling
// phorm_free directly from C++. phorm_free is extern "C", which MSVC compiles
// assuming it does not throw (hence the suppressed C4297 at the top of
// runtime_helpers.cpp); letting the diagnostic propagate straight back into a
// C++ caller terminates the process instead of unwinding. Driving it through
// the runtime is both the supported path and what the existing fiber_lock_audit
// double-free cases do.
//
// The report text is captured at the DESCRIPTOR layer because the diagnostic is
// written with fprintf(stderr), which bypasses std::cerr's streambuf entirely.

namespace {
struct ExpectedAllocAlert {
    ExpectedAllocAlert()  { phorm_expect_alloc_alert(1); }
    ~ExpectedAllocAlert() { phorm_expect_alloc_alert(0); }
};

// Run a program that trips a tracker diagnostic; return what it printed.
std::string captureTrackerDiagnostic(const char* src) {
    Runtime rt;
    ExpectedAllocAlert expected;
    std::string text;
    {
        OutputCapture cap(OutputCapture::Err, OutputCapture::Layer::Descriptor);
        try {
            (void)rt.run(src, g_testOptLevel);
        } catch (...) {
            // The diagnostic throw is the behaviour under test; how far it
            // propagates depends on the execution path, so either outcome is
            // fine. The assertion is on what got printed.
        }
        text = cap.err();
    }
    return text;
}
}  // namespace

// A main that allocates 64 bytes as `p`, frees it, then frees `secondFree`.
static std::string freeTwiceProgram(const char* secondFree) {
    return std::string(R"(
        function main() -> int {
            u8* p = alloc(64);
            free(p);
            free()") + secondFree + R"();
            return 0;
        }
    )";
}

TEST_CASE("Tracker: double-free is detected and names both ends of the pair",
          "[leak][memleak][tracker]") {
    if (!phorm_alloc_tracker_enabled()) return;

    std::string text = captureTrackerDiagnostic(freeTwiceProgram("p").c_str());

    REQUIRE(text.find("double-free") != std::string::npos);
    // The report must still identify where the block came from and who freed it
    // first, not merely announce that something went wrong. Compact retention
    // cancels the matched pair out of the history vectors, so these come from
    // the retained last-pair record -- a regression there would silently reduce
    // this to "0 allocs / 0 frees" and nothing else in the suite would notice.
    REQUIRE(text.find("alloc (64B) at:") != std::string::npos);
    REQUIRE(text.find("first free at:") != std::string::npos);
    REQUIRE(text.find("offending free at:") != std::string::npos);
    // The heading says what the record is: the full history's counts read "0 allocs / 0
    // frees" above an allocation and a free, contradicting the lines under them.
    CHECK(text.find("0 allocs / 0 frees") == std::string::npos);
    CHECK(text.find("the block's last allocation and free:") != std::string::npos);
}

TEST_CASE("Tracker: free of a never-allocated pointer is detected",
          "[leak][memleak][tracker]") {
    if (!phorm_alloc_tracker_enabled()) return;

    // An interior pointer was never itself handed out by the allocator, so it
    // has no tracker entry at all -- the no-entry arm, distinct from the
    // exhausted-liveCount arm the double-free test above covers.
    //
    // The base block is released FIRST: the diagnostic throws before the real
    // std::free, so freeing the interior pointer while the block was still live
    // would strand those 64 bytes and leave a leak behind for whatever runs next.
    std::string text = captureTrackerDiagnostic(freeTwiceProgram("p +@ 8").c_str());

    REQUIRE(text.find("never allocated") != std::string::npos);
}

TEST_CASE("Tracker: a recycled address keeps an earlier leak visible",
          "[leak][memleak][tracker]") {
    if (!phorm_alloc_tracker_enabled()) return;
    // Compact retention cancels a free against the MOST RECENT unmatched alloc.
    // That ordering is what keeps attribution correct when an address is
    // leaked, recycled, and then properly freed: the leak must survive, and
    // the live count must come back to where it started plus the one leak.
    int64_t before = phorm_live_alloc_count();

    void* leaked = phorm_alloc(48);
    REQUIRE(leaked != nullptr);
    REQUIRE(phorm_live_alloc_count() == before + 1);

    // A second live block, then release it: the leak above must remain counted.
    void* transient = phorm_alloc(48);
    REQUIRE(transient != nullptr);
    REQUIRE(phorm_live_alloc_count() == before + 2);
    phorm_free(transient);
    REQUIRE(phorm_live_alloc_count() == before + 1);

    phorm_free(leaked);     // clean up so this test leaves no residue
    REQUIRE(phorm_live_alloc_count() == before);
}

// ============================================================================
// Coroutines
// ============================================================================

TEST_CASE("Leak: coroutine created and resumed to completion", "[leak][coro][memleak]") {
    requireNoLeak(R"(
        function main() -> int {
            int i = 0;
            while (i < 5) {
                auto co = coroutine() -> int {
                    yield 10;
                    yield 20;
                    yield 30;
                };
                int sum = 0;
                int v;
                while (try_get(resume(co).Value, &v)) { sum = sum + v; }
                ++i;
            }
            return 0;
        }
    )");
}

// ============================================================================
// Container assignment — Array field reassignment
// ============================================================================

TEST_CASE("Leak: Array<T> struct field reassigned in loop", "[leak][memleak]") {
    requireNoLeak(R"(
        import array;
        struct Holder {
            int[] xs;
        };
        function main() -> int {
            Holder h;
            int i = 0;
            while (i < 30) {
                h.xs = [i, i + 1, i + 2];
                if (len(h.xs) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

TEST_CASE("Leak: nested struct with multiple managed fields", "[leak][memleak]") {
    requireNoLeak(R"(
        import array;
        import string;
        struct Inner {
            string name;
            int[] values;
        };
        struct Outer {
            Inner[] parts;
            string label;
        };
        function make_outer(int i) -> Outer {
            Outer o;
            o.label = `outer {i} longer than sso`;
            Inner a;
            a.name = `inner-a-{i} longer than sso`;
            a.values = [1, 2, 3];
            Inner b;
            b.name = `inner-b-{i}`;
            b.values = [4, 5];
            push(o.parts, a);
            push(o.parts, b);
            return o;
        }
        function main() -> int {
            int i = 0;
            while (i < 20) {
                Outer o = make_outer(i);
                if (len(o.label) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

// ============================================================================
// Early return / branching
// ============================================================================

TEST_CASE("Leak: early return from middle of function", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        function build(int mode) -> string {
            string a = "heap backed value alpha";
            string b = "heap backed value beta";
            if (mode == 0) { return a; }
            if (mode == 1) { return b; }
            return "fallback long enough for heap";
        }
        function main() -> int {
            int i = 0;
            while (i < 30) {
                string s = build(i % 3);
                if (len(s) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

TEST_CASE("Leak: conditional allocation in each branch", "[leak][memleak]") {
    requireNoLeak(R"(
        import array;
        import string;
        function main() -> int {
            int i = 0;
            while (i < 30) {
                if (i % 2 == 0) {
                    int[] evens = [0, 2, 4, 6];
                    if (len(evens) == size_t(0)) { return 1; }
                } else {
                    string s = "odd iteration heap backed value";
                    if (len(s) == size_t(0)) { return 1; }
                }
                ++i;
            }
            return 0;
        }
    )");
}

// ============================================================================
// Map and set literals
// ============================================================================

TEST_CASE("Leak: umap literal local", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        import umap;
        function main() -> int {
            int i = 0;
            while (i < 10) {
                umap<string, string> m = {
                    "key-one-long-enough": "val-one-long-enough",
                    "key-two-long-enough": "val-two-long-enough",
                };
                if (len(m) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

TEST_CASE("Leak: uset literal local", "[leak][memleak]") {
    requireNoLeak(R"(
        import array;
        import string;
        import uset;
        function main() -> int {
            int i = 0;
            while (i < 10) {
                uset<string> s = [
                    "alpha-long-enough-for-heap",
                    "beta-long-enough-for-heap",
                    "gamma-long-enough-for-heap",
                ];
                if (len(s) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

// ============================================================================
// Nested array literals
// ============================================================================

TEST_CASE("Leak: nested Array<Array<int>> literal", "[leak][memleak]") {
    requireNoLeak(R"(
        import array;
        function main() -> int {
            int i = 0;
            while (i < 10) {
                int[][] nested = [[1, 2, 3], [4, 5], [6]];
                if (len(nested) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

TEST_CASE("Leak: nested Array<string> from function", "[leak][memleak]") {
    requireNoLeak(R"(
        import array;
        import string;
        function make_names(int n) -> string[] {
            return [
                `name-{n}-alpha-heap-backed`,
                `name-{n}-beta-heap-backed`,
            ];
        }
        function main() -> int {
            int i = 0;
            while (i < 10) {
                string[] names = make_names(i);
                if (len(names) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

// ============================================================================
// String interpolation
// ============================================================================

TEST_CASE("Leak: string interpolation in loop", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        function main() -> int {
            int i = 0;
            while (i < 30) {
                string s = `iteration {i} with enough text for heap`;
                if (len(s) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

TEST_CASE("Leak: string interpolation assigned to struct field", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        struct Entry { string label; int value; };
        function main() -> int {
            Entry e;
            int i = 0;
            while (i < 20) {
                e.label = `entry-{i}-heap-backed-label`;
                e.value = i;
                ++i;
            }
            if (len(e.label) == size_t(0)) { return 1; }
            return 0;
        }
    )");
}

// ============================================================================
// Field reassignment — additional managed types
// ============================================================================

TEST_CASE("Leak: string struct field reassigned in loop", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        struct Doc { string title; string body; };
        function main() -> int {
            Doc d;
            int i = 0;
            while (i < 20) {
                d.title = `title-{i}-heap-backed-string`;
                d.body = `body-{i}-also-heap-backed-str`;
                ++i;
            }
            if (len(d.title) == size_t(0)) { return 1; }
            return 0;
        }
    )");
}

// ============================================================================
// Fatal-path shutdown
// ============================================================================

// A container `get` returns a BORROW -- umap/omap hand back `&bucket.value`,
// a pointer INTO the bucket -- and auto-deref makes `V v = get(&m, k)` look
// like an ordinary value init. It has to DEEP-COPY: the container still owns
// that memory, so a shallow copy leaves the variable and the container both
// owning it, and both free it.
//
// genVarDecl's struct and ENUM branches both carry that check; the enum one is
// what containers whose values are enums need -- umap<string, JsonValue> being
// the one every JSON config walk uses. Every other test for "should I copy
// this?" answers no here: the call is an isOwnedExpression, and its static type
// is a POINTER, which never needsCleanup.
//
// The tracker THROWS on the second free, so the assertion is simply that the
// program completes. The values are correct either way -- the corruption is
// entirely at teardown.
TEST_CASE("Leak: value taken from a container get() is deep-copied",
          "[leak][memleak][regression]") {
    // Deliberately NO imports. umap/JsonValue is where this shape arises, but a
    // test that pulls those in is testing the containers and the compiler at
    // once, and breaks when a module changes. Owner allocates in its
    // constructor and frees in its destructor, so a shared buffer shows up as
    // a double-free without needing a library container to notice.
    requireNoLeak(Strng(R"(
        struct Owner { u8* buf; int n; };

        function Owner(int n) -> Owner {
            Owner r;
            r.n = n;
            r.buf =@ alloc(size_t(n));
            return r;
        }

        // A FRESH allocation, so two Owners never share a buffer. Its presence
        // is what makes a missing deep copy observable.
        function Owner(Owner* src) -> Owner {
            Owner r;
            r.n = src.n;
            r.buf =@ alloc(size_t(src.n));
            memcpy(r.buf, src.buf, size_t(src.n));
            return r;
        }

        destructor Owner {
            if (this.buf !=@ null) { free(this.buf); this.buf =@ null; }
        }

        enum Slot { Empty, Full(Owner) };
        struct Holder { Slot slot; };
        struct PlainHolder { Owner item; };

        // Both return a pointer INTO the holder -- the shape get() has.
        function borrow_enum(Holder* h) -> Slot* { return &h.slot; }
        function borrow_struct(PlainHolder* p) -> Owner* { return &p.item; }

        function main() -> int {
            // The enum-valued borrow: the branch that lacked the check.
            Holder h;
            h.slot = Slot::Full(Owner(64));
            Slot got = borrow_enum(&h);
            if (got.tag != Slot::Full) { return 1; }

            // The struct-valued borrow, so both branches stay covered together.
            PlainHolder p;
            p.item = Owner(48);
            Owner v = borrow_struct(&p);
            if (v.n != 48) { return 2; }

            return 0;
        }
    )"));
}

// A panic must not throw straight past the shutdown tail: `#on_exit` hooks fire and
// globals destruct, in both engines. An RAII guard around the call into `main` runs
// only if the exception UNWINDS to it, which it does interpreted and does not under the
// JIT (JIT frames carry no EH `.pdata` and the dispatcher cannot walk out of one), so
// `phorm_panic` runs that shutdown itself where the throw provably cannot be caught;
// see runtime_helpers.h.
//
// This test cannot cover the JIT half: conphorm runs `main` through the interpreter, so
// `mainJit` is null here and the JIT path is never entered. Skipped hooks are invisible
// for memory in a real program -- the process is dying and the OS reclaims it -- but
// very visible for state that OUTLIVES the process: a terminal left in raw mode, a lock
// file, a spawned child.
//
// Under the tracker it is directly assertable: a global owning heap memory, in
// a program that panics, must leave zero live allocations behind.
TEST_CASE("Leak: global destructs when main panics", "[leak][memleak][fatal]") {
    if (!phorm_alloc_tracker_enabled()) return;

    // The string is long enough to be heap-allocated rather than SSO-inline,
    // so there is something for the tracker to see.
    const char* src = R"(
        import string;
        string g_owner = string("a global whose buffer must not outlive the panic");
        function main() -> int {
            if (len(g_owner) == size_t(0)) { return 1; }
            panic("deliberate");
            return 0;
        }
    )";

    LeakMeasuredRun r = runMeasuringLeaks(Strng(src), g_testOptLevel);
    INFO("live alloc delta after panic: " << r.deltaCount << " count, "
         << r.deltaBytes << " bytes");

    REQUIRE(!r.error.empty());     // panic propagates: the caller still sees the error
    REQUIRE(r.deltaCount == 0);    // ...and the global was still torn down
    REQUIRE(r.deltaBytes == 0);
}

TEST_CASE("Leak: umap struct field reassigned in loop", "[leak][memleak]") {
    requireNoLeak(R"(
        import string;
        import umap;
        struct Config {
            umap<string, string> headers;
        };
        function main() -> int {
            Config c;
            int i = 0;
            while (i < 10) {
                c.headers = {
                    `key-{i}-long-enough`: `val-{i}-long-enough`,
                };
                if (len(c.headers) == size_t(0)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

// ============================================================================
// Conditional expressions and inlined bodies with an owning, register-carried
// result (a struct holding one array handle)
// ============================================================================

// A borrowed branch beside a call branch: the borrow is cloned so the merge owns
// whichever value it hands on. Moved shallowly, `b = c ? make() : a` would share a's
// buffer (a double free when c is false, a leak when it is true).
TEST_CASE("Leak: conditional with a variable branch and a call branch", "[leak][memleak]") {
    requireNoLeak(R"(
        import array;
        struct S { int[] v; }
        function make(int x) -> S { S s; push(s.v, x); return s; }
        function pick(bool c, S a) -> S { return c ? make(2) : a; }
        function main() -> int {
            S a = make(1);
            int i = 0;
            while (i < 20) {
                bool c = i % 2 == 0;
                S b = c ? make(2) : a;
                S d = pick(c, a);
                if (b.v[0] != (c ? 2 : 1) || d.v[0] != (c ? 2 : 1)) { return 1; }
                ++i;
            }
            return a.v[0] == 1 ? 0 : 2;
        }
    )");
}

// Assigning a conditional: into a variable it is moved, through a pointer it is
// copied and the merged temporary dropped; otherwise each leaks one buffer per assignment.
TEST_CASE("Leak: conditional assigned to a variable and through a pointer", "[leak][memleak]") {
    requireNoLeak(R"(
        import array;
        struct S { int[] v; }
        function make(int x) -> S { S s; push(s.v, x); return s; }
        function set_through(S* out, bool c, S a) { *out = c ? make(5) : a; }
        function main() -> int {
            S a = make(1);
            S x = make(2);
            S y = make(4);
            S[] arr;
            push(arr, make(6));
            int i = 0;
            while (i < 20) {
                bool c = i % 2 == 0;
                x = c ? make(3) : a;
                set_through(&y, c, a);
                arr[0] = c ? make(7) : a;
                if (x.v[0] != (c ? 3 : 1) || y.v[0] != (c ? 5 : 1) || arr[0].v[0] != (c ? 7 : 1)) {
                    return 1;
                }
                ++i;
            }
            return 0;
        }
    )");
}

// Reassigning a by-value owning parameter whose argument was a TEMPORARY. The callee
// borrows the argument's storage, so `s = grow(s)` destroys the old value through it and
// stores the new one; the temporary, owned by its call-result register, must not then be
// dropped from that register -- freed already -- leaking the new value. Both the inlined
// and the out-of-line call (regex's `_escape_set` has this shape).
TEST_CASE("Leak: reassigning a by-value parameter bound to a temporary", "[leak][memleak]") {
    requireNoLeak(R"(
        import array;
        struct S { u32[] v; }
        function make(u32 x) -> S { S s; push(s.v, x); return s; }
        function grow(S a) -> S { S r = a; push(r.v, u32(9)); return r; }
        function inlined(S s) -> int { s = grow(s); return int(len(s.v)); }
        #noinline function outline(S s) -> int { s = grow(s); return int(len(s.v)); }
        function main() -> int {
            int i = 0;
            while (i < 10) {
                if (inlined(make(1)) != 2 || outline(make(1)) != 2) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

// Two programs in one process, each with its own script-local `struct S`. `Array<S>`'s
// members are homed in `array` but spell `S` bare, so the module store -- which outlives a
// program when a session spans several, as the suite's does -- must not key both programs'
// bodies alike: the second program would run the first's destructor, built for
// `S { int v; }`, leaving the arrays inside the second `S` alive.
TEST_CASE("Leak: same-named script types in two programs keep their own generic bodies",
          "[leak][memleak]") {
    requireNoLeak(R"(
        import array;
        struct S { int v; }
        function main() -> int {
            S[] xs;
            S s;
            s.v = 4;
            push(xs, s);
            return xs[0].v == 4 ? 0 : 1;
        }
    )");
    requireNoLeak(R"(
        import array;
        struct S { int[] v; }
        function main() -> int {
            S[] xs;
            S s;
            push(s.v, 4);
            push(xs, s);
            return xs[0].v[0] == 4 ? 0 : 1;
        }
    )");
}

// An inlined body with two returns of user-operator results. The operator's call
// result must be a pending temporary, or neither return moves it into the inline
// tracking slot and the merged result, copied through a pointer, is never dropped.
// The operators stay out of line: an inlined one hands back its own tracking slot.
TEST_CASE("Leak: inlined body returning operator results on two paths", "[leak][memleak]") {
    requireNoLeak(R"(
        import array;
        struct S { int[] v; }
        function make(int x) -> S { S s; push(s.v, x); return s; }
        #noinline operator & (const S a, const S b) -> S { return make(a.v[0] + b.v[0]); }
        #noinline operator ^ (const S a, const S b) -> S { return make(a.v[0] * b.v[0]); }
        function pick_op(S a, S b, int op) -> S {
            if (op == 0) { return a & b; }
            return a ^ b;
        }
        function main() -> int {
            S a = make(3);
            S b = make(4);
            S r;
            S* p = &r;
            int i = 0;
            while (i < 20) {
                *p = pick_op(a, b, i % 2);
                if (r.v[0] != (i % 2 == 0 ? 7 : 12)) { return 1; }
                ++i;
            }
            return 0;
        }
    )");
}

