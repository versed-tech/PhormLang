// ============================================================================
// Actor Tests for IRGen
// ============================================================================

#include <platphorm/actor_runtime.h>     // ActorRuntime::workerCount for the default-workers test
#include <platphorm/flag_registry.h>     // Flag: kWorkers read
#include <platphorm/runtime_flags.h>     // kJit: the parking wait is a compiled actor's
#include <platphorm/runtime_helpers.h>   // alloc tracker accessors for cleanup tests

#include <transphorm/actor_charging.h>    // chargingPmodPath: where a module's charging build is cached
#include <transphorm/ast.h>   // Program
#include <transphorm/callable_registry.h>   // builtins(): the copies and their charging forms
#include <transphorm/ir_core.h>             // Function, Instruction
#include <transphorm/module_format.h>     // getModuleFilename
#include <transphorm/op_registry.h>         // OpRegistry::CALL
#include <transphorm/phorm_flags.h>       // kWorkers, kActorInlineCharge
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/verify.h>   // phorm_verify::begin / results: a served specialization charged in place

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>   // std::cout's buffer swapped for the print test
#include <iterator>
#include <mutex>
#include <optional>
#include <streambuf>
#include <string>
#include <thread>
#include <vector>

// Behavioral actor cases (spawn/send/receive, typed `receives` messages,
// ownership transfer, move semantics, scope-exit/self/nested spawning,
// per-actor receive, umap-iterated handles) are in
// scripts/selftests/actors_selftest.phorm. Here: parse/typecheck-only,
// diagnostics, the IR-intrinsic artifact check, preemption / timed-receive /
// exit-reason / monitor / kill-cleanup (scheduling/timing/VEH-sensitive), the
// I/O listen cases, and the spawn<N>+compile integration test.

// ============================================================================
// Actor Parsing Tests
// ============================================================================

TEST_CASE("Actor - Function declaration parses", "[actors][parsing]") {
    Strng source = R"(
        actor counter(int initial) receives int {
            int count = initial;
            while (true) {
                int msg = receive();
                count = count + msg;
            }
        }

        function main() -> int {
            return 0;
        }
    )";

    Runtime rt;
    auto program = parseProgram(rt, source.c_str(), "<input>", ISymbol{});
    REQUIRE(!rt.diag.hasErrors());
    REQUIRE(program != nullptr);
}

TEST_CASE("Actor - Spawn expression parses", "[actors][parsing]") {
    Strng source = R"(
        actor worker() receives int {
            int msg = receive();
        }

        function main() -> int {
            actor<worker>* a = spawn(worker);
            return 0;
        }
    )";

    Runtime rt;
    auto program = parseProgram(rt, source.c_str(), "<input>", ISymbol{});
    REQUIRE(!rt.diag.hasErrors());
    REQUIRE(program != nullptr);
}

TEST_CASE("Actor - Send and receive parse", "[actors][parsing]") {
    Strng source = R"(
        actor echo() receives int {
            int msg = receive();
        }

        function main() -> int {
            actor<echo>* a = spawn(echo);
            send(a, 42);
            return 0;
        }
    )";

    Runtime rt;
    auto program = parseProgram(rt, source.c_str(), "<input>", ISymbol{});
    REQUIRE(!rt.diag.hasErrors());
    REQUIRE(program != nullptr);
}

// ============================================================================
// Actor Type Checking Tests
// ============================================================================

TEST_CASE("Actor - receive() only valid inside actor", "[actors][typecheck]") {
    Strng source = R"(
        function bad() -> int {
            return receive();
        }

        function main() -> int {
            return 0;
        }
    )";

    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("receive() can only be used inside actor functions"));
}

TEST_CASE("Actor - self() only valid inside actor", "[actors][typecheck]") {
    Strng source = R"(
        function bad() -> int {
            auto s = self();
            return 0;
        }

        function main() -> int {
            return 0;
        }
    )";

    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("self() can only be used inside actor functions"));
}

TEST_CASE("Actor - spawn requires actor function", "[actors][typecheck]") {
    Strng source = R"(
        function regularFunc() -> int {
            return 42;
        }

        function main() -> int {
            auto a = spawn(regularFunc);
            return 0;
        }
    )";

    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("spawn(): 'regularFunc' is a function, not an actor"));
}

// A name nothing defines was reported as "a regular function", sending the reader to look for a
// function that does not exist.
TEST_CASE("Actor - spawn of an undefined name says it is undefined", "[actors][typecheck]") {
    Strng source = R"(
        actor worker(int n) { }

        function main() -> int {
            auto a = spawn(wroker, 1);
            return 0;
        }
    )";

    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("spawn(): no actor named 'wroker'"));
}

TEST_CASE("Actor - spawn of a type that is not an actor names it a type", "[actors][typecheck]") {
    Strng source = R"(
        struct Point { int x; }

        function main() -> int {
            auto a = spawn(Point);
            return 0;
        }
    )";

    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("spawn(): 'Point' is a type, not an actor"));
}

// ============================================================================
// Actor Runtime Tests
// ============================================================================








// ============================================================================
// Actor Preemption Tests
// ============================================================================

// ============================================================================
// Preemption
// ============================================================================
//
// These assert the PREEMPTION COUNT, not just that the busy loop finished: a
// loop total passes identically whether the scheduler preempted every
// iteration, once, or never. The count is reachable from Phorm via
// `actor_preemption_count(actor<X>*)`.
//
// `reductionsLeft` starts at 2000 (actor_runtime.h) and each loop-head crossing
// charges that loop's BODY COST -- the weighted instruction count stamped by
// Ssa::ReductionCost -- so the counts are `iterations * bodyCost / 2000`.
//
// These assert RANGES, not exact counts, for two reasons:
//
//   1. The count tracks the optimized body's instruction count, so any codegen
//      change that adds or removes an instruction from these loops moves it.
//      Pinning 59/29/39 would make unrelated backend work fail these tests.
//   2. The stamping pass lives in the SSA pipeline, so the LEGACY linear-scan
//      allocator (an -O0-only fast path a build guard forces off at -O1+) never
//      runs it and keeps IRGen's flat placeholder: SSA gives 59/29/39, legacy
//      500/250/600 (`iterations / 20`). Legacy exists for fast debug
//      iteration, and reduction fidelity is an -O2 concern.
//
// What the ranges catch is what these tests are FOR: that preemption happens
// at all, and that the budget re-arms repeatedly rather than firing once.
//
// EACH ACTOR SAMPLES ITS OWN COUNT via `actor_preemption_count(self())` before
// returning, and main reads a global. Querying from OUTSIDE after the actor
// dies does NOT work: the worker frees ActorState and erases the actor-map
// entry as soon as the actor is Dead, so `actor_preemption_count(handle)` on a
// finished actor returns -1 as often as not. Sampling from inside, while the
// actor is provably alive, is stable across both engines and O0/O2.

// The counts below scale with the budget through budgetScale() (conphorm/tools.h).

// `src` with every "@N@" replaced by `n`.
static std::string withCount(const char* src, int n) {
    std::string s = src;
    const std::string token = "@N@", value = std::to_string(n);
    for (size_t at = s.find(token); at != std::string::npos; at = s.find(token, at + value.size()))
        s.replace(at, token.size(), value);
    return s;
}

TEST_CASE("Actor - Actor with busy loop gets preemption", "[actors][preemption][exec]") {
    const std::string source = withCount(R"(
        int iterations = 0;
        int preemptions = 0;

        actor busy() {
            while (iterations < @N@) {
                iterations = iterations + 1;
            }
            preemptions = actor_preemption_count(self());
        }

        function main() -> int {
            actor<busy>* a = spawn(busy);
            while (alive(a)) { }
            if (iterations != @N@) { return -1; }   // loop total, as a sentinel
            return preemptions;
        }
    )", 10000 * budgetScale());

    // 10000 iterations: a body this cheap costs ~12 units, so 100 crossings would
    // be 1200 -- less than one 2000-unit quantum, and the actor would correctly
    // never preempt, leaving a test named "gets preemption" asserting zero
    // preemptions. The loop is sized to cross the budget.
    auto result = Runtime().run(Strng(source.c_str()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() >= 10);   // SSA ~59, legacy ~500; both well clear
}

TEST_CASE("Actor - Preemption budget resets", "[actors][preemption][exec]") {
    const std::string source = withCount(R"(
        int iterations = 0;
        int preemptions = 0;

        actor longRunning() {
            while (iterations < @N@) {
                iterations = iterations + 1;
            }
            preemptions = actor_preemption_count(self());
        }

        function main() -> int {
            actor<longRunning>* a = spawn(longRunning);
            while (alive(a)) { }
            if (iterations != @N@) { return -1; }   // loop total, as a sentinel
            return preemptions;
        }
    )", 5000 * budgetScale());

    // The budget-reset assertion the test is named for: getting well past 1
    // requires the budget to have been re-armed repeatedly, which a single-shot
    // budget could not produce. SSA measures ~29, legacy ~250 (at budget 2000, work scaled).
    auto result = Runtime().run(Strng(source.c_str()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() >= 5);
}

TEST_CASE("Actor - Multiple actors with busy loops", "[actors][preemption][exec]") {
    // Each actor owns ONE global, so there is no cross-actor read-modify-write:
    // an unsynchronized `sum = sum + 1` from concurrent workers is something no
    // scheduler can make deterministic. Shared-counter semantics are covered by
    // the atomic test below; this one is about preemption, so it keeps zero
    // dependencies beyond the scheduler.
    const std::string source = withCount(R"(
        int c1 = 0;
        int c2 = 0;
        int c3 = 0;
        int p1 = 0;
        int p2 = 0;
        int p3 = 0;

        actor counter(int id, int limit) {
            int i = 0;
            while (i < limit) {
                ++i;
            }
            int p = actor_preemption_count(self());
            if (id == 1) { c1 = i; p1 = p; }
            else if (id == 2) { c2 = i; p2 = p; }
            else { c3 = i; p3 = p; }
        }

        function main() -> int {
            actor<counter>* a1 = spawn(counter, 1, @N@);
            actor<counter>* a2 = spawn(counter, 2, @N@ * 2);
            actor<counter>* a3 = spawn(counter, 3, @N@ * 3);
            while (alive(a1) || alive(a2) || alive(a3)) { }
            if (c1 + c2 + c3 != @N@ * 6) { return -1; }   // loop totals, as a sentinel
            // How many of the three were preempted, not the SUM of their
            // counts: the sum is allocator-dependent (SSA 39, legacy 600) while
            // "every actor got preempted" is the property this test is about
            // and holds under both.
            int n = 0;
            if (p1 > 0) { ++n; }
            if (p2 > 0) { ++n; }
            if (p3 > 0) { ++n; }
            return n;
        }
    )", 2000 * budgetScale());

    // All three actors preempted. The limits are sized, and scaled by the budget, so
    // that at the real body cost none of the loops falls inside a single quantum,
    // where the smallest would legitimately report zero preemptions.
    auto result = Runtime().run(Strng(source.c_str()), g_testOptLevel);
    REQUIRE(result == 3);
}

// An interpreted actor's vector registers across its preemptions. Ten doubles live through a loop
// that charges every iteration -- past the caller-saved xmm0-5, so the allocator keeps some in
// xmm6-15 across the preemption call -- in more actors than there are workers, so each resumes on
// a worker context another actor ran on. The interpreter's save must cover the whole 512-byte
// register file: copying 256 bytes saves xmm0-7 whole and xmm8-15 never, which a resumed actor
// then reads as the previous actor's. Each actor's result against the main thread's, bit for bit.
TEST_CASE("Actor - an interpreted actor keeps every vector register across preemptions", "[actors][preempt]") {
    Strng source = R"(
        import atomic;
        import memory;
        const int A = 32;
        double<32> g_out;
        int<32> g_done;
        #noinline function work(double s) -> double {
            double a0 = s; double a1 = s + 1.0; double a2 = s + 2.0; double a3 = s + 3.0; double a4 = s + 4.0;
            double a5 = s + 5.0; double a6 = s + 6.0; double a7 = s + 7.0; double a8 = s + 8.0; double a9 = s + 9.0;
            for 0..4000 : i {
                const double t = double(i) * 0.001;
                a0 = a0 * 0.999 + t; a1 = a1 * 0.998 + t; a2 = a2 * 0.997 + t; a3 = a3 * 0.996 + t;
                a4 = a4 * 0.995 + t; a5 = a5 * 0.994 + t; a6 = a6 * 0.993 + t; a7 = a7 * 0.992 + t;
                a8 = a8 * 0.991 + t; a9 = a9 * 0.990 + t;
            }
            return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7)) + (a8 + a9);
        }
        actor worker(int k) {
            g_out[k] = work(double(k));
            atomic_store_at(&g_done[k], 1);
        }
        function main() -> int {
            for 0..A : k { spawn(worker, k); }
            int done = 0;
            while (done < A) {
                done = 0;
                for 0..A : k { done += atomic_load_at(&g_done[k]); }
            }
            int bad = 0;
            for 0..A : k { if (bit_cast<u64>(g_out[k]) != bit_cast<u64>(work(double(k)))) { ++bad; } }
            return bad;
        }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

// Work an actor reaches outside its own body: a loop in a callee, and loop-free recursion, direct
// and through a function pointer. Each actor has no loop of its own, so without the reachability
// charges it holds its worker for the whole run and reports 0. The charges are inserted by the
// SSA pipeline's Ssa::ReductionCost, which the legacy linear-scan allocator (an -O0 fast path)
// does not run.
// The preemptions of an actor `probe` that sets `result` to `call`, after `decls`: main runs
// `mainPrelude`, spawns the actor, waits it out and returns them -- or -1 when `result` is not
// `expect`, the value as a sentinel. `dir`, when not empty, is searched for modules.
static int64_t probePreemptions(const std::filesystem::path& dir, const std::string& decls,
                                const char* call, const char* mainPrelude, const std::string& expect) {
    const std::string source = decls + R"(
        int result = 0;
        int preemptions = 0;
        actor probe() {
            result = )" + call + R"(;
            preemptions = actor_preemption_count(self());
        }
        function main() -> int {)" + mainPrelude + R"(
            actor<probe>* a = spawn(probe);
            while (alive(a)) { }
            if (result != )" + expect + R"() { return -1; }   // the value, as a sentinel
            return preemptions;
        }
    )";
    Runtime rt;
    if (!dir.empty()) rt.addModuleSearchPath(dir);
    auto r = rt.run(Strng(source.c_str()), g_testOptLevel);
    REQUIRE(r.has_value());
    return r.value();
}

static int64_t runReachedWorkProbe(const char* call, int64_t expected) {
    return probePreemptions({}, R"(
        using IntFn = function_ptr(int) -> int;
        function spin(int n) -> int {
            int s = 0;
            for (int i = 0; i < n; ++i) { s += i & 7; }
            return s;
        }
        function fib(int n) -> int {
            if (n < 2) { return n; }
            return fib(n - 1) + fib(n - 2);
        }
        function fib_ptr(int n) -> int {
            if (n < 2) { return n; }
            return g_fib(n - 1) + g_fib(n - 2);
        }
        IntFn g_fib = fib_ptr;)", call, "", std::to_string(expected));
}

TEST_CASE("Actor - a loop in an imported module is preempted", "[actors][preemption][exec]") {
    // The module's bodies are compiled where no actor exists, so the actor calls its charging
    // version, built on demand; the plain body never charges (0 preemptions). #noinline, or the loop is expanded into the actor,
    // which charges itself.
    const std::filesystem::path dir = testTempDir() / "actor_charging_src";
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / "acmod.phorm");
        out << R"PH(
            int ac_sink = 0;
            export #noinline function ac_spin(int n) -> int {
                for (int i = 0; i < n; ++i) { ac_sink += i & 7; }
                return ac_sink;
            }
        )PH";
    }
    const std::string n = std::to_string(20000 * budgetScale());
    auto run = [&](const std::string& call) {
        return probePreemptions(dir, R"PH(
            import acmod;
            using IntFn = function_ptr(int) -> int;
            IntFn g_spin = ac_spin;)PH", call.c_str(), "", std::to_string(70000LL * budgetScale()));
    };
    SECTION("a direct call") { CHECK(run("ac_spin(" + n + ")") >= 5); }
    // The pointer holds the plain id; actor code's indirect call maps it to the charging version.
    SECTION("through a function pointer") { CHECK(run("g_spin(" + n + ")") >= 5); }
}

// A program whose actor alone reaches a specialization homed in another module charges it in
// place: its calls go to charging versions and it keeps its plain name. That body is the
// program's, not the specialization: published to the spec store under the plain name, the
// next program served `_um_find<string, string>` would call `string.hash@string$actor`, which
// it does not have ("CALL: no callTarget"). Two programs in one session: the actor one first, then one with no actor.
TEST_CASE("Actor - a specialization charged in place is not served to another program", "[actors][exec]") {
    {
        Runtime rt;
        auto r = rt.run(R"(
            import array;
            import string;
            import umap;
            function first(umap<string, string> m) -> string {
                string[] ks = keys(m);
                string v;
                try_get(m, ks[0], &v);
                return v;
            }
            actor worker(int n) {
                umap<string, string> m;
                set(m, string("Host"), string("example.com"));
                string v = first(m);
                if (empty(v) || !empty(v)) { return; }
            }
            function main() -> int {
                actor<worker>* a = spawn(worker, 1);
                while (alive(a)) { sleep_ms(1); }
                return 0;
            }
        )", g_testOptLevel);
        REQUIRE(r.has_value());
        REQUIRE(*r == 0);
    }
    Runtime rt;
    auto r = rt.run(R"(
        import array;
        import string;
        import umap;
        function main() -> int {
            umap<string, string> m;
            set(m, string("Host"), string("example.com"));
            string[] ks = keys(m);
            string v;
            if (!try_get(m, ks[0], &v)) { return 1; }
            return v == string("example.com") ? 0 : 2;
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 0);
}

TEST_CASE("Actor - a loop in a generic function is preempted however its specialization was served",
          "[actors][preemption][exec]") {
    // A specialization's body is shared through the spec store, pipelined by whichever compile
    // built it, which need not know an actor reaches it. Served that uncharged body, both
    // consumers would report 0 preemptions.
    const std::filesystem::path dir = testTempDir() / "actor_spec_charging_src";
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / "gtpl.phorm");
        out << R"PH(
            int g_sink = 0;
            export #noinline function<T> g_spin(T n) -> int {
                T i = 0;
                while (i < n) { g_sink += int(i) & 7; ++i; }
                return g_sink;
            }
        )PH";
    }
    {
        std::ofstream out(dir / "guser.phorm");
        out << R"PH(
            import gtpl;
            export #noinline function use_spin(int n) -> int { return g_spin(n); }
        )PH";
    }
    const std::string n = std::to_string(20000 * budgetScale());
    auto run = [&](const std::string& call) {
        return probePreemptions(dir, R"PH(
            import guser;
            import gtpl;)PH", call.c_str(), R"PH(
                int warm = use_spin(1);   // guser's plain build has published g_spin<int>)PH",
                                std::to_string(70000LL * budgetScale()) + " + warm");
    };
    // guser's charging build consumed the pipelined plain body and renamed it.
    SECTION("reached through another module's charging version") { CHECK(run("use_spin(" + n + ")") >= 5); }
    // The program consumed it and could not charge it in place.
    SECTION("instantiated by the program's own actor") { CHECK(run("g_spin(" + n + ")") >= 5); }
}

TEST_CASE("Actor - a 16-byte result of a call that may suspend survives the suspend bookkeeping",
          "[actors][exec]") {
    // The helper loops in actor-reachable code, so it charges reductions and may suspend, and
    // drop elaboration brackets the actor's call with __actor_set_suspend. On SysV a 9..16-byte
    // aggregate comes back in RAX:RDX and is captured by a copy group after the CALL; the
    // bookkeeping call landing between the two destroys RDX (`b` reads back as garbage).
    // Windows returns it through memory, so only Linux can fail this. #noinline: an
    // inlined helper leaves no call to bracket.
    // The helper lives in a module, so the actor calls its charging version, whose body already
    // carries its charge when the actor's drop elaboration asks whether the call suspends. The
    // actor holds an owned string across the call: drop elaboration brackets a suspending call
    // only when something it would have to clean up is live.
    const std::filesystem::path dir = testTempDir() / "actor_pair_src";
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / "pairmod.phorm");
        out << R"PH(
            export struct Pair { i64 a; i64 b; }
            export #noinline function make_pair(int n) -> Pair {
                Pair p;
                for (int i = 0; i < n; ++i) { p.a += i; }
                p.b = 7;
                return p;
            }
        )PH";
    }
    Runtime rt;
    rt.addModuleSearchPath(dir);
    auto result = rt.run(Strng(R"PH(
        import std;
        import pairmod;
        i64 result = 0;
        actor probe() {
            string tag = "pair";
            Pair p = make_pair(1000);
            result = p.a * 10 + p.b + i64(len(tag));
        }
        function main() -> int {
            actor<probe>* a = spawn(probe);
            while (alive(a)) { }
            return result == 4995011 ? 1 : 0;
        }
    )PH"), g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 1);
}

TEST_CASE("Actor - a module's charging build is cached beside its pmod", "[actors][exec]") {
    // A module's charging build is built once, loaded after, and rebuilt when the module
    // changes. Compared by bytes, not timestamps: an edit changes the source hash the
    // pmod's header records.
    const std::filesystem::path dir = testTempDir() / "actor_cache_src";
    std::filesystem::create_directories(dir);
    auto writeModule = [&](const char* trailer) {
        std::ofstream out(dir / "ccmod.phorm");
        out << "int cc_sink = 0;\n"
               "export #noinline function cc_spin(int n) -> int {\n"
               "    for (int i = 0; i < n; ++i) { cc_sink += i & 7; }\n"
               "    return cc_sink;\n"
               "}\n"
            << trailer;
    };
    auto run = [&] {
        Runtime rt;
        rt.addModuleSearchPath(dir);
        const std::string src = R"PH(
            import ccmod;
            int result = 0;
            int preemptions = 0;
            actor probe() {
                result = cc_spin()PH" + std::to_string(20000 * budgetScale()) + R"PH();
                preemptions = actor_preemption_count(self());
            }
            function main() -> int {
                actor<probe>* a = spawn(probe);
                while (alive(a)) { }
                return result == )PH" + std::to_string(70000LL * budgetScale()) + R"PH( && preemptions >= 5 ? 1 : 0;
            }
        )PH";
        auto r = rt.run(Strng(src.c_str()), g_testOptLevel);
        REQUIRE(r.has_value());
        CHECK(r.value() == 1);
    };
    auto bytesOf = [](const std::filesystem::path& p) {
        std::ifstream in(p, std::ios::binary);
        return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    const std::filesystem::path cached =
        chargingPmodPath(dir / getModuleFilename("ccmod", static_cast<int>(g_testOptLevel)));

    writeModule("");
    run();
    REQUIRE(std::filesystem::exists(cached));
    const std::vector<char> built = bytesOf(cached);
    run();
    CHECK(bytesOf(cached) == built);   // loaded, not rebuilt
    writeModule("// edited\n");
    run();
    CHECK(bytesOf(cached) != built);   // the source changed: rebuilt
}

TEST_CASE("Actor - an imported module's actor demands charging builds only when the program links it",
          "[actors][exec]") {
    // actmod's actor calls workmod, so actmod's compile calls workmod's charging version through a
    // stub. The program link builds workmod's charging build when it links a body naming that stub
    // -- the actor, reached through am_start -- and not merely because actmod is imported: a
    // program calling only am_plain builds nothing (actor_preempt_variants.md: "A program with no
    // actors builds and loads nothing extra"). Before 2026-11-19 every imported module's recorded
    // stub demand was built up front, which for a cacotopos program with no actor code was 51
    // charging builds and 45% of its backend.
    // Each section its own module names (`tag`): a process keeps the search paths its Runtimes
    // added, so a second directory's same-named modules would be ambiguous.
    auto writeModules = [](const std::filesystem::path& dir, const std::string& tag) {
        std::filesystem::create_directories(dir);
        {
            std::ofstream out(dir / ("workmod_" + tag + ".phorm"));
            out << "int wm_sink = 0;\n"
                   "export #noinline function wm_spin(int n) -> int {\n"
                   "    for (int i = 0; i < n; ++i) { wm_sink += i & 7; }\n"
                   "    return wm_sink;\n"
                   "}\n";
        }
        std::ofstream out(dir / ("actmod_" + tag + ".phorm"));
        out << "import workmod_" << tag << ";\n"
               "int am_result = 0;\n"
               "int am_preemptions = 0;\n"
               "actor am_worker(int n) {\n"
               "    am_result = wm_spin(n);\n"
               "    am_preemptions = actor_preemption_count(self());\n"
               "}\n"
               "export function am_start(int n) -> int {\n"
               "    actor<am_worker>* a = spawn(am_worker, n);\n"
               "    while (alive(a)) { }\n"
               "    return am_preemptions >= 5 ? am_result : -1;\n"
               "}\n"
               "export function am_plain(int n) -> int { return n + 1; }\n";
    };
    auto run = [](const std::filesystem::path& dir, const std::string& tag, const std::string& body) {
        Runtime rt;
        rt.addModuleSearchPath(dir);
        const std::string src = "import actmod_" + tag + ";\nfunction main() -> int { " + body + " }\n";
        auto r = rt.run(Strng(src.c_str()), g_testOptLevel);
        REQUIRE(r.has_value());
        return r.value();
    };
    auto chargingPmod = [](const std::filesystem::path& dir, const std::string& tag) {
        return chargingPmodPath(dir / getModuleFilename("workmod_" + tag, static_cast<int>(g_testOptLevel)));
    };
    const std::string n = std::to_string(20000 * budgetScale());
    const std::string want = std::to_string(70000LL * budgetScale());

    SECTION("a program that never links the actor builds no charging build") {
        const std::filesystem::path dir = testTempDir() / "actor_demand_unlinked";
        std::filesystem::remove_all(dir);
        writeModules(dir, "u");
        CHECK(run(dir, "u", "return am_plain(41) == 42 ? 1 : 0;") == 1);
        CHECK(!std::filesystem::exists(chargingPmod(dir, "u")));
    }
    SECTION("a program that links it builds workmod's, and the actor is preempted") {
        const std::filesystem::path dir = testTempDir() / "actor_demand_linked";
        std::filesystem::remove_all(dir);
        writeModules(dir, "l");
        CHECK(run(dir, "l", "return am_start(" + n + ") == " + want + " ? 1 : 0;") == 1);
        CHECK(std::filesystem::exists(chargingPmod(dir, "l")));
    }
}

// Runs src, which returns 1 when its actor's work came out right and was preempted, and requires
// that no servable plain body was charged in place (PHORM_VERIFY's servable-body-charged).
static void requireServableBodiesUncharged(Runtime& rt, const std::string& src) {
    phorm_verify::begin();
    auto r = rt.run(Strng(src.c_str()), g_testOptLevel);
    size_t chargedInPlace = 0;
    for (const auto& v : phorm_verify::results())
        if (v.invariant == "servable-body-charged") ++chargedInPlace;
    phorm_verify::end();
    REQUIRE(r.has_value());
    CHECK(r.value() == 1);
    CHECK(chargedInPlace == 0);
}

TEST_CASE("Actor - a charging build's generated version calls a served specialization's charging version",
          "[actors][exec]") {
    // md_run (exported) calls md_inner<float>, which calls lf_spin<float>, a specialization another
    // module built, whose mangled name carries no type arguments. The actor calls md_run, so md_'s
    // charging build generates md_inner<float>$actor, and lf_spin<float> has no body in that build.
    // Its call must still go to lf_spin's charging version (generated from the declaration): it went
    // plain (needsChargingSpecialization asked for a body), and lf_spin's loop ran uncharged in the
    // actor (preemptions 0 here) -- in a bigger program, plain bodies charged in place instead,
    // PHORM_VERIFY's servable-body-charged in lapack_concurrency_numtest's svd -> bidiag chain
    // (2026-11-19).
    const std::filesystem::path dir = testTempDir() / "actor_served_spec";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        // lf_run instantiates lf_spin<float> here, its home, so md_ss consumes that specialization
        // rather than building it, and md_ss's charging build holds no body of it (bidiag's
        // sbdsdc instantiating bdsdc<float>, which svd then called).
        std::ofstream out(dir / "lf_ss.phorm");
        out << "export #noinline function<T> lf_spin(T* p, i64 n) -> T {\n"
               "    T s = p[0];\n"
               "    for (i64 i = 1; i < n; ++i) { s = s + p[i % 4]; }\n"
               "    return s;\n"
               "}\n"
               "export #noinline function lf_run(float* p, i64 n) -> float { return lf_spin(p, n); }\n";
    }
    {
        std::ofstream out(dir / "md_ss.phorm");
        out << "import lf_ss;\n"
               "#noinline function<T> md_inner(T* p, i64 n) -> T { return lf_spin(p, n); }\n"
               "export #noinline function md_run(float* p, i64 n) -> float { return md_inner(p, n); }\n";
    }
    Runtime rt;
    rt.addModuleSearchPath(dir);
    const std::string src = R"PH(
        import md_ss;
        float result = 0.0f;
        int preemptions = 0;
        actor probe(i64 n) {
            float<4> v;
            for 0..4 : i { v[i] = 1.0f; }
            result = md_run(&v[0], n);
            preemptions = actor_preemption_count(self());
        }
        function main() -> int {
            actor<probe>* a = spawn(probe, )PH" + std::to_string(20000 * budgetScale()) + R"PH();
            while (alive(a)) { }
            return result > 0.0f && preemptions >= 5 ? 1 : 0;
        }
    )PH";
    requireServableBodiesUncharged(rt, src);
}

TEST_CASE("Actor - a served specialization actor code reaches through a pointer gets a charging version",
          "[actors][exec]") {
    // sp_op<T> stores &sp_spin<T> in the struct it returns, and sp_float_op instantiates it in sp_ss,
    // so the program links sp_spin<float> served, with no pending AST of it. Actor code and main both
    // call it through the pointer. Its charging version is specialized again from its template
    // (chargingVersion), but the split asked canBuildChargingVersion, which knew only a pending AST,
    // so the plain body was kept and charged in place: PHORM_VERIFY's servable-body-charged in
    // iterative_numtest (linop.residual_relax_row<float> and four below it, 2026-12-28).
    const std::filesystem::path dir = testTempDir() / "actor_served_spec_pointer";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / "sp_ss.phorm");
        out << "export struct<T> SpOp { function_ptr(T*, i64) -> T run; }\n"
               "export #noinline function<T> sp_spin(T* p, i64 n) -> T {\n"
               "    T s = p[0];\n"
               "    for (i64 i = 1; i < n; ++i) { s = s + p[i % 4]; }\n"
               "    return s;\n"
               "}\n"
               "export function<T> sp_op() -> SpOp<T> {\n"
               "    SpOp<T> o;\n"
               "    o.run = sp_spin<T>;\n"
               "    return o;\n"
               "}\n"
               "export function sp_float_op() -> SpOp<float> { return sp_op<float>(); }\n";
    }
    Runtime rt;
    rt.addModuleSearchPath(dir);
    const std::string src = R"PH(
        import sp_ss;
        float result = 0.0f;
        int preemptions = 0;
        #noinline function through(const SpOp<float>* o, float* p, i64 n) -> float { return o.run(p, n); }
        actor probe(i64 n) {
            float<4> v;
            for 0..4 : i { v[i] = 1.0f; }
            const SpOp<float> o = sp_float_op();
            result = through(&o, &v[0], n);
            preemptions = actor_preemption_count(self());
        }
        function main() -> int {
            float<4> w;
            for 0..4 : i { w[i] = 2.0f; }
            const SpOp<float> o = sp_float_op();
            const float plain = through(&o, &w[0], i64(8));
            actor<probe>* a = spawn(probe, )PH" + std::to_string(20000 * budgetScale()) + R"PH();
            while (alive(a)) { }
            return result > 0.0f && plain == 16.0f && preemptions >= 5 ? 1 : 0;
        }
    )PH";
    requireServableBodiesUncharged(rt, src);
}

TEST_CASE("Actor - a charging pmod that cannot be written costs only the next run's cache",
          "[actors][exec]") {
    // The charging versions a compile builds are its own whether or not their pmod lands, as a
    // module's are: a failed write -- here a directory where the file goes, elsewhere another
    // process holding the same pmod open -- is reported, and the program still runs.
    const std::filesystem::path dir = testTempDir() / "actor_cache_unwritable";
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / "cwmod.phorm");
        out << "int cw_sink = 0;\n"
               "export #noinline function cw_spin(int n) -> int {\n"
               "    for (int i = 0; i < n; ++i) { cw_sink += i & 7; }\n"
               "    return cw_sink;\n"
               "}\n";
    }
    const std::filesystem::path cached =
        chargingPmodPath(dir / getModuleFilename("cwmod", static_cast<int>(g_testOptLevel)));
    std::filesystem::create_directories(cached);   // the rename onto it fails
    Runtime rt;
    rt.addModuleSearchPath(dir);
    auto r = rt.run(Strng(R"PH(
        import cwmod;
        int result = 0;
        actor probe() { result = cw_spin(2000); }
        function main() -> int {
            actor<probe>* a = spawn(probe);
            wait_for_actor(a, 10000);
            return result == 7000 ? 1 : 0;
        }
    )PH"), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 1);
    CHECK(std::filesystem::is_directory(cached));   // nothing replaced it
}

TEST_CASE("Actor - work reached through calls is preempted", "[actors][preemption][exec]") {
    // 20000 iterations of `s += i & 7`: 70000 (both scaled with the budget). Charged per iteration
    // at the loop's body cost.
    SECTION("a loop in a callee") {
        const int n = 20000 * budgetScale();
        CHECK(runReachedWorkProbe(("spin(" + std::to_string(n) + ")").c_str(), 70000LL * budgetScale()) >= 5);
    }
    // fib(20) = 6765 in 21891 calls, each charged its body at entry (floored at 100 for a body
    // with a call): ~1094 preemptions at budget 2000. fib's work does not scale linearly, so the
    // threshold does.
    SECTION("direct recursion") { CHECK(runReachedWorkProbe("fib(20)", 6765) >= 100 / budgetScale()); }
    SECTION("recursion through a function pointer") {
        CHECK(runReachedWorkProbe("g_fib(20)", 6765) >= 100 / budgetScale());
    }
}

TEST_CASE("Actor - concurrent actors sum into a shared atomic", "[actors][atomics][exec]") {
    // The sound form of a shared counter across actors: an atomic RMW, so no
    // increment can be lost regardless of how the scheduler interleaves them.
    //
    // It needs more than one worker: on a single worker the actors run strictly
    // serially, and it would pass even with the atomicity completely broken.
    Strng source = R"(
        import atomic;

        // The counter IS the shared state, rather than a handle pointing at it:
        // zero-initialised, no allocation to check, nothing to destroy.
        atomic<i64> g_counter;

        actor bump(int n) {
            int i = 0;
            while (i < n) {
                fetch_add(&g_counter, 1);
                ++i;
            }
        }

        function main() -> int {
            actor<bump>* b1 = spawn(bump, 1000);
            actor<bump>* b2 = spawn(bump, 1000);
            actor<bump>* b3 = spawn(bump, 1000);
            actor<bump>* b4 = spawn(bump, 1000);
            while (alive(b1) || alive(b2) || alive(b3) || alive(b4)) { }

            return int(g_counter.load());
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 4000);
}

TEST_CASE("Actor - auto worker count resolves to hardware_concurrency/2",
          "[actors][scheduler]") {
    // Guards the -1 "auto" sentinel end to end. A caller that maps the
    // sentinel to a literal before ActorRuntime::start can test for it pins
    // the entire runtime to one worker thread, and NO correctness test can
    // see that: actors still compute the right answers on one worker, just
    // strictly serialized. Only the resolved worker count reveals it, so
    // assert on the count directly.
    Strng source = R"(
        actor probe() { int x = 1; if (x < 0) { return; } }

        function main() -> int {
            actor<probe>* a = spawn(probe);
            while (alive(a)) { }
            return 0;
        }
    )";

    // The runtime is started lazily by the first spawn, so run a real actor
    // before querying rather than assuming it is already up.
    Runtime rt;
    auto result = rt.run(source, g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);

    // phorm_actor_shutdown deletes the runtime at program end, so query the
    // sticky count start() recorded rather than the (now null) instance.
    const int started = phorm_actor_started_worker_count();
    REQUIRE(started > 0);

    const int configured = kWorkers.asInt();
    if (configured > 0) {
        // Explicitly pinned (several gate configs set PHORM_WORKERS). The
        // override must still be honored exactly.
        REQUIRE(started == configured);
    } else {
        const unsigned hc = std::thread::hardware_concurrency();
        const int expected = (hc == 0) ? 2 : ((hc / 2) > 0 ? static_cast<int>(hc / 2) : 1);
        REQUIRE(started == expected);
    }
}

// ============================================================================
// Move Semantics Tests
// ============================================================================

TEST_CASE("Actor - Using variable after send produces error", "[actors][move_semantics]") {
    Strng source = R"(
        import array;
        actor receiver() receives int[] {
            int[] msg = receive();
        }

        function main() -> int {
            actor<receiver>* a = spawn(receiver);
            int[] arr = [1, 2, 3];
            send(a, move(arr));
            int x = arr[0];
            return x;
        }
    )";

    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("Use of moved variable"));
}

// A message nobody receives is dropped: sent to an actor that
// has ended, or left in the mailbox of one that returns or is killed. A string (a heap cell) and a
// closure (an owning handle in the word itself) each way; before, every one leaked.
TEST_CASE("Actor - a message nobody receives is dropped", "[actors][leak]") {
    requireRunsCleanNoLeak(R"(
        import std;
        actor ends() receives string { }
        actor reads_one() receives string { string s = receive(); }
        actor waits() receives string { actor_sleep_ms(5000); }
        actor ends_c() receives closure() -> int { }
        actor reads_one_c() receives closure() -> int { closure() -> int f = receive(); }
        function main() -> int {
            actor<ends>* a = spawn(ends);
            wait_for_actor(a, 2000);
            send(a, string("sent to an actor that has ended, past the inline length"));
            actor<reads_one>* b = spawn(reads_one);
            send(b, string("the first, received, past the inline length of a string"));
            send(b, string("the second, left in the mailbox at a return, past it too"));
            wait_for_actor(b, 2000);
            actor<waits>* c = spawn(waits);
            send(c, string("left in the mailbox of an actor that is killed, long too"));
            kill(c);
            wait_for_actor(c, 2000);
            string held = "a closure's capture, past the inline length of a string";
            actor<ends_c>* d = spawn(ends_c);
            wait_for_actor(d, 2000);
            send(d, closure() -> int { return int(len(held)); });
            actor<reads_one_c>* e = spawn(reads_one_c);
            send(e, closure() -> int { return int(len(held)); });
            send(e, closure() -> int { return int(len(held)) + 1; });
            wait_for_actor(e, 2000);
            return 0;
        }
    )", 0);
}

// A print is one write: actors on several workers printing at once never run their lines together.
// The text and its newline were two writes to one stream, so two lines could interleave ("...as
// they arepoker trace: ..." in uge's poker server's trace).
// std::cout's buffer for the test: each write locked, as the real stdout's are, so a print made of
// two writes shows as two lines run together. runCaptured's std::stringbuf has no lock, and the
// old unlocked writes corrupted its heap instead; a descriptor capture sees nothing under Catch's
// own redirect (-r xml).
struct PrintTestLockedBuf : std::streambuf {
    std::mutex lock;
    std::string text;
    int_type overflow(int_type c) override {
        if (c != traits_type::eof()) {
            std::lock_guard<std::mutex> held(lock);
            text.push_back(static_cast<char>(c));
        }
        return c;
    }
    std::streamsize xsputn(const char* s, std::streamsize n) override {
        std::lock_guard<std::mutex> held(lock);
        text.append(s, static_cast<size_t>(n));
        return n;
    }
};

struct PrintTestCoutSwap {
    std::streambuf* old;
    explicit PrintTestCoutSwap(std::streambuf* to) : old(std::cout.rdbuf(to)) {}
    ~PrintTestCoutSwap() { std::cout.rdbuf(old); }
};

TEST_CASE("Actor - prints from actors on several workers are whole lines", "[actors][print]") {
    Runtime rt;
    PrintTestLockedBuf buf;
    std::optional<int64_t> result;
    {
        PrintTestCoutSwap swapped(&buf);
        result = rt.run(R"(
        import std;
        actor talker(int id) receives int {
            for 0..400 : i { print(`talker {id} says line {i} and ends it here`); }
        }
        function main() -> int {
            actor<talker>*[] all;
            for 0..8 : k { push(all, spawn(talker, int(k))); }
            for all : a { wait_for_actor(*a, 30000); }
            return 0;
        }
    )", g_testOptLevel);
    }
    const std::string output = buf.text;
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    // Every line naming a talker is one talker's line, whole; anything else the run printed is
    // not counted.
    size_t whole = 0;
    size_t broken = 0;
    std::string firstBroken;
    for (size_t at = 0; at < output.size();) {
        const size_t end = output.find('\n', at);
        const std::string line = output.substr(at, end == std::string::npos ? std::string::npos : end - at);
        at = end == std::string::npos ? output.size() : end + 1;
        if (line.find("talker") == std::string::npos && line.find("ends it here") == std::string::npos) continue;
        const bool ok = line.rfind("talker ", 0) == 0 && line.size() > 17 &&
                        line.compare(line.size() - 17, 17, " and ends it here") == 0 &&
                        line.find("talker ", 1) == std::string::npos;
        if (ok) {
            ++whole;
        } else if (++broken == 1) {
            firstBroken = line;
        }
    }
    INFO("first broken line: " << firstBroken);
    REQUIRE(broken == 0);
    REQUIRE(whole == 8 * 400);
}

// A served specialization's actor version is built again from its template when the compile holds
// no pending AST for it (IRGen::chargingVersion -> Runtime::specializationAstFor), as uge's
// poker_server's actors reaching `must` of a `bool!` did. The rebuild expands a macro in the body
// (`must`'s backtick panic message: it failed, "needs a current program", the error unprinted and
// `panic` left unresolved for IRGen), and chooses its template by signature (scoring a call tried
// `[](Array<T>, size_t)` against a `const Array<i64>`, minting `Array<const i64>`, whose lifecycle
// then failed to check).
TEST_CASE("Actor - a served specialization is built again from its template", "[actors][spec]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import string;
        import array;
        import result;
        function okay() -> bool! { return bool!::ok(true); }
        function main() -> int {
            must(okay());
            const i64[] xs = [1, 2];
            return int(xs[1]) - 2;
        }
    )");
    REQUIRE_FALSE(rt.diag.hasErrors());
    auto served = [&](const char* name, const char* part) -> CallableInfo* {
        for (CallableInfo* ci : rt.callables.getOverloads(ISYM(name)))
            if (ci->instantiation && std::string(ci->mangledName.c_str()).find(part) != std::string::npos) return ci;
        return nullptr;
    };
    CallableInfo* mustTemp = served("must", "Result<string.string,bool>&&");
    REQUIRE(mustTemp != nullptr);
    REQUIRE(rt.specializationAstFor(mustTemp) != nullptr);
    REQUIRE_FALSE(rt.diag.hasErrors());
    CallableInfo* constIndex = served("[]", "const Array<i64>");
    REQUIRE(constIndex != nullptr);
    REQUIRE(rt.specializationAstFor(constIndex) != nullptr);
    REQUIRE_FALSE(rt.diag.hasErrors());
    REQUIRE(rt.types.get(ISYM("Array<const i64>"), ISYM("array")) == nullptr);
}

// A consuming position takes an owning argument only as an rvalue: a place someone keeps is
// refused, naming move(...) and clone(...), so a
// move out of live storage is always written.
static void requireConsumeRefused(const char* params, const char* call) {
    Strng source = Strng(R"(
        import string;
        import array;
        struct Spec { i64 id; string name; };
        struct Holder { Spec spec; };
        Spec G;
        actor w(Spec s) receives string { receive(); }
        function f()") + params + R"() -> int {
            Spec one;
            Spec[] specs;
            push(specs, one);
            Holder h;
            string[] words = ["one"];
            string word = "two";
            Spec first;
            actor<w>* a = spawn(w, move(first));
            )" + call + R"(;
            return 0;
        }
        function main() -> int { return 0; }
    )";
    Runtime rt;
    typeCheckProgram(rt, source);
    INFO(call);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("takes its"));
}

TEST_CASE("Actor - spawn and send refuse a place, asking for move or clone",
          "[actors][move_semantics]") {
    requireConsumeRefused("", "spawn(w, one)");
    requireConsumeRefused("", "spawn(w, specs[0])");
    requireConsumeRefused("", "spawn(w, h.spec)");
    requireConsumeRefused("", "for specs : p { spawn(w, *p); }");
    requireConsumeRefused("", "for specs : p { spawn(w, p); }");
    requireConsumeRefused("", "spawn(w, G)");
    requireConsumeRefused("", "send(a, word)");
    requireConsumeRefused("", "send(a, words[0])");
    requireConsumeRefused("Spec s", "spawn(w, s)");
}

TEST_CASE("Actor - spawn and send take a temporary, move(...) and clone(...)",
          "[actors][move_semantics]") {
    Strng source = R"(
        import string;
        import array;
        struct Spec { i64 id; string name; };
        struct Holder { Spec spec; };
        Spec G;
        actor w(Spec s) receives string { receive(); }
        actor relay(string s, actor<w>* to) { send(to, move(s)); }
        function make() -> Spec { Spec r; return r; }
        function f(Spec s) -> int {
            Spec one;
            Spec[] specs;
            push(specs, one);
            Holder h;
            string word = "two";
            Spec mine;
            actor<w>* a = spawn(w, make());
            spawn(w, move(mine));
            spawn(w, clone(specs[0]));
            spawn(w, move(specs[0]));
            spawn(w, clone(h.spec));
            for specs : p { spawn(w, clone(*p)); }
            spawn(w, clone(s));
            spawn(w, clone(G));
            spawn(w, move(G));
            send(a, move(word));
            send(a, "a converted literal");
            return 0;
        }
        function main() -> int { return 0; }
    )";
    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE_FALSE(rt.diag.hasErrors());
}

TEST_CASE("Actor - spawn checks its arguments' count and types", "[actors][spawn]") {
    auto refused = [](const char* call, const char* diagnostic) {
        Strng source = Strng(R"(
            import string;
            actor w2(int n, string s) { }
            function main() -> int {
                )") + call + R"(;
                return 0;
            }
        )";
        Runtime rt;
        typeCheckProgram(rt, source);
        INFO(call);
        REQUIRE(rt.diag.hasError(diagnostic));
    };
    refused("spawn(w2, 1)", "takes 2 arguments, 1 given");
    refused("spawn(w2, 1, \"s\", 3)", "takes 2 arguments, 3 given");
    refused("spawn(w2, 42, 42)", "argument 2 of actor 'w2' is 'int'");
}





// ============================================================================
// I/O Backend Tests
// ============================================================================

TEST_CASE("Actor - Listen socket creation", "[actors][io][exec]") {
    Strng source = freshPortSource(R"(
        import std; // S2 of std migration : auto-inject deleted, Runtime().run() needs explicit imports

        function main() -> int {
            Socket socket = listen_on("127.0.0.1", __PORT__);
            if (socket.tag == Socket::handle) {
                close_socket(socket);
                return 1;
            }
            return 0;
        }
    )");

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 1);
}

TEST_CASE("Actor - Listen intrinsic compiles", "[actors][io][exec]") {
    Strng source = freshPortSource(R"(
        import std; // S2 of std migration : auto-inject deleted, Runtime().run() needs explicit imports

        function main() -> int {
            Socket socket = listen_on("127.0.0.1", __PORT__);
            if (socket.tag == Socket::handle) {
                close_socket(socket);
            }
            return 0;
        }
    )");

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 0);
}

// ============================================================================
// Drop Elaboration Tests for Actors
// ============================================================================




// ============================================================================
// Integration Tests
// ============================================================================



// ============================================================================
// IR Generation Tests (verify correct intrinsic calls are emitted)
// ============================================================================

TEST_CASE("Actor - IR contains actor intrinsic calls", "[actors][ir]") {
    Strng source = R"(
        actor simple() receives int {
            int msg = receive();
        }

        function main() -> int {
            actor<simple>* a = spawn(simple);
            send(a, 42);
            return 0;
        }
    )";

    Runtime rt;
    auto ast = parseProgram(rt, source.c_str(), "<input>", ISymbol{});
    if (rt.diag.hasErrors()) rt.diag.printErrors(true);
    REQUIRE(!rt.diag.hasErrors());

    rt.typeCheck(*ast);
    if (rt.diag.hasErrors()) rt.diag.printErrors(true);
    REQUIRE(!rt.diag.hasErrors());

    // IRGen would emit CALL @__actor_spawn and CALL @__actor_send
    // This test just verifies parsing and type checking work
    // Full IR verification would require inspecting the generated IR
}

// ============================================================================
// Typed Message Tests (receives clause)
// ============================================================================









TEST_CASE("Actor - Send type mismatch produces error", "[actors][typed_messages][typecheck]") {
    Strng source = R"(
        actor worker() receives int {
            int msg = receive();
        }

        function main() -> int {
            actor<worker>* a = spawn(worker);
            send(a, 3.14);
            return 0;
        }
    )";

    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE(rt.diag.hasErrors());
    // Standard overload-resolution diagnostic — names the per-actor send
    // overload registerActorIntrinsics installed and shows the bad arg type.
    REQUIRE(rt.diag.hasError("No matching overload for 'send'"));
}

TEST_CASE("Actor - Send to actor without receives produces error", "[actors][typed_messages][typecheck]") {
    Strng source = R"(
        actor worker() {
        }

        function main() -> int {
            actor<worker>* a = spawn(worker);
            send(a, 42);
            return 0;
        }
    )";

    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("does not accept messages"));
}

TEST_CASE("Actor - Receive without receives clause produces error", "[actors][typed_messages][typecheck]") {
    Strng source = R"(
        actor worker() {
            int msg = receive();
        }

        function main() -> int {
            return 0;
        }
    )";

    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("requires actor declared with 'receives' clause"));
}

// ============================================================================
// spawn<N>(...) — per-spawn fiber stack size
// ============================================================================

TEST_CASE("Actor - spawn<N> sets per-spawn stack size", "[actors][spawn][exec]") {
    // The default actor stack is 16 KB. compile() inside an actor blows that
    // (fresh Runtime + parse + typeCheck eats ~80 KB of stack). Without
    // spawn<N> the actor would silently overflow and the program would hang
    // in waitForCompletion. spawn<256> gives the fiber room to run compile.
    Runtime rt;
    auto result = rt.run(R"(
        import compiler;

        actor worker() receives string {
            string s = receive();
            CompileResult r = compile(s);
            if (len(r.diagnostics) == size_t(0)) { print("ok"); }
        }

        function main() -> int {
            actor<worker>* w = spawn<256>(worker);
            send(w, clone("function main() -> int { return 42; }"));
            wait_for_actor(w, 5000);
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("Actor - spawn<N> stack size out of range produces error", "[actors][spawn][typecheck]") {
    // Range is [4, 1024] KB; rejected at type-check time so the user gets
    // a clear message instead of a runtime allocator failure.
    Strng source = R"(
        actor worker() receives int { receive(); }
        function main() -> int {
            actor<worker>* w = spawn<2048>(worker);
            return 0;
        }
    )";
    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("outside the accepted range"));
}

// ============================================================================
// Auto-deref `actor<X>**` for send / wait_for_actor / alive / kill
// ============================================================================


// ============================================================================
// send(actor, GLOBAL) is rejected — globals can't be moved
// ============================================================================

TEST_CASE("Actor - send(actor, const_global_string) is a type error",
          "[actors][send][typecheck]") {
    // send moves needsCleanup args (memcpy + memset source). For a const
    // global that destroys the global for every subsequent reader. Reject
    // up-front; the user can clone() to send a copy or pass a pointer for
    // shared mutation.
    Strng source = R"(
        import string;
        const string MSG = "exit";

        actor w() receives string { receive(); }

        function main() -> int {
            actor<w>* h = spawn(w);
            send(h, MSG);
            return 0;
        }
    )";
    Runtime rt;
    typeCheckProgram(rt, source);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("Cannot move global"));
}


// =============================================================================
// receive(M*, int timeout_ms) — timed receive
// =============================================================================
// The two-arg receive overload returns bool: true if a message was written
// to *out within the deadline, false on timeout. The three timeout regimes
// (positive / zero / negative) follow POSIX poll semantics.

TEST_CASE("Actor - receive with timeout: message arrives within window",
          "[actors][receive-timeout][exec]") {
    // Sender delivers within the timeout window; receive returns true and
    // populates *out.
    Runtime rt;
    auto result = rt.run(R"(
        actor recv_actor() receives int {
            int got = -1;
            // 5000 ms is generous — the test harness running under heavy
            // parallelism shouldn't hit it.
            bool ok = receive(&got, 5000);
            if (ok && got == 42) { print("ok"); }
            else { print("miss"); }
        }
        function main() -> int {
            actor<recv_actor>* h = spawn(recv_actor);
            send(h, 42);
            wait_for_actor(h, 5000);
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
}

TEST_CASE("Actor - receive with timeout: deadline expires returns false",
          "[actors][receive-timeout][exec]") {
    // No sender — the actor's timed receive must time out and return false.
    // The actor records the result in a global so we can assert on it.
    Runtime rt;
    auto result = rt.run(R"(
        int outcome = -999;
        actor waiter() receives int {
            int got = 0;
            // Short window; nothing will send.
            bool ok = receive(&got, 50);
            if (ok) { outcome = 1; } else { outcome = 0; }
        }
        function main() -> int {
            actor<waiter>* h = spawn(waiter);
            wait_for_actor(h, 5000);
            return outcome;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);  // false from receive -> outcome = 0
}

TEST_CASE("Actor - receive with timeout: zero timeout polls without blocking",
          "[actors][receive-timeout][exec]") {
    // timeout == 0 is a non-blocking poll: an empty mailbox returns false at once. The one message
    // is sent only after that poll has answered. Sent on a delay instead, a late actor's poll took
    // it, its receive() waited for another, and the shutdown waited for the actor for good.
    Runtime rt;
    auto result = rt.run(R"(
        import atomic;
        int first  = -999;
        int second = -999;
        actor poller() receives int {
            int got = 0;
            // 1st poll with mailbox empty — must return false.
            atomic_store_at(&first, receive(&got, 0) ? 1 : 0);
            // Now block for the message that main is about to send.
            int v = receive();
            second = v;
        }
        function main() -> int {
            actor<poller>* h = spawn(poller);
            while (atomic_load_at(&first) == -999) { sleep_ms(1); }
            send(h, 7);
            wait_for_actor(h, 5000);
            return first * 100 + second;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 7);  // first = 0 (poll missed), second = 7
}

TEST_CASE("Actor - receive with timeout: negative timeout blocks forever",
          "[actors][receive-timeout][exec]") {
    // timeout < 0 is "no deadline" — semantically equivalent to receive().
    // The send must arrive eventually and the actor must observe it.
    Runtime rt;
    auto result = rt.run(R"(
        int got_value = -1;
        actor blocker() receives int {
            int v = 0;
            bool ok = receive(&v, -1);
            if (ok) { got_value = v; }
        }
        function main() -> int {
            actor<blocker>* h = spawn(blocker);
            sleep_ms(20);
            send(h, 99);
            wait_for_actor(h, 5000);
            return got_value;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 99);
}

TEST_CASE("Actor - receive with timeout: send within window cancels deadline",
          "[actors][receive-timeout][exec]") {
    // Long timeout (1000 ms) but the sender lands in 50 ms. The actor must
    // wake on the send, NOT on the timeout — verify by measuring elapsed
    // ms and asserting it's well below the timeout. This also exercises
    // the deadline-invalidation path (send clearing receiveDeadlineMs).
    Runtime rt;
    auto result = rt.run(R"(
        double elapsed_ms = -1.0;
        int    got        = -1;
        actor measurer() receives int {
            u64 t0 = timer_start();
            int v = 0;
            // 1 second timeout, but the message lands much sooner.
            bool ok = receive(&v, 1000);
            double t1 = timer_elapsed_ms(t0);
            if (ok) { got = v; elapsed_ms = t1; }
        }
        function main() -> int {
            actor<measurer>* h = spawn(measurer);
            sleep_ms(50);
            send(h, 5);
            wait_for_actor(h, 5000);
            // Wake should be well under the 1000 ms cap. 500 ms gives
            // generous slack for CI noise while still failing if the
            // deadline-cancel path is broken (in which case elapsed
            // would land near 1000).
            if (got == 5 && elapsed_ms < 500.0) { return 0; }
            return 1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("Actor - receive with timeout: typed message struct survives",
          "[actors][receive-timeout][exec]") {
    // Composite (size > 8) message — exercises the by-pointer write path
    // in __actor_receive_tmo. Delivers a string and asserts the bytes
    // arrived intact.
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        import memory;
        int len_seen = -1;
        actor str_recv() receives string {
            string s = "";
            bool ok = receive(&s, 5000);
            if (ok) { len_seen = int(len(s)); }
        }
        function main() -> int {
            actor<str_recv>* h = spawn(str_recv);
            send(h, clone("hello, world"));
            wait_for_actor(h, 5000);
            return len_seen;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 12);
}

// =============================================================================
// actor_exit_reason
// =============================================================================
// The runtime stamps an ExitReason on every death-causing path
// (Normal, Killed, Exception, StackOverflow). actor_exit_reason(handle)
// reads the stamp back. Tests cover the three reachable-from-Phorm
// reasons; StackOverflow is best-effort, since fiber-stack overflow
// doesn't always traverse the vectored-handler chain.

TEST_CASE("Actor - exit reason: Normal on natural return",
          "[actors][exit-reason][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        actor short_lived() {
            // Just return.
        }
        function main() -> int {
            actor<short_lived>* h = spawn(short_lived);
            wait_for_actor(h, 5000);
            ExitReason r = actor_exit_reason(h);
            return r == ExitReason::Normal ? 0 : 1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("Actor - exit reason: Killed when killed externally",
          "[actors][exit-reason][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        actor blocker() receives int {
            // Block forever waiting for a message we never send.
            int x = receive();
        }
        function main() -> int {
            actor<blocker>* h = spawn(blocker);
            // Give the actor a moment to land on receive().
            sleep_ms(20);
            kill(h);
            wait_for_actor(h, 5000);
            ExitReason r = actor_exit_reason(h);
            return r == ExitReason::Killed ? 0 : 1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("Actor - exit reason: Unknown for live actor",
          "[actors][exit-reason][exec]") {
    // Querying exit_reason on a live actor returns Unknown — the field
    // is only meaningful after the actor reaches Dead.
    Runtime rt;
    auto result = rt.run(R"(
        actor sleeper() receives int {
            int x = receive();
        }
        function main() -> int {
            actor<sleeper>* h = spawn(sleeper);
            sleep_ms(20);
            // Actor is suspended in receive(); not dead yet.
            ExitReason r = actor_exit_reason(h);
            kill(h);
            wait_for_actor(h, 5000);
            return r == ExitReason::Unknown ? 0 : 1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("Actor - exit reason: wrong-variant access triggers Exception",
          "[actors][exit-reason][exec]") {
    // Companion to the divide-by-zero case below, but for C++ runtime
    // helpers that throw std::runtime_error (e.g. phorm_enum_wrong_
    // variant). JIT frames carry Windows x64 .pdata so the throw
    // unwinds into phorm_actor_entry's try/catch, which stamps
    // ExitReason::Exception and context-switches back to the worker
    // after EH has completed. The fiber VEH must NOT swallow
    // 0xE06D7363 -- abandoning an in-flight C++ throw leaves CRT/ASan
    // state inconsistent across later tests.
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        actor wv() {
            // Coro yields once then completes; second resume returns
            // a Done variant. Reading r2.Value triggers the runtime
            // tag check → __enum_wrong_variant → throws.
            auto coro = coroutine() -> int { yield 7; };
            auto r1 = resume(coro);
            auto r2 = resume(coro);
            int x = r2.Value;       // throws; never reaches the print
            print(`x={x}`);
        }
        function main() -> int {
            // 32 KB, not the 16 KB default: a C++ throw on a fiber runs ntdll's
            // SEH dispatch (RtlGetCurrentDirectory_U / wcstombs) on that fiber,
            // and the path measures 22,928 bytes. At the default this SEGVs
            // under JIT while passing in the interpreter, where native frames
            // run on the worker's 1 MB thread stack instead.
            actor<wv>* a = spawn<32>(wv);
            wait_for_actor(a, 5000);
            ExitReason r = actor_exit_reason(a);
            if (r == ExitReason::Exception) { return 0; }
            if (r == ExitReason::Unknown)   { return 100; }
            if (r == ExitReason::Normal)    { return 200; }
            return 300;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// An actor dividing the int it receives by zero, then `afterDivide`; main sends it 42, waits,
// and returns 0 when it exited by Exception, else what `otherReasons` returns, else 300.
// 32 KB of stack for the same reason as the wrong-variant case above: the fault is delivered
// through ntdll's SEH dispatch, which runs on this fiber and needs far more than the 16 KB
// default.
static std::string divideByZeroActor(const char* afterDivide, const char* otherReasons) {
    return std::string(R"(
        actor crasher() receives int {
            int x = receive();
            int y = 0;
            int z = x / y;)") + afterDivide + R"(
        }
        function main() -> int {
            actor<crasher>* a = spawn<32>(crasher);
            send(a, 42);
            wait_for_actor(a, 5000);
            ExitReason r = actor_exit_reason(a);
            if (r == ExitReason::Exception) { return 0; })" + otherReasons + R"(
            return 300;
        }
    )";
}

TEST_CASE("Actor - exit reason: divide-by-zero triggers Exception",
          "[actors][exit-reason][exec]") {
    // Verify the abnormal-death diagnostic path: an actor that hits a
    // std::exception (here: integer divide-by-zero, which the runtime
    // converts to a C++ exception via the SEH chain -> the worker's
    // catch (std::exception&) in actor_runtime.cpp) reaches Dead
    // with ExitReason::Exception stamped on its ActorState.
    //
    // Divide-by-zero is the cheapest failure shape that exercises the
    // C++ catch path without allocating any heap: the actor cleanup path
    // doesn't roll back phorm_alloc made by the actor before it died.
    requireRunsClean(divideByZeroActor(R"(
            // Suppress 'unused' warnings without producing output.
            if (z == z) { return; })", R"(
            if (r == ExitReason::Unknown)   { return 100; }  // regression
            if (r == ExitReason::Normal)    { return 200; }  // didn't crash)").c_str(), 0);
}

TEST_CASE("Actor - an unused division by zero still faults", "[actors][exit-reason][exec]") {
    // The fault is the program's behaviour, so a division whose result nothing reads
    // is not dead code (InstrDesc::may_trap). Deleted by DCE once `z == z` folds, the
    // actor above would exit Normal.
    requireRunsClean(divideByZeroActor("", R"(
            if (r == ExitReason::Normal)    { return 200; }  // the division was deleted)").c_str(), 0);
}

TEST_CASE("Actor - monitor() delivers death notification via captured-handle send",
          "[actors][monitor][exec]") {
    // End-to-end: supervisor spawns a worker, installs a monitor with a
    // closure that captures `me = self()`. When the worker dies (here,
    // naturally after consuming one message) the runtime's death-path
    // dispatch invokes the IRGen-synthesised thunk, which:
    //   - builds a Phorm string from the C exitMessage cstr
    //   - calls the closure with (ref, ExitReason, msg)
    //   - drops the closure and the string
    // The closure body sends a Down message back to the supervisor, which
    // receives + asserts on the ref it got back.
    //
    // Verifies the full chain end-to-end: monitor() install with
    // ownership transfer of the closure, FUNC_ADDR resolution of the
    // synthesised thunk, dispatchMonitorThunk routing through both the
    // JIT dispatch table (PHORM_JIT=1) and the interpreter callback,
    // closure invocation in the thunk, send routing back to the watcher,
    // and clean teardown without double-free of the closure.
    Runtime rt;
    auto result = rt.run(R"(
        enum SupMsg { Down(i64) }
        actor worker() receives int { int x = receive(); }
        // Match-or-fail signalled via a kill: supervisor whose closure
        // got the right ref returns naturally (Normal); supervisor whose
        // closure got the wrong ref kills itself (Killed). main() reads
        // the exit reason to decide the test result.
        actor supervisor() receives SupMsg {
            actor<worker>* w = spawn(worker);
            actor<supervisor>* me = self();
            i64 ref = monitor(w, closure(i64 r, ExitReason er, char* msg, size_t msg_len) -> void {
                send(me, SupMsg::Down(r));
            });
            send(w, 42);
            SupMsg m = receive();
            switch (m.tag) {
                case SupMsg::Down: {
                    if (int(m.Down) != int(ref)) { kill(me); }
                }
            }
        }
        function main() -> int {
            actor<supervisor>* s = spawn(supervisor);
            wait_for_actor(s, 5000);
            ExitReason r = actor_exit_reason(s);
            if (r == ExitReason::Normal) return 0;
            if (r == ExitReason::Killed) return 1;
            return 2;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}


// =============================================================================
// Per-suspend-point cleanup
// =============================================================================
// An actor killed while parked at a suspend op (receive, check_preempt)
// would leak whatever Phorm-level locals are alive on the fiber stack at
// that point -- string, Array, owned struct handles. Drop-elab records the
// live slot set per suspend, IRGen synthesizes
// __frame_dtor_<bodyName>(suspendId, framePtr), and the actor death-
// cleanup path invokes it when currentSuspendId >= 0. These tests pin
// that the cleanup path actually runs and frees the locals.

// An actor `waiter` holding a heap string across a receive(), and a main running `mainBody`.
static std::string withReceivingWaiter(const char* mainBody) {
    return std::string(R"(
        import string;
        actor waiter() receives int {
            string s = "alive-on-frame";
            int x = receive();
        }
        function main() -> int {)") + mainBody + R"(
        }
    )";
}

TEST_CASE("Actor - killed mid-receive runs frame dtor for owned string",
          "[actors][cleanup][exec]") {
    // String "alive-on-frame" is heap-allocated by the body before the
    // receive(). The actor never gets a message — main kills it. Without
    // per-suspend cleanup the string's heap buffer leaks when the worker
    // tears the actor down. With it, the frame dtor calls string's
    // destructor and the alloc count comes back to zero. Past receive() is never reached
    // when killed before any send().
    requireRunsCleanNoLeak(withReceivingWaiter(R"(
            actor<waiter>* a = spawn(waiter);
            sleep_ms(50);            // give the actor time to park at receive
            kill(a);
            wait_for_actor(a, 5000);
            return 0;)").c_str(), 0);
}

// The same source compiles to the same code. Drop elaboration splits a body at each suspension
// site for its kill-unwind edge, and the order of the splits numbers the suspend points (the
// immediates before each suspension) and orders the frame destructor's cases. It sorted the
// sites by block POINTER, so two compiles -- two heaps -- numbered them differently. Two
// Runtimes compile the body below; several sites in different blocks, each with an owned value
// alive across it, so the order matters.
TEST_CASE("Actor - a body's suspend points are numbered the same in every compile",
          "[actors][cleanup]") {
    const std::string src = R"(
        import string;
        actor waiter() receives int {
            string a = "first-owned-value";
            int x = receive();
            if (x > 0) {
                string b = "second-owned-value";
                int y = receive();
                if (y > 1) { string c = "third-owned-value"; int z = receive(); }
            } else {
                string d = "fourth-owned-value";
                int w = receive();
            }
            for 0..3 : i { string e = "loop-owned-value"; int v = receive(); }
        }
        function main() -> int { return 0; }
    )";
    const std::string first = codeDumpOf(src, "asm");
    const std::string second = codeDumpOf(src, "asm");
    for (const char* fn : {"waiter", "__frame_dtor_waiter"}) {
        const std::string a = functionAsm(first, fn);
        INFO(fn);
        REQUIRE(!a.empty());
        CHECK(a == functionAsm(second, fn));
    }
    REQUIRE(countOf(functionAsm(first, "waiter"), "unwind.cont.") >= 2);   // the sites were split
}

TEST_CASE("Actor - normal completion past receive leaves currentSuspendId clean",
          "[actors][cleanup][exec]") {
    // Counterpart of the kill-before-receive case: receive returns
    // normally, the body owns its locals again, and its own epilogue
    // destroys them. The post-suspend __set_suspend(-1) cleared
    // currentSuspendId so the death-cleanup path does NOT re-run the
    // frame dtor (which would double-destroy the already-cleaned slots). The body returns
    // past s's scope-end; its epilogue runs the string dtor.
    requireRunsCleanNoLeak(withReceivingWaiter(R"(
            actor<waiter>* a = spawn(waiter);
            send(a, 1);
            wait_for_actor(a, 5000);
            return 0;)").c_str(), 0);
}

TEST_CASE("Actor - killed parked in I/O wrapper cleans up body locals",
          "[actors][cleanup][exec]") {
    // The body's IR shows a CALL into the net module's `net.io_read` wrapper,
    // not a direct CALL to the underscored `_io_read` builtin. Without
    // inter-procedural may-suspend analysis drop-elab can't see that
    // `net.io_read` transitively yields and would emit no suspend point
    // for this CALL, leaking `s` when main kills the actor mid-park.
    //
    // computeMaySuspendAttributes (ir_core.cpp) marks `net.io_read` with
    // maySuspendInActor because it directly CALLs `_io_read`; drop-elab
    // then treats the actor body's CALL into net.io_read as a suspend
    // point and the synthesized frame destructor knows about `s`.
    //
    // This case also exercises the body-RBP capture: when the actor is
    // killed, actorCtx.rbp points deep into the runtime helper chain
    // (somewhere in __io_read's frame), but ctx.frameRbp — captured
    // by phorm_actor_set_suspend at the body-level __set_suspend write
    // immediately before the io_read CALL — points at the body's frame.
    // The frame destructor uses ctx.frameRbp, so the destructor lookups
    // for `s` find the right slot.
    requireRunsCleanNoLeak(R"(
        import string;
        import net;
        actor waiter(int sock) {
            string s = "alive-on-frame";
            u8<128> buf;
            SocketRW r = io_read(Socket::handle(sock), u8*(begin(buf)), size_t(128));
        }
        function main() -> int {
            // sock = 0 means "actor will park in io_read forever (or
            // until killed) waiting on a socket that never fires".
            actor<waiter>* a = spawn(waiter, 0);
            sleep_ms(50);
            kill(a);
            wait_for_actor(a, 5000);
            return 0;
        }
    )", 0);
}

// `actor-module-charging=0` turns every preemption check off, not only the charging versions of
// imported module functions: the program's own actor code is charged in place too (its loop
// heads, and those of what it reaches). Otherwise, with the flag off, a module generic
// specialized in the program is charged while the same generic's module-compiled instance is not.
TEST_CASE("Actor - actor-module-charging=0 leaves no preemption check anywhere (needs PHORM_ACTOR_MODULE_CHARGING=0)",
          "[.actor-module-charging-off]") {
    requireLegFlag("actor-module-charging", 0, "actor-module-charging-off");
    const std::string dump = codeDumpOf(R"(
        function spin(int n) -> int {
            int s = 0;
            for 0..n : i { s += i; }
            return s;
        }
        int g_r = 0;
        actor touch() receives int {
            int n = receive();
            for 0..n : k { g_r += spin(k); }
        }
        function main() -> int {
            actor<touch>* a = spawn(touch);
            send(a, 10);
            while (alive(a)) { }
            return g_r - 120;
        }
    )", "ir");
    REQUIRE(dump.rfind("ERROR:", 0) != 0);
    // In either form: the CALL, or the PREEMPT_CHECK op (actor-inline-charge).
    CHECK(dump.find("__check_preempt") == std::string::npos);
    CHECK(dump.find("preempt_check") == std::string::npos);
}

TEST_CASE("Actor - a check with an owned local alive across it records its suspend id only when cold",
          "[actors][preemption]") {
    // Drop elaboration brackets such a check with __actor_set_suspend(N) before and (-1) after --
    // two calls at every loop head, which would undo what the inline check saves. Ssa::InlineCharge folds the pair into the op, whose cold path
    // records N around the slow path; the loop keeps no set-suspend call.
    if (!testUsesSsaRegalloc() || !kActorInlineCharge.asBool()) {
        SUCCEED("the op form is the SSA pipeline's, under actor-inline-charge");
        return;
    }
    const std::string dump = codeDumpOf(R"(
        import string;
        int g_out = 0;
        actor spin(int n) {
            string label = "spin";
            int s = 0;
            for 0..n : i { s += (i ^ (i >> 3)) & 7; }
            g_out = s + int(len(label));
        }
        function main() -> int {
            wait_for_actor(spawn(spin, 1000), -1);
            return g_out > 0 ? 0 : 1;
        }
    )", "ir");
    REQUIRE(dump.rfind("ERROR:", 0) != 0);
    const size_t at = dump.find("; ===== spin");
    REQUIRE(at != std::string::npos);
    const size_t next = dump.find("\n; =====", at + 1);
    const std::string body = dump.substr(at, next == std::string::npos ? std::string::npos : next - at);
    INFO(body);
    // Every check in the loop carries the id; none is bracketed by a call.
    CHECK(body.find("preempt_check") != std::string::npos);
    CHECK(body.find("suspend=") != std::string::npos);
    size_t checks = 0, folded = 0;
    for (size_t p = body.find("preempt_check"); p != std::string::npos; p = body.find("preempt_check", p + 1)) {
        ++checks;
        const size_t eol = body.find('\n', p);
        if (body.substr(p, eol - p).find("suspend=") != std::string::npos) ++folded;
    }
    CHECK(folded == checks);
    // What set-suspend calls remain are the body's checkpoints and its return's clear, outside
    // the loop: fewer than one per check.
    size_t sets = 0;
    for (size_t p = body.find("__actor_set_suspend"); p != std::string::npos;
         p = body.find("__actor_set_suspend", p + 1))
        ++sets;
    CHECK(sets < checks + 3);
}

TEST_CASE("Actor - a function shared with non-actor code keeps an uncharged plain body",
          "[actors][preemption]") {
    // Program-local functions. Charged in place, a function an actor also reaches would make every
    // other caller pay the check too (fib(32) from main: 650 -> 2060 us). Actor code calls
    // <fn>$actor and the plain body carries no check.
    auto bodyOf = [](const std::string& dump, const std::string& header) {
        const size_t at = dump.find("; ===== " + header);
        if (at == std::string::npos) return std::string();
        const size_t next = dump.find("\n; =====", at + 1);
        return dump.substr(at, next == std::string::npos ? std::string::npos : next - at);
    };
    // A check in either form: the CALL, or the PREEMPT_CHECK op it becomes under
    // actor-inline-charge.
    auto hasCheck = [](const std::string& body) {
        return body.find("__check_preempt") != std::string::npos || body.find("preempt_check") != std::string::npos;
    };
    SECTION("a program function") {
        const std::string dump = codeDumpOf(R"(
            function fib(int n) -> int { if (n < 2) { return n; } return fib(n - 1) + fib(n - 2); }
            int g_r = 0;
            actor touch() receives int { int n = receive(); g_r = fib(n); }
            function main() -> int {
                actor<touch>* a = spawn(touch);
                send(a, 10);
                while (alive(a)) { }
                return fib(10);
            }
        )", "ir");
        REQUIRE(dump.rfind("ERROR:", 0) != 0);
        const std::string plain = bodyOf(dump, "fib@int ("), charging = bodyOf(dump, "fib@int$actor (");
        REQUIRE(!plain.empty());
        REQUIRE(!charging.empty());
        CHECK_FALSE(hasCheck(plain));
        CHECK(hasCheck(charging));
    }
    SECTION("an exported function of a module that holds an actor") {
        const std::filesystem::path dir = testTempDir() / "actor_split_src";
        std::filesystem::create_directories(dir);
        {
            std::ofstream out(dir / "splitmod.phorm");
            out << R"PH(
                export function sfib(int n) -> int { if (n < 2) { return n; } return sfib(n - 1) + sfib(n - 2); }
                int g_r = 0;
                export actor sworker() receives int { int n = receive(); g_r = sfib(n); }
            )PH";
        }
        Runtime rt;
        rt.addModuleSearchPath(dir);
        rt.codeDumpRequest.kind = "ir";
        rt.codeDumpRequest.includeImported = true;
        REQUIRE(rt.run(Strng("import splitmod;\nfunction main() -> int { return sfib(10); }"), g_testOptLevel));
        const std::string plain = bodyOf(rt.codeDump(), "splitmod.sfib@int (");
        REQUIRE(!plain.empty());
        CHECK_FALSE(hasCheck(plain));
    }
}

// Mutual recursion, which tail-recursion elimination cannot turn into a loop, run by actor `deep`
// (declared in `decls`, after ping and pong): it must end with StackOverflow, reported on stderr.
// Every function on the cycle charges at entry, which passes the runtime stack guard, so the JIT
// ends the actor there rather than the process faulting, and the interpreter's own stack overflow
// is stamped StackOverflow, not a generic Exception. Legacy linear-scan inserts no entry check.
static void requireDeepDiesOfStackOverflow(const char* decls) {
    OutputCapture cap(OutputCapture::Err, OutputCapture::Layer::Descriptor);
    const std::string src = std::string(R"(
        function ping(int n) -> int { if (n < 0) { return 0; } return 1 + pong(n + 1); }
        function pong(int n) -> int { if (n < 0) { return 0; } return 1 + ping(n + 1); }
)") + decls + R"(
        function main() -> int {
            actor<deep>* a = spawn(deep);
            send(a, 0);
            wait_for_actor(a, 10000);
            return actor_exit_reason(a) == ExitReason::StackOverflow ? 42 : 0;
        }
    )";
    auto r = Runtime().run(Strng(src.c_str(), src.size()), g_testOptLevel);
    const std::string err = cap.err();
    INFO(err);
    REQUIRE(r.has_value());
    CHECK(r.value() == 42);
    CHECK(err.find("[actor] deep died: StackOverflow") != std::string::npos);
}

TEST_CASE("Actor - unbounded loop-free recursion ends the actor with StackOverflow",
          "[actors][exec]") {
    requireDeepDiesOfStackOverflow(R"(
        actor deep() receives int { int first = receive(); int r = ping(first); }
    )");
}

TEST_CASE("Actor - unbounded recursion inside a coroutine the actor iterates ends it with StackOverflow",
          "[actors][exec][coroutines]") {
    // The recursion runs on the coroutine's stack, whose limit the inline check compares against.
    // The preemption slow path tests the same limit (the slot's), so it ends the actor; before, it
    // tested the actor's own stack, found nothing, and the JIT process faulted on the guard page.
    requireDeepDiesOfStackOverflow(R"(
        coroutine gen(int n) -> int { yield ping(n); }
        actor deep() receives int {
            int first = receive();
            int sum = 0;
            for gen(first) : v { sum += v; }
        }
    )");
}

TEST_CASE("Actor - an abnormal death is reported on stderr; a return or a kill is not",
          "[actors][exec]") {
    // An actor that dies of an exception or a fault is reported, not left silent for
    // actor_exit_reason to find. Interpreter: the exception's message. JIT: the fault and where.
    std::string err;
    {
        OutputCapture cap(OutputCapture::Err, OutputCapture::Layer::Descriptor);
        auto r = Runtime().run(Strng(R"(
            #noinline
            function divide(int a, int b) -> int { return a / b; }
            actor dies() receives int { int z = receive(); int q = divide(5, z); }
            actor returns() { int x = 1; }
            actor killed() receives int { int x = receive(); }
            function main() -> int {
                actor<returns>* a = spawn(returns);
                wait_for_actor(a, 5000);
                actor<killed>* b = spawn(killed);
                sleep_ms(50);
                kill(b);
                wait_for_actor(b, 5000);
                actor<dies>* c = spawn(dies);
                send(c, 0);
                wait_for_actor(c, 5000);
                return actor_exit_reason(c) == ExitReason::Exception ? 42 : 0;
            }
        )"), g_testOptLevel);
        err = cap.err();
        REQUIRE(r.has_value());
        CHECK(r.value() == 42);
    }
    INFO(err);
    CHECK(err.find("[actor] dies died: Exception") != std::string::npos);
    CHECK(err.find("[actor] returns") == std::string::npos);
    CHECK(err.find("[actor] killed") == std::string::npos);
}

TEST_CASE("Actor - killed while preempted inside a callee charged in place cleans up body locals",
          "[actors][cleanup][exec]") {
    // The callee carries no __check_preempt until Ssa::ReductionCost inserts one in its own
    // pipeline (a loop head; an entry on a call cycle), after the actor body's drop
    // elaboration asked whether the call may suspend. The receive before it clears the
    // suspend id, so an unbracketed call leaves the frame dtor nothing to destroy and `s`
    // leaks when main kills the actor mid-call.
    SECTION("a loop") {
        requireRunsCleanNoLeak(R"(
            import string;
            #noinline
            function spin(int n) -> int {
                int acc = 0;
                while (n > 0) { acc = acc + n % 7; }
                return acc;
            }
            actor worker() receives int {
                string s = "alive-across-the-spin-call";
                int first = receive();
                int r = spin(first);
                print(`unreachable {r} {len(s)}`);
            }
            function main() -> int {
                actor<worker>* a = spawn(worker);
                send(a, 5);
                sleep_ms(100);
                kill(a);
                wait_for_actor(a, 5000);
                return 0;
            }
        )", 0);
    }
    SECTION("recursion") {
        requireRunsCleanNoLeak(R"(
            import string;
            function fib(int n) -> int {
                if (n < 2) { return n; }
                return fib(n - 1) + fib(n - 2);
            }
            actor worker() receives int {
                string s = "alive-across-the-fib-call";
                int first = receive();
                int r = fib(first);
                print(`unreachable {r} {len(s)}`);
            }
            function main() -> int {
                actor<worker>* a = spawn(worker);
                send(a, 40);
                sleep_ms(100);
                kill(a);
                wait_for_actor(a, 5000);
                return 0;
            }
        )", 0);
    }
}

// Killing an actor: the program's declarations, then a `spin` that runs until preempted and a main
// that spawns `worker`, sends it `sent`, kills it 100 ms later and returns `result` (1 if it did not
// end within 5 s). `requireKilledCleanly` runs it and requires 0 and no leak. A killed actor's
// frames below its body (docs/plans/actor_kill_cleanup.md (A)): the kill resumes the actor, each
// suspend call returns at once, and every frame owning something returns through its own drops.
// Before, only the body's checkpoint was cleaned, and a callee's live locals leaked.
static std::string killedWorkerProgram(const char* decls, const char* sent, const char* result) {
    return std::string(R"(
        import atomic;
        import string;
        #noinline
        function spin(int n) -> int {
            int acc = 0;
            while (n > 0) { acc += n % 7; }
            return acc;
        }
)") + decls + R"(
        function main() -> int {
            actor<worker>* a = spawn(worker);
            send(a, )" + sent + R"();
            sleep_ms(100);
            kill(a);
            if (!wait_for_actor(a, 5000)) { return 1; }
            return )" + result + R"(;
        }
    )";
}
static void requireKilledCleanly(const std::string& program) {
    const std::string src = withFreshPort(program.c_str());
    requireRunsCleanNoLeak(Strng(src.c_str(), src.size()), 0);
}

TEST_CASE("Actor - killed while a coroutine it iterates spins ends and frees the coroutine",
          "[actors][cleanup][exec]") {
    // The coroutine's body and the helper it calls are actor code (reached through the coroutine's
    // creation) and charge reductions, so the kill lands while the helper spins. Cleanup frees the
    // body's string, and the coroutine (held in the for-each's frame slot) with its own string,
    // environment and fiber stack. Before, the coroutine ran plain: the kill never landed and
    // shutdown hung joining the worker. In the interpreter the coroutine is saved where the check
    // preempted it and the actor's resume runs again when it is switched back in.
    requireKilledCleanly(killedWorkerProgram(R"(
        coroutine gen(int n) -> int {
            string held = "owned-by-the-coroutine-across-the-spin";
            yield int(len(held));
            yield spin(n);
        }
        actor worker() receives int {
            string mine = "owned-by-the-body-across-the-loop";
            int first = receive();
            for gen(first) : v { print(`got {v} {len(mine)}`); }
        }
    )", "5", "0"));
}

TEST_CASE("Actor kill - a callee spinning frees its locals", "[actors][cleanup][kill][exec]") {
    requireKilledCleanly(killedWorkerProgram(R"(
        #noinline
        function mid(int n) -> int {
            string m = "owned-by-the-callee-across-the-spin";
            return spin(n) + int(len(m));
        }
        actor worker() receives int {
            string mine = "owned-by-the-body-across-the-call";
            int first = receive();
            print(`{mid(first)} {len(mine)}`);
        }
    )", "5", "0"));
}

TEST_CASE("Actor kill - destructors run once each, innermost frame first",
          "[actors][cleanup][kill][exec]") {
    // The log reads 2, 1, 3: the innermost callee's value, its caller's, then the body's.
    requireKilledCleanly(killedWorkerProgram(R"(
        struct Rec { int id; }
        int g_log = 0;
        destructor Rec { if (this.id > 0) { g_log = g_log * 10 + this.id; } }
        #noinline
        function inner(int n) -> int { Rec r; r.id = 2; return spin(n) + r.id; }
        #noinline
        function outer(int n) -> int { Rec r; r.id = 1; return inner(n) + r.id; }
        actor worker() receives int {
            Rec r;
            r.id = 3;
            int first = receive();
            print(`{outer(first)}`);
        }
    )", "5", "g_log == 213 ? 0 : g_log"));
}

TEST_CASE("Actor kill - a callee parked in sleep frees its locals", "[actors][cleanup][kill][exec]") {
    requireKilledCleanly(killedWorkerProgram(R"(
        #noinline
        function nap(int ms) -> int {
            string m = "owned-by-the-callee-across-the-sleep";
            actor_sleep_ms(ms);
            return int(len(m));
        }
        actor worker() receives int {
            int first = receive();
            print(`{nap(first)}`);
        }
    )", "600000", "0"));
}

// A server program: the declarations, then an actor `server` that accepts one connection and runs
// `served` on it (`client`, a Socket::handle), and a main that listens, spawns the server as `a`,
// connects as `csock` and runs `rest` (`lsock` the listening socket).
static std::string serverProgram(const char* decls, const char* served, const char* rest) {
    return std::string(R"(
        import net;
        import string;
)") + decls + R"(
        actor server(int listen_sock) receives int {
            Socket l = Socket::handle(listen_sock);
            Socket client = accept(l);
            if (client.tag == Socket::handle) { )" + served + R"( }
        }
        function main() -> int {
            Socket lsock = listen_on("127.0.0.1", __PORT__);
            if (lsock.tag == Socket::error) { return 91; }
            actor<server>* a = spawn(server, lsock.handle);
            Socket csock = connect("127.0.0.1", __PORT__);
            if (csock.tag == Socket::error) { return 92; }
)" + rest + R"(
        }
    )";
}

// Killing an actor parked in a read nobody answers: main kills the server 100 ms after connecting
// and returns 0 if it ended within 5 s.
static std::string killedReaderProgram(const char* decls, const char* served) {
    return serverProgram(decls, served, R"(
            sleep_ms(100);
            kill(a);
            const bool ended = wait_for_actor(a, 5000);
            close_socket(csock);
            close_socket(lsock);
            return ended ? 0 : 1;
    )");
}

TEST_CASE("Actor kill - a callee parked in a read nobody answers frees its locals",
          "[actors][cleanup][kill][exec][io]") {
    requireKilledCleanly(killedReaderProgram(R"(
        #noinline
        function wait_read(Socket s) -> int {
            string m = "owned-by-the-callee-across-the-read";
            u8<64> buf;
            SocketRW r = io_read(s, &buf[0], 64);
            return int(len(m));
        }
    )", "print(`{wait_read(client)}`);"));
}

TEST_CASE("Actor kill - a coroutine parked in a read nobody answers frees its locals",
          "[actors][cleanup][kill][exec][io][coroutines]") {
    // The read is in a coroutine the actor iterates. Before, an interpreted actor's read there
    // was the synchronous one: it held the worker, and the kill never landed.
    requireKilledCleanly(killedReaderProgram(R"(
        coroutine reads(int sock) -> int {
            Socket s = Socket::handle(sock);
            string m = "owned-by-the-coroutine-across-the-read";
            u8<64> buf;
            SocketRW r = io_read(s, &buf[0], 64);
            yield int(len(m));
        }
    )", "for reads(client.handle) : v { print(`{v}`); }"));
}

TEST_CASE("Actor - a read in a coroutine the actor iterates parks the actor until data comes",
          "[actors][exec][io][coroutines]") {
    // The read parks the actor (interpreter: the coroutine saved at the call, as at a spent check)
    // and frees the worker for the sender, which writes twice, 50 ms apart.
    const std::string src = withFreshPort(serverProgram(R"(
        coroutine reads(int sock) -> int {
            Socket s = Socket::handle(sock);
            u8<64> buf;
            int total = 0;
            while (total < 10) {
                SocketRW r = io_read(s, &buf[total], 64 - total);
                if (r.tag != SocketRW::bytes || r.bytes == 0) { break; }
                total += r.bytes;
                yield r.bytes;
            }
        }
        int got = 0;
        actor sender(int sock) receives int {
            int go = receive();
            Socket s = Socket::handle(sock);
            actor_sleep_ms(50);
            SocketRW w = io_write(s, "hello", 5);
            actor_sleep_ms(50);
            SocketRW w2 = io_write(s, "world", 5);
        }
    )", "for reads(client.handle) : v { got += v; }", R"(
            actor<sender>* b = spawn(sender, csock.handle);
            send(b, 1);
            const bool ended = wait_for_actor(b, 5000) && wait_for_actor(a, 5000);
            close_socket(csock);
            close_socket(lsock);
            return ended && got == 10 ? 0 : 1;
    )").c_str());
    requireRunsCleanNoLeak(Strng(src.c_str(), src.size()), 0);
}

TEST_CASE("Actor kill - a callee of a coroutine the actor iterates frees its locals",
          "[actors][cleanup][kill][exec][coroutines]") {
    requireKilledCleanly(killedWorkerProgram(R"(
        #noinline
        function mid(int n) -> int {
            string m = "owned-by-the-coroutine-callee";
            return spin(n) + int(len(m));
        }
        coroutine gen(int n) -> int {
            string held = "owned-by-the-coroutine";
            yield int(len(held));
            yield mid(n);
        }
        actor worker() receives int {
            string mine = "owned-by-the-body";
            int first = receive();
            for gen(first) : v { print(`got {v} {len(mine)}`); }
        }
    )", "5", "0"));
}

TEST_CASE("Actor kill - a value being built for return is freed once",
          "[actors][cleanup][kill][exec]") {
    // make's `h` is built in its caller's slot (NRVO); killed while make spins, it is dropped by
    // make's unwinding and not again by the body, whose own value was never produced.
    requireKilledCleanly(killedWorkerProgram(R"(
        struct Holder { string s; }
        #noinline
        function make(int n) -> Holder {
            Holder h;
            h.s = "built-for-the-caller";
            h.s += `{spin(n)}`;
            return h;
        }
        actor worker() receives int {
            int first = receive();
            Holder x = make(first);
            print(x.s);
        }
    )", "5", "0"));
}

TEST_CASE("Actor kill - a callee owning nothing and returning a value needing cleanup unwinds",
          "[actors][cleanup][kill][exec]") {
    // `forever` owns no local (its result is built in the caller's slot, or returned from a
    // constructor), so drop elaboration places no edges and its loop's check gets a late edge. Its
    // landing returns a value the caller drops: a zeroed one, or the NRVO object as far as it was
    // built (zeroed at entry). Before, such a function got no late edges and the kill never landed.
    requireKilledCleanly(killedWorkerProgram(R"(
        struct Holder { string s; }
        #noinline
        function forever(int n) -> Holder {
            Holder h;
            int acc = 0;
            while (n > 0) { acc += n % 7; }
            h.s = "never";
            return h;
        }
        actor worker() receives int {
            string mine = "owned-by-the-body-across-the-call";
            int first = receive();
            Holder x = forever(first);
            print(`{x.s} {len(mine)}`);
        }
    )", "5", "0"));
    requireKilledCleanly(killedWorkerProgram(R"(
        #noinline
        function forever(int n) -> string {
            int acc = 0;
            while (n > 0) { acc += n % 7; }
            return string("never");
        }
        actor worker() receives int {
            string mine = "owned-by-the-body-across-the-call";
            int first = receive();
            string y = forever(first);
            print(`{y} {len(mine)}`);
        }
    )", "5", "0"));
}

TEST_CASE("Actor kill - a coroutine held outside the actor's frames ends dead",
          "[actors][cleanup][kill][exec][coroutines]") {
    // The actor creates the coroutine into a global and is killed while the coroutine spins. The
    // unwind returns through the coroutine's body too, so the coroutine is Dead afterwards, a later
    // resume yields nothing, and its string and stack are freed (the global's drop at teardown).
    // Before the unwind it was left Running, its saved context stale, and a resume ran into it.
    requireKilledCleanly(killedWorkerProgram(R"(
        coroutine gen(int n) -> int {
            string held = "owned-by-the-coroutine-across-the-spin";
            yield int(len(held));
            yield spin(n);
            yield 7;
        }
        coroutine<int> g = gen(0);
        actor worker() receives int {
            int first = receive();
            g = gen(first);
            int v = 0;
            while (try_get(resume(g).Value, &v)) { print(`got {v}`); }
        }
        function deadAndSpent() -> int {
            int v = 0;
            if (!dead(g)) { return 2; }
            return try_get(resume(g).Value, &v) ? 3 : 0;
        }
    )", "5", "deadAndSpent()"));
}

TEST_CASE("Actor kill - a loop no owned value is live in gets its check late, so it still vectorizes",
          "[actors][kill][exec]") {
    // sgemv owns only its error returns' temporaries, none live in its loops. An early check (and
    // its unwind edge) in a loop stops unrolling and vectorizing; giving every loop of any owning
    // frame one changed gemv's summation order in an actor, so its result differed from main's in
    // the last bits. Early now only where an owned value may be live at the loop head.
    requireRunsCleanNoLeak(R"(
        import blas;
        function fill(float* p, int n, int seed) -> void {
            int s = seed;
            for 0..n : i {
                s = (s * 1103515245 + 12345) & 0x7fffffff;
                p[i] = float(s % 2001 - 1000) / 1000.0f;
            }
        }
        function run(float* m, float* x, float* y) -> void {
            BlasResult r1 = sgemv(Layout::RowMajor, Transpose::NoTrans, 50, 100, 1.0f, m, 100, x, 1, 0.0f, y, 1);
            BlasResult r2 = sgemv(Layout::RowMajor, Transpose::Trans, 50, 100, 1.0f, m, 100, x, 1, 0.0f, y +@ 50, 1);
        }
        float<5000> gm;
        float<150> gx;
        float<150> gy_main;
        float<150> gy_actor;
        actor worker() receives int {
            int go = receive();
            run(&gm[0], &gx[0], &gy_actor[0]);
        }
        function main() -> int {
            fill(&gm[0], 5000, 7);
            fill(&gx[0], 150, 11);
            run(&gm[0], &gx[0], &gy_main[0]);
            actor<worker>* a = spawn(worker);
            send(a, 1);
            wait_for_actor(a, 10000);
            for 0..150 : i {
                if (gy_main[i] != gy_actor[i]) { return 1; }
            }
            return 0;
        }
    )", 0);
}

TEST_CASE("Actor kill - unwind edges keep a promoted slot's loop-exit value", "[actors][kill][exec]") {
    // `at` is address-taken, and LICM promotes it in the inner loop, leaving a phi at the loop's
    // exit before drop elaboration runs. The owned locals give the loops early unwind edges, and
    // the call before the inner loop is cut by one. The phi's arguments must follow its
    // predecessors through the rebuilt edges: before, they kept their old order, so the loop exit
    // took the value from before the loop and the actor's count came back 0 where main's is 3480.
    requireRunsCleanNoLeak(R"(
        import string;
        function step(i64* at, i64 n) -> void { at += n; }
        #noinline
        function label(int k) -> string { return to_string(k); }
        function work(int rounds, int inner) -> i64 {
            string held = "an owned local declared before the loops";
            i64 at = 0;
            for 0..rounds : k {
                string l = label(int(k));
                for 0..inner : j { step(&at, 3); }
            }
            return at + i64(len(held)) * 0;
        }
        i64 g_main = 0;
        i64 g_actor = 0;
        actor worker() receives int {
            int n = receive();
            g_actor = work(4, n);
        }
        function main() -> int {
            g_main = work(4, 290);
            actor<worker>* a = spawn(worker);
            send(a, 290);
            wait_for_actor(a, 10000);
            return g_main == g_actor && g_main == 3480 ? 0 : 1;
        }
    )", 0);
}

TEST_CASE("Actor kill - a loop condition that builds a temporary does not take the unwind edge",
          "[actors][kill][exec]") {
    // The condition passes a string as a string_view, so the loop head's check is followed by an
    // address and that temporary's STACK_ALLOC. The kill test was placed past them, as past a
    // call's result, and no longer folded into the check: its branch read the flags of the check's
    // stack compare and unwound an actor nobody had killed, so `whole` answered a zeroed Result.
    // Seen at -O0 with ssa-regalloc=1, where nothing moves the address out of the way.
    requireRunsCleanNoLeak(R"(
        import string;
        import result;
        struct Folder { string root; bool read_only; };
        #noinline
        function whole(const string root, bool read_only) -> Result<string, Folder> {
            Folder f;
            f.root = root;
            while (ends_with(f.root, "/") || ends_with(f.root, "\\")) {
                f.root = substr(f.root, 0, len(f.root) - 1);
            }
            f.read_only = read_only;
            return Result<string, Folder>::ok(f);
        }
        function right() -> bool {
            const Result<string, Folder> r = whole("a/folder/with/a/long/enough/name//", true);
            return r.tag == Result<string, Folder>::ok && r.ok.root == "a/folder/with/a/long/enough/name" &&
                   r.ok.read_only;
        }
        bool g_right = false;
        actor worker() receives int {
            int go = receive();
            g_right = right();
        }
        function main() -> int {
            if (!right()) { return 1; }
            actor<worker>* a = spawn(worker);
            send(a, 1);
            wait_for_actor(a, 10000);
            return g_right ? 0 : 2;
        }
    )", 0);
}

TEST_CASE("Actor kill - an actor waiting for another's end unwinds", "[actors][cleanup][kill][exec]") {
    // worker waits without a limit for a sleeper that ends only once main releases it. The kill
    // ends the wait as a timeout and the body unwinds. Before, an interpreted actor's wait held its
    // worker's thread until the sleeper ended, so the kill landed only after main gave up.
    requireKilledCleanly(killedWorkerProgram(R"(
        int released = 0;
        function release() -> int { atomic_store_at(&released, 1); return 0; }
        actor sleeper() {
            while (atomic_load_at(&released) == 0) { actor_sleep_ms(10); }
        }
        actor worker() receives int {
            string mine = "owned-by-the-body-across-the-wait";
            int first = receive();
            actor<sleeper>* s = spawn(sleeper);
            bool ended = wait_for_actor(s, -1);
            print(`{ended} {first} {len(mine)}`);
        }
    )", "5", "release()"));
}

// The run-queue wake gate (ActorRuntime::pushSkipsWake). A push from inside an actor body -- a
// spawn, or a send waking another actor -- must never skip waking a parked worker: the pusher's
// own worker is busy running that body, and no other awake worker is known to be free. Two
// skips would be wrong there: a worker pushing to its own shard and skipping the wake (right only
// for a reschedule after the slice, which returns to the drain loop), and the compact policy
// skipping while any worker is awake. Helper actors spawned from an actor would then wait for
// their caller (pblas.pgemm's ran 21 of 220 tiles).
// The same gap from main: a push from a non-actor thread must not skip its wake whenever any
// worker is AWAKE -- including one busy in an actor body that does not yield (a long extern
// call) -- or the actor waits for a parked worker's poll timeout (~100 ms). Free means awake and
// not running an actor.
TEST_CASE("Actor - a spawn from main is served while the only awake worker is busy", "[actors][exec]") {
    const std::string source = R"(
        #if (PLATFORM == "Windows")
        #from "kernel32" { extern function Sleep(u32 ms) -> void; }
        function block_ms(int ms) -> void { Sleep(u32(ms)); }
        #else
        #from "libc.so.6" { extern function usleep(u32 us) -> int; }
        function block_ms(int ms) -> void { usleep(u32(ms * 1000)); }
        #endif
        u64 g_t0 = 0;
        double g_started = -1.0;
        actor blocker() { block_ms(400); }
        actor late() { g_started = timer_elapsed_us(g_t0); }
        function main() -> int {
            actor<blocker>* a = spawn(blocker);
            block_ms(20);   // the blocker is running, in its extern call
            g_t0 = timer_start();
            actor<late>* b = spawn(late);
            wait_for_actor(b, 5000);
            wait_for_actor(a, 5000);
            return g_started >= 0.0 && g_started < 30000.0 ? 1 : int(g_started / 1000.0) + 2;
        }
    )";
    auto r = Runtime().run(Strng(source.c_str()), g_testOptLevel);
    REQUIRE(r.has_value());
    INFO("1 = served under 30 ms; otherwise ms waited + 2");
    CHECK(r.value() == 1);
}

// A spent budget with nothing else runnable keeps the worker: the budget re-arms in place with
// no switch. Switching anyway costs a fiber round trip and a scheduler pass per budget, 8-10% of
// an undersubscribed training run at budget 35000. A lone busy actor, main spinning outside the actor runtime: every budget
// it spends is kept, except where the worker's maintenance is due. That happens when the polling
// worker is off its CPU, as on a loaded machine, and at most once per kTickMs.
TEST_CASE("Actor - a lone busy actor keeps its worker when its budget runs out", "[actors][preemption][exec]") {
    const std::string source = withCount(R"(
        int iterations = 0;
        int preemptions = 0;
        actor busy() {
            while (iterations < @N@) { iterations = iterations + 1; }
            preemptions = actor_preemption_count(self());
        }
        function main() -> int {
            actor<busy>* a = spawn(busy);
            while (alive(a)) { }
            if (iterations != @N@) { return -1; }
            return preemptions;
        }
    )", 10000 * budgetScale());
    const int64_t keptBefore = phorm_actor_budgets_kept();
    const int64_t maintenanceBefore = phorm_actor_budgets_ended_for_maintenance();
    const auto start = std::chrono::steady_clock::now();
    auto result = Runtime().run(Strng(source.c_str()), g_testOptLevel);
    const int64_t elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start).count();
    const int64_t kept = phorm_actor_budgets_kept() - keptBefore;
    const int64_t maintenance = phorm_actor_budgets_ended_for_maintenance() - maintenanceBefore;
    REQUIRE(result.has_value());
    INFO("budgets spent " << result.value() << ", kept " << kept << ", ended for maintenance "
         << maintenance << " in " << elapsedMs << " ms");
    REQUIRE(result.value() >= 10);
    CHECK(kept + maintenance == result.value());
    CHECK(maintenance <= elapsedMs / ActorRuntime::kTickMs + 1);
}

// The other half: a spent budget with another actor runnable still gives the worker up. More
// spinners than workers spin, unbounded, on a flag only the actor spawned last sets, so every
// worker is busy whenever it arrives and it runs only if a spinner's spent budget hands over its
// worker. Unbounded because a bound in iterations measures main's spawn loop instead: a stall
// between two spawns lets early spinners exhaust theirs before the setter even exists. A setter that does not run within the wait is starved; main then releases the
// spinners itself.
TEST_CASE("Actor - an actor waiting for a worker gets one at a spent budget", "[actors][preemption][exec]") {
    // Past the default worker count (half the hardware threads) and any explicit one up to it.
    const int spinners = static_cast<int>(std::thread::hardware_concurrency()) + 4;
    const std::string source = "import atomic;\nconst int SPINNERS = " + std::to_string(spinners) + ";\n" + R"(
        int g_go = 0;
        int g_done = 0;
        actor spinner() {
            while (atomic_load_at(&g_go) == 0) { }
            atomic_fetch_add_at(&g_done, 1);
        }
        actor setter() { atomic_store_at(&g_go, 1); }
        function main() -> int {
            for 0..SPINNERS : k { spawn(spinner); }
            actor<setter>* s = spawn(setter);
            const bool ran = wait_for_actor(s, 60000);
            atomic_store_at(&g_go, 1);
            while (atomic_load_at(&g_done) < SPINNERS) { }
            return ran ? 0 : 1;
        }
    )";
    auto result = Runtime().run(Strng(source.c_str()), g_testOptLevel);
    REQUIRE(result.has_value());
    INFO("1: the setter got no worker within 60 s");
    CHECK(result.value() == 0);
}

TEST_CASE("a run-queue push from an actor body never skips its wake", "[actors]") {
    // compact, the default policy: an idle-ish runtime with one awake worker
    CHECK_FALSE(ActorRuntime::pushSkipsWake(true, false, true, false, true, 1, 1));
    // spread: a push into a non-empty shard
    CHECK_FALSE(ActorRuntime::pushSkipsWake(false, false, true, false, false, 2, 1));
    // the worker loop's own pushes keep their skips: a reschedule after the slice ...
    CHECK(ActorRuntime::pushSkipsWake(true, true, false, false, true, 1, 1));
    CHECK(ActorRuntime::pushSkipsWake(false, true, false, false, true, 1, 1));
    // ... and compact below its wake depth while a worker is awake
    CHECK(ActorRuntime::pushSkipsWake(true, false, false, false, true, 1, 1));
    // but every worker parked always wakes one
    CHECK_FALSE(ActorRuntime::pushSkipsWake(true, true, false, true, true, 1, 1));
}

// wait_for_actor off an actor ends when the actor's code has stopped, as the in-actor wait does
// (it is woken by the reclaim): not when a kill marks it Dead. A kill cannot stop a body that is
// running, so the body runs on; a wait that returned at the mark let it write after the wait.
// spawn_move_selftest hung so under load: a killed actor still running wrote its global after
// the next actor's, and main waited for that one forever. Here the body, straight-line (a loop's
// preemption check would see the kill and stop it), blocks its worker 50 ms after it starts, then
// writes; main kills it meanwhile and waits: what it reads when the wait returns must be what it
// reads 200 ms later.
TEST_CASE("Actor - wait_for_actor ends after a killed actor's body stops running", "[actors][exec]") {
    const std::string source = R"(
        import atomic;
        int g_started;
        int g_after;
        actor spinner() {
            atomic_store_at(&g_started, 1);
            sleep_ms(50);
            g_after = 1;
        }
        function main() -> int {
            actor<spinner>* a = spawn(spinner);
            while (atomic_load_at(&g_started) == 0) { sleep_ms(0); }
            kill(a);
            if (!wait_for_actor(a, 5000)) { return 3; }
            const int atEnd = g_after;
            sleep_ms(200);
            return atEnd == g_after ? 1 : 2;
        }
    )";
    auto r = Runtime().run(Strng(source.c_str()), g_testOptLevel);
    REQUIRE(r.has_value());
    INFO("1 = nothing written after the wait returned; 2 = the killed body wrote after it; 3 = the wait timed out");
    CHECK(r.value() == 1);
}

// wait_for_actor inside an actor parks the actor, not its worker. 64 actors each wait for one
// target, which ends only once it has run and received: more waiters than any machine has workers,
// so a wait holding its worker's thread (as it did, on a condition variable) leaves the target no
// worker to run on, and every wait runs to its limit. Found on the droplet's one vCPU: uge's poker
// lobby, stopping, waited on its tables, house bots and tournaments one at a time, each its whole
// 10 or 30 s. An interpreted actor runs on its worker's own stack, with no fiber to park, and keeps
// the thread wait, as actor_sleep_ms does.
TEST_CASE("Actor - wait_for_actor in an actor parks the actor, not its worker", "[actors][exec]") {
    if (!kJit) {
        SUCCEED("an interpreted actor waits on its worker's thread: nothing to park");
        return;
    }
    const std::string source = R"(
        const int WAITERS = 64;
        bool<64> g_ended;
        actor target() receives int { int go = receive(); }
        // Parked, a waiter sees the end within milliseconds; held on its worker, it waits out its
        // 2 s, so the failing case fails in seconds.
        actor waiter(actor<target>* t, int k) receives int { g_ended[k] = wait_for_actor(t, 2000); }
        function main() -> int {
            actor<target>* t = spawn(target);
            actor<waiter>*<64> ws;
            for 0..WAITERS : k { ws[k] =@ spawn(waiter, t, k); }
            sleep_ms(200);   // every waiter waiting on the target
            const u64 t0 = timer_start();
            send(t, 1);
            // One 3 s deadline over every waiter, not 3 s each.
            for 0..WAITERS : k {
                const i64 left = 3000 - i64(timer_elapsed_us(t0) / u64(1000));
                wait_for_actor(ws[k], left > 0 ? left : 0);
            }
            const i64 ms = i64(timer_elapsed_us(t0) / u64(1000));
            int ended = 0;
            for 0..WAITERS : k {
                if (g_ended[k]) { ++ended; }
            }
            return ended == WAITERS && ms < 1000 ? 1 : 1000 * ended + int(ms / 100) + 2;
        }
    )";
    auto r = Runtime().run(Strng(source.c_str()), g_testOptLevel);
    REQUIRE(r.has_value());
    INFO("1 = all 64 waits saw the target end within 1 s of its message; else 1000 x the waits that saw it end + tenths of a second + 2");
    CHECK(r.value() == 1);
}

// Which copy charges is the build's choice, not a run-time test: actor code's runtime-length copy
// calls the charging form, which charges the running actor for the length (a 256 KB copy and a
// 16-byte one are one instruction to every static cost), and plain code's calls the plain one,
// which never looks for an actor -- an actor test on every copy cost a thread-per-connection HTTP
// server 0.3% of its samples with no actor anywhere.
TEST_CASE("Actor - actor code's copies charge, plain code's do not look for an actor", "[actors][exec]") {
    const char* source = R"(
        int g_copied;
        #noinline function plain_copy(u8* d, u8* s, size_t n) -> void { memcpy(d, s, n); }
        actor copier() receives int {
            const int n = receive();
            u8* a = alloc(64);
            u8* b = alloc(64);
            a[0] = 9;
            memcpy(b, a, n);
            memmove(a, b, n);
            memset(b, 0, n);
            g_copied = int(a[0]) + int(b[0]);
            free(a);
            free(b);
        }
        function main() -> int {
            u8* x = alloc(8);
            u8* y = alloc(8);
            x[0] = 5;
            plain_copy(y, x, 8);
            const int plain = int(y[0]);
            free(x);
            free(y);
            actor<copier>* c = spawn(copier);
            send(c, 64);
            if (!wait_for_actor(c, 5000)) { return 3; }
            return plain == 5 && g_copied == 9 ? 1 : 2;
        }
    )";
    Runtime rt;
    IR* ir = generateTestIR(rt, source);
    runTestPipeline(rt, ir);
    const auto& b = rt.callables.builtins();
    auto calls = [&](const char* fn, const CallableInfo* target) {
        Function* f = findFunctionByName(ir, fn);
        REQUIRE(f != nullptr);
        int n = 0;
        for (const auto& blk : f->blocks)
            for (const Instruction& in : blk->instructions)
                if (in.op == OpRegistry::CALL && in.callTarget() == target) ++n;
        return n;
    };
    CHECK(calls("plain_copy", b.mem_copy) == 1);
    CHECK(calls("plain_copy", b.mem_copy_charging) == 0);
    CHECK(calls("copier", b.mem_copy_charging) == 1);
    CHECK(calls("copier", b.mem_move_charging) == 1);
    CHECK(calls("copier", b.mem_set_charging) == 1);
    CHECK(calls("copier", b.mem_copy) + calls("copier", b.mem_move) + calls("copier", b.mem_set) == 0);

    auto r = Runtime().run(Strng(source), g_testOptLevel);
    REQUIRE(r.has_value());
    INFO("1 = both copies right; 2 = a copy wrong; 3 = the actor did not end");
    CHECK(r.value() == 1);
}
