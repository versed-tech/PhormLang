// test_parallel.cpp - Tests for parallel(), parallel_reduce, parallel_filter (thread module)
#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

TEST_CASE("Parallel - sequential fallback (small count)", "[parallel][exec]") {
    Strng source = R"(
        import thread;
        function main() -> int {
            int<10> buf;
            int* p = &buf[0];
            parallel(10, closure(i64 i) -> void {
                int idx = int(i);
                *(p +@ idx) = idx * 3;
            });
            return buf[0] + buf[1] + buf[9];
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 0 + 3 + 27);  // 30
}

TEST_CASE("Parallel - multi-threaded disjoint writes", "[parallel][exec]") {
    Strng source = R"(
        import thread;
        function main() -> int {
            int<100> buf;
            int* p = &buf[0];
            parallel(100, closure(i64 i) -> void {
                int idx = int(i);
                *(p +@ idx) = idx * 2;
            });
            // sum = 2 * (0+1+...+99) = 2 * 4950 = 9900
            int sum = 0;
            int i = 0;
            while (i < 100) {
                sum = sum + buf[i];
                ++i;
            }
            // Return low byte to fit exit code
            return sum - 9858;  // 9900 - 9858 = 42
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 42);
}

TEST_CASE("Parallel - empty closure body", "[parallel][exec]") {
    Strng source = R"(
        import thread;
        function main() -> int {
            parallel(100, closure(i64 i) -> void {
            });
            return 42;
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 42);
}

TEST_CASE("Parallel - zero count", "[parallel][exec]") {
    Strng source = R"(
        import thread;
        function main() -> int {
            parallel(0, closure(i64 i) -> void {
            });
            return 42;
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 42);
}

TEST_CASE("Parallel - pointer to global for shared state", "[parallel][exec]") {
    Strng source = R"(
        import thread;
        int g_val = 0;

        function main() -> int {
            int* p = &g_val;
            parallel(1, closure(i64 i) -> void {
                *p = *p + 1;
            });
            return g_val;
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 1);
}

TEST_CASE("Thread - spawn and join", "[thread][exec]") {
    Strng source = R"(
        import thread;
        function main() -> int {
            int<1> buf;
            int* p = &buf[0];
            *p = 0;
            closure() -> void body = closure() -> void {
                *p = 42;
            };
            i64 t = spawn_thread(body).ok;
            join(t);
            return buf[0];
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 42);
}

TEST_CASE("Thread - thread_count returns positive", "[thread][exec]") {
    Strng source = R"(
        import thread;
        function main() -> int {
            int n = thread_count();
            if (n > 0) { return 1; }
            return 0;
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 1);
}

TEST_CASE("Thread - mutex lock/unlock", "[thread][exec]") {
    Strng source = R"(
        import thread;
        function main() -> int {
            Mutex m;              // zero-init IS the initialiser; nothing to create
            lock(&m);
            unlock(&m);
            return 42;            // nothing to destroy either
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 42);
}

TEST_CASE("Thread - LockGuard RAII", "[thread][exec]") {
    Strng source = R"(
        import thread;
        function main() -> int {
            Mutex m;
            {
                LockGuard g = LockGuard(&m);
                // mutex is locked here
            }
            // mutex is unlocked after LockGuard destructor
            lock(&m);
            unlock(&m);
            return 42;
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 42);
}

TEST_CASE("Thread - LockGuard on a killed actor fiber is released (frame_dtor)",
          "[thread][actors][exec]") {
    // A Phorm LockGuard held
    // on an actor fiber IS recovered when the actor is torn down, because its
    // destructor runs via the per-suspend frame_dtor -- unlike a C++ lock_guard,
    // which would strand the mutex on the abandoned fiber. The actor acquires the
    // shared mutex, parks at receive() holding the guard, and is killed before any
    // send. If the guard were NOT released, main's lock(m) below would block
    // forever (the test hangs); it completing proves the mutex was released.
    Strng source = R"(
        import thread;
        actor holder(Mutex* m) receives int {
            LockGuard g = LockGuard(m);   // acquire on the actor fiber
            int x = receive();            // park here, holding the guard
            // never reached -- killed before any send
        }
        function main() -> int {
            // `m` is a local, and main outlives the actor (wait_for_actor
            // below), so the address the actor holds stays valid.
            Mutex m;
            actor<holder>* a = spawn(holder, &m);
            sleep_ms(50);                 // let it acquire + park at receive
            kill(a);
            wait_for_actor(a, 5000);
            // Deadlocks here if the guard stranded the mutex; returns otherwise.
            lock(&m);
            unlock(&m);
            return 42;
        }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 42);
}

TEST_CASE("Thread - LockGuard in a destroyed-mid-yield coroutine is released (frame_dtor)",
          "[thread][coroutine][exec]") {
    // Coroutine counterpart of the actor LockGuard case: a LockGuard held across a
    // yield is released by the coro body's __frame_dtor when the coroutine is
    // destroyed without resuming (interp: interpCoroDestroy; JIT: phorm_coro_destroy).
    // The coroutine literal captures `m`; if the guard stranded it, main's lock(m)
    // below would block forever.
    Strng source = R"(
        import thread;
        function main() -> int {
            Mutex m;
            // The coroutine captures BY VALUE, so it must capture the POINTER --
            // capturing `m` would hand the body its own copy (and Mutex is
            // PINNED, so that is a compile error rather than a silent one).
            Mutex* mp = &m;
            {
                auto c = coroutine() -> int {
                    LockGuard g = LockGuard(mp);   // acquire on the coro fiber
                    yield 1;                       // park holding the guard
                    return 0;
                };
                auto r = resume(c);                // run body to the yield, holding the lock
                // c drops at block end without a second resume -> destroy -> __frame_dtor.
            }
            lock(&m);                              // deadlocks if the guard stranded m
            unlock(&m);
            return 42;
        }
    )";
    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 42);
}

TEST_CASE("Thread - atomic fetch_add", "[thread][exec]") {
    Strng source = R"(
        import thread;
        import atomic;
        function main() -> int {
            atomic<i64> a;
            i64 old = a.fetch_add(i64(10));
            i64 val = a.load();
            if (old != i64(0)) { return 1; }
            if (val != i64(10)) { return 2; }
            return 42;
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 42);
}

TEST_CASE("Thread - atomic cas", "[thread][exec]") {
    Strng source = R"(
        import thread;
        import atomic;
        function main() -> int {
            atomic<i64> a;
            a.store(i64(5));
            i64 exp1 = i64(5);
            bool swapped = a.compare_exchange(&exp1, i64(10));
            i64 val = a.load();
            i64 exp2 = i64(5);
            bool not_swapped = a.compare_exchange(&exp2, i64(20));
            i64 val2 = a.load();
            if (!swapped) { return 1; }
            if (val != i64(10)) { return 2; }
            if (not_swapped) { return 3; }
            if (val2 != i64(10)) { return 4; }
            // The failing CAS must report what it actually saw, which is the
            // half a retry loop depends on and the handle API never exposed.
            if (exp2 != i64(10)) { return 5; }
            return 42;
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 42);
}

TEST_CASE("Thread - condvar notify/wait", "[thread][exec]") {
    Strng source = R"(
        import thread;
        import atomic;
        function main() -> int {
            // Mutex + CondVar are the platform primitives now: zero-init is
            // the valid initialiser on both, so there is no create and no
            // destroy. Both are PINNED, so the closure captures POINTERS --
            // capturing either by value would not compile.
            Mutex m;
            CondVar cv;
            Mutex* mp = &m;
            CondVar* cvp = &cv;
            atomic<i64> flag;
            atomic<i64>* flag_p = &flag;
            int<1> result;
            int* rp = &result[0];
            *rp = 0;

            closure() -> void body = closure() -> void {
                {
                    LockGuard g = LockGuard(mp);
                    while (load(flag_p) == i64(0)) {
                        wait(cvp, mp);
                    }
                }
                *rp = 42;
            };
            i64 t = spawn_thread(body).ok;

            sleep_ms(50);
            {
                LockGuard g = LockGuard(mp);
                store(flag_p, i64(1));
                notify_one(cvp);
            }

            join(t);
            return result[0];
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 42);
}

TEST_CASE("Parallel - parallel_reduce sum", "[parallel][exec]") {
    Strng source = R"(
        import thread;
        function main() -> int {
            int[] arr = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
            int sum = parallel_reduce(arr, 0, lambda(int a, int b) -> int { return a + b; });
            return sum - 13;  // 55 - 13 = 42
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 42);
}

TEST_CASE("Parallel - parallel_filter even numbers", "[parallel][exec]") {
    Strng source = R"(
        import thread;
        function main() -> int {
            int[] arr = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
            int[] evens = parallel_filter(arr, lambda(int x) -> bool { return x % 2 == 0; });
            return int(len(evens));  // 5 even numbers
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 5);
}

// ----------------------------------------------------------------------------
// Regression: loop-carried closure PARAM captured into a fresh per-iteration
// env (the exact shape of thread.parallel's worker-spawn loop, minus the
// threads). `copy_closure(&body)` reads the source-closure address from a slot;
// should the register allocator let the param's loop-spanning live range share
// it with a loop-local def (the env-alloc result), the captured source is corrupted.
//
// This is a *std-free, single-threaded* distillation of the [parallel]
// crash: with 8 loop-carried closure params such a miscolor fires in every
// allocation (no-JIT and JIT, all -O levels), so it is a reliable layout-
// independent trigger where the bare `parallel` canary is layout-sensitive.
// Under the interpreter's 0xCC CallStack poison the corrupted source is a wild
// pointer that `copy_closure` dereferences; with the param's live range modeled
// correctly the program runs clean and returns 540.
//
// fk(i) = i*(k+1);  inner g(i) = sum_{k=0..7} fk(i) = 36*i;
// apply8 sum over i=0..5 = 36 * (0+1+2+3+4+5) = 540.
TEST_CASE("Regalloc - loop-carried closure param capture", "[regalloc][closure-capture][exec]") {
    Strng source = R"(
        function apply8(int n,
                        closure(int) -> int f0, closure(int) -> int f1,
                        closure(int) -> int f2, closure(int) -> int f3,
                        closure(int) -> int f4, closure(int) -> int f5,
                        closure(int) -> int f6, closure(int) -> int f7) -> int {
            int total = 0;
            int i = 0;
            while (i < n) {
                closure() -> int g = closure() -> int {
                    return f0(i) + f1(i) + f2(i) + f3(i)
                         + f4(i) + f5(i) + f6(i) + f7(i);
                };
                total = total + g();
                i = i + 1;
            }
            return total;
        }
        function main() -> int {
            closure(int) -> int f0 = closure(int x) -> int { return x * 1; };
            closure(int) -> int f1 = closure(int x) -> int { return x * 2; };
            closure(int) -> int f2 = closure(int x) -> int { return x * 3; };
            closure(int) -> int f3 = closure(int x) -> int { return x * 4; };
            closure(int) -> int f4 = closure(int x) -> int { return x * 5; };
            closure(int) -> int f5 = closure(int x) -> int { return x * 6; };
            closure(int) -> int f6 = closure(int x) -> int { return x * 7; };
            closure(int) -> int f7 = closure(int x) -> int { return x * 8; };
            return apply8(6, f0, f1, f2, f3, f4, f5, f6, f7);
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result == 540);
}
