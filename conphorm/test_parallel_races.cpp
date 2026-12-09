// ============================================================================
// Thread / Parallel Runtime Race Regression Tests
// ============================================================================
//
// Targeted stress tests for suspected races in:
//   - platphorm/thread_runtime.cpp (spawn, join, atomic, mutex, condvar)
//   - scripts/modules/thread.phorm        (parallel() work-stealing, CV completion)
//
// Analogue of test_actor_races.cpp for the thread subsystem. Each test
// amplifies one narrow window. Normally the races trip at low frequency
// (~17% for parallel() under the full conphorm suite), so the runtime is compiled with -DPHORM_RACE_PERTURB to widen
// each window with a 200µs sleep and make the race deterministic.
//
// Expected behavior:
//   - Built WITHOUT -DPHORM_RACE_PERTURB:
//       Tests run clean most of the time; a present race may flake.
//   - Built WITH -DPHORM_RACE_PERTURB, race present:
//       Tests reliably fail (wrong value, hang caught by timeout, or SIGSEGV).
//   - Built WITH -DPHORM_RACE_PERTURB, races closed:
//       Tests pass cleanly.
//
// To build the runtime with perturbation enabled (from repo root, bash):
//   CL='-DPHORM_RACE_PERTURB' "/c/Program Files/Microsoft Visual Studio/2022/Community/MSBuild/Current/Bin/MSBuild.exe" PhormLang.sln -p:Configuration=Release -p:Platform=x64 -t:conphorm,phorm
//   touch platphorm/thread_runtime.cpp   # force recompile if unchanged
//
// Then run:
//   PHORM_MODULES_PATH=<repo>/scripts/modules <repo>/x64/Release/conphorm.exe "[thread-race]"
// ============================================================================

#include <platphorm/runtime_helpers.h>

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// ============================================================================
// Hypothesis 1 — atomic fetch_add ordering & correctness under contention
// ============================================================================
//
// parallel() relies on atomic_fetch_add for work distribution. Every idx
// in [0, count) must be handed out exactly once. If the atomic were weak
// or the wrapper dropped a value under contention, two workers could get
// the same idx (one write lost) or no worker gets some idx (leaves buf
// slot zero -- the parallel() flake's failure signature).
//
// Stress test: N threads each fetch_add M times, verify final == N*M.
// Under PHORM_RACE_PERTURB the yield between the stored fetch_add and
// the caller using `prev` stretches the window every single call.

TEST_CASE("Thread race: atomic fetch_add contention correctness",
          "[thread-race][atomic]") {
    requireRunsClean(R"(
        import thread;
        import atomic;
        function main() -> int {
            atomic<i64> counter;
            atomic<i64>* counter_p = &counter;
            i64<16> handles;
            int nw = 8;
            int perThread = 1000;
            int w = 0;
            while (w < nw) {
                closure() -> void worker = closure() -> void {
                    int j = 0;
                    while (j < perThread) {
                        fetch_add(counter_p, i64(1));
                        ++j;
                    }
                };
                Thread th = spawn_thread(worker);
                if (th.tag == Thread::ok) { handles[w] = th.ok; }
                ++w;
            }
            w = 0;
            while (w < nw) { join(handles[w]); ++w; }
            i64 final_val = counter.load();
            if (final_val != i64(nw) * i64(perThread)) { return 1; }
            return 0;
        }
    )", 0);
}

// ============================================================================
// Hypothesis 2 — Mesa-CV lost wakeup in parallel()'s done_h / CV pattern
// ============================================================================
//
// parallel() has each worker fetch_add(done_h, -1); the worker whose
// decrement returned 1 (== last) takes the mutex and notifies. The
// caller, after its own decrement, takes the mutex and `while (load >
// 0) wait`.
//
// Hazard: if the notifier fires BEFORE the waiter enters cv_wait (i.e.,
// between the caller's atomic_load returning >0 and cv_wait parking on
// the CV), the signal is lost. Protection: the predicate is re-checked
// under the mutex on each wake -- which is what this test actually
// verifies, and it holds for any condition variable.
//
// NOTE: there is no artificial widener for this window. CondVar is a
// library type over the OS primitive, so the window lives inside
// SleepConditionVariableSRW / pthread_cond_wait, which we cannot
// instrument, and PHORM_RACE_PERTURB does not stretch it -- the test
// still drives the notify-before-wait shape, just at whatever rate the
// scheduler gives it.
//
// Test: run parallel() with tiny count (ensures only a few workers,
// likely hitting the CV wait) in a tight loop; verify main never hangs
// and return is 0. Under perturbation the scheduler forces the
// notify-before-wait interleave on a significant fraction of iterations.

TEST_CASE("Thread race: parallel() CV lost wakeup", "[thread-race][cv][parallel]") {
    requireRunsClean(R"(
        import thread;
        function main() -> int {
            int iter = 0;
            while (iter < 40) {
                int<8> buf;
                int* p = &buf[0];
                parallel(8, closure(i64 i) -> void {
                    *(p +@ int(i)) = int(i) + 100;
                });
                int j = 0;
                while (j < 8) {
                    if (*(p +@ j) != j + 100) { return 1; }
                    ++j;
                }
                ++iter;
            }
            return 0;
        }
    )", 0);
}

// ============================================================================
// Hypothesis 3 — parallel() work-distribution: every idx is handed out
// exactly once, and every worker actually writes its slot before return
// ============================================================================
//
// The parallel() flake's pattern, wrapped as a Catch2 test. Expected:
// buf[i] == i*3 for every i. Failure mode: some buf[i] is zero (worker never wrote) or stale
// (worker wrote but wrote got reordered past join).

TEST_CASE("Thread race: parallel() buffer-write correctness",
          "[thread-race][parallel]") {
    requireRunsClean(R"(
        import thread;
        function run_one() -> int {
            int<10> buf;
            int* p = &buf[0];
            parallel(10, closure(i64 i) -> void {
                *(p +@ int(i)) = int(i) * 3;
            });
            int j = 0;
            while (j < 10) {
                if (*(p +@ j) != j * 3) { return 1; }
                ++j;
            }
            return 0;
        }
        function main() -> int {
            int iter = 0;
            while (iter < 50) {
                if (run_one() != 0) { return 1; }
                ++iter;
            }
            return 0;
        }
    )", 0);
}

// ============================================================================
// Hypothesis 4 — parallel() with body that atomic-accumulates: every
// call to body must actually land in the accumulator
// ============================================================================
//
// Stronger than Hypothesis 3: if any worker's body call is dropped
// (e.g., because the worker's closure env got torn down mid-flight),
// the sum will be short. Also detects double-counting.

TEST_CASE("Thread race: parallel() accumulator sum correctness",
          "[thread-race][parallel][atomic]") {
    requireRunsClean(R"(
        import thread;
        import atomic;
        function main() -> int {
            atomic<i64> sum;
            atomic<i64>* sum_p = &sum;
            int iter = 0;
            while (iter < 30) {
                parallel(20, closure(i64 i) -> void {
                    fetch_add(sum_p, i + i64(1));
                });
                ++iter;
            }
            i64 actual = sum.load();
            // Sum per iter: 1+2+...+20 = 210. Across 30 iters: 6300.
            if (actual != i64(6300)) { return 1; }
            return 0;
        }
    )", 0);
}

// ============================================================================
// Hypothesis 5 — spawn+join tight loop: the registry lock must protect
// find() / emplace() / erase() transitions cleanly
// ============================================================================
//
// Reveals registry races: concurrent spawns racing for s_nextThreadId,
// and the window between id reservation and emplace where a join on
// that id would find nothing. Under PHORM_RACE_PERTURB the yield right
// after id reservation makes the register-before-emplace window visible.

TEST_CASE("Thread race: spawn+join tight loop", "[thread-race][spawn][join]") {
    requireRunsClean(R"(
        import thread;
        function main() -> int {
            int iter = 0;
            while (iter < 200) {
                closure() -> void body = closure() -> void {
                    int local = 0;
                    int j = 0;
                    while (j < 3) { local = local + j; ++j; }
                };
                Thread th = spawn_thread(body);
                if (th.tag == Thread::ok) { join(th.ok); }
                ++iter;
            }
            return 0;
        }
    )", 0);
}

// ============================================================================
// Hypothesis 6 — closure capture deep-copy when the outer closure
// captures another closure (parallel()'s worker captures body)
// ============================================================================
//
// parallel()'s internal `worker` closure captures `body`. When
// spawn_thread deep-copies worker's env across the thread boundary,
// `body` must be deep-cloned (new heap struct + fresh env) so the
// thread owns its own body. If env_copy shallow-copies and merely
// aliases the 24/40-byte closure handle, every worker thread AND the
// caller's body all point to the same heap struct. Then:
//
//   - The thread's runEnvDrop destroys "its" body on exit
//   - The caller's `body` destructor then runs on a freed closure
//   → double-free or UAF (ASan would catch; tracker reports double-free).
//
// Test pattern: body itself captures an owning value (a `string`) so
// the env_copy has something non-trivial to clone. Many iterations;
// under ASan any aliasing shows up immediately.

TEST_CASE("Thread race: parallel() closure deep-copy of captured closure",
          "[thread-race][parallel][closure][memleak]") {
    requireRunsCleanNoLeak(R"(
        import thread;
        import atomic;
        import string;
        function main() -> int {
            int iter = 0;
            while (iter < 20) {
                string tag = "parallel-capture-test-string-longer-than-sso";
                atomic<i64> touched;
                atomic<i64>* touched_p = &touched;
                parallel(8, closure(i64 i) -> void {
                    if (len(tag) > size_t(0)) {
                        fetch_add(touched_p, i64(1));
                    }
                });
                i64 n = touched.load();
                if (n != i64(8)) { return 1; }
                ++iter;
            }
            return 0;
        }
    )", 0);
}

// ============================================================================
// Hypothesis 7 — sync-primitive lifetime: parallel() destroys its
// atomic/mutex/cv handles after join. If any worker is still touching
// them when destroy fires, UB.
// ============================================================================
//
// join() blocks until the std::thread lambda returns, which includes
// runEnvDrop. So — by construction — no worker should be touching the
// primitives after join. But if join silently no-ops (handle not found
// in registry, e.g., because spawn hit the id-reservation race above),
// destroy runs too early.
//
// Test: repeated back-to-back parallel() calls with bodies that keep
// workers busy for variable durations. Under perturbation and ASan, a
// destroy-before-worker-done lands on ASan's radar.

TEST_CASE("Thread race: parallel() sync-primitive lifetime",
          "[thread-race][parallel][memleak]") {
    requireRunsCleanNoLeak(R"(
        import thread;
        function main() -> int {
            int iter = 0;
            while (iter < 30) {
                parallel(6, closure(i64 i) -> void {
                    int local = 0;
                    int j = 0;
                    while (j < int(i) + 4) {
                        local = local + j * int(i);
                        ++j;
                    }
                });
                ++iter;
            }
            return 0;
        }
    )", 0);
}

// ============================================================================
// Hypothesis 8 — parallel() single-worker fast path (count == 1)
// ============================================================================
//
// parallel() short-circuits count <= 0 and count == 1 to skip the
// spawn/CV/join machinery. The fast path doesn't exercise the same
// cleanup code, so leaks can slip through. Also exercises count == 0 edge case.

TEST_CASE("Thread race: parallel() count=0 and count=1 fast paths",
          "[thread-race][parallel][fast-path]") {
    requireRunsCleanNoLeak(R"(
        import thread;
        function main() -> int {
            int<4> buf;
            int* p = &buf[0];
            int iter = 0;
            while (iter < 100) {
                // count=0: body never runs, no leak
                parallel(0, closure(i64 i) -> void {
                    *(p +@ int(i)) = 999;
                });
                // count=1: body runs once inline, no spawn
                parallel(1, closure(i64 i) -> void {
                    *(p +@ int(i)) = 7;
                });
                if (buf[0] != 7) { return 1; }
                buf[0] = 0;
                ++iter;
            }
            return 0;
        }
    )", 0);
}

// ============================================================================
// Hypothesis 9 — parallel() with count >> thread_count: work-stealing
// loop must cover every idx even when nw << count
// ============================================================================
//
// When count > nw, each worker runs body multiple times via the
// atomic counter. If the fetch_add returning >= cnt fails to cleanly
// break the while(true) loop (e.g., off-by-one on the comparison, or
// memory_order too weak for the post-loop done_h decrement to
// synchronize), some idx values go unhandled.

TEST_CASE("Thread race: parallel() count >> thread_count work-stealing",
          "[thread-race][parallel]") {
    requireRunsClean(R"(
        import thread;
        import atomic;
        function main() -> int {
            int N = 500;
            atomic<i64> count;
            atomic<i64>* count_p = &count;
            parallel(N, closure(i64 i) -> void {
                fetch_add(count_p, i64(1));
            });
            i64 actual = count.load();
            if (actual != i64(N)) { return 1; }
            return 0;
        }
    )", 0);
}

// ============================================================================
// Hypothesis 10 — multiple parallel() calls in sequence: state must
// not accumulate
// ============================================================================
//
// Each parallel() creates fresh atomic/mutex/cv handles and destroys
// them. If any of those destroys is a no-op (because of a pre-destroy
// race), a subsequent parallel() call inherits stale state.

TEST_CASE("Thread race: many sequential parallel() calls no cross-talk",
          "[thread-race][parallel][memleak]") {
    requireRunsCleanNoLeak(R"(
        import thread;
        function main() -> int {
            int iter = 0;
            while (iter < 100) {
                int<8> buf;
                int* p = &buf[0];
                parallel(8, closure(i64 i) -> void {
                    *(p +@ int(i)) = int(i) + 1;
                });
                int j = 0;
                int sum = 0;
                while (j < 8) {
                    sum = sum + *(p +@ j);
                    ++j;
                }
                if (sum != 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8) { return 1; }
                ++iter;
            }
            return 0;
        }
    )", 0);
}

// ============================================================================
// Hypothesis 11 — mutex lock/unlock contention: the std::mutex wrappers
// must provide correct mutual exclusion and visibility
// ============================================================================
//
// Direct test of the `Mutex` value type (the platform's own lock via FFI -- SRWLOCK / pthread_mutex_t, no intrinsics) with a shared
// non-atomic counter. Any visibility bug shows up as lost increments.

TEST_CASE("Thread race: mutex-guarded counter", "[thread-race][mutex]") {
    requireRunsClean(R"(
        import thread;
        function main() -> int {
            Mutex mtx;              // zero-init; nothing to create or destroy
            Mutex* mp = &mtx;       // closures capture by value -- capture the pointer
            // Shared mutable buffer (via stack pointer) — the mutex is
            // supposed to serialize access.
            int<1> cell;
            int* pcell = &cell[0];
            *pcell = 0;
            i64<16> handles;
            int nw = 8;
            int perThread = 500;
            int w = 0;
            while (w < nw) {
                closure() -> void worker = closure() -> void {
                    int j = 0;
                    while (j < perThread) {
                        lock(mp);
                        *pcell = *pcell + 1;
                        unlock(mp);
                        ++j;
                    }
                };
                Thread th = spawn_thread(worker);
                if (th.tag == Thread::ok) { handles[w] = th.ok; }
                ++w;
            }
            w = 0;
            while (w < nw) { join(handles[w]); ++w; }
            int final_v = *pcell;
            if (final_v != nw * perThread) { return 1; }
            return 0;
        }
    )", 0);
}

// ============================================================================
// Hypothesis 12 — spawn failure path: handles[w] stays uninitialized
// and the subsequent join(garbage) must not crash or mis-behave
// ============================================================================
//
// Not a race per se, but a latent hazard: the parallel() code has
// `if (th.tag == Thread::ok) { handles[w] = th.ok; }` with no else. If
// spawn_thread ever fails, the stack slot is garbage and join(garbage)
// is called later. phorm_thread_join handles unknown handles
// gracefully (find() misses, silent return). This test confirms that.

TEST_CASE("Thread race: join on unknown handle is a no-op",
          "[thread-race][join]") {
    requireRunsClean(R"(
        import thread;
        function main() -> int {
            // Deliberately pass IDs that were never registered.
            join(i64(999999));
            join(i64(-1));
            join(i64(0));
            return 0;
        }
    )", 0);
}
