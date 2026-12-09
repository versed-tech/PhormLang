// ============================================================================
// Actor Runtime Race Regression Tests
// ============================================================================
//
// Targeted stress tests for specific suspected races in platphorm/actor_runtime.cpp.
// Each test amplifies one narrow window; under normal runs the races trip at
// low frequency (~13% on the flakiest actor test), so we compile
// the runtime with -DPHORM_RACE_PERTURB to widen each window with a 200µs
// sleep and make the race deterministic.
//
// Expected behavior:
//   - Built WITHOUT -DPHORM_RACE_PERTURB:
//       Tests run clean most of the time; a present race may flake.
//   - Built WITH -DPHORM_RACE_PERTURB, race present:
//       Tests reliably fail (SIGSEGV, deltaCount > 0, or a hang caught by timeout).
//   - Built WITH -DPHORM_RACE_PERTURB, races closed:
//       Tests pass cleanly.
//
// To build the runtime with perturbation enabled (from repo root, bash):
//   CL='-DPHORM_RACE_PERTURB' "/c/Program Files/Microsoft Visual Studio/2022/Community/MSBuild/Current/Bin/MSBuild.exe" PhormLang.sln -p:Configuration=Release -p:Platform=x64 -t:conphorm,phorm
//   touch platphorm/actor_runtime.cpp   # force recompile if unchanged
//
// Then run with PHORM_WORKERS=4. The default is hardware_concurrency/2, which
// on a small host can still resolve to 1 worker and would then only exercise
// main-vs-one-worker races; pinning it to 4 guarantees the worker-vs-worker CAS,
// cross-worker scheduling, and parallel cleanup paths are covered:
//   PHORM_MODULES_PATH=<repo>/scripts/modules PHORM_WORKERS=4 <repo>/x64/Release/conphorm.exe "[race]"
// ============================================================================

#include <platphorm/runtime_helpers.h>

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// ============================================================================
// Bug 1 — phorm_destroy_actor UAF between lock release and actor->userData read
// ============================================================================
//
// Suspect sequence (in phorm_destroy_actor):
//   1. lock actorsMutex_, find(actor) returns OK, unlock
//   2. [GAP]              ← worker can erase actor here, freeing RuntimeActor
//   3. state = actor->userData   ← UAF read on freed memory
//   4. killActor(actor)         ← UAF write: actor->status.store(Dead)
//
// Stress test: spawn short-lived actors in a tight loop, poll alive() until
// false, then let the handle's destructor call phorm_destroy_actor. Many
// iterations → many races with the worker's cleanup thread.
//
// Symptom: SIGSEGV, or silent VM-register corruption that shows up
// downstream as a >4 GiB phorm_alloc throw or a memcpy with non-canonical
// pointers. Also produces 1-off leaks when the race causes drop elaboration
// to be skipped on the aborted actor.

TEST_CASE("Actor race: phorm_destroy_actor vs worker cleanup", "[race][actor][memleak]") {
    // Bug 1 specifically: phorm_destroy_actor releasing actorsMutex_
    // between the map-lookup and the RuntimeActor deref. Use a trivial
    // int-arg actor so this test focuses purely on that lock-release
    // window. (The Array<string>-arg variant below adds a second,
    // independent concern — spawn-arg ownership transfer for reference
    // types — that would conflate two bugs into one test.)
    requireRunsCleanNoLeak(R"(
        actor worker(int id) {
            int x = id * 2;
            if (x < 0) { return; }
        }
        function main() -> int {
            int i = 0;
            while (i < 200) {
                actor<worker>* a = spawn(worker, i);
                wait_for_actor(a, -1);
                ++i;
            }
            return 0;
        }
    )", 0);
}

TEST_CASE("Actor race: spawn-arg ownership for handle-typed args (Array<string>)",
          "[race][actor][memleak][spawn-arg]") {
    // Separate from Bug 1: this exercises the spawn-arg ownership path
    // for a handle-typed arg (Array<string>, a size-8 thin-pointer
    // handle). The caller passes `clone(src)`, which creates an owned
    // temporary. Per the actor docs, "ownership is transferred to the
    // actor" — so the caller-side DROP on the temp must be suppressed
    // and the actor's cleanup must free the cloned array. If both
    // caller and actor see the same handle (shallow memcpy into heap
    // cell without zero-out and without CONSUME_SLOT) -> UAF under
    // ASan.
    //
    // The spawn-arg transfer for size-8 handle types (Array<T>, umap,
    // etc.) invokes the type's move constructor, which memcpy's the
    // pointer and zeros the source. Tagged [spawn-arg]; the Bug 1 test
    // above does not depend on it.
    requireRunsCleanNoLeak(spawnClonedStringsProgram(200, "wait_for_actor(a, -1);").c_str(), 0);
}

// Minimal variant: no cloned arg, smallest possible actor. Isolates the
// destroy-vs-cleanup race from array/string allocation noise. If the above
// test fails but this one passes, the bug is in arg-path cleanup, not the
// destroy path itself.
TEST_CASE("Actor race: destroy vs cleanup, minimal actor body", "[race][actor]") {
    requireRunsClean(R"(
        actor worker() { }
        function main() -> int {
            int i = 0;
            while (i < 500) {
                actor<worker>* a = spawn(worker);
                wait_for_actor(a, -1);
                ++i;
            }
            return 0;
        }
    )", 0);
}

// ============================================================================
// Bug 2 — phorm_actor_send UAF on actor->status and actor->mailboxMutex
// ============================================================================
//
// Suspect sequence (in phorm_actor_send):
//   1. actor = cast(actorId)
//   2. actor->status.load()   ← UAF if actor was erased
//   3. s_runtime->send(actor, msg)  → actor->mailboxMutex.lock()  ← lock on freed memory
//
// Stress test: send a message to an actor that's in the process of dying.
// The actor processes its one receive, marks completed, and the worker
// begins cleanup. Meanwhile main sends a second message on the stale
// handle. Under perturbation, the erase and the send are interleaved.

TEST_CASE("Actor race: send to actor that just returned", "[race][actor][memleak]") {
    // Send-spam: keep firing sends at the handle while the actor is
    // transitioning to Dead and being erased by the worker. The first send
    // wakes the receive() and the body returns immediately; subsequent
    // sends hit the actor at various stages of death. Without a lock on
    // the RuntimeActor* deref, one of them will race the erase.
    requireRunsCleanNoLeak(R"(
        actor worker() receives int {
            // Process one message and return, setting status → Dead.
            int msg = receive();
            if (msg < 0) { return; }
        }
        function main() -> int {
            int i = 0;
            while (i < 200) {
                actor<worker>* a = spawn(worker);
                send(a, 1);   // wakes actor; it runs and dies
                // Send-storm the dying actor — each send is an independent
                // race with the worker's cleanup/erase.
                int k = 0;
                while (k < 8) {
                    send(a, 2);
                    ++k;
                }
                wait_for_actor(a, -1);
                ++i;
            }
            return 0;
        }
    )", 0);
}

// ============================================================================
// Bug 3 -- killActor must notify mailboxCV waiters
// ============================================================================
//
// Suspect sequence: an actor blocked inside ActorRuntime::receive() is
// waiting on mailboxCV with the predicate "mailbox non-empty OR status Dead".
// If killActor flips status to Dead without notify_all, the waiter only
// wakes on a spurious wakeup. Meanwhile the worker loop sees status==Dead
// and erases the actor, destroying its mailboxMutex / mailboxCV while the
// waiter still holds a reference -- UB.
//
// This path is harder to hit from pure Phorm (killActor is C API, not
// directly exposed). The "explicit kill() on blocked receive" test below
// drives it; if Bug 3 manifests, that test hangs (caught by our run
// timeout in the fixture) or crashes.

// ============================================================================
// Multi-worker stress — worker-vs-worker race surface
// ============================================================================
//
// Above tests primarily exercise main-thread-vs-one-worker races. Under PHORM_WORKERS=4 the runtime has multiple
// workers competing for the same run queue, CAS'ing on the same
// RuntimeActors, and running concurrent cleanup paths. Keep many actors
// in flight simultaneously so workers actually contend, rather than the
// one-at-a-time spawn+wait pattern above.
TEST_CASE("Actor race: many concurrent actors in flight", "[race][actor][memleak]") {
    // actor<T>* is a raw pointer (weak reference) — no move() needed on
    // the push; copying the pointer is fine, and dropping either copy is
    // a no-op.
    requireRunsCleanNoLeak(R"(
        import array;
        actor _worker(int id) {
            int x = id * 2;
            if (x < 0) { return; }
        }
        function main() -> int {
            // Spawn N actors without waiting between them, then join.
            // With PHORM_WORKERS>=2, workers race each other on run-queue
            // pop, status CAS, and cleanup/erase.
            actor<_worker>*[] handles;
            reserve(handles, size_t(100));
            int i = 0;
            while (i < 100) {
                actor<_worker>* a = spawn(_worker, i);
                push(handles, a);
                ++i;
            }
            // Wait for all to die.
            int aliveCount = 1;
            int waits = 0;
            while (aliveCount > 0 && waits < 500) {
                aliveCount = 0;
                int j = 0;
                while (j < int(len(handles))) {
                    if (alive(handles[j])) { aliveCount = aliveCount + 1; }
                    ++j;
                }
                if (aliveCount > 0) { sleep_ms(1); }
                ++waits;
            }
            return 0;
        }
    )", 0);
}

TEST_CASE("Actor race: explicit kill() on blocked receive", "[race][actor]") {
    // Spawn an actor that blocks forever on receive(), then explicitly
    // kill() it. Actor handles are weak references (actor<T>* is a raw
    // pointer with no destructor), so handle drop alone does NOT kill
    // the actor — callers must invoke kill() to force termination
    // before the body returns naturally. This mirrors Erlang's exit(Pid,
    // kill) / Akka's stop(ref) / Tokio JoinHandle::abort().
    //
    // Bug 3 regression guard: killActor must notify_all on mailboxCV
    // AND scheduleActor on the Dead actor, so the worker's run-queue
    // drain pops it, the CAS fails with status==Dead, and the loop
    // falls through to the cleanup branch — the actor is erased
    // normally. Without that, run's teardown (waitForCompletion)
    // spins forever waiting on an actor that is both Dead and not-
    // cleaned-up, or the worker erases the RuntimeActor while the
    // fiber still holds references to its mailbox.
    requireRunsClean(R"(
        actor child() receives int {
            int m = receive();  // will park forever unless notified
            if (m == 0) { return; }
        }
        function main() -> int {
            int i = 0;
            while (i < 20) {
                actor<child>* c = spawn(child);
                // Give the worker a moment to start the actor and park
                // it on receive(), so the kill() below hits a truly-
                // blocked actor and exercises the killActor path.
                sleep_ms(2);
                kill(c);
                ++i;
            }
            return 0;
        }
    )", 0);
}

TEST_CASE("Actor race: a late Timer bit does not time out the next receive", "[race][actor]") {
    // The timer consumes a timed receive's deadline under its lock and publishes the Timer bit
    // after releasing it. A message can win that receive in between, and the bit then landed on
    // the actor's NEXT timed receive, which returned "timed out" at once. A Timer bit now counts
    // only when the call armed Timer and the timer consumed that call's deadline
    // (ActorRuntime::receiveTimedOut); any other is cleared. Main sends right around the
    // actors' deadlines; a timeout under a third of the timeout is the bug. It shows under
    // -DPHORM_RACE_PERTURB (a hook sits between the consume and the publish).
    requireRunsClean(R"(
        import array;
        import atomic;
        i64 g_early = 0;
        actor taker() receives int {
            for 0..30 : k {
                int v = 0;
                const u64 t = timer_start();
                const bool got = receive(&v, 9);
                if (!got && timer_elapsed_us(t) < 3000.0) { atomic_fetch_add_at(&g_early, 1); }
            }
        }
        function main() -> int {
            actor<taker>*[] live;
            for 0..20 : i { push(live, spawn(taker)); }
            for 0..100 : r {
                sleep_ms(8 + int(r % 3));
                for 0..len(live) : i { send(live[i], 1); }
            }
            for 0..len(live) : i { kill(live[i]); }
            return g_early == 0 ? 0 : 1;
        }
    )", 0);
}

TEST_CASE("Actor race: timer wake vs the death of its actor", "[race][actor]") {
    // processExpiredTimers pops expired entries under timerMutex_ and wakes their actors
    // after releasing it. An actor killed or sent to right at its deadline can finish and
    // be reclaimed by another worker in between, and the wake then wrote to freed memory
    // (a perturb-build detector counted 877 such touches in one run of this program). The
    // timer path now holds a reference across the wakes, and the reclaimer's final check is
    // made under timerMutex_. A plain build shows nothing; Release+ASan reports the use after
    // free, and -DPHORM_RACE_PERTURB prints "[timer-detector]" for every one.
    requireRunsClean(R"(
        import array;
        actor sleeper() receives int {
            int v = 0;
            const bool got = receive(&v, 5);
            if (got && v < 0) { return; }
        }
        function main() -> int {
            for 0..40 : round {
                actor<sleeper>*[] live;
                for 0..50 : i { push(live, spawn(sleeper)); }
                sleep_ms(3 + int(round % 5));
                for 0..len(live) : i {
                    if (round % 2 == 0) { kill(live[i]); } else { send(live[i], 1); }
                }
                for 0..len(live) : i {
                    if (!wait_for_actor(live[i], 10000)) { return 1; }
                }
            }
            return 0;
        }
    )", 0);
}
