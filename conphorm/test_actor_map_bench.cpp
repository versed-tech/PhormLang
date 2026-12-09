// ============================================================================
// Actor runtime scaling microbench
// ============================================================================
//
// Measures throughput of a spawn+wait workload as a function of worker
// count. The main use is detecting scaling regressions in the actor
// runtime's shared state -- runQueueMutex_ or actorsMutex_ (each
// serializes all workers on a single std::mutex).
//
// Run with:
//   PHORM_MODULES_PATH=... PHORM_WORKERS=N conphorm.exe "[.benchmark][actor-rq]"
//
// Sweep N = 1, 2, 4, 8 by invoking conphorm four times with different
// PHORM_WORKERS values. PHORM_WORKERS is read once at actor-runtime
// startup, so varying it within one process isn't possible; the
// invocation pattern is the canonical way.
//
// Without perturb (default build):
//   The spawn+wait path is dominated by body execution and stack
//   setup, not mutex contention. Scaling is near-linear up to
//   ~hardware_concurrency -- measured W=1: 63/s,
//   W=8: 515/s (~8x). This configuration is the "production-ish"
//   reading and is noisy for detecting mutex-specific regressions.
//
// With perturb (CL='-DPHORM_RACE_PERTURB' build):
//   A 200µs sleep is injected inside runQueueMutex_'s push and pop
//   critical sections (see actor_runtime.cpp). Under a single-queue
//   runtime, all workers serialize through one 200µs window, and
//   throughput collapses to ~30 actors/s **regardless of worker
//   count**. Measured on a single-queue runtime:
//     W=1: 26/s, W=2: 31/s, W=4: 31/s, W=8: 31/s   (no scaling)
//   A sharded or work-stealing run queue should recover most of
//   the native-throughput scaling curve — each shard can be in its
//   critical section independently, so perturb amplifies per-shard
//   but not cross-shard.
//
// Use 200 actors (ideally finishes in <10s even at W=1 under perturb)
// rather than 50k — perturb + large N pins memory since all actors
// stay alive until the final drain loop runs.
// ============================================================================

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <chrono>
#include <cstdio>

namespace {

// Run a canned actor-spawn-wait workload on a fresh Runtime and
// report wall-clock ms + actors/sec. `total` ops; caller picks a value
// that's big enough to overcome measurement noise but small enough to
// keep the run under ~10s on the slowest (1-worker under perturb) config.
void runActorMapBench(const char* label, int total) {
    Runtime rt;

    // Phorm script that self-times via timer_start / timer_elapsed_ms —
    // compile and bootstrap costs are outside the timer, so what we
    // measure is actor-runtime work (spawn, schedule, pop, run, cleanup,
    // wait notify). The script prints its own actors/s line; the C++
    // side just asserts a clean return.
    std::string text;
    text  = "actor _mbw(int id) { int x = id; if (x < 0) { return; } }\n";
    text += "function main() -> int {\n";
    text += "    int total = " + std::to_string(total) + ";\n";
    text += "    actor<_mbw>*[] hs;\n";
    text += "    reserve(hs, size_t(total));\n";
    text += "    size_t t0 = timer_start();\n";
    text += "    int i = 0;\n";
    text += "    while (i < total) { push(hs, spawn(_mbw, i)); i = i + 1; }\n";
    text += "    int j = 0;\n";
    text += "    while (j < total) { wait_for_actor(hs[j], -1); j = j + 1; }\n";
    text += "    double ms = timer_elapsed_ms(t0);\n";
    text += "    double rate = double(total) / (ms / 1000.0);\n";
    text += "    print(`  [actor-rq:";
    text += label;
    text += "] {total} actors in {ms:.1f}ms ({rate:.0f} actors/s)`);\n";
    text += "    return 0;\n";
    text += "}\n";
    Strng src(text.c_str(), text.size());

    auto result = rt.run(src, g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

} // namespace

TEST_CASE("Actor runtime: spawn+wait scaling", "[.benchmark][actor-rq]") {
    // 10k actors — large enough that per-actor runtime work dominates
    // over any per-run overhead the timer might still see. Sweep
    // PHORM_WORKERS between invocations to plot the scaling curve.
    runActorMapBench("spawn+wait", 10000);
}
