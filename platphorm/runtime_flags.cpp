// The runtime's flags (runtime_flags.h). The compiler's are in transphorm/phorm_flags.cpp.
#include <platphorm/runtime_flags.h>

// ---- JIT / compile-time debug gates ----------------------------------------
Flag kJit           {"jit",            FlagTier::Stable, CacheImpact::RuntimeOnly, true,  "JIT compilation, the default; jit=0 runs the interpreter"};
Flag kJitDebug      {"jit-debug",      FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "verbose JIT-compilation debug output"};
Flag kComptimeDebug {"comptime-debug", FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace compile-time evaluation"};

// ---- The Phorm heap and its tracker ----------------------------------------
// Default off: a matched pair carries no diagnostic information (the leak report sums only unmatched
// allocs), and retaining them makes a pooled pointer's history grow without bound as the pool
// recycles it -- measured as the dominant cost of coroutine create/destroy.
//
// Turn it on to inspect a pointer's complete event trace.
Flag kFullAllocHistory{"full-alloc-history", FlagTier::Debug, CacheImpact::RuntimeOnly, false, "alloc tracker retains EVERY alloc/free event per pointer, instead of cancelling matched pairs"};
Flag kFillFreed     {"fill-freed",     FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "fill every freed phorm-heap block with 0xDD before releasing it, and make realloc always move, so a use after free reads the pattern on every platform (needs track-allocs)"};
Flag kFreeDebug     {"free-debug",     FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace every phorm-heap alloc AND free with its resolved call site, so a leaked pointer can be compared against the sibling that was freed"};
// Default ON, and the whole gate depends on it -- turn it OFF only for benchmarking or a production
// run that never reads the ledger.
//
// Costs roughly 50ns per operation and, being a shared map plus shared counters, caps
// allocation-heavy throughput at about 1.3x across 8 threads where the bare allocator scales 5.6x.
//
// This flag exists ONLY when the PHORM_TRACK_ALLOCS compile-time define is set; without it the
// tracker and this check are both compiled out entirely.
Flag kTrackAllocs          {"track-allocs",           FlagTier::Stable, CacheImpact::RuntimeOnly, true,  "record every phorm-heap alloc/free, for leak, double-free and free-of-never-allocated detection"};
Flag kAllocLimitMb         {"alloc-limit-mb",         FlagTier::Tuning, CacheImpact::RuntimeOnly, -1,    "heap allocation limit in MB (-1 = unlimited)"};
Flag kAllocJitter          {"alloc-jitter",           FlagTier::Tuning, CacheImpact::RuntimeOnly, true,  "Phorm heap: offset a block of 64 KB and up only when a recent one already occupies its cache-set residue, so equally-sized allocations do not share a set. Default ON. =0 disables"};
Flag kAllocPlaceSpread     {"alloc-place-spread",     FlagTier::Tuning, CacheImpact::RuntimeOnly, true,  "Phorm heap: a large block that must move off a taken cache-set residue takes the free residue farthest from the recent ones, not the lowest free. Default ON; =0 restores the lowest free"};

// ---- FFI --------------------------------------------------------------------
Flag kFfiDebug      {"ffi-debug",      FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace FFI call details"};

// ---- Actors, threads, fibers ------------------------------------------------
Flag kWorkers              {"workers",                FlagTier::Stable, CacheImpact::RuntimeOnly, -1,    "actor worker-thread count (-1 = hardware_concurrency/2)"};
Flag kActorStackKb         {"actor-stack-kb",         FlagTier::Stable, CacheImpact::RuntimeOnly, -1,    "per-actor fiber stack KB (-1 = default 16)"};
Flag kFatalStopMs          {"fatal-stop-ms",          FlagTier::Tuning, CacheImpact::RuntimeOnly, 1000,  "after a panic, how long actors and spawned threads get to stop before teardown; any still running keep the program's memory (leaked) instead of having it freed under them"};
// 'compact' follows BEAM's default (+scl): keep load on as few workers as possible and wake another
// only once queue depth exceeds actor-sched-wake-depth. 'spread' round-robins every non-worker push
// across all shards and wakes a parked worker whenever the target shard was empty.
//
// Measured on spawn+wait @8 workers: compact ~480k actors/s against spread ~385k, with compute-bound
// 8-actor scaling unchanged.
Flag kActorSched           {"actor-sched",            FlagTier::Tuning, CacheImpact::RuntimeOnly, "",    "actor run-queue policy: 'compact' (empty = the default) or 'spread'"};
// BEAM's +swt analogue: low spreads work sooner, high compacts harder and bounces actors between
// workers less.
Flag kActorSchedWakeDepth  {"actor-sched-wake-depth", FlagTier::Tuning, CacheImpact::RuntimeOnly, 1,     "under actor-sched=compact, the accumulated run-queue depth at which a parked worker is woken"};
// 0 = unbounded, probe every shard. Bounds the push at O(probes) atomic loads instead of O(workers):
// 8 is inert at or below 8 workers (where the policy was measured) and caps the cost on a many-core
// host.
Flag kActorSchedProbes     {"actor-sched-probes",     FlagTier::Tuning, CacheImpact::RuntimeOnly, 8,     "under actor-sched=compact, how many shards a non-worker push probes for one under the wake depth"};
// 64 ~ 400ns. Raising it catches bursty pushes without a park/unpark syscall, but a spinning worker
// steals issue slots from the producer: measured 2048 cutting spawn+wait throughput to under half at
// EVERY worker count, including 1.
Flag kActorSpinIters       {"actor-spin-iters",       FlagTier::Tuning, CacheImpact::RuntimeOnly, 64,    "worker pre-park spin iterations over the lock-free shard size hints (BEAM's +sbwt analogue)"};
// BEAM's BUMP_REDS. The size is a runtime ARGUMENT, so no static loop-body cost can see it: a 256KB
// copy and a 16-byte copy are the same instruction to every static model.
//
// Measured without it, a 256KB-memcpy loop held its worker for 86us per quantum against ~1us for
// other actors -- a 94x fairness gap the floor cannot close. Default 64 (one cache line); 0 disables
// the bump.
Flag kReductionBytesPerUnit {"reduction-bytes-per-unit", FlagTier::Tuning,  CacheImpact::RuntimeOnly,  64,    "bytes of bulk memory traffic (memcpy/memset/memmove) charged as ONE reduction"};
// ModuleOutput, not RuntimeOnly: the compiler's preemption-check hoist bounds the charge it folds
// by it (Ssa::ReductionCost), so a different budget compiles different code. 35000 from
// bench/actor_budget.phorm with the inline check and actor loops charged their real cost: where
// both benches stop improving (fib 4.9 ms, a 50M-iteration loop ~68 ms; no gain past it to
// 100000) with another actor waiting 6.0 us; the wait grows ~0.17 us per 1000.
Flag kActorReductionBudget  {"actor-reduction-budget",  FlagTier::Tuning,  CacheImpact::ModuleOutput, 35000, "reductions (instruction-cost units) an actor runs before it yields its worker"};
// A kill resumes the actor and it returns through its frames' drops (docs/plans/actor_kill_cleanup.md
// (A)): each preemption check of actor code, and each suspend call of a frame owning something, has
// an unwind edge. Off, a kill discards the frames below the body and their locals leak.
// ModuleOutput: the compiler emits the edges, the runtime's kill and switch read it.
Flag kActorKillUnwind       {"actor-kill-unwind",       FlagTier::Internal, CacheImpact::ModuleOutput, true, "a killed actor returns through its frames' drops; off, only the body's own locals are dropped"};
Flag kDumpRuntimeStats     {"dump-runtime-stats",     FlagTier::Debug,  CacheImpact::RuntimeOnly, 0,     "actor-runtime stats dump period (0 = off, N = every N actor exits)"};
Flag kDebugLocks           {"debug-locks",            FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "debug actor lock ordering"};
Flag kSkipSchedule         {"skip-schedule",          FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "skip actor scheduling (debug)"};
Flag kAvTrace             {"av-trace",               FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "print every access violation the fiber SEH handler sees, with the actor / coroutine state its redirect decision reads"};
// Separate from actor-trace on purpose. Painting the stack is what makes the
// high-water mark readable, but it also makes every page of every fiber stack
// resident, which is the exact cost rawAllocStack's demand-zero commit exists to
// avoid. Tying it to the trace made "paint" and "print" one switch, so a run that
// changed behaviour could not say which half did it.
Flag kActorStackPaint      {"actor-stack-paint",      FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "fill each JIT actor fiber stack with 0xCD at spawn so the reclaim path can report a high-water mark; forces every stack page resident"};
Flag kStackBisect         {"stack-bisect",           FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "context-switch stack bisection (pre-alloc slots, no-op free)"};
Flag kDispatchPublishTrace {"dispatch-publish-trace", FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "log every publish and unpublish of the process JIT dispatch table, with the thread doing it"};

// ---- Tracing ----------------------------------------------------------------
Flag kProfileCompiler      {"profile-compiler",       FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "profile the compiler itself"};
Flag kTraceDir             {"trace-dir",              FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "directory for per-thread trace files"};
Flag kActorTrace           {"actor-trace",            FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "per-thread actor-runtime trace (phorm_trace.h)"};
Flag kIoBindSyncAccepted   {"io-bind-sync-accepted",  FlagTier::Internal, CacheImpact::RuntimeOnly, false, "bind a socket a sync accept or connect hands out to the I/O completion port at once, rather than at its first overlapped op"};
Flag kActorKeepWorker      {"actor-keep-worker",      FlagTier::Internal, CacheImpact::RuntimeOnly, true, "a spent reduction budget with no other actor runnable re-arms in place instead of switching to the worker. Default ON"};
Flag kActorPreemptStats    {"actor-preempt-stats",    FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "count spent budgets by whether another actor was runnable, time each until the actor resumes, and print the totals when the actor runtime stops"};
Flag kThreadTrace          {"thread-trace",           FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "per-thread thread-runtime trace (phorm_trace.h)"};
Flag kUnwindTrace          {"unwind-trace",           FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "per-thread JIT unwind trace (phorm_trace.h)"};

// READ FROM PHORM, NOT FROM C++, and that is the whole reason it is here.
// `webserver.phorm` getenv's PHORM_AUTO_SHUTDOWN_SEC so a test server shuts
// itself down instead of needing a killer; nothing in the compiler consults it.
//
// It still has to be DECLARED, because `validateEnv` rejects any PHORM_-prefixed
// environment variable no flag claims -- the registry owns that namespace, and
// the strictness is deliberate (a typo'd knob should be loud, not silent). A
// Phorm program wanting a variable in it therefore declares it here, which is
// also how `PHORM_DUMP_RUNTIME_STATS` works from ws_echo_server.
Flag kAutoShutdownSec      {"auto-shutdown-sec",      FlagTier::Debug,  CacheImpact::RuntimeOnly, 0,     "seconds after which webserver.phorm's serve() loop exits on its own (0 = never); read by Phorm code, not the compiler"};
