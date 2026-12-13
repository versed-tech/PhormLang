#pragma once

// ============================================================================
// runtime_flags.h -- the flags the RUNTIME reads (platphorm), and so the only ones an AOT
// image links.
//
// The rest are the compiler's (transphorm/phorm_flags.h, which includes this file, so compiler
// code still sees every flag through one header). The split is by who READS a flag: one read by
// both layers lives here, in the lower one. Linking the compiler's 480-odd flags into every image
// would cost 300 KB of static-constructor code. Runtime code includes only this header, so
// reading a compiler flag from it does not compile.
//
// Definitions: runtime_flags.cpp. Conventions (tiers, CacheImpact): transphorm/phorm_flags.h.
// ============================================================================

#include <platphorm/flag_registry.h>

// ---- JIT / compile-time debug gates read through jit_debug.h / comptime_debug.h ----
extern Flag kJit;            // PHORM_JIT: JIT compilation (the default; 0 = interpreter)
extern Flag kJitDebug;       // PHORM_JIT_DEBUG
extern Flag kComptimeDebug;  // PHORM_COMPTIME_DEBUG

// ---- The Phorm heap and its tracker ----
extern Flag kFullAllocHistory;  // PHORM_FULL_ALLOC_HISTORY
extern Flag kFillFreed;         // PHORM_FILL_FREED
extern Flag kFreeDebug;         // PHORM_FREE_DEBUG
// Runtime gate for the alloc tracker. Only meaningful when the PHORM_TRACK_ALLOCS
// compile-time define is set; without the define the tracker and every read of
// this flag compile out, so there is not even a branch left in the alloc path.
extern Flag kTrackAllocs;
extern Flag kAllocLimitMb;
extern Flag kAllocJitter;        // phorm_alloc: vary large-block start offsets (A/B)
extern Flag kAllocPlaceSpread;   // phorm_alloc: a moved large block takes the farthest free residue (A/B)

// ---- FFI ----
extern Flag kFfiDebug;       // PHORM_FFI_DEBUG

// ---- Actors, threads, fibers ----
extern Flag kWorkers, kActorStackKb, kDumpRuntimeStats, kDebugLocks, kSkipSchedule;
extern Flag kFatalStopMs;   // a panic's bounded stop of actors and threads (image_run.h)
// Actor run-queue policy knobs. kActorSched picks spread (ours) vs compact
// (BEAM's +scl default); the other two are the BEAM +swt / +sbwt analogues.
extern Flag kActorSched, kActorSchedWakeDepth, kActorSchedProbes, kActorSpinIters;
extern Flag kReductionBytesPerUnit;
extern Flag kActorReductionBudget;
extern Flag kActorKillUnwind;     // a killed actor returns through its frames' drops (actor_kill_cleanup.md)
extern Flag kActorStackPaint;   // 0xCD fill of JIT fiber stacks -> high-water mark
extern Flag kAvTrace;           // every AV the fiber SEH handler sees, with its decision state
extern Flag kStackBisect;
extern Flag kDispatchPublishTrace;

// ---- Tracing ----
extern Flag kProfileCompiler, kTraceDir;
extern Flag kActorTrace, kThreadTrace, kUnwindTrace;   // phorm_trace.h TraceCategory gates
extern Flag kActorPreemptStats, kActorKeepWorker;

// PHORM_AUTO_SHUTDOWN_SEC. Declared here but read from PHORM, not from C++:
// `webserver.phorm` getenv's it so a test server exits on its own. The registry
// owns the whole PHORM_ namespace and rejects any name in it that no flag
// declares, so a Phorm-side variable still has to be declared -- see the note at
// the definition. A runtime flag because the programs that read it also run as images.
extern Flag kAutoShutdownSec;
