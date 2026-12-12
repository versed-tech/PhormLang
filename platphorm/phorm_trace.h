// phorm_trace.h — shared per-thread file tracing infrastructure.
//
// Used by actor_runtime (actorTrace) and thread_runtime (threadTrace).
// Each category has its own env var, file prefix, compile-time gate, and
// per-thread file handle — but they share path resolution, timestamp
// capture, append-mode file open (tolerant of Windows TID reuse), and
// atexit-registered flush.
//
// Usage (one category per subsystem):
//
//   // in a .cpp file
//   #include "phorm_trace.h"
//   static TraceCategory g_actorTrace("PHORM_ACTOR_TRACE", "actor_trace");
//
//   void actorTrace(const char* fmt, ...) {
//       if (!g_actorTrace.enabled()) return;
//       va_list args; va_start(args, fmt);
//       g_actorTrace.write(fmt, args);
//       va_end(args);
//   }
//
// Compile-time gate (PHORM_TRACE_COMPILED):
//   - Define to 0 to make the TraceCategory methods expand to no-ops
//     (enabled() returns false, write() is empty). Whole call sites
//     elide under any optimization level.
//   - Default is 1 — tracing is compiled in but gated on the env var.
//
// Trace files are written to:
//   1. $PHORM_TRACE_DIR if set, else
//   2. ./trace if it exists relative to CWD, else
//   3. CWD directly.

#pragma once

#include <cstdarg>
#include <cstdint>
#include <string>

#ifndef PHORM_TRACE_COMPILED
#define PHORM_TRACE_COMPILED 1
#endif

// Portable thread/process id for diagnostics. Opaque values, unique per
// live entity; may be recycled after termination. Use for filenames and
// logs, not to key structures that outlive the entity.
unsigned long getCurrentThreadId();
unsigned long getCurrentProcessId();

class Flag;   // platphorm/flag_registry.h -- gates a TraceCategory (read lazily)

#if PHORM_TRACE_COMPILED

// Monotonic, cheap timestamp — TSC on x86 where available, nanoseconds
// from steady_clock otherwise.
uint64_t traceTimestamp();

// Flush every open trace file (called on atexit and from crash handlers).
void flushAllTraceFiles();

// A tracing category: one gating Flag, one file prefix, one per-thread file
// handle. The Flag is read LAZILY on first enabled() call and memoized -- a flag
// can't be read at static-init time, and these categories are static-init globals.
class TraceCategory {
public:
    // flag:        the RuntimeOnly bool flag gating this category (e.g. kActorTrace).
    // filePrefix:  used to name output files as
    //              <dir>/<filePrefix>.<pid>.<tid>.log (Windows) or
    //              <dir>/<filePrefix>.<tid>.log (other).
    // flushEachWrite: fflush after every event. Costs ~50-200us/event and perturbs timing (can
    //              mask a race), so leave FALSE for high-frequency race-hunting traces (actor/
    //              thread/unwind, which rely on the thread-exit/atexit flush). Set TRUE for coarse
    //              traces that must survive a hard crash (__fastfail bypasses atexit) -- e.g. the
    //              parallel-compile scheduler trace hunting a crash, whose events are per-module.
    TraceCategory(Flag& flag, const char* filePrefix, bool flushEachWrite);

    // The memoized state is read inline, a load and a compare at every call site; resolving
    // the gating flag on first use is out of line so this header needn't pull in Flag.
    bool enabled() const { return state_ >= 0 ? state_ != 0 : resolveEnabled(); }

    // Runtime toggle — forces enabled() regardless of the flag. Use to scope
    // tracing to a specific test or section without setting the env var. Cached
    // `static bool` shortcuts elsewhere won't see the change — query the category
    // directly.
    void setEnabled(bool on) { state_ = on ? 1 : 0; }

    // Write a formatted event to the calling thread's trace file. Lazily
    // opens the file on first event per thread. No-op if disabled or open
    // fails.
    void write(const char* fmt, va_list args);

    void writef(const char* fmt, ...);

    // The file the calling thread's events go to (whether or not it is open yet), so a
    // diagnostic can name the trace that holds its history.
    std::string threadFilePath() const;

private:
    bool resolveEnabled() const;

    Flag&       flag_;          // the gating flag
    const char* filePrefix_;
    bool        flushEachWrite_; // fflush per event (crash-durable, timing-perturbing)
    mutable int state_ = -1;    // -1 = unresolved; 0/1 = resolved-from-flag or forced
};

#else  // PHORM_TRACE_COMPILED == 0

// Compile-out shim.
class TraceCategory {
public:
    TraceCategory(Flag& /*flag*/, const char* /*filePrefix*/, bool /*flushEachWrite*/) {}
    bool enabled() const { return false; }
    void setEnabled(bool /*on*/) {}
    void write(const char* /*fmt*/, va_list /*args*/) {}
    void writef(const char* /*fmt*/, ...) {}
    std::string threadFilePath() const { return std::string(); }
};

inline uint64_t traceTimestamp() { return 0; }
inline void flushAllTraceFiles() {}

#endif  // PHORM_TRACE_COMPILED
