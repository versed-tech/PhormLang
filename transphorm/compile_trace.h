#pragma once

#include <string>

// Shared PHORM_COMPILE_TRACE emitter.
//
// The parallel-compile scheduler trace is ONE per-thread-file category (defined
// in parallel_compiler.cpp, backed by the file-local g_compileTrace). This free
// function exposes it to every compile path -- the scheduler (parallel_compiler.cpp),
// the work-stealing pool (work_stealing_pool.cpp), and the on-demand cross-module
// serve path (module_loader.cpp) -- so all concurrent events land in one per-thread
// stream keyed by tid. Merge the per-thread files by timestamp to reconstruct the
// interleaving; that merged view is the tool for scheduler races at N>0.
//
// Convention: begin every line "[t%lu] " with getCurrentThreadId() so the merge
// stays greppable per thread. No-op when the flag is off (compileTrace early-outs
// on g_compileTrace.enabled()), so call sites are free in normal runs. The ARGUMENTS are still
// evaluated: a site on a hot path that builds text for one asks compileTraceOn() first.
void compileTrace(const char* fmt, ...);
bool compileTraceOn();

// Where a failure finds its history: " compile-trace=<this thread's file>" when the trace is
// on, else how to turn it on. Appended to an error the scheduler's interleaving explains.
std::string compileTraceWhere();
