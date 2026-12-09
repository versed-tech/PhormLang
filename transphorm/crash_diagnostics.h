#pragma once

// ============================================================================
// crash_diagnostics -- process-wide crash + hang diagnostics.
//
// Owns everything that needs COMPILER-level knowledge to make a fault readable:
//   - the interpreter-state dump (executing Phorm function, IR instruction,
//     register file) on a fault, via `renderInstr` + the current ExecutionContext;
//   - JIT-aware symbolization of native backtrace frames (code-cache frames have
//     no PDB symbol -- named via jitFuncForAddr, else dbghelp/module);
//   - a hang watchdog (a deadline thread that, on no progress, walks the hung
//     thread's stack and aborts);
//   - minidump-on-crash.
//
// Only the SEH chokepoint stays in platphorm/fiber_seh (it also does actor/coro
// fiber-fault redirection, a runtime-control concern). This module registers its
// interp-state dumper into that handler via the thin phorm_set_crash_context_dumper
// hook, so the dumper runs from the one handler guaranteed to fire on a fault --
// independent of VEH-chain ordering vs. Catch2's handler.
//
// install() is called from a SHARED point (Runtime / both mains), so phorm.exe
// and the test harness get identical diagnostics -- this is NOT conphorm-only.
// ============================================================================

#include <transphorm/compile_function.h>    // t_currentCompileFn: the dumper names a compile-time fault's function
#include <transphorm/execution_context.h>   // ExecutionContext

#include <atomic>
#include <string>

namespace crash_diag {

// Interpreter context currently executing on THIS thread. Set via InterpCtxScope
// around each interpreter run loop; read by the crash dumper (same thread, from
// the SEH handler) to name the executing Phorm function + IR instruction. A fault
// on a worker / coroutine fiber reports that thread's own context.
extern thread_local ExecutionContext* t_currentCtx;

// Best-effort GLOBAL mirror of the most-recently-entered context, readable from
// ANOTHER thread (the hang watchdog runs on its own thread and can't read a
// faulting thread's thread_local). Racy across concurrent interpreter threads,
// but for the common single-run-thread hang it names the stuck Phorm function.
extern std::atomic<ExecutionContext*> g_lastCtx;

// RAII: publish `c` as this thread's current context for the dynamic scope,
// restoring the previous one on exit (contexts nest: init/main/fini, callees).
struct InterpCtxScope {
    ExecutionContext* prev;
    explicit InterpCtxScope(ExecutionContext* c) : prev(t_currentCtx) {
        t_currentCtx = c;
        g_lastCtx.store(c, std::memory_order_relaxed);
    }
    ~InterpCtxScope() {
        t_currentCtx = prev;
        g_lastCtx.store(prev, std::memory_order_relaxed);
    }
    InterpCtxScope(const InterpCtxScope&) = delete;
    InterpCtxScope& operator=(const InterpCtxScope&) = delete;
};

// The Phorm functions `ctx` is executing, innermost first: "f <- caller <- its caller" (the
// crash dump's call stack, as one line).
std::string phormCallChain(ExecutionContext* ctx);


// Register the interp-state dumper into the SEH crash handler and, if
// PHORM_WATCHDOG_MS > 0, arm the hang watchdog. Idempotent; call once early from
// a shared entry (Runtime ctor drives it, so any interpreter use installs it for
// both the CLI and the test harness). Captures the calling thread as the watchdog
// target -- call from the primary run thread.
void install();

// Hang watchdog: mark forward progress ("reset the deadline"). The test harness
// pets per test; a long-running CLI program can pet at natural checkpoints. No-op
// when the watchdog is not armed.
void watchdogPet();

// `crash-inject` (Debug): fault on purpose in the first N backend jobs to reach this, so a crash
// on several compile-pool threads at once can be reproduced; `heap:N` / `stderr:N` make the first
// of them fault while HOLDING the process heap lock / the CRT's stderr lock, as a fault inside the
// allocator or mid-diagnostic would; `stall:N` makes the report itself block, which the report
// deadline must end. No-op when the flag is empty.
void injectFaultIfAsked();

}  // namespace crash_diag
