#pragma once

// ============================================================================
// Fiber-aware SEH handler — shared by actor and coroutine runtimes
// ============================================================================
//
// On Windows we install a vectored exception handler that catches HW faults
// (access violation, divide-by-zero, stack overflow, …) and Microsoft-ABI
// C++ throws (0xE06D7363) raised on JIT fiber stacks.
//
// Design (Mechanism B):
//   NEVER context-switch from inside the VEH (mid-RtlDispatchException).
//   Stamp ExitReason, rewrite ContextRecord->Rip to fiber_fault_return,
//   return EXCEPTION_CONTINUE_EXECUTION. The OS finishes dispatch cleanly
//   and resumes the fiber at the trampoline — normal fiber code — which
//   runs __frame_dtor and does the final oneway switch to the worker
//   (ASan start_switch_fiber with fake_stack_save=nullptr).
//
// Two fiber kinds are recognized:
//
//   - Actor fiber: redirect RIP; trampoline switches actorCtx → worker.
//   - Coroutine fiber inside an actor: redirect RIP; trampoline switches
//     coroCtx → worker (skip actor — no try/catch at resume).
//   - Coroutine fiber NOT inside an actor: do not intercept; process dies.

#include <cstddef>   // size_t, for formatModuleOffset below. Explicit because on
                     // Windows it arrives transitively and on Linux it does not.
#include <cstdint>

namespace fiber_seh {

// The crash reporter alone (crash_report.cpp): the [CRASH] report for a hardware fault, and on
// POSIX for a fatal signal or an uncaught C++ exception. An executable's startup installs it.
// install() below installs it too, with the fiber half. Idempotent.
void installCrashReporter();

// What the fiber half did with a fault the reporter's handler saw: redirected the fiber
// (Mechanism B), declined one it owns that must still be reported (Windows: a C++ throw on a
// fiber), or found it is not on a fiber.
enum class FiberFault : uint8_t { NotFiber, Redirected, Report };
#ifdef _WIN32
using FiberFaultHook = FiberFault (*)(void* exceptionPointers);
#else
using FiberFaultHook = FiberFault (*)(int sig, void* siginfo, void* ucontext);
#endif
// Set by install(): the reporter's handler asks it first.
void setFiberFaultHook(FiberFaultHook hook);

#ifdef _WIN32
// formatModuleOffset without DbgHelp, safe on a fiber's small stack (crash_report.cpp).
void formatModuleOffsetNoDbghelp(void* rip, char* out, size_t outLen);
// Whether an exception code is a hardware fault the reporter reports.
bool isHardwareFault(unsigned long code);
// How deep the reporter is in reporting (0: not reporting), for the fiber half's av-trace.
long crashReportDepth();
#endif

// Whether this thread is running a JIT actor or a JIT coroutine, so that code reached from
// Phorm runs on that fiber's stack: a small one, where (on Windows) every C++ throw ends the
// fiber before any handler of its own runs (Mechanism B). C++ that throws and catches its own
// exceptions -- the compiler -- leaves the fiber first (lsp_intrinsics.cpp, compileOffFiber).
bool onPhormFiber();

// Install the crash reporter and the fiber half (fiber_seh.cpp): the hook, and on Linux the
// throw cleanup. What the first fiber stack and the compiler's executables call. Idempotent.
void install();

// Install a per-thread signal alternate stack (Linux) so the crash handler can
// still run when the faulting thread's own stack is unusable -- a fiber stack
// overflow, or a JIT frame that corrupted RSP. `install()` only sets the alt
// stack for the MAIN thread (sigaltstack is per-thread), so every worker/IO/
// spawned thread that runs JIT/actor/coroutine code must call this on entry or a
// stack-corrupting fault there is delivered with no usable stack and kills the
// process silently (the handler never runs). No-op on non-Linux.
void installThreadAltStack();

// Remove the vectored handler.
void remove();

// Symbolize a code address, trying the registered JIT function lookup first
// (`[JIT] <fn>+0xoff`) before dbghelp. A code-cache address has no PDB symbol,
// so plain formatSymbol renders a JIT frame as an anonymous module+RVA -- which
// is the half of any actor backtrace that matters.
void formatModuleOffset(void* rip, char* out, size_t outLen);

// printf to stderr WITHOUT the C runtime's stream lock: vsnprintf into a stack buffer, then one
// WriteFile / write(2). Every line of a crash report goes through it. A thread that faults while
// holding that lock (mid-diagnostic) waits forever as a secondary fault, and a report written
// with fprintf then blocked on its first line -- no report, no dump, a hang.
void crashPrintf(const char* fmt, ...);

#if !defined(_WIN32) && defined(__linux__)
// Runs the Phorm frame destructor of the actor or coroutine fiber a C++ throw is leaving, while
// its frames are still intact: called at the start of every __cxa_throw (Linux; the Windows VEH
// does this for itself). Not reentrant with respect to the throw -- the caller chains to the
// real __cxa_throw after it.
void cleanupFiberFrameBeforeThrow();
#endif

}  // namespace fiber_seh
