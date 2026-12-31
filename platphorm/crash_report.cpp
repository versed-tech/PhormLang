// The process-wide crash reporter: a hardware fault, or (POSIX) a fatal signal or an uncaught
// C++ exception, prints a [CRASH] report -- registers, the native stack, the unwind walk, the
// Phorm context the compiler registers -- before the process dies.
//
// Apart from the fiber fault handling (fiber_seh.cpp), which plugs into this handler through a
// hook, so that an executable that runs no actor or coroutine keeps its crash report and links
// no fiber runtime. fiber_seh::install installs both; an AOT
// executable's startup installs only this (installCrashReporter).

#include <platphorm/fault_guard.h>       // unwindFrameCatchingFault, resumeCaughtFault
#include <platphorm/fiber_seh.h>
#include <platphorm/image_run.h>         // phorm_register_fault_handler_removal
#include <platphorm/phorm_trace.h>       // flushAllTraceFiles
#include <platphorm/runtime_helpers.h>   // phorm_get_jit_func_lookup / phorm_run_crash_context_dumper
#include <platphorm/symbol_resolve.h>

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <exception>     // std::set_terminate, std::current_exception, rethrow_exception
#include <mutex>
#include <thread>        // the report deadline's waiting thread
#include <typeinfo>      // typeid for the uncaught-exception type name

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#else
#include <signal.h>      // sigaction, sigaltstack, siginfo_t, SA_SIGINFO
#include <sys/mman.h>    // mmap, munmap: a thread's alternate stack
#include <execinfo.h>    // backtrace, backtrace_symbols_fd
#include <ucontext.h>    // ucontext_t + mcontext gregs (REG_RIP, ...)
#include <unistd.h>      // STDERR_FILENO, _exit
#ifdef __linux__
#include <semaphore.h>   // sem_t: the report deadline (sem_post is async-signal-safe)
#endif
#endif

namespace fiber_seh {

static std::atomic<FiberFaultHook> g_fiberFaultHook{nullptr};

void setFiberFaultHook(FiberFaultHook hook) { g_fiberFaultHook.store(hook); }

// JIT-aware symbolize for the primary [CRASH] RIP + backtrace: code-cache
// frames have no PDB symbol, so try the registered JIT lookup first
// (`[JIT] <fn>+off`), else fall back to formatSymbol (dbghelp / module+RVA).
// Shared rather than local because the actor runtime's stack profiler names
// return addresses the same way: two copies would drift into printing the same
// frame under two spellings, which is exactly the ambiguity the probe exists to
// remove.
static bool formatJitSymbol(void* rip, char* out, size_t outLen) {
    if (PhormJitFuncLookupFn lookup = phorm_get_jit_func_lookup()) {
        long long off = 0;
        if (const char* name = lookup(rip, &off)) {
            std::snprintf(out, outLen, "[JIT] %s+0x%llx",
                          name, (unsigned long long)off);
            return true;
        }
    }
    return false;
}

void formatModuleOffset(void* rip, char* out, size_t outLen) {
    if (formatJitSymbol(rip, out, outLen)) return;
    formatSymbol(rip, out, outLen);
}

void crashPrintf(const char* fmt, ...) {
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    if (static_cast<size_t>(n) >= sizeof(buf)) n = static_cast<int>(sizeof(buf) - 1);
#ifdef _WIN32
    DWORD w = 0;
    WriteFile(GetStdHandle(STD_ERROR_HANDLE), buf, static_cast<DWORD>(n), &w, nullptr);
#else
    ssize_t off = 0;
    while (off < n) {
        ssize_t w = ::write(STDERR_FILENO, buf + off, static_cast<size_t>(n - off));
        if (w <= 0) break;
        off += w;
    }
#endif
}

// THE REPORT DEADLINE. A report can still need a lock a frozen secondary fault holds -- DbgHelp's
// for a symbol, the heap's -- which no lock-free writer avoids, and it then never ended: no
// report, no dump, a process the harness had to kill. A thread created with the handler waits on
// a semaphore the reporter posts when it starts; if the report has not finished 30 s later, it
// says so and ends the process with the fault's own code. 30 s covers a cold DbgHelp load and a
// full minidump. Not on macOS, whose unnamed POSIX semaphores are not implemented.
static std::atomic<bool> g_reportDone{false};
static std::atomic<long> g_reportCode{0};
#if defined(_WIN32)
static HANDLE g_reportSem = nullptr;
#elif defined(__linux__)
static sem_t g_reportSem;
#endif

static void reportDeadlineThread() {
#if defined(_WIN32)
    WaitForSingleObject(g_reportSem, INFINITE);
#elif defined(__linux__)
    while (sem_wait(&g_reportSem) != 0) {}
#endif
    for (int i = 0; i < 300; ++i) {
        if (g_reportDone.load()) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    const long code = g_reportCode.load();
    crashPrintf("\n[CRASH] the report stalled for 30 s and is abandoned: a lock it needs is held by "
                "a thread that faulted too (the 'also faulted' lines name them); ending the process "
                "with code 0x%08lX\n", (unsigned long)code);
#ifdef _WIN32
    TerminateProcess(GetCurrentProcess(), static_cast<UINT>(code));
#else
    _exit(128 + static_cast<int>(code));
#endif
}

static void startReportDeadline() {
#if defined(_WIN32)
    g_reportSem = CreateSemaphoreW(nullptr, 0, 1, nullptr);
    if (!g_reportSem) return;
#elif defined(__linux__)
    if (sem_init(&g_reportSem, 0, 0) != 0) return;
#else
    return;
#endif
#if defined(_WIN32) || defined(__linux__)
    std::thread(reportDeadlineThread).detach();
#endif
}

// The reporter starts: post the deadline thread. `code` is what the process exits with if the
// report stalls (an exception code on Windows, a signal number elsewhere).
static void armReportDeadline(long code) {
    g_reportCode.store(code);
#if defined(_WIN32)
    if (g_reportSem) ReleaseSemaphore(g_reportSem, 1, nullptr);
#elif defined(__linux__)
    sem_post(&g_reportSem);
#endif
}

// formatModuleOffset without DbgHelp, for the fiber-fault redirect: that handler runs
// ON the faulting fiber's stack (16 KB for an actor by default), and DbgHelp's first
// symbol load is deep enough to run off its end -- a guard-page hit that corrupts what
// lies beyond and kills the process later, silently. module+RVA is resolvable offline.
// Windows only, like its callers (the vectored handler); POSIX faults run on an
// alternate signal stack.
#ifdef _WIN32
void formatModuleOffsetNoDbghelp(void* rip, char* out, size_t outLen) {
    if (formatJitSymbol(rip, out, outLen)) return;
    if (formatModuleRva(rip, out, outLen)) return;
    std::snprintf(out, outLen, "? (0x%p)", rip);
}

static PVOID g_handlerHandle = nullptr;

// ============================================================================
// Slow-path diagnostics (full register dump + backtrace)
// ============================================================================

// A fault raised while REPORTING a fault must not report again: with bad unwind
// data each unwind attempt raises a new exception (repeating
// KiUserExceptionDispatcher / RtlVirtualUnwind2 frames), re-enters this handler
// and writes another dump, and the process never dies.
//
// Latched, never reset: a hardware fault that reaches this function is fatal by
// construction (the fiber cases return before it), so there is no later crash
// whose report this could suppress. The first one is the one worth having.
//
// The guard turns that hang into a clean exit, which hides the deeper bug: one
// report naming the ORIGINAL fault and a few "suppressed" lines. So the
// recursion message names it as a COMPILER BUG rather than reporting
// housekeeping, and the controlled unwind walk below is PERMANENT rather than
// temporary instrumentation.
static LONG g_crashReportDepth = 0;
static LONG g_crashReporter = 0;   // thread id of the thread writing THE report; 0 = none yet

static void printDiagnostics(EXCEPTION_POINTERS* ep) {
    // ONE REPORTER. A fault on ANOTHER thread while a report is being written is a concurrent
    // crash, not a recursion: the parallel compile pool faults on several threads at once when
    // a module-level step is broken. Such a thread must not return -- its exception would go
    // unhandled and end the process mid-report, which wrote neither the report nor the dump for
    // a pool crash on five threads. It says where it faulted and waits; the reporter's own
    // unhandled exception ends the process once the report and the dump are out.
    const LONG me = static_cast<LONG>(GetCurrentThreadId());
    const LONG reporter = InterlockedCompareExchange(&g_crashReporter, me, 0);
    if (reporter != 0 && reporter != me) {
        char sym[MAX_PATH + 32];
        formatModuleOffsetNoDbghelp(reinterpret_cast<void*>(ep->ContextRecord->Rip), sym, sizeof(sym));
        crashPrintf("[CRASH] thread %ld also faulted (code=0x%08lX at %s) while thread %ld reports; waiting\n",
                    (long)me, ep->ExceptionRecord->ExceptionCode, sym, (long)reporter);
        Sleep(INFINITE);
    }
    // From here on only the reporter: a depth above 1 is its OWN fault during the report or
    // the unwind, which is what the recursion branch below describes.
    const LONG depth = InterlockedIncrement(&g_crashReportDepth);
    if (depth > 1) {
        // One line, no stack walk, NO MINIDUMP. Writing a dump per recursion is
        // what turned a crash into gigabytes of files.
        if (depth <= 4) {
            // Report WHERE the secondary fault is, not just that there was one:
            // a recursion at the same RIP as the original means the faulting
            // instruction is being retried, while a different RIP (in ntdll,
            // say) means the unwind itself is faulting. Those are different
            // bugs and the depth alone cannot tell them apart.
            char sym[MAX_PATH + 32];
            formatModuleOffset(reinterpret_cast<void*>(ep->ContextRecord->Rip),
                               sym, sizeof(sym));
            crashPrintf(
                    "\n[CRASH] *** COMPILER BUG: the UNWINDER faulted while unwinding"
                    " this crash (depth %ld) ***\n"
                    "        code=0x%08lX RIP=0x%016llX (%s)\n"
                    "        This is NOT a consequence of the fault above: it means the"
                    " unwind data\n"
                    "        emitted for one of the JIT frames is wrong. See the"
                    " [unwind NN] walk in the\n"
                    "        first report -- the frame marked FAULTED is the one whose"
                    " UNWIND_INFO is bad.\n",
                    (long)depth,
                    ep->ExceptionRecord->ExceptionCode,
                    (unsigned long long)ep->ContextRecord->Rip, sym);
        }
        // Fail fast rather than spin. Returning here lets the unwind continue,
        // and if the unwind is what is faulting it will come straight back; at
        // that point the process is unrecoverable and hanging serves nobody.
        if (depth >= 8) {
            crashPrintf("[CRASH] unwind is not making progress after %ld faults; terminating\n",
                        (long)depth);
            flushAllTraceFiles();
            TerminateProcess(GetCurrentProcess(), STATUS_ACCESS_VIOLATION);
        }
        return;
    }
    auto* ctx = ep->ContextRecord;
    // First, before anything that takes a lock: the deadline, and the fault named with module+RVA
    // (no DbgHelp, no heap). Whatever later stalls, the crash has said what and where it was.
    armReportDeadline(static_cast<long>(ep->ExceptionRecord->ExceptionCode));
    {
        char rva[MAX_PATH + 32];
        formatModuleOffsetNoDbghelp(reinterpret_cast<void*>(ctx->Rip), rva, sizeof(rva));
        crashPrintf("\n[CRASH] thread %lu faulted: code=0x%08lX at %s -- reporting\n",
                    (unsigned long)GetCurrentThreadId(), ep->ExceptionRecord->ExceptionCode, rva);
    }
    char ripSym[MAX_PATH + 32];
    formatModuleOffset(reinterpret_cast<void*>(ctx->Rip), ripSym, sizeof(ripSym));
    crashPrintf(
        "\n[CRASH] SEH exception 0x%08lX at RIP=0x%016llX (%s)\n"
        "  thread TID=%lu\n"
        "  RAX=%016llX RCX=%016llX RDX=%016llX RBX=%016llX\n"
        "  RSP=%016llX RBP=%016llX RSI=%016llX RDI=%016llX\n"
        "  R8 =%016llX R9 =%016llX R10=%016llX R11=%016llX\n"
        "  R12=%016llX R13=%016llX R14=%016llX R15=%016llX\n",
        ep->ExceptionRecord->ExceptionCode,
        (unsigned long long)ctx->Rip, ripSym,
        (unsigned long)GetCurrentThreadId(),
        (unsigned long long)ctx->Rax, (unsigned long long)ctx->Rcx,
        (unsigned long long)ctx->Rdx, (unsigned long long)ctx->Rbx,
        (unsigned long long)ctx->Rsp, (unsigned long long)ctx->Rbp,
        (unsigned long long)ctx->Rsi, (unsigned long long)ctx->Rdi,
        (unsigned long long)ctx->R8, (unsigned long long)ctx->R9,
        (unsigned long long)ctx->R10, (unsigned long long)ctx->R11,
        (unsigned long long)ctx->R12, (unsigned long long)ctx->R13,
        (unsigned long long)ctx->R14, (unsigned long long)ctx->R15);

    void* frames[32];
    USHORT nFrames = RtlCaptureStackBackTrace(1, 32, frames, nullptr);
    crashPrintf("  stack (%u frames):\n", (unsigned)nFrames);
    for (USHORT i = 0; i < nFrames; ++i) {
        char sym[MAX_PATH + 32];
        formatModuleOffset(frames[i], sym, sizeof(sym));
        crashPrintf("    [%02u] 0x%016llX  %s\n",
                (unsigned)i,
                (unsigned long long)reinterpret_cast<uintptr_t>(frames[i]),
                sym);
    }

    // CONTROLLED UNWIND. RtlCaptureStackBackTrace above stops at the first JIT
    // frame and says nothing about WHY, while the real dispatcher goes on to
    // fault inside RtlVirtualUnwind2 -- so neither tells us which frame's unwind
    // data is bad. This walks the same path the dispatcher will, one frame at a
    // time and guarded, so the offending frame is NAMED rather than inferred.
    {
        CONTEXT uc = *ep->ContextRecord;
        for (int i = 0; i < 24; ++i) {
            DWORD64 imageBase = 0;
            PRUNTIME_FUNCTION rf =
                RtlLookupFunctionEntry(uc.Rip, &imageBase, nullptr);
            char usym[MAX_PATH + 32];
            formatModuleOffset(reinterpret_cast<void*>(uc.Rip), usym, sizeof(usym));
            crashPrintf(
                    "  [unwind %02d] RIP=%016llX RSP=%016llX %s  %s\n",
                    i, (unsigned long long)uc.Rip, (unsigned long long)uc.Rsp,
                    usym, rf ? "has RUNTIME_FUNCTION" : "NO RUNTIME_FUNCTION (leaf)");
            if (rf) {
                // The UNWIND_INFO bytes themselves. Summary counts (gpr=8 xmm=1)
                // were not enough to tell a good frame from a bad one -- three
                // hypotheses died against them -- so print what the unwinder
                // actually reads: version/flags, prolog size, code count, frame
                // register, and the raw code slots.
                const UCHAR* ui =
                    reinterpret_cast<const UCHAR*>(imageBase + rf->UnwindData);
                const UCHAR ver   = UCHAR(ui[0] & 0x07);
                const UCHAR flags = UCHAR(ui[0] >> 3);
                crashPrintf(
                        "             RVA[%08lX..%08lX) unwind@%08lX"
                        " ver=%u flags=0x%X prolog=%u codes=%u frameReg=%u frameOff=%u\n",
                        (unsigned long)rf->BeginAddress, (unsigned long)rf->EndAddress,
                        (unsigned long)rf->UnwindData,
                        (unsigned)ver, (unsigned)flags,
                        (unsigned)ui[1], (unsigned)ui[2],
                        (unsigned)(ui[3] & 0x0F), (unsigned)(ui[3] >> 4));
                char codes[32 * 5 + 1];
                size_t cl = 0;
                codes[0] = '\0';
                for (unsigned c = 0; c < ui[2] && c < 32; ++c) {
                    const USHORT slot =
                        USHORT(ui[4 + c * 2] | (USHORT(ui[5 + c * 2]) << 8));
                    cl += std::snprintf(codes + cl, sizeof(codes) - cl, " %04X", (unsigned)slot);
                }
                crashPrintf("             codes:%s\n", codes);
            }
            if (!rf) {
                // Leaf convention: return address at [RSP]. Reading it can fault
                // if RSP is wrong, which is itself the finding.
                break;
            }
            if (!unwindFrameCatchingFault(&uc, rf, imageBase)) {
                crashPrintf(
                        "  [unwind %02d] FAULTED unwinding this frame"
                        " -- its unwind data is the bad one\n", i);
                break;
            }
            if (uc.Rip == 0) break;
        }
    }

    // Interpreter-level context (registered by transphorm): WHAT Phorm code was
    // running -- executing function, IR instruction, register file -- plus the
    // optional minidump. `ep` gives it the fault's exception/register context.
    phorm_run_crash_context_dumper(ep);

    flushAllTraceFiles();
    g_reportDone.store(true);
}

// ============================================================================
// The handler
// ============================================================================

#ifndef STATUS_GUARD_PAGE_VIOLATION
#define STATUS_GUARD_PAGE_VIOLATION ((DWORD)0x80000001L)
#endif

long crashReportDepth() { return g_crashReportDepth; }

bool isHardwareFault(DWORD code) {
    switch (code) {
        case EXCEPTION_ACCESS_VIOLATION:
        case STATUS_GUARD_PAGE_VIOLATION:  // fiber stack overflow (PAGE_GUARD guard hit)
        case EXCEPTION_ILLEGAL_INSTRUCTION:
        case EXCEPTION_STACK_OVERFLOW:
        case EXCEPTION_PRIV_INSTRUCTION:
        case EXCEPTION_IN_PAGE_ERROR:
        case EXCEPTION_ARRAY_BOUNDS_EXCEEDED:
        case EXCEPTION_DATATYPE_MISALIGNMENT:
        case EXCEPTION_NONCONTINUABLE_EXCEPTION:
        case EXCEPTION_INT_DIVIDE_BY_ZERO:
        case EXCEPTION_INT_OVERFLOW:
            return true;
        default:
            return false;
    }
}

// The fiber half first, when installed: a fault or a C++ throw on an actor or coroutine fiber
// ends that actor or coroutine (Mechanism B, fiber_seh.cpp), and one it declines to redirect is
// still reported. Otherwise HW faults are reported and anything else is not ours.
static LONG WINAPI faultHandler(EXCEPTION_POINTERS* ep) {
    // A walk through bad unwind data faulting by design, not a crash.
    if (resumeCaughtFault(ep)) return EXCEPTION_CONTINUE_EXECUTION;
    FiberFault fiber = FiberFault::NotFiber;
    if (FiberFaultHook hook = g_fiberFaultHook.load()) fiber = hook(ep);
    if (fiber == FiberFault::Redirected) return EXCEPTION_CONTINUE_EXECUTION;
    if (fiber == FiberFault::NotFiber && !isHardwareFault(ep->ExceptionRecord->ExceptionCode))
        return EXCEPTION_CONTINUE_SEARCH;
    printDiagnostics(ep);
    return EXCEPTION_CONTINUE_SEARCH;
}

static void installHandler() {
    g_handlerHandle = AddVectoredExceptionHandler(1, faultHandler);
    startReportDeadline();
}

static void removeHandler() {
    RemoveVectoredExceptionHandler(g_handlerHandle);
    g_handlerHandle = nullptr;
}

// Windows has no per-thread signal alt-stack concept (fiber faults are caught by
// the process-wide VEH, which the OS can always dispatch). No-op for API parity.
void installThreadAltStack() {}

#else  // !_WIN32

// POSIX signal handler -- the counterpart to the Windows VEH above. Two halves:
//
//   1. RECOVERY (Mechanism B): if the fault is on an actor/coroutine JIT
//      fiber, this is a Phorm-level actor/coro exit, NOT a process crash. Match
//      the faulting RSP (read from the ucontext -- the handler runs on the
//      sigaltstack, so a local's address would be on the ALT stack, not the
//      fiber) to a fiber range, stamp the actor/coro death, rewrite the ucontext
//      RIP/RSP to the fiber_fault_return trampoline, and RETURN from the handler.
//      The kernel restores the rewritten ucontext and resumes the fiber at the
//      trampoline -- normal fiber code, no signal in flight -- which runs the
//      frame_dtor and switches back to the worker/resumer. Mirrors the Windows
//      redirectFiberToFaultReturn; covers every fiber HW fault (SIGFPE
//      divide-by-zero, SIGSEGV/SIGBUS access violation or fiber-guard overflow,
//      SIGILL), matching the Windows VEH's fault set.
//
//   2. DIAGNOSTIC: a genuine (non-fiber) fault prints the signal + faulting
//      address, the ucontext register file, a native backtrace, and the
//      registered interp-context dumper (WHAT Phorm code was executing), then
//      re-raises under SIG_DFL so the process still dies with the fault's real
//      disposition (core dump + the expected 139/134 exit code) rather than
//      silently. Handlers run on a dedicated sigaltstack so a fiber
//      stack-overflow SIGSEGV (which faults with no usable stack) can still run.

static const int      g_fatalSignals[] = { SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT };
static const size_t   g_nFatalSignals  = sizeof(g_fatalSignals) / sizeof(g_fatalSignals[0]);
static struct sigaction g_prevSa[g_nFatalSignals];
// A fixed 64 KiB alt stack: modern glibc makes SIGSTKSZ a runtime sysconf value
// (not a compile-time constant), so it cannot size a static array; 64 KiB is
// comfortably above MINSIGSTKSZ and enough for the dump path.
static char           g_altStack[65536];

static const char* signalName(int sig) {
    switch (sig) {
        case SIGSEGV: return "SIGSEGV (segmentation fault)";
        case SIGBUS:  return "SIGBUS (bus error)";
        case SIGILL:  return "SIGILL (illegal instruction)";
        case SIGFPE:  return "SIGFPE (arithmetic exception)";
        case SIGABRT: return "SIGABRT (abort)";
        default:      return "fatal signal";
    }
}

// The native backtrace, then the interp-level context (registered by transphorm's
// crash_diag: WHAT Phorm code was executing), flushed. backtrace_symbols_fd does not
// allocate (safer at a crash than backtrace_symbols); readable names need the executable
// linked with -rdynamic (see CMakeLists.txt), else frames render as binary(+0xoffset).
// POSIX has no EXCEPTION_POINTERS; the dumper reads the thread-local ExecutionContext, so
// its argument is unused here.
static void dumpNativeAndPhormStack() {
    void* frames[64];
    int nFrames = backtrace(frames, 64);
    crashPrintf("  native stack (%d frames):\n", nFrames);
    backtrace_symbols_fd(frames, nFrames, STDERR_FILENO);
    phorm_run_crash_context_dumper(nullptr);
    flushAllTraceFiles();
}

static void posixCrashHandler(int sig, siginfo_t* info, void* ucVoid) {
#if defined(__linux__) && defined(REG_RIP)
    // Mechanism B (fiber_seh.cpp, when installed): a HW fault on an actor/coro JIT fiber is a
    // Phorm-level exit, not a crash. The hook redirects the fiber to its fault-return
    // trampoline and the handler returns (the kernel restores the rewritten ucontext).
    if (FiberFaultHook hook = g_fiberFaultHook.load()) {
        if (hook(sig, info, ucVoid) == FiberFault::Redirected) return;
    }
#endif
    // ONE REPORTER, as on Windows (printDiagnostics): when several threads fault at once, the
    // first to reach raise() below ends the process, cutting off every report still being
    // written. A later faulting thread says where it faulted and waits for the reporter.
    static std::atomic<bool> reporting{false};
    static thread_local bool isReporter = false;
    if (!isReporter && reporting.exchange(true)) {
        crashPrintf("[CRASH] another thread also faulted (%s at 0x%016llx) while one reports; waiting\n",
                    signalName(sig), info ? (unsigned long long)(uintptr_t)info->si_addr : 0ull);
        for (;;) pause();
    }
    isReporter = true;
    armReportDeadline(sig);
    if (info) crashPrintf("\n[CRASH] %s at fault address 0x%016llx\n", signalName(sig),
                          (unsigned long long)(uintptr_t)info->si_addr);
    else crashPrintf("\n[CRASH] %s\n", signalName(sig));

#if defined(__linux__) && defined(REG_RIP)
    if (ucontext_t* uc = static_cast<ucontext_t*>(ucVoid)) {
        greg_t* g = uc->uc_mcontext.gregs;
        char ripSym[512];
        formatSymbol(reinterpret_cast<void*>(g[REG_RIP]), ripSym, sizeof(ripSym));
        crashPrintf(
            "  RIP=%016llx (%s)\n"
            "  RAX=%016llx RBX=%016llx RCX=%016llx RDX=%016llx\n"
            "  RSP=%016llx RBP=%016llx RSI=%016llx RDI=%016llx\n"
            "  R8 =%016llx R9 =%016llx R10=%016llx R11=%016llx\n"
            "  R12=%016llx R13=%016llx R14=%016llx R15=%016llx\n",
            (unsigned long long)g[REG_RIP], ripSym,
            (unsigned long long)g[REG_RAX], (unsigned long long)g[REG_RBX],
            (unsigned long long)g[REG_RCX], (unsigned long long)g[REG_RDX],
            (unsigned long long)g[REG_RSP], (unsigned long long)g[REG_RBP],
            (unsigned long long)g[REG_RSI], (unsigned long long)g[REG_RDI],
            (unsigned long long)g[REG_R8],  (unsigned long long)g[REG_R9],
            (unsigned long long)g[REG_R10], (unsigned long long)g[REG_R11],
            (unsigned long long)g[REG_R12], (unsigned long long)g[REG_R13],
            (unsigned long long)g[REG_R14], (unsigned long long)g[REG_R15]);
    }
#else
    (void)ucVoid;
#endif

    dumpNativeAndPhormStack();
    g_reportDone.store(true);

    // Re-raise under the default disposition: for a synchronous fault this dies
    // with a core dump and the expected signal exit code. _exit is the backstop
    // if raise() somehow returns.
    struct sigaction dfl = {};
    dfl.sa_handler = SIG_DFL;
    sigemptyset(&dfl.sa_mask);
    sigaction(sig, &dfl, nullptr);
    raise(sig);
    _exit(128 + sig);
}

// std::terminate handler: an UNCAUGHT C++ exception (one that reached no
// try/catch -- e.g. thrown across a JIT frame with no .eh_frame to unwind
// through, or on a thread with no catch) otherwise dies via the default
// terminate -> a bare "terminate called after throwing an instance of..."
// with no backtrace or Phorm context. Recover the in-flight exception's type +
// message, then run the SAME diagnostic the signal handler does (native
// backtrace + interp-context dumper), so a compiler invariant throw surfaces as
// a full [CRASH] block. Reports then dies -- this is the diagnostic half; it
// does not attempt recovery.
static void posixTerminateHandler() {
    const char* tyname = "";
    const char* what   = "(no active exception)";
    if (std::exception_ptr ep = std::current_exception()) {
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception& e) {
            tyname = typeid(e).name();
            what   = e.what();
        } catch (...) {
            what = "(non-std exception)";
        }
    }
    crashPrintf("\n[CRASH] uncaught C++ exception: %s: %s\n", tyname, what);

    dumpNativeAndPhormStack();

    // Restore the default SIGABRT disposition FIRST so posixCrashHandler does
    // not re-fire and print a second (redundant) dump, then abort() for the
    // core dump + 134 exit code.
    struct sigaction dfl = {};
    dfl.sa_handler = SIG_DFL;
    sigemptyset(&dfl.sa_mask);
    sigaction(SIGABRT, &dfl, nullptr);
    std::abort();
}

#if defined(__linux__)
// A thread's alternate signal stack, until the thread ends. Mapped, so that only a fault's report
// touches its pages: as a thread_local array it was cleared at the start of every thread, those that
// never install it included (17 page faults each).
struct ThreadAltStack {
    static constexpr size_t BYTES = 65536;
    void* base = MAP_FAILED;

    ~ThreadAltStack() {
        if (base == MAP_FAILED) return;
        stack_t now = {};
        if (sigaltstack(nullptr, &now) == 0 && now.ss_sp == base) {   // not one put in its place since
            stack_t off = {};
            off.ss_flags = SS_DISABLE;
            sigaltstack(&off, nullptr);
        }
        munmap(base, BYTES);
    }
};
#endif

void installThreadAltStack() {
#if defined(__linux__)
    // sigaltstack is per-thread; without this a worker's stack-corrupting fault has no
    // stack to deliver the SA_ONSTACK handler on -> silent kill (no crash report).
    // Leave an EXISTING alt stack alone. ASan installs its own per thread
    // (use_sigaltstack=1 by default) and unmaps whatever is registered when the
    // thread exits -- so replacing it makes ASan try to free OUR buffer, which
    // is not a mapping it owns ("AddressSanitizer failed to deallocate").
    // Testing for a pre-installed stack rather than #ifdef-ing on ASan keeps it
    // correct for any other owner (a TSan/MSan build, or an embedding process),
    // and ASan's own 32KB stack serves our SA_ONSTACK handlers perfectly well.
    stack_t cur = {};
    if (sigaltstack(nullptr, &cur) == 0 && cur.ss_sp != nullptr &&
        (cur.ss_flags & SS_DISABLE) == 0) {
        return;
    }
    static thread_local ThreadAltStack own;
    own.base = mmap(nullptr, ThreadAltStack::BYTES, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (own.base == MAP_FAILED) {
        crashPrintf("[CRASH] no memory for a thread's signal stack: a stack overflow on it will not be reported\n");
        return;
    }
    stack_t ss = {};
    ss.ss_sp    = own.base;
    ss.ss_size  = ThreadAltStack::BYTES;
    ss.ss_flags = 0;
    sigaltstack(&ss, nullptr);
#endif
}

static void installHandler() {
    // Same rule as installThreadAltStack: never displace an alt stack somebody
    // else owns and will unmap. See the comment there for what that cost.
    stack_t cur = {};
    if (!(sigaltstack(nullptr, &cur) == 0 && cur.ss_sp != nullptr &&
          (cur.ss_flags & SS_DISABLE) == 0)) {
        stack_t ss = {};
        ss.ss_sp    = g_altStack;
        ss.ss_size  = sizeof(g_altStack);
        ss.ss_flags = 0;
        sigaltstack(&ss, nullptr);
    }

    struct sigaction sa = {};
    sa.sa_sigaction = &posixCrashHandler;
    sa.sa_flags     = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    for (size_t i = 0; i < g_nFatalSignals; ++i) {
        sigaction(g_fatalSignals[i], &sa, &g_prevSa[i]);
    }
    std::set_terminate(&posixTerminateHandler);
    startReportDeadline();
}

static void removeHandler() {
    for (size_t i = 0; i < g_nFatalSignals; ++i) {
        sigaction(g_fatalSignals[i], &g_prevSa[i], nullptr);
    }
}

#endif

// An executable's process setup installs the reporter; the first fiber stack (allocateJitStack)
// installs it with the fiber half (fiber_seh::install), from whichever thread allocates it -- in
// a shared library the only install, so a library that never runs an actor or a coroutine
// leaves the host's exception handling alone.
static std::mutex g_installLock;
static std::atomic<bool> g_installed{false};

void installCrashReporter() {
    if (g_installed.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(g_installLock);
    if (g_installed.load(std::memory_order_relaxed)) return;
    installHandler();
    phorm_register_fault_handler_removal(&remove);
    g_installed.store(true, std::memory_order_release);
}

void remove() {
    std::lock_guard<std::mutex> lock(g_installLock);
    if (!g_installed.load(std::memory_order_relaxed)) return;
    removeHandler();
    g_installed.store(false, std::memory_order_release);
}

}  // namespace fiber_seh
