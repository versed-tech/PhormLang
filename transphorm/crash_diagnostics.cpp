#include <transphorm/crash_diagnostics.h>

#include <platphorm/fiber_seh.h>         // fiber_seh::install (the SEH chokepoint)
#include <platphorm/runtime_helpers.h>   // phorm_set_crash_context_dumper
#include <platphorm/symbol_resolve.h>                 // formatSymbol

#include <transphorm/ir_core.h>                        // BasicBlock::instructions, Function::name/stackSize/useRspAddressing
#include <transphorm/ir_instruction.h>                 // ReturnPoint
#include <transphorm/op_registry.h>                    // renderInstr
#include <transphorm/phorm_flags.h>                     // kWatchdogMs

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <atomic>
#include <thread>
#include <chrono>

#ifdef _WIN32
#include <windows.h>
#include <DbgHelp.h>
#include <tlhelp32.h>
#pragma comment(lib, "dbghelp.lib")
#else
#include <csignal>        // sigaction, SIGUSR2
#include <execinfo.h>     // backtrace, backtrace_symbols_fd
#include <unistd.h>       // getpid, syscall
#include <dirent.h>       // /proc/self/task iteration (per-thread dump)
#include <sys/syscall.h>  // SYS_gettid, SYS_tgkill
#include <cstdlib>        // atoi
#endif

namespace crash_diag {

thread_local ExecutionContext* t_currentCtx = nullptr;
std::atomic<ExecutionContext*> g_lastCtx{nullptr};

// Symbolize one native address JIT-aware: a code-cache frame has no module/PDB
// symbol, so dbghelp alone renders it "? (0xADDR)"; name it via the JIT lookup
// first, else fall back to formatSymbol (dbghelp / module+RVA). [[maybe_unused]]:
// the sole caller is under #ifdef _WIN32, so this is dead on non-Windows.
[[maybe_unused]] static void symbolizeFrame(void* addr, char* out, size_t outLen) {
    if (PhormJitFuncLookupFn lookup = phorm_get_jit_func_lookup()) {
        long long off = 0;
        if (const char* name = lookup(addr, &off)) {
            std::snprintf(out, outLen, "[JIT] %s+0x%llx", name, (unsigned long long)off);
            return;
        }
    }
    formatSymbol(addr, out, outLen);
}

// The PHORM-level call stack, innermost first: the executing function, then each interpreted
// CALL it is inside, read from the context's call chain (ExecutionContext::callChain), which
// is exact at every opt level -- a frameless frame records no geometry to walk the stack by.
// `frame(depth, fn, block, instrIndex)` per frame: instrIndex counts within `block` (the
// interpreter steps a block's instructions), so a frame names its call site only with its block
// -- the caller's is where it resumes, the instruction after the CALL. Allocates nothing: the
// crash dump calls it.
template <typename Frame>
static void forEachPhormFrame(const ExecutionContext* ctx, Frame frame) {
    frame(0, ctx->currentFunction, ctx->pc, ctx->instrIndex);
    int depth = 1;
    for (size_t i = ctx->callChain.size(); i-- > 0; ++depth) {
        const ReturnPoint* rp = ctx->callChain[i];
        if (rp && rp->func) frame(depth, rp->func, rp->block, rp->instrIdx);
    }
}

static void dumpPhormCallStack(ExecutionContext* ctx) {
    if (!ctx || !ctx->currentFunction) return;
    fiber_seh::crashPrintf("  [interp] Phorm call stack (innermost first):\n");
    forEachPhormFrame(ctx, [](int depth, const Function* fn, const BasicBlock* block, size_t idx) {
        fiber_seh::crashPrintf("    #%-2d %s  (block %s, instrIndex=%zu)\n", depth, fn->name.c_str(),
                               block ? block->label.c_str() : "?", idx);
    });
}

std::string phormCallChain(ExecutionContext* ctx) {
    std::string out;
    if (!ctx || !ctx->currentFunction) return out;
    forEachPhormFrame(ctx, [&](int depth, const Function* fn, const BasicBlock*, size_t) {
        if (depth) out += " <- ";
        out += fn->name.c_str();
    });
    return out;
}

// Print the interpreter state of `ctx`: which Phorm function + IR instruction
// was executing, the virtual register file, and the Phorm call stack.
static void dumpInterpState(ExecutionContext* ctx) {
    if (!ctx) {
        // A fault during COMPILATION (a codegen pass on a WS-pool worker) has no
        // interpreter context but DOES have a compile context: name the Phorm
        // function being lowered, so the crash is self-explanatory alongside the
        // C++ backtrace (which names the pass). Only fall back to the bare
        // "no interp context" note when neither is set (a true native/JIT fault).
        if (t_currentCompileFn) {
            fiber_seh::crashPrintf(
                "  [compile] this thread was LOWERING Phorm function '%s' (not "
                "executing) -- the C++ backtrace above names the pass\n",
                t_currentCompileFn);
            return;
        }
        fiber_seh::crashPrintf(
            "  [interp] no active interpreter context on this thread "
            "(fault in native/JIT code, or before the run loop)\n");
        return;
    }
    const char* fn = ctx->currentFunction ? ctx->currentFunction->name.c_str() : "(none)";
    fiber_seh::crashPrintf(
        "  [interp] executing Phorm function '%s'  instrIndex=%zu\n", fn, ctx->instrIndex);

    // The run loop post-increments instrIndex before executeInstr, so the instr
    // that faulted is at instrIndex-1 in the current block.
    if (ctx->pc && ctx->instrIndex >= 1 &&
        (ctx->instrIndex - 1) < ctx->pc->instructions.size()) {
        fiber_seh::crashPrintf("  [interp] instr: %s\n",
                     renderInstr(ctx->pc->instructions[ctx->instrIndex - 1]).c_str());
    }

    static const char* rn[16] = {
        "RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI",
        "R8 ", "R9 ", "R10", "R11", "R12", "R13", "R14", "R15" };
    for (int r = 0; r < 16; r += 4) {
        fiber_seh::crashPrintf(
            "  [interp] %s=%016llX %s=%016llX %s=%016llX %s=%016llX\n",
            rn[r],   (unsigned long long)ctx->cpu.gpr[r].val,
            rn[r+1], (unsigned long long)ctx->cpu.gpr[r+1].val,
            rn[r+2], (unsigned long long)ctx->cpu.gpr[r+2].val,
            rn[r+3], (unsigned long long)ctx->cpu.gpr[r+3].val);
    }
    dumpPhormCallStack(ctx);
}

#ifdef _WIN32
// The memory a post-mortem of an INTERPRETER fault needs that no stack points at: the
// context (reached through a thread_local, whose block is heap), its function and that
// function's name, the block, the instructions around the fault, and the top of the Phorm
// stack. The light dump adds them through the MemoryCallback below.
struct InterpDumpRanges {
    ULONG64 base[7];
    ULONG size[7];
    int count;
    int next;
};

static void addDumpRange(InterpDumpRanges* r, const void* p, size_t n) {
    if (!p || n == 0 || r->count == 7) return;
    r->base[r->count] = reinterpret_cast<ULONG64>(p);
    r->size[r->count] = static_cast<ULONG>(n);
    ++r->count;
}

static void collectInterpRanges(ExecutionContext* ctx, InterpDumpRanges* r) {
    if (!ctx) return;
    addDumpRange(r, ctx, sizeof(ExecutionContext));
    if (Function* fn = ctx->currentFunction) {
        addDumpRange(r, fn, sizeof(Function));
        const char* name = fn->name.c_str();
        addDumpRange(r, name, std::strlen(name) + 1);
    }
    if (BasicBlock* bb = ctx->pc) {
        addDumpRange(r, bb, sizeof(BasicBlock));
        size_t n = bb->instructions.size();
        if (n > 0) {
            size_t lo = ctx->instrIndex > 9 ? ctx->instrIndex - 9 : 0;
            size_t hi = ctx->instrIndex + 8 < n ? ctx->instrIndex + 8 : n;
            if (lo < hi) addDumpRange(r, &bb->instructions[lo], (hi - lo) * sizeof(Instruction));
        }
    }
    int64_t rsp = ctx->cpu.gpr[x64::RSP].val;
    if (ctx->callStack.checkOverflow(rsp)) {
        int64_t above = reinterpret_cast<int64_t>(ctx->callStack.stackTop_) - rsp;
        addDumpRange(r, reinterpret_cast<const void*>(rsp),
                     static_cast<size_t>(above < 65536 ? above : 65536));
    }
}

static BOOL CALLBACK includeInterpRanges(PVOID param, const PMINIDUMP_CALLBACK_INPUT in,
                                         PMINIDUMP_CALLBACK_OUTPUT out) {
    if (in->CallbackType != MemoryCallback) return TRUE;
    auto* r = static_cast<InterpDumpRanges*>(param);
    if (r->next == r->count) return FALSE;
    out->MemoryBase = r->base[r->next];
    out->MemorySize = r->size[r->next];
    ++r->next;
    return TRUE;
}
#endif

// Minidump-on-crash (PHORM_MINIDUMP): write a .dmp next to the exe for offline
// analysis. `exceptionPointers` (the fault's EXCEPTION_POINTERS*, or nullptr for
// a hang) gives the dump the faulting thread + register context; `ctx` is the
// interpreter context the report names (nullptr when none), whose state the dump
// keeps and names in a comment stream -- which survives a rebuilt binary.
#ifdef _WIN32
static void writeMinidump(void* exceptionPointers, ExecutionContext* ctx) {
    // PHORM_MINIDUMP: off | light (default) | full.
    static const std::string mode = kMinidump.asStr();
    if (mode == "off" || mode == "0" || mode == "false" || mode == "no" ||
        mode == "none" || mode.empty()) {
        return;
    }
    char exePath[MAX_PATH] = {0};
    GetModuleFileNameA(nullptr, exePath, MAX_PATH);
    char* slash = std::strrchr(exePath, '\\');
    int dirLen = slash ? static_cast<int>(slash - exePath + 1) : 0;
    char dumpPath[MAX_PATH];
    std::snprintf(dumpPath, sizeof(dumpPath), "%.*sphorm_crash_%lu.dmp",
                  dirLen, exePath, (unsigned long)GetCurrentProcessId());
    HANDLE f = CreateFileA(dumpPath, GENERIC_WRITE, 0, nullptr,
                           CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        fiber_seh::crashPrintf("  [minidump] could not create %s\n", dumpPath);
        return;
    }
    MINIDUMP_EXCEPTION_INFORMATION mei = {};
    MINIDUMP_EXCEPTION_INFORMATION* meiPtr = nullptr;
    if (exceptionPointers) {
        mei.ThreadId = GetCurrentThreadId();
        mei.ExceptionPointers = static_cast<EXCEPTION_POINTERS*>(exceptionPointers);
        mei.ClientPointers = FALSE;
        meiPtr = &mei;
    }
    // Default (PHORM_MINIDUMP=light) is a LIGHT dump: the base already captures
    // every thread's stack + register context; WithDataSegs adds module
    // global/static data and WithHandleData the handle table -- a few MB, which
    // is what a post-mortem needs 90% of the time. WithIndirectlyReferencedMemory
    // keeps the memory around each pointer a stack holds: for an interpreter crash
    // that is the instruction, the context and the function being run, all heap,
    // without which the dump names a frame but not what it was executing.
    // PHORM_MINIDUMP=full opts into the full committed-memory dump (hundreds of MB)
    // when the light one isn't enough.
    MINIDUMP_TYPE dumpType = (mode == "full")
        ? static_cast<MINIDUMP_TYPE>(MiniDumpWithFullMemory | MiniDumpWithHandleData)
        : static_cast<MINIDUMP_TYPE>(MiniDumpWithDataSegs | MiniDumpWithThreadInfo |
                                     MiniDumpWithHandleData |
                                     MiniDumpWithIndirectlyReferencedMemory);
    // The comment: what the report's [interp] line says, plus the context's address for
    // `dx ((ExecutionContext*)<addr>)`. Readable with `.dumpdebug` / `!analyze` even when
    // the binary that wrote the dump is gone and no symbols match.
    char comment[512];
    if (ctx) {
        const char* fn = ctx->currentFunction ? ctx->currentFunction->name.c_str() : "(none)";
        std::snprintf(comment, sizeof(comment),
                      "phorm interp: function '%s' instrIndex=%zu ctx=0x%p", fn,
                      ctx->instrIndex, static_cast<void*>(ctx));
    } else {
        std::snprintf(comment, sizeof(comment), "phorm interp: no interpreter context");
    }
    MINIDUMP_USER_STREAM stream = {};
    stream.Type = CommentStreamA;
    stream.BufferSize = static_cast<ULONG>(std::strlen(comment) + 1);
    stream.Buffer = comment;
    MINIDUMP_USER_STREAM_INFORMATION streams = {};
    streams.UserStreamCount = 1;
    streams.UserStreamArray = &stream;

    InterpDumpRanges ranges = {};
    collectInterpRanges(ctx, &ranges);
    MINIDUMP_CALLBACK_INFORMATION cb = {};
    cb.CallbackRoutine = includeInterpRanges;
    cb.CallbackParam = &ranges;

    BOOL ok = MiniDumpWriteDump(
        GetCurrentProcess(), GetCurrentProcessId(), f,
        dumpType,
        meiPtr, &streams, &cb);
    CloseHandle(f);
    fiber_seh::crashPrintf("  [minidump] %s %s\n", ok ? "wrote" : "FAILED to write", dumpPath);
}
#else
static void writeMinidump(void*, ExecutionContext*) {}
#endif

#ifdef _WIN32
static void dumpAllThreads(DWORD skipTid);   // defined below (watchdog section)
#endif

// Registered into fiber_seh via phorm_set_crash_context_dumper: runs on the
// faulting thread, after fiber_seh's register/native-stack dump.
static void crashContextHook(void* exceptionPointers) {
    // crash-inject=stall:N: the report blocks here for good, as it would on a lock a frozen
    // secondary fault holds -- what the report deadline (crash_report.cpp) exists to end.
    static const bool stall = kCrashInject.asStr().rfind("stall:", 0) == 0;
    if (stall) {
        fiber_seh::crashPrintf("  [crash-inject] the report stalls here\n");
        for (;;) std::this_thread::sleep_for(std::chrono::seconds(60));
    }
    writeMinidump(exceptionPointers, t_currentCtx);
    dumpInterpState(t_currentCtx);
#ifdef _WIN32
    // Primary dump is complete (written lock-free, so nothing is buffered) BEFORE the
    // (deadlock-prone) all-threads walk, so it survives a stall. The other threads matter for a
    // concurrency crash (compile pool / actor workers).
    fiber_seh::crashPrintf("  --- all other threads ---\n");
    dumpAllThreads(GetCurrentThreadId());
#endif
}

// ---------------------------------------------------------------------------
// Hang watchdog
// ---------------------------------------------------------------------------
// Shared watchdog state (both platforms). watchdogPet() bumps g_progress; the
// monitor thread aborts + dumps if it stalls for g_watchdogMs.
static std::atomic<uint64_t> g_progress{0};             // bumped by watchdogPet()
static std::atomic<bool>    g_watchdogRun{false};
static unsigned             g_watchdogMs = 0;

#ifdef _WIN32
static HANDLE               g_targetThread = nullptr;   // real handle to the run thread
static DWORD                g_targetTid = 0;            // its id (to skip in all-threads dumps)

// Walk `thread`'s stack (already suspended) from `ctx`, printing each JIT-named /
// symbolized frame -- the "which Phorm function is looping" answer for a hang.
static void walkSuspendedThread(HANDLE thread, CONTEXT* ctx) {
    STACKFRAME64 sf = {};
    sf.AddrPC.Offset    = ctx->Rip; sf.AddrPC.Mode    = AddrModeFlat;
    sf.AddrFrame.Offset = ctx->Rbp; sf.AddrFrame.Mode = AddrModeFlat;
    sf.AddrStack.Offset = ctx->Rsp; sf.AddrStack.Mode = AddrModeFlat;
    HANDLE proc = GetCurrentProcess();
    fiber_seh::crashPrintf("  stack (run thread):\n");
    for (int i = 0; i < 48; ++i) {
        if (!StackWalk64(IMAGE_FILE_MACHINE_AMD64, proc, thread, &sf, ctx,
                         nullptr, SymFunctionTableAccess64, SymGetModuleBase64, nullptr))
            break;
        if (!sf.AddrPC.Offset) break;
        char sym[512];
        symbolizeFrame(reinterpret_cast<void*>(sf.AddrPC.Offset), sym, sizeof(sym));
        fiber_seh::crashPrintf("    [%02d] 0x%016llX  %s\n",
                               i, (unsigned long long)sf.AddrPC.Offset, sym);
    }
}

// Suspend + walk EVERY other thread in the process (skipping `skipTid`, already
// dumped). This is `~*k` -- the answer for a deadlock across the work-stealing
// compile pool / actor workers, where the stuck threads aren't the run thread.
// Caveat: symbolizing under suspension can deadlock if a suspended thread holds
// dbghelp's lock; used as a last-resort diagnostic (the process is aborting or
// crashing), and callers flush the primary dump FIRST so it survives a stall.
static void dumpAllThreads(DWORD skipTid) {
    DWORD  pid  = GetCurrentProcessId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 te; te.dwSize = sizeof(te);
    int shown = 0;
    if (Thread32First(snap, &te)) {
        do {
            if (te.th32OwnerProcessID != pid || te.th32ThreadID == skipTid) continue;
            HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT |
                                   THREAD_QUERY_INFORMATION, FALSE, te.th32ThreadID);
            if (!th) continue;
            if (SuspendThread(th) != static_cast<DWORD>(-1)) {
                CONTEXT tctx; std::memset(&tctx, 0, sizeof(tctx));
                tctx.ContextFlags = CONTEXT_FULL;
                if (GetThreadContext(th, &tctx)) {
                    fiber_seh::crashPrintf("  --- thread %lu ---\n",
                                           (unsigned long)te.th32ThreadID);
                    walkSuspendedThread(th, &tctx);
                    ++shown;
                }
                ResumeThread(th);
            }
            CloseHandle(th);
        } while (Thread32Next(snap, &te));
    }
    CloseHandle(snap);
    if (!shown) fiber_seh::crashPrintf("  (no other threads)\n");
}

static void watchdogLoop() {
    uint64_t lastSeen = g_progress.load(std::memory_order_relaxed);
    unsigned idleMs = 0;
    while (g_watchdogRun.load(std::memory_order_relaxed)) {
        Sleep(100);
        uint64_t cur = g_progress.load(std::memory_order_relaxed);
        if (cur != lastSeen) { lastSeen = cur; idleMs = 0; continue; }
        idleMs += 100;
        if (idleMs < g_watchdogMs) continue;

        fiber_seh::crashPrintf(
            "\n[HANG] watchdog: no forward progress in %u ms -- dumping the run "
            "thread and aborting\n", g_watchdogMs);
        if (g_targetThread) {
            SuspendThread(g_targetThread);
            CONTEXT tctx = {};
            tctx.ContextFlags = CONTEXT_FULL;
            if (GetThreadContext(g_targetThread, &tctx))
                walkSuspendedThread(g_targetThread, &tctx);
            ResumeThread(g_targetThread);
        }
        // Best-effort interp state (the run thread's last-entered context).
        dumpInterpState(g_lastCtx.load(std::memory_order_relaxed));
        // The minidump BEFORE the all-threads walk, as the crash hook orders it: that
        // walk can deadlock on dbghelp's lock, leaving the dump unwritten and the process
        // never aborting. The dump holds every thread anyway.
        writeMinidump(nullptr, g_lastCtx.load(std::memory_order_relaxed));   // no EXCEPTION_POINTERS for a hang
        // ALL other threads -- the deadlock diagnosis: which pool/actor workers
        // are stuck where. The run-thread dump above is already out (lock-free writes).
        fiber_seh::crashPrintf("\n[HANG] all other threads:\n");
        dumpAllThreads(g_targetTid);
        std::abort();
    }
}

static void armWatchdog() {
    static const int ms = kWatchdogMs.asInt();
    if (ms <= 0) return;
    g_watchdogMs = static_cast<unsigned>(ms);
    // Duplicate a REAL handle to this (the run) thread; GetCurrentThread() is a
    // pseudo-handle only valid on the calling thread.
    DuplicateHandle(GetCurrentProcess(), GetCurrentThread(),
                    GetCurrentProcess(), &g_targetThread,
                    0, FALSE, DUPLICATE_SAME_ACCESS);
    g_targetTid = GetCurrentThreadId();
    // Ensure dbghelp is initialized (formatSymbol does it lazily) before the
    // watchdog thread's StackWalk64 needs SymFunctionTableAccess64.
    char warm[64];
    formatSymbol(reinterpret_cast<void*>(&armWatchdog), warm, sizeof(warm));
    g_watchdogRun.store(true, std::memory_order_relaxed);
    std::thread(watchdogLoop).detach();
}
#else
// POSIX hang watchdog. No StackWalk64/thread-snapshot APIs here; instead we
// signal each thread and let it backtrace ITSELF (the same backtrace() +
// backtrace_symbols_fd path the POSIX crash handler uses). The monitor thread
// walks /proc/self/task to enumerate threads and tgkill()s each one at a time,
// waiting for its handler to finish so the per-thread dumps don't interleave.
static pid_t                 g_runTid = 0;    // gettid() of the arming (run) thread
static std::atomic<int>      g_btPhase{0};    // handshake: monitor sets 1, handler sets 2

// SIGUSR2 handler: dump the RECEIVING thread's native backtrace to stderr, then
// hand control back to the monitor. backtrace()/backtrace_symbols_fd() are the
// async-signal-safe pair already trusted by posixCrashHandler (no malloc).
static void hangSigHandler(int /*sig*/) {
    void* frames[64];
    int n = backtrace(frames, 64);
    backtrace_symbols_fd(frames, n, STDERR_FILENO);
    g_btPhase.store(2, std::memory_order_release);
}

// Signal every thread (skipping the monitor itself) and print its backtrace.
// One-at-a-time via the g_btPhase handshake so output stays per-thread coherent.
static void dumpAllThreadsPosix() {
    pid_t pid    = getpid();
    pid_t selfTid = static_cast<pid_t>(syscall(SYS_gettid));   // the monitor thread
    DIR* d = opendir("/proc/self/task");
    if (!d) { fiber_seh::crashPrintf("  (cannot open /proc/self/task)\n"); return; }
    struct dirent* e;
    while ((e = readdir(d)) != nullptr) {
        if (e->d_name[0] == '.') continue;
        pid_t tid = static_cast<pid_t>(std::atoi(e->d_name));
        if (tid == 0 || tid == selfTid) continue;
        fiber_seh::crashPrintf("  --- thread %d%s ---\n", tid,
                               tid == g_runTid ? " (run thread)" : "");
        g_btPhase.store(1, std::memory_order_release);
        if (syscall(SYS_tgkill, pid, tid, SIGUSR2) != 0) {
            fiber_seh::crashPrintf("    (tgkill failed -- thread may have exited)\n");
            continue;
        }
        // Wait up to ~500ms for the handler to complete (a thread with SIGUSR2
        // blocked never runs it -- time out and move on rather than wedge).
        for (int i = 0; i < 500 && g_btPhase.load(std::memory_order_acquire) != 2; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (g_btPhase.load(std::memory_order_acquire) != 2)
            fiber_seh::crashPrintf("    (no response -- SIGUSR2 blocked?)\n");
    }
    closedir(d);
}

static void watchdogLoop() {
    uint64_t lastSeen = g_progress.load(std::memory_order_relaxed);
    unsigned idleMs = 0;
    while (g_watchdogRun.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        uint64_t cur = g_progress.load(std::memory_order_relaxed);
        if (cur != lastSeen) { lastSeen = cur; idleMs = 0; continue; }
        idleMs += 100;
        if (idleMs < g_watchdogMs) continue;

        fiber_seh::crashPrintf(
            "\n[HANG] watchdog: no forward progress in %u ms -- dumping all "
            "threads and aborting\n", g_watchdogMs);
        // Best-effort interp state (the run thread's last-entered context).
        dumpInterpState(g_lastCtx.load(std::memory_order_relaxed));
        fiber_seh::crashPrintf("\n[HANG] thread backtraces:\n");
        dumpAllThreadsPosix();
        std::abort();
    }
}

static void armWatchdog() {
    static const int ms = kWatchdogMs.asInt();
    if (ms <= 0) return;
    g_watchdogMs = static_cast<unsigned>(ms);
    g_runTid = static_cast<pid_t>(syscall(SYS_gettid));
    // Process-wide SIGUSR2 disposition: any thread we tgkill() runs hangSigHandler.
    struct sigaction sa = {};
    sa.sa_handler = &hangSigHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    sigaction(SIGUSR2, &sa, nullptr);
    g_watchdogRun.store(true, std::memory_order_relaxed);
    std::thread(watchdogLoop).detach();
}
#endif

void install() {
    static bool done = false;
    if (done) return;
    done = true;
    // Bring up the SEH chokepoint, then register our dumper. This is the ONE
    // owner of the crash VEH's lifetime: called from the Runtime constructor
    // (every application path) and from the conphorm harness (before any test,
    // covering unit tests that never build a Runtime). ActorRuntime must not
    // install or remove it: that would disarm diagnostics for non-actor faults
    // once any actor test had run.
    fiber_seh::install();
    phorm_set_crash_context_dumper(&crashContextHook);
    armWatchdog();
}

void watchdogPet() {
    g_progress.fetch_add(1, std::memory_order_relaxed);
}

void injectFaultIfAsked() {
    static const std::string spec = kCrashInject.asStr();
    if (spec.empty()) return;
    static const std::string kind = spec.substr(0, spec.find(':'));
    static const long jobs = [] {
        const size_t colon = spec.find(':');
        char* end = nullptr;
        const long n = colon == std::string::npos ? 0 : std::strtol(spec.c_str() + colon + 1, &end, 10);
        if ((kind != "pool" && kind != "heap" && kind != "stderr" && kind != "stall") || n <= 0 ||
            !end || *end != '\0')
            throw std::runtime_error("crash-inject: '" + spec +
                                     "' is not pool:N, heap:N, stderr:N or stall:N (N > 0)");
        return n;
    }();
    static std::atomic<long> taken{0};
    const long k = taken.fetch_add(1);
    if (k >= jobs) return;
    // A lock holder takes its lock FIRST and faults LAST: the reporter (another job, which
    // faults sooner) then needs the lock while it is held, and the holder, a secondary fault,
    // waits forever with it.
    if (k == 0 && kind == "heap") {
#ifdef _WIN32
        HeapLock(GetProcessHeap());
#endif
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
    } else if (k == 0 && kind == "stderr") {
#ifdef _WIN32
        _lock_file(stderr);
#else
        flockfile(stderr);
#endif
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
    } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    *reinterpret_cast<volatile int*>(static_cast<uintptr_t>(0x10 + 8 * k)) = 1;
}

}  // namespace crash_diag
