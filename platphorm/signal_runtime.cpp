#include <platphorm/signal_runtime.h>

#include <platphorm/runtime_callbacks.h>
#include <platphorm/runtime_helpers.h>
#include <platphorm/signal_defs.h>

#include <cstdint>
#include <iterator>   // std::size
#include <cstddef>       // size_t
#include <mutex>
#include <atomic>

#ifdef _WIN32
#include <windows.h>
#else
#include <signal.h>
#include <pthread.h>
#endif

// ============================================================================
// Signal handler registry
// ============================================================================

static constexpr int MAX_SIGNALS = 16;

struct SignalHandler {
    int64_t funcPtr = 0;
    int64_t envPtr = 0;
    std::atomic<bool> registered{false};
};

static SignalHandler s_handlers[MAX_SIGNALS];

static void invokeHandler(int signum) {
    if (signum < 0 || signum >= MAX_SIGNALS) return;
    auto& h = s_handlers[signum];
    if (!h.registered.load()) return;

    // ONE path through the shared dispatch table -- with the JIT off it holds a
    // trampoline into the interpreter, so there is no second engine to branch
    // on. The accessor bounds-checks against the table's actual count.
    if (h.funcPtr < 0) return;
    void* nativeCode = phorm_jit_dispatch_entry(static_cast<uint32_t>(h.funcPtr));
    if (!nativeCode) {
        // A signal handler cannot throw, and must not be silent either: a
        // registered handler that never runs looks exactly like a signal that
        // never arrived.
        std::fprintf(stderr,
            "phorm signal %d: no dispatch entry for handler (funcId=%lld)\n",
            signum, (long long)h.funcPtr);
        return;
    }
    reinterpret_cast<void(*)(int64_t)>(nativeCode)(h.envPtr);
}

// ============================================================================
// Platform-specific signal handling
// ============================================================================

#ifdef _WIN32

static BOOL WINAPI consoleCtrlHandler(DWORD ctrlType) {
    switch (ctrlType) {
        case CTRL_C_EVENT:
            invokeHandler(SignalTag::INT);
            return TRUE;
        case CTRL_BREAK_EVENT:
            invokeHandler(SignalTag::QUIT);
            return TRUE;
        case CTRL_CLOSE_EVENT:
        case CTRL_LOGOFF_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            invokeHandler(SignalTag::TERM);
            return TRUE;
    }
    return FALSE;
}

static std::once_flag s_ctrlHandlerOnce;

static void ensureCtrlHandler() {
    std::call_once(s_ctrlHandlerOnce, []() {
        SetConsoleCtrlHandler(consoleCtrlHandler, TRUE);
    });
}

#else
// Linux/macOS: use sigaction
static void unixSignalHandler(int signum) {
    invokeHandler(signum);
}

static void registerUnixSignal(int signum) {
    struct sigaction sa = {};
    sa.sa_handler = unixSignalHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(signum, &sa, nullptr);
}
#endif

// ============================================================================
// Public API
// ============================================================================

extern "C" void phorm_signal_process_init(void) {
#ifndef _WIN32
    static std::once_flag once;
    std::call_once(once, []() {
        struct sigaction cur = {};
        if (sigaction(SIGPIPE, nullptr, &cur) == 0 && cur.sa_handler == SIG_DFL) {
            struct sigaction sa = {};
            sa.sa_handler = SIG_IGN;
            sigemptyset(&sa.sa_mask);
            sigaction(SIGPIPE, &sa, nullptr);
        }
    });
#endif
}

extern "C" void phorm_on_signal(int64_t signum, int64_t closurePtr) {
    if (signum < 0 || signum >= MAX_SIGNALS || closurePtr == 0) return;

    int64_t funcPtr = *reinterpret_cast<int64_t*>(closurePtr);
    int64_t envPtr = *reinterpret_cast<int64_t*>(closurePtr + 8);

    auto& h = s_handlers[signum];
    h.funcPtr = funcPtr;
    h.envPtr = envPtr;
    h.registered.store(true);

#ifdef _WIN32
    ensureCtrlHandler();
#else
    registerUnixSignal(static_cast<int>(signum));
#endif
}

// This file's helpers, named for leak-report call sites (runtime_helpers.h).
static const RuntimeSymbol kSignalRuntimeSymbols[] = {
    PHORM_RUNTIME_SYMBOL(phorm_on_signal),
};
static RuntimeSymbolList s_signalRuntimeSymbols(kSignalRuntimeSymbols, std::size(kSignalRuntimeSymbols));
