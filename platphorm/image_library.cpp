// The runtime half of an AOT shared library: its init, its
// shutdown, and the entry each export's guard stub takes until the library is initialized. The
// library's object defines phorm_image_entries and the stubs, which name phorm_library_enter, so
// only a shared library links this member.
//
// What an executable's process setup does and a library does not: the signal disposition and
// the fiber fault handler belong to the host process. The handler is installed by the first
// fiber stack instead (allocateJitStack), so a library that never runs an actor or a coroutine
// leaves the host's exception handling alone.

#include <platphorm/actor_runtime.h>     // g_currentActorState: is this panic on an actor
#include <platphorm/flag_registry.h>
#include <platphorm/image_run.h>
#include <platphorm/jit_unwind.h>        // deregisterImageEhFrames
#include <platphorm/runtime_helpers.h>   // phorm_heap_init, phorm_set_fatal_shutdown_hook
#include <platphorm/tls_runtime.h>

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>   // FlsAlloc: the thread-exit callback
#endif

extern "C" const PhormImageEntries phorm_image_entries;

extern "C" {
volatile uint8_t phorm_library_ready = 0;
}

namespace {

enum class LibraryState : uint8_t { Uninitialized, Ready, Failed, ShutDown };

std::mutex g_libraryLock;
LibraryState g_libraryState = LibraryState::Uninitialized;
ImageRun g_libraryRun{&phorm_image_entries};
// The thread running the init hooks: an export it reaches from there (a callback through C)
// would wait on the lock it holds.
std::atomic<std::thread::id> g_initializingThread{};

const char* libraryName() { return phorm_image_entries.libraryName; }

// One line about the library, to stderr and on Windows also to the debug channel: a host such
// as Excel has no console and discards stderr, so an initialization failure inside it would
// say nothing. A debugger
// or DebugView shows the channel. For the library's own C++ frames, not the raw panic writer.
void report(const char* fmt, ...) {
    char line[1024];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(line, sizeof line, fmt, args);
    va_end(args);
    std::fputs(line, stderr);
    std::fflush(stderr);
#ifdef _WIN32
    OutputDebugStringA(line);
#endif
}

// A panic on an actor ends that actor, as in an executable: the hook returns, phorm_panic
// throws, and the actor runtime catches it at the fiber's entry and marks the actor dead.
// Anywhere else it cannot unwind into the
// library's C caller, so it ends the process. phorm_panic has printed its
// message.
void libraryPanicHook() {
    if (g_currentActorState) return;
    report("%s: a panic inside the library ends the process\n", libraryName());
    std::abort();
}

// Runs one shutdown or init step, reporting what it threw. True when it did not throw.
template <typename Step>
bool reported(const char* what, Step step) {
    try {
        step();
        return true;
    } catch (const std::exception& e) {
        report("%s: %s failed: %s\n", libraryName(), what, e.what());
    } catch (...) {
        report("%s: %s failed\n", libraryName(), what);
    }
    return false;
}

[[noreturn]] void endProcess(const char* why) {
    report("%s: %s; ending the process\n", libraryName(), why);
    std::abort();
}

// ---- A C caller's thread exit ----
//
// A thread the library armed gets a hook that runs when the thread ends: while the library is
// up, its threadlocal destructors and the free of its block (phorm_tls_thread_exit, on that
// thread); after shutdown only the free, since no Phorm code may run then.
//
// Windows: a fiber-local-storage callback, which runs at thread exit before DLL_THREAD_DETACH
// and OUTSIDE the loader lock (measured: inside one, PEB->LoaderLock is not owned and
// LoadLibrary works, where a TLS callback's DLL_THREAD_DETACH owns it).
// Shutdown's FlsFree calls it on the shutdown thread for every thread still holding a value --
// so the value is the block, and that path only frees it -- and unregisters it before the host
// can unload the library.
//
// Linux: a C++ thread_local guard. glibc runs C++ thread_local destructors before pthread_key
// destructors, so a key's destructor would find the Phorm heap's per-thread state already gone;
// a thread_local constructed AFTER that state is destroyed BEFORE it, so the heap is touched
// first.
//
// Windows under gcc: both. gcc emulates thread_local, and mcfgthread tears a std::thread's
// thread-locals down as soon as its procedure returns -- before Windows runs FLS callbacks -- so
// the callback's phorm_tls_thread_exit would touch freed state (it faulted in the "called from C"
// test, hosted by a gcc-built conphorm). The guard's destructor runs inside that teardown, while
// they are still valid, and clears the FLS value so the callback skips the thread. On a thread
// mcfgthread did not create the callback runs first, and the guard then finds no value.
void threadExit(void* block) {
    std::lock_guard<std::mutex> lock(g_libraryLock);
    if (g_libraryState == LibraryState::Ready)
        reported("running a thread's threadlocal destructors", [] { phorm_tls_thread_exit(); });
    else
        phorm_tls_release_block(block);
}

#ifdef _WIN32
DWORD g_threadExitFls = FLS_OUT_OF_INDEXES;
// Set while shutdown's FlsFree runs the callback for every thread, on the shutdown thread,
// which holds the library lock.
std::atomic<bool> g_releasingAll{false};

void WINAPI threadExitCallback(void* block) {
    if (!block) return;
    if (g_releasingAll.load()) {
        phorm_tls_release_block(block);
        return;
    }
    threadExit(block);
}
#endif

#if !defined(_WIN32) || (defined(__GNUC__) && !defined(__clang__))
#define PHORM_THREAD_EXIT_GUARD 1
#endif

#ifdef PHORM_THREAD_EXIT_GUARD
struct ThreadExitGuard {
    void* block = nullptr;
    ~ThreadExitGuard() {
#ifdef _WIN32
        // The FLS value is the arming: empty when the callback ran first, or shutdown released it.
        void* armed = FlsGetValue(g_threadExitFls);
        if (!armed) return;
        FlsSetValue(g_threadExitFls, nullptr);   // a null value gets no callback
        threadExit(armed);
#else
        if (block) threadExit(block);
#endif
    }
};
thread_local bool t_threadExitArmed = false;
#endif

// Gives this thread its exit hook, once. A library without threadlocals gives a thread no block,
// and there is nothing to release.
void armThreadExit() {
    void* block = phorm_tls_block();
    if (!block) return;
#ifdef _WIN32
    if (!FlsGetValue(g_threadExitFls) && !FlsSetValue(g_threadExitFls, block))
        throw std::runtime_error("FlsSetValue failed (error " + std::to_string(GetLastError()) + ")");
#endif
#ifdef PHORM_THREAD_EXIT_GUARD
    if (t_threadExitArmed) return;
    phorm_free(phorm_alloc(16));   // the heap's per-thread state first: see above
    static thread_local ThreadExitGuard guard;
    guard.block = block;
    t_threadExitArmed = true;
#endif
}

}  // namespace

extern "C" int phorm_library_init() {
    if (g_initializingThread.load() == std::this_thread::get_id())
        endProcess("the library was entered again during its own initialization");
    std::lock_guard<std::mutex> lock(g_libraryLock);
    switch (g_libraryState) {
    case LibraryState::Ready:
        return 0;
    case LibraryState::Failed:
        report("%s: initialization failed earlier\n", libraryName());
        return 1;
    case LibraryState::ShutDown:
        report("%s: the library was shut down and cannot be initialized again\n", libraryName());
        return 1;
    case LibraryState::Uninitialized:
        break;
    }
    g_initializingThread.store(std::this_thread::get_id());
    const bool ok = reported("initialization", [] {
        const PhormImageEntries& e = phorm_image_entries;
        // The flags from the environment (PHORM_*), knowing the compiler's names.
        FlagRegistry::instance().setForeignFlagNames(e.flagNameHashes,
                                                     static_cast<size_t>(e.flagNameHashCount));
        FlagRegistry::instance().initFromEnvironment();
        phorm_tls_slot_offset_varies();
        phorm_heap_init();
        phorm_set_fatal_shutdown_hook(&libraryPanicHook);
#ifdef _WIN32
        g_threadExitFls = FlsAlloc(&threadExitCallback);
        if (g_threadExitFls == FLS_OUT_OF_INDEXES)
            throw std::runtime_error("FlsAlloc failed (error " + std::to_string(GetLastError()) + ")");
#endif
        phorm_image_start(e);
        // This thread got its block from the start, so its exports take the fast path and
        // never reach phorm_library_enter, which arms the others.
        armThreadExit();
    });
    g_initializingThread.store(std::thread::id{});
    if (!ok) {
        g_libraryState = LibraryState::Failed;
        return 1;
    }
    g_libraryState = LibraryState::Ready;
    // After everything init wrote: x86 makes stores visible in order, so a stub that reads 1
    // sees them.
    phorm_library_ready = 1;
    return 0;
}

extern "C" void phorm_library_shutdown() {
    std::lock_guard<std::mutex> lock(g_libraryLock);
    const LibraryState was = g_libraryState;
    g_libraryState = LibraryState::ShutDown;
    phorm_library_ready = 0;
    if (was != LibraryState::Ready) return;   // nothing ran, or init failed part way
    // A library has no main: its exit hooks read 0.
    reported("shutdown", [] { phorm_image_stop(g_libraryRun, /*fatal=*/false, 0); });
    // The handler, the unwind frames and the thread-exit callback are this library's, and the
    // host may unload it now. FlsFree runs the callback here for every thread still armed, which
    // frees each block (threadExitCallback).
    phorm_remove_fault_handler();
#ifdef _WIN32
    g_releasingAll.store(true);
    FlsFree(g_threadExitFls);
    g_threadExitFls = FLS_OUT_OF_INDEXES;
#else
    const PhormImageEntries& e = phorm_image_entries;
    for (uint64_t i = 0; i < e.ehFrameCount; ++i) deregisterImageEhFrames(e.ehFrames[i]);
#endif
}

extern "C" void phorm_library_enter() {
    if (!phorm_library_ready && phorm_library_init() != 0)
        endProcess("an export was called but the library is not initialized");
    // A C caller's thread the runtime has never seen gets its per-thread block here, on its
    // first call (a no-op for a library without threadlocals, or a thread that has one), and the
    // hook that releases it when the thread ends.
    if (!reported("arming this thread's threadlocals", [] {
            phorm_tls_thread_enter();
            armThreadExit();
        }))
        endProcess("an export was called on a thread the library could not arm");
}
