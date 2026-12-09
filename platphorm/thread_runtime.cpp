#include <platphorm/thread_runtime.h>

#include <platphorm/image_run.h>          // phorm_register_thread_shutdown
#include <platphorm/phorm_trace.h>
#include <platphorm/race_perturb.h>
#include <platphorm/runtime_callbacks.h>
#include <platphorm/runtime_flags.h>   // kThreadTrace
#include <platphorm/runtime_helpers.h>
#include <platphorm/tls_runtime.h>   // per-thread Phorm TLS block

#include <atomic>
#include <iterator>   // std::size
#include <chrono>
#include <cstdarg>
#include <cstddef>       // size_t
#include <cstdio>
#include <cstring>       // memcpy
#include <memory>        // shared_ptr (SpawnedThread::bodyDone)
#include <mutex>
#include <thread>
#include <unordered_map>

// Shared tracing infrastructure in phorm_trace.h: per-thread append-mode
// files, runtime gated on PHORM_THREAD_TRACE env var, zero-cost compile
// out via PHORM_TRACE_COMPILED=0.
static TraceCategory g_threadTraceCategory(kThreadTrace, "thread_trace", /*flushEachWrite=*/false);

// Race-window perturbation for the parallel() / spawn / join / atomic / CV
// paths exercised by test_parallel_races.cpp. Definition is shared in
// race_perturb.h; one -DPHORM_RACE_PERTURB covers every runtime TU.

static inline void threadTrace(const char* fmt, ...) {
    if (!g_threadTraceCategory.enabled()) return;
    va_list args;
    va_start(args, fmt);
    g_threadTraceCategory.write(fmt, args);
    va_end(args);
}

// ============================================================================
// JIT Dispatch Table
// ============================================================================

// JIT dispatch table: shared via phorm_get_jit_dispatch_table().

// ============================================================================
// Thread Registry
// ============================================================================

// `bodyDone` is set by the thread itself once its Phorm body and env drop are
// over: what a fatal shutdown waits on, since a std::thread cannot be joined
// against a deadline. Shared, because the thread outlives a registry entry that
// phorm_thread_shutdown detaches.
struct SpawnedThread {
    std::thread thread;
    std::shared_ptr<std::atomic<bool>> bodyDone;
};
static std::mutex s_threadRegistryMutex;
static std::unordered_map<int64_t, SpawnedThread> s_threadRegistry;
static int64_t s_nextThreadId = 1;

extern "C" int64_t phorm_thread_spawn(int64_t closurePtr) {
    if (closurePtr == 0) {
        threadTrace("SPAWN closurePtr=0 -> id=0 (null closure)");
        return 0;
    }

#ifdef PHORM_TRACK_ALLOCS
    // Attribute inner phorm_alloc / phorm_free calls to our caller so
    // thread-spawn env allocations don't collapse under
    // phorm_thread_spawn's own body. See runtime_helpers.h for the
    // AllocSourceHintGuard / getCallSite() pattern.
    AllocSourceHintGuard hg(getCallSite());
#endif

    int64_t* closureData = reinterpret_cast<int64_t*>(closurePtr);
    int64_t funcPtrVal = closureData[0];
    int64_t envPtr     = closureData[1];
    int64_t envSize    = closureData[2];
    int64_t envDropFn  = closureData[3];
    int64_t envCopyFn  = closureData[4];

    // Deep-copy the environment so the thread owns it. The caller's
    // closure may be destroyed before the thread finishes. If the env
    // has owning captures (envCopyFn set), delegate to the per-literal
    // generated copy fn so closure/string/array captures are deep-cloned
    // rather than aliased. Dispatch mirrors phorm_copy_closure:
    // JIT dispatch table first, fall through to the RuntimeCallbacks
    // interpreter trampoline, throw if neither is available.
    int64_t ownedEnv = 0;
    if (envPtr != 0 && envSize > 0) {
        if (envCopyFn != 0) {
            void* native = phorm_jit_dispatch_entry(static_cast<uint32_t>(envCopyFn));
            DISPATCH_TRACE("env_copy", native != nullptr);
            if (!native) {
                std::fprintf(stderr,
                    "phorm_thread_spawn: no dispatch entry for env_copy_fn "
                    "(funcId=%llu)\n", (unsigned long long)envCopyFn);
                return 0;
            }
            using CopyFn = int64_t (*)(int64_t);
            ownedEnv = reinterpret_cast<CopyFn>(native)(envPtr);
        } else {
            // Pure primitive env — flat copy via phorm_malloc so the
            // tracker sees it (paired with phorm_destroy_closure's
            // phorm_free). std::malloc here would show up as an
            // untracked alloc later.
            void* buf = phorm_malloc(static_cast<size_t>(envSize));
            if (!buf) return 0;
            std::memcpy(buf, reinterpret_cast<void*>(envPtr),
                         static_cast<size_t>(envSize));
            ownedEnv = reinterpret_cast<int64_t>(buf);
        }
    }

    // Resolve the thread body through the shared dispatch table. ONE path: with
    // the JIT off the table holds a trampoline into the interpreter, so there is
    // no second engine to branch on.
    void* nativeCode = phorm_jit_dispatch_entry(static_cast<uint32_t>(funcPtrVal));
    // TEMPORARY: which branch a dispatch site actually takes.
    // "Nothing broke" and "the routing changed" are different claims, and only
    // this distinguishes them.
    DISPATCH_TRACE("thread_body", nativeCode != nullptr);

    int64_t id;
    size_t registrySize;
    {
        std::lock_guard<std::mutex> lock(s_threadRegistryMutex);
        id = s_nextThreadId++;
        registrySize = s_threadRegistry.size();
    }
    // Widen the window where the id is reserved but the thread handle is
    // not yet in the registry. A racing join(id) from another worker
    // (or from main before spawn_thread returns, if the id somehow
    // leaked) would find the registry empty and silently fail to join.
    racePerturbYield();
    threadTrace("SPAWN id=%lld funcPtr=%lld envSize=%lld envCopyFn=%lld envDropFn=%lld "
                "ownedEnv=0x%llx native=%p registrySize_before=%zu",
                (long long)id, (long long)funcPtrVal, (long long)envSize,
                (long long)envCopyFn, (long long)envDropFn,
                (unsigned long long)ownedEnv, nativeCode, registrySize);

    // On thread finish, release the env's owning slots (body closure,
    // strings, etc.) via envDropFn before freeing the env buffer —
    // matches phorm_destroy_closure's cleanup shape. Without this,
    // inner captures leak because std::free only reclaims the flat
    // env bytes. phorm_free (not std::free) so PHORM_TRACK_ALLOCS sees
    // the matching release for phorm_env_alloc / phorm_malloc.
    auto runEnvDrop = [envDropFn](int64_t env) {
        if (env == 0) return;
        if (envDropFn != 0) {
            void* native = phorm_jit_dispatch_entry(static_cast<uint32_t>(envDropFn));
            DISPATCH_TRACE("env_drop", native != nullptr);
            if (!native) {
                // This runs on the spawned thread's teardown path, where a throw
                // has nowhere to go -- report and carry on to the free, rather
                // than skip silently.
                std::fprintf(stderr,
                    "phorm_thread_spawn: no dispatch entry for env_drop_fn "
                    "(funcId=%llu) -- captures leak\n",
                    (unsigned long long)envDropFn);
            } else {
                using DropFn = void (*)(int64_t);
                reinterpret_cast<DropFn>(native)(env);
            }
        }
        phorm_free(reinterpret_cast<void*>(env));
    };

    // Give the spawned thread a Phorm TLS block for the duration of its body.
    // Both spawn paths (native and interpreted) and both exception paths run
    // through this one object rather than four hand-copied enter/exit pairs.
    // spawn_thread runs ARBITRARY Phorm -- and Phorm's own parallel() is built
    // on it -- so "a parallel() body reads a threadlocal" is a first-class
    // case, not an edge one.
    struct TlsThreadScope {
        TlsThreadScope()  { phorm_tls_thread_enter(); }
        ~TlsThreadScope() { phorm_tls_thread_exit(); }
    };

    if (!nativeCode) {
        // Say WHICH invariant broke: no table published at all (something unpublished
        // the running program's), or a table without this slot.
        std::fprintf(stderr,
            "phorm_thread_spawn: no dispatch entry for thread body (funcId=%lld; %s)\n",
            (long long)funcPtrVal,
            phorm_get_jit_dispatch_table() ? "the table has no entry for it"
                                           : "NO dispatch table is published");
        threadTrace("SPAWN id=%lld FAIL no dispatch entry", (long long)id);
        runEnvDrop(ownedEnv);
        return 0;
    }
    std::thread t;
    auto bodyDone = std::make_shared<std::atomic<bool>>(false);
    {
        auto nativeFn = reinterpret_cast<void(*)(int64_t)>(nativeCode);
        t = std::thread([nativeFn, ownedEnv, runEnvDrop, id, bodyDone]() {
            // Widen the window between thread start and first body call
            // so the spawning thread's post-spawn work (register emplace,
            // loop iteration, reassign worker closure) races with an
            // already-running worker rather than serializing cleanly.
            racePerturbYield();
            TlsThreadScope tlsScope;
            threadTrace("RUN id=%lld envPtr=0x%llx (native)",
                        (long long)id, (unsigned long long)ownedEnv);
            // Firewall the thread body the same way the actor worker loop does
            // (actor_runtime.cpp): an exception escaping a std::thread lambda
            // calls std::terminate and takes the whole process down (exit 127).
            // A spawned Phorm thread that throws should die alone, not abort the
            // program, so its env still drops below.
            try {
                nativeFn(ownedEnv);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[spawn_thread %lld] UNCAUGHT: %s\n", (long long)id, e.what());
                std::fflush(stderr);
            } catch (...) {
                std::fprintf(stderr, "[spawn_thread %lld] UNCAUGHT non-std exception\n", (long long)id);
                std::fflush(stderr);
            }
            threadTrace("EXIT id=%lld", (long long)id);
            runEnvDrop(ownedEnv);
            bodyDone->store(true, std::memory_order_release);
        });
    }

    {
        std::lock_guard<std::mutex> lock(s_threadRegistryMutex);
        s_threadRegistry.emplace(id, SpawnedThread{std::move(t), std::move(bodyDone)});
    }
    // The run's end joins the threads through this, so it names no thread code (image_run.h).
    phorm_register_thread_shutdown(&phorm_thread_shutdown);
    threadTrace("SPAWN id=%lld registered", (long long)id);

    return id;
}

extern "C" void phorm_thread_join(int64_t handle) {
    threadTrace("JOIN_BEGIN handle=%lld", (long long)handle);
    std::thread t;
    bool found = false;
    {
        std::lock_guard<std::mutex> lock(s_threadRegistryMutex);
        auto it = s_threadRegistry.find(handle);
        if (it == s_threadRegistry.end()) {
            threadTrace("JOIN handle=%lld NOT_FOUND", (long long)handle);
            return;
        }
        // Widen the window between find() and move+erase. A concurrent
        // join(same_handle) from another thread (if a handle ever
        // escaped into a shared container) would also find the iterator
        // here — both would attempt to move+erase, one getting an
        // already-moved-from thread object.
        racePerturbYield();
        t = std::move(it->second.thread);
        s_threadRegistry.erase(it);
        found = true;
    }
    if (t.joinable()) {
        t.join();
        threadTrace("JOIN handle=%lld done (found=%d joinable=1)", (long long)handle, found);
    } else {
        threadTrace("JOIN handle=%lld skipped (found=%d not joinable)", (long long)handle, found);
    }
}

// Every thread the program spawned and never joined is still in
// s_threadRegistry as a JOINABLE std::thread when the process tears down, and
// ~thread on a joinable thread calls std::terminate. That is not an
// end-of-life nicety, it fires on any program that returns from main without
// joining, and it takes the exit code with it. For a main that spawns, prints,
// and returns 0:
//
//   Linux    exit 134   terminate in ~unordered_map<int64_t, std::thread>,
//                       reported as "uncaught C++ exception: (no active
//                       exception)" -- which names neither threads nor the map
//   Windows  exit 127   SEH 0xC0000005 on the SPAWNED thread first, faulting in
//                       JIT pages teardown had already freed under it
//
// A program's exit status is its own test oracle, so neither is acceptable, and
// the Windows arm is why DETACH is not the normal answer: a detached thread
// still executes Phorm out of JIT pages and still reads globals that
// runExitHooksAndFini is about to destroy.
//
// `fatal` picks which of the two safe answers to give:
//   * normal -- JOIN, letting each body finish before anything it runs on is
//     freed. This is the only ordering that makes teardown safe.
//   * fatal  -- a BOUNDED join: one shared deadline, join every thread whose body
//     finishes inside it, DETACH only the stragglers, and report how many there
//     are. Waiting without a bound on a wedged thread would turn a crash into a
//     hang, and a terminate() out of the registry's destructor would replace the
//     panic being reported with an unrelated one.
//
// A detached straggler is still executing Phorm, so it must not have anything
// freed under it, and the caller acts on the count (phorm_stop_runtimes,
// image_run.h): with any straggler it skips global teardown and keeps the
// program's memory instead of freeing it.
//
// runFini() is not skipped on every fatal exit: a destructor can flush a file or
// restore a terminal as well as free, and dropping those whenever a program panics
// is the bug FatalShutdown exists to stop. Skipping it ONLY when a straggler
// remains -- the one case where running it is a use-after-free -- and saying so on
// stderr is the narrower rule. Suspending the threads is no answer either: suspend
// one inside the allocator and teardown deadlocks in `free`.
//
// The wait is on `bodyDone`, which the thread sets after its body and env drop,
// rather than a native timed join (WaitForSingleObject / pthread_timedjoin_np):
// the latter reaps a pthread behind std::thread's back. What matters is that no
// Phorm runs, and after `bodyDone` none does; the join that follows waits only for
// the thread's own exit.
extern "C" int phorm_thread_shutdown(bool fatal, int budgetMs) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(budgetMs);
    int detached = 0;
    for (;;) {
        int64_t id;
        SpawnedThread st;
        {
            std::lock_guard<std::mutex> lock(s_threadRegistryMutex);
            if (s_threadRegistry.empty()) break;
            auto it = s_threadRegistry.begin();
            id = it->first;
            st = std::move(it->second);
            s_threadRegistry.erase(it);
        }
        // Drained one at a time, with the lock released across the wait: a body
        // being joined may itself spawn (Phorm's parallel() is built on
        // spawn_thread), and that spawn takes this same mutex. Re-checking
        // `empty()` each pass is what picks those up.
        if (!st.thread.joinable()) {
            threadTrace("SHUTDOWN id=%lld not joinable", (long long)id);
            continue;
        }
        if (fatal) {
            while (!st.bodyDone->load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            if (!st.bodyDone->load(std::memory_order_acquire)) {
                st.thread.detach();
                ++detached;
                threadTrace("SHUTDOWN id=%lld detached still running (fatal)", (long long)id);
                continue;
            }
        }
        st.thread.join();
        threadTrace("SHUTDOWN id=%lld joined", (long long)id);
    }
    return detached;
}

extern "C" int64_t phorm_thread_count() {
    int n = static_cast<int>(std::thread::hardware_concurrency());
    int out = (n > 0) ? n : 4;
    threadTrace("THREAD_COUNT -> %d (hardware=%d)", out, n);
    return out;
}

// This file's helpers, named for leak-report call sites (runtime_helpers.h).
static const RuntimeSymbol kThreadRuntimeSymbols[] = {
    PHORM_RUNTIME_SYMBOL(phorm_thread_spawn),
    PHORM_RUNTIME_SYMBOL(phorm_thread_join),
    PHORM_RUNTIME_SYMBOL(phorm_thread_count),
};
static RuntimeSymbolList s_threadRuntimeSymbols(kThreadRuntimeSymbols, std::size(kThreadRuntimeSymbols));

// ============================================================================
// Mutexes and condition variables are not here: they are the `thread` module's
// `Mutex` / `CondVar` value types, built on the platform's own primitive
// through FFI (SRWLOCK + CONDITION_VARIABLE on Windows, pthread_mutex_t +
// pthread_cond_t on Linux). The runtime supplies no locking primitive to Phorm
// at all -- which is the point: an FFI call into a system library is not an
// intrinsic, so a self-hosting compiler does not have to provide one.
//
// They need no create and no destroy: both platforms' initialisers are entirely
// zero bytes, so Phorm's universal zero-init IS a valid initialiser.
// ============================================================================
