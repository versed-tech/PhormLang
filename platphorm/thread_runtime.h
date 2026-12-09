#pragma once

// ============================================================================
// Thread Runtime — Thread Primitives
// ============================================================================
//
// Low-level threading primitives callable from both interpreter and JIT.
// The thread.phorm module wraps these into user-facing types and functions.

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Threads
// ============================================================================

// Spawn a new thread running the closure at closurePtr.
// closurePtr points to { func_ptr, env_ptr, env_size } (24 bytes).
// Returns thread handle ID (>0) on success, 0 on failure.
int64_t  phorm_thread_spawn(int64_t closurePtr);

// Block until the thread completes. Removes handle from registry.
void     phorm_thread_join(int64_t handle);

// Clear the registry of threads the program never joined, at process teardown.
// Normal (`fatal` false): JOIN each; `budgetMs` is unused. Fatal (a panic is
// already unwinding): join every thread whose body finishes within `budgetMs`
// and DETACH the rest. Returns how many were detached still running -- their
// bodies can still reach everything the program owns. See the definition.
int      phorm_thread_shutdown(bool fatal, int budgetMs);

// Return the number of hardware threads (std::thread::hardware_concurrency).
int64_t  phorm_thread_count();

// No mutex or condition-variable entry points: those are the `thread` module's
// `Mutex` / `CondVar` value types over the platform's own primitive via FFI
// The runtime hands Phorm no locking primitive at all.

#ifdef __cplusplus
}
#endif
