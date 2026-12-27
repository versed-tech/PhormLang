#pragma once

// ============================================================================
// Coroutine Runtime — Unified Coroutine Support (Interpreter + JIT)
// ============================================================================
//
// Provides a single coroutine API that works for both interpreted and
// JIT-compiled coroutine body functions. The control flow is identical:
//
//   create → resume → [entry → body → yield → ...] → dead → destroy
//
// The mechanism differs by mode:
//   - JIT:         Real stack switching via the frozen context switch stub.
//                  Each coroutine gets a real stack (VirtualAlloc). CORO_YIELD
//                  compiles to `call phorm_coro_yield`.
//   - Interpreter: Virtual context switch by saving/restoring CPUState + pc +
//                  instrIndex into SwitchContext. Each coroutine gets a
//                  CallStack (virtual stack buffer). CORO_YIELD in executeInstr
//                  triggers the virtual context swap.
//
// Mode is determined by the `interp` pointer passed to phorm_coro_create:
//   - non-null → interpreter mode
//   - null     → JIT mode

#include <platphorm/context_switch.h>
#include <platphorm/executable_status.h>
#include <platphorm/noinline.h>
#include <platphorm/phorm_asan.h>   // PHORM_ASAN_BUILD: the caller's peer stack

#include <cstdint>
#include <cstddef>
#include <exception>
#include <vector>
#include <unordered_map>
#include <mutex>

// ============================================================================
// CoroutineContext — Per-coroutine state
// ============================================================================

struct CoroutineContext {
    int64_t id;
    ExecutableStatus status;

    // Body function pointer.
    // Interpreter mode: Function* cast to void*.
    // JIT mode: native code pointer.
    void* funcPtr;

    // JIT-only: the original dispatch-table funcId for the body. Stashed
    // because `funcPtr` above is overwritten with the resolved native
    // address, but phorm_coro_destroy needs the funcId to look up the
    // body's __frame_dtor via phorm_get_frame_dtor. Set in
    // phorm_coro_create. Unused (0) in interpreter mode.
    uint32_t bodyFuncId = 0;

    // Initial arguments (consumed on first resume)
    std::vector<int64_t> arguments;

    // Saved context pairs (used by both modes)
    SwitchContext callerCtx;        // Saved caller state
    SwitchContext coroCtx;          // Saved coroutine state

    // Index of the suspend point the body is currently parked at (-1
    // if never suspended). Written by the body's IR via
    // `__set_suspend(N)` immediately before every CORO_YIELD. Read by
    // phorm_coro_destroy so the body's per-suspend frame destructor
    // knows which slots are alive on `frameRbp` and need their
    // destructors run when the coroutine is dropped without resuming.
    int32_t currentSuspendId = -1;

    // Body's RBP captured by phorm_coro_set_suspend at every suspend-
    // id write. Equals the body's frame regardless of suspend depth
    // (covers indirect suspends through net module wrappers); see the
    // matching ActorState::frameRbp comment.
    void* frameRbp = nullptr;

#ifdef PHORM_ASAN_BUILD
    // Caller's stack range, captured at first entry into the coroutine
    // fiber. Passed back as the destination range on every coro→caller
    // switch so ASan's per-thread stack tracking restores the caller's
    // real stack instead of being clobbered to NULL/0.
    PeerStack callerPeer = { nullptr, 0 };
#endif

    // Stack memory.
    // JIT mode: stackBase from VirtualAlloc, stackTop = stackBase + guard + size.
    // Interpreter mode: stackBase/stackTop point into interpState's CallStack buffer.
    uint8_t* stackBase;
    uint8_t* stackTop;
    size_t stackSize;

    // Interpreter-mode state (opaque to runtime, managed by interpreter_runtime.cpp).
    // Null in JIT mode. Contains the interpreter handle, CallStack, saved pc/instrIndex,
    // saved caller state, etc.
    void* interpState = nullptr;

    // Common state
    int64_t yieldedValue;
    int64_t sentValue;
    bool hasSentValue;
    // How to drop a pending message nobody received (destroy, or a rejected second
    // send): the message type's destructor funcId (0 = nothing to drop), and whether
    // sentValue is a heap CELL (a message over 8 bytes) that is freed after it.
    int64_t sentDropFn;
    bool sentBoxed;
    int64_t environmentPtr;         // captures (literal) or parameters (function)
    // funcId of the env-drop helper that destroys the env's owning slots, or 0 when
    // it has none. Run by phorm_coro_destroy through phorm_run_env_drop, the routine
    // closure destroy uses.
    int64_t envDropFn;

    // Set by phorm_coro_entry when the body throws a C++ exception: EH
    // completes on the coro fiber (catch), then resume rethrows on the
    // caller fiber so an enclosing actor entry catch can stamp
    // ExitReason without abandoning an in-flight throw via VEH.
    std::exception_ptr pendingException;
};

// Default coroutine stack size (both modes)
static constexpr size_t CORO_STACK_SIZE = 64 * 1024;  // 64KB

// ============================================================================
// Coroutine Runtime API (extern "C" for JIT callability)
// ============================================================================

#ifdef __cplusplus
extern "C" {
#endif

// Create a new coroutine. Returns handle ID.
// funcPtr: body function (Function* for interpreter, native code for JIT)
// envPtr: environment pointer for captures or parameters (0 if none)
// envDropFn: funcId of its env-drop helper (0 if it has no owning slot)
// interp: Interpreter* (non-null = interpreter mode, null = JIT mode)
int64_t  phorm_coro_create(void* funcPtr, void* envPtr, int64_t envDropFn, void* interp);

// Resume a coroutine. Writes ExecutableResult<T> to resultPtr. The JIT's entry: native code
// resumes a JIT coroutine, which needs no resumer context.
void     phorm_coro_resume(int64_t id, uint8_t* resultPtr,
                            int64_t payloadOffset, int64_t payloadSize);
// The same for an interpreter resumer, which passes the interpreter context it runs on: an
// interpreter coroutine's body runs on its resumer's context -- the main thread's, an actor
// worker's, init's -- never a fixed one. Null only from native code.
void     phorm_coro_resume_on(void* resumerContext, int64_t id, uint8_t* resultPtr,
                               int64_t payloadOffset, int64_t payloadSize);
// A resume in an actor body, with the set-suspend bracket drop elaboration would put around it
// folded in (one call, not three): the body's suspend id is `suspendIds`' low half during the
// resume and its high half after, at frame base `frame`.
void     phorm_coro_resume_marked(int64_t id, uint8_t* resultPtr, int64_t payloadOffset,
                                   int64_t payloadSize, int64_t suspendIds, void* frame);
// The same for an interpreter resumer (phorm_coro_resume_on's context).
void     phorm_coro_resume_marked_on(void* resumerContext, int64_t id, uint8_t* resultPtr,
                                      int64_t payloadOffset, int64_t payloadSize, int64_t suspendIds,
                                      void* frame);

// Yield a value from inside a coroutine body.
void     phorm_coro_yield(int64_t value);

// Query coroutine status (returns ExecutableStatus as int).
int      phorm_coro_status(int64_t id);

// Send a value to a coroutine (bidirectional communication).
// value: the message word (bytes, or a heap cell's address when boxed != 0).
// dropFn: the message type's destructor funcId, 0 when it owns nothing.
void     phorm_coro_send(int64_t id, int64_t value, int64_t dropFn, int64_t boxed);

// Receive a sent value inside a coroutine body.
int64_t  phorm_coro_recv();

// Record the suspend point the body is parked at. Drop-elab inserts
// a CALL to this immediately before every CORO_YIELD so phorm_coro_
// destroy can invoke the body's frame destructor for the correct
// per-suspend live-slot set. Counterpart to phorm_actor_set_suspend.
void     phorm_coro_set_suspend(int32_t suspendId, void* rbp);

// Destroy a coroutine and free its stack. Takes T* (pointer to slot holding ID).
void     phorm_coro_destroy(int64_t selfAddr);

#ifdef __cplusplus
}
#endif

// ============================================================================
// Coroutine Runtime — Internal management
// ============================================================================

// Call phorm_context_switch_init() (context_switch.h) after the JIT is
// initialised.

// Look up a coroutine by handle ID. Returns nullptr if not found.
// Thread-safe (acquires internal mutex).
CoroutineContext* phorm_coro_lookup(int64_t id);

// Invoke the coroutine body's per-suspend frame destructor for whatever
// suspend point it is parked at (no-op if never suspended / no dtor). The
// coroutine analogue of phorm_actor_invoke_frame_dtor: called by fiber_seh's
// coro_fault_return so a JIT coroutine abandoned via Mechanism B still runs
// its Phorm RAII cleanup on the way out.
void phorm_coro_invoke_frame_dtor(CoroutineContext* ctx);

// Free all coroutine stacks and reset the registry. Call at shutdown.
void phorm_coro_cleanup();

// Thread-local pointer to currently executing coroutine.
// Used by phorm_coro_yield (both modes) to find its own context.
extern thread_local CoroutineContext* g_currentCoro;

// g_currentCoro read or written through a call, on the thread executing it. Code that has switched
// fibers since it last touched the variable uses these: inside an actor it may now run on another
// worker, and a direct access can go through the earlier thread's TLS block (noinline.h).
PHORM_NOINLINE CoroutineContext* currentCoroNow();
PHORM_NOINLINE void setCurrentCoroNow(CoroutineContext* ctx);
