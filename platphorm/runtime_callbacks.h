#pragma once

// ============================================================================
// Runtime Callbacks — Interface between pure runtime and interpreter
// ============================================================================
//
// The runtime (coroutines, actors) uses these callbacks to invoke interpreter-
// specific operations without depending on interpreter headers. In JIT/AOT
// mode the callbacks are null and never called.

#include <cstdint>
#include <cstddef>   // size_t (in the callback signatures below)

// Forward declarations (runtime types only)
struct CoroutineContext;

struct ActorState;

// Opaque handle — runtime doesn't know what's behind it
using InterpreterHandle = void*;

struct RuntimeCallbacks {
    // Coroutine: initialize interpreter-mode state (allocate InterpCoroutineState + CallStack).
    // Sets ctx->interpState, ctx->stackBase, ctx->stackTop, ctx->coroCtx.rsp.
    void (*coroInitInterp)(InterpreterHandle interp, CoroutineContext* ctx, size_t stackSize);

    // Coroutine: destroy interpreter-mode state (free InterpCoroutineState).
    void (*coroDestroyInterp)(CoroutineContext* ctx);

    // Coroutine: resume a coroutine in interpreter mode.
    // Called instead of native context switch when interpState != null. `resumerContext` is the
    // interpreter context the resumer runs on (phorm_coro_resume_on): the body runs on it, the
    // resumer's state saved into the coroutine meanwhile. Never null.
    void (*coroResume)(InterpreterHandle interp, void* resumerContext, CoroutineContext* ctx,
                       int64_t sendValue, bool hasSend);

    // Actor: initialize interpreter-mode state (allocate InterpActorState + CallStack).
    void (*actorInitInterp)(InterpreterHandle interp, ActorState& state, size_t stackSize);

    // Actor: destroy interpreter-mode state (free InterpActorState).
    void (*actorDestroyInterp)(ActorState& state);

    // Actor: run actor body in interpreter mode.
    // runtimeActor is passed as void* to avoid depending on ActorRuntime internals.
    void (*actorRun)(InterpreterHandle interp, void* runtimeActor, ActorState& state);

    // No interpreter fallbacks for sites that dispatch a funcId at runtime --
    // a spawned thread body, a closure env drop/copy, a module's TLS teardown,
    // an actor monitor thunk. A JIT-off run publishes a table of trampolines
    // into the interpreter, so every one of those sites resolves through
    // `phorm_jit_dispatch_entry` in both engines and an unresolved entry is a
    // broken invariant rather than a second path.
};

// Set the global runtime callbacks. Called by the interpreter at startup.
// For AOT/JIT-only mode, this is never called (callbacks remain null).
void setRuntimeCallbacks(const RuntimeCallbacks* callbacks);

// Get the global runtime callbacks (may be null in AOT mode).
const RuntimeCallbacks* getRuntimeCallbacks();
