#pragma once

// ============================================================================
// Interpreter Runtime — Interpreter-specific wrappers for coroutine/actor runtime
// ============================================================================
//
// This file bridges the pure runtime (coroutine_runtime, actor_runtime) with
// the interpreter. It implements the RuntimeCallbacks interface so the runtime
// can invoke interpreter operations without depending on interpreter headers.
//
// For AOT compilation, this file is NOT included in the runtime static library.

#include <platphorm/runtime_callbacks.h>

#include <transphorm/execution_context.h>

#include <memory>

// Forward declarations (interpreter types)
class Interpreter;
struct BasicBlock;
struct Function;
struct Instruction;

// ============================================================================
// Interpreter-mode coroutine state (opaque to the pure runtime)
// ============================================================================

// An interpreted context's vector and opmask registers, all 32 vectors at their full 64 bytes:
// SwitchContext's xmm slots are the native stub's 16 bytes each, which hold a fraction of the
// interpreter's register file (a copy into them would keep xmm0-7 and drop the rest, where a value
// live across a yield or a preemption can live).
struct InterpVecSave {
    alignas(64) VectorReg reg[32] = {};
    uint64_t k[8] = {};
};

struct InterpCoroutineState {
    Interpreter* interp = nullptr;
    std::unique_ptr<CallStack> stack;
    InterpVecSave coroVec;
    InterpVecSave callerVec;
    BasicBlock* pc = nullptr;
    size_t instrIndex = 0;
    Function* currentFunction = nullptr;
    BasicBlock* callerPc = nullptr;
    size_t callerInstrIndex = 0;
    Function* callerCurrentFunction = nullptr;
    char* callerStackEnd = nullptr;
    char* callerStackTop = nullptr;
    // Each side's interpreted calls (ExecutionContext::callChain), switched with the rest.
    std::vector<const ReturnPoint*> callChain;
    std::vector<const ReturnPoint*> callerCallChain;
};

// ============================================================================
// Interpreter-mode actor state (opaque to the pure runtime)
// ============================================================================

struct InterpActorState {
    Interpreter* interp = nullptr;
    std::unique_ptr<CallStack> stack;
    InterpVecSave actorVec;
    InterpVecSave workerVec;
    BasicBlock* pc = nullptr;
    size_t instrIndex = 0;
    Function* currentFunction = nullptr;
    BasicBlock* workerPc = nullptr;
    size_t workerInstrIndex = 0;
    Function* workerCurrentFunction = nullptr;
    char* workerStackEnd = nullptr;
    char* workerStackTop = nullptr;
    // Each side's interpreted calls (ExecutionContext::callChain), switched with the rest.
    std::vector<const ReturnPoint*> callChain;
    std::vector<const ReturnPoint*> workerCallChain;
    // A PREEMPT_CHECK carrying a suspend id preempted here: the resume clears the id at this
    // frame base, as the set-suspend bracket it folded did after the check (actorBeginRun).
    bool clearSuspendOnResume = false;
    void* suspendFrame = nullptr;
    // A coroutine this actor resumed (directly or through coroutines it resumed) was preempted
    // inside its body and saved there: each resumer up the chain re-runs its resume CALL, the
    // actor's after switching out (interpCoroResume, runActorFromRuntime).
    bool coroPreempted = false;
};

// Charges an interpreted actor's preemption check `cost` against the worker's budget slot; true
// when the actor must switch out now, its reschedule set (interpreter_actors.cpp).
bool interpActorPreemptDue(ActorState& state, int64_t cost);
// Whether a plain nested interpreter run (Interpreter::callFunctionRegisterArgs: a runtime -> Phorm
// callback, a frame destructor) is executing on this thread (interpreter.cpp).
bool interpInPlainNestedRun();
// What a preemption check charges: the PREEMPT_CHECK op's immediate, or the CALL form's argument.
int64_t interpPreemptCheckCost(const ExecutionContext& ctx, const Instruction& check);
// The flags a preemption check leaves, read by its kill edge's JNE: NE only when this thread's frame
// slot says the actor was killed (actor-kill-unwind; interpreter_actors.cpp).
struct CPUState;
void interpSetPreemptCheckFlags(CPUState& cpu);
// A context switch keeps no flags: resumed just past a preemption check (preempted there), the
// check's flags are set again for its kill edge's JNE (interpreter_actors.cpp).
void interpFlagsAfterPreemptedCheck(ExecutionContext& ctx);

// Interpreter-mode context switch for actors.
// Used by Interpreter::runActorFromRuntime() in interpreter_actors.cpp.
struct ExecutionContext;
void interpActorContextSwitch(ActorState& state, ExecutionContext& ctx, bool saving);

// What a run loop does with a CALL after an interpreted actor's intercepts looked at it: not
// theirs; done (its result delivered, run on); the actor switched out (Return); or the actor is to
// switch out (SwitchOut) -- parked, the CALL rewound to run again when it is woken.
enum class ActorInterceptOutcome { NotHandled, Continue, Return, SwitchOut };
// The parking calls (I/O, actor_sleep_ms, wait_for_actor) of an interpreted actor -- in its own
// code, or in a coroutine it resumed (interpCoroResume) -- as one step: Continue, SwitchOut or
// NotHandled (interpreter_actors.cpp).
ActorInterceptOutcome interpActorParkingCall(Interpreter& interp, ActorState& state, ExecutionContext& ctx,
                                             const Instruction& instr);

// Interpreter-mode context switch for coroutines.
// Used by Interpreter::executeInstr() for CORO_YIELD in interpreter mode.
struct CoroutineContext;
void interpCoroContextSwitch(CoroutineContext* coro, ExecutionContext& ctx, bool saving);

// Create the RuntimeCallbacks struct with interpreter-specific implementations.
// Called by the interpreter at startup to wire up the callbacks.
RuntimeCallbacks createInterpreterCallbacks();
