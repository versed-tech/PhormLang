#include <transphorm/interpreter_runtime.h>

#include <platphorm/actor_runtime.h>
#include <platphorm/context_switch.h>
#include <platphorm/coroutine_runtime.h>
#include <platphorm/phorm_trace.h>          // getCurrentThreadId (actor-debug's resume line)
#include <platphorm/runtime_callbacks.h>

#include <transphorm/interpreter.h>
#include <transphorm/ir_access.h>        // InstrAccess: a preemption check and its payload
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>         // kActorDebug

#include <cstdio>
#include <stdexcept>
#include <string>

// ============================================================================
// Interpreter Context Save/Restore
// ============================================================================

// The GPRs into the SwitchContext (its rsp is the runtime's), the vector and opmask registers
// whole into `vec`.
static_assert(sizeof(InterpVecSave::reg) == sizeof(CPUState::vec), "the interpreter's whole vector register file");
static_assert(sizeof(InterpVecSave::k) == sizeof(CPUState::k), "the interpreter's whole opmask register file");
void interpSaveContext(SwitchContext* dst, InterpVecSave* vec, ExecutionContext& ctx) {
    int64_t* gprFields = &dst->rax;
    for (int i = 0; i < 16; ++i) {
        gprFields[i] = ctx.cpu.gpr[i];
    }
    std::memcpy(vec->reg, ctx.cpu.vec, sizeof(ctx.cpu.vec));
    std::memcpy(vec->k, ctx.cpu.k, sizeof(ctx.cpu.k));
}

void interpRestoreContext(const SwitchContext* src, const InterpVecSave* vec, ExecutionContext& ctx) {
    const int64_t* gprFields = &src->rax;
    for (int i = 0; i < 16; ++i) {
        ctx.cpu.gpr[i] = gprFields[i];
    }
    std::memcpy(ctx.cpu.vec, vec->reg, sizeof(ctx.cpu.vec));
    std::memcpy(ctx.cpu.k, vec->k, sizeof(ctx.cpu.k));
}

// ============================================================================
// Coroutine Interpreter Callbacks
// ============================================================================

void interpCoroContextSwitch(CoroutineContext* coro, ExecutionContext& ctx, bool saving) {
    auto* is = static_cast<InterpCoroutineState*>(coro->interpState);
    if (saving) {
        interpSaveContext(&coro->coroCtx, &is->coroVec, ctx);
        is->pc = ctx.pc;
        is->instrIndex = ctx.instrIndex;
        is->currentFunction = ctx.currentFunction;
        is->callChain = std::move(ctx.callChain);

        interpRestoreContext(&coro->callerCtx, &is->callerVec, ctx);
        ctx.pc = is->callerPc;
        ctx.instrIndex = is->callerInstrIndex;
        ctx.currentFunction = is->callerCurrentFunction;
        ctx.callChain = std::move(is->callerCallChain);

        ctx.callStack.stackEnd_ = is->callerStackEnd;
        ctx.callStack.stackTop_ = is->callerStackTop;
    } else {
        interpSaveContext(&coro->callerCtx, &is->callerVec, ctx);
        is->callerPc = ctx.pc;
        is->callerInstrIndex = ctx.instrIndex;
        is->callerCurrentFunction = ctx.currentFunction;
        is->callerCallChain = std::move(ctx.callChain);

        is->callerStackEnd = ctx.callStack.stackEnd_;
        is->callerStackTop = ctx.callStack.stackTop_;
        ctx.callStack.stackEnd_ = is->stack->stackEnd_;
        ctx.callStack.stackTop_ = is->stack->stackTop_;

        interpRestoreContext(&coro->coroCtx, &is->coroVec, ctx);
        ctx.pc = is->pc;
        ctx.instrIndex = is->instrIndex;
        ctx.currentFunction = is->currentFunction;
        ctx.callChain = std::move(is->callChain);
    }
}

// The body runs on its RESUMER's context, whose state the switch saves into the coroutine and
// restores on yield. Never mainCtx_: a resumer on an actor's worker thread runs a thread_local
// context, and running the body on mainCtx_ would switch the MAIN thread's live context to it.
static void interpCoroResume(InterpreterHandle /*interpHandle*/, void* resumerContext, CoroutineContext* ctx,
                              int64_t /*sendValue*/, bool /*hasSend*/) {
    auto* is = static_cast<InterpCoroutineState*>(ctx->interpState);
    Interpreter* interp = is->interp;
    ExecutionContext& execCtx = *static_cast<ExecutionContext*>(resumerContext);
    // actor-debug: which context the resuming thread runs, against the main one.
    static const bool trace = kActorDebug.asBool();
    if (trace)
        std::fprintf(stderr, "[CORO-RESUME] thread=%lu on-ctx=%p main-ctx=%p first=%d fn=%s\n",
                     getCurrentThreadId(), (void*)&execCtx, (void*)&interp->getMainContext(),
                     (int)(ctx->status == ExecutableStatus::Running && is->pc == nullptr),
                     ctx->funcPtr ? static_cast<Function*>(ctx->funcPtr)->name.c_str() : "?");

    if (ctx->status == ExecutableStatus::Running && is->pc == nullptr) {
        // First resume: initialize coroutine's virtual execution state
        Function* func = static_cast<Function*>(ctx->funcPtr);

        ctx->coroCtx.rsp -= 8;
        *reinterpret_cast<ReturnPoint**>(ctx->coroCtx.rsp) = nullptr;

        std::vector<int64_t>* args = &ctx->arguments;
        std::vector<int64_t> envArgs;
        if (ctx->environmentPtr != 0 && ctx->arguments.empty()) {
            envArgs.push_back(ctx->environmentPtr);
            args = &envArgs;
        }

        is->pc = func->entryBlock;
        is->instrIndex = 0;
        is->currentFunction = func;

        interpCoroContextSwitch(ctx, execCtx, false);

        size_t numArgs = args->size();
        size_t numRegArgs = std::min(numArgs, x64::NUM_PARAM_REGS);
        for (size_t i = 0; i < numRegArgs; ++i) {
            execCtx.cpu.gpr[x64::PARAM_REG[i]] = (*args)[i];
        }
    } else {
        interpCoroContextSwitch(ctx, execCtx, false);
        interpFlagsAfterPreemptedCheck(execCtx);
    }

    // Resumed by an interpreted actor, the body is that actor's code: its checks charge the actor,
    // and a spent budget saves it where it stands, as a yield saves it but with no value (still
    // Running, so the resume reads no result), for the resumer to run its resume again once the
    // actor is switched back in (InterpActorState::coroPreempted). A kill lands there too. Only when
    // every resumer up to the actor loop can run its resume again: resumed inside a plain nested run
    // (a runtime -> Phorm callback, a frame destructor), it runs to its yield as it always did.
    ActorState* const actor = g_currentActorState && g_currentActorState->interpState && !interpInPlainNestedRun()
                                  ? g_currentActorState
                                  : nullptr;
    auto* const actorInterp = actor ? static_cast<InterpActorState*>(actor->interpState) : nullptr;
    auto savePreempted = [&] {
        actorInterp->coroPreempted = true;
        interpCoroContextSwitch(ctx, execCtx, true);
    };

    while (execCtx.pc != nullptr) {
        if (execCtx.instrIndex >= execCtx.pc->instructions.size()) {
            if (!execCtx.pc->successors.empty()) {
                interp->jumpToBlock(execCtx, execCtx.pc->successors[0]);
            } else {
                ctx->status = ExecutableStatus::Dead;
                interpCoroContextSwitch(ctx, execCtx, true);
                break;
            }
            continue;
        }

        Instruction& instr = execCtx.pc->instructions[execCtx.instrIndex++];

        if (actor && InstrAccess::isPreemptCheck(instr)) {
            // A check folding an actor body's set-suspend bracket is an actor body's, never a
            // coroutine's (Ssa::InlineCharge folds only there).
            if (instr.op == OpRegistry::PREEMPT_CHECK && InstrAccess::preemptCheckSuspendId(instr) >= 0)
                throw std::logic_error("interpCoroResume: a preemption check with an actor suspend id in '" +
                                       std::string(execCtx.currentFunction->name.c_str()) + "'");
            // Killed: no preemption; the check's unwind edge reads the frame slot this sets.
            if (actorKilledNow(actor)) {
                interpSetPreemptCheckFlags(execCtx.cpu);
                continue;
            }
            interpSetPreemptCheckFlags(execCtx.cpu);
            if (interpActorPreemptDue(*actor, interpPreemptCheckCost(execCtx, instr))) {
                savePreempted();
                break;
            }
            continue;
        }

        // A parking call (I/O, actor_sleep_ms, wait_for_actor) parks the actor, as in its own code:
        // the coroutine is saved at the call, as at a spent check, which runs again once the actor
        // is woken and its resumers run their resumes again.
        if (actor && instr.op == OpRegistry::CALL) {
            const ActorInterceptOutcome parked = interpActorParkingCall(*interp, *actor, execCtx, instr);
            if (parked == ActorInterceptOutcome::Continue) continue;
            if (parked == ActorInterceptOutcome::SwitchOut) {
                savePreempted();
                break;
            }
        }

        if (instr.op == OpRegistry::CORO_YIELD) {
            ctx->yieldedValue = execCtx.cpu.gpr[hwIndex(instr.rs1)];
            ctx->status = ExecutableStatus::Suspended;
            interpCoroContextSwitch(ctx, execCtx, true);
            break;
        }

        try {
            interp->executeInstr(execCtx, instr);
        } catch (...) {
            ctx->status = ExecutableStatus::Dead;
            interpCoroContextSwitch(ctx, execCtx, true);
            throw;
        }

        // A coroutine this one resumed was preempted: this one runs that resume again too.
        if (actorInterp && actorInterp->coroPreempted) {
            execCtx.instrIndex--;
            interpCoroContextSwitch(ctx, execCtx, true);
            break;
        }

        if (execCtx.pc == nullptr) {
            ctx->status = ExecutableStatus::Dead;
            interpCoroContextSwitch(ctx, execCtx, true);
            break;
        }
    }
}

// ============================================================================
// Actor Interpreter Callbacks
// ============================================================================

void interpActorContextSwitch(ActorState& state,
                              ExecutionContext& ctx, bool saving) {
    auto* ia = static_cast<InterpActorState*>(state.interpState);
    if (saving) {
        actorSwitchOutCheck(&state, "interpreter switch-out");
        interpSaveContext(&state.actorCtx, &ia->actorVec, ctx);
        ia->pc = ctx.pc;
        ia->instrIndex = ctx.instrIndex;
        ia->currentFunction = ctx.currentFunction;
        ia->callChain = std::move(ctx.callChain);

        interpRestoreContext(&state.workerCtx, &ia->workerVec, ctx);
        ctx.pc = ia->workerPc;
        ctx.instrIndex = ia->workerInstrIndex;
        ctx.currentFunction = ia->workerCurrentFunction;
        ctx.callChain = std::move(ia->workerCallChain);

        ctx.callStack.stackEnd_ = ia->workerStackEnd;
        ctx.callStack.stackTop_ = ia->workerStackTop;
    } else {
        interpSaveContext(&state.workerCtx, &ia->workerVec, ctx);
        ia->workerPc = ctx.pc;
        ia->workerInstrIndex = ctx.instrIndex;
        ia->workerCurrentFunction = ctx.currentFunction;
        ia->workerCallChain = std::move(ctx.callChain);

        ia->workerStackEnd = ctx.callStack.stackEnd_;
        ia->workerStackTop = ctx.callStack.stackTop_;
        ctx.callStack.stackEnd_ = ia->stack->stackEnd_;
        ctx.callStack.stackTop_ = ia->stack->stackTop_;

        interpRestoreContext(&state.actorCtx, &ia->actorVec, ctx);
        ctx.pc = ia->pc;
        ctx.instrIndex = ia->instrIndex;
        ctx.currentFunction = ia->currentFunction;
        ctx.callChain = std::move(ia->callChain);
    }
}

static void interpActorRun(InterpreterHandle /*interpHandle*/, void* runtimeActorPtr,
                            ActorState& state) {
    auto* ia = static_cast<InterpActorState*>(state.interpState);
    auto* runtimeActor = static_cast<RuntimeActor*>(runtimeActorPtr);
    ia->interp->runActorFromRuntime(*runtimeActor, state);
}


// ============================================================================
// Init/Destroy callbacks
// ============================================================================

static void interpCoroInit(InterpreterHandle interpHandle, CoroutineContext* ctx, size_t stackSize) {
    auto* is = new InterpCoroutineState();
    is->interp = static_cast<Interpreter*>(interpHandle);
    is->stack = std::make_unique<CallStack>(stackSize);
    ctx->interpState = is;
    ctx->stackBase = reinterpret_cast<uint8_t*>(is->stack->stackEnd_);
    ctx->stackTop = reinterpret_cast<uint8_t*>(is->stack->stackTop_);
    ctx->coroCtx.rsp = is->stack->initialRSP();
}

// [dtor-own-ctx] A worker thread reclaiming a dead actor/coroutine must run the
// body's __frame_dtor on ITS OWN ExecutionContext, never the shared mainCtx_
// (which callFunctionSync targets) -- otherwise it races the main thread on
// mainCtx_'s RSP / stack buffer / pc / returnValue (save-restore at
// callFunctionOnContext), corrupting main's return point: exit-0 (main's
// returnValue stomped), garbage exit, or an AV in doReturn. The frame_dtor reads
// the dead frame through its framePtr argument, so any stack works. Mirrors the
// JIT bridge's thread-local t_bridgeCtx (jit_compiler.cpp).
static void runFrameDtor(Interpreter* interp, Function* dtorFn,
                         int64_t suspendId, int64_t frameRbp) {
    static thread_local std::unique_ptr<ExecutionContext> t;
    if (!t) { t = std::make_unique<ExecutionContext>(); t->initializeStack(); }
    interp->callFunctionOnContext(*t, dtorFn, { suspendId, frameRbp });
}

static void interpCoroDestroy(CoroutineContext* ctx) {
    auto* is = static_cast<InterpCoroutineState*>(ctx->interpState);
    // Interp counterpart of phorm_coro_destroy's JIT frame-dtor call: a coroutine
    // destroyed while parked at a yield must run its body's __frame_dtor for that
    // suspend id so owning locals held across the yield (a LockGuard, or a heap
    // string / Array / closure) are destroyed instead of leaked/stranded. Mirrors
    // interpActorDestroy — the JIT path dispatches the compiled __frame_dtor; here
    // we interpret the same IR function by name with the captured frameRbp.
    if (is && is->interp && ctx->currentSuspendId >= 0 && ctx->frameRbp && ctx->funcPtr) {
        Function* body = static_cast<Function*>(ctx->funcPtr);
        Function* dtorFn = frameDtorOf(*body, is->interp->getProgram().callables);
        if (dtorFn) {
            runFrameDtor(is->interp, dtorFn,
                static_cast<int64_t>(ctx->currentSuspendId),
                static_cast<int64_t>(reinterpret_cast<uintptr_t>(ctx->frameRbp)));
        }
        ctx->currentSuspendId = -1;
        ctx->frameRbp = nullptr;
    }
    if (ctx->interpState) {
        delete static_cast<InterpCoroutineState*>(ctx->interpState);
        ctx->interpState = nullptr;
    }
}

static void interpActorInit(InterpreterHandle interpHandle, ActorState& state, size_t stackSize) {
    auto* ia = new InterpActorState();
    ia->interp = static_cast<Interpreter*>(interpHandle);
    ia->stack = std::make_unique<CallStack>(stackSize);
    state.interpState = ia;
    state.stackBase = reinterpret_cast<uint8_t*>(ia->stack->stackEnd_);
    state.stackTop = reinterpret_cast<uint8_t*>(ia->stack->stackTop_);
    state.actorCtx.rsp = ia->stack->initialRSP();
}

static void interpActorDestroy(ActorState& state) {
    auto* ia = static_cast<InterpActorState*>(state.interpState);
    // Interp counterpart of phorm_actor_invoke_frame_dtor: if the actor died while
    // parked at a suspend point, run the body's __frame_dtor for that suspend id so
    // owning locals held across the suspend (a LockGuard, or a heap string / Array /
    // closure) are destroyed instead of stranded/leaked. The JIT death path calls
    // the compiled __frame_dtor via the dispatch table; the interpreter has no such
    // table, so it interprets the SAME synthesized IR function by name. frameRbp is
    // the interp frame base captured by __actor_set_suspend, and __frame_dtor
    // addresses its live slots through the framePtr argument — the identical contract
    // to the JIT path, so it inherits the same frameless correctness.
    if (ia && ia->interp && state.currentSuspendId >= 0 && state.frameRbp && state.function) {
        Function* body = static_cast<Function*>(state.function);
        Function* dtorFn = frameDtorOf(*body, ia->interp->getProgram().callables);
        if (dtorFn) {
            runFrameDtor(ia->interp, dtorFn,
                static_cast<int64_t>(state.currentSuspendId),
                static_cast<int64_t>(reinterpret_cast<uintptr_t>(state.frameRbp)));
        }
        state.currentSuspendId = -1;
        state.frameRbp = nullptr;
    }
    if (state.interpState) {
        delete static_cast<InterpActorState*>(state.interpState);
        state.interpState = nullptr;
    }
}

// The thread body, closure env drop/copy, TLS teardown and monitor thunk need no
// interpreter fallback here: a JIT-off run publishes the dispatch table as
// trampolines into the interpreter, so a native -> Phorm call always has an entry.

// ============================================================================
// Create callbacks struct
// ============================================================================

RuntimeCallbacks createInterpreterCallbacks() {
    RuntimeCallbacks cb = {};
    cb.coroInitInterp = interpCoroInit;
    cb.coroDestroyInterp = interpCoroDestroy;
    cb.coroResume = interpCoroResume;
    cb.actorInitInterp = interpActorInit;
    cb.actorDestroyInterp = interpActorDestroy;
    cb.actorRun = interpActorRun;
    return cb;
}
