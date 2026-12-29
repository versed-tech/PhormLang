#include <platphorm/actor_runtime.h>
#include <platphorm/context_switch.h>
#include <platphorm/race_perturb.h>  // racePerturbYield: the receive window (perturb builds)
#include <platphorm/runtime_helpers.h>  // phorm_free
#include <platphorm/runtime_io.h>
#include <platphorm/steady_ms.h>   // steadyNowMs: an actor_sleep_ms deadline
#include <platphorm/tls_runtime.h>  // the preemption slots: the budget the check charges

#include <transphorm/callable_registry.h>
#include <transphorm/crash_diagnostics.h>  // InterpCtxScope: an actor fault reports its Phorm frame
#include <transphorm/interp_flags.h>   // setLogicFlags: the flags a check leaves its kill edge
#include <transphorm/interpreter.h>
#include <transphorm/interpreter_runtime.h>
#include <transphorm/ir_access.h>   // InstrAccess: the PREEMPT_CHECK payload
#include <transphorm/ir_core.h>     // Function: a check's frame base
#include <transphorm/ir_instruction.h>
#include <transphorm/irgen.h>  // g_dump_trace
#include <transphorm/op_registry.h>
#include <transphorm/type_registry.h>

#include <cstdio>
#include <cstring>
#include <chrono>
#include <utility>   // std::pair: the I/O intrinsics' table

// Portable monotonic timer for actor trace timing. std::chrono::steady_clock is
// backed by QueryPerformanceCounter on MSVC and clock_gettime(CLOCK_MONOTONIC)
// on POSIX, so this needs no platform split: perfNow() is nanoseconds, the
// "frequency" is ticks-per-second = 1e9.
// [[maybe_unused]]: the only call sites are under #ifdef PHORM_ACTOR_TRACE_INSTR,
// so a normal (untraced) build compiles these but never calls them.
[[maybe_unused]] static int64_t perfNow() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

[[maybe_unused]] static int64_t perfFreq() { return 1000000000LL; }

[[maybe_unused]] static double perfUs(int64_t start, int64_t end) {
    return (double)(end - start) * 1000000.0 / (double)perfFreq();
}

// ============================================================================
// Actor Support -- Interpreter execution callback
// ============================================================================
//
// The actor lifecycle (spawn, send, receive, self, alive, destroy, shutdown)
// is managed by the extern "C" API in actor_runtime.cpp.
// The only piece that must stay on Interpreter is runActorFromRuntime(),
// because it needs executeInstr() to run the actor's IR.
//
// Uses context switching (same pattern as coroutines): each actor saves/restores
// its virtual CPU state on a per-worker-thread shared ExecutionContext. Each
// actor has its own CallStack (interpStack) for stack isolation.

// Thread-local execution context for actor worker threads.
// Each worker thread gets its own context so multiple workers can run
// actors concurrently without contention.
static thread_local std::unique_ptr<ExecutionContext> t_workerCtx;

static ExecutionContext& getWorkerContext() {
    if (!t_workerCtx) {
        t_workerCtx = std::make_unique<ExecutionContext>();
        t_workerCtx->initializeStack();
    }
    return *t_workerCtx;
}

// Write an intercepted I/O intrinsic's integer result into RAX at the width
// the CALL advertises. This intercept is a THIRD call-completion boundary,
// alongside Interpreter::callJitCode and op_registry's INTRINSIC dispatch
// arm, and like them it owes the interpreter a canonical value: a GPR is
// modelled as one int64 and compared at full width, but set32() alone
// zero-extends (x86 EAX-write semantics). Without the fixup a negative int32
// sentinel -- _actor_select_read's -1 (Message) / -2 (Timeout), io_read_tmo's
// -2 -- arrives as 0x00000000FFFFFFFF and every downstream 64-bit test of it
// is wrong. IRGen stamps instr.size + FLAG_SIGNED (stampCallReturnCanon) so
// the extension happens here instead of costing a MOVX after every call.
static inline void setInterceptResult(ExecutionContext& ctx,
                                      const Instruction& instr, int64_t value) {
    // The whole value (an accepted socket is 64-bit); canonicalized below to the CALL's width.
    ctx.cpu.gpr[x64::RAX].val = value;
    // RAX only: unlike the dispatch paths, the intercept never copied RAX
    // into instr.callResult, so that register still holds an unrelated live
    // value and must not be touched.
    Interpreter::canonicalizeNarrowValue(ctx.cpu.gpr[x64::RAX], instr);
}

// First run: initialize the actor's virtual execution state; later runs: restore it.
void actorBeginRun(ActorState& state, ExecutionContext& ctx) {
    if (state.firstRun) {
        // First run: initialize actor's virtual execution state
        state.firstRun = false;
        auto* ia = static_cast<InterpActorState*>(state.interpState);
        Function* func = static_cast<Function*>(state.function);

        // Reserve the caller's area above RSP (the shadow space a callee may home its
        // register parameters into), as a call would leave it.
        state.actorCtx.rsp -= static_cast<int64_t>(x64::STACK_PARAM_BASE);

        // Push sentinel return point onto the actor's virtual stack
        state.actorCtx.rsp -= 8;
        *reinterpret_cast<ReturnPoint**>(state.actorCtx.rsp) = nullptr;

        // Set up entry point in the actor's saved state
        ia->pc = func->entryBlock;
        ia->instrIndex = 0;
        ia->currentFunction = func;

        // Save worker state, restore actor state
        interpActorContextSwitch(state, ctx, false);

        // Do NOT call buildReturnPoints(ctx) here. Instruction::returnPoint is
        // a SHARED field on each Instruction, populated once by
        // buildReturnPoints(mainCtx_) at program start with stable pointers
        // into mainCtx_.returnPoints. The entries are pure IR metadata
        // (func, block, instrIdx, stackCleanup) -- ctx-independent, so every
        // thread reads the same correct values via the same shared pointer.
        // Rebuilding into this worker's own returnPoints vector would REPOINT
        // the shared field at this worker's heap region; any spawn_thread
        // executing the same CALL would then push a pointer into that region
        // onto its own stack, and on RET dereference it -- hitting heap-use-
        // after-free (or container-overflow under ASan) when this worker's
        // vector is destroyed or reallocated.

        // The body's one argument, its environment (genActorFunctionDecl binds the
        // declared parameters from it).
        ctx.cpu.gpr[x64::PARAM_REG[0]] = state.environmentPtr;
    } else {
        // Subsequent resume: restore actor state
        interpActorContextSwitch(state, ctx, false);
        interpFlagsAfterPreemptedCheck(ctx);
        auto* ia = static_cast<InterpActorState*>(state.interpState);
        if (ia->clearSuspendOnResume) {
            ia->clearSuspendOnResume = false;
            phorm_actor_set_suspend(-1, ia->suspendFrame);
        }
    }
}

// Mark the actor finished with a normal exit and switch back to the worker.
void actorFinishNormal(RuntimeActor& runtimeActor, ActorState& state, ExecutionContext& ctx) {
    state.completed = true;
    // A killed actor ends here too, once it has unwound (actor-kill-unwind).
    state.exitReason = state.killRequested.load(std::memory_order_acquire) ? ExitReason::Killed
                                                                           : ExitReason::Normal;
    runtimeActor.status.store(ActorStatus::Dead);
    interpActorContextSwitch(state, ctx, true);
}

// __actor_receive / __actor_receive_tmo.
ActorInterceptOutcome actorInterceptReceive(ActorRuntime* runtime, ActorState& state,
                                            ExecutionContext& ctx, const Instruction& instr,
                                            const CallableInfo* tgt,
                                            const CallableRegistry::Builtins& bi) {
    // API contract (the JIT's phorm_actor_receive / _tmo):
    //   __actor_receive()                   -> i64, the message word
    //   __actor_receive_tmo(word_out, timeout) -> bool; on true the
    //     word is written to *word_out, on false nothing is touched.
    bool isTmo = (tgt == bi.actor_receive_tmo);
    int64_t* wordOut = isTmo
        ? reinterpret_cast<int64_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val) : nullptr;
    int64_t timeoutMs = isTmo ? ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val : 0;
    auto& w = state.runtimeActor->wait;

    // Resume-side timeout check. Either processExpiredTimers
    // woke us with the Timer bit set, or the inline timeout==0
    // short-circuit pre-set it. Either way: bail with RAX=0
    // and don't touch *out_ptr. Clear WaitSet for next primitive.
    if (isTmo && runtime && runtime->receiveTimedOut(state.runtimeActor)) {
        w.reset();
        setInterceptResult(ctx, instr, 0);
        return ActorInterceptOutcome::Continue;
    }
    // Killed (actor-kill-unwind): no message, and the frame's unwind edge follows the call.
    if (actorKilledNow(&state)) {
        w.reset();
        setInterceptResult(ctx, instr, 0);
        return ActorInterceptOutcome::Continue;
    }

    Message message;
    bool gotMsg;
    if (isTmo) {
        gotMsg = runtime && runtime->tryReceiveOrSuspendWithTimeout(state.runtimeActor, message, timeoutMs);
    } else {
        gotMsg = runtime && runtime->tryReceiveOrSuspend(state.runtimeActor, message);
    }
    if (gotMsg) {
        ACTOR_DEBUG("Actor %p: received message (value=%lld)",
            (void*)state.runtimeActor, (long long)message.value);
        // Clear WaitSet (was set by tryReceiveOrSuspend* on
        // the empty-mailbox path; on the immediate-success
        // path it's still 0 from the previous clear).
        w.reset();
        if (isTmo) {
            *wordOut = message.value;
            setInterceptResult(ctx, instr, 1);
        } else {
            // The whole word: a heap cell's address does not fit set32.
            ctx.cpu.gpr[x64::RAX].val = message.value;
        }
        return ActorInterceptOutcome::Continue;
    }

    // tryReceiveOrSuspendWithTimeout returns false in two
    // states: the wait armed (deadline path; the worker parks the
    // actor after the switch), or timeout==0 pre-set the Timer bit.
    // Re-check so case 2 bails without context-switching.
    if (isTmo && runtime && runtime->receiveTimedOut(state.runtimeActor)) {
        w.reset();
        setInterceptResult(ctx, instr, 0);
        return ActorInterceptOutcome::Continue;
    }
    racePerturbYield();  // expose a send between arming the receive and the switch out
    ACTOR_DEBUG("Actor %p: blocking on receive (empty mailbox)", (void*)state.runtimeActor);
    ctx.instrIndex--;
    interpActorContextSwitch(state, ctx, true);
    return ActorInterceptOutcome::Return;
}

// check_preempt: charge the reduction cost and yield when the budget is spent. `cost` is the
// check's own: the CALL's argument register, or the PREEMPT_CHECK op's immediate.
bool interpActorPreemptDue(ActorState& state, int64_t cost) {
    RuntimeActor& runtimeActor = *state.runtimeActor;
    // The CHECK'S cost -- do not reinstate a literal here. This
    // intercept and the JIT's phorm_actor_preempt_slow are two
    // independent implementations of one accounting rule; leaving
    // this arm on a constant while the compiler varies the charge would
    // compile clean and diverge the engines silently. Both charge the worker's budget SLOT (tls_runtime.h),
    // where the scheduler put the actor's budget at switch-in, so an
    // interpreted actor and the JIT code it calls share one counter.
    const int64_t left = phorm_preempt_slot_read(PHORM_PREEMPT_BUDGET) - cost;
    phorm_preempt_slot_write(PHORM_PREEMPT_BUDGET, left);
    if (left <= 0) {
        state.preemptionCount++;
        ACTOR_DEBUG("Actor %p: PREEMPTION #%d", (void*)state.runtimeActor, state.preemptionCount);
        phorm_preempt_slot_write(PHORM_PREEMPT_BUDGET, actorReductionBudget());
        // The JIT's slow path's rule: nothing else to run keeps the worker.
        auto* live = static_cast<ActorRuntime*>(phorm_actor_runtime());
        if (live && live->keepsWorkerAfterSpentBudget(&runtimeActor)) return false;
        // The status stays Running: the worker reschedules the actor after the
        // switch has saved it (settleAfterRun's needsReschedule branch), as for
        // the JIT. Suspended here, before the switch, is a status a stalled wake
        // could claim and schedule while the actor is still being saved.
        state.needsReschedule = true;
        return true;
    }
    return false;
}

int64_t interpPreemptCheckCost(const ExecutionContext& ctx, const Instruction& check) {
    // No defensive default for the CALL form: the compiler always passes the argument, and a pmod
    // predating that cannot survive (the cache key includes the compiler binary hash).
    return check.op == OpRegistry::PREEMPT_CHECK ? InstrAccess::preemptCheckCost(check)
                                                 : static_cast<int32_t>(ctx.cpu.gpr[hwIndex(check.callArgs[0])]);
}

void interpSetPreemptCheckFlags(CPUState& cpu) {
    setLogicFlags(cpu, phorm_preempt_slot_read(PHORM_PREEMPT_FRAMES), 8);
}

void interpFlagsAfterPreemptedCheck(ExecutionContext& ctx) {
    if (ctx.pc && ctx.instrIndex > 0 && ctx.instrIndex <= ctx.pc->instructions.size() &&
        ctx.pc->instructions[ctx.instrIndex - 1].op == OpRegistry::PREEMPT_CHECK)
        interpSetPreemptCheckFlags(ctx.cpu);
}

ActorInterceptOutcome actorInterceptPreempt(ActorState& state, ExecutionContext& ctx, int64_t cost) {
    // Killed: no switch; the check's unwind edge reads the frame slot this sets.
    if (actorKilledNow(&state)) return ActorInterceptOutcome::Continue;
    if (!interpActorPreemptDue(state, cost)) return ActorInterceptOutcome::Continue;
    interpActorContextSwitch(state, ctx, true);
    return ActorInterceptOutcome::Return;
}

// A coroutine this actor resumed was preempted inside its body (interpCoroResume saved it there):
// the actor switches out with the resume CALL to run again, which continues the coroutine.
static bool switchOutForPreemptedCoroutine(ActorState& state, ExecutionContext& ctx) {
    auto* ia = static_cast<InterpActorState*>(state.interpState);
    if (!ia->coroPreempted) return false;
    ia->coroPreempted = false;
    ctx.instrIndex--;
    interpActorContextSwitch(state, ctx, true);
    return true;
}

// accept / io_read / io_read_tmo / io_write / connect / io_park_wait / io_select: one step of the
// call's I/O (actorIoStep, runtime_io.cpp, the JIT's own), its result delivered, or a switch out
// with the CALL re-executed once the actor is woken -- with the same registers, so the same
// request, which the step continues from the state it keeps in the actor.
ActorInterceptOutcome actorInterceptIo(RuntimeActor& runtimeActor, ActorState& state,
                                       ExecutionContext& ctx, const Instruction& instr,
                                       ActorIoCall call) {
    auto arg = [&](int i) { return ctx.cpu.gpr[hwIndex(instr.callArgs[i])].val; };
    ActorIoRequest req{};
    switch (call) {
        case ActorIoCall::Accept:
            req = actorIoRequest(call, arg(0), nullptr, 0, -1, nullptr, 0);
            break;
        case ActorIoCall::Read:
        case ActorIoCall::Write:
            req = actorIoRequest(call, arg(0), reinterpret_cast<void*>(arg(1)), static_cast<size_t>(arg(2)), -1,
                                 nullptr, 0);
            break;
        case ActorIoCall::ReadTmo:
        case ActorIoCall::Select:
            // A read_tmo with no deadline is a plain read, as phorm_io_read_tmo makes it.
            req = actorIoRequest(call == ActorIoCall::ReadTmo && arg(3) < 0 ? ActorIoCall::Read : call, arg(0),
                                 reinterpret_cast<void*>(arg(1)), static_cast<size_t>(arg(2)), arg(3), nullptr, 0);
            break;
        case ActorIoCall::Connect:
            req = actorIoRequest(call, -1, nullptr, 0, -1, reinterpret_cast<const char*>(arg(0)),
                                 static_cast<int>(arg(1)));
            break;
        case ActorIoCall::Park:
            req = actorIoRequest(call, arg(0), nullptr, 0, arg(1), nullptr, 0);
            break;
    }
    int64_t out = 0;
    ActorIoStepResult step;
    // Killed with the op out (actor-kill-unwind): no park. The Kill bit a wake would have
    // published is published here and the step withdraws the op, as the JIT's park loop does; a
    // withdraw that waits for the op's completion parks for it, Kill no longer enabled.
    while (true) {
        auto& w = runtimeActor.wait;
        if ((w.enabledMask & uint32_t(WaitSet::Bits::Kill)) && actorKilledNow(&state))
            w.readyMask.fetch_or(uint32_t(WaitSet::Bits::Kill), std::memory_order_acq_rel);
        step = actorIoStep(&runtimeActor, req, &out);
        if (step == ActorIoStepResult::Done) break;
        if (!(w.enabledMask & uint32_t(WaitSet::Bits::Kill)) || !actorKilledNow(&state)) break;
    }
    if (step == ActorIoStepResult::Done) {
        setInterceptResult(ctx, instr, out);
        return ActorInterceptOutcome::Continue;
    }
    ACTOR_DEBUG("Actor %p: I/O parked (%s)", (void*)state.runtimeActor, instr.funcName().c_str());
    ctx.instrIndex--;
    return ActorInterceptOutcome::SwitchOut;
}

static ActorInterceptOutcome actorInterceptParking(ActorState& state, ExecutionContext& ctx,
                                                   const Instruction& instr, const CallableRegistry::Builtins& bi) {
    const CallableInfo* tgt = instr.callTarget();
    auto* runtime = static_cast<ActorRuntime*>(phorm_actor_runtime());

    // actor_sleep_ms parks the actor on a timer, as the JIT's phorm_actor_sleep_ms does, rather than
    // block its worker: the CALL runs again at each resume, and a Timer already armed (the wait's
    // enabled bits) says it is the same sleep. A kill ends it.
    if (tgt == bi.actor_sleep && runtime) {
        RuntimeActor* a = state.runtimeActor;
        const int64_t ms = ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val;
        const bool armed = (a->wait.enabledMask & uint32_t(WaitSet::Bits::Timer)) != 0;
        if (ms <= 0 || (armed && runtime->receiveTimedOut(a)) || actorKilledNow(&state)) {
            a->wait.reset();
            return ActorInterceptOutcome::Continue;
        }
        if (!armed) runtime->armSleep(a, steadyNowMs() + ms);
        ctx.instrIndex--;
        return ActorInterceptOutcome::SwitchOut;
    }

    // wait_for_actor parks the actor on its target's end, as the JIT's does (actorDeathWaitStep),
    // rather than block its worker: the CALL runs again at each resume, and Death among the wait's
    // enabled bits says it is the same wait. A kill ends it as a timeout. A zero timeout is a poll,
    // left to the intrinsic.
    if (tgt == bi.actor_wait && runtime) {
        RuntimeActor* a = state.runtimeActor;
        const int64_t target = ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val;
        const int64_t ms = ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val;
        if (target == 0 || ms == 0) return ActorInterceptOutcome::NotHandled;
        const bool waiting = (a->wait.enabledMask & uint32_t(WaitSet::Bits::Death)) != 0;
        if (!waiting) {
            if (!actorDeathWaitBegin(&state, target)) {
                setInterceptResult(ctx, instr, 1);
                return ActorInterceptOutcome::Continue;
            }
            a->deathWaitDeadline = ms > 0 ? steadyNowMs() + ms : 0;
        }
        const DeathWaitStep step = actorDeathWaitStep(&state, target, a->deathWaitDeadline, !waiting);
        if (step == DeathWaitStep::Park) {
            ctx.instrIndex--;
            return ActorInterceptOutcome::SwitchOut;
        }
        actorDeathWaitEnd(&state, target);
        setInterceptResult(ctx, instr, step == DeathWaitStep::Ended ? 1 : 0);
        return ActorInterceptOutcome::Continue;
    }

    // The I/O calls, by their intrinsic: a closed set, so a table.
    const std::pair<const CallableInfo*, ActorIoCall> ioCalls[] = {
        {bi.accept, ActorIoCall::Accept},        {bi.io_read, ActorIoCall::Read},
        {bi.io_read_tmo, ActorIoCall::ReadTmo},  {bi.io_write, ActorIoCall::Write},
        {bi.connect, ActorIoCall::Connect},      {bi.io_park_wait, ActorIoCall::Park},
        {bi.actor_select_read, ActorIoCall::Select},
    };
    for (const auto& [intrinsic, call] : ioCalls) {
        if (tgt == intrinsic) return actorInterceptIo(*state.runtimeActor, state, ctx, instr, call);
    }

    return ActorInterceptOutcome::NotHandled;
}

ActorInterceptOutcome interpActorParkingCall(Interpreter& interp, ActorState& state, ExecutionContext& ctx,
                                             const Instruction& instr) {
    return actorInterceptParking(state, ctx, instr, interp.getProgram().callables.builtins());
}

// Intercept actor-specific CALL intrinsics (receive, preempt, then the parking calls).
// Identity-compare against builtins_ pointers -- no name lookups.
static ActorInterceptOutcome actorInterceptCall(ActorRuntime* runtime, ActorState& state, ExecutionContext& ctx,
                                                const Instruction& instr, const CallableRegistry::Builtins& bi) {
    const CallableInfo* tgt = instr.callTarget();
    if (tgt == bi.actor_receive || tgt == bi.actor_receive_tmo) {
        return actorInterceptReceive(runtime, state, ctx, instr, tgt, bi);
    }
    if (tgt == bi.check_preempt) return actorInterceptPreempt(state, ctx, interpPreemptCheckCost(ctx, instr));
    return actorInterceptParking(state, ctx, instr, bi);
}

// Run actor from ActorRuntime callback (interpreter mode)
// Uses context switching on a per-worker-thread shared ExecutionContext.
void Interpreter::runActorFromRuntime(RuntimeActor& runtimeActor, ActorState& state) {
    ACTOR_DEBUG("runActorFromRuntime: actor %p, firstRun=%d",
        state.runtimeActor, state.firstRun);

    if (state.completed) {
        ACTOR_DEBUG("Actor %p already completed", (void*)state.runtimeActor);
        return;
    }

    // Get the per-worker-thread execution context
    ExecutionContext& ctx = getWorkerContext();
    // So a fault inside an actor body reports the Phorm function and instruction, as one
    // in main's run loop does. Without it the crash report says "no active interpreter
    // context" for every actor fault.
    crash_diag::InterpCtxScope _actorCtxScope(&ctx);

    // Get the process-global runtime for receive/send operations
    auto* runtime = static_cast<ActorRuntime*>(phorm_actor_runtime());

    actorBeginRun(state, ctx);

    // Execute until blocked on receive, preempted, or completion
    while (ctx.pc != nullptr) {
        if (ctx.instrIndex >= ctx.pc->instructions.size()) {
            if (!ctx.pc->successors.empty()) {
                jumpToBlock(ctx, ctx.pc->successors[0]);
            }
            else {
                // End of function - actor is dead
                ACTOR_DEBUG("Actor %p: completed (fell off end)", (void*)state.runtimeActor);
                actorFinishNormal(runtimeActor, state, ctx);
                return;
            }
            continue;
        }

        Instruction& instr = ctx.pc->instructions[ctx.instrIndex++];

#ifdef PHORM_ACTOR_TRACE_INSTR
        int64_t instrStart = perfNow();
        actorTrace("INTERP actor %lld %s %s (idx=%zu)",
            (void*)state.runtimeActor, opToString(instr.op),
            instr.funcName().c_str(), ctx.instrIndex - 1);
#endif

        if (instr.op == OpRegistry::CALL) {
            ActorInterceptOutcome outcome = actorInterceptCall(runtime, state, ctx, instr, program.callables.builtins());
            if (outcome == ActorInterceptOutcome::Continue) continue;
            if (outcome == ActorInterceptOutcome::SwitchOut) interpActorContextSwitch(state, ctx, true);
            if (outcome != ActorInterceptOutcome::NotHandled) return;
        }
        // The check's op form: the same intercept, its cost the
        // immediate the CALL form carried in a register, and around it the set-suspend bracket
        // it folded -- the clear deferred to the resume when the check preempts.
        if (instr.op == OpRegistry::PREEMPT_CHECK) {
            const int32_t suspendId = InstrAccess::preemptCheckSuspendId(instr);
            void* frame = nullptr;
            if (suspendId >= 0) {
                const Function* f = ctx.currentFunction;
                frame = reinterpret_cast<void*>(
                    f && f->useRspAddressing
                        ? static_cast<int64_t>(ctx.cpu.gpr[x64::RSP]) + static_cast<int64_t>(f->stackSize)
                        : static_cast<int64_t>(ctx.cpu.gpr[x64::RBP]));
                phorm_actor_set_suspend(suspendId, frame);
            }
            interpSetPreemptCheckFlags(ctx.cpu);
            if (actorInterceptPreempt(state, ctx, interpPreemptCheckCost(ctx, instr)) ==
                ActorInterceptOutcome::Return) {
                if (suspendId >= 0 && !state.completed) {
                    auto* ia = static_cast<InterpActorState*>(state.interpState);
                    ia->clearSuspendOnResume = true;
                    ia->suspendFrame = frame;
                }
                return;
            }
            if (suspendId >= 0) phorm_actor_set_suspend(-1, frame);
            interpSetPreemptCheckFlags(ctx.cpu);   // again: the intercept sets the slot when killed
            continue;
        }

        // Check for RETURN/X86_RET before executeInstr
        bool isReturnInstr = (instr.op == OpRegistry::RETURN || instr.op == Op::X86_RET);

        if (g_dump_trace) {
            std::string s = renderInstr(instr);
            fprintf(stderr, "[actor %lld] %s\n",
                    (long long)(uintptr_t)state.runtimeActor, s.c_str());
            fflush(stderr);
        }

        try {
            executeInstr(ctx, instr);
        }
        catch (const std::exception& e) {
#ifdef PHORM_ACTOR_TRACE_INSTR
            int64_t instrEnd = perfNow();
            actorTrace("INTERP actor %lld EXCEPTION after %.1fus",
                (void*)state.runtimeActor, perfUs(instrStart, instrEnd));
#endif
            ACTOR_DEBUG("Actor %p: exception: %s", (void*)state.runtimeActor, e.what());
            state.completed = true;
            state.exitReason = dynamic_cast<const InterpStackOverflow*>(&e) ? ExitReason::StackOverflow
                                                                            : ExitReason::Exception;
            state.exitMessage = e.what();
            runtimeActor.status.store(ActorStatus::Dead);
            interpActorContextSwitch(state, ctx, true);
            throw;
        }

#ifdef PHORM_ACTOR_TRACE_INSTR
        {
            int64_t instrEnd = perfNow();
            double us = perfUs(instrStart, instrEnd);
            if (us > 1000.0) {
                actorTrace("INTERP actor %lld SLOW %s %s %.1fus",
                    (void*)state.runtimeActor, opToString(instr.op),
                    instr.funcName().c_str(), us);
            }
        }
#endif

        if (switchOutForPreemptedCoroutine(state, ctx)) return;

        if (isReturnInstr && ctx.pc == nullptr) {
            ACTOR_DEBUG("Actor %p: completed (returned)", (void*)state.runtimeActor);
            actorFinishNormal(runtimeActor, state, ctx);
            return;
        }
    }

    // Fell off end - actor is dead
    ACTOR_DEBUG("Actor %p: completed (null pc)", (void*)state.runtimeActor);
    actorFinishNormal(runtimeActor, state, ctx);
}
