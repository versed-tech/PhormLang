#include <platphorm/actor_runtime.h>
#include <platphorm/context_switch.h>
#include <platphorm/race_perturb.h>  // racePerturbYield: the receive window (perturb builds)
#include <platphorm/runtime_helpers.h>  // phorm_free
#include <platphorm/runtime_io.h>
#include <platphorm/tls_runtime.h>  // the preemption slots: the budget the check charges

#include <transphorm/callable_registry.h>
#include <transphorm/crash_diagnostics.h>  // InterpCtxScope: an actor fault reports its Phorm frame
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
                                      const Instruction& instr, int32_t value) {
    ctx.cpu.gpr[x64::RAX].set32(value);
    // RAX only: unlike the dispatch paths, the intercept never copied RAX
    // into instr.callResult, so that register still holds an unrelated live
    // value and must not be touched.
    Interpreter::canonicalizeNarrowValue(ctx.cpu.gpr[x64::RAX], instr);
}

// What the run loop does with a CALL after the intercept arms looked at it.
enum class ActorInterceptOutcome { NotHandled, Continue, Return };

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
    state.exitReason = ExitReason::Normal;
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
ActorInterceptOutcome actorInterceptPreempt(RuntimeActor& runtimeActor, ActorState& state,
                                            ExecutionContext& ctx, int64_t cost) {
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
        if (live && live->keepsWorkerAfterSpentBudget(&runtimeActor)) return ActorInterceptOutcome::Continue;
        // The status stays Running: the worker reschedules the actor after the
        // switch has saved it (settleAfterRun's needsReschedule branch), as for
        // the JIT. Suspended here, before the switch, is a status a stalled wake
        // could claim and schedule while the actor is still being saved.
        state.needsReschedule = true;
        interpActorContextSwitch(state, ctx, true);
        return ActorInterceptOutcome::Return;
    }
    return ActorInterceptOutcome::Continue;
}

// A resume of an I/O wait that is still armed (IoComplete enabled, the op in flight) with nothing
// it waits for fired: a spurious wake, which the wake contract allows (a source publishes its
// bit and wakes in two steps). Park again, as the JIT's actorAsyncIoYield does. Submitting
// instead would put a second operation in flight beside the first (a second read into the
// same buffer). Every completed I/O call clears enabledMask, so an armed IoComplete here can
// only be this call's own op.
static bool reparkIfStillWaiting(ActorState& state, ExecutionContext& ctx,
                                 const WaitSet& w, uint32_t mask) {
    if ((w.enabledMask & uint32_t(WaitSet::Bits::IoComplete)) == 0) return false;
    if ((mask & w.enabledMask) != 0) return false;
    ACTOR_DEBUG("Actor %p: spurious I/O resume (mask=0x%x enabled=0x%x), parking again",
        (void*)state.runtimeActor, mask, w.enabledMask);
    ctx.instrIndex--;
    interpActorContextSwitch(state, ctx, true);
    return true;
}

// accept / io_read / io_read_tmo / io_write / connect: submit async I/O and yield, or deliver the result.
ActorInterceptOutcome actorInterceptIo(RuntimeActor& runtimeActor, ActorState& state,
                                       ExecutionContext& ctx, const Instruction& instr,
                                       const CallableInfo* tgt,
                                       const CallableRegistry::Builtins& bi) {
    auto& w = runtimeActor.wait;
    // Resume detection: if we already submitted (enabledMask
    // has IoComplete) AND a relevant bit fired, the IOCP
    // completion (or a timer cancellation) ran while we were
    // suspended. Read the result, clear WaitSet, return.
    uint32_t mask = w.readyMask.load(std::memory_order_acquire);
    bool resumed = w.resumedFromIo(mask);
    if (resumed) {
        int32_t result = static_cast<int32_t>(w.ioResult);
        if (tgt == bi.io_read_tmo) {
            if (!(mask & uint32_t(WaitSet::Bits::IoComplete))) {
                // The deadline won while the read is in flight: park again until the read
                // completes, since it may hold bytes (abandonInFlightRead).
                abandonInFlightRead(&runtimeActor);
                ctx.instrIndex--;
                interpActorContextSwitch(state, ctx, true);
                return ActorInterceptOutcome::Return;
            }
            // -2 is the SocketRW::timeout sentinel the Phorm-side wrapper turns into its variant.
            result = static_cast<int32_t>(decodeSettledRead(mask, w.ioResult, false));
        }
        if (tgt == bi.io_read_tmo && readAbortedUnasked(mask, w.ioResult)) {
            // An abort nothing asked for (readAbortedUnasked): read again, by the submit below.
            clearActorWaitSetForIo(&runtimeActor);
        } else {
            setInterceptResult(ctx, instr, result);
            w.reset();
            return ActorInterceptOutcome::Continue;
        }
    }
    if (reparkIfStillWaiting(state, ctx, w, mask)) return ActorInterceptOutcome::Return;

    // Try-first (actorTryIoNow), as the native path does: a read or write that completes now
    // returns its bytes without parking. A read_tmo's bytes beat its deadline.
    if (tgt == bi.io_read || tgt == bi.io_read_tmo || tgt == bi.io_write) {
        const int64_t sock = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
        const void* buf = reinterpret_cast<const void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
        const size_t sz = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
        int64_t now = 0;
        if (actorTryIoNow(sock, buf, sz, tgt == bi.io_write, &now)) {
            setInterceptResult(ctx, instr, static_cast<int32_t>(now));
            return ActorInterceptOutcome::Continue;
        }
    }

    int64_t actorPtr = reinterpret_cast<int64_t>(&runtimeActor);
    // Submit-side WaitSet setup. The submit helpers
    // (phorm_actor_submit_*) do their own enabledMask=IoComplete
    // setup via actorIoSetWaiting; we do not duplicate it here.
    int32_t submitted = 0;

    if (tgt == bi.accept) {
        int64_t sock = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
        submitted = phorm_actor_submit_accept(sock, actorPtr);
    } else if (tgt == bi.io_read) {
        int64_t sock = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
        void* buf = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
        size_t sz = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
        submitted = phorm_actor_submit_read(sock, buf, sz, actorPtr);
    } else if (tgt == bi.io_read_tmo) {
        int64_t sock = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
        void* buf = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
        size_t sz = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
        int64_t tmo = ctx.cpu.gpr[hwIndex(instr.callArgs[3])];
        submitted = phorm_actor_submit_read_tmo(sock, buf, sz, tmo, actorPtr);
    } else if (tgt == bi.io_write) {
        int64_t sock = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
        const void* buf = reinterpret_cast<const void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
        size_t sz = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
        submitted = phorm_actor_submit_write(sock, buf, sz, actorPtr);
    } else if (tgt == bi.connect) {
        const char* host = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
        int port = static_cast<int>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
        submitted = phorm_actor_submit_connect(host, port, actorPtr);
    }

    if (!submitted) {
        // Submit failed synchronously. The submit helper's
        // stageIoSubmitFailure already pre-set readyMask
        // with IoComplete and a negative wait.ioResult. We
        // can either consume here without yielding (return
        // the error directly) OR yield and let the next
        // tick observe the resumed state. Direct consume
        // is faster and matches the JIT path's behaviour.
        int32_t result = static_cast<int32_t>(w.ioResult);
        if (result == 0) result = -1;
        setInterceptResult(ctx, instr, result);
        w.reset();
        return ActorInterceptOutcome::Continue;
    }

    ACTOR_DEBUG("Actor %p: I/O submitted (%s), Suspended",
        (void*)state.runtimeActor, instr.funcName.c_str());
    ctx.instrIndex--;
    interpActorContextSwitch(state, ctx, true);
    return ActorInterceptOutcome::Return;
}

// Caller-issued I/O parking. Its own
// branch rather than a member of the plain-IO list above for two
// reasons: Timer means -2 here as it does for io_read_tmo, and a
// ZERO result is meaningful (a watch reports overflow as zero
// bytes) where the generic branch rewrites 0 to -1.
ActorInterceptOutcome actorInterceptParkWait(RuntimeActor& runtimeActor, ActorState& state,
                                             ExecutionContext& ctx, const Instruction& instr) {
    auto& w = runtimeActor.wait;
    int64_t token = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    uint32_t mask = w.readyMask.load(std::memory_order_acquire);
    bool resumed = w.resumedFromIo(mask);
    if (resumed) {
        int32_t result = static_cast<int32_t>(w.ioResult);
        if (mask & uint32_t(WaitSet::Bits::Timer)) {
            result = -2;
            phorm_io_park_discard(token);
        }
        setInterceptResult(ctx, instr, result);
        w.reset();
        return ActorInterceptOutcome::Continue;
    }
    if (reparkIfStillWaiting(state, ctx, w, mask)) return ActorInterceptOutcome::Return;

    int64_t tmo = ctx.cpu.gpr[hwIndex(instr.callArgs[1])];
    int32_t st = phorm_actor_submit_park(
        token, tmo, reinterpret_cast<int64_t>(&runtimeActor));
    if (st == 1) {
        ACTOR_DEBUG("Actor %p: park submitted, Suspended",
            (void*)state.runtimeActor);
        ctx.instrIndex--;
        interpActorContextSwitch(state, ctx, true);
        return ActorInterceptOutcome::Return;
    }
    // 2 (already complete) and 0 (submit failed) both staged their
    // value in the WaitSet, so neither needs a yield round-trip.
    setInterceptResult(ctx, instr, static_cast<int32_t>(w.ioResult));
    w.reset();
    return ActorInterceptOutcome::Continue;
}

// Multiplex primitive -- wait on bytes / mailbox / idle.
// Decoded separately from the plain IO branch above because
// the resume path has different sentinel encodings (-1 for
// Message, -2 for Timer) AND the submit path eagerly probes
// the mailbox to short-circuit before any IO submission.
ActorInterceptOutcome actorInterceptSelectRead(RuntimeActor& runtimeActor, ActorState& state,
                                               ExecutionContext& ctx, const Instruction& instr) {
    auto& w = runtimeActor.wait;
    actorTrace("INTERP_SELECT actor %p enter enabled=0x%x readyMask=0x%x",
               &runtimeActor, w.enabledMask,
               w.readyMask.load(std::memory_order_acquire));

    // Resume detection. enabledMask has IoComplete set if
    // we previously submitted; if any of {IoComplete, Message,
    // Timer} fired, we're resuming with a result to deliver.
    uint32_t mask = w.readyMask.load(std::memory_order_acquire);
    bool resumed = w.resumedFromIo(mask);
    actorTrace("INTERP_SELECT actor %p resumed=%d mask=0x%x",
               &runtimeActor, (int)resumed, mask);
    if (resumed) {
        if (!(mask & uint32_t(WaitSet::Bits::IoComplete))) {
            // A message or the deadline won while the read is in flight: park again until the
            // read completes, since it may hold bytes (abandonInFlightRead). The Message and
            // Timer bits stay in readyMask for the decode.
            abandonInFlightRead(&runtimeActor);
            ctx.instrIndex--;
            interpActorContextSwitch(state, ctx, true);
            return ActorInterceptOutcome::Return;
        }
        if (readAbortedUnasked(mask, w.ioResult)) {
            // An abort nothing asked for (readAbortedUnasked): select again, by the submit below.
            clearActorWaitSetForIo(&runtimeActor);
        } else {
            const int32_t result = static_cast<int32_t>(decodeSettledRead(mask, w.ioResult, true));
            // A negative result no message or deadline explains is a status out of the read
            // itself: a real socket error. Announce it, as the native path does.
            if (result < -2) {
                std::fprintf(stderr,
                    "[select-diag] INTERP read error with no message or deadline: ioResult=%lld "
                    "mask=0x%x enabled=0x%x pendingOp=%llu\n",
                    (long long)w.ioResult, mask, w.enabledMask, (unsigned long long)w.pendingIoOp);
                std::fflush(stderr);
            }
            setInterceptResult(ctx, instr, result);
            // The read has completed, so nothing of this wait is still in flight to land on the next.
            clearActorWaitSetForIo(&runtimeActor);
            return ActorInterceptOutcome::Continue;
        }
    }
    if (reparkIfStillWaiting(state, ctx, w, mask)) return ActorInterceptOutcome::Return;

    int64_t actorPtr = reinterpret_cast<int64_t>(&runtimeActor);
    int64_t sock = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    void* buf  = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    size_t sz  = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    int64_t idle = ctx.cpu.gpr[hwIndex(instr.callArgs[3])];
    int32_t s = phorm_actor_submit_select_read(sock, buf, sz, idle, actorPtr);
    actorTrace("INTERP_SELECT actor %p submit-result=%d", &runtimeActor, s);

    if (s == 2) {
        // Mailbox was non-empty; no IO submitted, no yield.
        // Surface Message immediately.
        setInterceptResult(ctx, instr, -1);
        return ActorInterceptOutcome::Continue;
    }
    if (s == 0) {
        // Submit failed synchronously. Same drain pattern
        // as the plain-IO branch -- error pre-staged in
        // wait.ioResult by interpSubmitIo.
        int32_t result = static_cast<int32_t>(w.ioResult);
        // The other route to a user-visible Error: the submit
        // itself failed. Distinguish it from the resume-decode
        // case above, which has a different cause.
        std::fprintf(stderr,
            "[select-diag] INTERP submit FAILED, staged ioResult=%lld\n",
            (long long)w.ioResult);
        std::fflush(stderr);
        if (result == 0) result = -1;
        setInterceptResult(ctx, instr, result);
        w.reset();
        return ActorInterceptOutcome::Continue;
    }

    ACTOR_DEBUG("Actor %p: select_read submitted, Suspended",
        (void*)state.runtimeActor);
    ctx.instrIndex--;
    interpActorContextSwitch(state, ctx, true);
    return ActorInterceptOutcome::Return;
}

// Intercept actor-specific CALL intrinsics (receive, preempt, I/O).
// Identity-compare against builtins_ pointers -- no name lookups.
ActorInterceptOutcome actorInterceptCall(ActorRuntime* runtime, RuntimeActor& runtimeActor,
                                         ActorState& state, ExecutionContext& ctx,
                                         const Instruction& instr,
                                         const CallableRegistry::Builtins& bi) {
    const CallableInfo* tgt = instr.callTarget;

    if (tgt == bi.actor_receive || tgt == bi.actor_receive_tmo) {
        return actorInterceptReceive(runtime, state, ctx, instr, tgt, bi);
    }

    if (tgt == bi.check_preempt) {
        // No defensive default: the compiler always passes the argument, and a pmod predating
        // that cannot survive (the cache key includes the compiler binary hash).
        return actorInterceptPreempt(runtimeActor, state, ctx,
                                     static_cast<int32_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])]));
    }

    if (tgt == bi.accept || tgt == bi.io_read || tgt == bi.io_read_tmo ||
        tgt == bi.io_write || tgt == bi.connect) {
        return actorInterceptIo(runtimeActor, state, ctx, instr, tgt, bi);
    }

    if (tgt == bi.io_park_wait) {
        return actorInterceptParkWait(runtimeActor, state, ctx, instr);
    }

    if (tgt == bi.actor_select_read) {
        return actorInterceptSelectRead(runtimeActor, state, ctx, instr);
    }

    return ActorInterceptOutcome::NotHandled;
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
            instr.funcName.c_str(), ctx.instrIndex - 1);
#endif

        if (instr.op == OpRegistry::CALL) {
            ActorInterceptOutcome outcome = actorInterceptCall(
                runtime, runtimeActor, state, ctx, instr, program.callables.builtins());
            if (outcome == ActorInterceptOutcome::Continue) continue;
            if (outcome == ActorInterceptOutcome::Return) return;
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
            if (actorInterceptPreempt(runtimeActor, state, ctx, InstrAccess::preemptCheckCost(instr)) ==
                ActorInterceptOutcome::Return) {
                if (suspendId >= 0 && !state.completed) {
                    auto* ia = static_cast<InterpActorState*>(state.interpState);
                    ia->clearSuspendOnResume = true;
                    ia->suspendFrame = frame;
                }
                return;
            }
            if (suspendId >= 0) phorm_actor_set_suspend(-1, frame);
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
                    instr.funcName.c_str(), us);
            }
        }
#endif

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
