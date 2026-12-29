#pragma once

// ============================================================================
// OpRegistry -- runtime-registered Op identities
// ============================================================================
//
// transphorm is a consumer of inphorm's `registerInstr` extension point. At
// process startup (`initOpRegistry()`, called from `Runtime`'s constructor)
// transphorm registers its Phorm-specific Ops with inphorm and caches the
// assigned Op IDs as the static members of `OpRegistry` below: code writes
// `OpRegistry::ENTER_FRAME` -- same Op type, runtime-assigned value instead
// of a compile-time enumerator.
//
// CONSEQUENCE FOR DISPATCH: a runtime-assigned Op is NOT a compile-time
// constant, so it cannot appear as a `case` label in a `switch`. Code that
// classifies or dispatches on these Ops uses
// `if (op == OpRegistry::X) ... else if (op == ...) ...` chains, or a
// single `default:` arm that consults `getRuntimeInterpreterHandler` to
// dispatch via a function-pointer table.
//
// THREAD SAFETY: `initOpRegistry()` is not thread-safe. It is called once
// per process from the first `Runtime` constructor (guarded by a function-
// local static flag) -- before any IR generation, pipeline run, or
// interpreter dispatch.
//
// PMOD COMPATIBILITY: the assigned Op IDs depend on registration order,
// which is fixed by `initOpRegistry()`'s body. Cached pmod IR stores Op
// values as u16. A reorder produces different runtime IDs and breaks
// cached pmods -- but the pmod compiler-hash check already invalidates
// cached pmods on any compiler binary change, which catches the reorder
// as a natural side effect.

#include <inphorm/ir_ops.h>

#include <platphorm/flat_map.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

enum class AvxPred : uint8_t;   // inphorm/avx_predicate.h
struct ExecutionContext;
struct Instruction;
struct JitEmitContext;
struct JitSelfEmitResult;
struct Function;
struct BasicBlock;
class MachBuffer;
class Interpreter;

// Cached runtime-Op IDs. Filled by `initOpRegistry()`. Reading these before
// `initOpRegistry()` returns produces a sentinel `Op::NUM_OPS` value -- safe
// to spot during static-init bugs, but unusable in production code.
struct OpRegistry {
    // The 10 fused super-instructions emitted by
    // `super_instr_fuse` for interpreter dispatch speed. The JIT byte
    // emitter never sees these (every entry is registered with
    // `self_emit_kind = SelfEmitKind::INVARIANT_VIOLATION`); only the
    // interpreter handler table dispatches them.
    static Op ENTER_FRAME;
    static Op LEAVE_FRAME;
    static Op CMP_RI_JG;
    static Op CMP_RI_JGE;
    static Op CMP_RI_JL;
    static Op CMP_RI_JLE;
    static Op CMP_RI_JE;
    static Op CMP_RI_JNE;
    static Op TEST_RR_JE;
    static Op TEST_RR_JNE;

    // IR-pipeline markers + RAII/regalloc scaffolding Ops.
    // All registered with `self_emit_kind = SelfEmitKind::SKIP` (the JIT
    // byte emitter emits nothing for them) and a no-op interpreter handler,
    // except :
    //   RETURN          -- interpreter handler throws (CCLowering must have
    //                      lowered every RETURN to COPY + X86_RET before
    //                      reaching the interpreter).
    //   MOVE_OWNERSHIP  -- interpreter handler does rd = rs1 (regalloc-tracked
    //                      ownership transfer; runtime semantics == MOV_RR).
    //   DEBUG_BOUNDS_CHECK -- bounds-check in _DEBUG builds, no-op otherwise.
    static Op NOP;
    static Op PHI;
    static Op SPILL;
    static Op RELOAD;
    static Op RETURN;
    static Op ALLOC_LOCALS;
    static Op STACK_ALLOC;
    static Op SCOPE_BEGIN;
    static Op SCOPE_END;
    static Op CONSUME_SLOT;
    static Op DEBUG_BOUNDS_CHECK;
    static Op MOVE_OWNERSHIP;

    // Ops with Phorm-specific byte-emit handlers (RAII drop, coroutine
    // yield, calls, address sentinels, function-id immediates).
    // Registered with `self_emit_kind = INVARIANT_VIOLATION` ; the JIT byte
    // emitter dispatches them via the runtime-emitter table in
    // `jit_emitter_self.cpp` BEFORE the static SelfEmitKind switch sees
    // INVARIANT_VIOLATION and aborts.
    static Op DROP;
    static Op CORO_YIELD;
    static Op CALL;
    static Op CALL_INDIRECT;
    static Op GLOBAL_ADDR;
    static Op RODATA_ADDR;
    static Op FUNC_ADDR;
    // Address of a `threadlocal` global in the CALLING THREAD's block:
    // (TCB slot) + tlsBase[tlsModule] + disp. Carries (owning module,
    // module-local offset) exactly as GLOBAL_ADDR does, but is IMPURE -- see
    // tlsAddrDesc for why that purity column is load-bearing rather than
    // conservative.
    static Op TLS_ADDR;
    // An actor's preemption check, its reduction cost the immediate.
    // NOT a call: it clobbers only the
    // flags, so values stay in their registers across it; the emitter expands it
    // into an inline charge of the worker's budget slot and a cold,
    // register-preserving slow path (lower_preempt_check).
    static Op PREEMPT_CHECK;

    // Multi-target dispatch terminator: one instruction carrying a default
    // target (instr.targetBlock) and a side table of (caseValue, target)
    // pairs in instr.switchCases, instead of an IRGen-time compare-chain CFG.
    // Lowered at codegen-emit time to a native compare-chain.
    static Op SWITCH_BR;

    // Tail-call transfer terminator (TCO). Created by the late
    // tail-call lowering pass from a `CALL[FLAG_TAIL_CALL] ; RETURN` pair:
    // the function's epilogue (CSR-restore + frame-dealloc) runs first, then
    // TAIL_JMP transfers to the callee's entry WITHOUT pushing a return point
    // or shadow -- the callee reuses this frame's return point + shadow and
    // returns straight to our caller (O(1) stack). Carries the callee in
    // instr.callTarget (same as CALL). A no-successor block terminator like
    // RETURN. Production analogue: LLVM TCRETURN / GCC sibcall.
    static Op TAIL_JMP;
    // Freeze-transparent aggregate value-copy (rd=scratch temp, rs1=dest addr,
    // rs2=src addr, imm=size). Interp does memcpy + noteCopy so the #run freeze
    // provenance barrier sees a byte-COPY (propagate provenance, don't classify
    // raw bytes) ; the JIT lowering (lower_mem_copy) expands it inline in three
    // size tiers (scalar GPR mov-pairs / XMM-YMM VMOVDQU chunks / rep movsb).
    // IRGen emits it for EVERY aggregate copy via emitInlineCopy (no memcpy-CALL
    // fallback -- the rep-movsb tier covers arbitrarily-large sizes). rd carries
    // the tier's scratch: a GPR (scalar), an XMM/YMM (vector), or NO_REG (rep).
    static Op MEM_COPY;
    static Op MEM_ZERO;
    // Fill `rs2` elements of `size` bytes at `rs1` with the low `size` bytes of `rs3`
    // (no def). Formed by the loop-idiom pass from a loop whose only effect is a
    // strided store of a loop-invariant value; the JIT lowering (lower_mem_fill) is
    // `rep stos{b,w,d,q}`, the interpreter stores the elements directly.
    static Op MEM_FILL;
    // Copy `rs3` bytes from `rs2` to `rs1` (no def): MEM_COPY with a byte count known only
    // at run time. Formed by the loop-idiom pass from a loop whose only effect is copying
    // elements forward, and only where the two ranges do not overlap; it becomes a memcpy
    // call after the optimizations (largeCopiesToCalls), as a large MEM_COPY does, so no
    // alias proof sees its buffers as passed to a call.
    static Op MEM_COPY_N;
    // A preemption slot (PhormPreemptSlot, the immediate) of this thread read into rd: one `mov`
    // from seg:[disp] in JIT code. A kill's unwind edges test PHORM_PREEMPT_FRAMES with it
    // (actor-kill-unwind).
    static Op ACTOR_SLOT_LOAD;
};

// One-time registration. Safe to call multiple times -- subsequent calls
// are no-ops via a function-local static flag. Returns immediately on
// re-entry, so callers that conservatively guard with their own once_flag
// don't pay double-init cost.
void initOpRegistry();

// Interpreter handler signature. Standalone function the dispatcher routes
// runtime-registered Ops through. The handler updates ctx (PC, regs, etc.)
// just like an inline `case` arm in `executeInstr`. The Interpreter& gives
// access to the program (callables, globalMemory, rodataMemory) for the
// Ops that resolve names / read globals ; SKIP-class handlers ignore it.
using InterpreterHandler = void (*)(ExecutionContext& ctx,
                                    Instruction&      instr,
                                    Interpreter&      interp);

// Lookup the interpreter handler for a runtime-registered Op. Returns
// `nullptr` if `op` falls in the builtin range or has no registered handler
// -- the caller's `default:` arm should raise an unknown-Op error in that
// case.
InterpreterHandler getRuntimeInterpreterHandler(Op op);

// True iff `op` is in the runtime range (op >= RUNTIME_OPS_BEGIN). Cheap
// range check; the call to `getRuntimeInterpreterHandler` is for the
// uncommon path.
bool isRuntimeOp(Op op);

// True iff `op` is one there is: a builtin, or a runtime op that has been registered.
bool isKnownOp(Op op);

// How many of the body's instructions have an op that does not exist, as one written over or
// decoded wrong does. The corruption probes' count; 0 for no function.
size_t countUnknownOps(const Function* fn);

// Classification helpers for the fused jumps, in place of `case Op::X:`
// arms. Keep these as inline-friendly free
// functions (defined in the .cpp) so the per-Op comparisons go through a
// single dispatch site as the runtime IDs evolve.
bool isFusedCmpRiJcc(Op op);
bool isFusedTestRrJcc(Op op);
bool isFusedJcc(Op op);             // either of the above
bool isFusedSuperInstr(Op op);      // ENTER_FRAME / LEAVE_FRAME / any fused Jcc

// Control-flow classification, in one place: a private copy that omits a form
// (JS/JNS, a fused Jcc) answers "does this instruction branch" wrongly for it.
// They live here, beside isFusedJcc, because the question is purely about the
// Op and both the IR layer (ir_core, ir_instruction) and the CFG layer need
// the same answer.
//
// The two block-end questions are DIFFERENT and must not be conflated:
//   isBlockTerminator      -- any control transfer, conditional included.
//   endsBlockUnconditionally -- control ALWAYS leaves here, so anything after
//                            it in the block is dead. A conditional Jcc is
//                            NOT in this set: it has a fallthrough successor.
// Value-transparent register-to-register move: rd receives rs1's value
// unchanged, so any pass tracking values can see THROUGH it to the source.
// Covers the COPY pseudo-op, the GPR MOV_RR, the scalar and packed SSE forms
// and their AVX (V-prefixed) counterparts.
//
// Deliberately EXCLUDED, because they are not value-transparent:
//   MOVX_RR / MOVSXD_RR   width extension -- changes the representation
//   CMOV*_RR              conditional; reads the flags AND the old rd
//   PMOVMSKB / BROADCAST  extract / splat, not a copy
//
// One list for every pass: a pass that misses a form treats a plain copy as a
// real computation.
bool isRegToRegMove(Op op);

// Variable-count shift / rotate: the count is in rs2 and x86 requires it in
// CL, so rs2 must be seated in RCX and RCX is unavailable across the
// instruction. That constraint is what the regalloc shift-site list, the
// SSA colourer's RCX forbid, and const_prop's "rs2 is a COUNT, not a value
// subject to the imm32 range check" all key on; mis-stating it is the
// shift-RCX miscompile class.
//
// EXCLUDES the BMI2 SHLX/SHRX/SARX_RR (count in any GPR, no CL dependency)
// and the _RI forms (count is an immediate, no register at all).
bool isClCountShift(Op op);

// Flag-setting compare / test: writes EFLAGS, defines NO register. A trailing
// conditional jump reads exactly these flags, so nothing that writes flags may
// be inserted between one of these and its Jcc.
//
// The list must be COMPLETE or it is a miscompile, not a missed optimization:
// a loop whose bound is a module global reads `cmp rsi, [global]` (CMP_RM), and
// a pass that misses that form can insert an induction-variable step between it
// and the `jb`, whose `add` overwrites CF -- JIT-only, since the interpreter
// does not model EFLAGS clobbering.
//
// Analysis sites that pattern-match a loop-bound compare may still name the
// forms they understand: missing one there only forgoes an optimization.
bool isFlagSettingCompare(Op op);   // CMP_RR/RI/RM + TEST_RR/RI/RM (unfused)
// A compare a branch reads: the integer ones above, or an FP UCOMIS. What code inserted
// ahead of a block's terminators must go before, or a flag writer lands between the
// compare and its Jcc.
bool isBranchCompare(Op op);

bool isJumpOp(Op op);               // JMP + every conditional Jcc + fused Jcc
bool isCondJumpOp(Op op);           // conditional only (Jcc + fused), no JMP
// CALL / CALL_INDIRECT -- not TAIL_JMP, which does not return. Inline: getDef asks it of
// every instruction.
inline bool isCallOp(Op op) { return op == OpRegistry::CALL || op == OpRegistry::CALL_INDIRECT; }
bool isBlockTerminator(Op op);      // isJumpOp + RET / RETURN / SWITCH_BR / TAIL_JMP
bool endsBlockUnconditionally(Op op);  // JMP / RET / RETURN / SWITCH_BR / TAIL_JMP

// The logical inverse of a conditional jump: JL <-> JGE, JBE <-> JA, JS <-> JNS
// and so on, over the signed, unsigned and sign-test families. Returns
// OpRegistry::NOP for anything that is not an invertible conditional branch,
// which is the "leave this branch alone" signal every caller wants. One table
// shared by block layout and loop rotation.
Op invertJccOp(Op op);

// The CMOVcc that reads the same condition as Jcc `op`, or OpRegistry::NOP.
Op jccToCmovcc(Op op);
// Its inverse: the Jcc that reads CMOVcc `op`'s condition, or OpRegistry::NOP.
Op cmovccToJcc(Op op);

// The AVX compare predicate that holds exactly when Jcc `op` is taken after `ucomis a, b`:
// above / above-or-equal are ordered (CF and ZF are set on unordered), below / below-or-
// equal / equal are unordered-or, not-equal is ordered. False for any other Jcc.
bool ucomisJccPredicate(Op op, AvxPred& out);

// [Jcc T1; JMP T2] -> [Jcc' T2; JMP T1]: the same two-way branch with its targets
// swapped, its likelihood mark (FLAG_BRANCH_LIKELY / _UNLIKELY, which name the TAKEN
// edge) swapped with them. False, nothing changed, when the condition has no inverse.
// The one way to invert a branch in place, so no caller flips the op and the targets
// and leaves the mark on the wrong edge.
bool invertJccInPlace(Instruction& jcc, Instruction& jmp);

// The conditional jump that tests the same relation with the compare's operands swapped:
// `cmp a, b; jl` is `cmp b, a; jg`. OpRegistry::NOP for anything else.
Op swapJccOperands(Op op);

// The conditional jump taken exactly when SETcc `op` would write 1: SETE -> JE, SETL
// -> JL and so on. OpRegistry::NOP for anything that is not a SETcc, which doubles
// as the "is this a SETcc" test.
Op jccForSetccOp(Op op);
// Its inverse: the SETcc that writes 1 exactly when Jcc `op` is taken, or OpRegistry::NOP.
Op setccForJccOp(Op op);

// Marker classification : true for the 12 IR-pipeline markers / RAII / regalloc
// scaffolding Ops that have no machine-code shape (SKIP-class). Used by
// CFG analyses / regalloc / drop_elaboration to recognise them uniformly
// regardless of their runtime-assigned Op IDs.
bool isScopeMarker(Op op);          // SCOPE_BEGIN / SCOPE_END
bool isFrameMarker(Op op);          // ALLOC_LOCALS / STACK_ALLOC
bool isSsaPseudo(Op op);            // PHI / SPILL / RELOAD
bool isSkipMarker(Op op);           // any of the 12 marker Ops

// ============================================================================
// Runtime-emitter dispatch
// ============================================================================
//
// Runtime Ops with real Phorm-specific byte-emit handlers (DROP destructor calls,
// CALL sentinel patching, etc.) keep them in `transphorm/jit_emitter_self.cpp`;
// dispatch routes through this table, indexed by `op - RUNTIME_OPS_BEGIN`.
//
// Each handler runs in the per-instruction loop of `JitSelfEmitter::emit` and
// receives a `SelfEmitDispatchCtx` carrying the per-function state it needs
// (MachBuffer, the JitEmitContext from the caller, the sentinel-values vector).
// Handlers signal a bail through `EmitBailRequest`.

struct SelfEmitDispatchCtx {
    MachBuffer&           mb;
    const JitEmitContext& emitCtx;
    JitSelfEmitResult&    result;        // sentinelValues / bailReason
    const Function&       func;
    // Per-function block-label table + lookup, set by the JIT emit driver
    // before invoking a runtime emitter. Required by SWITCH_BR (multi-
    // target dispatch) ; nullptr for the emitters that don't
    // emit block-relative jumps (DROP, CORO_YIELD, CALL).
    const std::vector<uint32_t>*                              blockLabels = nullptr;  // LabelId == uint32_t
    const FlatMap<const BasicBlock*, std::size_t>* blockIndex  = nullptr;
};

struct EmitBailRequest {
    bool        bail = false;
    std::string reason;
};

// Lowering function : write the IR primitive expansion for ONE runtime-op
// instruction. The byte emitter never sees runtime ops -- emitLowerRuntimeOps
// expands every registered one into primitive IR before byte emit runs.
// Defined in transforms/emit_passes.h ; forward-declared here so op_registry
// can store the function pointer without pulling in the pass header.
struct LowerCtx;
using RuntimeOpLowering = void (*)(LowerCtx& ctx);

// Sibling for the JIT-dump (text listing) path. Each runtime-registered Op
// MUST have BOTH a lowering AND a renderer -- registered together via
// `registerRuntimeOp` so adding a new runtime Op can't half-update the
// parallel lists and crash the dump at the first call site that uses it.
// Renderers run on the PRE-lowering snapshot ; they format the opaque
// runtime op (DROP / CORO_YIELD / ...) as one listing line, NOT its
// ~50-instruction primitive expansion. Append a single assembly-listing
// line (no trailing newline) to `out` ; renderInstr's caller wraps each
// line with leading indent + trailing `\n`.
using RuntimeOpRenderer = void (*)(const Instruction& instr,
                                   std::string&       out);

// Lookup. Returns nullptr if `op` isn't in the runtime range or if no
// handler has been registered for it.
RuntimeOpLowering getRuntimeOpLowering(Op op);
RuntimeOpRenderer getRuntimeOpRenderer(Op op);

// Combined registration. Forces both halves to be supplied at the same site
// — the explicit purpose of the API is to make "I added a lowering but
// forgot the dump renderer" (or vice-versa) a compile-time impossibility.
// Refuses to overwrite an existing entry — a duplicate registration is a
// bug.
void registerRuntimeOp(Op op, RuntimeOpLowering lowering, RuntimeOpRenderer render);

// Full-coverage listing renderer for any IR Instruction. Dispatches :
//   - runtime-registered ops (CALL / DROP / ALLOC_LOCALS / ...) via their
//     registered renderer -- these carry compiler-side state (callable
//     names, DROP type IDs) inphorm cannot see.
//   - COPY pseudo -- aliased to MOV_RR / MOVAPD_RR per rd's FP class and
//     rendered via inphorm::formatInstr. Matches the MOV_COALESCE emit path.
//   - vanilla machine ops -- delegate to inphorm::formatInstr, which is
//     driven by kInstrTable and covers every self-emit shape.
// Also appends the resolved "-> label" for any instruction whose
// targetBlock is non-null (base jumps + fused CMP_RI_J*/TEST_RR_J*) --
// inphorm can't see the BasicBlock*, so that step lives here.
//
// THROWS (via inphorm::formatInstr) on a genuine gap -- a new op that has
// no runtime renderer, no COPY aliasing, and no kInstrTable listing shape.
// That's a compiler-internal drift bug (op landed without wiring one of
// the three dispatch tables) ; caller should not catch, so the assert
// surfaces at the first debug-dump site.
std::string renderInstr(const Instruction& instr);

// Runtime-op lowering hooks. The interpreter handlers live in op_registry.cpp ;
// the lowerings live alongside the rest of the JIT emitter (they reach
// into Instr::*/sentinel tracking that is private to that area).
// initOpRegistry calls this AFTER the runtime IDs are assigned so the
// registration can reference OpRegistry::DROP etc.
void registerJitSelfEmitters();

