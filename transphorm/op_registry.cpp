#include <transphorm/op_registry.h>

#include <inphorm/avx_predicate.h>  // ucomisJccPredicate
#include <inphorm/encode_dispatch.h>  // needsEvex / evexEncodable: a high register's listing
#include <inphorm/instr_format.h>    // formatInstr for renderInstr helper
#include <inphorm/instr_table.h>
#include <inphorm/ir_ops.h>   // MAX_OPS
#include <inphorm/operand_constraints.h>  // evexOnlyVecRegs: MEM_COPY / MEM_ZERO's XMM scratch
#include <inphorm/phys_reg_set.h>
#include <inphorm/x64_regs.h>

#include <platphorm/jit_debug.h>                    // JIT_DEBUG_PRINT
#include <platphorm/runtime_helpers.h> // phorm_set_alloc_source_hint
#include <platphorm/tls_runtime.h>     // phorm_tls_block (TLS_ADDR handler)

#include <transphorm/callable_registry.h>
#include <transphorm/compile_context.h>
#include <transphorm/compile_trace.h>                // compileTraceWhere (not-linked errors)
#include <transphorm/field_tag.h>                    // describeFieldTag
#include <transphorm/frame_slot.h>                   // frameSlotKind/Index/KindName (slot-form render)
#include <transphorm/interp_flags.h>                 // setCmpFlags / setLogicFlags / evalCond for the fused ops
#include <transphorm/interp_memory.h>                // storeSized (MEM_FILL)
#include <transphorm/interpreter.h>
#include <transphorm/interpreter_runtime.h>          // interpSetPreemptCheckFlags (PREEMPT_CHECK)
#include <transphorm/ir_access.h>                // InstrAccess::clobberMaskCallee
#include <transphorm/ir_operand_shape.h>         // clearOperandShapeCache (re-registration)
#include <transphorm/ISymbol.h>                      // moduleQualifierDot
#include <transphorm/macro_debug.h>
#include <transphorm/module_debug.h>                 // PMOD_LOG (v2 init/register trace)
#include <transphorm/phorm_flags.h>     // kLazyIrDebug, kIpaClobber
#include <transphorm/registry_debug.h>               // drop_debug_enabled
#include <transphorm/symbols.h>                      // sym::NO_MODULE (GLOBAL_ADDR owner render)
#include <transphorm/type_registry.h>
#include <transphorm/vex_twin.h>                     // toVexTwin: a high register's listing
#include <transphorm/work_stealing_pool.h>           // g_inCompilePoolJob (TLS_ADDR assert)

#include <transphorm/cfg/verify.h>                   // phorm_verify::enabled (dynamic clobber audit)

#include <array>
#include <mutex>
#include <stdexcept>
#include <thread>

// Set by IRGen::generate; see interpreter.h.
thread_local std::function<Function*(CallableInfo*)> g_materializeImportedFn;

// Macro-debug: log every on-demand materialize at the point of USE (interp
// CALL/DROP), with a garbage-op count of the served body. garbage>0 is a
// torn/corrupt serve. Also flags a poisoned (0xCC) Function pointer.
static void serveDbgProbe(const char* where, const CallableInfo* callable, const Function* fn) {
    if (!kMacroDebug) return;
    size_t bad = 0;
    uintptr_t fu = reinterpret_cast<uintptr_t>(fn);
    bool poison = fn && (fu < 0x10000 || (fu >> 47) != 0);
    if (fn && !poison) for (const auto& b : fn->blocks)
        if (b) for (const auto& in : b->instructions)
            if (static_cast<uint32_t>(in.op) > 100000u) ++bad;
    MACRO_LOG("serve %s '%s' fn=%p garbage=%zu%s", where,
              callable ? callable->mangledName.c_str() : "?", (const void*)fn, bad,
              poison ? " POISONED-FNPTR" : "");
}

// ============================================================================
// Cached runtime-Op IDs
// ============================================================================
//
// Defined here, declared in op_registry.h. Sentinel-initialised to
// `Op::NUM_OPS` so a pre-init read produces an out-of-range value that the
// rest of the codebase will spot loudly (the interpreter's default arm
// raises an unknown-Op error; the runtime handler table read returns
// nullptr). Production code never reads these before `initOpRegistry()`
// completes -- the Runtime constructor calls it before any IR generation
// runs.

Op OpRegistry::ENTER_FRAME  = Op::NUM_OPS;
Op OpRegistry::LEAVE_FRAME  = Op::NUM_OPS;
Op OpRegistry::CMP_RI_JG    = Op::NUM_OPS;
Op OpRegistry::CMP_RI_JGE   = Op::NUM_OPS;
Op OpRegistry::CMP_RI_JL    = Op::NUM_OPS;
Op OpRegistry::CMP_RI_JLE   = Op::NUM_OPS;
Op OpRegistry::CMP_RI_JE    = Op::NUM_OPS;
Op OpRegistry::CMP_RI_JNE   = Op::NUM_OPS;
Op OpRegistry::TEST_RR_JE   = Op::NUM_OPS;
Op OpRegistry::TEST_RR_JNE  = Op::NUM_OPS;

Op OpRegistry::NOP                = Op::NUM_OPS;
Op OpRegistry::PHI                = Op::NUM_OPS;
Op OpRegistry::SPILL              = Op::NUM_OPS;
Op OpRegistry::RELOAD             = Op::NUM_OPS;
Op OpRegistry::RETURN             = Op::NUM_OPS;
Op OpRegistry::ALLOC_LOCALS       = Op::NUM_OPS;
Op OpRegistry::STACK_ALLOC        = Op::NUM_OPS;
Op OpRegistry::SCOPE_BEGIN        = Op::NUM_OPS;
Op OpRegistry::SCOPE_END          = Op::NUM_OPS;
Op OpRegistry::CONSUME_SLOT       = Op::NUM_OPS;
Op OpRegistry::DEBUG_BOUNDS_CHECK = Op::NUM_OPS;
Op OpRegistry::MOVE_OWNERSHIP     = Op::NUM_OPS;

Op OpRegistry::DROP               = Op::NUM_OPS;
Op OpRegistry::CORO_YIELD         = Op::NUM_OPS;
Op OpRegistry::CALL               = Op::NUM_OPS;
Op OpRegistry::CALL_INDIRECT      = Op::NUM_OPS;
Op OpRegistry::GLOBAL_ADDR        = Op::NUM_OPS;
Op OpRegistry::TLS_ADDR           = Op::NUM_OPS;
Op OpRegistry::PREEMPT_CHECK      = Op::NUM_OPS;
Op OpRegistry::ACTOR_SLOT_LOAD    = Op::NUM_OPS;
Op OpRegistry::RODATA_ADDR        = Op::NUM_OPS;
Op OpRegistry::FUNC_ADDR          = Op::NUM_OPS;
Op OpRegistry::SWITCH_BR          = Op::NUM_OPS;
Op OpRegistry::TAIL_JMP           = Op::NUM_OPS;
Op OpRegistry::MEM_COPY           = Op::NUM_OPS;
Op OpRegistry::MEM_ZERO           = Op::NUM_OPS;
Op OpRegistry::MEM_FILL           = Op::NUM_OPS;
Op OpRegistry::MEM_COPY_N         = Op::NUM_OPS;

// ============================================================================
// Interpreter handler table
// ============================================================================
//
// Indexed by `op - RUNTIME_OPS_BEGIN`. Sized at MAX_OPS - MAX_BUILTIN_OPS so
// every slot in the runtime range maps to exactly one entry. Unregistered
// slots stay `nullptr`; the interpreter's default arm treats a `nullptr`
// hit as an unknown-Op error.

namespace {

constexpr size_t kRuntimeHandlerTableSize = MAX_OPS - MAX_BUILTIN_OPS;

std::array<InterpreterHandler, kRuntimeHandlerTableSize>& runtimeHandlers() {
    static std::array<InterpreterHandler, kRuntimeHandlerTableSize> g{};
    return g;
}

// D4 -- runtime-lowering table. Parallel to the interpreter handler table
// above, indexed by op-minus-RUNTIME_OPS_BEGIN. Populated by
// `registerJitSelfEmitters()` at the end of `initOpRegistry()` ; the
// emitLowerRuntimeOps pass consults it for each runtime op it encounters.
// The byte emitter NEVER reads this table -- lowering runs before byte
// emit, so by the time the dispatcher walks instructions every runtime op
// has been replaced by primitive IR.
std::array<RuntimeOpLowering, kRuntimeHandlerTableSize>& runtimeOpLowerings() {
    static std::array<RuntimeOpLowering, kRuntimeHandlerTableSize> g{};
    return g;
}

// Parallel renderer table, populated together with the lowering table via
// `registerRuntimeOp`. Indexed identically. Used by renderInstr to render
// each runtime op as ONE line of IR text.
std::array<RuntimeOpRenderer, kRuntimeHandlerTableSize>& runtimeOpRenderers() {
    static std::array<RuntimeOpRenderer, kRuntimeHandlerTableSize> g{};
    return g;
}

inline size_t runtimeIndexOf(Op op) {
    return static_cast<size_t>(op) - static_cast<size_t>(RUNTIME_OPS_BEGIN);
}

// ============================================================================
// Handler bodies -- the 10 fused super-instructions
// ============================================================================
//
// The bodies depend on the ExecutionContext fields `executeInstr` uses
// (cpu state, pc, instrIndex, currentFunction, ReturnPoint) and the
// same x64 register constants. They run from the interpreter's default arm
// via the function-pointer table above.

void handle_enter_frame(ExecutionContext& ctx, Instruction& /*instr*/, Interpreter& /*interp*/) {
    // Fused canonical MSVC frame-pointer prologue:
    //   push rbp
    //   sub rsp, stackSize           ; only if stackSize > 0
    //   lea rbp, [rsp + stackSize]
    // Reg-alloc emits callee-saved GPR/XMM saves as MOV-to-slot separately;
    // instr.imm is therefore unused.
    ctx.cpu.gpr[x64::RSP] -= 8;
    *reinterpret_cast<int64_t*>(ctx.cpu.gpr[x64::RSP].val) = ctx.cpu.gpr[x64::RBP];
    size_t sz = ctx.currentFunction ? ctx.currentFunction->stackSize : 0;
    if (sz > 0) {
        ctx.cpu.gpr[x64::RSP] -= static_cast<int64_t>(sz);
    }
    ctx.cpu.gpr[x64::RBP] = ctx.cpu.gpr[x64::RSP] + static_cast<int64_t>(sz);
}

void handle_leave_frame(ExecutionContext& ctx, Instruction& /*instr*/, Interpreter& /*interp*/) {
    // Fused canonical epilogue: mov rsp, rbp; pop rbp; ret. Callee-saved
    // restores are emitted separately by reg-alloc as MOV-from-slot ops in
    // the same block ahead of LEAVE_FRAME.
    ctx.cpu.gpr[x64::RSP] = ctx.cpu.gpr[x64::RBP];
    ctx.cpu.gpr[x64::RBP] = *reinterpret_cast<int64_t*>(ctx.cpu.gpr[x64::RSP].val);
    ctx.cpu.gpr[x64::RSP] += 8;
    Interpreter::doReturn(ctx);
}

// A fused compare-jump is `cmp ; jcc` in one dispatch, and it must leave RFLAGS as
// that pair does: a later block may read them, as peephole-cross-block-cmp's
// successor does when it drops its own identical compare. Branching without
// setting them would leave that reader the flags of some earlier instruction. Flags at `instr.size`, as the plain
// CMP_RI / TEST_RR handlers compute them; the condition through evalCond.
static void fusedCmpJump(ExecutionContext& ctx, const Instruction& instr, Op jcc) {
    setCmpFlags(ctx.cpu, ctx.cpu.gpr[hwIndex(instr.rs1)], instr.fusedCmpImm(), instr.size);
    if (!evalCond(ctx.cpu.flags, jcc)) return;
    ctx.pc = instr.targetBlock;
    ctx.instrIndex = 0;
}

static void fusedTestJump(ExecutionContext& ctx, const Instruction& instr, Op jcc) {
    setLogicFlags(ctx.cpu, ctx.cpu.gpr[hwIndex(instr.rs1)] & ctx.cpu.gpr[hwIndex(instr.rs2)], instr.size);
    if (!evalCond(ctx.cpu.flags, jcc)) return;
    ctx.pc = instr.targetBlock;
    ctx.instrIndex = 0;
}

void handle_cmp_ri_jg(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    fusedCmpJump(ctx, instr, Op::X86_JG);
}

void handle_cmp_ri_jge(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    fusedCmpJump(ctx, instr, Op::X86_JGE);
}

void handle_cmp_ri_jl(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    fusedCmpJump(ctx, instr, Op::X86_JL);
}

void handle_cmp_ri_jle(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    fusedCmpJump(ctx, instr, Op::X86_JLE);
}

void handle_cmp_ri_je(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    fusedCmpJump(ctx, instr, Op::X86_JE);
}

void handle_cmp_ri_jne(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    fusedCmpJump(ctx, instr, Op::X86_JNE);
}

void handle_test_rr_je(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    fusedTestJump(ctx, instr, Op::X86_JE);
}

void handle_test_rr_jne(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    fusedTestJump(ctx, instr, Op::X86_JNE);
}

// ----------------------------------------------------------------------------
// Marker handlers -- 12 IR-pipeline markers / RAII / regalloc scaffolding Ops.
// Mostly no-ops. RETURN throws (CCLowering should have lowered it).
// MOVE_OWNERSHIP does rd = rs1 (runtime semantics == MOV_RR).
// DEBUG_BOUNDS_CHECK runs the index-vs-count check in _DEBUG builds.
// ----------------------------------------------------------------------------

void handle_skip(ExecutionContext& /*ctx*/, Instruction& /*instr*/, Interpreter& /*interp*/) {
    // No-op : NOP, PHI (eliminated by phi-destruction), SPILL/RELOAD (lowered
    // by reg-alloc), ALLOC_LOCALS / STACK_ALLOC / SCOPE_BEGIN / SCOPE_END /
    // CONSUME_SLOT (analysis markers with no runtime effect).
}

void handle_return(ExecutionContext& /*ctx*/, Instruction& /*instr*/, Interpreter& /*interp*/) {
    // CCLowering lowers every RETURN into COPY + X86_RET ahead of execution.
    // Reaching here means a lowering invariant was violated -- abort loudly
    // so the upstream bug surfaces instead of silently mis-executing.
    throw std::runtime_error(
        "Interpreter: RETURN instruction should have been lowered by CCLowering");
}

void handle_switch_br(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    // Multi-target dispatch : read the tag from rs1, linear-scan
    // switchCases for a match, fall to instr.targetBlock (the default)
    // on no match.
    // Compare at instr.size (the scrutinee width) so a negative case value
    // matches: at 64 bits the sign-extended case const (-1 -> 0xFFFF..FFFF)
    // wouldn't equal a zero-extended int scrutinee. Mirrors the width-honoring
    // CMP family. size 0 / >=8 => full 64-bit compare.
    auto atWidth = [](int64_t v, uint8_t sz) -> int64_t {
        if (sz == 0 || sz >= 8) return v;
        uint64_t mask = (1ull << (sz * 8)) - 1;
        return static_cast<int64_t>(static_cast<uint64_t>(v) & mask);
    };
    int64_t tag = atWidth(ctx.cpu.gpr[hwIndex(instr.rs1)], instr.size);
    BasicBlock* target = instr.targetBlock;  // default
    for (const auto& c : instr.switchCases) {
        if (tag == atWidth(c.caseValue, instr.size)) { target = c.target; break; }
    }
    ctx.pc = target;
    ctx.instrIndex = 0;
}

// `--flag callable-liveness`, at execution: the target must be a live CallableInfo AND still
// the one the CALL was emitted for. A freed CallableInfo whose memory now holds another one
// is live again, so liveness alone misses the reuse; the name recorded at emission catches it.
// That name is the qualified one (Instr::call), or the bare mangled name a by-name re-resolve
// left (it binds a module the name does not spell). Only a CALL recorded without a module,
// reused by a same-mangled callable, gets past this -- it never recorded the module it meant.
static void requireCallTargetIntact(const Instruction& instr, const CallableInfo* target,
                                    const char* site) {
    if (!callableLivenessOn()) return;
    requireLiveCallable(target, site);
    if (instr.funcName != qualifiedCallName(target) && instr.funcName != target->mangledName) {
        throw std::runtime_error(std::string(site) + ": CALL emitted for '" + instr.funcName.c_str()
            + "' now targets '" + qualifiedCallName(target).c_str()
            + "' -- its CallableInfo was freed and the memory reused");
    }
}

// The body a direct transfer (CALL, TAIL_JMP) runs, and the ci it runs through --
// which is not always the one the instruction carries. `body` is null when neither
// could produce one; the caller reports that through throwBodyNotLinked.
struct LinkedTarget {
    const CallableInfo* ci;
    Function*           body;
};

static LinkedTarget resolveLinkedTarget(IR& program, const CallableInfo* callable, const char* kind) {
    Function* callee = linkedFunction(callable);
    if (needsBody(callable) && g_materializeImportedFn) {
        // Module compiles skip the eager imported-IR load and materialize
        // per-function on demand; a transfer to an imported function not yet
        // cloned pulls its body here (mirrors the DROP hook). Its own
        // callees materialize the same way on their first transfer.
        callee = g_materializeImportedFn(const_cast<CallableInfo*>(callable));
        serveDbgProbe(kind, callable, callee);
        if (kLazyIrDebug) fprintf(stderr, "[lazy-ir] %s-hook ci(%p) '%s' -> %s\n",
            kind, (const void*)callable, callable->mangledName.c_str(), callee ? "linked" : "STILL-NULL");
    }
    // THE INSTRUCTION MAY CARRY A FOREIGN CallableInfo. Registries are
    // per-Runtime, and a body cloned in from another one keeps the targets its
    // producer resolved -- objects that belong to THAT registry and are linked
    // there, not here. So "this ci has no body" is not the same question as
    // "this program cannot call this function", and asking only the first is
    // how a perfectly present body reads as missing.
    //
    // Re-resolve the SAME (mangled name, module) in the registry actually
    // executing. Only the ci IDENTITY changes; the target is the same name in
    // the same module, so nothing about what runs is being guessed.
    // `serveDestructor` does exactly this for a type's cached `destructor_`, and
    // the DROP path serves both objects for the same reason.
    //
    // AFTER the hook, not before: when a body genuinely has not been cloned yet
    // the hook is the cheaper answer and the one that materializes it. This runs
    // only once the ordinary path has failed, so it costs a lookup on a path
    // that was about to throw.
    //
    // It matters most where the hook is NOT INSTALLED, which is every teardown:
    // the hook lives for the duration of a compile, while `__phorm_fini` runs at
    // process exit and at comptime-child release. A module-level global whose
    // type has both managed fields and a user-written destructor lands exactly
    // there -- its glue calls `destructor@T*` through the producer's ci.
    if (!callee) {
        const CallableInfo* canon =
            program.callables.get(callable->mangledName, callable->module);
        if (canon && canon != callable) {
            callee = linkedFunction(canon);
            if (!callee && needsBody(canon) && g_materializeImportedFn)
                callee = g_materializeImportedFn(const_cast<CallableInfo*>(canon));
            if (callee) callable = canon;
        }
    }
    return {callable, callee};
}

// THE REGISTRY'S OWN ANSWER IS PART OF THE REPORT, because "this ci has no body"
// and "this program cannot call this function" are different claims and only the
// second is a real failure. canonLinked=1 means the re-resolve above did not fire
// and the ci identities disagree for a reason worth finding; canonCi=0 means the
// name is genuinely absent from this registry.
[[noreturn]] static void throwBodyNotLinked(const ExecutionContext& ctx, IR& program,
                                            const CallableInfo* callable, const char* kind) {
    // Not a missing link: the code exists, in an archive only an image links.
    if (callable->inStaticLibrary)
        throw std::runtime_error(std::string(kind) + ": '" + qualifiedCallName(callable).c_str() +
                                 "' is in static library '" + callable->module.c_str() + "', whose "
                                 "code is only in its archive; it cannot run at compile time");
    const CallableInfo* canon = program.callables.get(callable->mangledName, callable->module);
    std::string msg = std::string(kind) + ": function body not linked for '";
    msg += callable->mangledName.c_str();
    msg += "' (module='";
    msg += callable->module.empty() ? "(none)" : callable->module.c_str();
    msg += "') from caller='";
    msg += ctx.currentFunction ? ctx.currentFunction->name.c_str() : "?";
    msg += "' canonCi=";
    msg += canon ? (canon == callable ? "same" : "other") : "absent";
    msg += " canonLinked=";
    msg += canon ? (linkedFunction(canon) ? "1" : "0") : "-";
    // hook=ABSENT: nothing could have materialized it; installed: the serve ran and declined,
    // and the compile trace names why (`[spec] serve outcome=` for this function).
    msg += g_materializeImportedFn ? " hook=installed" : " hook=ABSENT";
    msg += compileTraceWhere();
    throw std::runtime_error(msg);
}

void handle_tail_jmp(ExecutionContext& ctx, Instruction& instr, Interpreter& interp) {
    // TCO transfer. The function's epilogue (CSR-restore +
    // frame-dealloc) has ALREADY run earlier in this block, so RSP now points
    // at the return point + shadow our caller supplied -- exactly the callee's
    // entry frame. Transfer to the callee's entry WITHOUT pushing a new return
    // point or shadow: the callee reuses this frame and its RETURN unwinds
    // straight to OUR caller, so the stack stays O(1) under tail recursion.
    // Args are already homed in the param registers by the preceding MOVs.
    const CallableInfo* callableInfo = instr.callTarget;
    if (!callableInfo) {
        throw std::runtime_error("TAIL_JMP : no callTarget for '" +
                                 std::string(instr.funcName.c_str()) + "'");
    }
    requireCallTargetIntact(instr, callableInfo, "TAIL_JMP");
    if (callableInfo->kind != CallableInfo::ImplKind::FUNCTION) {
        throw std::runtime_error("TAIL_JMP : callee '" +
                                 std::string(instr.funcName.c_str()) +
                                 "' is not a direct Phorm function (TCO only marks those)");
    }
    // Resolve and adopt exactly as CALL does: the target may be a body FOREIGN to
    // this program (materialized into another IR), whose CALLs carry no return
    // points here and whose callTargets name the other registry. A comptime
    // `#run` thunk that returns a `#literal` handler's result is this transfer.
    IR& program = interp.getProgram();
    LinkedTarget target = resolveLinkedTarget(program, callableInfo, "TAIL_JMP");
    if (!target.body) throwBodyNotLinked(ctx, program, callableInfo, "TAIL_JMP");
    Function* callee = interp.adoptForDispatch(const_cast<CallableInfo*>(target.ci), ctx);
    if (!callee) throwBodyNotLinked(ctx, program, target.ci, "TAIL_JMP");
    PROFILE_EXIT(ctx.currentFunction->name);
    PROFILE_ENTER(callee->name);
    ctx.currentFunction = callee;
    ctx.pc = callee->entryBlock;
    ctx.instrIndex = 0;
}

void handle_move_ownership(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    // rd = rs1 ; same runtime as MOV_RR. Drop elaboration tracks ownership
    // transfer through this Op; reg-alloc treats it as a copy.
    ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)];
}

void handle_debug_bounds_check(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
#ifdef _DEBUG
    int64_t index = ctx.cpu.gpr[hwIndex(instr.rs1)];
    int64_t count = instr.imm;
    if (static_cast<uint64_t>(index) >= static_cast<uint64_t>(count)) {
        throw std::runtime_error(
            "Buffer index out of bounds: index=" + std::to_string(index) +
            " but buffer size=" + std::to_string(count));
    }
#else
    (void)ctx; (void)instr;
#endif
}

// ----------------------------------------------------------------------------
// Address sentinels and func-id immediate.
// Each reads program-wide state (globalMemory, rodataMemory, callables) that
// only the Interpreter has access to ; hence the InterpreterHandler
// signature's `Interpreter&` parameter.
// ----------------------------------------------------------------------------

void handle_global_addr(ExecutionContext& ctx, Instruction& instr, Interpreter& interp) {
    auto& globalMemory = interp.getGlobalMemoryMutable();
    // disp is MODULE-LOCAL; resolve base[globalModule] + disp against the
    // unified buffer (dep blocks ++ own block). base[globalModule] = a DEP block's base, authoritative
    // and live in the per-store accumulator (set once by appendDepGlobals); else the program's OWN block
    // base (ownGlobalBase, captured = total dep-block size when the buffer was assembled). One map, one
    // number, one rule -- no per-IR base snapshot to re-sync as the accumulator fills lazily.
    const OpndGlobal& g = operandAs<OpndGlobal>(instr, "a global address");
    const auto& importBase = interp.getProgram().ctx.importBase;
    size_t modBase = interp.ownGlobalBase();
    auto bit = importBase.find(g.module);
    if (bit != importBase.end()) modBase = bit->second;
    const int32_t local = g.offset;
    int64_t offset = static_cast<int64_t>(modBase) + local;
    if (offset < 0 || static_cast<size_t>(offset) >= globalMemory.size()) {
        std::fprintf(stderr, "[INTERP] GLOBAL_ADDR out of bounds: gmod=%s modBase=%zu disp=%d offset=%lld "
                     "globalMemory.size()=%zu func=%s\n",
                     g.module.empty() ? "(none)" : g.module.c_str(), modBase, local,
                     (long long)offset, globalMemory.size(),
                     ctx.currentFunction ? ctx.currentFunction->name.c_str() : "?");
        throw std::runtime_error("Global variable address out of bounds");
    }
    int64_t address = reinterpret_cast<int64_t>(&globalMemory[offset]);
    ctx.cpu.gpr[hwIndex(instr.rd)] = address;
}

void handle_tls_addr(ExecutionContext& ctx, Instruction& instr, Interpreter& interp) {
    // Same (owning module, module-local disp) resolution as GLOBAL_ADDR above,
    // against THIS THREAD's block instead of the shared globals buffer. The
    // block pointer is read fresh on every execution -- see tlsAddrDesc: after
    // a yield this may be a different worker's block, and caching it is the
    // bug the impure descriptor exists to prevent.
    // Defense in depth: compile-pool workers deliberately get no TLS block, so
    // reaching here from inside a backend job would otherwise be a wild read
    // through an unmapped slot rather than a diagnosable error. Comptime access
    // to a threadlocal is already rejected at IRGen, so this asserts a guarantee
    // that should hold by construction.
    if (g_inCompilePoolJob != 0) {
        throw std::runtime_error(
            "TLS_ADDR executed inside a compile-pool job. Pool threads run C++ "
            "backend work and are given no Phorm TLS block by design; a "
            "threadlocal read from one has no instance to name.");
    }

    const OpndTls& t = operandAs<OpndTls>(instr, "a TLS address");
    const auto& tlsBase = interp.getProgram().ctx.tlsBase;
    size_t modBase = interp.getProgram().ctx.importedTlsTotalSize;   // own block base
    auto bit = tlsBase.find(t.module);
    if (bit != tlsBase.end()) modBase = bit->second;

    char* block = static_cast<char*>(phorm_tls_block());
    const size_t blockSize = phorm_tls_block_size();
    const int32_t local = t.offset;
    int64_t offset = static_cast<int64_t>(modBase) + local;
    if (!block || offset < 0 || static_cast<size_t>(offset) >= blockSize) {
        // A null block means this thread never ran the TLS entry hook. That is
        // a spawn-site gap, not a program error -- name it as one, because the
        // alternative is a wild read through an unmapped slot.
        throw std::runtime_error(
            std::string("TLS_ADDR: ") + (block ? "offset out of range" :
            "this thread has no Phorm TLS block (its spawn site never called "
            "phorm_tls_thread_enter)") + " -- tmod="
            + (t.module.empty() ? "(none)" : t.module.c_str())
            + " base=" + std::to_string(modBase)
            + " disp=" + std::to_string(local)
            + " blockSize=" + std::to_string(blockSize)
            + " func=" + (ctx.currentFunction ? ctx.currentFunction->name.c_str() : "?"));
    }
    ctx.cpu.gpr[hwIndex(instr.rd)] = reinterpret_cast<int64_t>(block + offset);
}

void handle_rodata_addr(ExecutionContext& ctx, Instruction& instr, Interpreter& interp) {
    auto& rodataMemory = interp.getRodataMemoryMutable();
    int32_t offset = operandAs<OpndRodata>(instr, "a rodata offset").offset;
    if (offset < 0 || static_cast<size_t>(offset) >= rodataMemory.size()) {
        throw std::runtime_error("Rodata address out of bounds (offset="
            + std::to_string(offset) + " rodataSize=" + std::to_string(rodataMemory.size())
            + " func=" + (ctx.currentFunction ? ctx.currentFunction->name.c_str() : "?") + ")");
    }
    int64_t address = reinterpret_cast<int64_t>(&rodataMemory[offset]);
    ctx.cpu.gpr[hwIndex(instr.rd)] = address;
}

// ----------------------------------------------------------------------------
// CORO_YIELD. The interpreter's coroutine driver loop
// (phorm_coro_resume's run loop in interpreter_runtime.cpp) intercepts
// this Op BEFORE executeInstr's main switch -- it snapshots the
// coroutine's CPU state and swaps back to the caller. So executeInstr
// never sees CORO_YIELD in practice. This handler is registered for
// completeness ; reaching it means the interception site has been
// bypassed (a bug).
// ----------------------------------------------------------------------------
// PREEMPT_CHECK on the main execution path: nothing. An interpreted actor's run loop intercepts
// the op before executeInstr (interpreter_actors.cpp, the same intercept as the CALL form's),
// and code running on no actor is never preempted.
void handle_preempt_check(ExecutionContext& ctx, Instruction& /*instr*/, Interpreter& /*interp*/) {
    interpSetPreemptCheckFlags(ctx.cpu);
}

void handle_actor_slot_load(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    ctx.cpu.gpr[hwIndex(instr.rd)] = phorm_preempt_slot_read(static_cast<int>(instr.imm));
}

void handle_coro_yield(ExecutionContext& /*ctx*/, Instruction& /*instr*/, Interpreter& /*interp*/) {
    throw std::runtime_error(
        "Interpreter: CORO_YIELD reached executeInstr ; the coroutine driver "
        "should have intercepted it before the main switch");
}

// MEM_COPY -- freeze-transparent aggregate value copy. rd = dest address,
// rs1 = src address, imm = byte count. This op exists (rather than IRGen
// emitting unrolled MOV_MR stores) for the freeze provenance barrier:
// phorm_freeze_note_copy reports a byte RELOCATION (propagate any
// recorded relocs, classify nothing), whereas per-slot MOV_MR stores route to
// noteStore which classifies each raw 8-byte value as a pointer -- misreading
// a union's inline chars / uninitialised slack as a bad pointer and rejecting
// the #run capture. Interp copies via phorm_memcpy after noting.
void handle_mem_copy(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    // rd is the scratch temp (JIT-only) ; addresses are rs1=dest, rs2=src.
    void* dst = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.rs1)].val);
    const void* src = reinterpret_cast<const void*>(ctx.cpu.gpr[hwIndex(instr.rs2)].val);
    size_t n = static_cast<size_t>(instr.imm);
    if (phorm_freeze_active())
        phorm_freeze_note_copy(dst, src, n);
    phorm_memcpy(dst, src, n);
}

// MEM_ZERO -- freeze-transparent aggregate zero-fill (the memset analog of
// MEM_COPY). rd = scratch temp (JIT-only), rs1 = dest addr, imm = byte count,
// no rs2. Zeros are never misread as bad pointers, so unlike MEM_COPY there is
// no per-value classification hazard -- but during a #run freeze we still note
// a null store per 8-byte slot to CLEAR any prior class-1 reloc in the range.
// Interp fills via phorm_memset(dst, 0, n).
void handle_mem_zero(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    void* dst = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.rs1)].val);
    size_t n = static_cast<size_t>(instr.imm);
    if (phorm_freeze_active()) {
        for (size_t off = 0; off + 8 <= n; off += 8)
            phorm_freeze_note_store(reinterpret_cast<char*>(dst) + off, nullptr);
    }
    phorm_memset(dst, 0, n);
}

// MEM_FILL -- `rs2` elements of `size` bytes at `rs1`, each the low `size` bytes of
// `rs3`: exactly the stores of the loop it replaced, in order, so a #run freeze notes
// each pointer-width one as the MOV_MR handler would.
void handle_mem_fill(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    const uint8_t sz = instr.size;
    if (sz != 1 && sz != 2 && sz != 4 && sz != 8)
        throw std::runtime_error("MEM_FILL: element size " + std::to_string(sz) +
                                 " is not 1, 2, 4 or 8: " + renderInstr(instr));
    const int64_t dst = ctx.cpu.gpr[hwIndex(instr.rs1)].val;
    const uint64_t n = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs2)].val);
    const int64_t val = ctx.cpu.gpr[hwIndex(instr.rs3)].val;
    const bool freeze = sz == 8 && phorm_freeze_active();
    for (uint64_t k = 0; k < n; ++k) {
        const int64_t addr = dst + static_cast<int64_t>(k * sz);
        storeSized(addr, val, sz);
        if (freeze)
            phorm_freeze_note_store(reinterpret_cast<void*>(addr), reinterpret_cast<void*>(val));
    }
}

// MEM_COPY_N -- `rs3` bytes from `rs2` to `rs1`, the ranges disjoint (the loop idiom forms
// it only behind an overlap check). Freeze-transparent as MEM_COPY: a byte relocation.
void handle_mem_copy_n(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    void* dst = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.rs1)].val);
    const void* src = reinterpret_cast<const void*>(ctx.cpu.gpr[hwIndex(instr.rs2)].val);
    const size_t n = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.rs3)].val);
    if (phorm_freeze_active())
        phorm_freeze_note_copy(dst, src, n);
    phorm_memcpy(dst, src, n);
}

// A DROP never reaches execution: expandDropsToCalls replaces every one with a null check
// and a CALL of the destructor before the backend, and the CALL path dispatches it.
void handle_drop(ExecutionContext& ctx, Instruction& instr, Interpreter& /*interp*/) {
    throw std::runtime_error(std::string("DROP reached the interpreter in '") +
                             (ctx.currentFunction ? ctx.currentFunction->name.c_str() : "(none)") +
                             "': expandDropsToCalls replaces every DROP: " + renderInstr(instr));
}


void handle_func_addr(ExecutionContext& ctx, Instruction& instr, Interpreter& interp) {
    // rd = funcId (dispatch-table index). Both JIT and interpreter CALL_INDIRECT
    // use funcId for dispatch.
    // The target resolved where IR is loaded or linked (interpreter.cpp's clone path,
    // IRGen's cloneAndLink), as a CALL's is; otherwise the canonical name -- the one
    // qualifiedCallName wrote -- names it exactly. A pmod load
    // carries only the name: callTarget is deliberately not serialized.
    const CallableInfo* target = callTargetOf(instr, interp.getProgram().callables);
    if (!target || target->funcId == UINT32_MAX)
        throw std::runtime_error(std::string("Function not found: ") + instr.funcName.c_str());
    ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(target->funcId);
}

// ----------------------------------------------------------------------------
// CALL / CALL_INDIRECT. Phorm function-call orchestration: name
// resolution, ABI-aware arg marshalling, intrinsic / extern (FFI or
// marshal stub) / Phorm-function / NATIVE-extern dispatch. Calls
// out to Interpreter::callJitCode for the JIT-bridge path.
// ----------------------------------------------------------------------------
// Shared post-resolution CALL dispatch: handle_call resolves
// instr.callTarget, handle_call_indirect resolves the funcId in rs1;
// everything after the CallableInfo* is known lives HERE, once. The
// ABI landmines handled here:
//
//   - FLAG_CALL_MANAGES_SHADOW: callJitCode does the SHADOW+overflow
//     ADD internally when managesShadow -- exactly one post-adjust per
//     call. The INTRINSIC arm (no callJitCode) does its own.
//   - Result copy: callJitCode itself routes the return value (XMM_RET
//     for FP, else RAX + the guarded `callResult < NUM_GPRS` copy).
//     No outer copy here: re-copying RAX->callResult after callJitCode
//     would, for an FP-returning native, smash gpr[callResult] with stale
//     RAX (GPR and XMM physreg indices alias 0..15).
//   - g_materializeImportedFn lazy-IR hook on a null FUNCTION body.
//   - instr.returnPoint was stamped once by buildReturnPoints on
//     mainCtx_; the RP push must not rebuild it.
// DYNAMIC clobber-mask audit (PHORM_IPA_CLOBBER + PHORM_VERIFY).
//
// The colourer-side static verifier can only confirm the colourer OBEYED the published
// mask: it reads the same mask, so it agrees by construction and stays silent when the
// mask itself is false. This closes that blind spot from the other end -- snapshot every
// caller-saved register the callee CLAIMS to preserve, run the call, compare after. A
// mismatch names the lying callee and the exact register.
//
// Interpreter-only and gated: the callee runs on the same shared CPUState, so "preserved"
// is directly observable here.
struct ClobberMaskAudit {
    ExecutionContext* ctx = nullptr;
    const CallableInfo* callable = nullptr;
    ISymbol name;
    uint16_t claimPreserved = 0;
    int64_t saved[x64::NUM_GPRS] = {};

    // Coverage counters. A SILENT audit is ambiguous -- it means either "no mask was ever
    // violated" or "the audit never armed on the calls that matter" -- and those demand
    // opposite next steps. Reporting how many calls were seen, how many carried a computed
    // mask, and how many actually claimed a register preserved makes the silence readable.
    static inline std::atomic<uint64_t> seenCalls{0}, withMask{0}, withClaim{0};

    // Set when the audit actually arms, and read by `~Summary` in place of the
    // flag. `~Summary` runs during STATIC DESTRUCTION, where a `Flag` read is a
    // use-after-destroy of another TU's static (an `asBool()` on a `std::variant`
    // that no longer holds a bool).
    //
    // A file-scope `static const bool` initialised from the flag does NOT work
    // either: dynamic static init runs BEFORE `FlagRegistry::init()`, so it
    // aborts with read-before-init. This is set at the first armed call -- the
    // only moment the value is both valid and wanted.
    static inline std::atomic<bool> armed{false};

    ClobberMaskAudit(ExecutionContext& c, const CallableInfo* cal, ISymbol n) {
        static const bool ipaClobber = kIpaClobber.asBool();
        if (!ipaClobber || !phorm_verify::enabled()) return;
        armed.store(true, std::memory_order_relaxed);
        if (!cal || cal->kind != CallableInfo::ImplKind::FUNCTION) return;
        seenCalls.fetch_add(1, std::memory_order_relaxed);
        const Function* fn = InstrAccess::clobberMaskCallee(cal);
        if (!fn) return;
        withMask.fetch_add(1, std::memory_order_relaxed);
        ctx = &c; callable = cal; name = n;
        // NUM_GPRS is size_t, so an int counter is a -Werror=sign-compare break
        // on Linux.
        for (size_t r = 0; r < x64::NUM_GPRS; ++r) {
            if (r == x64::RSP || r == x64::RBP) continue;
            if (!x64::isCallerSaved(static_cast<int8_t>(r))) continue;
            if (fn->clobberMask.contains(physGpr(static_cast<int>(r)))) continue;   // callee admits clobbering it
            claimPreserved |= static_cast<uint16_t>(1u << r);
            saved[r] = c.cpu.gpr[r].val;
        }
        if (claimPreserved) {
            // Printed at ARM time, not at exit: the run being diagnosed segfaults, so a
            // static-destructor summary never prints at all. Capped so a clean run is not
            // flooded.
            if (withClaim.fetch_add(1, std::memory_order_relaxed) < 40)
                fprintf(stderr, "[CLOBBER-ARM] callee '%s' mask=0x%04x claims=0x%04x\n",
                        n.c_str(), fn->clobberMask.fileMask(RegCls::Gpr), (unsigned)claimPreserved);
        }
    }
    ~ClobberMaskAudit() {
        if (!ctx) return;
        // NUM_GPRS is size_t, so an int counter is a -Werror=sign-compare break
        // on Linux.
        for (size_t r = 0; r < x64::NUM_GPRS; ++r) {
            if (!((claimPreserved >> r) & 1u)) continue;
            if (ctx->cpu.gpr[r].val == saved[r]) continue;
            fprintf(stderr,
                    "[CLOBBER-LIE] callee '%s' mask=0x%04x claims gpr%d preserved, but it "
                    "changed across the call (0x%llx -> 0x%llx)\n",
                    name.c_str(), linkedFunction(callable)->clobberMask.fileMask(RegCls::Gpr),
                    (int)r,
                    (unsigned long long)saved[r],
                    (unsigned long long)ctx->cpu.gpr[r].val);
        }
    }

    // Prints once at process exit so a clean run still reports its COVERAGE. Without it a
    // silent audit cannot be distinguished from an audit that never armed.
    struct Summary {
        ~Summary() {
            if (!armed.load(std::memory_order_relaxed)) return;
            fprintf(stderr, "[CLOBBER-AUDIT] interpreted FUNCTION calls=%llu withMask=%llu "
                            "claimingPreservedRegs=%llu\n",
                    (unsigned long long)seenCalls.load(),
                    (unsigned long long)withMask.load(),
                    (unsigned long long)withClaim.load());
        }
    };
    static inline Summary summary{};
};

static void dispatchCallable(ExecutionContext& ctx, Instruction& instr,
                             Interpreter& interp, const CallableInfo* callable,
                             ISymbol debugName, bool isIndirect) {
    IR& program = interp.getProgram();
    const bool managesShadow = instr.hasFlag(FLAG_CALL_MANAGES_SHADOW);
    ClobberMaskAudit maskAudit(ctx, callable, debugName);

    if (isIndirect && callable->kind == CallableInfo::ImplKind::INTRINSIC) {
        // funcId-dispatched intrinsic: buildFromIR stamps the
        // native runtime-helper address on callable->jitCode, called here
        // through the marshal stub. The interp member-fn intrinsicHandler path below
        // is direct-CALL-only (it reads instr.callArgs semantics the
        // indirect form does not carry).
        if (!callable->jitCode) {
            throw std::runtime_error(
                std::string("CALL_INDIRECT: INTRINSIC callable '")
                + callable->mangledName.c_str()
                + "' has no native address registered");
        }
        if (managesShadow) {
            ctx.cpu.gpr[x64::RSP] -= x64::SHADOW_SPACE_SIZE;
        }
        PROFILE_ENTER(debugName);
        interp.callJitCode(ctx, instr, callable->jitCode, managesShadow);
        PROFILE_EXIT(debugName);
        return;
    }

    switch (callable->kind) {
    case CallableInfo::ImplKind::INTRINSIC:
        if (managesShadow) {
            ctx.cpu.gpr[x64::RSP] -= x64::SHADOW_SPACE_SIZE;
        }
        PROFILE_ENTER(debugName);
        (interp.*callable->intrinsicHandler)(ctx, instr);
        PROFILE_EXIT(debugName);
        // Copy result from RAX to callResult register if it's a physical
        // register (0-15). Virtual registers are handled by the COPY
        // instruction emitted by CC lowering.
        //
        // Critical: skip the GPR copy when the result is FP. GPR and
        // XMM physreg indices both occupy 0..15; for `CALL fp_intrinsic ->
        // XMM6`, callResult is 6, which < NUM_GPRS would otherwise
        // smash gpr[6] (== RSI) with stale RAX -- silently corrupting
        // a callee-saved register the caller is relying on.
        if (!instr.isResultFP() && x64::isPhysicalIndex(instr.callResult)) {
            ctx.cpu.gpr[hwIndex(instr.callResult)] =ctx.cpu.gpr[x64::RAX];
        }
        // Same narrow-int return canonicalization callJitCode applies. An
        // intrinsic handler writes RAX through GPReg::set32 (or a raw
        // assignment) from a C++ value whose upper bits carry no meaning --
        // e.g. _actor_select_read's int32_t -1 lands as 0x00000000FFFFFFFF,
        // and `n == -1` at 64 bits is then false.
        Interpreter::canonicalizeCallResult(ctx, instr);
        if (managesShadow) {
            ctx.cpu.gpr[x64::RSP] += x64::SHADOW_SPACE_SIZE +
                instr.overflowBytes();
        }
        break;

    case CallableInfo::ImplKind::EXTERN: {
        ExternFuncInfo* externFunc = callable->externFunc;
        if (!externFunc) {
            throw std::runtime_error("CALL: extern function info missing for '"
                                     + std::string(debugName.c_str()) + "'");
        }

        // Resolve the symbol if not already done
        if (!externFunc->funcPtr) {
            if (!program.callables.resolveExtern(externFunc)) {
                throw std::runtime_error(std::string("CALL: failed to resolve extern symbol '")
                    + externFunc->symbolName.c_str() + "' from library '"
                    + externFunc->libraryPath.c_str() + "'");
            }
        }

        // Call the extern directly via the self-emitted marshal stub, which
        // handles ABI routing (GPR/XMM args, overflow, shadow space). The stub
        // is always present -- self-emitted at init; FASM is a dev-time oracle
        // for inphorm's encoder, never a runtime dependency -- so there is no
        // fallback path.
        if (managesShadow) {
            ctx.cpu.gpr[x64::RSP] -= x64::SHADOW_SPACE_SIZE;
        }
        PROFILE_ENTER(debugName);
        interp.callJitCode(ctx, instr, externFunc->funcPtr, managesShadow);
        PROFILE_EXIT(debugName);
        break;
    }

    case CallableInfo::ImplKind::NATIVE: {
        // A late-bound foreign function whose address never arrived. Its funcId is real and
        // its slot is reserved, so dispatch reaches here normally; only the
        // address is missing. Without this the call would go to address 0.
        // Mirrors the EXTERN arm's "failed to resolve extern symbol" throw, and
        // is the diagnosable twin of the JIT's phorm_unbound_foreign_trap.
        if (!callable->nativeFunc) {
            throw std::runtime_error(
                "CALL: foreign function '" + std::string(debugName.c_str())
                + "' was never bound to an address");
        }
        // Native extern "C" function — call via the marshal stub.
        if (managesShadow) {
            ctx.cpu.gpr[x64::RSP] -= x64::SHADOW_SPACE_SIZE;
        }
        PROFILE_ENTER(debugName);
        // Stash this CALL's IR instruction as the allocation source
        // hint for any phorm_alloc / phorm_free underneath the native
        // function. Covers destructor calls emitted as regular CALL
        // instructions (e.g. storeToLValue's drop-before-reassign
        // path) whose inner phorm_free would otherwise attribute to
        // a transphorm C++ return address the runtime-symbol registry
        // doesn't know about.
        phorm_set_alloc_source_hint(&instr);
        interp.callJitCode(ctx, instr, callable->nativeFunc, managesShadow);
        phorm_set_alloc_source_hint(nullptr);
        PROFILE_EXIT(debugName);
        break;
    }

    case CallableInfo::ImplKind::FUNCTION: {
        // Check for JIT-compiled code first
        if (callable->jitCode) {
            if (managesShadow) {
                ctx.cpu.gpr[x64::RSP] -= x64::SHADOW_SPACE_SIZE;
            }
            JIT_DEBUG_PRINT("Calling JIT-compiled '%s' jitCode=%p callable@%p\n",
                            debugName.c_str(), callable->jitCode, (const void*)callable);
            PROFILE_ENTER(debugName);
            interp.callJitCode(ctx, instr, callable->jitCode, managesShadow);
            JIT_DEBUG_PRINT("Returned from JIT '%s'\n", debugName.c_str());
            PROFILE_EXIT(debugName);
            break;
        }

        const char* kind = isIndirect ? "CALL_INDIRECT" : "CALL";
        LinkedTarget target = resolveLinkedTarget(program, callable, kind);
        if (!target.body) throwBodyNotLinked(ctx, program, callable, kind);
        callable = target.ci;

        // `callee` (from ci->function) may be FOREIGN to this program -- an
        // imported body, or one built in another Runtime. buildReturnPoints'
        // guard skips foreign bodies, so their internal CALLs carry null
        // returnPoints -> mis-return. Adopt+stamp it into this program (and cache
        // on the ci) the first time it is dispatched in this ctx; O(1) thereafter.
        Function* callee = interp.adoptForDispatch(const_cast<CallableInfo*>(callable), ctx);

        // Marshal the register args from callArgs into their ABI param
        // registers. Overflow args are already on the stack -- CC lowering
        // emitted PUSH instructions for them before this CALL.
        //
        // Route the target register through x64::abiClassifyArgs -- the ONE
        // placement authority both call sides agree on -- NOT a positional
        // PARAM_REG[i]/XMM_PARAM_REG[i] map. The positional form is correct
        // only on Win64's shared-slot ABI (arg i -> slot i in whichever class);
        // on SysV integer and FP args fill INDEPENDENT sequences (RDI.. vs
        // XMM0..), so a mixed-class arg list (e.g. bounce(struct, ptr, f,f,f))
        // would land every FP arg in the wrong XMM register. A hidden sret
        // pointer, when present, is already callArgs[0] (a leading GPR arg), so
        // classifying with hasSret=false places it correctly on both ABIs.
        if (instr.callArgs.size() > instr.callArgTypes.size()) {
            throw std::runtime_error("CALL: callArgs.size() > callArgTypes.size()");
        }
        {
            const size_t nArgs = instr.callArgs.size();
            const size_t n = nArgs < 64 ? nArgs : 64;
            bool isFP[64];
            for (size_t i = 0; i < n; ++i)
                isFP[i] = (instr.xmmArgMask & (1u << i)) != 0;
            x64::AbiArgPlacement place[64];
            x64::abiClassifyArgs(isFP, n, /*hasSret=*/false, place);
            for (size_t i = 0; i < n; ++i) {
                if (place[i].reg < 0) continue;   // stack-passed: emitted as PUSH
                if (place[i].isFP)
                    ctx.cpu.vec[place[i].reg] = ctx.cpu.vec[hwIndex(instr.callArgs[i])];
                else
                    ctx.cpu.gpr[place[i].reg] = ctx.cpu.gpr[hwIndex(instr.callArgs[i])];
            }
        }

        // The tail-call flag is ignored here: a normal call is made.
        if (instr.isTailCall()) {
            DEEP_LOG("CALL (tail): ignoring tail call flag, using normal call");
        }

        // Allocate shadow space if managed by this CALL
        if (managesShadow) {
            ctx.cpu.gpr[x64::RSP] -= x64::SHADOW_SPACE_SIZE;
        }

        // Invariant: a CALL carries a real return point. Every dispatch (CALL and
        // TAIL_JMP) goes through adoptForDispatch, which builds them, so a null
        // here means a body was entered without it. Never the synthetic-call
        // sentinel (that is pushed directly, not via a CALL instr); pushing it
        // would mis-return (the RET reads it as the sentinel and returns early).
        if (instr.returnPoint == nullptr) {
            throw std::runtime_error(
                std::string("CALL: unstamped return point for '")
                + (ctx.currentFunction ? ctx.currentFunction->name.c_str() : "?")
                + "' -> '" + (callee ? callee->name.c_str() : "?")
                + "' (return-point stamping gap)");
        }

        // Push return point pointer (8 bytes). stackCleanup was
        // stamped at buildReturnPoints() time — ReturnPoint is
        // immutable during execution.
        ctx.cpu.gpr[x64::RSP] -= 8;
        if (kMacroDebug) {
            uintptr_t rpu = reinterpret_cast<uintptr_t>(instr.returnPoint);
            bool bad = instr.returnPoint != nullptr && (rpu < 0x10000 || (rpu >> 47) != 0);
            // Flag a null RP too: an unstamped CALL mis-returns (adoptForDispatch is the guard).
            const char* rpNote = instr.returnPoint == nullptr ? "  <<< NULL RP (UNSTAMPED)"
                               : bad ? "  <<< POISONED RP AT PUSH" : "";
            MACRO_LOG("CALL-push caller='%s' callee='%s' instr.returnPoint=%p rsp=%llx%s",
                      ctx.currentFunction ? ctx.currentFunction->name.c_str() : "?",
                      callee->name.c_str(), (void*)instr.returnPoint,
                      (unsigned long long)ctx.cpu.gpr[x64::RSP].val, rpNote);
        }
        // Before the store: an exhausted stack would take it 8 bytes below the buffer.
        ctx.callStack.requireInBounds(ctx.cpu.gpr[x64::RSP], "CALL");
        *reinterpret_cast<ReturnPoint**>(ctx.cpu.gpr[x64::RSP].val) = instr.returnPoint;
        ctx.callChain.push_back(instr.returnPoint);

        DEEP_LOG("CALL " << callee->name.c_str()
                 << " RSP=" << std::hex << ctx.cpu.gpr[x64::RSP] << std::dec);

        // Jump to callee
        PROFILE_ENTER(callee->name);
        ctx.currentFunction = callee;
        ctx.pc = callee->entryBlock;
        ctx.instrIndex = 0;
        break;
    }

    case CallableInfo::ImplKind::IR_OP:
        throw std::runtime_error("CALL: IR_OP cannot be called directly");

    case CallableInfo::ImplKind::GENERIC:
        throw std::runtime_error("CALL: GENERIC cannot be called directly");
    }
}

void handle_call(ExecutionContext& ctx, Instruction& instr, Interpreter& interp) {
    const CallableInfo* callableInfo = instr.callTarget;
    if (!callableInfo) {
        throw std::runtime_error("CALL: no callTarget for '"
                                 + std::string(instr.funcName.c_str()) + "' in '"
                                 + std::string(ctx.currentFunction
                                                   ? ctx.currentFunction->name.c_str() : "?")
                                 + "' (module '"
                                 + std::string(ctx.currentFunction
                                                   ? ctx.currentFunction->module.c_str() : "?")
                                 + "')");
    }
    requireCallTargetIntact(instr, callableInfo, "CALL");
    dispatchCallable(ctx, instr, interp, callableInfo, instr.funcName, false);
}

void handle_call_indirect(ExecutionContext& ctx, Instruction& instr, Interpreter& interp) {
    // Call through funcId stored in rs1 (dispatch table index)
    uint32_t funcId = static_cast<uint32_t>(ctx.cpu.gpr[hwIndex(instr.rs1)]);
    const CallableInfo* callable = interp.getProgram().callables.getByFuncId(funcId);
    if (!callable) {
        throw std::runtime_error("Invalid funcId in CALL_INDIRECT: " + std::to_string(funcId));
    }
    // Actor code reaches the charging version.
    if (instr.hasFlag(FLAG_ACTOR_DISPATCH) && callable->actorCharging) callable = callable->actorCharging;
    dispatchCallable(ctx, instr, interp, callable, callable->mangledName, true);
}

// ============================================================================
// InstrDesc factories
// ============================================================================
//
// One per runtime Op: mnemonic + classification flags + SelfEmitKind. The default-
// initialised `InstrDesc{}` zeroes everything (no side effects, not pure, no
// implicit operand reads or clobbers); we override only the columns the
// fused op actually needs.

static InstrDesc makeKindDesc(const char* mnemonic, bool has_side_effects, bool is_pure,
                              bool is_no_def, SelfEmitKind kind) {
    InstrDesc d{};
    d.mnemonic         = mnemonic;
    d.has_side_effects = has_side_effects;
    d.is_pure          = is_pure;
    d.is_no_def        = is_no_def;
    d.self_emit_kind   = kind;
    return d;
}

InstrDesc makeFusedDesc(const char* mnemonic,
                        bool has_side_effects,
                        bool is_no_def) {
    // INVARIANT_VIOLATION : the JIT byte emitter must never see a fused op
    // (the fuse pass runs interpreter-side only; the CFG pipeline produces
    // only primitive IR). If a fused op leaks into JIT, the encoder aborts
    // and surfaces the upstream gating bug rather than silently
    // mis-encoding.
    return makeKindDesc(mnemonic, has_side_effects, false, is_no_def,
                        SelfEmitKind::INVARIANT_VIOLATION);
}

// SKIP-class factory. The JIT byte emitter dispatches on
// `self_emit_kind = SelfEmitKind::SKIP` and emits nothing ; the interpreter
// dispatches through the runtime handler table.
InstrDesc makeSkipDesc(const char* mnemonic,
                       bool has_side_effects,
                       bool is_pure,
                       bool is_no_def) {
    return makeKindDesc(mnemonic, has_side_effects, is_pure, is_no_def, SelfEmitKind::SKIP);
}

// Runtime-emitter-dispatched factory. Same INVARIANT_VIOLATION self_emit_
// kind as fused Ops, but the byte-emit dispatcher routes them through
// runtimeOpEmitters() before the static switch can hit the abort path.
InstrDesc makeRuntimeEmitDesc(const char* mnemonic,
                              bool has_side_effects,
                              bool is_pure,
                              bool is_no_def) {
    return makeKindDesc(mnemonic, has_side_effects, is_pure, is_no_def,
                        SelfEmitKind::INVARIANT_VIOLATION);
}

InstrDesc enterFrameDesc()   { return makeFusedDesc("ENTER_FRAME",  /*side*/true,  /*no_def*/true); }
InstrDesc leaveFrameDesc()   {
    InstrDesc d = makeFusedDesc("LEAVE_FRAME",  /*side*/true,  /*no_def*/true);
    // LEAVE_FRAME implicitly reads RAX (return value being preserved through
    // the epilogue) and RBP (frame pointer being moved back into RSP).
    // Liveness/regalloc need this to keep RAX from being killed too early
    // ahead of the epilogue.
    d.implicit_uses = {physGpr(x64::RAX), physGpr(x64::RBP)};
    return d;
}
InstrDesc cmpRiJgDesc()      { return makeFusedDesc("CMP_RI_JG",    /*side*/true,  /*no_def*/true); }
InstrDesc cmpRiJgeDesc()     { return makeFusedDesc("CMP_RI_JGE",   /*side*/true,  /*no_def*/true); }
InstrDesc cmpRiJlDesc()      { return makeFusedDesc("CMP_RI_JL",    /*side*/true,  /*no_def*/true); }
InstrDesc cmpRiJleDesc()     { return makeFusedDesc("CMP_RI_JLE",   /*side*/true,  /*no_def*/true); }
InstrDesc cmpRiJeDesc()      { return makeFusedDesc("CMP_RI_JE",    /*side*/true,  /*no_def*/true); }
InstrDesc cmpRiJneDesc()     { return makeFusedDesc("CMP_RI_JNE",   /*side*/true,  /*no_def*/true); }
InstrDesc testRrJeDesc()     { return makeFusedDesc("TEST_RR_JE",   /*side*/true,  /*no_def*/true); }
InstrDesc testRrJneDesc()    { return makeFusedDesc("TEST_RR_JNE",  /*side*/true,  /*no_def*/true); }

// SKIP-class factories. PHI / SPILL / RELOAD define a register; the rest are
// no-def. MOVE_OWNERSHIP also defines one but is built below: it emits a real move.
InstrDesc nopDesc()              { return makeSkipDesc("NOP",                /*side*/false, /*pure*/true,  /*no_def*/true); }
InstrDesc phiDesc()              { return makeSkipDesc("PHI",                /*side*/true,  /*pure*/false, /*no_def*/false); }
InstrDesc spillDesc()            { return makeSkipDesc("SPILL",              /*side*/true,  /*pure*/false, /*no_def*/false); }
InstrDesc reloadDesc()           { return makeSkipDesc("RELOAD",             /*side*/true,  /*pure*/false, /*no_def*/false); }
InstrDesc returnDesc()           { return makeSkipDesc("RETURN",             /*side*/true,  /*pure*/false, /*no_def*/true); }
InstrDesc allocLocalsDesc()      { return makeSkipDesc("ALLOC_LOCALS",       /*side*/true,  /*pure*/false, /*no_def*/true); }
InstrDesc stackAllocDesc()       { return makeSkipDesc("STACK_ALLOC",        /*side*/true,  /*pure*/false, /*no_def*/true); }
InstrDesc scopeBeginDesc()       { return makeSkipDesc("SCOPE_BEGIN",        /*side*/true,  /*pure*/false, /*no_def*/true); }
InstrDesc scopeEndDesc()         { return makeSkipDesc("SCOPE_END",          /*side*/true,  /*pure*/false, /*no_def*/true); }
InstrDesc consumeSlotDesc()      { return makeSkipDesc("CONSUME_SLOT",       /*side*/true,  /*pure*/false, /*no_def*/true); }
InstrDesc debugBoundsCheckDesc() { return makeSkipDesc("DEBUG_BOUNDS_CHECK", /*side*/true,  /*pure*/false, /*no_def*/true); }
// MOVE_OWNERSHIP IS A REGISTER MOVE, NOT A MARKER, and has to emit one whenever
// the allocator hands rd and rs1 different registers: the interpreter's handler
// implements rd = rs1, and the register allocator treats it as a real def and a
// real use (`no_def=false`). Emitted as zero bytes, the value would never move
// whenever coalescing did NOT unify rd and rs1 -- e.g. `push(t.items, move(s))`, a
// by-value struct parameter moved into an array reached through a POINTER
// parameter's field, where `push` would receive the container in place of the
// element. JIT only: the interpreter runs the handler.
//
// MOV_COALESCE rather than a plain move because it ELIDES the self-move case
// (rd == rs1), which is what coalescing produces nearly always -- so the common
// case still emits zero bytes.
InstrDesc moveOwnershipDesc() {
    InstrDesc d{};
    d.mnemonic         = "MOVE_OWNERSHIP";
    d.has_side_effects = true;
    d.is_pure          = false;
    d.is_no_def        = false;
    d.self_emit_kind   = SelfEmitKind::MOV_COALESCE;
    return d;
}
// Multi-target dispatch terminator. side_effects=true (control flow),
// pure=false, no_def=true (the op uses rs1 as the tag, doesn't write rd).
// Lowered to native compare-chain at codegen-emit time. The interpreter
// handler is wired below with the other runtime-registered terminators.
InstrDesc switchBrDesc()         { return makeSkipDesc("SWITCH_BR",          /*side*/true,  /*pure*/false, /*no_def*/true); }
// TAIL_JMP : a no-def block terminator that the JIT lowers (runtime-emit) to a
// jmp to the callee entry ; the interp routes it through handle_tail_jmp. Its
// param-register uses are classified bespoke alongside CALL in operand-shape
// (per-instance by arg count), not via a static implicit-use mask here.
InstrDesc tailJmpDesc()          { return makeRuntimeEmitDesc("TAIL_JMP",     /*side*/true,  /*pure*/false, /*no_def*/true); }

// Address sentinels and func-id immediate: side_effects=false, pure=true.
InstrDesc globalAddrDesc() { return makeRuntimeEmitDesc("GLOBAL_ADDR", /*side*/false, /*pure*/true, /*no_def*/false); }

// TLS_ADDR is side-effecting and IMPURE, unlike its GLOBAL_ADDR twin, and that
// is the single mechanism keeping it correct rather than a conservative
// nicety. An actor fiber can yield and resume on a DIFFERENT worker, and
// `threadlocal` follows the worker -- so the address is only valid until the
// next may-suspend point, and the TCB read has to happen again at each access.
// Marking it pure would let LICM hoist it out of a loop that yields, AvailableExprs
// CSE it across a call, and DCE treat a repeat read as redundant; every one of
// those produces a stale pointer into the PREVIOUS worker's block.
//
// Two places must therefore NOT be touched, and both are deliberate omissions:
//   - AvailableExprsAnalysis::exprKey hard-excludes GLOBAL_ADDR / RODATA_ADDR /
//     FUNC_ADDR even though they are pure. Do NOT add TLS_ADDR there. Impurity
//     already keeps it out, and listing it twice would let that hard-exclude
//     silently cover for this purity column being flipped by mistake -- exactly
//     the regression a test should catch instead.
//   - cseNullaryImmDefs' block-local whitelist. Never add TLS_ADDR. Even
//     block-local CSE is unsound across a may-suspend CALL in the same block,
//     so no keying scheme rescues it: the hazard is the yield, not the key.
InstrDesc tlsAddrDesc()    { return makeRuntimeEmitDesc("TLS_ADDR",    /*side*/true,  /*pure*/false, /*no_def*/false); }
InstrDesc rodataAddrDesc() { return makeRuntimeEmitDesc("RODATA_ADDR", /*side*/false, /*pure*/true, /*no_def*/false); }
InstrDesc funcAddrDesc()   { return makeRuntimeEmitDesc("FUNC_ADDR",   /*side*/false, /*pure*/true, /*no_def*/false); }

// DROP. Full caller-saved clobber call (drops to the dtor): side_effects=true,
// full clobber, writes flags, rd is a USE not a DEF (the value being destroyed).
// The runtime emitter does the byte work ; only the classification flags need to carry.
InstrDesc dropDesc() {
    // is_no_def=false : DROP's clobber-call shape is what regalloc tracks as
    // the "def" for liveness purposes.
    InstrDesc d = makeRuntimeEmitDesc("DROP", /*side*/true, /*pure*/false, /*no_def*/false);
    d.is_full_clobber_call = true;
    d.clobbers       = x64::kCallerSavedRegs;
    d.opcode_flag_defs = rflag::ALL;            // writes RFLAGS through the dtor call
    d.is_rd_use      = true;           // rd is the value being destroyed (USE)
    return d;
}

// PREEMPT_CHECK. What matters is what this does NOT declare: no is_full_clobber_call, no
// gpr / xmm clobbers -- the expansion preserves every register, so the allocator keeps values
// live across the check instead of spilling them (a CALL would spill a YMM and issue
// vzeroupper at every loop head). It writes the flags (the
// inline `sub` and `cmp`), and it is side-effecting and impure because it may yield, which is
// also what keeps it out of LICM, CSE and DCE; entersOtherCode makes it a memory barrier.
InstrDesc preemptCheckDesc() {
    InstrDesc d = makeRuntimeEmitDesc("PREEMPT_CHECK", /*side*/true, /*pure*/false, /*no_def*/true);
    d.opcode_flag_defs = rflag::ALL;
    return d;
}

// ACTOR_SLOT_LOAD: side-effecting and impure, as TLS_ADDR: the slot's value changes across any
// call that may switch fibers, so it may not be hoisted, shared or dropped. No flags.
InstrDesc actorSlotLoadDesc() {
    return makeRuntimeEmitDesc("ACTOR_SLOT_LOAD", /*side*/true, /*pure*/false, /*no_def*/false);
}

// CORO_YIELD. Same caller-saved clobber shape as DROP but with no
// rd USE and is_no_def=true.
InstrDesc coroYieldDesc() {
    InstrDesc d = makeRuntimeEmitDesc("CORO_YIELD", /*side*/true, /*pure*/false, /*no_def*/true);
    d.is_full_clobber_call = true;
    d.clobbers       = x64::kCallerSavedRegs;
    d.opcode_flag_defs = rflag::ALL;            // call writes RFLAGS
    return d;
}

// CALL / CALL_INDIRECT. Phorm function calls. Full caller-saved
// clobber, writes RFLAGS.
InstrDesc callDesc() {
    InstrDesc d = makeRuntimeEmitDesc("CALL", /*side*/true, /*pure*/false, /*no_def*/false);
    d.is_full_clobber_call = true;
    d.clobbers       = x64::kCallerSavedRegs;
    d.opcode_flag_defs = rflag::ALL;
    return d;
}
InstrDesc callIndirectDesc() {
    InstrDesc d = makeRuntimeEmitDesc("CALL_INDIRECT", /*side*/true, /*pure*/false, /*no_def*/false);
    d.is_full_clobber_call = true;
    d.clobbers       = x64::kCallerSavedRegs;
    d.opcode_flag_defs = rflag::ALL;
    // CALL_INDIRECT's rs1 holds the funcId at call time. It is consumed BEFORE
    // the call executes, so -- like any indirect-call target in a production
    // compiler -- it belongs in a CALLER-saved reg, NOT forced to callee-saved.
    // The dispatch is `mov r11, tableBase ; mov r10, [r11+rs1*8] ; call r10`
    // (emit_lower_runtime_ops lower_call_indirect), and CC-lowering marshals the
    // call's args into the param regs just before it. So the funcId must avoid
    // only: R11 (written by the tableBase mov BEFORE rs1 is read) and the param
    // regs (an arg-marshal MOV would smash it). RAX and R10 are safe -- nothing
    // writes RAX before the read, and `mov r10, [r11+rs1*8]` reads rs1 as the
    // index before overwriting r10, so the funcId may live in R10 (the colourer
    // parks it there; the parallel-copy cycle-break already excludes it).
    //
    // Forbidding every caller-saved register would force the funcId into the
    // callee-saved pool, which colours on Win64 (7 callee-saved) but exhausts
    // SysV's 5.
    PhysRegSet funcIdForbid = {physGpr(x64::R11)};
    for (size_t i = 0; i < x64::NUM_PARAM_REGS; ++i) funcIdForbid.add(physGpr(x64::PARAM_REG[i]));
    d.rs1_forbidden = funcIdForbid;
    return d;
}

// MEM_COPY -- freeze-transparent aggregate copy. lower_mem_copy expands it to
// unrolled load/store pairs which need a scratch GPR for the load->store temp.
// Rather than hand-reserve a physreg, the scratch is a normal VIRTUAL register:
// rd = scratch temp (a DEF the allocator colors), rs1 = dest addr, rs2 = src
// addr (both USES). The allocator picks a free reg for rd distinct from the
// address operands -- exactly what virtual registers are for. side_effects=true
// keeps DCE from removing it despite rd being otherwise-dead.
// An XMM scratch is a vector register below 16: the Vec128 tier's 8- and 4-byte pieces are
// vmovsd / vmovss, which have no EVEX form (a 24-byte copy's scratch in xmm16 was refused by
// the encoder: the robots engine's boxBox under contraction).
InstrDesc memCopyDesc() {
    InstrDesc d = makeRuntimeEmitDesc("MEM_COPY", /*side*/true, /*pure*/false, /*no_def*/false);
    d.rd_forbidden = inphorm::evexOnlyVecRegs();
    return d;
}

// MEM_ZERO -- freeze-transparent aggregate zero-fill. Same VIRTUAL-scratch
// rationale as MEM_COPY: rd = scratch temp (a DEF the allocator colors), rs1 =
// dest addr (USE), imm = byte count, no rs2. side_effects=true keeps DCE from
// removing it despite rd being otherwise-dead. Its XMM scratch is below 16 as MEM_COPY's
// (vxorps and the vmovsd / vmovss pieces are VEX only).
InstrDesc memZeroDesc() {
    InstrDesc d = makeRuntimeEmitDesc("MEM_ZERO", /*side*/true, /*pure*/false, /*no_def*/false);
    d.rd_forbidden = inphorm::evexOnlyVecRegs();
    return d;
}

// MEM_FILL -- rs1 = dest addr, rs2 = element count, rs3 = value (all USEs), size =
// element width. It writes memory and defines nothing.
InstrDesc memFillDesc() {
    return makeRuntimeEmitDesc("MEM_FILL", /*side*/true, /*pure*/false, /*no_def*/true);
}

// MEM_COPY_N -- rs1 = dest addr, rs2 = src addr, rs3 = byte count (all USEs). It reads
// and writes memory and defines nothing.
InstrDesc memCopyNDesc() {
    return makeRuntimeEmitDesc("MEM_COPY_N", /*side*/true, /*pure*/false, /*no_def*/true);
}

void registerOne(Op& slot, InstrDesc d, InterpreterHandler h) {
    slot = registerInstr(d);
    runtimeHandlers()[runtimeIndexOf(slot)] = h;
}

} // namespace

// ============================================================================
// Public API
// ============================================================================

void initOpRegistry() {
    // Serialize the whole function: it populates PROCESS-GLOBAL tables (OpRegistry's static Op IDs +
    // the runtime-instr / handler / lowering vectors). The parallel-first compile driver births many
    // Runtimes CONCURRENTLY (each ctor calls in here), so without this two racing first-callers both
    // fall through the state guard below and push_back into the same global vectors at once -- an
    // ASan container-overflow / heap corruption. The mutex keeps the fast-path skip and the test
    // reset/re-register path (resetRuntimeInstrs) intact; it is uncontended after the first init.
    static std::mutex initMutex;
    std::lock_guard<std::mutex> initLock(initMutex);

    // State-based guard. The Runtime constructor calls in here on first
    // construction; subsequent Runtime instances (conphorm's per-test
    // Runtimes, module compiles) re-enter and skip the work. Tests that call
    // `resetRuntimeInstrs()` for the inphorm extension-point unit tests blow
    // the table away, leaving OpRegistry's cached IDs pointing at empty
    // slots ; those tests must call `initOpRegistry()` again afterwards, and
    // we want that second call to actually re-register. So : skip iff the table
    // is already fully registered, witnessed by LEAVE_FRAME being mapped.
    //
    // NOT ENTER_FRAME: it is the FIRST runtime op, so its real id is
    // RUNTIME_OPS_BEGIN + 0 == MAX_BUILTIN_OPS == Op::NUM_OPS -- byte-identical to
    // the "unset" sentinel, so a guard on it would never skip: every Runtime ctor
    // would reset + re-register the process-global table, and a desc() on another
    // thread would land in the momentarily-empty table. LEAVE_FRAME is the SECOND
    // op (id RUNTIME_OPS_BEGIN+1), which can never alias the sentinel, so it cleanly
    // distinguishes a live registration from a reset one.
    if (OpRegistry::LEAVE_FRAME != Op::NUM_OPS &&
        numRuntimeInstrs() >
            static_cast<size_t>(OpRegistry::LEAVE_FRAME) -
                static_cast<size_t>(RUNTIME_OPS_BEGIN)) {
        return;
    }

    // Reset every cached ID to the sentinel before re-registering, so that
    // a half-populated table (e.g. test_instr_register left 1-2 dummy slots)
    // can't be confused for a live state.
    OpRegistry::ENTER_FRAME       = Op::NUM_OPS;
    OpRegistry::LEAVE_FRAME       = Op::NUM_OPS;
    OpRegistry::CMP_RI_JG         = Op::NUM_OPS;
    OpRegistry::CMP_RI_JGE        = Op::NUM_OPS;
    OpRegistry::CMP_RI_JL         = Op::NUM_OPS;
    OpRegistry::CMP_RI_JLE        = Op::NUM_OPS;
    OpRegistry::CMP_RI_JE         = Op::NUM_OPS;
    OpRegistry::CMP_RI_JNE        = Op::NUM_OPS;
    OpRegistry::TEST_RR_JE        = Op::NUM_OPS;
    OpRegistry::TEST_RR_JNE       = Op::NUM_OPS;
    OpRegistry::NOP               = Op::NUM_OPS;
    OpRegistry::PHI               = Op::NUM_OPS;
    OpRegistry::SPILL             = Op::NUM_OPS;
    OpRegistry::RELOAD            = Op::NUM_OPS;
    OpRegistry::RETURN            = Op::NUM_OPS;
    OpRegistry::ALLOC_LOCALS      = Op::NUM_OPS;
    OpRegistry::STACK_ALLOC       = Op::NUM_OPS;
    OpRegistry::SCOPE_BEGIN       = Op::NUM_OPS;
    OpRegistry::SCOPE_END         = Op::NUM_OPS;
    OpRegistry::CONSUME_SLOT      = Op::NUM_OPS;
    OpRegistry::DEBUG_BOUNDS_CHECK = Op::NUM_OPS;
    OpRegistry::MOVE_OWNERSHIP    = Op::NUM_OPS;
    OpRegistry::DROP              = Op::NUM_OPS;
    OpRegistry::CORO_YIELD        = Op::NUM_OPS;
    OpRegistry::CALL              = Op::NUM_OPS;
    OpRegistry::CALL_INDIRECT     = Op::NUM_OPS;
    OpRegistry::GLOBAL_ADDR       = Op::NUM_OPS;
    OpRegistry::TLS_ADDR          = Op::NUM_OPS;
    OpRegistry::PREEMPT_CHECK     = Op::NUM_OPS;
    OpRegistry::ACTOR_SLOT_LOAD   = Op::NUM_OPS;
    OpRegistry::RODATA_ADDR       = Op::NUM_OPS;
    OpRegistry::FUNC_ADDR         = Op::NUM_OPS;
    OpRegistry::SWITCH_BR         = Op::NUM_OPS;
    OpRegistry::TAIL_JMP          = Op::NUM_OPS;
    OpRegistry::MEM_COPY          = Op::NUM_OPS;
    OpRegistry::MEM_ZERO          = Op::NUM_OPS;
    OpRegistry::MEM_FILL          = Op::NUM_OPS;
    OpRegistry::MEM_COPY_N        = Op::NUM_OPS;
    resetRuntimeInstrs();
    runtimeOpLowerings().fill(nullptr);
    runtimeOpRenderers().fill(nullptr);
    opshape::clearOperandShapeCache();

    // Registration order pins the runtime IDs. Reorder => cached pmod IR
    // becomes meaningless (Op values mismatch). The pmod compiler-hash
    // check catches any reorder as a compiler-binary change.
    registerOne(OpRegistry::ENTER_FRAME, enterFrameDesc(),  handle_enter_frame);
    registerOne(OpRegistry::LEAVE_FRAME, leaveFrameDesc(),  handle_leave_frame);
    registerOne(OpRegistry::CMP_RI_JG,   cmpRiJgDesc(),     handle_cmp_ri_jg);
    registerOne(OpRegistry::CMP_RI_JGE,  cmpRiJgeDesc(),    handle_cmp_ri_jge);
    registerOne(OpRegistry::CMP_RI_JL,   cmpRiJlDesc(),     handle_cmp_ri_jl);
    registerOne(OpRegistry::CMP_RI_JLE,  cmpRiJleDesc(),    handle_cmp_ri_jle);
    registerOne(OpRegistry::CMP_RI_JE,   cmpRiJeDesc(),     handle_cmp_ri_je);
    registerOne(OpRegistry::CMP_RI_JNE,  cmpRiJneDesc(),    handle_cmp_ri_jne);
    registerOne(OpRegistry::TEST_RR_JE,  testRrJeDesc(),    handle_test_rr_je);
    registerOne(OpRegistry::TEST_RR_JNE, testRrJneDesc(),   handle_test_rr_jne);

    // SKIP-class IR-pipeline markers / RAII / regalloc scaffolding.
    registerOne(OpRegistry::NOP,                nopDesc(),              handle_skip);
    registerOne(OpRegistry::PHI,                phiDesc(),              handle_skip);
    registerOne(OpRegistry::SPILL,              spillDesc(),            handle_skip);
    registerOne(OpRegistry::RELOAD,             reloadDesc(),           handle_skip);
    registerOne(OpRegistry::RETURN,             returnDesc(),           handle_return);
    registerOne(OpRegistry::ALLOC_LOCALS,       allocLocalsDesc(),      handle_skip);
    registerOne(OpRegistry::STACK_ALLOC,        stackAllocDesc(),       handle_skip);
    registerOne(OpRegistry::SCOPE_BEGIN,        scopeBeginDesc(),       handle_skip);
    registerOne(OpRegistry::SCOPE_END,          scopeEndDesc(),         handle_skip);
    registerOne(OpRegistry::CONSUME_SLOT,       consumeSlotDesc(),      handle_skip);
    registerOne(OpRegistry::DEBUG_BOUNDS_CHECK, debugBoundsCheckDesc(), handle_debug_bounds_check);
    registerOne(OpRegistry::MOVE_OWNERSHIP,     moveOwnershipDesc(),    handle_move_ownership);

    // Phorm runtime concept Ops. Interpreter handlers live here ;
    // byte-emit handlers live in jit_emitter_self.cpp and are wired into
    // runtimeOpEmitters by `registerJitSelfEmitters()` below, after all the
    // Op IDs are assigned.
    //
    // GLOBAL_ADDR / RODATA_ADDR / FUNC_ADDR -- address sentinels + func-id
    // immediate. DROP -- RAII cleanup. CORO_YIELD -- coroutine yield (the
    // interpreter handler is throw-on-arrival ; the coroutine driver
    // intercepts this Op before executeInstr's main switch). CALL /
    // CALL_INDIRECT -- Phorm function-call orchestration.
    registerOne(OpRegistry::GLOBAL_ADDR,   globalAddrDesc(),   handle_global_addr);
    registerOne(OpRegistry::RODATA_ADDR,   rodataAddrDesc(),   handle_rodata_addr);
    registerOne(OpRegistry::FUNC_ADDR,     funcAddrDesc(),     handle_func_addr);
    registerOne(OpRegistry::DROP,          dropDesc(),         handle_drop);
    registerOne(OpRegistry::CORO_YIELD,    coroYieldDesc(),    handle_coro_yield);
    registerOne(OpRegistry::CALL,          callDesc(),         handle_call);
    registerOne(OpRegistry::CALL_INDIRECT, callIndirectDesc(), handle_call_indirect);
    registerOne(OpRegistry::SWITCH_BR,     switchBrDesc(),     handle_switch_br);
    // Appended LAST so existing runtime IDs don't shift (the pmod compiler-hash
    // check catches the new op as a compiler-binary change and recompiles).
    registerOne(OpRegistry::TAIL_JMP,      tailJmpDesc(),      handle_tail_jmp);
    registerOne(OpRegistry::MEM_COPY,      memCopyDesc(),      handle_mem_copy);
    registerOne(OpRegistry::MEM_ZERO,      memZeroDesc(),      handle_mem_zero);
    registerOne(OpRegistry::TLS_ADDR,      tlsAddrDesc(),      handle_tls_addr);
    registerOne(OpRegistry::MEM_FILL,      memFillDesc(),      handle_mem_fill);
    registerOne(OpRegistry::PREEMPT_CHECK, preemptCheckDesc(), handle_preempt_check);
    registerOne(OpRegistry::ACTOR_SLOT_LOAD, actorSlotLoadDesc(), handle_actor_slot_load);
    registerOne(OpRegistry::MEM_COPY_N,    memCopyNDesc(),     handle_mem_copy_n);

    registerJitSelfEmitters();

    // This log fires only when the guard above FELL THROUGH and actually
    // (re-)registered. In production it must appear exactly ONCE per process:
    // the parallel-first driver constructs many Runtimes (each ctor calls in
    // here), and a broken skip-guard turns this into a per-Runtime reset storm
    // that races concurrent desc() reads on the momentarily-empty global table.
    // Seeing it more than once => the guard regressed (see the ENTER_FRAME id
    // vs Op::NUM_OPS aliasing note above).
    PMOD_LOG("initOpRegistry: (re)registered " << numRuntimeInstrs() << " runtime ops");
}

InterpreterHandler getRuntimeInterpreterHandler(Op op) {
    if (!isRuntimeOp(op)) return nullptr;
    const size_t i = runtimeIndexOf(op);
    if (i >= kRuntimeHandlerTableSize) return nullptr;
    return runtimeHandlers()[i];
}

RuntimeOpLowering getRuntimeOpLowering(Op op) {
    if (!isRuntimeOp(op)) return nullptr;
    const size_t i = runtimeIndexOf(op);
    if (i >= kRuntimeHandlerTableSize) return nullptr;
    return runtimeOpLowerings()[i];
}

RuntimeOpRenderer getRuntimeOpRenderer(Op op) {
    if (!isRuntimeOp(op)) return nullptr;
    const size_t i = runtimeIndexOf(op);
    if (i >= kRuntimeHandlerTableSize) return nullptr;
    return runtimeOpRenderers()[i];
}

// The encoder form a LISTING prints. Never through toEncoder: toEncoder's own diagnostic
// renders the instruction, so a throw here would recurse. A register address lists as it
// encodes; any other operand lists with an empty address and a suffix naming it (a slot
// before FrameFinalize legitimately, anything else is the bug being reported).
static EncoderInstruction listingForm(const Instruction& in) {
    EncoderInstruction e = opAndWidthOf(in.core());
    if (const OpndAddr* a = std::get_if<OpndAddr>(&in.operand)) {
        e.disp        = a->disp;
        e.scale       = a->scale;
        e.segOverride = a->seg;
    }
    return e;
}

// A vector register copy naming a register 16..31 as it is emitted: the 16-byte VMOVAPS
// evexRegisterCopies makes of it, whose EVEX form reaches them (the legacy movaps / movapd /
// movsd cannot name one).
static void asEvexRegisterCopy(EncoderInstruction& t) {
    t.op = Op::VMOVAPS_RR;
    t.size = 16;
}

// The listing of an instruction the backend rewrites before emitting it because it names a
// register 16..31 its own op cannot encode: legitimate IR between the allocator and those
// rewrites. A register copy lists as asEvexRegisterCopy, any other legacy SSE op as its VEX
// twin (vexHighRegisterOps, EVEX-encoded there). Anything else lists as it is.
static EncoderInstruction listingAsEmitted(const Instruction& in) {
    EncoderInstruction t = listingForm(in);
    if (!needsEvex(t) || evexEncodable(in.core())) return t;
    if (isFpRegMove(in.op)) {
        asEvexRegisterCopy(t);
    } else if (vexTwinOf(in.op) != in.op) {
        Instruction twin = in;
        toVexTwin(twin);
        t = listingForm(twin);
    }
    return t;
}

std::string renderInstr(const Instruction& instr) {
    const Op o = instr.op;
    std::string out;
    // Runtime-registered ops (CALL / DROP / CORO_YIELD / ...) carry
    // compiler-side state their renderer knows about ; inphorm can't see
    // it. Route via the runtimeOpRenderers table.
    if (auto* render = getRuntimeOpRenderer(o)) {
        render(instr, out);
    } else if (o == Op::COPY) {
        // COPY pseudo : alias to the concrete MOV per rd's class, as it is emitted: the
        // MOV_COALESCE path in jit_emitter_self, and a copy naming a vector register above 15
        // as asEvexRegisterCopy.
        EncoderInstruction t = listingForm(instr);
        auto high = [](VReg r) { return x64::isPhysicalXmm(r) && hwIndex(r) >= x64::NUM_XMM_REGS; };
        const bool evexCopy = instr.isRdFP() && (high(instr.rd) || high(instr.rs1));
        if (evexCopy) {
            asEvexRegisterCopy(t);
        } else {
            t.op = instr.rd.cls == RegCls::Mask ? Op::KMOVQ_KK
                 : instr.isRdFP()               ? Op::MOVAPD_RR : Op::MOV_RR;
            t.size = 8;
        }
        out = inphorm::formatInstr(t, inphorm::InstrView::Ir);
    } else if (desc(o).fasm_kind == InstrDesc::FasmKind::UNSUPPORTED) {
        // Any op with no formatInstr listing shape : pipeline markers
        // (SelfEmitKind::SKIP -- ALLOC_LOCALS / PHI / SPILL / RELOAD /
        // SCOPE_* / CONSUME_SLOT / MOVE_OWNERSHIP / NOP / RETURN /
        // STACK_ALLOC), AND special-emit ops that don't go through the
        // FASM table (SelfEmitKind::ASM_BLOCK for `#asm`, and any future
        // similar). InstrDesc carries the mnemonic ; render it followed
        // by the meaningful vreg fields for a compact pipeline-trace view.
        // desc(op) is the range-aware lookup -- runtime-registered ops
        // (indices >= NUM_OPS) live in the extension table, not kInstrTable.
        const InstrDesc& d = desc(o);
        out = d.mnemonic ? d.mnemonic : "<op-no-mnemonic>";
        if (instr.rd != NO_REG) {
            out.append(" rd=v");
            out.append(std::to_string(static_cast<int>(instr.rd.num())));
        }
        if (instr.rs1 != NO_REG) {
            out.append(" rs1=v");
            out.append(std::to_string(static_cast<int>(instr.rs1.num())));
        }
        if (instr.rs2 != NO_REG) {
            out.append(" rs2=v");
            out.append(std::to_string(static_cast<int>(instr.rs2.num())));
        }
        // A phi's inputs, one per predecessor in the block's predecessor order:
        // without them a dump shows that a merge exists but not what it merges.
        if (o == OpRegistry::PHI) {
            out.append(" args=[");
            for (size_t i = 0; i < instr.callArgs.size(); ++i) {
                if (i) out.append(" ");
                const VReg a = instr.callArgs[i];
                out.append(a == NO_REG ? std::string("-") : "v" + std::to_string(static_cast<int>(a.num())));
            }
            out.append("]");
        }
        // SPILL / RELOAD carry their abstract slot ID in `disp`, and the
        // slot is what pairs them: a spill and a reload that
        // name DIFFERENT slots is a broken swap, and without the ID printed
        // a dump of the two looks identical to a correct one.
        if (o == OpRegistry::SPILL || o == OpRegistry::RELOAD) {
            out.append(" slot=");
            // Read without the throwing accessor: its diagnostic renders through here.
            if (const OpndSpillSlot* s = std::get_if<OpndSpillSlot>(&instr.operand))
                out.append(std::to_string(s->slot));
            else
                out.append("<" + operandText(instr) + ">");
        }
        // The ownership markers name a SLOT, and which slot is the whole question when a
        // value is freed twice or leaked: `STACK_ALLOC ; CONSUME_SLOT` reads correct only if
        // the consume names the slot the drop would otherwise destroy.
        if (o == OpRegistry::STACK_ALLOC || o == OpRegistry::CONSUME_SLOT) {
            out.append(" slotOffset=");
            out.append(std::to_string(instr.markerSlotOffset()));
        }
    } else {
        // Every other op is a vanilla machine instruction with a listing
        // shape in kInstrTable. formatInstr throws on a genuine gap ; we
        // deliberately do not catch -- the throw pins the missing wiring
        // at the first dump-time call site instead of hiding it behind a
        // "; unsupported" marker in the output.
        out = inphorm::formatInstr(listingAsEmitted(instr), inphorm::InstrView::Ir);
        if (!std::holds_alternative<OpndAddr>(instr.operand) &&
            !std::holds_alternative<OpndSlot>(instr.operand)) {
            out.append(" ; ");
            out.append(operandText(instr));
        }
    }
    // A SLOT-FORM ADDRESS RENDERS AS A LIE WITHOUT THIS. `disp` holds a packed
    // FrameSlotId and the base register is NO_REG, so formatInstr prints the slot id
    // as a RIP-relative displacement; the byte offset WITHIN the slot lives in `imm`,
    // which an address rendering never looks at, so `[slot +0]`, `[slot +8]` and
    // `[slot +336]` would all print as the SAME `[rip + N]`. Name the slot and the
    // offset so two accesses to different fields of one stack object never render alike.
    if (std::holds_alternative<OpndSlot>(instr.operand)) {
        out.append(" ; ");
        out.append(operandText(instr));
    }
    // The type-based alias tag: which accesses the type rule may
    // separate is invisible in the instruction itself, and an untagged one aliases all.
    if (instr.hasFlag(FLAG_TBAA_INT)) out.append(" ; tbaa=int");
    if (instr.hasFlag(FLAG_TBAA_FP)) out.append(" ; tbaa=fp");
    // Inside one element of a fixed buffer: alias analysis bounds it to the object's buffers.
    if (instr.hasFlag(FLAG_IN_BUFFER)) out.append(" ; in-buffer");
    if (instr.fieldTag != 0) {
        out.append(" ; field=");
        out.append(describeFieldTag(instr.fieldTag));
    }
    // A GLOBAL_ADDR's owning module is compiler-side state formatInstr cannot
    // see -- append it so a dump shows the base[gmod]+disp resolution, not a bare disp.
    if (const OpndGlobal* g = std::get_if<OpndGlobal>(&instr.operand)) {
        out.append(" @");
        out.append(g->module == sym::NO_MODULE ? "(no-module)" : g->module.c_str());
    }
    // Append the resolved jump / branch target label -- ONLY for ops that
    // genuinely carry a target. `targetBlock` lives in a UNION with
    // `funcName` (ISymbol, for CALL) and `funcPtr` (Function*, for inline
    // closures). Blindly checking `if (instr.targetBlock)` false-matches
    // any CALL whose funcName index looks non-null when reinterpreted as
    // a pointer -- then dereferencing hits a small integer address and
    // AVs. Guard by op
    // class : the base X86 jumps (isBranch) and the fused
    // CMP_RI_J* / TEST_RR_J* super-instructions.
    if (isJumpOp(o) && instr.targetBlock) {
        out.append(" -> ");
        out.append(instr.targetBlock->label.c_str());
    }
    return out;
}

void registerRuntimeOp(Op op, RuntimeOpLowering lowering, RuntimeOpRenderer render) {
    if (!isRuntimeOp(op)) {
        throw std::runtime_error(
            "registerRuntimeOp : op is not in the runtime range");
    }
    if (!lowering || !render) {
        throw std::runtime_error(
            "registerRuntimeOp : both lowering and renderer must be non-null "
            "(combined registration is the explicit point of this API)");
    }
    const size_t i = runtimeIndexOf(op);
    if (i >= kRuntimeHandlerTableSize) {
        throw std::runtime_error(
            "registerRuntimeOp : runtime index out of range");
    }
    auto& loweringSlot = runtimeOpLowerings()[i];
    auto& renderSlot   = runtimeOpRenderers()[i];
    if (loweringSlot != nullptr || renderSlot != nullptr) {
        throw std::runtime_error(
            "registerRuntimeOp : a handler is already registered for this "
            "Op -- duplicate registration is a bug");
    }
    loweringSlot = lowering;
    renderSlot   = render;
}

bool isRuntimeOp(Op op) {
    return static_cast<size_t>(op) >= static_cast<size_t>(RUNTIME_OPS_BEGIN);
}

bool isFusedCmpRiJcc(Op op) {
    return op == OpRegistry::CMP_RI_JG  || op == OpRegistry::CMP_RI_JGE ||
           op == OpRegistry::CMP_RI_JL  || op == OpRegistry::CMP_RI_JLE ||
           op == OpRegistry::CMP_RI_JE  || op == OpRegistry::CMP_RI_JNE;
}

bool isFusedTestRrJcc(Op op) {
    return op == OpRegistry::TEST_RR_JE || op == OpRegistry::TEST_RR_JNE;
}

bool isFusedJcc(Op op) {
    return isFusedCmpRiJcc(op) || isFusedTestRrJcc(op);
}

bool isFusedSuperInstr(Op op) {
    return op == OpRegistry::ENTER_FRAME ||
           op == OpRegistry::LEAVE_FRAME ||
           isFusedJcc(op);
}

bool isRegToRegMove(Op op) {
    switch (op) {
        PHORM_CASES_BASE_REG_MOVE:
        case Op::MOVUPD_RR:  case Op::MOVUPS_RR:
        case Op::MOVDQA_RR:  case Op::MOVDQU_RR:
        case Op::VMOVAPD_RR: case Op::VMOVAPS_RR:
        case Op::VMOVUPD_RR: case Op::VMOVUPS_RR:
        case Op::VMOVDQA_RR: case Op::VMOVDQU_RR:
            return true;
        default:
            return false;
    }
}

bool isClCountShift(Op op) {
    return op == Op::SHL_RR || op == Op::SHR_RR || op == Op::SAR_RR ||
           op == Op::ROL_RR || op == Op::ROR_RR;
}

bool isCondJumpOp(Op op) {
    return (op >= Op::X86_JE && op <= Op::X86_JNS) || isFusedJcc(op);
}

bool isJumpOp(Op op) {
    return op == Op::X86_JMP || isCondJumpOp(op);
}

bool isFlagSettingCompare(Op op) {
    // The fused CMP_*_J* / TEST_*_J* forms are deliberately absent: they ARE
    // the branch, so isBlockTerminator already covers them and there is no
    // window between the compare and the jump to insert into.
    //
    // CMP_MR / CMP_MI belong here for the same reason CMP_RM does: they are what
    // foldLoadIntoAlu leaves when the LOADED value is the compare's LEFT operand
    // rather than its right (CMP_RM is `rs1 - [mem]`, so the other operand order
    // needs its own op). Omitting them makes callers read a load-fused compare as
    // "not a compare".
    return op == Op::CMP_RR  || op == Op::CMP_RI  || op == Op::CMP_RM ||
           op == Op::CMP_MR  || op == Op::CMP_MI  ||
           op == Op::TEST_RR || op == Op::TEST_RI || op == Op::TEST_RM ||
           op == Op::BT_RR;
}

bool isBranchCompare(Op op) {
    return isFlagSettingCompare(op) || op == Op::UCOMISD_RR || op == Op::UCOMISS_RR ||
           op == Op::UCOMISD_RM_MEM || op == Op::UCOMISS_RM_MEM ||
           op == Op::VUCOMISD_RR || op == Op::VUCOMISS_RR || op == Op::VPTEST_RR;
}

bool endsBlockUnconditionally(Op op) {
    return op == Op::X86_JMP || op == Op::X86_RET ||
           op == OpRegistry::RETURN ||
           op == OpRegistry::SWITCH_BR ||
           op == OpRegistry::TAIL_JMP;
}

bool isBlockTerminator(Op op) {
    return isCondJumpOp(op) || endsBlockUnconditionally(op);
}

Op jccToCmovcc(Op op) {
    switch (op) {
        case Op::X86_JE:  return Op::CMOVE_RR;
        case Op::X86_JNE: return Op::CMOVNE_RR;
        case Op::X86_JL:  return Op::CMOVL_RR;
        case Op::X86_JLE: return Op::CMOVLE_RR;
        case Op::X86_JG:  return Op::CMOVG_RR;
        case Op::X86_JGE: return Op::CMOVGE_RR;
        case Op::X86_JB:  return Op::CMOVB_RR;
        case Op::X86_JBE: return Op::CMOVBE_RR;
        case Op::X86_JA:  return Op::CMOVA_RR;
        case Op::X86_JAE: return Op::CMOVAE_RR;
        case Op::X86_JS:  return Op::CMOVS_RR;
        case Op::X86_JNS: return Op::CMOVNS_RR;
        default:          return OpRegistry::NOP;
    }
}

Op cmovccToJcc(Op op) {
    switch (op) {
        case Op::CMOVE_RR:  return Op::X86_JE;
        case Op::CMOVNE_RR: return Op::X86_JNE;
        case Op::CMOVL_RR:  return Op::X86_JL;
        case Op::CMOVLE_RR: return Op::X86_JLE;
        case Op::CMOVG_RR:  return Op::X86_JG;
        case Op::CMOVGE_RR: return Op::X86_JGE;
        case Op::CMOVB_RR:  return Op::X86_JB;
        case Op::CMOVBE_RR: return Op::X86_JBE;
        case Op::CMOVA_RR:  return Op::X86_JA;
        case Op::CMOVAE_RR: return Op::X86_JAE;
        case Op::CMOVS_RR:  return Op::X86_JS;
        case Op::CMOVNS_RR: return Op::X86_JNS;
        default:            return OpRegistry::NOP;
    }
}

bool ucomisJccPredicate(Op op, AvxPred& out) {
    switch (op) {
        case Op::X86_JA:  out = AvxPred::GT_OQ;  return true;
        case Op::X86_JAE: out = AvxPred::GE_OQ;  return true;
        case Op::X86_JB:  out = AvxPred::NGE_UQ; return true;
        case Op::X86_JBE: out = AvxPred::NGT_UQ; return true;
        case Op::X86_JE:  out = AvxPred::EQ_UQ;  return true;
        case Op::X86_JNE: out = AvxPred::NEQ_OQ; return true;
        default:          return false;
    }
}

Op invertJccOp(Op op) {
    switch (op) {
        case Op::X86_JE:  return Op::X86_JNE;  case Op::X86_JNE: return Op::X86_JE;
        case Op::X86_JL:  return Op::X86_JGE;  case Op::X86_JGE: return Op::X86_JL;
        case Op::X86_JLE: return Op::X86_JG;   case Op::X86_JG:  return Op::X86_JLE;
        case Op::X86_JB:  return Op::X86_JAE;  case Op::X86_JAE: return Op::X86_JB;
        case Op::X86_JBE: return Op::X86_JA;   case Op::X86_JA:  return Op::X86_JBE;
        case Op::X86_JS:  return Op::X86_JNS;  case Op::X86_JNS: return Op::X86_JS;
        default: return OpRegistry::NOP;
    }
}

bool invertJccInPlace(Instruction& jcc, Instruction& jmp) {
    const Op inv = invertJccOp(jcc.op);
    if (inv == OpRegistry::NOP) return false;
    BasicBlock* t1 = jcc.targetBlock;
    jcc.op = inv;
    jcc.targetBlock = jmp.targetBlock;
    jmp.targetBlock = t1;
    const bool likely = jcc.hasFlag(FLAG_BRANCH_LIKELY);
    const bool unlikely = jcc.hasFlag(FLAG_BRANCH_UNLIKELY);
    jcc.clearFlag(FLAG_BRANCH_LIKELY);
    jcc.clearFlag(FLAG_BRANCH_UNLIKELY);
    if (likely) jcc.setFlag(FLAG_BRANCH_UNLIKELY);
    if (unlikely) jcc.setFlag(FLAG_BRANCH_LIKELY);
    return true;
}

Op swapJccOperands(Op op) {
    switch (op) {
        case Op::X86_JE:  return Op::X86_JE;   case Op::X86_JNE: return Op::X86_JNE;
        case Op::X86_JL:  return Op::X86_JG;   case Op::X86_JG:  return Op::X86_JL;
        case Op::X86_JLE: return Op::X86_JGE;  case Op::X86_JGE: return Op::X86_JLE;
        case Op::X86_JB:  return Op::X86_JA;   case Op::X86_JA:  return Op::X86_JB;
        case Op::X86_JBE: return Op::X86_JAE;  case Op::X86_JAE: return Op::X86_JBE;
        default: return OpRegistry::NOP;
    }
}

Op jccForSetccOp(Op op) {
    switch (op) {
        case Op::SETE_R:  return Op::X86_JE;   case Op::SETNE_R: return Op::X86_JNE;
        case Op::SETL_R:  return Op::X86_JL;   case Op::SETLE_R: return Op::X86_JLE;
        case Op::SETG_R:  return Op::X86_JG;   case Op::SETGE_R: return Op::X86_JGE;
        case Op::SETB_R:  return Op::X86_JB;   case Op::SETBE_R: return Op::X86_JBE;
        case Op::SETA_R:  return Op::X86_JA;   case Op::SETAE_R: return Op::X86_JAE;
        case Op::SETS_R:  return Op::X86_JS;   case Op::SETNS_R: return Op::X86_JNS;
        default: return OpRegistry::NOP;
    }
}

Op setccForJccOp(Op op) {
    if (op == OpRegistry::NOP) return OpRegistry::NOP;
    for (Op set : { Op::SETE_R, Op::SETNE_R, Op::SETL_R, Op::SETLE_R, Op::SETG_R, Op::SETGE_R,
                    Op::SETB_R, Op::SETBE_R, Op::SETA_R, Op::SETAE_R, Op::SETS_R, Op::SETNS_R })
        if (jccForSetccOp(set) == op) return set;
    return OpRegistry::NOP;
}

bool isScopeMarker(Op op) {
    return op == OpRegistry::SCOPE_BEGIN || op == OpRegistry::SCOPE_END;
}

bool isFrameMarker(Op op) {
    return op == OpRegistry::ALLOC_LOCALS || op == OpRegistry::STACK_ALLOC;
}

bool isSsaPseudo(Op op) {
    return op == OpRegistry::PHI ||
           op == OpRegistry::SPILL ||
           op == OpRegistry::RELOAD;
}

bool isSkipMarker(Op op) {
    return op == OpRegistry::NOP ||
           op == OpRegistry::PHI ||
           op == OpRegistry::SPILL ||
           op == OpRegistry::RELOAD ||
           op == OpRegistry::RETURN ||
           op == OpRegistry::ALLOC_LOCALS ||
           op == OpRegistry::STACK_ALLOC ||
           op == OpRegistry::SCOPE_BEGIN ||
           op == OpRegistry::SCOPE_END ||
           op == OpRegistry::CONSUME_SLOT ||
           op == OpRegistry::DEBUG_BOUNDS_CHECK;
    // MOVE_OWNERSHIP is NOT here: it emits a real move when rd and rs1 differ
    // (SelfEmitKind::MOV_COALESCE), so it is not a skip marker.
}

