#include <transphorm/cfg/pipeline.h>

#include <inphorm/enc_table.h>       // EncRow::vex_info: a legacy-SSE row
#include <inphorm/encode_dispatch.h> // row_for
#include <inphorm/instr_format.h>    // inphorm::formatInstr for diagnostics
#include <inphorm/instr_table.h>     // desc()/MemBasePos for asm-frame-touch
#include <inphorm/ir_ops.h>          // isFpRegMove: the ymm finalize's register copies
#include <inphorm/operand_constraints.h>   // inphorm::implicitDefs (clobber-mask build)
#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg.h>
#include <inphorm/x64_regs.h>

#include <platphorm/flag_registry.h>     // SKIP_* bisection knobs

#include <transphorm/actor_charging.h>                // retargetInertChargingCalls
#include <transphorm/cfg_pass_timer.h>
#include <transphorm/compile_function.h>              // CompileFnScope
#include <transphorm/compile_timing.h>  // CTRACE call tracer (glue-build / serve cascade investigation)
#include <transphorm/compile_trace.h>                 // compileTrace (PHORM_COMPILE_TRACE)
#include <transphorm/frame_slot.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>                       // Function::typeOf (the per-pass dump), finishSuspendFacts
#include <transphorm/ir_instruction.h>                // toEncoder
#include <transphorm/ir_operand_shape.h>
#include <transphorm/macro_debug.h>
#include <transphorm/mem_operand.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>  // kOmitFp + the pipeline pass gates
#include <transphorm/symbols.h>        // sym::NO_MODULE (GLOBAL_ADDR owner verify)
#include <transphorm/type_info.h>      // dropImpliedCallees: TypeInfo::destructor_
#include <transphorm/type_registry.h>  // dropImpliedCallees: canonical, needsCleanup
#include <transphorm/work_stealing_pool.h>            // stealJobFor: drive a callee's backend job

#include <transphorm/cfg/analyses/block_frequency.h>   // the MoveCost report's block frequencies
#include <transphorm/cfg/analyses/liveness.h>     // block liveOut for the slot-RMW dead-reg test
#include <transphorm/cfg/analyses/memory_location.h>   // droppedCallResultType
#include <transphorm/cfg/cfg_access.h>   // entryDefinedVRegs (checkStrictSsa), buildSsaDefUse
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/drop_callees.h>          // dropImpliedCallees / forEachDropImpliedCallee, defined here
#include <transphorm/cfg/pass_registry.h>   // passRunsAt (the machine passes' level column)
#include <transphorm/cfg/transforms/block_layout.h>
#include <transphorm/cfg/transforms/cfg_simplify.h>
#include <transphorm/cfg/transforms/erase_nops.h>
#include <transphorm/cfg/transforms/frame_finalize.h>
#include <transphorm/cfg/transforms/fsm_thread.h>
#include <transphorm/cfg/transforms/libcall_simplify.h>
#include <transphorm/cfg/transforms/load_cse.h>
#include <transphorm/cfg/transforms/loop_rotation.h>
#include <transphorm/cfg/transforms/loop_tail_dup.h>
#include <transphorm/cfg/transforms/reg_alloc.h>  // isVirtualReg (checkStrictSsa)
#include <transphorm/cfg/transforms/reg_budget.h>  // allocatableGprCount / allocatableXmmCount: the colorer's k
#include <transphorm/cfg/transforms/ssa_pipeline.h>
#include <transphorm/cfg/verify.h>
#include <transphorm/cfg/ymm_legacy.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>


// ============================================================================
// PHORM_VERIFY collector (declared in verify.h)
// ============================================================================
namespace phorm_verify {
namespace {
std::vector<VerifyViolation> g_violations;
bool g_active = false;       // begin()/end() scope
// Who was running when a finding was recorded. A finding names the FUNCTION, and
// in a suite run that is nowhere near enough: `main` is the entry point of
// hundreds of conphorm snippets, so mapping one back to the case that produced it
// meant bisecting by tag. conphorm sets this from testCaseStarting; anything else
// leaves it empty and the output is unchanged.
std::string g_context;
// record() runs on the parallel-compile workers, so the collector and its print are locked.
std::mutex g_recordMutex;
// Sticky for the process, unlike g_violations (which begin() clears): once any finding
// exists, ModuleWriter publishes no pmod to disk.
std::atomic<bool> g_anyFinding{false};
}

void setContext(const std::string& ctx) { g_context = ctx; }

bool anyFindings() { return g_anyFinding.load(std::memory_order_acquire); }

bool enabled() {
    if (g_active) return true;
    static const bool on = kVerify.asBool();
    return on;
}

void begin() {
    std::lock_guard<std::mutex> lk(g_recordMutex);
    g_violations.clear();
    g_active = true;
}
void end() { g_active = false; }

void record(const std::string& stage, const std::string& function,
            const std::string& location, const std::string& invariant,
            const std::string& detail) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(g_recordMutex);
    g_anyFinding.store(true, std::memory_order_release);
    g_violations.push_back({stage, function, location, invariant, detail});
    // Flag-driven runs (suite/conphorm) get an immediate line; a begin()/end() scope
    // (the intrinsic, a test) reads results() instead and stays quiet. Decided per
    // record: deciding once, at the first, let a scope that recorded first silence
    // every later finding of the process.
    static const bool verifyFlag = kVerify.asBool();
    if (!g_active && verifyFlag) {
        if (g_context.empty())
            std::fprintf(stderr, "[VERIFY] %s %s %s: %s — %s\n",
                         stage.c_str(), function.c_str(), location.c_str(),
                         invariant.c_str(), detail.c_str());
        else
            std::fprintf(stderr, "[VERIFY] {%s} %s %s %s: %s — %s\n",
                         g_context.c_str(), stage.c_str(), function.c_str(),
                         location.c_str(), invariant.c_str(), detail.c_str());
        std::fflush(stderr);
    }
}

const std::vector<VerifyViolation>& results() { return g_violations; }

std::string formatReport() {
    std::ostringstream os;
    if (g_violations.empty()) { os << "VERIFY OK\n"; return os.str(); }
    os << "VERIFY: " << g_violations.size() << " violation(s)\n";
    for (const VerifyViolation& v : g_violations) {
        os << "  [" << v.stage << "] " << v.function << " " << v.location
           << ": " << v.invariant << " — " << v.detail << "\n";
    }
    return os.str();
}

}  // namespace phorm_verify


// slotIsFP -- the per-operand register-class rule the checks below and the
// ssa_pipeline overlap audit both need -- lives in ir_access.h.


// The forward must-dataflow both final-IR verifiers solve, over the reachable blocks with
// an id below `nb`: a block's in-state is `entry` when it has no predecessors, else the meet
// of its reachable predecessors' out-states (`meet(acc, out, first)` folds one in, `first`
// the first); its out-state is `transfer(block, in)`. Iterated to the greatest fixpoint
// -- validity only ever drops, so this converges; the guard is a runaway backstop.
template <typename State, typename Meet, typename Transfer, typename Same>
static void solveForwardValidity(CFG& cfg, size_t nb, const State& entry, const State& top,
                                 std::vector<State>& inS, std::vector<State>& outS,
                                 Meet&& meet, Transfer&& transfer, Same&& same) {
    bool changed = true;
    for (int guard = 0; changed && guard < 100000; ++guard) {
        changed = false;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || blk->id >= nb) continue;
            const size_t id = blk->id;
            State ni;
            if (blk->predecessors.empty()) {
                ni = entry;
            } else {
                ni = top;
                bool first = true;
                for (CFGBlock* p : blk->predecessors) {
                    if (!p || !p->reachable || p->id >= nb) continue;
                    meet(ni, outS[p->id], first);
                    first = false;
                }
            }
            State no = transfer(blk.get(), ni);
            if (!same(ni, inS[id]) || !same(no, outS[id])) {
                inS[id] = std::move(ni); outS[id] = std::move(no); changed = true;
            }
        }
    }
}

// ============================================================================
// Post-cc_lowering physical clobber verifier (CFG_DEBUG only)
// ============================================================================
//
// On the FINAL physical IR — after RegRewrite, SpillLower, CCLowering and
// CopyElim — simulate GPR validity per block: a CALL clobbers every
// caller-saved GPR; a save (`MOV_MR [RBP+disp], R`) snapshots R's validity
// into the slot; a restore (`MOV_RM R, [RBP+disp]`) brings it back. Any USE
// of a GPR whose value a CALL clobbered without a restore is an unambiguous
// bug — the value is gone (the interpreter shares CPUState, so the callee
// really overwrote it). Catches "call-crossing value left in a caller-saved
// register, save dropped" — e.g. the env base / capture source clobbered
// across the env-build copy_closure calls, or CALL_INDIRECT through a
// clobbered closure pointer. No vreg identity needed; no false positives
// because a properly-saved value is restored to VALID before its use.
// ---- Spilled-param store reachability (final IR) -------------------
// cc_lowering homes a spilled param by looking up
// fn->spilledParamSlots[paramVirtRegs[i]] (its VIRTUAL name). If a later
// pass rewrote that param's paramVirtRegs entry off the virtual key
// (RegRewrite maps it to a physreg, NO_REG, ...), the lookup misses,
// cc_lowering emits a normal register/stack load instead of the slot
// store, and every RELOAD of the param reads an unwritten slot -- the
// loop_cap.phorm f4 / [closure-capture] crash. So every spilledParamSlots
// key must still be a current param / hidden-ret-ptr vreg. (Runs for all
// functions incl. fibers; independent of the clobber model below.)
void verifySpilledParamSlots(Function* fn, const std::string& fname) {
    if (fn && !fn->spilledParamSlots.empty()) {
        VRegSet liveParams(fn->paramVirtRegs.begin(),
                                            fn->paramVirtRegs.end());
        if (fn->hiddenRetPtrVReg != NO_REG)
            liveParams.insert(fn->hiddenRetPtrVReg);
        for (const auto& kv : fn->spilledParamSlots) {
            if (liveParams.count(kv.first)) continue;
            std::ostringstream det;
            det << "spilled-param slot for v" << static_cast<int>(kv.first.num())
                << " is unreachable from paramVirtRegs -- cc_lowering can't emit"
                   " its entry store, so every reload of that param reads an"
                   " unwritten slot";
            phorm_verify::record("post-cc_lowering", fname, "entry",
                                 "orphan-spilled-param", det.str());
        }
    }
}

// ---- Cross-block register-validity (MUST) analysis -----------------
// On the final physical IR a register is "valid" at a point iff it holds a
// value defined on EVERY path reaching that point. validIn(block) = AND
// over predecessors' validOut -- a greatest-fixpoint (MUST) analysis; the
// entry seeds the TARGET ABI's live-in set from its tables: param regs, the
// callee-saved XMMs and RBP/RSP are valid, while the caller-saved scratch the
// ABI passes nothing in (RAX/R10/R11; XMM4/XMM5 on Win64, XMM8..15 on SysV,
// which passes floats in XMM0..7) is invalid. A USE of an invalid register
// reads garbage on some path: a call-clobbered value with no restore, or a
// value the allocator left unloaded on one in-edge of a join/loop (the
// loop-carried reload emitted on the back-edge but not the entry edge).
// Each operand's register file (its slot's, or the register's own) picks the table.
struct ClobberVState {
    std::array<bool, kFileSpan> gpr{}, xmm{}, k{};   // by hardware index, per file
    // Register `r`'s entry in the table of file `c`.
    bool& of(RegCls c, VReg r) { return (c == RegCls::Vec ? xmm : c == RegCls::Mask ? k : gpr)[hwIndex(r)]; }
    bool of(RegCls c, VReg r) const { return (c == RegCls::Vec ? xmm : c == RegCls::Mask ? k : gpr)[hwIndex(r)]; }
};

ClobberVState clobberAllValid() {
    ClobberVState s; s.gpr.fill(true); s.xmm.fill(true); s.k.fill(true); return s;
}

// A register's name in file `c`, for a report.
std::string clobberRegName(RegCls c, VReg r) {
    if (c == RegCls::Mask) return "k" + std::to_string(hwIndex(r));
    return c == RegCls::Vec ? x64::xmmName(static_cast<int8_t>(hwIndex(r))) : x64::gprName(static_cast<int8_t>(hwIndex(r)));
}

ClobberVState clobberEntryState() {
    ClobberVState s = clobberAllValid();
    s.gpr[x64::RAX] = false; s.gpr[x64::R10] = false; s.gpr[x64::R11] = false;
    // An XMM holds something at entry only if the ABI passes an argument in it
    // or the caller's value survives in it. The literal Win64 answer this
    // replaced flagged every 5th..8th double argument on Linux as garbage.
    for (int r = 0; r < static_cast<int>(x64::NUM_VEC_REGS); ++r) {
        const int8_t x = static_cast<int8_t>(r);
        s.xmm[r] = x64::isXmmParamReg(x) || x64::isXmmCalleeSaved(x);
    }
    // A callee-saved GPR holds the CALLER's value at entry. The function
    // must DEFINE it (write the value it intends to use) before reading it --
    // the only legitimate read of the incoming value is the prologue PUSH (a
    // save, exempted below). Seeding them INVALID catches a dropped
    // param-preservation copy: a register-passed param live across a call is
    // copied to a callee-saved home at entry, but under register pressure that
    // DEF can be dropped while the use at the call survives (e.g. `MOV RDI,RDX`
    // save gone, `MOV RDX,RDI` at the call kept) -- so the call reads the
    // caller's garbage value. RBP/RSP are the frame and stay valid (and are
    // already exempt from the use-check).
    for (int r = 0; r < 16; ++r)
        if (x64::isCalleeSaved(static_cast<int8_t>(r)) && r != x64::RBP)
            s.gpr[r] = false;
    // No ABI passes anything in a mask register, and none survives a call into the function.
    s.k.fill(false);
    return s;
}

// The run state of one verifyNoClobberedUse: the converged per-block states and
// the phases that transfer a block and report from it.
struct ClobberRun {
    CFG& cfg;
    const std::string& fname;
    size_t nb = 0;
    std::vector<ClobberVState> inS;
    std::vector<ClobberVState> outS;

    void checkUse(const ClobberVState& st, CFGBlock* blk, bool report, VReg r, RegCls cls, size_t idx, const char* slot);
    void checkUses(const ClobberVState& st, CFGBlock* blk, bool report, const Instruction& in, size_t idx);
    void applyCallEffects(ClobberVState& st, const Instruction& in);
    void applyAsmEffects(ClobberVState& st, const AsmBlockPayload& pl);
    void applyEffects(ClobberVState& st, const Instruction& in);
    ClobberVState transfer(CFGBlock* blk, ClobberVState st, bool report);
    void traceValidity();
    void reportPass();
};

// `slot` names WHICH operand triggered this, and `fp` is the class the
// caller resolved for it. Both are reported: a finding that names a GPR on
// an obviously-FP instruction is a MISCLASSIFIED OPERAND, not a clobber,
// and without the slot name there is no way to tell which of rd/rs1/rs2/rs3
// was read as the wrong class. (GPR and XMM share the post-RA index space,
// so xmm3 read as gpr[3] reports as "RBX" and looks like a real finding.)
void ClobberRun::checkUse(const ClobberVState& st, CFGBlock* blk, bool report, VReg r, RegCls cls, size_t idx, const char* slot) {
    auto& ins = blk->irBlock->instructions;
    if (!report || !x64::isPhysicalIndex(r)) return;
    if (cls == RegCls::Gpr && (r == physGpr(x64::RSP) || r == physGpr(x64::RBP))) return;
    if (st.of(cls, r)) return;
    const char* clsName = cls == RegCls::Vec ? "XMM" : cls == RegCls::Mask ? "MASK" : "GPR";
    std::ostringstream loc;
    loc << blockId(blk) << "[" << idx << "]";
    std::ostringstream det;
    det << clobberRegName(cls, r)
        << " read while invalid -- no value defined on some reaching path"
           " (clobbered call without restore, or an unloaded loop/join in-edge)";
    det << " | operand: " << slot << " class=" << clsName
        << " (rdFP=" << (int)ins[idx].isRdFP()
        << " rsFP=" << (int)ins[idx].isRsFP() << ")";
    det << " | instr: " << renderInstr(ins[idx]);
    // Per-predecessor breakdown: which in-edge leaves `r` invalid at this
    // block's entry (the unloaded edge), vs the converged block-entry
    // state. Distinguishes a missing entry/back-edge materialization from
    // an in-block clobber-without-restore.
    det << " | block-entry " << clsName << "[" << (int)hwIndex(r)
        << "]=" << (inS[blk->id].of(cls, r) ? "valid" : "INVALID")
        << "; in-edges:";
    if (blk->predecessors.empty()) det << " <entry/none>";
    for (CFGBlock* p : blk->predecessors) {
        if (!p || !p->reachable || p->id >= nb) continue;
        bool v = outS[p->id].of(cls, r);
        det << " " << blockId(p) << "="
            << (v ? "valid" : "INVALID");
    }
    // The block as this check saw it, up to the use: which instruction last
    // touched the register is the question, and the report alone left it to
    // be reconstructed from a different dump of a different stage.
    det << " | block:";
    for (size_t k = 0; k <= idx; ++k) det << " [" << k << "] " << renderInstr(ins[k]) << ";";
    phorm_verify::record("post-cc_lowering", fname, loc.str(),
                         "invalid-reg-use", det.str());
}

void ClobberRun::checkUses(const ClobberVState& st, CFGBlock* blk, bool report, const Instruction& in, size_t idx) {
    const bool rdFP = in.isRdFP();
    const bool rsFP = in.isRsFP();
    // Per-operand register class from the operand-shape authority, NOT the
    // blanket instruction flag -- see slotIsFP at the top of this file for
    // why, and for the false positive that rule exists to prevent.
    const opshape::OperandShape sh = opshape::operandShape(in.op);

    // --- uses (classed per operand role, by slot or register file) ---
    // PUSH_R is the prologue SAVE of a callee-saved register: it reads the
    // incoming (caller's) value to spill it to the stack. That read is
    // legitimate and is the one exception to "callee-saved must be defined
    // before use" -- exempt it.
    // A source slot whose operand-shape role is `Present` is encoded
    // but value-irrelevant -- the dependency-breaking zero idiom's
    // source (`xorps xd, xd`: xd^xd=0 regardless of xd). It is NOT a
    // real read of the as-yet-undefined register, so skip it. Consult
    // the operand-shape authority instead of a hardcoded op list, so
    // any future def-idiom is exempt automatically. (PUSH_R stays an
    // explicit policy exemption: its read is the legit prologue save.)
    if (in.op != Op::PUSH_R) {
        auto present = [](const opshape::Slot& sl) {
            return sl.role == opshape::Role::Present;
        };
        if (!present(sh.rs1)) checkUse(st, blk, report, in.rs1, slotCls(sh.rs1, in.rs1, rsFP), idx, "rs1");
        if (!present(sh.rs2)) checkUse(st, blk, report, in.rs2, slotCls(sh.rs2, in.rs2, rsFP), idx, "rs2");
        if (!present(sh.rs3)) checkUse(st, blk, report, in.rs3, slotCls(sh.rs3, in.rs3, rsFP), idx, "rs3");
        if (InstrAccess::isRdUse(in.op)) checkUse(st, blk, report, in.rd, slotCls(sh.rd, in.rd, rdFP), idx, "rd");  // stores/DROP
        checkUse(st, blk, report, in.mask, RegCls::Mask, idx, "mask");
        for (size_t i = 0; i < in.callArgs.size(); ++i)
            checkUse(st, blk, report, in.callArgs[i], ((in.xmmArgMask >> i) & 1u) != 0 ? RegCls::Vec : RegCls::Gpr, idx, "callArg");
        if (in.op == OpRegistry::RETURN)
            checkUse(st, blk, report, in.retValue, in.hasFlag(FLAG_RESULT_FP) ? RegCls::Vec : RegCls::Gpr, idx, "retValue");
    }
}

void ClobberRun::applyCallEffects(ClobberVState& st, const Instruction& in) {
    const bool resFP = in.hasFlag(FLAG_RESULT_FP);
    // With per-callee clobber masks on, a direct call to a callee with a
    // computed mask invalidates only what that callee actually writes -- the
    // allocator is allowed to keep a value in a volatile register across it,
    // and this verifier has to agree or it reports the legal seating as a use
    // of an invalid physreg. Every other call shape keeps the ABI worst case.
    InstrAccess::callSiteClobbers(in).forEach([&](VReg r) {
        const size_t i = static_cast<size_t>(hwIndex(r));
        if (x64::isPhysicalMask(r))     st.k[i] = false;
        else if (x64::isPhysicalXmm(r)) st.xmm[i] = false;
        else                            st.gpr[i] = false;
    });
    // A CALL leaves its result live in RAX/XMM0; a DROP yields
    // no value, so RAX stays clobbered.
    if (x64::isPhysicalIndex(in.callResult)) (resFP ? st.xmm : st.gpr)[hwIndex(in.callResult)] = true;
    if (resFP) st.xmm[0] = true; else st.gpr[x64::RAX] = true;
    // A SysV aggregate of 9..16 bytes comes back in a PAIR, so
    // the SECOND return register is defined by the call too.
    // Marking only RAX/XMM0 left the moves IRGen emits right
    // after such a call reading a register this model still
    // considered clobbered -- "RDX read while invalid" from the
    // verifier, on every `mov [dest+8], rdx`.
    //
    // Shape test only (aggregate kind, size 9..16): no
    // TypeRegistry here, and the exact INTEGER/SSE split does
    // not matter -- marking both candidates valid is correct
    // either way, since whichever the call did not use is dead
    // rather than wrongly live.
    if (in.callReturnType && in.callReturnType->isPairSizedAggregate()) {
        st.gpr[x64::RDX] = true;
        // XMM0 as well as XMM1. FLAG_RESULT_FP is never set for
        // an aggregate return -- the result is not a scalar
        // float -- so the `resFP` branch above leaves XMM0
        // marked dead, and a pair whose FIRST eightbyte is SSE
        // then reads it: "XMM0 read while invalid".
        st.xmm[0] = true;
        st.xmm[1] = true;
    }
}

// ASM_BLOCK is a payload-driven clobber site :
//   - CLOBBER regs : invalidate. The asm body scribbled
//     them ; surrounding code can't rely on their prior
//     values. (A callee-saved clobber is saved in the prologue and
//     restored in the epilogue, but WITHIN the function body the
//     value is still gone.)
//   - OUTPUT regs : VALIDATE. The asm body wrote them ;
//     the post-block marshal-MOV reads them.
//   - INPUT regs : unchanged. The asm READ them. The
//     surrounding USE check (`checkUse`, via the input
//     physregs carried in callArgs) catches
//     a read of an invalid input physreg.
void ClobberRun::applyAsmEffects(ClobberVState& st, const AsmBlockPayload& pl) {
    auto mark = [&](PhysRegSet regs, bool valid) {
        regs.forEach([&](VReg r) {
            const RegCls c = inRegFile(RegCls::Gpr, r.num()) ? RegCls::Gpr
                           : inRegFile(RegCls::Vec, r.num()) ? RegCls::Vec : RegCls::Mask;
            st.of(c, r) = valid;
        });
    };
    mark(pl.clobbers, false);
    mark(x64::kCallerSavedRegs.onlyFile(RegCls::Mask), false);   // InstrAccess::clobbersMaskFile
    mark(pl.outputs, true);
}

void ClobberRun::applyEffects(ClobberVState& st, const Instruction& in) {
    const bool rdFP = in.isRdFP();
    const opshape::OperandShape sh = opshape::operandShape(in.op);
    Function* fn = cfg.function;

    // --- effects ---
    // Full-clobber ops (CALL / CALL_INDIRECT) invalidate the Win64
    // caller-saved set (GPRs + XMM0..5); a drop is one of these CALLs by
    // now. A loadlike def (MOV_RM restore, etc.) is just a def below ->
    // validates its dest.
    const bool isCall = isCallOp(in.op);
    if (isCall) {
        applyCallEffects(st, in);
    } else if (const AsmBlockPayload* plp = fn ? fn->asmPayloadOf(in) : nullptr) {
        applyAsmEffects(st, *plp);
    } else {
        VReg d = InstrAccess::getDef(in);
        if (x64::isPhysicalIndex(d)) {
            const RegCls c = slotCls(sh.rd, d, rdFP);
            if (c != RegCls::Gpr || (d != physGpr(x64::RSP) && d != physGpr(x64::RBP))) st.of(c, d) = true;
        }
    }
}

// Transfer a block forward from `st`; when `report`, flag invalid uses.
ClobberVState ClobberRun::transfer(CFGBlock* blk, ClobberVState st, bool report) {
    auto& ins = blk->irBlock->instructions;
    for (size_t idx = 0; idx < ins.size(); ++idx) {
        const Instruction& in = ins[idx];
        checkUses(st, blk, report, in, idx);
        applyEffects(st, in);
    }
    return st;
}

// Per-block validity trace (CFG_DEBUG) -- the converged invalid GPR/XMM sets
// at each block's entry/exit, to trace where a register first becomes invalid
// (the origin of an unloaded-edge gap).
void ClobberRun::traceValidity() {
    if (cfgDebugActive()) {
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || blk->id >= nb) continue;
            auto fmt = [&](const ClobberVState& s) {
                std::string g, x;
                for (int r = 0; r < 16; ++r) if (!s.gpr[r]) { g += " "; g += x64::gprName((int8_t)r); }
                for (int r = 0; r < static_cast<int>(x64::NUM_VEC_REGS); ++r) if (!s.xmm[r]) { x += " xmm" + std::to_string(r); }
                return "gpr-invalid={" + g + " } xmm-invalid={" + x + " }";
            };
            std::string preds;
            for (CFGBlock* p : blk->predecessors)
                if (p && p->reachable) preds += " b" + std::to_string(p->id);
            CFG_DEBUG_PRINT("RegValidity", "%s %s preds={%s } IN %s OUT %s\n",
                            fname.c_str(), blockId(blk.get()).c_str(),
                            preds.c_str(), fmt(inS[blk->id]).c_str(), fmt(outS[blk->id]).c_str());
        }
    }
}

// Reporting pass over the converged validIn states.
void ClobberRun::reportPass() {
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || blk->id >= nb) continue;
        transfer(blk.get(), inS[blk->id], /*report=*/true);
    }
}

void verifyNoClobberedUse(CFG& cfg) {
    if (!phorm_verify::enabled()) return;
    Function* fn = cfg.function;
    std::string fname = fn ? std::string(fn->name.c_str()) : std::string("?");

    verifySpilledParamSlots(fn, fname);

    // Exclusion: inside an actor / coroutine body a `receive()` / `CORO_YIELD`
    // resumes the body after a FIBER context-switch, which this block-local
    // model does not represent. (The switch keeps only the ABI's callee-saved
    // set: CORO_YIELD is a full caller-saved clobber and `receive()` a call,
    // so nothing volatile is live across either. Skipped until the model
    // treats the switch as the call it is.)
    if (fn && (fn->isActor() || fn->isCoroutine())) return;

    const size_t nb = cfg.numBlocks();
    ClobberRun run{cfg, fname, nb, std::vector<ClobberVState>(nb, clobberAllValid()),
                   std::vector<ClobberVState>(nb, clobberAllValid())};

    // Greatest-fixpoint iteration; the meet is register-wise AND.
    solveForwardValidity(cfg, nb, clobberEntryState(), clobberAllValid(), run.inS, run.outS,
        [](ClobberVState& acc, const ClobberVState& p, bool) {
            for (size_t r = 0; r < kFileSpan; ++r) {
                acc.gpr[r] = acc.gpr[r] && p.gpr[r];
                acc.xmm[r] = acc.xmm[r] && p.xmm[r];
                acc.k[r] = acc.k[r] && p.k[r];
            }
        },
        [&](CFGBlock* b, const ClobberVState& in) { return run.transfer(b, in, /*report=*/false); },
        [](const ClobberVState& a, const ClobberVState& b) { return a.gpr == b.gpr && a.xmm == b.xmm && a.k == b.k; });

    run.traceValidity();
    run.reportPass();
}


// ----------------------------------------------------------------------------
// Uninitialized frame-slot read (MUST) analysis — the MEMORY companion to
// verifyNoClobberedUse. On the final physical IR a frame slot [RBP+disp] is
// "valid" (safe to read) at a point iff on EVERY reaching path it was, before
// that point, either written by a direct store (MOV_MR family) OR had its
// address taken by an LEA. The LEA case is the soundness crux: once &slot
// escapes, a callee may write through it (memset / a ctor), so
// we must treat the slot as initialised from the LEA onward or we'd false-
// positive on every memset'd buffer, sret slot and ctor'd local. A direct
// LOAD of a not-valid slot reads stack garbage on some path — the memory
// analogue of the verifyNoClobberedUse register miscompile, and the class
// that lets a spill/loop-carried slot or a struct/closure-env field be read
// before it is ever written. Greatest-fixpoint over the set of valid disps;
// meet = intersection over preds; entry = {} (a fresh frame holds nothing);
// top = the universe of all referenced slots. Address-taken ⇒ valid keeps it
// SOUND (no false positives) at the cost of missing a genuine uninit read
// whose &slot escaped but was never actually written — the conservative
// direction, matching the "0 suite false positives" bar.
static void verifyNoUninitSlotRead(CFG& cfg) {
    if (!phorm_verify::enabled()) return;
    Function* fn = cfg.function;
    if (!fn) return;
    // Same fiber exclusion as verifyNoClobberedUse: a coroutine/actor body's
    // frame survives CORO_YIELD / receive across a runtime context-switch,
    // which the block-local model here doesn't yet account for. Skip for
    // parity until modelled.
    if (fn->isActor() || fn->isCoroutine()) return;
    // FRAMED FUNCTIONS ONLY. Everything below keys a frame slot by its [RBP+disp]
    // displacement, and that identification holds only while RBP IS the frame
    // pointer. Under frame-pointer omission (the -O1/-O2 default) frame_finalize
    // rebinds every slot to [RSP + stackSize + disp] and RBP becomes an ordinary
    // callee-saved GPR the colourer hands out like any other -- so `[rbp - 8]`
    // there is a DATA access, a load at pointer-minus-8, and reading it as an
    // uninitialised local is a false positive.
    //
    // The check keeps its value where its model applies: the gate runs a
    // dedicated framed leg (configs/framed-jit-o2.conf, omit-fp=0).
    if (fn->useRspAddressing) return;
    std::string fname = std::string(fn->name.c_str());

    enum class Acc { None, Read, Write, AddrTaken };
    // Classify an instruction's access to a concrete RBP frame slot.
    auto classify = [](const Instruction& in, int32_t& disp) -> Acc {
        MemBasePos pos = memBasePos(in.op);
        if (pos == MemBasePos::None) return Acc::None;
        const MemOperand addr = memOperand(in);
        const RegAddr* r = std::get_if<RegAddr>(&addr);
        if (!r) return Acc::None;                              // unresolved abstract slot
        // LICM store promotion's preload reads the location DELIBERATELY on paths
        // where nothing wrote it: it must dominate the exit writeback, not merely
        // the header, or a 0-trip path clobbers the location with an undefined
        // register. Reading a stack slot cannot trap, and the writeback stores the
        // same bytes back, so the sequence is sound -- it is simply not a finding.
        // See FLAG_PROMO_PRELOAD for the measured case.
        if (in.hasFlag(FLAG_PROMO_PRELOAD)) return Acc::None;
        if (r->base != physGpr(x64::RBP)) return Acc::None;    // RSP/other base
        // Indexed `[RBP + idx*scale + disp]` is a stack-ARRAY element, not a fixed
        // scalar slot. This per-disp dataflow models scalar locals only; an element
        // read at a runtime index whose write went through a pointer (e.g. the omap
        // node-split `parent.keys[j] = parent.keys[j-1]` shift loop -- read via
        // [RBP+idx*4+disp], write via a base pointer) would false-flag as
        // uninitialised. Skip it. The colorer never assigns a spill slot at a runtime
        // index, so no real coverage is lost.
        if (r->index != NO_REG) return Acc::None;
        disp = r->disp;
        if (in.op == Op::LEA_R) return Acc::AddrTaken;          // &slot escapes
        if (pos == MemBasePos::Rd) return Acc::Write;  // store
        return Acc::Read;                                       // load / arith-from-mem
    };

    // Bound the lattice "top" by the slots actually referenced. A
    // NON-NEGATIVE [RBP+disp] is the caller's territory — saved RBP at +0,
    // the return address at +8, the home/shadow space, and stack-passed
    // incoming args (5th+) at +48 onward — all written by the caller before
    // the call, so valid on entry. Only this frame's own locals/spills
    // (disp < 0) start uninitialised.
    std::unordered_set<int32_t> universe;
    std::unordered_set<int32_t> entrySeed;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            int32_t d;
            if (classify(in, d) == Acc::None) continue;
            universe.insert(d);
            if (d >= 0) entrySeed.insert(d);
        }
    }
    if (universe.empty()) return;

    // Declared ABOVE `transfer` so the reporting pass inside it can name WHICH
    // in-edge leaves the slot unwritten. For an uninit-slot read that is the whole
    // question -- "some reaching path" is the finding, and the per-predecessor
    // breakdown is what turns it into a place to look. The fixpoint below fills
    // these; during the reporting pass they hold the converged state.
    const size_t nb = cfg.numBlocks();
    std::vector<std::unordered_set<int32_t>> inS(nb), outS(nb);
    for (size_t i = 0; i < nb; ++i) { inS[i] = universe; outS[i] = universe; }  // top

    auto transfer = [&](CFGBlock* blk, std::unordered_set<int32_t> valid,
                        bool report) -> std::unordered_set<int32_t> {
        auto& ins = blk->irBlock->instructions;
        for (size_t idx = 0; idx < ins.size(); ++idx) {
            int32_t disp = 0;
            Acc a = classify(ins[idx], disp);
            if (a == Acc::Read) {
                if (report && !valid.count(disp)) {
                    std::ostringstream loc;
                    loc << blockId(blk) << "[" << idx << "]";
                    std::ostringstream det;
                    det << "frame slot [RBP" << (disp < 0 ? "" : "+") << disp
                        << "] read while uninitialised — no store or address-escape on"
                           " some reaching path (uninit spill/loop-carried slot, or a"
                           " struct / closure-env field never written before use)";
                    // The reading instruction, and which in-edges leave the slot
                    // unwritten. Without the instruction the report names only a
                    // slot and a block, leaving the reader to find the access among
                    // every frame reference in the function; without the in-edges
                    // it says "some reaching path" and never which one.
                    det << " | instr: " << renderInstr(ins[idx]);
                    det << " | in-edges:";
                    if (blk->predecessors.empty()) det << " <entry/none>";
                    for (CFGBlock* p : blk->predecessors) {
                        if (!p) { det << " <null>"; continue; }
                        const bool written = p->reachable && p->id < nb &&
                                             outS[p->id].count(disp) != 0;
                        det << " " << blockId(p) << "="
                            << (written ? "written" : "UNWRITTEN");
                    }
                    phorm_verify::record("post-cc_lowering", fname, loc.str(),
                                         "uninit-slot-read", det.str());
                }
            } else if (a == Acc::Write) {
                valid.insert(disp);
            } else if (a == Acc::AddrTaken) {
                // &slot escapes: a callee may write through it anywhere within
                // the object it bases (sret fill, memset/memcpy, a ctor). The
                // object occupies [disp, 0) of this frame — it cannot extend
                // below its own base, nor above RBP into the caller's area —
                // so validate every frame slot at or above the escaped base.
                // This is what makes an interior read sound (the payload field
                // an enum DROP loads, a struct/buffer element) without masking
                // a deeper spill slot that sits below every escaped base (the
                // loop_cap / parallel uninit-spill class we DO want to catch).
                for (int32_t d : universe)
                    if (d >= disp && d < 0) valid.insert(d);
            }
        }
        return valid;
    };

    // Entry: a fresh frame, only caller-owned +disp slots valid. The meet is intersection.
    using SlotSet = std::unordered_set<int32_t>;
    solveForwardValidity(cfg, nb, entrySeed, SlotSet{}, inS, outS,
        [](SlotSet& acc, const SlotSet& p, bool first) {
            if (first) { acc = p; return; }
            for (auto it = acc.begin(); it != acc.end(); )
                it = p.count(*it) ? std::next(it) : acc.erase(it);
        },
        [&](CFGBlock* b, const SlotSet& in) { return transfer(b, in, /*report=*/false); },
        [](const SlotSet& a, const SlotSet& b) { return a == b; });

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || blk->id >= nb) continue;
        transfer(blk.get(), inS[blk->id], /*report=*/true);
    }
}


// Public entry point: run both final-IR soundness checks. Shared between the
// end of OptimizationPipeline::run and ModuleLoader's import-time verification
// (pmods store final post-cc_lowering IR, so the same checks apply).
// ---- Parameter-marshal value identity (final IR, entry block) -------------
// verifyNoClobberedUse above tracks register *validity* (is SOME value defined),
// not *identity* (is it the RIGHT value). The entry param-marshal is a parallel
// copy: each ABI arrival register (RCX/RDX/R8/R9, XMM0..3) holds its parameter's
// incoming value, and the marshal must route each to its home slot or colour. A
// correct sequentialisation READS every arrival register's incoming value (homes
// it, copies it to a colour, or relocates it to a scratch) BEFORE any move
// overwrites that register.
//
// The bug this catches: a register-resident param whose COLOUR lands on a LATER
// param's arrival register emits `MOV_RR thatReg, src` (a valid def, so the
// validity check is satisfied) BEFORE that later param's incoming value has been
// read by anything, destroying it. Its home-store then stores the wrong value.
// It is invisible to every other verifier: the SSA is valid (validateSsa), the
// colouring is value-sound (RegisterValueFlow), and the register is validly
// defined (verifyNoClobberedUse).
//
// Check: an arrival register's incoming value must be CONSUMED (read at least
// once — homed, copied to a colour, or relocated) before the register is
// overwritten. Overwriting an arrival register that still holds its OWN,
// not-yet-consumed incoming value loses that parameter → flag the overwrite.
// A legitimate relocation (`MOV scratch, arrivalReg` then home from scratch)
// READS the arrival register first, so it's consumed and the later overwrite is
// fine — no false positive (apply4w relocates f2 R9→RCX before homing).
static void verifyParamMarshal(CFG& cfg) {
    if (!phorm_verify::enabled() || !cfg.function) return;
    Function* fn = cfg.function;
    // Same fiber exclusion as verifyNoClobberedUse: the body resumes after a
    // context switch, which the arrival-reg model does not represent.
    if (fn->isActor() || fn->isCoroutine()) return;
    CFGBlock* entry = cfg.entry;
    if (!entry || !entry->reachable) return;
    const std::string fname(fn->name.c_str());

    constexpr int OTHER = -2;  // holds a computed / non-arrival value

    // Arrival registers are the ABI param registers THIS function's register-
    // passed parameters actually arrive in -- NOT all four GPR/XMM param slots.
    // A 2-int-param function arrives in RCX/RDX only; R8/R9 are free caller-
    // saved scratch the marshal may legitimately MOV a param into (its assigned
    // colour). Treating that write as "destroying R9's incoming parameter" is a
    // false positive.
    //
    // THE REGISTERS ARE THE ONES cc_lowering RECORDED (`Function::paramArrivals`),
    // placed by the one ABI classifier while it still had the parameter TYPES.
    // Assigning by Win64 POSITION, or taking each parameter's class from its
    // register (by now a physical colour with no class left in it), would be
    // wrong under SysV (independent integer and FP sequences): it would expect
    // `push(Array*, _Hit{double,int})`'s int in RDX when it arrives in RSI, and
    // report the correct marshal as a clobber.
    // (Degrades to inert -- never a false positive -- when nothing was recorded,
    // e.g. a pmod-deserialised function.)
    constexpr int kSpan = static_cast<int>(kFileSpan);   // hardware indices of one file
    std::array<bool, kFileSpan> arrivalGprSet{}, arrivalXmmSet{};
    {
        if (fn->hiddenRetPtrVReg != NO_REG && x64::PARAM_REG[0] >= 0 && x64::PARAM_REG[0] < kSpan)
            arrivalGprSet[x64::PARAM_REG[0]] = true;  // sret pointer (RCX / RDI)
        // Only a parameter the function READS has an incoming value to lose. An unused
        // one (no vreg; cc_lowering indexes `paramVirtRegs` in step with these) leaves
        // its arrival register as free scratch: `param6(float a..f)` using only e and
        // f legally colours f into XMM2, and spilling it there is not homing `c`.
        for (size_t i = 0; i < fn->paramArrivals.size(); ++i) {
            if (i < fn->paramVirtRegs.size() && fn->paramVirtRegs[i] == NO_REG) continue;
            const x64::AbiArgPlacement& a = fn->paramArrivals[i];
            if (a.reg >= 0 && a.reg < kSpan) (a.isFP ? arrivalXmmSet : arrivalGprSet)[a.reg] = true;
            if (a.reg2 >= 0 && a.reg2 < kSpan) (a.isFP2 ? arrivalXmmSet : arrivalGprSet)[a.reg2] = true;
        }
    }
    auto isArrivalGpr = [&](int r) { return r >= 0 && r < kSpan && arrivalGprSet[r]; };
    auto isArrivalXmm = [&](int r) { return r >= 0 && r < kSpan && arrivalXmmSet[r]; };

    // tok[reg] = arrival token currently in the register (the reg's own id for
    // an arrival reg at entry; OTHER otherwise). Token namespace: GPR arrival
    // regs use their index; XMM arrival regs use index + kSpan (no collision).
    // consumed[tok] = that arrival value has been read at least once.
    std::array<int, kFileSpan> gtok{}, xtok{};
    std::array<bool, 2 * kFileSpan> consumed{};
    for (int r = 0; r < kSpan; ++r) {
        gtok[r] = isArrivalGpr(r) ? r : OTHER;
        xtok[r] = isArrivalXmm(r) ? (r + kSpan) : OTHER;
    }

    auto markRead = [&](VReg r, bool fp) {
        if (!x64::isPhysicalIndex(r)) return;
        const int tok = fp ? xtok[hwIndex(r)] : gtok[hwIndex(r)];
        if (tok >= 0) consumed[tok] = true;
    };

    auto& ins = entry->irBlock->instructions;
    for (size_t idx = 0; idx < ins.size(); ++idx) {
        const Instruction& in = ins[idx];

        // A register→memory store homes a value. The bug: it reads an arrival
        // register R that (a) now carries a DIFFERENT parameter's token (R was
        // overwritten), and (b) R's OWN incoming parameter was never consumed —
        // i.e. R's parameter was destroyed before it was read, and the wrong
        // parameter is being homed. Bounded to stores (so ordinary post-marshal
        // reuse of an arrival reg as scratch is never flagged) and gated on
        // !consumed[self] (so a legitimate RELOCATION — which reads R first,
        // marking self consumed — is not flagged: apply4w moves f2 R9→RCX and
        // homes from RCX; RCX's own param n was already read, so no flag).
        const bool isStore = in.op == Op::MOV_MR || in.op == Op::MOVSD_MR ||
                             in.op == Op::MOVSS_MR;
        if (isStore && x64::isPhysicalIndex(in.rs1)) {
            const bool fp = in.isRsFP();
            const int src = static_cast<int>(hwIndex(in.rs1));
            const bool srcIsArrival = fp ? isArrivalXmm(src) : isArrivalGpr(src);
            const int held = fp ? xtok[src] : gtok[src];
            const int self = fp ? (src + kSpan) : src;
            if (srcIsArrival && held >= 0 && held != self && !consumed[self]) {
                std::ostringstream loc; loc << "entry[" << idx << "]";
                std::ostringstream det;
                det << (fp ? x64::xmmName(static_cast<int8_t>(src))
                           : x64::gprName(static_cast<int8_t>(src)))
                    << " is homed to a frame slot but its incoming parameter was"
                       " destroyed before it was read — the register now carries the"
                       " value that arrived in "
                    << (held >= kSpan ? x64::xmmName(static_cast<int8_t>(held - kSpan))
                                   : x64::gprName(static_cast<int8_t>(held)))
                    << ", so the WRONG parameter is stored. Param parallel-copy"
                       " lost-copy: a register param's colour landed on this arrival"
                       " register and clobbered it before it was homed.";
                // The premise, so a verdict can be checked: the arrival set it was
                // computed from.
                det << " | arrivals:";
                for (int r = 0; r < kSpan; ++r)
                    if (arrivalGprSet[r]) det << " " << x64::gprName(static_cast<int8_t>(r));
                for (int r = 0; r < kSpan; ++r)
                    if (arrivalXmmSet[r]) det << " " << x64::xmmName(static_cast<int8_t>(r));
                phorm_verify::record("post-cc_lowering", fname, loc.str(),
                                     "param-marshal-clobber", det.str());
            }
        }

        // Reads consume the token currently in each source register, classed
        // per the operand-shape Cls (the authority -- a folded SSE op's GPR
        // memory base/index must not be read as XMM; mirrors verifyNoClobberedUse).
        const opshape::OperandShape sh = opshape::operandShape(in.op);
        // A mask register is never a parameter's arrival register: its reads are no token's.
        auto readSlot = [&](VReg r, const opshape::Slot& sl, bool flag) {
            const RegCls c = slotCls(sl, r, flag);
            if (c != RegCls::Mask) markRead(r, c == RegCls::Vec);
        };
        readSlot(in.rs1, sh.rs1, in.isRsFP());
        readSlot(in.rs2, sh.rs2, in.isRsFP());
        readSlot(in.rs3, sh.rs3, in.isRsFP());
        if (InstrAccess::isRdUse(in.op)) readSlot(in.rd, sh.rd, in.isRdFP());  // stores
        for (size_t i = 0; i < in.callArgs.size(); ++i)
            markRead(in.callArgs[i], ((in.xmmArgMask >> i) & 1u) != 0);
        if (in.op == OpRegistry::RETURN) markRead(in.retValue, in.hasFlag(FLAG_RESULT_FP));

        // Effects: a reg→reg move carries the source token; any other write
        // installs a non-arrival value. (Stores define no register.)
        const VReg d = InstrAccess::getDef(in);
        if (x64::isPhysicalIndex(d) && slotCls(sh.rd, d, in.isRdFP()) != RegCls::Mask) {
            const bool dfp = slotIsFP(sh.rd, in.isRdFP());
            const bool isMove = in.op == Op::MOV_RR || in.op == Op::MOVSD_RR ||
                                in.op == Op::MOVSS_RR || in.op == Op::COPY;
            int newTok = OTHER;
            if (isMove && x64::isPhysicalIndex(in.rs1))
                newTok = in.isRsFP() ? xtok[hwIndex(in.rs1)] : gtok[hwIndex(in.rs1)];
            (dfp ? xtok : gtok)[hwIndex(d)] = newTok;
        }
    }
}

// ============================================================================
// verifyOutgoingMarshal — outgoing arg-marshal parallel-move soundness
// ============================================================================
//
// The symmetric counterpart to verifyParamMarshal (which guards the INCOMING
// entry marshal). At a call site, CCLowering emits a parallel move routing each
// outgoing argument into its ABI parameter register (RCX/RDX/R8/R9, XMM0..3);
// CopyEliminationSsa sequentialises it, breaking any register cycle with a
// scratch register. A CORRECT sequentialisation writes each parameter register
// EXACTLY ONCE (its final argument value) and breaks cycles through a NON-
// parameter scratch — so no call-operand register is ever written twice.
//
// The bug this catches: the cycle-break scratch picker choosing a register that is
// itself a parameter-register destination already holding a marshalled argument.
// (A scratch fallback that returned XMM0 unconditionally would break when all of
// XMM0-5 are touched, as in a 6-float-arg call: XMM0 is then a live destination,
// and the `XMM0 = pivot` save clobbers argument 0 before the CALL reads it.)
// Signature: a register that is a CALL operand is written
// two-or-more times within the contiguous reg-reg move run immediately
// preceding the CALL. Sound (no false positive): a correct marshal never
// re-writes a live param-register destination — distinct destinations, written
// once each, cycles broken through a non-operand scratch.
static void verifyOutgoingMarshal(CFG& cfg) {
    if (!phorm_verify::enabled() || !cfg.function) return;
    const std::string fname(cfg.function->name.c_str());
    for (auto& cb : cfg.blocks) {
        if (!cb->reachable || !cb->irBlock) continue;
        auto& ins = cb->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            const Instruction& call = ins[i];
            if (call.op != OpRegistry::CALL &&
                call.op != OpRegistry::CALL_INDIRECT) continue;

            // Call-operand param registers, keyed [isFP][reg]. callArgs holds
            // the physical param regs after lowering; xmmArgMask gives FP-ness
            // per arg index (GPR reg 0 and XMM reg 0 must not collide).
            std::array<std::array<bool, kFileSpan>, 2> isOperand{};
            for (size_t a = 0; a < call.callArgs.size(); ++a) {
                VReg r = call.callArgs[a];
                if (!x64::isPhysicalIndex(r)) continue;
                isOperand[((call.xmmArgMask >> a) & 1u) ? 1 : 0][hwIndex(r)] = true;
            }

            // Find the start of the contiguous reg-reg move run feeding the
            // CALL (the overflow stores and any arithmetic that ends the run
            // break the walk).
            size_t runStart = i;
            for (size_t j = i; j-- > 0; ) {
                const Instruction& m = ins[j];
                if (m.op == OpRegistry::NOP) { runStart = j; continue; }
                if (!isRegToRegMove(m.op)) break;
                runStart = j;
            }

            // A call-operand register written twice is NOT automatically a
            // clobber: a sound parallel-move sequentialisation legitimately
            // STAGES a value through a register (e.g. `RCX<-R13; RDX<-RCX;
            // RCX<-R14` -- RCX's first value is CONSUMED by `RDX<-RCX` before
            // RCX is overwritten, so RCX's final value R14 is correct). The
            // real clobber (sum6) is when a call-operand is overwritten while
            // its prior value is still UNREAD -- the parallel-move cycle-break
            // parked a scratch value in a live argument register. Scan the run
            // forward, tracking per-register "written and not yet read": a
            // write to a call-operand that is still dirty-unread loses the
            // argument.
            std::array<std::array<bool, kFileSpan>, 2> dirtyUnread{};
            for (size_t j = runStart; j < i; ++j) {
                const Instruction& m = ins[j];
                if (!isRegToRegMove(m.op)) continue;
                // The move READS its source first (consumes whatever was there).
                if (x64::isPhysicalIndex(m.rs1)) dirtyUnread[m.isRsFP() ? 1 : 0][hwIndex(m.rs1)] = false;
                // Then WRITES its destination.
                const VReg d = m.rd;
                if (!x64::isPhysicalIndex(d)) continue;
                const int fp = m.isRdFP() ? 1 : 0;
                if (isOperand[fp][hwIndex(d)] && dirtyUnread[fp][hwIndex(d)]) {
                    std::ostringstream loc;
                    loc << blockId(cb.get()) << "[" << i << "]";
                    std::ostringstream det;
                    det << (fp ? x64::xmmName(static_cast<int8_t>(hwIndex(d)))
                               : x64::gprName(static_cast<int8_t>(hwIndex(d))))
                        << " is a call-argument register overwritten at run-index "
                        << j << " while its prior value was still unread — the"
                           " parallel-move cycle-break parked a scratch value in a"
                           " live argument register, clobbering an argument before"
                           " the call reads it.";
                    phorm_verify::record("post-cc_lowering", fname, loc.str(),
                                         "outgoing-marshal-clobber", det.str());
                }
                dirtyUnread[fp][hwIndex(d)] = true;  // newly written, not yet read
            }
        }
    }
}

// Post-pipeline backstop for ASM_BLOCK frame-pointer invariants. The type
// checker rejects asm bodies that write RBP/RSP, but a transform could
// synthesize a payload-level write that wasn't there before, and an inner
// instruction conversion that miscoded operand-position-to-rd-slot mapping
// could land a synthetic write to RBP/RSP that the typecheck never saw. This
// catches it cheaply at the final IR.

static void verifyAsmFrameInvariants(CFG& cfg) {
    if (!phorm_verify::enabled()) return;
    Function* fn = cfg.function;
    if (!fn) return;
    std::string fname = std::string(fn->name.c_str());
    forEachAsmBlock(cfg, [&](CFGBlock& blk, size_t idx, const AsmBlockPayload& pl) {
        // Walk inner-instruction destinations. RBP=5, RSP=4 in the x64
        // GPR encoding. Anything that writes one is a frame-invariant
        // violation -- the host's existing UNWIND_INFO covers the block's
        // RIP range and assumes RBP/RSP are unchanged.
        for (size_t k = 0; k < pl.instructions.size(); ++k) {
            const auto& inner = pl.instructions[k];
            if (inner.rd == NO_REG) continue;
            // An XMM destination can't be RBP/RSP. payload.instructions holds
            // EncoderInstruction (base), not transphorm::Instruction: the same rule, by function.
            if (opshape::rdIsXmm(inner)) continue;
            // A memory STORE encodes its base register in rd
            // (mem_base_pos == Rd) -- e.g. an #asm stack-local store
            // `MOV [scratch], rax` has rd == RBP/RSP as the ADDRESS BASE,
            // not a write of the register. That's frame-safe (it touches
            // stack memory, not the rbp/rsp register the host UNWIND_INFO
            // depends on). Only a true register def of rbp/rsp
            // (MOV rbp, ...; POP rbp; ADD rsp, ... -- mem_base_pos == None)
            // is the violation, so skip base-register-in-rd store forms.
            if (desc(inner.op).mem_base_pos == MemBasePos::Rd) continue;
            int rd = static_cast<int>(hwIndex(inner.rd));
            if (rd != x64::RSP && rd != x64::RBP) continue;
            std::ostringstream loc;
            loc << blockId(&blk) << "[" << idx << "].asm[" << k << "]";
            std::ostringstream det;
            det << "ASM_BLOCK inner instruction writes "
                << x64::gprName(static_cast<int8_t>(rd))
                << " -- frame pointer / stack pointer must remain unchanged"
                   " across an asm block (host UNWIND_INFO covers the"
                   " block's RIP range and depends on RBP/RSP being stable)";
            phorm_verify::record("post-pipeline", fname, loc.str(),
                                 "asm-frame-touch", det.str());
        }
    });
}

// ASM_BLOCK input marshal soundness. Each `#asm in(regX, exprX)` constraint
// lowers to a COPY <phys_X>, <expr_X_vreg> immediately preceding the
// ASM_BLOCK. Two DIFFERENT `in()` expressions produce two DISTINCT source
// vregs at IRGen, so two pins bound to distinct vregs must hold distinct
// values when the block starts. One value in two pins is a silent miscompile:
// regalloc coalesced two interfering values (the Teddy scanner after loop
// rotation: `in(r10,hi0)` and `in(r13,lo2)` both read rdx), or
// the marshal read a pin an earlier marshal had already overwritten (the
// linear-scan allocator's `mov rsi, r8 ; mov rdi, rsi` in `_onepass_run_at`).
//
// The check runs the marshal symbolically rather than comparing source register
// NAMES: every register and memory operand stands for the value it held when the
// window began, and each move rebinds its destination. Comparing names missed the
// second shape (rsi, rdi and r8 are three names) and had to waive a register
// legally reloaded between two marshals (`mov rdx, rbx ; mov rbx, [rbp-104] ;
// mov r9, rbx`); values get both right.
// The pin pair a payload's equalInputPinPairs keys it as.
uint32_t asmPinPairKey(uint8_t a, uint8_t b, bool isXmm) {
    if (a > b) std::swap(a, b);
    return (isXmm ? 0x10000u : 0u) | (static_cast<uint32_t>(a) << 8) | b;
}

// phorm_verify::captureAsmEqualInputs (verify.h): which input pins hold ONE value -- the
// marshal moves into them (the run of register moves into physical registers that ends at the
// block) read sources of one SSA origin through value copies (InstrAccess::traceSsaFpOrigin for an XMM pin,
// traceSsaCopyOrigin for a GPR one: `f(x, x)`, or one constant's copies after inlining). Read
// from the marshal, not the payload's input vregs, which keep the callee's names when the
// block is inlined. verifyAsmInputMarshal exempts exactly these pairs: one value in two pins
// after allocation is the allocator's fault only when the pins held two values before it.
void phorm_verify::captureAsmEqualInputs(CFG& cfg) {
    if (!phorm_verify::enabled()) return;
    Function* fn = cfg.function;
    if (!fn || fn->asmBlockPayloads.empty()) return;
    const SsaDefUse du = buildSsaDefUse(cfg, nullptr);
    auto findDef = [&](VReg v) -> const Instruction* {
        auto it = du.defOf.find(v);
        return it == du.defOf.end() ? nullptr : it->second;
    };
    forEachAsmBlock(cfg, [&](CFGBlock& blk, size_t idx, const AsmBlockPayload&) {
        const auto& ins = blk.irBlock->instructions;
        AsmBlockPayload& pl = fn->asmBlockPayloads[static_cast<size_t>(ins[idx].asmBlockPayloadIdx)];
        pl.equalInputPinPairs.clear();
        std::map<std::pair<int, bool>, VReg> originOf;   // (pin, isXmm) -> marshalled value's origin
        for (size_t k = idx; k > 0; --k) {
            const Instruction& C = ins[k - 1];
            const VReg src = InstrAccess::moveSource(C);
            if (src == NO_REG || !x64::isPhysicalIndex(C.rd)) break;
            const bool isXmm = C.isRdFP();
            const VReg o = isXmm ? InstrAccess::traceSsaFpOrigin(*fn, src, findDef)
                                 : InstrAccess::traceSsaCopyOrigin(*fn, src, findDef);
            originOf.emplace(std::make_pair(static_cast<int>(hwIndex(C.rd)), isXmm), o);
        }
        auto note = [&](const std::vector<uint8_t>& physes, bool isXmm) {
            for (size_t i = 0; i < physes.size(); ++i)
                for (size_t j = i + 1; j < physes.size(); ++j) {
                    auto a = originOf.find({physes[i], isXmm});
                    auto b = originOf.find({physes[j], isXmm});
                    if (a != originOf.end() && b != originOf.end() && a->second == b->second)
                        pl.equalInputPinPairs.push_back(asmPinPairKey(physes[i], physes[j], isXmm));
                }
        };
        note(pl.inputPhysGPR, false);
        note(pl.inputPhysXMM, true);
    });
}

static void verifyAsmInputMarshal(CFG& cfg) {
    if (!phorm_verify::enabled()) return;
    Function* fn = cfg.function;
    if (!fn) return;
    std::string fname = std::string(fn->name.c_str());
    forEachAsmBlock(cfg, [&](CFGBlock& blk, size_t idx, const AsmBlockPayload& pl) {
        const auto& ins = blk.irBlock->instructions;
        // The window: the run of register moves and loads that ends at the block.
        // RegRewrite has turned the marshal COPYs into those two shapes, and
        // nothing else may be scheduled between a marshal and its block.
        size_t start = idx;
        while (start > 0) {
            const Instruction& C = ins[start - 1];
            if (!isRegToRegMove(C.op) && !isMemLoad(C.op)) break;
            if (!x64::isPhysicalIndex(C.rd)) break;
            --start;
        }
        std::map<std::vector<int>, int> valueIds;
        auto valueId = [&](std::vector<int> key) {
            return valueIds.emplace(std::move(key), static_cast<int>(valueIds.size()))
                .first->second;
        };
        // GPR and XMM share the post-RA index space, so a register is keyed with its file.
        auto regKey = [](int phys, bool isXmm) { return (isXmm ? 0x100 : 0) | (phys & 0xff); };
        std::unordered_map<int, int> held;        // regKey -> value id
        std::unordered_map<int, size_t> writtenAt; // regKey -> index of its last marshal
        auto valueOf = [&](int key) {
            auto it = held.find(key);
            return it != held.end() ? it->second : valueId({0, key});
        };
        auto addrValue = [&](VReg reg) {
            return reg == NO_REG ? -1 : valueOf(regKey(static_cast<int>(hwIndex(reg)), false));
        };
        for (size_t k = start; k < idx; ++k) {
            const Instruction& C = ins[k];
            const bool isXmm = C.isRdFP();
            int v = -1;
            if (isMemLoad(C.op)) {
                const int op = static_cast<int>(C.op);
                const MemOperand src = memOperand(C);
                if (const RegAddr* r = std::get_if<RegAddr>(&src))
                    v = valueId({1, op, addrValue(r->base), addrValue(r->index), r->scale,
                                 r->disp, r->seg});
                else if (const SlotAddr* s = std::get_if<SlotAddr>(&src))
                    v = valueId({2, op, static_cast<int>(s->slot.raw), s->offset});
                else if (const GlobalAddr* g = std::get_if<GlobalAddr>(&src))
                    v = valueId({3, op, static_cast<int>(g->module.index()), g->offset});
                else if (const TlsAddr* t = std::get_if<TlsAddr>(&src))
                    v = valueId({4, op, static_cast<int>(t->module.index()), t->offset});
                else
                    v = valueId({5, op, std::get<RodataAddr>(src).offset});
            } else {
                v = valueOf(regKey(static_cast<int>(hwIndex(C.rs1)), isXmm));
            }
            const int key = regKey(static_cast<int>(hwIndex(C.rd)), isXmm);
            held[key] = v;
            writtenAt[key] = k;
        }
        auto describePin = [&](uint8_t phys, bool isXmm) {
            const char* name = isXmm ? x64::xmmName(static_cast<int8_t>(phys))
                                     : x64::gprName(static_cast<int8_t>(phys));
            auto it = writtenAt.find(regKey(phys, isXmm));
            if (it == writtenAt.end())
                return std::string(name) + " (not written by the marshal)";
            return std::string(name) + " <- " + renderInstr(ins[it->second]);
        };
        auto checkPins = [&](const std::vector<int>& vregs,
                             const std::vector<uint8_t>& physes,
                             bool isXmm) {
            for (size_t i = 0; i + 1 < physes.size(); ++i) {
                for (size_t j = i + 1; j < physes.size(); ++j) {
                    if (vregs[i] == vregs[j]) continue;  // user-duplicated input
                    if (valueOf(regKey(physes[i], isXmm)) != valueOf(regKey(physes[j], isXmm)))
                        continue;
                    // One value before allocation too (captureAsmEqualInputs): not a merge.
                    const uint32_t pair = asmPinPairKey(physes[i], physes[j], isXmm);
                    if (std::find(pl.equalInputPinPairs.begin(), pl.equalInputPinPairs.end(), pair) !=
                        pl.equalInputPinPairs.end())
                        continue;
                    std::ostringstream loc;
                    loc << blockId(&blk) << "[" << idx << "]";
                    std::ostringstream det;
                    det << "two distinct #asm input pins hold the same value at the block: "
                        << describePin(physes[i], isXmm) << " AND "
                        << describePin(physes[j], isXmm)
                        << ", but their IRGen source vregs were distinct (v" << vregs[i]
                        << " for input pin " << (int)i << " vs v" << vregs[j]
                        << " for input pin " << (int)j
                        << ") -- regalloc merged two interfering values or the marshal read"
                           " a pin it had already overwritten, a silent miscompile of the"
                           " asm block";
                    phorm_verify::record("post-pipeline", fname, loc.str(),
                                         "asm-input-marshal", det.str());
                }
            }
        };
        checkPins(pl.inputVregsGPR, pl.inputPhysGPR, /*isXmm=*/false);
        checkPins(pl.inputVregsXMM, pl.inputPhysXMM, /*isXmm=*/true);
    });
}

// module_global_segments 1b: every GLOBAL_ADDR must carry an owning-module identity -- sym::NO_MODULE for a
// script/no-module own global, else a real module qualifier. Instr::global_addr requires + normalizes it
// (empty -> NO_MODULE), so a raw non-factory construction leaving it truly unset is the only way to fail.
// Catch it before the resolver, which would silently default to ownGlobalBase and mis-place the address.
// Allocator-independent -- runs for both the SSA and legacy arms.
static void verifyGlobalAddrModule(CFG& cfg) {
    if (!phorm_verify::enabled()) return;
    Function* fn = cfg.function;
    std::string fname = fn ? std::string(fn->name.c_str()) : std::string("?");
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            if (in.op != OpRegistry::GLOBAL_ADDR) continue;
            const GlobalAddr g = std::get<GlobalAddr>(memOperand(in));
            if (g.module.empty() && g.module != sym::NO_MODULE) {
                phorm_verify::record("post-cc_lowering", fname,
                    blockId(blk.get()), "globaladdr-no-module",
                    "GLOBAL_ADDR offset=" + std::to_string(g.offset) +
                    " has no owning module -- the resolver would default to ownGlobalBase");
            }
        }
    }
}

// A DEF of RSP is the stack pointer MOVING, and only a few shapes may do that.
// A DEF of RSP is the stack pointer MOVING, and only a few shapes may do that.
// Virtuals and physregs share one index space, so a fresh vreg numbered 4 IS RSP
// (a `mov rsp, 4096` from a loop-invariant constant). RegRewrite's
// surviving-virtual check guards on `isVirtualReg(v)`, which is FALSE for
// index < 16, so an uncoloured LOW vreg is invisible to it end to end.
//
// The allowed shapes are taken from the producers, not guessed:
//   SUB_RI / ADD_RI  rsp, rsp, N   frame setup, teardown, outgoing-arg areas
//                                  (this file, emit_lower_runtime_ops.cpp)
//   MOV_RR           rsp, rbp      the framed epilogue (cfg/cfg.cpp)
// PUSH/POP need no entry: `getDef` returns `rd`, which for POP_R is the POPPED
// register and for PUSH_R is NO_REG, so neither reports RSP as its def. Inline asm
// writing rsp is covered by verifyAsmFrameInvariants.
//
// RSP ONLY, and NOT RBP. RBP is ALLOCATABLE under frame-pointer omission
// (`inphorm/x64_regs.h`: it goes last in the colour order, and `gprPhysToColor`
// returns a colour for it when `useRsp`), and frameless is the default. Frame
// SLOTS are written `[rbp + disp]` in the IR and rewritten RSP-relative by
// frame_finalize, so RBP's pervasive appearance is as a memory BASE -- a use,
// not a def -- and an allocated `mov rbp, rax` is ordinary. RSP is the only GPR
// that is never allocatable, so it is the only one with this invariant.
//
// Allocator-independent -- an illegitimate RSP def is wrong under either arm.
static void verifyNoStackPointerDef(CFG& cfg) {
    if (!phorm_verify::enabled()) return;
    Function* fn = cfg.function;
    std::string fname = fn ? std::string(fn->name.c_str()) : std::string("?");
    const VReg rsp = physGpr(x64::RSP);
    const VReg rbp = physGpr(x64::RBP);
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            if (InstrAccess::getDef(in) != rsp) continue;
            // THE CALL FAMILY IS NOT IN SCOPE. `getDef` reports a call's RESULT
            // register (`callResult`), not a destination it writes as data, so a call
            // whose result slot happens to hold index 4 reads here as "defines rsp".
            // A call does move RSP -- it pushes a return address -- but implicitly,
            // per the ABI, and this rule cannot say anything useful about that.
            if (isCallOp(in.op))
                continue;
            // Index 4 is RSP in the GPR file and XMM4 in the XMM file, and post-RA
            // the two SHARE the vreg index space -- so this check MUST ask which
            // file rd names, or it reports every `movss xmm4, ...` as a stack-pointer
            // write. Measured: 28 such reports in floating_point_selftest before this
            // line existed.
            if (slotCls(opshape::operandShape(in.op).rd, in.rd, in.isRdFP()) != RegCls::Gpr) continue;
            // Relative to itself for the arithmetic forms, or restored from RBP by a
            // framed epilogue. `mov rsp, <imm>` and `mov rsp, <other reg>` are exactly
            // what this exists to catch, so neither is spelled allowed.
            const bool ok =
                ((in.op == Op::SUB_RI || in.op == Op::ADD_RI) && in.rs1 == rsp) ||
                (in.op == Op::MOV_RR && in.rs1 == rbp);
            if (ok) continue;
            phorm_verify::record("post-cc_lowering", fname, blockId(blk.get()),
                                 "stack-pointer-def",
                                 std::string("`") + renderInstr(in) +
                                 "` DEFINES rsp -- the stack pointer may only be"
                                 " adjusted relative to itself or restored from rbp");
        }
    }
}

// Every PHYSICAL register operand was built for the file its slot is in: physGpr in a GPR slot,
// physVec in an XMM one. Each file has its own numbers, so a register built with the wrong one
// would name a different register. This finds every such construction.
//
// Allocator-independent.
// Every register operand of `in` whose slot fixes a file, with whether that file is the XMM
// one: rd / rs1..rs3 by the op's shape (isRdFP / isRsFP), a RETURN's value by FLAG_RESULT_FP,
// and with `callArgs` a call's arguments by xmmArgMask -- which CC lowering writes, so only
// lowered code has it. A PHI's inputs are left out: xmmArgMask does not class them.
template <typename F>
static void forEachClassedOperand(const Instruction& in, bool callArgs, F&& f) {
    const opshape::OperandShape sh = opshape::operandShape(in.op);
    if (sh.rd.present())  f(in.rd,  slotCls(sh.rd,  in.rd,  in.isRdFP()), "rd");
    if (sh.rs1.present()) f(in.rs1, slotCls(sh.rs1, in.rs1, in.isRsFP()), "rs1");
    if (sh.rs2.present()) f(in.rs2, slotCls(sh.rs2, in.rs2, in.isRsFP()), "rs2");
    if (sh.rs3.present()) f(in.rs3, slotCls(sh.rs3, in.rs3, in.isRsFP()), "rs3");
    if (in.mask != NO_REG) f(in.mask, RegCls::Mask, "mask");
    if (callArgs && in.op != OpRegistry::PHI)
        for (size_t i = 0; i < in.callArgs.size(); ++i)
            f(in.callArgs[i], ((in.xmmArgMask >> i) & 1u) != 0 ? RegCls::Vec : RegCls::Gpr, "callArg");
    if (in.op == OpRegistry::RETURN) f(in.retValue, in.hasFlag(FLAG_RESULT_FP) ? RegCls::Vec : RegCls::Gpr, "retValue");
}

// A register file's name in a verifier report.
const char* regClsName(RegCls c) {
    return c == RegCls::Vec ? "XMM" : c == RegCls::Mask ? "MASK" : c == RegCls::Gpr ? "GPR" : "invalid";
}

static void verifyPhysicalOperandClasses(CFG& cfg) {
    if (!phorm_verify::enabled()) return;
    Function* fn = cfg.function;
    const std::string fname = fn ? std::string(fn->name.c_str()) : std::string("?");
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            forEachClassedOperand(in, /*callArgs=*/true, [&](VReg r, RegCls want, const char* slot) {
                if (r == NO_REG || !x64::isPhysicalIndex(r)) return;
                if (r.cls == want) return;
                phorm_verify::record("post-cc_lowering", fname, blockId(blk.get()),
                                     "physical-operand-class",
                                     std::string("`") + renderInstr(in) + "` " + slot +
                                     " is a physical " + regClsName(want) +
                                     " operand built as another file's register");
            });
        }
    }
}

void phorm_verify::checkOperandTypes(const CFG& cfg, const char* stage) {
    if (!phorm_verify::enabled() || !cfg.function) return;
    const Function& fn = *cfg.function;
    const std::string fname(fn.name.c_str());
    auto report = [&](const CFGBlock* blk, const Instruction& in, const char* slot, const char* kind,
                      const std::string& what) {
        phorm_verify::record(stage, fname, blockId(blk), kind,
                             std::string("`") + renderInstr(in) + "` " + slot + ": " + what);
    };
    auto typeName = [](VReg r) {
        return std::string(r.cls == RegCls::Vec ? "XMM" : r.cls == RegCls::Gpr ? "GPR" : "other") + "/" +
               std::to_string(r.bytes()) + (r.isSigned ? "s" : "");
    };
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            // Every operand carries the type its mint recorded.
            VRegList regs;
            InstrAccess::getAllUses(in, regs);
            regs.push_back(InstrAccess::getDef(in));
            for (VReg r : regs) {
                if (r == NO_REG || !x64::isVirtualReg(r)) continue;
                if (!fn.isMinted(r.vid())) {
                    report(blk.get(), in, "operand", "operand-unminted",
                           "v" + std::to_string(r.num()) + " was handed out by no mint");
                    continue;
                }
                const VReg rec = fn.vregOf(r.vid());
                if (r.cls != rec.cls || r.widthLog != rec.widthLog || r.isSigned != rec.isSigned)
                    report(blk.get(), in, "operand", "operand-type",
                           "v" + std::to_string(r.num()) + " carries " + typeName(r) + ", minted " + typeName(rec));
            }
            // Every slot's file is its register's. A call's arguments are not classed: before CC
            // lowering writes xmmArgMask their files are the callee's signature's.
            forEachClassedOperand(in, /*callArgs=*/false, [&](VReg r, RegCls want, const char* slot) {
                if (r == NO_REG || !x64::isVirtualReg(r)) return;
                const RegCls has = fn.typeOf(r).cls;
                if (has == want) return;
                report(blk.get(), in, slot, "operand-file",
                       std::string("a ") + regClsName(want) + " slot holds v" +
                       std::to_string(r.num()) + ", minted " + regClsName(has));
            });
        }
    }
}

void phorm_verify::checkFinalIr(CFG& cfg, bool ssaAllocator) {
    if (!phorm_verify::enabled()) return;
    CFG_PASS_TIME("Verify::FinalIr");
    // Allocator-independent invariants: run before the SSA-only gate below.
    verifyGlobalAddrModule(cfg);
    verifyNoStackPointerDef(cfg);
    verifyPhysicalOperandClasses(cfg);
    verifyAsmFrameInvariants(cfg);
    verifyAsmInputMarshal(cfg);
    // These checks encode SSA-allocator invariants (register-validity dataflow,
    // param-marshal shape). The legacy linear-scan allocator produces a different
    // (correct) shape they false-positive on, so combine PHORM_VERIFY with the
    // allocator: the legacy arm is covered by RegisterAllocator::verifyLegacyAllocation.
    if (!ssaAllocator) return;
    verifyNoClobberedUse(cfg);
    verifyNoUninitSlotRead(cfg);
    verifyParamMarshal(cfg);
    verifyOutgoingMarshal(cfg);
}

// Per-pass IR dump for the runSsaPass funnel -- see verify.h. Gated on
// `dump-pass-fn` (a substring matched against the function's mangled name). Prints
// each reachable block's instructions via renderInstr, plus the callArgs / PHI
// predecessor pairing (which renderInstr does not surface but is load-bearing for
// tracing value flow across a transform). Header names the pass so a diff of
// consecutive dumps pins which pass first dropped a def / left a dangling use.
void dumpPassIr(const CFG& cfg, const char* passName) {
    static const std::string tgt = kDumpPassFn.asStr();
    if (tgt.empty() || !cfg.function) return;
    if (std::string(cfg.function->name.c_str()).find(tgt) == std::string::npos) return;
    auto rn = [](VReg r) -> std::string {
        return r == NO_REG ? std::string("no_reg") : ("v" + std::to_string((int)r.num()));
    };
    fprintf(stderr, "[PASS %s] ======== %s fn=%p ========\n", passName, cfg.function->name.c_str(),
            (const void*)cfg.function);
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        // Block header carries BOTH edge sets by ID, not just the id+label.
        // Labels are NOT unique within a function (a nest emits `rangefor.cond`
        // / `rangefor.body` / `rangefor.end` once per level), and the only edge
        // rendering elsewhere is renderInstr's `-> <label>`, which is therefore
        // ambiguous: reconstructing a CFG from it merges the levels of a loop
        // nest. PHI `preds=[bN,...]` gives real edges only for blocks that have
        // a PHI; with succs/preds here the dump is a complete CFG on its own.
        // DELIBERATELY NOT `blockId`. bench/codegen_compare.phorm parses this
        // line and keys on it starting with 'b' (`charAt(t,0) == 'b'` plus a
        // "succs=[" test); `while.body#4:` would start with 'w' and the block
        // header would stop being recognised, silently. It already prints id AND
        // label, so it is unambiguous as it stands.
        fprintf(stderr, "[PASS %s] b%zu %s:", passName, blk->id, blk->irBlock->label.c_str());
        fprintf(stderr, "  succs=[");
        for (size_t s = 0; s < blk->successors.size(); ++s)
            fprintf(stderr, "%sb%zu", s ? "," : "", blk->successors[s]->id);
        fprintf(stderr, "] preds=[");
        for (size_t p = 0; p < blk->predecessors.size(); ++p)
            fprintf(stderr, "%sb%zu", p ? "," : "", blk->predecessors[p]->id);
        fprintf(stderr, "]");
        // Loop membership from the compiler's OWN LoopAnalysis, rather than
        // leaving a reader to re-derive dominators and back edges from the edge
        // sets above. The re-derivation reports the loops the EDGES imply, whereas
        // every pass in the pipeline acted on the loops recorded HERE, and the two
        // disagree precisely when a transform has restructured a loop.
        //
        // Reading blk->loop is safe: all three sites that destroy cfg.loops
        // (LoopAnalysis::run and the two block-removal paths in CfgSimplify)
        // null the per-block pointers in the same breath, so the field is
        // either live or null, never dangling.
        if (blk->loop && blk->loop->header)
            fprintf(stderr, " loop=b%zu depth=%zu%s", blk->loop->header->id,
                    blk->loop->depth(), blk->isLoopHeader ? " header" : "");
        fprintf(stderr, "\n");
        size_t i = 0;
        for (const auto& in : blk->irBlock->instructions) {
            std::string rendered;
            try { rendered = renderInstr(in); }
            catch (const std::exception& e) {
                rendered = std::string("<corrupt op=") + opToString(in.op)
                         + " rd=" + std::to_string((int)in.rd.num())
                         + " rs1=" + std::to_string((int)in.rs1.num())
                         + ": " + e.what() + ">";
            }
            catch (...) { rendered = "<corrupt>"; }
            fprintf(stderr, "[PASS %s]   [%zu] %s%s", passName, i++, rendered.c_str(),
                    callArgsText(in, *blk).c_str());
            // Frame traffic has to be COUNTABLE from the dump. Before
            // FrameFinalize a slot renders as `[rip + <packed FrameSlotId>]`
            // (805306369 is 0x30000001), textually identical to a genuine
            // rip-relative global, because renderInstr never surfaces the flag.
            if (slotAddress(in)) fprintf(stderr, "  ; FRAME_SLOT");
            // RAW operands. renderInstr prints the ASSEMBLY form, and for a
            // two-address op (`add v39, v40`) that shows the destination and the
            // second source while HIDING rs1 -- which is precisely the operand a
            // value-flow bug lands on.
            if (in.op != OpRegistry::PHI &&
                (in.rd != NO_REG || in.rs1 != NO_REG || in.rs2 != NO_REG || in.rs3 != NO_REG)) {
                fprintf(stderr, "  ; rd=%s rs1=%s rs2=%s", rn(in.rd).c_str(),
                        rn(in.rs1).c_str(), rn(in.rs2).c_str());
                if (in.rs3 != NO_REG) fprintf(stderr, " rs3=%s", rn(in.rs3).c_str());
            }
            // WIDTH AND TYPES. renderInstr prints `mov v247, v246` the same at every
            // width, and whether a move is a VALUE copy (InstrAccess::valueCopySource:
            // full width, same type on both ends) decides value-based interference --
            // so a dump without them cannot say why two vregs were or were not allowed
            // to share a register. `size` is the instruction's width (0 = default), `sx`
            // its FLAG_SIGNED; each virtual operand prints `name:<class><bytes>` from
            // Function::typeOf (`i` signed, `u` unsigned, `x` XMM, `?` untyped).
            // Appended after the raw operands: consumers (bench/codegen_compare.phorm)
            // cut the line at `; rd=`.
            {
                const Function& fn = *cfg.function;
                auto ty = [&](VReg r) -> std::string {
                    if (r == NO_REG || !x64::isVirtualReg(r)) return std::string();
                    const Function::VRegType t = fn.typeOf(r);
                    std::string s = rn(r) + ":";
                    if (t.xmm) s += "x";
                    if (!t.known) return s + "?";
                    s += t.isSigned ? "i" : "u";
                    return s + std::to_string((int)t.bytes);
                };
                std::string types;
                auto add = [&](VReg r) {
                    std::string t = ty(r);
                    if (t.empty()) return;
                    if (!types.empty()) types += " ";
                    types += t;
                };
                add(InstrAccess::getDef(in));
                VRegList us;
                InstrAccess::getUses(in, us);
                for (VReg u : us) add(u);
                fprintf(stderr, "  ; size=%u%s", (unsigned)in.size, in.hasFlag(FLAG_SIGNED) ? " sx" : "");
                if (!types.empty()) fprintf(stderr, " types=[%s]", types.c_str());
            }
            fprintf(stderr, "\n");
        }
    }
    fflush(stderr);
}

void phorm_verify::checkStrictSsa(CFG& cfg, AnalysisManager& am, const char* stage) {
    if (!phorm_verify::enabled()) return;
    CFG_PASS_TIME("Verify::StrictSsa");
    // A pass just mutated the IR and invalidated dominance; recompute it fresh so
    // the check reflects the post-pass CFG.
    am.getResult<DominanceAnalysis>(cfg);
    size_t nViol = 0;
    // By vreg: its defining block, and whether it has more than one def.
    std::vector<CFGBlock*> defBlkOf;
    std::vector<char> multiDefOf;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& in : blk->irBlock->instructions) {
            VReg d = InstrAccess::getDef(in);
            if (!x64::isVirtualReg(d)) continue;
            if (d.num() >= defBlkOf.size()) { defBlkOf.resize(d.num() + 1, nullptr); multiDefOf.resize(d.num() + 1, 0); }
            if (defBlkOf[d.num()]) multiDefOf[d.num()] = 1;
            else defBlkOf[d.num()] = blk.get();
        }
    }
    auto defBlockOf = [&](VReg v) -> CFGBlock* { return v.num() < defBlkOf.size() ? defBlkOf[v.num()] : nullptr; };
    auto isMultiDef = [&](VReg v) { return v.num() < multiDefOf.size() && multiDefOf[v.num()]; };
    // Entry-defined virtuals -- params + the hidden return pointer -- have NO
    // defining instruction (the calling convention defines them at function entry).
    // They are legitimately "def-less", so exclude them from the use-of-undefined
    // check below; without this every `this`/param read false-positives (measured
    // 5852 across std, all benign, vs 0 genuine).
    // A spilled parameter is one too (cc_lowering homes it with a bare store).
    std::vector<char> entryDefOf;
    if (cfg.function)
        for (VReg v : entryDefinedVRegs(*cfg.function)) {
            if (!x64::isVirtualReg(v)) continue;   // only a virtual use is ever asked about
            if (v.num() >= entryDefOf.size()) entryDefOf.resize(v.num() + 1, 0);
            entryDefOf[v.num()] = 1;
        }
    auto isEntryDef = [&](VReg v) { return v.num() < entryDefOf.size() && entryDefOf[v.num()]; };
    VRegList us;
    auto rend = [](const Instruction& in) -> std::string {
        try { return renderInstr(in); } catch (...) { return std::string("<corrupt>"); }
    };
    auto report = [&](CFGBlock* blk, size_t idx, const std::string& invariant,
                      const std::string& detail) {
        std::ostringstream loc;
        loc << blockId(blk) << "[" << idx << "]";
        phorm_verify::record(stage, cfg.function ? cfg.function->name.c_str() : "?",
                             loc.str(), invariant, detail);
        ++nViol;
    };
    // Two edges from one block into one (`jcc X ; jmp X`): the successor SET records them as
    // one, a phi keeps one value for the block, and the copy out of SSA places for that edge
    // in front of the `jmp` leaves the `jcc` path without it -- an undefined value at the
    // merge (LowerSwitch's last case going where its default did, engram's unit_view).
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock || blk->irBlock->instructions.empty()) continue;
        const auto& ins = blk->irBlock->instructions;
        const Instruction& last = ins.back();
        if (last.op != Op::X86_JMP || !last.targetBlock) continue;
        for (size_t i = 0; i + 1 < ins.size(); ++i)
            if (isCondJumpOp(ins[i].op) && ins[i].targetBlock == last.targetBlock)
                report(blk.get(), i, "parallel-edge",
                       "the conditional jump and the block's last jump both go to " +
                           std::string(last.targetBlock->label.c_str()) + " | instr: " + rend(ins[i]));
    }
    // An op that leaves an operand's register file to the instruction (a COPY, MEM_COPY /
    // MEM_ZERO's scratch: opshape Dynamic) takes it from the register there, which must be the
    // class of the value.
    if (cfg.function) {
        const Function& fn = *cfg.function;
        auto classCheck = [&](CFGBlock* blk, size_t idx, const Instruction& in, const char* slot, VReg v,
                              bool flagged) {
            if (!x64::isVirtualReg(v) || fn.typeOf(v).xmm == flagged) return;
            report(blk, idx, "fp-class",
                   std::string(slot) + " v" + std::to_string(v.num()) + " is " + (fn.typeOf(v).xmm ? "XMM" : "GPR") +
                       "-class, the instruction says " + (flagged ? "XMM" : "GPR") + " | instr: " + rend(in));
        };
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            const auto& ins = blk->irBlock->instructions;
            for (size_t i = 0; i < ins.size(); ++i) {
                const Instruction& in = ins[i];
                // Only a slot the shape declares: a registry op may keep something else in a
                // register field. Not a PHI's result, whose class is its register's type and which
                // carries no flag for it (an FP phi is unflagged, measured: every one reported).
                const opshape::OperandShape sh = opshape::operandShape(in.op);
                auto dynamic = [](const opshape::Slot& s) {
                    return s.role != opshape::Role::None && s.cls == opshape::Cls::Dynamic;
                };
                if (dynamic(sh.rd))
                    classCheck(blk.get(), i, in, "rd", in.rd, in.isRdFP());
                if (dynamic(sh.rs1))
                    classCheck(blk.get(), i, in, "rs1", in.rs1, in.isRsFP());
                // A slot whose op FIXES the class must hold a value of that class: a GPR value in
                // an XMM slot reads whatever XMM register carries its number (the loop vectorizer
                // broadcast pow_log's integer `bits(SH) - 0x800` straight from its GPR, every lane
                // wrong, and nothing said so).
                const std::pair<const opshape::Slot*, VReg> slots[] = {
                    {&sh.rd, in.rd}, {&sh.rs1, in.rs1}, {&sh.rs2, in.rs2}, {&sh.rs3, in.rs3}};
                const char* names[] = {"rd", "rs1", "rs2", "rs3"};
                // Three files: a mask value in a GPR slot (or the reverse) is as wrong as a GPR in
                // an XMM one, and the instruction's write mask must be a mask value.
                auto fixedCheck = [&](const char* name, RegCls want, VReg v) {
                    const RegCls has = fn.typeOf(v).cls;
                    if (has == want) return;
                    report(blk.get(), i, "fixed-class",
                           std::string(name) + " v" + std::to_string(v.num()) + " is " + regClsName(has) +
                               "-class in a slot the op fixes as " + regClsName(want) + " | instr: " + rend(in));
                };
                for (size_t s = 0; s < 4; ++s) {
                    const opshape::Slot& sl = *slots[s].first;
                    const VReg v = slots[s].second;
                    if (!(sl.isDef() || sl.isUse()) || sl.cls == opshape::Cls::Dynamic || !x64::isVirtualReg(v))
                        continue;
                    fixedCheck(names[s], slotCls(sl, v, false), v);
                }
                if (x64::isVirtualReg(in.mask)) fixedCheck("mask", RegCls::Mask, in.mask);
                // A 256-bit result read from a SCALAR XMM value reads lanes nothing wrote: only a
                // broadcast takes a scalar to every lane (the loop vectorizer once took an
                // invariant's preheader scalar as a bit move's lanes, lanes 1-3 garbage).
                const Function::VRegType rt = x64::isVirtualReg(in.rd) ? fn.typeOf(in.rd) : Function::VRegType{};
                const bool broadcast = in.op == Op::VBROADCASTSD_RR || in.op == Op::VBROADCASTSS_RR ||
                                       in.op == Op::VPBROADCASTB_RR || in.op == Op::VPBROADCASTD_RR;
                if (rt.xmm && rt.known && widerThanXmm(rt.bytes) && !broadcast)
                    for (size_t s = 1; s < 4; ++s) {
                        const VReg v = slots[s].second;
                        if (!slots[s].first->isUse() || !x64::isVirtualReg(v)) continue;
                        const Function::VRegType ut = fn.typeOf(v);
                        if (!ut.xmm || !ut.known || ut.bytes > 8) continue;
                        report(blk.get(), i, "scalar-in-vector",
                               std::string(names[s]) + " v" + std::to_string(v.num()) + " is a " +
                                   std::to_string(ut.bytes) + "-byte scalar read by a " +
                                   std::to_string(rt.bytes) + "-byte result | instr: " +
                                   rend(in));
                    }
            }
        }
    }
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        size_t idx = 0;
        for (auto& in : blk->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) {
                // A PHI arg is a use on its PREDECESSOR edge: its value must be
                // available at the end of that predecessor. Check each arg whose
                // predecessor is REACHABLE -- a def-less arg on a dead edge is benign
                // (its value lives in an unreachable block). The def must exist AND dominate
                // the predecessor block; a def-less non-param arg is an undefined
                // value (this is the class a full-unroll miscompile -- an exit PHI
                // referencing a deleted loop-carried def -- would slip through
                // to RegRewrite as).
                for (size_t a = 0; a < in.callArgs.size() && a < blk->predecessors.size(); ++a) {
                    CFGBlock* pred = blk->predecessors[a];
                    if (!pred || !pred->reachable) continue;
                    VReg u = in.callArgs[a];
                    // NO argument on a reachable edge: a value the edge never
                    // supplies, which liveness would read as a reload, making
                    // the phi's result live up from the predecessor to the entry.
                    if (u == NO_REG) {
                        report(blk.get(), idx, "strict-ssa-undef",
                            "PHI has no argument from reachable pred " + blockId(pred) +
                            " | instr: " + rend(in));
                        continue;
                    }
                    if (!x64::isVirtualReg(u) || isMultiDef(u) || isEntryDef(u)) continue;
                    CFGBlock* db = defBlockOf(u);
                    if (!db)
                        report(blk.get(), idx, "strict-ssa-undef",
                            "PHI arg v" + std::to_string((int)u.num()) + " from reachable pred " +
                            blockId(pred) + " has no definition -- use of an "
                            "undefined value | instr: " + rend(in));
                    else if (!DominanceAnalysis::dominates(db, pred))
                        report(blk.get(), idx, "strict-ssa-nonstrict",
                            "PHI arg v" + std::to_string((int)u.num()) + " defined in " +
                            blockId(db) + " does not dominate its "
                            "predecessor " + blockId(pred) + " | instr: " + rend(in));
                }
            } else {
                us.clear();
                InstrAccess::getUses(in, us);
                for (VReg u : us) {
                    if (!x64::isVirtualReg(u) || isMultiDef(u) || isEntryDef(u)) continue;
                    CFGBlock* db = defBlockOf(u);
                    if (!db)
                        report(blk.get(), idx, "strict-ssa-undef",
                            "v" + std::to_string((int)u.num()) + " used but defined nowhere -- use of "
                            "an undefined value | instr: " + rend(in));
                    else if (!DominanceAnalysis::dominates(db, blk.get()))
                        report(blk.get(), idx, "strict-ssa-nonstrict",
                            "single-def v" + std::to_string((int)u.num()) + " defined in " +
                            blockId(db) + " does not dominate this use -- "
                            "invalid SSA | instr: " + rend(in));
                }
            }
            ++idx;
        }
    }
    if (cfgDebugActive())
        fprintf(stderr, "[STRICT-CHK] stage=%s fn=%s violations=%zu\n", stage,
                cfg.function ? cfg.function->name.c_str() : "?", nViol);
}


// ============================================================================
// Drop an adjacent redundant spill reload (outer-loop spill cleanup).
//
// A frame-slot store `[S] <- rX` immediately followed by a frame-slot load
// `rX <- [S]` (SAME slot, SAME physreg) is dead: rX already holds the value it
// just stored, so the reload is a no-op. BeladySpill emits these when it spills
// a value for a later cross-pressure use and then reloads it for the very next
// use without noticing the value is still resident in the register. Restricting
// to ADJACENT pairs makes
// it provably safe with no dataflow: nothing executes between the two
// instructions, so neither rX nor the slot can change. Runs post-peephole,
// BEFORE FrameFinalize, so it still sees the slot form (a real memory store/load
// never names a slot, so we can't alias). SKIP_SLOT_RELOAD
// disables it for bisection.
// ============================================================================
// kSkipSlotReload / kSkipDe / kMaxOptIter -> compiler_flags.{h,cpp}.
// Dependency-driven pass scheduling. Instead of re-running ALL opt
// passes every fixpoint iteration, track a per-pass "dirty" set: a pass runs only
// when dirty, and on change re-queues only the passes its output can newly enable
// (kPassConsumers). Passes nothing re-queues run once (e.g. LICM -- so a giant
// function rebuilds MemorySSA once, not once per iteration). Edges are a sound
// OVER-approximation of "X enables Y": the ConstProp<->DCE fold/eliminate cycle is
// the hot path; CSE/CopyProp/StrengthReduce feed it; LICM only feeds DCE. A missing
// edge is a code-QUALITY regression, never a wrong result.
// kPassWorklist -> compiler_flags.{h,cpp}.
// Pass indices (must match the run order below) and their consumer bitmasks.
enum { PW_CONSTPROP, PW_COPYPROP, PW_CSE, PW_STRENGTH, PW_DCE, PW_LICM, PW_COUNT };
// Only LICM is intentionally never re-queued (no mask sets its bit): it owns the
// expensive per-run MemorySSA build, so running it once is the main compile-time
// win. The scalar core (ConstProp/CopyProp/CSE/StrengthReduce/DCE) stays mutually
// connected so the real iter>=2 cascades (e.g. CopyProp->CSE after CSE/LICM) are
// not missed.
static const uint8_t kPassConsumers[PW_COUNT] = {
    /* ConstProp -> DCE,CSE,CopyProp,Strength */ (1u<<PW_DCE)|(1u<<PW_CSE)|(1u<<PW_COPYPROP)|(1u<<PW_STRENGTH),
    /* CopyProp  -> ConstProp,CSE,DCE         */ (1u<<PW_CONSTPROP)|(1u<<PW_CSE)|(1u<<PW_DCE),
    /* CSE       -> ConstProp,CopyProp,DCE     */ (1u<<PW_CONSTPROP)|(1u<<PW_COPYPROP)|(1u<<PW_DCE),
    /* Strength  -> ConstProp,DCE             */ (1u<<PW_CONSTPROP)|(1u<<PW_DCE),
    /* DCE       -> ConstProp,CopyProp,CSE     */ (1u<<PW_CONSTPROP)|(1u<<PW_COPYPROP)|(1u<<PW_CSE),
    /* LICM      -> ConstProp,CopyProp,DCE     */ (1u<<PW_CONSTPROP)|(1u<<PW_COPYPROP)|(1u<<PW_DCE),
};
// One spelling of the frame-slot access shapes, shared by the four slot passes
// below. They are REQUIRED to agree: fuseSlotRmw treats MOV_RM and MOVX_RM as
// the same slot load, and if one pass omits MOVX_RM, an op is optimized by one
// and not the other (a dead `movsxd` left in a loop latch).
//
// The register CLASS is part of the shape, not a separate question. Post-
// RegRewrite GPR and XMM share physreg indices 0..15, so each pass pairs its two
// endpoints by class to stop a GPR store and an XMM load at the same index from
// false-matching.
enum class SlotClass { None, Gpr, Xmm, Mask };

// Built on InstrAccess's table-derived classifiers, which ir_access.h requires
// ("passes MUST use these instead of re-enumerating `op == MOV_RM || ...`
// inline"). Deriving from the table also picks up the loads a hand-written list
// would miss (MOVSS_RM and the packed forms).
static SlotClass slotLoadClass(const Instruction& in) {
    if (!isMemLoad(in.op) || !slotAddress(in))
        return SlotClass::None;
    if (in.op == Op::KMOVQ_KM) return SlotClass::Mask;   // a mask's reload
    return InstrAccess::isGprMemLoad(in.op) ? SlotClass::Gpr : SlotClass::Xmm;
}

static SlotClass slotStoreClass(const Instruction& in) {
    if (!isMemStore(in.op) || !slotAddress(in))
        return SlotClass::None;
    if (in.op == Op::KMOVQ_MK) return SlotClass::Mask;   // a mask's spill
    // A store's value operand is a USE, not a def, so the class comes from the
    // XMM-use query: an integer store's operands (address and value) are all
    // GPR, an FP store carries its value in XMM.
    VRegList xmmUses;
    InstrAccess::getXmmUses(in, xmmUses);
    return xmmUses.empty() ? SlotClass::Gpr : SlotClass::Xmm;
}

// Whether a slot load SIGN-EXTENDS (`movsxd`). This is a real semantic split, not
// a spelling one, so it stays visible at the call sites: a store followed by a
// widening reload of the same slot is NOT redundant -- the reload rewrites the
// register's upper bits, which a 32-bit store never wrote -- while a widening
// load followed by a store back is still a write-back of what was just read.
static bool slotLoadWidens(const Instruction& in) { return in.op == Op::MOVX_RM; }

// Do two slot accesses touch EXACTLY the same bytes -- one slot, one offset within it,
// one width? The slot id alone is not the address: a within-slot offset rides beside
// it (mov_mr_slot_at / load_rm_slot_at), and two Local ids can name overlapping bytes.
// Both callers pair accesses they have already classed as slot-form.
static bool sameSlotBytes(const Instruction& a, const Instruction& b) {
    return sameAddress(memOperand(a), a.size,
                                    memOperand(b), b.size);
}

// Which register holds each spill slot's value, carried forward through a block: gcc's
// reload_cse_regs (postreload.cc), restricted to the allocator's own slots. A store of
// the register a slot already holds is deleted (the doubled store; the write-back of a
// value just reloaded), and a reload of a slot some register still holds becomes a
// register copy, or nothing when it is that register. The adjacent-pair folds below
// see only neighbours; BeladySpill's connect reloads and phi-split stores interleave
// with other code.
//
// SOUNDNESS. Only Spill and ParamHome slots are tracked: the allocator owns them and
// nothing takes their address, so nothing but a slot-form access touches their bytes
// (a Local can be written through a pointer). A holder dies when its register is
// written (writtenPhysRegs: explicit, implicit and asm-block defs), when a slot write
// may overlap its bytes, and at anything that enters other code. A GPR holder is
// tracked at 4 and 8 bytes only, where `mov r, r` reproduces the load (a 32-bit move
// zero-extends as the load does); a narrower load merges into the register. A reload
// is deleted outright only into a register whose WHOLE value is known: one loaded
// from the slot, or stored to it at full width. A widening reload (`movsxd`) is
// neither forwarded nor recorded.
static bool isAllocatorSlot(const SlotAddr& a) {
    const FrameSlotKind k = frameSlotKind(a.slot);
    return k == FrameSlotKind::Spill || k == FrameSlotKind::ParamHome;
}

size_t forwardSpillSlotValues(CFG& cfg) {
    static const bool enabled = kSlotValueForward.asBool();
    if (!enabled) return 0;
    if (!cfg.function)
        throw std::runtime_error("forwardSpillSlotValues: CFG has no function");
    const Function& fn = *cfg.function;
    struct Held { MemOperand addr; uint8_t size; VReg reg; bool xmm; bool whole; };
    size_t changed = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        std::vector<Held> held;
        auto killWritten = [&](PhysRegSet written) {
            std::erase_if(held, [&](const Held& h) { return written.contains(h.reg); });
        };
        auto killOverlap = [&](const MemOperand& a, uint8_t size) {
            std::erase_if(held, [&](const Held& h) {
                return mayOverlap(h.addr, h.size, a, size) != Overlap::No;
            });
        };
        auto holderOf = [&](const MemOperand& a, uint8_t size, bool xmm) -> const Held* {
            for (const Held& h : held)
                if (h.xmm == xmm && sameAddress(h.addr, h.size, a, size)) return &h;
            return nullptr;
        };
        auto trackedSize = [](uint8_t size) { return size == 4 || size == 8; };
        for (size_t i = 0; i < ins.size(); ) {
            Instruction& in = ins[i];
            const SlotClass stCls = slotStoreClass(in);
            if (stCls == SlotClass::Mask) {   // not forwarded: a mask moves only by KMOVQ
                killOverlap(memOperand(in), in.size);
                ++i;
                continue;
            }
            if (stCls != SlotClass::None) {
                const bool xmm = stCls == SlotClass::Xmm;
                const MemOperand a = memOperand(in);
                const bool own = isAllocatorSlot(*slotAddress(in)) && trackedSize(in.size)
                                 && in.rs1 != NO_REG;
                if (own) {
                    const Held* h = holderOf(a, in.size, xmm);
                    if (h && h->reg == in.rs1) {
                        ins.erase(ins.begin() + static_cast<long>(i));
                        ++changed;
                        continue;
                    }
                }
                killOverlap(a, in.size);
                if (own) held.push_back({a, in.size, in.rs1, xmm, !xmm && in.size == 8});
                ++i;
                continue;
            }
            const SlotClass ldCls = slotLoadClass(in);
            if (ldCls == SlotClass::Mask) {
                killWritten(PhysRegSet{in.rd});
                ++i;
                continue;
            }
            if (ldCls != SlotClass::None) {
                const bool xmm = ldCls == SlotClass::Xmm;
                const MemOperand a = memOperand(in);
                const VReg d = in.rd;
                const bool own = isAllocatorSlot(*slotAddress(in)) && !slotLoadWidens(in)
                                 && trackedSize(in.size) && d != NO_REG;
                if (own) {
                    if (const Held* h = holderOf(a, in.size, xmm)) {
                        if (h->reg == d && h->whole) {
                            ins.erase(ins.begin() + static_cast<long>(i));
                            ++changed;
                            continue;
                        }
                        if (!xmm && h->reg != d) {
                            Instruction mv = Instr::mov_rr(d, h->reg);
                            mv.size = in.size;
                            in = mv;
                            ++changed;
                        }
                    }
                }
                killWritten(PhysRegSet{d});
                if (own && !holderOf(a, in.size, xmm))
                    held.push_back({a, in.size, d, xmm, true});
                ++i;
                continue;
            }
            if (InstrAccess::entersOtherCode(in.op) || isAggregateMemOp(in.op)) {
                held.clear();
            } else if (writesMemory(in.op)) {
                // A slot-form write overlaps by slot; a register-form one cannot reach an
                // allocator slot before FrameFinalize, except through the frame registers.
                if (slotAddress(in) && in.size > 0) {
                    killOverlap(memOperand(in), in.size);
                } else {
                    const VReg b = memBaseReg(in);
                    if (in.size == 0 || b == physGpr(x64::RSP) || b == physGpr(x64::RBP)) held.clear();
                }
            }
            killWritten(InstrAccess::writtenPhysRegs(in, fn));
            ++i;
        }
    }
    return changed;
}

size_t dropRedundantSlotReloads(CFG& cfg) {
    if (kSkipSlotReload) return 0;
    size_t dropped = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        for (size_t i = 0; i + 1 < ins.size(); ) {
            const Instruction& st = ins[i];
            const Instruction& ld = ins[i + 1];
            // (MOV_MR -> MOV_RM) for GPR, (MOVSD_MR -> MOVSD_RM) for XMM; the op
            // pair fixes the register class so a GPR store + XMM load at the same
            // physreg INDEX can't false-match. st.rs1 = stored reg, ld.rd = loaded
            // reg.
            // A WIDENING reload is excluded here: `movsxd R, [S]` after a 32-bit
            // store to S rewrites R's upper 32 bits, which the store never wrote,
            // so dropping it is not value-preserving. So is a reload of OTHER bytes
            // -- another offset within the slot, or another width.
            const SlotClass stCls = slotStoreClass(st);
            if (stCls != SlotClass::None && stCls == slotLoadClass(ld)
                && !slotLoadWidens(ld)
                && sameSlotBytes(st, ld)
                && st.rs1 != NO_REG && st.rs1 == ld.rd) {
                ins.erase(ins.begin() + static_cast<long>(i) + 1);
                ++dropped;
                continue;   // re-check at i: BeladySpill may stack >1 reload
            }

            // THE OTHER DIRECTION: a LOAD from slot S followed immediately by a
            // STORE of that same register back to S writes back exactly what it
            // just read, so the store is dead. Same proof as above -- the same
            // bytes of one slot, which no register-based access can be.
            //
            // The load is matched as MOV_RM *or* MOVX_RM: a narrow signed slot
            // reloads via `movsxd`, and requiring MOV_RM alone would miss every
            // int accumulator. The store's own width is what defines the slot's
            // contents, so a widening load followed by a same-register store is
            // still a write-back of the value just read.
            //
            // This shape arises when a value is deliberately kept memory-only
            // (PHORM_MEM_PIN_VARS): CssaIsolate's phi-web copy becomes
            // reload/mov/spill once BOTH its ends sit on one slot, and the mov then
            // coalesces away leaving exactly this pair.
            // Here `st` is the LOAD and `ld` the STORE. A widening load IS accepted,
            // per the note above.
            const SlotClass ldFirstCls = slotLoadClass(st);
            if (ldFirstCls != SlotClass::None && ldFirstCls == slotStoreClass(ld)
                && sameSlotBytes(st, ld)
                && st.rd != NO_REG && st.rd == ld.rs1) {
                ins.erase(ins.begin() + static_cast<long>(i) + 1);   // the store
                ++dropped;
                continue;
            }
            ++i;
        }
    }
    return dropped;
}

// A slot reload whose register is overwritten by a LATER reload before anything
// reads it is dead: nothing can observe the first load's value.
//
// This is a POST-COLORING property. BeladySpill emits one reload per vreg it
// wants resident across an edge, and at that point each defines a DISTINCT vreg,
// so the dead-reload pass inside the allocator cannot see the pattern. Two such
// vregs land in the same physical register only when they do NOT interfere, which
// is precisely the proof that the first one's live range ended before the second's
// reload. A latch that reloads a burst of values for its successor is where they
// cluster.
//
// Unlike the in-allocator variant (spillRoundDeadReloads), which ran while coloring
// was still being decided, so deleting a reload changed later coloring decisions,
// this runs after coloring: decision-neutral by construction. The assignment is
// already fixed, and this removes only instructions whose result provably cannot
// be read.
//
// The scan stays inside one block and stops at the terminator run, so a branch
// out cannot reach a reader of the register on a path where the first reload
// did execute.
// Is `reg` (of class `isXmm`) provably dead from `from` onwards? Any read in
// the block, or any call site (which reads argument registers that
// post-CC-lowering getUses does not enumerate), answers "no"; a full-width
// overwrite answers "yes"; and reaching the terminator defers to the block's
// liveOut, which is what peephole's dead-MOV sweep already uses for this exact
// question at this exact stage. LivenessAnalysis models implicit uses AND the
// caller-saved clobbers at a CALL, so a value cannot look dead merely because
// its reader is implicit.
//
// The def query MUST be class-aware. Post-RegRewrite GPR and XMM share the
// physreg index space 0..15, so `getDef(nx) == reg` reads an FP def as a GPR
// redefinition -- ir_access.h records two separate peephole miscompiles from
// exactly that and says never to ask it that way; getGprDef/getXmmDef are the
// authoritative classifiers.
// The USE scan stays on class-agnostic getUses deliberately: a cross-class
// false match there reports "not dead", which is the safe direction.
static bool regDeadAfterInBlock(const CFGBlock* blk, const InstrVec& ins,
                                size_t from, VReg reg, SlotClass cls) {
    if (reg == NO_REG) return true;
    for (size_t j = from; j < ins.size(); ++j) {
        const Instruction& nx = ins[j];
        if (isBlockTerminator(nx.op)) break;          // fall through to liveOut
        if (InstrAccess::entersOtherCode(nx.op)) return false;
        VRegList uses;
        InstrAccess::getUses(nx, uses);
        for (VReg u : uses) if (u == reg) return false;
        // A full-width overwrite kills it. Sub-4-byte writes are PARTIAL on
        // x86-64 (only 32- and 64-bit writes clear the rest), so they do not.
        const VReg d = cls == SlotClass::Xmm  ? InstrAccess::getXmmDef(nx)
                     : cls == SlotClass::Mask ? InstrAccess::getMaskDef(nx)
                                              : InstrAccess::getGprDef(nx);
        if (d == reg && (nx.size == 0 || nx.size >= 4))
            return true;
    }
    // Reached the terminator without a kill: the register may be live-out, and
    // this pass will not consult blk->liveOut to find out (see fuseSlotRmw).
    // Conservative, and it costs one fusion of the eight measured.
    (void)blk;
    return false;
}

static size_t dropDeadSlotReloads(CFG& cfg) {
    if (kSkipSlotReload) return 0;
    size_t dropped = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        // Dropped reloads are marked and removed in one compaction (an erase each was
        // quadratic in a long block). The deadness scan reads only forward of `i`, past
        // every mark, so it sees the block it saw before.
        std::vector<char> dead;
        for (size_t i = 0; i < ins.size(); ) {
            const Instruction& ld = ins[i];
            // MOVX_RM belongs here. It is the WIDENING slot reload (`movsxd`), which is what
            // a narrow signed value's slot produces once vregs carry a width+signedness
            // class. Omitting it would make every such reload invisible to this pass.
            // fuseSlotRmw directly below already treats MOV_RM and MOVX_RM as the same slot
            // load; the two must agree or an op is optimized by one and not the other.
            const SlotClass reloadCls = slotLoadClass(ld);
            if (reloadCls == SlotClass::None || ld.rd == NO_REG) { ++i; continue; }

            // Delegates to regDeadAfterInBlock rather than re-deriving deadness:
            // a reload is also dead when an ordinary instruction overwrites its
            // register (`xor dword [rsp+48], ecx` then `movsxd rcx, [rsp+48]`
            // with rcx overwritten next), not only another identical slot reload.
            // The helper pins the register class via getGprDef/getXmmDef, so
            // GPR and XMM indices do not alias.
            if (regDeadAfterInBlock(blk.get(), ins, i + 1, ld.rd, reloadCls)) {
                if (dead.empty()) dead.assign(ins.size(), 0);
                dead[i] = 1;
                ++dropped;
            }
            ++i;
        }
        if (!dead.empty()) eraseMarked(ins, dead);
    }
    return dropped;
}

// ============================================================================
// Spill-slot read-modify-write fusion.
//
//     movsxd T, dword [S]      ; MOV_RM / MOVX_RM, slot S
//     add    D, A, B           ; ADD_RR & friends, one operand == T
//     mov    dword [S], D      ; MOV_MR,           slot S
//  -> add    dword [S], R      ; ADD_MR,           slot S
//
// Three instructions become one. Register allocation normally keeps a value in
// a register, so this only pays where pressure forces the value to memory and
// the slot is re-read every iteration -- the high-arity call kernel
// (`callpress`) and the matmul tiles.
//
// Restricting to the SLOT FORM and to ADJACENT instructions makes the aliasing
// proof and the EFLAGS interaction free:
//
//   * ALIASING. Both are slot accesses to the same bytes (sameSlotBytes: one
//     slot, one offset within it, one width), so they are provably the same
//     address. The slot id alone is NOT that proof -- a within-slot offset
//     rides beside it. Same argument dropRedundantSlotReloads above relies on.
//   * NOTHING IN BETWEEN. The three are adjacent, so there is no intervening
//     write to the slot, no intervening flag reader, and no redefinition of
//     the source register.
//   * EFLAGS. The ALU already wrote flags at i+1; the fused op writes the same
//     flags at i. Nothing between i and i+2 reads them, and every later reader
//     sees what it saw before.
//   * WIDTH. SpillLower gives every access to one slot the SAME width, so the
//     load and store already agree and the fused op inherits it. A
//     sign-extending load is irrelevant here: only the low `size` bytes are
//     stored back, and add/sub/and/or/xor agree with the wide computation on
//     exactly those bytes.
//   * INTERPRETER ATOMICITY. The _MR handler runs through std::atomic_ref,
//     whose alignment precondition a frame slot satisfies (8-byte stride) and
//     whose cross-thread semantics are moot for a slot private to one frame.
//
// Deliberately NOT fused: general memory (needs a real alias proof), XMM (no
// FP memory-destination op), and `inc`/`dec`, which need the immediate form --
// there is no ADD_MI yet, only MOV_MI / CMP_MI. PHORM_SKIP_SLOT_RMW disables
// this for bisection.
// ============================================================================
namespace {

}  // namespace

// Declared in pipeline.h so the memory-pin candidate test asks the same question
// this folder answers; see the header comment for why it is not duplicated.
bool memDestAluFor(Op rrOp, MemDestAlu& out) {
    switch (rrOp) {
        case Op::ADD_RR: out = {Op::ADD_MR, true};  return true;
        case Op::AND_RR: out = {Op::AND_MR, true};  return true;
        case Op::OR_RR:  out = {Op::OR_MR,  true};  return true;
        case Op::XOR_RR: out = {Op::XOR_MR, true};  return true;
        // SUB does not commute: `sub [S], R` is mem - R, so the loaded value
        // has to be the MINUEND. The reversed shape has no encoding.
        case Op::SUB_RR: out = {Op::SUB_MR, false}; return true;
        default: return false;
    }
}


// Fold a spill-slot READ into its consumer: `MOV_RM T,[slot]` + `ALU D,A,T`
// becomes `ALU_RM D, A, [slot]`.
//
// The counterpart of fuseSlotRmw below, which needs a load/ALU/STORE triple and
// therefore only ever catches an accumulator updated in place. A value merely
// READ from its slot -- a loop bound feeding a compare, an operand feeding an
// add -- has no store to complete that triple, so it stays two instructions.
//
// It matters beyond the instruction it saves. A value whose reads all fold is
// FREE to leave in memory, which is the `allows_mem` term in gcc's spill-cost
// model (`ira-costs.cc`: an operand alternative accepting `m` lowers
// ALLOCNO_MEMORY_COST). This pass is the prerequisite for any memory-vs-register
// cost comparison.
size_t foldSlotLoadIntoAlu(CFG& cfg) {
    if (kSkipSlotLoadFold) return 0;
    size_t folded = 0;
    // WHY each candidate was declined. A fold pass that reports only its
    // successes is indistinguishable from one that never ran.
    size_t seen = 0, rejWidth = 0, rejConsumer = 0, rejOperand = 0, rejLive = 0;
    // WHICH consumer, not just how many. `consumer-not-alu=7` cannot separate
    // "seven instructions that can never take a memory operand" from "seven that
    // could, and this pass only knows the ALU shapes" -- and those send a reader
    // to opposite places. Tallied by rendered instruction.
    std::map<std::string, size_t> rejConsumerOps;
    const bool traceDeclines = cfgDebugActive();
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        // A folded ALU op is marked and removed in one compaction (an erase each was
        // quadratic in a long block); every window and scan reads forward of the marks.
        std::vector<char> dead;
        for (size_t i = 0; i + 1 < ins.size(); ) {
            const Instruction& ld  = ins[i];
            Instruction&       alu = ins[i + 1];

            if (slotLoadClass(ld) != SlotClass::Gpr) { ++i; continue; }
            ++seen;
            if (!InstrAccess::isGprAluRegReg(alu.op)) {
                ++rejConsumer;
                if (traceDeclines) {
                    std::string r;
                    try { r = renderInstr(alu); } catch (...) { r = "<corrupt>"; }
                    ++rejConsumerOps[r];
                }
                ++i; continue;
            }

            // A WIDENING load (`movsxd`) IS foldable, on exactly the condition
            // the pre-spill fold uses: the RM form reads memory at `aluSize`, so
            // when aluSize == the load width the consumer never observes the
            // extension into the upper bits, and since the loaded value dies at
            // this ALU (checked below) nothing else can observe it either.
            const uint8_t aluSize = alu.operandBytes();
            if (ld.size != aluSize) {
                ++rejWidth;
                // NAME the consumer and both widths. "width-mismatch=19" says
                // the fold is blocked but not by what, and the answer -- an
                // integer ALU op left at size 0, which the encoder promotes to
                // 8, consuming a 4-byte slot -- is the whole finding.
                if (cfgDebugActive() && rejWidth <= 4)
                    CFG_DEBUG_PRINT("SlotLoadFold",
                        "  %s: in '%s' (%s) load %u bytes -> "
                        "consumer `%s` at %u bytes%s\n",
                        cfg.function ? cfg.function->name.c_str() : "?",
                        blockId(blk.get()).c_str(),
                        blk->loop ? "IN A LOOP" : "not in a loop",
                        (unsigned)ld.size, renderInstr(alu).c_str(),
                        (unsigned)aluSize, alu.size ? "" : " (size UNSET -> 8)");
                ++i; continue;
            }

            const VReg T = ld.rd;                 // the loaded value
            if (T == NO_REG) { ++i; continue; }

            // The surviving register operand is whichever one is not the load.
            // rs2 is the position the RM form reads from memory; rs1 works only
            // when the op is commutative, and CMP_RR is deliberately excluded
            // from that set because swapping flips SF/OF.
            VReg R = NO_REG;
            if (alu.rs2 == T && alu.rs1 != T)                                R = alu.rs1;
            else if (alu.rs1 == T && alu.rs2 != T &&
                     InstrAccess::isCommutativeGprAlu(alu.op))               R = alu.rs2;
            else { ++rejOperand; ++i; continue; }

            // The load must have no other consumer: the fold consumes it.
            if (!regDeadAfterInBlock(blk.get(), ins, i + 2, T, SlotClass::Gpr)) { ++rejLive; ++i; continue; }

            // Build the RM form, carrying the load's WHOLE slot address across --
            // the slot and the offset within it. The operand shapes differ, so the
            // address moves through setMemOperand rather than by copying fields:
            // copying `disp` alone kept the slot and dropped the offset, so a fold
            // of `[slot + 8]` read `[slot + 0]`.
            Instruction f = alu;
            f.op    = InstrAccess::gprAluRegRegToRegMem(alu.op);
            f.rs1   = R;
            f.rs2   = NO_REG;
            f.rs3   = NO_REG;
            adoptLoadOperand(f, ld);
            f.size  = aluSize;
            ins[i] = f;
            if (dead.empty()) dead.assign(ins.size(), 0);
            dead[i + 1] = 1;
            ++folded;
            // Do NOT re-check at i: the fused instruction is not a slot load. Past the
            // dropped ALU op too.
            i += 2;
        }
        if (!dead.empty()) eraseMarked(ins, dead);
    }
    if (seen && cfgDebugActive()) {
        CFG_DEBUG_PRINT("SlotLoadFold",
            "%s: %zu slot load(s), folded %zu; declined width-mismatch=%zu "
            "consumer-not-alu=%zu operand-shape=%zu still-live=%zu\n",
            cfg.function ? cfg.function->name.c_str() : "?",
            seen, folded, rejWidth, rejConsumer, rejOperand, rejLive);
        for (const auto& [what, n] : rejConsumerOps)
            CFG_DEBUG_PRINT("SlotLoadFold", "    consumer x%zu: %s\n", n, what.c_str());
    }
    return folded;
}

size_t fuseSlotRmw(CFG& cfg) {
    if (kSkipSlotRmw) return 0;
    // NOTE: deliberately does NOT request a fresh LivenessAnalysis. Doing so
    // would repopulate every block's liveIn/liveOut, which CFGSimplify has
    // invalidated by this point and which later passes still READ -- so the
    // refresh could silently change their decisions. Keeping the dead-register
    // test below purely local avoids that entanglement for the sake of one
    // extra fusion out of eight.
    size_t fused = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        // A fusion's ALU and store are marked and dropped in one compaction at the end:
        // erasing them per fusion moved the block's tail each time, quadratic in a long block.
        std::vector<char> dead;
        for (size_t i = 0; i + 2 < ins.size(); ) {
            const Instruction& ld  = ins[i];
            const Instruction& alu = ins[i + 1];
            const Instruction& st  = ins[i + 2];

            // GPR only: memDestAluFor covers just the integer ALU forms.
            const bool isSlotLoad  = slotLoadClass(ld)  == SlotClass::Gpr;
            const bool isSlotStore = slotStoreClass(st) == SlotClass::Gpr;
            MemDestAlu md{};
            if (!isSlotLoad || !isSlotStore || !memDestAluFor(alu.op, md)) { ++i; continue; }

            // The same bytes of one slot, and the stored register is the ALU's result.
            const VReg T = ld.rd;      // the loaded value
            const VReg D = alu.rd;     // the ALU result, which is stored back
            if (!sameSlotBytes(ld, st) || T == NO_REG || D == NO_REG || st.rs1 != D) {
                ++i; continue;
            }

            // The fused source is the ALU operand that is NOT the loaded value.
            const VReg A = alu.rs1, B = alu.rs2;
            VReg R = NO_REG;
            if (A == T && B == T)               { ++i; continue; }  // R would be what we delete
            else if (A == T)                    R = B;              // mem op B -- valid for SUB too
            else if (B == T && md.commutative)  R = A;              // A op mem -- needs commutativity
            else                                { ++i; continue; }  // ALU never reads the load
            if (R == NO_REG || R == T)          { ++i; continue; }

            // Neither the loaded value nor the ALU result survives the fusion.
            // GPR class: memDestAluFor covers only the integer ADD/AND/OR/XOR/SUB
            // forms, so T and D are GPRs.
            if (!regDeadAfterInBlock(blk.get(), ins, i + 3, T, SlotClass::Gpr) ||
                (D != T && !regDeadAfterInBlock(blk.get(), ins, i + 3, D, SlotClass::Gpr))) { ++i; continue; }

            // Build from the STORE so the slot id, width, flags and the NO_REG
            // memory base carry over untouched; only opcode + source change.
            Instruction f = st;
            f.op  = md.memOp;
            f.rs1 = R;
            ins[i] = f;
            if (dead.empty()) dead.assign(ins.size(), 0);
            dead[i + 1] = 1;
            dead[i + 2] = 1;
            ++fused;
            // The next triple starts past the dropped pair. Not at the fused instruction:
            // a memory-destination ALU op is no slot load, so no triple starts there.
            i += 3;
        }
        if (!dead.empty()) eraseMarked(ins, dead);
    }
    return fused;
}

// ============================================================================
// Cross-class slot bitcast fold (union bit-cast half).
//
// Two patterns land here, both write-through-stack + read-back-different-class :
//
//   Form A (post-BeladySpill : both endpoints are slot-form, one slot) :
//     MOVSS_MR [S], xs1        slot S                                (i)
//     MOV_RM   rd, [S]         slot S                                (i+k)
//
//   Form B (post-IRGen : explicit `LEA_R base, [rbp+off]` materialises the
//   slot address into a GPR, followed by store/load through that GPR with
//   concrete disp) :
//     LEA_R    b1, [rbp + off]                                        (i)
//     MOVSS_MR [b1 + 0], xs1                                          (i+1)
//     ... (LEAs, non-invalidating ops, ...) ...
//     LEA_R    b2, [rbp + off]                                        (j)
//     MOV_RM   rd, [b2 + 0]                                           (j+1)
//
// Form A is what dropRedundantSlotReloads keys off ; SlotReloadFold ignores
// cross-class pairs so we handle them here. Form B is what IRGen actually
// emits for tagless-union field access (`FloatBits fb; fb.f = x; use(fb.bits)`)
// -- the store's rd is a GPR holding an RBP-relative LEA result, the load's
// rs1 is the same, and both use `disp=0`. Neither is slot-form.
//
// Rewrite : the load becomes a cross-class register move (MOVD / MOVQ from
// the store's source), no memory operand. The store STAYS -- a later user
// of the same slot must still see the value ; a downstream dead-store pass
// can drop it once no consumer remains.
//
// Four size/direction combinations :
//   MOVSS_MR + MOV_RM/4   -> MOVD_RX  (float lane -> u32 gpr)
//   MOVSD_MR + MOV_RM/8   -> MOVQ_RX  (double lane -> u64 gpr)
//   MOV_MR/4 + MOVSS_RM   -> MOVD_XR  (u32 gpr -> float lane)
//   MOV_MR/8 + MOVSD_RM   -> MOVQ_XR  (u64 gpr -> double lane)
//
// ---- The Form B alias tracker ---------------------------------------------
//
// Per basic block, forward-scan maintaining a small map :
//   regToAddr : phys GPR -> the stack address it holds (a SlotAddr, or a
//               RegAddr on RBP/RSP), with its offset
//
// Updated on every LEA that materialises or propagates such an alias ;
// invalidated when the reg is redefined or the block is left. Any CALL /
// mem-writing op that might clobber the underlying slot invalidates the pending
// fold candidates.
//
// Effective address of an access : xcResolve -- a slot address as is, an
// RBP/RSP address as is, or a tracked base plus the displacement. Missing ->
// not a provable stack access, fall through untracked.
//
// A store is remembered as `pending` (its source reg + effective address +
// class + width). A later load of the SAME bytes (sameAddress) in a cross-class
// direction is rewritten. A store overlapping a pending one evicts it; anything
// else that could change memory or clobber the store's source drops them.
//
// A second step then deletes a store all of whose reads were forwarded -- decided over
// the whole function, with the escape rules in xcCollectFrameReads.
// ============================================================================

// A store the fold may forward from. `addr` is the stack address it writes, as the
// tracker resolved it: a SlotAddr, or a RegAddr on RBP/RSP.
struct XcPendingStore {
    Op         op;         // MOVSS_MR / MOVSD_MR / MOV_MR
    VReg       srcReg;     // store's rs1 (xmm for FP, gpr for GPR)
    MemOperand addr;
    uint8_t    size;       // the size FIELD, which xcClassifyPair reads
    uint8_t    width;      // bytes written
    bool       srcIsFP;
    size_t     recordIdx;  // into the block's store records
};

// A store the fold may DELETE once every read of it was forwarded.
struct XcStoreRecord {
    const CFGBlock* blk;
    InstrVec*  ins;
    size_t     storeIdx;
    MemOperand addr;
    uint8_t    width;
    size_t     forwardCount;
};

static bool xcIsStackBase(VReg r) {
    return r == physGpr(x64::RBP) || r == physGpr(x64::RSP);
}

// Bytes an access touches. The scalar FP moves carry their width in the opcode, not
// in `size` (the slot factories leave it at 8 for a 4-byte MOVSS).
static uint8_t xcWidth(const Instruction& in) {
    if (in.op == Op::MOVSS_MR || in.op == Op::MOVSS_RM) return 4;
    if (in.op == Op::MOVSD_MR || in.op == Op::MOVSD_RM) return 8;
    return in.operandBytes();
}

static MemOperand xcOffsetBy(const MemOperand& a, int32_t d) {
    if (const SlotAddr* s = std::get_if<SlotAddr>(&a)) return SlotAddr{s->slot, s->offset + d};
    RegAddr r = std::get<RegAddr>(a);
    r.disp += d;
    return r;
}

// The stack address `addr` names, if the tracker can tell: a slot address as is, an
// unindexed RBP/RSP one as is, or an unindexed register holding a tracked stack
// address, plus its displacement. Anything else (an index, a segment, an untracked
// base) is not provably a stack address.
static std::optional<MemOperand> xcResolve(const MemOperand& addr,
                                           const std::unordered_map<VReg, MemOperand>& regToAddr) {
    if (std::holds_alternative<SlotAddr>(addr)) return addr;
    const RegAddr* r = std::get_if<RegAddr>(&addr);
    if (!r || r->index != NO_REG || r->seg != 0 || r->base == NO_REG) return std::nullopt;
    if (xcIsStackBase(r->base)) return addr;
    auto it = regToAddr.find(r->base);
    if (it == regToAddr.end()) return std::nullopt;
    return xcOffsetBy(it->second, r->disp);
}

// Cross-class fold classifier. Returns the resulting op (or NOP if the pair
// isn't a candidate) plus a flag for the destination register class.
static Op xcClassifyPair(Op stOp, uint8_t stSize, Op ldOp, uint8_t ldSize) {
    if (stOp == Op::MOVSS_MR && ldOp == Op::MOV_RM && ldSize == 4) return Op::MOVD_RX;
    if (stOp == Op::MOVSD_MR && ldOp == Op::MOV_RM && ldSize == 8) return Op::MOVQ_RX;
    if (stOp == Op::MOV_MR && stSize == 4 && ldOp == Op::MOVSS_RM) return Op::MOVD_XR;
    if (stOp == Op::MOV_MR && stSize == 8 && ldOp == Op::MOVSD_RM) return Op::MOVQ_XR;
    return OpRegistry::NOP;
}

// Rewrite the load `ld` into the cross-class register move `newOp` from `src`.
static void xcRewriteLoad(Instruction& ld, Op newOp, VReg src) {
    dropMemOperand(ld);
    ld.op   = newOp;
    ld.rs1  = src;
    ld.rs2  = NO_REG;
    ld.imm  = 0;
    ld.size = 0;
    ld.clearFlag(FLAG_SIGNED);
}

// Who could still read a stack store once the fold has forwarded some of its reads:
// every read the tracker can place, and whether anything could reach frame bytes it
// cannot place.
struct XcPlacedRead {
    const CFGBlock* blk;
    size_t          idx;
    MemOperand      addr;
    uint8_t         width;
};

struct XcFrameReads {
    std::vector<XcPlacedRead> reads;
    std::unordered_set<uint32_t> escapedSlots;  // non-Local slots whose address escaped
    bool escapeAll     = false;  // a Local or RBP/RSP-based address escaped
    bool unknownReader = false;  // a read through an unplaced address, or a call-like op
    bool hasAsm        = false;  // #asm may name frame bytes with no lea at all
};

// Does this op read memory? Conservative: every access but the plain stores.
static bool xcReadsMemory(Op op) {
    if (!accessesMemory(op)) return false;
    return op != Op::MOV_MR && op != Op::MOVSS_MR && op != Op::MOVSD_MR && op != Op::MOV_MI;
}

// Is `u` read by `in` other than as its memory base -- as the index, the stored
// value, the other ALU operand? Those uses take the ADDRESS somewhere.
static bool xcUsedBesidesBase(const Instruction& in, VReg u) {
    const opshape::OperandShape sh = opshape::operandShape(in.op);
    const VReg* base = nullptr;
    switch (memBasePos(in.op)) {
        case MemBasePos::Rs1:  base = &in.rs1; break;
        case MemBasePos::Rd:   base = &in.rd;  break;
        case MemBasePos::Rs2:  base = &in.rs2; break;
        case MemBasePos::None: return true;
    }
    const std::pair<const VReg*, const opshape::Slot*> fields[] = {
        {&in.rd, &sh.rd}, {&in.rs1, &sh.rs1}, {&in.rs2, &sh.rs2}, {&in.rs3, &sh.rs3}};
    for (const auto& [f, sl] : fields)
        if (f != base && *f == u && sl->isUse()) return true;
    return false;
}

static XcFrameReads xcCollectFrameReads(const CFG& cfg) {
    XcFrameReads out;
    auto escape = [&](const MemOperand& a) {
        const SlotAddr* s = std::get_if<SlotAddr>(&a);
        if (s && !isLocalFrameSlot(s->slot)) out.escapedSlots.insert(s->slot.raw);
        else                                 out.escapeAll = true;
    };
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        std::unordered_map<VReg, MemOperand> alias;   // reg -> stack address it holds
        const InstrVec& ins = blk->irBlock->instructions;
        for (size_t idx = 0; idx < ins.size(); ++idx) {
            const Instruction& in = ins[idx];
            if (in.op == Op::ASM_BLOCK) out.hasAsm = true;
            const bool memOp = memBasePos(in.op) != MemBasePos::None;
            const MemOperand addr = memOp ? memOperand(in) : MemOperand{};
            const RegAddr* ra = memOp ? std::get_if<RegAddr>(&addr) : nullptr;

            // A tracked address used as anything but this access's base escapes.
            // GPR uses only: post-RA an XMM register shares its index with a GPR,
            // and `movd eax, xmm0` does not read rax.
            VRegList uses, xmmUses;
            InstrAccess::getUses(in, uses);
            InstrAccess::getXmmUses(in, xmmUses);
            for (VReg u : uses) {
                if (std::find(xmmUses.begin(), xmmUses.end(), u) != xmmUses.end()) continue;
                auto it = alias.find(u);
                if (it == alias.end()) continue;
                const bool asBase = ra && ra->base == u && !xcUsedBesidesBase(in, u);
                if (!asBase) escape(it->second);
            }

            if (memOp) {
                if (xcReadsMemory(in.op)) {
                    const std::optional<MemOperand> e = xcResolve(addr, alias);
                    if (e) out.reads.push_back({blk.get(), idx, *e, xcWidth(in)});
                    else   out.unknownReader = true;
                }
            } else if (InstrAccess::hasSideEffects(in.op)) {
                out.unknownReader = true;     // a call, a drop, an aggregate copy, ...
            }

            // The frame anchors themselves (the prologue's `lea rbp, [rsp + N]`) hold
            // no ADDRESS in this sense: RBP/RSP are already how xcResolve places a
            // frame access, and the epilogue's `mov rsp, rbp` is not an escape.
            if (in.op == Op::LEA_R && !xcIsStackBase(in.rd)) {
                const std::optional<MemOperand> e = xcResolve(addr, alias);
                if (e) alias[in.rd] = *e;
                else   alias.erase(in.rd);
                continue;
            }
            const VReg d = InstrAccess::getGprDef(in);
            if (d != NO_REG) alias.erase(d);
            if (isCallOp(in.op))
                std::erase_if(alias, [&](const auto& kv) {
                    return InstrAccess::callClobbersGprReg(in, kv.first);
                });
        }
        // An address still held at the block's end can flow into a successor.
        if (!blk->successors.empty())
            for (const auto& kv : alias) escape(kv.second);
    }
    return out;
}

// The blocks control can reach from `from` along at least one edge -- `from` itself
// only when it sits on a cycle.
static std::unordered_set<const CFGBlock*> xcReachableAfter(const CFGBlock* from) {
    std::unordered_set<const CFGBlock*> seen;
    std::vector<const CFGBlock*> work(from->successors.begin(), from->successors.end());
    while (!work.empty()) {
        const CFGBlock* b = work.back();
        work.pop_back();
        if (!seen.insert(b).second) continue;
        for (const CFGBlock* s : b->successors) work.push_back(s);
    }
    return seen;
}

// May the store `rec` be deleted -- nothing left can read its bytes? A placed read
// counts when it can execute AFTER the store: later in the store's block, or in any
// block reachable from it. Escape and unknown readers are judged flow-insensitively.
static bool xcStoreUnread(const XcFrameReads& r, const XcStoreRecord& rec) {
    if (r.hasAsm) return false;
    const std::unordered_set<const CFGBlock*> after = xcReachableAfter(rec.blk);
    for (const XcPlacedRead& rd : r.reads) {
        const bool canFollow = (rd.blk == rec.blk && rd.idx > rec.storeIdx) ||
                               after.count(rd.blk) != 0;
        if (canFollow &&
            mayOverlap(rd.addr, rd.width, rec.addr, rec.width) != Overlap::No)
            return false;
    }
    const MemOperand& addr = rec.addr;
    const SlotAddr* s = std::get_if<SlotAddr>(&addr);
    const bool escaped =
        r.escapeAll ||
        (s && !isLocalFrameSlot(s->slot) ? r.escapedSlots.count(s->slot.raw) != 0
                                         : !r.escapedSlots.empty());
    return !(escaped && r.unknownReader);
}

static size_t foldCrossClassSlotMoves(CFG& cfg) {
    size_t folded = 0;
    size_t storesRemoved = 0;
    CFG_DEBUG_PRINT("SlotBitCastFold", "enter fn=%s\n",
                    cfg.function ? cfg.function->name.c_str() : "<null>");

    // Every store the fold forwarded from, in any block. The deletion step decides at the
    // end, from reads in the WHOLE function, which of them are dead.
    std::vector<XcStoreRecord> records;

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        CFG_DEBUG_PRINT("SlotBitCastFold", "  block %s instrs=%zu\n",
                        blockId(blk.get()).c_str(), ins.size());

        // Multi-slot pending set. Successful load-forward does
        // NOT evict an entry; a slot's memory content survives across arbitrary
        // non-aliasing code, so subsequent loads of the same bytes can also fold
        // to direct MOVD/MOVQ. Entries drop on: an overlapping store, a
        // side-effect / call, or a def that clobbers the store's source register.
        std::unordered_map<VReg, MemOperand> regToAddr;
        std::vector<XcPendingStore> pendings;

        for (size_t i = 0; i < ins.size(); ++i) {
            Instruction& in = ins[i];
            const Op op = in.op;

            CFG_DEBUG_PRINT("SlotBitCastFold", "    [%zu] %s pending=%zu\n",
                i, renderInstr(in).c_str(), pendings.size());

            // ---- Form A fast path : adjacent slot-form pair of the same bytes ----
            if (i + 1 < ins.size() && in.rs1 != NO_REG) {
                Instruction& ld = ins[i + 1];
                const std::optional<SlotAddr> sa = slotAddress(in);
                const std::optional<SlotAddr> la = slotAddress(ld);
                Op newOp = (sa && la) ? xcClassifyPair(in.op, in.size, ld.op, ld.size)
                                      : OpRegistry::NOP;
                if (newOp != OpRegistry::NOP &&
                    sameAddress(*sa, xcWidth(in), *la, xcWidth(ld))) {
                    const VReg dstReg = ld.rd;
                    xcRewriteLoad(ld, newOp, in.rs1);
                    ++folded;
                    regToAddr.erase(dstReg);
                    ++i;   // skip the load ; loop's ++i then skips past it
                    continue;
                }
            }

            // ---- Form B alias tracker + pending-store bookkeeping --------

            // LEA_R : maintain the alias map -- `rd` holds the stack address the
            // lea computes, when xcResolve can name it (a slot, an RBP/RSP
            // address, or a tracked register plus a displacement). An indexed
            // lea is not a fixed address. Anything else clobbers rd's entry.
            //
            // NOTE : LEA writes a GPR. A pending store's srcReg may be an
            // XMM (MOVSS_MR / MOVSD_MR case) at the same physreg INDEX --
            // GPR and XMM share the 0..15 physreg index space post-regalloc,
            // so `in.rd == pending->srcReg` alone false-matches. Guard the
            // clobber check with pending->srcIsFP : if the store's source
            // was an XMM, a GPR-writing LEA can never clobber it.
            if (op == Op::LEA_R) {
                const std::optional<MemOperand> e =
                    xcResolve(memOperand(in), regToAddr);
                if (e) regToAddr[in.rd] = *e;
                else   regToAddr.erase(in.rd);
                std::erase_if(pendings, [&](const XcPendingStore& p) {
                    return !p.srcIsFP && in.rd == p.srcReg;
                });
                continue;
            }

            // Try to match a Form B store (its base holds a tracked address).
            const bool isStore = (op == Op::MOVSS_MR) || (op == Op::MOVSD_MR)
                                 || (op == Op::MOV_MR);
            if (isStore) {
                const std::optional<MemOperand> e =
                    xcResolve(memOperand(in), regToAddr);
                if (e && in.rs1 != NO_REG) {
                    // This store changes every pending store's bytes it overlaps --
                    // an exact match is superseded, a partial one is no longer
                    // what memory holds. Disjoint pendings are untouched.
                    const uint8_t w = xcWidth(in);
                    std::erase_if(pendings, [&](const XcPendingStore& p) {
                        return mayOverlap(p.addr, p.width, *e, w) != Overlap::No;
                    });
                    records.push_back(XcStoreRecord{blk.get(), &ins, i, *e, w, 0});
                    pendings.push_back(XcPendingStore{
                        op, in.rs1, *e, in.size, w,
                        (op == Op::MOVSS_MR || op == Op::MOVSD_MR),
                        records.size() - 1});
                } else {
                    // A write to an address we cannot name may hit any pending
                    // store's bytes; drop them all.
                    pendings.clear();
                }
                continue;
            }

            // Try to match a Form B load against the pending stores: the same
            // bytes, and a cross-class pairing.
            const bool isLoad = (op == Op::MOVSS_RM) || (op == Op::MOVSD_RM)
                                || (op == Op::MOV_RM);
            if (isLoad && in.rs1 != NO_REG) {
                const std::optional<MemOperand> e =
                    xcResolve(memOperand(in), regToAddr);
                const XcPendingStore* match = nullptr;
                if (e) {
                    for (const XcPendingStore& p : pendings)
                        if (sameAddress(p.addr, p.width, *e, xcWidth(in)))
                            match = &p;
                }
                const Op newOp = match ? xcClassifyPair(match->op, match->size, op, in.size)
                                       : OpRegistry::NOP;
                if (newOp != OpRegistry::NOP) {
                    const VReg dstReg = in.rd;
                    xcRewriteLoad(in, newOp, match->srcReg);
                    ++folded;
                    // Do NOT evict the pending entry -- the slot's memory
                    // content is unchanged, so a later load of the same bytes can
                    // also forward. The record counts it for the deletion step even if a
                    // later def-clobber drops the pending.
                    ++records[match->recordIdx].forwardCount;
                    // The load's target is now defined by MOVD/MOVQ ;
                    // its prior alias entry (if any) is stale.
                    regToAddr.erase(dstReg);
                    continue;
                }
                // Fall-through : unmatched load. Continue tracker updates
                // in the generic invalidation block below.
            }

            // ---- Generic invalidation ----------------------------------
            // Calls clobber caller-saved regs and can write memory anywhere ;
            // treat as a full barrier for both the alias map and pending.
            if (InstrAccess::hasSideEffects(op)) {
                pendings.clear();
                regToAddr.clear();
                continue;
            }

            // Any def kills the reg's alias entry (alias map is GPR-only,
            // but a GPR-index that gets redefined -- even by an XMM def
            // sharing the index -- gets erased ; harmless because XMM defs
            // never establish aliases so the entry didn't exist anyway).
            const VReg def = InstrAccess::getDef(in);
            if (def != NO_REG) {
                regToAddr.erase(def);
                // Class-aware clobber check : the def's class must match
                // the pending's srcIsFP for a real clobber. Physreg indices
                // alias between GPR and XMM (0..15 shared), so raw index
                // equality false-matches.
                const bool defIsFP = in.isRdFP();
                std::erase_if(pendings, [&](const XcPendingStore& p) {
                    return def == p.srcReg && defIsFP == p.srcIsFP;
                });
            }
        }
    }

    // Delete a store every read of which was forwarded. That is a
    // claim about the WHOLE function, not the store's block: another block can
    // read the same bytes through its own lea, and a store deleted on the
    // strength of one block's reads left that read looking at uninitialized
    // memory (scripts/selftests/union_cross_block_selftest.phorm).
    bool anyForwarded = false;
    for (const XcStoreRecord& r : records) anyForwarded |= r.forwardCount > 0;
    if (!anyForwarded) return folded;
    const XcFrameReads reads = xcCollectFrameReads(cfg);
    for (const XcStoreRecord& rec : records) {
        if (rec.forwardCount == 0 || !xcStoreUnread(reads, rec)) continue;
        (*rec.ins)[rec.storeIdx] = Instr::nop();
        ++storesRemoved;
    }
    return folded + storesRemoved;
}

// ============================================================================
// Branch folding (the post-regalloc analog of LLVM's BranchFolding, NOT the
// IR-level SimplifyCFG).
//
// After CopyEliminationSsa hollows out a critical-edge-split block — its phi
// copies coalesced to self-copies and were deleted — what remains is a
// "trampoline": a block whose only instruction is an unconditional
// `X86_JMP -> succ`. The greedy layout can elide a jmp only when its target is
// the *next* block, so a trampoline that doesn't land immediately before its
// target costs a real taken branch — frequently on a hot back-edge (a rotated
// loop's latch->header edge, but also switch/branchy code in general; the
// non-rotated json parser carries hundreds). Thread every branch that targets a
// trampoline straight through to the ultimate target, then delete the now-
// unreferenced trampolines. Returns true if anything changed (caller must
// invalidate the analysis cache — blocks are freed).
// ============================================================================

// ============================================================================

// ============================================================================
// Fold a base+disp LEA into an adjacent mem op that uses
// its dest as the base —
//   lea P,[B+C] ; M [P + idx*s + D]   ->   M [B + idx*s + (C+D)]   ; drop lea
// A frame-array access (`&w[0]`) becomes a fresh `lea base,[rsp+C]` per access,
// which clang folds straight into the load's SIB. Runs
// POST-FrameFinalize: the frame-slot lea is only resolved to a concrete
// [RSP+disp] there, so earlier passes (foldAddressModes pre-FrameFinalize,
// Peephole) see only the symbolic slot form and can't fold it.
// Post-RA / final IR (physical regs). Safety: the lea must immediately produce
// the mem op's base, have no index of its own, and its value be dead after the
// use — a load whose dst==P kills it in place; otherwise a forward scan proves
// it dead before any read.
static size_t foldLeaBaseIntoMem(CFG& cfg) {
    // Frame-mode gate: only frameless functions (useRspAddressing). Their stack
    // slots are RSP-relative, which the uninit-slot verifier does NOT track, so
    // folding a slot-base lea is invisible to it. A FRAMED function addresses
    // slots off RBP, whose validity the verifier infers from the lea's
    // address-escape (AddrTaken); folding the lea away loses that signal and
    // yields false "uninit slot read" positives (umap arrays). frameless is the
    // -O2 default, so this still covers the hot path (incl. the sha1 target).
    if (!cfg.function || !cfg.function->useRspAddressing) return 0;
    size_t folded = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& instrs = blk->irBlock->instructions;
        // P is a GPR (a lea dest is always an address in a GPR). Post-RA the VReg
        // index space is SHARED between GPR and XMM, so the dead-check MUST be
        // class-aware: a MOVSD/etc. operand with the same INDEX as P is a DIFFERENT
        // (XMM) register, not a use/def of the GPR P. Classing it blindly (the
        // raw getUses/getDef index) is the recurring class bug — it made this fold
        // drop a still-live lea (FP-test miscompile). Use the per-operand
        // opshape Cls, falling back to the register's own file only for Dynamic.
        auto isUseRole = [](opshape::Role r) {
            return r == opshape::Role::Use || r == opshape::Role::UseDef;
        };
        auto gprUse = [&](const Instruction& in, const opshape::Slot& s, VReg r,
                          VReg P) -> bool {
            if (r != P || !isUseRole(s.role)) return false;
            return s.cls == opshape::Cls::Gpr ||
                   (s.cls == opshape::Cls::Dynamic && !in.isRsFP());
        };
        auto deadAfter = [&](VReg P, size_t at) -> bool {
            for (size_t k = at + 1; k < instrs.size(); ++k) {
                const Instruction& in = instrs[k];
                if (in.op == OpRegistry::NOP) continue;
                const opshape::OperandShape sh = opshape::operandShape(in.op);
                if (gprUse(in, sh.rs1, in.rs1, P) || gprUse(in, sh.rs2, in.rs2, P) ||
                    gprUse(in, sh.rs3, in.rs3, P)) return false;      // GPR read -> live
                if (InstrAccess::isRdUse(in.op) && in.rd == P && !in.isRdFP())
                    return false;                                     // store base read
                for (size_t a = 0; a < in.callArgs.size(); ++a)
                    if (in.callArgs[a] == P && !((in.xmmArgMask >> a) & 1u))
                        return false;                                 // GPR call arg
                if (in.op == OpRegistry::RETURN && in.retValue == P &&
                    !in.hasFlag(FLAG_RESULT_FP)) return false;
                if (isCallOp(in.op) && InstrAccess::callClobbersGprReg(in, P))
                    return true;                                      // call clobbers
                // getGprDef, NOT `getDef(in) == P && !in.isRdFP()`: the CALL above
                // only returns early when P is CALLER-saved, so an FP-returning
                // call with a CALLEE-saved P falls through to here. Its getDef is
                // the XMM callResult and rd is NO_REG (so isRdFP() is false), and
                // XMM<P> aliases GPR P post-RegRewrite -- concluding "dead" for a
                // callee-saved register the call actually preserved.
                if (InstrAccess::getGprDef(in) == P && P != NO_REG)
                    return true;                                      // GPR redefine -> dead
            }
            return false;                                            // block end: conservative
        };
        for (size_t i = 0; i + 1 < instrs.size(); ++i) {
            Instruction& lea = instrs[i];
            if (lea.op != Op::LEA_R) continue;
            const MemOperand leaAddr = memOperand(lea);
            const RegAddr* la = std::get_if<RegAddr>(&leaAddr);      // not an unresolved slot
            if (!la || la->index != NO_REG) continue;                // base+disp only
            const VReg P = lea.rd, B = la->base;
            if (P == NO_REG || !x64::isPhysicalIndex(P)) continue;
            if (B == NO_REG || B == P) continue;
            // Frameless frame base = RSP (the function is useRspAddressing per the
            // gate above). Fold only RSP-base leas — the function's stack slots.
            if (B != physGpr(x64::RSP)) continue;
            size_t j = i + 1;
            while (j < instrs.size() && instrs[j].op == OpRegistry::NOP) ++j;
            if (j >= instrs.size()) continue;
            Instruction& m = instrs[j];
            // The mem ops this folds into, and each one's register operand that is
            // NOT part of the address (the address itself comes from memOperand):
            //   load    MOV_RM/MOVSD_RM/MOVSS_RM    : dst=rd (a def)
            //   store   MOV_MR/MOVSD_MR/MOVSS_MR    : val=rs1
            //   ld-op   ADD_RM..XOR_RM / *SD_RM_MEM : other=rs1
            VReg other = NO_REG;
            switch (m.op) {
                case Op::MOV_RM: case Op::MOVX_RM: case Op::MOVSD_RM: case Op::MOVSS_RM:
                    break;
                case Op::MOV_MR: case Op::MOVSD_MR: case Op::MOVSS_MR:
                case Op::BT_MR:  // store-shaped : bit-index reg=rs1
                    other = m.rs1; break;
                case Op::ADD_RM: case Op::SUB_RM: case Op::AND_RM:
                case Op::OR_RM:  case Op::XOR_RM:
                case Op::CMP_RM: case Op::TEST_RM:
                case Op::ADDSD_RM_MEM: case Op::SUBSD_RM_MEM:
                case Op::MULSD_RM_MEM: case Op::DIVSD_RM_MEM:
                case Op::ADDSS_RM_MEM: case Op::SUBSS_RM_MEM:
                case Op::MULSS_RM_MEM: case Op::DIVSS_RM_MEM:
                // VEX 3-op scalar SSE mem-source (same slot layout as the
                // legacy _RM_MEM group above : rs2 = base, rs3 = index).
                case Op::VADDSD_RM_MEM: case Op::VSUBSD_RM_MEM:
                case Op::VMULSD_RM_MEM: case Op::VDIVSD_RM_MEM:
                case Op::VADDSS_RM_MEM: case Op::VSUBSS_RM_MEM:
                case Op::VMULSS_RM_MEM: case Op::VDIVSS_RM_MEM:
                    other = m.rs1; break;
                default: continue;
            }
            const MemOperand mAddr = memOperand(m);
            const RegAddr* ma = std::get_if<RegAddr>(&mAddr);        // not an unresolved slot
            if (!ma || ma->base != P || ma->index == P || other == P) continue;
            const long long nd = static_cast<long long>(ma->disp) + la->disp;
            if (nd < INT32_MIN || nd > INT32_MAX) continue;
            // The lea's value in P must be dead after the mem op: either the mem
            // op redefines P (a load whose dst==P reads its base then overwrites
            // it), or a forward scan proves no later read before redefinition.
            // The mem op kills P in place only if it GPR-redefines P (a GPR load
            // whose dst==P reads its base then overwrites it). An XMM def with the
            // same index is NOT a kill of the GPR P.
            const bool safe = (InstrAccess::getGprDef(m) == P && P != NO_REG) ||
                              deadAfter(P, j);
            if (!safe) continue;
            RegAddr rebased = *ma;
            rebased.base = B;
            rebased.disp = static_cast<int32_t>(nd);
            setMemOperand(m, rebased);
            lea = Instr::nop();
            ++folded;
            // `la` points into `leaAddr`, a copy, so it still names the lea's
            // displacement now that the lea itself is a NOP.
            CFG_DEBUG_PRINT("LeaBaseFold", "%s: dropped lea %s,[%s%+d] into mem op\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                x64::gprName(static_cast<int8_t>(hwIndex(P))),
                x64::gprName(static_cast<int8_t>(hwIndex(B))), (int)la->disp);
        }
    }
    return folded;
}

// ============================================================================
// OptimizationPipeline::run
// ============================================================================

// Auto-select frameless (RSP-relative, no RBP frame) per function. A
// function that doesn't need a true frame pointer (Phorm has no dynamic stack
// adjustment / alloca, so that's every function) reclaims RBP into the
// allocatable GPR pool AND sheds the `push rbp`/`lea rbp` + `mov rsp,rbp`/`pop
// rbp` prologue/epilogue churn. Frameless is valid for ANY function — the
// PHORM_OMIT_FP=1 config compiles everything this way — and helps even
// spill-heavy code (the freed register relieves pressure: matmul tiled is
// ~-22% frameless). Runs FIRST, before DropElaboration / coloring /
// FrameFinalize / jit_unwind, which all key off useRspAddressing. This is the
// SOLE frame-mode decision: genFrameEnter/genFrameExit always emit the framed RBP
// prologue/epilogue (they cannot know this run's opt level), and this pass strips
// them to the frameless shape when omitFpPolicy says so.
//
// Gating (matches LLVM/GCC), all folded into
// omitFpPolicy (this compile's per-run snapshot, honoring the PHORM_OMIT_FP override):
//   - -O0 / unoptimized: FRAMED — keep RBP for cheap debugger stack walks.
//   - -O1 / -O2:         FRAMELESS — reclaim RBP + shed the prologue churn.
//   - PHORM_OMIT_FP=0:   force FRAMED everywhere (profiling-policy override).
//   - PHORM_OMIT_FP=1:   force FRAMELESS everywhere (strip runs for every function).
void autoSelectFrameless(CFG& cfg, bool omitFpPolicy) {
    Function* fn = cfg.function;
    if (!fn) return;
    if (kMacroDebug)
        MACRO_LOG("autoSelectFrameless fn='%s' fnPtr=%p omitFpPolicy=%d cfg.codegen.omitFp=%d",
                  fn->name.c_str(), (void*)fn, (int)omitFpPolicy, (int)cfg.codegen.omitFp);
    // Decide the per-function frame mode HERE, before anything downstream reads
    // useRspAddressing — allocatableGprCount (the SsaPipeline k_gpr) and the
    // coloring palette must agree, and both now consult useRspAddressing.
#ifdef _WIN32
    // omitFpPolicy is THIS compile's opt-aware frame-pointer decision, sampled from
    // its own opt level into PipelineConfig (NOT read live from the global registry,
    // which a concurrent compile at a different opt level would flip). It already
    // folds in the PHORM_OMIT_FP / --flag omit-fp override.
    const bool frameless = omitFpPolicy;
#else
    // Frameless (RSP-relative addressing) is sound on SysV too — GCC/Clang omit
    // the frame pointer on Linux at -O2. The Linux DWARF-CFI frameless unwind
    // path is now implemented (platphorm/jit_unwind.cpp #else: an FDE with a
    // constant RSP-relative CFA for the no-RBP prologue, registered via
    // __register_frame), so C++ EH + backtrace traverse frameless JIT frames.
    // Same opt-aware policy as Windows (see the #ifdef branch).
    const bool frameless = omitFpPolicy;
#endif
    if (!frameless) return;            // framed: keep the IRGen-emitted RBP prologue
    if (fn->useRspAddressing) return;  // already marked frameless
    fn->useRspAddressing = true;
    if (kMacroDebug)
        MACRO_LOG("USERSP-set fn='%s' fnPtr=%p", fn->name.c_str(), (void*)fn);
    // Strip the framed RBP prologue/epilogue genFrameEnter/genFrameExit ALWAYS
    // emit (they are frame-mode-agnostic; this pass is the sole decider). Prologue:
    // drop `push rbp` + `lea rbp,[rsp]`, leaving `sub rsp / alloc_locals`.
    if (fn->entryBlock) {
        auto& ins = fn->entryBlock->instructions;
        ins.erase(std::remove_if(ins.begin(), ins.end(), [](const Instruction& in) {
            return (in.op == Op::PUSH_R && in.rs1 == physGpr(x64::RBP)) ||
                   (in.op == Op::LEA_R  && in.rd  == physGpr(x64::RBP));
        }), ins.end());
    }
    // Convert each epilogue `mov rsp,rbp ; pop rbp` → `add rsp, 0` (FrameFinalize
    // patches the immediate to stackSize+8 for the frameless shape).
    for (auto& blk : fn->blocks) {
        if (!blk) continue;
        auto& ins = blk->instructions;
        for (size_t i = 0; i + 1 < ins.size(); ++i) {
            if (ins[i].op == Op::MOV_RR && ins[i].rd == physGpr(x64::RSP) &&
                ins[i].rs1 == physGpr(x64::RBP) &&
                ins[i + 1].op == Op::POP_R && ins[i + 1].rd == physGpr(x64::RBP)) {
                ins[i] = Instr::add_ri(physGpr(x64::RSP), physGpr(x64::RSP), 0);
                ins.erase(ins.begin() + i + 1);
            }
        }
    }
}

// A legacy-SSE encoding that touches an XMM register: run while ymm upper halves are
// dirty it pays the AVX/SSE transition, so a dirty region must hold none.
// Does `in` write above the low 128 bits of its XMM destination? A sized vector op says
// so in `size`. Asked only of an instruction with an XMM destination.
static bool writesYmmDef(const Instruction& in) {
    return widerThanXmm(in.size);
}

// The row by op and width alone (VEX or not is the op's, in every variant), so this reads
// IR before allocation too, where an operand may still be a frame slot that has no
// encoder form.
static bool isLegacyEncoding(const InstrCore& core) {
    const EncRow* row = row_for_fixup(opAndWidthOf(core));
    return row && !rowIsVexOrEvex(*row);
}

static bool isLegacyXmmOp(const Function& fn, const Instruction& in) {
    // An #asm block is legacy when any of its instructions is: nothing rewrites user asm.
    if (const AsmBlockPayload* pl = fn.asmPayloadOf(in)) {
        for (const EncoderInstruction& e : pl->instructions)
            if ((opshape::rdIsXmm(e) || opshape::rs1IsXmm(e)) && isLegacyEncoding(e)) return true;
        return false;
    }
    VRegList xu;
    InstrAccess::getXmmUses(in, xu);
    if (InstrAccess::getXmmDef(in) == NO_REG && xu.empty()) return false;
    return isLegacyEncoding(in.core());
}

// A legacy op that writes lane 0 and keeps the destination's other lanes, as its
// 3-operand VEX twin, which takes those lanes from VEX.vvvv (rs1) and its source in rs2. The
// legacy form merges from the destination IMPLICITLY; the twin's rs1 is a real read, so it must
// name a register that holds a value. Phorm's scalar model leaves the upper lanes don't-care:
//  - an XMM-sourced op (sqrt, round, sd<->ss) merges from its own source, `vsqrtsd x1, x2, x2`:
//    defined, and no dependency on the destination's previous value;
//  - an int->fp convert's source is a GPR, so it merges from the destination, which
//    zeroMergeDestinations then defines with the zero idiom just before it (also the dependency
//    break). Left reading the destination, the twin read a register nothing had written
//    (PHORM_VERIFY: invalid-reg-use in fmt_min.to_string_d at O0, where BreakConvertDeps, which
//    used to supply the zero, does not run).
static bool vexMerge(Instruction& in, Op twin) {
    in.rs2 = in.rs1;
    if (!isIntToFpConvert(twin)) in.rs1 = in.rs2;
    else in.rs1 = in.rd;
    opshape::requireXmmRdRs1(twin, "vexMerge");
    in.op = twin;
    return true;
}

// The zero idiom before every VEX int->fp convert merging from its own destination (vexMerge),
// unless the instruction before it is that zero already. Every level: it defines the merge source.
static bool zeroMergeDestinations(CFG& cfg) {
    bool changed = false;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& instrs = blk->irBlock->instructions;
        InstrVec out;
        out.reserve(instrs.size());
        for (Instruction& in : instrs) {
            if (isIntToFpConvert(in.op) && isVexUpperMerge(in.op) && in.rs1 == in.rd &&
                !(!out.empty() && out.back().op == Op::VXORPS_ZERO_RR && out.back().rd == in.rd)) {
                out.push_back(Instr::vxorps_zero(in.rd));
                changed = true;
            }
            out.push_back(in);
        }
        instrs = std::move(out);
    }
    return changed;
}

// The VEX twin of a scalar FP op -- a convert, sqrt, arithmetic, a compare, the zero idiom -- so a
// vector loop's exits need no VZEROUPPER for the scalar code around it; false when `in`
// has none or ymm-vex-scalar-ops is off.
static bool vexScalarForm(Instruction& in) {
    static const bool on = kYmmVexScalarOps.asBool();
    if (!on) return false;
    switch (in.op) {
        case Op::XORPS_RR: {   // the zero idiom, xorps xd, xd
            in.op = Op::VXORPS_ZERO_RR;
            in.rs1 = in.rs2 = in.rd;
            in.size = 16;
            return true;
        }
        case Op::CVTSI2SD_RR:     return vexMerge(in, Op::VCVTSI2SD_RR);
        case Op::CVTSI2SS_RR:     return vexMerge(in, Op::VCVTSI2SS_RR);
        case Op::CVTSI2SD_R32_RR: return vexMerge(in, Op::VCVTSI2SD_R32_RR);
        case Op::CVTSI2SS_R32_RR: return vexMerge(in, Op::VCVTSI2SS_R32_RR);
        case Op::CVTSD2SS_RR:     return vexMerge(in, Op::VCVTSD2SS_RR);
        case Op::CVTSS2SD_RR:     return vexMerge(in, Op::VCVTSS2SD_RR);
        case Op::SQRTSD_RR:       return vexMerge(in, Op::VSQRTSD_RR);
        case Op::SQRTSS_RR:       return vexMerge(in, Op::VSQRTSS_RR);
        case Op::ROUNDSD_RRI:     return vexMerge(in, Op::VROUNDSD_RRRI);   // the imm8 stays
        case Op::ROUNDSS_RRI:     return vexMerge(in, Op::VROUNDSS_RRRI);
        // The sign-mask ops (negation, fabs, copysign) as their packed VEX twins at VEX.128:
        // 3-address already, the scalar in the low lane whatever the rest holds.
        case Op::ANDPD_RR: case Op::ORPD_RR: case Op::XORPD_RR:
        case Op::ANDPS_RR: case Op::ORPS_RR: {
            switch (in.op) {
                case Op::ANDPD_RR: in.op = Op::VANDPD_RR; break;
                case Op::ORPD_RR:  in.op = Op::VORPD_RR;  break;
                case Op::XORPD_RR: in.op = Op::VXORPD_RR; break;
                case Op::ANDPS_RR: in.op = Op::VANDPS_RR; break;
                case Op::ORPS_RR:  in.op = Op::VORPS_RR;  break;
                default: throw std::logic_error("vexScalarForm: not a sign-mask op");
            }
            if (in.rs2 == NO_REG) in.rs2 = in.rs1;   // no rs2 reads rs1 twice (the interpreter's rule)
            in.size = 16;
            return true;
        }
        // Scalar arithmetic is still 3-address here (emit_prepare ties rd to rs1 later),
        // which is the VEX form's own shape: the upper lanes come from rs1 either way.
        case Op::ADDSD_RR: in.op = Op::VADDSD_RRR; return true;
        case Op::SUBSD_RR: in.op = Op::VSUBSD_RRR; return true;
        case Op::MULSD_RR: in.op = Op::VMULSD_RRR; return true;
        case Op::DIVSD_RR: in.op = Op::VDIVSD_RRR; return true;
        case Op::ADDSS_RR: in.op = Op::VADDSS_RRR; return true;
        case Op::SUBSS_RR: in.op = Op::VSUBSS_RRR; return true;
        case Op::MULSS_RR: in.op = Op::VMULSS_RRR; return true;
        case Op::DIVSS_RR: in.op = Op::VDIVSS_RRR; return true;
        // Max / min are not commutative (rs2 wins a NaN or a tie), and the VEX form keeps
        // the operand order: vmaxsd xd, xs1, xs2 is max(xs1, xs2) with xs2 the tie-winner.
        case Op::MAXSD_RR: in.op = Op::VMAXSD_RRR; return true;
        case Op::MINSD_RR: in.op = Op::VMINSD_RRR; return true;
        case Op::MAXSS_RR: in.op = Op::VMAXSS_RRR; return true;
        case Op::MINSS_RR: in.op = Op::VMINSS_RRR; return true;
        case Op::ADDSD_RM_MEM: in.op = Op::VADDSD_RM_MEM; return true;
        case Op::SUBSD_RM_MEM: in.op = Op::VSUBSD_RM_MEM; return true;
        case Op::MULSD_RM_MEM: in.op = Op::VMULSD_RM_MEM; return true;
        case Op::DIVSD_RM_MEM: in.op = Op::VDIVSD_RM_MEM; return true;
        case Op::ADDSS_RM_MEM: in.op = Op::VADDSS_RM_MEM; return true;
        case Op::SUBSS_RM_MEM: in.op = Op::VSUBSS_RM_MEM; return true;
        case Op::MULSS_RM_MEM: in.op = Op::VMULSS_RM_MEM; return true;
        case Op::DIVSS_RM_MEM: in.op = Op::VDIVSS_RM_MEM; return true;
        // The pool-constant forms, as the RR ones: 3-address here, the VEX form's shape.
        case Op::ADDSD_RM: in.op = Op::VADDSD_RC; return true;
        case Op::SUBSD_RM: in.op = Op::VSUBSD_RC; return true;
        case Op::MULSD_RM: in.op = Op::VMULSD_RC; return true;
        case Op::DIVSD_RM: in.op = Op::VDIVSD_RC; return true;
        case Op::ADDSS_RM: in.op = Op::VADDSS_RC; return true;
        case Op::SUBSS_RM: in.op = Op::VSUBSS_RC; return true;
        case Op::MULSS_RM: in.op = Op::VMULSS_RC; return true;
        case Op::DIVSS_RM: in.op = Op::VDIVSS_RC; return true;
        case Op::CVTTSD2SI_RR:     in.op = Op::VCVTTSD2SI_RR;     return true;
        case Op::CVTSD2SI_RR:      in.op = Op::VCVTSD2SI_RR;      return true;
        case Op::CVTTSS2SI_RR:     in.op = Op::VCVTTSS2SI_RR;     return true;
        case Op::CVTSS2SI_RR:      in.op = Op::VCVTSS2SI_RR;      return true;
        case Op::CVTTSD2SI_R32_RR: in.op = Op::VCVTTSD2SI_R32_RR; return true;
        case Op::CVTSD2SI_R32_RR:  in.op = Op::VCVTSD2SI_R32_RR;  return true;
        case Op::CVTTSS2SI_R32_RR: in.op = Op::VCVTTSS2SI_R32_RR; return true;
        case Op::CVTSS2SI_R32_RR:  in.op = Op::VCVTSS2SI_R32_RR;  return true;
        case Op::UCOMISD_RR:       in.op = Op::VUCOMISD_RR;       return true;
        case Op::UCOMISS_RR:       in.op = Op::VUCOMISS_RR;       return true;
        default: return false;
    }
}

// The VEX twin of a legacy-SSE op the allocator and the rematerializer leave in a ymm
// region -- a spill reload / write-back of an 8- or 4-byte XMM value, a GPR's bits
// moved into an XMM, or a vexScalarForm op -- rewritten in place; false when `in` has
// none. The operands and the address are the legacy op's: only the encoding changes.
static bool vexForm(Instruction& in) {
    switch (in.op) {
        case Op::MOVQ_XR:  in.op = Op::VMOVQ_XR;  in.size = 8; return true;
        case Op::MOVD_XR:  in.op = Op::VMOVD_XR;  in.size = 4; return true;
        case Op::MOVQ_RX:  in.op = Op::VMOVQ_RX;  in.size = 8; return true;
        case Op::MOVD_RX:  in.op = Op::VMOVD_RX;  in.size = 4; return true;
        case Op::MOVSD_RM: in.op = Op::VMOVSD_RM; in.size = 8; return true;
        case Op::MOVSD_MR: in.op = Op::VMOVSD_MR; in.size = 8; return true;
        case Op::MOVSS_RM: in.op = Op::VMOVSS_RM; in.size = 4; return true;
        case Op::MOVSS_MR: in.op = Op::VMOVSS_MR; in.size = 4; return true;
        default: return vexScalarForm(in);
    }
}

// Every XMM register copy -- a `movsd xd, xs` copies the value as `movapd` does (the
// encoder emits both so); left legacy-encoded in a dirty region, mm4x4's late vector
// loop paid the AVX/SSE transition on it every row (4546 us against 41).
static bool isXmmRegCopy(const Instruction& in) {
    return (in.op == Op::COPY && in.isRdFP()) || isFpRegMove(in.op);
}

bool staysLegacyInYmmFunction(const Function& fn, const Instruction& in) {
    if (isXmmRegCopy(in) || !isLegacyXmmOp(fn, in)) return false;
    static const bool regionVex = kYmmRegionVex.asBool();   // =0: finalizeYmmFunction rewrites none
    Instruction twin = in;
    return !regionVex || !vexForm(twin);
}

const Instruction* firstStayingLegacyInYmm(const CFG& cfg) {
    if (!cfg.function) throw std::logic_error("firstStayingLegacyInYmm: a CFG without its function");
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions)
            if (staysLegacyInYmmFunction(*cfg.function, in)) return &in;
    }
    return nullptr;
}

static std::atomic<size_t> g_ymmLegacySites{0};

size_t takeYmmLegacySites() {
    return g_ymmLegacySites.exchange(0, std::memory_order_relaxed);
}

// A call, or leaving the function.
static bool isYmmBoundary(const Instruction& in) {
    if (in.op == Op::X86_RET || in.op == OpRegistry::TAIL_JMP) return true;
    return InstrAccess::clobbersCallerSavedVectors(in);
}

// Where the upper halves become clean: a VZEROUPPER, or a boundary (the callee returns
// clean, as LLVM assumes).
static bool cleansYmm(const Instruction& in) {
    return in.op == Op::VZEROUPPER || isYmmBoundary(in);
}

// Whether the ymm upper halves may be dirty entering each block. A block's exit state is
// its LAST effect: `dirties` dirties, cleansYmm or `cleans` cleans (a `cleans` op that
// also dirties leaves them dirty).
template <class Dirties, class Cleans>
static std::unordered_map<const CFGBlock*, bool> ymmEntryDirty(const CFG& cfg, Dirties dirties,
                                                               Cleans cleans) {
    enum class Effect : uint8_t { None, Dirty, Clean };
    std::unordered_map<const CFGBlock*, Effect> last;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        Effect e = Effect::None;
        for (const Instruction& in : blk->irBlock->instructions) {
            if (cleansYmm(in) || cleans(in)) e = Effect::Clean;
            if (!cleansYmm(in) && dirties(in)) e = Effect::Dirty;
        }
        last[blk.get()] = e;
    }
    std::unordered_map<const CFGBlock*, bool> entryDirty;
    auto exitDirty = [&](const CFGBlock* b) {
        const Effect e = last[b];
        return e == Effect::Dirty || (e == Effect::None && entryDirty[b]);
    };
    for (bool grew = true; grew; ) {
        grew = false;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock || entryDirty[blk.get()]) continue;
            for (const CFGBlock* p : blk->predecessors)
                if (p->reachable && p->irBlock && exitDirty(p)) {
                    entryDirty[blk.get()] = true;
                    grew = true;
                    break;
                }
        }
    }
    return entryDirty;
}

// Before allocation, what may leave a ymm register's upper half dirty: a 256-bit write,
// or any read or write of a 32-byte value -- one live across a call is reloaded at its
// next use, a 256-bit write again.
static bool touchesYmmValue(const Function& fn, const Instruction& in) {
    const VReg d = InstrAccess::getXmmDef(in);
    if (d != NO_REG && (writesYmmDef(in) || widerThanXmm(fn.typeOf(d).bytes))) return true;
    VRegList xu;
    InstrAccess::getXmmUses(in, xu);
    for (VReg u : xu)
        if (widerThanXmm(fn.typeOf(u).bytes)) return true;
    return false;
}

size_t cleanBeforeLegacyInYmm(CFG& cfg) {
    static const bool on = kYmmCleanBeforeLegacy.asBool();
    const Function* fn = cfg.function;
    if (!on || !fn || !fn->holdsWideVectors()) return 0;
    auto legacy = [&](const Instruction& in) { return staysLegacyInYmmFunction(*fn, in); };
    auto dirties = [&](const Instruction& in) { return touchesYmmValue(*fn, in); };
    std::unordered_map<const CFGBlock*, bool> entryDirty = ymmEntryDirty(cfg, dirties, legacy);
    size_t inserted = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        bool dirty = entryDirty[blk.get()];
        auto& ins = blk->irBlock->instructions;
        InstrVec out;
        out.reserve(ins.size() + 1);
        for (Instruction& in : ins) {
            if (dirty && legacy(in)) {
                out.push_back(Instruction{Op::VZEROUPPER});
                ++inserted;
                dirty = false;
                CFG_DEBUG_PRINT("YmmClean", "%s %s: VZEROUPPER before %s\n", fn->name.c_str(),
                                blockId(blk.get()).c_str(), renderInstr(in).c_str());
            }
            out.push_back(in);
            if (cleansYmm(in)) dirty = false;
            else if (dirties(in)) dirty = true;
        }
        ins.swap(out);
    }
    return inserted;
}

// A function holding a 32-byte (ymm) value,
// once every register copy and frame access is in place:
//  - every full XMM register copy is a VEX VMOVAPS: 256-bit where the register may
//    hold a 32-byte value (a per-register forward width over the CFG: a 32-byte write
//    makes it 32, any other XMM write 16, a copy carries its source's, a join takes
//    the widest), so a ymm value is copied whole; VEX.128 everywhere else, which
//    leaves the upper halves CLEAN -- a 256-bit copy of a scalar dirtied them, and
//    every legacy-SSE op after it (a scalar remainder loop) paid the transition;
//  - `vzeroupper` before every ABI call boundary and every exit WHERE THE UPPER
//    HALVES MAY BE DIRTY, so the callee or caller never runs SSE code against
//    them (LLVM's X86VZeroUpper, the same per-block dirty state). A 256-bit
//    register write dirties; vzeroupper and a call clean (the callee returns
//    clean, as LLVM assumes). Nothing 32-byte is live at an insertion point in a
//    register: spill-around-call moved every such value into memory, and
//    vzeroupper leaves the low 128 bits -- the argument registers -- intact.
// Functions without a 32-byte value are untouched.
//
// Every function's scalar FP arithmetic, converts, sqrt / round, sign masks and zero idiom
// take their VEX forms first (vex-scalar-everywhere), dirty upper halves or not. They are
// 3-address here, the VEX form's own shape, where emit_prepare ties a legacy op's
// destination to its first source with a register copy whenever the allocator put them
// apart -- about nine `movapd` an element in a scalar exp loop. The target has AVX (the
// vectorizer emits it unconditionally), and a VEX.128 op leaves the upper halves clean, so
// this never costs a transition.
static bool vexScalarEverywhere(CFG& cfg) {
    static const bool on = kVexScalarEverywhere.asBool();
    const Function* fn = cfg.function;
    if (!on || !fn) return false;
    size_t rewritten = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (Instruction& in : blk->irBlock->instructions)
            if (isLegacyXmmOp(*fn, in) && vexScalarForm(in)) ++rewritten;
    }
    if (rewritten) CFG_DEBUG_PRINT("VexScalar", "%s: %zu scalar op(s) in their VEX form\n", fn->name.c_str(), rewritten);
    return rewritten != 0;
}

// A function holding no ymm / zmm value (finalizeYmmFunction rewrites every copy of one that
// does): each register copy naming a vector register 16..31 becomes a VMOVAPS of 16 bytes,
// whose EVEX form reaches them -- the legacy movaps / movapd a copy is otherwise encoded as
// cannot. Only packed 16-byte values are there (a scalar is held below 16: ssa_pipeline's
// computeForbiddenXmmColors), so 16 bytes is the whole value.
static bool evexRegisterCopies(CFG& cfg) {
    const Function* fn = cfg.function;
    if (!fn || fn->holdsWideVectors()) return false;
    auto high = [](VReg r) {
        return x64::isPhysicalXmm(r) && hwIndex(r) >= x64::NUM_XMM_REGS;
    };
    bool changed = false;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (Instruction& in : blk->irBlock->instructions) {
            if (!isXmmRegCopy(in) || in.op == Op::VMOVAPS_RR || !(high(in.rd) || high(in.rs1))) continue;
            Instruction m{Op::VMOVAPS_RR};
            m.rd = in.rd;
            m.rs1 = in.rs1;
            m.size = 16;
            in = m;
            changed = true;
        }
    }
    return changed;
}

static bool finalizeYmmFunction(CFG& cfg) {
    const Function* fn = cfg.function;
    if (!fn || !fn->holdsWideVectors()) return false;
    bool changed = false;

    // The widest value each vector register may hold: 64, 32 or 16 (anything narrower). Where
    // a register's width is not known (a copy from an unknown source), the widest the function
    // holds: a copy that is too wide moves dead bytes, one too narrow loses live ones.
    using Widths = std::array<uint8_t, x64::NUM_VEC_REGS>;
    const uint8_t widest = fn->vectorBytes;
    auto xmmIdx = [](VReg r) { return x64::isPhysicalIndex(r) ? static_cast<int>(hwIndex(r)) : -1; };
    auto step = [&](const Instruction& in, Widths& w) {
        if (in.op == Op::VZEROUPPER) {
            for (size_t r = 0; r < x64::NUM_XMM_REGS; ++r) w[r] = 16;   // 16..31 keep their uppers
            return;
        }
        inphorm::implicitDefs(in.core()).onlyFile(RegCls::Vec).forEach([&](VReg r) {
            w.at(static_cast<size_t>(hwIndex(r))) = 16;   // a callee's results
        });
        if (isXmmRegCopy(in)) {
            const int d = xmmIdx(in.rd), s = xmmIdx(in.rs1);
            if (d >= 0) w[static_cast<size_t>(d)] = (in.op == Op::VMOVAPS_RR && !widerThanXmm(in.size)) ? 16
                                                  : s >= 0 ? w[static_cast<size_t>(s)] : widest;
            return;
        }
        const int d = xmmIdx(InstrAccess::getXmmDef(in));
        if (d >= 0) w[static_cast<size_t>(d)] = !writesYmmDef(in) ? 16 : in.size == 64 ? 64 : 32;
    };
    std::unordered_map<const CFGBlock*, Widths> widthIn, widthOut;
    Widths narrow;
    narrow.fill(16);
    for (bool grew = true; grew; ) {
        grew = false;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            Widths w = narrow;                                // nothing 32-byte enters the function
            for (const CFGBlock* p : blk->predecessors) {
                auto it = widthOut.find(p);
                if (it == widthOut.end()) continue;
                for (size_t r = 0; r < w.size(); ++r) w[r] = std::max(w[r], it->second[r]);
            }
            widthIn[blk.get()] = w;
            for (const Instruction& in : blk->irBlock->instructions) step(in, w);
            auto out = widthOut.find(blk.get());
            if (out == widthOut.end() || out->second != w) {
                widthOut[blk.get()] = w;
                grew = true;
            }
        }
    }
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        Widths w = widthIn[blk.get()];
        // A copy the colourer gave one register on both sides is a no-op as SSE (movsd /
        // movaps from itself) or a 256-bit VEX copy, and is dropped, not rewritten: as a VEX.128 VMOVAPS it would
        // clear the upper half, an effect the original never had, and EmitPrepare's self-move
        // drop no longer knows it. Its width step is the identity, so `w` is unchanged.
        auto& list = blk->irBlock->instructions;
        const size_t before = list.size();
        list.erase(std::remove_if(list.begin(), list.end(), [](const Instruction& in) {
                       if (!isXmmRegCopy(in) || in.rd != in.rs1) return false;
                       return !isVexFpRegMove(in.op) || widerThanXmm(in.size);   // a VEX.128 self-copy clears the upper half
                   }), list.end());
        changed = changed || list.size() != before;
        for (Instruction& in : list) {
            if (isXmmRegCopy(in) && in.op != Op::VMOVAPS_RR) {
                const int s = xmmIdx(in.rs1);
                Instruction m{Op::VMOVAPS_RR};
                m.rd = in.rd;
                m.rs1 = in.rs1;
                static const bool regionVex = kYmmRegionVex.asBool();
                m.size = !regionVex || s < 0 ? widest : w[static_cast<size_t>(s)];   // .512 / .256 / .128
                in = m;
                changed = true;
            }
            step(in, w);
        }
    }
    auto dirties = [](const Instruction& in) {      // writes a ymm register
        return InstrAccess::getXmmDef(in) != NO_REG && writesYmmDef(in);
    };
    std::unordered_map<const CFGBlock*, bool> entryDirty =
        ymmEntryDirty(cfg, dirties, [](const Instruction&) { return false; });
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        bool dirty = entryDirty[blk.get()];
        // What left the halves dirty, for the trace: the block's own last 256-bit write, else
        // a predecessor's.
        std::string dirtiedBy = dirty ? "a predecessor" : "";
        auto& ins = blk->irBlock->instructions;
        InstrVec out;
        out.reserve(ins.size() + 2);
        for (Instruction& in : ins) {
            if (isYmmBoundary(in) && dirty) {
                out.push_back(Instruction{Op::VZEROUPPER});
                changed = true;
                dirty = false;
            }
            // Legacy SSE against dirty upper halves pays the AVX/SSE transition: the
            // spill and remat moves become their VEX twins; anything else is named.
            static const bool regionVex = kYmmRegionVex.asBool();
            if (dirty && isLegacyXmmOp(*fn, in)) {
                if (regionVex && vexForm(in)) {
                    changed = true;
                } else {
                    g_ymmLegacySites.fetch_add(1, std::memory_order_relaxed);
                    CFG_DEBUG_PRINT("YmmLegacy", "%s %s: legacy SSE with dirty upper halves: %s (dirtied by %s)\n",
                                    fn->name.c_str(), blockId(blk.get()).c_str(), renderInstr(in).c_str(),
                                    dirtiedBy.c_str());
                }
            }
            out.push_back(in);
            if (cleansYmm(in)) dirty = false;
            else if (dirties(in)) {
                dirty = true;
                if (cfgDebugActive()) dirtiedBy = renderInstr(in);
            }
        }
        ins.swap(out);
    }
    return changed;
}

PipelineResult OptimizationPipeline::run(CFG& cfg) {
    // Every pipeline entry funnels here, so this is where a pass-time diagnostic (a
    // crash report, a stale-analysis throw) learns which function it is in.
    CompileFnScope _compileScope(cfg.function->name.c_str());
    PipelineResult result;
    am_.invalidate();  // Start fresh

    // Freeze this compile's opt-aware codegen policy onto the CFG BEFORE any pass,
    // so every frame-mode / tco decision reads the same per-compile value (immune
    // to a concurrent differing-level compile flipping it).
    cfg.codegen = config_.codegen;
    cfg.context = config_.context;
    cfg.optLevel = config_.optLevel;

    CFG_DEBUG_FUNC("Pipeline", cfg.function->name.c_str());

    // Pick the frame model for this function before any frame-mode-keyed
    // pass (DropElaboration, coloring, FrameFinalize, unwind). Frameless at
    // -O1/-O2, framed at -O0.
    //
    // The legacy allocator (-O0-only, PHORM_SSA_REGALLOC=0) emits RBP-hardcoded
    // spills / callee-save prologue / param homing, so it CANNOT run frameless:
    // under PHORM_OMIT_FP=1 the RBP frame is stripped but the spills still address
    // [RBP+disp] -> AV. Force FRAMED for the legacy path regardless of omit-fp;
    // frameless is an SSA-path capability, and legacy is a compile-speed fast path,
    // not a codegen one.
    autoSelectFrameless(cfg, config_.codegen.omitFp && config_.useSsaRegalloc);

    // ========================================================================
    // Mandatory Phase 1: Reachability
    // ========================================================================
    { CFG_PASS_TIME("Reachability");
      am_.getResult<ReachabilityAnalysis>(cfg); }
    result.passesRun++;

    // ========================================================================
    // Phase 1.5: pre-SSA loop rotation (structural guard-hoist + bottom-test
    // latch). Runs before the high-level opts and SSA construction, so LICM /
    // the unroller consume the rotated shape. This is the sole structural-
    // rotation path (emitLoop marks top-test loops, this rotates them). No-op
    // when rotation is off or a function has no marked loops. loop_rotation.h.
    // ========================================================================
    { CFG_PASS_TIME("LoopRotation");
      rotateLoops(cfg, am_); }
    dumpPassIr(cfg, "Pre::LoopRotation");

    // ========================================================================
    // Mandatory Phase 2: Escape Analysis
    // ========================================================================
    { CFG_PASS_TIME("EscapeAnalysis");
      result.escapeInfo = am_.getResult<EscapeAnalysis>(cfg); }
    result.passesRun++;

    iterateHighLevelOpts(cfg, result);
    lowerHighLevel(cfg, result);
    allocateRegisters(cfg, result);
    machinePasses(cfg, result);
    finishFinalIr(cfg, result);

    CFG_DEBUG_PRINT("Pipeline", "Completed: %d passes, changes=%s\n",
                   result.passesRun, result.hadChanges ? "yes" : "no");

    return result;
}

void OptimizationPipeline::iterateHighLevelOpts(CFG& cfg, PipelineResult& result) {
    // ========================================================================
    // Optional Phase 2.5: Iterative High-Level Optimizations
    // ========================================================================
    // Run before Drop Elaboration and CC Lowering while IR is still
    // in high-level virtual-register form. Iterate until no changes
    // or max iterations reached, since one pass can enable another
    // (e.g., ConstProp creates dead code for DCE).
    if (config_.hasOptimizationPasses()) {

        int iteration = 0;
        static const int maxOptIterFlag = kMaxOptIter.asInt();
        int maxIter = (maxOptIterFlag >= 0) ? maxOptIterFlag : config_.maxOptIterations;

        // Per-iteration fixpoint trace: which passes mutated each round, and how
        // many rounds the function took to converge. Shows WHY a function needs
        // >1 iteration -- a giant function cascades optimizations across its body,
        // so a change in one region re-triggers passes over the rest next round.
        // Its OWN env switch (not just CFG_DEBUG) so it can be aggregated over a
        // whole suite without the CFG_DEBUG firehose drowning it / dominating time.
        static const bool pipeTraceEnv = kPipelineTrace.asBool();
        const bool pipeTrace = pipeTraceEnv || cfgDebugActive();

        // Dirty-set scheduling (kPassWorklist). `dirty` holds the passes still
        // worth running; a pass runs only when its bit is set, and on change
        // re-queues kPassConsumers (worklist) or the whole enabled set (re-run-all).
        // enabledMask is the config-gated pass set; dirty stays a
        // subset of it. Loop ends when no pass is dirty.
        static const bool worklist = kPassWorklist.asBool();
        const uint8_t enabledMask =
            (config_.runConstProp      ? (1u<<PW_CONSTPROP) : 0) |
            (config_.runCopyProp       ? (1u<<PW_COPYPROP)  : 0) |
            (config_.runCSE            ? (1u<<PW_CSE)       : 0) |
            (config_.runStrengthReduce ? (1u<<PW_STRENGTH)  : 0) |
            (config_.runDCE            ? (1u<<PW_DCE)        : 0) |
            (config_.runLICM           ? (1u<<PW_LICM)       : 0);
        uint8_t dirty = enabledMask;
        bool changed = false;

        while (dirty && iteration < maxIter) {
            ++iteration;
            uint8_t nextDirty = 0;
            auto requeue = [&](int p) {
                nextDirty |= (worklist ? kPassConsumers[p] : enabledMask) & enabledMask;
                changed = true;
            };
            std::string changedPasses;

            // Rebuild edges — IRGen may leave stale successor/predecessor lists
            // that break dataflow analyses (liveness, reaching defs).
            cfg.rebuildEdges();
            // Edge churn invalidates anything that depends on the CFG shape.
            // ReachabilityAnalysis declares kAffectedBy = ChangeKind::Cfg ;
            // forgetting this invalidation left the analysis flagging blocks
            // reachable that had lost all their predecessors during
            // rebuildEdges (no instruction jumped to them after Folding/etc.).
            // AvailableExprs then tripped its availIn = intersect(preds.out)
            // assertion at those blocks.
            am_.invalidate(ChangeKind::Cfg);

            CFG_DEBUG_PRINT("Pipeline", "Optimization iteration %d/%d\n",
                           iteration, maxIter);

            // Order: propagation first (create opportunities), elimination last
            // (clean up). config_.runX gating is folded into enabledMask / dirty
            // (a pass's bit is set only if enabled), so `dirty & bit` already
            // implies the pass is on. On change a pass re-queues via requeue().
            if (dirty & (1u<<PW_CONSTPROP)) {
                CFG_PASS_TIME("ConstProp");
                // Ahead of ConstProp, whose operand folding and branch fold below are what
                // a folded strlen feeds: the length decides an inlined constructor's
                // SSO test, and the dead arm's removal leaves the copy size constant for
                // the next round of this.
                if (simplifyLibCalls(cfg, am_.getCallableRegistry(), config_.rodata)) {
                    am_.invalidate(ChangeKind::Instrs);
                    if (pipeTrace) changedPasses += "LibcallSimplify ";
                }
                if (am_.runTransform<ConstantPropagation>(cfg)) {
                    requeue(PW_CONSTPROP); if (pipeTrace) changedPasses += "ConstProp ";
                }
                // Paired with ConstProp rather than given its own worklist slot, because
                // that IS its precondition: a branch only becomes decidable once the
                // compare's operands have been folded to constants. Requeues ConstProp (a
                // dropped edge leaves ONE reaching def where a merge of an inlined body's
                // returns was) and StrengthReduce (that single def can be the constant
                // divisor a `/ 2^n` needs to become a shift).
                if (foldConstantCondBranch(cfg, am_)) {
                    am_.invalidate();       // edges moved: reachability / dominance stale
                    requeue(PW_CONSTPROP);
                    requeue(PW_STRENGTH);
                    if (pipeTrace) changedPasses += "FoldConstBranch ";
                }
                result.passesRun++;
                dumpPassIr(cfg, "Pre::ConstProp");
            }

            if (dirty & (1u<<PW_COPYPROP)) {
                CFG_PASS_TIME("CopyProp");
                if (am_.runTransform<CopyPropagation>(cfg)) {
                    requeue(PW_COPYPROP); if (pipeTrace) changedPasses += "CopyProp ";
                }
                result.passesRun++;
                dumpPassIr(cfg, "Pre::CopyProp");
            }

            if (dirty & (1u<<PW_CSE)) {
                CFG_PASS_TIME("CSE");
                if (am_.runTransform<CommonSubexprElimination>(cfg)) {
                    requeue(PW_CSE); if (pipeTrace) changedPasses += "CSE ";
                }
                result.passesRun++;
                dumpPassIr(cfg, "Pre::CSE");
            }

            if (dirty & (1u<<PW_STRENGTH)) {
                CFG_PASS_TIME("StrengthReduce");
                if (am_.runTransform<StrengthReduction>(cfg)) {
                    requeue(PW_STRENGTH); if (pipeTrace) changedPasses += "StrengthReduce ";
                }
                result.passesRun++;
                dumpPassIr(cfg, "Pre::StrengthReduce");
            }

            if (dirty & (1u<<PW_DCE)) {
                CFG_PASS_TIME("DCE");
                if (am_.runTransform<DeadCodeElimination>(cfg)) {
                    requeue(PW_DCE); if (pipeTrace) changedPasses += "DCE ";
                }
                result.passesRun++;
                dumpPassIr(cfg, "Pre::DCE");
            }

            if (dirty & (1u<<PW_LICM)) {
                CFG_PASS_TIME("LICM");
                if (am_.runTransform<LoopInvariantCodeMotion>(cfg)) {
                    requeue(PW_LICM); if (pipeTrace) changedPasses += "LICM ";
                }
                result.passesRun++;
                dumpPassIr(cfg, "Pre::LICM");
            }

            dirty = nextDirty;
            if (pipeTrace)
                fprintf(stderr, "[Pipeline]   iter %d changed: %s\n",
                        iteration, changedPasses.empty()
                            ? "(converged)" : changedPasses.c_str());
        }

        if (changed) {
            result.hadChanges = true;
        }

        if (pipeTrace)
            fprintf(stderr, "[Pipeline] %s: converged after %d iteration(s) (%zu blocks)\n",
                    cfg.function ? cfg.function->name.c_str() : "?",
                    iteration, cfg.numBlocks());
    }
}

void OptimizationPipeline::lowerHighLevel(CFG& cfg, PipelineResult& result) {
    // DEBUG: dump all instructions per block after Phase 2.5
    if (kDumpPhase25) {
        for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
            auto& block = cfg.blocks[bi];
            auto& instrs = block->irBlock->instructions;
            fprintf(stderr, "[PHASE25] %s: block[%zu] %s (%zu instrs)\n",
                    cfg.function->name.c_str(), bi,
                    blockId(block.get()).c_str(), instrs.size());
            for (size_t i = 0; i < instrs.size(); ++i) {
                fprintf(stderr, "[PHASE25]   [%zu] %s rd=%d rs1=%d\n",
                        i, opToString(instrs[i].op),
                        static_cast<int>(instrs[i].rd.num()), static_cast<int>(instrs[i].rs1.num()));
            }
        }
    }

    // ========================================================================
    // Mandatory Phase 3: Drop Elaboration (RAII cleanup)
    // Must run before CC Lowering to see high-level RETURN instructions.
    // SKIP_DE=1 disables for debugging lifetime issues independently.
    // ========================================================================
    if (cfgDebugActive()) {
        CFG_DEBUG_PRINT("Pipeline",
            "===== pre-DE IR for %s =====\n",
            cfg.function ? cfg.function->name.c_str() : "?");
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            CFG_DEBUG_PRINT("Pipeline", "  block %s:\n", blockId(blk.get()).c_str());
            size_t pp = 0;
            for (auto& instr : blk->irBlock->instructions) {
                std::string args;
                if (instr.callResult != NO_REG) {
                    args = " cres=" + std::to_string((int)instr.callResult.num());
                }
                if (!instr.callArgs.empty()) {
                    args += " args=[";
                    for (size_t ai = 0; ai < instr.callArgs.size(); ++ai) {
                        if (ai) args += ",";
                        args += std::to_string((int)instr.callArgs[ai].num());
                    }
                    args += "]";
                }
                CFG_DEBUG_PRINT("Pipeline",
                    "    [%zu] %s%s\n",
                    pp, renderInstr(instr).c_str(), args.c_str());
                ++pp;
            }
        }
    }
    // Refresh edges + Reachability before DropElaboration runs. The opt
    // loop above did this at the START of each iteration, but : (a) at
    // -O0 the loop is skipped entirely so without this call DE would see
    // edges as IRGen left them (possibly stale -- some blocks lose their
    // last predecessor during IRGen folding without an edge update) and
    // the cached ReachabilityAnalysis would mark genuinely-unreachable
    // blocks as reachable, prompting DE to emit a defensive DROP into
    // dead code. (Verified : test_cfg_de.cpp "DE CFG: Dominance - shared
    // allocation before branch" expected 2 drops at -O2 -- where the
    // pre-iteration rebuild made if.end correctly unreachable -- but
    // emitted 3 at -O0 without this call.) (b) at -O1/-O2 the final
    // opt-loop iteration may have churned edges further after its
    // start-of-iteration rebuild, so a fresh rebuild here is correct
    // there too. Cheap : edge rebuild + analysis re-run on next request.
    cfg.rebuildEdges();
    am_.invalidate(ChangeKind::Cfg);

    if (!kSkipDe) {
        CFG_PASS_TIME("DropElaboration");
        if (am_.runTransform<DropElaboration>(cfg)) {
            result.hadChanges = true;
        }
        result.passesRun++;
    }
    // Every DROP -- drop elaboration's and IRGen's -- becomes a null check and a CALL here, so no
    // later pass, the emitter, the interpreter or a pmod ever sees one.
    {
        CFG_PASS_TIME("ExpandDrops");
        if (expandDropsToCalls(cfg, am_)) result.hadChanges = true;
    }

    // Rebuild edges after Drop Elaboration — DE adds new blocks (drop.var.*,
    // drop.merge.*) and modifies jump targets without updating edge lists.
    // Subsequent passes (TCO, CCLowering, RegAlloc) need accurate edges.
    cfg.rebuildEdges();
    am_.invalidate(ChangeKind::Cfg);

    // ========================================================================
    // Optional Phase 3.5: Tail Call Optimization
    // Runs after Drop Elaboration (DROPs between CALL and RETURN correctly
    // prevent TCO when cleanup is needed). Uses high-level CALL+RETURN pattern.
    // ========================================================================
    if (config_.runTCO) {
        CFG_PASS_TIME("TCO");
        if (am_.runTransform<TailCallOptimization>(cfg)) {
            result.hadChanges = true;
        }
        result.passesRun++;
    }

    // ========================================================================
    // Mandatory Phase 4: Calling Convention Lowering
    //
    // When PHORM_SSA_REGALLOC=1, CCLowering is deferred until after the
    // SSA pipeline runs. Running CC-lowering BEFORE SSA pollutes
    // the IR with physreg-pinned operands that the SSA path doesn't
    // model — phi destruction then can't reconstruct the right colors
    // for the merge, and downstream emitters see colors that don't
    // match where CC-lowering already placed values.
    // ========================================================================
    if (!config_.useSsaRegalloc) {
        // The SSA path makes these calls at the end of its optimizations (Ssa::LargeCopyCalls).
        { CFG_PASS_TIME("LargeCopyCalls");
          if (largeCopiesToCalls(cfg, am_.getCallableRegistry())) {
              result.hadChanges = true;
              am_.invalidate(ChangeKind::Instrs);
          } }
        CFG_PASS_TIME("CCLowering(pre-SSA)");
        if (am_.runTransform<CCLowering>(cfg)) {
            result.hadChanges = true;
        }
        result.passesRun++;
    }

    // ========================================================================
    // Mandatory Phase 4.5: Rebuild CFG edges
    // DropElaboration and CCLowering may modify jump instructions without
    // updating BasicBlock::successors, causing stale edges in the CFG.
    // ========================================================================
    cfg.rebuildEdges();
    am_.invalidate(ChangeKind::Cfg);
}

// Actor code's runtime-length copies call the charging forms, which charge the running actor for
// the length (a 256 KB copy and a 16-byte one are the same instruction to every static cost).
// Plain code keeps the plain ones, which never look for an actor: the choice is the build's.
// Here, ahead of both allocators (the legacy arm runs no SSA pass), after every pass that knows
// a copy by its callee (drop elaboration, borrow inference, the libcall simplifier). Same
// signature and native ABI as the plain form, so a call already lowered keeps its arguments.
static void chargeRuntimeCopies(CFG& cfg, const CallableRegistry& callables) {
    if (!cfg.function || !cfg.function->isActorCode()) return;
    const auto& b = callables.builtins();
    const std::pair<const CallableInfo*, CallableInfo*> charging[] = {
        {b.mem_copy, b.mem_copy_charging}, {b.mem_set, b.mem_set_charging}, {b.mem_move, b.mem_move_charging}};
    for (auto& blk : cfg.blocks) {
        if (!blk->irBlock) continue;
        for (Instruction& in : blk->irBlock->instructions) {
            if (in.op != OpRegistry::CALL) continue;
            for (const auto& [plain, charged] : charging) {
                if (in.callTarget != plain) continue;
                retargetCall(in, charged);
                break;
            }
        }
    }
}

void OptimizationPipeline::allocateRegisters(CFG& cfg, PipelineResult& result) {
    chargeRuntimeCopies(cfg, am_.getCallableRegistry());
    // ========================================================================
    // Mandatory Phase 5: Register Allocation
    // ========================================================================
    // PHORM_VERIFY: the asm pins one value fills. The SSA arm captures inside SsaPipeline,
    // after the SSA opts that merge an `f(x, x)`; the legacy arm runs none.
    if (!config_.useSsaRegalloc) phorm_verify::captureAsmEqualInputs(cfg);
    if (config_.useSsaRegalloc) {
        // SsaPipeline budgets:
        //   k_gpr = 14: 16 physregs - RBP/RSP. No permanent scratch
        //               reservation. PhiDestruction's parallel-copy
        //               sequencer can fall back to a stack slot when
        //               its scratch register is otherwise occupied.
        //   k_xmm = 16: full XMM0-XMM15 allocatable, NO reserved scratch
        //               (matches clang's budget). The two
        //               scratch consumers are scratch-free: JIT-emitter
        //               non-comm-SSE `rd==rs2` uses a `sub rsp` stack bracket;
        //               copy_elim_ssa's cycle-break picks a caller-saved XMM
        //               (mirroring the GPR cycle-break). See buildXmmPhysregMap.
        //
        // No fallback to the legacy allocator on SSA failure. Coloring
        // failure is a BUG to fix, not a graceful degradation —
        // legacy linear-scan is an opt-level / PHORM_SSA_REGALLOC=0
        // *selection* (compile-speed at -O0), not a recovery path.
        // Surfacing failures immediately catches them at their root.
        //
        // We THROW (rather than abort()) so the failure propagates as a
        // hard compile error — the function still does not compile (no
        // masking, unlike "let the colorer spill"), but a test run keeps
        // going and reports every coloring failure in one pass instead
        // of dying at the first. Set PHORM_BREAK_ON_REGALLOC_FAIL=1 to
        // trap into a debugger at the failure point with the stack live.
        // k_gpr tracks the frame-pointer policy: 14 normally, 15 under
        // frame-pointer omission (RBP rejoins the allocatable pool). It MUST
        // equal the colorer's caller-saved-mask size (built from the same
        // buildGprPhysregMap), or live-across-CALL → callee-saved forcing is
        // silently disabled. See allocatableGprCount() / ssa_pipeline.h.
        SsaPipeline ssa(/*k_gpr=*/allocatableGprCount(cfg.function->useRspAddressing),
                        /*k_xmm=*/allocatableXmmCount());
        // Hard-forbid RCX on vregs live across SHL/SHR/SAR/ROL/ROR_RR is
        // an O2-only tightening: it removes the SHA-1-style spill bracket
        // around rotates when the colourer has slack, but the no-fallback
        // policy means an over-tight forbid mask
        // can't graceful-degrade — so -O0/-O1 keep the soft path. We
        // proxy "is O2" off the CSE/LICM enable bits, which are the O2
        // gate in phorm_runtime's PipelineConfig population.
        ssa.setHardForbidShiftRcx(config_.runCSE || config_.runLICM);
        ssa.setRunLoopUnroll(config_.runLoopUnroll);   // O2 unroll gate
        ssa.setRunVectorize(config_.runVectorize);     // O2 loop + SLP vectorizer gate
        ssa.setRunLoopIdiom(config_.runLoopIdiom);     // O2 loop-idiom fill gate
        ssa.setRunLoopRotate(config_.runLoopRotate);
        ssa.setRunLoadCSE(config_.runLoadCSE);         // P5a: O2 load-CSE gate
        ssa.setRunStoreToLoad(config_.runStoreToLoad); // P5c: O2 store->load gate
        ssa.setRunNarrowIv(config_.runNarrowIv);       // O2 narrow-IV recurrence
        ssa.setRunDSE(config_.runDSE);                 // P5b: O2 dead-store gate
        ssa.setRunFpLoadFold(config_.runFpLoadFold);   // O2 FP load-fold gate
        ssa.setRunReassoc(config_.runReassoc);         // O2 reassociation gate
        bool ssaOk;
        { CFG_PASS_TIME("SsaRegalloc");
          ssaOk = ssa.run(cfg, am_); }
        result.passesRun++;

        if (!ssaOk || ssa.coloringFailed()) {
            const char* fnName = cfg.function ? cfg.function->name.c_str() : "?";
            // SAY WHAT WENT WRONG: the allocator
            // hands up a one-line diagnosis -- which value, where, how many
            // registers existed, how many live values held them, which were
            // forbidden and BY NAME, and whether that is genuine pressure or a
            // colourer defect -- so the failure explains itself with no rebuild.
            const std::string& why = ssa.coloringFailureSummary();
            std::string msg =
                std::string("register allocation failed for function '") + fnName + "'";
            if (!ssa.coloringFailed())
                msg += ": the SSA pipeline reported failure before register colouring";
            else if (!why.empty())
                msg += ": " + why;
            else
                msg += ": no register assignment exists for at least one value "
                       "(no further detail was captured)";
            msg += ". Every value must end up in a register or a stack slot, so "
                   "reaching here means more values were left live than there are "
                   "registers to hold them: a compiler defect, not a limit of the "
                   "program being compiled. Re-run with PHORM_CFG_DEBUG=1 for the "
                   "per-value colouring trace.";
            std::fprintf(stderr, "[regalloc] %s\n", msg.c_str());
            std::fflush(stderr);
            if (kBreakOnRegallocFail) {
#if defined(_MSC_VER)
                __debugbreak();
#endif
            }
            throw std::runtime_error(msg);
        }

        // SsaPipeline handles its own frame finalization (locals +
        // spill/save area + shadow + outgoing-args, prologue
        // instruction patching) in its step 10.
        result.hadChanges = true;

        // Now lower the calling convention on the post-SSA,
        // post-allocation IR. CC-lowering
        // runs AFTER allocation when the SSA path is enabled,
        // because the SSA pipeline assumes pre-CC virtuals
        // throughout.
        cfg.rebuildEdges();
        am_.invalidate(ChangeKind::Cfg);
        { CFG_PASS_TIME("CCLowering(post-SSA)");
          if (am_.runTransform<CCLowering>(cfg)) {
              result.hadChanges = true;
          } }
        result.passesRun++;
        cfg.rebuildEdges();
        am_.invalidate(ChangeKind::Cfg);
    } else {
        CFG_PASS_TIME("LegacyRegAlloc");
        if (am_.runTransform<RegisterAllocator>(cfg)) {
            result.hadChanges = true;
        }
        result.passesRun++;
    }
}

void OptimizationPipeline::machinePasses(CFG& cfg, PipelineResult& result) {
    // ========================================================================
    // Mandatory Phase 6: Copy Elimination
    //
    // One pass for both allocators: it sequentializes every parallel-copy
    // group (CC-lowering and #asm marshals, and on the SSA path CSSA isolation
    // and SSA destruction) and drops self-copies. Group members are
    // classified by provenance, not destination register, the hazard
    // CopyEliminationSsa::isParallelCopy records. With no live-out sets here the cycle-break scratch comes from
    // the caller-saved list R10 first, which on the linear-scan path is its
    // reserved scratch.
    // ========================================================================
    {
        CFG_PASS_TIME("CopyElimSsa");
        if (am_.runTransform<CopyEliminationSsa>(cfg)) {
            result.hadChanges = true;
        }
    }
    result.passesRun++;
    dumpPassIr(cfg, "Post::CopyElimSsa");

    // ========================================================================
    // Optional Phase 7: Peephole Optimization
    // ========================================================================
    if (config_.runPeepholeOptimization) {
        CFG_PASS_TIME("Peephole");
        if (am_.runTransform<PeepholeOptimizer>(cfg)) {
            result.hadChanges = true;
        }
        result.passesRun++;
        dumpPassIr(cfg, "Post::Peephole");
    }

    // ========================================================================
    // CFGSimplify (machine-level). Iterate
    // the structural simplifications to a FIXPOINT: hoist-identical-edge-copies +
    // merge-block-into-predecessor (the fusing of split single-entry straight
    // lines like rangefor.advance+rangefor.latch) +
    // tail-merge identical blocks + fold empty `jmp` trampolines. Runs post-
    // copy-elim / pre-BlockLayout, where blocks are lowered machine code with
    // explicit terminators (so merges are trivially sound). Off-switch
    // PHORM_NO_CFG_SIMPLIFY runs a single round.
    // ========================================================================
    // Unreachable-block removal is the one part of CfgSimplify output depends on (see
    // removeUnreachable), so where CfgSimplify does not run it runs alone. Not ahead of
    // CfgSimplify where it does: its first round reads predecessor sets an unreachable
    // block is still in, and removing those first would change O1 / O2 code.
    if (!passRunsAt(PassId::CfgSimplifyMachine, cfg.optLevel)) {
      { CFG_PASS_TIME("RemoveUnreachable");
        if (removeUnreachable(cfg)) {
            am_.invalidate();
            result.hadChanges = true;
        } }
      result.passesRun++;
    }

    if (passRunsAt(PassId::CfgSimplifyMachine, cfg.optLevel)) {
      { CFG_PASS_TIME("CfgSimplify");
        if (simplifyCfgMachine(cfg, am_)) {
            am_.invalidate();
            result.hadChanges = true;
        } }
      result.passesRun++;
    }
    dumpPassIr(cfg, "Post::CfgSimplify");

    // Drop adjacent redundant spill reloads left by BeladySpill. Pure
    // local rewrite (no analysis), so no invalidate needed; before FrameFinalize
    // while the slot form is still present.
    if (passRunsAt(PassId::SlotReloadFold, cfg.optLevel)) {
      { CFG_PASS_TIME("SlotReloadFold");
        // Across a block first: it subsumes most adjacent pairs and turns the rest of a
        // block's repeat reloads into copies the passes below and peephole then see.
        if (forwardSpillSlotValues(cfg)) result.hadChanges = true;
        if (dropRedundantSlotReloads(cfg)) result.hadChanges = true;
        // Same slot form, same stage: a reload overwritten by a later reload
        // before any read. Only visible now that coloring has mapped the two
        // vregs onto one physical register.
        if (dropDeadSlotReloads(cfg)) result.hadChanges = true; }
      result.passesRun++;
      dumpPassIr(cfg, "Post::SlotReloadFold");
    }

    // Cross-class bit-cast fold (union bit-cast half). Same slot-form
    // requirement as SlotReloadFold ; runs before FrameFinalize so both
    // instructions are still slot-form and can be matched by slot id.
    if (passRunsAt(PassId::SlotBitCastFold, cfg.optLevel)) {
      { CFG_PASS_TIME("SlotBitCastFold");
        if (foldCrossClassSlotMoves(cfg)) result.hadChanges = true; }
      result.passesRun++;
      dumpPassIr(cfg, "Post::SlotBitCastFold");
    }

    // Fuse a spill-slot read-modify-write into one memory-destination ALU op.
    // Same slot-form window as the two folds above, and AFTER them so the
    // reload-dropping passes have already removed the pairs that would
    // otherwise sit between a load and its store.
    // Fuse a spill-slot read-modify-write into one memory-destination ALU op,
    // then fold the remaining read-only slot loads into their consumers. RMW
    // FIRST: its triple is the more profitable match (it removes a load AND a
    // store), and folding the load away first would destroy the triple.
    if (passRunsAt(PassId::SlotRmwFuse, cfg.optLevel)) {
      { CFG_PASS_TIME("SlotRmwFuse");
        if (fuseSlotRmw(cfg)) result.hadChanges = true;
        // Re-run the dead-reload sweep AFTER the fuse. The fuse consumes one load
        // of a slot and leaves the value only in memory, which can strand a SECOND
        // reload of that same slot -- the sweep above ran too early to see it.
        if (dropDeadSlotReloads(cfg)) result.hadChanges = true;
        // Whatever the RMW fuse did not claim is a read-only slot load; fold it
        // into its consumer. Runs inside the same slot-form window, and after
        // the dead-reload sweep so it
        // never folds a load that was about to be deleted outright.
        if (foldSlotLoadIntoAlu(cfg)) result.hadChanges = true; }
      result.passesRun++;
      dumpPassIr(cfg, "Post::SlotRmwFuse");
    }

    // ========================================================================
    // Final phase: FrameFinalize (validation-only)
    // ========================================================================
    // Resolves every slot-form instruction to concrete `[base+disp]`
    // addressing before lowering / interpretation (per-kind slot resolution
    // plus the prologue/epilogue patch).
    { CFG_PASS_TIME("FrameFinalize");
      if (FrameFinalize::run(cfg)) {
          result.hadChanges = true;
      } }
    result.passesRun++;
    dumpPassIr(cfg, "Post::FrameFinalize");

    // Fold concrete frame-array leas into their consuming
    // mem ops, now that FrameFinalize has resolved the slot to [RSP+disp].
    // (Pre-FrameFinalize the base is a symbolic slot-form lea, so this
    // can't run earlier.) Local rewrite, no analysis → no invalidate needed.
    if (passRunsAt(PassId::LeaBaseFold, cfg.optLevel)) {
      { CFG_PASS_TIME("LeaBaseFold");
        if (foldLeaBaseIntoMem(cfg)) result.hadChanges = true; }
      result.passesRun++;
      dumpPassIr(cfg, "Post::LeaBaseFold");
    }

    // Tail-call lowering (TCO). Consumes FLAG_TAIL_CALL (marked early
    // by TailCallOptimization): rewrites `CALL;<ext>;<epilogue>;X86_RET` into
    // `<epilogue>;TAIL_JMP @callee`, so the callee reuses this frame and returns
    // to OUR caller (O(1) stack). Runs post-FrameFinalize (epilogue ops final)
    // and pre-BlockLayout (the TAIL_JMP block lays out as a no-successor
    // terminator, like a return). The X86_RET -> TAIL_JMP rewrite changes no edge
    // (neither has a successor), but folding a shared return-only exit block into a
    // `CALL ; jmp exit` predecessor does, so the invalidation is structural.
    // Gated on PHORM_TCO.
    { CFG_PASS_TIME("TailCallLower");
      if (lowerTailCalls(cfg)) {
          am_.invalidate(ChangeKind::Cfg);
          result.hadChanges = true;
      } }
    result.passesRun++;
    dumpPassIr(cfg, "Post::TailCallLower");

    // Ymm finalize: after the last pass that adds a register copy or an exit
    // (TailCallLower's jump), before the block-cloning passes copy it.
    { CFG_PASS_TIME("YmmFinalize");
      if (passRunsAt(PassId::VexScalarEverywhere, cfg.optLevel) && vexScalarEverywhere(cfg)) {
          am_.invalidate(ChangeKind::Instrs);
          result.hadChanges = true;
      }
      if (finalizeYmmFunction(cfg) || evexRegisterCopies(cfg)) {
          am_.invalidate(ChangeKind::Instrs);
          result.hadChanges = true;
      }
      // The VEX int->fp converts both made merge from their destination: define it.
      if (zeroMergeDestinations(cfg)) {
          am_.invalidate(ChangeKind::Instrs);
          result.hadChanges = true;
      } }
    result.passesRun++;
    dumpPassIr(cfg, "Post::YmmFinalize");

    // Loop tail duplication. Innermost loops with a body-merge tail
    // (an if-else converging at the (advance, latch) chain) pay a forward
    // `jmp tail` on the arm BlockLayout can't make a fall-through. Cloning
    // the tail into one arm's path eliminates that jmp. Runs immediately
    // before BlockLayout so the new clones participate in the layout
    // strategy -- greedy/ext-TSP form the contiguous (arm, clone-chain)
    // chains naturally now that each arm is the sole pred of its tail.
    //
    // Pure CFG/instruction mutation : PHIs are gone (post-phi-destruct),
    // all regs are physregs (post-coloring), frame slots resolved
    // (post-FrameFinalize). Cloning is verbatim memcpy of the chain's
    // instruction vectors + terminator retargeting. Off-switch :
    // PHORM_NO_LOOP_TAIL_DUP.
    if (passRunsAt(PassId::LoopTailDup, cfg.optLevel)) {
      { CFG_PASS_TIME("LoopTailDup");
        size_t n = duplicateLoopTails(cfg, am_);
        if (n) {
            am_.invalidate(ChangeKind::Cfg);
            result.hadChanges = true;
        } }
      result.passesRun++;
      dumpPassIr(cfg, "Post::LoopTailDup");
    }

    // FSM dispatch threading, beside LoopTailDup and here for the same reason:
    // the state is a physreg holding a literal constant, so cloning needs no
    // rename and cannot perturb decisions the colorer already made.
    // PHORM_FSM_THREAD, default ON. CFG-STRUCTURE change: it mints blocks and
    // retargets edges, so the analyses must be invalidated exactly as
    // LoopTailDup above does -- BlockLayout runs next and reads Loop/Dominance.
    if (passRunsAt(PassId::FsmThread, cfg.optLevel)) {
      { CFG_PASS_TIME("FsmThread");
        size_t n = threadFsmDispatch(cfg, am_);
        if (n) {
            am_.invalidate(ChangeKind::Cfg);
            result.hadChanges = true;
        } }
      result.passesRun++;
    }
    dumpPassIr(cfg, "Post::FsmThread");

    // Basic-block layout (code placement). Permutes Function::blocks (the
    // emission order) to control fall-through / I-cache locality. Runs last —
    // after frame slots are bound, before the soundness check — because it's a
    // pure reorder and the emitter re-derives fall-through. Gated by
    // PHORM_BB_LAYOUT (off by default).
    if (passRunsAt(PassId::BlockLayout, cfg.optLevel)) {
      { CFG_PASS_TIME("BlockLayout");
        if (BlockLayout::run(cfg, am_)) {
            result.hadChanges = true;
        } }
      result.passesRun++;
    }
    dumpPassIr(cfg, "Post::BlockLayout");
}

// The register-to-register moves the function ships (a self-move is elided by the emitter and not
// counted), per block with its frequency, and their sum weighted by it: the cost the allocator's
// copy weights stand for, read off the stream the emitter receives. A static count of the listing
// cannot tell a move on a cold path from one on a loop's back edge. Under PHORM_CFG_DEBUG, tag
// MoveCost.
static void reportMoveCost(const CFG& cfg) {
    if (!cfgDebugTagActive("MoveCost")) return;
    // Each block also by its emission index, as the listing names it (`label.bN`).
    std::map<const BasicBlock*, size_t> emitted;
    if (cfg.function)
        for (size_t bi = 0; bi < cfg.function->blocks.size(); ++bi) emitted[cfg.function->blocks[bi].get()] = bi;
    size_t moves = 0;
    uint64_t weighted = 0;
    for (const auto& blk : cfg.blocks) {
        if (!blk || !blk->reachable || !blk->irBlock) continue;
        size_t here = 0;
        for (const Instruction& in : blk->irBlock->instructions)
            if (isRegToRegMove(in.op) && in.rd != in.rs1) ++here;
        // Every block, moves or none: its frequency weights another build's listing of it too.
        const uint64_t f = BlockFrequencyAnalysis::freq(blk.get());
        moves += here;
        weighted += f * here;
        const auto at = emitted.find(blk->irBlock);
        const std::string listed = at == emitted.end() ? std::string("unplaced")
                                                         : std::string(blk->irBlock->label.c_str()) + ".b" + std::to_string(at->second);
        CFG_DEBUG_PRINT("MoveCost", "  %s (%s): %zu at %llu\n", blockId(blk.get()).c_str(), listed.c_str(), here,
                        static_cast<unsigned long long>(f));
    }
    CFG_DEBUG_PRINT("MoveCost", "%s: moves %zu weighted %llu (entry = %llu)\n",
                    cfg.function ? cfg.function->name.c_str() : "?", moves,
                    static_cast<unsigned long long>(weighted),
                    static_cast<unsigned long long>(BlockFrequencyAnalysis::kEntryFreq));
}

void OptimizationPipeline::finishFinalIr(CFG& cfg, PipelineResult& result) {
    // Dependency-breaking scalar-FP copies (runs last, after every pass that
    // pattern-matches MOVSD_RR/MOVSS_RR — remat / peephole / cSSA / coalescer
    // bias / reg-alloc reconstruction — so none is disturbed).
    //
    // A scalar reg-reg `movsd xmm,xmm` / `movss xmm,xmm` writes only the low
    // 64/32 bits and MERGES the destination's upper lanes, so the CPU treats
    // it as a read-modify-write — a FALSE dependency on the destination's
    // previous value. When the allocator lands such a copy on a value that is
    // also a loop accumulator (e.g. the hoisted multiplicand `a` in
    // `C[..] = C[..] + a*B[..]`, copied into the same xmm that holds the prior
    // iteration's result), every iteration serializes on the mul->add latency
    // chain instead of running at throughput (~4x on matmul
    // interchange/tiled). The fix, exactly as
    // clang/gcc do: lower scalar FP reg-reg copies to the full-width
    // `movapd`/`movaps`, which write the whole register and break the
    // dependency. Upper lanes are don't-care in Phorm's scalar FP model, so
    // this is value-safe. Done in the shared pipeline (not a per-backend emit
    // step) so the interpreter, the self-emitter, and the
    // code dump (dump-code) all observe one identical instruction
    // stream. A self-move (rd==rs1) is left alone so the self-emitter's
    // MOV_COALESCE path still elides it; only a real copy (rd!=rs1) is widened.
    if (passRunsAt(PassId::BreakFpCopyDeps, cfg.optLevel)) {
      { CFG_PASS_TIME("BreakFpCopyDeps");
        for (auto& blk : cfg.blocks) {
            if (!blk || !blk->irBlock) continue;
            for (Instruction& in : blk->irBlock->instructions) {
                if (in.rd == in.rs1) continue;
                if (in.op == Op::MOVSD_RR)      { in.op = Op::MOVAPD_RR; result.hadChanges = true; }
                else if (in.op == Op::MOVSS_RR) { in.op = Op::MOVAPS_RR; result.hadChanges = true; }
            }
        } }
      result.passesRun++;
    }

    // Dependency-breaking zero idiom before scalar converts / sqrt / round
    // (same family as BreakFpCopyDeps; runs alongside it, post-everything). The
    // hasUndefUpperMerge family writes only the low lane and MERGES the
    // destination's upper bits, so the destination carries a false dependency on
    // its prior value even though nothing reads it — exactly the hazard that
    // serializes a loop when the allocator lands the dest on a long chain
    // (cvtsi2sd's dest coalesced onto the reduction
    // accumulator). clang/gcc prefix a rename-eliminated `xorps dst,dst`; we do
    // the same. The int->fp converts (isIntToFpConvert) read a GPR so the dest
    // is never the merge source -> always break; the fp-sourced members break
    // only when dst != src (dst==src reuses the real value and zeroing would
    // clobber it). The op classification lives in inphorm (hasUndefUpperMerge /
    // isIntToFpConvert) so it stays in one place, and it covers the
    // CVTSI2*_R32_RR (32-bit-source) forms. xorps (not xorpd/pxor) suffices: a 128-bit zero is type-neutral
    // and has the shortest encoding (no prefix).
    //
    // This is BLANKET (always insert), not clearance-gated selective like LLVM's
    // BreakFalseDeps: the break is worth 1.3-4.7x on real convert loops and is
    // neutral when redundant, because the zeroing idiom is rename-eliminated at
    // execute. The only regime where a redundant xorps loses (1.44x) is a
    // front-end / issue-width-bound loop, which is pathological for convert
    // kernels (they are FP-port bound). Register diversity alone does NOT
    // substitute: the false dep is per-reg and cross-iteration.
    if (passRunsAt(PassId::BreakConvertDeps, cfg.optLevel)) {
      { CFG_PASS_TIME("BreakConvertDeps");
        for (auto& blk : cfg.blocks) {
            if (!blk || !blk->irBlock) continue;
            auto& instrs = blk->irBlock->instructions;
            InstrVec out;
            out.reserve(instrs.size());
            for (Instruction& in : instrs) {
                // A VEX twin (YmmFinalize's) is born with a defined merge source and no false
                // dependency (vexMerge, zeroMergeDestinations, at every level): only the legacy
                // forms are left here.
                if (hasUndefUpperMerge(in.op) && !isVexUpperMerge(in.op) &&
                    (isIntToFpConvert(in.op) || in.rd != in.rs1)) {
                    out.push_back(Instr::xorps_rr(in.rd, in.rd));
                    result.hadChanges = true;
                }
                out.push_back(in);
            }
            instrs = std::move(out);
        } }
      result.passesRun++;
    }

    dumpPassIr(cfg, "Post::BreakConvertDeps");
    // The passes after peephole delete by NOP-ing in place (CSE / LoadCSE renames, CFG
    // simplification); peephole's own sweep does not see them. The interpreter dispatches
    // every one (27% of a plain run's executed instructions), so they go here, once.
    { CFG_PASS_TIME("EraseNops");
      for (auto& blk : cfg.blocks)
          if (blk && blk->irBlock) eraseNops(blk->irBlock->instructions); }
    result.passesRun++;
    reportMoveCost(cfg);
    // Final-IR soundness checks (shared with the module-loader's import-time
    // verification so cached .pmod code is covered too).
    { CFG_PASS_TIME("VerifyFinalIr");
      phorm_verify::checkFinalIr(cfg, config_.useSsaRegalloc); }

    // EmitRewrite runs in jit_compiler.cpp (just before emit_prepare), not here:
    // every substitution it performs
    // is about machine-code encoding (XOR-self for MOV-0, DEC/INC for
    // SUB/ADD 1, rel8 Jccs, DROP-into-test/je/call/...). None of those
    // matter at the interpreter level (XOR_RR vs MOV_RI 0 yields the
    // same register value ; FLAG_JCC_SHORT is invisible to dispatch).
    // Running it here would mutate the interpreter's IR and bake
    // JIT-encoding decisions into pmod caches that should stay
    // canonical.

    // Final-IR trace: PHORM_DUMP_FINAL=<fnname> dumps the post-pipeline IR for
    // one function (op + operands), to observe the form the
    // emitter consumes — e.g. whether a frame-array base is a concrete
    // [RSP+disp] lea or still a symbolic slot-form lea at end of pipeline.
    // SUBSTRING MATCH, like every other function filter in the pipeline
    // (cfgDebugFnMatches). An exact compare cannot name a generic instantiation
    // without spelling `exercise_oset@Array<int>` in full, angle brackets and all,
    // through a shell -- and a filter that silently dumps NOTHING when the name is a
    // character off is the shape that gets read as "the pass never ran".
    static const std::string dumpFinalFlag = kDumpFinal.asStr();
    if (const std::string& d = dumpFinalFlag;
        !d.empty() && cfg.function &&
        std::string(cfg.function->name.c_str()).find(d) != std::string::npos) {
        std::fprintf(stderr, "==== final IR: %s ====\n", cfg.function->name.c_str());
        // renderInstr can only print `targetBlock->label` (a BasicBlock has no id), and
        // inlining gives one function many blocks called `if.then`. Resolve targets to
        // the id the header prints; only here are both halves in hand.
        std::unordered_map<const BasicBlock*, std::string> blockIds;
        for (auto& b : cfg.blocks)
            if (b->irBlock) blockIds.emplace(b->irBlock, blockId(b.get()));
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            std::fprintf(stderr, "  %s:\n", blockId(blk.get()).c_str());
            for (int i = 0; i < static_cast<int>(blk->irBlock->instructions.size()); ++i) {
                // renderInstr FIRST, raw fields after. The rendering is what makes an
                // address readable as an address; the raw operands stay because this
                // dump exists to show the form the EMITTER consumes; operandText names
                // a slot as a slot, so it cannot pass for a concrete displacement.
                Instruction& in = blk->irBlock->instructions[i];
                std::string tgt;
                if (in.targetBlock && isJumpOp(in.op)) {
                    auto it = blockIds.find(in.targetBlock);
                    tgt = " => " + (it == blockIds.end() ? std::string("<not-in-cfg>")
                                                         : it->second);
                }
                std::fprintf(stderr, "    [%d] %-40s |%s rd=%d rs1=%d rs2=%d %s\n",
                    i, renderInstr(in).c_str(), tgt.c_str(),
                    (int)in.rd.num(), (int)in.rs1.num(), (int)in.rs2.num(),
                    operandText(in).c_str());
            }
        }
    }
}

// ============================================================================
// Convenience Functions
// ============================================================================

PipelineResult runPipeline(CallableRegistry& callables, CFG& cfg) {
    OptimizationPipeline pipeline(callables);
    return pipeline.run(cfg);
}

// Compute Function::clobberMask (see ir_core.h). Requires a POST-REGALLOC body:
// rd/rs are physical by then, so the union of defs is a physreg set. A function can only
// clobber the ABI's caller-saved registers from its caller's view (x64::kCallerSavedRegs):
// everything else is restored by its own epilogue.
//
// Every unresolvable call contributes the full caller-saved set, so the result is always a
// sound over-approximation. Over-approximating costs a missed optimization; under-
// approximating is a silent wrong-value miscompile, so every uncertain path widens.
//
// `depth` bounds the transitive walk and breaks recursive cycles conservatively. A depth
// bound rather than a visited-set fixpoint on purpose: the bound is a property of the
// callgraph shape, so it yields the same masks in a serial and a parallel run.
void computeClobberMasks(Function& fn, CallableRegistry& callables, int depth) {
    (void)callables;   // callees resolve through Instruction::callTarget, not the registry
    if (fn.clobberMaskComputed) return;

    compileTrace("[clobber] enter fn='%s' fn=%p blocks=%zu pipelined=%d depth=%d",
                 fn.name.c_str(), (void*)&fn, fn.blocks.size(), (int)fn.isPipelined(), depth);

    // Break cycles BEFORE walking: publish the conservative value, so a mutually recursive
    // callee that reaches this function again reads "clobbers everything" and returns
    // instead of recursing forever. The final value overwrites it at the end.
    fn.clobberMask = x64::kCallerSavedRegs;
    fn.clobberMaskComputed = true;
    if (depth <= 0) return;

    // A body we cannot SEE is not a body that clobbers NOTHING.
    //
    // The mask is derived by walking `fn.blocks`. An imported module function whose IR has
    // not been materialized yet (the lazy-IR path -- see g_materializeImportedFn) has an
    // EMPTY blocks vector, so this walk finds no defs and the intersection at the bottom
    // publishes 0x0000: "preserves every caller-saved register", the strongest possible
    // claim drawn from the weakest possible evidence. Callers then hold live values in
    // volatiles across a call that really does clobber them, and nothing downstream can
    // detect it -- the colourer, the static verifier, and the spill stage all trust the
    // mask, so they agree with each other while all being wrong together.
    //
    // The conservative mask is already staged above as the cycle break, so bail out before
    // the final overwrite and leave that in place.
    size_t nInstrs = 0;
    for (const auto& blk : fn.blocks)
        if (blk) nInstrs += blk->instructions.size();
    if (nInstrs == 0) {
        compileTrace("[clobber] no-body fn='%s' blocks=%zu -- keeping the conservative mask",
                     fn.name.c_str(), fn.blocks.size());
        return;
    }

    PhysRegSet written;
    for (const auto& blk : fn.blocks) {
        if (!blk) continue;
        for (const auto& in : blk->instructions) {
            // Every physreg this instruction writes: rd / XMM def when physical, the
            // table's implicit defs, and an ASM_BLOCK's outputs+clobbers; for a CALL, its
            // site clobbers in place of the table's (the callee's mask when it has one),
            // which is what this function's own allocation assumed the call destroys and
            // what the lowering checker holds the call's emitted code to. ORing the table's
            // full set as well made every function that calls publish the worst case.
            written |= InstrAccess::siteWrittenPhysRegs(in, fn);

            // A TAIL_JMP transfers control INTO another function that then returns straight
            // to OUR caller, so from that caller's view calling us executes us AND the tail
            // callee: its clobbers are ours. It is deliberately not a `full clobber call`
            // in the opcode table -- it is a terminator, so nothing is live across it and
            // the across-call liveness must NOT treat it as a clobber point -- but the
            // function-summary mask computed here is a different question and must count it.
            //
            // Missing this is not a lost optimization but a wrong-code bug in the maximal
            // direction: a forwarding thunk whose entire body is
            //     sub rsp,40 / ALLOC_LOCALS / add rsp,40 / jmp callee
            // has no CALL at all, so the walk found no clobbers and published gpr=0x0000 --
            // "preserves EVERY caller-saved register". Callers then kept live values in
            // volatiles across it.
            if (in.op != OpRegistry::TAIL_JMP) continue;

            // Only a tail callee with a published mask (clobberMaskCallee: a linked Phorm
            // FUNCTION in this pipeline's drive list) refines; anything else, and a jump to
            // this function itself, is the ABI worst case. Never compute the callee's mask
            // from here: under the parallel backend another worker may still be building
            // its body. Only the mask its own pipeline published is read.
            const Function* callee = InstrAccess::clobberMaskCallee(in.callTarget);
            written |= (callee && callee != &fn) ? callee->clobberMask : x64::kCallerSavedRegs;
        }
    }

    // A call to this function may go through the dispatch table, which loads its target into
    // a scratch register at the call site: decided at emit time, after every caller was
    // allocated, so the mask counts it whichever way the call goes.
    written.add(InstrAccess::kCallDispatchScratch);

    // Intersect with caller-saved: a callee-saved register the body writes is restored by
    // the epilogue, so it is not clobbered from the caller's view.
    // Publish the masks BEFORE the flag: a reader that sees `computed` must already see
    // the values, or it would consume a half-written (too narrow) mask, which is a silent
    // wrong-value miscompile rather than a missed optimization.
    fn.clobberMask = written & x64::kCallerSavedRegs;
    fn.clobberMaskComputed = true;
    compileTrace("[clobber] publish fn='%s' gpr=0x%04x xmm=0x%04x", fn.name.c_str(),
                 fn.clobberMask.fileMask(RegCls::Gpr), fn.clobberMask.fileMask(RegCls::Vec));

    // Publish audit. A mask of 0x0000 asserts "this call preserves EVERY caller-saved
    // register", which is the strongest claim the analysis can make and is almost never
    // true of a function that does work -- it cannot even return a value without defining
    // RAX. Print the evidence behind such a claim so a false one is attributable to the
    // walk that produced it rather than inferred later from a crash.
    //
    // ONLY the impossible claim is printed: reporting every published mask would
    // bury the few that matter in the test-result stream.
    //
    // The expected steady-state hits are the `atomic_fence_*` helpers, whose whole body is
    // an `#asm` fence: a fence writes no GPR and the function returns void, so 0x0000 is
    // CORRECT there. They stay reported rather than whitelisted, because an `#asm` block
    // that clobbers a register without declaring it produces exactly this signature, and
    // that is a miscompile waiting to happen.
    if (phorm_verify::enabled() && fn.clobberMask.fileMask(RegCls::Gpr) == 0) {
        fprintf(stderr, "[CLOBBER-PUB] fn='%s' blocks=%zu instrs=%zu gpr=0x%04x xmm=0x%04x"
                        "  <-- CLAIMS NOTHING CLOBBERED\n",
                fn.name.c_str(), fn.blocks.size(), nInstrs,
                fn.clobberMask.fileMask(RegCls::Gpr), fn.clobberMask.fileMask(RegCls::Vec));
        {
            // Dump the body behind an impossible claim. renderInstr, not op=%d -- the
            // opcode number alone cannot distinguish a real leaf from an unlowered stub.
            for (const auto& blk : fn.blocks) {
                if (!blk) continue;
                for (const auto& in : blk->instructions)
                    fprintf(stderr, "[CLOBBER-PUB]     %s\n", renderInstr(in).c_str());
            }
        }
    }
}

std::vector<Function*> directCallees(const Function& fn) {
    std::vector<Function*> out;
    for (const auto& blk : fn.blocks) {
        if (!blk) continue;
        for (const auto& in : blk->instructions) {
            // TAIL_JMP too: its target's mask feeds this function's summary mask (see the
            // note in computeClobberMasks), so it has to be driven to completion alongside
            // the ordinary callees or the summary silently widens to the conservative set.
            if ((in.op != OpRegistry::CALL && in.op != OpRegistry::TAIL_JMP) ||
                !in.callTarget) continue;
            Function* c = linkedFunction(in.callTarget);
            if (!c || c == &fn) continue;
            if (std::find(out.begin(), out.end(), c) == out.end()) out.push_back(c);
        }
    }
    return out;
}

std::vector<Function*> dropImpliedCallees(const Function& fn, TypeRegistry& types) {
    std::vector<Function*> out;
    forEachDropImpliedCallee(fn, types, [&](const CallableInfo* ci) {
        Function* c = linkedFunction(ci);
        if (c && c != &fn && std::find(out.begin(), out.end(), c) == out.end()) out.push_back(c);
    });
    return out;
}

void forEachDropImpliedCallee(const Function& fn, TypeRegistry& types,
                              const std::function<void(const CallableInfo*)>& visit) {
    // A pipelined body has no drops left: expandDropsToCalls made each a CALL (to what its own
    // compile chose, a charging version included) and consumed the templates. Its slot markers
    // would name the plain destructors instead.
    if (fn.isPipelined()) return;
    // The callable a drop or a spliced template's call reaches: what fn.dropCallees names for it (actor
    // code's charging version), else itself -- as expandDropsToCalls resolves both.
    auto mapped = [&](const CallableInfo* ci) -> const CallableInfo* {
        const auto m = fn.dropCallees.find(ci);
        return m != fn.dropCallees.end() ? m->second : ci;
    };
    // The destructor a DROP of `t` calls, as expandDropsToCalls resolves it.
    auto addDestructorOf = [&](TypeInfo::ConstPointer t) {
        t = t ? types.canonical(t) : nullptr;
        if (!t) return;
        if (t->isConst() && t->base) t = t->base;
        if (t->destructor_) visit(mapped(t->destructor_));
    };
    // Everything drop elaboration tracks (collectAllocationsWithScope), and DROPs already here.
    for (const auto& owned : fn.ownedParams) addDestructorOf(owned.second);
    for (const auto& blk : fn.blocks) {
        if (!blk) continue;
        for (const auto& in : blk->instructions) {
            if (TypeInfo::ConstPointer t = InstrAccess::stackAllocType(in)) {
                if (types.needsCleanup(t)) addDestructorOf(t);
            } else if (TypeInfo::ConstPointer r = droppedCallResultType(in, types)) {
                addDestructorOf(r);
            } else if (in.op == OpRegistry::DROP) {
                addDestructorOf(in.callReturnType);
            }
        }
    }
    // A spliced drop template brings its own calls and drops into this body.
    for (const auto& [dtor, tpl] : fn.dropTemplates) {
        for (const auto& blk : tpl.blocks) {
            if (!blk) continue;
            for (const auto& in : blk->instructions) {
                if ((in.op == OpRegistry::CALL || in.op == OpRegistry::TAIL_JMP) && in.callTarget)
                    visit(mapped(in.callTarget));
                else if (in.op == OpRegistry::DROP)
                    addDestructorOf(in.callReturnType);
            }
        }
    }
}

// Functions whose backend job is executing ON THIS THREAD, innermost last.
//
// The self-deadlock DETECTOR, and it has to be the running-job stack rather than anything
// derived from the callgraph. runOrAwaitJobFor CAS-claims the job and runs it inline when
// unclaimed; when the CAS FAILS it waits on the job's `done` latch. If the job is already
// claimed by THIS thread -- we are inside its run() and re-entered for the same key -- the
// CAS fails and we wait on a latch only our own blocked frame can set. Self-deadlock, one
// thread, and exactly the case the callgraph ordering is supposed to make unreachable: the
// drive lists exclude each function's own component, so a re-entry means the ordering and
// the bodies disagree.
static thread_local std::vector<const Function*> t_runningJobs;


// Make every mask this function's allocation may consult available BEFORE it is allocated,
// by DRIVING each such callee's keyed backend job to completion rather than hoping the
// scheduler already ran it. Same claim protocol the spec-store serve uses: CAS-claim and run
// it here if unclaimed. The callee's OWN thread computes and publishes its mask at the end of
// its own pipeline; this side only ever reads the published scalars, never the callee's body.
//
// On the callgraph-ordered flood every target has already finished by the time this job is
// queued, so the drive only confirms it. It does real work when the job runs EARLY: a
// spec-store serve that steals a producer before its callees were released.
//
// The list is precomputed and excludes the function's own component, so a wait here is
// always along a DAG edge (waiting inside a component closes a cycle in the wait graph).
// The wait BLOCKS rather than helps: a helped-in job could be a caller of one already on
// this stack, whose drive could then only skip it and allocate against the conservative
// set -- a scheduling-dependent result.
static void driveCalleeMasks(Function& fn, CallableRegistry& callables) {
    (void)callables;
    compileTrace("[clobber] drive.enter fn='%s' fn=%p callees=%zu", fn.name.c_str(),
                 (void*)&fn, fn.sccExternalCallees.size());
    for (Function* c : fn.sccExternalCallees) {
        // A callee already running on THIS thread would wait on a `done` latch only our own
        // blocked frame can set. The list excludes the component and nothing is helped in
        // above a job, so reaching it means the callgraph the flood ordered by is not the
        // one being run -- fail rather than silently allocate against a missing mask.
        if (std::find(t_runningJobs.begin(), t_runningJobs.end(), c) != t_runningJobs.end())
            throw std::runtime_error(std::string("driveCalleeMasks: '") + fn.name.c_str() +
                                     "' drives callee '" + c->name.c_str() +
                                     "', which is already running on this thread");
        auto oc = WorkStealingPool::instance().runOrAwaitJobFor(c->jobKey.value);
        compileTrace("[clobber] drove '%s' -> callee=%p outcome=%d pipelined=%d computed=%d",
                     fn.name.c_str(), (void*)c, (int)oc, (int)c->isPipelined(),
                     (int)c->clobberMaskComputed);
    }
}

PipelineResult runPipeline(CallableRegistry& callables, CFG& cfg, const PipelineConfig& config) {
    OptimizationPipeline pipeline(callables);
    pipeline.setConfig(config);
    // Mark this function's job as running on this thread for the whole pipeline, so a nested
    // drive (ours, or one reached through a callee's inline-run job) never waits on it.
    // ScopeExit so an exception cannot leave a stale entry that blocks later drives.
    struct RunningJobGuard {
        bool active;
        ~RunningJobGuard() { if (active && !t_runningJobs.empty()) t_runningJobs.pop_back(); }
    };
    // Callee masks must exist BEFORE allocation, since that is what consumes them; and a callee's
    // pipelined suspend answer before drop elaboration reads it (calleeMaySuspend).
    const bool drives = backendFloodOrdered() && cfg.function != nullptr;
    if (drives) t_runningJobs.push_back(cfg.function);
    RunningJobGuard popRunning{drives};
    if (drives) driveCalleeMasks(*cfg.function, callables);
    // The driven callees' actor verdicts are final now: a call to an inert charging version goes
    // to the plain function before any pass reads it (its suspend facts, its mask).
    if (drives) retargetInertChargingCalls(*cfg.function, callables);
    // ...and the allocation and the summary below may consult those masks and no others
    // (setMaskCallees). A function the flood did not order is not restricted, and says so
    // explicitly, so an outer pipeline's set never applies to a job run nested here.
    std::vector<const Function*> maskCallees;
    const bool gated = kIpaClobber && cfg.function && cfg.function->callSccId != UINT32_MAX;
    if (gated) {
        maskCallees.assign(cfg.function->sccExternalCallees.begin(),
                           cfg.function->sccExternalCallees.end());
        std::sort(maskCallees.begin(), maskCallees.end());
    }
    struct MaskCalleesGuard {
        const std::vector<const Function*>* prev;
        ~MaskCalleesGuard() { InstrAccess::setMaskCallees(prev); }
    } maskGuard{InstrAccess::setMaskCallees(gated ? &maskCallees : nullptr)};
    // A pass that refuses a function throws, and its message names the pass and the IR, not
    // the function: compiles run in parallel, so no trace says which one it was (a widenLoop
    // refusal on three cacotopos drivers named a block and a vreg of an unknown function).
    // The same error again, its type kept, with the function named; a callee driven from in
    // here names itself first, so the message reads outward.
    auto named = [&](const char* what) {
        return std::string("in the pipeline of ") + (cfg.function ? cfg.function->name.c_str() : "<no function>") +
               ": " + what;
    };
    PipelineResult r;
    try {
        r = pipeline.run(cfg);
    } catch (const std::logic_error& e) {
        throw std::logic_error(named(e.what()));
    } catch (const std::runtime_error& e) {
        throw std::runtime_error(named(e.what()));
    }
    if (cfg.function) finishSuspendFacts(*cfg.function, callables);
    // Gated on the flag so that with the feature OFF no mask is ever written and the
    // serialized pmod bytes stay bit-identical to before this change (the field it reuses
    // was dead and always 0), keeping the determinism gate green.
    if (kIpaClobber && cfg.function) computeClobberMasks(*cfg.function, callables, 8);
    return r;
}

PipelineResult runPipelineOnFunction(CallableRegistry& callables, Function& func) {
    auto cfg = CFG::build(func);
    if (!cfg) {
        PipelineResult result;
        result.errors.push_back("Failed to build CFG");
        return result;
    }
    return runPipeline(callables, *cfg);
}

EscapeInfo runEscapeAnalysis(CallableRegistry& callables, CFG& cfg) {
    AnalysisManager am(callables);
    am.getResult<ReachabilityAnalysis>(cfg);
    return am.getResult<EscapeAnalysis>(cfg);
}

