#include <transphorm/cfg/transforms/ssa_pipeline.h>

#include <inphorm/avx_predicate.h>
#include <inphorm/color_set.h>
#include <inphorm/encode_dispatch.h>   // evexEncodable: a zmm FMA's memory forms
#include <inphorm/encoder_instruction.h>
#include <inphorm/instr_table.h>
#include <inphorm/ir_ops.h>
#include <inphorm/mem_access.h>   // isMemLoad
#include <inphorm/operand_constraints.h>
#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg.h>
#include <inphorm/vreg_lists.h>
#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>

#include <platphorm/actor_runtime.h>  // actorReductionBudget -- the hoist's soundness bound
#include <platphorm/flat_map.h>
#include <platphorm/tls_runtime.h>   // PHORM_PREEMPT_FRAMES: a check's kill test

#include <transphorm/actor_charging.h>   // isChargingName: the ReductionCost trace names a $actor body
#include <transphorm/cfg_pass_timer.h>
#include <transphorm/compile_trace.h>   // compileTrace (PHORM_COMPILE_TRACE)
#include <transphorm/frame_slot.h>       // makeFrameSlot: a moved set-suspend bracket's frame base
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>   // Instruction — readable IR dumps via renderInstr
#include <transphorm/mem_operand.h>   // memBaseReg / memIndexReg of an Instruction
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>  // kOmitFp + SKIP_* + regalloc flags
#include <transphorm/purity_analysis.h>   // localBodyPurity -- gcc's local-pure-const shape
#include <transphorm/sysv_abi.h>          // returnsInRegisterPair: which calls occupy a return pair
#include <transphorm/target_isa.h>        // targetIsa: the vector file's size (allocatableXmmCount)
#include <transphorm/type_registry.h>

#include <transphorm/cfg/analyses/affine_iv.h>   // collectAffineIVs / LoopIV -- IndVars widening (IR structure)
#include <transphorm/cfg/analyses/block_frequency.h>   // yieldSeatsToBound: bindsItsCrossers reads it
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/interference_graph.h>
#include <transphorm/cfg/analyses/interference_query.h>   // phi-align skips an interfering member
#include <transphorm/cfg/analyses/interference_rules.h>   // ifrules::CopyValues (the audits' value excuse)
#include <transphorm/cfg/analyses/kept_liveness.h>        // KeptLiveness (if-conversion's rows)
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/memory_ssa.h>     // foldLoadIntoAlu: the state a deferred load reads
#include <transphorm/cfg/analyses/mention_index.h>   // if-conversion's def / use questions
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/register_pressure.h>
#include <transphorm/cfg/analyses/scev.h>        // ScalarEvolution -- widen-safety PROOFS
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/analyses/vreg_audit.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/frame_layout.h>
#include <transphorm/cfg/pass_runner.h>        // runSsaPass funnel (timing + phase-gated verify)
#include <transphorm/cfg/transforms/align_locals.h>
#include <transphorm/cfg/transforms/arg_slot_form.h>              // argSlotForm: the parameters' slot form and invariant bytes
#include <transphorm/cfg/transforms/byte_combine.h>               // combineBytePermutations / mergeByteStores
#include <transphorm/cfg/transforms/call_split.h>
#include <transphorm/cfg/transforms/cc_lowering.h>           // classifyCallArgs -- the call-argument colour hints
#include <transphorm/cfg/transforms/cfg_edit.h>          // insertPosBeforeTerminators (shared preheader hoist point)
#include <transphorm/cfg/transforms/cfg_simplify.h>            // simplifyCfgSSA
#include <transphorm/cfg/transforms/const_prop.h>        // post-unroll constant propagation (simplify-after-unroll)
#include <transphorm/cfg/transforms/copy_elim_ssa.h>
#include <transphorm/cfg/transforms/copy_forward.h>
#include <transphorm/cfg/transforms/copy_prop.h>         // relocated mid-level block (PHORM_MIDLEVEL_SSA)
#include <transphorm/cfg/transforms/cse.h>               // post-unroll CSE (collapse per-copy invariant re-materialization)
#include <transphorm/cfg/transforms/cssa_isolate.h>
#include <transphorm/cfg/transforms/dce.h>               // post-unroll dead-code cleanup (simplify-after-unroll)
#include <transphorm/cfg/transforms/dead_store.h>
#include <transphorm/cfg/transforms/direct_call.h>             // directKnownCalls
#include <transphorm/cfg/transforms/dominating_condition.h>    // provenSignedHeadroom
#include <transphorm/cfg/transforms/eq_exit_unroll.h>          // unrollEqualityExitLoops
#include <transphorm/cfg/transforms/forbid_reason.h>           // the provenance each forbid records
#include <transphorm/cfg/transforms/fp_const_fold.h>
#include <transphorm/cfg/transforms/fp_contract.h>             // contractFpMulAdd
#include <transphorm/cfg/transforms/if_convert_arms.h>
#include <transphorm/cfg/transforms/induction_rebase.h>
#include <transphorm/cfg/transforms/integrated_alloc.h>  // IntegratedSpillColor
#include <transphorm/cfg/transforms/jump_thread.h>             // threadCorrelatedMerges
#include <transphorm/cfg/transforms/kill_unwind.h>   // a frame owning nothing: its checks' late edges
#include <transphorm/cfg/transforms/latch_iv_sink.h>
#include <transphorm/cfg/transforms/libcall_simplify.h>        // largeCopiesToCalls
#include <transphorm/cfg/transforms/licm.h>              // relocated mid-level block (PHORM_MIDLEVEL_SSA)
#include <transphorm/cfg/transforms/live_range_split.h>
#include <transphorm/cfg/transforms/load_cse.h>
#include <transphorm/cfg/transforms/loop_carried_load.h>
#include <transphorm/cfg/transforms/loop_deletion.h>           // rewriteLoopExitValues + deleteDeadLoops
#include <transphorm/cfg/transforms/loop_idiom.h>             // formLoopIdioms (fill, copy and mask-build loops)
#include <transphorm/cfg/transforms/loop_invariance.h>         // the ONE invariance/preheader definition
#include <transphorm/cfg/transforms/loop_peel.h>               // peelLoopsToEliminateCompares
#include <transphorm/cfg/transforms/loop_rotate_ssa.h>         // rotateExitingHeaders
#include <transphorm/cfg/transforms/loop_strength_reduce.h>    // runLoopStrengthReduce (LSR)
#include <transphorm/cfg/transforms/loop_unroll.h>
#include <transphorm/cfg/transforms/loop_unswitch.h>           // unswitchInvariantGuards (stage 1: recognition)
#include <transphorm/cfg/transforms/loop_vectorize.h>          // runLoopVectorizer
#include <transphorm/cfg/transforms/loop_version.h>            // versionLoopsOnNoWrap
#include <transphorm/cfg/transforms/mem_rmw_fuse.h>
#include <transphorm/cfg/transforms/narrow_iv_recurrence.h>
#include <transphorm/cfg/transforms/parallel_accumulators.h>
#include <transphorm/cfg/transforms/reassociate.h>       // post-unroll add-chain reassociation
#include <transphorm/cfg/transforms/reduction_checks.h>
#include <transphorm/cfg/transforms/reg_budget.h>
#include <transphorm/cfg/transforms/register_names_check.h>
#include <transphorm/cfg/transforms/remat.h>
#include <transphorm/cfg/transforms/scan_loop_split.h>   // splitScanLoops
#include <transphorm/cfg/transforms/select_setcc.h>      // foldSelectsToSetcc
#include <transphorm/cfg/transforms/select_sink.h>
#include <transphorm/cfg/transforms/slot_color.h>
#include <transphorm/cfg/transforms/slp_vectorize.h>           // runSlpVectorizer
#include <transphorm/cfg/transforms/spill_in_place.h>
#include <transphorm/cfg/transforms/spilled_phi_lower.h>
#include <transphorm/cfg/transforms/sra.h>
#include <transphorm/cfg/transforms/store_imm.h>         // foldStoreImmediates, foldStoreCrossFileMoves
#include <transphorm/cfg/transforms/store_to_load.h>
#include <transphorm/cfg/transforms/strength_reduce.h>   // relocated mid-level block (PHORM_MIDLEVEL_SSA)
#include <transphorm/cfg/transforms/switch_table.h>      // lowerSwitchOfConstants
#include <transphorm/cfg/transforms/tail_recursion.h>    // self tail call -> loop (runs before the loop passes)
#include <transphorm/cfg/transforms/wide_scan.h>         // widenScanLoops
#include <transphorm/cfg/verify.h>
#include <transphorm/cfg/ymm_legacy.h>   // firstStayingLegacyInYmm: the post-vectorize LICM's gate

#include <sstream>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>

extern Flag kPhiAlignSkipInterfering;   // phorm_flags.cpp; read only here
extern Flag kFmaFoldZmm;                // phorm_flags.cpp; read only here
extern Flag kVecDceBeforeUnroll;        // phorm_flags.cpp; read only here
extern Flag kIvoptsBeforeUnroll;        // phorm_flags.cpp; read only here
extern Flag kIndvarsBeforeUnroll;       // phorm_flags.cpp; read only here

// Inline-asm tracing : enabled via PHORM_ASM_DEBUG=1 (or --flag asm-debug).
// Prints payload contents in IRGen, clobber surfacing in
// computeForbidden{Gpr,Xmm}Colors, and marshal-MOV synthesis. Independent
// of CFG_DEBUG so the asm work can be traced without flooding the regalloc.
// Defined here, declared `extern` in phorm_flags.h (post flag-registry stage 3
// consolidation) ; consumers just `#include "phorm_flags.h"`.
Flag kAsmDebug{"asm-debug", FlagTier::Debug, CacheImpact::RuntimeOnly, false, "trace inline-asm (#asm) lowering : payload, clobber surfacing, marshal-MOVs"};
Flag kRegallocCensus{"regalloc-census", FlagTier::Debug, CacheImpact::RuntimeOnly, false, "print, per function, how often the allocator relied on a decision nothing independent checks: pairs the copy-value relation excuses or copies it rewires, and phi reloads repaired after a recolour (the post-colouring checks need PHORM_VERIFY)"};

// One census line for `site` (regalloc-census): how many pairs, copies or repairs the allocator relied on there.
static void noteCensus(const CFG& cfg, const char* site, size_t n) {
    static const bool on = kRegallocCensus.asBool();
    if (!on || n == 0) return;
    fprintf(stderr, "[REGALLOC-CENSUS] %s %s %zu\n", cfg.function ? cfg.function->name.c_str() : "?", site, n);
}
Flag kConstraintTrace{"constraint-trace", FlagTier::Debug, CacheImpact::RuntimeOnly, "", "trace, for functions whose name contains this text, every colour constraint the allocator builds: each XMM forbid with its rule and the instruction behind it, and each value made must-callee with the clobber it is live across"};

// The function constraint-trace names, or null when off or another function.
static const char* constraintTraceFn(const Function* fn) {
    static const std::string name = kConstraintTrace.asStr();
    if (name.empty() || !fn || std::string(fn->name.c_str()).find(name) == std::string::npos) return nullptr;
    return fn->name.c_str();
}

// One constraint-trace line: `v` took `what` (colours in `colors`, empty for a must-callee)
// because of instruction `i` of `blk`.
static void traceConstraint(const Function* fn, VReg v, const char* what, ColorSet colors,
                            const CFGBlock* blk, size_t i, const Instruction& I) {
    const char* name = constraintTraceFn(fn);
    if (!name) return;
    std::string regs;
    colors.forEach([&](int c) {
        if (!regs.empty()) regs += ",";
        regs += "xmm" + std::to_string(c);
    });
    fprintf(stderr, "[CONSTRAINT] %s v%u %s%s%s at %s:%zu `%s`\n", name, static_cast<unsigned>(v.num()), what,
            regs.empty() ? "" : " ", regs.c_str(), blockId(blk).c_str(), i, renderInstr(I).c_str());
}

Flag kFoldConstGuards{"fold-const-guards", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA: after the loop passes, fold the branches whose compare is two constants (a constant-trip loop's entry guard and the vectorizer's and unroller's tests on the same trip). Default ON"};
Flag kCalleePrefNeedsCall{"callee-pref-needs-call", FlagTier::Internal, CacheImpact::ModuleOutput, true, "a value live across only an instruction's implicit writes (a shift's RCX, a divide's RAX and RDX), and no call, takes no callee-saved preference"};



// External-linkage (declared in ssa_pipeline.h): the set of vregs live ACROSS
// a register-clobbering instruction in the current IR, split by class. Full-
// clobber calls (CALL/CALL_INDIRECT/DROP/CORO_YIELD) clobber the whole caller-
// saved set (GPR and XMM); partial GPR clobbers (IDIV/UDIV/shift-by-reg) clobber
// specific GPRs — both pin the live-across vreg callee-saved (over-approximate
// for the partial case, but correct). "Live across" = live BEFORE the instr AND
// AFTER it. The colorer re-runs this after each spill/remat round.
void computeLiveAcrossCall(CFG& cfg, AnalysisManager& am,
                           VRegSet& outGpr,
                           VRegSet& outXmm,
                           VRegSet& outMask) {
    auto live = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!live) return;
    const RegionalLivenessResult* regional = live->regionalIfEnabled(cfg, am);

    Function* fn = cfg.function;
    // VALIDATE THE REGIONAL STRUCTURE AGAINST THE CURRENT BLOCK SIZES before
    // querying it. isVRegLiveAt is indexed by `ppIdx` with no idea how many rows
    // its block actually has, so a block that GREW since the regional build reads
    // into the NEXT block's rows -- valid memory, wrong answer -- and only the last
    // block in a region overruns the arena where ASan can see it. Checking here as
    // well as in the accessor names the function.
    if (regional) {
        if (const CFGBlock* stale = regional->firstStaleBlock(cfg)) {
            throw std::runtime_error(
                "computeLiveAcrossCall: regional liveness STALE for '" +
                std::string(fn ? fn->name.c_str() : "?") + "' block " +
                std::to_string(stale->id) + ": needs " +
                std::to_string(rowsForBlock(stale)) + " rows, build allocated " +
                std::to_string(regional->rowCountByBlock[stale->id]) +
                " -- a pass grew it without invalidating Instrs");
        }
    }
    // Each class crosses its own clobbers: a GPR every one, an XMM a full clobber, a mask
    // whatever destroys the k file (a full clobber, an #asm block: clobbersMaskFile).
    // A vector value WIDER than an xmm is none of the XMM set's: no register keeps its upper
    // half across an ABI call, so emitSpillAroundCall brackets it at every one whatever its
    // colour, and a callee-saved register buys it nothing. Required callee-saved, it took
    // xmm6..15, the seats a value held below 16 needs (fill_normal's lane-call loop at v4:
    // five ymm values there, the scalars then failing one point at a time).
    auto recordVReg = [&](VReg vr, bool gprClobber, bool fullClobber, bool maskClobber,
                          const CFGBlock* blk, size_t i, const Instruction& I) {
        if (InstrAccess::isXmmVirtual(vr, fn)) {
            if (fullClobber && !(fn && widerThanXmm(fn->typeOf(vr).bytes))) {
                outXmm.insert(vr);
                traceConstraint(fn, vr, "must-callee (xmm, live across)", ColorSet{}, blk, i, I);
            }
        } else if (InstrAccess::isMaskVirtual(vr, fn)) {
            if (maskClobber) {
                outMask.insert(vr);
                traceConstraint(fn, vr, "must-callee (mask, live across)", ColorSet{}, blk, i, I);
            }
        } else if (gprClobber) {
            outGpr.insert(vr);
            traceConstraint(fn, vr, "must-callee (gpr, live across)", ColorSet{}, blk, i, I);
        }
    };
    const bool masks = fn && fn->holdsMasks;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        const auto& instrs = blk->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            const bool fullClobber = InstrAccess::isFullClobberCall(instrs[i].op);
            const bool gprClobber  = fullClobber ||
                                     inphorm::implicitDefs(instrs[i].core()).fileMask(RegCls::Gpr) != 0;
            const bool maskClobber = masks && InstrAccess::clobbersMaskFile(instrs[i].op);
            if (!gprClobber && !maskClobber) continue;
            forEachLiveAcross(*live, regional, blk.get(), i, [&](VReg vr) {
                recordVReg(vr, gprClobber, fullClobber, maskClobber, blk.get(), i, instrs[i]);
            });
        }
    }
}

// Rematerialization observe-census gate. On a
// ChordalColor failure, classify the failing clique into
// rematerializable vs not (and print the non-remat members' def
// opcodes). Observe-only -- NO IR mutation. Default OFF; opt-in via
// PHORM_REMAT_OBSERVE for diagnostics.
inline bool rematObserveEnabled() {
    static const bool on = kRematObserve.asBool();
    return on;
}

// Read from two different passes below, so it gets a helper rather than a
// static const in each. Function-local static: a file-scope initializer would
// run before the command line and environment are parsed.
inline bool livenessTraceEnabled() {
    static const bool on = kLivenessTrace.asBool();
    return on;
}

// In-place-spill net gate. On a ChordalColor
// failure, spill the failing clique IN PLACE (spillVregInPlace) and
// re-run the colourer on the mutated IR, bounded, until colourable.
// Default OFF (opt-in PHORM_INPLACE_SPILL_NET).
inline bool inPlaceSpillNetEnabled() {
    static const bool on = kInplaceSpillNet.asBool();
    return on;
}


// Conservative rematerializability: an integer constant
// (`MOV_RI`, no register inputs) or a chain of value-transparent moves
// (InstrAccess::moveSource) rooted at one. FP-constant
// materialisation is intentionally NOT included: a
// mis-classified non-constant recompute is a miscompile. `defOf`
// maps a vreg to its (single, pre-spill) defining instruction.
// Named distinctly from remat.h's real `isRematerializable` (included below for
// the hoist) -- this is the deliberately-narrower observe-only census variant.
inline bool censusIsRematerializable(
    VReg v,
    const VRegMap<const Instruction*>& defOf,
    int depth = 0) {
    if (depth > 8) return false;  // SSA ⇒ no cycle, bound anyway
    auto it = defOf.find(v);
    if (it == defOf.end()) return false;
    const Instruction& d = *it->second;
    if (d.op == Op::MOV_RI) return true;  // integer constant
    if (VReg s = InstrAccess::moveSource(d); s != NO_REG) {
        return censusIsRematerializable(s, defOf, depth + 1);
    }
    return false;
}

// ----- Color → physreg tables, derived from x64_regs.h.
//
// Allocatable GPR set = {caller-saved} ∪ {callee-saved}. RSP/RBP are
// never in CALLER/CALLEE_SAVED, so they're already excluded. R10/R11 are not
// reserved scratch: the parallel-copy cycle breaker is scratch-free (dynamic
// dead-reg pick with stack-slot fallback).
//
// We list caller-saved first (low color indices), then callee-saved.
// Greedy coloring tries lower indices first, so non-live-across-call
// vregs get caller-saved colors (cheaper — no save/restore in
// prolog/epilog), and live-across-call vregs get masked off the
// caller-saved range and pick from the callee-saved tail.
//
// The XMM allocatable set is the full XMM0..XMM15 file (no reserved scratch; see
// buildXmmPhysregMap's comment for the scratch-free SSE-lowering and
// cycle-break paths). On Windows XMM6-XMM15 are
// callee-saved; on System V there are no callee-saved XMMs, so the
// constraint set for live-across-call XMM vregs is unsatisfiable --
// those values must spill (or the colorer fails hard).

// isXmmCallerSaved moved to x64_regs.h beside isCallerSaved, and derives from
// NUM_XMM_CALLEE_SAVED rather than restating the ABI as a magic `r < 6`.

// Frame-pointer omission policy. When enabled, functions
// drop the RBP frame pointer, address slots RSP-relative, and RBP joins the
// allocatable callee-saved pool. Platform-gated to Windows: there the SEH
// unwind tables are mandatory and Phorm already emits them, so omitting the
// frame pointer loses no stack-walkability. On Linux/macOS the saved-RBP
// chain is currently the ONLY way to unwind a JIT frame (no DWARF .eh_frame
// emission yet), so omission there would be a correctness regression — keep
// the frame pointer until DWARF lands. The per-compile policy is carried on the
// CFG (cfg.codegen.omitFp, stamped from PipelineConfig) and folded by
// autoSelectFrameless into the per-function Function::useRspAddressing that
// buildGprPhysregMap consults -- no live read of the process-global kOmitFp here.

// The GPR colour order (caller-saved block, then callee-saved minus RBP, then
// RBP LAST under frame-pointer omission so greedy colouring takes it only under
// genuine pressure) and its inverse now live with the ABI tables they derive
// from, as x64::gprColorToPhys / gprPhysToColor / gprColorCount. The XMM
// colour of a register is the register itself (the whole XMM0-15 file is
// allocatable). The caller-saved colours are x64::gprCallerSavedColors / vecCallerSavedColors.

// Compute the set of vregs that are live across an instruction that
// implicitly clobbers a register the colorer would otherwise be free to
// assign — i.e. would be silently overwritten if it stayed in that
// register. Such vregs are forced into callee-saved physregs.
//
// Two flavors, both handled here:
//  - Full-clobber calls (CALL/CALL_INDIRECT/DROP/CORO_YIELD): the whole
//    caller-saved set is gone, so callee-saved is the only safe choice.
//    Applies to GPR and XMM vregs alike (calls clobber caller-saved XMM
//    too).
//  - Partial GPR clobbers (IDIV/UDIV/… clobber RDX+RAX, shift-by-reg
//    clobbers RCX): only those specific GPRs are gone. We over-approximate
//    by pinning the live-across GPR vreg callee-saved as well — slightly
//    pessimistic (it could safely use any non-clobbered caller-saved GPR)
//    but correct, and it keeps this pass simple. XMM vregs are unaffected
//    by GPR-only clobbers, so they're not pinned for these.
//
// "Live across" = live at the program point BEFORE the instruction AND
// AFTER it (the instruction's own def doesn't count — it's in `after` only
// if something reads it later, which is fine).
// computeLiveAcrossCall has external linkage so IntegratedSpillColor can re-seed
// its mustBeCalleeSaved set from the post-spill IR. Declared in ssa_pipeline.h.

// Whether `ins[i]` is one of an #asm block's input marshal copies: a parallel-move member
// (FLAG_PM_MEMBER) whose run of members ends at an ASM_BLOCK. The run is contiguous by
// keepAsmInputGroupsContiguous; one interrupted reads as no group, and keeps the sequential
// forbids.
static bool isAsmInputMarshal(const std::vector<Instruction>& ins, size_t i) {
    if (!ins[i].hasFlag(FLAG_PM_MEMBER)) return false;
    size_t j = i;
    while (j < ins.size() && ins[j].hasFlag(FLAG_PM_MEMBER)) ++j;
    return j < ins.size() && ins[j].op == Op::ASM_BLOCK;
}

// The members of the input marshal group before the ASM_BLOCK at `a`, as a range [head, a):
// scanned back for the payload's input count, stopping at an earlier ASM_BLOCK or at another
// group's last member. `head == a` when the block has no inputs.
static size_t asmInputGroupHead(const std::vector<Instruction>& ins, size_t a, const AsmBlockPayload& pl) {
    const size_t want = pl.inputVregsGPR.size() + pl.inputVregsXMM.size();
    size_t head = a, found = 0;
    for (size_t k = a; k-- > 0 && found < want;) {
        if (ins[k].op == Op::ASM_BLOCK) break;
        if (!ins[k].hasFlag(FLAG_PM_MEMBER)) continue;
        if (found > 0 && ins[k].hasFlag(FLAG_PM_LAST)) break;   // another group's end
        head = k;
        ++found;
    }
    return head;
}

bool keepAsmInputGroupsContiguous(CFG& cfg) {
    Function* fn = cfg.function;
    if (!fn || fn->asmBlockPayloads.empty()) return false;
    bool moved = false;
    for (auto& blk : cfg.blocks) {
        if (!blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        for (size_t a = 0; a < ins.size(); ++a) {
            const AsmBlockPayload* pl = fn->asmPayloadOf(ins[a]);
            if (!pl) continue;
            const size_t head = asmInputGroupHead(ins, a, *pl);
            PhysRegSet pins;
            std::vector<Instruction> others, members;
            for (size_t k = head; k < a; ++k) {
                if (ins[k].hasFlag(FLAG_PM_MEMBER)) {
                    pins.add(InstrAccess::getDef(ins[k]));
                    members.push_back(std::move(ins[k]));
                    continue;
                }
                VRegList uses;
                InstrAccess::getUses(ins[k], uses);
                for (VReg u : uses)
                    if (pins.holds(u))
                        throw std::runtime_error(std::string("keepAsmInputGroupsContiguous: ") + fn->name.c_str() +
                                                 ": " + renderInstr(ins[k]) + " inside an #asm input marshal group "
                                                 "reads a pin a member already wrote; it cannot move above them");
                others.push_back(std::move(ins[k]));
            }
            size_t w = head;
            for (Instruction& o : others) ins[w++] = std::move(o);
            for (Instruction& m : members) ins[w++] = std::move(m);
            moved = moved || !others.empty();
        }
    }
    return moved;
}

#ifndef _WIN32
// Whether call `I` returns its value in a SysV register pair (RAX:RDX, XMM0:XMM1 or one of
// each): the ABI's own predicate, sysv::returnsInRegisterPair, which the callee's return and the
// caller's copy-out both use. A same-sized aggregate that needs cleanup (string) comes back
// through a hidden pointer and leaves neither pair holding anything; the shape test these
// forbids once used cost every vector value live across such a call two of its sixteen
// low-bank seats (main of the atan2 actor test at v4 on Linux, 2026-12-14: 394 forbids, a
// colour retry).
static bool returnsInRegisterPair(const Instruction& I, const TypeRegistry& types) {
    return isCallOp(I.op) && I.callReturnType() && sysv::returnsInRegisterPair(types, I.callReturnType());
}
#endif

// The GPR colours instruction `I` (at `i` in `blk`) writes over, for every vreg live ACROSS
// it: explicit param- and return-register defs, an #asm pin's marshal, the shift-by-CL
// count register (under hardForbidShiftRcx), an ASM_BLOCK's named registers, and (SysV) a
// register-pair aggregate return. Gathered as registers, converted to colours once.
ColorSet clobberColorsOf(const Instruction& I, const Function* fn, CFGBlock* blk, size_t i,
                         bool useRsp, bool hardForbidShiftRcx, PhysRegSet asmPins,
                         [[maybe_unused]] const TypeRegistry& types) {
            // Explicit physical *parameter*-register defs (a `MOV RCX, v`
            // already physical in the pre-pipeline IR). Restricted to the
            // param regs (RCX/RDX/R8/R9) on purpose: tracking *every* physreg
            // def (a CALL result in RAX, an explicit scratch-reg write,
            // ...) as a *hard* forbidden colour over-constrains (a scratch-reg
            // write forbade R10/R11's colours for a vreg that, with everything
            // else taken, then had nowhere to go and the colourer aborted). The
            // param regs are where the cc-lowering-shuffle conflict actually
            // lives. NOTE: implicit clobbers (CALL caller-saved set, IDIV
            // RAX:RDX, shift RCX) are handled *softly* by computeLiveAcrossCall
            // (push to callee-saved, fall back to caller-saved +
            // spill-around-call); making them hard wedges `replace` in string.phorm.
            PhysRegSet clobbered;
            // An #asm input marshal forbids nothing here: its group is one parallel move
            // (CopyEliminationSsa resolves it, breaking cycles), so a source live across a
            // sibling's copy that dies at its own may hold the sibling's pin. A value live past
            // the group is live across the ASM_BLOCK, whose pins it is forbidden below. The pin
            // and param-register rules here assumed the copies run in sequence, which left a
            // late source only pin registers (blas_kernels.sup_rv_*, 2026-12-14).
            const bool asmMarshal = blk && blk->irBlock && isAsmInputMarshal(blk->irBlock->instructions, i);
            if (!asmMarshal && !I.isRdFP() && !I.isResultFP()) {
                VReg def = InstrAccess::getDef(I);
                if (x64::isPhysicalIndex(def)) {
                    bool isParamReg = false;
                    for (size_t r = 0; r < x64::NUM_PARAM_REGS; ++r)
                        if (def == physGpr(x64::PARAM_REG[r])) { isParamReg = true; break; }
                    // The RETURN register too. An explicit `MOV RAX, v` in a
                    // return sequence occupies RAX exactly as an arg-marshal
                    // occupies RCX -- but RAX is not a PARAM_REG, so it would forbid
                    // nothing, and the soft path named above only covers CALL
                    // sites, which an ordinary return-value move is not. A vreg
                    // live across it could therefore be coloured RAX and then be
                    // trashed by the move (e.g. `add eax, eax`: an accumulator and
                    // the value being added to it sharing RAX). Still narrow: ONE
                    // register, explicit defs only, not the blanket
                    // forbid-every-physreg-def the note above rejects.
                    if (def == physGpr(x64::RET_REG)) isParamReg = true;
                    if (isParamReg) clobbered.add(def);
                    // #asm pin marshal (`COPY pinReg, v`): pinReg is a reserved
                    // asm physreg that stays live to the block. Forbid its
                    // colour for vregs live across this write so a marshal
                    // source can't be coloured onto a sibling pin (see
                    // Function::asmPins). Restricted to declared asm pins on
                    // purpose -- the general "forbid every physreg def" is
                    // over-constraining (the note above), but asm pins are
                    // genuinely occupied for the whole marshal window.
                    if (asmPins.holds(def)) clobbered.add(def);
                }
            }

            // Hard-forbid the implicit RCX clobber from a shift/rotate
            // by-register. SHL/SHR/SAR/ROL/ROR_RR lower to `mov cl,
            // <count>; <op> rd, cl` -- so RCX is implicitly written to
            // hold the count whenever rs1 isn't already RCX (see
            // inphorm::operandConstraints). The soft path
            // (computeLiveAcrossCall -> mustBeCalleeSaved -> fall back to
            // caller-saved + spill-around) keeps `replace` in string.phorm
            // colorable when the FULL implicit-clobber set is hard-forbid,
            // but for the shift case alone (one reg, narrow operand) the
            // hard-forbid is both safe and significantly better: it stops
            // values that just happen to be live across the rotate (the
            // SHA-1 round constant `k`, for instance) from being parked in
            // RCX and then spilled per iteration. Limiting to the shift
            // subset avoids the IDIV/CALL wedge.
            //
            // Gated on the caller because the SSA pipeline has no
            // graceful-degrade fallback to linear-scan: if the
            // tighter forbid mask wedges the colourer the function fails
            // to compile. We only impose it at -O2,
            // where the perf gain on rotate-heavy hot paths is
            // worth the colorability budget; -O0/-O1 keep the soft path.
            if (hardForbidShiftRcx && isClCountShift(I.op)) clobbered.add(physGpr(x64::RCX));

            // ASM_BLOCK : the named in / out / clobber phys regs in the
            // payload are off-limits for any vreg whose live range crosses
            // the block. The marshal-MOVs
            // will write the named GPR
            // physregs ; if a live-across vreg sat in one of them, the
            // marshal would clobber it. Surface the union of the three
            // GPR masks as a hard forbid for the same live-across set
            // the param-reg path already handles.
            if (const AsmBlockPayload* plp = fn ? fn->asmPayloadOf(I) : nullptr) {
                const PhysRegSet pinned = plp->pinned().onlyFile(RegCls::Gpr);
                clobbered |= pinned;
                if (kAsmDebug) {
                    printf("[asm-debug] forbid-GPR fn=%s blk=%s instr=%zu physMask=0x%x colorMask=0x%x\n",
                           fn->name.c_str(), blockId(blk).c_str(), i,
                           pinned.fileMask(RegCls::Gpr), x64::gprColorsOf(pinned, useRsp).bits);
                    fflush(stdout);
                }
            }
#ifndef _WIN32
            // A SysV aggregate return of 9..16 bytes arrives in a register
            // PAIR (RAX:RDX / XMM0:XMM1) that stays live from the CALL until
            // IRGen's copy-out COPYs read it. Those are PHYSICAL registers, so
            // they are not in the interference graph and the colourer is blind
            // to that range -- the same blindness the asm-pin forbid above
            // exists to cover. A vreg live across such a call could therefore
            // be coloured RAX, and the save-around-call follow-up then places
            // its RESTORE immediately after the CALL, on top of a return
            // register the copy-out has not read yet. That is the -O2-only
            // SysV miscompile where a string temporary's first eightbyte came
            // back as its own address: `mov rax, [rsp+16]` (the restore) ran
            // between the call and `COPY staged, RAX`.
            //
            // Only where the call really returns in a pair (returnsInRegisterPair): forbidding
            // whichever register of it the call did not use is never wrong (it is dead rather
            // than live), but a call that returns through a hidden pointer occupies neither.
            // Windows is excluded because it has no register-pair return at all.
            if (returnsInRegisterPair(I, types)) {
                clobbered.add(physGpr(x64::RAX));
                clobbered.add(physGpr(x64::RDX));
            }
#endif
    return x64::gprColorsOf(clobbered, useRsp);
}

// Per-clobber-point forbids. For each instruction that writes a
// physical GPR — explicitly (an ABI arg-marshal `MOV RCX, v`, a
// `MOV RAX, imm`, a CALL's result reg, ...) or implicitly (IDIV →
// RAX:RDX, shift-by-register → RCX, CALL → the caller-saved set) —
// every *virtual* GPR live ACROSS that instruction must not be coloured
// to the clobbered physreg's colour, else the write trashes it. Returns
// vreg -> bitmask of forbidden colour indices in the colour space
// (x64::gprPhysToColor gives the inverse; physregs with no
// colour, e.g. RBP/RSP, can't collide with a colourer assignment).
//
// This is exactly what stops the closure / lambda miscompile: IRGen
// emits `MOV RCX, <env-arg>` immediately before `CALL_INDIRECT [vfunc]`,
// so vfunc is live across an instruction that writes RCX — forbidding
// colour(RCX) for vfunc keeps the func pointer out of the arg register.
//
// Where each physical register of `regs` (all of file `file`) is next READ after instrs[i]: the
// copy that takes out what instrs[i] left there (an #asm output pin, a SysV pair return), by
// hardware index, -1 when it is written first, or an ASM_BLOCK or the block's end comes first.
// The register is occupied until that read, so nothing in between may be coloured onto it.
static std::vector<int> firstReadsAfter(const InstrVec& instrs, size_t i, PhysRegSet regs, RegCls file) {
    std::vector<int> at(regFileSize(file), -1);
    auto inFile = [&](VReg r) { return r != NO_REG && x64::isPhysicalIndex(r) && r.cls == file; };
    auto same = [&](VReg r) { return file == RegCls::Gpr ? physGpr(hwIndex(r)) : physVec(hwIndex(r)); };
    PhysRegSet settled;   // read out, or written again unread
    for (size_t k = i + 1; k < instrs.size() && settled != regs; ++k) {
        if (instrs[k].op == Op::ASM_BLOCK) break;
        VRegList us;
        InstrAccess::getUses(instrs[k], us);
        for (VReg u : us) {
            if (!inFile(u)) continue;
            const VReg p = same(u);
            if (regs.contains(p) && !settled.contains(p)) {
                at[hwIndex(u)] = static_cast<int>(k);
                settled.add(p);
            }
        }
        const VReg d = InstrAccess::getDef(instrs[k]);
        if (inFile(d) && regs.contains(same(d))) settled.add(same(d));
    }
    return at;
}

// The last instruction of the window in which an explicit write of physical register `reg`
// (file `file`) at instrs[i] -- an argument or return marshal, `MOV RAX, v` -- holds what it
// wrote: the one before its first reader or next writer, or the block's last instruction when
// neither comes and the block returns (a return register is read by the return). i when the
// window is empty or runs into an #asm block or across an edge (no window this walk can name).
static size_t physWriteWindowEnd(const CFGBlock* b, size_t i, VReg reg, RegCls file) {
    const auto& instrs = b->irBlock->instructions;
    auto same = [&](VReg r) { return r != NO_REG && x64::isPhysicalIndex(r) && r.cls == file &&
                                     hwIndex(r) == hwIndex(reg); };
    for (size_t k = i + 1; k < instrs.size(); ++k) {
        if (instrs[k].op == Op::ASM_BLOCK) return i;
        VRegList us;
        InstrAccess::getUses(instrs[k], us);
        for (VReg u : us) if (same(u)) return k - 1;
        if (same(InstrAccess::getDef(instrs[k]))) return k - 1;
    }
    return b->successors.empty() ? instrs.size() - 1 : i;
}

// The vregs alive anywhere in the span (from, to] of the block: live before an instruction of
// it, or BORN by one. "Live across an instruction" cannot express the second: a vreg defined at
// j and dead at j + 1 is live across nothing, yet holds its register at j. What a physical
// register occupied over the span (an #asm pin, a SysV pair return awaiting its copy-out) must
// not be coloured onto. A vreg may be visited more than once.
template <class F>
static void forEachAliveInSpan(const SsaLivenessResult& live, const RegionalLivenessResult* regional,
                               CFGBlock* b, size_t from, size_t to, F&& f) {
    const auto& ii = b->irBlock->instructions;
    for (size_t j = from + 1; j <= to && j < ii.size(); ++j) {
        forEachLiveVReg(live, regional, b, j, f);
        f(InstrAccess::getDef(ii[j]));
    }
}

// A pinned input is marshalled by `COPY pinReg, v` and the pin stays live until the block reads
// it. Those physregs are NOT in the virtual interference graph, so the colourer is blind to their
// live ranges. A forbid covering only vregs live across the block INSTRUCTION misses that -- each
// marshal source dies at its own `COPY pin, src`, BEFORE the block -- so a source live across a
// SIBLING pin's marshal COPY (a full input group marshals ~10 pins in sequence) could be coloured
// onto that sibling pin's register; the sequential marshal then overwrites it and the block reads
// the wrong input (regex alt-arm collapse -- the Teddy hi-nibble classifier read a sibling arm's
// table).
//
// So every value whose live range INTERSECTS a pin's window -- INCLUDING one BORN inside it --
// may not hold the pin's register. "Live across an instruction" cannot express that, and the gap
// IS the bug: a vreg defined at j and dead at j+1 is live across NOTHING. E.g. with 11 pinned
// inputs: rcx marshalled at [21], v63 (=512) defined at [23] and dead at [24], block at [26]. v63
// was coloured rcx, legally by the model since nothing said rcx was occupied, and the asm read 512
// where 128 belonged. A missing correctness constraint, not a conservative tightening.
//
// PER-PIN windows rather than one union window: a value outside a given pin's window may still
// use that register, and with ~11 pins a blanket window would leave almost nothing colourable.
// An input pin's window runs from its own marshal to the block; an output pin's from the block to
// the copy that reads it out (the out-copies run in sequence, and one coloured onto a pin a LATER
// copy still has to read overwrites it: regex_native's reverse DFA copied its status (rax) into
// r11 before reading `best` out of r11, so `best` came back as the status code).
//
// The colourer forbids these (computeForbiddenGprColors) and BeladySpill budgets them
// (crossingLostColours), from this one walk.
//
// An input group kept CONTIGUOUS before its block (keepAsmInputGroupsContiguous) has no input
// windows: its copies are one parallel move (FLAG_PM_MEMBER, resolved by CopyEliminationSsa with
// cycle breaking), so a source alive across a sibling's copy dies at its own and may hold the
// sibling's pin, a value alive past the group is live across the block (forbidden its pins at
// the block), and nothing is born among them. Read as a sequence, the windows left a late source
// only pin registers: blas_kernels.sup_rv_*'s eighth source, with seven pins marshalled before it
// (2026-12-14, the Fable review's reading). A group something interrupts keeps the sequential
// windows, which are sound for any order.
void forEachAsmPinWindowValue(CFG& cfg, const SsaLivenessResult& live, const RegionalLivenessResult* regional,
                              bool useRsp, const std::function<void(VReg, ColorSet)>& f) {
    Function* fn = cfg.function;
    if (!fn) return;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        const auto& instrs = blk->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            const AsmBlockPayload* plp = fn->asmPayloadOf(instrs[i]);
            if (!plp) continue;
            auto inSpan = [&](size_t from, size_t to, VReg pin) {
                const ColorSet colours = x64::gprColorsOf(PhysRegSet{pin}, useRsp);
                if (colours.empty()) return;
                forEachAliveInSpan(live, regional, blk.get(), from, to, [&](VReg vr) { f(vr, colours); });
            };
            const PhysRegSet pins = plp->inputs.onlyFile(RegCls::Gpr);
            const size_t head = asmInputGroupHead(instrs, i, *plp);
            const bool contiguous = head < i && isAsmInputMarshal(instrs, head);
            if (!pins.empty() && !contiguous) {
                std::array<int, regFileSize(RegCls::Gpr)> marshalOf;
                marshalOf.fill(-1);
                for (size_t k = i; k-- > 0;) {
                    // Stop at an earlier ASM_BLOCK -- its marshals are not ours.
                    if (instrs[k].op == Op::ASM_BLOCK) break;
                    const VReg d = InstrAccess::getDef(instrs[k]);
                    if (pins.holds(d) && marshalOf[hwIndex(d)] < 0)
                        marshalOf[hwIndex(d)] = static_cast<int>(k);  // latest write = the marshal
                }
                pins.forEach([&](VReg p) {
                    const int m = marshalOf[hwIndex(p)];
                    if (m >= 0) inSpan(static_cast<size_t>(m), i, p);
                });
            }
            const PhysRegSet outs = plp->outputs.onlyFile(RegCls::Gpr);
            if (!outs.empty()) {
                const std::vector<int> unmarshalOf = firstReadsAfter(instrs, i, outs, RegCls::Gpr);
                outs.forEach([&](VReg p) {
                    const int u = unmarshalOf[hwIndex(p)];
                    if (u > static_cast<int>(i) + 1) inSpan(i, static_cast<size_t>(u) - 1, p);   // else read at once
                });
            }
        }
    }
}

VRegToColors
computeForbiddenGprColors(CFG& cfg, AnalysisManager& am,
                          bool useRsp,
                          bool hardForbidShiftRcx,
                          VRegToU32* reasonsOut) {
    // Dense, pre-sized to numVars (empty default).
    VRegToColors forbidden(computeMaxVReg(cfg) + 1);
    // Parallel provenance, so a colour failure can say WHICH RULE forbade a
    // register rather than only naming the register. Written at the same three
    // sites that write `forbidden`, so the two cannot drift.
    if (reasonsOut) reasonsOut->assign(forbidden.size(), 0u);
    auto noteReason = [&](VReg v, uint32_t why) {
        if (reasonsOut) vrU32::orGrowing(*reasonsOut, v, why);
    };
    auto live = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!live) return forbidden;
    const RegionalLivenessResult* regional = live->regionalIfEnabled(cfg, am);

    Function* fn = cfg.function;

    // Union of every ASM_BLOCK's reserved GPR physregs (in / out / clobber). Treating a
    // `COPY pinReg, v` as a physical-reg def (below) forbids the pin's colour for every vreg
    // live across the marshal, exactly as the param-reg def-forbid already does.
    const PhysRegSet asmPins = fn ? fn->asmPins() : PhysRegSet{};

    // A register occupied over a window: forbidden to a GPR value alive in it.
    auto forbidInWindow = [&](VReg vr, ColorSet colors) {
        if (!InstrAccess::isGprVirtual(vr, fn)) return;   // GPR only
        addColorsGrowing(forbidden, vr, colors);
        noteReason(vr, FORBID_OPERAND);
    };
    // Each pin's register, to every GPR value alive in its window (forEachAsmPinWindowValue).
    if (fn) forEachAsmPinWindowValue(cfg, *live, regional, useRsp, forbidInWindow);
    // `colors` to every GPR value alive in (from, to] of `b`, one born inside included
    // (forEachAliveInSpan): an explicit physical write's window and the SysV pair return's
    // below, as an #asm pin's.
    auto applyGprForbidInSpan = [&](CFGBlock* b, size_t from, size_t to, ColorSet colors) {
        if (colors.empty() || !fn) return;
        forEachAliveInSpan(*live, regional, b, from, to, [&](VReg vr) { forbidInWindow(vr, colors); });
    };

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        const auto& instrs = blk->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            const Instruction& I = instrs[i];

            // Per-operand opcode-derived forbid masks come from the
            // single-source-of-truth inphorm::operandConstraints —
            // it knows that CALL_INDIRECT's target can't be a param reg,
            // IDIV's divisor can't be RAX/RDX, etc. We just translate the
            // physreg bitmasks into colour bitmasks and OR them onto the
            // per-vreg forbid map for the relevant operand.
            const inphorm::OperandConstraints C = inphorm::operandConstraints(I.core());
            auto applyOp = [&](VReg v, PhysRegSet physForbid) {
                if (!x64::isVirtualReg(v)) return;
                const ColorSet colors = x64::gprColorsOf(physForbid, useRsp);
                if (colors.empty()) return;
                addColorsGrowing(forbidden, v, colors);
                noteReason(v, FORBID_OPERAND);
            };
            applyOp(I.rd,  C.rd.forbidden);
            applyOp(I.rs1, C.rs1.forbidden);
            applyOp(I.rs2, C.rs2.forbidden);

            // An explicit write of a physical GPR -- a return or argument marshal, `MOV RAX, v`
            // -- holds it until its reader (physWriteWindowEnd), and a value BORN in that window
            // may not take it either; the live-across forbid (clobberColorsOf) sees only the
            // values alive across the write. A string_view return marshals `rax, ptr` then
            // `rdx, len`, and the spiller's reload of len, placed between the two, took rax and
            // both halves came back len (args.get_str_or with mem-cost-model, on Linux).
            if (const VReg d = InstrAccess::getDef(I);
                d != NO_REG && x64::isPhysicalIndex(d) && d.cls == RegCls::Gpr) {
                const size_t end = physWriteWindowEnd(blk.get(), i, d, RegCls::Gpr);
                if (end > i) applyGprForbidInSpan(blk.get(), i, end, x64::gprColorsOf(PhysRegSet{physGpr(hwIndex(d))}, useRsp));
            }

#ifndef _WIN32
            // A SysV pair return is occupied from the CALL to the copy-out that reads it, as an
            // #asm output pin is: nothing alive OR BORN in between may take RAX / RDX. The
            // live-across forbid (clobberColorsOf) misses the born case: a recompute placed right
            // after the call (Belady's split around it, a 64-byte constant's broadcast) took RAX
            // for its constant, and the copy-out read that constant as string_view's pointer
            // (dse_cover_selftest at v4/512 on Linux).
            if (returnsInRegisterPair(I, am.getTypeRegistry())) {
                const PhysRegSet pair{physGpr(x64::RAX), physGpr(x64::RDX)};
                const std::vector<int> readAt = firstReadsAfter(instrs, i, pair, RegCls::Gpr);
                pair.forEach([&](VReg p) {
                    const int u = readAt[hwIndex(p)];
                    if (u <= static_cast<int>(i) + 1) return;   // read at once
                    applyGprForbidInSpan(blk.get(), i, static_cast<size_t>(u) - 1,
                                         x64::gprColorsOf(PhysRegSet{p}, useRsp));
                });
            }
#endif

            const ColorSet clobberColors = clobberColorsOf(I, fn, blk.get(), i, useRsp,
                                                           hardForbidShiftRcx, asmPins,
                                                           am.getTypeRegistry());
            if (clobberColors.empty()) continue;

            forEachLiveAcross(*live, regional, blk.get(), i, [&](VReg vr) {
                if (!InstrAccess::isGprVirtual(vr, fn)) return;  // GPR only
                addColorsGrowing(forbidden, vr, clobberColors);
                noteReason(vr, FORBID_ACROSS_CLOBBER);
            });
        }
    }
    return forbidden;
}

// XMM analogue of computeForbiddenGprColors, scoped to ASM_BLOCK. GPR has multiple
// contributors to the forbid map (param-reg defs ; -O2 shift-by-CL RCX
// clobber) ; XMM has only the ASM_BLOCK case today -- the rest of the XMM
// regalloc constraint surface lives in the soft `mustBeCalleeSaved` +
// `spillAroundCall` tier in `computeLiveAcrossCall`, which doesn't track
// per-physreg identity. ASM_BLOCK does : when the user writes
// `clobber(xmm10)`, vregs live across the block must avoid XMM10
// specifically, not just "any caller-saved" or "any callee-saved".
//
// Returns a vreg -> forbid-mask map keyed by colour ; consumers route it
// to the colourer via `setForbiddenColorsXmm`. `reasonsOut` takes which rule
// forbade each value (ForbidReason bits), as computeForbiddenGprColors' does.
VRegToColors
computeForbiddenXmmColors(CFG& cfg, AnalysisManager& am, VRegToU32& reasonsOut) {
    VRegToColors forbidden(computeMaxVReg(cfg) + 1);
    reasonsOut.assign(forbidden.size(), 0u);
    auto live = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!live) return forbidden;
    const RegionalLivenessResult* regional = live->regionalIfEnabled(cfg, am);

    // XMM colour space is the IDENTITY (colour c == XMM c): x64::vecColorsOf.
    Function* fn = cfg.function;
    const uint32_t kVecColors = allocatableXmmCount();
    const ColorSet evexColors = ColorSet::below(kVecColors) - ColorSet::below(x64::NUM_XMM_REGS);
    VRegList below16;   // InstrAccess::vecValuesBelow16's, per instruction

    // Every forbid goes through here: the colours, the rule's reason bit, and the
    // constraint-trace line naming the instruction behind it.
    auto forbidAt = [&](VReg v, ColorSet colors, uint32_t why, const char* rule,
                        const CFGBlock* b, size_t idx) {
        addColorsGrowing(forbidden, v, colors);
        if (v.num() >= reasonsOut.size()) reasonsOut.resize(v.num() + 1, 0u);
        reasonsOut[v.num()] |= why;
        traceConstraint(fn, v, rule, colors, b, idx, b->irBlock->instructions[idx]);
    };

    // Every ASM_BLOCK's reserved physregs (in / out / clobber), of which the XMM ones count.
    // Same marshal-window hazard the GPR path guards (see Function::asmPins in
    // computeForbiddenGprColors): a pinned XMM input is marshalled by
    // `COPY xmmPin, v` and the pin stays live to the block, but
    // the source dies at its own copy so the ASM_BLOCK-instruction forbid
    // never reaches it. A source live across a SIBLING xmm-pin's marshal COPY
    // could land on that pin and the sequential marshal would alias two pins.
    const PhysRegSet asmPins = fn ? fn->asmPins() : PhysRegSet{};

    // Forbid `colors` on every XMM vreg live ACROSS instruction idx (live
    // before AND after). Shared by the marshal-COPY def-forbid and the
    // ASM_BLOCK forbid so the two can never diverge again.
    auto applyXmmForbidLiveAcross = [&](CFGBlock* b, size_t idx, ColorSet colors, uint32_t why,
                                        const char* rule) {
        if (colors.empty() || !fn) return;
        forEachLiveAcross(*live, regional, b, idx, [&](VReg vr) {
            if (!x64::isVirtualReg(vr)) return;
            if (!InstrAccess::isXmmVirtual(vr, fn)) return;  // XMM only
            forbidAt(vr, colors, why, rule, b, idx);
        });
    };

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        const auto& instrs = blk->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            const Instruction& I = instrs[i];

            // Per-operand opcode-derived XMM-class forbids (inphorm::operandConstraints).
            // Mirrors the GPR applyOp pattern in `computeForbiddenGprColors`. Only the target's
            // colours: 16..31 mean nothing to a 16-register file. And D7's registers 0..15
            // (InstrAccess::vecOperandBelow16: an op with no EVEX form at its width, as it is or
            // as the VEX twin YmmFinalize gives it -- a split's COPY pieces carry no op of their
            // own to forbid it, and reach 16..31 as an EVEX VMOVAPS).
            const inphorm::OperandConstraints C = inphorm::operandConstraints(I.core());
            auto applyOp = [&](VReg v, PhysRegSet physForbid) {
                if (!x64::isVirtualReg(v)) return;
                const ColorSet colors = x64::vecColorsOf(physForbid) & ColorSet::below(kVecColors);
                if (!colors.empty()) forbidAt(v, colors, FORBID_OPERAND, "forbid (operand)", blk.get(), i);
            };
            applyOp(I.rd,  C.rd.forbidden);
            applyOp(I.rs1, C.rs1.forbidden);
            applyOp(I.rs2, C.rs2.forbidden);
            applyOp(I.rs3, C.rs3.forbidden);
            if (fn && kVecColors > x64::NUM_XMM_REGS) {
                below16.clear();
                InstrAccess::vecValuesBelow16(I, *fn, below16);
                for (VReg v : below16) forbidAt(v, evexColors, FORBID_LOW_BANK, "forbid (low bank)", blk.get(), i);
            }

            // #asm XMM pin marshal (`COPY xmmPin, v`): forbid the
            // pin's colour for XMM vregs live across the write, so a marshal
            // source can't be coloured onto a sibling xmm-pin. GPR analogue in
            // computeForbiddenGprColors.
            if (I.op == Op::COPY && I.isRdFP() && x64::isPhysicalXmm(I.rd) &&
                asmPins.contains(physVec(hwIndex(I.rd)))) {
                applyXmmForbidLiveAcross(blk.get(), i, x64::vecColorsOf(PhysRegSet{physVec(hwIndex(I.rd))}),
                                         FORBID_ACROSS_CLOBBER, "forbid (across an #asm pin marshal)");
            }

            // An explicit write to an XMM parameter register -- an argument or return
            // marshal, `movapd xmm0, v` -- occupies it as `MOV RCX, v` / `MOV RAX, v` do on
            // the GPR side (clobberColorsOf). A SysV pair return marshals `xmm0, hi` then
            // `xmm1, lo`; with lo coloured xmm0 the first move overwrote it, and both
            // halves came back hi (dd's w(s) = s*s/exp(s) in remez, on Linux).
            // And, as on the GPR side, a value BORN in the write's window (physWriteWindowEnd):
            // a reload placed between the two halves' moves.
            if (I.isRdFP()) {
                const VReg d = InstrAccess::getDef(I);
                if (x64::isPhysicalXmm(d) &&
                    x64::isXmmParamReg(static_cast<int8_t>(hwIndex(d)))) {
                    const ColorSet colors = x64::vecColorsOf(PhysRegSet{physVec(hwIndex(d))});
                    applyXmmForbidLiveAcross(blk.get(), i, colors,
                                             FORBID_ACROSS_CLOBBER, "forbid (across a parameter-register write)");
                    const size_t end = physWriteWindowEnd(blk.get(), i, d, RegCls::Vec);
                    if (end > i && !colors.empty() && fn)
                        forEachAliveInSpan(*live, regional, blk.get(), i, end, [&](VReg vr) {
                            if (x64::isVirtualReg(vr) && InstrAccess::isXmmVirtual(vr, fn))
                                forbidAt(vr, colors, FORBID_ACROSS_CLOBBER,
                                         "forbid (in a parameter-register write's window)", blk.get(), i);
                        });
                }
            }

#ifndef _WIN32
            // XMM half of the SysV register-pair return forbid; see the GPR
            // twin in computeForbiddenGprColors for the full reasoning. An
            // all-float aggregate of 9..16 bytes (two doubles, a 16-byte
            // Vector) comes back in XMM0:XMM1, live from the CALL until the
            // copy-out reads it, so a vreg live across the call must not be
            // coloured there or its save-around-call restore lands on the
            // return value. Only for a call that returns in a pair
            // (returnsInRegisterPair); whichever register it did not use is
            // dead, so naming both is never wrong.
            if (returnsInRegisterPair(I, am.getTypeRegistry())) {
                const PhysRegSet pair{physVec(0), physVec(1)};
                applyXmmForbidLiveAcross(blk.get(), i, x64::vecColorsOf(pair), FORBID_RETURN_PAIR,
                                         "forbid (across a pair-return call)");
                // And over the span to each half's copy-out, a value born in it included (the
                // GPR twin's reason: a recompute right after the call).
                const std::vector<int> readAt = firstReadsAfter(instrs, i, pair, RegCls::Vec);
                pair.forEach([&](VReg p) {
                    const int u = readAt[hwIndex(p)];
                    if (u <= static_cast<int>(i) + 1) return;   // read at once
                    forEachAliveInSpan(*live, regional, blk.get(), i, static_cast<size_t>(u) - 1, [&](VReg vr) {
                        if (x64::isVirtualReg(vr) && InstrAccess::isXmmVirtual(vr, fn))
                            forbidAt(vr, x64::vecColorsOf(PhysRegSet{p}), FORBID_RETURN_PAIR,
                                     "forbid (alive while a pair return waits for its copy-out)", blk.get(), i);
                    });
                });
            }
#endif

            // Live-across-clobber-site forbidding. Today only ASM_BLOCK
            // populates this for the XMM side -- the XMM-pressure
            // path is the soft mustBeCalleeSaved + spillAroundCall tier,
            // class-agnostic about WHICH callee/caller-saved. ASM_BLOCK
            // needs per-physreg : `clobber(xmm10)` forbids XMM10
            // specifically.
            const AsmBlockPayload* plp = fn ? fn->asmPayloadOf(I) : nullptr;
            if (!plp) continue;
            const PhysRegSet pinned = plp->pinned().onlyFile(RegCls::Vec);
            if (pinned.empty()) continue;
            const ColorSet clobberColors = x64::vecColorsOf(pinned);
            if (kAsmDebug) {
                printf("[asm-debug] forbid-XMM fn=%s blk=%s instr=%zu physMask=0x%x colorMask=0x%x\n",
                       fn->name.c_str(), blockId(blk.get()).c_str(), i,
                       pinned.fileMask(RegCls::Vec), clobberColors.bits);
                fflush(stdout);
            }
            applyXmmForbidLiveAcross(blk.get(), i, clobberColors, FORBID_ACROSS_CLOBBER,
                                     "forbid (across an #asm block's pins)");
        }
    }
    return forbidden;
}

// Refine the live-across-call constraint using per-callee clobber masks
// (`PHORM_IPA_CLOBBER`).
//
// Baseline behaviour: a value live across ANY call goes into `mustBeCalleeSaved`, which
// costs it every one of the 7 Win64 volatile registers and leaves only the 8 callee-saved
// ones. That is the ABI worst case, and for a callee like `cp_step` -- which touches
// rax/rcx/rdx and nothing else -- it is far too pessimistic. gcc's -fipa-ra keeps
// accumulators in r9/r10/r11 across exactly this shape of call.
//
// Here, for each value, accumulate the union of what actually clobbers it: the callee's
// own mask at each direct call it is live across, and the exact implicit-def mask at each
// shift/div site. When that union is strictly smaller than the full caller-saved set, the
// value is dropped from `mustBeCalleeSaved` and given a per-vreg forbid of just those
// colours, so it can be seated in a volatile register nothing in its live range touches.
//
// The union is a sound over-approximation at every step: an unresolved callee, an indirect
// call, a DROP, or a callee whose own mask was never computed all contribute the full
// caller-saved set, which reproduces the baseline constraint exactly. Only a strict
// improvement changes any decision.
//
// This RELAXES constraints, never tightens them. Hard-forbidding all caller-saved
// registers for call-live values wedges colourable functions; that failure is in the
// tightening direction, and the forbid installed here is
// always a strict subset of the caller-saved set the baseline already denies.

// The registers a CALL's argument marshal writes, GPRs and vectors. CCLowering runs
// POST-pipeline, so until then a call carries virtual `callArgs` and its `COPY argReg, v` defs
// do not exist: the CALL stands for them. Any narrowing of a call's clobbers to its callee's
// mask must add these back, since the mask describes only what the CALLEE destroys. Placement
// is lowerCall's own, so SysV's classified sequences and aggregate eightbytes match what is
// emitted.
static PhysRegSet callArgMarshalRegs(const Instruction& call, TypeRegistry& types) {
    x64::AbiArgClass cls[64];
    x64::AbiArgPlacement loc[64];
    const size_t n = classifyCallArgs(call, types, cls, loc);
    PhysRegSet s;
    for (size_t i = 0; i < n; ++i) {
        if (loc[i].reg >= 0)  s.add(loc[i].isFP ? physVec(loc[i].reg) : physGpr(loc[i].reg));
        if (loc[i].reg2 >= 0) s.add(loc[i].isFP2 ? physVec(loc[i].reg2) : physGpr(loc[i].reg2));
    }
    return s;
}

static const char* regFileName(RegCls file) {
    switch (file) {
        case RegCls::Gpr:  return "gpr";
        case RegCls::Vec:  return "vec";
        case RegCls::Mask: return "mask";
        case RegCls::Invalid: break;
    }
    throw std::logic_error("regFileName: a register file out of range");
}

// Per-vreg union of the registers actually clobbered across the call sites (and implicit-def
// sites) each value is live across. Shared by BOTH consumers, which must agree or the pass
// that spills and the pass that colours disagree about what a value can use: BeladySpill
// decides how many values to evict against the callee-saved sub-budget BEFORE colouring, so
// refining only the colourer changes nothing at all.
//
// A register set as its registers' names, for the trace lines.
static std::string regSetText(PhysRegSet s) {
    std::string out;
    s.forEach([&](VReg r) {
        if (!out.empty()) out += ",";
        out += x64::physRegName(r);
    });
    return out.empty() ? "none" : out;
}

// Whether `in` is a site of `file` at all: a register of the file live across it can lose its
// register there. GPRs: a full-clobber call or any implicit GPR write (a shift's RCX, a divide's
// RAX:RDX). Vectors: an instruction clobbering every caller-saved vector (the ABI calls), as
// computeLiveAcrossCall and isCalleeConfiningSite read it. Masks: one clobbering the mask file.
static bool isClobberSite(const Instruction& in, RegCls file) {
    switch (file) {
        case RegCls::Gpr:
            return InstrAccess::isFullClobberCall(in.op) ||
                   inphorm::implicitDefs(in.core()).fileMask(RegCls::Gpr) != 0;
        case RegCls::Vec:  return InstrAccess::clobbersCallerSavedVectors(in);
        case RegCls::Mask: return InstrAccess::clobbersMaskFile(in.op);
        case RegCls::Invalid: break;
    }
    throw std::logic_error("isClobberSite: a register file out of range");
}

// See the declaration. Each answer at a call says which rule gave it, under constraint-trace
// for the named function and in the compile trace for every function.
PhysRegSet siteClobbers(const Function* fn, const Instruction& in, AnalysisManager& am, RegCls file) {
    if (!isClobberSite(in, file)) return PhysRegSet{};
    const PhysRegSet abi = x64::kCallerSavedRegs.onlyFile(file);
    const bool call = InstrAccess::isFullClobberCall(in.op);
    // A GPR site that is no call writes only its own implicit defs.
    if (file == RegCls::Gpr && !call) return inphorm::implicitDefs(in.core()).onlyFile(RegCls::Gpr);
    const CallableInfo* ct = (in.op == OpRegistry::CALL) ? in.callTarget() : nullptr;
    auto decide = [&](PhysRegSet clobbers, const char* why) {
        if (compileTraceOn())
            compileTrace("[refine] site in '%s' file=%s callee='%s' clobbers=%s (%s)",
                         fn ? fn->name.c_str() : "?", regFileName(file),
                         ct ? ct->mangledName.c_str() : "<indirect>", regSetText(clobbers).c_str(), why);
        if (const char* name = constraintTraceFn(fn))
            fprintf(stderr, "[SITE-CLOBBER] %s file=%s `%s` clobbers %s (%s)\n", name, regFileName(file),
                    renderInstr(in).c_str(), regSetText(clobbers).c_str(), why);
        return clobbers;
    };
    if (!call) return decide(abi, "not a call: the ABI set");
    if (!kIpaClobber) return decide(abi, "ipa-clobber off: the ABI set");
    // The opmask file is never refined: the colourer holds a mask value across a call only
    // in a callee-saved seat (there are none) or bracketed, with no forbid that could carry a
    // narrower answer, and BeladySpill must count what the colourer enforces.
    if (file == RegCls::Mask) return decide(abi, "mask file: no mask forbid, the ABI set");
    // Refinable only for a DIRECT call whose callee body has a computed mask. Everything
    // else -- CALL_INDIRECT, DROP, extern/FFI, an uncomputed callee -- widens to the ABI set
    // and reproduces the baseline. `function` is a UNION member discriminated by `kind`,
    // sharing storage with externFunc / intrinsicHandler / nativeFunc. Only
    // ImplKind::FUNCTION may be read as a Function*; anything else is a native address
    // wearing a Function's shape. clobberMaskCallee also refuses a callee outside this
    // function's drive list; linkedFunction tells a linked callee whose mask is not computed
    // yet from no callee at all.
    const Function* masked = InstrAccess::clobberMaskCallee(ct);
    if (!masked) {
        const Function* callee = linkedFunction(ct);
        return decide(abi, !ct ? "not a direct call: the ABI set"
                           : !callee ? "callee not linked: the ABI set"
                           : !callee->clobberMaskComputed ? "callee mask not computed yet: the ABI set"
                                                          : "callee outside the drive list: the ABI set");
    }
    // REPLACE, do not OR. `implicitDefs` for a CALL already encodes the ABI caller-saved
    // set -- the very worst case being refined away here -- so OR-ing it back in would pin
    // every value's mask at the full set and make the refinement a no-op.
    // ...plus the argument marshal (callArgMarshalRegs). Without it (Move Exec,
    // destructible enum payload): in `make`, `lea rcx,[rbx+1]` was live across a move-ctor
    // call whose mask is 0x0005 (RCX preserved), so it kept RCX; the marshal then did
    // `mov rcx, r8` and the post-call `mov [rcx], rax` stored the moved value into the
    // SOURCE slot. A double argument's xmm marshal is the same hazard for the vectors.
    return decide((masked->clobberMask | callArgMarshalRegs(in, am.getTypeRegistry())).onlyFile(file),
                  "the callee's mask and the argument marshal");
}

void computeAcrossCallClobberMasks(CFG& cfg, AnalysisManager& am, RegCls file,
                                   VRegMap<PhysRegSet>& clobberOf,
                                   bool hardSitesOnly, VRegSet* crossesCall) {
    if (!kIpaClobber) return;
    auto live = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!live) return;
    Function* fn = cfg.function;
    if (!fn) return;
    // Liveness has TWO accessors and they are not interchangeable: under regional
    // allocation the per-instruction bitvectors `liveBefore` reads are not populated, so
    // the regional queries are the only valid ones. Mirror computeLiveAcrossCall's split
    // exactly -- querying the wrong one null-derefs inside this pass.
    const RegionalLivenessResult* regional = live->regionalIfEnabled(cfg, am);

    const PhysRegSet abi = x64::kCallerSavedRegs.onlyFile(file);
    const char* traceName = constraintTraceFn(fn);

    // The values of `file` this function counts. A vector wider than an xmm keeps no register
    // across an ABI call whatever the callee writes (emitSpillAroundCall brackets it), so no
    // mask can relax it: it is no candidate.
    auto inFile = [&](VReg vr) {
        const bool vec = InstrAccess::isXmmVirtual(vr, fn);
        const bool mask = InstrAccess::isMaskVirtual(vr, fn);
        switch (file) {
            case RegCls::Gpr:  return !vec && !mask;
            case RegCls::Vec:  return vec && !widerThanXmm(fn->typeOf(vr).bytes);
            case RegCls::Mask: return mask;
            case RegCls::Invalid: break;
        }
        throw std::logic_error("computeAcrossCallClobberMasks: a register file out of range");
    };

    for (auto& blk : cfg.blocks) {
        // Unlike computeLiveAcrossCall, this runs at the recolour sites too, where a block
        // can have been detached by an intervening spill round -- so null-check both.
        if (!blk || !blk->reachable || !blk->irBlock) continue;
        const auto& instrs = blk->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            if (!isClobberSite(instrs[i], file)) continue;
            // A full-clobber call whose callee clobbers nothing still notes its empty set: that
            // entry is what relaxes a value out of the callee-saved constraint.
            const bool call = InstrAccess::isFullClobberCall(instrs[i].op);
            const PhysRegSet clobbers = siteClobbers(fn, instrs[i], am, file);
            const bool full = (clobbers & abi) == abi;
            if (hardSitesOnly && full) continue;
            size_t crossing = 0;
            forEachLiveAcross(*live, regional, blk.get(), i, [&](VReg vr) {
                if (!inFile(vr)) return;
                ++crossing;
                clobberOf[vr] |= clobbers;
                if (call && crossesCall) crossesCall->insert(vr);
                if (traceName)
                    fprintf(stderr, "[ACROSS-SITE] %s file=%s v%u crosses %s:%zu, loses %s%s\n", traceName,
                            regFileName(file), static_cast<unsigned>(vr.num()), blockId(blk.get()).c_str(), i,
                            regSetText(clobbers).c_str(), full ? " (the whole caller-saved set)" : "");
            });
            // What the ABI assumption costs a call: the values of the file live across it, each
            // held in a callee-saved register or spilled around it unless the callee's mask frees
            // a volatile one. Per site (block, index) so repeated rounds count once.
            const CallableInfo* ct = instrs[i].op == OpRegistry::CALL ? instrs[i].callTarget() : nullptr;
            if (call && compileTraceOn())
                compileTrace("[across] site in '%s' b%u:%zu callee='%s.%s' file=%s live=%zu clobbers=%s",
                             fn->name.c_str(), blk->id, i, ct ? ct->module.c_str() : "?",
                             ct ? ct->mangledName.c_str() : "<indirect>", regFileName(file), crossing,
                             regSetText(clobbers).c_str());
        }
    }
}

bool refinementLeavesSeat(ColorSet lost, ColorSet forbidden, ColorSet all) {
    return !(all - (forbidden | lost)).empty();
}

// Colourer-side half: turn the per-vreg masks into a narrower constraint. A value whose
// crossed calls clobber strictly less than the full caller-saved set is dropped from
// `mustBeCalleeSaved` and given a forbid of only those colours, so it may sit in a volatile
// register nothing in its live range touches.
// Per register file (GPRs and vectors; the mask file is never refined, siteClobbers). Every
// value's outcome is traced under constraint-trace: relaxed with its forbid, or kept
// must-callee and why.
// `relaxedLost` takes, per relaxed value, the colours this refinement forbids it that no
// earlier rule did: the seats it may still fall back to, saved around the calls writing them.
static void refineAcrossCallConstraints(CFG& cfg, AnalysisManager& am, RegCls file, bool useRsp,
                                        VRegSet& lac, VRegToColors& forbidden,
                                        VRegToU32* reasonsOut, VRegToColors& relaxedLost) {
    if (!kIpaClobber) return;
    if (file != RegCls::Gpr && file != RegCls::Vec)
        throw std::logic_error("refineAcrossCallConstraints: only the GPR and vector files are refined");
    Function* fn = cfg.function;
    if (!fn) return;
    VRegMap<PhysRegSet> clobberOf;
    VRegSet crossesCall;
    computeAcrossCallClobberMasks(cfg, am, file, clobberOf, false, &crossesCall);

    const PhysRegSet abi = x64::kCallerSavedRegs.onlyFile(file);
    const char* traceName = constraintTraceFn(fn);
    auto outcome = [&](VReg vr, PhysRegSet clobbers, const char* what) {
        if (traceName)
            fprintf(stderr, "[REFINE] %s file=%s v%u loses %s: %s\n", traceName, regFileName(file),
                    static_cast<unsigned>(vr.num()), regSetText(clobbers).c_str(), what);
    };

    const ColorSet all = ColorSet::below(file == RegCls::Gpr ? allocatableGprCount(useRsp) : allocatableXmmCount());
    size_t nRelaxed = 0, nFullMask = 0, nNotInLac = 0, nSeatless = 0;
    VRegSet keptSeatless;
    for (const auto& [vr, clobbers] : clobberOf) {
        if ((clobbers & abi) == abi) {   // no better than baseline
            ++nFullMask;
            outcome(vr, clobbers, "kept must-callee (a crossed site takes the whole caller-saved set)");
            continue;
        }
        if (!lac.count(vr)) {   // not constrained anyway
            ++nNotInLac;
            outcome(vr, clobbers, "not must-callee to begin with");
            continue;
        }
        // Registers -> colours, through x64::gprColorsOf / vecColorsOf, which the across-call
        // verifier shares so the side that BUILDS this forbid and the side that CHECKS it cannot
        // disagree about the units (they did: the verifier was indexing the physreg mask by
        // a colour, which names a different register).
        const ColorSet lost = file == RegCls::Gpr ? x64::gprColorsOf(clobbers, useRsp) : x64::vecColorsOf(clobbers);
        if (!refinementLeavesSeat(lost, colorsOf(forbidden, vr), all)) {   // no better than baseline either
            ++nSeatless;
            keptSeatless.insert(vr);
            outcome(vr, clobbers, "kept must-callee (with its other forbids, the crossed sites leave it no colour)");
            continue;
        }
        ++nRelaxed;
        const ColorSet onlyHere = lost - colorsOf(forbidden, vr);
        addColorsGrowing(relaxedLost, vr, onlyHere);
        addColorsGrowing(forbidden, vr, lost);
        outcome(vr, clobbers, "relaxed, forbidden only those");
        if (traceName)
            fprintf(stderr, "[REFINE] %s file=%s v%u: colours 0x%08x forbidden by the refinement alone "
                    "(its fallback seats, saved around the calls writing them)\n",
                    traceName, regFileName(file), static_cast<unsigned>(vr.num()), onlyHere.bits);
        // Provenance: this is the IPA refinement, the most informative reason of
        // the set -- the value is barred from THIS callee's real clobbers rather
        // than from the whole volatile file. It is also the one that was missing,
        // because it edits the mask AFTER computeForbiddenGprColors returns.
        // A value that crosses no call (computeLiveAcrossCall also lists the values across
        // a shift's or a divide's implicit writes) is no crosser: it gets the clobber's
        // reason, so no callee-saved preference in a function that may call nothing.
        static const bool needsCall = kCalleePrefNeedsCall.asBool();
        if (reasonsOut)
            vrU32::orGrowing(*reasonsOut, vr,
                             !needsCall || crossesCall.count(vr) ? FORBID_ACROSS_CALL : FORBID_ACROSS_CLOBBER);
        lac.erase(vr);
    }
    // A value kept must-callee by a site that takes the whole set may cross narrower ones too, and
    // with no callee-saved register left it takes a caller-saved one: not one those write while
    // another is free (relaxedLost), or it is saved around them as well. A loop's `mulhi` writes
    // RAX:RDX every iteration, where the call that kept the value ran on a rare arm.
    if (nFullMask + nSeatless > 0) {
        VRegMap<PhysRegSet> narrower;
        computeAcrossCallClobberMasks(cfg, am, file, narrower, true, nullptr);
        for (const auto& [vr, clobbers] : narrower) {
            if (!lac.count(vr)) continue;
            const ColorSet lost = file == RegCls::Gpr ? x64::gprColorsOf(clobbers, useRsp) : x64::vecColorsOf(clobbers);
            addColorsGrowing(relaxedLost, vr, lost - colorsOf(forbidden, vr));
            addColorsGrowing(forbidden, vr, lost);
            if (reasonsOut) vrU32::orGrowing(*reasonsOut, vr, FORBID_ACROSS_CLOBBER);
            outcome(vr, clobbers, "must-callee, and off these while it has another seat");
        }
    }
    compileTrace("[refine] fn='%s' file=%s candidates=%zu relaxed=%zu fullmask=%zu seatless=%zu notInLac=%zu "
                 "lacSize=%zu",
                 fn->name.c_str(), regFileName(file), clobberOf.size(), nRelaxed, nFullMask, nSeatless, nNotInLac,
                 lac.size());
    if (traceName)
        fprintf(stderr, "[REFINE] %s file=%s candidates=%zu relaxed=%zu kept-must-callee=%zu (seatless %zu) "
                "not-must-callee=%zu\n",
                traceName, regFileName(file), clobberOf.size(), nRelaxed, nFullMask + nSeatless, nSeatless,
                nNotInLac);

    // Per-value record of WHICH registers each call-crossing value must avoid. Without this
    // nothing in the build identifies the across-call set once the refinement drops it from
    // mustBeCallee -- the [PRESSURE] trace reports callee_live=0 by construction, and
    // [COLOR-BODY] only sees the resulting forbid mask. Join on the vreg number to answer
    // "did this call-crossing value get a volatile register, and did it keep it".
    if (kPressureTrace) {
        for (const auto& [vr, clobbers] : clobberOf) {
            fprintf(stderr, "[ACROSSCALL] %s file=%s v%d clobber=0x%08x relaxed=%d\n",
                    fn->name.c_str(), regFileName(file), (int)vr.num(), clobbers.fileMask(file),
                    keptSeatless.count(vr) || (clobbers & abi) == abi ? 0 : 1);
        }
    }
}

// THE single place the across-call constraint state is built from IR. Every consumer goes
// through here: the main colourer, both recolour sites, and the colourer's own post-spill
// recompute callback.
//
// It exists because that sequence -- live-across-call, then the per-class forbids, then the
// per-callee refinement -- is easy to open-code with a step missing, and a site that omits a
// step still produces a constraint pair that LOOKS complete. That is a wrong-code
// bug, not a lost optimization: `refineAcrossCallConstraints` REMOVES a value from the
// blanket callee-saved set and installs a narrower forbid in its place, so a rebuild that
// redoes only one of the two leaves the value carrying NEITHER constraint (under
// PHORM_IPA_CLOBBER, a call-live pointer coloured RAX across a call that clobbers RAX).
//
// Order matters: the refinement runs LAST, on the already-built pair, because it reads the
// baseline `lacGpr` to decide which values are constrained at all, then edits both halves
// together.
struct AcrossCallConstraintState {
    VRegSet      lacGpr, lacXmm, lacMask;   // masks: no forbid (every k register is caller-saved)
    VRegToColors forbidGpr, forbidXmm;
    VRegToU32    reasonGpr;      // parallel ForbidReason bits for forbidGpr
    VRegToU32    reasonXmm;      // and for forbidXmm
    VRegToColors relaxedGpr, relaxedXmm;   // the refinement's own part of each (relaxedLost)
    VRegSet      yieldingGpr, yieldingXmm;   // no longer in lacGpr / lacXmm (yieldSeatsToBound)
};

// The spiller counts against the callee-saved registers only the values bound to them
// (bindsItsCrossers): one that crosses cold calls alone it may leave in a register beside a full
// set of bound ones. Where the two together need more callee-saved registers than there are, the
// unbound one gives way: it leaves `lac` for `yielding`, takes any register its forbids leave it
// and is saved around its cold calls, so a bound value is never the one saved around a call its
// loop makes on every iteration. A relaxed value (refineAcrossCallConstraints) that gives way
// loses its preference for a callee-saved register instead.
static void yieldSeatsToBound(CFG& cfg, AnalysisManager& am, RegCls file, uint32_t seats, VRegSet& lac,
                              VRegToU32& reasons, VRegSet& yielding) {
    const Function* fn = cfg.function;
    if (!fn || lac.empty()) return;
    const auto live = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!live) return;
    am.getResult<BlockFrequencyAnalysis>(cfg);   // bindsItsCrossers reads freq()
    const RegionalLivenessResult* regional = live->regionalIfEnabled(cfg, am);
    VRegSet bound, coldOnly;
    for (const bool binding : {true, false})
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            const auto& ins = blk->irBlock->instructions;
            for (size_t i = 0; i < ins.size(); ++i) {
                // A shift's or a divide's writes are a forbid of those registers, no claim to a
                // callee-saved one (refineAcrossCallConstraints).
                if (!isClobberSite(ins[i], file) || !InstrAccess::isFullClobberCall(ins[i].op)) continue;
                if (bindsItsCrossers(fn, blk.get(), ins[i]) != binding) continue;
                forEachLiveAcross(*live, regional, blk.get(), i, [&](VReg v) {
                    const bool relaxed = v.num() < reasons.size() && (reasons[v.num()] & FORBID_ACROSS_CALL) != 0;
                    if (!lac.count(v) && !relaxed) return;
                    if (binding) bound.insert(v);
                    else if (!bound.count(v)) coldOnly.insert(v);
                });
            }
        }
    if (bound.empty() || coldOnly.empty()) return;
    VRegSet giveWay;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (size_t i = 0; i <= blk->irBlock->instructions.size(); ++i) {
            uint32_t nBound = 0;
            VRegList cold;
            forEachLiveVReg(*live, regional, blk.get(), i, [&](VReg v) {
                if (coldOnly.count(v)) cold.push_back(v);
                else if (lac.count(v) && bound.count(v)) ++nBound;
            });
            if (nBound > 0 && nBound + cold.size() > seats) giveWay.insert(cold.begin(), cold.end());
        }
    }
    for (VReg v : giveWay) {
        if (lac.erase(v)) yielding.insert(v);
        else reasons[v.num()] = (reasons[v.num()] & ~FORBID_ACROSS_CALL) | FORBID_ACROSS_CLOBBER;
        CFG_DEBUG_PRINT("CalleeConfined", "  %s: v%u crosses cold calls alone and yields its callee-saved seat\n",
                        fn->name.c_str(), static_cast<unsigned>(v.num()));
    }
}

//
// `wantGpr` / `wantXmm` name the classes whose forbids are built: a class's half depends on
// nothing of the other's, so a recompute for one class leaves the other's empty.
static AcrossCallConstraintState buildAcrossCallConstraints(
        CFG& cfg, AnalysisManager& am, bool useRsp, bool hardForbidShiftRcx,
        bool wantGpr, bool wantXmm) {
    AcrossCallConstraintState st;
    // One header per build: a spill round rebuilds these from new IR, and its values'
    // numbers mean what that IR says, so a trace line belongs to the build above it.
    if (const char* name = constraintTraceFn(cfg.function)) {
        static std::atomic<size_t> builds{0};
        fprintf(stderr, "[CONSTRAINT] %s build %zu (%s%s%s)\n", name, ++builds, wantGpr ? "gpr" : "",
                wantGpr && wantXmm ? "+" : "", wantXmm ? "xmm" : "");
    }
    // The #asm input groups stand contiguous before the constraints are read off: a spill round
    // or Belady puts a source's reload right before its marshal copy, inside the group, and the
    // forbids below drop the sequential pin windows only for a contiguous group.
    { CFG_PASS_TIME("Ssa::AsmGroupsContiguous");
      if (keepAsmInputGroupsContiguous(cfg)) am.invalidate(ChangeKind::Instrs); }
    { CFG_PASS_TIME("Ssa::LiveAcrossCall");
      computeLiveAcrossCall(cfg, am, st.lacGpr, st.lacXmm, st.lacMask); }
    if (wantGpr) {
        st.forbidGpr = computeForbiddenGprColors(cfg, am, useRsp, hardForbidShiftRcx,
                                                 &st.reasonGpr);
        refineAcrossCallConstraints(cfg, am, RegCls::Gpr, useRsp, st.lacGpr, st.forbidGpr, &st.reasonGpr,
                                    st.relaxedGpr);
        const ColorSet kept = ColorSet::below(allocatableGprCount(useRsp)) - x64::gprCallerSavedColors(useRsp);
        yieldSeatsToBound(cfg, am, RegCls::Gpr, static_cast<uint32_t>(kept.count()), st.lacGpr, st.reasonGpr,
                          st.yieldingGpr);
    }
    if (wantXmm) {
        st.forbidXmm = computeForbiddenXmmColors(cfg, am, st.reasonXmm);
        refineAcrossCallConstraints(cfg, am, RegCls::Vec, useRsp, st.lacXmm, st.forbidXmm, &st.reasonXmm,
                                    st.relaxedXmm);
        const ColorSet kept = ColorSet::below(allocatableXmmCount()) - x64::vecCallerSavedColors();
        // A file with no callee-saved register has no seat to yield.
        if (!kept.empty())
            yieldSeatsToBound(cfg, am, RegCls::Vec, static_cast<uint32_t>(kept.count()), st.lacXmm, st.reasonXmm,
                              st.yieldingXmm);
    }
    return st;
}

// The colourer's view of the same builder, projected onto one register class. Every
// IntegratedSpillColor -- the main one and both recolours -- is handed this, so a spill
// round rebuilds the SAME constraints the initial staging installed.
static std::function<AcrossCallConstraints(CFG&, AnalysisManager&, RegFile)>
makeConstraintRecompute(bool useRsp, bool hardForbidShiftRcx) {
    return [useRsp, hardForbidShiftRcx](CFG& c, AnalysisManager& a, RegFile file) {
        auto st = buildAcrossCallConstraints(c, a, useRsp, hardForbidShiftRcx,
                                             /*wantGpr=*/file == RegFile::GPR, /*wantXmm=*/file == RegFile::XMM);
        AcrossCallConstraints out;
        switch (file) {
            case RegFile::GPR:
                out.forbid = std::move(st.forbidGpr);
                out.forbidReason = std::move(st.reasonGpr);
                out.mustCalleeSaved = std::move(st.lacGpr);
                out.relaxedLost = std::move(st.relaxedGpr);
                out.savedAroundCalls = std::move(st.yieldingGpr);
                break;
            case RegFile::XMM:
                out.forbid = std::move(st.forbidXmm);
                out.forbidReason = std::move(st.reasonXmm);
                out.mustCalleeSaved = std::move(st.lacXmm);
                out.relaxedLost = std::move(st.relaxedXmm);
                out.savedAroundCalls = std::move(st.yieldingXmm);
                break;
            case RegFile::MASK:   // no forbid: a crosser takes the spill-around-call path
                out.mustCalleeSaved = std::move(st.lacMask);
                break;
        }
        return out;
    };
}

// Apply the full colour-constraint surface to an IntegratedSpillColor. The main colourer
// AND both recolour sites (phi-alignment, in-place-spill) must set the SAME
// constraints. A recolour that dropped `setForbiddenColorsXmm` would let a value live
// across an `#asm` XMM clobber be seated onto the clobbered register on the second
// pass -> wrong FP result. Centralising the setter sequence makes it
// impossible for a caller to silently drop one. Maps are consumed (moved in).
static void applyColorConstraints(
        IntegratedSpillColor& color,
        VRegSet mustCalleeSavedGpr, VRegSet mustCalleeSavedXmm, VRegSet mustCalleeSavedMask,
        ColorSet callerSavedGpr, ColorSet callerSavedXmm,
        VRegToColors forbiddenGpr, VRegToColors forbiddenXmm,
        VRegToInt preferredGpr, VRegToInt preferredXmm,
        VRegToU32 forbidReasonGpr, VRegToU32 forbidReasonXmm,
        VRegToColors relaxedLostGpr, VRegToColors relaxedLostXmm,
        VRegSet savedAroundCallsGpr, VRegSet savedAroundCallsXmm) {
    color.setSavedAroundCallsGpr(std::move(savedAroundCallsGpr));
    color.setSavedAroundCallsXmm(std::move(savedAroundCallsXmm));
    color.setMustBeCalleeSavedGpr(std::move(mustCalleeSavedGpr));
    color.setMustBeCalleeSavedXmm(std::move(mustCalleeSavedXmm));
    color.setMustBeCalleeSavedMask(std::move(mustCalleeSavedMask));
    color.setCallerSavedColorsGpr(callerSavedGpr);
    color.setCallerSavedColorsXmm(callerSavedXmm);
    color.setForbidReasonGpr(std::move(forbidReasonGpr));
    color.setForbidReasonXmm(std::move(forbidReasonXmm));
    color.setForbiddenColorsGpr(std::move(forbiddenGpr));
    color.setForbiddenColorsXmm(std::move(forbiddenXmm));
    color.setRelaxedLostGpr(std::move(relaxedLostGpr));
    color.setRelaxedLostXmm(std::move(relaxedLostXmm));
    color.setPreferredColorsGpr(std::move(preferredGpr));
    color.setPreferredColorsXmm(std::move(preferredXmm));
}

// SOFT preferred-colour hints for parameter vregs.
//
// Parameter vregs arrive on entry in the ABI param registers (RCX/RDX/R8/R9
// for integer, XMM0..XMM3 for FP on Windows). The post-pipeline CC-lowering
// emits `COPY paramVreg, paramReg` at the entry block; if paramVreg is
// coloured onto C(paramReg) the COPY is a self-move RegRewrite drops.
// Otherwise it's a real MOV. So we HINT paramVreg → C(paramReg) here.
//
// Hints are SOFT — the colourer tries the hint first in pick(), and falls
// through to bias-related-neighbour and smallest-free if the hint isn't
// satisfiable. This matches the production SSA-allocator pattern (libFirm
// arch_register_req_t with `should_be_same`, Cranelift regalloc2 Operand
// `hint`, Go cmd/compile predRegHint affinity).
//
// Live-across-call params: the hint is harmless because the
// `mustBeCalleeSaved` tier already masks off caller-saved colours during
// the first pick attempt — the hint (a caller-saved arrival reg) is
// rejected and the colourer searches callee-saved as before. So we don't
// gate the hint on liveAcrossCall.
//
// Hidden return pointer (large-return functions) arrives in PARAM_REG[0]
// and shifts every other param by one slot (mirrors CCLowering's
// `slotOffset` logic).
//
// IDIV/shift/RET pre-colouring is intentionally NOT done here — those
// vregs would need to be the ABI-required physreg only at the IDIV/RET
// point, not across their whole live range. A live-range splitting pre-
// pass at the IDIV/RET would isolate the constrained portion and hint
// that. For now those go through the soft callee-saved + spill-around
// path in `computeLiveAcrossCall`.
struct PreferredColors {
    VRegToInt gpr;
    VRegToInt xmm;
};

// Walks the IR, and at every operand whose
// `inphorm::operandConstraints` produces a `hintPhysreg` (IDIV/
// IMOD/UDIV/UMOD's rs1/rd, shifts' rs2 — the ISA pin points), splits the
// operand vreg's live range with `splitAtUse` and records a soft preferred-
// colour hint on the freshly-minted narrow vreg → the colour of the
// requested physreg. The original (long-lived) vreg keeps its freedom to
// land wherever the colourer picks; only the narrow split inherits the
// pin. This is the regalloc2 OperandConstraint::FixedReg pattern and the
// libFirm split-at-constraint pre-pass.
//
// Rd hints (def-side, e.g. IDIV's quotient lands in RAX) skip the split:
// you can't split-at-use a def. The hint goes directly on the def vreg
// and the colourer's `pick()` tries it first; if rejected (e.g. def is
// live across a CALL and must be callee-saved), the fallback path picks
// callee-saved and the post-IDIV `MOV rd, RAX` materialises as a real
// MOV. Self-defeating to make this hard.
//
// Must run AFTER SSA construction (vregs stable, ssa form) and BEFORE
// BeladySpiller (so pressure analysis sees the post-split vreg count and
// short ranges).
struct ConstraintSplits {
    VRegToInt gpr;
    VRegToInt xmm;  // currently empty; reserved for
                                        // future SSE/AVX ops with FixedReg
                                        // constraints (e.g. MASKMOV → XMM0).
    // True iff applyConstraintSplits inserted a split via splitAtUse (mutated
    // the IR). rd-side hints populate `gpr` WITHOUT inserting an instruction,
    // so `!gpr.empty()` is NOT a reliable "IR changed" test; this flag is.
    // splitAtUse rarely fires (gpr is almost all rd-hints), so this
    // gate skips a spurious liveness rebuild for most functions.
    bool mutatedIR = false;
    // How many splits splitAtUse ACTUALLY inserted, against how many hints were
    // recorded without one. `gpr` is a DENSE vector indexed by vreg, so its
    // `.size()` is the vreg high-water mark and answers neither question.
    size_t inserted = 0;
    size_t hints = 0;
};

ConstraintSplits applyConstraintSplits(CFG& cfg, bool useRsp) {
    ConstraintSplits out;
    Function* fn = cfg.function;
    if (!fn) return out;

    // VRegToInt is dense (vector<int>, -1 = unset). splitAtUse mints fresh
    // vregs above the current high-water mark ; vrInt::setGrowing resizes
    // the vector on demand.

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& instrs = blk->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            const inphorm::OperandConstraints C = inphorm::operandConstraints(instrs[i].core());

            // Rs1 use-side hint: split if hint set and operand is a real vreg.
            if (C.rs1.hintPhysreg >= 0 && instrs[i].rs1 != NO_REG) {
                const int col = x64::gprPhysToColor(C.rs1.hintPhysreg, useRsp);
                if (col >= 0) {
                    VReg fresh = splitAtUse(cfg, blk.get(), i, instrs[i].rs1, UseSlot::Rs1);
                    vrInt::setGrowing(out.gpr, fresh, col);
                    out.mutatedIR = true;
                    ++out.inserted;
                }
            }

            // Rs2 use-side hint: split if hint set and operand is a real vreg.
            // Re-query getOperandConstraints in case the rs1 split changed
            // things — splitAtUse only rewrites operands, doesn't change opcode,
            // so the constraint shape is stable, but the read-from-fresh-instr
            // pattern keeps the data dependency obvious.
            if (C.rs2.hintPhysreg >= 0 && instrs[i].rs2 != NO_REG) {
                const int col = x64::gprPhysToColor(C.rs2.hintPhysreg, useRsp);
                if (col >= 0) {
                    VReg fresh = splitAtUse(cfg, blk.get(), i, instrs[i].rs2, UseSlot::Rs2);
                    vrInt::setGrowing(out.gpr, fresh, col);
                    out.mutatedIR = true;
                    ++out.inserted;
                }
            }

            // Rd def-side hint: no split (you can't split-at-use a def).
            // Soft-hint the def vreg directly; the colourer's `pick()` tries
            // it before falling through to bias / smallest-free / callee-
            // saved tier.
            if (C.rd.hintPhysreg >= 0 && instrs[i].rd != NO_REG) {
                const int col = x64::gprPhysToColor(C.rd.hintPhysreg, useRsp);
                if (col >= 0) {
                    vrInt::setGrowing(out.gpr, instrs[i].rd, col);
                    ++out.hints;
                }
            }
        }
    }

    return out;
}

PreferredColors computePreferredColors(CFG& cfg, bool useRsp, TypeRegistry& types) {
    PreferredColors R;
    Function* fn = cfg.function;
    if (!fn) return R;

    std::array<int, x64::NUM_GPRS> gprPhysToColor;
    gprPhysToColor.fill(-1);
    for (int8_t p = 0; p < static_cast<int8_t>(x64::NUM_GPRS); ++p)
        gprPhysToColor[static_cast<size_t>(p)] = x64::gprPhysToColor(p, useRsp);
    // XMM colour space is the identity.
    std::array<int, x64::NUM_VEC_REGS> xmmPhysToColor;
    xmmPhysToColor.fill(-1);
    for (size_t c = 0; c < x64::NUM_VEC_REGS; ++c) {
        int8_t p = static_cast<int8_t>(c);
        if (static_cast<size_t>(p) < xmmPhysToColor.size())
            xmmPhysToColor[static_cast<size_t>(p)] = static_cast<int>(c);
    }

    size_t slotOffset = 0;
    if (fn->hiddenRetPtrVReg != NO_REG) {
        int c = gprPhysToColor[static_cast<size_t>(x64::PARAM_REG[0])];
        if (c >= 0) vrInt::setGrowing(R.gpr, fn->hiddenRetPtrVReg, c);
        slotOffset = 1;
    }

    for (size_t i = 0; i < fn->paramVirtRegs.size(); ++i) {
        VReg pv = fn->paramVirtRegs[i];
        if (pv == NO_REG) continue;
        const size_t slot = i + slotOffset;
        if (slot >= x64::NUM_PARAM_REGS) continue;  // stack-passed; no register hint
        const bool isXmm = InstrAccess::isXmmVirtual(pv, fn);
        if (isXmm) {
            if (slot >= x64::NUM_XMM_PARAM_REGS) continue;
            int c = xmmPhysToColor[static_cast<size_t>(x64::XMM_PARAM_REG[slot])];
            if (c >= 0) vrInt::setGrowing(R.xmm, pv, c);
        } else {
            int c = gprPhysToColor[static_cast<size_t>(x64::PARAM_REG[slot])];
            if (c >= 0) vrInt::setGrowing(R.gpr, pv, c);
        }
    }

    // #asm `in(physN, srcVreg)` / `out(physN, dstVreg)` pin points.
    // IRGen emits marshalling COPYs around each ASM_BLOCK (see
    // irgen_stmts.cpp:3283-3297 and :3345 for the output side) : `COPY
    // named_phys, srcVreg` before, `COPY dstVreg, named_phys` after. If the
    // regalloc colours srcVreg / dstVreg to `named_phys`, the COPY becomes a
    // self-move that CopyEliminationSsa deletes -- one marshalling MOVAPD /
    // MOV disappears per pinned operand. Without a hint the colourer picks
    // whatever's free and the MOV materialises.
    //
    // Soft hint (not a constraint split) : the payload records EVERY vreg
    // as an input/output, but srcVreg / dstVreg may also be used
    // long-range across the function, so a hard pin would force a
    // callee-saved landing and defeat the point. If the hinted colour is
    // available at colouring time, the colourer picks it ; if not, falls
    // back to the same search the un-hinted case used. Never regresses.
    //
    // Walk the (post-SSA) IR for COPY instructions where one side is a
    // physreg (0..15) and the other is a virtual : those are the
    // marshalling COPYs IRGen emits around ASM_BLOCK and CALL boundaries.
    // Hinting the virtual to the physreg's colour makes the COPY collapse
    // to a self-move that CopyEliminationSsa deletes.
    //
    // We can't use `asmBlockPayloads[idx].inputVregsXMM` -- that field
    // records PRE-SSA vreg numbers set at IRGen time, and post-SSA the
    // actual COPYs use renamed vregs. The IR is the source of truth.
    //
    // Two shapes recognised :
    //   `COPY phys, vreg`  (input marshal / arg setup) -> hint vreg = color(phys)
    //   `COPY vreg, phys`  (output marshal / return   ) -> hint vreg = color(phys)
    // Both sides' registers carry their file, so we dispatch to the GPR or
    // XMM color map correctly.
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            if (in.op != Op::COPY) continue;
            const bool rdIsPhys = x64::isPhysicalIndex(in.rd);
            const bool rs1IsPhys = x64::isPhysicalIndex(in.rs1);
            if (rdIsPhys == rs1IsPhys) continue;
            VReg phys = rdIsPhys ? in.rd : in.rs1;
            VReg vv   = rdIsPhys ? in.rs1 : in.rd;
            if (!x64::isVirtualReg(vv)) continue;
            const bool isXmm = in.isRdFP();
            if (isXmm) {
                if (static_cast<size_t>(hwIndex(phys)) >= xmmPhysToColor.size()) continue;
                int c = xmmPhysToColor[static_cast<size_t>(hwIndex(phys))];
                if (c >= 0) vrInt::setGrowing(R.xmm, vv, c);
            } else {
                if (static_cast<size_t>(hwIndex(phys)) >= gprPhysToColor.size()) continue;
                int c = gprPhysToColor[static_cast<size_t>(hwIndex(phys))];
                if (c >= 0) vrInt::setGrowing(R.gpr, vv, c);
            }
        }
    }

    // Call arguments: the same hint, seeded from the CALL itself. CC lowering emits the
    // `COPY argReg, v` only after colouring, so the walk above never sees a call's marshal
    // and the value landed wherever was free -- string.ensure_capacity coloured a hoisted
    // `size + 16` RCX and then paid `mov rdx, rcx` for the argument. classifyCallArgs is
    // lowerCall's own placement. A hint already present (a parameter, an #asm pin) wins.
    static const bool callArgHint = kCallArgColorHint.asBool();
    if (callArgHint) {
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (const Instruction& in : blk->irBlock->instructions) {
                if (in.op != OpRegistry::CALL && in.op != OpRegistry::CALL_INDIRECT) continue;
                x64::AbiArgClass cls[64];
                x64::AbiArgPlacement loc[64];
                const size_t n = classifyCallArgs(in, types, cls, loc);
                for (size_t i = 0; i < in.callArgs.size() && i < n; ++i) {
                    const VReg v = in.callArgs[i];
                    if (!x64::isVirtualReg(v) || loc[i].reg < 0 || loc[i].reg2 >= 0) continue;
                    const bool isXmm = InstrAccess::isXmmVirtual(v, fn);
                    if (isXmm != loc[i].isFP) continue;
                    VRegToInt& hints = isXmm ? R.xmm : R.gpr;
                    if (vrInt::get(hints, v) >= 0) continue;
                    const size_t reg = static_cast<size_t>(loc[i].reg);
                    const int c = isXmm ? (reg < xmmPhysToColor.size() ? xmmPhysToColor[reg] : -1)
                                        : (reg < gprPhysToColor.size() ? gprPhysToColor[reg] : -1);
                    if (c >= 0) vrInt::setGrowing(hints, v, c);
                }
            }
        }
    }

    // Chase MOV_RR / MOVSD_RR / MOVSS_RR / COPY chains backward from
    // each seeded pin, propagating the hint to the coalesce component. The
    // direct pin walk above only reaches the marshal COPY's immediate source
    // (`COPY phys, vv` -> hint vv). When IRGen emits an intermediate move
    // (`MOV_RR vv, ww ; COPY phys, vv`) the coalescer merges vv/ww's live
    // ranges but the pass-1 colourer picks whatever colour the DOMINATING
    // def (ww) prefers, not the hint on vv. The value then lands in RAX
    // instead of the pinned RCX and the marshal COPY materialises as
    // `MOV RCX, RAX` -- exactly the copy the pin was meant
    // to eliminate. Worse, when the marshal fails silently (self-move
    // elimination sees vv==phys after coalesce identifies vv with ww's
    // colour), the ASM block reads whatever's in phys at entry -- wrong data.
    //
    // Fix : after the direct pin walk, BFS each seed through same-class
    // MOV/COPY edges (vreg<->vreg only, no phys endpoints). Stop at any
    // vreg with a conflicting seed (two different physregs pinning into the
    // same component is a real conflict the caller must resolve). Only
    // propagate the color when the reached vreg has NO existing hint or
    // one matching the seed. Soft hint -- second-pass colouring may still
    // pick a different colour under interference, same as the direct pins.
    {
        Function* fnRef = cfg.function;
        // Build per-class MOV/COPY adjacency over vreg<->vreg edges only.
        VRegToVRegList adjGpr, adjXmm;
        auto ensureAdj = [](VRegToVRegList& adj, VReg v) {
            size_t vi = v.num();
            if (vi >= adj.size()) adj.resize(vi + 1);
        };
        auto addEdge = [&](VReg a, VReg b, bool xmm) {
            if (a == NO_REG || b == NO_REG || a == b) return;
            if (!x64::isVirtualReg(a) || !x64::isVirtualReg(b)) return;
            VRegToVRegList& adj = xmm ? adjXmm : adjGpr;
            ensureAdj(adj, a); ensureAdj(adj, b);
            adj[a.num()].push_back(b);
            adj[b.num()].push_back(a);
        };
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (const Instruction& in : blk->irBlock->instructions) {
                switch (in.op) {
                    case Op::MOV_RR:
                        addEdge(in.rd, in.rs1, false);
                        break;
                    case Op::MOVSD_RR:
                    case Op::MOVSS_RR:
                        addEdge(in.rd, in.rs1, true);
                        break;
                    case Op::COPY: {
                        // COPY is class-agnostic ; use vreg class to route.
                        // Skip pin COPYs (phys<->vreg) -- they're the seeds,
                        // not chain edges.
                        const bool rdP = x64::isPhysicalIndex(in.rd);
                        const bool rsP = x64::isPhysicalIndex(in.rs1);
                        if (rdP || rsP) break;
                        if (in.rd == NO_REG || in.rs1 == NO_REG) break;
                        // A mask copy chains no pin: no argument or return is a mask.
                        if (InstrAccess::isMaskVirtual(in.rd, fnRef)) break;
                        const bool xmm = InstrAccess::isXmmVirtual(in.rd, fnRef) ||
                                         InstrAccess::isXmmVirtual(in.rs1, fnRef);
                        addEdge(in.rd, in.rs1, xmm);
                        break;
                    }
                    default: break;
                }
            }
        }
        auto propagate = [&](VRegToInt& hints, const VRegToVRegList& adj) {
            // Snapshot seeds : anything already hinted at this point is a
            // pin seed from the direct walk above. Growing `hints` during
            // BFS is fine (setGrowing resizes), but the seed set is fixed.
            std::vector<VReg> seeds;
            for (size_t v = 0; v < hints.size(); ++v) {
                if (hints[v] >= 0) seeds.push_back(cfg.function->regOf(VRegId{static_cast<uint32_t>(v)}));
            }
            for (VReg seed : seeds) {
                const int color = vrInt::get(hints, seed);
                if (color < 0) continue;
                std::vector<VReg> stack; stack.push_back(seed);
                VRegSet visited; visited.insert(seed);
                while (!stack.empty()) {
                    VReg v = stack.back(); stack.pop_back();
                    if (static_cast<size_t>(v.num()) >= adj.size()) continue;
                    for (VReg n : adj[v.num()]) {
                        if (visited.count(n)) continue;
                        visited.insert(n);
                        int nc = vrInt::get(hints, n);
                        if (nc >= 0) {
                            // Existing hint : stop iff conflicting.
                            if (nc != color) continue;
                        } else {
                            vrInt::setGrowing(hints, n, color);
                        }
                        stack.push_back(n);
                    }
                }
            }
        };
        propagate(R.gpr, adjGpr);
        propagate(R.xmm, adjXmm);
    }

    return R;
}

// Phi-input colour ALIGNMENT hints (phi-coalescing). Given a successful
// first-pass colouring, propagate each loop-carried phi-def's colour to
// every vreg in its copy/phi-connected component as a SOFT preferred hint,
// so a second colouring pass lands the phi's incoming values (the loop
// init in the preheader, the loop-carried update at the latch) on the SAME
// register as the phi-def.
//
// Why this is needed even though ChordalColorer already does biased greedy:
// the bias only consults ALREADY-coloured neighbours, and the PEO colours
// the low-degree preheader inits BEFORE the loop-body phi-defs. So the
// inits grab the smallest free colours (0,1,2,…) with no loop-temp
// interference, and the phi-defs — which DO interfere with the loop temps —
// are then forced off those colours. The result is a register permutation
// at the preheader whose cycle the parallel-move resolver must break with a
// scratch (a spill slot when no register is free: the pressure(8)/(12)
// "0 spill" residue). Re-colouring with each chain pinned to its phi-def's
// colour removes the permutation entirely (the SSA-destruction copies become
// self-moves RegRewrite drops).
//
// BFS each phi-def's bias component over COPY/MOV_RR/MOVSD_RR/MOVSS_RR
// (rd↔rs1) and PHI (def↔each source) edges, stopping at OTHER phi-defs (each
// phi owns its own input chains). Hints are soft: a colour that conflicts in
// pass 2 falls through to the same search pass 1 used, so this never
// regresses a colouring — it only removes copies.
//
// A value feeding TWO phis gets one hint, so the seeds are taken per INCOMING
// EDGE, deepest loop first: the copy a phi edge needs runs on that edge, and the
// back edge of an inner loop runs far more often than a remainder entry. A
// partially unrolled loop's stepped IV feeds both its own phi (back edge) and the
// rolled remainder's (once, from the remainder entry); first-phi-wins hinted the
// remainder's colour and left a `mov ; jmp` on the hot back edge. gcc's IRA and
// LLVM's coalescer both order copies by execution frequency for the same reason.
//
// A chain member that INTERFERES with the phi-def is not hinted: no colouring can give it
// the phi's colour, so the hint could only displace an attainable one. Euclid's remainder
// `r` feeds b's phi through `b' = mov r`, but b is still live where r is defined (the divide
// reads it), so the hint sent r to the first free register instead of rdx and the rotation
// became a three-move swap. The walk still passes through such a member to the copies
// beyond it.
PreferredColors computePhiAlignmentHints(
    const CFG& cfg,
    const VRegToInt& gprColors,
    const VRegToInt& xmmColors,
    const InterferenceQuery& gprIQ,
    const InterferenceQuery& xmmIQ) {
    static const bool skipInterfering = kPhiAlignSkipInterfering.asBool();
    VRegToVRegList adj;
    VRegSet phiDefs;
    auto ensureAdj = [&](VReg v) {
        size_t vi = v.num();
        if (vi >= adj.size()) adj.resize(vi + 1);
    };
    auto add = [&](VReg a, VReg b) {
        if (a == NO_REG || b == NO_REG || a == b) return;
        ensureAdj(a); ensureAdj(b);
        adj[a.num()].push_back(b);
        adj[b.num()].push_back(a);
    };
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) {
                phiDefs.insert(in.rd);
                for (VReg s : in.callArgs) add(in.rd, s);
                continue;
            }
            // NOT a parallel copy, for buildCopyValues' reason: CssaIsolate's isolation
            // copies are where a phi's input may change register. Walked through, the
            // phi's colour reached the isolated SOURCE and split it from a same-value
            // partner it shared a register with; at full pressure the recolour then
            // failed and kept none of its alignments (matmul tiled: the row loop's IV
            // `v187 = mov v953` pulled onto the vec.scalar.ph phi's colour, the isolation
            // copy `v1005 = mov v187` left with no register).
            static const bool stopAtIsolation = kPhiAlignStopAtIsolation.asBool();
            if (stopAtIsolation && in.hasFlag(FLAG_PARALLEL_COPY)) continue;
            switch (in.op) {
                case Op::COPY:
                case Op::MOV_RR:
                case Op::MOVSD_RR:
                case Op::MOVSS_RR:
                    add(in.rd, in.rs1);
                    break;
                default:
                    break;
            }
        }
    }
    // One seed per (phi, incoming edge), in block order, weighted by the loop depth
    // of the edge's predecessor.
    static const bool byDepth = kPhiAlignByDepth.asBool();
    struct Seed { VReg phi; VReg arg; size_t depth; };
    std::vector<Seed> seeds;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            if (in.op != OpRegistry::PHI) continue;
            for (size_t p = 0; p < in.callArgs.size() && p < blk->predecessors.size(); ++p)
                if (in.callArgs[p] != NO_REG)
                    seeds.push_back({ in.rd, in.callArgs[p],
                                      byDepth ? LoopAnalysis::loopDepth(blk->predecessors[p]) : 0 });
        }
    }
    std::stable_sort(seeds.begin(), seeds.end(),
                     [](const Seed& a, const Seed& b) { return a.depth > b.depth; });

    PreferredColors R;
    auto colourOf = [&](VReg d, bool& isXmm) -> int {
        int col = vrInt::get(gprColors, d);
        if (col >= 0) { isXmm = false; return col; }
        isXmm = true;
        return vrInt::get(xmmColors, d);
    };
    auto hint = [](VRegToInt& outMap, VReg w, int col) {
        const size_t wi = w.num();
        if (wi >= outMap.size()) outMap.resize(wi + 1, -1);
        if (outMap[wi] < 0) outMap[wi] = col;   // the deepest edge to reach w wins
    };
    for (VReg d : phiDefs) {
        bool isXmm = false;
        const int col = colourOf(d, isXmm);
        if (col >= 0) hint(isXmm ? R.xmm : R.gpr, d, col);
    }
    for (const Seed& s : seeds) {
        bool isXmm = false;
        const int col = colourOf(s.phi, isXmm);
        if (col < 0) continue;
        auto& outMap = isXmm ? R.xmm : R.gpr;
        const InterferenceQuery& iq = isXmm ? xmmIQ : gprIQ;
        // BFS the edge value's copy chain; hint `col` on every reached vreg, but do
        // not transit through a phi-def (each anchors its own chains).
        if (phiDefs.count(s.arg)) continue;
        VRegList stack{ s.arg };
        VRegSet seen{ s.arg };
        while (!stack.empty()) {
            VReg w = stack.back();
            stack.pop_back();
            if (!skipInterfering || !iq.interferes(w, s.phi)) hint(outMap, w, col);
            else CFG_DEBUG_PRINT("PhiAlignColor", "  v%d not hinted c%d: interferes with phi v%d\n",
                                 static_cast<int>(w.num()), col, static_cast<int>(s.phi.num()));
            const size_t wi = w.num();
            if (wi >= adj.size()) continue;
            for (VReg n : adj[wi]) {
                if (seen.count(n) || phiDefs.count(n)) continue;
                seen.insert(n);
                stack.push_back(n);
            }
        }
    }
    return R;
}

// Callee-saved register save/restore.
//
// For every callee-saved physreg the function writes: a GPR is PUSHed in the
// prologue and POPped in the epilogue; an XMM (x86-64 has no `push xmm`) gets
// a 16-byte, 16-aligned RBP-relative slot, a MOVAPS into it after
// ALLOC_LOCALS and a MOVAPS back before each epilogue marker. Both are
// published on `frameBuilder` for the JIT unwind metadata.
struct CalleeSaveResult {
    int32_t bytesUsed = 0;
};

// The callee-saved physregs the function writes: what the colourer assigned, what
// copy_elim_ssa borrowed as a cycle-break scratch, and what an #asm block names.
static void usedCalleeSavedRegs(CFG& cfg, const VRegToInt& gprColors, const VRegToInt& xmmColors,
                                bool useRsp, std::set<int8_t>& usedCalleeGpr,
                                std::set<int8_t>& usedCalleeXmm) {
    // Collect callee-saved physregs that the colorer mapped into. The colour
    // space covers the full caller-saved + callee-saved file (no reserved
    // scratch in the SSA path); we filter for callee-saved
    // here. Use sets so we don't double-emit if multiple vregs share a
    // physreg.
    for (int c : gprColors) {
        if (c < 0) continue;
        int8_t physreg = x64::gprColorToPhys(c, useRsp);
        if (physreg < 0) continue;
        // RBP is the frame pointer in the default model — saved via the
        // `push rbp` prologue, not as a CSR here. Under frame-pointer
        // omission (6b) RBP is an ordinary callee-saved GPR and IS saved
        // here alongside the others.
        if (physreg == x64::RBP && !cfg.function->useRspAddressing) continue;
        if (x64::isCalleeSaved(physreg)) usedCalleeGpr.insert(physreg);
    }
    // Union in any callee-saved GPR that copy_elim_ssa borrowed
    // earlier (step 7b) as a cycle-break scratch. The IR already
    // references those physregs in the rewritten move group ; the
    // prologue/epilogue must preserve them just like a colorer-assigned
    // CSR (Win64 ABI : callee saves the non-volatile set it modifies).
    // Single source of order + alignment + JIT-unwind metadata.
    for (int8_t r : cfg.function->frameBuilder.gprCsrBorrowedByCopyElim) {
        usedCalleeGpr.insert(r);
    }

#ifdef _WIN32
    for (int c : xmmColors) {
        if (c < 0 || c >= static_cast<int>(x64::NUM_VEC_REGS)) continue;
        int8_t physreg = static_cast<int8_t>(c);   // XMM colour space is identity
        // Win64: XMM6-XMM15 are all callee-saved (16..31 are not). The
        // colorer may land any of XMM6-XMM15 on a body vreg, and
        // every one that's used needs a save/restore around the call.
        if (x64::isXmmCalleeSaved(physreg)) usedCalleeXmm.insert(physreg);
    }
    // Union in any callee-saved XMM that copy_elim_ssa borrowed as
    // a cycle-break scratch (mirror of the GPR case above). Slot
    // allocation + MOVAPS save / restore for these falls out
    // of the same `cursor`/`xmmToSave`/prologue-splice machinery below.
    for (int8_t r : cfg.function->frameBuilder.xmmCsrBorrowedByCopyElim) {
        if (x64::isXmmCalleeSaved(r)) usedCalleeXmm.insert(r);
    }
#else
    (void)xmmColors;  // System V: no callee-saved XMMs.
    (void)usedCalleeXmm;
#endif

    // ASM_BLOCK callee-saved promotion. Every named physreg in an asm block's
    // input / output / clobber masks counts as written by this function :
    //   - The pre-block marshal-COPY writes the named INPUT physreg
    //   - The asm body writes named OUTPUT and CLOBBER physregs
    // The colorer doesn't see these writes (the named physregs come from
    // the payload, not from gprColors/xmmColors vreg assignments) so
    // gprColors won't surface them via the loops above. Walk the IR
    // explicitly to union them in. Same Win64 rule applies : callee-saved
    // GPRs (RBX/RBP/RDI/RSI/R12-R15) and callee-saved XMMs (XMM6-XMM15)
    // get a save/restore around the function ; caller-saved are silently
    // OK to clobber.
    Function* fn = cfg.function;
    if (fn) {
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            for (const auto& I : blk->irBlock->instructions) {
                const AsmBlockPayload* plp = fn->asmPayloadOf(I);
                if (!plp) continue;
                const PhysRegSet pinned = plp->pinned();
                pinned.onlyFile(RegCls::Gpr).forEach([&](VReg r) {
                    const int8_t physreg = static_cast<int8_t>(hwIndex(r));
                    if (physreg == x64::RBP && !fn->useRspAddressing) return;
                    if (x64::isCalleeSaved(physreg)) usedCalleeGpr.insert(physreg);
                });
                uint32_t xmmMaskTrace = 0;
#ifdef _WIN32
                xmmMaskTrace = pinned.fileMask(RegCls::Vec);
                pinned.onlyFile(RegCls::Vec).forEach([&](VReg r) {
                    const int8_t physreg = static_cast<int8_t>(hwIndex(r));
                    if (x64::isXmmCalleeSaved(physreg)) usedCalleeXmm.insert(physreg);
                });
#endif
                if (kAsmDebug) {
                    printf("[asm-debug] csr-promote fn=%s gprMask=0x%x xmmMask=0x%x\n",
                           fn->name.c_str(), pinned.fileMask(RegCls::Gpr), xmmMaskTrace);
                    fflush(stdout);
                }
            }
        }
    }
}

CalleeSaveResult emitCalleeSavedSaveRestore(
    CFG& cfg,
    const VRegToInt& gprColors,
    const VRegToInt& xmmColors,
    bool useRsp,
    int32_t startingOffset)
{
    CalleeSaveResult R;
    std::set<int8_t> usedCalleeGpr, usedCalleeXmm;
    usedCalleeSavedRegs(cfg, gprColors, xmmColors, useRsp, usedCalleeGpr, usedCalleeXmm);
    if (usedCalleeGpr.empty() && usedCalleeXmm.empty()) return R;

    // Allocate the XMM save slots: 16 bytes each, RBP-relative negative
    // offsets continuing from `startingOffset` (which is below the spill
    // slots area and the locals area).
    struct GprSaveInfo { int8_t reg; int32_t offset; };
    struct XmmSaveInfo { int8_t reg; int32_t offset; };
    std::vector<GprSaveInfo> regsToSave;
    std::vector<XmmSaveInfo> xmmToSave;

    int32_t cursor = startingOffset;

    // Stable order: same as the linear-scan allocator so unwind metadata
    // matches whatever the JIT-side code expects.
    static const int8_t calleeSavedOrderGpr[] = {
        x64::RBX, x64::RSI, x64::RDI,
        x64::R12, x64::R13, x64::R14, x64::R15,
    };
    // GPR callee-saves are PUSHed (push order = calleeSavedOrderGpr),
    // NOT stored to RBP-relative slots. They occupy no locals space — the
    // pushes sit between `push rbp` and `sub rsp`. `frameBuilder.gprCsr`
    // becomes the single source of `K` for FrameFinalize's `+8*K` positive-
    // disp shift (StackParam/ParamHome) and for the JIT-unwind
    // UWOP_PUSH_NONVOL codes. XMM CSRs stay RBP-relative MOVAPS at
    // negative disp (Win64 SEH; unaffected by the +8*K geometry).
    std::vector<int8_t> gprPush;
    cfg.function->frameBuilder.gprCsr.clear();
    for (int8_t reg : calleeSavedOrderGpr) {
        if (!usedCalleeGpr.count(reg)) continue;
        gprPush.push_back(reg);
        cfg.function->frameBuilder.pushCsr(reg);
    }
    // 6b — under frame-pointer omission, RBP is an allocatable callee-saved
    // GPR pushed LAST in the CSR sequence (it is intentionally absent from
    // calleeSavedOrderGpr, the default-model frame pointer). Push order and
    // the JIT-unwind UWOP_PUSH_NONVOL codes stay consistent because both
    // derive from frameBuilder.gprCsr. No-op in the default model: RBP is
    // never in usedCalleeGpr there (filtered above).
    if (cfg.function->useRspAddressing && usedCalleeGpr.count(x64::RBP)) {
        gprPush.push_back(x64::RBP);
        cfg.function->frameBuilder.pushCsr(x64::RBP);
    }
#ifdef _WIN32
    // 16-BYTE ALIGNMENT, required by the unwind encoding. Win64 describes an
    // XMM callee-save with UWOP_SAVE_XMM128, whose operand is the slot's offset
    // from the frame base DIVIDED BY 16 -- so a slot that is merely 8-aligned
    // cannot be expressed at all. These were 8-byte slots, which is why the
    // unwind data for any function saving an XMM was wrong (see jit_unwind.cpp).
    //
    // The slot's frame-base offset is `stackSize + rbpOffset` (RBP = RSP +
    // stackSize in both frame models), so alignment depends on stackSize's
    // residue -- and that is DETERMINED, not arbitrary: FrameLayout::finalize
    // rounds to 16 and then adds 8 exactly when interCsrPushCount() is odd. The
    // pushes are recorded immediately above, so the residue is known here.
    const int32_t stackSizeMod16 =
        (cfg.function->frameBuilder.interCsrPushCount() % 2 != 0) ? 8 : 0;
    // Only when there IS an XMM save: with none, the pad aligned nothing and still
    // counted 8 bytes, which FrameLayout::finalize then rounded again -- array.push
    // (three GPR pushes, no XMM) got `sub rsp, 64` where 32 suffices.
    if (!usedCalleeXmm.empty())
        while ((cursor % 16) != stackSizeMod16) cursor += 8;
    // In the ABI's own order and over ALL of it. A private list that stopped at
    // xmm13 silently skipped xmm14/15, which the colourer hands out (k_xmm=16)
    // and #asm can clobber: a Phorm caller's value in xmm14 came back as the
    // callee's.
    for (size_t k = 0; k < x64::NUM_XMM_CALLEE_SAVED; ++k) {
        const int8_t reg = x64::XMM_CALLEE_SAVED[k];
        if (!usedCalleeXmm.count(reg)) continue;
        cursor += 16;   // 16 per slot keeps every subsequent slot aligned too
        xmmToSave.push_back({reg, -cursor});
    }
    if (xmmToSave.size() != usedCalleeXmm.size())
        throw std::runtime_error(
            "emitCalleeSavedSaveRestore: " + std::string(cfg.function->name.c_str())
            + " writes a callee-saved XMM register that has no save slot");
#endif
    (void)regsToSave;  // GPR no longer uses RBP-relative save slots.

    R.bytesUsed = cursor - startingOffset;  // XMM slots only (GPR is pushed)

    // Callee-save state is published on `frameBuilder`: GPR unwind reads
    // `frameBuilder.gprCsr` (push order) and XMM unwind reads
    // `frameBuilder.xmmCsr` ((reg, RBP-offset) pairs), both consumed by
    // `registerJitFunc`. XMM saves remain RBP-relative MOVAPS at concrete
    // offsets -- the offset is computed here (below the spill area) and
    // carried verbatim.
    cfg.function->frameBuilder.xmmCsr.clear();
    for (auto& info : xmmToSave) {
        cfg.function->frameBuilder.pushXmmCsr(info.reg, info.offset);
    }

    // Frame-pointer omission (6b): CSR pushes go at function start (no PUSH
    // RBP to follow — the push-insertion loop's pushPos falls back to 0),
    // pops anchor on the epilogue `ADD RSP` (no MOV RSP,RBP), and the XMM
    // callee-saves become slot-form (Local) so FrameFinalize resolves them
    // RSP-relative — a concrete [RBP+off] would use RBP, which is now an
    // ordinary allocatable GPR.
    const bool frameless = cfg.function && cfg.function->useRspAddressing;
    auto xmmCsrSlot = [](int32_t off) {
        return makeFrameSlot(FrameSlotKind::Local, static_cast<uint32_t>(-off));
    };
    // In a function holding a ymm value the RESTORES are VEX.128
    // (Instr::xmm_csr_move): they run ahead of the exit's vzeroupper. The saves
    // stay legacy MOVAPS -- they run at entry, where the state is clean (every
    // caller vzerouppers before a call), and the JIT's unwind verifier reads
    // their encoding as the prologue's UWOP_SAVE_XMM128.
    const bool ymmFn = cfg.function && cfg.function->holdsWideVectors();
    auto xmmCsrMove = [ymmFn](Instruction i) { return Instr::xmm_csr_move(i, ymmFn); };

    BasicBlock* entryBlock = cfg.function->entryBlock;
    if (entryBlock) {
        auto& instrs = entryBlock->instructions;
        // GPR pushes go right after `PUSH_R RBP` (before SUB_RI RSP), in push
        // order. RSP drops 8*K here; FrameFinalize's StackParam/ParamHome
        // shift and the K-odd alignment compensation account for it.
        if (!gprPush.empty()) {
            size_t pushPos = 0;
            for (size_t i = 0; i < instrs.size(); ++i) {
                if (instrs[i].op == Op::PUSH_R && instrs[i].rs1 == physGpr(x64::RBP)) {
                    pushPos = i + 1; break;
                }
            }
            InstrVec pushInstrs;
            for (int8_t reg : gprPush) {
                Instruction p = Instr::push_r(physGpr(reg));
                p.setFlag(FLAG_PROLOGUE_SAVE);
                pushInstrs.push_back(p);
            }
            instrs.insert(instrs.begin() + pushPos,
                          pushInstrs.begin(), pushInstrs.end());
        }
        // XMM saves stay RBP-relative, after ALLOC_LOCALS.
        if (!xmmToSave.empty()) {
            size_t xmmPos = 0;
            for (size_t i = 0; i < instrs.size(); ++i) {
                if (instrs[i].op == OpRegistry::ALLOC_LOCALS) { xmmPos = i + 1; break; }
            }
            // MOVAPS: all 128 bits, which is what Win64 obliges a callee to
            // preserve. A MOVSD kept 64, and its reload ZEROED the other 64, so a
            // caller holding a vector in xmm6-15 (C++ calling JIT code) lost the
            // upper half whether or not this function ever wrote it. The slot is
            // 16-aligned (above), so the aligned form is safe -- and faults
            // loudly if that alignment ever drifts.
            InstrVec xmmSaves;
            for (auto& info : xmmToSave) {
                Instruction save = frameless
                    ? Instr::movaps_mr_slot(xmmCsrSlot(info.offset), physVec(info.reg))
                    : Instr::movaps_mr(physGpr(x64::RBP), info.offset, physVec(info.reg));
                save.setFlag(FLAG_PROLOGUE_SAVE);
                xmmSaves.push_back(save);
            }
            instrs.insert(instrs.begin() + xmmPos, xmmSaves.begin(), xmmSaves.end());
        }
    }

    // Epilogue: XMM restores BEFORE the deallocation, GPR pops AFTER it
    // (reverse push order). RBP model anchors on `MOV_RR RSP, RBP` (pops land
    // between it and `pop rbp`); frameless anchors on the epilogue `ADD RSP`
    // (RSP back above the pushes after it) — XMM restores stay before the
    // ADD while RSP is still at the post-prologue position, slot-form so they
    // resolve RSP-relative.
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& instrs = blk->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            const auto& instr = instrs[i];
            const bool rbpEpilogue = (instr.op == Op::MOV_RR &&
                                      instr.rd == physGpr(x64::RSP) && instr.rs1 == physGpr(x64::RBP));
            const bool flatEpilogue = (frameless && instr.op == Op::ADD_RI &&
                                       instr.rd == physGpr(x64::RSP));
            if (!rbpEpilogue && !flatEpilogue) continue;
            InstrVec xmmRestores;
            for (auto it = xmmToSave.rbegin(); it != xmmToSave.rend(); ++it) {
                xmmRestores.push_back(xmmCsrMove(frameless
                    ? Instr::movaps_rm_slot(physVec(it->reg), xmmCsrSlot(it->offset))
                    : Instr::movaps_rm(physVec(it->reg), physGpr(x64::RBP), it->offset)));
            }
            instrs.insert(instrs.begin() + i, xmmRestores.begin(), xmmRestores.end());
            i += xmmRestores.size();   // i now indexes the dealloc op
            InstrVec popInstrs;
            for (auto it = gprPush.rbegin(); it != gprPush.rend(); ++it) {
                popInstrs.push_back(Instr::pop_r(physGpr(*it)));
            }
            instrs.insert(instrs.begin() + i + 1, popInstrs.begin(), popInstrs.end());
            i += popInstrs.size();
        }
    }

    return R;
}

// When the colourer can't find a
// callee-saved colour for a live-across-clobber vreg (callee-saved
// budget exhausted), it picks a caller-saved colour and adds the vreg
// to `spillAroundCall`. This helper walks every instruction that the
// `inphorm::operandConstraints(I).gprClobbers` query reports
// clobbers — full-clobber CALL/CALL_INDIRECT/DROP/CORO_YIELD AND the
// partial clobberers IDIV/UDIV/IMOD/UMOD (RAX|RDX) and SHL/SHR/SAR/
// ROL/ROR by-reg (RCX) — and emits SPILL/RELOAD around it for the
// vregs whose colour MAPS TO a physreg in that op's specific clobber
// set -- not every vreg in spillAroundCallGpr around every CALL -- so IDIV doesn't
// drag a vreg holding RBX (callee-saved or unaffected caller-saved like R8/R9)
// through a useless SPILL/RELOAD pair.
//
// Runs BEFORE RegRewrite so the SPILL/RELOAD ops still see the vreg
// names; RegRewrite then converts both the surrounding code and our
// new ops to physregs uniformly. SpillLower converts the SPILL/RELOAD
// to MOV_MR/MOV_RM with concrete RBP offsets.
//
// Slot allocation: one slot per spilled vreg (not per clobber site),
// continuing the slot ID space that BeladySpiller used. Returns the
// next free slot ID so the caller can size the slot area.
struct SpillAroundCallResult {
    int32_t nextSlotId = 0;
    // How many SPILL/RELOAD pairs we emitted around partial clobberers
    // (IDIV/IMOD/UDIV/UMOD, shifts/rotates) -- i.e. NOT
    // CALL/CALL_INDIRECT/DROP/CORO_YIELD; a test asserts on it. One increment per
    // (instr, vreg) wrap, so a single IDIV spilling N vregs around it contributes N here.
    size_t partialClobberWraps = 0;
    // Total SPILL/RELOAD pairs emitted across ALL clobberers (full-clobber
    // calls + partial clobberers). Zero iff the pass did NOT mutate the IR --
    // the precise signal for whether the post-pass liveness invalidate is
    // needed (a spurious invalidate forces a redundant liveness rebuild).
    size_t spillsInserted = 0;
};

SpillAroundCallResult emitSpillAroundCall(
    CFG& cfg,
    AnalysisManager& am,
    const BitVector& spillAroundCallGpr,
    const BitVector& spillAroundCallXmm,
    const VRegToInt& gprColors,
    const VRegToInt& xmmColors,
    const VRegToInt& maskColors,
    bool useRsp,
    int32_t nextSlotId)
{
    SpillAroundCallResult R;
    R.nextSlotId = nextSlotId;

    // A value wider than an xmm is bracketed at every ABI call whatever colouring
    // flagged (see considerVReg below), so a function holding one always takes the walk.
    const bool hasYmm = cfg.function && cfg.function->holdsWideVectors();
    // Likewise a mask, whose every register is caller-saved: a function holding one walks.
    const bool holdsMasks = cfg.function && cfg.function->holdsMasks;
    if (!spillAroundCallGpr.any() && !spillAroundCallXmm.any() && !holdsMasks && !hasYmm) {
        return R;
    }
    // Allocate one slot per spilled vreg.
    VRegMap<int32_t> slotOf;
    auto getSlot = [&](VReg v) -> int32_t {
        auto it = slotOf.find(v);
        if (it != slotOf.end()) return it->second;
        int32_t s = R.nextSlotId++;
        slotOf[v] = s;
        return s;
    };

    // Per-clobbering-instr: which vregs cross it AND need spill/reload.
    auto live = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!live) return R;
    const RegionalLivenessResult* regional = live->regionalIfEnabled(cfg, am);

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& instrs = blk->irBlock->instructions;
        // Walk in reverse so insertions don't disturb our index.
        for (size_t i = instrs.size(); i-- > 0; ) {
            const inphorm::ImplicitOperands C =
                inphorm::implicitOperands(instrs[i].core());
            PhysRegSet gprClobbers = C.defs.onlyFile(RegCls::Gpr);
            PhysRegSet xmmClobbers = C.defs.onlyFile(RegCls::Vec);
            // Every k register at whatever destroys the file (an #asm block names none).
            const PhysRegSet maskClobbers =
                holdsMasks && InstrAccess::clobbersMaskFile(instrs[i].op)
                    ? x64::kCallerSavedRegs.onlyFile(RegCls::Mask) : C.defs.onlyFile(RegCls::Mask);
            // A VZEROUPPER clobbers no register, only every ymm upper half (an #asm block's too).
            const bool ymmUpper = hasYmm && InstrAccess::clobbersYmmUpperHalves(cfg.function, instrs[i]);
            if (gprClobbers.empty() && xmmClobbers.empty() && maskClobbers.empty() && !ymmUpper)
                continue;
            // `implicitOperands` answers per OPCODE, so a CALL reads as
            // clobbering the whole caller-saved set. Narrow it to what this
            // CALLEE really writes (siteClobbers: its mask plus the argument
            // marshal, the colourer's own answer), or the membership rule below
            // brackets values that provably survive the call -- the IPA-RA win
            // (gcc's IPA-RA holds values in r8-r11 across the call with no
            // save/restore). Without the marshal (bitset_selftest, SysV -O0):
            // `seen`, live in RDI across `len(&b)`, got no save/restore and the
            // marshal overwrote it with `&b`.
            if (InstrAccess::isFullClobberCall(instrs[i].op))
                xmmClobbers = xmmClobbers & siteClobbers(cfg.function, instrs[i], am, RegCls::Vec);
            if (!gprClobbers.empty()) {
                const PhysRegSet real = InstrAccess::isFullClobberCall(instrs[i].op)
                    ? gprClobbers & siteClobbers(cfg.function, instrs[i], am, RegCls::Gpr) : gprClobbers;
                static const bool dropMaskTrace = kDropMaskTrace.asBool();
                if (dropMaskTrace) {
                    const CallableInfo* ct = instrs[i].callTarget();
                    const bool dtorCall = instrs[i].op == OpRegistry::CALL && ct &&
                        (ct->name == sym::KW_DESTRUCTOR ||
                         std::strncmp(ct->mangledName.c_str(), "__dtor_", 7) == 0);
                    const Function* body = linkedFunction(ct);
                    if (dtorCall)
                        std::fprintf(stderr, "[drop-mask] call fn='%s' callee='%s' linked=%d computed=%d mask=0x%04x abi=0x%04x narrowed=%d\n",
                                     cfg.function ? cfg.function->name.c_str() : "?",
                                     ct ? ct->mangledName.c_str() : "", (int)(body != nullptr),
                                     (int)(body && body->clobberMaskComputed),
                                     body ? body->clobberMask.fileMask(RegCls::Gpr) : 0u,
                                     gprClobbers.fileMask(RegCls::Gpr), (int)(real != gprClobbers));
                }
                gprClobbers = real;
                if (gprClobbers.empty() && xmmClobbers.empty() && maskClobbers.empty() && !ymmUpper)
                    continue;
            }

            const bool abiCall = InstrAccess::clobbersCallerSavedVectors(instrs[i]);
            VRegList spillVregs;
            auto considerVReg = [&](VReg vr) {
                // Membership is read off the FINISHED allocation: this value is
                // live across this clobberer, and its colour is a register this
                // clobberer really destroys. Both facts are already here and
                // neither can go stale.
                //
                // A `spillAroundCall.test(vr)` gate would be filled during
                // colouring, so correct only if COMPLETE, which relies on the
                // across-call reseed having run after the last insertion that
                // extends a range across a call. The failure mode is a value
                // sitting in a volatile across a call with nothing bracketing
                // it. gcc does not rely on that either: `caller-save.cc` runs
                // over the final allocation and brackets the calls a value
                // actually crosses.
                int cval = (static_cast<size_t>(vr.num()) < gprColors.size())
                            ? gprColors[vr.num()] : -1;
                if (cval >= 0) {
                    const int8_t p = x64::gprColorToPhys(cval, useRsp);
                    if (p >= 0 && gprClobbers.contains(physGpr(p))) spillVregs.push_back(vr);
                    return;
                }
                // Mask colour c is k(c+1); every k register is caller-saved.
                const int kval = (static_cast<size_t>(vr.num()) < maskColors.size())
                            ? maskColors[vr.num()] : -1;
                if (kval >= 0) {
                    if (maskClobbers.contains(physMask(kval + 1))) spillVregs.push_back(vr);
                    return;
                }
                int xval = (static_cast<size_t>(vr.num()) < xmmColors.size())
                            ? xmmColors[vr.num()] : -1;
                if (xval < 0) return;
                // XMM colour space is the identity: colour IS the physreg.
                if (xmmClobbers.contains(physVec(xval))) {
                    spillVregs.push_back(vr);
                    return;
                }
                // A value wider than an xmm survives an ABI call in NO register:
                // Win64 preserves only the low 128 bits of xmm6-15 (SysV none of
                // them), so its upper half is the callee's to destroy wherever it
                // lives. An instruction that clobbers the whole caller-saved XMM set
                // is exactly an ABI call boundary (CALL / DROP / CORO_YIELD). A
                // VZEROUPPER destroys the same upper halves and nothing else.
                if ((abiCall || ymmUpper) && cfg.function && widerThanXmm(cfg.function->typeOf(vr).bytes)) {
                    spillVregs.push_back(vr);
                    return;
                }
                if (abiCall)
                    if (const char* name = constraintTraceFn(cfg.function))
                        fprintf(stderr, "[BRACKET] %s v%u in %s across %s:%zu: not saved, the site "
                                        "clobbers only %s\n",
                                name, static_cast<unsigned>(vr.num()), x64::xmmName(static_cast<int8_t>(xval)),
                                blockId(blk.get()).c_str(), i, regSetText(xmmClobbers).c_str());
            };
            forEachLiveAcross(*live, regional, blk.get(), i, considerVReg);
            if (spillVregs.empty()) continue;
            if (const char* name = constraintTraceFn(cfg.function)) {
                std::string saved;
                for (VReg v : spillVregs) saved += " v" + std::to_string(v.num());
                fprintf(stderr, "[BRACKET] %s saved and restored across %s:%zu `%s`:%s (site clobbers %s)\n",
                        name, blockId(blk.get()).c_str(), i, renderInstr(instrs[i]).c_str(), saved.c_str(),
                        regSetText(gprClobbers | xmmClobbers | maskClobbers).c_str());
            }
            R.spillsInserted += spillVregs.size();  // IR is about to be mutated

            // Log + count when a SPILL/RELOAD
            // pair brackets a partial clobberer (IDIV / IMOD / UDIV / UMOD /
            // shift / rotate); a test asserts the partial-
            // clobberer subset on a tight-k_gpr scenario.
            const Op op = instrs[i].op;
            const bool isFullClobber = isCallOp(op) || op == OpRegistry::CORO_YIELD;
            if (!isFullClobber) {
                R.partialClobberWraps += spillVregs.size();
                CFG_DEBUG_PRINT("SpillAroundCall",
                    "  spill around partial clobberer: fn=%s op=%d "
                    "clobbers=0x%x nvregs=%zu\n",
                    cfg.function ? cfg.function->name.c_str() : "?",
                    static_cast<int>(op), gprClobbers.fileMask(RegCls::Gpr),
                    spillVregs.size());
            }

            // Emit RELOAD instructions immediately after the call.
            // CRITICAL: thread the FP class flag. After RegRewrite a spill/
            // reload operand is a bare physreg index (0..15), shared between
            // the GPR and XMM files — so an XMM value spilled as a class-less
            // SPILL/RELOAD is lowered by SpillLower as a *GPR* MOV_MR/MOV_RM at
            // that index (e.g. R7 instead of XMM7), storing/reloading garbage
            // and losing the real double across the call's caller-saved
            // clobber. An XMM-coloured value is an XMM value, so emit it via the
            // factory's fp=true path (→ MOVSD_MR/MOVSD_RM, or a vector move).
            InstrVec reloadInstrs;
            reloadInstrs.reserve(spillVregs.size());
            for (VReg vr : spillVregs)
                reloadInstrs.push_back(Instr::reload(vr, getSlot(vr)));
            instrs.insert(instrs.begin() + i + 1,
                          reloadInstrs.begin(), reloadInstrs.end());

            // Emit SPILL instructions immediately before the call.
            InstrVec spillInstrs;
            spillInstrs.reserve(spillVregs.size());
            for (VReg vr : spillVregs)
                spillInstrs.push_back(Instr::spill(vr, getSlot(vr)));
            instrs.insert(instrs.begin() + i,
                          spillInstrs.begin(), spillInstrs.end());
        }
    }

    return R;
}

// How far below RBP the code still reaches into the locals area IRGen reserved: the deepest
// byte of any slot-form Local access ([RBP - N + off] reaches byte N - off), of a parameter home
// (its displacement was fixed below the locals when it was claimed), of an #asm block's `local`
// (baked [rbp + disp]), and of a slot a suspend point exposes to the frame destructor, which
// reads it from outside this function. Every other frame access is slot-form
// (verifyNoConcreteRbpGprAccess), so a byte past this is not read or written by anything.
struct LocalsReach {
    int64_t deepest = 0;
    size_t accesses = 0;
};
static LocalsReach localsReach(const CFG& cfg) {
    LocalsReach r;
    const Function* fn = cfg.function;
    if (!fn) return r;
    auto reach = [&](int64_t byte) { r.deepest = std::max(r.deepest, byte); ++r.accesses; };
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const auto& in : blk->irBlock->instructions) {
            if (const std::optional<SlotAddr> sa = slotAddress(in)) {
                const FrameSlotKind kind = frameSlotKind(sa->slot);
                const uint32_t idx = frameSlotIndex(sa->slot);
                if (kind == FrameSlotKind::Local)
                    reach(static_cast<int64_t>(idx) - sa->offset);
                else if (kind == FrameSlotKind::ParamHome && idx < fn->frameBuilder.paramHome.size())
                    reach(-static_cast<int64_t>(fn->frameBuilder.paramHome[idx].rbpDisp));
            }
            if (const AsmBlockPayload* pl = fn->asmPayloadOf(in))
                for (const auto& e : pl->instructions)
                    if (e.hasFlag(FLAG_FRAME_SLOT) && e.disp < 0) reach(-static_cast<int64_t>(e.disp));
        }
    }
    if (fn->alignedLocalsReach > 0) reach(fn->alignedLocalsReach);
    for (const auto& sp : fn->suspendPoints)
        for (const auto& ls : sp.liveSlots)
            if (ls.stackOffset < 0) reach(-static_cast<int64_t>(ls.stackOffset));
    return r;
}

// Pre-coloring lowering of overflow call arguments. The x64 ABI passes args 1-4 in registers and args 5+ on
// the stack. Until CC-lowering runs (deferred to post-allocator for the SSA
// path), a CALL still carries ALL its arg vregs as operands, so a high-arity
// call presents an N-wide clique to the chordal colourer (all N args live AT
// the CALL). That clique is uncolourable for N + live-across > k even though
// only <=4 of those args truly need registers (a 12-arg FFI call with 3 resident
// params is 15 > k_gpr=14).
//
// Here we emit the overflow args' outgoing-stack stores up front (mirroring
// CCLowering's overflow block exactly: `MOV/MOVSD [RSP+SHADOW+(idx-4)*8],
// argVreg`), trim callArgs to the <=4 register args, record numStackArgs, and
// mark the CALL so the post-pipeline CCLowering emits only the register-arg
// COPYs and does not re-process / clobber numStackArgs. After this each
// overflow arg is compute->store->dead (a brief live range), so the colourer
// only ever sees <=4 register-arg operands live at the CALL. No physregs are
// introduced (stores target [RSP+fixed], args stay vregs), so the "no
// physregs before allocation" invariant holds. SSA-path only: the legacy
// linear-scan allocator spills freely and never hits the clique, and runs its
// CCLowering pre-allocation, so the flag is never set there.
static size_t lowerCallOverflowArgsSsa(CFG& cfg, [[maybe_unused]] TypeRegistry& types) {
    [[maybe_unused]] Function* fn = cfg.function;   // Win64 branch: isXmmVirtual
#ifdef _WIN32
    const size_t numRegSlots = static_cast<size_t>(x64::NUM_PARAM_REGS);
#endif
    size_t lowered = 0;   // # calls whose overflow args were spilled (IR mutated)
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& instrs = blk->irBlock->instructions;
        InstrInsertions stores;   // each call's stack-argument stores, before the call
        for (size_t at = 0; at < instrs.size(); ++at) {
            Instruction& instr = instrs[at];
            const bool isCall = isCallOp(instr.op);
#ifdef _WIN32
            const bool hasStackArg = instr.callArgs.size() > numRegSlots;
#else
            // Not the argument count: a by-value object of more than 16 bytes goes on the stack
            // with a single argument, and its pointer then stays a use of the temporary it was
            // staged from until cc_lowering, after colouring -- the address is computed into a
            // register for nothing and the temporary keeps its frame slot (vec3_args' fwd_n:
            // three dead LEAs, 144 bytes of locals per call). Seven doubles, conversely, all go
            // in registers.
            const bool hasStackArg = isCall && !instr.hasFlag(FLAG_CALL_OVERFLOW_LOWERED) &&
                                     callHasStackArg(instr, types);
#endif
            if (isCall && hasStackArg && !instr.hasFlag(FLAG_CALL_OVERFLOW_LOWERED)) {
#ifdef _WIN32
                // Win64: positional. Args past NUM_PARAM_REGS spill in source
                // order to [RSP + SHADOW + (idx - numRegSlots)*8].
                const size_t numOverflow = instr.callArgs.size() - numRegSlots;
                for (size_t idx = numRegSlots; idx < instr.callArgs.size(); ++idx) {
                    VReg argReg = instr.callArgs[idx];
                    if (argReg == NO_REG) continue;
                    const int32_t slotDisp = static_cast<int32_t>(
                        x64::SHADOW_SPACE_SIZE + (idx - numRegSlots) * 8);
                    const bool isXmm = InstrAccess::isXmmVirtual(argReg, fn);
                    // Through the BUILDERS, not field-by-field: Instr::movsd_mr's
                    // op fixes rs1 as XMM. Assembling the four fields by hand once
                    // yielded an XMM store that read as a GPR store: `movsd
                    // [rsp+32], xmm3` was checked against gpr[3] and reported as RBX.
                    stores.emplace_back(at, isXmm ? Instr::movsd_mr(physGpr(x64::RSP), slotDisp, argReg)
                                                  : Instr::mov_mr(physGpr(x64::RSP), slotDisp, argReg, 8));
                }
                instr.callArgs.resize(numRegSlots);
                instr.setNumStackArgs(static_cast<uint32_t>(numOverflow));
#else
                // SysV: place every argument with cc_lowering's classifier (classifyCallArgs ->
                // sysv::fillArgClass, the one IRGen staged MEMORY arguments by), so this pass,
                // IRGen and cc_lowering cannot disagree about where an argument lands -- three
                // sites deciding it independently is what once put a pointer on top of a staged
                // copy. It must see the types, not just int/FP: an aggregate of more than 8 bytes
                // still unsplit here travels BY VALUE on the stack (MEMORY class, or a register
                // pair whose registers ran out), and IRGen has already copied it into the
                // outgoing area. Its vreg is the pointer to the source, so it is neither stored
                // (that would overwrite the copy's first eightbyte) nor kept; only its slots count.
                //
                // Deferring such calls whole to cc_lowering instead left every argument live AT the
                // call: an 18-argument call with string_view parameters was an 18-wide clique
                // against k=15, which no colouring satisfies and the allocator's recovery could only
                // churn on until its round budget ran out.
                x64::AbiArgClass cls[64];
                x64::AbiArgPlacement loc[64];
                const size_t n = instr.callArgs.size();
                if (n > 64)
                    throw std::runtime_error("lowerCallOverflowArgsSsa: >64 arguments unsupported");
                const size_t nClassify = classifyCallArgs(instr, types, cls, loc);
                // A call whose classified list is not its operand list (a hidden argument
                // classified but absent from callArgs) is left whole to cc_lowering, which
                // handles that shape: the compaction below pairs the two lists by position.
                if (nClassify != n) continue;
                size_t w = 0, numStackSlots = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (loc[i].reg >= 0) {              // register arg -> keep (compact)
                        instr.callArgs[w++] = instr.callArgs[i];
                        continue;
                    }
                    numStackSlots += loc[i].stackSlots > 1 ? loc[i].stackSlots : 1u;
                    if (loc[i].stackSlots > 0) continue;   // object already staged by IRGen
                    VReg argReg = instr.callArgs[i];   // stack arg -> spill to its slot
                    if (argReg == NO_REG) continue;
                    const int32_t slotDisp = static_cast<int32_t>(
                        x64::SHADOW_SPACE_SIZE + loc[i].stackOrd * 8);
                    // Through the builders: Instr::movsd_mr's op fixes rs1 as XMM.
                    stores.emplace_back(at, loc[i].isFP
                        ? Instr::movsd_mr(physGpr(x64::RSP), slotDisp, argReg)
                        : Instr::mov_mr(physGpr(x64::RSP), slotDisp, argReg));
                }
                instr.callArgs.resize(w);
                // SLOTS, as cc_lowering counts them: the interpreter's FFI marshal copies
                // numStackArgs eightbytes, and a by-value object occupies stackSlots of them.
                instr.setNumStackArgs(static_cast<uint32_t>(numStackSlots));
#endif
                instr.setFlag(FLAG_CALL_OVERFLOW_LOWERED);
                ++lowered;
            }
        }
        // A block that gained no store keeps its instruction storage. Inserting
        // RELOCATES it, so every raw `const Instruction*` a cached analysis
        // holds into it dangles -- and the caller invalidates on a NONZERO
        // return. Rebuilding the buffers of a function that lowered nothing
        // therefore left those pointers stale with no invalidation behind them:
        // MemoryLocation::rootDef inside a cached MemorySSAResult, read back by
        // alias() from both LoadCSE and StoreToLoad later in the same pipeline
        // (ASan heap-use-after-free, profile_selftest at -O2). The in-place
        // edits of a call happen only on the lowering path, which is counted.
        insertAtPositions(instrs, stores);
    }
    return lowered;
}

// Address-mode folding. Pre-RA, strict-SSA step that
// folds an x86 SIB address computation into the load that consumes it:
//
//   vS = SHL_RI  vIdx, k          (k in 0..3)   |  vS = IMUL_RI vIdx, c  (c in {1,2,4,8})
//   vA = ADD_RR  vBase, vS        (commutative)
//   vL = MOV_RM  [vA + disp]      (rs2 == NO_REG)
//     ⇒  vL = MOV_RM [vBase + vIdx*scale + disp]   (rs1=vBase, rs2=vIdx, scale)
//
// and NOPs vA and vS. This is the single highest-reach codegen win (every
// array/buffer/field index load), and being pre-RA it also kills the vA/vS
// vregs → less register pressure. Why a pass and not a peephole: it needs
// whole-function single-use analysis (the three ops need not be adjacent) and
// it changes register pressure, so it must run before allocation; strict SSA
// makes the def-use exact.
//
// Correctness guard: only fold when the scaling op is 64-bit (size 8/0). Pointer
// arithmetic is 64-bit, so `vIdx<<k` was computed in 64 bits ⇒ the SIB's
// `idx₆₄*scale` reproduces it exactly (a 32-bit scale would risk upper-bit
// mismatch). disp/size/flags of the load are preserved.

// x86 effective-address descriptor: [base + index*scale + disp].
struct AddrMode {
    VReg base = NO_REG;
    VReg index = NO_REG;
    int  scale = 1;
    long long disp = 0;
    bool valid = true;
};

// A value we USE as a register operand (not decompose) lands in base, then
// index (scale 1). A third register term doesn't fit x86's one-base/one-index
// form → invalid.
inline void amAddLeaf(AddrMode& am, VReg v) {
    if (v == NO_REG) {
        CFG_DEBUG_PRINT("AddrModeFold", "    amAddLeaf NO_REG -> invalid\n");
        am.valid = false; return;
    }
    if (am.base == NO_REG) {
        am.base = v;
        CFG_DEBUG_PRINT("AddrModeFold", "    amAddLeaf v%u -> base\n", v.num());
    } else if (am.index == NO_REG) {
        am.index = v; am.scale = 1;
        CFG_DEBUG_PRINT("AddrModeFold", "    amAddLeaf v%u -> index (scale=1)\n", v.num());
    } else {
        CFG_DEBUG_PRINT("AddrModeFold",
            "    amAddLeaf v%u -> INVALID (base=v%u index=v%u already taken)\n",
            v.num(), am.base.num(), am.index.num());
        am.valid = false;
    }
}

// `canConsume` is false once the walk has crossed a node with more than one use.
// Such a node can still be DECOMPOSED -- the address mode is rebuilt from its
// leaves, which is value-identical -- but it must not be DELETED, because its
// other users still need it. Nothing below it may be deleted either, since it
// keeps referencing them. See the note on the multi-use gate in amMatchAddr.
void amMatchIndex(VReg v, int scale, AddrMode& am, const SsaDefUse& du,
                  std::vector<Instruction*>& consumed, ScalarEvolution* sev,
                  bool canConsume);

// Bounded count of "register leaves" the greedy amMatchAddr recursion
// would generate for subtree `v`. Used by the ADD_RR case to decide
// whether recursing further would oversubscribe the 2-slot
// [base + index] x86 memory operand. On overflow the caller uses
// rs1/rs2 directly as leaves, preserving the outer fold but not chasing
// deeper. Follows the same single-use / depth guard as amMatchAddr, and
// mirrors its case set so estimates match the real decomposition.
inline int amCountLeaves(VReg v, const SsaDefUse& du, int depth) {
    if (depth > 8 || !x64::isVirtualReg(v)) return 1;
    auto di = du.defOf.find(v);
    if (di == du.defOf.end() || du.uses(v) != 1) return 1;
    Instruction* d = di->second;
    switch (d->op) {
        case Op::COPY: case Op::MOV_RR:
            if (d->isRdFP() || !x64::isVirtualReg(d->rs1)) return 1;
            return amCountLeaves(d->rs1, du, depth + 1);
        case Op::MOV_RI:
            return 0;                              // folded into disp
        case Op::ADD_RI: case Op::SUB_RI:
            if (!x64::isVirtualReg(d->rs1)) return 1;
            return amCountLeaves(d->rs1, du, depth + 1);
        case Op::SHL_RI: case Op::IMUL_RI:
            return 1;                              // one scaled index term
        case Op::ADD_RR: {
            if (!x64::isVirtualReg(d->rs1) || !x64::isVirtualReg(d->rs2)) return 1;
            int a = amCountLeaves(d->rs1, du, depth + 1);
            int b = amCountLeaves(d->rs2, du, depth + 1);
            return a + b;
        }
        case Op::LEA_R: {
            if (!x64::isVirtualReg(d->rs1)) return 1;
            int a = amCountLeaves(d->rs1, du, depth + 1);
            if (d->rs2 != NO_REG) a += 1;         // index term
            return a;
        }
        default:
            return 1;
    }
}


// Recursively decompose the address value `v` into `am`, recording the
// single-use address-arithmetic instructions consumed (so the caller can NOP
// them). Recurses only THROUGH single-use virtual defs — those are safe to
// remove; anything multi-use / unknown is a leaf register operand. This is the
// LLVM SelectAddr / GCC address-legalization shape: one recursive walk that
// folds adds into the displacement, picks up one scaled index and one base, and
// bails to a leaf when the expression won't fit. 64-bit guard on add/scale so
// the folded SIB reproduces the original 64-bit pointer math exactly.
void amMatchAddr(VReg v, AddrMode& am, const SsaDefUse& du,
                 std::vector<Instruction*>& consumed, ScalarEvolution* sev, int depth,
                 bool canConsume) {
    if (!am.valid) return;
    if (depth > 8 || !x64::isVirtualReg(v)) { amAddLeaf(am, v); return; }
    auto di = du.defOf.find(v);
    if (di == du.defOf.end()) { amAddLeaf(am, v); return; }
    // MULTI-USE: decompose, but stop CONSUMING.
    //
    // Consuming means deleting, so a node with other users may not be consumed.
    // But DECOMPOSING is a separate question: the address mode is rebuilt from
    // this node's leaves, which computes the same address, and the node stays
    // behind for its other users. If they all end up folding too, it dies to DCE.
    //
    // This is worth the walk because taking a shared `shl h, 2` as a scale-1
    // index costs a `mov` + `shl` AND gives up the SIB scale, where decomposing
    // yields `[base + h*4]` for free (`keys[h]` and `vals[h]` sharing one shift).
    //
    // Once crossed, canConsume stays false for the whole subtree: the surviving
    // node still references its operands, so none of them may be deleted either.
    //
    // NARROWED TO A SHARED SCALE: relaxing for EVERY node regresses matmul_tiled
    // (+6.35%), because decomposing an add or lea keeps its leaves live to gain
    // nothing -- the SIB's base/index slots can already hold the computed value.
    // A SHIFT is different: the SIB scales for free, so a shared `shl idx, 2`
    // taken as a leaf costs the shift AND the scale, and decomposing it removes
    // real work rather than relocating it.
    // AND ONLY WHEN THE SHIFT'S SOURCE IS LIVE ANYWAY. Decomposing replaces a use
    // of the shifted value with a use of its SOURCE, so if that source had no
    // other user its live range now stretches to here -- one more value live
    // across the loop, which is a spill in an already-tight body. Requiring the
    // source to have another use makes the decomposition free by construction,
    // the same way narrowUsesSkipExtension's loop-phi gate does, and avoids
    // needing liveness that is not built at this point in the pipeline.
    if (du.uses(v) != 1) {
        static const bool relax = kFoldMultiUse.asBool();
        const Instruction* dd = di->second;
        const bool sharedScale = dd->op == Op::SHL_RI && dd->imm >= 1 && dd->imm <= 3 &&
                                 (dd->size == 8 || dd->size == 0);
        bool srcLiveAnyway = sharedScale && x64::isVirtualReg(dd->rs1) && du.uses(dd->rs1) > 1;
        // `du.uses(src) > 1` is a PROXY for "decomposing does not add a live value",
        // and it misses the case where the shift's source is single-use: there
        // the source REPLACES the shift as the live value rather than joining
        // it, so the count is unchanged. That is the shape a value-form index
        // widen produces -- `movx vW, j` feeding one `shl vS, vW, 2` that two
        // memory ops share -- where a missed fold materializes `mov r9, r8 ;
        // shl r9, 2` and gives up the SIB scale.
        //
        // Gated separately from `fold-multi-use` because the proxy is sensitive
        // on matmul_tiled, so this narrower relaxation has to answer to that
        // kernel on its own.
        static const bool srcSingleUse = kFoldMultiUseSrc1.asBool();
        if (srcSingleUse && sharedScale && !srcLiveAnyway &&
            x64::isVirtualReg(dd->rs1) && du.uses(dd->rs1) == 1)
            srcLiveAnyway = true;
        // A shared COPY is transparent, and refusing it hides the shl BEHIND it.
        //
        // The test above asks for a shared SHL, so a multi-use node that is a
        // plain copy OF a shl stops the walk one link early and the address is
        // taken as a scale-1 leaf -- the shl then has to be materialized (`mov v106,
        // v97` feeding both the load and the store of `a[j]`: one address computed
        // two ways).
        //
        // Following a copy cannot add a live value: it replaces a use of the
        // copy with a use of its SOURCE, which is necessarily live already for
        // the copy to exist, and the copy itself then dies.
        // ONLY WHEN A SCALING SHIFT IS BEHIND IT. Following a shared copy to see
        // whatever happens to be there is the BROAD relaxation this gate already
        // rejects: it exposes an ADD/LEA whose decomposition oversubscribes the
        // two-slot SIB, so the add gets MATERIALIZED instead of folded
        // (`cmp byte [r9 + rbx]` becoming `add rbx, r11 ; cmp byte [rbx]`).
        // A shift is the case that pays, because the SIB scales for free. So walk
        // the copy chain and require a scaling SHL at the end of it.
        static const bool copyThrough = kFoldMultiUseCopy.asBool();
        bool sharedCopy = false;
        if (copyThrough && !dd->isRdFP() && InstrAccess::virtualCopySource(*dd) != NO_REG) {
            VReg probe = dd->rs1;
            for (int hop = 0; hop < 4 && x64::isVirtualReg(probe); ++hop) {
                auto pd = du.defOf.find(probe);
                if (pd == du.defOf.end()) break;
                const Instruction* p = pd->second;
                if (VReg s = InstrAccess::virtualCopySource(*p); s != NO_REG) { probe = s; continue; }
                sharedCopy = (p->op == Op::SHL_RI && p->imm >= 1 && p->imm <= 3 &&
                              (p->size == 8 || p->size == 0));
                break;
            }
        }
        if (!relax || (!sharedScale && !sharedCopy) ||
            (sharedScale && !srcLiveAnyway)) { amAddLeaf(am, v); return; }
        canConsume = false;
    }
    Instruction* d = di->second;
    // Consuming == deleting. Past a multi-use node nothing may be deleted, so
    // every would-be consumption goes through here.
    auto take = [&](Instruction* x) { if (canConsume) consumed.push_back(x); };
    auto is64 = [](const Instruction* x) { return x->size == 8 || x->size == 0; };
    switch (d->op) {
        case Op::COPY: case Op::MOV_RR:
            if (d->isRdFP() || !x64::isVirtualReg(d->rs1)) { amAddLeaf(am, v); return; }
            take(d);
            amMatchAddr(d->rs1, am, du, consumed, sev, depth + 1, canConsume);
            return;
        case Op::MOV_RI:                                  // constant address term
            am.disp += d->imm; take(d); return;
        case Op::MOVX_RR:
            // Sign/zero-extension of a compile-time CONSTANT addend -> fold into disp
            // (sext of a representable constant is exact). SCEV is the source of truth
            // (getExt's Constant->Constant collapses a movx chain over a constant); a
            // RUNTIME widening is load-bearing -> leave it a leaf. Symmetric to
            // amMatchIndex's MOVX case -- the `int(j)` addend in `buf[int(i)*8+int(j)]`.
            if (!d->isRdFP() && x64::isVirtualReg(d->rs1) &&
                sev && ScalarEvolution::isConstant(sev->getSCEV(d->rs1))) {
                take(d);
                amMatchAddr(d->rs1, am, du, consumed, sev, depth + 1, canConsume);
                return;
            }
            amAddLeaf(am, v); return;
        case Op::ADD_RI:
            if (!is64(d) || !x64::isVirtualReg(d->rs1)) { amAddLeaf(am, v); return; }
            am.disp += d->imm; take(d);
            amMatchAddr(d->rs1, am, du, consumed, sev, depth + 1, canConsume);
            return;
        case Op::SUB_RI:
            if (!is64(d) || !x64::isVirtualReg(d->rs1)) { amAddLeaf(am, v); return; }
            am.disp -= d->imm; take(d);
            amMatchAddr(d->rs1, am, du, consumed, sev, depth + 1, canConsume);
            return;
        case Op::SHL_RI:
            if (!is64(d) || d->imm < 0 || d->imm > 3) { amAddLeaf(am, v); return; }
            take(d);
            amMatchIndex(d->rs1, 1 << d->imm, am, du, consumed, sev, canConsume);
            return;
        case Op::IMUL_RI:
            if (!is64(d) || !(d->imm == 1 || d->imm == 2 || d->imm == 4 || d->imm == 8)) {
                amAddLeaf(am, v); return;
            }
            take(d);
            amMatchIndex(d->rs1, static_cast<int>(d->imm), am, du, consumed, sev, canConsume);
            return;
        case Op::ADD_RR: {
            if (!is64(d) || !x64::isVirtualReg(d->rs1) || !x64::isVirtualReg(d->rs2)) { amAddLeaf(am, v); return; }
            // Budget guard : the SIB slot has room for [base + index*scale].
            // If greedy recursion into rs1 + rs2 would produce more than
            // 2 register leaves total (COPY-chain into a nested ADD_RR,
            // etc.), the greedy path fails and BOTH the outer ADD_RR
            // and the whole load stay as separate instructions. Instead,
            // consume just this ADD_RR and use rs1/rs2 directly as
            // base/index -- still saves the outer ADD_RR. Currently
            // GATED behind a runtime flag: the shallow fold saves 1 instruction
            // but net-regresses the memmem SSE/AVX benches (~15% at 4KB, ~5% at
            // 64KB).
            int lhs = amCountLeaves(d->rs1, du, 0);
            int rhs = amCountLeaves(d->rs2, du, 0);
            take(d);
            if (kAddrModeFoldShallow && lhs + rhs > 2) {
                CFG_DEBUG_PRINT("AddrModeFold",
                    "    ADD_RR v%u shallow (lhs=%d rhs=%d > 2)\n",
                    v.num(), lhs, rhs);
                amAddLeaf(am, d->rs1);
                if (am.valid) amAddLeaf(am, d->rs2);
                return;
            }
            amMatchAddr(d->rs1, am, du, consumed, sev, depth + 1, canConsume);
            amMatchAddr(d->rs2, am, du, consumed, sev, depth + 1, canConsume);
            return;
        }
        case Op::LEA_R: {
            // `LEA rd, [base + idx*scale + disp]` -- IRGen emits this
            // directly for pointer arithmetic (`ptr +@ off`, `&arr[i]`,
            // struct field addressing), so chains of LEA (e.g.
            // `sbase = src +@ pos; ...; c = sbase[k]`) block the fold
            // without this case : the outer load can't see through the
            // LEA into its constituent base/index/disp. A slot-form LEA
            // is a stack object's address, with no base register: a leaf.
            // Here we require a real base register.
            const MemOperand leaAddr = memOperand(*d);
            const RegAddr* la = std::get_if<RegAddr>(&leaAddr);
            CFG_DEBUG_PRINT("AddrModeFold", "    LEA_R v%u = %s size=%u\n",
                v.num(), renderInstr(*d).c_str(), (unsigned)d->size);
            if (!is64(d) || !la || !x64::isVirtualReg(la->base)) {
                CFG_DEBUG_PRINT("AddrModeFold",
                    "    LEA_R v%u -> leaf (size!=64 or base not virtual)\n",
                    v.num());
                amAddLeaf(am, v); return;
            }
            am.disp += la->disp;
            take(d);
            if (la->index != NO_REG) {
                int leaScale = (la->scale == 0) ? 1 : la->scale;
                amMatchIndex(la->index, leaScale, am, du, consumed, sev, canConsume);
                if (!am.valid) return;
            }
            amMatchAddr(la->base, am, du, consumed, sev, depth + 1, canConsume);
            return;
        }
        default:
            amAddLeaf(am, v); return;
    }
}

// The index operand of a SHL/IMUL (value `v`, scaled by `scale`). A constant
// index folds into disp; otherwise `v` (resolved through single-use copies) is
// THE index register — only one index slot exists.
void amMatchIndex(VReg v, int scale, AddrMode& am, const SsaDefUse& du,
                  std::vector<Instruction*>& consumed, ScalarEvolution* sev,
                  bool canConsume) {
    auto take = [&](Instruction* x) { if (canConsume) consumed.push_back(x); };
    if (!am.valid) return;
    VReg cur = v;
    // Single-use is required to CONSUME (deleting a shared node breaks its other
    // users), not to HOP. An unrolled body computes `iv+k` once and several memory
    // ops in the copy read it, so the node is shared at the moment this pass runs
    // even though a later Load-CSE leaves it with a single user; requiring
    // single-use to hop would leave every unrolled copy with a live `lea`.
    //
    // Hopping past a shared node is value-identical -- this walk only ever
    // REPLACES the index with an equivalent one, and the node stays behind for
    // its other users; the dead sweep at the end of foldAddressModes collects it
    // once the last user has hopped.
    //
    // Restricted to ADD_RI/SUB_RI whose SOURCE IS LIVE ANYWAY (`du.uses(rs1) > 1`) --
    // the same guard amMatchAddr's shared-scale relaxation uses. Re-pointing at
    // the source extends that source's live range unless it already had another
    // user; requiring one makes the hop free by construction rather than trading
    // an instruction for a spill in an already-tight loop body. In the shape this
    // targets the source is the loop IV, which every copy reads.
    //
    // A shared COPY hops whatever its source's uses: the copy and its source are one value,
    // and so one register (ifrules::buildCopyValues), so reading the source instead lengthens
    // no live range. An unrolled copy's lane-0 index is that shape: `mov v1, (iv + K)`, read
    // by every array the lane loads.
    for (int hop = 0; hop < 8 && x64::isVirtualReg(cur); ++hop) {
        auto di = du.defOf.find(cur);
        if (di == du.defOf.end()) break;
        Instruction* d = di->second;
        if (du.uses(cur) != 1) {
            const bool copy = InstrAccess::virtualCopySource(*d) != NO_REG && !d->isRdFP();
            if (!copy && kSkipAmOffset) break;
            if (!copy && d->op != Op::ADD_RI && d->op != Op::SUB_RI) break;
            if (!copy && (!x64::isVirtualReg(d->rs1) || du.uses(d->rs1) <= 1)) break;
            // The node survives for its other users, so nothing at or below it
            // may be deleted either -- it still references its own operands.
            canConsume = false;
        }
        if (d->op == Op::MOV_RI) {                        // constant index → disp
            am.disp += static_cast<long long>(d->imm) * scale;
            take(d);
            return;
        }
        if (VReg s = InstrAccess::virtualCopySource(*d); s != NO_REG && !d->isRdFP()) {
            take(d); cur = s; continue;
        }
        // Every signed sub-int64 index is sign-extended with MOVX_RR so
        // the SIB address uses the correct 64-bit value. Two cases :
        //   (a) MOVX_RR src is MOV_RI (constant array index like `arr[0]`) :
        //       sign-extend of a representable constant is that same
        //       constant, so folding through MOVX_RR into disp is exact.
        //       Consuming the MOVX_RR removes a dead widening.
        //   (b) MOVX_RR src is a RUNTIME value (e.g. `arr[i]` with int32 i) :
        //       the widening is LOAD-BEARING. The SIB uses the full 64-bit
        //       reg ; without MOVX_RR, an int32 -1 sits as 0x00000000FFFFFFFF
        //       and `[base + idx*4 + disp]` reads 4G past base -- AV.
        //       Consuming the MOVX_RR here would silently produce wrong
        //       code. Bail (leave the MOVX_RR intact, the SIB references
        //       the widened value as before).
        // Peek at the def of rs1 without following. Only case (a) traces.
        if (d->op == Op::MOVX_RR && !d->isRdFP() && x64::isVirtualReg(d->rs1) && du.uses(d->rs1) == 1) {
            // Thread a sign/zero-extension iff its source is a compile-time CONSTANT
            // (sext of a representable constant is that constant -- exact -- so folding
            // it into disp is sound). SCEV is the source of truth: getSCEV collapses an
            // arbitrarily-DEEP movx chain over a constant (getExt's Constant->Constant
            // fold), so `int(i)` used in multiple contexts -- leaving
            // `movx(movx(movx(mov C)))` -- is recognized. A RUNTIME index (AddRec/Unknown, not
            // Constant) is NOT threaded: there the widening is load-bearing (a negative
            // int32 index must stay sign-extended, else `[base+idx*scale]` reads 4G past
            // base -> AV). No hand-rolled resolver: the fact comes from the one analysis
            // that owns it.
            if (sev && ScalarEvolution::isConstant(sev->getSCEV(d->rs1))) {
                take(d); cur = d->rs1; continue;
            }
            // MOVX_RR of a runtime value : the widening is load-bearing, don't chase.
            break;
        }
        // A CONSTANT OFFSET on the index folds into disp, scaled: an index of
        // `idxbase ± c` makes `[base + (idxbase ± c)*scale]` == `[base +
        // idxbase*scale ± c*scale]`. This is the unrolled `C[cbase+1]`,
        // `C[cbase+2]`, … shape — without it each unrolled access keeps a live
        // `ADD_RI` index instead of a free SIB displacement, so the loads/stores
        // can't share the one `cbase` index (more ALU ops AND more register
        // pressure). clang/gcc fold these the same way, assuming the 32-bit index
        // arithmetic does not wrap — true for any in-bounds array index, and the
        // same assumption the copy-following above already makes. Single-use of
        // the ADD_RI node is guaranteed by the loop's `du.uses(cur)==1` guard.
        if ((d->op == Op::ADD_RI || d->op == Op::SUB_RI) && x64::isVirtualReg(d->rs1) &&
            !kSkipAmOffset) {
            const long long off = static_cast<long long>(d->imm) * scale;
            am.disp += (d->op == Op::ADD_RI) ? off : -off;
            take(d); cur = d->rs1; continue;
        }
        break;
    }
    if (cur == NO_REG) { am.valid = false; return; }
    // SCEV backstop for a fully-CONSTANT index. The hop-loop above only strips
    // LINEAR single-operand ops (MOV_RI / COPY / MOVX / ADD_RI); a constant index
    // built as an ADD_RR TREE -- the unrolled `int(i)*8 + int(j)` with i,j literal
    // -- reaches here as one live vreg the loop can't decompose. SCEV owns the
    // "is this a compile-time constant" fact (it folds the whole def tree
    // symbolically: sext(mov 0)*8 + sext(mov 0) -> Constant 0), so the value goes
    // straight into disp, scaled. No local resolver -- the fact comes from the one
    // analysis that owns it. The now-dead index sub-tree is swept by the
    // post-unroll DeadCodeElimination fixpoint (this all-constant index shape only
    // arises from full unroll, whose pipeline runs DCE after FoldAddrModes).
    if (sev) {
        const Scev* sc = sev->getSCEV(cur);
        if (ScalarEvolution::isConstant(sc)) { am.disp += sc->constVal * scale; return; }
    }
    if (am.index != NO_REG) { am.valid = false; return; }
    am.index = cur;
    am.scale = scale;
}

// Block-local CSE for nullary rematerializable address defs.
// GLOBAL_ADDR / RODATA_ADDR / FUNC_ADDR each materialize a runtime address
// into a fresh GPR every time IRGen references the underlying symbol; a
// function that touches the same global N times emits N identical `mov r64,
// imm64` after lowering (10 bytes each). Collapse duplicates within a block:
// subsequent identical defs are NOPed, and their uses redirect to the first
// def's vreg. Cross-block CSE is out of scope; the log_f-style wins are all
// single-block (Horner polynomial over one `LOG_F_TABLE`).
//
// Safety: all three target ops are classified as rematerialization roots in
// remat.cpp — if merging N defs into one extends the canonical vreg's live
// range past the coloring budget, Belady + remat re-emit a fresh
// materialization at the reload site, so the worst case matches today's IR
// and the best case (pressure has slack) saves N-1 address loads.
// ---------------------------------------------------------------------------
// Reduction cost stamping
// ---------------------------------------------------------------------------
//
// IRGen emits `MOV_RI cost, 100` + `CALL __check_preempt(cost)` at every loop
// head in an actor body. The flat 100 makes the scheduler believe every
// crossing did equal work, so a loop whose body is `++i` and one whose body is
// a 256KB memcpy are charged the same and the heavy one overruns its quantum.
//
// Replace the placeholder with the loop's actual body cost, so the 2000-reduction
// budget is spent in proportion to work and means "2000 instructions of work"
// rather than "20 loop-head crossings".
//
// The unique predecessor of `L`'s header that is NOT in the loop. Returns null
// unless there is exactly one, which is the only shape the hoist below is
// willing to touch: with two entry paths there is no single place to charge.
// Placeholder cost for a freshly inserted check. The stamping loop below
// overwrites it with the loop's real body cost in the same pass; it only has to
// be non-zero so a mis-sequenced run can never charge nothing.
static constexpr int64_t kFlatReductionCostSeed = 100;

// The set-suspend bracket drop elaboration placed around the suspend call at instrs[i] in an
// actor body: `__actor_set_suspend(N >= 0, frame)` the last call before it and (R, frame) the
// first after, R its resume checkpoint, or -1 in a body without crash checkpoints
// (insertSetSuspendCalls). Folded, the op's cold path restores the id from before the check
// (phorm_actor_preempt_cold), which covers the same slots as R: a check defines nothing. A pass that moves, drops or folds a preemption check
// carries its bracket with it -- left behind, a bracket costs two calls a turn and the check
// suspends with no id recorded. `constantOf(r, &v)` answers a register's constant def.
// The kill test drop elaboration placed after the check at instrs[i] (insertUnwindEdges): past the
// check's set-suspend bracket and NOPs, `ACTOR_SLOT_LOAD r, PHORM_PREEMPT_FRAMES`, then `CMP_RI r, 0`
// or `TEST_RR r, r`, then the `JNE` to the unwind block. found() false when the check has none.
struct KillTest {
    size_t load = SIZE_MAX;
    size_t test = SIZE_MAX;
    size_t jne = SIZE_MAX;
    bool found() const { return load != SIZE_MAX; }
};
static KillTest killTestAfter(const std::vector<Instruction>& instrs, size_t i, const CallableInfo* setSuspend) {
    KillTest k;
    size_t at = i + 1;
    while (at < instrs.size() && (instrs[at].op == OpRegistry::NOP ||
                                  (instrs[at].op == OpRegistry::CALL && setSuspend &&
                                   instrs[at].callTarget() == setSuspend) ||
                                  instrs[at].op == Op::MOV_RI || instrs[at].op == Op::LEA_R))
        ++at;
    if (at + 2 >= instrs.size()) return k;
    const Instruction& load = instrs[at];
    if (load.op != OpRegistry::ACTOR_SLOT_LOAD || load.imm != PHORM_PREEMPT_FRAMES) return k;
    const Instruction& test = instrs[at + 1];
    const bool tests = (test.op == Op::CMP_RI && test.rs1 == load.rd && test.imm == 0) ||
                       (test.op == Op::TEST_RR && test.rs1 == load.rd && test.rs2 == load.rd);
    if (!tests || instrs[at + 2].op != Op::X86_JNE) return k;
    k.load = at;
    k.test = at + 1;
    k.jne = at + 2;
    return k;
}
// The check at instrs[i] no longer suspends where it stands (ReductionCost hoisted it out of its
// bounded loop, or retired it as an unroller's clone): its kill test goes, and with it the unwind
// edge -- the loop ends within the quantum, and the next edge the actor reaches takes the kill.
// True if there was one (the block's edges changed).
static bool dropKillTestAfter(std::vector<Instruction>& instrs, size_t i, const CallableInfo* setSuspend) {
    const KillTest k = killTestAfter(instrs, i, setSuspend);
    if (!k.found()) return false;
    for (size_t at : {k.load, k.test, k.jne}) instrs[at] = Instr::nop();
    return true;
}

// actor-kill-unwind for the checks drop elaboration left to ReductionCost -- every check of a frame
// owning nothing, and those of an owning frame at loop heads where nothing owned can be live
// (insertCalleeChargeChecks' `allowAt`): each one left after the hoists and the clones' retirement
// that has no kill test yet gets its unwind edge here, after unrolling and vectorizing, all to one
// landing that only returns -- there is nothing to drop there. A result needing cleanup comes back
// as a value the caller can drop (killUnwindReturnValue; an NRVO object zeroed at entry, unless
// drop elaboration's edges already did). True if an edge was placed (edges rebuilt, phis realigned).
static bool placeLateKillEdges(CFG& cfg, VRegMinter& minter, const CallableInfo* checkPreempt,
                               const CallableInfo* setSuspend, const TypeRegistry& types) {
    Function* fn = cfg.function;
    if (!checkPreempt || !killUnwindsIn(*fn)) return false;
    auto needsEdge = [&](const std::vector<Instruction>& ins, size_t i) {
        return ins[i].op == OpRegistry::CALL && ins[i].callTarget() == checkPreempt &&
               !killTestAfter(ins, i, setSuspend).found();
    };
    bool any = false;
    for (auto& b : cfg.blocks)
        if (b->irBlock)
            for (size_t i = 0; i < b->irBlock->instructions.size(); ++i) any = any || needsEdge(b->irBlock->instructions, i);
    if (!any) return false;
    const std::vector<Instruction> epilogue = killUnwindEpilogue(cfg);
    if (epilogue.empty()) return false;
    std::vector<PhiArgsByPred> phiCaps = cfgSnapshotPhis(cfg);
    const NewCfgBlock landing = cfgMakeBlock(cfg, "kill.unwind");
    landing.ir->instructions = killUnwindReturnValue(*fn, types, minter);
    landing.ir->instructions.insert(landing.ir->instructions.end(), epilogue.begin(), epilogue.end());
    int made = 0;
    for (size_t b = 0; b < cfg.blocks.size(); ++b) {
        CFGBlock* cb = cfg.blocks[b].get();
        if (cb == landing.cfgb || !cb->irBlock) continue;
        auto& ins = cb->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            if (!needsEdge(ins, i)) continue;
            const NewCfgBlock cont = cfgMakeBlock(cfg, "kill.cont");
            cont.ir->instructions.assign(ins.begin() + static_cast<long>(i) + 1, ins.end());
            ins.resize(i + 1);
            appendKillTest(*cb->irBlock, minter, landing.ir, cont.ir);
            cfgRekeyPhiPred(phiCaps, cb, cont.cfgb);
            ++made;
            break;   // the rest of the block is in `cont`, visited in its turn
        }
    }
    if (!fn->killEdgesPlaced) killUnwindZeroNrvoAtEntry(cfg, types, minter);
    cfg.rebuildEdges();
    cfgRealignPhis(phiCaps, [](CFGBlock*) { return true; });
    actorChargeTrace("[KILL-UNWIND] fn=%s late edges=%d", fn->name.c_str(), made);
    return true;
}

struct SuspendBracket {
    size_t pre = SIZE_MAX;
    size_t post = SIZE_MAX;
    int32_t id = -1;
    bool found() const { return pre != SIZE_MAX; }
};
template <typename ConstantOf>
SuspendBracket suspendBracketAt(const std::vector<Instruction>& instrs, size_t i,
                                const CallableInfo* setSuspend, ConstantOf&& constantOf) {
    SuspendBracket b;
    if (!setSuspend) return b;
    auto sets = [&](const Instruction& in, int64_t* id) {
        return in.op == OpRegistry::CALL && in.callTarget() == setSuspend && !in.callArgs.empty() &&
               constantOf(in.callArgs[0], id);
    };
    size_t pre = i, post = i;
    while (pre > 0 && instrs[pre - 1].op != OpRegistry::CALL) --pre;
    while (post + 1 < instrs.size() && instrs[post + 1].op != OpRegistry::CALL) ++post;
    int64_t preId = -1, postId = 0;
    if (pre > 0 && post + 1 < instrs.size() && sets(instrs[pre - 1], &preId) && preId >= 0 &&
        sets(instrs[post + 1], &postId) && postId != preId) {
        b.pre = pre - 1;
        b.post = post + 1;
        b.id = static_cast<int32_t>(preId);
    }
    return b;
}

bool insertCalleeChargeChecks(CFG& cfg, AnalysisManager& am, VRegMinter& minter,
                              const std::function<bool(const CFGBlock*)>& allowAt) {
    Function* fn = cfg.function;
    if (!fn || !fn->isActorCode()) return false;
    am.getResult<LoopAnalysis>(cfg);
    bool changed = false;
    // A function an actor merely CALLS carries no checks from IRGen, which
    // is per-function and runs before any call graph exists. Insert one at each
    // loop head here, where reachability IS known.
    //
    // Inserting rather than emitting-everywhere-then-stripping is deliberate:
    // a harness that drives the pipeline directly never runs the reachability
    // marking, so `actorReachable` stays false and this does nothing -- exactly
    // the property the strip design could not provide.
    const CallableInfo* checkPreempt = am.getCallableRegistry().builtins().check_preempt;
    TypeInfo::ConstPointer i32Ty = am.getCallableRegistry().types().builtins().t_i32;
    static const int reductionCheckCost = kReductionCheckCost.asInt();
    // `mov cost ; call __check_preempt(cost)` at `at` in `bb`.
    auto insertCheck = [&](BasicBlock& bb, size_t at, int64_t cost) {
        // Declared i32 in argTypes below, so a 4-byte signed value --
        // matches the IRGen-side preempt-cost site. The minter states the
        // class with the name, and unlike the `++frameMaxValueId` this
        // replaces it CANNOT hand back an id below `kFirstVirtualReg`,
        // which would silently be a machine register.
        VReg costReg = minter.mint(4, /*isSigned=*/true);
        VRegArgs args = {costReg};
        std::vector<TypeInfo::ConstPointer> argTypes = {i32Ty};
        Instruction mov = Instr::mov_ri(costReg, cost);
        Instruction call = Instr::call(checkPreempt, args, std::move(argTypes),
                                       NO_REG, false, 0, nullptr);
        bb.instructions.insert(bb.instructions.begin() + at, {mov, call});
        changed = true;
    };
    auto hasCheck = [](const BasicBlock& bb) {
        for (auto& in : bb.instructions)
            if (InstrAccess::isPreemptCheck(in)) return true;
        return false;
    };
    // What this pass finds and does, for the actor-reach-debug trace.
    int loopHeaders = 0, headersChecked = 0, loopInserted = 0;
    const char* entryDecision = "not-on-cycle";

    if (chargesLoopHeadsInPlace(*fn) && checkPreempt) {
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            // Loop HEADERS only, and only if one is not already present
            // (a re-run of this pass must not stack a second charge).
            if (!blk->loop || blk->loop->header != blk.get()) continue;
            if (!allowAt(blk.get())) continue;
            ++loopHeaders;
            if (hasCheck(*blk->irBlock)) {
                ++headersChecked;
                continue;
            }
            // stampReductionCosts stamps the real body cost over the seed.
            ++loopInserted;
            insertCheck(*blk->irBlock, cfgAfterPhis(*blk->irBlock), kFlatReductionCostSeed);
        }
    }

    // A function on a call cycle -- recursion, direct or through a pointer -- can run unboundedly
    // with no loop, so it charges its whole body at entry. An entry
    // block inside a loop is that loop's head, already charged every iteration.
    if (chargesEntryInPlace(*fn)) {
        entryDecision = !checkPreempt                              ? "skip: no __check_preempt"
                      : !cfg.entry || !cfg.entry->irBlock          ? "skip: no entry block"
                      : cfg.entry->loop                            ? "skip: entry is a loop head"
                      : hasCheck(*cfg.entry->irBlock)              ? "skip: entry already checked"
                                                                   : "inserted";
    }
    if (chargesEntryInPlace(*fn) && checkPreempt && cfg.entry && cfg.entry->irBlock && !cfg.entry->loop &&
        !hasCheck(*cfg.entry->irBlock) && allowAt(cfg.entry)) {
        int cost = blocksBodyCost(cfg.blocks, reductionCheckCost);
        if (cost < 1) cost = 1;
        CFG_DEBUG_PRINT("ReductionCost", "%s: on a call cycle, entry charge %d\n",
                        fn->name.c_str(), cost);
        insertCheck(*cfg.entry->irBlock, cfgAfterAllocLocals(*cfg.entry->irBlock), cost);
    }
    if (actorChargeTraceOn()) {
        const CallableInfo* ci = fn->callable;
        actorChargeTrace("[ACTOR-RC] fn=%s@%p isActor=%d charging=%d inPlaceLoopHeads=%d loopHeaders=%d "
                   "alreadyChecked=%d inserted=%d entry=%s maySuspend=%d cycleNow=%d "
                   "module=%s instantiation=%d synthesized=%d",
                   fn->name.c_str(), (void*)fn, (int)fn->isActor(), (int)isChargingName(fn->name),
                   (int)chargesLoopHeadsInPlace(*fn), loopHeaders, headersChecked, loopInserted,
                   entryDecision, (int)fn->maySuspend(), (int)hasReachableCycle(*fn),
                   ci ? ci->module.c_str() : "?", ci ? (int)ci->instantiation : -1,
                   ci ? (int)ci->synthesized : -1);
    }
    return changed;
}

static bool stampReductionCosts(CFG& cfg, AnalysisManager& am) {
    Function* fn = cfg.function;
    // Actor bodies carry checks from IRGen; actor-REACHABLE functions carry
    // none and need them inserted here.
    if (!fn || !fn->isActorCode()) return false;
    am.getResult<LoopAnalysis>(cfg);
    auto sev = am.getResult<ScalarEvolutionAnalysis>(cfg);

    // ONE minter for this pass, seeded once. It sits out here rather than inside the
    // per-header loop below so a single scan serves every mint, and so the pass has
    // exactly one name source (vreg_minter.h).
    VRegMinter minter(cfg);
    bool changed = insertCalleeChargeChecks(cfg, am, minter, [](const CFGBlock*) { return true; });

    const CallableInfo* checkPreempt = am.getCallableRegistry().builtins().check_preempt;
    // IRGen's checks in an actor body carry drop elaboration's set-suspend bracket.
    const CallableInfo* setSuspend = fn->isActor() ? am.getCallableRegistry().builtins().actor_set_suspend : nullptr;
    auto constantOf = [&](VReg r, int64_t* v) {
        for (auto& b : cfg.blocks) {
            if (!b->irBlock) continue;
            for (const Instruction& in : b->irBlock->instructions) {
                if (InstrAccess::getDef(in) != r) continue;
                if (in.op != Op::MOV_RI) return false;
                *v = in.imm;
                return true;
            }
        }
        return false;
    };
    static const int reductionCheckCost = kReductionCheckCost.asInt();
    // One charge per loop. IRGen emits a single check per loop head, but the
    // unroller CLONES the body, so an unrolled loop arrives here with U copies.
    // Keeping them all would charge U * (whole unrolled body) per iteration --
    // a U-fold overcharge -- because loopBodyCost already sums every copy.
    //
    // Keeping ONE and charging the full unrolled body is exactly strip-mining:
    // the actor is checked once per U original iterations, and the arithmetic
    // stays honest. That is why unrolling an actor loop is a throughput win
    // rather than a wash.
    // Retiring the clones is a SEPARATE PASS, and it must finish before any
    // cost is computed: otherwise the surviving check is stamped while its clones
    // are still live CALLs further along the block, and loopBodyCost sums
    // instructions this pass is about to delete (a 4x-unrolled loop would stamp 44
    // where 20 is correct).
    auto isCheckCall = [](const Instruction& in) {
        // Identify the callee from the CALL's own resolved target rather than
        // by name: no registry access here, and no dependence on the mangling
        // ("__builtin__.__check_preempt@i32").
        return in.op == OpRegistry::CALL && in.callTarget() &&
               in.callTarget()->name == ISYM("__check_preempt") &&
               !in.callArgs.empty();
    };

    FlatSet<const LoopInfo*> charged;
    // A retired or hoisted check's kill edge went with it (dropKillTestAfter): edges to rebuild.
    bool killEdgesDropped = false;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        // A check outside any loop cannot be charged a body cost. IRGen only
        // emits these at loop heads, so this is a guard against a future
        // emission site rather than a case that fires today.
        if (!blk->loop) continue;
        auto& instrs = blk->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            Instruction& in = instrs[i];
            if (!isCheckCall(in)) continue;
            // First check seen for this loop survives and carries the whole
            // body's cost; the rest are clones the unroller made.
            if (charged.insert(blk->loop).second) continue;
            // With its bracket: left, it is two calls a turn guarding nothing. (Its argument
            // defs stay for DCE, as the cost def does.)
            const SuspendBracket br = suspendBracketAt(instrs, i, setSuspend, constantOf);
            if (br.found()) {
                instrs[br.pre] = Instr::nop();
                instrs[br.post] = Instr::nop();
            }
            // Retire the duplicate CALL only -- deliberately NOT its cost
            // def. Identical `MOV_RI cost` instructions can be CSE'd, so
            // the def may be SHARED with the check that survives; killing
            // it leaves that one reading an undefined register, which
            // surfaces as "uncolored virtual register ... in operand
            // 'callArg'" out of RegRewrite. A def left dead is harmless --
            // DCE collects it and the allocator gives it no live range --
            // whereas a def left missing is fatal.
            killEdgesDropped |= dropKillTestAfter(instrs, i, setSuspend);
            in = Instr::nop();
            changed = true;
        }
    }

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& instrs = blk->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            Instruction& call = instrs[i];
            if (!isCheckCall(call)) continue;

            const LoopInfo* L = blk->loop;
            if (!L) continue;

            // The charge goes in a FRESH def beside the check, never into the one IRGen made:
            // LICM hoists that `mov cost` out of the loop and CSE shares it between checks, so
            // it is neither in this block nor this check's alone. Looking for it here
            // would find nothing in an actor-body loop (`mov v62, 100` sits in the actor's
            // entry block, the check in the loop) and silently leave it uncosted and
            // unhoisted.
            // The old def is left for DCE, shared or not.

            // Clamp to >= 1. A zero charge would let an actor spin in an empty
            // loop forever without the budget ever reaching 0 -- never yielding,
            // never preempted, which is worse than any mischarge.
            int cost = loopBodyCost(L, reductionCheckCost);
            if (cost < 1) cost = 1;

            // Hoist: a loop whose ENTIRE cost fits in one quantum can never
            // need to preempt part-way through, so charging it once before the
            // loop is exact, and the per-iteration check is pure overhead.
            //
            // The bound is the whole budget, not the REMAINING budget -- that is
            // a runtime value and cannot be proven here. It does not need to be:
            // charging the total up front lets the ordinary `<= 0` path preempt
            // BEFORE the loop if what remains is insufficient. The actor then
            // resumes with a full budget and runs the loop uninterrupted, which
            // is sound precisely because the loop costs less than one quantum.
            //
            // Requires an exact SCEV trip count and a single preheader; anything
            // else keeps the per-iteration check.
            int64_t total = 0;
            CFGBlock* pre = nullptr;
            if (sev) {
                ScevTripCount tc = sev->getTripCount(const_cast<LoopInfo*>(L));
                if (tc.kind == ScevTripCount::Exact && tc.trip > 0) {
                    total = tc.trip * static_cast<int64_t>(cost);
                    if (total > 0 && total <= actorReductionBudget())
                        pre = loopEntryPred(L);
                }
            }

            if (cfgDebugActive()) {
                CFG_DEBUG_PRINT("ReductionCost",
                    "%s %s: cost=%d trip*cost=%lld pre=%s -> %s\n",
                    fn->name.c_str(), blockId(blk.get()).c_str(), cost, (long long)total,
                    pre ? "yes" : "no", pre ? "HOIST" : "stamp");
            }
            if (pre && pre->irBlock && blk->loop == L) {
                // Move the charge to the preheader: NOP the pair here and append
                // an equivalent pair before the preheader's terminator.
                // `insertPosBeforeTerminators`, which answers BOTH questions this
                // site has to ask. It must run on every path into the loop (so
                // the group start comes from firstTerminatorPos, past any drop
                // interleaved between the Jcc and the jmp), and it inserts a
                // CALL -- which clobbers flags -- so it must also land before
                // the `cmp` a two-way preheader's `jcc` reads. Stopping at the
                // top of the terminator group alone would trade the edge bug for
                // a flags bug, silently rewriting the guard's condition.
                auto& pin = pre->irBlock->instructions;
                size_t at = insertPosBeforeTerminators(pin);
                const VReg hoistReg = minter.mint(4, /*isSigned=*/true);
                Instruction movHoist = Instr::mov_ri(hoistReg, total);
                Instruction callHoist = call;             // same target
                callHoist.callArgs = {hoistReg};
                // The check's set-suspend bracket goes with it, rebuilt on fresh names (its
                // defs in the loop do not dominate the preheader): the hoisted check suspends,
                // and without its id a kill parked there skips the frame destructor.
                const SuspendBracket br = suspendBracketAt(instrs, i, setSuspend, constantOf);
                std::vector<Instruction> seq;
                auto bracket = [&](const Instruction& setCall, int64_t id) {
                    const VReg idReg = minter.mint(4, /*isSigned=*/true);
                    const VReg baseReg = minter.mint(8, /*isSigned=*/false);
                    seq.push_back(Instr::mov_ri(idReg, id));
                    seq.push_back(Instr::lea_r_slot(baseReg, makeFrameSlot(FrameSlotKind::Local, 0)));
                    Instruction c = setCall;
                    c.callArgs = {idReg, baseReg};
                    seq.push_back(c);
                };
                if (br.found()) bracket(instrs[br.pre], br.id);
                seq.push_back(movHoist);
                seq.push_back(callHoist);
                if (br.found()) {
                    bracket(instrs[br.post], -1);
                    instrs[br.pre] = Instr::nop();
                    instrs[br.post] = Instr::nop();
                }
                pin.insert(pin.begin() + at, seq.begin(), seq.end());
                // Replace WHOLE instructions, not just the opcode. Setting
                // `.op = NOP` leaves `rd` / `callArgs` populated, and later
                // stages still read those operand fields: RegRewrite saw the
                // dead MOV_RI's `rd` and demanded a colour for a vreg with no
                // live range ("uncolored virtual register ... in operand 'rd'").
                // Instr::nop() is what the neighbouring CSE pass uses.
                killEdgesDropped |= dropKillTestAfter(instrs, i, setSuspend);
                call = Instr::nop();
                changed = true;
                continue;
            }

            int64_t now = 0;
            if (constantOf(call.callArgs[0], &now) && now == cost) continue;
            const VReg costReg = minter.mint(4, /*isSigned=*/true);
            call.callArgs[0] = costReg;
            instrs.insert(instrs.begin() + i, Instr::mov_ri(costReg, cost));
            ++i;   // past the mov, onto the check
            changed = true;
        }
    }
    if (killEdgesDropped) cfg.rebuildEdges();
    const bool lateEdges = placeLateKillEdges(cfg, minter, checkPreempt, setSuspend, am.getCallableRegistry().types());
    if (killEdgesDropped || lateEdges) {
        am.invalidate(ChangeKind::Cfg);
        changed = true;
    }
    if (actorChargeTraceOn() && !fn->isActor() && checkPreempt) {
        int surviving = 0;
        for (auto& blk : cfg.blocks)
            if (blk->irBlock)
                for (const Instruction& in : blk->irBlock->instructions) surviving += isCheckCall(in) ? 1 : 0;
        actorChargeTrace("[ACTOR-RC] done fn=%s@%p checks=%d predicted=%d", fn->name.c_str(), (void*)fn,
                         surviving, (int)fn->has(Function::ActorFact::PredictedCharge));
    }
    return changed;
}

// Under actor-inline-charge: every preemption check the
// passes above placed and costed as `mov cost ; call __check_preempt(cost)` becomes the
// PREEMPT_CHECK op, its cost the immediate. Last among the passes that touch checks and before
// the allocator, which is the point: the op clobbers only the flags, so values stay in their
// registers across it instead of being spilled around a call. A cost's MOV_RI goes too once
// nothing reads it -- no DCE runs between here and the allocator, and a dead `mov eax, cost` left
// at every loop head would hold a register. Its def may be shared (see stampReductionCosts), so
// it is deleted only after every check has been converted, and only if no reader is left.
//
// In an actor body, drop elaboration brackets a check that has owned locals alive across it with
// `__actor_set_suspend(N, frame)` before and `__actor_set_suspend(-1, frame)` after: the frame
// destructor needs N if the actor dies parked there. Two real calls at every loop head undid
// what the op saves, and N matters only when the check does suspend -- which is only on its cold
// path. So the pair is folded into the op (packPreemptCheck) and its cold path records N and the
// frame base around the slow path instead (suspendBracketAt). When the check does not preempt,
// the id stays what it was before it rather than -1: a stale id is safe, as a checkpoint's is,
// because a repeat drop is a null-drop. (A checkpoint before a check with no bracket of its own,
// and a return's clear after it, would fold the same way to the same effect.)
static bool inlineChargeChecks(CFG& cfg, AnalysisManager& am) {
    static const bool on = kActorInlineCharge.asBool();
    if (!on) return false;
    const CallableInfo* setSuspend =
        cfg.function->isActor() ? am.getCallableRegistry().builtins().actor_set_suspend : nullptr;
    // Single defs in SSA, wherever CSE or LICM left them.
    VRegMap<const Instruction*> defOf;
    for (auto& blk : cfg.blocks) {
        if (!blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (d != NO_REG) defOf[d] = &in;
        }
    }
    auto constantOf = [&](VReg r, int64_t* out) {
        auto it = defOf.find(r);
        if (it == defOf.end() || it->second->op != Op::MOV_RI) return false;
        *out = it->second->imm;
        return true;
    };
    bool changed = false;
    VRegSet argRegs;   // the dropped calls' arguments: deleted if left unread
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& instrs = blk->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            Instruction& in = instrs[i];
            if (in.op != OpRegistry::CALL || !InstrAccess::isPreemptCheck(in)) continue;
            int64_t cost = 0;
            if (in.callArgs.empty() || !constantOf(in.callArgs[0], &cost)) {
                throw std::logic_error(std::string("Ssa::InlineCharge: a preemption check in '") +
                                       cfg.function->name.c_str() + "' has no constant cost: " +
                                       renderInstr(in));
            }
            argRegs.insert(in.callArgs[0]);
            const SuspendBracket br = suspendBracketAt(instrs, i, setSuspend, constantOf);
            if (br.found()) {
                for (Instruction* bracket : {&instrs[br.pre], &instrs[br.post]}) {
                    for (VReg a : bracket->callArgs) argRegs.insert(a);
                    *bracket = Instr::nop();
                }
            }
            Instruction check{OpRegistry::PREEMPT_CHECK};
            check.imm = InstrAccess::packPreemptCheck(static_cast<int32_t>(cost), br.id);
            in = check;
            changed = true;
            // Its kill test folds into it: the JNE after it reads the flags the check leaves (NE
            // only when the actor was killed), which lower_preempt_check sets on its cold path
            // alone -- the hot path pays nothing for the unwind edge.
            const KillTest k = killTestAfter(instrs, i, setSuspend);
            if (k.found()) {
                instrs[k.load] = Instr::nop();
                instrs[k.test] = Instr::nop();
            }
        }
    }
    if (argRegs.empty()) return changed;
    for (auto& blk : cfg.blocks) {
        if (!blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            VRegList uses;
            InstrAccess::getUses(in, uses);
            for (VReg u : uses) argRegs.erase(u);
        }
    }
    // What defined them: a constant, or the frame base's slot LEA. Both pure.
    for (auto& blk : cfg.blocks) {
        if (!blk->irBlock) continue;
        for (Instruction& in : blk->irBlock->instructions)
            if ((in.op == Op::MOV_RI || in.op == Op::LEA_R) && argRegs.count(InstrAccess::getDef(in)))
                in = Instr::nop();
    }
    return changed;
}

static size_t cseNullaryImmDefs(CFG& cfg) {
    auto isCseCandidate = [](Op op) {
        return op == OpRegistry::GLOBAL_ADDR ||
               op == OpRegistry::RODATA_ADDR ||
               op == OpRegistry::FUNC_ADDR;
    };
    // Identity key. FUNC_ADDR uses `funcName`; GLOBAL_ADDR uses its offset PLUS its
    // owning module, because the offset is MODULE-LOCAL -- `base[globalModule] +
    // offset` is the address, so the offset alone does not identify it. RODATA_ADDR
    // needs no owner: there is a single rodata segment at base 0.
    //
    // Omitting globalModule would make every module's offset-N global collide
    // with every other's, and with the program's own: a read of an imported
    // global (`NPOS`) would be silently rewritten to the register already holding
    // the SCRIPT's global at the same offset. available_exprs.cpp declines to CSE
    // these ops and names that exact hazard ("GLOBAL_ADDR: two modules' bases"),
    // delegating here on the strength of this key -- so the key has to carry the
    // identity the delegation assumes.
    //
    // The name is a FUNC_ADDR's callee; the other two ops' is half of their address.
    auto makeKey = [](const Instruction& I) -> uint64_t {
        uint64_t opBits   = static_cast<uint64_t>(I.op) & 0xFFFFull;
        int32_t  offset   = 0;
        uint64_t nameBits = 0ull;
        if (I.op == OpRegistry::FUNC_ADDR) {
            nameBits = static_cast<uint64_t>(I.funcName().index());
        } else {
            const MemOperand a = memOperand(I);
            if (const GlobalAddr* g = std::get_if<GlobalAddr>(&a)) {
                offset   = g->offset;
                nameBits = static_cast<uint64_t>(g->module.index());
            } else {
                offset = std::get<RodataAddr>(a).offset;
            }
        }
        uint64_t dispBits = static_cast<uint64_t>(static_cast<uint32_t>(offset));
        return (opBits << 48) ^ (dispBits << 16) ^ nameBits;
    };

    // The rename map below is BLOCK-LOCAL, so NOPing a duplicate def and
    // redirecting its uses only reaches uses in the SAME block. A def whose vreg
    // is ALSO used in another block (e.g. `data(g)` on a global inlined into a
    // later block of a short-circuit `&&`/`||`) would be deleted with its
    // cross-block uses left dangling -> RegRewrite "use of an undefined value".
    // Precompute each vreg's use-locality: -1 = unused, -2 = used in >1 block,
    // else the single block id its uses live in. Only a def whose rd is used
    // solely within its own block may be CSE'd here (matches the "cross-block CSE
    // is out of scope" contract).
    VRegMap<int> useBlk;
    forEachReachableInstrUses(cfg, [&](const CFGBlock* blk, const Instruction&, const VRegList& u) {
        for (VReg x : u) {
            auto it = useBlk.find(x);
            if (it == useBlk.end()) useBlk[x] = static_cast<int>(blk->id);
            else if (it->second != static_cast<int>(blk->id)) it->second = -2;
        }
    });

    size_t nopped = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        FlatMap<uint64_t, VReg> firstDef;
        VRegMap<VReg>     rename;

        for (auto& I : blk->irBlock->instructions) {
            // Rewrite USE slots first: a subsequent instruction referencing a
            // CSE'd def picks up the canonical vreg. Order matters -- we can't
            // reason about I as a candidate def until its uses are canonical.
            InstrAccess::forEachUseSlot(I, [&](VReg& slot) {
                auto it = rename.find(slot);
                if (it != rename.end()) slot = it->second;
            });

            // A call ends the reuse: materializing the address again after it costs one
            // instruction, holding it across costs a callee-saved register (the frame-slot
            // LEAs follow the same rule, AvailableExprsAnalysis::exprsKilledByCall).
            if (isCallOp(I.op)) { firstDef.clear(); continue; }

            // Then consider I as a CSE candidate. PHIs live at the block head
            // before any GLOBAL_ADDR could appear, so `rename` is empty when
            // they're visited — PHI callArgs are never rewritten by this pass.
            if (!isCseCandidate(I.op) || I.rd == NO_REG) continue;
            uint64_t k = makeKey(I);
            auto it = firstDef.find(k);
            if (it == firstDef.end()) {
                firstDef[k] = I.rd;
            } else {
                // Block-local rename can only reach same-block uses. If this
                // duplicate's vreg is used in another block, deleting its def
                // would strand those uses (RegRewrite "undefined value"); keep it.
                auto ub = useBlk.find(I.rd);
                bool crossBlock = ub != useBlk.end() && ub->second != static_cast<int>(blk->id);
                if (crossBlock) {
                    if (cfgDebugActive())
                        CFG_DEBUG_PRINT("CseNullaryImm", "%s: keep v%d dup (cross-block use)\n",
                                        cfg.function ? cfg.function->name.c_str() : "?", (int)I.rd.num());
                    continue;
                }
                if (cfgDebugActive())
                    CFG_DEBUG_PRINT("CseNullaryImm", "%s: NOP v%d -> v%d (block-local dup)\n",
                                    cfg.function ? cfg.function->name.c_str() : "?",
                                    (int)I.rd.num(), (int)it->second.num());
                rename[I.rd] = it->second;
                I = Instr::nop();
                ++nopped;
            }
        }
    }
    return nopped;
}

// CSE of duplicate PURE CALLS.
//
// Two calls to the same callee with the same argument registers and nothing in
// between that the callee could observe produce the same value, so the second
// can reuse the first's result. This is the consumer purity was built for: it
// is what turns `tre_fp`'s exponential recursion linear, because after
// self-inlining the body holds two calls to `f(n-3)` and collapsing them is the
// whole transform gcc gets from `-fipa-pure-const`.
//
// A SEPARATE PASS FROM Ssa::CSE, and not by preference. That pass value-numbers
// through `Expression`, which holds exactly two operand registers; a call has N
// arguments and a callee identity, neither of which that key can represent.
// Widening it would degrade a structure five other things depend on in order to
// serve one op -- so this follows cseNullaryImmDefs above, which exists for the
// same reason (an op class the general key cannot soundly hold).
//
// BLOCK-LOCAL, matching that sibling's contract. The rename map only reaches
// uses in the same block, so a duplicate whose result is used elsewhere is left
// alone; deleting it would strand those uses as "undefined value" in RegRewrite.
// One run's state: the function's def maps, the available results, the renames, and the
// partial redundancies PRE closes, with a census of every gate the pass can decline at.
struct PureCallCse {
    // IDENTICAL VALUES, NOT IDENTICAL VREGS.
    //
    // Keying on identical argument vregs never matches on the kernel this exists
    // for: after self-inlining, one
    // expansion reaches the shared subtree as `(p-1)-2` and the other as
    // `(p-2)-1` -- the same value through different vregs, and nothing in the
    // pipeline unifies them (reassociation is straight-line, these cross blocks).
    //
    // gcc does not need them unified either. Its PRE value-numbers the ARGUMENT
    // alongside the call, and reports both in one breath:
    //
    //     Found fully redundant value: {plus_expr,n_7(D),-8}
    //     Replaced tre_fp (_54) with _55 in all uses of _47 = tre_fp (_54);
    //
    // So each argument is canonicalized here to (ROOT VREG, CONSTANT DELTA) by
    // walking its def chain through copies and constant addend links. Both
    // spellings above resolve to the same (n, -4) and the calls then key equal.
    // This is a KEYING change only -- no IR is rewritten, so it cannot disturb
    // anything that depends on the addend chains staying as they are.
    struct Addend {
        VReg    root;
        int64_t delta;
        bool operator==(const Addend& o) const { return root == o.root && delta == o.delta; }
    };

    struct CallKey {
        const CallableInfo*  callee;
        std::vector<Addend>  args;
        uint8_t              size;
        uint32_t             flags;
        bool operator==(const CallKey& o) const {
            return callee == o.callee && size == o.size && flags == o.flags && args == o.args;
        }
    };
    struct CallKeyHash {
        size_t operator()(const CallKey& k) const {
            size_t h = std::hash<const void*>()(k.callee);
            h ^= std::hash<uint8_t>()(k.size) << 3;
            h ^= std::hash<uint32_t>()(k.flags) << 5;
            for (const Addend& a : k.args) {
                h = h * 1099511628211ull ^ std::hash<VReg>()(a.root);
                h = h * 1099511628211ull ^ std::hash<int64_t>()(a.delta);
            }
            return h;
        }
    };

    // A partial redundancy that can be closed by INSERTING the value where it is
    // missing -- the P in PRE. Recorded during the walk and applied after it, so
    // nothing mutates the IR while it is being scanned.
    struct PreOpp {
        Instruction proto;                                 // the redundant call
        std::vector<Addend> args;                          // canonical arguments
        CFGBlock* merge = nullptr;                         // where the phi goes
        std::vector<CFGBlock*> needIt;                     // preds to insert into
        std::vector<std::pair<CFGBlock*, VReg>> haveEdges; // preds that already have it
        VReg redundantDef = NO_REG;                        // def the phi replaces
    };

    // An available result: where it was computed, and which vreg holds it.
    struct Avail { CFGBlock* block; VReg reg; };

    CFG& cfg;
    // THE PURITY OF THE FUNCTION WE ARE INSIDE, computed locally.
    //
    // `inferPurity` is interprocedural and can only publish once every body is
    // final, which is after this pipeline -- so mid-pipeline a same-unit callee
    // still reads NEITHER and this pass sees nothing (candidates=0
    // across a whole selftest). gcc has the same split and solves it the same
    // way: `local-pure-const` is a per-function pass inside the ordinary
    // pipeline, separate from `ipa-pure-const`.
    //
    // Self-calls are the case that matters here -- `tre_fp` calling itself is
    // exactly the recursion whose duplicates inlining created -- and a local
    // answer covers it with no ordering requirement at all.
    const CallableInfo* self;
    CallableInfo::Purity selfPurity;
    // One def per vreg under strict SSA, so a def map is exact and a walk
    // terminates; and the defining BLOCK per vreg, so an insertion site can be
    // checked for whether the values it would need actually reach it. Built once
    // for the function.
    VRegMap<const Instruction*> defOf;
    VRegMap<CFGBlock*> defBlockOf;
    // Census: every gate this pass can decline at, counted. "It did not fire" is
    // the expected first result and says nothing about WHICH gate refused --
    // no callee fact, an impure callee, a killed entry, or a cross-block use.
    size_t seenCalls = 0, noTarget = 0, impure = 0, candidates = 0;
    size_t killed = 0, partial = 0, insertable = 0;
    std::vector<PreOpp> preOpps;
    std::unordered_map<CallKey, std::vector<Avail>, CallKeyHash> avail;
    // dup def -> the dominating def to use instead. Applied function-wide AFTER
    // the walk: the replacement dominates the duplicate, so it dominates every
    // use of the duplicate too, and a same-block rename would strand the rest.
    VRegMap<VReg> replace;
    size_t nopped = 0;

    explicit PureCallCse(CFG& c);
    CallableInfo::Purity purityOf(const CallableInfo* ci) const;
    Addend resolveAddend(VReg v) const;
    void traceCall(const CFGBlock* blk, const Instruction& I) const;
    void scanBlock(CFGBlock* blk);
    void notePartial(CFGBlock* blk, const Instruction& I, const CallKey& key, VReg def,
                     const std::vector<Avail>& avails);
    size_t insertPre();
};

PureCallCse::PureCallCse(CFG& c)
    : cfg(c),
      self(c.function ? c.function->callable : nullptr),
      selfPurity((self && c.function) ? localBodyPurity(*c.function, self)
                                      : CallableInfo::Purity::NEITHER) {
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const auto& I : blk->irBlock->instructions) {
            VReg d = InstrAccess::getDef(I);
            if (d == NO_REG) continue;
            defOf.emplace(d, &I);
            defBlockOf.emplace(d, blk.get());
        }
    }
}

CallableInfo::Purity PureCallCse::purityOf(const CallableInfo* ci) const {
    return (ci && ci == self) ? selfPurity : (ci ? ci->purity : CallableInfo::Purity::NEITHER);
}

PureCallCse::Addend PureCallCse::resolveAddend(VReg v) const {
    int64_t delta = 0;
    // Bounded by the def count: strict SSA has no def cycles except through
    // phis, which are not links, but the bound makes that argument local.
    // Through VALUE copies only: a root must be one value, and a machine
    // register is many (two calls' `mov v, rax` keyed equal and merged).
    for (size_t hops = 0; hops < defOf.size() + 1; ++hops) {
        auto it = defOf.find(v);
        if (it == defOf.end()) break;
        const Instruction& D = *it->second;
        if (VReg s = InstrAccess::valueCopySource(*cfg.function, D); s != NO_REG) { v = s; continue; }
        if ((D.op == Op::ADD_RI || D.op == Op::SUB_RI) && x64::isVirtualReg(D.rs1)) {
            delta += (D.op == Op::ADD_RI) ? D.imm : -D.imm;
            v = D.rs1;
            continue;
        }
        break;
    }
    return { v, delta };
}

// Every call, with everything the decision turns on. A per-call line
// rather than a tally, because "0 fired" has four different causes
// and only the callee's own purity state distinguishes them: a
// missing target, a genuinely impure callee, and a callee whose fact
// was never COMPUTED all look identical from the outside.
void PureCallCse::traceCall(const CFGBlock* blk, const Instruction& I) const {
    std::string args;
    for (VReg a : I.callArgs) {
        if (!args.empty()) args += ",";
        // Raw vreg AND its canonical (root,delta). The whole point of
        // the keying change is that these two disagree, so printing
        // only one of them cannot show whether it worked.
        Addend r = resolveAddend(a);
        args += "v" + std::to_string((int)a.num()) + "=>[v"
              + std::to_string((int)r.root.num()) + ","
              + std::to_string((long long)r.delta) + "]";
    }
    const CallableInfo* c = I.callTarget();
    CFG_DEBUG_PRINT("CsePureCalls",
        "%s %s: call '%s' purity=%s computed=%d args=[%s] def=v%d\n",
        cfg.function ? cfg.function->name.c_str() : "?", blockId(blk).c_str(),
        c ? c->mangledName.c_str() : "(no target)",
        !c ? "?"
           : purityOf(c) == CallableInfo::Purity::CONSTANT ? "CONST"
           : purityOf(c) == CallableInfo::Purity::PURE     ? "PURE" : "NEITHER",
        c ? (int)c->purityComputed : -1,
        args.c_str(), (int)InstrAccess::getDef(I).num());
}

// The key MATCHED but nothing dominates: the value is PARTIALLY redundant,
// available on some paths into this block and not others -- which is what the
// P in PRE is for. Classify it precisely: for each predecessor, is the value
// already available at the END of that predecessor (some computation
// dominating it)? A pred that HAS it needs nothing; a pred that lacks it is
// where a copy would go. Naming the blocks is what separates "the keys never
// matched" from "they matched and the control flow refused", which are
// different problems.
void PureCallCse::notePartial(CFGBlock* blk, const Instruction& I, const CallKey& key, VReg def,
                              const std::vector<Avail>& avails) {
    ++partial;
    // FIND THE MERGE WHERE AVAILABILITY DIVERGES, which is
    // not always this block's own predecessor. In the shape
    // self-inlining produces, the redundant call sits in a
    // block with ONE predecessor and that predecessor is the
    // merge -- the value came in on one of ITS edges. A
    // one-level check reports `have=-` and gives up.
    //
    // Full GVN-PRE answers this with availability and
    // anticipability dataflow over the whole CFG. Walking up
    // single-predecessor chains to the nearest join reaches
    // the same insertion point for the shape we actually
    // have, without the dataflow.
    auto availableAtEndOf = [&](CFGBlock* p) {
        for (const Avail& a : avails)
            if (DominanceAnalysis::dominates(a.block, p)) return true;
        return false;
    };
    CFGBlock* merge = blk;
    for (size_t hop = 0; hop < cfg.blocks.size(); ++hop) {
        if (merge->predecessors.size() != 1) break;
        CFGBlock* p = merge->predecessors[0];
        if (availableAtEndOf(p)) { merge = p; break; }
        merge = p;
    }
    std::vector<CFGBlock*> haveIt, needIt;
    bool allInsertable = merge->predecessors.size() > 1;
    for (CFGBlock* pred : merge->predecessors) {
        if (availableAtEndOf(pred)) { haveIt.push_back(pred); continue; }
        needIt.push_back(pred);
        // A pred that lacks the value can only take a copy if
        // this merge is its ONLY successor; otherwise the edge
        // is critical and the insertion would also land on a
        // path that never wanted the value.
        if (pred->successors.size() != 1) allInsertable = false;
    }
    if (cfgDebugActive()) {
        auto names = [](const std::vector<CFGBlock*>& v) {
            std::string s;
            for (CFGBlock* b : v) {
                if (!s.empty()) s += ",";
                s += "b" + std::to_string(b->id);
            }
            return s.empty() ? std::string("-") : s;
        };
        CFG_DEBUG_PRINT("CsePureCalls",
            "%s blk%zu: PARTIAL '%s' merge=b%zu have=%s need=%s %s\n",
            cfg.function ? cfg.function->name.c_str() : "?",
            blk->id, I.callTarget()->mangledName.c_str(),
            (size_t)merge->id,
            names(haveIt).c_str(), names(needIt).c_str(),
            (!haveIt.empty() && !needIt.empty() && allInsertable)
                ? "-> INSERTABLE" : "-> no");
    }
    if (haveIt.empty() || needIt.empty() || !allInsertable) return;
    ++insertable;
    // The value has to be REBUILDABLE in the block that
    // lacks it: the call's arguments are computed at the
    // redundant site, not there. The canonical key is
    // what makes that possible -- (root, delta) says the
    // argument is `root + delta`, so it can be
    // re-derived anywhere the ROOT reaches.
    bool rootsReach = true;
    for (const Addend& a : key.args) {
        auto db = defBlockOf.find(a.root);
        for (CFGBlock* np : needIt) {
            const bool ok = (db == defBlockOf.end())   // param / entry value
                         || DominanceAnalysis::dominates(db->second, np);
            if (!ok) { rootsReach = false; break; }
        }
        if (!rootsReach) break;
    }
    if (!rootsReach) return;
    PreOpp opp;
    opp.proto  = I;
    opp.args   = key.args;
    opp.merge  = merge;
    opp.needIt = needIt;
    for (CFGBlock* hp : haveIt) {
        VReg r = NO_REG;
        for (const Avail& a : avails)
            if (DominanceAnalysis::dominates(a.block, hp)) { r = a.reg; break; }
        opp.haveEdges.push_back({hp, r});
    }
    opp.redundantDef = def;
    preOpps.push_back(std::move(opp));
}

// One block of the walk: the PURE entries a memory write kills, and each call either
// reused, noted as a partial redundancy, or recorded as available.
void PureCallCse::scanBlock(CFGBlock* blk) {
        // PURE results are tracked per block and killed by any store; CONST
        // results live in `avail` and are reusable anywhere they dominate.
        std::unordered_map<CallKey, VReg, CallKeyHash> firstDef;

        for (auto& I : blk->irBlock->instructions) {
            // ANYTHING THAT WRITES MEMORY INVALIDATES EVERY PURE ENTRY. A PURE
            // callee reads memory, so a store between two calls to it can change
            // what the second returns. CONST entries survive -- a callee that
            // reads nothing cannot notice a store -- which is the entire reason
            // the lattice has two levels above NEITHER rather than one.
            //
            // Deliberately blunt: any store kills every PURE entry, with no
            // attempt to ask whether it aliases what the callee reads. We have no
            // alias analysis, so the memory dependence layer's limits are this
            // consumer's limits.
            const bool storesToMemory = writesMemory(I.op);
            const bool opaqueCall =
                (I.op == OpRegistry::CALL &&
                 (!I.callTarget() || purityOf(I.callTarget()) == CallableInfo::Purity::NEITHER)) ||
                I.op == OpRegistry::CALL_INDIRECT ||
                I.op == OpRegistry::CORO_YIELD ||
                isAggregateMemOp(I.op);
            if (storesToMemory || opaqueCall) {
                for (auto it = firstDef.begin(); it != firstDef.end(); ) {
                    if (purityOf(it->first.callee) == CallableInfo::Purity::PURE) {
                        it = firstDef.erase(it);
                        ++killed;
                    } else {
                        ++it;
                    }
                }
            }

            if (I.op != OpRegistry::CALL) continue;
            ++seenCalls;
            if (cfgDebugActive()) traceCall(blk, I);
            if (!I.callTarget()) { ++noTarget; continue; }
            if (purityOf(I.callTarget()) == CallableInfo::Purity::NEITHER) { ++impure; continue; }
            ++candidates;
            // A call whose result is unused is not a CSE candidate; it is DCE's
            // problem, and DCE may not remove it anyway.
            const VReg def = InstrAccess::getDef(I);
            if (def == NO_REG) continue;

            // Arguments canonicalized to (root, delta), so two spellings of one
            // value key equal. See the note on Addend above.
            std::vector<Addend> keyArgs;
            keyArgs.reserve(I.callArgs.size());
            for (VReg a : I.callArgs) keyArgs.push_back(resolveAddend(a));
            CallKey key{I.callTarget(), std::move(keyArgs), I.size,
                        static_cast<uint32_t>(I.flags)};

            const bool isConst =
                purityOf(I.callTarget()) == CallableInfo::Purity::CONSTANT;

            VReg reuse = NO_REG;
            if (isConst) {
                // CONST reads nothing, so no store can invalidate it and the
                // only requirement is that the earlier computation DOMINATES
                // this one -- which under strict SSA is exactly availability.
                auto it = avail.find(key);
                if (it != avail.end()) {
                    for (const Avail& a : it->second) {
                        if (DominanceAnalysis::dominates(a.block, blk)) {
                            reuse = a.reg;
                            break;
                        }
                    }
                    if (reuse == NO_REG) notePartial(blk, I, key, def, it->second);
                }
            } else {
                // PURE reads memory, so reuse stays within one block, where the
                // kill above is exact. Crossing blocks would need a memory
                // dependence answer we do not have.
                auto it = firstDef.find(key);
                if (it != firstDef.end()) reuse = it->second;
            }

            if (reuse == NO_REG) {
                if (isConst) avail[key].push_back({ blk, def });
                else         firstDef.emplace(std::move(key), def);
                continue;
            }
            if (cfgDebugActive())
                CFG_DEBUG_PRINT("CsePureCalls", "%s blk%zu: NOP v%d -> v%d, call '%s' (%s)\n",
                                cfg.function ? cfg.function->name.c_str() : "?", blk->id,
                                (int)def.num(), (int)reuse.num(), I.callTarget()->mangledName.c_str(),
                                isConst ? "CONST" : "PURE");
            replace[def] = reuse;
            I = Instr::nop();
            ++nopped;
        }
}

    // ---- PRE: close the partial redundancies -------------------------------
    //
    // For each opportunity: rebuild the value in every predecessor that lacks
    // it, merge the incoming values with a phi, and let the redundant call be
    // replaced by that phi through the same rename pass everything else uses.
    //
    // Inserting a CALL on a path that did not have one is SPECULATION, and it is
    // only sound because the callee is CONST and terminating: no memory effect,
    // no non-termination, so the sole cost is the work itself. Anything weaker
    // than that would need profitability information this does not have.
    // Returns how many calls it inserted.
size_t PureCallCse::insertPre() {
    static const bool prePureCalls = kPrePureCalls.asBool();
    std::vector<PhiFixup> phiFixups;
    // TWO counters, because the two traces want different quantities.
    // `insertedTotal` is the whole-function figure the SUMMARY prints
    // (`pre-inserted=`); `inserted` below is per opportunity, for the
    // per-opportunity line.
    size_t insertedTotal = 0;
    if (prePureCalls && !preOpps.empty()) {
        // ONE minter for every opportunity, seeded once outside the loop. It owns
        // the clamp to `kFirstVirtualReg` -- `frameMaxValueId` can be 0 on a small
        // leaf whose params already sit at vregs 16/17 (region_map.cpp), and a name
        // below the boundary silently becomes that machine register, which LICM once
        // shipped as `mov rsp, 4096` -- plus the
        // high-water publish and the class carry. See vreg_minter.h.
        VRegMinter minter(cfg);
        // Where each redundant call sits: the blocks naming its result (it is an original
        // call, so the insertions below never move it out of them).
        const MentionIndex callMentions(cfg);
        for (PreOpp& opp : preOpps) {
            // Per opportunity, and REPORTED rather than only counted. The trace
            // reports how many predecessors actually received a rebuilt call, not
            // how many NEED the value (`opp.needIt.size()`): the loop skips any
            // predecessor without an irBlock, so the two differ exactly when
            // something is wrong.
            size_t inserted = 0;
            // A NEW VREG CARRYING AN FP VALUE MUST BE DECLARED FP. Register class
            // is not carried on the instruction, it is membership of `xmmVirtuals`
            // -- so a freshly minted name holding a double that is not in that set
            // gets allocated as a GPR and the value is shredded (tre_fp would
            // return 42657 instead of 28657 if the inserted call's result and the
            // merge phi were doubles minted as integers).
            //
            // The rebuilt call's result and the merge phi both STAND IN for
            // `opp.redundantDef`, so `mintLike` off it is exactly right, and it
            // carries the width too.
            auto mintForDef = [&]() { return minter.mintLike(opp.redundantDef); };
            // PhiFixup keys on the IR BasicBlock, so convert once here rather
            // than juggling the two block types below.
            std::vector<std::pair<BasicBlock*, VReg>> edges;
            for (auto& he : opp.haveEdges)
                if (he.first && he.first->irBlock) edges.push_back({he.first->irBlock, he.second});
            for (CFGBlock* np : opp.needIt) {
                if (!np->irBlock) continue;
                auto& nins = np->irBlock->instructions;
                size_t at = insertPosBeforeTerminators(nins);
                // Rebuild each argument as `root + delta` -- the canonical form
                // the key already carries. A zero delta is the root itself.
                VRegArgs argRegs;
                for (const Addend& a : opp.args) {
                    if (a.delta == 0) { argRegs.push_back(a.root); continue; }
                    // `root + delta` is the root's own value biased, so it takes the
                    // root's class.
                    VReg av = minter.mintLike(a.root);
                    Instruction add = (a.delta > 0)
                        ? Instr::add_ri(av, a.root, a.delta)
                        : Instr::sub_ri(av, a.root, -a.delta);
                    add.size = opp.proto.operandBytes();
                    nins.insert(nins.begin() + at, add);
                    ++at;
                    argRegs.push_back(av);
                }
                Instruction cl = opp.proto;
                cl.setCallResult(mintForDef());
                cl.callArgs   = std::move(argRegs);
                nins.insert(nins.begin() + at, cl);
                edges.push_back({np->irBlock, cl.callResult()});
                ++inserted;
            }
            // The phi goes at the top of the merge, after any phis already there.
            auto& mins = opp.merge->irBlock->instructions;
            const size_t phiAt = cfgAfterPhis(*opp.merge->irBlock);
            VReg phiReg = mintForDef();
            mins.insert(mins.begin() + phiAt, Instr::phi(phiReg, {}));
            // Recorded as (pred IR block -> value): the argument ORDER is only
            // knowable after rebuildEdges, which is what applyPhiFixups is for.
            PhiFixup fx;
            fx.block = opp.merge->irBlock;
            fx.idx   = static_cast<int>(phiAt);
            fx.edges = edges;
            phiFixups.push_back(std::move(fx));
            // The redundant call becomes the phi, through the existing rename.
            replace[opp.redundantDef] = phiReg;
            for (CFGBlock* blk2 : callMentions.blocksOf(opp.redundantDef)) {
                if (!blk2->reachable || !blk2->irBlock) continue;
                for (auto& I2 : blk2->irBlock->instructions)
                    if (InstrAccess::getDef(I2) == opp.redundantDef &&
                        I2.op == OpRegistry::CALL) { I2 = Instr::nop(); break; }
            }
            ++nopped;
            if (cfgDebugActive())
                CFG_DEBUG_PRINT("CsePureCalls",
                    "%s: PRE inserted into %zu of %zu pred(s), phi v%d in %s, "
                    "killed v%d\n",
                    cfg.function ? cfg.function->name.c_str() : "?",
                    inserted, opp.needIt.size(), (int)phiReg.num(), blockId(opp.merge).c_str(),
                    (int)opp.redundantDef.num());
            insertedTotal += inserted;
        }
        cfg.rebuildEdges();
        applyPhiFixups(phiFixups);
    }
    return insertedTotal;
}

static size_t csePureCalls(CFG& cfg, AnalysisManager& am) {
    // Reuse is availability, and availability under strict SSA is dominance.
    am.getResult<DominanceAnalysis>(cfg);
    PureCallCse c(cfg);

    // NO use-locality map here, unlike cseNullaryImmDefs. That pass renames
    // block-locally and so must refuse a duplicate whose result is read
    // elsewhere; this one rewrites function-wide at the end, which is what a
    // dominance-based reuse requires and what makes the question moot.
    // In reverse post-order, so a computation is recorded before every block it dominates
    // and before the merge its value reaches: the walk reads availability from what it has
    // already seen. In storage order an unrolled copy's blocks come out of step, and a
    // repeated `fib(n - 3)` whose first computation was stored after it stayed a second call.
    for (CFGBlock* blk : cfg.reversePostOrder())
        if (blk->reachable && blk->irBlock) c.scanBlock(blk);
    const size_t insertedTotal = c.insertPre();

    // Function-wide rewrite of every use of a replaced def. Done after the walk
    // rather than inline, because a dominance-based reuse can be read in a block
    // the defining one merely dominates -- a block-local rename would leave
    // those uses pointing at the NOP'd def ("use of an undefined value").
    applyUseRenames(cfg, c.replace);
    if (cfgDebugActive() && c.seenCalls)
        CFG_DEBUG_PRINT("CsePureCalls",
            "%s SUMMARY: self-local-purity=%s calls=%zu no-target=%zu impure=%zu"
            " candidates=%zu killed-entries=%zu partial-redundant=%zu insertable=%zu"
            " pre-inserted=%zu cse'd=%zu\n",
            cfg.function ? cfg.function->name.c_str() : "?",
            c.selfPurity == CallableInfo::Purity::CONSTANT ? "CONST"
                : c.selfPurity == CallableInfo::Purity::PURE ? "PURE" : "NEITHER",
            c.seenCalls, c.noTarget, c.impure, c.candidates, c.killed, c.partial, c.insertable,
            insertedTotal, c.nopped);
    return c.nopped;
}

// Address-mode folding. Pre-RA, strict-SSA pass that
// folds a load's address-computation tree into the x86 `[base + index*scale +
// Function-wide use map over strict-SSA IR. getUses is the canonical extractor
// (rs1/rs2/rs3/callArgs/...), so callers never enumerate operand slots by hand.
using SsaUseMap = VRegMap<std::vector<Instruction*>>;
static SsaUseMap buildSsaUseMap(CFG& cfg) {
    SsaUseMap usesOf;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& I : blk->irBlock->instructions) {
            VRegList u; InstrAccess::getUses(I, u);
            for (VReg x : u) usesOf[x].push_back(&I);
        }
    }
    return usesOf;
}

// Retire a def that has turned out to be a plain copy of `src`: rewire every use
// of its rd to `src`, then NOP it. The operand list is written out because there
// is no generic setter to pair with getUses -- keeping it in ONE place is what
// stops the next caller forgetting callArgs (a missed slot leaves a use of a
// NOP'd def, which reads as a wild register only much later).
static void replaceUsesAndNop(Instruction* def, VReg src, SsaUseMap& usesOf) {
    auto rit = usesOf.find(def->rd);
    if (rit != usesOf.end())
        for (Instruction* U : rit->second) {
            if (U->rs1 == def->rd) U->rs1 = src;
            if (U->rs2 == def->rd) U->rs2 = src;
            if (U->rs3 == def->rd) U->rs3 = src;
            for (VReg& a : U->callArgs) if (a == def->rd) a = src;
        }
    *def = Instr::nop();
}

// The extension that defines `v`, seen THROUGH full-width register copies.
//
// Looking exactly ONE step back misses the shape that pass exists to remove, because IRGen
// threads an already-widened index through a plain copy on the way to the next
// array access. hmap's probe loop is the case:
//
//     b8   movx v80, v79        <- the real, load-bearing widening of `h`
//     b12  mov  v85, v80        <- copy, so `keys[h]` can scale it
//     b13  movx v89, v85        <- REDUNDANT, but its def is a MOV_RR, not a
//                                  MOVX_RR, so the one-step test bailed here
//
// Only a FULL-WIDTH copy is transparent. A 32-bit `mov` truncates to the low
// half, and an extension of THAT is load-bearing, not redundant -- the same
// distinction elimRedundantExt's width test draws for stacked extensions.
//
// amMatchAddr walks this same chain, but it CONSUMES the copies it crosses
// (pushing them to `consumed` so the fold can delete them). This walk only
// READS, so the two cannot share an implementation.
// `allowLoadSource` -- accept a widening LOAD (isZeroExtendingLoad) as an establishing
// extension, not just a widening MOVE. A `movzx r64, byte [mem]` fills the whole
// register exactly as `movzx r64, r32` does, so for a caller that only reads the
// result's WIDTH and SIGNEDNESS the two are interchangeable.
//
// IT IS OPT-IN BECAUSE THE TWO CALLERS USE THE RESULT DIFFERENTLY, and one of
// them cannot take a load. `narrowUsesSkipExtension` rewires a narrow use to
// read `D->rs1`, the value from BEFORE the extension: on a MOVX_RR that is the
// narrow register, but on a MOVX_RM it is the ADDRESS BASE. Rewiring a use to
// read a pointer is a miscompile, so that caller passes false. `elimRedundantExt`
// reads only extWidth/FLAG_SIGNED off the result and passes true.
// A whole-register move that merely FORWARDS its source: `mov rd, rs1` with no
// second operand, no FP end, and no narrowing width. It asserts nothing about
// the value's upper bits on its own -- whatever rs1 had, rd now has -- so every
// question about those bits has to pass through it to the real producer.
//
// Shared because two rules ask it and they must not drift: `definingExtThroughCopies`
// walks these to find a defining extension, and `producesFullWidthValue` has to
// walk the same ones to avoid reading a copy's own `size` as a claim.
static bool isForwardingRegCopy(const Instruction* d) {
    return InstrAccess::virtualCopySource(*d) != NO_REG &&
           !d->isRdFP() && !d->isRsFP() &&
           (d->size == 0 || d->size == 8);
}

// Calls `at(v, def)` for `v` and for each value it forwards from through full-width copies,
// stopping as soon as `at` returns true (the result). `def` is null where `v` has no def.
//
// `readBytes` < 8: the caller reads only the low `readBytes` of `v`, so a NARROW register
// copy at least that wide forwards them too, and the walk crosses it, recording it in
// `*crossedNarrow`. Past such a copy the values agree in those bytes only.
template <class At>
static bool walkForwardingCopies(VReg v, const DefInstrMap& defOf,
                                 uint8_t readBytes, const Instruction** crossedNarrow, At at) {
    for (int depth = 0; depth < 8; ++depth) {   // SSA => no cycle; bound anyway
        const Instruction* d = defInstrOf(defOf, v);
        if (at(v, d)) return true;
        if (!d) return false;
        if (!isForwardingRegCopy(d)) {
            const bool narrowCopy = readBytes < 8 && InstrAccess::virtualCopySource(*d) != NO_REG &&
                                    !d->isRdFP() && !d->isRsFP() && d->size >= readBytes;
            if (!narrowCopy) return false;
            if (crossedNarrow) *crossedNarrow = d;
        }
        v = d->rs1;
    }
    return false;
}

// A load that establishes an extension of its own width: a widening MOVX_RM, or a
// plain 4-byte GPR load, which zero-fills bits 32..63 as every 32-bit register write
// does on x86 (the interpreter's set32 likewise) -- so to the readers of
// definingExtThroughCopies it is an unsigned extension from 4 bytes. A widen of a u32
// loaded from a table (`size_t(trans[i])`, the lazy DFA's step) is then a copy, not a
// `mov r32, r32` on the load's dependency chain. A signed-flagged one is left out:
// the readers would take its flag for a sign fill the load never did.
static bool isZeroExtendingLoad(const Instruction* d) {
    if (d->op == Op::MOVX_RM) return true;
    return d->op == Op::MOV_RM && !d->isRdFP() && d->size == 4 && !d->hasFlag(FLAG_SIGNED);
}

static const Instruction* definingExtThroughCopies(
        VReg v, const DefInstrMap& defOf,
        bool allowLoadSource, uint8_t readBytes, const Instruction** crossedNarrow) {
    const Instruction* ext = nullptr;
    walkForwardingCopies(v, defOf, readBytes, crossedNarrow, [&](VReg, const Instruction* d) {
        if (d && (d->op == Op::MOVX_RR || (allowLoadSource && isZeroExtendingLoad(d)))) ext = d;
        return ext != nullptr;
    });
    return ext;
}

// A NARROW use of a widened value can read the value from BEFORE the extension,
// which takes the extension off whatever dependency chain that use belongs to.
//
// IRGen widens an array index IN PLACE, so the indexed VARIABLE'S own value
// becomes the widened one and its update chain reads through the extension. In
// hmap's probe loop that puts the sext inside the RECURRENCE:
//
//     v79 (phi) -> movx v80 -> ... -> add +1 -> and mask -> v99 -> v79
//
// while the ops doing the updating (`h = (h + 1) & mask`) are 32-bit and cannot
// see anything the extension established. gcc keeps that recurrence narrow in
// %eax and widens into a separate %rdx. Rewiring only the narrow uses reaches
// the same shape without touching the ADDRESS uses, which genuinely need the
// canonical 64-bit form and are what foldAddressModes folds next.
//
// WIDTH IS THE SOUNDNESS CONDITION, not a heuristic. `movsx r32, r8b` leaves
// bits 8..31 holding sign bits the SOURCE register does not have, so a 4-byte
// use of the result is NOT a 4-byte use of the source. Only a use no wider than
// the extension's SOURCE width may be rewired; there the two are bit-identical.
//
// REGISTER-ONLY OPS ONLY. A use sitting in a memory operand is an address term,
// where the upper bits decide the address -- the very thing the index widening
// exists to get right. Those are excluded by construction here.
//
// GATED ON THE EXTENSION'S SOURCE BEING A LOOP PHI, which is what makes this
// free rather than a trade. A loop phi is live across the ENTIRE loop by
// definition -- the back edge feeds it -- so reading it at another point inside
// that loop cannot extend its live range, and the rewire costs nothing.
//
// The unconditional form loses: done from the IRGen side for every signed index
// in the program (PHORM_IDX_WIDEN_VALUE) it regresses hmap_mixed +1.42% and
// qsort_int +12.76%, because off a recurrence the pre-extension value's live
// range really does grow and the scale fold is lost.
//
// DEFAULT OFF (PHORM_NARROW_SKIP_EXT). It reaches gcc's shape on hmap's probe
// loop (the recurrence becomes `inc ebx / and ebx` alone, the scale fold
// SURVIVES, the instruction count is unchanged) but is neutral on the clock,
// because that loop is bound by its LOADS (`used[h]`, `keys[h]`), not by its ALU
// recurrence. Kept, gated off, because it is correct and free: if a case turns
// up that is ALU-bound rather than load-bound, this is the machinery for it. The
// second gate, narrow-skip-ext-carried (default on), admits any use on a
// loop-carried cycle whatever defines the source: there the extension is on the
// loop's latency.
//
// A pressure-gated variant reading SsaLivenessResult::liveBefore does not work
// here: at this point in the pipeline the flat per-point buffer is not built
// (`liveWordsEmpty()` is true, the regional path is in use), so the gate would
// read nothing.
//
// Register-only integer ALU ops: no memory operand, so every register slot is a
// VALUE and none is an address term. Deliberately excludes every _RM/_MR/_MI
// form -- a use inside a memory operand is an address, where the upper bits the
// extension establishes are exactly what makes the address right.
static bool isNarrowRewirableOp(Op op) {
    switch (op) {
        case Op::ADD_RR: case Op::SUB_RR: case Op::IMUL_RR:
        case Op::AND_RR: case Op::OR_RR:  case Op::XOR_RR:
        case Op::ADD_RI: case Op::SUB_RI: case Op::IMUL_RI:
        case Op::AND_RI: case Op::OR_RI:  case Op::XOR_RI:
        case Op::SHL_RI: case Op::SHR_RI: case Op::SAR_RI:
        case Op::CMP_RR: case Op::CMP_RI: case Op::TEST_RR:
            return true;
        default: return false;
    }
}

// Every instruction reading each vreg, a user once a read.
using ReaderLists = VRegLists<Instruction*>;

static ReaderLists readersOf(const CFG& cfg) {
    ReaderLists readers;
    VRegList uses;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (Instruction& in : blk->irBlock->instructions) {
            uses.clear();
            InstrAccess::getUses(in, uses);
            for (VReg u : uses) if (u != NO_REG) readers.push(u, &in);
        }
    }
    return readers;
}

// readersOf at the first question, for a pass that asks only of a candidate: most functions
// have none. What a pass changes after that, the lists do not follow.
struct ReadersOnDemand {
    const CFG& cfg;
    std::optional<ReaderLists> built{};
    const ReaderLists& get() {
        if (!built) built = readersOf(cfg);
        return *built;
    }
};

// Whether `u` reads at most the low `w` bytes of `v`: a register-only ALU op or an extension
// of that size, a store's value, or the register operand of a load-fused ALU op or compare.
// False for an address term, and for an op not listed (narrowWideLoads says why each reads so).
static bool readsOnlyLowBytes(const Instruction& u, VReg v, uint8_t w) {
    if (u.size < 1 || u.size > w) return false;
    if (isNarrowRewirableOp(u.op) || u.op == Op::MOVX_RR) return true;
    switch (u.op) {
        case Op::ADD_RM: case Op::SUB_RM: case Op::IMUL_RM:
        case Op::AND_RM: case Op::OR_RM:  case Op::XOR_RM:
        case Op::CMP_RM: case Op::TEST_RM:
            return u.rs1 == v && u.rs2 != v && u.rs3 != v;
        default:
            return u.op == Op::MOV_MR && u.rs1 == v && u.rd != v && u.rs2 != v;
    }
}

// The first instruction that may read a byte of `v` above its low `w`, null for none.
//
// An instruction that reads only the low bytes can still pass the others on. A full-width copy
// does, and so does a 1- or 2-byte ALU op: x86 writes that much of the destination register and
// leaves the rest as the operand tied to it had it, either one, since the allocator may commute.
// IRGen relies on that: `t[a ^ b]` of two u8s indexes by the xor with no extension of its own,
// its inputs being extended. So the bytes are unread only if they are unread in the result too.
static const Instruction* firstWideRead(VReg v, uint8_t w, const ReaderLists& readers) {
    VRegSet seen;
    VRegList work;
    auto follow = [&](VReg r) { if (seen.insert(r).second) work.push_back(r); };
    follow(v);
    while (!work.empty()) {
        const VReg at = work.back();
        work.pop_back();
        for (const Instruction* u : readers.of(at)) {
            const bool copy = isForwardingRegCopy(u);
            if (!copy && !readsOnlyLowBytes(*u, at, w)) return u;
            const bool keepsUpper = copy || (u->size < 4 && u->op != Op::MOVX_RR);
            const VReg result = keepsUpper ? InstrAccess::getDef(*u) : NO_REG;
            if (result == NO_REG) continue;
            // A physical register is an argument or the return value: its reader names no operand.
            if (!x64::isVirtualReg(result)) return u;
            follow(result);
        }
    }
    return nullptr;
}

Flag kUnreadExtensions{"unread-extensions", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                       "SSA: an extension whose every use reads only the bytes it extends is a copy of its source, and a 1- or 2-byte load zero-extends where a zero extension of it follows; =0 keeps both extensions"};

// The extensions nothing reads. `mov [p], char(c + add)` sign-extends the byte sum and stores one
// byte of it; `u8 c = p[i]` of a char* loads with a sign extension and zero-extends the result.
// - A register extension from w bytes whose every use reads at most w is a copy: those bytes are
//   its source's.
// - A sign-extending load of w (1 or 2) bytes, every use reading at most w, may zero-extend
//   instead; done where one of them is the zero extension from w bytes, which is then a copy.
// Runs beside narrowWideLoads, and for its reason: no later pass may add a wider use.
static size_t dropUnreadExtensions(CFG& cfg) {
    static const bool on = kUnreadExtensions.asBool();
    if (!on) return 0;
    size_t n = 0;
    auto toCopy = [&](Instruction& in) {
        CFG_DEBUG_PRINT("UnreadExt", "  copy: %s\n", renderInstr(in).c_str());
        in.op = Op::COPY;
        in.size = 8;
        in.clearFlag(FLAG_SIGNED);
        ++n;
    };
    ReadersOnDemand readers{cfg};
    auto allReadLow = [&](VReg v, uint8_t w) { return !readers.get().empty(v) && !firstWideRead(v, w, readers.get()); };
    auto hasZeroExtension = [&](VReg v, uint8_t w) {
        for (const Instruction* u : readers.get().of(v))
            if (u->op == Op::MOVX_RR && u->size == w && !u->hasFlag(FLAG_SIGNED)) return true;
        return false;
    };
    // Loads first: an extension made a copy below no longer reads by its size.
    VRegMap<uint8_t> zeroedFrom;   // a load made zero-extending -> its bytes
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (Instruction& ld : blk->irBlock->instructions) {
            if (ld.op != Op::MOVX_RM || (ld.size != 1 && ld.size != 2) || !ld.hasFlag(FLAG_SIGNED)) continue;
            if (ld.isRdFP() || !x64::isVirtualReg(ld.rd) || !allReadLow(ld.rd, ld.size)) continue;
            if (!hasZeroExtension(ld.rd, ld.size)) continue;
            CFG_DEBUG_PRINT("UnreadExt", "  zero-extend: %s\n", renderInstr(ld).c_str());
            ld.clearFlag(FLAG_SIGNED);
            zeroedFrom.emplace(ld.rd, ld.size);
            ++n;
        }
    }
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (Instruction& in : blk->irBlock->instructions) {
            if (in.op != Op::MOVX_RR || in.isRdFP() || in.isRsFP()) continue;
            if (!x64::isVirtualReg(in.rd) || !x64::isVirtualReg(in.rs1)) continue;
            const uint8_t w = in.size ? in.size : 8;
            const auto z = zeroedFrom.find(in.rs1);
            if ((z != zeroedFrom.end() && z->second == w && !in.hasFlag(FLAG_SIGNED)) || (w < 8 && allReadLow(in.rd, w))) toCopy(in);
        }
    }
    return n;
}

// A sign-extending 4-byte load (`movsxd r64, dword [m]`) whose every use reads at most
// its low 4 bytes needs no extension: those uses see the same bits from a plain
// `mov r32, [m]`, which zero-extends instead. IRGen loads every int this way, so a
// value that is only compared and stored at 32 bits pays the widening on its
// load-to-use chain; clang loads it with `mov`. On insertion_sort's inner loop that is
// a fifth of the gap to clang on an Intel E-core.
//
// The uses decide it. A register-only ALU op reads `size` bytes -- isNarrowRewirableOp's
// list, the width rule narrowUsesSkipExtension relies on -- and a store reads `size`
// bytes of its VALUE operand, rs1. So does a load fused into an ALU op or a compare
// (`imul edi, dword [rdx + rbx*4]`): rs1 is its register operand and it reads `size`
// bytes of it, while rs2/rs3 are the address. A copy, or an op of 1 or 2 bytes, passes the
// upper half on, so its result's uses decide too (firstWideRead). Anything else (a phi, a
// call argument, an address term) may read the upper half, and declines. Only a 4-byte
// source: a plain 1- or 2-byte load would merge into the register's old upper bits.
//
// Runs LAST among the SSA optimizations, because the rule holds for the uses that exist
// when it runs: a later pass adding a 64-bit use would read a zero-extended value as if
// it were sign-extended. producesFullWidthValue already refuses a 4-byte MOV_RM.
static size_t narrowWideLoads(CFG& cfg) {
    ReadersOnDemand readers{cfg};
    size_t narrowed = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (Instruction& ld : blk->irBlock->instructions) {
            if (ld.op != Op::MOVX_RM || ld.size != 4 || !ld.hasFlag(FLAG_SIGNED)) continue;
            if (ld.isRdFP() || !x64::isVirtualReg(ld.rd)) continue;
            if (readers.get().empty(ld.rd)) continue;
            if (const Instruction* wide = firstWideRead(ld.rd, 4, readers.get())) {
                CFG_DEBUG_PRINT("NarrowWideLoads", "  keep %s: %s may read the upper half\n",
                                renderInstr(ld).c_str(), renderInstr(*wide).c_str());
                continue;
            }
            ld.op = Op::MOV_RM;
            ld.clearFlag(FLAG_SIGNED);
            ++narrowed;
        }
    }
    return narrowed;
}

// `load & 0xFF` -> a BYTE load. A wide load whose only use masks it down to the
// low 1 or 2 bytes reads bytes the program then discards; on a little-endian
// machine those kept bytes live at the SAME address, so the narrow load is the
// same value and the mask disappears with it.
//
//     movsxd t, dword [p]        ->   movzx u, byte [p]
//     and    u, t, 255
//
// clang does this, and it is most of what separates our histogram inner loop
// from its: `bins[data[i] & 255]` costs us load + and + widen where clang pays a
// single `movzx`. bench/kernels/indirect_mem.phorm:histogram_u8.
//
// The result is ZERO-extended whatever the original load's signedness was, which
// is what the mask produced anyway -- `sext(x) & 255` and `zext(x[0:8])` are the
// same value. Requires the load's result to have exactly this one use, or the
// discarded bytes might still be read.
static size_t foldMaskedLoadNarrow(CFG& cfg) {
    // The use SITES, not just a count. The single-use rule below is really
    // "nothing reads the bytes the mask discards", and a second use that is
    // ITSELF the same mask discards them as well -- so the sites are what decides
    // it, and a count alone has to assume the worst.
    ReadersOnDemand readers{cfg};
    // Renames from a folded-away AND's result to the narrowed load's result,
    // applied in one pass at the end so indices stay valid while folding.
    VRegMap<VReg> rename;

    size_t folded = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        for (size_t i = 0; i + 1 < ins.size(); ++i) {
            Instruction& ld = ins[i];
            Instruction& an = ins[i + 1];
            if (ld.op != Op::MOV_RM && ld.op != Op::MOVX_RM) continue;
            // From here `ld` IS a load, so every remaining bail is a decision
            // about a real candidate and gets a reason. Silence here is what made
            // the fold's absence indistinguishable from its success on
            // histogram_u8 -- the caller prints only a count, and only when it is
            // nonzero, so "did not fire" and "had nothing to do" read alike.
            if (an.op != Op::AND_RI || an.rs1 != ld.rd) {
                CFG_DEBUG_PRINT("RedundantExt",
                    "  [mask-narrow] %s: next instr is not an AND of this load "
                    "(%s)\n", renderInstr(ld).c_str(), renderInstr(an).c_str());
                continue;
            }
            if (ld.rd == NO_REG || an.rd == NO_REG) continue;
            if (ld.isRdFP() || an.isRdFP()) continue;
            uint8_t want = 0;
            if (an.imm == 0xFF)        want = 1;
            else if (an.imm == 0xFFFF) want = 2;
            else {
                CFG_DEBUG_PRINT("RedundantExt",
                    "  [mask-narrow] %s: mask 0x%llx is not 0xFF/0xFFFF\n",
                    renderInstr(ld).c_str(), (unsigned long long)an.imm);
                continue;
            }
            if (ld.size == 0 || ld.size <= want) continue;    // already that narrow

            // EVERY use must be this same mask, not just one use.
            //
            // The rule guards against a reader of the bytes the mask throws away.
            // A second `and rX, ld, 0xFF` is not such a reader -- it discards
            // exactly the same bytes -- so the narrowing is sound and all those
            // ANDs collapse onto the one narrowed load.
            //
            // Requiring literally ONE use would make the fold hostage to pass
            // ORDER: `bins[d & 255] = bins[d & 255] + 1` produces the mask twice,
            // once for the load's address and once for the store's, and CSE, which
            // collapses them, runs AFTER this pass.
            const auto users = readers.get().of(ld.rd);
            const Instruction* other = nullptr;   // the first use that is not that mask
            for (const Instruction* u : users)
                if (u->op != Op::AND_RI || u->rs1 != ld.rd || u->imm != an.imm ||
                    u->rd == NO_REG || u->isRdFP()) { other = u; break; }
            if (other) {
                CFG_DEBUG_PRINT("RedundantExt",
                    "  [mask-narrow] DECLINE %s: load result v%d has a use that is not "
                    "`and 0x%llx` (%s) -- a reader of the discarded bytes may exist\n",
                    renderInstr(ld).c_str(), (int)ld.rd.num(),
                    (unsigned long long)an.imm, renderInstr(*other).c_str());
                continue;
            }

            // Rebuild from the LOAD so base/index/scale/disp carry over; only the
            // width and the signedness change. The result keeps the LOAD's own
            // vreg and every AND is renamed onto it, so no copy is left behind --
            // a copy here would just recreate the second name that the passes
            // downstream compare against.
            Instruction f = ld;
            f.op = Op::MOVX_RM;
            f.size = want;
            f.clearFlag(FLAG_SIGNED);       // masking yields a zero-extended value
            ins[i] = f;
            for (Instruction* u : users) {
                if (u->rd != ld.rd) rename[u->rd] = ld.rd;
                *u = Instr::nop();
            }
            ++folded;
        }
    }
    // One rewrite pass over the function for every AND that was folded away.
    // Deferred to here rather than done inline because a rename touches uses in
    // blocks the fold loop has already walked past.
    if (!rename.empty()) {
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (Instruction& U : blk->irBlock->instructions) {
                // Same shape replaceUsesAndNop uses a few hundred lines up: the
                // three register sources plus the call-argument list.
                auto sub = [&](VReg& r) {
                    if (r == NO_REG) return;
                    auto it = rename.find(r);
                    if (it != rename.end()) r = it->second;
                };
                sub(U.rs1); sub(U.rs2); sub(U.rs3);
                for (VReg& a : U.callArgs) sub(a);
            }
        }
    }
    return folded;
}

static bool feedsLoopCarriedValue(LoopInfo* L, VReg q);   // with the sdiv sign branch below

static size_t narrowUsesSkipExtension(CFG& cfg) {
    static const bool enabled = kNarrowSkipExt.asBool();
    static const bool carriedOn = kNarrowSkipExtCarried.asBool();
    if (!enabled && !carriedOn) return 0;
    size_t seen = 0, notLoop = 0, noExt = 0, tooWide = 0, notPhi = 0;
    // Strict SSA, so exactly one def per vreg.
    const DefInstrMap defOf = buildDefInstrMap(cfg);
    // Built for the first 1- or 2-byte use. A rewire below leaves it naming the extension's
    // reader as before, which can only find more wide reads.
    ReadersOnDemand readers{cfg};
    size_t n = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& I : blk->irBlock->instructions) {
            if (!isNarrowRewirableOp(I.op)) continue;
            if (I.isRdFP() || I.isRsFP()) continue;
            ++seen;
            // Only inside a loop: off a recurrence there is nothing to shorten,
            // and the rewire would just lengthen a live range.
            LoopInfo* L = blk->loop;
            if (!L || !L->header) { ++notLoop; continue; }
            const unsigned useW = I.size ? static_cast<unsigned>(I.size) : 8u;
            VReg* slots[2] = { &I.rs1, &I.rs2 };
            for (VReg* s : slots) {
                if (*s == NO_REG || !x64::isVirtualReg(*s)) continue;
                // false: this rewires the use to read D->rs1, which on a widening
                // LOAD would be the address base rather than a value.
                const Instruction* D = definingExtThroughCopies(*s, defOf, false, 8, nullptr);
                if (!D || D->rs1 == NO_REG || !x64::isVirtualReg(D->rs1)) { ++noExt; continue; }
                const unsigned srcW = D->size ? static_cast<unsigned>(D->size) : 8u;
                if (useW > srcW) {              // the extension defines bits we read
                    ++tooWide;
                    CFG_DEBUG_PRINT("NarrowSkipExt",
                        "  %s: %s v%d skipped -- use is %u bytes, ext source is %u\n",
                        cfg.function ? cfg.function->name.c_str() : "?",
                        opToString(I.op), (int)s->num(), useW, srcW);
                    continue;
                }
                // Admitted where reading the source is free -- a PHI of THIS loop,
                // already live across it -- or, under narrow-skip-ext-carried, where
                // the use is on a loop-carried cycle and the extension would otherwise
                // sit on the loop's latency: heapsort's `child = r * 2 + 1` read the
                // widened `a[child]` index, a movsxd per iteration msvc keeps off it.
                auto pi = defOf.find(D->rs1);
                bool phiInHeader = false;
                if (enabled && pi != defOf.end() && pi->second->op == OpRegistry::PHI &&
                    L->header->irBlock)
                    for (auto& H : L->header->irBlock->instructions)
                        if (&H == pi->second) { phiInHeader = true; break; }
                const bool carried = !phiInHeader && carriedOn && I.rd != NO_REG &&
                                     feedsLoopCarriedValue(L, I.rd);
                if (!phiInHeader && !carried) { ++notPhi; continue; }
                // The bytes the extension filled go on into a 1- or 2-byte op's result.
                if (useW < 4 && I.rd != NO_REG &&
                    firstWideRead(I.rd, static_cast<uint8_t>(useW), readers.get())) { ++tooWide; continue; }
                CFG_DEBUG_PRINT("NarrowSkipExt",
                    "  %s: %s reads v%d instead of widened v%d (%u-byte use, %s)\n",
                    cfg.function ? cfg.function->name.c_str() : "?",
                    opToString(I.op), (int)D->rs1.num(), (int)s->num(), useW,
                    phiInHeader ? "loop phi" : "loop-carried");
                *s = D->rs1;
                ++n;
            }
        }
    }
    if (seen) {
        CFG_DEBUG_PRINT("NarrowSkipExt",
            "%s: %zu candidate op(s) -- %zu rewired, %zu not in a loop, %zu no ext,"
            " %zu too wide, %zu neither a loop phi nor loop-carried\n",
            cfg.function ? cfg.function->name.c_str() : "?",
            seen, n, notLoop, noExt, tooWide, notPhi);
    }
    return n;
}

// elimRedundantExt: a MOVX_RR that re-widens an ALREADY-widened value is not an
// extension, it is a copy. IRGen canonicalizes a signed sub-64-bit index to 64
// bits once per ARRAY ACCESS (irgen_exprs.cpp, whose comment accepts this as
// "one insn per array access"), decided purely from the index expression's
// declared type with no record of whether the value already satisfies the
// invariant -- and emitCallReturnExtension widens IN PLACE (rd == rs1), so after
// the first access the index vreg IS the widened value and the next access
// widens that. `h` indexed three times becomes movx(movx(movx(h))). Being a
// CHAIN rather than repeated identical expressions is also exactly why CSE never
// sees it: after renaming, each widen has a different source operand.
//
// The chain is not always adjacent: IRGen threads the widened value through a
// plain copy on the way to the next array access, so the def of a redundant
// MOVX_RR is often a MOV_RR rather than the MOVX_RR itself. The source lookup
// therefore goes through `definingExtThroughCopies` (see there for the hmap
// shape that a one-step test misses, and for why only a FULL-WIDTH copy is
// transparent).
//
// DO NOT use SCEV equality (`getSCEV(rd) == getSCEV(rs1)`) as the test -- it
// MISCOMPILES. getExt's first line is
// `if (op->kind == ScevKind::Constant) return op;`, because SCEV carries no
// width/range semantics. So the SCEV of a genuine NARROWING of a constant equals
// the SCEV of its source, and `i8(255)` -- which must produce -1 -- compares
// equal to 255 and the truncation gets deleted. SCEV models VALUES, not machine
// widths; equal SCEV does not mean equal register contents.
//
// The test is therefore STRUCTURAL, and sound from x86 semantics alone: an
// extension of an extension is an identity when the outer one cannot cut into
// the value the inner one established -- same signedness (sext then zext of a
// negative value is not idempotent) and outer width >= inner width (a NARROWER
// outer extension is a real truncation, which is exactly the case above).
//
// Rewriting to COPY rather than deleting is deliberate: foldAddressModes runs
// next and already traces through COPY/MOV_RR, consuming it -- so the redundant
// instruction disappears without this pass needing to rewire anything.
//
// This does NOT weaken the rule that a RUNTIME widening is load-bearing (drop
// it and a negative int32 sits as 0x00000000FFFFFFFF, reading 4G past base). The
// widening still happens -- once. Only the re-widening of a value SCEV proves is
// already extended is downgraded.
//
// SECOND RULE, `ext-range-identity`: an extension is ALSO an identity when the
// value it widens already lies inside the interval that extension can produce.
// The structural rule needs the source to be another MOVX; this one needs only a
// RANGE, so it reaches the case the structural rule cannot see -- a value whose
// def is a loop PHI.
//
// That case is hmap_u_insert_n's counter. `for 0..n : k` holds k in a 64-bit
// register while every use of it is 32-bit (`keys[h] = int(k)`), so the cast's
// one-off canonicalization gets coalesced ONTO the IV register and lands as
// `movx r10, r10d` at the top of the loop body: once per iteration, on the
// loop-carried chain, for a value entry proves is 0 and the latch only
// increments. gcc emits nothing there (+3.3% on a cache-resident run).
//
// This is a RANGE query, NOT the SCEV EQUALITY the comment above rejects, and
// the distinction is why it is safe. Equality miscompiled because a Constant
// carries no width semantics, so `i8(255)` compared equal to its own source. A
// range test asks the width question directly: 255 has range [255,255], a signed
// extension from one byte can only produce [-128,127], and the truncation is
// correctly kept.
// The condition that makes the range rule sound, and it is NOT implied by the
// range: an extension is only an identity when the register's CONTENT already
// equals the value, and on x86 those are different claims. A sub-word ALU op
// writes only its own width -- `and al, 127` leaves the upper 56 bits of RAX
// untouched (GPReg::set8 preserves them, matching the hardware) -- so its result
// can hold the value 5 while the register reads 0xDEADBEEF_DEADBE05. The value
// range says [0,127] and fits a signed byte, yet `movsx rax, al` is very much
// not a no-op. An entry-live PARAMETER is the same hazard from the other end:
// the ABI does not promise anything above a 32-bit argument's low half, which is
// exactly why the prologue sign-extends it.
//
// So the source must be produced FULL WIDTH. A 64-bit op's result is the whole
// register by construction, and a MOVX is canonical by definition; a phi is
// full-width when every value reaching it is (the visited set is what lets the
// loop-carried edge back into the phi terminate). Anything else -- a narrow op,
// or a value with no def at all -- is refused.
static bool producesFullWidthValue(VReg v, const DefInstrMap& defOf,
                                   VRegSet& visiting) {
    if (v == NO_REG || !x64::isVirtualReg(v)) return false;
    if (!visiting.insert(v).second) return true;   // already on the path: no new claim
    const Instruction* d = defInstrOf(defOf, v);
    if (!d) return false;                          // entry-live (parameter): upper bits unknown
    if (d->op == OpRegistry::PHI) {
        VRegList in;
        InstrAccess::getUses(*d, in);
        if (in.empty()) return false;
        for (VReg s : in)
            if (!producesFullWidthValue(s, defOf, visiting)) return false;
        return true;
    }
    if (d->op == Op::MOVX_RR || d->op == Op::MOVX_RM) return true;  // canonical by definition
    // A FORWARDING COPY MAKES NO CLAIM OF ITS OWN -- ask its source, exactly as
    // the PHI arm above asks its inputs. Reading a copy's own `size` as the
    // answer is the bug this closes: `mov v450, v449` is a full-width move and
    // so reported full-width, while v449 was an 8-bit `and` whose upper bits are
    // stale. The range rule then saw a value in [0,127], called the following
    // `movx v484, v450` an identity, and downgraded a LIVE zero-extension to a
    // COPY -- so `size_t payload_len = base;` inherited the stale high bytes.
    //
    // Only visible under the JIT: the interpreter canonicalizes every sized
    // result to 64 bits, so the upper bits are zero there whatever the producer
    // did.
    if (isForwardingRegCopy(d)) return producesFullWidthValue(d->rs1, defOf, visiting);
    return d->size == 0 || d->size == 8;
}

// `movx rd, rs1` where rs1 holds a compile-time constant: compute the value the
// extension produces. Exact, so it applies to any width and either fill -- the
// caller does not need the identity proof for this, only a constant source.
static bool extConstantFold(const Instruction& I, ScalarEvolution* sev, int64_t& out) {
    if (!sev) return false;
    const Scev* s = sev->getSCEV(I.rs1);
    if (!s || s->kind != ScevKind::Constant) return false;
    const int w = static_cast<int>(I.size);
    if (w < 1 || w > 4) { out = s->constVal; return true; }   // nothing narrowed
    const uint64_t mask = lowBytesMask(w);
    const uint64_t low  = static_cast<uint64_t>(s->constVal) & mask;
    if (!I.hasFlag(FLAG_SIGNED)) { out = static_cast<int64_t>(low); return true; }
    const uint64_t signBit = uint64_t(1) << (8 * w - 1);
    out = static_cast<int64_t>((low ^ signBit) - signBit);     // sign-extend `low`
    return true;
}

static bool extIsRangeIdentity(const Instruction& I, ScalarEvolution* sev,
                               const DefInstrMap& defOf) {
    static const bool enabled = kExtRangeIdentity.asBool();
    if (!enabled || !sev) return false;
    // Trace EVERY decision, not just the accepts: a rule that silently declines
    // is indistinguishable from a rule that never ran, and that ambiguity is
    // what makes a non-firing transform expensive to diagnose.
    const bool trace = cfgDebugActive();
    // `size` is the SOURCE width being extended FROM (see extWidth below); 0 or
    // >= 8 means nothing is being widened and the structural rule owns the case.
    const int w = static_cast<int>(I.size);
    if (w < 1 || w > 4) {
        if (trace) CFG_DEBUG_PRINT("RedundantExt",
            "  [range] %s -- REJECT: source width %d not in 1..4\n",
            renderInstr(I).c_str(), w);
        return false;
    }
    VRegSet visiting;
    if (!producesFullWidthValue(I.rs1, defOf, visiting)) {
        if (trace) CFG_DEBUG_PRINT("RedundantExt",
            "  [range] %s -- REJECT: source is not produced full-width "
            "(upper bits not guaranteed)\n", renderInstr(I).c_str());
        return false;
    }
    const Scev* s = sev->getSCEV(I.rs1);
    if (!s) {
        if (trace) CFG_DEBUG_PRINT("RedundantExt",
            "  [range] %s -- REJECT: no SCEV for source\n", renderInstr(I).c_str());
        return false;
    }
    const ScevRange r = sev->getRange(s);
    if (r.full) {
        if (trace) CFG_DEBUG_PRINT("RedundantExt",
            "  [range] %s -- REJECT: range is FULL for scev %s\n",
            renderInstr(I).c_str(), sev->str(s).c_str());
        return false;
    }
    bool fits;
    int64_t lo, hi;
    if (I.hasFlag(FLAG_SIGNED)) {
        const int64_t half = int64_t(1) << (8 * w - 1);
        lo = -half; hi = half - 1;
    } else {
        lo = 0; hi = (int64_t(1) << (8 * w)) - 1;
    }
    // The range must be a STRICT sub-window. A range that is exactly the target
    // window is not a proof about this value -- it is `clampToType`'s MISS path,
    // which hands back the type's own window whenever it could NOT bound the
    // value. Reading that as evidence makes the rule circular: "this expression
    // has type int, therefore sign-extending it from 4 bytes is a no-op", which
    // is the very thing the extension exists to establish.
    //
    // Treating that as evidence miscompiles at -O0/-O1, where this pass is
    // always-on: `int s = 2016 + 64*k` is emitted as 64-bit arithmetic, so past
    // k = 33554401 the register genuinely holds 2147483872 and the `movx` is the
    // only thing folding it back into int range, while getRange answers
    // [INT32_MIN, INT32_MAX] -- the clamp, not the value.
    //
    // Declining a range that happens to equal the window costs at most a missed
    // elision. Every real proof here is strict: addRecBoundRange's hull (hmap_u's
    // counter is [0, INT32_MAX] against a SIGNED 4-byte window, strict at the low
    // end) and clampToType's HIT path, which returns the tighter range it was
    // handed rather than the window.
    fits = r.lo >= lo && r.hi <= hi && (r.lo > lo || r.hi < hi);
    if (trace) CFG_DEBUG_PRINT("RedundantExt",
        "  [range] %s -- %s: value [%lld,%lld] vs %s%d-byte window [%lld,%lld] (scev %s)\n",
        renderInstr(I).c_str(), fits ? "IDENTITY" : "REJECT",
        static_cast<long long>(r.lo), static_cast<long long>(r.hi),
        I.hasFlag(FLAG_SIGNED) ? "signed " : "unsigned ", w,
        static_cast<long long>(lo), static_cast<long long>(hi),
        sev->str(s).c_str());
    return fits;
}

// `sext(x + c)` -> `sext(x) + c` when `x + c` cannot wrap: LLVM InstCombine's distribution
// of a sign extension over an `add nsw`. The 64-bit add is then an address displacement
// to foldAddressModes, and `sext(x)` is the widen `a[x]` already has, so `a[x]` and
// `a[x+1]` share one index register -- heapsort's `a[child + 1]` against `a[child]`,
// where msvc reads `[a + child*4 + 4]`. Phorm's int arithmetic wraps, so the no-wrap
// fact comes from a dominating compare instead of a flag on the add
// (provenSignedHeadroom): `child < n` puts child at most INT_MAX - 1.
//
// The rewritten value is still the sign extension it was, by that proof, so it is
// returned in `proven` for elimRedundantExt: a later widen of it is an identity. Without
// that, the store index re-widening the load's (clamp_loop's unrolled `dst[i+1] =`) kept
// its own movsxd and lost the address fold, +9%.
struct ProvenExt { unsigned srcWidth; bool sign; };

static size_t distributeExtOverNoWrapAdd(CFG& cfg, AnalysisManager& am,
                                         VRegMap<ProvenExt>& proven) {
    static const bool on = kExtNoWrapAdd.asBool();
    if (!on || !cfg.function) return 0;
    am.getResult<DominanceAnalysis>(cfg);
    const DefInstrMap defIns = buildDefInstrMap(cfg);
    const DefBlockMap defBlk = buildDefBlockMap(cfg);
    const SignedGuardIndex guards = buildSignedGuardIndex(
        *cfg.function, cfg, defIns, narrowParamExtensions(*cfg.function, am.getTypeRegistry()));
    struct Site { CFGBlock* B; size_t idx; VReg x; int64_t c; };
    std::vector<Site> sites;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        const InstrVec& ins = blk->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            const Instruction& I = ins[i];
            if (I.op != Op::MOVX_RR || !I.hasFlag(FLAG_SIGNED) || I.isRdFP() || I.isRsFP()) continue;
            if (!x64::isVirtualReg(I.rd) || !x64::isVirtualReg(I.rs1) || I.size == 0 || I.size >= 8)
                continue;
            const VReg origin = ssaCopyOrigin(*cfg.function, I.rs1, defIns);
            const Instruction* originDef = defInstrOf(defIns, origin);
            auto skip = [&](const char* why, const Instruction* A) {
                CFG_DEBUG_PRINT("RedundantExt", "  [nowrap-add] %s (size %d) over %s (size %d) -- SKIP: %s\n",
                                renderInstr(I).c_str(), (int)I.size,
                                A ? renderInstr(*A).c_str() : "<no def>", A ? (int)A->size : -1, why);
            };
            if (!originDef) { skip("origin has no def", nullptr); continue; }
            const Instruction& A = *originDef;
            // The widen reads only the low I.size bytes, which a WIDER add computes from x's
            // low bytes alone -- the unroller's copies add to the 64-bit IV -- provided the
            // immediate is the same at that width.
            const int64_t immMax = (int64_t(1) << (8 * I.size - 1)) - 1;
            // `x - c` is `x + (-c)`: countdown_iv's `a[k - 1]`, every unrolled copy's index.
            static const bool negative = kExtNoWrapSub.asBool();
            const bool isAdd = A.op == Op::ADD_RI, isSub = A.op == Op::SUB_RI && A.imm != INT64_MIN;
            const int64_t c = isAdd ? A.imm : isSub ? -A.imm : 0;
            if ((!isAdd && !isSub) || A.size < I.size || c == 0 || c > immMax || c < (negative ? -immMax : 1) ||
                !x64::isVirtualReg(A.rs1)) {
                skip(!isAdd && !isSub ? "origin not ADD_RI / SUB_RI" : A.size < I.size ? "add narrower than widen" :
                     "imm outside [-SMAX, SMAX] \\ {0} or physical rs1", &A);
                continue;
            }
            // The 64-bit add writes flags where the widen did not.
            if (!flagsDeadAfter(*blk, i, *cfg.function)) { skip("flags live after", &A); continue; }
            // No wrap: `x + c` stays at most the type's maximum, or `x - |c|` at least its minimum.
            const bool noWrap = c > 0
                ? provenSignedHeadroom(*cfg.function, blk.get(), A.rs1, I.size, c, defIns, defBlk, guards)
                : provenSignedAtLeast(*cfg.function, blk.get(), A.rs1, I.size, -immMax - 1 - c, defIns, defBlk,
                                      guards);
            if (!noWrap) { skip(c > 0 ? "no headroom proven" : "no floor proven", &A); continue; }
            CFG_DEBUG_PRINT("RedundantExt", "%s: %s over %s -> sext(v%u) + %lld\n",
                            cfg.function->name.c_str(), renderInstr(I).c_str(),
                            renderInstr(A).c_str(), A.rs1.num(), (long long)c);
            sites.push_back({blk.get(), i, A.rs1, c});
        }
    }
    if (sites.empty()) return 0;
    VRegMinter minter(cfg);
    // Back to front, so an insert does not move a site still to come in the same block.
    for (size_t k = sites.size(); k-- > 0; ) {
        const Site& s = sites[k];
        InstrVec& ins = s.B->irBlock->instructions;
        Instruction widen = ins[s.idx];
        widen.rd = minter.mintLike(ins[s.idx].rd);
        widen.rs1 = s.x;
        Instruction& I = ins[s.idx];
        proven[I.rd] = ProvenExt{static_cast<unsigned>(I.size), true};
        I.op = Op::ADD_RI;
        I.rs1 = widen.rd;
        I.imm = s.c;
        I.size = 8;
        I.clearFlag(FLAG_SIGNED);
        ins.insert(ins.begin() + static_cast<std::ptrdiff_t>(s.idx), widen);
    }
    return sites.size();
}

// zeroExtendNonNegative: a SIGN extension of a value a dominating guard proves non-negative
// is a zero extension -- LLVM's CorrelatedValuePropagation (`sext` to `zext nneg`). The two
// write the same register, but a zero extension from 4 bytes is `mov r32, r32`, which the
// renamer eliminates, where `movsxd` costs a cycle; on a loop-carried chain that is every
// iteration. regex's DFA step widens its row `int(v)` past the test that sends a negative
// `v` (a cold transition) out of the loop: the row -> index -> load -> row chain carried the
// movsxd. Decides every widen first, then rewrites (as elimRedundantExt below). Needs the
// dominator tree current.
static size_t zeroExtendNonNegative(CFG& cfg, AnalysisManager& am) {
    static const bool on = kZextNonNeg.asBool();
    if (!on || !cfg.function) return 0;
    const DefInstrMap defIns = buildDefInstrMap(cfg);
    const DefBlockMap defBlk = buildDefBlockMap(cfg);
    const SignedGuardIndex guards = buildSignedGuardIndex(
        *cfg.function, cfg, defIns, narrowParamExtensions(*cfg.function, am.getTypeRegistry()));
    std::vector<Instruction*> flips;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& I : blk->irBlock->instructions) {
            if (I.op != Op::MOVX_RR || !I.hasFlag(FLAG_SIGNED)) continue;
            if (I.isRdFP() || I.isRsFP() || !x64::isVirtualReg(I.rs1)) continue;
            const uint8_t w = I.extendSourceBytes();
            if (w == 0 || w >= 8) continue;
            if (provenSignedAtLeast(*cfg.function, blk.get(), I.rs1, w, 0, defIns, defBlk, guards))
                flips.push_back(&I);
        }
    }
    for (Instruction* I : flips) {
        CFG_DEBUG_PRINT("RedundantExt", "%s: sign extension of a non-negative value -> zero: %s\n",
                        cfg.function->name.c_str(), renderInstr(*I).c_str());
        I->clearFlag(FLAG_SIGNED);
    }
    return flips.size();
}

// narrowZextMask: a 64-bit AND of a zero-extended 32-bit value with a constant in [0, 2^32)
// is the same AND at 32 bits -- the 32-bit op zero-extends its result, and neither side has
// a bit above 31. At 64 bits a constant with bit 31 set (0x80000000) is no sign-extended
// imm32, so it is materialized and ANDed register to register; at 32 bits it is an
// immediate, and Peephole folds the AND with its zero test into `test r32, imm`. regex's
// DFA steps test `(v & 0x80000000) != 0` on a u32 table entry every byte: `mov r32; mov
// r, 0x80000000; and; test` becomes one `test`.
static size_t narrowZextMask(CFG& cfg) {
    static const bool on = kNarrowZextMask.asBool();
    if (!on || !cfg.function) return 0;
    const DefInstrMap defIns = buildDefInstrMap(cfg);
    // `v` holds a value zero-extended from at most 4 bytes: a plain 32-bit copy (a 32-bit
    // write zeroes the rest) or an unsigned widen from 4 bytes or fewer. Its 32-bit source
    // in `src`.
    auto zext32 = [&](VReg v, VReg& src) -> bool {
        auto it = defIns.find(v);
        if (it == defIns.end() || !it->second) return false;
        const Instruction* d = it->second;
        if (d->isRdFP() || d->isRsFP() || d->hasFlag(FLAG_SIGNED)) return false;
        if ((d->op == Op::MOV_RR && d->size == 4) ||
            (d->op == Op::MOVX_RR && d->extendSourceBytes() <= 4)) {
            src = d->rs1;
            return true;
        }
        return false;
    };
    // The copy an AND stops reading is often read by nothing else, and no DCE follows this
    // late, so the pass removes it itself: uses counted once, before any rewrite.
    VRegMap<size_t> uses;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const auto& I : blk->irBlock->instructions) {
            VRegList us;
            InstrAccess::getAllUses(I, us);
            for (VReg u : us) ++uses[u];
        }
    }
    std::vector<VReg> released;
    size_t n = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& I : blk->irBlock->instructions) {
            if (I.op != Op::AND_RR || I.operandBytes() != 8 || I.isRdFP() || I.isRsFP()) continue;
            if (I.hasFlag(FLAG_SIGNED)) continue;
            for (int k = 0; k < 2; ++k) {
                const VReg c = k ? I.rs1 : I.rs2;
                const VReg a = k ? I.rs2 : I.rs1;
                auto ci = defIns.find(c);
                if (ci == defIns.end() || !ci->second || ci->second->op != Op::MOV_RI) continue;
                const int64_t imm = ci->second->imm;
                if (imm < 0 || imm > int64_t(0xFFFFFFFF)) continue;
                VReg src = NO_REG;
                if (!zext32(a, src)) continue;
                CFG_DEBUG_PRINT("NarrowZextMask", "%s: %s -> 32-bit and with 0x%llx\n",
                                cfg.function->name.c_str(), renderInstr(I).c_str(),
                                (unsigned long long)imm);
                const VReg rd = I.rd;
                Instruction r = Instr::and_ri(rd, src, int64_t(int32_t(uint32_t(imm))));
                r.size = 4;
                I = r;
                released.push_back(a);
                released.push_back(c);
                ++n;
                break;
            }
        }
    }
    // A copy or constant left unread is dropped (both side-effect free).
    VRegSet dead;
    for (VReg v : released)
        if (--uses[v] == 0) dead.insert(v);
    if (!dead.empty())
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (auto& I : blk->irBlock->instructions) {
                const VReg d = InstrAccess::getDef(I);
                if (d == NO_REG || !dead.count(d)) continue;
                if (I.op == Op::MOV_RR || I.op == Op::MOVX_RR || I.op == Op::MOV_RI) I = Instr::nop();
            }
        }
    return n;
}

// A shift by a register as BMI2's SHLX / SHRX / SARX. The legacy form wants its count in
// CL, destroys its source and writes flags: around it the allocator seats the count in rcx
// and moves whatever was there, the source is copied first when it is read again (a
// constant shifted every trip is loaded every trip), and the shift itself is three uops on
// Intel where the BMI2 one is one. The BMI2 form computes the same value at 4 and 8 bytes
// (the count taken mod 32 / 64 as the legacy one takes it) and has none of the three, so
// where nothing reads the legacy shift's flags it is the same instruction, better. Measured
// on the packed-constant switch lookup, the two loops in #asm: the legacy form 22% slower
// (scripts/repro/review/shrx_probe.phorm). BMI2 came with AVX2 and FMA, which the compiler
// already emits unasked.
//
// Late: every pass that folds, reduces or recognizes a shift reads the legacy opcode
// (ConstProp, the strength reducers, SCEV's shl-as-multiply), and none runs after this.
Flag kBmi2Shifts{"bmi2-shifts", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "a shift by a register whose flags nothing reads is shlx / shrx / sarx: no cl, the source kept"};
Flag kSwitchTableHoist{"switch-table-hoist", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "after a switch becomes a lookup in a 64-bit immediate, hoist that immediate out of its loop"};

static size_t flaglessShifts(CFG& cfg) {
    static const bool on = kBmi2Shifts.asBool();
    if (!on || !cfg.function) return 0;
    const Function& fn = *cfg.function;
    size_t n = 0, kept = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            Instruction& I = ins[i];
            Op x = OpRegistry::NOP;
            switch (I.op) {
                case Op::SHL_RR: x = Op::SHLX_RR; break;
                case Op::SHR_RR: x = Op::SHRX_RR; break;
                case Op::SAR_RR: x = Op::SARX_RR; break;
                default: continue;
            }
            const char* why = nullptr;
            if (I.rd == NO_REG || I.rs1 == NO_REG || I.rs2 == NO_REG || I.isRdFP() || I.isRsFP())
                why = "not three registers";
            else if (I.size != 4 && I.size != 8)
                why = "no 1- or 2-byte form";
            else if (flagsReadAfter(*blk, i, fn))
                why = "its flags are read";
            if (why) {
                ++kept;
                CFG_DEBUG_PRINT("FlaglessShifts", "  %s:%zu `%s` stays a shift by cl: %s\n", blockId(blk.get()).c_str(),
                                i, renderInstr(I).c_str(), why);
                continue;
            }
            I.op = x;
            ++n;
        }
    }
    if (n || kept)
        CFG_DEBUG_PRINT("FlaglessShifts", "%s: %zu shift(s) to the BMI2 form, %zu kept\n", fn.name.c_str(), n, kept);
    return n;
}

// A signed `x / 2^n` or `x % 2^n` of a value that is never negative. Strength reduction
// writes both around a rounding bias, 0 for x >= 0 and 2^n - 1 below it,
//
//     bias = (x >>s bits-1) >>u bits-n          (one `>>u bits-1` for n == 1)
//     x / 2^n  =  (x + bias) >>s n
//     x % 2^n  =  x - ((x + bias) & -2^n)
//
// because it runs with no proof about x. Where SCEV has one -- a counter from 0 upward, the
// commonest dividend there is -- the bias is 0 and they are `x >>s n` and `x & (2^n - 1)`:
// one instruction for four or five (`t % 8` on a loop counter is `and r, 7`, as clang
// writes it). The bias's own instructions are left to the DCE that follows.
Flag kNonNegPow2DivRem{"nonneg-pow2-divrem", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "a signed x / 2^n or x % 2^n of a value proven non-negative is a shift or a mask, with no rounding bias"};

static size_t nonNegativePow2DivRem(CFG& cfg, AnalysisManager& am) {
    static const bool on = kNonNegPow2DivRem.asBool();
    if (!on || !cfg.function) return 0;
    struct Site {
        Instruction* I;
        VReg x;
        int n;
        bool rem;
    };
    std::vector<Site> sites;
    {
        const DefInstrMap defIns = buildDefInstrMap(cfg);
        // `b` as the bias of some x for 2^n at `size` bytes: that x, or NO_REG.
        auto biasedValue = [&](VReg b, int n, uint8_t size) -> VReg {
            const Instruction* B = defInstrOf(defIns, b);
            const int bits = 8 * size;
            if (!B || B->op != Op::SHR_RI || B->size != size || B->imm != bits - n) return NO_REG;
            const Instruction* T = defInstrOf(defIns, B->rs1);
            if (T && T->op == Op::SAR_RI && T->size == size && T->imm == bits - 1) return T->rs1;
            return n == 1 ? B->rs1 : NO_REG;
        };
        // `s` as `x + bias(x, n)`: that x, or NO_REG.
        auto biasedSum = [&](VReg s, int n, uint8_t size) -> VReg {
            const Instruction* S = defInstrOf(defIns, s);
            if (!S || S->op != Op::ADD_RR || S->size != size) return NO_REG;
            if (const VReg x = biasedValue(S->rs1, n, size); x != NO_REG && x == S->rs2) return x;
            if (const VReg x = biasedValue(S->rs2, n, size); x != NO_REG && x == S->rs1) return x;
            return NO_REG;
        };
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (auto& I : blk->irBlock->instructions) {
                if ((I.size != 4 && I.size != 8) || I.isRdFP() || I.isRsFP()) continue;
                const int bits = 8 * I.size;
                if (I.op == Op::SAR_RI && I.imm >= 1 && I.imm < bits) {
                    const VReg x = biasedSum(I.rs1, static_cast<int>(I.imm), I.size);
                    if (x != NO_REG) sites.push_back({&I, x, static_cast<int>(I.imm), false});
                } else if (I.op == Op::SUB_RR) {
                    const Instruction* A = defInstrOf(defIns, I.rs2);
                    if (!A || A->op != Op::AND_RI || A->size != I.size || A->imm >= 0) continue;
                    const uint64_t pow = static_cast<uint64_t>(-A->imm);
                    if (!std::has_single_bit(pow)) continue;
                    const int n = std::countr_zero(pow);
                    if (n < 1 || n >= bits) continue;
                    const VReg x = biasedSum(A->rs1, n, I.size);
                    if (x != NO_REG && x == I.rs1) sites.push_back({&I, x, n, true});
                }
            }
        }
    }
    if (sites.empty()) return 0;   // no SCEV for a function without one
    auto sev = am.getResult<ScalarEvolutionAnalysis>(cfg);
    size_t done = 0;
    for (const Site& s : sites) {
        Instruction& I = *s.I;
        // The proof is about the value AT THE SHIFT'S WIDTH. SCEV's expression is of the
        // value before any narrowing (an `int` read of a 64-bit counter is that counter to
        // it), so "non-negative" alone is not enough: past 2^31 the counter is positive and
        // its low half is not. The whole range must fit the width's non-negative half.
        const Scev* xs = sev->getSCEV(s.x);
        const ScevRange r = sev->getRange(xs);
        const int64_t top = I.size >= 8 ? INT64_MAX : (int64_t(1) << (8 * I.size - 1)) - 1;
        if (r.full || r.lo < 0 || r.hi > top) {
            CFG_DEBUG_PRINT("NonNegDivRem", "%s: v%u %s 2^%d keeps its rounding bias: v%u is not proven within [0, %lld] (%s, %s)\n",
                            cfg.function->name.c_str(), I.rd.num(), s.rem ? "%" : "/", s.n,
                            s.x.num(), static_cast<long long>(top), sev->str(xs).c_str(),
                            r.full ? "no range" : ("[" + std::to_string(r.lo) + ", " + std::to_string(r.hi) + "]").c_str());
            continue;
        }
        CFG_DEBUG_PRINT("NonNegDivRem", "%s: v%u = v%u %s 2^%d, v%u = %s in [%lld, %lld]: %s\n",
                        cfg.function->name.c_str(), I.rd.num(), s.x.num(),
                        s.rem ? "%" : "/", s.n, s.x.num(), sev->str(xs).c_str(),
                        static_cast<long long>(r.lo), static_cast<long long>(r.hi), s.rem ? "one mask" : "one shift");
        if (s.rem) {
            I.op = Op::AND_RI;
            I.rs2 = NO_REG;
            I.imm = (int64_t(1) << s.n) - 1;
        }
        I.rs1 = s.x;
        ++done;
    }
    return done;
}

static size_t elimRedundantExt(CFG& cfg, ScalarEvolution* sev,
                               const VRegMap<ProvenExt>& proven) {
    // Off-switch, because the two sibling transforms that also remove per-use
    // 32->64 index extensions did not pay on the clock: `indvars` reaches clang's
    // exact inner shape and is wall-clock neutral, and `idxbase-thread-ext` is a
    // ~0.7% wash. A static instruction count is not evidence here; this flag is
    // how you get one.
    static const bool skipRedundantExt = kSkipRedundantExt.asBool();
    if (skipRedundantExt) return 0;
    // Strict SSA: exactly one def per vreg.
    const DefInstrMap defOf = buildDefInstrMap(cfg);
    auto extWidth =[](const Instruction* x) -> unsigned {
        return x->size ? static_cast<unsigned>(x->size) : 8u;
    };
    // DECIDE EVERY WIDEN FIRST, THEN REWRITE. The range rule and the constant fold query
    // SCEV, which builds and caches a def index over the IR the first time it needs one;
    // rewriting a widen to a COPY mid-scan left that index describing the widen it was,
    // and a later query here read the stale fact (PHORM_VERIFY: "defFactsOf: the index
    // disagrees with the scan", regex_native._class_set_range). Deciding on the unchanged
    // IR is sound because every rule is about VALUES and a downgrade keeps the value: an
    // outer widen whose inner widen is downgraded too was redundant over that inner one's
    // own source as well.
    // copyFrom: the extension the downgraded COPY reads instead of I's own source, when
    // that source is a narrow copy of it (see the walk below); NO_REG otherwise.
    struct Downgrade { Instruction* I; bool folds; int64_t c; VReg copyFrom; };
    std::vector<Downgrade> downgrades;
    size_t n = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& I : blk->irBlock->instructions) {
            if (I.op != Op::MOVX_RR) continue;
            if (I.isRdFP() || I.isRsFP()) continue;
            if (I.rd == NO_REG || I.rs1 == NO_REG) continue;
            if (!x64::isVirtualReg(I.rd) || !x64::isVirtualReg(I.rs1)) continue;
            // true: a widening LOAD establishes the extension just as a widening
            // move does, and only its width/signedness is read below. Without
            // this, `foldMaskedLoadNarrow`'s `movzx r64, byte [mem]` leaves the
            // following `movx` uncollapsed -- the pass could not see a shape it
            // had itself created.
            // The widen reads only the low extWidth(&I) bytes of its source, so the walk may
            // cross a narrow copy that keeps them -- an unrolled copy's load and store of one
            // index widen it once each, the second through such a copy. Then I's own source
            // agrees with D only in those bytes, and the downgrade must copy D's result.
            const Instruction* crossedNarrow = nullptr;
            const Instruction* D = definingExtThroughCopies(
                I.rs1, defOf, true, static_cast<uint8_t>(extWidth(&I)), &crossedNarrow);
            // A value distributeExtOverNoWrapAdd proved equal to its own extension stands
            // for one, reached through the same forwarding copies.
            const ProvenExt* P = nullptr;
            if (!D)
                walkForwardingCopies(I.rs1, defOf, 8, nullptr, [&](VReg v, const Instruction*) {
                    auto pi = proven.find(v);
                    if (pi != proven.end()) P = &pi->second;
                    return P != nullptr;
                });
            bool identity = false;
            bool viaD = false;
            const char* rule = nullptr;   // which rule made it an identity, for the trace
            if (P && P->sign == I.hasFlag(FLAG_SIGNED) && P->srcWidth <= extWidth(&I)) {
                identity = true;
                rule = "its source was proven equal to its own extension";
            } else if (D && !D->isRdFP() &&
                // Same fill, or the outer extension observes bits the inner one
                // did not define (sext then zext of a negative is not idempotent).
                D->hasFlag(FLAG_SIGNED) == I.hasFlag(FLAG_SIGNED) &&
                // Outer must not be NARROWER than the inner: that is a truncation,
                // not a re-extension, and deleting it is the i8(255) miscompile.
                extWidth(D) <= extWidth(&I)) {
                identity = viaD = true;
                rule = "its source is already extended the same way";
            } else if (D && !D->isRdFP() && !D->hasFlag(FLAG_SIGNED) &&
                       extWidth(D) < extWidth(&I)) {
                // A ZERO-extended inner, STRICTLY narrower than the outer. The
                // value is then in [0, 2^(8*w)) with w < W, so bit 8W-1 is 0 and
                // BOTH fills of the outer extension reproduce it -- the outer is
                // an identity whatever its signedness.
                //
                // STRICTLY narrower is load-bearing, not conservatism. At w == W
                // the inner's top bit is a value bit: `movzx r, byte` of 0xFF is
                // 255, and a following `movsx r, r8` would make it -1. That case
                // stays with the same-signedness rule above.
                //
                // This exists because `foldMaskedLoadNarrow` emits an UNSIGNED
                // byte load where the index expression it came from was signed,
                // so the widen that follows never matched on signedness.
                identity = viaD = true;
                rule = "its source is zero-extended from fewer bytes";
            } else if (extIsRangeIdentity(I, sev, defOf)) {
                // The range rule stands on its own: it does not care what defines
                // the source, only that the value cannot leave the source width.
                identity = true;
                rule = "its source's range fits";
            }
            if (!identity) continue;
            CFG_DEBUG_PRINT("RedundantExt", "  [identity] %s : %s%s%s\n", renderInstr(I).c_str(), rule,
                            D ? ", inner " : "", D ? renderInstr(*D).c_str() : "");
            // A CONSTANT source folds rather than copies, and the difference is
            // not cosmetic. Downgrading `movx vB, vA` (vA a known constant) to a
            // COPY builds a copy CHAIN out of what was an extension chain, and a
            // chain is nine values live at once where nine independent MOV_RI
            // defs are one value rematerialized nine times. Measured on
            // nested_rt, whose fully-unrolled 8x8 body hoists its constants into
            // the outer preheader: folding gives 7 `mov vN, imm`, copying gives
            // 64 chained movs, 8 callee-save pushes, and +25.7%.
            //
            // Folding an extension of a known constant is exact arithmetic, so
            // unlike the identity test itself it needs no fit precondition --
            // the value written is the one the extension would have produced.
            int64_t c = 0;
            const bool folds = extConstantFold(I, sev, c);
            if (viaD && crossedNarrow)
                CFG_DEBUG_PRINT("RedundantExt", "  [narrow-copy] %s : inner %s through %s (size %d)\n",
                                renderInstr(I).c_str(), renderInstr(*D).c_str(),
                                renderInstr(*crossedNarrow).c_str(), (int)crossedNarrow->size);
            downgrades.push_back({&I, folds, c, (viaD && crossedNarrow) ? D->rd : NO_REG});
        }
    }
    for (const Downgrade& d : downgrades) {
        Instruction& I = *d.I;
        if (d.folds) {
            I.op = Op::MOV_RI;
            I.rs1 = NO_REG;
            I.rs2 = NO_REG;
            I.imm = d.c;
        } else {
            I.op = Op::COPY;
            if (d.copyFrom != NO_REG) I.rs1 = d.copyFrom;
        }
        I.size = 8;                 // the value is full-width by construction
        I.clearFlag(FLAG_SIGNED);   // no extension left to describe
        ++n;
    }
    return n;
}

// disp]` operand of the load itself, via the recursive amMatchAddr matcher
// above (one walk, all shapes: a[i], a[3], s.field, a[i].f, p+k, …). Being
// pre-RA it also kills the consumed address-arith vregs → less register
// pressure. A pass, not a peephole: it needs whole-function single-use analysis
// (the ops need not be adjacent) and it changes register pressure.
// `indexOnly` restricts the pass to simplifying the INDEX of an already-indexed
// memory op, leaving every not-yet-indexed op alone. That is what the second
// invocation (post-IndVarWiden) is for: widening the IV is the only thing that
// changed, so re-opening the base decomposition would re-litigate choices tuned
// against measurement (amMatchAddr's shared-scale gate, matmul_tiled) for no
// reason of its own.
static void sweepDeadAddressArith(CFG& cfg);

static size_t foldAddressModes(CFG& cfg, ScalarEvolution* sev, bool indexOnly) {
    // Uses as a MEMORY BASE, counted alongside: a value used only that way dies once every
    // one of those operands has folded it away (see the shared-add rule below).
    VRegToU32 memBaseUses;
    const SsaDefUse du = buildSsaDefUse(cfg, [&](Instruction& I, CFGBlock&) {
        if (memBasePos(I.op) == MemBasePos::None) return;
        const MemOperand a = memOperand(I);
        const RegAddr* r = std::get_if<RegAddr>(&a);
        if (r && r->base != NO_REG) vrU32::incGrowing(memBaseUses, r->base);
    });
    size_t folded = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& I : blk->irBlock->instructions) {
            // The address base is rs1 for a load and rd for a store. The
            // matcher itself is op-agnostic; only the base operand slot differs.
            // FP loads/stores (MOVSD/MOVSS_RM/MR) share the exact same shape:
            // the address tree is integer (GP) arithmetic regardless of whether
            // the loaded/stored value is integer or FP, so the same recursive
            // matcher and the same [base+idx*scale+disp] lowering apply.
            const bool isLoad  = isMemLoad(I.op);
            const bool isStore = isMemStore(I.op);
            if (memBasePos(I.op) == MemBasePos::None) continue;
            // A slot address has no base register or displacement to fold into
            // until FrameFinalize rewrites it -- and the resolved
            // post-FrameFinalize instructions don't pass through this pass.
            const MemOperand addr = memOperand(I);
            const RegAddr* ra = std::get_if<RegAddr>(&addr);
            if (!ra) {
                CFG_DEBUG_PRINT("AddrModeFold",
                    "  skip %s rd=v%u : frame slot\n",
                    opToString(I.op), I.rd.num());
                continue;
            }
            const VReg curIndex = ra->index;
            if (curIndex != NO_REG) {
                // Already indexed, so the BASE decomposition below has nothing
                // left to do -- but the INDEX can still be `iv + k`, and `k`
                // belongs in the displacement rather than in a per-copy `lea`.
                //
                // Goes through memOperand / setMemOperand rather than `rs2`
                // so it reaches the ARITH_RM family too, whose index is rs3.
                // That is not a hypothetical: foldLoadIntoAlu runs between the
                // two invocations of this pass, so by the second one prefix_sum
                // and gather_sum's loads ARE ADD_RM, and a plain rs2 rewrite
                // reached their stores only.
                //
                // This is not reachable on the first invocation for the shape it
                // targets: an unrolled copy's index is then `movx(add(iv, k))`
                // on a 32-bit IV, and threading a RUNTIME widen is unsound (a
                // negative int32 index must stay sign-extended). IndVarWiden
                // later removes that widen, which is why the pipeline runs this
                // pass a second time after it -- see the second slot.
                if (!x64::isVirtualReg(curIndex)) continue;
                AddrMode ix;
                ix.base = ra->base;                     // occupy the base slot so
                                                        // a decomposed index can't
                                                        // claim it out from under us
                ix.disp = ra->disp;
                std::vector<Instruction*> ixConsumed;
                amMatchIndex(curIndex, ra->scale ? ra->scale : 1, ix, du,
                             ixConsumed, sev, /*canConsume=*/true);
                if (!ix.valid) continue;
                if (ix.index == curIndex && ix.disp == ra->disp) continue;   // no change
                if (ix.disp < INT32_MIN || ix.disp > INT32_MAX) continue;
                CFG_DEBUG_PRINT("AddrModeFold",
                    "  REINDEX %s rd=v%u : index v%u -> v%u scale=%d disp=%lld"
                    " (consumed %zu)\n",
                    opToString(I.op), I.rd.num(), curIndex.num(),
                    ix.index.num(), ix.scale, (long long)ix.disp,
                    ixConsumed.size());
                RegAddr reindexed = *ra;
                reindexed.index = ix.index;
                reindexed.scale = (ix.index != NO_REG) ? static_cast<int8_t>(ix.scale) : 0;
                reindexed.disp  = static_cast<int32_t>(ix.disp);
                setMemOperand(I, reindexed);
                for (Instruction* c : ixConsumed) *c = Instr::nop();
                ++folded;
                continue;
            }
            // Base decomposition is for plain loads/stores only, as it always
            // was: LEA and the ARITH_RM family reach here but have no separate
            // base-address tree this pass is set up to rewrite.
            if (indexOnly || (!isLoad && !isStore)) continue;
            const VReg baseV = ra->base;
            if (!x64::isVirtualReg(baseV)) {
                CFG_DEBUG_PRINT("AddrModeFold",
                    "  skip %s : base v%u not virtual\n",
                    opToString(I.op), baseV.num());
                continue;
            }
            // SOLE USE decides whether the address tree may be CONSUMED, not
            // whether the fold may happen.
            //
            // A `du.uses(baseV) != 1 -> skip` rule would guard against
            // amMatchAddr NOPing instructions the OTHER user still needs, but
            // that argues against consuming, not against folding. A SIB byte
            // computes `base + index*scale + disp` for free, so absorbing the
            // same tree into each user costs nothing per user and removes a
            // register; matching addressing modes per-use is what LLVM does.
            //
            // Two accesses sharing one address is exactly the shape that reaches
            // here once anything gives a value a second name (histogram_u8's
            // `bins[d & 255] = bins[d & 255] + 1`). With canConsume off the tree
            // survives for the other user and DCE removes it once every user
            // has folded.
            const bool soleUse = (du.uses(baseV) == 1);
            static const bool multiUseFold = kAddrFoldMultiUse.asBool();
            // A SHARED `add base, idx` WHOSE EVERY USE IS A MEMORY BASE is decomposed into
            // each user and dies once they all fold. This is the case the matcher's
            // shared-node gate refuses in general (decomposing a shared add keeps its leaves
            // live for nothing: matmul_tiled +6.35%), made cheap by two facts checked here:
            // every use is an address, so the add itself goes away; and it is one add of two
            // registers, which fill the SIB's base and index exactly. At worst the two
            // operands are live where the one result was -- LLVM's
            // isProfitableToFoldIntoAddressingMode accepts exactly that trade when every use
            // is a memory use. Expression CSE produces it -- two accesses `[p + i*16]` and
            // `[p + i*16 + 8]` merged into one `add`, which then costs an instruction per
            // iteration (umap's probe loop; with neither operand otherwise live once SSA CSE
            // looks through copies, try_get's compare and load).
            // The same holds for a shared `add base, imm` (an unrolled copy's `p + 64*j` off a
            // pointer IV, read by its load, its FMA's operand and its store): the constant goes
            // into each user's displacement and only `base`, live anyway, is left.
            static const bool sharedAddFold = kAddrFoldSharedAdd.asBool();
            static const bool sharedConstAddFold = kAddrFoldSharedConstAdd.asBool();
            const Instruction* sharedAdd = nullptr;
            if (!soleUse && du.uses(baseV) >= 2 &&
                vrU32::get(memBaseUses, baseV) == static_cast<uint32_t>(du.uses(baseV))) {
                auto sd = du.defOf.find(baseV);
                const Instruction* d = sd == du.defOf.end() ? nullptr : sd->second;
                const bool wide = d && (d->size == 8 || d->size == 0) && x64::isVirtualReg(d->rs1);
                if (wide && sharedAddFold && d->op == Op::ADD_RR && x64::isVirtualReg(d->rs2))
                    sharedAdd = d;
                if (wide && sharedConstAddFold && d->op == Op::ADD_RI && d->imm >= INT32_MIN &&
                    d->imm <= INT32_MAX)
                    sharedAdd = d;
            }
            if (!soleUse && !multiUseFold && !sharedAdd) {
                CFG_DEBUG_PRINT("AddrModeFold",
                    "  skip %s : base v%u has %d uses (need 1)\n",
                    opToString(I.op), baseV.num(), du.uses(baseV));
                continue;
            }

            AddrMode am;
            am.disp = ra->disp;                   // seed with the op's own disp
            std::vector<Instruction*> consumed;
            if (sharedAdd) {
                // Nothing is consumed: the add stays for its other users until the last
                // one folds, and the dead-after-decompose sweep below removes it.
                amMatchAddr(sharedAdd->rs1, am, du, consumed, sev, 1, false);
                if (sharedAdd->op == Op::ADD_RI) am.disp += sharedAdd->imm;
                else amMatchAddr(sharedAdd->rs2, am, du, consumed, sev, 1, false);
            } else {
                amMatchAddr(baseV, am, du, consumed, sev, 0,
                            /*canConsume=*/soleUse);
            }

            if (!am.valid) {
                // SHALLOW, when the whole tree has more registers than a SIB holds
                // (`d + pos + i`: three leaves): a sole-use 64-bit `add a, b` base is
                // still `[a + b]`, and the add goes. An operand that is itself an add
                // takes the index slot, which is HoistIndexAddend's `[B + (v + w)]`:
                // it then rebases an invariant `B + w` into the preheader, as
                // regex_native's memchr indexes off a hoisted `d + pos` (the
                // mask-build idiom's window load, inlined into a line scan).
                const Instruction* top = nullptr;
                static const bool shallowOn = kAddrFoldShallow.asBool();
                if (shallowOn && soleUse && !sharedAdd) {
                    auto sd = du.defOf.find(baseV);
                    top = sd == du.defOf.end() ? nullptr : sd->second;
                    if (top && !(top->op == Op::ADD_RR && (top->size == 8 || top->size == 0) &&
                                 x64::isVirtualReg(top->rs1) && x64::isVirtualReg(top->rs2) &&
                                 ra->index == NO_REG))
                        top = nullptr;
                }
                if (!top) {
                    CFG_DEBUG_PRINT("AddrModeFold",
                        "  skip %s base=v%u : matcher invalid\n",
                        opToString(I.op), baseV.num());
                    continue;
                }
                auto isAdd = [&](VReg r) {
                    auto it = du.defOf.find(r);
                    return it != du.defOf.end() && it->second->op == Op::ADD_RR;
                };
                const bool swap = isAdd(top->rs1) && !isAdd(top->rs2);
                RegAddr shallow = *ra;
                shallow.base  = swap ? top->rs2 : top->rs1;
                shallow.index = swap ? top->rs1 : top->rs2;
                shallow.scale = 1;
                CFG_DEBUG_PRINT("AddrModeFold",
                    "  FOLD-SHALLOW %s rd=v%u : base=v%u index=v%u disp=%d\n",
                    opToString(I.op), I.rd.num(), shallow.base.num(),
                    shallow.index.num(), (int)shallow.disp);
                setMemOperand(I, shallow);
                *du.defOf.at(baseV) = Instr::nop();
                ++folded;
                continue;
            }
            if (consumed.empty() && !sharedAdd) { // nothing decomposed → no change
                CFG_DEBUG_PRINT("AddrModeFold",
                    "  skip %s base=v%u : nothing decomposed (leaf)\n",
                    opToString(I.op), baseV.num());
                continue;
            }
            if (am.base == NO_REG) {              // need a base reg for [base+…]
                CFG_DEBUG_PRINT("AddrModeFold",
                    "  skip %s base=v%u : no base reg after decompose\n",
                    opToString(I.op), baseV.num());
                continue;
            }
            if (am.disp < INT32_MIN || am.disp > INT32_MAX) {
                CFG_DEBUG_PRINT("AddrModeFold",
                    "  skip %s base=v%u : disp %lld out of range\n",
                    opToString(I.op), baseV.num(), (long long)am.disp);
                continue;
            }

            CFG_DEBUG_PRINT("AddrModeFold",
                "  FOLD %s rd=v%u : base=v%u index=v%u scale=%d disp=%lld (consumed %zu)\n",
                opToString(I.op), I.rd.num(),
                am.base.num(), am.index.num(),
                am.scale, (long long)am.disp, consumed.size());
            RegAddr decomposed = *ra;
            decomposed.base  = am.base;
            decomposed.index = am.index;                   // NO_REG if no index
            decomposed.scale = (am.index != NO_REG) ? static_cast<int8_t>(am.scale) : 0;
            decomposed.disp  = static_cast<int32_t>(am.disp);
            setMemOperand(I, decomposed);
            for (Instruction* c : consumed) *c = Instr::nop();
            ++folded;
        }
    }

    // Sweep the address arithmetic the fold DECOMPOSED but could not consume.
    //
    // A node
    // with several users is rebuilt into each user's SIB and deliberately left
    // alive -- and once the LAST of those users folds, it is dead with nobody to
    // remove it. hmap_u is the case: `keys[h]` and `vals[h]` share one
    // `mov rdi, rbx / shl rdi, 2`, both fold to `[base + rbx*4]`, and the pair
    // then sits in the loop computing a value nothing reads.
    //
    // No DCE pass runs between here and RegRewrite, so the sweep is local. It is
    // a fixpoint because deaths cascade: the `shl` dying is what makes the `mov`
    // feeding it dead. Restricted to PURE ops -- anything that loads, stores or
    // affects flags stays, whatever its def's use count says.
    if (folded) sweepDeadAddressArith(cfg);
    return folded;
}

static void sweepDeadAddressArith(CFG& cfg) {
        bool again = true;
        while (again) {
            again = false;
            VRegToU32 uses(computeMaxVReg(cfg) + 1, 0u);
            forEachReachableInstrUses(cfg, [&](const CFGBlock*, const Instruction&, const VRegList& u) {
                for (VReg x : u) {
                    size_t xi = x.num();
                    if (xi < uses.size()) ++uses[xi];
                }
            });
            for (auto& blk : cfg.blocks) {
                if (!blk->reachable || !blk->irBlock) continue;
                for (auto& I : blk->irBlock->instructions) {
                    if (I.op == OpRegistry::NOP || !InstrAccess::isPure(I.op)) continue;
                    VReg d = InstrAccess::getDef(I);
                    if (d == NO_REG || !x64::isVirtualReg(d)) continue;
                    size_t di2 = d.num();
                    if (di2 < uses.size() && uses[di2] != 0) continue;
                    CFG_DEBUG_PRINT("AddrModeFold",
                        "  dead after decompose: %s rd=v%u\n", opToString(I.op), d.num());
                    I = Instr::nop();
                    again = true;
                }
            }
        }
}

// LLVM LICM's hoistGEP on a FOLDED address. `[B + (v + w)*s + d]`, with B and w invariant in
// the access's loop and v varying, is `[(B + w*s) + v*s + d]`: the invariant half becomes one
// LEA in the preheader, shared by every access with the same (loop, B, w, s), and the in-loop
// `add` dies. deque's walk is the case: `map[first_block + linear / B]` added the invariant
// `first_block` to the shifted index for every element, where clang indexes off
// `map + first_block*8` computed once.
//
// Only when EVERY use of the index `add` is a memory index -- otherwise it survives for the
// other readers and the rewrite saves nothing per iteration. 64-bit adds only: the SIB
// computes `base + index*scale` at full width, so the reassociation is exact.
static size_t hoistInvariantIndexAddends(CFG& cfg, AnalysisManager& am) {
    am.getResult<LoopAnalysis>(cfg);
    if (cfg.loops.empty()) return 0;
    const DefBlockMap defBlk = buildDefBlockMap(cfg);
    // Copies, not pointers: the preheader inserts below reallocate instruction vectors.
    struct AddDef { VReg rs1, rs2; };
    VRegMap<AddDef> addOf;
    VRegMap<int> uses, indexUses;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& I : blk->irBlock->instructions) {
            if (I.op == Op::ADD_RR && (I.size == 8 || I.size == 0) && x64::isVirtualReg(I.rd) &&
                x64::isVirtualReg(I.rs1) && x64::isVirtualReg(I.rs2))
                addOf[I.rd] = AddDef{I.rs1, I.rs2};
            VRegList u;
            InstrAccess::getUses(I, u);
            for (VReg x : u) ++uses[x];
            if (memBasePos(I.op) != MemBasePos::None) {
                const MemOperand a = memOperand(I);
                const RegAddr* r = std::get_if<RegAddr>(&a);
                if (r && r->index != NO_REG) ++indexUses[r->index];
            }
        }
    }
    VRegMinter minter(cfg);
    struct Key {
        const LoopInfo* L; VReg base; VReg inv; int scale;
        bool operator==(const Key& o) const {
            return L == o.L && base == o.base && inv == o.inv && scale == o.scale;
        }
    };
    std::vector<std::pair<Key, VReg>> hoisted;
    size_t rewritten = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock || !blk->loop) continue;
        const LoopInfo* L = blk->loop;
        CFGBlock* P = nullptr;
        for (auto& I : blk->irBlock->instructions) {
            if (memBasePos(I.op) == MemBasePos::None) continue;
            const MemOperand addr = memOperand(I);
            const RegAddr* ra = std::get_if<RegAddr>(&addr);
            if (!ra) continue;
            const VReg base = ra->base;
            const VReg ix = ra->index;
            if (base == NO_REG || ix == NO_REG || !x64::isVirtualReg(base) ||
                !x64::isVirtualReg(ix))
                continue;
            if (!vregInvariantInLoop(base, L, defBlk)) continue;
            auto ai = addOf.find(ix);
            if (ai == addOf.end()) continue;
            const AddDef add = ai->second;
            if (indexUses[ix] != uses[ix]) continue;
            const bool inv1 = vregInvariantInLoop(add.rs1, L, defBlk);
            const bool inv2 = vregInvariantInLoop(add.rs2, L, defBlk);
            if (inv1 == inv2) continue;
            const VReg w = inv1 ? add.rs1 : add.rs2;
            const VReg v = inv1 ? add.rs2 : add.rs1;
            const int scale = ra->scale ? ra->scale : 1;
            if (!P) P = loopEntryPred(L);
            if (!P || !P->irBlock) break;
            const Key key{L, base, w, scale};
            VReg t = NO_REG;
            for (const auto& h : hoisted) if (h.first == key) { t = h.second; break; }
            if (t == NO_REG) {
                t = minter.mintLike(base);
                auto& pins = P->irBlock->instructions;
                const size_t at = insertPosBeforeTerminators(pins);
                pins.insert(pins.begin() + static_cast<long>(at),
                            Instr::lea_r_indexed(t, base, w, static_cast<int8_t>(scale), 0));
                hoisted.push_back({key, t});
                CFG_DEBUG_PRINT("AddrModeFold",
                    "  hoist index addend: v%d*%d + base v%d -> v%d in %s\n",
                    (int)w.num(), scale, (int)base.num(), (int)t.num(), blockId(P).c_str());
            }
            RegAddr hoistedAddr = *ra;
            hoistedAddr.base  = t;
            hoistedAddr.index = v;
            setMemOperand(I, hoistedAddr);
            ++rewritten;
        }
    }
    return rewritten;
}

// ---------------------------------------------------------------------------
// foldLoadIntoAlu: fuse a single-use integer load
// into the ALU op that consumes it, producing the 3-address memory-source form
//   rd = rs1 OP [rs2(base) + rs3(index)*scale + disp]      (ADD_RM..XOR_RM)
// instead of `MOV_RM tmp, [mem]; OP rd, rs1, tmp` — clang/gcc's load-op fusion
// (`add eax, dword [rcx + rdx*4]`). Runs after foldAddressModes (so the load
// already carries its SIB index) and BEFORE register allocation (the consumed
// load vreg dies → less pressure), on strict-SSA IR.
//
// Safety: (1) the load result is single-use, so deleting the load is sound;
// (2) the load and the ALU op sit in the same block and the ALU op's position reads
// the memory state the load read (MemorySSAResult::stateBefore == the load's defining
// access), so the deferred read returns the same value -- MemorySSA's own Def
// classification decides what writes, so a pure call or a flag-only memory compare
// between them is not a barrier; (3) the load width equals the ALU width,
// so the memory-operand op reproduces it without any signed/zero widening a
// folded MOVSXD/MOVZX would have applied. Commutative ops (ADD/IMUL/AND/OR/XOR)
// fold either source; SUB only the subtrahend rs2, since SUB_RM is rs1 - [mem].
// The rd–base / rd–index interference edges (InterferenceGraph::build) keep the
// destination off the address registers so the rd!=rs1 lowering's `mov rd, rs1`
// can never clobber them.
// The opcode-set predicates are InstrAccess::isGprAluRegReg / isCommutativeGprAlu,
// so the SPILLER can ask the
// same question when ranking victims: a value whose every use folds into a
// memory operand costs nothing extra in a slot. One definition, because a set
// that decides BOTH what folds and what is cheap to spill must not drift.
// `f(blk, instrs, idx)` for each instruction of every reachable block, in order -- the walk
// the load-fusion passes make. They rewrite in place (a fused load becomes a NOP, nothing is
// inserted or erased), so `idx` stays valid across the walk.
template <typename F>
static void forEachReachableInstr(CFG& cfg, F&& f) {
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& instrs = blk->irBlock->instructions;
        for (size_t idx = 0; idx < instrs.size(); ++idx) f(blk.get(), instrs, idx);
    }
}

static size_t foldLoadIntoAlu(CFG& cfg, AnalysisManager& am) {
    // Built once: a fusion NOPs a load (its Use stays recorded, and a Use changes no
    // state) and turns an ALU op into a read at the same index, so no Def moves and no
    // index shifts.
    const auto mssa = am.getResult<MemorySSAAnalysis>(cfg);
    const SsaDefUse du = buildSsaDefUse(cfg, nullptr);

    size_t folded = 0;
    forEachReachableInstr(cfg, [&](CFGBlock* blk, InstrVec& instrs, size_t idx) {
        Instruction& I = instrs[idx];
        // The memory-operand COMPARE folds (CMP_MI / CMP_MR) carry an
        // off-switch so their runtime effect can be measured; the plain RM
        // folds are older and stay on. See kSkipMemCmpFold.
        static const bool memCmpOk = !kSkipMemCmpFold.asBool();
        const bool isCmpImm = memCmpOk && (I.op == Op::CMP_RI);
        if (!InstrAccess::isGprAluRegReg(I.op) && !isCmpImm) return;
        const uint8_t aluSize = I.operandBytes();

        // Is `loadReg` a single-use load this ALU op may absorb? Every
        // safety rule lives here so the rewrite shapes below cannot drift
        // apart. Returns the defining load, or nullptr.
        auto fusableLoad = [&](VReg loadReg) -> Instruction* {
            if (!x64::isVirtualReg(loadReg)) return nullptr;
            if (du.uses(loadReg) != 1) return nullptr;           // single-use load
            auto it = du.defOf.find(loadReg);
            if (it == du.defOf.end()) return nullptr;
            Instruction* ld = it->second;
            // A plain int load (MOV_RM) OR an extending load (MOVX_RM =
            // movzx/movsx). MOVX_RM is safe to fuse here PRECISELY because
            // of the width check below : the fused RM form reads memory at
            // `aluSize`, and the fold only fires when aluSize == the load
            // width, so the consumer never observes MOVX_RM's zero/sign
            // extension into the upper bits -- the byte/word compare or
            // arith reads exactly the loaded bytes either way. Excluding MOVX_RM
            // would strand byte-width loads in a register (e.g. the
            // `sbase[i+k] != needle[k]` compare-load in memmem-verify), raising
            // pressure enough to spill.
            if (ld->op != Op::MOV_RM && ld->op != Op::MOVX_RM) return nullptr;
            if (slotAddress(*ld)) return nullptr;  // slot-form load — FrameFinalize rewrites this; no fusion until then
            if (ld->operandBytes() != aluSize) return nullptr;  // no width change (also makes MOVX_RM's extension unobservable)
            // Load must precede I in this block, and I must read the memory state
            // the load read.
            for (size_t k = idx; k-- > 0; ) {
                if (&instrs[k] != ld) continue;
                const MemoryAccess* acc = mssa->accessFor(blk, static_cast<int>(k));
                if (!acc || !acc->definingAccess) return nullptr;
                return mssa->stateBefore(blk, static_cast<int>(idx)) == acc->definingAccess
                           ? ld : nullptr;
            }
            return nullptr;
        };

        // Memory as the RIGHT operand: `rd = rs1 OP [mem]`. `accReg` is the
        // surviving register operand.
        auto tryFoldMemRight = [&](VReg loadReg, VReg accReg) -> bool {
            Instruction* ld = fusableLoad(loadReg);
            if (!ld) return false;
            I.op    = InstrAccess::gprAluRegRegToRegMem(I.op);
            I.rs1   = accReg;
            adoptLoadOperand(I, *ld);
            I.size  = aluSize;
            *ld = Instr::nop();
            return true;
        };

        // Memory as the LEFT operand: `cmp [mem], reg` / `cmp [mem], imm`.
        // CMP_RM is `rs1 - [mem]`, so when the LOADED value is the compare's
        // LEFT operand the RM form would invert the comparison -- which is
        // why CMP_MR/CMP_MI exist as separate ops. Operand order is
        // preserved exactly, so no branch-condition inversion is involved.
        //
        // The address SLOTS differ from the RM family (base `rd`, index `rs2`,
        // where RM uses rs2/rs3); setMemOperand places them for the new op.
        // `rs1 == NO_REG` is what distinguishes the _MI shape from _MR, so
        // the immediate form must leave it clear.
        auto tryFoldMemLeft = [&](VReg loadReg, VReg accReg, Op dstOp) -> bool {
            Instruction* ld = fusableLoad(loadReg);
            if (!ld) return false;
            I.op    = dstOp;
            I.rs1   = accReg;     // NO_REG for the _MI form
            I.rs3   = NO_REG;
            adoptLoadOperand(I, *ld);
            I.size  = aluSize;
            *ld = Instr::nop();
            return true;
        };

        // `x == 0` on a loaded byte is the single commonest shape there is
        // (`if (used[h] == 0)`), and it was stranded: the op set below is
        // register-register, so the immediate compare never even reached the
        // fold and the load sat in a register behind a movzx + test.
        if (isCmpImm) {
            if (tryFoldMemLeft(I.rs1, NO_REG, Op::CMP_MI)) { ++folded; }
            return;
        }

        if (tryFoldMemRight(I.rs2, I.rs1)) { ++folded; return; }
        if (InstrAccess::isCommutativeGprAlu(I.op) && tryFoldMemRight(I.rs1, I.rs2)) { ++folded; return; }
        // Non-commutative CMP with the LOADED value on the left: the only
        // form that expresses it is CMP_MR.
        if (memCmpOk && I.op == Op::CMP_RR &&
            tryFoldMemLeft(I.rs1, I.rs2, Op::CMP_MR)) { ++folded; return; }
    });
    return folded;
}

// ============================================================================
// If-conversion : lower a CMP + Jcc + Jmp diamond into
// `MOV / CMOVcc` when both arms contain only pure register writes. Runs
// post-PhiDestruct while the diamond is at its cleanest -- each arm is a
// distinct block ending in `COPY v_phi, v_arm_value ; JMP merge`.
// ============================================================================

// What a diamond's terminating compare selects: an integer CMOVcc, or the FP
// MAXSD/MINSD (MAXSS/MINSS) pattern. Shared by both if-conversion entry points.
//
// Stated with the two shared predicates rather than a hand-written op list, so
// a compare form added to the ISA cannot silently fall out of the GPR class.
//
// MEMORY-OPERAND COMPARES ARE EXCLUDED ON PURPOSE. Admitting them is otherwise
// sound -- the compare sits in the head block and executes on both paths whether
// or not a load is folded into it, and the GPR path never reads cmp's operands
// (only the FP MAX/MIN pattern does, reached solely via UCOMIS*) -- and it works
// (`if (a[i] < b[i])` becomes a cmov).
//
// It is still wrong to do. A fused compare marks the shape where the operands
// came from memory, which is where an arm's value has to be MATERIALISED into a
// register to be CMOV'd, and those shapes are the pressure-tight ones. Admitting
// them spilled 8 bytes into the memmem-verify loop of test_shallow_fold_pressure
// (framed JIT -O2, where RBP is reserved and there is no headroom), while
// changing the cmov count on none of the bench kernels. Revisit with a pressure
// model, not by widening the class.
enum class CmpKlass { Gpr, FpDouble, FpFloat, None };

static CmpKlass classifyIfConvCompare(Op op) {
    if (isFlagSettingCompare(op)) return CmpKlass::Gpr;
    if (op == Op::UCOMISD_RR)     return CmpKlass::FpDouble;
    if (op == Op::UCOMISS_RR)     return CmpKlass::FpFloat;
    return CmpKlass::None;
}

// ---- if-conversion's pressure gate ---------------------------------------
//
// A CMOV needs BOTH arm values in registers at once; the branch it replaces
// needed only the one on the taken path. So every conversion costs one more
// simultaneously-live GPR, and on a pressure-tight shape that is a spill.
//
// This was seen in test_shallow_fold_pressure's memmem-verify loop, and only under
// framed JIT -O2, where RBP is reserved and the budget is one lower. Hence the budget is
// allocatableGprCount -- the allocator's own k, which already differs by one
// between the two frame policies -- rather than a number.
//
// NOT a probability gate: the discriminator for branch-vs-branchless is ENTROPY,
// which static BFI cannot see (mix78 and mixdet share probability 0.875 and want
// opposite lowerings), and unconditional if-conversion is the right DEFAULT --
// 1.6-3.6x on the unpredictable branches that dominate, against 1.17x lost on
// deterministic ones. This asks a different question with a real answer: not
// branch mispredict" but "does the register file have room". A conversion that
// spills is wrong however the branch behaves.
//
// REGION IS THE DIAMOND, not the enclosing loop, and that distinction is the
// whole gate. The extra liveness a CMOV creates is LOCAL -- thenVal and elseVal
// overlap only between their defs and the select -- so the question is the
// pressure AT THIS DIAMOND, which already counts everything live across it
// including loop-carried values. Gating on the loop's peak instead asks whether
// the loop's WORST point has room for a value that is not live there: it
// declined all 6 of matmul's conversions, plus callpress and branch_shapes,
// because those loops peak somewhere else entirely. CSE gates on the loop peak
// for the opposite reason -- the value it pins IS live loop-wide.
static uint32_t ifConvGprBudget(const CFG& cfg) {
    // allocatableGprCount, NOT a local constant, and NOT with a margin.
    //
    // It is the same call pipeline.cpp constructs the colorer with
    // (`SsaPipeline ssa(allocatableGprCount(fn->useRspAddressing), 16)`), which
    // makes this budget the allocator's actual k rather than a second opinion
    // about it -- 14 framed, 15 under frame-pointer omission where RBP rejoins
    // the pool. LSR reads it the same way.
    //
    // No margin on top. CSE takes one because it is deciding whether to PIN a
    // value for a whole loop, where being conservative is cheap; here the margin
    // costs conversions outright.
    const Function* fn = cfg.function;
    return allocatableGprCount(fn && fn->useRspAddressing);
}

// BLOCK LIVE-OUT SETS FOR ONE IF-CONVERSION SWEEP, kept exact across conversions
// without rebuilding whole-function liveness (KeptLiveness, kept_liveness.h).
//
// Each conversion splices its arms into the entry block, so liveness it took from the
// analysis cache is stale for the next candidate. A conversion changes liveness only
// inside its own diamond. What is live INTO the entry is unchanged (every value an arm
// read was already live through the entry, and the phi's value is still defined below
// it), and what is live OUT of the merge is unchanged (nothing after the merge moved). So
// after a splice exactly these update: the merge's live-in (rescanned), and the live-out
// of the entry and of the emptied arms, which now pass straight through to the merge. The
// entry's live-in is rescanned and CHECKED equal. Edges are rebuilt only after the sweep,
// so these are the sets a rebuild over the current (stale) edges would produce.
struct IfConvLiveness {
    bool built = false;
    bool mutatedBeforeBuild = false;   // a conversion ran before the first gate query
    bool available = true;             // false: no liveness to judge on (gate stays open)
    KeptLiveness kept;
    // The copy roots the pressure seats values by (ValueSeats). Built with the liveness and
    // kept for the sweep: a conversion adds selects and moves arm code, but in SSA no vreg
    // gains a second def, so no copy relation changes.
    ifrules::CopyValues values;
    // The transit discount's question per loop -- the values it defines and uses -- built at a
    // loop's first gate query and extended with each conversion's entry block
    // (ifConvNoteConverted). A conversion only ADDS to a loop's values: the arms move into the
    // entry, which is in the same loop, a merge phi becomes a select there, the compare stays
    // for its flags, and the one value it may mint is defined in the entry. Collected per
    // diamond, it was diamonds x loop: 37 ms and growth exponent 1.76 on a generated program of
    // one long loop body.
    struct LoopValues { VRegSet defs, uses; };
    FlatMap<const LoopInfo*, LoopValues> loopValues;
};

// The values `L` defines and uses, from the cache when a gate query already built them.
static const IfConvLiveness::LoopValues& ifConvLoopValues(IfConvLiveness& L, const LoopInfo* loop) {
    auto [it, fresh] = L.loopValues.try_emplace(loop);
    if (fresh) collectRegionDefsUses(loop->blocks, it->second.defs, it->second.uses);
    return it->second;
}

// A conversion at `entry` wrote only that block: its values join every enclosing loop's set.
static void ifConvNoteConverted(IfConvLiveness& L, CFGBlock* entry) {
    for (const LoopInfo* loop = entry->loop; loop; loop = loop->parent) {
        auto it = L.loopValues.find(loop);
        if (it != L.loopValues.end()) collectRegionDefsUses({entry}, it->second.defs, it->second.uses);
    }
}

static void ifConvBuildLiveness(CFG& cfg, AnalysisManager& am, IfConvLiveness& L) {
    CFG_PASS_TIME("IfConv::LivenessBuild");
    L.built = true;
    // The analysis cache may predate a conversion this sweep already made.
    if (L.mutatedBeforeBuild) am.invalidate<SsaLivenessAnalysis>();
    CFG_PASS_TIME("IfConv::LivenessBuild.Analysis");
    if (!L.kept.build(cfg, am)) L.available = false;
    if (pressureSeatsCopyValues()) L.values = ifrules::buildCopyValues(cfg);
}

// Which run of if-conversion is deciding. The BeforeUnroll slot reads IR that address-
// mode and load folding have not yet shrunk, so its pressure is an OVERSTATEMENT: it
// may not use the "already over budget" exemption below, whose premise is that the
// allocator sees the same pressure. memmem-verify read 15 there and 14 at the allocator,
// where the cmov was the one value too many (8 bytes spilled, framed -O2).
enum class IfConvSlot { BeforeUnroll, Late };

// Peak pressure in the selects' register class over just this diamond's blocks: a
// backward walk of each from its exact live-out set, counting live vregs of that class
// at every point as computePressure does (liveBefore only, no def-at-point bump). A
// CMOV costs GPRs; an FP select (maxsd, or a mask and a blend) costs XMM registers.
static bool ifConvFitsPressure(CFG& cfg, AnalysisManager& am,
                               const std::vector<CFGBlock*>& region, IfConvLiveness& L,
                               IfConvSlot slot, int selects, bool xmm) {
    if (!L.built) ifConvBuildLiveness(cfg, am, L);
    if (!L.available) return true;   // no liveness to judge on: leave the decision alone
    const Function* fn = cfg.function;

    // THE TRANSIT DISCOUNT, as the unroll and LICM gates apply it (loopPeakPressure): a
    // value live across the diamond's loop but neither defined nor used in it is spilled
    // around that loop, so it holds no register at the select. clamp_loop inlined into its
    // bench wrapper read 15 against 15, most of it the wrapper's state, so the clamps
    // reached the unroller as branches and the loop ran at 1x.
    static const bool discountTransit = kIfConvDiscountTransit.asBool();
    LoopInfo* loop = region.front() ? region.front()->loop : nullptr;
    const bool discount = discountTransit && loop;
    const IfConvLiveness::LoopValues* inLoop = discount ? &ifConvLoopValues(L, loop) : nullptr;
    auto countsInLoop = [&](VReg vr) {
        return !discount || inLoop->defs.count(vr) != 0 || inLoop->uses.count(vr) != 0;
    };
    auto counted = [&](size_t v) {
        const VReg vr = cfg.function->regOf(VRegId{static_cast<uint32_t>(v)});
        return (xmm ? InstrAccess::isXmmVirtual(vr, fn) : InstrAccess::isGprVirtual(vr, fn)) &&
               countsInLoop(vr);
    };

    // The peak point and what is live there, so a decline names the values that fill it.
    const bool debug = cfgDebugActive();
    std::string peakAt;
    std::vector<VReg> peakLive;
    PressureResult pr;
    uint32_t& peak = xmm ? pr.peakXmm : pr.peakGpr;
    const char* cls = xmm ? "xmm" : "gpr";
    ValueSeats seats;
    if (pressureSeatsCopyValues()) seats.values = &L.values;
    for (CFGBlock* B : region) {
        if (!B || !B->reachable || !B->irBlock) continue;
        L.kept.forEachPoint(cfg, *B, [&](size_t idx, const BitVector& cur) {
            uint32_t g = 0;
            seats.nextPoint();
            cur.forEachSetBit([&](size_t v) {
                if (counted(v) && seats.firstOfValue(cfg.function->regOf(VRegId{static_cast<uint32_t>(v)}))) ++g;
            });
            if (g <= peak) return;
            peak = g;
            if (!debug) return;
            peakAt = blockId(B) + "[" + std::to_string(idx) + "]";
            peakLive.clear();
            cur.forEachSetBit([&](size_t v) {
                if (counted(v)) peakLive.push_back(cfg.function->regOf(VRegId{static_cast<uint32_t>(v)}));
            });
        });
    }

    // The oracle: the whole-function answer this replaces, from liveness rebuilt now.
    if (phorm_verify::enabled()) {
        CFG_PASS_TIME("Verify::IfConvPressure");
        am.invalidate<SsaLivenessAnalysis>();
        auto live = am.getResult<SsaLivenessAnalysis>(cfg);
        const RegionalLivenessResult* regional = live->regionalIfEnabled(cfg, am);
        PressurePolicy pol;
        pol.region = &region;
        pol.addDefAtPoint = false;
        if (seats.values) pol.values = seats.values;
        if (discount)
            pol.include = [&](VReg vr) {
                return InstrAccess::isXmmVirtual(vr, fn) != xmm || countsInLoop(vr);
            };
        const PressureResult full = computePressure(cfg, fn, live.get(), regional,
                                                    PressureBudget{}, pol);
        const uint32_t fullPeak = xmm ? full.peakXmm : full.peakGpr;
        if (fullPeak != peak) {
            phorm_verify::record("if-convert", fn ? fn->name.c_str() : "?",
                                 blockId(region.front()).c_str(), "local-pressure-mismatch",
                                 std::string(cls) + " local peak " +
                                 std::to_string(peak) + " vs whole-function " +
                                 std::to_string(fullPeak));
        }
    }
    const uint32_t peakSeen = peak;
    const PressureBudget bud = xmm
        ? PressureBudget{ kNoPressureBudget, xmmPressureBudget(), kNoPressureBudget }
        : PressureBudget{ ifConvGprBudget(cfg), kNoPressureBudget, kNoPressureBudget };
    const uint32_t budget = xmm ? bud.xmm : bud.gpr;

    // DECLINE ONLY WHEN THE CONVERSION IS THE STRAW: the diamond fits now and
    // does not with one more value. If it is ALREADY over budget the allocator
    // is spilling here whatever we do -- the CMOV is not the cause and refusing
    // it prevents nothing, it just loses the branchless win. callpress sits at
    // peak 30-33 against 15; gating on `base + 1 > budget` alone dropped both of
    // its conversions for no benefit.
    const bool fitsNow   = fitsWithDelta(pr, bud, xmm, 0, /*dLoc=*/0);
    // Each select holds both of its inputs where the branch held one.
    const bool fitsAfter = fitsWithDelta(pr, bud, xmm, 0, /*dLoc=*/selects);
    if (!fitsAfter && (fitsNow || slot == IfConvSlot::BeforeUnroll)) {
        CFG_DEBUG_PRINT("IfConvertSsa", "  %s: DECLINED, %s pressure %u + %d > budget %u\n",
                        cfg.function ? cfg.function->name.c_str() : "?",
                        cls, peak, selects, budget);
        if (cfgDebugActive()) {
            std::string live;
            for (VReg v : peakLive) live += " v" + std::to_string(static_cast<int>(v.num()));
            CFG_DEBUG_PRINT("IfConvertSsa", "    peak %u at %s, live:%s\n",
                            peakSeen, peakAt.c_str(), live.c_str());
        }
        return false;
    }
    if (!fitsNow)
        CFG_DEBUG_PRINT("IfConvertSsa", "  %s: over budget already, %s pressure %u > budget %u at %s\n",
                        cfg.function ? cfg.function->name.c_str() : "?",
                        cls, peak, budget, peakAt.c_str());
    return true;
}

// A single arm's if-convertible content : pure register moves (GPR + FP MOV
// chains), using a def-chain trace to avoid hoisting. Multi-op arith arms would
// need actual hoisting AND have to run before SpillColor so the coloring sees
// the hoisted interference.
static bool armInstrIsHoistable(const Instruction& in) {
    switch (in.op) {
        PHORM_CASES_BASE_REG_MOVE:
            return true;
        default:
            return false;
    }
}

// True iff `blk`'s instructions (excluding the trailing JMP) are all
// hoistable AND >= 1 of them. `out` receives the count of non-JMP ops.
static bool armIsHoistable(const CFGBlock& blk, size_t& out) {
    if (!blk.reachable || !blk.irBlock) return false;
    const auto& ins = blk.irBlock->instructions;
    if (ins.empty()) return false;
    if (ins.back().op != Op::X86_JMP) return false;
    if (ins.size() > 3) return false;   // Cap : <=2 pre-JMP ops.
    size_t nonJmp = 0;
    for (size_t i = 0; i + 1 < ins.size(); ++i) {
        if (!armInstrIsHoistable(ins[i])) return false;
        ++nonJmp;
    }
    if (nonJmp == 0) return false;
    out = nonJmp;
    return true;
}

static bool tryIfConvertDiamond(CFG& cfg, CFGBlock& entry) {
    if (!entry.reachable || !entry.irBlock) return false;
    auto& ein = entry.irBlock->instructions;
    // Entry must end with `[compare] + Jcc + Jmp` -- both terminators
    // with target blocks. The compare in slot [size-3] gates the
    // int-vs-FP rewrite (CMOVcc vs MAXSD/MINSD).
    if (ein.size() < 3) return false;
    Instruction& jmp = ein[ein.size() - 1];
    Instruction& jcc = ein[ein.size() - 2];
    if (jmp.op != Op::X86_JMP) return false;
    if (!jcc.targetBlock() || !jmp.targetBlock()) return false;
    // The compare op is expected in slot [size-3].
    Instruction& cmp = ein[ein.size() - 3];
    const CmpKlass klass = classifyIfConvCompare(cmp.op);
    if (klass == CmpKlass::None) return false;
    // For the GPR path, verify a Jcc-to-CMOVcc mapping exists (JO/JNO/
    // JP/JNP have no int-select analog worth optimizing).
    Op cmovOp = OpRegistry::NOP;
    if (klass == CmpKlass::Gpr) {
        cmovOp = jccToCmovcc(jcc.op);
        if (cmovOp == OpRegistry::NOP) return false;
    }
    // Jcc's target : the ELSE arm (executed when Jcc's cond is TRUE).
    // Jmp's target : the THEN arm (executed when Jcc's cond is FALSE).
    // `targetBlock` is a BasicBlock* ; find its wrapping CFGBlock.
    CFGBlock* elseBlk = nullptr;
    CFGBlock* thenBlk = nullptr;
    for (auto& b : cfg.blocks) {
        if (b->irBlock == jcc.targetBlock()) elseBlk = b.get();
        if (b->irBlock == jmp.targetBlock()) thenBlk = b.get();
    }
    if (!elseBlk || !thenBlk || elseBlk == thenBlk) return false;
    // Arms must be single-pred (entry only), single-succ (same merge block).
    if (elseBlk->predecessors.size() != 1 || elseBlk->predecessors[0] != &entry) return false;
    if (thenBlk->predecessors.size() != 1 || thenBlk->predecessors[0] != &entry) return false;
    if (elseBlk->successors.size() != 1 || thenBlk->successors.size() != 1) return false;
    CFGBlock* mergeBlk = elseBlk->successors[0];
    if (mergeBlk != thenBlk->successors[0]) return false;
    size_t thenN = 0, elseN = 0;
    if (!armIsHoistable(*thenBlk, thenN)) return false;
    if (!armIsHoistable(*elseBlk, elseN)) return false;
    // Each arm's LAST op is `COPY / MOV_RR rd=phi_out, rs1=arm_value`.
    // Both arms must write the SAME rd.
    Instruction& thenTail = thenBlk->irBlock->instructions[thenN - 1];
    Instruction& elseTail = elseBlk->irBlock->instructions[elseN - 1];
    if (thenTail.rd != elseTail.rd) return false;
    if (thenTail.rd == NO_REG) return false;
    const VReg phiOut = thenTail.rd;
    // Follow the arm's def chain to the ULTIMATE source vreg (must be
    // live in ENTRY). Each op is a pure MOV / COPY -- trace rd back
    // through rs1 until we hit a vreg NOT defined in this arm.
    auto resolveArmUltimate = [](CFGBlock& arm, size_t nOps, VReg tailSrc) {
        VReg cur = tailSrc;
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t i = 0; i + 1 < nOps; ++i) {
                const Instruction& in = arm.irBlock->instructions[i];
                if (in.rd == cur && in.rs1 != NO_REG) {
                    cur = in.rs1;
                    changed = true;
                    break;
                }
            }
        }
        return cur;
    };
    const VReg thenVal = resolveArmUltimate(*thenBlk, thenN, thenTail.rs1);
    const VReg elseVal = resolveArmUltimate(*elseBlk, elseN, elseTail.rs1);
    if (thenVal == NO_REG || elseVal == NO_REG) return false;
    // Same class-from-compare hazard as tryIfConvertSsaDiamond: klass is read
    // off the COMPARE op, but a CMOVcc selects GPR values only. An integer
    // compare can gate an FP-valued select (`if (neg) d/=m else d*=m`), and
    // armInstrIsHoistable admits FP moves, so an FP phi's destructed copies can
    // reach here. Emitting a GPR CMOVcc on them drops the then-arm. This runs
    // post-phi-destruct (operands are physregs), so key off the arm-tail op:
    // an FP result is a MOVSD/MOVSS/MOVAPD/MOVAPS copy or has an XMM rd
    // (isRdFP). If the selected value is FP, bail and keep the
    // branch. (The FP MAX/MIN path below is reached only via a UCOMISD/UCOMISS
    // compare, so it is unaffected.)
    if (klass == CmpKlass::Gpr) {
        auto isFpTail = [](const Instruction& t) { return t.isRdFP(); };
        if (isFpTail(thenTail) || isFpTail(elseTail)) return false;
    }
    // Emit either a CMOVcc (int) or a MAXSD / MINSD / MAXSS / MINSS (FP)
    // depending on the compare class. All four MAX/MIN ops share the
    // same 3-addr shape as CMOVcc : `rd = op(rs1, rs2)`, RMW so rs1
    // coalesces with rd.
    //
    // NO hoisting of arm pre-tail MOVs : downstream CopyElim's parallel-
    // move inserter shuffles the physregs holding the arm sources
    // (params RCX/RDX), and a hoisted `MOV rd, RCX` reads RCX AFTER it
    // was overwritten. Using the ultimate source directly (v16/v17)
    // keeps the CMOV/MAX inputs pinned to values ALIVE in entry at the
    // pre-Jcc program point.
    Op emitOp = OpRegistry::NOP;
    if (klass == CmpKlass::Gpr) {
        emitOp = cmovOp;
    } else {
        // FP MAX / MIN : the pattern must be `direct` -- ternary's chosen
        // branch matches the compare's operand-slot roles. IRGen emits
        // `UCOMISD lhs, rhs ; JBE -> else` for `lhs > rhs ? lhs : rhs`
        // (MAX) and `... ; JAE -> else` for `lhs < rhs ? lhs : rhs`
        // (MIN). Verify both the operand match (thenVal == compare's
        // rs1, elseVal == compare's rs2) AND the correct Jcc.
        if (thenVal != cmp.rs1 || elseVal != cmp.rs2) return false;
        const bool isDouble = (klass == CmpKlass::FpDouble);
        if (jcc.op == Op::X86_JBE) {
            // JBE -> else when a<=b (or unordered) ; then executed when a>b -> MAX.
            emitOp = isDouble ? Op::MAXSD_RR : Op::MAXSS_RR;
        } else if (jcc.op == Op::X86_JAE) {
            // JAE -> else when a>=b (or unordered) ; then executed when a<b -> MIN.
            emitOp = isDouble ? Op::MINSD_RR : Op::MINSS_RR;
        } else {
            return false;
        }
    }
    Instruction op{emitOp};
    op.rd  = phiOut;
    op.rs1 = thenVal;
    op.rs2 = elseVal;
    // Splice into entry : drop Jmp + Jcc, then for the FP path drop
    // the now-dead UCOMISD (MAXSD/MINSD don't read flags -- its only
    // consumer was the Jcc we just removed). Hoist pre-tail arm ops
    // if the arms are non-trivial (arith arms need their
    // computation to happen in entry so the CMOV can reference the
    // result). Append the new op + a single JMP -> mergeBlk. Arm
    // blocks become dead (no predecessor).
    ein.pop_back();   // Jmp
    ein.pop_back();   // Jcc
    if (klass != CmpKlass::Gpr) ein.pop_back();   // dead UCOMISD/UCOMISS
    ein.push_back(op);
    Instruction newJmp{Op::X86_JMP};
    newJmp.setTargetBlock(mergeBlk->irBlock);
    ein.push_back(newJmp);
    // Clear arm IR ; the caller's am.invalidate + Reachability refresh
    // walks IR-branch targets to prune the now-orphan blocks. Per
    // cfg.h L172-177, editing `reachable` directly is meaningless.
    thenBlk->irBlock->instructions.clear();
    elseBlk->irBlock->instructions.clear();
    return true;
}

[[maybe_unused]] static size_t ifConvertDiamonds(CFG& cfg) {
    size_t converted = 0;
    std::vector<CFGBlock*> candidates;
    candidates.reserve(cfg.blocks.size());
    for (auto& blk : cfg.blocks) candidates.push_back(blk.get());
    for (CFGBlock* blk : candidates) {
        if (tryIfConvertDiamond(cfg, *blk)) ++converted;
    }
    return converted;
}

// ============================================================================
// SSA-form if-conversion : runs BEFORE SpillColor so
// the coloring sees the hoisted arm interference. Same shape as the post-
// PhiDestruct variant above but works on strict SSA IR :
//
//   entry : ... ; [cmp] ; Jcc -> else ; Jmp -> then
//   then  : <pure arith / mov ops> ; JMP -> merge
//   else  : <pure arith / mov ops> ; JMP -> merge
//   merge : PHI v_out = phi(v_then_result, v_else_result) ; ... use v_out ...
//
// Rewrite : hoist both arms' pre-JMP ops into entry, replace the phi with
// a plain assignment (whose value the emitted CMOV/MAX/MIN in entry
// computes), delete the arm blocks. Because we run pre-color, SpillColor
// sees v_then_result and v_else_result BOTH live at the CMOV point and
// assigns distinct physregs -- no clobber.
// ============================================================================

// The single instruction defining `v` anywhere in the SSA function, or nullptr (a
// phi input from outside, a parameter), by a scan of the function: the PHORM_VERIFY
// oracle for ssaDefInstr.
static const Instruction* ssaDefInstrByScan(const CFG& cfg, VReg v) {
    for (const auto& bp : cfg.blocks) {
        if (!bp->reachable || !bp->irBlock) continue;
        for (const Instruction& in : bp->irBlock->instructions)
            if (InstrAccess::getDef(in) == v) return &in;
    }
    return nullptr;
}

// The same, from the blocks `mentions` names: if-conversion asks it per candidate, and
// a function scan per question made the sweep candidates x function.
static const Instruction* ssaDefInstr(const CFG& cfg, const MentionIndex& mentions, VReg v) {
    const std::vector<MentionIndex::Def> all = mentions.defs(v);
    const Instruction* d = all.empty() ? nullptr : all.front().in;
    if (phorm_verify::enabled()) {
        CFG_PASS_TIME("Verify::IfConvDefScan");
        if (d != ssaDefInstrByScan(cfg, v))
            throw std::logic_error("if-conversion: the indexed def of v" + std::to_string(v.num()) +
                                   " disagrees with a scan of the function");
    }
    return d;
}

// Each loop's canonical IV, for compareIsLoopIvTest, recognized once per loop over a sweep:
// a conversion rewrites diamonds, never a header phi or its step. The def facts the
// recognizer reads come from the sweep's mention index, which every edit notes, NOT from
// a ConstDefIndex built once per sweep: an earlier conversion NOPs merge phis, and
// analyzeAffineIV checks the facts against a scan (defFactsOf threw on bitset.subtract's
// v116). A ConstDefIndex built for each loop was right and made the sweep loops x function.
struct IfConvIvCache {
    FlatMap<LoopInfo*, std::optional<AffineIV>> byLoop;
};

// Does `cmp` test the enclosing loop's own induction variable against a loop-invariant
// value? Then its outcome changes at most once per run of the loop and the branch
// predicts (gcc's PRED_LOOP_IV_COMPARE): a select only adds the untaken arm's work and the
// cmov's latency. sha1's round selection `i < 60`, converted once the pressure gate stopped
// counting transit values, cost it 10%.
static bool compareIsLoopIvTest(CFG& cfg, CFGBlock& entry, const Instruction& cmp,
                                IfConvIvCache& ivs, const MentionIndex& mentions) {
    LoopInfo* L = entry.loop;
    if (!L) return false;
    auto it = ivs.byLoop.find(L);
    if (it == ivs.byLoop.end()) {
        const ConstDefIndex constDefs(mentions);
        AffineIV iv;
        std::optional<AffineIV> got;
        if (analyzeAffineIV(cfg, L, iv, constDefs)) got = iv;
        it = ivs.byLoop.emplace(L, got).first;
    }
    if (!it->second) return false;
    const AffineIV& iv = *it->second;
    auto isIv = [&](VReg v) { return v != NO_REG && (v == iv.ivPhiResult || v == iv.ivStepped); };
    // INVARIANT, not "defined outside the loop": a constant materialized in the loop
    // (`mov v42, 0`) is the most invariant operand there is. triangular_nest's inner-loop
    // guard is `cmp 0, i` -- the constant cannot fold into CMP_RI from the left -- and
    // reading the in-loop `mov` as variant converted a branch false only at i == 0 into a
    // cmov on the accumulator's chain (+25%, ifconv-before-unroll).
    auto invariantInLoop = [&](VReg v) {
        for (CFGBlock* b : L->blocks) {
            if (!b || !b->irBlock) continue;
            for (const Instruction& in : b->irBlock->instructions)
                if (InstrAccess::getDef(in) == v && in.op != Op::MOV_RI) return false;
        }
        return true;
    };
    if (cmp.op == Op::CMP_RI) return isIv(cmp.rs1);
    if (cmp.op == Op::CMP_RR)
        return (isIv(cmp.rs1) && invariantInLoop(cmp.rs2)) ||
               (isIv(cmp.rs2) && invariantInLoop(cmp.rs1));
    return false;
}

// Through copies: an arm usually hands the phi `mov v140, v139` of `mov v139, 2`, and
// stopping at the copy let state_machine's state-and-count merges convert (+5%).
static const Instruction* constDefThroughCopies(const CFG& cfg, const MentionIndex& mentions, VReg v) {
    for (const Instruction* d = ssaDefInstr(cfg, mentions, v); d;
         d = ssaDefInstr(cfg, mentions, v)) {
        if (d->op == Op::MOV_RI) return d;
        v = InstrAccess::virtualCopySource(*d);
        if (v == NO_REG) return nullptr;
    }
    return nullptr;
}

static bool isConstThroughCopies(const CFG& cfg, const MentionIndex& mentions, VReg v) {
    return constDefThroughCopies(cfg, mentions, v) != nullptr;
}

// Follow the value through phis and copies; any compare reading it is a branch
// decision (a compare's only product is flags). Only the blocks naming a value
// can read it, and the answer -- is there such a compare at all -- does not
// depend on the order they are visited in.
static bool valueDecidesBranch(const MentionIndex& mentions, VReg out) {
    std::vector<VReg> work{out};
    VRegSet seen{out};
    VRegList uses;
    while (!work.empty()) {
        const VReg v = work.back(); work.pop_back();
        for (CFGBlock* bp : mentions.blocksOf(v)) {
            if (!bp->reachable || !bp->irBlock) continue;
            for (const Instruction& in : bp->irBlock->instructions) {
                uses.clear();
                InstrAccess::getUses(in, uses);
                if (std::find(uses.begin(), uses.end(), v) == uses.end()) continue;
                if (InstrAccess::isCompareOnly(in.op)) return true;
                if (in.op == OpRegistry::PHI || InstrAccess::copySource(in) != NO_REG) {
                    const VReg d = InstrAccess::getDef(in);
                    if (d != NO_REG && seen.insert(d).second) work.push_back(d);
                }
            }
        }
    }
    return false;
}

// Is `out` a choice between two CONSTANTS whose value only goes on to decide a
// branch? Then the select is a state, not data: jump threading resolves a phi of
// constants feeding a compare at no cost, where a CMOV materializes the state and
// dispatches on it again -- serially, since it is usually loop-carried. LLVM makes
// the same call from both ends: JumpThreading threads such phis, and SelectOptimize
// turns a select on a loop-carried chain back into a branch. Measured on
// branch_shapes' `state_machine`: converting `next = c < 64 ? 1 : 2` undid its
// threaded per-state code and cost it 18%.
static bool selectOfConstantsDecidesBranch(const CFG& cfg, const MentionIndex& mentions,
                                           VReg out, VReg a, VReg b) {
    return isConstThroughCopies(cfg, mentions, a) && isConstThroughCopies(cfg, mentions, b) &&
           valueDecidesBranch(mentions, out);
}

// Does select `out` (of thenVal / elseVal) chain one load to the next in its loop: a
// selected value loaded in the loop, and `out` reaching another load's address there,
// through copies, address arithmetic and the loop's phis? The lazy DFA's step,
// `if (next != state) { state = next; row = next; }` before `trans[row + class]`. As a
// cmov every load's address waits on the last load; as a branch, predicted (a DFA
// mostly self-loops), the next load issues at once and the loads overlap. LLVM's
// X86CmovConversion turns such a loop cmov, fed by a load and on the loop's critical
// path, back into a branch. Not a select whose CONDITION alone reads memory: binary
// search's `lo = a[mid] < x ? mid + 1 : lo` keeps its cmov, an unpredictable branch.
// Measured: regex's _dfa_inner unrolled 4x, 1.0 -> 2.1 ms on a 500-word dictionary.
static bool selectChainsLoads(const CFG& cfg, const MentionIndex& mentions, const CFGBlock& entry,
                              VReg out, VReg thenVal, VReg elseVal) {
    const LoopInfo* L = entry.loop;
    if (!L) return false;
    auto findDef = [&](VReg v) { return ssaDefInstr(cfg, mentions, v); };
    // A selected value loaded in the loop, through copies and zero-extensions (the
    // DFA's `row = size_t(next)` widens the u32 it loaded: a `mov` 8 bytes wide of a u4,
    // which writes the upper half zero, or a MOVX).
    bool fromLoad = false;
    for (VReg v : {thenVal, elseVal}) {
        for (int hops = 0; hops < 6 && v != NO_REG; ++hops) {
            v = InstrAccess::traceSsaCopyOrigin(*cfg.function, v, findDef);
            const Instruction* d = findDef(v);
            const bool widens = d && ((d->op == Op::MOVX_RR && !d->hasFlag(FLAG_SIGNED)) ||
                                      d->op == Op::MOV_RR || d->op == Op::COPY);
            if (!widens) break;
            v = d->rs1;
        }
        for (const MentionIndex::Def& d : mentions.defs(v))
            if (d.in && isMemLoad(d.in->op) && d.block && L->contains(d.block)) fromLoad = true;
    }
    if (!fromLoad) return false;
    // Forward from `out` over the loop's instructions, to a bounded depth.
    std::vector<VReg> frontier{out};
    VRegSet seen{out};
    for (int depth = 0; depth < 4 && !frontier.empty(); ++depth) {
        std::vector<VReg> next;
        for (CFGBlock* b : L->blocks) {
            if (!b || !b->irBlock) continue;
            for (const Instruction& in : b->irBlock->instructions) {
                VRegList uses;
                InstrAccess::getUses(in, uses);
                bool reads = false;
                for (VReg u : uses) if (seen.count(u)) reads = true;
                if (!reads) continue;
                if (isMemLoad(in.op) && (seen.count(memBaseReg(in)) || seen.count(memIndexReg(in))))
                    return true;
                const bool passes = in.op == OpRegistry::PHI || in.op == Op::COPY || in.op == Op::MOV_RR ||
                                    in.op == Op::MOVX_RR || in.op == Op::ADD_RR || in.op == Op::ADD_RI ||
                                    in.op == Op::LEA_R || in.op == Op::SHL_RI;
                const VReg d = InstrAccess::getDef(in);
                if (passes && d != NO_REG && seen.insert(d).second) next.push_back(d);
            }
        }
        frontier = std::move(next);
    }
    return false;
}

// `x == 0 ? 1 : x` -- umax(x, 1), the shape hash_nonzero spells -- as a cmov needs the
// 1 in a register. `cmp x, 1` sets CF exactly when x == 0, so `adc x, 0` adds it and
// needs no constant and no second live value (LLVM, X86ISelLowering
// combineAddOrSubToADCOrSBB: X + (Z == 0) --> adc X, 0, (cmp Z, 1)). Returns x when the
// select is that shape, else NO_REG. 64-bit only: a narrower compare says nothing about
// the bits above it, which the selected x carries and a narrow adc would zero.
static VReg umaxOneOperand(const CFG& cfg, const MentionIndex& mentions, const Instruction& cmp,
                           Op jcc, VReg thenVal, VReg elseVal) {
    VReg x = NO_REG;
    if (cmp.op == Op::CMP_RI && cmp.imm == 0) x = cmp.rs1;
    else if (cmp.op == Op::TEST_RR && cmp.rs1 == cmp.rs2) x = cmp.rs1;
    if (x == NO_REG || cmp.size != 8) return NO_REG;
    // The select is `jcc-condition ? elseVal : thenVal` (see the CMOV splice below).
    VReg onZero = NO_REG, onNonzero = NO_REG;
    if (jcc == Op::X86_JE)       { onZero = elseVal; onNonzero = thenVal; }
    else if (jcc == Op::X86_JNE) { onZero = thenVal; onNonzero = elseVal; }
    else return NO_REG;
    // An arm usually passes its value through a copy (`mov v19, x`), so compare origins.
    auto findDef = [&](VReg v) { return ssaDefInstr(cfg, mentions, v); };
    if (InstrAccess::traceSsaCopyOrigin(*cfg.function, onNonzero, findDef) !=
        InstrAccess::traceSsaCopyOrigin(*cfg.function, x, findDef)) return NO_REG;
    const Instruction* one =
        ssaDefInstr(cfg, mentions, InstrAccess::traceSsaCopyOrigin(*cfg.function, onZero, findDef));
    if (!one || one->op != Op::MOV_RI || one->imm != 1) return NO_REG;
    return x;
}

// `x < 0 ? -x : x` -- abs(x) -- as gcc (`neg; cmovs`) and LLVM (ISD::ABS -> NEG + CMOV)
// emit it: NEG sets SF from -x, so the select needs no compare -- -x negative means x was
// positive. INT_MIN maps to itself either way, as the branch did. True, with the select's
// x and -x values as the arms named them, when the diamond is that shape: a sign test of
// x (`cmp x, 0` or `test x, x`) whose negative side yields `neg x`.
struct AbsSelect { VReg x = NO_REG; VReg negX = NO_REG; uint8_t size = 0; };
static bool absSelect(const CFG& cfg, const MentionIndex& mentions, const Instruction& cmp,
                      Op jcc, VReg thenVal, VReg elseVal, AbsSelect& out) {
    VReg x = NO_REG;
    if (cmp.op == Op::CMP_RI && cmp.imm == 0) x = cmp.rs1;
    else if (cmp.op == Op::TEST_RR && cmp.rs1 == cmp.rs2) x = cmp.rs1;
    if (x == NO_REG) return false;
    // The select is `jcc-condition ? elseVal : thenVal`; which side the negation is on.
    bool negWhenTaken;
    switch (jcc) {
        case Op::X86_JL: case Op::X86_JLE: case Op::X86_JS:  negWhenTaken = true;  break;
        case Op::X86_JGE: case Op::X86_JG: case Op::X86_JNS: negWhenTaken = false; break;
        default: return false;
    }
    const VReg negArm = negWhenTaken ? elseVal : thenVal;
    const VReg xArm   = negWhenTaken ? thenVal : elseVal;
    auto findDef = [&](VReg v) { return ssaDefInstr(cfg, mentions, v); };
    auto origin = [&](VReg v) { return InstrAccess::traceSsaCopyOrigin(*cfg.function, v, findDef); };
    const VReg ox = origin(x);
    if (origin(xArm) != ox) return false;
    const Instruction* neg = ssaDefInstr(cfg, mentions, origin(negArm));
    if (!neg || neg->op != Op::NEG_R || neg->rs1 == NO_REG || origin(neg->rs1) != ox ||
        neg->operandBytes() != cmp.operandBytes())
        return false;
    out = {xArm, negArm, cmp.operandBytes()};
    return true;
}

// An FP compare a branch tests through a GPR, `test g, g`, because no flags carry its answer
// there: an FP `==` / `!=` (`vcmpsd m, a, b, pred ; movq g, m` -- no equality without the
// parity jump), or an order compare kept as a bool (`ucomisd a, b ; setcc g`). Either way the
// select is a blend on a mask set where g is nonzero: the vcmp's own (`mask`), or one a vcmp of
// a, b by the setcc's predicate computes.
struct IfConvFpTest {
    VReg mask = NO_REG;
    VReg a = NO_REG, b = NO_REG;
    AvxPred pred = AvxPred::FALSE_OQ;
    bool isDouble = false;
};
static bool ifConvFpTestOf(const CFG& cfg, const MentionIndex& mentions, const Instruction& cmp, IfConvFpTest& t) {
    const bool zeroTest = (cmp.op == Op::TEST_RR && cmp.rs1 == cmp.rs2) ||
                          (cmp.op == Op::CMP_RI && cmp.imm == 0);   // `test g, g` or `cmp g, 0`
    if (!zeroTest || cmp.rs1 == NO_REG) return false;
    // Through the GPR copies and extensions a bool takes on its way to the branch (`mov v54,
    // v53`; a struct's bool field promoted by SRA, `movzx` of its byte scalar): each keeps a
    // SETcc's 0 / 1, and the chain is only followed to one.
    const Instruction* g = ssaDefInstr(cfg, mentions, cmp.rs1);
    for (int k = 0; k < 8 && g && (g->op == Op::MOV_RR || g->op == Op::COPY || g->op == Op::MOVX_RR); ++k)
        g = ssaDefInstr(cfg, mentions, g->rs1);
    if (!g) return false;
    if (g->op == Op::MOVQ_RX || g->op == Op::VMOVQ_RX || g->op == Op::MOVD_RX || g->op == Op::VMOVD_RX) {
        const Instruction* vc = ssaDefInstr(cfg, mentions, g->rs1);
        if (!vc || (vc->op != Op::VCMPSD_RRRI && vc->op != Op::VCMPSS_RRRI)) return false;
        t.isDouble = vc->op == Op::VCMPSD_RRRI;
        // A float mask moved as 8 bytes reads the lane above it; a double's as 4, only half.
        if ((g->op == Op::MOVQ_RX || g->op == Op::VMOVQ_RX) != t.isDouble) return false;
        t.mask = g->rs1;
        return true;
    }
    // The setcc reads the flags of the UCOMIS just before it, in whichever block it is: a bool
    // two selects share is tested again below the first one's merge. It dominates the test,
    // so the compare's operands are available where the mask is computed.
    const Op jcc = jccForSetccOp(g->op);
    if (jcc == OpRegistry::NOP) return false;
    for (const auto& blk : cfg.blocks) {
        if (!blk->irBlock) continue;
        const auto& ins = blk->irBlock->instructions;
        for (size_t k = 1; k < ins.size(); ++k) {
            if (&ins[k] != g) continue;
            const Instruction& u = ins[k - 1];
            if (u.op != Op::UCOMISD_RR && u.op != Op::UCOMISS_RR) return false;
            if (!ucomisJccPredicate(jcc, t.pred)) return false;
            t.isDouble = u.op == Op::UCOMISD_RR;
            t.a = u.rs1;
            t.b = u.rs2;
            return true;
        }
    }
    return false;
}

// A diamond (or triangle) tryIfConvertSsaDiamond has decided to convert, and how: its blocks,
// the merge's phi slots, one select per leading phi, and the select's form.
struct IfConvDiamond {
    // One select per leading phi: its output and the value each arm brings it.
    struct PhiSelect {
        VReg out, thenVal, elseVal;
        bool oneConst;   // both arms bring the same integer constant: a copy, not a select
    };
    CmpKlass klass;
    Op cmovOp;
    CFGBlock* thenBlk;
    CFGBlock* elseBlk;
    CFGBlock* mergeBlk;
    size_t thenN, elseN, nPhis;
    bool multiPred;
    VReg phiOut;
    int thenSlot, elseSlot;
    std::vector<PhiSelect> sels;
    VReg umaxX;
    AbsSelect abs;
    bool isAbs;
    bool fpBlend;
    bool fpMin;      // the FP select is minsd(thenVal, elseVal) rather than maxsd
    AvxPred fpPred;
    // The vcmp's operands for a computed mask: the UCOMIS's, or a tested setcc's.
    VReg fpCmpA, fpCmpB;
    // A branch on a tested FP compare (ifConvFpTestOf): the Jcc is taken where the mask is set
    // (jne) or clear (je), and the mask is the vcmp's own when fpMaskGiven is not NO_REG.
    bool fpTested;
    bool jccWhereMaskSet;
    VReg fpMaskGiven;
    // A one-phi FP blend whose then / else value is +0.0: an AND with the mask (andpd), where
    // the blend costs 2 - 3 cycles on a loop-carried value (gcc's `cmpnltsd ; andpd` for
    // `if (d < t) d = 0`, DLASQ5's flush).
    bool fpThenZero;
    bool fpElseZero;
};

static bool applyIfConvDiamond(CFG& cfg, CFGBlock& entry, IfConvLiveness& L, VRegMinter& minter,
                               std::vector<PhiFixup>& fixups,
                               FlatSet<CFGBlock*>& rewrittenMerges, IfConvDiamond& d);

static bool tryIfConvertSsaDiamond(CFG& cfg, CFGBlock& entry, AnalysisManager& am,
                                   IfConvLiveness& L,
                                   const CfgOfMap& cfgOf,
                                   const MentionIndex& mentions,
                                   VRegMinter& minter, std::vector<PhiFixup>& fixups,
                                   FlatSet<CFGBlock*>& rewrittenMerges,
                                   IfConvSlot slot, IfConvIvCache& ivs) {
    if (!entry.reachable || !entry.irBlock) return false;
    auto& ein = entry.irBlock->instructions;
    if (ein.size() < 3) return false;
    Instruction& jmp = ein[ein.size() - 1];
    Instruction& jcc = ein[ein.size() - 2];
    Instruction& cmp = ein[ein.size() - 3];
    if (jmp.op != Op::X86_JMP) return false;
    if (!jcc.targetBlock() || !jmp.targetBlock()) return false;
    // Every refusal past the branch-shape match says why. They were all silent, so a
    // branch that stayed a branch was indistinguishable from one never considered.
    auto decline = [&](const char* why) {
        CFG_DEBUG_PRINT("IfConvertSsa", "  %s: keep branch -- %s (%s)\n",
                        blockId(&entry).c_str(), why, renderInstr(cmp).c_str());
        return false;
    };
    // An FP compare the branch tests through a GPR: an FP select on its mask (ifConvFpTestOf).
    IfConvFpTest fpTest;
    const bool fpTested = (jcc.op == Op::X86_JE || jcc.op == Op::X86_JNE) &&
                          ifConvFpTestOf(cfg, mentions, cmp, fpTest);
    CmpKlass klass = !fpTested       ? classifyIfConvCompare(cmp.op)
                   : fpTest.isDouble ? CmpKlass::FpDouble
                                     : CmpKlass::FpFloat;
    if (klass == CmpKlass::None) return decline("compare form not handled");
    Op cmovOp = OpRegistry::NOP;
    if (klass == CmpKlass::Gpr) {
        // Jcc's condition sends flow to the ELSE arm; the CMOV reads the same condition
        // to overwrite the false-path (then's) value with the true-path (else's).
        cmovOp = jccToCmovcc(jcc.op);
        if (cmovOp == OpRegistry::NOP) return decline("no cmov for this condition");
    }
    // By map, not by a scan of every block: that scan ran once per candidate, i.e.
    // blocks x blocks over the sweep.
    auto lookup = [&](BasicBlock* ir) { return cfgNode(ir, cfgOf); };
    CFGBlock* elseBlk = lookup(jcc.targetBlock());
    CFGBlock* thenBlk = lookup(jmp.targetBlock());
    if (!elseBlk || !thenBlk || elseBlk == thenBlk) return decline("targets not two distinct blocks");

    // TWO shapes qualify.
    //
    // DIAMOND -- `x = c ? a : b`: both targets are single-pred/single-succ arms that
    // meet at a common merge.
    //
    // TRIANGLE -- `if (c) { x = ...; }`: only ONE target is an arm; the other target IS
    // the merge. This is the far more common source shape. In a triangle the false-edge
    // target is the merge, so it has TWO predecessors (entry and the arm), and a
    // single-predecessor test would reject it.
    //
    // The empty arm is represented by a null block with zero ops to hoist; its phi input
    // is the value that already reaches the merge from ENTRY, so there is nothing to
    // compute for it -- exactly the `cmov` shape.
    auto isArmOf = [&](CFGBlock* arm, CFGBlock* merge) {
        return arm && merge && arm->predecessors.size() == 1
            && arm->predecessors[0] == &entry
            && arm->successors.size() == 1 && arm->successors[0] == merge;
    };

    CFGBlock* mergeBlk = nullptr;
    if (isArmOf(thenBlk, elseBlk) ? false
        : (thenBlk->predecessors.size() == 1 && thenBlk->predecessors[0] == &entry
           && elseBlk->predecessors.size() == 1 && elseBlk->predecessors[0] == &entry
           && thenBlk->successors.size() == 1 && elseBlk->successors.size() == 1
           && thenBlk->successors[0] == elseBlk->successors[0])) {
        mergeBlk = thenBlk->successors[0];              // diamond
    } else if (kIfConvTriangle && isArmOf(thenBlk, elseBlk)) {
        mergeBlk = elseBlk; elseBlk = nullptr;          // triangle, arm on the JMP side
    } else if (kIfConvTriangle && isArmOf(elseBlk, thenBlk)) {
        mergeBlk = thenBlk; thenBlk = nullptr;          // triangle, arm on the Jcc side
    } else {
        return decline("not a diamond or a triangle");
    }
    static const bool keepIvBranch = kIfConvKeepIvBranch.asBool();
    if (keepIvBranch && compareIsLoopIvTest(cfg, entry, cmp, ivs, mentions))
        return decline("branch on the loop's own IV against an invariant (predictable)");
    size_t thenN = 0, elseN = 0;
    if (thenBlk && !ssaArmIsHoistable(cfg, *thenBlk, thenN)) return decline("jmp-side arm not hoistable");
    if (elseBlk && !ssaArmIsHoistable(cfg, *elseBlk, elseN)) return decline("jcc-side arm not hoistable");
    // Merge must START with a PHI whose 2 inputs correspond to the
    // two arms' final result vregs, ordered per mergeBlk->predecessors.
    // Several phis (binary_search's `lo` and `hi`) each become a select.
    if (const char* why = ssaMergeSelectRefusal(*mergeBlk)) return decline(why);
    Instruction& phi = mergeBlk->irBlock->instructions.front();
    const size_t nPhis = ssaLeadingPhiCount(*mergeBlk);
    // A merge with OTHER predecessors keeps its phi: only the two arm inputs fold into one
    // select reaching it from `entry`, the rest stay as they are (LLVM SimplifyCFG,
    // SpeculativelyExecuteBB). heapsort's `if (child + 1 < n && a[child + 1] > a[child])
    // ++child;` is the shape -- the && adds a third edge into the merge, and declining it
    // kept a coin-flip branch where msvc emits a cmov.
    static const bool multiPredMerge = kIfConvMultiPredMerge.asBool();
    const bool multiPred = mergeBlk->predecessors.size() != 2;
    if (phi.callArgs.size() != mergeBlk->predecessors.size()) return decline("phi inputs do not match the predecessors");
    if (multiPred && !multiPredMerge) return decline("merge has other predecessors");
    // A merge already rewritten this sweep has a pending fixup naming its old predecessors.
    if (multiPred && rewrittenMerges.count(mergeBlk)) return decline("merge already rewritten this sweep");
    VReg phiOut = phi.rd;
    // Find which predecessor slot is `then` vs `else` so we index
    // callArgs correctly. In SSA, callArgs[i] is the value from
    // predecessors[i].
    // For a TRIANGLE the empty arm's incoming value arrives straight from `entry`, so its
    // phi slot is the entry predecessor rather than an arm block.
    CFGBlock* thenPred = thenBlk ? thenBlk : &entry;
    CFGBlock* elsePred = elseBlk ? elseBlk : &entry;
    if (thenPred == elsePred) return decline("both arms empty");
    int thenSlot = -1, elseSlot = -1;
    for (int i = 0; i < static_cast<int>(mergeBlk->predecessors.size()); ++i) {
        if (mergeBlk->predecessors[i] == thenPred) {
            if (thenSlot >= 0) return decline("an arm reaches the merge twice");
            thenSlot = i;
        } else if (mergeBlk->predecessors[i] == elsePred) {
            if (elseSlot >= 0) return decline("an arm reaches the merge twice");
            elseSlot = i;
        }
    }
    if (thenSlot < 0 || elseSlot < 0) return decline("phi slots do not match the arms");
    using PhiSelect = IfConvDiamond::PhiSelect;
    std::vector<PhiSelect> sels;
    for (size_t p = 0; p < nPhis; ++p) {
        const Instruction& ph = mergeBlk->irBlock->instructions[p];
        if (ph.callArgs.size() != mergeBlk->predecessors.size())
            return decline("phi inputs do not match the predecessors");
        const VReg t = ph.callArgs[thenSlot];
        const VReg e = ph.callArgs[elseSlot];
        if (t == NO_REG || e == NO_REG) return decline("phi input missing");
        // A CMOVcc selects GPRs, and the FP forms blend vectors: none selects a k register.
        if (InstrAccess::isMaskVirtual(ph.rd, cfg.function) ||
            InstrAccess::isMaskVirtual(t, cfg.function) || InstrAccess::isMaskVirtual(e, cfg.function))
            return decline("selects a mask value");
        sels.push_back({ph.rd, t, e, false});
    }
    // An FP compare selecting integers is a CMOVcc on the compare's own flags, the ones the
    // branch read: one Jcc, so an unordered compare takes the arm it took (LLVM's select of an
    // fcmp). The compare is re-emitted after the hoisted arms as an integer one is.
    static const bool fpInt = kIfConvFpInt.asBool();
    if (fpInt && klass != CmpKlass::Gpr &&
        std::none_of(sels.begin(), sels.end(), [&](const IfConvDiamond::PhiSelect& s) {
            return InstrAccess::isXmmVirtual(s.out, cfg.function) || InstrAccess::isXmmVirtual(s.thenVal, cfg.function) ||
                   InstrAccess::isXmmVirtual(s.elseVal, cfg.function);
        })) {
        cmovOp = jccToCmovcc(jcc.op);
        if (cmovOp == OpRegistry::NOP) return decline("no cmov for this condition");
        klass = CmpKlass::Gpr;
    }
    const bool intCompare = isFlagSettingCompare(cmp.op);
    VReg thenVal = sels.front().thenVal;
    VReg elseVal = sels.front().elseVal;
    // klass was read off the COMPARE op, but a CMOVcc selects GPR values only.
    // An integer compare can gate an FP-valued phi -- `if (neg) d/=m else d*=m`
    // compiles to `cmp neg,0` over a phi of two doubles. Emitting a GPR CMOVcc
    // there treats the XMM-resident phi as integer, dropping the then-arm value
    // (json "5e-1" parsed to 50; a double written in both arms of an if/else
    // returned the wrong arm). At this SSA stage xmmVirtuals is authoritative
    // for phi class -- ssa_construct's inheritClass propagates it to the fresh
    // phi vreg -- so bail when the selected value is FP and leave the branch. A
    // branchless form measured slower than the branch, on sorted and shuffled inputs
    // alike: tan f32's quadrant pick as a cmov-built mask and a blend, +8% / +22% (fast /
    // exact), its bits through a GPR cmov +9% / +20%.
    // (The FP MAX/MIN path is reached only via a UCOMISD/UCOMISS compare, so it is unaffected.)
    VReg umaxX = NO_REG;
    AbsSelect abs;
    bool isAbs = false;
    if (klass == CmpKlass::Gpr) {
        Function* fn = cfg.function;
        for (const PhiSelect& s : sels)
            if (InstrAccess::isXmmVirtual(s.out, fn) ||
                InstrAccess::isXmmVirtual(s.thenVal, fn) ||
                InstrAccess::isXmmVirtual(s.elseVal, fn))
                return decline("integer compare selects an FP value");
        // The adc and abs forms replace THE select; with several phis there is no one to replace.
        // Both read an integer compare's operands.
        if (nPhis == 1 && intCompare) {
            static const bool umaxOneAdc = kIfConvUmaxOneAdc.asBool();
            if (umaxOneAdc) umaxX = umaxOneOperand(cfg, mentions, cmp, jcc.op, thenVal, elseVal);
            static const bool absNeg = kIfConvAbsNeg.asBool();
            if (absNeg && umaxX == NO_REG)
                isAbs = absSelect(cfg, mentions, cmp, jcc.op, thenVal, elseVal, abs);
        }
    }
    // The adc form REPLACES a cmov this pass would emit; it does not decide branch vs
    // branchless, so it passes the same gate. Exempting it (it needs no +1) converted the
    // branches the gate keeps, and a predicted branch keeps the fixup off a lookup's
    // hash -> mask -> load chain: umap/lookup +5.2% measured.
    // PRESSURE GATE, over the diamond's blocks, in the selects' register class: `extra`
    // values more live there than the branch held. Decline when that does not fit -- a
    // conversion that spills is a loss no matter how the branch behaves.
    auto diamondFits = [&](int extra, bool xmm) {
        std::vector<CFGBlock*> region{&entry};
        if (thenBlk) region.push_back(thenBlk);
        if (elseBlk) region.push_back(elseBlk);
        region.push_back(mergeBlk);
        CFG_PASS_TIME("IfConv::Pressure");
        return ifConvFitsPressure(cfg, am, region, L, slot, extra, xmm);
    };
    if (klass == CmpKlass::Gpr) {
        // Each CMOV holds its thenVal and elseVal live together where the branch held one: +1
        // GPR per select (see ifConvGprBudget). Two constants hold none where no CMOV stays:
        // the same one twice is a copy, and 1 and 0 are the compare's bit (SelectSetcc).
        int held = 0;
        for (PhiSelect& s : sels) {
            const Instruction* t = constDefThroughCopies(cfg, mentions, s.thenVal);
            const Instruction* e = constDefThroughCopies(cfg, mentions, s.elseVal);
            // A loop counter's 0, made in each arm: a select of the two would hide the start
            // from every pass that asks for a constant one.
            s.oneConst = t && e && t->imm == e->imm && t->operandBytes() == e->operandBytes();
            const bool bit = t && e && ((t->imm == 1 && e->imm == 0) || (t->imm == 0 && e->imm == 1));
            if (!s.oneConst && !bit) ++held;
        }
        if (held > 0 && !diamondFits(held, /*xmm=*/false)) return decline("no register headroom");
        static const bool keepStateBranches = kIfConvKeepStateBranch.asBool();
        if (keepStateBranches)
            for (const PhiSelect& s : sels)
                if (selectOfConstantsDecidesBranch(cfg, mentions, s.out, s.thenVal, s.elseVal))
                    return decline("select of constants only decides a branch (a state)");
        static const bool keepLoadChain = kIfConvKeepLoadChain.asBool();
        if (keepLoadChain)
            for (const PhiSelect& s : sels)
                if (selectChainsLoads(cfg, mentions, entry, s.out, s.thenVal, s.elseVal))
                    return decline("loop select of a loaded value that addresses a load (a load chain)");
    }
    // A divide or a square root in an arm stays behind its branch (LLVM's SimplifyCFG prices
    // fdiv as too expensive to speculate the same way): selecting it runs a long unpipelined op
    // on every pass where a predicted branch skips it, and a loop the vectorizer widens can
    // branch over the arm when no lane takes it. sinh's `ax < 1 ? .. / (t + 1) : .. / (t + 1)`
    // converted ahead of the jump threading cost +24%.
    static const bool keepDivArm = kIfConvKeepDivArm.asBool();
    if (keepDivArm)
        for (const CFGBlock* arm : {thenBlk, elseBlk}) {
            if (!arm) continue;
            for (const Instruction& in : arm->irBlock->instructions)
                if (InstrAccess::isScalarFpDivOrSqrt(in.op))
                    return decline("an arm divides or takes a square root");
        }
    // FP: a MAXSD/MAXSS or MINSD/MINSS when the diamond is exactly that select, else a
    // compare MASK and one blend per phi. The select is `jcc-condition ? elseVal : thenVal`
    // over `ucomis a, b`. `jbe ? b : a` IS maxsd(a, b) -- `a > b ? a : b`, b when unordered
    // or equal, signed zeros included -- and `jbe ? a : b` IS minsd(b, a) -- `b < a ? b : a`,
    // a when unordered or equal (`x > c ? c : x`, a clamp from above). The `jae` shape is NOT
    // minsd: unordered leaves the jae untaken (a), where minsd yields b; it goes through the
    // blend, which keeps the branch's exact answer. Arms were only ever matched register for
    // register; an arm usually hands the phi a COPY (`m = x[i]` after LoadCSE is
    // `mov m', x`), so match origins.
    bool fpBlend = false;
    bool fpMin = false;
    bool fpThenZero = false;
    bool fpElseZero = false;
    AvxPred fpPred = AvxPred::FALSE_OQ;
    if (klass != CmpKlass::Gpr) {
        Function* fn = cfg.function;
        for (const PhiSelect& s : sels)
            if (!InstrAccess::isXmmVirtual(s.out, fn) ||
                !InstrAccess::isXmmVirtual(s.thenVal, fn) ||
                !InstrAccess::isXmmVirtual(s.elseVal, fn))
                return decline("FP compare selects an integer value");
        auto findDef = [&](VReg v) { return ssaDefInstr(cfg, mentions, v); };
        auto origin = [&](VReg v) { return InstrAccess::traceSsaFpOrigin(*fn, v, findDef); };
        // One value: one origin, or the same constant twice. Before CSE (the slot ahead of the
        // jump threading) `x > 22 ? 22 : x` compares one materialized 22 and selects another,
        // `mov v, imm ; movq x, v` each, and a clamp came out a compare and a blend.
        auto constBits = [&](VReg o, int64_t& bits) {
            const Instruction* mv = findDef(o);
            if (!mv || (mv->op != Op::MOVQ_XR && mv->op != Op::MOVD_XR)) return false;
            const Instruction* ri = findDef(mv->rs1);
            if (!ri || ri->op != Op::MOV_RI) return false;
            bits = ri->imm;
            return true;
        };
        auto same = [&](VReg a, VReg b) {
            const VReg oa = origin(a), ob = origin(b);
            if (oa == ob) return true;
            int64_t ka = 0, kb = 0;
            return constBits(oa, ka) && constBits(ob, kb) && ka == kb;
        };
        // A tested compare is no UCOMIS at the branch: no max / min form, a blend on its mask.
        const bool jbe1 = !fpTested && nPhis == 1 && jcc.op == Op::X86_JBE;
        const bool isMax = jbe1 && same(thenVal, cmp.rs1) && same(elseVal, cmp.rs2);
        fpMin = jbe1 && same(thenVal, cmp.rs2) && same(elseVal, cmp.rs1);
        // The max / min reads the compare's own operands: the compare is deleted with the
        // branch, and an arm's copy of one (its own 22, equal only by value) in their place
        // would leave them read by nothing -- what is live into the entry would shrink.
        if (isMax) {
            sels.front().thenVal = cmp.rs1;
            sels.front().elseVal = cmp.rs2;
        } else if (fpMin) {
            sels.front().thenVal = cmp.rs2;
            sels.front().elseVal = cmp.rs1;
        }
        if (!isMax && !fpMin) {
            static const bool fpBlendOn = kIfConvFpBlend.asBool();
            if (!fpBlendOn) return decline("FP select is not a max (ifconv-fp-blend off)");
            if (fpTested) fpPred = fpTest.pred;
            else if (!ucomisJccPredicate(jcc.op, fpPred))
                return decline("no FP compare predicate for this condition");
            // A float compare's mask covers 32 bits; a double riding through VBLENDVPS
            // would select only its low half.
            if (klass == CmpKlass::FpFloat)
                for (const PhiSelect& s : sels)
                    if (fn->typeOf(s.out).bytes != 4) return decline("a float compare selects a double");
            fpBlend = true;
            if (nPhis == 1) {
                int64_t bits = 1;
                fpThenZero = constBits(origin(sels.front().thenVal), bits) && bits == 0;
                bits = 1;
                fpElseZero = !fpThenZero && constBits(origin(sels.front().elseVal), bits) && bits == 0;
            }
        }
        // Each select holds both inputs live where the branch held one -- except one whose two
        // inputs ARE the compare's operands (a max, `a > b ? a : b`): the compare already holds
        // both live, so it adds nothing. The mask is one more. Charged +1 regardless, a
        // reduction tree's maxes after a loop (16 lanes live, budget 16) all stayed branches.
        const VReg cmpA = origin(cmp.rs1), cmpB = origin(cmp.rs2);
        int extra = fpBlend ? 1 : 0;
        for (const PhiSelect& s : sels) {
            const VReg t = origin(s.thenVal), e = origin(s.elseVal);
            const bool held = (t == cmpA || t == cmpB) && (e == cmpA || e == cmpB);
            if (!held) ++extra;
        }
        // Adding nothing, it cannot make the pressure worse, so it is not gated: the
        // before-unroll slot otherwise refuses even where the function is over budget already.
        if (extra > 0 && !diamondFits(extra, /*xmm=*/true))
            return decline("no xmm register headroom");
    }
    IfConvDiamond d{klass, cmovOp, thenBlk, elseBlk, mergeBlk, thenN, elseN, nPhis, multiPred,
                    phiOut, thenSlot, elseSlot, std::move(sels), umaxX, abs, isAbs, fpBlend,
                    fpMin, fpPred, fpTested ? fpTest.a : cmp.rs1, fpTested ? fpTest.b : cmp.rs2,
                    // A tested compare's arms trade places for the blend's mask; a CMOV reads the
                    // branch's own condition, so an integer select keeps them.
                    fpTested && klass != CmpKlass::Gpr, jcc.op == Op::X86_JNE, fpTest.mask, fpThenZero, fpElseZero};
    return applyIfConvDiamond(cfg, entry, L, minter, fixups, rewrittenMerges, d);
}

// The conversion tryIfConvertSsaDiamond decided: the select emitted in `entry` with the arms
// hoisted above it, the merge's phis replaced (or, at a multi-predecessor merge, kept and
// fed the select), and the sweep's block liveness kept exact.
static bool applyIfConvDiamond(CFG& cfg, CFGBlock& entry, IfConvLiveness& L, VRegMinter& minter,
                               std::vector<PhiFixup>& fixups,
                               FlatSet<CFGBlock*>& rewrittenMerges, IfConvDiamond& d) {
    auto& [klass, cmovOp, thenBlk, elseBlk, mergeBlk, thenN, elseN, nPhis, multiPred, phiOut,
           thenSlot, elseSlot, sels, umaxX, abs, isAbs, fpBlend, fpMin, fpPred, fpCmpA, fpCmpB,
           fpTested, jccWhereMaskSet, fpMaskGiven, fpThenZero, fpElseZero] = d;
    // The blend takes its rs2 where the mask is set. A UCOMIS's mask is set where the Jcc is
    // taken; a tested compare's where `jne` is, and for `je` the arms trade places.
    if (fpTested && !jccWhereMaskSet) {
        for (IfConvDiamond::PhiSelect& s : sels) std::swap(s.thenVal, s.elseVal);
        std::swap(fpThenZero, fpElseZero);
    }
    // A blend with +0.0 where the mask is clear is the mask ANDed with the other value. With
    // +0.0 where it is set, a compare made here takes the negated predicate first; a given
    // mask cannot be negated, so that one stays a blend.
    const bool fpAndZero = fpBlend && (fpThenZero || (fpElseZero && fpMaskGiven == NO_REG));
    if (fpAndZero && fpElseZero) {
        fpPred = avxPredNegated(fpPred);
        std::swap(sels.front().thenVal, sels.front().elseVal);
    }
    auto& ein = entry.irBlock->instructions;
    Instruction& cmp = ein[ein.size() - 3];
    const Instruction cmpAsFound = cmp;   // for a diagnostic after the splice has moved `ein`
    Instruction& phi = mergeBlk->irBlock->instructions.front();
    VReg thenVal = sels.front().thenVal;
    VReg elseVal = sels.front().elseVal;
    // Determine the emit op.
    const bool isDouble = (klass == CmpKlass::FpDouble);
    Op emitOp = OpRegistry::NOP;
    if (klass == CmpKlass::Gpr)  emitOp = cmovOp;
    else if (fpBlend)            emitOp = isDouble ? Op::VBLENDVPD_RR : Op::VBLENDVPS_RR;
    else if (fpMin)              emitOp = isDouble ? Op::MINSD_RR : Op::MINSS_RR;
    else                         emitOp = isDouble ? Op::MAXSD_RR : Op::MAXSS_RR;
    // Where the select lands. A two-input merge loses its phi, so the select takes the
    // phi's name; a multi-input merge keeps the phi, which reads the select from `entry`.
    const VReg selOut = multiPred ? minter.mintLike(phiOut) : phiOut;
    Instruction op{emitOp};
    op.rd  = selOut;
    op.rs1 = thenVal;
    op.rs2 = elseVal;
    // The blend takes elseVal (rs2) where the mask is set, i.e. where the Jcc was taken.
    // FP selects go through the factories, which stamp the XMM class flags post-RA
    // passes read.
    const VReg fpMask = !fpBlend ? NO_REG : fpMaskGiven != NO_REG ? fpMaskGiven : minter.mintLike(fpCmpA);
    if (fpAndZero) {
        // ANDPD for both widths, as IRGen's fabs: bitwise, so the lane width does not matter, and
        // the vectorizers widen it lane-neutrally (vexScalarForm makes it VANDPD at lowering)
        op = Instr::sse_rr(Op::ANDPD_RR, selOut, fpMask, elseVal);
    } else if (fpBlend) {
        op = Instr::vblendv_rr(emitOp, selOut, thenVal, elseVal, fpMask, 16);
    } else if (klass != CmpKlass::Gpr) {
        op = Instr::sse_rr(emitOp, selOut, thenVal, elseVal);
    }
    // Splice : drop Jmp + Jcc, hoist both arms' pre-JMP ops, drop
    // compare for FP (dead once Jcc is gone -- MAX/MIN don't use flags),
    // append the emit op, then JMP -> merge.
    // Save CMP contents for int path -- we need to re-emit it AFTER
    // hoisted arith so its flags survive to the CMOV. Hoisted arith
    // (NEG_R / ADD_RR / etc.) sets ZF/SF/OF and would clobber the
    // original CMP's flags. For FP path, we just drop the UCOMISD
    // (MAXSD/MINSD don't read flags).
    Instruction savedCmp = cmp;
    if (umaxX != NO_REG) {
        // `cmp x, 1; phiOut = adc x, 0`. Nothing is hoisted: the phi's inputs are x (or
        // an arm's copy of it) and the 1 the adc does not need, so an arm op feeds
        // nothing that survives, and arm ops are pure (ssaArmIsHoistable).
        savedCmp.op  = Op::CMP_RI;
        savedCmp.rs1 = umaxX;
        savedCmp.rs2 = NO_REG;
        savedCmp.imm = 1;
        op = Instruction{Op::ADC_RI};
        op.rd   = selOut;
        op.rs1  = umaxX;
        op.imm  = 0;
        op.size = 8;
        thenN = 0;
        elseN = 0;
        CFG_DEBUG_PRINT("IfConvertSsa", "  %s: umax(v%d, 1) -> cmp 1 / adc 0\n",
                        blockId(&entry).c_str(), static_cast<int>(umaxX.num()));
    }
    // Taken BEFORE the splice so the update below can check it is preserved.
    const bool track = L.built && L.available;
    const BitVector entryInBefore = track ? L.kept.liveInOf(entry) : BitVector();
    ein.pop_back();   // Jmp
    ein.pop_back();   // Jcc
    ein.pop_back();   // CMP / UCOMISD (unconditional -- we replay CMP after hoist for int, or drop UCOMISD for FP)
    // Hoist ALL pre-JMP arm ops. In SSA form, nonJmp already excludes
    // the trailing JMP -- iterate i < N.
    // A triangle's missing arm has thenN/elseN == 0 and a null block: nothing to hoist,
    // its phi input is already live out of entry.
    for (size_t i = 0; i < thenN; ++i)
        ein.push_back(thenBlk->irBlock->instructions[i]);
    for (size_t i = 0; i < elseN; ++i)
        ein.push_back(elseBlk->irBlock->instructions[i]);
    // Int path : re-emit CMP AFTER hoisted arith so CMOV reads fresh
    // flags. FP path : UCOMISD stays gone (dead). Abs : a fresh NEG last, whose flags
    // the CMOVS reads; the arm's own NEG and its copies are left to DCE.
    if (isAbs) {
        Instruction neg = Instr::neg_r(minter.mintLike(abs.negX), abs.x);
        neg.size = abs.size;
        op = Instruction{Op::CMOVS_RR};
        op.rd  = selOut;
        op.rs1 = neg.rd;      // -x, kept unless SF says it is negative
        op.rs2 = abs.x;
        CFG_DEBUG_PRINT("IfConvertSsa", "  %s: abs(v%d) -> neg / cmovs\n",
                        blockId(&entry).c_str(), static_cast<int>(abs.x.num()));
        ein.push_back(neg);
    } else if (klass == CmpKlass::Gpr) {
        ein.push_back(savedCmp);
    } else if (fpBlend && fpMaskGiven != NO_REG) {
        CFG_DEBUG_PRINT("IfConvertSsa", "  %s: FP select on the tested mask v%d -> %zu blend(s)\n",
                        blockId(&entry).c_str(), static_cast<int>(fpMaskGiven.num()), sels.size());
    } else if (fpBlend) {
        // The compare's operands (the UCOMIS's) are defined above it; the arms only add.
        ein.push_back(Instr::vcmp_rrri(isDouble, fpMask, fpCmpA, fpCmpB, fpPred));
        CFG_DEBUG_PRINT("IfConvertSsa", "  %s: FP select -> vcmp pred 0x%02X + %zu blend(s)\n",
                        blockId(&entry).c_str(), static_cast<unsigned>(fpPred), sels.size());
    }
    const bool plainCmov = klass == CmpKlass::Gpr && !isAbs && umaxX == NO_REG;
    bool droppedConst = false;
    auto pushSelect = [&](const IfConvDiamond::PhiSelect& s, const Instruction& sel) {
        const bool copy = plainCmov && s.oneConst;
        droppedConst |= copy;
        ein.push_back(copy ? Instr::mov_rr(sel.rd, s.thenVal) : sel);
    };
    pushSelect(sels.front(), op);
    // The other phis' selects read the same flags (a CMOV writes none) or the same mask.
    for (size_t p = 1; p < sels.size(); ++p) {
        Instruction sel = op;
        sel.rd  = sels[p].out;
        sel.rs1 = sels[p].thenVal;
        sel.rs2 = sels[p].elseVal;
        pushSelect(sels[p], sel);
    }
    Instruction newJmp{Op::X86_JMP};
    newJmp.setTargetBlock(mergeBlk->irBlock);
    ein.push_back(newJmp);
    // Clear arm blocks (a triangle has only one).
    if (thenBlk) thenBlk->irBlock->instructions.clear();
    if (elseBlk) elseBlk->irBlock->instructions.clear();
    if (multiPred) {
        // The phi stays. After the sweep's rebuildEdges its predecessors are the untouched
        // ones plus `entry`, which brings the select; the emptied arms no longer reach it.
        PhiFixup f;
        f.origin = "ifconv-multi-pred-merge";
        f.block = mergeBlk->irBlock;
        f.idx = 0;
        f.labelAtRecord = mergeBlk->irBlock->label;
        f.sizeAtRecord = static_cast<int>(mergeBlk->irBlock->instructions.size());
        for (int i = 0; i < static_cast<int>(mergeBlk->predecessors.size()); ++i)
            if (i != thenSlot && i != elseSlot)
                f.edges.push_back({mergeBlk->predecessors[i]->irBlock, phi.callArgs[i]});
        f.edges.push_back({entry.irBlock, selOut});
        fixups.push_back(std::move(f));
        rewrittenMerges.insert(mergeBlk);
        // The merge's live-in now carries the other inputs' values and the select, so the
        // incremental update below does not describe it; rebuild at the next query.
        L.built = false;
        L.mutatedBeforeBuild = true;
        CFG_DEBUG_PRINT("IfConvertSsa", "  %s: converted into a %zu-predecessor merge %s (select v%d)\n",
                        blockId(&entry).c_str(), mergeBlk->predecessors.size(),
                        blockId(mergeBlk).c_str(), static_cast<int>(selOut.num()));
        return true;
    }
    // Nop the phis in merge : each output is now defined by its select in
    // entry. Post-rebuildEdges, merge has ONE predecessor (entry), so
    // a phi is illegal anyway -- convert to NOP so the block scan
    // stays consistent.
    for (size_t p = 0; p < nPhis; ++p) mergeBlk->irBlock->instructions[p] = Instr::nop();
    if (nPhis > 1)
        CFG_DEBUG_PRINT("IfConvertSsa", "  %s %s: %zu phis at %s -> %zu selects\n",
                        cfg.function ? cfg.function->name.c_str() : "?",
                        blockId(&entry).c_str(), nPhis, blockId(mergeBlk).c_str(), nPhis);

    // The abs form minted the NEG's value (the FP blend its mask), numbered past the sweep's liveness universe,
    // so an incremental update cannot describe it: rebuild at the next gate query, as the
    // multi-predecessor path does (PHORM_VERIFY local-pressure-mismatch, 8 vs 9).
    if (isAbs || fpBlend) {
        L.built = false;
        L.mutatedBeforeBuild = true;
    }
    // Keep the sweep's block liveness exact (see IfConvLiveness): the merge's live-in is
    // rescanned, and the entry and the emptied arms now pass straight to the merge.
    if (!L.built) {
        L.mutatedBeforeBuild = true;
    } else if (L.available) {
        CFG_PASS_TIME("IfConv::LivenessUpdate");
        const BitVector mergeIn = L.kept.liveInOf(*mergeBlk);
        if (thenBlk) L.kept.setLiveOut(*thenBlk, mergeIn);
        if (elseBlk) L.kept.setLiveOut(*elseBlk, mergeIn);
        L.kept.setLiveOut(entry, mergeIn);
        const BitVector entryInAfter = L.kept.liveInOf(entry);
        // The adc form drops the phi's use of the 1, so a 1 defined above the entry stops
        // being live into it: the sweep's live-outs above are now over-approximate, so
        // rebuild them at the next gate query. So does a max / min: it reads the compare's
        // operands, and an arm's value equal to one (a copy, or the same constant made
        // twice) that was defined above the entry is read no more, nor the second of two equal
        // constants (oneConst). Only a SHRINK is legal; growth still throws.
        const bool mayShrink = umaxX != NO_REG || droppedConst || (klass != CmpKlass::Gpr && !fpBlend);
        if (mayShrink && !(entryInAfter == entryInBefore) &&
            (entryInAfter & entryInBefore) == entryInAfter) {
            L.built = false;
            L.mutatedBeforeBuild = true;
            CFG_DEBUG_PRINT("IfConvertSsa", "  %s: adc / max / min form shrank the entry live-in; "
                            "liveness rebuilt at the next query\n", blockId(&entry).c_str());
        } else if (!(entryInAfter == entryInBefore)) {
            // Name the difference: which values a conversion made live, or stopped being.
            std::string diff;
            const size_t width = std::max(entryInBefore.size(), entryInAfter.size());
            for (size_t v = 0; v < width; ++v) {
                const bool b = v < entryInBefore.size() && entryInBefore.test(v);
                const bool a = v < entryInAfter.size() && entryInAfter.test(v);
                if (a != b) diff += (a ? " +v" : " -v") + std::to_string(v);
            }
            std::string what = std::string(opToString(emitOp)) + " of";
            for (const IfConvDiamond::PhiSelect& s : sels)
                what += " v" + std::to_string(s.out.num()) + " = (v" + std::to_string(s.thenVal.num()) + ", v" +
                        std::to_string(s.elseVal.num()) + ")";
            throw std::runtime_error(
                "if-conversion: live-in of " + blockId(&entry) + " changed in " +
                std::string(cfg.function ? cfg.function->name.c_str() : "?") +
                " --" + diff + " -- a conversion must preserve what is live into its entry (" + what +
                ", compare " + renderInstr(cmpAsFound) + ")");
        }
    }
    return true;
}

// The && / || arm: `c1 && c2 ? a : b` reaches `b`'s block D from both tests -- from P1 (c1
// false) and from P2 (c1 true, c2 false), P2's one predecessor being P1 -- so D has two
// predecessors and is no diamond's arm. D cloned onto P2's edge (fresh names, the merge's phis
// given the clone's values) makes P2 a diamond whose merge has one more predecessor, a shape
// the conversion takes, and P1 then a plain one. Only a hoistable one-block arm (its ops
// would be hoisted into the entry anyway) between two two-way blocks.
// An empty block (no phi, only `jmp X`) bypassed: each predecessor's edge into it goes to X
// directly. Only where X has no phi to re-key, and not from a predecessor that already reaches
// X (its two edges would be one). An || in a condition leaves one in front of its shared arm
// (`or.scjoin`), so the arm is reached through forwarders and no block has the two tests as
// predecessors.
static size_t bypassEmptyForwarders(CFG& cfg) {
    size_t bypassed = 0;
    for (auto& bp : cfg.blocks) {
        CFGBlock* e = bp.get();
        if (!e->reachable || !e->irBlock || e->successors.size() != 1) continue;
        const auto& ins = e->irBlock->instructions;
        if (ins.size() != 1 || ins[0].op != Op::X86_JMP) continue;
        CFGBlock* x = e->successors[0];
        if (x == e || ssaLeadingPhiCount(*x) != 0) continue;
        bool moved = false;
        for (CFGBlock* p : std::vector<CFGBlock*>(e->predecessors)) {
            if (std::find(p->successors.begin(), p->successors.end(), x) != p->successors.end()) continue;
            cfgRetargetEdges(*p->irBlock, e->irBlock, x->irBlock);
            moved = true;
        }
        if (moved) {
            cfg.rebuildEdges();
            ++bypassed;
        }
    }
    // A forwarder every predecessor now bypasses is unreachable, and its edge into X still
    // counts among X's predecessors: a loop latch reached that way kept a second predecessor,
    // could not fuse into its header, and the partial unroll declined the two-block body
    // (cpp_std small_array.traverse).
    if (bypassed) removeUnreachableSSA(cfg);
    return bypassed;
}

static size_t duplicateSharedArms(CFG& cfg) {
    size_t dups = bypassEmptyForwarders(cfg);
    VRegMinter minter(cfg);
    std::vector<CFGBlock*> blocks;
    for (auto& b : cfg.blocks) blocks.push_back(b.get());
    for (CFGBlock* d : blocks) {
        if (!d->reachable || !d->irBlock || d->predecessors.size() != 2 || d->successors.size() != 1) continue;
        if (ssaLeadingPhiCount(*d) != 0) continue;
        size_t n = 0;
        if (!ssaArmIsHoistable(cfg, *d, n)) continue;
        bool clonable = true;
        for (const Instruction& in : d->irBlock->instructions)
            if (isNonClonableOp(in.op)) clonable = false;
        if (!clonable) continue;
        CFGBlock* p1 = d->predecessors[0];
        CFGBlock* p2 = d->predecessors[1];
        if (p2->predecessors.size() != 1 || p2->predecessors[0] != p1) std::swap(p1, p2);
        if (p2->predecessors.size() != 1 || p2->predecessors[0] != p1) continue;
        if (p1->successors.size() != 2 || p2->successors.size() != 2) continue;
        CFGBlock* merge = d->successors[0];
        // The clone gives the merge a second way in, and only its phis are rewritten for it: a
        // value of the arm read anywhere else (below the merge, which the arm dominated when it
        // was the merge's one entry) would reach that reader on both paths with no phi to join
        // them -- strict SSA broken, an undefined value at register allocation (umap's
        // _um_find). So every reader of the arm's values is in the arm or a merge phi.
        VRegSet armDefs;
        for (const Instruction& in : d->irBlock->instructions) {
            const VReg v = InstrAccess::getDef(in);
            if (v != NO_REG) armDefs.insert(v);
        }
        bool readOutside = false;
        VRegList uses;
        for (auto& b : cfg.blocks) {
            if (readOutside) break;
            if (!b || b.get() == d || !b->irBlock) continue;
            for (const Instruction& in : b->irBlock->instructions) {
                if (in.op == OpRegistry::PHI && b.get() == merge) continue;
                uses.clear();
                InstrAccess::getUses(in, uses);
                if (in.op == OpRegistry::PHI)
                    for (VReg a : in.callArgs) uses.push_back(a);
                if (std::any_of(uses.begin(), uses.end(), [&](VReg u) { return armDefs.count(u) != 0; })) {
                    readOutside = true;
                    break;
                }
            }
        }
        if (readOutside) continue;
        std::vector<PhiArgsByPred> caps = cfgSnapshotPhisOf({merge});
        const NewCfgBlock copy = cfgMakeBlock(cfg, "arm.dup");
        VRegMap<VReg> names;
        for (const Instruction& in : d->irBlock->instructions) cfgMintDef(in, names, minter);
        for (const Instruction& in : d->irBlock->instructions)
            copy.ir->instructions.push_back(cfgCloneRemap(in, names));
        cfgRetargetEdges(*p2->irBlock, d->irBlock, copy.ir);
        for (PhiArgsByPred& c : caps) {
            auto it = c.in.find(d);
            if (it != c.in.end()) c.in[copy.cfgb] = cfgRemapReg(it->second, names);
        }
        cfg.rebuildEdges();
        cfgRealignPhis(caps, [](CFGBlock*) { return true; });
        CFG_DEBUG_PRINT("IfConvertSsa", "  %s: arm shared by %s and %s cloned as %s\n",
                        blockId(d).c_str(), blockId(p1).c_str(), blockId(p2).c_str(),
                        blockId(copy.cfgb).c_str());
        ++dups;
    }
    return dups;
}

static size_t ifConvertSsaDiamonds(CFG& cfg, AnalysisManager& am, IfConvSlot slot) {
    size_t converted = 0;
    // The pressure gate's transit discount reads each block's loop. A conversion empties
    // blocks but moves none between loops, so one analysis serves the whole sweep.
    am.getResult<LoopAnalysis>(cfg);
    std::vector<CFGBlock*> candidates;
    candidates.reserve(cfg.blocks.size());
    for (auto& blk : cfg.blocks) candidates.push_back(blk.get());
    // A conversion SPLICES both arms into the entry block, so the cached liveness no
    // longer describes it: the next candidate's pressure walk read regional rows sized
    // for the pre-splice block (valid memory, wrong answer). The candidates therefore
    // read IfConvLiveness, which every conversion keeps exact, instead of the cache --
    // rather than dropping and rebuilding the whole function's liveness per conversion.
    // The funnel still invalidates after the sweep for every later pass.
    IfConvLiveness live;
    // IR block -> its CFG block. Last wins, as the per-candidate scan this replaces
    // resolved it; a conversion empties arm blocks but neither adds nor removes any.
    const CfgOfMap cfgOf = buildCfgOf(cfg);
    VRegMinter minter(cfg);
    std::vector<PhiFixup> fixups;                  // multi-predecessor merges keep their phi
    FlatSet<CFGBlock*> rewrittenMerges;
    // Who defines and reads each value, for the candidates' def and use questions. A
    // conversion writes only its entry (the arms are cleared; a single-predecessor merge
    // phi is NOP'd, a multi-predecessor one is rewritten by the fixups after the sweep),
    // and the one value it may mint -- the select feeding a kept phi -- is defined in the
    // entry, so noting the entry keeps the index a superset.
    std::optional<MentionIndex> mentionsBuilt;
    { CFG_PASS_TIME("IfConv::Index"); mentionsBuilt.emplace(cfg); }
    MentionIndex& mentions = *mentionsBuilt;
    IfConvIvCache ivs;
    for (CFGBlock* blk : candidates) {
        if (!tryIfConvertSsaDiamond(cfg, *blk, am, live, cfgOf, mentions, minter, fixups,
                                    rewrittenMerges, slot, ivs))
            continue;
        mentions.noteBlock(blk);
        ifConvNoteConverted(live, blk);
        if (phorm_verify::enabled()) mentions.checkCovers(cfg, "if-conversion");
        ++converted;
    }
    if (converted) {
        am.invalidate<SsaLivenessAnalysis>();
        cfg.rebuildEdges();
        applyPhiFixups(fixups);
    }
    return converted;
}

// Diamonds converted from the inside out until a sweep converts nothing: a converted diamond
// leaves its entry ending `jmp merge`, the merge with that one predecessor, and spliced the
// diamond around it has one-block arms again (`c1 ? a : c2 ? b : c`); with `cloneShared`, an
// && / ||'s shared arm is cloned first. Each sweep that converts removes a branch, so it ends.
// `changed` is set by any edit (a clone alone included); returns the diamonds converted.
static size_t ifConvertToFixpoint(CFG& cfg, AnalysisManager& am, IfConvSlot slot, bool cloneShared,
                                  bool& changed) {
    size_t converted = 0;
    for (;;) {
        if (cloneShared && duplicateSharedArms(cfg) != 0) {
            changed = true;
            am.invalidate();
        }
        const size_t n = ifConvertSsaDiamonds(cfg, am, slot);
        if (n == 0) break;
        converted += n;
        changed = true;
        // To the end of each chain: one call merges a block once (a pair at a time), and a run
        // of converted lanes is a chain of them, which the last sweep, converting nothing,
        // left halved -- eight lanes as four blocks, where an SLP tree is one block's.
        while (mergeBlockIntoPredecessorSSA(cfg)) am.invalidate();
        am.invalidate();
    }
    return converted;
}

// foldFpLoadIntoSse: the FP mirror of foldLoadIntoAlu. Fuse a
// single-use MOVSD_RM load into a consuming scalar-double SSE op, producing the
// memory-source form `addsd xd, [base + index*scale + disp]` (ADDSD_RM_MEM..)
// instead of `MOVSD_RM xt, [mem]; addsd xd, xs1, xt`. This is the C-load fusion
// clang/msvc do in the matmul inner loop. The back-scan to the load (bailing on
// any intervening store / side-effect) makes a hoisted, non-adjacent load fuse
// just the same. Commutative ADD/MUL fold either source; SUB/DIV only the rs2
// subtrahend/divisor (the [mem] operand). Runs after foldAddressModes (so the
// load already carries its SIB index) and before register allocation.
// What a load-into-op fold asks (foldFpLoadIntoSse, foldVecLoadIntoVex): the def of a
// value read exactly once, and whether a load reaches the consumer at `idx` in the same
// block with no intervening memory write or side effect -- which is what lets a hoisted,
// non-adjacent load fuse just the same.
static Instruction* singleUseDef(const SsaDefUse& du, VReg v) {
    if (!x64::isVirtualReg(v) || du.uses(v) != 1) return nullptr;
    auto it = du.defOf.find(v);
    return it == du.defOf.end() ? nullptr : it->second;
}
static bool loadReachesUnclobbered(const InstrVec& instrs, size_t idx, const Instruction* ld) {
    for (size_t k = idx; k-- > 0; ) {
        if (&instrs[k] == ld) return true;
        if (InstrAccess::hasSideEffects(instrs[k].op)) return false;
    }
    return false;
}

// combineLoadReinterpret: an integer load whose only reader moves its bits into an XMM
// register -- `mov g, [m] ; movq x, g`, what `bit_cast<double>(table[i])` lowers to -- is
// a load of the FP value: `movsd x, [m]` (MOVD / MOVSS for 32 bits; LLVM's load +
// bitcast combine). The rewrite happens at the load's position, so nothing between the
// two can intervene. The load keeps its operand and its alias tag: the tag names the
// memory's declared type, not the register class the bits land in, so the access stays
// what strict aliasing already knows it as. Then foldFpLoadIntoSse can fuse it.
static size_t combineLoadReinterpret(CFG& cfg) {
    const SsaDefUse du = buildSsaDefUse(cfg, nullptr);
    size_t combined = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (Instruction& mv : blk->irBlock->instructions) {
            if (mv.op != Op::MOVQ_XR && mv.op != Op::MOVD_XR) continue;
            const bool wide = mv.op == Op::MOVQ_XR;
            Instruction* ld = singleUseDef(du, mv.rs1);
            if (!ld || ld->op != Op::MOV_RM || ld->operandBytes() != (wide ? 8 : 4)) continue;
            ld->op = wide ? Op::MOVSD_RM : Op::MOVSS_RM;
            ld->rd = mv.rd;
            mv = Instr::nop();
            ++combined;
        }
    }
    return combined;
}

static size_t foldFpLoadIntoSse(CFG& cfg) {
    const SsaDefUse du = buildSsaDefUse(cfg, nullptr);

    size_t folded = 0;
    forEachReachableInstr(cfg, [&](CFGBlock*, InstrVec& instrs, size_t idx) {
        Instruction& I = instrs[idx];
        if (!InstrAccess::isSseAluRegReg(I.op)) return;

        // Fuse the MOVS[D|S]_RM load feeding `loadReg`; `accReg` survives
        // as the XMM accumulator source. Returns true and rewrites I on
        // success. Load op selection tracks the RR op's precision via
        // InstrAccess::isSseAluRegRegSingle.
        const bool isSingle = InstrAccess::isSseAluRegRegSingle(I.op);
        const Op movRmOp    = isSingle ? Op::MOVSS_RM : Op::MOVSD_RM;
        auto tryFold = [&](VReg loadReg, VReg accReg) -> bool {
            // Copy interposition: the SSE op often reads a single-use pure
            // XMM copy of the load, not the load result directly -- a chain of
            // them where an inlined helper (bit_cast) sat between. See through
            // the chain and NOP it on fusion.
            std::vector<Instruction*> copies;
            Instruction* ld = singleUseDefThroughFpCopies(du, *cfg.function, loadReg, copies);
            if (!ld) return false;
            if (ld->op != movRmOp) return false;             // matching-precision load
            if (slotAddress(*ld)) return false;  // slot-form load — folded later
            // Load must precede I in this block with no intervening memory
            // write / side effect (handles the hoisted, non-adjacent C-load).
            if (!loadReachesUnclobbered(instrs, idx, ld)) return false;
            // Rewrite to the memory-source form, whose address slots differ
            // from the load's; setMemOperand places them for the new op.
            I.op    = InstrAccess::sseAluRegRegToRegMem(I.op);
            opshape::requireXmmRdRs1(I.op, "fold FP load into SSE ALU");
            I.rs1   = accReg;     // XMM accumulator source
            adoptLoadOperand(I, *ld);
            *ld = Instr::nop();
            for (Instruction* cp : copies) *cp = Instr::nop();
            return true;
        };

        if (tryFold(I.rs2, I.rs1)) { ++folded; return; }
        if (InstrAccess::isCommutativeSseAlu(I.op) && tryFold(I.rs1, I.rs2)) { ++folded; return; }
    });
    return folded;
}

// markFmaLoadOperands: a fused multiply-add takes its load only after allocation
// (FLAG_FMA_LOAD_*). Here, the last step before spilling and coloring, a single-use load
// feeding the addend or a multiplicand is marked and sunk to sit right before the FMA,
// where emit2AddrConvert folds it. It must be last: the flag claims the value dies at the
// FMA, and any earlier pass that merges or forwards the load (unrolling + CSE, LoadCSE,
// StoreToLoad) would make that claim false -- a shared value whose reload gets folded
// away. Sinks wait for the end of the block: an insert would move what `du` points into.
static size_t markFmaLoadOperands(CFG& cfg) {
    const SsaDefUse du = buildSsaDefUse(cfg, nullptr);
    size_t marked = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& instrs = blk->irBlock->instructions;
        std::vector<std::pair<size_t, Instruction>> sinks;
        for (size_t idx = 0; idx < instrs.size(); ++idx) {
            Instruction& I = instrs[idx];
            // The load each pseudo can take (fmaLoadForms): scalar MOVSD / MOVSS, or a packed
            // VMOVUPD / VMOVUPS at a width both its memory forms encode -- 256 bits (VEX), or
            // 512 where the forms have an EVEX cell (evexEncodable). Before the packed memory
            // forms gained EVEX cells this took 256 bits only, and every zmm FMA kept its load
            // in a register.
            FmaLoadForms forms;
            if (!fmaLoadForms(I.op, forms)) continue;
            const Op loadOp = forms.load;
            const bool packed = forms.packed;
            auto memFormAt = [&](Op op) {
                InstrCore c;
                c.op = op;
                c.size = I.size;
                return evexEncodable(c);
            };
            static const bool foldZmm = kFmaFoldZmm.asBool();
            if (packed && I.size != 32 &&
                !(I.size == 64 && foldZmm && memFormAt(forms.op213) && memFormAt(forms.op231)))
                continue;
            if (I.hasFlag(FLAG_FMA_LOAD_ADDEND) || I.hasFlag(FLAG_FMA_LOAD_MUL))
                throw std::logic_error("markFmaLoadOperands: already marked: " + renderInstr(I));
            std::vector<Instruction*> copies;
            auto loadOf = [&](VReg v) -> Instruction* {
                copies.clear();
                Instruction* ld = singleUseDefThroughFpCopies(du, *cfg.function, v, copies);
                if (!ld || ld->op != loadOp || ld->mask != NO_REG || (packed && ld->size != I.size) ||
                    slotAddress(*ld) || !loadReachesUnclobbered(instrs, idx, ld))
                    return nullptr;
                return ld;
            };
            // The addend first, then either multiplicand -- moved to rs2, the slot
            // FLAG_FMA_LOAD_MUL names.
            Instruction* ld = loadOf(I.rs1);
            if (ld) {
                I.rs1 = ld->rd;
                I.setFlag(FLAG_FMA_LOAD_ADDEND);
            } else {
                if (!(ld = loadOf(I.rs2))) {
                    if (!(ld = loadOf(I.rs3))) continue;
                    std::swap(I.rs2, I.rs3);
                }
                I.rs2 = ld->rd;
                I.setFlag(FLAG_FMA_LOAD_MUL);
            }
            sinks.emplace_back(idx, *ld);
            *ld = Instr::nop();
            for (Instruction* cp : copies) *cp = Instr::nop();
            ++marked;
        }
        // Back to front, so each recorded index still names its FMA.
        for (auto s = sinks.rbegin(); s != sinks.rend(); ++s)
            instrs.insert(instrs.begin() + static_cast<std::ptrdiff_t>(s->first), s->second);
    }
    return marked;
}

// foldVecLoadIntoVex: the vector mirror of foldFpLoadIntoSse. A single-use
// (V)MOVDQU / VMOVUPD / VMOVUPS load feeding a VEX op becomes that op's memory-source
// form, `vpcmpeqb ymm, ymm, [mem]` -- regex_native's memchr window, one instruction
// where the mask-build idiom emits two -- or `vmulpd ymm, ymm, [mem]`, one fused uop
// where a vectorized loop's load and multiply are two (blas.scal). A commutative op
// takes the load in either source, the other staying the register operand (VEX.vvvv);
// a subtract only its subtrahend. VEX memory operands need no alignment, and the width
// rides on `size` (VEX.L).
static size_t foldVecLoadIntoVex(CFG& cfg) {
    static const bool fpOps = kVecFpLoadFold.asBool();
    const SsaDefUse du = buildSsaDefUse(cfg, nullptr);
    size_t folded = 0;
    forEachReachableInstr(cfg, [&](CFGBlock*, InstrVec& instrs, size_t idx) {
        Instruction& I = instrs[idx];
        Op memOp;
        Op loadOp = Op::VMOVDQU_RM;
        bool commutes = true;
        bool bitwise = false;   // takes any of the three packed moves: an AND has no lane type
        switch (I.op) {
            case Op::VPCMPEQB_RR: memOp = Op::VPCMPEQB_RM_MEM; break;
            case Op::VPOR_RR:     memOp = Op::VPOR_RM_MEM; break;
            // An FP abs or sign mask (blas.asum's |x|): VANDPD / VANDPS on a load is VPAND on its
            // memory, one fused uop where it was a move and an AND.
            case Op::VPAND_RR: case Op::VANDPD_RR: case Op::VANDPS_RR: memOp = Op::VPAND_RM_MEM; bitwise = true; break;
            case Op::VADDPD_RR:   memOp = Op::VADDPD_RM_MEM; loadOp = Op::VMOVUPD_RM; break;
            case Op::VMULPD_RR:   memOp = Op::VMULPD_RM_MEM; loadOp = Op::VMOVUPD_RM; break;
            case Op::VSUBPD_RR:   memOp = Op::VSUBPD_RM_MEM; loadOp = Op::VMOVUPD_RM; commutes = false; break;
            case Op::VADDPS_RR:   memOp = Op::VADDPS_RM_MEM; loadOp = Op::VMOVUPS_RM; break;
            case Op::VMULPS_RR:   memOp = Op::VMULPS_RM_MEM; loadOp = Op::VMOVUPS_RM; break;
            case Op::VSUBPS_RR:   memOp = Op::VSUBPS_RM_MEM; loadOp = Op::VMOVUPS_RM; commutes = false; break;
            // A compare into k (EVEX: its memory operand needs no alignment either). It commutes
            // only for equality and inequality (VPCMP's 0 / 4; VCMPP's EQ / NEQ, ordered or not).
            case Op::VPCMPQ_KRRI:  memOp = Op::VPCMPQ_KRMI; break;
            case Op::VPCMPUQ_KRRI: memOp = Op::VPCMPUQ_KRMI; break;
            case Op::VPCMPD_KRRI:  memOp = Op::VPCMPD_KRMI; break;
            case Op::VPCMPUD_KRRI: memOp = Op::VPCMPUD_KRMI; break;
            case Op::VPCMPB_KRRI:  memOp = Op::VPCMPB_KRMI; break;
            case Op::VPCMPUB_KRRI: memOp = Op::VPCMPUB_KRMI; break;
            case Op::VCMPPD_KRRI:  memOp = Op::VCMPPD_KRMI; loadOp = Op::VMOVUPD_RM; break;
            case Op::VCMPPS_KRRI:  memOp = Op::VCMPPS_KRMI; loadOp = Op::VMOVUPS_RM; break;
            default: return;
        }
        const bool kCompare = opshape::fixedRdClass(I.op) == opshape::Cls::Mask;
        if (kCompare) {
            const int pred = static_cast<int>(I.imm & (loadOp == Op::VMOVDQU_RM ? 7 : 0x1F));
            commutes = loadOp == Op::VMOVDQU_RM ? (pred == 0 || pred == 4) : ((pred & 3) == 0);
        }
        if (loadOp != Op::VMOVDQU_RM && !fpOps) return;
        auto loadsFor = [&](Op op) {
            if (!bitwise) return op == loadOp;
            return op == Op::VMOVDQU_RM || ((op == Op::VMOVUPD_RM || op == Op::VMOVUPS_RM) && fpOps);
        };
        auto tryFold = [&](VReg loadReg, VReg keep) -> bool {
            Instruction* ld = singleUseDef(du, loadReg);
            if (!ld || !loadsFor(ld->op) || ld->size != I.size || ld->mask != NO_REG) return false;
            if (slotAddress(*ld)) return false;
            if (!loadReachesUnclobbered(instrs, idx, ld)) return false;
            const uint8_t width = I.size;
            I.op = memOp;
            if (!kCompare) opshape::requireXmmRdRs1(I.op, "fold vector load");
            I.rs1 = keep;
            adoptLoadOperand(I, *ld);
            I.size = width;
            *ld = Instr::nop();
            return true;
        };
        if (tryFold(I.rs2, I.rs1) || (commutes && tryFold(I.rs1, I.rs2))) ++folded;
    });
    return folded;
}

// (`ssaIsTerminator` DELETED. It was a hand-written third copy of
// `isBlockTerminator`, kept only to find a preheader insertion point -- and all
// three of its call sites got that point WRONG in the same way, stepping back
// over one terminator instead of the whole group. The question they were really
// asking now has one answer, `insertPosBeforeTerminators` in cfg_edit.h, and the
// predicate underneath it is the registry's.)

// Diagnostic (PHORM_UNROLL_METRICS): per loop, the body instruction cost, peak
// GPR/XMM pressure, and the unroll factor computeUnrollFactor picks. Read-only
// (no IR change); the flag drives the print inside computeUnrollFactor itself.

// hoistRematChains: lift loop-invariant *rematerializable*
// materialization chains (remat.h's set: MOV_RI / GLOBAL_ADDR / RODATA_ADDR /
// FUNC_ADDR roots, through MOVQ_XR / MOVD_RX / reg-copies) out of loops to the
// preheader so a constant / baked address isn't re-materialized per iteration.
// Rematerializable ⇒ loop-invariant by construction (no live reg/mem inputs), so
// hoisting to a preheader (which dominates every use of an in-loop def) is always
// CORRECT — no invariance/safety analysis. But correctness is not profitability:
// hoisting makes the value loop-LIVE (occupying a register across the whole
// loop), whereas leaving it re-materializes cheaply at each use (1-3 instrs, no
// inputs). So this is a PRESSURE-AWARE hoist, mirroring production
// MachineLICM (which is pressure-driven) and LLVM's policy of leaving trivially-
// rematerializable defs to the allocator's remat rather than hoisting blindly:
//
//   1. Headroom across calls. A value live across a full-clobber CALL must
//      survive its clobber: in a register the call keeps (callee-saved, saved once
//      in the prologue, or a volatile a known callee leaves alone, by its IPA mask),
//      or by a per-call spill/reload, which is never cheaper than re-materializing
//      it. So a loop with calls takes hoists only while the values live across its
//      worst call plus the hoists fit the registers its calls keep
//      (remat-hoist-across-calls; =0 hoists out of no loop with a call, which
//      leaves a loop whose calls sit on a cold path -- a slow-path call in a
//      table lookup loop -- rebuilding its table addresses every iteration with
//      callee-saved GPRs free).
//   2. Register headroom. Even call-free, each hoist adds exactly +1 to the
//      loop's peak per-class register pressure (the loop-live value is live at
//      the existing peak point). Hoist only while peak + hoists < k (the
//      allocatable count for that class), so the hoists never push the loop
//      into spilling. Beyond headroom, leave the constant for foldFpConstOperands
//      to fold into a RIP-relative memory operand (0 registers) or for
//      remat to recreate — both strictly better than a hoist that forces a spill.
//
// Pressure is read from SsaLivenessAnalysis on the current (pre-spill, strict-
// SSA) IR — the same liveness the downstream chordal colourer's interference is
// built from, so the estimate matches what the allocator will see. Runs at all
// opt levels (the O2 high-level LICM can't see these post-lowering forms).
// Collect-then-apply for pointer safety.
// A hoist's removal half: NOP every instruction defining a `claimed` vreg, whose def now
// lives in a preheader (the caller inserts it there next).
static void nopClaimedDefs(CFG& cfg, const VRegSet& claimed) {
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions) {
            VReg d = InstrAccess::getDef(in);
            if (d != NO_REG && claimed.count(d)) in = Instr::nop();
        }
    }
}

// The value a hoisted remat chain computes, as a key: two chains with one key in one
// preheader are one value. Duplicates are what a fold run per unrolled copy leaves: three
// equal bit-test masks in ws_skip's loop, and one table address per unrolled copy of a
// lookup loop. Keyed only for chains rooted at MOV_RI, GLOBAL_ADDR or RODATA_ADDR and linked
// by register-only ops, whose value is wholly op + width + flags + imm + register class,
// plus a segment address's module and offset; false for any other chain.
static bool rematChainKey(const InstrVec& chain, const Function* fn, std::string& key) {
    key.clear();
    for (size_t i = 0; i < chain.size(); ++i) {
        const Instruction& ci = chain[i];
        const bool root = i == 0;
        std::string where;
        if (root) {
            if (ci.op == OpRegistry::GLOBAL_ADDR) {
                const OpndGlobal* g = ci.operandIf<OpndGlobal>();
                if (!g) return false;
                where = "g" + std::to_string(g->module.index()) + "+" + std::to_string(g->offset);
            } else if (ci.op == OpRegistry::RODATA_ADDR) {
                const OpndRodata* r = ci.operandIf<OpndRodata>();
                if (!r) return false;
                where = "r" + std::to_string(r->offset);
            } else if (ci.op != Op::MOV_RI) {
                return false;
            }
        } else if (!(InstrAccess::moveSource(ci) != NO_REG || ci.op == Op::MOVQ_XR ||
                     ci.op == Op::MOVD_XR || ci.op == Op::MOVD_RX)) {
            return false;
        }
        if (!root && ci.rs1 != InstrAccess::getDef(chain[i - 1])) return false;
        key += std::to_string(static_cast<int>(ci.op)) + ':' + std::to_string(ci.size) + ':' +
               std::to_string(ci.flags) + ':' + std::to_string(ci.imm) + ':' + where + ':' +
               (InstrAccess::isXmmVirtual(InstrAccess::getDef(ci), fn)    ? 'x'
                : InstrAccess::isMaskVirtual(InstrAccess::getDef(ci), fn) ? 'k' : 'g') + ';';
    }
    return true;
}

// A rematerializable value defined in loop `L`, with its chain (root first), that the hoist
// may move to `ph`.
struct RematHoistCand { CFGBlock* ph; LoopInfo* L; bool xmm; InstrVec chain; };

// The candidates of `loops`, longest chain first. A chain leaf (e.g. the `MOVQ_XR` lift) has a
// LONGER chain than its own intermediates (e.g. the feeding `MOV_RI`), so leaf-first ensures
// the leaf claims its whole in-loop chain before an intermediate is considered as its own
// (shorter) standalone candidate -- otherwise the intermediate hoists alone and the leaf,
// finding it claimed, is left in the loop (and then folded back in).
static std::vector<RematHoistCand> collectRematHoistCands(CFG& cfg, const std::vector<LoopInfo*>& loops) {
    CFG_PASS_TIME("RematHoist::Collect");
    const Function* fn = cfg.function;
    const DefInstrMap defOf = buildDefInstrMap(cfg);
    const DefLookup defAt = [&defOf](VReg v) { return defOf.find(v).second; };
    // value -> the blocks whose PHIs read it, for the loop-phi-use gate below; built at the
    // first value that reaches it.
    std::optional<VRegMap<std::vector<CFGBlock*>>> phiUseBlocks;
    auto phiReaders = [&](VReg v) -> const std::vector<CFGBlock*>* {
        if (!phiUseBlocks) {
            phiUseBlocks.emplace();
            for (auto& blk : cfg.blocks) {
                if (!blk->reachable || !blk->irBlock) continue;
                for (auto& in : blk->irBlock->instructions)
                    if (in.op == OpRegistry::PHI)
                        for (VReg a : in.callArgs) if (a != NO_REG) (*phiUseBlocks)[a].push_back(blk.get());
            }
        }
        auto it = phiUseBlocks->find(v);
        return it == phiUseBlocks->end() ? nullptr : &it->second;
    };
    std::vector<RematHoistCand> cands;
    for (LoopInfo* L : loops) {
        CFGBlock* ph = loopEntryPred(L);
        if (!ph || !ph->irBlock) continue;
        for (CFGBlock* B : L->blocks) {
            if (!B->reachable || !B->irBlock) continue;
            for (auto& in : B->irBlock->instructions) {
                VReg d = InstrAccess::getDef(in);
                // Constant roots only: the hoist runs before the parameter fact exists, and
                // budgets a hoisted recompute as free, which a load is not.
                if (d == NO_REG || !isRematerializable(d, defAt, /*argSlots=*/nullptr, 0)) continue;
                // The hoist budgets GPR and XMM seats; a mask stays where it is (it
                // recomputes in one k instruction).
                if (InstrAccess::isMaskVirtual(d, fn)) continue;
                InstrVec chain;
                if (!collectRematChain(d, defAt, /*argSlots=*/nullptr, chain)) continue;
                // A chain member that defines a PHYSICAL register is not safe to
                // lift. The "rematerializable => loop-invariant, so hoisting is
                // unconditionally correct" argument above rests on SSA: a virtual
                // has exactly one def, so moving it cannot skip a redefinition.
                // Physregs are NOT in SSA here -- the same one is defined at every
                // pin site -- so the loop may well redefine it after the hoisted
                // def. The `in(rax, x)` marshal COPY into a loop's `#asm` is
                // exactly that: hoisting it left `LOCK XADD [rcx], rax` reading
                // rax from before the loop while the XADD itself overwrote rax
                // each iteration, so every iteration after the first operated on
                // the previous iteration's result.
                bool definesPhys = false;
                for (const auto& ci : chain) {
                    VReg cd = InstrAccess::getDef(ci);
                    if (cd != NO_REG && !x64::isVirtualReg(cd)) { definesPhys = true; break; }
                }
                if (definesPhys) continue;
                // NOT a value a PHI in this loop reads (LLVM MachineLICM's "won't hoist cheap
                // instr with loop PHI use"): the phi edge moves it every iteration either
                // way, so hoisting only trades an immediate for a copy and holds a register
                // across the loop -- and the post-RA FSM threader keys on that immediate.
                // state_machine's four state constants hoisted this way left it threading nothing.
                static const bool keepLoopPhiConsts = kRematHoistLoopPhi.asBool();
                if (keepLoopPhiConsts) {
                    bool loopPhiUse = false;
                    if (const std::vector<CFGBlock*>* readers = phiReaders(d))
                        for (CFGBlock* ub : *readers) if (blockInLoop(ub, L)) { loopPhiUse = true; break; }
                    if (loopPhiUse) {
                        CFG_DEBUG_PRINT("RematHoist", "  keep in loop %s (a loop phi reads it): %s\n",
                                        blockId(L->header).c_str(), renderInstr(in).c_str());
                        continue;
                    }
                }
                cands.push_back({ph, L, InstrAccess::isXmmVirtual(d, fn), std::move(chain)});
            }
        }
    }
    std::sort(cands.begin(), cands.end(),
              [](const RematHoistCand& a, const RematHoistCand& b) { return a.chain.size() > b.chain.size(); });
    return cands;
}

static size_t hoistRematChains(CFG& cfg, AnalysisManager& am) {
    Function* fn = cfg.function;

    struct Hoist { CFGBlock* ph; InstrVec chain; };
    std::vector<Hoist> hoists;
    VRegSet claimed;

    // ---- Cost-model gate 1: skip call-containing loops. A loop with a
    // full-clobber CALL forces hoisted (loop-live) values into callee-saved
    // registers or per-call spill/reload — never cheaper than re-materializing
    // post-call for a rematerializable value. (This is also what flushed out
    // parallel()'s miscompile: 20 chains hoisted across the spawn call ballooned
    // pressure to 14/14 GPRs.) Express as a cost decision, not a special case.
    auto loopHasClobberCall = [](LoopInfo* L) -> bool {
        for (CFGBlock* B : L->blocks) {
            if (!B->reachable || !B->irBlock) continue;
            for (auto& in : B->irBlock->instructions)
                if (InstrAccess::isFullClobberCall(in.op)) return true;
        }
        return false;
    };
    // Gate 1 as a count (remat-hoist-across-calls): a hoisted value is live across every
    // call in its loop, so it needs a callee-saved register there -- a prologue save, not a
    // per-iteration cost, while one is free. Free means past the values already live
    // across the loop's worst call. The per-class maximum over the loop's full-clobber calls.
    static const bool acrossCalls = kRematHoistAcrossCalls.asBool();

    std::vector<LoopInfo*> loops;
    for (auto& Lp : cfg.loops)
        if (Lp && Lp->header && (acrossCalls || !loopHasClobberCall(Lp.get()))) loops.push_back(Lp.get());
    if (loops.empty()) return 0;
    std::sort(loops.begin(), loops.end(),
              [](LoopInfo* a, LoopInfo* b) { return a->depth() < b->depth(); });

    // The candidates before the pressure they are weighed against: liveness and each loop's
    // peak are most of the pass, and only a loop with something to hoist needs them.
    const std::vector<RematHoistCand> cands = collectRematHoistCands(cfg, loops);
    if (cands.empty()) return 0;
    std::optional<cfg_pass_timer::Scope> phase;
    // RESERVE, so this hoist does not spend the last register on the
    // cheapest possible win. The pressure gate below asks only "will this cause a
    // SPILL", and by that test it is right to hoist down to exactly k. But
    // every later pass that wants one register then finds none, and what it
    // wanted may be worth far more than what was bought here: a hoisted
    // MOV_RI saves one `mov r, imm` per iteration, while LoadCSE's
    // cross-block pair saves a LOAD per iteration.
    //
    // binary_search is that case exactly -- 3 chains hoisted take its inner
    // loop to 14/14, and LoadCSE then declines a redundant `a[mid]` because
    // `peak + 1 > budget`. Neither pass is wrong on its own terms; they are
    // bidding for the same register with no shared price.
    //
    // Default 0: this is a knob to measure
    // with, not a silent policy change.
    static const int reserve = std::max(kRematHoistReserve.asInt(), 0);
    const int kGpr = std::max(x64::gprColorCount(fn->useRspAddressing) - reserve, 0);
    const int kXmm = std::max(static_cast<int>(xmmPressureBudget()) - reserve, 0);
    // Per loop with a candidate, the peaks that decide it: k in each class it has one of. A
    // peak that has reached k declines them all, whatever it goes on to.
    FlatMap<LoopInfo*, PressureBudget> enoughOf;
    for (const RematHoistCand& c : cands) {
        PressureBudget& e = enoughOf.try_emplace(c.L, PressureBudget{.gpr = 0, .xmm = 0, .mask = 0}).first->second;
        (c.xmm ? e.xmm : e.gpr) = static_cast<uint32_t>(c.xmm ? kXmm : kGpr);
    }

    // ---- Cost-model gate 2: per-loop, per-class register PEAK from current
    // liveness. The hoist makes its result loop-live, raising every program
    // point's pressure for its class by +1 (the value joins the live set even
    // at the existing peak point). So allowed hoists into loop L for class C
    // = max(0, k_C - peak_C(L)). The chordal-SSA pressure here exactly matches
    // the colourer's chromatic budget downstream — no margin needed for
    // correctness (boundary peak == k is still colourable).
    phase.emplace("RematHoist::Liveness");
    auto live = am.getResult<SsaLivenessAnalysis>(cfg);
    const RegionalLivenessResult* regional2 = live ? live->regionalIfEnabled(cfg, am) : nullptr;
    phase.emplace("RematHoist::Peak");
    // NO TRANSIT DISCOUNT HERE, unlike LICM's gate. BeladySpill drops
    // transit values only down to k (quantized: the EXCESS), so a loop at or under k drops
    // nothing and one over k lands at k: discounting can never buy a seat Belady would not
    // free anyway. Discounting every non-spared transit value let strfind's search loop,
    // already at 17 against 15, hoist a constant that forced a third drop (+25%). The one
    // truly free kind -- a value already in MEMORY on entry because an enclosing loop dropped
    // it -- depends on pressure the passes after this one create, so it is not knowable here.
    // Physical registers ARE counted (an `#asm` pin holds its register as surely as a vreg).
    FlatMap<LoopInfo*, std::pair<int,int>> peakOf;  // (gpr, xmm)
    // Gate 1's count, for a loop with calls: the most values live across one of them.
    FlatMap<LoopInfo*, std::pair<int,int>> acrossOf;  // (gpr, xmm)
    // Per file (gpr, xmm), the colours none of the loop's calls clobber: callee-saved, and under
    // PHORM_IPA_CLOBBER also the volatile ones a known callee leaves alone (the colourer
    // seats a value there across the call; siteClobbers is its own reading).
    FlatMap<LoopInfo*, std::pair<int,int>> keptOf;
    if (live) {
        for (LoopInfo* L : loops) {
            auto want = enoughOf.find(L);
            if (want == enoughOf.end()) continue;
            const bool calls = loopHasClobberCall(L);
            PressurePolicy pol;
            pol.region = &L->blocks;
            pol.addDefAtPoint = false;
            pol.countPhysical = true;
            if (!cfgDebugActive()) pol.enough = &want->second;   // the trace prints the true peak
            const PressureResult pr = computePressure(cfg, fn, live.get(), regional2, PressureBudget{}, pol);
            peakOf[L] = {static_cast<int>(pr.peakGpr), static_cast<int>(pr.peakXmm)};
            std::pair<int,int> across{0, 0};
            if (calls) {
                PhysRegSet clobbered;
                for (CFGBlock* B : L->blocks) {
                    if (!B->reachable || !B->irBlock) continue;
                    const auto& ins = B->irBlock->instructions;
                    for (size_t i = 0; i < ins.size(); ++i) {
                        if (!InstrAccess::isFullClobberCall(ins[i].op)) continue;
                        clobbered |= siteClobbers(fn, ins[i], am, RegCls::Gpr) |
                                     siteClobbers(fn, ins[i], am, RegCls::Vec);
                        int g = 0, x = 0;
                        std::string names;
                        forEachLiveAcross(*live, regional2, B, i, [&](VReg vr) {
                            // A physical register takes a colour only if it has one: RSP
                            // (and RBP, framed) live across a call holds no callee-saved seat.
                            if (!x64::isVirtualReg(vr) &&
                                x64::gprPhysToColor(static_cast<int8_t>(hwIndex(vr)), fn->useRspAddressing) < 0 &&
                                !InstrAccess::isXmmVirtual(vr, fn))
                                return;
                            if (InstrAccess::isMaskVirtual(vr, fn)) return;   // no mask is hoisted
                            if (InstrAccess::isXmmVirtual(vr, fn)) ++x; else ++g;
                            if (cfgDebugActive()) names += " v" + std::to_string(static_cast<int>(vr.num()));
                        });
                        CFG_DEBUG_PRINT("RematHoist", "    live across %s: gpr %d xmm %d:%s\n",
                                        renderInstr(ins[i]).c_str(), g, x, names.c_str());
                        across = {std::max(across.first, g), std::max(across.second, x)};
                    }
                }
                acrossOf[L] = across;
                const bool useRspL = fn->useRspAddressing;
                keptOf[L] = {
                    static_cast<int>((ColorSet::below(static_cast<uint32_t>(x64::gprColorCount(useRspL)))
                                      - x64::gprColorsOf(clobbered, useRspL)).count()),
                    static_cast<int>((ColorSet::below(xmmPressureBudget()) - x64::vecColorsOf(clobbered)).count())};
            }
            CFG_DEBUG_PRINT("RematHoist", "  loop %s: gpr peak %u xmm %u%s live across its calls gpr %d xmm %d"
                            ", registers its calls keep gpr %d xmm %d\n",
                            blockId(L->header).c_str(), pr.peakGpr, pr.peakXmm, calls ? "," : "; no calls,",
                            across.first, across.second, keptOf[L].first, keptOf[L].second);
        }
    }

    phase.emplace("RematHoist::Choose");
    const DefBlockMap defBlk = buildDefBlockMap(cfg);

    // A chain identical to one already hoisted into the same preheader computes the
    // same value, so its in-loop members are renamed onto that chain's defs rather
    // than hoisted a second time into a second register (rematChainKey).
    std::map<std::pair<CFGBlock*, std::string>, const InstrVec*> hoistedChainOf;
    VRegMap<VReg> dupRename;

    // Per-loop, per-class running count of accepted hoists (matches Cand.xmm).
    FlatMap<LoopInfo*, std::pair<int,int>> hoistedOf;
    for (auto& c : cands) {
        // Hoist the chain's IN-LOOP members (root-first). The root may already
        // sit outside the loop — e.g. an integer `MOV_RI` in the entry whose
        // `MOVQ_XR` lift is in the loop body; only the lift needs hoisting. The
        // in-loop members form a contiguous suffix, so each hoisted member's
        // inputs are an outside-prefix member (dominating the preheader) or an
        // earlier hoisted member.
        InstrVec toHoist;
        bool conflict = false;
        for (auto& ci : c.chain) {
            VReg cd = InstrAccess::getDef(ci);
            if (cd == NO_REG) { conflict = true; break; }
            auto it = defBlk.find(cd);
            if (it == defBlk.end() || !blockInLoop(it->second, c.L))
                continue;                 // already outside → leave in place
            if (claimed.count(cd)) { conflict = true; break; }
            toHoist.push_back(ci);
        }
        if (conflict || toHoist.empty()) continue;

        std::string key;
        const bool keyed = rematChainKey(c.chain, fn, key);
        if (keyed) {
            auto same = hoistedChainOf.find({c.ph, key});
            if (same != hoistedChainOf.end()) {
                const InstrVec& kept = *same->second;
                for (size_t i = 0; i < c.chain.size(); ++i) {
                    VReg cd = InstrAccess::getDef(c.chain[i]);
                    auto it = defBlk.find(cd);
                    if (it == defBlk.end() || !blockInLoop(it->second, c.L)) continue;
                    dupRename[cd] = InstrAccess::getDef(kept[i]);
                    claimed.insert(cd);
                }
                CFG_DEBUG_PRINT("RematHoist", "  reuse hoisted chain in %s for %s\n",
                    blockId(c.ph).c_str(), renderInstr(c.chain.back()).c_str());
                continue;
            }
        }

        // ---- Cost-model gate 2: pressure check. Only the chain's LEAF (`c.xmm`-
        // classed) becomes loop-live; intermediates are preheader-local. So this
        // candidate's marginal pressure cost is +1 in c.xmm's class.
        const int peak = c.xmm ? peakOf[c.L].second : peakOf[c.L].first;
        int& hoisted   = c.xmm ? hoistedOf[c.L].second : hoistedOf[c.L].first;
        const int k    = c.xmm ? kXmm : kGpr;
        if (peak + hoisted >= k) {
            CFG_DEBUG_PRINT("RematHoist",
                "  decline hoist into %s: peak %d + hoisted %d >= k %d "
                "(reserve %d)\n",
                blockId(c.L->header).c_str(), peak, hoisted, k, reserve);
            continue;   // no headroom -> leave to remat / fold
        }
        auto acr = acrossOf.find(c.L);
        if (acr != acrossOf.end()) {
            const int across = c.xmm ? acr->second.second : acr->second.first;
            const int kept = c.xmm ? keptOf[c.L].second : keptOf[c.L].first;
            if (across + hoisted >= kept) {
                CFG_DEBUG_PRINT("RematHoist",
                    "  decline hoist into %s: live across its calls %d + hoisted %d >= registers its calls keep %d\n",
                    blockId(c.L->header).c_str(), across, hoisted, kept);
                continue;   // no register survives the call for it: it would spill around the call
            }
        }
        CFG_DEBUG_PRINT("RematHoist", "  hoist into %s: peak %d + hoisted %d < k %d: %s\n",
            blockId(c.L->header).c_str(), peak, hoisted, k,
            renderInstr(c.chain.back()).c_str());

        for (auto& ci : toHoist) claimed.insert(InstrAccess::getDef(ci));
        if (keyed) hoistedChainOf[{c.ph, key}] = &c.chain;
        hoists.push_back({c.ph, std::move(toHoist)});
        ++hoisted;
    }
    if (hoists.empty()) return 0;

    phase.emplace("RematHoist::Apply");
    nopClaimedDefs(cfg, claimed);
    for (auto& h : hoists) {
        auto& pre = h.ph->irBlock->instructions;
        const size_t pos = insertPosBeforeTerminators(pre);
        for (auto it = h.chain.rbegin(); it != h.chain.rend(); ++it)
            pre.insert(pre.begin() + pos, *it);
    }
    // After the inserts: a hoisted suffix can read a root an outer loop's duplicate
    // chain renamed away (`mov v190, v176` with v176 folded onto the entry's copy).
    if (!dupRename.empty()) applyUseRenames(cfg, dupRename);
    return hoists.size();
}

// Signed `x / 2^n` whose rounding fix-up sits on a loop-carried cycle, where x = b - a of
// two header phis the loop keeps ordered (it continues only while a <= b): the fix-up
// becomes a branch that is almost never taken -- `test x ; jns join ; x += 2^n - 1 ;
// join: sar` -- so the cycle runs x -> sar instead of x -> shr -> add -> sar. msvc emits
// exactly this for binary_search's `lo + (hi - lo) / 2`, and `cdq ; sub ; sar` for a /2
// anywhere else, even under an `if (lo <= hi)`. Exact for every x: the order only
// predicts the branch. The asm ladder put the fix-up at 17 of binary_search's 31% gap.
struct SdivSignFixup {
    CFGBlock* blk = nullptr;
    size_t cut = 0;                 // first fix-up op: the block splits here
    size_t qIdx = 0;                // the arithmetic shift producing the quotient
    VReg x = NO_REG, s = NO_REG;    // dividend; biased dividend the shift reads
    int n = 0;
    uint8_t size = 8;
    std::vector<size_t> drop;       // the bias chain and its add, replaced by the branch
};


// The loop's latch continues only while a' <= b', where a' / b' are what header phis `a` /
// `b` receive on the back edge.
static bool loopKeepsOrdered(LoopInfo* L, VReg a, VReg b) {
    if (!L || !L->header || !L->header->irBlock || L->backEdgeSources.size() != 1) return false;
    CFGBlock* H = L->header;
    CFGBlock* latch = L->backEdgeSources[0];
    if (cfgPredSlot(H, latch) < 0) return false;
    VReg an = NO_REG, bn = NO_REG;
    for (const Instruction& in : H->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) break;
        if (in.rd == a) an = cfgPhiArgFrom(in, H, latch);
        if (in.rd == b) bn = cfgPhiArgFrom(in, H, latch);
    }
    if (an == NO_REG || bn == NO_REG || !latch->irBlock) return false;
    const auto& ins = latch->irBlock->instructions;
    for (size_t i = ins.size(); i-- > 1;) {
        if (!isSignedOrderedJump(ins[i].op)) continue;
        const Instruction& cmp = ins[i - 1];
        if (cmp.op != Op::CMP_RR) return false;
        const bool toHeader = ins[i].targetBlock() == H->irBlock;
        const Op cont = toHeader ? ins[i].op : invertJccOp(ins[i].op);
        if (cmp.rs1 == an && cmp.rs2 == bn) return cont == Op::X86_JLE || cont == Op::X86_JL;
        if (cmp.rs1 == bn && cmp.rs2 == an) return cont == Op::X86_JGE || cont == Op::X86_JG;
        return false;
    }
    return false;
}

// Does `q` flow, through instructions of L, into a value a header phi receives on the back
// edge -- is it on a loop-carried cycle, where its latency is the loop's?
static bool feedsLoopCarriedValue(LoopInfo* L, VReg q) {
    CFGBlock* H = L->header;
    VRegSet carried;
    for (const Instruction& in : H->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) break;
        for (size_t p = 0; p < H->predecessors.size() && p < in.callArgs.size(); ++p)
            for (CFGBlock* bs : L->backEdgeSources)
                if (H->predecessors[p] == bs) carried.insert(in.callArgs[p]);
    }
    // Value -> defs reading it in L. A merge phi inside the body carries the value on; the
    // header's phis are where the cycle closes, so the walk stops at `carried` instead.
    VRegMap<std::vector<VReg>> usersOf;
    VRegList uses;
    for (CFGBlock* b : L->blocks) {
        if (!b || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (d == NO_REG || (in.op == OpRegistry::PHI && b == H)) continue;
            uses.clear();
            InstrAccess::getUses(in, uses);
            for (VReg u : uses) if (u != NO_REG) usersOf[u].push_back(d);
        }
    }
    std::vector<VReg> work{q};
    VRegSet seen{q};
    while (!work.empty()) {
        const VReg v = work.back(); work.pop_back();
        if (carried.count(v)) return true;
        auto it = usersOf.find(v);
        if (it == usersOf.end()) continue;
        for (VReg d : it->second) if (seen.insert(d).second) work.push_back(d);
    }
    return false;
}

static bool matchSdivSignFixup(CFGBlock* B, size_t qi, const Function& fn,
                               const VRegMap<std::pair<CFGBlock*, size_t>>& defAt,
                               const VRegMap<int>& useCount, SdivSignFixup& out) {
    const auto& ins = B->irBlock->instructions;
    const Instruction& q = ins[qi];
    if (q.op != Op::SAR_RI || q.rd == NO_REG) return false;
    const uint8_t size = q.size ? q.size : 8;
    const int bits = size * 8;
    const int n = static_cast<int>(q.imm);
    if (n < 1 || n >= bits) return false;
    auto defIn = [&](VReg v, size_t& idx) -> const Instruction* {
        auto it = defAt.find(v);
        if (it == defAt.end() || it->second.first != B) return nullptr;
        idx = it->second.second;
        return &ins[idx];
    };
    auto usedOnce = [&](VReg v) { auto it = useCount.find(v); return it != useCount.end() && it->second == 1; };
    size_t si = 0;
    const Instruction* add = defIn(q.rs1, si);
    if (!add || add->op != Op::ADD_RR || si >= qi || !usedOnce(q.rs1)) return false;
    // The add reads the bias and the dividend, in either order.
    for (int side = 0; side < 2; ++side) {
        const VReg bias = side == 0 ? add->rs1 : add->rs2;
        const VReg x    = side == 0 ? add->rs2 : add->rs1;
        size_t bi = 0;
        const Instruction* sh = defIn(bias, bi);
        if (!sh || sh->op != Op::SHR_RI || sh->imm != bits - n || !usedOnce(bias)) continue;
        std::vector<size_t> drop{bi, si};
        size_t cut = bi;
        if (n == 1) {
            if (sh->rs1 != x) continue;
        } else {
            size_t ti = 0;
            const Instruction* sg = defIn(sh->rs1, ti);
            if (!sg || sg->op != Op::SAR_RI || sg->rs1 != x || sg->imm != bits - 1 ||
                !usedOnce(sh->rs1)) continue;
            drop.push_back(ti);
            cut = std::min(cut, ti);
        }
        auto xd = defAt.find(x);
        if (xd == defAt.end()) continue;
        const Instruction& sub = xd->second.first->irBlock->instructions[xd->second.second];
        if (sub.op != Op::SUB_RR || sub.rd != x) continue;
        LoopInfo* L = B->loop;
        if (!L || !loopKeepsOrdered(L, sub.rs2, sub.rs1)) continue;
        if (!feedsLoopCarriedValue(L, q.rd)) continue;
        // The branch's TEST writes the flags at the cut: nothing after it may read flags
        // written before it, or by a removed op.
        bool lastWriterGoneOrBefore = true, flagsOk = true;
        for (size_t i = cut; i < ins.size(); ++i) {
            const bool dropped = std::find(drop.begin(), drop.end(), i) != drop.end();
            if (!dropped && InstrAccess::readsFlag(ins[i], fn, rflag::ALL) && lastWriterGoneOrBefore) {
                flagsOk = false;
                break;
            }
            if (InstrAccess::writesFlag(ins[i], fn, rflag::ALL)) lastWriterGoneOrBefore = dropped;
        }
        if (!flagsOk) continue;
        out.blk = B; out.cut = cut; out.qIdx = qi; out.x = x; out.s = q.rs1;
        out.n = n; out.size = size; out.drop = std::move(drop);
        return true;
    }
    return false;
}

static void applySdivSignFixup(CFG& cfg, const SdivSignFixup& f, VRegMinter& minter) {
    CFGBlock* B = f.blk;
    auto& ins = B->irBlock->instructions;
    std::vector<PhiFixup> fixups;
    const std::vector<CFGBlock*> succs(B->successors.begin(), B->successors.end());
    recordPhiFixups(succs, "sdiv-sign-branch", fixups);
    const std::string lbl = B->irBlock->label.c_str();
    NewCfgBlock F = cfgMakeBlock(cfg, (lbl + ".sdfix").c_str());
    NewCfgBlock C = cfgMakeBlock(cfg, (lbl + ".sdjoin").c_str());
    for (PhiFixup& fx : fixups)
        for (auto& e : fx.edges) if (e.first == B->irBlock) e.first = C.ir;
    const VReg biased = minter.mintLike(f.s);
    const VReg joined = minter.mintLike(f.s);
    InstrVec tail;
    tail.push_back(Instr::phi(joined, {f.x, biased}));
    for (size_t i = f.cut; i < ins.size(); ++i) {
        if (std::find(f.drop.begin(), f.drop.end(), i) != f.drop.end()) continue;
        Instruction in = ins[i];
        if (i == f.qIdx) in.rs1 = joined;
        tail.push_back(in);
    }
    C.ir->instructions = std::move(tail);
    PhiFixup jf;
    jf.origin = "sdiv-sign-branch-join";
    jf.block = C.ir;
    jf.idx = 0;
    jf.labelAtRecord = C.ir->label;
    jf.sizeAtRecord = static_cast<int>(C.ir->instructions.size());
    jf.edges = {{B->irBlock, f.x}, {F.ir, biased}};
    fixups.push_back(std::move(jf));
    Instruction add = Instr::add_ri(biased, f.x, (int64_t{1} << f.n) - 1);
    add.size = f.size;
    add.setFlag(FLAG_SIGNED);
    F.ir->instructions = {add, Instr::jmp(C.ir)};
    ins.resize(f.cut);
    Instruction test = Instr::test_rr(f.x, f.x);
    test.size = f.size;
    Instruction jns{Op::X86_JNS};
    jns.setTargetBlock(C.ir);
    ins.push_back(test);
    ins.push_back(jns);
    ins.push_back(Instr::jmp(F.ir));
    cfg.rebuildEdges();
    applyPhiFixups(fixups);
}

static size_t branchLoopSdivFixups(CFG& cfg, AnalysisManager& am) {
    size_t done = 0;
    // A round rewrites the FIRST match of every block, in block order, then rebuilds the
    // analyses once. A rewrite splits only its own block, at
    // its cut, and retargets its successors' phis, so the other blocks' matches -- found on the
    // same maps -- are untouched by it. A second match in a block lands, after the split, in
    // the join block the split appended to cfg.blocks, which the next round reaches after every
    // original block: the order the one-at-a-time loop took, so the result is the same. Each
    // round removes at least one fix-up, so this ends.
    for (;;) {
        am.getResult<LoopAnalysis>(cfg);
        VRegMap<std::pair<CFGBlock*, size_t>> defAt;
        VRegMap<int> useCount;
        VRegList uses;
        for (auto& bp : cfg.blocks) {
            if (!bp->reachable || !bp->irBlock) continue;
            auto& ins = bp->irBlock->instructions;
            for (size_t i = 0; i < ins.size(); ++i) {
                const VReg d = InstrAccess::getDef(ins[i]);
                if (d != NO_REG) defAt[d] = {bp.get(), i};
                uses.clear();
                InstrAccess::getUses(ins[i], uses);
                for (VReg u : uses) if (u != NO_REG) ++useCount[u];
            }
        }
        std::vector<SdivSignFixup> found;
        for (auto& bp : cfg.blocks) {
            if (!bp->reachable || !bp->irBlock || !bp->loop) continue;
            auto& ins = bp->irBlock->instructions;
            SdivSignFixup f;
            for (size_t i = 0; i < ins.size(); ++i)
                if (matchSdivSignFixup(bp.get(), i, *cfg.function, defAt, useCount, f)) {
                    found.push_back(std::move(f));
                    break;
                }
        }
        if (found.empty()) return done;
        VRegMinter minter(cfg);
        for (const SdivSignFixup& f : found) {
            CFG_DEBUG_PRINT("SdivSignBranch", "  %s: /%d of v%d -> test ; jns (block %s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", 1 << f.n,
                            static_cast<int>(f.x.num()), blockId(f.blk).c_str());
            applySdivSignFixup(cfg, f, minter);
            ++done;
        }
        am.invalidate(ChangeKind::Cfg);
    }
}

// A switch as the compare chain emission makes of it (lower_switch_br: `cmp tag, k ; je`
// per case, then `jmp default`), built in SSA so the arm speculation below sees each test
// as its own block. gcc lowers a small switch to an if-chain in GIMPLE (pass_lower_switch)
// long before RTL if-conversion, which is how its ifcvt reaches interp_dispatch's opcode arms.
static size_t lowerSwitchesToCompareChains(CFG& cfg) {
    std::vector<CFGBlock*> switchBlocks;
    for (auto& bp : cfg.blocks)
        if (bp->reachable && bp->irBlock && !bp->irBlock->instructions.empty() &&
            bp->irBlock->instructions.back().op == OpRegistry::SWITCH_BR)
            switchBlocks.push_back(bp.get());
    if (switchBlocks.empty()) return 0;
    VRegMinter minter(cfg);
    for (CFGBlock* S : switchBlocks) {
        auto& ins = S->irBlock->instructions;
        // An earlier switch's lookup may have cleared this one's block.
        if (!S->reachable || ins.empty() || ins.back().op != OpRegistry::SWITCH_BR) continue;
        const Instruction sw = ins.back();
        if (!sw.targetBlock()) throw std::runtime_error("lowerSwitchesToCompareChains: null default target in " + blockId(S));
        // Arms that only pick a constant are a lookup, not a chain.
        if (lowerSwitchOfConstants(cfg, S, minter)) continue;
        const std::vector<CFGBlock*> succs(S->successors.begin(), S->successors.end());
        std::vector<PhiFixup> fixups;
        recordPhiFixups(succs, "lower-switch", fixups);
        const std::string lbl = S->irBlock->label.c_str();
        std::vector<BasicBlock*> chain{S->irBlock};
        for (size_t k = 1; k < sw.switchCases().size(); ++k)
            chain.push_back(cfgMakeBlock(cfg, (lbl + ".case" + std::to_string(k)).c_str()).ir);
        ins.pop_back();
        // Which chain blocks branch to each target: a target named by two cases, or by a case
        // and the default, gets the switch's incoming value on every one of those edges.
        FlatMap<BasicBlock*, std::vector<BasicBlock*>> reachers;
        for (size_t k = 0; k < sw.switchCases().size(); ++k) {
            const SwitchCaseEntry& c = sw.switchCases()[k];
            if (!c.target) throw std::runtime_error("lowerSwitchesToCompareChains: case with no target in " + blockId(S));
            // The last case going where the default does is no test: `je X ; jmp X` would be two
            // edges from one block into X, which the CFG's successor SET records as one, so a
            // phi copy placed for that edge before the `jmp` would miss the `je` path (engram's
            // unit_view read an undefined value there). One `jmp X`, reached once.
            if (k + 1 == chain.size() && c.target == sw.targetBlock()) {
                chain[k]->instructions.push_back(Instr::jmp(sw.targetBlock()));
                continue;
            }
            Instruction cmp = Instr::cmp_ri(sw.rs1, c.caseValue);
            cmp.size = sw.size;   // the scrutinee's width, as lower_switch_br compares
            auto& out = chain[k]->instructions;
            out.push_back(cmp);
            out.push_back(Instr::je(c.target));
            out.push_back(Instr::jmp(k + 1 < chain.size() ? chain[k + 1] : sw.targetBlock()));
            reachers[c.target].push_back(chain[k]);
        }
        if (sw.switchCases().empty()) ins.push_back(Instr::jmp(sw.targetBlock()));
        reachers[sw.targetBlock()].push_back(chain.back());
        for (PhiFixup& f : fixups) {
            std::vector<std::pair<BasicBlock*, VReg>> edges;
            for (const auto& e : f.edges) {
                if (e.first != S->irBlock) { edges.push_back(e); continue; }
                for (BasicBlock* r : reachers[f.block]) edges.push_back({r, e.second});
            }
            f.edges = std::move(edges);
        }
        cfg.rebuildEdges();
        applyPhiFixups(fixups);
        CFG_DEBUG_PRINT("LowerSwitch", "  %s: %s -> %zu-compare chain\n",
                        cfg.function ? cfg.function->name.c_str() : "?", blockId(S).c_str(),
                        sw.switchCases().size());
    }
    return switchBlocks.size();
}

// gcc's IF-CASE-1 (ifcvt.cc find_if_case_1 / dead_or_predicable) in SSA. A test block T
// branches to an arm A whose only job is the merge M's phi inputs; A moves into T ahead of
// the compare and T branches straight to M, so the taken path stops paying a jump into A
// and a jump back. interp_dispatch's register and opcode selects are chains of these, which
// gcc emits as `movl %esi, %edx ; cmpb $1 ; je merge ; movl %edi, %edx ; cmpb $2 ; je merge`.
// The phi inputs are then defined in T and can share the phi's register, so no copy is left
// on the T -> M edge to split it again. gcc's bound: the arm costs under COSTS_N_INSNS of
// the branch (3 on generic x86 when unpredictable, 0 when predictable) scaled by the chance
// its work is wasted; without a profile that is two instructions, and none on a loop IV test.
struct SpeculableArm {
    CFGBlock* T = nullptr;
    CFGBlock* A = nullptr;
    CFGBlock* M = nullptr;
    size_t insertAt = 0;
};

static const char* armSpeculationDecline(CFG& cfg, const MentionIndex& mentions, CFGBlock* T,
                                         CFGBlock* A, IfConvIvCache& ivs, SpeculableArm& out) {
    if (A == T || !A->irBlock || A->predecessors.size() != 1 || A->predecessors[0] != T)
        return "arm has other predecessors";
    if (A->successors.size() != 1) return "arm does not end in one jump";
    CFGBlock* M = A->successors[0];
    if (M == T || M == A) return "arm loops back";
    CFGBlock* E = T->successors[0] == A ? T->successors[1] : T->successors[0];
    if (E == M) return "test already reaches the merge (a triangle, if-conversion's)";
    if (A->loop != T->loop) return "arm is in another loop";
    if (M->loop && M->loop->header == M) return "merge is a loop header";
    const auto& ains = A->irBlock->instructions;
    if (!ains.empty() && ains[0].op == OpRegistry::PHI) return "arm has a phi";
    size_t nonJmp = 0;
    if (!ssaArmIsHoistable(cfg, *A, nonJmp)) return "arm is not pure arithmetic";
    VRegSet armDefs;
    for (size_t i = 0; i + 1 < ains.size(); ++i) {
        const VReg d = InstrAccess::getDef(ains[i]);
        if (d != NO_REG) armDefs.insert(d);
    }
    // Cost: a copy of a value the arm itself computed is SSA plumbing that coalesces into
    // the phi's register; gcc's RTL arm never had it.
    static const int maxOps = kSpeculateArmMaxOps.asInt();
    int cost = 0;
    for (size_t i = 0; i + 1 < ains.size(); ++i) {
        const Instruction& in = ains[i];
        if (in.op == OpRegistry::NOP) continue;
        if ((in.op == Op::MOV_RR || in.op == Op::COPY) && armDefs.count(in.rs1)) continue;
        ++cost;
    }
    if (cost == 0) return "arm does nothing";
    if (cost > maxOps) return "arm costs more than the branch";
    const auto& mins = M->irBlock->instructions;
    const int slotA = cfgPredSlot(M, A);
    const size_t fromA = static_cast<size_t>(slotA);
    if (slotA < 0) throw std::logic_error("armSpeculationDecline: " + blockId(A) + " is not a predecessor of its successor " + blockId(M));
    for (const Instruction& in : mins) {
        if (in.op != OpRegistry::PHI) break;
        if (fromA >= in.callArgs.size() || !armDefs.count(in.callArgs[fromA]))
            return "a phi input from the arm is not computed in it";
        // The edge carrying a constant state is what jump threading resolves for free;
        // defined above the test, the constant no longer belongs to one edge.
        const Instruction* k = constDefThroughCopies(cfg, mentions, in.callArgs[fromA]);
        if (k && valueDecidesBranch(mentions, in.rd))
            return "arm sets a state constant a branch decides";
        // The same constant on another of this phi web's paths: the arms are copies of one
        // exit, which block merging turns into a single shared block run once (an inlined
        // recursion's chain of `return 0`). Speculated, every test on the hot path pays it.
        // The web is every phi joined to this one through copies, in either direction: an
        // inlined level's merge feeds the level above it, whose own arm holds the twin.
        if (k) {
            const VReg armVal = in.callArgs[fromA];
            std::vector<VReg> work{in.rd};
            for (size_t p = 0; p < in.callArgs.size(); ++p)
                if (p != fromA) work.push_back(in.callArgs[p]);
            VRegSet seen(work.begin(), work.end());
            seen.insert(armVal);
            auto visit = [&](VReg v) {
                if (v != NO_REG && seen.size() < 64 && seen.insert(v).second) work.push_back(v);
            };
            VRegList uses;
            bool shared = false;
            while (!work.empty() && !shared) {
                const VReg v = work.back(); work.pop_back();
                const Instruction* d = ssaDefInstr(cfg, mentions, v);
                if (d && d->op == Op::MOV_RI) { shared = d->imm == k->imm; continue; }
                if (d && d->op == OpRegistry::PHI) for (VReg a : d->callArgs) visit(a);
                else if (d && InstrAccess::copySource(*d) != NO_REG) visit(InstrAccess::copySource(*d));
                for (CFGBlock* bp : mentions.blocksOf(v)) {
                    if (!bp->reachable || !bp->irBlock) continue;
                    for (const Instruction& u : bp->irBlock->instructions) {
                        if (u.op != OpRegistry::PHI && InstrAccess::copySource(u) == NO_REG) continue;
                        uses.clear();
                        InstrAccess::getUses(u, uses);
                        if (std::find(uses.begin(), uses.end(), v) != uses.end())
                            visit(InstrAccess::getDef(u));
                    }
                }
            }
            if (shared) return "the same constant reaches the merge on another path (a shared exit)";
        }
    }
    const auto& tins = T->irBlock->instructions;
    const size_t term = InstrAccess::firstTerminatorPos(tins);
    size_t jcc = tins.size();
    for (size_t i = term; i < tins.size(); ++i)
        if (isCondJumpOp(tins[i].op)) { jcc = i; break; }
    if (jcc == tins.size()) return "test block has no conditional jump";
    const size_t at = insertPosBeforeTerminators(tins);
    if (at < term && isFlagSettingCompare(tins[at].op) && compareIsLoopIvTest(cfg, *T, tins[at], ivs, mentions))
        return "loop IV test predicts";
    // The moved code lands before the compare group; the jcc's flags must come from inside it.
    bool armWritesFlags = false;
    for (size_t i = 0; i + 1 < ains.size(); ++i)
        if (InstrAccess::writesFlag(ains[i], *cfg.function, rflag::ALL)) armWritesFlags = true;
    size_t flagWriter = tins.size();
    for (size_t i = jcc; i-- > 0;)
        if (InstrAccess::writesFlag(tins[i], *cfg.function, rflag::ALL)) { flagWriter = i; break; }
    if (armWritesFlags && (flagWriter == tins.size() || flagWriter < at))
        return "the branch reads flags set before the insertion point";
    VRegList uses;
    VRegSet lateDefs;
    for (size_t i = at; i < tins.size(); ++i) {
        const VReg d = InstrAccess::getDef(tins[i]);
        if (d != NO_REG) lateDefs.insert(d);
    }
    for (size_t i = 0; i + 1 < ains.size(); ++i) {
        uses.clear();
        InstrAccess::getUses(ains[i], uses);
        for (VReg u : uses)
            if (lateDefs.count(u)) return "arm reads a value the test block defines after the insertion point";
    }
    out.T = T; out.A = A; out.M = M; out.insertAt = at;
    return nullptr;
}

// The arm's only predecessor was T, so the arm is the one block the move kills.
static void applyArmSpeculation(CFG& cfg, MentionIndex& mentions, const SpeculableArm& s) {
    std::vector<PhiArgsByPred> caps = cfgSnapshotPhisOf({s.M});
    auto& tins = s.T->irBlock->instructions;
    const auto& ains = s.A->irBlock->instructions;
    InstrVec moved;
    for (size_t i = 0; i + 1 < ains.size(); ++i)
        if (ains[i].op != OpRegistry::NOP) moved.push_back(ains[i]);
    tins.insert(tins.begin() + static_cast<std::ptrdiff_t>(s.insertAt), moved.begin(), moved.end());
    for (size_t i = s.insertAt + moved.size(); i < tins.size(); ++i)
        if (tins[i].targetBlock() == s.A->irBlock) tins[i].setTargetBlock(s.M->irBlock);
    cfgRekeyPhiPred(caps, s.A, s.T);
    cfgClearDeadAfterEdit(cfg, {s.T}, {s.M}, caps, {s.A});
    mentions.noteBlock(s.T);
}

static size_t speculateCheapArms(CFG& cfg, AnalysisManager& am) {
    size_t done = 0;
    // The first acceptable arm in block order moves, then the scan resumes at its test
    // block, which is what restarting from the top after each move would find: a move
    // changes only T (its code and successors), the arm (cleared) and the merge's
    // predecessor list, so a pair can change its verdict only if T is its test block --
    // the arm and the merge are reached through T alone. Everything else a verdict reads
    // goes by instruction content, which the move relocates without changing, and the
    // mention index is noted for T. The loops stay valid: the arm is not a header, latch
    // or exit, the only blocks the IV recognizer reads. Each move kills a block, so
    // this ends.
    am.getResult<LoopAnalysis>(cfg);
    IfConvIvCache ivs;
    MentionIndex mentions(cfg);
    for (size_t b = 0; b < cfg.blocks.size();) {
        CFGBlock* T = cfg.blocks[b].get();
        SpeculableArm s;
        bool found = false;
        if (T->reachable && T->irBlock && T->successors.size() == 2) {
            for (CFGBlock* A : T->successors) {
                const char* why = armSpeculationDecline(cfg, mentions, T, A, ivs, s);
                if (!why) { found = true; break; }
                if (A->predecessors.size() == 1)
                    CFG_DEBUG_PRINT("SpeculateArms", "  %s: keep %s -> %s: %s\n",
                                    cfg.function ? cfg.function->name.c_str() : "?",
                                    blockId(T).c_str(), blockId(A).c_str(), why);
            }
        }
        if (!found) { ++b; continue; }
        CFG_DEBUG_PRINT("SpeculateArms", "  %s: %s moved into %s, which now branches to %s\n",
                        cfg.function ? cfg.function->name.c_str() : "?", blockId(s.A).c_str(),
                        blockId(s.T).c_str(), blockId(s.M).c_str());
        applyArmSpeculation(cfg, mentions, s);
        ++done;
    }
    if (done) am.invalidate(ChangeKind::Cfg);
    return done;
}

// A (LSR step A): post-lowering SSA loop-invariant code motion.
// Hoist loop-INVARIANT pure integer arithmetic (the row offset `i*n`, `k*n`)
// out of an inner loop to its preheader. The high-level O2 LICM runs BEFORE
// lowering and cannot see these address-arithmetic forms, so `i*n` is
// recomputed every inner-loop iteration — which both wastes an IMUL/iter AND
// blocks LSR (whose `invariantInL` check requires the index addend to be DEFINED
// OUTSIDE the loop). Hoisting `i*n` once makes it loop-invariant from LSR's view,
// so LSR then folds `[base + (i*n + j)*scale]` → `[nb + j*scale]` (clang-shaped:
// the SIB index is free, no per-iteration IMUL/ADD). Distinct from
// hoistRematChains, which only lifts *rematerializable* roots (constants /
// addresses with NO live inputs); these ops have live (but loop-invariant)
// register inputs and need a real invariance check.
//
// Safety: only PURE integer arithmetic is hoisted (IMUL/ADD/SUB/SHL/LEA — no
// loads, stores, calls, or trapping div), so moving it to the preheader (which
// dominates the loop) is always sound even when the op sat on a conditional
// path — a speculatively-executed pure value is harmless. Pressure-gated +1
// loop-live GPR per hoist (mirrors hoistRematChains), so a hoist never pushes
// the loop into spilling. Hoists to the IMMEDIATE inner preheader (the hot
// inner loop is the dominant win). Collect-then-apply for pointer safety.
// Structural value-number key for the LSR-A hoist/CSE maps: the instruction's operand
// PAYLOAD (InstrAccess::payloadEqual / payloadHash -- the opcode and every operand but the
// def), scoped to a target preheader for the hoister and unscoped -- nullptr -- for
// block-local CSE. No allocation, paid on every -O2 compile.
// flags is part of the payload, not decoration: MOVX_RR is distinguished from its own
// zero-extending twin only by FLAG_SIGNED.
struct VNKey {
    const void*        scope;     // target preheader (hoist) or nullptr (block-local CSE)
    InstrAccess::Payload payload; // the instruction's operands; `rd` is not compared
    bool operator==(const VNKey& o) const {
        return scope == o.scope && InstrAccess::payloadEqual(payload, o.payload);
    }
};
struct VNKeyHash {
    size_t operator()(const VNKey& k) const {
        const size_t h = std::hash<const void*>{}(k.scope);
        return h ^ (InstrAccess::payloadHash(k.payload) + 0x9e3779b97f4a7c15ull +
                    (h << 6) + (h >> 2));
    }
};
inline VNKey vnKeyOf(const void* scope, const Instruction& in) {
    return VNKey{scope, InstrAccess::payloadOf(in)};
}

// The pure integer arithmetic an address is computed with: IMUL / ADD / SUB (register and
// immediate), SHL by an immediate, LEA. What the invariant-chain hoist moves and the
// block-local CSE merges.
static bool isAddressArithOp(Op op) {
    switch (op) {
        case Op::IMUL_RR: case Op::IMUL_RI:
        case Op::ADD_RR:  case Op::ADD_RI:
        case Op::SUB_RR:  case Op::SUB_RI:
        case Op::SHL_RI:  case Op::LEA_R:
            return true;
        default:
            return false;
    }
}

static size_t hoistInvariantComputeChains(CFG& cfg, AnalysisManager& am) {
    Function* fn = cfg.function;
    if (!fn) return 0;

    auto isHoistableArith = isAddressArithOp;

    // These four were file-local lambdas here until loop unswitching needed the same
    // questions; they now live in loop_invariance.h so the two passes cannot drift on what
    // "invariant" means. Behaviour is unchanged -- same def map, same parent-chain
    // membership test, same all-inputs-defined-outside rule, same single-preheader rule.
    const DefBlockMap defBlk = buildDefBlockMap(cfg);
    auto invInL = [&](Instruction& in, LoopInfo* L) -> bool {
        return instrInvariantInLoop(in, L, defBlk, *fn);
    };

    auto live = am.getResult<SsaLivenessAnalysis>(cfg);
    const RegionalLivenessResult* regional3 = live ? live->regionalIfEnabled(cfg, am) : nullptr;
    const int kGpr = x64::gprColorCount(cfg.function->useRspAddressing);
    auto peakGprOf = [&](LoopInfo* L) -> int {
        if (!live) return 0;
        int pk = 0;
        for (CFGBlock* B : L->blocks) {
            if (!B->reachable || !B->irBlock) continue;
            const size_t nIns = B->irBlock->instructions.size();
            for (size_t i = 0; i <= nIns; ++i) {
                int g = 0;
                forEachLiveVReg(*live, regional3, B, i, [&](VReg vr) {
                    if (!InstrAccess::isXmmVirtual(vr, fn) && !InstrAccess::isMaskVirtual(vr, fn)) ++g;
                });
                if (g > pk) pk = g;
            }
        }
        return pk;
    };

    std::vector<LoopInfo*> loops;
    for (auto& Lp : cfg.loops) if (Lp && Lp->header) loops.push_back(Lp.get());

    struct Hoist { CFGBlock* ph; Instruction insn; };
    std::vector<Hoist> hoists;
    VRegSet claimed;
    // Same-preheader CSE: a duplicate invariant op (e.g. the `i*n` recomputed
    // for both the load AND the store of `C[i*n+j]`) reuses the first hoist
    // instead of consuming a second register — its uses are rewritten to the
    // canonical def. This is what lets the matmul fit the budget AND lets LSR
    // fold the store too. Key = (op,rs1,rs2,rs3,imm,disp,scale,size) under the
    // SAME target preheader; SSA makes vreg-equal inputs value-equal.
    std::unordered_map<VNKey, VReg, VNKeyHash> sigToDef;
    VRegToVReg rewrite;   // duplicate def -> canonical def

    // Per-loop GPR peak (pre-hoist). Hoisting to loop L_out makes the value live
    // across L_out, so the pressure cost lands on L_out — gate on its peak.
    FlatMap<LoopInfo*, int> peakOf;
    for (LoopInfo* L : loops) peakOf[L] = peakGprOf(L);
    FlatMap<LoopInfo*, int> hoistedOf;   // per-target-loop accepted count

    for (LoopInfo* L : loops) {
        if (!loopEntryPred(L)) continue;
        for (CFGBlock* B : L->blocks) {
            if (!B->reachable || !B->irBlock) continue;
            if (B->loop != L) continue;   // visit each op under its INNERMOST loop once
            for (auto& in : B->irBlock->instructions) {
                if (in.op == OpRegistry::NOP || !isHoistableArith(in.op)) continue;
                VReg d = InstrAccess::getDef(in);
                if (d == NO_REG || InstrAccess::isXmmVirtual(d, fn) || InstrAccess::isMaskVirtual(d, fn) ||
                    claimed.count(d))
                    continue;
                // Pure-SSA only: def + all operands VIRTUAL. A physreg is not
                // SSA (redefined at each reuse), so hoisting an op that defines
                // or reads one is unsound — its value isn't pinned by the name.
                if (x64::isPhysicalIndex(d)) continue;
                // "virtual or NO_REG" == not a physical reg.
                if (x64::isPhysicalIndex(in.rs1) || x64::isPhysicalIndex(in.rs2) ||
                    x64::isPhysicalIndex(in.rs3)) continue;
                if (!invInL(in, L)) continue;
                // Multi-level: hoist to the OUTERMOST loop where the op is still
                // invariant, so `i*n` (invariant in both the k- and j-loops)
                // lands ONCE at the k-loop preheader and the k-loop's A[i*n+k]
                // and the j-loop's C[i*n+j] share it — no double-hoist.
                LoopInfo* Lout = L;
                while (Lout->parent && loopEntryPred(Lout->parent) && invInL(in, Lout->parent))
                    Lout = Lout->parent;
                CFGBlock* ph = loopEntryPred(Lout);
                if (!ph || !ph->irBlock) continue;
                // Dedup at the target preheader (collapses the cross-level twins).
                VNKey sig = vnKeyOf(ph, in);
                auto sit = sigToDef.find(sig);
                if (sit != sigToDef.end()) {
                    rewrite[d] = sit->second;
                    claimed.insert(d);
                    continue;
                }
                // Cost-aware pressure gate. An EXPENSIVE op (IMUL ~3 cyc) saved
                // per inner-loop iteration outweighs the single spill that
                // hoisting it past the budget may cost — Belady spills the
                // furthest-use (cold) value, not the hot index, so the reload
                // lands outside the hot loop. So expensive ops hoist EVEN over
                // budget; cheap ops (ADD/SUB/SHL/LEA ~1 cyc == a reload) stay
                // gated — not worth a spill. Measured: hoisting IMULs over
                // budget gives inter_unroll4 +9.6%, tiled +32.6%; gating them
                // leaves that on the table. (PHORM_INVHOIST_NOGATE forces ALL.)
                const bool expensive = (in.op == Op::IMUL_RR || in.op == Op::IMUL_RI);
                int& hoisted = hoistedOf[Lout];
                // Expensive ops (IMUL) may hoist a BOUNDED few slots over the k
                // budget: the first over-budget hoists evict only cold
                // (loop-dead-but-live-across) values via Belady, so the reload
                // lands outside the hot loop and the saved ~3-cyc IMUL/iteration
                // wins. But it is not free unboundedly — once the cold values run
                // out each further hoist forces a loop-LIVE spill, and enough of
                // them push the hot body itself past k (a pathological loop with
                // many invariant IMULs would then spill itself into a slowdown).
                // Cap the over-budget allowance. matmul needs ≤2 (i*n, k*n), so
                // the margin preserves the real win (inter_unroll4 +9.6%, tiled
                // +32.6%) while bounding the worst case. Cheap ops get no margin.
                constexpr int kExpensiveOverBudget = 4;
                const int budget = kGpr + (expensive ? kExpensiveOverBudget : 0);
                if (peakOf[Lout] + hoisted >= budget &&
                    !kInvhoistNogate) {
                    CFG_DEBUG_PRINT("InvHoist",
                        "%s: SKIP %s v%d at d%d (peak=%d + hoisted=%d >= budget=%d, k=%d)\n",
                        fn->name.c_str(), opToString(in.op), (int)d.num(), (int)Lout->depth(),
                        peakOf[Lout], hoisted, budget, kGpr);
                    continue;
                }
                claimed.insert(d);
                hoists.push_back({ph, in});
                sigToDef[sig] = d;
                ++hoisted;
                CFG_DEBUG_PRINT("InvHoist",
                    "%s: hoist %s v%d to d%d preheader (peak=%d k=%d hoisted=%d)\n",
                    fn->name.c_str(), opToString(in.op), (int)d.num(), (int)Lout->depth(),
                    peakOf[Lout], kGpr, hoisted);
            }
        }
    }
    if (hoists.empty()) return 0;

    // Rewrite every use of a deduplicated def to its canonical hoisted def, chasing
    // chains in case a canonical was itself rewritten (the shared walk; a cycle throws).
    applyUseRenames(cfg, rewrite);

    nopClaimedDefs(cfg, claimed);
    for (auto& h : hoists) {
        auto& pre = h.ph->irBlock->instructions;
        pre.insert(pre.begin() + insertPosBeforeTerminators(pre), h.insn);
    }
    return hoists.size();
}

// CSE companion to A (post-lowering SSA value numbering): dedup
// identical PURE ops WITHIN a block. The high-level CSE runs pre-lowering and
// can't see post-lowering address arithmetic, so `C[i*n+j] = C[i*n+j] + ...`
// recomputes the `i*n + j` index for both the load AND the store. After A's
// invariant-dedup makes both ADDs reference the SAME hoisted `i*n`, they become
// identical (`ADD i*n, j`); collapsing them to one `idx` is what lets LSR fold
// (its `usesInLoop(inv)==1` gate needs the invariant used by a single index
// ADD). Pure ⇒ value is a function of its SSA operands only; identical
// (op, operands) ⇒ identical value, and an earlier op in the same block always
// dominates a later one. Within-block only (the duplicate address is in
// one block). Collect-then-apply.
static size_t cseIdenticalPureOps(CFG& cfg, AnalysisManager& am) {
    (void)am;
    Function* fn = cfg.function;
    if (!fn) return 0;

    // MOVX_RR is deliberately NOT among these. It is a pure function of its
    // operand and VNKey now carries flags so a sext could never merge
    // with a zext -- but CSE'ing two widens of one index gives the
    // result multiple uses, and foldAddressModes' single-use walk then
    // stops folding the address. Measured net LOSS on hmap (11 -> 12).
    auto isPureCseable = isAddressArithOp;

    VRegToVReg rewrite;   // duplicate def -> canonical def
    auto canon = [&](VReg v) {
        int guard = 0;
        auto it = rewrite.find(v);
        while (it != rewrite.end() && guard++ < 64) { v = it->second; it = rewrite.find(v); }
        return v;
    };

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        std::unordered_map<VNKey, VReg, VNKeyHash> seen;   // block-local value numbers
        for (auto& in : blk->irBlock->instructions) {
            // Canonicalize operands first so a CSE'd input lets dependent ops match.
            if (in.rs1 != NO_REG && rewrite.count(in.rs1)) in.rs1 = canon(in.rs1);
            if (in.rs2 != NO_REG && rewrite.count(in.rs2)) in.rs2 = canon(in.rs2);
            if (in.rs3 != NO_REG && rewrite.count(in.rs3)) in.rs3 = canon(in.rs3);
            if (in.op == OpRegistry::NOP || !isPureCseable(in.op)) continue;
            VReg d = InstrAccess::getDef(in);
            // ONLY pure-SSA ops: the DEF and every register OPERAND must be a
            // VIRTUAL reg (>= NUM_GPRS). A physreg is not SSA — it is redefined
            // at each reuse, so neither its name as a def (CSE-ing "uses of Rk"
            // across redefinitions) nor as an operand (two same-named ops may
            // read different values) is sound. The array a[b[1]] miscompile was
            // R10 (a physreg LEA def) remapped to two different slot LEAs.
            if (d == NO_REG || x64::isPhysicalIndex(d) || InstrAccess::isXmmVirtual(d, fn))
                continue;
            // "virtual or NO_REG" == not a physical reg.
            if (x64::isPhysicalIndex(in.rs1) || x64::isPhysicalIndex(in.rs2) ||
                x64::isPhysicalIndex(in.rs3))
                continue;
            VNKey sig = vnKeyOf(nullptr, in);
            auto it = seen.find(sig);
            if (it != seen.end()) {
                rewrite[d] = it->second;   // identical earlier op dominates → CSE
            } else {
                seen[sig] = d;
            }
        }
    }
    if (rewrite.empty()) return 0;

    // Apply: rewrite every remaining use of a CSE'd def, then NOP its definition.
    applyUseRenames(cfg, rewrite);
    size_t n = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions) {
            VReg d = InstrAccess::getDef(in);
            if (d != NO_REG && rewrite.count(d) && !InstrAccess::isRdUse(in.op)) {
                in = Instr::nop();
                ++n;
            }
        }
    }
    return n;
}

// One IV's widening, staged by walkIvUses before anything is edited: the ops that become
// 64-bit, the extensions that become identities (each with the value its uses rewire to),
// and what the walk found.
struct IvWidenPlan {
    std::vector<Instruction*> widenTo64;                     // ops -> size 8
    std::vector<std::pair<Instruction*, VReg>> extDeletes;   // MOVX -> replace rd w/ src
    bool safe = true, sawExt = false;
    // Every extension deleted must be a SIGN extension for the no-nonNeg
    // path; a zero extension of a possibly-negative IV is a DIFFERENT
    // value, so deleting it would miscompile.
    bool allExtsSigned = true;
};

// What walkIvUses proves a derived sum with: SCEV's range of its exact value, and the
// guards that dominate it (the dominator tree current).
struct IvSumProofs {
    const Function& fn;
    ScalarEvolution& sev;
    const DefInstrMap& defIns;
    const DefBlockMap& defBlk;
    const SignedGuardIndex& guards;
};

// Walk the IV value + the sums derived from it; stage edits; bail on any
// unsafe use. `advRd` is the increment's result, `ivBytes` the IV's width.
//
// A sum joins the widened chain only with its OWN proof. The IV's no-wrap proof covers the
// IV: `iv + c`, `iv + other` and every sum built on those is a separate add at the IV's
// width, which wraps at its own value (`s = s + k` sixty-four times is 64k, past INT_MAX
// from k = 33554401), and computed at 64 bits it differs from its sign extension by 2^32
// from there. An index is no exception: a wrapped index is a defined, negative one.
static void walkIvUses(const LoopIV& iv, VReg advRd, uint8_t ivBytes, SsaUseMap& usesOf,
                       const IvSumProofs& pf, IvWidenPlan& p) {
        auto& [widenTo64, extDeletes, safe, sawExt, allExtsSigned] = p;
        ScalarEvolution& sev = pf.sev;
        auto isNonNeg = [&](VReg v) { return sev.isKnownNonNegative(sev.getSCEV(v)); };
        // What shows the sum `U` forms on chain value `x` (plus the constant `c`, 0 for a
        // register sum) does not wrap, or nullptr: its exact range, or for a constant offset
        // a guard that dominates it. The width it wraps at is ITS OWN where that is narrower
        // than the IV's: `int(i) + 1` on a 64-bit counter, or `i + j` on a counter an
        // earlier run already widened, is a 4-byte add whatever the IV is now, and "the IV
        // is full width" said of it widened a sum that wraps (the 64-bit counter's
        // `int(i) + 1` past 2^31 came out as `i + 1`).
        auto sumProof = [&](const Instruction* U, VReg x, int64_t c) -> const char* {
            const uint8_t sumBytes = std::min<uint8_t>(U->size ? U->size : 8, ivBytes);
            if (sumBytes >= 8) return "the IV is full width";
            if (sev.valueFits(sev.getSCEV(U->rd), sumBytes, true)) return "its range fits";
            const int64_t typeMax = (int64_t(1) << (8 * sumBytes - 1)) - 1;
            auto at = pf.defBlk.find(U->rd);
            if (c == 0 || c > typeMax || c < -typeMax || at == pf.defBlk.end()) return nullptr;
            if (c > 0)
                return provenSignedHeadroom(pf.fn, at->second, x, sumBytes, c, pf.defIns, pf.defBlk, pf.guards)
                           ? "a guard leaves the headroom" : nullptr;
            return provenSignedAtLeast(pf.fn, at->second, x, sumBytes, -typeMax - 1 - c, pf.defIns, pf.defBlk,
                                       pf.guards)
                       ? "a guard gives the floor" : nullptr;
        };
        // A NARROW user reads only the IV's low `ivBytes`, which widening leaves exactly
        // as they were (the IV does not wrap) -- LLVM WidenIV's truncate for a narrow use,
        // free here because a sized op reads its register's low bytes. Not followed: its
        // result is its own narrow value, not the IV (`s = s + i` beside `a[i]`).
        static const bool narrowUseOn = kIvWidenNarrowUse.asBool();
        auto narrowUse = [&](const Instruction* U, VReg v) {
            return narrowUseOn && InstrAccess::readsAtMostBytes(*U, v, ivBytes);
        };
        VRegSet W{iv.phiResult, advRd};
        std::vector<VReg> work{iv.phiResult, advRd};
        VRegSet seen{iv.phiResult, advRd};
        // A chain value's constant distance from the IV, where that is what it is.
        VRegMap<int64_t> netOf{{iv.phiResult, 0}};
        // A value on the chain, for the traces: what it is and its recurrence.
        auto fact = [&](VReg d) {
            return std::string(d == iv.phiResult ? "the IV" : d == advRd ? "the increment" : "a proven sum") +
                   " " + sev.str(sev.getSCEV(d));
        };
        // A use the chain cannot carry on. One that reads only the IV's own bytes stays as it
        // is and the walk goes on (true); any other leaves the IV narrow.
        auto keepNarrow = [&](const Instruction* U, VReg v, const char* why) {
            if (narrowUse(U, v)) {
                CFG_DEBUG_PRINT("IndVars", "  narrow use of v%u kept narrow (%s): %s\n", v.num(), why,
                                renderInstr(*U).c_str());
                return true;
            }
            CFG_DEBUG_PRINT("IndVars", "  bail widening v%u (%s): %s\n", v.num(), why, renderInstr(*U).c_str());
            safe = false;
            return false;
        };

        while (safe && !work.empty()) {
            VReg v = work.back(); work.pop_back();
            auto uit = usesOf.find(v);
            if (uit == usesOf.end()) continue;
            for (Instruction* U : uit->second) {
                Op op = U->op;
                // A NOP is a deleted instruction (an earlier IV's widen overwrites
                // its removed extensions in place with Instr::nop()).
                // `usesOf` is built once up front and never refreshed, so a LATER
                // IV's walk can find one of those now-NOP entries -- it uses/defines
                // nothing, so skip it rather than bail. (Without this, widening the
                // 2nd coupled IV of a nest -- strfind's `j` -- aborts on a stale NOP
                // left by the 1st IV's widen, so `j` never widens.)
                if (op == OpRegistry::NOP) continue;
                if ((op == Op::ADD_RI || op == Op::SUB_RI) && U->rs1 == v && U->rd == advRd) {
                    widenTo64.push_back(U);                      // the increment
                    continue;
                }
                if (op == Op::MOVX_RR && U->rs1 == v && x64::isVirtualReg(U->rd)) {
                    // A proven sum equals its SIGN extension. Its zero extension is that
                    // only where it is also non-negative (`iv - c` need not be).
                    if (v != iv.phiResult && v != advRd && !U->hasFlag(FLAG_SIGNED) && !isNonNeg(v)) {
                        CFG_DEBUG_PRINT("IndVars", "  ext kept, a zero extension of a sum not known non-negative: %s\n",
                                        renderInstr(*U).c_str());
                        continue;
                    }
                    // An extension FROM FEWER BYTES THAN THE IV HAS is no widening of it: it
                    // reads the IV's low part (`int(i)` of a 64-bit counter), and is the IV
                    // only where every value the IV takes fits that part. Taken for an
                    // identity unasked, a 64-bit counter past 2^31 was summed as itself where
                    // the source sums its low half.
                    auto narrowReadKept = [&](const Instruction* X) {
                        const uint8_t from = X->extendSourceBytes();
                        if (from >= ivBytes) return false;
                        const ScevRange r = sev.getRange(sev.getSCEV(v));
                        const bool sgn = X->hasFlag(FLAG_SIGNED);
                        const int bits = 8 * from;
                        const int64_t lo = sgn ? -(int64_t(1) << (bits - 1)) : 0;
                        const int64_t hi = sgn ? (int64_t(1) << (bits - 1)) - 1 : (int64_t(1) << bits) - 1;
                        if (!r.full && r.lo >= lo && r.hi <= hi) return false;
                        CFG_DEBUG_PRINT("IndVars", "  ext kept, a %d-byte read of a %d-byte IV not proven to fit it: %s (%s)\n",
                                        static_cast<int>(from), static_cast<int>(ivBytes), renderInstr(*X).c_str(),
                                        r.full ? "no range" : ("[" + std::to_string(r.lo) + ", " + std::to_string(r.hi) + "]").c_str());
                        return true;
                    };
                    if (narrowReadKept(U)) continue;
                    CFG_DEBUG_PRINT("IndVars", "  ext staged for deletion: %s, of %s\n",
                                    renderInstr(*U).c_str(), fact(v).c_str());
                    extDeletes.push_back({U, v});                // 32->64 ext -> identity
                    sawExt = true;
                    if (!U->hasFlag(FLAG_SIGNED)) allExtsSigned = false;
                    // Follow a CHAINED extension (`movx X,iv ; movx Y,X`), and
                    // ONLY that. Deleting the first link rewires its uses to the
                    // IV, so a second extension stacked on it becomes a pure
                    // sext(trunc) of an already-64-bit value that nothing else
                    // removes. It also splits the address operands of two
                    // identical loads -- one indexes the IV, the other the
                    // leftover extension -- which is enough to stop load-CSE
                    // collapsing them, so qsort's swap path re-loads the a[j]
                    // the loop header already had in hand.
                    //
                    // Deliberately NOT a general `work.push_back(U->rd)`: the
                    // extension's result is what feeds ADDRESSES, and the walk
                    // has no branch for a memory operand's index slot, so
                    // widening the set that way just bails on the first load.
                    for (size_t ci = 0; ci < extDeletes.size(); ++ci) {
                        auto cit = usesOf.find(extDeletes[ci].first->rd);
                        if (cit == usesOf.end()) continue;
                        for (Instruction* C : cit->second) {
                            if (C->op != Op::MOVX_RR || C->rs1 != extDeletes[ci].first->rd ||
                                !x64::isVirtualReg(C->rd))
                                continue;
                            bool known = false;
                            for (auto& ed : extDeletes) if (ed.first == C) { known = true; break; }
                            if (known || narrowReadKept(C)) continue;
                            extDeletes.push_back({C, v});
                            if (!C->hasFlag(FLAG_SIGNED)) allExtsSigned = false;
                        }
                    }
                    continue;
                }
                if (op == Op::ADD_RR && (U->rs1 == v || U->rs2 == v)) {
                    VReg other = (U->rs1 == v) ? U->rs2 : U->rs1;
                    if (!W.count(other) && !isNonNeg(other)) {
                        if (keepNarrow(U, v, "its other operand is off the chain and not known non-negative")) continue;
                        break;
                    }
                    const char* proof = sumProof(U, v, 0);
                    if (!proof) {
                        if (keepNarrow(U, v, "its sum is not known to fit")) continue;
                        break;
                    }
                    CFG_DEBUG_PRINT("IndVars", "  sum staged for widening: %s (other operand v%u %s; %s): %s\n",
                                    renderInstr(*U).c_str(), other.num(),
                                    W.count(other) ? "on the chain" : "known non-negative", proof,
                                    fact(U->rd).c_str());
                    widenTo64.push_back(U);                      // `i + j`
                    if (x64::isVirtualReg(U->rd) && seen.insert(U->rd).second) { W.insert(U->rd); work.push_back(U->rd); }
                    continue;
                }
                static const bool ivWidenSub = kIvWidenSub.asBool();
                if ((op == Op::ADD_RI || (op == Op::SUB_RI && ivWidenSub)) && U->rs1 == v) {
                    // `iv + const` / `iv - const` disp peel, where the offset value
                    // itself is proven not to wrap (sumProof): under a non-negative
                    // IV `iv - c` lies in [-c, iv], which its range shows; `iv + c`
                    // needs the bound's headroom, from the range or a guard.
                    //
                    // Without it, ONE subtract use (`dst[i] = dst[i-1] + src[i]`) makes the
                    // pass bail(unrecognized-use), the IV stays 32-bit, and every access
                    // then needs its own sign-extension -- which emitCallReturnExtension
                    // performs IN PLACE, dragging the extension into the loop-carried
                    // chain. gcc widens the IV once and keeps a single 64-bit index with
                    // no per-access extension at all; that is the shape this recovers.
                    //
                    // The offset is proven as the NET one from the IV where the chain so
                    // far is constants: `(i + 7) - 1` is `i + 6`, which the guard that
                    // proved `i + 7` proves, where `x - 1` of an `x` nothing bounds below
                    // is not provable at all.
                    const bool sized = U->imm >= -INT32_MAX && U->imm <= INT32_MAX;
                    const int64_t c = op == Op::ADD_RI ? U->imm : -U->imm;
                    const auto base = netOf.find(v);
                    const bool haveNet = sized && base != netOf.end();
                    const int64_t net = haveNet ? base->second + c : 0;
                    const char* proof = !sized ? nullptr
                                      : haveNet && net == 0 ? "it is the IV's own value"
                                      : haveNet ? sumProof(U, iv.phiResult, net)
                                      : sumProof(U, v, c);
                    if (!proof) {
                        if (keepNarrow(U, v, "its offset value is not known to fit")) continue;
                        break;
                    }
                    CFG_DEBUG_PRINT("IndVars", "  constant offset staged for widening: %s (net %s%lld from the IV; %s): %s\n",
                                    renderInstr(*U).c_str(), haveNet ? "" : "unknown, step ",
                                    (long long)(haveNet ? net : c), proof, fact(U->rd).c_str());
                    widenTo64.push_back(U);
                    if (x64::isVirtualReg(U->rd) && seen.insert(U->rd).second) {
                        W.insert(U->rd);
                        work.push_back(U->rd);
                        if (haveNet) netOf[U->rd] = net;
                    }
                    continue;
                }
                if (op == Op::CMP_RR || op == Op::CMP_RI) continue;   // ordered/eq test on low bits
                if (op == OpRegistry::PHI) continue;                  // in-range value flows unchanged
                if (InstrAccess::copySource(*U) == v && x64::isVirtualReg(U->rd)) {
                    if (seen.insert(U->rd).second) {
                        W.insert(U->rd);
                        work.push_back(U->rd);
                        if (const auto base = netOf.find(v); base != netOf.end()) netOf[U->rd] = base->second;
                    }
                    continue;
                }
                if (keepNarrow(U, v, "an unrecognized use")) continue;
                break;
            }
        }
}

// The increment may sit on the EXTENDED value rather than on the phi:
//     movx vE, vPhi ; ... ; mov vC, vE ; add vC', 1 ; -> back edge
// IRGen widens the IV once for the subscript and the `+ 1` is then
// computed from that same widened value (their low 32 bits agree), which
// is a perfectly good rewrite that happens to put the advance outside the
// phi's direct uses. The walk cannot reach it: it refuses to follow
// an extension's result, because that result is what feeds ADDRESSES and
// it has no branch for a memory operand's index slot.
//
// So follow the cycle here instead, restricted to REGISTER COPIES and the
// advance itself. That restriction is what makes it safe to do at all --
// it never steps into a memory operand, so it cannot hit the bail the
// general walk was avoiding. Everything on the path is widened with the
// rest of the cycle; the extensions feeding it are deleted and their
// uses rewired to the (now 64-bit) phi, so the copies carry a full value.
//
// Without this, every loop of this shape reported "increment stays
// narrow" and kept its per-iteration `movx` -- which is every loop TRE
// manufactures (tre_walk / tre_horner / tre_fact / tre_sum).
static void followAdvanceCycle(Instruction& advI, VReg phiResult, SsaUseMap& usesOf,
                               IvWidenPlan& p) {
            auto& [widenTo64, extDeletes, safe, sawExt, allExtsSigned] = p;
            VRegSet cyc;
            std::vector<VReg> cwork;
            for (auto& [E, src] : extDeletes) {
                (void)src;
                if (x64::isVirtualReg(E->rd) && cyc.insert(E->rd).second) cwork.push_back(E->rd);
            }
            std::vector<Instruction*> cycleOps;
            bool reachedAdvance = false;
            while (!cwork.empty()) {
                VReg cv = cwork.back(); cwork.pop_back();
                auto cit = usesOf.find(cv);
                if (cit == usesOf.end()) continue;
                for (Instruction* U : cit->second) {
                    if (U == &advI) { reachedAdvance = true; cycleOps.push_back(U); continue; }
                    // A phi whose every input is already on the chain merges copies of one
                    // value -- a short-circuit condition's join (`a || b || c` each passing
                    // the widened index on), which SSA loop rotation leaves in front of the
                    // advance. It carries the same value on, as a copy does; it is visited
                    // once per input reaching the chain, and passes on the last.
                    if (U->op == OpRegistry::PHI && x64::isVirtualReg(U->rd)) {
                        bool all = !U->callArgs.empty();
                        for (VReg a : U->callArgs) all = all && cyc.count(a) != 0;
                        if (all && cyc.insert(U->rd).second) cwork.push_back(U->rd);
                        continue;
                    }
                    if ((U->op != Op::MOV_RR && U->op != Op::COPY) || U->rs1 != cv ||
                        !x64::isVirtualReg(U->rd))
                        continue;                    // not a copy: leave it alone
                    if (!cyc.insert(U->rd).second) continue;
                    cycleOps.push_back(U);
                    cwork.push_back(U->rd);
                }
            }
            // Only adopt the path when it actually closes on the advance --
            // widening a copy chain that goes somewhere else would resize
            // instructions for no reason.
            if (reachedAdvance) {
                for (Instruction* I : cycleOps) widenTo64.push_back(I);
                CFG_DEBUG_PRINT("IndVars",
                    "  v%u: advance reached through the extended value (%zu cycle op(s) widened)\n",
                    phiResult.num(), cycleOps.size());
            }
}

// Could walkIvUses meet an extension of `iv`, whatever SCEV proves of the values between? It
// follows sums, constant offsets and copies from the phi and the increment, so without an
// extension on one of those the IV has nothing to widen for.
static bool ivReachesExtension(const LoopIV& iv, VReg advRd, const SsaUseMap& usesOf) {
    std::vector<VReg> work{iv.phiResult, advRd};
    VRegSet seen{iv.phiResult, advRd};
    while (!work.empty()) {
        const VReg v = work.back();
        work.pop_back();
        auto uit = usesOf.find(v);
        if (uit == usesOf.end()) continue;
        for (const Instruction* U : uit->second) {
            if (U->op == Op::MOVX_RR && U->rs1 == v) return true;
            const bool carries = U->op == Op::ADD_RR || U->op == Op::ADD_RI || U->op == Op::SUB_RI ||
                                 InstrAccess::copySource(*U) == v;
            if (carries && x64::isVirtualReg(U->rd) && seen.insert(U->rd).second) work.push_back(U->rd);
        }
    }
    return false;
}

// The real incremented value of `iv`: the ADD's result (iv.stepped may be a MOVX of it -- a
// narrow IV carried as a widened value in the cycle). NO_REG when the increment is not known.
static VReg ivAdvanceResult(const LoopIV& iv) {
    if (!iv.advance || !iv.advance->irBlock || iv.advanceIdx < 0 ||
        static_cast<size_t>(iv.advanceIdx) >= iv.advance->irBlock->instructions.size())
        return NO_REG;
    return iv.advance->irBlock->instructions[static_cast<size_t>(iv.advanceIdx)].rd;
}

// SEED the widened chain in the preheader, BEFORE any mutation, so
// every bail here leaves the IR untouched. False when it bails.
//
// The phi's preheader-edge value is the chain's ONLY entry point, and
// nothing guarantees its upper 32 bits are clean: an `int` parameter
// arrives with them undefined. Widening the chain to 64-bit while
// deleting the in-loop extensions would then feed that garbage straight
// into an address. One extension here is what MAKES the deleted ones
// redundant -- and it is exactly the single pre-loop `movsxd` clang
// emits before incrementing in 64-bit.
//
// Sign extension is right for BOTH accept paths: under allExtsSigned it
// is the value every use already wanted, and a proven-nonNeg IV lives in
// [0, INT_MAX] where sext == zext.
static bool seedWideIv(const LoopIV& iv, ScalarEvolution& sev, VRegMinter& minter,
                       std::vector<std::pair<BasicBlock*, Instruction>>& seeds) {
        CFGBlock* preheader = nullptr;
        bool onePre = true;
        if (iv.header) {
            for (CFGBlock* p : iv.header->predecessors) {
                if (iv.loop && iv.loop->contains(p)) continue;   // back edge
                if (preheader) { onePre = false; break; }
                preheader = p;
            }
        }
        if (!onePre || !preheader || !preheader->irBlock || !iv.header->irBlock ||
            iv.phiIdx < 0 ||
            static_cast<size_t>(iv.phiIdx) >= iv.header->irBlock->instructions.size()) {
            CFG_DEBUG_PRINT("IndVars", "  skip v%u: no single preheader to seed the wide IV\n",
                iv.phiResult.num());
            return false;
        }
        Instruction& phi = iv.header->irBlock->instructions[static_cast<size_t>(iv.phiIdx)];
        const int preIdx = cfgPredSlot(iv.header, preheader);
        const VReg ivEntry = phi.op == OpRegistry::PHI ? cfgPhiArgFrom(phi, iv.header, preheader) : NO_REG;
        if (ivEntry == NO_REG) {
            CFG_DEBUG_PRINT("IndVars", "  skip v%u: cannot locate the phi's preheader input\n",
                iv.phiResult.num());
            return false;
        }

        Instruction seed;
        seed.op   = Op::MOVX_RR;
        // Class stated outright as 8 bytes, because this seed EXISTS to widen the
        // value to 64 bits (widenTo64 forces size 8 on the rest of the web).
        // `setVRegClass` drops the sign bit at the full register width, so this is
        // exactly the {8, false} default, stated rather than left implied.
        seed.rd   = minter.mint(8, /*isSigned=*/false);
        seed.rs1  = ivEntry;
        // A MOVX_RR's size is its SOURCE width: this sign-extends the 32-bit IV (movsxd);
        // the interpreter would read size 8 as the identity.
        seed.size = 4;
        seed.setFlag(FLAG_SIGNED);
        // A CONSTANT entry is seeded as the constant itself, at 64 bits. An extension of it
        // is the same value, but one the unroller (which runs after the pre-unroll widen)
        // reads as a runtime init: a vector loop's `0` start hid its exact trip count, and a
        // 20-step sum took a runtime U = 8 and a peeled remainder where U = 5 divides it.
        if (const Scev* e = sev.getSCEV(ivEntry); ScalarEvolution::isConstant(e)) {
            seed.op = Op::MOV_RI;
            seed.rs1 = NO_REG;
            seed.imm = static_cast<int32_t>(e->constVal);   // what the sign extension yields
            seed.size = 8;
            seed.clearFlag(FLAG_SIGNED);
        }
        // Name the block this seed lands in and the phi it feeds. A seed in the
        // WRONG preheader (an outer loop's, not this IV's) is live across every
        // loop in between, and nothing downstream can tell that from a correct
        // one -- it is just a value that happens to be live a long way.
        CFG_DEBUG_PRINT("IndVars",
            "  seed %s -> %s depth=%zu  for phi v%u in %s "
            "depth=%zu\n",
            renderInstr(seed).c_str(), blockId(preheader).c_str(),
            LoopAnalysis::loopDepth(preheader), iv.phiResult.num(),
            blockId(iv.header).c_str(), LoopAnalysis::loopDepth(iv.header));
        // Inserted after the last IV: `usesOf`, `widenTo64` and `extDeletes` point
        // into the blocks, and a nest's inner preheader is an outer loop's body --
        // an insert that grows its vector there leaves every one of them dangling.
        seeds.push_back({preheader->irBlock, seed});
        phi.callArgs[static_cast<size_t>(preIdx)] = seed.rd;
        return true;
}

// IndVarSimplify: widen a narrow
// (`int`) affine IV to native (64-bit) width so its address-index uses need no
// per-iteration 32->64 extension -- the clang `rsi=j` shape. Runs BEFORE LSR, which
// then hoists `base+inv` on the now-64-bit `i+j` to reach `[nb + j]`.
//
// Widen ONLY under a no-overflow proof: the candidate is a NON-NEGATIVE affine IV
// (const init >= 0) with unit step and an `int`-typed (32-bit signed) bound, so
// its value stays in [0, INT_MAX]. Then every extension of it (sext OR zext) equals
// the value, so deleting the extension and using the 64-bit value directly is
// correct regardless of extension kind. Widen only when EVERY use is a safe sink
// (the increment, a MOVX that becomes identity, a sum or constant offset proven not to
// wrap on its own, an ordered CMP, the phi, a copy, or a use that reads only the IV's
// own bytes); ANY other use leaves the IV narrow (all-or-nothing per IV). Flag-gated
// (PHORM_INDVARS); live-out is safe here because an in-range value
// reads identically at 32 and 64 bits (no wrap observable without leaving int).
// `scope`: every loop, or the vector loops only (the run ahead of the unroller, LoopScope).
static size_t widenAffineIVs(CFG& cfg, AnalysisManager& am, LoopScope scope) {
    static const bool kW = kIndvars.asBool();
    if (!kW) return 0;
    Function* fn = cfg.function;
    if (!fn) return 0;
    am.getResult<LoopAnalysis>(cfg);

    // Every affine IV across all loops (collectAffineIVs = the shared IR-STRUCTURE
    // recognizer: gives the phi + increment site the rewrite walks; the proof is
    // SCEV's).
    //
    // COLLECTED BEFORE any SCEV, so a function with nothing to widen pays none.
    // The freeze below walks EVERY DEF IN THE FUNCTION, and SCEV
    // expression size is unbounded (getMul distributes a constant over a flattened
    // Add, so a value at arithmetic depth d can carry 2^d operands): a loop-free
    // 380-line function took 12.8s at depth 8 and failed with `bad allocation` at
    // depth 10. Collecting first is safe because collectAffineIVs only READS IR
    // structure; the freeze still happens before any mutation.
    std::vector<LoopIV> allIVs;
    for (auto& Lp : cfg.loops) {
        if (!inLoopScope(Lp.get(), scope)) continue;
        std::vector<LoopIV> ivs;
        collectAffineIVs(cfg, Lp.get(), ivs);
        CFG_DEBUG_PRINT("IndVars", "%s: loop@%s -> %zu affine IV(s)\n", fn->name.c_str(),
            blockId(Lp->header).c_str(), ivs.size());
        for (LoopIV& iv : ivs) allIVs.push_back(iv);
    }
    if (allIVs.empty()) return 0;

    // Function-wide use map (strict SSA) -- the rewrite walks uses; defs come from
    // SCEV. Built only once there is an IV to walk.
    SsaUseMap usesOf = buildSsaUseMap(cfg);
    std::erase_if(allIVs, [&](const LoopIV& iv) {
        const VReg advRd = ivAdvanceResult(iv);
        if (advRd != NO_REG && ivReachesExtension(iv, advRd, usesOf)) return false;
        CFG_DEBUG_PRINT("IndVars", "  skip v%u: no extension of it to delete\n", iv.phiResult.num());
        return true;
    });
    if (allIVs.empty()) return 0;

    // Widen-safety PROOFS route through SCEV: a widen-safe
    // IV is a proven no-wrap, non-negative affine recurrence; an address ADD's
    // other operand must likewise be provably non-negative. This function keeps
    // only the mechanical IR rewrite; ScalarEvolution also proves the
    // symbolic-int-bound `while (j < nlen)` shape.
    auto sev = am.getResult<ScalarEvolutionAnalysis>(cfg);

    // Freeze the SCEV memo at the pre-widening IR, ahead of the first edit: per-IV proofs must
    // reflect the original recurrences even as this pass mutates op sizes / deletes extensions.
    bool frozen = false;
    auto freezeScev = [&]() {
        if (frozen) return;
        frozen = true;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (auto& I : blk->irBlock->instructions) {
                VReg d = InstrAccess::getDef(I);
                if (d != NO_REG) (void)sev->getSCEV(d);
            }
        }
    };

    // What a derived sum is proven with. The maps name instructions and blocks, which the
    // edits below change in place and never move (the seeds go in after the last IV).
    am.getResult<DominanceAnalysis>(cfg);
    const DefInstrMap defIns = buildDefInstrMap(cfg);
    const DefBlockMap defBlk = buildDefBlockMap(cfg);
    const SignedGuardIndex guards =
        buildSignedGuardIndex(*fn, cfg, defIns, narrowParamExtensions(*fn, am.getTypeRegistry()));
    const IvSumProofs proofs{*fn, *sev, defIns, defBlk, guards};

    size_t widened = 0;
    // ONE minter for the pass, seeded once outside the loop. It replaces the
    // hand-rolled clamp-then-bump-frameMaxValueId dance at the seed mint below, and
    // keeps the property that comment was about: the mint comes off the function's
    // own high-water mark, so the new vreg is never ABOVE it -- which would put it
    // outside `vreg_audit`/`region_map`, whose universes are `frameMaxValueId + 1`
    // (12 VERIFY wrong-value/wrong-reaching findings). See vreg_minter.h.
    VRegMinter minter(cfg);
    std::vector<std::pair<BasicBlock*, Instruction>> seeds;   // preheader, its seed
    for (LoopIV& iv : allIVs) {
        // Widen-safety proof (SCEV): a proven no-wrap, non-negative affine
        // recurrence stays in [0, INT_MAX], so sext == zext == value and deleting
        // the per-use extensions is correct regardless of extension kind.
        const Scev* rec = sev->getSCEV(iv.phiResult);
        // NO-WRAP is required. NON-NEGATIVITY is not: it is only the shortcut
        // that makes sext and zext the same value, so an IV whose extensions are
        // ALL sign extensions is widen-safe without it (checked after the walk).
        // Sound because widening rewrites the whole chain to 64-bit, so the
        // extension's source BECOMES a full 64-bit value. Eliding an extension while
        // its source stays narrow (garbage upper bits) would be unsound, and is NOT
        // what this does.
        const bool nonNegProven = sev->isKnownNonNegative(rec);
        if (!ScalarEvolution::isAddRec(rec) || !rec->noWrap) {
            CFG_DEBUG_PRINT("IndVars", "  skip v%u: SCEV not widen-safe (addrec=%d noWrap=%d nonNeg=%d)\n",
                iv.phiResult.num(), (int)ScalarEvolution::isAddRec(rec),
                (int)(rec && rec->noWrap), (int)nonNegProven);
            continue;
        }
        const uint8_t ivBytes = static_cast<uint8_t>(rec->width);

        const VReg advRd = ivAdvanceResult(iv);
        if (advRd == NO_REG) continue;

        IvWidenPlan plan;
        walkIvUses(iv, advRd, ivBytes, usesOf, proofs, plan);
        auto& [widenTo64, extDeletes, safe, sawExt, allExtsSigned] = plan;

        if (!safe || !sawExt) {
            CFG_DEBUG_PRINT("IndVars", "  skip v%u: safe=%d sawExt=%d nOps=%zu\n",
                iv.phiResult.num(), (int)safe, (int)sawExt, widenTo64.size());
            continue;
        }
        // The INCREMENT must end up 64-bit. An empty widenTo64 is not by itself
        // a reason to skip -- an IV that is already 64-bit has nothing to
        // re-size, and the whole payload is deleting its redundant
        // sext(trunc) round-trip (qsort's shape). But widenTo64 is ALSO empty
        // when the increment was never recognised, and then deleting the
        // extensions leaves a NARROW increment feeding a 64-bit compare and
        // address: the IV's upper bits go stale and the loop never terminates
        // (caught as a hang in the bindgen self-test at interp -O0). So test the
        // property that actually matters rather than the count.
        Instruction& advI =
            iv.advance->irBlock->instructions[static_cast<size_t>(iv.advanceIdx)];
        // The increment may sit on the EXTENDED value rather than on the phi
        // (followAdvanceCycle).
        if (advI.size != 8 &&
            std::find(widenTo64.begin(), widenTo64.end(), &advI) == widenTo64.end())
            followAdvanceCycle(advI, iv.phiResult, usesOf, plan);

        const bool advEndsWide =
            advI.size == 8 ||
            std::find(widenTo64.begin(), widenTo64.end(), &advI) != widenTo64.end();
        if (!advEndsWide) {
            CFG_DEBUG_PRINT("IndVars", "  skip v%u: increment stays narrow (size=%u, not widened)\n",
                iv.phiResult.num(), (unsigned)advI.size);
            continue;
        }
        // Without the non-negativity proof, every extension in the chain must be
        // a SIGN extension: sext(iv) is then the value each use already wanted,
        // and under no-wrap sext(iv + 1) == sext(iv) + 1, so the widened 64-bit
        // IV carries exactly it. A zero extension of an IV that may go negative
        // is a different number entirely.
        if (!nonNegProven && !allExtsSigned) {
            CFG_DEBUG_PRINT("IndVars", "  skip v%u: no nonNeg proof and a zero-extend in the chain\n",
                iv.phiResult.num());
            continue;
        }

        // PROFITABILITY: callee-saved sets are byte-identical with the widen off
        // vs on (the wider IV is not pinned to a callee-saved register). The
        // preheader seed (below) is what lets it reach an IV starting from an
        // `int` parameter, which is qsort's partition scan (-3.67%).
        //
        // Known minor defect, not worth a gate: post-extDeletes the extend's
        // dst/src stop coalescing, leaving 3 cold copies on strfind's return
        // paths. They run once per call, so they cannot move wall-clock.
        //
        // No exit-count or trip-count gate, as in both references.
        // LLVM's visitIVCast asks only whether a wide add costs more than a narrow
        // one; gcc's ivopts divides the preheader setup by avg-loop-niter (10 when
        // unknown), so a one-instruction seed rounds to nothing. A data-dependent
        // early exit does not make the seed matter: ws_skip's skip loops -31% and
        // strfind's char-mismatch loop -6.5% once widened.

        freezeScev();
        if (!seedWideIv(iv, *sev, minter, seeds)) continue;

        for (Instruction* I : widenTo64) {
            CFG_DEBUG_PRINT("IndVars", "    widen64 %s\n", renderInstr(*I).c_str());
            I->size = 8;
        }
        for (auto& [E, src] : extDeletes) {
            CFG_DEBUG_PRINT("IndVars", "    ext-delete %s  (uses -> v%u)\n",
                            renderInstr(*E).c_str(), src.num());
            replaceUsesAndNop(E, src, usesOf);
        }
        ++widened;
        CFG_DEBUG_PRINT("IndVars", "%s: widened IV phi=v%u (step=%lld) : %zu op(s) -> 64-bit, "
            "%zu ext(s) removed\n", fn->name.c_str(), iv.phiResult.num(),
            (long long)iv.step, widenTo64.size(), extDeletes.size());
    }
    // Before the terminators, after every other instruction: no IV's phi or advance
    // index moves.
    for (auto& [blk, seed] : seeds) {
        auto& ins = blk->instructions;
        ins.insert(ins.begin() + static_cast<std::ptrdiff_t>(insertPosBeforeTerminators(ins)), seed);
    }
    return widened;
}

// Whether IVOPTS (IndVars' widening and LSR) runs on the vector loops before the unroller
// When it does, the later LSR slot leaves those loops
// as chosen: gcc runs IVOPTS once, on the rolled loop, and never re-prices the unrolled body.
static bool ivoptsBeforeUnroll() {
    static const bool on = kIvoptsBeforeUnroll.asBool();
    return on;
}

// A dead-code sweep, run as the pass `id` names (SsaMidDCE, SsaPostUnrollDCE: where it ran).
static void runDcePass(PassId id, CFG& cfg, AnalysisManager& am) {
    runSsaPass(id, cfg, am, [&]() -> bool { return am.runTransform<DeadCodeElimination>(cfg); });
}

// IndVars' widening as a pipeline pass over `scope`'s loops. True when it widened.
static bool runIndVarWidenPass(CFG& cfg, AnalysisManager& am, LoopScope scope) {
    bool widened = false;
    runSsaPass(PassId::SsaIndVarWiden, cfg, am, [&]() -> bool {
        const size_t n = widenAffineIVs(cfg, am, scope);
        if (n && cfgDebugActive())
            CFG_DEBUG_PRINT("IndVars", "%s: widened %zu affine IV(s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", n);
        widened = n != 0;
        return widened;   // operands/sizes only (Instrs); funnel invalidates
    });
    return widened;
}

// LSR as a pipeline pass over `scope`'s loops. True when it changed one.
static bool runLsrPass(CFG& cfg, AnalysisManager& am, LoopScope scope) {
    bool changed = false;
    runSsaPass(PassId::SsaLoopStrengthReduce, cfg, am, [&]() -> bool {
        const size_t n = runLoopStrengthReduce(cfg, am, scope);
        if (n && cfgDebugActive())
            CFG_DEBUG_PRINT("LSR", "%s: re-indexed %zu mem op(s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", n);
        changed = n != 0;
        return changed;   // operands only (Instrs); funnel invalidates
    });
    return changed;
}

// Constant propagation, then the branches it decided. ConstantPropagation alone folds a
// branch's OPERANDS to constants and leaves the branch standing; collapsing a branch whose
// condition is now known is foldConstantBranches, which is why the post-unroll fixpoint
// runs both. Same CFG invalidation it uses there.
static bool constPropAndFoldBranches(CFG& cfg, AnalysisManager& am) {
    bool changed = am.runTransform<ConstantPropagation>(cfg);
    if (foldConstantBranches(cfg)) {
        changed = true;
        am.invalidate(ChangeKind::Cfg);
        am.getResult<ReachabilityAnalysis>(cfg);
    }
    return changed;
}

// ----------------------------------------------------------------------------
// Loop-guard elimination. Loop rotation clones a loop's entry
// test into a GUARD block that skips the loop when it would run 0 times --
// `[CMP ; Jcc->exit ; jmp->preheader]` (loop_rotation.cpp `apply`). When SCEV
// proves the skip branch is provably never taken (the loop always runs >= 1
// iteration), the guard's skip edge is dead: fold the block to a single
// unconditional `jmp->preheader`, dropping the guard->exit edge and its phi
// inputs. SOUND by construction -- we fold ONLY an edge SCEV proves is never
// taken (isKnownPredicate is conservative: unsure => keep), so this is
// dead-edge elimination scoped to rotation's entry guards, independent of any
// loop semantics. PHORM_SCEV-gated, default-off.
// Reuses foldConstantBranches' phi-snapshot/rebuild pattern (loop_unroll.cpp).
// ----------------------------------------------------------------------------
size_t eliminateLoopGuards(CFG& cfg, AnalysisManager& am) {
    // Cached like every other flag read: a test that needs a different flag value
    // has to set it BEFORE running its code, and must not share a runtime with
    // tests that want the other value.
    static const bool scevOn = kScev.asBool();
    if (!scevOn) return 0;
    Function* fn = cfg.function;
    if (!fn) return 0;
    am.getResult<LoopAnalysis>(cfg);
    auto sev = am.getResult<ScalarEvolutionAnalysis>(cfg);

    // Map the guard's skip-Jcc to the predicate that, if PROVEN, makes the skip
    // edge dead (the negation of "Jcc taken"): CMP rs1,rs2 ; JGE is taken iff
    // rs1>=rs2, so the skip is dead iff rs1<rs2 (SLT). An unsigned Jcc maps to
    // the unsigned predicate, which SCEV proves only over non-negative ranges (a
    // size_t range-for's guard). Non-ordered forms are not folded.
    auto skipDeadPred = [](Op j, ScevPred& out) -> bool {
        switch (j) {
            case Op::X86_JL:  out = ScevPred::SGE; return true;
            case Op::X86_JLE: out = ScevPred::SGT; return true;
            case Op::X86_JG:  out = ScevPred::SLE; return true;
            case Op::X86_JGE: out = ScevPred::SLT; return true;
            case Op::X86_JB:  out = ScevPred::UGE; return true;
            case Op::X86_JBE: out = ScevPred::UGT; return true;
            case Op::X86_JA:  out = ScevPred::ULE; return true;
            case Op::X86_JAE: out = ScevPred::ULT; return true;
            case Op::X86_JE:  out = ScevPred::NE;  return true;
            case Op::X86_JNE: out = ScevPred::EQ;  return true;
            default:          return false;
        }
    };

    // Collect guard blocks to fold (do NOT mutate the IR while querying SCEV).
    FlatSet<CFGBlock*> guards;
    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        CFGBlock* hdr = L->header;
        if (!hdr) continue;
        // Preheader = the unique loop-ENTRY predecessor of the header (a pred
        // that is not itself in the loop, i.e. not a back-edge source).
        CFGBlock* pre = nullptr; bool ambiguous = false;
        for (CFGBlock* p : hdr->predecessors) {
            if (L->contains(p)) continue;
            if (pre) { ambiguous = true; break; }
            pre = p;
        }
        if (ambiguous || !pre) continue;
        // Guard = the preheader's single predecessor (rotation makes the
        // preheader a fresh `jmp body` block fed only by the guard).
        if (pre->predecessors.size() != 1) continue;
        CFGBlock* g = pre->predecessors[0];
        if (!g->reachable || !g->irBlock) continue;
        auto& ins = g->irBlock->instructions;
        if (ins.size() < 3) continue;
        const Instruction& jmp = ins[ins.size() - 1];
        const Instruction& jcc = ins[ins.size() - 2];
        const Instruction& cmp = ins[ins.size() - 3];
        // Shape: [CMP ; Jcc->exit ; jmp->preheader]. The jmp (fall-through) is
        // the ENTER edge; the Jcc is the SKIP edge to prove dead.
        if (jmp.op != Op::X86_JMP || jmp.targetBlock() != pre->irBlock) continue;
        ScevPred deadIf;
        if (!skipDeadPred(jcc.op, deadIf)) continue;
        const Scev* a = nullptr; const Scev* b = nullptr;
        if (cmp.op == Op::CMP_RR) {
            a = sev->getSCEV(cmp.rs1); b = sev->getSCEV(cmp.rs2);
        } else if (cmp.op == Op::CMP_RI) {
            a = sev->getSCEV(cmp.rs1); b = sev->constantExpr(cmp.imm);
        } else {
            continue;
        }
        if (!sev->isKnownPredicate(deadIf, a, b)) continue;   // skip edge not proven dead
        guards.insert(g);
    }
    if (guards.empty()) return 0;

    // Snapshot every phi's (predecessor -> incoming value) BEFORE editing edges,
    // while callArgs are parallel to predecessors; rebuild survivors afterward.
    std::vector<PhiArgsByPred> caps = cfgSnapshotPhis(cfg);

    // Fold each guard to a single unconditional jmp->preheader (drop CMP + Jcc).
    for (CFGBlock* g : guards) {
        auto& ins = g->irBlock->instructions;
        Instruction jmp = ins.back();               // jmp->preheader (copy before resize)
        ins.resize(ins.size() - 3);
        ins.push_back(jmp);
    }

    // Recompute edges + reachability, drop now-unreachable arms, rebuild phis
    // (same cleanup as foldConstantBranches).
    const FlatSet<CFGBlock*> reach = cfgPruneUnreachable(cfg);
    cfgRealignPhis(caps, [&](CFGBlock* b) { return reach.count(b) != 0; });
    cfgTerminateCleared(cfg, reach);
    return guards.size();
}

// Jump threading moved to jump_thread.{h,cpp}. It was one function among many in
// this file, which is why a search for a "jump thread" transform found nothing.


// External-linkage accessor for the production SsaPipeline construction in
// pipeline.cpp. The count is a pure function of the ABI tables (x64_regs.h);
// this stays as the pipeline-facing name for it.
uint32_t allocatableGprCount(bool useRsp) {
    return static_cast<uint32_t>(x64::gprColorCount(useRsp));
}

// The target's vector file: 32 registers at x86-64-v4 (16..31 EVEX only, so an op without an
// EVEX form at its width holds its operands below 16: inphorm::operandConstraints), else 16.
uint32_t allocatableXmmCount() {
    return static_cast<uint32_t>(targetIsa().level >= 4 ? x64::NUM_VEC_REGS : x64::NUM_XMM_REGS);
}

uint32_t xmmPressureBudget() {
    return static_cast<uint32_t>(x64::NUM_XMM_REGS);
}

std::vector<DependencyRunner> SsaPipeline::dependencies() {
    return {
        CFG2_ANALYSIS_DEP(ReachabilityAnalysis),
        CFG2_ANALYSIS_DEP(DominanceAnalysis),
    };
}

// Sizing comparison: gcc's estimate_num_insns
// over the optimized SSA just before spilling, the nearest point to gcc's early-optimized
// GIMPLE. Register copies, constants, phis, unconditional jumps and markers are free, as
// they are there; a conditional jump is GIMPLE_COND's 1 (its compare is counted on its own).
// A load or store based on a pointer parameter's value earns gcc's half credit and is an
// SRA-candidate move. A parameter vreg is single-definition in SSA, so it is unmodified. A
// by-value aggregate passed by address (passByPointer) arrives as that address, so it is a
// pointer parameter here exactly as a C++ `T&` is.
// Copies that value-based interference (ifrules::CopyValues) leaves redundant. Once two
// vregs holding one value may share a register, a copy can write a register a live
// same-value vreg already holds: tre_sub's `mov rcx, rdi ; mov rdi, rcx`. Such a copy
// reads that vreg instead, which RegRewrite drops as a self-move, and a value copy that
// nothing reads any more is deleted. LLVM removes the same pair after allocation in
// MachineCopyPropagation. Runs on the coloured IR before PhiDestruct.
static size_t elideValueRedundantCopies(CFG& cfg, AnalysisManager& am,
                                        const VRegToInt& gprColors,
                                        const VRegToInt& xmmColors,
                                        const VRegToInt& maskColors) {
    const Function* fn = cfg.function;
    if (!fn) return 0;
    const ifrules::CopyValues values = ifrules::buildCopyValues(cfg);
    auto fileOf = [&](VReg v) -> int {
        return InstrAccess::isXmmVirtual(v, fn) ? 1 : InstrAccess::isMaskVirtual(v, fn) ? 2 : 0;
    };
    auto colorOf = [&](VReg v) -> int {
        const int f = fileOf(v);
        const VRegToInt& cols = f == 1 ? xmmColors : f == 2 ? maskColors : gprColors;
        const size_t i = v.num();
        return i < cols.size() ? cols[i] : -1;
    };
    size_t changed = 0;
    {
        auto live = am.getResult<SsaLivenessAnalysis>(cfg);
        if (!live) return 0;
        const RegionalLivenessResult* regional = live->regionalIfEnabled(cfg, am);
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            auto& ins = blk->irBlock->instructions;
            // What each register (its file and colour) holds as the block is walked: the live
            // values there, more than one only where they are copies of one value. A scan of
            // every live value for each copy was the live set x the copies.
            std::map<std::pair<int, int>, std::vector<VReg>> held;
            VRegSet present;
            auto look = [&](VReg v, size_t at) {
                if (!x64::isVirtualReg(v)) return;
                const bool isLive = isLiveVReg(*live, regional, blk.get(), at, v);
                if (isLive == (present.count(v) > 0)) return;
                std::vector<VReg>& in = held[{fileOf(v), colorOf(v)}];
                if (isLive) {
                    present.insert(v);
                    in.push_back(v);
                } else {
                    present.erase(v);
                    std::erase(in, v);
                }
            };
            forEachLiveVReg(*live, regional, blk.get(), 0, [&](VReg v) { look(v, 0); });
            VRegList touched;   // by the instruction before: what liveness can change over
            for (size_t i = 0; i < ins.size(); ++i) {
                Instruction& in = ins[i];
                for (VReg v : touched) look(v, i);
                touched.clear();
                InstrAccess::getUses(in, touched);
                if (const VReg def = InstrAccess::getDef(in); def != NO_REG) touched.push_back(def);
                const VReg src = InstrAccess::valueCopySource(*fn, in);
                if (src == NO_REG) continue;
                const int c = colorOf(in.rd);
                if (c < 0 || colorOf(src) == c) continue;
                const int file = fileOf(in.rd);
                VReg holder = NO_REG;
                auto consider = [&](VReg w) {
                    if (w == in.rd || !x64::isVirtualReg(w) || fileOf(w) != file || colorOf(w) != c) return;
                    if (!values.sameValue(w, in.rd)) return;
                    if (holder == NO_REG || w.num() < holder.num()) holder = w;
                };
                for (VReg w : held[{file, c}]) consider(w);
                if (phorm_verify::enabled()) {
                    const VReg found = holder;
                    holder = NO_REG;
                    forEachLiveVReg(*live, regional, blk.get(), i, consider);
                    if (holder != found)
                        throw std::logic_error("ValueCopies: the registers' tracked values missed v" +
                                               std::to_string(holder.num()) + " at " + renderInstr(in));
                }
                if (holder == NO_REG) continue;
                CFG_DEBUG_PRINT("ValueCopies", "  %s: %s reads v%d, which already holds it\n",
                                blockId(blk.get()).c_str(), renderInstr(in).c_str(), (int)holder.num());
                in.rs1 = holder;
                ++changed;
            }
        }
    }

    // Value copies nothing reads, to a fixpoint: deleting one can leave its source unread.
    VRegMap<size_t> uses;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions)
            InstrAccess::forEachUseSlot(in, [&](VReg u) { ++uses[u]; });
    }
    for (bool removed = true; removed;) {
        removed = false;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            auto& ins = blk->irBlock->instructions;
            // Closed up in one pass: an erase apiece moved the rest of the block each time.
            size_t kept = 0;
            for (size_t i = 0; i < ins.size(); ++i) {
                const VReg src = InstrAccess::valueCopySource(*fn, ins[i]);
                if (src == NO_REG || uses[ins[i].rd] != 0) {
                    if (kept != i) ins[kept] = std::move(ins[i]);
                    ++kept;
                    continue;
                }
                CFG_DEBUG_PRINT("ValueCopies", "  %s: delete unread %s\n",
                                blockId(blk.get()).c_str(), renderInstr(ins[i]).c_str());
                --uses[src];
                ++changed;
                removed = true;
            }
            ins.erase(ins.begin() + static_cast<std::ptrdiff_t>(kept), ins.end());
        }
    }
    if (changed) am.invalidate(ChangeKind::Instrs);
    return changed;
}

static void probeIrInlineSize(const CFG& cfg, AnalysisManager& am) {
    const Function* fn = cfg.function;
    if (!fn) return;
    const TypeRegistry& types = am.getCallableRegistry().types();
    VRegSet ptrVals;
    for (size_t i = 0; i < fn->params.size() && i < fn->paramVirtRegs.size(); ++i) {
        auto pt = fn->params[i].second;
        if (pt && (pt->unwrap()->isPointer() || types.passByPointer(pt)))
            ptrVals.insert(fn->paramVirtRegs[i]);
    }
    for (bool grew = true; grew;) {
        grew = false;
        for (const auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (const Instruction& in : blk->irBlock->instructions)
                if (isRegToRegMove(in.op) && ptrVals.count(in.rs1) && ptrVals.insert(in.rd).second)
                    grew = true;
        }
    }
    int size = 0, elimHalves = 0, sraMoves = 0;
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            const Op op = in.op;
            if (isSkipMarker(op) || isSsaPseudo(op) || isRegToRegMove(op) || op == Op::MOV_RI)
                continue;
            if (isJumpOp(op) && !isCondJumpOp(op)) continue;
            if (op == Op::X86_RET || op == OpRegistry::RETURN) { size += 1; elimHalves += 2; continue; }
            if (isCallOp(op)) {
                size += 1 + static_cast<int>(in.callArgs.size());
                if (in.rd != NO_REG) size += 1;
                continue;
            }
            size += 1;
            if ((isMemLoad(op) || isMemStore(op)) &&
                ptrVals.count(memBaseReg(in))) {
                elimHalves += 1;
                sraMoves += 1;
            }
        }
    }
    // param_uninlined_function_insns: the prologue/epilogue, charged "not inlined".
    size += 2;
    elimHalves += 4;
    std::fprintf(stderr, "[size-probe] ir fn=%s size=%d elim/2=%d sraMoves=%d\n",
                 fn->name.c_str(), size, elimHalves, sraMoves);
}

// The whole function's IR under PHORM_CFG_DEBUG, headed by the pipeline stage it follows.
// Parallel-copy membership is marked: the flag changes the liveness/interference convention
// (defInterferePoint jumps past the run), so it must be visible when reading a dump.
static void dumpSsaIr(const CFG& cfg, const char* stage) {
    if (!cfgDebugActive()) return;
    CFG_DEBUG_PRINT("SsaPipeline", "===== %s IR for %s =====\n", stage,
                    cfg.function ? cfg.function->name.c_str() : "?");
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        CFG_DEBUG_PRINT("SsaPipeline", "  block %s:\n", blockId(blk.get()).c_str());
        size_t pp = 0;
        for (const Instruction& instr : blk->irBlock->instructions) {
            CFG_DEBUG_PRINT("SsaPipeline", "    [%zu] %s%s\n", pp, renderInstr(instr).c_str(),
                instr.hasFlag(FLAG_PARALLEL_COPY) ? "   ; PC" : "");
            ++pp;
        }
    }
}

// What the unroll slots record for the passes after them: whether each kind of unroll fired,
// and the headers of loops a full unroll made innermost (for the late slot). The first three
// fields are the pipeline's unroll gate and register counts, which the slot reads.
struct SsaUnrollRecord {
    bool runLoopUnroll;
    uint32_t kGpr, kXmm;
    bool didEqExitUnroll = false;
    bool didUnroll = false;
    bool didFullUnroll = false;
    bool didEarlyExitUnroll = false;
    FlatSet<const BasicBlock*> madeInnermost{};
    bool vectorized = false;   // the loop vectorizer's main slot changed the function
};

// The colouring's state, from the colourer to the rewrite: the values it left to be saved
// around calls, the clique a failed colouring names (the in-place-spill net reads it), and
// the copy-value relation the post-colouring checks take while the IR is strict SSA.
struct SsaColorRun {
    BitVector spillAroundCallGpr;
    BitVector spillAroundCallXmm;
    BitVector spillAroundCallMask;
    VRegList failingClique;
    ifrules::CopyValues verifyValues;
    // How many colourings were adopted: past 1, a recolour replaced the main colouring.
    int adoptions = 0;
};

static void earlyFoldChain(CFG& cfg, AnalysisManager& am);
static void cseAndExtensions(CFG& cfg, AnalysisManager& am);
static void scevLoopPasses(CFG& cfg, AnalysisManager& am);
static ConstraintSplits constraintSplitsPass(CFG& cfg, AnalysisManager& am);
static void rematCensus(CFG& cfg, const VRegList& clique);

bool SsaPipeline::run(CFG& cfg, AnalysisManager& am) {
    resetRunStats(cfg);
    constructSsa(cfg, am);
    earlyScalarPasses(cfg, am);
    // Before the threader merges consecutive tests of one bool into a decision tree, whose
    // shared merges are no diamond (atan's `b4 ? .. : b3 ? ..`, four such chains on the same
    // four bools): here each ternary is still its own diamond. No && / || arm is cloned yet:
    // foldRangeCheckBranches (CFG simplify, after this) makes `c >= 48 && c <= 57` one
    // unsigned test only while its two tests share their false arm, and a clone parted them
    // (atoi_loop stayed two branches a byte, +159%).
    // SelectSink first, as ahead of the later slot: a select of `x + x` or `x + 1` is
    // `x + (c ? x : 1)`, and converted before it, both adds ran (select_f64 +16%).
    static const bool ifConvBeforeThread = kIfConvBeforeThread.asBool();
    static const bool noIfConvert = kNoIfConvert.asBool();
    static const bool selectSinkEarly = kSelectSink.asBool();
    if (ifConvBeforeThread && !noIfConvert && selectSinkEarly)
        runSsaPass(PassId::SsaSelectSink, cfg, am, [&]() -> bool {
            return sinkSelectArmOps(cfg) != 0;
        });
    if (ifConvBeforeThread && !noIfConvert)
        runSsaPass(PassId::SsaIfConvertSsa, cfg, am, [&]() -> bool {
            bool changed = false;
            ifConvertToFixpoint(cfg, am, IfConvSlot::BeforeUnroll, false, changed);
            return changed;
        });
    static const bool earlyFoldChainOn = kEarlyFoldChain.asBool();
    if (runLoadCSE_ && earlyFoldChainOn) earlyFoldChain(cfg, am);
    midlevelPasses(cfg, am);
    const bool brokeBackEdge = closeLoopsEarly(cfg, am);
    shapeLoopsForUnroll(cfg, am);
    SsaUnrollRecord unrolls{runLoopUnroll_, k_gpr_, k_xmm_};
    unrollAndVectorize(cfg, am, unrolls);
    cseAndExtensions(cfg, am);
    foldAddressesAndLoads(cfg, am, unrolls.didFullUnroll || brokeBackEdge);
    scevLoopPasses(cfg, am);
    lateUnrollPasses(cfg, am, unrolls);
    lsrAndFpFolds(cfg, am, unrolls);
    const ConstraintSplits constraintSplits = constraintSplitsPass(cfg, am);
    lateSimplify(cfg, am);
    lateMemoryPasses(cfg, am);
    finalSsaPasses(cfg, am);

    SsaColorRun colorRun;
    colorRegisters(cfg, am, constraintSplits, colorRun);
    destructPhis(cfg, am);
    spillAroundCalls(cfg, am, colorRun);
    rewriteRegisters(cfg, am, colorRun);
    lowerSpillsAndFrame(cfg, am);
    return true;
}

void SsaPipeline::resetRunStats(CFG& cfg) {
    numPhisInserted_ = 0;
    numDeadPhisRemoved_ = 0;
    numSpills_ = 0;
    numReloads_ = 0;
    maxPressureGpr_ = 0;
    maxPressureXmm_ = 0;
    numColorsGpr_ = 0;
    numColorsXmm_ = 0;
    numCoalesced_ = 0;
    numPhisLowered_ = 0;
    numCopiesEmitted_ = 0;
    numOperandsRewritten_ = 0;
    numRedundantMovsRemoved_ = 0;
    numSpillsLowered_ = 0;
    spillSlotsBytesUsed_ = 0;
    coloringFailed_ = false;
    gprColors_.clear();  // vector clear -- shrinks; next assign re-sizes
    xmmColors_.clear();
    maskColors_.clear();
    coalescedPairs_.clear();
    // Clear the copy_elim_ssa cycle-break borrow set per function.
    // SsaPipeline reuses one instance across functions ; per-function
    // borrow state must not leak into the next function's CSR set.
    cfg.function->frameBuilder.gprCsrBorrowedByCopyElim.clear();
    // Same for the XMM borrow set.
    cfg.function->frameBuilder.xmmCsrBorrowedByCopyElim.clear();
}

// Steps 1-2: SSA construction, the vreg audit, and the dead-phi prune.
void SsaPipeline::constructSsa(CFG& cfg, AnalysisManager& am) {
    // The frame-pointer-omission decision was already made for
    // this function by autoSelectFrameless (pipeline.cpp), the SOLE frame-mode
    // decider: it set useRspAddressing AND stripped the prologue accordingly,
    // before any pass runs. SsaPipeline just consumes useRspAddressing here
    // (coloring needs to know whether RBP is in the allocatable pool;
    // FrameFinalize / jit_unwind resolve slots + unwind per it). Do NOT re-derive
    // it from cfg.codegen.omitFp: OR-ing a `frameless` back in after autoSelect
    // chose framed would set frameless addressing over an un-stripped RBP prologue
    // -- the exact frameless-prologue/framed-body miscompile.

    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);

    // ------------------------------------------------------------------
    // 1. SSA construction
    //
    // We DON'T early-return on a validation failure here. validateSsa
    // is informational; bailing would leave phis in the IR that
    // downstream non-SSA users (or the module serializer) can't cope
    // with. Push through to PhiDestruction at minimum so the post-
    // pipeline IR is phi-free even when the strict-SSA invariant
    // didn't hold.
    // ------------------------------------------------------------------
    {
        CFG_PASS_TIME("Ssa::Construct");
        SsaConstructor pass;
        pass.run(cfg, am);
        cfg_pass_timer::Scope _v("Con::Validate");   // sub-phase timing (PHORM_COMPILE_TIMINGS)
        std::string err = validateSsa(cfg);
        if (!err.empty()) {
            CFG_DEBUG_PRINT("SsaPipeline",
                            "SsaConstructor produced not-strictly-valid "
                            "SSA: %s — continuing through phi destruction\n",
                            err.c_str());
        }
    }

    // Classify every vreg by candidate-technique category, at the strict-SSA
    // point. Output gated on CFG_DEBUG=1 ; zero cost otherwise.
    runVRegAudit(cfg, am);

    // Count the phis the constructor inserted (informational).
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& instr : blk->irBlock->instructions) {
            if (instr.op == OpRegistry::PHI) ++numPhisInserted_;
        }
    }
    if (livenessTraceEnabled())   // PHORM_LIVENESS_TRACE
        std::fprintf(stderr, "[PHIS] fn=%s phis=%u\n",
            cfg.function ? cfg.function->name.c_str() : "?", numPhisInserted_);

    // ------------------------------------------------------------------
    // 2. Prune dead phis
    // ------------------------------------------------------------------
    {
        PruneDeadPhis prune;
        prune.run(cfg, am);
        numDeadPhisRemoved_ = prune.numRemoved();
        // Self-invalidate: PruneDeadPhis is invoked directly (not via
        // runTransform), so it must invalidate its own IR mutation. Removing a
        // phi changes per-block liveness. This (with the other direct mutators
        // below) lets the pre-colorer barrier be dropped.
        if (numDeadPhisRemoved_) am.invalidate(ChangeKind::Instrs);
    }
}

// Steps 2.01-2.06: trivial phis, tail recursion, scalar replacement, and the first memory
// group (load-CSE, store-to-load forwarding, dead stores).
void SsaPipeline::earlyScalarPasses(CFG& cfg, AnalysisManager& am) {
    // 2.01. Phis that choose nothing, right away. The in-place index widen redefines an
    // indexing variable as `sext(i)` in every loop that indexes with it, so construction
    // carries `i` through a phi there; until it folds, LoadCSE, StoreToLoad and the alias
    // rules see `i` as two values (atax's `tmp[i]` sum went through memory every
    // iteration because its store and load named different ones).
    runSsaPass(PassId::SsaTrivialPhis, cfg, am, [&]() -> bool { return foldTrivialPhisSSA(cfg); });

    // ------------------------------------------------------------------
    // 2.01. A call through a pointer to one known function becomes a call to it, before
    // anything below asks what a call's target is.
    // ------------------------------------------------------------------
    runSsaPass(PassId::SsaDirectCalls, cfg, am, [&]() -> bool {
        return directKnownCalls(cfg, am.getTypeRegistry()) > 0;
    });

    // ------------------------------------------------------------------
    // 2.02. Tail-recursion elimination: a self tail call becomes a loop.
    //
    // Placed here on purpose: AFTER SSA construction, because the transform
    // needs a phi per parameter, and BEFORE every loop pass below, because the
    // loop it creates is an ordinary loop and the whole payoff is that
    // rotation / SCEV / unroll / LICM then get a shot at it. clang reduces the
    // `tre_sum` kernel to a closed form by exactly that chain, and Phorm owns
    // every step of it except this one.
    // ------------------------------------------------------------------
    runSsaPass(PassId::SsaTailRecursion, cfg, am, [&]() -> bool {
        return tailRecursionToLoop(cfg, am);   // structural: funnel invalidates Cfg
    });

    // ------------------------------------------------------------------
    // 2.04. Scalar replacement (SRA): a non-escaping frame local whose every
    // access is exact becomes SSA values. HERE, before the load-CSE it feeds: member
    // access on a register-held struct goes through a frame slot per level, and without
    // this the values behind it appear only after StoreToLoad / DSE, too late for the
    // passes that need them. Gated with load-CSE.
    // ------------------------------------------------------------------
    if (runLoadCSE_) {
        runSsaPass(PassId::SsaSra, cfg, am, [&]() -> bool {
            return am.runTransform<ScalarReplacement>(cfg);
        });
    }

    // ------------------------------------------------------------------
    // 2.05. Load-CSE: MemorySSA redundant-load elimination. Runs HERE, on
    // strict-SSA IR, on purpose -- a load's result is single-def, so replacing a
    // dominated MustAlias same-clobber load with a copy from the dominating one
    // is sound by construction (no non-SSA "is the value still live?" guard). The
    // MOV_RR copies it leaves are coalesced away by the colorer below. O2-only
    // via runLoadCSE_; off-switch SKIP_LOAD_CSE.
    // ------------------------------------------------------------------
    if (runLoadCSE_) {
        bool mergedLoads = false;
        runSsaPass(PassId::SsaLoadCSE, cfg, am, [&]() -> bool {
            mergedLoads = am.runTransform<LoadCSE>(cfg);
            return mergedLoads;
        });
        // A merged load makes the pure operations over it equal -- two inlined accessors'
        // `and v, 128` tests of one field -- and nothing between here and unswitching would
        // notice: unswitch then sees two guards on one condition. LLVM's GVN numbers loads
        // and expressions together; this is the second half of that, only when the first
        // changed anything.
        static const bool postLoadCse = kPostLoadCse.asBool();
        if (postLoadCse && mergedLoads)
            runSsaPass(PassId::SsaPostLoadCSE, cfg, am, [&]() -> bool {
                return am.runTransform<SsaCommonSubexprElimination>(cfg);
            });
    }

    // ------------------------------------------------------------------
    // 2.055. Store-to-load forwarding -- the direction 2.05 and 2.06 leave
    // out. When a load's clobber IS a MustAlias store, the loaded value is the
    // stored one, so the load becomes a register copy. Placed AFTER load-CSE so
    // the two never contend for the same load, and BEFORE DSE so a store whose
    // last reader was the load just forwarded can then be recognised as dead.
    // ------------------------------------------------------------------
    if (runStoreToLoad_)
        runSsaPass(PassId::SsaStoreToLoad, cfg, am,
                   [&]() -> bool { return am.runTransform<StoreToLoad>(cfg); });

    // ------------------------------------------------------------------
    // 2.06. Dead-store elimination: MemorySSA same-block DSE. A store
    // overwritten by a later MustAlias store with no intervening MayAlias load
    // or call is dead -> nopify it. Reuses load-CSE's MustAlias proof. O2-only
    // via runDSE_; off-switch SKIP_DSE.
    //
    // Copy forwarding first, and only with it: forwarding leaves the temporary's own
    // writes for DSE's unread-local sweep to remove.
    // ------------------------------------------------------------------
    if (runDSE_)
        runSsaPass(PassId::SsaCopyForward, cfg, am,
                   [&]() -> bool { return am.runTransform<CopyForward>(cfg); });
    if (runDSE_)
        runSsaPass(PassId::SsaDSE, cfg, am,
                   [&]() -> bool { return am.runTransform<DeadStoreElimination>(cfg); });
}

    // ------------------------------------------------------------------
    // 2.062. EARLY fold chain: the same
    // composition the late stage runs (SsaSimplifyCfg's simplify + thread, then the late
    // load-CSE / CSE / LateSimplifyCfg), once more HERE. Inlined helpers re-test values
    // their caller already tested -- uset's `contains` and `_us_find` each inline `len()`,
    // a `ptr == 0 ? 0 : [ptr - 8]` diamond -- and the two capacity loads become one value
    // only after threading cuts the first diamond's constant path and the dominated
    // re-test folds. Run late, that happens after FoldLoadIntoAlu has fused the re-load
    // and IfConvertSsa has turned the caller's count into a cmov. clang runs JumpThreading
    // right after inlining, before GVN, for the same reason. `early-fold-chain` (default
    // ON; =0 for A/B). Gated with load-CSE, by run.
    // ------------------------------------------------------------------
static void earlyFoldChain(CFG& cfg, AnalysisManager& am) {
        auto simplifyAndThread = [&]() -> bool {
            bool c;
            { CFG_PASS_TIME("SimplifyCfg::Ssa"); c = simplifyCfgSSA(cfg, am); }
            { CFG_PASS_TIME("SimplifyCfg::Thread");
              if (threadJumps(cfg, am, /*splitMerges=*/false) != 0) { am.invalidate(); c = true; } }
            return c;
        };
        // To a FIXPOINT, because each step enables the next in turn: a fold drops a merge
        // predecessor, which makes a re-load's address the loop's, which load-CSE then
        // merges, which decides the next test. Measured on uset `lookup_hit`: one pass of
        // [simplify, load-CSE, simplify] collapsed the exit merge to its two real
        // predecessors only in the LAST step, after the load-CSE that needed it had run.
        // Bounded: each round must change something, and every change removes an edge or
        // a load, so this cannot cycle; the bound only caps compile time.
        constexpr int kMaxRounds = 4;
        for (int round = 0; round < kMaxRounds; ++round) {
            // A count through the timing table: one "ms" per round.
            if (cfg_pass_timer::g_accum)
                (*cfg_pass_timer::g_accum)["EarlyFoldChain::Rounds(1ms=1)"] += 1000000;
            bool changed = false;
            // First, so the threader can bypass a merge: pre-SSA LICM's promoted-slot
            // phis thread through every loop merge read by nothing, and a merge whose
            // phi is used past it cannot be skipped without duplicating it.
            runDcePass(PassId::SsaMidDCE, cfg, am);
            runSsaPass(PassId::SsaSimplifyCfg, cfg, am, [&]() -> bool {
                const bool c = simplifyAndThread();
                changed |= c;
                return c;
            });
            // A collapsed merge leaves its re-load addressed through COPIES of the loop's
            // own values (`[copy(v134) + (copy(copy(v188)) << 4)]` against the loop's
            // `[v134 + (v188 << 4)]`), and load-CSE compares address EXPRESSIONS: copy
            // propagation then CSE make the two computations one before it looks.
            runSsaPass(PassId::SsaMidCopyProp, cfg, am,
                       [&]() -> bool { return am.runTransform<CopyPropagation>(cfg); });
            runSsaPass(PassId::SsaPostLoadCSE, cfg, am,
                       [&]() -> bool { return am.runTransform<SsaCommonSubexprElimination>(cfg); });
            bool mergedLoads = false;
            runSsaPass(PassId::SsaLoadCSE, cfg, am, [&]() -> bool {
                mergedLoads = am.runTransform<LoadCSE>(cfg);
                return mergedLoads;
            });
            if (mergedLoads) {
                changed = true;
                runSsaPass(PassId::SsaPostLoadCSE, cfg, am, [&]() -> bool {
                    return am.runTransform<SsaCommonSubexprElimination>(cfg);
                });
            }
            if (!changed) break;
        }
}

// Steps 2.065-2.07: the narrow-IV recurrence repair, and the relocated mid-level scalar
// block (PHORM_MIDLEVEL_SSA).
void SsaPipeline::midlevelPasses(CFG& cfg, AnalysisManager& am) {
    // ------------------------------------------------------------------
    // 2.065. Narrow-IV recurrence. IRGen widens a signed array index IN PLACE,
    // which drags the extension into the loop-carried chain and leaves `++i`
    // computed on the widened value; this puts the recurrence back on the narrow
    // phi so the widens feed only addresses. The per-site form of what
    // PHORM_IDX_WIDEN_VALUE does bluntly (and loses on) -- see the header.
    // BEFORE Ssa::Unroll on purpose: repair once, not once per unrolled copy.
    // ------------------------------------------------------------------
    if (runNarrowIv_)
        runSsaPass(PassId::SsaNarrowIv, cfg, am,
                   [&]() -> bool { return am.runTransform<NarrowIvRecurrence>(cfg); });

    // `(i + 1) - i`, a one-unknown block's length in a generic over a block operator. Left to
    // the post-unroll round, the loop over that block had already been vectorized on a runtime
    // trip count. Here on strict SSA (the fold follows single defs across blocks), before any
    // loop pass decides on the bound.
    if (runReassoc_)
        runSsaPass(PassId::SsaMidCancelAdd, cfg, am, [&]() -> bool { return foldCancellingAddChains(cfg) != 0; });

    // ------------------------------------------------------------------
    // 2.07. RELOCATED mid-level scalar block (PHORM_MIDLEVEL_SSA, default OFF).
    //
    // The SAME pass classes the pre-SSA optimizer runs (pipeline.cpp),
    // run HERE on strict-SSA IR instead. This is a PLACEMENT A/B, not a rewrite:
    // `phorm_runtime.cpp` suppresses the pre-SSA block when the flag is set, so
    // exactly one of the two locations is live.
    //
    // Why relocation and not deletion: the pre-SSA block is load-bearing.
    // Removing it while the existing SSA-region re-invocations stay CONDITIONAL
    // (`didUnroll || didOSR || didLsrRewrite`) costs nested_rt +9271% and loses
    // nested_ct's folding entirely -- most functions simply get no ConstProp/CSE/
    // DCE at all. Those conditional re-invocations exist for post-unroll/post-LSR
    // cleanup and were never general coverage; this block IS the general coverage.
    //
    // Order mirrors LLVM's function-simplification pipeline, with LICM last so it
    // hoists BEFORE unrolling (LLVM runs LICM in the loop pass manager ahead of
    // the unroller). CopyProp / StrengthReduce / LICM have never run on SSA in
    // this compiler -- ConstProp / CSE / DCE demonstrably do (they already run
    // below, before colouring, which requires strict SSA). Validate with
    // PHORM_VERIFY + ssa_validate before trusting any measurement.
    // ------------------------------------------------------------------
    if (kMidlevelSsa) {
        // Re-validate HERE, not just after construction. LICM (below) observes
        // multi-def virtual names on strict-SSA IR (e.g. the signed div-by-4
        // idiom: `shr vN,30` then `add vN,vM` both defining vN), yet the
        // post-construction validateSsa reports clean -- so the second def is
        // introduced by a pass BETWEEN the two points (TailRecursion / LoadCSE /
        // DSE / vreg classify). Validate after EVERY pass, not just once: these
        // passes were written for the pre-SSA flat-vreg IR and none of them is
        // known to MAINTAIN single-def. A multi-def name is not cosmetic: it
        // inflates omega above peak register-resident pressure and makes the
        // chordal colourer false-fail on k-feasible IR, i.e. spurious spills.
        auto checkSsa = [&](const char* after) {
            if (!cfgDebugActive()) return;
            std::string err = validateSsa(cfg);
            CFG_DEBUG_PRINT("SsaPipeline", "  midlevel/%s validateSsa: %s\n",
                            after, err.empty() ? "CLEAN" : err.c_str());
        };
        checkSsa("entry");
        runSsaPass(PassId::SsaMidConstProp, cfg, am, [&]() -> bool {
            return am.runTransform<ConstantPropagation>(cfg); });
        checkSsa("ConstProp");
        runSsaPass(PassId::SsaMidCSE, cfg, am, [&]() -> bool {
            return am.runTransform<SsaCommonSubexprElimination>(cfg); });
        checkSsa("CSE");
        runSsaPass(PassId::SsaMidCopyProp, cfg, am, [&]() -> bool {
            return am.runTransform<CopyPropagation>(cfg); });
        checkSsa("CopyProp");
        runSsaPass(PassId::SsaMidStrengthReduce, cfg, am, [&]() -> bool {
            return am.runTransform<SsaStrengthReduction>(cfg); });
        checkSsa("StrengthReduce");
        runDcePass(PassId::SsaMidDCE, cfg, am);
        checkSsa("DCE");
        runSsaPass(PassId::SsaMidLICM, cfg, am, [&]() -> bool {
            return am.runTransform<LoopInvariantCodeMotion>(cfg); });
        checkSsa("LICM");
    }
}

// LLVM's IndVarSimplify exit-value rewrite + LoopDeletion, as one step: replace each
// computable live-out with its closed form, then delete the loop nothing reads.
// Returns whether either changed anything.
static bool closeComputableLoops(CFG& cfg, AnalysisManager& am) {
    bool changed = false;
    runSsaPass(PassId::SsaLoopExitValues, cfg, am, [&]() -> bool {
        bool c = rewriteLoopExitValues(cfg, am) != 0;   // single-exit: global post-loop use replacement
        c = (rewriteCountedExitValues(cfg, am) != 0) || c;  // multi-exit: per-edge completion-phi-arg rewrite
        c = (rewriteAccumulatorExitValuesOnEdge(cfg, am) != 0) || c;  // merge-exit accumulator
        changed = changed || c;
        return c;                                       // inserts + rewrites (Instrs); funnel invalidates
    });
    runSsaPass(PassId::SsaDeadLoopDelete, cfg, am, [&]() -> bool {
        const bool c = deleteDeadLoops(cfg, am) != 0;   // edges/blocks (Cfg); funnel invalidates + re-warms
        changed = changed || c;
        return c;
    });
    return changed;
}

// Steps 2.05b-2.05d: rotation, then closed-form deletion and unswitching ahead of the unroller.
// Returns whether a loop that runs once lost its back edge.
bool SsaPipeline::closeLoopsEarly(CFG& cfg, AnalysisManager& am) {
    bool brokeBackEdge = false;
    // 2.05a. Which FP adds stay unfused, decided on the loops as written, before the first
    // pass that copies or reshapes one: FpContract reads the marks the copies carry, so a
    // scalar and a vectorized build fuse the same source operations (fp_contract.h).
    runSsaPass(PassId::SsaFpRecurrenceMark, cfg, am, [&]() -> bool {
        return markUnfusedFpRecurrences(cfg, am) != 0;
    });
    // ------------------------------------------------------------------
    // 2.05b. Closed-form loop deletion, BEFORE the unroller.
    //
    // A loop whose result has a closed form should be DELETED, not unrolled, and
    // the two orders are not merely a preference: unrolling DESTROYS the shape
    // the closed form is recognised from. After partial unroll plus
    // reassociation, `s += i` becomes one `lea r9d,[r9+r11*8+28]`, and
    // tryPolyAddRecForPhi requires an ADD_RR back-edge value, so SCEV stops
    // seeing a recurrence at all:
    //
    //   [SCEV-ACC v34] accumulator SCEV is not an AddRec (not recognised)
    //
    // With the unroller held off, the SAME function yields the triangular form
    // and the loop goes away:
    //
    //   [SCEV-ACC v34] exit value = ({0,+,1}<while.body> + ((n * (n + -1)) /u 2))
    //   [DeadLoop] deleted 1 dead loop(s) (1 retarget, 0 strip)
    //
    // GCC's loop group runs `tree-sccp` (final value replacement) SECOND, then
    // `ivcanon` (dead/empty loop removal), and only later `cunroll`; LLVM runs
    // loop-deletion in the loop pass manager ahead of LoopUnroll.
    //
    // This is an ADDITIONAL slot, not a move: 2.35e deliberately runs after
    // guard elimination and LSR, which is what leaves some loops with the
    // single-predecessor exit its rewrite needs. Loops that only qualify there
    // still get handled there.
    // ------------------------------------------------------------------
    // ITERATED, because deleting an inner loop is what MAKES the enclosing
    // accumulator recognisable. While the inner loop stands, the outer step is
    // `i64(s)` for an opaque phi `s`, and the outer accumulator reads
    //
    //   [SCEV-ACC v30] accumulator SCEV is not an AddRec (not recognised)
    //
    // Replace `s` with its closed form and the outer step becomes affine in the
    // outer IV, i.e. the outer accumulator is now a degree-2 recurrence in its
    // own right. So a NEST COLLAPSES INSIDE-OUT and one pass only ever peels one
    // level. LLVM's loop pass manager revisits a parent after a child changes
    // for the same reason.
    //
    // Bounded rather than a true fixpoint: each round must DELETE a loop to
    // continue, so it is bounded by nest depth anyway, and a cap means a
    // mis-analysis can never spin the compiler.
    // Ahead of the rounds below because unswitching reads its guard's def: a bool
    // materialized and re-tested reads as defined in the loop even when its compare
    // is of a hoisted value. LLVM has InstCombine do this long before its loop passes.
    runSsaPass(PassId::SsaFoldSetccBranch, cfg, am, [&]() -> bool {
        return foldSetccBranch(cfg);
    });
    // (closeComputableLoops: the exit-value rewrite and dead-loop deletion, as one step.)
    // 2.04. Rotate the loops whose header tests their exit (loop_rotate_ssa.h), where LLVM's
    // LPM1 does: after LICM, before unswitching and the exit-value/deletion rounds, and
    // followed by LICM again for what the entry guard's copy left invariant in the loop.
    bool rotatedAny = false;
    if (runLoopRotate_)
        runSsaPass(PassId::SsaLoopRotate, cfg, am, [&]() -> bool {
            rotatedAny = rotateExitingHeaders(cfg, am) != 0;
            return rotatedAny;
        });
    if (rotatedAny)
        runSsaPass(PassId::SsaMidLICM, cfg, am, [&]() -> bool {
            return am.runTransform<LoopInvariantCodeMotion>(cfg); });
    static const bool earlyLoopDelete = kEarlyLoopDelete.asBool();
    if (earlyLoopDelete) {
        bool anyClosed = false;
        const int kLoopCloseRounds = 4;
        int round = 0;
        for (; round < kLoopCloseRounds; ++round) {
            bool changed = closeComputableLoops(cfg, am);
            runSsaPass(PassId::SsaBreakBackEdge, cfg, am, [&]() -> bool {
                const bool c = breakUntakenBackEdges(cfg, am) != 0;
                changed = changed || c;
                brokeBackEdge = brokeBackEdge || c;
                return c;
            });
            // Unswitching. In the loop-close rounds because that is exactly where it needs
            // to be: loops and phis both live, and LICM still runs afterwards to hoist the
            // load the unswitch unguards -- which is the whole point of the transform.
            runSsaPass(PassId::SsaLoopUnswitch, cfg, am, [&]() -> bool {
                const bool c = unswitchInvariantGuards(cfg, am) != 0;
                changed = changed || c;
                return c;
            });
            anyClosed = anyClosed || changed;
            if (!changed) break;
        }
        if (round == kLoopCloseRounds)
            cfgReportCapExhausted("Ssa::EarlyLoopDelete",
                                  cfg.function ? cfg.function->name.c_str() : nullptr,
                                  round, kLoopCloseRounds);
        // HOIST what the rewrite just materialized. A closed form replacing an
        // INNER loop's exit value lands in the enclosing loop's BODY, where it
        // is loop-invariant and recomputed every iteration: iter_sum_n ran
        // `movsxd ; dec ; imul ; shr` per outer iteration for a value depending
        // only on `n`, which clang computes once before the loop. Every earlier
        // LICM has already run, so without this nothing looks at that code again.
        //
        // Gated on something actually having been closed, so a function with no
        // closed form does not pay for the pass.
        if (anyClosed) {
            // CONST-FOLD what the rewrite just materialized, for the same reason
            // and by the same argument as the hoist. The replacement is emitted
            // under the loop's ENTRY GUARD, and on a constant-trip loop that
            // guard is a comparison of two constants that ConstProp -- which
            // already ran -- never sees:
            //
            //   mov edx, 45     ; the closed form, correctly folded
            //   cmp ecx, 10     ; ecx is known 0, and this survives
            //   cmovl rax, rdx
            //
            // where `mov eax, 45 ; ret` is the whole function. DCE follows to
            // clear what the fold strands, the same pairing the post-LSR slot
            // states in its own comment.
            runSsaPass(PassId::SsaMidConstProp, cfg, am, [&]() -> bool {
                const bool c = constPropAndFoldBranches(cfg, am);
                // NO mergeStraightLineBlocks HERE, though the post-unroll
                // fixpoint pairs it with the two above and copying that grouping
                // is the obvious thing to do. There it runs AFTER unrolling;
                // here it would run BEFORE, and merging blocks out from under
                // the unroller's recognizer breaks what it builds:
                //
                //   [VERIFY] Ssa::Unroll main for.body[0]: strict-ssa-nonstrict
                //     PHI arg v4775 defined in for.body does not dominate its
                //     predecessor fullunroll.body
                //
                // surfacing later as `RegRewrite: uncolored virtual register
                // v5060 ... use of an undefined value survived register
                // allocation` on for_loops_selftest at -O2 (interp AND jit, O0
                // clean). Folding a constant BRANCH is what this slot needs and
                // is enough on its own; restructuring straight-line blocks is
                // not, so it stays with the pass order that can afford it.
                return c;
            });
            runSsaPass(PassId::SsaMidLICM, cfg, am, [&]() -> bool {
                return am.runTransform<LoopInvariantCodeMotion>(cfg); });
            // 2.05d. Bounds-check elimination, and it has to be HERE -- after that LICM and
            // before the unroller.
            //
            // After, because the length it versions on is `[ptr-8]`, loaded inside the loop
            // until LICM hoists it; before that the predicate's operand does not dominate the
            // dispatch and the recognizer declines ("the check's bound is defined inside the
            // loop"). Before the unroller, because unrolling turns ONE check on the IV phi
            // into four on `i`, `i+1`, `i+2`, `i+3`, and a derived index is exactly the shape
            // the recognizer refuses (`n + k` can wrap where `n` cannot). One check versioned
            // away here is four the unroller never emits.
            //
            // Same pass as the invariant-guard unswitch, re-invoked: the loops it can reach
            // changed when LICM moved the load, and the pass transforms at most one loop per
            // call.
            runSsaPass(PassId::SsaLoopUnswitch, cfg, am, [&]() -> bool {
                return unswitchInvariantGuards(cfg, am) != 0; });
            runDcePass(PassId::SsaPostUnrollDCE, cfg, am);
        }
    }
    return brokeBackEdge;
}

// A narrow parameter arrives extended: a widen of it is a copy.
static VRegMap<ProvenExt> provenParamExts(CFG& cfg, AnalysisManager& am) {
    VRegMap<ProvenExt> provenExt;
    if (cfg.function)
        for (const NarrowParam& p : narrowParamExtensions(*cfg.function, am.getTypeRegistry()))
            provenExt[p.v] = ProvenExt{p.width, p.isSigned};
    return provenExt;
}

// Steps 2.085-2.0965: what reshapes a loop for the unroller -- peeling, no-wrap
// versioning, select formation, the loop idioms, the scan-loop split and the wide scan.
void SsaPipeline::shapeLoopsForUnroll(CFG& cfg, AnalysisManager& am) {
    // 2.085. Peel the iterations that fix a compare of the IV (loop_peel.h), ahead of select
    // formation: a guard peeling removes is one the if-converter would otherwise turn into a
    // cmov on the loop's chain, and one the unroller would otherwise see as a rejoin.
    runSsaPass(PassId::SsaLoopPeel, cfg, am, [&]() -> bool {
        return peelLoopsToEliminateCompares(cfg, am) != 0;
    });

    // 2.087. Version a loop on a runtime no-wrap check of its `int` index sums
    // (loop_version.h). With the copies the unswitches and peeling make, and BEFORE the
    // unroller, so the unroller replicates the 64-bit body and its `+k` copies fold.
    runSsaPass(PassId::SsaLoopVersion, cfg, am, [&]() -> bool {
        return versionLoopsOnNoWrap(cfg, am) != 0;
    });

    // 2.09. Select formation before the unroller, the same if-conversion as 2.9 below.
    // The partial unroller splices one straight-line body, so a `?:` still a diamond
    // makes the loop a rejoining multi-block body it refuses ("latch carries a phi") --
    // abs_diff_sum's `d < 0 ? -d : d`, clamp_loop's two clamps. gcc's phiopt and LLVM's
    // SimplifyCFG (FoldTwoEntryPHINode) both form these selects ahead of their loop
    // passes; the late slot stays for the diamonds that later passes create.
    static const bool ifConvBeforeUnroll = kIfConvBeforeUnroll.asBool();
    static const bool noIfConvertEarly = kNoIfConvert.asBool();
    // Ahead of if-conversion: a select whose arms share an operation selects the
    // differing operand instead, and the operation runs once (select_sink.h).
    static const bool selectSink = kSelectSink.asBool();
    // A merge phi beside the FP value the select would take blocks it ("FP compare selects an
    // integer value"), and so a merged value the vectorizer declines. Two kinds, cleared
    // first. IRGen re-extends a signed index in place at every access, so an arm that indexes
    // leaves `i' = sext(i)` and its meeting block a phi of the two names: the redundant-
    // extension downgrade (copies propagated, the phis they make trivial folded) removes it,
    // the full pass staying where it is. And one the passes since the last DCE left unread
    // (fmax_sel's, its reader rewritten to the header phi): DCE.
    //
    // First, ahead of every loop transform (their costs count the body's instructions): a
    // signed /2^n or %2^n of a value SCEV proves non-negative loses its rounding bias, whose
    // instructions the DCE after it removes.
    {
        bool reduced = false;
        runSsaPass(PassId::SsaNonNegDivRem, cfg, am, [&]() -> bool {
            reduced = nonNegativePow2DivRem(cfg, am) != 0;
            return reduced;
        });
        if (reduced)
            runDcePass(PassId::SsaMidDCE, cfg, am);
    }
    if (ifConvBeforeUnroll && !noIfConvertEarly) {
        runSsaPass(PassId::SsaElimRedundantExt, cfg, am, [&]() -> bool {
            auto extScev = am.getResult<ScalarEvolutionAnalysis>(cfg);
            if (elimRedundantExt(cfg, extScev.get(), provenParamExts(cfg, am)) == 0) return false;
            am.invalidate(ChangeKind::Instrs);
            am.runTransform<CopyPropagation>(cfg);
            foldTrivialPhisSSA(cfg);
            return true;
        });
        runDcePass(PassId::SsaMidDCE, cfg, am);
    }
    if (selectSink)
        runSsaPass(PassId::SsaSelectSink, cfg, am, [&]() -> bool {
            return sinkSelectArmOps(cfg) != 0;
        });
    if (ifConvBeforeUnroll && !noIfConvertEarly) {
        bool ifConverted = false;
        runSsaPass(PassId::SsaIfConvertSsa, cfg, am, [&]() -> bool {
            bool changed = false;
            const size_t converted = ifConvertToFixpoint(cfg, am, IfConvSlot::BeforeUnroll, true, changed);
            if (converted && cfgDebugActive())
                CFG_DEBUG_PRINT("IfConvertSsa", "%s : converted %zu SSA diamond(s) before unroll\n",
                                cfg.function ? cfg.function->name.c_str() : "?", converted);
            ifConverted = converted != 0;
            return changed;
        });
        // A carried count's select (`k = c ? k + 1 : k`) is k plus the compare's bit: ahead
        // of the unroller and the reduction passes, which then see a counted `k += bit`.
        // Only that one here: the loop vectorizer widens every other select as a blend.
        runSsaPass(PassId::SsaSelectSetcc, cfg, am, [&]() -> bool {
            const bool folded = foldSelectsToSetcc(cfg, /*countsOnly=*/true) != 0;
            ifConverted = ifConverted || folded;
            return folded;
        });
        // A converted branch leaves what decided it: a branch on a kept FP bool, its
        // `ucomisd ; setcc` chain, read by nothing now and still in the loop body the
        // vectorizer reads before the next DCE. A folded select leaves its arms.
        if (ifConverted)
            runDcePass(PassId::SsaMidDCE, cfg, am);
    }

    // 2.095. Loop idiom: a loop that only stores one value along a stride becomes a
    // MEM_FILL. Before the unroller, as LLVM's LoopIdiomRecognize precedes its unroll,
    // so the loop it keeps for short fills is unrolled like any other.
    // The mask-build idiom is replaced here too: a 16/32-trip
    // loop building a byte-equality bitmask becomes vector compares and a movemask.
    // It runs first and changes the CFG, so the fill idiom then sees fresh analyses.
    if (runLoopIdiom_)
        runSsaPass(PassId::SsaLoopIdiom, cfg, am, [&]() -> bool { return formLoopIdioms(cfg, am); });

    // 2.096. Scan-loop split (scan_loop_split.h): after the mask idiom has made a window's
    // test one vector compare, give the no-candidate cycle its own innermost loop, so its
    // `m != 0` edge is a real exit -- the shape gcc's early-break vectorization needs.
    // Before the unrollers, which then see the scan loop as an ordinary early-exit loop.
    if (runLoopUnroll_)
        runSsaPass(PassId::SsaScanLoopSplit, cfg, am, [&]() -> bool {
            return splitScanLoops(cfg, am) != 0;
        });

    // 2.0965. Wide scan (wide_scan.h): the scan loop the split left runs U windows per
    // iteration with their masks ORed into one test -- gcc's vectorizable_early_exit, in
    // the vectorization stage as gcc places it, ahead of every unroller.
    if (runLoopUnroll_)
        runSsaPass(PassId::SsaWideScan, cfg, am, [&]() -> bool {
            return widenScanLoops(cfg, am) != 0;
        });
}

// ONE unroll slot body, run twice (in unrollAndVectorize, and late). Returns whether it fully
// unrolled anything, which is what obliges its caller to run the post-unroll
// simplify -- and only that: the simplify must NOT follow a plain partial unroll.
static bool unrollSlot(CFG& cfg, AnalysisManager& am, SsaUnrollRecord& u, PassId id,
                       const FlatSet<const BasicBlock*>* only,
                       FlatSet<const BasicBlock*>& innermostOut) {
    bool full = false, earlyExit = false;
    runSsaPass(id, cfg, am, [&]() -> bool {
        am.getResult<LoopAnalysis>(cfg);   // pass reads LoopAnalysis (dep)
        static const int unrollFlag = kUnroll.asInt();
        int unrollMode = unrollFlag >= 0 ? unrollFlag                     // forced U (override)
                                         : (u.runLoopUnroll ? 0 : -1);    // auto at O2, else disabled
        bool prepared = false;
        size_t n = unrollLoops(cfg, am, unrollMode,
                               static_cast<int>(u.kGpr), static_cast<int>(u.kXmm),
                               only, innermostOut, full, earlyExit, prepared);
        // CFG-structure change (new blocks/edges) -> funnel invalidates + re-warms
        // from the registry's Cfg changeKind.
        if (n) u.didUnroll = true;
        return n != 0 || prepared;
    });
    // The EARLY-EXIT unroll emits a guard (`nmain = bound - (U-1)`) into the
    // loop's preheader, and for a NESTED loop that preheader lives inside the
    // enclosing loop -- so the invariant subtraction is recomputed on every
    // OUTER iteration (`while.preheader: lea r10,[r9-7]` in s_find, whose outer
    // loop runs ~65k times against an inner trip of ~1). Every LICM has already
    // run by the time the guard exists, so nothing else will hoist it. Gated on
    // the early-exit path actually having fired, so no other function pays.
    if (earlyExit)
        runSsaPass(PassId::SsaMidLICM, cfg, am, [&]() -> bool {
            return am.runTransform<LoopInvariantCodeMotion>(cfg); });
    u.didFullUnroll = u.didFullUnroll || full;
    u.didEarlyExitUnroll = u.didEarlyExitUnroll || earlyExit;
    return full;
}

// The vectorizer builds its splats, lane offsets and zeroed accumulators in the vector
// loop's preheader, which for a nested loop lies inside the enclosing loop: rebuilt on
// every outer iteration (countdown_iv's lane ramp, a lane-crossing chain, per row). As
// with the early-exit guard, every LICM has already run, so this one hoists them. Both
// vectorizer slots call it. Only where nothing stays legacy-SSE: a hoisted 32-byte value
// is live from the outer preheader to its loop, across whatever scalar code runs between,
// and legacy FP code there (an init loop's cvtsi2sd) would run against dirty upper
// halves with no point to clean them that would not destroy the value.
static void licmAfterVectorize(CFG& cfg, AnalysisManager& am) {
    static const bool vecLicm = kLoopVecLicm.asBool();
    if (vecLicm && !firstStayingLegacyInYmm(cfg))
        runSsaPass(PassId::SsaMidLICM, cfg, am, [&]() -> bool {
            return am.runTransform<LoopInvariantCodeMotion>(cfg); });
}

// Steps 2.097-2.1b: the equality-exit unroll, the loop vectorizer, the main unroll slot and
// what follows it on the copies, and loop reversal.
void SsaPipeline::unrollAndVectorize(CFG& cfg, AnalysisManager& am, SsaUnrollRecord& u) {
    auto& [runLoopUnroll, kGpr, kXmm, didEqExitUnroll, didUnroll, didFullUnroll,
           didEarlyExitUnroll, madeInnermost, vectorizedMain] = u;
    // 2.097. An equality-exit loop (`iv' == c`, power-of-two step) unrolls gcc's way
    // (eq_exit_unroll.h): the unroller below only takes ordered counted loops.
    if (runLoopUnroll_)
        runSsaPass(PassId::SsaEqExitUnroll, cfg, am, [&]() -> bool {
            didEqExitUnroll = unrollEqualityExitLoops(cfg, am, static_cast<int>(k_gpr_),
                                                      static_cast<int>(k_xmm_)) != 0;
            return didEqExitUnroll;
        });

    // ------------------------------------------------------------------
    // 2.1. Loop unrolling. SSA-level (post-construction, pre-address-
    // fold) so the cloned bodies get the same fold/allocate treatment as the
    // original and the unroll factor can read SsaLivenessAnalysis (the pressure
    // cost model). The IRGen-rotated loop is already in its final shape here, so
    // there is no unroll-vs-rotation ordering concern. Recognition is read-only;
    // the transform reconstructs phis.
    //
    // Gating: O2 default-on via runLoopUnroll_ (PipelineConfig::runLoopUnroll,
    // derived from the OptLevel in optLevelToConfig; off-switch PHORM_NO_UNROLL).
    // PHORM_UNROLL=N forces factor N on every recognized loop at any level
    // (testing/bench override). Otherwise AUTO (mode 0): the cost model picks U
    // per loop. (unrollSlot runs it.)
    // ------------------------------------------------------------------
    // Byte permutations (2.2a's pass) before the vectorizer too: a u32 assembled from four
    // byte loads, or stored as four bytes (bytes_peep's pack / unpack), is one wide access
    // here, and the loop a plain u32 map the vectorizer widens. 2.2a still runs, for what
    // unrolling and address folding produce later.
    // The bytes it replaced are left to DCE, which must run before the vectorizer reads the
    // loop: four dead byte loads still look like a stride-4 group to it.
    if (runVectorize_ && (kTraceLoopVec || kLoopVectorize)) {
        bool combined = false;
        runSsaPass(PassId::SsaPreVecBytePerm, cfg, am, [&]() -> bool {
            combined = combineBytePermutations(cfg, am) + mergeByteStores(cfg, am) != 0;
            return combined; });
        if (combined)
            runDcePass(PassId::SsaMidDCE, cfg, am);
    }
    bool vectorized = false;
    if (runVectorize_ && (kTraceLoopVec || kLoopVectorize))
        runSsaPass(PassId::SsaLoopVectorize, cfg, am, [&]() -> bool {
            vectorized = runLoopVectorizer(cfg, am);
            return vectorized; });
    vectorizedMain = vectorized;
    if (vectorized) licmAfterVectorize(cfg, am);
    // What the vectorizer replaced is left dead (a grouped body's members' scalar address
    // chains: 44 of the 70 instructions in tiled_unroll4's 512 vector loop), and the unroller
    // would price it and clone it U times: its cost counted 55 for a loop that emits ~6
    // instructions, and took U = 2 where the size budget allows 8. Removed first, as the byte-permutation
    // pass's leftovers are removed before the vectorizer reads the loop.
    static const bool dceBeforeUnroll = kVecDceBeforeUnroll.asBool();
    if (vectorized && dceBeforeUnroll)
        runDcePass(PassId::SsaMidDCE, cfg, am);
    // IVOPTS before the unroller, on the vector loops (gcc's order: pass_iv_optimize runs on the
    // rolled loop, pass_rtl_unroll_loops after it).
    // The IV widened and the addresses strength-reduced here, every copy the unroller makes --
    // the main loop's and a peeled remainder's straight-line ones, which no loop pass reaches
    // afterwards -- is cloned from that body and inherits its pointer IVs. The 2.35b IndVars
    // run and LSR's own slot stay, for the loops the unroller creates and every other loop.
    // The widening alone runs by default: the vectorizer copies the scalar loop's narrow
    // counter, and left narrow beside its 64-bit extension it costs the unroller's register
    // model two GPRs (pack_bytes went from U = 8 to 4).
    static const bool indvarsBeforeUnroll = kIndvarsBeforeUnroll.asBool();
    if (vectorized && (indvarsBeforeUnroll || ivoptsBeforeUnroll()))
        runIndVarWidenPass(cfg, am, LoopScope::VectorLoops);
    if (vectorized && ivoptsBeforeUnroll()) {
        // The address chains LSR replaced, dead before the unroller prices and clones the body.
        if (runLsrPass(cfg, am, LoopScope::VectorLoops))
            runDcePass(PassId::SsaMidDCE, cfg, am);
    }
    unrollSlot(cfg, am, u, PassId::SsaUnroll, nullptr, madeInnermost);

    // 2.1a. Parallel accumulators (parallel_accumulators.h): an unrolled integer
    // reduction's serial chain alternates between independent accumulators, combined
    // on the loop's exit edge -- gcc's variable expansion in the unroller. NOT on a loop
    // full unrolling just made innermost: its body is the unrolled nest, not yet
    // simplified, and its result may yet close to a formula (the late slot below closes
    // it first, as LLVM runs IndVarSimplify + LoopDeletion before runtime unroll) --
    // split, nested_ct's outer `acc` no longer read as one recurrence and its loop stayed.
    // Those loops get the pass after the late slot.
    if (runLoopUnroll_)
        runSsaPass(PassId::SsaParallelAcc, cfg, am, [&]() -> bool {
            ParallelAccumulators pa;
            pa.skipHeaders = &madeInnermost;
            return pa.run(cfg, am);
        });
    // 2.1a'. Induction rebasing (induction_rebase.h): the unroller's copies of an induction
    // other than the loop's own IV -- the vectorizer's lane IV among them -- each read the
    // phi instead of the copy before, on the loops ParallelAcc visits.
    if (runLoopUnroll_)
        runSsaPass(PassId::SsaInductionRebase, cfg, am, [&]() -> bool {
            InductionRebase ir;
            ir.skipHeaders = &madeInnermost;
            return ir.run(cfg, am);
        });

    // Strength reduction again, over the copies. It ran before SSA, when each copy's
    // `m *= 5` was one link of a rolled loop; unrolled, the links form a chain that its
    // multiply-chain fold can shorten (every copy reading the loop-entry value, as
    // clang's InstCombine leaves it), and the copies' multiplies are lowered again.
    if (didUnroll || didEqExitUnroll)
        runSsaPass(PassId::SsaMidStrengthReduce, cfg, am, [&]() -> bool {
            return am.runTransform<SsaStrengthReduction>(cfg); });

    // NOTE: a post-full-unroll LICM re-run to hoist the now-k-invariant
    // `buf[const]` loads was tried here and REMOVED -- measured neutral-to-
    // negative (these loops are FP-throughput-bound; the L1-resident loads fold
    // into `mulsd x,[mem]` for free), corroborated by the literature. The correct
    // future design is a cost-gated LICM load-hoist (foldability / pressure /
    // port-bound / latency gates).
    //
    // That note is about FULL unroll's `buf[const]` FP loads and does NOT cover
    // the early-exit guard, which unrollSlot pairs with its own LICM.

    // ------------------------------------------------------------------
    // 2.1b. Loop reversal. `for 0..N : i` (with i dead in body) is rewritten
    // from `add iter,1 ; cmp iter,N ; jl body` to `sub iter,1 ; jne body`,
    // saving one CMP per iteration. The SUB's flag set drives the JNE
    // directly. Only loops the unrollLoops pass did not transform are
    // candidates (LoopAnalysis is re-read inside reverseLoops). Pure operand-
    // level mutation (no new blocks) ; invalidate Instrs only.
    // ------------------------------------------------------------------
    runSsaPass(PassId::SsaLoopReverse, cfg, am, [&]() -> bool {
        return reverseLoops(cfg) != 0;
    });
}

// Steps 2.1c-2.1b': the CSE of nullary address defs and of pure calls, and the
// redundant-extension downgrade ahead of address-mode folding.
static void cseAndExtensions(CFG& cfg, AnalysisManager& am) {
    // ------------------------------------------------------------------
    // 2.1c. CSE nullary address defs. Collapse duplicate GLOBAL_ADDR /
    // RODATA_ADDR / FUNC_ADDR defs to a single canonical def per block, so
    // the JIT stops emitting a fresh `mov r64, imm64(TABLE_ADDR)` (10 bytes)
    // before every LOG_F_TABLE[i]-style access. Remat protects the coloring
    // budget: a merged def whose live range now spans the whole polynomial
    // is rematerialized at the reload site if pressure is tight (remat.cpp
    // lists all three ops as roots). Runs before foldAddressModes so the
    // fold sees the CSE'd base pointer.
    // ------------------------------------------------------------------
    runSsaPass(PassId::SsaCseNullaryImmDefs, cfg, am, [&]() -> bool {
        size_t n = cseNullaryImmDefs(cfg);
        if (n && cfgDebugActive())
            CFG_DEBUG_PRINT("CseNullaryImm", "%s: cse'd %zu nullary addr def(s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", n);
        return n != 0;
    });

    // ------------------------------------------------------------------
    // 2.1d. CSE of duplicate PURE CALLS. Beside its
    // sibling above because it has the same shape and the same reason for
    // existing: an op class Ssa::CSE's two-operand Expression key cannot hold.
    //
    // Here rather than earlier because the duplicates it collapses are created
    // by INLINING -- after self-inlining, `tre_fp`'s body holds two calls to
    // f(n-3) that were one call each in two separate expansions.
    // ------------------------------------------------------------------
    static const bool csePureCallsOn = kCsePureCalls.asBool();
    if (csePureCallsOn) {
        runSsaPass(PassId::SsaCsePureCalls, cfg, am, [&]() -> bool {
            size_t n = csePureCalls(cfg, am);
            if (n && cfgDebugActive())
                CFG_DEBUG_PRINT("CsePureCalls", "%s: cse'd %zu pure call(s)\n",
                                cfg.function ? cfg.function->name.c_str() : "?", n);
            return n != 0;
        });
    }

    // ------------------------------------------------------------------
    // 2.2. Address-mode folding. Fold SHL/IMUL + ADD +
    // MOV_RM into a single indexed load `[base + idx*scale + disp]` while the
    // IR is strict SSA (exact def-use) and BEFORE spilling (so the killed
    // ADD/shift vregs lower the pressure the colourer sees). See foldAddressModes.
    // ------------------------------------------------------------------
    // ------------------------------------------------------------------
    // 2.1b. Redundant-extension downgrade. IRGen re-canonicalizes a signed
    // narrow index at EVERY array access, in place, so a repeatedly-indexed
    // variable accumulates movx(movx(x)). SCEV already proves the outer one is
    // an identity; turn it into a COPY so foldAddrModes (next) consumes it.
    // Must run BEFORE foldAddressModes: the fold treats a runtime MOVX_RR as an
    // opaque leaf and stops there, so a chain left intact blocks the address
    // walk at the second link. See elimRedundantExt.
    // ------------------------------------------------------------------
    runSsaPass(PassId::SsaElimRedundantExt, cfg, am, [&]() -> bool {
        // Masked-load narrowing goes FIRST: it turns `load; and 255` into a
        // narrow zero-extending load, which typically leaves a widen of an
        // already-widened value behind -- exactly what elimRedundantExt below
        // removes. Running it after instead left that widen in the loop.
        size_t m = foldMaskedLoadNarrow(cfg);
        if (m && cfgDebugActive())
            CFG_DEBUG_PRINT("RedundantExt", "%s: narrowed %zu masked load(s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", m);
        // Ahead of the downgrade below: the widen of `x` it introduces may itself be
        // redundant over one already there.
        if (m) am.invalidate(ChangeKind::Instrs);
        VRegMap<ProvenExt> provenExt = provenParamExts(cfg, am);
        // To a fixpoint: the widen a rewrite introduces, `sext(x)`, may sit over a no-wrap add
        // of its own -- the unroller's copies index `(iv - 8j) - 1`, a chain whose every link
        // needs distributing before the constants meet in one displacement. Each round moves
        // a widen one link up a chain; the bound only caps a pathological one.
        size_t dist = 0;
        for (int round = 0; round < 4; ++round) {
            const size_t d = distributeExtOverNoWrapAdd(cfg, am, provenExt);
            if (!d) break;
            dist += d;
            am.invalidate(ChangeKind::Instrs);
        }
        // Strict SSA here, so getSCEV/getRange are valid -- the range rule needs
        // them to see that a loop PHI's value cannot leave the source width. Fetched
        // AFTER the narrowing and the distribution, which rewrote what a cached SCEV
        // may describe.
        if (dist) am.invalidate(ChangeKind::Instrs);
        auto extScev = am.getResult<ScalarEvolutionAnalysis>(cfg);
        size_t n = elimRedundantExt(cfg, extScev.get(), provenExt);
        if (n && cfgDebugActive())
            CFG_DEBUG_PRINT("RedundantExt", "%s: downgraded %zu redundant widen(s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", n);
        // Same pass, second phase: take a surviving extension off the NARROW
        // chains that read through it (see narrowUsesSkipExtension). Runs here,
        // BEFORE foldAddressModes, so the address uses it deliberately leaves
        // alone are still the ones the fold sees.
        am.getResult<LoopAnalysis>(cfg);   // blk->loop, and the carried-cycle walk
        size_t r = narrowUsesSkipExtension(cfg);
        if (r && cfgDebugActive())
            CFG_DEBUG_PRINT("RedundantExt", "%s: %zu narrow use(s) rewired past a widen\n",
                            cfg.function ? cfg.function->name.c_str() : "?", r);
        return (n + r + m + dist) != 0;
    });
}

// Steps 2.2-2.35b': address-mode folding, byte permutations, load-op fusion, the overflow
// call args, the remat-chain and invariant hoists, IV widening and the index-only re-fold.
void SsaPipeline::foldAddressesAndLoads(CFG& cfg, AnalysisManager& am, bool flattenedLoop) {
    runSsaPass(PassId::SsaFoldAddrModes, cfg, am, [&]() -> bool {
        // SCEV is the source of truth for "is this index a compile-time constant"
        // (amMatchIndex's movx-chain fold) -- strict SSA here, so getSCEV is valid.
        auto scevRes = am.getResult<ScalarEvolutionAnalysis>(cfg);
        size_t n = foldAddressModes(cfg, scevRes.get(), /*indexOnly=*/false);
        if (n && cfgDebugActive())
            CFG_DEBUG_PRINT("AddrModeFold", "%s: folded %zu indexed load(s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", n);
        return n != 0;
    });

    // SRA again where full unrolling ran, as LLVM runs SROA after its full unroll and gcc
    // pass_sra after cunrolli: a local buffer indexed by the unrolled loop's counter was an
    // indexed access at SSA entry, and only the fold above gives each copy its constant
    // offset. Before load-op fusion, which would make those loads memory operands SRA
    // declines. SLP then finds the buffer's lanes as plain values (vector accumulators).
    // The branches on two constants first: a fully unrolled loop's entry guard (`cmp 0, 16`)
    // still has its zero-trip edge here, which the guard fold after the loop passes would
    // remove, and SRA's must-defined analysis takes that edge as a path that skips the loop.
    // A `= noinit` buffer the loop fills then reads as possibly uninitialised and stays in
    // memory (a zeroed one does not: its MEM_ZERO defines every path). Nothing between here
    // and that fold reads a loop's guard.
    static const bool sraLate = kSraLate.asBool();
    static const bool foldConstGuards = kFoldConstGuards.asBool();
    if (sraLate && flattenedLoop && runLoadCSE_ && foldConstGuards)
        runSsaPass(PassId::SsaPreSraConstProp, cfg, am,
                   [&]() -> bool { return constPropAndFoldBranches(cfg, am); });
    if (sraLate && flattenedLoop && runLoadCSE_)
        runSsaPass(PassId::SsaLateSra, cfg, am, [&]() -> bool {
            return am.runTransform<ScalarReplacement>(cfg);
        });

    // 2.2a. Byte permutations (byte_combine.h, gcc's symbolic numbers): an or/xor/add
    // of byte slices of one value or one memory word becomes a bswap, a wide load or a
    // wide load + bswap, and consecutive narrow stores of slices of one value become one
    // wide store. BEFORE load-op fusion, as gcc's bswap pass precedes RTL combine: a load
    // fused into an ALU op is no longer a leaf the markers can name.
    runSsaPass(PassId::SsaBSwapRecognize, cfg, am, [&]() -> bool {
        const size_t loads = combineBytePermutations(cfg, am);
        const size_t stores = mergeByteStores(cfg, am);
        if ((loads || stores) && cfgDebugActive())
            CFG_DEBUG_PRINT("BSwapRecognize", "%s: %zu byte permutation(s), %zu store merge(s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", loads, stores);
        return loads + stores != 0;
    });

    // ------------------------------------------------------------------
    // 2.2b. Load-op fusion. Fuse a single-use
    // integer load into the ALU op that consumes it → the 3-address memory-
    // source form `rd = rs1 OP [base + index*scale + disp]` (ADD_RM..XOR_RM),
    // saving one MOV + one register per fused load. Runs after foldAddressModes
    // (the load carries its SIB index) and before regalloc (the load vreg dies
    // → lower pressure). See foldLoadIntoAlu.
    // ------------------------------------------------------------------
    // PHORM_SKIP_LOAD_OP_FUSE exists for a DIAGNOSTIC, not for tuning. This pass
    // is semantics-preserving and its only structural effect is moving a memory
    // operand from base-position Rs1 to Rs2 (the ARITH_RM family). So toggling it
    // is a differential probe for passes that reason about memory via rs1/rd and
    // are therefore blind to that family: any pass whose decision COUNTS change
    // between the two settings is position-sensitive. That is how the
    // getAccessAddr gap surfaced -- LSR reported 12 IV-derived uses in a body
    // holding 24 accesses. See `bench/ab.phorm --mode memclass`.
    // NOTE: a reassociation slot was TRIED here, before the fusion below, on the
    // theory that a chain ending in a loaded addend is easier to reorder while
    // that load is still a plain vreg (after foldLoadIntoAlu the tail is a
    // single ADD_RM whose addend has no vreg at all). It is INERT and was
    // removed: at this point the chain is still split across blocks, so the walk
    // stops with `def-outside-block` and never reaches the load. The blocks only
    // merge at SsaSimplifyCfg -- by which time the fusion has happened.
    //
    // The two preconditions never hold together, which is why the walker learns
    // the memory addend itself (isIntAddMemLink in reassociate.cpp) rather than
    // being moved earlier. Do not re-add this slot without checking that the
    // chain is actually in one block here.
    static const bool skipLoadOpFuse = kSkipLoadOpFuse.asBool();
    if (!skipLoadOpFuse)
    runSsaPass(PassId::SsaFoldLoadIntoAlu, cfg, am, [&]() -> bool {
        size_t n = foldLoadIntoAlu(cfg, am);
        if (n && cfgDebugActive())
            CFG_DEBUG_PRINT("LoadOpFuse", "%s: fused %zu load(s) into ALU ops\n",
                            cfg.function ? cfg.function->name.c_str() : "?", n);
        return n != 0;
    });

    // 2.2c. FP load-op fusion runs AFTER LSR, not here -- see the
    // gated block below the index-base hoist. Fusing the MOVSD_RM loads into SSE
    // _RM_MEM ops at this point would consume the very loads LSR needs to address-
    // fold, so on an unrolled loop LSR would hoist nothing (6.5x regression). Order
    // LSR first (hoist the row base + peel the per-copy displacement), THEN fuse the
    // already-address-folded loads -> `mulsd xmm, [nb + iv*8 + k*8]`.

    // ------------------------------------------------------------------
    // 2.3. Lower overflow call args (5th+) to outgoing-stack stores BEFORE
    // the colourer builds its interference graph, so a high-arity CALL never
    // presents an N-wide arg clique (only <=4 register-arg operands stay live
    // at the CALL). See lowerCallOverflowArgsSsa for the full rationale.
    // ------------------------------------------------------------------
    // Self-invalidate: inserts outgoing-stack stores + trims call arg lists for
    // 5+-arg calls (changes liveness); direct call, so invalidate on mutation.
    if (lowerCallOverflowArgsSsa(cfg, am.getTypeRegistry())) am.invalidate(ChangeKind::Instrs);

    // ------------------------------------------------------------------
    // 2.4. Fold single-use FP-literal SSE operands into immediate `_RM`
    // ops (constant rides in imm; JIT lowers it RIP-relative, interp reads
    // imm) so the constant costs ZERO registers — clang's FP-const folding.
    // BEFORE register allocation so the allocator never assigns it a
    // register (that wasted XMM residency is the kern16+ over-spill). The
    // 2.5 invalidate below picks up the IR mutation.
    //
    // Loop-gated: the fold *sinks* the constant into the using
    // op as a per-use RIP-relative load. Optimal off a hot path, but for a
    // loop-invariant constant materialized OUTSIDE a loop and used INSIDE it,
    // folding turns one materialization into a per-iteration load. So
    // foldFpConstOperands skips exactly that case (use in a loop whose
    // materialization is outside it), leaving the constant as an SSA
    // materialization the allocator keeps register-resident across the loop
    // (and remat recreates under pressure). Needs loop membership → run
    // LoopAnalysis first so blk->loop is populated.
    // ------------------------------------------------------------------
    am.getResult<LoopAnalysis>(cfg);
    // 2.35: hoist loop-invariant rematerializable chains to the preheader BEFORE 2.4, so the
    // freshly-hoisted constant is materialized outside the loop and step 2.4's loop-gate leaves
    // it unfolded. A loop optimization, so its row's level (O2) decides; it ran at every level
    // before, and at -O0 its own liveness rebuild was most of its cost. The hoist moves defs
    // into the preheader without changing the CFG's structure, so runSsaPass's Instrs
    // invalidation is the whole of it: liveness and interference are rebuilt from the new
    // positions (without that the colourer packed simultaneously-live hoisted constants into one
    // register), and reachability, dominance and loops stay cached.
    runSsaPass(PassId::SsaRematHoist, cfg, am, [&]() -> bool {
        const size_t n = hoistRematChains(cfg, am);
        if (n && cfgDebugActive())
            CFG_DEBUG_PRINT("RematHoist", "%s: hoisted %zu remat chain(s) out of loops\n",
                            cfg.function ? cfg.function->name.c_str() : "?", n);
        return n != 0;
    });

    // ------------------------------------------------------------------
    // 2.355 (A / LSR step A): post-lowering SSA LICM -- hoist
    // loop-invariant pure integer arithmetic (the row offset `i*n`) out of the
    // inner loop. Runs BEFORE LSR so the hoisted offset reads as invariant to LSR's
    // `invariantInL` check, unblocking the `[nb + j*scale]` fold. Gated by
    // PHORM_INVHOIST. No CFG-structure change.
    // ------------------------------------------------------------------
    if (kInvhoist) {
        size_t n = hoistInvariantComputeChains(cfg, am);
        if (n && cfgDebugActive())
            CFG_DEBUG_PRINT("InvHoist", "%s: hoisted %zu invariant compute op(s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", n);
        if (n) {
            am.invalidate(ChangeKind::Instrs);  // no CFG-structure change
            am.getResult<ReachabilityAnalysis>(cfg);
            am.getResult<DominanceAnalysis>(cfg);
            am.getResult<LoopAnalysis>(cfg);
        }
        // CSE the now-identical post-lowering address arithmetic (the duplicate
        // `i*n + j` of `C[i*n+j]`'s load+store) so LSR's single-use gate admits it.
        size_t c = cseIdenticalPureOps(cfg, am);
        if (c && cfgDebugActive())
            CFG_DEBUG_PRINT("PostCSE", "%s: CSE'd %zu identical pure op(s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", c);
        if (c) {
            // CSE deletes redundant pure ops / rewrites operands -- no
            // block/edge change -> Instrs-only (dominance/loops/RegionMap
            // survive; the getResults below become cache hits).
            am.invalidate(ChangeKind::Instrs);
            am.getResult<ReachabilityAnalysis>(cfg);
            am.getResult<DominanceAnalysis>(cfg);
            am.getResult<LoopAnalysis>(cfg);
        }
    }

    // ------------------------------------------------------------------
    // 2.35b. IndVarSimplify: widen narrow affine IVs to native width so their
    // address-index uses drop the per-iteration 32->64 extension (clang `rsi=j`).
    // Runs AFTER foldAddressModes (so it does not re-materialize the widened
    // index into a base pointer) and immediately BEFORE LSR, which then hoists
    // `base+inv` on the now-64-bit `i+j` to reach `[nb + j]`. Flag-gated
    // (PHORM_INDVARS).
    // ------------------------------------------------------------------
    runIndVarWidenPass(cfg, am, LoopScope::AllLoops);

    // ------------------------------------------------------------------
    // 2.35b'. Index-only re-fold, and it exists BECAUSE of the ordering above.
    //
    // An unrolled copy addresses at `iv + k`. At the 2.2 slot that index reads
    // `movx(add(iv, k))` on a 32-bit IV, and amMatchIndex will not thread a
    // RUNTIME widen -- rightly, since a negative int32 index has to stay
    // sign-extended or the SIB reads 4G past base. So every copy kept a live
    // `lea r, [iv + k]` and addressed at disp 0, where clang keeps ONE index and
    // writes the constant into the displacement (`4(%rbx,%rax,4)`).
    //
    // IndVarWiden has just removed that widen: the add is now 64-bit and the
    // fold is the trivial identity `[base + (iv+k)*s] == [base + iv*s + k*s]`.
    // Re-running the pass INDEX-ONLY collects it without re-opening the base
    // decomposition, which has its own tuning and no reason to change here.
    //
    // On the unrolled bodies of histogram_u8, gather_sum and prefix_sum this is
    // one `lea` per copy, and the per-copy indices are also what put
    // peak live GPRs at 14 against gcc's 10.
    // ------------------------------------------------------------------
    runSsaPass(PassId::SsaFoldAddrModes, cfg, am, [&]() -> bool {
        auto scevRes = am.getResult<ScalarEvolutionAnalysis>(cfg);
        size_t n = foldAddressModes(cfg, scevRes.get(), /*indexOnly=*/true);
        if (n && cfgDebugActive())
            CFG_DEBUG_PRINT("AddrModeFold", "%s: re-indexed %zu mem op(s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", n);
        return n != 0;
    });
}

// Steps 2.35c-2.35c': SCEV loop-guard elimination and correlated-branch jump threading, on an
// input that must be strict SSA.
static void scevLoopPasses(CFG& cfg, AnalysisManager& am) {
    // NOTE: re-running LoadCSE here (after the widen makes two loads of the same
    // element syntactically identical) is INERT. LoadCSE accepts `MOVX_RM` and
    // carries index/scale in its syntactic key (see the comment on the key in
    // load_cse.cpp). What blocks a cross-block pair is deliberate and measured:
    //
    //     if ((c.imprecise || u0->imprecise) && c.block != u0->block) continue;
    //
    // An imprecise location pairs only WITHIN one block, because eliminating the
    // second load keeps the first value live across everything between them --
    // a register-pressure trade that cost `test_shallow_fold_pressure`'s
    // memmem-verify shape its spill-free property under framed -O2. So qsort's
    // swap-path re-load, and binary_search's second `a[mid]`, are refused on
    // PRESSURE, not on modelling. Read that gate before assuming a MemorySSA
    // change is what is needed.

    // Baseline: the SCEV block's INPUT must be strict SSA. If this fires, the
    // non-strict use is produced UPSTREAM of SCEV; if a post-SCEV-pass check
    // fires but this is clean, that pass is the culprit.
    phorm_verify::checkStrictSsa(cfg, am, "pre-SCEV");

    // ------------------------------------------------------------------
    // 2.35c. Loop-guard elimination. When SCEV proves a
    // rotated loop always runs >= 1 iteration, fold away the entry guard's
    // dead skip branch. PHORM_SCEV-gated, default-off. CFG-STRUCTURE change
    // (drops an edge / may orphan a block) -> Cfg invalidation.
    // ------------------------------------------------------------------
    runSsaPass(PassId::SsaLoopGuardElim, cfg, am, [&]() -> bool {
        size_t n = eliminateLoopGuards(cfg, am);
        if (n && cfgDebugActive())
            CFG_DEBUG_PRINT("GuardElim", "%s: eliminated %zu loop guard(s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", n);
        return n != 0;   // edges/blocks changed (Cfg); funnel invalidates + re-warms
    });

    // 2.35c''. The branches of a constant-trip loop. Its entry guard compares two constants,
    // and no earlier fold may take it (the loop passes read the guard); by here the fill
    // idiom, the vectorizers and the unroller have replaced or wrapped the loop, so the
    // guard elimination above no longer finds the guard where it looks, and they have added
    // tests of their own on the same constants (the vector trip against zero, the trip
    // against the unroll's minimum, the remainder's bound). `for 0..160` kept all of them,
    // and the scalar loops only they lead to.
    static const bool foldConstGuards = kFoldConstGuards.asBool();
    if (foldConstGuards)
        runSsaPass(PassId::SsaMidConstProp, cfg, am,
                   [&]() -> bool { return constPropAndFoldBranches(cfg, am); });

    // 2.35c'. SCEV correlated-branch jump threading. Its own
    // pass slot (not folded into guard-elim) so the funnel re-warms Loop/SCEV after
    // guard-elim's CFG mutation before this queries them. PHORM_JUMP_THREAD-gated,
    // default ON.
    // CFG-STRUCTURE change.
    runSsaPass(PassId::SsaJumpThread, cfg, am, [&]() -> bool {
        size_t t = threadJumps(cfg, am, /*splitMerges=*/false);
        if (t && cfgDebugActive())
            CFG_DEBUG_PRINT("JumpThread", "%s: threaded %zu edge(s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", t);
        return t != 0;   // edges/blocks changed (Cfg); funnel invalidates + re-warms
    });
}

    // ------------------------------------------------------------------
    // 2.35d. SCEV loop strength reduction: unify a recurrence
    // group's indexed uses onto one existing index IV (fold each other use's
    // constant offset into its disp), cutting distinct index registers. Runs
    // BEFORE LSR so LSR's base hoist sees the unified index. PHORM_SCEV-gated,
    // default-off. Instruction-only mutation.
    // ------------------------------------------------------------------
    // Post-unroll simplify + reassociate, hoisted into a named lambda so it can
    // run in EITHER slot relative to LSR (PHORM_REASSOC_ORDER). The order is a
    // real question with references on both sides: LLVM runs ReassociatePass
    // once BEFORE the loop passes; GCC runs pass_reassoc TWICE, early_p=true
    // before pass_tree_loop and early_p=false after pass_iv_optimize. Running it
    // only AFTER LSR means reassociation CREATES the
    // affine value LSR would strength-reduce, and LSR never sees it.
bool SsaPipeline::postUnrollSimplify(CFG& cfg, AnalysisManager& am) {
        // Simplify-after-unroll, iterated to a fixpoint -- this is where full
        // unroll actually PAYS. Each unrolled copy's IV is a known constant
        // (`MOV_RI ivk, init+k`):
        //   - ConstantPropagation folds it into operands (the round-dependent
        //     compare, and the w[i] address indices);
        //   - foldConstantBranches collapses the now-constant branches (the SHA-1
        //     f/k chain), removes the dead arms, and rebuilds the merge phis;
        //   - DeadCodeElimination clears the freed work.
        // A fold can expose new constants and vice versa, so iterate. The later
        // FoldAddrModes pass then folds the constant indices into displacements.
        bool anyChange = false;
        const int kFoldRounds = 8;
        int iter = 0;
        for (; iter < kFoldRounds; ++iter) {
            CFG_PASS_TIME("PostUnroll.Round");
            bool changed = false;
            { CFG_PASS_TIME("PostUnroll.ConstProp");
              changed |= am.runTransform<ConstantPropagation>(cfg); }
            // Reassociate what the unrolled copies leave behind. Once
            // ConstProp has folded each copy's IV, an 8x8 nest is 64
            // `add s, <imm>` interleaved with 64 `add s, k` -- one constant
            // and one shift written out 128 times. Runs INSIDE the fixpoint
            // because the two feed each other: ConstProp turns the IV into
            // the constants this collapses, and collapsing can expose more.
            // Both compilers we measure against do exactly this (LLVM
            // Reassociate::OptimizeAdd, GCC transform_add_to_multiply).
            if (runReassoc_ && [&]{ CFG_PASS_TIME("PostUnroll.Reassoc");
                                    return reassociateAddChains(cfg); }()) {
                changed = true;
                am.invalidate(ChangeKind::Instrs);
            }
            // `(i+k)-1 -> i` on the unrolled copies' index arithmetic. Inside
            // the fixpoint with the above because it feeds the same consumers,
            // but a SEPARATE walk: it reads through multi-use links, which the
            // chain collapse above cannot (see reassociate.h).
            if (runReassoc_ && [&]{ CFG_PASS_TIME("PostUnroll.CancelAdd");
                                    return foldCancellingAddChains(cfg); }()) {
                changed = true;
                am.invalidate(ChangeKind::Instrs);
            }
            if ([&]{ CFG_PASS_TIME("PostUnroll.FoldBranches");
                     return foldConstantBranches(cfg); }()) {
                changed = true;
                am.invalidate(ChangeKind::Cfg);          // edges/blocks changed
                am.getResult<ReachabilityAnalysis>(cfg); // refresh before merge
            }
            if ([&]{ CFG_PASS_TIME("PostUnroll.MergeBlocks");
                     return mergeStraightLineBlocks(cfg); }()) {
                changed = true;
                am.invalidate(ChangeKind::Cfg);          // straight-line chains collapsed
            }
            // CSE the per-copy INVARIANT re-materialization the unroller leaves.
            // Each outer-unrolled copy re-emits the loop-invariant setup verbatim
            // -- `double(k)` (CVTSI2SD of the outer IV) and the buffer base LEA --
            // so an 8x-unrolled nest carries 8 identical CVTSI2SD + 8 identical LEA
            // that land in the hot loop (extra CVTSI2SD latency + register churn in
            // the FP reduction chain; clang hoists each to ONE). The pre-SSA CSE ran
            // BEFORE unroll so it never saw these; run it here so the redundant
            // copies collapse to a single def (COPY), which DCE then cleans. This is
            // the nested_fp full-unroll regression (asm-diffed vs clang).
            { CFG_PASS_TIME("PostUnroll.CSE");
              changed |= am.runTransform<SsaCommonSubexprElimination>(cfg); }
            { CFG_PASS_TIME("PostUnroll.DCE");
              changed |= am.runTransform<DeadCodeElimination>(cfg); }
            { CFG_PASS_TIME("PostUnroll.Analyses");
              am.getResult<ReachabilityAnalysis>(cfg);
              am.getResult<DominanceAnalysis>(cfg); }
            if (!changed) break;
            anyChange = true;
        }
        if (iter == kFoldRounds)
            cfgReportCapExhausted("Ssa::PostUnrollSimplify",
                                  cfg.function ? cfg.function->name.c_str() : nullptr,
                                  iter, kFoldRounds);
        return anyChange;
}

// PHORM_REASSOC_ORDER. Default (empty) is EARLY -- simplify+reassociate, THEN the loop passes,
// which is LLVM's order. `late` restores the original slot for A/B; `both`
// is GCC's shape (pass_reassoc early_p=true AND early_p=false).
static const std::string& reassocOrder() {
    static const std::string order = kReassocOrder.asStr();
    return order;
}
static bool reassocEarly() { return reassocOrder() != "late"; }   // "" / early / both
static bool reassocLate() { return reassocOrder() == "late" || reassocOrder() == "both"; }

// The full-unroll simplify (early order), the late unroll slot over the loops full unrolling
// made innermost, the second ParallelAcc / induction-rebase runs, and SLP.
void SsaPipeline::lateUnrollPasses(CFG& cfg, AnalysisManager& am, SsaUnrollRecord& u) {
    auto& [runLoopUnroll, kGpr, kXmm, didEqExitUnroll, didUnroll, didFullUnroll,
           didEarlyExitUnroll, madeInnermost, vectorizedMain] = u;
    auto simplify = [&]() -> bool { return postUnrollSimplify(cfg, am); };
    if (didFullUnroll && reassocEarly())
        runSsaPass(PassId::SsaPostUnrollSimplify, cfg, am, simplify);

    // LATE UNROLL SLOT: a loop that full unrolling made innermost. It was not a candidate
    // in the slot above (it still had a child), and the nested rounds offer only
    // const-trip loops, so a runtime-bound one got no partial-unroll decision at all --
    // and could not usefully get one there, with its child's copies still in its body.
    // The simplify above is what shrinks it: nested_rt's outer loop is 543 instructions
    // after the full unroll and 27 after it. LLVM's order is the same in effect: full
    // unroll in the loop-simplification pipeline, runtime unroll late.
    //
    // CLOSE FIRST, as LLVM runs IndVarSimplify and LoopDeletion before its runtime
    // unroll: a loop whose result is computable becomes no loop at all, and unrolling
    // it first hides the closed form -- nested_ct's constant nest went 0.02 -> 557 us.
    static const bool lateUnroll = kLateUnroll.asBool();
    if (lateUnroll && reassocEarly() && !madeInnermost.empty()) {
        closeComputableLoops(cfg, am);
        FlatSet<const BasicBlock*> only = madeInnermost;
        // The loops full unrolling made innermost are offered to the vectorizer here, their
        // bodies now straight-line (nested_fp's k loop over a constant 8x8 nest); a vector
        // loop it makes is the late unroller's too, as the main slot interleaves its own.
        static const bool lateVectorize = kLateLoopVectorize.asBool();
        bool lateVectorized = false;
        if (runVectorize_ && kLoopVectorize && lateVectorize)
            runSsaPass(PassId::SsaLateLoopVectorize, cfg, am, [&]() -> bool {
                FlatSet<const BasicBlock*> bodies;
                lateVectorized = runLateLoopVectorizer(cfg, am, madeInnermost, bodies);
                only.insert(bodies.begin(), bodies.end());
                return lateVectorized;
            });
        // Full unrolling turned an inner vector loop into one vector operation: what the loop
        // around it reads or accumulates at one address moves out of it now, before the
        // unroller copies the body.
        bool splitExits = false;
        if (runVectorize_)
            runSsaPass(PassId::SsaVectorLoopExits, cfg, am, [&]() -> bool {
                splitExits = dedicateVectorLoopExits(cfg, am, only);
                return splitExits;
            });
        if (lateVectorized || vectorizedMain) licmAfterVectorize(cfg, am);
        FlatSet<const BasicBlock*> lateInnermost;
        if (unrollSlot(cfg, am, u, PassId::SsaLateUnroll, &only, lateInnermost))
            runSsaPass(PassId::SsaPostUnrollSimplify, cfg, am, simplify);
    }
    // The loops the first ParallelAcc run skipped (2.1a), now simplified, closed where
    // their result is computable, and late-unrolled.
    if (runLoopUnroll_ && !madeInnermost.empty())
        runSsaPass(PassId::SsaParallelAcc, cfg, am, [&]() -> bool {
            ParallelAccumulators pa;
            pa.onlyHeaders = &madeInnermost;
            return pa.run(cfg, am);
        });
    if (runLoopUnroll_ && !madeInnermost.empty())
        runSsaPass(PassId::SsaInductionRebase, cfg, am, [&]() -> bool {
            InductionRebase ir;
            ir.onlyHeaders = &madeInnermost;
            return ir.run(cfg, am);
        });
    // The vectorizer's i64 lane multiplies, one op through both ParallelAcc runs (which
    // split a product over it), as the three `vpmuludq` AVX2 computes them.
    if (runVectorize_ && (kTraceLoopVec || kLoopVectorize))
        runSsaPass(PassId::SsaLowerVecMulQ, cfg, am, [&]() -> bool { return lowerLaneMulQ(cfg) != 0; });
    // V4: SLP on the straight-line code the loop vectorizer and unrolling leave (where LLVM
    // runs SLPVectorizerPass), before FpContract fuses its multiplies and adds.
    static const bool slpOn = kSlpVectorize.asBool();
    const bool slp = runVectorize_ && slpOn;
    // The selects a full unroll left as diamonds, converted first: a fixed-width body's
    // `a[k] == 0 && x <= 0 ? i : a[k]` is a diamond a lane, splitting the lanes into one block
    // each, and an SLP tree is one block's. Before the unroll their arms load the lanes' local
    // buffers (no arm to speculate); after it the buffers are registers. LLVM's SimplifyCFG
    // forms the selects ahead of its SLP vectorizer the same way.
    static const bool slpIfConvert = kSlpIfConvert.asBool();
    static const bool noIfConvert = kNoIfConvert.asBool();
    if (slp && slpIfConvert && !noIfConvert && didFullUnroll)
        runSsaPass(PassId::SsaIfConvertSsa, cfg, am, [&]() -> bool {
            bool changed = false;
            ifConvertToFixpoint(cfg, am, IfConvSlot::Late, true, changed);
            return changed;
        });
    // Dead stores out of SLP's way, as LLVM runs DSEPass after its full unroll and SROA and
    // before SLPVectorizerPass. Every local starts zeroed, so a buffer whose lanes the unrolled
    // code then writes carries a MEM_ZERO those writes made dead; SLP may not move a load
    // across it, and the late DSE that removes it runs after SLP.
    if (slp && runDSE_ && didFullUnroll)
        runSsaPass(PassId::SsaPreSlpDSE, cfg, am,
                   [&]() -> bool { return am.runTransform<DeadStoreElimination>(cfg); });
    FlatSet<const BasicBlock*> slpLoops;
    if (slp)
        runSsaPass(PassId::SsaSlpVectorize, cfg, am, [&]() -> bool { return runSlpVectorizer(cfg, am, slpLoops) != 0; });
    // The loops SLP vectorized, offered to the unroller again (slp-unroll): before SLP their
    // bodies were source-unrolled scalar code the unroller leaves alone (a wide body), after it
    // one vector iteration whose test and IV steps a second copy halves, as the loop vectorizer's
    // own loops are interleaved. LLVM's runtime unroll runs after its SLP vectorizer the same way.
    // Read live, once a function, so a test's FlagOverride reaches it (as loop-vectorize-flat-map).
    if (kSlpUnroll.asBool() && !slpLoops.empty() && runLoopUnroll_) {
        FlatSet<const BasicBlock*> postSlpInnermost;
        if (unrollSlot(cfg, am, u, PassId::SsaPostSlpUnroll, &slpLoops, postSlpInnermost))
            runSsaPass(PassId::SsaPostUnrollSimplify, cfg, am, simplify);
    }
}

// PHORM_FP_LOAD_FOLD over the opt-level default: an explicit set overrides it.
static bool fpLoadFoldOn(bool optDefault) {
    static const bool fpLoadFoldOverridden = kFpLoadFold.isOverridden();
    static const bool fpLoadFoldValue = kFpLoadFold.asBool();
    return fpLoadFoldOverridden ? fpLoadFoldValue : optDefault;
}

// Steps 2.35d-2.36b and the post-LSR cleanup: loop strength reduction, closed forms again,
// FP contraction and the FP / vector load folds, the late full-unroll simplify, and the
// vectorizer's gathers.
void SsaPipeline::lsrAndFpFolds(CFG& cfg, AnalysisManager& am, const SsaUnrollRecord& u) {
    const auto& [runLoopUnroll, kGpr, kXmm, didEqExitUnroll, didUnroll, didFullUnroll,
                 didEarlyExitUnroll, madeInnermost, vectorizedMain] = u;
    // With IVOPTS run ahead of the unroller, the vector loops keep what it chose: re-pricing an
    // unrolled body charges every copy's indexed access (addrCost x U) against one pointer
    // increment, and at U = 8 traded ger's one shared index for three pointer IVs and a spill.
    const LoopScope lsrScope = ivoptsBeforeUnroll() ? LoopScope::NonVectorLoops : LoopScope::AllLoops;
    runLsrPass(cfg, am, lsrScope);

    // ------------------------------------------------------------------
    // 2.35e. Exit-value replacement then dead-loop deletion.
    // Runs AFTER guard elimination (which folds a provably-entered loop's guard,
    // leaving a single-predecessor exit block -> a uniform, dominated exit value)
    // and LSR. rewriteLoopExitValues replaces a post-loop use of a counted IV with
    // its closed form (making the IV dead outside the loop); deleteDeadLoops then
    // removes the now side-effect-free, dead-output, provably-terminating loop.
    // PHORM_SCEV && PHORM_LOOP_DELETE gated, default-off.
    // ------------------------------------------------------------------
    closeComputableLoops(cfg, am);

    // 2.36b. FP load-op fusion: the SSE mirror of foldLoadIntoAlu. Fuse a
    // single-use MOVSD_RM load (through one interposed XMM copy) into a consuming
    // scalar-double SSE op -> `mulsd xd, [base + index*scale + disp]`
    // (MULSD_RM_MEM..) -- the per-element shape clang/msvc emit in the matmul
    // inner loop. Runs AFTER LSR ON PURPOSE: LSR first hoists the row base and
    // peels the unrolled per-copy displacement into the load's SIB address, then
    // this fuses that already-address-folded load into the SSE op, so the fused
    // operand carries the full `[nb + iv*8 + k*8]` -- the clang shape. (At 2.2c it
    // pre-empted LSR by consuming the loads, so an unrolled loop lost its base hoist
    // entirely: 6.5x regression.)
    //
    // DEFAULT-ON at O2 (runFpLoadFold_ from PipelineConfig). PHORM_FP_LOAD_FOLD
    // overrides at any level: =0 forces off, any other value forces on (A/B
    // testing). Movapd FP copies avoid the partial-register-merge serialization
    // that would otherwise make fusion a 6.6x regression on unrolled loops.
    const bool doFpLoadFold = fpLoadFoldOn(runFpLoadFold_);
    // FP contraction before the load and constant folds, so a load or a
    // constant can still become the fused op's memory operand. At EVERY level the SSA
    // pipeline runs: a program's floating-point results must not depend on -O. The one
    // exception is the legacy allocator, -O0's default, which runs no SSA pass (fp_contract.h).
    runSsaPass(PassId::SsaFpContract, cfg, am, [&]() -> bool {
        const size_t n = contractFpMulAdd(cfg);
        const size_t neg = foldNegatedFmaAddends(cfg);
        if ((n || neg) && cfgDebugActive())
            CFG_DEBUG_PRINT("FpContract", "%s: contracted %zu multiply-add(s), folded %zu negated addend(s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", n, neg);
        return n + neg != 0;
    });
    if (doFpLoadFold)
        runSsaPass(PassId::SsaFoldFpLoadIntoSse, cfg, am, [&]() -> bool {
            const size_t c = combineLoadReinterpret(cfg);
            size_t n = foldFpLoadIntoSse(cfg) + c;
            if (n && cfgDebugActive())
                CFG_DEBUG_PRINT("FpLoadFuse", "%s: fused %zu load(s) into SSE ops\n",
                                cfg.function ? cfg.function->name.c_str() : "?", n);
            return n != 0;
        });
    // The vector load fold: only a function holding vector values has anything
    // to fuse (the mask-build idiom's loads).
    static const bool vecLoadFold = kVecLoadFold.asBool();
    if (vecLoadFold && cfg.function && cfg.function->vectorBytes)
        runSsaPass(PassId::SsaFoldVecLoad, cfg, am, [&]() -> bool {
            size_t n = foldVecLoadIntoVex(cfg);
            if (n && cfgDebugActive())
                CFG_DEBUG_PRINT("VecLoadFuse", "%s: fused %zu load(s) into VEX ops\n",
                                cfg.function->name.c_str(), n);
            return n != 0;
        });

    // Self-invalidate: sinks FP consts into `_RM` operands (changes liveness).
    // Previously relied on a downstream barrier ("2.5 invalidate below"); now
    // covers its own mutation so that barrier can be dropped.
    if (foldFpConstOperands(cfg, am)) am.invalidate(ChangeKind::Instrs);

    // ------------------------------------------------------------------
    // 2.5. Constraint-driven live-range splits.
    //
    // At every operand whose ISA / ABI pin point is encoded in
    // `inphorm::operandConstraints` (IDIV's dividend → RAX, IMOD's
    // result → RDX, shift's count → RCX), insert a `freshVReg = COPY orig`
    // COPY just before the constraint and add a soft preferred-colour hint
    // on freshVReg pointing at the requested physreg. The original vreg
    // keeps its global freedom; only the narrow split inherits the pin.
    //
    // The result map is merged into the broader preferred-colours map fed
    // to ChordalColorer below. Stored here on the function so the cached
    // ssa_pipeline pre-spill IR dump shows the splits (they're visible to
    // BeladySpill's pressure analysis), and so a later debug pass can
    // diff against the pre-split form.
    //
    // The COPY adds 1 to the live set across the split point. The split is
    // chosen at a USE, so the fresh vreg is live only from the COPY to the
    // very next instruction — minimal pressure impact (one extra concurrent
    // value at a single program point, often shadowed by the use itself
    // killing the original).
    // ------------------------------------------------------------------
    // Simplify-after-unroll (LLVM's simplify->unroll->simplify). The unroller
    // clones the loop body U times INCLUDING each copy's IV increment; once
    // foldAddressModes/LSR peel the cloned `iv+k` addressing into base+const
    // displacements, those per-copy increments are DEAD (matmul `tiled`:
    // ~6 dead lea/add per 4-elem iter -> ~1.5 instr/elem). The only DCE runs
    // pre-SSA (OptimizationPipeline), before this dead code exists, so without a
    // post-unroll sweep it survives to codegen. Gated on the unroller having
    // fired -> zero cost on the common path; the functions that unroll are small
    // hot kernels (the compile-time-dominant giant functions are not innermost
    // counted loops, so they never reach here). runTransform pulls Liveness and
    // auto-invalidates on Instrs.
    // The const-fold / branch-fold / block-merge simplify is the FULL-unroll
    // cleanup (collapse the per-copy constant branches). It must NOT run after a
    // plain PARTIAL unroll (unrollOne) -- partial unroll keeps loop phis, and
    // mergeStraightLineBlocks does not yet maintain a merged block's successor
    // phis, which corrupts them -> CssaIsolate crash on matmul. Gate on the
    // full-unroll flag; partial unroll keeps its original DCE-only cleanup.
    // Also fire when operator strength reduction ran: it redirects a body
    // value's uses onto a materialized IV, leaving the old mul/shl chain dead (the
    // pre-LSR DCE ran before that dead code existed). Same plain-DCE cleanup, no
    // full-unroll branch collapse involved.
    //
    // ...and equally when LSR's ADDRESS-MODE rewrite ran, for the same reason:
    // re-pointing a memop at `[hoistedBase + phi*scale + disp]` drops the last
    // use of whatever computed the old address, and nothing collected it. matmul
    // carried a `lea ebx, [rdx + rdi]` written on every one of ~33.5M trips and
    // never read -- the B index materialized while every B access folded to
    // `[r8 + rdi*8 + N]`. The gate above missed it because that kernel needs
    // neither a partial unroll nor OSR to reach the dead state.
    // The same rewrites leave REDUNDANT computations as well as dead ones, and
    // DCE cannot touch those -- every copy is used. LSR expands each address
    // term at the preheader of the outermost loop it stays invariant in, so one
    // term serving several loops in a nest is materialized once per loop; on the
    // unrolled tiled matmul a single `(i*n)*8` came out THREE times (the loop's
    // own preheader plus the unrolled main and remainder preheaders), each into
    // its own vreg and its own spill slot, with the reloads to read them back.
    // Where one copy dominates another CSE collapses them; where they are on
    // genuinely disjoint paths (main vs remainder) it correctly leaves both.
    // This is the MachineCSE that runs after LSR in LLVM's pipeline; the CSE in
    // the unroll fixpoint above runs BEFORE LSR and never sees these.
    // CSE leaves COPYs behind, so DCE follows it here as it does there.
    //
    // Every function, not only one the unroller or LSR rewrote: address folding, load
    // folding, constant propagation and jump threading leave the same dead values and copies
    // behind them. A pass with nothing changed since it last found nothing does not run.
    {
        static const bool postLsrCse = kPostLsrCse.asBool();
        if (postLsrCse)
            runSsaPass(PassId::SsaPostUnrollCSE, cfg, am,
                       [&]() -> bool { return am.runTransform<SsaCommonSubexprElimination>(cfg); });
        // Between the CSE and the DCE, because DCE can only delete a copy whose
        // result NOBODY READS and the copies that matter here all have a reader.
        // Propagation is what turns one into the other; without it the DCE above
        // is only reaching the copies that were already dead.
        //
        // This is the only copy propagation that runs after the UNROLLER. The
        // `Pre::CopyProp` pair runs before SSA construction, and the SsaMid block
        // that holds the other CopyProp slot is gated on kMidlevelSsa (off), so
        // every copy the unroller CLONES INTO EACH BODY COPY has until now
        // survived to codegen -- `mov vN, vLen ; cmp vI, vN` once per unrolled
        // iteration in a bounds-checked `at()` loop, where CMP writes nothing and
        // so nothing constrains the copy at all.
        //
        // These copies are MOV_RR, not COPY, and CopyPropagation treats a
        // full-width same-class MOV_RR as a copy only with the widening. LLVM's
        // MachineCopyPropagation sits in the same place, after MachineCSE.
        runSsaPass(PassId::SsaMidCopyProp, cfg, am,
                   [&]() -> bool { return am.runTransform<CopyPropagation>(cfg); });
        runDcePass(PassId::SsaPostUnrollDCE, cfg, am);
    }
    if (didFullUnroll && reassocLate())
        runSsaPass(PassId::SsaPostUnrollSimplify, cfg, am,
                   [&]() -> bool { return postUnrollSimplify(cfg, am); });

    // The loop vectorizer's gathers, each given an all-ones mask right before it. The gather
    // zeroes it; Ssa::TieGatherMasks gives a shared one a copy per gather before colouring.
    if (runVectorize_ && (kTraceLoopVec || kLoopVectorize))
        runSsaPass(PassId::SsaLowerVecGather, cfg, am, [&]() -> bool { return lowerVecGathers(cfg) != 0; });
}

// Step 2.5's splits (see applyConstraintSplits), and the colour hints they record.
static ConstraintSplits constraintSplitsPass(CFG& cfg, AnalysisManager& am) {
    ConstraintSplits constraintSplits;
    runSsaPass(PassId::SsaConstraintSplits, cfg, am, [&]() -> bool {
        constraintSplits =
            applyConstraintSplits(cfg, cfg.function->useRspAddressing);
        if (livenessTraceEnabled())   // PHORM_LIVENESS_TRACE : constraint-split activity per fn
            std::fprintf(stderr, "[SPLITS] fn=%s inserted=%zu rd-hints=%zu\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                constraintSplits.inserted, constraintSplits.hints);
        // Splits insert COPYs -- instruction-only (Instrs), CFG structure intact.
        // The funnel invalidates only when `mutatedIR`: rd-side hints don't change
        // the IR, so reporting not-modified when nothing was split avoids a
        // spurious liveness rebuild.
        return constraintSplits.mutatedIR;
    });
    return constraintSplits;
}

// Steps 2.9 on: the late if-conversion, SsaSimplifyCfg with its reassociation, and the late
// CSE / load-CSE / SimplifyCfg / ConstProp chain that follows it.
void SsaPipeline::lateSimplify(CFG& cfg, AnalysisManager& am) {
    // ------------------------------------------------------------------
    // 2.9. SSA if-conversion : lower `cond ? a : b` diamonds to
    // CMOVcc / MAXSD / MINSD / MAXSS / MINSS BEFORE SpillColor so the
    // coloring sees the hoisted arm interference. See the pass body
    // for the pattern. When it fires, the arm blocks become empty and
    // reachability collapses them ; the phi at the merge block gets
    // NOP'd since its value is now defined directly in entry.
    // ------------------------------------------------------------------
    runSsaPass(PassId::SsaIfConvertSsa, cfg, am, [&]() -> bool {
        static const bool noIfConvert = kNoIfConvert.asBool();
        if (noIfConvert) return false;   // A/B toggle
        // The sweep rebuilds the edges itself: a multi-predecessor merge's phi is fixed up
        // against the rebuilt predecessor list, so a second rebuild here would scramble it.
        size_t converted = [&]{ CFG_PASS_TIME("Ssa::IfConvert::Diamonds");
                                return ifConvertSsaDiamonds(cfg, am, IfConvSlot::Late); }();
        if (converted && cfgDebugActive())
            CFG_DEBUG_PRINT("IfConvertSsa",
                "%s : converted %zu SSA diamond(s)\n",
                cfg.function ? cfg.function->name.c_str() : "?", converted);
        return converted != 0;
    });
    // Every select still standing, past the vectorizers; the dead-code pass after the CFG
    // simplify below takes their arms.
    runSsaPass(PassId::SsaSelectSetcc, cfg, am, [&]() -> bool {
        return foldSelectsToSetcc(cfg, /*countsOnly=*/false) != 0;
    });

    // SSA CFGSimplify: phi-maintaining
    // structural simplification -- merge-into-pred + fold-branch-to-common-dest +
    // remove-unreachable, to a fixpoint. Runs LAST in SsaOpt (pre-phi_destruct,
    // after every loop opt incl. LoopExitValues), so the general fold engine is in
    // place for the per-exit rewrite to feed. Gated PHORM_CFG_SIMPLIFY_SSA.
    runSsaPass(PassId::SsaSimplifyCfg, cfg, am, [&]() -> bool {
        // It fuses the split loop-exit into the canonical [PHI; CMP; Jcc; JMP]
        // merge and the per-exit rewrite rewrites the completion arg; the
        // correlated-merge threader then fires on that fused shape -- its early
        // SsaJumpThread slot saw the un-fused split and bailed. The MISMATCH edge
        // threads via isKnownPredicate's symbolic `iv < counted-bound` fact
        // (j < nlen). The bypass-loses-def guard keeps it sound when the merge
        // also holds a downstream-used straight-line def (gzip_decompress's v210).
        bool c;
        { CFG_PASS_TIME("SimplifyCfg::Ssa"); c = simplifyCfgSSA(cfg, am); }
        // The late slot, past if-conversion and the vectorizers, is the one that splits merges:
        // a branch still here is one nothing else takes.
        { CFG_PASS_TIME("SimplifyCfg::Thread");
          if (threadJumps(cfg, am, /*splitMerges=*/true) != 0) { am.invalidate(); c = true; } }
        // Reassociate here, not only in the post-unroll fixpoint. A fully
        // unrolled nest leaves each copy in its OWN block, so at that earlier
        // point every chain is ~3 adds of distinct operands and there is
        // nothing to regroup; the copies only become one straight-line block
        // once CfgSimplify above has run. That is where an 8x8 nest finally
        // presents as the 128-add chain this pass exists to collapse.
        { CFG_PASS_TIME("SimplifyCfg::Reassoc");
          if (runReassoc_ && reassociateAddChains(cfg) != 0) { am.invalidate(ChangeKind::Instrs); c = true; } }
        // Same reasoning as the reassociation above, and the same placement: a
        // partially-unrolled loop's copies only share one block once CfgSimplify
        // has run, and `(i+k)-1` is not visible as a foldable chain until then.
        { CFG_PASS_TIME("SimplifyCfg::FoldCancel");
          if (runReassoc_ && foldCancellingAddChains(cfg) != 0) { am.invalidate(ChangeKind::Instrs); c = true; } }
        return c;
    });

    // DCE the defs the reassociation above just orphaned. Collapsing a chain
    // stops reading the values that fed its addends, and on a PARTIALLY
    // unrolled loop nothing else will ever clear them: the post-unroll fixpoint
    // that carries the other DCE is gated on `didFullUnroll`, and the
    // post-LSR DCE runs BEFORE this slot. So the freed work survived all the
    // way into the emitted bytes -- `iter_sum_n`'s body kept three dead
    // `lea edi,[r11+k]` after its four addends resolved onto the loop phi,
    // handing back most of what the collapse had just won.
    //
    // This is the same pairing the post-LSR slot states in its own comment
    // ("CSE leaves COPYs behind, so DCE follows it here as it does there").
    runDcePass(PassId::SsaPostUnrollDCE, cfg, am);

    // CSE once more, because the fold above MINTS duplicates. Copy k's index was
    // `(i+k)-1` and copy k-1's was `i+(k-1)`: two different expressions until the
    // fold rewrites the first, and two IDENTICAL ones immediately after. Nothing
    // between here and the earlier CSE would notice, so the load and the store
    // that share an address keep separate index vregs and the forwarding below
    // finds nothing to prove.
    // One read for the three late-CSE gates below.
    static const bool skipLateCse     = kSkipLateCse.asBool();
    if (runReassoc_ && !skipLateCse)
        runSsaPass(PassId::SsaPostUnrollCSE, cfg, am,
                   [&]() -> bool { return am.runTransform<SsaCommonSubexprElimination>(cfg); });

    // Load-CSE again, for the same reason as the CSE above and it must follow
    // it. The early run (2.05) sees redundant EXTENSIONS still in place:
    // `emitCallReturnExtension` widens an index IN PLACE, so a second array
    // access re-widens the already-widened value and every expression built on
    // it -- shift, address add, the load itself -- gets a fresh vreg. Two
    // identical loads therefore have different base registers and nothing can
    // pair them. ElimRedundantExt collapses that movx-of-movx, but it runs after
    // the early load-CSE, so the cleanup arrives too late to be used.
    //
    // Measured on bench/kernels/indirect_mem.phorm:histogram_u8, where
    // `bins[data[i] & 255] = bins[data[i] & 255] + 1` loaded data[i] twice and
    // recomputed the index twice with it.
    if (runLoadCSE_ && !skipLateCse)
        runSsaPass(PassId::SsaLoadCSE, cfg, am,
                   [&]() -> bool { return am.runTransform<LoadCSE>(cfg); });

    // NOTE: a CopyProp here would not remove the copy load-CSE leaves, and it
    // costs register pressure -- test_shallow_fold_pressure's memmem-verify shape
    // spills 8 bytes against an invariant of 0 under framed -O2. Load-CSE deletes
    // the redundant load and renames its uses instead of emitting a copy, so
    // there is nothing for a CopyProp to do here.

    // ... and CSE once more AFTER load-CSE. The order is a chain, each step feeding
    // the next: ElimRedundantExt collapses the re-widen, CSE unifies the ADDRESS
    // expressions, load-CSE unifies the LOADS those addresses feed, CopyProp
    // removes the copy load-CSE left behind, and only now are the expressions
    // built ON the loaded value identical.
    if (runLoadCSE_ && runReassoc_ && !skipLateCse)
        runSsaPass(PassId::SsaPostUnrollCSE, cfg, am,
                   [&]() -> bool { return am.runTransform<SsaCommonSubexprElimination>(cfg); });

    // The load-CSE and CSE above just gave one name to values SsaSimplifyCfg saw under two,
    // so branches it could not decide now are. uset's `contains` is the case: its second
    // `cap == 0` test reads a capacity load that merges with the first only after SimplifyCfg's
    // threading has cut the null path both ran on.
    static const bool lateSimplifyCfg = kLateSimplifyCfg.asBool();
    if (lateSimplifyCfg)
        runSsaPass(PassId::SsaLateSimplifyCfg, cfg, am,
                   [&]() -> bool { return simplifyCfgSSA(cfg, am); });

    // Constant propagation once more, after jump threading. The threader copies a merge
    // into each predecessor, and a copy reached from the arm that set a value to a constant
    // computes with that constant -- `xor eax, eax ; cmp rcx, rax` and `shl rax, 1` on a
    // known 0 in string.ensure_capacity -- while the last ConstProp ran before threading.
    // LLVM runs InstCombine and SCCP after JumpThreading for the same reason.
    static const bool lateConstProp = kLateConstProp.asBool();
    if (lateConstProp)
        runSsaPass(PassId::SsaLateConstProp, cfg, am,
                   [&]() -> bool { return am.runTransform<ConstantPropagation>(cfg); });
}

// The remat-chain hoist (2.35) again, for a pass that mints a loop-invariant constant inside
// a loop after the early hoist ran: left there it is rematerialized every iteration where
// clang hoists one `movabs`.
static void lateRematHoistPass(CFG& cfg, AnalysisManager& am) {
    static const bool lateRematHoist = kLateRematHoist.asBool();
    if (!lateRematHoist) return;
    runSsaPass(PassId::SsaLateRematHoist, cfg, am, [&]() -> bool {
        am.getResult<LoopAnalysis>(cfg);
        size_t n = hoistRematChains(cfg, am);
        if (n && cfgDebugActive())
            CFG_DEBUG_PRINT("RematHoist", "%s: late hoisted %zu remat chain(s) out of loops\n",
                            cfg.function ? cfg.function->name.c_str() : "?", n);
        return n != 0;
    });
}

// The late remat-chain hoist and address-mode fold, then the memory group: store-to-load
// forwarding, the carried load, dead stores and read-modify-write fusion.
void SsaPipeline::lateMemoryPasses(CFG& cfg, AnalysisManager& am) {
    static const bool skipCarriedLoad = kSkipCarriedLoad.asBool();
    static const bool skipMemRmw      = kSkipMemRmw.asBool();
    // SsaSimplifyCfg's compare-chain fold mints its bit-test mask inside the loop.
    lateRematHoistPass(cfg, am);

    // Address-mode folding a THIRD time, and this is the run that catches an
    // unrolled pointer walk. Both earlier slots (2.2 and the index-only re-run)
    // are upstream of two passes that CREATE the foldable shape:
    //
    //   - BSwapRecognize collapses the four byte loads of a big-endian u32 read
    //     into ONE dword load. Before it, the moving pointer `p+4k` has four
    //     address uses, the fold's single-use guard declines every one of them
    //     -- correctly, since decomposing a live node only keeps its leaves
    //     alive (the matmul_tiled +6.35% recorded in amMatchAddr) -- and after
    //     it that same pointer has exactly ONE use.
    //   - the reassociation in SsaSimplifyCfg above rebases each unrolled copy's
    //     pointer onto the loop's base (`(((p+4)+4)+4)` -> `p+12`), which turns
    //     a chain nothing could walk into a one-link `ADD_RI` off a live base.
    //
    // Neither had run when the earlier slots did, so on sha1's load16 loop every
    // unrolled copy kept `lea r11,[r9+4]` plus a disp-0 access where the
    // displacement belongs in the access itself -- 5 instructions per word
    // against gcc's 3 (gcc reaches the same shape via ivopts + fwprop2).
    //
    // BEFORE the memory group below on purpose: store-to-load forwarding and
    // MemRmw prove aliasing by address identity, and a load folded to
    // `[base + 4]` matches a store folded the same way, where `[t1 + 0]` and
    // `[t2 + 0]` off two different bumped copies do not.
    runSsaPass(PassId::SsaFoldAddrModes, cfg, am, [&]() -> bool {
        auto scevRes = am.getResult<ScalarEvolutionAnalysis>(cfg);
        size_t n = foldAddressModes(cfg, scevRes.get(), /*indexOnly=*/false);
        if (n && cfgDebugActive())
            CFG_DEBUG_PRINT("AddrModeFold", "%s: post-reassoc folded %zu mem op(s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", n);
        return n != 0;
    });

    // Needs the FOLDED index (the fold above is what exposes `(v + w)` as an index), and
    // precedes the DCE below, which removes the add the rewrite orphans.
    static const bool hoistInvIndex = kAddrHoistInvIndex.asBool();
    if (hoistInvIndex)
        runSsaPass(PassId::SsaHoistIndexAddend, cfg, am, [&]() -> bool {
            size_t n = hoistInvariantIndexAddends(cfg, am);
            if (n && cfgDebugActive())
                CFG_DEBUG_PRINT("AddrModeFold", "%s: re-based %zu mem op(s) off a hoisted index addend\n",
                                cfg.function ? cfg.function->name.c_str() : "?", n);
            return n != 0;
        });

    // DCE what that fold just orphaned: a consumed `ADD_RI` / COPY is only dead
    // once its last address use has absorbed it, and the DCE slots above all run
    // before the fold. Without this the adds stay and the fold has bought a
    // shorter dependence chain but no instructions.
    runDcePass(PassId::SsaPostUnrollDCE, cfg, am);

    // Store-to-load forwarding, AGAIN and this time where it can pay. The early
    // run (2.055) sees a rolled loop, where the load and the store are genuinely
    // different elements -- `dst[i-1]` and `dst[i]` -- and there is nothing to
    // forward. The opportunity is created BY unrolling: copy k's load of
    // dst[i+k-1] reads exactly what copy k-1 stored, in the same block. It has
    // to come after the index arithmetic has been folded and CSE'd, or the two
    // accesses still name different vregs and no MustAlias proof exists.
    if (runStoreToLoad_)
        runSsaPass(PassId::SsaStoreToLoad, cfg, am,
                   [&]() -> bool { return am.runTransform<StoreToLoad>(cfg); });

    // The ONE reload the pass above cannot reach: the value crossing the back
    // edge. Runs after it, so the only remaining load in the body is that one.
    if (runStoreToLoad_ && !skipCarriedLoad)
        runSsaPass(PassId::SsaCarriedLoad, cfg, am,
                   [&]() -> bool { return am.runTransform<LoopCarriedLoad>(cfg); });

    // Dead-store elimination AGAIN, after the folds and forwarding that remove readers.
    // The early run (2.06) precedes the fold chain, so a read about to disappear still
    // keeps its writes: a spliced destructor's free path loads the string's heap pointer
    // until its SSO test folds, which is after 2.06, so the temporary's MEM_ZERO and
    // MEM_COPY survived into a slot nothing read. LLVM likewise runs DSE late, after GVN
    // and SimplifyCFG.
    if (runDSE_)
        runSsaPass(PassId::SsaDSE, cfg, am,
                   [&]() -> bool { return am.runTransform<DeadStoreElimination>(cfg); });

    // Read-modify-write on GENERAL memory: `load [a]; add K; store [a]` becomes
    // one `add [a], c`. Last of the memory group on purpose -- the forwarding
    // passes above remove the loads they can, and whatever load/store pair is
    // still standing on ONE address is what this fuses. See the header for why
    // no alias proof is needed and why the constant lands in a register.
    if (runStoreToLoad_ && !skipMemRmw) {
        runSsaPass(PassId::SsaMemRmw, cfg, am,
                   [&]() -> bool { return am.runTransform<MemRmwFuse>(cfg); });
        // DCE AFTER the fuse, because the fuse ORPHANS code it does not consume.
        // It NOPs the load, the ALU and the copies it walked, but the address
        // chain that fed the load is left standing -- and once the load is gone,
        // that chain is dead. histogram_u8 kept a `movx` per unrolled element
        // whose only consumer had just been folded away.
        //
        // It is not only wasted instructions: the orphan keeps a USE on the
        // value it widened, and foldMaskedLoadNarrow's single-use rule then
        // refuses to fold `load dword; and 255` into a `movzx byte`. So the dead
        // code suppresses a live optimization, which is why this runs here and
        // not merely as tidying.
        runDcePass(PassId::SsaPostUnrollDCE, cfg, am);
    }
}

// The last SSA transforms before the spiller (2.93-2.95): the sdiv sign branch, the arm
// speculation, the reduction cost, the latch IV sink, the extension and wide-load narrowing,
// and the call splits.
void SsaPipeline::finalSsaPasses(CFG& cfg, AnalysisManager& am) {
    // Reduction cost LAST among the SSA transforms, deliberately: it counts the
    // instructions in each loop body, so every transform that adds or removes
    // them -- unroll, DCE, LICM, SimplifyCfg's block fusion -- must already have
    // run or the charge describes IR that will not execute.
    //
    // It does NOT see the spill/reload code Belady inserts after this point, so
    // the count is a mild undercount on high-pressure loops. Accepted: spills
    // are a property of register pressure rather than of the work the loop does,
    // and a charge that moved with allocator decisions would be harder to
    // reason about than one that tracks the program.
    // 2.93. A signed /2^n on a loop-carried cycle, in a loop that keeps its dividend
    // non-negative, rounds behind a branch instead of a data dependency (msvc's
    // binary_search). After every if-conversion slot, so nothing folds the branch back.
    static const bool sdivSignBranch = kSdivSignBranch.asBool();
    if (sdivSignBranch)
        runSsaPass(PassId::SsaSdivSignBranch, cfg, am,
                   [&]() -> bool { return branchLoopSdivFixups(cfg, am) != 0; });

    // 2.931. Cheap arms move above their tests (gcc ifcvt IF-CASE-1), after every
    // if-conversion slot: a triangle is a select's, and only a multi-way merge's arms are
    // left. A switch becomes its compare chain first so its cases are arms too.
    static const bool lowerSwitch = kSsaLowerSwitch.asBool();
    if (lowerSwitch) {
        bool lowered = false;
        runSsaPass(PassId::SsaLowerSwitch, cfg, am, [&]() -> bool {
            lowered = lowerSwitchesToCompareChains(cfg) != 0;
            return lowered;
        });
        // A switch of constants is a 64-bit immediate shifted by the case: in a loop that
        // immediate is loaded every trip unless it is hoisted now (`switch-table-hoist`).
        static const bool hoistTable = kSwitchTableHoist.asBool();
        if (lowered && hoistTable) lateRematHoistPass(cfg, am);
    }
    static const bool speculateArms = kSpeculateArms.asBool();
    if (speculateArms)
        runSsaPass(PassId::SsaSpeculateArms, cfg, am,
                   [&]() -> bool { return speculateCheapArms(cfg, am) != 0; });

    runSsaPass(PassId::SsaReductionCost, cfg, am, [&]() -> bool {
        return stampReductionCosts(cfg, am);
    });
    runSsaPass(PassId::SsaInlineCharge, cfg, am, [&]() -> bool { return inlineChargeChecks(cfg, am); });

    // ------------------------------------------------------------------
    // 2.94. Latch IV sink: move a loop's self-recurrence update below the last
    // read of the phi it feeds, so the two stop interfering and the coalescer
    // can merge them. GCC's ivopts calls the resulting position IP_END and
    // treats it as one of the increment-placement candidates; LLVM reaches the
    // same shape via LSR's post-increment forms and, at the machine level,
    // TwoAddressInstructionPass' reschedule-below-kill.
    //
    // Placed LAST among the SSA transforms, immediately before the spiller and
    // colourer, because it is only about interference: every pass that can add,
    // remove or move a read of the phi has to have run first or the "last read"
    // it sinks past is not the one that will execute. See latch_iv_sink.h.
    // ------------------------------------------------------------------
    static const bool skipLatchIvSink = kSkipLatchIvSink.asBool();
    if (!skipLatchIvSink)
        runSsaPass(PassId::SsaLatchIvSink, cfg, am,
                   [&]() -> bool { return am.runTransform<LatchIvSink>(cfg); });

    // ------------------------------------------------------------------
    // 2.95. Call-boundary live-range splitting (PHORM_SPLIT_AT_CALL, OFF).
    //
    // Placed LAST among the SSA transforms and immediately before the spiller,
    // for two reasons that pull in opposite directions and are both binding:
    // it must run AFTER everything that can add, remove or move a call
    // (if-conversion, unroll, SimplifyCfg's block fusion) so the splits land on
    // the calls that will actually execute; and BEFORE the spiller, because the
    // whole point is that `computeLiveAcrossCall` and the callee-saved
    // constraint see the SPLIT ranges rather than the whole ones. See
    // call_split.h for what the transform buys and what it provably cannot.
    // ------------------------------------------------------------------
    // LATE, after every pass that reads an extension through SCEV: a zero extension there
    // is a wrapping recurrence where the sign extension of a no-wrap IV was an affine one
    // (this compiler's SCEV has no `zext nneg`), and run ahead of LSR, the unroller and the
    // vectorizer it cost prefix_sum 6x, soa_dot 80%, mul_high_pattern 30% (corpus A/B).
    // Here it only changes which instruction writes the same value.
    runSsaPass(PassId::SsaZextNonNeg, cfg, am, [&]() -> bool {
        am.getResult<DominanceAnalysis>(cfg);
        return zeroExtendNonNegative(cfg, am) != 0;
    });
    runSsaPass(PassId::SsaNarrowZextMask, cfg, am, [&]() -> bool {
        return narrowZextMask(cfg) != 0;
    });
    runSsaPass(PassId::SsaLargeCopyCalls, cfg, am, [&]() -> bool {
        return largeCopiesToCalls(cfg, am.getCallableRegistry()) != 0;
    });

    if (runVectorize_)
        runSsaPass(PassId::SsaWideBlockMoves, cfg, am, [&]() -> bool { return widenBlockMoves(cfg) != 0; });

    // Past every pass that knows a local by its slot.
    if (runVectorize_)
        runSsaPass(PassId::SsaAlignLocals, cfg, am, [&]() -> bool { return alignLocals(cfg) != 0; });

    // Last of the optimizations: see narrowWideLoads for why nothing may follow it
    // that adds a use. CallSplits' copies come after, and only forward the value.
    static const bool narrowWideLoadsOn = kNarrowWideLoads.asBool();
    if (narrowWideLoadsOn) {
        runSsaPass(PassId::SsaNarrowWideLoads, cfg, am, [&]() -> bool {
            const size_t dropped = dropUnreadExtensions(cfg);
            const size_t n = narrowWideLoads(cfg);
            if ((n || dropped) && cfgDebugActive())
                CFG_DEBUG_PRINT("NarrowWideLoads", "%s: narrowed %zu load(s), %zu extension(s) dropped\n",
                                cfg.function ? cfg.function->name.c_str() : "?", n, dropped);
            return n != 0 || dropped != 0;
        });
    }

    // A constant stored and not otherwise used, as the store's immediate. It removes uses
    // and adds none, so it may follow narrowWideLoads.
    runSsaPass(PassId::SsaFoldStoreImm, cfg, am, [&]() -> bool {
        return foldStoreImmediates(cfg) != 0;
    });
    // An XMM value's bits moved to a GPR only to be stored, stored from the XMM.
    runSsaPass(PassId::SsaFoldStoreBits, cfg, am, [&]() -> bool {
        return foldStoreCrossFileMoves(cfg) != 0;
    });

    // Changes which instruction computes a value and nothing else: no use added or removed.
    runSsaPass(PassId::SsaFlaglessShifts, cfg, am, [&]() -> bool {
        return flaglessShifts(cfg) != 0;
    });

    // FP zeros as the zero idiom, once nothing after reads a constant's bits from its MOV_RI
    // (fp_const_fold.h). Before YmmCleanBeforeLegacy, which must see the idiom's final form.
    runSsaPass(PassId::SsaFpZeroIdiom, cfg, am, [&]() -> bool {
        return fpZeroIdioms(cfg) != 0;
    });
    runSsaPass(PassId::SsaFpPoolLoads, cfg, am, [&]() -> bool {
        return fpPoolLoads(cfg) != 0;
    });
    runSsaPass(PassId::SsaYmmCleanBeforeLegacy, cfg, am, [&]() -> bool {
        return cleanBeforeLegacyInYmm(cfg) != 0;
    });
    runSsaPass(PassId::SsaCallSplits, cfg, am, [&]() -> bool {
        CallSplitStats cs = applyCallSplits(cfg, am);
        return cs.copiesInserted > 0;
    });
    if (fpLoadFoldOn(runFpLoadFold_))
        runSsaPass(PassId::SsaFmaLoadOperand, cfg, am, [&]() -> bool {
            return markFmaLoadOperands(cfg) != 0;
        });
    // Last before colouring: nothing after it can share a gather's mask again.
    if (runVectorize_ && (kTraceLoopVec || kLoopVectorize))
        runSsaPass(PassId::SsaTieGatherMasks, cfg, am, [&]() -> bool { return tieGatherMasks(cfg) != 0; });
    // Last before allocation: the stack-passed aggregate parameters in slot form, and the
    // bytes of them nothing writes, for the spiller's remat roots. Cleared first, so a run
    // at a level this pass skips hands the colourers no fact.
    argSlots_.params.clear();
    runSsaPass(PassId::SsaArgSlotForm, cfg, am, [&]() -> bool {
        return argSlotForm(cfg, am, argSlots_) != 0;
    });

    static const bool sizeProbe = kInlineSizeProbe.asBool();
    if (sizeProbe) probeIrInlineSize(cfg, am);
}

// The across-call constraints and colour hints for colouring the CURRENT IR, staged on `c`:
// the constraints rebuilt (buildAcrossCallConstraints), the param-arrival hints with the
// constraint-split hints merged in -- and `extraHints`, when given, over both -- and the
// recompute callback a spill round rebuilds them with. The main colourer and both recolours
// are staged here, so none of them can drop a constraint the others apply (F1).
void SsaPipeline::stageColorer(CFG& cfg, AnalysisManager& am,
                               const ConstraintSplits& constraintSplits,
                               const PreferredColors* extraHints, IntegratedSpillColor& c) {
    const bool useRsp = cfg.function->useRspAddressing;
    auto acc = buildAcrossCallConstraints(cfg, am, useRsp, hardForbidShiftRcx_,
                                          /*wantGpr=*/true, /*wantXmm=*/true);
    // Merge the constraint-split hints (IDIV/IMOD/shift narrow ranges,
    // collected in step 2.5) into the broader preferred-colours map.
    // Splits go on the FRESH vregs minted above the function's vreg
    // high-water mark, so there's no key collision with the param-entry
    // hints in `preferred`. Both ride the same soft-hint mechanism in
    // ChordalColorer::pick().
    auto preferred = computePreferredColors(cfg, useRsp, am.getTypeRegistry());
    auto merge = [&cfg](VRegToInt& dst, const VRegToInt& hints) {
        for (size_t v = 0; v < hints.size(); ++v)
            if (hints[v] >= 0) vrInt::setGrowing(dst, cfg.function->regOf(VRegId{static_cast<uint32_t>(v)}), hints[v]);
    };
    merge(preferred.gpr, constraintSplits.gpr);
    merge(preferred.xmm, constraintSplits.xmm);
    if (extraHints) {
        merge(preferred.gpr, extraHints->gpr);
        merge(preferred.xmm, extraHints->xmm);
    }
    // Let the colourer rebuild the across-call constraint state from the
    // CURRENT IR (after a spill round mutates it, and for the forbid-vs-colour
    // assert). The computation lives in this TU; hand it in as a callback so
    // IntegratedSpillColor need not include the whole pipeline.
    //
    // This returns BOTH halves through the same builder the initial staging used.
    // Returning the forbid alone, with the colourer re-deriving mustBeCalleeSaved
    // from an unrefined computeLiveAcrossCall, would discard the per-callee
    // refinement.
    c.setConstraintRecompute(makeConstraintRecompute(useRsp, hardForbidShiftRcx_));
    c.setInvariantArgSlots(&argSlots_);
    applyColorConstraints(c,
        std::move(acc.lacGpr), std::move(acc.lacXmm), std::move(acc.lacMask),
        x64::gprCallerSavedColors(useRsp), x64::vecCallerSavedColors(),
        std::move(acc.forbidGpr), std::move(acc.forbidXmm),
        std::move(preferred.gpr), std::move(preferred.xmm),
        std::move(acc.reasonGpr), std::move(acc.reasonXmm),
        std::move(acc.relaxedGpr), std::move(acc.relaxedXmm),
        std::move(acc.yieldingGpr), std::move(acc.yieldingXmm));
}

// `c`'s colouring as the pipeline's: its colour counts, its colour maps, and the values it
// left to be saved around calls.
void SsaPipeline::adoptColoring(const IntegratedSpillColor& c, SsaColorRun& r) {
    numColorsGpr_ = c.numColorsGpr();
    numColorsXmm_ = c.numColorsXmm();
    gprColors_ = c.gprColors();
    xmmColors_ = c.xmmColors();
    maskColors_ = c.maskColors();
    r.spillAroundCallGpr = c.spillAroundCallGpr();
    r.spillAroundCallXmm = c.spillAroundCallXmm();
    r.spillAroundCallMask = c.spillAroundCallMask();
    ++r.adoptions;
}

// Steps 3-4: the spiller and the colourer (IntegratedSpillColor), then the phi-alignment
// recolour, the in-place-spill net, and what the final colouring is checked and followed by.
void SsaPipeline::colorRegisters(CFG& cfg, AnalysisManager& am,
                                 const ConstraintSplits& constraintSplits, SsaColorRun& r) {
    // ------------------------------------------------------------------
    // 3. Belady spill (per-class)
    // ------------------------------------------------------------------
    dumpSsaIr(cfg, "pre-Belady");

    // Kept: spillAroundCall* (color outputs consumed downstream), failingClique
    // (the in-place-spill net reads it). Colour<->physreg is x64::gprColorToPhys /
    // the XMM identity, queried directly where needed. (spillAroundCall* and
    // failingClique live in `r`.)
    // BeladySpiller runs inside IntegratedSpillColor::run; the stat pull at step 4
    // below reads its results from the proactive accessors.

    // SSA reconstruction over the spilled subset happens as
    // belady_spill.cpp::ssaReconstruct, called inside BeladySpiller::run, which
    // runs inside IntegratedSpillColor.


    // ------------------------------------------------------------------
    // 3.65. Spilled-phi lowering. Production-aligned
    // (libFirm/Hack) treatment of a phi Belady spilled: lower it to a
    // per-edge slot store + per-use reload over FRESH temporaries,
    // BEFORE coloring. The phi's value then lives only in
    // its slot; CssaIsolate (when on) never builds the back-edge-tail isolation-
    // copy clique out of spilled-phi inputs (the residual
    // `pressure@int` failure), and the parallel-move resolver never has
    // to reason about a memory-resident phi (the post-coloring
    // hazards). Runs after BeladyRename (needs the strict-SSA spilled
    // subset + final SPILL/RELOAD slot assignment) and before CssaIsolate
    // (so only register phis survive into isolation/coloring). The 3.9
    // invalidate below picks up its mutations (incl. any split edges).
    // PHORM_NO_SPILLED_PHI_LOWER=1 makes it a no-op.
    // ------------------------------------------------------------------

    // ------------------------------------------------------------------
    // PHORM_DUMP_PASS_FN reaches the REGALLOC stages, not just the mid-end.
    //
    // `runSsaPass` is the funnel that calls dumpPassIr, and none of the stages
    // below go through it -- without a dump here, no phase dump would contain a
    // SPILL or RELOAD, since every instruction that word names is created after
    // the last SSA pass. That would make "which phase introduced this spill
    // traffic" unanswerable, which is the single most common question asked of
    // it. This is the same gap clang has between -print-after-all and its machine
    // passes, and the reason bench/dump_clang_ir.phorm needs --mir.
    dumpPassIr(cfg, "Ssa::SpilledPhiLower");

    // ------------------------------------------------------------------
    // 3.7. Phis go to colouring as they are (CSSA isolation is off).
    //
    // With `cssa-isolate` (default OFF) CssaIsolate would insert a
    // fresh-vreg copy `ci = si` at the end of each phi predecessor, making
    // each phi's congruence class interference-free so the biased colourer
    // gives it one register. Off, the colourer colours phis and inputs as
    // ordinary SSA values (the phi alignment recolour below pulls loop-carried
    // chains onto one register where it can), and phi destruction (step 6)
    // turns each edge's phis into ONE parallel copy group (FLAG_PARALLEL_COPY).
    // What makes destruction after colouring safe is that the group is
    // resolved as a parallel move on physical registers (CopyEliminationSsa,
    // Hack et al.), not sequentialised at the vreg level, so the vreg->physreg
    // rewrite collapsing a phi result and a conflicting source onto one
    // register (the lost-copy / swap hazard) is a register cycle the resolver
    // breaks. The open hazard is the cycle break's scratch register (its PHORM_VERIFY detector
    // is `copy-group-scratch-clobber`).
    //
    // BeladyRename mutated the IR above; under `cssa-isolate` CssaIsolate
    // mutates it again. The 3.9 invalidate below picks up both.
    // ------------------------------------------------------------------

    // Post-CssaIsolate IR — this is exactly what ChordalColor builds its
    // interference graph from (steps 3.65/3.7 are the last IR mutations
    // before colouring; 3.9 only computes constraints). Dumped here so a
    // colour-failure / clique analysis can be read off the actual
    // pre-colour IR instead of inferred from the pre-Belady or
    // post-rename forms. Same format as the post-rename dump above.
    if (cfgDebugActive()) {
        CFG_DEBUG_PRINT("CssaIsolate",
            "===== post-CssaIsolate (pre-colour) IR for %s =====\n",
            cfg.function ? cfg.function->name.c_str() : "?");
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            std::string preds;
            for (CFGBlock* p : blk->predecessors)
                if (p) preds += " " + blockId(p);
            CFG_DEBUG_PRINT("CssaIsolate", "  block %s: preds:%s\n", blockId(blk.get()).c_str(),
                            preds.c_str());
            size_t pp = 0;
            for (auto& instr : blk->irBlock->instructions) {
                std::string s;
                try { s = renderInstr(instr); }
                catch (...) { s = "<corrupt op=" + std::to_string((int)instr.op) + ">"; }
                CFG_DEBUG_PRINT("CssaIsolate", "    [%zu] %s\n", pp, s.c_str());
                ++pp;
            }
        }
    }

    // ------------------------------------------------------------------
    dumpPassIr(cfg, "Ssa::CssaIsolate");

    // ------------------------------------------------------------------
    // 3.9. Compute live-across-call constraints.
    // Must run AFTER spilling + CSSA isolation (so we see the final IR
    // shape) and BEFORE coloring (so the colorer can honor the
    // constraints).
    //
    // No barrier invalidate here. Every direct (non-runTransform) IR
    // mutator between SSA construction and this point self-invalidates on
    // mutation: SsaConstructor, PruneDeadPhis, lowerCallOverflowArgsSsa,
    // foldFpConstOperands (above), the fold/hoist passes (each
    // `if (n) invalidate`), if-conversion, and ConstraintSplits (gated on
    // splitAtUse). So the liveness cache here is precise: it holds a valid
    // result iff nothing changed since the last build, and downstream
    // consumers (computeLiveAcrossCall + the colorer's InterferenceGraph) get a
    // cache hit or an honest rebuild. Reach/Dom kept warm (cache hits
    // unless a Cfg-changing pass already refreshed them).
    // ------------------------------------------------------------------
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);

    // One build of the whole across-call constraint state, by stageColorer below (see
    // buildAcrossCallConstraints). Nothing mutates the IR between here and the colour
    // call -- the proactive spill phase runs INSIDE IntegratedSpillColor::run -- so that
    // is the state the colourer starts from.

    // ------------------------------------------------------------------
    dumpPassIr(cfg, "Ssa::LiveAcrossCall");

    // ------------------------------------------------------------------
    // 4. Chordal coloring (per-class)
    //
    // ------------------------------------------------------------------
    // The main colourer, declared out here so it outlives the recolours below.
    // It is the only instance that runs BeladySpill, so it alone holds the
    // pre-spill snapshot the reconstruction check compares against -- and that
    // check has to run on the FINAL state, after the in-place-spill recolour
    // has had its last chance to mutate the IR. See the verifyAllocation call
    // at the end of the colouring region.
    // PHORM_VERIFY: which asm pins one value fills, on the SSA the colourer receives (the
    // SSA opts above are what merge an `f(x, x)`'s two names into one origin).
    phorm_verify::captureAsmEqualInputs(cfg);
    IntegratedSpillColor color(k_gpr_, k_xmm_);
    // Color via IntegratedSpillColor (Arc-2 unconditional path;
    // ChordalColorer / PHORM_INTEGRATED_REGALLOC gating deleted).
    stageColorer(cfg, am, constraintSplits, nullptr, color);
    // Verification is DEFERRED to the end of all colouring (see the
    // call to verifyAllocation in finishColoring). Verifying here judges this
    // instance's colours, and the phi-alignment / in-place-spill
    // recolours below replace them -- and c2 mutates the IR as well, so
    // even the colour-independent reconstruction check would be judging
    // a state that is not the emitted one.
    color.setDeferVerify(true);
    { CFG_PASS_TIME("Ssa::SpillColor");
      color.run(cfg, am); }
    adoptColoring(color, r);
    coloringFailed_ = color.failed();
    if (coloringFailed_) coloringFailureSummary_ = color.failureSummary();
    // Surface the failing clique so the in-place-spill net can read it.
    if (coloringFailed_) r.failingClique = color.failingClique();
    if (coloringFailed_ && rematObserveEnabled()) rematCensus(cfg, color.failingClique());

    // IntegratedSpillColor is the only colorer; it runs its internal
    // BeladySpiller + SpilledPhiLower sequence (+ CssaIsolate under `cssa-isolate`,
    // + post-color fixPhiReloadSlots), and the spill stats below come from the proactive
    // accessors.
    numSpills_ = color.proactiveNumSpills();
    numReloads_ = color.proactiveNumReloads();
    maxPressureGpr_ = color.proactiveMaxPressureGpr();
    maxPressureXmm_ = color.proactiveMaxPressureXmm();
    // allocator_quality pre-work scaffolding.
    slotsUsed_ = color.proactiveSlotsUsed();
    numRemats_ = color.proactiveNumRemats();
    // Mem-resident phi operands are handled by SpilledPhiLower + the post-color
    // fixPhiReloadSlots.

    alignPhiColors(cfg, am, constraintSplits, r);
    inPlaceSpillNet(cfg, am, constraintSplits, r);
    finishColoring(cfg, am, color, r);
}

// 7.S22.e e1 -- OBSERVE-ONLY rematerializability census. On a
// colour failure, classify the failing clique into
// rematerializable (v1: int-const + reg-copy chains) vs not,
// and print the def-opcode histogram of the NON-remat members
// so the FP-constant materialisation op can be confirmed from
// the IR before e2 mutates anything. NO IR mutation.
static void rematCensus(CFG& cfg, const VRegList& clique) {
            VRegMap<const Instruction*> defOf;
            for (auto& blk : cfg.blocks) {
                if (!blk->reachable) continue;
                for (auto& in : blk->irBlock->instructions) {
                    VReg d = InstrAccess::getDef(in);
                    if (d != NO_REG) defOf.emplace(d, &in);
                }
            }
            // Follow COPY/MOV_RR/MOVSD_RR/MOVSS_RR rs1 to the chain
            // root and report the ROOT def opcode — that names the
            // FP-constant materialisation op e2 must whitelist.
            auto rootDefOp = [&](VReg v) -> int {
                for (int d = 0; d < 16; ++d) {
                    auto it = defOf.find(v);
                    if (it == defOf.end()) return -1;
                    const Instruction& in = *it->second;
                    if (VReg s = InstrAccess::moveSource(in); s != NO_REG) {
                        v = s;
                        continue;
                    }
                    return (int)in.op;
                }
                return -2;  // chain too deep (unexpected in SSA)
            };
            uint32_t remat = 0;
            std::map<int, int> nonRematDefOps;     // direct def op
            std::map<int, int> nonRematRootOps;    // chain-root op
            // One representative instruction per opcode, so the histogram can be
            // RENDERED rather than printed as a number. Op values here are
            // RUNTIME-REGISTERED (OpRegistry::PHI and friends are static Op
            // objects assigned at startup), so the integer is not stable across
            // builds and an `op380:13` histogram names nothing anyone can look
            // up -- it stalled this exact investigation.
            std::map<int, const Instruction*> defRepOf, rootRepOf;
            for (VReg v : clique) {
                if (censusIsRematerializable(v, defOf)) {
                    ++remat;
                } else {
                    auto it = defOf.find(v);
                    const int dop = (it == defOf.end()) ? -1 : (int)it->second->op;
                    nonRematDefOps[dop]++;
                    if (it != defOf.end()) defRepOf.emplace(dop, it->second);
                    const int rop = rootDefOp(v);
                    nonRematRootOps[rop]++;
                    auto rit = defOf.find(v);
                    if (rit != defOf.end()) rootRepOf.emplace(rop, rit->second);
                }
            }
            auto renderOp = [](const std::map<int, const Instruction*>& reps,
                               int op) -> std::string {
                auto r = reps.find(op);
                if (r == reps.end() || !r->second) return "op?" + std::to_string(op);
                std::string s = renderInstr(*r->second);
                const size_t sp = s.find(' ');           // mnemonic only
                return sp == std::string::npos ? s : s.substr(0, sp);
            };
            std::string ops, roots;
            for (auto& [op, c] : nonRematDefOps)
                ops += renderOp(defRepOf, op) + ":" + std::to_string(c) + " ";
            for (auto& [op, c] : nonRematRootOps)
                roots += renderOp(rootRepOf, op) + ":" + std::to_string(c) + " ";
            fprintf(stderr,
                "[REMAT] %s: clique=%zu remat=%u nonRemat=%zu "
                "nonRematDefOps=[%s] nonRematRootOps=[%s]\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                clique.size(), remat, clique.size() - remat,
                ops.c_str(), roots.c_str());
}

    // ---- Phi-input colour alignment (phi-coalescing) ----
    // On a SUCCESSFUL colouring, re-colour once with each loop-carried phi's
    // copy/phi-connected chain pinned (soft) to the phi-def's colour. This
    // lands the loop init/update values on the phi-def's register, so the
    // SSA-destruction edge copies become self-moves RegRewrite drops and the
    // parallel-move resolver has no permutation cycle to break (removing the
    // preheader-permutation spill slot — the pressure(8)/(12) "0 spill"
    // residue). The hints are soft, and the greedy pass can miss them, so pass
    // 2 is adopted only if it succeeds AND leaves no more copy weight broken
    // than pass 1. Skipped when nothing is misaligned (the common case: bias
    // already coalesced everything).
void SsaPipeline::alignPhiColors(CFG& cfg, AnalysisManager& am,
                                 const ConstraintSplits& constraintSplits, SsaColorRun& r) {
    if (!coloringFailed_ && !kNoCoalesce) {
        am.getResult<LoopAnalysis>(cfg);   // the hints weigh each phi edge by its loop depth
        auto differs = [](const VRegToInt& hints,
                          const VRegToInt& cols) {
            for (size_t vi = 0; vi < hints.size(); ++vi) {
                int c = hints[vi];
                if (c < 0) continue;
                if (vi >= cols.size() || cols[vi] != c) return true;
            }
            return false;
        };
        // The queries and the hints have timer scopes of their own: Ssa::IFG::queryBuild counts
        // every builder. Deciding by colour first, to build the queries only when needed, was
        // measured and lost (regalloc_review_2026_11.md, T1).
        auto buildQuery = [&](RegFile f) {
            CFG_PASS_TIME("Ssa::PhiAlign::Queries");
            return InterferenceQuery::build(cfg, am, f);
        };
        const InterferenceQuery gprIQ = buildQuery(RegFile::GPR);
        const InterferenceQuery xmmIQ = buildQuery(RegFile::XMM);
        PreferredColors align = [&]{ CFG_PASS_TIME("Ssa::PhiAlign::Hints");
            return computePhiAlignmentHints(cfg, gprColors_, xmmColors_, gprIQ, xmmIQ); }();
        const bool misaligned = differs(align.gpr, gprColors_) || differs(align.xmm, xmmColors_);
        CFG_DEBUG_PRINT("PhiAlignColor", "%s: %s\n", cfg.function ? cfg.function->name.c_str() : "?",
                        misaligned ? "misaligned, recolouring" : "aligned, no recolour");
        if (misaligned) {
            // The main colouring SUCCEEDED (gated on !coloringFailed_). Its
            // post-colour `fixPhiReloadSlots` CAN insert materialization RELOAD/COPY
            // (spilled-phi edge repair) -- when it does it `am.invalidate`s, so
            // the analyses `computeLiveAcrossCall` / `computeForbiddenGprColors` below
            // rebuild against the mutated IR. When fixPhi inserted nothing, the IR is
            // unchanged and the cached liveness is reused (the common no-spill case) --
            // the invalidate is gated on actual mutation precisely to keep that reuse.
            // Either way the recolour sees liveness consistent with the IR it colours.
            // IntegratedSpillColor with skipInternalSpillPhase=true, so the
            // proactive BeladySpill+SpilledPhiLower+CssaIsolate
            // block doesn't re-run on already-processed IR.
            IntegratedSpillColor ca(k_gpr_, k_xmm_);
            ca.setSkipInternalSpillPhase(true);
            ca.setDeferVerify(true);   // verified once at the end; see the main colourer
            // The recolour must apply the SAME constraint surface as the main
            // colourer, including the XMM forbids (`computeForbiddenXmmColors`) for
            // `#asm` clobber sites -- else a value live across an XMM clobber can be
            // re-seated onto the clobbered register here. Same reason the across-call
            // refinement has to be reapplied: the recolour recomputes lacG from scratch,
            // so without this it would re-impose the unrefined callee-saved requirement.
            // Both are inside buildAcrossCallConstraints, which stageColorer runs.
            // Alignment hints win over the param-arrival hints on the
            // phi-chain members -- they're what removes the permutation.
            stageColorer(cfg, am, constraintSplits, &align, ca);
            // allocator_quality C.3' (PHORM_PHI_COLOR_RESERVE): hand the colourer
            // the ALIGN-ONLY hints (not the merged ones staged above, which fold param/
            // ABI + constraint-split hints) so `pick` can reserve a loop-carried
            // phi's colour against a co-live non-member thief. Inert unless the
            // flag is on; `align` is not read after this point, so move it.
            ca.setPhiAlignReserveHints(std::move(align.gpr), std::move(align.xmm));
            { CFG_PASS_TIME("Ssa::PhiAlignColor");
              ca.run(cfg, am); }
            if (ca.failed())
                CFG_DEBUG_PRINT("PhiAlignColor", "  recolour FAILED, the first colouring stands: %s\n",
                                ca.failureSummary().c_str());
            if (!ca.failed()) {
                // Kept unless it leaves more copy weight broken than the first colouring. The
                // hints are soft and the greedy pass can miss them: cos_f32's first colouring
                // joined every phi copy on its vector loop's hot path, and the recolour, fixing
                // one misaligned phi elsewhere, left four of them broken, both ends hinted to one
                // colour and neither on it.
                uint64_t firstW = 0, recolourW = 0;
                IntegratedSpillColor::brokenCopyWeights(cfg, am, gprColors_, xmmColors_,
                                                        ca.gprColors(), ca.xmmColors(), firstW, recolourW);
                // A tie adopts the recolour, as before this check: nothing priced prefers the
                // first, and the recolour is the one with its phis aligned.
                const bool better = recolourW <= firstW;
                CFG_DEBUG_PRINT("PhiAlignColor", "  broken copy weight: first %llu, recolour %llu: %s\n",
                                static_cast<unsigned long long>(firstW), static_cast<unsigned long long>(recolourW),
                                better ? "recolour adopted" : "the first colouring stands");
                if (better) adoptColoring(ca, r);
            }
        }
    }
}

    // ---- In-place-spill net -- iterated in-place
    // spill + recolor (gated PHORM_INPLACE_SPILL_NET, default OFF;
    // additive, no refactor of the colour block above).
    //
    // On colour failure: spill failing-clique victims IN PLACE
    // (spillVregInPlace = STORE-after-def + reload-at-use) and
    // re-run ChordalColor on the mutated IR. Each spilled victim's
    // register-pressure contribution collapses to ~1, so peak pressure
    // is strictly monotone-decreasing => converges in bounded rounds.
    // This does NOT restore + rerun the pipeline (that does not converge).
    // Phi-operand clique members are out of scope
    // (spillVregInPlace rejects them -- edge values owned by the
    // residency path / SpilledPhiLower); if no clique member is
    // spillable in a round we stop and leave coloringFailed_ so the
    // existing hard error stays loud (a real, characterised gap, not
    // silenced).
void SsaPipeline::inPlaceSpillNet(CFG& cfg, AnalysisManager& am,
                                  const ConstraintSplits& constraintSplits, SsaColorRun& r) {
    if (inPlaceSpillNetEnabled() && coloringFailed_) {
        // ONE minter for every round of the net, handed to each spillVregInPlace
        // call. It clamps to `kFirstVirtualReg`, which bare `computeMaxVReg` does
        // not, and publishes the high-water mark.
        VRegMinter ipsMinter(cfg);
        int32_t ipsSlot = 0;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            for (auto& in : blk->irBlock->instructions)
                if ((in.op == OpRegistry::SPILL || in.op == OpRegistry::RELOAD) &&
                    in.spillSlot() + 1 > ipsSlot)
                    ipsSlot = in.spillSlot() + 1;
        }
        // Scaled budget. The net spills the failing clique in
        // place each round and bails on no-progress (`spilledThisRound == 0`
        // below -> coloringFailed_ flows to the downstream hard-error report);
        // each spill consumes a distinct vreg, so <= numVars rounds suffice to
        // drive pressure <= k. Scale with the function so a large high-pressure
        // clique isn't capped before converging (mirrors colorClassIntegrated's
        // roundBudget). Reaching it on a valid function is impossible; the
        // no-progress bail terminates first.
        const int kInPlaceSpillMaxRounds =
            4 * computeMaxVReg(cfg) + 256;

        // Re-run the colourer on the (in-place-mutated) IR. Mirrors
        // the inline colour block above exactly; recomputes the
        // liveness-derived inputs (they changed after the spill).
        auto recolorAfterInPlaceSpill = [&]() {
            am.invalidate(ChangeKind::Instrs);  // in-place SPILL/RELOAD, edges intact
            am.getResult<ReachabilityAnalysis>(cfg);
            am.getResult<DominanceAnalysis>(cfg);
            // IntegratedSpillColor with skipInternalSpillPhase=true, so the
            // proactive BeladySpill+SpilledPhiLower+CssaIsolate
            // block doesn't re-run on already-processed IR.
            IntegratedSpillColor c2(k_gpr_, k_xmm_);
            c2.setSkipInternalSpillPhase(true);
            c2.setDeferVerify(true);   // verified once at the end; see the main colourer
            // F1: same as the phi-align recolour -- XMM forbids too, and the across-call
            // refinement on this recolour's fresh constraints (stageColorer).
            stageColorer(cfg, am, constraintSplits, nullptr, c2);
            c2.run(cfg, am);
            adoptColoring(c2, r);
            coloringFailed_ = c2.failed();
            r.failingClique = coloringFailed_
                ? c2.failingClique() : VRegList{};
        };

        int round = 0;
        for (; round < kInPlaceSpillMaxRounds && coloringFailed_; ++round) {
            // Snapshot the clique (spillVregInPlace mutates the IR;
            // the vreg ids themselves stay valid).
            VRegList victims = r.failingClique;
            size_t spilledThisRound = 0;
            for (VReg v : victims) {
                uint32_t nr = 0;
                if (spillVregInPlace(cfg, v, ipsSlot, ipsMinter, nr)) {
                    ++ipsSlot;
                    ++spilledThisRound;
                }
            }
            if (spilledThisRound == 0) break;  // nothing spillable
            recolorAfterInPlaceSpill();
            CFG_DEBUG_PRINT("SsaPipeline",
                "[InPlaceSpillNet] %s: round %d spilled=%zu "
                "coloringFailed=%d\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                round, spilledThisRound, coloringFailed_ ? 1 : 0);
        }
        // Exhausted AND still failing is the interesting case: the rounds ran out
        // with the colouring unresolved, which is not the same as stopping early
        // because nothing was left to spill.
        if (round == kInPlaceSpillMaxRounds && coloringFailed_)
            cfgReportCapExhausted("Ssa::InPlaceSpill",
                                  cfg.function ? cfg.function->name.c_str() : nullptr,
                                  round, kInPlaceSpillMaxRounds);
    }
}

static ifrules::CopyValues verifyColoringGraph(CFG& cfg, AnalysisManager& am,
                                               const VRegToInt& gprColors,
                                               const VRegToInt& xmmColors);

// The colouring that is emitted, verified once and followed by the slot-store sink, the
// value-copy elision, the (opt-in) coalescer, and the SSA-form soundness check.
void SsaPipeline::finishColoring(CFG& cfg, AnalysisManager& am, IntegratedSpillColor& color,
                                 SsaColorRun& r) {
    // THE post-colouring verification, once, on the allocation that is actually
    // emitted. Every colourer instance defers to here (setDeferVerify) because
    // verifying at the end of each run() judged intermediate state: the phi-
    // alignment and in-place-spill recolours replace the colour map, and the
    // in-place-spill path mutates the IR as well. That produced miscompile
    // reports about code that was never emitted -- v175 in `build_env_block`
    // was reported in caller-saved RCX while the emitted instruction is
    // `lea rbx, ...`.
    if (!coloringFailed_) {
        color.adoptFinalColors(gprColors_, xmmColors_, maskColors_,
                               r.spillAroundCallGpr, r.spillAroundCallXmm, r.spillAroundCallMask);
        // fixPhiReloadSlots ran inside the main colouring, on colours a recolour has since
        // replaced, and the recolours skip it (they must not reshuffle reload slots mid-run).
        // Its verdict on which slot holds a phi operand may be stale against the adopted
        // colours, so after a recolour it runs once more, on those: a repair outside the
        // recolours, as integrated_alloc_correctness.md's locked decision 6 requires. It is
        // idempotent (an operand repaired before is defined on its edge) and returns at once
        // without spill slots. Its fresh names took their colours in `color`'s maps; copy them
        // back before the verify below judges them.
        if (r.adoptions > 1 && color.fixPhiReloadSlots(cfg, am)) {
            gprColors_ = color.gprColors();
            xmmColors_ = color.xmmColors();
            maskColors_ = color.maskColors();
            noteCensus(cfg, "phi-reloads-repaired-after-recolour", 1);
        }
        color.verifyAllocation(cfg, am);
    }

    // coloringFailed_ flows straight through to the downstream hard-error
    // report -- a genuine "infeasible IR" signal, not silenced. The
    // clique-check diagnostic stays.

    // ------------------------------------------------------------------
    // The stage that MAKES the spills: IntegratedSpillColor runs BeladySpiller
    // and the colourer together, so this dump is the first one in which SPILL /
    // RELOAD exist at all.
    dumpPassIr(cfg, "Ssa::SpillColor");

    // Move eviction-site stores back to their def so the RMW triple is adjacent
    // and fuseSlotRmw can fold it. Here because it needs the spills to exist and
    // must precede colorSpillSlots, whose slot overlaying would break the
    // single-writer property the transform relies on. Default OFF; see
    // belady_spill.h.
    sinkSpillsToDef(cfg, am);

    if (kValueInterference.asBool()) {
        CFG_PASS_TIME("Ssa::ValueCopies");
        noteCensus(cfg, "copies-rewired-or-deleted", elideValueRedundantCopies(cfg, am, gprColors_, xmmColors_, maskColors_));
    }

    // ------------------------------------------------------------------
    // 5. Coalesce
    // ------------------------------------------------------------------
    // The explicit step-5 Coalescer is DEAD in the production pipeline: it
    // builds two O(n^2) interference graphs and records copy-merge decisions,
    // but (a) it never mutates the IR (Coalescer::run returns false) and
    // (b) those decisions are never applied -- reg_rewrite.h documents that
    // RegRewrite deliberately does NOT consume them (applying them could break
    // the coloring), relying instead on its post-rewrite redundant-MOV sweep
    // to capture the coalesce wins the colorer's bias already produced. The
    // SsaPipeline::coalescedPairs()/numCoalesced() getters have no production
    // caller (only test_coalesce.cpp exercises the Coalescer class directly).
    // So running it here is pure compile-time/memory cost with zero codegen
    // effect (~0.63s plus two full interference graphs on ast.phorm's two
    // ~600-line functions). Skipped by default; PHORM_RUN_COALESCER=1 re-runs
    // it. numCoalesced_/coalescedPairs_ stay at their
    // reset values (0 / empty) when skipped.
    if (kRunCoalescer) {
        CFG_PASS_TIME("Ssa::Coalesce");
        Coalescer co(k_gpr_, k_xmm_);
        co.run(cfg, am);
        numCoalesced_ = co.numCoalesced();
        coalescedPairs_ = co.coalescedPairs();
        // Self-invalidate: coalescing rewrites vreg operands (changes liveness);
        // direct call, so invalidate on mutation -- matches every other pass in
        // this function.
        if (numCoalesced_) am.invalidate(ChangeKind::Instrs);
    }

    r.verifyValues = verifyColoringGraph(cfg, am, gprColors_, xmmColors_);

    // ------------------------------------------------------------------
    dumpPassIr(cfg, "Ssa::Coalesce");
}

    // ---- Coloring-soundness self-check (PHORM_VERIFY) — SSA form -----------
    // INVARIANT: two vregs that INTERFERE must never share a color — else
    // RegRewrite maps them to the same physreg and one silently destroys the
    // other. `InterferenceGraph::build` is the CANONICAL chordal-SSA interference
    // and is what the colorer itself used, so this must run on the SAME (still
    // strict-SSA) IR the colorer saw — i.e. BEFORE PhiDestruct. Post-PhiDestruct
    // the phis are per-edge copies (e.g. a `movapd` after the back-edge branch);
    // the chordal graph is no longer valid over that IR and manufactures spurious
    // edges between a loop-exit copy and a value live only on the sibling back-edge
    // (fp's v16/v33 at -O2). The conventional-liveness `auditClass` after
    // PhiDestruct is the sound post-destruction check; this is the SSA one.
    //
    // A same-colour pair that holds ONE value is legal (value-interference). Its
    // relation is taken here, on strict SSA, for both checks: after PhiDestruct a phi
    // result has a def per edge and the single-def rule would no longer see it.
    // Returns that relation, for the overlap audit after PhiDestruct.
static ifrules::CopyValues verifyColoringGraph(CFG& cfg, AnalysisManager& am,
                                               const VRegToInt& gprColors,
                                               const VRegToInt& xmmColors) {
    ifrules::CopyValues verifyValues;
    if (phorm_verify::enabled() && kValueInterference.asBool()) {
        CFG_PASS_TIME("Verify::PostColoringGraph");
        verifyValues = ifrules::buildCopyValues(cfg);
    }
    if (phorm_verify::enabled()) {
        CFG_PASS_TIME("Verify::PostColoringGraph");
        size_t excused = 0;   // same-colour interfering pairs the value relation excuses
        auto checkClass = [&](RegFile rf,
                              const VRegToInt& colors,
                              const char* cls) {
            auto ig = InterferenceGraph::build(cfg, am, rf);
            ig.nodes().forEachSetBit([&](size_t uBit) {
                VReg u = ig.nodeReg(uBit);
                size_t ui = u.num();
                if (ui >= colors.size() || colors[ui] < 0) return;
                int cu = colors[ui];
                ig.neighbors(u).forEachSetBit([&](size_t wBit) {
                    VReg w = ig.nodeReg(wBit);
                    if (w.num() <= u.num()) return;
                    size_t wi = w.num();
                    if (wi >= colors.size() || colors[wi] < 0) return;
                    if (colors[wi] == cu && verifyValues.sameValue(u, w)) ++excused;
                    if (colors[wi] == cu && !verifyValues.sameValue(u, w)) {
                        std::ostringstream d;
                        d << cls << " v" << u.num() << " / v" << w.num()
                          << " interfere but both colored " << cu;
                        phorm_verify::record("post-coloring",
                            cfg.function ? cfg.function->name.c_str() : "?",
                            "", "interfering-same-color", d.str());
                    }
                });
            });
        };
        checkClass(RegFile::GPR, gprColors, "GPR");
        checkClass(RegFile::XMM, xmmColors, "XMM");
        noteCensus(cfg, "post-coloring-excused", excused);
    }
    return verifyValues;
}

void SsaPipeline::destructPhis(CFG& cfg, AnalysisManager& am) {
    // ------------------------------------------------------------------
    // 6. Phi destruction
    // ------------------------------------------------------------------
    {
        CFG_PASS_TIME("Ssa::PhiDestruct");
        PhiDestruction destruct(kPhiScratchGpr, kPhiScratchXmm);
        // Mem-resident phi operands are handled by SpilledPhiLower +
        // IntegratedSpillColor's post-color fixPhiReloadSlots.
        destruct.run(cfg, am);
        numPhisLowered_ = destruct.numPhisLowered();
        numCopiesEmitted_ = destruct.numCopiesEmitted();
        // Self-invalidate: phi destruction replaces phis with per-edge copies
        // (changes liveness); direct call, so invalidate on mutation.
        if (numPhisLowered_ || numCopiesEmitted_) am.invalidate(ChangeKind::Instrs);
    }
    dumpSsaIr(cfg, "post-PhiDestruct");

    // ------------------------------------------------------------------
    dumpPassIr(cfg, "Ssa::PhiDestruct");

    // ------------------------------------------------------------------
    // 6.25. If-conversion diamond -> CMOVcc / MAX / MIN.
    // DISABLED. This post-PhiDestruct variant runs after SpillColor
    // has already assigned colors based on the pre-hoist CFG, so any
    // arm-op hoisting needs would collide with the coloring.
    // The active path is `ifConvertSsaDiamonds` -- wired BEFORE
    // SpillColor (see step 3) so the coloring
    // sees the hoisted interference. Kept here for reference : the
    // def-chain trick this pass uses avoids hoisting entirely for
    // pure-MOV arms, which the SSA pass may still want as an option
    // for very small diamonds.
    // ------------------------------------------------------------------
    if constexpr (false) {
        CFG_PASS_TIME("Ssa::IfConvertDiamond");
        size_t converted = ifConvertDiamonds(cfg);
        if (converted) {
            cfg.rebuildEdges();
            am.invalidate(ChangeKind::Cfg);
            am.getResult<ReachabilityAnalysis>(cfg);
            if (cfgDebugActive()) {
                CFG_DEBUG_PRINT("IfConvert",
                    "%s : converted %zu diamond(s) into CMOVcc\n",
                    cfg.function ? cfg.function->name.c_str() : "?", converted);
            }
        }
    }

    // ------------------------------------------------------------------
    dumpPassIr(cfg, "Ssa::IfConvertDiamond");
}

void SsaPipeline::spillAroundCalls(CFG& cfg, AnalysisManager& am, const SsaColorRun& r) {
    // ------------------------------------------------------------------
    // 6.5. Save-around-call insertion.
    //
    // For vregs the colorer marked `spillAroundCall` (live-across-call
    // but couldn't fit a callee-saved color), insert SPILL before and
    // RELOAD after each CALL where the vreg is live. Keeps the
    // value across the call's caller-saved clobber.
    //
    // Liveness is recomputed (the cache is stale after the IR
    // mutations of phases 1, 2, 3, 6); we invalidate first.
    // Gated only on colouring succeeding: a `!spillAroundCall*.empty()` gate
    // would depend on the very bitvector the membership rule below no longer
    // consults, and a value that needs bracketing but is absent from the
    // bitvector could not be reached, because being absent is exactly why the
    // bitvector would be empty.
    if (!coloringFailed_) {
        am.invalidate(ChangeKind::Instrs);  // SPILL/RELOAD around calls, edges intact
        am.getResult<ReachabilityAnalysis>(cfg);
        am.getResult<DominanceAnalysis>(cfg);

        // Find the highest existing SPILL/RELOAD slot id so we
        // continue from there.
        int32_t nextSlotId = 0;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            for (auto& instr : blk->irBlock->instructions) {
                if (instr.op == OpRegistry::SPILL || instr.op == OpRegistry::RELOAD) {
                    if (instr.spillSlot() + 1 > nextSlotId) {
                        nextSlotId = instr.spillSlot() + 1;
                    }
                }
            }
        }

        auto spillResult = emitSpillAroundCall(cfg, am,
                            r.spillAroundCallGpr, r.spillAroundCallXmm,
                            gprColors_, xmmColors_, maskColors_,
                            cfg.function->useRspAddressing,
                            nextSlotId);
        numPartialClobberSpills_ = static_cast<uint32_t>(spillResult.partialClobberWraps);
        // Self-invalidate ONLY when emitSpillAroundCall actually inserted
        // SPILL/RELOAD (mutated IR AFTER the pre-scan invalidate above). If it
        // inserted nothing, the IR is unchanged since emitSpillAroundCall's own
        // liveness build, so the RegRewrite liveness build below hits the cache --
        // an unconditional invalidate here forced a redundant rebuild (the biggest
        // source of redundant regional liveness builds). When it DID insert, the
        // invalidate is load-bearing: without it
        // the RegRewrite build reads stale liveness -> wrong live-out physregs ->
        // the colorSpillSlots deferred-spilled-param miscompile.
        if (spillResult.spillsInserted) am.invalidate(ChangeKind::Instrs);
    }
}

static void auditColorOverlap(CFG& cfg, const VRegToInt& gprColors, const VRegToInt& xmmColors,
                              const VRegToInt& maskColors, bool useRsp,
                              const ifrules::CopyValues& verifyValues);
static void auditAsmInputIdentity(CFG& cfg, const VRegToInt& gprColors,
                                  const VRegToInt& xmmColors, bool useRsp);
static void stampSpillClasses(CFG& cfg);
static void checkPinModeMarshals(CFG& cfg);

// Per-block live-out PHYSREG sets, read off the current vreg IR's liveness through the colour
// maps -- what the step-7b cycle-break scratch picker needs once the rewrite erases vreg
// identities.
static void liveOutPhysregs(CFG& cfg, AnalysisManager& am, const VRegToInt& gprColors,
                            const VRegToInt& xmmColors, bool useRsp,
                            std::vector<PhysRegFlags>& liveOutGprPhys,
                            std::vector<PhysRegFlags>& liveOutXmmPhys);

// ------------------------------------------------------------------
// 7. vreg -> physreg rewrite
//
// Apply IntegratedSpillColor's color map to all vreg operands.
// Only run if coloring succeeded; on failure the pipeline driver
// throws (no legacy-allocator fallback).
// ------------------------------------------------------------------
void SsaPipeline::rewriteRegisters(CFG& cfg, AnalysisManager& am, const SsaColorRun& r) {
    const bool useRsp = cfg.function->useRspAddressing;
    if (!coloringFailed_) {
        CFG_PASS_TIME("Ssa::RegRewrite");
        std::vector<PhysRegFlags> liveOutGprPhys(cfg.blocks.size());
        std::vector<PhysRegFlags> liveOutXmmPhys(cfg.blocks.size());
        liveOutPhysregs(cfg, am, gprColors_, xmmColors_, useRsp, liveOutGprPhys, liveOutXmmPhys);
        if (phorm_verify::enabled()) {
            CFG_PASS_TIME("Verify::OverlapAudit");
            auditColorOverlap(cfg, gprColors_, xmmColors_, maskColors_, useRsp, r.verifyValues);
            auditAsmInputIdentity(cfg, gprColors_, xmmColors_, useRsp);
        }
        stampSpillClasses(cfg);
        // After the stamp, which sets the widths a spill slot is lowered at (spillSlotClasses):
        // every use reads a register holding its own value, checked without the copy-value
        // relation the colourer and the checks above rely on (regalloc_review_2026_11.md, R4).
        if (phorm_verify::enabled()) {
            CFG_PASS_TIME("Verify::RegisterNames");
            const RegisterNamesCensus rn = verifyRegisterNames(cfg, gprColors_, xmmColors_, maskColors_, useRsp);
            noteCensus(cfg, "register-names-unknown-uses", rn.unknownUses);
            noteCensus(cfg, "copies-united-with-one-class-unknown", rn.oneUnknownClassCopies);
        }

        RegRewrite rewrite(gprColors_, xmmColors_, maskColors_);
        rewrite.setUseRsp(useRsp);
        rewrite.run(cfg, am);
        numOperandsRewritten_ = rewrite.numOperandsRewritten();
        numRedundantMovsRemoved_ = rewrite.numRedundantMovsRemoved();

        // ------------------------------------------------------------------
        // 7b. Resolve parallel copies (SSA destruction / CSSA isolation edge
        //     copies + CC-lowering marshals) into a safe sequential order,
        //     breaking register cycles.
        //
        //     Runs HERE -- after RegRewrite (so the copies carry physregs)
        //     and BEFORE colorSpillSlots / SpillLower (step 8) -- rather than
        //     in the shared post-pipeline (pipeline.cpp) so that a cycle-break
        //     that can't find a free register (a full-pressure back-edge:
        //     pressure(24)/pressure(27)) can break the cycle through a fresh
        //     spill slot. Those abstract SPILL/RELOAD then flow through
        //     colorSpillSlots (overlay) and SpillLower (RBP offsets + frame
        //     sizing) uniformly with every other spill -- no manual frame
        //     reservation. The shared post-pipeline CopyEliminationSsa run
        //     remains as a no-op safety net (the COPYs are already resolved).
        // ------------------------------------------------------------------
        // Timed separately: this is a whole PASS running inside RegRewrite's
        // CFG_PASS_TIME scope, so without its own timer its cost is reported as
        // RegRewrite's and is invisible to the per-pass breakdown -- which is
        // how an O(n^2) term hid here (Ssa::RegRewrite measured 4.01x per input
        // doubling on a straight-line chain).
        {
            CFG_PASS_TIME("Ssa::RegRewrite::CopyElim");
            CopyEliminationSsa copyElim;
            copyElim.setLiveOutPhysregs(&liveOutGprPhys, &liveOutXmmPhys);
            copyElim.run(cfg, am);
        }

        checkPinModeMarshals(cfg);
    }

    // ------------------------------------------------------------------
    // Covers save-around-call insertion as well as the rewrite: the two are not
    // separated here because section 7's header is the only anchor between them.
    dumpPassIr(cfg, "Ssa::RegRewrite");
}

static void liveOutPhysregs(CFG& cfg, AnalysisManager& am, const VRegToInt& gprColors,
                            const VRegToInt& xmmColors, bool useRsp,
                            std::vector<PhysRegFlags>& liveOutGprPhys,
                            std::vector<PhysRegFlags>& liveOutXmmPhys) {
        // Capture per-block live-out PHYSREG sets for the step-7b cycle-break
        // scratch picker BEFORE the rewrite erases vreg identities. Compute
        // fresh liveness on the current vreg IR (post-destruction, post-
        // spill-around-call), then map each live-out vreg to the physreg the
        // colourer assigned it. A caller-saved register absent from a block's
        // live-out set is genuinely dead across that block's tail — the sound
        // signal CopyEliminationSsa needs to pick a cycle-break scratch that
        // doesn't clobber a loop-carried accumulator (pressure(24)/(27)).
        {
            CFG_PASS_TIME("Ssa::RegRewrite::LiveOutPhys");
            // No barrier invalidate: the post-color mutators between the
            // colorer's last liveness build and here all self-invalidate now --
            // Coalesce, PhiDestruct (above), and spill-around-call (its own
            // conditional invalidate). So this getResult is precise: cache hit
            // when nothing mutated, honest rebuild when it did.
            auto live = am.getResult<SsaLivenessAnalysis>(cfg);
            const RegionalLivenessResult* regionalLo =
                live ? live->regionalIfEnabled(cfg, am) : nullptr;
            for (auto& blk : cfg.blocks) {
                if (!blk->reachable) continue;
                if (blk->id >= liveOutGprPhys.size()) continue;
                auto& gset = liveOutGprPhys[blk->id];
                auto& xset = liveOutXmmPhys[blk->id];
                auto recordPhys = [&](size_t v) {
                    if (v < gprColors.size() && gprColors[v] >= 0) {
                        int8_t phys = x64::gprColorToPhys(gprColors[v], useRsp);
                        if (phys >= 0 && phys < static_cast<int8_t>(kFileSpan)) gset[phys] = true;
                        return;
                    }
                    if (v < xmmColors.size() && xmmColors[v] >= 0) {
                        int xc = xmmColors[v];   // XMM colour space is the identity
                        if (xc >= 0 && xc < static_cast<int>(kFileSpan)) xset[xc] = true;
                    }
                };
                forEachLiveOutVReg(*live, regionalLo, blk.get(),
                                   [&](VReg vr) { recordPhys(vr.num()); });
            }
        }
}

        // NOTE: the SSA-chordal `interfering-same-color` self-check moved UP to
        // run BEFORE PhiDestruct (on strict-SSA IR); see the comment at that site.
        // Running it here (post-PhiDestruct) built an SSA interference over
        // non-SSA IR and false-positived on per-edge phi copies. The conventional-
        // liveness audit below is the sound post-PhiDestruct check.

        // ---- INDEPENDENT overlap audit (PHORM_VERIFY) -----------------------
        // The checkClass above trusts the colorer's OWN InterferenceGraph — if
        // that graph (or its SSA-liveness) is missing an edge, the check is
        // blind to exactly the collapse it's meant to find. This audit computes
        // a FROM-SCRATCH conventional liveness (sound here because phi_destruct
        // already removed all phis, so liveness has no phi-operand subtlety) and
        // reports any two same-color same-class vregs that are SIMULTANEOUSLY
        // LIVE across a GENUINE instruction — i.e. a missing-edge collapse that
        // RegRewrite would fold onto one physreg, producing an identity-
        // preserving wrong-value miscompile. Independent of the colorer's graph,
        // so it catches what the checkClass above structurally cannot.
        // One register class; its caller runs it for both.
static void auditOverlapClass(CFG& cfg, const VRegToInt& colors, const char* cls, RegFile file,
                              bool useRsp, const ifrules::CopyValues& verifyValues) {
            const bool isGpr = file == RegFile::GPR;
            // overlapping same-colour pairs the value relation excuses, reported at any return
            struct ReliedOnAtExit {
                const CFG& cfg;
                const char* site;
                size_t n = 0;
                ~ReliedOnAtExit() { noteCensus(cfg, site, n); }
            } census{cfg, isGpr ? "overlap-audit-excused-gpr"
                          : file == RegFile::XMM ? "overlap-audit-excused-xmm"
                                                 : "overlap-audit-excused-mask"};
            const size_t NB = cfg.numBlocks();
                auto inClass = [&](VReg v) {
                    if (v == NO_REG) return false;
                    size_t vi = v.num();
                    return vi < colors.size() && colors[vi] >= 0;
                };
                auto colAt = [&](VReg v) { return colors[v.num()]; };
                const PhysRegSet pins =
                    cfg.function ? cfg.function->asmPins().onlyFile(RegCls::Gpr) : PhysRegSet{};
                const size_t NV = colors.size();   // inClass holds only below it
                std::vector<BitVector> lin(NB, BitVector(NV)), lout(NB, BitVector(NV));
                // The edge rule (ssa_liveness.h edgeSplitTailJmp), which every other
                // liveness in the pipeline applies: code between a conditional jump and
                // the trailing jmp runs on the fall-through edge alone. Without it this
                // audit seeded a block with every successor's needs and reported a value
                // only the Jcc's target reads as live across the fall-through code -- an
                // overlap no path executes (git_selftest main, `je spill.edge; lea v1958;
                // jmp drop.call.13`) -- and its use/def summary let a def after the Jcc
                // kill the value on the Jcc's path too.
                auto targetLiveIn = [&](CFGBlock* b, const BasicBlock* target) -> const BitVector& {
                    return lin[b->requireSuccessor(cfg, target)->id];
                };
                // The live set after a block's last instruction, as the walk starts it.
                auto walkStart = [&](CFGBlock* b, size_t tailJmp) -> BitVector {
                    if (tailJmp == SIZE_MAX) return lout[b->id];
                    return targetLiveIn(b, b->irBlock->instructions[tailJmp].targetBlock());
                };
                // After instruction i: a Jcc's target needs its live-in from there back.
                auto addJccNeeds = [&](CFGBlock* b, size_t tailJmp, const Instruction& in,
                                       BitVector& live) {
                    if (tailJmp == SIZE_MAX || !isCondJumpOp(in.op)) return;
                    live |= targetLiveIn(b, in.targetBlock());
                };
                auto liveInOf = [&](CFGBlock* b) -> BitVector {
                    const auto& ins = b->irBlock->instructions;
                    const size_t tailJmp = edgeSplitTailJmp(ins);
                    BitVector live = walkStart(b, tailJmp);
                    for (size_t i = ins.size(); i-- > 0; ) {
                        VReg d = InstrAccess::getDef(ins[i]);
                        if (inClass(d)) live.clear(d.num());
                        VRegList us; InstrAccess::getUses(ins[i], us);
                        for (VReg u : us) if (inClass(u)) live.set(u.num());
                        addJccNeeds(b, tailJmp, ins[i], live);
                    }
                    return live;
                };
                // Backward to the least fixpoint: a block is revisited when a successor's
                // live-in grows.
                std::vector<CFGBlock*> work;
                std::vector<char> queued(NB, 0);
                for (auto& b : cfg.blocks)
                    if (b->reachable && b->id < NB) { work.push_back(b.get()); queued[b->id] = 1; }
                while (!work.empty()) {
                    CFGBlock* b = work.back();
                    work.pop_back();
                    queued[b->id] = 0;
                    BitVector& out = lout[b->id];
                    out.clearAll();
                    for (CFGBlock* s : b->successors)
                        if (s && s->id < NB) out |= lin[s->id];
                    BitVector ni = liveInOf(b);
                    if (ni == lin[b->id]) continue;
                    lin[b->id] = std::move(ni);
                    for (CFGBlock* p : b->predecessors)
                        if (p && p->reachable && p->id < NB && !queued[p->id]) {
                            queued[p->id] = 1;
                            work.push_back(p);
                        }
                }
                std::set<std::pair<VReg, VReg>> reported;
                for (auto& b : cfg.blocks) {
                    if (!b->reachable || b->id >= NB) continue;
                    auto& ins = b->irBlock->instructions;
                    const size_t tailJmp = edgeSplitTailJmp(ins);
                    BitVector live = walkStart(b.get(), tailJmp);
                    for (size_t i = ins.size(); i-- > 0; ) {
                        const Op op = ins[i].op;
                        // Only a FLAG_PARALLEL_COPY group is genuinely benign
                        // (copy-elim sequentializes the group safely). Report
                        // same-color overlaps at EVERY other instruction including
                        // a genuine MOV_RR — excluding only the move's OWN source
                        // (a coalesced d<-src pair legitimately shares a color).
                        // A blanket move-exclusion could hide a real clobber-at-move;
                        // this tighter form is FP-free across the suite under
                        // PHORM_VERIFY (0 overlap-audit flags).
                        const bool isParallel = ins[i].hasFlag(FLAG_PARALLEL_COPY);
                        const bool isMove = isRegToRegMove(op);
                        const VReg moveSrc = isMove ? ins[i].rs1 : NO_REG;
                        VReg d = InstrAccess::getDef(ins[i]);

                        // ---- #asm pin vs a value live across the marshal window ----
                        // The overlap test below pairs two VREGS by colour. A pin is a
                        // PHYSICAL requirement no vreg carries, so a value coloured onto
                        // a pinned register has no partner to pair with and is invisible
                        // to it. The window that matters is not the block instruction but
                        // the MARSHAL: `COPY pinReg, src` occupies pinReg from that write
                        // until the block reads it, and a full input group marshals its
                        // pins in sequence, so a value spanning a SIBLING pin's copy is
                        // overwritten before the block runs. That is the constraint the
                        // colourer adds at the Function::asmPins forbid; re-deriving it here
                        // from from-scratch liveness is what makes it a check rather than
                        // a restatement of the colourer's own bookkeeping.
                        if (isGpr && !pins.empty()) {
                            // Class the def through the operand shape, not the raw
                            // index: post-RA the two files share it, so `movapd xmm0,
                            // x368` otherwise reads as a write to RAX and every XMM0
                            // def in a function containing any #asm reports as a pin
                            // marshal (measured: asm_selftest t_loops at -O0).
                            const bool defGpr =
                                opshape::slotRegCls(opshape::fixedRdClass(ins[i].op), d) == RegCls::Gpr;
                            // A copy of a contiguous input group is one parallel move with its
                            // siblings (forEachAsmPinWindowValue): a source on a sibling's pin is
                            // resolved, not overwritten. A value live past the group is checked
                            // at the block itself.
                            const bool pinDef = defGpr && pins.holds(d) && !isAsmInputMarshal(ins, i);
                            const bool atBlock = ins[i].op == Op::ASM_BLOCK;
                            if (pinDef || atBlock) {
                                PhysRegSet hot;
                                if (pinDef) hot.add(d);
                                if (atBlock && cfg.function && ins[i].asmBlockPayloadIdx() >= 0) {
                                    const auto& pls = cfg.function->asmBlockPayloads;
                                    const size_t pi =
                                        static_cast<size_t>(ins[i].asmBlockPayloadIdx());
                                    if (pi < pls.size())
                                        hot |= pls[pi].pinned().onlyFile(RegCls::Gpr);
                                }
                                if (kDbgOverlap) {
                                    fprintf(stderr, "[asm-pin] fn=%s %s[%zu] %s hot=0x%x live={",
                                            cfg.function ? cfg.function->name.c_str() : "?",
                                            blockId(b.get()).c_str(), i,
                                            atBlock ? "block" : "marshal", hot.fileMask(RegCls::Gpr));
                                    for (size_t vi : live) {
                                        const VReg v = cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)});
                                        if (!inClass(v)) continue;
                                        fprintf(stderr, " v%u:p%d", v.num(),
                                                (int)x64::gprColorToPhys(colAt(v), useRsp));
                                    }
                                    fprintf(stderr, " }\n");
                                }
                                for (size_t vi : live) {
                                    const VReg v = cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)});
                                    if (v == d || !inClass(v)) continue;
                                    const int8_t phys =
                                        x64::gprColorToPhys(colAt(v), useRsp);
                                    if (phys < 0 || !hot.contains(physGpr(phys))) continue;
                                    std::ostringstream det;
                                    det << "v" << v.num() << " is live ACROSS "
                                        << (atBlock ? "an ASM_BLOCK" : "an #asm pin marshal")
                                        << " at " << blockId(b.get()) << "[" << i
                                        << "] but is coloured " << colAt(v) << " = "
                                        << x64::gprName(phys)
                                        << ", which that block PINS (mask 0x" << std::hex
                                        << hot.fileMask(RegCls::Gpr) << std::dec
                                        << ") -- the marshal or the block body overwrites"
                                           " it before the later use reads it"
                                        << " | instr: " << renderInstr(ins[i]);
                                    phorm_verify::record("overlap-audit",
                                        cfg.function ? cfg.function->name.c_str() : "?",
                                        "", "asm-pin-clobbers-live", det.str());
                                }
                            }
                        }

                        if (inClass(d)) {
                            if (!isParallel) {   // report across all non-parallel-copy instrs
                                const int cd = colAt(d);
                                for (size_t vi : live) {
                                    const VReg v = cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)});
                                    if (v == d || v == moveSrc || !inClass(v) || colAt(v) != cd) continue;
                                    if (verifyValues.sameValue(d, v)) {
                                        ++census.n;
                                        continue;
                                    }
                                    auto key = std::minmax(d, v);
                                    if (!reported.insert({key.first, key.second}).second) continue;
                                    if (kDbgOverlap) {
                                        static std::set<std::string> dumpedFns;
                                        std::string fn2 = cfg.function ? cfg.function->name.c_str() : "?";
                                        if (dumpedFns.insert(fn2).second) {
                                            fprintf(stderr, "\n==== OVERLAP DUMP fn=%s ====\n", fn2.c_str());
                                            for (auto& bb : cfg.blocks) {
                                                if (!bb->reachable) continue;
                                                fprintf(stderr, "  %s:\n", blockId(bb.get()).c_str());
                                                for (size_t kk = 0; kk < bb->irBlock->instructions.size(); ++kk) {
                                                    const Instruction& di = bb->irBlock->instructions[kk];
                                                    std::string args;
                                                    for (VReg a : di.callArgs) args += " v" + std::to_string((int)a.num());
                                                    fprintf(stderr, "    [%zu] %s rd=v%d rs1=v%d rs2=v%d%s%s\n",
                                                            kk, opToString(di.op), (int)di.rd.num(),
                                                            (int)di.rs1.num(), (int)di.rs2.num(),
                                                            args.empty() ? "" : " args=", args.c_str());
                                                }
                                            }
                                        }
                                    }
                                    std::ostringstream det;
                                    det << cls << " v" << d.num() << " / v" << v.num()
                                        << " SIMULTANEOUSLY LIVE at " << blockId(b.get())
                                        << "[" << i << "] but both colored " << cd
                                        << " -- from-scratch liveness sees an overlap the colorer's"
                                           " InterferenceGraph MISSED (RegRewrite will collapse them)";
                                    phorm_verify::record("overlap-audit",
                                        cfg.function ? cfg.function->name.c_str() : "?",
                                        "", "independent-overlap", det.str());
                                }
                            }
                            live.clear(d.num());   // a def ALWAYS kills (move or not)
                        }
                        VRegList us; InstrAccess::getUses(ins[i], us);
                        for (VReg u : us) if (inClass(u)) live.set(u.num());
                        addJccNeeds(b.get(), tailJmp, ins[i], live);
                    }
                }
}

static void auditColorOverlap(CFG& cfg, const VRegToInt& gprColors, const VRegToInt& xmmColors,
                              const VRegToInt& maskColors, bool useRsp,
                              const ifrules::CopyValues& verifyValues) {
    auditOverlapClass(cfg, gprColors, "GPR", RegFile::GPR, useRsp, verifyValues);
    auditOverlapClass(cfg, xmmColors, "XMM", RegFile::XMM, useRsp, verifyValues);
    auditOverlapClass(cfg, maskColors, "MASK", RegFile::MASK, useRsp, verifyValues);
}

            // ---- ASM_BLOCK input value identity -----------------------------
            // The audit above pairs two vregs sharing a colour. It is STRUCTURALLY BLIND to
            // the shape below, where a pass RENAMED the intruder into the pin's own vreg:
            // one name with two defs carrying different values is not a same-colour PAIR, so
            // there is nothing for it to report.
            //
            // E.g. an #asm with 11 pinned inputs. At Coalesce the IR is
            // correct -- `mov v1, v52` (=128, pinned rcx), then a separate `mov v63, 512`
            // feeding a different pin. By RegRewrite that second instruction reads `rd=v1`:
            // v63 was renamed into v1, so v1's marshalled 128 is overwritten with 512 and the
            // asm reads 512. Wrong values at -O1 and -O2, and every existing check clean --
            // PHORM_VERIFY reported nothing on a function it had just miscompiled.
            //
            // The invariant needs no colours, only the payload: `inputVregsGPR[i]` is the
            // vreg whose value pin i must receive. Find the marshal move that reads it, then
            // assert its DESTINATION is not redefined between there and the block.
static void auditAsmInputIdentity(CFG& cfg, const VRegToInt& gprColors,
                                  const VRegToInt& xmmColors, bool useRsp) {
            if (cfg.function) {
                Function* vfn = cfg.function;
                const std::string vfname = std::string(vfn->name.c_str());
                // A def between the marshal and the block that IS the pinned value -- a copy
                // of what the marshal moved, coloured to the same register -- rewrites the
                // register with what it already holds: not a clobber.
                CopyClasses copies = copyClassesOf(cfg);
                for (auto& b : cfg.blocks) {
                    if (!b->reachable || !b->irBlock) continue;
                    const auto& ins = b->irBlock->instructions;
                    for (size_t ai = 0; ai < ins.size(); ++ai) {
                        const AsmBlockPayload* plp = vfn->asmPayloadOf(ins[ai]);
                        if (!plp) continue;
                        const AsmBlockPayload& pl = *plp;
                        if (kDbgOverlap) {
                            fprintf(stderr, "[asm-id] fn=%s %s[%zu] args:", vfname.c_str(),
                                    blockId(b.get()).c_str(), ai);
                            for (VReg a : ins[ai].callArgs) {
                                const size_t avi = a.num();
                                const int gc = (avi < gprColors.size()) ? gprColors[avi] : -99;
                                fprintf(stderr, " v%u(c%d)", a.num(), gc);
                            }
                            fprintf(stderr, "  inputVregsGPR:");
                            for (int s : pl.inputVregsGPR) {
                                const size_t svi = static_cast<size_t>(s);
                                const int gc = (svi < gprColors.size()) ? gprColors[svi] : -99;
                                fprintf(stderr, " v%d(c%d)", s, gc);
                            }
                            fprintf(stderr, "\n");
                            for (size_t k = 0; k < ai; ++k) {
                                VReg d = InstrAccess::getDef(ins[k]);
                                if (!x64::isVirtualReg(d)) continue;
                                const size_t dvi = d.num();
                                const int gc = (dvi < gprColors.size()) ? gprColors[dvi] : -99;
                                fprintf(stderr, "[asm-id]   def[%zu] %s v%u(c%d) rs1=v%d\n", k,
                                        opToString(ins[k].op), d.num(), gc, (int)ins[k].rs1.num());
                            }
                        }
                        // THE PIN'S REGISTER IS RESERVED FROM ITS MARSHAL TO THE BLOCK, and
                        // nothing in the colour model says so: a pinned input vreg carries
                        // NO colour (measured: every arg reads c-1), so the register it holds
                        // is invisible to interference. Its value's own vreg dies at the
                        // marshal copy, after which the colourer may hand that register to
                        // anything -- legally, by its own model, and wrongly in fact.
                        //
                        // So check it directly: for each pin, find the marshal that defines
                        // the pinned vreg, then assert no vreg COLOURED to that pin's
                        // physreg is defined between there and the block.
                        // callArgs holds the constraint PHYSREGS, not vregs -- `args=[v6,v7,
                        // ...,v1,...]` reads as rsi, rdi, ..., rcx. They print `vN` but
                        // `isVirtualReg` is false for them, which is the trap: guarding on
                        // isVirtualReg here silently checks nothing at all.
                        for (size_t i = 0; i < ins[ai].callArgs.size(); ++i) {
                            const VReg pinnedPhys = ins[ai].callArgs[i];
                            if (x64::isVirtualReg(pinnedPhys)) continue;   // expect a physreg
                            const bool argIsXmm = ((ins[ai].xmmArgMask >> i) & 1u) != 0;
                            const VRegToInt& colors = argIsXmm ? xmmColors : gprColors;
                            const int P = static_cast<int>(hwIndex(pinnedPhys));
                            // COLOUR, not physreg: gprPhysToColor skips the non-allocatable
                            // registers (RSP always, RBP when framed), so colour N is not
                            // physreg N above RBX. Comparing the two directly matched rcx by
                            // luck and mis-reported r10 as r11's colour.
                            const int PC = argIsXmm
                                ? P
                                : x64::gprPhysToColor(static_cast<int8_t>(P), useRsp);
                            if (PC < 0) continue;   // not allocatable: no colour can collide
                            // The marshal is the LAST write of that physreg before the block.
                            size_t mi = ins.size();
                            for (size_t k = ai; k-- > 0;)
                                if (InstrAccess::getDef(ins[k]) == pinnedPhys) { mi = k; break; }
                            if (mi == ins.size()) continue;   // marshalled in a predecessor
                            const VReg pinned = InstrAccess::moveSource(ins[mi]);
                            for (size_t k = mi + 1; k < ai; ++k) {
                                VReg d = InstrAccess::getDef(ins[k]);
                                if (!x64::isVirtualReg(d)) continue;
                                const size_t dvi = d.num();
                                if (dvi >= colors.size() || colors[dvi] != PC) continue;
                                if (x64::isVirtualReg(pinned) && copies.find(d) == copies.find(pinned)) continue;
                                std::ostringstream det;
                                det << "ASM_BLOCK input pin " << i << " ("
                                    << (argIsXmm ? "XMM" : "GPR") << " reg " << P
                                    << ", colour " << PC
                                    << ") is marshalled at [" << mi << "] but v" << d.num()
                                    << ", COLOURED to that same register, is defined at [" << k
                                    << "] before the block at [" << ai
                                    << "] -- the asm reads that value instead of the pin's."
                                       " A pinned input carries no colour, so interference"
                                       " cannot see the register is reserved across the marshal.";
                                phorm_verify::record("asm-input-identity", vfname,
                                                     blockId(b.get()), "asm-input-clobbered",
                                                     det.str());
                                break;
                            }
                        }
                    }
                }
            }
}

        // ------------------------------------------------------------------
        // STAMP THE SPILL CLASS from the vreg's recorded class
        // (Function::vregClass, the analogue of LLVM's register class and GCC's
        // natural mode) onto each SPILL/RELOAD, as `size` plus FLAG_SIGNED.
        // Must happen HERE, before RegRewrite: afterwards the operand is a bare
        // physreg shared by many values, so the class of THIS value is gone
        // (deriving it from the physreg narrowed 13 of 198 accesses on cp_run).
        //
        // The class is NOT derived from the instructions, and neither reference
        // compiler does so:
        //   - LLVM: a vreg's width is its REGISTER CLASS, fixed at
        //     createVirtualRegister; the spill size comes from
        //     TargetRegisterInfo::getSpillSize(RC).
        //   - GCC: "each pseudo register is given a natural mode and is accessed
        //     only in that mode" -- a different-mode access needs an explicit
        //     subreg.
        // In our IR a MOV_RR's size is the COPY width (the full
        // register) and a PHI carries none, so the instructions do not record the
        // fact; on cp_run that is 25 spills defined by MOV_RR size 8, 19 by MOV_RI
        // size 8 and 48 by a size-0 PHI, none of which are 8-byte values.
        //
        // FLAG_SIGNED is what makes narrowing a SIGNED value safe: the reload
        // has to reproduce the whole register, and a negative int spilled at 4
        // bytes and reloaded with MOVZX would come back as a large positive.
        //
        // Size 0 means "not recorded", and SpillLower keeps the conservative 8
        // for it -- so an unmigrated vreg creation site degrades to the wide
        // spill rather than to wrong code.
static void stampSpillClasses(CFG& cfg) {
        if (cfg.function) {
            const Function& fnc = *cfg.function;
            unsigned stampHit = 0, stampMiss = 0, stampNarrow = 0;
            VReg firstMiss = NO_REG;
            for (auto& blk : cfg.blocks) {
                if (!blk->reachable || !blk->irBlock) continue;
                for (Instruction& in : blk->irBlock->instructions) {
                    // ASM_BLOCK takes the SAME stamp from the SAME authority,
                    // for the same reason: its inputs are vregs with recorded
                    // classes now, and after RegRewrite they are bare physregs
                    // whose per-value width is gone. Stamp the WIDEST input
                    // class so a post-RA reader can ask whether the block
                    // observes its inputs above 32 bits.
                    //
                    // The consumer is peephole's `deadSelfExtend`. CCLowering
                    // canonicalises every narrow integral register parameter
                    // with an in-place `MOVX_RR reg, reg` (cc_lowering.cpp)
                    // because the ABI leaves a narrow argument's upper half
                    // undefined; the peephole deletes that canon wherever every
                    // read is provably narrow, but an ASM_BLOCK was opaque to
                    // that classification, so the proof failed and the canon
                    // stayed. An `#asm` leaf keeps `movsxd rcx, ecx` / `movsxd
                    // rdx, edx` that its ordinary Phorm twin does not, and on
                    // callpress that pair sits ON the loop-carried chain: ~7.8%.
                    //
                    // Deriving the width from the payload's encoded operand
                    // sizes would be a SECOND answer to "how wide is this
                    // value", which is the one thing vregClass exists to be the
                    // only answer to.
                    //
                    // THE CONTRACT THIS RELIES ON is load-bearing: a body
                    // that declares `in(ecx, x)` for an `int` and then reads
                    // `rcx` is reading bits the value does not have. That is
                    // the same defect as a spill narrowing a value whose class
                    // says 4 -- vregClass is the width, for asm inputs exactly
                    // as for everything else -- and the place to reject it is
                    // the `#asm` validator, not a second width analysis here.
                    if (in.op == Op::ASM_BLOCK) {
                        const AsmBlockPayload* plp = cfg.function->asmPayloadOf(in);
                        if (!plp) continue;
                        const AsmBlockPayload& pl = *plp;
                        uint8_t w = 0;
                        bool allKnown = !pl.inputVregsGPR.empty();
                        for (int iv : pl.inputVregsGPR) {
                            const Function::VRegType ic = fnc.typeOf(fnc.regOf(VRegId{static_cast<uint32_t>(iv)}));
                            if (!ic.known) { allKnown = false; break; }
                            if (ic.bytes > w) w = ic.bytes;
                        }
                        // An unrecorded input (or none) stamps 0, which every
                        // consumer reads as "not known" and treats
                        // conservatively -- the same degrade rule as the spill
                        // stamp above.
                        in.size = allKnown ? w : 0;
                        continue;
                    }
                    if (in.op != OpRegistry::SPILL && in.op != OpRegistry::RELOAD)
                        continue;
                    const VReg v = (in.op == OpRegistry::SPILL) ? in.rs1 : in.rd;
                    const Function::VRegType t = fnc.typeOf(v);
                    if (!t.known) {
                        in.size = 0;
                        ++stampMiss;
                        if (firstMiss == NO_REG) firstMiss = v;
                        continue;
                    }
                    in.size = t.bytes;
                    if (t.isSigned) in.setFlag(FLAG_SIGNED);
                    ++stampHit;
                    if (t.bytes < 8) ++stampNarrow;
                }
            }
            {
                auto defStr = [&](VReg q) -> std::string {
                    if (q == NO_REG) return "-";
                    for (auto& b2 : cfg.blocks) {
                        if (!b2->reachable || !b2->irBlock) continue;
                        for (const Instruction& d : b2->irBlock->instructions)
                            if (InstrAccess::getDef(d) == q) return renderInstr(d);
                    }
                    return "<no def>";
                };
                CFG_DEBUG_PRINT("SpillClass",
                                "%s: registers=%zu hit=%u miss=%u narrow=%u firstMiss=v%d def:%s\n",
                                cfg.function->name.c_str(), fnc.vregWatermark(),
                                stampHit, stampMiss, stampNarrow, (int)firstMiss.num(),
                                defStr(firstMiss).c_str());
            }
            // A slot's STORE and its LOAD are stamped from two DIFFERENT vregs
            // (SPILL's rs1, RELOAD's rd -- reconstruction renames the reload),
            // so their classes can disagree. Report every slot carrying more
            // than one width, with the vregs, while the names are still virtual.
            {
                FlatMap<int32_t, std::pair<uint8_t, VReg>> slotW;
                for (auto& blk : cfg.blocks) {
                    if (!blk->reachable || !blk->irBlock) continue;
                    for (const Instruction& in : blk->irBlock->instructions) {
                        if (in.op != OpRegistry::SPILL && in.op != OpRegistry::RELOAD)
                            continue;
                        const VReg v = (in.op == OpRegistry::SPILL) ? in.rs1 : in.rd;
                        const uint8_t w = (in.size == 0 || in.size > 8) ? uint8_t(8)
                                                                       : in.size;
                        auto [it, fresh] = slotW.try_emplace(in.spillSlot(),
                                                             std::make_pair(w, v));
                        if (!fresh && it->second.first != w) {
                            // Print each vreg's DEFINING instruction: that is
                            // what says whether the narrow one is a genuinely
                            // narrow overlay or a mis-classed wide value.
                            auto defOf = [&](VReg q) -> std::string {
                                for (auto& b2 : cfg.blocks) {
                                    if (!b2->reachable || !b2->irBlock) continue;
                                    for (const Instruction& d : b2->irBlock->instructions)
                                        if (InstrAccess::getDef(d) == q)
                                            return renderInstr(d);
                                }
                                return "<no def>";
                            };
                            CFG_DEBUG_PRINT("SpillWidth",
                                "%s: MIXED slot=%d w=%u(v%d def:%s) vs w=%u(v%d def:%s) op=%s\n",
                                cfg.function->name.c_str(), in.spillSlot(),
                                (unsigned)it->second.first, (int)it->second.second.num(),
                                defOf(it->second.second).c_str(),
                                (unsigned)w, (int)v.num(), defOf(v).c_str(),
                                in.op == OpRegistry::SPILL ? "SPILL" : "RELOAD");
                        }
                    }
                }
            }
        }
}

        // Pin-mode contract for `#asm pin ...` : every marshal COPY must
        // have collapsed into a self-move that CopyEliminationSsa just
        // deleted. Any surviving COPY whose def or use references a
        // physreg the block claims as an input / output means the
        // coalescer couldn't merge the source vreg's live range with
        // the pinned physreg -- surface as a runtime_error so the user
        // fixes their code (or drops back to shim mode) instead of
        // silently paying the register move.
static void checkPinModeMarshals(CFG& cfg) {
        Function* fn = cfg.function;
        if (fn) {
            for (auto& blk : cfg.blocks) {
                if (!blk->reachable || !blk->irBlock) continue;
                auto& ins = blk->irBlock->instructions;
                for (size_t i = 0; i < ins.size(); ++i) {
                    const Instruction& asmIn = ins[i];
                    const AsmBlockPayload* plp = fn->asmPayloadOf(asmIn);
                    if (!plp) continue;
                    const AsmBlockPayload& pl = *plp;
                    if (!pl.isPinMode) continue;

                    auto pinsPhys = [&](VReg phys, bool isXmm) -> bool {
                        if (!x64::isPhysicalIndex(phys)) return false;
                        const int p = hwIndex(phys);
                        return (pl.inputs | pl.outputs).contains(isXmm ? physVec(p) : physGpr(p));
                    };
                    auto reportBadCopy = [&](const Instruction& /*copyIn*/) {
                        throw std::runtime_error(std::string(
                            "#asm pin: register allocator could not coalesce "
                            "a marshal move for ") +
                            (fn->name.c_str() ? fn->name.c_str() : "<unknown>") +
                            " -- an input or output vreg's live range crosses "
                            "the pinned physreg's other use, forcing a "
                            "register-to-register move at the block boundary. "
                            "Either rearrange the surrounding code (release "
                            "the pinned reg earlier) or drop back to shim mode.");
                    };

                    // RegRewrite lowers marshal Op::COPY to Op::MOV_RR /
                    // MOVSD_RR / MOVSS_RR before copy_elim runs ; any of
                    // those forms surviving with rd != rs1 next to the
                    // block indicates a failed coalesce. Self-moves would
                    // have been deleted by copy_elim already.
                    auto scanMoveAdjacent = [&](size_t idx) {
                        if (idx >= ins.size()) return;
                        const Instruction& c = ins[idx];
                        if (!isRegToRegMove(c.op)) return;
                        if (c.rd == c.rs1) return;   // self-move -- shouldn't survive but harmless
                        const bool isXmm = c.isRdFP();
                        if (pinsPhys(c.rd, isXmm) || pinsPhys(c.rs1, isXmm)) {
                            reportBadCopy(c);
                        }
                    };
                    // Walk backward through the pre-block marshal run
                    // (inputs) and forward through the post-block run
                    // (outputs). Both runs are contiguous reg-reg moves.
                    size_t j = i;
                    while (j > 0 && isRegToRegMove(ins[j - 1].op)) {
                        scanMoveAdjacent(j - 1);
                        --j;
                    }
                    j = i + 1;
                    while (j < ins.size() && isRegToRegMove(ins[j].op)) {
                        scanMoveAdjacent(j);
                        ++j;
                    }
                }
            }
        }
}

// Steps 8-10: the spill slots coloured and lowered to frame offsets, the callee-saved
// save/restore, the frame finalized, and the run's stats.
void SsaPipeline::lowerSpillsAndFrame(CFG& cfg, AnalysisManager& am) {
    const bool useRsp = cfg.function->useRspAddressing;
    // ------------------------------------------------------------------
    // 8. SPILL/RELOAD lowering
    //
    // Replace abstract slot-ID SPILL/RELOAD with concrete MOV_MR /
    // MOV_RM instructions targeting RBP-relative offsets.
    //
    // Runs regardless of coloringFailed_: the abstract-slot ->
    // concrete-offset rewrite is independent of vreg->physreg work.
    // ------------------------------------------------------------------
    //
    // The slot base offset is the function's existing locals area
    // (`stackSize`). IRGen has already laid out [RBP-stackSize,RBP)
    // for user-declared locals + temporaries; spill slot 0 must come
    // BELOW that, otherwise it overlaps a live local (e.g. a saved RBX landing
    // on top of a copy of an Array<int> at [RBP-8]).
    {
        // The locals area ends at the deepest byte still reached. IRGen sized it for every
        // temporary it made, and SRA, CopyForward and DSE since took many apart: a by-value
        // argument's copy, once the outgoing copy reads the parameter directly, leaves its
        // slot reserved and never touched (vec3_args' det3_n: a 120-byte frame in a leaf with
        // no memory use). Locals are RBP-relative and do not move; only the unreached tail
        // goes, and the spill area starts above it.
        if (cfg.function) {
            Function* fn = cfg.function;
            const LocalsReach lr = localsReach(cfg);
            const size_t reached = (static_cast<size_t>(lr.deepest) + 7) & ~size_t(7);
            if (reached < fn->stackSize) {
                CFG_DEBUG_PRINT("FrameSize", "%s: locals %zu -> %zu (deepest byte reached %lld, %zu access(es))\n",
                                fn->name.c_str(), fn->stackSize, reached,
                                static_cast<long long>(lr.deepest), lr.accesses);
                fn->stackSize = reached;
            }
        }
        const int32_t baseOffset = static_cast<int32_t>(
            cfg.function ? cfg.function->stackSize : 0);
        // Stack-slot coloring (LLVM StackSlotColoring): overlay spill slots
        // whose occupied ranges don't interfere, before lowering ids to byte
        // offsets. Shrinks the frame for everything but genuinely
        // simultaneous spills (e.g. N all-live force-routed accumulators).
        colorSpillSlots(cfg, am);
        SpillLower lower(/*slotBaseOffset=*/-baseOffset);
        lower.run(cfg, am);
        numSpillsLowered_ = lower.numLowered();
        spillSlotsBytesUsed_ = lower.slotsBytesUsed();
        // Populate the regalloc-pressure metric for the SSA path too.
        // slotsBytesUsed() counts EVERY SPILL/RELOAD slot lowered here --
        // BeladySpiller spills AND force-routed loop phis -- in 8-byte units,
        // and excludes callee-saved saves (added separately below), matching
        // realSpillBytes' documented semantics.
        if (cfg.function)
            cfg.function->realSpillBytes = lower.slotsBytesUsed();
    }

    // ------------------------------------------------------------------
    // The transition worth watching: SPILL / RELOAD opcodes become ordinary
    // frame moves here, so a phase table's "sp/rl" column drops to zero at this
    // point while its "stack" column picks the same traffic up.
    dumpPassIr(cfg, "Ssa::SpillLower");

    // ------------------------------------------------------------------
    // 9. Callee-saved register save/restore.
    //
    // Win64/SysV ABI requires the callee to preserve callee-saved
    // physregs across the function. The colorer is allowed to map
    // vregs onto callee-saved regs (and indeed PREFERS them for
    // live-across-call vregs); we just have to save/
    // restore those at the function boundary.
    //
    // Slots go below the spill area: spill slots occupy [-1*8 ..
    // -spillSlotsBytesUsed_]; callee-saves occupy continued negative
    // offsets after that. We update spillSlotsSize on the function
    // so frame finalization (caller-side, see pipeline.cpp) sees
    // the full footprint.
    // ------------------------------------------------------------------
    if (!coloringFailed_) {
        const int32_t baseOffset = static_cast<int32_t>(
            cfg.function ? cfg.function->stackSize : 0);
        CalleeSaveResult cs = emitCalleeSavedSaveRestore(
            cfg, gprColors_, xmmColors_, useRsp,
            /*startingOffset=*/baseOffset + spillSlotsBytesUsed_);
        spillSlotsBytesUsed_ += cs.bytesUsed;
    }

    // ------------------------------------------------------------------
    dumpPassIr(cfg, "Ssa::CalleeSaved");

    // ------------------------------------------------------------------
    // 10. Finalize stack frame.
    //
    // Without this step the prologue's SUB_RI RSP keeps IRGen's locals-only
    // value and our saves at [RBP-localsSize-N] live ABOVE the actual stack
    // pointer.
    if (!coloringFailed_ && cfg.function) {
        Function* fn = cfg.function;
        const size_t localsSize = fn->stackSize;
        const size_t localsPlusSpills = localsSize +
                                         static_cast<size_t>(spillSlotsBytesUsed_);
        // SSA semantics: spillSlotsSize tracks just the spill+saves
        // portion (NOT including locals); see FrameLayout::finalize header.
        fn->spillSlotsSize = static_cast<size_t>(spillSlotsBytesUsed_);
        // What the frame is made of, against what the code still reaches.
        if (cfgDebugActive()) {
            const LocalsReach lr = localsReach(cfg);
            CFG_DEBUG_PRINT("FrameSize", "%s: locals reserved %zu, deepest byte reached %lld "
                            "(%zu access(es)); spills+saves %d; param homes %zu; outgoing args %zu\n",
                            fn->name.c_str(), localsSize, static_cast<long long>(lr.deepest), lr.accesses,
                            spillSlotsBytesUsed_, fn->frameBuilder.paramHome.size(), fn->outgoingArgsCount);
        }
        FrameLayout::finalize(cfg, localsPlusSpills);
    }

    // Count MOV survivors post-SpillLower + RegRewrite + copy_elim: a
    // ground-truth measure of residual MOV traffic.
    residualMovs_ = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const auto& in : blk->irBlock->instructions) {
            if (isRegToRegMove(in.op)) ++residualMovs_;
        }
    }

    CFG_DEBUG_PRINT("SsaPipeline",
                    "%s: phis_in=%u dead_removed=%u spills=%u reloads=%u "
                    "max_gpr=%u max_xmm=%u colors_gpr=%u colors_xmm=%u "
                    "coalesced=%u phis_lowered=%u copies=%u "
                    "rewritten=%u redundant_movs=%u "
                    "spills_lowered=%u slot_bytes=%d "
                    "slots_used=%u remats=%u residual_movs=%u "
                    "failed=%d\n",
                    cfg.function->name.c_str(),
                    numPhisInserted_, numDeadPhisRemoved_,
                    numSpills_, numReloads_,
                    maxPressureGpr_, maxPressureXmm_,
                    numColorsGpr_, numColorsXmm_,
                    numCoalesced_, numPhisLowered_, numCopiesEmitted_,
                    numOperandsRewritten_, numRedundantMovsRemoved_,
                    numSpillsLowered_, spillSlotsBytesUsed_,
                    slotsUsed_, numRemats_, residualMovs_,
                    coloringFailed_ ? 1 : 0);
}

