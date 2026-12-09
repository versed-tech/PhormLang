#include <transphorm/cfg/transforms/ssa_construct.h>

#include <transphorm/cfg_pass_timer.h>   // Con::* sub-phase timing (PHORM_COMPILE_TIMINGS)
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>   // isCondJumpOp

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/ssa_rename.h>

#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>


namespace {

} // anonymous namespace

bool SsaConstructor::run(CFG& cfg, AnalysisManager& am) {
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);

    Function* fn = cfg.function;
    if (!fn) return false;

    const size_t numBlocks = cfg.numBlocks();
    if (numBlocks == 0) return false;

    // ====================================================================
    // Step 1: collect per-virtual-register def-block sets.
    // ====================================================================
    // Dense std::vector<BitVector> indexed by VReg. An empty slot (size 0)
    // means the vreg has no defs ; this avoids a per-def hash op (an
    // unordered_map<VReg, BitVector>) on a hot Construct path (41 ms of
    // 369 ms ast CFG time).
    std::vector<BitVector> defBlocks(computeMaxVReg(cfg) + 1);
    bool anyDef = false;
    // Defs placed after a conditional jump, with that jump's target: checked against the
    // target's live-in once liveness exists (below).
    struct DefAfterJcc { const CFGBlock* blk; const BasicBlock* target; VReg def; const Instruction* in; };
    std::vector<DefAfterJcc> defsAfterJcc;
    { cfg_pass_timer::Scope _s("Con::DefBlocks");   // sub-phase timing (PHORM_COMPILE_TIMINGS)
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        std::vector<const BasicBlock*> jccTargets;   // this block's conditional jumps so far
        for (auto& instr : blk->irBlock->instructions) {
            const VReg def = InstrAccess::getDef(instr);
            if (isCondJumpOp(instr.op)) jccTargets.push_back(instr.targetBlock);
            if (!x64::isVirtualReg(def)) continue;
            for (const BasicBlock* t : jccTargets)
                defsAfterJcc.push_back({blk.get(), t, def, &instr});
            markDefBlock(defBlocks, def, blk->id, numBlocks);
            anyDef = true;
        }
    }
    }
    for (size_t vi = 0; vi < defBlocks.size(); ++vi) {
        const auto& bv = defBlocks[vi];
        if (bv.size() == 0) continue;
        CFG_DEBUG_PRINT("SsaConstruct", "def-blocks v%d: count=%zu\n",
                        (int)vi, bv.count());
    }
    if (!anyDef) return false;  // no virtual regs to rename

    // ====================================================================
    // Step 2: place phis at IDF, PRUNED to live-in (pruned SSA).
    // ====================================================================
    // A minimal-SSA placement (empty predicate, phi at EVERY IDF block) is
    // unsound here: a value defined+used wholly within a loop body (e.g. a
    // rotated tile bound `i_end = i0+B` recomputed each iteration) has its IDF
    // reach the loop header via the back edge, so a SPURIOUS header phi is
    // placed whose entry operand is UNDEF (the variable has no def on the entry
    // edge). PruneDeadPhis cannot remove it because the phi is USED (it chains
    // into the next loop's phi), so the undef operand survives to coloring and
    // is materialized from garbage -- exactly the spurious-header-phi class
    // ssaReconstruct also prunes (belady_spill step 2). Gate on liveness: a variable not live-in to a block needs no phi
    // there. `SsaLivenessAnalysis` is meaningful on this not-yet-strict IR (it
    // is variable-based; ssaReconstruct uses it the same way on the pre-rename
    // IR). PruneDeadPhis still follows to drop the genuinely-dead remainder.
    std::shared_ptr<SsaLivenessResult> liveness;
    const RegionalLivenessResult* regional = nullptr;
    { cfg_pass_timer::Scope _s("Con::LivenessBuild");   // sub-phase timing (PHORM_COMPILE_TIMINGS)
    liveness = am.getResult<SsaLivenessAnalysis>(cfg);
    // Pruned-SSA gate : a phi is placed at an IDF block only if the value is
    // live-in there ; a value not live-in needs no phi. (PruneDeadPhis still
    // follows to drop any genuinely-dead remainder.)
    //
    // Under PHORM_REGIONAL_ALLOC=1 the flat per-PP buffer is not built
    // (ssa_liveness.cpp early-returns under the gate), so the gate queries
    // regional liveness. Regional is correct on this PRE-SSA, multi-def IR :
    // its gen/kill is computeBlockGenKill's full-universe per-block sets
    // (shared with flat -- no divergence), and its region universes are
    // derived from propagation output, NOT an NCA-of-defs heuristic (which
    // under-reports multi-def vregs). PHORM_REGIONAL_PROBE_PROPAGATION
    // compares it with flat; regional pruning places exactly the flat phi
    // set (no unpruned-SSA bloat).
    regional =
        liveness ? liveness->regionalIfEnabled(cfg, am) : nullptr;
    }
    auto liveInGate = phiLiveInGate(liveness.get(), regional);
    // Construction takes a block's LAST def of a variable to reach every successor. A def
    // after a conditional jump runs on the fall-through edge alone, so if the variable is
    // live into that jump's target, the target is handed a value its path never computed
    // (the buffer `find` loop's increment after `je found`, read in `found` as the
    // pre-increment index). A temporary used only on the fall-through edge (drop
    // elaboration's drop address) is not live there and is fine.
    for (const DefAfterJcc& d : defsAfterJcc) {
        const CFGBlock* target = d.blk->requireSuccessor(cfg, d.target);
        if (!liveInGate(d.def, target)) continue;
        throw std::runtime_error(
            "SsaConstructor: " + std::string(fn->name.c_str()) + " " + blockId(d.blk) +
            " defines v" + std::to_string(d.def.num()) + " after a conditional jump to " +
            blockId(target) + ", where it is live (" + renderInstr(*d.in) +
            "); that target would see the value as if the def had run");
    }
    PhiPlacement phiPlacement = [&]{
        cfg_pass_timer::Scope _s("Con::PlacePhis");   // sub-phase timing (PHORM_COMPILE_TIMINGS)
        return placePhisAtIDF(cfg, defBlocks, liveInGate);
    }();

    // The pruned-SSA gate above queried (and cached) SsaLivenessAnalysis on
    // the IR BEFORE phis were placed. placePhisAtIDF mutates blocks by
    // inserting PHI instructions, which changes per-block instruction
    // counts -- the cached liveness now reports stale `liveBefore_[bid]`
    // slot counts (n+1 against the OLD n). Any downstream consumer that
    // walks `for i in [0, B->instructions.size()]` and dereferences
    // `live->liveBefore(B, i)` (e.g. hoistRematChains) will OOB-read past
    // the per-block slot vector. Invalidate so the next getResult
    // re-runs liveness against the post-placement IR. Instruction-only —
    // phis are inserted at block heads, CFG edges are unchanged, so the
    // dominance/IDF just computed stays valid for the rename in Step 3.
    am.invalidate(ChangeKind::Instrs);

    // ====================================================================
    // Step 3: Cytron-style dominator-tree rename. All virtual regs
    // participate (no filter); the standard build path renames
    // everything.
    // ====================================================================
    // The minter carries each fresh name's class from the value it renames and
    // publishes the high-water mark, so this path needs neither its own
    // `inheritVRegClass` callback nor a `frameMaxValueId` write (vreg_minter.h).
    VRegMinter minter(cfg);

    auto isParticipating = [](VReg v) {
        return x64::isVirtualReg(v);
    };

    // Standard build path: parameters keep their original IRGen names.
    // No implicit-def renaming needed — every vreg referenced in the IR
    // already has a unique vreg id from IRGen, and Cytron-renaming pre-
    // existing names is harmless. (BeladyRename uses the implicit-def
    // hook because Belady-introduced spills may force a param's pre-
    // spill range to be split.)
    std::vector<ImplicitDefSeed> noImplicitDefs;
    { cfg_pass_timer::Scope _s("Con::Rename");   // sub-phase timing (PHORM_COMPILE_TIMINGS)
    renameDominatorTree(cfg, phiPlacement, minter,
                        isParticipating, {}, noImplicitDefs);
    }

    // ====================================================================
    // Step 4: materialise universal-init zeros for PROVABLY-undef phi operands.
    // ====================================================================
    // A pruned-SSA header phi can be placed for a value that is only ever
    // DEFINED INSIDE its loop (liveness reports it live-in via the loop-carried
    // path), so its preheader/entry operand references a name the dominator-tree
    // rename never defined -- it has NO def ANYWHERE. Left as-is it is a dangling
    // SSA reference: liveness treats it as a live var with no def and the colourer
    // assigns it a register, producing a spurious same-colour overlap (RegRewrite
    // collapses it, so it is benign at runtime, but it is invalid SSA and trips
    // the SSA-definedness / overlap-audit verifiers). Concrete shape: a `double
    // v;` bound inside a `while (try_get(..., &v))` condition, whose loop-carried
    // header phi's entry operand never got a def. Under Phorm's universal
    // zero-initialization such a value is ZERO on that edge, so give the operand a
    // real def -- a fresh vreg zeroed in the predecessor.
    //
    // Gated STRICTLY on "the operand has no def anywhere" (the exact verifier
    // condition), so it ONLY touches genuinely-dangling operands and never a
    // value defined on some other path (those keep their existing operand). This
    // is why it must run here on final names, not inside the rename DFS where an
    // empty def-stack does NOT imply undef (the naive form there corrupts
    // defined-elsewhere values -- omap/umap/for-loops).
    {
        cfg_pass_timer::Scope _s("Con::UndefPhi");   // sub-phase timing (PHORM_COMPILE_TIMINGS)
        std::unordered_set<VReg> defined = definedVRegs(cfg);
        // (predBlock, instructions-to-insert-before-its-terminator). Collected,
        // then applied, so inserting into a predecessor can't invalidate the
        // phi iteration (a self-loop block is both successor and predecessor).
        std::vector<std::pair<BasicBlock*, InstrVec>> pending;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            for (auto& phi : blk->irBlock->instructions) {
                if (phi.op != OpRegistry::PHI) break;
                for (size_t pi = 0; pi < phi.callArgs.size() &&
                                    pi < blk->predecessors.size(); ++pi) {
                    VReg op = phi.callArgs[pi];
                    if (!x64::isVirtualReg(op) || defined.count(op)) continue;
                    CFGBlock* pred = blk->predecessors[pi];
                    if (!pred || !pred->reachable) continue;
                    // A mask is minted only after construction (the vectorizers), so none
                    // can be an undefined operand here, and a zero mask has no MOV_RI.
                    if (InstrAccess::isMaskVirtual(op, fn))
                        throw std::logic_error(
                            "SsaConstruct: phi operand v" + std::to_string(op.num()) +
                            " is an undefined MASK value -- masks exist only after construction");
                    const bool isFP = InstrAccess::isXmmVirtual(op, fn);
                    // freshU takes op's place as this phi operand, so it stands
                    // for the same value and carries the same class -- XMM-file
                    // membership and width both, which is what `mintLike` is.
                    // (The zero it is defined with is that value under universal
                    // init.)
                    VReg freshU = minter.mintLike(op);
                    phi.callArgs[pi] = freshU;
                    defined.insert(freshU);
                    InstrVec defs;
                    if (isFP) {
                        // GPR scratch (NOT FP class), holding the 8 bytes MOVQ_XR
                        // moves -- a genuinely new value, so its class is stated
                        // outright rather than inherited.
                        VReg tmpG = minter.mint(8, false);
                        defs.push_back(Instr::mov_ri(tmpG, 0));
                        defs.push_back(Instr::movq_xr(freshU, tmpG));
                    } else {
                        defs.push_back(Instr::mov_ri(freshU, 0));
                    }
                    pending.emplace_back(pred->irBlock, std::move(defs));
                }
            }
        }
        for (auto& [predBB, defs] : pending) {
            auto& pins = predBB->instructions;
            size_t at = pins.size();
            for (size_t i = 0; i < pins.size(); ++i)
                if (isBlockTerminator(pins[i].op)) { at = i; break; }
            pins.insert(pins.begin() + at, defs.begin(), defs.end());
        }
    }

    return true;
}

