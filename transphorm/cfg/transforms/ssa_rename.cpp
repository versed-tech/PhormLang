#include <transphorm/cfg/transforms/ssa_rename.h>

#include <inphorm/x64_regs.h>   // x64::isVirtualReg

#include <transphorm/ir_access.h>
#include <transphorm/ir_instruction.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>


namespace {

// Where to place an edge RELOAD in predecessor `pred` for the
// edge pred -> succ — immediately BEFORE the branch that takes that
// edge. Same convention as CssaIsolate / SpilledPhiLower (no
// critical-edge split: the reload also runs on pred's sibling
// successors, but its fresh dst is dead there — a wasted MOV the
// peephole/DCE removes; no CFG mutation, so phi-operand alignment is
// preserved). Robust to RELOADs already inserted (they aren't
// branches), so a fresh scan per insertion finds the right branch.
size_t insertPointForEdge(const BasicBlock& pred, const BasicBlock* succ) {
    const auto& instrs = pred.instructions;
    for (size_t i = instrs.size(); i-- > 0; ) {
        const Instruction& in = instrs[i];
        if (isJumpOp(in.op) && in.targetBlock == succ) return i;
    }
    return instrs.empty() ? 0 : instrs.size() - 1;
}

// Apply rename to every USE in this instruction: each virtual use field becomes
// `currentName(field)` unless that is NO_REG (no def of it is in scope here, so it
// passes through). Defs are handled separately by the per-instruction rewriteDef
// step in the renamer. Shared by the dominator-tree DFS (stack tops) and the sparse
// rename (nearest def above), so the two read the same fields.
//
// Phi inputs (callArgs for OpRegistry::PHI) are NOT renamed here -- they belong
// to the predecessor block's perspective and get filled in the
// successor-fill step on the predecessor's exit.
template <typename CurrentName>
void renameUsesVia(Instruction& instr, CurrentName&& currentName)
{
    auto renameField = [&](VReg& field) {
        if (!x64::isVirtualReg(field)) return;
        const VReg now = currentName(field);
        if (now != NO_REG) field = now;
    };
    renameField(instr.rs1);
    renameField(instr.rs2);
    // rs3 is the SIB index of a fused indexed memory-source op
    // (`ARITH_RM rd = rs1 OP [rs2 + rs3*scale + disp]`) -- a real use. Omitting
    // it would leave a spilled index un-renamed on a trailing fused AND_RM/_RM
    // chain: BeladySpill reloads the index into a fresh name for the leading
    // load but the rs3 uses keep the old (dead, uncolored) name, so the SIB
    // index reg holds a stale pointer at runtime.
    renameField(instr.rs3);
    renameField(instr.mask);   // the AVX-512 write mask: a use

    // For memory stores (MOV_MR family) and DROP, rd is the BASE/value
    // input -- a use, not a def.
    const Op op = instr.op;
    if (InstrAccess::isRdUse(op)) {
        renameField(instr.rd);
    }

    if (op != OpRegistry::PHI) {
        for (VReg& arg : instr.callArgs) {
            renameField(arg);
        }
    }

    if (op == OpRegistry::RETURN) {
        renameField(instr.retValue);
    }
}

// The index of `pred` among `succ`'s predecessors -- the FIRST, which is the phi slot
// the successor fill writes -- or SIZE_MAX.
size_t firstPredIndex(const CFGBlock* succ, const CFGBlock* pred) {
    for (size_t i = 0; i < succ->predecessors.size(); ++i)
        if (succ->predecessors[i] == pred) return i;
    return SIZE_MAX;
}

// `visit(phi, lookupKey)` for each phi at the head of `succ` that has an input on
// `predIdx`, keyed as the successor fill matches them. placePhisAtIDF inserts each
// phi at index 0, so the FIRST instruction is the LAST-placed phi: phis in the IR
// appear in reverse of placement order, and origVars records them in placement
// order, so it is consumed from the END. A placed phi is keyed by the variable it
// was placed for; any other (a phi from an earlier construction, or a block with no
// placement at all) by its current input, so a participating value it carries is
// rewritten like any other use.
template <typename Visit>
void forEachSuccPhiKey(const PhiPlacement& phiPlacement, CFGBlock* succ, size_t predIdx,
                       Visit&& visit) {
    static const VRegList kNoOrigVars;
    auto pvIt = phiPlacement.origVars.find(succ);
    const VRegList& origVars =
        (pvIt != phiPlacement.origVars.end()) ? pvIt->second : kNoOrigVars;
    size_t phiPosInVars = origVars.size();
    for (auto& phiInstr : succ->irBlock->instructions) {
        if (phiInstr.op != OpRegistry::PHI) break;
        VReg origVar = NO_REG;
        if (phiPosInVars > 0) {
            --phiPosInVars;
            origVar = origVars[phiPosInVars];
        }
        if (predIdx >= phiInstr.callArgs.size()) continue;
        const VReg currentInput = phiInstr.callArgs[predIdx];
        visit(phiInstr, (origVar != NO_REG) ? origVar : currentInput);
    }
}

// The DFS's lookup: the dominator-most-recent name on the vreg's rename stack.
// Non-participating uses fall through unchanged: their stacks are never
// populated by the participating-only def loop.
void renameUses(Instruction& instr,
    const VRegToVRegList& stacks)
{
    renameUsesVia(instr, [&](VReg field) -> VReg {
        const size_t fi = static_cast<size_t>(field.num());
        if (fi >= stacks.size() || stacks[fi].empty()) return NO_REG;
        return stacks[fi].back();
    });
}

// WHICH virtual reg `rewriteDef` would rewrite, without rewriting it -- so the
// renamer can ask whether a def participates BEFORE it mints a name for it. That
// order matters: `VRegMinter` publishes the high-water mark on every mint and has
// no rollback, so a speculative mint for a def that turns out non-participating
// would leak a name.
//
// Mirrors InstrAccess::getDef's dispatch: CALL family writes callResult; ops where
// rd is a use (memory stores, DROP) have no def. NOT getDef itself -- getDef also
// returns NO_REG for every `isNoDef` op, which this dispatch deliberately does not
// test, and routing through it would silently stop renaming any such op that
// carries a virtual in rd. Returns NO_REG when there is no def to rewrite.
VReg defToRewrite(const Instruction& instr) {
    const Op op = instr.op;

    if (InstrAccess::isRdUse(op)) {
        return NO_REG;
    }

    if (isCallOp(op)) {
        return x64::isVirtualReg(instr.callResult) ? instr.callResult : NO_REG;
    }

    // RMW arithmetic / bitwise / shift / unary: rd is a pure def post-
    // 3-address conversion. The first source lives in rs1 (renamed by
    // renameUses above), so rd gets a fresh name like any other def.
    return x64::isVirtualReg(instr.rd) ? instr.rd : NO_REG;
}

// Rewrite the def field with a fresh name. Returns the original virtual reg that
// was rewritten, or NO_REG when there was no def to rewrite. Shares ONE dispatch
// with defToRewrite above, so the two cannot disagree about which field is the def.
VReg rewriteDef(Instruction& instr, VReg fresh) {
    const VReg orig = defToRewrite(instr);
    if (orig == NO_REG) return NO_REG;

    if (isCallOp(instr.op))
        instr.callResult = fresh;
    else
        instr.rd = fresh;
    return orig;
}

} // anonymous namespace

// ============================================================================
// Phi placement
// ============================================================================

std::function<bool(VReg, const CFGBlock*)> phiLiveInGate(
    const SsaLivenessResult* liveness, const RegionalLivenessResult* regional) {
    return [liveness, regional](VReg v, const CFGBlock* b) -> bool {
        if (!liveness || static_cast<size_t>(v.num()) >= liveness->numVars) return true;
        return isLiveVReg(*liveness, regional, b, 0, v);
    };
}

// Place `v`'s phis at the iterated dominance frontier of its def blocks `defB`.
// The body of both placePhisAtIDF forms, which differ only in how they hold the rows.
static void placePhisForVar(
    CFG& cfg,
    VReg v,
    const BitVector& defB,
    const std::function<bool(VReg, const CFGBlock*)>& shouldPlace,
    PhiPlacement& P)
{
    const size_t numBlocks = cfg.numBlocks();
    {
        BitVector idf =
            DominanceAnalysis::iteratedDominanceFrontier(cfg, defB);
        if (cfgDebugActive()) {
            std::string db, id;
            for (size_t bi = 0; bi < numBlocks; ++bi) if (bi < defB.size() && defB.test(bi)) db += " b" + std::to_string(bi);
            for (size_t bi = 0; bi < numBlocks; ++bi) if (idf.test(bi)) id += " b" + std::to_string(bi);
            CFG_DEBUG_PRINT("SsaRename", "phi-place v%d: def-blocks{%s } IDF{%s }\n",
                            static_cast<int>(v.num()), db.c_str(), id.c_str());
        }
        // The IDF's blocks in id order, as a walk of every block id would visit them --
        // without that walk, which made placement variables x blocks.
        idf.forEachSetBit([&](size_t bi) {
            CFGBlock* blk = cfg.blocks[bi].get();
            // Skip unreachable join points -- SSA only
            // covers the reachable subgraph. Unreachable blocks pass
            // through with whatever ops they had.
            if (!blk->reachable) return;
            // Skip blocks that ALREADY have a phi defining `v`. This
            // happens in BeladyRename's re-rename: a spilled value whose
            // original def is itself a phi (e.g. a loop counter) has
            // that phi's block in defBlocks, so the IDF of the post-spill
            // def-set re-derives "this block needs a phi for v" — but the
            // original phi already serves that merge. Inserting a second,
            // placeholder-operand phi here creates an extra def of v with
            // an entry-edge operand the rename can only leave as the
            // un-renamed placeholder (v has no value on the loop's
            // entry edge — the original phi handles init). That dangling
            // operand is invalid SSA and corrupts liveness/coloring
            // downstream (a loop counter can stop incrementing). The
            // existing phi's rd/inputs are renamed
            // correctly by the rename pass, so reuse it.
            {
                bool alreadyHasPhiForV = false;
                for (const auto& in : blk->irBlock->instructions) {
                    if (in.op != OpRegistry::PHI) break;  // phis sit at the head
                    if (in.rd == v) { alreadyHasPhiForV = true; break; }
                }
                if (alreadyHasPhiForV) {
                    CFG_DEBUG_PRINT("SsaRename",
                        "skip dup phi for v%d at block %zu (block already "
                        "has a phi defining v%d)\n",
                        static_cast<int>(v.num()), bi, static_cast<int>(v.num()));
                    return;
                }
            }
            // Pruned-SSA gate (Choi-Cytron-Lengauer "Automatic
            // construction of sparse data flow evaluation graphs",
            // POPL'91): place a phi for `v` at this IDF block only if
            // `v` is live-in here. The name-based dup-skip above catches
            // the SAME-name re-derivation (a loop counter whose phi
            // already exists); this catches the DIFFERENT-name spurious
            // phi — a spilled per-iteration update whose def-set spans
            // {body, latch} so its IDF includes the loop header via the
            // back-edge, but which is dead on entry to the header (the
            // loop-carried phi consumes it on the back-edge). Placing it
            // mints a header phi with no real entry-edge value; the
            // rename's edge-reload materialiser then reads the value's
            // spill slot at function entry (garbage), and the dead phi
            // still occupies an XMM across the loop -- overflowing the
            // accumulator file and corrupting coloring. Empty predicate => minimal SSA (SsaConstructor;
            // its dead phis are pruned later by PruneDeadPhis).
            if (shouldPlace && !shouldPlace(v, blk)) {
                CFG_DEBUG_PRINT("SsaRename",
                    "prune non-live-in phi for v%d at block %zu\n",
                    static_cast<int>(v.num()), bi);
                return;
            }
            // Initial phi inputs: same vreg from every predecessor.
            // Replaced during the rename pass's successor-input fill.
            std::vector<VReg> inputs(blk->predecessors.size(), v);
            blk->irBlock->instructions.insert(
                blk->irBlock->instructions.begin(),
                Instr::phi(v, std::move(inputs)));
            P.origVars[blk].push_back(v);
            ++P.numPhisPlaced;
            CFG_DEBUG_PRINT("SsaRename",
                "placed phi for v%d at block %zu (defBlocks count=%zu, %zu preds)\n",
                static_cast<int>(v.num()), bi, defB.count(), blk->predecessors.size());
        });
    }
}

PhiPlacement placePhisAtIDF(
    CFG& cfg,
    const std::vector<BitVector>& defBlocks,
    const std::function<bool(VReg, const CFGBlock*)>& shouldPlace)
{
    PhiPlacement P;
    for (size_t vi = 0; vi < defBlocks.size(); ++vi) {
        if (defBlocks[vi].size() == 0) continue;  // vreg has no defs
        placePhisForVar(cfg, cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)}), defBlocks[vi], shouldPlace, P);
    }
    return P;
}

PhiPlacement placePhisAtIDFSparse(
    CFG& cfg,
    const std::vector<std::pair<VReg, BitVector>>& rows,
    const std::function<bool(VReg, const CFGBlock*)>& shouldPlace)
{
    PhiPlacement P;
    for (const auto& [v, defB] : rows) {
        if (defB.size() == 0) continue;
        placePhisForVar(cfg, v, defB, shouldPlace, P);
    }
    return P;
}

// ============================================================================
// Dominator-tree rename
// ============================================================================

// DFS frame state. Iterative (not recursive) to avoid stack
// exhaustion on deep dominator trees.
struct DomRenameFrame {
    CFGBlock* blk = nullptr;
    VRegList pushedVars{}; // origVars pushed at this frame
    bool processed = false;       // body of this block already renamed?
    size_t childIdx = 0;          // next dom-tree child to descend into
};

// The state renameDominatorTree's DFS threads through its phases.
struct DomTreeRenamer {
    CFG& cfg;
    const PhiPlacement& phiPlacement;
    VRegMinter& minter;
    const std::function<bool(VReg)>& isParticipating;
    const std::function<void(VReg orig, VReg fresh)>& onFreshName;
    RenameResult R{};
    std::unordered_map<CFGBlock*, std::vector<CFGBlock*>> domChildren{};
    std::unordered_map<VReg, std::pair<int32_t, bool>> spillSlotOf{};
    VRegToVRegList stacks{};

    // Build dominator-tree children map.
    void buildDomChildren();
    // Fill spillSlotOf from the already-placed SPILL/RELOAD markers.
    void collectSpillSlots();
    // Mint the entry block's implicit-def names onto the rename stacks.
    void seedEntryImplicitDefs(DomRenameFrame& f,
                               const std::vector<ImplicitDefSeed>& entryImplicitDefs);
    // Rename one block's phis, uses and defs.
    void renameBlockInstrs(CFGBlock* blk, DomRenameFrame& f);
    // Fill the phi inputs this block feeds in its successors, then flush its edge RELOADs.
    void fillSuccessorPhis(CFGBlock* blk);
};

void DomTreeRenamer::buildDomChildren()
{
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        if (blk->idom) {
            domChildren[blk->idom].push_back(blk.get());
        }
    }
}

// Original-name -> (spill slot, isFP), from Belady's
// already-placed SPILL/RELOAD markers. Built BEFORE the rename DFS
// mutates names, so it is keyed by the pre-rename (participating)
// names -- exactly the keys used as `lookupKey` in the successor-
// fill below. Used to materialise a phi operand as an edge RELOAD
// when the participating value has no register def reaching a
// predecessor (its value lives only in its slot there) -- the
// alternative being a dangling placeholder operand that poisons
// liveness/coloring.
void DomTreeRenamer::collectSpillSlots()
{
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (in.op == OpRegistry::SPILL && x64::isVirtualReg(in.rs1)) {
                spillSlotOf.emplace(in.rs1,
                    std::make_pair(in.spillSlot(), in.isRsFP()));
            } else if (in.op == OpRegistry::RELOAD && x64::isVirtualReg(in.rd)) {
                spillSlotOf.emplace(in.rd,
                    std::make_pair(in.spillSlot(), in.isRdFP()));
            }
        }
    }
}

// Entry-block implicit defs -- Cytron's standard handling
// for parameters / live-in values that have no IR-level
// def. Mint fresh names BEFORE walking instructions so any
// use in entry (e.g. a Belady "Wstart trim" SPILL at the
// top of entry) gets renamed via the standard stacks
// lookup. Without this, those uses would resolve against
// an empty stack and pass through unrenamed -- leaving
// their original-name live range unsplit, which is
// exactly the chordal-coloring gap we're closing.
void DomTreeRenamer::seedEntryImplicitDefs(DomRenameFrame& f,
    const std::vector<ImplicitDefSeed>& entryImplicitDefs)
{
    for (const ImplicitDefSeed& seed : entryImplicitDefs) {
        VReg orig = seed.orig;
        if (!x64::isVirtualReg(orig)) continue;
        if (!isParticipating(orig)) continue;
        VReg fresh = minter.mintLike(orig);
        if (onFreshName) onFreshName(orig, fresh);
        stacks[orig.num()].push_back(fresh);
        f.pushedVars.push_back(orig);
        ++R.numFreshNames;
        if (seed.onImplicitDefRenamed) {
            seed.onImplicitDefRenamed(fresh);
        }
        CFG_DEBUG_PRINT("SsaRename",
            "implicit-def at entry: v%d -> v%d\n",
            static_cast<int>(orig.num()), static_cast<int>(fresh.num()));
    }
}

void DomTreeRenamer::renameBlockInstrs(CFGBlock* blk, DomRenameFrame& f)
{
    for (auto& instr : blk->irBlock->instructions) {
        if (instr.op == OpRegistry::PHI) {
            // Phi rd holds the ORIGINAL vreg (set by
            // placePhisAtIDF). If this vreg participates,
            // mint a fresh name; otherwise leave the phi alone
            // (its inputs are also unchanged).
            VReg orig = instr.rd;
            if (!x64::isVirtualReg(orig)) continue;
            if (!isParticipating(orig)) continue;
            VReg fresh = minter.mintLike(orig);
            instr.rd = fresh;
            if (onFreshName) onFreshName(orig, fresh);
            stacks[orig.num()].push_back(fresh);
            f.pushedVars.push_back(orig);
            ++R.numFreshNames;
        } else {
            // Normal instruction: rename uses, then assign a
            // fresh name to the def (if any AND if
            // participating).
            renameUses(instr, stacks);

            // ASK FIRST, MINT SECOND. A VRegMinter has no rollback -- it
            // publishes the high-water mark on every mint -- so with
            // `defToRewrite` nothing is minted and nothing is written unless
            // the def actually participates.
            const VReg orig = defToRewrite(instr);
            if (orig != NO_REG && isParticipating(orig)) {
                const VReg fresh = minter.mintLike(orig);
                rewriteDef(instr, fresh);
                if (onFreshName) onFreshName(orig, fresh);
                stacks[orig.num()].push_back(fresh);
                f.pushedVars.push_back(orig);
                ++R.numFreshNames;
            }
        }
    }
}

// Fill phi inputs in successor blocks where this block is
// a predecessor. Edge RELOADs to materialise
// empty-stack operands are collected here and flushed into
// `blk` AFTER the successors loop (deferred so inserting
// into blk can't invalidate the succ-phi iteration on a
// self-loop where blk == succ).
void DomTreeRenamer::fillSuccessorPhis(CFGBlock* blk)
{
    std::vector<std::pair<CFGBlock*, Instruction>>
        pendingEdgeReloads;
    for (CFGBlock* succ : blk->successors) {
        if (!succ->reachable) continue;
        const size_t predIdx = firstPredIndex(succ, blk);
        if (predIdx == SIZE_MAX) continue;

        // Phi instructions are at the head of succ's block, matched
        // to their keys by forEachSuccPhiKey (placed phis by their
        // origVars entry, consumed from the END).
        // A block with NO origVars entry (BeladyRename placed no
        // new phi here) still needs its PRE-EXISTING phis' operands
        // reconnected: a loop-carried phi from the first SSA
        // construction whose back-edge operand is a value Belady
        // spilled (store-after-def + connect-reload at the latch)
        // must have that operand rewritten to the reload's renamed
        // name. Bailing on an empty/missing origVars would leave such
        // operands pointing at the dead pre-spill name -- a dangling phi
        // input with no def: when BeladyRename places 0 phis, the
        // accumulator's back-edge operand never reaches its
        // connect-reload and the accumulator silently stays at its
        // init. So fall back to an empty origVars so every phi is
        // matched with origVar=NO_REG (lookupKey=currentInput) -- the
        // pre-existing-phi reconnection path below.
        //
        // The block can hold a mix of (a) phis BeladyRename
        // (or this pass) just inserted at IDF -- tracked via
        // `origVars` from placePhisAtIDF -- and (b) phis left
        // over from a previous SSA construction whose inputs
        // may reference vregs that this pass is renaming. For
        // BeladyRename-inserted phis we know the original
        // variable from the placement record; for pre-existing
        // phis we don't, so fall back to the current input
        // value as the lookup key -- if it's a spilled vreg
        // whose stack is non-empty, it gets rewritten just
        // like any other use. Phis we recognize neither way
        // (existing phi for a non-participating vreg with no
        // stack entry) pass through unchanged.
        forEachSuccPhiKey(phiPlacement, succ, predIdx,
                          [&](Instruction& phiInstr, VReg lookupKey) {
            if (!isParticipating(lookupKey)) return;
            size_t lki = static_cast<size_t>(lookupKey.num());
            if (lki < stacks.size() && !stacks[lki].empty()) {
                phiInstr.callArgs[predIdx] = stacks[lki].back();
                return;
            }
            // Stack empty -- no register def of the participating
            // value reaches this predecessor. For a spilled
            // value that means it lives ONLY in its spill slot
            // here. Leaving the placeholder operand makes the
            // phi reference an undefined vreg -- invalid SSA that
            // poisons liveness/coloring (spurious loop-header phis
            // for intra-loop reload-names whose entry operand never
            // gets a def). So materialise the operand as an
            // edge RELOAD from the value's spill slot at this
            // predecessor (the libFirm/Belady spilled-value
            // model -- same as SpilledPhiLower). If we have no
            // slot for it, leave it as-is rather than guess.
            auto slIt = spillSlotOf.find(lookupKey);
            if (slIt == spillSlotOf.end()) return;
            const int32_t slot = slIt->second.first;
            const bool isFP = slIt->second.second;
            VReg freshU = minter.mintLike(lookupKey);
            if (onFreshName) onFreshName(lookupKey, freshU);
            ++R.numFreshNames;
            ++R.numEdgeReloads;
            phiInstr.callArgs[predIdx] = freshU;
            pendingEdgeReloads.emplace_back(
                succ, Instr::reload(freshU, slot));
            CFG_DEBUG_PRINT("SsaRename",
                "edge-reload v%d -> v%d (slot=%d fp=%d) on "
                "edge blk%zu->blk%zu for phi rd=v%d\n",
                static_cast<int>(lookupKey.num()), static_cast<int>(freshU.num()), (int)slot,
                isFP ? 1 : 0, blk->id, succ->id,
                static_cast<int>(phiInstr.rd.num()));
        });
    }

    // Flush edge RELOADs into `blk` (after the successors
    // loop so a self-loop blk==succ couldn't invalidate the
    // phi iteration). insertPointForEdge is recomputed per
    // insertion -- it scans for the branch to `edgeSucc`, which
    // the just-inserted RELOADs (not branches) don't disturb.
    for (auto& [edgeSucc, reload] : pendingEdgeReloads) {
        auto& bi = blk->irBlock->instructions;
        size_t at = insertPointForEdge(*blk->irBlock,
                                       edgeSucc->irBlock);
        bi.insert(bi.begin() + at, reload);
    }
}

RenameResult renameDominatorTree(
    CFG& cfg,
    const PhiPlacement& phiPlacement,
    VRegMinter& minter,
    const std::function<bool(VReg)>& isParticipating,
    const std::function<void(VReg orig, VReg fresh)>& onFreshName,
    const std::vector<ImplicitDefSeed>& entryImplicitDefs)
{
    DomTreeRenamer rn{cfg, phiPlacement, minter, isParticipating, onFreshName};

    if (!cfg.entry || !cfg.entry->reachable) return rn.R;

    rn.buildDomChildren();
    rn.collectSpillSlots();

    // Per-vreg stacks of currently-active fresh names. A vreg is in
    // `stacks` only if at least one fresh name was pushed for it,
    // which means at least one of its defs was participating. Non-
    // participating uses look up here, find nothing, and pass through.
    // VRegToVRegList is dense (vector<VRegList> indexed by VReg). Size to
    // numVars so every isParticipating origVar has an in-bounds slot ; non-
    // participating slots stay empty.
    rn.stacks = VRegToVRegList(computeMaxVReg(cfg) + 1);

    std::vector<DomRenameFrame> stack;
    stack.push_back({cfg.entry, {}, false, 0});

    while (!stack.empty()) {
        DomRenameFrame& f = stack.back();
        CFGBlock* blk = f.blk;

        if (!f.processed) {
            if (blk == cfg.entry) {
                rn.seedEntryImplicitDefs(f, entryImplicitDefs);
            }

            rn.renameBlockInstrs(blk, f);

            CFG_DEBUG_PRINT("SsaRename",
                "processed block %zu, successors: count=%zu\n",
                blk->id, blk->successors.size());

            rn.fillSuccessorPhis(blk);

            f.processed = true;
        }

        // Visit next dominator-tree child.
        const auto& children = rn.domChildren[blk];
        if (f.childIdx < children.size()) {
            CFGBlock* child = children[f.childIdx++];
            stack.push_back({child, {}, false, 0});
            continue;
        }

        // All children visited -- pop pushed names and unwind this
        // frame.
        for (VReg origVar : f.pushedVars) {
            size_t ovi = static_cast<size_t>(origVar.num());
            if (ovi < rn.stacks.size() && !rn.stacks[ovi].empty()) {
                rn.stacks[ovi].pop_back();
            }
        }
        stack.pop_back();
    }

    return rn.R;
}


RenameResult renameDominatorTreeSparse(
    CFG& cfg,
    const PhiPlacement& phiPlacement,
    VRegMinter& minter,
    const std::function<bool(VReg)>& isParticipating,
    const std::function<void(VReg orig, VReg fresh)>& onFreshName,
    const std::vector<CFGBlock*>& scopeIn)
{
    RenameResult R;
    if (!cfg.entry || !cfg.entry->reachable) return R;

    // The blocks the DFS would visit: reachable and in the dominator tree, once each.
    std::vector<CFGBlock*> scope;
    {
        std::unordered_set<CFGBlock*> seen;
        for (CFGBlock* b : scopeIn) {
            if (!b || !b->reachable || !b->irBlock) continue;
            if (b != cfg.entry && !b->idom) continue;
            if (seen.insert(b).second) scope.push_back(b);
        }
    }
    // The DFS's visiting order: dominator-tree preorder, each block's children in
    // cfg.blocks order (its child lists are built by a walk of cfg.blocks; a block's id
    // is its index there). Of two blocks neither dominating the other, the one under the
    // earlier child of their lowest common dominator comes first.
    auto dfsBefore = [](CFGBlock* a, CFGBlock* b) {
        if (a == b) return false;
        if (DominanceAnalysis::dominates(a, b)) return true;
        if (DominanceAnalysis::dominates(b, a)) return false;
        CFGBlock* ca = a;
        while (!DominanceAnalysis::dominates(ca->idom, b)) ca = ca->idom;
        CFGBlock* cb = b;
        while (!DominanceAnalysis::dominates(cb->idom, a)) cb = cb->idom;
        return ca->id < cb->id;
    };
    std::sort(scope.begin(), scope.end(), dfsBefore);

    // Spill slots of participating values, read before any rename, as the DFS reads
    // them: only to recognise the edge-RELOAD case below.
    std::unordered_set<VReg> hasSpillSlot;
    for (CFGBlock* b : scope)
        for (const Instruction& in : b->irBlock->instructions) {
            if (in.op == OpRegistry::SPILL && x64::isVirtualReg(in.rs1)) hasSpillSlot.insert(in.rs1);
            else if (in.op == OpRegistry::RELOAD && x64::isVirtualReg(in.rd)) hasSpillSlot.insert(in.rd);
        }

    // Each participating value's def blocks with the last fresh name each gave it,
    // filled as the walk passes them (a dominator is always passed first).
    struct Site { CFGBlock* block; VReg last; };
    std::unordered_map<VReg, std::vector<Site>> sitesOf;
    // The name in force at the END of `b` (or entering b, with `strict`): b's own last
    // def, else the last def in the deepest def block strictly dominating b -- the top
    // of the DFS's stack there. NO_REG when there is none.
    auto nameAt = [&](VReg orig, const CFGBlock* b, bool strict) -> VReg {
        auto it = sitesOf.find(orig);
        if (it == sitesOf.end()) return NO_REG;
        const Site* best = nullptr;
        for (const Site& s : it->second) {
            if (s.block == b) {
                if (!strict) return s.last;
                continue;
            }
            if (!DominanceAnalysis::dominates(s.block, b)) continue;
            if (!best || s.block->domPre > best->block->domPre) best = &s;
        }
        return best ? best->last : NO_REG;
    };

    // Uses and defs, block by block in the DFS's order.
    std::unordered_map<VReg, VReg> local;   // this block's defs so far: orig -> fresh
    for (CFGBlock* blk : scope) {
        local.clear();
        auto mint = [&](VReg orig) {
            const VReg fresh = minter.mintLike(orig);
            if (onFreshName) onFreshName(orig, fresh);
            local[orig] = fresh;
            ++R.numFreshNames;
            return fresh;
        };
        for (Instruction& instr : blk->irBlock->instructions) {
            if (instr.op == OpRegistry::PHI) {
                const VReg orig = instr.rd;
                if (!x64::isVirtualReg(orig) || !isParticipating(orig)) continue;
                instr.rd = mint(orig);
                continue;
            }
            renameUsesVia(instr, [&](VReg field) -> VReg {
                auto it = local.find(field);
                if (it != local.end()) return it->second;
                return nameAt(field, blk, /*strict=*/true);
            });
            const VReg orig = defToRewrite(instr);
            if (orig != NO_REG && isParticipating(orig)) rewriteDef(instr, mint(orig));
        }
        for (const auto& [orig, fresh] : local) sitesOf[orig].push_back({blk, fresh});
    }

    // Phi inputs: on each edge into a scope block, the name in force at the end of the
    // predecessor -- what the DFS writes when it leaves that predecessor.
    for (CFGBlock* succ : scope) {
        if (succ->irBlock->instructions.empty() ||
            succ->irBlock->instructions.front().op != OpRegistry::PHI) continue;
        std::unordered_set<CFGBlock*> filled;
        for (CFGBlock* pred : succ->predecessors) {
            if (!pred->reachable || (pred != cfg.entry && !pred->idom)) continue;
            if (!filled.insert(pred).second) continue;   // the first slot only, as the DFS
            const size_t predIdx = firstPredIndex(succ, pred);
            forEachSuccPhiKey(phiPlacement, succ, predIdx,
                              [&](Instruction& phiInstr, VReg lookupKey) {
                if (!isParticipating(lookupKey)) return;
                const VReg now = nameAt(lookupKey, pred, /*strict=*/false);
                if (now != NO_REG) {
                    phiInstr.callArgs[predIdx] = now;
                    return;
                }
                if (hasSpillSlot.count(lookupKey))
                    throw std::logic_error(
                        "renameDominatorTreeSparse: v" + std::to_string(lookupKey.num()) +
                        " has a spill slot and no def reaching " + blockId(pred) +
                        " -> " + blockId(succ) +
                        "; this rename does not materialise edge RELOADs (use renameDominatorTree)");
            });
        }
    }
    return R;
}
