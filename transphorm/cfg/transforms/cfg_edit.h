#pragma once

// ============================================================================
// Primitives for structural CFG edits
// ============================================================================
//
// Minting a block, remapping an instruction's registers, and re-ordering a phi's
// incoming values after `rebuildEdges` are needed by every pass that reshapes
// control flow. They are here so a new consumer extends this file instead of
// writing a near-copy.
//
// `applyPhiFixups` in particular implements the snapshot-and-rebuild that every
// structural edit needs: a phi's `callArgs` are positional against
// `block->predecessors`, that parallelism dies at `rebuildEdges`, and the only
// safe route is to record (predecessor -> value) BEFORE the edit and rebuild
// `callArgs` from it after. Getting this wrong yields a phi reading the wrong
// edge's value, which is a miscompile rather than a crash.

#include <transphorm/ir_access.h>   // InstrAccess::firstTerminatorPos (the group's start)
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/symbols.h>

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/vreg_minter.h> // cloneBodyRegionCopy mints the clone's names

#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Where to insert code that must run on EVERY path out of a block -- typically a
// hoist into a loop preheader. Before the block's whole TERMINATOR GROUP, and
// before the compare that group's conditional jump reads.
//
// Both halves are load-bearing and each one is a miscompile if skipped:
//
//  * A two-way block ends `[cmp][jcc target][jmp fallthrough]`, so stepping back
//    over ONE terminator (a `size() - 1` idiom) lands BETWEEN the two jumps --
//    where the code runs only when the jcc is NOT taken. A preheader that
//    carries a GUARD -- which is every ROTATED loop -- would then run an
//    invariant hoisted into it off the path INTO the loop, and the loop reads an
//    uninitialised register (`mov v25, 3` after `jne header`).
//  * Stopping at the top of the terminator group is still wrong for anything
//    that writes EFLAGS, because it lands between the `cmp` and the `jcc` that
//    reads it, silently rewriting the branch condition. The hoists move ADD /
//    IMUL chains, so this is not hypothetical -- it would trade one miscompile
//    for another.
//
// Skipping the compare costs nothing in operand availability: a compare defines
// no register, so nothing inserted here can depend on it. It is skipped only
// when the group actually contains a CONDITIONAL jump, so a single-`jmp`
// preheader keeps its position.
//  * THIRD hazard: the group is located by
//    `firstTerminatorPos`, NOT by walking back over the trailing RUN. A run-scan
//    stops at the first non-terminator it meets from the end, and drop
//    elaboration deliberately places a drop BETWEEN a Jcc and the following jmp
//    to target one edge -- so the scan returns a position after the Jcc, on the
//    fall-through path only. On a well-formed tail the two
//    agree index-for-index, so this only ever corrects the interleaved shape.
inline size_t insertPosBeforeTerminators(const std::vector<Instruction>& ins) {
    size_t at = InstrAccess::firstTerminatorPos(ins);
    bool conditional = false;
    for (size_t i = at; i < ins.size(); ++i)
        if (isCondJumpOp(ins[i].op)) { conditional = true; break; }
    if (conditional)
        while (at > 0 && isBranchCompare(ins[at - 1].op)) --at;
    return at;
}

// A block's PHIs must stay at its head, so anything inserted at a head goes AFTER
// them -- and a phi added to a block that already has some must go after the LAST
// one, never at `begin()`, whenever a PhiFixup already records an existing phi by
// INDEX. Inserting at the front renumbers every phi below it, so a recorded `idx`
// then names the wrong instruction: two fixups collide on the new phi while the
// real one keeps stale positional callArgs against its now-longer predecessor
// list. That is a miscompile, not a crash, and the verifier stays clean, because
// every phi involved is individually well-formed (for_loops_selftest's nested
// cases cover it).
inline size_t cfgAfterPhis(const BasicBlock& bb) {
    size_t i = 0;
    while (i < bb.instructions.size() && bb.instructions[i].op == OpRegistry::PHI) ++i;
    return i;
}

// The index just past the entry block's ALLOC_LOCALS, or 0 when it has none: where the prologue
// ends and anything that must run first in the body (param homes, param loads) goes.
inline size_t cfgAfterAllocLocals(const BasicBlock& bb) {
    for (size_t i = 0; i < bb.instructions.size(); ++i)
        if (bb.instructions[i].op == OpRegistry::ALLOC_LOCALS) return i + 1;
    return 0;
}

// Past ALLOC_LOCALS and the callee-saved saves after it (FLAG_PROLOGUE_SAVE): the first body
// position. Param homes and loads go here -- ahead of a save they shift it off the offset the
// unwind metadata records, and the JIT rejects the frame.
inline size_t cfgAfterPrologueSaves(const BasicBlock& bb) {
    size_t at = cfgAfterAllocLocals(bb);
    while (at < bb.instructions.size() && bb.instructions[at].hasFlag(FLAG_PROLOGUE_SAVE)) ++at;
    return at;
}

// The index just past the CALL at `callIdx` and the parallel-copy group capturing its return
// registers, when it has one (a SysV aggregate of 9..16 bytes comes back in RAX:RDX / XMM0:XMM1:
// IRGen::emitAggregateReturnCopyOut, COPYs from the physical registers, FLAG_PM_MEMBER, the last
// FLAG_PM_LAST). What runs "after the call" goes here: inserted between the two, it runs while
// the result is still in caller-saved registers, and a call there destroys it.
inline size_t cfgAfterCallResult(const BasicBlock& bb, size_t callIdx) {
    const auto& in = bb.instructions;
    size_t i = callIdx + 1;
    while (i < in.size() && in[i].op == Op::COPY && in[i].hasFlag(FLAG_PM_MEMBER) &&
           x64::isPhysicalIndex(in[i].rs1)) {
        if (in[i].hasFlag(FLAG_PM_LAST)) return i + 1;
        ++i;
    }
    if (i != callIdx + 1)
        throw std::runtime_error("cfgAfterCallResult: a call's return-register capture has no "
                                 "FLAG_PM_LAST");
    return i;
}

// Remap one register operand through M (identity if absent / NO_REG).
inline VReg cfgRemapReg(VReg r, const std::unordered_map<VReg, VReg>& M) {
    if (r == NO_REG) return NO_REG;
    auto it = M.find(r);
    return it != M.end() ? it->second : r;
}

// Name the def a clone of `in` will make: a vreg def gets a fresh one of its own class
// (pool and width, `mintLike`) in M -- a cloned FP def that lost its XMM class would be
// liveness'd, interfered and coloured as a GPR. A physreg def keeps its name: a marshal COPY
// around an ASM_BLOCK names the block's input/output pin in `rd`, the same pin in every copy,
// and renamed it is a vreg-to-vreg move that pins nothing.
void cfgMintDef(const Instruction& in, std::unordered_map<VReg, VReg>& M, VRegMinter& minter);

// Clone `src`, rewriting every register field through M. Verbatim for op / imm /
// disp / flags / size / scale / targetBlock. Stores keep rd as a use (an
// invariant base ptr not in M -> identity); real defs are pre-seeded in M.
//
// EVERY register-bearing field must be listed here: rd, rs1, rs2, rs3, mask,
// callResult, retValue and each callArg. A field missed here is a register that
// silently keeps pointing at the ORIGINAL value after a clone.
inline Instruction cfgCloneRemap(const Instruction& src,
                                 const std::unordered_map<VReg, VReg>& M) {
    Instruction d = src;
    d.rd  = cfgRemapReg(d.rd, M);
    d.rs1 = cfgRemapReg(d.rs1, M);
    d.rs2 = cfgRemapReg(d.rs2, M);
    d.rs3 = cfgRemapReg(d.rs3, M);
    d.mask = cfgRemapReg(d.mask, M);
    d.callResult = cfgRemapReg(d.callResult, M);
    d.retValue   = cfgRemapReg(d.retValue, M);
    for (auto& a : d.callArgs) a = cfgRemapReg(a, M);
    return d;
}

// Rewrite every USE operand equal to `from` to `to` in `in`. Mirrors the use
// fields getUses reads (rd-when-isRdUse, rs1/rs2/rs3, callArgs, retValue). SOUND
// to apply blindly at a post-loop use site: `from` is an SSA value defined INSIDE
// the loop, so outside it can only ever appear as a use, never a def. Returns the
// number of operands rewritten.
//
// `isRdUse` is what decides whether `rd` counts, rather than the caller guessing:
// a store's `rd` is its base pointer, and op_registry is where that question is
// already answered. The sibling of cfgCloneRemap for the single-value in-place
// case -- that one also rewrites DEFS, which is right for a clone and wrong here.
//
// Defined in cfg_edit.cpp. Not for a PHI, whose inputs are per-edge.
size_t replaceVRegUse(Instruction& in, VReg from, VReg to);

// Every edge of `blk` to `from` -- a jump's target, a SWITCH_BR's default and its cases --
// retargeted to `to`; the count. The one spelling of "redirect this block's edge": a site
// that tested only the trailing JMP left a latch whose exit is its TAKEN branch
// (`jae exit ; jmp header`) still exiting past the unroller's remainder, and a site that
// skipped the op test read `targetBlock` off a CALL, where it holds the callee name.
size_t cfgRetargetEdges(BasicBlock& blk, const BasicBlock* from, BasicBlock* to);

// Where to place code that must run on ONE out-edge, pred -> succ, without splitting it: just
// before the branch in `pred` that TAKES the edge (its last jump to `succ`). In
// `... ; JE succ ; JMP other` that is before the JE -- before the trailing JMP would skip the code
// on the taken edge. On a critical edge the code also runs on pred's other out-edges, so what is
// placed must be dead there (a fresh temp only the edge's phi reads); in return there is no CFG
// mutation, so phi/predecessor alignment holds. A block with no branch to `succ` is a malformed
// CFG and throws. Shared by cssa_isolate, spill_in_place and spilled_phi_lower.
size_t cfgEdgeInsertPoint(const BasicBlock& pred, const BasicBlock* succ);

// Collapse every phi in `blocks` that names a SINGLE distinct incoming value: the
// phi result is replaced by that value everywhere in the function and the phi is
// erased. Returns how many were collapsed.
//
// Not cosmetic. A structural edit
// that removes a predecessor leaves the phi it fed reading one value, and a
// redundant phi plus its coalesced input reads as `interfering-same-color` to
// PHORM_VERIFY -- a false positive, because RegRewrite would have collapsed it
// later anyway. Removing it here keeps the IR clean at COLORING time, which is
// where that noise otherwise surfaces.
//
// A NO_REG incoming and a self-reference are both ignored when deciding
// triviality: the first is an undef edge, the second is the back edge of a phi
// that carries only itself, and neither makes the phi carry a second value.
//
// AN LCSSA EXIT PHI IS KEPT even though it is one-input, and that exception is
// the whole reason this is not a three-line loop: a one-input phi whose value is
// defined inside a loop the phi's block sits OUTSIDE of is naming that loop's
// live-out at its boundary, not restating a value. Erase it and blocks further
// out name the in-loop value directly, so the next pass that deletes or reshapes
// that loop carries the definition away and leaves them dangling. Requires
// `block->loop` to be current, i.e. LoopAnalysis materialized since the last
// structural edit.
//
// SINGLE PASS over `blocks`, deliberately: collapsing one phi can in principle
// make another trivial, but every caller has a one-level shape and a fixpoint
// here would silently change what loop_deletion does.
//
// MUST run AFTER applyPhiFixups and after nothing else holds a PhiFixup: fixups
// address a phi by INDEX within its block, and erasing a phi renumbers every one
// below it (see cfgAfterPhis for what that costs).
//
// Reads who defines and who names a value from `mentions`, which it keeps current
// (each substitution is aliased). Returns each substitution made, (phi result, the
// value now named in its place).
using VRegSubstitutions = std::vector<std::pair<VReg, VReg>>;
struct MentionIndex;
VRegSubstitutions collapseTrivialPhis(CFG& cfg, const std::vector<CFGBlock*>& blocks,
                                      MentionIndex& mentions);

// A freshly minted block, in both representations the pipeline keeps in step:
// the IR BasicBlock that owns the instructions, and the CFGBlock that carries
// edges/analysis state.
struct NewCfgBlock { BasicBlock* ir; CFGBlock* cfgb; };

// Create an empty block and register it with BOTH the Function (which owns the
// IR blocks) and the CFG (which owns the analysis wrappers). Marked reachable:
// a caller mints a block in order to route control INTO it, and an unreachable
// block would be cleared by the next reachability pass.
// Register an ALREADY-BUILT block with both: for a caller that assembles a block's
// instructions before deciding to keep it (drop elaboration's drop chains).
NewCfgBlock cfgAdoptBlock(CFG& cfg, std::unique_ptr<BasicBlock> irb);

inline NewCfgBlock cfgMakeBlock(CFG& cfg, const char* label) {
    return cfgAdoptBlock(cfg, std::make_unique<BasicBlock>(ISymbol::intern(label)));
}

// Ops a block copier (loop rotation's guard, loop tail dup, layout's copy-on-connect)
// refuses to copy verbatim: a multi-target dispatch it does not retarget, a call or
// a DROP (a pre-RA call), and an ASM_BLOCK, whose opaque payload (labels included)
// is not a plain instruction.
inline bool isNonClonableOp(Op op) {
    return op == OpRegistry::DROP || op == OpRegistry::SWITCH_BR || isCallOp(op) ||
           op == Op::ASM_BLOCK;
}

// A phi whose callArgs must be ordered against its block's predecessors, which
// is only knowable AFTER rebuildEdges. Recorded as (predecessor IR block ->
// incoming value) so the order can be reconstructed however the edges land.
struct PhiFixup {
    BasicBlock* block;   // the block holding the phi (IR)
    int idx;             // instruction index of the phi within block
    std::vector<std::pair<BasicBlock*, VReg>> edges;  // pred -> value
    // Edges this fixup only PRESERVES: the value the edge already carried, re-stated so the
    // rebuild does not leave it NO_REG. One fills a predecessor no fixup for this phi sets,
    // and never overrides one that does, whatever the order. Restating as a set edge instead
    // is how two loops unrolled in one round with a SHARED exit lost an update: each kept the
    // other's latch edge at its pre-unroll value, and the later fixup put it back.
    std::vector<std::pair<BasicBlock*, VReg>> keepEdges;
    // WHO RECORDED THIS, for the staleness diagnostic below. A stale fixup is only
    // actionable if you know which site produced it -- there are several per transform and
    // they are recorded at different points in the edit sequence, so "some fixup is stale"
    // costs a bisect while "the exit-snapshot one is stale" names the bug. A literal, never
    // owned: every caller passes a string constant.
    const char* origin = "?";
    // The block's IDENTITY when the fixup was recorded. Purely diagnostic, and it answers the
    // one question the pointer cannot: a stale fixup can mean the block SHRANK (idx now past
    // its phis) or that the BasicBlock was FREED and its address reused by a later-minted
    // block, in which case `block` is a perfectly valid pointer to something else entirely.
    // Those two have different fixes and are indistinguishable at the point of failure.
    ISymbol labelAtRecord;
    int sizeAtRecord = -1;
};

// Record every phi in `blocks` as (predecessor -> incoming value) BEFORE any edge is
// touched. Non-negotiable: callArgs are
// positional against `predecessors`, that parallelism dies at rebuildEdges, and afterwards
// there is no way to know which value came from which edge. Rebuilt via applyPhiFixups.
inline void recordPhiFixups(const std::vector<CFGBlock*>& blocks, const char* origin,
                            std::vector<PhiFixup>& out) {
    for (CFGBlock* B : blocks) {
        if (!B->irBlock) continue;
        auto& ins = B->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            if (ins[i].op != OpRegistry::PHI) continue;
            PhiFixup f;
            f.origin = origin;
            f.block = B->irBlock;
            f.idx = static_cast<int>(i);
            f.labelAtRecord = B->irBlock->label;
            f.sizeAtRecord = static_cast<int>(ins.size());
            for (size_t p = 0; p < B->predecessors.size(); ++p) {
                VReg v = (p < ins[i].callArgs.size()) ? ins[i].callArgs[p] : NO_REG;
                f.edges.push_back({B->predecessors[p]->irBlock, v});
            }
            out.push_back(std::move(f));
        }
    }
}

// LLVM's LoopSimplify, the preheader half: when L's one entry block also branches
// elsewhere (tre_fact after TRE enters its loop from the `n <= 1` test), a new block
// `label` on that edge holding only `jmp header`, which the header's phis take their entry
// values from. Records those fixups; the caller rebuilds the edges. The new block, or null
// when the entry is already dedicated or there is not exactly one.
BasicBlock* cfgSplitLoopEntry(CFG& cfg, const LoopInfo* L, const char* label, std::vector<PhiFixup>& fixups);

// A fixup for the phi at `idx` of `b` with the given (predecessor -> value) edges: how a
// pass states the edges of a phi it CREATED (recordPhiFixups covers existing ones).
inline void addPhiFixup(std::vector<PhiFixup>& out, BasicBlock* b, int idx, const char* origin,
                        std::vector<std::pair<BasicBlock*, VReg>> edges) {
    PhiFixup f;
    f.block = b;
    f.idx = idx;
    f.edges = std::move(edges);
    f.origin = origin;
    f.labelAtRecord = b->label;
    f.sizeAtRecord = static_cast<int>(b->instructions.size());
    out.push_back(std::move(f));
}

// Duplicate `bodyBlocks` (a loop, or a loop body), give every def in the region a fresh
// name, and retarget intra-region branches at the copies. Branch targets that LEAVE the
// region are deliberately left alone -- rewiring them is what distinguishes one caller from
// the next, so the helper must not guess.
//
// `M` carries the caller's pre-seeded substitutions IN and receives a fresh name for every
// region def OUT, so the caller can read the copy's outputs. Returns false when an internal
// phi has a predecessor outside the region; the caller treats that as a decline.
//
// THE HEADER'S PHIS ARE SKIPPED, and that is the one thing a new caller must know. It suits
// unrolling, where each copy is straight-line and the caller seeds the incoming values via
// `M` + `headerPrologue`. A caller cloning a loop that REMAINS a loop (unswitching) has to
// build the clone header's phis itself, with incomings from the clone's own preheader edge
// and its own latch.
//
// Defined in cfg_edit.cpp. The VRegMinter carries the register class of every fresh name.
bool cloneBodyRegionCopy(CFG& cfg,
                         const std::vector<CFGBlock*>& bodyBlocks,
                         CFGBlock* headerCfg,
                         const InstrVec& headerPrologue,
                         const char* labelSuffix,
                         std::unordered_map<VReg, VReg>& M,
                         VRegMinter& minter,
                         std::vector<PhiFixup>& fixups,
                         std::unordered_map<CFGBlock*, BasicBlock*>& blockMap,
                         std::unordered_map<BasicBlock*, BasicBlock*>& irClone);

// Order each recorded phi's callArgs to match its (freshly rebuilt) predecessor
// list. Run AFTER cfg.rebuildEdges(). A predecessor with no recorded edge gets
// NO_REG rather than silently inheriting a neighbour's value.
inline void applyPhiFixups(std::vector<PhiFixup>& fixups) {
    for (size_t i = 0; i < fixups.size(); ++i) {
        PhiFixup& f = fixups[i];
        if (!f.block) continue;                 // already folded into an earlier entry
        // ACCUMULATE PER PHI. Rebuilding each phi from whichever fixup came LAST
        // would let a second fixup naming the same phi drop the first one's
        // edges, filling those predecessors with NO_REG -- an undefined read on a
        // reachable edge.
        //
        // Two fixups for one phi is not a caller error -- it happens whenever two
        // transforms, or two invocations of one, add predecessors to the same
        // block (two early-exit-unrolled loops sharing an exit target, each
        // recording the exit phi with its OWN landing blocks). Merging here
        // removes the trap for every caller instead of asking each to remember it.
        //
        // A predecessor named by more than one fixup takes the LATER value, so a
        // deliberate override still wins.
        for (size_t j = i + 1; j < fixups.size(); ++j) {
            if (fixups[j].block != f.block || fixups[j].idx != f.idx) continue;
            for (auto& e : fixups[j].edges) {
                bool overrode = false;
                for (auto& ex : f.edges)
                    if (ex.first == e.first) { ex.second = e.second; overrode = true; break; }
                if (!overrode) f.edges.push_back(e);
            }
            for (auto& e : fixups[j].keepEdges) f.keepEdges.push_back(e);
            fixups[j].block = nullptr;          // consumed
        }
        // LOUD, because the silent version corrupts the HEAP. `idx` is positional and
        // recorded BEFORE the edit, so every hazard this file already documents makes it
        // stale -- a phi erased below it, an instruction inserted above it, the block
        // freed. Indexing past the end and then assigning `callArgs` is an out-of-bounds
        // WRITE, which glibc's allocator reports as an abort INSIDE this function while
        // MSVC's release CRT does not check at all -- which is why it has to throw here.
        std::string ops;
        for (const auto& in : f.block->instructions) {
            if (!ops.empty()) ops += ",";
            ops += std::to_string(static_cast<int>(in.op));
        }
        const std::string where = std::string("fixup[") + std::to_string(i) + "/" +
                                  std::to_string(fixups.size()) + "] from '" + f.origin +
                                  "' -> block '" + f.block->label.c_str() + "' idx " +
                                  std::to_string(f.idx) + " of " +
                                  std::to_string(f.block->instructions.size()) +
                                  " [ops " + ops + "]" +
                                  (f.sizeAtRecord >= 0
                                       ? (", recorded as '" + std::string(f.labelAtRecord.c_str()) +
                                          "' with " + std::to_string(f.sizeAtRecord) + " instrs" +
                                          (f.labelAtRecord == f.block->label
                                               ? " (same block, it SHRANK)"
                                               : " (DIFFERENT block -- the original was freed and "
                                                 "its address reused)"))
                                       : std::string());
        if (f.idx < 0 || static_cast<size_t>(f.idx) >= f.block->instructions.size())
            throw std::runtime_error("applyPhiFixups: stale fixup, index past the end -- " +
                                     where + ". The block was edited or freed after the "
                                     "fixup was recorded.");
        auto& phi = f.block->instructions[f.idx];
        if (phi.op != OpRegistry::PHI)
            throw std::runtime_error("applyPhiFixups: stale fixup, not a PHI (op " +
                                     std::to_string(static_cast<int>(phi.op)) + ") -- " +
                                     where + ". The instruction list shifted after the "
                                     "fixup was recorded.");
        const auto& preds = f.block->predecessors;
        std::vector<VReg> args(preds.size(), NO_REG);
        for (size_t p = 0; p < preds.size(); ++p) {
            bool set = false;
            for (auto& e : f.edges) if (e.first == preds[p]) { args[p] = e.second; set = true; break; }
            if (set) continue;
            for (auto& e : f.keepEdges) if (e.first == preds[p]) { args[p] = e.second; break; }
        }
        phi.callArgs = std::move(args);
    }
}

// The whole-CFG form of the same discipline, for a pass that edits edges without
// minting phis: snapshot EVERY phi's (predecessor -> value) before the edit, then
// rebuild callArgs from it after rebuildEdges.
struct PhiArgsByPred { CFGBlock* blk; size_t idx; std::unordered_map<CFGBlock*, VReg> in; };

inline void cfgSnapshotBlockPhis(CFGBlock* blk, std::vector<PhiArgsByPred>& out) {
    if (!blk->irBlock) return;
    const auto& ins = blk->irBlock->instructions;
    for (size_t i = 0; i < ins.size(); ++i) {
        if (ins[i].op != OpRegistry::PHI) continue;
        PhiArgsByPred c; c.blk = blk; c.idx = i;
        for (size_t p = 0; p < blk->predecessors.size(); ++p)
            c.in[blk->predecessors[p]] =
                (p < ins[i].callArgs.size()) ? ins[i].callArgs[p] : NO_REG;
        out.push_back(std::move(c));
    }
}

inline std::vector<PhiArgsByPred> cfgSnapshotPhis(CFG& cfg) {
    std::vector<PhiArgsByPred> caps;
    for (auto& blk : cfg.blocks) cfgSnapshotBlockPhis(blk.get(), caps);
    return caps;
}

// The phis of `blocks`, each block once.
inline std::vector<PhiArgsByPred> cfgSnapshotPhisOf(const std::vector<CFGBlock*>& blocks) {
    std::vector<PhiArgsByPred> caps;
    std::unordered_set<CFGBlock*> seen;
    for (CFGBlock* b : blocks)
        if (seen.insert(b).second) cfgSnapshotBlockPhis(b, caps);
    return caps;
}

// The value that arrived from `from` now arrives from `to` (a block merged into, or
// replaced on the edge by, `to`). Must run before `from` is freed.
inline void cfgRekeyPhiPred(std::vector<PhiArgsByPred>& caps, CFGBlock* from, CFGBlock* to) {
    for (auto& c : caps) {
        auto it = c.in.find(from);
        if (it == c.in.end()) continue;
        const VReg v = it->second;   // copied out: the insert below may rehash
        c.in.erase(it);
        c.in[to] = v;
    }
}

// cfgRekeyPhiPred for every (from -> to) of `remap` in one pass over the snapshots, where a
// call per pair walked them all each time (merges x phis). A `to` that is itself a `from`
// is followed to the end of its chain. Must run before any `from` is freed.
void cfgRekeyPhiPreds(std::vector<PhiArgsByPred>& caps,
                      const std::unordered_map<CFGBlock*, CFGBlock*>& remap);

// Rebuild the callArgs of every snapshotted phi in a block `keep` accepts, in its
// block's CURRENT predecessor order; an unrecorded predecessor gets NO_REG. `keep`
// sees the block pointer before anything dereferences it, so it may reject a
// CFGBlock the edit freed.
template <class Keep>
inline void cfgRealignPhis(const std::vector<PhiArgsByPred>& caps, Keep keep) {
    for (const auto& c : caps) {
        if (!keep(c.blk) || !c.blk->irBlock) continue;
        auto& ins = c.blk->irBlock->instructions;
        if (c.idx >= ins.size() || ins[c.idx].op != OpRegistry::PHI)
            throw std::runtime_error(std::string("cfgRealignPhis: stale snapshot in block '") +
                                     c.blk->irBlock->label.c_str() + "' idx " +
                                     std::to_string(c.idx) + " of " +
                                     std::to_string(ins.size()) +
                                     " -- the edit moved or removed a phi it had snapshotted.");
        std::vector<VReg> args;
        args.reserve(c.blk->predecessors.size());
        for (CFGBlock* p : c.blk->predecessors) {
            auto vi = c.in.find(p);
            args.push_back(vi != c.in.end() ? vi->second : NO_REG);
        }
        ins[c.idx].callArgs = std::move(args);
    }
}

// After an edit that only removes edges: rebuild them, clear every block no longer
// reachable from the entry so it contributes none, and unlink it so surviving
// predecessor lists drop it. Returns the reachable set. The cleared blocks are left
// with NO terminator; see cfgTerminateCleared.
std::unordered_set<CFGBlock*> cfgPruneUnreachable(CFG& cfg);

// Delete the `dead` blocks outright (both the Function's and the CFG's), renumber the
// survivors' ids contiguously (analyses size BitVectors by id), drop every CFG-resident
// analysis result that holds block pointers (`cfg.loops`, each block's loop / isLoopHeader /
// idom / domChildren; the analysis CACHE is the caller's to invalidate), and rebuild the
// edges. No surviving jump may still target a dead block. The BasicBlocks are DESTROYED:
// every pointer in `dead` dangles afterwards, so read their labels first.
void cfgEraseBlocks(CFG& cfg, const std::unordered_set<BasicBlock*>& dead);

// The same after an edit that rewrote only `changed` blocks' jumps (to old successors or
// `newTargets`), without a whole-function rebuild or phi snapshot. `caps` must hold the
// phis of every block whose predecessors the edit changed, taken before it; they are
// realigned here, and so are the survivors that lose a predecessor to the clearing.
std::unordered_set<CFGBlock*> cfgPruneUnreachableAfterEdit(CFG& cfg, const std::vector<CFGBlock*>& changed,
                                                           const std::vector<CFGBlock*>& newTargets,
                                                           const std::vector<PhiArgsByPred>& caps);

// The same when the caller knows what the edit killed: `dead` are the blocks it left with
// no predecessor, and nothing else became unreachable. They are cleared, unlinked and given
// a RETURN (as cfgTerminateCleared does) without the whole-function reachability walk, so a
// pass making many local edits pays for each edit, not for the function each time. Throws
// if a `dead` block still has a predecessor.
void cfgClearDeadAfterEdit(CFG& cfg, const std::vector<CFGBlock*>& changed,
                           const std::vector<CFGBlock*>& newTargets,
                           const std::vector<PhiArgsByPred>& caps,
                           const std::vector<CFGBlock*>& dead);

// Give each block cfgPruneUnreachable emptied an explicit RETURN. BlockLayout bails
// the whole function on the first terminator-less block (measured -79% on sha1).
// Not a self-JMP: LoopAnalysis sees a self-loop and the innermost real loop loses
// its 32-byte header alignment (a residual -2.6% on sha1). Not erased: a reachable
// block's rebuilt predecessor list could dangle to the removed CFGBlock.
inline void cfgTerminateCleared(CFG& cfg, const std::unordered_set<CFGBlock*>& reach) {
    for (auto& blk : cfg.blocks) {
        if (!blk->irBlock || reach.count(blk.get())) continue;
        auto& ins = blk->irBlock->instructions;
        if (ins.empty()) ins.push_back(Instr::ret());
    }
}
