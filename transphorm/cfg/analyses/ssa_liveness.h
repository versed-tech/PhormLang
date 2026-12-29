#pragma once

// ============================================================================
// SSA-aware per-program-point liveness analysis.
// ============================================================================
//
// Computes which virtual registers are live at every program point in a CFG
// that has been put into SSA form by `SsaConstructor`. Differs from the
// non-SSA `LivenessAnalysis` in two ways:
//
//   1. PHI handling. Phi inputs are NOT live at the phi instruction; they
//      are live at the END of the corresponding predecessor block. So a
//      phi p in block S with input v from predecessor B contributes v to
//      liveOut[B], not to liveIn[S]. The phi's def is killed at the top
//      of S; without this, basic block liveness would conclude that all
//      phi inputs are simultaneously live at the merge — inflating
//      register pressure for free.
//
//   2. Per-program-point granularity. We don't just compute liveIn /
//      liveOut per block. We store, for every (block, instr-idx), the set
//      of vregs live IMMEDIATELY BEFORE that instruction. That's what the
//      Belady spiller and the chordal interference graph need: pressure
//      at each program point, not just at block boundaries.
//
// Storage: `std::vector<BitVector>` per block, indexed [0, numInstrs].
// Index `i` (i < numInstrs) gives liveBefore the i'th instruction. Index
// `numInstrs` gives liveOut[block] (i.e. liveBefore the implicit "next
// instruction" at block end). O(1) point query.
//
// We do NOT reuse `CFGBlock::liveIn/liveOut/gen/kill` — those belong to
// the non-SSA `LivenessAnalysis`, and overwriting them would silently
// corrupt downstream non-SSA users (DCE, drop-elaboration, the existing
// linear-scan allocator). Private storage on the result keeps the two
// paths cleanly separated.
//
// PHI lifecycle: phis exist in IR only between SSA construction and
// phi destruction. This analysis is meaningful only in that
// window. Running it on non-SSA IR is well-defined but pointless — the
// PHI-handling branches simply don't fire.
//
// Caching: the result is `std::shared_ptr<SsaLivenessResult>`, so
// `am.getResult<SsaLivenessAnalysis>(cfg)` returns the SAME populated
// instance every time within a pass run (until `am.invalidate()`). The
// per-pp tables are large; the analysis is expensive to recompute. If
// you find yourself instantiating `SsaLivenessAnalysis` directly,
// switch to `am.getResult<SsaLivenessAnalysis>(cfg)` instead.

#include <platphorm/grouped_lists.h>

#include <transphorm/ir_access.h>   // InstrAccess / VRegList (walkBlockLiveBefore)
#include <transphorm/op_registry.h>   // isCondJumpOp (the edge rule)

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>


// Forward declarations for the regional companion. Defined in regional_liveness.h ;
// included only by consumers that opt into the regional API to avoid
// dragging the region-map machinery into every liveness reader.
struct RegionalLivenessResult;
namespace ifrules { struct CopyValues; }

// A liveness point query past its block's rows: the analysis is STALE for that block
// (a pass grew it without invalidating Instrs). Names the function being compiled.
// Shared by SsaLiveness and RegionalLiveness; out of line to keep the queries lean.
[[noreturn]] void throwStaleLivenessQuery(const char* who, size_t blockId, size_t idx,
                                          size_t rows);


// A hash of what a block's instructions say to liveness, taken in its backward walk: each
// instruction's op, def and uses, whether it is part of a parallel-copy run and where the
// run ends, and a jump's target. Phi inputs count though they are not uses in the block
// (they seed the predecessors). Two walks of an unchanged block agree.
struct StreamSig {
    uint64_t value = 1469598103934665603ULL;   // FNV-1a offset basis
    void mix(uint64_t x);
    // `uses` as InstrAccess::getUses gives them; a phi's are read off it instead.
    void step(const Instruction& instr, VReg def, const VRegList& uses);
};

// The same hash over the block's leading phis alone: what its predecessors' rows depend on
// here (the edge rule adds a jump target's phi inputs).
uint64_t phiStreamSig(const std::vector<Instruction>& instrs);

// Computed per-program-point liveness data. Owned by the
// AnalysisManager cache; queries return references into its internal
// vectors, which stay valid as long as the result pointer is held.
struct SsaLivenessResult {
    // Number of vregs the bitvectors are sized for.
    size_t numVars = 0;

    // The function the rows describe: a row bit turns back into its register through it
    // (Function::regOf).
    const Function* fn = nullptr;

    // The copy roots the pressure walk seats values by (register_pressure.cpp), built at the
    // first walk over this liveness and kept with it: they describe the same IR, and no one
    // patches this result in place, so they are exactly as valid as it is. Built per walk,
    // a pass asking once per loop paid loops x function for them.
    mutable std::shared_ptr<const ifrules::CopyValues> seatValues;

    // Per-program-point live-before sets, FLATTENED into one contiguous word
    // buffer to avoid a BitVector allocation per program point (there are
    // O(instructions) of them — the dominant allocation in this analysis).
    // Row r occupies liveWords_[r*wordsPerRow_ .. +wordsPerRow_]. Block B's
    // rows are [rowBase_[B.id], rowBase_[B.id+1]); index i within B (i in
    // [0, instrCount]) is row rowBase_[B.id]+i, with i==instrCount the point
    // AFTER the last instruction. Unreachable blocks contribute zero rows
    // (rowBase_[id]==rowBase_[id+1]). Queries return a BitVectorView into
    // this buffer — O(1), no allocation.
    size_t wordsPerRow_ = 0;             // ceil(numVars / 64)
    std::vector<uint64_t> liveWords_;    // totalRows * wordsPerRow_
    std::vector<size_t> rowBase_;        // size nblocks+1, prefix sums

    // The block-level live-out set, the union over the successors: nblocks rows.
    // NOT row instrCount, which is a program point. The two differ exactly where the
    // edge rule applies (walkBlockLiveBefore): after the trailing jmp only its own
    // target's needs are live, while the block as a whole also feeds the Jcc targets.
    std::vector<uint64_t> liveOutWords_;

    // Per-block gen and kill, as SORTED lists (each register once): useBeforeDefList_
    // is "use before def" (gen, NOT counting phi inputs -- those are handled in the
    // merge step), defsList_ is "all defs + implicit clobbers" (kill). Lists, not
    // numVars-wide rows: one row per block is blocks x numVars to allocate and zero,
    // and the rows are almost empty.
    std::vector<VRegList> defsList_;
    std::vector<VRegList> useBeforeDefList_;

    // The inverse of defsList_: the blocks defining each vreg. A per-variable walk stamps
    // them (stampDefBlocks) and then asks "does B define v" in O(1).
    GroupedLists<uint32_t> defBlocks_;

    // Point membership by binary search over the sorted lists. For probes and
    // diagnostics; a per-variable walk uses stampDefBlocks instead.
    bool definesIn(size_t bid, VReg v) const;
    bool usesBeforeDefIn(size_t bid, VReg v) const;

    // Set stamp[b] = epoch for every block b that defines v.
    void stampDefBlocks(VReg v, std::vector<uint32_t>& stamp, uint32_t epoch) const;

    // Per-block hash of the (op, def, uses / phi-inputs) instruction sequence --
    // the EXACT determinant of intra-block liveness, computed for free during the
    // GenKill backward walk (which already visits every instruction's def+uses).
    // A rebuild whose streamSig[b] + edges + sizes match the previous build's is
    // unchanged at block b; drives incremental liveness change detection.
    // Backward-order accumulation is
    // fine -- only compared to itself across builds.
    // Rows written after the build (RegionalLivenessResult::writeRows) are checked
    // against it, and against phiSig_ for the blocks they lead to.
    std::vector<uint64_t> streamSig_;
    std::vector<uint64_t> phiSig_;   // phiStreamSig of each block

    // ---- Public query API ------------------------------------------

    // True if the flat liveWords_ buffer wasn't built (gate ON). Use to
    // gate consumers that read liveBefore/liveIn/liveOut before falling
    // back to the regional path.
    bool liveWordsEmpty() const { return liveWords_.empty(); }

    // Set of vregs live immediately BEFORE the instruction at (block, idx). idx ==
    // block->irBlock->instructions.size() is the point after the last instruction --
    // liveOut(block) except under the edge rule; ask liveOut for the block's set.
    // O(1); returns a non-owning view into the flat buffer.
    BitVectorView liveBefore(const CFGBlock* block, size_t idx) const {
        size_t row = rowBase_[block->id] + idx;
        // BOUNDS-CHECKED because the row table is sized from the instruction
        // counts AT ANALYSIS TIME, and `idx` comes from a caller walking the
        // CURRENT instruction list. A pass that grew a block and did not
        // invalidate this analysis therefore reads past its own rows -- silently,
        // since the next block's rows are valid memory, so the answer is another
        // block's liveness rather than a crash. Only the LAST block's overrun
        // leaves the buffer.
        //
        // Throws rather than clamping: a stale liveness answer is a wrong answer,
        // and the clamp would hide exactly the staleness that has to be fixed.
        if (row >= rowBase_[block->id + 1])
            throwStaleLivenessQuery("SsaLiveness::liveBefore", block->id, idx,
                                    rowBase_[block->id + 1] - rowBase_[block->id]);
        return BitVectorView(liveWords_.data() + row * wordsPerRow_, numVars);
    }

    // Convenience: liveIn[block] (== liveBefore at idx 0).
    BitVectorView liveIn(const CFGBlock* block) const {
        return liveBefore(block, 0);
    }

    // The block's live-out set: everything any successor needs from it.
    BitVectorView liveOut(const CFGBlock* block) const {
        return BitVectorView(liveOutWords_.data() + block->id * wordsPerRow_, numVars);
    }

    // O(1) point query: is `vreg` live just before (block, idx)?
    bool isLive(const CFGBlock* block, size_t idx, VReg vreg) const {
        if (vreg == NO_REG) return false;
        size_t v = vreg.num();
        if (v >= numVars) return false;
        return liveBefore(block, idx).test(v);
    }

    // For block S with predecessor B, the bitvector of phi-inputs from B
    // (i.e. for each phi p in S, the vreg p.input(B) corresponding to B).
    // Returned by value because the predecessor index has to be looked
    // up from S's predecessor list — we don't index by raw pointer.
    BitVector phiInputsFromPred(const CFGBlock* succ,
                                const CFGBlock* pred) const;

    // Per-region compressed companion to the flat buffer above. Built
    // LAZILY when a consumer first calls `ensureRegional()` and
    // PHORM_REGIONAL_ALLOC=1 is set ; nullptr otherwise.
    //
    // Lazy build matters : an eager build at runAnalysis() time costs
    // ~1200 ms on ast cold compile (the V-wide setup per region
    // dominates), and only SOME functions' consumers ask for it.
    //
    // Stored as a shared_ptr to avoid pulling RegionalLivenessResult's
    // header into ssa_liveness.h's translation units. Consumers that
    // want the regional API include regional_liveness.h directly.
    mutable std::shared_ptr<RegionalLivenessResult> regional_;

    // True iff regional storage was built for this liveness result.
    bool hasRegional() const { return regional_ != nullptr; }

    // Lazy build hook : the first consumer that wants the regional
    // representation calls this. Subsequent calls return the cached
    // result. Implementation in regional_liveness.cpp to keep the
    // RegionMap / RegionalLivenessResult includes out of this header.
    const RegionalLivenessResult* ensureRegional(
        CFG& cfg, class AnalysisManager& am) const;

    // The regional representation when the regional allocator is on (ensureRegional), else
    // null -- the flat result then answers every query. What a consumer passes as its
    // `regional` argument.
    const RegionalLivenessResult* regionalIfEnabled(CFG& cfg, class AnalysisManager& am) const;
};

class SsaLivenessAnalysis
    : public Analysis<std::shared_ptr<SsaLivenessResult>> {
public:
    // Live ranges depend on def/use sets AND on CFG edges (liveOut flows across
    // edges) → rebuilt on instruction OR structure changes, preserved on a
    // value-only change.
    static constexpr uint32_t kAffectedBy = ChangeKind::Cfg | ChangeKind::Instrs;
    const char* name() const override { return "SsaLiveness"; }

    // Depends on reachability (we skip unreachable blocks).
    static std::vector<DependencyRunner> dependencies();

    std::shared_ptr<SsaLivenessResult> runAnalysis(
        CFG& cfg, AnalysisManager& am) override;
};


// Step `live` BACKWARD across one non-PHI instruction: it then holds the vregs live
// immediately before `instr`. The single rule SSA liveness uses (defined in
// ssa_liveness.cpp); see walkBlockLiveBefore.
void ssaStepBackwardNonPhi(BitVector& live, const Instruction& instr, size_t numVars);

// The first copy of the FLAG_PARALLEL_COPY run whose LAST copy is `last`. FLAG_PM_LAST ends
// an emission site's group: the copy before it belongs to another run. A run is one step to
// every backward walk: it reads all its sources before it writes, and a phi lowered on a loop
// edge can read what another one of the same run writes.
size_t parallelCopyRunStart(const std::vector<Instruction>& instrs, size_t last);

// THE EDGE RULE of the per-block walk. Code may sit between a conditional jump and the
// trailing `jmp` to run on the fall-through edge alone (drop elaboration's region-exit
// drops, CssaIsolate's copies for that edge). A value only the Jcc's target needs is
// dead there, and a walk seeded with the whole live-out set would keep it alive across
// that code: pressure the spiller never planned for, which the colourer then cannot place
// (an SSA-rotated latch, `je exit` with the back edge's copies after it). So the walk
// crosses the trailing jmp into its target's needs alone and adds each Jcc target's
// needs back as it crosses that Jcc. The live-out row and every row at or before the
// first Jcc are unchanged.
//
// The index of the trailing jmp when the rule applies, else SIZE_MAX.
bool livenessEdgeRuleEnabled();
inline size_t edgeSplitTailJmp(const std::vector<Instruction>& instrs) {
    if (!livenessEdgeRuleEnabled()) return SIZE_MAX;
    if (instrs.empty() || instrs.back().op != Op::X86_JMP) return SIZE_MAX;
    for (size_t i = 0; i + 1 < instrs.size(); ++i)
        if (isCondJumpOp(instrs[i].op)) return instrs.size() - 1;
    return SIZE_MAX;
}

// Where control leaves `instrs` for `target`: under the edge rule, the conditional jump
// that takes that edge, so nothing after it runs on the way; otherwise instrs.size(),
// the whole block. The edge rule for a FORWARD flow (what a block hands a successor),
// as walkBlockLiveBefore is for liveness.
inline size_t edgeLeaveIndex(const std::vector<Instruction>& instrs, const BasicBlock* target) {
    if (edgeSplitTailJmp(instrs) == SIZE_MAX) return instrs.size();
    for (size_t i = 0; i < instrs.size(); ++i)
        if (isCondJumpOp(instrs[i].op) && instrs[i].targetBlock() == target) return i;
    return instrs.size();
}

// `f(v)` for each input `succ`'s phis take on the edge from `pred` (its first position
// among succ's predecessors, as liveness seeds it).
template <typename F>
void forEachPhiInputFrom(const CFGBlock* succ, const CFGBlock* pred, F&& f) {
    if (!succ || !pred || !succ->irBlock) return;
    size_t predIdx = succ->predecessors.size();
    for (size_t pi = 0; pi < succ->predecessors.size(); ++pi)
        if (succ->predecessors[pi] == pred) { predIdx = pi; break; }
    if (predIdx == succ->predecessors.size()) return;
    for (const Instruction& instr : succ->irBlock->instructions) {
        if (instr.op != OpRegistry::PHI) break;   // phis lead the block
        if (predIdx < instr.callArgs.size() && instr.callArgs[predIdx] != NO_REG)
            f(instr.callArgs[predIdx]);
    }
}

// THE per-block backward walk of SSA liveness: starting from the block's live-out set,
// call `visit(i, liveBefore_i)` for every point i from n (live-out) down to 0 (live-in).
// A FLAG_PARALLEL_COPY run is ONE atomic transition (kill all dsts, then add all srcs)
// stamped at every position inside it, a PHI kills only its def (its inputs are live
// out of the predecessors), and anything else steps through ssaStepBackwardNonPhi.
// `edgeNeeds(target, into)` ORs into `into` what leaving for the jump target `target`
// needs live (its live-in plus its phi inputs from this block) for the edge rule above,
// or returns false when the caller cannot say -- the walk then keeps the whole live-out
// set through the tail, which is safe and only over-counts.
// SsaLivenessAnalysis builds its rows with it, and so does any consumer that needs the
// same per-point answer for a block without the whole-function analysis (if-conversion's
// local pressure gate) -- one walk, so the two cannot disagree.
template <typename EdgeNeeds, typename Visit>
void walkBlockLiveBefore(const std::vector<Instruction>& instrs, BitVector cur,
                         size_t numVars, EdgeNeeds&& edgeNeeds, Visit&& visit) {
    const size_t n = instrs.size();
    // Under the edge rule the point after the trailing jmp holds its target's needs
    // alone; the jmp reads nothing, so the row before it is the same set.
    size_t tailJmp = edgeSplitTailJmp(instrs);
    if (tailJmp != SIZE_MAX) {
        BitVector fall(numVars);
        if (edgeNeeds(instrs[tailJmp].targetBlock(), fall)) cur = fall;
        else tailJmp = SIZE_MAX;   // the caller cannot say: no refinement here
    }
    visit(n, static_cast<const BitVector&>(cur));
    VRegList uses;
    for (size_t i = n; i-- > 0; ) {
        const Instruction& instr = instrs[i];
        if (i == tailJmp) {
            visit(i, static_cast<const BitVector&>(cur));
            continue;
        }
        if (instr.hasFlag(FLAG_PARALLEL_COPY)) {
            const size_t s = parallelCopyRunStart(instrs, i);
            for (size_t j = s; j <= i; ++j) {
                VReg d = InstrAccess::getDef(instrs[j]);
                if (d != NO_REG && d.num() < numVars) cur.clear(d.num());
            }
            for (size_t j = s; j <= i; ++j) {
                uses.clear();
                InstrAccess::getUses(instrs[j], uses);
                for (VReg u : uses)
                    if (u != NO_REG && u.num() < numVars) cur.set(u.num());
            }
            for (size_t j = i + 1; j-- > s; ) visit(j, static_cast<const BitVector&>(cur));
            i = s;   // the loop decrements past the run
            continue;
        }
        if (instr.op == OpRegistry::PHI) {
            VReg def = InstrAccess::getDef(instr);
            if (def != NO_REG && def.num() < numVars) cur.clear(def.num());
        } else {
            ssaStepBackwardNonPhi(cur, instr, numVars);
            if (tailJmp != SIZE_MAX && isCondJumpOp(instr.op)) {
                BitVector taken(numVars);
                if (!edgeNeeds(instr.targetBlock(), taken))
                    throw std::logic_error("walkBlockLiveBefore: edge needs for the trailing jmp "
                                           "but not for a conditional jump of the same block");
                cur |= taken;
            }
        }
        visit(i, static_cast<const BitVector&>(cur));
    }
}

// Gate : PHORM_REGIONAL_ALLOC enables per-region compressed liveness
// storage as a companion to the flat buffer (default ON).
// Cached static at first call ; one env-var read per process.
bool regionalAllocEnabled();

