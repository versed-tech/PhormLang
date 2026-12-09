#pragma once

// BLOCK LIVE-OUT SETS KEPT EXACT ACROSS LOCAL EDITS, without rebuilding whole-function
// SSA liveness after each one.
//
// For a pass that edits a few blocks and then asks a pressure question elsewhere,
// dropping the analysis and rebuilding it is correct and QUADRATIC: edits x function
// (500 if-converted diamonds cost 4.2 s of a 4.5 s backend that way).
//
// When an edit changes liveness only inside a known set of blocks, and what is live into
// that set from outside and out of it to the rest is unchanged, the rows outside are
// still the analysis's and the rows inside follow from them. So:
//
//   * A ROW IS READ FROM THE ANALYSIS AT ITS FIRST USE (liveOutOf), not built for every
//     block: a sweep reads only the blocks it asks about, and building all of them is
//     blocks x values bits.
//   * The editing pass either writes the rows it knows (setLiveOut) or hands the changed
//     blocks to recomputeRegion, which solves them from the unchanged boundary and THROWS
//     if the boundary moved (the edit broke the premise, which is a compiler bug).
//   * Rows widen (widen) when an edit mints values past the analysis's universe.
//
// Block ids must stay put while rows are kept: no block added or removed, no edge
// changed. The analysis result is held here so it outlives the AnalysisManager's cache.

#include <transphorm/cfg/analyses/ssa_liveness.h>   // walkBlockLiveBefore
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg.h>

#include <cstddef>
#include <memory>
#include <vector>

struct RegionalLivenessResult;
class AnalysisManager;
namespace ifrules { struct CopyValues; }

struct KeptLiveness {
    std::shared_ptr<SsaLivenessResult> live;
    const RegionalLivenessResult* regional = nullptr;
    size_t numVars = 0;
    mutable std::vector<BitVector> liveOut;   // by block id; valid where rowReady
    mutable std::vector<char> rowReady;
    // Blocks whose row an edit wrote (setLiveOut, recomputeRegion). For a pass that writes
    // or re-solves EVERY block it edits before asking about it -- LICM's and LSR's gates --
    // every other block is as the analysis built it, so its per-point rows (compressed,
    // unlike a kept row: a kept row is numVars bits at every point) still answer for it.
    // computePressureKept relies on that; if-conversion edits its merge without writing
    // its row and so only walks kept rows (forEachPoint).
    std::vector<char> solved;
    // The pressure walk's copy roots for the CURRENT IR, built at the first walk after the
    // last edit this kept liveness was told of (recomputeRegion, widen, build drop them):
    // the IR moves under kept rows, so the analysis's own cached roots would go stale.
    mutable std::shared_ptr<const ifrules::CopyValues> seatValues;

    // No edit has written B's row since the analysis was built.
    bool analysisRowsHold(const CFGBlock& B) const { return B.id < solved.size() && !solved[B.id]; }

    // Takes the analysis (from the cache, or built now) and sizes the rows; false when
    // there is no liveness for this function.
    bool build(CFG& cfg, AnalysisManager& am);

    // B's live-out row: from the analysis at first use, or as an edit last wrote it.
    const BitVector& liveOutOf(const CFGBlock& B) const;
    // An edit's write of B's row.
    void setLiveOut(const CFGBlock& B, const BitVector& row);
    // B's live-in: its row walked back over its CURRENT instructions.
    BitVector liveInOf(const CFGBlock& B) const;
    // What leaving B for `target` needs live, for the edge rule (walkBlockLiveBefore):
    // the target's live-in plus its phi inputs from B.
    bool edgeNeeds(const CFG& cfg, const CFGBlock* B, const BasicBlock* target,
                   BitVector& into) const;

    // Widen every row to `vars` values: an edit minted values the analysis never saw.
    void widen(size_t vars);

    // An edit added a read of `v` at or below `entry`, where `v` is defined above `entry` and
    // was not live into it: `v` becomes live out of every block on the paths from where it
    // was already live down to `entry`, and of no other. Exact because a use added only
    // grows liveness; a use REMOVED is not answered here (what else keeps the value live
    // needs the solve). `entry`'s own row and the rows below it are the caller's to
    // re-solve (recomputeRegion), which then finds the boundary it expects.
    void extendLiveInto(const CFGBlock& entry, VReg v);

    // An edit removed a read of `v` at or below `entry`: the blocks above `entry` that have
    // `v` live out, walked up from `entry`'s predecessors, appended to `into`. Those are
    // every block whose row can change (a block that keeps `v` live for another read is
    // among them, and keeps it when they are re-solved), so handing them to recomputeRegion
    // with the edited blocks is exact. False, with `into` as it was, when there are more
    // than `cap`: past that a rebuild of the function's liveness is the cheaper answer.
    bool liveAbove(const CFGBlock& entry, VReg v, size_t cap, std::vector<CFGBlock*>& into) const;

    // Re-solve the live-out rows of `region` -- the blocks an edit changed -- from the
    // rows around it, by the analysis's own merge rule (each successor's live-in plus
    // the phi inputs it takes from the block). Throws when a block outside the region
    // would now need a different live-out: the edit changed liveness outside the blocks
    // it named.
    void recomputeRegion(const CFG& cfg, const std::vector<CFGBlock*>& region);

    // Visit every point of B, from its live-out (n) back to its live-in (0), with the
    // set live just before it -- the analysis's per-point rows, from the kept row.
    // Pressure over kept rows is computePressureKept (register_pressure.h).
    template <typename Visit>
    void forEachPoint(const CFG& cfg, const CFGBlock& B, Visit&& visit) const {
        walkBlockLiveBefore(B.irBlock->instructions, liveOutOf(B), numVars,
                            [&](const BasicBlock* target, BitVector& into) {
                                return edgeNeeds(cfg, &B, target, into); },
                            visit);
    }
};
