#pragma once

// ============================================================================
// SSA next-use-distance analysis.
// ============================================================================
//
// For each (program-point, vreg) pair, computes the distance to the next
// use of `vreg` along any forward path, in program-point units. `INF`
// (== UINT32_MAX / 2; half-max so additions can't overflow) means the
// value is never used again on any reachable forward path.
//
// This is the core primitive Belady's MIN spiller (belady_spill) needs:
// when we must evict, we evict the value with the LARGEST next-use
// distance. Hack thesis (ch.4) calls this `NextUse(p, v)`.
//
// Algorithm: backward dataflow on per-vreg distances.
//
//   nextUseAt[B][n] = nextUseOut[B]        (= ∞ for vregs not live in any successor;
//                                            distance 0 for phi-inputs from B)
//   nextUseAt[B][i] for i < n:
//     for each v ≠ instr[i] uses:  nextUseAt[B][i][v] = nextUseAt[B][i+1][v] + 1
//     for each v ∈ uses(instr[i]): nextUseAt[B][i][v] = 0
//     for v == def(instr[i]):      nextUseAt[B][i][v] = ∞   (born here)
//
//   nextUseIn[B] = nextUseAt[B][0]
//   nextUseOut[B] = per-vreg min over successors S of:
//     for v ∈ phi-inputs-from-B(S): 0
//     else:                          nextUseIn[S][v] + 1
//
// Phi handling matches `SsaLivenessAnalysis`: phi inputs are "used" at
// the predecessor's exit, so their distance is 0 at nextUseOut[B] for
// each predecessor B. The phi instruction itself does NOT create a
// use at the merge block's first program point — the phi-input
// register isn't live at the phi (basic block liveness gets this wrong).
//
// We use the same physreg/vreg union as the rest of the SSA pipeline
// (vregs ≥ 16). Physregs participate (e.g. RAX implicit-use at
// X86_RET) but the spiller only consumes distances for the virtuals
// it's deciding spill on.
//
// Storage: per-block `std::vector<std::vector<uint32_t>>`, indexed
// [block_id][idx*numVars + vreg]. (Flattened to a single 2-D-style
// vector to avoid per-instruction allocation overhead.)
//
// Tests cross-validate on hand-built CFGs (use, no-use, branch min,
// loop convergence).

#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>
#include <vector>
#include <limits>
#include <utility>


class NextUseDistanceAnalysis : public Analysis<void> {
public:
    // Sentinel: "never used again on any reachable forward path." Set to
    // half of UINT32_MAX so adding 1 (the per-step cost) can't overflow.
    static constexpr uint32_t INF = std::numeric_limits<uint32_t>::max() / 2;

    const char* name() const override { return "NextUseDistance"; }

    static std::vector<DependencyRunner> dependencies();

    void run(CFG& cfg, AnalysisManager& am) override;

    // Test/debug hook: force the dense whole-function build even when regional
    // liveness is available. The regional build is virtuals-only by design --
    // its sole consumer (BeladySpill) never queries physreg next-use, since you
    // can't spill a fixed physreg. The dense build additionally models physreg
    // implicit-uses (RAX live at X86_RET). A test validating THAT modeling sets
    // this so it exercises the build that owns the behavior.
    bool forceDense = false;

    size_t numVars() const { return numVars_; }

    // Distance from program point (block, idx) to next use of `vreg`.
    // `idx` ∈ [0, instrCount(block)]. Returns INF if vreg is dead at this
    // point or never used downstream.
    uint32_t nextUse(const CFGBlock* block, size_t idx, VReg vreg) const;

    // Convenience: distance at block entry.
    uint32_t nextUseIn(const CFGBlock* block, VReg vreg) const {
        return nextUse(block, 0, vreg);
    }

    // Convenience: distance at block exit. The last program point is the
    // instruction count, read from the block rather than divided back out of the
    // row array -- the row-free storage modes have no array to derive it from.
    uint32_t nextUseOut(const CFGBlock* block, VReg vreg) const {
        if (!block || !block->irBlock) return INF;
        return nextUse(block, block->irBlock->instructions.size(), vreg);
    }

private:
    // Which storage the last run() built. The four share one query entry point
    // (`nextUse`) and one validation oracle (buildDense under CFG_DEBUG); they
    // differ only in what is materialized.
    //
    //   Dense    -- rows of width numVars_ (no regional liveness available).
    //   Regional -- rows of width localNumVars.
    //   Sparse   -- rows holding only the FINITE (live) columns.
    //   Uselist  -- no rows at all: answered from per-vreg touch positions.
    //              THE DEFAULT (nud-storage).
    //
    // `nud-storage` selects among THREE families, not four: its `dense` names the
    // row-array family and the Dense/Regional split within it is not a choice --
    // it is whether regional liveness was available for this function. Dense is
    // still the build with no regional liveness to lean on, and still the CFG_DEBUG
    // oracle every other mode is checked against.
    //
    // WHY the last two exist: regional compression collapses the column space
    // to a REGION's universe, a huge win when regions are small (ast's
    // _read_node: 918 MB -> 6.7 MB, 137x) and nearly nothing when a function IS
    // one region (maxVReg 25,695, 13,622 points: 710.68 MB, only 2.0x better
    // than dense -- while the LIVE set at any point is ~25-30). The rows are
    // then almost entirely INF, and the backward step copies every column of
    // every row to add 1 to it: a cost proportional to W, which the live set
    // does not justify.
    enum class Mode { Dense, Regional, Sparse, Uselist };
    Mode mode_ = Mode::Dense;

    size_t numVars_ = 0;          // global maxVReg (the DENSE column space)

    // REGIONAL mode (production, when regional liveness is available): each
    // block's rows are width = its region's local universe (~100 vregs) rather
    // than the global maxVReg (~13.5k on ast's _read_node) -- collapsing the
    // dense O(P*maxVReg) array (918 MB on _read_node) to O(P*localVars). The
    // stored DISTANCES are identical to the dense build (a vreg absent from a
    // region's universe is dead there == INF); only the storage is compressed,
    // exactly like RegionalLivenessResult. Cross-region edges translate vreg
    // -> local id via lookupLocalId at block boundaries. regional_ == null =>
    // DENSE fallback (column = global vreg id, width = numVars_).
    const RegionalLivenessResult* regional_ = nullptr;

    // Per-block row width: region localNumVars (regional) or numVars_ (dense).
    std::vector<size_t> blockWidth_;

    // data_[B][idx*blockWidth_[B] + lid] = distance at (B, idx) for the column
    // `lid` (region-local id in regional mode, global vreg in dense mode).
    // Empty in Sparse/Uselist mode.
    std::vector<std::vector<uint32_t>> data_;

    // ---- Sparse / Uselist shared core --------------------------------------
    //
    // The observation both modes rest on: the dense recurrence is
    //   row[i] = row[i+1] + 1,  then uses(instr i) -> 0,  def(instr i) -> INF
    // so row[i][v] is decided ENTIRELY by the first instruction j >= i that
    // TOUCHES v -- uses it (distance j - i) or defines it (INF, since the value
    // is not born yet and INF propagates backward through the +1). If nothing in
    // [i, n) touches v, the answer falls through the block exit: out[v] + (n-i).
    // A def at the same instruction as a use wins, matching the dense build's
    // write order.
    //
    // So a sorted per-vreg list of touch positions answers any point in the
    // block, and no per-point array is required at all.
    struct BlockTouches {
        std::vector<uint32_t> lids;    // distinct local ids present, ascending
        std::vector<uint32_t> start;   // CSR over `lids`, size lids.size()+1
        std::vector<uint32_t> idx;     // instruction index, ascending within a lid
        std::vector<uint8_t>  isDef;   // parallel to idx: 1 = def (=> INF), 0 = use
    };
    std::vector<BlockTouches> touches_;

    // Block-boundary distances holding only FINITE entries, sorted by local id.
    // Absent == INF, which is what makes these O(live set) instead of O(W) and
    // is what stops the fixpoint being width-proportional.
    using BoundaryVec = std::vector<std::pair<uint32_t, uint32_t>>;  // (lid, dist)
    std::vector<BoundaryVec> inDist_;    // = row 0 of the dense build
    std::vector<BoundaryVec> outDist_;   // = row n (block exit)

    // Sparse mode only: CSR per block over the finite entries of each point.
    // Row `idx` is [spRowStart_[B][idx], spRowStart_[B][idx+1]) of spCol_[B] /
    // spDist_[B], with spCol_ ascending inside a row so a query binary-searches.
    std::vector<std::vector<uint32_t>> spRowStart_;   // size points+1
    std::vector<std::vector<uint32_t>> spCol_;
    std::vector<std::vector<uint32_t>> spDist_;

    // The dense whole-function build (width = numVars_). Used when no regional
    // liveness is available, and as the validation oracle under CFG_DEBUG.
    void buildDense(CFG& cfg);
    // The region-local-id-compressed build (width = per-region localNumVars).
    // Produces DISTANCES IDENTICAL to buildDense; only the storage differs.
    void buildRegional(CFG& cfg, const RegionalLivenessResult& regional);
    // The touch-list core. `materializeRows` = Sparse (build the live-only CSR
    // rows on top); false = Uselist (answer from the touch lists directly).
    void buildTouchCore(CFG& cfg, const RegionalLivenessResult& regional,
                        bool materializeRows);
    // buildTouchCore phase 1: per-block region, width and sorted touch lists.
    void buildTouchLists(CFG& cfg, const RegionalLivenessResult& regional,
                         std::vector<size_t>& blockRid, size_t& maxW);
    // buildTouchCore phase 2: the block transfer and the boundary fixpoint.
    void solveTouchBoundaries(CFG& cfg, const RegionalLivenessResult& regional,
                              const std::vector<size_t>& blockRid, size_t maxW);
    // buildTouchCore phase 3 (Sparse only): per-point rows of the finite columns.
    void buildSparseRows(CFG& cfg, const RegionalLivenessResult& regional,
                         const std::vector<size_t>& blockRid, size_t maxW);

    // Query paths for the two row-free/row-sparse modes. `n` is the block's
    // instruction count (its last program point).
    uint32_t nextUseUselist(size_t bid, size_t idx, size_t lid, size_t n) const;
    uint32_t nextUseSparse(size_t bid, size_t idx, size_t lid) const;

    // CFG_DEBUG validator, shared by every non-dense build: compares this
    // instance's distances against a fresh dense build at EVERY (block, point,
    // virtual vreg). The standing invariant is that the storage changes and the
    // distances do not, so each new representation inherits the same oracle
    // rather than growing its own (which is the divergence a second copy
    // invites).
    void crossCheckAgainstDense(CFG& cfg, const char* modeName);
};

