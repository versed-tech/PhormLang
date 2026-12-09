#pragma once

// ============================================================================
// RegionMap -- structural CFG region partitioning for regional regalloc
// ============================================================================
//
// Partitions a function's CFG into REGIONS, each rooted at a dominator-tree
// fan-out point. A "region root" is :
//   - the function's entry block, or
//   - a block whose immediate dominator has multiple dom-tree children.
//
// The intuition : at a fan-out point (e.g. just before a switch's dispatch
// or an if-then-else split), each child subtree of the dom-tree is a region.
// Vregs defined inside one subtree are guaranteed dead in the other subtrees
// by dominance -- the regional allocator can therefore process each region
// against its own much smaller local-V universe, instead of carrying a bit
// for every function-global vreg at every program point.
//
// The data structure :
//   - `blockRegion[blockId]`   : the region id of each block (= index of its
//                                region root in `regionRoots`).
//   - `regionRoots`            : per-region root block, indexed by region id.
//   - `regionPPs[regionId]`    : total program points in the region (sum of
//                                instruction-count + 1 over the region's
//                                blocks).
//   - `vregRegion[vreg]`       : per-vreg region id. Set to the region
//                                containing the vreg's "region root" (the
//                                nearest common dominator of its def block
//                                and all use blocks).
//
// The probe in `vreg_audit.cpp` already computes the per-vreg NCA ;
// `RegionMap` reuses the same algorithm and assigns the resulting block to
// a region. The probe's `regional_bitvec_work` upper bound becomes the
// RegionMap-derived `Σ_v regionPPs[vregRegion[v]]`.
//
// Build cost is O(B + V × log B) :
//   - O(B) for the per-block region assignment via dom-tree walk.
//   - O(V × log B) for the per-vreg NCA cumulation (assuming a balanced
//     dom-tree ; worst case O(V × B)).
//
// Under CFG_DEBUG=1 vreg_audit also builds it to compare against the probe.

#include <transphorm/ir_instruction.h>

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>
#include <memory>
#include <vector>


class RegionMap {
public:
    // Build the region map for `cfg`. Requires DominanceAnalysis to have
    // populated `b->idom` / `b->domChildren` -- the
    // build pulls AM through the AnalysisManager.
    // `computeVRegUniverses` controls the AUDIT-ONLY back half : per-region
    // program-point counts, the per-vreg NCA def/use walk, regionVRegs, and
    // the cost-model totals. The production native regional build
    // (RegionMapAnalysis / ensureRegional) reads ONLY numRegions()/regionOf()
    // and passes false -- skipping the def/use NCA walk, which would dominate
    // regional compile cost. vreg_audit and the flat-derived
    // buildRegionalLiveness pass true (they read regionVRegs / cost model).
    static RegionMap build(CFG& cfg, AnalysisManager& am,
                           bool computeVRegUniverses);

    // Number of regions in the function.
    size_t numRegions() const { return regionRoots_.size(); }

    // The region root block for a region id.
    CFGBlock* regionRoot(size_t regionId) const {
        return regionRoots_[regionId];
    }

    // Region id (= index into `regionRoots_`) for the given block, or SIZE_MAX for
    // a block this map does not know about.
    //
    // BOUNDS-CHECKED because this map is deliberately CACHED ACROSS liveness
    // rebuilds -- ensureRegional fetches the AnalysisManager copy so it is built
    // once per CFG shape rather than per rebuild. A pass that ADDS BLOCKS
    // therefore leaves ids past the end of blockRegion_, which a raw index would
    // read off the heap.
    //
    // SIZE_MAX rather than a throw, because "not in a region" is a state this
    // structure already represents and every consumer already handles --
    // setupRegionLayout skips such a block (`rid >= numRegions`), it then carries
    // rowBaseByBlock == SIZE_MAX, and isVRegLiveAt returns false for it. The
    // conservative answer for an unknown block is exactly right: a block the map
    // never saw cannot be the one whose regional liveness is being asked about.
    size_t regionOf(const CFGBlock* block) const {
        if (!block || static_cast<size_t>(block->id) >= blockRegion_.size())
            return SIZE_MAX;
        return blockRegion_[block->id];
    }

    // Total program points in a region (sum of (numInstrs+1) over its
    // blocks).
    size_t regionPPs(size_t regionId) const {
        return regionPPs_[regionId];
    }

    // Region id for a vreg. nullptr-region if the vreg has no recorded
    // def or use (e.g. dead defs ; the probe's "no defSite" case).
    // Returns SIZE_MAX in that case.
    size_t regionOfVReg(VReg v) const {
        size_t vi = v.num();
        if (vi >= vregRegion_.size()) return SIZE_MAX;
        return vregRegion_[vi];
    }

    // Diagnostic : sum over vregs of bitvec-PP cost under the
    // structural-regional allocation model :
    //   local-to-region vregs contribute regionPPs(their region)
    //   global vregs (live across region boundaries) contribute numPPs
    // This is the IRA-style cost upper bound : how much per-PP bitvec
    // width work would remain after region partitioning. Compare to the
    // probe's `regional_bitvec_work` (= Σ_v |dom-subtree(NCA(v))|) which
    // is the OPTIMAL upper bound assuming arbitrarily fine region
    // boundaries. A close match means the structural partition is
    // capturing most of the available locality.
    size_t totalRegionalBitvecWork() const { return totalRegionalWork_; }

    // How many vregs ended up "global" -- their live extent spans
    // multiple regions, so they need a bit at every PP. The fraction
    // global/total is the key cost driver : a region partition where
    // most vregs are global doesn't save much.
    size_t numGlobalVRegs() const { return numGlobalVRegs_; }

    // Sum of all PPs in the function.
    size_t numProgramPoints() const { return numPPs_; }

    // Per-region local universe : list of VRegs that need a bit in
    // region R's per-PP bitvector. A vreg is in R's universe iff its
    // NCA dominates SOME block in R (i.e. its dom-subtree intersects
    // R). Used by the per-region SsaLivenessResult storage to
    // assign local ids 0..|regionVRegs(R)|-1 and compress each row's
    // bitvec width from numVars to localNumVars.
    const std::vector<VReg>& regionVRegs(size_t regionId) const {
        return regionVRegs_[regionId];
    }

    // Total compressed-storage cost = Σ_R regionPPs(R) * |regionVRegs(R)|.
    // Equals totalRegionalBitvecWork() ; provided as a separate accessor
    // so consumers don't have to rederive.
    size_t totalCompressedRows() const { return totalCompressedRows_; }

    // Diagnostic : the NCA block recorded for a vreg during build. nullptr
    // if the vreg has no def or use that the IR walk saw. Used by the
    // regional-vs-flat validation to debug "regional=no-slot" cases : if
    // ncaOf(v) is nullptr or its dom-subtree doesn't include a particular
    // block, the IR walk missed a def or use of v.
    CFGBlock* ncaOf(VReg v) const {
        size_t vi = v.num();
        if (vi >= ncaPerVReg_.size()) return nullptr;
        return ncaPerVReg_[vi];
    }

private:
    // The phases of build(), in order.
    static void findRegionRoots(RegionMap& m, CFG& cfg, AnalysisManager& am);
    static void assignBlockRegions(RegionMap& m, CFG& cfg, size_t numBlocks);
    static void countRegionPPs(RegionMap& m, CFG& cfg);
    static std::vector<CFGBlock*> computeVRegNCAs(RegionMap& m, CFG& cfg);
    static void accumulateRegionalCost(RegionMap& m, const CFG& cfg,
                                       const std::vector<CFGBlock*>& ncaAccum);

    std::vector<CFGBlock*>      regionRoots_;
    std::vector<size_t>         blockRegion_;     // size = numBlocks
    std::vector<size_t>         regionPPs_;       // size = numRegions
    std::vector<size_t>         vregRegion_;      // size = numVars ; SIZE_MAX = global / no-def
    std::vector<std::vector<VReg>> regionVRegs_;  // per-region vreg list
    std::vector<CFGBlock*>      ncaPerVReg_;      // size = numVars ; diagnostic
    size_t                      numPPs_ = 0;
    size_t                      totalRegionalWork_ = 0;
    size_t                      totalCompressedRows_ = 0;
    size_t                      numGlobalVRegs_ = 0;
};

// AnalysisManager wrapper so RegionMap is CACHED and rebuilt only on CFG
// structural change. RegionMap is purely structural for its production
// consumer (ensureRegional's native build reads only blockRegion / region
// roots / IPDoms), so kAffectedBy = Cfg : it survives the Instrs-only
// liveness invalidations, which would otherwise force a fresh RegionMap::build
// on every per-function liveness rebuild (hundreds per function, the dominant
// regional compile-time cost). The flat-derived audit path (vreg_audit) still builds its
// own RegionMap directly and is unaffected.
class RegionMapAnalysis : public Analysis<std::shared_ptr<RegionMap>> {
public:
    static constexpr uint32_t kAffectedBy = ChangeKind::Cfg;
    const char* name() const override { return "RegionMap"; }
    static std::vector<DependencyRunner> dependencies();
    std::shared_ptr<RegionMap> runAnalysis(CFG& cfg, AnalysisManager& am) override;
};
