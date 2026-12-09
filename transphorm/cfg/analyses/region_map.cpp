#include <transphorm/cfg/analyses/region_map.h>

#include <inphorm/x64_regs.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/post_dominance.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/bitvector.h>

#include <cassert>
#include <unordered_set>


namespace {

// Immediate post-dominators, from the ONE analysis that computes them.
//
// `PostDominanceAnalysis` already runs Cooper-Harvey-Kennedy on the reverse CFG into
// `CFGBlock::postIdom`, with the same nullptr-for-the-virtual-sink convention this
// wants, and it is an AnalysisManager analysis keyed on ChangeKind::Cfg -- so it is
// cached across consumers and survives instruction-only mutations. RegionMap needs
// exactly one thing from it (the immediate post-dominator of each branch block), so
// it asks rather than recomputing: a second copy of the fixpoint is easy to get
// subtly wrong (fed in the wrong order, it needs one sweep per level instead of ~2
// overall -- O(N^2) on a chain of N diamonds).
std::vector<CFGBlock*> computeIPDoms(CFG& cfg, AnalysisManager& am) {
    CFG_PASS_TIME("Regional::RegionMap::IPDom");
    am.getResult<PostDominanceAnalysis>(cfg);
    std::vector<CFGBlock*> ipdom(cfg.blocks.size(), nullptr);
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        // An exit keeps nullptr from the fill above: its post-dominator IS the sink.
        ipdom[blk->id] = blk->successors.empty() ? nullptr : blk->postIdom;
    }
    return ipdom;
}


} // namespace


std::vector<DependencyRunner> RegionMapAnalysis::dependencies() {
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis),
             CFG2_ANALYSIS_DEP(DominanceAnalysis),
             CFG2_ANALYSIS_DEP(PostDominanceAnalysis) };
}

std::shared_ptr<RegionMap> RegionMapAnalysis::runAnalysis(
        CFG& cfg, AnalysisManager& am) {
    // Native regional build needs only the structural region map (no
    // regionVRegs / NCA) -> pass false to skip the audit-only back half.
    return std::make_shared<RegionMap>(RegionMap::build(cfg, am, false));
}

RegionMap RegionMap::build(CFG& cfg, AnalysisManager& am,
                           bool computeVRegUniverses) {
    CFG_PASS_TIME("Regional::RegionMapBuild");
    RegionMap m;

    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);

    size_t numBlocks = cfg.blocks.size();
    m.blockRegion_.assign(numBlocks, SIZE_MAX);

    findRegionRoots(m, cfg, am);
    assignBlockRegions(m, cfg, numBlocks);

    // ----- AUDIT-ONLY back half (gated) ---------------------------------
    // regionPPs + the per-vreg NCA/regionVRegs def-use walk + cost model are
    // used only by vreg_audit and the flat-derived buildRegionalLiveness. The
    // native regional build reads only numRegions()/regionOf() (set above), so
    // production skips this whole block -- it would be the dominant regional
    // compile cost (the O(V x uses) NCA walk, rebuilt for every RegionMap::build).
    if (computeVRegUniverses) {
        countRegionPPs(m, cfg);
        std::vector<CFGBlock*> ncaAccum = computeVRegNCAs(m, cfg);
        accumulateRegionalCost(m, cfg, ncaAccum);
    }

    return m;
}

// Step (1): region roots by SESE detection.
void RegionMap::findRegionRoots(RegionMap& m, CFG& cfg, AnalysisManager& am) {
    // (1) Identify region roots via SESE detection.
    //
    //     The Johnson-Pearson-Pingali / Bilardi-Pingali insight :
    //     a CFG region (entry=R, exit=X) is single-entry-single-exit
    //     iff R dominates X and X post-dominates R. For a branching
    //     block IB with successors S1, S2, ..., Sn, each (Si, IPD(IB))
    //     pair is a SESE region UNLESS Si == IPD(IB) (which means the
    //     successor IS the merge / post-dom and contributes nothing).
    //
    //     Concrete rule : B is a region root iff
    //       (a) B is the function entry, OR
    //       (b) B is a CFG successor of some block IB with 2+
    //           successors, AND B != IPD(IB).
    //
    //     Per-structure outcomes :
    //       switch(N)        : N+1 sub-regions (N cases + default if
    //                          default != IPD ; usually it isn't).
    //       if-then-else     : 2 sub-regions when neither arm == join,
    //                          1 if one arm is a single block that goes
    //                          directly to join (then arm == IPD, only
    //                          the other arm is a region root).
    //       if (x) { ... }   : 1 sub-region (then arm). Else == IPD (
    //                          the if's join point) so it's filtered.
    //       if-cascade       : 1 region per return-arm + 1 per next-
    //                          test-arm. Each cascade Jcc's IPD is the
    //                          function's ultimate exit, so neither arm
    //                          equals IPD -- both are region roots.
    //       while loop       : 1 sub-region (body) ; exit == loop
    //                          post-dom (often IPD of header).
    //       drop check       : 0 sub-regions ; the drop-body's post-dom
    //                          IS the merge so it's filtered.
    //       tagged-union dtor: N sub-regions (per case). Matches switch.
    //
    //     Loop back-edges :
    //       A loop header B with a back-edge from latch L has L as a
    //       predecessor. B's successors are body + exit. IPD(B) is
    //       usually the loop exit. The body != IPD so body is a region
    //       root. The exit IS IPD so it's filtered. Correct.
    auto ipdom = computeIPDoms(cfg, am);
    std::unordered_set<CFGBlock*> seen;
    if (cfg.entry) {
        m.regionRoots_.push_back(cfg.entry);
        seen.insert(cfg.entry);
    }
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable) continue;
        CFGBlock* IB = blkPtr.get();
        if (IB->successors.size() < 2) continue;
        CFGBlock* ipd = ipdom[IB->id];
        for (CFGBlock* S : IB->successors) {
            if (!S || !S->reachable) continue;
            if (S == ipd) continue;
            if (seen.insert(S).second) {
                m.regionRoots_.push_back(S);
            }
        }
    }
}

// Step (2): every block gets the region of its nearest dom-tree root ancestor.
void RegionMap::assignBlockRegions(RegionMap& m, CFG& cfg, size_t numBlocks) {
    // (2) Assign every block to the region of its nearest dom-tree
    //     ancestor that's a region root. We compute this via dom-tree
    //     traversal in pre-order : a block inherits the region of its
    //     parent unless it's itself a root.
    //
    //     Pre-order over the dom tree is "depth-first from entry,
    //     following idom edges down". Implemented iteratively : walk
    //     a stack of (block, parent_region).
    std::vector<size_t> rootIdByBlock(numBlocks, SIZE_MAX);
    for (size_t r = 0; r < m.regionRoots_.size(); ++r) {
        rootIdByBlock[m.regionRoots_[r]->id] = r;
    }

    if (cfg.entry) {
        std::vector<std::pair<CFGBlock*, size_t>> stack;
        stack.push_back({cfg.entry, 0});       // entry is region 0
        while (!stack.empty()) {
            auto [B, parentRegion] = stack.back();
            stack.pop_back();
            size_t myRegion;
            if (rootIdByBlock[B->id] != SIZE_MAX) {
                myRegion = rootIdByBlock[B->id];
            } else {
                myRegion = parentRegion;
            }
            m.blockRegion_[B->id] = myRegion;
            for (CFGBlock* child : B->domChildren) {
                stack.push_back({child, myRegion});
            }
        }
    }
}

// Step (3): per-region program-point counts (audit-only).
void RegionMap::countRegionPPs(RegionMap& m, CFG& cfg) {
    // (3) Per-region program-point counts. Iterate every reachable
    //     block once, accumulating its `numInstrs + 1` into the
    //     region it belongs to. The `+ 1` is the block-exit PP (=
    //     liveOut) ; this matches how `SsaLivenessResult` indexes
    //     and how the vreg_audit probe's denominator is computed.
    m.regionPPs_.assign(m.regionRoots_.size(), 0);
    m.numPPs_ = 0;
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        size_t bpp = blkPtr->irBlock->instructions.size() + 1;
        m.numPPs_ += bpp;
        size_t regionId = m.blockRegion_[blkPtr->id];
        if (regionId != SIZE_MAX) m.regionPPs_[regionId] += bpp;
    }
}

// Fold block B into a vreg's NCA accumulator (nullptr = nothing seen yet).
void mergeNcaBlock(CFG& cfg, CFGBlock*& prev, CFGBlock* B) {
    if (!prev) {
        prev = B;
    } else if (prev != B) {
        prev = DominanceAnalysis::nearestCommonDominator(cfg, prev, B);
    }
}

// Step (4): per-vreg NCA of its def and use blocks (audit-only). Sizes
// vregRegion_ and returns the NCA accumulator, indexed by vreg.
std::vector<CFGBlock*> RegionMap::computeVRegNCAs(RegionMap& m, CFG& cfg) {
    Function* fn = cfg.function;
    // (4) Per-vreg region assignment. For each vreg, find the NCA of
    //     its def block and all its use blocks (the same algorithm
    //     vreg_audit's probe uses). The vreg belongs to the region
    //     containing that NCA block.
    //
    //     This is the "structural" variant : the NCA dictates which
    //     dom-tree subtree the vreg's live range falls in, and the
    //     subtree's region root is the region (not the NCA itself).
    // numVars covers every possibly-live virtual : the frame's max
    // value id (instruction defs), plus every parameter vreg, plus the
    // hidden-return-ptr if any. Tiny leaf functions can have
    // frameMaxValueId = 0 yet still receive parameters at vregs 16/17 ;
    // without this max, ncaAccum is too short, the param-seed loop
    // below skips them, and regional storage misses parameters at the
    // entry's PPs.
    size_t numVars = fn ? fn->vregTableSize() : 0;
    if (fn) {
        for (VReg pv : fn->paramVirtRegs) {
            if (!x64::isVirtualReg(pv)) continue;
            size_t pi = pv.num();
            if (pi + 1 > numVars) numVars = pi + 1;
        }
        if (x64::isVirtualReg(fn->hiddenRetPtrVReg)) {
            size_t hi = fn->hiddenRetPtrVReg.num();
            if (hi + 1 > numVars) numVars = hi + 1;
        }
    }
    m.vregRegion_.assign(numVars, SIZE_MAX);
    std::vector<CFGBlock*> ncaAccum(numVars, nullptr);

    // Parameters + hidden-return-ptr arrive at the function entry. They
    // have no explicit def instruction, so the def loop below won't see
    // them ; seed their NCA accumulator at the entry block here. Without
    // this, a parameter used only inside a single case body would get
    // NCA = case body, the regional storage would exclude it from the
    // entry block's region, and flat-vs-regional validation would
    // disagree at every entry-block PP (the param is alive there).
    if (fn && cfg.entry) {
        for (VReg pv : fn->paramVirtRegs) {
            if (!x64::isVirtualReg(pv)) continue;
            size_t pi = pv.num();
            if (pi < numVars) ncaAccum[pi] = cfg.entry;
        }
        if (x64::isVirtualReg(fn->hiddenRetPtrVReg)) {
            size_t hi = fn->hiddenRetPtrVReg.num();
            if (hi < numVars) ncaAccum[hi] = cfg.entry;
        }
    }

    // Track which vregs have at least one explicit IR def. Any virtual
    // vreg that ends up with USES but no DEF is logically live from the
    // function's entry (the IRGen produced no explicit def -- it's a
    // synthetic live-in like an inlined-callee result slot or a captured
    // value the IR pipeline materialised without an instruction
    // boundary). Flat liveness's Boissinot per-variable walk floods such
    // vregs back to entry ; the RegionMap's NCA-via-def-and-use
    // accumulation does NOT, because there's no def to anchor at entry.
    // We patch this up after the IR walk by forcing ncaAccum[v] = entry
    // for every used-only vreg.
    std::vector<uint8_t> hasDef(numVars, 0);

    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        CFGBlock* B = blkPtr.get();
        auto& instrs = B->irBlock->instructions;
        for (const Instruction& I : instrs) {
            VReg d = InstrAccess::getDef(I);
            if (x64::isVirtualReg(d) && d.num() < numVars) {
                hasDef[d.num()] = 1;
                // Symmetric NCA update with the use-loop below : if any
                // use was processed first (the iteration is block-id-
                // order, NOT topological -- e.g. an inlined function's
                // phi at `inline.exit.N` reading a vreg defined later
                // in if.then's block list), ncaAccum[d] is already the
                // NCA-of-uses-so-far, and we need NCA(that, def_block).
                // Setting it only when empty would leave ncaAccum stuck
                // at the first-seen use block, producing "regional=no-slot"
                // mismatches at every PP outside that use block's
                // dom-subtree.
                mergeNcaBlock(cfg, ncaAccum[d.num()], B);
            }
            VRegList uses;
            InstrAccess::getUses(I, uses);
            for (VReg u : uses) {
                if (!x64::isVirtualReg(u)) continue;
                if (u.num() >= numVars) continue;
                mergeNcaBlock(cfg, ncaAccum[u.num()], B);
            }
        }
    }

    // Use-only vregs : force NCA to entry. These have uses but no IR
    // def we could see, which means they're live-in from the function's
    // entry under flat-liveness semantics. Without this patch, regional
    // storage misses them at entry's PPs. Skip vregs with no use either
    // (ncaAccum stays nullptr).
    if (cfg.entry) {
        for (size_t vi = 0; vi < numVars; ++vi) {
            if (!ncaAccum[vi]) continue;      // no use either ; ignore
            if (hasDef[vi]) continue;          // has explicit def ; trust NCA
            ncaAccum[vi] = cfg.entry;
        }
    }

    return ncaAccum;
}

// Step (5): per-region vreg universes and the cost model (audit-only).
void RegionMap::accumulateRegionalCost(RegionMap& m, const CFG& cfg,
                                       const std::vector<CFGBlock*>& ncaAccum) {
    size_t numVars = ncaAccum.size();
    // (5) Per-vreg cost contribution. A vreg v with NCA(v) = X needs a
    //     bit in the local universe of every region R that X dominates
    //     a block in (i.e. dom-subtree(X) & R != {}). The vreg's
    //     contribution to total bitvec work is sum_R regionPPs(R) over
    //     those regions.
    //
    //     This is the correct regional cost, NOT "regionPPs(NCA-region)
    //     for local vregs, numPPs for global vregs" -- that model
    //     over-counts multi-region vregs as if they were alive at
    //     every PP, when they're only alive at PPs in the regions
    //     they touch. The bitvec WIDTH only includes a bit for v in
    //     regions v could be live in.
    //
    //     Implementation : walk dom-subtree(NCA(v)) and accumulate
    //     unique region ids. Sum regionPPs over those ids. O(V * |
    //     subtree|) ; fine for a diagnostic.
    m.regionVRegs_.assign(m.regionRoots_.size(), {});
    std::vector<uint8_t> regionTouched(m.regionRoots_.size(), 0);
    std::vector<size_t>  touchedList;       // for fast clear

    for (size_t vi = 0; vi < numVars; ++vi) {
        CFGBlock* nca = ncaAccum[vi];
        if (!nca) continue;

        // Walk dom-subtree(NCA), collect unique region ids. Each region
        // touched gets this vreg added to its local universe (regionVRegs).
        touchedList.clear();
        std::vector<CFGBlock*> stack = {nca};
        size_t vregCost = 0;
        size_t regionsHit = 0;
        while (!stack.empty()) {
            CFGBlock* B = stack.back();
            stack.pop_back();
            size_t rid = m.blockRegion_[B->id];
            if (rid != SIZE_MAX && !regionTouched[rid]) {
                regionTouched[rid] = 1;
                touchedList.push_back(rid);
                vregCost += m.regionPPs_[rid];
                m.regionVRegs_[rid].push_back(cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)}));
                ++regionsHit;
            }
            for (CFGBlock* c : B->domChildren) stack.push_back(c);
        }
        for (size_t rid : touchedList) regionTouched[rid] = 0;

        // Per-vreg region attribution : assign the vreg to its NCA's
        // region for the "primary" region id, but the cost reflects
        // all regions it touches.
        size_t primaryRid = m.blockRegion_[nca->id];
        if (primaryRid != SIZE_MAX) m.vregRegion_[vi] = primaryRid;
        if (regionsHit >= 2) ++m.numGlobalVRegs_;
        m.totalRegionalWork_ += vregCost;
    }

    // Total compressed rows = sum_R |regionVRegs(R)| * regionPPs(R).
    // Equals totalRegionalWork_ by construction, but exposed
    // separately so consumers can use it without recomputing.
    m.totalCompressedRows_ = m.totalRegionalWork_;

    // Stash the per-vreg NCA for the validation diagnostic.
    m.ncaPerVReg_ = ncaAccum;
}
