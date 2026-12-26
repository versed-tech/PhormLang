#include <transphorm/cfg/analyses/interference_query.h>

#include <inphorm/x64_regs.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/interference_rules.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/cfg_debug.h>

#include <algorithm>
#include <cstdlib>


bool sparseIfgEnabled() {
    // Default ON: gate-OFF vs gate-ON on ast.phorm measures -27 ms / -7%
    // with tighter variance, with both biasRepairColors and CssaIsolate
    // routed through the Boissinot adapter.
    // PHORM_SPARSE_IFG=0 is the off-switch for bisection / fallback.
    static const bool on = kSparseIfg.asBool();   // default ON (=0 disables)
    return on;
}


namespace {

// Classify a vreg as class-`cls`. Mirrors the predicate used by
// `InterferenceGraph::build` so the two analyses agree on which vregs
// participate. XMM = present in fn->xmmVirtuals ; GPR = the complement
// (any non-XMM virtual register).
bool inClass(const Function* fn, VReg v, RegFile cls) { return vregInFile(v, cls, fn); }

} // namespace


bool InterferenceQuery::isLaterDef(const DefSite& du, const DefSite& dv) const {
    // Return true iff `du` is strictly later than `dv` in dominance
    // order. Same block : compare afterIdx (which encodes the post-def
    // program point ordering directly -- phis at 0, regular def i at
    // i+1, params at 0). Different blocks : dv's block must strictly
    // dominate du's block.
    if (du.block == dv.block) {
        return du.afterIdx > dv.afterIdx;
    }
    return DominanceAnalysis::strictlyDominates(dv.block, du.block);
}


bool InterferenceQuery::interferes(VReg u, VReg v) const {
    if (u == v) return false;
    if (u == NO_REG || v == NO_REG) return false;
    size_t ui = u.num();
    size_t vi = v.num();
    if (ui >= numVars_ || vi >= numVars_) return false;

    // Forced edges first : these are required even if the Boissinot
    // live-overlap test says otherwise (an ARITH_RM's rs2/rs3 are killed AT the
    // instruction that births rd, and a dead phi is live nowhere, so neither
    // co-exists with its partner under ordinary liveness -- the interference is
    // forced anyway). Indexed BY VREG with both directions stored, so this reads
    // only u's partner list. See the CSR note in the header for why a linear
    // scan of a flat list would dominate the colouring pass.
    if (!forcedPartners_.empty()) {
        for (uint32_t fi = forcedOffset_[ui], fend = forcedOffset_[ui + 1];
             fi < fend; ++fi) {
            if (forcedPartners_[fi] == v) return true;
        }
    }

    const auto& dus = defSites_[ui];
    const auto& dvs = defSites_[vi];
    if (dus.empty() || dvs.empty()) return false;   // not participating
    if (!liveness_) return false;

    // Pairwise Boissinot check over every (du, dv). Strict-SSA path :
    // both lists have exactly one entry, this collapses to a single
    // dominance compare + one liveness bit test. Post-BeladySpill IR
    // may have a vreg reused across SPILL/RELOAD ; the spilled name
    // and the reloaded name share the same VReg id but have separate
    // defs -- their live ranges are disjoint segments and we have to
    // consider every (u-def vs v-def) intersection.
    // PHORM_REGIONAL_NO_INTERFERES=1 forces the flat path. Bisect knob.
    static const bool noInterferes =
        kRegionalNoInterferes.asBool();
    auto isLiveAt = [this](const CFGBlock* blk, size_t pp, VReg vr) -> bool {
        if (regional_ && !noInterferes) return regional_->isVRegLiveAt(blk, pp, vr);
        return liveness_->isLive(blk, pp, vr);
    };
    for (const auto& du : dus) {
        if (!du.block) continue;
        for (const auto& dv : dvs) {
            if (!dv.block) continue;
            if (isLaterDef(du, dv)) {
                if (isLiveAt(du.block, du.afterIdx, v)) return true;
            } else if (isLaterDef(dv, du)) {
                if (isLiveAt(dv.block, dv.afterIdx, u)) return true;
            } else if (du.block == dv.block && du.afterIdx == dv.afterIdx) {
                // Same-position defs : both phis at the same block top,
                // or shape where both defs settle at the same point.
                if (isLiveAt(du.block, du.afterIdx, v) &&
                    isLiveAt(dv.block, dv.afterIdx, u)) return true;
            }
            // Else: this (du, dv) pair is dominance-incomparable ;
            // try the next pair.
        }
    }
    return false;
}


size_t InterferenceQuery::countDefs(VReg v) const {
    if (v == NO_REG || !cfg_) return 0;
    size_t count = 0;
    for (auto& blkPtr : cfg_->blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        for (const Instruction& I : blkPtr->irBlock->instructions) {
            if (InstrAccess::getDef(I) == v) ++count;
        }
    }
    return count;
}


std::string InterferenceQuery::describeDefSite(VReg v) const {
    size_t vi = v.num();
    if (vi >= numVars_) return "<out of range>";
    const auto& ds = defSites_[vi];
    if (ds.empty()) return "<no defSite>";
    std::string s;
    for (size_t i = 0; i < ds.size(); ++i) {
        if (i) s += " | ";
        const DefSite& d = ds[i];
        if (!d.block) { s += "<null>"; continue; }
        s += d.block->label().c_str();
        s += ":afterIdx=";
        s += std::to_string(d.afterIdx);
    }
    return s;
}


bool InterferenceQuery::hasNode(VReg v) const {
    size_t vi = v.num();
    if (vi >= numVars_) return false;
    return nodes_.test(vi);
}


BitVector InterferenceQuery::neighborsSlow(VReg v) const {
    BitVector result(numVars_);
    size_t vi = v.num();
    if (vi >= numVars_ || !nodes_.test(vi)) return result;
    // Enumerate v's neighbours by walking the live BitVector at every
    // program point where v is live, OR-ing each into result. Strict
    // SSA -> v is live at program points (block, idx) such that v has
    // been defined and not yet had its last use. We over-approximate
    // by scanning every block's program points and testing whether v
    // is live ; correct but O(P * numVars/64) and only intended for
    // verification.
    if (!cfg_ || !liveness_) return result;
    for (auto& blkPtr : cfg_->blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        size_t n = blkPtr->irBlock->instructions.size();
        for (size_t i = 0; i <= n; ++i) {
            if (!isLiveVReg(*liveness_, regional_, blkPtr.get(), i, v)) continue;
            forEachLiveVReg(*liveness_, regional_, blkPtr.get(), i, [&](VReg neighbor) {
                size_t k = neighbor.num();
                if (k == vi) return;
                if (k < numVars_ && nodes_.test(k)) result.set(k);
            });
        }
    }
    return result;
}


size_t InterferenceQuery::numEdgesSlow() const {
    size_t edges = 0;
    nodes_.forEachSetBit([&](size_t bi) {
        VReg v = cfg_->function->regOf(VRegId{static_cast<uint32_t>(bi)});
        BitVector nbrs = neighborsSlow(v);
        nbrs.forEachSetBit([&](size_t nb) {
            if (nb > bi) ++edges;   // count each pair once
        });
    });
    return edges;
}


InterferenceQuery InterferenceQuery::build(CFG& cfg, AnalysisManager& am,
                                           RegFile cls) {
    // Probe : per-class build time so we can confirm the adapter is
    // O(IR-size) and not O(numVars^2). Same timer family as
    // `Ssa::IFG::buildTotal`.
    CFG_PASS_TIME("Ssa::IFG::queryBuild");

    InterferenceQuery q;
    q.cls_ = cls;
    q.cfg_ = &cfg;

    // Forced edges are collected here and compacted into q's per-vreg CSR at the
    // end of the build, rather than pushed straight onto the query: the index
    // needs both endpoint counts before it can lay out offsets.
    std::vector<std::pair<VReg, VReg>> forcedPairs;

    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    q.liveness_ = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!q.liveness_ || q.liveness_->numVars == 0) return q;

    // Regional consumer : node-discovery scan reads the per-PP
    // liveness set across every block. Under PHORM_REGIONAL_ALLOC=1 route
    // it through the narrow regional bitvecs. Stash the pointer in the
    // query so `interferes` / `neighborsSlow` see the same source-of-truth.
    const RegionalLivenessResult* regional = q.liveness_->regionalIfEnabled(cfg, am);
    q.regional_ = regional;

    q.numVars_ = q.liveness_->numVars;
    q.nodes_   = BitVector(q.numVars_);
    // Inner def-site lists bump-allocate from the AnalysisManager's per-function
    // scratch arena instead of the heap. assign() copy-constructs numVars_
    // empty lists; the allocator propagates on copy, so every inner list draws
    // from am.scratch().
    q.defSites_.assign(q.numVars_,
                       DefSiteVec(BumpAlloc<DefSite>{am.scratch()}));

    const Function* fn = cfg.function;

    // Walk the IR once and record the def site for every class-`cls`
    // virtual register. In strict SSA each vreg has exactly one def ;
    // we trust the IR to satisfy that and record the first def we see
    // (any subsequent def is a strict-SSA violation that
    // `InterferenceGraph::build`'s caller would also miscompile on).
    //
    // Parameters arrive without an explicit-IR def ; we synthesise a
    // def site at (entry, 0) so liveness queries against the
    // parameters' live range produce the right answer.
    // Param arrival : afterIdx = 0 (just before entry's first instr).
    if (fn) {
        for (VReg pv : fn->paramVirtRegs) {
            if (!inClass(fn, pv, cls)) continue;
            size_t pi = pv.num();
            if (pi >= q.numVars_) continue;
            q.defSites_[pi].push_back(DefSite{cfg.entry, /*afterIdx=*/0});
            q.nodes_.set(pi);
        }
        if (inClass(fn, fn->hiddenRetPtrVReg, cls)) {
            size_t hi = fn->hiddenRetPtrVReg.num();
            if (hi < q.numVars_) {
                q.defSites_[hi].push_back(DefSite{cfg.entry, /*afterIdx=*/0});
                q.nodes_.set(hi);
            }
        }
    }

    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        CFGBlock* B = blkPtr.get();
        auto& instrs = B->irBlock->instructions;
        // All PHI results in a block are evaluated as one parallel copy
        // at block entry (each incoming edge carries one copy per phi
        // into that phi's assigned register). Two phis sharing a
        // register make that per-edge copy ill-formed -- both target the
        // same dest, and SSA-destruction keeps a different one per edge,
        // corrupting the live phi with a sibling's value. Live phis
        // interfere via the afterIdx=i+1 later-def test below, but a
        // DEAD phi (no uses) is live nowhere, so that test never fires
        // for it -- it aliases a live sibling. Force phi-sibling edges.
        std::vector<VReg> blockPhis;
        for (size_t i = 0; i < instrs.size(); ++i) {
            const Instruction& I = instrs[i];

            // ARITH_RM early-clobber : record forced (rd, rs2) /
            // (rd, rs3) edges so `interferes` returns true even when
            // the inputs are killed at this instruction.
            VReg rdEC = I.rd;
            if (x64::isVirtualReg(rdEC) && inClass(fn, rdEC, cls)) {
                ifrules::forEachEarlyClobberSource(I, [&](VReg src) {
                    if (!x64::isVirtualReg(src)) return;
                    if (!inClass(fn, src, cls)) return;
                    forcedPairs.push_back({rdEC, src});
                });
            }

            VReg d = InstrAccess::getDef(I);
            if (!x64::isVirtualReg(d)) continue;
            if (!inClass(fn, d, cls)) continue;
            size_t di = d.num();
            if (di >= q.numVars_) continue;
            // afterIdx = i + 1 uniformly. For non-phi instructions
            // this is the standard "just after instr i" point. For
            // phis -- which the backward liveness walk processes as
            // "kill def at top of B" -- the phi result is ALSO first
            // visible in liveBefore[phi_instr_idx + 1]: the kill at
            // idx removes the def from liveBefore[idx], so the def's
            // visibility starts at idx + 1. Two phis at instr 0, 1 of
            // a header therefore distinguish via afterIdx = 1 and 2;
            // a shared 0 would collapse them to a "same point" that
            // bypasses the standard later-def branch and misses the
            // interference between concurrently-active phi results.
            // A member of a FLAG_PARALLEL_COPY run is placed after the whole run
            // (ifrules::defInterferePoint, the dom-walk's own point): inside it,
            // liveness keeps the pre-run set. At i + 1 two destinations neither of
            // which ends the run read as apart though both are live after it (a
            // low-bank exchange's chain could then give them one colour), and a
            // source dying in the run read as meeting the destinations before it.
            const uint32_t afterIdx = static_cast<uint32_t>(ifrules::defInterferePoint(instrs, i));
            if (afterIdx != i + 1)
                CFG_DEBUG_PRINT("InterferenceQuery", "%s: v%u, a parallel copy at %s:%zu, placed after its run at %u\n",
                                fn ? fn->name.c_str() : "?", d.num(), blockId(B).c_str(), i, afterIdx);
            q.defSites_[di].push_back(DefSite{B, afterIdx});
            if (I.op == OpRegistry::PHI) blockPhis.push_back(d);
            // Mirror InterferenceGraph::build's dead-def node rule
            // (interference_graph.cpp, step 1b) : a def with no uses
            // never enters the liveness sets but STILL needs a node so
            // the colorer assigns it a physreg.
            q.nodes_.set(di);
        }
        for (size_t a = 0; a < blockPhis.size(); ++a)
            for (size_t b = a + 1; b < blockPhis.size(); ++b)
                forcedPairs.push_back({blockPhis[a], blockPhis[b]});
    }

    // `nodes_` mirrors InterferenceGraph::nodes_ : any class-`cls`
    // virtual that's live at some program point participates. We
    // collect by OR-ing every per-pp liveBefore set, filtered to the
    // class. This is the same scan InterferenceGraph::build does on
    // its node-discovery pass.
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        CFGBlock* B = blkPtr.get();
        size_t n = B->irBlock->instructions.size();
        for (size_t i = 0; i <= n; ++i) {
            forEachLiveVReg(*q.liveness_, regional, B, i, [&](VReg v) {
                if (!x64::isVirtualReg(v)) return;          // physreg filter
                if (!inClass(fn, v, cls)) return;
                const size_t bi = v.num();
                if (bi >= q.numVars_) return;
                q.nodes_.set(bi);
            });
        }
    }

    // Compact the forced edges into the per-vreg CSR index `interferes()` reads.
    // Counting sort over both endpoints: one pass to size each vreg's bucket, a
    // prefix sum for the offsets, then one pass to place. Both directions are
    // stored so a query reads one list rather than testing membership both ways.
    // Left empty when there are no forced edges, which lets `interferes()` skip
    // the whole check with a single emptiness test.
    if (!forcedPairs.empty()) {
        q.forcedOffset_.assign(q.numVars_ + 1, 0u);
        for (const auto& fp : forcedPairs) {
            size_t ai = fp.first.num();
            size_t bi = fp.second.num();
            if (ai >= q.numVars_ || bi >= q.numVars_) continue;
            ++q.forcedOffset_[ai + 1];
            ++q.forcedOffset_[bi + 1];
        }
        for (size_t i = 0; i < q.numVars_; ++i)
            q.forcedOffset_[i + 1] += q.forcedOffset_[i];
        q.forcedPartners_.assign(q.forcedOffset_[q.numVars_], NO_REG);
        std::vector<uint32_t> fill(q.forcedOffset_.begin(),
                                   q.forcedOffset_.end() - 1);
        for (const auto& fp : forcedPairs) {
            size_t ai = fp.first.num();
            size_t bi = fp.second.num();
            if (ai >= q.numVars_ || bi >= q.numVars_) continue;
            q.forcedPartners_[fill[ai]++] = fp.second;
            q.forcedPartners_[fill[bi]++] = fp.first;
        }
    }

    return q;
}
