#pragma once

// ============================================================================
// InterferenceQuery -- Boissinot O(1) interference point query
// ============================================================================
//
// The alternative to the V*V `InterferenceGraph` adjacency materialisation.
// Wraps `SsaLivenessResult` + `DominanceAnalysis` + a per-VReg def-site
// table, and answers `interferes(u, v)` via the Boissinot CGO 2009 §4
// theorem :
//
//   For strict-SSA values u and v with defs at program points `du` and
//   `dv`, WLOG let `dv` dominate `du`. Then
//       interferes(u, v)  iff  v is live at du.
//
// (Proof sketch : strict-SSA -> every use is dominated by its def. If v
// is live at du, v's live range extends from dv through du and u is
// born inside it -> overlap. If v is not live at du, every use of v
// precedes du on the dominance path -> no overlap with u's range.)
//
// Two defs that don't dominance-relate (disjoint sub-trees of the dom
// tree) cannot interfere : their live ranges are confined to disjoint
// sub-CFGs.
//
// Cost per query : two def-site lookups (O(1) array index) + one
// dominance compare (O(1) dom-tree interval test on CFGBlock::domPre /
// domPost) +
// one liveness bit test (O(1) word load from the flat liveness buffer).
// No upfront V*V build.

#include <transphorm/ir_instruction.h>  // VReg, NO_REG

#include <transphorm/cfg/analyses/interference_graph.h>    // RegFile
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>
#include <string>
#include <vector>


struct SsaLivenessResult;

// A/B gate : `PHORM_SPARSE_IFG` routes consumers (`biasRepairColors`,
// CssaIsolate) through `InterferenceQuery` instead of the V*V
// `InterferenceGraph`. One-shot cached static, env var read once per process.
bool sparseIfgEnabled();

class InterferenceQuery {
public:
    // Build the per-class query adapter from a CFG. Walks the IR once to
    // collect def sites for class-`cls` virtuals ; caches references to
    // SsaLivenessAnalysis + DominanceAnalysis. The query itself is
    // stateless once built.
    //
    // For correctness, the input IR should be strict SSA -- same
    // precondition as `InterferenceGraph::build`.
    static InterferenceQuery build(CFG& cfg, AnalysisManager& am,
                                   RegFile cls);

    // Point query : do u and v have overlapping live ranges ?
    // Returns false for any vreg outside class `cls_`, vreg without a
    // def site, or NO_REG. Self-interference (u == v) returns false.
    bool interferes(VReg u, VReg v) const;

    // Visit every vreg FORCED to interfere with v by a rule ordinary liveness
    // cannot express -- ARITH_RM early clobber, and phi siblings whose dead
    // member is live nowhere. See the CSR note on forcedPartners_ below.
    //
    // Exposed because a consumer that answers interference from LIVE RANGES
    // directly, rather than by calling interferes(), must consult these as well:
    // an overlap test alone returns "no conflict" for precisely the pairs these
    // edges exist to forbid, so omitting them would permit the aliases they were
    // added to prevent. bias repair's per-colour occupancy map is that consumer.
    template <class F>
    void forEachForcedPartner(VReg v, F&& cb) const {
        if (forcedPartners_.empty()) return;
        const size_t vi = v.num();
        if (vi + 1 >= forcedOffset_.size()) return;
        for (uint32_t i = forcedOffset_[vi], e = forcedOffset_[vi + 1]; i < e; ++i)
            cb(forcedPartners_[i]);
    }

    // Membership in the class-`cls_` participating set (any vreg with a
    // recorded def site and at least one use that keeps it live).
    bool hasNode(VReg v) const;

    // Set of all participating vregs in the function (size numVars,
    // bit set iff hasNode(v)). Mirrors `InterferenceGraph::nodes()`
    // for API parity.
    const BitVector& nodes() const { return nodes_; }
    size_t numNodes() const { return nodes_.count(); }

    // Verification helper : enumerate v's interfering
    // neighbours into a fresh BitVector by walking v's live range and
    // intersecting per-program-point live sets. O(live-range-length *
    // numVars / 64). Slow ; not used on the hot path. The
    // equivalence test calls this to compare against
    // `InterferenceGraph::neighbors()`.
    BitVector neighborsSlow(VReg v) const;

    // Total interfering pair count (each pair counted once). O(N * deg
    // average) via `neighborsSlow`. Verification only.
    size_t numEdgesSlow() const;

    size_t numVars() const { return numVars_; }
    RegFile regFile() const { return cls_; }

    // Debug helper : returns a one-line description of v's recorded def
    // site ("entry:0 (param)" / "header:5" / "<no defSite>"). Used by
    // the equivalence test to print diagnostics on mismatch.
    std::string describeDefSite(VReg v) const;

    // Debug helper : count the number of instructions in the function
    // that define this vreg (any block, any index). Used by the
    // differential diagnostic to spot non-strict-SSA cases that violate
    // the Boissinot theorem's precondition. > 1 means we lose info by
    // keeping a single defSite.
    size_t countDefs(VReg v) const;

private:
    struct DefSite {
        // `block` + `afterIdx` together name the "just after v's def"
        // program point. afterIdx is THE INDEX to pass to
        // `liveness->liveBefore(block, afterIdx)` to read the state
        // AFTER v is born and its inputs are killed.
        //   - Regular def at instr i              -> afterIdx = i + 1
        //   - Phi def (conceptually before instr 0) -> afterIdx = 0
        //   - Parameter arrival at entry           -> afterIdx = 0
        // Storing afterIdx baked-in (instead of the raw instrIdx)
        // avoids a +1 at every query site and the off-by-one it
        // invites : the SSA semantics that matter for
        // interference are "is v live where u JUST CAME ALIVE", not
        // "is v live where u IS ABOUT TO BE DEFINED" (which is one
        // instruction earlier and misses the input-killed-at-i case).
        CFGBlock* block = nullptr;   // nullptr -> v has no recorded def
        uint32_t  afterIdx = 0;
    };

    RegFile  cls_ = RegFile::GPR;
    size_t   numVars_ = 0;
    BitVector nodes_;                // bit set iff hasNode(v)

    // Per-vreg list of every def site. Strict SSA has one entry per
    // live vreg ; post-BeladySpill IR can have a vreg reused across a
    // SPILL/RELOAD (e.g. an accumulator spilled mid-loop then reloaded
    // into the same name). The Boissinot interference test must
    // consider EVERY (u-def, v-def) pair to remain sound on that IR --
    // taking only the first def misses interferences where the live
    // range of one def overlaps with a non-first def of the other.
    // Stored as vector-of-vectors ; per-vreg vector is empty if v has
    // no recorded def (params / dead virtuals).
    //
    // Each inner list backs its growth on the AnalysisManager's per-function
    // scratch arena rather than the heap : strict-SSA gives one entry
    // per live vreg, so on a function with ~7k vregs the heap would see ~7k
    // tiny malloc/free pairs per IFG build (x GPR/XMM, x every build). The arena
    // outlives this query (move-assigned into the caller) because it lives on
    // the AnalysisManager, not on `this`. See InterferenceQuery::build.
    using DefSiteVec = std::vector<DefSite, BumpAlloc<DefSite>>;
    std::vector<DefSiteVec> defSites_;   // size numVars_

    // Forced edges the Boissinot point query cannot see, INDEXED BY VREG.
    //
    // Two sources. ARITH_RM early-clobber: rs2 (base) / rs3 (index) are killed
    // AT the instruction that defines rd, so ordinary liveness says they do not
    // co-exist, but the encoder needs rd off the address registers for the
    // address-mode bytes to still be valid when the mov writes rd (mirrors
    // `forEachEarlyClobberSource` in interference_rules.h). Phi-siblings: all of
    // a block's phis are one parallel copy at block entry, and a DEAD phi is
    // live nowhere, so the liveness test never relates it to a live sibling.
    //
    // Not a flat pair list scanned LINEARLY on every `interferes()` call: the
    // phi-sibling rule makes it C(phis_in_block, 2) per block, so it is
    // quadratic in precisely the functions where it matters, and `interferes()`
    // is called ~21M times per compile by biasRepairColors (a linear scan is
    // 18.5s of a 22s compile on one 2,300-line function). CSR: v's partners are
    // `forcedPartners_[forcedOffset_[v] .. forcedOffset_[v + 1])`, so the check
    // is one index plus a walk of the few partners v actually has, which is
    // almost always none. Both directions are stored, so only u's list is read.
    std::vector<uint32_t> forcedOffset_;    // size numVars_ + 1; empty if no edges
    std::vector<VReg>     forcedPartners_;

    // Borrowed from AnalysisManager ; lifetimes managed by the
    // analysis cache (DominanceAnalysis lives on CFGBlock::domPre / domPost / idom ;
    // SsaLivenessResult is a shared_ptr the cache owns).
    CFG*                                cfg_ = nullptr;
    std::shared_ptr<SsaLivenessResult>  liveness_;
    // Cached regional pointer for the isLive / liveBefore
    // queries. Non-null when PHORM_REGIONAL_ALLOC=1 and the build
    // succeeded ; null otherwise (callers fall back to the flat path).
    const struct RegionalLivenessResult* regional_ = nullptr;

    // True if du is strictly later than dv in dominance order. Used to
    // pick which side of the Boissinot theorem to evaluate.
    bool isLaterDef(const DefSite& du, const DefSite& dv) const;
};
