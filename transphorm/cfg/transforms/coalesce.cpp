#include <transphorm/cfg/transforms/coalesce.h>

#include <inphorm/x64_regs.h>

#include <transphorm/ir_access.h>                // InstrAccess::isXmmVirtual
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_debug.h>

#include <unordered_set>


namespace {

// Briggs's conservative-coalesce predicate.
//
// "Two nodes u and v can be safely coalesced if the merged node u∪v
// has fewer than k neighbors of significant degree (degree ≥ k)."
//
// Why it's conservative: greedy coloring along a PEO can color any
// node with fewer than k neighbors of degree ≥ k by simply picking
// any of the colors not used by those neighbors. By bounding the
// merged node's high-degree neighborhood, we guarantee the merged
// node remains colorable — the merge can never push a previously-
// colorable graph into uncolorable territory.

} // anonymous namespace

bool Coalescer::briggsSafe(const InterferenceGraph& g, VReg u, VReg v,
                            uint32_t k) const {
    // Union the neighborhoods of u and v, exclude u and v themselves.
    VRegSet unionN;
    g.neighbors(u).forEachSetBit([&](size_t b) {
        VReg n = g.nodeReg(b);
        if (n != v) unionN.insert(n);
    });
    g.neighbors(v).forEachSetBit([&](size_t b) {
        VReg n = g.nodeReg(b);
        if (n != u) unionN.insert(n);
    });

    // Count neighbors of significant degree.
    uint32_t hi = 0;
    for (VReg n : unionN) {
        // After the merge, edges between u-n and v-n collapse into a
        // single edge from (u∪v)-n. A neighbor n that was adjacent to
        // BOTH u and v doesn't lose an edge from its own perspective
        // (still adjacent to the merged node). So the post-merge
        // degree of n equals its pre-merge degree minus the duplicate
        // edge count. Exact formulation: postDeg(n) = preDeg(n) -
        // (1 if n ∈ N(u)∩N(v) else 0).
        size_t deg = g.neighbors(n).count();
        bool inBoth = g.interferes(u, n) && g.interferes(v, n);
        if (inBoth && deg > 0) deg -= 1;
        if (deg >= k) ++hi;
    }
    return hi < k;
}

bool Coalescer::run(CFG& cfg, AnalysisManager& am) {
    numCandidates_ = 0;
    numCoalesced_ = 0;
    numInterfering_ = 0;
    numBriggsRejected_ = 0;
    coalesced_.clear();

    am.getResult<ReachabilityAnalysis>(cfg);
    auto gprGraph = InterferenceGraph::build(cfg, am, RegFile::GPR);
    auto xmmGraph = InterferenceGraph::build(cfg, am, RegFile::XMM);

    Function* fn = cfg.function;

    auto classOf = [&](VReg v) -> RegFile {
        if (InstrAccess::isXmmVirtual(v, fn)) return RegFile::XMM;
        return RegFile::GPR;
    };

    // Walk the IR for COPY / MOV_RR candidates.
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const auto& instr : blk->irBlock->instructions) {
            if (instr.op != Op::COPY && instr.op != Op::MOV_RR) continue;
            VReg rd = instr.rd;
            VReg rs = instr.rs1;
            // TRACE THE SKIPS THAT ARE NOT EVEN CANDIDATES. Without these a copy this
            // pass never considered looks identical to one it considered and rejected,
            // and the summary line's `candidates=` silently excludes it. A PHYSREG
            // operand is the case that matters in practice: virtuals start at
            // NUM_GPRS, so `mov r11, r10` renders as `rd=v11 rs1=v10` in a late dump
            // and reads like two virtuals -- it is post-RA and this pass is pre-RA, so
            // looking here for it is a dead end that costs a whole investigation.
            if (!x64::isVirtualReg(rd) || !x64::isVirtualReg(rs)) {
                CFG_DEBUG_PRINT("Coalesce",
                                "  skip %s: physreg operand (rd=%d rs=%d); a post-RA copy"
                                " is not this pass's to remove\n",
                                renderInstr(instr).c_str(), static_cast<int>(rd.num()), static_cast<int>(rs.num()));
                continue;
            }
            if (rd == rs) continue;  // self-copy, no coalesce work

            RegFile cr = classOf(rd);
            RegFile cs = classOf(rs);
            if (cr != cs) {
                CFG_DEBUG_PRINT("Coalesce",
                                "  skip %s: cross-class (v%d=%s, v%d=%s)\n",
                                renderInstr(instr).c_str(),
                                static_cast<int>(rd.num()), cr == RegFile::XMM ? "XMM" : "GPR",
                                static_cast<int>(rs.num()), cs == RegFile::XMM ? "XMM" : "GPR");
                continue;
            }

            ++numCandidates_;

            const InterferenceGraph& g =
                cr == RegFile::XMM ? xmmGraph : gprGraph;
            uint32_t k = cr == RegFile::XMM ? k_xmm_ : k_gpr_;

            if (g.interferes(rd, rs)) {
                ++numInterfering_;
                CFG_DEBUG_PRINT("Coalesce",
                                "  v%d/v%d interfere — skip\n", static_cast<int>(rd.num()), static_cast<int>(rs.num()));
                continue;
            }

            if (!briggsSafe(g, rd, rs, k)) {
                ++numBriggsRejected_;
                CFG_DEBUG_PRINT("Coalesce",
                                "  v%d/v%d Briggs rejected (k=%u)\n",
                                static_cast<int>(rd.num()), static_cast<int>(rs.num()), k);
                continue;
            }

            // Canonical = smaller vreg (deterministic).
            VReg canonical = (rd < rs) ? rd : rs;
            VReg merged    = (rd < rs) ? rs : rd;
            coalesced_.emplace_back(canonical, merged);
            ++numCoalesced_;
            CFG_DEBUG_PRINT("Coalesce",
                            "  v%d <- v%d coalesced\n",
                            static_cast<int>(canonical.num()), static_cast<int>(merged.num()));
        }
    }

    CFG_DEBUG_PRINT("Coalesce",
                    "%s: candidates=%u coalesced=%u interfering=%u rejected=%u\n",
                    cfg.function->name.c_str(),
                    numCandidates_, numCoalesced_,
                    numInterfering_, numBriggsRejected_);

    // Produces decisions, doesn't mutate IR.
    return false;
}

