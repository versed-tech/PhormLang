#include <transphorm/cfg/analyses/block_frequency.h>

#include <transphorm/ir_core.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/branch_probability.h>
#include <transphorm/cfg/analyses/loops.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ============================================================================
// BFI Layer 2 -- per-block relative frequency. See the header.
// ============================================================================
//
// LLVM computes a closed form by packaging each loop into a pseudo-node and
// scaling by 1/(1 - back-edge-mass). We instead iterate the SAME defining
// equation to its fixpoint:
//
//     freq[entry] = 1
//     freq[B]     = SUM over preds p of  P(p -> B) * freq[p]
//
// This is the stationary distribution of the CFG's probability flow, i.e. the
// exact quantity LLVM's closed form also computes. Gauss-Seidel in
// reverse-post-order makes forward edges settle in a single pass; only
// back-edges need iteration, and the residual after k passes is ~ p_stay^k
// (a counted loop with per-iteration stay-probability 0.9 is within 1e-5 by
// ~100 passes). This handles nested AND irreducible loops with no special
// casing, and the RELATIVE frequencies the consumers use are correct well
// before full magnitude convergence. The scan-loop cases
// (low p_stay via the Layer-1 early-exit inversion) converge almost instantly.

std::vector<DependencyRunner> BlockFrequencyAnalysis::dependencies() {
    // Layer 1 pulls in LoopAnalysis + DominanceAnalysis itself.
    return {
        CFG2_ANALYSIS_DEP(BranchProbabilityAnalysis),
    };
}

// ----------------------------------------------------------------------------
// Closed-form loop scaling (kBfiLoopScale)
// ----------------------------------------------------------------------------
//
// The iterative solver below cannot compute a nested loop's frequency. It
// propagates roughly one trip around each cycle per sweep, so a 6-deep nest at
// kLoopHot=0.90 -- whose innermost block should reach ~10^6 -- reads 121 after
// 256 sweeps and 22,740 after 50,000, still climbing: every loop-nested function
// exits at the cap with converged=0, and the frequencies read as uselessly flat.
//
// Raising the cap is not a fix (50,000 sweeps is already far too expensive per
// function and STILL wrong). This computes it directly instead.
//
// The algorithm turns on one fact: a loop is TRANSPARENT TO FLOW. Every unit of
// mass that enters a loop eventually leaves it, so a loop's internal
// amplification does not change how much flow passes THROUGH it. Amplification
// is therefore purely local to each loop, and the whole thing decomposes:
//
//   1. Delete back edges -> a DAG. One RPO sweep gives exact acyclic
//      frequencies (how often each block is reached per function entry,
//      counting one trip per loop).
//   2. For each loop, backedgeMass = (sum over back-edge sources s of
//      f_acyclic[s] * P(s -> header)) / f_acyclic[header] -- the probability a
//      trip repeats. Then scale = 1 / (1 - backedgeMass), the closed form of
//      the geometric series the iteration was crawling through.
//   3. Each block's frequency = f_acyclic * the product of the scales of every
//      loop containing it.
//
// O(N) and exact for reducible CFGs. Checked by hand on a single loop
// (header 1.0, body 0.9, mass 0.9, scale 10 -> header 10, body 9) and it
// composes to 10^6 across six levels.
//
// This is the same decomposition the references use. GCC (`cfgloopanal.cc`,
// `expected_loop_iterations_by_profile`) computes iterations as
// `(header_count - count_in) / count_in`, i.e. `header / count_in` IS the
// trip count -- algebraically the same quantity as `1 / (1 - backedgeMass)`,
// since `header = count_in + mass * header`. Our own `averageTripCount`
// (block_frequency.h) already states it in GCC's entry-flow form, and on the
// acyclic graph `header->frequency` is exactly that entry flow, so the two
// agree by construction. LLVM's `BlockFrequencyInfoImpl` performs the same
// loop-packaging with `scale = 1 / (1 - backedge mass)`, and additionally
// handles irreducible regions and uses fixed-point mass to avoid FP drift --
// neither of which we need here (see the irreducible note below).
//
// Irreducible regions have no natural-loop entry in LoopAnalysis, so their
// back edges are not deleted in step 1 and they simply keep the acyclic
// result; they are not made worse than the iterative solver's truncation.
static bool computeLoopScaled(CFG& cfg, AnalysisManager& am) {
    // NO am.getResult<LoopAnalysis>() here. Layer 1 (BranchProbability) has
    // already pulled it, so cfg.loops + CFGBlock::loop are populated -- and
    // requesting an analysis from INSIDE another analysis's run() perturbs the
    // manager's cache in ways that reach unrelated consumers (a function's
    // layout can move while its frequencies stay byte-identical).
    (void)am;

    // Back edges to delete: every (source -> header) an analysed loop records.
    // Keyed by the EDGE, since one block can carry back edges to several
    // headers and only those specific edges are cut.
    std::unordered_set<uint64_t> backEdges;
    auto edgeKey = [](const CFGBlock* a, const CFGBlock* b) -> uint64_t {
        return (static_cast<uint64_t>(a->id) << 32) | static_cast<uint32_t>(b->id);
    };
    for (auto& LU : cfg.loops) {
        LoopInfo* L = LU.get();
        if (!L || !L->header) continue;
        for (CFGBlock* s : L->backEdgeSources) backEdges.insert(edgeKey(s, L->header));
    }

    // Mass leaving `from` on the edge to `to`: the product of the scales of
    // every loop the edge EXITS (contains `from` but not `to`). This is what
    // keeps a loop mass-conserving. Deleting back edges alone does NOT: the
    // circulating mass never returns, so an inner loop's exit carries only
    // p_exit of what entered, and every ENCLOSING loop then reads a back-edge
    // mass ~0.099 and concludes it barely repeats (scale 1.11 where the
    // innermost loop correctly scores 10.00). A loop's trip
    // count is exactly the factor that repairs this, since p_exit * trip == 1.
    auto exitMul = [&](const CFGBlock* from, const CFGBlock* to,
                       const std::unordered_map<const LoopInfo*, double>& sc) {
        double m = 1.0;
        for (LoopInfo* L = from->loop; L; L = L->parent) {
            if (L->contains(const_cast<CFGBlock*>(to))) break;   // edge stays inside
            auto it = sc.find(L);
            if (it != sc.end()) m *= it->second;
        }
        return m;
    };

    std::unordered_map<const LoopInfo*, double> scale;
    for (auto& LU : cfg.loops) if (LU && LU->header) scale[LU.get()] = 1.0;

    // Scales feed the sweep and the sweep feeds the scales, so alternate. Each
    // pass resolves one more level of nesting (a loop can only be scored once
    // its children conserve), hence depth+2 passes -- NOT a numerical fixpoint
    // like the iterative solver, an exact one that terminates by structure.
    size_t maxDepth = 0;
    for (auto& LU : cfg.loops) if (LU) maxDepth = std::max(maxDepth, LU->depth());
    const std::vector<CFGBlock*> rpo = cfg.reversePostOrder();

    // The SOLVE runs in double -- it is a fixpoint over probabilities and a
    // reciprocal, which wants real arithmetic. Only the RESULT is quantized,
    // once, at the end. Rounding intermediates would compound.
    std::unordered_map<const CFGBlock*, double> fd;
    for (size_t pass = 0; pass < maxDepth + 2; ++pass) {
        // ---- Acyclic sweep (back edges cut, exits amplified) -------------
        for (auto& b : cfg.blocks) fd[b.get()] = 0.0;
        fd[cfg.entry] = 1.0;
        for (CFGBlock* B : rpo) {
            if (B == cfg.entry) continue;
            double f = 0.0;
            for (CFGBlock* p : B->predecessors) {
                if (backEdges.count(edgeKey(p, B))) continue;   // cut
                f += BranchProbabilityAnalysis::edgeProb(p, B) * fd[p]
                     * exitMul(p, B, scale);
            }
            fd[B] = std::isfinite(f) ? f : 0.0;
        }
        // ---- Rescore each loop from its back-edge mass -------------------
        for (auto& LU : cfg.loops) {
            LoopInfo* L = LU.get();
            if (!L || !L->header) continue;
            double hf = fd[L->header];
            double mass = 0.0;
            if (hf > 0.0) {
                for (CFGBlock* s : L->backEdgeSources)
                    mass += BranchProbabilityAnalysis::edgeProb(s, L->header)
                          * fd[s] * exitMul(s, L->header, scale);
                mass /= hf;
            }
            // mass >= 1 means "never exits"; the model has no finite answer,
            // so clamp to a large-but-finite trip count rather than hand every
            // consumer downstream an infinity.
            if (!std::isfinite(mass) || mass < 0.0) mass = 0.0;
            if (mass > 0.999) mass = 0.999;
            scale[L] = 1.0 / (1.0 - mass);
        }
    }

    // ---- Final: blocks hold per-entry values; apply their loops' scales ---
    for (auto& b : cfg.blocks) {
        double m = 1.0;
        for (LoopInfo* L = b->loop; L; L = L->parent) {
            auto it = scale.find(L);
            if (it != scale.end()) m *= it->second;
        }
        b->frequency = BlockFrequencyAnalysis::toFx(fd[b.get()] * m);
    }
    static const bool bpDump = kBpDump.asBool();
    if (bpDump) {
        for (auto& LU : cfg.loops) {
            LoopInfo* L = LU.get();
            if (!L || !L->header) continue;
            fprintf(stderr, "[BFI-scale] %s loop@%s depth=%zu scale=%.2f\n",
                    cfg.function ? cfg.function->name.c_str() : "?",
                    blockId(L->header).c_str(),
                    L->depth(), scale[L]);
        }
    }
    return true;
}

uint64_t BlockFrequencyAnalysis::edgeFreq(const CFGBlock* from,
                                          const CFGBlock* to) {
    if (!from || !to) return 0;
    return scaleByProb(from->frequency,
                       BranchProbabilityAnalysis::edgeProb(from, to));
}

void BlockFrequencyAnalysis::run(CFG& cfg, AnalysisManager& am) {
    am.getResult<BranchProbabilityAnalysis>(cfg);   // populates CFGBlock::succProb

    for (auto& b : cfg.blocks) b->frequency = 0;
    if (!cfg.entry) return;

    static const bool loopScale = kBfiLoopScale.asBool();
    if (loopScale && computeLoopScaled(cfg, am)) {
        static const bool bpDumpLS = kBpDump.asBool();
        if (bpDumpLS) {
            const char* fn = cfg.function ? cfg.function->name.c_str() : "?";
            fprintf(stderr, "[BFI-conv] %s CLOSED-FORM (loop-scaled) loops=%zu\n",
                    fn, cfg.loops.size());
            for (auto& b : cfg.blocks)
                fprintf(stderr, "[BFI-freq] %s %s freq=%.4f (fx=%llu)\n",
                        fn, blockId(b.get()).c_str(),
                        static_cast<double>(b->frequency) / kEntryFreq,
                        static_cast<unsigned long long>(b->frequency));
        }
        return;
    }

    std::vector<CFGBlock*> rpo = cfg.reversePostOrder();
    // Same split as the closed form: solve in double, quantize once at the end.
    std::unordered_map<const CFGBlock*, double> fd;
    for (auto& b : cfg.blocks) fd[b.get()] = 0.0;
    fd[cfg.entry] = 1.0;

    const int kMaxIter = 256;
    const double kEps = 1e-7;
    int usedIter = 0;
    bool converged = false;
    for (int iter = 0; iter < kMaxIter; ++iter) {
        usedIter = iter + 1;
        double maxDelta = 0.0;
        for (CFGBlock* B : rpo) {
            // Entry is pinned to 1.0; if it is ALSO a loop header (a back-edge
            // predecessor), that mass adds on top -- so start from 1.0 and add
            // predecessor flow either way.
            double f = (B == cfg.entry) ? 1.0 : 0.0;
            for (CFGBlock* p : B->predecessors)
                f += BranchProbabilityAnalysis::edgeProb(p, B) * fd[p];
            if (!std::isfinite(f)) f = 0.0;   // runaway guard (p_stay -> 1)
            double old = fd[B];
            fd[B] = f;
            // RELATIVE convergence. The iteration accumulates a geometric
            // series (1 + p + p^2 + ...) toward 1/(1-p) per loop level, so a
            // deep nest converges toward ~10^depth with kLoopHot=0.90. An
            // ABSOLUTE 1e-7 test against a value of 10^5 demands ~1e-12
            // relative precision, which 256 sweeps never reach, so every
            // loop-nested function would exit at the cap with a TRUNCATED
            // series, i.e. frequencies silently too low. Scale the test by the
            // magnitude so "converged" means the same thing at every depth.
            double d = std::fabs(f - old) / std::max(1.0, std::fabs(f));
            if (d > maxDelta) maxDelta = d;
        }
        if (maxDelta < kEps) { converged = true; break; }
    }
    for (auto& b : cfg.blocks) b->frequency = toFx(fd[b.get()]);

    // Self-check + dump (shares the PHORM_BP_DUMP trigger with Layer 1).
    static const bool bpDump = kBpDump.asBool();
    if (bpDump) {
        const char* fn = cfg.function ? cfg.function->name.c_str() : "?";
        // Whether the fixpoint actually CONVERGED, not just how it ended.
        // Exiting at kMaxIter leaves every frequency UNDER-estimated (the
        // iteration accumulates 1 + p + p^2 + ... , so a truncated run is a
        // truncated geometric series), and a silently truncated BFI reads as
        // "loops are barely hotter than straight-line code".
        fprintf(stderr, "[BFI-conv] %s iters=%d/%d converged=%d\n",
                fn, usedIter, kMaxIter, converged ? 1 : 0);
        for (auto& b : cfg.blocks) {
            fprintf(stderr, "[BFI-freq] %s %s freq=%.4f (fx=%llu)\n",
                    fn, blockId(b.get()).c_str(),
                    static_cast<double>(b->frequency) / kEntryFreq,
                    static_cast<unsigned long long>(b->frequency));
        }
    }
}
