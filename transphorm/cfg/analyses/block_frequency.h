#pragma once

// ============================================================================
// Block Frequency Analysis (BFI Layer 2)
// ============================================================================
//
// Propagates the Layer-1 edge probabilities (BranchProbabilityAnalysis, on
// CFGBlock::succProb) into a per-block RELATIVE execution frequency, with the
// function entry normalized to 1.0 (CFGBlock::frequency). A block inside a hot
// loop is >1 (roughly the loop trip count); a cold conditional arm is <1. This
// is the number the codegen consumers actually want -- spill-victim coldness
// (belady_spill), fall-through choice (block layout), tail-dup / hoist gating.
//
// Depends (transitively, via Layer 1) on
// LoopAnalysis + DominanceAnalysis; kAffectedBy = Cfg (frequency is a function
// of edges + loop structure, so it survives instruction-only mutations).

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstddef>

class BlockFrequencyAnalysis : public Analysis<void> {
public:
    static constexpr uint32_t kAffectedBy = ChangeKind::Cfg;
    const char* name() const override { return "BlockFrequency"; }

    static std::vector<DependencyRunner> dependencies();

    void run(CFG& cfg, AnalysisManager& am) override;

    // Fixed-point scale: the function entry's frequency. Everything else is
    // relative to this, so `kEntryFreq` reads as "1.0". 2^20 leaves room for a
    // deep nest (10x per level at kLoopHot=0.90, so ~10^6 at depth 6 is ~2^40)
    // while keeping products in uint64 without saturating.
    static constexpr uint64_t kEntryFreq = 1ull << 20;

    // Relative frequency of `b`, in kEntryFreq units. 0 if the analysis hasn't
    // run or `b` is unreachable.
    static uint64_t freq(const CFGBlock* b) { return b->frequency; }

    // Quantize a relative (entry == 1.0) double onto the fixed-point grid.
    // Saturates rather than wrapping: an unbounded loop's modelled frequency
    // has no finite answer and must not become a small number by overflow.
    static uint64_t toFx(double relative) {
        if (!(relative > 0.0)) return 0;
        double scaled = relative * static_cast<double>(kEntryFreq);
        const double kMax = static_cast<double>(UINT64_MAX / 2);
        if (!(scaled < kMax)) return UINT64_MAX / 2;
        return static_cast<uint64_t>(scaled + 0.5);
    }

    // Scale a fixed-point frequency by a probability in [0,1], rounded back
    // onto the grid. THIS is the operation layout compares -- routing every
    // `freq * prob` through one rounding step is what makes two equal-in-intent
    // edge frequencies compare equal instead of differing in the last bits.
    static uint64_t scaleByProb(uint64_t f, double p) {
        if (f == 0 || !(p > 0.0)) return 0;
        if (p >= 1.0) return f;
        return static_cast<uint64_t>(static_cast<double>(f) * p + 0.5);
    }

    // Frequency of the edge from -> to, on the grid.
    static uint64_t edgeFreq(const CFGBlock* from, const CFGBlock* to);

    // Whether a sum of `aEdges` edge frequencies runs MORE often than a sum of `bEdges`.
    // Each edgeFreq is rounded twice (the block onto the grid, then its product with the
    // probability), so it is off by up to one grid unit, and two sums equal in intent can
    // differ by one per edge summed: that much is a tie.
    static bool runsMoreOften(uint64_t a, size_t aEdges, uint64_t b, size_t bEdges) {
        return a > b + aEdges + bEdges;
    }

    // AVERAGE TRIP COUNT of the natural loop headed by `header`: its frequency
    // over the frequency arriving from OUTSIDE the loop (the entries). Edges
    // from inside are back edges, which are what the iterations serve.
    //
    // Returns -1.0 when there is no modelled entry (unreachable, or the
    // probabilities never ran). That means "no basis to judge", NOT "zero
    // trips", so a profitability gate must not read it as a reason to reject.
    //
    // Shared because the entry-vs-iteration distinction gates more than one
    // transform: padding a loop header only pays if the loop iterates
    // (loop-align-ratio), and so does any PER-ENTRY cost bought to save
    // PER-ITERATION work (IV widening's preheader seed).
    static double averageTripCount(const CFGBlock* header) {
        if (!header || !header->loop) return -1.0;
        uint64_t entryFreq = 0;
        for (CFGBlock* p : header->predecessors) {
            if (!p || header->loop->contains(p)) continue;
            for (size_t si = 0; si < p->successors.size(); ++si) {
                if (p->successors[si] != header) continue;
                const double pr = (si < p->succProb.size()) ? p->succProb[si] : 1.0;
                entryFreq += scaleByProb(p->frequency, pr);
                break;
            }
        }
        if (entryFreq == 0) return -1.0;
        // A RATIO, so it stays a double -- the grid cancels out.
        return static_cast<double>(header->frequency) /
               static_cast<double>(entryFreq);
    }
};
