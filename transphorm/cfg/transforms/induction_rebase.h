#pragma once

// ============================================================================
// Induction rebasing -- each unrolled copy of an induction reads the phi
// ============================================================================
//
// The unroller rebases the loop's own IV (copy k reads `iv + k*step`), but any other
// induction it clones as a chain:
//
//     v1 = p + s;  v2 = v1 + s;  v3 = v2 + s;  v4 = v3 + s;   (p = phi, v4 back)
//
// so each copy waits on the one before: U dependent adds an iteration. The vectorizer's
// lane IV is one, made before the unroller picks U (countdown_iv: four chained vpaddd,
// 20% of the loop). With the step's multiples built once in the preheader, every copy
// reads the phi instead:
//
//     v1 = p + s;  v2 = p + 2s;  v3 = p + 3s;  v4 = p + 4s;
//
// Every vk keeps its value, so its other readers are untouched (unlike a split
// accumulator, nothing else may see a changed value). Exact for an integer add under
// wrap; FP adds are not rebased. LLVM never builds the chain: VPlan widens an induction
// per interleave part.
//
// A vector step's multiples are U-1 more XMM values live across the loop, so a loop is
// rebased only while they fit the allocator's budget at its peak (the shared pressure
// model). A scalar step's multiples are immediates.

#include <transphorm/cfg/analysis.h>

#include <unordered_set>

struct BasicBlock;

class InductionRebase : public TransformBase {
public:
    const char* name() const override { return "InductionRebase"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;

    // Loops by header block, as ParallelAccumulators takes them: when set, only those in
    // `onlyHeaders`, never those in `skipHeaders`.
    const std::unordered_set<const BasicBlock*>* onlyHeaders = nullptr;
    const std::unordered_set<const BasicBlock*>* skipHeaders = nullptr;
};
