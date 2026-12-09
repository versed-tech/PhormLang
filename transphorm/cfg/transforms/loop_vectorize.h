#pragma once

// ============================================================================
// loop_vectorize.h -- the loop vectorizer: its verdicts and its widening.
// ============================================================================
//
// ONE plan per innermost loop decides both what --flag trace-loopvec prints -- WIDEN at
// a VF, WIDEN given a runtime overlap check, or DECLINE with EVERY reason that applies --
// and what --flag loop-vectorize builds, so the trace can never promise a loop the
// transform would refuse.
//
// The contract: innermost, one exit, counted, no call; the induction the only phi besides
// a reduction; every access affine with unit stride (an invariant load is a broadcast);
// f64 or f32 data with add, sub, mul; every pair with a store either independent or
// carried at a distance 0 or >= VF. One departure, for the matmul family: a pair of
// accesses affine with the same step and different bases is not "undecidable" but a
// RUNTIME OVERLAP CHECK -- the predicate LoopVersion's dispatch tests -- and is reported
// as such.
//
// Runs where the transform will: right before the unroller, which would otherwise
// replace the counted loop with an unrolled body the dependence test was not written for.

#include <cstddef>
#include <string>
#include <unordered_set>
#include <vector>

struct BasicBlock;
struct CFG;
class AnalysisManager;

enum class LoopVecVerdict { Widen, WidenWithCheck, Decline };

// One innermost loop's verdict, as the trace prints it.
struct LoopVecReport {
    std::string function;
    std::string header;                 // the loop header's block id
    LoopVecVerdict verdict;
    int vf;                             // the width it would widen at (0 when declined)
    std::vector<std::string> declines;  // every reason, each alone keeping it scalar
    std::vector<std::string> checks;    // the runtime overlap checks, one per base pair
    std::vector<std::string> notes;     // how it widens (a flat map, interleave groups, ...)
};

// Plans every innermost loop of `cfg`; under trace-loopvec (narrowed by cfg-debug-fn)
// prints each plan and appends it to the report log; under loop-vectorize widens every
// loop whose plan has no decline. True when it changed the CFG.
bool runLoopVectorizer(CFG& cfg, AnalysisManager& am);

// The vectorizer over the loops headed by `only` -- those full unrolling made innermost,
// whose straight-line bodies the first run never saw (gcc's cunrolli and LLVM's full unroll
// run before their vectorizers). `bodies` gets each vector loop's body, for the unroller.
bool runLateLoopVectorizer(CFG& cfg, AnalysisManager& am, const std::unordered_set<const BasicBlock*>& only,
                           std::unordered_set<const BasicBlock*>& bodies);

// Ssa::LowerVecMulQ: each VPMULQ_RR (an i64 lane multiply, which AVX2 has no instruction
// for) as three `vpmuludq` of the 32-bit halves -- lo(a) lo(b) + (hi(a) lo(b) + lo(a) hi(b))
// << 32 -- or two when one side is a constant splat below 2^32. After the last ParallelAcc,
// which splits a product over the single op, and before allocation. The count lowered.
size_t lowerLaneMulQ(CFG& cfg);

// Ssa::LowerVecGather: each gather (isVecGather) the vectorizer left without a mask gets
// `vpcmpeqd m, idx, idx` (all ones) right before it. The count lowered.
size_t lowerVecGathers(CFG& cfg);

// Ssa::TieGatherMasks, the last pass before colouring: a gather zeroes its mask, a TIED
// use-def (LLVM's `$mask = $mask_wb`, GCC's matching "=&x" scratch), so a mask value any
// other instruction also reads is made again right before the gather -- the all-ones
// `vpcmpeqd idx, idx`, rematerialized as LLVM rematerializes AVX2_SETALLONES, not copied:
// the allocator models no def of the mask, and a copy's coalescing would put both names back
// in one register. Value numbering may share the mask freely before this (two gathers at
// one index have the same one). The count of masks made.
size_t tieGatherMasks(CFG& cfg);

// Every report made since the last call, oldest first; the log is emptied. Workers
// compiling in parallel append under a lock, so the order across functions is the
// order they finished.
std::vector<LoopVecReport> takeLoopVecReports();
