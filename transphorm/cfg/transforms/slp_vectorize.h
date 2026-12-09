#pragma once

// ============================================================================
// SLP vectorization of straight-line FP code.
// ============================================================================
//
// VF stores to consecutive addresses (4 doubles, 8 floats) whose values compute the same
// ops lane by lane -- loads at consecutive addresses, one value in every lane -- become one
// vector computation and one vector store, at the last store's place. That moves the
// tree's loads and its other stores past what lies between; an access of the same base is
// decided by its displacement, of another base by a check: the block's loop runs in a copy
// behind a test that the bases' whole ranges do not meet (gcc's mm4x4, per block there),
// the scalar loop otherwise. After the loop vectorizer and unrolling, which is where LLVM
// runs its SLPVectorizerPass; before FpContract, which fuses its multiplies and adds.
//
// A loop's accumulators seed too (flag `slp-carried`): VF header phis whose latch values
// compute the same ops lane by lane become one vector phi, each lane still its own sum, so
// the result is the scalar loop's bit for bit (LLVM's PHI bundles, GCC's SLP reduction
// groups).

#include <cstddef>
#include <unordered_set>

struct CFG;
struct BasicBlock;
class AnalysisManager;

// The trees vectorized. `loops` gains the header of each innermost loop it vectorized in (a
// versioned loop's checked copy's), for the unroll after it.
size_t runSlpVectorizer(CFG& cfg, AnalysisManager& am, std::unordered_set<const BasicBlock*>& loops);
