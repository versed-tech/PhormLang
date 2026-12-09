#pragma once

// ============================================================================
// SSA Invariant Validator
// ============================================================================
//
// Verifies that a CFG is in valid SSA form. Used as a debug-mode invariant
// check after SSA construction and again before SSA destruction. The three
// invariants:
//
//   1. **Single def per virtual name.** Every virtual register is defined
//      at exactly one program point across the whole function. (Phi nodes
//      count as defs of their `rd`.)
//
//   2. **Use dominated by def.** For every use of a virtual register, the
//      defining instruction's block dominates the using instruction's
//      block. (Phi inputs are special-cased: each input is "used" at the
//      end of the corresponding predecessor block, so the input's def
//      must dominate that predecessor — not the phi's own block.)
//
//   3. **Phi-input count matches predecessor count.** For each phi node
//      in a block B, the phi's `callArgs` length equals B's `predecessors`
//      length. Mis-matched lengths indicate that predecessor reordering
//      happened without updating phis (a known footgun of Phorm's
//      "implicit predecessor order" phi encoding).
//
// On failure, returns a non-empty error message describing the first
// invariant violation. Returns an empty string on success. Validation
// only runs in debug builds (or when explicitly invoked from tests);
// production builds skip it for compile-time and runtime cost.
//
// This function does NOT modify the CFG. ReachabilityAnalysis and
// DominanceAnalysis must already be computed before calling — the
// validator reads off `block->reachable`, `block->dominators`, and
// other analysis state.

#include <transphorm/cfg/cfg.h>

#include <string>


// Validates SSA form. Returns empty string on success, non-empty error
// message describing the first invariant violation on failure.
std::string validateSsa(const CFG& cfg);

