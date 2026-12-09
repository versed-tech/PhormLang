#pragma once

// ============================================================================
// Chain placement: the default block order (bb-layout=mbpchain)
// ============================================================================
//
// Blocks are grown into CHAINS, runs laid out back to back. Each loop is placed first,
// innermost out, from a chosen top block (possibly a predecessor of the header, when that
// removes taken branches) and rotated so its hottest exit falls through; then the whole
// function is grown from its entry. A chain grows by its tail's most likely successor that heads
// another chain, unless that successor should wait for a predecessor that would fall into it
// better; otherwise by the hottest chain ready to be placed.

#include <vector>

class AnalysisManager;
struct BasicBlock;
struct CFG;

// The function's blocks in placement order (entry first). Computes block frequencies and loops.
std::vector<BasicBlock*> chainPlacementOrder(CFG& cfg, AnalysisManager& am);
