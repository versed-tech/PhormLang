#pragma once

// ============================================================================
// Scan-loop split: give a filter loop's no-candidate cycle its own loop
// ============================================================================
//
//   loop { m = pure(i); if (m == 0) { i += S; continue-or-exit } slow(m, i); i += S; ... }
//
// A byte scan tests a mask per window and, on the rare non-zero mask, runs a candidate
// walk that returns into the loop. With one latch shared by both paths the scan is not a
// loop of its own, so nothing can widen it: gcc's early-break vectorization
// (vectorizable_early_exit) needs the break to be a real EXIT of an innermost loop.
//
// The split gives the candidate path its own copy of the latch, branching back to a new
// outer header placed between the preheader and the old header. The no-candidate cycle --
// the old header through the mask test and the old latch -- is then an innermost loop whose
// `m != 0` edge exits to the candidate path, which returns to the outer header. Every value
// keeps its one definition; only the outer header's phis, the old header's entry edge and
// the exit block's phis gain the copied latch's values.
//
// A value the candidate path updates (a count, an output position) merges in the latch: the
// copied latch's phi takes the candidate path's inputs, the scan latch's keeps the test's
// alone and collapses, and so does the header phi then reading [outer value, itself] --
// the value is carried by the outer header, and the scan loop by its IV alone, which is
// the shape wide_scan.h widens.
//
// The `m == 0` edge may pass through one STEP block on its way to the latch -- the scan's
// own `i += S`, where the candidate path computes the next position itself and the latch
// merges the two (regex's `_batch_region`). The step block is part of the scan cycle; once
// the candidate path has its own latch it is the scan latch's only predecessor, and the
// split folds it into the latch, giving the same shape.
//
// A scan may end by moving its last window back to end with the text, in place of a scalar
// tail (scan-clamp-outer):
//
//   loop { m = pure(i); while (m) { .. } i += S; if (i > last) { if (i >= last + S) break; i = last; } }
//
// Its latch then only merges the stepped position with the set one. The set one goes around a
// loop of its own first; the scan's latch is then the step and its test, and the split takes
// it, its exit the clamp.
//
// A scan loop the split declines keeps its shape, but when its test is a vector compare's
// mask, the `m != 0` edge is marked rarely taken (scan-hit-rare), so block layout keeps the
// candidate path out of the scan's.

#include <cstddef>
#include <vector>

struct CFG;
struct CFGBlock;
struct LoopInfo;
class AnalysisManager;

// Returns the number of loops changed or marked.
size_t splitScanLoops(CFG& cfg, AnalysisManager& am);

// The scan path of `L`: its header, then single-successor blocks entered only from the
// one before, down to the first two-way block -- returned as `test`, with every block
// from the header to it in `path`. All of it calls nothing and has no side effect, so
// it can run ahead of its own exit. nullptr, or why not. Shared by the split and by
// the wide scan (wide_scan.h), which widens the loop the split leaves.
const char* scanPathOf(LoopInfo* L, CFGBlock*& test, std::vector<CFGBlock*>& path);
