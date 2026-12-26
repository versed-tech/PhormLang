#pragma once

// ============================================================================
// Call-boundary live-range splitting -- shuffle instead of spill
// ============================================================================
//
// THE PROBLEM. A value live across a full-clobber call must survive it, so the
// colourer marks it `mustBeCalleeSaved` and that constraint binds its ENTIRE
// live range. When more values cross a call than there are callee-saved seats
// (Win64 gives 8), the surplus has nowhere to go and each one spills WHOLLY --
// a store and a reload, every iteration, for a range that only needed a home
// for the few instructions spanning the call.
//
// On `cp_run` (bench/kernels/callpress.phorm): 20 values live across the call
// against 8 callee-saved seats, and the inner loop pays 30 frame touches per
// iteration against gcc's 12. clang, facing the identical 20-against-8, emits a
// register PERMUTATION around the call instead -- reg-reg `movl`s, which are
// eliminated at rename and cost neither a port nor a memory access -- and with
// MORE instructions in that loop (93 vs 86) is 12.8% faster: the same
// oversubscription, resolved by moving registers rather than by touching memory.
//
// WHAT THIS DOES. For every value live across a call, insert `v = COPY v`
// immediately before the call. The destination deliberately REUSES the source
// name, which gives `v` a second non-phi def and therefore breaks SSA on
// purpose; SSA reconstruction (placePhisAtIDF + renameDominatorTree, the same
// pair BeladySpiller and LICM drive) then renames the two defs apart and places
// phis wherever control flow needs them. The result is two live ranges:
//
//   v_pre    def .. COPY     crosses NO call  -> free to take a volatile
//   v_cross  COPY .. use     crosses the call -> needs a seat, or spills
//
// The across-call constraint now binds only `v_cross`, which spans a handful of
// instructions instead of a whole loop body. Reusing the name rather than
// minting one is what lets the existing reconstruction do all the hard work:
// its discovery step already treats "two non-phi defs" as the thing to fix,
// which is exactly how RELOAD works.
//
// WHY THIS IS NOT JUST AN EXTRA MOV. The two segments are only forced apart
// when they must be. If the colourer can give both the same colour, its bias
// machinery does so and the COPY collapses to a self-move that RegRewrite
// deletes -- the split costs nothing. It survives as a real `mov` precisely in
// the case that motivates it: the pre-call segment takes a volatile and the
// crossing segment a callee-saved seat. A `mov` in place of a spill/reload pair
// trades two memory accesses for one register move.
//
// WHAT IT CANNOT DO: splitting does NOT reduce how many values cross a call. If
// 20 cross and 8 seats exist, 12 crossing segments still need memory. What
// changes is the SCOPE of the constraint and hence what the rest of the range
// may use. On a kernel whose pressure is at the cap for reasons unrelated to
// calls (matmul), expect nothing: the binding constraint there is TOTAL
// PRESSURE, not placement.
//
// Default OFF (`PHORM_SPLIT_AT_CALL`). Off, the pass does not run at all.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstddef>
#include <cstdint>


struct CallSplitStats {
    size_t copiesInserted = 0;   // `v = COPY v` pairs placed before a call
    size_t vregsSplit = 0;       // distinct vregs given a second def
    uint32_t phisInserted = 0;   // phis reconstruction had to place
    uint32_t freshNames = 0;     // fresh SSA names minted by the rename
};

// Split the live range of every GPR value live across a full-clobber call, then
// re-establish SSA. Mutates `cfg` (inserts COPYs and phis, rewrites names) and
// advances `Function::frameMaxValueId`. Updates `Function::paramVirtRegs` /
// `hiddenRetPtrVReg` when a split renames a value that arrives via the ABI.
//
// Returns zeroed stats and leaves `cfg` untouched when nothing is live across a
// call, when the function has no calls, or when the flag is off.
//
// Pre:  the pass must run BEFORE across-call constraints are computed, so that
//       `computeLiveAcrossCall` sees the split ranges rather than the whole ones.
// Post: `am` has been invalidated for `ChangeKind::Instrs` iff a COPY was
//       inserted (no block or edge changes -- phis go into existing blocks).
CallSplitStats applyCallSplits(CFG& cfg, AnalysisManager& am);
