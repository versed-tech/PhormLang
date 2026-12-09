#pragma once

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

// Pre-SSA loop rotation (structural loop inversion).
//
// The structural rotation (guard-hoist + bottom-test latch) as a CFG pass,
// mirroring what LLVM (LoopRotate) and GCC (loop header copying) do -- except
// those run on SSA and need an SSA updater, while Phorm runs this BEFORE
// ssa_construct, so the duplicated header's values are reconciled by SSA
// construction for free (no updater).
//
// Activation: kLoopRotate != 0 (-1 opt-default rotates at >=O2, 1 forces on,
// 0 off). emitLoop emits every top-test loop (while / C-style for / range-for)
// in the FLAT condition-at-top form and marks the header `<prefix>.rotcond`
// (plus &&/|| short-circuit sub-blocks `<label>.rotmemb`); this pass finds those
// markers and rotates them -- the sole structural-rotation path (emitLoop does
// not rotate top-test loops inline). do-while is bottom-test already and is
// never marked.
//
// Surgery per marked header H (only ONE new block created):
//   * Repurpose H in place as the latch: invert its exit Jcc into a
//     continue Jcc to the body, and point its fall-through jmp at the exit.
//     The in-loop back-edge already targets H, so the body becomes the new
//     back-edge target.
//   * Turn H's entry predecessor into the guard: drop its `jmp H`, append a
//     clone of H's test + the exit Jcc (to the exit) + `jmp preheader`.
//   * Create one preheader block (`<prefix>.preheader`): `jmp body` -- the
//     single-successor LICM hoist target.
//
// Preconditions (else the loop is left flat -- still correct, just unrotated):
//   * H ends in [<test...>, cond-Jcc(exit), jmp(body)] with an invertible Jcc.
//   * H's test contains no non-clonable op (CALL / DROP / SWITCH_BR).
//   * H has exactly two predecessors, split cleanly by dominance into the
//     entry pred (not dominated by H) and the back-edge src (dominated by H).
//   * The entry pred's terminator is a plain `jmp H` we can rewrite.
//
// The dedicated loop-exit block (emitLoop's while.after LoopSimplify forwarder)
// is NOT recreated -- correctness holds; nested-while unrolling may be
// marginally less effective.
//
// Returns the number of loops rotated.
size_t rotateLoops(CFG& cfg, AnalysisManager& am);
