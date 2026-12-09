#pragma once

// ============================================================================
// BlockLayout -- basic-block placement (code layout) pass.
// ============================================================================
//
// Reorders `Function::blocks` (the emission order; the JIT and interpreter
// both iterate it) to control fall-through and I-cache locality.
//
// Pipeline ordering: the FINAL transform, after FrameFinalize. Frame slots
// are already resolved (order-independent) and the JIT emitter re-derives
// fall-through (it elides a JMP whose target is the next reachable block,
// jit_emitter.cpp), so a pure reorder of `Function::blocks` is all that's
// needed — no jump instructions are touched.
//
// Correctness: safe because every block ends in an explicit unconditional
// terminator (CFG::rebuildEdges drops anything past the first
// X86_JMP/X86_RET/RETURN; a conditional block is `[..., Jcc A, X86_JMP B]`).
// All edges are therefore explicit in the IR; reordering only changes which
// JMP-to-next the emitter elides. The pass asserts this invariant and bails
// (leaves the order untouched) for any function that violates it.
//
// DEFAULT: the pass is ON -- `mbpchain` (chain_placement.cpp) + innermost-loop
// alignment (`PHORM_LOOP_ALIGN` default on). Set `PHORM_BB_LAYOUT=0` (or `off`)
// and/or `PHORM_LOOP_ALIGN=0` to disable for A/B or debugging.
//
// strategies (env PHORM_BB_LAYOUT):
//   unset       -> DEFAULT: mbpchain (+ innermost-loop align)
//   mbpchain    -> chains grown from each loop and then the entry (chain_placement.h)
//   0 / off     -> pass does not run (bit-identical to no pass)
//   1 / identity-> runs, produces the current order (no-op; validates the
//                  plumbing + safety + the entry-first invariant)
//   reverse     -> stress test: entry first, the rest reversed. A legal but
//                  maximally-different layout used to prove the emitter and
//                  everything downstream handle an arbitrary block order
//                  with no miscompile. Not a shipping strategy.
//   greedy      -> greedy probability-driven fall-through trace (LLVM-base /
//                  Pettis-Hansen core) over a BranchProbability seam. Big win
//                  on branchy code (SHA-1 -18%), but strands loop back-edges
//                  as bottom trampolines → regresses deep loop nests
//                  (matmul tiled +6%). `PHORM_BP_LOOP` toggles the loop
//                  heuristic, which is INERT for greedy (the fall-through
//                  tie-break already keeps loop bodies contiguous).
//   exttsp      -> ext-TSP (Newell & Pupyrev 2020; LLVM MachineBlockPlacement
//                  / BOLT model). Scores a layout GLOBALLY over all weighted
//                  edges and merges chains to maximise it, so hot back-edges
//                  stay short instead of being deferred — fixing the greedy
//                  loop-nest regression. Edge weight = freq(src)*P(src->dst)
//                  with freq = FREQ_BASE^loopDepth and the loop-aware branch
//                  probability (here the probability VALUES matter, so the
//                  loop heuristic is always on for this strategy).
//
// The reorder mechanism + safety guard are the reusable spine shared by every
// strategy; only the order-producing function differs.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstddef>

struct Function;

// May block `y`, reached over an edge of frequency `edge`, be copied onto that edge at layout?
// Null when it may, else why not. `predsLeft` is y's predecessor count as the CFG stands after
// earlier copies; `bytes` receives y's size. Shared by the copy-on-connect and jmp-tail copies.
const char* copyBbRefusal(const Function& fn, const CFGBlock* y, size_t predsLeft, double edge,
                          size_t& bytes);

struct BlockLayout {
    // Reorders cfg.function->blocks per PHORM_BB_LAYOUT. Returns true iff the
    // order changed. `am` is used (greedy strategy) to recompute Loop analysis
    // for the branch-probability heuristics after the internal rebuildEdges.
    static bool run(CFG& cfg, AnalysisManager& am);
};
