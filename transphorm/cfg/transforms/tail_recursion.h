#pragma once

// ============================================================================
// Tail-Recursion Elimination (self-recursion -> loop).
// ============================================================================
//
// Rewrites a function that ends by calling ITSELF into a loop, so the recursion
// stops consuming a stack frame per level:
//
//     f(a, b):                        f(a, b):
//       entry:  <prologue>              entry:  <prologue> ; jmp header
//               ...                     header: a' = phi(a, a2)
//       tail:   call f(a2, b2)                  b' = phi(b, b2)
//               ret <its result>                ...
//                                       tail:   jmp header
//
// This is NOT what tail_call_lower does. That pass turns the call into a
// sibcall -- it removes the call/ret pair but jumps to the FUNCTION ENTRY, so
// the frame is torn down and immediately rebuilt (~8 instructions per level).
// A loop keeps the frame. The two are complementary: whatever TRE declines,
// tail_call_lower still gets a chance at later.
//
// WHY IT LIVES IN THE SSA PIPELINE. The transform creates a loop with a phi per
// parameter, so it needs phis -- which means it must run on SSA IR, before
// PhiDestruction and long before the frame is finalized. tail_call_lower runs
// post-regalloc where neither is possible. GCC keeps the same split
// (`pass_tail_recursion` restructures the CFG; `pass_tail_calls` only flags a
// sibcall for RTL), and LLVM's TailRecursionElimination is likewise an IR pass.
//
// PLACEMENT: after SSA construction, BEFORE the loop passes. The loop this
// creates is an ordinary loop, so rotation / SCEV / unroll / LICM all get a shot
// at it -- which is where the real payoff is. clang reduces the `tre_sum` kernel
// to a CLOSED FORM by exactly that chain (TRE -> loop -> SCEV exit-value ->
// dead-loop deletion).
//
// Two forms: the PLAIN form, where the self call's result is returned unchanged,
// and the accumulator form -- `return a + m*f(...)` -- which GCC handles with two
// accumulators and clang does not.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

// Rewrite self tail calls in `cfg` into a loop. Returns true if the CFG changed.
// No-op unless the `tre` flag is on. Structural: the caller must invalidate
// ChangeKind::Cfg when this returns true.
bool tailRecursionToLoop(CFG& cfg, AnalysisManager& am);
