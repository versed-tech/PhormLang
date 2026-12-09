#pragma once

// ============================================================================
// FSM dispatch threading -- make the state variable the program counter
// ============================================================================
//
// A state machine assigns its state a CONSTANT on every path and then, next
// iteration, tests that state to decide where to go:
//
//     if.then.b17:  mov  r8d, 2          <- the state is known HERE
//                   jmp  if.end.b5
//     if.end.b5:    inc  r10             <- latch
//                   cmp  r10d, edx
//                   jge  while.exit
//     while.body.b6: movzx r11, byte [rcx+r10]
//                   test r8d, r8d        <- and re-derived HERE
//                   je   <state 0>
//     if.else.b7:   cmp  r8d, 1
//                   je   <state 1>
//     if.else.b8:   cmp  r8d, 2
//                   je   <state 2>       <- three compares to learn what
//                                           b17 already knew
//
// gcc emits NO STATE REGISTER for this shape: each state is specialized into
// its own region and a transition is a direct jump, so the state lives in the
// program counter. The tell in its output is the loop bound check appearing
// once per state -- it tail-duplicated the latch. Executing the dispatch every
// element costs 2.5x on bench/kernels/branch_shapes.phorm's `state_machine`.
// GCC calls this FSM jump threading (tree-ssa-threadedge, -fsplit-paths); LLVM
// reaches it via JumpThreading through a phi.
//
// WHY POST-RA. Block duplication at the SSA stage gets fresh names from SSA
// reconstruction, which inflate the apparent register pressure: the colorer
// then stops keeping int_alu_mix's PRNG multipliers register-resident and
// reloads them every iteration (+9.1%, where the same transform post-RA gains
// 3.4%). Here the state is a PHYSREG holding a literal constant, so the fact
// survives with no phis at all, and cloning is a verbatim instruction-vector
// copy: no rename, no fresh vregs, no SSA repair, and no way to perturb
// decisions the colorer already made.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

// Returns the number of dispatches threaded. PHORM_FSM_THREAD, default ON.
// CFG-STRUCTURE change: the caller must invalidate.
//
// Two bisect knobs, kept because the one miscompile this pass shipped with was
// found with them and not by reading code: PHORM_FSM_THREAD_FN restricts it to
// one function, PHORM_FSM_THREAD_MAX to the first N rewrites in each.
size_t threadFsmDispatch(CFG& cfg, AnalysisManager& am);
