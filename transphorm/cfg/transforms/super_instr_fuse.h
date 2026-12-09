#pragma once

// ============================================================================
// Super-instruction fusion -- interpreter dispatch optimisation
// ============================================================================
//
// The interpreter runs faster when consecutive primitive ops that always
// appear together are fused into one super-instruction : the dispatch
// loop handles two-or-three primitives in a single switch-case step
// instead of taking the dispatch overhead twice. The four fusions :
//
//   PUSH RBP + MOV RBP, RSP + ALLOC_LOCALS  ->  ENTER_FRAME
//   MOV RSP, RBP + POP RBP + X86_RET        ->  LEAVE_FRAME
//   CMP_RI + Jcc                            ->  CMP_RI_J{cc}
//   TEST_RR + JE/JNE                        ->  TEST_RR_J{E,NE}
//
// These super-instructions exist solely as an interpreter-dispatch
// optimisation. They MUST NOT appear in IR that the JIT byte emitter
// will consume -- `jit_emitter_self.cpp` carries no decomposition
// path for them (and shouldn't ; decomposing an interpreter-side
// optimisation in the assembly emitter is a layering inversion).
// Fusing inside the peephole pass when the JIT is off would couple
// that pass to JIT mode and make cached pmod IR depend on the mode it
// was written under: a pmod written under the interpreter would carry
// fused ops into a JIT run.
//
// So the fusion lives next to the interpreter. The CFG pipeline never
// produces fused IR ; pmods are written pre-fusion (canonical primitive
// form) and are JIT-invariant ; the JIT byte emitter consumes the
// primitive contract ; only the interpreter, just before its dispatch
// loop starts, mutates the live IR into the fused form for its own speed.
//
// `fuseSuperInstructions(IR&)` is the standalone pass. Operates on
// every function's every block in place. Idempotent -- re-running on
// already-fused IR is a no-op. Returns true iff any fusion happened.

#include <inphorm/ir_ops.h>   // Op enum

struct IR;

bool fuseSuperInstructions(IR& ir);

// Translate a primitive Jcc op to its fused CMP_RI_J{cc} counterpart.
// Returns OpRegistry::NOP for Jccs without a fused form.
Op   mapCmpRiJcc(Op jccOp);
