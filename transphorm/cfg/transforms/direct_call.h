#pragma once

// ============================================================================
// Direct calls -- an indirect call whose target is one known function.
// ============================================================================
//
// `apply(leaf, x)` with `apply` inlined, or a local function pointer bound to a name,
// leaves `v = FUNC_ADDR leaf ... CALL_INDIRECT v`: a dispatch-table load per call and the
// id held in a register, for a callee known where the call is. The call becomes a CALL
// to that function, which every later pass then reads as one (the per-callee clobber
// set, purity, tail calls, tail recursion). LLVM does this in InstCombine (a call
// through a constant function pointer), gcc in its indirect-call folding.
//
// Runs on SSA, where the callee operand has one def.

#include <cstddef>

struct CFG;
class TypeRegistry;

// Rewrites every CALL_INDIRECT in `cfg` whose callee operand is, through value copies, the
// FUNC_ADDR of a function with a body. Returns how many.
//
// Actor code's indirect call (FLAG_ACTOR_DISPATCH) calls the function's charging version
// when it has one, which is what the dispatch maps the id to. Left indirect: a target with
// no body here (an extern, a foreign pointer's slot), and a call whose result is an owned
// value in a register, which drop elaboration tracks for a direct call only.
size_t directKnownCalls(CFG& cfg, TypeRegistry& types);
