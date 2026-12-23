#pragma once

// Interprocedural purity inference.
//
// Answers, per CALLEE, "does calling this write memory / read memory / do
// neither", plus the orthogonal "does it always terminate". Opcode purity is a
// per-OPCODE property (`desc(op).is_pure`), which has to call every CALL opaque
// because an opcode cannot see who is being called; this is the per-callee fact
// that the CSE / DCE / LICM consumers need in order to reason across one.
//
// The result lands on `CallableInfo::purity` / `::alwaysTerminates`, whose
// encoding puts the conservative answer at zero -- see the declaration for why
// that matters at the pmod boundary.
//
// `PHORM_PURITY_REPORT=1` prints it.
//
// IR-level, not AST-level: the auto-inliner already walks the AST and could
// produce a bit cheaply, but purity is a statement about memory effects, and
// the IR is where stores, loads, globals
// and calls are actually distinguishable (isMemStore / isMemLoad /
// hasSideEffects already classify them, and the frame-vs-heap distinction that
// decides the whole question is a register question, not a syntactic one).
// Re-deriving it from source shapes would mean a second, weaker model of memory
// that could disagree with the one the consumers use.

#include <inphorm/phys_reg_set.h>

#include <transphorm/callable_registry.h>   // CallableInfo::Purity is a nested enum

#include <string>
#include <vector>

struct IR;
struct Function;

// Compute purity for every function in `ir` that has a body, bottom-up over
// call-graph SCCs. Imported callables with no body here keep the fact they
// arrived with (deserialized from their .pmod) and act as leaves.
//
// Idempotent: re-running on the same IR produces the same answer.
void inferPurity(IR& ir);

// The same inference over `fns` alone -- one call-graph component whose bodies are FINAL (its
// pipeline jobs have all run), every callee outside it a leaf at its current fact, which is final
// too: the flood runs a component only after its callees' components. The result REPLACES the
// facts rather than meeting them with an earlier run's, so a body's facts are those of its final
// body whichever builds ran before; a published payload carries them (inferPurity's monotonic
// publish guards consumers that acted on a pre-pipeline answer, which no caller outside the
// component has: it runs after this).
void inferComponentPurity(const std::vector<Function*>& fns);

// The effect of ONE function's own body, with calls to `self` treated as
// neutral. gcc's `local-pure-const`, which is a separate pass from
// `ipa-pure-const` and runs inside the ordinary per-function pipeline (twice --
// before and after IPA inlining).
//
// It has no call-graph ordering requirement. `inferPurity` is interprocedural,
// so it can only publish once every body is final -- after the per-function
// pipeline, too late for a consumer that IS a pipeline pass -- and a
// pre-pipeline run sees pre-SSA, pre-drop-elaboration IR and infers NEITHER for
// essentially everything. A local answer computed from the IR in front of the
// pass has neither problem.
//
// Treating self-calls as neutral is the SINGLE-NODE case of the optimistic SCC
// seed inferPurity already uses, and it is sound for the same reason: if the
// body is pure once its own recursion is assumed pure, it is pure by induction.
// Non-self callees contribute their published fact, which mid-pipeline is
// accurate for imported callables (it round-tripped through the .pmod) and
// conservatively NEITHER for same-unit ones.
CallableInfo::Purity localBodyPurity(const Function& fn, const CallableInfo* self);

// Why running `fn`'s pipelined body could do more than fill memory its caller hands it, or
// empty when it cannot: it terminates, cannot fault, reads only its arguments and that
// memory, writes nothing else, and calls nothing but `mayCall` (which the caller asks
// about separately; null allows no call). Then a compile-time call with constant arguments
// gives the bytes a run-time one would. `handedOver`: the registers holding that memory's
// addresses at entry (a hidden result pointer, a struct argument passed by address). What
// `fn` calls must be pipelined too.
std::string whyNotConfined(const Function& fn, PhysRegSet handedOver, const CallableInfo* mayCall);
