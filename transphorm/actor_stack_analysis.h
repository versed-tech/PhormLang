#pragma once

// Compile-time actor stack budget analysis.
//
// Detects when an actor's worst-case stack footprint along any call path
// exceeds its fiber stack budget, and reports the path that blew it. Catches
// the silent SEGV / corruption class you otherwise discover only when an
// actor's deepest input pattern overflows at runtime.
//
// This is the STATIC half of a guard that already exists.
// phorm_actor_check_preempt stamps ExitReason::StackOverflow when RSP nears
// the guard page, but that check is emitted only at loop heads (an actor's and
// its actor-reachable callees'), so a loop-free recursive chain reaches no
// check anywhere. For that shape the "unbounded" finding below is the only
// warning an author ever gets.
//
// Whole-program, over the linked IR: NOT a per-function CFG analysis, which is
// why it lives here rather than under cfg/analyses/ (those are AnalysisManager
// -driven and per-function). Must run after every function is pipelined --
// frame sizes are only final post-regalloc, and the __frame_dtor_ siblings
// that contribute to the budget are synthesized in the backend tail.

#include <transphorm/ir_core.h>

#include <cstddef>
#include <vector>

// One frame on the worst-case path.
struct ActorStackFrame {
    ISymbol name;
    size_t  bytes = 0;
    // A function of another module, priced at the deepest stack its module recorded for it
    // (StackSummary): `bytes` is that whole bound, its frame and its calls'.
    bool summarized = false;
};

// Why a bound could not be computed. Only recursion reaches this now: an
// indirect call is widened to the functions matching its signature and
// contributes their max, rather than defeating the analysis.
enum class ActorStackUnbounded {
    No,
    Recursion,       // the path re-enters a function already on the stack
};

struct ActorStackFinding {
    ISymbol actor;
    size_t  budgetBytes = 0;
    size_t  boundBytes  = 0;   // worst-case total; meaningless when unbounded
    ActorStackUnbounded unbounded = ActorStackUnbounded::No;
    ISymbol cause;             // the function that made it unbounded
    bool causeImported = false;   // `cause` is another module's, whose summary has no bound
    std::vector<ActorStackFrame> path;   // worst path, actor entry first

    // The reported path crosses an indirect call widened to every
    // signature-matched candidate, so the max may include a callee this
    // program never reaches through that pointer. Caps severity at a warning.
    bool viaWidened = false;

    // `budgetBytes` is the default stack ASSUMED for an actor this compile never spawns: a
    // module compiled alone whose spawns are its importers'. Over it is a warning; the importer's
    // build, which sees the spawn, is where it can be an error.
    bool budgetAssumed = false;

    // The reported path calls something with no Phorm body. Those frames run
    // on the actor's fiber stack but cannot be measured, so boundBytes is an
    // UNDER-estimate on this path.
    bool viaExtern = false;

    // The reported path calls a Phorm function whose body is not in this IR (at a module's
    // compile, a function of a module it imports) and whose module recorded no stack summary
    // for it. Not counted, so boundBytes is an UNDER-estimate on this path; the first such
    // callee is named. A callee WITH a summary is counted at it, as a summarized frame.
    ISymbol unlinkedCallee;

    bool overBudget() const {
        return unbounded == ActorStackUnbounded::No && boundBytes > budgetBytes;
    }

    // Known blind spots in `boundBytes`, both in the UNDER-counting direction:
    //   - extern / intrinsic frames (no body to measure) -- see viaExtern
    //   - a callee whose body is not linked into this IR -- see unlinkedCallee
    // and one OVER-counting direction: a widened indirect call. The bound is
    // therefore an estimate to act on, not a guarantee.
};

// Which compile is asking, and so which findings are its to report. A finding is reported by the
// compile whose code it is about, as a C compiler warns where a file is compiled, not where its
// header is included: a module's compile reports its own actors, and a program's build only the
// findings its own code takes part in (see analyzeActorStacks).
enum class ActorStackScope {
    Module,    // a module's own compile: every actor in its IR
    Program,   // a program's build: only findings its own code takes part in
};

// Analyse every actor entry in `ir`. Returns one finding per actor the scope reports. A program
// takes part in a finding when the actor is its own, when it spawns the actor (its spawn sets the
// budget), when its code is on the reported path, or when its code is on the recursion cycle that
// leaves the actor unbounded. Anything else is about a module's code alone, and was reported when
// that module was compiled.
std::vector<ActorStackFinding> analyzeActorStacks(IR& ir, ActorStackScope scope);

// At a module's compile: the deepest stack each of `module`'s own functions reaches, recorded on
// its callable (CallableInfo::stackSummary) for the module image, so that a dependent's analysis
// prices a call into the function where it cannot follow the body (GNATstack's per-unit
// summaries). Only `module`'s functions are written: a specialization homed at another module is
// that module's to summarise.
void recordStackSummaries(IR& ir, ISymbol module);

// Print findings. Returns true if any actor is over budget (an error).
bool reportActorStackFindings(const std::vector<ActorStackFinding>& findings);
