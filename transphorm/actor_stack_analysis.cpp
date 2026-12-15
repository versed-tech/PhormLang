#include <transphorm/actor_stack_analysis.h>

#include <transphorm/actor_charging.h>   // isChargingName, plainOfChargingName
#include <transphorm/callable_registry.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>
#include <transphorm/stack_summary.h>
#include <transphorm/type_info.h>

#include <transphorm/cfg/cfg_debug.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <unordered_set>

// A node's contribution is the prologue geometry accessor, NOT raw stackSize.
// GPR callee-saves are PUSHed above the alloc region and are not in stackSize,
// and RBP-omission is the -O1/-O2 default so there is often no `push rbp` at
// all. returnAddrOffsetFromRsp() is documented in ir_core.h as THE single
// source of truth here, uniform across FRAMED and FRAMELESS; the +8 is the
// return address the caller's CALL pushed.
//
// Deriving from that accessor rather than a parallel constant is what keeps
// this analysis in agreement with crash_diagnostics' Phorm stack walker and
// the SEH prologue in jit_unwind.cpp, which are defined against the same
// quantity.
static size_t frameBytes(const Function* f) {
    return f->returnAddrOffsetFromRsp() + 8;
}

// Above this many signature-matched candidates, an indirect call's widened max
// is over-approximate enough that it should not be stated as fact: the bound is
// still computed, and the finding's severity should be capped at a warning.
//
// NOT WIRED UP YET -- nothing reads this, and no severity cap exists. Kept
// because it records the intended threshold; `maybe_unused` because clang's
// -Wunused-const-variable is an error in the Linux build and MSVC does not
// warn, so an unused constant here breaks one platform only.
[[maybe_unused]] static constexpr size_t kIndirectWidenLimit = 32;

struct StackEdge {
    int  callee  = -1;
    bool widened = false;   // came from indirect-call signature widening
};

struct StackNode {
    Function* fn = nullptr;
    std::vector<StackEdge> callees;
    // A call to something with no Phorm body: extern / intrinsic / native.
    // Its frame is NOT counted -- see the note in buildGraph.
    bool callsExtern = false;
    // The first direct call to a Phorm function whose body is not in this IR (at a module's
    // compile, a function of a module it imports) and that has no stack summary. Not counted.
    ISymbol unlinkedCallee;
    // Its calls into functions whose bodies are not here but whose module summarised them
    // (StackSummary): the deepest such summary and its callee, counted as a callee's would be,
    // and the first one with no bound.
    size_t importedBytes = 0;
    ISymbol importedVia;
    ISymbol importedUnbounded;
};

enum class Colour { White, Grey, Black };

struct NodeResult {
    size_t maxBytes = 0;
    ActorStackUnbounded unbounded = ActorStackUnbounded::No;
    int  cause      = -1;      // the node the recursion re-entered, when unbounded
    ISymbol causeImported;     // or, at -1, the other module's function whose summary is unbounded
    int  bestSucc   = -1;
    bool viaWidened = false;   // chosen path crosses a widened indirect edge
    bool viaExtern  = false;   // chosen path calls something with no body
    ISymbol viaUnlinked;       // chosen path calls a body not in this IR: the first such callee
    ISymbol viaImported;       // chosen path ends in another module's summarised function
};

// Resolve a CALL's callee to a Function, or null, through linkedFunction() --
// see its declaration for what reading the wrong union arm costs.
static Function* calleeOf(const Instruction& in) {
    return linkedFunction(in.callTarget);
}

// Every function whose parameter types match this indirect call site's
// argument types. The signature is the only thing the call site knows about
// its target, so it is the only sound widening key.
//
// Deliberately NOT "give up and call the actor unbounded". The candidate
// bodies and their frame sizes are sitting right here in the IR: refusing to
// look at them turns a computable bound into a shrug, and the shrug is the
// dangerous answer -- an author reads "we cannot tell", ships it, and the
// actor overflows on whichever candidate was the big one.
// Two filters beyond the signature, and BOTH are load-bearing:
//
//   - address-taken. A function pointer can only hold the address of a
//     function whose address was taken somewhere, so anything never appearing
//     in a FUNC_ADDR is not a candidate.
//   - not an actor. An actor body is entered by the scheduler through the
//     spawn path, never called through a user function pointer -- and it does
//     NOT fall out of the address-taken filter, because `spawn` emits a
//     FUNC_ADDR for it.
//
// Without the actor filter this would match the ACTOR ITSELF (params `[int]` for
// both), producing a self-edge and reporting the actor as recursive. Note the call site carries argument types
// but no return type (call_indirect never records one; stampCallReturnCanon
// stamps a WIDTH, not a type), so the signature key is params-only and stays
// loose on the return.
static void widenIndirect(const Instruction& in,
                          const std::vector<StackNode>& nodes,
                          const std::unordered_set<const CallableInfo*>& addressTaken,
                          std::vector<int>& out) {
    for (size_t i = 0; i < nodes.size(); ++i) {
        const Function* f = nodes[i].fn;
        if (f->isActor()) continue;
        if (!addressTaken.count(f->callable)) continue;
        if (f->params.size() != in.callArgTypes.size()) continue;
        bool same = true;
        for (size_t k = 0; k < f->params.size(); ++k) {
            if (f->params[k].second != in.callArgTypes[k]) { same = false; break; }
        }
        if (same) out.push_back(static_cast<int>(i));
    }
}

// The stack summary a call to `ci` is priced at. A module's actor code calls the charging version
// of an imported function (`f$actor`), and that version is built only at the program's link, after
// the module's compile: until then it has no summary of its own, and it is priced at its plain
// function's. The two have one call graph (a charging version is the same body with reduction
// checks), so the plain summary's recursion verdict is the charging version's; its bytes leave out
// what the checks add to each frame.
static StackSummary summaryOf(const CallableInfo* ci, const CallableRegistry& callables) {
    if (!ci) return StackSummary{};
    if (ci->stackSummary.known || !isChargingName(ci->mangledName)) return ci->stackSummary;
    const CallableInfo* plain = callables.get(plainOfChargingName(ci->mangledName), ci->module);
    return plain ? plain->stackSummary : StackSummary{};
}

static std::vector<StackNode> buildGraph(IR& ir,
                                         std::unordered_map<const Function*, int>& index) {
    std::vector<StackNode> nodes;
    nodes.reserve(ir.functions.size());
    for (auto& f : ir.functions) {
        if (!f) continue;
        index[f.get()] = static_cast<int>(nodes.size());
        StackNode n;
        n.fn = f.get();
        nodes.push_back(std::move(n));
    }

    // Every function whose address is taken anywhere in the program. Collected
    // in a full pass first because an indirect call in the first function may
    // target one whose address is taken in the last.
    std::unordered_set<const CallableInfo*> addressTaken;
    for (const auto& n : nodes) {
        for (auto& blk : n.fn->blocks) {
            if (!blk) continue;
            for (const auto& in : blk->instructions)
                if (in.op == OpRegistry::FUNC_ADDR) addressTaken.insert(callTargetOf(in, ir.callables));
        }
    }

    for (auto& n : nodes) {
        std::vector<int> seen;
        auto addEdge = [&](int to, bool widened) {
            if (std::find(seen.begin(), seen.end(), to) != seen.end()) return;
            seen.push_back(to);
            n.callees.push_back({to, widened});
        };
        // A call the bound cannot follow into (its body is not in this IR): priced at its
        // module's summary when it has one, else named on the finding as not counted.
        auto unfollowed = [&](const CallableInfo* ci, ISymbol name) {
            const StackSummary s = summaryOf(ci, ir.callables);
            if (!s.known) {
                if (n.unlinkedCallee.empty()) n.unlinkedCallee = name;
            } else if (s.unbounded) {
                if (n.importedUnbounded.empty()) n.importedUnbounded = name;
            } else if (s.bytes > n.importedBytes) {
                n.importedBytes = s.bytes;
                n.importedVia = name;
            }
        };

        for (auto& blk : n.fn->blocks) {
            if (!blk) continue;
            for (const auto& in : blk->instructions) {
                if (in.op == OpRegistry::CALL_INDIRECT) {
                    std::vector<int> cands;
                    widenIndirect(in, nodes, addressTaken, cands);
                    // An empty candidate set means nothing with this signature
                    // exists to be called, so the edge contributes nothing.
                    // A set over the limit still contributes its max; the
                    // finding's severity is MEANT to be capped instead
                    // (kIndirectWidenLimit) -- that cap is not implemented yet.
                    for (int c : cands) addEdge(c, /*widened=*/true);
                    continue;
                }

                Function* callee = nullptr;
                if (in.op == OpRegistry::CALL) {
                    callee = calleeOf(in);
                    // A direct CALL that resolves to no Phorm body is an
                    // extern / intrinsic / native.
                    //
                    // It contributes 0, and that is a KNOWN UNDER-ESTIMATE, not
                    // a free pass: such a call does NOT switch to a stack of its
                    // own. The marshal stub pushes overflow args onto the real
                    // stack and calls, and a JIT'd actor calling an extern
                    // directly is a plain `call` -- either way the callee's frame
                    // lands on the ACTOR'S FIBER STACK like any other. An actor
                    // calling printf pays for printf's locals.
                    //
                    // It stays 0 because there is no body to measure: any other
                    // number is invented. Charging a conservative constant would
                    // make every actor that does I/O look near-budget, and
                    // marking it unknown would make nearly every real actor
                    // "unbounded" and gut the analysis. So the bound EXCLUDES
                    // extern frames, and a finding whose path crosses one says
                    // so rather than presenting itself as complete.
                    // Only USER FFI counts here, not every bodyless callee.
                    // INTRINSIC / NATIVE are our own runtime helpers: small,
                    // known, and ours to fix if one is ever deep. Flagging
                    // those too would fire the note on essentially every actor
                    // (__check_preempt alone would do it). An `extern` into a
                    // DLL is the real blind spot -- third-party code we cannot
                    // see or bound.
                    if (in.callTarget &&
                        in.callTarget->kind == CallableInfo::ImplKind::EXTERN)
                        n.callsExtern = true;
                } else {
                    continue;
                }
                if (!callee) {
                    // A Phorm function the bound cannot follow into: at a module's compile,
                    // one of an imported module, whose body is not linked in.
                    if (in.op == OpRegistry::CALL &&
                        (!in.callTarget || in.callTarget->kind == CallableInfo::ImplKind::FUNCTION)) {
                        CFG_DEBUG_PRINT("ActorStack", "  unfollowed CALL in %s -> %s (callTarget=%p)\n",
                                        n.fn->name.c_str(), in.funcName.c_str(),
                                        static_cast<const void*>(in.callTarget));
                        unfollowed(in.callTarget, in.funcName);
                    }
                    continue;
                }
                auto it = index.find(callee);
                if (it == index.end()) {   // body not linked into this IR
                    CFG_DEBUG_PRINT("ActorStack", "  unlinked callee in %s -> %s\n",
                                    n.fn->name.c_str(), callee->name.c_str());
                    unfollowed(callee->callable, callee->name);
                    continue;
                }
                addEdge(it->second, /*widened=*/false);
            }
        }
    }
    return nodes;
}

// Memoized DFS for the maximum frame sum from each node.
//
// Memoizing a result reached while an ancestor was GREY is safe here, which is
// worth stating because it is the classic trap: if X can reach a GREY
// ancestor, then a path ancestor -> ... -> X -> ... -> ancestor exists, so X is
// in that cycle and genuinely recursive in EVERY context, not just this one.
// That is why plain colour marking suffices and Tarjan SCC is not needed.
static const NodeResult& maxFrom(int idx,
                                 std::vector<StackNode>& nodes,
                                 std::vector<Colour>& colour,
                                 std::vector<NodeResult>& memo) {
    if (colour[idx] == Colour::Black) return memo[idx];
    if (colour[idx] == Colour::Grey) {
        memo[idx].unbounded = ActorStackUnbounded::Recursion;
        memo[idx].cause = idx;
        return memo[idx];
    }

    colour[idx] = Colour::Grey;
    NodeResult r;
    r.viaExtern = nodes[idx].callsExtern;
    r.viaUnlinked = nodes[idx].unlinkedCallee;
    for (const StackEdge& e : nodes[idx].callees) {
        const NodeResult sub = maxFrom(e.callee, nodes, colour, memo);
        if (sub.unbounded != ActorStackUnbounded::No) {
            if (r.unbounded == ActorStackUnbounded::No) {
                r.unbounded = sub.unbounded;
                r.cause = sub.cause;
                r.causeImported = sub.causeImported;
            }
            continue;
        }
        if (sub.maxBytes > r.maxBytes) {
            r.maxBytes   = sub.maxBytes;
            r.bestSucc   = e.callee;
            // Only the CHOSEN path's provenance matters: the bound is a max, so
            // a widened or extern-crossing branch that lost contributes nothing
            // to the number being reported.
            r.viaWidened = e.widened || sub.viaWidened;
            r.viaExtern  = nodes[idx].callsExtern || sub.viaExtern;
            r.viaUnlinked = !nodes[idx].unlinkedCallee.empty() ? nodes[idx].unlinkedCallee : sub.viaUnlinked;
            r.viaImported = sub.viaImported;
        }
    }
    // A call into another module's function counts its summary as a callee's result: a summary
    // without a bound makes this node unbounded too (its cause is in that module).
    const StackNode& node = nodes[idx];
    if (!node.importedUnbounded.empty() && r.unbounded == ActorStackUnbounded::No) {
        r.unbounded = ActorStackUnbounded::Recursion;
        r.cause = -1;
        r.causeImported = node.importedUnbounded;
    }
    if (node.importedBytes > r.maxBytes) {
        r.maxBytes    = node.importedBytes;
        r.bestSucc    = -1;
        r.viaWidened  = false;
        r.viaExtern   = node.callsExtern;
        r.viaUnlinked = node.unlinkedCallee;
        r.viaImported = node.importedVia;
    }
    r.maxBytes += frameBytes(nodes[idx].fn);
    colour[idx] = Colour::Black;
    memo[idx] = r;
    return memo[idx];
}

// Requested budget in bytes for `actor`. The runtime rounds UP to a power of
// two, so the real stack can exceed this -- analysing the REQUESTED value is
// the conservative direction (we may warn where the rounded stack would have
// fit, never the reverse).
static size_t budgetBytesFor(IR& ir, const Function* actor) {
    static const int flagKb = kActorStackKb.asInt();
    const int defaultKb = flagKb > 0 ? flagKb : 16;   // -1 = runtime default of 16 KB
    return static_cast<size_t>(ir.spawnStackKBOf(actor, defaultKb)) * 1024u;
}

// A program's own code: a function its source defines, which has no module. A generic the
// program specializes is homed at its template's module, and counts as that module's code.
static bool isProgramCode(const Function* f) { return f->module.empty(); }

// Whether program code is on the recursion cycle through `cause`: the nodes `cause` reaches that
// reach it back.
static bool cycleHasProgramCode(const std::vector<StackNode>& nodes, int cause) {
    std::vector<std::vector<int>> callers(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i)
        for (const StackEdge& e : nodes[i].callees) callers[e.callee].push_back(static_cast<int>(i));
    auto reached = [&](auto next) {
        std::vector<char> seen(nodes.size(), 0);
        std::vector<int> work{cause};
        seen[cause] = 1;
        while (!work.empty()) {
            const int i = work.back();
            work.pop_back();
            next(i, [&](int to) {
                if (!seen[to]) { seen[to] = 1; work.push_back(to); }
            });
        }
        return seen;
    };
    const std::vector<char> forward = reached([&](int i, auto visit) {
        for (const StackEdge& e : nodes[i].callees) visit(e.callee);
    });
    const std::vector<char> backward = reached([&](int i, auto visit) {
        for (int c : callers[i]) visit(c);
    });
    for (size_t i = 0; i < nodes.size(); ++i)
        if (forward[i] && backward[i] && isProgramCode(nodes[i].fn)) return true;
    return false;
}

// Whether a program's build reports the finding for `actor`: see analyzeActorStacks.
static bool programTakesPart(const IR& ir, const std::vector<StackNode>& nodes, int actor,
                             const NodeResult& r, const std::vector<int>& path) {
    if (isProgramCode(nodes[actor].fn)) return true;
    if (ir.actorSpawnStackKB.count(nodes[actor].fn->name)) return true;   // it spawns the actor
    // A recursion in another module's code (its summary has no bound) has no program code on it.
    if (r.unbounded != ActorStackUnbounded::No) return r.cause >= 0 && cycleHasProgramCode(nodes, r.cause);
    for (int i : path)
        if (isProgramCode(nodes[i].fn)) return true;
    return false;
}

std::vector<ActorStackFinding> analyzeActorStacks(IR& ir, ActorStackScope scope) {
    std::vector<ActorStackFinding> findings;

    std::unordered_map<const Function*, int> index;
    std::vector<StackNode> nodes = buildGraph(ir, index);
    if (nodes.empty()) return findings;

    std::vector<Colour> colour(nodes.size(), Colour::White);
    std::vector<NodeResult> memo(nodes.size());

    for (size_t i = 0; i < nodes.size(); ++i) {
        if (!nodes[i].fn->isActor()) continue;

        // Each entry gets a clean colouring: a GREY-reached result recorded for
        // one entry's walk must not leak into another's.
        std::fill(colour.begin(), colour.end(), Colour::White);
        std::fill(memo.begin(), memo.end(), NodeResult{});

        const NodeResult r = maxFrom(static_cast<int>(i), nodes, colour, memo);

        ActorStackFinding f;
        f.actor       = nodes[i].fn->name;
        f.budgetBytes = budgetBytesFor(ir, nodes[i].fn);
        f.budgetAssumed = scope == ActorStackScope::Module && !ir.actorSpawnStackKB.count(nodes[i].fn->name);
        f.boundBytes  = r.maxBytes;
        f.unbounded   = r.unbounded;
        f.cause       = r.cause >= 0 ? nodes[r.cause].fn->name : r.causeImported;
        f.causeImported = r.cause < 0 && !r.causeImported.empty();
        f.viaWidened  = r.viaWidened;
        f.viaExtern   = r.viaExtern;
        f.unlinkedCallee = r.viaUnlinked;

        std::vector<int> path;
        for (int cur = static_cast<int>(i); cur >= 0; cur = memo[cur].bestSucc) {
            path.push_back(cur);
            f.path.push_back({nodes[cur].fn->name, frameBytes(nodes[cur].fn), false});
            if (memo[cur].bestSucc == cur) break;   // defensive
            // The path ends in another module's function: its summary is the last frame.
            if (memo[cur].bestSucc < 0 && !memo[cur].viaImported.empty())
                f.path.push_back({memo[cur].viaImported, nodes[cur].importedBytes, true});
        }
        // Every actor, not just the ones over threshold. A bound BELOW the warn
        // line is the case that needs looking at when an actor overflows anyway:
        // silence here is indistinguishable from "the analysis never ran", and
        // the two have completely different fixes.
        CFG_DEBUG_PRINT("ActorStack",
            "%s: bound %zu B vs budget %zu B (warn > %zu B) callees=%zu "
            "unbounded=%d viaExtern=%d viaWidened=%d path=%zu\n",
            f.actor.c_str(), f.boundBytes, f.budgetBytes, f.budgetBytes / 2,
            nodes[i].callees.size(), (int)f.unbounded, (int)f.viaExtern,
            (int)f.viaWidened, f.path.size());
        for (const auto& fr : f.path)
            CFG_DEBUG_PRINT("ActorStack", "    %s  %zu B\n", fr.name.c_str(), fr.bytes);
        if (scope == ActorStackScope::Program &&
            !programTakesPart(ir, nodes, static_cast<int>(i), r, path)) {
            CFG_DEBUG_PRINT("ActorStack", "  %s: module code only, reported at its module's compile\n",
                            f.actor.c_str());
            continue;
        }
        findings.push_back(std::move(f));
    }
    return findings;
}

void recordStackSummaries(IR& ir, ISymbol module) {
    std::unordered_map<const Function*, int> index;
    std::vector<StackNode> nodes = buildGraph(ir, index);
    // One walk for every function: a memoized result does not depend on the walk that reached
    // it (see maxFrom), so no entry needs a clean colouring of its own.
    std::vector<Colour> colour(nodes.size(), Colour::White);
    std::vector<NodeResult> memo(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        const Function* fn = nodes[i].fn;
        if (fn->imported || !fn->callable || fn->callable->module != module) continue;
        const NodeResult& r = maxFrom(static_cast<int>(i), nodes, colour, memo);
        StackSummary s;
        s.known = true;
        s.unbounded = r.unbounded != ActorStackUnbounded::No;
        s.bytes = s.unbounded ? 0 : static_cast<uint32_t>(r.maxBytes);
        fn->callable->stackSummary = s;
        CFG_DEBUG_PRINT("ActorStack", "summary %s: %s %u B\n", fn->name.c_str(),
                        s.unbounded ? "unbounded" : "bound", s.bytes);
    }
}

// The report for one finding, or "" when it is under the warning line. Sets `isError`.
static std::string findingReport(const ActorStackFinding& f, bool& isError) {
    isError = false;
    const std::string actor = f.actor.c_str();
    const std::string budgetKb = std::to_string(f.budgetBytes / 1024);
    if (f.unbounded != ActorStackUnbounded::No) {
        // Only recursion reaches here -- an indirect call is widened to
        // its signature-matched candidates rather than giving up. The note
        // below is recursion-specific and would be nonsense on anything else.
        return "warning: actor " + actor + " (" + budgetKb + " KB stack) has no static stack bound: "
               "recursion via " + (f.cause.empty() ? std::string("?") : f.cause.c_str()) +
               (f.causeImported ? ", of another module, which recorded it as having none" : "") + "\n"
               "  note: every function on the cycle passes the runtime stack guard at entry\n"
               "        (phorm_actor_check_preempt), so an overflow ends the actor with\n"
               "        StackOverflow, not the process\n";
    }
    if (f.boundBytes <= f.budgetBytes / 2) return "";

    // A widened indirect edge means the max is over the whole
    // signature-matched candidate set, which may include callees this
    // program can never actually reach through that pointer. Real enough to
    // report, not certain enough to call an error.
    isError = f.boundBytes > f.budgetBytes && !f.viaWidened && !f.budgetAssumed;
    std::string out = std::string(isError ? "error" : "warning") + ": actor " + actor + " (" + budgetKb +
                      " KB stack) reaches " + std::to_string(f.boundBytes) + " B along this path:\n";
    size_t depth = 0;
    for (const auto& fr : f.path) {
        out += "  " + std::string(depth * 2, ' ') + fr.name.c_str() + "  " + std::to_string(fr.bytes) + " B" +
               (fr.summarized ? " (its module's bound, its calls included)" : "") + "\n";
        ++depth;
    }
    out += "  total = " + std::to_string(f.boundBytes) + " B " + (f.boundBytes > f.budgetBytes ? ">" : "<=") +
           " " + std::to_string(f.budgetBytes) + " B budget\n";
    if (f.viaWidened)
        out += "  note: this path goes through an indirect call, widened to every\n"
               "        function matching its signature -- the real target may be smaller\n";
    if (f.viaExtern)
        out += "  note: this path makes an extern (FFI) call. That frame runs on the\n"
               "        ACTOR'S fiber stack but has no body to measure, so real usage is\n"
               "        HIGHER than the total above\n";
    if (!f.unlinkedCallee.empty())
        out += std::string("  note: this path calls ") + f.unlinkedCallee.c_str() +
               ", of another module, whose frames are not counted\n"
               "        here, so real usage is HIGHER than the total above\n";
    out += "  hint: heap-allocate the largest local on that path, or give the actor a\n"
           "        bigger stack with spawn<N>(...)\n";
    return out;
}

bool reportActorStackFindings(const std::vector<ActorStackFinding>& findings) {
    // One write: module compiles run their tails concurrently, and a report written piecemeal
    // would interleave with another module's.
    bool anyError = false;
    std::string out;
    for (const auto& f : findings) {
        bool isError = false;
        out += findingReport(f, isError);
        anyError = anyError || isError;
    }
    if (!out.empty()) std::fwrite(out.data(), 1, out.size(), stderr);
    return anyError;
}
