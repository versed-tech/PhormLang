#include <transphorm/actor_charging.h>

#include <platphorm/profile_scope.h>

#include <transphorm/body_calls.h>
#include <transphorm/callable_registry.h>
#include <transphorm/ir_access.h>   // InstrAccess::isPreemptCheck
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/irgen.h>
#include <transphorm/op_registry.h>
#include <transphorm/section_bytes.h>

#include <transphorm/cfg/drop_callees.h>   // forEachDropImpliedCallee: the destructors actor code drops
#include <transphorm/cfg/verify.h>   // phorm_verify: verifyPlainBodiesUncharged, the split's kept body

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static constexpr std::string_view kChargingSuffix = "$actor";

ISymbol chargingMangledName(ISymbol mangled) {
    return ISymbol::intern(std::string(mangled.c_str()) + std::string(kChargingSuffix));
}

bool isChargingName(ISymbol name) {
    const std::string_view s = name.c_str();
    return s.size() > kChargingSuffix.size() &&
           s.substr(s.size() - kChargingSuffix.size()) == kChargingSuffix;
}

ISymbol plainOfChargingName(ISymbol name) {
    if (!isChargingName(name))
        throw std::runtime_error(std::string("plainOfChargingName: '") + name.c_str() +
                                 "' is not a charging version's name");
    const std::string_view s = name.c_str();
    return ISymbol::intern(std::string(s.substr(0, s.size() - kChargingSuffix.size())));
}

bool chargingCandidate(const CallableInfo* ci) {
    if (!ci || ci->kind != CallableInfo::ImplKind::FUNCTION) return false;
    return !ci->module.empty() && ci->module != sym::NO_MODULE && ci->module != sym::BUILTIN;
}

bool needsChargingSpecialization(const CallableInfo* ci) {
    // A charging version, served from another compile's charging build, already charges.
    if (!chargingCandidate(ci) || !ci->instantiation || isChargingName(ci->mangledName)) return false;
    const Function* f = linkedFunction(ci);
    // No body here: a specialization its home serves on demand, which a charging build meets as a
    // callee before anything links it. Its version is generated from its declaration, so the
    // callable's facts answer, as callPlainFromActor's do -- a compile holding only the interface
    // must answer as one holding the body. (Read as "no", svd's charging gesdd_cm$float called
    // bidiag's bdsdc<float> plain, and everything below it ran uncharged in actors, so a program
    // charged its servable specializations in place: lapack_concurrency_numtest under VERIFY.)
    if (!f) return !callPlainFromActor(ci);
    // Whenever its charging version could differ -- it is not inert (callPlainFromActor, the served
    // payload's final fact) -- not only when it charges itself: one with no loop of its own leads to
    // one through its callees (umap.set -> _um_rehash), and its plain body calls them plain.
    return f->isPipelined() && !f->imported && (!callPlainFromActor(ci) || reductionCostWouldCharge(*f));
}

bool hasChargingVersion(const ChargingBuilt& built, const CallableInfo* ci) {
    if (!chargingCandidate(ci)) return false;
    auto it = built.versions.find(ci->module);
    return it != built.versions.end() && it->second.count(ci->mangledName) != 0;
}

int preemptCheckCount(const Function& f) {
    int n = 0;
    for (const auto& blk : f.blocks)
        if (blk)
            for (const Instruction& in : blk->instructions) n += InstrAccess::isPreemptCheck(in) ? 1 : 0;
    return n;
}

std::string actorBodySummary(const Function& f) {
    std::string out = "checks=" + std::to_string(preemptCheckCount(f)) + " calls=[";
    std::unordered_set<const CallableInfo*> seen;
    for (const auto& blk : f.blocks)
        if (blk)
            for (const Instruction& in : blk->instructions) {
                if (in.op != OpRegistry::CALL || !chargingCandidate(in.callTarget) || !seen.insert(in.callTarget).second)
                    continue;
                if (seen.size() > 1) out += ", ";
                out += qualifiedCallName(in.callTarget).c_str();
            }
    return out + "]";
}

bool markActorDispatch(Function& f) {
    bool any = false;
    for (auto& blk : f.blocks)
        for (Instruction& in : blk->instructions)
            if (in.op == OpRegistry::CALL_INDIRECT) {
                in.setFlag(FLAG_ACTOR_DISPATCH);
                any = true;
            }
    return any;
}

bool syncActorDispatch(IR& ir) {
    bool changed = false;
    for (const auto& f : ir.functions) {
        if (!f || f->isPipelined()) continue;
        for (auto& blk : f->blocks)
            for (Instruction& in : blk->instructions) {
                if (in.op != OpRegistry::CALL_INDIRECT || in.hasFlag(FLAG_ACTOR_DISPATCH) == f->actorReachable())
                    continue;
                if (f->actorReachable()) in.setFlag(FLAG_ACTOR_DISPATCH);
                else in.clearFlag(FLAG_ACTOR_DISPATCH);
                changed = true;
            }
    }
    return changed;
}

bool linksActorDispatch(const IR& ir, const CallableRegistry& callables) {
    for (const auto& f : ir.functions)
        if (f && (bodyCalls(*f, callables)->indirect & BodyCalls::kActorDispatch)) return true;
    return false;
}

CallableInfo* chargingCallable(CallableRegistry& callables, const CallableInfo* plain) {
    const ISymbol mangled = chargingMangledName(plain->mangledName);
    if (CallableInfo* ci = callables.get(mangled, plain->module)) return ci;
    CallableInfo* ci = callables.registerMangledFunction(mangled, plain->signature, plain->module);
    // What a caller's code generation reads off its callee. Purity is left uninferred: a charging
    // version may yield, so it must never be treated as pure.
    ci->noReturn = plain->noReturn;
    ci->noDiscard = plain->noDiscard;
    ci->movesOwningArgs = plain->movesOwningArgs;
    ci->borrowFacts = plain->borrowFacts;
    ci->instantiation = plain->instantiation;
    return ci;
}

void retargetCall(Instruction& call, CallableInfo* target) {
    call.callTarget = target;
    call.funcName = qualifiedCallName(target);
}

void verifyPlainBodiesUncharged(const IR& ir, const std::function<bool(const Function&)>& calledFromOutside) {
    if (!phorm_verify::enabled()) return;
    for (const auto& f : ir.functions) {
        if (!f || f->imported || !f->isPipelined() || isChargingName(f->name) || f->isActor()) continue;
        const int checks = preemptCheckCount(*f);
        if (checks == 0) continue;
        const char* servable = servableReason(ir, *f, calledFromOutside);
        if (!servable && f->isActorCode()) continue;
        char facts[8];
        std::snprintf(facts, sizeof facts, "%03x", (unsigned)f->actorFacts);
        phorm_verify::record("backend-tail", f->name.c_str(), "body",
                             servable ? "servable-body-charged" : "plain-body-uncharged",
                             std::to_string(checks) + " preempt check(s) (facts=0x" + facts + ", " +
                                 (servable ? std::string("servable: ") + servable : std::string("no actor reaches it")) +
                                 "): " + actorBodySummary(*f));
    }
}

void forEachChargingCallee(Function& f, TypeRegistry& types,
                           const std::function<void(const CallableInfo* callee, Instruction* call)>& visit) {
    for (auto& blk : f.blocks)
        for (Instruction& in : blk->instructions)
            if (in.op == OpRegistry::CALL && chargingCandidate(in.callTarget)) visit(in.callTarget, &in);
    std::vector<const CallableInfo*> dropped;
    forEachDropImpliedCallee(f, types, [&](const CallableInfo* d) {
        if (chargingCandidate(d) && !isChargingName(d->mangledName)) dropped.push_back(d);
    });
    for (const CallableInfo* d : dropped) visit(d, nullptr);
}

void retargetCallee(Function& f, const CallableInfo* callee, Instruction* call, CallableInfo* target) {
    if (call) retargetCall(*call, target);
    else f.dropCallees[callee] = target;
}

void traceServedDisagreements(const IR& ir) {
    if (!actorChargeTraceOn()) return;
    for (const auto& f : ir.functions) {
        if (!f || !f->has(Function::ActorFact::Served) || isChargingName(f->name)) continue;
        const bool served = preemptCheckCount(*f) > 0, local = reductionCostWouldCharge(*f);
        if (served != local)
            actorChargeTrace("[ACTOR-REACH] served-%s fn=%s@%p reachable=%d unit=%s", served ? "charged" : "uncharged",
                             f->name.c_str(), (void*)f.get(), (int)f->actorReachable(),
                             ir.buildUnit.empty() ? "?" : ir.buildUnit.c_str());
    }
}

size_t retargetInertChargingCalls(Function& f, CallableRegistry& callables) {
    size_t moved = 0;
    for (auto& blk : f.blocks) {
        if (!blk) continue;
        for (Instruction& in : blk->instructions) {
            if (in.op != OpRegistry::CALL || !in.callTarget || !isChargingName(in.callTarget->mangledName)) continue;
            const Function* version = linkedFunction(in.callTarget);
            if (!version || !version->isPipelined() || !version->has(Function::ActorFact::InertForActors)) continue;
            // Final only for a callee the drive pipelined first: one outside f's call cycle.
            if (std::find(f.sccExternalCallees.begin(), f.sccExternalCallees.end(), version) ==
                f.sccExternalCallees.end())
                continue;
            CallableInfo* plain = callables.get(plainOfChargingName(in.callTarget->mangledName), in.callTarget->module);
            if (!plain)
                throw std::runtime_error(std::string("retargetInertChargingCalls: '") + f.name.c_str() +
                                         "' calls '" + in.callTarget->mangledName.c_str() +
                                         "', whose plain function has no callable here");
            actorChargeTrace("[ACTOR-RETARGET] in fn=%s@%p call %s -> plain why=inert-at-pipeline", f.name.c_str(),
                             (void*)&f, in.callTarget->mangledName.c_str());
            retargetCall(in, plain);
            ++moved;
        }
    }
    // Its drops the same way: a destructor's inert charging version could not differ from it.
    for (auto it = f.dropCallees.begin(); it != f.dropCallees.end();) {
        const Function* version = linkedFunction(it->second);
        const bool inert = version && version->isPipelined() && version->has(Function::ActorFact::InertForActors) &&
                           std::find(f.sccExternalCallees.begin(), f.sccExternalCallees.end(), version) !=
                               f.sccExternalCallees.end();
        if (!inert) {
            ++it;
            continue;
        }
        actorChargeTrace("[ACTOR-RETARGET] in fn=%s@%p drop %s -> plain why=inert-at-pipeline", f.name.c_str(),
                         (void*)&f, it->second->mangledName.c_str());
        it = f.dropCallees.erase(it);
        ++moved;
    }
    return moved;
}

// A function of the kind a charging build gives a version: one that is ever entered by a call.
static bool chargeableKind(const IR& ir, const CallableRegistry& callables, const Function* f) {
    if (!f || !f->callable) return false;
    if (f->callable->kind != CallableInfo::ImplKind::FUNCTION) return false;
    // A coroutine body is charged like any function: actor code creates its coroutines from the
    // charging body (the charging build retargets the creating FUNC_ADDR), so what an actor iterates
    // is preemptible and killable. Its frame destructor follows it under the charging name.
    if (f->isActor() || f->comptimeWrapper || ir.isLifecycleFunction(f)) return false;
    return frameDtorBodyOf(*f, callables) == nullptr;
}

// A function `module`'s charging build turns into a charging version by renaming: one it emits.
static bool chargedByBuild(const IR& ir, const CallableRegistry& callables, const Function* f) {
    return f && !f->imported && chargeableKind(ir, callables, f);
}

// What the split may give a charging version: what a charging build renames, and the lifecycle
// members it does not -- drop glue and synthesized ctors, which actor code reaches through its
// drops and copies (IRGen::chargingVersion synthesizes theirs again). Not a frame destructor.
// A compiler-built lifecycle member (drop glue, a synthesized ctor), however its body arrived:
// `IR::isLifecycleFunction` knows only the bodies this compile synthesized, not a served one.
bool compilerBuiltLifecycle(const Function& f) {
    TypeInfo::ConstPointer type = nullptr;
    return f.callable && IRGen::synthesizedLifecycleBuilder(f.callable, type) != nullptr;
}

bool splitCandidate(const IR& ir, const CallableRegistry& callables, const Function* f) {
    if (chargedByBuild(ir, callables, f)) return true;
    if (!f || !f->callable || f->callable->kind != CallableInfo::ImplKind::FUNCTION) return false;
    return (compilerBuiltLifecycle(*f) || ir.isLifecycleFunction(f)) && frameDtorBodyOf(*f, callables) == nullptr;
}

const char* servableReason(const IR& ir, const Function& f,
                           const std::function<bool(const Function&)>& calledFromOutside) {
    if (calledFromOutside(f)) return "called-from-outside";
    if (f.callable && f.callable->instantiation) return "servable-specialization";
    if (compilerBuiltLifecycle(f) || ir.isLifecycleFunction(&f)) return "synthesized-lifecycle";
    return nullptr;
}

// Why a function is shared, or leads to a charge. Every body gets one and only a trace or a verify
// record reads it, so the text is made there.
struct ChargingReason {
    const char* kind = "";
    ISymbol name{};   // the caller or callee it holds through, if any
    std::string text() const;
};

std::string ChargingReason::text() const {
    return name.empty() ? std::string(kind) : std::string(kind) + " " + name.c_str();
}

std::unordered_set<const Function*> sharedChargingFunctions(
    const IR& ir, const CallableRegistry& callables, IRGen& gen,
    const std::function<bool(const Function&)>& calledFromOutside) {
    PROFILE("Actor::sharedFunctions");
    // Reached by code that is not actor code: called from it, through a pointer anyone may hold,
    // or from outside this compile -- which a specialization always is, being served to other
    // compiles from the spec store.
    // Each with why (the actor-reach-debug verdict below names it).
    std::unordered_map<const Function*, ChargingReason> shared;
    for (const auto& f : ir.functions)
        if (const char* why = f ? servableReason(ir, *f, calledFromOutside) : nullptr)
            shared.emplace(f.get(), ChargingReason{why, ISymbol()});
    for (const auto& f : ir.functions) {
        if (!f || f->actorReachable() || isChargingName(f->name)) continue;
        const std::shared_ptr<const BodyCalls> calls = bodyCalls(*f, callables);
        for (const CallableInfo* ci : calls->calls)
            if (const Function* g = linkedFunction(ci)) shared.emplace(g, ChargingReason{"plain-caller", f->name});
        // Its drops call destructors too, once the pipeline expands them.
        forEachDropImpliedCallee(*f, ir.types, [&](const CallableInfo* d) {
            if (const Function* g = linkedFunction(d)) shared.emplace(g, ChargingReason{"plain-dropper", f->name});
        });
    }
    for (const CallableInfo* ci : addressTakenCallables(ir, callables))
        if (const Function* g = linkedFunction(ci)) shared.emplace(g, ChargingReason{"address-taken", ISymbol()});

    // What leads to a charge: by itself, or through what it calls or drops. Each body is read once;
    // one that does not lead by itself waits at its callees, and follows the first that leads.
    std::unordered_map<const Function*, ChargingReason> leads;
    struct Waiting {
        const Function* caller;
        ChargingReason why;
    };
    std::unordered_map<const Function*, std::vector<Waiting>> waitingOn;
    std::vector<const Function*> found;
    auto lead = [&](const Function* f, const ChargingReason& why) {
        if (leads.emplace(f, why).second) found.push_back(f);
    };
    for (const auto& f : ir.functions) {
        if (!f) continue;
        const std::shared_ptr<const BodyCalls> calls = bodyCalls(*f, callables);
        if (wouldCharge(*f, *calls)) lead(f.get(), ChargingReason{"charges", ISymbol()});
        else if (calls->indirect) lead(f.get(), ChargingReason{"calls-indirect", ISymbol()});
        if (leads.count(f.get())) continue;
        auto reach = [&](const CallableInfo* ci, const char* servedKind, const char* leadKind) {
            if (needsChargingSpecialization(ci)) lead(f.get(), ChargingReason{servedKind, ci->mangledName});
            else if (const Function* g = linkedFunction(ci))
                waitingOn[g].push_back(Waiting{f.get(), ChargingReason{leadKind, ci->mangledName}});
        };
        for (const CallableInfo* ci : calls->calls) reach(ci, "calls-served-charging-spec", "calls-lead");
        forEachDropImpliedCallee(*f, ir.types, [&](const CallableInfo* d) {
            reach(d, "drops-served-charging-spec", "drops-lead");
        });
    }
    for (size_t i = 0; i < found.size(); ++i) {
        const auto callers = waitingOn.find(found[i]);
        if (callers == waitingOn.end()) continue;
        for (const Waiting& w : callers->second) lead(w.caller, w.why);
    }

    // Only what a charging version can be built for: from a declaration, or a compiler-built
    // lifecycle member synthesized again. A closure's body has neither -- it is a lambda's, with
    // its environment's layout -- and stays one body charged in place.
    auto hasDeclaration = [&](const Function* f) {
        return f->callable && gen.canBuildChargingVersion(f->callable);
    };
    std::unordered_set<const Function*> out;
    for (const auto& f : ir.functions) {
        if (!f) continue;
        // A specialization is split whether or not it leads to a charge, and whatever form it arrived
        // in: a served body is already unrolled, a local one not yet, so asking it would answer
        // by which compile built it first. Its charging version is generated from its declaration
        // either way, and the actor's code is the same.
        const bool specialization = f->callable && f->callable->instantiation;
        // Compiler-built lifecycle -- drop glue, a synthesized ctor -- likewise: served, its drops
        // are already expanded (or a destructor's loop spliced in), so whether it leads to a charge
        // would depend on which form arrived. Its version is synthesized again from its type.
        const bool lifecycle = compilerBuiltLifecycle(*f);
        // A body actor code and other code share, which a charging version could take the actor's
        // calls off.
        const bool splittable = splitCandidate(ir, callables, f.get()) && !isChargingName(f->name) &&
                                f->actorReachable() && shared.count(f.get()) && hasDeclaration(f.get());
        const bool leadsToCharge = leads.count(f.get()) != 0;
        const bool split = splittable && (specialization || lifecycle || (!f->isPipelined() && leadsToCharge));
        if (split) out.insert(f.get());
        // The one splittable shape kept charged in place: a non-specialization already pipelined,
        // which cannot get a version generated beside it. (A closure has no declaration: one body
        // by design.)
        if (splittable && !split && leadsToCharge && phorm_verify::enabled())
            phorm_verify::record("actor-split", f->name.c_str(), "body", "shared-function-charged-in-place",
                                 "shared (" + shared.at(f.get()).text() + ") and leads to a charge (" +
                                     leads.at(f.get()).text() + "), but already pipelined, so it keeps one charged body other code calls");
        if (actorChargeTraceOn() && f->actorReachable() && !f->isActor() && !isChargingName(f->name)) {
            auto s = shared.find(f.get());
            auto l = leads.find(f.get());
            actorChargeTrace("[ACTOR-SPLIT] ir=%p fn=%s@%p -> %s candidate=%d pipelined=%d decl=%d "
                       "instantiation=%d shared=%s lead=%s", (void*)&ir, f->name.c_str(), (void*)f.get(),
                       split ? "split" : "keep", (int)splitCandidate(ir, callables, f.get()),
                       (int)f->isPipelined(), (int)hasDeclaration(f.get()),
                       f->callable ? (int)f->callable->instantiation : -1,
                       s == shared.end() ? "no" : s->second.text().c_str(),
                       l == leads.end() ? "no" : l->second.text().c_str());
        }
    }
    return out;
}

bool splitSharedActorFunctions(IR& ir, CallableRegistry& callables, IRGen& gen,
                               const std::function<bool(const Function&)>& calledFromOutside) {
    PROFILE("Actor::splitShared");
    bool any = false;
    for (;;) {
        const std::unordered_set<const Function*> shared =
            sharedChargingFunctions(ir, callables, gen, calledFromOutside);
        bool generated = false;
        // By index: a charging version is generated into ir.functions while this walks it.
        for (size_t i = 0; i < ir.functions.size(); ++i) {
            Function* f = ir.functions[i].get();
            if (!f || !f->actorReachable() || f->isPipelined() || shared.count(f)) continue;
            for (auto& blk : f->blocks)
                for (Instruction& in : blk->instructions)
                    if (in.op == OpRegistry::CALL && shared.count(linkedFunction(in.callTarget))) {
                        actorChargeTrace("[ACTOR-RETARGET] in fn=%s@%p call %s -> $actor why=shared-split",
                                   f->name.c_str(), (void*)f, in.callTarget->mangledName.c_str());
                        retargetCall(in, gen.chargingVersion(ir, in.callTarget));
                        generated = true;
                    }
            // Its drops, the same way: expandDropsToCalls calls what f.dropCallees names.
            std::vector<const CallableInfo*> dropped;
            // (Already-recorded drops come back as their charging versions, which are not shared.)
            forEachDropImpliedCallee(*f, ir.types, [&](const CallableInfo* d) {
                if (shared.count(linkedFunction(d))) dropped.push_back(d);
            });
            for (const CallableInfo* d : dropped) {
                if (f->dropCallees.count(d)) continue;
                actorChargeTrace("[ACTOR-RETARGET] in fn=%s@%p drop %s -> $actor why=shared-split", f->name.c_str(),
                                 (void*)f, d->mangledName.c_str());
                f->dropCallees[d] = gen.chargingVersion(ir, d);
                generated = true;
            }
        }
        // A pointer holds the plain id: actor code's indirect call maps it to this.
        for (const CallableInfo* taken : addressTakenCallables(ir, callables)) {
            if (taken->actorCharging || !shared.count(linkedFunction(taken))) continue;
            CallableInfo* plain = callables.get(taken->mangledName, taken->module);
            actorChargeTrace("[ACTOR-RETARGET] dispatch %s -> $actor why=address-taken-split",
                       taken->mangledName.c_str());
            plain->actorCharging = gen.chargingVersion(ir, taken);
            generated = true;
        }
        actorChargeTrace("[ACTOR-SPLIT] ir=%p round generated=%d", (void*)&ir, (int)generated);
        if (!generated) return any;
        any = true;
        rederiveActorFacts(ir, callables);
    }
}

void rederiveActorFacts(IR& ir, CallableRegistry& callables) {
    PROFILE("Actor::rederiveFacts");
    do {
        clearActorFacts(ir);
        computeMaySuspendAttributes(ir, callables);
    } while (syncActorDispatch(ir));
}

void clearActorFacts(IR& ir) {
    actorChargeTrace("[ACTOR-FACTS] clear ir=%p", (void*)&ir);
    for (const auto& f : ir.functions) {
        if (!f) continue;
        const bool keepReachable = isChargingName(f->name) && f->actorReachable();
        f->actorFacts &= static_cast<uint16_t>(~Function::kMarkingFacts);
        f->set(Function::ActorFact::Reachable, keepReachable);
    }
}

std::vector<ISymbol> chargingCalleeModules(const IR& ir, const CallableRegistry& callables,
                                           ISymbol module) {
    std::vector<ISymbol> out;
    // An inert callee stays plain (rule 1, makeChargingVersions' chargingTarget), so its module's
    // charging build would be made for nothing: 11 of a program's 51 builds made no version.
    auto note = [&](const CallableInfo* callee) {
        if (chargingCandidate(callee) && callee->module != module && !callPlainFromActor(callee) &&
            std::find(out.begin(), out.end(), callee->module) == out.end())
            out.push_back(callee->module);
    };
    for (const auto& f : ir.functions) {
        if (!chargedByBuild(ir, callables, f.get())) continue;
        for (const auto& blk : f->blocks)
            for (const Instruction& in : blk->instructions)
                if (in.op == OpRegistry::CALL) note(in.callTarget);
        // Its drops reach other modules' destructors as its calls reach their functions.
        forEachDropImpliedCallee(*f, ir.types, note);
    }
    return out;
}

ChargingVersions makeChargingVersions(IR& ir, CallableRegistry& callables, IRGen& gen, ISymbol module,
                                      ChargingBuilt& built) {
    // RENAMED IN PLACE, not cloned: this compile exists only to produce the charging versions
    // (the plain build published the plain ones), and Function::clone copies what a PIPELINED
    // body needs -- a fresh one loses IRGen's state, e.g. a SysV aggregate parameter's second
    // register, which would then be read uninitialized. The plain callables keep
    // no body here. A body served already pipelined (a specialization from the spec store) is not
    // renamed: pipelined once, it cannot be charged; its callers get a charging version instead.
    // This module's own function pipelined already, by the front end's comptime evaluation (a
    // module-level #assert, #run or #graft pipelines every body in the IR: json's two #asserts
    // left its charging build with none to rename, so every json call from actor code ran plain,
    // never preempted, and a SpinLock held by a preempted actor was waited for in plain code that
    // never gave the worker up), has its declaration: its version is generated from it. A lambda or
    // closure literal has none of its own: its encloser's generated version generates it again,
    // charging-named.
    ChargingVersions out;
    std::vector<Function*>& charging = out.functions;
    std::vector<const CallableInfo*> pipelinedOwn;
    std::vector<const CallableInfo*> pipelinedLiterals;
    // A body of this module's own that arrived served (its plain build published it, at comptime or
    // on a demand, and this build took it: json's JsonObject copy constructor and destructor, uge's
    // Journal copy constructor) is pipelined and imported, and the same: its version is generated.
    for (const auto& f : ir.functions) {
        if (!chargeableKind(ir, callables, f.get())) continue;
        if (chargedByBuild(ir, callables, f.get()) && !f->isPipelined()) {
            charging.push_back(f.get());
        } else if ((f->isPipelined() || f->imported) && !f->callable->instantiation && f->callable->module == module &&
                   !isChargingName(f->callable->mangledName)) {
            // (Compiler-built glue has no declaration, and chargingVersion synthesizes it again.)
            if (f->isLambda() || f->isClosure()) {
                pipelinedLiterals.push_back(f->callable);
                continue;
            }
            if (!gen.canBuildChargingVersion(f->callable))
                throw std::runtime_error(std::string("actor charging: '") + qualifiedCallName(f->callable).c_str() +
                                         "' arrived pipelined or served in its module's charging build and has "
                                         "no declaration to build its charging version from");
            pipelinedOwn.push_back(f->callable);
        }
    }
    std::unordered_set<ISymbol>& homedHere = built.versions[module];
    // Plain callable -> its charging one's. A local specialization is homed at its template's
    // module, so only this map, not `built`, finds this module's own charging version of it.
    std::unordered_map<const CallableInfo*, CallableInfo*> chargingOf;
    for (Function* f : charging) {
        CallableInfo* plain = f->callable;
        actorChargeTrace("[ACTOR-CHARGE] %s: renaming %s (pipelined=%d homed=%s)",
                         module.c_str(), f->name.c_str(), (int)f->isPipelined(), plain->module.c_str());
        // Not pipelined, so no frame destructor yet: a coroutine body's is synthesized after its
        // charging pipeline, under the charging name. One linked already is the plain body's, whose
        // suspend ids are not this body's.
        if (f->isCoroutine() && frameDtorOf(*f, callables))
            throw std::logic_error(std::string("actor charging: coroutine body '") + f->name.c_str() +
                                   "' has a frame destructor before its charging pipeline");
        CallableInfo* ci = chargingCallable(callables, plain);
        // What other units may point a call at: only what is homed here. Each user of a
        // specialization keeps its own copy.
        if (plain->module == module) homedHere.insert(plain->mangledName);
        chargingOf[plain] = ci;
        plain->function = nullptr;
        ci->function = f;
        f->bindCallable(ci);
        f->funcId = ci->funcId;
        f->set(Function::ActorFact::Reachable, true);
    }
    // After the renaming, which binds what it renames to a charging callable: these are generated
    // under it already.
    for (const CallableInfo* plain : pipelinedOwn) {
        const size_t before = ir.functions.size();
        CallableInfo* ci = gen.chargingVersion(ir, plain);
        actorChargeTrace("[ACTOR-CHARGE] %s: generating %s (its plain body arrived pipelined or served)",
                         module.c_str(), linkedFunction(ci)->name.c_str());
        homedHere.insert(plain->mangledName);
        chargingOf[plain] = ci;
        // The version and the literals generated with it (its lambdas and closures, charging-named).
        for (size_t k = before; k < ir.functions.size(); ++k) {
            Function* body = ir.functions[k].get();
            if (!body || body->isPipelined() || !isChargingName(body->name)) continue;
            body->set(Function::ActorFact::Reachable, true);
            if (body->isLambda() || body->isClosure()) homedHere.insert(plainOfChargingName(body->callable->mangledName));
            charging.push_back(body);
        }
    }
    // Reachability and call cycles, which decide whether a specialization served pipelined charges.
    computeMaySuspendAttributes(ir, callables);
    // A worklist: a specialization's charging version is generated here, un-pipelined, and its own
    // calls need the same treatment.
    for (size_t i = 0; i < charging.size(); ++i) {
        Function* f = charging[i];
        if (markActorDispatch(*f)) out.callsIndirect = true;
        bool generated = false;
        // What actor code's call or drop (`drop`) of `callee` reaches in this build; null = the plain one.
        auto chargingTarget = [&](const CallableInfo* callee, bool drop, const char*& why) -> CallableInfo* {
            TypeInfo::ConstPointer lifecycleType = nullptr;
            if (auto it = chargingOf.find(callee); it != chargingOf.end()) {
                why = "$actor (this build)";
                return it->second;
            }
            // Rule 1: inert, so its charging version could not differ: it stays plain.
            if (callPlainFromActor(callee)) {
                why = "plain (inert)";
                return nullptr;
            }
            if (hasChargingVersion(built, callee)) {
                why = "$actor (callee's charging build)";
                CallableInfo* other = chargingCallable(callables, callee);
                other->chargingStub = true;   // another module's: what a link-resolved stub would be
                return other;
            }
            // A specialization served pipelined, or compiler-built lifecycle (glue, a synthesized
            // ctor, which no build renames): its version is generated here.
            const bool servedSpec = needsChargingSpecialization(callee) && (!drop || gen.canBuildChargingVersion(callee));
            if (servedSpec || IRGen::synthesizedLifecycleBuilder(callee, lifecycleType)) {
                why = servedSpec ? "$actor (served spec, generated)" : "$actor (lifecycle, synthesized)";
                CallableInfo* ci = gen.chargingVersion(ir, callee);
                chargingOf[callee] = ci;
                Function* body = linkedFunction(ci);
                if (!body->isPipelined()) {
                    charging.push_back(body);
                    generated = true;
                }
                return ci;
            }
            why = "plain";
            return nullptr;
        };
        for (auto& blk : f->blocks)
            for (Instruction& in : blk->instructions) {
                // A coroutine this charging code creates runs the charging body. (Renamed above, the
                // plain callable holds no body now: the charging one says it is a coroutine.)
                if (in.op == OpRegistry::FUNC_ADDR && in.callTarget) {
                    auto it = chargingOf.find(in.callTarget);
                    const Function* body = it != chargingOf.end() ? linkedFunction(it->second) : nullptr;
                    if (body && body->isCoroutine()) {
                        actorChargeTrace("[ACTOR-RETARGET] charging-build %s in fn=%s@%p coroutine %s -> $actor",
                                         module.c_str(), f->name.c_str(), (void*)f, in.callTarget->mangledName.c_str());
                        retargetCall(in, it->second);
                    }
                    continue;
                }
                if (in.op != OpRegistry::CALL || !in.callTarget) continue;
                const char* why = "";
                const CallableInfo* callee = in.callTarget;
                CallableInfo* target = chargingTarget(callee, false, why);
                const Function* body = linkedFunction(callee);
                actorChargeTrace("[ACTOR-RETARGET] charging-build %s in fn=%s@%p call %s inert=%d -> %s "
                                 "(body=%p pipelined=%d imported=%d instantiation=%d)", module.c_str(),
                                 f->name.c_str(), (void*)f, callee->mangledName.c_str(), (int)callee->inertForActors, why,
                                 (void*)body, body ? (int)body->isPipelined() : -1, body ? (int)body->imported : -1,
                                 (int)callee->instantiation);
                if (target) retargetCall(in, target);
            }
        // Its drops the same way (expandDropsToCalls calls what f.dropCallees names). A drop
        // already recorded comes back as its charging version.
        std::vector<const CallableInfo*> dropped;
        forEachDropImpliedCallee(*f, ir.types, [&](const CallableInfo* d) {
            if (!isChargingName(d->mangledName) && !f->dropCallees.count(d)) dropped.push_back(d);
        });
        for (const CallableInfo* d : dropped) {
            if (f->dropCallees.count(d)) continue;
            const char* why = "";
            CallableInfo* target = chargingTarget(d, true, why);
            actorChargeTrace("[ACTOR-RETARGET] charging-build %s in fn=%s@%p drop %s inert=%d -> %s", module.c_str(),
                             f->name.c_str(), (void*)f, d->mangledName.c_str(), (int)d->inertForActors, why);
            if (target) f->dropCallees[d] = target;
        }
        if (generated) computeMaySuspendAttributes(ir, callables);
    }
    // No charging body points at a literal pipelined before this build: its encloser's generated
    // version generated it again, charging-named, and points at that one, or the literal would run
    // plain, never preempted, from actor code. Checked once every version is generated: a literal
    // of a specialization is generated again only with its encloser, which is generated only when
    // charging code calls it; unreached, the plain specialization keeps its plain literal.
    const std::unordered_set<const CallableInfo*> stale(pipelinedLiterals.begin(), pipelinedLiterals.end());
    for (const Function* f : charging)
        for (const auto& blk : f->blocks)
            for (const Instruction& in : blk->instructions)
                if (in.op == OpRegistry::FUNC_ADDR && stale.count(in.callTarget))
                    throw std::runtime_error(std::string("actor charging: '") + f->name.c_str() + "' points at literal '" +
                                             qualifiedCallName(in.callTarget).c_str() +
                                             "', pipelined before its module's charging build, and no generated "
                                             "version of its encloser generated it again");
    // The facts follow the calls and drops as retargeted: derived again, not added to (they are only
    // ever set), so a plain body that only versions' former calls reached stops reading as actor
    // code, and a drop of a version that may suspend is a suspend point.
    rederiveActorFacts(ir, callables);
    if (out.callsIndirect) built.callsIndirect = true;
    return out;
}

void writeChargingRecord(const ChargingRecord& record, std::vector<uint8_t>& out) {
    sectionPutList(out, record.versions);
    sectionPutList(out, record.calledModules);
    out.push_back(record.callsIndirect ? 1 : 0);
}

bool readChargingRecord(const uint8_t* data, size_t size, ChargingRecord& record, std::string& error) {
    SectionCursor c{data, size};
    uint8_t indirect = 0;
    if (!c.list(record.versions) || !c.list(record.calledModules) || !c.byte(indirect) || c.left != 0) {
        error = "the actor-charging section is malformed";
        return false;
    }
    record.callsIndirect = indirect != 0;
    return true;
}

std::filesystem::path chargingPmodPath(const std::filesystem::path& modulePmod) {
    std::filesystem::path p = modulePmod;
    p.replace_extension(".actor.pmod");
    return p;
}
