#pragma once
// Charging versions of a module's functions for actor code. A module's bodies are pipelined in its
// own compile, where no program actor exists, so a program actor calling one is never charged reductions. A charging build compiles the module again
// with every function it emits renamed `<mangled>$actor` and charged; a program's actor-reachable
// code calls those, everything else the plain functions.

#include <transphorm/ISymbol.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct IR;
class IRGen;
struct Function;
struct Instruction;
struct CallableInfo;
class CallableRegistry;
class TypeRegistry;
struct ChargingJob;   // phorm_runtime.cpp: one module's build, between its two phases

// The charging version's mangled name: `mangled` with the `$actor` suffix, in the same module.
ISymbol chargingMangledName(ISymbol mangled);
// Whether `name` (mangled or call name) is one chargingMangledName made.
bool isChargingName(ISymbol name);
// The plain function's name for a charging version's (mangled or call name); throws for any other.
ISymbol plainOfChargingName(ISymbol name);

// The charging builds made for one program.
struct ChargingBuilt {
    // Module -> the plain mangled names its charging build has a version of. Exactly what that
    // module emits, so membership is the whole test of whether a call can be pointed at a
    // charging version -- glue or a specialization another module built is not in it.
    std::unordered_map<ISymbol, std::unordered_set<ISymbol>> versions;
    // Some actor code makes an indirect call (FLAG_ACTOR_DISPATCH): every address-taken function
    // then needs its charging version linked, since a pointer may reach any of them.
    bool callsIndirect = false;

    // THE BUILDS RUN IN PARALLEL on the compile pool (Runtime::demandCharging / awaitCharging),
    // so what they share is under `mutex`: `versions`, `callsIndirect` and `jobs`. A module's
    // build is one job, created at its first demand; `pending` counts the jobs not yet done,
    // which is what the demanding thread waits on, and `failure` holds the first error a job
    // threw, rethrown there once every job has stopped.
    std::mutex mutex;
    std::unordered_map<ISymbol, std::shared_ptr<ChargingJob>> jobs;
    std::atomic<int> pending{0};
    std::exception_ptr failure;
    // The demanding thread's module search paths, which are per thread: each phase runs with them
    // installed, so a build looks its imports up from where the program's compile does, whatever
    // pool thread it lands on. Taken at the first demand.
    std::vector<std::filesystem::path> searchPaths;
    bool searchPathsTaken = false;
    // Static libraries whose charging callables are still to be registered in the demanding
    // Runtime's registry: that registry has no lock, so it is written on the awaiting thread
    // (awaitCharging), never on a pool thread.
    std::vector<ISymbol> librariesToRegister;
};

// Waits for every build demanded of `built` when it goes out of scope, a throw included
// (definition: phorm_runtime.cpp). Declared right after a scope's `built`, before its first demand.
struct ChargingDrain {
    ChargingBuilt& built;
    explicit ChargingDrain(ChargingBuilt& b) : built(b) {}
    ~ChargingDrain();
    ChargingDrain(const ChargingDrain&) = delete;
    ChargingDrain& operator=(const ChargingDrain&) = delete;
};

// actor-reach-debug: what a body holds that charging decides -- its preempt checks and each
// call's target, with whether it is a charging version.
int preemptCheckCount(const Function& f);
std::string actorBodySummary(const Function& f);

// Marks every CALL_INDIRECT in `f` as actor code's; true if there was one.
bool markActorDispatch(Function& f);

// Makes FLAG_ACTOR_DISPATCH say exactly whether an un-pipelined function is actor code: set on an
// actor-reachable one's indirect calls, cleared on the rest (a body that stopped being actor code
// when its actor callers moved to its charging version). True if any flag changed, which changes
// the call graph computeMaySuspendAttributes derives.
bool syncActorDispatch(IR& ir);

// Whether a body linked into `ir` makes an actor dispatch (an indirect call flagged
// FLAG_ACTOR_DISPATCH): what makes the program link an address-taken function's charging version.
// Asked of the linked bodies, not of the charging builds that ran: a build demanded for one version
// can hold an indirect call in a version the program never links.
bool linksActorDispatch(const IR& ir);

// A call worth asking about: a FUNCTION of a module (not a builtin, not the program's own). A
// static library's charging versions come from its archive (built with --preempt) or are refused.
bool chargingCandidate(const CallableInfo* ci);

// `ci` has a charging version in `built`.
bool hasChargingVersion(const ChargingBuilt& built, const CallableInfo* ci);

// The callable naming `plain`'s charging version in `callables`, registered on first use with the
// plain one's signature and the call-site facts a caller is compiled against.
CallableInfo* chargingCallable(CallableRegistry& callables, const CallableInfo* plain);

// Points the CALL `call` at `target`.
void retargetCall(Instruction& call, CallableInfo* target);

// Each callee `f`'s code names that could have a charging version: a CALL's target (`call` set),
// and the destructor each of its drops will call (`call` null; expandDropsToCalls calls what
// f.dropCallees names). A drop already recorded comes back as its charging version and is skipped.
void forEachChargingCallee(Function& f, TypeRegistry& types,
                           const std::function<void(const CallableInfo* callee, Instruction* call)>& visit);
// Points actor code's call (`call` set) or drop of `callee` at `target`.
void retargetCallee(Function& f, const CallableInfo* callee, Instruction* call, CallableInfo* target);

// At `f`'s pipeline, once the drive has pipelined the callees outside its call cycle: every CALL to
// a charging version whose body is pipelined and inert for actors -- final, since it is one of
// those callees -- goes to the plain function instead, which the version could not differ from.
// Inside f's cycle a verdict is not final yet, and those calls are left. Returns how many moved.
size_t retargetInertChargingCalls(Function& f, CallableRegistry& callables);

// Why `f`'s plain body can be handed to code outside this compile, whose reachability may differ,
// or null: called by name from outside it (`calledFromOutside`: a module's exports), a
// specialization (served from the spec store), or synthesized lifecycle. Such a body is never
// charged in place, so it is the same body whoever built it.
const char* servableReason(const IR& ir, const Function& f,
                           const std::function<bool(const Function&)>& calledFromOutside);

// PHORM_VERIFY, at the backend tail (every split done, the facts final): a body this compile built
// under a plain name that holds a preempt check is an actor's body, or actor code that cannot leave
// this compile. A servable one (servableReason) is `servable-body-charged`; one no actor reaches
// charges its other callers, `plain-body-uncharged`. A finding per body.
void verifyPlainBodiesUncharged(const IR& ir, const std::function<bool(const Function&)>& calledFromOutside);

// actor-reach-debug, at the backend tail (every split done): each body that arrived pipelined whose
// charging differs from what this compile's prediction would give it built here -- the two answers
// whose difference made a module's code depend on whether a specialization was served.
// `served-uncharged`: no check, though this compile's actor code still reaches it plain.
void traceServedDisagreements(const IR& ir);

// The other modules whose functions `module`'s charging versions would call: their charging
// builds come first.
std::vector<ISymbol> chargingCalleeModules(const IR& ir, const CallableRegistry& callables,
                                           ISymbol module);

// The charging build's transform, on `module`'s freshly generated IR: renames every function the
// module emits (not an actor, coroutine, lifecycle hook or frame destructor) to its charging
// version, points their calls at charging versions -- this module's, or another module's in
// `built` -- and marks them actor-reachable, so Ssa::ReductionCost charges them. Records them in
// built.versions[module]. A call to a specialization served already pipelined goes to the charging
// version `gen` provides (needsChargingSpecialization). `ssaPipeline` as computeMaySuspendAttributes.
struct ChargingVersions {
    std::vector<Function*> functions;
    bool callsIndirect = false;   // one of them makes an indirect call
};
ChargingVersions makeChargingVersions(IR& ir, CallableRegistry& callables, IRGen& gen, ISymbol module,
                                      bool ssaPipeline, ChargingBuilt& built);

// `ci` is a specialization this compile was served already pipelined (from the spec store), whose
// charging version could differ from it -- it would be charged, or it is not inert (it leads to a
// charge through its callees): a pipelined body cannot be charged again, so actor code calls its
// charging version (IRGen::chargingVersion).
bool needsChargingSpecialization(const CallableInfo* ci);

// This compile's own un-pipelined functions that actor code and other code both reach and that lead
// to a charge (charge themselves, call one that does, call a specialization that needs a charging
// version, or call indirectly). Charged in place, the other code would pay too (fib(32) from main
// measured 3.2x); each keeps its plain body and actor code calls its charging version instead.
// `calledFromOutside` names what code outside this compile calls (a module's exported functions:
// its importers are not actor code). A specialization is among them whoever calls it, whether or not
// it leads to a charge and whether or not it arrived pipelined: its body is served to other compiles
// under its plain name, so it is never charged in place, and asking a served (already unrolled)
// body would answer by which compile built it first. Only what `gen`
// has a declaration to generate a charging version from (IRGen::chargingDeclaration).
std::unordered_set<const Function*> sharedChargingFunctions(
    const IR& ir, const CallableRegistry& callables, IRGen& gen,
    const std::function<bool(const Function&)>& calledFromOutside);

// Gives each function sharedChargingFunctions picks a charging version (IRGen::chargingVersion):
// actor code's calls go to it, a pointer's actor dispatch maps to it, and the facts are derived
// again so the plain body stops being actor code. To a fixed point; true if it generated any.
bool splitSharedActorFunctions(IR& ir, CallableRegistry& callables, IRGen& gen, bool ssaPipeline,
                               const std::function<bool(const Function&)>& calledFromOutside);

// The facts derived again after calls moved, with the dispatch flags that follow them and shape
// them (syncActorDispatch), to a fixed point.
void rederiveActorFacts(IR& ir, CallableRegistry& callables, bool ssaPipeline);

// Clears what computeMaySuspendAttributes derives -- reachability, call cycles, may-suspend -- so it
// can derive them again after calls were retargeted: they are only ever set, and a function whose
// actor callers now call its charging version must stop reading as actor code. A charging
// version keeps its reachability, as a seed.
void clearActorFacts(IR& ir);

// A charging build cached on disk: a pmod beside its module's, holding the charging versions, and
// this record of what a later program needs without rebuilding it (SECTION_ACTOR_CHARGING).
struct ChargingRecord {
    std::vector<std::string> versions;        // built.versions[module]
    std::vector<std::string> calledModules;   // whose charging builds its versions call
    bool callsIndirect = false;
};
void writeChargingRecord(const ChargingRecord& record, std::vector<uint8_t>& out);
bool readChargingRecord(const uint8_t* data, size_t size, ChargingRecord& record, std::string& error);

// The charging build's pmod for the module whose own pmod is `modulePmod`: beside it, under a name
// no module lookup asks for.
std::filesystem::path chargingPmodPath(const std::filesystem::path& modulePmod);
