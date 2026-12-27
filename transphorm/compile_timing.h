#pragma once

// Job-record compile timing.
//
// The unit is the POOL JOB, but jobs are NOT atomic: the work-stealing pool does
// cooperative help-while-waiting and comptime (#run) nests compiles, so a thread
// inside job A may run job B (help/steal/nest) before A finishes. A's wall would
// then include B. So we track SELF (exclusive) time via a thread-local job STACK:
// when a nested job pushes, the parent frame pauses; when it pops, the parent
// resumes. A job's `exclusiveNs` is thus its own work only -- INVARIANT to thread
// count (whether B runs on A's thread or another, A's self time is unchanged).
// That invariance is the correctness gate.
//
// Every job body opens a JobScope at its top; the FrontEnd/Main job additionally
// brackets parse/typecheck/irgen as PhaseScopes (which subtract any nested-job
// wall that occurred during the phase, so phases sum to the job's self time).
// Comptime is a labelled SUBSET of typecheck+irgen (reported "of which comptime"),
// never added to the sum. `startNs`/`endNs` are kept (inclusive) for wall span and
// critical-path; `exclusiveNs` is the per-stage number. All reporting views are
// post-hoc aggregation -- see compile_timing.cpp / Runtime::printJobTimings.

#include <transphorm/ISymbol.h>

#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace compile_timing {

enum class JobKind : uint8_t {
    Main,       // the consumer program's own front-end (not a pool job, wrapped for uniformity)
    FrontEnd,   // runFrontEndJob: one module's parse/typecheck/irgen
    Backend,    // one function's Loop-A CFG+regalloc pipeline
    Emit,       // one function's Loop-B self-emit
    Serialize,  // onModuleBackendComplete: write the .pmod
    Execute,    // running the compiled program
    Jit,        // JIT compile step
    Import,     // dep-closure registry population
    Load,       // pmod deserialize / store consume (non-pool driver work)
    Schedule,   // runMaySuspendJob: may-suspend fixpoint + backend flood-spawn + interface publish
    Other
};
const char* jobKindName(JobKind k);

struct JobRecord {
    uint16_t threadIdx = 0;
    JobKind  kind = JobKind::Other;
    ISymbol  module;          // owning module; sym::NO_MODULE for the consumer main
    ISymbol  funcName;        // Backend/Emit: the function name (readable); empty otherwise
    uint32_t funcId = 0;      // Backend/Emit: the function dispatch id; 0 otherwise
    uint64_t startNs = 0, endNs = 0;   // inclusive span (for wall / critical path)
    uint64_t exclusiveNs = 0;          // SELF time: wall minus nested-job time (the per-stage number)
    // FrontEnd/Main sub-phases (0 elsewhere). parse+typecheck+irgen are DISJOINT
    // self times and sum to the job's exclusiveNs; comptime is a labelled subset.
    uint64_t parseNs = 0, typeCheckNs = 0, irGenNs = 0, comptimeNs = 0;
    // FrontEnd only: the inline decisions' share of typeCheckNs (BodyPhase::InlineDecide), so a
    // critical path can say how much of its front ends the inline price is.
    uint64_t inlineDecideNs = 0;

    // Backend only, and only on the per-pass-timed path: THIS ONE FUNCTION's
    // CFG_PASS_TIME breakdown, pass name -> inclusive ns.
    //
    // On the record and not only in the whole-compile total (addPassTotals), so
    // "which function is this pass slow in?" has an answer; pipelineOneFunctionTimed
    // already installs a fresh cfg_pass_timer map around each function's runPipeline.
    //
    // Strictly additive -- the whole-compile total is accumulated as well. Empty unless
    // PHORM_COMPILE_TIMINGS selected the timed path, so an ordinary build pays one
    // empty std::map per Backend job and nothing else.
    std::map<std::string, uint64_t> passNs;

    // Backend only, beside `passNs`: the function's size entering its pipeline and
    // leaving it, in IR instructions and CFG blocks. A pass's cost is only judged
    // against the code it was given -- inlining can grow a function several-fold
    // before the first pass runs, so a source-level size says nothing about it.
    uint32_t entryInstrs = 0, entryBlocks = 0, exitInstrs = 0, exitBlocks = 0;

    uint64_t durNs() const { return endNs >= startNs ? endNs - startNs : 0; }
};

// Master switch: one predicted-not-taken branch guards every scope when off.
extern bool g_enabled;
inline bool enabled() { return g_enabled; }
void setEnabled(bool on);

uint64_t now_ns();
uint16_t threadIndex();   // per-thread index, assigned on first use (main == first == 0)

// FE sub-phase selector.
enum class Phase : uint8_t { Parse, TypeCheck, IRGen };

// The active in-progress FrontEnd/Main record on this thread (PhaseScope target).
extern thread_local JobRecord* g_activeFe;

// One full job. On ctor: stamp kind/module/funcId + start (and, for FrontEnd/Main,
// publish itself as g_activeFe). On dtor: stamp end, restore g_activeFe, push.
class JobScope {
    JobRecord rec_;
    JobRecord* prevFe_ = nullptr;
    bool active_ = false;
public:
    JobScope(JobKind kind, ISymbol module, ISymbol funcName, uint32_t funcId);
    ~JobScope();
    JobScope(const JobScope&) = delete;
    JobScope& operator=(const JobScope&) = delete;

    // Hand this job's per-pass breakdown to its record, for a Backend job that ran
    // the per-pass-timed path. Set on the scope rather than looked up through a
    // "current job" accessor because the caller already holds the scope, and a
    // lookup would have to define what happens when the innermost job is NOT the
    // one that owns the passes.
    void setPassNs(std::map<std::string, uint64_t> passNs);
    void setFunctionSize(uint32_t entryInstrs, uint32_t entryBlocks,
                         uint32_t exitInstrs, uint32_t exitBlocks);
};

// FE sub-phase timer: adds its elapsed into the active FE record's phase field.
class PhaseScope {
    uint64_t start_ = 0;
    uint64_t childAtStart_ = 0;   // parent frame's childInclNs at phase start (for nested-job subtraction)
    Phase phase_;
    bool active_ = false;
public:
    explicit PhaseScope(Phase p);
    ~PhaseScope();
    PhaseScope(const PhaseScope&) = delete;
    PhaseScope& operator=(const PhaseScope&) = delete;
};

// Main-orchestration sub-step timer. The Main job's exclusive time that is OUTSIDE
// parse/typecheck/irgen is driver work: the import-DAG drive (precompileImports),
// the backend compileAll drive, and link/thaw. This breaks that "un-phased" lump into
// named steps. Like PhaseScope it subtracts nested-job wall (helpUntil runs child jobs
// on this thread mid-orchestration), so each step's number is self-time comparable to a
// phase. Accumulates into a process-global name->ns map read by the report. No-op if
// timing off / no active job frame. reset() clears it.
class OrchScope {
    const char* name_;
    uint64_t start_ = 0;
    uint64_t childAtStart_ = 0;   // parent frame's childInclNs at step start (nested-job subtraction)
    bool active_ = false;
public:
    explicit OrchScope(const char* name);
    ~OrchScope();
    OrchScope(const OrchScope&) = delete;
    OrchScope& operator=(const OrchScope&) = delete;
};
std::map<std::string, uint64_t> collectOrchTotals();   // returns totals and clears

// Total time spent in helpUntil finding NO work (the find-work search + yield on a
// miss) -- i.e. idle-spin waiting for the pool, not compute. Main-thread-dominated
// (the DAG drain + backend drain). Reported separately so dag-drain-spin can be split
// into idle-spin (slack, not a lever) vs real cascade/dispatch work. Atomic, cross-
// thread; reset() clears. addIdleSpinNs is a no-op when timing is off.
void addIdleSpinNs(uint64_t ns);
uint64_t collectIdleSpinNs();   // returns total and clears

// Attribute `ns` of comptime to the active FE record's comptime subset (called
// from the existing comptime measurement hook). No-op if timing off / no active FE.
void addComptimeNs(uint64_t ns);

// Merge every thread's records into one vector and CLEAR the per-thread buffers
// (call once per compile run, at report time). Registry entries (buffers) persist
// for reuse across runs.
std::vector<JobRecord> collectAndReset();

// Clear the per-thread buffers WITHOUT collecting (call at run() start). A run that
// never reports must not let its records bleed into the next run's report.
void reset();

// Backend per-pass detail: each Backend job folds its cfg_pass_timer map (the
// CFG_PASS_TIME breakdown: LegacyRegAlloc / SpillColor / CFG-build / ...) here.
// This is the ONE place the per-pass split is visible -- JobRecords carry only a
// function's TOTAL backend time. One stack: fed from the Backend job, read by the
// report. addPassTotals is a no-op when timing is off. reset() clears these too.
void addPassTotals(const std::map<std::string, uint64_t>& perPassNs);
std::map<std::string, uint64_t> collectPassTotals();   // returns the totals and clears

// ---- Per-graft comptime-cost attribution (measurement probe) -------------
// One record per `TypeChecker::evaluateSyntaxOperand` call (a #literal / #graft
// eval). Splits the per-graft wall into four sub-phases: prefix AST move out/back, throwaway-IR prefix
// compile (evalGen.generate over the moved prefix), the syntax-source eval
// (evaluateRunBlock: wrapper build + pipeline + demand-compile + interp), and
// the dangling-`ci` cleanup scan over allCallables(). prefixStmts /
// totalCallables are the size axes to check scaling against. Gated at the call
// site by kGraftTimings; storage is a process-global list cleared by reset().
struct GraftRecord {
    ISymbol  module;
    uint32_t prefixStmts = 0;      // prefixEnd (statements moved out and compiled)
    uint32_t totalCallables = 0;   // allCallables().size() at cleanup (scan cost axis)
    uint32_t nulled = 0;           // callables nulled by the dangling cleanup
    uint64_t moveNs = 0;           // prefix move-out + move-back
    uint64_t prefixCompileNs = 0;  // fresh evalGen + generate(tempProg)
    uint64_t syntaxEvalNs = 0;     // evaluateSyntaxSource (evaluateRunBlock) -- TOTAL
    uint64_t cleanupNs = 0;        // dangling-ci allCallables() scan
    // syntaxEvalNs decomposition (delta of g_runBlockPhases across the eval):
    uint64_t seWrapperNs = 0;      // wrapper codegen ({ return src; })
    uint64_t seDemandNs = 0;       // pending-spec + demand-compile BFS
    uint64_t sePipelineNs = 0;     // pipelineAllFunctions(evalIR, 0) -- regalloc the reachable set
    uint64_t seInterpCtorNs = 0;   // Interpreter construction
    uint64_t seRunInitNs = 0;      // interp->runInit()
    uint64_t seBuildRpNs = 0;      // buildReturnPoints
    uint64_t seCallNs = 0;         // callFunctionSync(wrapper) -- the actual interpretation
};
void recordGraft(const GraftRecord& r);
std::vector<GraftRecord> collectGrafts();   // returns a copy; does NOT clear (reset() clears)

// Sub-phase breakdown of IRGen::evaluateRunBlock (the ~98% "syntaxE" cost).
// evaluateRunBlock accumulates each phase per call; evaluateSyntaxOperand snapshots
// the delta around a graft's evaluateSyntaxSource to attribute it. A handful of
// clock reads per #run -- always on, read only under kGraftTimings.
struct RunBlockPhases {
    uint64_t wrapperNs = 0, demandNs = 0, pipelineNs = 0,
             interpCtorNs = 0, runInitNs = 0, buildRpNs = 0, callNs = 0;
};
extern thread_local RunBlockPhases g_runBlockPhases;

// Process-global sum of every evaluateRunBlock phase delta, across all threads. Each phase's
// measurement site adds its delta directly (nesting-safe: counted once, no snapshot/diff). The report
// prints this as the "comptime breakdown". Atomics -- comptime runs on any FE thread.
struct RunBlockAgg {
    uint64_t wrapperNs, demandNs, pipelineNs, interpCtorNs, runInitNs, buildRpNs, callNs,
             beRunNs, helpNs, consumeNs;
};
enum class RbPhase { Wrapper, Demand, Pipeline, InterpCtor, RunInit, BuildRp, Call };
void addComptimePhaseNs(RbPhase p, uint64_t ns);   // fold one phase delta into the global agg
RunBlockAgg collectRunBlockAgg();                   // snapshot + reset the global agg

// ---- Typecheck sub-phase breakdown ----------------------------------------------------------
// Partitions the TypeCheck phase (the dominant FE phase) into register / expansion / ctordtor /
// body, so the report can size WHERE inside typecheck the time goes -- in the SAME trusted job
// timer rather than the separate (untrusted) profile_scope.h profiler. TcScope sits at the FE
// function entries; it attributes to the OUTERMOST active phase (a nested TcScope is a no-op), so
// a graft expanded while checking a body counts under Body, and a body checked while expanding a
// graft counts under Expansion -- each nanosecond lands in exactly one bucket, and the four sum
// to the TypeCheck phase self-time. Subtracts nested-JOB wall (helpUntil child jobs) like
// PhaseScope. The agg is atomic -- typecheck runs on many FE workers concurrently.
// Borrow: the borrow-fact inference over the unit's checked bodies (borrow_infer.h); BorrowCheck:
// the escape check that follows it over the same bodies.
enum class TcPhase { Register, Expansion, CtorDtor, Body, Borrow, BorrowCheck };
struct TcAgg { uint64_t registerNs, expansionNs, ctorDtorNs, bodyNs, borrowNs, borrowCheckNs; };
void addTcPhaseNs(TcPhase p, uint64_t ns);
TcAgg collectTcAgg();                                // snapshot + reset the global agg

// Second-level drill INSIDE the Body phase (the dominant typecheck sub-phase): isolates call/
// operator resolution -- findBestOverload / tryResolveOperator (mangled-name exact lookup, generic
// specialization it triggers, compatibility scoring across candidate overloads) -- from the rest of
// expression/statement checking. Outermost-wins with its OWN depth (a nested resolve, e.g. one
// triggered by generic instantiation which re-checks a body, collapses into the outer bucket), so
// Overload is the TOTAL time in call resolution incl. the generics it spawns. body_other =
// body_total - overload is raw checkExpr/checkStmt dispatch + member/var lookup + type inference.
// Atomic agg -- body-checking runs on many FE workers.
// InlineDecide / SelfCost: the two walks of a function's whole body by the inline-cost
// estimator -- shouldAutoInline (is this function an inline candidate?) and stampSelfCost (its
// size for the growth limit) -- each run once per checked function.
enum class BodyPhase { Overload, InlineDecide, SelfCost };
struct BodyAgg { uint64_t overloadNs, inlineDecideNs, selfCostNs; };
void addBodyPhaseNs(BodyPhase p, uint64_t ns);
BodyAgg collectBodyAgg();

// Distortion-free CALL COUNTS (one relaxed atomic increment, no clock read) for the body walk, so
// the diffuse "body other" bucket can be read as volume x per-op cost rather than a hidden hot spot.
// checkExpr/checkStmt = AST-node visits; lookup = identifier/variable scope-stack resolutions (each
// walks innermost..outermost). Atomic -- runs on many FE workers.
// The inline price estimator's work: InlineWalk = a body priced (estimateInlineCost),
// InlineInPlace = a callee body walked in place inside one, InlineStmt = statements walked by
// either (loops' dry runs included), of which InlineStmtInPlace inside a callee walked in place
// and InlineStmtDry in a loop's dry run.
enum class BodyCounter { CheckExpr, CheckStmt, Lookup, InlineWalk, InlineInPlace, InlineStmt,
                         InlineStmtInPlace, InlineStmtDry };
struct BodyCounts {
    uint64_t checkExpr, checkStmt, lookup, inlineWalk, inlineInPlace, inlineStmt, inlineStmtInPlace,
        inlineStmtDry;
};
void bumpBodyCounter(BodyCounter c);
// Adds `n` at once: a caller that counts locally pays one shared add per batch, not one per event
// (the front ends run on several threads, and per-event adds contend on the same line).
void bumpBodyCounterBy(BodyCounter c, uint64_t n);
BodyCounts collectBodyCounts();
class BodyScope {
    BodyPhase phase_;
    uint64_t start_ = 0;
    uint64_t childAtStart_ = 0;
    bool active_ = false;
public:
    explicit BodyScope(BodyPhase p);
    ~BodyScope();
    BodyScope(const BodyScope&) = delete;
    BodyScope& operator=(const BodyScope&) = delete;
};
class TcScope {
    TcPhase phase_;
    uint64_t start_ = 0;
    uint64_t childAtStart_ = 0;
    bool active_ = false;
public:
    explicit TcScope(TcPhase p);
    ~TcScope();
    TcScope(const TcScope&) = delete;
    TcScope& operator=(const TcScope&) = delete;
};

// Parser sub-breakdown: attributes Parse-phase self-time by top-level declaration KIND (function
// bodies dominate a real parse). Outermost-wins like TcScope (a nested ParseScope is a no-op), so a
// decl parsed inside an outer decl counts under the outer -- each ns lands in one bucket. Wrapped only
// at the LEAF decl parsers (parseFunctionDecl/Operator/Actor -> Func, parseGlobalVarDecl -> Global,
// parseFromBlock -> Import, parseStatement -> Stmt). parseStatement is ALSO called recursively for
// function-body statements, but those run inside an active Func scope (depth!=0), so Stmt only counts
// TOP-LEVEL statement-dispatched decls -- structs, enums, using, top-level #run/#assert. The buckets
// are O(decls) -- no per-token now_ns distortion. other = parse_total - func - global - import - stmt
// is the top-level dispatch loop residual + inter-decl lexing. Atomic -- parse runs on FE workers.
enum class ParsePhase { Func, Global, Import, Stmt, Preamble, Directive };
struct ParseAgg { uint64_t funcNs, globalNs, importNs, stmtNs, preambleNs, directiveNs; };
void addParsePhaseNs(ParsePhase p, uint64_t ns);
ParseAgg collectParseAgg();                            // snapshot + reset
class ParseScope {
    ParsePhase phase_;
    uint64_t start_ = 0;
    uint64_t childAtStart_ = 0;
    bool active_ = false;
public:
    explicit ParseScope(ParsePhase p);
    ~ParseScope();
    ParseScope(const ParseScope&) = delete;
    ParseScope& operator=(const ParseScope&) = delete;
};

// Second-level drill INSIDE the Register phase (~half of typecheck): splits registerDeclarations'
// per-declaration work into mangle (name mangling + duplicate lookup), insert (CallableRegistry
// registerFunction/Generic/Operator), and ctordtor (classifyAsCtor + ctor/dtor cache population).
// The remainder (struct/enum decl kinds + unbracketed) is register_total minus these three. Plain
// add-elapsed leaf scopes -- the bracketed ops are sequential and non-nesting; subtracts nested-job
// wall for safety. Atomic agg.
enum class RegPhase { Mangle, Insert, CtorDtor, SigBuild, NonFunc, StructCheck, Import,
                      ImpConsume, ImpRegister, ImpGlobalInit };
struct RegAgg { uint64_t mangleNs, insertNs, ctorDtorNs, sigBuildNs, nonFuncNs, structCheckNs, importNs,
                impConsumeNs, impRegisterNs, impGlobalInitNs; };
void addRegPhaseNs(RegPhase p, uint64_t ns);
RegAgg collectRegAgg();
class RegScope {
    RegPhase phase_;
    uint64_t start_ = 0;
    uint64_t childAtStart_ = 0;
    bool active_ = false;
public:
    explicit RegScope(RegPhase p);
    ~RegScope();
    RegScope(const RegScope&) = delete;
    RegScope& operator=(const RegScope&) = delete;
};

// The demand-BFS serve path (materializeFromSpecEntry) is shared by comptime
// AND ordinary backend jobs; only attribute the serve sub-buckets (beRun/help/consume, a split of
// demand) when a comptime demand is on the stack. evaluateRunBlock brackets its body with this flag
// (save/restore so nested comptime is handled).
void setComptimeDemand(bool on);
bool inComptimeDemand();
enum class ServeBucket { BeRun, Help, Consume };
// Add `ns` to the matching serve sub-bucket of the global agg -- no-op unless inComptimeDemand().
void addComptimeServeNs(ServeBucket b, uint64_t ns);

// Every function the comptime pipelines locally (own-spec pipeline): `consumable` = the store now
// holds published bytes for it (a MISSED consume -- it could have been deserialized instead of
// re-pipelined, so it's reducible by publishing earlier); else it's comptime-unique or genuinely
// not-yet-built anywhere (must build). Answers "how much of the own-spec pipeline is avoidable".
void recordComptimePipelinedFn(bool consumable);
struct ComptimePipeCounts { uint64_t consumable, unique; };
ComptimePipeCounts collectComptimePipeCounts();

// Split the Serialize job's wall into synthesizeBackendTail (drain + pipeline the module's remaining
// lifecycle glue) vs serializeModule (write the pmod bytes).
// Answers whether the big module's serial Serialize tail is glue synthesis or byte-writing.
void addSerializeSplit(uint64_t backendTailNs, uint64_t writeNs);
struct SerializeSplit { uint64_t tailNs, writeNs; };
SerializeSplit collectSerializeSplit();

// Split a fresh pmod load (ModuleLoader::loadFreshModuleIntoStore) into its phases, summed across
// modules. Answers which phase grows when loads run concurrently: a load's exclusive time roughly
// doubles from 1 to 8 threads while a backend job's grows ~1.2x.
enum class LoadPhase : uint8_t {
    Open,              // read the pmod file
    Ir,                // its IR index (loadImageIndex)
    SpecClaim,         // pre-create every function's SpecEntry in the shared store
    SpecPublish,       // fill them with references into the image (publishImageSpec)
    PublishInterface,  // storeModuleInterface
    Count
};
const char* loadPhaseName(LoadPhase p);

// The calling thread's C++ heap activity, counted by the global operator new/delete while
// timings are on: calls, and TSC cycles spent inside malloc/free. A phase's delta says how
// much of its time is the heap -- the question when every phase slows down together.
// Counted ONLY in a `-DPHORM_HEAP_STATS` build, by the executable's replacement operator
// new/delete (phorm/main.cpp, which already exists for `--flag alloc-sites`); otherwise
// always zero and the allocation path carries nothing. Toggling the define: TOUCH
// compile_timing.cpp and phorm/main.cpp -- MSBuild does not track `CL`.
struct HeapCounters { uint64_t allocs, frees, cycles, allocBytes; };
HeapCounters threadHeapCounters();
HeapCounters heapDelta(const HeapCounters& from, const HeapCounters& to);
#ifdef PHORM_HEAP_STATS
bool heapStatsOn();   // timings are on: count this operation
// One malloc or free, its TSC cycles, and (malloc only) the bytes asked for.
void noteHeapOp(bool isAlloc, uint64_t cycles, uint64_t bytes);
// Puts the calling thread's counters back to `c`: a timer drops its own allocations with it.
void restoreThreadHeapCounters(const HeapCounters& c);
#endif

void addLoadPhase(LoadPhase p, uint64_t ns, const HeapCounters& heapDelta);
struct LoadSplit {
    uint64_t ns[static_cast<size_t>(LoadPhase::Count)];
    uint64_t allocs[static_cast<size_t>(LoadPhase::Count)];
    uint64_t frees[static_cast<size_t>(LoadPhase::Count)];
    uint64_t heapCycles[static_cast<size_t>(LoadPhase::Count)];
    uint64_t allocBytes[static_cast<size_t>(LoadPhase::Count)];
};
LoadSplit collectLoadSplit();

// ---- Where a load's time and memory go, below the phase level ----
//
// Every figure below is split by CONTEXT: inside a fresh load (loadFreshModuleIntoStore on this
// thread) or elsewhere (a front end importing its deps, a consumer serving a payload). The same
// functions run in both, and only the first is the load question.
enum class LoadCtx : uint8_t { InLoad, Elsewhere, Count };
struct FreshLoadScope {
    bool prev;
    FreshLoadScope();
    ~FreshLoadScope();
};
LoadCtx currentLoadCtx();

// importDependency, taken apart. Fetch/GlobalsFetch copy the dep's published bytes out of the
// module store; the rest decode and register them into the importing Runtime's registry.
enum class ImportPhase : uint8_t {
    Fetch,           // resolveConsumerInterface: tryGetPublishedInterface (a copy, under the lock)
    Decode,          // openView + loadInterface
    RegisterTypes,   // applyInterfaceRegistrations
    RegisterFns,     // applyImportedFunctionRegistrations
    GlobalsFetch,    // appendDepGlobals: tryGetPublishedInterface again
    GlobalsDecode,   // appendDepGlobals: decode + build the segment
    Count
};
const char* importPhaseName(ImportPhase p);
struct StatCell { uint64_t ns, count, bytes, allocs, allocBytes, heapCycles; };
void addImportPhase(ImportPhase p, uint64_t ns, const HeapCounters& heapDelta, uint64_t bytes);
struct ImportSplit {
    StatCell cell[static_cast<size_t>(LoadCtx::Count)][static_cast<size_t>(ImportPhase::Count)];
};
ImportSplit collectImportSplit();
// Charges the time and heap activity of its own lifetime to one import phase, on every exit path.
struct ImportPhaseTimer {
    ImportPhase phase;
    uint64_t start;
    HeapCounters heapStart;
    uint64_t bytes = 0;   // bytes copied, for the fetch phases
    explicit ImportPhaseTimer(ImportPhase p);
    ~ImportPhaseTimer();
};

// A std::mutex that, while timings are on, records how long callers waited to take it and how
// long they held it, per context. Used for the module store's lock, which serializes every
// published-bytes copy, spec claim and interface publish in the process.
struct TimedMutex {
    std::mutex m;
    uint64_t holdStart = 0;   // written and read only by the current holder
    std::atomic<uint64_t> acquisitions[static_cast<size_t>(LoadCtx::Count)] = {};
    std::atomic<uint64_t> waitNs[static_cast<size_t>(LoadCtx::Count)] = {};
    std::atomic<uint64_t> holdNs[static_cast<size_t>(LoadCtx::Count)] = {};
    void lock();
    void unlock();
    bool try_lock();
};
struct LockStats {
    uint64_t acquisitions[static_cast<size_t>(LoadCtx::Count)];
    uint64_t waitNs[static_cast<size_t>(LoadCtx::Count)];
    uint64_t holdNs[static_cast<size_t>(LoadCtx::Count)];
};
LockStats collectLockStats(TimedMutex& mu);

// A NAMED MEASUREMENT POINT, placed with two lines wherever a question needs answering:
//     static compile_timing::Probe probe("writer.reserve");
//     compile_timing::ProbeScope scope(probe);
// It registers itself the first time it runs; the PHORM_COMPILE_TIMINGS report lists every
// probe that ran with calls, INCLUSIVE time and -- in a -DPHORM_HEAP_STATS build -- allocations
// and allocated bytes, split by LoadCtx. Counts and bytes are deterministic, so they stay
// readable on a busy machine where the times do not.
struct Probe {
    const char* name;
    std::atomic<uint64_t> calls[static_cast<size_t>(LoadCtx::Count)] = {};
    std::atomic<uint64_t> ns[static_cast<size_t>(LoadCtx::Count)] = {};
    std::atomic<uint64_t> allocs[static_cast<size_t>(LoadCtx::Count)] = {};
    std::atomic<uint64_t> allocBytes[static_cast<size_t>(LoadCtx::Count)] = {};
    explicit Probe(const char* probeName);
};
struct ProbeScope {
    Probe& probe;
    uint64_t start;
    HeapCounters heapStart;
    explicit ProbeScope(Probe& p);
    ~ProbeScope();
};
struct ProbeRow {
    const char* name;
    uint64_t calls[static_cast<size_t>(LoadCtx::Count)];
    uint64_t ns[static_cast<size_t>(LoadCtx::Count)];
    uint64_t allocs[static_cast<size_t>(LoadCtx::Count)];
    uint64_t allocBytes[static_cast<size_t>(LoadCtx::Count)];
};
std::vector<ProbeRow> collectProbes();

// Per-function IRGen (AST->IR lowering) timing: is a module's irgen spread across many
// functions or concentrated in a few? Recorded per genFunction in Pass 3 / Pass 3.5,
// gated by kTimingsDetail; cleared by reset().
struct IrgenFuncRec { ISymbol module; ISymbol funcName; uint64_t ns; };
void recordIrgenFunc(ISymbol module, ISymbol funcName, uint64_t ns);
std::vector<IrgenFuncRec> collectIrgenFuncs();

// Duration-gated call tracer (PHORM_CALL_TRACE; threshold PHORM_CALL_TRACE_US, default 500us).
// CTScope stamps a start + bumps a thread-local depth on ctor; on dtor it prints
// "[ct]<indent>name detail  X ms" to stderr ONLY if the call exceeded the threshold -- so only
// the HOT subtree shows, with indentation revealing who-calls-whom (post-order: children before
// parent). The investigation tool for the glue-build / serve / comptime serialized-work cascade:
// shows genBinary -> emitFieldCopy -> buildTypeLifecycleLocally
// -> synthesizeLifecycle / serveDestructor firing inline on the FE thread.
struct CTScope {
    const char* name_; const char* detail_; uint64_t t0_; int d_;
    CTScope(const char* name, const char* detail);
    ~CTScope();
};
#define CTRACE(name)          compile_timing::CTScope _ctscope_((name), nullptr)
#define CTRACE_D(name, detail) compile_timing::CTScope _ctscope_((name), (detail))

}  // namespace compile_timing
