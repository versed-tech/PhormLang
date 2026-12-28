#pragma once

// ============================================================================
// Phorm Runtime - Shared functionality for phorm CLI and test harnesses
// ============================================================================

#include <platphorm/flat_map.h>

#include <transphorm/aot_library_manifest.h>   // AotLibraryManifest (held by value)
#include <transphorm/aot_subsystem.h>          // AotSubsystem (held by value)
#include <transphorm/callable_registry.h>
#include <transphorm/compile_context.h>    // CompileContext (Runtime::ctx, by value)
#include <transphorm/diagnostic.h>         // DiagnosticEngine (Runtime::diag, by value)
#include <transphorm/ir_core.h>            // IR, Function
#include <transphorm/ir_instruction.h>
#include <transphorm/module_dep_hash.h>    // ModuleCompileState::writtenDeps (by value)
#include <transphorm/module_facts.h>       // ModuleCompileState::writtenFacts (by value)
#include <transphorm/opt_level.h>
#include <transphorm/registry_hooks.h>     // HookRun
#include <transphorm/type_registry.h>

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <atomic>
#include <mutex>
#include <exception>

struct PipelineConfig;   // cfg/pipeline.h -- by reference and as a return type only
struct PipelineResult;   // cfg/pipeline.h -- BackendJobState's ctor / dtor are out of line
struct WorkStealingJob;  // work_stealing_pool.h -- held by pointer
struct ChargingBuilt;    // actor_charging.h -- by reference
struct ChargingJob;      // phorm_runtime.cpp -- by shared_ptr
struct ChargingRecord;   // actor_charging.h -- by pointer / reference

// ============================================================================
// IR Dumping
// ============================================================================

// Dump IR to stdout for debugging
void dumpIR(const IR& ir);

// Convert OptLevel to PipelineConfig
PipelineConfig optLevelToConfig(OptLevel level);

// The progressive pass ladder: phase 0 runs no optional pass, each phase up to 8 adds one
// (ConstProp, CopyProp, CSE, StrengthReduce, DCE, LICM, TCO, Peephole). A synthetic
// per-pass attribution view (`dump-phase`), not an -O level.
PipelineConfig phaseLadderConfig(int phase);

// ============================================================================
// Backend (Loop A) fork-join state
// ============================================================================

// One module's backend (Loop A) fork-join state -- the join counter plus the
// deferred diagnostics that must survive the flood so they can be consumed at the
// drain. Its home follows the composer: a stack local for the synchronous
// runPipeline / LSP path (flood then drain in one call), a PerModule field for the
// cross-module scheduler (flood in the front-end task, drain in a continuation
// across a stack/thread boundary). Per-function backend timing is recorded via the
// Backend JobScope (compile_timing.h); ctLoopA only selects the extra per-pass
// (cfg_pass_timer) breakdown fed into compile_timing.
// Callgraph-order release for the IPA clobber flood (floodKeyedBackendJobs). Every job is
// registered (claimable) up front; a component's jobs are QUEUED only once every component
// it calls has finished, so a callee's clobber mask exists before any caller is allocated.
// The per-dependency form of a level barrier: no thread ever waits for a whole level, and
// nothing blocks the flooding thread, so the module interface publishes right after.
struct CallOrderRelease {
    std::vector<uint32_t> sccOf;                                  // per function index
    std::vector<std::vector<WorkStealingJob*>> sccJobs;     // per component: registered, unqueued
    std::vector<std::vector<uint32_t>> sccCallers;                // per component: distinct callers
    std::unique_ptr<std::atomic<uint32_t>[]> calleesLeft;         // per component: unfinished callees
    std::unique_ptr<std::atomic<uint32_t>[]> jobsLeft;            // per component: unfinished jobs
    std::vector<std::vector<size_t>> sccMembers;                  // per component: its function indices
};

struct BackendJobState {
    // Out of line (phorm_runtime.cpp): building or destroying `results` needs
    // PipelineResult complete, and this header does not include cfg/pipeline.h.
    BackendJobState();
    ~BackendJobState();

    std::atomic<size_t> remaining{0};                    // outstanding per-function jobs
    CallOrderRelease callOrder;                          // IPA clobber flood only; see above
    std::vector<PipelineResult> results;                 // per-function CFG diagnostics (printed in func order at drain)
    bool ctLoopA = false;                                // PHORM_COMPILE_TIMINGS -> per-pass breakdown
    // A per-function backend job that throws (e.g. a RegRewrite / verifier
    // failure) must NOT be lost: without this the flood lambda would skip its
    // `remaining` decrement and drainBackendJobs' helpUntil(remaining==0) would
    // spin forever. The flood lambda catches, records the FIRST exception here
    // (later throwers are dropped -- one clean error is enough), and always
    // decrements `remaining`; drainBackendJobs rethrows it on the caller once all
    // jobs have quiesced. `hasError` is the lock-free happy-path check.
    std::atomic<bool> hasError{false};
    std::mutex errorMtx;                                 // guards firstError
    std::exception_ptr firstError;                       // first backend-job throw, rethrown at drain
};

// ============================================================================
// Type Check Result
// ============================================================================

struct TypeCheckResult {
    bool success;
    std::string errorMessage;
    ~TypeCheckResult() {}
};

// ============================================================================
// Runtime - Holds shared state for compilation and execution
// ============================================================================

struct ProgramImage;
struct Program;            // ast.h -- held by unique_ptr, passed by reference
class TypeChecker;         // type_checker.h -- likewise
struct ResolutionRecord;   // type_checker.h -- LSP sinks, by pointer
struct UfcsRecord;
class IRGen;   // programGen_ keeps the program's IRGen alive for the import closure
class ModuleWriter;   // populateModuleWriter serializes the interface via the one writer path

struct Runtime {
    // The Runtime owns this compilation's shared context (type + callable registries, rodata + global
    // segments). Every IR/IRGen it builds references this one context, so a module's persistent IR, its
    // comptime evalIRs, and the program IR all share one segment pair. `types`/`callables` are convenience
    // references into it.
    // Owned through a pointer so a run whose image is complete can free the whole compile context
    // before main; `ctx`, `types` and `callables` are views into it and
    // must not be used once it is released (compileStateReleased_ and a null ctxStorage_).
    std::unique_ptr<CompileContext> ctxStorage_ = std::make_unique<CompileContext>();
    CompileContext& ctx = *ctxStorage_;
    TypeRegistry& types = ctx.types;
    CallableRegistry& callables = ctx.callables;
    DiagnosticEngine diag;
    std::filesystem::path sourcePath;  // Source file path (for resolving module imports)
    std::vector<std::string> programArgs;  // Command-line arguments for main(int argc, char** argv)

    // `dump-code`: run() compiles exactly as for a run, then keeps the program's final code in
    // codeDump() instead of running main. kind "" = run normally; "ir" = the post-pipeline IR;
    // "asm" / "bytes" = what the JIT placed, as it stands after Pass 4. `phase` >= 0 swaps the
    // pipeline for the pass ladder (phaseLadderConfig).
    struct CodeDumpRequest {
        std::string kind;
        bool includeImported = false;
        int phase = -1;
    };
    CodeDumpRequest codeDumpRequest;
    const std::string& codeDump() const { return codeDump_; }

    // run(): called on the program's IR right after IRGen, before the backend. For a
    // test that needs IR no source construct produces yet (e.g. a vector value) to go
    // through the real pipeline and both engines. Empty = nothing.
    std::function<void(IR&)> afterIrGen;

    // `--aot`: run() compiles exactly as for a run, then writes this exe (aot_image.h) instead
    // of running main. Empty = run normally.
    std::filesystem::path aotOutput;
    // `--subsystem`: which executable that is.
    AotSubsystem aotSubsystem = AotSubsystem::Console;
    // `--aot-shared`: `aotOutput` is a shared library of this module instead, which the program
    // only imports; the module's exports are its C entry points and the import closure's roots.
    // Empty = an executable.
    ISymbol aotSharedModule;
    // `--aot-static`: a module compile also archives what the module owns as this static
    // library, from its pipelined IR before the pmod releases the bodies.
    // Empty = an ordinary module compile. `aotLibrary` is what the image linking it must provide.
    std::filesystem::path aotStaticOutput;
    AotLibraryManifest aotLibrary;
    // `--preempt` with `--aot-static`: the archive also holds the module's charging versions for
    // actor code.
    bool aotPreempt = false;
    // Set on a charging build's Runtime (buildActorCharging): its pmod carries this record.
    const ChargingRecord* chargingRecord = nullptr;
    // The program link's charging builds, built or loaded once each: the modules the program's
    // actor code calls, and those its linked modules' actor code names through stubs (linkCharging).
    std::unique_ptr<ChargingBuilt> linkCharging_;
    ChargingBuilt& linkCharging();
    // A stub's resolution: `module`'s charging build ran at this link and made no version of
    // `plainMangled` (a function it does not charge), so a call to its stub is a call to the plain
    // function -- what that build's own code calls for it.
    bool chargingBuildLacks(ISymbol module, ISymbol plainMangled) const;
    // A stub to `module`'s charging version met by the program link's closure (IRGen::resolveOrServe):
    // `module`'s charging build is run (or loaded) now, once, when this is the program's link and the
    // build has not run; true when it ran. Demand comes from the stub-bearing bodies the program
    // actually links, not from every module imported -- a program with no actor code builds nothing
    // (actor_preempt_variants.md). Only inside the link window (chargingLinkOpen_): a charging build
    // nests a Runtime, which must not happen inside a module job.
    bool demandChargingAtLink(ISymbol module);
    // Set while beginModuleBackend links the program's closure and its actor code (the link window).
    bool chargingLinkOpen_ = false;
    // A served specialization's checked AST built again from its template, by a checker made for
    // it (the program's is gone by its link): TypeChecker::specializedAstFor.
    const Node* specializationAstFor(CallableInfo* served);
    // This Runtime compiles a module's charging build (compileChargingVersions), not the module:
    // its IR is labeled so (IR::buildUnit) from the front end on.
    bool chargingBuild = false;

    // The registry's hook runner (CallableRegistry::setHookRunner). In registry_hooks.cpp.
    void runRegistryHooks(const std::vector<HookRun>& runs);
    // The checker of the unit being compiled, while it checks.
    TypeChecker* activeChecker_ = nullptr;
    // The other modules whose handlers this compile ran: the unit's pmod depends on their source.
    FlatSet<ISymbol> hookRanModules_;

    static void printTimings();
    // The default module search paths on the calling thread, once per thread. See the definition.
    static void ensureDefaultSearchPaths();
    // `--flag mem-report` phase mark: elapsed time, private and PEAK private bytes, live
    // module Runtimes, live AST nodes and IR functions, labelled `what` (and `module` when
    // non-null). Called at Runtime::run's phase boundaries and each module's milestones in
    // the parallel compiler; the peak rises only in the phase that raised it.
    static void memPhase(const char* what, const char* module);
    // Job-record compile-timing report: aggregates the per-job exclusive-time records into per-stage / per-module /
    // per-thread / wall / effective-parallelism. The single source of compile timing.
    static void printJobTimings();

    Runtime();
    ~Runtime();

    // Add a directory to search for .pmod files
    void addModuleSearchPath(const std::filesystem::path& path);

    // Parse source code. `moduleName` (if non-empty) tells the parser the
    // source IS that module: it sets `moduleName_` on the parser so the
    // module's own decls are stamped with that module as their provenance
    // (rather than "(local)"). Used by the LSP path when compiling a known
    // module file fresh so cross-module goto-def / hover match on it.
    // (There is no auto-import; the parser injects nothing.)
    std::unique_ptr<Program> parse(const Strng& source,
                                    const std::string& sourceName,
                                    ISymbol moduleName);

    // Type check an AST
    bool typeCheck(Program& program);
    // Lifecycle-owning overload : the caller's IRGen becomes the lifecycle
    // base (typeCheck's comptime evals will pre-synthesise struct/enum glue
    // into gen's heldIR rather than into their own throwaway evalIR). The
    // same gen is then reused by the generateIR overload below so the
    // synthesised bodies stay in the IR the JIT compileAll walks. Runtime::run
    // and generateIR(source, level) use this through compileFrontEnd.
    bool typeCheck(Program& program, IRGen& lifecycleGen);
    // LSP overload — installs the resolution / UFCS sinks on the typechecker
    // for the duration of this call. Either pointer may be null to disable
    // its collector independently. The non-LSP `typeCheck(Program&)` overload
    // does no extra work, so this overhead is opt-in.
    bool typeCheck(Program& program,
                   std::vector<ResolutionRecord>* outResolutions,
                   std::vector<UfcsRecord>* outUfcs);

    // Generate IR from type-checked AST. The level matters: IRGen-level
    // decisions (loop rotation via shouldRotateLoop, etc.) key off optLevel_,
    // so a path that wants the real -O2 codegen must lower at O2 — otherwise
    // IRGen's lowering silently disagrees with an O2 CFG pipeline.
    std::unique_ptr<IR> generateIR(Program& program, OptLevel level);
    // Reuse-caller-owned-IRGen overload : companion to the typeCheck lifecycle
    // overload above ; keeps synthesized dtor/copy/move Function bodies in the
    // same IR the JIT ships.
    std::unique_ptr<IR> generateIR(Program& program, OptLevel level, IRGen& gen);
    // Compile a whole program the way run() does, up to IR (not pipelined): its import DAG,
    // parse, type-check, IRGen. For callers that inspect or pipeline the IR themselves. The IR is
    // owned by this Runtime (retainedIR_) and lives as long as it. Null on error, with the
    // diagnostics in `diag`. Needs an open CompileSession (the imports live in the module store),
    // which the caller holds -- conphorm holds one for the whole suite.
    IR* generateIR(const Strng& source, OptLevel level);

    // The funcIds the program holds, minted-at-run-time slots included. After an image run the
    // compile context (and `callables` with it) is gone, so this reads the image's slots; any other
    // run still has its registry.
    uint32_t programFuncIdCount() const;

    // Run CFG pipeline on all functions (required for execution)
    void runPipeline(IR& ir, OptLevel level);

    // Same as runPipeline(IR&, OptLevel) but with a caller-provided
    // PipelineConfig. Used by the bench tool's phase-trace intrinsic
    // to enable a progressive subset of optimization passes for
    // per-phase IR snapshots.
    void runPipeline(IR& ir, const PipelineConfig& config);

    // --- Module backend stages ---
    // runPipeline is `beginModuleBackend` -> per-function pipeline (Loop A) ->
    // `synthesizeBackendTail`; finishModuleBackend is runPipeline -> serializeModule.
    // Exposed as separate stages so the cross-module scheduler can interpose:
    // run the pre-step, flood the per-function jobs onto the shared pool, then
    // run the tail + serialize as continuations when they drain. Called in
    // sequence they are byte-for-byte the single-method form ("serial = N=1").

    // Module-level pre-step: import-materialize (lazy IR), inter-procedural
    // may-suspend analysis, and pipeline the initFunction. Must precede the
    // per-function jobs (may-suspend feeds each function's drop-elaboration).
    void beginModuleBackend(IR& ir, const PipelineConfig& config);
    // The whole-IR facts each function's pipeline reads, computed before any of them runs:
    // may-suspend (drop elaboration), the actor charging split (or, on the program, its link),
    // and the early purity run (the vectorizer's lane calls, pure-call CSE). Both backend paths'
    // pre-step: beginModuleBackend, and the cross-module scheduler's may-suspend task.
    void computeFunctionFacts(IR& ir);

    // The program's actor-reachable code calls the
    // charging versions of the imported functions it calls: each module they live in gets a
    // charging build, transitively, and the calls are pointed at them and linked. No-op for a
    // program without actors.
    void linkActorChargingVersions(IR& ir);
    // A module compile's half of the same split (splitSharedActorFunctions): the module's own
    // actors call charging versions of what its exported, or otherwise shared, functions reach,
    // so an importer never pays for an actor it does not run (measured 3.3x on fib). No-op without
    // actors, and in a charging build, where every function is already a charging version.
    void splitModuleActorFunctions(IR& ir);
    // Code outside this compile calls `f` by name: an exported function of the module `ir` is
    // being compiled as. A program exports nothing.
    bool calledFromOutside(const IR& ir, const Function& f);
    // `module`'s charging build: compiled again from source in its own Runtime, the modules its
    // charging versions call built first (imports form a DAG), its functions renamed and charged
    // (makeChargingVersions), pipelined, and published to the spec store. Recorded in `built`;
    // a module already there is not built again. demandCharging, then awaitCharging.
    void buildActorCharging(ISymbol module, ChargingBuilt& built);
    // Start `module`'s charging build on the compile pool unless it has one, and return. The
    // builds run in parallel: a build's first phase (its front end, which finds the modules its
    // versions call, and demands their builds) needs nothing from any other build; its second
    // (the versions, the pipeline, the cache file) starts once each of those modules' second
    // phase has finished, since a call is pointed at a callee's version only when that build has
    // one. No build waits on another: a finished one starts its dependents.
    void demandCharging(ISymbol module, ChargingBuilt& built);
    // Help the pool until every build demanded of `built` has finished; rethrows the first error,
    // else registers the static libraries' charging callables the builds met.
    void awaitCharging(ChargingBuilt& built);
    void registerChargingLibrary(ISymbol module);
    // The two phases of one build (ChargingJob, phorm_runtime.cpp), run as pool tasks.
    void chargingPhaseOne(const std::shared_ptr<ChargingJob>& job, ChargingBuilt& built);
    void chargingPhaseTwo(const std::shared_ptr<ChargingJob>& job, ChargingBuilt& built);
    // Records `job` finished (built.mutex held): starts each dependent whose last callee it was.
    void chargingJobDone(ChargingJob& job, ChargingBuilt& built);
    // demandCharging with built.mutex held; `dependent`, when set, waits for this build.
    void demandChargingLocked(ISymbol module, ChargingBuilt& built, const std::shared_ptr<ChargingJob>& dependent);
    // A charging build's front end: `module` (its source `source`) compiled again in its own
    // Runtime, its imports' facts applied. `callees`: the modules its versions call.
    std::unique_ptr<Runtime> chargingFrontEnd(ISymbol module, const std::filesystem::path& source,
                                              const std::filesystem::path& pmod, OptLevel level,
                                              std::vector<ISymbol>& callees);
    // A charging build's back end, once every callee module's build is in `built`: the functions
    // renamed and charged, and pipelined. Fills `record` but its calledModules.
    void chargingBackEnd(Runtime& crt, ISymbol module, OptLevel level, ChargingBuilt& built,
                         ChargingRecord& record);
    // Both halves, the callee modules' builds between them (the AOT static library's --preempt):
    // returns the Runtime whose IR holds the charging versions.
    std::unique_ptr<Runtime> compileChargingVersions(ISymbol module, const std::filesystem::path& source,
                                                     const std::filesystem::path& pmod, OptLevel level,
                                                     ChargingBuilt& built, ChargingRecord& record);

    // Pipeline the module's init function (global-variable initialization) -- the
    // one function NOT covered by the per-function flood: it is a separate IR member
    // (ir.initFunction, not in ir.functions) and carries an entryBlock guard the
    // regular Loop-A functions lack. Runs after may-suspend (it reads those flags
    // like any pipeline) and before the flood. No-op if there is no init function.
    void pipelineInitFunction(IR& ir, const PipelineConfig& config);

    // Pipeline one function: CFG build + the per-function pipeline. Returns the
    // CFG diagnostics deferred (so a parallel caller prints them in a
    // deterministic order after the join) and sets func->pipelined. The unit the
    // cross-module scheduler spawns as a per-function backend job. No-op (empty
    // result) if func is null or already pipelined. Throws, without running anything, for a
    // func whose pipeline already threw (func->pipelineFailed): its body is partly rewritten.
    // `ir` is the function's owner: its rodata is stamped into the config here, the one
    // point every backend path passes through, so no path can pipeline without it.
    PipelineResult pipelineOneFunction(IR& ir, Function* func, const PipelineConfig& config);

    // Loop A composed as flood + drain primitives over a BackendJobState, so the
    // synchronous runPipeline and the cross-module scheduler share one
    // implementation (the scheduler floods in the front-end task and drains in a
    // continuation; runPipeline floods then drains in place). At N=1 these are
    // byte-for-byte a single inline loop.

    // Init the module's fork-join state (timing flags + sized per-function slots).
    // Idempotent per st; called by floodBackendJobs and by the serial path.
    void initBackendJobState(IR& ir, BackendJobState& st);

    // Pipeline function i with the Loop-A timing/probe overlay, writing its slot
    // in st. The un-timed fast path delegates to pipelineOneFunction. The unit a
    // keyed per-function backend job runs; no-op if i is out of range, null, or
    // already pipelined (a concurrent stealJobFor may have driven it).
    void pipelineOneFunctionTimed(IR& ir, size_t i, const PipelineConfig& config, BackendJobState& st);

    // Flood each un-pipelined function as a keyed per-function backend job onto the
    // shared pool (keyed by Function* so a dependent module's comptime can drive a
    // specific one via stealJobFor), bumping st.remaining. Does NOT drain -- returns
    // once the jobs are queued (frees the front-end stack for the scheduler).
    void floodBackendJobs(IR& ir, const PipelineConfig& config, BackendJobState& st);

    // Drain this module's flooded jobs: helpUntil(st.remaining==0), then emit the
    // deferred CFG diagnostics + PHORM_COMPILE_TIMINGS report. Keyed jobs self-reclaim
    // at their pops, so there is no bulk clear here.
    void drainBackendJobs(IR& ir, const PipelineConfig& config, BackendJobState& st);

    // Emit the deferred per-function CFG diagnostics (func order) + the ctLoopA
    // probe/pass-timing report. Shared by drainBackendJobs and the serial path;
    // `tag` is "parallel"/"serial" for the report headers.
    void finishBackend(IR& ir, const PipelineConfig& config, BackendJobState& st, const char* tag);

    // Per-module serial tail, run after that module's per-function jobs drain:
    // materialize the final-program import closure, synthesize enum lifecycle +
    // coroutine/actor frame-destructor sibling functions, and pipeline those new
    // functions (themselves per-function jobs). A no-op tail for modules with no
    // enums/coroutines/actors.
    void synthesizeBackendTail(IR& ir, const PipelineConfig& config);
    // serializeModule is declared below, after ModuleCompileState.

    // Compile source to .pmod module file at the given optimization level.
    // Functions in the resulting pmod are uniformly post-pipeline at `level`,
    // and the output filename includes an opt-level prefix (see
    // module_format.h::getModuleFilename) so multiple levels can coexist.
    // sourcePath must be set before calling. Returns true on success.
    // Front-end a module into compileState_ (parse/typecheck/IRGen), returning
    // true on success. The caller then drives the decomposed backend over
    // compileState() -- beginModuleBackend -> flood -> [publish] -> drain ->
    // synth -> serialize -- so the cross-module scheduler can publish the
    // interface between flood and drain and defer the drain to a continuation.
    // Keeping the state in the member (not a local) lets a dependent's comptime
    // serialize one of this module's live Functions on demand (compiledIR()).
    bool runFrontEnd(const std::filesystem::path& outputPath, OptLevel level);

    // Persistent state produced by a module's front-end (parse/typecheck/IRGen)
    // and consumed by finishModuleBackend. Owns program/gen/checker as well as
    // the IR so the parsed AST + exports stay alive through the backend's
    // serialization (generic-template blobs reference the parsed AST): a
    // front-end that returns before the backend runs must keep them alive
    // explicitly. Split so the interface can be published from this state after
    // the front-end and the backend deferred onto the WS pool.
    struct ModuleCompileState {
        std::unique_ptr<Program> program;
        std::unique_ptr<IRGen> gen;
        std::unique_ptr<TypeChecker> checker;
        std::unique_ptr<IR> ir;
        ISymbol moduleNameSym;
        uint64_t srcHash = 0;
        std::filesystem::path outputPath;
        OptLevel level = OptLevel::O0;
        // Digest of the module's own globals when publishModuleInterface put them in the published
        // bytes; serializeModule throws if they changed, since dependents built their blocks from those.
        std::optional<uint64_t> publishedGlobalsDigest;
        // What serializeModule's image recorded as backend facts: the store publishes them to
        // dependents compiled in this process, which consume them as an image load would.
        ModuleFacts writtenFacts;
        // And its dependency table: what the store entry was built against, the record a later
        // compile in this process judges the entry's reuse by (never the pmod, which another
        // process may replace).
        std::vector<ModuleDepHash> writtenDeps;
        // Out of line, so this header does not need IRGen's definition to destroy `gen`.
        ~ModuleCompileState();
    };

    // Front-end half: read source, parse, type-check, IRGen. Returns the
    // persistent state (nullptr on error). The module's interface is fully
    // determined once this returns; the backend can then be deferred.
    std::unique_ptr<ModuleCompileState> compileModuleFrontEnd(
        const std::filesystem::path& outputPath, OptLevel level,
        const std::function<void(const Program&)>& prepareHost);

    // Backend half: CFG pipeline (per-function fan-out) + serialize the pmod.
    // Appends cfg/serialize timings to st.mt, then pushes it to moduleTimings.
    bool finishModuleBackend(ModuleCompileState& st);

    // Serialize the pipelined module to its .pmod (populate + setIR + write) and
    // fold its per-stage timings into the process-wide buckets. The final backend
    // continuation after runPipeline (see the module-backend stages above).
    // Returns false on write failure.
    bool serializeModule(ModuleCompileState& st);

    // Populate a ModuleWriter with the module's INTERFACE (exports, templates,
    // deps, globals, externs) from the front-end outputs. Shared by
    // finishModuleBackend and the interface-only publish so there is one
    // interface-emit path. Does NOT setIR.
    void populateModuleWriter(ModuleWriter& writer, IR& ir, TypeChecker& checker,
                              ISymbol moduleNameSym, uint64_t srcHash);
    // The phases populateModuleWriter runs, in order; each adds one group of interface entries.
    void exportFunctionsToWriter(ModuleWriter& writer, IR& ir, TypeChecker& checker,
                                 ISymbol moduleNameSym);
    void exportStructsToWriter(ModuleWriter& writer, IR& ir, TypeChecker& checker,
                               ISymbol moduleNameSym);
    void exportGenericsToWriter(ModuleWriter& writer, TypeChecker& checker, ISymbol moduleNameSym);
    void exportConcreteInlinesToWriter(ModuleWriter& writer, TypeChecker& checker,
                                       ISymbol moduleNameSym);
    void exportRegistrationsToWriter(ModuleWriter& writer);
    void exportActorsToWriter(ModuleWriter& writer, TypeChecker& checker, ISymbol moduleNameSym);
    void exportDependenciesToWriter(ModuleWriter& writer, const IR& ir, TypeChecker& checker);
    void exportGlobalsToWriter(ModuleWriter& writer, IR& ir, TypeChecker& checker);
    void exportExternsToWriter(ModuleWriter& writer, IR& ir, TypeChecker& checker);

    // Early-interface publish: interface-only pmod bytes from a front-ended
    // module (no IR/backend). A dependent loadInterfaces them via openFromBuffer.
    std::vector<uint8_t> publishModuleInterface(ModuleCompileState& st);
    // Build the synthesized lifecycle members of the module's exported types, un-pipelined, before
    // the flood: the flood pipelines them as ordinary backend jobs, and the scheduler runs those
    // jobs to completion before publishModuleInterface, so a dependent's front end always finds
    // them published, built by the backend. Returns the members.
    std::vector<Function*> synthesizeExportedLifecycle(ModuleCompileState& st);

    // This module's post-pipeline IR, kept alive via the ModuleLoader
    // live-Runtime hoist so a dependent's comptime can serialize one of its Functions
    // on demand (per-function serialize-on-demand serve). null if this Runtime did not
    // compile a module (or its state was already consumed).
    const IR* compiledIR() const { return compileState_ ? compileState_->ir.get() : nullptr; }
    // The front-end state runFrontEnd produced, so the cross-module scheduler can
    // drive the decomposed backend over it. null before runFrontEnd (or after reset).
    ModuleCompileState* compileState() { return compileState_.get(); }
    // Functions and instructions this Runtime still holds, summed over every IR
    // it owns. For `mem-report`'s sizing of the module store.
    void retainedIrCounts(size_t* functions, size_t* instructions) const;
    // Read-from-disk: adopt a compile state built by deserializing a fresh pmod (no front-end ran),
    // so compiledIR() serves this module's Functions to a recompiled consumer exactly as a live compile
    // would. The reconstructed IR carries the module's post-cc_lowering bodies + rodata + globals.
    void setCompileState(std::unique_ptr<ModuleCompileState> st) { compileState_ = std::move(st); }

    // Compile and execute source code (convenience method)
    // Debug output controlled by g_dump_ir and g_dump_trace globals
    std::optional<int64_t> run(const Strng& source, OptLevel level);

    // Compile a source's transitive import DAG through the parallel-first driver and import the
    // published closure into this Runtime's registry, factored out for the entries that do not go through run() (tryTypeCheck, the LSP). Idempotent (warm store + per-consumer import cache); a no-op when the source imports nothing.
    void precompileImports(const std::string& sourceText);
    // The same import, of a closure ALREADY published in the store: discovered, never compiled.
    // A charging build's front end (at the program link, every module of its closure built by the
    // program's compile); `importer` is the charged module's source, which its imports are found from.
    // Throws naming a module of the closure that is not published.
    void importPublishedClosure(const std::string& sourceText, const std::filesystem::path& importer);

    // Compile, execute, and capture stdout
    // Attempt to type check, returning result with error message if failed
    TypeCheckResult tryTypeCheck(const Strng& source);

    // Reset for reuse (clears diagnostics but keeps registries)
    void reset();

private:
    // run()'s and generateIR(source, level)'s shared front half: the program's import DAG, parse,
    // then type-check with a fresh programGen_ as the lifecycle base. Null on error (diagnostics in
    // `diag`, not printed). A Runtime compiles ONE program -- its registries keep every symbol the
    // first one declared -- so a second call throws.
    std::unique_ptr<Program> compileFrontEnd(const Strng& source, OptLevel level);
    // run()'s compile half: front end, post-expansion dump, IRGen. Null when run() must return
    // `result` now (a compile error leaves it nullopt; --expand-macros sets 0).
    std::unique_ptr<IR> compileProgramIR(const Strng& source, OptLevel level,
                                         std::unique_ptr<Program>& ast,
                                         std::optional<int64_t>& result);
    // run()'s backend: the pipeline, the link barrier, and the outputs that end a compile-only
    // run (ir dump, AOT, norun). True when run() returns 0 now.
    bool compileBackendAndDump(IR& ir, OptLevel level, bool dumpPlaced);
    // run()'s release of the compile-only state once the session is closed.
    void releaseCompileState(std::unique_ptr<Program>& ast, IR& ir);
    // run()'s execution through an Interpreter (JIT or interpreted). True when it finished the run
    // with `result`; false when the whole program is the image, to be run after the Interpreter is gone.
    bool runInterpreted(std::unique_ptr<IR>& ir, bool dumpPlaced, uint64_t stragglersBefore,
                        std::optional<int64_t>& result);
    bool programCompiled_ = false;
    // The AST generateIR(source, level) compiled, kept while its IR may still be pipelined.
    std::unique_ptr<Program> programAst_;

    // The program IR this Runtime compiled (run() or generateIR(source, level)), kept alive for
    // the REST OF THIS RUNTIME'S LIFETIME. For run(), so the exit-time leak report can still name
    // its call sites.
    //
    // The interpreter records an allocation's site as an IR Instruction*, and
    // phorm_dump_allocs resolves it by walking the IR's block ranges. That dump
    // runs AFTER run() returns (the numbers only mean anything once main and
    // __phorm_fini are done), so a run()-local IR would be freed memory by then,
    // and a just-freed IR usually still reads as plausible.
    //
    // Retaining beats clearing the lookup on the way out: it keeps the Phorm
    // call-site names the report exists for.
    std::unique_ptr<IR> retainedIR_;

    // The IRGen that produced the current program IR, kept alive so runPipeline can
    // drive its demand-driven import closure (the IRGen is otherwise local to generateIR).
    // Its ir() identifies which IR it owns; the closure is a no-op unless kLazyIr.
    std::unique_ptr<IRGen> programGen_;
    IR* programIR_ = nullptr;   // the IR programGen_ produced (generate() nulls the IRGen's own ir_)
    // Set once run() has freed the compile-only state: this Runtime can
    // run what it compiled but can no longer compile, so parse() throws.
    bool compileStateReleased_ = false;

    // Staged compile: compileToModuleStaged front-ends the module (program/gen/
    // checker/IR) and then, between the interface publish and the backend, holds that
    // state here rather than in a method local, so the interface-publish callback and
    // finishModuleBackend both operate on the same live state within the one compile.
    std::unique_ptr<ModuleCompileState> compileState_;

    // run()'s image: the program's code, dispatch table and the rest of what the run reads. A
    // member, not a run() local, because the leak report runs after run() returns and still
    // symbolizes native call sites through it.
    std::unique_ptr<ProgramImage> image_;

    // Set by run() when a panic's teardown left actors or threads running (phorm_stop_runtimes):
    // their bodies can still reach everything above, so ~Runtime leaks it instead of freeing it.
    bool keptMemory_ = false;

    std::string codeDump_;   // what codeDumpRequest asked run() for
};

// Assign Function::callSccId and Function::sccExternalCallees over this module's callgraph
// (Tarjan). Returns the condensation. MUST run before the backend flood registers any
// job: it is the last single-threaded point that can walk every body, and the ids are what
// keep the per-function wait graph acyclic (see the fields' comments in ir_core.h).
// floodKeyedBackendJobs calls it; both flood paths go through that.
struct CallComponents {
    uint32_t count = 0;
    std::vector<std::vector<uint32_t>> calleeSccs;   // per component: distinct in-module callees
};
CallComponents assignCallSccIds(IR& ir);

// Flood every un-pipelined function of `ir` as a keyed backend job, shared by BOTH flood
// paths (Runtime::floodBackendJobs and the ParallelCompiler). `work(i)` pipelines function
// i and must capture its own exceptions; `finish(i)` retires it from the caller's completion
// accounting. Every job is claimable (keyed) before this returns. Under ipa-clobber the jobs
// are QUEUED in callgraph order (st.callOrder) -- released between work and finish, so a
// caller is queued only after its callee's result is visible and before the module can be
// observed complete; otherwise all are queued at once. Increments st.remaining per job.
// `topLevelOnly(i)` marks function i's job Job::topLevelOnly.
// `componentDone` runs once per call-graph component, on the thread that finished its last job and
// before any caller component is released: its members' bodies are final, and so are its callees'.
// `workAfter` is the longest chain of work that waits for this module, in source bytes; where the
// pool ranks its jobs, a function's rank is that plus the chain of its callers in the module.
void floodKeyedBackendJobs(IR& ir, BackendJobState& st, const std::function<void(size_t)>& work,
                           const std::function<void(size_t)>& finish,
                           const std::function<bool(size_t)>& topLevelOnly,
                           const std::function<void(const std::vector<size_t>&)>& componentDone,
                           uint64_t workAfter);

// A module compiled on its own, as `phorm -c` does: its imports first, then the module itself
// to `pmod`. With a non-empty `archive`, also archived as a static library, its manifest
// copied to `library` when non-null; `preempt` adds its charging versions for actor code.
// False when the compile reported
// errors (printed); throws for the rest.
bool compileModuleFile(const std::filesystem::path& source, const std::filesystem::path& pmod,
                       OptLevel level, const std::filesystem::path& archive, bool preempt,
                       AotLibraryManifest* library);
