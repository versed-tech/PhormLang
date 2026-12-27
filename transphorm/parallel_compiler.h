#pragma once

#include <transphorm/module_dep_hash.h>   // ModuleDepHash (depInterfacesUnchanged, recordedTable)
#include <transphorm/module_loader.h>   // ISymbol, ModuleLoadFlags, CallableRegistry + findSource/scanSourceImports

#include <atomic>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

// Parallel-first module-compilation driver: the sole module-compilation path.
//
// It owns its OWN dependency DAG + name-keyed PerModule store + readiness scheduler +
// a ledger-free loader (module state keyed by module name in the store, NOT thread_local;
// no parse()-drives-loading recursion). It reuses the
// per-function phase primitives unchanged (runFrontEnd / beginModuleBackend /
// floodBackendJobs / synthesizeBackendTail / serializeModule). It builds its own DAG from
// source, detects cycles (dumps behind PHORM_DUMP_DAG), and schedules the whole DAG into the
// store leaves-first.
class ParallelCompiler {
public:
    // Compile the whole dependency DAG rooted at `roots` (leaves-first, concurrently) and register
    // the results into `callables`. The sole module-compilation entry point. Throws on failure.
    void compile(const std::vector<std::pair<ISymbol, std::filesystem::path>>& roots,
                 CallableRegistry& callables, ModuleLoadFlags flags);

    // The whole DAG's SOURCE modules, leaves-first (topo order) as (qualifier, pmodPath). Valid after
    // compile(). Runtime::precompileImports imports these into the top-level PROGRAM's registry (in this order, so the
    // program's dep-globals accumulator is built leaves-first like any module's) before it compiles and
    // runs the program -- the program is the DAG's implicit root and consumes the whole closure.
    std::vector<std::pair<ISymbol, std::filesystem::path>> orderedSourceModules() const;

    // The DAG rooted at `roots` (each with the file it is imported from), discovered as compile()
    // discovers it and compiled into nothing, for a consumer whose whole closure is already
    // published: a charging build at the program link, which needs only orderedSourceModules().
    // Never a compile, so never a module birth: two charging builds of overlapping closures in
    // flight at once cannot replace each other's module Runtimes (storeBirthRuntime).
    void discover(const std::vector<std::pair<ISymbol, std::filesystem::path>>& roots);

private:
    // One module in the driver's own dependency DAG, discovered from source import
    // preambles (NOT pmod headers). Keyed by module qualifier in `dag_`.
    struct Node {
        ISymbol qualifier;
        std::filesystem::path sourcePath;   // "<qualifier>.phorm" (empty = external stub / leaf)
        std::filesystem::path pmodPath;     // compile output + staleness key
        std::vector<ISymbol> deps;          // direct imports, source order
        // hashSource of the source as compiled (text mode), from the one read buildDag makes of
        // it; the freshness checks compare against it. Unset when the source could not be read.
        bool sourceRead = false;
        uint64_t sourceHash = 0;
        uint64_t sourceBytes = 0;           // that read's length; 0 when unread
    };

    // Discover the DAG rooted at `roots` from source import preambles (scanSourceImports +
    // findSource) into dag_. No compiling, no pmod-header reads.
    void buildDag(const std::vector<std::pair<ISymbol, std::filesystem::path>>& roots);

    // Leaves-first topological order via gray-set DFS; throws on a circular dependency.
    std::vector<ISymbol> topoOrder() const;

    // PHORM_DUMP_DAG: nodes leaves->roots with wave level + deps + the parallelism ceiling
    // (critical-path depth vs max width).
    void dumpDag(const std::vector<ISymbol>& order) const;

    // The full transitive dependency closure of q, leaves-first, each module once. ALL of it is
    // loaded into q's registry before q's front-end (the parser drives no loading), because a
    // module may reference symbols from a transitive dep -- e.g. structs uses array's `push` via
    // string/macro.
    std::vector<ISymbol> transitiveDepsLeavesFirst(ISymbol q) const;

    // Run one module's front-end (parse -> typecheck -> IRGen), birthing its Runtime in the store.
    // The unit the scheduler spawns as an FE task. Throws on soft FE failure (runFrontEnd returned
    // false — diagnostics already emitted) so enqueueFrontEnd does NOT spawn may-suspend without a
    // compileState. `optLevel` is int to keep OptLevel out of this header.
    void runFrontEndJob(ISymbol q, int optLevel);

    // Run one module's may-suspend task: the whole-module interprocedural may-suspend fixed point,
    // once, after the module's front-end and before its per-function backend jobs (they read the
    // flags in drop-elaboration). Enqueued by the FE task on completion. It then floods the
    // per-function BE jobs and publishes the interface (publish-after-flood so a released
    // dependent's comptime can stealJobFor the now-existing keyed jobs). `optLevel` is
    // int to keep OptLevel out of this header (used to build the module's stored PipelineConfig).
    void runMaySuspendJob(ISymbol q, int optLevel);

    // Enqueue a module's FE task (front-end -> may-suspend -> flood -> publish chain) and account it
    // in `pending_`. Called at seed for the leaves and by the readiness edge for a dependent whose
    // last dep just published. The one place a module enters the schedule.
    void enqueueFrontEnd(ISymbol q, int optLevel);

    // Per-module backend-complete continuation: fired by the module's LAST per-function backend job
    // (the one that drives its BackendJobState::remaining to 0). Removes the module's backend batch
    // from `pending_` once the synth-tail + serialize job it hands off has run.
    void onModuleBackendComplete(ISymbol q);

    // Readiness edge fire: q is now in the store (published, or loaded fresh from disk), so decrement
    // each dependent's pendingDeps_ and RESOLVE any that reach 0. Factored so both a recompiled module's
    // publish (runMaySuspendJob) and a fresh module's load reuse the one path. Resolving (not enqueuing)
    // is the interface-hash refinement's hook: a dependent is decided fresh-vs-recompile only once all
    // its deps have published (so their current interface hashes are known -- see resolveModule).
    void fireDependents(ISymbol q, int optLevel);

    // Read-from-disk decision. Decide q's fate and act, called ONCE
    // per module when it becomes ready (all deps published). q is fresh iff its own pmod isPmodFresh
    // (selfCurrent_) AND no dep's INTERFACE changed (depInterfacesUnchanged -- the C#-reference-assembly
    // rule: a dep that recompiled a BODY-only edit leaves its interfaceHash unchanged, so q stays
    // loadable). Fresh -> load from disk (loadFreshModuleIntoStore) + fireDependents; else -> recompile
    // (enqueueFrontEnd, whose publish fireDependents-resolves q's own dependents). Runs on the thread
    // that drove q ready -- the main thread for a seed leaf, a worker for a dependent unblocked by a
    // recompiled dep's publish -- so loadFreshModuleIntoStore must be (and is) concurrency-safe.
    void resolveModule(ISymbol q, int optLevel);

    // The interface-hash gate: true iff, for every source dep of q, the dep's CURRENT interface hash (in
    // the published store -- getPublishedDepHashes) equals the hash q recorded for it at q's build time
    // (`recorded`: its resident store entry's table, or its pmod's for a module about to be loaded
    // from it). A recompiled-but-interface-unchanged dep therefore does NOT
    // re-stale q. Safe by construction: q is only resolved once all deps have published, so every dep's
    // current interface hash is available; an absent stored hash reads 0 and forces a recompile.
    // When a dep's interface differs and `why` is non-null, it names the dep and both hashes.
    bool depInterfacesUnchanged(ISymbol q, const std::vector<ModuleDepHash>& recorded, std::string* why);
    // The table q is judged by: its resident store entry's (ModuleLoader::storeBuiltAgainst) when
    // `resident`, else its pmod's. Null for a resident entry that recorded none.
    std::shared_ptr<const std::vector<ModuleDepHash>> recordedTable(ISymbol q, bool resident) const;
    // Why each module's own pmod was stale, recorded with selfCurrent_ when
    // `--flag recompile-reason` is on.
    std::unordered_map<ISymbol, std::string> selfStaleWhy_;

    std::unordered_map<ISymbol, Node> dag_;

    // Self-staleness (own compiler+source hash) for each source module, computed once before the run and
    // then READ-ONLY, so resolveModule reads it concurrently without a lock. This is the part of the
    // freshness decision that needs no compilation; the dep-interface part (depInterfacesUnchanged) is
    // evaluated lazily in resolveModule once the deps have published.
    std::unordered_map<ISymbol, bool> selfCurrent_;

    // Run tallies for the summary line. Atomic: resolveModule runs concurrently on worker threads.
    std::atomic<size_t> loaded_{0};       // modules loaded fresh from disk (skipped recompile)
    std::atomic<size_t> recompiled_{0};   // modules recompiled from source
    std::atomic<size_t> reused_{0};       // modules already fully built in the process store (no rebuild)

    // Readiness scheduler state, built once from dag_ before seeding and then only READ (dependents_)
    // or atomically decremented (pendingDeps_) during the run -- so the map structure is stable and
    // concurrent access is safe. dependents_[m] = the modules that import m (reverse edges);
    // pendingDeps_[m] = m's not-yet-published SOURCE deps (external stubs never publish, so they are
    // not counted). A publish of m fires the edge: decrement each dependent's pendingDeps_, and any
    // reaching 0 is enqueued (all its deps are now in the store).
    std::unordered_map<ISymbol, std::vector<ISymbol>> dependents_;
    std::unordered_map<ISymbol, std::atomic<int>> pendingDeps_;

    // A compiled module's backend starts once its front end is done AND every direct dependency's
    // backend tail has run, because its backend reads their final facts (applyImportedFacts). Two
    // bits: kGateFeDone, set by its front-end job, and kGateStarted, claimed by whichever of the two
    // finishes last (tryStartBackend, from the front-end job and from each dependency's tail). An
    // EDGE, not a wait: a backend that waited inside its job would deadlock when a dependency's
    // tail, helping the pool while it waited itself, ran that job on its own stack.
    static constexpr int kGateFeDone = 1;
    static constexpr int kGateStarted = 2;
    std::unordered_map<ISymbol, std::atomic<int>> backendGate_;
    int runOptLevel_ = 0;   // this compile's opt level, for a backend a tail starts
    void tryStartBackend(ISymbol q, int optLevel);

    // A module whose image recorded a dependency's backend facts cannot be judged -- fresh from its
    // pmod, or reusable as its resident store entry -- while that dependency is being recompiled and
    // its tail has not run: until then its facts read as none, and every such dependent would look
    // stale -- one body edit recompiling the whole tree above it, or a sound resident entry retired.
    // So its resolution waits for those tails: resolveOnTail_[d] lists the modules waiting on
    // d, factWaits_[q] counts the tails q still waits for, and the tail re-resolves q at 0. Both
    // guarded by factWaitMu_, which a tail takes only after marking itself done.
    std::mutex factWaitMu_;
    std::unordered_map<ISymbol, std::vector<ISymbol>> resolveOnTail_;
    std::unordered_map<ISymbol, int> factWaits_;
    bool deferUntilFactsFinal(ISymbol q, bool resident);
    void releaseFactWaiters(ISymbol d, int optLevel);

    // Critical-path scheduling weight: bLevel_[m] = the longest weighted path from m to the root
    // sink = own-weight(m) + max over m's dependents of bLevel_[d]. Ready modules are dispatched
    // highest-b-level-first (seed leaves + each dependents_ list sorted descending) so the longest
    // dependency chain runs gap-free instead of stalling the tail. own-weight = max(IR,AST) pmod-section bytes when a pmod exists (the
    // best empirical predictor of a module's FE+serialize chain cost), else source-file bytes.
    // Where the pool ranks its jobs (rank-jobs) it is source bytes throughout, the one unit the
    // modules and their functions share, and it ranks every job of the module.
    // Built once from dag_ + dependents_ before seeding (critpath-sched or rank-jobs), then READ-ONLY.
    std::unordered_map<ISymbol, uint64_t> bLevel_;
    // The longest bLevel_ among q's dependents: the work that waits for q's own to end.
    uint64_t workAfter(ISymbol q) const;
    // Queue one of q's module-level jobs: at q's bLevel_ where the pool ranks its jobs, else ahead
    // of the backend jobs when it `gatesDependents` (WorkStealingPool::spawnHP) or beside them.
    void spawnModuleJob(ISymbol q, bool gatesDependents, std::function<void()> fn);
    void computeBLevels(const std::vector<ISymbol>& leavesFirstOrder);

    // The scheduler's single outstanding-work counter (all queued units: FE tasks, may-suspend
    // tasks, and one backend batch per module). compile() drains on `pending_ == 0`. A module's
    // backend batch is added when it floods and removed by onModuleBackendComplete -- so a whole
    // module's per-function fan-out counts as ONE unit here, not N.
    std::atomic<size_t> pending_{0};

    // First exception thrown by any compilation-thread job. A worker must NEVER let an exception
    // escape to std::terminate (that __fastfails the process and swallows the diagnostic -- e.g. a
    // real "unresolved variable" compile error becomes a bare 0xC0000409). Each job body catches,
    // captures here (first-wins), and lets its counters unwind so the drain still completes; compile()
    // rethrows on the main thread after the drain.
    std::mutex errorMutex_;
    std::exception_ptr firstError_;
    void captureError(std::exception_ptr e);

    // Per-module scheduler phase (instrumentation for the may-suspend null-state class).
    // Values are ModulePhase ordinals; map is built once before seed and only atomically stored
    // afterward so concurrent workers are safe.
    enum class ModulePhase : int {
        None = 0,
        ResolveReuse,
        ResolveFresh,
        ResolveRecompile,
        FeEnqueued,
        FeStart,
        FeDoneOk,
        FeDoneFail,   // runFrontEnd returned false or threw -- may-suspend must not run
        MaySuspEnter,
        MaySuspOk,
    };
    std::unordered_map<ISymbol, std::atomic<int>> phase_;
    void setPhase(ISymbol q, ModulePhase p);
    static const char* phaseName(int p);
};
