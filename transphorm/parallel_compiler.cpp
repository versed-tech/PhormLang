#include <transphorm/parallel_compiler.h>

#include <platphorm/phorm_trace.h>          // TraceCategory (compileTrace)
#include <platphorm/profile_scope.h>        // PROFILE (compile-timing granularity)

#include <transphorm/compile_timing.h>       // job-record timing lifecycle
#include <transphorm/compile_trace.h>        // compileTrace free-function (this TU defines it)
#include <transphorm/ir_core.h>              // IR (the module's initFunction)
#include <transphorm/irgen.h>                // IRGen::consumeKeyedElsewhere (build once at the flood)
#include <transphorm/module_format.h>        // hashSource
#include <transphorm/module_loader.h>        // keySpecEntry, SpecEntry (the flood's component keys)
#include <transphorm/module_reader.h>        // ModuleReader::readDependencyHashes, isStaticLibrary
#include <transphorm/phorm_flags.h>          // kDumpDag, kCritPathSched
#include <transphorm/phorm_runtime.h>        // Runtime, runFrontEnd, OptLevel
#include <transphorm/pmod_file.h>            // the b-level read of a pmod's section table
#include <transphorm/read_file.h>
#include <transphorm/work_stealing_pool.h>   // WorkStealingPool (seed FE jobs on the queue)

#include <transphorm/cfg/pipeline.h>         // PipelineConfig, optLevelToConfig (stored per-module for the flood)

#include <algorithm>
#include <atomic>
#include <chrono>       // Import-stage timing (precompileImports registry population)
#include <cstdio>
#include <cstring>      // memcmp (pmod magic check in the b-level section-size read)
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <cstdarg>
#include <cstdint>

// Per-thread parallel-compile scheduler trace (PHORM_COMPILE_TRACE). Each worker writes its own
// compile_trace.<pid>.<tid>.log; each line is "@<timestamp> [t<tid>] <event>". Merge by timestamp to
// reconstruct the concurrent interleaving of an N>0 scheduler race. Preferred over
// stderr under concurrency (no cross-thread line interleaving or shared-stream contention). writef()
// no-ops when the flag is off, so the call sites are free in normal runs.
static TraceCategory g_compileTrace(kCompileTrace, "compile_trace", /*flushEachWrite=*/true);

// Shared emitter (declared in compile_trace.h) so the pool and the serve path route through the SAME
// category as the scheduler -- one merge-able per-thread stream across all three v2 paths.
void compileTrace(const char* fmt, ...) {
    if (!g_compileTrace.enabled()) return;
    va_list args;
    va_start(args, fmt);
    g_compileTrace.write(fmt, args);
    va_end(args);
}

std::string compileTraceWhere() {
    if (!g_compileTrace.enabled())
        return " (compile-trace off: --flag compile-trace=1 records the scheduler's interleaving)";
    return " compile-trace=" + g_compileTrace.threadFilePath();
}

void ParallelCompiler::setPhase(ISymbol q, ModulePhase p) {
    auto it = phase_.find(q);
    if (it == phase_.end()) return;
    it->second.store(static_cast<int>(p), std::memory_order_release);
}

const char* ParallelCompiler::phaseName(int p) {
    switch (static_cast<ModulePhase>(p)) {
    case ModulePhase::None: return "None";
    case ModulePhase::ResolveReuse: return "ResolveReuse";
    case ModulePhase::ResolveFresh: return "ResolveFresh";
    case ModulePhase::ResolveRecompile: return "ResolveRecompile";
    case ModulePhase::FeEnqueued: return "FeEnqueued";
    case ModulePhase::FeStart: return "FeStart";
    case ModulePhase::FeDoneOk: return "FeDoneOk";
    case ModulePhase::FeDoneFail: return "FeDoneFail";
    case ModulePhase::MaySuspEnter: return "MaySuspEnter";
    case ModulePhase::MaySuspOk: return "MaySuspOk";
    }
    return "?";
}

// Warm critical-path weight for one module: max(IR-section, AST-section) bytes from the pmod's
// section directory. Empirically the best per-module predictor of FE+serialize chain cost -- the IR
// section tracks concrete-code modules, the AST (template) section tracks generic modules, and the
// larger dominates. Reads only the 64-byte
// header + the section table, never the payload. Returns 0 (absent/unreadable/malformed pmod, or a
// never-compiled module) so the caller falls back to source-file size.
static uint64_t pmodSectionChainWeight(const std::filesystem::path& pmodPath) {
    std::error_code ec;
    if (pmodPath.empty() || !std::filesystem::exists(pmodPath, ec)) return 0;
    PmodReadFile f(pmodPath);
    PmodHeader hdr{};
    if (!f.read(0, &hdr, sizeof(hdr))) return 0;
    if (std::memcmp(hdr.magic, "PMOD", 4) != 0 || hdr.sectionCount >= SECTION_TYPE_END) return 0;
    uint32_t irSize = 0, astSize = 0;
    for (uint32_t i = 0; i < hdr.sectionCount; ++i) {
        SectionEntry e{};
        if (!f.read(sizeof(hdr) + uint64_t(i) * sizeof(e), &e, sizeof(e))) return 0;
        if (e.type == SECTION_IR)  irSize  = e.size;
        if (e.type == SECTION_AST) astSize = e.size;
    }
    return std::max<uint64_t>(irSize, astSize);
}

// bLevel_[m] = own-weight(m) + max over m's dependents of bLevel_[d] -- the longest weighted path
// from m to the root sink. Processed roots-first (reverse of the leaves-first topo order) so every
// dependent's b-level is final before m reads it. own-weight is the warm pmod-section weight when a
// pmod exists, else the source-file size. Requires dependents_ already built.
void ParallelCompiler::computeBLevels(const std::vector<ISymbol>& leavesFirstOrder) {
    bLevel_.clear();
    const bool ranked = WorkStealingPool::instance().ranksJobs();
    std::error_code ec;
    for (auto it = leavesFirstOrder.rbegin(); it != leavesFirstOrder.rend(); ++it) {
        ISymbol m = *it;
        auto dn = dag_.find(m);
        uint64_t own = 0;
        if (ranked) {
            own = dn->second.sourceBytes;
        } else if (dn != dag_.end() && !dn->second.sourcePath.empty()) {
            own = pmodSectionChainWeight(dn->second.pmodPath);           // warm: max(IR,AST) section
            if (own == 0) { auto sz = std::filesystem::file_size(dn->second.sourcePath, ec);
                            if (!ec) own = sz; }                          // cold: source bytes
        }
        bLevel_[m] = own + workAfter(m);
    }
}

uint64_t ParallelCompiler::workAfter(ISymbol q) const {
    uint64_t longest = 0;
    auto dit = dependents_.find(q);
    if (dit != dependents_.end())
        for (ISymbol d : dit->second) {
            auto bit = bLevel_.find(d);
            if (bit != bLevel_.end()) longest = std::max(longest, bit->second);
        }
    return longest;
}

void ParallelCompiler::spawnModuleJob(ISymbol q, bool gatesDependents, std::function<void()> fn) {
    auto& pool = WorkStealingPool::instance();
    if (pool.ranksJobs())     pool.spawnRanked(bLevel_.at(q), std::move(fn));
    else if (gatesDependents) pool.spawnHP(std::move(fn));
    else                      pool.spawn(std::move(fn));
}

// Discover the DAG from source import preambles, into the driver's own Node map: scan each module's
// imports straight from its .phorm (registry-free), resolve each dep to a warm pmod path or a
// cold source, and recurse. Nothing compiles here, and no pmod headers are read -- deps come
// only from source, which is the store-first invariant. The dag_.count(q) guard both dedups and
// stops recursion on cycles (the cycle is reported later, in topoOrder).
void ParallelCompiler::buildDag(
        const std::vector<std::pair<ISymbol, std::filesystem::path>>& roots) {
    const int optLevel = ModuleLoader::getOptLevel();

    // `importer`: the file the name is looked up from (empty for a root, the program's own import).
    // A name resolves to its source, the one file of that name (findSource refuses more), and its pmod
    // is the one beside it, so what is compiled never changes what a name means.
    std::function<void(ISymbol, const std::filesystem::path&)> collect =
        [&](ISymbol q, const std::filesystem::path& importer) {
            if (dag_.count(q)) return;
            Node& node = dag_[q];
            node.qualifier = q;
            static compile_timing::Probe probeFind("dag.findSource");
            static compile_timing::Probe probeScan("dag.scanImports");
            static compile_timing::Probe probeResolve("dag.importResolves");
            { compile_timing::ProbeScope s(probeFind);
            node.sourcePath = ModuleLoader::findSource(q, importer); }
            node.pmodPath = !node.sourcePath.empty()
                ? ModuleLoader::pmodPathFor(node.sourcePath, std::string(q.c_str()), optLevel)
                : ModuleLoader::findModule(q, importer);
            if (node.sourcePath.empty()) return;   // external DLL stub / no source -- a leaf.

            // One read of the source, in text mode as the compile reads it: the import scan (which
            // a "\r" does not affect) and the freshness checks' hash both come from it.
            std::vector<ISymbol> imports;
            { compile_timing::ProbeScope s(probeScan);
              std::string text;
              node.sourceRead = readWholeFile(node.sourcePath, /*textMode=*/true, text);
              if (node.sourceRead) {
                  node.sourceHash = hashSource(text.data(), text.size());
                  node.sourceBytes = text.size();
                  ModuleLoader::noteSourceRead(q, node.sourcePath, node.sourceHash);
                  imports = ModuleLoader::scanSourceImportsFromString(text);
              } }
            for (ISymbol dep : imports) {
                // An unresolvable import (e.g. a missing external) -- skipped; the importer's
                // checker reports it.
                bool resolves;
                { compile_timing::ProbeScope s(probeResolve);
                  resolves = ModuleLoader::importResolves(dep, node.sourcePath); }
                if (!resolves) continue;
                node.deps.push_back(dep);
                collect(dep, node.sourcePath);
            }
        };

    for (const auto& [q, pmodPath] : roots) collect(q, pmodPath);
}

// Leaves-first topological order with gray-set (inProgress) cycle detection. A gray revisit is a
// back edge => a circular dependency, which is a hard error (the compile cannot be ordered).
std::vector<ISymbol> ParallelCompiler::topoOrder() const {
    std::vector<ISymbol> order;
    std::unordered_set<ISymbol> visited;
    std::unordered_set<ISymbol> inProgress;

    std::function<void(ISymbol)> visit = [&](ISymbol q) {
        if (visited.count(q)) return;
        if (inProgress.count(q)) {
            throw std::runtime_error(
                std::string("Circular module dependency detected: '") + q.c_str() + "'");
        }
        inProgress.insert(q);
        auto it = dag_.find(q);
        if (it != dag_.end())
            for (ISymbol dep : it->second.deps) visit(dep);
        inProgress.erase(q);
        visited.insert(q);
        order.push_back(q);
    };

    for (const auto& [q, node] : dag_) {
        (void)node;
        visit(q);
    }
    return order;
}

// PHORM_DUMP_DAG. level(q) = longest path from a leaf (q's earliest possible compile wave);
// depth = critical path (min waves), max width = the most modules compilable at once -- the
// cross-module parallelism ceiling.
void ParallelCompiler::dumpDag(const std::vector<ISymbol>& order) const {
    std::unordered_map<ISymbol, int> level;
    std::function<int(ISymbol)> lvl = [&](ISymbol q) -> int {
        auto it = level.find(q);
        if (it != level.end()) return it->second;
        int m = 0;
        auto di = dag_.find(q);
        if (di != dag_.end())
            for (ISymbol d : di->second.deps) m = std::max(m, lvl(d) + 1);
        level[q] = m;
        return m;
    };

    int maxLevel = 0;
    for (ISymbol q : order) maxLevel = std::max(maxLevel, lvl(q));
    std::vector<int> width(maxLevel + 1, 0);

    std::fprintf(stderr, "[dag] %zu nodes (leaves->roots):\n", order.size());
    for (ISymbol q : order) {
        int L = lvl(q);
        width[L]++;
        std::string deps;
        auto di = dag_.find(q);
        if (di != dag_.end())
            for (ISymbol d : di->second.deps) { deps += d.c_str(); deps += " "; }
        std::fprintf(stderr, "[dag]   %-18s level=%d deps=[ %s]\n", q.c_str(), L, deps.c_str());
    }
    int maxWidth = 0;
    for (int w : width) maxWidth = std::max(maxWidth, w);
    std::fprintf(stderr, "[dag] critical-path depth=%d  max width=%d  (parallelism ceiling)\n",
                 maxLevel + 1, maxWidth);
}

std::vector<ISymbol> ParallelCompiler::transitiveDepsLeavesFirst(ISymbol q) const {
    std::vector<ISymbol> order;
    std::unordered_set<ISymbol> seen;
    std::function<void(ISymbol)> visit = [&](ISymbol m) {
        auto it = dag_.find(m);
        if (it == dag_.end()) return;
        for (ISymbol dep : it->second.deps) {
            if (seen.insert(dep).second) {   // first time: emit dep AFTER its own deps (leaves-first)
                visit(dep);
                order.push_back(dep);
            }
        }
    };
    visit(q);
    return order;
}

void ParallelCompiler::runFrontEndJob(ISymbol q, int optLevel) {
    PROFILE("Driver::runFrontEndJob");   // self = rt ctor + dep import loop (parse/tc/irgen are children)
    const unsigned long tid = getCurrentThreadId();
    Node& node = dag_.at(q);
    setPhase(q, ModulePhase::FeStart);
    g_compileTrace.writef("[t%lu] FE-start   %-14s deps=%zu", tid, q.c_str(), node.deps.size());
    Runtime& rt = ModuleLoader::storeBirthRuntime(q);
    // Until the front end publishes, the entry is in flight; a failure (a throw below, or the
    // false return) clears that, so a later compile of the module may birth it again.
    struct FrontEndFailGuard {
        ISymbol q;
        bool succeeded = false;
        ~FrontEndFailGuard() { if (!succeeded) ModuleLoader::storeFrontEndFailed(q); }
    } failGuard{q};
    rt.sourcePath = std::filesystem::absolute(node.sourcePath);
    rt.addModuleSearchPath(rt.sourcePath.parent_path());
    ModuleLoader::setOptLevel(optLevel);

    // PULL consume: resolve the full transitive dep closure (leaves-first) from the store into THIS
    // module's registry before its front-end (the parser drives no loading under v2 -- the driver is
    // on top). The readiness edges guarantee every transitive dep has already published by the time
    // this runs, so importDependency resolves it from the published-interface store (consumer-typed,
    // no thread_local, no disk). Leaves-first so a dep's own deps are registered before it resolves
    // its type refs. Empty for leaves.
    {
        // Load job: deserialize/consume this module's transitive deps from the store
        // into its registry (non-pipeline driver work, distinct from its front-end).
        compile_timing::JobScope _jtLoad(compile_timing::JobKind::Load, q, sym::NO_MODULE, 0);
        for (ISymbol dep : transitiveDepsLeavesFirst(q)) {
            g_compileTrace.writef("[t%lu]   load-dep %s <- %s", tid, q.c_str(), dep.c_str());
            ModuleLoader::importDependency(dep, rt.ctx);
        }
    }

    // CRITICAL: runFrontEnd returns false on soft FE failure (diagnostics printed, no throw).
    // Treating that as success and enqueueing may-suspend (see the NULL-STATE diagnostic below) would find a null
    // compileState and throw a misleading "no front-end state" error that masks the real
    // diagnostic. Throw here so enqueueFrontEnd's catch path captureError's and skips
    // may-suspend.
    const bool ok = rt.runFrontEnd(node.pmodPath, static_cast<OptLevel>(optLevel));
    failGuard.succeeded = ok;
    const uint32_t birth = ModuleLoader::storeBirthGen(q);
    setPhase(q, ok ? ModulePhase::FeDoneOk : ModulePhase::FeDoneFail);
    g_compileTrace.writef("[t%lu] FE-done    %s ok=%d state=%p birth=%u", tid, q.c_str(),
                          (int)ok, (void*)rt.compileState(), birth);
    if (!ok) {
        throw std::runtime_error(
            std::string("ParallelCompiler: front-end failed for '") + q.c_str() +
            "' (see diagnostics above)");
    }
}

// Minimal RAII scope guard: runs `fn` on scope exit (normal OR exception unwind).
template <class F>
struct ScopeExit {
    F fn;
    ~ScopeExit() { fn(); }
};

void ParallelCompiler::runMaySuspendJob(ISymbol q, int optLevel) {
    PROFILE("Driver::runMaySuspendJob");   // may-suspend fixed point + backend flood + publish
    const unsigned long tid = getCurrentThreadId();
    // Snapshot phase BEFORE MaySuspEnter — the dump must see FeDoneOk/FeDoneFail.
    const int phaseBefore = phase_.count(q) ? phase_.at(q).load(std::memory_order_acquire)
                                            : static_cast<int>(ModulePhase::None);
    setPhase(q, ModulePhase::MaySuspEnter);
    Runtime* rt = ModuleLoader::storeRuntime(q);
    const uint32_t birth = ModuleLoader::storeBirthGen(q);
    const bool hasState = rt && rt->compileState();
    g_compileTrace.writef("[t%lu] maysusp-enter %s rt=%p state=%p birth=%u phase=%s",
                          tid, q.c_str(), (void*)rt,
                          rt ? (void*)rt->compileState() : nullptr, birth, phaseName(phaseBefore));
    if (!hasState) {
        // Always-on dump (not gated on COMPILE_TRACE): one failure must name its cause without a
        // second run. The causes it distinguishes:
        //   FeDoneFail + birth==1  → soft FE failure still enqueued may-suspend
        //   FeDoneOk  + birth>1    → double BIRTH replaced the Runtime under the FE chain
        //   rt==null               → store entry missing
        //   FeDoneOk  + birth==1 + state==null → compileState cleared without re-birth
        //   phase never reached FeDone* → may-suspend without completed FE
        std::fprintf(stderr,
            "[maysusp-diag] NULL-STATE module='%s' tid=%lu rt=%p compileState=%p birth=%u "
            "phase=%s(%d)%s%s%s%s%s\n",
            q.c_str(), tid, (void*)rt, rt ? (void*)rt->compileState() : nullptr, birth,
            phaseName(phaseBefore), phaseBefore,
            phaseBefore == static_cast<int>(ModulePhase::FeDoneFail)
                ? " | cause: FE soft-failed then may-suspend enqueued"
                : "",
            (phaseBefore == static_cast<int>(ModulePhase::FeDoneOk) && birth > 1)
                ? " | cause: double BIRTH replaced Runtime after FE"
                : "",
            !rt ? " | cause: storeRuntime null" : "",
            (phaseBefore == static_cast<int>(ModulePhase::FeDoneOk) && birth == 1 && rt && !rt->compileState())
                ? " | cause: FeDoneOk but compileState cleared (no re-birth)"
                : "",
            (phaseBefore < static_cast<int>(ModulePhase::FeDoneOk))
                ? " | cause: may-suspend before FE completed"
                : "");
        throw std::runtime_error(
            std::string("ParallelCompiler: may-suspend task for '") + q.c_str() +
            "' has no front-end state (phase=" + phaseName(phaseBefore) +
            " birth=" + std::to_string(birth) +
            " rt=" + (rt ? "non-null" : "null") + ")");
    }
    IR& ir = *rt->compileState()->ir;

    // Without a JobScope this spawned pool job's work (may-suspend fixpoint + backend flood-spawn +
    // interface publish + fireDependents) would land in the drain's un-scoped time as
    // "cascade/dispatch". Nested BE jobs it floods are child jobs, excluded from self-time -> this
    // bucket is the may-suspend/flood/publish serial work only.
    compile_timing::JobScope _jtSched(compile_timing::JobKind::Schedule, q, sym::NO_MODULE, 0);

    // M's backend reads its imports' backend facts (purity, termination), so this job starts only
    // once its dependencies' tails have published them (tryStartBackend), and M takes them as
    // loading their images would. Without this, a module compiled in the same process as a
    // dependency would see none of its facts while one compiled over the dependency's pmod sees
    // all of them: the same source, two codes. A dependency's tail
    // follows its own backend, which started the same way, so its direct dependencies being done
    // covers every transitive one. M's front end still overlaps their backends.
    for (ISymbol d : dag_.at(q).deps)
        if (!ModuleLoader::backendTailDone(d))
            throw std::runtime_error(std::string("ParallelCompiler: '") + q.c_str() +
                                     "' started its backend before its dependency '" + d.c_str() +
                                     "' finished its backend tail");
    ModuleLoader::applyImportedFacts(rt->ctx, q);

    // Whole-module facts (may-suspend, the actor split, early purity), complete before any of M's
    // per-function jobs exist.
    rt->computeFunctionFacts(ir);
    // IRGen has made every spawn of the module and no body is published yet (each is published
    // as its backend job finishes, the init below at once): an actor body carries its module's
    // spawn<N> budget into the copy a dependent takes and into the pmod.
    ir.stampSpawnStackBudgets();
    setPhase(q, ModulePhase::MaySuspOk);
    g_compileTrace.writef("[t%lu] maysusp-done %s", tid, q.c_str());

    // Tail of the may-suspend task: pipeline the init function, then FLOOD M's per-function backend
    // jobs (keyed, onto the shared pool). config + backend state live in the store so they outlive
    // this task -- the flooded closures capture them by ref and run later (in the drain). Publish
    // comes AFTER the flood.
    PipelineConfig& config = ModuleLoader::storeConfig(q);
    config = optLevelToConfig(static_cast<OptLevel>(optLevel));
    BackendJobState& st = ModuleLoader::storeBackend(q);
    rt->pipelineInitFunction(ir, config);
    // The init is pipelined here, not flooded, so no BE job will publish it: publish it now, before the
    // interface below releases any dependent that serves it.
    ModuleLoader::maybePublishSpec(q, ir, ir.initFunction, SpecSite::ModuleInit);
    // Likewise the synthesized members its exported types carry, which a dependent's front end
    // asks for at copy, move and drop sites, and those its own bodies call, which a dependent's
    // compile-time code runs: built here, flooded below like every other function, and their jobs
    // finished before the interface is published, they are in the store before any dependent
    // starts, rather than racing this module's backend tail.
    std::vector<Function*> exportedMembers = rt->synthesizeExportedLifecycle(*rt->compileState());

    // Count this module's whole backend batch as ONE unit of scheduler work now; onModuleBackendComplete
    // removes it when the module's last per-function job lands (st.remaining -> 0).
    pending_.fetch_add(1, std::memory_order_relaxed);

    // v2 supplies its own job completion (unlike Runtime::floodBackendJobs), so the last job to finish
    // decrements `pending_` directly via onModuleBackendComplete. Reuses the per-function work
    // (pipelineOneFunctionTimed) + slot setup (initBackendJobState) + the shared keyed flood. Keyed by
    // Function* so a dependent's comptime can stealJobFor a specific one. A +1 sentinel is held
    // across the flood so an early-finishing job can't drive st.remaining to 0 mid-flood (N>0);
    // releasing it after the flood fires completion if every job already finished (or there were none).
    rt->initBackendJobState(ir, st);
    st.remaining.fetch_add(1, std::memory_order_relaxed);   // sentinel
    // Release the sentinel on scope exit -- normal OR exception -- so a throw in flood/publish/edges
    // cannot leak the backend batch and hang the drain (fires completion when st.remaining hits 0).
    // The exception itself propagates to the spawning closure, which captures it.
    ScopeExit sentinelRelease{[this, &st, q]() {
        if (st.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1)
            onModuleBackendComplete(q);
    }};
    // Canonical spec store, build once: key each spec's entry NOW, before any of this module's jobs
    // exist, each with its call-graph component (a body is published when its whole component has
    // finished, so a consumer stealing one member's job drives the others). An entry another build
    // keyed first is not built here: its body is consumed into this function's slot
    // (consumeKeyedElsewhere), which changes ir.functions and so must precede the jobs. A key's job
    // is registered just after (the flood); a consumer stealing in between finds no job and builds
    // its own, as one finding an unkeyed entry did before. The BE job's maybePublishSpec then
    // CAS-claims publishing + fills it.
    // Each one's home is worked out HERE, before any job runs: it reads the body (a charged-in-place
    // check), and once the flood starts a job may be pipelining that body on another thread.
    size_t flooded = 0;
    {
        std::vector<Function*> fns;
        std::vector<ISymbol> homes;
        for (const auto& fn : ir.functions) {
            Function* func = fn.get();
            if (!func || func->isPipelined()) continue;
            fns.push_back(func);
            homes.push_back(ModuleLoader::specHome(q, ir, func));
            ModuleLoader::ensureSpecEntryAt(homes.back(), q, func, SpecSite::BackendJob, false);
        }
        // The components the keys record. The flood assigns them again over the final IR; a member
        // consumed below is pipelined there and has no job, which a steal of its key finds at once.
        const bool ordered = backendFloodOrdered();
        if (ordered) assignCallSccIds(ir);
        std::unordered_map<uint32_t, std::vector<uint64_t>> componentKeys;
        std::unordered_map<uint32_t, std::vector<const SpecEntry*>> componentEntries;
        if (ordered) {
            for (size_t k = 0; k < fns.size(); ++k) {
                const uint32_t scc = fns[k]->callSccId;
                componentKeys[scc].push_back(fns[k]->jobKey.value);
                if (!homes[k].empty())
                    if (const SpecEntry* e = ModuleLoader::specGetForWait(homes[k], fns[k]->mangledName()))
                        componentEntries[scc].push_back(e);
            }
        }
        std::vector<size_t> keyedElsewhere;
        for (size_t k = 0; k < fns.size(); ++k) {
            const bool held = ordered
                ? ModuleLoader::keySpecEntry(homes[k], q, fns[k], SpecSite::BackendJob,
                                             componentKeys[fns[k]->callSccId], componentEntries[fns[k]->callSccId])
                : ModuleLoader::keySpecEntry(homes[k], q, fns[k], SpecSite::BackendJob, {fns[k]->jobKey.value}, {});
            if (!held) keyedElsewhere.push_back(k);
        }
        IRGen& gen = *rt->compileState()->gen;
        // A consumed body replaces the local one, so the exported members are found again by their
        // callables afterwards.
        std::vector<CallableInfo*> memberCallables;
        for (Function* m : exportedMembers) memberCallables.push_back(m->callable);
        for (size_t k : keyedElsewhere) gen.consumeKeyedElsewhere(ir, fns[k], homes[k]);
        if (!keyedElsewhere.empty())
            for (size_t m = 0; m < exportedMembers.size(); ++m)
                exportedMembers[m] = linkedFunction(memberCallables[m]);
        for (const auto& fn : ir.functions)
            if (fn && !fn->isPipelined()) ++flooded;
    }
    floodKeyedBackendJobs(ir, st,
        [this, rt, &ir, &config, &st, q](size_t i) {
            Function* func = ir.functions[i].get();
            g_compileTrace.writef("[t%lu]   BE-job   %s::%s", getCurrentThreadId(), q.c_str(),
                                  func->name.c_str());
            try {
                ModuleLoader::specHoldJob(q, ir, func);   // test hook; no-op unset
                rt->pipelineOneFunctionTimed(ir, i, config, st);
            } catch (...) {
                captureError(std::current_exception());
            }
        },
        [this, &st, q](size_t) {
            // The st.remaining decrement MUST run even on failure so the module's backend completes
            // and the drain finishes -- compile() rethrows the captured error on the main thread.
            if (st.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1)
                onModuleBackendComplete(q);
        },
        // A held job waits for another module's steal; run nested under that module's own
        // frame on this thread, it would wait for itself.
        [&ir, q](size_t i) { return ModuleLoader::specHoldsJob(q, ir.functions[i].get()); },
        // Canonical spec store: the component is post-regalloc and its purity facts final. Each
        // cross-module specialization publishes its finished, type-free bytes to its template
        // module's specBytes, so consumers deserialize a COMPLETE body, with the facts its final
        // body has, instead of scanning a live (possibly still pre-regalloc) IR. No-op for
        // regular functions.
        [this, &ir, q](const std::vector<size_t>& members) {
            try {
                for (size_t m : members)
                    ModuleLoader::maybePublishSpec(q, ir, ir.functions[m].get(), SpecSite::BackendJob);
            } catch (...) {
                captureError(std::current_exception());
            }
        },
        workAfter(q));
    g_compileTrace.writef("[t%lu] flooded    %s jobs=%zu pending=%zu", tid, q.c_str(), flooded,
                          pending_.load(std::memory_order_relaxed));

    // The exported members' jobs, run to completion (with the callees their drive pipelines first)
    // before the interface releases any dependent. A body is published when its whole call-graph
    // component has finished (its facts final then), so every job of each member's component runs.
    {
        PROFILE("Publish::exportedLifecycleJobs");
        for (Function* member : exportedMembers) {
            // Unconditionally: a member marked pipelined may still be in its job's component hook,
            // before the publish; a finished job's wait returns at once.
            for (const auto& f : ir.functions)
                if (f && f->callSccId == member->callSccId)
                    WorkStealingPool::instance().runOrAwaitJobFor(f->jobKey.value);
            if (!member->isPipelined())
                throw std::runtime_error(std::string("ParallelCompiler: '") + q.c_str() + "' exports '" +
                                         member->name.c_str() + "', whose backend job did not pipeline it "
                                         "before the interface publish");
        }
    }

    // Publish M's interface AFTER the flood (so a released dependent's comptime can stealJobFor the
    // now-existing keyed jobs). Interface-only bytes via the one ModuleWriter path -> the shared
    // published-interface store, where dependents PULL it at their own FE. Safe to run while M's BE
    // jobs execute: publish serializes only the FE-immutable interface sections (signatures / types /
    // AST / templates), never the IR bodies the BE jobs mutate -- the same flood->publish->drain
    // ordering the legacy path uses (module_loader.cpp).
    std::vector<uint8_t> ifaceBytes = rt->publishModuleInterface(*rt->compileState());
    static const bool recompileReason = kRecompileReason.asBool();
    if (recompileReason) {
        uint64_t srcHash = 0, ifaceHash = 0, factsHash = 0;
        ModuleReader::readHeaderHashes(ifaceBytes, srcHash, ifaceHash, factsHash);
        std::fprintf(stderr, "[iface-hash] %s published-at-FE %llu\n", q.c_str(), (unsigned long long)ifaceHash);
    }
    // Publish q into its store entry: the interface bytes a dependent PULLS at its FE, plus its lifecycle
    // names. One store, one publish (moduleStoreMutex_-guarded).
    ModuleLoader::storeModuleInterface(q, *rt->compileState()->ir, dag_.at(q).pmodPath,
                                       std::move(ifaceBytes));
    g_compileTrace.writef("[t%lu] publish    %s", tid, q.c_str());
    Runtime::memPhase("fe-published", q.c_str());

    // Readiness edges: M just published, so decrement each dependent's pending-dep count; any that
    // reaches 0 now has all its deps in the store -> enqueue its FE task. This lifts the schedule off
    // the leaves and walks the DAG upward. Edge-triggered on PUBLISH (not backend completion), so a
    // dependent's front-end overlaps M's backend.
    fireDependents(q, optLevel);

    // The sentinel is released by sentinelRelease's dtor at scope exit (success or exception unwind).
}

void ParallelCompiler::fireDependents(ISymbol q, int optLevel) {
    const unsigned long tid = getCurrentThreadId();
    auto it = dependents_.find(q);
    if (it == dependents_.end()) return;
    for (ISymbol dependent : it->second) {
        int before = pendingDeps_.at(dependent).fetch_sub(1, std::memory_order_acq_rel);
        g_compileTrace.writef("[t%lu]   edge     %s -> %s pendingDeps=%d->%d", tid, q.c_str(),
                              dependent.c_str(), before, before - 1);
        // The dependent's LAST dep just published (before==1 => count was 1, now 0). All its deps' current
        // interface hashes are now known, so decide it now: resolveModule loads it fresh (interface-hash
        // rule) or recompiles it. Exactly one dep drives this per dependent, so resolveModule fires once.
        if (before == 1)
            resolveModule(dependent, optLevel);
    }
}

void ParallelCompiler::enqueueFrontEnd(ISymbol q, int optLevel) {
    size_t p = pending_.fetch_add(1, std::memory_order_relaxed) + 1;   // FE task
    setPhase(q, ModulePhase::FeEnqueued);
    g_compileTrace.writef("[t%lu] enqueue    %s pending=%zu", getCurrentThreadId(), q.c_str(), p);
    spawnModuleJob(q, true, [this, q, optLevel]() {   // FE gates dependents -> critical path
        bool feOk = false;
        try { runFrontEndJob(q, optLevel); feOk = true; }
        catch (...) {
            // A front end that threw has failed as surely as one that returned false.
            setPhase(q, ModulePhase::FeDoneFail);
            captureError(std::current_exception());
        }
        // Only enqueue may-suspend if the front-end actually produced compileState. Soft FE
        // failure throws from runFrontEndJob (feOk stays false), which rules out a soft FE failure reaching may-suspend.
        if (feOk) {
            // The may-suspend task, counted now: it is pending from here even when it cannot start
            // until a dependency's tail runs (tryStartBackend), so the drain waits for it.
            pending_.fetch_add(1, std::memory_order_relaxed);
            backendGate_.at(q).fetch_or(kGateFeDone, std::memory_order_acq_rel);
            tryStartBackend(q, optLevel);
        }
        pending_.fetch_sub(1, std::memory_order_acq_rel);   // FE task done (always)
    });
}

void ParallelCompiler::tryStartBackend(ISymbol q, int optLevel) {
    std::atomic<int>& gate = backendGate_.at(q);
    if (!(gate.load(std::memory_order_acquire) & kGateFeDone)) return;
    for (ISymbol d : dag_.at(q).deps)
        if (!ModuleLoader::backendTailDone(d)) return;
    if (gate.fetch_or(kGateStarted, std::memory_order_acq_rel) & kGateStarted) return;   // started already
    spawnModuleJob(q, true, [this, q, optLevel]() {   // publishes the interface -> critical path
        // runMaySuspendJob may throw (its backend-batch sentinel releases via RAII on unwind);
        // capture uniformly here like the other jobs.
        try { runMaySuspendJob(q, optLevel); }
        catch (...) { captureError(std::current_exception()); }
        pending_.fetch_sub(1, std::memory_order_acq_rel);   // may-suspend task done
    });
}

// spec-hold-tail=MOD:DEP (test-only): MOD's backend tail waits until DEP's front end has
// finished, so DEP's compile-time code meets MOD's published bodies before the tail builds
// anything more -- the order in which a body published without its callees is caught.
static void holdTailForTest(const std::unordered_map<ISymbol, std::atomic<int>>& phases, ISymbol q,
                            int reused, int frontEndDone) {
    static const std::string rule = kSpecHoldTail.asStr();
    if (rule.empty()) return;
    const size_t colon = rule.find(':');
    if (colon == std::string::npos)
        throw std::runtime_error("spec-hold-tail: expected MOD:DEP, got '" + rule + "'");
    if (rule.compare(0, colon, q.c_str()) != 0) return;
    const std::string dep = rule.substr(colon + 1);
    auto it = phases.find(ISymbol::intern(dep));
    if (it == phases.end())
        throw std::runtime_error("spec-hold-tail: '" + dep + "' is not a module of this compile");
    static const int boundMs = kSpecHoldMs.asInt();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(boundMs);
    bool timedOut = false;
    // Helping, not spinning: with one pool thread, DEP's front end runs on this one.
    WorkStealingPool::instance().helpUntil([&] {
        // Loaded from its pmod, DEP runs no front end in this compile: nothing to wait for.
        const int phase = it->second.load(std::memory_order_acquire);
        if (phase == reused || phase >= frontEndDone) return true;
        timedOut = std::chrono::steady_clock::now() > deadline;
        return timedOut;
    });
    if (timedOut)
        throw std::runtime_error("spec-hold-tail: '" + dep + "' did not finish its front end within "
                                 "spec-hold-ms");
}

void ParallelCompiler::onModuleBackendComplete(ISymbol q) {
    // Backend batch drained: q's per-function BE jobs have all landed, so every original function is
    // post-regalloc. The remaining work -- the serial backend-tail (synthesize + pipeline the lifecycle /
    // frame destructors, self-contained) + the full pmod disk-write -- is on NO dependent's critical
    // path: dependents consumed q's interface from the in-memory store back at PUBLISH (runMaySuspendJob),
    // never q's disk pmod, which only serves a future warm rerun. So rather than run it inline on
    // whichever worker drove remaining->0 (blocking ~1ms of a possibly load-bearing thread), hand it to a
    // separate pool job. `spawn` (normal priority) is deliberate: findWork drains the HP queue first, so a
    // waiting dependent's FE / may-suspend preempts this background serialize instead of starving behind
    // it. The backend batch's pending_ token (added at flood in runMaySuspendJob) TRANSFERS to this job,
    // which releases it on completion -- so the drain still waits for the pmod write before compile()
    // returns (warm-rerun cache correctness) without serializing on a critical thread.
    // Ranked, it goes at the module's own level: the dependents' backends wait for it to end.
    spawnModuleJob(q, false, [this, q]() {
        Runtime* rt = ModuleLoader::storeRuntime(q);
        if (rt && rt->compileState()) {
            // Serialize job: backend-tail synthesis (nested Backend jobs, excluded by
            // self-time) + the pmod write. Self-time is the serialize/tail work only.
            compile_timing::JobScope _jtSer(compile_timing::JobKind::Serialize, q, sym::NO_MODULE, 0);
            try {
                auto* st = rt->compileState();
                PipelineConfig& config = ModuleLoader::storeConfig(q);
                holdTailForTest(phase_, q, static_cast<int>(ModulePhase::ResolveReuse),
                                static_cast<int>(ModulePhase::FeDoneOk));
                uint64_t _t0 = compile_timing::now_ns();
                rt->synthesizeBackendTail(*st->ir, config);
                uint64_t _t1 = compile_timing::now_ns();
                bool _ok = rt->serializeModule(*st);
                // Before the tail is marked done, which is what a dependent waits on to take them.
                if (_ok) ModuleLoader::storeWrittenImage(q, st->writtenFacts, st->writtenDeps);
                static const bool recompileReason = kRecompileReason.asBool();
                if (recompileReason && _ok)
                    std::fprintf(stderr, "[iface-hash] %s written-to-pmod %llu\n", q.c_str(),
                        (unsigned long long)ModuleReader::readInterfaceHash(st->outputPath));
                compile_timing::addSerializeSplit(_t1 - _t0, compile_timing::now_ns() - _t1);
                g_compileTrace.writef("[t%lu] serialize   %s %s", getCurrentThreadId(), q.c_str(),
                                      _ok ? st->outputPath.string().c_str() : "FAILED");
            } catch (...) {
                captureError(std::current_exception());
            }
            // Its backend has drained and its pmod is written: nothing of q runs again, and its
            // dependents read only its published bytes and spec entries.
            try { ModuleLoader::storeReleaseRuntime(q); }
            catch (...) { captureError(std::current_exception()); }
        }
        // The tail has run (or failed): a dependent's comptime waiting on a lifecycle body it
        // publishes stops waiting now, finding it or reporting it missing.
        ModuleLoader::markBackendTailDone(q);
        // Its dependents whose front ends are done may now start their backends.
        if (auto it = dependents_.find(q); it != dependents_.end())
            for (ISymbol d : it->second) tryStartBackend(d, runOptLevel_);
        // ...and those whose freshness waited for its facts can be decided.
        releaseFactWaiters(q, runOptLevel_);
        size_t after = pending_.fetch_sub(1, std::memory_order_acq_rel) - 1;   // release the backend batch token
        g_compileTrace.writef("[t%lu] BE-complete %s pending=%zu", getCurrentThreadId(), q.c_str(), after);
        Runtime::memPhase("be-complete", q.c_str());
    });
}

void ParallelCompiler::captureError(std::exception_ptr e) {
    std::lock_guard<std::mutex> lk(errorMutex_);
    if (!firstError_) firstError_ = e;   // first failure wins; later ones are usually cascades of it
    g_compileTrace.writef("[t%lu] EXCEPTION  captured", getCurrentThreadId());
}

bool ParallelCompiler::depInterfacesUnchanged(ISymbol q, const std::vector<ModuleDepHash>& recorded,
                                              std::string* why) {
    const Node& node = dag_.at(q);
    std::vector<ISymbol> sourced;   // an external stub has no interface hash and never gates
    for (ISymbol dep : node.deps)
        if (!dag_.at(dep).sourcePath.empty()) sourced.push_back(dep);
    // q is only resolved once all deps have published, so the deps' CURRENT hashes are in the
    // published store (both a fresh-loaded and a recompiled dep publish their interface bytes).
    return ModuleLoader::recordedDepsCurrent(recorded, sourced, why);
}

std::shared_ptr<const std::vector<ModuleDepHash>> ParallelCompiler::recordedTable(ISymbol q, bool resident) const {
    if (resident) return ModuleLoader::storeBuiltAgainst(q);
    return std::make_shared<const std::vector<ModuleDepHash>>(
        ModuleReader::readDependencyHashes(dag_.at(q).pmodPath));
}

// See resolveOnTail_ in parallel_compiler.h. True when q's resolution now waits on some tail.
bool ParallelCompiler::deferUntilFactsFinal(ISymbol q, bool resident) {
    const Node& node = dag_.at(q);
    if (node.sourcePath.empty()) return false;   // an external stub consumes no facts
    // Not resident and its own pmod stale: it recompiles regardless.
    if (!resident && !selfCurrent_.at(q)) return false;
    const auto table = recordedTable(q, resident);
    if (!table) return false;   // a resident entry with no table is not reusable (resolveModule)
    std::unordered_set<ISymbol> consumed;   // the deps whose facts q's image recorded
    for (const ModuleDepHash& dh : *table)
        if (dh.factsHash != 0) consumed.insert(dh.name);
    if (consumed.empty()) return false;
    std::lock_guard<std::mutex> lk(factWaitMu_);
    int waits = 0;
    for (ISymbol d : node.deps) {
        if (!consumed.count(d) || ModuleLoader::backendTailDone(d)) continue;
        resolveOnTail_[d].push_back(q);
        ++waits;
    }
    if (waits == 0) return false;
    factWaits_[q] = waits;
    g_compileTrace.writef("[t%lu] defer      %s until %d tail(s) publish facts", getCurrentThreadId(),
                          q.c_str(), waits);
    return true;
}

void ParallelCompiler::releaseFactWaiters(ISymbol d, int optLevel) {
    std::vector<ISymbol> ready;
    {
        std::lock_guard<std::mutex> lk(factWaitMu_);
        auto it = resolveOnTail_.find(d);
        if (it == resolveOnTail_.end()) return;
        for (ISymbol q : it->second)
            if (--factWaits_.at(q) == 0) ready.push_back(q);
        resolveOnTail_.erase(it);
    }
    for (ISymbol q : ready) resolveModule(q, optLevel);
}

void ParallelCompiler::resolveModule(ISymbol q, int optLevel) {
    const unsigned long tid = getCurrentThreadId();
    const Node& node = dag_.at(q);

    // Already fully built in the process store by an earlier compile() this session (e.g. a prior
    // conphorm test built the same std DAG)? Reuse it -- BUT ONLY if the resident entry was built from
    // the CURRENT source. The store persists across compiles within a process, and a caller may
    // recompile a module NAME with DIFFERENT content in one process (conphorm's compileModuleFromSource
    // rewrites a temp module; a watch/REPL host recompiles an edited file) -- reusing the stale entry
    // would serve the OLD interface, so the changed module's new types are never registered. Gate reuse on the stored
    // entry's sourceHash matching the current source; sourceless/external stubs can't change, so they
    // stay unconditionally reusable. On a mismatch, fall through to the fresh/recompile path, which
    // rebuilds q's store entry from the new source.
    const bool resident = ModuleLoader::storeFullyBuilt(q);

    // A dependency q took facts from is still being compiled: decide once they are final. Before the
    // reuse test too: judged against a rebuilding dependency's facts before its tail, a sound
    // resident entry reads stale, is retired, and takes every entry it filled with it.
    if (deferUntilFactsFinal(q, resident)) return;

    if (resident) {
        bool reusable = true;
        // Why the entry is not reusable, said under recompile-reason as the other paths say theirs:
        // a published entry judged stale within one session is the case a charging build once
        // rebuilt (actor_preempt_variants.md, open question 2), and its cause must be readable.
        static const bool explainStale = kRecompileReason.asBool() || kLazyIrDebug;
        std::string staleWhy;
        if (!node.sourcePath.empty()) {
            uint64_t storeSrcHash = 0, storeIfaceHash = 0, storeFactsHash = 0;
            if (!ModuleLoader::getPublishedDepHashes(q, storeSrcHash, storeIfaceHash, storeFactsHash)) {
                reusable = false;
                staleWhy = "its published hashes cannot be read";
            } else if (!node.sourceRead) {
                reusable = false;
                staleWhy = "its source could not be read";
            } else if (storeSrcHash != node.sourceHash) {
                reusable = false;
                if (explainStale)
                    staleWhy = "source hash " + std::to_string(node.sourceHash) + " != stored " +
                               std::to_string(storeSrcHash);
            }
            // Its own source is not all it was built from: a dependency recompiled since with a
            // different INTERFACE leaves this entry compiled against the old one, exactly the case
            // the fresh path below refuses (depInterfacesUnchanged). Judged by the table the entry
            // recorded when it was filled, not the pmod on disk: another process may have replaced
            // that file since, and its record says nothing about what this entry holds.
            if (reusable) {
                const auto table = recordedTable(q, true);
                if (!table) {
                    reusable = false;
                    staleWhy = "its store entry recorded no dependency table";
                } else {
                    reusable = depInterfacesUnchanged(q, *table, explainStale ? &staleWhy : nullptr);
                }
            }
            // A static library's pmod is rebuilt without its source changing (--preempt or not,
            // a new archive): the entry is reusable only if it was loaded from the pmod there now.
            if (reusable && ModuleReader::isStaticLibrary(node.pmodPath)) {
                reusable = ModuleLoader::storeHoldsPmod(q, node.pmodPath);
                if (!reusable) staleWhy = "a static library whose pmod is not the one the store loaded";
            }
        }
        if (reusable) {
            reused_.fetch_add(1, std::memory_order_relaxed);
            setPhase(q, ModulePhase::ResolveReuse);
            g_compileTrace.writef("[t%lu] reuse      %s (already built in store)", tid, q.c_str());
            if (kLazyIrDebug) fprintf(stderr, "[resolve] '%s' -> REUSE (already built)\n", q.c_str());
            fireDependents(q, optLevel);
            return;
        }
        if (kRecompileReason.asBool())
            std::fprintf(stderr, "[recompile] %s: store entry stale: %s\n", q.c_str(), staleWhy.c_str());
        if (kLazyIrDebug)
            fprintf(stderr, "[resolve] '%s' -> store entry STALE (%s) -> rebuild\n", q.c_str(), staleWhy.c_str());
        ModuleLoader::retireStoreEntry(q);
        // Judged by its pmod from here on: its facts were judged final above against the entry's
        // table, and the pmod's may name others.
        if (deferUntilFactsFinal(q, false)) return;
    }

    // Fresh iff q's own pmod is current AND no dep's INTERFACE changed. A dep that recompiled only a body
    // leaves its interfaceHash unchanged, so q stays loadable. selfCurrent_ is read-only here; depInterfacesUnchanged reads
    // the deps' now-published interface hashes.
    static const bool recompileReason = kRecompileReason.asBool();
    std::string depWhy;
    const auto pmodTable = recordedTable(q, false);
    bool fresh = selfCurrent_.at(q) && depInterfacesUnchanged(q, *pmodTable, recompileReason ? &depWhy : nullptr);
    // A STATIC LIBRARY'S PMOD IS PINNED. It describes an archive, so
    // recompiling it from source would write a pmod with no manifest, and the program would then
    // compile the module itself instead of linking the archive -- silently. Stale is a rebuild the
    // user runs, named here; a dependency changed only in a body is the image's link-time check.
    if (!fresh && ModuleReader::isStaticLibrary(node.pmodPath)) {
        std::string why;
        if (!selfCurrent_.at(q))
            ModuleLoader::isPmodFreshAgainst(node.pmodPath, node.sourcePath,
                                             node.sourceRead ? &node.sourceHash : nullptr, &why);
        else
            depInterfacesUnchanged(q, *pmodTable, &why);
        // Reported as a failed front end is: the error is captured for compile() to rethrow, and
        // q's dependents are never fired.
        captureError(std::make_exception_ptr(std::runtime_error(
            "module '" + std::string(q.c_str()) + "' is a static library whose pmod is out of date (" +
            why + "); rebuild it with phorm --aot-static")));
        return;
    }
    if (recompileReason && !fresh)
        std::fprintf(stderr, "[recompile] %s: %s\n", q.c_str(),
                     !selfCurrent_.at(q) ? selfStaleWhy_.at(q).c_str() : depWhy.c_str());
    if (fresh) {
        // The fresh load is independent per module -- so SPAWN it onto the pool like the recompile path
        // (enqueueFrontEnd) instead of running it inline on the seed loop's main thread. Independent leaves
        // then load concurrently. pending_ tracks the job for the drain; fireDependents runs on the worker,
        // as the recompile path's publish-cascade does; a rare load failure falls back to a
        // recompile from within the job.
        std::filesystem::path pmodPath = node.pmodPath;
        loaded_.fetch_add(1, std::memory_order_relaxed);
        setPhase(q, ModulePhase::ResolveFresh);
        pending_.fetch_add(1, std::memory_order_relaxed);   // fresh-load task
        spawnModuleJob(q, true, [this, q, optLevel, pmodPath]() {   // fresh-load gates dependents
            compile_timing::JobScope _jt(compile_timing::JobKind::Load, q, sym::NO_MODULE, 0);
            bool ok = false;
            try { ok = ModuleLoader::loadFreshModuleIntoStore(q, pmodPath); }
            catch (...) { captureError(std::current_exception()); }
            if (ok) {
                g_compileTrace.writef("[t%lu] fresh-load  %s", getCurrentThreadId(), q.c_str());
                Runtime::memPhase("fresh-load", q.c_str());
                fireDependents(q, optLevel);   // q is in the store -> unblock its dependents
            } else {
                // Corrupt pmod despite a matching compiler hash: undo the fresh bookkeeping and recompile.
                g_compileTrace.writef("[t%lu] fresh-load  %s FAILED -> recompile", getCurrentThreadId(), q.c_str());
                loaded_.fetch_sub(1, std::memory_order_relaxed);
                enqueueFrontEnd(q, optLevel);
            }
            pending_.fetch_sub(1, std::memory_order_acq_rel);   // fresh-load task done
        });
        return;
    }
    recompiled_.fetch_add(1, std::memory_order_relaxed);
    setPhase(q, ModulePhase::ResolveRecompile);
    if (kLazyIrDebug) fprintf(stderr, "[resolve] '%s' -> RECOMPILE (fresh=%d)\n", q.c_str(), (int)fresh);
    enqueueFrontEnd(q, optLevel);   // recompile; its publish fireDependents-resolves q's own dependents
}

// Build the DAG, then SEED the queue with an FE task for every leaf (a module with no phorm deps)
// and helpUntil every module job drains. At 0 workers these run on the calling thread.
void ParallelCompiler::compile(
        const std::vector<std::pair<ISymbol, std::filesystem::path>>& roots,
        CallableRegistry& callables, ModuleLoadFlags flags) {
    PROFILE("Driver::compile");   // self = DAG build/topo/schedule/pool drain (jobs are children)
    (void)callables;
    (void)flags;

    // Give the __builtin__ pseudo-module a persistent store home. It has no front-end job to birth its
    // Runtime, but builtin-attributed lifecycle glue (e.g. __dtor_ExecutableResult<T>) publishes its
    // SpecEntry under moduleStore_[__builtin__]; a born entry lets the serve-fail diagnostic fire for it.
    ModuleLoader::storeSeedBuiltinEntry();

    { compile_timing::OrchScope _o("dag-build");
      buildDag(roots); }
    std::vector<ISymbol> order = topoOrder();   // throws on a circular dependency
    static const bool dumpDagFlag = kDumpDag.asBool();
    if (dumpDagFlag) dumpDag(order);
    // dag-setup: readiness graph + per-module self-staleness (isPmodFresh = disk read + source
    // hash per module) + phase map + leaf seed. Ends before the drain. resolveModule spawns FE
    // jobs (children -> subtracted by OrchScope), so this is the pure setup compute.
    {
    compile_timing::OrchScope _oSetup("dag-setup");

    const int optLevel = ModuleLoader::getOptLevel();
    runOptLevel_ = optLevel;
    pending_.store(0, std::memory_order_relaxed);
    loaded_.store(0, std::memory_order_relaxed);
    recompiled_.store(0, std::memory_order_relaxed);
    reused_.store(0, std::memory_order_relaxed);

    // Build the readiness graph from dag_: reverse edges + each module's not-yet-published SOURCE dep
    // count. Built fully here so it is only READ / atomically decremented during the run (stable map).
    dependents_.clear();
    pendingDeps_.clear();
    for (const auto& [q, node] : dag_) {
        int pend = 0;
        for (ISymbol dep : node.deps) {
            dependents_[dep].push_back(q);
            if (!dag_.at(dep).sourcePath.empty()) ++pend;   // external stubs never publish -> not counted
        }
        pendingDeps_[q].store(pend, std::memory_order_relaxed);
    }

    // Critical-path (b-level) dispatch order: schedule the ready module with the longest weighted
    // path to the root first, so the critical chain runs gap-free instead of stalling the tail. Sort
    // each dependents_ list descending by b-level (tie-break by ISymbol index for a run-to-run stable
    // schedule) so fireDependents enqueues the critical dependent first; the seed leaves are sorted
    // the same way below. Purely a dispatch-ORDER change -- pmod bytes are order-independent, so this
    // cannot alter output.
    if (kCritPathSched || WorkStealingPool::instance().ranksJobs()) computeBLevels(order);
    if (kCritPathSched) {
        auto byBLevelDesc = [this](ISymbol a, ISymbol b) {
            uint64_t ba = bLevel_[a], bb = bLevel_[b];
            return ba != bb ? ba > bb : a < b;
        };
        for (auto& [dep, deps] : dependents_) std::sort(deps.begin(), deps.end(), byBLevelDesc);
    }

    // Self-staleness (own compiler+source hash) for every source module -- computed ONCE here, then
    // read-only during the run (resolveModule reads it concurrently). The dep-interface part of the
    // freshness decision is deferred into resolveModule (a dep's post-recompile interface hash isn't
    // known until its FE runs).
    selfCurrent_.clear();
    static const bool recompileReason = kRecompileReason.asBool();
    selfStaleWhy_.clear();
    static compile_timing::Probe probeFresh("dag.isPmodFresh");
    for (const auto& [q, node] : dag_)
        if (!node.sourcePath.empty()) {
            compile_timing::ProbeScope s(probeFresh);
            selfCurrent_[q] = ModuleLoader::isPmodFreshAgainst(
                node.pmodPath, node.sourcePath, node.sourceRead ? &node.sourceHash : nullptr,
                recompileReason ? &selfStaleWhy_[q] : nullptr);
        }

    // Per-module phase map for may-suspend null-state diagnosis (built once; atomics thereafter).
    phase_.clear();
    backendGate_.clear();
    {
        std::lock_guard<std::mutex> lk(factWaitMu_);
        resolveOnTail_.clear();
        factWaits_.clear();
    }
    for (const auto& [q, node] : dag_) {
        (void)node;
        phase_[q].store(static_cast<int>(ModulePhase::None), std::memory_order_relaxed);
        backendGate_[q].store(0, std::memory_order_relaxed);
    }

    // Seed: resolve every INITIAL leaf (a source module with no pending deps). Snapshot the leaves first,
    // because resolveModule cascades (fireDependents -> resolveModule) and would otherwise re-resolve a
    // module the cascade already handled. A non-leaf is only ever resolved via the cascade, when its last
    // dep publishes -- so each module is resolved exactly once.
    std::vector<ISymbol> leaves;
    for (const auto& [q, node] : dag_)
        if (!node.sourcePath.empty() && pendingDeps_.at(q).load(std::memory_order_relaxed) == 0)
            leaves.push_back(q);
    if (kCritPathSched)   // highest b-level leaf first: seed the critical chain's tail eagerly
        std::sort(leaves.begin(), leaves.end(), [this](ISymbol a, ISymbol b) {
            uint64_t ba = bLevel_[a], bb = bLevel_[b];
            return ba != bb ? ba > bb : a < b;
        });
    static const int parallelThreadsCount = kParallelThreads.asInt();
    g_compileTrace.writef("[t%lu] SEED       %zu node(s), %zu leaf/leaves, threads=%d",
                          getCurrentThreadId(), dag_.size(), leaves.size(), parallelThreadsCount);
    for (ISymbol q : leaves) resolveModule(q, optLevel);
    }   // end dag-setup

    g_compileTrace.writef("[t%lu] DRAIN-begin pending=%zu", getCurrentThreadId(),
                          pending_.load(std::memory_order_relaxed));
    // dag-drain-spin: the main thread helps the pool until every module job completes. OrchScope
    // subtracts the child jobs it RUNS here, so this bucket is the pure spin/find-work/steal-miss
    // overhead -- i.e. main-thread time NOT doing useful compile work. A large value = the main
    // thread idle-spinning while workers churn (a scheduling cost, not compute).
    { compile_timing::OrchScope _oDrain("dag-drain-spin");
      WorkStealingPool::instance().helpUntil(
          [this]() { return pending_.load(std::memory_order_acquire) == 0; }); }
    g_compileTrace.writef("[t%lu] DRAIN-done", getCurrentThreadId());

    // A compilation-thread job may have failed; the drain has quiesced (every job unwound its
    // counters). Rethrow on the main thread so the diagnostic surfaces here instead of a worker's
    // std::terminate -- runSource then reports it like any other compile error.
    if (firstError_) std::rethrow_exception(firstError_);

    // Read-from-disk complete: fresh modules loaded from their pmods, stale ones recompiled + reserialized
    // (onModuleBackendComplete writes their fresh pmods). A fully-warm rerun loads everything and compiles
    // nothing; a mixed build recompiles only the stale sub-DAG (interface-hash rule: a body-only edit to a
    // dep does not cascade a recompile through its dependents).
    if (kDumpDag)
        std::fprintf(stderr, "[pc2] walked the DAG: %zu reused, %zu fresh-loaded, %zu recompiled, %zu node(s) total.\n",
                     reused_.load(std::memory_order_relaxed), loaded_.load(std::memory_order_relaxed),
                     recompiled_.load(std::memory_order_relaxed), dag_.size());
}

// Module-compilation top-level entry (declared in phorm_runtime.h; defined here so the whole driver
// stack lives in one file). The parallel-first path: discover the entry program's dependency roots
// from its OWN source import preamble (registry-free scan), then hand them to the driver, which
// builds and schedules the whole DAG into the store. The parser drives no loading -- the driver
// is on top and calls it.
std::vector<std::pair<ISymbol, std::filesystem::path>>
ParallelCompiler::orderedSourceModules() const {
    std::vector<std::pair<ISymbol, std::filesystem::path>> out;
    for (ISymbol q : topoOrder()) {   // leaves-first
        auto it = dag_.find(q);
        if (it != dag_.end() && !it->second.sourcePath.empty())
            out.emplace_back(q, it->second.pmodPath);
    }
    return out;
}

void ParallelCompiler::discover(const std::vector<std::pair<ISymbol, std::filesystem::path>>& roots) {
    buildDag(roots);
}

// A source's imports as DAG roots, each looked up from `importer` (empty for a program's own
// imports). Discovered from the source TEXT (not a sourcePath file) so -e / inline programs -- which
// have no source file -- work too; for a file the string is its contents.
static std::vector<std::pair<ISymbol, std::filesystem::path>> importRoots(
        const std::string& sourceText, const std::filesystem::path& importer) {
    std::vector<std::pair<ISymbol, std::filesystem::path>> roots;
    for (ISymbol dep : ModuleLoader::scanSourceImportsFromString(sourceText))
        roots.push_back({dep, importer});
    return roots;
}

// The consumer is the DAG's implicit root: import the whole closure into its registry --
// leaves-first, so the consumer's dep-globals accumulator is built exactly like a module's
// (runFrontEndJob), and in this order, which lays out its globals -- before the consumer is
// compiled. (parse() skips dep-compile once this has run; the consumer's own imports then resolve
// idempotently against what is placed here.) Every module of the closure is published by now:
// one that is not is a broken invariant, named rather than skipped.
//
// This registry population is serial work (no pool fan-out), so its wall IS its CPU. It is the
// dominant unbucketed term of the compile wall (a fresh consumer registry is filled from the store
// on every compile), so it is timed into the Import stage bucket -- otherwise it hides in the
// CPU/Wall "Load/other" residual and drags the parallel-speedup ratio below 1 with no visible
// cause. The compile before it is deliberately NOT timed here: it fans out across the compile pool,
// so its wall overlaps worker backend CPU already counted in cfgPipeline.
static void importClosure(Runtime& rt, const ParallelCompiler& pc) {
    compile_timing::JobScope _jtImport(compile_timing::JobKind::Import, sym::NO_MODULE, sym::NO_MODULE, 0);
    for (const auto& [dep, pmodPath] : pc.orderedSourceModules()) {
        if (!ModuleLoader::importDependency(dep, rt.ctx))
            throw std::runtime_error(std::string("importing module '") + dep.c_str() + "' into " +
                                     (rt.sourcePath.empty() ? std::string("the program")
                                                            : rt.sourcePath.string()) +
                                     ": it is not published in the module store");
        // A static library's archive is named relative to its pmod, the one file whose place
        // is known here; the image that links it needs the whole path.
        auto it = rt.ctx.importedInterfaces.find(dep);
        if (it != rt.ctx.importedInterfaces.end() && it->second && it->second->staticLibrary)
            it->second->staticLibrary->archive =
                (pmodPath.parent_path() / it->second->staticLibrary->archive).string();
    }
}

void Runtime::precompileImports(const std::string& sourceText) {
    const auto roots = importRoots(sourceText, std::filesystem::path{});
    if (roots.empty()) return;   // nothing imported (e.g. a bare -e fragment with no std) -- no DAG
    // The whole dependency DAG (the source's transitive import closure), compiled into the store.
    ParallelCompiler pc;
    pc.compile(roots, callables, ModuleLoadFlags::Types);
    importClosure(*this, pc);
}

void Runtime::importPublishedClosure(const std::string& sourceText, const std::filesystem::path& importer) {
    const auto roots = importRoots(sourceText, importer);
    if (roots.empty()) return;
    ParallelCompiler pc;
    pc.discover(roots);
    importClosure(*this, pc);
}
