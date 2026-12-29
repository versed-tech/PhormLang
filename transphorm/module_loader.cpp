#include <transphorm/module_loader.h>

#include <inphorm/phys_reg_set.h>

#include <platphorm/flag_registry.h>       // Flag: module-cache-dir
#include <platphorm/flat_map.h>
#include <platphorm/fnv1a.h>               // fnv1a64: a read-only source directory's cache subdirectory
#include <platphorm/phorm_trace.h>         // getCurrentThreadId (per-thread trace line prefix)
#include <platphorm/profile_scope.h>

#include <transphorm/actor_charging.h>       // isChargingName: a charging build's image publishes those only
#include <transphorm/ast.h>                  // Node: a quote image's body
#include <transphorm/borrow_facts.h>         // decodeBorrowRef: spec-diverge-debug's borrow facts
#include <transphorm/build_settings.h>       // the settings a pmod must have been built under
#include <transphorm/callable_registry.h>    // CallableRegistry(TypeRegistry&) for the throwaway
#include <transphorm/cfg_pass_timer.h>       // cfg_pass_timer::Scoped (per-module CFG-pass timing)
#include <transphorm/compile_context.h>      // CompileContext: whose imports applyImportedFacts reads
#include <transphorm/compile_timing.h>       // comptime serve-bucket attribution (beRun/help/consume)
#include <transphorm/compile_trace.h>        // compileTrace (shared PHORM_COMPILE_TRACE emitter, per-thread)
#include <transphorm/comptime_cond.h>        // ComptimeCondEval — shared #if condition evaluator (import-gate eval)
#include <transphorm/executable_path.h>      // executablePath: the binary a compiler-hash miss names
#include <transphorm/ir_access.h>        // InstrAccess::firstVirtualReg (served-body post-regalloc guard)
#include <transphorm/ir_core.h>          // actorChargeTrace: what a published body charges
#include <transphorm/lexer.h>                // Lexer/Token for source-based import scanning
#include <transphorm/line_align.h>           // roundUpToLine
#include <transphorm/macro_debug.h>
#include <transphorm/module_debug.h>
#include <transphorm/module_facts.h>         // ModuleFacts (the store's per-module facts)
#include <transphorm/module_format.h>        // purityFromFlags / terminatesFromFlags
#include <transphorm/module_writer.h>        // ModuleWriter (per-function serialize-on-demand)
#include <transphorm/node_list.h>
#include <transphorm/op_registry.h>          // renderInstr (names the guard's offending instruction)
#include <transphorm/parser.h>
#include <transphorm/phorm_flags.h>          // kDumpDag
#include <transphorm/phorm_runtime.h>
#include <transphorm/pmod_file.h>            // PmodReadFile: storeHoldsPmod's read of the image
#include <transphorm/read_file.h>
#include <transphorm/source_location.h>      // moduleSourceId: a decoded quote's nodes, retagged
#include <transphorm/type_registry.h>        // TypeRegistry for the throwaway scan-registry
#include <transphorm/use_tally.h>            // import-use: record published spec-store IR, mark consumption
#include <transphorm/work_stealing_pool.h>   // WorkStealingPool (C-pool: cross-module dispatch)

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>   // PipelineConfig (held by value)
#include <transphorm/cfg/verify.h>

#include <thread>   // std::this_thread::yield (kPoolPerturb serve-path widening; spec-diverge-debug's wait)
#include <atomic>
#include <iterator>
#include <functional>
#include <map>         // checkSpecDivergence: an image's sections by type
#include <mutex>
#include <optional>
#include <stdexcept>
#include <cctype>
#include <algorithm>   // std::sort -- listModuleDir's deterministic import order; std::find -- moduleCandidates
#include <set>         // renderPublishedFunction: the sorted type-flag lines
#include <unordered_set>   // renderPublishedFunction: the type closure already flagged
#include <cstring>
#include <chrono>
#include <cstdio>      // snprintf: pmodPathFor's cache subdirectory name
#include <cstdlib>     // getenv / _wgetenv: the per-user module cache's location
#include <fstream>     // directoryWritable's probe file
#include <string>
#include <unordered_map>

extern Flag kSpecDivergeDebug;   // phorm_flags.cpp; read only here (checkSpecDivergence)

// Thread-local member definitions — each thread gets its own module cache
// so concurrent Runtime instances don't share stale TypeInfo* pointers.
// EXCEPTION: optLevel_ is process-GLOBAL. It's a single scalar with no thread
// affinity; as a thread_local it would default to 0 (O0) on any thread the host
// never configured -- an actor worker thread, where a nested compile() would then
// load a separate O0 pmod set instead of the host's warm pmods.
std::atomic<int> ModuleLoader::optLevel_{0};
thread_local std::vector<std::filesystem::path> ModuleLoader::searchPaths_;

// The thread's loaded and loading modules, each built on its first use. An unordered container's
// constructor allocates, and a thread_local at namespace scope is constructed when any thread
// starts, a thread another component starts before the C runtime has its heap included (a
// profiler's injection thread): its malloc would run on a null heap and the process die
// before main (test_startup_threads).
ModuleLoader::ModuleMap& ModuleLoader::loadedModules() {
    thread_local ModuleMap modules;
    return modules;
}
FlatSet<ISymbol>& ModuleLoader::loadingModules() {
    thread_local FlatSet<ISymbol> modules;
    return modules;
}

// The published-interface bytes live in each module's moduleStore_ PerModule entry
// (interfaceBytes / pmodPath), written by storeModuleInterface and read by
// tryGetPublishedInterface -- both below, after PerModule is a complete type.

// Module store. Runtime is a complete type here (phorm_runtime.h), so the
// unique_ptr map's element destructor is emitted in this TU.
//
// PerModule is the build-scoped data a module's jobs touch. The FE state itself already
// lives in the Runtime (Runtime::compileState_), so the store need not duplicate it --
// `runtime` reaches everything. `backend` is the module's Loop-A fork-join state (join
// counter + deferred diagnostics/timing); the C-pool scheduler floods into it in the
// front-end task and drains it in the continuation that fires the synth-tail/serialize
// when backend.remaining hits 0 -- so it must outlive the flood, hence a store field
// rather than a stack local (as it is for the synchronous runPipeline path).
struct PerModule {
    std::unique_ptr<Runtime> runtime;   // the module's live Runtime, born in the store
    // How many times storeBirthRuntime replaced this entry's Runtime. >1 under a live FE/may-suspend
    // chain means a double-birth raced the previous compileState away (may-suspend null-state class).
    std::atomic<uint32_t> birthGen{0};
    // A front end is running on this entry's Runtime: set at birth, cleared when that front end
    // fails (a success publishes, after which a compile reuses the entry or retires it to a fresh
    // PerModule). A second birth meanwhile would destroy the Runtime under the running front end, so
    // storeBirthRuntime refuses it, naming the module, instead of freeing it.
    std::atomic<bool> birthInFlight{false};
    BackendJobState backend;            // per-module Loop-A fork-join state
    PipelineConfig config;              // backend pass config; outlives the flood (flooded closures
                                        // capture it by ref, the flooding task returns before they run)
    // This module's lifecycle bodies by name, recorded at publish: a dependent serves them from the
    // spec store (serveDepInitFunctions) without reading this module's IR.
    ModuleLoader::LifecycleNames lifecycle;
    // Its backend tail is still to run (set at a compiled module's publish, cleared when the tail
    // has run): until then a tail-synthesized lifecycle body may be absent from the spec store.
    std::atomic<bool> backendTailPending{false};
    // The facts this module's image recorded, published by its backend tail; null until then,
    // and for a module loaded from its pmod (its importers took the facts from the image).
    std::shared_ptr<const ModuleFacts> facts;
    // The dependency table of the image this entry was filled from (ModuleLoader::storeBuiltAgainst):
    // set by a fresh load from the pmod it read, or by the backend tail from the image it wrote.
    std::shared_ptr<const std::vector<ModuleDepHash>> builtAgainst;
    // This module's PUBLISHED interface bytes (the pmod's interface sections) + its pmod path -- the one
    // cross-thread home a dependent PULLS at its front-end (tryGetPublishedInterface ->
    // resolveConsumerInterface). Set at this module's publish under moduleStoreMutex_; non-null is
    // the "published" signal.
    //
    // IMMUTABLE AND SHARED, so a reader takes a reference rather than a copy. A module CAN be
    // published again in one session -- recompiled with changed content while a session outlives
    // the compile -- and that swaps the pointer; a reader still holding the old bytes keeps them.
    std::shared_ptr<const std::vector<uint8_t>> interfaceBytes;
    std::filesystem::path pmodPath;
    // This module's FULL pmod bytes (interface + IR + globals), loaded from disk ONCE cross-thread the
    // first time any consumer needs its IR/global-data (getOrLoadFullBytes). Written once under
    // moduleStoreMutex_, then immutable -- consumers openView it with no per-thread copy. Distinct from
    // interfaceBytes, which is published earlier (at FE-complete) and is interface-only.
    std::vector<uint8_t> fullBytes;
    // Canonical specializations HOMED in THIS module (this is their TEMPLATE module), keyed by
    // mangled name. unique_ptr for address stability across map growth: a waiting consumer holds a
    // SpecEntry* and polls its `pipelined` atomic lock-free while other keys are inserted
    // concurrently. Written once by the module whose backend built the spec (specPublish); read by
    // any consumer (specClaimOrGet + deserialize).
    FlatMap<ISymbol, std::unique_ptr<SpecEntry>> specBytes;
};

// Has this module published its interface? One home for the question the store asks everywhere.
static bool isPublished(const PerModule& pm) {
    return pm.interfaceBytes && !pm.interfaceBytes->empty();
}

compile_timing::TimedMutex ModuleLoader::moduleStoreMutex_;
FlatMap<ISymbol, std::unique_ptr<PerModule>> ModuleLoader::moduleStore_;
std::vector<std::unique_ptr<PerModule>> ModuleLoader::retiredStore_;
std::vector<std::unique_ptr<SpecEntry>> ModuleLoader::retiredSpecs_;

ModuleLoader::StoreStats ModuleLoader::storeStats() {
    StoreStats s;
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    for (const auto& kv : moduleStore_) {
        const PerModule* pm = kv.second.get();
        if (!pm) { continue; }
        ++s.modules;
        s.fullBytes += pm->fullBytes.size();
        s.interfaceBytes += pm->interfaceBytes ? pm->interfaceBytes->size() : 0;
        s.specEntries += pm->specBytes.size();
        for (const auto& se : pm->specBytes) {
            if (!se.second) { continue; }
            s.specBodyBytes += se.second->payload.body.size();
            s.specBodyCapacity += se.second->payload.body.capacity();
        }
        if (pm->runtime) {
            ++s.liveRuntimes;
            size_t fns = 0, instrs = 0;
            pm->runtime->retainedIrCounts(&fns, &instrs);
            s.irFunctions += fns;
            s.irInstructions += instrs;
            s.callables += pm->runtime->callables.callableCount();
            s.genericAsts += pm->runtime->callables.ownedGenericAstCount();
            s.types += pm->runtime->types.typeCount();
        }
    }
    return s;
}

size_t ModuleLoader::storeRuntimeCount() {
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    size_t n = 0;
    for (const auto& kv : moduleStore_)
        if (kv.second && kv.second->runtime) ++n;
    return n;
}

void ModuleLoader::storeTypeOwners(FlatMap<const TypeInfo*, ISymbol>& out) {
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    for (const auto& kv : moduleStore_) {
        if (!kv.second || !kv.second->runtime) { continue; }
        for (const TypeInfo* t : kv.second->runtime->types.allTypes()) { out.emplace(t, kv.first); }
    }
}

std::mutex ModuleLoader::sessionMutex_;
std::atomic<int> ModuleLoader::openSessions_{0};

void ModuleLoader::openSession() {
    std::lock_guard<std::mutex> lk(sessionMutex_);
    // A session is a compile, so it holds the compile pool too (work_stealing_pool.h).
    WorkStealingPool::acquire();
    openSessions_.fetch_add(1, std::memory_order_acq_rel);
}

void ModuleLoader::closeSession() {
    std::lock_guard<std::mutex> lk(sessionMutex_);
    // Declared first so it runs last: the store's entries below are destroyed while the pool
    // still stands, and the last session's release then joins its workers.
    struct ReleasePool { ~ReleasePool() { WorkStealingPool::release(); } } releasePool;
    if (openSessions_.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
    // The last session: nothing is compiling, so nothing holds a store pointer. Move the entries
    // out under the store lock and destroy them outside it -- a Runtime's teardown is long and must
    // not hold the mutex every store accessor takes. sessionMutex_ stays held throughout, so a
    // session opening meanwhile starts on the empty store only once this one is gone.
    FlatMap<ISymbol, std::unique_ptr<PerModule>> doomed;
    std::vector<std::unique_ptr<PerModule>> doomedRetired;
    std::vector<std::unique_ptr<SpecEntry>> doomedSpecs;
    {
        std::lock_guard<compile_timing::TimedMutex> storeLk(moduleStoreMutex_);
        doomed.swap(moduleStore_);
        doomedRetired.swap(retiredStore_);
        doomedSpecs.swap(retiredSpecs_);
    }
    // The pmod byte cache is the session's too: the files it holds were read or
    // written for this compile.
    ModuleReader::clearPmodCache();
    // So are the payloads' shared types: every payload that named them went with the store.
    PayloadTypeDict::session().clear();
}

void ModuleLoader::requireSession(const char* site) {
    if (openSessions_.load(std::memory_order_acquire) > 0) return;
    throw std::runtime_error(std::string("ModuleLoader::") + site
        + ": module store entry created with no CompileSession open -- the compile entry point"
          " that reached here must hold one, or nothing frees what it builds");
}

PerModule& ModuleLoader::moduleEntry(ISymbol module) {
    requireSession("moduleEntry");
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto& slot = moduleStore_[module];
    if (!slot) slot = std::make_unique<PerModule>();
    return *slot;
}

// Canonical specialization store. Get-or-create the (templateModule, mangledName) entry under the
// store mutex; the FIRST creator is the sole builder (outClaimed=true), everyone after reads/waits
// the returned address-stable entry. The insert-under-lock IS the claim -- a bare `pipelined` bool
// with no claim would let two builders both think they won.
SpecEntry* ModuleLoader::specClaimOrGet(ISymbol templateModule, ISymbol mangledName, bool& outClaimed) {
    requireSession("specClaimOrGet");
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto& slot = moduleStore_[templateModule];
    if (!slot) slot = std::make_unique<PerModule>();
    auto& entry = slot->specBytes[mangledName];   // default-inserts a null unique_ptr if absent
    outClaimed = !entry;                           // was just created here => this caller builds it
    if (!entry) entry = std::make_unique<SpecEntry>();
    return entry.get();
}

// Spec-store serialize probe -- part of the compile-timing report (PHORM_COMPILE_TIMINGS). Counts the
// per-function spec payloads serialized (buildSpecPayload) vs the number ever consumed cross-module, to
// show how much of the eager per-function serialize lands on payloads no other module reads. (The
// serialize runs parallelized on the backend flood, so this waste is summed-CPU, not wall.)
static std::atomic<uint64_t> g_specPublish{0};        // buildSpecPayload serializes (per function)
static std::atomic<uint64_t> g_specConsumeTotal{0};   // consumeFunctionPayload from a SpecEntry (all consumers)
static std::atomic<uint64_t> g_specConsumeDistinct{0};// distinct specs consumed >= once

void ModuleLoader::noteSpecConsumed(const SpecEntry* e) {
    useTallyMarkUsed(UseTally::STORE_IR, e);   // every spec-store consumption passes here
    if (!compile_timing::enabled()) return;
    // A cached module's spec is a reference into its image: nothing was serialized for it, so it
    // is in none of the probe's counts.
    if (e && e->payload.image) return;
    g_specConsumeTotal.fetch_add(1, std::memory_order_relaxed);
    if (e && !e->consumedOnce.exchange(true, std::memory_order_relaxed))
        g_specConsumeDistinct.fetch_add(1, std::memory_order_relaxed);
}

void ModuleLoader::reportSpecStats() {
    uint64_t pub = g_specPublish.load(std::memory_order_relaxed);
    uint64_t dist = g_specConsumeDistinct.load(std::memory_order_relaxed);
    uint64_t tot = g_specConsumeTotal.load(std::memory_order_relaxed);
    const double unconsumed = pub ? 100.0 * (double)(pub - dist) / (double)pub : 0.0;
    fprintf(stderr, "  spec serialize probe\n");
    fprintf(stderr, "    %-17s %8llu\n", "published", (unsigned long long)pub);
    fprintf(stderr, "    %-17s %8llu\n", "distinct-consumed", (unsigned long long)dist);
    fprintf(stderr, "    %-17s %8llu\n", "total-consumes", (unsigned long long)tot);
    fprintf(stderr, "    %-17s %7.0f%%\n", "unconsumed", unconsumed);
}

// A per-worker context for work that needs a CompileContext to exist but never touches its
// registries: a payload's staging IR, a fresh load's registry-free image read. Constructing one
// costs ~400us (a full TypeRegistry + a CallableRegistry seeded with every builtin), so each
// worker builds it once. Per THREAD, not shared: a shared one would race its CallableRegistry.
static CompileContext& scratchContext() {
    static thread_local CompileContext ctx;
    return ctx;
}

// Fill a claimed SpecEntry's payload from a finished post-regalloc Function: the body IR (serialized
// WITHOUT the owner rodata blob, so RODATA_ADDR disps stay owner-relative), plus the referenced rodata
// as (owner-entry-offset -> content) and the referenced globals as (module-local disp -> (name,
// module)). The consumer content-interns the rodata into its OWN segment and remaps those disps; a
// GLOBAL_ADDR's (globalModule, module-local disp) is portable and resolved as is -- so no owner blob,
// no rodataBase, builder-independent bytes.
static void buildSpecPayload(const IR& ownerIR, ISymbol ownerName, ISymbol home,
                             Function* func, FunctionPayload& e) {
    if (compile_timing::enabled()) g_specPublish.fetch_add(1, std::memory_order_relaxed);   // spec probe
    // Body: serialize JUST this one function through the full ModuleWriter over a one-function IR (the
    // consumer decodes it via openView -> loadInterface (needs INTERFACE + INTERNAL_META) ->
    // loadIRFunction (SECTION_IR)). The referenced rodata + globals travel
    // separately as e.rodata / e.globals below (owner-relative disps, remapped by content/name), so tmp
    // must have EMPTY (builtin-seeded only) segments -- otherwise collectInternals would fold the owner's
    // globals into this body's INTERNAL_META (which the consumer DOES read). The ModuleWriter reads type
    // info off the function's TypeInfo* pointers, never the scratch context's registries, so it is a pure
    // staging scaffold and its segments stay read-only during a write.
    //
    // PER-WORKER reuse: the context is the entire per-publish cost -- the clone, serialize, and
    // rodata/global scan are all sub-microsecond -- so tmp is built on scratchContext() once per worker;
    // only tmp.functions is refilled each call, and the builtin-seeded segments are identical to a fresh
    // context's, so the bytes are unchanged. (tmp is constructed after the context it references, so it
    // is destroyed first.)
    static compile_timing::Probe probeTotal("payload.build");
    compile_timing::ProbeScope scopeTotal(probeTotal);
    static thread_local IR tmp(scratchContext());
    {
        static compile_timing::Probe probe("payload.clone");
        compile_timing::ProbeScope scope(probe);
        tmp.functions.clear();
        tmp.functions.push_back(func->clone());
        // The payload's interface entry is where the served function's inferred facts travel
        // (purity, termination, noReturn, operator fixity), and the writer reads them off
        // `callable` -- which `clone` leaves null because its other callers rebind across
        // registries. Without this every served specialization ships flags 0, and the
        // consumer's registration overwrites its own facts with them: a `_bounds_fail<Elem>`
        // without noReturn keeps a checked loop's call edge, reloading the array every element.
        tmp.functions.back()->callable = func->callable;
    }
    // Nothing to copy for globals -- a GLOBAL_ADDR carries its own
    // (globalModule, module-local disp), both portable; the consumer resolves base[globalModule] itself.
    // The writer must outlive this scope, so its constructor is timed by a scope ended early.
    static compile_timing::Probe probeCtor("payload.writerConstruct");
    std::optional<compile_timing::ProbeScope> ctorScope;
    ctorScope.emplace(probeCtor);
    ModuleWriter mw;
    ctorScope.reset();
    // Payload bytes never leave the session, so they carry no string or type table: strings
    // are ISymbol indices and types are ids in the session's shared dictionary.
    static const bool sharedTables = kPayloadSharedTables.asBool();
    if (sharedTables) {
        mw.useSymbolStrings();
        mw.useSharedTypes(PayloadTypeDict::session());
    }
    {
        static compile_timing::Probe probe("payload.writerSetIR");
        compile_timing::ProbeScope scope(probe);
        // Named for the entry's HOME, never its builder: which module builds a shared spec is
        // thread timing, and the consumer reads this name as the body's owner.
        mw.setModuleName(home);
        mw.setIR(tmp);
    }
    {
        static compile_timing::Probe probe("payload.writeToBuffer");
        compile_timing::ProbeScope scope(probe);
        if (!mw.writeToBuffer(e.body) || e.body.empty())
            throw std::runtime_error(std::string("buildSpecPayload: body serialize failed for spec '")
                + func->name.c_str() + "'");
    }
    static compile_timing::Probe probeScan("payload.scanRodataGlobals");
    compile_timing::ProbeScope scopeScan(probeScan);
    collectPayloadReferences(*func, ownerIR.rodata, ownerIR.globals.variables, ownerName, e);
}

// The module a quote image is written as. No module can have it (a module is named by its
// file), so the reader takes every type the image names as a reference to an existing one --
// resolved by (name, module) -- and never as one of the image's own to define or make private.
ISymbol quoteImageModule() {
    static const ISymbol name = ISymbol::intern("<quote>");
    return name;
}

std::vector<uint8_t> encodeQuoteImage(const Node& body) {
    // The writer reads every type off the body's own TypeInfo pointers, which are valid here, in
    // the registering compile; the scaffold IR only gives it the segments it walks, all empty.
    static thread_local IR scaffold(scratchContext());
    ModuleWriter mw;
    mw.setModuleName(quoteImageModule());
    mw.setIR(scaffold);
    mw.addTemplateBody(&body);
    std::vector<uint8_t> image;
    if (!mw.writeToBuffer(image) || image.empty())
        throw std::runtime_error("encodeQuoteImage: the quote body did not serialize");
    return image;
}

std::unique_ptr<Node> decodeQuoteImage(const std::vector<uint8_t>& image, int sourceId,
                                       CompileContext& ctx) {
    ModuleReader reader(ctx);
    NodeList bodies;
    if (!reader.openView(image.data(), image.size()) || !reader.decodeTemplates(bodies))
        throw std::runtime_error("decodeQuoteImage: " + reader.getError());
    if (bodies.size() != 1)
        throw std::runtime_error("decodeQuoteImage: a quote image holds one body, this one "
                                 + std::to_string(bodies.size()));
    // The decode stamps the image's module on every node; the body names the source it was
    // registered with (its module's, or a script's own buffer).
    bodies[0]->retagSource(SourceLocation::moduleSourceId(quoteImageModule()), sourceId);
    return std::move(bodies[0]);
}

void collectPayloadReferences(const Function& fn, const RodataSegment& rodata,
                              const std::vector<GlobalVariable>& ownGlobals, ISymbol owner,
                              FunctionPayload& out) {
    // Walk the function's instructions once. A RODATA_ADDR.disp lies INSIDE one owner rodata
    // entry (entryContaining); the WHOLE containing entry is carried, keyed by its start, and the
    // consumer relocates the disp by its offset within that entry. A disp inside no entry is an
    // invariant break. GLOBAL_ADDR.disp is the START of an owner global. try_emplace dedups AND
    // skips the content copy when the key is present.
    for (const auto& block : fn.blocks) {
        if (!block) continue;
        for (const auto& instr : block->instructions) {
            if (instr.op == OpRegistry::RODATA_ADDR) {
                uint32_t d = static_cast<uint32_t>(
                    std::get<RodataAddr>(memOperand(instr)).offset);
                const RodataEntry* re = rodata.entryContaining(d);
                if (!re) {
                    std::string offs;
                    for (const auto& cand : rodata.entries)
                        offs += std::to_string(cand.offset) + "(+" + std::to_string(cand.size) + ") ";
                    throw std::runtime_error("collectPayloadReferences: RODATA_ADDR offset "
                        + std::to_string(d) + " matches no rodata entry in '"
                        + fn.name.c_str() + "' [owner='" + owner.c_str()
                        + "' rodataTotal=" + std::to_string(rodata.totalSize)
                        + " entries: " + offs + "]");
                }
                const char* p = rodata.data.data() + re->offset;
                out.rodata.try_emplace(static_cast<uint32_t>(re->offset), p, p + re->size);
            } else if (instr.op == OpRegistry::GLOBAL_ADDR) {
                // disp is MODULE-LOCAL and instr.globalModule is the owning identity -- both portable
                // across consumers, which resolve base[globalModule]+disp and do NOT remap the disp. So
                // there is NO flattened-offset lookup here (on a reordered warm layout a flattened disp
                // can match a DIFFERENT global).
                // Record (name, globalModule) for the on-demand-placement path: own globals live in
                // `ownGlobals` at their module-local offset (find the name there); a dep global lives in
                // the accumulator and its name is resolved on demand (leave empty). Keyed by module-local disp.
                const GlobalAddr g = std::get<GlobalAddr>(memOperand(instr));
                ISymbol gmod = g.module;
                ISymbol gname;
                for (const auto& cand : ownGlobals) {
                    ISymbol candMod = cand.module.empty() ? owner : cand.module;
                    if (candMod == gmod && static_cast<int32_t>(cand.offset) == g.offset) { gname = cand.name; break; }
                }
                out.globals.try_emplace(static_cast<uint32_t>(g.offset), gname, gmod);
            }
        }
    }
}

// `--flag payload-dump-dir=DIR`: every published payload's body to DIR/<key>.pmod, and one line
// per publish to DIR/index.txt -- and every function a consumer is served from a fresh-loaded
// module's IMAGE, which publishes no payload, at its decode. With `--flag payload-shared-tables=0`
// a body is a self-contained pmod whose ids follow the walk order, so the same function gives the
// same bytes in any run: a cold (flood-built) and a warm (image-served) dump diff by key, and
// tools/pmoddiff.phorm names what differs, type flags included.
// The decoded form of a published function, for comparing two compiles' copies of it: everything a
// consumer receives, with every registry- and builder-specific id replaced by a name. Types are
// written as name@module, and their trait flags go to `typeFlags` separately so a flag-only
// difference stays distinguishable from a code difference. A DROP is rendered by type NAME:
// renderInstr prints its `disp`, which is an index into whichever registry produced it.
static std::string renderPublishedFunction(const Function& f, std::string& typeFlags) {
    std::set<std::string> flagLines;
    // Flags for the type AND everything the payload's type table carries with it: base, fields,
    // type arguments, alias targets. Listing only the named types would hide a difference in a
    // type reached only as another's argument (UMapBucket<string,int> inside
    // Array<UMapBucket<...>>, with and without its copy/move traits).
    std::unordered_set<TypeInfo::ConstPointer> flagged;
    std::function<void(TypeInfo::ConstPointer)> recordFlags = [&](TypeInfo::ConstPointer t) {
        if (!t || !flagged.insert(t).second) return;
        // A primitive travels as a fixed builtin id, flags and all left behind, so its flags
        // (which differ by the builder's imports: `hash` marks int HASHABLE) never reach a
        // consumer. Listing them would report a difference no payload carries.
        if (t->module == sym::BUILTIN && !t->base) return;
        char fl[32];
        std::snprintf(fl, sizeof(fl), " %#llx", (unsigned long long)t->flags);
        flagLines.insert(t->traceName() + fl);
        recordFlags(t->base);
        for (TypeInfo::ConstPointer ft : t->fields.types) recordFlags(ft);
        for (TypeInfo::ConstPointer at : t->genericTypeArgs) recordFlags(at);
        for (const auto& alias : t->typeAliases) recordFlags(alias.second);
    };
    auto typeName = [&](TypeInfo::ConstPointer t) -> std::string {
        if (!t) return "null";
        recordFlags(t);
        return t->traceName();
    };
    std::string out = "fn " + std::string(f.name.c_str()) + " -> " + typeName(f.returnType) + "\n";
    for (const auto& [pn, pt] : f.params) out += "  param " + std::string(pn.c_str()) + " : " + typeName(pt) + "\n";
    out += "  stackSize=" + std::to_string(f.stackSize) + " frameRegs=" + std::to_string(f.frameNumRegisters)
         + " clobber=" + std::to_string(f.clobberMask.fileMask(RegCls::Gpr)) + "/"
         + std::to_string(f.clobberMask.fileMask(RegCls::Vec))
         + (f.clobberMaskComputed ? " computed" : "") + "\n";
    FlatMap<const BasicBlock*, size_t> index;
    for (size_t i = 0; i < f.blocks.size(); ++i) index[f.blocks[i].get()] = i;
    for (size_t i = 0; i < f.blocks.size(); ++i) {
        const BasicBlock& b = *f.blocks[i];
        out += "b" + std::to_string(i) + " " + b.label.c_str() + " succs=";
        for (const BasicBlock* s : b.successors) out += std::to_string(index.count(s) ? index[s] : SIZE_MAX) + ",";
        out += " align=" + std::to_string(b.alignLoopHeader) + "/" + std::to_string(b.alignLoopId) + "\n";
        for (const Instruction& in : b.instructions) {
            out += "  " + renderInstr(in);
            if (!in.callArgTypes().empty()) {
                out += "  ; argTypes=";
                for (TypeInfo::ConstPointer t : in.callArgTypes()) out += typeName(t) + ",";
            }
            if (in.callReturnType()) out += "  ; retType=" + typeName(in.callReturnType());
            out += "\n";
        }
    }
    for (const std::string& l : flagLines) typeFlags += l + "\n";
    return out;
}

void dumpServedFunction(ISymbol home, ISymbol name, ISymbol builder, const char* kind,
                        const FunctionPayload& p, const Function& f) {
    static const std::string dir = kPayloadDumpDir.asStr();
    if (dir.empty()) return;
    static std::mutex mu;
    auto fnv = [](uint64_t h, const void* data, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
        return h;
    };
    const uint64_t basis = 1469598103934665603ULL;
    const std::string keyText = std::string(home.c_str()) + "|" + name.c_str();
    const uint64_t key = fnv(basis, keyText.data(), keyText.size());
    uint64_t rodataHash = basis;
    for (const auto& [off, content] : p.rodata) {
        rodataHash = fnv(rodataHash, &off, sizeof(off));
        rodataHash = fnv(rodataHash, content.data(), content.size());
    }
    std::string globals;
    for (const auto& [off, nm] : p.globals)
        globals += std::to_string(off) + ":" + nm.first.c_str() + "@" + nm.second.c_str() + ",";
    char keyHex[17];
    std::snprintf(keyHex, sizeof(keyHex), "%016llx", (unsigned long long)key);
    std::lock_guard<std::mutex> lk(mu);
    std::filesystem::create_directories(dir);
    std::string typeFlags;
    const std::string text = renderPublishedFunction(f, typeFlags);
    auto writeFile = [&](const std::string& ext, const void* data, size_t n) {
        if (FILE* out = std::fopen((dir + "/" + keyHex + ext).c_str(), "wb")) {
            std::fwrite(data, 1, n, out);
            std::fclose(out);
        }
    };
    writeFile(".pmod", p.body.data(), p.body.size());
    writeFile(".txt", text.data(), text.size());
    writeFile(".flags", typeFlags.data(), typeFlags.size());
    if (FILE* out = std::fopen((dir + "/index.txt").c_str(), "a")) {
        std::fprintf(out, "%s\t%s\thome=%s\tname=%s\tby=%s\tbody=%zu\trodata=%016llx\tglobals=%s\n",
                     keyHex, kind, home.c_str(), name.c_str(),
                     builder.c_str(), p.body.size(), (unsigned long long)rodataHash, globals.c_str());
        std::fclose(out);
    }
}

// Canonical-spec publish at BE completion. A cross-module specialization (its template module
// `func->callable->module` differs from the module that built it) is HOMED in its template module's
// spec store; the first duplicate builder to finish CLAIMS the canonical (templateModule, mangled)
// entry, fills it (body + content rodata + named globals) once, and release-stores `pipelined`.
// Later duplicate builders see the claim and no-op. Consumers content-intern/name-resolve these into
// their OWN segments instead of scanning a live (possibly pre-regalloc) IR.
// Content-addressed spec publish keyed by an EXPLICIT home module. Claims the canonical SpecEntry for
// (home, func->mangledName()) and, if this caller wins the claim, serializes the builder-independent
// payload (body + referenced rodata/globals) into it. No context guards here; the caller applies them.
// ---------------------------------------------------------------------------
// spec-hold-* rendezvous (test-only). A fixed sleep only WIDENS a window, and which module
// reaches it first is still scheduling; these make one party wait for another's event, so
// the specstore selftest meets each mid-fill state on every run. Every wait is bounded by
// spec-hold-ms and throws past it: a schedule that cannot complete is a broken test, not a
// state to carry on from.
// ---------------------------------------------------------------------------
struct SpecHoldRule {
    std::string fn;       // substring of the mangled name
    std::string module;   // the compiling (or consuming) module; empty = the program
    std::string cond;     // flag-specific; empty when the rule names none
};

static std::vector<SpecHoldRule> parseSpecHoldRules(const Flag& flag) {
    std::vector<SpecHoldRule> rules;
    const std::string text = flag.asStr();
    size_t start = 0;
    while (start < text.size()) {
        size_t end = text.find(';', start);
        if (end == std::string::npos) end = text.size();
        std::string rule = text.substr(start, end - start);
        start = end + 1;
        if (rule.empty()) continue;
        // The LAST '@': a mangled name carries its own (`box_get@Box<i16>*`), a module name none.
        const size_t at = rule.rfind('@');
        if (at == std::string::npos)
            throw std::runtime_error("--flag " + flag.canonical() + ": rule '" + rule
                + "' needs fn@module[=condition]");
        SpecHoldRule r;
        r.fn = rule.substr(0, at);
        std::string rest = rule.substr(at + 1);
        const size_t eq = rest.find('=');
        r.module = rest.substr(0, eq);
        if (eq != std::string::npos) r.cond = rest.substr(eq + 1);
        rules.push_back(std::move(r));
    }
    return rules;
}

static const SpecHoldRule* matchSpecHold(const std::vector<SpecHoldRule>& rules, ISymbol mangled,
                                         ISymbol module) {
    const std::string_view name(mangled.c_str());
    for (const SpecHoldRule& r : rules)
        if (name.find(r.fn) != std::string_view::npos && r.module == module.c_str()) return &r;
    return nullptr;
}

template <typename Pred>
static void specHoldWait(const char* what, ISymbol mangled, Pred ready) {
    static const int boundMs = kSpecHoldMs.asInt();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(boundMs);
    while (!ready()) {
        if (std::chrono::steady_clock::now() > deadline)
            throw std::runtime_error(std::string("spec-hold: '") + mangled.c_str() + "' waited "
                + std::to_string(boundMs) + " ms for " + what + " -- the schedule cannot complete");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// A builder that has just won the claim: hold the entry claimed-but-unfilled until a
// consumer has seen it that way (=any, the default), seen it after a steal (=steal), or is
// about to steal this build's job and wait for it (=intent).
static void specHoldFill(const SpecEntry* e, ISymbol compilingModule, const Function* func, SpecSite site) {
    static const std::vector<SpecHoldRule> rules = parseSpecHoldRules(kSpecHoldFill);
    if (rules.empty()) return;
    const ISymbol mangled = func->mangledName();
    const SpecHoldRule* r = matchSpecHold(rules, mangled, compilingModule);
    if (!r) return;
    const std::string cond = r->cond.empty() ? std::string("any") : r->cond;
    if (cond != "any" && cond != "steal" && cond != "intent")
        throw std::runtime_error("--flag spec-hold-fill: unknown condition '" + r->cond + "' (any, steal, intent)");
    compileTrace("[t%lu] [spec] hold-fill site=%s '%s' by='%s' until=%s", getCurrentThreadId(),
                 specSiteName(site), mangled.c_str(), compilingModule.c_str(), cond.c_str());
    const char* what = cond == "steal"  ? "a consumer to see it mid-fill after a steal"
                     : cond == "intent" ? "a consumer to steal its job"
                                        : "a consumer to see it mid-fill";
    specHoldWait(what, mangled, [&] {
        const std::atomic<int>& seen = cond == "steal" ? e->seenMidFillSteal
                                     : cond == "intent" ? e->stealIntents : e->seenMidFill;
        return seen.load(std::memory_order_acquire) > 0;
    });
    compileTrace("[t%lu] [spec] hold-fill released '%s'", getCurrentThreadId(), mangled.c_str());
}

void ModuleLoader::specHoldServe(ISymbol home, ISymbol mangled, ISymbol consumer) {
    static const std::vector<SpecHoldRule> rules = parseSpecHoldRules(kSpecHoldServe);
    if (rules.empty()) return;
    const SpecHoldRule* r = matchSpecHold(rules, mangled, consumer);
    if (!r) return;
    const bool jobHeld = r->cond == "job-held";
    if (!jobHeld && r->cond != "claimed")
        throw std::runtime_error("--flag spec-hold-serve: condition must be claimed or job-held, not '"
            + r->cond + "'");
    compileTrace("[t%lu] [spec] hold-serve '%s' consumer='%s' until=%s", getCurrentThreadId(),
                 mangled.c_str(), consumer.c_str(), r->cond.c_str());
    specHoldWait(jobHeld ? "its producer job to hold" : "a builder to claim it", mangled, [&] {
        const SpecEntry* e = specGetForWait(home, mangled);
        if (!e) return false;
        if (jobHeld) return e->producerJobHeld.load(std::memory_order_acquire);
        return e->publishing.load(std::memory_order_acquire) && !e->pipelined.load(std::memory_order_acquire);
    });
    compileTrace("[t%lu] [spec] hold-serve released '%s'", getCurrentThreadId(), mangled.c_str());
}

void ModuleLoader::specNoteMidFill(const SpecEntry* e, bool viaSteal) {
    e->seenMidFill.fetch_add(1, std::memory_order_acq_rel);
    if (viaSteal) e->seenMidFillSteal.fetch_add(1, std::memory_order_acq_rel);
}

void ModuleLoader::specNoteStealIntent(const SpecEntry* e) {
    e->stealIntents.fetch_add(1, std::memory_order_acq_rel);
}

// A body under a plain name whose calls go to charging versions: an actor-only function charged
// in place (splitSharedActorFunctions) -- the program's body, not the function's.
bool callsChargingVersionUnderPlainName(const Function& func) {
    if (isChargingName(func.mangledName())) return false;
    // Invariant guard (permanent): the walk below reads the blocks, which the thread pipelining
    // this body reallocates: a flood that keys its entries after its backend jobs start would
    // re-walk each body on the flooding thread while another rebuilds it.
    const unsigned long owner = func.pipeliningThread.load(std::memory_order_acquire);
    if (owner != 0 && owner != getCurrentThreadId())
        throw std::runtime_error(std::string("callsChargingVersionUnderPlainName: '") + func.name.c_str()
            + "' is being pipelined by thread " + std::to_string(owner) + "; its blocks cannot be read here");
    for (const auto& blk : func.blocks)
        if (blk)
            for (const Instruction& in : blk->instructions)
                if (in.op == OpRegistry::CALL && in.callTarget() && isChargingName(in.callTarget()->mangledName))
                    return true;
    return false;
}

// spec-diverge-debug: `func` lost the publish of `e` to another build. Once the filler finishes,
// compare what each would serve -- the serialized payload, and the body instruction by instruction --
// and print where they differ. A builder-dependent body is a compile whose output depends on which
// build published first.
static void checkSpecDivergence(const SpecEntry* e, const IR& ownerIR, ISymbol compilingModule, ISymbol home,
                                Function* func, SpecSite loserSite) {
    while (!e->pipelined.load(std::memory_order_acquire)) std::this_thread::yield();
    const uint32_t fillerUnit = e->builtByUnit.load(std::memory_order_acquire);
    const int fillerSite = e->builtAtSite.load(std::memory_order_acquire);
    // The unit and the publish site: one build publishes a body more than once (its backend job,
    // then its tail), and two builds publish it once each.
    const char* fillerOrigin = e->builtFromOrigin.load(std::memory_order_acquire);
    const std::string fillerName = std::string(fillerUnit ? ISymbol::fromIndex(fillerUnit).c_str() : "?") + "/" +
        (fillerSite >= 0 ? specSiteName(static_cast<SpecSite>(fillerSite)) : "?") + "/" +
        (fillerOrigin ? fillerOrigin : "?");
    const std::string loserName = std::string(ownerIR.buildUnit.empty() ? compilingModule.c_str()
                                                                       : ownerIR.buildUnit.c_str()) +
                                  "/" + specSiteName(loserSite) + "/" + func->bodyOrigin;
    const char* filler = fillerName.c_str();
    const char* loser = loserName.c_str();
    if (e->payload.image) {
        std::fprintf(stderr, "[SPEC-DIVERGE] unchecked fn=%s home=%s filler=%s (an image) loser=%s\n",
                     func->name.c_str(), home.c_str(), filler, loser);
        return;
    }
    FunctionPayload mine;
    buildSpecPayload(ownerIR, compilingModule, home, func, mine);
    std::string typeFlags;
    const std::string text = renderPublishedFunction(*func, typeFlags);
    // Rodata and globals are keyed by the OWNER's offsets, which the consumer remaps (and so are the
    // body's displacements): offsets that differ with the same contents are not a different body.
    auto rodataContents = [](const FunctionPayload& p) {
        std::vector<std::vector<char>> out;
        for (const auto& [off, content] : p.rodata) out.push_back(content);
        std::sort(out.begin(), out.end());
        return out;
    };
    auto globalIds = [](const FunctionPayload& p) {
        std::vector<std::pair<ISymbol, ISymbol>> out;
        for (const auto& [off, id] : p.globals) out.push_back(id);
        std::sort(out.begin(), out.end(), [](const auto& x, const auto& y) {
            return std::make_pair(x.first.index(), x.second.index()) < std::make_pair(y.first.index(), y.second.index());
        });
        return out;
    };
    const bool bodySame = mine.body == e->payload.body;
    const bool rodataSame = mine.rodata == e->payload.rodata;
    const bool rodataContentSame = rodataContents(mine) == rodataContents(e->payload);
    const bool globalsSame = mine.globals == e->payload.globals;
    const bool globalIdsSame = globalIds(mine) == globalIds(e->payload);
    // A rodata reference renders as `sentinel <owner offset>`, an offset the consumer remaps by the
    // entry's content: two builders' different offsets for one literal are the same body. Name
    // each by its content's place in content order instead.
    auto byContent = [](const std::string& s, const FunctionPayload& p) {
        std::vector<std::pair<std::vector<char>, uint32_t>> entries;
        for (const auto& [off, content] : p.rodata) entries.push_back({content, off});
        std::sort(entries.begin(), entries.end());
        std::string out = s;
        for (size_t k = 0; k < entries.size(); ++k) {
            const std::string from = "sentinel " + std::to_string(entries[k].second) + "]";
            const std::string to = "rodata#" + std::to_string(k) + "]";
            for (size_t at = out.find(from); at != std::string::npos; at = out.find(from, at + to.size()))
                out.replace(at, from.size(), to);
        }
        return out;
    };
    const bool textSame = text == e->fillerText ||
        (rodataContentSame && byContent(text, mine) == byContent(e->fillerText, e->payload));
    // The one-function image's sections: the body is a whole pmod image (PmodHeader, then its
    // SectionEntry table), so a difference the rendering cannot see still has a section.
    auto sections = [](const std::vector<uint8_t>& img) {
        std::map<uint32_t, std::pair<size_t, size_t>> out;   // type -> (offset, size)
        if (img.size() < sizeof(PmodHeader)) return out;
        PmodHeader h;
        std::memcpy(&h, img.data(), sizeof h);
        for (uint32_t i = 0; i < h.sectionCount; ++i) {
            const size_t at = sizeof(PmodHeader) + i * sizeof(SectionEntry);
            if (at + sizeof(SectionEntry) > img.size()) break;
            SectionEntry s;
            std::memcpy(&s, img.data() + at, sizeof s);
            out[s.type] = {s.offset, s.size};
        }
        return out;
    };
    // Equivalent though the bytes differ: the same instructions by content, the same rodata and
    // globals by content, and no section but the IR one (where the owner offsets live) differs.
    auto onlyIrSectionDiffers = [&]() {
        const auto ta = sections(e->payload.body), tb = sections(mine.body);
        if (ta.empty() || tb.empty()) return false;
        if (ta.size() != tb.size()) return false;
        for (const auto& [type, ab] : ta) {
            auto it = tb.find(type);
            if (it == tb.end()) return false;
            if (type == SECTION_IR) continue;
            const bool same = ab.second == it->second.second &&
                              std::memcmp(e->payload.body.data() + ab.first, mine.body.data() + it->second.first,
                                          ab.second) == 0;
            if (!same) return false;
        }
        return true;
    };
    if (!bodySame && textSame && text != e->fillerText && rodataContentSame && globalIdsSame &&
        onlyIrSectionDiffers()) {
        std::fprintf(stderr, "[SPEC-DIVERGE] same fn=%s home=%s filler=%s loser=%s (rodata offsets differ, "
                     "contents equal)\n", func->name.c_str(), home.c_str(), filler, loser);
        return;
    }
    if (bodySame && rodataSame && globalsSame && textSame) {
        std::fprintf(stderr, "[SPEC-DIVERGE] same fn=%s home=%s filler=%s loser=%s\n", func->name.c_str(),
                     home.c_str(), filler, loser);
        return;
    }
    size_t at = 0;
    while (at < mine.body.size() && at < e->payload.body.size() && mine.body[at] == e->payload.body[at]) ++at;
    std::fprintf(stderr, "[SPEC-DIVERGE] DIFFER fn=%s home=%s filler=%s loser=%s body=%s(%zu vs %zu bytes, "
                 "first difference at %zu) rodataOffsets=%s rodataContents=%s globalOffsets=%s globalIds=%s "
                 "text=%s\n", func->name.c_str(), home.c_str(), filler, loser, bodySame ? "same" : "differ",
                 e->payload.body.size(), mine.body.size(), at, rodataSame ? "same" : "differ",
                 rodataContentSame ? "same" : "differ", globalsSame ? "same" : "differ",
                 globalIdsSame ? "same" : "differ", textSame ? "same" : "differ");
    // Which sections of the one-function image differ.
    if (!bodySame) {
        const auto sa = sections(e->payload.body), sb = sections(mine.body);
        std::string list;
        if (std::memcmp(e->payload.body.data(), mine.body.data(),
                        std::min({sizeof(PmodHeader), e->payload.body.size(), mine.body.size()})) != 0)
            list += " header=differ";
        for (const auto& [type, ab] : sa) {
            auto it = sb.find(type);
            if (it == sb.end()) { list += " sec" + std::to_string(type) + "=filler-only"; continue; }
            const auto [aoff, asz] = ab;
            const auto [boff, bsz] = it->second;
            const bool same = asz == bsz && aoff + asz <= e->payload.body.size() && boff + bsz <= mine.body.size() &&
                              std::memcmp(e->payload.body.data() + aoff, mine.body.data() + boff, asz) == 0;
            if (!same)
                list += " sec" + std::to_string(type) + "=differ(" + std::to_string(asz) + "/" + std::to_string(bsz) + ")";
        }
        for (const auto& [type, ab] : sb)
            if (!sa.count(type)) list += " sec" + std::to_string(type) + "=loser-only";
        std::fprintf(stderr, "[SPEC-DIVERGE]   sections:%s\n", list.empty() ? " (table only)" : list.c_str());
        // SECTION_INTERNAL_META decoded, one line per entry (writeInternalMeta's layout), so a
        // difference there is named. Strings are names when the image carries ISymbol indices.
        // A bounded read over one section of an image, for the decoders below.
        struct ImageCursor {
            const std::vector<uint8_t>& img;
            size_t at;
            size_t end;
            bool take(void* dst, size_t n) {
                if (at + n > end || at + n > img.size()) return false;
                std::memcpy(dst, img.data() + at, n);
                at += n;
                return true;
            }
        };
        auto metaEntries = [&](const std::vector<uint8_t>& img, const std::map<uint32_t, std::pair<size_t, size_t>>& secs) {
            std::vector<std::string> out;
            auto it = secs.find(SECTION_INTERNAL_META);
            if (it == secs.end() || img.size() < sizeof(PmodHeader)) return out;
            PmodHeader h;
            std::memcpy(&h, img.data(), sizeof h);
            const bool symbols = (h.flags & MODULE_SYMBOL_STRINGS) != 0;
            auto str = [&](uint32_t id) {
                return symbols ? std::string(id ? ISymbol::fromIndex(id).c_str() : "") : "#" + std::to_string(id);
            };
            ImageCursor c{img, it->second.first, it->second.first + it->second.second};
            auto take = [&c](void* dst, size_t n) { return c.take(dst, n); };
            InternalMetaHeader mh;
            if (!take(&mh, sizeof mh)) return out;
            for (uint32_t i = 0; i < mh.globalCount; ++i) {
                GlobalEntry g;
                if (!take(&g, sizeof g)) return out;
                out.push_back("global " + str(g.nameStringId) + " type#" + std::to_string(g.typeId) + " off=" +
                              std::to_string(g.offset) + " size=" + std::to_string(g.size) + " initAst=" +
                              std::to_string(g.initAstBlobSize));
                c.at += g.initAstBlobSize;
            }
            for (uint32_t i = 0; i < mh.functionCount; ++i) {
                FunctionEntry f;
                if (!take(&f, sizeof f)) return out;
                char flags[16];
                std::snprintf(flags, sizeof flags, "0x%04x", (unsigned)f.flags);
                std::string line = "fn " + str(f.mangledNameStringId) + " name=" + str(f.nameStringId) + " ret#" +
                                   std::to_string(f.returnTypeId) + " flags=" + flags + " src=" +
                                   str(f.sourceModuleStringId) + " params=";
                for (uint16_t p = 0; p < f.paramCount; ++p) {
                    ParamEntry pe;
                    if (!take(&pe, sizeof pe)) return out;
                    line += str(pe.nameStringId) + ":#" + std::to_string(pe.typeId) + ",";
                }
                out.push_back(line);
            }
            return out;
        };
        // SECTION_INTERNAL_BORROW_FACTS decoded likewise (writeBorrowFacts' layout).
        auto borrowEntries = [&](const std::vector<uint8_t>& img, const std::map<uint32_t, std::pair<size_t, size_t>>& secs) {
            std::vector<std::string> out;
            auto it = secs.find(SECTION_INTERNAL_BORROW_FACTS);
            if (it == secs.end()) return out;
            ImageCursor c{img, it->second.first, it->second.first + it->second.second};
            auto take = [&c](void* dst, size_t n) { return c.take(dst, n); };
            auto ref = [](uint16_t v) {
                const BorrowRef r = decodeBorrowRef(v);
                static const char* ends[] = {"object", "direct", "deep"};
                return "p" + std::to_string(r.param) + "." + ends[static_cast<int>(r.end)] + (r.assumed ? "(assumed)" : "");
            };
            uint32_t count = 0;
            if (!take(&count, sizeof count)) return out;
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t name = 0;
                uint16_t nr = 0, ns = 0, nf = 0;
                if (!take(&name, sizeof name) || !take(&nr, 2) || !take(&ns, 2) || !take(&nf, 2)) return out;
                std::string line = "fn #" + std::to_string(name) + " result=[";
                for (uint16_t k = 0; k < nr; ++k) { uint16_t v; if (!take(&v, 2)) return out; line += ref(v) + " "; }
                line += "] stores=[";
                for (uint16_t k = 0; k < ns; ++k) {
                    uint16_t a, b;
                    if (!take(&a, 2) || !take(&b, 2)) return out;
                    line += ref(a) + "<-" + ref(b) + " ";
                }
                line += "] frees=[";
                for (uint16_t k = 0; k < nf; ++k) {
                    uint16_t a;
                    uint32_t part;
                    if (!take(&a, 2) || !take(&part, 4)) return out;
                    line += ref(a) + (part ? ".part#" + std::to_string(part) : std::string()) + " ";
                }
                out.push_back(line + "]");
            }
            return out;
        };
        const std::vector<std::string> ba = borrowEntries(e->payload.body, sa), bb = borrowEntries(mine.body, sb);
        if (ba != bb) {
            for (const std::string& x : ba) std::fprintf(stderr, "[SPEC-DIVERGE]   borrow filler: %s\n", x.c_str());
            for (const std::string& y : bb) std::fprintf(stderr, "[SPEC-DIVERGE]   borrow loser:  %s\n", y.c_str());
        }
        const std::vector<std::string> ma = metaEntries(e->payload.body, sa), mb = metaEntries(mine.body, sb);
        int metaShown = 0;
        for (const std::string& x : ma)
            if (std::find(mb.begin(), mb.end(), x) == mb.end() && metaShown++ < 6)
                std::fprintf(stderr, "[SPEC-DIVERGE]   meta filler-only: %s\n", x.c_str());
        for (const std::string& y : mb)
            if (std::find(ma.begin(), ma.end(), y) == ma.end() && metaShown++ < 12)
                std::fprintf(stderr, "[SPEC-DIVERGE]   meta loser-only:  %s\n", y.c_str());
        if (ma == mb && sa.count(SECTION_INTERNAL_META))
            std::fprintf(stderr, "[SPEC-DIVERGE]   meta entries decode equal (%zu); the difference is in bytes "
                         "this decode skips\n", ma.size());
    }
    // The rendering's differing lines, so the difference has a name; bytes that differ while the
    // rendering does not mean the rendering leaves out what differs.
    auto lines = [](const std::string& s) {
        std::vector<std::string> out;
        size_t start = 0;
        for (size_t i = 0; i <= s.size(); ++i)
            if (i == s.size() || s[i] == '\n') {
                out.push_back(s.substr(start, i - start));
                start = i + 1;
            }
        return out;
    };
    const std::vector<std::string> a = lines(e->fillerText), b = lines(text);
    int shown = 0;
    for (size_t i = 0; i < std::max(a.size(), b.size()) && shown < 8; ++i) {
        const std::string& x = i < a.size() ? a[i] : std::string("<none>");
        const std::string& y = i < b.size() ? b[i] : std::string("<none>");
        if (x == y) continue;
        std::fprintf(stderr, "[SPEC-DIVERGE]   line %zu filler: %s\n[SPEC-DIVERGE]   line %zu loser:  %s\n", i,
                     x.c_str(), i, y.c_str());
        ++shown;
    }
}

static void publishSpecKeyed(ISymbol compilingModule, const IR& ownerIR, Function* func, ISymbol home,
                             SpecSite site) {
    if (home.empty()) return;   // script/program-local -- no module imports it
    // Invariant guard (permanent): what another module's home serves under a plain name is the
    // plain function, so it calls no charging version (builtSpecHome keeps a body charged in
    // place local). One that did would reach every later consumer, which has no such callee.
    if (home != compilingModule && callsChargingVersionUnderPlainName(*func))
        throw std::runtime_error(std::string("publishSpecKeyed: '") + func->name.c_str() + "' (home '"
            + home.c_str() + "', built by '" + compilingModule.c_str()
            + "') calls a charging version under its plain name; publishing it would serve that "
              "body to programs with no such callee");
    // A released body has no blocks: it would serialize as an EMPTY function and pass the
    // virtual-register guard below, since there is nothing left to check.
    if (func->irReleased) {
        throw std::runtime_error(std::string("publishSpecKeyed: '") + func->name.c_str()
            + "' (home '" + home.c_str() + "') was released before it was published");
    }
    // Invariant guard (permanent): a consumer imports a served body pipelined=true and skips its
    // backend, so it MUST be post-regalloc. Checked on the ground truth (no surviving virtual
    // register), not the `pipelined` flag, and HERE because every served body is published here.
    // BEFORE the claim below: a throw after it would leave the entry claimed and never filled,
    // which turns a compile error into consumers waiting forever.
    const Instruction* badInstr = nullptr;
    if (VReg vr = InstrAccess::firstVirtualReg(*func, badInstr); vr != NO_REG) {
        // renderInstr omits a CALL's register fields, so name them: which one holds the vreg decides
        // whether it is a live operand or leftover metadata.
        std::string fields;
        if (badInstr) {
            fields = " [rd=" + std::to_string(badInstr->rd.num()) + " rs1=" + std::to_string(badInstr->rs1.num())
                   + " rs2=" + std::to_string(badInstr->rs2.num())
                   + " callResult=" + std::to_string(badInstr->callResult().num()) + " callArgs=";
            for (VReg a : badInstr->callArgs) fields += std::to_string(a.num()) + ",";
            fields += "]";
        }
        throw std::runtime_error(std::string("publishSpecKeyed: '") + func->name.c_str()
            + "' (home '" + home.c_str() + "', built by '" + compilingModule.c_str()
            + "') is NOT post-regalloc -- virtual register v" + std::to_string(vr.num()) + " survives in `"
            + (badInstr ? renderInstr(*badInstr) : std::string("?")) + "`" + fields
            + "; publishing it would ship pre-regalloc IR to every consumer");
    }
    bool created = false;
    SpecEntry* e = ModuleLoader::specClaimOrGet(home, func->mangledName(), created);   // entry usually already exists (flood made it)
    // actor-reach-debug: which build published what, and whether it is the body consumers get. The
    // hash tells two builders' copies of one name apart.
    auto actorPublish = [&](const char* outcome) {
        if (!actorChargeTraceOn() ||
            !(isChargingName(func->mangledName()) || func->actorFacts != 0 || preemptCheckCount(*func) > 0))
            return;
        const uint32_t filler = e->builtByUnit.load(std::memory_order_acquire);
        // A charging version's verdict: needed, or inert (the plain body under another name); its
        // reason is the [ACTOR-INERT] line for the same fn@address.
        const char* verdict = !isChargingName(func->mangledName())                    ? "-"
                              : func->has(Function::ActorFact::InertForActors) ? "inert"
                                                                              : "needed";
        actorChargeTrace("[ACTOR-PUBLISH] %s fn=%s@%p home=%s unit=%s site=%s bodyHash=%016llx facts=0x%03x "
                         "verdict=%s entryFilledBy=%s %s", outcome, func->name.c_str(), (void*)func, home.c_str(),
                         ownerIR.buildUnit.empty() ? "?" : ownerIR.buildUnit.c_str(), specSiteName(site),
                         (unsigned long long)staticBodyHash(*func), (unsigned)func->actorFacts, verdict,
                         filler ? ISymbol::fromIndex(filler).c_str() : "-", actorBodySummary(*func).c_str());
    };
    bool expected = false;
    if (!e->publishing.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        // Another duplicate builder fills it.
        // `origin`: "generated" is a body built here, "clone" one consumed from the store and
        // published again. A generated body that another build filled (`filledBy`) is a duplicate build.
        const uint32_t fillUnit = e->builtByUnit.load(std::memory_order_acquire);
        compileTrace("[t%lu] [spec] lost site=%s '%s' home='%s' by='%s' filled=%d origin=%s filledBy=%s",
                     getCurrentThreadId(), specSiteName(site), func->name.c_str(), home.c_str(),
                     compilingModule.c_str(), (int)e->pipelined.load(std::memory_order_acquire), func->bodyOrigin,
                     fillUnit ? ISymbol::fromIndex(fillUnit).c_str() : "-");
        actorPublish("lost");
        if (kSpecDivergeDebug.asBool()) checkSpecDivergence(e, ownerIR, compilingModule, home, func, site);
        return;
    }
    e->builtBy.store(compilingModule.index(), std::memory_order_release);
    e->builtByUnit.store(ownerIR.buildUnit.index(), std::memory_order_release);
    e->builtAtSite.store(static_cast<int>(site), std::memory_order_release);
    e->builtFromOrigin.store(func->bodyOrigin, std::memory_order_release);
    actorPublish("filled");
    specHoldFill(e, compilingModule, func, site);
    if (kMacroDebug) {
        const uint64_t bh = staticBodyHash(*func);
        MACRO_LOG("PUBLISH-live fn='%s' home='%s' by='%s' stackSize=%lld liveBodyHash=%016llx",
                  func->name.c_str(), home.c_str(), compilingModule.c_str(),
                  (long long)func->stackSize, (unsigned long long)bh);
    }
    buildSpecPayload(ownerIR, compilingModule, home, func, e->payload);
    if (kSpecDivergeDebug.asBool()) {
        std::string typeFlags;
        e->fillerText = renderPublishedFunction(*func, typeFlags);
    }
    dumpServedFunction(home, func->mangledName(), compilingModule, "BUILT", e->payload, *func);
    if (useTallyOn()) {
        int64_t instrs = 0;
        for (const auto& bb : func->blocks) if (bb) instrs += static_cast<int64_t>(bb->instructions.size());
        useTallyRecord(e, &ownerIR, home, func->mangledName(), StoreIrKind::BUILT, instrs);
    }
    e->pipelined.store(true, std::memory_order_release);
    compileTrace("[t%lu] [spec] fill site=%s '%s' home='%s' by='%s' entry=%s key=%d body=%zu rodata=%zu globals=%zu",
                 getCurrentThreadId(), specSiteName(site), func->name.c_str(), home.c_str(),
                 compilingModule.c_str(), created ? "new" : "existing",
                 e->producerKey.load(std::memory_order_acquire) != 0,
                 e->payload.body.size(), e->payload.rodata.size(), e->payload.globals.size());
}

// The spec-store home of a function BUILT by `compilingModule`: its linked CallableInfo's module, or,
// for a lifecycle body (which has no CallableInfo), the compiling module. Empty = do not publish.
//
// A specialization over a SCRIPT-LOCAL type is program-local whatever its home: `Array<S>`'s
// members are homed in `array`, but `S` is spelled bare in their names, so a second program's
// different `S` would key the same entry and consume the first program's body -- a destructor
// built for `struct S { int v; }` destroying a `struct S { int[] v; }`, which leaks its array.
// Only a store that outlives one program (conphorm's suite-wide session) can see it.
static ISymbol builtSpecHome(ISymbol compilingModule, const IR& ir, const Function* func) {
    if (func->callable) {
        for (TypeInfo::ConstPointer t : func->callable->signature)
            if (t && t->mentionsScriptLocalType()) return ISymbol();
        for (TypeInfo::ConstPointer t : func->callable->specializationArgs)
            if (t && t->mentionsScriptLocalType()) return ISymbol();
        // Another home's function charged in place, for this program's actor alone: its body,
        // not the function's, as a script-local type's specialization is.
        if (func->callable->module != compilingModule && callsChargingVersionUnderPlainName(*func))
            return ISymbol();
        return func->callable->module;
    }
    return ir.isLifecycleFunction(func) ? compilingModule : ISymbol();
}

// The home `func` is published to when this module builds it, or none: a cloned import is not
// a build (see maybePublishSpec), and a function builtSpecHome gives no home is never served.
ISymbol builtSpecHomeOf(ISymbol compilingModule, const IR& ir, const Function* func) {
    return func->imported ? ISymbol() : builtSpecHome(compilingModule, ir, func);
}


// Flood publisher: publish a FRESHLY-BUILT function, keyed by its home (builtSpecHome).
// Two structural filters:
//   - no home: a null callable on anything but a lifecycle body means the function is
//     mid-build/incomplete -- never serialize a half-formed body.
//   - `imported`: never publish a CLONED body. The flood iterates a module's own IR (no clones), but the
//     choke-point publishers (pipelineAllFunctions / synthesizeBackendTail / build-on-miss) run over a
//     CONSUMER's ir_, which also holds imported bodies. Publishing a clone -- e.g. the char*->string
//     converting ctor `string@char*` cloned into a program -- homes a bogus entry a later consumer
//     deserializes as a DUPLICATE ci that races the real serve ("serve failed to link"). A clone is not a
//     build.
void ModuleLoader::maybePublishSpec(ISymbol compilingModule,
                                    const IR& ownerIR, Function* func, SpecSite site) {
    if (!func) return;
    ISymbol home = builtSpecHomeOf(compilingModule, ownerIR, func);
    if (home.empty()) {
        compileTrace("[t%lu] [spec] skip site=%s '%s' by='%s' (%s)", getCurrentThreadId(),
                     specSiteName(site), func->name.c_str(), compilingModule.c_str(),
                     func->imported ? "imported" : "no spec home");
        return;
    }
    PROFILE("Publish::spec");   // per-function content-addressed spec serialize (cross-module)
    // Whichever module first demands a specialization builds it HERE; every module that
    // demands it later consumes it as a Function::clone. Under parallel compile which module
    // does which is a race, so the two copies must be byte-identical. This one carries IRGen's
    // edge-CREATION order, while clone() derives edges from the instruction stream: same edges
    // and same code in a different order, so a module's pmod would depend on whether it won
    // that race. Normalize to clone()'s
    // canonical order at the one point every published function passes through. Safe to
    // mutate: the body is fully pipelined by now, so no optimization sees the reordering.
    rebuildBlockEdgesFromInstructions(*func);
    publishSpecKeyed(compilingModule, ownerIR, func, home, site);
}

const char* specSiteName(SpecSite site) {
    switch (site) {
    case SpecSite::BackendJob:    return "backend-job";
    case SpecSite::ModuleInit:    return "module-init";
    case SpecSite::BackendTail:   return "backend-tail";
    case SpecSite::OnDemandBuild: return "on-demand-build";
    case SpecSite::LifecycleBody: return "lifecycle-body";
    case SpecSite::Comptime:      return "comptime";
    case SpecSite::ImageLoad:     return "image-load";
    case SpecSite::ChargingBuild: return "charging-build";
    default:
        throw std::runtime_error("specSiteName: unknown SpecSite " + std::to_string(static_cast<int>(site)));
    }
}

// The spec-store home of a function in a FRESH-loaded module's image: the home module its IR index
// records, or, for a lifecycle body (which records none), the module being loaded. Empty = not served.
static ISymbol imageSpecHome(ISymbol loadedModule, const ModuleReader::ImageIndex& index,
                             const ModuleReader::ImageFunction& fn) {
    if (!fn.module.empty()) return fn.module;
    const bool lifecycle = fn.name == index.init || fn.name == index.thaw || fn.name == index.fini
                        || fn.name == index.entry || fn.name == index.exit;
    return lifecycle ? loadedModule : ISymbol();
}

// Fresh-load publisher: fill the (home, mangled) entry with a REFERENCE into the module's image, which
// every consumer decodes into its own registry. A copy of a spec
// another module already published loses the claim and is left alone.
static void publishImageSpec(ISymbol loaded, ISymbol home, const std::shared_ptr<const std::vector<uint8_t>>& image,
                             const ModuleReader::ImageFunction& fn) {
    const ISymbol mangled = mangledOfCallName(fn.name);
    bool created = false;
    SpecEntry* e = ModuleLoader::specClaimOrGet(home, mangled, created);
    bool expected = false;
    if (!e->publishing.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        compileTrace("[t%lu] [spec] lost site=%s '%s' home='%s' filled=%d", getCurrentThreadId(),
                     specSiteName(SpecSite::ImageLoad), fn.name.c_str(), home.c_str(),
                     (int)e->pipelined.load(std::memory_order_acquire));
        return;
    }
    e->builtBy.store(loaded.index(), std::memory_order_release);
    const ISymbol unit = ISymbol::intern(std::string("image:") + loaded.c_str());
    e->builtByUnit.store(unit.index(), std::memory_order_release);
    if (isChargingName(fn.name))
        actorChargeTrace("[ACTOR-PUBLISH] filled fn=%s home=%s unit=%s site=image-load", fn.name.c_str(),
                         home.c_str(), unit.c_str());
    e->payload.image = image;
    e->payload.imageFunction = fn.name;
    if (useTallyOn())
        useTallyRecord(e, image.get(), home, mangled, StoreIrKind::FRESH_LOADED, fn.recordSize);
    e->pipelined.store(true, std::memory_order_release);
    compileTrace("[t%lu] [spec] fill site=%s '%s' home='%s' entry=%s key=%d", getCurrentThreadId(),
                 specSiteName(SpecSite::ImageLoad), fn.name.c_str(), home.c_str(),
                 created ? "new" : "existing", e->producerKey.load(std::memory_order_acquire) != 0);
}

// Create the canonical entry EARLY (at flood) for a cross-module specialization, so a consumer that
// serves it mid-build finds the entry and drives it to completion rather than racing the live IR. The
// insert IS the "someone will build this" signal; the `publishing` CAS (maybePublishSpec) picks WHICH
// duplicate builder fills it. No-op for regular functions / an already-created entry.
//
// With `key`, records `func` as the entry's producerKey -- the key its job is registered under (its
// Function's jobKey). A consumer that finds the entry UNFILLED `stealJobFor`s this key to RUN or wait
// for the exact producing job instead of blind-waiting, so a key is set only once that job exists: a
// key with no job would send every consumer to build a copy of its own. First writer wins the key (CAS
// 0->key): any keyed builder's job drives the build, and maybePublishSpec's CAS still elects the
// single canonical fill.
void ModuleLoader::ensureSpecEntry(ISymbol compilingModule, const IR& ir, Function* func, SpecSite site,
                                   bool key) {
    if (!func) return;
    ensureSpecEntryAt(builtSpecHomeOf(compilingModule, ir, func), compilingModule, func, site, key);
}

ISymbol ModuleLoader::specHome(ISymbol compilingModule, const IR& ir, const Function* func) {
    return builtSpecHomeOf(compilingModule, ir, func);
}

void ModuleLoader::ensureSpecEntryAt(ISymbol home, ISymbol compilingModule, Function* func, SpecSite site,
                                     bool key) {
    if (!func || home.empty()) return;      // a clone, mid-build, or script/program-local -- not served
    if (key) {
        // A job that builds `func` alone: a component of one.
        keySpecEntry(home, compilingModule, func, site, {func->jobKey.value}, {});
        return;
    }
    bool created = false;
    specClaimOrGet(home, func->mangledName(), created);   // get-or-create; we only need it to EXIST
}

bool ModuleLoader::keySpecEntry(ISymbol home, ISymbol compilingModule, Function* func, SpecSite site,
                                const std::vector<uint64_t>& componentKeys,
                                const std::vector<const SpecEntry*>& componentEntries) {
    if (!func || home.empty()) return true;
    bool created = false;
    SpecEntry* e = specClaimOrGet(home, func->mangledName(), created);
    if (!e) return true;
    bool keyed = false;
    {
        // Under the mutex, so a consumer that sees the key reads this component, never a loser's.
        std::lock_guard<std::mutex> lock(e->componentMutex);
        uint64_t expected = 0;
        keyed = e->producerKey.compare_exchange_strong(expected, func->jobKey.value,
                                                       std::memory_order_acq_rel, std::memory_order_relaxed);
        if (keyed) {
            e->componentKeys = componentKeys;
            e->componentEntries = componentEntries;
        }
    }
    compileTrace("[t%lu] [spec] key site=%s '%s' home='%s' by='%s' entry=%s key=%s filled=%d component=%zu",
                 getCurrentThreadId(), specSiteName(site), func->name.c_str(), home.c_str(),
                 compilingModule.c_str(), created ? "new" : "existing", keyed ? "won" : "had",
                 (int)e->pipelined.load(std::memory_order_acquire), componentKeys.size());
    return keyed || e->producerKey.load(std::memory_order_acquire) == func->jobKey.value;
}

bool ModuleLoader::buildInSpecJob(ISymbol compilingModule, const IR& ir, Function* func, SpecSite site,
                                  const std::function<void()>& build) {
    if (builtSpecHomeOf(compilingModule, ir, func).empty()) {
        build();
        return false;
    }
    bool published = false;
    WorkStealingPool::instance().runKeyedHere(func->jobKey.value, [&] {
        ensureSpecEntry(compilingModule, ir, func, site, true);
        build();
        maybePublishSpec(compilingModule, ir, func, site);
        published = true;
    });
    // A job already held the key, and was run or waited for instead: what it left unbuilt is
    // built here.
    if (!published && !func->isPipelined()) build();
    return published;
}

// A module's backend job for `func`, at its start: hold until a consumer is about to steal it
// (=intent, the default), and with =other-claim until another builder also holds the entry's
// claim -- so the steal finds the job running and returns to an entry this job cannot fill.
static const SpecHoldRule* matchSpecHoldJob(ISymbol compilingModule, const Function* func) {
    static const std::vector<SpecHoldRule> rules = parseSpecHoldRules(kSpecHoldJob);
    if (rules.empty() || !func) return nullptr;
    return matchSpecHold(rules, func->mangledName(), compilingModule);
}

bool ModuleLoader::specHoldsJob(ISymbol compilingModule, const Function* func) {
    return matchSpecHoldJob(compilingModule, func) != nullptr;
}

void ModuleLoader::specHoldJob(ISymbol compilingModule, const IR& ir, Function* func) {
    const SpecHoldRule* r = matchSpecHoldJob(compilingModule, func);
    if (!r) return;
    const ISymbol mangled = func->mangledName();
    const bool otherClaim = r->cond == "other-claim";
    if (!otherClaim && !r->cond.empty() && r->cond != "intent")
        throw std::runtime_error("--flag spec-hold-job: unknown condition '" + r->cond + "' (intent, other-claim)");
    const ISymbol home = builtSpecHome(compilingModule, ir, func);
    SpecEntry* e = const_cast<SpecEntry*>(specGetForWait(home, mangled));
    if (!e)
        throw std::runtime_error(std::string("spec-hold-job: '") + mangled.c_str() + "' in '"
            + compilingModule.c_str() + "' has no store entry -- its flood should have keyed one");
    e->producerJobHeld.store(true, std::memory_order_release);
    compileTrace("[t%lu] [spec] hold-job '%s' by='%s' until=%s", getCurrentThreadId(), mangled.c_str(),
                 compilingModule.c_str(), otherClaim ? "other-claim" : "intent");
    specHoldWait(otherClaim ? "a consumer to steal it while another builder holds the claim"
                            : "a consumer to steal it", mangled, [&] {
        return e->stealIntents.load(std::memory_order_acquire) > 0 &&
               (!otherClaim || e->publishing.load(std::memory_order_acquire));
    });
    compileTrace("[t%lu] [spec] hold-job released '%s'", getCurrentThreadId(), mangled.c_str());
}

// Consumer fetch: the canonical SpecEntry for (templateModule, mangled) if it EXISTS (created at
// flood), pipelined or not. Address-stable (unique_ptr pointee, alive for the whole build), so the
// caller may poll `->pipelined` lock-free after the lock drops. nullptr only if absent -- no producer
// has flooded it, so the caller builds it locally (buildSpecLocally) or reports it unserved.
const SpecEntry* ModuleLoader::specGetForWait(ISymbol templateModule, ISymbol mangledName) {
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto it = moduleStore_.find(templateModule);
    if (it == moduleStore_.end() || !it->second) return nullptr;
    auto& sb = it->second->specBytes;
    auto se = sb.find(mangledName);
    return (se != sb.end() && se->second) ? se->second.get() : nullptr;
}

// C-pool driver store accessors (PerModule is complete here; the driver in parallel_compiler.cpp
// only sees the forward declaration, so it reaches the store through these).
Runtime& ModuleLoader::storeBirthRuntime(ISymbol module) {
    PROFILE("Driver::storeBirthRuntime");   // per-module Runtime ctor (type + callable registry init)
    PerModule& pm = moduleEntry(module);
    if (pm.birthInFlight.exchange(true, std::memory_order_acq_rel))
        throw std::runtime_error(std::string("storeBirthRuntime: module '") + module.c_str() +
                                 "' is already being compiled by another compile in this process; "
                                 "two compiles of one module at once would destroy the first's Runtime");
    pm.runtime = std::make_unique<Runtime>();
    uint32_t gen = pm.birthGen.fetch_add(1, std::memory_order_relaxed) + 1;
    if (kLazyIrDebug) fprintf(stderr, "[storelife] BIRTH '%s' rt=%p gen=%u\n",
                              module.c_str(), (void*)pm.runtime.get(), gen);
    // Always visible under PHORM_COMPILE_TRACE — decisive for may-suspend null-state races.
    compileTrace("[t%lu] BIRTH      %s rt=%p gen=%u", getCurrentThreadId(), module.c_str(),
                 (void*)pm.runtime.get(), gen);
    return *pm.runtime;
}

void ModuleLoader::storeFrontEndFailed(ISymbol module) {
    moduleEntry(module).birthInFlight.store(false, std::memory_order_release);
}

void ModuleLoader::storeReleaseRuntime(ISymbol module) {
    std::unique_ptr<Runtime> doomed;
    {
        std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
        auto it = moduleStore_.find(module);
        if (it == moduleStore_.end() || !it->second || !it->second->runtime)
            throw std::runtime_error(std::string("storeReleaseRuntime: module '") + module.c_str()
                + "' has no Runtime to release");
        if (!isPublished(*it->second))
            throw std::runtime_error(std::string("storeReleaseRuntime: module '") + module.c_str()
                + "' has not published; its dependents would have nothing to read");
        doomed = std::move(it->second->runtime);
    }
    compileTrace("[t%lu] RELEASE    %s rt=%p", getCurrentThreadId(), module.c_str(), (void*)doomed.get());
    // Destroyed here, outside the store lock: a Runtime's teardown is long.
}

Runtime* ModuleLoader::storeRuntime(ISymbol module) {
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto it = moduleStore_.find(module);
    return (it != moduleStore_.end()) ? it->second->runtime.get() : nullptr;
}

void ModuleLoader::storeSeedBuiltinEntry() {
    // Called single-threaded at compile() start, before any job spawns -- so the check-then-birth needs
    // no extra lock beyond the ones storeRuntime/storeBirthRuntime take. The store is not cleared while a
    // session is open, so one birth persists for the session; skip the re-birth (it would free a Runtime a
    // consumer may hold).
    if (storeRuntime(sym::BUILTIN)) return;
    storeBirthRuntime(sym::BUILTIN);
}

uint32_t ModuleLoader::storeBirthGen(ISymbol module) {
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto it = moduleStore_.find(module);
    return (it != moduleStore_.end()) ? it->second->birthGen.load(std::memory_order_relaxed) : 0;
}

bool ModuleLoader::storeFullyBuilt(ISymbol module) {
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto it = moduleStore_.find(module);
    // Published == built: the caller asks about an earlier compile() of this session, which ran to
    // completion, and everything a consumer takes from a module is its published bytes and spec
    // entries -- never its Runtime. (Do not add "has functions": a generic-only module such as array
    // legitimately has none, and failing it would rebuild it on every resolve.)
    bool built = it != moduleStore_.end() && it->second && isPublished(*it->second);
    if (kLazyIrDebug) fprintf(stderr, "[storelife] fullyBuilt? '%s' -> %s\n", module.c_str(), built ? "YES" : "NO");
    return built;
}

void ModuleLoader::retireStoreEntry(ISymbol module) {
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    // Its function entries in every home, its own included.
    for (auto& [home, pm] : moduleStore_) {
        if (!pm) continue;
        for (auto e = pm->specBytes.begin(); e != pm->specBytes.end();) {
            if (e->second && e->second->builtBy.load(std::memory_order_acquire) == module.index()) {
                retiredSpecs_.push_back(std::move(e->second));
                e = pm->specBytes.erase(e);
            } else {
                ++e;
            }
        }
    }
    // Its own entry, less what others built there, which a new entry carries on.
    auto it = moduleStore_.find(module);
    if (it == moduleStore_.end() || !it->second) return;
    auto fresh = std::make_unique<PerModule>();
    fresh->specBytes = std::move(it->second->specBytes);
    retiredStore_.push_back(std::move(it->second));
    it->second = std::move(fresh);
}

BackendJobState& ModuleLoader::storeBackend(ISymbol module) {
    return moduleEntry(module).backend;
}

PipelineConfig& ModuleLoader::storeConfig(ISymbol module) {
    return moduleEntry(module).config;
}

void ModuleLoader::storeModuleInterface(ISymbol module, const IR& ir,
                                        const std::filesystem::path& pmodPath,
                                        std::vector<uint8_t> bytes) {
    auto nameOf = [](const Function* f) { return f ? f->mangledName() : ISymbol(); };
    storeModuleInterface(module,
                         LifecycleNames{nameOf(ir.initFunction), nameOf(ir.thawFunction),
                                        nameOf(ir.finiFunction), nameOf(ir.entryFunction),
                                        nameOf(ir.exitFunction), nameOf(ir.tlsDtorFunction)},
                         pmodPath, std::make_shared<const std::vector<uint8_t>>(std::move(bytes)),
                         true,       // compiled: its backend tail is still to run
                         nullptr);   // and records the table of the image it writes
}

void ModuleLoader::storeModuleInterface(ISymbol module, const LifecycleNames& lifecycle,
                                        const std::filesystem::path& pmodPath,
                                        std::shared_ptr<const std::vector<uint8_t>> bytes,
                                        bool backendTailPending,
                                        std::shared_ptr<const std::vector<ModuleDepHash>> builtAgainst) {
    // Publish UNDER the lock, so tryGetPublishedInterface reads (also under the lock) never race the
    // write. This is the single interface publish; a non-empty interfaceBytes is a dependent's "dep
    // is published" signal.
    requireSession("storeModuleInterface");
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto& slot = moduleStore_[module];
    if (!slot) slot = std::make_unique<PerModule>();
    slot->interfaceBytes = std::move(bytes);
    slot->pmodPath = pmodPath;
    slot->lifecycle = lifecycle;
    slot->backendTailPending.store(backendTailPending, std::memory_order_release);
    slot->facts.reset();   // a republish is a new compile: its facts are not out yet
    slot->builtAgainst = std::move(builtAgainst);
}

void ModuleLoader::markBackendTailDone(ISymbol module) {
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto it = moduleStore_.find(module);
    if (it != moduleStore_.end() && it->second)
        it->second->backendTailPending.store(false, std::memory_order_release);
}

bool ModuleLoader::backendTailDone(ISymbol module) {
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto it = moduleStore_.find(module);
    return it == moduleStore_.end() || !it->second ||
           !it->second->backendTailPending.load(std::memory_order_acquire);
}

void ModuleLoader::storeWrittenImage(ISymbol module, ModuleFacts facts, std::vector<ModuleDepHash> deps) {
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto it = moduleStore_.find(module);
    if (it == moduleStore_.end() || !it->second)
        throw std::runtime_error(std::string("storeWrittenImage: '") + module.c_str() +
                                 "' has no store entry");
    it->second->facts = std::make_shared<const ModuleFacts>(std::move(facts));
    it->second->builtAgainst = std::make_shared<const std::vector<ModuleDepHash>>(std::move(deps));
}

std::shared_ptr<const std::vector<ModuleDepHash>> ModuleLoader::storeBuiltAgainst(ISymbol module) {
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto it = moduleStore_.find(module);
    return (it == moduleStore_.end() || !it->second) ? nullptr : it->second->builtAgainst;
}

std::shared_ptr<const ModuleFacts> ModuleLoader::storeFacts(ISymbol module) {
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto it = moduleStore_.find(module);
    return (it == moduleStore_.end() || !it->second) ? nullptr : it->second->facts;
}

void ModuleLoader::applyImportedFacts(CompileContext& ctx, ISymbol self) {
    PROFILE("ModuleLoader::applyImportedFacts");
    // The modules whose facts this compile may read: its callables' homes and its imports. Never
    // every module of the process, whose facts are out or not by timing.
    FlatSet<ISymbol> modules;
    for (const auto& [mod, iface] : ctx.importedInterfaces) modules.insert(mod);
    for (const auto& up : ctx.callables.allCallables())
        if (up && !up->module.empty()) modules.insert(up->module);
    modules.erase(self);

    // Their facts, by home and mangled name.
    struct ByName {
        FlatMap<ISymbol, uint16_t> bits;
        FlatMap<ISymbol, StackSummary> stack;
    };
    FlatMap<ISymbol, ByName> byHome;
    for (ISymbol mod : sortedByName(modules)) {
        if (const std::shared_ptr<const ModuleFacts> f = storeFacts(mod)) {
            for (const ModuleFacts::Bits& b : f->bits) byHome[b.home].bits.emplace(b.mangledName, b.bits);
            for (const ModuleFacts::Stack& s : f->stack) byHome[s.home].stack.emplace(s.mangledName, s.summary);
        } else if (const ModuleInterface* iface = ctx.importedInterface(mod)) {
            // Not compiled in this process: its interface was read from its image, facts and all.
            for (const ModuleInterface::FunctionSig& fn : iface->functions) {
                ByName& names = byHome[fn.sourceModule.empty() ? mod : fn.sourceModule];
                names.bits.emplace(fn.mangledName, static_cast<uint16_t>(fn.flags & FN_FACT_BITS));
                if (fn.stack.known) names.stack.emplace(fn.mangledName, fn.stack);
            }
        }
    }

    for (const auto& up : ctx.callables.allCallables()) {
        CallableInfo* ci = up.get();
        if (!ci || ci->module.empty() || ci->module == self) continue;
        auto it = byHome.find(ci->module);
        if (it == byHome.end()) continue;
        // Only a name an image lists: a specialization built here
        // under that module's name carries this compile's own inferred facts.
        auto b = it->second.bits.find(ci->mangledName);
        if (b == it->second.bits.end()) continue;
        auto s = it->second.stack.find(ci->mangledName);
        applyBackendFacts(*ci, b->second, s != it->second.stack.end() ? s->second : StackSummary{});
    }
}

bool ModuleLoader::storeHoldsPmod(ISymbol module, const std::filesystem::path& pmodPath) {
    PmodReadFile in(pmodPath);
    const int64_t size = in.size();
    if (size < 0) return false;
    std::vector<uint8_t> onDisk(static_cast<size_t>(size));
    if (size > 0 && !in.read(0, onDisk.data(), onDisk.size())) return false;
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto it = moduleStore_.find(module);
    return it != moduleStore_.end() && it->second && it->second->interfaceBytes &&
           *it->second->interfaceBytes == onDisk;
}

bool ModuleLoader::storeLifecycleNames(ISymbol module, LifecycleNames& out) {
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto it = moduleStore_.find(module);
    if (it == moduleStore_.end() || !it->second || !isPublished(*it->second)) return false;
    out = it->second->lifecycle;
    return true;
}

// Read a dependency's PUBLISHED interface bytes from its moduleStore_ entry (written at the dep's
// publish by storeModuleInterface). The readiness scheduler guarantees the dep is published before any
// consumer resolves it. Copies out under the lock; false if not published yet (no entry / empty bytes).
std::shared_ptr<const std::vector<uint8_t>> ModuleLoader::tryGetPublishedInterface(
        ISymbol qualifier, std::filesystem::path& outPath) {
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto it = moduleStore_.find(qualifier);
    if (it == moduleStore_.end() || !isPublished(*it->second)) return nullptr;
    outPath = it->second->pmodPath;
    return it->second->interfaceBytes;
}

// Read a published dependency's sourceHash + interfaceHash straight from its interface bytes in the
// shared store (thread-agnostic). For the dependency-record loop in populateModuleWriter: a cross-thread
// parallel compile can't see the thread_local getInterfaceHash of the thread that loaded
// the dep, but the published bytes -- and their header hashes -- live in the store. False if q isn't
// published (caller falls back to the legacy thread_local path).
bool ModuleLoader::getPublishedDepHashes(ISymbol qualifier, uint64_t& srcHash, uint64_t& ifaceHash,
                                         uint64_t& factsHash) {
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto it = moduleStore_.find(qualifier);
    if (it == moduleStore_.end() || !isPublished(*it->second)) return false;
    if (!ModuleReader::readHeaderHashes(*it->second->interfaceBytes, srcHash, ifaceHash, factsHash))
        return false;
    // Its image's facts once its tail has published them: a dependent compiled here consumes
    // them (applyImportedFacts), exactly as one loading the image does, and records that.
    if (it->second->facts) factsHash = it->second->facts->hash;
    return true;
}

const std::vector<uint8_t>* ModuleLoader::getOrLoadFullBytes(ISymbol qualifier, ISymbol modulePath,
                                                             CompileContext& ctx) {
    {
        std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
        auto it = moduleStore_.find(qualifier);
        if (it != moduleStore_.end() && !it->second->fullBytes.empty())
            return &it->second->fullBytes;
    }
    // Not in the store yet -- read the disk pmod OUTSIDE the store lock (the thread_local pmodByteCache
    // dedups the actual file read; open() copies the bytes into fileData()). Two racing threads both
    // read the same deterministic pmod; the first to re-take the lock wins, the other reuses its bytes.
    ModuleReader diskReader(ctx);
    if (!diskReader.open(modulePath.c_str())) return nullptr;
    requireSession("getOrLoadFullBytes");
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto& slot = moduleStore_[qualifier];
    if (!slot) slot = std::make_unique<PerModule>();
    if (slot->fullBytes.empty()) slot->fullBytes = diskReader.fileData();
    return &slot->fullBytes;
}

std::filesystem::file_time_type ModuleLoader::recompileEpoch() {
    static const std::filesystem::file_time_type epoch = [] {
        const std::string stamp = kRecompileSince.asStr();
        if (stamp.empty()) throw std::runtime_error("recompileEpoch: no recompile-since stamp");
        std::error_code ec;
        auto t = std::filesystem::last_write_time(stamp, ec);
        if (ec)
            throw std::runtime_error("recompile-since: cannot read stamp file '" + stamp + "': " + ec.message());
        return t;
    }();
    return epoch;
}

bool ModuleLoader::recordedDepsCurrent(const std::filesystem::path& pmod,
                                       const std::vector<ISymbol>& deps, std::string* why) {
    return recordedDepsCurrent(ModuleReader::readDependencyHashes(pmod), deps, why);
}

bool ModuleLoader::recordedDepsCurrent(const std::vector<ModuleDepHash>& recorded,
                                       const std::vector<ISymbol>& deps, std::string* why) {
    // The image's stored per-dep hashes -- recorded IN it at its build: each dep's interfaceHash,
    // and the factsHash of the dep's interface as it consumed it (0 = it carried no facts).
    FlatMap<ISymbol, ModuleDepHash> stored;
    for (const ModuleDepHash& dh : recorded) stored[dh.name] = dh;

    for (ISymbol dep : deps) {
        uint64_t curSrc = 0, curIface = 0, curFacts = 0;
        if (!getPublishedDepHashes(dep, curSrc, curIface, curFacts)) {
            if (why) *why = std::string("dep '") + dep.c_str() + "' not published";
            return false;   // dep somehow not published -> recompile to be safe
        }
        auto it = stored.find(dep);
        uint64_t storedIface = (it != stored.end()) ? it->second.interfaceHash : 0;   // absent -> recompile
        if (curIface != storedIface) {
            if (why) *why = std::string("dep '") + dep.c_str() + "' interface " + std::to_string(curIface)
                + " != recorded " + (it != stored.end() ? std::to_string(storedIface) : std::string("(none)"))
                + "; " + std::to_string(stored.size()) + " dep hashes recorded";
            return false;
        }
        // FACTS: invalidated only by facts it CONSUMED. A recorded 0 means it compiled against an
        // interface with no facts (the dep's front-end publish) and used none, so no later fact can
        // make it wrong -- the dep's refined facts only mean it is more conservative than it could be.
        // A recorded non-zero hash means it optimized on those facts, so any change re-stales it.
        uint64_t storedFacts = (it != stored.end()) ? it->second.factsHash : 0;
        if (storedFacts != 0 && storedFacts != curFacts) {
            if (why) *why = std::string("dep '") + dep.c_str() + "' facts " + std::to_string(curFacts)
                + " != consumed " + std::to_string(storedFacts);
            return false;
        }
    }
    // CODE THE IMAGE'S COMPTIME RAN: its output follows those bodies, which no interface hash
    // covers, so their SOURCE gates it -- an import's, or a module reached only through one (every
    // such module is in the import closure, so published by now).
    for (const ModuleDepHash& dh : recorded) {
        if (!dh.ranAtComptime) continue;
        uint64_t curSrc = 0, curIface = 0, curFacts = 0;
        if (!getPublishedDepHashes(dh.name, curSrc, curIface, curFacts)) {
            if (why) *why = std::string("module '") + dh.name.c_str() + "' (its code ran at comptime) not published";
            return false;
        }
        if (curSrc != dh.hash) {
            if (why) *why = std::string("module '") + dh.name.c_str() + "' ran at comptime and its source "
                + std::to_string(curSrc) + " != recorded " + std::to_string(dh.hash);
            return false;
        }
    }
    return true;
}

// How the settings the pmod at `path` was built under differ from this run's, given the hash its
// header holds; empty when they are the same.
static std::string otherSettings(const std::filesystem::path& path, uint64_t settingsHash) {
    const std::string current = currentBuildSettings();
    if (settingsHash == buildSettingsHash(current)) return {};
    std::vector<uint8_t> built;
    ModuleReader::readSection(path, SECTION_BUILD_SETTINGS, built);
    return "built for \"" + buildSettingsSummary(std::string(built.begin(), built.end())) +
           "\", this run builds for \"" + buildSettingsSummary(current) + "\"";
}

bool ModuleLoader::isPmodFresh(const std::filesystem::path& pmodPath,
                               const std::filesystem::path& sourcePath, std::string* why) {
    return isPmodFreshAgainst(pmodPath, sourcePath, nullptr, why);
}

bool ModuleLoader::isPmodFreshAgainst(const std::filesystem::path& pmodPath,
                                      const std::filesystem::path& sourcePath,
                                      const uint64_t* sourceHash, std::string* why) {
    auto stale = [why](std::string reason) {
        if (why) *why = std::move(reason);
        return false;
    };
    if (pmodPath.empty()) return stale("no pmod path");
    // The NON-throwing exists: a pmod another process is replacing can be delete-pending for a
    // moment, and every open of it, the attribute query included, answers access denied; the
    // throwing form would end a whole compile on it. A pmod that cannot be queried cannot be
    // loaded either, so it is stale, for a reason that says so.
    std::error_code existsEc;
    const bool pmodExists = std::filesystem::exists(pmodPath, existsEc);
    if (existsEc)
        return stale("pmod at " + pmodPath.string() + " cannot be queried (" + existsEc.message() +
                     "): another process is replacing it");
    if (!pmodExists) return stale("no pmod at " + pmodPath.string());
    // PHORM_FORCE_RECOMPILE and every ForcesRecompile flag (the verifiers): "output identical but the
    // pipeline must RUN when set" (flag_registry.h). Loading a pmod skips the pipeline, so a pmod built
    // before the pipeline ran under these flags was never checked, and a verifier whose verdict
    // depends on cache state is worse than none.
    //
    // A pmod this process wrote was built under the flags, so it counts. So does one newer than the
    // recompile-since stamp, written by an earlier process of the same sweep: each module is compiled
    // once per sweep rather than once per process. Without a stamp, NEWER THAN THIS PROCESS'S START
    // is not enough: a process running beside it, under none of the flags, can write one in that
    // window. A process that recorded a verifier
    // finding publishes nothing to disk (ModuleWriter::write), so reuse never hides one.
    //
    // NOT A STATIC LIBRARY'S. Its pmod is pinned -- recompiling it would drop the archive it
    // describes -- so the epoch could only refuse it, failing every program built against the
    // library under verify=1 or force-recompile. Its pipeline ran when it was
    // built, under that build's flags; the compiler-hash and source-hash checks below still
    // apply to it.
    if ((kForceRecompile || FlagRegistry::instance().anyForcesRecompile()) &&
        !ModuleReader::isStaticLibrary(pmodPath)) {
        if (kRecompileSince.asStr().empty()) {
            if (!ModuleWriter::publishedByThisProcess(pmodPath.string()))
                return stale("pmod was not written by this process (by an earlier one, or by "
                             "another process since it started)");
        } else {
            std::error_code ec;
            auto built = std::filesystem::last_write_time(pmodPath, ec);
            if (ec) return stale("cannot read mtime of " + pmodPath.string() + ": " + ec.message());
            if (built < recompileEpoch()) return stale("pmod predates the recompile epoch");
        }
    }
    // Compiler hash first: it captures the binary format AND the codegen fingerprint, so a match means
    // the pmod both loads and was built by this exact compiler -- which makes the format probe (that the
    // legacy staleReason runs only on a compiler-hash MISS) redundant here.
    uint64_t pmodCompilerHash = 0, pmodSettingsHash = 0, recorded = 0;
    ModuleReader::readFreshnessHashes(pmodPath, pmodCompilerHash, pmodSettingsHash, recorded);   // 0s: unreadable
    if (pmodCompilerHash != getCompilerHash())
        return stale("compiler hash " + std::to_string(pmodCompilerHash) + " of " + pmodPath.string() + " != "
                     + std::to_string(getCompilerHash()) + " of " + executablePath().string());
    // The settings next: the name tells override sets apart, not what the default target is on the
    // machine that wrote the pmod (build_settings.h).
    if (std::string other = otherSettings(pmodPath, pmodSettingsHash); !other.empty())
        return stale(std::move(other));
    // Source hash: the source has not changed since the pmod was written. Open in TEXT mode (no
    // std::ios::binary) to match compileModuleFrontEnd's read EXACTLY -- on Windows text mode strips \r,
    // so hashing binary bytes here would never match the stored (text-mode) hash and every pmod would
    // read stale. (Legacy staleReason opens text mode for the same reason.)
    uint64_t current = 0;
    if (sourceHash) {
        current = *sourceHash;
    } else {
        std::string srcStr;
        if (!readWholeFile(sourcePath, /*textMode=*/true, srcStr))
            return stale("no readable source at " + sourcePath.string());
        current = hashSource(srcStr.data(), srcStr.size());
    }
    if (current != recorded)
        return stale("source hash " + std::to_string(current) + " != recorded " + std::to_string(recorded));
    return true;
}

uint64_t ModuleLoader::sourceFileHash(const std::filesystem::path& sourcePath) {
    // TEXT mode (no std::ios::binary) to match compileModuleFrontEnd's read EXACTLY --
    // on Windows text mode strips \r, so hashing binary bytes would never match the
    // stored (text-mode) hash.
    std::string srcStr;
    if (!readWholeFile(sourcePath, /*textMode=*/true, srcStr)) return 0;
    return hashSource(srcStr.data(), srcStr.size());
}

// The image's functions a publish takes.
using ImageFunctionFilter = bool (*)(const ModuleReader::ImageFunction&);
static bool keepEveryFunction(const ModuleReader::ImageFunction&) { return true; }

// The two halves of publishing an image's functions, kept apart because a single create-and-fill
// loop races (see loadFreshModuleIntoStore): pre-create every entry, then fill them.
static void claimImageSpecs(ISymbol q, const ModuleReader::ImageIndex& index, ImageFunctionFilter keep) {
    for (const auto& fn : index.functions) {
        if (!keep(fn)) continue;
        ISymbol home = imageSpecHome(q, index, fn);
        if (home.empty()) continue;
        bool created = false;
        ModuleLoader::specClaimOrGet(home, mangledOfCallName(fn.name), created);
    }
}
static void fillImageSpecs(ISymbol q, const std::shared_ptr<const std::vector<uint8_t>>& image,
                           const ModuleReader::ImageIndex& index, ImageFunctionFilter keep) {
    for (const auto& fn : index.functions) {
        if (!keep(fn)) continue;
        ISymbol home = imageSpecHome(q, index, fn);
        if (!home.empty()) publishImageSpec(q, home, image, fn);
    }
}

static bool isChargingFunction(const ModuleReader::ImageFunction& fn) {
    return isChargingName(fn.name);
}

bool ModuleLoader::publishChargingImage(ISymbol module, const std::filesystem::path& pmod) {
    ModuleReader reader(scratchContext());
    if (!reader.open(pmod.string())) return false;
    auto image = std::make_shared<const std::vector<uint8_t>>(reader.fileData());
    ModuleReader::ImageIndex index;
    if (!reader.loadImageIndex(index)) return false;
    claimImageSpecs(module, index, isChargingFunction);
    fillImageSpecs(module, image, index, isChargingFunction);
    return true;
}

bool ModuleLoader::loadFreshModuleIntoStore(ISymbol q, const std::filesystem::path& pmodPath) {
    PMOD_LOG("loadFreshModuleIntoStore('" << q.c_str() << "') from " << pmodPath.string());
    // Per-phase time and heap activity, summed across loads (compile_timing::LoadPhase). Each lap
    // charges what happened since the previous one to the phase that just ended.
    // Marks this thread as inside a fresh load, so the store lock and the import split attribute
    // what happens below to loading rather than to a front end.
    compile_timing::FreshLoadScope inLoad;
    uint64_t phaseStart = compile_timing::now_ns();
    compile_timing::HeapCounters heapStart = compile_timing::threadHeapCounters();
    auto lap = [&phaseStart, &heapStart](compile_timing::LoadPhase p) {
        uint64_t now = compile_timing::now_ns();
        compile_timing::HeapCounters heap = compile_timing::threadHeapCounters();
        compile_timing::addLoadPhase(p, now - phaseStart, compile_timing::heapDelta(heapStart, heap));
        phaseStart = now;
        heapStart = heap;
    };

    // No Runtime, no dependency imports, no body decode: the image
    // is read for its IR index only, which needs no registry, and each consumer decodes the functions
    // it is served into its own.
    ModuleReader reader(scratchContext());
    bool opened = reader.open(pmodPath.string());
    lap(compile_timing::LoadPhase::Open);
    if (!opened) {
        if (kLazyIrDebug) fprintf(stderr, "[storelife] FRESHLOAD-FAIL '%s': open('%s') failed\n",
                                  q.c_str(), pmodPath.string().c_str());
        return false;
    }

    // (1) The image and its IR index. The image is published whole -- it is q's interface bytes, and
    // every spec entry below references it -- so one allocation serves both.
    auto image = std::make_shared<const std::vector<uint8_t>>(reader.fileData());
    ModuleReader::ImageIndex index;
    if (!reader.loadImageIndex(index)) {
        if (kLazyIrDebug) fprintf(stderr, "[storelife] FRESHLOAD-FAIL '%s': image index: %s\n",
                                  q.c_str(), reader.getError().c_str());
        return false;
    }
    lap(compile_timing::LoadPhase::Ir);

    // (2) Fill each function's spec entry with a reference into the image, keyed by its home (the
    // template module for a cross-module specialization) in the SHARED store, so any consumer thread
    // is served it exactly as a compiled module's function.
    //
    // TWO PHASES (mirrors the compile flood's ensureSpecEntry-then-maybePublishSpec split). Phase 1
    // pre-creates EVERY function's entry; phase 2 fills them. A single create-and-fill loop races: a
    // consumer that is served an early function and follows its body's CALL to a callee later in the
    // SAME loop (e.g. ast's `_rn_case_4` -> `array.Array@Array<int>*`) finds the callee ABSENT and falls
    // through to buildSpecLocally, which fails in a WARM consumer (no type-checked AST to rebuild
    // from). With the entry pre-created it finds it unfilled instead.
    claimImageSpecs(q, index, keepEveryFunction);
    lap(compile_timing::LoadPhase::SpecClaim);
    fillImageSpecs(q, image, index, keepEveryFunction);
    lap(compile_timing::LoadPhase::SpecPublish);

    // (3) Publish q's interface: the image (resolveConsumerInterface reads only its interface sections)
    // and its lifecycle names.
    storeModuleInterface(q,
                         LifecycleNames{mangledOfCallName(index.init), mangledOfCallName(index.thaw),
                                        mangledOfCallName(index.fini), mangledOfCallName(index.entry),
                                        mangledOfCallName(index.exit), mangledOfCallName(index.tlsDtor)},
                         pmodPath, image,
                         false,   // loaded: its lifecycle bodies are already in the store
                         std::make_shared<const std::vector<ModuleDepHash>>(reader.dependencyHashes()));
    lap(compile_timing::LoadPhase::PublishInterface);
    if (kLazyIrDebug) {
        fprintf(stderr, "[storelife] FRESHLOAD '%s' (from %s) fns=[", q.c_str(),
                pmodPath.filename().string().c_str());
        for (const auto& fn : index.functions) fprintf(stderr, "%s ", fn.name.c_str());
        fprintf(stderr, "]\n");
    }
    return true;
}

static thread_local int g_moduleCompileDepth = 0;   // per-thread: >0 while this thread is inside rt.compileToModule (managed by ModuleCompileScope)

void ModuleLoader::setOptLevel(int level) {
    if (level == optLevel_.load(std::memory_order_relaxed)) return;
    // Switching opt level invalidates the loaded module cache: each pmod file
    // is opt-level-specific (different filename prefix), so the cached
    // qualifier→path entries point at files for the old level. Drop them so
    // the next loadModule resolves against the new level's files. (The cache is
    // still thread_local -- per-thread TypeInfo* isolation -- but the LEVEL is
    // process-global; see optLevel_'s definition.)
    optLevel_.store(level, std::memory_order_relaxed);
    loadedModules().clear();
}
int ModuleLoader::getOptLevel() { return optLevel_.load(std::memory_order_relaxed); }

// A directory already on the list stays where it is. Every module a thread compiles adds its own
// directory, and each lookup visits the whole list, which is also the lookup caches' key: with
// repeats kept, each module's lookups cost more than the last's and no cached answer was found.
void ModuleLoader::addSearchPath(const std::filesystem::path& path) {
    if (std::find(searchPaths_.begin(), searchPaths_.end(), path) != searchPaths_.end()) return;
    searchPaths_.push_back(path);
}

size_t ModuleLoader::searchPathMark() {
    return searchPaths_.size();
}

void ModuleLoader::restoreSearchPaths(size_t mark) {
    if (mark > searchPaths_.size())
        throw std::logic_error("ModuleLoader::restoreSearchPaths: a mark past the paths there are");
    searchPaths_.resize(mark);
}

std::vector<std::filesystem::path> ModuleLoader::searchPaths() {
    return searchPaths_;
}

std::vector<std::filesystem::path> ModuleLoader::swapSearchPaths(std::vector<std::filesystem::path> paths) {
    searchPaths_.swap(paths);
    return paths;
}

std::filesystem::path ModuleLoader::resolveModuleDir(const std::string& dirSpec) {
    // An absolute spec as given, otherwise against each search path, then the
    // working directory. Same order the module lookup itself uses, so
    // `#module_dir "widgets"` finds the directory a plain `import` would have
    // found a module in.
    std::filesystem::path dir;
    if (dirSpec.empty()) return dir;
    std::error_code ec;
    std::filesystem::path spec(dirSpec);
    if (spec.is_absolute() && std::filesystem::is_directory(spec, ec)) {
        dir = spec;
    } else {
        for (const auto& base : searchPaths_) {
            std::filesystem::path cand = base / spec;
            if (std::filesystem::is_directory(cand, ec)) { dir = cand; break; }
        }
        if (dir.empty() && std::filesystem::is_directory(spec, ec)) dir = spec;
    }
    return dir;
}

std::vector<ISymbol> ModuleLoader::listModuleDir(const std::string& dirSpec) {
    std::vector<ISymbol> names;
    std::error_code ec;
    std::filesystem::path dir = resolveModuleDir(dirSpec);
    if (dir.empty()) return names;   // caller reports; this is not the diagnostic site

    // The directory has to be searchable, or the imports below name modules the
    // loader cannot find. Registering it here rather than at the call sites is
    // what keeps the scanner and the parser agreeing.
    addSearchPath(dir);

    for (std::filesystem::directory_iterator it(dir, ec), end; it != end && !ec; it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        const std::filesystem::path& p = it->path();
        if (p.extension() != ".phorm") continue;
        std::string stem = p.stem().string();
        if (stem.empty()) continue;
        names.push_back(ISymbol::intern(stem.c_str()));
    }
    // Sorted for DETERMINISTIC OUTPUT, not for correctness. Import ORDER is
    // not observable: modules register into a registry, a name exported by two
    // modules is reported as ambiguous rather than resolved by who imported
    // first, and the DAG is a dependency set. A different order compiles to the
    // same program.
    //
    // What it buys is that the dependency list, and anything generated over it
    // (a macro-built enum's variant order is its TAG NUMBERING), is the same on
    // a filesystem that enumerates in hash order as on one that does not.
    //
    // It is NOT protection against staleness: adding a module to the directory
    // changes this list, which changes the dependent's import set, which makes
    // its .pmod stale. Auto-recompile covers that.
    std::sort(names.begin(), names.end(), symbolNameLess);
    return names;
}

// Canonicalize a resolved module path to ONE stable form. The same .pmod can be
// reached via two routes -- relative to a dependent's source dir (absolute path
// built from the CWD, whose drive letter case is whatever Windows reports) and
// via a PHORM_MODULES_PATH search dir (whose case is whatever the user typed).
// Windows paths are case-insensitive, so those routes can name the same file yet
// differ (e.g. C:\...\dep.pmod vs c:\...\dep.pmod). The module identity is an
// interned (case-sensitive) path string, so without canonicalization the same
// dependency registers twice under one qualifier -> "already registered to a
// different module". weakly_canonical resolves the real on-disk form; the drive
// letter is then forced uppercase since the STL's drive-case handling is not
// guaranteed. The drive block is a no-op on POSIX (no "x:" prefix).
static std::filesystem::path canonModulePath(const std::filesystem::path& p) {
    std::error_code ec;
    std::filesystem::path c = std::filesystem::weakly_canonical(p, ec);
    if (ec || c.empty()) c = std::filesystem::absolute(p);
    std::string s = c.string();
    if (s.size() >= 2 && s[1] == ':') {
        s[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
        c = std::filesystem::path(s);
    }
    return c;
}

// Process-wide findModule cache. Resolution (weakly_canonical + a few exists stats, ~85us) is a pure
// function of (name, importer dir, opt level, search paths), so the key captures all of them and a hit
// is exact -- no invalidation. A universally-imported dep (string, array) is resolved once per distinct
// key instead of once per import edge in buildDag + once per importing module's parse. Only NON-EMPTY
// (found) results are cached: a not-found module's pmod may appear later in the same compile (a cold
// build writes it), so empties must stay recomputed. Thread-safe (buildDag on main, parser on workers).
static std::mutex g_findModuleMtx;
static std::unordered_map<std::string, std::filesystem::path> g_findModuleCache;
// findSource's answer is the same kind of pure function (name, importer dir, search paths; the opt
// level does not enter a source path), cached the same way and for the same reason: buildDag asks
// once per import edge, ~50us each. Found results only, as for findModule.
static std::unordered_map<std::string, std::filesystem::path> g_findSourceCache;

// The source each module name resolved to in this compile, and the directory the first lookup was made
// from: one name is one module. A name is looked up in that directory first (its importer's, or its own
// pmod's), so a copy of a module earlier on the search path and the original beside the modules that
// import it both resolve, and without this the compile builds two modules under one name. Cleared with
// the caches (ModuleLoader::clear).
struct ResolvedSource {
    std::filesystem::path source;
    std::filesystem::path from;
};
static std::unordered_map<std::string, ResolvedSource> g_resolvedSources;

// The hash of each module's source as this compile first read it: a source edited while the compile
// runs would otherwise be built twice, the dependency graph's text and a later build's (an actor's
// charging build reads it again at the link). Cleared with the caches.
static std::unordered_map<std::string, uint64_t> g_sourceReads;

// One compile's records emptied (under g_findModuleMtx).
static void startCompileLocked() {
    g_resolvedSources.clear();
    g_sourceReads.clear();
}

static std::string findModuleKey(ISymbol moduleName, const std::filesystem::path& relativeTo,
                                 int optLevel, const std::vector<std::filesystem::path>& searchPaths) {
    std::string k(moduleName.c_str());
    k += '\x1f'; k += relativeTo.parent_path().string();
    k += '\x1f'; k += std::to_string(optLevel);
    for (const auto& sp : searchPaths) { k += '\x1f'; k += sp.string(); }
    return k;
}

void ModuleLoader::clearFindModuleCache() {
    std::lock_guard<std::mutex> lk(g_findModuleMtx);
    g_findModuleCache.clear();
    g_findSourceCache.clear();
    startCompileLocked();
}

void ModuleLoader::startCompile() {
    std::lock_guard<std::mutex> lk(g_findModuleMtx);
    startCompileLocked();
}

static void refuseChangedSource(ISymbol moduleName, const std::filesystem::path& source) {
    throw std::runtime_error(std::string("module '") + moduleName.c_str() + "' changed while this compile was "
                             "running: " + source.string() + " differs from the text the compile read at its "
                             "start, and one compile builds one version of a module -- compile again");
}

// The first read is the module's text for the whole compile; a later read (a nested build's graph,
// an actor's charging build) that differs is refused.
void ModuleLoader::noteSourceRead(ISymbol moduleName, const std::filesystem::path& source, uint64_t hash) {
    std::lock_guard<std::mutex> lk(g_findModuleMtx);
    auto [it, fresh] = g_sourceReads.try_emplace(moduleName.c_str(), hash);
    if (!fresh && it->second != hash) refuseChangedSource(moduleName, source);
}

void ModuleLoader::requireSourceAsRead(ISymbol moduleName, const std::filesystem::path& source) {
    uint64_t read = 0;
    {
        std::lock_guard<std::mutex> lk(g_findModuleMtx);
        auto it = g_sourceReads.find(moduleName.c_str());
        if (it == g_sourceReads.end()) return;   // not read by this compile's graph: nothing to differ from
        read = it->second;
    }
    if (sourceFileHash(source) != read) refuseChangedSource(moduleName, source);
}

std::filesystem::path ModuleLoader::resolvedSource(ISymbol moduleName) {
    std::lock_guard<std::mutex> lk(g_findModuleMtx);
    auto it = g_resolvedSources.find(moduleName.c_str());
    return it == g_resolvedSources.end() ? std::filesystem::path{} : it->second.source;
}

// `source`, found for module `name` by a lookup relative to the file `relativeTo`, recorded as the
// name's source, or refused when the name already resolved to another (a path-style import names its
// file and is not checked). Called under g_findModuleMtx.
static void noteResolvedSource(ISymbol name, const std::filesystem::path& relativeTo, const std::filesystem::path& source) {
    const std::string n = name.c_str();
    if (n.find('/') != std::string::npos || n.find('\\') != std::string::npos) return;
    const std::filesystem::path from = relativeTo.parent_path();
    auto [it, fresh] = g_resolvedSources.try_emplace(n, ResolvedSource{source, from});
    if (fresh || it->second.source == source) return;
    throw std::runtime_error("module '" + n + "' resolves to two sources in one compile: " +
                             it->second.source.string() + " (looked up from " + it->second.from.string() +
                             ") and " + source.string() + " (looked up from " + from.string() +
                             "); a module is looked up beside its importer first, so a copy earlier on the "
                             "search path does not replace it there -- remove the copy or rename one");
}

std::filesystem::path ModuleLoader::findModule(ISymbol moduleName,
                                               const std::filesystem::path& relativeTo) {
    PROFILE("ModuleLoader::findModule");
    std::string key = findModuleKey(moduleName, relativeTo,
                                    optLevel_.load(std::memory_order_relaxed), searchPaths_);
    {
        std::lock_guard<std::mutex> lk(g_findModuleMtx);
        auto it = g_findModuleCache.find(key);
        if (it != g_findModuleCache.end()) return it->second;
    }
    std::filesystem::path result = findModuleUncached(moduleName, relativeTo);
    if (!result.empty()) {   // never cache not-found -- a cold build may write the pmod later this compile
        std::lock_guard<std::mutex> lk(g_findModuleMtx);
        g_findModuleCache.emplace(std::move(key), result);
    }
    return result;
}

// Is a pmod at `p`? An attribute query that FAILS means the name is there and cannot be
// queried now -- another process replacing it leaves it delete-pending for a moment, and every
// open answers access denied -- so it counts as present: skipping it would search on and could
// resolve the name to a different module, and isPmodFresh then finds it stale and recompiles.
// The throwing std::filesystem::exists would end the compile there instead.
static bool pmodPresent(const std::filesystem::path& p) {
    std::error_code ec;
    return std::filesystem::exists(p, ec) || static_cast<bool>(ec);
}

static bool sourcePresent(const std::filesystem::path& p) { return std::filesystem::exists(p); }

// Every distinct file `file` names where a module is looked up from `relativeTo`: beside it (its
// importer, or its own pmod), in the working directory, and in each search path, in that order.
static std::vector<std::filesystem::path> moduleCandidates(const std::filesystem::path& file,
                                                           const std::filesystem::path& relativeTo,
                                                           const std::vector<std::filesystem::path>& searchPaths,
                                                           bool (*present)(const std::filesystem::path&)) {
    std::vector<std::filesystem::path> places;
    if (!relativeTo.empty()) places.push_back(relativeTo.parent_path() / file);
    places.push_back(file);
    for (const auto& searchPath : searchPaths) places.push_back(searchPath / file);
    std::vector<std::filesystem::path> found;
    for (const auto& p : places) {
        if (!present(p)) continue;
        const std::filesystem::path c = canonModulePath(p);
        if (std::find(found.begin(), found.end(), c) == found.end()) found.push_back(c);
    }
    return found;
}

// The one candidate, none, or an error naming every one: one name is one module, so a name that
// names two files is ambiguous whatever has been compiled.
static std::filesystem::path theOnlyCandidate(ISymbol name, const char* what,
                                              const std::vector<std::filesystem::path>& found,
                                              const std::filesystem::path& relativeTo) {
    if (found.size() <= 1) return found.empty() ? std::filesystem::path{} : found.front();
    std::string list;
    for (const auto& f : found) list += "\n  " + f.string();
    // An importer named without a directory sits in the working directory, which is listed anyway.
    const std::string importerDir = relativeTo.parent_path().string();
    const std::string places = importerDir.empty() ? "the working directory and the module path"
                                                   : importerDir + ", the working directory and the module path";
    throw std::runtime_error(std::string("module '") + name.c_str() + "' is ambiguous: " + what +
                             " of that name in more than one place it is looked up (" + places +
                             "):" + list + "\nremove or rename all but one");
}

std::filesystem::path ModuleLoader::findModuleUncached(ISymbol moduleName,
                                                       const std::filesystem::path& relativeTo) {
    std::string nameStr(moduleName.c_str());

    // Check if it's a path (contains / or \) vs a simple module name
    bool isPath = nameStr.find('/') != std::string::npos ||
                  nameStr.find('\\') != std::string::npos;

    // Construct .pmod filename with config prefix (e.g., "debug.array.pmod")
    std::filesystem::path modulePath;
    if (isPath) {
        modulePath = nameStr;
        if (modulePath.extension() != ".pmod") {
            modulePath.replace_extension(".pmod");
        }
    } else {
        modulePath = getModuleFilename(nameStr, optLevel_);
    }

    if (isPath) {
        // Path-style import: resolve relative to source file or current dir
        if (!relativeTo.empty()) {
            auto resolved = relativeTo.parent_path() / modulePath;
            if (pmodPresent(resolved)) {
                return canonModulePath(resolved);
            }
        }
        // Try as-is (might be absolute or relative to cwd)
        if (pmodPresent(modulePath)) {
            return canonModulePath(modulePath);
        }
    } else {
        // A name resolves to its source, and its pmod is the one pmodPathFor names for the source
        // (beside it, or in the user cache for a read-only source; none yet: a cold compile builds
        // it there), so what is compiled never changes what a name means. Only a
        // module with no source anywhere, shipped as its pmod (a static library's), is found by its
        // pmod, by the same rule: exactly one.
        const std::filesystem::path source = findSource(moduleName, relativeTo);
        if (!source.empty()) {
            const std::filesystem::path pmod = pmodPathFor(source, nameStr, optLevel_);
            return pmodPresent(pmod) ? canonModulePath(pmod) : std::filesystem::path{};
        }
        const std::filesystem::path shipped =
            theOnlyCandidate(moduleName, "pmods",
                             moduleCandidates(modulePath, relativeTo, searchPaths_, pmodPresent), relativeTo);
        if (shipped.empty()) return shipped;
        // Nothing here can recompile it, and another target's code may not run on this machine.
        uint64_t compilerHash = 0, settingsHash = 0, sourceHash = 0;
        ModuleReader::readFreshnessHashes(shipped, compilerHash, settingsHash, sourceHash);
        if (const std::string other = otherSettings(shipped, settingsHash); !other.empty())
            throw std::runtime_error("module '" + nameStr + "' has no source to recompile, and " +
                                     shipped.string() + " was " + other);
        return shipped;
    }

    // No .pmod found. findModule only RESOLVES a name to an existing pmod path -- it does
    // NOT compile. A module with no
    // pmod is reported as not-found; the caller (collectDeps, which owns the compile flow
    // and its callables) compiles the cold module via compileColdModule.
    return {};  // Not found
}

// ---- Source-based import scanning ---------------------------------------------------------
namespace {

// Evaluate an import-preamble `#if` / `#elseif` condition (the source text strictly
// between the outer parens) through the SAME shared evaluator the parser and type
// checker use -- parse it into an AST, then run ComptimeCondEval. The scan runs over
// throwaway EMPTY semantic registries, so type comparisons and comptime intrinsics
// don't resolve here; but the define-driven gates that actually select imports
// (PLATFORM == "Windows", #defined(FEATURE), a bare feature name) resolve against the
// process-global ComptimeDefineRegistry, so import discovery matches how the real
// compile will evaluate the very same directive. A condition the evaluator can't
// resolve is treated as not-taken (conservative -- its gated imports simply aren't
// discovered here).
bool evalScanCond(const std::string& condSrc, CompileContext& scanCtx) {
    if (condSrc.empty()) return false;
    DiagnosticEngine tmpDiag;                    // throwaway: scan-time errors aren't user diagnostics
    Parser p(condSrc, scanCtx, tmpDiag);
    auto ast = p.parseExpression(0);
    if (!ast) return false;
    return ComptimeCondEval(scanCtx.callables, tmpDiag, p.visibleFn()).evalCondition(*ast, ComptimeBindings{}) == 1;
}

}  // namespace

std::vector<ISymbol> ModuleLoader::scanSourceImports(const std::filesystem::path& sourcePath) {
    PROFILE("ModuleLoader::scanSourceImports");
    std::string src;
    if (!readWholeFile(sourcePath, /*textMode=*/false, src)) return {};
    return scanSourceImportsFromString(src);
}

std::vector<ISymbol> ModuleLoader::scanSourceImportsFromString(const std::string& src) {
    PROFILE("ModuleLoader::scanSourceImportsFromString");
    // Throwaway EMPTY registries: an import preamble has no user-defined operators or literal
    // sigils (the only things the lexer consults a registry for -- findLiteral returns null on
    // an empty one). Built-in operators (== || && ::) come from the lexer's own table. So the
    // scan stays purely syntactic -- no coupling to the importer's semantic registry.
    static thread_local CompileContext scanCtx;   // throwaway EMPTY registries + segments
    Lexer lexer(src, scanCtx, /*sourceId=*/-1);

    std::vector<ISymbol> imports;
    // One entry per open #if: {active = this branch's decls compile, taken = some branch of
    // the chain already won (so later #elseif/#else stay inactive even if their cond is true)}.
    struct IfLevel { bool active; bool taken; };
    std::vector<IfLevel> activeStack;
    auto active = [&]() { for (auto& a : activeStack) if (!a.active) return false; return true; };

    Token tok = lexer.nextToken();
    auto adv = [&]() { tok = lexer.nextToken(); };
    // Capture the source text strictly between the outer parens of a #if / #elseif
    // condition, using the lexer's byte cursor (`currentPosition()` is the offset just
    // past the most-recently lexed token). `tok` must be the opening '(' on entry; on
    // return `tok` is the token after the matching ')'. The substring is fed to a real
    // parser + the shared evaluator (evalScanCond) so the scan sees the same grammar as
    // the compile proper (defines, #defined, string compares, && / ||).
    auto captureCondSource = [&]() -> std::string {
        if (tok.type != Token::Type::LPAREN) return {};
        size_t innerStart = lexer.currentPosition();   // byte just past '('
        adv();                                          // consume '('
        int depth = 1;
        size_t innerEnd = innerStart;
        while (tok.type != Token::Type::END_OF_FILE) {
            if (tok.type == Token::Type::LPAREN) { ++depth; }
            else if (tok.type == Token::Type::RPAREN) {
                if (--depth == 0) { innerEnd = lexer.currentPosition() - 1; adv(); break; }
            }
            adv();
        }
        if (innerEnd <= innerStart) return {};
        return src.substr(innerStart, innerEnd - innerStart);
    };

    while (tok.type != Token::Type::END_OF_FILE) {
        if (tok.type == Token::Type::SEMICOLON) { adv(); continue; }

        if (tok.type == Token::Type::DIRECTIVE) {
            ISymbol d = tok.lexeme; adv();
            if (d == ISYM("if")) {
                bool c = evalScanCond(captureCondSource(), scanCtx);
                activeStack.push_back({c, c});
            } else if (d == ISYM("elseif")) {
                bool c = evalScanCond(captureCondSource(), scanCtx);
                if (!activeStack.empty()) {
                    IfLevel& lvl = activeStack.back();
                    lvl.active = !lvl.taken && c;
                    lvl.taken  = lvl.taken || c;
                }
            } else if (d == ISYM("else")) {
                if (!activeStack.empty()) {
                    IfLevel& lvl = activeStack.back();
                    lvl.active = !lvl.taken;
                    lvl.taken  = true;
                }
            } else if (d == ISYM("endif")) {
                if (!activeStack.empty()) activeStack.pop_back();
            } else if (d == ISYM("module_dir")) {
                // Every .phorm in the directory becomes a dependency, exactly as
                // if the file had listed them: the DAG learns them WITHOUT
                // running any user code,
                // so a plugin directory costs the scheduler nothing that a
                // hand-written import list would not have cost.
                //
                // Honors the #if gating like a plain import does -- a
                // platform-gated plugin directory is a reasonable thing to want.
                if (tok.type == Token::Type::STRING_LITERAL) {
                    std::string spec(tok.lexeme.c_str());
                    adv();
                    if (active()) {
                        for (ISymbol m : listModuleDir(spec)) imports.push_back(m);
                    }
                }
                while (tok.type != Token::Type::SEMICOLON &&
                       tok.type != Token::Type::END_OF_FILE) adv();
            }
            continue;
        }

        if (tok.type == Token::Type::KEYWORD && tok.lexeme == sym::KW_IMPORT) {
            adv();  // module-name token
            if (active() && (tok.type == Token::Type::IDENTIFIER || tok.type == Token::Type::STRING_LITERAL))
                imports.push_back(tok.lexeme);
            while (tok.type != Token::Type::SEMICOLON && tok.type != Token::Type::END_OF_FILE) adv();
            continue;
        }

        // Any other token: inside an inactive #if region it's a gated body we skip; otherwise
        // the import preamble is over (imports must be at the top).
        if (!active()) { adv(); continue; }
        break;
    }
    return imports;
}

bool ModuleLoader::importResolves(ISymbol moduleName, const std::filesystem::path& relativeTo) {
    // The source first: a found source is cached, a pmod not built yet is looked for every time.
    return !findSource(moduleName, relativeTo).empty() || !findModule(moduleName, relativeTo).empty();
}

static Flag kModuleCacheDir{"module-cache-dir", FlagTier::Stable, CacheImpact::RuntimeOnly, "",
    "where compiled modules are cached when their source's directory cannot be written (default: %LOCALAPPDATA%\\phorm\\cache, $XDG_CACHE_HOME/phorm or ~/.cache/phorm)"};

// Can a file be created in `dir`? Probed once per directory per process, by creating and
// removing a file: a directory's permission bits do not say it on Windows, and a read-only
// installation is the case this answers.
static bool directoryWritable(const std::filesystem::path& dir) {
    static std::mutex mu;
    static std::unordered_map<std::string, bool> known;
    const std::string key = dir.string();
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = known.find(key);
        if (it != known.end()) return it->second;
    }
    const std::string unique = std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) + "-" +
                               std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path probe = dir / (".phorm-write-probe-" + unique);
    bool writable = false;
    {
        std::ofstream out(probe, std::ios::binary);
        writable = static_cast<bool>(out);
    }
    if (writable) {
        std::error_code ec;
        std::filesystem::remove(probe, ec);
    }
    std::lock_guard<std::mutex> lk(mu);
    known[key] = writable;
    return writable;
}

// The per-user module cache: module-cache-dir, or the platform's per-user cache directory.
static std::filesystem::path userModuleCacheRoot() {
    const std::string set = kModuleCacheDir.asStr();
    if (!set.empty()) return std::filesystem::path(set);
#ifdef _WIN32
    if (const wchar_t* v = _wgetenv(L"LOCALAPPDATA"); v && *v) return std::filesystem::path(v) / "phorm" / "cache";
#else
    if (const char* v = std::getenv("XDG_CACHE_HOME"); v && *v) return std::filesystem::path(v) / "phorm";
    if (const char* v = std::getenv("HOME"); v && *v) return std::filesystem::path(v) / ".cache" / "phorm";
#endif
    throw std::runtime_error("module cache: no per-user directory to cache modules from a read-only "
                             "location in; set module-cache-dir (PHORM_MODULE_CACHE_DIR)");
}

std::filesystem::path ModuleLoader::pmodPathFor(const std::filesystem::path& source, const std::string& moduleName,
                                                int optLevel) {
    const std::filesystem::path dir = source.parent_path();
    const std::string file = getModuleFilename(moduleName, optLevel);
    if (directoryWritable(dir)) return dir / file;
    std::error_code ec;
    const std::string where = std::filesystem::weakly_canonical(dir, ec).generic_string();
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(fnv1a64(where.data(), where.size())));
    const std::filesystem::path cacheDir = userModuleCacheRoot() / hex;
    std::filesystem::create_directories(cacheDir, ec);
    if (ec) throw std::runtime_error("module cache: cannot create " + cacheDir.string() + ": " + ec.message());
    return cacheDir / file;
}

std::filesystem::path ModuleLoader::findSource(ISymbol moduleName,
                                               const std::filesystem::path& relativeTo) {
    std::string key = findModuleKey(moduleName, relativeTo, /*optLevel=*/0, searchPaths_);
    {
        // A cached answer is recorded too: the records are one compile's, the cache the process's.
        std::lock_guard<std::mutex> lk(g_findModuleMtx);
        auto it = g_findSourceCache.find(key);
        if (it != g_findSourceCache.end()) {
            noteResolvedSource(moduleName, relativeTo, it->second);
            return it->second;
        }
    }
    std::filesystem::path result = findSourceUncached(moduleName, relativeTo);
    if (!result.empty()) {
        std::lock_guard<std::mutex> lk(g_findModuleMtx);
        noteResolvedSource(moduleName, relativeTo, result);
        g_findSourceCache.emplace(std::move(key), result);
    }
    return result;
}

std::filesystem::path ModuleLoader::findSourceUncached(ISymbol moduleName,
                                                       const std::filesystem::path& relativeTo) {
    std::string nameStr(moduleName.c_str());
    std::filesystem::path sourcePath(nameStr);

    bool isPath = nameStr.find('/') != std::string::npos ||
                  nameStr.find('\\') != std::string::npos;

    if (sourcePath.extension() != ".phorm") {
        sourcePath.replace_extension(".phorm");
    }

    if (isPath) {
        if (!relativeTo.empty()) {
            auto resolved = relativeTo.parent_path() / sourcePath;
            if (std::filesystem::exists(resolved)) {
                return canonModulePath(resolved);
            }
        }
        if (std::filesystem::exists(sourcePath)) {
            return canonModulePath(sourcePath);
        }
    } else {
        return theOnlyCandidate(moduleName, "sources",
                                moduleCandidates(sourcePath, relativeTo, searchPaths_, sourcePresent), relativeTo);
    }

    return {};
}

// A diagnostic in a body decoded from a .pmod names its module
// (SourceLocation::moduleSourceId); the printer resolves that to the source here.
static const bool g_moduleSourceResolverInstalled = [] {
    DiagnosticEngine::setModuleSourceResolver(
        [](ISymbol module) { return ModuleLoader::findSource(module, {}).string(); });
    return true;
}();

bool ModuleLoader::hasQualifier(ISymbol qualifier) {
    // A module is a known qualifier once it's published into the store. The readiness scheduler
    // guarantees a dep is published before a consumer parses references to it.
    std::lock_guard<compile_timing::TimedMutex> lk(moduleStoreMutex_);
    auto it = moduleStore_.find(qualifier);
    return it != moduleStore_.end() && it->second && isPublished(*it->second);
}

// ---------------------------------------------------------------------------
// loadModule — load a single module (no recompilation, no recursive deps)
//
// Called by ensureGlobalData to load additional data from an already-resolved
// module. The parallel-compile driver resolves the DAG leaves-first (readiness
// scheduler), so a module's deps are fresh and ordered before any consumer reaches here.
// ---------------------------------------------------------------------------
// TEMP probe (import cost localization): total time inside a real loadModule
// call, split into deserialize (open + loadInterface) vs generic-alias
// specialization vs other registration. Gated on IMPORT_SPLIT (non-PHORM
// getenv). Reports once at process exit.
#include <chrono>
#include <cstdlib>
#include <iostream>
static uint64_t g_lmTotalNs   = 0;   // whole real-load body (RAII)
static uint64_t g_lmOpenNs    = 0;   // reader.open / openView
static uint64_t g_lmIfaceNs   = 0;   // reader.loadInterface (byte-parse)
static uint64_t g_lmMoveNs    = 0;   // move interface into entry
static uint64_t g_lmOpsNs     = 0;   // operators + literal sigils
static uint64_t g_lmSuffixNs  = 0;   // type suffixes
static uint64_t g_lmGenNs     = 0;   // generic type aliases (specializeGenericType)
static uint64_t g_lmTraitNs   = 0;   // traits + trait assocs
static uint64_t g_lmIRNs      = 0;   // reader.loadIR (all)
static uint64_t g_lmIRModNs   = 0;   // reader.loadIR during a module compile (depth>0)
static uint64_t g_lmVerifyNs  = 0;   // import-time PHORM_VERIFY
static int      g_lmCount     = 0;
namespace {
struct LmSplitReporter {
    ~LmSplitReporter() {
        if (std::getenv("IMPORT_SPLIT")) {
            auto us = [](uint64_t ns){ return ns / 1000; };
            uint64_t tracked = g_lmOpenNs + g_lmIfaceNs + g_lmMoveNs + g_lmOpsNs +
                               g_lmSuffixNs + g_lmGenNs + g_lmTraitNs + g_lmIRNs + g_lmVerifyNs;
            std::cerr << "[loadModule-split] realLoads=" << g_lmCount
                      << "  total="       << us(g_lmTotalNs)  << " us\n"
                      << "    open="       << us(g_lmOpenNs)   << "  loadInterface=" << us(g_lmIfaceNs)
                      << "  moveIface="   << us(g_lmMoveNs)   << "\n"
                      << "    operators=" << us(g_lmOpsNs)    << "  typeSuffix="    << us(g_lmSuffixNs)
                      << "  genericSpec=" << us(g_lmGenNs)    << "  traits="        << us(g_lmTraitNs) << "\n"
                      << "    loadIR="    << us(g_lmIRNs)     << "  verify="        << us(g_lmVerifyNs)
                      << "  untracked="   << us(g_lmTotalNs - tracked) << "\n"
                      << "    loadIR[moduleCompile]=" << us(g_lmIRModNs)
                      << "  loadIR[finalProgram]="    << us(g_lmIRNs - g_lmIRModNs) << "\n";
        }
    }
};
LmSplitReporter g_lmSplitReporter;
struct LmScopeTimer {
    uint64_t& acc; std::chrono::steady_clock::time_point t0;
    explicit LmScopeTimer(uint64_t& a) : acc(a), t0(std::chrono::steady_clock::now()) {}
    ~LmScopeTimer() { acc += std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - t0).count(); }
};
}

ModuleLoader::LoadResult ModuleLoader::loadModule(ISymbol qualifier,
                              ISymbol modulePath,
                              CompileContext& ctx,
                              ModuleLoadFlags flags) {
    PROFILE("ModuleLoader::loadModule");
    CallableRegistry& callables = ctx.callables;  // registry-op alias; the pmod ModuleReader takes ctx
    PMOD_LOG("=== loadModule: qualifier='" << qualifier.c_str()
             << "' path='" << modulePath.c_str()
             << "' flags=" << static_cast<int>(flags) << " ===");
    if (flags == ModuleLoadFlags::None) {
        return LoadResult::AlreadyLoaded;
    }

    // Check if qualifier is already registered. Fast-path for cached deps
    // (most calls hit this).
    ModuleMap& loaded = loadedModules();
    ModuleMap::iterator it;
    {
        PROFILE("ModuleLoader::loadModule::lookupCheck");
        it = loaded.find(qualifier);
    }
    if (it != loaded.end()) {
        // Qualifier exists - verify it's the same module
        if (it->second.modulePath != modulePath) {
            throw std::runtime_error(
                std::string("Module qualifier '") + qualifier.c_str() +
                "' is already registered to '" + it->second.modulePath.c_str() +
                "', now requested for '" + modulePath.c_str() + "'");
        }

        // Same module - check what's already loaded
        LoadedModule& entry = it->second;
        ModuleLoadFlags needed = flags & ~entry.loadedFlags;
        PMOD_LOG("loadModule: '" << qualifier.c_str() << "' already registered, loadedFlags="
                 << static_cast<int>(entry.loadedFlags) << " needed=" << static_cast<int>(needed)
                 << " callables=" << (void*)&callables);
        if (needed == ModuleLoadFlags::None) {
            PMOD_LOG("loadModule: '" << qualifier.c_str() << "' already fully loaded, skipping");
            return LoadResult::AlreadyLoaded;
        }
    } else {
        auto [newIt, inserted] = loaded.emplace(qualifier, LoadedModule{});
        newIt->second.modulePath = modulePath;
        it = newIt;
    }

    LoadedModule& entry = it->second;
    ModuleLoadFlags needed = flags & ~entry.loadedFlags;

    bool needInterface = hasFlag(needed, ModuleLoadFlags::Interface);
    bool needIR = hasFlag(needed, ModuleLoadFlags::IR);
    LmScopeTimer _lmTot(g_lmTotalNs); ++g_lmCount;   // TEMP: whole real-load body

    // Read pmod and load requested sections
    PMOD_LOG("loadModule: '" << qualifier.c_str() << "' creating ModuleReader");
    bool opened = false;
    // Holds the published interface bytes an interface-only open views. Function-scoped so the
    // bytes outlive the reader's loadInterface() below, which runs after the open block.
    std::shared_ptr<const std::vector<uint8_t>> published;
    ModuleReader reader = [&]{ PROFILE("ModuleLoader::loadModule::readerCtor");
        return ModuleReader(ctx);
    }();
    {
        PROFILE("ModuleLoader::loadModule::openPmod");
        LmScopeTimer _lmOpen(g_lmOpenNs);   // TEMP
        // A GlobalData load, like IR, reads the backend (RODATA/DATA/BSS) sections, so
        // both need the FULL pmod; a pure-interface load can be served interface-only.
        bool needFull = needIR || hasFlag(needed, ModuleLoadFlags::GlobalData);
        if (needFull) {
            // IR / global-data need the FULL pmod (interface + backend sections). Serve it from the
            // module's PerModule store entry (fullBytes), loaded from disk once cross-thread if absent
            // -- the readiness scheduler guarantees the dep is serialized before its full bytes are
            // needed. openView binds a view over those stable store-owned bytes (no per-thread copy).
            const std::vector<uint8_t>* full = getOrLoadFullBytes(qualifier, modulePath, ctx);
            if (full) opened = reader.openView(full->data(), full->size());
        } else {
            // Interface-only need (early-interface pipelining): view the dep's PUBLISHED interface
            // bytes -- available before its full bytes exist -- viewed in place, kept alive by
            // `published` until the reader is done with them below. pmodPath-match guards a stale /
            // cross-opt-level store entry; interface bytes are a pure function of source. If not
            // published (a module built in a prior run), fall back to the full pmod from the store/disk.
            std::filesystem::path publishedPath;
            published = tryGetPublishedInterface(qualifier, publishedPath);
            if (published && publishedPath.string() == std::string(modulePath.c_str())) {
                opened = reader.openView(published->data(), published->size());
            } else {
                const std::vector<uint8_t>* full = getOrLoadFullBytes(qualifier, modulePath, ctx);
                if (full) opened = reader.openView(full->data(), full->size());
            }
        }
    }
    if (!opened) {
        throw std::runtime_error(std::string("Failed to open module: ") + modulePath.c_str());
    }

    if (needInterface && !hasFlag(entry.loadedFlags, ModuleLoadFlags::Interface)) {
        auto _liT0 = std::chrono::steady_clock::now();
        auto iface = reader.loadInterface();
        g_lmIfaceNs += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - _liT0).count();   // TEMP
        if (!iface) {
            throw std::runtime_error(std::string("Failed to load interface: ") + modulePath.c_str());
        }
        {
            PROFILE("ModuleLoader::loadModule::moveInterface");
            LmScopeTimer _lmMove(g_lmMoveNs);   // TEMP
            entry.interface = std::move(*iface);
        }

        PROFILE("ModuleLoader::registerInterface");
        applyInterfaceRegistrations(entry.interface, callables, qualifier);
        entry.loadedFlags = entry.loadedFlags | ModuleLoadFlags::Interface;
    }

    if (needIR && !hasFlag(entry.loadedFlags, ModuleLoadFlags::IR)) {
        auto _irT0 = std::chrono::steady_clock::now();   // TEMP
        entry.ir = reader.loadIR();
        auto _irD = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - _irT0).count();   // TEMP
        g_lmIRNs += _irD; if (g_moduleCompileDepth > 0) g_lmIRModNs += _irD;   // TEMP
        if (!entry.ir) {
            throw std::runtime_error(std::string("Failed to load IR: ") + modulePath.c_str());
        }
        entry.loadedFlags = entry.loadedFlags | ModuleLoadFlags::IR;

        // Import-time verification. A .pmod stores the FINAL post-cc_lowering
        // IR, so the pipeline's final-IR soundness checks apply directly to a
        // deserialized function. Without this, a miscompile in cached
        // std/library module code is invisible to PHORM_VERIFY until that
        // module is recompiled from source. Gated on phorm_verify::enabled()
        // so it costs nothing in normal runs.
        if (phorm_verify::enabled() && entry.ir) {
            auto _vT0 = std::chrono::steady_clock::now();   // TEMP
            for (auto& fn : entry.ir->functions) {
                if (!fn) continue;
                auto cfg = CFG::build(*fn);
                if (!cfg || !cfg->entry) continue;
                // CFG::build restores edges (the reader serializes
                // successors/predecessors) but does NOT set the `reachable`
                // flag — the pipeline normally derives it via a separate
                // analysis. The final-IR checks skip unreachable blocks, so
                // without this every block is skipped. Flood from the entry.
                std::vector<CFGBlock*> work{cfg->entry};
                cfg->entry->reachable = true;
                while (!work.empty()) {
                    CFGBlock* b = work.back();
                    work.pop_back();
                    for (CFGBlock* s : b->successors)
                        if (s && !s->reachable) { s->reachable = true; work.push_back(s); }
                }
                // Match the pipeline's allocator selection (SSA forced at -O1+):
                // the final-IR checks are SSA-shaped, so a legacy-compiled pmod
                // skips them (its legacy arm was verified when it was built).
                phorm_verify::checkFinalIr(*cfg, ssaRegallocAtOptLevel(getOptLevel()));
            }
            g_lmVerifyNs += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - _vT0).count();   // TEMP
        }
    }

    if (hasFlag(needed, ModuleLoadFlags::GlobalData) &&
        !hasFlag(entry.loadedFlags, ModuleLoadFlags::GlobalData)) {
        entry.globalData = reader.loadGlobalData();
        if (entry.globalData) {
            entry.loadedFlags = entry.loadedFlags | ModuleLoadFlags::GlobalData;
        }
    }

    return LoadResult::Loaded;
}

void ModuleLoader::applyInterfaceRegistrations(ModuleInterface& iface,
                                               CallableRegistry& callables,
                                               ISymbol qualifier) {
    PROFILE("Import::registerIface");
    PMOD_LOG("applyInterfaceRegistrations '" << qualifier.c_str() << "': "
             << iface.operatorSyntax.size() << " ops, " << iface.literalSigils.size()
             << " sigils, " << iface.typeSuffixes.size() << " suffixes, "
             << iface.genericTypeAliases.size() << " aliases, " << iface.traits.size() << " traits");
    // Identity preserved from .pmod so re-registration via transitive
    // imports dedups silently; real conflicts surface as Conflict — but
    // the loader can't issue a user-facing diagnostic at this stage
    // (no DiagnosticEngine), so it relies on the type-checker's
    // applyImportedInterface (type_checker.cpp) to re-register and
    // emit the diagnostic there.
    auto _opsT0 = std::chrono::steady_clock::now();   // TEMP: operators + sigils
    for (const auto& opsyn : iface.operatorSyntax) {
        callables.registerDynamicOperator(
            opsyn.lexeme, opsyn.fixity, opsyn.precedence, opsyn.assoc,
            opsyn.sourceModule, opsyn.declSequenceIndex);
    }

    // Register imported sigil literals (#literal directives). Mirrors
    // the operator loop above; per-decl identity dedups transitive
    // re-imports silently and surfaces real conflicts to the type
    // checker via applyImportedInterface.
    for (const auto& sigil : iface.literalSigils) {
        callables.registerLiteral(
            sigil.prefix, sigil.open, sigil.close, sigil.handlerName,
            sigil.sourceModule, sigil.declSequenceIndex);
    }

    for (const RegistryHook& hook : iface.registryHooks) callables.registerHook(hook);
    g_lmOpsNs += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - _opsT0).count();   // TEMP

    // Register imported #typesuffix patterns at
    // LOAD time -- the importer is parsed after this, and parseType must
    // see the suffix to resolve e.g. `int!`.
    auto _sfxT0 = std::chrono::steady_clock::now();   // TEMP
    for (const auto& ts : iface.typeSuffixes) {
        if (!ts.rhsType) continue;
        callables.types().registerTypeSuffix(
            ts.binderName, { ts.suffixToken }, ts.rhsType, ts.sourceModule);
    }
    g_lmSuffixNs += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - _sfxT0).count();   // TEMP
    auto _genT0 = std::chrono::steady_clock::now();   // TEMP

    for (const auto& alias : iface.genericTypeAliases) {
        if (alias.typeParams.empty()) {
            // 0-param alias `using X = Type;`: registered as a DIRECT alias so it resolves bare
            // at the use site (no `<>`). The target was rebuilt by structure from the module's
            // type table, which a target with no registered name (a function pointer such as
            // `function_ptr() -> string`) needs.
            if (!alias.target) {
                throw std::runtime_error(std::string("module '") + qualifier.c_str()
                                         + "': type alias '" + alias.name.c_str()
                                         + "' names a type that could not be rebuilt on import");
            }
            callables.types().registerTypeAlias(alias.name, qualifier, alias.target);
        } else {
            callables.types().registerGenericTypeAlias(alias, qualifier);
        }
    }
    g_lmGenNs += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - _genT0).count();   // TEMP

    auto _trT0 = std::chrono::steady_clock::now();   // TEMP: traits + traitAssocs
    for (const auto& traitName : iface.traits) {
        callables.types().registerTrait(traitName);
    }
    for (const TraitRequirements& declared : iface.traitRequirements) callables.registerTraitRequirements(declared);

    for (const auto& assoc : iface.traitAssocs) {
        uint64_t bit = callables.types().traitBit(assoc.traitName);
        if (bit == 0) continue;
        // Applying a trait is a silent no-op when the target is not found (an
        // unknown type, or a template not yet registered), so log what was
        // applied and whether it landed -- a mark that quietly does nothing on
        // the pmod path looks exactly like a mark that was never written.
        if (kPmodDebug) {
            fprintf(stderr, "[TRAITAPPLY] %s='%s' trait='%s' module='%s'",
                    assoc.isGeneric ? "template" : "type",
                    assoc.typeName.c_str(), assoc.traitName.c_str(), qualifier.c_str());
        }
        if (assoc.isGeneric) {
            // `#addTrait<T> Array<T> "X"` in the producing module. Mark the
            // template so specializations THIS consumer mints inherit it too --
            // the producer's own specializations are not the interesting set,
            // and most of a template's specializations only ever exist in
            // consumers.
            bool applied = callables.types().addGenericTemplateTraits(assoc.typeName, assoc.typeModule, bit);
            if (kPmodDebug) fprintf(stderr, " applied=%d\n", (int)applied);
            continue;
        }
        auto type = callables.types().get(assoc.typeName, assoc.typeModule);
        if (type) {
            callables.types().addTypeFlags(type, bit);
        }
        if (kPmodDebug) fprintf(stderr, " applied=%d\n", (int)(type != nullptr));
    }

    g_lmTraitNs += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - _trT0).count();   // TEMP
}

void ModuleLoader::applyImportedFunctionRegistrations(const ModuleInterface& iface,
                                                      CallableRegistry& callables,
                                                      ISymbol qualifier) {
    PROFILE("Import::registerFns");
    // Register imported functions with UNQUALIFIED name + module key. Symbol registration only;
    // the checker (registerImportedSymbols) re-finds each callable via callables.get to do the
    // spec-cache priming, qualified-name scoping, and ambiguity tracking.
    for (const auto& func : iface.functions) {
        // A generic specialization registers under the generic's source module so
        // the impl key matches the template's module.
        CallableInfo* callable = registerImportedCallable(callables, func, qualifier);
        if (callable) callable->homeExport = true;
        if (callable && (func.flags & FN_PRIVATE)) callable->privateToModule = true;

        // Detect imported constructor/destructor and populate `TypeInfo`
        // ctor/dtor caches + HAS_*  flags.
        if (callable) {
            const auto& csig = callable->signature;
            if (auto ctorStructType = CallableRegistry::classifyAsCtor(func.name, csig)) {
                PMOD_LOG("Import constructor: structType="
                         << ctorStructType->name.c_str()
                         << " mangledName='" << callable->mangledName.c_str() << "'");
                callables.populateCtorCachesNewForm(ctorStructType, callable, csig);
            } else if (func.name == sym::KW_DESTRUCTOR
                       && csig.size() >= 2 && csig[1] && csig[1]->isPointer() && csig[1]->base) {
                auto structType = csig[1]->base;
                PMOD_LOG("Import destructor: structType=" << structType->name.c_str()
                         << " mangledName='" << callable->mangledName.c_str() << "'");
                if (kDropDebug) {
                    fprintf(stderr, "SET destructor_ (import): type='%s' callable='%s' funcId=%u callable=%p\n",
                            structType->name.c_str(),
                            callable->mangledName.c_str(),
                            callable->funcId, (const void*)callable);
                }
                callables.populateDtorCaches(structType, callable);
            }
        }
    }

    // Set lifecycle pointers for internal functions (generic specializations).
    // Each entry is filed under its RECORDED mangled name, never one rebuilt from its name and
    // signature: that loses a specialization's type arguments, so `Handle<A>()` and
    // `Handle<B>()` (`Handle$A@void`, `Handle$B@void`) both became `Handle@void`, and B's
    // default constructor slot held A's. An FN_SPECIALIZATION entry is no lifecycle member:
    // its generic reaches it by that mangled name.
    // A lifecycle member's callable is pre-registered if the registry has none yet: without it
    // destructor_ is never linked on an imported generic specialization, and drop elaboration
    // emits DROPs that dispatch to a null destructor_ at run time -- a leak.
    for (const auto& ifunc : iface.internalFunctions) {
        ISymbol regModule = ifunc.sourceModule.empty() ? qualifier : ifunc.sourceModule;
        TypeInfo::Signature sig = importedSignature(callables.types(), ifunc);

        if (ifunc.flags & FN_SPECIALIZATION) continue;
        auto ctorStructType = CallableRegistry::classifyAsCtor(ifunc.name, sig);
        bool isDtor = (ifunc.name == sym::KW_DESTRUCTOR);
        if (!ctorStructType && !isDtor) continue;
        // NOT A CONSTRUCTOR THAT FILLS NO SLOT AND SETS NO TRAIT (a converting or other
        // parameterized one: `Array(const T<N> buf)`). Pre-registered, it is a bodyless stub
        // with no AST the checker's lookups take for a finished specialization
        // (findConvertingCtor, the explicit-ctor path), so the consumer never specializes the
        // template and never makes its own inline decision -- which only a module loaded from
        // its IMAGE has, since an in-process module publishes its interface without internals.
        // A cold and a warm build then differed (program_determinism_selftest: test_env's
        // scratch_file inlined `Array@const string<2>` cold and called it warm). Without the
        // stub both sides specialize from the template (cross_module_inline.md D7), and the
        // body is still served from the image rather than rebuilt.
        // Nor a SYNTHESIZED one, for the same reason: registered here it fills the type's copy or
        // move slot, and this compile's lifecycle sweep then builds a member nothing in it calls,
        // which one that read the module's published interface does not. A compile that needs the
        // member registers it from the type's fields.
        if (ctorStructType) {
            if (ifunc.flags & FN_SYNTHESIZED) continue;
            const TypeRegistry::ConstructorFacts f = callables.types().constructorFacts(
                ctorStructType, sig, /*deleted=*/false, /*synthesized=*/false);
            if (!f.hasSlot && (f.flags & ~callables.types().bits().HAS_CONSTRUCTOR) == 0) continue;
        }

        const ISymbol mangled = ifunc.mangledName;
        auto* callable = callables.get(mangled, regModule);
        if (!callable) {
            TypeInfo::Signature sigCopy = sig;
            callable = callables.registerFunction(ifunc.name, std::move(sigCopy),
                                                  regModule, mangled);
            // The entry's facts, FN_SYNTHESIZED among them, which the ctor caches read.
            if (callable) applyCallableFacts(*callable, ifunc);
        }
        if (!callable) continue;

        if (ctorStructType) {
            callables.populateCtorCachesNewForm(ctorStructType, callable, sig);
        } else if (sig.size() >= 2 && sig[1] && sig[1]->isPointer() && sig[1]->base) {
            auto structType = sig[1]->base;
            if (kDropDebug) {
                fprintf(stderr, "SET destructor_ (internal): type='%s' callable='%s' funcId=%u callable=%p\n",
                        structType->name.c_str(),
                        callable->mangledName.c_str(),
                        callable->funcId, (const void*)callable);
            }
            callables.populateDtorCaches(structType, callable);
        }
    }
}

const ModuleInterface* ModuleLoader::importDependency(ISymbol qualifier,
                                                      CompileContext& ctx) {
    // Resolve the dep's published bytes against THIS consumer's registry, once. The per-consumer
    // cache serves repeat imports (FE pre-load + checkImport) without re-resolving or double-
    // registering. No thread_local ledger.
    if (const ModuleInterface* cached = ctx.importedInterface(qualifier)) {
        PMOD_LOG("importDependency '" << qualifier.c_str() << "' -> cache hit");
        return cached;
    }
    PMOD_LOG("importDependency '" << qualifier.c_str() << "' -> resolve+consume");
    auto iface = resolveConsumerInterface(qualifier, ctx);
    if (!iface) { PMOD_LOG("importDependency '" << qualifier.c_str() << "' FAILED (no iface)"); return nullptr; }
    // A static library's own functions have no IR in its pmod: mark
    // each so nothing in this registry asks for a body. One it never registered is one nothing
    // here can call, and so has nothing to mark.
    if (iface->staticLibrary)
        for (const AotLibraryManifest::Owned& o : iface->staticLibrary->owned) {
            CallableInfo* ci = ctx.callables.resolveCallName(ISymbol::intern(o.name));
            if (!ci || ci->kind != CallableInfo::ImplKind::FUNCTION) continue;
            ci->inStaticLibrary = true;
            ci->libraryMaySuspend = o.maySuspend;
            ci->libraryMaySuspendInActor = o.maySuspendInActor;
        }
    // Copy this dep's OWN 0-based global block into the consumer's importedGlobals (once, on the first
    // resolve); the resolver adds importBase[dep] at address time.
    appendDepGlobals(qualifier, ctx);
    return ctx.storeImportedInterface(qualifier, std::move(iface));
}

std::unique_ptr<ModuleInterface> ModuleLoader::resolveConsumerInterface(ISymbol qualifier,
                                                                        CompileContext& ctx) {
    PROFILE("Import::resolveConsumer");   // self = registrations (loadInterface is a child scope)
    CallableRegistry& callables = ctx.callables;  // registry-op alias; the scratch ModuleReader takes ctx
    // Fetch the dep's PUBLISHED interface bytes from the store (the readiness scheduler guarantees the
    // dep is published leaves-first before any consumer resolves it) and resolve them against this
    // consumer's registry -- consumer-typed TypeInfo*, no thread_local, no disk.
    std::shared_ptr<const std::vector<uint8_t>> bytes;
    std::filesystem::path path;
    {
        compile_timing::ImportPhaseTimer t(compile_timing::ImportPhase::Fetch);
        bytes = tryGetPublishedInterface(qualifier, path);
        if (!bytes) {
            PMOD_LOG("resolveConsumerInterface '" << qualifier.c_str() << "': NOT published in store");
            return nullptr;
        }
    }
    PMOD_LOG("resolveConsumerInterface '" << qualifier.c_str() << "': " << bytes->size()
             << " published bytes from " << path.string());
    ModuleReader reader(ctx);
    std::unique_ptr<ModuleInterface> iface;
    {
        compile_timing::ImportPhaseTimer t(compile_timing::ImportPhase::Decode);
        // A view of the store's own bytes, kept alive by `bytes` (tryGetPublishedInterface).
        if (!reader.openView(bytes->data(), bytes->size())) {
            PMOD_LOG("resolveConsumerInterface '" << qualifier.c_str() << "': openView FAILED");
            return nullptr;
        }
        iface = reader.loadInterface();   // resolves this dep's types into callables.types()
    }
    if (!iface) {
        PMOD_LOG("resolveConsumerInterface '" << qualifier.c_str() << "': loadInterface FAILED");
        return nullptr;
    }
    // Register the dep's non-type decls + functions into the consumer registry (same helpers the
    // legacy path runs, minus the thread_local bookkeeping).
    {
        compile_timing::ImportPhaseTimer t(compile_timing::ImportPhase::RegisterTypes);
        applyInterfaceRegistrations(*iface, callables, qualifier);
    }
    {
        compile_timing::ImportPhaseTimer t(compile_timing::ImportPhase::RegisterFns);
        applyImportedFunctionRegistrations(*iface, callables, qualifier);
    }
    PMOD_LOG("resolveConsumerInterface '" << qualifier.c_str() << "': resolved ("
             << iface->functions.size() << " exported fns, "
             << iface->dependencies.size() << " deps)");
    return iface;
}

void ModuleLoader::appendDepGlobals(ISymbol depQualifier, CompileContext& consumer) {
    // The dep's OWN globals come from its PUBLISHED bytes alone (SECTION_TEMPLATE_GLOBALS + SECTION_DATA,
    // both in the interface-only publish), decoded against THIS consumer's registry -- never from the dep
    // Runtime's IR, so every type is consumer-owned and the dep Runtime can go away.
    std::shared_ptr<const std::vector<uint8_t>> pbytes;
    std::filesystem::path ppath;
    {
        compile_timing::ImportPhaseTimer t(compile_timing::ImportPhase::GlobalsFetch);
        pbytes = tryGetPublishedInterface(depQualifier, ppath);
        if (!pbytes)
            throw std::runtime_error("appendDepGlobals: module '" + std::string(depQualifier.c_str())
                + "' has no published interface to read its globals from");
    }
    compile_timing::ImportPhaseTimer decodeTimer(compile_timing::ImportPhase::GlobalsDecode);
    ModuleReader gr(consumer);
    if (!gr.openView(pbytes->data(), pbytes->size()))
        throw std::runtime_error("appendDepGlobals: module '" + std::string(depQualifier.c_str())
            + "' published bytes do not open: " + gr.getError());
    std::unique_ptr<ModuleGlobalData> gd = gr.loadGlobalData();
    if (!gd)
        throw std::runtime_error("appendDepGlobals: module '" + std::string(depQualifier.c_str())
            + "' globals do not decode: " + gr.getError());
    auto requireType = [&](const GlobalVariable& gv) {
        if (!gv.type)
            throw std::runtime_error("appendDepGlobals: module '" + std::string(depQualifier.c_str())
                + "' global '" + gv.name.c_str() + "' has a type this consumer cannot resolve");
    };

    // The dep's TLS segment, placed by the same rule into the per-thread block.
    // Done HERE, before the own-globals work below, because that path returns
    // early when a module has no ordinary globals -- and a module whose ONLY
    // module-level state is a threadlocal is exactly that case.
    if (gd->tlsTotalSize > 0) {
        GlobalDataSegment tlsSeg;
        tlsSeg.totalSize = gd->tlsTotalSize;
        for (auto& gv : gd->tlsVariables) {
            requireType(gv);
            gv.module = depQualifier;
            gv.isConst = false;
            gv.isThreadlocal = true;
            tlsSeg.variables.push_back(std::move(gv));
        }
        consumer.addImportedTls(depQualifier, std::move(tlsSeg));
    }

    if (gd->variables.empty()) {
        PMOD_LOG("appendDepGlobals '" << depQualifier.c_str() << "': no own globals");
        return;
    }

    // This dep's OWN globals as a 0-based GlobalDataSegment, handed to the
    // consumer, which copies it in whole and assigns its base (CompileContext::addImportedGlobals). No
    // rebasing: the offsets stay module-local, so a served body's disp matches them.
    GlobalDataSegment seg;
    seg.totalSize = gd->totalSize;
    seg.initialData.resize(gd->totalSize, 0);
    const size_t copied = std::min(gd->initialData.size(), gd->totalSize);
    std::copy(gd->initialData.begin(), gd->initialData.begin() + static_cast<std::ptrdiff_t>(copied),
              seg.initialData.begin());

    for (auto& out : gd->variables) {
        requireType(out);
        out.module = depQualifier;          // owning identity -- the consumer resolves refs by (name, module)
        if (kLazyIrDebug)
            // PER-VARIABLE, because the block-level byte count cannot say WHY a block is
            // zero. `init=yes` means the value arrives by running __phorm_init at RUNTIME,
            // which a comptime consumer never does -- so a const whose bytes are not
            // statically baked reads as zero at comptime however faithfully the segment
            // is copied.
            fprintf(stderr, "[gvar] '%s'::%s off=%zu size=%zu const=%s init=%s\n",
                    depQualifier.c_str(), out.name.c_str(), out.offset, out.size,
                    out.isConst ? "yes" : "no", out.initNode ? "yes" : "no");
        seg.variables.push_back(std::move(out));
    }

    if (kLazyIrDebug)
        // srcInitial/copied ARE THE FIELDS THAT MATTER: a dep whose published bytes carry NO
        // initialData yields an all-zero block, indistinguishable here from a dep that
        // genuinely has none. A consumer's comptime path then reads zeros.
        fprintf(stderr, "[gdep] '%s' 0-based block: %zu vars, size=%zu srcInitial=%zu copied=%zu -> base=%zu\n",
                depQualifier.c_str(), seg.variables.size(), seg.totalSize,
                gd->initialData.size(), copied, roundUpToLine(consumer.importedTotalSize));

    consumer.addImportedGlobals(depQualifier, std::move(seg));
}

uint64_t ModuleLoader::getInterfaceHash(ISymbol qualifier) {
    const ModuleMap& loaded = loadedModules();
    auto it = loaded.find(qualifier);
    if (it == loaded.end()) return 0;
    // modulePath is an interned path string. Read from the loaded module's pmod
    // header (byte cache -> no disk hit).
    uint64_t h = ModuleReader::readInterfaceHash(
        std::filesystem::path(it->second.modulePath.c_str()));
    PMOD_LOG("[read-interface-hash] q=" << qualifier.c_str() << " path=" << it->second.modulePath.c_str()
             << std::hex << " interfaceHash=" << h << std::dec);
    return h;
}

std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> ModuleLoader::findModulesWithType(ISymbol typeName) {
    std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> result;

    for (const auto& [qualifier, module] : loadedModules()) {
        if (!hasFlag(module.loadedFlags, ModuleLoadFlags::Types)) {
            continue;
        }

        // Search structs
        for (auto structType : module.interface.structs) {
            if (structType->name == typeName) {
                result.emplace_back(qualifier, structType);
                break;
            }
        }

        // If already found in this module, skip enum search
        if (!result.empty() && result.back().first == qualifier) {
            continue;
        }

        // Search enums
        for (auto enumType : module.interface.enums) {
            if (enumType->name == typeName) {
                result.emplace_back(qualifier, enumType);
                break;
            }
        }
    }

    return result;
}

const ModuleGlobalData* ModuleLoader::getGlobalData(ISymbol qualifier) {
    const ModuleMap& loaded = loadedModules();
    auto it = loaded.find(qualifier);
    if (it != loaded.end() && it->second.globalData) {
        return it->second.globalData.get();
    }
    return nullptr;
}

bool ModuleLoader::ensureGlobalData(ISymbol qualifier, CompileContext& ctx) {
    ModuleMap& loaded = loadedModules();
    auto it = loaded.find(qualifier);
    if (it == loaded.end()) return false;
    if (hasFlag(it->second.loadedFlags, ModuleLoadFlags::GlobalData)) return true;
    loadModule(qualifier, it->second.modulePath, ctx, ModuleLoadFlags::GlobalData);
    return true;
}

void ModuleLoader::clear() {
    loadedModules().clear();
    // Don't clear searchPaths_ — those are set once during Runtime init
    // and remain valid across clear() calls.
    loadingModules().clear();
    // Stale pmod bytes from prior runs MUST go too -- tests that reuse a
    // temp-file pmod path across test cases would otherwise see the cached
    // bytes of the previous run's pmod (a writer.write that does not go
    // through compileModule's eviction path before the next lookup).
    ModuleReader::clearPmodCache();
    // Same rationale for the findModule path cache: a test that rewrites/removes a pmod under a reused
    // path must re-resolve rather than serve the prior run's resolved path.
    clearFindModuleCache();
}

void ModuleLoader::clearLoadedModules() {
    loadedModules().clear();
    loadingModules().clear();
}
