#pragma once

#include <platphorm/flat_map.h>

#include <transphorm/callable_registry.h>
#include <transphorm/compile_timing.h>
#include <transphorm/ISymbol.h>
#include <transphorm/module_dep_hash.h>   // ModuleDepHash (storeBuiltAgainst, recordedDepsCurrent)
#include <transphorm/module_reader.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <unordered_map>
#include <map>
#include <atomic>
#include <vector>
#include <mutex>
#include <memory>

struct Runtime;  // the module store holds compiled modules' Runtimes alive so
                 // a dependent's comptime can serialize an owner's live Function on demand.
struct IR;       // ir_core.h -- referenced by the per-function serialize helpers below
struct CompileContext;  // ir_core.h -- the per-Runtime bundle (registries + rodata/globals segments)
struct Function; // ir_core.h -- a single post-regalloc function body (the serialize/publish unit)
struct Node;     // ast.h -- a quote body (encodeQuoteImage / decodeQuoteImage)
struct PerModule; // build-scoped per-module state (defined in module_loader.cpp)
struct ModuleFacts; // module_facts.h -- a module image's backend facts
struct BackendJobState; // a module's per-function backend-job fork-join state (defined in phorm_runtime.h)
struct PipelineConfig;  // per-function backend pass config (defined in cfg/pipeline.h)

// A self-contained, CONTENT-ADDRESSED serialized function -- builder-independent bytes a consumer can
// deserialize into its OWN registry without knowing the producer's layout. Produced by buildSpecPayload
// from a finished post-regalloc Function; consumed by IRGen::consumeFunctionPayload. Every served
// function crosses as one (SpecEntry wraps it). It has nothing to do with template specialization by
// itself -- it is just "a function's bytes +
// the rodata/globals it references, in a relocatable form."
struct FunctionPayload {
    // The function IR body (ModuleWriter/Reader form: types symbolic as (name, module)). Its
    // RODATA_ADDR / GLOBAL_ADDR disps are left OWNER-RELATIVE -- the consumer remaps them via the
    // side-tables below into its OWN segments, so the body is builder-independent + deterministic.
    std::vector<uint8_t> body;
    // Referenced rodata, keyed by owner-offset (the entry's start) -> its literal content. Sparse --
    // only the entries this function references. The consumer INTERNS each content into its own rodata
    // (getStringOffset/getDataOffset content-dedup) and remaps disp to internedOffset + (disp-start) --
    // no owner blob, no rodataBase. (Rodata carries CONTENT because it is anonymous + builder-specific.)
    std::map<uint32_t, std::vector<char>> rodata;
    // Referenced globals, keyed by owner-var-offset -> its identity (name, module). A global is NAMED and
    // canonically homed in its defining module, so the consumer name-resolves each against its OWN
    // imported globals (dedup by (name, module)) and remaps the GLOBAL_ADDR -- no globalsBase, no copy.
    std::map<uint32_t, std::pair<ISymbol, ISymbol>> globals;
    // A FRESH-loaded module's function is served from that module's pmod image instead:
    // the image and the function's canonical name. `body`,
    // `rodata` and `globals` stay empty; the consumer decodes the function from the image and
    // derives its references from the decoded body (collectPayloadReferences).
    std::shared_ptr<const std::vector<uint8_t>> image;
    ISymbol imageFunction;
};

// The rodata and globals a served body references, exactly as a payload carries them: each
// RODATA_ADDR's containing entry by content, keyed by the entry's start, and each GLOBAL_ADDR's
// (name, module), keyed by its disp. `ownGlobals` are the owner's own (0-based) globals.
void collectPayloadReferences(const Function& fn, const RodataSegment& rodata,
                              const std::vector<GlobalVariable>& ownGlobals, ISymbol owner,
                              FunctionPayload& out);

// A `quote` body as builder-independent bytes: a one-template image with its own string and
// type tables, every type named by (name, module), so it depends on no registry and outlives
// every compile. The TemplateStore's form of a body: a compile decodes it into its OWN
// registries (decodeQuoteImage), as an importer decodes a module's.
std::vector<uint8_t> encodeQuoteImage(const Node& body);
// The body encodeQuoteImage wrote, decoded with `ctx`'s registries, every node naming `sourceId`.
std::unique_ptr<Node> decodeQuoteImage(const std::vector<uint8_t>& image, int sourceId,
                                       CompileContext& ctx);

// `--flag payload-dump-dir`: record a served function under its (home, name) key, `kind` naming
// where it came from ("BUILT" payload, "IMAGE" decode). A no-op without the flag.
void dumpServedFunction(ISymbol home, ISymbol name, ISymbol builder, const char* kind,
                        const FunctionPayload& p, const Function& f);

// WHERE a spec-store entry is keyed or filled from. Every caller names itself, so the compile trace
// ("[spec]" lines) says which path produced each transition. The FRONT-END sites build while the
// builder's registry is still completing its types (lifecycle traits arrive at the post-typecheck
// sweep), so what they would serialize is a snapshot that can differ by timing.
enum class SpecSite {
    BackendJob,      // a module's per-function backend job (the flood)
    ModuleInit,      // a module's init function, pipelined before the flood
    BackendTail,     // lifecycle siblings synthesized at the backend tail
    OnDemandBuild,   // buildSpecLocally: a consumer that found nothing to consume builds its own
    LifecycleBody,   // buildTypeLifecycleBody: glue synthesized on demand mid-generation
    Comptime,        // pipelineAll for a #run / global / init evaluation, or the program
    ImageLoad,       // a fresh-loaded module's image, referenced rather than serialized
    ChargingBuild,   // a module's charging versions for actor code (actor_charging.h)
};
const char* specSiteName(SpecSite site);

// Canonical specialization store entry: the CLAIM / readiness machinery that HOMES one FunctionPayload in its TEMPLATE module, keyed
// by mangled name. The entry is created EARLY (at flood) so consumers can wait on it; `publishing`
// CAS-claims the right to FILL it (exactly one of several duplicate builders); `pipelined`
// release-signals the fill is complete, so a consumer acquire-observing it true reads a finished,
// post-regalloc `payload`. Address-stable for the whole build (unordered_map node stability), so a
// waiter may poll `pipelined` lock-free while other keys are inserted concurrently.
struct SpecEntry {
    std::atomic<bool> publishing{false};
    std::atomic<bool> pipelined{false};
    // The module whose build or image filled it (ISymbol::index; 0 = unfilled), set by the
    // `publishing` winner. retireStoreEntry drops a rebuilt module's entries by it: a home's slot
    // also holds what its dependents built there (string's Array<char> members, homed in array).
    std::atomic<uint32_t> builtBy{0};
    // The build that filled it (IR::buildUnit, ISymbol::index), for actor-reach-debug's serve line:
    // a module's compile and its charging build fill entries alike as `builtBy` that module.
    std::atomic<uint32_t> builtByUnit{0};
    // The SpecSite of the publish that filled it (spec-diverge-debug names it).
    std::atomic<int> builtAtSite{-1};
    // The filling body's Function::bodyOrigin (spec-diverge-debug names it).
    std::atomic<const char*> builtFromOrigin{nullptr};
    // spec-diverge-debug: the filler's body as renderPublishedFunction prints it, written before
    // `pipelined`, so a losing publisher can say where its own copy of the name differs.
    std::string fillerText;
    FunctionPayload payload;
    // The callable->job-id table: the producer's keyed backend Job,
    // as its Function's jobKey (FunctionJobKey: never reused, unlike the address). Set when a builder
    // floods this spec (ensureSpecEntry, alongside registerKeyed(func->jobKey)). A consumer that finds the entry UNFILLED does NOT blind-`helpUntil` (which
    // can't progress at N=1 and spins on a deferred/idle producer) -- it `stealJobFor(producerKey)` to RUN
    // that exact per-function BE job here, driving the single canonical build, then consumes the bytes.
    std::atomic<uint64_t> producerKey{0};
    // The producer's call-graph component, recorded by the keying winner in the same step as
    // `producerKey` (under componentMutex): its members' job keys, and the entries of those that
    // have one. A body is published when its whole component has finished, so a consumer whose
    // steal of `producerKey` leaves the entry unfilled drives these too. Read under the mutex.
    mutable std::mutex componentMutex;
    std::vector<uint64_t> componentKeys;
    std::vector<const SpecEntry*> componentEntries;
    // Compile-timing spec probe: set on first cross-module consume, to measure how many published specs
    // are ever consumed (serialize-waste). mutable: the consume path holds a const SpecEntry*.
    mutable std::atomic<bool> consumedOnce{false};
    // Rendezvous for the spec-hold-* test hooks, which order builders and consumers so the
    // specstore selftest meets each mid-fill state on purpose. Untouched unless a hook matches.
    mutable std::atomic<int>  seenMidFill{0};        // consumers that found it claimed, unfilled
    mutable std::atomic<int>  seenMidFillSteal{0};   // ... of those, after stealing its job
    mutable std::atomic<int>  stealIntents{0};       // consumers about to steal its producer job
    std::atomic<bool>         producerJobHeld{false};// its producer job is holding at its start
};

// Flags indicating what parts of a module to load
enum class ModuleLoadFlags : unsigned {
    None       = 0,
    Structs    = 1 << 0,  // Struct type definitions
    Enums      = 1 << 1,  // Enum type definitions
    Functions  = 1 << 2,  // Function signatures
    Actors     = 1 << 3,  // Actor signatures
    Operators  = 1 << 4,  // Operator overloads
    Constants  = 1 << 5,  // Compile-time constants
    Globals    = 1 << 6,  // Global variables
    Externs    = 1 << 7,  // Extern (FFI) function declarations
    IR         = 1 << 8,  // Executable IR code
    GlobalData = 1 << 9,  // Global variable data (.rodata + .data)

    // Convenience combinations
    Types      = Structs | Enums,
    Interface  = Types | Functions | Actors | Operators | Constants | Globals | Externs,
    All        = Interface | IR | GlobalData
};

inline ModuleLoadFlags operator|(ModuleLoadFlags a, ModuleLoadFlags b) {
    return static_cast<ModuleLoadFlags>(static_cast<unsigned>(a) | static_cast<unsigned>(b));
}

inline ModuleLoadFlags operator&(ModuleLoadFlags a, ModuleLoadFlags b) {
    return static_cast<ModuleLoadFlags>(static_cast<unsigned>(a) & static_cast<unsigned>(b));
}

inline ModuleLoadFlags operator~(ModuleLoadFlags a) {
    return static_cast<ModuleLoadFlags>(~static_cast<unsigned>(a));
}

inline bool hasFlag(ModuleLoadFlags flags, ModuleLoadFlags flag) {
    return (static_cast<unsigned>(flags) & static_cast<unsigned>(flag)) != 0;
}

// Static utility for loading modules during parsing/type checking
class ModuleLoader {
public:
    // Optimization level controls which opt-prefixed pmod variant to look for
    // (and produce on auto-recompile). Set by Runtime before any module loading.
    static void setOptLevel(int level);
    static int getOptLevel();

    // Search paths for finding modules
    static void addSearchPath(const std::filesystem::path& path);
    // How many search paths there are now, and the list cut back to that many: a compile that
    // puts a directory of its own on the path (compile_at's file's) takes it off again, so the
    // next compile in the process looks where it would have.
    static size_t searchPathMark();
    static void restoreSearchPaths(size_t mark);
    // The CALLING THREAD's search paths (they are per thread), and the list replaced: for work
    // handed to a pool thread that must look modules up as the thread that handed it over does.
    static std::vector<std::filesystem::path> searchPaths();
    static std::vector<std::filesystem::path> swapSearchPaths(std::vector<std::filesystem::path> paths);

    // Find a module file by name (searches in current dir, then search paths). Process-wide cached:
    // resolution is ~85us of filesystem (weakly_canonical + stats) and a universally-imported dep is
    // resolved dozens of times to the same path during buildDag + module parsing.
    static std::filesystem::path findModule(ISymbol moduleName,
                                            const std::filesystem::path& relativeTo);
    // Uncached resolution (the filesystem work); findModule wraps it with the cache.
    static std::filesystem::path findModuleUncached(ISymbol moduleName,
                                                    const std::filesystem::path& relativeTo);
    // Drop the findModule and findSource caches (test-suite reset; a file deleted between runs
    // must re-resolve).
    static void clearFindModuleCache();
    // A compile starts (a program's, a type check's, the LSP's; not a build nested in one, as an
    // actor's charging build is): what one compile records -- the source each module name resolved
    // to, the text each module was read as -- starts empty.
    static void startCompile();
    // A module is one version per compile: the hash of its source as the compile first read it
    // (ParallelCompiler::buildDag), and a refusal of a later read that differs, naming the module.
    static void noteSourceRead(ISymbol moduleName, const std::filesystem::path& source, uint64_t hash);
    static void requireSourceAsRead(ISymbol moduleName, const std::filesystem::path& source);
    // The source `moduleName` resolved to in this compile; empty when no lookup this compile found
    // one. A later build in the compile (an actor's charging build) takes the module from here
    // rather than looking the name up again from somewhere its importers are not.
    static std::filesystem::path resolvedSource(ISymbol moduleName);

    // Find source file (.phorm) for a module name. Process-wide cached like findModule.
    static std::filesystem::path findSource(ISymbol moduleName,
                                            const std::filesystem::path& relativeTo);
    // Where the pmod of module `moduleName`, whose source is `source`, lives at `optLevel`:
    // beside the source, unless the source's directory cannot be written (an installed
    // library), then in the per-user module cache (module-cache-dir; by default
    // %LOCALAPPDATA%\phorm\cache, $XDG_CACHE_HOME/phorm or ~/.cache/phorm), in a directory
    // named for the source's directory. Every reader and writer of a sourced module's pmod
    // asks here, so they always agree.
    static std::filesystem::path pmodPathFor(const std::filesystem::path& source,
                                             const std::string& moduleName, int optLevel);
    // Uncached resolution; findSource wraps it with the cache.
    static std::filesystem::path findSourceUncached(ISymbol moduleName,
                                                    const std::filesystem::path& relativeTo);
    // Whether an import of `moduleName` written in `relativeTo` names anything: a module file
    // or a source. The driver leaves an unresolvable import out of the dependency graph and
    // the parser out of the unit's visible set; the checker's import reports it.
    static bool importResolves(ISymbol moduleName, const std::filesystem::path& relativeTo);

    // --- Cross-thread published-interface store (early-interface pipelining) ---
    // A module's front-end publishes its serialized interface bytes here the
    // moment it completes; dependents' front-ends consume them
    // instead of waiting for the dep's on-disk backend serialize. Answers a SHARED reference to the
    // dep's PUBLISHED interface bytes in its moduleStore_ PerModule entry, or null if it has not
    // published yet. The bytes are immutable; holding the reference keeps them alive even if the
    // module is republished meanwhile, and nothing is copied under moduleStoreMutex_ (for a
    // fresh-loaded dep the bytes are the whole pmod).
    static std::shared_ptr<const std::vector<uint8_t>> tryGetPublishedInterface(
        ISymbol qualifier, std::filesystem::path& outPath);

    // Read a published dependency's sourceHash + interfaceHash + factsHash straight from its interface
    // bytes in the shared store (thread-agnostic), for the dependency-record loop in populateModuleWriter.
    // The factsHash is that of the bytes a dependent CONSUMES this run: 0 for a front-end publish (no
    // backend facts yet), the pmod's for a fresh load. False if q isn't published yet.
    static bool getPublishedDepHashes(ISymbol qualifier, uint64_t& srcHash, uint64_t& ifaceHash,
                                      uint64_t& factsHash);

    // What the module store is holding, summed over every module: for `mem-report`.
    struct StoreStats {
        size_t modules = 0;
        size_t liveRuntimes = 0;
        size_t fullBytes = 0;
        size_t interfaceBytes = 0;
        size_t specEntries = 0;
        size_t specBodyBytes = 0;
        size_t specBodyCapacity = 0;
        size_t irFunctions = 0;
        size_t irInstructions = 0;
        size_t callables = 0;
        size_t genericAsts = 0;
        size_t types = 0;
    };
    static StoreStats storeStats();
    // For `mem-report`: which store module's registry owns each TypeInfo.
    static void storeTypeOwners(FlatMap<const TypeInfo*, ISymbol>& out);
    // THE STORE LIVES WHILE A CompileSession IS OPEN (below). Sessions are counted: the first
    // opens an empty store, nested and concurrent compiles share it, and the LAST to close destroys
    // every entry -- each imported module's Runtime, interface bytes and spec bytes. Creating an
    // entry with no session open throws: a compile path that forgot its session would otherwise
    // build a store nothing ever frees.
    static void openSession();
    static void closeSession();
    // For `mem-report`'s phase marks: store entries holding a live Runtime. Cheap (no
    // walk of their contents), unlike storeStats.
    static size_t storeRuntimeCount();
    // For `mem-report`: sessions open right now.
    static int openSessionCount() { return openSessions_.load(std::memory_order_acquire); }

    // Return a module's FULL pmod bytes (interface + IR + globals) from its moduleStore_ PerModule
    // entry, loading them from disk ONCE cross-thread if absent (the readiness scheduler guarantees the
    // dep is serialized before its full bytes are needed). The returned pointer is stable while the
    // session is open -- PerModule is address-stable, fullBytes is written once and never resized, and
    // no entry is erased before the last session closes -- so a brief openView over it is safe.
    // nullptr if the disk pmod is unreadable.
    static const std::vector<uint8_t>* getOrLoadFullBytes(ISymbol qualifier, ISymbol modulePath,
                                                          CompileContext& ctx);

    // Compile-timing spec probe: mark a spec consumed cross-module; reportSpecStats prints
    // published-vs-distinct-consumed as part of the PHORM_COMPILE_TIMINGS report (via printJobTimings).
    static void noteSpecConsumed(const SpecEntry* e);
    static void reportSpecStats();
    // The module store lock's wait / hold figures since the last collect (compile timings).
    static compile_timing::LockStats collectStoreLockStats() {
        return compile_timing::collectLockStats(moduleStoreMutex_);
    }

    // A module's compile keeps its whole Runtime alive here
    // (its registries + its post-pipeline IR) instead of dropping it at compileModule
    // return, so a later dependent's comptime can serialize an owner's live `Function`
    // on demand (per-function serialize -> deserialize into the consumer's registry --
    // the type bridge is serialization, never a live cross-Runtime TypeInfo pointer).
    // NON-thread_local (a dependent on another worker must reach it). Persists for the session
    // as part of the warm store; each entry is overwritten when its module re-publishes.
    // Persistent per-module state store -- the warm cross-compile cache. The scheduler stays dumb (control-flow counters only); the DATA jobs
    // touch -- a module's live Runtime, its front-end state, its per-module backend-job counter --
    // lives here, reached BY MODULE NAME from whatever thread a job runs on. `moduleEntry` CREATES
    // the entry on first touch (a module's Runtime is born in the store). Entries persist for the
    // CompileSession and are refreshed per-module by the freshness gate (source/compiler-hash); they
    // are cleared wholesale only when the last session closes. A caller that compiles repeatedly keeps
    // the warm reuse the store-first model exists for by holding a session across its compiles.
    static PerModule& moduleEntry(ISymbol module);

    // Parallel compile driver (parallel_compiler.{h,cpp}) store accessors: birth a module's Runtime IN the store
    // (it lives for that module's own compile only) and reach its per-module backend-job state,
    // without PerModule leaking out of the .cpp.
    // Create the entry + a fresh Runtime, return it. Throws if a front end born on this entry is
    // still running (another compile of the module in flight): the birth would free its Runtime.
    static Runtime& storeBirthRuntime(ISymbol module);
    // That entry's front end failed: a later compile of the module may birth it again.
    static void storeFrontEndFailed(ISymbol module);
    static Runtime* storeRuntime(ISymbol module);          // the entry's Runtime, or null
    // Free the entry's Runtime once the module has published and nothing of it will run again (its
    // backend has drained, or its fresh load has published). Dependents read only its published
    // bytes and spec entries, which stay. Throws if there is no Runtime or nothing was published.
    static void storeReleaseRuntime(ISymbol module);
    // Ensure the __builtin__ pseudo-module has a persistent store home with a born Runtime. Builtin-
    // attributed synthesized functions (enum lifecycle glue for compiler types like ExecutableResult<T>)
    // publish their SpecEntry under moduleStore_[__builtin__]; unlike a real module, __builtin__ has no
    // front-end job to birth its Runtime, so storeRuntime(__builtin__) would stay null and the serve-fail
    // diagnostic could not distinguish a genuine builtin serve failure from an un-instantiated local spec.
    // Birth it ONCE at build start. Idempotent: a re-seed is a no-op (a consumer may hold refs into it).
    static void storeSeedBuiltinEntry();
    // Birth generation for `module` (0 = never birthed). Diagnostic for may-suspend null-state races.
    static uint32_t storeBirthGen(ISymbol module);
    // True iff module is already FULLY built in the process store (interface published AND its live
    // Runtime holds a compiled IR with functions) -- i.e. an earlier compile this session finished it.
    // The parallel compile driver uses this to REUSE such a module instead of rebuilding it into a fresh Runtime
    // every compile() (which would free the old one out from under any consumer that still references it).
    static bool storeFullyBuilt(ISymbol module);
    // An earlier build of `module` this session is stale and about to be rebuilt or reloaded:
    // move out its entry and every function entry it built, wherever homed, so the new build
    // claims fresh ones rather than losing every publish to the old build's filled ones. What
    // other modules built in its slot stays. Kept alive until the session closes -- a consumer
    // may still hold the SpecEntry pointers or the Runtime.
    static void retireStoreEntry(ISymbol module);
    static BackendJobState& storeBackend(ISymbol module);  // the entry's per-function backend-job state
    static PipelineConfig& storeConfig(ISymbol module);    // the entry's backend pass config -- must
                                                           // outlive the flood (the flooded closures
                                                           // capture it by ref; the FE/may-suspend
                                                           // task returns before they run)
    // A module's lifecycle bodies by name (empty = none), as recorded at its publish.
    // tlsDtor: the module's __tls_dtor (IR::tlsDtorFunction), served like the hooks because
    // nothing calls it.
    struct LifecycleNames { ISymbol init, thaw, fini, entry, exit, tlsDtor; };
    // A module's publish: its interface bytes (what dependents PULL at their front-end), its pmod path,
    // and its lifecycle names -- a compiled module's read from its own IR, a fresh load's from its
    // image's IR index.
    static void storeModuleInterface(ISymbol module, const IR& ir,
                                     const std::filesystem::path& pmodPath,
                                     std::vector<uint8_t> bytes);
    // `backendTailPending`: a compiled module's backend tail is still to run; it synthesizes and
    // publishes lifecycle bodies (__phorm_fini) after the interface is out. A load has none.
    // `builtAgainst`: the dependency table of the image published (storeBuiltAgainst); null for a
    // compile, whose backend tail records it with the image it writes (storeWrittenImage).
    static void storeModuleInterface(ISymbol module, const LifecycleNames& lifecycle,
                                     const std::filesystem::path& pmodPath,
                                     std::shared_ptr<const std::vector<uint8_t>> bytes,
                                     bool backendTailPending,
                                     std::shared_ptr<const std::vector<ModuleDepHash>> builtAgainst);
    // False if `module` has not published.
    static bool storeLifecycleNames(ISymbol module, LifecycleNames& out);
    // `module`'s backend tail has run, successfully or not: everything it publishes is out, so a
    // body still missing from the spec store never will be. True for a module with no tail pending.
    static void markBackendTailDone(ISymbol module);
    static bool backendTailDone(ISymbol module);
    // What `module`'s written image recorded, published by its backend tail before it marks the
    // tail done: its backend facts (null for a module not compiled in this process, or not yet
    // done; once set, getPublishedDepHashes reports their hash as the facts a dependent consumes)
    // and its dependency table (storeBuiltAgainst).
    static void storeWrittenImage(ISymbol module, ModuleFacts facts, std::vector<ModuleDepHash> deps);
    static std::shared_ptr<const ModuleFacts> storeFacts(ISymbol module);
    // The dependency table of the image `module`'s store entry was filled from -- the pmod it was
    // loaded from, or the one its compile wrote -- recorded when the entry was filled; null until
    // then. What the entry's reuse is judged by: the pmod on disk is a file another process may
    // have replaced since (a twin gate leg sharing the cache), and judging the entry by THAT
    // file's record once retired a sound entry mid-session (actor_preempt_variants.md, open
    // question 2).
    static std::shared_ptr<const std::vector<ModuleDepHash>> storeBuiltAgainst(ISymbol module);
    // Give `ctx`'s imported callables their modules' final backend facts, the same whether a module
    // was compiled in this process (storeFacts) or loaded from its image: a callable takes the facts
    // that its home, or a module `ctx` imports, recorded for it (home and mangled name). Its own
    // module's callables (`self`) are left alone. Called when a backend starts, every import's tail
    // having run; before it an import has no backend facts (applyBackendFacts).
    static void applyImportedFacts(CompileContext& ctx, ISymbol self);
    // Whether `module`'s store entry was loaded from exactly the pmod now at `pmodPath`: what a
    // static library's reuse must check, since its pmod is rebuilt without its source changing.
    static bool storeHoldsPmod(ISymbol module, const std::filesystem::path& pmodPath);

    // Staleness. True iff `pmodPath` exists and is
    // current for `sourcePath`: the compiler hash matches (identical format + codegen) AND the source
    // hash matches (the source has not changed since this pmod was built). A matching compiler hash
    // makes the format probe redundant, so it is skipped. The driver ANDs this with "all deps fresh"
    // (leaves-first) to decide skip-vs-recompile. When stale and `why` is non-null, it
    // receives the failed check (`--flag recompile-reason`).
    static bool isPmodFresh(const std::filesystem::path& pmodPath,
                            const std::filesystem::path& sourcePath, std::string* why);
    // The same, against `sourceHash` (hashSource of the source as compiled) when the caller has
    // read the source already; null reads it.
    static bool isPmodFreshAgainst(const std::filesystem::path& pmodPath,
                                   const std::filesystem::path& sourcePath,
                                   const uint64_t* sourceHash, std::string* why);
    // The other half of freshness: each of `deps` (the module's sourced imports, all published)
    // still has the interface hash `pmod` recorded for it, and the facts it consumed. When not and
    // `why` is non-null, it names the dep and both hashes.
    static bool recordedDepsCurrent(const std::filesystem::path& pmod,
                                    const std::vector<ISymbol>& deps, std::string* why);
    // The same, against a dependency table already in hand (a store entry's, storeBuiltAgainst).
    static bool recordedDepsCurrent(const std::vector<ModuleDepHash>& recorded,
                                    const std::vector<ISymbol>& deps, std::string* why);
    // A module's charging build, cached on disk (actor_charging.h): publishes the charging versions
    // in the pmod `pmod` to the spec store by reference, as a fresh load publishes a module's.
    static bool publishChargingImage(ISymbol module, const std::filesystem::path& pmod);
    // Under force-recompile / a verifier with a recompile-since stamp, pmods older than this are
    // stale: the stamp file's mtime. Throws if there is no stamp or the file is missing.
    static std::filesystem::file_time_type recompileEpoch();

    // FNV hash of a source file's TEXT-mode contents, matching the sourceHash a pmod
    // header / published interface stores. 0 if the file can't be read. Used to check
    // a persistent store entry's provenance against the CURRENT source before reusing
    // it (resolveModule's mid-process reuse gate) -- a module NAME recompiled with
    // different content in one process must not serve the stale entry.
    static uint64_t sourceFileHash(const std::filesystem::path& sourcePath);

    // Read-from-disk (maximal reuse of a fresh pmod). Publish module `q` from its fresh pmod WITHOUT
    // recompiling it, and without a Runtime: the image is published
    // whole as q's interface bytes, and each of its functions' spec entries is filled with a REFERENCE
    // into it, which a consumer decodes into its own registry on demand. Afterwards every serve path
    // treats q like a live-compiled module -- the spec store serves its functions, appendDepGlobals
    // reads its globals from the published bytes, resolveConsumerInterface resolves its interface.
    // Returns false when the pmod does not open (the caller then recompiles q from source).
    static bool loadFreshModuleIntoStore(ISymbol q, const std::filesystem::path& pmodPath);

    // Canonical specialization store. A specialization is homed in its TEMPLATE module's entry, keyed by mangled name.
    // `specClaimOrGet` get-or-creates the entry under the store mutex and returns an ADDRESS-STABLE
    // pointer; `outClaimed` is true iff THIS call created it (the caller is the sole builder), false
    // if it already existed (the caller waits on / reads the returned entry). `specPublish` is the
    // producer's one-time step at BE completion: write the bytes, then release-store `pipelined`.
    static SpecEntry* specClaimOrGet(ISymbol templateModule, ISymbol mangledName, bool& outClaimed);
    // At a module's per-function BE completion: if `func` is a cross-module specialization (its
    // template module `func->callable->module` != the compiling module), CLAIM its canonical
    // (templateModule, mangled) entry and -- if this module won the claim -- fill the SpecEntry
    // (body IR + referenced rodata content + referenced globals) and mark it pipelined. Idempotent
    // across the duplicate builders of the same spec: exactly one fills it; the rest no-op. Called on
    // pool worker threads (no store lock held while serializing/extracting).
    static void maybePublishSpec(ISymbol compilingModule,
                                 const IR& ownerIR, Function* func, SpecSite site);
    // Create the canonical entry for `func`'s spec EARLY (at flood), so a consumer that serves it
    // mid-build finds the entry instead of racing the live IR; with `key`, also key it to `func`'s
    // job, which must then be registered (a consumer steals it). `ir` is the IR `func` lives in: it
    // identifies a lifecycle body, homed in `compilingModule`. No-op for a function with no home.
    static void ensureSpecEntry(ISymbol compilingModule, const IR& ir, Function* func, SpecSite site,
                                bool key);
    // Key `func`'s entry (home already worked out, empty = none) to its job, recording the job's
    // call-graph component: `componentKeys` its members' job keys, `componentEntries` the entries
    // of those that have one. Only the keying winner records it, in the same step. Returns whether
    // `func`'s job holds the key (true too with no home: nothing to key, so this compile builds it).
    static bool keySpecEntry(ISymbol home, ISymbol compilingModule, Function* func, SpecSite site,
                             const std::vector<uint64_t>& componentKeys,
                             const std::vector<const SpecEntry*>& componentEntries);
    // The same for a home already worked out (specHome, empty = none). The home reads `func`'s
    // body, so a caller whose jobs may already be pipelining `func` computes it before they start
    // and passes it here.
    static void ensureSpecEntryAt(ISymbol home, ISymbol compilingModule, Function* func, SpecSite site,
                                  bool key);
    // The spec-store home `func` is published to when `compilingModule` builds it, empty for none.
    // Reads the body: not while another thread pipelines it.
    static ISymbol specHome(ISymbol compilingModule, const IR& ir, const Function* func);
    // Build `func` with `build` on this thread, outside any flood: for a spec with a home, as a
    // keyed job (WorkStealingPool::runKeyedHere) that keys its entry and publishes it at `site`
    // before it ends, so a consumer arriving mid-build waits for it rather than building a copy of
    // its own. Returns whether `func` was published here; anything else is just built.
    static bool buildInSpecJob(ISymbol compilingModule, const IR& ir, Function* func, SpecSite site,
                               const std::function<void()>& build);
    // spec-hold-* test hooks (phorm_flags.cpp); each is a no-op when its flag is empty.
    // A consumer about to look at (home, mangled) waits for the condition its rule names.
    static void specHoldServe(ISymbol home, ISymbol mangled, ISymbol consumer);
    // A consumer found the entry claimed and unfilled (after stealing its job when `viaSteal`).
    static void specNoteMidFill(const SpecEntry* e, bool viaSteal);
    // A consumer is about to steal the entry's producer job.
    static void specNoteStealIntent(const SpecEntry* e);
    // A module's backend job for `func`, at its start.
    static void specHoldJob(ISymbol compilingModule, const IR& ir, Function* func);
    // Will specHoldJob hold `func`'s job? Such a job must not run nested under another job
    // (the party it waits for can be that job), so its flood marks it topLevelOnly.
    static bool specHoldsJob(ISymbol compilingModule, const Function* func);
    // Consumer side. Return the canonical SpecEntry for (templateModule, mangled) if it EXISTS
    // (created at flood), pipelined or not -- an address-stable pointer. nullptr only if absent (no
    // producer flooded it). The caller waits on `->pipelined` if the entry isn't ready yet.
    static const SpecEntry* specGetForWait(ISymbol templateModule, ISymbol mangledName);

    // Source-based dependency discovery: scan a module's import
    // preamble straight from SOURCE and return its imported module names -- WITHOUT compiling
    // it or reading its pmod. Purely syntactic: a throwaway empty CallableRegistry lexes the
    // preamble (no user operators there, the only thing the lexer needs a registry for), and
    // `#if` / `#elseif` gates are evaluated inline by the shared comptime-condition evaluator
    // against the process's comptime defines (`PLATFORM == "Windows"`, `#defined(X)`), as the
    // compile proper evaluates them. This lets the DAG be built without compiling cold
    // modules just to learn deps.
    static std::vector<ISymbol> scanSourceImports(const std::filesystem::path& sourcePath);

    // Same syntactic import-preamble scan, but on source TEXT already in memory rather than a file --
    // for the top-level PROGRAM, whose source the driver has as a string (crucially -e / inline
    // programs, which have no source file: scanSourceImports(path) would read nothing). scanSourceImports
    // reads the file then delegates here.
    static std::vector<ISymbol> scanSourceImportsFromString(const std::string& src);

    // `#module_dir "path";` -- import every .phorm in a directory.
    //
    // The plugin primitive. A macro cannot emit an import, and that is not a gap
    // to be patched: dependency discovery is a PRE-PARSE textual scan (see
    // scanSourceImportsFromString) precisely so the build DAG can be computed
    // before anything is compiled, and a macro-emitted import is invisible to it
    // by construction -- running the macro needs the macro's module compiled,
    // which needs the DAG the macro was going to inform.
    //
    // A directive breaks the circle because listing a directory is not running
    // user code: the scanner can do it as cheaply as it reads a token, so the
    // dependencies stay statically discoverable and parallel compile is
    // untouched. Macros then generate code over modules that are already
    // imported, which is all they needed to do.
    //
    // Called from BOTH the scanner (for the DAG) and the parser (to emit the
    // IMPORT_DECLs). One implementation so the two cannot disagree about which
    // modules a directory contains -- a disagreement would show up as a module
    // that is compiled but not imported, or imported but never scheduled.
    //
    // Resolves `dirSpec` against the module search paths, then the working
    // directory; registers the resolved directory as a search path so the
    // modules it names can be found; returns their names sorted (for
    // deterministic output across filesystems -- NOT a correctness
    // requirement; see the note at the sort itself).
    static std::vector<ISymbol> listModuleDir(const std::string& dirSpec);
    // The directory listModuleDir(dirSpec) reads, or an empty path when none
    // matches. Also the answer to the comptime `module_dir_path`, so a generator
    // pairing with `#module_dir` lists the directory the directive imported.
    static std::filesystem::path resolveModuleDir(const std::string& dirSpec);


    // Load specified parts of a module
    enum class LoadResult {
        AlreadyLoaded,  // Was already loaded, skipped
        Loaded,         // Loaded from existing pmod
        Recompiled,     // This module or a dependency was recompiled
    };

    // qualifier: identifier used to access this module (e.g., "raylib" for types "raylib.Vector2")
    // modulePath: resolved filesystem path to the .pmod file
    // Throws on error (module not found, corrupt pmod, etc.)
    static LoadResult loadModule(ISymbol qualifier,
                                 ISymbol modulePath,
                                 CompileContext& ctx,
                                 ModuleLoadFlags flags);

    // Register a resolved interface's non-type declarations (operators, sigil literals, #typesuffix
    // patterns, generic type aliases, traits + trait associations) into `callables`. A pure
    // (iface, callables) operation -- no thread_local / no ledger -- so both loadModule and
    // the store-consume call it. `qualifier` is the module's own name (for trait-assoc type lookup).
    static void applyInterfaceRegistrations(ModuleInterface& iface,
                                            CallableRegistry& callables,
                                            ISymbol qualifier);

    // Register a resolved interface's FUNCTIONS into `callables`: each exported function/operator
    // (registerFunction/registerOperator) + its ctor/dtor caches, then the internal functions'
    // ctor/dtor linking. Pure (iface, callables); the loader registers, so the checker doesn't.
    // `qualifier` is the importing key (used as the module for functions with no own sourceModule).
    static void applyImportedFunctionRegistrations(const ModuleInterface& iface,
                                                   CallableRegistry& callables,
                                                   ISymbol qualifier);

    // Import a dependency into a consumer's registry and return its CONSUMER-typed interface (its
    // TypeInfo* resolved against `callables`). The single entry point both checkImport and the FE
    // pre-load call; it resolves the dep's PUBLISHED interface bytes from the store by qualifier
    // (resolveConsumerInterface), so no disk path is needed. Returns nullptr on failure.
    static const ModuleInterface* importDependency(ISymbol qualifier,
                                                   CompileContext& ctx);

    // Store-native consume: resolve a dependency's PUBLISHED interface bytes (from the store)
    // against `ctx` (consumer-typed) and register its symbols. No thread_local ledger, no disk.
    // Returns the freshly-built interface (owned by the caller -> the CallableRegistry import cache).
    static std::unique_ptr<ModuleInterface> resolveConsumerInterface(ISymbol qualifier,
                                                                     CompileContext& ctx);

    // Append `depQualifier`'s OWN globals (from its live-Runtime IR in the store) into the
    // consumer's dep-globals accumulator (callables.depGlobals()), rebasing offsets and resolving each
    // global's type BY NAME in the consumer registry -- never carrying the dep's TypeInfo* across the
    // Runtime boundary. The bulk-gather half of imported-global handling; IRGen seeds ir_ from it.
    static void appendDepGlobals(ISymbol depQualifier, CompileContext& consumer);

    // The loaded module's interfaceHash (from its pmod header). 0 if not loaded /
    // unreadable. Used to record each dep's interface hash and by the
    // interface-hash staleness check.
    static uint64_t getInterfaceHash(ISymbol qualifier);

    // Check if a qualifier is registered
    static bool hasQualifier(ISymbol qualifier);

    // Search for a type by name across all loaded modules
    // Returns list of (qualifier, type) pairs for modules containing this type
    static std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> findModulesWithType(ISymbol typeName);

    // Get module global data (loaded via GlobalData flag)
    static const ModuleGlobalData* getGlobalData(ISymbol qualifier);

    // Ensure GlobalData is loaded for a module (uses stored path)
    static bool ensureGlobalData(ISymbol qualifier, CompileContext& ctx);


    // Clear all loaded modules (for testing/reset)
    static void clear();

    // Clear only loaded modules cache (preserves search paths).
    static void clearLoadedModules();

private:
    struct LoadedModule {
        ISymbol modulePath;  // Resolved filesystem path
        ModuleLoadFlags loadedFlags = ModuleLoadFlags::None;
        ModuleInterface interface;
        std::unique_ptr<IR> ir;
        std::unique_ptr<ModuleGlobalData> globalData;
        bool globalsInitialized = false;
    };

    using ModuleMap = FlatMap<ISymbol, LoadedModule>;

    static std::atomic<int> optLevel_;  // process-global: see .cpp
    static thread_local std::vector<std::filesystem::path> searchPaths_;
    static ModuleMap& loadedModules();  // this thread's: qualifier -> LoadedModule
    static FlatSet<ISymbol>& loadingModules();  // this thread's: findModule/compileModule's auto-compile cycle prevention


    // Module store (see moduleEntry). module name -> its PerModule state in the persistent
    // warm store. NON-thread_local + mutex-guarded
    // (a dependent's worker serializes an owner's live Function on demand). unique_ptr value
    // so PerModule (which holds a std::atomic, non-movable) has a stable address once created.
    // Timed (compile_timing::TimedMutex): wait and hold per context, under PHORM_COMPILE_TIMINGS.
    static compile_timing::TimedMutex moduleStoreMutex_;
    static FlatMap<ISymbol, std::unique_ptr<PerModule>> moduleStore_;
    // Entries retireStoreEntry moved out, destroyed with the store at the last session's close.
    static std::vector<std::unique_ptr<PerModule>> retiredStore_;
    static std::vector<std::unique_ptr<SpecEntry>> retiredSpecs_;

    // Open CompileSessions. Changed only under sessionMutex_, which the last close also holds
    // while it destroys the store, so an open racing that close waits for an empty store rather
    // than sharing a dying one. Atomic so requireSession can read it without the lock.
    static std::mutex sessionMutex_;
    static std::atomic<int> openSessions_;
    // Throws when no session is open; `site` names the entry point that tried to create an entry.
    static void requireSession(const char* site);
};

// RAII handle on the module store's lifetime: see ModuleLoader::openSession. Held by each
// compile entry point for exactly its compile, and by a caller that compiles repeatedly and
// wants the imports kept warm between calls (the test harness, an LSP server).
struct CompileSession {
    CompileSession() { ModuleLoader::openSession(); }
    ~CompileSession() { ModuleLoader::closeSession(); }
    CompileSession(const CompileSession&) = delete;
    CompileSession& operator=(const CompileSession&) = delete;
};
