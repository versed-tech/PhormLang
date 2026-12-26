#pragma once

// ============================================================================
// Flag registry -- typed, self-registering, dual-delivery compiler flags.
//
// A flag is a file-scope `static Flag k...{canonical, tier, cacheImpact, dflt,
// desc}` declared next to the code that reads it; its ctor self-registers into
// the process-wide FlagRegistry. One canonical name drives BOTH delivery forms:
// command line `--flag NAME[=v]` / `--flags a,b=2,...` and env `PHORM_NAME` /
// `PHORM_FLAGS`. Read via `if (!kFlag)` (bool) or kFlag.asInt() / kFlag.asStr().
//
// Lives in platphorm, the runtime layer that transphorm links, so every getenv
// site across the compiler and the runtime can reach it.
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

// Help-grouping + intent only (NOT semantics; the code decides what a flag does).
enum class FlagTier { Stable, Internal, Debug, Tuning };

// How a flag participates in the pmod cache key (locked decision 10). No default
// -- every flag must classify itself, so a codegen flag can never silently reuse
// a stale cached module (the pmod-cache trap).
enum class CacheImpact {
    ModuleOutput,    // changes emitted module bytes -> folded into the pmod key
    ForcesRecompile, // output identical but the pipeline must run when set (verify):
                     // pmods older than the recompile epoch are stale
                     // (ModuleLoader::isPmodFresh, recompile-since)
    RuntimeOnly,     // neither -> ignored for caching
};

class FlagRegistry;

// "skip-cse" -> "PHORM_SKIP_CSE". The canonical name is the part after PHORM_,
// lowercased + kebab-cased; this is the inverse.
std::string flagEnvName(const std::string& canonical);

// A canonical name's 64-bit FNV-1a hash: how an AOT image knows the compiler's flag names
// without carrying their text (setForeignFlagNames).
uint64_t flagNameHash(const std::string& canonical);

class Flag;
// Whether something else keys the module cache by `f` (the pmod name's opt prefix, the
// resolved target), so moduleOutputOverrides leaves it out.
bool keyedOutsideOverrides(const Flag& f);

// A narrowing flag's comma list of substrings (`spill-policy-fns`, `actor-reach-debug-fn`): does
// `text` contain one of them? An empty list matches nothing; a caller treating empty as "all"
// says so itself.
bool containsAnyListed(const std::string& commaList, const char* text);

// A narrowing flag's comma list of exact names (`inline-lifecycle-fn`, `cfg-debug-fn-exact`,
// `cfg-debug-tag`): is `text` one of them, whole? An empty list matches nothing; a caller
// treating empty as "all" says so itself.
bool isExactlyListed(const std::string& commaList, const char* text);

// One flag. Value held in a variant; the alternative (type) is inferred from the
// default literal and never changes. MUST be a file/namespace-scope static -- it
// self-registers at static-init and is configured by FlagRegistry::init() at the
// top of main(); a function-local static would register too late.
// A canonical name is lowercase letters, digits and '-' (add() refuses anything else), so
// its env name maps back to it exactly.
class Flag {
public:
    // T in {bool, int, std::string}. A string-literal default is accepted as
    // const char* and stored as std::string. Self-registers; a duplicate
    // canonical (or derived env) name throws.
    template <class T>
    Flag(const char* canonical, FlagTier tier, CacheImpact cache,
         T dflt, const char* desc);

    // Opt-aware bool default. When NOT overridden by env/CLI, the flag's value at
    // a given opt level is computed on demand by `optDefault(optLevel)` via
    // valueAtOptLevel -- there is NO process-global bake (it would race
    // concurrent compiles at differing levels). Used for frame-
    // pointer omission: framed at -O0, frameless at -O1/-O2. Note asBool() on an
    // opt-aware flag returns only the un-leveled default (false) / env override --
    // callers that need the opt-level value MUST use valueAtOptLevel.
    Flag(const char* canonical, FlagTier tier, CacheImpact cache,
         bool (*optDefault)(int optLevel), const char* desc);

    // Apply a delivered string value into the active alternative (the bool rule:
    // present -> true unless 0/false/off/no). Marks the flag overridden so an
    // opt-aware default no longer opt-derives over it (valueAtOptLevel returns the
    // override).
    void setFromString(const std::string& s);
    // Re-read THIS flag's env var (rare in-process toggle): set if present, else
    // reset to default.
    void reload();
    void resetToDefault();
    // Fix the value for the rest of the process: every later set (FlagOverride,
    // setFromString, reload, resetToDefault) throws, naming `why`. For a value resolved
    // once per process from its flags (TargetIsa's `isa` / `vector-width`), which an
    // in-process override would silently fail to reach.
    void freeze(const char* why);

    // Typed reads. Throw std::runtime_error on a tag mismatch (a "declared int,
    // read as bool" author bug fails loudly at the first read) AND on a read
    // before FlagRegistry::init() ran (a flag read from another static's
    // initializer). The hot sites hoist the value to a local, so the check is
    // not per-iteration.
    bool               asBool() const;
    int                asInt()  const;
    const std::string& asStr()  const;
    explicit operator bool() const { return asBool(); }

    // The value this flag WOULD resolve to at `optLevel`, honoring an env/CLI
    // override, WITHOUT mutating the process-global baked value_. This is the
    // primitive behind per-compile codegen-flag snapshots: an opt-aware flag
    // (omit-fp / tco) can be sampled for a specific compile's opt level so a
    // concurrent compile at a different level never changes what another
    // compile reads. Non-opt-aware flags ignore optLevel and return asBool().
    bool valueAtOptLevel(int optLevel) const {
        if (optDefault_ && !overridden_) return optDefault_(optLevel);
        return asBool();
    }

    // Metadata / introspection.
    const std::string& canonical()   const { return canonical_; }
    const std::string& envName()     const { return envName_; }   // "PHORM_..."
    const std::string& description() const { return desc_; }
    FlagTier           tier()        const { return tier_; }
    CacheImpact        cacheImpact() const { return cache_; }
    bool isBool()            const { return std::holds_alternative<bool>(default_); }
    bool isModuleOutput()    const { return cache_ == CacheImpact::ModuleOutput; }
    bool isForcesRecompile() const { return cache_ == CacheImpact::ForcesRecompile; }
    bool isDefault()         const { return value_ == default_; }
    // env/CLI explicitly set this flag. THIS is the pmod cache-key predicate, not
    // isDefault: it's a stable flag property, independent of the registry opt
    // level -- so an opt-aware flag (omit-fp) folds the SAME way whether the
    // fingerprint is computed at module write time or at the (earlier, parse-time,
    // opt-stale) lookup. isDefault for an opt-aware flag would differ between
    // those, mis-naming the pmod and loading the wrong (frameless) module.
    bool isOverridden()      const { return overridden_; }
    // Whether this flag keys the pmod cache (moduleOutputOverrides): overridden, and to a
    // value that can differ from the unset build's. A flag with a FIXED default set to that
    // default builds the same modules as one left unset, so it keys nothing (a config file
    // pinning `no-inline=0` shares the plain pmods). An opt-aware flag keys whenever it is
    // overridden, for the isOverridden reason above.
    bool keysModuleCache()   const;
    std::string currentString() const;   // value rendered for --list-flags
    std::string defaultString() const;

private:
    void refuseIfFrozen() const;
    std::variant<bool, int, std::string> value_, default_;
    std::string canonical_, envName_, desc_;
    FlagTier    tier_;
    CacheImpact cache_;
    bool        overridden_ = false;        // env/CLI set this -> opt default won't rebake
    bool      (*optDefault_)(int) = nullptr; // non-null: opt-aware bool default
    const char* frozenBy_ = nullptr;         // non-null: freeze()'s reason; every set throws
};

// Process-wide table of Flag* (the use-site statics) + the parse / precedence /
// validation / listing engine. Singleton via construct-on-first-use, so
// registration is static-init-order safe (no flag can register into an
// unconstructed registry, whatever order the TUs initialise in).
class FlagRegistry {
public:
    static FlagRegistry& instance();

    void add(Flag* f);   // ctor-time; duplicate canonical / env name -> throw

    // Parse argv: consume --flag / --flags / --list-flags[-hidden], apply the
    // precedence layers (PHORM_FLAGS < PHORM_NAME < --flags < --flag), and return
    // the residual argv (program name + the un-consumed args, stopping at the
    // first operand) for the caller's own parser. Call ONCE, first in main().
    std::vector<char*> init(int argc, char** argv);

    // An AOT image's init: the environment layers alone (PHORM_FLAGS < PHORM_NAME < the
    // PHORM_CONFIG file), since its command line is the program's. Links none of the
    // command-line parsing or the listing.
    void initFromEnvironment();

    void applySpec(const std::string& spec);              // "a,b=2,c=0"
    void applyOne(const std::string& name, const char* value);  // value==nullptr: bool presence

    // Read a flags file: one `NAME=value` per line (or an
    // aggregate `a,b=2` spec), '#' line-comments + blank lines skipped, a leading
    // '--' tolerated. Each line applies via applySpec, so the file uses the SAME
    // grammar as the command line. Missing file -> throw. Applied BEFORE the CLI
    // in init(), so the command line overrides it (env < config < CLI).
    void applyConfigFile(const std::string& path);

    // Apply a direct per-flag CLI token: `--NAME` (bool presence-true)
    // / `--NAME=value` / (non-bool) `--NAME value` taking `nextArg` as the value.
    // Returns false and applies nothing when NAME is not a registered flag, so the
    // caller passes the token through as another tool's option. Sets `consumedNext`
    // true when the following argv token was taken as the value.
    bool applyDirectFlag(const std::string& tok, const char* nextArg, bool& consumedNext);

    // Raw `define=` specs collected in the order seen (config < CLI). The base
    // registry does NOT type them -- it is dependency-free (no transphorm types).
    // The typed view is transphorm's ComptimeDefineRegistry (comptime_defines.h),
    // which replays these through its literal->BuiltinTypeId inference.
    const std::vector<std::string>& rawDefines() const { return rawDefines_; }
    void clearRawDefines() { rawDefines_.clear(); }       // tests

    void validateEnv(bool asError) const;                 // unknown PHORM_* -> warn/error
    void listFlags(std::FILE* out, bool hidden) const;  // grouped by tier

    // Every override that changes the code a module compiles to: "name=value" per ModuleOutput
    // flag that keys the module cache, sorted, then "define SPEC" per comptime define. Empty for
    // a run with none.
    std::vector<std::string> moduleOutputOverrides() const;
    bool     anyForcesRecompile() const;      // any ForcesRecompile flag set

    bool  initialized() const { return initialized_; }
    Flag* find(const std::string& canonical) const;
    // Every registered flag, in registration order.
    const std::vector<Flag*>& flags() const { return flags_; }

    // The flags this process does NOT carry but that are real: an AOT image links only the
    // runtime's flags (runtime_flags.h), and the compiler that built it hands it every flag's
    // name as flagNameHash values, sorted (PhormImageEntries::flagNameHashes) -- 8 bytes a name
    // and no text. A PHORM_FLAGS / config entry or a PHORM_ variable naming one of those is the
    // compiler's, skipped silently; a name in neither set is still reported, so a typo stays
    // loud. `sortedHashes` must outlive the registry (it is the image's data). Call before init.
    void setForeignFlagNames(const uint64_t* sortedHashes, size_t count);

    // NB: there is deliberately NO process-global opt level here. Opt-aware flags
    // (omit-fp / tco) are sampled per-compile via Flag::valueAtOptLevel, not baked
    // into a shared value -- a global bake would race concurrent compiles at
    // differing levels.

private:
    FlagRegistry() = default;
    // The environment layers both inits apply: PHORM_FLAGS, then each PHORM_NAME.
    void applyEnvironment();
    // The config-file layer both inits apply (kConfig's file, when one is named). A file that
    // cannot be read throws, and the run stops on it -- but its exit path still reads flags
    // (run-phases), so the registry is marked initialized first, answering from the layers
    // already applied, rather than throwing again and terminating the process.
    void applyConfigLayer();
    // Whether `canonical` is one of the foreign names (setForeignFlagNames).
    bool isForeign(const std::string& canonical) const;
    std::vector<Flag*> flags_;
    std::unordered_map<std::string, Flag*> byCanonical_;
    std::unordered_map<std::string, Flag*> byEnvName_;
    const uint64_t* foreignHashes_ = nullptr;   // setForeignFlagNames, sorted
    size_t          foreignCount_ = 0;
    std::vector<std::string> rawDefines_;   // untyped `define=` specs, in order
    bool initialized_ = false;
};

// Scoped programmatic override of a flag by canonical name, for tests that A/B a
// pass without env/CLI. Saves the prior value AND overridden state, and restores
// both on scope exit (exception-safe). Restoring the overridden bit matters for
// ModuleOutput flags: moduleOutputOverrides() keys on the overridden bit (for an
// opt-aware flag, the bit alone), so a scoped override that only restored the value would leave the flag
// permanently "overridden", poisoning every later pmod filename with a nonzero
// fingerprint (a module-registry double-registration cascade). Works across TUs
// even when the flag is a file-scope static next to its pass -- the registry
// resolves it by name. Throws if unknown.
class FlagOverride {
public:
    FlagOverride(const std::string& canonical, const std::string& value);
    ~FlagOverride();
    FlagOverride(const FlagOverride&) = delete;
    FlagOverride& operator=(const FlagOverride&) = delete;
private:
    Flag*       flag_;
    std::string prev_;
    bool        prevOverridden_;   // restore the overridden bit, not just the value
};

// ---- Flag templated ctor (defined here; needs FlagRegistry complete) --------
template <class T>
Flag::Flag(const char* canonical, FlagTier tier, CacheImpact cache,
           T dflt, const char* desc)
    : canonical_(canonical), desc_(desc), tier_(tier), cache_(cache) {
    if constexpr (std::is_same_v<std::decay_t<T>, const char*> ||
                  std::is_same_v<std::decay_t<T>, char*>) {
        value_   = std::string(dflt);
        default_ = std::string(dflt);
    } else {
        value_   = dflt;
        default_ = dflt;
    }
    envName_ = flagEnvName(canonical_);
    FlagRegistry::instance().add(this);
}
