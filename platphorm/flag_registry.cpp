#include <platphorm/flag_registry.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

// ---- name derivation --------------------------------------------------------

std::string flagEnvName(const std::string& canonical) {
    std::string e = "PHORM_";
    for (char c : canonical)
        e += (c == '-') ? '_'
                        : static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return e;
}

// FNV-1a, 64-bit: `s` folded into `h`.
static constexpr uint64_t kFnvOffset = 1469598103934665603ull;
static uint64_t fnvMix(uint64_t h, const std::string& s) {
    for (char c : s) { h ^= static_cast<unsigned char>(c); h *= 1099511628211ull; }
    return h;
}

uint64_t flagNameHash(const std::string& canonical) { return fnvMix(kFnvOffset, canonical); }

// ---- variant helpers --------------------------------------------------------

static std::string renderVariant(const std::variant<bool, int, std::string>& v) {
    if (const bool* p = std::get_if<bool>(&v)) return *p ? "true" : "false";
    if (const int* p = std::get_if<int>(&v))   return std::to_string(*p);
    return std::get<std::string>(v);
}

// ---- Flag -------------------------------------------------------------------

void Flag::refuseIfFrozen() const {
    if (frozenBy_)
        throw std::runtime_error("flag '" + canonical_ + "' cannot change in-process: " + frozenBy_);
}

void Flag::freeze(const char* why) { frozenBy_ = why; }

void Flag::resetToDefault() {
    refuseIfFrozen();
    value_ = default_;
    overridden_ = false;
}

void Flag::setFromString(const std::string& s) {
    refuseIfFrozen();
    overridden_ = true;  // env/CLI now owns the value; an opt default won't rebake over it
    // The alternative is fixed by the default; assign the SAME one so the type
    // never changes. Bool rule: present -> true unless 0/false/off/no.
    if (std::holds_alternative<bool>(default_))
        value_ = !(s == "0" || s == "false" || s == "off" || s == "no");
    else if (std::holds_alternative<int>(default_))
        value_ = std::atoi(s.c_str());
    else
        value_ = s;
}

void Flag::reload() {
    if (const char* v = std::getenv(envName_.c_str())) setFromString(v);
    else resetToDefault();
}

bool Flag::asBool() const {
    if (!FlagRegistry::instance().initialized()) {
        std::fprintf(stderr, "[flagreg] READ-BEFORE-INIT '%s'\n", canonical_.c_str()); std::fflush(stderr);
        throw std::runtime_error("flag '" + canonical_ + "' read before FlagRegistry::init()");
    }
    if (!std::holds_alternative<bool>(value_))
        throw std::runtime_error("flag '" + canonical_ + "' is not a bool flag");
    return std::get<bool>(value_);
}

int Flag::asInt() const {
    if (!FlagRegistry::instance().initialized()) {
        std::fprintf(stderr, "[flagreg] READ-BEFORE-INIT '%s'\n", canonical_.c_str()); std::fflush(stderr);
        throw std::runtime_error("flag '" + canonical_ + "' read before FlagRegistry::init()");
    }
    if (!std::holds_alternative<int>(value_))
        throw std::runtime_error("flag '" + canonical_ + "' is not an int flag");
    return std::get<int>(value_);
}

const std::string& Flag::asStr() const {
    if (!FlagRegistry::instance().initialized()) {
        std::fprintf(stderr, "[flagreg] READ-BEFORE-INIT '%s'\n", canonical_.c_str()); std::fflush(stderr);
        throw std::runtime_error("flag '" + canonical_ + "' read before FlagRegistry::init()");
    }
    if (!std::holds_alternative<std::string>(value_))
        throw std::runtime_error("flag '" + canonical_ + "' is not a string flag");
    return std::get<std::string>(value_);
}

std::string Flag::currentString() const { return renderVariant(value_); }
std::string Flag::defaultString() const { return renderVariant(default_); }

// Opt-aware bool default ctor: value_ starts false (un-leveled). The opt-level
// value is computed on demand by valueAtOptLevel(optLevel) -- NOT baked into a
// process-global value (that raced concurrent compiles at differing levels). An env/CLI
// override still wins via valueAtOptLevel's overridden_ check.
Flag::Flag(const char* canonical, FlagTier tier, CacheImpact cache,
           bool (*optDefault)(int), const char* desc)
    : value_(false), default_(false),
      canonical_(canonical), desc_(desc), tier_(tier), cache_(cache),
      optDefault_(optDefault) {
    envName_ = flagEnvName(canonical_);
    FlagRegistry::instance().add(this);
}

bool Flag::keysModuleCache() const {
    return overridden_ && (optDefault_ != nullptr || value_ != default_);
}

// ---- FlagRegistry -----------------------------------------------------------

FlagRegistry& FlagRegistry::instance() {
    static FlagRegistry reg;
    return reg;
}

void FlagRegistry::add(Flag* f) {
    for (char c : f->canonical())
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-'))
            throw std::runtime_error("flag canonical name '" + f->canonical() +
                                     "' is not lowercase letters, digits and '-'");
    if (byCanonical_.count(f->canonical())) {
        std::fprintf(stderr, "[flagreg] DUP CANONICAL '%s'\n", f->canonical().c_str()); std::fflush(stderr);
        throw std::runtime_error("duplicate flag canonical name '" + f->canonical() + "'");
    }
    if (byEnvName_.count(f->envName())) {
        std::fprintf(stderr, "[flagreg] DUP ENVNAME '%s' (canonical '%s')\n",
                     f->envName().c_str(), f->canonical().c_str()); std::fflush(stderr);
        throw std::runtime_error("duplicate flag env name '" + f->envName() + "'");
    }
    flags_.push_back(f);
    byCanonical_[f->canonical()] = f;
    byEnvName_[f->envName()]     = f;
}

Flag* FlagRegistry::find(const std::string& canonical) const {
    auto it = byCanonical_.find(canonical);
    return it == byCanonical_.end() ? nullptr : it->second;
}

void FlagRegistry::applyOne(const std::string& name, const char* value) {
    // `define` is a repeatable pseudo-flag: the base registry just RECORDS the raw
    // spec (dependency-free; no transphorm types here). transphorm's
    // ComptimeDefineRegistry replays rawDefines() and does the literal->type
    // inference. This is the single choke point for CLI --flag / --flags,
    // config-file lines, and PHORM_FLAGS; --define direct tokens funnel here too
    // (see applyDirectFlag).
    if (name == "define") {
        if (value) rawDefines_.emplace_back(value);
        else std::fprintf(stderr, "phorm: --define needs NAME[=value]\n");
        return;
    }
    Flag* f = find(name);
    if (!f) {
        if (isForeign(name)) return;   // the compiler's, not carried here
        std::fprintf(stderr, "phorm: unknown flag '%s'\n", name.c_str());
        return;
    }
    if (value == nullptr) {
        if (f->isBool()) f->setFromString("1");           // bare -> presence-true
        else std::fprintf(stderr, "phorm: flag '%s' needs a value (NAME=value)\n", name.c_str());
    } else {
        f->setFromString(value);
    }
}

bool containsAnyListed(const std::string& commaList, const char* text) {
    size_t at = 0;
    while (at <= commaList.size()) {
        const size_t comma = std::min(commaList.find(',', at), commaList.size());
        if (comma > at && std::strstr(text, commaList.substr(at, comma - at).c_str()) != nullptr) return true;
        at = comma + 1;
    }
    return false;
}

bool isExactlyListed(const std::string& commaList, const char* text) {
    const size_t len = std::strlen(text);
    size_t at = 0;
    while (at <= commaList.size()) {
        const size_t comma = std::min(commaList.find(',', at), commaList.size());
        if (comma > at && comma - at == len && commaList.compare(at, len, text) == 0) return true;
        at = comma + 1;
    }
    return false;
}

void FlagRegistry::applySpec(const std::string& spec) {
    size_t start = 0;
    while (true) {
        size_t comma = spec.find(',', start);
        std::string entry = spec.substr(start, comma == std::string::npos
                                                   ? std::string::npos : comma - start);
        if (!entry.empty()) {
            size_t eq = entry.find('=');                  // first '=' only
            if (eq == std::string::npos) applyOne(entry, nullptr);
            else applyOne(entry.substr(0, eq), entry.c_str() + eq + 1);
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
}

// One line of `in` into `line` without its '\n': false at the end of the file. Stdio rather than
// a stream, so the registry -- which every image links -- brings no iostreams or locale into it.
static bool readLine(std::FILE* in, std::string& line) {
    line.clear();
    char buf[256];
    while (std::fgets(buf, sizeof(buf), in)) {
        line += buf;
        if (!line.empty() && line.back() == '\n') {
            line.pop_back();
            return true;
        }
    }
    return !line.empty();
}

void FlagRegistry::applyConfigFile(const std::string& path) {
    std::FILE* in = std::fopen(path.c_str(), "rb");
    if (!in)
        throw std::runtime_error("config file not found: '" + path + "'");
    struct Close { std::FILE* f; ~Close() { std::fclose(f); } } close{in};
    std::string line;
    while (readLine(in, line)) {
        // Trim trailing CR (CRLF files) + surrounding whitespace, then leading.
        while (!line.empty() &&
               (line.back() == '\r' || line.back() == ' ' || line.back() == '\t'))
            line.pop_back();
        size_t s = 0;
        while (s < line.size() && (line[s] == ' ' || line[s] == '\t')) ++s;
        if (s) line.erase(0, s);
        if (line.empty() || line[0] == '#') continue;        // blank / comment
        if (line.rfind("--", 0) == 0) line.erase(0, 2);       // tolerate a leading '--'
        applySpec(line);                                      // same grammar as the CLI
    }
}

bool FlagRegistry::applyDirectFlag(const std::string& tok, const char* nextArg,
                                   bool& consumedNext) {
    consumedNext = false;
    if (tok.rfind("--", 0) != 0) return false;
    std::string body = tok.substr(2);
    size_t eq = body.find('=');
    std::string name = (eq == std::string::npos) ? body : body.substr(0, eq);
    // `--define=NAME[=value]` / `--define NAME[=value]` -> the define registry.
    if (name == "define") {
        std::string spec;
        if (eq != std::string::npos) spec = body.substr(eq + 1);
        else if (nextArg) { spec = nextArg; consumedNext = true; }
        else { std::fprintf(stderr, "phorm: --define needs NAME[=value]\n"); return true; }
        applyOne("define", spec.c_str());
        return true;
    }
    Flag* f = find(name);
    if (!f) return false;                                    // caller passes it through
    if (eq != std::string::npos) {                           // --name=value
        f->setFromString(body.substr(eq + 1));
    } else if (f->isBool()) {                                // --name -> presence-true
        f->setFromString("1");
    } else if (nextArg) {                                    // --name value (non-bool)
        f->setFromString(nextArg);
        consumedNext = true;
    } else {
        std::fprintf(stderr, "phorm: flag '%s' needs a value (--%s value)\n",
                     name.c_str(), name.c_str());
    }
    return true;
}

// The one registry-level flag: a path to a file of NAME=value flag lines, applied
// BEFORE the command line so the CLI wins. Unlike pass flags (declared next to the
// code that reads them), this one is consumed by init() itself. RuntimeOnly -- the
// PATH doesn't change emitted bytes; the flags it expands into each carry their own
// CacheImpact.
static Flag kConfig{"config", FlagTier::Stable, CacheImpact::RuntimeOnly, "",
                    "read NAME=value flag lines from <path> before the command "
                    "line (CLI overrides; '#' comments and blank lines ignored)"};

void FlagRegistry::applyEnvironment() {
    if (const char* agg = std::getenv("PHORM_FLAGS")) applySpec(agg);
    for (Flag* f : flags_)
        if (const char* v = std::getenv(f->envName().c_str()))
            f->setFromString(v);
}

void FlagRegistry::applyConfigLayer() {
    const std::string cfg = kConfig.currentString();
    if (cfg.empty()) return;
    try {
        applyConfigFile(cfg);
    } catch (...) {
        initialized_ = true;
        throw;
    }
}

void FlagRegistry::initFromEnvironment() {
    applyEnvironment();
    applyConfigLayer();
    initialized_ = true;
}

std::vector<char*> FlagRegistry::init(int argc, char** argv) {
    // Precedence layers, low to high. Env first (PHORM_FLAGS, then each
    // PHORM_NAME) so the command line below overrides it.
    applyEnvironment();

    // Config-file layer (env < config < CLI). Resolve the path from --config on
    // the command line -- pre-scanned HERE so the file's flags land BEFORE the CLI
    // walk below overrides them -- or from PHORM_CONFIG (already loaded into kConfig
    // by the env loop). currentString() reads the value without the not-yet-set
    // initialized_ guard. Then expand the file (missing path -> throw).
    // STOPS AT THE FIRST OPERAND, exactly as the CLI walk below does, and for exactly
    // the reason stated there: a program's own arguments are not ours to eat. Run to
    // the end of argv, it would grab a SCRIPT's own `--config <file>` and parse it as
    // a phorm flag file.
    for (int j = 1; j < argc; ++j) {
        std::string a = argv[j];
        if (!a.empty() && a[0] != '-') break;         // first operand -> stop
        if (a == "--config") { if (j + 1 < argc) kConfig.setFromString(argv[++j]); }
        else if (a.rfind("--config=", 0) == 0) kConfig.setFromString(a.substr(9));
    }
    applyConfigLayer();

    // Command line: --flags (aggregate) then --flag (individual). Consume only
    // our tokens; pass every other arg through; stop at the first operand (a
    // non-dash arg = the script / test filter) so a program's own args are never
    // eaten.
    std::vector<char*> residual;
    residual.push_back(argv[0]);
    bool wantList = false, wantHidden = false;

    auto specOf = [&](const std::string& a, size_t tokLen, int& i) -> const char* {
        if (a.size() > tokLen && a[tokLen] == '=') return argv[i] + tokLen + 1;  // --flag=spec
        if (i + 1 < argc) return argv[++i];                                      // --flag spec
        return nullptr;
    };

    int i = 1;
    for (; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--list-flags")        { wantList = true; continue; }
        if (a == "--list-flags-hidden") { wantList = true; wantHidden = true; continue; }
        if (a == "--config")            { if (i + 1 < argc) ++i; continue; }  // path read in the pre-scan
        if (a.rfind("--config=", 0) == 0) continue;                            // idem
        if (a == "--flag" || a.rfind("--flag=", 0) == 0) {
            if (const char* s = specOf(a, 6, i)) applySpec(s);
            else std::fprintf(stderr, "phorm: --flag needs a NAME[=value]\n");
            continue;
        }
        if (a == "--flags" || a.rfind("--flags=", 0) == 0) {
            if (const char* s = specOf(a, 7, i)) applySpec(s);
            else std::fprintf(stderr, "phorm: --flags needs a,b=2,...\n");
            continue;
        }
        // Direct per-flag token: --NAME / --NAME=value / (non-bool) --NAME value.
        // Runs after the reserved --flag/--flags/--config tokens above; an unknown
        // --X returns false and falls through to the residual passthrough.
        if (a.rfind("--", 0) == 0) {
            bool consumed = false;
            const char* next = (i + 1 < argc) ? argv[i + 1] : nullptr;
            if (applyDirectFlag(a, next, consumed)) { if (consumed) ++i; continue; }
        }
        if (!a.empty() && a[0] != '-') {              // first operand -> stop
            for (; i < argc; ++i) residual.push_back(argv[i]);
            break;
        }
        residual.push_back(argv[i]);                  // another tool's option
    }

    initialized_ = true;
    if (wantList) { listFlags(stdout, wantHidden); std::exit(0); }
    return residual;
}

void FlagRegistry::setForeignFlagNames(const uint64_t* sortedHashes, size_t count) {
    foreignHashes_ = sortedHashes;
    foreignCount_ = count;
}

bool FlagRegistry::isForeign(const std::string& canonical) const {
    return std::binary_search(foreignHashes_, foreignHashes_ + foreignCount_,
                              flagNameHash(canonical));
}

void FlagRegistry::validateEnv(bool asError) const {
#if defined(_WIN32)
    char** env = _environ;
#else
    extern char** environ;
    char** env = environ;
#endif
    if (!env) return;
    for (; *env; ++env) {
        std::string e = *env;
        size_t eq = e.find('=');
        std::string name = (eq == std::string::npos) ? e : e.substr(0, eq);
        if (name.rfind("PHORM_", 0) != 0) continue;   // not flag-shaped
        if (name == "PHORM_FLAGS")        continue;   // the aggregate
        if (byEnvName_.count(name))       continue;   // a known flag
        // The compiler's, not carried here: the env name back to its canonical name, exact
        // because a canonical name is lowercase letters, digits and '-' (add).
        std::string canonical;
        for (size_t c = 6; c < name.size(); ++c)
            canonical += name[c] == '_' ? '-' : static_cast<char>(std::tolower(static_cast<unsigned char>(name[c])));
        if (isForeign(canonical))         continue;
        if (asError)
            throw std::runtime_error("unknown flag env var '" + name + "'");
        std::fprintf(stderr, "phorm: warning: unknown flag env var '%s'\n", name.c_str());
    }
}

bool keyedByModuleName(const Flag& f) {
    // `opt-level`: getModuleFilename's O1./O2. prefix (folding it in as well would rename
    // every cached pmod, `O2.array.pmod` -> `O2.fXXXXXXXX.array.pmod`). `isa` and
    // `vector-width`: its target component, which names what they RESOLVE to (a forced
    // level and a detected one with the same extras share it).
    const std::string& c = f.canonical();
    return c == "opt-level" || c == "isa" || c == "vector-width";
}

uint64_t FlagRegistry::moduleCacheFingerprint() const {
    // FNV-1a over "canonical=value;" of the ModuleOutput flags that key the cache
    // (Flag::keysModuleCache), in canonical order. An opt-aware flag keys on being
    // overridden, NOT on isDefault: the fingerprint is computed both when a pmod is
    // written and (earlier, at parse-time, with a stale registry opt level) when it
    // is looked up, so an opt-aware default's isDefault would disagree between the
    // two and mis-name the pmod. A fixed default has no such dependence, so a flag
    // overridden TO it keys nothing: it builds what the unset flag builds. Returns 0
    // when nothing keys -> the baseline config keeps the plain filenames.
    // The flags the pmod NAME keys by its own components are left out
    // (keyedByModuleName), so no fact is keyed twice.
    std::vector<const Flag*> mods;
    for (const Flag* f : flags_)
        if (f->isModuleOutput() && f->keysModuleCache() && !keyedByModuleName(*f)) mods.push_back(f);
    // Baseline (no overridden ModuleOutput flag AND no comptime define) keeps
    // today's filenames so existing pmods stay valid.
    if (mods.empty() && rawDefines_.empty()) return 0;
    std::sort(mods.begin(), mods.end(),
              [](const Flag* a, const Flag* b) { return a->canonical() < b->canonical(); });
    uint64_t h = kFnvOffset;
    auto mix = [&](const std::string& s) { h = fnvMix(h, s); };
    for (const Flag* f : mods) { mix(f->canonical()); mix("="); mix(f->currentString()); mix(";"); }
    // Comptime `define=` specs (--define / config lines) change what
    // `#if (#defined(X))` compiles, so a define-toggled build must NOT reuse a
    // pmod whose body was produced under a different define set. Fold the raw
    // specs (in collected order = config < CLI, deterministic) into the key.
    // Empty for a normal build, so baseline filenames are unchanged.
    if (!rawDefines_.empty()) {
        mix("|D|");
        for (const std::string& d : rawDefines_) { mix(d); mix(";"); }
    }
    return h;
}

// Set AND not at its default: `PHORM_FORCE_RECOMPILE=0` states the flag is off, and treating
// the mere presence of the variable as "on" recompiled every module for it.
bool FlagRegistry::anyForcesRecompile() const {
    for (const Flag* f : flags_)
        if (f->isForcesRecompile() && f->isOverridden() && !f->isDefault()) return true;
    return false;
}

// The flag's CACHE class, as one word for the listing.
//
// It is printed because the listing is the only machine-readable description of
// the flag set, and a consumer comparing two runs has to know which overrides
// could have changed the emitted code. Without it, `modules-path` (RuntimeOnly,
// and set by essentially every invocation) is indistinguishable from a codegen
// flag, so "are these two runs the same configuration?" cannot be answered from
// the listing alone -- which is exactly what bench/results_db.phorm needs in
// order to record an override without over-reporting a difference.
static const char* cacheImpactName(CacheImpact c) {
    switch (c) {
        case CacheImpact::ModuleOutput:    return "ModuleOutput";
        case CacheImpact::ForcesRecompile: return "ForcesRecompile";
        case CacheImpact::RuntimeOnly:     return "RuntimeOnly";
    }
    throw std::runtime_error("cacheImpactName: unhandled CacheImpact");
}

void FlagRegistry::listFlags(std::FILE* out, bool hidden) const {
    static const FlagTier order[] = { FlagTier::Stable, FlagTier::Internal,
                                      FlagTier::Debug,  FlagTier::Tuning };
    static const char* names[]    = { "Stable", "Internal", "Debug", "Tuning" };
    std::vector<const Flag*> sorted(flags_.begin(), flags_.end());
    std::sort(sorted.begin(), sorted.end(),
              [](const Flag* a, const Flag* b) { return a->canonical() < b->canonical(); });
    for (size_t t = 0; t < 4; ++t) {
        if (order[t] != FlagTier::Stable && !hidden) continue;  // hidden tiers need --list-flags-hidden
        bool header = false;
        for (const Flag* f : sorted) {
            if (f->tier() != order[t]) continue;
            if (!header) { std::fprintf(out, "%s:\n", names[t]); header = true; }
            // The cache class goes AFTER `[default ...]` on purpose: existing
            // readers anchor on `= ` and `[default ` and stop at the `]`, so a
            // field appended past that point extends the line without moving
            // anything they already parse.
            std::fprintf(out, "  --flag %s (%s)  = %s  [default %s]  [%s]  %s\n",
                         f->canonical().c_str(), f->envName().c_str(),
                         f->currentString().c_str(), f->defaultString().c_str(),
                         cacheImpactName(f->cacheImpact()), f->description().c_str());
        }
    }
}

// ---- FlagOverride (scoped test override) ------------------------------------

FlagOverride::FlagOverride(const std::string& canonical, const std::string& value)
    : flag_(FlagRegistry::instance().find(canonical)) {
    if (!flag_)
        throw std::runtime_error("FlagOverride: unknown flag '" + canonical + "'");
    prev_ = flag_->currentString();   // round-trips via setFromString (bool/int/string)
    prevOverridden_ = flag_->isOverridden();
    flag_->setFromString(value);
}

FlagOverride::~FlagOverride() {
    if (prevOverridden_) {
        flag_->setFromString(prev_);   // was already explicitly set -> keep it overridden
    } else {
        // Flag was pristine before this override. resetToDefault clears the
        // overridden_ bit (setFromString would leave it set), so a ModuleOutput
        // flag's moduleCacheFingerprint() returns to 0 and pmod filenames don't
        // gain a phantom fingerprint that conflicts with already-registered
        // modules. Restores the (base) default value too.
        flag_->resetToDefault();
    }
}

