#include <transphorm/module_format.h>

#include <platphorm/flag_registry.h>   // kModuleCacheTag

#include <transphorm/executable_path.h>
#include <transphorm/ir_core.h>        // FunctionKind
#include <transphorm/phorm_flags.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// getCompilerHash folds ONLY the compiler binary. Flag-driven codegen
// differences (the SKIP_* pass gates, ssa-regalloc, omit-fp, max-opt-iter, ...)
// are keyed by the pmod FILENAME via the flag registry's moduleOutputOverrides
// (getModuleFilename) -- one complete, registry-sourced mechanism; a hand-kept
// list of flags here would miss some and let a toggled pmod be falsely reused.
// module-cache-tag: read by nothing; set, its value enters moduleOutputOverrides like any
// overridden ModuleOutput flag, so the run gets cache files of its own. For two compiler builds
// that would otherwise share the default files and discard each other's (bench/ab.phorm's exe= and
// root= arms), since the compiler hash is checked inside a file, not keyed into its name.
static Flag kModuleCacheTag{"module-cache-tag", FlagTier::Debug, CacheImpact::ModuleOutput, "",
    "a tag keyed into the module-cache file names, so a run with it keeps cache files of its own (two compiler builds A/Bed on one tree)"};

// Each FunctionKind bit and the IRFunctionEntry flag that carries it through a pmod.
struct FunctionKindEntryFlag {
    FunctionKind kind;
    uint16_t flag;
};
static const FunctionKindEntryFlag kFunctionKindEntryFlags[] = {
    {FunctionKind::Actor, kIRFunctionEntryFlag_Actor},
    {FunctionKind::Coroutine, kIRFunctionEntryFlag_Coroutine},
    {FunctionKind::Lambda, kIRFunctionEntryFlag_Lambda},
    {FunctionKind::Closure, kIRFunctionEntryFlag_Closure},
    {FunctionKind::FrameDtor, kIRFunctionEntryFlag_FrameDtor},
};

uint16_t entryFlagsOfKind(FunctionKind kind) {
    uint16_t flags = 0;
    uint16_t carried = 0;
    for (const FunctionKindEntryFlag& e : kFunctionKindEntryFlags) {
        carried |= static_cast<uint16_t>(e.kind);
        if (hasKind(kind, e.kind)) flags |= e.flag;
    }
    if (static_cast<uint16_t>(kind) & ~carried)
        throw std::logic_error("entryFlagsOfKind: FunctionKind " + std::to_string(static_cast<uint16_t>(kind)) +
                               " has a bit no IRFunctionEntry flag carries");
    return flags;
}

FunctionKind kindOfEntryFlags(uint16_t flags) {
    FunctionKind kind = FunctionKind::Regular;
    for (const FunctionKindEntryFlag& e : kFunctionKindEntryFlags)
        if (flags & e.flag) kind = kind | e.kind;
    return kind;
}

static std::string g_compilerHashExe;           // empty: the running executable
static std::atomic<bool> g_compilerHashComputed{false};

void setCompilerHashExecutable(const std::string& exe) {
    if (g_compilerHashComputed.load())
        throw std::logic_error("setCompilerHashExecutable: the compiler hash was already computed");
    if (!std::ifstream(exe, std::ios::binary))
        throw std::runtime_error("setCompilerHashExecutable: cannot read '" + exe + "'");
    g_compilerHashExe = exe;
}

// Every byte, eight at a time over four independent lanes, so the 18 MB compiler binary is a few
// milliseconds rather than one serial FNV chain (byte-at-a-time FNV-1a over the binary, read
// through istreambuf_iterator, cost every process ~45 ms -- most of a warm compile). Each lane is
// FNV-1a over 64-bit words; the lanes, the tail and the length are folded at the end. Any change
// to any byte changes it, which is all a cache key needs.
uint64_t hashSource(const char* data, size_t length) {
    constexpr uint64_t kPrime = 1099511628211ULL;
    uint64_t lane[4] = {14695981039346656037ULL, 0x9E3779B97F4A7C15ULL,
                        0xC2B2AE3D27D4EB4FULL, 0x165667B19E3779F9ULL};
    size_t i = 0;
    for (; i + 32 <= length; i += 32) {
        for (int k = 0; k < 4; ++k) {
            uint64_t w;
            std::memcpy(&w, data + i + 8 * k, 8);
            lane[k] = (lane[k] ^ w) * kPrime;
        }
    }
    uint64_t h = static_cast<uint64_t>(length);
    for (int k = 0; k < 4; ++k) h = (h ^ lane[k]) * kPrime;
    for (; i < length; ++i) h = (h ^ static_cast<uint8_t>(data[i])) * kPrime;
    return h;
}

uint64_t getCompilerHash() {
    static uint64_t hash = [] {
        g_compilerHashComputed.store(true);
        const std::filesystem::path exePath =
            g_compilerHashExe.empty() ? executablePath() : std::filesystem::path(g_compilerHashExe);
        if (exePath.empty()) return uint64_t(0);

        // Over the compiler binary itself: a rebuilt compiler invalidates every cached pmod.
        // Flag-driven codegen variation is keyed by the pmod filename and settingsHash
        // (build_settings.h), not here. Read in one call into a buffer of the file's size.
        std::ifstream file(exePath, std::ios::binary | std::ios::ate);
        if (!file) return uint64_t(0);
        const std::streamsize size = file.tellg();
        if (size <= 0) return uint64_t(0);
        std::vector<char> data(static_cast<size_t>(size));
        file.seekg(0);
        if (!file.read(data.data(), size)) return uint64_t(0);
        return hashSource(data.data(), data.size());
    }();
    return hash;
}
