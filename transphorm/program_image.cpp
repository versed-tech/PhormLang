#include <transphorm/program_image.h>

#include <platphorm/flag_registry.h>   // Flag: perf-map
#include <platphorm/image_run.h>

#include <transphorm/callable_registry.h>   // resolveCallName: a function-pointer global's target
#include <transphorm/compile_context.h>
#include <transphorm/ir_core.h>
#include <transphorm/target_isa.h>   // targetIsa().level: the level the image runs at
#include <transphorm/type_registry.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>   // getpid: the perf map's file name
#endif

static Flag kPerfMap{"perf-map", FlagTier::Stable, CacheImpact::RuntimeOnly, false,
                     "Linux: write /tmp/perf-<pid>.map, so perf names the JIT's functions"};

// THE PERF MAP: one "START SIZE NAME" line (hex, no 0x) per JIT function, in the file perf
// looks for beside a process's anonymous executable memory. Without it a profile of JIT code
// is one block of unnamed addresses. Written from ImageSymbols::add, the one place every JIT
// function is named (crash reports read the same ranges), and flushed per line, so a server
// killed mid-run still leaves a complete map.
static void perfMapAdd(uintptr_t start, size_t size, const std::string& name) {
    static const bool on = kPerfMap.asBool();
    if (!on) return;
#ifdef _WIN32
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "perf-map: perf maps are a Linux convention; nothing written on Windows\n");
    }
    (void)start; (void)size; (void)name;
#else
    static std::mutex m;
    static FILE* f = [] {
        char path[64];
        std::snprintf(path, sizeof(path), "/tmp/perf-%d.map", static_cast<int>(getpid()));
        FILE* out = std::fopen(path, "w");
        if (!out) std::fprintf(stderr, "perf-map: cannot write %s\n", path);
        return out;
    }();
    if (!f) return;
    std::lock_guard<std::mutex> lk(m);
    std::fprintf(f, "%llx %zx %s\n", static_cast<unsigned long long>(start), size, name.c_str());
    std::fflush(f);
#endif
}

// The images alive in this process. A program can compile and run another while its own image
// is live, so the lookup searches all of them rather than one "current" image.
static std::mutex g_liveImagesMutex;
static std::vector<const ImageSymbols*>& liveImages() {
    static auto* s = new std::vector<const ImageSymbols*>();   // never destroyed: lookups run late
    return *s;
}

ImageSymbols::ImageSymbols() {
    std::lock_guard<std::mutex> lk(g_liveImagesMutex);
    liveImages().push_back(this);
}

ImageSymbols::~ImageSymbols() {
    std::lock_guard<std::mutex> lk(g_liveImagesMutex);
    auto& v = liveImages();
    v.erase(std::remove(v.begin(), v.end(), this), v.end());
}

void ImageSymbols::add(const void* code, size_t size, const char* name) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto start = reinterpret_cast<uintptr_t>(code);
    Range& r = ranges_[start];
    r = Range{start + size, std::string(name ? name : "")};
    perfMapAdd(start, size, r.name);
}

// try_lock, not lock: the lookup runs inside the crash handler, where the crashing thread may
// hold the mutex. A contended lookup answers "unknown" rather than deadlocking the report.
const char* ImageSymbols::find(const void* addr, long long* outOffset) const {
    std::unique_lock<std::mutex> lk(mutex_, std::try_to_lock);
    if (!lk.owns_lock()) return nullptr;
    auto a = reinterpret_cast<uintptr_t>(addr);
    auto it = ranges_.upper_bound(a);
    if (it == ranges_.begin()) return nullptr;
    --it;
    if (a >= it->second.end) return nullptr;
    if (outOffset) *outOffset = static_cast<long long>(a - it->first);
    return it->second.name.c_str();
}

size_t ImageSymbols::codeSize(const void* code) const {
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = ranges_.find(reinterpret_cast<uintptr_t>(code));
    return it == ranges_.end() ? 0 : it->second.end - it->first;
}

ImageEntryFunctions imageEntryFunctions(const IR& ir) {
    ImageEntryFunctions f;
    auto add = [](std::vector<Function*>& out, Function* fn) { if (fn) out.push_back(fn); };
    f.main = ir.mainFunction;
    f.mainAcceptsArgs = ir.mainAcceptsArgs;
    for (Function* fn : ir.depInitFunctions) add(f.init, fn);
    add(f.init, ir.initFunction);
    for (Function* fn : ir.depThawFunctions) add(f.thaw, fn);
    add(f.thaw, ir.thawFunction);
    for (Function* fn : ir.depEntryFunctions) add(f.entry, fn);
    add(f.entry, ir.entryFunction);
    add(f.exit, ir.exitFunction);
    for (auto it = ir.depExitFunctions.rbegin(); it != ir.depExitFunctions.rend(); ++it) add(f.exit, *it);
    add(f.fini, ir.finiFunction);
    for (auto it = ir.depFiniFunctions.rbegin(); it != ir.depFiniFunctions.rend(); ++it) add(f.fini, *it);
    return f;
}

GlobalBlock initialGlobalBlock(const IR& ir) {
    const CompileContext& ctx = ir.ctx;
    const size_t ownBase = ctx.importedTotalSize;
    const size_t total = ownBase + ir.globals.totalSize;
    GlobalBlock block(total, 0);
    for (const auto& [mod, seg] : ctx.importedGlobals) {
        auto bit = ctx.importBase.find(mod);
        if (bit == ctx.importBase.end() || seg.initialData.empty()) continue;
        const size_t base = bit->second;
        if (base < total)
            std::memcpy(block.data() + base, seg.initialData.data(),
                        std::min(seg.initialData.size(), total - base));
    }
    if (!ir.globals.initialData.empty())
        std::memcpy(block.data() + ownBase, ir.globals.initialData.data(),
                    std::min(ir.globals.totalSize, ir.globals.initialData.size()));
    return block;
}

std::vector<TlsDestructor> tlsDestructors(IR& ir) {
    // Each module's __tls_dtor by ROLE -- the program's own (IR::tlsDtorFunction) and each imported
    // module's, served into depTlsDtorFunctions with its module recorded -- never by name. A name
    // lookup cannot tell them apart: the program's unqualified `__tls_dtor` can resolve to a
    // dependency's, which then runs twice, once against the program's own slice of the block.
    // The funcId is the callable's in THIS program's registry, not one carried across the import
    // (funcIds are assigned per program build). A module without a cleanup-needing threadlocal
    // synthesizes no __tls_dtor and has no entry.
    std::vector<TlsDestructor> out;
    auto add = [&](const Function& f, size_t base) {
        if (!f.callable || f.callable->funcId == UINT32_MAX)
            throw std::logic_error(std::string("tlsDestructors: '") + f.name.c_str() +
                                   "' has no funcId to be called by at thread exit");
        out.push_back({f.callable->funcId, base});
    };
    // Deps first (served leaves-first), own last, so thread exit's reverse walk tears the consumer
    // down before its dependencies -- the same order the language uses everywhere else.
    for (const Function* f : ir.depTlsDtorFunctions) {
        auto home = ir.depHookModule.find(f);
        if (home == ir.depHookModule.end())
            throw std::logic_error("tlsDestructors: a served __tls_dtor records no module");
        auto base = ir.ctx.tlsBase.find(home->second);
        if (base == ir.ctx.tlsBase.end())
            throw std::logic_error(std::string("tlsDestructors: module '") + home->second.c_str() +
                                   "' has a __tls_dtor but no slice of the per-thread block");
        add(*f, base->second);
    }
    if (ir.tlsDtorFunction) add(*ir.tlsDtorFunction, ir.ctx.importedTlsTotalSize);
    return out;
}

void stampFunctionPointerGlobals(IR& ir, GlobalBlock& block, size_t from,
                                 const std::function<void(const CallableInfo&)>& onTarget) {
    // An own global sits at importedTotalSize + offset, an imported
    // one at importBase[mod] + offset.
    auto stamp = [&](const std::vector<GlobalVariable>& vars, size_t base) {
        for (const auto& gv : vars) {
            if (gv.externInitName.empty() || !gv.type || !ir.types.isCallable(gv.type)) continue;
            if (base + gv.offset < from) continue;
            const CallableInfo* target = ir.callables.resolveCallName(gv.externInitName);
            if (!target)
                throw std::runtime_error(std::string("function-pointer global '") + gv.name.c_str() +
                                         "': initializer '" + gv.externInitName.c_str() +
                                         "' names no callable");
            onTarget(*target);
            // An extern's funcId is stored even when its symbol did NOT resolve (its `from`
            // library is absent on this platform): an indirect call through it then fails
            // cleanly -- interp CALL_INDIRECT throws "failed to resolve extern symbol", native
            // code hits the entries[funcId] trap -- instead of jumping to entries[0]/null.
            const int64_t funcId =
                target->funcId != UINT32_MAX ? static_cast<int64_t>(target->funcId) : -1;
            if (funcId >= 0 && base + gv.offset + sizeof(int64_t) <= block.size())
                std::memcpy(&block[base + gv.offset], &funcId, sizeof(int64_t));
        }
    };
    stamp(ir.globals.variables, ir.ctx.importedTotalSize);
    for (const auto& [mod, seg] : ir.ctx.importedGlobals) {
        if (ir.ctx.isStaticLibrary(mod)) continue;
        auto bit = ir.ctx.importBase.find(mod);
        if (bit != ir.ctx.importBase.end()) stamp(seg.variables, bit->second);
    }
}

int64_t runProgramImage(ProgramImage& image, const std::vector<std::string>& args) {
    const ImageEntries& e = image.entries;
    if (!e.complete || !e.main)
        throw std::runtime_error("runProgramImage: the image is not complete (some entry is not native)");
    PhormImageEntries view{};
    view.main = e.main;
    view.mainAcceptsArgs = e.mainAcceptsArgs ? 1 : 0;
    view.init = e.init.data();   view.initCount = e.init.size();
    view.thaw = e.thaw.data();   view.thawCount = e.thaw.size();
    view.entry = e.entry.data(); view.entryCount = e.entry.size();
    view.exit = e.exit.data();   view.exitCount = e.exit.size();
    view.fini = e.fini.data();   view.finiCount = e.fini.size();
    view.tlsBlockSize = e.tlsBlockSize;
    view.tlsDtors = e.tlsDtors.data();   view.tlsDtorCount = e.tlsDtors.size();
    view.isaLevel = static_cast<uint64_t>(targetIsa().level);

    // argv backs main's char** and must outlive the call.
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const auto& s : args) argv.push_back(s.c_str());
    return phorm_run_image(view, static_cast<int>(argv.size()), argv.data());
}

const char* imageSymbolLookup(void* addr, long long* outOffset) {
    std::unique_lock<std::mutex> lk(g_liveImagesMutex, std::try_to_lock);
    if (!lk.owns_lock()) return nullptr;
    for (const ImageSymbols* s : liveImages())
        if (const char* name = s->find(addr, outOffset)) return name;
    return nullptr;
}
