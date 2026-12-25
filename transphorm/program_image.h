#pragma once
// ProgramImage: everything a compiled program needs to RUN, and nothing the compiler needs to
// build it. The JIT produces it; the run owns it; an AOT object is its serialization.

#include <platphorm/foreign_bind.h>
#include <platphorm/image_run.h>   // runShutdownStep, for the interpreter's own shutdown

#include <transphorm/code_image.h>
#include <transphorm/global_block.h>
#include <transphorm/ISymbol.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Native code address range -> function name, for every function this image's code holds.
// Registered while the image is alive, so the one process-wide lookup (crash reports, the
// allocation tracker) searches exactly the images that still own code.
struct ImageSymbols {
    ImageSymbols();
    ~ImageSymbols();
    ImageSymbols(const ImageSymbols&) = delete;
    ImageSymbols& operator=(const ImageSymbols&) = delete;

    // Written from emit workers (Loop B), so it locks.
    void add(const void* code, size_t size, const char* name);
    // The function containing `addr` and the offset into it, or null.
    const char* find(const void* addr, long long* outOffset) const;
    // Byte size of the function starting exactly at `code`, or 0.
    size_t codeSize(const void* code) const;

    struct Range {
        uintptr_t end;
        std::string name;
    };
    mutable std::mutex mutex_;
    std::map<uintptr_t, Range> ranges_;
};

// The process-wide lookup over every live image. Installed as the runtime's JIT symbol hook.
const char* imageSymbolLookup(void* addr, long long* outOffset);

struct IR;
struct Function;
struct CallableInfo;
// The functions an image runs around main, in run order (see ImageEntries): imported modules
// first in dependency order, the program's own last, exit and fini reversed. The one source for
// a JIT image's entry points and an AOT object's entries table.
struct ImageEntryFunctions {
    Function* main = nullptr;
    bool mainAcceptsArgs = false;
    std::vector<Function*> init;
    std::vector<Function*> thaw;
    std::vector<Function*> entry;
    std::vector<Function*> exit;
    std::vector<Function*> fini;
};
ImageEntryFunctions imageEntryFunctions(const IR& ir);

// The global block a run starts from: every imported module's 0-based block at its base
// (CompileContext::importBase), then the program's own at importedTotalSize, each holding its
// initial bytes, and zeros elsewhere (.bss). A function-pointer global keeps its initial bytes:
// its value is a funcId, which only the run's dispatch table gives a meaning.
GlobalBlock initialGlobalBlock(const IR& ir);

// One module's per-thread teardown: its `__tls_dtor` funcId and its slice's base in the
// per-thread block. tlsDestructors lists them in registration order, dependencies first.
struct TlsDestructor {
    uint32_t funcId;
    size_t   base;
};
std::vector<TlsDestructor> tlsDestructors(IR& ir);

// Writes each function-pointer global's funcId into `block` (initialGlobalBlock's layout),
// resolved against this program's registry: a dependency's block carries its own Runtime's
// funcIds, which mean nothing here. `onTarget` sees each target before it is stamped. A static
// library is skipped: its block is its archive's, stamped there. Only globals at `from` in the
// block or past it are stamped: 0 for a new block, its old size for one that has just grown.
void stampFunctionPointerGlobals(IR& ir, GlobalBlock& block, size_t from,
                                 const std::function<void(const CallableInfo&)>& onTarget);

struct ProgramImage;
// Run a complete image (ImageEntries::complete) to the end, with nothing but the image, through
// phorm_run_image (image_run.h) -- the order an AOT executable's startup runs too. Returns
// main's value.
int64_t runProgramImage(ProgramImage& image, const std::vector<std::string>& args);

// Native entry points in the order the run calls them. `complete` means every one of them (and
// every other function) is native, so the run reads these and never the IR -- the case in which
// a JIT run releases the IR. Each list: imported modules first in
// dependency order, the program's own last, except exit and fini, which run in reverse.
struct ImageEntries {
    bool complete = false;
    void* main = nullptr;
    bool mainAcceptsArgs = false;
    std::vector<void*> init;
    std::vector<void*> thaw;
    std::vector<void*> entry;
    std::vector<void*> exit;
    std::vector<void*> fini;
    // The per-thread block and each module's teardown of it (tlsDestructors), which the image's
    // start registers in place of an earlier run's -- as an AOT image's entries carry them.
    uint64_t tlsBlockSize = 0;
    std::vector<PhormImageTlsDtor> tlsDtors;
};

// The data half: the global block (every imported module's block, then the program's own) and
// the read-only data, at the addresses the native code was emitted against. The Interpreter
// builds them from the IR and reads them in place.
struct ImageData {
    GlobalBlock globals;             // .data/.bss
    int64_t globalsBase = 0;
    size_t ownGlobalsBase = 0;       // where the program's own block starts in `globals`
    std::vector<char> rodata;        // .rodata
    int64_t rodataBase = 0;
    // Global slots that hold a rodata pointer (globals byte offset -> rodata byte offset),
    // re-baked when the rodata buffer relocates.
    struct RodataReloc { size_t slotOffset; size_t rodataOffset; };
    std::vector<RodataReloc> rodataPtrRelocs;
};

struct ProgramImage {
    CodeCache code;             // executable pages: every compiled function, trampoline and stub
    JitFunctionTable dispatch;  // funcId -> entry; its base is baked into `code`
    ImageData data;
    ImageSymbols symbols;
    ImageEntries entries;
    ImageCallableSlots callableSlots;   // filled from the registry when the image completes
};
