#include <platphorm/tls_runtime.h>

#include <platphorm/noinline.h>
#include <platphorm/runtime_callbacks.h>   // getRuntimeCallbacks (interpreter dtor dispatch)
#include <platphorm/runtime_helpers.h>     // phorm_get_jit_dispatch_table

#include <vector>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>          // std::call_once for the one-time slot reservation
#include <stdexcept>
#include <string>

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>          // __readgsqword
#endif

extern "C" {
int64_t phorm_tls_slot_disp_value = 0;
int64_t phorm_preempt_slot_disp_value[PHORM_PREEMPT_SLOTS] = {0, 0, 0};
}

// The slot as a thread-local of this image. On SysV it is THE slot: an executable places it in
// static TLS, at the one offset reserveSlot measures. In a shared library (both platforms) it is
// the slot too, reached by the library's TLS entries (aot_image.cpp) by name -- on SysV through a
// TLS descriptor, since the loader may place it in dynamic TLS at a per-thread offset; on Win64
// through the module's implicit TLS, since a host may have no TlsAlloc slot below 64 left for the
// TEB form (Excel opening an add-in from its command line handed out 65). Named, not file-local,
// for those entries.
//
// gcc on MinGW has no native thread_local: it emulates every one (emutls, a per-thread heap copy
// reached through a call), so a library's entry, which names the variable's offset in the
// module's TLS template (SECREL), would find no such variable. There the two are native TLS,
// defined below in assembly, and this file reaches them the way the loader lays them out: the
// thread's block for this module (the TEB's TLS array, gs:[0x58], at the module's _tls_index)
// plus the variable's offset from _tls_start, which the MinGW CRT puts first in the template
// (section .tls; _tls_end is in .tls$ZZZ, and `.tls$PHORM` sorts between them).
#if defined(_WIN32) && defined(__GNUC__) && !defined(__clang__)
__asm__(".section .tls$PHORM,\"dw\"\n"
        "\t.balign 8\n"
        "\t.globl phorm_tls_block_slot\n"
        "phorm_tls_block_slot:\n"
        "\t.quad 0\n"
        "\t.globl phorm_preempt_slots\n"
        "phorm_preempt_slots:\n"
        "\t.quad 0\n"
        "\t.quad 0\n"
        "\t.quad 0\n"
        "\t.text\n");
// Their places in the TLS template (not any thread's copy).
extern "C" char phorm_tls_block_slot[];
extern "C" char phorm_preempt_slots[];
extern "C" char _tls_start;
extern "C" unsigned long _tls_index;

// This thread's copy of the template byte `at`.
static char* thisThreadsTls(const char* at) {
    char** blocks = reinterpret_cast<char**>(__readgsqword(0x58));
    return blocks[_tls_index] + (at - &_tls_start);
}
static void*& tlsBlockSlot() { return *reinterpret_cast<void**>(thisThreadsTls(phorm_tls_block_slot)); }
static int64_t* preemptSlots() { return reinterpret_cast<int64_t*>(thisThreadsTls(phorm_preempt_slots)); }
#else
extern "C" {
thread_local void* phorm_tls_block_slot = nullptr;
}
// The preemption slots (tls_runtime.h), the same way.
extern "C" {
thread_local int64_t phorm_preempt_slots[PHORM_PREEMPT_SLOTS] = {0, 0, 0};
}
#ifdef _WIN32
static void*& tlsBlockSlot() { return phorm_tls_block_slot; }
static int64_t* preemptSlots() { return phorm_preempt_slots; }
#endif
#endif

namespace {

// Set by a shared library, where the slots are its own thread-locals rather than a process
// constant displacement: nothing may then bake one (phorm_tls_slot_disp refuses).
std::atomic<bool> g_slotOffsetVaries{false};

// The TCB slot's displacement lives in phorm_tls_slot_disp_value (above this namespace).
//
// Readiness is a SEPARATE flag, not a sentinel value in there: on SysV a valid
// displacement is NEGATIVE (initial-exec thread-locals sit below the thread
// pointer -- measured -32 on this toolchain), so the obvious `-1` / `< 0`
// "unset" test rejects a perfectly good slot.
std::atomic<bool> g_slotReady{false};

// What THIS thread's block was actually allocated with. Distinct from
// g_blockSize (the program-wide required size), because the two can diverge
// while the size is still being finalized -- see ensureBlockForThisThread.
thread_local size_t t_allocatedSize = 0;

// Total bytes in a thread's block. Published by the compile once it has laid
// out every module's TLS segment.
std::atomic<size_t> g_blockSize{0};

#ifdef _WIN32

// TEB offset of the first 64 TLS slots. Undocumented but stable; verified
// against TlsSetValue at startup rather than trusted.
constexpr int32_t kTebTlsSlotsBase = 0x1480;

DWORD g_tlsIndex = TLS_OUT_OF_INDEXES;

// A shared library's slot is its thread-local (above); anything else's is the TEB slot.
void* readSlot() {
    if (g_slotOffsetVaries.load(std::memory_order_relaxed)) return tlsBlockSlot();
    return reinterpret_cast<void*>(__readgsqword(static_cast<unsigned long>(phorm_tls_slot_disp_value)));
}

void writeSlot(void* p) {
    if (g_slotOffsetVaries.load(std::memory_order_relaxed)) {
        tlsBlockSlot() = p;
        return;
    }
    TlsSetValue(g_tlsIndex, p);
}

void reserveSlot() {
    if (g_tlsIndex != TLS_OUT_OF_INDEXES) return;
    g_tlsIndex = TlsAlloc();
    if (g_tlsIndex == TLS_OUT_OF_INDEXES)
        throw std::runtime_error("phorm_tls_init_process: TlsAlloc failed");

    // HARD ERROR, not a fallback. Slots at or past 64 live in the TEB's
    // expansion array behind a pointer -- reaching one needs a load through
    // that pointer, a different addressing shape from the absolute
    // gs:[disp] form the JIT emits. Quietly changing the lowering here is
    // exactly the class of bug that would surface as a wild read much later.
    if (g_tlsIndex >= 64) {
        const DWORD bad = g_tlsIndex;      // report the index, not the sentinel
        TlsFree(g_tlsIndex);
        g_tlsIndex = TLS_OUT_OF_INDEXES;
        throw std::runtime_error(
            "phorm_tls_init_process: TlsAlloc returned index "
            + std::to_string(bad) + " (>= 64). Phorm's TLS lowering "
            "addresses the first 64 TEB slots directly; the expansion array "
            "needs a different addressing form that is not implemented.");
    }
    phorm_tls_slot_disp_value = kTebTlsSlotsBase + 8 * static_cast<int32_t>(g_tlsIndex);
}

#else

// In an executable, phorm_tls_block_slot is an initial-exec/local-exec thread_local: the
// linker places it at a link-time-constant negative offset from the thread pointer, and fs:[0]
// holds the thread pointer itself (the x86-64 TLS ABI's self-slot). Measuring the difference
// once at startup gives the JIT the same displacement the compiler used, without hard-coding a
// layout.
void* threadPointer() {
    void* tp = nullptr;
    __asm__ __volatile__("mov %%fs:0, %0" : "=r"(tp));
    return tp;
}

void* readSlot() { return phorm_tls_block_slot; }
void writeSlot(void* p) { phorm_tls_block_slot = p; }

void reserveSlot() {
    intptr_t off = reinterpret_cast<intptr_t>(&phorm_tls_block_slot)
                 - reinterpret_cast<intptr_t>(threadPointer());
    if (off < INT32_MIN || off > INT32_MAX)
        throw std::runtime_error("phorm_tls_init_process: thread-local offset "
                                 "does not fit a disp32");
    phorm_tls_slot_disp_value = static_cast<int32_t>(off);
}

#endif

// Read the slot through the SEGMENT-RELATIVE form the JIT will use and compare
// against what the platform API says. This is the one check that catches a
// wrong displacement while it is still a startup failure rather than a wild
// pointer inside emitted code.
void verifySlotDisp() {
    void* const magic = reinterpret_cast<void*>(static_cast<uintptr_t>(0x5048'4F52'4D54'4C53ULL));
    void* const saved = readSlot();
    writeSlot(magic);
#ifdef _WIN32
    void* seen = reinterpret_cast<void*>(__readgsqword(static_cast<unsigned long>(phorm_tls_slot_disp_value)));
#else
    void* seen = *reinterpret_cast<void**>(
        reinterpret_cast<char*>(threadPointer()) + phorm_tls_slot_disp_value);
#endif
    writeSlot(saved);
    if (seen != magic) {
        throw std::runtime_error(
            "phorm_tls_init_process: TCB slot self-check failed at disp "
            + std::to_string(phorm_tls_slot_disp_value) + " -- the segment-relative read did "
            "not observe what the platform API wrote. The JIT would bake this "
            "displacement into every threadlocal access.");
    }
}

void freeBlock(void* p) {
    if (p) std::free(p);
}

// One module's per-thread teardown: its synthesized `__tls_dtor` and the base
// of its slice of the block. The running program's list: replaced at the start
// of each run (phorm_tls_clear_dtors), since one process can run several
// programs -- conphorm does -- and a funcId means something only in the dispatch
// table of the program that registered it. Locked, because a thread can exit
// while another run is being set up.
struct TlsDtorEntry { unsigned int funcId; size_t base; };
std::vector<TlsDtorEntry> g_dtors;
std::mutex g_dtorsMutex;

// Run every registered module's teardown over THIS thread's block, in reverse
// registration order. ONE path: the dispatch table, which a JIT-off run now
// publishes as trampolines, so there is no second engine to branch on. An entry
// that does not resolve is a BROKEN INVARIANT, not a case to skip -- a module
// with no cleanup-needing threadlocal synthesizes no __tls_dtor and never
// registers here, so anything in g_dtors must have a body to call. Skipping it
// silently would leak every threadlocal in that module with no diagnostic.
void runThreadDtors(char* block) {
    if (!block) return;
    std::vector<TlsDtorEntry> dtors;
    {
        std::lock_guard<std::mutex> lock(g_dtorsMutex);
        dtors = g_dtors;
    }
    for (size_t i = dtors.size(); i-- > 0; ) {
        const TlsDtorEntry& e = dtors[i];
        void* seg = block + e.base;
        void* fn = phorm_jit_dispatch_entry(e.funcId);
        DISPATCH_TRACE("tls_dtor", fn != nullptr);
        if (!fn) {
            throw std::runtime_error(
                "phorm TLS teardown: __tls_dtor funcId " + std::to_string(e.funcId) +
                " has no dispatch entry -- registered threadlocals would leak");
        }
        reinterpret_cast<void(*)(void*)>(fn)(seg);
    }
}

// Reserve + self-check the TCB slot exactly once, on whichever thread asks
// first. Lazy rather than ordered: the JIT needs the displacement at LOWERING
// time, which on SysV happens BEFORE the interpreter arms the runtime (on
// Win64 the order is the other way round, so an init-order dependency here
// would fail on Linux only). The displacement is a process constant that has
// nothing to do with how big the block is, so there is no reason for it to
// wait on the block size being known.
std::once_flag g_slotOnce;

// The preemption slots' displacements, reserved once (phorm_preempt_slots_reserve).
int32_t g_preemptDisp[PHORM_PREEMPT_SLOTS] = {0, 0, 0};
std::atomic<bool> g_preemptReady{false};
std::once_flag g_preemptOnce;

#ifdef _WIN32
DWORD g_preemptIndex[PHORM_PREEMPT_SLOTS] = {TLS_OUT_OF_INDEXES, TLS_OUT_OF_INDEXES, TLS_OUT_OF_INDEXES};

void reservePreemptSlot(int slot) {
    const DWORD idx = TlsAlloc();
    if (idx == TLS_OUT_OF_INDEXES)
        throw std::runtime_error("phorm_preempt_slots_reserve: TlsAlloc failed");
    // The same hard error as the block slot's: past 64 the slot lives behind a pointer, an
    // addressing shape the check's gs:[disp32] cannot reach.
    if (idx >= 64) {
        TlsFree(idx);
        throw std::runtime_error("phorm_preempt_slots_reserve: TlsAlloc returned index "
                                 + std::to_string(idx) + " (>= 64), which gs:[disp32] cannot address");
    }
    g_preemptIndex[slot] = idx;
    g_preemptDisp[slot] = kTebTlsSlotsBase + 8 * static_cast<int32_t>(idx);
}

// As readSlot: a shared library's slots are its thread-locals.
int64_t readPreemptSlot(int slot) {
    if (g_slotOffsetVaries.load(std::memory_order_relaxed)) return preemptSlots()[slot];
    return static_cast<int64_t>(__readgsqword(static_cast<unsigned long>(g_preemptDisp[slot])));
}
void writePreemptSlot(int slot, int64_t v) {
    if (g_slotOffsetVaries.load(std::memory_order_relaxed)) {
        preemptSlots()[slot] = v;
        return;
    }
    __writegsqword(static_cast<unsigned long>(g_preemptDisp[slot]), static_cast<unsigned __int64>(v));
}
// What the platform API sees in the slot, for the self-check.
int64_t apiReadPreemptSlot(int slot) {
    return static_cast<int64_t>(reinterpret_cast<intptr_t>(TlsGetValue(g_preemptIndex[slot])));
}
void apiWritePreemptSlot(int slot, int64_t v) {
    TlsSetValue(g_preemptIndex[slot], reinterpret_cast<void*>(static_cast<intptr_t>(v)));
}
#else
void reservePreemptSlot(int slot) {
    intptr_t off = reinterpret_cast<intptr_t>(&phorm_preempt_slots[slot])
                 - reinterpret_cast<intptr_t>(threadPointer());
    if (off < INT32_MIN || off > INT32_MAX)
        throw std::runtime_error("phorm_preempt_slots_reserve: thread-local offset does not fit a disp32");
    g_preemptDisp[slot] = static_cast<int32_t>(off);
}
int64_t readPreemptSlot(int slot) { return phorm_preempt_slots[slot]; }
void writePreemptSlot(int slot, int64_t v) { phorm_preempt_slots[slot] = v; }
int64_t apiReadPreemptSlot(int slot) {
    return *reinterpret_cast<int64_t*>(reinterpret_cast<char*>(threadPointer()) + g_preemptDisp[slot]);
}
void apiWritePreemptSlot(int slot, int64_t v) { phorm_preempt_slots[slot] = v; }
#endif

// The block slot's discipline: write through one path, read through the other, throw on a
// mismatch -- here the platform API's write against the segment-relative read the JIT bakes.
void verifyPreemptSlot(int slot) {
    const int64_t magic = static_cast<int64_t>(0x5048'4F52'4D50'5245ULL);
    const int64_t saved = readPreemptSlot(slot);
    apiWritePreemptSlot(slot, magic);
    const int64_t seen = readPreemptSlot(slot);
    apiWritePreemptSlot(slot, saved);
    if (seen != magic || apiReadPreemptSlot(slot) != saved) {
        throw std::runtime_error("phorm_preempt_slots_reserve: preemption slot " + std::to_string(slot)
                                 + " self-check failed at disp " + std::to_string(g_preemptDisp[slot]));
    }
}

void ensureSlot() {
    std::call_once(g_slotOnce, []{
        // A shared library's slot is its own thread-local, with no one displacement to reserve:
        // its code reaches the slot through the library's TLS entry instead.
        if (!g_slotOffsetVaries.load()) {
            reserveSlot();
            verifySlotDisp();   // throws, naming the disp, if the read disagrees
        }
        g_slotReady.store(true, std::memory_order_release);
    });
}

}  // namespace

extern "C" {

// Bring THIS thread's block up to the current size. Idempotent, and the single
// place a block is ever allocated.
//
// The size is only final once the compile has laid out every module's TLS
// segment, and that can happen in stages (arming at 20 bytes, then at 33).
// Splitting "record the size" from "allocate the block" across two entry points
// would let those two disagree: a second arm bumps the recorded size but skips
// the allocation because a block already exists, while the setter skips the
// re-arm because the size already matches. The thread would hold a block
// smaller than everything else believes, and every variable past the old end
// would read heap garbage -- for a lazy-init guard byte, "already constructed",
// so the initializer never runs. Tracking what THIS thread actually allocated
// is what makes the two agree.
void ensureBlockForThisThread() {
    size_t want = g_blockSize.load(std::memory_order_acquire);
    if (!want || want <= t_allocatedSize) return;
    // Sizes only ever grow, and growth happens during compilation, before any
    // Phorm code has run on this thread -- so discarding the old contents here
    // is safe. It would NOT be if a size could grow after a threadlocal had
    // been written.
    freeBlock(readSlot());
    writeSlot(std::calloc(1, want));
    t_allocatedSize = want;
}

void phorm_tls_set_block_size(size_t blockSize) {
    ensureSlot();
    size_t prev = g_blockSize.load(std::memory_order_relaxed);
    if (blockSize > prev) g_blockSize.store(blockSize, std::memory_order_release);
    ensureBlockForThisThread();
}

void phorm_tls_init_process(size_t blockSize) {
    phorm_tls_set_block_size(blockSize);
}

void phorm_tls_thread_enter() {
    // Gate on the SIZE, not on the slot: a zero-size block means the program
    // declared no threadlocals and there is nothing to give this thread. If
    // there IS a block to give, reserve the slot here rather than assume some
    // earlier phase already did.
    size_t sz = g_blockSize.load(std::memory_order_acquire);
    if (!sz) return;
    ensureSlot();
    // Do NOT rely on "first TLS_ADDR allocates": a fiber that has not touched
    // a threadlocal yet must still find a valid block after spawn entry. A
    // fresh thread starts with t_allocatedSize == 0, so this always allocates.
    ensureBlockForThisThread();
}

void phorm_tls_thread_exit() {
    if (!g_slotReady.load(std::memory_order_acquire)) return;
    void* block = readSlot();
    // Destructors FIRST, then the free -- and both on this thread, while its
    // execution context is still alive. The dtor walk is Phorm code; there is
    // nothing to run it on once the fiber machinery is gone.
    runThreadDtors(static_cast<char*>(block));
    freeBlock(block);
    writeSlot(nullptr);
    t_allocatedSize = 0;
}

void phorm_tls_release_block(void* block) {
    if (!block) return;
    if (g_slotReady.load(std::memory_order_acquire) && block == readSlot()) {
        writeSlot(nullptr);
        t_allocatedSize = 0;
    }
    freeBlock(block);
}

void phorm_tls_clear_dtors() {
    std::lock_guard<std::mutex> lock(g_dtorsMutex);
    g_dtors.clear();
}

void phorm_tls_register_dtor(unsigned int funcId, size_t base) {
    std::lock_guard<std::mutex> lock(g_dtorsMutex);
    for (const auto& e : g_dtors)
        if (e.funcId == funcId && e.base == base) return;   // idempotent
    g_dtors.push_back({funcId, base});
}

void* phorm_tls_block() {
    // No slot reserved means no threadlocal was ever lowered, so there is
    // genuinely no block -- do NOT reserve one just to answer the question.
    if (!g_slotReady.load(std::memory_order_acquire)) return nullptr;
    return readSlot();
}

void phorm_tls_slot_offset_varies() { g_slotOffsetVaries.store(true); }

bool phorm_tls_slot_offset_is_constant() { return !g_slotOffsetVaries.load(); }

int32_t phorm_tls_slot_disp() {
    ensureSlot();      // the JIT can ask before anything else has run
    return static_cast<int32_t>(phorm_tls_slot_disp_value);   // reserveSlot keeps it a disp32
}

size_t phorm_tls_block_size() { return g_blockSize.load(std::memory_order_acquire); }

}  // extern "C"

void phorm_preempt_slots_reserve() {
    std::call_once(g_preemptOnce, []{
        // As the block slot's (ensureSlot): a shared library's slots are its own thread-locals,
        // with no one displacement to reserve, and its checks reach them through
        // phorm_library_preempt_slots. The runtime reads and writes them as thread-locals.
        if (g_slotOffsetVaries.load()) {
            g_preemptReady.store(true, std::memory_order_release);
            return;
        }
        for (int s = 0; s < PHORM_PREEMPT_SLOTS; ++s) {
            reservePreemptSlot(s);
            verifyPreemptSlot(s);
            phorm_preempt_slot_disp_value[s] = g_preemptDisp[s];
        }
        g_preemptReady.store(true, std::memory_order_release);
    });
}

void phorm_tls_reserve_slots() {
    ensureSlot();
    phorm_preempt_slots_reserve();
}

int32_t phorm_preempt_slot_disp(int slot) {
    phorm_preempt_slots_reserve();
    if (g_slotOffsetVaries.load())
        throw std::logic_error("phorm_preempt_slot_disp: in a shared library a preemption slot's offset "
                               "differs per thread, so no code can bake one");
    return g_preemptDisp[slot];
}

PHORM_NOINLINE int64_t phorm_preempt_slot_read(int slot) {
    if (!g_preemptReady.load(std::memory_order_acquire))
        throw std::logic_error("phorm_preempt_slot_read: the preemption slots are not reserved");
    return readPreemptSlot(slot);
}

PHORM_NOINLINE void phorm_preempt_slot_write(int slot, int64_t value) {
    if (!g_preemptReady.load(std::memory_order_acquire))
        throw std::logic_error("phorm_preempt_slot_write: the preemption slots are not reserved");
    writePreemptSlot(slot, value);
}

PHORM_NOINLINE int64_t* phorm_preempt_slot_addr(int slot) {
    if (!g_preemptReady.load(std::memory_order_acquire))
        throw std::logic_error("phorm_preempt_slot_addr: the preemption slots are not reserved");
#if defined(_WIN32)
    if (g_slotOffsetVaries.load(std::memory_order_relaxed)) return &preemptSlots()[slot];
    // The TEB's own address (NT_TIB::Self) plus the slot's displacement: the gs:[disp] the
    // accessors read.
    return reinterpret_cast<int64_t*>(__readgsqword(0x30) + static_cast<uint64_t>(g_preemptDisp[slot]));
#else
    return &phorm_preempt_slots[slot];
#endif
}
