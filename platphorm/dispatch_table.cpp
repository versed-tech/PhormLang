// The process's JIT dispatch table (runtime_helpers.h): funcId -> entry, read by every subsystem
// that dispatches a funcId at run time, and the frame destructors registered beside it. An object
// of its own so that an image, which publishes its table at startup, links nothing else of the
// runtime's helpers for it.

#include <platphorm/phorm_trace.h>     // getCurrentThreadId (dispatch-publish-trace)
#include <platphorm/runtime_flags.h>   // kDispatchPublishTrace
#include <platphorm/runtime_helpers.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>   // std::size
#include <unordered_map>

// Shared JIT dispatch table (see runtime_helpers.h). One pointer, read
// by every subsystem that dispatches a funcId at runtime.
static void** g_jit_dispatch_table = nullptr;
// Entry count for the table above. Carried alongside the base (rather than as a
// second setter) so the two can never drift: a bounds-checked write into the
// table needs both, and the only thing worse than no bound is a stale one.
static uint32_t g_jit_dispatch_count = 0;

extern "C" void phorm_set_jit_dispatch_table(void** table, uint32_t count) {
    static const bool trace = kDispatchPublishTrace.asBool();
    if (trace) {
        std::fprintf(stderr, "[dispatch-publish] t%lu %p(%u) -> %p(%u)\n", getCurrentThreadId(),
            (void*)g_jit_dispatch_table, g_jit_dispatch_count, (void*)table, table ? count : 0);
    }
    g_jit_dispatch_table = table;
    g_jit_dispatch_count = table ? count : 0;
}

extern "C" void** phorm_get_jit_dispatch_table() {
    return g_jit_dispatch_table;
}

// Installed as the dispatch-table entry for a late-bound NATIVE whose address
// has not been supplied. The slot
// is reserved at registration but stays empty until the bind runs, and the
// window between the two is real: a GL entry point cannot be resolved before a
// context exists. It is ALSO where a slot lands when the address resolved to
// null -- wglGetProcAddress returns null for an extension the driver lacks, and
// a program that binds it without checking must get a diagnostic rather than a
// jump to address 0.
//
// Lives here rather than beside the table builder because both engines need it:
// the JIT seeds it into the slot, and the registry restores it on a null bind.
//
// Aborts for the same reason phorm_unresolved_extern_trap does, and not by
// preference: it is reached FROM emitted code, and a C++ throw propagating back
// through JIT frames is not something the emitter's unwind data promises. The
// interpreter's NATIVE arm throws properly instead (op_registry.cpp), so the
// diagnosable path is the one tests can drive.
extern "C" void phorm_unbound_foreign_trap() {
    std::fprintf(stderr,
        "[FFI] fatal: called a foreign function pointer with no address. Its "
        "dispatch slot was reserved at compile time, but nothing bound it -- or "
        "it was bound to null, which is what a failed symbol lookup returns.\n");
    std::fflush(stderr);
    std::abort();
}

// Fill one dispatch-table slot at runtime, for a late-bound foreign function.
// The slot must already exist --
// the table is sized when it is built and its base is baked into emitted code,
// so this NEVER grows it. Returns false when there is no live table (a run with
// the JIT disabled, where the interpreter reads CallableInfo::nativeFunc
// instead) or when funcId is out of range.
// Read one dispatch-table slot: the native entry point for a funcId, which is
// what a C caller needs in order to call a Phorm function. Bounds-checked
// against the published count, so a stale or out-of-range id reads null rather
// than off the end of the table.
extern "C" void* phorm_get_jit_dispatch_entry(uint32_t funcId) {
    if (!g_jit_dispatch_table) return nullptr;
    if (funcId >= g_jit_dispatch_count) return nullptr;
    return g_jit_dispatch_table[funcId];
}

// Bounds-checked READ, the counterpart of the bind below. A JIT-off run
// publishes a trampoline table too, so the table is ALWAYS the dispatch path:
// indexed raw, an out-of-range funcId would be undefined behaviour, and a
// caller needs to tell "no entry" from "past the end" to say which invariant
// broke.
extern "C" void* phorm_jit_dispatch_entry(uint32_t funcId) {
    if (!g_jit_dispatch_table) return nullptr;
    if (funcId >= g_jit_dispatch_count) return nullptr;
    return g_jit_dispatch_table[funcId];
}

extern "C" bool phorm_bind_jit_dispatch_entry(uint32_t funcId, void* addr) {
    if (!g_jit_dispatch_table) return false;
    if (funcId >= g_jit_dispatch_count) return false;
    g_jit_dispatch_table[funcId] = addr;
    return true;
}

// Grow the live dispatch table.
//
// The table's owner supplies the growth, because the storage lives with it; this
// side only knows the published base and count. What makes growing SAFE is that
// the storage has a stable base (StableSlotArray): emitted code bakes the base
// AND, at every direct call, a base + funcId*8 SLOT address, so a reallocating
// container would dangle all of them at once. Growth here commits more pages
// behind the same base and republishes only the count.
static JitDispatchGrowFn g_jit_dispatch_grow = nullptr;

extern "C" void phorm_set_jit_dispatch_grower(JitDispatchGrowFn fn) {
    g_jit_dispatch_grow = fn;
}

extern "C" bool phorm_grow_jit_dispatch_table(uint32_t newCount) {
    if (newCount <= g_jit_dispatch_count) return true;   // already covers it
    if (!g_jit_dispatch_grow) return false;              // no live table (interpreter-only run)
    g_jit_dispatch_grow(newCount);
    // Report against the REPUBLISHED count rather than assuming the grower
    // succeeded: the caller is about to write into the slot.
    return newCount <= g_jit_dispatch_count;
}

// Body funcId -> frame-destructor funcId. Populated by JitFunctionTable::
// buildFromIR which walks the IR for any function named __frame_dtor_<X>
// and registers (X.funcId, dtor.funcId) here. Read by phorm_coro_destroy
// and the actor death-cleanup paths to invoke the body's frame destructor
// when the handle is dropped while suspended (so locals don't leak).
// Cleared on shutdown / between conphorm test cases via phorm_clear_
// frame_dtor_map below -- same lifecycle as g_jit_dispatch_table.
static std::unordered_map<uint32_t, uint32_t> g_frame_dtor_map;

extern "C" void phorm_set_frame_dtor(uint32_t bodyFuncId, uint32_t dtorFuncId) {
    g_frame_dtor_map[bodyFuncId] = dtorFuncId;
}

extern "C" uint32_t phorm_get_frame_dtor(uint32_t bodyFuncId) {
    auto it = g_frame_dtor_map.find(bodyFuncId);
    return it == g_frame_dtor_map.end() ? UINT32_MAX : it->second;
}

extern "C" void phorm_clear_frame_dtor_map() {
    g_frame_dtor_map.clear();
}

static const RuntimeSymbol kDispatchTableSymbols[] = {
    PHORM_RUNTIME_SYMBOL(phorm_set_jit_dispatch_table),
};
static RuntimeSymbolList s_dispatchTableSymbols(kDispatchTableSymbols, std::size(kDispatchTableSymbols));
