// The callbacks other layers register with the runtime (runtime_helpers.h): the fatal-shutdown
// hook a panic runs, the crash dumper, and the JIT and IR site lookups the leak report names
// sites with. An object of its own so that an image, which registers a fatal-shutdown hook,
// links none of what reads the others.

#include <platphorm/runtime_helpers.h>

#include <iterator>   // std::size

// JIT address -> symbol callback, registered by transphorm at JIT init. Used
// only by phorm_dump_allocs to format leaked sites that fall inside the
// JIT heap. Defined unconditionally so transphorm can link the registration
// even without PHORM_TRACK_ALLOCS.
static PhormJitFuncLookupFn g_jit_func_lookup = nullptr;

extern "C" void phorm_set_jit_func_lookup(PhormJitFuncLookupFn fn) {
    g_jit_func_lookup = fn;
}

PhormJitFuncLookupFn phorm_get_jit_func_lookup() {
    return g_jit_func_lookup;
}

// Crash/hang diagnostics: a thin hook (function pointer, like the JIT lookup
// above) that transphorm's crash_diagnostics module registers its dumper into.
// The SEH crash handler (fiber_seh) invokes it on the real-crash path. All the
// diagnostic LOGIC -- JIT-aware symbolization, interp-state dump, watchdog --
// lives in transphorm/crash_diagnostics, not here.
static PhormCrashContextFn g_crash_context_dumper = nullptr;
void phorm_set_crash_context_dumper(PhormCrashContextFn fn) {
    g_crash_context_dumper = fn;
}
void phorm_run_crash_context_dumper(void* exceptionPointers) {
    if (g_crash_context_dumper) g_crash_context_dumper(exceptionPointers);
}

// See runtime_helpers.h: the panic path runs the shutdown itself because a JIT frame
// cannot unwind to the guard that would otherwise run it.
static PhormFatalShutdownFn g_fatal_shutdown_hook = nullptr;

void phorm_set_fatal_shutdown_hook(PhormFatalShutdownFn fn) {
    g_fatal_shutdown_hook = fn;
}
void phorm_run_fatal_shutdown_hook() {
    if (g_fatal_shutdown_hook) g_fatal_shutdown_hook();
}

// IR Instruction* -> symbol callback, registered by transphorm after IR is
// built. Used by phorm_dump_allocs to format interpreter-mode allocation
// site hints (which are IR Instruction* values, not return addresses).
static PhormIrInstrLookupFn g_ir_instr_lookup = nullptr;

extern "C" void phorm_set_ir_instr_lookup(PhormIrInstrLookupFn fn) {
    g_ir_instr_lookup = fn;
}

PhormIrInstrLookupFn phorm_get_ir_instr_lookup() {
    return g_ir_instr_lookup;
}

static const RuntimeSymbol kRuntimeHookSymbols[] = {
    PHORM_RUNTIME_SYMBOL(phorm_set_jit_func_lookup),
    PHORM_RUNTIME_SYMBOL(phorm_set_ir_instr_lookup),
};
static RuntimeSymbolList s_runtimeHookSymbols(kRuntimeHookSymbols, std::size(kRuntimeHookSymbols));
