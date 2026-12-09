#include <transphorm/interpreter.h>
#include <inphorm/x64_regs.h>
#include <platphorm/actor_runtime.h>   // phorm_actor_sleep_ms
#include <platphorm/coroutine_runtime.h>
#include <platphorm/runtime_helpers.h>
#include <platphorm/runtime_simd.h>
#include <platphorm/runtime_io.h>
#include <transphorm/type_registry.h>
#include <transphorm/builtin_enums.h>
#include <transphorm/memory_layout.h>
#include <platphorm/thread_runtime.h>
#include <platphorm/signal_runtime.h>
#include <transphorm/Strng.h>
#include <platphorm/io_backend.h>
#include <transphorm/registry_debug.h>
#include <transphorm/lsp_intrinsics.h>
#include <transphorm/macro_intrinsics.h>
#include <transphorm/comptime_arena.h>
#include <transphorm/parser.h>
#include <transphorm/ir_core.h>   // CompileContext (g_comptimeCtx->types for comptime type lookups)
#include <transphorm/callable_registry.h>
#include <transphorm/diagnostic.h>
#include <transphorm/phorm_flags.h>   // kCheckPun
#include <transphorm/pun_check.h>
#include <transphorm/op_registry.h>   // renderInstr

#include <bit>
#include <sstream>
#include <stdexcept>

// ============================================================================
// Helpers
// ============================================================================

// ============================================================================
// Intrinsic Handlers
// ============================================================================
//
// Reading the Nth call argument: use callArgValue(ctx, instr, N) (0-based). It
// reads callArgs[N] (a register) when N < NUM_PARAM_REGS, else the caller's
// overflow stack. This is ABI-correct on BOTH Win64 (4 int param regs) and SysV
// (6): a fixed Win64 shadow-space overflow slot would read 0xCC poison for the
// 5th/6th arg on SysV (those are R8/R9 there, not stack).

void Interpreter::intrinsic_print(ExecutionContext& ctx, Instruction& instr) {
    const char* cstr = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    if (instr.callArgs.size() > 1) {
        const char* ending = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
        phorm_print2(cstr, ending);
    } else {
        phorm_print(cstr);
    }
    ctx.cpu.gpr[x64::RAX] = 0;
}

void Interpreter::intrinsic_eprint(ExecutionContext& ctx, Instruction& instr) {
    const char* cstr = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    phorm_eprint(cstr);
    ctx.cpu.gpr[x64::RAX] = 0;
}

// Unrecoverable program error. Does not return -- phorm_panic throws -- so
// nothing is written back to RAX, unlike every other void intrinsic here.
void Interpreter::intrinsic_panic(ExecutionContext& ctx, Instruction& instr) {
    const char* cstr = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    phorm_panic(cstr);
}

void Interpreter::intrinsic___enum_wrong_variant(ExecutionContext& ctx, Instruction& instr) {
    (void)ctx; (void)instr;
    phorm_enum_wrong_variant();
}

// ============================================================================
// Memory intrinsics
// ============================================================================

// x86-64 canonical-address check: the top 16 bits of a valid user-mode
// pointer must be zero (low half of the address space) â€” we never see
// kernel addresses (0xFFFF_...) from Phorm code. Anything else is
// definitely garbage and will fault the moment hardware dereferences it.
static inline bool isBogusPtr(uintptr_t p) {
    if (p < 0x1000) return true;            // null-page region
    if ((p >> 48) != 0) return true;        // non-canonical (or kernel)
    return false;
}

// ============================================================================
// SIMD intrinsics (xor_repeating_key + memmem)
// See platphorm/runtime_simd.h for kernel semantics.
// ============================================================================

void Interpreter::intrinsic_simd_xor_repeating_key(ExecutionContext& ctx, Instruction& instr) {
    uint8_t*       buf     = reinterpret_cast<uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t         n       = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])]);
    const uint8_t* key     = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    size_t         key_len = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[3])]);
    phorm_simd_xor_repeating_key(buf, n, key, key_len);
}

void Interpreter::intrinsic_simd_memmem(ExecutionContext& ctx, Instruction& instr) {
    const uint8_t* src    = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t         n      = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])]);
    const uint8_t* needle = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    size_t         m      = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[3])]);
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(phorm_simd_memmem(src, n, needle, m));
}

// Read the i'th OVERFLOW arg (i >= NUM_PARAM_REGS) from the caller's
// stack slot. Args in [0, NUM_PARAM_REGS) live in physregs after
// cc_lowering rewrote callArgs to physreg indices ; handlers can keep
// reading those via `ctx.cpu.gpr[instr.callArgs[i]]`. Overflow args
// live at [rsp + SHADOW_SPACE_SIZE + (i - NUM_PARAM_REGS) * 8] in the
// caller's frame ; the pre-call MOV_MR stores put them there. RSP at
// handler entry is the caller's RSP — the interp's CALL dispatch
// transfers control without pushing a return address.
int64_t Interpreter::callArg(ExecutionContext& ctx, size_t i) const {
    int64_t rsp = ctx.cpu.gpr[x64::RSP].val;
    int64_t addr = rsp + static_cast<int64_t>(x64::SHADOW_SPACE_SIZE)
                 + static_cast<int64_t>((i - x64::NUM_PARAM_REGS) * 8);
    return *reinterpret_cast<int64_t*>(addr);
}

int64_t Interpreter::callArgValue(ExecutionContext& ctx, Instruction& instr, size_t i) const {
    // Register arg iff i < NUM_PARAM_REGS (4 Win64 / 6 SysV): read its classified
    // param register out of callArgs[i]. Otherwise it overflowed to the stack.
    if (i < static_cast<size_t>(x64::NUM_PARAM_REGS) && i < instr.callArgs.size())
        return ctx.cpu.gpr[hwIndex(instr.callArgs[i])].val;
    return callArg(ctx, i);
}

void Interpreter::intrinsic_simd_classify(ExecutionContext& ctx, Instruction& instr) {
    const uint8_t* src      = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t         n        = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])]);
    uint8_t*       dst      = reinterpret_cast<uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    const uint8_t* lo_table = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[3])].val);
    // 5th arg: register (R8) on SysV, stack overflow on Win64 -- resolve by ABI.
    const uint8_t* hi_table = reinterpret_cast<const uint8_t*>(callArgValue(ctx, instr, 4));
    phorm_simd_classify(src, n, dst, lo_table, hi_table);
}

void Interpreter::intrinsic_simd_classify_until(ExecutionContext& ctx, Instruction& instr) {
    const uint8_t* src       = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t         n         = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])]);
    const uint8_t* lo_table  = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    const uint8_t* hi_table  = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[3])].val);
    // 5th arg: register on SysV, stack overflow on Win64 -- resolve by ABI.
    uint8_t        stop_mask = static_cast<uint8_t>(callArgValue(ctx, instr, 4));
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(
        phorm_simd_classify_until(src, n, lo_table, hi_table, stop_mask));
}

void Interpreter::intrinsic_simd_parse_int_dec(ExecutionContext& ctx, Instruction& instr) {
    const uint8_t* src  = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t         n    = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])]);
    int64_t*       out  = reinterpret_cast<int64_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(
        phorm_simd_parse_int_dec(src, n, out));
}

void Interpreter::intrinsic_simd_caseinsensitive_eq(ExecutionContext& ctx, Instruction& instr) {
    const uint8_t* a = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    const uint8_t* b = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    size_t         n = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])]);
    ctx.cpu.gpr[x64::RAX] = phorm_simd_caseinsensitive_eq(a, b, n) ? 1 : 0;
}

void Interpreter::intrinsic_simd_validate_utf8(ExecutionContext& ctx, Instruction& instr) {
    const uint8_t* src = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t         n   = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])]);
    ctx.cpu.gpr[x64::RAX] = phorm_simd_validate_utf8(src, n) ? 1 : 0;
}

void Interpreter::intrinsic_simd_validate_utf8_chunk(ExecutionContext& ctx, Instruction& instr) {
    uint32_t       state = static_cast<uint32_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])]);
    const uint8_t* src   = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    size_t         n     = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])]);
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(
        phorm_simd_validate_utf8_chunk(state, src, n));
}

void Interpreter::intrinsic_simd_base64_encode(ExecutionContext& ctx, Instruction& instr) {
    const uint8_t* src = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t         n   = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])]);
    uint8_t*       dst = reinterpret_cast<uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(
        phorm_simd_base64_encode(src, n, dst));
}

void Interpreter::intrinsic_simd_base64_decode(ExecutionContext& ctx, Instruction& instr) {
    const uint8_t* src   = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t         n     = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])]);
    uint8_t*       dst   = reinterpret_cast<uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    size_t*        out_n = reinterpret_cast<size_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[3])].val);
    ctx.cpu.gpr[x64::RAX] = phorm_simd_base64_decode(src, n, dst, out_n) ? 1 : 0;
}

void Interpreter::intrinsic_simd_count_byte(ExecutionContext& ctx, Instruction& instr) {
    const uint8_t* src    = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t         n      = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])]);
    uint8_t        target = static_cast<uint8_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])]);
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(
        phorm_simd_count_byte(src, n, target));
}

void Interpreter::intrinsic_simd_compress_bitmap(ExecutionContext& ctx, Instruction& instr) {
    const uint8_t* cls       = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t         n         = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])]);
    uint8_t        mask      = static_cast<uint8_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])]);
    uint64_t*      dst_words = reinterpret_cast<uint64_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[3])].val);
    phorm_simd_compress_bitmap(cls, n, mask, dst_words);
}

void Interpreter::intrinsic_simd_bsf(ExecutionContext& ctx, Instruction& instr) {
    uint64_t w = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(phorm_simd_bsf(w));
}

// The bit reinterprets (__f64_bits, ...) and the IEEE math ops (__sqrt, __fma, ...) never
// execute as calls: IRGen::genIntrinsic lowers each to its instruction. Reaching this means
// a call survived that lowering, which is a compiler bug, not a value to guess.
void Interpreter::intrinsic_lowered_inline(ExecutionContext&, Instruction& instr) {
    throw std::logic_error("an inline-lowered intrinsic reached as a CALL (" + renderInstr(instr) +
                           "); IRGen::genIntrinsic must lower it to its instruction");
}

void Interpreter::intrinsic_memchr(ExecutionContext& ctx, Instruction& instr) {
    const uint8_t* src    = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t         n      = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])]);
    uint8_t        target = static_cast<uint8_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])]);
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(
        phorm_memchr(src, n, target));
}

void Interpreter::intrinsic_memcpy(ExecutionContext& ctx, Instruction& instr) {
    void* dest = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    const void* src = reinterpret_cast<const void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    size_t size = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])]);
    // Guard against bogus pointers / absurd sizes mistaken for valid args
    // (usually a stale/garbage register value, VM-register corruption, or
    // a wrong Instruction::callArgs indirection). Throw so the
    // per-instruction catch in interpreter.cpp surfaces the IR site and
    // caller function, rather than a bare SIGSEGV inside memcpy.
    if (size > 0 && (isBogusPtr(reinterpret_cast<uintptr_t>(dest)) ||
                     isBogusPtr(reinterpret_cast<uintptr_t>(src)) ||
                     size > (size_t(1) << 32))) {
        char msg[512];
        const char* fn = ctx.currentFunction ? ctx.currentFunction->name.c_str() : "<unknown>";
        std::snprintf(msg, sizeof(msg),
            "memcpy: bogus args (dest=%p src=%p size=%zu) in %s "
            "instr_idx=%zu callArgs=[%d,%d,%d] "
            "RBX=0x%llx RCX=0x%llx RDX=0x%llx R8=0x%llx R12=0x%llx",
            dest, src, size, fn,
            ctx.instrIndex ? ctx.instrIndex - 1 : 0,
            (int)instr.callArgs[0].num(), (int)instr.callArgs[1].num(), (int)instr.callArgs[2].num(),
            (unsigned long long)ctx.cpu.gpr[x64::RBX].val,
            (unsigned long long)ctx.cpu.gpr[x64::RCX].val,
            (unsigned long long)ctx.cpu.gpr[x64::RDX].val,
            (unsigned long long)ctx.cpu.gpr[x64::R8].val,
            (unsigned long long)ctx.cpu.gpr[x64::R12].val);
        throw std::runtime_error(msg);
    }
    if (phorm_freeze_active())
        phorm_freeze_note_copy(dest, src, size);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_memcpy(dest, src, size));
}

void Interpreter::intrinsic_memset(ExecutionContext& ctx, Instruction& instr) {
    void* dest = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    int value = static_cast<int>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])]);
    size_t size = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])]);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_memset(dest, value, size));
}

void Interpreter::intrinsic_memmove(ExecutionContext& ctx, Instruction& instr) {
    void* dest = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    const void* src = reinterpret_cast<const void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    size_t size = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])]);
    if (phorm_freeze_active())
        phorm_freeze_note_copy(dest, src, size);
    phorm_memmove(dest, src, size);
}

void Interpreter::intrinsic_memcmp(ExecutionContext& ctx, Instruction& instr) {
    const void* a = reinterpret_cast<const void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    const void* b = reinterpret_cast<const void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    size_t size = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])]);
    ctx.cpu.gpr[x64::RAX].set32(phorm_memcmp(a, b, size));
}

// `check-pun`: an allocation's bytes have no type yet, whatever a freed block left in
// the checker's shadow. A realloc's copy drops its contents' types too, which can only
// silence a report, never invent one.
static void punFreshAllocation(int64_t ptr, size_t bytes) {
    static const bool checkPun = kCheckPun.asBool();
    if (checkPun && ptr) punCheckClear(static_cast<uintptr_t>(ptr), bytes);
}

void Interpreter::intrinsic_alloc(ExecutionContext& ctx, Instruction& instr) {
    // Tag the allocation tracker (if compiled in) with the IR Instruction*
    // so leaked allocations show per-Phorm-instruction grouping in
    // interpreter mode instead of collapsing to a single C++ return address.
    phorm_set_alloc_source_hint(&instr);
    size_t bytes = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])]);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_alloc(bytes));
    phorm_set_alloc_source_hint(nullptr);
    punFreshAllocation(ctx.cpu.gpr[x64::RAX].val, bytes);
}

void Interpreter::intrinsic_malloc(ExecutionContext& ctx, Instruction& instr) {
    phorm_set_alloc_source_hint(&instr);
    size_t bytes = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])]);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_malloc(bytes));
    phorm_set_alloc_source_hint(nullptr);
    punFreshAllocation(ctx.cpu.gpr[x64::RAX].val, bytes);
}

void Interpreter::intrinsic_realloc(ExecutionContext& ctx, Instruction& instr) {
    phorm_set_alloc_source_hint(&instr);
    void* old = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t newSize = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])]);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_realloc(old, newSize));
    phorm_set_alloc_source_hint(nullptr);
    punFreshAllocation(ctx.cpu.gpr[x64::RAX].val, newSize);
}

void Interpreter::intrinsic_free(ExecutionContext& ctx, Instruction& instr) {
    void* ptr = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    // phorm_free may throw on double-free / free-of-unallocated when the
    // tracker is compiled in, so reset the source hint via RAII rather than
    // a trailing statement â€” otherwise the thread-local hint would leak
    // past the exception until the next alloc-site-setting intrinsic.
    struct HintGuard {
        ~HintGuard() { phorm_set_alloc_source_hint(nullptr); }
    } guard;
    phorm_set_alloc_source_hint(&instr);
    phorm_free(ptr);
}

void Interpreter::intrinsic_dump_allocs(ExecutionContext& ctx, Instruction& instr) {
    (void)ctx; (void)instr;
    phorm_dump_allocs();
}

// Cumulative (monotonic) allocation count: a before/after delta over a loop is
// the true allocations-per-iteration, transients included. 0 unless built with
// PHORM_TRACK_ALLOCS (the tracker is default-on in Release).
void Interpreter::intrinsic_alloc_total_count(ExecutionContext& ctx, Instruction& instr) {
    (void)instr;
    ctx.cpu.gpr[x64::RAX] = phorm_alloc_cumulative_count();
}

// Current live/outstanding allocation count (net of frees) -- a leak/retention
// signal rather than a throughput one.
void Interpreter::intrinsic_alloc_live_count(ExecutionContext& ctx, Instruction& instr) {
    (void)instr;
    ctx.cpu.gpr[x64::RAX] = phorm_live_alloc_count();
}

// The byte counterparts. Counts answer "how many objects"; bytes answer "how
// much memory", and the two diverge exactly where it matters -- an Array that
// doubles makes ONE allocation per growth regardless of how much it over-asks
// for, so no count can see over-allocation.
void Interpreter::intrinsic_alloc_live_bytes(ExecutionContext& ctx, Instruction& instr) {
    (void)instr;
    ctx.cpu.gpr[x64::RAX] = phorm_live_alloc_bytes();
}

// High-water mark of live bytes. The only one of these that cannot be
// reconstructed from a before/after delta, and the one an over-allocation
// question actually asks: how much was needed AT ONCE.
void Interpreter::intrinsic_alloc_peak_bytes(ExecutionContext& ctx, Instruction& instr) {
    (void)instr;
    ctx.cpu.gpr[x64::RAX] = phorm_alloc_peak_bytes();
}

void Interpreter::intrinsic_alloc_total_bytes(ExecutionContext& ctx, Instruction& instr) {
    (void)instr;
    ctx.cpu.gpr[x64::RAX] = phorm_alloc_cumulative_bytes();
}


// ============================================================================
// Register-based intrinsics (IRGen compatible)
// ============================================================================

// ============================================================================
// Timer Intrinsics - High-resolution timing for benchmarking
// ============================================================================

// Timer intrinsics delegate to runtime_helpers (platform-specific implementation there)

void Interpreter::intrinsic_timer_start(ExecutionContext& ctx, Instruction& /*instr*/) {
    ctx.cpu.gpr[x64::RAX] = phorm_timer_start();
}

void Interpreter::intrinsic_timer_elapsed_us(ExecutionContext& ctx, Instruction& instr) {
    int64_t start = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    ctx.cpu.vec[x64::XMM_RET_REG].d[0] = phorm_timer_elapsed_us(start);
}

void Interpreter::intrinsic_timer_elapsed_ms(ExecutionContext& ctx, Instruction& instr) {
    int64_t start = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    ctx.cpu.vec[x64::XMM_RET_REG].d[0] = phorm_timer_elapsed_ms(start);
}

void Interpreter::intrinsic_timer_elapsed_s(ExecutionContext& ctx, Instruction& instr) {
    int64_t start = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    ctx.cpu.vec[x64::XMM_RET_REG].d[0] = phorm_timer_elapsed_s(start);
}

void Interpreter::intrinsic_sleep_ms(ExecutionContext& ctx, Instruction& instr) {
    int64_t ms = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    phorm_sleep_ms(ms);
}

// An interpreted actor has no fiber to park, so phorm_actor_sleep_ms sleeps (it says so).
void Interpreter::intrinsic_actor_sleep_ms(ExecutionContext& ctx, Instruction& instr) {
    int64_t ms = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    phorm_actor_sleep_ms(ms);
}

// os::args() plumbing: __argc() -> count, __argv(i) -> char* (or null).
void Interpreter::intrinsic_argc(ExecutionContext& ctx, Instruction& /*instr*/) {
    ctx.cpu.gpr[x64::RAX] = phorm_argc();
}

void Interpreter::intrinsic_argv(ExecutionContext& ctx, Instruction& instr) {
    int64_t i = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_argv(i));
}

void Interpreter::intrinsic_on_signal(ExecutionContext& ctx, Instruction& instr) {
    int64_t signum = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    int64_t closurePtr = ctx.cpu.gpr[hwIndex(instr.callArgs[1])];
    phorm_on_signal(signum, closurePtr);
}

void Interpreter::intrinsic_actor_profile_get(ExecutionContext& ctx, Instruction& instr) {
    (void)instr;
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_actor_profile_get());
}

void Interpreter::intrinsic_actor_profile_set(ExecutionContext& ctx, Instruction& instr) {
    void* p = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    phorm_actor_profile_set(p);
}

// ============================================================================
// File I/O Intrinsics
// ============================================================================

void Interpreter::intrinsic_file_open(ExecutionContext& ctx, Instruction& instr) {
    const char* path = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    const char* mode = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_file_open(path, mode));
}

void Interpreter::intrinsic_file_errno(ExecutionContext& ctx, Instruction& /*instr*/) {
    ctx.cpu.gpr[x64::RAX].set32(phorm_file_errno());
}

void Interpreter::intrinsic_file_read(ExecutionContext& ctx, Instruction& instr) {
    void* fp = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    void* buf = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    size_t size = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_file_read(fp, buf, size));
}

void Interpreter::intrinsic_stdin_read(ExecutionContext& ctx, Instruction& instr) {
    void* buf = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t size = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_stdin_read(buf, size));
}

void Interpreter::intrinsic_set_stdio_binary(ExecutionContext& /*ctx*/,
                                              Instruction& /*instr*/) {
    phorm_set_stdio_binary();
}

void Interpreter::intrinsic_compile_json(ExecutionContext& ctx, Instruction& instr) {
    const char* src = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t len = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_compile_json(src, len));
}

void Interpreter::intrinsic_resolve_module(ExecutionContext& ctx, Instruction& instr) {
    const char* name = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_resolve_module(name));
}

// -------- Binary compile + accessors --------
// All accessors read from thread-local state populated by intrinsic_compile.
// Indexed accessors take one size_t arg; counters take none.

void Interpreter::intrinsic_compile(ExecutionContext& ctx, Instruction& instr) {
    const char* src = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t len = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(phorm_compile(src, len));
}

void Interpreter::intrinsic_compile_at(ExecutionContext& ctx, Instruction& instr) {
    const char* src = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t len = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    const char* path = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    size_t pathLen = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[3])].val);
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(phorm_compile_at(src, len, path, pathLen));
}

void Interpreter::intrinsic_compile_with_lsp(ExecutionContext& ctx, Instruction& instr) {
    const char* src = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t len = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    const char* moduleName = (instr.callArgs.size() > 2)
        ? reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val)
        : nullptr;
    size_t moduleNameLen = (instr.callArgs.size() > 3)
        ? static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[3])].val)
        : 0;
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(
        phorm_compile_with_lsp(src, len, moduleName, moduleNameLen));
}

void Interpreter::intrinsic_compile_ast_data(ExecutionContext& ctx, Instruction& /*instr*/) {
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_compile_ast_data());
}
void Interpreter::intrinsic_compile_ast_size(ExecutionContext& ctx, Instruction& /*instr*/) {
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(phorm_compile_ast_size());
}

void Interpreter::intrinsic_compile_diag_count(ExecutionContext& ctx, Instruction& /*instr*/) {
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(phorm_compile_diag_count());
}
void Interpreter::intrinsic_compile_diag_severity(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_compile_diag_severity(i));
}
void Interpreter::intrinsic_compile_diag_start_line(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_compile_diag_start_line(i));
}
void Interpreter::intrinsic_compile_diag_start_col(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_compile_diag_start_col(i));
}
void Interpreter::intrinsic_compile_diag_end_line(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_compile_diag_end_line(i));
}
void Interpreter::intrinsic_compile_diag_end_col(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_compile_diag_end_col(i));
}
void Interpreter::intrinsic_compile_diag_message(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_compile_diag_message(i));
}

void Interpreter::intrinsic_compile_token_count(ExecutionContext& ctx, Instruction& /*instr*/) {
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(phorm_compile_token_count());
}
void Interpreter::intrinsic_compile_token_kind(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_compile_token_kind(i));
}
void Interpreter::intrinsic_compile_token_start_line(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_compile_token_start_line(i));
}
void Interpreter::intrinsic_compile_token_start_col(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_compile_token_start_col(i));
}
void Interpreter::intrinsic_compile_token_end_line(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_compile_token_end_line(i));
}
void Interpreter::intrinsic_compile_token_end_col(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_compile_token_end_col(i));
}
void Interpreter::intrinsic_compile_token_text(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_compile_token_text(i));
}

void Interpreter::intrinsic_compile_keyword_count(ExecutionContext& ctx, Instruction& /*instr*/) {
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(phorm_compile_keyword_count());
}
void Interpreter::intrinsic_compile_keyword(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_compile_keyword(i));
}
void Interpreter::intrinsic_compile_contextual_count(ExecutionContext& ctx, Instruction& /*instr*/) {
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(phorm_compile_contextual_count());
}
void Interpreter::intrinsic_compile_contextual(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_compile_contextual(i));
}
void Interpreter::intrinsic_compile_type_name_count(ExecutionContext& ctx, Instruction& /*instr*/) {
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(phorm_compile_type_name_count());
}
void Interpreter::intrinsic_compile_type_name(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_compile_type_name(i));
}

void Interpreter::intrinsic_compile_verify(ExecutionContext& ctx, Instruction& instr) {
    const char* src = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    size_t len = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    int phase = static_cast<int>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_compile_verify(src, len, phase));
}

void Interpreter::intrinsic_print_timings(ExecutionContext& ctx, Instruction& instr) {
    (void)ctx; (void)instr;
    phorm_print_timings();
}

void Interpreter::intrinsic_reset_timings(ExecutionContext& ctx, Instruction& instr) {
    (void)ctx; (void)instr;
    phorm_reset_timings();
}

void Interpreter::intrinsic_compile_session_open(ExecutionContext& ctx, Instruction& instr) {
    (void)instr;
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_compile_session_open());
}

void Interpreter::intrinsic_compile_session_close(ExecutionContext& ctx, Instruction& instr) {
    phorm_compile_session_close(reinterpret_cast<uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val));
}

void Interpreter::intrinsic_file_write(ExecutionContext& ctx, Instruction& instr) {
    void* fp = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    const void* buf = reinterpret_cast<const void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    size_t size = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_file_write(fp, buf, size));
}

void Interpreter::intrinsic_file_close(ExecutionContext& ctx, Instruction& instr) {
    phorm_file_close(reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val));
}

void Interpreter::intrinsic_file_exists(ExecutionContext& ctx, Instruction& instr) {
    const char* path = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX] = phorm_file_exists(path);
}

void Interpreter::intrinsic_file_size(ExecutionContext& ctx, Instruction& instr) {
    // _file_size(int fd) -> int (size, -errno on error)
    int64_t fd = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    FILE* fp = reinterpret_cast<FILE*>(fd);
    if (!fp) { ctx.cpu.gpr[x64::RAX].set32(-static_cast<int32_t>(EBADF)); return; }

    long currentPos = ftell(fp);
    fseek(fp, 0, SEEK_END);
    long size = ftell(fp);
    fseek(fp, currentPos, SEEK_SET);
    ctx.cpu.gpr[x64::RAX].set32(static_cast<int32_t>(size));
}

// ============================================================================
// Network I/O Intrinsics
// ============================================================================

void Interpreter::intrinsic_listen(ExecutionContext& ctx, Instruction& instr) {
    const char* address = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    int port = static_cast<int>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    ctx.cpu.gpr[x64::RAX].set32(static_cast<int32_t>(phorm_listen(address, port)));
}

void Interpreter::intrinsic_connect(ExecutionContext& ctx, Instruction& instr) {
    const char* host = reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    int port = static_cast<int>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    ctx.cpu.gpr[x64::RAX].set32(static_cast<int32_t>(phorm_connect(host, port)));
}

void Interpreter::intrinsic_accept(ExecutionContext& ctx, Instruction& instr) {
    int64_t sock = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    ctx.cpu.gpr[x64::RAX].set32(static_cast<int32_t>(phorm_accept(sock)));
}

void Interpreter::intrinsic_io_read(ExecutionContext& ctx, Instruction& instr) {
    int64_t sock = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    void* buf = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    size_t size = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_io_read(sock, buf, size));
}

void Interpreter::intrinsic_io_read_tmo(ExecutionContext& ctx, Instruction& instr) {
    int64_t sock = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    void*   buf  = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    size_t  size = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    int64_t tmo  = ctx.cpu.gpr[hwIndex(instr.callArgs[3])];
    ctx.cpu.gpr[x64::RAX].set32(phorm_io_read_tmo(sock, buf, size, tmo));
}

// Caller-issued I/O parking. phorm_io_park_wait reports kIoParkNotAnActor when there
// is no actor to park, which is what the interpreter's own thread is, so these need
// no interception path of their own -- the runtime's own guard is the answer.
void Interpreter::intrinsic_io_park_prepare(ExecutionContext& ctx, Instruction& instr) {
    int64_t handle = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    ctx.cpu.gpr[x64::RAX] = phorm_io_park_prepare(handle);
}

void Interpreter::intrinsic_io_park_wait(ExecutionContext& ctx, Instruction& instr) {
    int64_t token = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    int64_t tmo   = ctx.cpu.gpr[hwIndex(instr.callArgs[1])];
    ctx.cpu.gpr[x64::RAX].set32(phorm_io_park_wait(token, tmo));
}

void Interpreter::intrinsic_io_park_release(ExecutionContext& ctx, Instruction& instr) {
    phorm_io_park_release(ctx.cpu.gpr[hwIndex(instr.callArgs[0])]);
}

void Interpreter::intrinsic_io_park_cancel(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX].set32(phorm_io_park_cancel(ctx.cpu.gpr[hwIndex(instr.callArgs[0])]));
}

void Interpreter::intrinsic_io_cancel_socket(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX].set32(phorm_io_cancel_socket(ctx.cpu.gpr[hwIndex(instr.callArgs[0])]));
}

// Select primitive. The non-actor fallback inside the runtime
// function handles "called from script context" by degenerating to
// plain io_read; this intrinsic only fires when the IR-dispatch
// interception in interpreter_actors.cpp didn't claim the CALL,
// which happens for non-actor contexts.
void Interpreter::intrinsic_actor_select_read(ExecutionContext& ctx, Instruction& instr) {
    int64_t sock = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    void*   buf  = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    size_t  size = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    int64_t idle = ctx.cpu.gpr[hwIndex(instr.callArgs[3])];
    ctx.cpu.gpr[x64::RAX].set32(phorm_actor_select_read(sock, buf, size, idle));
}

void Interpreter::intrinsic_io_write(ExecutionContext& ctx, Instruction& instr) {
    int64_t sock = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    const void* buf = reinterpret_cast<const void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    size_t size = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_io_write(sock, buf, size));
}

void Interpreter::intrinsic_close_socket(ExecutionContext& ctx, Instruction& instr) {
    phorm_close_socket(ctx.cpu.gpr[hwIndex(instr.callArgs[0])]);
}

void Interpreter::intrinsic_shutdown_socket(ExecutionContext& ctx, Instruction& instr) {
    phorm_shutdown_socket(ctx.cpu.gpr[hwIndex(instr.callArgs[0])],
                          static_cast<int>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])]));
}

void Interpreter::intrinsic_set_autoflush(ExecutionContext& ctx, Instruction& instr) {
    bool enabled = ctx.cpu.gpr[hwIndex(instr.callArgs[0])] != 0;
    phorm_set_autoflush(enabled ? 1 : 0);
}

void Interpreter::intrinsic_setsockopt(ExecutionContext& ctx, Instruction& instr) {
    int64_t sock = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    int level = static_cast<int>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])]);
    int optname = static_cast<int>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])]);
    uint8_t* optval = reinterpret_cast<uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[3])].val);
    int optlen = static_cast<int>(callArgValue(ctx, instr, 4));  // 5th arg (R8 on SysV)
    ctx.cpu.gpr[x64::RAX].set32(phorm_setsockopt(sock, level, optname, optval, optlen));
}

// ============================================================================
// Async Network I/O Intrinsics
// ============================================================================

void Interpreter::intrinsic_io_accept_async(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_io_accept_async(ctx.cpu.gpr[hwIndex(instr.callArgs[0])]);
}

void Interpreter::intrinsic_io_read_async(ExecutionContext& ctx, Instruction& instr) {
    int64_t sock = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    void* buf = reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    size_t size = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    ctx.cpu.gpr[x64::RAX] = phorm_io_read_async(sock, buf, size);
}

void Interpreter::intrinsic_io_write_async(ExecutionContext& ctx, Instruction& instr) {
    int64_t sock = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    const void* buf = reinterpret_cast<const void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    size_t size = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    ctx.cpu.gpr[x64::RAX] = phorm_io_write_async(sock, buf, size);
}

void Interpreter::intrinsic_io_poll_start(ExecutionContext& ctx, Instruction& instr) {
    int timeoutMs = static_cast<int>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(phorm_io_poll_start(timeoutMs));
}

void Interpreter::intrinsic_io_poll_tag(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX] = phorm_io_poll_tag(i);
}

void Interpreter::intrinsic_io_poll_socket(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX].set32(static_cast<int32_t>(phorm_io_poll_socket(i)));
}

void Interpreter::intrinsic_io_poll_bytes(ExecutionContext& ctx, Instruction& instr) {
    size_t i = static_cast<size_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX].set32(phorm_io_poll_bytes(i));
}

void Interpreter::intrinsic_strerror(ExecutionContext& ctx, Instruction& instr) {
    int errorCode = static_cast<int>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_strerror(errorCode));
}

void Interpreter::intrinsic_io_strerror(ExecutionContext& ctx, Instruction& instr) {
    int errorCode = static_cast<int>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(IoBackend::getErrorMessage(errorCode));
}


// ============================================================================
// Closure Intrinsics
// ============================================================================

void Interpreter::intrinsic_env_alloc(ExecutionContext& ctx, Instruction& instr) {
    // __env_alloc(size: size_t) -> byte*
    // Set the source hint so PHORM_TRACK_ALLOCS groups env buffers by
    // the IR Instruction* instead of the C++ return address inside
    // this intrinsic (which the compiler inlines phorm_env_alloc into,
    // so plain _ReturnAddress() resolves to a transphorm method the
    // runtime-symbol registry doesn't know about).
    phorm_set_alloc_source_hint(&instr);
    int64_t size = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    ctx.cpu.gpr[x64::RAX] = phorm_env_alloc(size);
    phorm_set_alloc_source_hint(nullptr);
}

void Interpreter::intrinsic_env_free(ExecutionContext& ctx, Instruction& instr) {
    // __env_free(env: byte*)
    // Free environment memory (called by DROP elaboration).
    // Must go through phorm_free: __env_alloc routes through
    // phorm_env_alloc â†’ phorm_alloc, which the tracker sees. Using
    // std::free here would leak the alloc in the tracker's view
    // (tracked alloc, never-freed) and show up as phantom leaks in
    // dump_allocs. Set the source hint so the free site resolves to
    // the IR Instruction* instead of a transphorm C++ return address.
    int64_t envPtr = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];

    if (envPtr != 0) {
        if (kFreeDebug) {
            std::fprintf(stderr, "FREE: addr=0x%llx caller=%s\n",
                    (unsigned long long)envPtr,
                    ctx.currentFunction ? ctx.currentFunction->name.c_str() : "?");
        }
        struct HintGuard {
            ~HintGuard() { phorm_set_alloc_source_hint(nullptr); }
        } guard;
        phorm_set_alloc_source_hint(&instr);
        phorm_free(reinterpret_cast<void*>(envPtr));
    }
}

void Interpreter::intrinsic_closure_create(ExecutionContext& ctx, Instruction& instr) {
    // __closure_create(func, env, env_size, env_drop_fn, env_copy_fn) -> closure
    // env_drop_fn / env_copy_fn are 0 for closures with only primitive
    // captures. When set, they're per-literal-generated funcIds.
    //
    // The 5th arg (env_copy_fn) lands in a register on SysV (6 integer param
    // regs -> R8) but on the caller's overflow stack on Win64 (4 param regs).
    // callArgValue() reads it the ABI-correct way: callArgs[4] (register) when
    // 4 < NUM_PARAM_REGS, else the overflow stack. Reading it as an overflow arg
    // unconditionally would pick up 0xCC poison on SysV, making env_copy_fn nonzero for a primitive-env closure -> a bogus
    // env-copy dispatch on spawn_thread -> null env on the worker (crash).
    int64_t funcAddr  = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    int64_t envPtr    = ctx.cpu.gpr[hwIndex(instr.callArgs[1])];
    int64_t envSize   = ctx.cpu.gpr[hwIndex(instr.callArgs[2])];
    int64_t envDropFn = ctx.cpu.gpr[hwIndex(instr.callArgs[3])];
    int64_t envCopyFn = callArgValue(ctx, instr, 4);
    // Tag the closure struct (and any env copy ctors invoked underneath)
    // with this IR Instruction* so leak reports don't collapse to a
    // transphorm C++ return address. Same pattern as intrinsic_alloc.
    phorm_set_alloc_source_hint(&instr);
    ctx.cpu.gpr[x64::RAX] = phorm_closure_create(funcAddr, envPtr, envSize, envDropFn, envCopyFn);
    phorm_set_alloc_source_hint(nullptr);
}

// ============================================================================
// Coroutine Intrinsics
// ============================================================================

void Interpreter::intrinsic_coro_create(ExecutionContext& ctx, Instruction& instr) {
    // __coro_create(func: byte*, env: byte*, envDrop: byte*, interp: byte*) -> coro_handle
    // interp arg (callArgs[3]) is ignored -- interpreter always uses `this`
    int64_t funcAddr = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    int64_t envPtr = ctx.cpu.gpr[hwIndex(instr.callArgs[1])];
    int64_t envDropFn = ctx.cpu.gpr[hwIndex(instr.callArgs[2])];

    if (funcAddr == 0) {
        throw std::runtime_error("Cannot create coroutine with null function pointer");
    }

    // funcAddr is a funcId (dispatch table index), resolve to Function*
    auto* callable = program.callables.getByFuncId(static_cast<uint32_t>(funcAddr));
    if (!callable || callable->kind != CallableInfo::ImplKind::FUNCTION) {
        throw std::runtime_error("Cannot create coroutine: invalid funcId " + std::to_string(funcAddr));
    }

    // Pass Function* as funcPtr, this interpreter as interp (selects interpreter mode)
    phorm_set_alloc_source_hint(&instr);
    int64_t coroId = phorm_coro_create(
        static_cast<void*>(linkedFunction(callable)),
        reinterpret_cast<void*>(envPtr),
        envDropFn,
        static_cast<void*>(this));
    phorm_set_alloc_source_hint(nullptr);

    ctx.cpu.gpr[x64::RAX] = coroId;
}

void Interpreter::intrinsic_coro_resume(ExecutionContext& ctx, Instruction& instr) {
    // __coro_resume(coro_handle, result_ptr, payload_offset, payload_size) -> void
    int64_t coroId = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    uint8_t* resultPtr = reinterpret_cast<uint8_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
    int64_t payloadOffset = ctx.cpu.gpr[hwIndex(instr.callArgs[2])];
    int64_t payloadSize = ctx.cpu.gpr[hwIndex(instr.callArgs[3])];

    // On THIS context: the coroutine's body runs on its resumer's (an actor's worker context,
    // init's, main's).
    phorm_coro_resume_on(&ctx, coroId, resultPtr, payloadOffset, payloadSize);
}

void Interpreter::intrinsic_coro_yield(ExecutionContext& ctx, Instruction& instr) {
    // __coro_yield(value: int64) -> void
    // In interpreter mode, yield is handled inline in phorm_coro_resume's loop
    // (CORO_YIELD op check). This intrinsic should not be called directly.
    (void)ctx; (void)instr;
    throw std::runtime_error("intrinsic_coro_yield should not be called directly in interpreter mode");
}

void Interpreter::intrinsic_coro_status(ExecutionContext& ctx, Instruction& instr) {
    int64_t coroId = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(phorm_coro_status(coroId));
}

void Interpreter::intrinsic_coro_send(ExecutionContext& ctx, Instruction& instr) {
    int64_t coroId = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    int64_t value = ctx.cpu.gpr[hwIndex(instr.callArgs[1])];
    int64_t dropFn = ctx.cpu.gpr[hwIndex(instr.callArgs[2])];
    int64_t boxed = ctx.cpu.gpr[hwIndex(instr.callArgs[3])];
    phorm_coro_send(coroId, value, dropFn, boxed);
}

void Interpreter::intrinsic_coro_recv(ExecutionContext& ctx, Instruction& instr) {
    (void)instr;
    ctx.cpu.gpr[x64::RAX] = phorm_coro_recv();
}

void Interpreter::intrinsic_coro_set_suspend(ExecutionContext& ctx, Instruction& instr) {
    // __coro_set_suspend(i32 suspendId, byte* rbp) -> void
    // Drop-elab inserts a CALL to this builtin before every CORO_YIELD
    // in the body's IR; phorm_coro_destroy reads currentSuspendId to
    // pick the per-suspend live-slot set for cleanup. Interpreter
    // doesn't use frameRbp (no JIT frame layout), but we forward it
    // so the helper signature stays uniform with the JIT path.
    int32_t suspendId = static_cast<int32_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])]);
    void* rbp = (instr.callArgs.size() > 1)
        ? reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val)
        : nullptr;
    phorm_coro_set_suspend(suspendId, rbp);
}


// ============================================================================
// Actor Intrinsics
// ============================================================================

void Interpreter::intrinsic_actor_spawn(ExecutionContext& ctx, Instruction& instr) {
    // __actor_spawn(func_ptr, interp, env, env_drop, stack_kb, name)
    // -> actor_handle; IRGen passes interp as 0 and this intrinsic substitutes `this`.

    // Get funcId from first arg and resolve to Function*
    int64_t funcAddrValue = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    auto* actorCallable = program.callables.getByFuncId(static_cast<uint32_t>(funcAddrValue));
    if (!actorCallable || actorCallable->kind != CallableInfo::ImplKind::FUNCTION) {
        throw std::runtime_error("__actor_spawn: invalid funcId");
    }
    // THE BODY, not the raw union arm. `actorCallable->function` is null for a callable
    // that can have a body and has not been given one yet -- an imported actor whose IR
    // is still lazily unmaterialized -- and handing that null to phorm_actor_spawn buries
    // it until runActorFromRuntime dereferences `func->entryBlock` on a worker thread,
    // where it reads as an access violation with no mention of the actor. adoptForDispatch
    // is the existing "give me a dispatchable body" path and is a pointer read when the
    // body is already built.
    Function* actorFunc = adoptForDispatch(actorCallable, ctx);
    if (!actorFunc) {
        throw std::runtime_error(
            std::string("__actor_spawn: actor '") + actorCallable->name.c_str()
            + "' resolved to a callable with no body");
    }

    // The env and its drop helper, then stackKB and the name: the last two are overflow
    // (stack) args on Win64 (4 int param regs) but registers on SysV (6), so read every one
    // ABI-neutrally via callArgValue by its 0-based arg index.
    void* env            = reinterpret_cast<void*>(callArgValue(ctx, instr, 2));
    int64_t envDropFn    = callArgValue(ctx, instr, 3);
    int64_t stackKB      = callArgValue(ctx, instr, 4);
    const char* name     = reinterpret_cast<const char*>(callArgValue(ctx, instr, 5));

    phorm_set_alloc_source_hint(&instr);
    int64_t actorId = phorm_actor_spawn(actorFunc, this, env, envDropFn, stackKB, name);
    phorm_set_alloc_source_hint(nullptr);
    ctx.cpu.gpr[x64::RAX] = actorId;
}

void Interpreter::intrinsic_actor_send(ExecutionContext& ctx, Instruction& instr) {
    // __actor_send(actor_handle, message, dropFn, boxed) -> void
    int64_t actorId = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    int64_t messageValue = ctx.cpu.gpr[hwIndex(instr.callArgs[1])];
    int64_t dropFn = ctx.cpu.gpr[hwIndex(instr.callArgs[2])];
    int64_t boxed = ctx.cpu.gpr[hwIndex(instr.callArgs[3])];
    phorm_actor_send(actorId, messageValue, dropFn, boxed);
}

void Interpreter::intrinsic_actor_receive(ExecutionContext& /*ctx*/, Instruction& /*instr*/) {
    // __actor_receive() -> the message word
    // This intrinsic should be intercepted in runActorFromRuntime() before reaching here.
    // If we get here, it means receive() was called outside an actor context.
    throw std::runtime_error("__actor_receive: receive() can only be called inside an actor");
}

void Interpreter::intrinsic_actor_receive_tmo(ExecutionContext& /*ctx*/, Instruction& /*instr*/) {
    // __actor_receive_tmo(word_out, timeout_ms) -> bool
    // This intrinsic should be intercepted in runActorFromRuntime() before reaching here.
    throw std::runtime_error("__actor_receive_tmo: receive() with timeout can only be called inside an actor");
}

void Interpreter::intrinsic_actor_self(ExecutionContext& ctx, Instruction& /*instr*/) {
    // __actor_self() -> actor_handle
    ctx.cpu.gpr[x64::RAX] = phorm_actor_self();
}

void Interpreter::intrinsic_actor_alive(ExecutionContext& ctx, Instruction& instr) {
    // __actor_alive(actor_handle) -> bool
    int64_t actorId = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    ctx.cpu.gpr[x64::RAX] = phorm_actor_alive(actorId);
}

void Interpreter::intrinsic_actor_kill(ExecutionContext& ctx, Instruction& instr) {
    // __actor_kill(actor_handle) -> void â€” explicit termination.
    // Actor handles are weak references; kill() is how users force stop
    // before the body returns naturally.
    int64_t actorId = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    phorm_actor_kill(actorId);
}

void Interpreter::intrinsic_actor_wait(ExecutionContext& ctx, Instruction& instr) {
    // __actor_wait(actor_handle, timeout_ms) -> bool (true=died, false=timeout)
    int64_t actorId = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    int64_t timeoutMs = ctx.cpu.gpr[hwIndex(instr.callArgs[1])];
    ctx.cpu.gpr[x64::RAX] = phorm_actor_wait(actorId, timeoutMs);
}

void Interpreter::intrinsic_actor_exit_reason(ExecutionContext& ctx, Instruction& instr) {
    // __actor_exit_reason(actor_handle) -> ExitReason (u8 tag)
    // Returns ExitReason::Unknown when the actor is still alive or has
    // already been erased from the runtime's actor map.
    int64_t actorId = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    ctx.cpu.gpr[x64::RAX] = phorm_actor_exit_reason(actorId);
}

void Interpreter::intrinsic_actor_preemption_count(ExecutionContext& ctx, Instruction& instr) {
    // __actor_preemption_count(actor_handle) -> int
    // Returns -1 when the runtime no longer knows the handle. The count is
    // maintained by BOTH accounting paths -- this interpreter's own intercept
    // in interpreter_actors.cpp and the JIT's phorm_actor_check_preempt -- so
    // the same actor reports the same way whichever engine ran it.
    int64_t actorId = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    ctx.cpu.gpr[x64::RAX] = phorm_actor_preemption_count(actorId);
}

void Interpreter::intrinsic_actor_monitor_install(ExecutionContext& ctx, Instruction& instr) {
    // __actor_monitor_install(target, watcher, thunk_func_id, closure_value)
    //   -> monitor_ref (i64; 0 if target was Dead â†’ thunk fired sync)
    int64_t target  = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    int64_t watcher = ctx.cpu.gpr[hwIndex(instr.callArgs[1])];
    int64_t funcId  = ctx.cpu.gpr[hwIndex(instr.callArgs[2])];
    int64_t closure = ctx.cpu.gpr[hwIndex(instr.callArgs[3])];
    ctx.cpu.gpr[x64::RAX] =
        phorm_actor_monitor_install(target, watcher, funcId, closure);
}

void Interpreter::intrinsic_actor_demonitor(ExecutionContext& ctx, Instruction& instr) {
    // __actor_demonitor(target, ref, out_closure_value_ptr) -> bool
    // out_closure_value_ptr is a pointer to an i64 the runtime fills with
    // the closureValue if the entry was found; the IRGen-emitted lowering
    // uses it to route to the right closure-destroy thunk.
    int64_t target = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    int64_t ref    = ctx.cpu.gpr[hwIndex(instr.callArgs[1])];
    int64_t* out   = reinterpret_cast<int64_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val);
    ctx.cpu.gpr[x64::RAX] = phorm_actor_demonitor(target, ref, out);
}

void Interpreter::intrinsic_destroy_closure(ExecutionContext& ctx, Instruction& instr) {
    // __destroy_closure(slot_ptr) â€” slot holds a closure thin-pointer.
    // phorm_destroy_closure dereferences the slot, runs env_drop_fn from
    // the closure handle (if non-zero), and frees both the env and the
    // closure struct. No-op when *slot is 0.
    int64_t selfAddr = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    phorm_destroy_closure(selfAddr);
}

// An intrinsic only an emitter expansion calls (__preempt_slow, __preserve_thunk): the
// interpreter runs the op the expansion came from, so reaching one here is a broken invariant.
void Interpreter::intrinsic_lowered_only(ExecutionContext& /*ctx*/, Instruction& instr) {
    throw std::logic_error(std::string("interpreter: '") + instr.funcName.c_str() +
                           "' is called only from an emitter expansion, never from IR");
}

void Interpreter::intrinsic_check_preempt(ExecutionContext& /*ctx*/, Instruction& /*instr*/) {
    // __check_preempt() -> void
    // No-op in the main execution path - actual preemption is handled
    // by runActorFromRuntime() when it detects this intrinsic call.
    // This just serves as a marker for the actor loop to check preemption.
}

void Interpreter::intrinsic_actor_set_suspend(ExecutionContext& ctx, Instruction& instr) {
    // __actor_set_suspend(i32 suspendId, byte* rbp) -> void
    // Mirrors the JIT path: drop-elab inserts a CALL to this builtin
    // before every actor suspend op so the runtime knows which suspend
    // ID is currently parked. The interpreter doesn't use frameRbp for
    // its own per-suspend cleanup (the interpreter has actorDestroyInterp
    // for that), so we pass the current ExecutionContext base as a
    // placeholder â€” only the JIT path consults frameRbp.
    int32_t suspendId = static_cast<int32_t>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])]);
    void* rbp = (instr.callArgs.size() > 1)
        ? reinterpret_cast<void*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val)
        : nullptr;
    phorm_actor_set_suspend(suspendId, rbp);
}

// ============================================================================
// Parallel Intrinsics
// ============================================================================

int64_t Interpreter::executeFunction(Function* func, const std::vector<int64_t>& args) {
    // Create a fresh execution context with its own stack
    ExecutionContext ctx;
    ctx.initializeStack();

    // Push null sentinel return point
    ctx.cpu.gpr[x64::RSP] -= 8;
    *reinterpret_cast<ReturnPoint**>(ctx.cpu.gpr[x64::RSP].val) = nullptr;

    // Set up parameter registers
    size_t numRegArgs = std::min(args.size(), x64::NUM_PARAM_REGS);
    for (size_t i = 0; i < numRegArgs; ++i) {
        ctx.cpu.gpr[x64::PARAM_REG[i]] = args[i];
    }

    // Set entry point
    ctx.currentFunction = func;
    ctx.pc = func->entryBlock;
    ctx.instrIndex = 0;
    // Return points are already built on the shared instructions by the main context.
    // instr.returnPoint pointers are stable (main context's vector doesn't reallocate).

    // Run to completion
    while (ctx.pc) {
        if (ctx.instrIndex >= ctx.pc->instructions.size()) {
            break;
        }
        Instruction& instr = ctx.pc->instructions[ctx.instrIndex++];
        executeInstr(ctx, instr);
    }

    // Return value lives in RAX at function exit.
    return ctx.cpu.gpr[x64::RAX].val;
}

// ============================================================================
// Thread Intrinsics
// ============================================================================

void Interpreter::intrinsic_thread_spawn(ExecutionContext& ctx, Instruction& instr) {
    int64_t closureAddr = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    ctx.cpu.gpr[x64::RAX] = phorm_thread_spawn(closureAddr);
}

void Interpreter::intrinsic_thread_join(ExecutionContext& ctx, Instruction& instr) {
    int64_t handle = ctx.cpu.gpr[hwIndex(instr.callArgs[0])];
    phorm_thread_join(handle);
}

void Interpreter::intrinsic_thread_count(ExecutionContext& ctx, Instruction& /*instr*/) {
    ctx.cpu.gpr[x64::RAX] = phorm_thread_count();
}

// No mutex / condvar handlers: `Mutex` and `CondVar` are library types that
// reach the OS by FFI, so the interpreter executes them through its ordinary
// extern-call path with nothing to dispatch here.

// ============================================================================
// Macro kernel â€” comptime syntax-arena intrinsics
// ============================================================================
// Each handler assumes g_comptimeSyntaxArena is non-null -- TypeChecker sets it before invoking
// the comptime evaluator (evaluateRunBlock / evaluateInsertSource). If a
// non-comptime context were ever to dispatch one of these, the type
// checker's COMPTIME_ONLY rule on `Syntax` would have already rejected
// the program, so reaching here with the arena nulled is an internal-
// compiler-error condition.

// Lift an int64 to a Syntax LITERAL node registered in the arena.
void Interpreter::intrinsic_syn_int_lit(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_syn_int_lit(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

void Interpreter::intrinsic_syn_str_lit(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_syn_str_lit(
        reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val));
}

void Interpreter::intrinsic_syn_float_lit(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_syn_float_lit(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

void Interpreter::intrinsic_syn_bool_lit(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_syn_bool_lit(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

// The macro template-expansion machinery (InstFill + resolveTypeExpr /
// expandChildList / fillHolesInPlace / resolveSpliceFill / parseToSyntaxHandle)
// lives in macro_intrinsics.cpp, behind the `phorm_*` C entry points. The
// Interpreter intrinsics below are thin wrappers onto those.
// __syn_list_lit(Syntax* buf, size_t n) â€” register a list payload (N
// existing Syntax handles) as a single arena entry. The returned handle
// expands to its N children when used as a fill for a SPLICE_LIST_EXPR
// placeholder. callArgs[0]=buf (Syntax*, treated as int64_t* of N handles),
// [1]=n.
void Interpreter::intrinsic_syn_list_lit(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_syn_list_lit(
        reinterpret_cast<const int64_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val),
        ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
}

// __syn_str_list_lit(char** buf, size_t n) â€” register a list payload
// where each element is a `char*`. We lift each char* to a
// STRING_LITERAL Node (interning the bytes via ISymbol), register the
// node in the arena, and bundle the resulting handles as a list. The
// SPLICE_LIST_EXPR's mode is what later directs resolveSpliceFill /
// expandChildList to parse_stmt each element at apply time.
void Interpreter::intrinsic_syn_str_list_lit(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_syn_str_list_lit(
        reinterpret_cast<const char* const*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val),
        ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
}

// __syn_instantiate(int template_id, size_t n_fills, Syntax* fills):
// clone the arena's template at template_id, fill its placeholders from
// the supplied fill handles, register the result, return the new handle.
// callArgs[0]=template_id, [1]=n_fills, [2]=fills (pointer to n_fills Ã—
// 8-byte Syntax handles in caller's stack frame). Each fill is either a
// single-Node entry (single splice â€” replaces one placeholder) or a list
// entry (list splice â€” expands inline at sequence-shaped positions).
// Same C-style "size_t + pointer" idiom memcpy uses to pass variable-
// length data without compiler knowledge of Array<T>.
void Interpreter::intrinsic_syn_instantiate(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_syn_instantiate(
        ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val,
        ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val,
        reinterpret_cast<const int64_t*>(ctx.cpu.gpr[hwIndex(instr.callArgs[2])].val));
}

// ============================================================================
// Macro kernel -- gensym + parse_expr / parse_stmt / parse_type
// ============================================================================
//
// `gensym(prefix)` mints a fresh identifier guaranteed unique within the
// current compile: the name has the form `prefix$N` where N is a per-
// arena monotonic counter. The `$` is structurally unreachable from
// user source (the lexer never emits an IDENT containing `$`), so the
// gensym'd name cannot collide with any user-written identifier by
// construction. Returns a Syntax handle wrapping a LITERAL IDENTIFIER
// node; the typical use is `int $g = â€¦;` at a VAR_DECL name position
// inside a quote, where __syn_instantiate stamps the gensym'd name
// into the VAR_DECL.
//
// `parse_expr` / `parse_stmt` / `parse_type` re-enter the Phorm parser
// on a sub-buffer of source text and return a Syntax handle for the
// resulting AST. Failures surface as compiler diagnostics.

void Interpreter::intrinsic_gensym(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_gensym(
        reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val));
}

void Interpreter::intrinsic_parse_expr(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_parse_expr(
        reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val));
}

void Interpreter::intrinsic_parse_stmt(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_parse_stmt(
        reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val));
}

void Interpreter::intrinsic_parse_type(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_parse_type(
        reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val));
}

// `compile_error(char* msg) -> Syntax` â€” emit a compile-time
// diagnostic from inside a `#literal` handler (or any Syntax-returning
// comptime function) and return a sentinel Syntax handle. The substrate
// recognizes the sentinel as "diagnostic already reported, don't double-
// surface at the splice site". Compile errors are diagnostics, not
// runtime Result values.
// `__decoratee() -> Syntax` -- decorator substrate. Returns the
// arena handle of the declaration being decorated, set by TypeChecker
// immediately before comptime-evaluating the synthesized
// `decoratorExpr(__decoratee())` form. Outside a decorator expansion
// the thread-local is -1 (an invalid Syntax handle); the substrate
// only generates calls to this intrinsic from inside its own
// expansion, so user code never sees the invalid value.
void Interpreter::intrinsic_decoratee(ExecutionContext& ctx, Instruction& instr) {
    (void)instr;
    ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(g_currentDecoratee);
}

void Interpreter::intrinsic_compile_error(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_compile_error(
        reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val));
}

// ============================================================================
// Type reflection intrinsics
// ============================================================================
// Each takes a `Syntax` handle wrapping a TYPE_REF node (the carrier
// `parse_type` returns and that user-space type-position macros pass
// around). The intrinsic unwraps the TYPE_REF to get the carried
// `TypeInfo*`, then inspects it via the same accessor surface the
// type-checker uses internally. Errors emit a compile-time diagnostic
// and return a sentinel (-1 / null) so the calling Phorm handler bails
// without double-reporting.

// `expected_type() -> Syntax` â€” returns a TYPE_REF Syntax handle wrapping
// the type the surrounding context expects at the splice site, or -1 (null
// handle) if there is none. TypeChecker pushes the expected type onto
// `g_comptimeExpectedType` around each expression-context GRAFT_DIRECTIVE
// comptime eval; the handler reads it here. Outside a comptime macro
// context (or where no target type flows through) the thread-local is
// null and we return -1. The handle is registered in the active comptime
// SyntaxArena, so it composes with the existing _type_* reflection
// intrinsics (name, field_count, field_name, etc.).
void Interpreter::intrinsic_expected_type(ExecutionContext& ctx, Instruction& instr) {
    (void)instr;
    ctx.cpu.gpr[x64::RAX] = phorm_expected_type();
}

// `is_valid(Syntax) -> bool` â€” true iff the handle is non-negative.
// Negative handles are the codebase-wide failure sentinel (compile_error
// returns -1; expected_type returns -1 when no context type is available;
// other Syntax-returning intrinsics use -1 on failure too). Lets handlers
// short-circuit before passing a Syntax to `name()` / `_type_*` /
// `_decl_*` â€” which themselves emit a "invalid Syntax handle (negative)"
// diagnostic and would double-report on top of whatever upstream failure
// produced the -1.
void Interpreter::intrinsic_syntax_is_valid(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_syntax_is_valid(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

// `_type_has_trait(Syntax, char*) -> bool` â€” Syntax-based trait check.
// Mirrors the comptime intrinsic `hasTrait<T>("NAME")` but takes a
// TYPE_REF Syntax handle rather than a type parameter, so library
// macro handlers can introspect a runtime-resolved type (e.g. the
// one expected_type() returns) for trait flags like HAS_DEFAULT_CTOR,
// HAS_DESTRUCTOR, HASHABLE, etc.
void Interpreter::intrinsic_type_has_trait(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_type_has_trait(
        ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val,
        reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val));
}

// `module_has_sig(char* signature, char* "mod.fn") -> int` -- the
// generator-facing form of the `module_has<Sig>` fold. See macro_intrinsics.h.
void Interpreter::intrinsic_module_has_sig(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_module_has_sig(
        reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val),
        reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val));
}

// `module_has_sig_text(char* signature, char* "mod.fn") -> char*` -- "" or the
// whole diagnostic. ISymbol-backed, so the pointer outlives the call.
void Interpreter::intrinsic_module_has_sig_text(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_module_has_sig_text(
        reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val),
        reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val)));
}

// `module_dir_path(char* spec) -> char*` -- the directory `#module_dir spec` imports from, or "".
void Interpreter::intrinsic_module_dir_path(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_module_dir_path(
        reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val)));
}

// `module_alias_module(char* "mod.Type", char* "Alias") -> char*` -- the module
// defining that scoped alias's target, or "". See macro_intrinsics.h.
void Interpreter::intrinsic_module_alias_module(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = reinterpret_cast<int64_t>(phorm_module_alias_module(
        reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val),
        reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val)));
}

// `_type_kind(Syntax t) -> int` â€” returns the TypeInfo::Kind enum value
// as an int. The Phorm-side `TypeKind` enum mirrors this numbering.
void Interpreter::intrinsic_type_kind(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_type_kind(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

// `_type_name(Syntax t) -> char*` â€” returns the type's name. The pointer
// is ISymbol-backed (stable for the process lifetime), so the caller
// can hold it without copying.
void Interpreter::intrinsic_type_name(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_type_name(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

// `_type_field_count(Syntax t) -> size_t` â€” for STRUCT/ENUM types,
// returns the number of fields/variants. For other kinds returns 0
// (not an error â€” the caller may want to test before iterating).
void Interpreter::intrinsic_type_field_count(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_type_field_count(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

// `_type_field_name(Syntax t, size_t i) -> char*` â€” returns the i-th
// field's name. Out-of-range indices emit a diagnostic and return "".
void Interpreter::intrinsic_type_field_name(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_type_field_name(
        ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val, ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
}

// `_type_field_type(Syntax t, size_t i) -> Syntax` â€” returns a fresh
// TYPE_REF Syntax handle wrapping the i-th field's type. The returned
// handle can be passed to other reflection intrinsics or spliced into a
// quote body via `$`-lift at type position.
void Interpreter::intrinsic_type_field_type(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_type_field_type(
        ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val, ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
}

// =====================================================================
// Decl-shape reflection on Syntax handles.
//
// The `_type_*` intrinsics operate on a Syntax wrapping a TYPE_REF
// (resolved TypeInfo). Decorator handlers receive a Syntax wrapping
// the *un-type-checked* AST decl directly â€” STRUCT_DECL, FUNCTION_
// DECL, ENUM_DECL, VAR_DECL. The intrinsics below read AST-level
// facts (name, kind, params, fields, variants) so a decorator can
// derive a helper or wrapper from the decoratee's shape.
//
// Mutation is one primitive: `_decl_rename` clones the node with a
// fresh name. That's enough for the canonical `@memoize` shape:
// rename the original to `_<name>_impl`, splice it back, and emit a
// wrapper under the original name that delegates to it.
// =====================================================================

// `_decl_kind(Syntax) -> int` â€” returns the raw NodeKind enum value of
// the wrapped decl, or -1 if the handle is invalid. The Phorm-side
// caller compares against `NodeKind::*` constants exposed via the ast
// reflection module.
void Interpreter::intrinsic_decl_kind(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_kind(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

// `_decl_name(Syntax) -> char*` â€” returns the wrapped decl's name as
// an ISymbol-backed C string (stable for the process lifetime). Empty
// string for unsupported kinds or null handle.
void Interpreter::intrinsic_decl_name(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_name(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

// `_decl_rename(Syntax, char*) -> Syntax` â€” clones the wrapped decl
// with `name` set to the given identifier. Used to split the original
// out from under its public name (e.g. `_decl_rename(fn, "_add_impl")`)
// so a wrapper can take over the original name.
void Interpreter::intrinsic_decl_rename(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_rename(
        ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val,
        reinterpret_cast<const char*>(ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val));
}
// Param/return types are read off `functionDecl.type` (a function-
// pointer TypeInfo whose `fields.types` carries [returnType, param0,
// â€¦, paramN-1]). Pre-type-check, the parser already populated this
// for explicitly-typed function decls.

void Interpreter::intrinsic_decl_param_count(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_param_count(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

void Interpreter::intrinsic_decl_param_name(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_param_name(
        ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val, ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
}

void Interpreter::intrinsic_decl_param_type(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_param_type(
        ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val, ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
}

// `_decl_body_stmt_count(Syntax) -> size_t` â€” number of statements
// in the FUNCTION_DECL's body BLOCK. Pairs with `_decl_body_stmt`
// for indexed access; together they let macros enumerate the body's
// statements without `$body` nesting them in a sub-block. This is
// what enables flat statement splice via the Phorm-side helper
// `body_stmts(s) -> Syntax[]` â€” needed for macros that want to
// interleave their own code with the user's body in the SAME block
// scope (e.g., set-of-scopes hygiene demonstrations).
void Interpreter::intrinsic_decl_body_stmt_count(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_body_stmt_count(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

// `_decl_body_stmt(Syntax, size_t) -> Syntax` â€” i-th statement of the
// function body as a fresh Syntax handle. Out-of-range emits a
// comptime diagnostic and returns the invalid sentinel.
void Interpreter::intrinsic_decl_body_stmt(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_body_stmt(
        ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val, ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
}

// `_decl_body(Syntax) -> Syntax` â€” returns a Syntax handle wrapping
// the FUNCTION_DECL's body (a BLOCK node). Lets handlers inspect or
// re-emit a function's existing body â€” needed for patterns like
// `@instrument` that walk the body to insert tracing before every
// `return`, or `@trace` that emits a copy of the body with extra
// statements interleaved. The returned handle's lifetime is the
// comptime arena's; the wrapped BLOCK is a clone, so the original
// AST is unaffected.
void Interpreter::intrinsic_decl_body(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_body(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

void Interpreter::intrinsic_decl_return_type(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_return_type(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

// Struct-shaped accessors. The wrapped node must be STRUCT_DECL.
// Reads `structDecl.fieldDecls` directly (each FIELD_DECL carries
// name + typeInfo).

void Interpreter::intrinsic_decl_field_count(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_field_count(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

void Interpreter::intrinsic_decl_field_name(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_field_name(
        ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val, ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
}

void Interpreter::intrinsic_decl_field_type(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_field_type(
        ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val, ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
}

// Enum-shaped accessors. The wrapped node must be ENUM_DECL. Reads
// `enumDecl.variants` (each Variant holds name + payloadType which
// is null for payloadless variants) and `enumDecl.tagType`.

void Interpreter::intrinsic_decl_variant_count(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_variant_count(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

void Interpreter::intrinsic_decl_variant_name(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_variant_name(
        ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val, ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
}

void Interpreter::intrinsic_decl_variant_has_payload(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_variant_has_payload(
        ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val, ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
}

void Interpreter::intrinsic_decl_variant_payload_type(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_variant_payload_type(
        ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val, ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
}

// Generic-parameter accessors. Works uniformly on FUNCTION_DECL,
// STRUCT_DECL, ENUM_DECL â€” each carries its own `typeParams` list
// (e.g., `["T"]` for `function<T>`, `struct<T>`, `enum<T>`).
// `valueParams` (non-type template parameters, NTTP) is currently
// only meaningful for FUNCTION_DECL (e.g., `function<T, size_t N>`).

void Interpreter::intrinsic_decl_type_param_count(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_type_param_count(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

void Interpreter::intrinsic_decl_type_param_name(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_type_param_name(
        ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val, ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
}

void Interpreter::intrinsic_decl_value_param_count(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_value_param_count(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

void Interpreter::intrinsic_decl_value_param_name(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_value_param_name(
        ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val, ctx.cpu.gpr[hwIndex(instr.callArgs[1])].val);
}

void Interpreter::intrinsic_decl_tag_type(ExecutionContext& ctx, Instruction& instr) {
    ctx.cpu.gpr[x64::RAX] = phorm_decl_tag_type(ctx.cpu.gpr[hwIndex(instr.callArgs[0])].val);
}

