#include <transphorm/jit_emitter_self.h>

#include <inphorm/enc_table.h>
#include <inphorm/encode_dispatch.h>   // emit_synth / emit_instr
#include <inphorm/encode_primitives.h> // plan_auto_sib / modrm_byte (shared ModR/M+SIB packing)
#include <inphorm/instr_format.h>   // inphorm::formatInstr (captureListing)
#include <inphorm/instr_table.h>
#include <inphorm/mem_access.h>     // readsConstantPool
#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg.h>           // hwIndex (the clobber audit's register names)
#include <inphorm/x64_regs.h>

#include <transphorm/bump_arena.h>                   // emit-scratch arena (BumpAlloc)
#include <transphorm/callable_registry.h>         // for CallableInfo::ImplKind in CALL
#include <transphorm/emit_pass_timer.h>               // PHORM_EMIT_TIMINGS: emit() sub-phases
#include <transphorm/fixup.h>                         // address fixups: what a field addresses
#include <transphorm/ir_access.h>                     // InstrAccess: the PREEMPT_CHECK payload
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/jit_compiler.h>
#include <transphorm/jit_emit_context.h>          // for JitEmitContext
#include <transphorm/op_registry.h>               // runtime-emitter dispatch
#include <transphorm/phorm_flags.h>               // kTraceBlocks / kTraceInstrSize / kSelfEmit*
#include <transphorm/pool_table.h>                // LEA_TABLE_RC's pool entries
#include <transphorm/type_registry.h>             // for TypeRegistry::getById in DROP

#include <transphorm/cfg/transforms/emit_passes.h> // normalize_commutative_rr (asm payload)
#include <transphorm/cfg/verify.h>                   // phorm_verify: the clobber audit's finding

#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <cstring>
#include <string>
#include <atomic>
#include <mutex>
#include <cstdio>
#include <stdexcept>
#include <cstdlib>
#include <algorithm>

// `encode_row` is declared in `inphorm/encode_dispatch.h` (included above).
// It takes `const EncoderInstruction&` ; `Instruction&` upcasts to it
// implicitly.

// ----------------------------------------------------------------------------
// Progress stats. PHORM_SELF_EMIT_STATS=1 prints ok/bail counts + top
// bail reasons at process exit.
//
// Internal linkage : everything in this file is `static`-qualified
// rather than wrapped in an anonymous namespace. Plain `static` here is
// equally hidden but lets row_for / emit_synth / emit_instr below stay
// extern (jit_compiler.cpp's stub builders reach into them) without
// awkward "close the anonymous namespace, reopen it" sandwiches.
// ----------------------------------------------------------------------------

static std::atomic<size_t>                         g_self_emit_ok{0};
static std::atomic<size_t>                         g_self_emit_bail{0};
static std::mutex                                  g_bail_reasons_mu;
static std::unordered_map<std::string, size_t>     g_bail_reasons;

static void note_bail(const std::string& reason) {
    g_self_emit_bail.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(g_bail_reasons_mu);
    ++g_bail_reasons[reason];
}

// Stats summary printer. Wired via std::atexit at first registration so
// PHORM_SELF_EMIT_STATS prints the totals + top bail reasons at process
// exit. Plain free function ; no static-storage-destructor trick needed,
// so no anonymous namespace just to hide a sentinel type.
static void dump_self_emit_stats() {
    // No flag read here: registration (below) is gated on kSelfEmitStats while
    // it is still alive, so reaching this handler already means stats are on.
    // Reading the Flag at process exit is a static-destruction-order hazard --
    // the Flag (a global in another TU) may already be torn down, making
    // asBool() throw "not a bool flag" during atexit -> std::terminate.
    size_t ok    = g_self_emit_ok.load();
    size_t bail  = g_self_emit_bail.load();
    size_t total = ok + bail;
    double pct   = (total == 0) ? 0.0 : (100.0 * ok / total);
    std::fprintf(stderr,
        "[self-emit] funcs : ok=%zu bail=%zu total=%zu (%.1f%% self)\n",
        ok, bail, total, pct);
    std::lock_guard<std::mutex> lock(g_bail_reasons_mu);
    std::vector<std::pair<std::string, size_t>> sorted(
        g_bail_reasons.begin(), g_bail_reasons.end());
    std::sort(sorted.begin(), sorted.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    size_t cap = sorted.size() < 30 ? sorted.size() : 30;
    for (size_t i = 0; i < cap; ++i) {
        std::fprintf(stderr,
            "[self-emit]   %5zu  %s\n",
            sorted[i].second, sorted[i].first.c_str());
    }
}

// Process-wide atexit registration for the stats dump. Registered LAZILY from
// emit() (see maybe_register_stats_atexit) rather than at static-init: an
// atexit handler registered before the kSelfEmitStats Flag is constructed would
// run AFTER that Flag is destroyed at process exit (LIFO teardown), and reading
// a torn-down Flag throws. Registering at runtime -- after all static Flags
// exist -- guarantees the handler runs before they are destroyed.
static std::once_flag g_self_emit_atexit_once;
static void maybe_register_stats_atexit() {
    std::call_once(g_self_emit_atexit_once, [] {
        if (kSelfEmitStats) std::atexit(&dump_self_emit_stats);
    });
}

static JitSelfEmitResult bail(const std::string& reason) {
    note_bail(reason);
    JitSelfEmitResult r;
    r.ok = false;
    r.bailReason = reason;
    if (kSelfEmitTrace) {
        std::fprintf(stderr, "[self-emit] BAIL %s\n", reason.c_str());
        std::fflush(stderr);
    }
    return r;
}

// row_for / emit_synth / emit_instr live in inphorm/encode_dispatch.cpp
// (they only need EncoderInstruction + the encoder table). Header
// `inphorm/encode_dispatch.h` declares them for callers in transphorm /
// platphorm.

// JCC-erratum mitigation.
//
// Skylake-era cores (SKL through CFL) suffer a DSB invalidation when a
// branch instruction (Jcc / JMP / CALL / RET / fused cmp+jcc) crosses
// or ends on a 32B boundary. Intel ships a microcode update that just
// disables a DSB feature when the affected pattern is detected, which
// is what we're avoiding: the workaround is to insert a NOP pad before
// the branch so it lands wholly within one 32B region.
//
// We only call this for branches the self-emitter actually emits (bare
// X86_Jcc / X86_JMP). The fused CMP_RI_J* / TEST_RR_J* super-instructions
// never reach the self-emit path -- peephole's Pass 2 gate skips fusion
// when JIT is enabled (see SelfEmitKind::INVARIANT_VIOLATION in the
// switch below).
//
// Sizes are fixed by encoding : Jcc rel32 = 6 bytes (0x0F + opcode +
// 4-byte disp), JMP rel32 = 5 bytes (0xE9 + 4-byte disp).
// emit-pad-before=FN:BI:N[;FN:BI:N...], parsed once: N NOP bytes before emitted block BI of
// function FN, for each spec. Several specs shift several functions in ONE compile, which is
// what lets one A/B config move every variant of an experiment by the same offset; `;`, not
// `,`, because ab.phorm's config syntax already splits env assignments on commas. A
// malformed spec throws rather than silently probing nothing.
struct PadProbe { std::string fn; size_t bi = 0; size_t len = 0; };
static const std::vector<PadProbe>& padProbes() {
    static const std::vector<PadProbe> probes = [] {
        std::vector<PadProbe> out;
        const std::string all = kEmitPadBefore.asStr();
        size_t start = 0;
        while (start < all.size()) {
            size_t sep = all.find(';', start);
            if (sep == std::string::npos) sep = all.size();
            const std::string v = all.substr(start, sep - start);
            start = sep + 1;
            const size_t c2 = v.rfind(':');
            const size_t c1 = (c2 == std::string::npos || c2 == 0) ? std::string::npos : v.rfind(':', c2 - 1);
            if (c1 == std::string::npos || c1 == 0 || c2 + 1 >= v.size())
                throw std::runtime_error("emit-pad-before: expected FN:BI:N, got '" + v + "'");
            PadProbe r;
            r.fn = v.substr(0, c1);
            r.bi = std::stoul(v.substr(c1 + 1, c2 - c1 - 1));
            r.len = std::stoul(v.substr(c2 + 1));
            out.push_back(r);
        }
        return out;
    }();
    return probes;
}

static size_t pad_for_jcc_erratum(MachBuffer& mb, size_t branch_size) {
    // PHORM_JCC_ERRATUM=0 disables the mitigation entirely (matches the clang
    // / MSVC default). Read once -- consistent across every relaxation round.
    static const bool erratumOn = kJccErratum.asBool();
    if (!erratumOn) return 0;
    size_t cursor = mb.size();
    size_t mod = cursor & 31;
    // bad if the branch crosses (mod + sz > 32) or ends exactly on the
    // 32B boundary (mod + sz == 32). Both reduce to (mod + sz) > 31
    // when sz <= 32 -- but we treat == 32 separately to make the rule
    // explicit and match Intel's "crosses or ends on" wording.
    bool crosses = (mod + branch_size) > 32;
    bool ends_on = (mod + branch_size) == 32;
    if (!crosses && !ends_on) return 0;
    // Pad to the next 32B boundary. After the pad the branch's first
    // byte lands at offset 0 of a fresh 32B region; with branch_size
    // <= 32 it can neither cross nor end-on. align() with a 31-byte
    // budget always succeeds because we KNOW cursor is not 32-aligned
    // (we got here because mod + sz > 31).
    const size_t before = mb.size();
    mb.align(32, 31);
    return mb.size() - before;
}

// The captureListing line for a direct call / tail-jmp record (one whose
// instruction carries FLAG_CALL_DIRECT_REL32 and the callee funcId in `imm`).
//
// The line names the callee: `call rel32 ; funcId=4399` identifies it only to
// someone holding this process's dispatch table, so a reader of the dump --
// bench/ladder.phorm, which turns dump lines into `#asm` rungs -- could not
// name the target.
//
// All three of name / sig / ovl are load-bearing for that consumer, because
// `#asm CALL name;` resolves the bare name through `getOverloads(name).front()`
// (the LABEL arm of the ASM_BLOCK case in irgen_stmts.cpp). A bare `begin` is
// shared by every container's iterator ctor, so transcribing one without
// knowing the count would bind the FIRST overload, call a different function
// and still produce a plausible number. The count lets the consumer refuse
// instead. `sig` is the mangled form the section banner already uses, so a
// reader can tell WHICH overload this site actually called.
static void render_direct_call(int64_t funcId, bool isTail,
                               const JitEmitContext& emitCtx, std::string* L) {
    if (!L) return;
    L->append(isTail ? "  jmp rel32  ; " : "  call rel32  ; ");
    L->append(callNoteText(static_cast<uint32_t>(funcId), emitCtx.callables));
    L->push_back('\n');
}

// Which prologue gets a probe (a frame over one page; one this size or smaller cannot step over
// the guard page) is InstrAccess::getsStackProbe, shared with the clobber masks.
static constexpr int64_t kStackProbePage = InstrAccess::kStackProbePage;

// Touch one byte in every page between the current RSP and the bottom of a
// frame of `frameSize`, in DESCENDING order, so the guard page is stepped on
// instead of skipped.
//
// Why this is needed at all: a thread stack is RESERVED address space that the
// OS commits lazily. At the edge of the committed part sits a guard page; a
// write to it faults, the OS commits more stack, moves the guard down, and the
// program continues -- that is the entire stack-growth mechanism, and it only
// works if the guard page is actually written. A single `sub rsp, N` with
// N > 4096 moves the pointer past the guard page, so the first write lands in
// reserved-but-uncommitted memory with no guard on it. The OS sees a wild
// write rather than stack growth, and the process dies with no diagnostic.
// (This is exactly what MSVC's __chkstk does -- it emits `call __chkstk` for
// any frame over a page -- and what GCC/Clang emit inline under
// -fstack-clash-protection. On Linux the same hazard is CVE-2017-1000364.)
//
// Inline rather than `call __chkstk`: SysV has no such helper, so an inline
// walk is required there regardless, and one mechanism for both targets beats
// two that must be kept in agreement. It also needs no symbol resolution at
// JIT time. `or [mem], 0` is a read-modify-write that leaves the contents alone
// and touches only the flags, which are dead in a prologue.
// A LOOP rather than an unrolled run of touches, for two reasons. Unrolled
// output grows with the frame (a 128 KB frame would be 32 touches), and
// Windows UNWIND_INFO stores SizeOfProlog in a SINGLE BYTE -- a long enough
// prologue simply cannot be described, and the registration filter would
// reject the function. This shape is a constant 32 bytes for every frame size,
// which also keeps jit_unwind.cpp's offset model exact instead of
// size-dependent.
//
// Registers: RAX and R11 only, both scratch in a prologue under Win64 and SysV
// alike (arguments arrive in RCX/RDX/R8/R9 and RDI/RSI/RDX/RCX/R8/R9
// respectively, and neither ABI passes anything in R11). Flags are dead here.
// Not in the IR, so its writes reach the function's clobber mask through
// InstrAccess::stackProbeWrites, which must name exactly these two (checked below).
static constexpr uint32_t kStackProbeBytes = 32;

static void emit_stack_probes(int64_t frameSize, MachBuffer& mb, std::string* L) {
    //   lea  r11, [rsp - frameSize]   ; bottom of the frame
    //   mov  rax, rsp
    // L:
    //   sub  rax, 4096                ; step down exactly one page
    //   cmp  rax, r11
    //   jbe  done                     ; stop AT the bottom, never below it
    //   or   qword [rax], 0           ; touch: RMW, contents preserved
    //   jmp  L
    // done:
    //   or   qword [r11], 0           ; the bottom page itself
    const size_t start = mb.size();
    if (L) {
        L->append("  ; --- stack probe (frame ");
        L->append(std::to_string(frameSize));
        L->append(" > one page): walk each page down to the frame bottom ---\n");
    }
    // Every instruction from its row; the 32 bytes the unwind model hard-codes need
    // `sub rax, imm32` in RAX's accumulator form and the two branches short.
    const VReg rax = physGpr(x64::RAX);
    const VReg r11 = physGpr(x64::R11);
    const VReg rsp = physGpr(x64::RSP);
    if (!(PhysRegSet{rax, r11} == InstrAccess::stackProbeWrites()))
        throw std::logic_error("emit_stack_probes: its registers are not InstrAccess::stackProbeWrites, "
                               "so the clobber masks miss what it writes");
    auto emit = [&](Op op, VReg rd, VReg rs1, int64_t imm, int32_t disp) {
        EncoderInstruction t{};
        t.op   = op;
        t.rd   = rd;
        t.rs1  = rs1;
        t.imm  = imm;
        t.disp = disp;
        t.size = 8;
        if (!emit_instr(t, mb)) {
            throw std::runtime_error(std::string("emit_stack_probes: no row for ") +
                                     kInstrTable[static_cast<size_t>(op)].mnemonic);
        }
    };
    // A short branch to `target`. Its label rides in `imm`, as an #asm branch's does,
    // so the listing names the target.
    auto branch = [&](Op op, LabelId target) {
        EncoderInstruction t{};
        t.op   = op;
        t.imm  = static_cast<int64_t>(target);
        t.rel8 = true;
        if (!emit_instr(t, mb)) {
            throw std::runtime_error(std::string("emit_stack_probes: no row for ") +
                                     kInstrTable[static_cast<size_t>(op)].mnemonic);
        }
        mb.use(target, RelKind::Rel8);
    };
    const LabelId loop = mb.label();
    const LabelId done = mb.label();

    emit(Op::LEA_R, r11, rsp, 0, static_cast<int32_t>(-frameSize));
    emit(Op::MOV_RR, rax, rsp, 0, 0);
    mb.bind(loop);
    emit(Op::SUB_RI, rax, rax, kStackProbePage, 0);
    emit(Op::CMP_RR, rax, r11, 0, 0);       // the post-emit_prepare `cmp rd, rs1` slots
    branch(Op::X86_JBE, done);
    emit(Op::OR_MI, rax, NO_REG, 0, 0);
    branch(Op::X86_JMP, loop);
    mb.bind(done);
    emit(Op::OR_MI, r11, NO_REG, 0, 0);

    // The unwind metadata hard-codes this length; a drift here would put the
    // unwind codes on the wrong bytes, so fail loudly at build time instead.
    if (mb.size() - start != kStackProbeBytes) {
        throw std::runtime_error(
            "emit_stack_probes: emitted " + std::to_string(mb.size() - start) +
            " bytes, but jit_unwind.cpp models " + std::to_string(kStackProbeBytes));
    }
}

// A fixed-operand row (CQO, MOVZX_EAX_AH, ...): no operand slots, its bytes are the row's.
static bool emit_fixed(Op op, MachBuffer& mb) {
    EncoderInstruction t{};
    t.op = op;
    return emit_instr(t, mb);
}

// SETcc : `setcc r8` + `movzx r64, r8`. Two emit_instr calls; one where the register was
// zeroed ahead of the compare (FLAG_SETCC_BYTE).
static void emit_setcc_with_zext(const EncoderInstruction& instr, MachBuffer& mb) {
    // emit_instr forces the setcc to a size=1 encoding so build_rex emits the
    // mandatory REX for a spl/bpl/sil/dil destination (see its SETCC_ZEXT
    // branch) -- otherwise `sete dil` decodes as `sete bh`. Nothing to do here
    // but append the zero-extend.
    if (!emit_instr(instr, mb)) return;
    if (instr.hasFlag(FLAG_SETCC_BYTE)) return;
    // movzx rd, r8(rd) -- MOVX_RR with size=1, unsigned, rd=rs1=instr.rd.
    EncoderInstruction movx{};
    movx.op   = Op::MOVX_RR;
    movx.rd   = instr.rd;
    movx.rs1  = instr.rd;
    movx.size = 1;
    movx.flags = 0;     // unsigned
    emit_instr(movx, mb);
}

// ============================================================================
// Public entry point
// ============================================================================

// Emit scratch : build a BumpAlloc<T> from the per-function arena (null ->
// global fallback via BumpAlloc's HasFallback default).
template<class T> static BumpAlloc<T> emitScratchAlloc(BumpArena* a) {
    return a ? BumpAlloc<T>{*a} : BumpAlloc<T>{};
}

// Innermost-loop-header padding strategy, selected by PHORM_LOOP_ALIGN_STRATEGY.
// Production compilers all align innermost loops only (RyuJIT/LLVM/GCC) and differ
// mainly in the padding BUDGET; this makes that budget a swappable lever so the
// bench harness can pick the winner empirically (the microarch effect is too
// subtle to model -- e.g. sha1 is 2-DSB-window at offset 12 yet still slow, so
// window-count alone does not predict it).
enum class LoopAlignStrat { Boundary32, Line64, Line64Min, Line64All, Orig, Ryujit, MinChunk, Gcc16, None };

static LoopAlignStrat parseLoopAlignStrat() {
    // Default = boundary32 (budget 31/31/7, pad-to-boundary), matching LLVM's
    // alignBlocks: no loop-size input and no byte cap on the pad.
    //
    // The aim is PLACEMENT STABILITY. A size-derived budget (minchunk's 15/7/3/1)
    // refuses a pad it cannot afford -- e.g. a 50-byte body needing 11 bytes gets
    // a budget of 7 -- so whether the hot loop ends up on a 32B boundary depends on
    // the address the function happened to land at, i.e. on the size of whatever
    // was emitted before it, and an unrelated codegen change elsewhere moves a
    // byte-identical function's timing (qsort's hot loop: 25685..27864 under
    // minchunk, 26031 / 25998 with the pad paid unconditionally). Aligning
    // unconditionally is also faster on average (qsort -6.7%).
    static const std::string s = kLoopAlignStrategy.asStr();
    if (s.empty() || s == "boundary32") return LoopAlignStrat::Boundary32;
    if (s == "line64" || s == "line64min" || s == "line64all") {
        // A 64B line is only visible from inside the function if the function starts on one.
        if (kFuncBaseAlignFlag.asInt() < 64)
            throw std::runtime_error("loop-align-strategy=" + s + " needs func-base-align >= 64");
        if (s == "line64all") return LoopAlignStrat::Line64All;
        return s == "line64" ? LoopAlignStrat::Line64 : LoopAlignStrat::Line64Min;
    }
    if (s == "minchunk") return LoopAlignStrat::MinChunk;
    if (s == "orig")     return LoopAlignStrat::Orig;
    if (s == "ryujit")   return LoopAlignStrat::Ryujit;
    if (s == "gcc16")    return LoopAlignStrat::Gcc16;
    if (s == "none")     return LoopAlignStrat::None;
    throw std::runtime_error("loop-align-strategy: unknown value '" + s + "'");
}

// PHORM_VERIFY with ipa-clobber: every caller-saved register a function's emitted code writes must
// be in its clobber mask, by which its callers keep values in the other caller-saved registers
// across a call to it. The mask is computed from the IR, and code the emitter adds on its own is
// not in the IR: a register missing from the mask is a caller's value silently overwritten.
// Every encoded instruction reports its writes through g_encodeWriteSink (encode_dispatch.h), and
// each IR instruction whose lowering wrote a register beyond what the IR says it writes is noted,
// so a finding names where the code came from.
struct EmitClobberAudit {
    bool on = false;
    PhysRegSet written{};
    PhysRegSet* prevSink = nullptr;
    std::vector<std::pair<VReg, std::string>> lowerings;   // a register, the first IR instruction
                                                           // whose lowering wrote it beyond the IR

    explicit EmitClobberAudit(const Function& func) : prevSink(g_encodeWriteSink) {
        static const bool ipaClobber = kIpaClobber.asBool();
        on = ipaClobber && func.clobberMaskComputed && phorm_verify::enabled();
        if (on) g_encodeWriteSink = &written;
    }
    ~EmitClobberAudit() { g_encodeWriteSink = prevSink; }

    // A relaxation round emits the whole function again: the last round's writes are the code.
    void beginRound() {
        written = PhysRegSet{};
        lowerings.clear();
    }

    void noteLowering(PhysRegSet extra, const Instruction& in) {
        extra.forEach([&](VReg reg) {
            for (const auto& l : lowerings)
                if (l.first == reg) return;
            lowerings.push_back({reg, renderInstr(in)});
        });
    }

    static std::string regName(VReg reg) {
        const int8_t hw = static_cast<int8_t>(hwIndex(reg));
        return x64::isPhysicalReg(reg) ? x64::gprName(hw) : x64::xmmName(hw);
    }

    void check(const Function& func) const {
        if (!on) return;
        const PhysRegSet missing = (written & x64::kCallerSavedRegs) - func.clobberMask;
        if (missing.empty()) return;
        std::string regs;
        std::string from;
        missing.forEach([&](VReg reg) {
            if (!regs.empty()) regs += ", ";
            regs += regName(reg);
            for (const auto& l : lowerings)
                if (l.first == reg) {
                    from += "; " + regName(reg) + " by the lowering of `" + l.second + "`";
                    return;
                }
            // No lowering wrote it: an IR instruction does, so the mask was not computed from
            // this IR. The first one names the stage that added it.
            for (const auto& blk : func.blocks)
                for (const auto& in : blk->instructions)
                    if (InstrAccess::writtenPhysRegs(in, func).contains(reg)) {
                        from += "; " + regName(reg) + " by `" + renderInstr(in) + "` in the IR";
                        return;
                    }
        });
        phorm_verify::record("jit-emit", func.name.c_str(), regs, "clobber-mask-gap",
                             "the emitted code writes " + regs +
                             ", which the function's clobber mask says it preserves" + from);
    }
};

// One emit of one function: its result, the per-function tables, the listing state and the
// branch-relaxation state, with the steps that share them. The scratch containers live in the
// emit-scratch arena. A step that cannot encode returns false through `fail`, which keeps the
// bail result `emit` returns.
struct SelfEmitRun {
    EmitClobberAudit* clobberAudit = nullptr;   // set by emit() when the audit is on
    const Function& func;
    const JitEmitContext& emitCtx;
    JitSelfEmitResult& result;
    MachBuffer& mb;
    // Trace gates read ONCE, not per-instruction/per-block: std::getenv scans
    // the process environment on every call (CRT lock + linear case-insensitive
    // string compare), far too slow inside the per-instruction encode loop.
    // kTraceBlocks / kTraceInstrSize are phorm_flags.h Flags.
    //
    // Same rule for the loop-align pad cost model: read once, never inside
    // the per-block emit loop. -1 disables the cost model.
    const int searchPadMax;
    const bool verifyFixups;
    const bool relaxOn;   // see the branch-relaxation note in emit
    BumpArena* sa;   // emit-scratch arena (null -> global)
    std::unordered_set<const BasicBlock*, std::hash<const BasicBlock*>,
                       std::equal_to<const BasicBlock*>, BumpAlloc<const BasicBlock*>>
        reachable;
    std::vector<LabelId, BumpAlloc<LabelId>> blockLabels;
    std::unordered_map<const BasicBlock*, size_t, std::hash<const BasicBlock*>,
                       std::equal_to<const BasicBlock*>,
                       BumpAlloc<std::pair<const BasicBlock* const, size_t>>>
        blockIndex;
    // Per-function FP constant pool (see emitFpConstPool): 8-byte entries, and the vector
    // pool's 32-byte ones (the bits in every qword) for a packed op's operand.
    std::unordered_map<uint64_t, LabelId, std::hash<uint64_t>, std::equal_to<uint64_t>,
                       BumpAlloc<std::pair<const uint64_t, LabelId>>>
        fpConstLabels;
    std::vector<uint64_t, BumpAlloc<uint64_t>> fpConstOrder;
    std::unordered_map<uint64_t, LabelId, std::hash<uint64_t>, std::equal_to<uint64_t>,
                       BumpAlloc<std::pair<const uint64_t, LabelId>>>
        vecConstLabels;
    std::vector<uint64_t, BumpAlloc<uint64_t>> vecConstOrder;
    // VXORPS_SIGNS_RC's entries, keyed by its imm (a bit a dword) with the width in the high half.
    std::unordered_map<uint64_t, LabelId, std::hash<uint64_t>, std::equal_to<uint64_t>,
                       BumpAlloc<std::pair<const uint64_t, LabelId>>>
        signConstLabels;
    std::vector<uint64_t, BumpAlloc<uint64_t>> signConstOrder;
    // LEA_TABLE_RC's entries, keyed by its imm (pool_table.h).
    std::unordered_map<uint64_t, LabelId, std::hash<uint64_t>, std::equal_to<uint64_t>,
                       BumpAlloc<std::pair<const uint64_t, LabelId>>>
        tableLabels;
    std::vector<uint64_t, BumpAlloc<uint64_t>> tableOrder;
    // The optional FINAL assembly listing (captureListing; see the note at flushRecords).
    std::string* const L;
    size_t recordsRendered = 0;
    // Which IR instruction each byte range came from, for the tiling check's diagnostic.
    std::vector<std::pair<size_t, const Instruction*>> irStarts;
    // Per-branch "forced rel32" set, keyed by instruction identity (see emit).
    std::unordered_set<const void*, std::hash<const void*>,
                       std::equal_to<const void*>,
                       BumpAlloc<const void*>>
        jccLong;
    struct JccSite { const void* key; LabelId target; uint32_t endOff; };
    std::vector<JccSite, BumpAlloc<JccSite>> jccSites;
    // Real emitted length per block, PADS EXCLUDED (see emit).
    std::vector<uint32_t, BumpAlloc<uint32_t>> blockEmitLenPrev;
    std::vector<uint32_t, BumpAlloc<uint32_t>> blockEmitLenCur;
    bool haveEmitLens = false;
    bool sawAlignCandidate = false;   // function has >=1 alignLoopHeader block
    int relaxRound = 0;
    std::optional<JitSelfEmitResult> bailed;

    SelfEmitRun(const Function& f, const JitEmitContext& ctx, JitSelfEmitResult& r);
    bool fail(const std::string& reason) { bailed = bail(reason); return false; }
    void setUp();
    size_t next_reachable_block(size_t bi);
    const Fixup* fixupAt(uint32_t site);
    bool isSegmentAddress(uint64_t v);
    void flushRecords(const Instruction* ir, bool inAsm);
    bool emitDirectTransfer(const EncoderInstruction& in);
    void resetRound();
    bool emitBlock(size_t bi);
    void padProbe(size_t bi);
    void alignAndBind(size_t bi);
    bool emitInstr(size_t bi, size_t ii);
    bool emitInstrAudited(size_t bi, size_t ii);
    bool emitAsmBlock(const Instruction& instr);
    bool emitMovCoalesce(const Instruction& instr, const EncoderInstruction& enc);
    bool emitJcc(const Instruction& instr, const EncoderInstruction& enc);
    bool emitJmp(size_t bi, size_t ii, const Instruction& instr, const EncoderInstruction& enc);
    bool emitDivMod(const Instruction& instr);
    bool emitSseNonCommRR(const Instruction& instr, const EncoderInstruction& enc);
    void emitFpConstPool();
    bool demoteOverflowingJccs();
    void checkListingCoverage();
};

SelfEmitRun::SelfEmitRun(const Function& f, const JitEmitContext& ctx, JitSelfEmitResult& r)
    : func(f), emitCtx(ctx), result(r), mb(r.bytes),
      searchPadMax(kAlignSearchPadMax.asInt()),
      verifyFixups(kVerify.asBool()),
      relaxOn(kJccRelax.asBool()),
      sa(ctx.emitArena),
      reachable(0, emitScratchAlloc<const BasicBlock*>(ctx.emitArena)),
      blockLabels(emitScratchAlloc<LabelId>(ctx.emitArena)),
      blockIndex(0, emitScratchAlloc<std::pair<const BasicBlock* const, size_t>>(ctx.emitArena)),
      fpConstLabels(0, emitScratchAlloc<std::pair<const uint64_t, LabelId>>(ctx.emitArena)),
      fpConstOrder(emitScratchAlloc<uint64_t>(ctx.emitArena)),
      vecConstLabels(0, emitScratchAlloc<std::pair<const uint64_t, LabelId>>(ctx.emitArena)),
      vecConstOrder(emitScratchAlloc<uint64_t>(ctx.emitArena)),
      signConstLabels(0, emitScratchAlloc<std::pair<const uint64_t, LabelId>>(ctx.emitArena)),
      signConstOrder(emitScratchAlloc<uint64_t>(ctx.emitArena)),
      tableLabels(0, emitScratchAlloc<std::pair<const uint64_t, LabelId>>(ctx.emitArena)),
      tableOrder(emitScratchAlloc<uint64_t>(ctx.emitArena)),
      L(ctx.captureListing ? &r.listing : nullptr),
      jccLong(0, emitScratchAlloc<const void*>(ctx.emitArena)),
      jccSites(emitScratchAlloc<JccSite>(ctx.emitArena)),
      blockEmitLenPrev(f.blocks.size(), 0u, emitScratchAlloc<uint32_t>(ctx.emitArena)),
      blockEmitLenCur(f.blocks.size(), 0u, emitScratchAlloc<uint32_t>(ctx.emitArena)) {}

JitSelfEmitResult JitSelfEmitter::emit(const Function& func,
                                       const JitEmitContext& emitCtx) {
    maybe_register_stats_atexit();   // one-time, runtime (see note above)
    JitSelfEmitResult result;
    SelfEmitRun r(func, emitCtx, result);
    MachBuffer& mb = result.bytes;
    r.setUp();
    mb.set_logging(r.L != nullptr);

    // ---- Iterated branch relaxation (DEFAULT; the only rel8 path) ---
    // The rel8-vs-rel32 choice per Jcc is made HERE by re-emitting the whole
    // function with the real encoder each round: start optimistic (every Jcc
    // short), lay out with the real loop-align + jcc-erratum padding, then
    // demote any short Jcc whose real int8 displacement overflows to rel32
    // and re-emit. Demotion is monotonic (short -> long, never back), so the
    // fixpoint is reached in at most (#Jccs) rounds -- worst case all rel32,
    // which always fits a near jump. Because every round lays out with the
    // SAME encoder that writes the final bytes, the converged layout equals
    // the emitted bytes: no size-mirror to drift, no rel8 finalize fallback.
    // PHORM_JCC_RELAX=0 disables shortening (every Jcc rel32) -- debug only.
    //
    // jccLong: per-branch "forced rel32" set, keyed by instruction identity.
    // func is const, so the decision cannot live on the instruction flag; the
    // block-loop var `instr` is a reference into the persistent
    // block->instructions (and an #asm branch's into its payload), so the
    // address is stable across rounds. Absent from the set => still short
    // (optimistic). Grows monotonically. `const void*` because an #asm payload
    // entry is an EncoderInstruction, not an Instruction: only identity matters.
    //
    // blockEmitLenPrev / Cur: real emitted length per block, PADS EXCLUDED
    // (measured from after the alignment pad to the end of the block's
    // instructions). `Prev` holds the previous relaxation round's lengths and
    // is what the loop-align gate consumes; `Cur` accumulates this round's.
    //
    // Why not a predictor: both predict_instr_size and instr_emit_size price
    // Jccs at their rel32 table size ("it runs before any shortening"), but the
    // relaxation fixpoint emits most of them rel8 -- and an elided fall-through
    // jmp still costs its predicted 5 (s_find's 23-byte loop predicts as 41).
    // Excluding pads keeps the layout from oscillating: padding never feeds
    // the number that chooses padding. Round 0 has no
    // history and falls back to the predictor, converging on later rounds.

    // ---- Emit each reachable block -----------------------------------
    // Round cap: monotonic progress (branches only demote short->long,
    // body spans only grow) bounds real convergence far below this, but a
    // hard cap turns any unforeseen non-monotonic interaction into a clean
    // bail-to-interpreter for this one function rather than a hang.
    constexpr int kRelaxRoundCap = 256;
    uint64_t _emT_loop = emit_pass_timer::start();
    EmitClobberAudit clobberAudit(func);
    if (clobberAudit.on) r.clobberAudit = &clobberAudit;
    for (r.relaxRound = 0; ; ++r.relaxRound) {
        if (r.relaxOn && r.relaxRound >= kRelaxRoundCap) {
            return bail("branch relaxation did not converge within round cap");
        }
        if (r.relaxOn) r.resetRound();
        clobberAudit.beginRound();
        // An encoder refusal names the instruction only; the function it is in is said here.
        try {
            for (size_t bi = 0; bi < func.blocks.size(); ++bi) {
                if (r.reachable.find(func.blocks[bi].get()) == r.reachable.end()) continue;
                if (!r.emitBlock(bi)) return std::move(*r.bailed);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[self-emit] ENCODE THREW in %s : %s\n", func.name.c_str(), e.what());
            throw;
        }
        emit_pass_timer::stop("emit_encodeLoop", _emT_loop);
        r.emitFpConstPool();
        if (!r.demoteOverflowingJccs()) break;
    }   // ---- end relaxation round loop ----

    r.checkListingCoverage();
    clobberAudit.check(func);

    uint64_t _emT_fin = emit_pass_timer::start();
    try { mb.finalize(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "[self-emit] FINALIZE THREW in %s : %s\n",
            func.name.c_str(), e.what());
        throw;
    }
    emit_pass_timer::stop("emit_finalize", _emT_fin);
    result.ok = true;
    g_self_emit_ok.fetch_add(1, std::memory_order_relaxed);
    if (kSelfEmitTrace) {
        std::fprintf(stderr, "[self-emit] OK   %s : %zu bytes",
                     func.name.c_str(), mb.size());
        const uint8_t* d = mb.data();
        size_t cap = mb.size() > 4096 ? 4096 : mb.size();
        for (size_t i = 0; i < cap; ++i) {
            std::fprintf(stderr, " %02X", d[i]);
        }
        if (mb.size() > cap) std::fprintf(stderr, " ...");
        std::fputc('\n', stderr);
        std::fflush(stderr);
    }
    return result;
}

void SelfEmitRun::setUp() {
    uint64_t _emT_setup = emit_pass_timer::start();

    // ---- Reachability sweep ------------------------------------------
    if (func.entryBlock) {
        std::vector<const BasicBlock*, BumpAlloc<const BasicBlock*>>
            worklist({ func.entryBlock }, emitScratchAlloc<const BasicBlock*>(sa));
        while (!worklist.empty()) {
            auto* b = worklist.back();
            worklist.pop_back();
            if (!reachable.insert(b).second) continue;
            for (auto* succ : b->successors) worklist.push_back(succ);
        }
    }

    // ---- Block label allocation + index map --------------------------
    blockLabels.reserve(func.blocks.size());
    for (size_t i = 0; i < func.blocks.size(); ++i) {
        blockLabels.push_back(mb.label());
    }
    for (size_t i = 0; i < func.blocks.size(); ++i) {
        blockIndex[func.blocks[i].get()] = i;
    }
    emit_pass_timer::stop("emit_setup", _emT_setup);
}

size_t SelfEmitRun::next_reachable_block(size_t bi) {
        for (size_t nb = bi + 1; nb < func.blocks.size(); ++nb) {
            if (reachable.find(func.blocks[nb].get()) != reachable.end())
                return nb;
        }
        return func.blocks.size();
}

// The fixup recorded for the instruction starting at `site`, or null. Fixups are recorded
// in emit order, so the one being rendered is at or near the back.
const Fixup* SelfEmitRun::fixupAt(uint32_t site) {
        for (size_t k = result.fixups.size(); k-- > 0; ) {
            if (result.fixups[k].site == site) return &result.fixups[k];
            if (result.fixups[k].site < site) break;
        }
        return nullptr;
}

// PHORM_VERIFY: a value inside the dispatch table, the globals or the rodata segment.
// An 8-byte immediate like that with no fixup is an address something baked in --
// exactly what the fixups exist to make impossible.
bool SelfEmitRun::isSegmentAddress(uint64_t v) {
        auto within = [&](uint64_t base, size_t bytes) {
            return base != 0 && v >= base && v < base + bytes;
        };
        return within(emitCtx.tableBase, emitCtx.tableSlots * sizeof(void*)) ||
               within(reinterpret_cast<uint64_t>(emitCtx.globalBase), emitCtx.globalBytes) ||
               within(reinterpret_cast<uint64_t>(emitCtx.rodataBase), emitCtx.rodataBytes);
}

// ---- Optional FINAL assembly listing (captureListing) ------------
// Rendered from MachBuffer's emit log, never from the IR: every encoder records the
// machine instruction it wrote, so an IR op that expands to several (SETcc's movzx,
// DIVMOD, the SSE non-commutative spill) shows every one, padding and the constant
// pool included, and the log must tile the function's bytes exactly. The IR only NAMES things: block labels, branch
// targets, callees.
// Renders every record made since the last call. `ir` names a branch's target block;
// `inAsm` means a branch target is an #asm-local label index.
void SelfEmitRun::flushRecords(const Instruction* ir, bool inAsm) {
        if (!L) return;
        const auto& recs = mb.records();
        for (; recordsRendered < recs.size(); ++recordsRendered) {
            const EmitRecord& r = recs[recordsRendered];
            result.listingMarks.push_back({L->size(), r.offset, false});
            if (r.kind == EmitRecord::Kind::Pad) {
                char buf[80];
                std::snprintf(buf, sizeof(buf), "  nop x%u  ; align %u (budget %u)\n",
                              r.length, (unsigned)r.alignTo, (unsigned)r.alignBudget);
                L->append(buf);
                continue;
            }
            if (r.kind == EmitRecord::Kind::Data) {
                L->append("  db");
                for (uint32_t k = 0; k < r.length; ++k) {
                    char hb[8];
                    std::snprintf(hb, sizeof(hb), "%s0x%02X", k ? ", " : " ",
                                  (unsigned)mb.data()[r.offset + k]);
                    L->append(hb);
                }
                L->push_back('\n');
                continue;
            }
            if (r.instr.flags & FLAG_CALL_DIRECT_REL32) {
                render_direct_call(r.instr.imm, r.instr.op == Op::X86_JMP, emitCtx, L);
                continue;
            }
            L->append("  ");
            std::string text = inphorm::formatInstr(r.instr, inphorm::InstrView::Machine);
            // A RIP-relative operand's displacement is a placeholder until finalize() or the
            // link, so the record's `[rip + 0]` is not the instruction's operand. Name what it
            // points at instead (the constant pool, a label, an image's fixup target), as
            // branches do.
            const Fixup* fx = fixupAt(r.offset);
            if (r.instr.ripRelative) {
                const bool fpConst = readsConstantPool(r.instr.op);
                const size_t at = text.find("[rip + 0]");
                if (at == std::string::npos) {
                    throw std::runtime_error("listing: a RIP-relative record rendered without "
                                             "its `[rip + 0]` operand: " + text);
                }
                const std::string where =
                    fx ? "[rip -> " + fixupTargetText(fx->target, emitCtx.callables) + "]"
                       : fpConst ? std::string("[rip -> const pool]") : std::string("[rip -> label]");
                text.replace(at, 9, where);
            }
            // An address fixup is NAMED (`&table[id name]`, `&globals(module)+N`, ...): its
            // bytes are a placeholder the placement fills in, the same code in every process.
            if (fx && !r.instr.ripRelative) {
                const std::string sym = fixupTargetText(fx->target, emitCtx.callables);
                if (r.instr.op == Op::MOV_RI) {
                    // The immediate renders as its zero placeholder, last on the line.
                    if (text.empty() || text.back() != '0')
                        throw std::runtime_error("listing: an address immediate rendered without its "
                                                 "placeholder at the end: " + text);
                    text.replace(text.size() - 1, 1, sym);
                } else {
                    text.append("  ; ");
                    text.append(sym);
                }
            }
            // A call or tail jump through its callee's dispatch table slot names the callee as a
            // direct one does, so a reader matches a call by its callee however it is encoded.
            if (ir && (r.instr.op == Op::CALL_R || r.instr.op == Op::JMP_R) && ir->callTarget) {
                text.append("  ; ");
                text.append(callNoteText(ir->callTarget->funcId, emitCtx.callables));
            }
            L->append(text);
            using FK = InstrDesc::FasmKind;
            const FK fk = kInstrTable[static_cast<size_t>(r.instr.op)].fasm_kind;
            if (fk == FK::JCC_REL32 || fk == FK::JMP_REL32) {
                if (inAsm) {
                    L->append(" -> .L");
                    L->append(std::to_string(r.instr.imm));
                } else if (ir && ir->targetBlock) {
                    L->append(" -> ");
                    L->append(ir->targetBlock->label.c_str());
                    auto ti = blockIndex.find(ir->targetBlock);
                    if (ti != blockIndex.end()) {
                        L->append(".b");
                        L->append(std::to_string(ti->second));
                    }
                } else {
                    // A branch with no IR target (the stack probe's): its label rides in
                    // `imm`; name the offset it is bound to.
                    char tb[32];
                    std::snprintf(tb, sizeof(tb), " -> 0x%llx",
                                  (unsigned long long)mb.bound_offset(
                                      static_cast<LabelId>(r.instr.imm)));
                    L->append(tb);
                }
            }
            L->push_back('\n');
        }
}

// A direct call / tail-jmp (FLAG_CALL_DIRECT_REL32, callee funcId in `imm`):
// `call rel32` (CALL_REL32) or `jmp rel32` (X86_JMP), each its own row, plus a
// Direct reloc Pass 4 stamps on the PLACED copy (rel32 = target - (site+5),
// identical for E8/E9; it patches only the rel32). The record keeps the flag and
// funcId, so the listing names the callee.
bool SelfEmitRun::emitDirectTransfer(const EncoderInstruction& in) {
        EncoderInstruction t = in;
        t.op = (in.op == Op::JMP_R) ? Op::X86_JMP : Op::CALL_REL32;
        const EncRow* row = row_for(t);
        if (!row) return false;
        const uint32_t site = static_cast<uint32_t>(mb.size());
        encode_emit(*row, t, mb, desc(t.op).mem_base_pos);
        mb.emit_rel32_placeholder();
        result.fixups.push_back({site, static_cast<uint32_t>(mb.size()) - 4, 4, true,
                                 RelocCallee{static_cast<uint32_t>(in.imm)}});
        return true;
}

// Fresh layout each round: reset() drops all bytes/labels/fixups/
// relocs, so re-allocate the block labels (same 0..n-1 ids, in
// block order) and rebuild the per-round pools + accumulators.
void SelfEmitRun::resetRound() {
        mb.reset();
        blockLabels.clear();
        blockLabels.reserve(func.blocks.size());
        for (size_t i = 0; i < func.blocks.size(); ++i) blockLabels.push_back(mb.label());
        fpConstLabels.clear();
        fpConstOrder.clear();
        vecConstLabels.clear();
        vecConstOrder.clear();
        signConstLabels.clear();
        signConstOrder.clear();
        tableLabels.clear();
        tableOrder.clear();
        result.fixups.clear();
        if (L) L->clear();
        result.listingMarks.clear();
        recordsRendered = 0;      // reset() cleared the log with the bytes
        irStarts.clear();
        jccSites.clear();
}

// emitInstr with the clobber audit on: what this instruction's code writes beyond what the IR
// says it writes is noted against it (EmitClobberAudit::noteLowering). A runtime op's lowering
// may write a register and restore it; emitLowerRuntimeOps checks those per op
// (lowering_clobber_check.h), so their writes do not count here.
bool SelfEmitRun::emitInstrAudited(size_t bi, size_t ii) {
    PhysRegSet here{};
    PhysRegSet* const outer = g_encodeWriteSink;
    g_encodeWriteSink = &here;
    const bool ok = emitInstr(bi, ii);
    g_encodeWriteSink = outer;
    const Instruction& in = func.blocks[bi]->instructions[ii];
    if (in.hasFlag(FLAG_LOWERED)) return ok;
    if (outer) *outer |= here;
    const PhysRegSet extra = (here & x64::kCallerSavedRegs) - InstrAccess::writtenPhysRegs(in, func);
    if (!extra.empty()) clobberAudit->noteLowering(extra, in);
    return ok;
}

// One reachable block: its probe pads, its alignment and label, then its instructions.
bool SelfEmitRun::emitBlock(size_t bi) {
    padProbe(bi);
    alignAndBind(bi);
    // Real emitted length of this block, measured from AFTER any alignment
    // pad so padding never enters the number that later chooses padding.
    // Feeds next round's loop-body size (see the alignBody computation).
    const size_t blockBodyStart = mb.size();
    for (size_t ii = 0; ii < func.blocks[bi]->instructions.size(); ++ii)
        if (!(clobberAudit ? emitInstrAudited(bi, ii) : emitInstr(bi, ii))) return false;
    blockEmitLenCur[bi] = static_cast<uint32_t>(mb.size() - blockBodyStart);
    return true;
}

void SelfEmitRun::padProbe(size_t bi) {
        const auto& block = func.blocks[bi];
        for (const PadProbe& pp : padProbes()) {
            if (bi != pp.bi || func.name.c_str() != pp.fn) continue;
            // Say whether control can fall into the pad: if it can, the NOPs execute and
            // the probe is not a pure offset shift.
            const BasicBlock* prev = bi > 0 ? func.blocks[bi - 1].get() : nullptr;
            const Instruction* last = (prev && !prev->instructions.empty()) ? &prev->instructions.back() : nullptr;
            const bool fallsIn = !last || !endsBlockUnconditionally(last->op) ||
                                 (last->op == Op::X86_JMP && last->targetBlock == block.get());
            const size_t at = mb.size();
            mb.pad(pp.len);
            std::fprintf(stderr, "[PADPROBE] %s round %d bi=%zu (%s): %zu NOP bytes at 0x%zx, %s\n",
                    func.name.c_str(), relaxRound, bi, block->label.c_str(), pp.len, at,
                    fallsIn ? "EXECUTED (previous block falls in)" : "not executed");
        }
}

// The block's alignment pad (loop header or jump target), then its label.
void SelfEmitRun::alignAndBind(size_t bi) {
        const auto& block = func.blocks[bi];
        // Loop-header alignment decision, recorded for PHORM_DUMP_LOOP_ALIGN.
        // `why` stays null when this block is not an alignment candidate at all.
        const char* why      = nullptr;
        size_t      padded   = 0;
        size_t      alignNeed = 0;             // bytes needed to reach the boundary
        size_t      alignOff = mb.size();      // offset the decision was made at
        uint16_t    alignBody = 0;
        uint8_t     alignBudget = 0;

        if (bi != 0 && block->alignLoopHeader && block->alignLoopId != 0) {
            // Measure the loop body from BYTES ALREADY EMITTED, not from either
            // size predictor. Both of them price branches unrelaxed on purpose --
            // instr_emit_size says so: "Jccs therefore predict at their rel32
            // table size here ... it runs before any shortening" -- while the
            // relaxation fixpoint below emits most Jccs rel8, and an elided
            // fall-through jmp still costs its predicted 5 (s_find's 23-byte loop
            // predicts as 41, out of the <=32 budget bucket). This holds even here,
            // where every op IS lowered: only real emitted lengths are exact.
            //
            // Sum per-block emitted LENGTHS from the previous relaxation round,
            // never the offset span: the span includes padding, so pads would feed
            // back into the size that chooses the pads and the layout oscillates.
            // Lengths recorded after the pad carry no such coupling.
            //
            // Round 0 has no history, so fall back to instr_emit_size. That
            // over-states Jccs at rel32 and counts elided fall-through jmps, so
            // the first round may decline a pad it will take once real lengths
            // are in -- which is fine: the demotion loop re-emits, and align
            // padding is recomputed from scratch every round.
            size_t body = 0;
            for (size_t b2 = 0; b2 < func.blocks.size(); ++b2) {
                if (func.blocks[b2]->alignLoopId != block->alignLoopId) continue;
                if (haveEmitLens) {
                    body += blockEmitLenPrev[b2];
                    continue;
                }
                for (const auto& ins : func.blocks[b2]->instructions)
                    body += irEmitSize(func, ins);
            }
            alignBody = (body > UINT16_MAX) ? UINT16_MAX
                                            : static_cast<uint16_t>(body);
        }

        if (bi != 0 && block->alignLoopHeader) {
            sawAlignCandidate = true;
            // Loop-size gate + per-site padding budget :
            //   RyuJIT 96B threshold ; loops bigger than the µop-cache window
            //   don't gain from header alignment, and the pad cost is real
            //   I-cache. `lb` is the body size measured just above. 0 means the
            //   header carries no loop id (no measurement) -> align with the
            //   smallest-loop budget.
            // Budget mirrors RyuJIT's adaptive 15/7/3/1 schedule : a tighter
            // body deserves less of an I-cache hit, so we won't pay big pads
            // to align a 64-byte loop, but a 24-byte body can afford the
            // full 15. RyuJIT is the one production compiler that keys the
            // budget off loop size, and it likewise measures during codegen --
            // LLVM and GCC use no size at all.
            uint16_t lb = alignBody;
            // An unaffordable pad leaves the loop's offset to whatever
            // precedes it. LLVM takes no loop size and caps nothing; this aligns a
            // loop past RyuJIT's 96B cap with the full budget, as LLVM would.
            static const bool alignLarge = kLoopAlignLarge.asBool();
            const bool largeLoop = alignLarge && lb > 96;
            if (lb == 0 || lb <= 96 || largeLoop) {
                // Innermost loop (block_layout gated on children.empty(); the
                // call exclusion and the 96B cap are opt-in). CodeCache 32-
                // aligns the function base, so this intra-function pad is honored
                // at runtime. The BUDGET (max pad bytes, by loop-size chunk) is a
                // swappable strategy -- production compilers all align innermost-
                // only and differ mainly here; the winner is picked by bench, not
                // modelled. PHORM_LOOP_ALIGN_STRATEGY selects it.
                LoopAlignStrat strat = parseLoopAlignStrat();
                uint8_t boundary = 32;
                uint8_t budget = 0;
                bool minChunk = false;
                bool fitsLine = false;   // line64min: already inside one 64B line
                // loop-align-mid gives a 65..96-byte loop the full pad too (else 7), so
                // a mid-size hot loop is not left to placement (e.g. a 91B body needing 14).
                static const bool alignMid = kLoopAlignMid.asBool();
                const uint8_t boundary32Budget =
                    (lb == 0 || lb <= 64 || (alignMid && lb <= 96)) ? 31 : (lb <= 96 ? 7 : 1);
                switch (strat) {
                    case LoopAlignStrat::None:                 // no loop padding
                        budget = 0; break;
                    case LoopAlignStrat::Boundary32:           // the default
                        budget = boundary32Budget; break;
                    case LoopAlignStrat::Line64:
                        // boundary32, except a 33..64-byte loop goes to 64: on a 32 boundary
                        // it can sit at 32 mod 64 and straddle two cache lines where one
                        // would do.
                        if (lb > 32 && lb <= 64) { boundary = 64; budget = 63; }
                        else budget = boundary32Budget;
                        break;
                    case LoopAlignStrat::Line64All:
                        // Every innermost loop header starts a 64B line, whatever its size:
                        // csv_split_count's identical loop bytes ran 690 us at 0 mod 64 and
                        // 760 at 32 mod 64, both inside one line.
                        boundary = 64; budget = 63;
                        break;
                    case LoopAlignStrat::Line64Min:
                        // line64 with the smallest pad: a 33..64-byte loop that already fits
                        // one line stays put (it spans its minimum two 32B windows anyway);
                        // one that would straddle can only reach a single line at the next
                        // line start. Every pad moves the code after it, so pad no more.
                        if (lb > 32 && lb <= 64) {
                            boundary = 64; budget = 63;
                            fitsLine = (mb.size() % 64) + lb <= 64;
                        } else budget = boundary32Budget;
                        break;
                    case LoopAlignStrat::Orig:                 // pre-budget-31 schedule
                        budget = (lb == 0 || lb <= 32) ? 31 : (lb <= 64 ? 15 : (lb <= 96 ? 7 : 1)); break;
                    case LoopAlignStrat::Ryujit:               // RyuJIT 15/7/3/1
                    case LoopAlignStrat::MinChunk:             // RyuJIT budget + window guard
                        budget = (lb == 0 || lb <= 32) ? 15 : (lb <= 64 ? 7 : (lb <= 96 ? 3 : 1));
                        minChunk = (strat == LoopAlignStrat::MinChunk);
                        break;
                    case LoopAlignStrat::Gcc16:                // GCC 16B / skip 8
                        boundary = 16; budget = 8; break;
                }
                if (largeLoop && budget > 0) budget = static_cast<uint8_t>(boundary - 1);
                bool doPad = (budget > 0) && !fitsLine;
                alignBudget = budget;
                if (doPad && minChunk) {
                    // The DSB (µop cache) indexes by 32B window, so what matters is
                    // the NUMBER of 32B windows the loop spans, not hitting the
                    // boundary. Skip padding when the loop already spans its minimum
                    // window count -- pad only when we'd otherwise straddle into an
                    // extra window. Avoids the enclosing-loop bloat that pad-to-
                    // boundary causes (e.g. nested_fp's inner loop got 22 wasted NOPs).
                    size_t m = mb.size() % 32;
                    size_t body = (lb == 0) ? 1 : static_cast<size_t>(lb);
                    size_t curWin = (m + body - 1) / 32 + 1;
                    size_t minWin = (body - 1) / 32 + 1;
                    if (curWin <= minWin) doPad = false;
                }
                if (doPad && block->alignLoopMultiExit && searchPadMax >= 0) {
                    // COST MODEL for a search-shaped loop. The pad sits in front of
                    // the header, so the fall-through predecessor pays it once per
                    // loop ENTRY, while the DSB window it buys repays once per
                    // ITERATION. A multi-exit loop leaves by whichever exit hits
                    // first, so we cannot assume enough iterations to repay a BIG
                    // pad -- but a small one is worth taking regardless.
                    //
                    // Both halves are load-bearing; each alone gets a case wrong.
                    // The three loops that pin this down report the SAME modelled
                    // trip count (5.26 / 10.00 -- the frequency model answers
                    // branch-probability defaults, so it cannot separate them):
                    //
                    //   hmap probe  exits=2  pad 20-25  runs ~1.5x per entry  SKIP
                    //   s_find      exits=2  pad 2      iterates              PAD
                    //   _qsort      exits=1  pad 19     iterates              PAD
                    //
                    // Shape alone rejects s_find, whose 2-byte pad is worth +35%.
                    // Pad size alone rejects _qsort, whose 19-byte pad is worth
                    // -6.7%. Together they separate all three.
                    const size_t need = (boundary - (mb.size() % boundary)) % boundary;
                    if (need > static_cast<size_t>(searchPadMax)) {
                        doPad = false;
                        why = "search-loop:pad-exceeds-entry-cost";
                    }
                }
                if (doPad) {
                    const size_t alignBefore = mb.size();
                    mb.align(boundary, budget);
                    const size_t alignAfter = mb.size();
                    padded = alignAfter - alignBefore;
                    if (padded == 0) {
                        // mb.align is a no-op in two very different situations,
                        // and conflating them hides a real defect: the header is
                        // ALREADY on the boundary (nothing to do), or the pad it
                        // needs exceeds the strategy budget and is refused. The
                        // latter means the loop keeps straddling an extra 32B DSB
                        // window despite the strategy having ASKED for the pad --
                        // and since the budget is chosen from the body size, an
                        // over-stated body silently buys a smaller budget.
                        alignNeed = (boundary - (alignOff % boundary)) % boundary;
                        why = (alignNeed == 0) ? "already-aligned" : "budget-refused";
                    }
                    else why = "pad";
                }
                else if (fitsLine)      why = "line64min:fits-one-line";
                else if (budget == 0)   why = "budget=0(strategy=none)";
                else if (minChunk)      why = "minchunk:no-window-gain";
                else                    why = "no-pad";
            }
            else why = "loop-size-gate(body>96)";
        }
        static const bool dumpLoopAlign = kDumpLoopAlign.asBool();
        if (dumpLoopAlign && why) {
            // One line per loop-header candidate, PAD or SKIP with the reason and
            // every input that fed the decision. A loop can silently stop being
            // aligned because upstream code size shifted its start offset, or
            // because the measured body crosses a budget-schedule bucket -- both
            // read as "nothing changed" in the byte dump while the spanned 32B
            // DSB window count actually doubled.
            const size_t m = alignOff % 32;
            const size_t body = (alignBody == 0) ? 1 : (size_t)alignBody;
            std::fprintf(stderr,
                "[LOOPALIGN] %s bi=%zu (%s) body=%u off=0x%zx off%%32=%zu "
                "win=%zu/%zu need=%zu budget=%u -> %s%zu %s\n",
                func.name.c_str(), bi, block->label.c_str(), (unsigned)alignBody, alignOff, m,
                (m + body - 1) / 32 + 1, (body - 1) / 32 + 1,
                alignNeed, (unsigned)alignBudget,
                padded ? "PAD " : "SKIP ", padded, why);
        }
        // align-jump-targets (BlockLayout marked it: hot, in a loop, entered mainly by
        // jumps). LLVM pads such a block to 16 with no cap, gcc to 16 at most 10 bytes.
        if (bi != 0 && block->alignJumpTarget && !block->alignLoopHeader) {
            static const uint8_t jtBoundary = static_cast<uint8_t>(kAlignJumpTargetBoundary.asInt());
            static const uint8_t jtMax = static_cast<uint8_t>(kAlignJumpTargetMax.asInt());
            const size_t before = mb.size();
            mb.align(jtBoundary, jtMax);
            if (dumpLoopAlign)
                std::fprintf(stderr, "[JUMPALIGN] %s bi=%zu (%s) off=0x%zx -> pad %zu\n",
                             func.name.c_str(), bi, block->label.c_str(), before,
                             mb.size() - before);
        }
        if (kTraceBlocks) {
            std::fprintf(stderr, "EMIT %s bi=%zu blk=%p cursor=%zu\n",
                func.name.c_str(), bi, (void*)block.get(), mb.size());
        }
        // The label goes where it is BOUND: after any alignment pad, whose record renders
        // first. `.bN` makes it unique -- labels repeat once per loop-nest level, and a
        // consumer rebuilding a CFG from the listing would merge the levels.
        flushRecords(nullptr, false);
        if (L) {
            result.listingMarks.push_back({L->size(), static_cast<uint32_t>(mb.size()), true});
            L->append(block->label.c_str());
            L->append(".b");
            L->append(std::to_string(bi));
            L->append(":\n");
        }
        mb.bind(blockLabels[bi]);
}

// One instruction, encoded (or skipped, or expanded) by its SelfEmitKind.
bool SelfEmitRun::emitInstr(size_t bi, size_t ii) {
            const auto& block = func.blocks[bi];
            const auto& instr = block->instructions[ii];
            const Op op = instr.op;
            // The encoder's view of this instruction, through the one bridge -- built only for
            // a kind that encodes the instruction itself. A SKIP pseudo-op's operand (spill
            // slot, drop type, slot marker) has no encoder form, and an ASM_BLOCK or an
            // unlowered op is handled below without one.
            const SelfEmitKind emitKind = selfEmitKindFor(op);
            const bool encodesSelf = emitKind != SelfEmitKind::SKIP &&
                                     emitKind != SelfEmitKind::ASM_BLOCK &&
                                     emitKind != SelfEmitKind::INVARIANT_VIOLATION;
            const EncoderInstruction enc = encodesSelf ? toEncoder(instr) : EncoderInstruction{};
            const size_t emitBefore = mb.size();
            if (L) irStarts.push_back({ emitBefore, &instr });

            // ---- Large-frame stack probe (see emit_stack_probes) ----------
            // Gated on size: a frame of one page or less needs no probe. Only the prologue's `sub rsp, stackSize` can
            // be this large -- the outgoing-arg and alignment SUBs are tiny --
            // so this fires exactly where it must and nowhere else. Falls
            // THROUGH: the SUB itself is still emitted by the normal path. The predicate is
            // the one the clobber masks count the probe's registers by.
            if (InstrAccess::getsStackProbe(instr)) {
                emit_stack_probes(instr.imm, mb, L);
            }

            // ---- direct call / tail-jmp ---------------------------------------
            // lower_call_direct tagged a CALL_R (or lower_tail_jmp a JMP_R, the
            // TCO tail transfer) with FLAG_CALL_DIRECT_REL32: a 5-byte direct
            // transfer -- no movabs, no indirection, no NOP padding.
            if ((op == Op::CALL_R || op == Op::JMP_R) &&
                instr.hasFlag(FLAG_CALL_DIRECT_REL32)) {
                if (!emitDirectTransfer(enc)) return fail("direct call: no CALL_REL32 / X86_JMP row");
                flushRecords(&instr, false);
                return true;
            }

            // ---- Address fixups (fixup.h) ------------------------------------
            // An instruction whose operand names what its immediate / displacement
            // addresses: encode the FULL-WIDTH form (its field size must not depend on the
            // placeholder value) with the field zero, and record the fixup. The field is the
            // instruction's trailing `width` bytes -- checked, not assumed.
            if (encodesSelf) {
                if (const std::optional<RelocTarget> target = fixupTargetOf(instr)) {
                    const EncRow* row = row_for_fixup(enc);
                    if (!row) return fail("address fixup: no EncRow for " + renderInstr(instr));
                    const uint32_t site = static_cast<uint32_t>(mb.size());
                    encode_emit(*row, enc, mb, desc(instr.op).mem_base_pos);
                    const FixupField shape = fixupFieldOf(instr, *target);
                    const uint8_t width = shape.width;
                    const uint32_t field = static_cast<uint32_t>(mb.size()) - width;
                    for (uint32_t k = field; k < field + width; ++k)
                        if (mb.data()[k] != 0)
                            throw std::runtime_error(
                                "self-emit: the fixup field of `" + renderInstr(instr) +
                                "` is not its trailing zero placeholder ; func=" +
                                std::string(func.name.c_str()));
                    result.fixups.push_back({site, field, width, shape.pcRel, *target});
                    flushRecords(&instr, false);
                    return true;
                }
                if (verifyFixups && op == Op::MOV_RI && isSegmentAddress(static_cast<uint64_t>(instr.imm)))
                    throw std::runtime_error(
                        "self-emit: `" + renderInstr(instr) + "` carries an address inside the "
                        "dispatch table / globals / rodata with no fixup ; func=" +
                        std::string(func.name.c_str()));
            }

            // Runtime ops with a registered lowering (DROP / CORO_YIELD /
            // CALL / GLOBAL_ADDR / RODATA_ADDR / FUNC_ADDR / CALL_INDIRECT /
            // SWITCH_BR) are expanded to primitive IR by emitLowerRuntimeOps
            // before the byte emitter ever runs. If one reaches this point
            // it means the lowering pass missed it -- broken invariant,
            // surface it as a runtime exception. Runtime ops WITHOUT a
            // registered lowering (NOP / PHI / SPILL / SCOPE_* / RETURN /
            // ...) are SelfEmitKind::SKIP and handled by the switch below.
            if (getRuntimeOpLowering(op)) {
                // Use desc() (not kInstrTable[op]) -- runtime ops are
                // beyond the static table; kInstrTable indexing past its
                // size is UB and the bogus mnemonic ptr crashes strlen.
                const char* mn = desc(op).mnemonic ? desc(op).mnemonic : "<?>";
                throw std::runtime_error(
                    std::string("self-emit : runtime op ")
                    + mn
                    + " reached byte emit (emitLowerRuntimeOps did not lower it) ; func="
                    + func.name.c_str()
                    + " block=" + std::to_string(bi)
                    + " instr=" + std::to_string(ii));
            }

            bool ok = true;
            switch (selfEmitKindFor(op)) {

            case SelfEmitKind::SKIP:
                break;

            case SelfEmitKind::ASM_BLOCK:
                ok = emitAsmBlock(instr);
                break;

            case SelfEmitKind::INVARIANT_VIOLATION:
                // A fused super-instruction reached the JIT emitter,
                // which means peephole.cpp's Pass 2 gate (skip fusion
                // when JIT enabled) leaked. Abort hard so the upstream
                // bug surfaces -- silently bailing to FASM would mask
                // it.
                std::fprintf(stderr,
                    "[self-emit] FATAL : invariant violated -- Op %s "
                    "must not appear under PHORM_JIT (peephole gate "
                    "broken). func=%s block=%zu instr=%zu\n",
                    kInstrTable[static_cast<size_t>(op)].mnemonic,
                    func.name.c_str(), bi, ii);
                std::fflush(stderr);
                std::abort();

            case SelfEmitKind::DISPATCH: {
                const EncRow* row = row_for(enc);
                if (!row) {
                    return fail(std::string("dispatcher Op missing EncRow: ")
                                + kInstrTable[static_cast<size_t>(op)].mnemonic);
                }
                encode_emit(*row, enc, mb, desc(instr.op).mem_base_pos);
                break;
            }

            case SelfEmitKind::MOV_COALESCE:
                ok = emitMovCoalesce(instr, enc);
                break;

            case SelfEmitKind::LEA_COALESCE: {
                if (instr.rs2 == NO_REG && instr.rs1 == instr.rd
                    && enc.disp == 0) break;
                const EncRow* row = row_for(enc);
                if (!row) return fail("LEA_COALESCE missing EncRow");
                encode_emit(*row, enc, mb, desc(instr.op).mem_base_pos);
                break;
            }

            case SelfEmitKind::SETCC_ZEXT:
                emit_setcc_with_zext(enc, mb);
                break;

            case SelfEmitKind::JCC:
                ok = emitJcc(instr, enc);
                break;

            case SelfEmitKind::JMP:
                ok = emitJmp(bi, ii, instr, enc);
                break;

            case SelfEmitKind::SSE_RM_FP_CONST: {
                // The op's own SSE memory row with a RIP operand on the FP
                // constant pool, a per-function pool emitted after the body
                // (align 8 + dq per entry). emit_prepare prefixed a MOVSD rd,
                // rs1 when rd != rs1, so by this point rd holds the first source.
                // A packed op's operand is a vector pool entry (readsVectorPoolConst).
                uint64_t constBits = static_cast<uint64_t>(instr.imm);
                const bool signs = op == Op::VXORPS_SIGNS_RC;
                if (signs) constBits |= static_cast<uint64_t>(instr.size) << 32;
                const bool vec = readsVectorPoolConst(op);
                const bool table = op == Op::LEA_TABLE_RC;
                auto& labels = table ? tableLabels : signs ? signConstLabels : vec ? vecConstLabels : fpConstLabels;
                auto it = labels.find(constBits);
                LabelId constLabel;
                if (it == labels.end()) {
                    constLabel = mb.label();
                    labels[constBits] = constLabel;
                    (table ? tableOrder : signs ? signConstOrder : vec ? vecConstOrder : fpConstOrder).push_back(constBits);
                } else {
                    constLabel = it->second;
                }
                if (!emit_rip_label(enc, constLabel, mb)) {
                    return fail(std::string("SSE_RM_FP_CONST missing EncRow: ")
                                + kInstrTable[static_cast<size_t>(op)].mnemonic);
                }
                break;
            }

            case SelfEmitKind::SSE_RM_MEM: {
                // The table encoder honors this row's MemBasePos::Rs2
                // (canonicalises rs2/rs3 to rs1/rs2 internally before the
                // SIB byte emitter runs), so this is the DISPATCH path.
                // Kept as its own case so the SelfEmitKind enum value
                // stays valid.
                const EncRow* row = row_for(enc);
                if (!row) {
                    return fail(std::string("SSE_RM_MEM missing EncRow: ")
                                + kInstrTable[static_cast<size_t>(op)].mnemonic);
                }
                encode_emit(*row, enc, mb,
                           kInstrTable[static_cast<size_t>(op)].mem_base_pos);
                break;
            }

            case SelfEmitKind::DIVMOD:
                ok = emitDivMod(instr);
                break;

            case SelfEmitKind::SSE_NONCOMM_RR:
                ok = emitSseNonCommRR(instr, enc);
                break;

            // ADDR_SENTINEL_IMM64 : runtime-registered ;
            // dispatched via runtimeOpEmitters ahead of this switch.

            // FUNC_ID_IMM32 : runtime-registered ;
            // dispatched via runtimeOpEmitters ahead of this switch.

            // DROP : never emitted -- expandDropsToCalls makes each one a CALL.

            // SelfEmitKind::CORO_YIELD : runtime-registered ;
            // dispatched ahead of this switch through emit_coro_yield.

            // Default : MSVC C4061 warns when a new SelfEmitKind value
            // misses a case here. Reach this only if the enum extends
            // beyond what's coded.
            default:
                return fail(std::string("unhandled SelfEmitKind for Op ")
                            + kInstrTable[static_cast<size_t>(op)].mnemonic);
            } // switch (selfEmitKindFor(op))
            if (!ok) return false;

            flushRecords(&instr, false);
            if (kTraceInstrSize) {
                size_t emitted = mb.size() - emitBefore;
                // ASM_BLOCK's size lives on the transphorm side (payload
                // walk), not in inphorm's tables : detect + route to the
                // transphorm helper rather than calling instr_emit_size
                // which would throw. See ir_core.h::asmBlockEmitSize.
                size_t predicted = irEmitSize(func, instr);
                if (emitted != predicted) {
                    std::fprintf(stderr,
                        "MISMATCH %s op=%s predicted=%zu emitted=%zu rd=%d rs1=%d rs2=%d size=%d imm=%lld\n",
                        func.name.c_str(),
                        kInstrTable[static_cast<size_t>(op)].mnemonic,
                        predicted, emitted,
                        static_cast<int>(instr.rd.num()), static_cast<int>(instr.rs1.num()), static_cast<int>(instr.rs2.num()),
                        (int)instr.size, (long long)instr.imm);
                }
            }
            return true;
}

// One MachBuffer LabelId per block-local label index an #asm payload references.
static std::vector<LabelId> allocAsmLabels(const AsmBlockPayload& pl, MachBuffer& mb) {
    std::vector<LabelId> asmLabels;
    size_t maxIdx = 0;
    for (const auto& insn : pl.instructions) {
        using FK = InstrDesc::FasmKind;
        const auto& row = kInstrTable[static_cast<size_t>(insn.op)];
        const bool isJump = (row.fasm_kind == FK::JCC_REL32 ||
                             row.fasm_kind == FK::JMP_REL32);
        if (insn.op == Op::ASM_LABEL_DEF || isJump) {
            size_t cand = static_cast<size_t>(insn.imm) + 1;
            if (cand > maxIdx) maxIdx = cand;
        }
    }
    asmLabels.reserve(maxIdx);
    for (size_t li = 0; li < maxIdx; ++li) {
        asmLabels.push_back(mb.label());
    }
    return asmLabels;
}

bool SelfEmitRun::emitAsmBlock(const Instruction& instr) {
                // Walk the payload's pre-decoded EncoderInstruction list
                // (built by genAsmBlock in irgen_stmts.cpp from the AST's
                // AsmInstr list) and route each through `emit_instr`, which
                // dispatches into the table-driven byte encoder. The block
                // has no IR-level operands (rd/rs1/rs2 are NO_REG -- the
                // payload owns everything). Marshal-MOVs around the block
                // (emitted at IRGen time) handle physreg<->vreg bridging.
                //
                // 3-addr -> 2-addr normalization. Phorm IR is 3-addr
                // (`rd = OP(rs1, rs2)`) and the regular pipeline runs
                // `emit2AddrConvert` before encode. The asm payload is built
                // 3-addr in genAsmBlock (so the interpreter can dispatch
                // through standard 3-addr handlers), but `emit_instr` reads
                // 2-addr form (rd + rs1 as the source).
                //
                // Each RMW inner instruction goes through the SAME
                // `normalize_commutative_rr` the regular pipeline's
                // emit2AddrConvert uses (declared in emit_passes.h), so the
                // asm payload and the regular IR share one 3-addr -> 2-addr
                // rule.
                //
                // Wrapping : payload.instructions stores EncoderInstruction
                // (the lean inphorm-side base) ; normalize_commutative_rr
                // takes transphorm::Instruction (which inherits from
                // EncoderInstruction). We construct a local Instruction,
                // assign-copy the base subobject, normalize, then slice
                // back. The prefix MOVs (vector<Instruction>) go through
                // emit_instr as-is (Instruction IS-A EncoderInstruction).
                const AsmBlockPayload* plp = func.asmPayloadOf(instr);
                if (!plp)
                    throw std::runtime_error("emit: ASM_BLOCK without a payload in " +
                                             std::string(func.name.c_str()));
                const AsmBlockPayload& pl = *plp;

                // Allocate one MachBuffer LabelId per unique
                // block-local label index the payload references (both
                // ASM_LABEL_DEF ops and jump-target imm values ride the
                // same index space, so a single max sweep covers both).
                // `mb.label()` returns a fresh LabelId every call ; we
                // pre-allocate the whole vector so per-instruction
                // lookups are O(1) and don't grow mid-walk.
                const std::vector<LabelId> asmLabels = allocAsmLabels(pl, mb);

                // #asm-internal loop-head alignment (see asmLoopAlignBudgets):
                // 32B-pad back-edge-target labels, mirroring BlockLayout's CFG
                // loop-align but reaching loops hidden inside this opaque
                // ASM_BLOCK. Emit-time so it fires for pmod-loaded modules too;
                // asmBlockEmitSize over-counts the same pad so the outer
                // jcc-shortener stays conservative.
                std::vector<uint8_t> asmAlign = asmLoopAlignBudgets(func, pl);

                // Not `; ===== ... =====`: that is the function-header shape, and a
                // reader splitting the dump into functions would cut the function here.
                if (L) L->append("  ; --- #asm block ---\n");
                for (const auto& inner_const : pl.instructions) {
                    // Label definition -- bind the MachBuffer
                    // label at the current offset, don't emit bytes.
                    // The `imm` field carries the block-local index
                    // IRGen assigned in genAsmBlock's labelIdxFor
                    // pass.
                    // `ALIGN n[, budget]`: pad here, as the automatic loop-head
                    // alignment does before a label.
                    if (inner_const.op == Op::ASM_ALIGN) {
                        mb.align(static_cast<uint8_t>(inner_const.imm),
                                 static_cast<uint8_t>(inner_const.disp));
                        flushRecords(nullptr, true);
                        continue;
                    }
                    if (inner_const.op == Op::ASM_LABEL_DEF) {
                        size_t li = static_cast<size_t>(inner_const.imm);
                        // 32B-align a loop head hidden inside this #asm block.
                        if (li < asmAlign.size() && asmAlign[li] != 0) {
                            mb.align(32, asmAlign[li]);
                        }
                        flushRecords(nullptr, true);   // the pad, before the label it precedes
                        mb.bind(asmLabels[li]);
                        if (L) {
                            L->append("  .L");
                            L->append(std::to_string(inner_const.imm));
                            L->append(":\n");
                        }
                        continue;
                    }
                    // Jump to a same-block label -- emit the
                    // opcode bytes via encode_row (same path the
                    // block-level JCC/JMP cases take) then use()
                    // the LabelId for a rel32 placeholder + fixup.
                    // encode_row leaves the placeholder bytes to the
                    // caller ; MachBuffer::use() writes 4 bytes of 0
                    // and records the relocation. finalize() patches
                    // once every referenced label is bound.
                    {
                        using FK = InstrDesc::FasmKind;
                        const auto& row = kInstrTable[static_cast<size_t>(inner_const.op)];
                        const bool isJcc = (row.fasm_kind == FK::JCC_REL32);
                        const bool isJmp = (row.fasm_kind == FK::JMP_REL32);
                        // `CALL name` / `JMP name` inside the block: IRGen
                        // resolved the name to a funcId and tagged the
                        // instruction FLAG_CALL_DIRECT_REL32, exactly as
                        // lower_call_direct does for an ordinary call. Emit the
                        // same `E8/E9 <rel32>` + Direct reloc the main
                        // instruction loop emits. Without this the block falls
                        // through to the dispatcher, which encodes `call rd`
                        // against whatever rd happens to hold.
                        if ((inner_const.op == Op::CALL_R ||
                             inner_const.op == Op::JMP_R) &&
                            inner_const.hasFlag(FLAG_CALL_DIRECT_REL32)) {
                            if (!emitDirectTransfer(inner_const))
                                return fail("ASM_BLOCK : direct call has no CALL_REL32 / X86_JMP row");
                            flushRecords(nullptr, true);
                            continue;
                        }
                        if (isJcc || isJmp) {
                            // Relaxed like the function's own Jccs, as an
                            // assembler relaxes: short unless a prior round
                            // found its displacement out of int8 range.
                            const bool wantShort =
                                relaxOn && (jccLong.find(&inner_const) == jccLong.end());
                            EncoderInstruction jmpTmp = inner_const;
                            jmpTmp.rel8 = wantShort;
                            const EncRow* r = row_for(jmpTmp);
                            if (!r) return fail("ASM_BLOCK : jump missing EncRow");
                            pad_for_jcc_erratum(mb, wantShort ? 2 : (isJmp ? 5 : 6));
                            encode_emit(*r, jmpTmp, mb, desc(jmpTmp.op).mem_base_pos);
                            const LabelId target =
                                asmLabels[static_cast<size_t>(inner_const.imm)];
                            mb.use(target, wantShort ? RelKind::Rel8 : RelKind::Rel32);
                            if (wantShort) {
                                jccSites.push_back({ &inner_const, target,
                                                     static_cast<uint32_t>(mb.cursor()) });
                            }
                            flushRecords(nullptr, true);
                            continue;
                        }
                    }
                    // #asm `local` frame-slot rebase -- resolve a FLAG_FRAME_SLOT
                    // slot's baked [rbp+off] to [rsp + stackSize + off] for a
                    // frameless (O1+) function. Shared with asmBlockEmitSize so
                    // the predicted and emitted byte lengths agree.
                    EncoderInstruction rebased = inner_const;
                    rebaseAsmFrameLocal(rebased, func);
                    // Symmetric to interpreter_execution.cpp's kAsmDebug
                    // trace : reveal the exact EncoderInstruction the JIT
                    // dispatcher will byte-emit, so a wrong-bytes bug can
                    // be pinned to the payload BEFORE emit_instr runs.
                    // Uses the shared inphorm::formatInstr so the render
                    // matches both interp and jit paths.
                    if (kAsmDebug) {
                        std::fprintf(stderr, "[asm-debug] jit ASM_BLOCK inner op#%d %s\n",
                            (int)rebased.op,
                            inphorm::formatInstr(rebased, inphorm::InstrView::Machine).c_str());
                    }
                    // The emit_prepare normalizers below work on compiler instructions.
                    Instruction tmp = fromEncoder(rebased);
                    InstrVec prefix;
                    // RMW : 3-addr -> 2-addr (rd = rd OP src). May emit
                    // a prefix MOV when rd, rs1, rs2 are all distinct.
                    // BUT : VEX 3-op ops (VFMADD213/231 SS/SD/PS/PD) are
                    // RMW *and* native 3-operand -- the VEX prefix
                    // carries the second source in vvvv. Normalizing
                    // them to 2-addr rotates the source registers into
                    // the wrong VEX slots (rd stays fine, but vvvv
                    // ends up holding what should be in r/m). Detect
                    // via the EncRow's VEX / EVEX kind + kVvvvFromRs1 and
                    // skip the normalization for those ops.
                    bool isVex3Op = false;
                    if (const EncRow* r = row_for(rebased)) {
                        isVex3Op = rowIsVexOrEvex(*r) && (r->vex_info & Vex::kVvvvFromRs1);
                    }
                    // Memory-form _RM ops (ADD_RM/SUB_RM/... , mem_base_pos !=
                    // None) are RMW but ALREADY 2-address in x86 (`sub rax,
                    // [mem]`). Their rs2 is the memory BASE, not a second source
                    // register -- normalize_commutative_rr (built for reg-reg
                    // 3-addr) would rotate the base out of rs2, clobbering it to
                    // reg 0 (RAX). encode_row's canonicalize_mem_slots already
                    // does the semantic->encoder slot shift, so skip it here.
                    const bool isMemForm =
                        desc(tmp.op).mem_base_pos != MemBasePos::None;
                    // `imul rd, rs1, imm` is native 3-operand too (and has no
                    // rs2 to rotate in): normalizing would move rs1 into rd and
                    // leave the multiply reading an empty slot, i.e. RAX.
                    const bool isImul3Op =
                        kInstrTable[static_cast<size_t>(tmp.op)].fasm_kind ==
                        InstrDesc::FasmKind::IMUL_RI_3OP;
                    if (isReadModifyWrite(tmp.op) && !isVex3Op && !isMemForm && !isImul3Op) {
                        normalize_commutative_rr(tmp, prefix, /*gpr_lea_fold=*/false);
                    }
                    // CMP / TEST / UCOMI : the encoder's RR dispatcher
                    // reads the operand pair via the FASM r/m,reg swap
                    // form (reg=rs1, rm=rd). Phorm IR for these no-def
                    // ops carries the operands in rs1+rs2 (rd=NO_REG),
                    // so without this shift rd=NO_REG falls back to 0=RAX
                    // and `CMP rcx, rdx` byte-emits as `cmp rax, rcx`.
                    //
                    // CMP_RI / TEST_RI need the analogous shift : the
                    // encoder's RI dispatcher reads the operand from rd,
                    // and Phorm IR carries the single register operand
                    // in rs1. Without this, `CMP rdx, 32` in #asm
                    // byte-emits as `cmp rax, 32` (rd falls back to 0,
                    // encoder produces modrm F8 not FA).
                    normalize_reg_slots(tmp);
                    // Memory forms need no shift here: `emit_instr` ->
                    // `encode_row` honors the row's MemBasePos and
                    // canonicalises slots internally, so the payload's
                    // semantic layout (rs2=base, rs3=index per IRGen's fill)
                    // reaches the encoder unchanged, on the same code path
                    // compiler-emitted _RM ops take.
                    for (const auto& p : prefix) {
                        if (!emit_instr(toEncoder(p), mb)) {
                            return fail("ASM_BLOCK : emit_instr failed for prefix MOV");
                        }
                    }
                    const EncoderInstruction tmpEnc = toEncoder(tmp);
                    if (!emit_instr(tmpEnc, mb)) {
                        return fail("ASM_BLOCK : emit_instr failed for inner instruction");
                    }
                    flushRecords(nullptr, true);   // the prefix MOV too, which was never shown
                }
                if (L) L->append("  ; --- end #asm ---\n");
                return true;
}

bool SelfEmitRun::emitMovCoalesce(const Instruction& instr, const EncoderInstruction& enc) {
                const Op op = instr.op;
                if (instr.rd == instr.rs1) return true;
                // COPY has no EncRow (it's the SSA-destruction generic
                // copy placeholder). Lower it to MOV_RR for GPR or
                // MOVSD_RR for FP per the operand's file, then route
                // through the dispatcher.
                //
                // CRITICAL : force size=8 for GPR, even when instr.size is
                // 1/2/4 -- COPY is a full-register move by contract.
                // Lowering to MOV_RR with size=1 would emit `mov dl, cl`
                // (8-bit), leaving the upper 56 bits of the dest stale
                // (e.g. a COPY propagating a char value would keep only
                // its low byte).
                // MOVE_OWNERSHIP joins COPY here because it is the same THING:
                // a full-register move with no EncRow of its own ("runtime
                // semantics == MOV_RR", and the interpreter implements rd = rs1).
                // Emitting nothing for it would leave the value unmoved whenever
                // coalescing fails to unify rd and rs1 -- see the MOVE_OWNERSHIP
                // note in op_registry.
                if (op == Op::COPY || op == OpRegistry::MOVE_OWNERSHIP) {
                    // FP copy uses the FULL-register movapd, not scalar movsd: a
                    // reg-reg movsd MERGES (writes only the low 64, preserves rd's
                    // upper bits) -- a partial-register write carrying a false
                    // dependency on rd's prior value, which serialises unrolled
                    // loops that reuse one FP accumulator register. movapd writes
                    // all 128 bits (no merge, move-elimination-eligible) and is
                    // more faithful to COPY's full-register-move contract (the same
                    // reason the GPR side forces size=8). Bit-identical to movaps.
                    Op concrete = instr.rd.cls == RegCls::Mask ? Op::KMOVQ_KK
                                : instr.isRdFP()               ? Op::MOVAPD_RR : Op::MOV_RR;
                    EncoderInstruction t;
                    t.op    = concrete;
                    t.rd    = instr.rd;
                    t.rs1   = instr.rs1;
                    t.size  = 8;
                    t.flags = instr.flags;
                    if (!emit_instr(t, mb)) {
                        return fail("MOV_COALESCE : COPY lowering missing EncRow");
                    }
                    return true;
                }
                const EncRow* row = row_for(enc);
                if (!row) return fail("MOV_COALESCE missing EncRow");
                encode_emit(*row, enc, mb, desc(instr.op).mem_base_pos);
                return true;
}

bool SelfEmitRun::emitJcc(const Instruction& instr, const EncoderInstruction& enc) {
                const Op op = instr.op;
                auto it = blockIndex.find(instr.targetBlock);
                if (it == blockIndex.end()) {
                    return fail("JCC target block not in blockIndex");
                }
                const LabelId targetLabel = blockLabels[it->second];

                // rel8 vs rel32. The relaxation fixpoint (jccLong) is the
                // SINGLE source of truth: a Jcc stays short unless a prior
                // round demoted it (its real int8 displacement overflowed).
                // Relaxation is the default; PHORM_JCC_RELAX=0 disables shortening
                // entirely (every Jcc rel32) -- a conservative debug fallback.
                const bool wantShort =
                    relaxOn && (jccLong.find(&instr) == jccLong.end());
                EncoderInstruction jcc = enc;
                jcc.rel8 = wantShort;
                const EncRow* row = row_for(jcc);
                if (!row) {
                    return fail(std::string("JCC missing EncRow: ")
                                + kInstrTable[static_cast<size_t>(op)].mnemonic);
                }
                pad_for_jcc_erratum(mb, wantShort ? 2 : 6);   // rel8 2 bytes, rel32 6
                encode_emit(*row, jcc, mb, desc(instr.op).mem_base_pos);
                mb.use(targetLabel, wantShort ? RelKind::Rel8 : RelKind::Rel32);
                // A short Jcc: the relaxation fixpoint guarantees its int8
                // displacement fits, so finalize() never rejects it. Record the
                // site (end offset + target label) for the post-round fit check
                // that demotes an overflowing short to rel32.
                if (wantShort) {
                    jccSites.push_back(
                        { &instr, targetLabel,
                          static_cast<uint32_t>(mb.cursor()) });
                }
                return true;
}

bool SelfEmitRun::emitJmp(size_t bi, size_t ii, const Instruction& instr,
                          const EncoderInstruction& enc) {
                const auto& block = func.blocks[bi];
                auto it = blockIndex.find(instr.targetBlock);
                if (it == blockIndex.end()) {
                    return fail("JMP target block not in blockIndex");
                }
                if (ii + 1 == block->instructions.size()) {
                    size_t nextEmit = next_reachable_block(bi);
                    if (it->second == nextEmit) {
                        // Elide a JMP to the block we are about to emit --
                        // INCLUDING an aligned loop header. Jumping OVER the
                        // padding NOPs instead of executing them would trade a
                        // few nop bytes for a TAKEN BRANCH on the fall-through
                        // path, which is the more expensive half: nops retire ~4
                        // per cycle, a taken branch costs a cycle plus BTB
                        // pressure. And the branch is paid on EVERY entry to the
                        // loop (once per outer iteration for a nested loop),
                        // while the nops it avoids are the same one-time cost.
                        //
                        // Safe because blockLabels[bi] is bound AFTER the pad, so
                        // only the fall-through path runs the NOPs -- the
                        // back-edge and every other branch to this block still
                        // land on the aligned address and skip them. That is what
                        // clang does too (its `nop word ptr [rax+rax]` sits in
                        // the fall-through path ahead of the aligned inner loop).
                        return true;     // elide
                    }
                }
                // rel8 vs rel32: the same relaxation fixpoint as a Jcc.
                static const bool jmpRelaxOn = kJmpRelax.asBool();
                const LabelId targetLabel = blockLabels[it->second];
                const bool wantShort = relaxOn && jmpRelaxOn &&
                    (jccLong.find(&instr) == jccLong.end());
                EncoderInstruction jmp = enc;
                jmp.rel8 = wantShort;
                const EncRow* row = row_for(jmp);
                if (!row) return fail("JMP missing EncRow");
                pad_for_jcc_erratum(mb, wantShort ? 2 : 5);   // rel8 2 bytes, rel32 5
                encode_emit(*row, jmp, mb, desc(instr.op).mem_base_pos);
                mb.use(targetLabel, wantShort ? RelKind::Rel8 : RelKind::Rel32);
                if (wantShort) {
                    jccSites.push_back({ &instr, targetLabel,
                                         static_cast<uint32_t>(mb.cursor()) });
                }
                return true;
}

bool SelfEmitRun::emitDivMod(const Instruction& instr) {
                const Op op = instr.op;
                // IDIV/IMOD/UDIV/UMOD : dividend goes through RAX,
                // divisor in rs2, result lands in RAX (DIV) or RDX
                // (MOD). The regalloc gives rs1 a soft RAX hint and rd
                // a soft RAX (DIV) or RDX (MOD) hint, but those are NOT hard guarantees
                // (rejected when rd would conflict with the RAX/RDX
                // clobber across the surrounding live range). So we
                // need the (un-)conditional move-in / move-out for
                // correctness.
                //
                // Sequence (sz = 1/2/4/8) :
                //   IF rs1 != RAX : mov  RAX, rs1
                //   IF signed     : CBW/CWD/CDQ/CQO         (extend RAX -> RDX:RAX)
                //   ELSE          : xor ah,ah               (sz=1)
                //                   xor rdx,rdx             (sz=2/4/8)
                //   (i)div rs2
                //   IF mod & sz>1 : IF rd != RDX : mov rd, RDX ; done
                //   IF mod & sz==1: movzx eax, ah           (rem in AH -> AL)
                //   IF rd != RAX  : mov  rd, RAX
                uint8_t sz = instr.operandBytes();
                bool signed_op = (op == Op::IDIV_RR) || (op == Op::IMOD_RR);
                bool is_mod    = (op == Op::IMOD_RR) || (op == Op::UMOD_RR);
                VReg rd  = instr.rd;
                VReg rs1 = instr.rs1;
                VReg rs2 = instr.rs2;
                VReg rax = physGpr(x64::RAX);
                VReg rdx = physGpr(x64::RDX);

                // SMULH/UMULH, the same RDX:RAX shape: mov rax, rs1 ; (i)mul rs2 ; mov rd, rdx.
                // The row keeps rs2 out of RAX, so the move-in cannot overwrite it.
                if (op == Op::SMULH_RR || op == Op::UMULH_RR) {
                    if (sz != 8) return fail("DIVMOD : high multiply is 8 bytes only");
                    if (rs1 != rax && !emit_synth(Op::MOV_RR, rax, rs1, NO_REG, 0, 0, 8, mb))
                        return fail("DIVMOD : MOV_RR move-in missing EncRow");
                    if (!emit_synth(op == Op::SMULH_RR ? Op::IMUL_R : Op::MUL_R, rs2, NO_REG, NO_REG,
                                    0, 0, 8, mb))
                        return fail("DIVMOD : (I)MUL_R missing EncRow");
                    if (rd != rdx && !emit_synth(Op::MOV_RR, rd, rdx, NO_REG, 0, 0, 8, mb))
                        return fail("DIVMOD : MOV_RR move-out missing EncRow");
                    return true;
                }

                // 1. Move dividend into RAX if not already there.
                if (rs1 != rax) {
                    if (!emit_synth(Op::MOV_RR, rax, rs1, NO_REG,
                                    0, 0, sz, mb)) {
                        return fail("DIVMOD : MOV_RR move-in missing EncRow");
                    }
                }

                // 2. Extend RAX into RDX:RAX (signed) or zero RDX (unsigned).
                if (signed_op) {
                    Op ext;
                    switch (sz) {
                        case 1: ext = Op::CBW; break;
                        case 2: ext = Op::CWD; break;
                        case 4: ext = Op::CDQ; break;
                        case 8: ext = Op::CQO; break;
                        default:
                            return fail("DIVMOD : unexpected size for sign-extend");
                    }
                    if (!emit_fixed(ext, mb)) return fail("DIVMOD : sign-extend missing EncRow");
                } else if (sz == 1) {
                    if (!emit_fixed(Op::XOR_AH_AH, mb)) return fail("DIVMOD : XOR_AH_AH missing EncRow");
                } else if (!emit_synth(Op::XOR_RR, rdx, rdx, NO_REG, 0, 0, 8, mb)) {
                    return fail("DIVMOD : XOR_RR missing EncRow");
                }

                // 3. (I)DIV rs2.
                if (!emit_synth(signed_op ? Op::IDIV_R : Op::DIV_R, rs2, NO_REG, NO_REG,
                                0, 0, sz, mb)) {
                    return fail("DIVMOD : (I)DIV_R missing EncRow");
                }

                // 4. A wide remainder is in RDX: one move out, none when rd is RDX (the
                //    row's rd hint). Only the byte form's AH goes through AL first.
                if (is_mod && sz != 1) {
                    if (rd != rdx && !emit_synth(Op::MOV_RR, rd, rdx, NO_REG, 0, 0, sz, mb))
                        return fail("DIVMOD : remainder MOV_RR missing EncRow");
                    return true;
                }
                if (is_mod && !emit_fixed(Op::MOVZX_EAX_AH, mb))
                    return fail("DIVMOD : MOVZX_EAX_AH missing EncRow");

                // 5. Move result into rd if needed.
                if (rd != rax) {
                    if (!emit_synth(Op::MOV_RR, rd, rax, NO_REG,
                                    0, 0, sz, mb)) {
                        return fail("DIVMOD : MOV_RR move-out missing EncRow");
                    }
                }
                return true;
}

bool SelfEmitRun::emitSseNonCommRR(const Instruction& instr, const EncoderInstruction& enc) {
                const Op op = instr.op;
                // Non-commutative SSE binop (SUBSS/SUBSD/DIVSS/DIVSD).
                // emit_prepare folds the easy cases to 2-addr (rs2 ==
                // NO_REG) ; the rd == rs2 != rs1 case stays 3-addr, which
                // the two-operand legacy form cannot express. Its VEX form
                // can, `vsubsd rd, rs1, rs2`, and the target has AVX (the
                // vectorizer emits it unconditionally; vexScalarEverywhere
                // rewrites every scalar op to it from -O1). This used to go
                // through a stack scratch, `sub rsp,16` / store / reload /
                // `add rsp,16`, an RSP adjustment in the middle of the body.
                //
                // For the normalised 2-addr case, just dispatch.
                if (instr.rs2 == NO_REG) {
                    const EncRow* row = row_for(enc);
                    if (!row) return fail("SSE_NONCOMM_RR : missing EncRow");
                    encode_emit(*row, enc, mb, desc(instr.op).mem_base_pos);
                    return true;
                }
                if (instr.rd != instr.rs2 || instr.rd == instr.rs1) {
                    return fail("SSE_NONCOMM_RR : unexpected un-normalized shape");
                }
                Op vexOp;
                switch (op) {
                    case Op::SUBSS_RR: vexOp = Op::VSUBSS_RRR; break;
                    case Op::SUBSD_RR: vexOp = Op::VSUBSD_RRR; break;
                    case Op::DIVSS_RR: vexOp = Op::VDIVSS_RRR; break;
                    case Op::DIVSD_RR: vexOp = Op::VDIVSD_RRR; break;
                    default: return fail("SSE_NONCOMM_RR : not a non-commutative scalar op");
                }
                if (!emit_synth(vexOp, instr.rd, instr.rs1, instr.rs2, 0, 0, 8, mb))
                    return fail("SSE_NONCOMM_RR : VEX three-operand form missing EncRow");
                return true;
}

// Per-function FP constant pool. SSE arith RM ops (ADDSD_RM,
// SUBSD_RM, MULSD_RM, DIVSD_RM) reference an 8-byte FP value via a
// RIP-relative load. The constants are appended to the function's
// bytes after the last instruction (8-byte aligned). Dedupe by
// value -- a function with two `+ 9.9` ops gets one shared entry.
// Emit the FP constant pool : align to 8 bytes, then `dq <bits>`
// per entry. mb.bind() sets the label's offset so the RIP-relative
// fixups patched at finalize() resolve to the right byte.
void SelfEmitRun::emitFpConstPool() {
    uint64_t _emT_fp = emit_pass_timer::start();
    if (!fpConstOrder.empty()) {
        mb.align(8, /*max_pad=*/7);
        for (uint64_t bits : fpConstOrder) {
            mb.bind(fpConstLabels[bits]);
            const size_t entry = mb.cursor();
            mb.emit_u64(bits);
            mb.record_data(entry);
        }
    }
    // The vector entries 32-aligned: a ymm operand never splits a cache line.
    if (!vecConstOrder.empty()) {
        mb.align(32, /*max_pad=*/31);
        for (uint64_t bits : vecConstOrder) {
            mb.bind(vecConstLabels[bits]);
            const size_t entry = mb.cursor();
            for (int q = 0; q < 4; ++q) mb.emit_u64(bits);
            mb.record_data(entry);
        }
    }
    // The sign entries aligned to their own width: a dword of 0x80000000 where the key's bit is set.
    for (uint64_t key : signConstOrder) {
        const uint8_t bytes = static_cast<uint8_t>(key >> 32);
        mb.align(bytes, static_cast<uint8_t>(bytes - 1));
        mb.bind(signConstLabels[key]);
        const size_t entry = mb.cursor();
        for (int q = 0; q < bytes / 8; ++q) {
            const uint64_t pair = key >> (2 * q);
            mb.emit_u64((pair & 1) << 31 | (pair >> 1 & 1) << 63);
        }
        mb.record_data(entry);
    }
    // The tables, whole qwords each.
    for (uint64_t key : tableOrder) {
        const std::vector<uint8_t>& bytes = poolTableBytes(static_cast<int64_t>(key));
        mb.align(kPoolTableAlign, kPoolTableAlign - 1);
        mb.bind(tableLabels[key]);
        const size_t entry = mb.cursor();
        for (size_t i = 0; i < bytes.size(); i += 8) {
            uint64_t q;
            std::memcpy(&q, &bytes[i], sizeof q);
            mb.emit_u64(q);
        }
        mb.record_data(entry);
    }
    flushRecords(nullptr, false);
    emit_pass_timer::stop("emit_fpConstPool", _emT_fp);
}

// The end of a round: true when another round must be emitted.
bool SelfEmitRun::demoteOverflowingJccs() {
    // ---- Relaxation fixpoint check -----------------------------------
    // relaxOn=false (debug): single pass, every Jcc rel32, nothing to check.
    // Relax path: every short Jcc's target is now bound, so its real int8
    // displacement (from the byte AFTER the branch to the target) is
    // known. Demote any that overflow to rel32 and re-emit; when none
    // overflow the layout is a fixpoint and equals the bytes we keep.
    // (Loop-align padding is recomputed with real positions each round but
    // uses a STABLE body-size estimate, so it needs no separate convergence
    // term -- demotion monotonicity absorbs its position coupling.)
    // This round's real block lengths become next round's align input. Done
    // before the convergence check so the final round also publishes them.
    blockEmitLenPrev.swap(blockEmitLenCur);
    const bool firstRealLens = !haveEmitLens;
    haveEmitLens = true;
    std::fill(blockEmitLenCur.begin(), blockEmitLenCur.end(), 0u);

    // Round 0 decided alignment from the predictor because no real lengths
    // existed yet. If this function actually has an aligned loop, spend ONE
    // more round so that decision is re-taken against measured lengths --
    // otherwise a function whose branches never demote would keep the round-0
    // answer forever (the demotion loop below is the only other thing that
    // re-emits, and it fires only when a Jcc overflows rel8). Gated on
    // sawAlignCandidate so functions with no aligned loop pay nothing.
    if (relaxOn && firstRealLens && sawAlignCandidate) return true;

    if (relaxOn) {
        bool demoted = false;
        for (const JccSite& s : jccSites) {
            const int64_t disp =
                static_cast<int64_t>(mb.bound_offset(s.target)) -
                static_cast<int64_t>(s.endOff);
            if (disp < -128 || disp > 127) {
                if (jccLong.insert(s.key).second) demoted = true;
            }
        }
        if (demoted) return true;   // re-emit with the grown decision set
    }
    return false;
}

// ---- Coverage invariant ------------------------------------------------
// With a listing captured, the emit log must TILE the bytes: a byte no record accounts
// for is a byte the listing cannot show (SETcc's movzx, DIVMOD, the SSE spill are the
// expanding cases). A new raw emit or expanding kind fails here.
void SelfEmitRun::checkListingCoverage() {
    if (L) {
        auto irAt = [&](size_t off) -> std::string {
            const Instruction* at = nullptr;
            for (const auto& s : irStarts) {
                if (s.first > off) break;
                at = s.second;
            }
            return at ? renderInstr(*at) : std::string("<before the first instruction>");
        };
        const MachBuffer::Gap g = mb.first_gap();
        if (g.found) {
            throw std::runtime_error(
                std::string("self-emit listing: ") + func.name.c_str() + " bytes [" +
                std::to_string(g.start) + ", " + std::to_string(g.end) + ") " +
                (g.twice ? "are recorded twice" : "have no record") +
                ", emitted by `" + irAt(g.start) + "`");
        }
    }
}

// Authority for JIT eligibility in self-emit mode. Mirrors the dispatch at
// the top of emit() exactly: a runtime op (lowered to primitive IR before
// byte emit) or a static SelfEmitKind that emit() can encode. Keep in
// lockstep with that switch.
bool JitSelfEmitter::canEmit(Op op) {
    if (getRuntimeOpLowering(op)) return true;
    switch (selfEmitKindFor(op)) {
        case SelfEmitKind::SKIP:            // pseudo-op : no codegen
        case SelfEmitKind::DISPATCH:
        case SelfEmitKind::MOV_COALESCE:
        case SelfEmitKind::LEA_COALESCE:
        case SelfEmitKind::SETCC_ZEXT:
        case SelfEmitKind::JCC:
        case SelfEmitKind::JMP:
        case SelfEmitKind::SSE_RM_FP_CONST:
        case SelfEmitKind::SSE_RM_MEM:
        case SelfEmitKind::DIVMOD:
        case SelfEmitKind::SSE_NONCOMM_RR:
        case SelfEmitKind::ASM_BLOCK:
            return true;
        case SelfEmitKind::INVARIANT_VIOLATION:  // must-not-appear / unregistered
            return false;
    }
    // Every SelfEmitKind must be classified above. No silent default: a kind
    // added to inphorm but not taught here would otherwise quietly make every
    // function using it JIT-ineligible. Force the maintainer to classify it.
    throw std::runtime_error(
        std::string("JitSelfEmitter::canEmit: unhandled SelfEmitKind for op ")
        + kInstrTable[static_cast<size_t>(op)].mnemonic);
}

// ============================================================================
// Runtime ops -- DROP / CORO_YIELD / CALL / GLOBAL_ADDR / RODATA_ADDR /
// FUNC_ADDR / CALL_INDIRECT / SWITCH_BR -- are LOWERED to primitive IR
// before byte emit runs (cfg/transforms/emit_lower_runtime_ops.cpp); the
// lowerings own the runtime-op expansion.
//
// Below are only the LISTING RENDERERS -- renderInstr invokes them
// so each runtime op shows up as one line of IR text
// (`; drop type=N`, `call name`) instead of its ~50-instruction
// primitive expansion. registerJitSelfEmitters in emit_lower_runtime_ops.cpp
// pairs each renderer with its lowering.
// ============================================================================

// ============================================================================
// Listing renderers for runtime-registered ops (renderInstr).
// ============================================================================
// One renderer per registered runtime op, paired with the lowering in
// emit_lower_runtime_ops.cpp's `registerJitSelfEmitters`. Renderers run on
// the PRE-lowering snapshot so each runtime op appears as a single
// assembly-listing line, NOT its ~50-instruction expansion. File-scope (no
// namespace) so emit_lower_runtime_ops.cpp can register them.

// A segment op's offset for a LISTING. A renderer must not throw (renderInstr is how every
// diagnostic names an instruction, including the operand-mismatch one), so an unexpected
// alternative prints as such.
static std::string segmentOffsetText(const Instruction& in) {
    if (const OpndGlobal* g = std::get_if<OpndGlobal>(&in.operand)) return std::to_string(g->offset);
    if (const OpndRodata* r = std::get_if<OpndRodata>(&in.operand)) return std::to_string(r->offset);
    if (const OpndTls* t = std::get_if<OpndTls>(&in.operand))       return std::to_string(t->offset);
    return "<" + operandText(in) + ">";
}

void render_addr_sentinel(const Instruction& in, std::string& out) {
    out.append("lea ");
    out.append(inphorm::gname(in.rd, 8));   // 64-bit: these load an address
    out.append(", [sentinel ");
    out.append(segmentOffsetText(in));
    out.append("]");
}
void render_tls_addr(const Instruction& in, std::string& out) {
    // Shows the module-local offset and its owner, not the resolved address:
    // the base is read from the TCB slot at run time, so there is no single
    // address to print, and a listing that invented one would be a lie.
    out.append("tls_addr ");
    out.append(inphorm::gname(in.rd, 8));
    out.append(", [tcb + base(");
    const OpndTls* t = std::get_if<OpndTls>(&in.operand);   // never throws: see segmentOffsetText
    out.append(!t ? "?" : t->module.empty() ? "(none)" : t->module.c_str());
    out.append(") + ");
    out.append(segmentOffsetText(in));
    out.append("]");
}
// FUNC_ADDR names its target by `funcName`; it has no id until lower_func_id_imm32
// resolves the name, and its `disp` is unset, so print the name.
void render_func_id_imm32(const Instruction& in, std::string& out) {
    out.append("mov ");
    out.append(inphorm::gname(in.rd, 8));
    out.append(", funcId(");
    out.append(in.funcName.c_str());
    out.append(")");
}
void render_drop_listing(const Instruction& in, std::string& out) {
    out.append("; drop type=");
    if (const OpndDropType* d = std::get_if<OpndDropType>(&in.operand))   // never throws: see segmentOffsetText
        out.append(std::to_string(d->typeId));
    else
        out.append("<" + operandText(in) + ">");
    // NAME the type, not just its registry index. The index means something
    // only against the registry of the process that resolves it, so a listing
    // printing it alone cannot be read without a second trace to map it back.
    // Both producers of a DROP set `callReturnType`: drop elaboration on the
    // script side, the pmod reader's type remap on the import side.
    if (in.callReturnType) {
        out.append(" (");
        out.append(in.callReturnType->name.c_str());
        out.append(")");
    }
}
void render_mem_copy_listing(const Instruction& in, std::string& out) {
    out.append("mem_copy [r");
    out.append(std::to_string(static_cast<int>(in.rs1.num())));   // dest
    out.append("] <- [r");
    out.append(std::to_string(static_cast<int>(in.rs2.num())));   // src
    out.append("], ");
    out.append(std::to_string(in.imm));
    out.append(" bytes (tmp r");
    out.append(std::to_string(static_cast<int>(in.rd.num())));    // scratch
    out.append(")");
}
void render_mem_zero_listing(const Instruction& in, std::string& out) {
    out.append("mem_zero [r");
    out.append(std::to_string(static_cast<int>(in.rs1.num())));   // dest
    out.append("] <- 0, ");
    out.append(std::to_string(in.imm));
    out.append(" bytes (tmp r");
    out.append(std::to_string(static_cast<int>(in.rd.num())));    // scratch
    out.append(")");
}
void render_mem_fill_listing(const Instruction& in, std::string& out) {
    out.append("mem_fill [r");
    out.append(std::to_string(static_cast<int>(in.rs1.num())));   // dest
    out.append("] <- r");
    out.append(std::to_string(static_cast<int>(in.rs3.num())));   // value
    out.append(" x r");
    out.append(std::to_string(static_cast<int>(in.rs2.num())));   // count
    out.append(", ");
    out.append(std::to_string(static_cast<int>(in.size)));
    out.append("-byte elements");
}
void render_mem_copy_n_listing(const Instruction& in, std::string& out) {
    out.append("mem_copy_n [r");
    out.append(std::to_string(static_cast<int>(in.rs1.num())));   // dest
    out.append("] <- [r");
    out.append(std::to_string(static_cast<int>(in.rs2.num())));   // src
    out.append("], r");
    out.append(std::to_string(static_cast<int>(in.rs3.num())));   // byte count
    out.append(" bytes");
}
void render_coro_yield_listing(const Instruction& in, std::string& out) {
    (void)in;
    out.append("; coro_yield");
}
void render_preempt_check_listing(const Instruction& in, std::string& out) {
    out.append("preempt_check ");   // charge the budget slot `cost` (lower_preempt_check)
    out.append(std::to_string(InstrAccess::preemptCheckCost(in)));
    const int32_t suspendId = InstrAccess::preemptCheckSuspendId(in);
    if (suspendId >= 0) out.append(" suspend=" + std::to_string(suspendId));
}
void render_actor_slot_listing(const Instruction& in, std::string& out) {
    out.append("actor_slot_load ");
    out.append(std::to_string(in.imm));
}
void render_call_direct_listing(const Instruction& in, std::string& out) {
    out.append("call ");
    out.append(in.funcName.c_str());
    // The explicit form of a DROP: marked, so a listing or trace still shows the drop site.
    if (in.hasFlag(FLAG_DROP_CALL)) out.append("  ; drop-call");
}

void render_tail_jmp_listing(const Instruction& in, std::string& out) {
    out.append("jmp ");          // TCO tail transfer (no return-address push)
    out.append(in.funcName.c_str());
}
void render_call_indirect_listing(const Instruction& in, std::string& out) {
    (void)in;
    out.append("call [indirect]");
}
void render_switch_br_listing(const Instruction& in, std::string& out) {
    (void)in;
    out.append("; switch_br");
}

