#include <platphorm/jit_unwind.h>

#include <inphorm/x64_regs.h>   // x64::RBP

#include <platphorm/phorm_trace.h>
#include <platphorm/runtime_flags.h>   // kUnwindTrace

#include <cstddef>
#include <cstdint>
#include <vector>

// ============================================================================
// Prologue instruction-size helpers -- SHARED by the Windows (RUNTIME_FUNCTION
// / UNWIND_INFO) and Linux (DWARF .eh_frame) unwind emitters. Both walk the SAME
// prologue -- push rbp -> GPR-CSR pushes -> sub rsp -> lea rbp -> XMM saves;
// frameless omits push rbp / lea rbp -- and need each instruction's byte length
// to place unwind codes / CFI advance_loc at the right PC offsets. ONE source of
// truth for the prologue shape.
// ============================================================================

// `push rbp` is 1 byte (0x55); the frameless prologue starts at offset 0.
constexpr uint8_t PROLOGUE_PUSH_RBP_END = 1;

// `sub rsp, imm`: 4 bytes for imm8, 7 for imm32.
inline uint8_t subRspSize(size_t stackSize) {
    int64_t s = static_cast<int64_t>(stackSize);
    return (s >= -128 && s <= 127) ? 4u : 7u;
}
// `lea rbp, [rsp + disp]`: REX.W + 8D + ModR/M + SIB + disp8|disp32.
inline uint8_t leaRbpRspSize(size_t stackSize) {
    int64_t s = static_cast<int64_t>(stackSize);
    return 4u + ((s >= -128 && s <= 127) ? 1u : 4u);
}
// An XMM callee-save is `movaps [base+disp], xmmN`: the FULL 128 bits, which is what
// Win64 obliges a callee to preserve and what UWOP_SAVE_XMM128 restores.
// `movaps [rbp+disp], xmmN`: [REX.R for xmm8+] + 0F 29 + ModR/M + disp8|disp32.
inline uint8_t movapsMRSize(int8_t reg, int32_t disp) {
    uint8_t bytes = 2 /*0F 29*/ + 1 /*ModR/M*/;
    if (reg >= 8) bytes += 1;  // REX.R for xmm8-15
    bytes += (disp >= -128 && disp <= 127) ? 1u : 4u;
    return bytes;
}
// `movaps [rsp+disp], xmmN` (frameless): adds a SIB byte (rsp base); disp==0 uses
// the no-displacement form.
inline uint8_t movapsMRSizeRsp(int8_t reg, int32_t disp) {
    uint8_t bytes = 2 /*0F 29*/ + 1 /*ModR/M*/ + 1 /*SIB (rsp base)*/;
    if (reg >= 8) bytes += 1;  // REX.R for xmm8-15
    if (disp != 0) bytes += (disp >= -128 && disp <= 127) ? 1u : 4u;
    return bytes;
}
// Inline stack probes, emitted immediately BEFORE `sub rsp` for any frame
// larger than one page (jit_emitter_self.cpp::emit_stack_probes): one
// 8-byte `or qword [rsp - off], 0` per probed page, and zero bytes at all for
// a frame of a page or less.
//
// This must track that emitter exactly. This file is the single source of
// truth for prologue OFFSETS, so if the two disagree the unwind codes point at
// the wrong bytes and the OS unwinder falls back to leaf-function handling for
// the frame -- which the registration filter rejects outright rather than
// letting it silently break an unrelated throw.
// The probe is a fixed-size LOOP, so this is a constant rather than a function
// of the frame size -- which is deliberate: SizeOfProlog below is a single
// byte, and a size-dependent probe could overflow it on a large frame.
constexpr int64_t  STACK_PROBE_PAGE  = 4096;
constexpr uint32_t STACK_PROBE_BYTES = 32;
inline uint32_t stackProbeSize(size_t stackSize) {
    return static_cast<int64_t>(stackSize) > STACK_PROBE_PAGE ? STACK_PROBE_BYTES : 0u;
}

// `push <gpr>`: 1 byte for RAX-RDI, 2 (REX.B) for R8-R15.
inline uint8_t pushRegSize(int8_t reg) { return reg >= 8 ? 2u : 1u; }
// `mov [rbp+disp], r64` (legacy GPR callee-save-to-slot): REX.W(+R for r8-15) +
// 89 + ModR/M + disp8|disp32. REX is one byte regardless of the source reg; the
// rbp base always needs a displacement (disp8=0 for disp==0).
inline uint8_t movGprMRSize(int8_t /*reg*/, int32_t disp) {
    return 1u /*REX*/ + 1u /*89*/ + 1u /*ModR/M*/
         + ((disp >= -128 && disp <= 127) ? 1u : 4u);
}

// Where each unwind-relevant instruction of a frame's prologue ENDS, as a byte offset from
// the function start -- the one reconstruction both unwind formats describe. An unwind code's
// CodeOffset, and a CFI advance, is the offset of the first byte AFTER its instruction.
//
// Order:  push rbp  ->  sub rsp, N  ->  lea rbp, [rsp+N]  ->  saves...
// With GPR callee-saves:
//   push rbp -> push <CSR_i> (push order) -> sub rsp, N -> lea rbp -> xmm saves
// Frameless: no `push rbp` / no `lea rbp`, so the prologue is
//   push <CSR_i> -> sub rsp, N_f -> xmm saves
// and the first CSR push (or the SUB, if no GPR CSRs) starts at offset 0.
struct PrologueGeometry {
    bool   rbpPushedAsCsr;
    size_t allocSize;                  // the `sub rsp, N` immediate; 0 = no SUB
    bool   hasAlloc;
    uint32_t pushRbpEnd;               // 0 frameless
    std::vector<uint32_t> gprPushEnd;  // per gprSaves entry, in push order
    uint32_t lastPushEnd;
    uint32_t subRspEnd;                // after the stack probes and the SUB
    uint32_t leaRbpEnd;                // == subRspEnd frameless (no LEA)
    std::vector<uint32_t> gprSlotEnd;  // per gprSlotSaves entry (legacy MOV-saves)
    uint32_t afterGprSlots;
    std::vector<uint32_t> xmmEnd;      // per xmmSaves entry
    uint32_t prologueEnd;              // the whole prologue's size
};

PrologueGeometry prologueGeometry(const JitFrameDesc& frame) {
    PrologueGeometry g;
    const size_t stackSize = frame.stackSize;
    const bool   frameless = frame.frameless;

    // The actual `sub rsp, N` immediate. RBP model: N == stackSize. Frameless:
    // N_f = stackSize + 8 (the +8 flips the 16-alignment parity that
    // omitting `push rbp` removes). genFrameEnter always emits the SUB
    // frameless, so allocSize >= 8 there -- hasAlloc is always true frameless.
    // EXCEPTION: when RBP is itself pushed as a GP callee-save (frameless GP
    // allocation), the `push rbp` is present (in gprSaves), NOT omitted -- so
    // the +8 is suppressed and N_f == stackSize, matching FrameLayout /
    // frame_finalize / returnAddrOffsetFromRsp. (RBP == x64 reg id 5.)
    g.rbpPushedAsCsr = false;
    for (size_t i = 0; i < frame.numGprSaves; ++i) {
        if (frame.gprSaves[i].reg == x64::RBP) { g.rbpPushedAsCsr = true; break; }
    }
    // `noFrameAlloc`: FrameLayout elided the prologue SUB entirely (a call-free
    // function with an empty frame), so there is no allocation to describe --
    // `hasAlloc` goes false, which is also what stops the prologue verifier
    // expecting a `sub rsp` that was never emitted.
    g.allocSize = frame.noFrameAlloc
        ? 0
        : ((frameless && !g.rbpPushedAsCsr) ? stackSize + 8 : stackSize);
    // The JIT emitter omits `sub rsp, N` when N == 0 (a leaf-ish RBP-model
    // function with no locals and no outgoing args). The prologue is then
    // just 4 bytes (push rbp; mov rbp, rsp) -- no ALLOC unwind code, and
    // SizeOfProlog matches that. Frameless always subtracts (allocSize >= 8).
    g.hasAlloc = g.allocSize > 0;

    g.pushRbpEnd = frameless ? 0u : PROLOGUE_PUSH_RBP_END;
    // GPR callee-saves are PUSHed (between `push rbp` and `sub rsp`).
    // `gprSaves` carries the push ORDER (gprSaves[0] = first pushed, smallest
    // CodeOffset); `rbpOffset` is unused for pushes. Each push is 1 byte
    // (0x50+r) or 2 (REX.B for R8-R15).
    uint32_t cur = g.pushRbpEnd;
    for (size_t i = 0; i < frame.numGprSaves; ++i) {
        cur += pushRegSize(frame.gprSaves[i].reg);
        g.gprPushEnd.push_back(cur);
    }
    g.lastPushEnd = cur;
    // Probes sit between the pushes and the SUB, so they shift every offset
    // from the SUB onward.
    g.subRspEnd = g.hasAlloc
        ? g.lastPushEnd + stackProbeSize(g.allocSize) + subRspSize(g.allocSize)
        : g.lastPushEnd;
    // No `lea rbp` under frame-pointer omission -- XMM saves follow the SUB.
    g.leaRbpEnd = (g.hasAlloc && !frameless) ? g.subRspEnd + leaRbpRspSize(stackSize)
                                             : g.subRspEnd;
    // Legacy GPR callee-saves are MOV'd to frame slots right after LEA RBP,
    // BEFORE the XMM slot-saves (the SSA path PUSHes them instead, via gprSaves).
    cur = g.leaRbpEnd;
    for (size_t i = 0; i < frame.numGprSlotSaves; ++i) {
        cur += movGprMRSize(frame.gprSlotSaves[i].reg, frame.gprSlotSaves[i].rbpOffset);
        g.gprSlotEnd.push_back(cur);
    }
    g.afterGprSlots = cur;
    // XMM saves come next: after the LEA (RBP model) or the SUB (frameless).
    // Frameless saves are
    // `movaps [rsp + (stackSize+rbpOffset)], xmm` (SIB + RSP-relative disp),
    // so they're sized differently from the RBP `movaps [rbp+rbpOffset]` form.
    for (size_t i = 0; i < frame.numXmmSaves; ++i) {
        const JitXmmSave& s = frame.xmmSaves[i];
        cur += frameless ? movapsMRSizeRsp(s.reg, static_cast<int32_t>(stackSize) + s.rbpOffset)
                         : movapsMRSize(s.reg, s.rbpOffset);
        g.xmmEnd.push_back(cur);
    }
    g.prologueEnd = cur;
    return g;
}


#ifdef _WIN32

#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <algorithm>   // std::sort for the batched unwind table
#include <memory>
#include <mutex>
#include <string>
#include <stdexcept>
#include <vector>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

// Per-thread file trace for the JIT unwind-table registration path,
// gated by the env var PHORM_UNWIND_TRACE. Each thread writes to
// <trace>/unwind_trace.<pid>.<tid>.log (Windows). Mirrors the
// actorTrace setup in actor_runtime.cpp.
static TraceCategory g_unwindTraceCategory(kUnwindTrace, "unwind_trace", /*flushEachWrite=*/false);

void unwindTrace(const char* fmt, ...) {
    if (!g_unwindTraceCategory.enabled()) return;
    va_list args; va_start(args, fmt);
    g_unwindTraceCategory.write(fmt, args);
    va_end(args);
    // The JIT-unwind trace is a debugging aid for crashes WHERE WE SUSPECT
    // unwind metadata is wrong; we'd rather lose throughput than lose the
    // last few lines because the process died before fflush. Phorm's only
    // other tracers are safe to defer (actors etc. don't crash under their
    // own write paths).
    flushAllTraceFiles();
}

// ============================================================================
// UNWIND_CODE / UNWIND_INFO layout reference (winnt.h equivalents)
// ============================================================================
//
// We define our own structs so we don't drag winnt.h's PRUNTIME_FUNCTION-
// related machinery into our header. Layouts match the ABI exactly.
//
// UNWIND_CODE: 2 bytes
//     CodeOffset       : 1 byte  (offset in the prologue right AFTER the op)
//     UnwindOp:OpInfo  : 1 byte  (low 4 bits = op, high 4 bits = info)
//
// UNWIND_INFO: 4 bytes header + UNWIND_CODE[]
//     Version:Flags    : 1 byte  (low 3 = version, high 5 = flags)
//     SizeOfProlog     : 1 byte  (total prologue bytes)
//     CountOfCodes     : 1 byte  (number of UNWIND_CODE slots)
//     FrameRegister:FrameOffset : 1 byte
//                        (low 4 = reg, high 4 = scaled offset)
//
// Op codes used here:
//   UWOP_PUSH_NONVOL = 0   info = nonvol reg #
//   UWOP_ALLOC_LARGE = 1   info = 0 → next slot has size/8 (max 512K-8)
//                          info = 1 → next 2 slots have full size (4G)
//   UWOP_ALLOC_SMALL = 2   info = (size-8)/8  (size <= 128)
//   UWOP_SET_FPREG   = 3   info = 0; FrameOffset comes from header
//
// Per-record extra slots (info, plus optional padding):
//   PUSH_NONVOL : 0
//   ALLOC_SMALL : 0
//   ALLOC_LARGE : 1 (info=0) or 2 (info=1) — extra UNWIND_CODE slots used
//                  as raw u16 / u32 size (not as further unwind ops)
//   SET_FPREG   : 0

// The ABI's unwind operation codes, an enum because they are a closed set: this file emits
// all but ALLOC_SMALL (an allocation always takes the ALLOC_LARGE form).
enum UnwindOp : uint8_t {
    UWOP_PUSH_NONVOL = 0,
    UWOP_ALLOC_LARGE = 1,
    UWOP_ALLOC_SMALL = 2,
    UWOP_SET_FPREG   = 3,
    UWOP_SAVE_NONVOL = 4,  // info=reg, +1 slot=offset/8 (u16)
    // XMM callee-save. MUST be 8 (UWOP_SAVE_XMM128), +1 slot = offset/16.
    //
    // Not 5: that is UWOP_SAVE_NONVOL_FAR, a GENERAL-PURPOSE save whose operand is a
    // 32-bit offset spanning TWO extra slots, so the unwinder would read an XMM save
    // as a far GPR save and consume the following two codes as its offset. (The
    // deprecated 8-byte XMM save, 6, was removed from the ABI.) Corrupt unwind data
    // of that kind faults only when the garbage offset lands unmapped, so the
    // failure appears to depend on unrelated things.
    UWOP_SAVE_XMM128 = 8,
};

constexpr uint8_t REG_RBP = 5;  // x64 ABI register number for RBP

#pragma pack(push, 1)
struct UnwindCode {
    uint8_t codeOffset;
    uint8_t opAndInfo;   // (info << 4) | op
};

struct UnwindInfoHeader {
    uint8_t versionAndFlags;        // version (low 3) | flags (high 5)
    uint8_t sizeOfProlog;
    uint8_t countOfCodes;
    uint8_t frameRegAndOffset;      // reg (low 4) | offset/16 (high 4)
};
#pragma pack(pop)

// One registered entry. UNWIND_INFO bytes live INLINE in the JIT page
// — in the JIT_UNWIND_TRAILING_BYTES area immediately after the
// function's code — so the UnwindData RVA from BaseAddress=codeStart
// is just `codeSize`, always within u32 range. RUNTIME_FUNCTION lives
// on the C++ heap because RtlAddFunctionTable just stores a pointer
// to it; the struct itself can be anywhere addressable.
struct UnwindRegistration {
    void*               codeStart;
    std::string         name;        // for diagnostics
    RUNTIME_FUNCTION    runtimeFunction;
};

std::mutex g_unwindMu;
std::vector<std::unique_ptr<UnwindRegistration>> g_entries;

// Batched registration (parallel emit + AOT-shaped .pdata table). Functions in
// the shared code arena collect their base-relative RUNTIME_FUNCTION here and are
// installed with a single RtlAddFunctionTable after the emit join, instead of one
// serialized OS call per function. Installed arrays persist (RtlAddFunctionTable
// stores the pointer, not a copy) and are torn down in unregisterAllJitFunctionUnwind.
std::vector<RUNTIME_FUNCTION> g_batchPending;
std::vector<std::unique_ptr<std::vector<RUNTIME_FUNCTION>>> g_batchTables;

// Counters reset on each unregisterAllJitFunctionUnwind so the
// summary trace line maps to one Interpreter / CodeCache lifetime.
size_t g_registeredCount = 0;
size_t g_filteredCount = 0;

// One (name, reason) per filter rejection. Walked + thrown by
// `throwIfJitUnwindFilterErrors()` after `JitCompiler::compileAll()` so a
// rejected registration never silently falls back to the OS leaf-function
// unwind path (which the wrong-variant test exposed as brittle: an
// unrelated successful registration in the same process can perturb the
// OS's bookkeeping enough to break the fallback for filtered functions).
// Cleared in `unregisterAllJitFunctionUnwind` alongside the other counters.
struct FilterReason {
    std::string name;
    std::string reason;
};
std::vector<FilterReason> g_filterReasons;

// Prologue instruction-size helpers (PROLOGUE_PUSH_RBP_END, subRspSize,
// leaRbpRspSize, movapsMRSize, movapsMRSizeRsp, pushRegSize) are SHARED with the
// Linux DWARF emitter and live above the `#ifdef _WIN32` -- one source of truth
// for the prologue shape.

// Records a filtered registration with reason text. Also pushed onto
// `g_filterReasons` so `throwIfJitUnwindFilterErrors()` can surface every
// rejection as a single batched error at the end of compileAll. The
// "PHORM_NO_UNWIND env gate" reason is the one legitimate opt-out and is
// elided from the throw list.
void noteJitFunctionUnwindFiltered(const char* name, const char* reason) {
    std::lock_guard<std::mutex> lock(g_unwindMu);
    ++g_filteredCount;
    unwindTrace("filter name=%s reason=%s", name ? name : "?", reason);
    if (reason && std::strcmp(reason, "PHORM_NO_UNWIND env gate") == 0) {
        return;
    }
    g_filterReasons.push_back({name ? std::string(name) : std::string("?"),
                               reason ? std::string(reason) : std::string("?")});
}

void throwIfJitUnwindFilterErrors() {
    std::vector<FilterReason> snapshot;
    {
        std::lock_guard<std::mutex> lock(g_unwindMu);
        snapshot.swap(g_filterReasons);
    }
    if (snapshot.empty()) return;
    std::string msg = "JIT unwind metadata filter rejected ";
    msg += std::to_string(snapshot.size());
    msg += " function(s) :\n";
    for (const auto& f : snapshot) {
        msg += "  - ";
        msg += f.name;
        msg += " : ";
        msg += f.reason;
        msg += "\n";
    }
    msg += "Each rejection would force the OS unwinder to fall back to "
           "leaf-function handling for that frame, which is brittle (an "
           "unrelated successful registration can break it for unrelated "
           "throws). Fix the codegen so the unwind metadata fits, or relax "
           "the filter in jit_unwind.cpp if the shape is genuinely "
           "encodable.";
    throw std::runtime_error(msg);
}

// Every CodeOffset is a byte: an offset past 255 is a layout UNWIND_INFO cannot describe.
bool anyOffsetPast255(const std::vector<uint32_t>& ends) {
    for (uint32_t e : ends) if (e > 255) return true;
    return false;
}

// The offsets as the UNWIND_CODE bytes they become: each is <= prologueSize <= 255.
std::vector<uint8_t> prologueOffsetBytes(const std::vector<uint32_t>& ends) {
    std::vector<uint8_t> out;
    out.reserve(ends.size());
    for (uint32_t e : ends) out.push_back(static_cast<uint8_t>(e));
    return out;
}

// buildWin64UnwindInfo's state: the frame unpacked to the names the encoding and the
// prologue check read, and the geometry derived from it.
struct Win64UnwindBuild {
    const uint8_t* codeStart;
    size_t codeSize;
    const JitFrameDesc& frame;
    const char* name;
    std::vector<uint8_t>& unwindInfo;

    // Unpacked to the names the body already uses, so the frame description
    // changed shape without the RUNTIME_FUNCTION logic below moving at all.
    size_t stackSize{};
    bool   frameless{};
    const JitGprSave* gprSaves{};
    size_t numGprSaves{};
    const JitXmmSave* xmmSaves{};
    size_t numXmmSaves{};
    const JitGprSave* gprSlotSaves{};
    size_t numGprSlotSaves{};
    const char* nameStr{};
    PrologueGeometry geo{};
    size_t allocSize{};
    bool allocLarge32{};
    bool hasAlloc{};
    size_t prologueSize{};
    uint8_t pushRbpEnd{};
    size_t  lastPushEnd{};
    uint8_t subRspEnd{};
    uint8_t leaRbpEnd{};
    uint8_t afterGprSlots{};
    std::vector<uint8_t> gprPushEndOffsets{};
    std::vector<uint8_t> gprSlotEndOffsets{};
    std::vector<uint8_t> xmmSaveEndOffsets{};
    bool canEncodeFp{};
    size_t totalCodes{};

    bool prepare();
    bool writeCodes();
    bool verifyPrologue();
};

// Unpack the frame and refuse what UNWIND_INFO cannot describe.
bool Win64UnwindBuild::prepare() {
    stackSize       = frame.stackSize;
    frameless       = frame.frameless;
    gprSaves        = frame.gprSaves;
    numGprSaves     = frame.numGprSaves;
    xmmSaves        = frame.xmmSaves;
    numXmmSaves     = frame.numXmmSaves;
    gprSlotSaves    = frame.gprSlotSaves;
    numGprSlotSaves = frame.numGprSlotSaves;
    // The legacy allocator MOV-saves its callee-saved GPRs to frame slots, right
    // after `lea rbp` and before the XMM saves, on Win64 as on SysV -- described
    // below with UWOP_SAVE_NONVOL, as the DWARF path describes them. (This once
    // assumed legacy PUSHed them and discarded these, so an exception unwinding
    // through a legacy frame never restored its callee-saved GPRs.)
    nameStr = name ? name : "?";
    unwindTrace("enter name=%s code=%p size=%zu stack=%zu frameless=%d gpr=%zu xmm=%zu",
                nameStr, codeStart, codeSize, stackSize, (int)frameless,
                numGprSaves, numXmmSaves);
    if (!codeStart || codeSize == 0) {
        noteJitFunctionUnwindFiltered(name, "null/zero");
        return false;
    }
    if ((stackSize % 8) != 0) {
        noteJitFunctionUnwindFiltered(name, "alignment");
        return false;
    }

    geo = prologueGeometry(frame);
    allocSize = geo.allocSize;

    // ALLOC_LARGE has two forms: OpInfo 0, the size / 8 in ONE extra slot (to 512K-8),
    // and OpInfo 1, the size unscaled in TWO (a u32). Both are needed: a frame past
    // 512K-8 -- a 1 MB local buffer, or a 100,000-element constant array's init
    // temporary -- cannot be described by the first.
    constexpr size_t ALLOC_LARGE_FMT1_MAX = (1u << 19) - 8;
    allocLarge32 = allocSize > ALLOC_LARGE_FMT1_MAX;
    if (allocSize > 0xFFFFFFF8u) {
        noteJitFunctionUnwindFiltered(name, "stack > 4G");
        return false;
    }

    hasAlloc = geo.hasAlloc;

    if (anyOffsetPast255(geo.gprPushEnd)) {
        noteJitFunctionUnwindFiltered(name, "gpr push offset > 255");
        return false;
    }
    if (anyOffsetPast255(geo.gprSlotEnd)) {
        noteJitFunctionUnwindFiltered(name, "gpr slot save offset > 255");
        return false;
    }
    if (anyOffsetPast255(geo.xmmEnd)) {
        noteJitFunctionUnwindFiltered(name, "xmm save offset > 255");
        return false;
    }

    prologueSize = geo.prologueEnd;
    if (prologueSize > 255) {
        noteJitFunctionUnwindFiltered(name, "prol > 255");
        return false;
    }
    if (prologueSize > codeSize) {
        noteJitFunctionUnwindFiltered(name, "prol > codeSize");
        return false;
    }

    pushRbpEnd    = static_cast<uint8_t>(geo.pushRbpEnd);
    lastPushEnd   = geo.lastPushEnd;
    subRspEnd     = static_cast<uint8_t>(geo.subRspEnd);
    leaRbpEnd     = static_cast<uint8_t>(geo.leaRbpEnd);
    afterGprSlots = static_cast<uint8_t>(geo.afterGprSlots);
    gprPushEndOffsets = prologueOffsetBytes(geo.gprPushEnd);
    gprSlotEndOffsets = prologueOffsetBytes(geo.gprSlotEnd);
    xmmSaveEndOffsets = prologueOffsetBytes(geo.xmmEnd);

    // SET_FPREG only applies in the RBP model AND requires stackSize to
    // fit the FrameOffset field (4 bits scaled by 16 → 0..240, must be
    // 16-aligned). For functions outside that envelope we still register
    // with valid unwind metadata, just without SET_FPREG : the OS uses
    // RSP-based unwinding (FrameRegister=0) and the actual prologue's
    // FP setup is irrelevant for the unwind walk. This covers
    //   - non-16-aligned stacks (e.g. odd CSR count with K-odd geometry
    //     gives stackSize == 8 mod 16).
    //   - large stacks > 240 bytes (FrameOffset units wraps at 16),
    //     registered with ALLOC_LARGE alone.
    // Unregistered, both classes would rely on the OS leaf-function
    // fallback, which is brittle (an unrelated registration in the same
    // process can perturb its behavior -- see the wrong-variant test).
    canEncodeFp = !frameless && hasAlloc
                              && (stackSize % 16 == 0)
                              && (stackSize / 16 <= 15);

    // Slot accounting (each UNWIND_CODE is 16 bits; ALLOC_LARGE and SAVE_XMM
    // consume an extra slot for the size/offset payload):
    //   PUSH_NONVOL RBP (RBP model only)                       : 1 slot
    //   ALLOC_LARGE (only if hasAlloc): op + u16 size          : 2 slots
    //                                   (op + u32 past 512K-8  : 3 slots)
    //   SET_FPREG (only if canEncodeFp)                        : 1 slot
    //   PUSH_NONVOL per GPR CSR (no payload)                   : 1 slot each
    //   SAVE_NONVOL per legacy GPR slot save: op + u16 (off/8) : 2 slots each
    //   SAVE_XMM128 per XMM: op + u16 (frame-base offset/16)   : 2 slots each
    // RBP model base = PUSH_NONVOL RBP (1) + ALLOC (2) + SET_FPREG (1 if
    // canEncodeFp) = 3 or 4 (or just 1 for the no-alloc leaf case).
    // Frameless base = ALLOC (2) only — no `push rbp`, no SET_FPREG
    // (allocSize >= 8 so hasAlloc holds).
    const size_t baseSlots = (frameless ? 2
                                        : (hasAlloc ? (canEncodeFp ? 4 : 3) : 1))
                           + (hasAlloc && allocLarge32 ? 1 : 0);
    totalCodes = baseSlots + numGprSaves * 1 + numGprSlotSaves * 2
               + numXmmSaves * 2;
    if (totalCodes > 255) {
        noteJitFunctionUnwindFiltered(name, "codes > 255");
        return false;
    }
    // The reservation every JIT function gets is sized from this accounting
    // (kJitUnwindMaxSlots); a frame past it means a save list longer than the
    // callee-saved registers it can hold.
    if (totalCodes > kJitUnwindMaxSlots)
        throw std::logic_error(std::string("JIT unwind: ") + nameStr + " needs " +
                               std::to_string(totalCodes) + " unwind codes, past the " +
                               std::to_string(kJitUnwindMaxSlots) +
                               " the trailing area is sized for (gpr=" +
                               std::to_string(numGprSaves) + " slot=" +
                               std::to_string(numGprSlotSaves) + " xmm=" +
                               std::to_string(numXmmSaves) + ")");
    return true;
}

// The UNWIND_INFO header and its codes, into `unwindInfo`; false when a save offset
// cannot be encoded.
bool Win64UnwindBuild::writeCodes() {
    // Slot count rounds up to even (alignment requirement).
    const size_t paddedCodes = (totalCodes + 1) & ~size_t(1);
    const size_t unwindBytesNeeded = sizeof(UnwindInfoHeader) +
                                     paddedCodes * sizeof(UnwindCode);
    unwindInfo.assign(unwindBytesNeeded, 0);
    uint8_t* unwindArea = unwindInfo.data();

    auto* hdr = reinterpret_cast<UnwindInfoHeader*>(unwindArea);
    hdr->versionAndFlags = 0x01;                   // version 1, no flags
    hdr->sizeOfProlog = static_cast<uint8_t>(prologueSize);
    hdr->countOfCodes = static_cast<uint8_t>(totalCodes);

    // FrameRegister=RBP, FrameOffset=stackSize/16 (canonical MSVC layout
    // when a frame pointer is in use). The prologue does
    //   push rbp; sub rsp, N; lea rbp, [rsp + N]
    // — RBP is established AFTER the sub, sitting `N` bytes above the
    // post-prologue RSP. Spec rule: the "frame base" used by SAVE_NONVOL
    // and resolved by SET_FPREG is `RBP - FrameOffset*16` = post-prologue
    // RSP. With that base, SAVE_NONVOL offsets to slots `[rbp-K]` resolve
    // to positive offsets `(N - K)/8` from the frame base.
    if (canEncodeFp) {
        // RBP model with stackSize 16-aligned and ≤ 240 : SET_FPREG records
        // that `lea rbp, [rsp+stackSize]` established RBP as the frame
        // pointer. SAVE_XMM/NONVOL offsets resolve against framebase =
        // RBP - FrameOffset*16 = post-prologue RSP.
        const size_t frameOffsetUnits = stackSize / 16;
        hdr->frameRegAndOffset = static_cast<uint8_t>((frameOffsetUnits << 4) | REG_RBP);
    } else {
        // Frameless OR an RBP-model function whose stackSize doesn't fit
        // the 4-bit FrameOffset encoding (>240 or not 16-aligned). Set
        // FrameRegister=0 ; the OS unwinds via RSP from the ALLOC code
        // alone. SAVE_XMM/NONVOL offsets in this mode resolve against
        // post-prologue RSP, which is the same memory location as
        // (RBP - stackSize) for the RBP model -- the (stackSize+rbpOffset)/8
        // formula below produces the right encoded offset either way.
        hdr->frameRegAndOffset = 0;
    }

    auto* codes = reinterpret_cast<UnwindCode*>(unwindArea + sizeof(UnwindInfoHeader));
    std::memset(codes, 0, paddedCodes * sizeof(UnwindCode));

    // Codes must be sorted by descending CodeOffset. Order corresponds
    // to reverse prologue order (last op first):
    //   xmm saves (last save first)  ->  gpr saves (last save first)
    //   ->  SET_FPREG (lea)  ->  ALLOC (sub)  ->  PUSH_NONVOL RBP (push)
    //
    // Per the spec: "If the Frame Register field in the UNWIND_INFO is
    // nonzero, this offset is from where RSP was located when the FP
    // register was established. It equals the FP register minus the FP
    // register offset (16 * the scaled frame register offset)."
    //
    // For Phorm: frame_base = RBP - stackSize = post-prologue RSP. The
    // save `mov [rbp + rbpOffset], reg` writes to RBP + rbpOffset =
    // frame_base + (stackSize + rbpOffset). Encoded scaled offset =
    // (stackSize + rbpOffset) / 8 for SAVE_NONVOL (GPR MOV_MR); the
    // SAVE_XMM128 operand below is the same offset / 16 (a MOVAPS of all
    // 128 bits).
    size_t i = 0;
    for (size_t j = numXmmSaves; j > 0; --j) {
        const auto& s = xmmSaves[j - 1];
        codes[i++] = { xmmSaveEndOffsets[j - 1],
                       static_cast<uint8_t>((static_cast<uint8_t>(s.reg) << 4) | UWOP_SAVE_XMM128) };
        auto* slotImm = reinterpret_cast<uint16_t*>(&codes[i++]);
        int32_t frameBaseOffset = static_cast<int32_t>(stackSize) + s.rbpOffset;
        // 16, not 8: UWOP_SAVE_XMM128's operand is offset/16, so the slot must
        // be 16-byte aligned. ssa_pipeline aligns the XMM CSR region to satisfy
        // this; a failure here means that alignment and this encoding have
        // drifted apart, and dropping the unwind info is far better than
        // emitting an offset that is silently a factor of two wrong.
        if (frameBaseOffset < 0 || (frameBaseOffset % 16) != 0) {
            unwindTrace("BUG: xmm save offset not 16-aligned name=%s reg=%d rbpOff=%d stack=%zu off=%d",
                        nameStr, (int)s.reg, s.rbpOffset, stackSize, frameBaseOffset);
            noteJitFunctionUnwindFiltered(name, "xmm save offset not 16-aligned");
            return false;
        }
        *slotImm = static_cast<uint16_t>(frameBaseOffset / 16);
    }

    // Legacy GPR slot saves: they end between the LEA and the first XMM save,
    // so they follow the XMM codes in descending-offset order.
    for (size_t j = numGprSlotSaves; j > 0; --j) {
        const auto& s = gprSlotSaves[j - 1];
        codes[i++] = { gprSlotEndOffsets[j - 1],
                       static_cast<uint8_t>((static_cast<uint8_t>(s.reg) << 4) | UWOP_SAVE_NONVOL) };
        auto* slotImm = reinterpret_cast<uint16_t*>(&codes[i++]);
        const int32_t frameBaseOffset = static_cast<int32_t>(stackSize) + s.rbpOffset;
        if (frameBaseOffset < 0 || (frameBaseOffset % 8) != 0) {
            unwindTrace("BUG: gpr slot save offset not 8-aligned name=%s reg=%d rbpOff=%d stack=%zu off=%d",
                        nameStr, (int)s.reg, s.rbpOffset, stackSize, frameBaseOffset);
            noteJitFunctionUnwindFiltered(name, "gpr slot save offset not 8-aligned");
            return false;
        }
        *slotImm = static_cast<uint16_t>(frameBaseOffset / 8);
    }

    if (hasAlloc) {
        // SET_FPREG records that the LEA established RBP. Skip it both
        // for frameless (no LEA in the prologue) AND for RBP-model
        // functions whose stackSize doesn't fit FrameOffset's encoding ;
        // the prologue still does the LEA but the OS unwinds via the
        // ALLOC code alone (FrameRegister=0 in the header above).
        if (canEncodeFp) codes[i++] = { leaRbpEnd, UWOP_SET_FPREG };
        if (allocLarge32) {
            // OpInfo 1: the size unscaled, low half in the first slot.
            codes[i++] = { subRspEnd, static_cast<uint8_t>((1u << 4) | UWOP_ALLOC_LARGE) };
            const uint32_t size32 = static_cast<uint32_t>(allocSize);
            *reinterpret_cast<uint16_t*>(&codes[i++]) = static_cast<uint16_t>(size32 & 0xFFFFu);
            *reinterpret_cast<uint16_t*>(&codes[i++]) = static_cast<uint16_t>(size32 >> 16);
        } else {
            codes[i++] = { subRspEnd, UWOP_ALLOC_LARGE };
            auto* sizeSlot = reinterpret_cast<uint16_t*>(&codes[i++]);
            *sizeSlot = static_cast<uint16_t>(allocSize / 8);
        }
    }

    // GPR callee-saves are PUSHed between `push rbp` and `sub rsp`: encode
    // UWOP_PUSH_NONVOL (ONE slot, no payload) in reverse push order so the
    // CodeOffsets stay descending (each push end sits between subRspEnd and
    // pushRbpEnd). With the frame pointer the unwinder restores RSP from RBP
    // (SET_FPREG), undoes the ALLOC, then pops each CSR off the reconstructed
    // stack — so the per-call `sub rsp,32` in the body is irrelevant.
    for (size_t j = numGprSaves; j > 0; --j) {
        const auto& s = gprSaves[j - 1];
        codes[i++] = { gprPushEndOffsets[j - 1],
                       static_cast<uint8_t>((static_cast<uint8_t>(s.reg) << 4) | UWOP_PUSH_NONVOL) };
    }

    // The `push rbp` exists only in the RBP model — frameless leaves RBP as
    // an ordinary allocatable GPR (if it IS used as a CSR there, it already
    // rode the gprSaves push loop above with its real register number).
    if (!frameless) {
        codes[i++] = { pushRbpEnd,
                       static_cast<uint8_t>((REG_RBP << 4) | UWOP_PUSH_NONVOL) };
    }
    return true;
}

// Prologue / unwind-metadata consistency verification.
//
// The unwind codes we just built describe the prologue layout we
// EXPECT the emitter to have produced. Decode the actual bytes at
// codeStart and compare them, byte-for-byte, against the encoding
// implied by each unwind code. If the emitter chose a different
// encoding (alternate REX prefix, different `sub rsp` size, missing
// a save, etc.) the unwind table is silently wrong and the OS will
// walk garbage on every throw through this frame.
//
// This catches the bug class where the codegen / unwind paths drift
// independently -- something prephorm doesn't cover (it
// verifies single-instruction encodings, not prologue-level layout
// consistency).
//
// Reports "[unwind-verify]" lines on stderr per mismatch and refuses
// registration so the caller bails to a trampoline rather than
// poisoning the OS function table.
bool Win64UnwindBuild::verifyPrologue() {
    {
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(codeStart);
        bool mismatch = false;
        // For each GPR push : compare the byte(s) at [pushEnd-pushRegSize,
        // pushEnd) against the expected `push <reg>` encoding.
        //   low GPR (RAX..RDI) : 0x50 + (reg & 7)
        //   high GPR (R8..R15) : 0x41 ; 0x50 + (reg & 7)
        for (size_t s = 0; s < numGprSaves; ++s) {
            int8_t reg = gprSaves[s].reg;
            uint8_t expSize = pushRegSize(reg);
            uint8_t pushEnd = gprPushEndOffsets[s];
            if (pushEnd > codeSize) {
                std::fprintf(stderr,
                    "[unwind-verify] %s : push #%zu of reg %d ends at %u past codeSize %zu\n",
                    nameStr, s, (int)reg, (unsigned)pushEnd, codeSize);
                mismatch = true;
                continue;
            }
            uint8_t low3 = static_cast<uint8_t>(reg) & 0x07;
            uint8_t expOpcode = 0x50 | low3;
            if (expSize == 2) {
                uint8_t a = bytes[pushEnd - 2];
                uint8_t b = bytes[pushEnd - 1];
                if (a != 0x41 || b != expOpcode) {
                    std::fprintf(stderr,
                        "[unwind-verify] %s : push reg=%d at offset %u expected REX.B+%02X got %02X %02X\n",
                        nameStr, (int)reg, (unsigned)(pushEnd - 2),
                        expOpcode, a, b);
                    mismatch = true;
                }
            } else {
                uint8_t a = bytes[pushEnd - 1];
                if (a != expOpcode) {
                    std::fprintf(stderr,
                        "[unwind-verify] %s : push reg=%d at offset %u expected %02X got %02X\n",
                        nameStr, (int)reg, (unsigned)(pushEnd - 1),
                        expOpcode, a);
                    mismatch = true;
                }
            }
        }
        // Verify push rbp (only in the RBP model). 0x55.
        if (!frameless && pushRbpEnd >= 1 && pushRbpEnd <= codeSize) {
            if (bytes[pushRbpEnd - 1] != 0x55) {
                std::fprintf(stderr,
                    "[unwind-verify] %s : push rbp at offset 0 expected 55 got %02X\n",
                    nameStr, bytes[pushRbpEnd - 1]);
                mismatch = true;
            }
        }
        // Verify sub rsp, N if there's an alloc.
        // Encodings : imm8 = 48 83 EC <imm8> ; imm32 = 48 81 EC <imm32>.
        if (hasAlloc && subRspEnd <= codeSize) {
            size_t subStart = lastPushEnd + stackProbeSize(allocSize);
            uint8_t expSubSize = subRspSize(allocSize);
            if (subRspEnd - subStart != expSubSize) {
                std::fprintf(stderr,
                    "[unwind-verify] %s : sub rsp width mismatch (expected %u, got %zu)\n",
                    nameStr, (unsigned)expSubSize, subRspEnd - subStart);
                mismatch = true;
            } else if (expSubSize == 4) {
                if (bytes[subStart] != 0x48 || bytes[subStart + 1] != 0x83
                    || bytes[subStart + 2] != 0xEC
                    || bytes[subStart + 3] != (uint8_t)allocSize) {
                    std::fprintf(stderr,
                        "[unwind-verify] %s : sub rsp,%zu imm8 form mismatch: %02X %02X %02X %02X\n",
                        nameStr, allocSize,
                        bytes[subStart], bytes[subStart + 1],
                        bytes[subStart + 2], bytes[subStart + 3]);
                    mismatch = true;
                }
            } else if (expSubSize == 7) {
                uint32_t imm = static_cast<uint32_t>(allocSize);
                if (bytes[subStart] != 0x48 || bytes[subStart + 1] != 0x81
                    || bytes[subStart + 2] != 0xEC
                    || bytes[subStart + 3] != (uint8_t)(imm & 0xFF)
                    || bytes[subStart + 4] != (uint8_t)((imm >> 8) & 0xFF)
                    || bytes[subStart + 5] != (uint8_t)((imm >> 16) & 0xFF)
                    || bytes[subStart + 6] != (uint8_t)((imm >> 24) & 0xFF)) {
                    std::fprintf(stderr,
                        "[unwind-verify] %s : sub rsp,%zu imm32 form mismatch\n",
                        nameStr, allocSize);
                    mismatch = true;
                }
            }
        }
        // Verify lea rbp, [rsp + N] for RBP model with alloc. Encodings :
        //   disp8  : 48 8D 6C 24 <disp8>           (5 bytes)
        //   disp32 : 48 8D AC 24 <disp32>          (8 bytes)
        if (hasAlloc && !frameless && leaRbpEnd <= codeSize) {
            size_t leaStart = subRspEnd;
            uint8_t expLeaSize = leaRbpRspSize(stackSize);
            if (leaRbpEnd - leaStart != expLeaSize) {
                std::fprintf(stderr,
                    "[unwind-verify] %s : lea rbp width mismatch (expected %u, got %zu)\n",
                    nameStr, (unsigned)expLeaSize, leaRbpEnd - leaStart);
                mismatch = true;
            } else if (expLeaSize == 5) {
                if (bytes[leaStart] != 0x48 || bytes[leaStart + 1] != 0x8D
                    || bytes[leaStart + 2] != 0x6C
                    || bytes[leaStart + 3] != 0x24
                    || bytes[leaStart + 4] != (uint8_t)stackSize) {
                    std::fprintf(stderr,
                        "[unwind-verify] %s : lea rbp,[rsp+%zu] disp8 mismatch: %02X %02X %02X %02X %02X\n",
                        nameStr, stackSize,
                        bytes[leaStart], bytes[leaStart + 1],
                        bytes[leaStart + 2], bytes[leaStart + 3],
                        bytes[leaStart + 4]);
                    mismatch = true;
                }
            } else if (expLeaSize == 8) {
                uint32_t imm = static_cast<uint32_t>(stackSize);
                if (bytes[leaStart] != 0x48 || bytes[leaStart + 1] != 0x8D
                    || bytes[leaStart + 2] != 0xAC
                    || bytes[leaStart + 3] != 0x24
                    || bytes[leaStart + 4] != (uint8_t)(imm & 0xFF)
                    || bytes[leaStart + 5] != (uint8_t)((imm >> 8) & 0xFF)
                    || bytes[leaStart + 6] != (uint8_t)((imm >> 16) & 0xFF)
                    || bytes[leaStart + 7] != (uint8_t)((imm >> 24) & 0xFF)) {
                    std::fprintf(stderr,
                        "[unwind-verify] %s : lea rbp,[rsp+%zu] disp32 mismatch\n",
                        nameStr, stackSize);
                    mismatch = true;
                }
            }
        }
        // Verify each legacy GPR slot save is `mov [rbp+disp], reg`: REX.W
        // (+R for r8-r15) then 89.
        {
            size_t saveStart = leaRbpEnd;
            for (size_t s = 0; s < numGprSlotSaves; ++s) {
                const uint8_t saveEnd = gprSlotEndOffsets[s];
                if (saveEnd > codeSize) {
                    std::fprintf(stderr,
                        "[unwind-verify] %s : gpr slot save #%zu ends at %u past codeSize %zu\n",
                        nameStr, s, (unsigned)saveEnd, codeSize);
                    mismatch = true;
                    break;
                }
                const uint8_t expRex = gprSlotSaves[s].reg >= 8 ? 0x4C : 0x48;
                if (bytes[saveStart] != expRex || bytes[saveStart + 1] != 0x89) {
                    std::fprintf(stderr,
                        "[unwind-verify] %s : reg %d slot save at offset %zu expected %02X 89 got %02X %02X\n",
                        nameStr, (int)gprSlotSaves[s].reg, saveStart, expRex,
                        bytes[saveStart], bytes[saveStart + 1]);
                    mismatch = true;
                }
                saveStart = saveEnd;
            }
        }
        // Verify each XMM save is a MOVAPS store where its size was predicted:
        // [44 for xmm8-15] 0F 29. The save offsets above are summed from those
        // predictions, so one wrong encoding shifts every code after it.
        {
            size_t saveStart = afterGprSlots;
            for (size_t s = 0; s < numXmmSaves; ++s) {
                const uint8_t saveEnd = xmmSaveEndOffsets[s];
                if (saveEnd > codeSize) {
                    std::fprintf(stderr,
                        "[unwind-verify] %s : xmm save #%zu ends at %u past codeSize %zu\n",
                        nameStr, s, (unsigned)saveEnd, codeSize);
                    mismatch = true;
                    break;
                }
                const bool rex = xmmSaves[s].reg >= 8;
                const size_t op = saveStart + (rex ? 1 : 0);
                if ((rex && bytes[saveStart] != 0x44)
                    || bytes[op] != 0x0F || bytes[op + 1] != 0x29) {
                    std::fprintf(stderr,
                        "[unwind-verify] %s : xmm%d save at offset %zu expected %s0F 29 got %02X %02X %02X\n",
                        nameStr, (int)xmmSaves[s].reg, saveStart, rex ? "44 " : "",
                        bytes[saveStart], bytes[saveStart + 1], bytes[saveStart + 2]);
                    mismatch = true;
                }
                saveStart = saveEnd;
            }
        }
        if (mismatch) {
            noteJitFunctionUnwindFiltered(name,
                "prologue / unwind metadata mismatch (see [unwind-verify] above)");
            return false;
        }
    }
    return true;
}

bool buildWin64UnwindInfo(const uint8_t* codeStart, size_t codeSize, const JitFrameDesc& frame,
                          const char* name, std::vector<uint8_t>& unwindInfo) {
    Win64UnwindBuild b{codeStart, codeSize, frame, name, unwindInfo};
    if (!b.prepare() || !b.writeCodes() || !b.verifyPrologue()) return false;
    unwindTrace("built name=%s prol=%zu codes=%zu gpr=%zu xmm=%zu",
                b.nameStr, b.prologueSize, b.totalCodes, b.numGprSaves, b.numXmmSaves);
    return true;
}

bool registerJitFunctionUnwind(void* codeStart, size_t codeSize,
                                const JitFrameDesc& frame,
                                const char* name, void* regionBase) {
    const char* nameStr = name ? name : "?";
    if (!codeStart || codeSize == 0) {
        noteJitFunctionUnwindFiltered(name, "null/zero");
        return false;
    }
    std::vector<uint8_t> unwindInfo;
    if (!buildWin64UnwindInfo(static_cast<const uint8_t*>(codeStart), codeSize, frame, name,
                              unwindInfo))
        return false;
    // The info lands 4-aligned after the code (see below), so the pad counts too.
    // JIT_UNWIND_TRAILING_BYTES is the builder's worst case, so this firing is a
    // bug in that bound, not a large frame.
    const size_t alignPad = ((codeSize + 3u) & ~size_t(3)) - codeSize;
    if (alignPad + unwindInfo.size() > JIT_UNWIND_TRAILING_BYTES) {
        noteJitFunctionUnwindFiltered(name, "trailing area too small");
        return false;
    }

    // UNWIND_INFO must be 4-byte aligned: the kernel masks the low 2 bits
    // of UnwindData when dereferencing (treats them as flags). If we leave
    // unwindArea at codeStart+codeSize and codeSize isn't %4 == 0, the
    // OS will read RUNTIME_FUNCTION/UNWIND_INFO from the WRONG address —
    // typically 1-3 bytes earlier, where it ends up reading the tail of
    // the function's machine code as metadata. Concretely confirmed by
    // RtlLookupFunctionEntry returning `codeStart + (codeSize & ~3)` and
    // RtlVirtualUnwind then segfaulting on the misinterpreted data.
    const size_t unwindOffset = (codeSize + 3u) & ~size_t(3);
    std::memcpy(static_cast<uint8_t*>(codeStart) + unwindOffset, unwindInfo.data(),
                unwindInfo.size());

    // RVAs are relative to `regionBase` (the shared code arena) when batching, so
    // one RtlAddFunctionTable covers every arena function ; else relative to
    // codeStart (per-function fallback / standalone pages). The inline UNWIND_INFO
    // lives at codeStart + unwindOffset, so its RVA shifts by the same rvaOff.
    const uintptr_t regBase = regionBase
        ? reinterpret_cast<uintptr_t>(regionBase)
        : reinterpret_cast<uintptr_t>(codeStart);
    const DWORD rvaOff = static_cast<DWORD>(
        reinterpret_cast<uintptr_t>(codeStart) - regBase);
    const uintptr_t baseRva = regBase;

    auto entry = std::make_unique<UnwindRegistration>();
    entry->codeStart = codeStart;
    if (name) entry->name = name;
    entry->runtimeFunction.BeginAddress = rvaOff;
    entry->runtimeFunction.EndAddress   = rvaOff + static_cast<DWORD>(codeSize);
    entry->runtimeFunction.UnwindData   = rvaOff + static_cast<DWORD>(unwindOffset);

    if (regionBase) {
        // Batched path : stash the base-relative RUNTIME_FUNCTION ; the single
        // RtlAddFunctionTable happens in installJitUnwindBatch after the emit
        // join. The inline UNWIND_INFO already persists in the code page. The
        // append is ns-cheap, so g_unwindMu is uncontended here (a per-function
        // RtlAddFunctionTable would serialize on the OS).
        unwindTrace("collect name=%s code=%p size=%zu", nameStr, codeStart, codeSize);
        std::lock_guard<std::mutex> lock(g_unwindMu);
        ++g_registeredCount;
        g_batchPending.push_back(entry->runtimeFunction);
        return true;
    }

    BOOL ok = RtlAddFunctionTable(&entry->runtimeFunction, 1, baseRva);
    if (!ok) {
        noteJitFunctionUnwindFiltered(name, "RtlAddFunctionTable failed");
        return false;
    }
    unwindTrace("ok name=%s code=%p size=%zu", nameStr, codeStart, codeSize);

    {
        std::lock_guard<std::mutex> lock(g_unwindMu);
        ++g_registeredCount;
        g_entries.push_back(std::move(entry));
    }
    return true;
}

// Install every RUNTIME_FUNCTION collected via the batched (regionBase) path in a
// single RtlAddFunctionTable, called once after the parallel emit join. Turns N
// serialized OS calls into 1, and the sorted table is the same shape AOT emits as
// .pdata.
void installJitUnwindBatch(void* regionBase) {
    std::lock_guard<std::mutex> lock(g_unwindMu);
    if (g_batchPending.empty()) return;
    // RtlAddFunctionTable requires the table sorted ascending by BeginAddress
    // (the unwinder binary-searches it). Parallel emit collected out of order.
    std::sort(g_batchPending.begin(), g_batchPending.end(),
              [](const RUNTIME_FUNCTION& a, const RUNTIME_FUNCTION& b) {
                  return a.BeginAddress < b.BeginAddress;
              });
    // Move into a persistent array : RtlAddFunctionTable stores the pointer.
    auto table = std::make_unique<std::vector<RUNTIME_FUNCTION>>(std::move(g_batchPending));
    g_batchPending.clear();
    BOOL ok = RtlAddFunctionTable(table->data(),
                                  static_cast<DWORD>(table->size()),
                                  reinterpret_cast<DWORD64>(regionBase));
    if (!ok) {
        noteJitFunctionUnwindFiltered("batch", "RtlAddFunctionTable (batch) failed");
        return;
    }
    unwindTrace("batch install %zu funcs base=%p", table->size(), regionBase);
    g_batchTables.push_back(std::move(table));
}

void unregisterAllJitFunctionUnwind() {
    std::lock_guard<std::mutex> lock(g_unwindMu);
    unwindTrace("unregisterAll registered=%zu filtered=%zu dropping=%zu",
                g_registeredCount, g_filteredCount, g_entries.size());
    for (auto& entry : g_entries) {
        unwindTrace("  unregister code=%p name=%s",
                    entry->codeStart, entry->name.c_str());
        RtlDeleteFunctionTable(&entry->runtimeFunction);
    }
    g_entries.clear();
    // Batched arrays : one RtlDeleteFunctionTable per installed table (each was
    // registered by its data() pointer in installJitUnwindBatch).
    for (auto& table : g_batchTables) {
        RtlDeleteFunctionTable(table->data());
    }
    g_batchTables.clear();
    g_batchPending.clear();
    g_registeredCount = 0;
    g_filteredCount = 0;
    g_filterReasons.clear();
}

// =============================================================================
// Vectored exception trace (PHORM_UNWIND_TRACE only)
// =============================================================================
//
// Logs every exception (C++ throw, access violation, etc.) the moment the
// kernel raises it — BEFORE Catch2's signal handler or any C++ catch
// runs. Lets us see whether the throw from a runtime helper actually
// reaches the unwinder, what address it's at, and which JIT range (if
// any) covers it.

LONG WINAPI jitUnwindVectoredHandler(EXCEPTION_POINTERS* info) {
    if (!info || !info->ExceptionRecord) return EXCEPTION_CONTINUE_SEARCH;
    // Trace-only, passive observer (always CONTINUE_SEARCH). Self-gate on the flag
    // at exception time -- always post-init, so this reads the real value. Lets the
    // installer register us unconditionally; when the trace is off this is a cheap
    // passthrough (no mutex, no range walk).
    if (!g_unwindTraceCategory.enabled()) return EXCEPTION_CONTINUE_SEARCH;
    auto code = info->ExceptionRecord->ExceptionCode;
    auto addr = info->ExceptionRecord->ExceptionAddress;
    auto rip  = info->ContextRecord ? (void*)info->ContextRecord->Rip : nullptr;
    auto rsp  = info->ContextRecord ? (void*)info->ContextRecord->Rsp : nullptr;
    auto rbp  = info->ContextRecord ? (void*)info->ContextRecord->Rbp : nullptr;

    // Walk our registered ranges to see if the address (or RIP) lands
    // in JIT code we know about.
    const char* range = "(not in JIT)";
    {
        std::lock_guard<std::mutex> lock(g_unwindMu);
        for (auto& e : g_entries) {
            auto a = reinterpret_cast<uintptr_t>(e->codeStart);
            auto b = a + e->runtimeFunction.EndAddress;
            auto x = reinterpret_cast<uintptr_t>(addr);
            if (x >= a && x < b) {
                range = e->name.c_str();
                break;
            }
        }
    }
    char moduleName[MAX_PATH] = "?";
    HMODULE hMod = nullptr;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCSTR>(addr), &hMod) && hMod) {
        char fullPath[MAX_PATH];
        if (GetModuleFileNameA(hMod, fullPath, MAX_PATH)) {
            // Just keep the basename
            const char* slash = std::strrchr(fullPath, '\\');
            std::strncpy(moduleName, slash ? slash + 1 : fullPath, sizeof(moduleName) - 1);
            moduleName[sizeof(moduleName) - 1] = 0;
        }
    }

    unwindTrace("EXC code=%08lx addr=%p (%s) rip=%p rsp=%p rbp=%p in=%s",
                (unsigned long)code, addr, moduleName, rip, rsp, rbp, range);
    return EXCEPTION_CONTINUE_SEARCH;
}

struct VectoredHandlerInstaller {
    PVOID handle = nullptr;
    // Install UNCONDITIONALLY. The handler self-gates on the trace flag at
    // exception time (resolved post-init); gating the *install* here would read
    // the flag at static-init -- too early -- and silently skip the handler even
    // when PHORM_UNWIND_TRACE is set. The handler is a cheap passthrough when off.
    VectoredHandlerInstaller() {
        handle = AddVectoredExceptionHandler(1, jitUnwindVectoredHandler);
    }
    ~VectoredHandlerInstaller() {
        if (handle) RemoveVectoredExceptionHandler(handle);
    }
};
static VectoredHandlerInstaller g_vehInstaller;

#endif  // _WIN32

#ifndef _WIN32
// ============================================================================
// Linux / SysV DWARF `.eh_frame` unwind emitter
// ============================================================================
//
// One CIE + one FDE per JIT function, into a heap blob registered via libgcc's
// __register_frame, so the SysV unwinder (_Unwind_RaiseException) and the crash
// handler's backtrace() can traverse JIT frames -- for BOTH the framed (RBP) and
// frameless (RSP) prologue shapes. Mirrors the Windows RUNTIME_FUNCTION path over
// the SAME shared prologue walk (jit_unwind.h + the shared size helpers above).
// Body RSP is stable (Phorm pre-reserves outgoing-arg space), so the CFA rule is
// constant after the prologue -- no per-call CFI. FDE pointers use DW_EH_PE_absptr
// (8-byte absolute) so the heap blob has no distance constraint to the code.

#include <cstring>
#include <cstdlib>
#include <mutex>
#include <vector>

extern "C" void __register_frame(const void*);
extern "C" void __deregister_frame(const void*);

// SysV AMD64 DWARF register numbers, indexed by Phorm's x64 HARDWARE register id
// (RAX=0, RCX=1, RDX=2, ... which the SysV DWARF numbering REORDERS). RA col = 16;
// XMM_n = 17 + n.
inline int dwarfGprNum(int8_t hwReg) {
    static const int kMap[16] = { 0, 2, 1, 3, 7, 6, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15 };
    return (hwReg >= 0 && hwReg < 16) ? kMap[hwReg] : hwReg;
}
constexpr int DW_RA_REG = 16;

constexpr uint8_t DW_CFA_advance_loc    = 0x40;  // | delta   (delta < 64)
constexpr uint8_t DW_CFA_offset         = 0x80;  // | reg     ; + ULEB factored offset
constexpr uint8_t DW_CFA_offset_ext     = 0x05;  // ULEB reg, ULEB factored offset
constexpr uint8_t DW_CFA_nop            = 0x00;
constexpr uint8_t DW_CFA_advance_loc1   = 0x02;  // + u8 delta
constexpr uint8_t DW_CFA_advance_loc2   = 0x03;  // + u16 delta
constexpr uint8_t DW_CFA_def_cfa        = 0x0c;  // + ULEB reg, ULEB offset
constexpr uint8_t DW_CFA_def_cfa_offset = 0x0e;  // + ULEB offset

void appendULEB(std::vector<uint8_t>& b, uint64_t v) {
    do { uint8_t byte = v & 0x7f; v >>= 7; if (v) byte |= 0x80; b.push_back(byte); } while (v);
}
void appendSLEB(std::vector<uint8_t>& b, int64_t v) {
    for (bool more = true; more; ) {
        uint8_t byte = v & 0x7f; v >>= 7;
        if ((v == 0 && !(byte & 0x40)) || (v == -1 && (byte & 0x40))) more = false;
        else byte |= 0x80;
        b.push_back(byte);
    }
}
void appendU32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) { b.push_back(v & 0xff); v >>= 8; }
}
void appendU64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) { b.push_back(v & 0xff); v >>= 8; }
}
void emitAdvance(std::vector<uint8_t>& cfi, uint32_t& cur, uint32_t to) {
    uint32_t d = to - cur; cur = to;
    if (d == 0) return;
    if (d < 64) cfi.push_back(DW_CFA_advance_loc | static_cast<uint8_t>(d));
    else if (d < 256) { cfi.push_back(DW_CFA_advance_loc1); cfi.push_back(static_cast<uint8_t>(d)); }
    else { cfi.push_back(DW_CFA_advance_loc2); cfi.push_back(d & 0xff); cfi.push_back((d >> 8) & 0xff); }
}
// `DW_CFA_offset reg, saveBytes/8` -- reg saved at CFA - saveBytes.
void emitCfaOffset(std::vector<uint8_t>& cfi, int dwReg, uint64_t saveBytes) {
    if (dwReg < 64) cfi.push_back(DW_CFA_offset | static_cast<uint8_t>(dwReg));
    else { cfi.push_back(DW_CFA_offset_ext); appendULEB(cfi, static_cast<uint64_t>(dwReg)); }
    appendULEB(cfi, saveBytes / 8);  // factored by |data_align| = 8
}

std::mutex g_ehMu;
std::vector<uint8_t*> g_ehBlobs;  // registered blobs; __deregister_frame'd + freed on reset

bool buildSysvEhFrame(uint64_t pcBegin, size_t codeSize, const JitFrameDesc& frame,
                      std::vector<uint8_t>& out, size_t* pcBeginAt) {
    const size_t stackSize = frame.stackSize;
    if (codeSize == 0 || (stackSize % 8) != 0) return false;

    // --- prologue geometry (the reconstruction the Windows path describes too) ---
    const PrologueGeometry geo = prologueGeometry(frame);
    const size_t   allocSize  = geo.allocSize;
    const bool     hasAlloc   = geo.hasAlloc;
    const uint32_t pushRbpEnd = geo.pushRbpEnd;
    const uint32_t subRspEnd  = geo.subRspEnd;
    const uint32_t leaRbpEnd  = geo.leaRbpEnd;
    const std::vector<uint32_t>& gprEnd     = geo.gprPushEnd;
    const std::vector<uint32_t>& gprSlotEnd = geo.gprSlotEnd;
    const std::vector<uint32_t>& xmmEnd     = geo.xmmEnd;

    const uint64_t sumGprPushes = static_cast<uint64_t>(frame.numGprSaves) * 8;

    // --- CFI program (advance to each prologue boundary, then the rule change) ---
    std::vector<uint8_t> cfi;
    uint32_t curOff = 0;
    uint64_t cfaOff = 8;  // at entry: CFA = rsp + 8 (the return address)

    // At `at`, the CFA moves `grow` bytes further from rsp.
    auto growCfa = [&](uint32_t at, uint64_t grow) {
        emitAdvance(cfi, curOff, at);
        cfaOff += grow;
        cfi.push_back(DW_CFA_def_cfa_offset); appendULEB(cfi, cfaOff);
    };
    // Each pushed callee-saved GPR: the CFA grows 8 and the register sits at its top.
    auto pushedGprs = [&]() {
        for (size_t i = 0; i < frame.numGprSaves; ++i) {
            growCfa(gprEnd[i], 8);
            emitCfaOffset(cfi, dwarfGprNum(frame.gprSaves[i].reg), cfaOff);
        }
    };
    // The slot saves @ [base + off]: CFA - (frameBase - off), where frameBase is the CFA's
    // distance above the offsets' base register. Legacy GPR slot-saves take a GPR DWARF reg
    // number, XMM saves 17 + n.
    auto slotSaves = [&](int64_t frameBase) {
        for (size_t i = 0; i < frame.numGprSlotSaves; ++i) {
            emitAdvance(cfi, curOff, gprSlotEnd[i]);
            emitCfaOffset(cfi, dwarfGprNum(frame.gprSlotSaves[i].reg),
                          static_cast<uint64_t>(frameBase - frame.gprSlotSaves[i].rbpOffset));
        }
        for (size_t i = 0; i < frame.numXmmSaves; ++i) {
            emitAdvance(cfi, curOff, xmmEnd[i]);
            emitCfaOffset(cfi, 17 + frame.xmmSaves[i].reg,
                          static_cast<uint64_t>(frameBase - frame.xmmSaves[i].rbpOffset));
        }
    };

    if (!frame.frameless) {
        growCfa(pushRbpEnd, 8);  // -> 16
        emitCfaOffset(cfi, dwarfGprNum(x64::RBP), cfaOff);       // rbp @ CFA-16
        pushedGprs();
        if (hasAlloc) {
            growCfa(subRspEnd, allocSize);
            // lea rbp,[rsp+N] : CFA becomes rbp-relative (stable across the body).
            emitAdvance(cfi, curOff, leaRbpEnd);
            cfi.push_back(DW_CFA_def_cfa);
            appendULEB(cfi, static_cast<uint64_t>(dwarfGprNum(x64::RBP)));
            appendULEB(cfi, 16 + sumGprPushes);
        }
        // Saves @ [rbp + off] (off < 0) = CFA - ((16+sumGprPushes) - off).
        slotSaves(static_cast<int64_t>(16 + sumGprPushes));
    } else {
        pushedGprs();
        if (hasAlloc) growCfa(subRspEnd, allocSize);  // CFA stays rsp-relative (constant through the body)
        // Saves @ [rsp + (stackSize+off)] = CFA - (cfaOff - stackSize - off). Legacy GPR
        // slot-saves are framed-model only in practice (numGprSlotSaves is 0 here).
        slotSaves(static_cast<int64_t>(cfaOff) - static_cast<int64_t>(stackSize));
    }

    // --- CIE content (everything after the CIE length field) ---
    std::vector<uint8_t> cie;
    appendU32(cie, 0);                     // CIE id
    cie.push_back(1);                      // version
    cie.push_back('z'); cie.push_back('R'); cie.push_back(0);   // augmentation "zR"
    appendULEB(cie, 1);                    // code alignment factor
    appendSLEB(cie, -8);                   // data alignment factor
    appendULEB(cie, DW_RA_REG);            // return address register
    appendULEB(cie, 1);                    // augmentation data length
    cie.push_back(0x00);                   // FDE encoding = DW_EH_PE_absptr
    cie.push_back(DW_CFA_def_cfa);
    appendULEB(cie, static_cast<uint64_t>(dwarfGprNum(x64::RSP)));
    appendULEB(cie, 8);                    // CFA = rsp + 8
    emitCfaOffset(cie, DW_RA_REG, 8);      // RA @ CFA-8
    while ((4 + cie.size()) % 8 != 0) cie.push_back(DW_CFA_nop);

    // --- FDE content (everything after the FDE length field) ---
    const uint32_t cieTotal = 4 + static_cast<uint32_t>(cie.size());
    std::vector<uint8_t> fde;
    appendU32(fde, cieTotal + 4);          // CIE pointer (offset of this field back to CIE start=0)
    const size_t pcBeginInFde = fde.size();
    appendU64(fde, pcBegin);                                 // PC begin  (absptr)
    appendU64(fde, static_cast<uint64_t>(codeSize));         // PC range  (absptr-sized)
    appendULEB(fde, 0);                    // augmentation data length (no LSDA)
    fde.insert(fde.end(), cfi.begin(), cfi.end());
    while ((4 + fde.size()) % 8 != 0) fde.push_back(DW_CFA_nop);

    // --- [CIE][FDE], each behind its length ---
    const size_t base = out.size();
    appendU32(out, static_cast<uint32_t>(cie.size()));
    out.insert(out.end(), cie.begin(), cie.end());
    appendU32(out, static_cast<uint32_t>(fde.size()));
    *pcBeginAt = out.size() - base + pcBeginInFde;
    out.insert(out.end(), fde.begin(), fde.end());
    return true;
}

bool registerJitFunctionUnwind(void* codeStart, size_t codeSize,
                               const JitFrameDesc& frame,
                               const char* /*name*/, void* /*regionBase*/) {
    if (!codeStart) return false;
    std::vector<uint8_t> frames;
    size_t pcBeginAt = 0;
    if (!buildSysvEhFrame(reinterpret_cast<uint64_t>(codeStart), codeSize, frame, frames, &pcBeginAt))
        return false;
    appendU32(frames, 0);  // zero-length terminator

    uint8_t* blob = static_cast<uint8_t*>(std::malloc(frames.size()));
    if (!blob) return false;
    std::memcpy(blob, frames.data(), frames.size());
    __register_frame(blob);
    { std::lock_guard<std::mutex> lk(g_ehMu); g_ehBlobs.push_back(blob); }
    return true;
}

void registerImageEhFrames(const void* frames) {
    __register_frame(frames);
}

void deregisterImageEhFrames(const void* frames) {
    __deregister_frame(frames);
}

void unregisterAllJitFunctionUnwind() {
    std::vector<uint8_t*> blobs;
    { std::lock_guard<std::mutex> lk(g_ehMu); blobs.swap(g_ehBlobs); }
    for (uint8_t* b : blobs) { __deregister_frame(b); std::free(b); }
}

#endif  // !_WIN32
