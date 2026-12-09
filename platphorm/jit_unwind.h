#pragma once

// ============================================================================
// JIT Unwind Metadata (Windows x64)
// ============================================================================
//
// Registers SEH .pdata / RUNTIME_FUNCTION entries for JIT-emitted functions
// so C++ exceptions thrown by runtime helpers (e.g. phorm_enum_wrong_variant)
// can unwind cleanly through JIT frames instead of SEGVing the process.
//
// Without unwind metadata, RtlVirtualUnwind fails walking through any JIT
// frame because it can't find a RUNTIME_FUNCTION entry covering the PC.
// The throw never reaches the calling C++ try/catch and the process either
// terminates or SEGVs depending on what the unwinder hit.
//
// Phorm's JIT prologue takes one of two shapes, emitted by
// IRGen::genFrameEnter + the SSA pipeline's callee-save insertion.
//
// RBP model (default):
//     push  rbp                  ; FrameRegister=RBP
//     push  <CSR_i>              ; callee-saved GPR pushes
//     sub   rsp, <stackSize>
//     lea   rbp, [rsp+stackSize] ; SET_FPREG
//     movsd [rbp-K], xmmN        ; callee-saved XMM saves (RBP-relative)
//
// Frameless / frame-pointer omission (frameless=true):
//     push  <CSR_i>              ; no `push rbp`
//     sub   rsp, <N_f=stackSize+8>
//     movsd [rsp+K], xmmN        ; XMM saves RSP-relative (SIB byte)
// — no `push rbp`, no `lea rbp`; UNWIND_INFO uses FrameRegister=0, no
//   SET_FPREG, and ALLOC encodes N_f. The XMM frame-base offsets are
//   identical to the RBP model because the N_f geometry makes the
//   post-prologue RSP coincide with the RBP model's `RBP - stackSize`.
//
// We register one RUNTIME_FUNCTION + UNWIND_INFO per JIT-compiled function
// via RtlAddFunctionTable.
//
// On Linux/macOS the equivalent is __register_frame with .eh_frame metadata.
// That IS implemented -- see the SysV DWARF section further down this header
// and its emitter in jit_unwind.cpp.
//
// What unwind metadata does NOT do, on either platform: run Phorm
// DESTRUCTORS. It describes how to restore a frame (callee-saves, RSP), which
// is what makes the stack walkable. Running a drop needs a personality routine
// and per-frame cleanup landing pads, which are not emitted -- so a panic
// unwinding through JIT frames leaks whatever those frames owned.

#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef _WIN32

// Bytes the caller must reserve immediately AFTER each JIT function's
// code, for inline UNWIND_INFO + RUNTIME_FUNCTION storage. Must be in
// the same executable allocation as the code so the BaseAddress passed
// to RtlAddFunctionTable (= the function's codeStart) sees both with
// u32 RVA distance — heap-allocated metadata can land far away from
// VirtualAlloc'd code pages and overflow the RVA, which is what
// RtlAddFunctionTable + Windows x64 SEH require.
//
// Layout per function (in CodeCache):
//   [codeStart, codeStart + codeSize)              : machine code
//   [codeStart + codeSize, codeStart + codeSize+M) : alignment pad (0-3 bytes,
//                                                   UNWIND_INFO is 4-aligned),
//                                                   then UNWIND_INFO bytes
// (RUNTIME_FUNCTION itself lives on the heap: RtlAddFunctionTable stores a pointer.)
//
// M is the WORST CASE buildWin64UnwindInfo can emit, from its own slot accounting:
// 5 base slots (push rbp, an alloc of up to three slots -- ALLOC_LARGE's 32-bit form,
// for a frame past 512K-8 -- and set_fpreg), each of the 7 callee-saved GPRs at 2 slots
// (a frame-slot SAVE_NONVOL, the costlier of it and a push), each of the 10
// callee-saved XMMs at 2 (SAVE_XMM128) -- 39 slots, rounded to even, 2 bytes each, after
// the 4-byte header.
constexpr size_t kJitUnwindMaxSlots = 5 + 7 * 2 + 10 * 2;
constexpr size_t JIT_UNWIND_TRAILING_BYTES =
    3 + 4 + 2 * ((kJitUnwindMaxSlots + 1) & ~size_t(1));

#else  // !_WIN32

// SysV unwind is DWARF `.eh_frame` (per-function CIE+FDE registered via
// __register_frame), NOT the per-function RUNTIME_FUNCTION trailing bytes the
// Windows path inlines after the code, so JIT code needs no trailing reservation
// (the eh_frame blob is heap-allocated -- DWARF has no RVA/adjacency constraint).
constexpr size_t JIT_UNWIND_TRAILING_BYTES = 0;

#endif

// The prologue model below is the SAME on both platforms: the two paths describe one
// prologue in two formats (Win64 UNWIND_INFO, DWARF .eh_frame), so they take one
// description.

// One callee-saved GPR save: register number + RBP-relative byte offset
// of its slot. Reg-alloc populates Function::gprSaveSlots in this shape;
// JIT unwind emits one UWOP_SAVE_NONVOL per entry.
struct JitGprSave {
    int8_t  reg;       // x64 register number (3=RBX, 6=RSI, 7=RDI, 12-15)
    int32_t rbpOffset; // negative; slot is at [RBP + rbpOffset]
};

// One callee-saved XMM save: register number + RBP-relative byte offset.
// Reg-alloc publishes these on Function::frameBuilder.xmmCsr and saves each
// with a MOVAPS of all 128 bits -- all of them whatever Phorm keeps in the
// register, since the obligation is to the CALLER and a C++ caller may hold
// a full vector in xmm6-15 across the call. JIT unwind emits one
// UWOP_SAVE_XMM128 per entry, whose offset is scaled by 16 -- so the slot
// is 16 bytes and 16-byte aligned.
// There is no 8-byte XMM unwind code: the old UWOP_SAVE_XMM (opcode 6)
// was removed from the ABI, and opcode 5 is UWOP_SAVE_NONVOL_FAR, a
// general-purpose save. Emitting 5 here would make the unwinder read the
// following two codes as a 32-bit offset and fault on it.
struct JitXmmSave {
    int8_t  reg;       // x64 XMM register number (6..15 are callee-saved on Win64)
    int32_t rbpOffset; // negative; slot is at [RBP + rbpOffset]
};

// Register unwind metadata for a JIT-compiled function. Idempotent for a
// given (codeStart, codeSize) — re-registering replaces any prior entry.
//
// The caller MUST have allocated the function's code with an extra
// JIT_UNWIND_TRAILING_BYTES bytes after `codeSize` — that area is where
// this function writes the UNWIND_INFO header / codes and the
// RUNTIME_FUNCTION struct that RtlAddFunctionTable receives.
//
//   codeStart        : start of the function's executable bytes
//   codeSize         : machine-code size (bytes between codeStart and
//                      the trailing metadata area)
//   stackSize        : the function's Function::stackSize (must be % 8 == 0).
//                      In the RBP model this IS the `sub rsp, N` immediate.
//                      Under frame-pointer omission (frameless=true) the
//                      actual SUB is N_f = stackSize + 8 (the +8 flips the
//                      16-alignment parity that omitting `push rbp` removes);
//                      this function reconstructs N_f internally.
//   frameless        : true under frame-pointer omission. The prologue
//                      then has NO `push rbp` / `lea rbp` and addresses the
//                      frame RSP-relative, so the UNWIND_INFO uses
//                      FrameRegister=0, no SET_FPREG, and ALLOC=N_f.
//   gprSaves         : ordered list of callee-saved GPR slot saves emitted
//                      by reg-alloc immediately after the SUB RSP/LEA RBP.
//                      In Phorm's current prologue, GPR saves come BEFORE
//                      XMM saves.
//   numGprSaves      : length of gprSaves
//   xmmSaves         : ordered list of callee-saved XMM slot saves, emitted
//                      right after the GPR saves
//   numXmmSaves      : length of xmmSaves
//
// Generates UWOP_PUSH_NONVOL codes for the GPR callee-saves (they are PUSHed
// in the prologue) and UWOP_SAVE_XMM codes for the XMM saves (movsd to a slot,
// RBP-relative in the framed model / RSP-relative frameless). All save offsets
// are frame-base-relative and independent of body-level RSP movement — and
// there is none to worry about anyway: Phorm PRE-RESERVES the shadow/outgoing-
// arg region in the prologue `sub rsp`, so RSP is stable through the body (no
// per-call sub/add — frame_layout.cpp), which is also what lets the frameless
// model use a constant RSP-relative CFA.
//
// Returns true on success; false if the function uses a frame layout we
// don't yet model (caller silently falls back to the no-unwind path).
// `regionBase` (when non-null) is the shared code-arena base : RVAs are computed
// relative to it and the RUNTIME_FUNCTION is collected for a single batched
// RtlAddFunctionTable via installJitUnwindBatch (called after the parallel emit
// join) instead of an immediate per-function OS call. Pass nullptr for the
// per-function path (standalone pages / non-batched callers).
// `gprSlotSaves` : callee-saved GPRs the LEGACY allocator saves via MOV-to-slot
//   (Function::gprSaveSlots) rather than PUSH -- positioned after LEA RBP / SUB,
//   alongside the XMM slot-saves, and described with a frame-base offset just
//   like them (DW_CFA_offset / UWOP_SAVE_NONVOL). Empty for the SSA/production
//   path (which PUSHes via `gprSaves`). Without this the unwinder can't restore
//   them, so a C++ throw unwinding through a legacy JIT frame corrupts the
//   caller's callee-saved registers.
// The PROLOGUE SHAPE, in one place. Everything the unwind table and its verifier
// need to describe a frame, kept together because they must agree: the verifier
// exists to catch "the codegen / unwind paths drift independently", and ten
// positional arguments that have to stay in the right order is one of the ways
// they drift. Adding a prologue fact is a field here, not a signature change at
// four declaration sites and every caller.
//
// `noFrameAlloc`: the prologue emits NO `sub rsp` at all. FrameLayout elides it
// for a call-free function whose frame is empty (`leaf-no-frame`) -- the frameless
// +8 parity pad exists only to align RSP ahead of an OUTGOING CALL, so a leaf that
// makes none does not need it. Without this the table would describe an allocation
// the code never performs and the verifier rejects the registration, dropping the
// function to leaf handling. The CALLER derives it from the IR it is about to
// emit, not from a stored flag, so an imported already-pipelined function is
// described correctly too.
struct JitFrameDesc {
    size_t stackSize = 0;
    bool   frameless = false;
    bool   noFrameAlloc = false;
    const JitGprSave* gprSaves = nullptr;      size_t numGprSaves = 0;
    const JitXmmSave* xmmSaves = nullptr;      size_t numXmmSaves = 0;
    // Legacy-allocator GPR callee-saves stored to SLOTS rather than PUSHed; see
    // the note above. Empty on the SSA/production path.
    const JitGprSave* gprSlotSaves = nullptr;  size_t numGprSlotSaves = 0;
};

// On SysV this emits + registers a DWARF `.eh_frame` FDE (jit_unwind.cpp #else) from the
// same inputs and prologue model; false (no-op) there too for a layout not modeled.
bool registerJitFunctionUnwind(void* codeStart, size_t codeSize,
                                const JitFrameDesc& frame,
                                const char* name, void* regionBase);

// Drop every registration installed via registerJitFunctionUnwind. Called
// from CodeCache::freeAll so a code cache reset doesn't leave dangling
// RUNTIME_FUNCTION entries (Windows) or FDEs (SysV: __deregister_frame + free
// every eh_frame blob) pointing at freed pages. Emits a one-line
// trace (when PHORM_UNWIND_TRACE is set) summarising the registered/
// filtered counts since the last clear.
void unregisterAllJitFunctionUnwind();

#ifdef _WIN32

// The UNWIND_INFO bytes (header and codes, padded to an even code count) describing `frame`'s
// prologue, checked against the prologue bytes at `codeStart`: what registerJitFunctionUnwind
// places after a JIT function and an AOT image puts in .xdata. False, noted as filtered, for a
// frame layout it does not model or a prologue that does not match the description.
bool buildWin64UnwindInfo(const uint8_t* codeStart, size_t codeSize, const JitFrameDesc& frame,
                          const char* name, std::vector<uint8_t>& unwindInfo);

// Install every RUNTIME_FUNCTION collected via the batched (regionBase) path in
// one RtlAddFunctionTable, sorted by address. Called from JitCompiler::compileAll
// after the emit join. `regionBase` must match the base passed at collection.
void installJitUnwindBatch(void* regionBase);

// Called by the JIT compiler when a function is intentionally NOT
// registered (e.g. because the prologue uses a layout we don't model).
// Drives the filtered-counter for the per-cycle summary trace.
void noteJitFunctionUnwindFiltered(const char* name, const char* reason);

// Per-thread trace helper for the unwind subsystem. Gated by env var
// PHORM_UNWIND_TRACE — no-op (returns immediately) when disabled.
// Same shape as actorTrace / threadTrace; output goes to
// <PHORM_TRACE_DIR or ./trace>/unwind_trace.<pid>.<tid>.log.
//
// Use to diagnose which functions get registered vs filtered, what the
// per-function metadata layout looks like, and why bails happen
// (RVA out of range, prologue too long, etc.).
void unwindTrace(const char* fmt, ...);

// Throws std::runtime_error if any function was filtered out of unwind
// registration since the last `unregisterAllJitFunctionUnwind` (or process
// start). The error message lists every (function name, filter reason)
// pair so a compileAll batch's full set of rejections surfaces as one
// diagnostic. The `PHORM_NO_UNWIND env gate` opt-out is elided.
//
// Called from JitCompiler::compileAll after JIT compilation finishes ;
// each per-test reset (CodeCache::freeAll -> unregisterAll) clears the
// collected reasons so the next test starts clean.
void throwIfJitUnwindFilterErrors();

#else  // !_WIN32

// The [CIE][FDE] pair registerJitFunctionUnwind registers, appended to `out` (no terminator)
// with `pcBegin` as the FDE's absolute PC begin; `*pcBeginAt` is that field's offset from the
// pair's start. An AOT image writes 0 there and relocates it. False for a layout not modeled.
bool buildSysvEhFrame(uint64_t pcBegin, size_t codeSize, const JitFrameDesc& frame,
                      std::vector<uint8_t>& out, size_t* pcBeginAt);

// An AOT image's frames: every function's pair, then the zero terminator, registered at once.
void registerImageEhFrames(const void* frames);
// The same frames withdrawn: a shared library's shutdown, before its host may unload it.
void deregisterImageEhFrames(const void* frames);

// Windows-only concerns (RVA batching / SEH filter trace / filter throw) -- no-ops
// on SysV, where each function self-registers its own eh_frame blob.
inline void installJitUnwindBatch(void*) {}
inline void noteJitFunctionUnwindFiltered(const char*, const char*) {}
inline void unwindTrace(const char*, ...) {}
inline void throwIfJitUnwindFilterErrors() {}

#endif
