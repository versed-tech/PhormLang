#pragma once

// ============================================================================
// Frame layout finalization
// ============================================================================
//
// Shared helper for the stack-frame size patch every allocator needs as its
// final step (`RegisterAllocator::finalizeStackSize`, linear-scan, and
// `SsaPipeline`, chordal): outgoing-call detection, shadow-space addition,
// 16-byte alignment, and re-patch of the prologue's SUB_RI RSP / LEA_R RBP /
// ALLOC_LOCALS placeholders.
//
// Layered frame layout (high → low addresses):
//   locals      : [RBP-1                 .. RBP-localsEnd]    (set by IRGen)
//   spill+saves : [RBP-localsEnd-1       .. RBP-spillsEnd]    (set by allocator)
//   shadow+outgoing : [RBP-spillsEnd-1   .. RBP-frameSize]    (added here)
//
// Shadow MUST be the lowest region so a callee writing to its caller-
// provided shadow space (`[RSP+0..+31]` on Win64) doesn't trample spill
// slots / callee-save slots. The 16-byte alignment is the ABI's pre-call
// stack alignment (post-`push rbp` RSP must be ≡ 0 mod 16).

#include <transphorm/cfg/cfg.h>

#include <cstddef>


struct FrameLayout {
    // Finalize the stack frame for `cfg`. `localsAndSpillsBytes` is the
    // sum of the locals area (set by IRGen) + spill slots + callee-saves
    // — i.e. everything below RBP that the allocator already laid out.
    //
    // The helper then:
    //   1. Walks reachable blocks for a CALL / CALL_INDIRECT to set
    //      `hasOutgoingCalls`. (`outgoingArgsCount > 0` short-circuits
    //      to true — the count is updated separately by IRGen when it
    //      emits the call arg-marshal.)
    //   2. Adds shadow space (Win64 only) + outgoing-arg overflow bytes
    //      (each entry is 8 bytes; `outgoingArgsCount` already counts
    //      overflow args, not the first four in regs).
    //   3. Rounds up to 16 bytes.
    //   4. Writes the result to `cfg.function->stackSize`.
    //   5. Patches the entry-block prologue's `SUB_RI RSP, k`, `LEA_R
    //      RBP, [RSP + k]`, and `ALLOC_LOCALS k` instructions to use
    //      the final size.
    //
    // Returns the finalized size for the caller's accounting (also
    // mirrored to `cfg.function->stackSize`).
    //
    // Note: `cfg.function->spillSlotsSize` is intentionally NOT touched
    // here — each allocator paths sets that itself with its preferred
    // semantics (legacy uses locals+spills+saves; SSA uses just spills+
    // saves). Until the inconsistency is reconciled it stays at the
    // call site.
    static size_t finalize(CFG& cfg, size_t localsAndSpillsBytes);

    // Stamp the entry block's prologue placeholders: `sub rsp, k` and ALLOC_LOCALS
    // get `subAmount`; the frame-pointer setup `lea rbp, [rsp + k]` gets `rbpDisp`
    // unless `patchRbpLea` is false (a frameless function has none that counts).
    // The one place both stamps happen -- IRGen's locals-only placeholder and the
    // final post-allocation size.
    static void patchPrologue(Function& fn, int64_t subAmount, int32_t rbpDisp,
                              bool patchRbpLea);
};

