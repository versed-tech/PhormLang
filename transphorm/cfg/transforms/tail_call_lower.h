#pragma once

// ============================================================================
// Tail-Call Lowering (TCO consumption)
// ============================================================================
//
// The early TailCallOptimization pass only MARKS eligible calls with
// FLAG_TAIL_CALL. This late pass CONSUMES the flag: it rewrites each
//
//     CALL[FLAG_TAIL_CALL] @callee ; <ret-value-extension> ; <epilogue> ; X86_RET
//
// into
//
//     <epilogue> ; TAIL_JMP @callee
//
// The function's epilogue (callee-saved restores + frame deallocation) runs
// first, leaving RSP at the return point + shadow our caller supplied -- which
// is exactly the callee's entry frame. TAIL_JMP then transfers to the callee
// WITHOUT pushing a new return point, so the callee reuses this frame and its
// RETURN unwinds straight to OUR caller. Stack depth stays O(1) under tail
// recursion. Args are already homed in the param registers by the arg-setup
// MOVs that precede the (now-removed) CALL ; the register-only-args guard in
// TailCallOptimization means there is no stack-arg shuffling to do.
//
// Production analogue: LLVM TCRETURN / GCC sibcall expansion. Runs LATE
// (post-FrameFinalize, pre-BlockLayout) so the epilogue ops are final. Gated by
// the opt-aware `kTco` flag (off @O0, on @O1/O2 -- the omit-fp counterpart),
// overridable via PHORM_TCO / --flag tco, and folded into the pmod cache key.

struct CFG;

// Returns true if any tail call was lowered. No-op (returns false) when kTco is
// off (e.g. -O0 without an override).
bool lowerTailCalls(CFG& cfg);
