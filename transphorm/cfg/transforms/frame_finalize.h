#pragma once

// ============================================================================
// FrameFinalize -- late-binding frame layout resolution
// ============================================================================
//
// Last CFG transform before lowering. Walks every reachable block,
// finds slot-form instructions (an OpndSlot operand), and rewrites them to
// concrete `[base+disp]` addressing using the per-kind offset tables
// computed from `Function::frameBuilder` plus the platform's
// `STACK_PARAM_BASE` / `SHADOW_SPACE_SIZE` constants.
//
// Pipeline ordering: runs AFTER RegAlloc, AFTER peephole, BEFORE JIT
// emission / interpreter execution / module serialization.

#include <transphorm/cfg/cfg.h>

#include <cstddef>


struct FrameFinalize {
    // Run the pass on `cfg`. Returns true if the pass modified the IR.
    //   1. Compute concrete byte offsets from `Function::frameBuilder`:
    //      locals end → spills end → xmmCsr end → paramHome end →
    //      stack frame top (with shadow + outgoing-args + alignment).
    //   2. Emit prologue / epilogue instructions using the
    //      PUSH-based callee-save shape with the correct offsets.
    //   3. Walk reachable blocks. For each slot-form instruction:
    //        - look up the (base, disp) per the slot kind's resolution rule,
    //        - rewrite it in place to that register address plus the
    //          within-slot offset (setMemOperand).
    //   4. Publish `Function::gprPushSaves` / `frameBuilder.xmmCsr` for the
    //      JIT unwind path.
    static bool run(CFG& cfg);
};

