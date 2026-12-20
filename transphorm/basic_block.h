#pragma once

// ============================================================================
// BasicBlock - A sequence of instructions with control flow edges
// ============================================================================
//
// Its own header, apart from ir_core.h, so the CFG (which wraps every block)
// does not need Function / IR / CompileContext and the registries they hold.

#include <transphorm/ir_instruction.h>
#include <transphorm/ISymbol.h>

#include <cstdint>
#include <vector>

struct BasicBlock {
    ISymbol label;
    InstrVec instructions;
    std::vector<BasicBlock*> successors;
    std::vector<BasicBlock*> predecessors;

    // Loop alignment: set by the BlockLayout pass (PHORM_LOOP_ALIGN) for
    // loop-header blocks -- the targets of hot back-edges. The JIT emitter
    // emits alignment-pad NOPs before such a block so the back-edge target
    // lands on a power-of-two boundary (stabilises the branch predictor /
    // uop-cache fetch and removes the alignment-lottery swing that block
    // reordering otherwise induces on tight loops). Default false -> no
    // padding emitted.
    bool alignLoopHeader = false;

    // Innermost-loop MEMBERSHIP tag, set by BlockLayout on every block of an
    // alignment-candidate loop (the header additionally gets alignLoopHeader).
    // 0 = not a member. Per-function ids, so equality identifies one loop.
    //
    // BlockLayout publishes membership rather than a byte count because no
    // size available to it is usable: `predict_instr_size` and
    // `instr_emit_size` both price branches UNRELAXED by design (a Jcc counts
    // 6 and emits 2, an elided fall-through jmp still charges 5), so a summed
    // size over-states a small loop (s_find's 23-byte loop as 41) and pushes
    // it into the wrong budget bucket. Only bytes ALREADY EMITTED are exact,
    // so the emitter measures per relaxation round instead.
    uint32_t alignLoopId = 0;

    // SHAPE tag for the alignment cost model, set alongside alignLoopHeader:
    // true when the loop leaves by more than one exit. Such a loop's exits are
    // data-dependent -- it leaves on whichever hits first -- so it cannot be
    // assumed to iterate many times per ENTRY, and entries are what a pad is
    // charged against: the pad sits in front of the header, so the fall-through
    // predecessor pays it once per entry while the DSB gain repays per iteration.
    //
    // Published as SHAPE rather than as a decision, because neither half decides
    // alone. The frequency model cannot supply the trip count (it answers 5.26
    // for hmap's 1.5-iteration probe AND 5.26 for s_find's, which really does
    // iterate), while shape alone would reject s_find, whose pad is 2 bytes and
    // worth taking anyway. Only the emitter knows the pad SIZE, so only the
    // emitter can weigh the cost against this.
    bool alignLoopMultiExit = false;

    // Set by BlockLayout (align-jump-targets) on a hot block inside a loop that is
    // not the header and is entered mainly by jumps -- LLVM alignBlocks' rule. A
    // mispredicted branch restarts fetch at its target, and a target near the end
    // of a 64B line delivers few bytes; gcc aligns such blocks for the same reason.
    bool alignJumpTarget = false;

    // The header of a partial unroll's remainder: the rolled loop running the iterations the
    // U-way loop leaves, fewer than U. No later unroll slot unrolls it again (LLVM marks its
    // remainder llvm.loop.unroll.disable): a remainder unrolled 8 ways by the post-SLP slot
    // never ran its U-way body, three iterations being all it ever sees.
    bool unrollRemainder = false;

    BasicBlock(ISymbol lbl) : label(lbl) {}
};
