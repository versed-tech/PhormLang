#pragma once

// ============================================================================
// ConstOperandResolver -- "is this operand a known constant, following copies"
// ============================================================================
//
// Answers the one question several passes need before they can rewrite arithmetic:
// given a vreg used at a program point, does it hold a compile-time constant, even
// when the constant arrives through a chain of copies from ANOTHER block.
//
// WHY IT IS SHARED. `defToConst` / a block-local map only knows a `MOV_RI` def in the
// current block, and the interesting cases are not like that: an inlined callee whose
// guards have been folded leaves `mov vN, 256` in a PREDECESSOR with the arithmetic in
// the merge block. StrengthReduction and const_prop (whose `#asm` constant fold sees a
// constant through `mov v23, v16`) both need it, and two copies of a
// dominance-sensitive walk is how one of them ends up without the dominance clause.
//
// THE DOMINANCE CLAUSE IS LOAD-BEARING, NOT A REFINEMENT. A whole-function "exactly
// one def" test WITHOUT it holds of a value defined in a loop BODY and used in the loop
// HEADER, where the value is not that constant on the first iteration. `dominates` reads the dom tree, so a user MUST have
// requested DominanceAnalysis for the CFG first or the tree is stale.
//
// Copies are identified by `InstrAccess::copySource`, so this tracks whatever the rest
// of the compiler considers a copy rather than keeping its own opcode list.

#include <inphorm/vreg_table.h>

#include <transphorm/ir_access.h>

#include <transphorm/cfg/cfg.h>

#include <cstddef>
#include <cstdint>

struct ConstOperandResolver {
    // No instruction with a block set is a register with several defs, which reads as absent.
    struct DefSite {
        const Instruction* instr = nullptr;
        const CFGBlock* block = nullptr;
        size_t index = 0;
        explicit operator bool() const { return instr != nullptr; }
    };

    // vreg -> its UNIQUE def and that def's block. A vreg defined more than once is
    // ABSENT rather than present-with-one-def, which is exactly what the cross-block
    // arm relies on: absent means "multi-def or no def", and both are refusals.
    VRegTable<DefSite> fnDef;

    // Rebuild for `cfg`. Cheap (one walk) and must be redone whenever the pass has
    // mutated defs, since every entry holds an Instruction POINTER.
    void build(const CFG& cfg);

    // Does `src` hold a constant at `block`:`instrIdx`? Scans upward in the block
    // following copies, then crosses to a DOMINATING unique def and continues there.
    // `hops` bounds the cross-block recursion: a pre-SSA copy CYCLE (`v = w` in one
    // block, `w = v` in another) would otherwise not terminate. Pass 0 from callers.
    bool resolve(const CFGBlock& block, size_t instrIdx, VReg src,
                 int64_t& outVal, int hops) const;

    // Does `a` dominate `b`? The dom-tree intervals DominanceAnalysis built, giving the
    // idom chain's answer, including where b has none (only b itself).
    static bool dominates(const CFGBlock* a, const CFGBlock* b);
};
