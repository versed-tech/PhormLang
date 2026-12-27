#pragma once

// vreg -> the blocks whose instructions may NAME it, in any register field
// (rd, rs1..rs3, mask, callResult, retValue, callArgs).
//
// The block-granular stand-in for use lists. Instructions live by value in their
// blocks' vectors and nothing funnels operand writes, so an instruction-level use
// list could not be kept current; a block list can, because it is a SUPERSET of the
// true answer. It only ever gains entries: an editor notes the blocks it writes
// (`note` / `noteBlock`), and a rename notes that the fresh name may appear wherever
// its original did (`alias`). A stale entry is a block that no longer names the
// value, so every consumer re-reads the blocks it is handed. Under PHORM_VERIFY a
// consumer can call `checkCovers` after each edit: every name in every block present.
//
// Asking "who defines / uses v" through it costs the blocks naming v, where a
// whole-function map rebuilt per question (or per edit) would make the asker's loop
// questions x function.

#include <inphorm/vreg_lists.h>

#include <platphorm/small_vector.h>

#include <transphorm/cfg/cfg.h>

#include <span>
#include <vector>

struct MentionIndex {
    using BlockList = SmallVector<CFGBlock*, 8>;

    VRegLists<CFGBlock*> blocks;

    explicit MentionIndex(CFG& cfg);

    void add(CFGBlock* b, VReg v);
    void note(CFGBlock* b, const Instruction& in);
    void noteBlock(CFGBlock* b);
    // `fresh` may now appear wherever `orig` did: a rename or a substitution
    // rewrote some of orig's mentions to it.
    void alias(VReg fresh, VReg orig);

    // The distinct blocks that may name `v`, in block-id order (the order a walk of
    // `cfg.blocks` meets them, for a consumer that wants "the last def" as such a
    // walk would find it).
    BlockList blocksOf(VReg v) const;
    // The distinct blocks naming any of `vregs`.
    std::vector<CFGBlock*> blocksNaming(std::span<const VReg> vregs) const;

    // v's definitions in reachable blocks, in the order a walk of `cfg.blocks` meets
    // them. A pass on pre-SSA IR reads the first (or the count); buildDefBlockMap /
    // buildDefInstrMap's answer is the last, `lastDef`, nulls when there is none.
    struct Def { const Instruction* in = nullptr; CFGBlock* block = nullptr; };
    std::vector<Def> defs(VReg v) const;
    Def lastDef(VReg v) const;

    // Throws unless every vreg each block's instructions define or read is indexed
    // to that block. The PHORM_VERIFY check for an editor's bookkeeping.
    void checkCovers(CFG& cfg, const char* who) const;
};
