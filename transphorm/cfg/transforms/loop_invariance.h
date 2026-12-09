#pragma once

// ============================================================================
// Loop invariance -- ONE definition of "does this value change per iteration".
// ============================================================================
//
// Shared by every pass that asks (invariant hoisting, loop unswitching, ...), so no two
// of them can disagree about whether the same operand is invariant. A query is an O(1)
// map lookup plus a parent-chain walk; membership in one LoopInfo's block list would
// answer wrong for a nested body.
//
// The def maps are built ONCE per function and passed in, because every caller asks many
// invariance questions and rebuilding them per query would make it quadratic.
//
// Definitions in loop_invariance.cpp.

#include <transphorm/cfg/cfg.h>

#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// vreg -> the block defining it. In SSA a vreg has one def; a physreg pin may have
// several, and the last one wins, which is why callers gate on `isVirtualReg` where the
// distinction matters.
using DefBlockMap = std::unordered_map<VReg, CFGBlock*>;

// vreg -> the instruction defining it. The sibling of DefBlockMap, for callers that need
// the DEF itself rather than just where it lives -- a decline trace naming what actually
// varies, or a check on the def's opcode. Same walk shape, so the two cannot disagree
// about what counts as a def.
using DefInstrMap = std::unordered_map<VReg, const Instruction*>;

DefBlockMap buildDefBlockMap(CFG& cfg);
DefInstrMap buildDefInstrMap(CFG& cfg);

// buildDefInstrMap's answer kept current through edits: `refresh` re-reads the blocks an
// edit rewrote, so a pass making many local edits pays for each, not for the function
// each time. `map` always equals buildDefInstrMap(cfg) now, a register defined in several
// blocks included (its last def in block order). Block ids must not change while it lives.
struct DefInstrIndex {
    DefInstrMap map;
    // Each register's defining blocks, ascending by id, with that block's last def.
    std::unordered_map<VReg, std::vector<std::pair<size_t, const Instruction*>>> defsOf;
    std::unordered_map<const CFGBlock*, std::vector<VReg>> definedIn;
    explicit DefInstrIndex(CFG& cfg);
    void refresh(CFGBlock* b);
    // Throws, naming `who`, unless `map` equals buildDefInstrMap(cfg): the PHORM_VERIFY check
    // for an editor's refreshes.
    void check(CFG& cfg, const char* who) const;
};

// The instruction defining `r`, or null when nothing does -- or when `r` is a physical
// register, which has no single def.
const Instruction* defInstrOf(const DefInstrMap& defIns, VReg r);
// The lane bits of `v` when it is a constant, for lanes 8 (`wide`) or 4 bytes wide:
// `mov v, imm` (a 4-byte one zero-extends), or such bits moved into an XMM by the move of
// the lane's width (an FP constant), or the zero idiom, through copies.
bool constantBits(VReg v, const DefInstrMap& defIns, bool wide, int64_t& bits);
// `v` traced back through SSA copies to the value it carries (InstrAccess::traceSsaCopyOrigin
// over `defIns`); NO_REG stays NO_REG.
VReg ssaCopyOrigin(const Function& fn, VReg v, const DefInstrMap& defIns);
// The def that computes `v`, looking through register copies -- and, with
// `throughZext`, through unsigned extends (MOVX_RR without FLAG_SIGNED), which keep the
// value but not the width. Null when the chain ends at a value with no def here (a
// parameter) or runs past eight hops.
const Instruction* defThroughCopies(VReg v, const DefInstrMap& defIns, bool throughZext);

// Membership through the PARENT CHAIN, not one loop's block list: a block in an inner
// loop is also in every loop enclosing it, and a test against `L->blocks` alone answers
// that wrong for a nested body.
bool blockInLoop(const CFGBlock* b, const LoopInfo* L);

// Is `v` uniform across iterations of `L`? True when nothing inside the loop defines it --
// which covers a value computed before the loop, a function parameter (no def at all) and
// an entry-block constant.
bool vregInvariantInLoop(VReg v, const LoopInfo* L, const DefBlockMap& defBlk);

// Every register input defined outside `L` => the instruction computes the same value every
// iteration. The loop's IV is defined by the in-loop increment, so anything reading it is
// correctly rejected. A flag reader (CMOVcc, SETcc, ADC) is never invariant: it also reads
// the flags of the writer before it, which a register question cannot see.
bool instrInvariantInLoop(const Instruction& in, const LoopInfo* L,
                          const DefBlockMap& defBlk, const Function& fn);

// The loop's single predecessor from OUTSIDE it, or null when there is more than one or
// none (LLVM Loop::getLoopPredecessor). It may also branch elsewhere -- a rotated loop's
// guard does -- so code placed at its end runs on the paths that skip the loop too:
// right for a value to compute ahead of the loop, wrong for anything that must not.
CFGBlock* loopEntryPred(const LoopInfo* L);

// loopEntryPred when the header is its ONLY successor: code at its end runs exactly when
// the loop is entered (LLVM Loop::getLoopPreheader). What a hoist needs -- LICM moving an
// instruction out of the body may not make it run where the body would not.
CFGBlock* loopDedicatedPreheader(const LoopInfo* L);

// A loop entered from exactly one block outside it and closed by one latch that is not the
// header: `latch` and `pre` set, null returned; else the reason it is not that shape.
const char* singleLatchAndPreheader(const LoopInfo* L, CFGBlock*& latch, CFGBlock*& pre);

// An innermost loop with one back edge, selected by header block: in `onlyHeaders` when that
// is set, never in `skipHeaders` -- the loops the per-loop rewrites (induction rebase,
// parallel accumulators) take.
bool innermostSingleLatchSelected(const LoopInfo* L,
                                  const std::unordered_set<const BasicBlock*>* onlyHeaders,
                                  const std::unordered_set<const BasicBlock*>* skipHeaders);
