#pragma once

// ============================================================================
// Dominating conditions -- is a branch already decided by one above it?
// ============================================================================
//
// `if (p != null) { ... if (p != null) ... }` re-tests what every path to the inner test
// has already established. Inlining makes this routine: `contains` tests `cap == 0`, then
// calls `_us_find`, which tests `cap == 0` again, and `len` beneath both tests the data
// pointer. LLVM answers it in GVN (propagateEquality) and JumpThreading; this is the
// dominator-walk form of the same question.
//
// Shared by loop unswitching (decline a candidate the dominating dispatch already decided)
// and CFG simplification (fold such a branch outright).

#include <inphorm/vreg_map.h>

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/loop_invariance.h>   // DefInstrMap

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

struct NarrowParam;   // cfg/transforms/cc_lowering.h

// The `[ ... cmp ][ jcc -> A ][ jmp -> B ]` tail: the conditional is the SECOND-to-last real
// instruction, because the fall-through edge is materialised as its own unconditional jump.
// Only the compare IMMEDIATELY before the Jcc counts -- anything in between could set the
// flags itself. `jcc` / `cmp` are null when the block has no such tail.
void findGuardTail(const BasicBlock* blk, const Instruction*& jcc, const Instruction*& cmp);

// Are two SSA names one value? The same origin through value copies (traceSsaCopyOrigin),
// or two materializations of one constant -- nothing shares a `mov v, 0` between two inlined
// null tests, so each has its own.
bool sameSsaValue(const Function& fn, VReg x, VReg y, const DefInstrMap& defIns);

// Do two compares test the same condition? Same op, immediate and width, and operands that
// name the same values once copies are followed (CSE turns a repeated test's operand into a
// copy of the first, so one value arrives under two names) or that materialize one constant.
// A copy narrower than the register is followed too when it is at least as wide as the
// compare, which reads nothing above it.
bool sameCondition(const Function& fn, const Instruction& a, const Instruction& b,
                   const DefInstrMap& defIns);

// Is `cmp` (branched on with `jccOp`) decided on every path into `at` by a strict dominator's
// guard on the same condition? Walks `at`'s idom chain. True when found, with `taken` set to
// whether a `jccOp` on `cmp` would be taken there.
//
// The guard's arm must dominate `at` AS AN EDGE: its successor dominates `at` and every other
// predecessor of that successor is dominated by it (a back edge), so no path from the guard's
// other arm joins in. A successor that merely dominates `at` is not enough -- the other arm
// can fall into it.
//
// Declines a compare that reads memory (a store between the two could change it) and a fused
// compare-and-jump. Needs the dominator tree current.
bool decidedByDominatingGuard(const Function& fn, const CFGBlock* at, const Instruction& cmp,
                              Op jccOp, const DefInstrMap& defIns, bool& taken);

// decidedByDominatingGuard's answer for EVERY reachable block's guard tail (findGuardTail)
// at once, indexed by block id: -1 undecided, 0 decided not taken, 1 decided taken. Asking
// the walk per block is blocks x dominator depth, quadratic on a chain of diamonds; this walks
// the dominator tree once with the dominators' guards in a scoped table keyed by condition
// (EarlyCSE's shape), trying a key's guards innermost first as the walk does. Needs the
// dominator tree current.
std::vector<int8_t> decideGuardTailsByDominators(const Function& fn, const CFG& cfg,
                                                 const DefInstrMap& defIns);

// sameSsaValue's identity as a key: two names are one value exactly when their keys are equal
// (a copy origin, or a materialized constant's value and width, or no register).
struct SsaValueKey {
    uint8_t kind = 0;      // 0 no register, 1 an origin, 2 a constant
    uint8_t size = 0;      // the constant's width
    uint64_t payload = 0;  // the origin, or the constant
    bool operator==(const SsaValueKey& o) const {
        return kind == o.kind && size == o.size && payload == o.payload;
    }
};
struct SsaValueKeyHash {
    size_t operator()(const SsaValueKey& k) const;
};
SsaValueKey ssaValueKey(const Function& fn, VReg v, const DefInstrMap& defIns);

// The guard blocks that can bound each value, for provenSignedHeadroom / provenSignedAtLeast:
// every block whose guard tail compares it (as an operand, or the source of a sign extension
// that is one) or tests its sign bit (through the mask operand's copies). A query tries only
// the guards of its value that strictly dominate it, where the dominator walk tried every
// dominator: queries x dominator depth, quadratic on straight-line code (ZextNonNeg, exponent
// 1.90 on a generated program of container calls). The same answer, since a guard
// not filed under the value's key is one edgeBoundsSigned rejects. Built from the CFG as it
// stands; the queries read the blocks' guards live, as the walk did.
//
// And what a value's definition cannot say: a narrow parameter arrives extended (cc_lowering's
// narrowParamExtensions), so its register holds a value of its own type's range. Nothing in
// the IR states that once the widen of it is downgraded to a copy, and the unroller's
// main-loop bound `sext(n) - (U-1)` then read as unbounded above.
struct SignedGuardIndex {
    std::unordered_map<SsaValueKey, std::vector<const CFGBlock*>, SsaValueKeyHash> byValue;
    VRegMap<std::pair<int64_t, int64_t>> paramRange;   // low, high
};
SignedGuardIndex buildSignedGuardIndex(const Function& fn, const CFG& cfg, const DefInstrMap& defIns,
                                       const std::vector<NarrowParam>& narrowParams);

// Is `x`, a signed `size`-byte value, at most the type's maximum minus `c` (c > 0) wherever
// `at` runs -- so `x + c` cannot wrap? Proven by a guard whose edge dominates `at` and holds
// `x < y` or `x <= K` at that width (or the same with the operands swapped), or, for a phi,
// by each incoming value proven on its own edge: a rotated loop's header phi merges the
// entry guard's value and the bottom test's, and neither test dominates the phi. Needs the
// dominator tree current.
bool provenSignedHeadroom(const Function& fn, const CFGBlock* at, VReg x, uint8_t size, int64_t c,
                          const DefInstrMap& defIns, const DefBlockMap& defBlk,
                          const SignedGuardIndex& guards);

// The lower-side mirror: is `x` >= `lo` wherever `at` runs, by a guard holding `x > y` or
// `x >= K` (with y a constant, or a sign extension from fewer bytes, whose floor is its
// type's minimum)? Same walk as provenSignedHeadroom.
bool provenSignedAtLeast(const Function& fn, const CFGBlock* at, VReg x, uint8_t size, int64_t lo,
                         const DefInstrMap& defIns, const DefBlockMap& defBlk,
                         const SignedGuardIndex& guards);

// Throws if `decided` disagrees with decidedByDominatingGuard on any block (PHORM_VERIFY).
void checkGuardTailDecisions(const Function& fn, const CFG& cfg, const DefInstrMap& defIns,
                             const std::vector<int8_t>& decided);
