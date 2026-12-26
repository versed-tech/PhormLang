#pragma once

// ============================================================================
// ScevExpander -- materialize a SCEV expression back to IR. The LLVM
// SCEVExpander analog: the write side of Scalar Evolution, consumed by LSR and
// exit-value rewriting. Read-side is ScalarEvolution.
// ============================================================================
//
// expand(s, at) returns a vreg holding the value of `s`, available at the END of
// block `at` (inserted just before `at`'s terminator run, never between a CMP and
// its Jcc). Recursively lowers Constant/Unknown/Add/Mul/SExt/ZExt; an AddRec
// {start,+,step}<L> is materialized as a NEW loop IV (start in the preheader, a
// phi in the header, a +step increment in the latch), and REUSED across repeated
// expansion of the same recurrence.
//
// REUSE (the cost gate that stops LSR duplicating IVs): before emitting, a vreg
// whose interned SCEV equals `s` is returned instead -- one that existed when the
// expander was built and whose def dominates `at`, or one the expander emitted IN
// `at` itself (LLVM's InsertedExpressions, keyed by expression and insertion point).
// The second matters inside ONE expansion as much as across them: an expression is a
// DAG that shares subterms, so without it each shared node is emitted once per path
// to it, 2^depth copies for a chain of `(h << 1) + h` links. Only LSR's formula
// requests (expandShared) reuse an emitted value by dominance. Output is strict-SSA
// (one def per minted vreg).
//
// SOUNDNESS: emits only ops SCEV already modelled from the program (defined
// wrap carries — the expander reproduces the same arithmetic, it never assumes
// no-overflow). Returns NO_REG when `s` cannot be materialized soundly here (an
// Unknown whose vreg does not dominate `at`; an AddRec whose loop lacks a single
// preheader/latch). Callers must handle NO_REG (skip the rewrite).
//
// LIFETIME: holds ScalarEvolution's `Scev*` only within one non-mutating pass
// window -- construct, expand, apply, discard before any further IR change.

#include <transphorm/cfg/analyses/scev.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/vreg_minter.h>

#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

class ScevExpander {
public:
    ScevExpander(CFG& cfg, ScalarEvolution& sev, AnalysisManager& am);

    // Value of `s` available at the end of block `at`. NO_REG if unmaterializable
    // here (see header note). `at` must be dominated by any loop whose AddRec `s`
    // references (the recurrence's value is only defined inside that loop).
    VReg expand(const Scev* s, CFGBlock* at);
    // expand for LSR's formula path: also reuses a value an earlier request emitted in
    // a DOMINATING block, so a term materialized for an outer loop serves inner ones and
    // the formula cost model's "this register is already in the working set" holds.
    // Plain expand reuses an emitted value only in the block it was emitted in.
    VReg expandShared(const Scev* s, CFGBlock* at);

    // Would expand(s, at) succeed? The SAME walk run dry -- nothing inserted, nothing
    // cached -- so the answer cannot drift from what expand does. For a consumer that
    // must decide before it commits to a rewrite (LLVM's isSafeToExpand): the
    // loop-idiom fill checks its start address here while still only recognizing.
    bool canExpand(const Scev* s, CFGBlock* at);

    // Like expand, but for a recurrence whose WORK the caller intends to replace:
    // reuse only a match that is FREE here, and materialize otherwise.
    //
    // expand's reuse rule -- any dominating def with the same SCEV -- is a cost
    // decision that is right for an address (the match is a pointer already being
    // computed) and exactly wrong for operator strength reduction, where the match
    // is usually the very computation being eliminated: `k*31` lowered to `shl/sub`
    // INSIDE the loop has SCEV {0,+,31}, so expand would hand that chain straight
    // back and OSR would "reduce" the value to itself.
    //
    // FREE means a definition outside `L` (loop-invariant, computed once) or a phi
    // (an induction variable that already exists). Anything else is an in-loop
    // computation, and reusing it defeats the purpose.
    VReg expandRecurrenceFresh(const Scev* s, CFGBlock* at, LoopInfo* L);

    size_t numEmitted() const { return emitted_; }   // defs minted (tests / LSR)

    // Every write this expander made, by block, in order, one entry per write: the block an
    // expansion was asked for, and for a recurrence its loop's header (the phi) and latch
    // (the step), which are elsewhere. Nothing is collapsed, so a consumer reading from a
    // saved size (the list only grows) sees every block written since that mark, including
    // one the last write before it also wrote; the consumer deduplicates.
    const std::vector<CFGBlock*>& writtenBlocks() const { return written_; }

    // A consumer inserted `insn` into `blk` itself, beside what it expands (LSR's sum of two
    // expanded bases, its hoisted scaled base): the write joins writtenBlocks and the value
    // it defines is available from `blk` on, exactly as for an instruction emitted here.
    // Unrecorded, the block is missing from every reader of writtenBlocks and availableAt
    // takes the new value for a parameter, available everywhere.
    void noteConsumerWrite(CFGBlock* blk, const Instruction& insn);

    // True iff `v`'s definition dominates the END of block `at` -- i.e. `v` is
    // safely usable at an instruction inserted there. A param / entry value (no
    // recorded def block) dominates everything. The SAME def-block dominance
    // predicate the Unknown-expansion path applies, exposed so a consumer (LSR
    // base-hoist) can vet a RAW vreg it splices in alongside expand() -- e.g. a
    // memory operand's base register, which expand() never sees. Without this a
    // control-dependent base (loaded in a conditional arm) hoisted to a preheader
    // it does not dominate produces non-strict SSA.
    bool availableAt(VReg v, CFGBlock* at) const;

    // Fresh strict-SSA vreg from the expander's counter. PUBLIC so a consumer
    // (LSR) that mints its OWN vregs alongside expand() shares this SINGLE
    // counter -- two counters both seeded from computeMaxVReg() hand out
    // overlapping numbers (an SSA double-def the graph-colouring allocator then
    // aliases -> a miscompile).
    VReg mint();
    // The NUMBER mint() would hand out next: past every vreg this expander has minted.
    uint32_t nextVReg() const { return minter_.peek(); }

    // A vector vreg (16 or 32 bytes) from the same counter, for a consumer that
    // builds vector code beside what it expands (the mask-build idiom).
    VReg mintVector(uint8_t bytes);
    // An AVX-512 opmask vreg from the same counter (the masked remainder's lane mask).
    VReg mintMask();
    // The counter itself, for a shared builder that takes a minter (vec_build's transpose).
    VRegMinter& minter() { return minter_; }

    // A fresh name with `src`'s class and width, from the same counter: for a consumer
    // cloning existing scalar code beside what it expands (the loop vectorizer's body).
    VReg mintLike(VReg src);

    // Pure LOOKUP: an existing vreg that already computes `s` and dominates
    // `at`, or NO_REG. PUBLIC because it is the only way to ask "is this value
    // already in a register?" WITHOUT materializing it -- expand() answers a
    // different question and always succeeds, so a consumer deciding whether a
    // rewrite is profitable cannot use it. That distinction is what LLVM's cost
    // model expresses as `if (Regs.insert(Reg).second)`: a register already in
    // the working set is free, a new one is not. Matching is on interned Scev
    // identity, so callers must build the query node the same way SCEV would
    // (getSCEV of a vreg, NOT getUnknown, or the node will never compare equal).
    VReg reuseFor(const Scev* s, CFGBlock* at) const;

    // The block defining `v`, including defs this expander inserted; nullptr for a
    // param / entry value.
    CFGBlock* defBlockOf(VReg v) const;

    // A consumer is about to ERASE the definitions of `dead`, or to cut them off from the
    // code after them (a loop it bypasses): drop every reuse entry naming one, or a later
    // expand hands back an undefined vreg, and answer availableAt false for each. The
    // analog of the value handles LLVM's expander keeps on what it inserted.
    void forget(const std::unordered_set<VReg>& dead);

    // From here on, reuse no existing def of a loop `at` is outside of. For a consumer whose
    // rewrite can bypass any of the function's loops (the loop vectorizer): a constant in the
    // body of a loop it widens dominates the code after it only until the vector loop skips
    // that body. A value `s` names itself (an Unknown) stays available, a live-out the consumer
    // answers for.
    void reuseNothingFromPassedLoops();

    // The loop's single back-edge source, or nullptr (rotated form only).
    CFGBlock* latchOf(LoopInfo* L) const;

private:
    CFG& cfg_;
    ScalarEvolution& sev_;
    AnalysisManager& am_;
    // ONE minter for this expander's whole lifetime, seeded at construction. It
    // clamps above the physreg boundary and publishes the high-water mark on every
    // mint, so `mint()` only has to say what the value's class IS.
    VRegMinter minter_;
    size_t emitted_ = 0;
    bool dryRun_ = false;   // canExpand: walk expand without touching the IR or caches
    std::vector<CFGBlock*> written_;                 // writtenBlocks
    void noteWritten(CFGBlock* blk) { written_.push_back(blk); }

    // Reuse: interned Scev* -> vregs computing it, with their def block. `existing_`
    // holds the defs present at construction; `inserted_` what expand emitted, each
    // at the END of the block it was expanded at. Kept apart because they are reused
    // differently (reuseIn), and expandRecurrenceFresh reads only the first: a
    // recurrence it builds is recorded in madeRec_. Never on the node alone: a term
    // built in one loop's preheader need not dominate another loop's uses.
    bool passedLoops_ = false;                               // reuseNothingFromPassedLoops
    std::unordered_map<const CFGBlock*, const LoopInfo*> innermost_;   // ... each block's loop
    bool inPassedLoop(const CFGBlock* def, CFGBlock* at) const;
    struct DefLoc { VReg v; CFGBlock* blk; };
    std::unordered_map<const Scev*, std::vector<DefLoc>> existing_;
    std::unordered_map<const Scev*, std::vector<DefLoc>> inserted_;
    // canExpand's verdicts within one dry walk, keyed (node, block): the dry walk
    // records nothing in inserted_, so without this it is the exponential walk.
    std::map<std::pair<const Scev*, CFGBlock*>, VReg> dryMemo_;
    // vreg -> its def block (absent = param / entry value, dominates everything; null = a
    // def a consumer erased or is about to, forget, which is available nowhere).
    std::unordered_map<VReg, CFGBlock*> defBlk_;
    // vreg -> its def when that is a remat root (isRematRootInstr: a global's or a frame
    // slot's address, a constant), re-emitted wherever a leaf is needed that its def does not
    // dominate (a global read by a select's arm, the arm hoisted into a loop's body, its
    // address a vectorizer overlap check's point; a local buffer's address LICM leaves in the
    // loop as rematerializable).
    std::unordered_map<VReg, Instruction> rematRoots_;
    // Freshly-created recurrences: Scev* (AddRec) -> its phi vreg (share one IV).
    std::unordered_map<const Scev*, VReg> madeRec_;

    void emit(CFGBlock* blk, const Instruction& insn);     // before terminator run
    // One node's lowering; its operands go back through expand, and so through reuse.
    VReg expandNode(const Scev* s, CFGBlock* at);
    // Which emitted values a lookup may return: none, those emitted in the block asked
    // about, or those whose block dominates it.
    enum class InsertedReuse { None, SameBlock, Dominating };
    // reuseFor's lookup over the defs present at construction, plus emitted values.
    VReg reuseIn(const Scev* s, CFGBlock* at, InsertedReuse inserted) const;
    int depth_ = 0;   // expand's recursion depth (0 = a caller's request)
    bool shared_ = false;   // inside expandShared
    VReg expandAddRec(const Scev* s, CFGBlock* at);
    // Materialize `phiReg <op> operand` for a scalar op, returning the result vreg.
    VReg emitAddConst(CFGBlock* blk, VReg base, int64_t c);
    VReg emitExtend(CFGBlock* at, VReg r, int width, bool sgn);
    VReg wrapToType(const Scev* s, CFGBlock* at, VReg r);
};
