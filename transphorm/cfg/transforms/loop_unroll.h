#pragma once

// ============================================================================
// Loop unrolling -- SSA-level, AOT-modeled.
// ============================================================================
//
// Runs inside the SSA register-allocation pipeline (post-SSA-construction,
// pre-address-folding) so the unroll-factor decision can read
// SsaLivenessAnalysis (a delta-based register-pressure cost model -- a
// body-cost-only heuristic over-unrolls Phorm's GPR-address-pressure-bound
// matmul into spills).
//
// The basic shape: innermost, single-work-block, affine ascending counted loops
// (`for 0..n : i`, step +1) in the IRGen rotated form. The recognizer
// (recognizeUnrollableLoop) is read-only and structural; the transform clones
// the work U times with phi reconstruction. Anything outside the canonical
// shape is rejected (returns false) -- never miscompiled.

#include <inphorm/encoder_instruction.h>   // VReg

#include <transphorm/cfg/loop_shape.h>

#include <cstdint>
#include <unordered_set>
#include <vector>

struct CFG;   // defined as `struct` in cfg.h -- match the tag (C4099)
struct BasicBlock;
class AnalysisManager;
struct LoopInfo;
struct CFGBlock;
struct Instruction;
struct ConstDefIndex;
struct MentionIndex;
class ScalarEvolution;

// Recognized shape of an unrollable counted loop (all blocks belong to `loop`).
// Populated by recognizeUnrollableLoop; consumed by the cost model + transform.
struct UnrollInfo : LoopShape {
    // Induction variable (canonical: step +1 ascending, test `i_next < bound`).
    int  ivPhiIdx   = -1;              // index of the IV phi within header->instructions
    VReg ivPhiResult = NO_REG;        // the phi result (used in the work)
    VReg ivInit      = NO_REG;        // phi input on the preheader edge
    VReg ivStepped   = NO_REG;        // phi input on the latch (back) edge
    int  advanceIdx  = -1;            // index of the `i_next = i + step` instr in advance
    int64_t step     = 0;             // constant step: >0 ascending, <0 descending
    int  unrollCmp   = 0;             // latch comparison: 0=<  1=<=  2=>  3=>=
                                      // (drives the trip-count formula)

    // The loop body has internal control flow (an if/else, e.g. the SHA-1 f/k
    // chain) -> more than one block of work. Full unroll clones the
    // whole body region; the single-block flat path and partial unroll (unrollOne)
    // both bail when this is set.
    //
    // It does NOT cover an early EXIT, though a body block that leaves the loop
    // also has >1 successor: the two need different machinery -- a rejoin needs
    // the region clone (join reconstruction), an early exit needs only an extra
    // out-edge per copy.
    //
    // READ THIS AS "THE FLAT HEADER-ONLY PATH CANNOT BE USED", which is what its
    // two setters actually mean and what its consumers actually ask. It is NOT
    // "has a rejoin": it is also set for a body that is a straight CHAIN of
    // single-successor blocks, because the flat path clones only the header and
    // would drop the rest. A caller that specifically needs "is there a JOIN to
    // reconstruct" must read `rejoinBody` -- asking this one would decline a
    // straight chain (a bounds-checked container traverse's 7 blocks) as
    // "rejoining control flow".
    bool multiBlockBody = false;

    // A body block with more than one IN-LOOP successor: a real diamond whose arms
    // rejoin, which is the shape needing join reconstruction. Strictly narrower
    // than multiBlockBody, which a multi-block chain also sets.
    bool rejoinBody = false;

    // Every conditionally executed body block (one not dominating the latch) is an arm
    // SSA if-conversion can hoist: the rejoins are would-be selects. The rejoin unroller
    // leaves these to if-conversion -- unrolled as branches they lose the cmov
    // (clamp_loop +101%) and split a learned branch sequence across copies (atoi_loop
    // +143%). An arm that stores is what no select expresses: filter_compact.
    bool rejoinOnlySelects = false;

    // The body has one or more blocks that BRANCH OUT of the loop (a `break` /
    // short-circuit `&&`), on top of the counted latch exit. Each copy keeps its
    // own early-exit test, so the latch count is an UPPER bound on iterations --
    // sound, because taking an early exit leaves the loop entirely (this is
    // exactly gcc's model: `find_simple_exit` picks ONE analyzable exit and the
    // rest ride along inside the duplicated body).
    bool earlyExitBody = false;

    // Per early-exiting body block: the block and the out-of-loop successor it
    // branches to. `unrollOne` needs both to give copy k its own exit edge and to
    // add copy k's value to the phis in `target`.
    struct EarlyExit {
        CFGBlock* from   = nullptr;   // body block inside the loop
        CFGBlock* target = nullptr;   // its out-of-loop successor
    };
    std::vector<EarlyExit> earlyExits;

    // Exit bound. `bound` is the comparison RHS in the latch test.
    VReg    boundReg   = NO_REG;      // the bound register, or NO_REG if a constant
    int64_t boundConst = 0;           // constant bound (when boundReg == -1)
    bool    boundIsConst = false;

    // Init classification (for full-unroll of compile-time-constant trips).
    int64_t initConst = 0;
    bool    initIsConst = false;

    // Bound RESOLVED to a constant (for the full-unroll trip count). Distinct
    // from boundIsConst: that is true only when the latch test is CMP_RI (an
    // inline immediate). A literal loop bound is often materialized into a
    // register first (`MOV_RI vN, 8 ; CMP_RR i_next, vN`), so the bound is a
    // compile-time constant even though boundIsConst is false. constDefOf traces
    // it (same as initConst). Full-unroll trip = boundResolvedConst - initConst.
    int64_t boundResolvedConst = 0;
    bool    boundResolvesToConst = false;

    // The trip from ScalarEvolution::getTripCount, or -1 when SCEV returned
    // Unknown. The full-unroll path consumes THIS in preference to its own
    // cdiv/fdiv arithmetic, which is only a fallback for a shape loop_unroll's
    // recognizer accepts but SCEV's does not (the two use independent IV
    // recognizers). Only populated when the
    // PHORM_FULL_UNROLL gate is on (SCEV is not built otherwise).
    int64_t scevTrip = -1;
    // scevTrip came from getMaxTripCount on an early-exit loop: the body runs AT
    // MOST that many times. Full unroll then takes the complete early-exit path,
    // which keeps every copy's own exit (LLVM's upper-bound unroll).
    bool    tripIsUpperBound = false;

    // Bound rematerialization chain. NON-EMPTY iff the bound
    // is loop-INVARIANT but its def lives INSIDE the loop -- e.g. `inlen-1`
    // materialized in the rotated latch, so it does NOT dominate the pre-loop
    // guard unrollOne builds. Holds the in-loop def instructions in dependency
    // order (operands before users); unrollOne clones them into the guard,
    // remapping each def to a fresh vreg, so `n` is available before the split.
    // A loop-VARIANT bound (depends on a loop-carried value) is REJECTED by the
    // recognizer instead -- it is not a valid counted-loop bound. Empty for a
    // bound that already dominates (the common case) or a constant bound.
    std::vector<Instruction> boundRematChain;

    // Transitively-dead loop-closed phis at `exit` (the IV-merge a rotated
    // counted `while` leaves there; the IV is dead after the loop). The
    // recognizer accepts the loop only if every exit phi is in this dead set
    // (closure over phi->phi uses, no non-phi use); the transform erases them
    // before the latch->exit rewiring. Empty for range-for loops (no exit phi).
    std::vector<VReg> deadExitPhiVRegs;

    // Loop-carried values beyond the IV: every non-IV header phi.
    // Full unroll threads each one copy->copy (copy 0 reads `initInput`, copy k
    // reads copy k-1's clone of `latchInput`). Partial unroll threads them too --
    // serially through the main loop and again through the runtime remainder (see
    // the [UNROLL-THREAD] trace's mainOut/remStart/remOut) -- and declines only
    // the do-while shape, where a carried value has a DIRECT out-of-loop use with
    // no matching exit phi. `latchInput` is the body value carried on the back
    // edge; `initInput` is the preheader value.
    struct CarriedPhi { VReg phiResult = NO_REG; VReg initInput = NO_REG; VReg latchInput = NO_REG; };
    std::vector<CarriedPhi> carriedPhis;

    // Live loop-closed exit phis matched to a carried value (by shared latch
    // input). Both unroll paths rewire these: full unroll to the last copy's
    // carried output (replacing the exit-phi result and dropping the phi),
    // partial unroll to phi(remPre: main-loop output, remLat: remainder output)
    // plus the 0-trip guard edges. `carriedIdx` indexes carriedPhis.
    //
    // A live exit phi that matches NO carried value is rejected, and that is the
    // gap `liveOutExitPhis` below closes: an exit phi can also be the loop-closed
    // merge of a value DEFINED IN THE BODY and never read by the loop, which has
    // no header phi to match against.
    struct CarriedExitPhi { VReg exitPhiResult = NO_REG; int carriedIdx = -1; };
    std::vector<CarriedExitPhi> carriedExitPhis;
};

// Structural, read-only recognizer. Returns true and fills `out` iff `L` is the
// canonical innermost ascending step-+1 counted loop the transform supports.
// Rejects (returns false) anything else -- multi-block bodies, calls, non-unit
// step, multiple exits, irreducible phis, etc. `mentions` must be current (who names each
// value, for the latch-tail use counts).
bool recognizeUnrollableLoop(CFG& cfg, LoopInfo* L, UnrollInfo& out, const ConstDefIndex& constDefs,
                             const MentionIndex& mentions);

// Whether full unrolling will flatten `L` as it stands: recognized, a compile-time trip,
// and accepted by the full-unroll gate. Read-only, for a pass running before the unroller
// that would rather leave it the loop.
bool fullUnrollTakes(CFG& cfg, LoopInfo* L, ScalarEvolution& sev, const ConstDefIndex& constDefs,
                     const MentionIndex& mentions);

// Whether full unrolling can never flatten `L`: no compile-time trip, or one the gate prices
// out. A loop the recognizer refuses for its present shape (a latch phi a later pass removes)
// is not known to stay a loop, so false.
bool fullUnrollNeverTakes(CFG& cfg, LoopInfo* L, ScalarEvolution& sev, const ConstDefIndex& constDefs,
                          const MentionIndex& mentions);

// Whether `loop`'s trip takes a new value on every entry from its parent: its `bound`
// (a CSR row's end: likely short, nothing says otherwise) or only its `init`. NO_REG
// for a constant. Unrolling a BoundVaries loop paid its guard and remainder every row
// (sparse_spmv -22.5% without); the vectorizer's gathers likewise. See loop_unroll.cpp.
enum class PerEntryTrip { Fixed, StartVaries, BoundVaries };
PerEntryTrip perEntryTrip(LoopInfo* loop, VReg bound, VReg init);

// The partial-unroll cost model: the factor for `info.loop` (1 = do not unroll), from its
// body cost and register pressure. Reads only `info.loop`, so another unrolling pass can
// ask it about a loop the recognizer does not take. `liveAcrossCallGpr` is
// computeLiveAcrossCall's GPR set: a fact about the whole function, so a sweep deciding
// many loops before editing any computes it once.
int computeUnrollFactor(CFG& cfg, const UnrollInfo& info, AnalysisManager& am, int kGpr, int kXmm,
                        const std::unordered_set<VReg>& liveAcrossCallGpr);

// Top-level pass entry. Recognizes innermost counted loops, decides U per loop,
// and applies the unroll transform. Returns the number of loops unrolled.
//   forcedU > 0 : force this U on every recognized loop (PHORM_UNROLL override /
//                 testing); skips the cost model.
//   forcedU == 0: AUTO -- the pressure cost model picks U per loop (and may pick
//                 1 = don't unroll, e.g. GPR-saturated `tiled`, non-FP, or huge
//                 bodies). This is the O2 default-on path.
//   forcedU <  0: disabled (no unrolling).
// kGpr/kXmm are the allocatable register counts the cost model budgets against.
// `didFullUnroll` is set true iff at least one loop was FULLY unrolled (the
// const-trip path). The caller gates the post-unroll const-fold/branch-fold/
// block-merge simplify on it -- that simplify is full-unroll cleanup and must
// NOT run after a plain partial unroll (which keeps loop phis the simplify's
// block-merge would disturb -> CssaIsolate crash on e.g. matmul).
// `didEarlyExit` reports that the early-exit path ran. It builds a guard block
// (`nmain = bound - (U-1)`) at the loop's preheader, and for a NESTED loop that
// preheader sits inside the enclosing loop, so the invariant subtraction is
// recomputed per outer iteration -- every LICM has already run by then. The
// caller pairs a LICM with it, the same way the other code-creating passes pair
// their cleanup.
// `onlyHeaders`, when non-null, restricts the pass to loops whose header block is in
// it. `madeInnermost` collects the header of every loop that ENCLOSED a loop this call
// fully unrolled: such a loop becomes innermost only now, and a runtime-bound one is
// never offered to the partial unroller here (the nested rounds take const trips only),
// so the pipeline's late slot offers it once its body has been simplified.
// `didPrepare` reports that the loops were rewritten for recognition. That happens before
// any loop is chosen, so the IR can have changed when the count returned is 0.
size_t unrollLoops(CFG& cfg, AnalysisManager& am, int forcedU, int kGpr, int kXmm,
                   const std::unordered_set<const BasicBlock*>* onlyHeaders,
                   std::unordered_set<const BasicBlock*>& madeInnermost,
                   bool& didFullUnroll, bool& didEarlyExit, bool& didPrepare);

// Post-unroll simplify: fold compile-time-constant conditional branches
// (`CMP_RI const,imm ; Jcc ; JMP`) into an unconditional jump to the resolved arm,
// then REMOVE the blocks made unreachable and rebuild the affected merge phis to
// match their surviving predecessors (a SimplifyCFG step, not a leave-it-dangling
// shortcut). This is what collapses the per-copy round-dependent branch (SHA-1
// f/k) once each unrolled copy's IV is a known constant. Returns #branches folded.
size_t foldConstantBranches(CFG& cfg);

// Post-unroll simplify, part 2: merge a single-successor block A (ending in
// `jmp B`) with its single-predecessor successor B into one straight-line block,
// eliminating the jump (B's now-1-input phis become copies). Iterated to a
// fixpoint, this collapses the chain of tiny blocks the branch-fold leaves behind
// (the 80 SHA-1 rounds become straight-line, not 450+ jmp-linked fragments).
// Returns #blocks merged.
size_t mergeStraightLineBlocks(CFG& cfg);

// Loop reversal : rewrite `for 0..N : i` (with `i` read by nothing else) from the
// count-up `add iter,1 ; cmp iter,N ; jl body` shape to the count-down
// `sub iter,1 ; jne body` shape, saving one CMP per iteration. Reuses
// recognizeUnrollableLoop's structural check ; adds (a) IV unread in the body and after,
// (b) advance->latch flag-preservation. Returns #loops reversed. Off the
// hot path under PHORM_NO_LOOP_REVERSE for diagnostic A/B.
size_t reverseLoops(CFG& cfg);
