#pragma once

// ============================================================================
// Scalar Evolution (SCEV)
// ============================================================================
//
// The closed-form evolution expression IR + interning + getSCEV() for affine
// induction variables and loop-invariant arithmetic, with the ranges, no-wrap
// proofs and trip counts built on it. Reached via
// am.getResult<ScalarEvolutionAnalysis>(cfg).
//
// Core object = the add-recurrence {start,+,step}<loop> (an affine IV). getSCEV
// maps an SSA vreg to a canonicalized, interned Scev node; equal expressions
// share one node (pointer equality). Reuses classifyAffinePhi (affine_iv.h) as
// the phi->addrec recognizer — one IV recognizer, no fork.
//
// LIFETIME: the interned nodes live in this ScalarEvolution's
// pool and are freed wholesale when the analysis is invalidated/rebuilt (coarse
// invalidation). NEVER cache a `const Scev*` across an IR mutation — re-query
// getSCEV, or the pointer dangles.

#include <inphorm/encoder_instruction.h>   // VReg, NO_REG
#include <inphorm/vreg_map.h>
#include <inphorm/vreg_table.h>

#include <platphorm/flat_map.h>

#include <transphorm/phorm_attrs.h>     // PHORM_NOINLINE (frame size of build/getSCEV)

#include <transphorm/cfg/analyses/affine_iv.h>             // AffineIV, classifyAffinePhi (phi->addrec core)
#include <transphorm/cfg/analysis.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>
#include <deque>
#include <unordered_map>
#include <memory>

struct CFG;
struct LoopInfo;
struct CFGBlock;
struct Instruction;
struct RegAddr;
struct SignedGuardIndex;
struct NarrowParam;

// A signed integer interval [lo, hi] (inclusive), or `full` = unknown/unbounded.
// Deliberately non-wrapping and conservative: any operation that could exceed
// int64 saturates to `full`. Used for the defined-wrap no-wrap proofs.
struct ScevRange {
    int64_t lo = 0;
    int64_t hi = 0;
    bool    full = true;   // default = unknown
    static ScevRange fullRange() { return ScevRange{}; }
    static ScevRange point(int64_t v) { return ScevRange{ v, v, false }; }
};

// Predicates isKnownPredicate answers. Ranges are signed, so an unsigned one is
// proven only when both sides are known non-negative, where it agrees with its
// signed twin.
enum class ScevPred { SLT, SLE, SGT, SGE, EQ, NE, ULT, ULE, UGT, UGE };

// The number of times a loop's body executes. getTripCount answers `Unknown` for
// anything not provably exact (multiple exits, non-affine, symbolic bound,
// wrong-direction, zero step) — never a wrong count, since consumers delete
// guards/loops on it.
struct ScevTripCount {
    // UpperBound: the counted exit's count in a loop with other exits, which can
    // only leave SOONER -- the body runs at most `trip` times (LLVM's
    // getSmallConstantMaxTripCount). Only getMaxTripCount returns it.
    enum Kind { Unknown, Exact, UpperBound } kind = Unknown;
    int64_t trip = 0;   // body-execution count when kind != Unknown
};

enum class ScevKind : uint8_t {
    Constant,   // integer literal (constVal)
    Unknown,    // opaque SSA value (param, load, non-affine phi, unmodeled op)
    Add,        // n-ary sum; canonical: flattened, >=2 operands, sorted
    Mul,        // n-ary product; canonical: flattened, >=2 operands, sorted
    AddRec,     // {start,+,step}<loop>: operands[0]=start, step=step, loop set
    SExt,       // sign-extend operands[0] to `width` bytes
    ZExt,       // zero-extend operands[0] to `width` bytes
    Trunc,      // truncate operands[0] to `width` bytes
    UDiv,       // unsigned divide operands[0] /u operands[1] (backedge counts)
    And,        // bitwise AND; 2 operands, constant canonicalized to operands[1].
                // Carried ONLY for its RANGE: `x & C` with C >= 0 lies in [0, C],
                // which is what proves a masked value non-negative.
    Xor,        // bitwise XOR, 2 operands. Range-only, like And: XOR of two
                // NON-NEGATIVE values is non-negative (bit31 = 0 ^ 0).
    Sar,        // arithmetic shift right by a constant; operands[0] >> constVal
                // in operands[1]. Range-only: it preserves sign and shrinks
                // magnitude, so a non-negative input stays non-negative.
    Load,       // what a load-fused op's MEMORY operand reads: operands[0] is the
                // address, `width` the access. An opaque leaf like Unknown, but
                // named by its address, so the same load emitted under a new def
                // is the same node. Built only under setTranslationCheck -- see there.
};

// What is proven of an AddRec's sign. Two facts, not one: a 64-bit counter under a 64-bit
// bound is never negative and is NOT within an int, and a range that hands out
// [0, INT32_MAX] for it reads its `int(i)` past 2^31 as the counter itself.
enum class ScevSign : uint8_t {
    Unknown,
    NonNegative,      // in [0, the maximum of its own width]
    NonNegativeInt,   // in [0, INT32_MAX], at whatever width it is held
};

// An interned SCEV node. Its value never changes; the facts proven of an AddRec (noWrap, sign)
// only grow. Never constructed directly by consumers --
// obtained from ScalarEvolution's getSCEV / getConstant / ... factories.
struct Scev {
    ScevKind kind;
    int      width = 8;                 // byte width (ext/trunc; AddRec = IV width)
    bool     noWrap = false;            // AddRec: PROVEN not to wrap its type
    bool     nonNeg = false;            // AddRec: PROVEN to stay in [0, INT_MAX]: sign == NonNegativeInt
    ScevSign sign = ScevSign::Unknown;  // AddRec: nonNeg, or the weaker fact at its own width
    // Add/Mul TYPED LEAF: the produced value's integer type -- width in
    // bytes (1/2/4; 0 = 64-bit or unknown, no clamp) and signedness, read off the
    // sized-arithmetic def (instr.size + FLAG_SIGNED, which IRGen's applySizedTrunc
    // already stamps). getRange clamps the node to [typeMin, typeMax]: the sized op
    // truncates+extends its result into exactly that range, so it is a sound bound
    // even when the operands are opaque (e.g. `hlen - nlen + 1` over params). Also
    // gates same-width flattening in getAdd/getMul (mixing truncation widths is
    // unsound).
    int      typeWidth = 0;
    bool     typeSigned = false;
    int64_t  constVal = 0;              // Constant
    VReg     unknownReg = NO_REG;       // Unknown
    uint32_t slot = 0;                  // Load of a frame slot: its FrameSlotId, at byte
                                        // constVal (0: a register address, operands[0])
    LoopInfo* loop = nullptr;           // AddRec
    const Scev* step = nullptr;         // AddRec step (start is operands[0])
    std::vector<const Scev*> operands;  // Add/Mul operands; AddRec:[start]; ext:[op]
    // The canonical operand order (scevBefore), stamped by ScalarEvolution::intern from the
    // expression ALONE: the depth of the innermost loop it varies in, the highest register it
    // reads, then a hash of its structure. Outer loops first, as LLVM's expander adds them, so
    // that a sum's invariant terms are added together, ahead of the loop. The
    // emitted instruction order follows it, so it can be neither the node's ADDRESS nor the
    // intern KEY, which embeds addresses (see ptrKey): both differ between runs of the same
    // compile. Nor can it be the order nodes were interned in, which is the order of the
    // first questions: a pass that asked one less would then change the code of every pass
    // after it.
    uint32_t loopDepth = 0;
    uint32_t lastReg = 0;
    uint64_t shape = 0;
    // Monotonic interning sequence number: what parts two nodes whose `shape` collides. NOT
    // part of the intern key: it identifies a node, it does not describe the value.
    uint32_t id = 0;
    // Node count of this expression INCLUDING every operand, recursively --
    // LLVM's `SCEV::ExpressionSize`, kept here for the reason its comment gives:
    // "to avoid performing heavy transformations on SCEVs of excessive size for
    // sake of saving the compilation time". Stamped by intern(), SATURATING so an
    // already-absurd value cannot overflow the counter.
    //
    // It is needed because two simplifications in this file GROW their result:
    // getAdd flattens a same-width inner Add into the parent's operand list, and
    // getMul distributes a constant across every operand of an inner Add. Together
    // `v = a + c*b`, where a and b are each sums of K terms, gives 2K -- so a value
    // at arithmetic reassignment depth d carries 2^d operands (unguarded, depth 10
    // of a 300-statement function exhausts memory). The interning DAG is shared
    // and the per-vreg memo is sound; it is the operand VECTOR that explodes,
    // which is why size must be tracked per node.
    //
    // NOT part of the intern key: it is derived from the operands, so two
    // structurally equal nodes already agree on it.
    uint32_t size = 1;
};

// The canonical order of two non-constant terms: a strict order that depends on what they
// are, never on when they were first asked for.
bool scevBefore(const Scev* a, const Scev* b);

// Does any node of `root` satisfy `pred`? Each node visited ONCE (LLVM's SCEVTraversal +
// SCEVExprContains): an expression is a DAG that shares subexpressions -- `(x << 5) - x`
// names x twice -- so a recursive walk over operands costs the TREE size, 2^depth for a
// chain of such links (a hash chain unrolled 33 links deep hangs the compile).
// Iterative, so a deep expression cannot overflow the stack.
// `kWithStep` false walks `operands` only, never a recurrence's step: the reading of
// queries that ask about a value's terms (LSR's multiply detectors), not its evolution.
template <bool kWithStep, class Pred>
bool scevDagContains(const Scev* root, Pred pred) {
    if (!root) return false;
    std::vector<const Scev*> work{root};
    FlatSet<const Scev*> seen{root};
    while (!work.empty()) {
        const Scev* s = work.back();
        work.pop_back();
        if (pred(s)) return true;
        if (kWithStep && s->step && seen.insert(s->step).second) work.push_back(s->step);
        for (const Scev* op : s->operands)
            if (seen.insert(op).second) work.push_back(op);
    }
    return false;
}

template <class Pred>
bool scevExprContains(const Scev* root, Pred pred) {
    return scevDagContains<true>(root, pred);
}

// Guard thresholds for the two growing simplifications above, mirroring LLVM's
// (scalar-evolution-huge-expr-threshold 4096, scev-addops-inline-threshold 500,
// scev-mulops-inline-threshold 32). They sit far above anything real code
// produces: the point is to cap the pathological case, not to change what SCEV
// proves about ordinary expressions.
inline constexpr uint32_t kScevHugeExprSize = 4096;   // "this expression is huge"
inline constexpr size_t   kScevMaxAddOps    = 500;    // stop flattening inner Adds
inline constexpr size_t   kScevMaxDistOps   = 32;     // stop distributing over an Add

// Per-analysis interned SCEV store + memo. Owned by the analysis result
// (shared_ptr); dropped on invalidation. Read-only over the CFG.
class ScalarEvolution {
public:
    // Both out of line: guardDefCopies_ holds Instructions, complete only in the .cpp. The
    // constructor too, not only the destructor -- an inline one instantiates the vector's
    // destructor for its unwind path, which GCC rejects on the incomplete type.
    // `narrowParams`: the function's parameters that arrive extended (cc_lowering's
    // narrowParamExtensions), a fact the guard proofs need and no instruction states.
    ScalarEvolution(CFG& cfg, std::vector<NarrowParam> narrowParams);
    ~ScalarEvolution();

    // Drop everything read off the IR -- values, def sites, IV and guard caches -- and keep
    // the interned nodes, so an expression queried after a mutation is the SAME node as an
    // equal one queried before it. LLVM's forgetAllLoops. A pass's translation check asks
    // its roots once on the input and once on the output, and compares pointers.
    void forgetAll();

    // The reading a TRANSLATION CHECK needs: the value as local algebra over leaves that a
    // rewrite cannot reinterpret, so a correct rewrite yields the same node.
    //   * A memory addend of a load-fused add (`rd = rs1 + [addr]`) is a Load of its address,
    //     not an Unknown named by rd. Two loads of one address are one value only where
    //     nothing writes it between them -- true of the rewrite being checked (Reassoc moves
    //     a load across no writer), assumable by no ordinary consumer.
    //   * Every phi is a leaf. Its evolution is a fact about the whole loop that a local
    //     rewrite can make recognizable (`i+1+1` -> `i+2` on a latch) without changing it.
    // OFF unless the checking caller turns it on for its own instance.
    void setTranslationCheck(bool on) { translationCheck_ = on; }

    // The closed-form evolution of `v`. Never null (Unknown fallback).
    const Scev* getSCEV(VReg v);

    // Readable form: 42, v7, (v7 + 3), {0,+,1}<while.body>, (sext.4 v7).
    std::string str(const Scev* s) const;

    static bool isAddRec(const Scev* s)  { return s && s->kind == ScevKind::AddRec; }
    static bool isConstant(const Scev* s){ return s && s->kind == ScevKind::Constant; }

    // Public constant-expression factory (for consumers that need to compare a
    // SCEV against a literal, e.g. an inline CMP_RI bound in guard elimination).
    const Scev* constantExpr(int64_t c) { return getConstant(c); }

    // Fold an affine-in-L value into a single {start,+,step}<L>, absorbing every
    // invariant term into the start (`2i+7` -> {7,+,2}, `i*n + j` -> {i*n,+,1}).
    // On-demand; does not change getSCEV. Operator strength reduction materializes the
    // result as one additive IV. A typed narrow node that may wrap folds to a
    // recurrence at its own width, exact in those low bytes only. nullptr unless `s`
    // is affine in L with a constant step.
    const Scev* affineAddRec(const Scev* s, LoopInfo* L);

    // Is `s` the same value on every iteration of `L` -- computable once, before L?
    // LLVM's getLoopDisposition (ScalarEvolution.cpp computeLoopDisposition), the
    // question a hoist asks: an AddRec of L, or of any loop whose header L's header
    // dominates (nested in L, or later in L's body), is variant; one whose loop
    // contains L is invariant unless its operands vary; an Unknown is invariant
    // exactly when its definition lies outside L. Asking only "does it mention an
    // AddRec of L" would hoist LSR's bases past the loop where they vary once a
    // sibling loop's IV appears in them (a split scan loop).
    bool isLoopInvariant(const Scev* s, LoopInfo* L) const;

    // The conservative signed value range of `s`. Never wrong -- an
    // unprovable bound yields `full`.
    ScevRange getRange(const Scev* s);
    bool isKnownNonNegative(const Scev* s);
    // A typed (1-4 byte) Add or Mul denotes its result WRAPPED into its type; it
    // equals the exact sum or product of its operands only when that provably fits.
    // True for any other node. Ask before splitting such a node into separate
    // 64-bit terms or computing it with 64-bit arithmetic.
    bool cannotWrap(const Scev* s);

    // Whether every value `s` takes -- exactly, before any wrap: an Add / Mul's exact
    // arithmetic range, a recurrence's range under its loop's bound -- fits `width` bytes
    // (1-4; signed or not). A VALUE question: SCEV's own widths are not the machine's
    // (an AddRec carries its IV's width), so which instruction narrows, and to what, is
    // the caller's to read off the instruction.
    bool valueFits(const Scev* s, int width, bool sgn);

    // An address with its constant byte offset dropped (`B + 8` -> B; a constant alone, or a
    // sum with no constant, is its own base). The vectorizers compare the RANGES bases
    // sweep, so the accesses at base+0 and base+8 of an unrolled body share one check.
    const Scev* rangeBaseOf(const Scev* s);
    // The constant byte offset rangeBaseOf drops (0 when it drops none).
    static int64_t constOffsetOf(const Scev* s);
    bool isKnownPredicate(ScevPred pred, const Scev* a, const Scev* b);

    // An upper bound on the loop's backedge iterations from the IV's TYPE
    // alone (no no-wrap flag needed) — the count of steps before `addrec` would
    // overflow its type. `known` is false when `addrec` is not an int-typed
    // affine recurrence. This is the bound that breaks the no-wrap <-> exact-
    // trip-count circularity; the EXACT count is getTripCount.
    int64_t maxBackedgeCount(const Scev* addrec, bool& known);

    // Exact trip count (body executions) of a counted loop, or Unknown.
    // Refines maxBackedgeCount with the actual exit bound. Conservative — every
    // shape that isn't a single-exit constant affine counted loop is Unknown.
    ScevTripCount getTripCount(LoopInfo* L);

    // getTripCount without the single-exit requirement: Exact when the counted
    // exit is the only one, UpperBound when other exits ride along. What an
    // upper-bound full unroll keys on; everything that needs the exact count
    // keeps calling getTripCount.
    ScevTripCount getMaxTripCount(LoopInfo* L);

    // The loop's body-execution count as a SYMBOLIC closed form (a SCEV), not
    // just a compile-time constant -- the generalization of getTripCount that a
    // non-unit exit value and a vector trip / remainder need. For an affine
    // counted loop `init <cmp> bound` step `s`:
    //   unit step (s == +/-1): N is a pure difference (no division) --
    //     `<` : bound-init     `<=` : bound-init+1     (ascending)
    //     `>` : init-bound     `>=` : init-bound+1     (descending)
    //   non-unit |s| > 1: needs an unsigned-divide (ScevKind::UDiv).
    // Like getExitValue's symbolic form, the returned SCEV is the count ASSUMING
    // THE LOOP IS ENTERED (a not-entered ascending loop's raw `bound-init` is
    // negative; the true count is 0) — pair with isProvablyEntered / a loop guard.
    // nullptr for any shape it cannot close (multi-exit, non-affine).
    const Scev* getBackedgeTakenCount(LoopInfo* L);

    // The backedge count of an EQUALITY-exit loop -- `while (n != 0)`, which the
    // ordered counted-IV model above cannot answer for because its exit test is
    // not </<=/>/>=. LLVM calls this howFarToZero.
    //
    // For a unit-step IV exiting when `iv == K`, the count is exactly the number
    // of unit steps from init to K, read UNSIGNED in the IV's own width:
    //     step -1:  zext_w(init - K)      step +1:  zext_w(K - init)
    // The zext is what makes it sound for a negative init: `n = -5` counting down
    // to zero really does run 2^32-5 times (wrapping through the whole int32 range),
    // and zext_w of the wrapped difference is exactly that number, where a plain
    // 64-bit subtraction would answer -5.
    //
    // Entry-independent for the TOP-tested form, unlike the ordered symbolic
    // count: init == K yields 0, which is the true count for a loop whose first
    // header test exits. Termination needs no separate proof -- a unit step
    // visits every value of the type, so it always reaches K under defined wrap.
    //
    // BOTH LOOP SHAPES ARE ACCEPTED, and the formula above is the same for both.
    // A ROTATED loop tests the STEPPED value at the bottom (`cmp iv+step, K ;
    // jne header`), so it exits one step earlier in the IV -- but it also runs
    // its body one more time than its backedge count, and the two shifts cancel
    // exactly: body executions = (K - init)/step either way. (The count this
    // returns is body executions, matching getTripCount; that is what makes
    // getAccumulatorExitValue's `value at T` the value live on the EXIT edge in
    // both shapes -- the phi itself when the test is at the top, the stepped
    // value when it is at the bottom.)
    //
    // What does NOT carry over is entry-independence, and it is the one place the
    // bottom-tested form can be WRONG rather than merely imprecise: entered with
    // init == K, a top-tested loop runs 0 times while a bottom-tested one runs a
    // FULL WRAP of the type (2^w steps before the stepped value returns to K),
    // and the difference formula answers 0 for both. So the rotated form is
    // accepted only for a loop whose PREHEADER GUARD proves `init != K` on the
    // edge into the header -- which is exactly what rotation puts there, since it
    // duplicates the loop test into the guard. An unguarded bottom-tested
    // equality loop stays Unknown rather than being given a count that is right
    // for every input but one.
    //
    // Null unless the loop has a single exit edge and a unit-step IV with an
    // equality exit (on the phi, or on the stepped value with that guard).
    const Scev* howFarToZero(LoopInfo* L);

    // The value the loop's counted IV holds AFTER the loop, as a closed
    // form, plus which vreg it is the exit value OF (`iv` = the post-increment
    // value `init + step*trip`, i.e. the vreg live-out of the loop). `value` is
    //   * a CONSTANT when getTripCount is Exact -- sound REGARDLESS of entry
    //     (trip clamps to 0 when not entered, so init+step*0 = init); OR
    //   * a bound-derived symbolic SCEV for a unit-step (+/-1) SIGNED counted
    //     loop -- VALID ONLY WHEN THE LOOP IS ENTERED (isProvablyEntered), since
    //     the not-entered exit value is `init`, not the bound expression.
    // `value` is null (Unknown) for any other shape (non-unit symbolic step has
    // no udiv SCEV; multi-exit; unsigned symbolic). The caller pairs the symbolic
    // case with isProvablyEntered before materializing it.
    struct ScevExitValue {
        VReg iv = NO_REG; const Scev* value = nullptr;
        CFGBlock* exitingBlock = nullptr;   // set by getCountedExitValue: the
                                            // loop block whose counted Jcc leaves L.
    };
    ScevExitValue getExitValue(LoopInfo* L);

    // The closed-form value of a degree-2 ACCUMULATOR after the loop -- the
    // `sum += i` shape, whose exit value is triangular rather than linear so
    // getExitValue (counted-IV only) cannot express it.
    //
    // For {A,+,{B,+,C}} and backedge-taken count T:  A + T*B + C*T*(T-1)/2.
    // The halving is exact because T*(T-1) is always even, and T >= 0 keeps the
    // product non-negative so the unsigned divide is the right one.
    //
    // Like the symbolic half of getExitValue, the result ASSUMES THE LOOP IS
    // ENTERED -- pair it with isProvablyEntered.
    //
    // Returns null unless the accumulator is 64-bit. The formula is evaluated in
    // full width, so for a NARROWER accumulator the closed form must additionally
    // be truncated to match the defined-wrap iterative result; that step is not
    // built yet, and returning the untruncated value would miscompile a `sum`
    // that wraps. Restricting to 64-bit sidesteps it soundly.
    // `enteredOnly` drops the entry requirement: the ordered symbolic count is
    // an ASSUMING-ENTERED count, so a caller that places the result where the
    // loop provably ran -- on the loop-EXIT edge, never on a guard's skip edge
    // -- does not need isProvablyEntered. A caller that replaces post-loop uses
    // unconditionally MUST leave it false.
    //
    // A LINEAR accumulator (`s += c`, c not changing in the loop: a constant, or any
    // value invariant in it) is the same form with nothing growing: A + T*c.
    //
    // `ofLatchValue` says WHICH REGISTER the value describes when the loop leaves: the
    // phi's latch-side input (the accumulator after the last update) where the exit test
    // reads the counter's stepped value, the header phi itself where it reads the
    // counter's phi. The count is the tested value's, so the two differ by one update,
    // and an inclusive range (`a..=b`: tested at the bottom, ahead of the step) leaves by
    // the second with the first live after it.
    const Scev* getAccumulatorExitValue(LoopInfo* L, VReg accPhi,
                                        bool enteredOnly, bool& ofLatchValue);
    // Whether header phi `phi` of L is p = phi(start, p + step) at the full register
    // width with `step` invariant in L: the linear recurrence getSCEV gives no AddRec for
    // when the step is not a constant.
    bool invariantStepRecurrence(LoopInfo* L, VReg phi, const Scev*& start, const Scev*& step);

    // The exit value of a counted IV AT ITS OWN
    // exiting block, valid even in a MULTI-exit loop. getExitValue above is
    // single-exit-gated (a data-dependent early exit makes the aggregate trip
    // Unknown); this is the per-exit fact conditioned on THIS counted test being
    // the one that fails -- sound regardless of the other exit(s). strfind's inner
    // `while (j < nlen && h[i+j]==n[j])`: leaving via `j < nlen` failing => the
    // tested IV == nlen. Uses the phi-centric collector (analyzeAffineIV misses the
    // data-dependent-exit search loop). Sound subset (matches the IV non-negativity
    // proof): ascending UNIT step, non-negative init, exit `iv >= bound` (continue
    // `iv < bound`), int-typed bound, AND a proven `init < bound` -- then the exit
    // value is exactly `bound`. `init < bound` excludes the ZERO-TRIP path, where
    // the loop exits on the first test carrying `init`, not `bound`; without it a
    // negative `nlen` would report an exit value of `nlen` when `j` is still 0.
    // A rotated loop's preheader guard supplies that fact, but it is control flow
    // this analysis cannot see, so an unguarded/unprovable loop stays Unknown.
    // `iv`/`value` null when no such counted exit exists.
    ScevExitValue getCountedExitValue(LoopInfo* L);

    // PROVABLY a terminating counted loop -- a single-exit loop with a
    // recognized affine IV whose (nonzero) step runs toward the exit bound
    // (analyzeAffineIV enforces the step-sign / compare-direction consistency).
    // Such a loop is monotone toward its bound over a bounded integer type, so it
    // cannot run forever. This is the termination proof dead-loop deletion needs
    // (independent of the trip being a compile-time constant).
    bool isCountedLoop(LoopInfo* L);

    // PROVABLY the loop runs its body at least once -- a constant trip
    // >= 1, or the CONTINUE test provably holds on the initial IV value
    // (init <cmp> bound). Sound (conservative): false when unproven. Gates the
    // symbolic getExitValue (whose bound-derived value assumes entry).
    bool isProvablyEntered(LoopInfo* L);

    // The memory-dependence verdict between two access ADDRESS (or
    // subscript) SCEVs, both affine in loop `L`. This is the read-only safety gate
    // autovectorization needs: two accesses may be widened to a vector only if they
    // carry no loop-carried dependence at distance < VF.
    //   * Independent  -- the two accesses provably never touch the same location
    //                     across the loop's iteration space (no integer solution to
    //                     the collision equation, i.e. the GCD test fails).
    //   * LoopCarried  -- they alias; `distanceKnown` && `distance == 0` is a pure
    //                     loop-INDEPENDENT dependence (same address only within the
    //                     same iteration -- SAFE to vectorize); `distance >= 1` is a
    //                     true cross-iteration dependence (SAFE only at VF <=
    //                     distance); `!distanceKnown` = a real but variable-distance
    //                     dependence (the weak-SIV / GCD-divisible case).
    //   * Unknown      -- not decidable here (a non-affine access, different loops /
    //                     MIV, or symbolic base difference); the caller must treat it
    //                     as unsafe.
    enum class ScevDepKind { Independent, LoopCarried, Unknown };
    struct ScevDependence {
        ScevDepKind kind          = ScevDepKind::Unknown;
        bool        distanceKnown = false;   // a constant iteration distance was proven
        int64_t     distance      = 0;       // iterations apart (>= 0) when known
    };
    ScevDependence testDependence(const Scev* addrA, const Scev* addrB, LoopInfo* L);

    // Is loop `L` free of loop-carried memory dependences that would make a
    // width-`vf` vectorization unsafe? Gathers every load/store in L, computes each
    // access's address SCEV (getAccessAddr), and runs testDependence over every pair
    // that involves at least one STORE (read/read pairs never hazard). The loop is
    // reported SAFE iff every such pair is Independent, or LoopCarried with a KNOWN
    // distance that is 0 (loop-independent) or >= vf (the dependence does not cross a
    // vector group); it is UNSAFE if any pair is Unknown (undecidable -> conservative)
    // or LoopCarried with 1 <= distance < vf. Read-only; the safety GATE a SIMD-
    // widening transform consults before widening L. `offender` (optional) is
    // set to a short description of the first blocking pair for diagnostics.
    struct ScevVecSafety { bool safe = false; std::string offender; };
    ScevVecSafety dependenceSafeToVectorize(LoopInfo* L, int vf);

    // The byte-ADDRESS SCEV of a memory load/store instruction --
    // `base + scale*index + disp` from its mem operand (InstrAccess memBaseReg /
    // memIndexReg / scale / disp). This is the address a dependence test compares,
    // as opposed to getSCEV(def) on a load, which is the loaded VALUE (Unknown).
    // Returns nullptr for a non-memory instruction.
    const Scev* getAccessAddr(const Instruction& mem);

    // Decompose `s` into `step*iv_L + start` where `step` is the CONSTANT
    // coefficient of L's IV and `start` is loop-invariant in L. Returns false for a
    // shape that is not affine in L (non-constant step, an AddRec of a DIFFERENT
    // loop, or L nested non-affinely). On success `outStep`/`outStart` are set.
    // Public for a strided-access consumer (the loop-idiom fill: an access address's
    // per-iteration stride and its first-iteration address).
    bool affineInLoop(const Scev* s, LoopInfo* L, int64_t& outStep, const Scev*& outStart);

    // The CONSTANT per-iteration change of `s` in L, where `s` may also vary in a loop
    // nested in L -- a recurrence of the inner loop whose start moves with L and whose
    // step does not (matmul's `B + 8*(k*n + j)`: 8 a `j`, whatever `8n` a `k` is).
    // affineInLoop refuses that shape (an AddRec of another loop, a symbolic step).
    // False when `s` is not affine in L that way. Outer-loop vectorization asks it.
    bool strideInLoop(const Scev* s, LoopInfo* L, int64_t& outStride);

    // `s` with every recurrence of loop X replaced by its value at iteration `t`
    // (`{a,+,b}<X>` -> `a + b*t`, a symbolic `t` allowed): an address at a corner of an
    // iteration space, the bound of a range check over a loop nest. Null for a shape
    // it cannot rebuild.
    const Scev* atIteration(const Scev* s, LoopInfo* X, const Scev* t);

    // Whether `s` is a polynomial of degree at most 1 in X's iteration: each recurrence of X it
    // reads affine with invariant start and step, no product of two of them, nothing else that
    // varies in X, 64-bit arithmetic only -- so atIteration of it is exact. A recurrence of a
    // loop nested in X with X-invariant start and step counts as an independent term (its step
    // in X is 0): an inner loop's address `B + l*ld*4 + {0,+,4}<K>` is linear in the outer L.
    bool isLinearIn(const Scev* s, LoopInfo* X);
    // a - b at 64 bits.
    const Scev* getMinus(const Scev* a, const Scev* b);
    // The change of `s` from one iteration of X to the next, `s` at iteration 1 less at
    // iteration 0, when isLinearIn; else null. Substituting iterations is what cancels a term
    // SCEV keeps as a product, `({0,+,1}<X> + 1) * n * 8` against `{0,+,1}<X> * n * 8`.
    const Scev* stepIn(const Scev* s, LoopInfo* X);

    // `s` with register v's value replaced by the constant c: an address under the
    // predicate `v == c` -- a symbolic stride the loop vectorizer speculates is 1 and checks
    // (LLVM LoopAccessAnalysis's SymbolicStrides). Null for a shape it cannot rebuild.
    const Scev* substituteUnknown(const Scev* s, VReg v, int64_t c);
    const Scev* substituteUnknown(const Scev* s, VReg v, const Scev* with);   // by an expression

    // `s` rebuilt bottom-up, each node `touched` admits first offered to `leaf`: nullopt
    // for the rebuild of its kind (operands through `self`), else its replacement, null
    // failing the whole rebuild. A node `touched` refuses is kept whole. A load among the
    // touched nodes fails it: at a moved address it reads other memory. atIteration and
    // substituteUnknown are this walk with one leaf rule each.
    using ScevSelf = std::function<const Scev*(const Scev*)>;
    const Scev* rebuild(const Scev* s, const std::function<bool(const Scev*)>& touched,
                        const std::function<std::optional<const Scev*>(const Scev*, const ScevSelf&)>& leaf);

    // Does `s` mention an AddRec of loop `L` itself anywhere? Recursive
    // structural walk. NOT a variance test: an AddRec of a loop nested in L, or a
    // value defined inside L, varies in L too -- that question is isLoopInvariant.
    static bool mentionsLoop(const Scev* s, LoopInfo* L);

    // Harness: dump every vreg with a non-Unknown SCEV, one per line.
    void dump(std::string& out);

    // Interning factories (canonicalizing). PUBLIC: a consumer that derives a
    // new expression from existing ones must build it through these, or it ends
    // up hand-rolling a worse representation to stay outside the class. LSR is
    // the motivating case -- it sums the loop-invariant terms of an address into
    // a single base, which is exactly what LLVM's LSR does by calling
    // SE.getAddExpr() directly (LoopStrengthReduce.cpp initialMatch) and what
    // GCC's IVOPTs does via tree_to_aff_combination. Every factory here
    // canonicalizes and interns, so handing them out cannot produce a
    // malformed or duplicated node; the mutable state below stays private.
    // PHORM_NOINLINE on every factory below is LOAD-BEARING for stack depth, not
    // a code-size or perf choice. `build` calls them from ~20 switch arms, each
    // materializing a `Scev` local plus `intern`'s `std::string`; MSVC allocates
    // the UNION of all of them in `build`'s frame, which is then multiplied by
    // the recursion depth (`build` -> `getSCEV` -> `build`, one pair per def-use
    // link). Inlined, the frame is 2,608 bytes and overflows the 1 MB stack at
    // ~350 values (`generics_selftest` under Release+ASan). Each is already
    // dominated by an intern (string build + hash lookup), so the extra call
    // costs nothing measurable. Do not make these inlineable: the failure mode
    // is a stack overflow the crash reporter cannot report.
    PHORM_NOINLINE const Scev* intern(Scev&& n);
    std::string key(const Scev& n) const;
    PHORM_NOINLINE const Scev* getConstant(int64_t c);
    PHORM_NOINLINE const Scev* getUnknown(VReg v);
    // typeWidth/typeSigned = the produced value's integer type (see Scev). Governs
    // the getRange clamp and same-width flattening.
    PHORM_NOINLINE const Scev* getAdd(std::vector<const Scev*> ops, int typeWidth, bool typeSigned);
    PHORM_NOINLINE const Scev* getMul(std::vector<const Scev*> ops, int typeWidth, bool typeSigned);
    // Two-operand overloads. These exist for `build`'s FRAME, not for
    // convenience: the vector above is taken BY VALUE, so `getAdd({a, b}, ...)`
    // constructs a std::vector in the CALLER's frame, and `build` has ~10 such
    // call sites whose temporaries MSVC unions together and ASan then wraps in
    // redzones. Marking the factories noinline does not touch those (the ASan
    // frame stays byte-identical at 0x9F0). Routing the two-operand cases through
    // here moves the vector into this frame, which is off the recursion path (the
    // operands are already evaluated by the time it is called).
    PHORM_NOINLINE const Scev* getAdd2(const Scev* a, const Scev* b, int typeWidth, bool typeSigned);
    PHORM_NOINLINE const Scev* getMul2(const Scev* a, const Scev* b, int typeWidth, bool typeSigned);
    const Scev* getAddRec(const Scev* start, const Scev* step, LoopInfo* loop,
                          int widthBytes, bool noWrap, ScevSign sign);
    PHORM_NOINLINE const Scev* getExt(ScevKind kind, const Scev* op, int width);
    // Unsigned divide. Canonicalizes: `/u 1` -> numerator; constant/constant
    // -> folded unsigned quotient; never folds `/u 0` (keeps it symbolic).
    const Scev* getUDiv(const Scev* num, const Scev* den);
    // Bitwise AND. Folds two constants; otherwise builds an And node purely so
    // getRange can answer "masked by a non-negative constant => non-negative".
    PHORM_NOINLINE const Scev* getAnd(const Scev* a, const Scev* b);
    // XOR and arithmetic-shift-right. Like getAnd these exist for their RANGE:
    // together with And they carry "this value has its sign bit clear" through
    // a hash-style mix, which is how gcc proves a masked index non-negative.
    PHORM_NOINLINE const Scev* getXor(const Scev* a, const Scev* b);
    PHORM_NOINLINE const Scev* getSar(const Scev* a, const Scev* shift);
    const Scev* getLoad(const Scev* addr, uint32_t slot, int64_t offset, int width);

private:
    struct DefSite {
        CFGBlock* blk = nullptr;
        int idx = -1;
        explicit operator bool() const { return blk != nullptr; }
    };

    CFG& cfg_;
    std::vector<NarrowParam> narrowParams_;             // for buildGuardMaps; see the constructor
    std::deque<Scev> pool_;                             // stable node storage
    uint32_t nextScevId_ = 0;                           // Scev::id source (see there)
    std::unordered_map<std::string, Scev*> interned_;
    VRegMap<const Scev*> memo_;        // vreg -> Scev
    VRegTable<DefSite> defSite_;       // vreg -> single SSA def
    VRegSet visiting_;                 // cycle guard
    // Per-loop counted-IV recognition (latch-centric analyzeAffineIV: gives the
    // CONTINUE-polarity exit bound the no-wrap proof needs, const-resolved).
    // `ok=false` caches a negative result.
    struct CountedIV { bool ok = false; AffineIV iv; };
    FlatMap<LoopInfo*, CountedIV> countedIVCache_;
    std::unique_ptr<ConstDefIndex> constDefs_;   // built on the first countedIVFor
    // Phi-centric affine IVs (collectAffineIVs): finds a data-dependent-exit
    // search loop's IV + its int-typed exit bound, which the latch-centric
    // analyzeAffineIV misses (strfind's inner `j`). Used by the non-negative
    // symbolic-int-bound no-wrap path.
    FlatMap<LoopInfo*, std::vector<LoopIV>> collectCache_;
    FlatSet<LoopInfo*> countersBuilt_;           // the loops buildProvenCounters has done
    void buildProvenCounters(LoopInfo* L);       // see the definition

    // getRange's AddRec bound refinement -- see the definition. Re-entrancy is
    // guarded because it reaches back into getRange through the loop's backedge
    // count, and a bound expression that mentioned the IV itself would otherwise
    // recurse without end.
    ScevRange addRecBoundRange(const Scev* s);
    bool inAddRecBound_ = false;
    // An opaque value that is a PHI: the hull of its inputs' ranges. See the definition.
    ScevRange mergeRange(const Scev* s);
    VRegSet inMergeRange_;
    VRegMap<ScevRange> mergeRanges_;    // answers that hold wherever asked
    VRegMap<ScevRange> mergeScratch_;   // answers under the open phis: this query's
    uint64_t mergeGuardHits_ = 0;
    // An Add or Mul's range before its typed wrap (getRange clamps it after).
    ScevRange exactArithRange(const Scev* s);
    // An AddRec's range from its type proofs (nonNeg / no-wrap) alone.
    ScevRange addRecTypeRange(const Scev* s);

    // Is `bound` at most `limit` wherever L's header runs, by a dominating guard? See
    // the definition. The def maps it hands provenSignedHeadroom are built on first use.
    bool boundAtMostByGuard(const Scev* bound, int64_t limit, LoopInfo* L);
    // Does the latch read its bound exactly at the compare's width? See the definition.
    bool boundFitsCompare(const AffineIV& civ, const ScevRange& br, LoopInfo* L);
    void buildGuardMaps();
    // The guard map points into COPIES, not the function's instruction vectors: it is built
    // lazily and kept for the analysis's life, and a pass may ask a guard question after its
    // own inserts reallocated those vectors. Reserved to its final size before it is filled,
    // so the copies never move.
    std::vector<Instruction> guardDefCopies_;
    VRegTable<const Instruction*> guardDefIns_;
    VRegTable<CFGBlock*> guardDefBlk_;
    std::unique_ptr<SignedGuardIndex> guardIndex_;   // with the maps: the guards each value has
    bool guardMapsBuilt_ = false;
    bool translationCheck_ = false;

    // `[base + index*scale + disp]` as a value: what an LEA computes, and what a Load is
    // named by.
    const Scev* addressScev(const RegAddr& r, int aw, bool asg);
    // The value `def`'s memory operand reads, as a Load; nullptr when it is not modelled
    // (translationCheck_ off, or an address that is neither a register nor a slot form).
    const Scev* memAddendScev(const Instruction& def);

    void buildDefSites();
    const Scev* build(VReg v);                          // uncached

    // Iterative construction. Recursively, `build(v)` calls `getSCEV(operand)`
    // which calls `build(operand)`: one C++ frame PAIR per link of the def-use
    // chain, so depth is chain LENGTH and a long chain overflows the stack.
    // getSCEVIter walks the same DAG with an
    // explicit Enter/Exit stack -- insert into `visiting_` on Enter, run `build`
    // and memoize on Exit -- so by the time `build(v)` runs, every operand it
    // reads is already in `memo_` and it does not recurse.
    //
    // Order is preserved deliberately: children are pushed in REVERSE so they
    // pop in the order the recursive calls made them, and `v` stays in
    // `visiting_` while its children are processed. Both matter because a
    // re-entered value returns `getUnknown` rather than its real evolution, so
    // for CYCLIC values (loop phis) the memoized answer depends on the order and
    // on what was in `visiting_` at the time.
    //
    // PHI nodes are deliberately NOT expanded here and stay recursive, matching
    // LLVM's createSCEVIter (D114650), which left phis recursive to contain the
    // complexity: their operands come from tryAddRecForPhi / phiIsInvariantCarry
    // rather than from the def's register fields. Phi nesting is bounded by loop
    // nesting, which is shallow.
    //
    // buildOperands only has to AGREE with build about which registers build
    // reads. If it ever misses one, `build` calls `getSCEV` on a value that is
    // not memoized, which re-enters getSCEVIter one level down: correct, just
    // one frame deeper. Drift therefore costs depth, never correctness.
    const Scev* getSCEVIter(VReg root);
    void buildOperands(VReg v, VReg* out, int& n);
    const Instruction* defOf(VReg v, CFGBlock*& blk, int& idx) const;
    const AffineIV* countedIVFor(LoopInfo* L);
    // Body executions the counted (latch) exit allows, or Unknown. Blind to any
    // other exit; the two public trip queries decide what that makes it.
    ScevTripCount countedExitTrip(LoopInfo* L);
    // collectAffineIVs' list for L, computed once; it stays valid while others are added.
    const std::vector<LoopIV>& loopIVs(LoopInfo* L);
    const LoopIV* loopIVFor(LoopInfo* L, VReg phiResult);
    // Sound (conservative) proof that an int-width IV of `step` with the given
    // constant CONTINUE-test bound never wraps its type within the loop.
    // widthBytes in bytes; cmpKind is the continue test 0<,1<=,2>,3>=. A proof
    // failure returns false (never a wrong `true`).
    static bool proveNoWrap(int widthBytes, int64_t step,
                            bool boundKnown, int64_t bound, int cmpKind);

    // Does reaching `L`'s header prove `init != K` for the equality-exit IV
    // `iv`? True only when the loop's single non-loop predecessor ends in the
    // SAME equality test -- same tested value, same K, same compare width -- and
    // enters the header on its NOT-EQUAL edge. That is the guard a rotation
    // leaves behind, and it is the precondition howFarToZero needs before it may
    // count a bottom-tested (stepped-value) equality exit. False when unproven.
    bool entryProvesNotEqual(LoopInfo* L, const LoopIV& iv);

    // The equality-exit count, plus whether it came from a BOTTOM-tested exit.
    // Such a count is an ASSUMING-ENTERED count (it is exact only because the
    // preheader guard rules out init == K), which is the distinction
    // getAccumulatorExitValue's entry reasoning turns on. `howFarToZero` is the
    // thin public wrapper that drops the flag.
    const Scev* howFarToZeroInfo(LoopInfo* L, bool& outOnStepped);

    // header phi (block `blk`, index `idx`) -> {init,+,step}<loop> or nullptr.
    const Scev* tryAddRecForPhi(CFGBlock* blk, int idx);

    // Degree-2 fallback for tryAddRecForPhi: an accumulator whose step is itself
    // an IV of the same loop (`acc = phi(init, acc + iv)`). Yields the AddRec
    // {init,+,{iv_init,+,iv_step}}, whose exit value is the triangular closed
    // form. Null for any other shape.
    const Scev* tryPolyAddRecForPhi(CFGBlock* header, int idx,
                                    CFGBlock* preheader, CFGBlock* latch);
};

// Analysis wrapper. Result owns the interned pool (shared_ptr, dropped on
// invalidate). Coarse whole-analysis invalidation: no kAffectedBy override, so
// it defaults to ChangeKind::All (dropped by any CFG/SSA change).
class ScalarEvolutionAnalysis : public Analysis<std::shared_ptr<ScalarEvolution>> {
public:
    const char* name() const override { return "ScalarEvolution"; }
    static std::vector<DependencyRunner> dependencies();
    std::shared_ptr<ScalarEvolution> runAnalysis(CFG& cfg, AnalysisManager& am) override;
};
