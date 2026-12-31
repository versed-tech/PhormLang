#pragma once

// ============================================================================
// Affine induction-variable recognizer (SCEV-lite)
// ============================================================================
//
// Structural, read-only recognition of the canonical rotated affine IV of a
// single natural loop: {IV phi, init, constant stride, containing loop, and
// the exit bound / trip when statically known}. This is the shared core the
// loop unroller (recognizeUnrollableLoop) and IndVarSimplify both consume, so
// there is exactly one recognizer -- no forked IV logic.
//
// It recognizes ONLY the IV shape (structure + phi + step + bound). It does
// NOT apply unroll-only transform preconditions (innermost-only, no-calls,
// multi-block-body, carried/exit-phi classification); those stay with the
// unroller layered on top of this result.
//
// Overflow: Phorm `int` is defined 2's-complement WRAP, not UB
// (scripts/selftests/unsigned_overflow_selftest.phorm). This recognizer only
// classifies the IV; any consumer that WIDENS a narrow IV must first prove the
// value range cannot overflow across the loop and that every live-out use still
// observes the narrow width. Never take LLVM's unconditional-widen path.

#include <inphorm/encoder_instruction.h>   // VReg, NO_REG
#include <inphorm/vreg_map.h>

#include <platphorm/thin_vector.h>

#include <transphorm/cfg/loop_shape.h>

#include <cstdint>
#include <vector>

struct CFG;   // defined as `struct` in cfg.h -- match the tag (C4099)
struct LoopInfo;
struct CFGBlock;
struct BasicBlock;
struct Instruction;
struct MentionIndex;
enum class Op : uint16_t;

// The ordered-comparison encoding shared by AffineIV::cmpKind (a loop CONTINUE
// test, `iv <cmp> bound`) and LoopIV::boundCmpKind (an EXIT test) -- same 0..3
// values, opposite polarity per field.
enum class OrderedCmp : int { Lt = 0, Le = 1, Gt = 2, Ge = 3 };

// Recognized canonical affine IV of a loop (all blocks belong to `loop`).
struct AffineIV : LoopShape {
    // Induction variable (canonical: constant step, test `i_next <cmp> bound`).
    int   ivPhiIdx    = -1;              // index of the IV phi within header->instructions
    VReg  ivPhiResult = NO_REG;          // the phi result (used in the work)
    VReg  ivInit      = NO_REG;          // phi input on the preheader edge
    VReg  ivStepped   = NO_REG;          // phi input on the latch (back) edge
    int   advanceIdx  = -1;              // index of the step instr within advance
    int64_t step      = 0;               // constant step: >0 ascending, <0 descending
    int   cmpKind     = 0;               // latch compare: 0=<  1=<=  2=>  3=>=
    bool  cmpSigned   = false;           // ... and the latch Jcc is a SIGNED ordered jump
    uint8_t cmpWidth  = 0;               // the latch CMP's width in bytes (0 = unset)
    // The latch branches `Jcc exit ; fall through to header` rather than the
    // canonical `Jcc header ; jmp exit`. A short-circuit loop condition
    // (`while (a && b)`) rotates into this shape (strfind's inner loop).
    // `cmpKind` above is ALREADY the negated (continue)
    // comparison, so a consumer that only reads cmpKind needs no change; one
    // that rewrites or reads the latch BRANCH itself does.
    bool  latchInverted = false;
    VReg  cmpLhs      = NO_REG;          // the compared induction value (latch CMP lhs)

    // Exit bound (the latch comparison RHS).
    VReg    boundReg     = NO_REG;    // the bound register, or NO_REG if a constant
    int64_t boundConst   = 0;         // constant bound (when boundReg == NO_REG)
    bool    boundIsConst = false;     // latch test is CMP_RI (inline immediate)
    bool    boundSignedInt = false;   // latch CMP is a 32-bit SIGNED compare (int bound)

    // Bound rematerialization chain: NON-EMPTY iff the bound is loop-INVARIANT
    // but its def lives INSIDE the loop (e.g. `inlen-1` materialized in the
    // rotated latch), so it does not dominate a pre-loop guard. In-loop defs in
    // dependency order (operands before users). Empty for a bound that already
    // dominates or a constant bound. A loop-VARIANT bound is REJECTED.
    std::vector<Instruction> boundRematChain;

    // Init classification (for full-unroll of compile-time-constant trips).
    int64_t initConst   = 0;
    bool    initIsConst = false;

    // Bound RESOLVED to a constant (materialized-literal case: `MOV_RI vN,8 ;
    // CMP_RR i_next,vN`). Distinct from boundIsConst (inline immediate only).
    int64_t boundResolvedConst   = 0;
    bool    boundResolvesToConst = false;
};

// "Is this vreg's first def (in block order) a MOV_RI, and of what?" -- the question
// analyzeAffineIV asks of its IV's init and bound -- for every vreg, from ONE scan.
// Answering it by scanning the function per question would make every per-loop
// analyzeAffineIV caller loops x function. Built once per sweep and valid for its
// length: entries hold values, not pointers, so moving instructions cannot stale them,
// and the sweeps that use it add definitions only under FRESH names. A vreg defined
// more than once, or minted after the build, is answered by the scan. The entry also records
// a value copy's source and a phi's inputs, so an init reaching the loop through them is
// resolved without a scan too.
struct ConstDefIndex {
    struct Entry {
        int defs = 0;
        bool isConst = false;
        int64_t imm = 0;
        bool fillsReg = false;   // the constant is the whole 64-bit register: full width, or >= 0
        VReg copySrc = NO_REG;
        bool bitCopy = false;    // copySrc through a full-width move across register classes
        bool isPhi = false;
        ThinVector<VReg> phiArgs;
    };
    explicit ConstDefIndex(CFG& cfg);
    // The facts of `v`'s one def; null when the build saw none or several.
    const Entry* onlyDef(VReg v) const;
    // Whether the build saw no def of `v`, a name the function had by then.
    bool undefinedAtBuild(VReg v) const;

    // By register number: one of the marks below, or kFirstFact + the position in `facts`.
    // Only a constant, a copy or a phi has facts, and most defs are none of them.
    static constexpr uint32_t kNoDef = 0, kSeveralDefs = 1, kPlainDef = 2, kFirstFact = 3;
    std::vector<uint32_t> defKind;
    std::vector<Entry> facts;
    size_t namesAtBuild = 0;   // one past the highest register number the function had then
    // Answering from a sweep's own mention index instead, kept current by the sweep's
    // edits: no build, and each question costs the blocks naming its vreg. For a sweep
    // asking about a few values per loop, which a whole-function build per loop would
    // make loops x function. `defKind` stays empty.
    explicit ConstDefIndex(const MentionIndex& mentions) : mentions(&mentions) {}
    const MentionIndex* mentions = nullptr;
};

// Recognize the canonical affine IV of loop `L`. Returns true and fills `out`
// iff `L` has the single-back-edge/single-preheader/single-latch-exit rotated
// shape with an IV phi controlling a CMP+Jcc latch and a constant step; returns
// false for any other shape (`out` unspecified). Read-only.
bool analyzeAffineIV(CFG& cfg, LoopInfo* L, AffineIV& out, const ConstDefIndex& constDefs);

// The trip of a loop whose IV runs by +1 from a constant to a constant bound under `<` or `<=`;
// -1 for any other loop.
int64_t constantTrip(const AffineIV& iv);

// The loop-CONTINUE Jcc, read off the real latch. The canonical rotated latch is
// `Jcc header ; jmp exit`, so the branch IS the continue predicate -- but a
// short-circuit loop condition rotates into the INVERTED form `Jcc exit ; jmp
// header` (AffineIV::latchInverted), where the continue predicate is the
// branch's inverse. Defaulting to JL when the conditional does not target the
// header is wrong twice over: it drops the final iteration of a `<=` loop (JLE
// continue) and it signs an UNSIGNED compare (JB continue). Returns
// OpRegistry::NOP when the latch carries no invertible conditional at all --
// a shape the caller must decline rather than guess at.
Op latchContinueJcc(const BasicBlock* latch, const BasicBlock* header);

// The latch's `cmp ivStepped, n` (or `, K`): the test a pass re-aims at a bound of its
// own or repeats ahead of the loop, and whose width every compare it synthesizes must
// share -- a 64-bit compare of 32-bit IV values orders a negative one above every
// positive one. nullptr unless there is exactly one, which the caller declines on.
// Through copies within L: the phi may carry `mov v23, v22` while the latch compares
// v22 (findIVPhi accepts the pair on the same grounds); both are one value.
const Instruction* latchIvCompare(LoopInfo* L, const BasicBlock* latch, VReg ivStepped);

// The ordered conditional jumps the IV recognizer accepts as a loop's exit test: the
// signed ones (JL/JLE/JG/JGE), and under `affine-iv-unsigned` the unsigned ones
// (JB/JBE/JA/JAE) -- orderedCmpKind and AffineIV::cmpSigned already read either. A
// POLICY, not a "is this a conditional jump" test: that is op_registry's isCondJumpOp.
// A caller that means "any Jcc" must use that one, or it silently skips an unsigned
// jump and no `size_t`-counted loop is recognized.
bool isRecognizedOrderedJump(Op op);

// Evaluate a Jcc whose CMP operands are both known constants, with the flags read
// as `a - b` the way CMP sets them. Writes `taken` and returns TRUE only for the
// forms this can decide; a form it does not model returns false, which is a
// DIFFERENT answer from "not taken" and has to stay that way -- a caller that
// folded a branch on a mis-read condition would invert control flow.
//
// ONE definition, shared by loop_unroll, fsm_thread and the constant-branch fold:
// two copies disagreeing means one pass folds a branch the other folds the other
// way, so the table lives here beside `isRecognizedOrderedJump`.
//
// Signed vs unsigned is the whole content: JL/JLE/JG/JGE read the operands signed,
// JB/JBE/JA/JAE unsigned, and JE/JNE agree either way.
//
// A SETcc reads the same condition, so it is decided here too: `taken` is the 1 it
// writes. A second table for it is how the two families would come to disagree.
bool evalConstJcc(Op op, int64_t a, int64_t b, bool& taken);

// `evalConstJcc` for flags a `size`-byte CMP set: each constant is first read at that
// width, extended the way `op` reads it (signed for JL/SETL and kin, unsigned
// otherwise). A 64-bit constant for a narrow operand -- a folded 32-bit `sub` lands
// 0xFFFFFFFE for -2 -- must not be compared as a 64-bit value: `3 < -2` read as
// `3 < 4294967294` folds a branch the wrong way. size 0 / 8 is the full width.
bool evalConstCmpJcc(Op op, int64_t a, int64_t b, uint8_t size, bool& taken);

// True iff `op` reads the flags as SIGNED (JL/JLE/JG/JGE) rather than unsigned
// (JB/JBE/JA/JAE). Used for the int32-bound proofs, and exported because deciding a constant compare at a NARROW width needs it -- the
// operands must be extended the way the jump is about to read them, and CMP itself
// carries no signedness to ask (IRGen deliberately leaves FLAG_SIGNED off it).
bool isSignedOrderedJump(Op op);

// The relation an ordered jump tests, as an OrderedCmp's number (0=< 1=<= 2=> 3=>=), or -1
// for a jump that is not ordered (JE/JNE etc.). Signed and unsigned share a number: the trip
// math works on the resolved constants, which are non-negative for a counted loop either way.
int orderedCmpKind(Op op);

// Follow MOV/COPY chains from `v` back to the value's origin, with def lookup
// scoped to `L` (single-def-in-loop). Thin loop-scoped wrapper over
// InstrAccess::traceCopyOrigin, the copy-follow shared with TCO / regalloc.
// Exported because a user variable's loop-carried value is ALWAYS copy-
// interposed here -- CopyElim runs at the END of the SSA pipeline, after the
// unroller -- so any pass reasoning about carried values before then must see
// through the copies or it sees nothing.
VReg resolveCopy(LoopInfo* L, VReg v);

// L's definitions indexed once: each register's one defining instruction in L (findDefInLoop's
// answer, nullptr where it has none or several), valid while L's instructions are unchanged. A
// scan that resolves every use of a loop calls findDefInLoop, a walk of the loop, per use and
// copy hop: the loop vectorizer's partial-sum check took 2.0 s of blas.sgemv's planning that way
// (341 sums, 2026-11-19).
struct LoopDefIndex {
    VRegMap<const Instruction*> def;
    explicit LoopDefIndex(LoopInfo* L);
    const Instruction* find(VReg v) const;
};

// resolveCopy over an index of L's definitions: the same origin, each def a lookup.
VReg resolveCopy(const LoopDefIndex& defs, VReg v);

// ---- Phi-centric affine recognition (shared core; used by IndVarSimplify) ----
//
// analyzeAffineIV above is LATCH-centric: it only finds the IV whose bound test
// sits in the latch (what unroll/reverse need). A data-dependent-exit loop -- a
// substring search `while (j<n && h[i+j]==n[j])` -- carries an affine IV `j`
// whose bound test lives in a NON-latch exit block, so the latch matcher misses
// it. classifyAffinePhi is the phi+step core BOTH recognizers share (no fork).

// The affine shape of one header phi: init (preheader edge), stepped (back edge,
// == phiResult + step through copies), and the constant step + its site.
struct AffineStep {
    VReg      init       = NO_REG;
    VReg      stepped    = NO_REG;
    CFGBlock* advance    = nullptr;
    int       advanceIdx = -1;
    int64_t   step       = 0;
};

// Classify the header phi at `phiIdx` as an affine IV of loop `L` (rotated form:
// single `preheader`, single `latch`). Returns true + fills `out` iff the phi's
// back-edge value resolves to `phiResult + const`. `threadExt` also threads a
// 32->64 MOVX in the IV cycle (a narrow IV carried as a widened value) -- true for
// IndVars; false for unroll's `analyzeAffineIV` (keeps it byte-identical). Read-only.
// fnName: the enclosing function, only for the PHORM_UNROLL_RECOGNIZE [CLASSIFY]
// trace so it can be narrowed by PHORM_CFG_DEBUG_FN and attributed in a multi-fn
// compile ("?" when unknown). Not used for analysis.
bool classifyAffinePhi(LoopInfo* L, CFGBlock* header, CFGBlock* preheader,
                       CFGBlock* latch, int phiIdx, bool threadExt,
                       const char* fnName, AffineStep& out);

// Is the header phi at `phiIdx` a loop-INVARIANT CARRY -- `p = phi(init, ext(p))`,
// where one incoming edge re-extends/copies the phi back to itself and the other
// is a loop-invariant value? Such a phi does not evolve in `L`: it carries an outer
// value through an inner loop, merely re-extended each iteration. Returns true +
// sets `outSource` to the carried (non-self) input, so SCEV can give the phi that
// value's evolution instead of Unknown (keeping an outer IV carried through an inner
// loop a recognizable AddRec). Read-only. Cf. the nested `for i { for j { int(i) } }`
// shape where `i` is re-sign-extended per inner iteration.
bool phiIsInvariantCarry(LoopInfo* L, CFGBlock* header, int phiIdx, VReg& outSource);

// One affine IV found by the phi-centric collector. Loose by design: valid for
// data-dependent-exit loops where the bound test is not in the latch.
struct LoopIV {
    LoopInfo* loop        = nullptr;
    CFGBlock* header      = nullptr;
    int       phiIdx      = -1;
    VReg      phiResult   = NO_REG;
    VReg      init        = NO_REG;
    VReg      stepped     = NO_REG;
    CFGBlock* advance     = nullptr;
    int       advanceIdx  = -1;
    int64_t   step        = 0;

    // Bound from an exit test `cmp (phiResult|stepped), <bound>` in ANY loop
    // block whose ordered Jcc leaves the loop. `boundSignedInt` marks a 32-bit
    // SIGNED compare (an `int`-typed bound) -- what the no-overflow proof needs.
    bool      hasBound       = false;
    bool      boundOnStepped = false;
    int       boundCmpKind   = 0;      // 0<  1<=  2>  3>=
    VReg      boundReg       = NO_REG; // NO_REG => constant bound
    int64_t   boundConst     = 0;
    bool      boundSignedInt = false;
    // The bound compare's width and whether its exit Jcc is signed. boundSignedInt
    // is the 4-byte case of these; a proof about the 8-byte case needs both.
    int       boundCmpSize   = 0;
    bool      boundSigned    = false;
    CFGBlock* exitingBlock   = nullptr;// the loop block whose ordered Jcc (on this
                                       // IV vs the bound) LEAVES the loop -- the
                                       // counted exit. Its out-of-loop successor is
                                       // the merge the exit-value rewrite targets.
                                       // Null if no bound.

    // EQUALITY exit: `iv == K` leaves the loop (LLVM's howFarToZero shape). Kept
    // in fields of its own rather than folded into hasBound/boundCmpKind above,
    // because those feed the ordered no-wrap proofs and the exit-value phi rewrite,
    // which are only meaningful for a </<=/>/>= test. Nothing that reads the
    // ordered bound sees these.
    //
    // A `while (n != 0)` loop is NOT ordered-counted -- it terminates by hitting K
    // exactly -- so this is the only shape that gives it a backedge count. Sound
    // only for a UNIT step, which visits every value of the type and therefore
    // always reaches K under Phorm's defined wrap; a non-unit step can step over K
    // and run forever, so the recognizer rejects it.
    bool      hasEqExit      = false;
    bool      eqOnStepped    = false;  // the CMP is on the stepped value, not the phi
    VReg      eqBoundReg     = NO_REG; // NO_REG => constant K in eqBoundConst
    int64_t   eqBoundConst   = 0;
    uint8_t   eqCmpSize      = 0;      // CMP operand width in bytes (the IV's width)
    CFGBlock* eqExitingBlock = nullptr;
};

// Collect every affine IV of loop `L` (phi-centric; independent of counted-loop
// structure). Requires a single preheader + single back-edge (rotated form).
// Returns true iff at least one affine IV was found. Read-only.
bool collectAffineIVs(CFG& cfg, LoopInfo* L, std::vector<LoopIV>& out);

// A block-terminating `cmp X, K ; je/jne -> T` equality test, decoded into the
// compared operands plus WHICH SUCCESSOR each answer runs. Resolving the two
// targets is the fiddly half -- the taken side is the Jcc's own target, the other
// side is the block's remaining successor, and JE and JNE swap which is which --
// so both the in-loop exit search and the preheader-guard proof read it through
// here rather than each re-deriving the polarity.
struct EqualityBranch {
    VReg      lhs      = NO_REG;   // the compared value, as written (un-resolved)
    VReg      rhsReg   = NO_REG;   // NO_REG => the constant K in rhsConst
    int64_t   rhsConst = 0;
    uint8_t   cmpSize  = 0;        // CMP operand width in bytes
    CFGBlock* equalTarget    = nullptr;   // runs when lhs == K
    CFGBlock* notEqualTarget = nullptr;   // runs when lhs != K
};

// Decode `B`'s equality branch, if it has one: the first JE/JNE preceded
// immediately by a CMP, in a block with exactly two distinct successors. False
// (and `out` left untouched) for any other block. Read-only.
bool findEqualityBranch(CFGBlock* B, EqualityBranch& out);
