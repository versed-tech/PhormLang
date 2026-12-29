#pragma once

// ============================================================================
// Loop-Invariant Code Motion (LICM) for IRGen2 Register-Based IR
// ============================================================================
//
// Moves computations that don't change inside a loop to the loop's preheader.
//
// A computation is loop-invariant if:
// 1. It's a pure computation (no side effects, no memory access)
// 2. All operands are:
//    - Immediates/constants, OR
//    - Defined outside the loop, OR
//    - Defined by a loop-invariant instruction
//
// Dependencies: ReachabilityAnalysis, DominanceAnalysis, LoopAnalysis

#include <inphorm/vreg_map.h>

#include <platphorm/flat_map.h>

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>


// MemorySSA drives load-hoist safety (cfg/analyses/memory_ssa.h).
struct MemorySSAResult;
struct MemoryLocation;
struct MemoryAccess;
struct KeptLiveness;

// The liveness LICM's pressure gate reads, kept across hoists (see loopPressure in
// licm.cpp): the kept block rows (null until the first pressure question), and the
// blocks whose liveness a hoist has changed since they were last solved.
struct LicmGateLiveness {
    std::shared_ptr<KeptLiveness> kept;
    FlatSet<size_t> dirty;   // CFGBlock ids
};

struct MentionIndex;
class VRegMinter;

// LICM's def questions -- a vreg's FIRST def in a reachable block (the IR may
// reassign; the remat gate reads the first) and how many it has -- answered from a
// MentionIndex the pass keeps current across its loops, and memoized until a loop
// modifies the IR. Rebuilding both maps after every modifying loop made the pass
// loops x function. Under PHORM_VERIFY each answer is checked against the maps.
struct LicmDefs {
    struct Facts { const Instruction* first = nullptr; int count = 0; };
    MentionIndex& mentions;
    CFG& cfg;
    VRegMap<Facts> memo;
    VRegMap<const Instruction*> oracleFirst;   // PHORM_VERIFY only
    VRegMap<int> oracleCount;
    bool oracleBuilt = false;

    LicmDefs(MentionIndex& m, CFG& c) : mentions(m), cfg(c) {}
    Facts of(VReg v);
    const Instruction* first(VReg v) { return of(v).first; }
    int count(VReg v) { return of(v).count; }
    // After a loop modified the IR: note what it may have written and drop the memo.
    void afterModifiedLoop(LoopInfo* loop);
};

// An op that may run where the source did not run it: pure, cannot trap, and not one
// of the moves whose hoisting exposed codegen bugs (the definition lists each). Shared
// with SSA CFG simplify's common-code hoist, which speculates past a skipped op.
bool isSpeculativeHoistOp(Op op);

// A register-only op writing an XMM register: pure, and none traps (FP exceptions are masked,
// and there is no vector integer divide), as LLVM's isSafeToSpeculativelyExecute holds for FP.
bool isTrapFreeXmmOp(Op op);

// Why an instruction may, or may not, run once in its loop's preheader: isSafeToHoist's verdict,
// named so LICM's DECLINE trace says which rule refused it.
enum class HoistSafety : uint8_t {
    ValueAddressLea,   // an address LEA over virtual registers: plain arithmetic
    Speculative,       // pure and cannot trap (isSpeculativeHoistOp)
    TrapFreeVector,    // an XMM op that cannot trap, where no op of the function stays legacy-SSE
    PureCall,          // a pure, always-terminating call (licm-speculate-pure-calls)
    InHeader,          // in the header, which runs on every iteration that reaches an exit
    DominatesExits,    // its block dominates every exiting block
    FrameLea,          // refused: a frame / stack address LEA (the codegen exclusion)
    Move,              // refused: a move, copy or constant (the codegen exclusion)
    MissesAnExit,      // refused: not speculatable, and an exiting block it does not dominate
};
const char* hoistSafetyName(HoistSafety s);
bool hoistSafetyAllows(HoistSafety s);

// A vector kept in a register across its loop is written back at the loop's exits, which only the
// loop may enter (doPromote); a loop and its versioned or scalar copy leave into one block. Gives
// each loop of `headers` that stores a plain vector a block of its own on every such exit edge.
// Whether it changed the graph. Nothing under `licm-vector-memory=0`.
bool dedicateVectorLoopExits(CFG& cfg, AnalysisManager& am, const FlatSet<const BasicBlock*>& headers);

class LoopInvariantCodeMotion : public TransformBase {
public:
    const char* name() const override { return "LICM"; }
    // Hoists within existing structure (no preheader creation / edge change).
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;

    size_t hoistedCount_ = 0;
    // Store promotion introduces PHIs and requires a later SSA exit pass.
    bool allowStorePromotion = true;
    LicmGateLiveness gateLive_;
    // The run's def index (see LicmDefs); an edit reaching outside its loop's blocks,
    // predecessors and successors notes what it wrote here.
    MentionIndex* mentions_ = nullptr;
    // The run's ONE minter (vreg_minter.h: one per pass). A minter built per loop
    // rescanned the whole IR for its seed each time -- loops x function.
    VRegMinter* minter_ = nullptr;
    // The stack objects a destructor will read (collectCleanupObjects), for the run: made
    // at the first local-slot candidate and kept for every loop, since neither a hoist
    // (which moves instructions) nor a promotion (which stores a fresh scalar, never an
    // owned call result) changes the set. Rescanned per loop it was loops x function.
    // PHORM_VERIFY recomputes it at each reuse.
    std::optional<std::vector<std::pair<int64_t, int64_t>>>* cleanupObjects_ = nullptr;
    // Whether isSafeToHoist may speculate a vector op this run: only where no op of the
    // function stays legacy-SSE (ymm_legacy.h), set per run.
    bool speculateVectorOps_ = false;
    // Vector loads and stores move as scalar ones do (licm-vector-memory), on the same condition.
    bool vectorMemory_ = false;

    bool processLoop(CFG& cfg, LoopInfo* loop, AnalysisManager& am, LicmDefs& defs);
    // `selfWidenOnly` holds the vregs whose ONLY definitions inside the loop are
    // IN-PLACE SELF-WIDENS (`movx vX, vX`). Those are invariant here -- the
    // value arrives from outside and a self-widen is idempotent -- but they must
    // still appear in `defs`, so they need a set of their own rather than an
    // exclusion. See collectLoopDefinitions.
    void collectLoopDefinitions(LoopInfo* loop, VRegSet& defs,
                                VRegSet& multiDefs, VRegSet& selfWidenOnly);
    // `invariantDefSite` is where each vreg of `invariantDefSet` is defined in the loop.
    bool isLoopInvariant(const Instruction& instr, const Function& fn, LoopInfo* loop,
                         const VRegSet& loopDefs,
                         const VRegSet& multiDefs,
                         const VRegSet& selfWidenOnly,
                         const VRegSet& invariantDefSet,
                         const VRegMap<std::pair<const CFGBlock*, size_t>>& invariantDefSite,
                         CFGBlock* preheader,
                         const MemorySSAResult& mssa,
                         const CFGBlock* useBlock, size_t useIdx);
    bool isSafeToHoist(CFGBlock* block, LoopInfo* loop, const Instruction& instr);
    // The verdict with its reason; `undominatedExit` is set for MissesAnExit, else null.
    HoistSafety hoistSafety(CFGBlock* block, LoopInfo* loop, const Instruction& instr,
                            CFGBlock*& undominatedExit);
    // licm-hoist-inplace-chains: move each whole "copy, then modify in place" chain
    // with loop-external inputs into its loop's preheader. Returns the count.
    size_t rewriteInPlaceChains(CFG& cfg);

    // Scalar-promote a loop-invariant memory location accessed every iteration
    // (the accumulator `for i: acc[0] += a[i]`). Reuses processLoop's loopDefs / mssa.
    // Recognizes promotable locations and drives doPromote.
    bool promoteLoopStores(CFG& cfg, LoopInfo* loop,
                           const VRegSet& loopDefs, const MemorySSAResult& mssa,
                           AnalysisManager& am);

    // Promote one location: rewrite its in-loop load/store to a scalar `s`, load
    // `p` once at NCD(header, exits) -- the point dominating both the loop and any
    // 0-iteration skip -- store `s` back at every exit, then SSA-reconstruct `s`
    // through the shared placePhisAtIDF / renameDominatorTree updater (the same
    // machinery SsaConstructor and BeladyRename use, scoped to `s`). Handles GPR
    // (MOV_RM/MOV_MR) and scalar FP (MOVSD/MOVSS) locations; for an FP value the
    // scalar `s` is registered XMM so the colorer + COPY lowering treat it as XMM.
    bool doPromote(CFG& cfg, LoopInfo* loop,
                   const MemoryLocation& p,
                   const std::vector<const MemoryAccess*>& accs,
                   const MemorySSAResult& mssa, std::optional<MentionIndex>& mentions);
};

