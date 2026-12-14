#pragma once

// ============================================================================
// Register Allocator for IRGen (Linear Scan with Homespace Spilling)
// ============================================================================
//
// This pass assigns physical registers to virtual registers using linear scan.
// Based on research from LLVM, LuaJIT, and V8 Maglev.
//
// Algorithm:
// 1. Build live intervals for all virtual registers
// 2. Mark intervals that cross call sites
// 3. Linear scan allocation with caller-saved vs callee-saved selection
// 4. Spill to homespace or stack when registers exhausted
// 5. Rewrite instructions with physical register assignments
// 6. Insert explicit MOV_RM (reload) and MOV_MR (spill) for spilled values
//
// Windows x64 register usage:
// - Caller-saved (volatile): RAX, RCX, RDX, R8-R11
// - Callee-saved (non-volatile): RBX, RBP, RSI, RDI, R12-R15
// - Parameters: RCX, RDX, R8, R9
// - Return: RAX
//
// Homespace (shadow space):
// - 32 bytes allocated by caller for callee's use
// - [RBP+16] to [RBP+40] for params 0-3 (callee's view, assuming frame pointer)
// - Can spill parameters here for register pressure relief

#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg.h>   // kFileSpan

#include <transphorm/bump_arena.h>              // BumpArena / BumpAlloc (per-function scratch)
#include <transphorm/execution_context.h>
#include <transphorm/ir_access.h>                 // InstrAccess::isXmmVirtual (forwarded below)

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>

#include <vector>
#include <algorithm>
#include <array>
#include <unordered_set>


// ============================================================================
// Register Classification Helpers
// ============================================================================
//
// The reg-class predicates live with the things they describe, not in this
// allocator's private header, and callers use them directly:
//   x64::isVirtualReg / x64::isPhysicalReg  (x64_regs.h -- pure numbering)
//   InstrAccess::isXmmVirtual / isGprVirtual (ir_access.h -- needs the Function)

// ============================================================================
// Allocation Hints for Copy Coalescing
// ============================================================================

enum class HintKind : uint8_t {
    SPECIFIC_REG,      // Prefer a specific physical register (for COPY coalescing)
    REQUIRED_REG,      // MUST use this physical register (x86 constraint, e.g. shift count -> RCX)
    CALLER_SAVED,      // Prefer any caller-saved register (not crossing call)
    CALLEE_SAVED,      // Prefer any callee-saved register (crossing call)
    CALLER_SCRATCH,    // Prefer R10/R11 (scratch, not used for params/return)
    HOMESPACE_SLOT,    // Can spill to homespace (params 0-3 only)
};

struct AllocationHint {
    HintKind kind;
    VReg reg = NO_REG;     // For SPECIFIC_REG / REQUIRED_REG: which physical register
    int8_t slot = -1;      // For HOMESPACE_SLOT: which slot (0-3)
    int8_t priority = 0;   // Higher = try first

    static AllocationHint specificReg(VReg reg, int8_t priority) {
        return {HintKind::SPECIFIC_REG, reg, -1, priority};
    }
    static AllocationHint requiredReg(VReg reg) {
        return {HintKind::REQUIRED_REG, reg, -1, 100};  // Highest priority
    }
    static AllocationHint callerSaved(int8_t priority) {
        return {HintKind::CALLER_SAVED, NO_REG, -1, priority};
    }
    static AllocationHint calleeSaved(int8_t priority) {
        return {HintKind::CALLEE_SAVED, NO_REG, -1, priority};
    }
    static AllocationHint callerScratch(int8_t priority) {
        return {HintKind::CALLER_SCRATCH, NO_REG, -1, priority};
    }
    static AllocationHint homespaceSlot(int8_t slot, int8_t priority) {
        return {HintKind::HOMESPACE_SLOT, NO_REG, slot, priority};
    }
};

// Live interval for a virtual register
struct LiveInterval {
    VReg virtReg;           // Virtual register number
    size_t start;              // First definition (instruction index)
    size_t end;                // Last use (instruction index)
    bool crossesCall;          // True if interval spans a CALL instruction
    bool crossesDiv;           // True if interval spans an IDIV/DIV (RDX clobbered)
    bool crossesShift;         // True if interval spans a SHL/SHR/SAR _RR (RCX clobbered by emitter's `mov rcx, <rs1>`)
    // Hard per-operand GPR forbids: the physregs this vreg may NOT take, folded
    // from the instruction table's operandConstraints during
    // buildIntervals. Distinct from the crosses* flags (those are about spanning
    // a clobber SITE); this is an operand-slot forbid on the vreg itself -- e.g.
    // a variable-count shift's rd/rs1 can't be RCX (the emitter's `mov rcx,count`
    // would clobber the value before the shift reads it). Empty for the common vreg.
    PhysRegSet forbiddenGpr{};
    int paramIndex;         // Parameter index if this is a param (-1 otherwise)

    // Allocation hints (sorted by priority, highest first). Arena-backed: the
    // per-vreg hints vector is the highest-count allocation in the allocator, so
    // it bumps from the per-function scratch arena (constructed via the 4-arg ctor
    // below) instead of the global heap. HasFallback=true so the default ctor still
    // works (operator new) for any stray default-constructed interval.
    std::vector<AllocationHint, BumpAlloc<AllocationHint>> hints;

    // Allocation result
    VReg physReg = NO_REG;     // Physical register (NO_REG if spilled)
    int32_t spillSlot = 0;     // Stack offset if spilled (negative from FP, or positive for homespace)
    bool spillToHomespace;     // True if using homespace slot

    // Register coalescing: when MOV_RR vrd, vrs1 has both vregs dying / starting
    // at the same point, vrd's interval is folded into vrs1's. The dead one is
    // marked `merged = true` and `mergedInto` records the surviving interval
    // index — virtToInterval_ for the absorbed vreg is also redirected. The
    // linear scan skips merged intervals; the rewrite step then substitutes
    // both vregs with the same physical register, leaving a `MOV_RR phys, phys`
    // that copy-elim deletes.
    bool merged = false;
    VReg mergedInto = NO_REG;  // surviving interval's vreg (sort-stable)

    LiveInterval(VReg vr, size_t s, size_t e)
        : virtReg(vr), start(s), end(e), crossesCall(false), crossesDiv(false),
          crossesShift(false), paramIndex(-1), spillSlot(0),
          spillToHomespace(false) {}

    // Arena ctor: hints bump from `arena` (per-function scratch). Used by the
    // interval builders' emplace_back so every interval's hints avoid the heap.
    LiveInterval(VReg vr, size_t s, size_t e, BumpArena& arena)
        : virtReg(vr), start(s), end(e), crossesCall(false), crossesDiv(false),
          crossesShift(false), paramIndex(-1), hints(BumpAlloc<AllocationHint>{arena}),
          spillSlot(0), spillToHomespace(false) {}

    void addHint(AllocationHint hint) {
        hints.push_back(hint);
        // Keep sorted by priority (descending)
        std::sort(hints.begin(), hints.end(),
            [](const AllocationHint& a, const AllocationHint& b) {
                return a.priority > b.priority;
            });
    }
};

// Arena-backed scratch container aliases (per-function; storage bump-allocated
// from AnalysisManager::scratch(), reclaimed in bulk when the per-function arena
// dies). Mirrors the SSA interference-graph's use of am.scratch() -- kills the
// global-allocator churn that inflates the legacy allocator's CPU under parallel
// compile (fresh RegisterAllocator + fresh containers per function per worker).
template<class K, class V>
using ArenaHashMap = std::unordered_map<K, V, std::hash<K>, std::equal_to<K>,
                                        BumpAlloc<std::pair<const K, V>>>;
template<class T>
using ArenaHashSet = std::unordered_set<T, std::hash<T>, std::equal_to<T>,
                                        BumpAlloc<T>>;
template<class T>
using ArenaVec = std::vector<T, BumpAlloc<T>>;

class RegisterAllocator : public TransformBase {
public:
    const char* name() const override { return "RegAlloc"; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;

private:
    Function* func_ = nullptr;
    // Per-function scratch, arena-backed (bump from AnalysisManager::scratch(); see
    // scratch_ below). Reconstructed bound to the arena at run() top.
    ArenaVec<LiveInterval> intervals_;
    ArenaVec<size_t> callSites_;
    ArenaVec<size_t> divSites_;     // Instruction positions of IDIV/IMOD/UDIV/UMOD (RDX clobbered)
    ArenaVec<VReg> divDivisorVRegs_; // rs1 vreg of each div site — must NOT be allocated to RDX (the JIT emitter zeroes RDX between loading the divisor and DIV, see jit_emitter.cpp's IDIV/UDIV path)
    ArenaVec<size_t> shiftSites_;   // Instruction positions of SHL_RR/SHR_RR/SAR_RR (RCX clobbered by the emitter's materialise-into-CL move when rs1 wasn't allocated to RCX)
    // physDefPoints_[R.num()] = instruction indices where physical register R is an EXPLICIT
    // def, indexed by register number (GPRs and vector registers alike). For a GPR: the
    // `COPY RCX<-v` / `MOV RDX<-imm` arg-marshaling instructions cc_lowering inserts at call
    // sites, and an #asm block's pins and writes. For a vector register: the registers an
    // #asm block writes or pins (the XMM pass knew calls only, so a double live across a
    // block that clobbers it kept a register the block overwrote). A virtual interval that
    // spans such a point can't be allocated R (the instruction overwrites R). The
    // crossesCall/Div/Shift flags cover the *implicit* clobber points; this covers the
    // explicit ones.
    std::array<ArenaVec<size_t>, kVecBase + kFileSpan> physDefPoints_;
    // incomingHeldUntil_[R.num()] = the last instruction index at which the entry block reads
    // the value physical register R arrived with (a parameter), before anything writes R; 0
    // if it reads none. A value defined before that point cannot take R: its def would
    // overwrite the parameter before its copy reads it. (SysV passes eight doubles and six
    // integers in registers, so four unused parameters' copies landed on the fifth's xmm4.)
    std::array<size_t, kVecBase + kFileSpan> incomingHeldUntil_;
    // The registers held at the scan position, both files (the GPR scan and the XMM scan
    // each touch only their own).
    PhysRegSet allocated_;
    std::array<bool, 4> homespaceUsed_;  // 4 parameter slots
    int32_t nextSpillSlot_ = 0;
    // The frame's 8-byte spill slots, each with the end of the latest interval spilled
    // there. A slot takes an interval that starts after that end, so the intervals sharing
    // a slot are disjoint whatever order they are spilled in (an evicted interval started
    // before the scan position; the XMM scan runs after the GPR scan).
    struct SpillSlot { int32_t offset; size_t lastEnd; };
    ArenaVec<SpillSlot> spillSlots_;
    bool modified_ = false;

    // Per-function scratch arena (borrowed from AnalysisManager::scratch(), set at
    // run() top). All the arena-backed maps/sets below bump from it; it dies with
    // the per-function AnalysisManager, reclaiming everything in one shot.
    BumpArena* scratch_ = nullptr;
    template<class K, class V> ArenaHashMap<K, V> arenaMap() {
        return ArenaHashMap<K, V>(0, std::hash<K>{}, std::equal_to<K>{},
                                  BumpAlloc<std::pair<const K, V>>{*scratch_});
    }
    template<class T> ArenaHashSet<T> arenaSet() {
        return ArenaHashSet<T>(0, std::hash<T>{}, std::equal_to<T>{},
                               BumpAlloc<T>{*scratch_});
    }
    template<class T> ArenaVec<T> arenaVec() {
        return ArenaVec<T>(BumpAlloc<T>{*scratch_});
    }

    // Map from virtual register to interval index
    ArenaHashMap<VReg, size_t> virtToInterval_;

    // Reverse-post-order block list, computed once per run() and shared by every
    // interval builder / loop-extend / coalesce pass. Valid until
    // rewriteInstructions rebuilds block bodies.
    std::vector<CFGBlock*> rpo_;   // 1 alloc/fn -- not worth arena friction (assigned from cfg.reversePostOrder())

    // XMM register allocation (separate from GPR)
    ArenaVec<LiveInterval> xmmIntervals_;
    ArenaHashMap<VReg, size_t> xmmVirtToInterval_;

    // Homespace offsets for parameters (from RBP, callee's view)
    // Windows x64: RCX home at [RBP+16], RDX at [RBP+24], R8 at [RBP+32], R9 at [RBP+40]
    static constexpr int32_t HOMESPACE_BASE = 16;  // First homespace slot offset from RBP
    static constexpr int32_t HOMESPACE_SLOT_SIZE = 8;

    // XMM scratch registers: use x64::x64::XMM_SCRATCH1 / x64::x64::XMM_SCRATCH2

    // The callee-saved registers this function uses, both files (saved in the prologue,
    // restored in the epilogue)
    PhysRegSet usedCalleeSaved_;
    // Record `reg` in usedCalleeSaved_ when the ABI makes it callee-saved.
    void noteIfCalleeSaved(VReg reg);

    // True iff physical register `reg` (either file) cannot hold `itv`: some instruction
    // strictly inside `(itv.start, itv.end)` explicitly writes it, or `itv` starts while
    // `reg` still holds an incoming value the entry block reads later (incomingHeldUntil_).
    bool isClobberedInside(VReg reg, const LiveInterval& itv) const;
    // Fills incomingHeldUntil_ from the entry block.
    void markIncomingHolds();
    // The interval of a GPR virtual, or null: a physical register, an XMM virtual (those stay
    // virtual) or a vreg with no interval.
    const LiveInterval* gprIntervalOf(VReg r);

    // Phase 1: Build Live Intervals
    void buildIntervals(CFG& cfg);
    void updateInterval(VReg virtReg, size_t instrIdx, bool isDef);
    // Extend `ivs` (intervals_ or xmmIntervals_; `cls` names the class in traces) so a
    // value live across a loop survives every iteration.
    void extendIntervalsForLoops(CFG& cfg, ArenaVec<LiveInterval>& ivs, const char* cls);

    // A natural loop's instruction-index span + the back-edge tail block (whose
    // liveOut set marks the loop-carried vregs).
    struct LoopInfo { size_t start; size_t end; CFGBlock* tail = nullptr; };
    // RPO back-edge loop detection for extendIntervalsForLoops. Unreachable blocks fall
    // out via the rpoIndex membership test (they are absent from rpo_).
    std::vector<LoopInfo> detectLoops(CFG& cfg);

    // Phase 2: Mark Call-Crossing Intervals
    void markCallCrossings();
    void markShiftCrossings();

    // Phase 2b: Mark Div-Crossing Intervals (RDX clobbered by IDIV/DIV)
    void markDivCrossings();

    // Mark XMM intervals that cross call sites
    void markXmmCallCrossings();

    // Phase 3: Identify Parameter Intervals
    void identifyParameters();

    // Home incoming register parameters that got spilled: store the arriving
    // param register (RCX/RDX/R8/R9) into its spill slot at function entry.
    // Without this a later reload of a spilled param reads an uninitialized
    // slot (e.g. a garbage pointer base -> crash). The SSA allocator records
    // spilled params in func->spilledParamSlots for cc_lowering to home, but
    // on the legacy path cc_lowering runs BEFORE regalloc (pre-SSA) and can't
    // know the spill decision, so the legacy allocator emits the store itself.
    void homeSpilledParams(CFG& cfg);

    // Correctness verifier (PHORM_VERIFY). The SSA path has recon_equiv; the
    // legacy path had NO equivalent check -- this is that gap. Validates, over the
    // final coloured intervals, the ABI-clobber + per-operand-forbid invariants
    // using the SHARED classifiers (inphorm::implicitDefs clobber masks +
    // operandConstraints forbid masks), never hand op-lists. Throws on the first
    // violation with a renderInstr / fn-name diagnostic. No-op unless kVerify.
    void verifyLegacyAllocation(CFG& cfg);
    void verifyLegacyXmmAllocation(CFG& cfg);

    // Phase 3.5: Coalesce MOV_RR pairs whose source is dying. Merges the
    // dest's interval into the source's so both end up in the same physical
    // register; the resulting `MOV_RR phys, phys` is dropped by copy-elim.
    void coalesceMovRR(CFG& cfg);

    // Phase 4: Collect Allocation Hints (for Copy Coalescing)
    void collectHints(CFG& cfg);

    // Phase 5: Linear Scan Allocation
    void linearScan();
    void expireOldIntervals(std::vector<size_t>& active, size_t currentStart);
    // Each returns a free physical register of its kind, or NO_REG.
    VReg tryAllocCalleeSaved();
    VReg tryAllocCallerSaved();
    VReg tryAllocCallerScratch();
    VReg tryAllocAny();
    VReg tryAllocWithHints(LiveInterval& interval);
    void spillInterval(LiveInterval& interval);
    void spillXmmInterval(LiveInterval& interval);
    int32_t takeSpillSlot(const LiveInterval& interval);

    // Phase 6: Rewrite Instructions and Insert Spill Code
    void rewriteInstructions(CFG& cfg);
    void rewriteBlock(CFGBlock* block);

    // XMM Register Allocation (Phases 7-9)
    void buildXmmIntervals(CFG& cfg);
    void updateXmmInterval(VReg virtReg, size_t instrIdx, bool isDef);
    VReg tryAllocXmmCalleeSaved();
    VReg tryAllocXmmAny();
    void linearScanXmm();
    void rewriteXmmInstructions(CFG& cfg);
    // {register, spill slot} for an XMM operand: its allocated register, NO_REG and its slot
    // when spilled, and `reg` itself when it is not an XMM virtual with an interval (it keeps
    // its name in the rewrite).
    std::pair<VReg, int32_t> resolveXmm(VReg reg);
    void rewriteXmmBlock(CFGBlock* block);

    // Phase 9.5: Scan for physical callee-saved registers in IR -- XMM
    // operands, and every register an #asm block writes (either class)
    void scanPhysicalCalleeSaved(CFG& cfg);

    // Phase 10: Emit Callee-Saved Prologue/Epilogue
    void emitCalleeSavedPrologueEpilogue(CFG& cfg);

    // Phase 11: Finalize stack frame layout (add shadow + outgoing-args
    // space on top of locals/spills/saves, align to 16, re-patch the
    // prologue's SUB_RI / LEA_R / ALLOC_LOCALS).
    void finalizeStackSize(CFG& cfg);
    void clearUnallocatedCallResults(CFG& cfg);
};

