#pragma once

// ============================================================================
// Drop Elaboration Transform for IRGen
// ============================================================================
//
// Inserts DROP instructions at scope exit for owned allocations.
// Uses SCOPE_BEGIN/SCOPE_END markers from IRGen to track lexical scopes.
//
// Key insight: Each allocation belongs to exactly one scope (where it was created).
// When that scope ends (SCOPE_END), we insert DROPs for unconsumed allocations.
//
// Scope markers are emitted by IRGen:
// - pushScope() emits SCOPE_BEGIN with unique scope ID
// - popScope() emits SCOPE_END with matching scope ID
// - break/continue emit SCOPE_END for exited scopes before jumping
// - return emits SCOPE_END for all active scopes
//
// Ownership is CONSUMED (no DROP needed) when:
// 1. Value is passed to a consuming function (print, etc.)
// 2. Value is stored to HEAP memory (MOV_MR to heap address)
// 3. Value is returned from function (caller takes ownership)
// 4. Value is explicitly dropped (inline DROP instruction)
//
// This approach is similar to Rust MIR's StorageLive/StorageDead markers.

#include <inphorm/ir_ops.h>
#include <inphorm/x64_regs.h>

#include <transphorm/callable_registry.h>
#include <transphorm/ir_core.h>    // Function::SuspendPoint
#include <transphorm/ir_instruction.h>
#include <transphorm/type_registry.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/escape.h>
#include <transphorm/cfg/analyses/liveness.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>

#include <vector>
#include <unordered_set>
#include <unordered_map>

class VRegMinter;
struct ZeroInitIndex;


// Where an allocation is stored - determines how to emit DROP
enum class StorageKind {
    REGISTER,       // Only in register (e.g., handle IDs for coroutines) - use register directly
    STACK_VALUE,    // 8-byte pointer stored to stack (arrays, etc.) - LOAD from stack, then DROP
    STACK_INLINE,   // 16+ byte value stored inline on stack (closures, structs) - LEA of stack slot, then DROP
};

// Tracks a value allocation with unique ID (SSA-style)
struct TrackedAllocation {
    int allocId;                      // Unique allocation ID (like SSA value number)
    VReg defReg = NO_REG;             // Register where value was originally defined
    TypeInfo::ConstPointer type;      // Type of the value (for type ID lookup)
    bool dataOnHeap;                  // True if data contains heap pointers needing cleanup
    CFGBlock* defBlock;               // Block where allocation occurs
    size_t defIndex;                  // Instruction index within block
    int64_t scopeId = -1;             // Scope where allocation was made (-1 if unknown)

    // Stack storage tracking
    StorageKind storage = StorageKind::REGISTER;  // Where the value lives
    int32_t stackOffset = 0;          // Offset from RBP if stored to stack
    bool hasStackStorage = false;     // True once we see MOV_MR to stack
    bool isStructMarker = false;      // True for STACK_ALLOC (struct-level, not field-level)
    bool isOwnedParam = false;        // A `T&&` parameter: defReg is the caller's storage
};

class DropElaboration : public TransformBase {
public:
    const char* name() const override { return "DropElaboration"; }

    // LivenessAnalysis joins Reachability and Dominance because a drop needs a
    // third fact the other two cannot supply: whether the VALUE is still needed
    // after the block that created it. Dominance says where an allocation is
    // guaranteed to have happened; liveness says where it has stopped mattering.
    // Without it, an allocation defined inside a ternary branch is
    // indistinguishable from that branch's own result, and the pass could only
    // skip both, leaking every branch-local temporary.
    static std::vector<DependencyRunner> dependencies() {
        return {
            CFG2_ANALYSIS_DEP(ReachabilityAnalysis),
            CFG2_ANALYSIS_DEP(DominanceAnalysis),
            CFG2_ANALYSIS_DEP(LivenessAnalysis),
            CFG2_ANALYSIS_DEP(EscapeAnalysis)
        };
    }

    bool run(CFG& cfg, AnalysisManager& am) override;

private:
    TypeRegistry* types_ = nullptr;
    CallableRegistry* callables_ = nullptr;
    Function* func_ = nullptr;
    int nextAllocId_ = 0;
    int nextDropBlockId_ = 0;

    // Allocations that were replaced by reassignment
    // These should be treated as consumed and not dropped at scope end
    std::unordered_set<int> replacedAllocIds_;

    // Stack offsets with STACK_ALLOC struct markers (for suppressing duplicate call-result DROPs)
    std::unordered_set<int32_t> structMarkerOffsets_;

    // Continuation blocks created during drop insertion map to their
    // split-parent block. DominanceAnalysis was computed before these
    // blocks existed, so dominance queries on them always fail. Since
    // a continuation inherits all predecessors of its split parent,
    // it's dominated by everything that dominates the parent. Resolve
    // continuations back to their original block for dominance checks.
    std::unordered_map<CFGBlock*, CFGBlock*> continuationOrigin_;
    // `block`, or the original block a chain of continuations was split from.
    CFGBlock* continuationRoot(CFGBlock* block) const;

    // Collect allocations, keyed by scope ID for O(1) lookup at SCOPE_END
    void collectAllocationsWithScope(CFG& cfg,
                                      std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope);

    // Consumed tracking is path-sensitive: each entry maps allocId to
    // the list of blocks where a consume event fired (CONSUME_SLOT,
    // RETURN propagation, MOVE_OWNERSHIP, stored-to-heap, etc.). A
    // SCOPE_END at block B treats allocId as consumed iff any of its
    // consuming blocks dominates B. Without path-sensitivity, a
    // `return a` in an if-branch and `return b` in the else branch
    // would each mark their local as consumed, making the OTHER
    // branch's scope-exit drop silently skip a live allocation —
    // leaking the unreturned value on that path.
    using ConsumedMap = std::unordered_map<int, std::vector<CFGBlock*>>;

    // Analyze ownership: track copies and consumption (with scope tracking)
    void analyzeOwnershipWithScope(CFG& cfg,
                                    std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope,
                                    VRegToInt& regToAllocId,
                                    ConsumedMap& consumed);

    // State shared by the per-instruction phases of analyzeOwnershipWithScope.
    struct OwnershipScanState {
        std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope;
        VRegToInt& regToAllocId;
        ConsumedMap& consumed;
        // Registers holding stack addresses (derived from LEA [RBP+...]): register -> stack offset
        std::unordered_map<VReg, int32_t> regToStackOffset = {};
        // allocId -> (scopeId, index) for updating stack storage info
        std::unordered_map<int, std::pair<int64_t, size_t>> allocIdToLocation = {};
        // Stack offset -> allocId, struct markers excluded
        std::unordered_map<int32_t, int> stackOffsetToAllocId = {};
        // Stack offset -> allocId, struct markers included
        std::unordered_map<int32_t, int> allStackOffsetToAllocId = {};
        // (block, instrIndex) -> allocId
        std::unordered_map<CFGBlock*, std::unordered_map<size_t, int>> allocLookup = {};
    };
    void initOwnershipScan(OwnershipScanState& s);
    // CONSUME_SLOT: mark the slot's allocation consumed.
    void scanConsumeSlot(OwnershipScanState& s, CFGBlock* block, const Instruction& instr);
    // LEA / MOV_RM of a stack local: record the register's stack offset.
    void scanStackAddrDefs(OwnershipScanState& s, const Instruction& instr);
    // CALL arguments to consuming functions.
    void scanCallConsumption(OwnershipScanState& s, CFGBlock* block, const Instruction& instr);
    // The instruction defines a tracked allocation: map its register.
    void scanAllocDefinition(OwnershipScanState& s, CFGBlock* block, size_t i, const Instruction& instr);
    // MOVE_OWNERSHIP: consume the source, then lower to MOV_RR.
    void scanMoveOwnership(OwnershipScanState& s, CFGBlock* block, Instruction& instr);
    // Register copies propagate stack-address status and allocId.
    void scanRegCopy(OwnershipScanState& s, const Instruction& instr);
    // MOV_RM from a tracked stack offset maps the result to that allocation.
    void scanStackLoad(OwnershipScanState& s, const Instruction& instr);
    // Arithmetic on a tracked register drops its register tracking.
    void scanArithmeticInvalidate(OwnershipScanState& s, const Instruction& instr);
    // MOV_MR: record the stack slot of a stored allocation, or consume it on a heap store.
    void scanStore(OwnershipScanState& s, CFGBlock* block, const Instruction& instr);
    // Stack store of allocId into a slot: record where its DROP loads from.
    // directOff is the frame-local offset when the store names one; otherwise the store is through
    // the LEA-tracked register stBase at displacement stDisp.
    void recordStackStore(OwnershipScanState& s, CFGBlock* block, const Instruction& instr,
                          int allocId, bool hasDirectOff, int32_t directOff, VReg stBase, int32_t stDisp);
    // RETURN with retValue: ownership goes to the caller.
    void scanReturn(OwnershipScanState& s, CFGBlock* block, const Instruction& instr);
    // COPY to RAX/XMM0 followed by the frame restore: ownership goes to the caller.
    // nextInstr is the following instruction, or null at the end of the block.
    void scanReturnCopy(OwnershipScanState& s, CFGBlock* block, const Instruction& instr,
                        const Instruction* nextInstr);
    // Inline DROP consumes its target.
    void scanInlineDrop(OwnershipScanState& s, CFGBlock* block, const Instruction& instr);

    // Insert DROP instructions at SCOPE_END markers
    // Uses map for O(1) lookup of allocations by scope ID
    bool insertDropsAtScopeEnd(CFG& cfg,
                                const std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope,
                                const VRegToInt& regToAllocId,
                                const ConsumedMap& consumed);

    // The drop blocks built for one allocation of a scope (defined in the .cpp).
    struct ScopeDropEntry;

    // Handle the SCOPE_END at block->irBlock->instructions[i]: drop its scope's live allocations
    // before it. Returns true when the block was split (the caller stops scanning it); i may
    // advance past inserted drops.
    bool insertDropsForScope(CFG& cfg,
                             const std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope,
                             const ConsumedMap& consumed, ZeroInitIndex& zeroInit,
                             CFGBlock* block, size_t& i, bool& modified);

    // The allocations of one scope that get a DROP at the SCOPE_END in `block`. Sets `modified`
    // when a declined allocation was dropped at the end of its defining block instead.
    std::vector<const TrackedAllocation*> collectScopeDrops(
        CFG& cfg, const std::vector<TrackedAllocation>& scopeAllocs, const ConsumedMap& consumed,
        ZeroInitIndex& zeroInit, CFGBlock* block, CFGBlock* domTarget, bool& modified);

    // An allocation whose defBlock does not dominate the SCOPE_END: drop it at the end of its
    // defining block's region exits when nothing else needs it. True if any drop was inserted.
    bool dropAtDefBlockEnd(CFG& cfg, const TrackedAllocation& alloc, const ConsumedMap& consumed,
                           ZeroInitIndex& zeroInit);
    // Does the allocation's own scope drop it on every path that built it (see the definition)?
    bool ownScopeEndsDropIt(const TrackedAllocation& alloc);
    // Every SCOPE_END's block by scope, as the function stood when insertDropsAtScopeEnd began.
    std::unordered_map<int64_t, std::vector<CFGBlock*>> scopeEndBlocks_;
    // ownScopeEndsDropIt's answer by allocId, for one insertDropsAtScopeEnd: a property of the
    // allocation alone (its scope's ends and its def block, as the pass found them; a split
    // keeps every path between those blocks), asked at every scope end it does not dominate.
    std::unordered_map<int, bool> ownScopeEndsMemo_;

    // Phase 1 of a scope-end drop: build the drop blocks for `toDrop` in LIFO order into
    // `entries`. Returns true if any entry needs more than one block.
    bool buildScopeDropEntries(const std::vector<const TrackedAllocation*>& toDrop,
                               std::vector<ScopeDropEntry>& entries);

    // Multi-block case of phase 2: split `block` at the SCOPE_END (index i) and chain the drop
    // blocks between it and a new continuation block.
    void spliceDropChain(CFG& cfg, CFGBlock* block, size_t i, int64_t scopeId,
                         std::vector<ScopeDropEntry>& entries, ZeroInitIndex& zeroInit);

    // The CFG_DEBUG per-allocation disposition report; also clears droppedAt_ / skipped_.
    void reportDropDispositions(
        const std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope,
        const ConsumedMap& consumed);

    // Disposition bookkeeping for the CFG_DEBUG report at the end of
    // insertDropsAtScopeEnd: where each allocation's DROP was emitted, and why
    // one was declined. Debug-only, cleared per function.
    std::unordered_map<int, CFGBlock*> droppedAt_;
    std::unordered_map<int, std::string> skipped_;

    // Held for the duration of insertDropsAtScopeEnd. By value because
    // AnalysisManager::getResult returns the result by value -- one copy per
    // function, on a path that already walks every block.
    EscapeInfo escapeInfo_;
    bool haveEscapeInfo_ = false;

    // The blocks where a branch-local slot dies -- EVERY block from which control
    // leaves the region -- or empty if the value escapes the branch. See the
    // definition: this is what distinguishes a dead temp from the branch's own
    // result, which dominance alone cannot.
    //
    // Plural because a short-circuit `&&`/`||` region has TWO exits (the
    // short-circuit edge and the fall-through).
    //
    // Dropping at each is safe because a REPEAT DROP IS A NULL-DROP -- that is a
    // LANGUAGE REQUIREMENT of Phorm's RAII contract, not a property of the two
    // std destructors that happen to demonstrate it (`destructor string` nulls
    // its pointer and says why; Array<T> guards on `this.ptr !=@ null`). Every
    // destructor must leave its value in a state where dropping again does
    // nothing, so a drop placed on a path that also reaches another exit costs
    // an already-null check, never a double free.
    std::vector<CFGBlock*> regionExitsForDeadSlot(CFG& cfg, const TrackedAllocation& alloc,
                                                  CFGBlock* defBlock) const;

    // Check if a function consumes its arguments (takes ownership)
    bool consumesArgs(const ISymbol& name) const;

    // Create DROP instruction(s) for an allocation
    // For stack storage, emits LOAD/LEA to get current value before DROP
    // Create DROP block(s) for an allocation.
    // Returns one or more basic blocks implementing the drop sequence.
    // blocks[0] is the entry; the last block has no terminator (caller adds JMP).
    // For simple/struct types: 1 block with LEA+DROP instructions.
    // For enum types with cleanup payloads: multiple blocks (tag switch).
    std::vector<std::unique_ptr<BasicBlock>> createDropBlocks(
        const TrackedAllocation& alloc);

    // Recursively expand a DROP into basic blocks.
    // For struct types: emit per-field DROPs (LIFO), then dtor CALL.
    // For enum types: emit tag-compare switch with per-variant cleanup blocks.
    // For leaf types: emit a single DROP instruction.
    // baseReg (typically RBP) is never written; fresh vregs (see run()'s
    // nextFreshVReg_ seeding) are issued for the LEA / LOAD scratch slots
    // the allocator then colors. baseOffset accumulates through recursion
    // so all LEAs are relative to baseReg.
    // New blocks are appended to `blocks`; instructions for the current path
    // go into `currentBlock`.
    // Returns the block to continue appending to (same as currentBlock for
    // leaf/struct types; a new merge block for enum types).
    BasicBlock* expandDrop(BasicBlock* currentBlock,
                           std::vector<std::unique_ptr<BasicBlock>>& blocks,
                           VReg baseReg, TypeInfo::ConstPointer type,
                           int32_t baseOffset);

    // A DROP of the value at [baseReg + baseOffset], which has a destructor: the address goes
    // in a fresh vreg (LEA) unless the offset is 0, where baseReg already is the address.
    void emitAddressDrop(BasicBlock* currentBlock, VReg baseReg, int32_t baseOffset,
                         TypeInfo::ConstPointer type);

    // Remove SCOPE_BEGIN/SCOPE_END markers after DROP insertion
    // These markers are only needed during DE analysis and have no runtime purpose
    void stripScopeMarkers(CFG& cfg);

    // The pass's one minter for fresh names during post-IRGen mutation (the LEA / LOAD
    // scratch of an expanded drop, the suspend-ID and frame-base values), live for one
    // run(); every mint publishes the function's high-water mark. Each is an 8-byte GPR,
    // the class an unclassed name fell back to before.
    VRegMinter* minter_ = nullptr;

    // Walk every CORO_YIELD / __actor_receive(_tmo) site and record the
    // owned-local liveness at that point on `func_->suspendPoints`.
    // Runs after analyzeOwnershipWithScope (so consumption is known) and
    // before insertDropsAtScopeEnd (so the original block structure is
    // intact for dominance queries — drop-insertion splits blocks). Used
    // later by IRGen to synthesize a per-body frame destructor that
    // cleans up these slots when the coroutine/actor is destroyed mid-
    // suspend instead of allowed to resume.
    // Record `alloc` as live at `pt` AND pin its frame slot on the function.
    // One helper for both the real-suspend and crash-checkpoint sites: the pin
    // must never be added at one and forgotten at the other.
    void addLiveSlot(Function::SuspendPoint& pt, const TrackedAllocation& alloc);

    void collectSuspendPoints(
        CFG& cfg,
        const std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope,
        const ConsumedMap& consumed);

    // The state collectSuspendPoints' phases share (defined in the .cpp).
    struct SuspendRun;

    // A suspend op of this function: a yield, a yielding builtin (the I/O ones only `inActor`), or
    // a call into a Phorm function that may suspend as this caller reads it.
    bool isSuspendOp(const Instruction& instr, bool inActor) const;

    // actor-kill-unwind, in a frame owning something: after each preemption check and each other
    // suspend call, a branch on this thread's frame slot to a block that leaves every open scope
    // and returns, so a killed actor returns through its drops. Runs before allocations are
    // collected, so those blocks' drops are elaborated as any early return's -- the result of the
    // call an edge follows included: an unwinding callee returns a value to drop (zero, or the
    // NRVO object as far as it was built). A frame owning nothing: ReductionCost's checks, later.
    void insertUnwindEdges(CFG& cfg, AnalysisManager& am);
};

// `drop-explicit`: replace every DROP in the function with explicit IR, run right after drop
// elaboration so every later pass sees ordinary blocks and a CALL:
//   (DROP's block, cut there)  test r, r ; je skip ; jmp call
//   call:  [handle: store r to a frame slot ; lea a, slot]  CALL destructor(a or r) ; jmp skip
//   skip:  what followed the DROP
// A handle (closure, coroutine, actor) is a value, and its destructor takes a pointer to it, hence
// the slot. Returns true if anything changed; the caller rebuilds edges.
bool expandDropsToCalls(CFG& cfg, AnalysisManager& am);

