#include <transphorm/cfg/transforms/drop_elaboration.h>

#include <platphorm/runtime_flags.h>   // kActorKillUnwind
#include <platphorm/tls_runtime.h>   // PHORM_PREEMPT_FRAMES: what a kill's unwind edges test

#include <transphorm/actor_charging.h>   // retargetCall: a spliced template's call in actor code
#include <transphorm/callable_registry.h>   // qualifiedCallName: an expansion's blocks name their destructor
#include <transphorm/cfg_pass_timer.h>   // CFG_PASS_TIME -- split this pass's own row
#include <transphorm/frame_slot.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>   // actorChargeTrace: the suspend points the guards bracket
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>  // kOmitFp (frameless mode)

#include <transphorm/cfg/analyses/dominance.h>   // re-run after the unwind edges are cut in
#include <transphorm/cfg/analyses/loops.h>   // a loop-only drop template expands only inside a loop
#include <transphorm/cfg/analyses/memory_location.h>   // droppedCallResultType
#include <transphorm/cfg/analyses/reachability.h>   // re-run after the unwind edges are cut in
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/transforms/cfg_edit.h>   // cfgMakeBlock
#include <transphorm/cfg/transforms/kill_unwind.h>   // the unwind edges' shared pieces, defined here
#include <transphorm/cfg/transforms/reduction_checks.h>   // a callee's checks, before their unwind edges
#include <transphorm/cfg/vreg_minter.h>   // fresh names for a spliced drop template and the handle-drop slot

#include <algorithm>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <optional>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {
// Drop-elaboration correlates stack allocations by their concrete
// RBP-relative byte offset, while a stack-local access is slot-form (an
// OpndSlot of Local kind) rather than concrete (memory base == RBP,
// disp = offset). This recovers the offset from EITHER form for every
// correlation site. Returns nullopt for non-frame-
// local accesses (pointer bases, StackParam/Spill/etc. slots), and for an
// instruction with no memory operand.
std::optional<int32_t> stackLocalOffset(const Instruction& instr) {
    if (const std::optional<SlotAddr> s = slotAddress(instr)) {
        if (isLocalFrameSlot(s->slot))
            return static_cast<int32_t>(localFrameSlotByte(s->slot)) + s->offset;
        return std::nullopt;
    }
    if (!hasMemOperand(instr.op)) return std::nullopt;
    const MemOperand addr = memOperand(instr);
    const RegAddr* r = std::get_if<RegAddr>(&addr);
    if (r && r->base == physGpr(x64::RBP)) return r->disp;
    return std::nullopt;
}

// Drop-elaboration emits its own frame accesses at DROP time (load a handle
// value, LEA a struct slot for the user destructor, load an enum tag). When
// the base is the frame pointer these must be slot-form too, so they survive
// frame-pointer omission; for a pointer base (STACK_VALUE handle already in a
// register) they stay concrete. `off` is the absolute frame offset for the
// RBP case (a negative local). These mirror the concrete emission exactly in
// the default model (Local slot resolves to [RBP+off]).
Instruction frameOrPtrLoad(VReg rd, VReg baseReg, int32_t off,
                           uint8_t size, bool isSigned) {
    if (baseReg == physGpr(x64::RBP) && off <= 0) {
        return Instr::load_rm_slot(
            rd, makeFrameSlot(FrameSlotKind::Local, static_cast<uint32_t>(-off)),
            size, isSigned);
    }
    return Instr::load_rm(rd, baseReg, off, size, isSigned);
}
Instruction frameOrPtrLea(VReg rd, VReg baseReg, int32_t off) {
    if (baseReg == physGpr(x64::RBP) && off <= 0) {
        return Instr::lea_r_slot(
            rd, makeFrameSlot(FrameSlotKind::Local, static_cast<uint32_t>(-off)));
    }
    return Instr::lea_r(rd, baseReg, off);
}
} // namespace

bool killUnwindsIn(const Function& fn) {
    static const bool on = kActorKillUnwind.asBool();
    static const std::string only = kActorKillUnwindOnly.asStr();
    return on && fn.isActorCode() && (only.empty() || std::string(fn.name.c_str()).find(only) != std::string::npos);
}

// actor-kill-unwind: edges after the suspend calls only where they drop something -- an actor or
// coroutine body (the actor must end), or a function owning a local (a STACK_ALLOC of a type needing
// cleanup) or a parameter. A frame with none runs on with the kill flag set until it returns: its
// suspend calls return at once, its checks still unwind it, it returns a real value its caller
// drops, and its caller's edge unwinds that frame. Per function, not per call (the live sets come
// later).
// The blocks declaring an owned local: a STACK_ALLOC of a type needing cleanup.
static std::vector<const CFGBlock*> ownedLocalBlocks(const CFG& cfg, const TypeRegistry& types) {
    std::vector<const CFGBlock*> out;
    for (const auto& b : cfg.blocks) {
        if (!b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            if (in.op != OpRegistry::STACK_ALLOC) continue;
            TypeInfo::ConstPointer t = InstrAccess::stackAllocType(in);
            if (t && types.needsCleanup(t)) {
                out.push_back(b.get());
                break;
            }
        }
    }
    return out;
}

static bool unwindOwnsAnything(const CFG& cfg, const TypeRegistry& types) {
    const Function* fn = cfg.function;
    if (hasKind(fn->kind, FunctionKind::Actor | FunctionKind::Coroutine) || !fn->ownedParams.empty())
        return true;
    return !ownedLocalBlocks(cfg, types).empty();
}

bool DropElaboration::run(CFG& cfg, AnalysisManager& am) {
    CFG_DEBUG_PRINT("DropElaboration", "%s: starting\n", cfg.function->name.c_str());

    // This pass is the LAST to see STACK_ALLOC (`stripScopeMarkers` erases the
    // markers at its end), so the layout must be captured before it runs even
    // though the SSA pipeline has usually published it already. Idempotent.
    publishSlotLayout(cfg);

    types_ = &am.getTypeRegistry();
    callables_ = &am.getCallableRegistry();
    func_ = cfg.function;
    nextAllocId_ = 0;
    replacedAllocIds_.clear();

    // The minter is live BEFORE expandDrop runs (minter_). expandDrop emits
    // `LEA <rd>, [base+off]; DROP <rd>` (and `MOV_RM <rd>, [base+off]; DROP <rd>`
    // for the leaf-value path) for struct field / buffer element / leaf
    // cleanups. <rd> must be a fresh vreg, never a fixed scratch register:
    // R10/R11 are allocatable (see ssa_pipeline.cpp `isReservedGpr`), so if the
    // allocator colours a live-across-DROP vreg V_X to R10, an LEA into R10
    // stomps its content, the matching spill-around-DROP captures the LEA result
    // (the to-be-destroyed object's address) instead of V_X -- and if V_X's
    // persistent slot is reused for the spill scratch, V_X is silently
    // overwritten with a dangling pointer. Fresh vregs let the allocator pick a
    // physreg that doesn't conflict with any live-across vreg's colour, and
    // the spill-around-call slot tracker sees one vreg per scratch use.
    VRegMinter minter(cfg);
    minter_ = &minter;
    struct ClearMinter {
        VRegMinter*& slot;
        ~ClearMinter() { slot = nullptr; }
    } clearMinter{minter_};

    // Under the legacy allocator, which runs no SSA pass and so no ReductionCost, every check of a
    // function an actor calls is placed here: its loop heads, and its entry when it is on a call
    // cycle, as the marking predicts (computeMaySuspendAttributes). Early, which stops unrolling and
    // vectorizing; legacy (-O0 only) runs neither. A function with no return block (a loop that
    // never ends, the one that most needs them) gets its checks and no unwind edges.
    const bool legacyAllocator = cfg.optLevel >= 0 && !ssaRegallocAtOptLevel(cfg.optLevel);
    if (legacyAllocator) insertCalleeChargeChecks(cfg, am, *minter_, [](const CFGBlock*) { return true; });

    // actor-kill-unwind: the early returns a kill takes, in place before any allocation is
    // tracked, so their drops come out as every other return's.
    // A frame owning nothing gets its edges from ReductionCost instead, after unrolling and
    // vectorizing: a check here, with its exit, would cost its loops both. Under the legacy
    // allocator there is no ReductionCost, so every frame gets them here.
    func_->killEdgesPlaced = false;
    if (killUnwindsIn(*func_) && (legacyAllocator || unwindOwnsAnything(cfg, *types_))) {
        insertUnwindEdges(cfg, am);
        func_->killEdgesPlaced = true;
    }

    // Phase 1: Collect all allocations, keyed by scope ID for O(1) lookup
    std::unordered_map<int64_t, std::vector<TrackedAllocation>> allocsByScope;
    // Timed per phase: a single row cannot say which phase owns a slow function.
    { CFG_PASS_TIME("Drop::Collect");
    collectAllocationsWithScope(cfg, allocsByScope);
    }

    if (allocsByScope.empty()) {
        CFG_DEBUG_PRINT("DropElaboration", "  no allocations to track\n");
        // Still strip scope markers even with no allocations
        stripScopeMarkers(cfg);
        return true;
    }

    size_t totalAllocs = 0;
    for (const auto& [scopeId, allocs] : allocsByScope) {
        totalAllocs += allocs.size();
    }
    CFG_DEBUG_PRINT("DropElaboration", "  found %zu allocations in %zu scopes\n",
                   totalAllocs, allocsByScope.size());

    // Phase 2: Build register->allocId mapping and track ownership transfers.
    // VRegToInt is a std::vector<int> (dense, indexed by VReg, -1 = unset).
    // Sized by the minter, not by the registers the instructions name: a `T&&` parameter the
    // body never reads is tracked (Function::ownedParams) and is in no instruction.
    VRegToInt regToAllocId(minter_->peek(), -1);
    ConsumedMap consumed;

    // Phase 3: Scan instructions to track copies and consumption
    { CFG_PASS_TIME("Drop::Ownership");
    analyzeOwnershipWithScope(cfg, allocsByScope, regToAllocId, consumed);
    }

    // Phase 3.5: Record per-suspend-point liveness (CORO_YIELD,
    // __actor_receive, __actor_receive_tmo) on func_->suspendPoints.
    // Must run before insertDropsAtScopeEnd because that pass splits
    // blocks; doing it now keeps DominanceAnalysis (computed pre-DE)
    // valid for our queries against the original block structure.
    { CFG_PASS_TIME("Drop::SuspendPts");
    collectSuspendPoints(cfg, allocsByScope, consumed);
    }

    // The real escape analysis, not a hand-rolled scan: whether a slot's
    // address is stored, captured or handed somewhere that outlives the block
    // is exactly the question EscapeAnalysis already answers, and a local
    // reference walk misses routes (a store of the address, a capture).
    escapeInfo_ = am.getResult<EscapeAnalysis>(cfg);
    haveEscapeInfo_ = true;

    // Phase 4: Insert DROP instructions at SCOPE_END markers
    bool modified;
    { CFG_PASS_TIME("Drop::InsertDrops");
    modified = insertDropsAtScopeEnd(cfg, allocsByScope, regToAllocId, consumed);
    }
    haveEscapeInfo_ = false;
    escapeInfo_ = EscapeInfo{};

    // Phase 5: Remove SCOPE_BEGIN/SCOPE_END markers (no longer needed after DE)
    stripScopeMarkers(cfg);

    return modified;
}

void DropElaboration::collectAllocationsWithScope(CFG& cfg,
                                                   std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope) {
    // A function can OWN a parameter, and then it has to drop it. Register those as
    // allocations in the body's top-level scope so drop-elab emits DROP on every
    // exit path (fall-off-end AND early return, both of which terminate with
    // SCOPE_END on this scope). IRGen decides which parameters those are; see
    // Function::ownedParams: a `T&&` parameter. The caller emitted MOVE_OWNERSHIP and
    // thereby gave up its own drop: the callee's parameter owns the bytes, and nothing
    // else drops them. (An actor's owning parameter is dropped by the runtime with its
    // spawn cell, not here.)
    if (cfg.function && !cfg.function->ownedParams.empty()) {
        // THE BODY SCOPE IS THE OUTERMOST ONE THAT ACTUALLY CLOSES, which is not
        // simply the first SCOPE_BEGIN in the entry block. In a plain function the
        // first SCOPE_BEGIN has NO matching SCOPE_END inside the CFG (a one-line
        // `sink(string&&)` has BEGIN 0, BEGIN 1, END 1), so an allocation filed
        // under scope 0 would be considered by no scope exit and leak. Picking the first
        // begun scope that is also ended puts the drop as late as possible and cannot
        // name a scope nothing will close.
        std::unordered_set<int64_t> endedScopes;
        for (auto& block : cfg.blocks) {
            if (!block->reachable || !block->irBlock) continue;
            for (const auto& instr : block->irBlock->instructions) {
                if (instr.op == OpRegistry::SCOPE_END) endedScopes.insert(instr.imm);
            }
        }
        int64_t bodyScopeId = -1;
        if (cfg.function->entryBlock) {
            for (const auto& instr : cfg.function->entryBlock->instructions) {
                if (instr.op == OpRegistry::SCOPE_BEGIN &&
                    endedScopes.count(instr.imm) > 0) {
                    bodyScopeId = instr.imm;
                    break;
                }
            }
        }
        CFG_DEBUG_PRINT("DropElaboration",
            "owned params %s count=%zu params.size=%zu bodyScopeId=%lld\n",
            cfg.function->name.c_str(),
            cfg.function->ownedParams.size(),
            cfg.function->params.size(),
            (long long)bodyScopeId);
        CFGBlock* entryCfgBlock = cfg.blocks.empty() ? nullptr : cfg.blocks[0].get();
        if (bodyScopeId >= 0 && entryCfgBlock) {
            // IRGen recorded (register, type) at declareVar time -- see
            // Function::ownedParams for why the register is not recovered from
            // paramVirtRegs by parameter index.
            for (const auto& owned : cfg.function->ownedParams) {
                VReg paramReg = owned.first;
                auto paramType = owned.second;
                if (paramReg == NO_REG || !paramType) continue;
                TrackedAllocation alloc;
                alloc.allocId = nextAllocId_++;
                alloc.defReg = paramReg;
                alloc.type = paramType;
                alloc.dataOnHeap = true;
                alloc.defBlock = entryCfgBlock;
                alloc.defIndex = 0;
                alloc.scopeId = bodyScopeId;
                // The param register already holds an ADDRESS -- the source slot for
                // a T&& -- so treat it as STACK_VALUE and DROP passes that pointer to
                // the destructor.
                alloc.storage = StorageKind::STACK_VALUE;
                alloc.hasStackStorage = false;
                alloc.isStructMarker = false;
                alloc.isOwnedParam = true;
                allocsByScope[bodyScopeId].push_back(alloc);
                CFG_DEBUG_PRINT("DropElaboration",
                    "  OWNED PARAM alloc_id=%d type=%s reg=r%d scope=%lld\n",
                    alloc.allocId, paramType->name.c_str(), static_cast<int>(paramReg.num()), (long long)bodyScopeId);
            }
        }
    }

    // First pass: collect LEA [RBP+offset] instructions for stack address tracking
    // Maps register -> (block, instr_index, stack_offset)
    std::unordered_map<VReg, std::tuple<CFGBlock*, size_t, int32_t>> leaToStackOffset;
    // Maps stack offset -> allocation ID (for tracking replacements)
    std::unordered_map<int32_t, int> stackOffsetToAllocId;
    // Maps stack offset -> scope ID of the allocation (for scope inheritance on reassignment)
    std::unordered_map<int32_t, int64_t> stackOffsetToAllocScope;

    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;

        auto& instructions = block->irBlock->instructions;
        for (size_t i = 0; i < instructions.size(); ++i) {
            const Instruction& instr = instructions[i];

            // Track LEA of a stack local - these create stack addresses.
            // Matches both concrete [RBP+off] and slot-form (Local) LEAs.
            if (instr.op == Op::LEA_R && instr.rd != NO_REG) {
                if (auto off = stackLocalOffset(instr)) {
                    leaToStackOffset[instr.rd] = {block.get(), i, *off};
                    CFG_DEBUG_PRINT("DropElaboration", "  LEA tracking: r%d = [RBP%+d]\n",
                                   static_cast<int>(instr.rd.num()), *off);
                }
            }

            // Skip scope markers - we use allocScopeId on CALL instructions
            if (instr.op == OpRegistry::SCOPE_BEGIN || instr.op == OpRegistry::SCOPE_END) {
                continue;
            }

            // Track STACK_ALLOC markers for structs needing cleanup
            // (user destructor or fields with destructors). IRGen emits these.
            if (instr.op == OpRegistry::STACK_ALLOC) {
                TypeInfo::ConstPointer allocType = InstrAccess::stackAllocType(instr);
                // A MARKER FOR A TYPE THAT NEEDS NO CLEANUP IS NOT THIS PASS'S.
                // `STACK_ALLOC` is a skip pseudo-op carrying `(offset, type)`, and
                // that pair is the only record of a local's LAYOUT anywhere in the
                // IR: `Local` slot ids are byte ADDRESSES, not object numbers, so
                // nothing else says where one stack object ends and the next
                // begins. That makes the marker valuable to alias analysis for
                // objects this pass has no interest in -- but only if emitting one
                // cannot change drop behaviour, and filtering at INGESTION is what
                // guarantees it: not tracked, not added to `structMarkerOffsets_`
                // (read further down), and no per-STACK_ALLOC suspend checkpoint in
                // actor/coroutine bodies. `needsCleanup` is the same predicate
                // IRGen gates its own emission on, so this is a no-op over the IR
                // IRGen emits. The layout itself is published by
                // `publishSlotLayout` (this pass's entry and MemorySSA): the SSA
                // pipeline consumes the map and runs BEFORE this pass.
                if (allocType && !types_->needsCleanup(allocType)) continue;
                if (allocType) {
                    TrackedAllocation alloc;
                    alloc.allocId = nextAllocId_++;
                    alloc.defReg = NO_REG;
                    alloc.type = allocType;
                    alloc.dataOnHeap = true;  // Struct fields may contain heap data needing cleanup
                    alloc.defBlock = block.get();
                    alloc.defIndex = i;
                    alloc.scopeId = instr.allocScopeId;
                    // Handle types (closure, coroutine, actor, generator)
                    // stored inside a stack slot are 8-byte pointer values,
                    // not inline composites. Dropping them needs the
                    // STACK_VALUE path: MOV_RM loads the handle pointer out
                    // of the slot, then DROP passes the value to the
                    // destructor (which for handle types resolves via the
                    // interpreter's `&addr` wrapping to produce a T*).
                    // Inline types (structs/enums/buffers) stay STACK_INLINE.
                    alloc.storage = types_->isHandle(allocType)
                        ? StorageKind::STACK_VALUE
                        : StorageKind::STACK_INLINE;
                    alloc.stackOffset = instr.markerSlotOffset();
                    alloc.hasStackStorage = true;
                    alloc.isStructMarker = true;

                    allocsByScope[alloc.scopeId].push_back(alloc);
                    structMarkerOffsets_.insert(alloc.stackOffset);

                    CFG_DEBUG_PRINT("DropElaboration", "  STACK_ALLOC alloc_id=%d type=%s at [RBP%+d] (scope=%lld)\n",
                                   alloc.allocId, allocType->name.c_str(), alloc.stackOffset,
                                   (long long)alloc.scopeId);
                }
                continue;
            }

            // Look for CALL instructions that allocate droppable types
            if (instr.op != OpRegistry::CALL) continue;

            VReg resultReg = instr.callResult;
            if (resultReg == NO_REG) continue;

            // Check if this is an allocation that needs cleanup
            TypeInfo::ConstPointer allocType = nullptr;
            bool isHeapAlloc = false;

            // Use callReturnType set by IRGen on every CALL instruction.
            // needsCleanup (not just hasDestructor) so we also track types
            // like umap/oset that have no user destructor but rely on
            // field-recursive cleanup via a field that does have one.
            //
            // Skip a result returned by address: prepareCallResult allocates
            // its result slot via allocOwnedSlot, which emits an explicit
            // STACK_ALLOC marker at the slot's offset. That marker is the
            // canonical tracked allocation; auto-tracking the CALL here
            // would create a second allocation for the same bytes with no
            // stack offset, breaking offset-based CONSUME_SLOT matching.
            //
            // An owning small BUFFER comes back in RAX and is tracked here, though
            // finishCall then homes it in an owned (marked) slot too: the store of
            // this register into that slot consumes this allocation (the
            // struct-marker arm in analyzeOwnershipWithScope), leaving the slot the
            // one owner.
            //
            // The rule is `droppedCallResultType`, shared with the cleanup inventory
            // LICM and SRA consult before this pass inserts the drop.
            if (TypeInfo::ConstPointer t = droppedCallResultType(instr, *types_)) {
                allocType = t;
                isHeapAlloc = true;
                CFG_DEBUG_PRINT("DropElaboration", "    call to %s returns droppable type %s\n",
                               instr.funcName.c_str(), allocType->name.c_str());
            }

            if (allocType && isHeapAlloc) {
                TrackedAllocation alloc;
                alloc.allocId = nextAllocId_++;
                alloc.defReg = resultReg;
                alloc.type = allocType;
                alloc.dataOnHeap = true;
                alloc.defBlock = block.get();
                alloc.defIndex = i;
                // Use allocScopeId from instruction (set by IRGen)
                alloc.scopeId = instr.allocScopeId;

                // Add to scope map (use -1 for allocations without explicit scope)
                allocsByScope[alloc.scopeId].push_back(alloc);

                CFG_DEBUG_PRINT("DropElaboration", "  alloc_id=%d in r%d: %s (instr %zu, scope=%lld)\n",
                               alloc.allocId, static_cast<int>(resultReg.num()), allocType->name.c_str(), i, (long long)alloc.scopeId);
            }
        }
    }
}

void DropElaboration::analyzeOwnershipWithScope(CFG& cfg,
                                                 std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope,
                                                 VRegToInt& regToAllocId,
                                                 ConsumedMap& consumed) {
    OwnershipScanState s{allocsByScope, regToAllocId, consumed};
    initOwnershipScan(s);

    // IN REVERSE POST-ORDER, so a value's definition is scanned before every use: the maps
    // below (`regToAllocId`, `regToStackOffset`) are built as the scan goes. In layout order a
    // block that comes first can still run later -- `if (len(a) != len(f())) return 0;` puts
    // the return's block above the one defining `f()`'s result once the first `len` is inlined
    // -- and its store of that result into a temp buffer (IRGen's own drop of the temporary)
    // would go unrecognised as consuming it, so the scope exit would drop it a second time.
    for (CFGBlock* block : cfg.reversePostOrder()) {
        if (!block->reachable) continue;

        auto& instructions = block->irBlock->instructions;
        for (size_t i = 0; i < instructions.size(); ++i) {
            const Instruction& instr = instructions[i];

            if (instr.op == OpRegistry::CONSUME_SLOT) {
                scanConsumeSlot(s, block, instr);
                continue;
            }

            scanStackAddrDefs(s, instr);

            // IMPORTANT: Check consumption BEFORE updating allocation mapping.
            // This handles the case where a CALL is both a consumer and producer.
            // If we update the mapping first, we might overwrite an arg's allocId.
            scanCallConsumption(s, block, instr);
            scanAllocDefinition(s, block, i, instr);
            scanMoveOwnership(s, block, instructions[i]);
            scanRegCopy(s, instr);
            scanStackLoad(s, instr);
            scanArithmeticInvalidate(s, instr);
            scanStore(s, block, instr);

            // Note: CALL consumption is checked earlier, before allocation definition
            scanReturn(s, block, instr);
            scanReturnCopy(s, block, instr, i + 1 < instructions.size() ? &instructions[i + 1] : nullptr);
            scanInlineDrop(s, block, instr);
        }
    }
}

void DropElaboration::initOwnershipScan(OwnershipScanState& s) {
    // Build allocId -> (scopeId, index) for updating stack storage info
    for (auto& [scopeId, allocs] : s.allocsByScope) {
        for (size_t i = 0; i < allocs.size(); ++i) {
            s.allocIdToLocation[allocs[i].allocId] = {scopeId, i};
        }
    }

    // Build stack offset -> allocId for allocations with stack storage
    // Used to track RETURN of local variables (both inline structs and pointer values)
    // Struct markers (STACK_ALLOC) are excluded -- they represent the struct as a whole,
    // not individual field values, and should not be replaced by field stores.
    // allStackOffsetToAllocId holds all allocations by stack offset (including struct markers) --
    // used for whole-struct ownership transfers like memcpy to hidden return pointer.
    for (const auto& [scopeId, allocs] : s.allocsByScope) {
        for (const auto& alloc : allocs) {
            if (alloc.hasStackStorage) {
                s.allStackOffsetToAllocId[alloc.stackOffset] = alloc.allocId;
                if (!alloc.isStructMarker) {
                    s.stackOffsetToAllocId[alloc.stackOffset] = alloc.allocId;
                }
            }
        }
    }

    // Build lookup: (block, instrIndex) -> allocId
    for (const auto& [scopeId, allocs] : s.allocsByScope) {
        for (const auto& alloc : allocs) {
            s.allocLookup[alloc.defBlock][alloc.defIndex] = alloc.allocId;
        }
    }
}

void DropElaboration::scanConsumeSlot(OwnershipScanState& s, CFGBlock* block, const Instruction& instr) {
    // Explicit consume marker emitted by IRGen: the slot at disp is
    // no longer owned by this scope (its contents have been moved
    // into another owner). Look up the allocation and mark it
    // consumed so the scope-exit pass skips it.
    const int32_t slotOff = instr.markerSlotOffset();
    auto it = s.allStackOffsetToAllocId.find(slotOff);
    if (it != s.allStackOffsetToAllocId.end()) {
        s.consumed[it->second].push_back(block);
        CFG_DEBUG_PRINT("DropElaboration",
            "  consumed: alloc_id=%d via CONSUME_SLOT [RBP%+d]\n",
            it->second, slotOff);
    } else {
        CFG_DEBUG_PRINT("DropElaboration",
            "  CONSUME_SLOT [RBP%+d] without tracked allocation\n",
            slotOff);
    }
}

void DropElaboration::scanStackAddrDefs(OwnershipScanState& s, const Instruction& instr) {
    // Track LEA of a stack local - result is a stack address
    // (concrete [RBP+off] or slot-form Local).
    if (instr.op == Op::LEA_R && instr.rd != NO_REG) {
        if (auto off = stackLocalOffset(instr)) {
            s.regToStackOffset[instr.rd] = *off;
            CFG_DEBUG_PRINT("DropElaboration", "  stack addr: r%d = [RBP%+d]\n",
                           static_cast<int>(instr.rd.num()), *off);
        }
    }

    // Track MOV_RM from a stack local - result loaded from a stack
    // slot. Used to trace return values back to their source allocation.
    if (instr.op == Op::MOV_RM && instr.rd != NO_REG) {
        if (auto off = stackLocalOffset(instr)) {
            s.regToStackOffset[instr.rd] = *off;
        }
    }
}

// CALL arguments to consuming functions
void DropElaboration::scanCallConsumption(OwnershipScanState& s, CFGBlock* block, const Instruction& instr) {
    if (instr.op != OpRegistry::CALL) return;

    CFG_DEBUG_PRINT("DropElaboration", "  CALL %s: args=[", instr.funcName.c_str());
    for (size_t j = 0; j < instr.callArgs.size(); ++j) {
        CFG_DEBUG_PRINT("DropElaboration", "r%d%s", static_cast<int>(instr.callArgs[j].num()),
                       j + 1 < instr.callArgs.size() ? ", " : "");
    }
    CFG_DEBUG_PRINT("DropElaboration", "], result=r%d\n", static_cast<int>(instr.callResult.num()));

    if (consumesArgs(instr.funcName)) {
        for (VReg arg : instr.callArgs) {
            if (arg != NO_REG) {
                int allocId = vrInt::get(s.regToAllocId, arg);
                if (allocId >= 0) {
                    s.consumed[allocId].push_back(block);
                    CFG_DEBUG_PRINT("DropElaboration", "    consumed: alloc_id=%d (arg r%d to %s)\n",
                                   allocId, static_cast<int>(arg.num()), instr.funcName.c_str());
                } else {
                    CFG_DEBUG_PRINT("DropElaboration", "    arg r%d not tracked\n", static_cast<int>(arg.num()));
                }
            }
        }
    }

    // Ownership transfer via memcpy is NOT inferred here from the
    // memcpy's dest: IRGen emits explicit CONSUME_SLOT at every
    // transfer site (genStructLiteral, genVarDecl, storeToLValue,
    // genReturn, emitConvertingConstruct, ...), and inferring it
    // could silently consume a slot whose memcpy was a legitimate
    // clone (not a move).
}

void DropElaboration::scanAllocDefinition(OwnershipScanState& s, CFGBlock* block, size_t i, const Instruction& instr) {
    // Check if this instruction defines an allocation
    auto blockIt = s.allocLookup.find(block);
    if (blockIt == s.allocLookup.end()) return;
    auto instrIt = blockIt->second.find(i);
    if (instrIt == blockIt->second.end()) return;

    // This is an allocation - update register mapping
    int allocId = instrIt->second;
    VReg resultReg = instr.callResult;
    if (resultReg != NO_REG) {
        s.regToAllocId[resultReg.num()] = allocId;
        CFG_DEBUG_PRINT("DropElaboration", "  defined: alloc_id=%d in r%d\n",
                       allocId, static_cast<int>(resultReg.num()));
    } else {
        // For stack-inline allocations, use defReg
        // Look up the allocation to get its defReg
        auto locIt = s.allocIdToLocation.find(allocId);
        if (locIt != s.allocIdToLocation.end()) {
            auto& [scopeId, idx] = locIt->second;
            auto& alloc = s.allocsByScope[scopeId][idx];
            if (alloc.defReg != NO_REG) {
                s.regToAllocId[alloc.defReg.num()] = allocId;
                CFG_DEBUG_PRINT("DropElaboration", "  defined: alloc_id=%d in r%d (stack-inline)\n",
                               allocId, static_cast<int>(alloc.defReg.num()));
            }
        }
    }
}

void DropElaboration::scanMoveOwnership(OwnershipScanState& s, CFGBlock* block, Instruction& instr) {
    // MOVE_OWNERSHIP: consume source allocation, then lower to MOV_RR
    if (instr.op == OpRegistry::MOVE_OWNERSHIP && instr.rs1 != NO_REG) {
        int allocId = vrInt::get(s.regToAllocId, instr.rs1);
        if (allocId >= 0) {
            s.consumed[allocId].push_back(block);
            CFG_DEBUG_PRINT("DropElaboration", "  consumed: alloc_id=%d (MOVE_OWNERSHIP src r%d)\n",
                           allocId, static_cast<int>(instr.rs1.num()));
        }
        // Also check stack offset -> allocId for stack-stored values
        auto stackIt = s.regToStackOffset.find(instr.rs1);
        if (stackIt != s.regToStackOffset.end()) {
            auto allocIt = s.allStackOffsetToAllocId.find(stackIt->second);
            if (allocIt != s.allStackOffsetToAllocId.end()) {
                s.consumed[allocIt->second].push_back(block);
                CFG_DEBUG_PRINT("DropElaboration", "  consumed: alloc_id=%d (MOVE_OWNERSHIP src [RBP%+d])\n",
                               allocIt->second, stackIt->second);
            }
        }
        // Lower to MOV_RR -- subsequent passes see a plain register copy
        instr.op = Op::MOV_RR;
    }
}

void DropElaboration::scanRegCopy(OwnershipScanState& s, const Instruction& instr) {
    // Track register copies: if src has allocId, dest now has it.
    // Also propagate stack-addr status.
    //
    // isRegToRegMove, not a hand-written op list: CSE produces COPY. It
    // collapses a repeated frame-slot `lea` into a copy of the first one's
    // register and DROPS the slot operand (it has to -- a slot on a
    // non-memory op is refused), so the slot identity reaches this pass only
    // through the copy's SOURCE. Missing a copy form discards the tracking
    // that `LEA tracking: rN = [RBP-X]` established.
    //
    // The consequence is a value freed while STILL LIVE, not a missing
    // cleanup: with the result slot untracked its live range ends inside
    // the branch that computed it, so `s = cond ? (a + b) : c` drops the
    // concat result at the end of ifexpr.then and the merge copies a
    // freed string.
    //
    // The predicate is value-transparency, which is exactly the property
    // this propagation needs, so it also covers the SSE/AVX move forms and
    // excludes the width extensions and CMOV that are NOT transparent. A
    // frame address never lives in an XMM register, so the wider coverage
    // costs nothing here and cannot go stale the way a local list does.
    if (isRegToRegMove(instr.op) &&
        instr.rd != NO_REG && instr.rs1 != NO_REG) {
        // Propagate stack address status (copy the offset info)
        auto stackIt = s.regToStackOffset.find(instr.rs1);
        if (stackIt != s.regToStackOffset.end()) {
            s.regToStackOffset[instr.rd] = stackIt->second;
            CFG_DEBUG_PRINT("DropElaboration", "  stack addr copy: r%d from r%d\n",
                           static_cast<int>(instr.rd.num()), static_cast<int>(instr.rs1.num()));
        }
        // Propagate allocation tracking to new register
        // Once we have stack storage, register tracking is just for consumption detection
        int allocId = vrInt::get(s.regToAllocId, instr.rs1);
        if (allocId >= 0) {
            s.regToAllocId[instr.rd.num()] = allocId;
            CFG_DEBUG_PRINT("DropElaboration", "  copy: alloc_id=%d aliased from r%d to r%d\n",
                           allocId, static_cast<int>(instr.rs1.num()), static_cast<int>(instr.rd.num()));
        }
    }
}

void DropElaboration::scanStackLoad(OwnershipScanState& s, const Instruction& instr) {
    // Track MOV_RM loads from stack: if loading from a tracked stack offset,
    // map the result register to the same allocId. This handles `return s;`
    // where s is a local variable stored on stack.
    if (instr.op == Op::MOV_RM && instr.rd != NO_REG) {
        if (auto off = stackLocalOffset(instr)) {
            int32_t stackOffset = *off;
            auto allocIt = s.stackOffsetToAllocId.find(stackOffset);
            if (allocIt != s.stackOffsetToAllocId.end()) {
                s.regToAllocId[instr.rd.num()] = allocIt->second;
                CFG_DEBUG_PRINT("DropElaboration", "  stack load: r%d = [RBP%+d] -> alloc_id=%d\n",
                               static_cast<int>(instr.rd.num()), stackOffset, allocIt->second);
            }
        }
    }
}

void DropElaboration::scanArithmeticInvalidate(OwnershipScanState& s, const Instruction& instr) {
    // Arithmetic operations invalidate register tracking (but not stack storage)
    // The register no longer holds the allocation value, but if we have stack storage
    // we can still load from there at DROP time
    if (instr.rd != NO_REG) {
        bool isArithmetic = (instr.op == Op::ADD_RR || instr.op == Op::ADD_RI ||
                            instr.op == Op::SUB_RR || instr.op == Op::SUB_RI ||
                            instr.op == Op::IMUL_RR || instr.op == Op::IMUL_RI ||
                            instr.op == Op::SHL_RI || instr.op == Op::SHR_RI ||
                            instr.op == Op::SAR_RI || instr.op == Op::AND_RR ||
                            instr.op == Op::OR_RR || instr.op == Op::XOR_RR);
        if (isArithmetic) {
            int allocId = vrInt::get(s.regToAllocId, instr.rd);
            if (allocId >= 0) {
                // Just remove register tracking - stack storage (if any) is still valid
                CFG_DEBUG_PRINT("DropElaboration", "  invalidate: alloc_id=%d r%d modified by arithmetic\n",
                               allocId, static_cast<int>(instr.rd.num()));
                s.regToAllocId[static_cast<size_t>(instr.rd.num())] = -1;
            }
        }
    }
}

void DropElaboration::scanStore(OwnershipScanState& s, CFGBlock* block, const Instruction& instr) {
    // MOV_MR stores value to memory
    // Track stack stores to record WHERE the allocation lives
    // Heap stores transfer ownership (we no longer own it)
    if (instr.op != Op::MOV_MR) return;
    if (instr.rs1 == NO_REG) return;
    int allocId = vrInt::get(s.regToAllocId, instr.rs1);
    if (allocId < 0) return;

    // Check if storing to a frame local (concrete [RBP+off]
    // or slot-form Local), via a LEA-tracked stack address,
    // or to the heap.
    auto directOff = stackLocalOffset(instr);
    const MemOperand stAddr = memOperand(instr);
    const RegAddr* stReg = std::get_if<RegAddr>(&stAddr);
    bool isStackStore = directOff.has_value() ||
                       (stReg && s.regToStackOffset.count(stReg->base));

    if (isStackStore) {
        recordStackStore(s, block, instr, allocId, directOff.has_value(), directOff ? *directOff : 0,
                         stReg ? stReg->base : NO_REG, stReg ? stReg->disp : 0);
    } else {
        // Heap store: ownership transfers to heap object
        s.consumed[allocId].push_back(block);
        CFG_DEBUG_PRINT("DropElaboration",
            "  consumed: alloc_id=%d (stored to heap r%d)\n",
            allocId, static_cast<int>(instr.rd.num()));
    }
}

void DropElaboration::recordStackStore(OwnershipScanState& s, CFGBlock* block, const Instruction& instr,
                                       int allocId, bool hasDirectOff, int32_t directOff,
                                       VReg stBase, int32_t stDisp) {
    // Stack store: record the storage location for DROP
    auto locIt = s.allocIdToLocation.find(allocId);
    if (locIt == s.allocIdToLocation.end()) return;
    auto [scopeId, idx] = locIt->second;
    TrackedAllocation& alloc = s.allocsByScope[scopeId][idx];

    // Record stack offset (from RBP)
    int32_t offset = 0;
    if (hasDirectOff) {
        offset = directOff;
    } else {
        // Indirect stack address via LEA: get base offset from regToStackOffset
        auto stackIt = s.regToStackOffset.find(stBase);
        if (stackIt != s.regToStackOffset.end()) {
            offset = stackIt->second + stDisp;
        }
    }

    // If a STACK_ALLOC struct marker exists at this offset,
    // the struct marker's DROP handles cleanup. Suppress this
    // call-result allocation to prevent double-DROP.
    if (structMarkerOffsets_.count(offset)) {
        s.consumed[allocId].push_back(block);
        CFG_DEBUG_PRINT("DropElaboration",
            "  consumed: alloc_id=%d stored to struct-marker offset [RBP%+d]\n",
            allocId, offset);
    } else if (!hasDirectOff) {
        // Store via LEA-tracked register to a temp buffer
        // (the LEA base has no STACK_ALLOC marker, so it's a
        // scratch area like an enum-variant staging slot).
        // The temp's bytes will be bulk-copied to a tracked
        // variable, whose STACK_ALLOC DROP handles cleanup.
        // Consume to prevent double-DROP.
        auto leaIt = s.regToStackOffset.find(instr.rd);
        int32_t leaBase = (leaIt != s.regToStackOffset.end())
                        ? leaIt->second : offset;
        if (!structMarkerOffsets_.count(leaBase)) {
            s.consumed[allocId].push_back(block);
            CFG_DEBUG_PRINT("DropElaboration",
                "  consumed: alloc_id=%d stored to temp buffer [RBP%+d] (LEA base [RBP%+d])\n",
                allocId, offset, leaBase);
        }
    } else if (alloc.hasStackStorage && alloc.stackOffset != offset) {
        // Same allocation stored to a DIFFERENT slot than the
        // one already recorded. The earlier store dominates
        // (we've been walking blocks in order); later stores to
        // a different offset are either redundant spills for
        // lvalue-address computation or conditional stores
        // inside a branch that doesn't dominate the scope exit.
        // Emitting the DROP at the later offset would fire on
        // an uninitialised slot when the branch is skipped.
        // Keep the first store's offset -- it's the one path
        // that always executes before the DROP.
        CFG_DEBUG_PRINT("DropElaboration",
            "  redundant/conditional store: alloc_id=%d stored to [RBP%+d]; keeping earlier [RBP%+d]\n",
            allocId, offset, alloc.stackOffset);
    } else {
        alloc.stackOffset = offset;
        alloc.hasStackStorage = true;

        // If a different allocation was previously tracked at this
        // offset, the slot is owned by that allocation's scope -- it
        // represents a named variable whose lifetime spans beyond
        // any inner block. Consume the new (inner-scope) allocation
        // so it doesn't fire its own DROP at the inner block's
        // exit, and leave the existing outer-scope entry in place:
        // at the outer scope's SCOPE_END its STACK_VALUE drop path
        // will load the current slot contents (= the new value) and
        // destroy it via the type's destructor. This is the only
        // correct scope for the new value -- the variable's.
        auto oldAllocIt = s.stackOffsetToAllocId.find(offset);
        if (oldAllocIt != s.stackOffsetToAllocId.end() && oldAllocIt->second != allocId) {
            s.consumed[allocId].push_back(block);
            CFG_DEBUG_PRINT("DropElaboration",
                "  reassignment: alloc_id=%d stored into slot owned by alloc_id=%d at [RBP%+d] -- consuming new, outer keeps lifetime\n",
                allocId, oldAllocIt->second, offset);
        }

        // Update stackOffsetToAllocId for subsequent MOV_RM tracking
        s.stackOffsetToAllocId[offset] = allocId;

        // Handle types (closure/coroutine/actor/generator) store a
        // pointer-to-heap-struct value in the slot -- DROP loads the
        // value (MOV) and passes it as the destructor's `this`.
        // Everything else (Array<T>, string, umap, buffers, user
        // structs with destructors, etc.) is an inline composite
        // whose destructor takes `T*` = the slot address, so DROP
        // must LEA the slot.
        alloc.storage = types_->isHandle(alloc.type)
            ? StorageKind::STACK_VALUE
            : StorageKind::STACK_INLINE;

        CFG_DEBUG_PRINT("DropElaboration",
            "  stack store: alloc_id=%d at [RBP%+d], storage=%s\n",
            allocId, offset,
            alloc.storage == StorageKind::STACK_INLINE ? "INLINE" : "VALUE");
    }
}

void DropElaboration::scanReturn(OwnershipScanState& s, CFGBlock* block, const Instruction& instr) {
    // RETURN transfers ownership to caller (legacy pattern with retValue field)
    if (instr.op == OpRegistry::RETURN && instr.retValue != NO_REG) {
        // First check direct register mapping
        int allocId = vrInt::get(s.regToAllocId, instr.retValue);
        if (allocId >= 0) {
            s.consumed[allocId].push_back(block);
            CFG_DEBUG_PRINT("DropElaboration", "  consumed: alloc_id=%d (returned)\n",
                           allocId);
        } else {
            // Check if returning a stack-inline value via LEA
            // (e.g., returning local variable via stack address)
            auto stackIt = s.regToStackOffset.find(instr.retValue);
            if (stackIt != s.regToStackOffset.end()) {
                auto allocIt = s.stackOffsetToAllocId.find(stackIt->second);
                if (allocIt != s.stackOffsetToAllocId.end()) {
                    s.consumed[allocIt->second].push_back(block);
                    CFG_DEBUG_PRINT("DropElaboration", "  consumed: alloc_id=%d (returned stack-inline at [RBP%+d])\n",
                                   allocIt->second, stackIt->second);
                }
            }
        }
    }
}

void DropElaboration::scanReturnCopy(OwnershipScanState& s, CFGBlock* block, const Instruction& instr,
                                     const Instruction* nextInstr) {
    // COPY to RAX/XMM0 followed by the frame-restore
    // epilogue. This is how genFrameExit emits returns -- COPY before
    // epilogue for correct ordering with callee-saved register pops.
    // The frame restore takes one of two shapes depending on the
    // frame-pointer policy, BOTH emitted by genFrameExit at IRGen time
    // (so they're already concrete here, before FrameFinalize):
    //   - RBP model:     MOV RSP, RBP   (restore SP from frame pointer)
    //   - frameless:     ADD RSP, RSP, N (deallocate the frame in place)
    // Matching only the RBP shape would drop NRVO ownership
    // transfer under frame-pointer omission, double-freeing the
    // returned value (caller drops it too).
    bool isReturnCopy = (instr.op == Op::COPY) &&
        ((instr.rd == physGpr(x64::RAX) && !instr.isRdFP()) ||
         (instr.rd == physVec(x64::XMM_RET_REG) && instr.isRdFP()));
    if (!isReturnCopy || !nextInstr) return;

    // Match BOTH epilogue shapes regardless of the global flag --
    // per-function frameless means either can appear, and both
    // are unambiguous immediately after the return-value COPY:
    //   - RBP model:    MOV RSP, RBP
    //   - frameless:    ADD RSP, RSP, N
    const bool isFrameRestore =
        (nextInstr->op == Op::ADD_RI &&
         nextInstr->rd == physGpr(x64::RSP) && nextInstr->rs1 == physGpr(x64::RSP)) ||
        (nextInstr->op == Op::MOV_RR &&
         nextInstr->rd == physGpr(x64::RSP) && nextInstr->rs1 == physGpr(x64::RBP));
    if (!isFrameRestore) return;

    int allocId = vrInt::get(s.regToAllocId, instr.rs1);
    if (allocId >= 0) {
        s.consumed[allocId].push_back(block);
        CFG_DEBUG_PRINT("DropElaboration", "  consumed: alloc_id=%d (returned via COPY %s pattern)\n",
                       allocId, instr.isRdFP() ? "XMM0" : "RAX");
    } else {
        // Trace through MOV_RM loads: if rs1 was loaded from a stack
        // slot (e.g. MOV_RM r27, [RBP-8]), map back to the alloc.
        auto stackIt = s.regToStackOffset.find(instr.rs1);
        if (stackIt != s.regToStackOffset.end()) {
            auto allocIt = s.allStackOffsetToAllocId.find(stackIt->second);
            if (allocIt != s.allStackOffsetToAllocId.end()) {
                s.consumed[allocIt->second].push_back(block);
                CFG_DEBUG_PRINT("DropElaboration", "  consumed: alloc_id=%d (returned via COPY %s, stack [RBP%+d])\n",
                               allocIt->second, instr.isRdFP() ? "XMM0" : "RAX", stackIt->second);
            }
        }
    }
}

void DropElaboration::scanInlineDrop(OwnershipScanState& s, CFGBlock* block, const Instruction& instr) {
    // Inline DROP instructions (emitted by IRGen for assignment) consume their target
    if (instr.op == OpRegistry::DROP && instr.rd != NO_REG) {
        int allocId = vrInt::get(s.regToAllocId, instr.rd);
        if (allocId >= 0) {
            s.consumed[allocId].push_back(block);
            CFG_DEBUG_PRINT("DropElaboration", "  consumed: alloc_id=%d (inline DROP)\n",
                           allocId);
        }
    }
}

// Is the slot's value still needed once control leaves `defBlock`?
//
// This is the fact that separates the two things that both fail the dominance
// test at a scope exit:
//   - a DEAD branch-local temporary (the `big(1)` argument in
//     `c ? one(big(1)) : one(big(2))`) -- nothing reads it after the branch, so
//     the branch's end is exactly where it should die; and
//   - the branch's own RESULT -- moved into the merge register with no
//     CONSUME_SLOT, so it looks unconsumed while being read immediately after.
//
// Dominance cannot tell them apart, so on dominance alone the pass can only
// decline both and leak the first. Two ways the value can escape, and both must be
// checked: the slot's OFFSET referenced from another block, or a register
// holding the slot's ADDRESS still live when the block exits.
// Every block `from` reaches by following successors. The walk does not continue THROUGH a
// block of `stops` (it may start in one, and then goes nowhere, or end at one); `from` is in
// the set only when a path leads back to it. One walk answers every target from `from`: a
// walk a target was the context squared (dag_pack_cuda's open_with, a scope end a `!`:
// 827,494 walks, 1.09 billion block visits, 35 s; 2026-11-19).
static std::unordered_set<CFGBlock*> reachableAvoiding(CFGBlock* from, const std::unordered_set<CFGBlock*>& stops) {
    std::unordered_set<CFGBlock*> reached;
    if (!from) return reached;
    CFG_PASS_COUNT("Drop::Ins.ReachWalks(1ms=1)", 1);
    std::unordered_set<CFGBlock*> expanded{from};
    std::vector<CFGBlock*> work{from};
    while (!work.empty()) {
        CFGBlock* b = work.back();
        work.pop_back();
        if (stops.count(b)) continue;
        for (CFGBlock* s : b->successors) {
            reached.insert(s);
            if (expanded.insert(s).second) work.push_back(s);
        }
    }
    CFG_PASS_COUNT("Drop::Ins.ReachVisits(1ms=1)", expanded.size());
    return reached;
}

// Can `from` reach `to` by following successors? Dominance alone cannot tell a
// block that runs strictly BEFORE another from one that ALSO runs after it on a
// later loop iteration; this can. (reachableAvoiding's walk, its stops.)
static bool canReachBlock(CFGBlock* from, CFGBlock* to, const std::unordered_set<CFGBlock*>& stops) {
    if (!from || !to) return false;
    return reachableAvoiding(from, stops).count(to) > 0;
}

// Every SCOPE_END's block, by scope. A scope has one per way out of it: its own end, and one
// ahead of each break, continue and return that leaves it (an inlined body's returns included).
static std::unordered_map<int64_t, std::vector<CFGBlock*>> collectScopeEndBlocks(CFG& cfg) {
    std::unordered_map<int64_t, std::vector<CFGBlock*>> ends;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const auto& instr : blk->irBlock->instructions)
            if (instr.op == OpRegistry::SCOPE_END) ends[instr.imm].push_back(blk.get());
    }
    return ends;
}

// Is instruction `i` the head of the ZERO-INIT PAIR for this slot -- a `lea` of
// the slot immediately feeding a full-size `mem_zero`?
//
// allocOwnedSlot emits this pair to make an owned temp's slot safe to drop on any
// path, and anchors it in the scope's BEGIN block (the loop body, for a loop-body
// scope). It is not a use of the value: it is a full overwrite, so it KILLS.
// The slot offset rides on the LEA, not on the MEM_ZERO whose operand is the
// register, which is why testing the MEM_ZERO alone matches nothing.
static bool isZeroInitPairAt(const std::vector<Instruction>& ins, size_t i,
                             const TrackedAllocation& alloc) {
    if (ins[i].op != Op::LEA_R || ins[i].rd == NO_REG || i + 1 >= ins.size()) return false;
    const Instruction& nxt = ins[i + 1];
    return nxt.op == OpRegistry::MEM_ZERO &&
           static_cast<size_t>(nxt.imm) == alloc.type->size &&
           (nxt.rd == ins[i].rd || nxt.rs1 == ins[i].rd);
}

// The block holding this slot's zero-init pair, or nullptr if it has none.
//
// `allocOwnedSlot` emits that pair once per scope activation, so if it lives in a
// block that DOMINATES a drop point, the slot is guaranteed to be either zeroed
// or constructed there -- and a zeroed one is a null-drop. That is what makes a
// drop safe on a path where the value was never built.
// Which registers hold a frame slot's address, and which slot's: every definition of the
// register in the function a frame-slot LEA of that one offset. A zero-init is recognized by
// that, not by a LEA right before its MEM_ZERO: at -O2 LICM hoists a slot's LEA out of a loop and
// CSE replaces the body's own LEA with a copy of the hoisted one (`REUSE (redundant)`), which
// CopyProp forwards into the MEM_ZERO, so the pair allocOwnedSlot emitted is no longer adjacent
// though it still zeroes the slot. Matched by adjacency, it was not found, the guard below refused
// the drop, and the slot leaked (a buffer literal of owned elements in a ternary arm of a loop).
struct SlotAddrRegs {
    std::unordered_map<VReg, int32_t> slotOf;   // a register holding one slot's address only
    std::unordered_set<VReg> other;             // defined by anything else as well
    void note(const Instruction& in) {
        const VReg d = InstrAccess::getDef(in);
        if (d == NO_REG || other.count(d)) return;
        const std::optional<int32_t> off = in.op == Op::LEA_R ? stackLocalOffset(in) : std::nullopt;
        auto it = slotOf.find(d);
        if (!off || (it != slotOf.end() && it->second != *off)) {
            if (it != slotOf.end()) slotOf.erase(it);
            other.insert(d);
            return;
        }
        slotOf.emplace(d, *off);
    }
    void noteAll(const CFG& cfg) {
        for (const auto& bb : cfg.blocks)
            for (const auto& in : bb->irBlock->instructions) note(in);
    }
    // The (slot offset, bytes) a MEM_ZERO through a slot address zeroes, if `in` is one.
    std::optional<std::pair<int32_t, uint64_t>> zeroed(const Instruction& in) const {
        if (in.op != OpRegistry::MEM_ZERO) return std::nullopt;
        auto it = slotOf.find(in.rs1);
        if (it == slotOf.end()) return std::nullopt;
        return std::make_pair(it->second, static_cast<uint64_t>(in.imm));
    }
};

static CFGBlock* zeroInitBlockFor(CFG& cfg, const TrackedAllocation& alloc) {
    if (!alloc.hasStackStorage) return nullptr;
    SlotAddrRegs slots;
    slots.noteAll(cfg);
    const std::pair<int32_t, uint64_t> want{alloc.stackOffset, static_cast<uint64_t>(alloc.type->size)};
    for (auto& bb : cfg.blocks)
        for (const auto& in : bb->irBlock->instructions)
            if (slots.zeroed(in) == want) return bb.get();
    return nullptr;
}

// zeroInitBlockFor's answer without its scan. That scan read every instruction in the
// function for every allocation at every scope end -- allocations x function, the
// quadratic in Drop::InsertDrops -- so this keeps, per (slot offset, size), the block of
// every zero-init pair, current as insertDropsAtScopeEnd splits blocks and inserts drops,
// and answers with the one earliest in cfg.blocks, exactly what the scan returns.
// Checked against the scan under PHORM_VERIFY.
struct ZeroInitIndex {
    using Key = std::pair<int32_t, uint64_t>;   // (stack offset, bytes zeroed)
    std::map<Key, std::vector<CFGBlock*>> where;          // one entry per zero-init
    std::unordered_map<const CFGBlock*, size_t> position; // index in cfg.blocks
    SlotAddrRegs slots;                                    // the registers holding a slot's address

    // The zero-init at ins[i], if it is one (SlotAddrRegs::zeroed: a MEM_ZERO through a slot's address).
    std::optional<Key> keyAt(const std::vector<Instruction>& ins, size_t i) const { return slots.zeroed(ins[i]); }
    explicit ZeroInitIndex(CFG& cfg) {
        slots.noteAll(cfg);   // every definition first: a LEA may follow its MEM_ZERO in block order
        for (size_t p = 0; p < cfg.blocks.size(); ++p) {
            CFGBlock* b = cfg.blocks[p].get();
            position[b] = p;
            const auto& ins = b->irBlock->instructions;
            for (size_t i = 0; i < ins.size(); ++i)
                if (auto k = keyAt(ins, i)) where[*k].push_back(b);
        }
    }
    void notePosition(CFGBlock* b, size_t p) { position[b] = p; }
    // Zero-inits among b[from, to) -- newly inserted instructions, whose definitions are noted
    // first (an inserted MEM_ZERO's LEA comes with it).
    void addRange(CFGBlock* b, size_t from, size_t to) {
        const auto& ins = b->irBlock->instructions;
        for (size_t i = from; i < to && i < ins.size(); ++i) slots.note(ins[i]);
        for (size_t i = from; i < to && i < ins.size(); ++i)
            if (auto k = keyAt(ins, i)) where[*k].push_back(b);
    }
    // One pair with this key moved from `from` to `to` (a split's continuation).
    void move(const Key& k, CFGBlock* from, CFGBlock* to) {
        auto it = where.find(k);
        if (it == where.end()) throw std::logic_error("ZeroInitIndex::move: unknown pair");
        for (CFGBlock*& b : it->second)
            if (b == from) { b = to; return; }
        throw std::logic_error("ZeroInitIndex::move: pair not in the source block");
    }
    CFGBlock* firstFor(const TrackedAllocation& alloc) const {
        if (!alloc.hasStackStorage) return nullptr;
        auto it = where.find(Key{alloc.stackOffset, static_cast<uint64_t>(alloc.type->size)});
        if (it == where.end()) return nullptr;
        CFGBlock* best = nullptr;
        size_t bestPos = 0;
        for (CFGBlock* b : it->second) {
            const size_t p = position.at(b);
            if (!best || p < bestPos) { best = b; bestPos = p; }
        }
        return best;
    }
    // Some zero-init pair of the allocation's slot in a block dominating `target`: every path to
    // it zeroed the slot. Asked of each block rather than of the first in block order, which is
    // IRGen's layout only until a pass splits a block and appends its tail (a kill's unwind edges).
    bool anyDominates(const TrackedAllocation& alloc, const CFGBlock* target) const {
        if (!alloc.hasStackStorage) return false;
        auto it = where.find(Key{alloc.stackOffset, static_cast<uint64_t>(alloc.type->size)});
        if (it == where.end()) return false;
        for (CFGBlock* b : it->second)
            if (DominanceAnalysis::dominates(b, target)) return true;
        return false;
    }
};

// The blocks a dead-slot candidate's def block dominates, plus a by-block-id membership table.
struct DeadSlotRegionSet {
    std::vector<CFGBlock*> region;
    std::vector<char> inRegionById;
    bool contains(CFGBlock* b) const {
        return b->id < inRegionById.size() && inRegionById[b->id] != 0;
    }
};

// Phase 1 of regionExitsForDeadSlot: the region defBlock dominates.
DeadSlotRegionSet buildDeadSlotRegion(CFG& cfg, CFGBlock* defBlock) {
    // The REGION is every block defBlock dominates -- the whole branch, which
    // is several blocks once a call inside it is inlined (`inline.exit.N`).
    // Asking only about defBlock itself is not enough: the temp's LEA and its
    // use land in different blocks of the same branch.
    // Membership by BLOCK ID, not a linear find. This runs once per tracked
    // allocation and the escape scan below asks inRegion once per INSTRUCTION IN
    // THE FUNCTION, so a find would make it O(allocs x instructions x |region|) --
    // costly in a function with many managed temporaries.
    DeadSlotRegionSet set;
    set.inRegionById.assign(cfg.blocks.size() + 1, 0);
    for (auto& b : cfg.blocks) {
        if (DominanceAnalysis::dominates(defBlock, b.get())) {
            set.region.push_back(b.get());
            if (b->id < set.inRegionById.size()) set.inRegionById[b->id] = 1;
        }
    }
    return set;
}

// Phase 2: true if any reference to the slot sits outside the region (the value escapes it).
bool deadSlotReferencedOutsideRegion(CFG& cfg, const TrackedAllocation& alloc, CFGBlock* defBlock,
                                     const DeadSlotRegionSet& reg) {
    // Every reference to the slot must be INSIDE the region: one outside means
    // the value outlives the branch, which is the branch's own result being read
    // at the merge. That is the case this must not touch.
    for (auto& b : cfg.blocks) {
        // HOISTED: loop-invariant per block. Inside the region every instruction
        // would take the `continue` anyway, so the block can never produce an
        // escape.
        if (reg.contains(b.get())) continue;
        // Same for the strictly-before test further down, but evaluated LAZILY:
        // dominates + canReachBlock are not cheap, and hoisting them eagerly would
        // charge every block in the function even when none of its instructions
        // touches this slot. -1 unknown, 0 no, 1 yes.
        int strictlyBefore = -1;
        const auto& blkIns = b->irBlock->instructions;
        for (size_t ii = 0; ii < blkIns.size(); ++ii) {
            const auto& instr = blkIns[ii];
            auto off = stackLocalOffset(instr);
            if (!off || *off != alloc.stackOffset) continue;
            // THE ZERO-INIT IS `lea <reg>, slot` FOLLOWED BY `mem_zero [<reg>]`,
            // and it is not a use of the value -- it is what makes the slot safe.
            // The offset lives on the LEA, not on the MEM_ZERO (whose operand is
            // the register), so testing the MEM_ZERO's own slot offset matches
            // nothing. allocOwnedSlot anchors this pair in the scope's BEGIN
            // block, which for a loop-body scope is the loop body, so it always
            // lands outside the region and would read as an escape.
            if (isZeroInitPairAt(blkIns, ii, alloc)) continue;
            // A full-size MEM_ZERO CANNOT READ the value, so it is never an
            // escape -- it is the initialisation. allocOwnedSlot anchors every
            // owned temp's zero-init in the scope's BEGIN block, which for a
            // loop-body scope is the loop body itself, so this reference sits
            // outside the region by construction, and the cycle-aware
            // "strictly before" rule below does not exempt it.
            if (instr.op == OpRegistry::MEM_ZERO &&
                static_cast<size_t>(instr.imm) == alloc.type->size) continue;
            // A block that DOMINATES defBlock runs strictly before it, so its
            // reference cannot be a use of the finished value. This is not a
            // corner case: `allocOwnedSlot` hoists every owned temp's zero-init
            // to the scope's begin block, so the slot is always "referenced" in
            // `entry`. Counting that as an escape would reject every candidate.
            //
            // "STRICTLY BEFORE" IS ONLY TRUE WITHOUT A CYCLE. In a loop,
            // `for.body` dominates a defBlock inside the body AND runs again
            // after it on the next iteration, so its reference IS a use of the
            // finished value. Exempting it would let the drop land before the
            // back edge and the next iteration read freed memory. Only exempt a
            // dominator that defBlock CANNOT reach, which is what makes "before"
            // mean before.
            if (strictlyBefore < 0) {
                strictlyBefore = (DominanceAnalysis::dominates(b.get(), defBlock) &&
                                  !canReachBlock(defBlock, b.get(), {})) ? 1 : 0;
            }
            // `break`, not `continue`: the answer is a property of the BLOCK, so if
            // it holds, every remaining instruction here would take the same branch.
            if (strictlyBefore) break;
            CFG_DEBUG_PRINT("DropElaboration",
                "      [region] alloc_id=%d referenced OUTSIDE region in %s by `%s` "
                "[off=%d slot=%d slotForm=%d] -- escapes\n",
                alloc.allocId, b->label().c_str(), renderInstr(instr).c_str(),
                (int)*off, (int)alloc.stackOffset, slotAddress(instr) ? 1 : 0);
            return true;
        }
    }
    return false;
}

// Phase 3a: the registers that hold the slot's address (seeded from every LEA of it).
std::set<VReg> deadSlotSeedAddrRegs(CFG& cfg, const TrackedAllocation& alloc) {
    // A register carrying the slot's ADDRESS out of the region escapes too --
    // the offset never appears again, but the value is still reachable through
    // it. Checking only the LEA's own register is not enough: the address gets
    // COPIED, and the copy is what survives. Close over register moves until the
    // derived set stops growing, then ask whether ANY of them is live where
    // control leaves the region.
    // SEEDED FROM THE WHOLE FUNCTION, NOT THE REGION. The question this set
    // exists to answer is "does the slot's address survive in a register", and
    // an address is taken wherever it is taken -- restricting the seed to the
    // region can only miss LEAs, never add spurious ones. It would miss the one
    // that matters: `allocOwnedSlot` anchors an owned temp's slot in the SCOPE's
    // begin block, which for a loop-body scope is the loop body, and the loop
    // body does not sit in a region rooted at a block inside the body. With no
    // seed, every escape and liveness test below iterates an empty set, finds
    // nothing, and authorises the drop by default, while the address is live
    // across the back edge.
    std::set<VReg> addrRegs;
    for (auto& bb : cfg.blocks) {
        for (const auto& instr : bb->irBlock->instructions) {
            auto off = stackLocalOffset(instr);
            if (off && *off == alloc.stackOffset &&
                instr.op == Op::LEA_R && instr.rd != NO_REG) {
                addrRegs.insert(instr.rd);
            }
        }
    }
    return addrRegs;
}

// Phase 3b: close addrRegs over register-to-register copies (the copy graph is cached per function).
void deadSlotCloseAddrRegs(CFG& cfg, std::set<VReg>& addrRegs) {
    CFG_PASS_TIME("Drop::DeadSlot::CopyClosure");
    // TRANSITIVE CLOSURE OVER COPY EDGES, computed as a graph walk rather than by
    // re-scanning the function until nothing changes.
    //
    // THE COPY GRAPH IS BUILT ONCE PER FUNCTION, not once per allocation: the
    // relation `src -> rd` for every register-to-register copy does not depend on
    // which allocation is asking -- only the SEED does -- and this routine runs once
    // per tracked allocation, hundreds of times in a function with many managed
    // temporaries. A per-call hash-map adjacency costs more than the linear
    // re-scans it removes (hashing and a vector per source, paid per allocation);
    // dense vreg ids make the CSR below cheap.
    //
    // INVALIDATION: insertDropsAtScopeEnd splices drop blocks WHILE this runs, and
    // a stale graph is dangerous in the unsafe direction -- missing edges mean
    // missing addrRegs, which means missing an escape, which authorises a drop that
    // should have been declined. So the cache is keyed on a signature that any
    // splice necessarily changes (block count plus total instruction count) and
    // rebuilt when it moves. Computing the signature is O(blocks), so a
    // rebuild-every-call worst case is no worse than a scan per call.
    struct CopyGraph {
        size_t blocks = 0, instrs = 0;
        bool   built  = false;
        std::vector<uint32_t> head;   // CSR offsets by src vreg, size maxReg + 2
        std::vector<VReg>     dst;    // edge targets
    };
    static thread_local CopyGraph g;

    size_t nb = 0, ni = 0;
    for (auto& bb : cfg.blocks) {
        ++nb;
        if (bb->irBlock) ni += bb->irBlock->instructions.size();
    }
    if (!g.built || g.blocks != nb || g.instrs != ni) {
        // Counting sort over DENSE vreg ids: no hashing, and the buffers keep their
        // capacity across calls so there is no allocation after warm-up.
        size_t maxReg = 0;
        for (auto& bb : cfg.blocks) {
            if (!bb->irBlock) continue;
            for (const auto& instr : bb->irBlock->instructions) {
                if (instr.rd != NO_REG && static_cast<size_t>(instr.rd.num()) > maxReg)
                    maxReg = static_cast<size_t>(instr.rd.num());
                VReg s = InstrAccess::copySource(instr);
                if (s != NO_REG && static_cast<size_t>(s.num()) > maxReg)
                    maxReg = static_cast<size_t>(s.num());
            }
        }
        g.head.assign(maxReg + 2, 0);
        for (auto& bb : cfg.blocks) {
            if (!bb->irBlock) continue;
            for (const auto& instr : bb->irBlock->instructions) {
                if (instr.rd == NO_REG) continue;
                VReg s = InstrAccess::copySource(instr);
                if (s != NO_REG) ++g.head[static_cast<size_t>(s.num()) + 1];
            }
        }
        for (size_t i = 1; i < g.head.size(); ++i) g.head[i] += g.head[i - 1];
        g.dst.assign(g.head.back(), NO_REG);
        std::vector<uint32_t> fill(g.head.begin(), g.head.end() - 1);
        for (auto& bb : cfg.blocks) {
            if (!bb->irBlock) continue;
            for (const auto& instr : bb->irBlock->instructions) {
                if (instr.rd == NO_REG) continue;
                // `copySource` is the shared "is this a register-to-register copy"
                // atom -- the same one TCO and the loop passes use to chase a vreg
                // to its origin.
                VReg s = InstrAccess::copySource(instr);
                if (s != NO_REG) g.dst[fill[static_cast<size_t>(s.num())]++] = instr.rd;
            }
        }
        g.blocks = nb;
        g.instrs = ni;
        g.built  = true;
    }

    // Same closure the fixpoint converged to, reached as a worklist walk: the
    // `rd == NO_REG` and already-present guards are subsumed by only enqueueing
    // registers newly inserted into addrRegs.
    {
        std::vector<VReg> work(addrRegs.begin(), addrRegs.end());
        const size_t lim = g.head.empty() ? 0 : g.head.size() - 1;
        while (!work.empty()) {
            VReg cur = work.back();
            work.pop_back();
            const size_t s = static_cast<size_t>(cur.num());
            if (s >= lim) continue;
            for (uint32_t k = g.head[s]; k < g.head[s + 1]; ++k) {
                if (addrRegs.insert(g.dst[k]).second) work.push_back(g.dst[k]);
            }
        }
    }
}

// Phase 4: true if an address register really escapes, or is live where control leaves the region.
// escapeInfo is null when no escape analysis result is held.
bool deadSlotAddrRegsEscape(const TrackedAllocation& alloc, const std::set<VReg>& addrRegs,
                            const EscapeInfo* escapeInfo, const DeadSlotRegionSet& reg) {
    CFG_PASS_TIME("Drop::DeadSlot::AddrEscape");
    // Any address register that ESCAPES is disqualifying wherever it happens:
    // stored into a struct, captured by a closure, handed to something that
    // keeps it. Liveness alone cannot see those -- the register can be dead at
    // the region exit while the address it held lives on inside another object.
    // The REASONS matter, not the summary state.
    //
    // `escapes()` is true for MayEscape, and EscapeAnalysis marks every CALL
    // ARGUMENT MayEscape -- so a by-value struct handed to a callee that merely
    // copies it counts as escaping. Testing the summary would decline
    // everything at -O0, where nothing is inlined and every such argument is a
    // real call, while -O2 (same code, calls inlined) drops: two opt levels
    // disagreeing about a memory-safety decision.
    //
    // `addressTaken` is likewise useless here: the register set was BUILT from
    // LEAs of the slot, so it is true by construction.
    //
    // What genuinely disqualifies: the address stored into something that
    // outlives the block, captured by a closure, returned, or a definite escape.
    if (escapeInfo) {
        for (VReg r : addrRegs) {
            const VarEscapeInfo* vi = escapeInfo->getVarInfo(r);
            const bool realEscape = vi && (vi->state == EscapeState::Escapes ||
                                           vi->storedToHeap || vi->capturedByClosure ||
                                           vi->returnedFromFunction);
            if (realEscape) {
                CFG_DEBUG_PRINT("DropElaboration",
                    "      [region] alloc_id=%d addr r%u escapes (%s%s%s%s) -- declining\n",
                    alloc.allocId, r.num(),
                    vi->state == EscapeState::Escapes ? "definite " : "",
                    vi->storedToHeap ? "storedToHeap " : "",
                    vi->capturedByClosure ? "capturedByClosure " : "",
                    vi->returnedFromFunction ? "returned" : "");
                return true;
            }
        }
    }
    for (CFGBlock* b : reg.region) {
        bool leavesRegion = false;
        for (CFGBlock* s : b->successors) if (!reg.contains(s)) leavesRegion = true;
        if (!leavesRegion) continue;
        for (VReg r : addrRegs) {
            const bool liveOut = LivenessAnalysis::isLiveAtExit(b, r.num());
            // Printed either way: "is the address still live where control leaves
            // the region" is the question the whole placement turns on, and a
            // FALSE here means something else keeps the slot reachable (a fresh
            // LEA on the next iteration, say) rather than that the slot is safe.
            CFG_DEBUG_PRINT("DropElaboration",
                "      [addr] alloc_id=%d r%u isLiveAtExit(%s)=%d\n",
                alloc.allocId, r.num(), b->label().c_str(), liveOut ? 1 : 0);
            if (liveOut) {
                CFG_DEBUG_PRINT("DropElaboration",
                    "      [region] alloc_id=%d addr r%u live leaving %s -- escapes\n",
                    alloc.allocId, r.num(), b->label().c_str());
                return true;
            }
        }
    }
    return false;
}

// Phase 5: backward liveness of the slot over the CFG; returns the region blocks where the value dies.
std::vector<CFGBlock*> deadSlotExitBlocks(CFG& cfg, const TrackedAllocation& alloc,
                                          const DeadSlotRegionSet& reg) {
    CFG_PASS_TIME("Drop::DeadSlot::SlotLiveness");
    // WHERE THE VALUE DIES IS A LIVENESS QUESTION, SO ASK IT AS ONE.
    //
    // Structural rules -- single exit, no back edges, "a dominator runs
    // strictly before" -- are all approximations of "is this slot still
    // needed", and each one is wrong for some shape: a temp read on the NEXT
    // iteration through the loop header, or a comptime sigil handler's RESULT
    // dropped before the freeze captures it, which bakes garbage into the
    // program.
    //
    // A backward liveness dataflow over the slot answers all of them at once and
    // handles loops by construction: a read in `for.body` propagates back across
    // the back edge, so `liveOut` at the latch is true and no drop is placed
    // there. Any reference to the slot counts as a USE. Deliberately
    // conservative: the failure mode is a surviving leak, never a premature free.
    //
    // A KILL SET IS NOT SOUND AT BLOCK GRANULARITY. The candidate would be the
    // full-size MEM_ZERO allocOwnedSlot anchors in the scope's begin block -- the
    // one write that overwrites the whole value and re-runs each loop activation.
    // But that MEM_ZERO is not always the hoisted init -- the shallow-move idiom
    // emits memcpy-then-zero of the SOURCE too -- and a per-block flag cannot tell
    // which references sit before or after it. Closing the loop case that way
    // needs per-INSTRUCTION positions, not a per-block kill flag.
    // Per block: does it reference the slot at all? ANY reference counts, the
    // zero-init included -- there is no kill term (see below), so there is
    // nothing to distinguish here.
    //
    // NO KILL TERM, and it is not needed. ANY reference keeps the slot live, so
    // this over-approximates and its failure mode is a surviving leak, never a
    // premature free.
    //
    // Without a kill, a block's own use is reachable from its own exit around the
    // back edge, so every slot used anywhere in a loop reads as live at every
    // region exit in it. That loop case is closed elsewhere: the scope-exit guard
    // drops when the slot's ZERO-INIT DOMINATES the drop point, which needs no
    // claim about liveness at all. Check that guard before adding a kill here to
    // chase a leak.
    //
    // WITH NO KILL, LIVENESS IS REVERSE REACHABILITY: the slot is live into a
    // block exactly when that block can reach a block that uses it
    // (liveIn = uses | OR(liveIn of successors) has that as its least fixpoint).
    // So it is one backward walk from the using blocks, linear in blocks and
    // edges. It was the fixpoint swept in block order -- a backward problem swept
    // forwards, over hash maps -- and this runs once per tracked allocation: 7.2
    // of the 9.0 s a 2026-11-08 dag_pack_cuda.open_with spent in its backend.
    // The reverse edges come from `successors`, the edges the fixpoint read.
    size_t idBound = 0;
    for (auto& bb : cfg.blocks) if (bb->id + 1 > idBound) idBound = bb->id + 1;
    std::vector<char> usesSlot(idBound, 0), liveIn(idBound, 0);
    std::vector<uint32_t> predHead(idBound + 1, 0);
    std::vector<CFGBlock*> work;
    for (auto& bb : cfg.blocks) {
        for (CFGBlock* s : bb->successors) if (s->id < idBound) ++predHead[s->id + 1];
        const auto& ins = bb->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            auto off = stackLocalOffset(ins[i]);
            if (!off || *off != alloc.stackOffset) continue;
            usesSlot[bb->id] = 1;
            liveIn[bb->id] = 1;
            work.push_back(bb.get());
            break;
        }
    }
    for (size_t i = 1; i < predHead.size(); ++i) predHead[i] += predHead[i - 1];
    std::vector<CFGBlock*> preds(predHead.back(), nullptr);
    {
        std::vector<uint32_t> fill(predHead.begin(), predHead.end() - 1);
        for (auto& bb : cfg.blocks)
            for (CFGBlock* s : bb->successors) if (s->id < idBound) preds[fill[s->id]++] = bb.get();
    }
    while (!work.empty()) {
        CFGBlock* b = work.back();
        work.pop_back();
        for (uint32_t k = predHead[b->id]; k < predHead[b->id + 1]; ++k) {
            CFGBlock* p = preds[k];
            if (liveIn[p->id]) continue;
            liveIn[p->id] = 1;
            work.push_back(p);
        }
    }
    auto liveOut = [&](const CFGBlock* b) {
        for (CFGBlock* s : b->successors) if (s->id < idBound && liveIn[s->id]) return true;
        return false;
    };
    // THE DATAFLOW ITSELF, per block, because every placement decision below is
    // a consequence of it. `inRegion` and `leavesRegion` are printed alongside so
    // a chosen exit can be read straight off the table rather than re-derived.
    for (auto& bb : cfg.blocks) {
        CFGBlock* b = bb.get();
        const bool lo = liveOut(b);
        if (!usesSlot[b->id] && !liveIn[b->id] && !lo) continue;
        bool leaves = false;
        for (CFGBlock* s : b->successors) if (!reg.contains(s)) { leaves = true; break; }
        CFG_DEBUG_PRINT("DropElaboration",
            "      [live] alloc_id=%d %-22s uses=%d liveIn=%d liveOut=%d"
            " inRegion=%d leavesRegion=%d\n",
            alloc.allocId, b->label().c_str(), usesSlot[b->id] ? 1 : 0,
            liveIn[b->id] ? 1 : 0, lo ? 1 : 0,
            reg.contains(b) ? 1 : 0, leaves ? 1 : 0);
    }

    // The value dies at the end of any region block that references it and whose
    // successors never reference it again. That is the LAST USE on each path, and
    // a repeat drop where two such blocks feed one another is a null-drop.
    //
    // BOTH conditions:
    //
    //   leaves the region -- control is on its way out, so this is a boundary
    //     and not an interior point. Dropping at every last-use block instead
    //     would free the value where it is HANDED OVER.
    //
    //   not live on the way out -- nothing downstream reads the slot again.
    //     A loop latch fails it, because the body's read carries back across
    //     the back edge; a short-circuit's two exits both pass it and both get
    //     a drop, which is the leak this exists to close.
    std::vector<CFGBlock*> exits;
    for (CFGBlock* b : reg.region) {
        bool leavesRegion = false;
        for (CFGBlock* s : b->successors) if (!reg.contains(s)) { leavesRegion = true; break; }
        if (!leavesRegion) continue;
        if (!liveOut(b)) exits.push_back(b);
    }
    return exits;
}

// Phase 6 (debug only): name a producer that moved bytes out of the slot without recording a CONSUME_SLOT.
void deadSlotReportUnrecordedMoves(CFG& cfg, const TrackedAllocation& alloc,
                                   const std::set<VReg>& addrRegs,
                                   const std::vector<CFGBlock*>& exits,
                                   const CallableRegistry* callables) {
    CFG_PASS_TIME("Drop::DeadSlot::UnrecordedMoves");
    // A SHALLOW BYTE COPY OUT OF THIS SLOT WITH NO CONSUME_SLOT TO RECORD IT
    // means the bytes have two owners, and authorising a drop here frees what
    // the other owner still reads -- a crash far away. Name the producer that
    // failed to record the transfer.
    if (!exits.empty()) {
        bool recorded = false;
        for (auto& bb : cfg.blocks)
            for (const auto& in : bb->irBlock->instructions)
                if (in.op == OpRegistry::CONSUME_SLOT && in.markerSlotOffset() == alloc.stackOffset)
                    recorded = true;
        if (!recorded) {
            for (auto& bb : cfg.blocks) {
                for (const auto& in : bb->irBlock->instructions) {
                    // Either form of a shallow move: the MEM_COPY op (rs2 is the
                    // source address; every copy IRGen makes, any size) or a
                    // mem_copy CALL the program makes itself (arg 1 is the source),
                    // known by its target.
                    const bool movesOut =
                        (in.op == OpRegistry::MEM_COPY && addrRegs.count(in.rs2)) ||
                        (in.op == OpRegistry::CALL && in.callArgs.size() >= 2 &&
                         callTargetOf(in, *callables) == callables->builtins().mem_copy &&
                         addrRegs.count(in.callArgs[1]));
                    if (!movesOut) continue;
                    CFG_DEBUG_PRINT("DropElaboration",
                        "      [region] alloc_id=%d UNRECORDED SHALLOW MOVE out of [RBP%+d]"
                        " in %s by `%s` -- a drop here frees a value still owned elsewhere\n",
                        alloc.allocId, (int)alloc.stackOffset, bb->label().c_str(),
                        renderInstr(in).c_str());
                }
            }
        }
    }
}

std::vector<CFGBlock*> DropElaboration::regionExitsForDeadSlot(CFG& cfg, const TrackedAllocation& alloc,
                                                               CFGBlock* defBlock) const {
    if (!defBlock || !alloc.hasStackStorage) return {};
    CFG_PASS_TIME("Drop::DeadSlot");

    const DeadSlotRegionSet reg = buildDeadSlotRegion(cfg, defBlock);
    CFG_DEBUG_PRINT("DropElaboration", "      [region] alloc_id=%d def=%s region=%zu blocks\n",
                    alloc.allocId, defBlock->label().c_str(), reg.region.size());
    if (deadSlotReferencedOutsideRegion(cfg, alloc, defBlock, reg)) return {};

    // Timed separately: a SEED SCAN over the whole function, per allocation.
    CFG_PASS_TIME("Drop::DeadSlot::AddrClose");
    std::set<VReg> addrRegs = deadSlotSeedAddrRegs(cfg, alloc);
    // HOW MANY ADDRESS REGISTERS THIS ACTUALLY FOUND. Every escape and liveness
    // check below iterates `addrRegs`, so an EMPTY set makes all of them vacuous
    // and the drop is authorised by default. That is invisible without saying so.
    CFG_DEBUG_PRINT("DropElaboration", "      [addr] alloc_id=%d seeded %zu addr regs from %zu region blocks\n",
                    alloc.allocId, addrRegs.size(), reg.region.size());
    // Timed apart from the seed scan above: the two costs have different causes
    // (a walk of every instruction for LEAs of ONE slot; the copy-graph closure).
    CFG_PASS_TIME("Drop::DeadSlot::AddrFix");
    deadSlotCloseAddrRegs(cfg, addrRegs);
    if (deadSlotAddrRegsEscape(alloc, addrRegs, haveEscapeInfo_ ? &escapeInfo_ : nullptr, reg))
        return {};

    std::vector<CFGBlock*> exits = deadSlotExitBlocks(cfg, alloc, reg);
    deadSlotReportUnrecordedMoves(cfg, alloc, addrRegs, exits, callables_);
    for (CFGBlock* b : exits)
        CFG_DEBUG_PRINT("DropElaboration", "      [region] alloc_id=%d dies at %s\n",
                        alloc.allocId, b->label().c_str());
    if (exits.empty())
        CFG_DEBUG_PRINT("DropElaboration", "      [region] alloc_id=%d dies at (none)\n",
                        alloc.allocId);
    return exits;
}

CFGBlock* DropElaboration::continuationRoot(CFGBlock* block) const {
    for (auto it = continuationOrigin_.find(block); it != continuationOrigin_.end();
         it = continuationOrigin_.find(block))
        block = it->second;
    return block;
}

// An allocId is "consumed" at `target` iff at least one of the
// blocks that fired a consume event for it either:
//   (a) dominates `target` -- consume already happened on every
//       path reaching target; OR
//   (b) is dominated by `target` -- consume is guaranteed to
//       happen later on every path leaving target, so dropping
//       here would free memory that's about to be physically
//       transferred. This handles inlined calls where
//       CONSUME_SLOT for the return-slot temp is emitted in the
//       caller's binding block (a successor of the inline-body
//       block containing the SCOPE_END).
//
// Path-sensitivity (not just "any consume anywhere") is required
// so `return a` in an if-branch doesn't suppress the drop of `b`
// when processing the else-branch's SCOPE_END -- neither block
// dominates the other.
bool isConsumedAt(const std::unordered_map<int, std::vector<CFGBlock*>>& consumed, int allocId,
                  CFGBlock* target) {
    // NOT CFG_PASS_TIMEd: the clock read per call costs more than this
    // function does (whole-compile DropElaboration 72.1 ms with the scope
    // against 60.1 without), so timing scopes go at phase boundaries.
    auto it = consumed.find(allocId);
    if (it == consumed.end()) return false;
    for (CFGBlock* consumer : it->second) {
        if (!consumer) continue;
        bool cDomT = DominanceAnalysis::dominates(consumer, target);
        bool tDomC = (consumer != target) &&
                     DominanceAnalysis::dominates(target, consumer);
        CFG_DEBUG_PRINT("DropElaboration",
            "      isConsumedAt: alloc_id=%d consumer=%s target=%s c->t=%d t->c=%d\n",
            allocId, consumer->label().c_str(), target->label().c_str(),
            (int)cDomT, (int)tDomC);
        if (cDomT || tDomC) return true;
    }
    return false;
}

// Insert `drop`'s instructions into `dieAt` before its unconditional tail.
void insertDropAtBlockTail(CFGBlock* dieAt, BasicBlock& drop, ZeroInitIndex& zeroInit) {
    auto& defInstrs = dieAt->irBlock->instructions;
    // Before the terminator: after the value is
    // constructed, before control leaves the block.
    //
    // DELIBERATELY ONLY the unconditional tail, not
    // every terminator. This lands the drop AFTER a
    // preceding Jcc, i.e. on the fall-through edge
    // alone, which is what these region-exit drops
    // want: widening it to `isBlockTerminator` so the
    // drop precedes the Jcc runs it on the taken edge
    // too and frees values still live there.
    // A drop that genuinely belongs to one edge of a
    // multi-successor block needs that edge SPLIT, not
    // an earlier insertion point.
    size_t at = defInstrs.size();
    while (at > 0 && (defInstrs[at - 1].isReturn() ||
                      defInstrs[at - 1].op == Op::X86_JMP ||
                      defInstrs[at - 1].op == Op::X86_RET)) {
        --at;
    }
    const size_t insertedFrom = at;
    for (auto& di : drop.instructions) {
        defInstrs.insert(defInstrs.begin() + at, di);
        ++at;
    }
    zeroInit.addRange(dieAt, insertedFrom, at);
}

// Does the allocation's own scope drop it on every path that built it? The SCOPE_END that
// asked is one its def block does not dominate, but a scope has an end per way out of it,
// and one left through an inlined body's early return has several. When the def block
// dominates every end it can reach before passing another, each path that built the value
// drops it at its scope end, and a drop where the value dies would be a SECOND one on that
// path: `Counted a = r!;` in an inlined body, where the `!`'s error return is the scope's
// other end, dropped `a` twice in one block.
bool DropElaboration::ownScopeEndsDropIt(const TrackedAllocation& alloc) {
    CFG_PASS_TIME("Drop::Ins.OwnScopeEnds");
    if (auto m = ownScopeEndsMemo_.find(alloc.allocId); m != ownScopeEndsMemo_.end()) return m->second;
    CFG_PASS_COUNT("Drop::Ins.OwnScopeEndsAnswered(1ms=1)", 1);
    const bool drops = [&] {
        auto it = scopeEndBlocks_.find(alloc.scopeId);
        if (it == scopeEndBlocks_.end() || !alloc.defBlock) return false;
        CFG_PASS_COUNT("Drop::Ins.OwnScopeEndsWalked(1ms=1)", it->second.size());
        std::unordered_set<CFGBlock*> dropping;
        for (CFGBlock* end : it->second)
            if (DominanceAnalysis::dominates(alloc.defBlock, end)) dropping.insert(end);
        if (dropping.empty()) return false;
        std::optional<std::unordered_set<CFGBlock*>> reached;   // walked at the first end that asks
        for (CFGBlock* end : it->second) {
            if (dropping.count(end)) continue;
            if (!reached) reached = reachableAvoiding(alloc.defBlock, dropping);
            if (reached->count(end)) return false;
        }
        return true;
    }();
    ownScopeEndsMemo_.emplace(alloc.allocId, drops);
    return drops;
}

bool DropElaboration::dropAtDefBlockEnd(CFG& cfg, const TrackedAllocation& alloc,
                                        const ConsumedMap& consumed, ZeroInitIndex& zeroInit) {
    bool modified = false;
    if (ownScopeEndsDropIt(alloc)) {
        CFG_DEBUG_PRINT("DropElaboration",
            "      alloc_id=%d def-block drop DECLINED: its own scope's ends drop it\n", alloc.allocId);
        return false;
    }
    // DROP IT AT THE END OF ITS DEFINING BLOCK when nothing
    // needs it afterwards.
    //
    // The value is not dropped HERE because it was not
    // necessarily allocated on this path. But it WAS on the
    // path through defBlock, and if it is dropped nowhere
    // else it simply leaks (a temporary built inside a
    // ternary branch, say).
    //
    // Two conditions, and both are load-bearing. Consumed
    // nowhere: a transfer means someone else owns the bytes
    // and dropping here double-frees. And a place to put it
    // (regionExitForDeadSlot): otherwise this is the branch's
    // own RESULT, live at the merge, and dropping it frees
    // the value the merge is about to read.
    //
    // Single-block drops only -- a multi-block teardown needs
    // the chain machinery below. Anything not covered keeps
    // leaking and says so in the disposition report rather
    // than being freed twice.
    const bool consumedAnywhere =
        consumed.count(alloc.allocId) && !consumed.at(alloc.allocId).empty();
    std::vector<CFGBlock*> dieAtAll =
        (!consumedAnywhere && !droppedAt_.count(alloc.allocId))
        ? regionExitsForDeadSlot(cfg, alloc, alloc.defBlock)
        : std::vector<CFGBlock*>{};
    // Say WHY the def-block fallback declined: otherwise a
    // surviving leak reports only "does not dominate" -- the
    // guard that sent it here -- and not which of the three
    // gates actually refused it.
    if (dieAtAll.empty()) {
        CFG_DEBUG_PRINT("DropElaboration",
            "      alloc_id=%d def-block drop DECLINED: %s\n", alloc.allocId,
            consumedAnywhere ? "consumed elsewhere"
            : droppedAt_.count(alloc.allocId) ? "already dropped"
            : "no region exit for dead slot");
        return false;
    }
    auto defDrops = createDropBlocks(alloc);
    if (defDrops.size() != 1) {
        CFG_DEBUG_PRINT("DropElaboration",
            "      alloc_id=%d def-block drop DECLINED: multi-block teardown (%zu blocks)\n",
            alloc.allocId, defDrops.size());
        return false;
    }
    // One drop at EVERY exit of the region. A path that
    // reaches two of them drops twice, which is a
    // null-drop the second time -- Phorm requires a
    // destructor to leave its value safe to drop again.
    for (CFGBlock* dieAt : dieAtAll) {
        if (!dieAt->irBlock) continue;
        insertDropAtBlockTail(dieAt, *defDrops[0], zeroInit);
        droppedAt_[alloc.allocId] = dieAt;
        modified = true;
        CFG_DEBUG_PRINT("DropElaboration",
            "      alloc_id=%d dead at end of %s -- dropped there\n",
            alloc.allocId, dieAt->label().c_str());
    }
    return modified;
}

std::vector<const TrackedAllocation*> DropElaboration::collectScopeDrops(
        CFG& cfg, const std::vector<TrackedAllocation>& scopeAllocs, const ConsumedMap& consumed,
        ZeroInitIndex& zeroInit, CFGBlock* block, CFGBlock* domTarget, bool& modified) {
    static const bool verifyZeroInit = kVerify.asBool();
    std::vector<const TrackedAllocation*> toDrop;
    for (const auto& alloc : scopeAllocs) {
        // Skip allocations consumed on this code path. The
        // consumed set is path-sensitive (keyed by the
        // consuming block), so a `return a` in if.then
        // doesn't suppress the drop of `b` when processing
        // if.end's SCOPE_END -- if.then doesn't dominate
        // if.end.
        if (isConsumedAt(consumed, alloc.allocId, domTarget)) {
            CFG_DEBUG_PRINT("DropElaboration", "      alloc_id=%d consumed on this path, skipping\n", alloc.allocId);
            continue;
        }
        // Skip allocations replaced by reassignment
        // The old value was destroyed by the explicit DROP before reassignment
        if (replacedAllocIds_.count(alloc.allocId)) {
            CFG_DEBUG_PRINT("DropElaboration", "      alloc_id=%d replaced by reassignment, skipping\n", alloc.allocId);
            continue;
        }
        // Only drop allocations whose defBlock dominates this block.
        // This guarantees the allocation was executed on every path
        // reaching this SCOPE_END. Without this check, early returns
        // would try to DROP allocations from later code paths.
        //
        // Do not relax this for "zero-inited" stack slots on the
        // theory that dropping a zeroed slot is a null-drop: that
        // frees garbage across nearly every self-test. The
        // zero-init is not reliably in place on the paths this
        // guard rejects, so control flow -- not the zeroing -- is
        // what makes a drop safe here. See the leak note in
        // IRGen::allocOwnedSlot for what this costs and why closing
        // it needs the drop placed at the defining block's end
        // rather than this check weakened.
        // UNLESS THE ZERO-INIT DOMINATES THE DROP POINT. "Not
        // reliably in place on the paths this guard rejects" is a
        // DOMINANCE property, so ask it. When `allocOwnedSlot`'s
        // pair sits in a block that dominates this drop point, every
        // path here has run it, so the slot holds either a
        // constructed value or zeroes, and a zeroed one is a
        // null-drop. That covers a temp built in a short-circuit RHS
        // inside a rotated loop, whose def cannot dominate the merge
        // by construction while its zero-init sits in `entry` and
        // dominates everything.
        // AND NOT CONSUMED ANYWHERE. Zero-init dominance says the slot
        // is safe to drop when the value was never BUILT; it says
        // nothing about a value that was built and then TRANSFERRED.
        // `isConsumedAt` above is path-sensitive, so a transfer on a
        // path that neither dominates nor is dominated by this exit
        // leaves the alloc un-consumed HERE while another owner holds
        // the bytes -- and dropping then double-frees (an NRVO'd
        // return value, for one). Same predicate the def-block
        // fallback below uses, for the same reason.
        const bool consumedAnywhereForZi =
            consumed.count(alloc.allocId) && !consumed.at(alloc.allocId).empty();
        CFGBlock* ziBlock = consumedAnywhereForZi ? nullptr
                                                  : zeroInit.firstFor(alloc);
        if (verifyZeroInit && !consumedAnywhereForZi &&
            ziBlock != zeroInitBlockFor(cfg, alloc))
            throw std::logic_error("DropElaboration: the zero-init index disagrees with "
                                   "the scan for alloc_id " + std::to_string(alloc.allocId));
        const bool zeroedOnEveryPath = ziBlock && zeroInit.anyDominates(alloc, domTarget);
        if (alloc.defBlock && !DominanceAnalysis::dominates(alloc.defBlock, domTarget) &&
            !zeroedOnEveryPath) {
            CFG_DEBUG_PRINT("DropElaboration", "      alloc_id=%d defBlock %s does not dominate %s, skipping\n",
                           alloc.allocId, alloc.defBlock->label().c_str(), block->label().c_str());
            // And why the zero-init did not stand in for it: consumed somewhere, no zero-init
            // pair found for the slot, or one in a block that does not dominate the drop.
            CFG_DEBUG_PRINT("DropElaboration", "      alloc_id=%d zero-init: %s%s%s\n", alloc.allocId,
                           consumedAnywhereForZi ? "not asked (consumed somewhere)"
                           : !ziBlock ? "no zero-init pair for [the slot, its size]" : "in ",
                           ziBlock && !consumedAnywhereForZi ? ziBlock->label().c_str() : "",
                           ziBlock && !consumedAnywhereForZi ? ", which does not dominate the drop" : "");
            skipped_[alloc.allocId] = "def " + std::string(alloc.defBlock->label().c_str()) +
                                      " does not dominate " + std::string(block->label().c_str());
            CFG_PASS_TIME("Drop::Ins.DropAtDefBlockEnd");
            CFG_PASS_COUNT("Drop::Ins.DropAtDefBlockEnds(1ms=1)", 1);
            if (dropAtDefBlockEnd(cfg, alloc, consumed, zeroInit)) modified = true;
            continue;
        }
        droppedAt_[alloc.allocId] = block;
        toDrop.push_back(&alloc);
    }
    return toDrop;
}

struct DropElaboration::ScopeDropEntry {
    const TrackedAllocation* alloc = nullptr;
    std::vector<std::unique_ptr<BasicBlock>> blocks;
};

bool DropElaboration::buildScopeDropEntries(const std::vector<const TrackedAllocation*>& toDrop,
                                            std::vector<ScopeDropEntry>& entries) {
    bool hasMultiBlock = false;
    for (auto it = toDrop.rbegin(); it != toDrop.rend(); ++it) {
        auto dropBlocks = createDropBlocks(**it);
        if (dropBlocks.empty()) continue;
        if (dropBlocks.size() > 1) hasMultiBlock = true;
        entries.push_back({*it, std::move(dropBlocks)});
    }
    return hasMultiBlock;
}

void DropElaboration::spliceDropChain(CFG& cfg, CFGBlock* block, size_t i, int64_t scopeId,
                                      std::vector<ScopeDropEntry>& entries, ZeroInitIndex& zeroInit) {
    auto& instructions = block->irBlock->instructions;
    // At least one multi-block entry: build a chain.
    // Split current block: [0..i) stays, [i..end) -> continuation.
    // Chain: current -> entry0 -> entry1 -> ... -> continuation.

    std::string contLabel = "drop.cont." + std::to_string(nextDropBlockId_++);
    auto contIR = std::make_unique<BasicBlock>(ISymbol::intern(contLabel));
    // Skip the current SCOPE_END (index i) when seeding the
    // continuation -- its drops have already been emitted in
    // the drop chain. If we copied it, the dynamic block
    // loop would rescan the continuation and emit duplicate
    // drops for the same scope. Outer SCOPE_ENDs that
    // followed in the original block (on early-return paths
    // through nested scopes) ARE copied and will be
    // processed when we reach the continuation.
    std::vector<ZeroInitIndex::Key> movedPairs;   // they follow the instructions
    for (size_t j = i + 1; j < instructions.size(); ++j)
        if (auto k = zeroInit.keyAt(instructions, j)) movedPairs.push_back(*k);
    std::vector<CFGBlock*> adoptedDrops;
    const size_t keptSize = i;
    contIR->instructions.assign(
        instructions.begin() + i + 1,
        instructions.end());
    BasicBlock* contIRPtr = contIR.get();

    // Truncate current block (drop the processed SCOPE_END too)
    instructions.resize(i);

    // Build chain: prevTail tracks the block to append to / jump from.
    BasicBlock* prevTail = block->irBlock;

    for (auto& entry : entries) {
        if (entry.blocks.size() == 1) {
            // Single-block: append instructions to prevTail
            for (auto& instr2 : entry.blocks[0]->instructions) {
                prevTail->instructions.push_back(instr2);
            }
        } else {
            // Multi-block: JMP from prevTail -> first drop block,
            // merge block becomes new prevTail.
            BasicBlock* firstDrop = entry.blocks[0].get();
            prevTail->instructions.push_back(Instr::jmp(firstDrop));

            BasicBlock* lastDrop = entry.blocks.back().get();

            for (auto& db : entry.blocks) {
                CFGBlock* adopted = cfgAdoptBlock(cfg, std::move(db)).cfgb;
                zeroInit.notePosition(adopted, cfg.blocks.size() - 1);
                adoptedDrops.push_back(adopted);
            }

            prevTail = lastDrop;
        }

        CFG_DEBUG_PRINT("DropElaboration", "      DROP alloc_id=%d (scope %lld)\n",
                       entry.alloc->allocId, (long long)scopeId);
    }

    // Wire last tail -> continuation
    prevTail->instructions.push_back(Instr::jmp(contIRPtr));

    CFGBlock* contCfgPtr = cfgAdoptBlock(cfg, std::move(contIR)).cfgb;
    zeroInit.notePosition(contCfgPtr, cfg.blocks.size() - 1);
    for (const auto& k : movedPairs) zeroInit.move(k, block, contCfgPtr);
    zeroInit.addRange(block, keptSize, block->irBlock->instructions.size());
    for (CFGBlock* d : adoptedDrops)
        zeroInit.addRange(d, 0, d->irBlock->instructions.size());
    // Record that this continuation inherits dominance
    // from the pre-split block. If the current block is
    // itself a continuation, walk to the original.
    continuationOrigin_[contCfgPtr] = continuationRoot(block);
}

bool DropElaboration::insertDropsForScope(
        CFG& cfg,
        const std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope,
        const ConsumedMap& consumed, ZeroInitIndex& zeroInit,
        CFGBlock* block, size_t& i, bool& modified) {
    auto& instructions = block->irBlock->instructions;
    int64_t scopeId = instructions[i].imm;
    CFG_DEBUG_PRINT("DropElaboration", "    SCOPE_END %lld at instr %zu\n", (long long)scopeId, i);

    // For continuation blocks created during drop insertion,
    // use the original (pre-split) block for dominance queries --
    // DominanceAnalysis was computed before these blocks existed.
    CFGBlock* domTarget = continuationRoot(block);

    // O(1) lookup of allocations in this scope
    auto scopeIt = allocsByScope.find(scopeId);
    if (scopeIt == allocsByScope.end()) {
        CFG_DEBUG_PRINT("DropElaboration", "      no allocations in scope %lld\n", (long long)scopeId);
        return false;
    }

    // Collect allocations that need dropping
    CFG_PASS_COUNT("Drop::Ins.ScopeAllocs(1ms=1)", scopeIt->second.size());
    std::vector<const TrackedAllocation*> toDrop;
    { CFG_PASS_TIME("Drop::Ins.CollectScopeDrops");
    toDrop = collectScopeDrops(cfg, scopeIt->second, consumed, zeroInit, block, domTarget, modified);
    }
    if (toDrop.empty()) return false;
    CFG_PASS_COUNT("Drop::Ins.ToDrop(1ms=1)", toDrop.size());

    // Phase 1: Generate drop blocks for all allocations (LIFO order).
    std::vector<ScopeDropEntry> entries;
    bool hasMultiBlock;
    { CFG_PASS_TIME("Drop::Ins.BuildEntries");
    hasMultiBlock = buildScopeDropEntries(toDrop, entries);
    }
    if (entries.empty()) return false;

    // Phase 2: Splice into CFG.
    if (hasMultiBlock) {
        CFG_PASS_TIME("Drop::Ins.Splice");
        CFG_PASS_COUNT("Drop::Ins.Splices(1ms=1)", 1);
        CFG_PASS_COUNT("Drop::Ins.SpliceMovedInstrs(1ms=1)", instructions.size() - i - 1);
        spliceDropChain(cfg, block, i, scopeId, entries, zeroInit);
        return true;
    }
    // Fast path: all entries are single-block -- inline before SCOPE_END.
    CFG_PASS_TIME("Drop::Ins.InlineInsert");
    const size_t insertedFrom = i;
    for (auto& entry : entries) {
        for (auto& dropInstr : entry.blocks[0]->instructions) {
            instructions.insert(instructions.begin() + i, dropInstr);
            ++i;
        }
        CFG_DEBUG_PRINT("DropElaboration", "      DROP alloc_id=%d (scope %lld)\n",
                       entry.alloc->allocId, (long long)scopeId);
    }
    zeroInit.addRange(block, insertedFrom, i);
    modified = true;
    return false;
}

// --- per-allocation disposition -----------------------------------------
//
// One line per tracked allocation saying what actually HAPPENED to it:
// DROPPED (and where), consumed (and where), or NEITHER -- which is a leak.
// Each DECISION is logged where it is made; this logs the OUTCOME, so an
// allocation that falls through every branch still leaves a trace.
void DropElaboration::reportDropDispositions(
        const std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope,
        const ConsumedMap& consumed) {
    for (const auto& [scopeId, allocs] : allocsByScope) {
        for (const auto& alloc : allocs) {
            auto dIt = droppedAt_.find(alloc.allocId);
            auto cIt = consumed.find(alloc.allocId);
            const bool wasDropped = dIt != droppedAt_.end();
            const bool wasConsumed = cIt != consumed.end() && !cIt->second.empty();
            const char* what = wasDropped ? "DROPPED"
                             : (wasConsumed ? "consumed" : "*** NEITHER -> LEAKS");
            std::string where;
            if (wasDropped) {
                where = "at " + std::string(dIt->second->label().c_str());
            } else if (wasConsumed) {
                where = "in";
                for (auto* b : cIt->second) where += " " + std::string(b->label().c_str());
            } else {
                auto sIt = skipped_.find(alloc.allocId);
                where = sIt != skipped_.end() ? sIt->second : "no scope exit considered it";
            }
            CFG_DEBUG_PRINT("DropElaboration",
                "    alloc_id=%-3d %-20s [RBP%+5d] scope=%-3lld def=%-16s %-20s %s\n",
                alloc.allocId,
                alloc.type ? alloc.type->name.c_str() : "?",
                alloc.stackOffset, (long long)scopeId,
                alloc.defBlock ? alloc.defBlock->label().c_str() : "?",
                what, where.c_str());
        }
    }
    droppedAt_.clear();
    skipped_.clear();
}

bool DropElaboration::insertDropsAtScopeEnd(CFG& cfg,
                                             const std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope,
                                             const VRegToInt& /*regToAllocId*/,
                                             const ConsumedMap& consumed) {
    bool modified = false;
    CFG_PASS_COUNT("Drop::Ins.BlocksBefore(1ms=1)", cfg.blocks.size());
    std::optional<ZeroInitIndex> zeroInitBuilt;
    { CFG_PASS_TIME("Drop::Ins.ZeroInitIndex");
    zeroInitBuilt.emplace(cfg);
    }
    ZeroInitIndex& zeroInit = *zeroInitBuilt;
    // Before any block is split: the blocks dominance knows.
    { CFG_PASS_TIME("Drop::Ins.ScopeEndBlocks");
    scopeEndBlocks_ = collectScopeEndBlocks(cfg);
    }
    ownScopeEndsMemo_.clear();

    // Iterate over all blocks including newly-created continuation
    // blocks. When Phase 2 splits a block at a SCOPE_END, it moves the
    // remaining instructions (including any outer-scope SCOPE_ENDs) to
    // a new continuation block. Without scanning these new blocks, the
    // outer scopes' drops are never emitted and variables leak on
    // early-return paths through nested scopes.
    for (size_t blockIdx = 0; blockIdx < cfg.blocks.size(); ++blockIdx) {
        // Cache the raw CFGBlock* BEFORE Phase 2 possibly grows cfg.blocks.
        // push_back into cfg.blocks (a vector<unique_ptr<CFGBlock>>) can
        // reallocate the underlying storage, invalidating any reference
        // into the vector. The CFGBlock object itself lives at a stable
        // heap address (owned by the unique_ptr), so holding the raw
        // pointer is safe across reallocations.
        CFGBlock* block = cfg.blocks[blockIdx].get();
        if (!block->reachable) continue;

        auto& instructions = block->irBlock->instructions;
        CFG_DEBUG_PRINT("DropElaboration", "  scanning block %s (%zu instrs)\n",
                       block->label().c_str(), instructions.size());

        CFG_PASS_COUNT("Drop::Ins.BlockScans(1ms=1)", 1);
        CFG_PASS_COUNT("Drop::Ins.InstrsScanned(1ms=1)", instructions.size());
        for (size_t i = 0; i < instructions.size(); ++i) {
            // Insert DROPs before SCOPE_END for allocations in that scope
            if (instructions[i].op != OpRegistry::SCOPE_END) continue;
            CFG_PASS_COUNT("Drop::Ins.ScopeEnds(1ms=1)", 1);
            if (insertDropsForScope(cfg, allocsByScope, consumed, zeroInit, block, i, modified))
                break;
        }
        modified = true;
    }
    CFG_PASS_COUNT("Drop::Ins.BlocksAfter(1ms=1)", cfg.blocks.size());

    { CFG_PASS_TIME("Drop::Ins.Report");
    reportDropDispositions(allocsByScope, consumed);
    }
    scopeEndBlocks_.clear();
    ownScopeEndsMemo_.clear();

    return modified;
}


bool DropElaboration::consumesArgs(const ISymbol& name) const {
    // print takes ownership of its argument (destroys after printing)
    if (name == ISymbol::intern("print")) return true;
    return false;
}

std::vector<std::unique_ptr<BasicBlock>> DropElaboration::createDropBlocks(
        const TrackedAllocation& alloc) {
    std::vector<std::unique_ptr<BasicBlock>> blocks;

    // Create entry block
    std::string label = "drop." + std::to_string(nextDropBlockId_++);
    auto entryBlock = std::make_unique<BasicBlock>(ISymbol::intern(label));
    BasicBlock* current = entryBlock.get();
    blocks.push_back(std::move(entryBlock));

    VReg dropReg = alloc.defReg;  // Default to definition register

    if (alloc.hasStackStorage) {
        // Fresh vreg for the loaded value, never a fixed R10/R11 scratch: see
        // run()'s minter comment for the failure mode.
        VReg scratchReg = minter_->mint(8, /*isSigned=*/false);

        if (alloc.storage == StorageKind::STACK_VALUE) {
            // For pointer types (arrays, etc.): LOAD the current value from stack
            // The stack slot may have been updated (e.g., by reserve())
            current->instructions.push_back(
                frameOrPtrLoad(scratchReg, physGpr(x64::RBP), alloc.stackOffset, 8, false));
            dropReg = scratchReg;

            CFG_DEBUG_PRINT("DropElaboration", "  load for DROP: v%d = [RBP%+d] (STACK_VALUE)\n",
                           static_cast<int>(scratchReg.num()), alloc.stackOffset);
        }
        else if (alloc.storage == StorageKind::STACK_INLINE) {
            // For inline types (closures, structs, enums): pass RBP + offset to expandDrop
            // so it can accumulate field offsets without clobbering scratch registers.
            CFG_DEBUG_PRINT("DropElaboration", "  STACK_INLINE DROP: [RBP%+d]\n", alloc.stackOffset);
            current = expandDrop(current, blocks, physGpr(x64::RBP), alloc.type, alloc.stackOffset);

            CFG_DEBUG_PRINT("DropElaboration", "  created %zu DROP blocks for alloc_id=%d, typeId=%d (%s), storage=STACK_INLINE\n",
                           blocks.size(), alloc.allocId, alloc.type->typeId, alloc.type->name.c_str());
            return blocks;
        }
    }

    // Non-inline types (STACK_VALUE, REGISTER): expandDrop with loaded value in dropReg.
    current = expandDrop(current, blocks, dropReg, alloc.type, 0);
    if (alloc.isOwnedParam) {
        // Leave the source empty, as a move constructor does: moved out of a field, an
        // element or a pointee, it is dropped again with what it is part of.
        bool isXmm = false;
        const uint8_t scratchBytes = zeroTierScratchBytes(classifyZeroTier(alloc.type->size), isXmm);
        VReg scratch = NO_REG;
        if (scratchBytes != 0)
            scratch = isXmm ? minter_->mintXmmChunk(scratchBytes) : minter_->mint(scratchBytes, /*isSigned=*/false);
        current->instructions.push_back(Instr::mem_zero(scratch, dropReg, alloc.type->size));
    }

    CFG_DEBUG_PRINT("DropElaboration", "  created %zu DROP blocks for alloc_id=%d, r%d, typeId=%d (%s), storage=%s\n",
                   blocks.size(), alloc.allocId, static_cast<int>(dropReg.num()), alloc.type->typeId, alloc.type->name.c_str(),
                   alloc.hasStackStorage ? (alloc.storage == StorageKind::STACK_INLINE ? "STACK_INLINE" : "STACK_VALUE") : "REGISTER");

    return blocks;
}

void DropElaboration::emitAddressDrop(BasicBlock* currentBlock, VReg baseReg, int32_t baseOffset,
                                      TypeInfo::ConstPointer type) {
    VReg dropReg = baseReg;
    if (baseOffset != 0) {
        // A fresh vreg, never a hardcoded register -- see run()'s minter.
        dropReg = minter_->mint(8, /*isSigned=*/false);
        currentBlock->instructions.push_back(frameOrPtrLea(dropReg, baseReg, baseOffset));
    }
    currentBlock->instructions.push_back(Instr::drop(dropReg, type, baseOffset));
}

BasicBlock* DropElaboration::expandDrop(BasicBlock* currentBlock,
                                         std::vector<std::unique_ptr<BasicBlock>>& blocks,
                                         VReg baseReg, TypeInfo::ConstPointer type,
                                         int32_t baseOffset) {
    if (!type) return currentBlock;
    if (type->isConst() && type->base) type = type->base;

    // ---- Enum expansion ----
    // Emit tag-compare + conditional jump per variant with cleanup payload.
    // This eliminates the need for runtime destroy() dispatch on enums.
    if (type->isEnum() && type->hasPayload() && !type->isUnion()) {
        // needsCleanup enums carry a synthesized __dtor_ glue member (registered at
        // finalizeEnum). Emit a single address-passing DROP -> expandDropsToCalls turns
        // it into CALL __dtor_, instead of open-coding the whole per-variant
        // teardown tree at every drop site (this mirrors the struct hasDestructor
        // path below). The open-coding stays as a fallback for enums that
        // transiently have no destructor_ set.
        if (types_->hasDestructor(type)) {
            emitAddressDrop(currentBlock, baseReg, baseOffset, type);
            return currentBlock;
        }

        // Collect variants that need cleanup
        struct VariantCleanup {
            size_t tag;
            TypeInfo::ConstPointer payloadType;
        };
        std::vector<VariantCleanup> cleanupVariants;
        for (size_t v = 0; v < type->fields.types.size(); ++v) {
            TypeInfo::ConstPointer payloadType = type->fields.types[v];
            if (TypeInfo::isRealPayload(payloadType) && types_->needsCleanup(payloadType)) {
                cleanupVariants.push_back({v, payloadType});
            }
        }

        if (!cleanupVariants.empty()) {
            // Fresh vreg for the loaded tag -- R10 is allocatable, so
            // hardcoding it for the tag-switch's load + multi-CMP chain
            // would clobber any live-across vreg the colorer placed there
            // (see run()'s minter comment).
            VReg tagReg = minter_->mint(8, /*isSigned=*/false);
            size_t tagSize = type->base ? type->base->size : 1;
            int32_t tagOffset = baseOffset;  // tag is at start of enum

            // Load tag with proper sizing (tags are unsigned, zero-extending)
            Instruction loadTag;
            switch (tagSize) {
                case 1: loadTag = frameOrPtrLoad(tagReg, baseReg, tagOffset, 1, false); break;
                case 2: loadTag = frameOrPtrLoad(tagReg, baseReg, tagOffset, 2, false); break;
                case 4: loadTag = frameOrPtrLoad(tagReg, baseReg, tagOffset, 4, false); break;
                case 8: loadTag = frameOrPtrLoad(tagReg, baseReg, tagOffset, 8, false); break;
                default:
                    throw std::runtime_error("DropElaboration: unsupported tag size " + std::to_string(tagSize));
            }
            currentBlock->instructions.push_back(loadTag);

            // Create merge block (where all paths converge after cleanup)
            std::string mergeLabel = "drop.merge." + std::to_string(nextDropBlockId_++);
            auto mergeBlock = std::make_unique<BasicBlock>(ISymbol::intern(mergeLabel));
            BasicBlock* mergePtr = mergeBlock.get();

            // Payload offset (immediately after tag)
            int32_t payloadOff = baseOffset + static_cast<int32_t>(type->payloadOffset());

            // Emit CMP + JE for each variant needing cleanup
            for (auto& vc : cleanupVariants) {
                // CMP tagReg, variant_tag
                Instruction cmp;
                cmp.op = Op::CMP_RI;
                cmp.rs1 = tagReg;
                cmp.imm = static_cast<int64_t>(vc.tag);
                currentBlock->instructions.push_back(cmp);

                // Create variant cleanup block
                std::string varLabel = "drop.var." + std::to_string(nextDropBlockId_++) +
                                       "." + std::string(type->fields.names[vc.tag].c_str());
                auto varBlock = std::make_unique<BasicBlock>(ISymbol::intern(varLabel));
                BasicBlock* varPtr = varBlock.get();

                // JE -> variant cleanup block
                currentBlock->instructions.push_back(Instr::je(varPtr));

                // Recursively expand payload cleanup in the variant block.
                // This handles nested structs/enums correctly.
                BasicBlock* varCont = expandDrop(varPtr, blocks, baseReg, vc.payloadType,
                                                  payloadOff);

                // Jump from variant continuation to merge
                varCont->instructions.push_back(Instr::jmp(mergePtr));

                blocks.push_back(std::move(varBlock));
            }

            // Fall-through from currentBlock (no matching variant): jump to merge
            currentBlock->instructions.push_back(Instr::jmp(mergePtr));

            // Add merge block last — it's the continuation
            blocks.push_back(std::move(mergeBlock));
            return mergePtr;
        }

        // No variants need cleanup — fall through to leaf DROP below
    }

    // ---- Buffer expansion ----
    // Fixed-size stack-allocated array: iterate elements in LIFO order.
    // Element count is known at compile time so we unroll completely.
    if (type->isBuffer() && type->base && types_->needsCleanup(type->base)) {
        size_t count = type->elementCount();
        size_t elemSize = type->base->size;
        for (size_t i = count; i > 0; --i) {
            int32_t elemOffset = baseOffset + static_cast<int32_t>((i - 1) * elemSize);
            currentBlock = expandDrop(currentBlock, blocks, baseReg, type->base, elemOffset);
        }
        return currentBlock;
    }

    // Non-struct, non-enum, non-buffer types: emit leaf DROP.
    //
    // The DROP handler uses a uniform ABI:
    //   - isHandle(type) (closures, coroutines, actors, generators):
    //     rd must hold the handle VALUE; handler passes &reg to the
    //     destructor.
    //   - non-handle needsCleanup leaves (rare here — most are structs):
    //     rd holds the VALUE directly.
    //
    // When this leaf is reached via a struct-field LEA walk
    // (baseOffset != 0), we have a *slot address*, not a value. Load
    // the value from [baseReg+baseOffset] into a fresh vreg before DROP
    // so the handler sees the uniform value-in-register form. Without
    // this, phorm_destroy_closure would dereference the slot address one
    // level too shallow and try to free the stack slot address itself.
    if (type->kind != TypeInfo::Kind::STRUCT) {
        VReg dropReg = baseReg;
        if (baseOffset != 0) {
            // Fresh vreg for the loaded value -- see run()'s minter comment
            // for why hardcoding R10 is unsound.
            dropReg = minter_->mint(8, /*isSigned=*/false);
            currentBlock->instructions.push_back(
                frameOrPtrLoad(dropReg, baseReg, baseOffset, 8, false));
        }
        currentBlock->instructions.push_back(Instr::drop(dropReg, type, baseOffset));
        return currentBlock;
    }

    // ---- Struct expansion (glue-drop model) ----
    // A needsCleanup struct carries a COMPLETE synthesized glue destructor in
    // destructor_ (registerStructLifecycle + IRGen::synthesizeStructDestructor): it
    // runs the user destructor first (asymmetric RAII — fields still live), then drops
    // the managed fields. A single DROP dispatches to it, so the per-field teardown is
    // emitted ONCE (in the glue) instead of re-derived at every drop site. The
    // address goes in a fresh vreg, never a hardcoded reg (see run()'s minter
    // comment). HAS_DESTRUCTOR covers the synthesized glue, so this fires for every
    // needsCleanup struct.
    if (types_->hasDestructor(type)) {
        emitAddressDrop(currentBlock, baseReg, baseOffset, type);
        return currentBlock;
    }

    // A struct only reaches drop expansion when it needs cleanup (every caller gates
    // on needsCleanup), and every needsCleanup struct is given a glue destructor by
    // registerStructLifecycle (the finalizeStruct hook + the registerAllLifecycle
    // sweep). A null glue here is a compiler invariant violation — fail loudly rather
    // than silently open-code around it.
    throw std::runtime_error("DropElaboration: struct '" + std::string(type->name.c_str())
                             + "' reached drop expansion with no synthesized glue destructor");
}

// ----------------------------------------------------------------------------
// collectSuspendPoints — record live owned-slot set at every yield/recv
// ----------------------------------------------------------------------------
//
// Identifies every point where the body relinquishes its fiber stack
// and records, per point, the (stackOffset, type) of every owned local
// that is currently alive on the frame. Suspend ops covered:
//   - Always-suspend ops:
//       OpRegistry::CORO_YIELD
//       CALL __actor_receive / __actor_receive_tmo
//       CALL __check_preempt          (cooperative yield at loop heads)
//   - Conditionally-suspend ops (only in actor bodies — the runtime
//     intercepts these and yields the fiber for async I/O; in
//     coroutines / plain functions they fall through to sync I/O):
//       CALL _accept / _connect / _io_read / _io_write
//
// The body's RBP is fixed for the lifetime of the body call, so the
// frame destructor invocation can use a single
// captured-at-entry RBP regardless of how deep the runtime helper
// has gone when the actor is killed.
//
// **Inter-procedural coverage**: actor bodies often invoke the net module
// wrappers `net.io_read` / `net.accept` / etc., not the underscored
// `_io_read` builtin directly. Computing Function::maySuspend /
// maySuspendInActor as a global pre-pass (computeMaySuspendAttributes
// in ir_core.cpp) lets us treat any CALL into a may-suspend Phorm
// function as a suspend point too, so I/O suspends inside such wrappers
// are visible to drop-elab. These tables are stored on
// func_->suspendPoints and consumed later by IRGen, which synthesizes a
// __frame_dtor_<bodyName> function that destroys exactly those slots
// when the coroutine/actor handle is dropped while suspended (so the
// body's locals don't leak just because the body never resumed).
//
// "Alive at point P" means:
//   - the allocation has stack storage (REGISTER-only allocations don't
//     survive a context switch — caller-saved regs are clobbered);
//   - its def site dominates P (the allocation has occurred on every
//     path reaching P);
//   - its scope is still open at P (no SCOPE_END for that scopeId
//     dominates P);
//   - it has not been consumed before P (no consumer block dominates P).
//
// `replacedAllocIds_` is honored implicitly because replaced allocations
// are also recorded as consumed (analyzeOwnershipWithScope marks the
// replacement source).
void DropElaboration::addLiveSlot(Function::SuspendPoint& pt,
                                  const TrackedAllocation& alloc)
{
    Function::SuspendLiveSlot slot;
    slot.stackOffset = alloc.stackOffset;
    slot.type = alloc.type;
    pt.liveSlots.push_back(slot);

    // Pin the slot. __frame_dtor_<body> reads it from OUTSIDE this function, so
    // nothing in this IR reads it and DSE is otherwise right to call a store
    // into it dead-at-exit. Locals sit at negative RBP offsets and encode the
    // magnitude as the Local slot index -- the same mapping
    // IRGen::localFrameSlot used to build the store's operand, so the ids match.
    if (alloc.stackOffset <= 0) {
        func_->suspendObservedSlots.insert(
            makeFrameSlot(FrameSlotKind::Local,
                          static_cast<uint32_t>(-alloc.stackOffset)).raw);
    }
}

// The state collectSuspendPoints' phases share: the builtins it matches against, the
// SCOPE_END index, the suspend-id counter and the sites to splice a __set_suspend call at.
struct DropElaboration::SuspendRun {
    DropElaboration& de;
    CFG& cfg;
    const std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope;
    const ConsumedMap& consumed;

    const CallableInfo* setSuspend = nullptr;
    TypeInfo::ConstPointer i32Type;
    TypeInfo::ConstPointer bytePtrType;
    // I/O intrinsics yield only when the actor runtime is intercepting
    // them -- i.e. inside an actor function. In coroutines / plain
    // functions they fall through to sync I/O and don't suspend.
    bool inActor = false;

    std::unordered_map<int64_t, std::vector<CFGBlock*>> scopeEndBlocks;

    int32_t nextSuspendId = 0;

    // (block, instrIdx, suspendId) for the second pass that inserts the
    // MOV_RI + CALL __set_suspend pair before each suspend op. Recording
    // here keeps the index stable while we compute the live sets; the
    // insertion pass walks each block's locations in descending order so
    // earlier indices stay valid as we splice.
    struct InsertSite {
        CFGBlock* block;
        size_t instrIdx;
        int32_t suspendId;
        // Real suspend points (CORO_YIELD, actor_receive, ...) emit a
        // pre-call (set currentSuspendId = N) BEFORE and a post-call
        // (set it to `resumeId`) AFTER, so a successful resume past the
        // suspend doesn't leave the body "parked at N" for a later crash to
        // mis-attribute. Alloc-def checkpoints (and the X86_RET clears
        // we add for actor bodies) emit a single set-call at instrIdx
        // -- the next checkpoint or natural exit overwrites it.
        bool isCheckpoint;
        // What a real suspend's post-call sets: where the body has crash checkpoints, a
        // checkpoint of the slots live just after the call (a body that dies before the next
        // checkpoint still drops them -- an actor dying in `send` right after a preemptible
        // call left its coroutine and that coroutine's pending message to leak); elsewhere
        // -1, as there is no return clear to end a stale id.
        int32_t resumeId = -1;
    };
    std::vector<InsertSite> insertSites;

    SuspendRun(DropElaboration& de_, CFG& cfg_,
               const std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope_,
               const ConsumedMap& consumed_);

    void collectScopeEnds();
    void collectLiveSlots(Function::SuspendPoint& pt, CFGBlock* blk, size_t idx);
    bool isSuspendInstr(const Instruction& instr) const;
    void collectSuspendOps();
    void scheduleReturnClears();
    void scheduleAllocCheckpoints();
    void insertSetSuspendCalls();
};

DropElaboration::SuspendRun::SuspendRun(
    DropElaboration& de_, CFG& cfg_,
    const std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope_,
    const ConsumedMap& consumed_)
    : de(de_), cfg(cfg_), allocsByScope(allocsByScope_), consumed(consumed_)
{
    // The CALL to __actor_set_suspend / __coro_set_suspend emitted below needs a
    // fresh GPR to hold the suspend ID immediate (from run()'s minter_);
    // reusing an existing VReg would break SSA-ish assumptions later passes rely on.

    setSuspend = de.func_->isActor()
        ? de.callables_->builtins().actor_set_suspend
        : de.callables_->builtins().coro_set_suspend;
    i32Type = de.types_->get(ISYM("i32"), sym::BUILTIN);
    bytePtrType = de.types_->builtins().t_byte_ptr;
    inActor = de.func_->isActor();
}

void DropElaboration::SuspendRun::collectScopeEnds() {
    // A scope is "still open at point P" iff no SCOPE_END for that scope dominates P.
    scopeEndBlocks = collectScopeEndBlocks(cfg);
}

// Every tracked allocation live at instruction `idx` of `blk`, recorded as a live slot of
// `pt`: its scope is still open there (no SCOPE_END before `idx` in `blk`, nor in a block
// dominating it), it has stack storage, it was defined before (an earlier instruction of
// `blk`, or a dominating block), and nothing consumed it on the way.
void DropElaboration::SuspendRun::collectLiveSlots(Function::SuspendPoint& pt, CFGBlock* blk,
                                                   size_t idx)
{
    for (const auto& [scopeId, allocs] : allocsByScope) {
        bool scopeOpen = true;
        auto endIt = scopeEndBlocks.find(scopeId);
        if (endIt != scopeEndBlocks.end()) {
            for (CFGBlock* endBlk : endIt->second) {
                if (endBlk == blk) {
                    const auto& blkInstrs = blk->irBlock->instructions;
                    for (size_t j = 0; j < idx; ++j) {
                        if (blkInstrs[j].op == OpRegistry::SCOPE_END &&
                            blkInstrs[j].imm == scopeId) {
                            scopeOpen = false;
                            break;
                        }
                    }
                } else if (DominanceAnalysis::dominates(endBlk, blk)) {
                    scopeOpen = false;
                }
                if (!scopeOpen) break;
            }
        }
        if (!scopeOpen) continue;

        for (const auto& alloc : allocs) {
            if (!alloc.hasStackStorage) continue;
            if (de.replacedAllocIds_.count(alloc.allocId)) continue;
            if (!alloc.type) continue;
            if (alloc.defBlock != blk) {
                if (!alloc.defBlock ||
                    !DominanceAnalysis::dominates(alloc.defBlock, blk)) {
                    continue;
                }
            } else if (alloc.defIndex >= idx) {
                continue;
            }

            // A same-block consume counts as before `idx`: the intra-block consume
            // index is not tracked, so be conservative and assume it consumes the
            // entire block. This matches how analyzeOwnership records consumes.
            bool isConsumed = false;
            auto cit = consumed.find(alloc.allocId);
            if (cit != consumed.end()) {
                for (CFGBlock* consumer : cit->second) {
                    if (!consumer) continue;
                    if (consumer == blk || DominanceAnalysis::dominates(consumer, blk)) {
                        isConsumed = true;
                        break;
                    }
                }
            }
            if (isConsumed) continue;

            de.addLiveSlot(pt, alloc);
        }
    }
}

bool DropElaboration::SuspendRun::isSuspendInstr(const Instruction& instr) const {
    return de.isSuspendOp(instr, inActor);
}

bool DropElaboration::isSuspendOp(const Instruction& instr, bool inActor) const {
    bool isSuspend = false;
    if (instr.op == OpRegistry::CORO_YIELD) {
        isSuspend = true;
    } else if (instr.op == OpRegistry::CALL && instr.callTarget) {
        const CallableInfo* t = instr.callTarget;
        // Direct yielding builtins; the I/O ones only in an actor body (in a coroutine or plain
        // code they fall through to sync I/O).
        const BuiltinSuspend kind = builtinSuspendKind(t, *callables_);
        isSuspend = kind == BuiltinSuspend::Always || (kind == BuiltinSuspend::InActorOnly && inActor);
        // Indirect: any CALL into a Phorm function that may suspend, as this caller must read it
        // (calleeMaySuspend). For actor bodies the actor-context answer (covers I/O); for
        // coroutine / plain bodies only the always-yields one (so a coroutine that calls
        // `net.io_read` doesn't wrongly get a frame-dtor entry -- that path is sync).
        if (!isSuspend && opaqueChargingCallee(t)) isSuspend = true;   // never read its body
        else if (Function* callee = isSuspend ? nullptr : linkedFunction(t))
            isSuspend = calleeMaySuspend(*func_, *callee, inActor);
    }
    return isSuspend;
}

// Where the epilogue ending at `ret` (an X86_RET) starts: back over the WHOLE frame teardown, in
// either frame mode -- framed `MOV RSP,RBP ; POP RBP`, or the `ADD RSP,N` autoSelectFrameless
// (which runs before this pass) rewrote it to. Code that must run while the frame is still up
// goes here.
static size_t epilogueStart(const std::vector<Instruction>& instrs, size_t ret) {
    size_t at = ret;
    while (at >= 1) {
        const Instruction& prev = instrs[at - 1];
        const bool isPop = prev.op == Op::POP_R;
        const bool isMovRspRbp = prev.op == Op::MOV_RR && prev.rd == physGpr(x64::RSP) &&
                                 prev.rs1 == physGpr(x64::RBP);
        const bool isAddRsp = prev.op == Op::ADD_RI && prev.rd == physGpr(x64::RSP);
        if (!isPop && !isMovRspRbp && !isAddRsp) break;
        --at;
    }
    return at;
}

std::vector<Instruction> killUnwindEpilogue(const CFG& cfg) {
    for (const auto& blkOwned : cfg.blocks) {
        if (!blkOwned->reachable || !blkOwned->irBlock) continue;
        const auto& in = blkOwned->irBlock->instructions;
        if (in.empty() || (in.back().op != Op::X86_RET && in.back().op != OpRegistry::RETURN)) continue;
        const size_t from = in.back().op == Op::X86_RET ? epilogueStart(in, in.size() - 1) : in.size() - 1;
        return std::vector<Instruction>(in.begin() + static_cast<long>(from), in.end());
    }
    return {};
}

// Store zero over `bytes` bytes at [base], in the widest stores that fit.
static void appendZeroStores(std::vector<Instruction>& out, VRegMinter& minter, VReg base, size_t bytes) {
    const VReg zero = minter.mint(8, /*isSigned=*/false);
    out.push_back(Instr::mov_ri(zero, 0));
    size_t at = 0;
    for (uint8_t width : {uint8_t(8), uint8_t(4), uint8_t(2), uint8_t(1)})
        for (; at + width <= bytes; at += width)
            out.push_back(Instr::mov_mr(base, static_cast<int32_t>(at), zero, width));
}

std::vector<Instruction> killUnwindReturnValue(const Function& fn, const TypeRegistry& types, VRegMinter& minter) {
    std::vector<Instruction> out;
    if (!fn.returnType || !types.needsCleanup(fn.returnType)) return out;
    if (fn.hiddenRetPtrVReg != NO_REG) {
        if (!fn.hasNRVO) appendZeroStores(out, minter, fn.hiddenRetPtrVReg, fn.returnType->size);
        out.push_back(Instr::copy(physGpr(x64::RAX), fn.hiddenRetPtrVReg));
        return out;
    }
    const VReg zero = minter.mint(8, /*isSigned=*/false);
    out.push_back(Instr::mov_ri(zero, 0));
    out.push_back(Instr::copy(physGpr(x64::RAX), zero));
    // A SysV aggregate of 9..16 bytes comes back in a register pair; one needing cleanup holds
    // pointers, so both halves are GPRs.
    if (fn.aggRetSlotVReg != NO_REG) out.push_back(Instr::copy(physGpr(x64::RDX), zero));
    return out;
}

void killUnwindZeroNrvoAtEntry(CFG& cfg, const TypeRegistry& types, VRegMinter& minter) {
    const Function* fn = cfg.function;
    if (!fn->hasNRVO || fn->hiddenRetPtrVReg == NO_REG || !fn->returnType || !types.needsCleanup(fn->returnType))
        return;
    std::vector<Instruction> zero;
    appendZeroStores(zero, minter, fn->hiddenRetPtrVReg, fn->returnType->size);
    auto& entry = cfg.entry->irBlock->instructions;
    entry.insert(entry.begin() + static_cast<long>(cfgAfterPrologueSaves(*cfg.entry->irBlock)), zero.begin(),
                 zero.end());
}

void appendKillTest(BasicBlock& bb, VRegMinter& minter, BasicBlock* unwind, BasicBlock* cont) {
    VReg killed = minter.mint(8, /*isSigned=*/false);
    Instruction load;
    load.op = OpRegistry::ACTOR_SLOT_LOAD;
    load.rd = killed;
    load.imm = PHORM_PREEMPT_FRAMES;
    load.size = 8;
    bb.instructions.push_back(load);
    bb.instructions.push_back(Instr::cmp_ri(killed, 0));
    Instruction toUnwind = Instr::jne(unwind);
    toUnwind.setFlag(FLAG_BRANCH_UNLIKELY);   // a kill is rare: the unwind block lays out cold
    bb.instructions.push_back(toUnwind);
    bb.instructions.push_back(Instr::jmp(cont));
}

void DropElaboration::insertUnwindEdges(CFG& cfg, AnalysisManager& am) {
    const std::vector<Instruction> epilogue = killUnwindEpilogue(cfg);
    if (epilogue.empty()) {
        actorChargeTrace("[KILL-UNWIND] fn=%s no return block: no unwind edges", func_->name.c_str());
        return;
    }
    const std::vector<Instruction> unwindResult = killUnwindReturnValue(*func_, *types_, *minter_);
    // A callee's loop-head and call-cycle checks where an owned value may be live, here before the
    // edges, so their unwind paths drop it: an owned parameter is live everywhere, an owned local
    // wherever its declaration dominates (IRGen's scopes nest, so a declaration whose scope covers a
    // loop head precedes it). Every other check is ReductionCost's, after unrolling and vectorizing,
    // with a late edge (placeLateKillEdges): a check in a loop stops both, and a loop that owns
    // nothing needs none (an error path's temporary blocked gemv's vectorized loop, changing its
    // summation order). The legacy allocator's checks are all placed before this runs (run()).
    if (cfg.optLevel >= 0 && ssaRegallocAtOptLevel(cfg.optLevel)) {
        am.getResult<DominanceAnalysis>(cfg);
        const bool ownedParam = !func_->ownedParams.empty();
        const std::vector<const CFGBlock*> owned = ownedLocalBlocks(cfg, *types_);
        insertCalleeChargeChecks(cfg, am, *minter_, [&](const CFGBlock* head) {
            if (ownedParam) return true;
            for (const CFGBlock* b : owned)
                if (b == head || DominanceAnalysis::dominates(b, head)) return true;
            return false;
        });
    }

    // The scopes open at each block's entry, innermost last: IRGen's scopes nest, so the first
    // predecessor reached decides (a merge's predecessors agree).
    std::unordered_map<const CFGBlock*, std::vector<int64_t>> openAtEntry;
    std::vector<CFGBlock*> work{cfg.entry};
    openAtEntry[cfg.entry] = {};
    auto step = [](std::vector<int64_t>& open, const Instruction& in) {
        if (in.op == OpRegistry::SCOPE_BEGIN) open.push_back(in.imm);
        else if (in.op == OpRegistry::SCOPE_END) {
            auto it = std::find(open.rbegin(), open.rend(), in.imm);
            if (it != open.rend()) open.erase(std::next(it).base());
        }
    };
    while (!work.empty()) {
        CFGBlock* b = work.back();
        work.pop_back();
        std::vector<int64_t> open = openAtEntry.at(b);
        for (const Instruction& in : b->irBlock->instructions) step(open, in);
        for (CFGBlock* s : b->successors)
            if (openAtEntry.emplace(s, open).second) work.push_back(s);
    }

    struct Site { CFGBlock* block; size_t call; };
    std::vector<Site> sites;
    for (auto& blkOwned : cfg.blocks) {
        CFGBlock* blk = blkOwned.get();
        if (!blk->reachable || !blk->irBlock || !openAtEntry.count(blk)) continue;
        const auto& in = blk->irBlock->instructions;
        for (size_t i = 0; i < in.size(); ++i) {
            if (in[i].op != OpRegistry::CALL || !isSuspendOp(in[i], true)) continue;
            sites.push_back({blk, i});
        }
    }
    // Last site first within a block: a split keeps the earlier indices valid. Blocks by id, not
    // by pointer: the order the sites are split in is the order their unwind blocks are created,
    // which numbers the suspend points and orders the frame destructor's cases, so pointer order
    // (heap addresses, different every run) made the same source compile to different bytes.
    std::sort(sites.begin(), sites.end(), [](const Site& a, const Site& b) {
        return a.block != b.block ? a.block->id < b.block->id : a.call > b.call;
    });
    // LICM's slot promotion has already put phis in the IR (a promoted slot's value at a loop's
    // exits), keyed by position on their block's predecessors: snapshot them, and give each split
    // block's entries to the block that now ends with its terminator, before the edges are rebuilt.
    std::vector<PhiArgsByPred> phiCaps = cfgSnapshotPhis(cfg);
    int made = 0;
    for (const Site& s : sites) {
        BasicBlock* bb = s.block->irBlock;
        size_t cut = cfgAfterCallResult(*bb, s.call);
        // Past the stores that put the call's result in its slot, and the slot's STACK_ALLOC: on
        // the unwind path the result is then defined, and dropped as any produced value -- what an
        // unwinding callee returns is a value to drop (killUnwindReturnValue). Only plain moves and
        // stores: nothing that reads the result runs before the edge. A preemption check has no
        // result: a STACK_ALLOC after it belongs to the next expression, and the kill test, which
        // folds into the check (Ssa::InlineCharge), must stand right behind it.
        const bool isCheck = InstrAccess::isPreemptCheck(bb->instructions[s.call]);
        for (size_t j = cut; !isCheck && j < bb->instructions.size(); ++j) {
            const Op op = bb->instructions[j].op;
            if (op == OpRegistry::STACK_ALLOC) {
                cut = j + 1;
                break;
            }
            const bool moves = op == Op::COPY || op == Op::MOV_RR || op == Op::MOV_RI || op == Op::MOV_MR ||
                               op == Op::LEA_R || op == Op::MOVSD_MR || op == OpRegistry::NOP;
            if (!moves) break;
        }
        std::vector<int64_t> open = openAtEntry.at(s.block);
        for (size_t i = 0; i < cut; ++i) step(open, bb->instructions[i]);

        const std::string n = std::to_string(made++);
        auto contIR = std::make_unique<BasicBlock>(ISymbol::intern("unwind.cont." + n));
        contIR->instructions.assign(bb->instructions.begin() + static_cast<long>(cut), bb->instructions.end());
        auto unwindIR = std::make_unique<BasicBlock>(ISymbol::intern("unwind." + n));
        for (auto it = open.rbegin(); it != open.rend(); ++it)
            unwindIR->instructions.push_back(Instr::scope_end(*it));
        for (const Instruction& r : unwindResult) unwindIR->instructions.push_back(r);
        for (const Instruction& e : epilogue) unwindIR->instructions.push_back(e);
        bb->instructions.resize(cut);
        appendKillTest(*bb, *minter_, unwindIR.get(), contIR.get());
        cfgAdoptBlock(cfg, std::move(unwindIR));
        const NewCfgBlock cont = cfgAdoptBlock(cfg, std::move(contIR));
        cfgRekeyPhiPred(phiCaps, s.block, cont.cfgb);
    }
    actorChargeTrace("[KILL-UNWIND] fn=%s unwind edges=%d", func_->name.c_str(), made);
    if (made == 0) return;
    killUnwindZeroNrvoAtEntry(cfg, *types_, *minter_);
    cfg.rebuildEdges();
    cfgRealignPhis(phiCaps, [](CFGBlock*) { return true; });
    am.invalidate(ChangeKind::Cfg);
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
}


void DropElaboration::SuspendRun::collectSuspendOps() {
    for (auto& blkOwned : cfg.blocks) {
        CFGBlock* blk = blkOwned.get();
        if (!blk->reachable) continue;
        const auto& instrs = blk->irBlock->instructions;

        for (size_t i = 0; i < instrs.size(); ++i) {
            const Instruction& instr = instrs[i];

            if (!isSuspendInstr(instr)) continue;
            if (actorChargeTraceOn()) {
                const Function* callee = instr.op == OpRegistry::CALL ? linkedFunction(instr.callTarget) : nullptr;
                actorChargeTrace("[ACTOR-GUARD] in fn=%s@%p inActor=%d suspend=%s callee=%s@%p "
                           "calleeFacts=0x%03x calleePipelined=%d",
                           de.func_->name.c_str(), (void*)de.func_, (int)inActor,
                           instr.op == OpRegistry::CORO_YIELD ? "coro-yield"
                           : callee                           ? "callee-flag"
                                                              : "builtin",
                           instr.callTarget ? instr.callTarget->mangledName.c_str() : "-", (void*)callee,
                           callee ? (unsigned)callee->actorFacts : 0u, callee ? (int)callee->isPipelined() : -1);
            }

            Function::SuspendPoint pt;
            pt.suspendId = nextSuspendId++;

            collectLiveSlots(pt, blk, i);

            CFG_DEBUG_PRINT("DropElaboration",
                "  suspend point id=%d block=%s instr=%zu live=%zu\n",
                pt.suspendId, blk->label().c_str(), i, pt.liveSlots.size());

            InsertSite site{blk, i, pt.suspendId, /*isCheckpoint=*/false};
            de.func_->suspendPoints.push_back(std::move(pt));
            Function::SuspendPoint resumed;
            resumed.suspendId = nextSuspendId++;
            collectLiveSlots(resumed, blk, i + 1);
            CFG_DEBUG_PRINT("DropElaboration",
                "  resume checkpoint id=%d block=%s instr=%zu live=%zu\n",
                resumed.suspendId, blk->label().c_str(), i + 1, resumed.liveSlots.size());
            site.resumeId = resumed.suspendId;
            de.func_->suspendPoints.push_back(std::move(resumed));
            insertSites.push_back(site);
        }
    }
}

// Body-crash extension: emit a "cleanup checkpoint" after EACH
// owned-resource allocation, plus an explicit clear before each
// X86_RET. Covers two failure modes:
//   * Actor body crashes (e.g. C++ throw from a runtime helper)
//     BEFORE reaching any real suspend point -- without these,
//     currentSuspendId stays -1 and the worker's death-cleanup
//     path skips the frame destructor, leaking everything the
//     body owned.
//   * Coroutine / generator handle is destroyed mid-yield (or
//     after the body crashes inside an actor that catches via
//     the coro-fiber SEH handler) -- phorm_coro_destroy reads
//     currentSuspendId to pick the cleanup set; without these
//     checkpoints, an early-allocating body that crashed before
//     yielding would leak its locals.
//
// Scope: actor + coroutine + generator bodies. Plain functions
// don't need it -- their crash propagates to the caller, who's
// responsible for not leaking, and Phorm has no try/catch so a
// plain-function crash means process exit anyway.
//
// Known limitation: only allocations with `hasStackStorage` (a
// STACK_ALLOC marker or otherwise materialized to a stack slot)
// are covered. Register-only owned values can't be cleaned up by
// the frame destructor because there's no slot to find them at.
// For those cases the cleanup path still runs but the body's
// register-only locals leak. Forcing stack storage for handle
// types in these bodies is the proper IRGen-level fix.
//
// This half schedules the return clears.
void DropElaboration::SuspendRun::scheduleReturnClears() {
    // Schedule return clears (suspendId=-1) so natural-return
    // paths reset checkpoint state before death-cleanup.
    //
    // Insertion point: BEFORE the standard epilogue's "MOV RSP,
    // RBP" -- i.e. while RSP is still inside the caller-allocated
    // body frame. Inserting between POP RBP and X86_RET would put
    // the CALL's pushed return address on top of the CALLER's
    // stack frame, corrupting it. genFrameExit emits the epilogue
    // as a fixed sequence: [optional COPY return], MOV RSP RBP,
    // POP RBP, X86_RET. We match OpRegistry::RETURN (script-level returns
    // before cc_lowering) and the X86_RET emitted directly by
    // genFrameExit. For X86_RET we back up over POP RBP + MOV RSP
    // RBP so the clear lands before the epilogue.
    for (auto& blkOwned : cfg.blocks) {
        CFGBlock* blk = blkOwned.get();
        if (!blk->reachable) continue;
        const auto& instrs = blk->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            if (instrs[i].op == OpRegistry::RETURN) {
                insertSites.push_back({blk, i, -1, /*isCheckpoint=*/true});
            } else if (instrs[i].op == Op::X86_RET) {
                // Back up over the WHOLE epilogue, in either frame mode (epilogueStart):
                // emitted after the frame is torn down, two things go wrong at once, both
                // silent until the callee is big:
                //   - the CALL pushes its return address (and the callee's
                //     whole frame) below the RESTORED RSP, i.e. on top of the
                //     CALLER's frame -- exactly the corruption the comment
                //     above warns about;
                //   - its Local(0) frame-slot argument still lowers to
                //     [RSP + stackSize], which now points past the frame into
                //     the caller.
                // A tiny callee scribbles on dead caller bytes and survives; a
                // CRT formatting call does not.
                insertSites.push_back({blk, epilogueStart(instrs, i), -1, /*isCheckpoint=*/true});
            }
        }
    }
}

// Per-allocation checkpoints. Build (block, defIndex) -> allocs.
//
// Only STACK_ALLOC-anchored allocations are eligible. STACK_ALLOC
// is emitted by IRGen AFTER the alloc's init+store completes, so
// a checkpoint at defIndex+1 (after STACK_ALLOC) sees a fully
// initialized slot. CALL-anchored allocations (where defIndex
// points to the alloc CALL itself) would put the checkpoint
// BETWEEN the call result and the subsequent slot store -- the
// cleanup destructor would then dereference an uninitialized
// slot.
void DropElaboration::SuspendRun::scheduleAllocCheckpoints() {
    std::unordered_map<CFGBlock*, std::map<size_t, std::vector<const TrackedAllocation*>>>
        defsByBlock;
    for (const auto& [scopeId, allocs] : allocsByScope) {
        for (const auto& alloc : allocs) {
            // Which test keeps an allocation out of the checkpoints: each leaves it
            // uncleaned if the body dies, so the reason is printed, not just skipped.
            const char* skip = !alloc.defBlock ? "no def block"
                             : !alloc.hasStackStorage ? "no stack storage"
                             : !alloc.isStructMarker ? "not STACK_ALLOC-anchored"
                             : !alloc.type ? "no type"
                             : de.replacedAllocIds_.count(alloc.allocId) ? "replaced"
                             : nullptr;
            CFG_DEBUG_PRINT("DropElaboration", "  checkpoint candidate alloc_id=%d type=%s -> %s\n",
                            alloc.allocId, alloc.type ? alloc.type->name.c_str() : "?",
                            skip ? skip : "checkpointed");
            if (skip) continue;
            defsByBlock[alloc.defBlock][alloc.defIndex].push_back(&alloc);
        }
    }

    // Walked in CFG block order, not map order: the map is keyed by POINTER, so its
    // order is heap-address order, which differs run to run -- and the loop below
    // hands out suspend ids, so the emitted code differed with it.
    for (auto& blkOwned : cfg.blocks) {
        CFGBlock* blk = blkOwned.get();
        auto bkv = defsByBlock.find(blk);
        if (bkv == defsByBlock.end() || !blk->reachable) continue;
        for (auto& dkv : bkv->second) {
            size_t defIdx = dkv.first;
            // Checkpoint sits at instr position (defIdx + 1); the
            // live-set walk uses i = defIdx + 1 and correctly
            // includes the just-defined alloc(s).
            size_t cpIdx = defIdx + 1;

            Function::SuspendPoint pt;
            pt.suspendId = nextSuspendId++;

            collectLiveSlots(pt, blk, cpIdx);

            CFG_DEBUG_PRINT("DropElaboration",
                "  alloc-def checkpoint id=%d block=%s defIdx=%zu live=%zu\n",
                pt.suspendId, blk->label().c_str(), defIdx,
                pt.liveSlots.size());

            insertSites.push_back({blk, cpIdx, pt.suspendId, /*isCheckpoint=*/true});
            de.func_->suspendPoints.push_back(std::move(pt));
        }
    }
}

// Second pass -- insert `MOV_RI <fresh>, suspendId; CALL __set_suspend`
// before each suspend instruction. Group sites by block, then walk
// each block's sites in descending order so earlier indices stay
// valid as we splice. The fresh GPR comes from run()'s minter_.
// The CALL has no result and
// a single i32 argument; CCLowering will assign RCX when it runs.
void DropElaboration::SuspendRun::insertSetSuspendCalls() {
    std::unordered_map<CFGBlock*, std::vector<InsertSite>> sitesByBlock;
    for (const auto& s : insertSites) sitesByBlock[s.block].push_back(s);

    for (auto& [blk, sites] : sitesByBlock) {
        std::sort(sites.begin(), sites.end(),
                  [](const InsertSite& a, const InsertSite& b) {
                      return a.instrIdx > b.instrIdx;
                  });
        auto& instrs = blk->irBlock->instructions;
        const auto& bi = de.callables_->builtins();
        for (const auto& s : sites) {
            // A resume in an actor body takes its bracket as arguments (phorm_coro_resume_marked
            // records both ids): one call where the pair made three, in a generator loop's every
            // iteration.
            Instruction& suspend = instrs[s.instrIdx];
            if (!s.isCheckpoint && setSuspend == bi.actor_set_suspend && suspend.op == OpRegistry::CALL &&
                suspend.callTarget == bi.coro_resume) {
                VReg base = de.minter_->mint(8, /*isSigned=*/false);
                Instruction baseLea = frameOrPtrLea(base, physGpr(x64::RBP), 0);
                VReg ids = de.minter_->mint(8, /*isSigned=*/false);
                const int64_t packed = (static_cast<int64_t>(s.resumeId) << 32) |
                                       static_cast<int64_t>(static_cast<uint32_t>(s.suspendId));
                Instruction idsMov = Instr::mov_ri(ids, packed);
                suspend.callTarget = bi.coro_resume_marked;
                suspend.funcName = qualifiedCallName(bi.coro_resume_marked);
                suspend.callArgs.push_back(ids);
                suspend.callArgs.push_back(base);
                suspend.callArgTypes.push_back(de.types_->builtins().t_i64);
                suspend.callArgTypes.push_back(bytePtrType);
                // Six arguments: two on the stack under Win64, whose area IRGen sized for four.
                if (suspend.callArgs.size() > x64::NUM_PARAM_REGS)
                    de.func_->outgoingArgsCount =
                        std::max(de.func_->outgoingArgsCount, suspend.callArgs.size() - x64::NUM_PARAM_REGS);
                Instruction seq[] = {std::move(baseLea), std::move(idsMov)};
                instrs.insert(instrs.begin() + s.instrIdx, std::make_move_iterator(std::begin(seq)),
                              std::make_move_iterator(std::end(seq)));
                continue;
            }
            // Real suspend point:
            //   Pre-suspend:  __set_suspend(N)
            //   Post-suspend: __set_suspend(resumeId) to leave the parked-at-N
            //   state once the body resumes. Without it, a body that
            //   successfully resumed past suspend N and then returned
            //   naturally would still appear "parked at N" to the
            //   death-cleanup path, which would re-run the frame
            //   destructor over slots the body's own epilogue had
            //   already cleaned — double-destroy crash. resumeId is the
            //   resume checkpoint (its live set, after the call) where the
            //   body has crash checkpoints, -1 otherwise.
            //
            // Checkpoint (alloc-def, X86_RET clear):
            //   Single set-call at instrIdx — no post-clear. The next
            //   checkpoint or X86_RET clear overwrites it.
            // Pass the FRAME BASE as the second arg so the runtime's frame
            // destructor (__frame_dtor_<body>) can locate live slots at
            // `framePtr + disp` (disp = the RBP-relative slot offset). This
            // must work regardless of the helper's own prologue AND of the
            // body function's frame-pointer policy:
            //   - RBP model:    the frame base IS RBP.
            //   - frameless:    RBP is an ordinary allocatable GPR; the frame
            //     base is the post-prologue `RSP + stackSize`.
            // Emitting it as a slot-form LEA of Local(0) (via frameOrPtrLea)
            // resolves to exactly the right base in BOTH models — FrameFinalize
            // binds Local(0) to [RBP+0] (=RBP) or [RSP+stackSize+0]. A fresh
            // base LEA is emitted right before each set-call (rather than once
            // and held across the yield) so it never has to stay live across
            // the suspend's caller-saved clobbers. CCLowering then copies the
            // base reg into the arg register (RDX).
            VReg preBase = de.minter_->mint(8, /*isSigned=*/false);
            Instruction preBaseLea = frameOrPtrLea(preBase, physGpr(x64::RBP), 0);
            VReg preReg = de.minter_->mint(8, /*isSigned=*/false);
            Instruction preMov  = Instr::mov_ri(preReg, s.suspendId);
            Instruction preCall = Instr::call(
                setSuspend, {preReg, preBase},
                {i32Type, bytePtrType}, NO_REG, false, /*scopeId=*/-1, nullptr);
            if (!s.isCheckpoint) {
                VReg postBase = de.minter_->mint(8, /*isSigned=*/false);
                Instruction postBaseLea = frameOrPtrLea(postBase, physGpr(x64::RBP), 0);
                VReg postReg = de.minter_->mint(8, /*isSigned=*/false);
                Instruction postMov  = Instr::mov_ri(postReg, s.resumeId);
                Instruction postCall = Instr::call(
                    setSuspend, {postReg, postBase},
                    {i32Type, bytePtrType}, NO_REG, false, /*scopeId=*/-1, nullptr);
                // One range insert instead of three at the same index: each
                // insert shifts the whole block tail. The order is baseLea,
                // mov, call.
                Instruction postSeq[] = { std::move(postBaseLea),
                                          std::move(postMov),
                                          std::move(postCall) };
                // Past the call's return-register capture, not straight after the call:
                // a SysV aggregate result is still in RAX:RDX there, and this is a call.
                instrs.insert(instrs.begin() + cfgAfterCallResult(*blk->irBlock, s.instrIdx),
                              std::make_move_iterator(std::begin(postSeq)),
                              std::make_move_iterator(std::end(postSeq)));
            }
            Instruction preSeq[] = { std::move(preBaseLea),
                                     std::move(preMov),
                                     std::move(preCall) };
            instrs.insert(instrs.begin() + s.instrIdx,
                          std::make_move_iterator(std::begin(preSeq)),
                          std::make_move_iterator(std::end(preSeq)));
        }
    }
}

void DropElaboration::collectSuspendPoints(
    CFG& cfg,
    const std::unordered_map<int64_t, std::vector<TrackedAllocation>>& allocsByScope,
    const ConsumedMap& consumed)
{
    func_->suspendPoints.clear();

    // Only an actor or coroutine BODY has suspend points: its record (ActorState /
    // CoroutineContext) is what a kill, destroy or crash reads, through the body's own
    // __frame_dtor. Any other function -- a `$actor` version, a plain function charged in
    // place -- has no record of its own: a set-suspend pair there writes nothing with no
    // coroutine running, and with one running it would hand the coroutine body's frame dtor
    // another function's id and frame.
    constexpr FunctionKind kSuspendableBodies = FunctionKind::Actor | FunctionKind::Coroutine;
    if (!hasKind(func_->kind, kSuspendableBodies)) return;

    SuspendRun run(*this, cfg, allocsByScope, consumed);
    run.collectScopeEnds();
    run.collectSuspendOps();
    // Per-STACK_ALLOC checkpoints and a pre-epilogue clear, so a body that crashes (actor) or
    // is destroyed mid-yield (coroutine) has its live owned slots found.
    run.scheduleReturnClears();
    run.scheduleAllocCheckpoints();

    if (func_->suspendPoints.empty()) return;

    CFG_DEBUG_PRINT("DropElaboration",
        "  collected %zu suspend points in %s\n",
        func_->suspendPoints.size(), func_->name.c_str());

    if (!run.setSuspend) {
        // Builtins not registered (e.g. minimal test harness) -- just
        // skip emission. The collected suspendPoints table is still
        // valid for the IRGen synthesis side.
        return;
    }

    run.insertSetSuspendCalls();
}

void DropElaboration::stripScopeMarkers(CFG& cfg) {
    size_t removed = 0;
    for (auto& block : cfg.blocks) {
        auto& instrs = block->irBlock->instructions;
        auto newEnd = std::remove_if(instrs.begin(), instrs.end(),
            [](const Instruction& i) {
                return i.op == OpRegistry::SCOPE_BEGIN || i.op == OpRegistry::SCOPE_END ||
                       i.op == OpRegistry::STACK_ALLOC || i.op == OpRegistry::CONSUME_SLOT;
            });
        removed += std::distance(newEnd, instrs.end());
        instrs.erase(newEnd, instrs.end());
    }
    CFG_DEBUG_PRINT("DropElaboration", "  stripped %zu scope markers\n", removed);
}

bool expandDropsToCalls(CFG& cfg, AnalysisManager& am) {
    const TypeRegistry& types = am.getTypeRegistry();
    Function* fn = cfg.function;
    VRegMinter minter(cfg);
    std::optional<FrameSlotId> handleSlot;   // one per function: each use stores, then calls
    int nextId = 0;
    // Blocks holding a spliced drop template's code, and the skip blocks cut from them. A DROP
    // there stays a CALL, which bounds the expansion at one level whatever the types contain
    // (an Array<Node> inside a Node would otherwise splice each into the other forever).
    std::unordered_set<BasicBlock*> fromTemplate;
    // Blocks inside a loop, for a loop-only template; read before any edit, and a skip block
    // inherits its cut block's membership.
    std::unordered_set<BasicBlock*> inLoop;
    if (!fn->dropTemplates.empty()) {
        am.getResult<LoopAnalysis>(cfg);
        for (auto& b : cfg.blocks)
            if (b->reachable && b->loop) inLoop.insert(b->irBlock);
    }
    // A phi's arguments are positional in its block's predecessor list, and a cut moves
    // the cut block's successor edges to its skip block: the successors' phis must follow.
    // (LICM's pre-SSA store promotion leaves an exit phi whose predecessor is exactly a
    // block a scope-end drop then cuts; realigned by position, it would take the
    // preheader's value on the latch edge.) Snapshotted before the first edit.
    std::vector<PhiArgsByPred> phiCaps;
    // Indexed: each expansion appends its call and skip blocks, and the skip block (holding the
    // rest of the cut block) is scanned in turn.
    for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
        CFGBlock* cb = cfg.blocks[bi].get();
        if (!cb->reachable) continue;
        auto& ins = cb->irBlock->instructions;
        size_t at = ins.size();
        const CallableInfo* dtor = nullptr;
        TypeInfo::ConstPointer type = nullptr;
        const std::string where = std::string("expandDropsToCalls: '") + fn->name.c_str() + "'";
        for (size_t i = 0; i < ins.size(); ++i) {
            if (ins[i].op != OpRegistry::DROP) continue;
            if (ins[i].rd == NO_REG) throw std::runtime_error(where + ": DROP without a value");
            // The type this registry owns for the DROP's type (TypeRegistry::canonical).
            type = types.canonical(ins[i].callReturnType);
            if (!type) throw std::runtime_error(where + ": DROP without a type");
            if (type->isConst() && type->base) type = type->base;
            dtor = type->destructor_;
            // An imported specialization's destructor is named at IRGen start
            // (nameSpecializationDestructors); nothing else should reach here unnamed.
            if (!dtor || dtor->signature.size() < 2)
                throw std::runtime_error(where + ": DROP of '" + type->traceName()
                                         + "', which has no destructor to call");
            at = i;
            break;
        }
        if (at == ins.size()) continue;

        const Instruction drop = ins[at];

        if (nextId == 0) phiCaps = cfgSnapshotPhis(cfg);
        const std::string id = std::to_string(nextId++);
        BasicBlock* callIR = cfgMakeBlock(cfg, ("drop.call." + id).c_str()).ir;
        NewCfgBlock skip = cfgMakeBlock(cfg, ("drop.skip." + id).c_str());
        BasicBlock* skipIR = skip.ir;
        // The skip block takes the cut block's tail, terminator included: every edge that
        // left the cut block now leaves the skip block.
        cfgRekeyPhiPred(phiCaps, cb, skip.cfgb);
        const bool insideTemplate = fromTemplate.count(cb->irBlock) != 0;
        if (insideTemplate) fromTemplate.insert(skipIR);
        const bool dropInLoop = inLoop.count(cb->irBlock) != 0;
        if (dropInLoop) inLoop.insert(skipIR);
        // A FRAME ADDRESS IS NEVER NULL (LLVM folds a null compare of an alloca for the same
        // reason), so a DROP of a stack slot needs no guard: its address register's last def
        // in this block is the slot `lea`. A guard would leave a dead branch around every
        // spliced destructor once its body folds away.
        bool frameAddr = false;
        for (size_t k = at; k-- > 0; ) {
            if (InstrAccess::getDef(ins[k]) != drop.rd) continue;
            if (ins[k].op == Op::LEA_R) {
                const MemOperand addr = memOperand(ins[k]);
                frameAddr = std::get_if<SlotAddr>(&addr) != nullptr;
            }
            break;
        }
        skipIR->instructions.assign(ins.begin() + at + 1, ins.end());
        ins.resize(at);
        if (!frameAddr) {
            ins.push_back(Instr::test_rr(drop.rd, drop.rd));
            ins.push_back(Instr::je(skipIR));
        }
        ins.push_back(Instr::jmp(callIR));

        // inline-drops: the destructor's body in place of the CALL, every register renamed and
        // the receiver bound to the DROP's address. Its tail rejoins at the skip block.
        auto tit = fn->dropTemplates.find(dtor);
        if (!insideTemplate && !types.isHandle(type) && tit != fn->dropTemplates.end() &&
            (!tit->second.loopOnly || dropInLoop)) {
            const Function::DropTemplate& tpl = tit->second;
            std::unordered_map<VReg, VReg> regs{{tpl.thisReg, drop.rd}};
            auto rename = [&](VReg r) {
                if (x64::isVirtualReg(r) && !regs.count(r)) regs.emplace(r, minter.mintLike(r));
            };
            std::unordered_map<BasicBlock*, BasicBlock*> blockOf;
            // drop.inl.<id>.<k>.<destructor>: the expansion keeps no DROP, so its blocks say whose
            // drop it is (an IR dump read by eye, a test asking which type was dropped).
            const std::string whose = qualifiedCallName(dtor).c_str();
            for (size_t k = 0; k < tpl.blocks.size(); ++k) {
                BasicBlock* nb =
                    cfgMakeBlock(cfg, ("drop.inl." + id + "." + std::to_string(k) + "." + whose).c_str()).ir;
                blockOf.emplace(tpl.blocks[k].get(), nb);
                fromTemplate.insert(nb);
                for (const Instruction& in : tpl.blocks[k]->instructions) {
                    rename(in.rd); rename(in.rs1); rename(in.rs2); rename(in.rs3);
                    rename(in.callResult); rename(in.retValue);
                    for (VReg a : in.callArgs) rename(a);
                }
            }
            for (size_t k = 0; k < tpl.blocks.size(); ++k) {
                BasicBlock* nb = blockOf.at(tpl.blocks[k].get());
                for (const Instruction& in : tpl.blocks[k]->instructions) {
                    Instruction c = cfgCloneRemap(in, regs);
                    // A template's call lands in this body, so it is this body's call: actor code's
                    // goes to the charging version the split recorded, as the drop itself does.
                    if (c.op == OpRegistry::CALL && c.callTarget)
                        if (auto m = fn->dropCallees.find(c.callTarget); m != fn->dropCallees.end())
                            retargetCall(c, m->second);
                    // targetBlock is a union arm: a CALL keeps its funcName there.
                    const bool branches = isJumpOp(c.op) || c.op == OpRegistry::SWITCH_BR;
                    if (branches && c.targetBlock) {
                        auto bt = blockOf.find(c.targetBlock);
                        if (bt == blockOf.end()) {
                            std::string labels;
                            for (auto& tb : tpl.blocks) labels += std::string(" ") + tb->label.c_str();
                            throw std::runtime_error(where + ": drop template for '" +
                                dtor->mangledName.c_str() + "' jumps out of itself: " +
                                renderInstr(in) + " -> '" + c.targetBlock->label.c_str() +
                                "'; template blocks:" + labels);
                        }
                        c.targetBlock = bt->second;
                    }
                    for (auto& sc : c.switchCases) {
                        auto bt = blockOf.find(sc.target);
                        if (bt == blockOf.end())
                            throw std::runtime_error(where + ": drop template switches out of itself");
                        sc.target = bt->second;
                    }
                    nb->instructions.push_back(std::move(c));
                }
            }
            blockOf.at(tpl.tail)->instructions.push_back(Instr::jmp(skipIR));
            callIR->instructions.push_back(Instr::jmp(blockOf.at(tpl.blocks[0].get())));
            continue;
        }

        VReg arg = drop.rd;
        if (types.isHandle(type)) {
            if (!handleSlot) {
                // As IRGen::allocStack would: grow the locals area by one 8-byte slot.
                fn->stackSize = (fn->stackSize + 8 + 7) & ~size_t(7);
                handleSlot = makeFrameSlot(FrameSlotKind::Local, static_cast<uint32_t>(fn->stackSize));
            }
            callIR->instructions.push_back(Instr::mov_mr_slot(*handleSlot, drop.rd, 8));
            arg = minter.mint(8, false);
            callIR->instructions.push_back(Instr::lea_r_slot(arg, *handleSlot));
        }
        // Actor code drops through the destructor's charging version, as it calls (the split
        // records it: Function::dropCallees); everything else calls the destructor itself.
        const auto dc = fn->dropCallees.find(dtor);
        const CallableInfo* callee = dc != fn->dropCallees.end() ? dc->second : dtor;
        if (!fn->dropCallees.empty() && actorChargeTraceOn()) {
            std::string keys;
            for (const auto& [k, v] : fn->dropCallees) keys += std::string(" ") + k->mangledName.c_str() + "@" + std::to_string((uintptr_t)k);
            actorChargeTrace("[ACTOR-DROP] fn=%s@%p dtor=%s@%zu -> %s keys:%s", fn->name.c_str(), (void*)fn,
                             dtor->mangledName.c_str(), (size_t)(uintptr_t)dtor, callee->mangledName.c_str(), keys.c_str());
        }
        Instruction call = Instr::call(callee, {arg}, {callee->signature[1]}, NO_REG, false, -1, nullptr);
        call.setFlag(FLAG_DROP_CALL);
        callIR->instructions.push_back(std::move(call));
        callIR->instructions.push_back(Instr::jmp(skipIR));
    }
    // Consumed: every DROP of this function is expanded by now.
    fn->dropTemplates.clear();
    if (nextId > 0) {
        cfg.rebuildEdges();
        cfgRealignPhis(phiCaps, [](CFGBlock*) { return true; });
        am.invalidate(ChangeKind::Cfg);
    }
    return nextId > 0;
}

