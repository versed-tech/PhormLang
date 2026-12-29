#include <transphorm/cfg/transforms/reg_alloc.h>

#include <inphorm/operand_constraints.h>   // inphorm::implicitUses (XMM use mask)
#include <inphorm/phys_reg_set.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/mem_operand.h>   // adoptLoadOperand (a spilled FMA multiplicand)
#include <transphorm/op_registry.h>                // renderInstr (scratch-exhaustion diagnostics)
#include <transphorm/phorm_flags.h>                        // kLegacyReqRegEvict (A/B toggle)

#include <transphorm/cfg/analyses/interference_rules.h>   // forEachEarlyClobberSource
#include <transphorm/cfg/analyses/liveness.h>
#include <transphorm/cfg/frame_layout.h>
#include <transphorm/cfg/transforms/cfg_edit.h>   // cfgAfterAllocLocals

#include <algorithm>
#include <stdexcept>
#include <string>


// Whether `r` is one of the ABI's integer parameter registers.
static bool isParamGpr(VReg r) {
    for (size_t i = 0; i < x64::NUM_PARAM_REGS; ++i)
        if (r == physGpr(x64::PARAM_REG[i])) return true;
    return false;
}

// Whether `r` is one of the ABI's floating-point parameter registers.
static bool isParamXmm(VReg r) {
    for (size_t i = 0; i < x64::NUM_XMM_PARAM_REGS; ++i)
        if (r == physVec(x64::XMM_PARAM_REG[i])) return true;
    return false;
}

std::vector<DependencyRunner> RegisterAllocator::dependencies() {
    return { CFG2_ANALYSIS_DEP(LivenessAnalysis) };
}

bool RegisterAllocator::run(CFG& cfg, AnalysisManager& am) {
    CFG_DEBUG_FUNC("RegAlloc", cfg.function->name.c_str());

    modified_ = false;
    // Per-function scratch arena: all the maps/sets below bump-allocate from it
    // instead of the global heap. It's the AnalysisManager's per-function arena
    // (same one the SSA interference graph uses) -- never reset mid-function, dies
    // with `am`. Binding the containers here (fresh pass object per function) routes
    // their node/bucket storage through the arena, killing the per-function heap
    // churn that contends across parallel workers.
    scratch_ = &am.scratch();
    // Reconstruct every per-function scratch container BOUND to the arena (a fresh
    // pass object per function default-constructs them heap-backed; rebinding
    // here routes their storage through the arena). Assigning a fresh arena vector
    // also clears the prior function's contents.
    intervals_          = arenaVec<LiveInterval>();
    callSites_          = arenaVec<size_t>();
    divSites_           = arenaVec<size_t>();
    divDivisorVRegs_    = arenaVec<VReg>();
    shiftSites_         = arenaVec<size_t>();
    for (auto& v : physDefPoints_) v = arenaVec<size_t>();
    // XMM_SCRATCH1/2 are reserved for spill/reload: held from the start, never freed.
    allocated_ = PhysRegSet{physVec(x64::XMM_SCRATCH1), physVec(x64::XMM_SCRATCH2)};
    homespaceUsed_.fill(false);
    virtToInterval_     = arenaMap<VReg, size_t>();
    usedCalleeSaved_    = PhysRegSet{};
    func_ = cfg.function;
    // Vector values are created only by passes
    // that run at -O2, where this allocator never runs; its 8-byte slots and
    // scalar copies would truncate one. Refuse rather than miscompile.
    if (func_ && func_->vectorBytes)
        throw std::runtime_error(std::string("RegAlloc(legacy): ") + func_->name.c_str()
                                 + " holds " + std::to_string(func_->vectorBytes)
                                 + "-byte vector values; only the SSA allocator places them");
    // Start spill slots AFTER space already allocated by IRGen for locals
    nextSpillSlot_ = func_ ? static_cast<int32_t>(func_->stackSize) : 0;
    spillSlots_ = arenaVec<SpillSlot>();

    // XMM allocation
    xmmIntervals_       = arenaVec<LiveInterval>();
    xmmVirtToInterval_  = arenaMap<VReg, size_t>();

    // Trigger liveness -- extendIntervalsForLoops consults per-block liveOut to identify true loop-carried vregs (live at
    // a tail block's exit) vs. in-loop temps that fully die within an
    // iteration. Must run before any extend call below.
    am.getResult<LivenessAnalysis>(cfg);

    // Compute reverse-post-order ONCE and share it across every interval builder /
    // loop-extend / coalesce below (five consumers). The CFG block structure is
    // stable from here until rewriteInstructions (which rebuilds block bodies).
    rpo_ = cfg.reversePostOrder();
    markIncomingHolds();

    // Phase 1: Build live intervals
    buildIntervals(cfg);

    // Phase 1.5: Build XMM live intervals (do this early to check if any work needed)
    buildXmmIntervals(cfg);
    extendIntervalsForLoops(cfg, xmmIntervals_, "XMM ");

    if (intervals_.empty() && xmmIntervals_.empty()) {
        CFG_DEBUG_PRINT("RegAlloc", "No virtual registers to allocate\n");
        clearUnallocatedCallResults(cfg);
        // Still need to finalize stackSize (add shadow for any outgoing
        // calls); fall through to the metadata block at the end.
        finalizeStackSize(cfg);
        return modified_;
    }

    // GPR allocation (Phase 2-6)
    if (!intervals_.empty()) {
        // Phase 2: Mark call-crossing intervals
        markCallCrossings();

        // Phase 2b: Mark div-crossing intervals (RDX clobbered by IDIV/DIV)
        markDivCrossings();

        // Phase 2c: Mark shift-crossing intervals (RCX clobbered by emitter
        // when a shift's rs1 wasn't naturally allocated to RCX — see
        // jit_emitter.cpp's SHL_RR/SHR_RR/SAR_RR cases).
        markShiftCrossings();

        // Phase 3: Identify parameter intervals for homespace spilling
        identifyParameters();

        // Phase 3.5: Register coalescing — merges MOV_RR vrd, vrs1 pairs where
        // rs1 dies at this MOV (its interval ends here) and rd's interval
        // starts here. Both vregs get the same physical register; the
        // surviving `MOV_RR phys, phys` is removed by copy-elim. Without
        // this, every `result = lhs op rhs` IRGen pattern (mov_rr rd, lhs;
        // op rd, rhs) burns a fresh stack slot per intermediate when the
        // function is at all register-pressured — see the SHA-1 round body
        // bench in conphorm/test_byteloop_bench.cpp.
        coalesceMovRR(cfg);

        // Phase 4: Collect allocation hints from COPY instructions (for coalescing)
        collectHints(cfg);

        // Phase 5: Linear scan allocation (honors hints for coalescing)
        linearScan();

        // PHORM_VERIFY: validate the GPR coloring's ABI-clobber + forbid invariants
        // before it is baked into instructions (no-op unless kVerify).
        verifyLegacyAllocation(cfg);

        // Phase 6: Rewrite instructions and insert spill code
        rewriteInstructions(cfg);
    }

    // Phase 7: XMM linear scan allocation (intervals built in Phase 1.5)
    if (!xmmIntervals_.empty()) {
        markXmmCallCrossings();
        linearScanXmm();
        verifyLegacyXmmAllocation(cfg);

        // Phase 9: Rewrite XMM instructions
        rewriteXmmInstructions(cfg);
    }

    // Phase 9.5: Scan for physical callee-saved registers already in the IR
    // (e.g., from module-compiled functions where XMM allocation already ran,
    // and the registers an #asm block names)
    scanPhysicalCalleeSaved(cfg);

    // Phase 10: Emit callee-saved register prologue/epilogue
    if (!usedCalleeSaved_.empty()) {
        emitCalleeSavedPrologueEpilogue(cfg);
    }

    // Phase 10.5: Home any spilled incoming register params (store the arriving
    // param register into its spill slot at entry). Unconditional -- a function
    // can spill a param without using any callee-saved register.
    homeSpilledParams(cfg);

    clearUnallocatedCallResults(cfg);
    finalizeStackSize(cfg);
    return modified_;
}

// CCLowering runs before this allocator and emits `COPY vN = RAX` (or XMM0) after every
// value-returning CALL, so that COPY carries the result -- and its spill -- and the CALL's own
// callResult is only a name. A callResult the allocation left virtual (spilled, or its COPY
// removed as dead so it never had an interval) therefore names nothing live. Clear it, so no
// virtual register survives allocation; the executors already skip a callResult >= NUM_GPRS.
void RegisterAllocator::clearUnallocatedCallResults(CFG& cfg) {
    for (auto& blk : cfg.blocks) {
        if (!blk || !blk->irBlock) continue;
        for (auto& instr : blk->irBlock->instructions) {
            if (x64::isVirtualReg(instr.callResult())) {
                instr.setCallResult(NO_REG);
                modified_ = true;
            }
        }
    }
}

// Finalize stack frame layout: add shadow + outgoing-args space on top
// of the locals/spills/saves region, align to 16, and re-patch the
// prologue's SUB_RI RSP / LEA_R RBP / ALLOC_LOCALS marker. Called at
// the end of run() (and from the early-exit path when there are no
// virtual registers to allocate — leaf-ish functions can still have
// CALLs and need shadow space).
void RegisterAllocator::finalizeStackSize(CFG& cfg) {
    if (!func_) return;
    // Legacy semantics: spillSlotsSize tracks the post-locals end (locals
    // + spills + saves), since `nextSpillSlot_` starts at the locals end
    // and grows downward. The SSA path stores just the spill portion in
    // the same field -- an inconsistency between the two paths.
    func_->spillSlotsSize = nextSpillSlot_;

    // Shared frame-finalize: adds shadow + outgoing-args, 16-aligns,
    // writes fn->stackSize, re-patches the prologue placeholders.
    FrameLayout::finalize(cfg, static_cast<size_t>(nextSpillSlot_));
}

// =========================================================================
// Phase 1: Build Live Intervals
// =========================================================================

// How many instructions after `ins[i]` its parallel-move group runs: the distance to the
// group's FLAG_PM_LAST copy, 0 for an instruction in no group. A group's copies happen at
// once (CopyEliminationSsa resolves them as one move), so each member's destination is
// live until the last of them: two members on one register leave one value, not two.
// (SysV's six integer parameters: an unused one's copy kept RCX and the next was given
// RCX too, `rcx <- rcx | rcx <- r8`, and the group resolved to the wrong value.)
static size_t parallelGroupTail(const std::vector<Instruction>& ins, size_t i) {
    if (!ins[i].hasFlag(FLAG_PM_MEMBER)) return 0;
    size_t j = i;
    while (j < ins.size() && !ins[j].hasFlag(FLAG_PM_LAST)) ++j;
    if (j == ins.size())
        throw std::runtime_error("parallelGroupTail: a parallel-move member with no FLAG_PM_LAST after it in its block");
    return j - i;
}

void RegisterAllocator::buildIntervals(CFG& cfg) {
    CFG_DEBUG_PRINT("RegAlloc", "Building live intervals\n");

    // Use RPO iteration so globalIdx reflects execution order.
    // Creation order places && short-circuit blocks AFTER if.then/if.end,
    // but they execute BEFORE them, causing intervals that look non-overlapping
    // in creation order but conflict at runtime.
    auto& rpoBlocks = rpo_;   // shared RPO, computed once in run()
    const PhysRegSet asmPins = func_ ? func_->asmPins() : PhysRegSet{};
    size_t globalIdx = 0;
    for (auto* block : rpoBlocks) {
      for (size_t localIdx = 0; localIdx < block->irBlock->instructions.size(); ++localIdx) {
        Instruction& instr = block->irBlock->instructions[localIdx];
        // Track call sites. DROP / CORO_YIELD count: the JIT emitter
        // generates function calls inside their handlers (destructor calls,
        // phorm_free, phorm_coro_yield). Without this, the allocator may
        // assign caller-saved registers to values live across them, which
        // get clobbered by the internal calls. (See InstrAccess::
        // isFullClobberCall — the SSA path's computeLiveAcrossCall uses the
        // same predicate.)
        if (InstrAccess::isFullClobberCall(instr.op)) {
            callSites_.push_back(globalIdx);
        }

        // Track div/mod sites (x86 IDIV/DIV clobber RDX) and the divisor
        // vreg so markDivCrossings can mark it as crossesDiv. The emitter
        // assumes the divisor lives in a register OTHER than RDX (it zeroes
        // RDX as the high half of the dividend before issuing the div), so
        // a divisor allocated to RDX results in `div rdx` after `xor rdx,rdx`
        // → divide-by-zero. Without this, markDivCrossings only marks
        // intervals that *cross* the div site; the divisor's interval ends
        // at the div site, so it would otherwise be eligible for RDX.
        // 3-address shape: divisor is rs2 (rs1 is the dividend, == rd). A high multiply
        // (SMULH/UMULH) clobbers the same pair and is tracked the same way.
        if (isRaxRdxPairOp(instr.op)) {
            divSites_.push_back(globalIdx);
            divDivisorVRegs_.push_back(instr.rs2);
        }

        // Track shift sites (x86 SHL/SHR/SAR/ROL/ROR by reg only take CL —
        // the emitter materialises the count into CL via `mov rcx, <rs2>`
        // when rs2 wasn't naturally allocated to RCX, which clobbers
        // anything else live-in-RCX across the shift). 3-address shape:
        // value is rs1 (== rd), count is rs2.
        if (isClCountShift(instr.op)) {
            shiftSites_.push_back(globalIdx);
        }

        // After CC Lowering, instructions contain a mix of physical (0-15)
        // and virtual (16+) registers. Only track virtual registers since
        // those are what we need to allocate to physical registers.

        // Update interval for destination register
        // Skip XMM virtuals - they're handled separately
        // NOTE: For some ops, rd is a USE not a DEF:
        // - Memory store ops (MOV_MR, etc.): rd is the base address
        // - DROP: rd is the value to drop
        // Table-driven: InstrDesc::is_rd_use is the single source of truth (a
        // hand list of store ops misses rows and treats them as defs).
        bool isRdAUse = InstrAccess::isRdUse(instr.op);

        if (x64::isVirtualReg(instr.rd) && !InstrAccess::isXmmVirtual(instr.rd, func_)) {
            // For memory stores and DROP, rd is a USE, not a DEF
            updateInterval(instr.rd, globalIdx, !isRdAUse);
            if (!isRdAUse) updateInterval(instr.rd, globalIdx + parallelGroupTail(block->irBlock->instructions, localIdx), false);
        }

        // Update intervals for source registers (uses)
        if (x64::isVirtualReg(instr.rs1) && !InstrAccess::isXmmVirtual(instr.rs1, func_)) {
            updateInterval(instr.rs1, globalIdx, false);
        }
        if (x64::isVirtualReg(instr.rs2) && !InstrAccess::isXmmVirtual(instr.rs2, func_)) {
            updateInterval(instr.rs2, globalIdx, false);
        }

        // Fold the instruction table's hard per-operand GPR forbids onto the
        // operand intervals, so linearScan never colours them a forbidden
        // physreg. Table-driven (operandConstraints), not a hand shift/div
        // op-list that drifts, and near-free: the per-operand mask is 0 for all
        // but a handful of ops (variable-count shifts forbid RCX on rd/rs1).
        // Reuses this per-instruction walk, so no extra pass -- compile speed is
        // the legacy path's purpose.
        {
            inphorm::OperandConstraints oc = inphorm::operandConstraints(instr.op);
            auto forbidGpr = [&](VReg r, PhysRegSet forbidden) {
                forbidden = forbidden.onlyFile(RegCls::Gpr);
                if (forbidden.empty() || !x64::isVirtualReg(r) || InstrAccess::isXmmVirtual(r, func_)) return;
                auto it = virtToInterval_.find(r);
                if (it != virtToInterval_.end())
                    intervals_[it->second].forbiddenGpr |= forbidden;
            };
            forbidGpr(instr.rd,  oc.rd.forbidden);
            forbidGpr(instr.rs1, oc.rs1.forbidden);
            forbidGpr(instr.rs2, oc.rs2.forbidden);
        }

        // IRGen: check callArgs for CALL instructions
        for (VReg argReg : instr.callArgs) {
            if (x64::isVirtualReg(argReg) && !InstrAccess::isXmmVirtual(argReg, func_)) {
                updateInterval(argReg, globalIdx, false);
            }
        }

        // IRGen: check retValue for RETURN instructions
        if (instr.op == OpRegistry::RETURN && x64::isVirtualReg(instr.retValue()) && !InstrAccess::isXmmVirtual(instr.retValue(), func_)) {
            updateInterval(instr.retValue(), globalIdx, false);
        }

        // Record explicit GPR *parameter*-register defs — the
        // `COPY RCX<-v` / `MOV RDX<-imm` arg-marshaling instructions
        // cc_lowering inserts at call sites. A virtual interval that
        // spans such a point can't be allocated that reg (it'd be
        // clobbered by the marshal). We track only the param regs
        // (RCX/RDX/R8/R9 on Win64) — that's where the cc_lowering
        // shuffle conflict lives; tracking every physreg def (RAX from
        // CALL results, etc.) over-constrains for no benefit (cross-call
        // values are already forced callee-saved).
        //
        // `#asm` pins are the other place the constraint is real. The input
        // marshal writes them one `COPY pin, v` at a time, so a value live
        // across a SIBLING pin's copy must not sit in that pin: recording only
        // the block itself would let a later marshal source share an earlier
        // pin (`mov rsi, r8 ; mov rdi, rsi` reads the just-overwritten rsi).
        // The output marshal is the mirror: a pin still
        // holds its result until its own `COPY v, pin` reads it, so that read
        // is an occupancy point for every output defined before it.
        if (instr.op == Op::COPY && !instr.isRdFP() && x64::isPhysicalReg(instr.rs1) &&
            asmPins.contains(instr.rs1))
            physDefPoints_[instr.rs1.num()].push_back(globalIdx);
        if (!instr.isRdFP() && x64::isPhysicalReg(instr.rd)) {
            VReg def = instr.rd;
            const bool tracked = asmPins.contains(def) || isParamGpr(def);
            // Only when `rd` is actually a def (not a memory-store base). For
            // CALL the result is in callResult, not rd, so this never fires
            // for CALL.
            bool rdIsUse = (instr.op == Op::MOV_MR ||
                            instr.op == Op::MOVSD_MR || instr.op == Op::MOVSS_MR);
            if (tracked && !rdIsUse) physDefPoints_[def.num()].push_back(globalIdx);
        }

        // `#asm` reserved GPRs. The block's named in / out / clobber physregs
        // are occupied across it: the input pins are written by the marshal
        // COPYs before it and must survive until the block reads them, and the
        // outputs / clobbers are written by the block itself. A virtual live
        // ACROSS the block cannot sit in any of them.
        //
        // Neither half is seen by the tracking above: the block's own writes
        // reach the output marshal (`COPY <vreg>, <phys>`) whose `rd` is
        // virtual, and the input pins escape the param-reg filter whenever the
        // pin is not RCX/RDX/R8/R9. Untracked, a loop counter could be
        // allocated RAX across an `out(rax, ...)` block, which overwrites it.
        // The SSA allocator applies the same rule via its own asm forbid.
        if (instr.op == Op::ASM_BLOCK && func_) {
            PhysRegSet reserved = InstrAccess::asmWrittenRegs(instr, *func_);
            if (const AsmBlockPayload* pl = func_->asmPayloadOf(instr)) reserved |= pl->inputs;
            reserved.onlyFile(RegCls::Gpr).forEach([&](VReg r) { physDefPoints_[r.num()].push_back(globalIdx); });
        }
        ++globalIdx;
      }
    }

    CFG_DEBUG_PRINT("RegAlloc", "Found %zu intervals, %zu call sites\n",
                   intervals_.size(), callSites_.size());

    // Extend intervals for loop-carried values
    extendIntervalsForLoops(cfg, intervals_, "");

    // Debug: print intervals
    for (const auto& interval : intervals_) {
        CFG_DEBUG_INTERVAL("RegAlloc", interval.virtReg,
                          interval.start, interval.end, interval.crossesCall);
    }
}

void RegisterAllocator::updateInterval(VReg virtReg, size_t instrIdx, bool isDef) {
    auto it = virtToInterval_.find(virtReg);

    if (it == virtToInterval_.end()) {
        // New interval
        size_t idx = intervals_.size();
        virtToInterval_[virtReg] = idx;
        intervals_.emplace_back(virtReg, instrIdx, instrIdx, *scratch_);
    } else {
        // Update existing interval
        LiveInterval& interval = intervals_[it->second];
        if (isDef && instrIdx < interval.start) {
            interval.start = instrIdx;
        }
        if (instrIdx > interval.end) {
            interval.end = instrIdx;
        }
    }
}

// Extend intervals for values used inside loops but defined before
// This handles loop-carried dependencies where a value needs to survive
// multiple iterations
// RPO back-edge loop detection for extendIntervalsForLoops (see reg_alloc.h), run
// once per interval class. Unreachable blocks are absent from rpo_ /
// rpoIndex, so the membership test skips them (equivalent to `!block->reachable`).
std::vector<RegisterAllocator::LoopInfo>
RegisterAllocator::detectLoops(CFG& cfg) {
    // Use RPO for block indices, consistent with build{,Xmm}Intervals' RPO globalIdx.
    auto& rpoBlocks = rpo_;   // shared RPO, computed once in run()
    auto blockStartIdx = arenaMap<CFGBlock*, size_t>();   // arena-backed scratch (per-function)
    auto blockEndIdx   = arenaMap<CFGBlock*, size_t>();
    auto rpoIndex      = arenaMap<CFGBlock*, size_t>();
    size_t idx = 0;
    for (size_t i = 0; i < rpoBlocks.size(); ++i) {
        auto* block = rpoBlocks[i];
        rpoIndex[block] = i;
        blockStartIdx[block] = idx;
        idx += block->irBlock->instructions.size();
        blockEndIdx[block] = idx > 0 ? idx - 1 : 0;
        CFG_DEBUG_PRINT("RegAlloc", "Block %s: [%zu, %zu]\n",
                       blockId(block).c_str(),
                       blockStartIdx[block], blockEndIdx[block]);
    }

    // Build predecessor map from successor edges
    auto preds = arenaMap<CFGBlock*, std::vector<CFGBlock*>>();
    for (auto& block : cfg.blocks) {
        for (CFGBlock* succ : block->successors) {
            preds[succ].push_back(block.get());
        }
    }

    // RPO back-edge detection avoids false back-edges from && short-circuit
    // patterns (and.end -> if.then) which appear as back-edges in creation
    // order but are forward edges in RPO.
    std::vector<LoopInfo> loops;

    for (auto& block : cfg.blocks) {
        auto blockRpoIt = rpoIndex.find(block.get());
        if (blockRpoIt == rpoIndex.end()) continue;   // unreachable: absent from rpo_
        for (CFGBlock* succ : block->successors) {
            auto succRpoIt = rpoIndex.find(succ);
            if (succRpoIt == rpoIndex.end()) continue;
            CFG_DEBUG_PRINT("RegAlloc", "Edge: %s -> %s (RPO %zu -> %zu)\n",
                           blockId(block.get()).c_str(),
                           blockId(succ).c_str(),
                           blockRpoIt->second, succRpoIt->second);
            if (succRpoIt->second <= blockRpoIt->second) {
                // Back-edge found in RPO: block -> succ (tail -> header)
                // Compute natural loop body via predecessor walk
                CFGBlock* header = succ;
                CFGBlock* tail = block.get();

                auto loopBody = arenaSet<CFGBlock*>();
                loopBody.insert(header);

                auto worklist = arenaVec<CFGBlock*>();
                if (tail != header) {
                    loopBody.insert(tail);
                    worklist.push_back(tail);
                }

                while (!worklist.empty()) {
                    CFGBlock* b = worklist.back();
                    worklist.pop_back();
                    auto it = preds.find(b);
                    if (it == preds.end()) continue;
                    for (CFGBlock* pred : it->second) {
                        if (loopBody.insert(pred).second) {
                            worklist.push_back(pred);
                        }
                    }
                }

                size_t loopStart = SIZE_MAX;
                size_t loopEnd = 0;
                for (CFGBlock* b : loopBody) {
                    loopStart = std::min(loopStart, blockStartIdx[b]);
                    loopEnd = std::max(loopEnd, blockEndIdx[b]);
                }

                loops.push_back({loopStart, loopEnd, tail});
                CFG_DEBUG_PRINT("RegAlloc", "Loop detected: [%zu, %zu] (%zu blocks, tail %s)\n",
                               loopStart, loopEnd, loopBody.size(),
                               blockId(tail).c_str());
            }
        }
    }
    return loops;
}

void RegisterAllocator::extendIntervalsForLoops(CFG& cfg, ArenaVec<LiveInterval>& ivs,
                                                const char* cls) {
    if (ivs.empty()) return;
    std::vector<LoopInfo> loops = detectLoops(cfg);

    // Sort loops by size (largest first) to process outer loops last
    // This ensures inner loop extensions happen first
    std::sort(loops.begin(), loops.end(),
        [](const LoopInfo& a, const LoopInfo& b) {
            return (a.end - a.start) < (b.end - b.start);
        });

    // Iterate until fixpoint - extending an interval might make it eligible
    // for extension by an outer loop
    bool changed = true;
    int iterations = 0;
    const int maxIterations = 100;  // Safety limit

    while (changed && iterations < maxIterations) {
        changed = false;
        iterations++;

        for (const auto& loop : loops) {
            size_t loopStart = loop.start;
            size_t loopEnd = loop.end;

            for (auto& interval : ivs) {
                // Case 1: Value defined before the loop, used inside
                // Extend to end of loop so it survives all iterations
                if (interval.start < loopStart &&
                    interval.end >= loopStart &&
                    interval.end < loopEnd) {  // Changed <= to < to avoid no-op
                    CFG_DEBUG_PRINT("RegAlloc",
                        "%sExtending v%d from [%zu, %zu] to [%zu, %zu] (pre-loop def)\n",
                        cls, static_cast<int>(interval.virtReg.num()), interval.start, interval.end,
                        interval.start, loopEnd);
                    interval.end = loopEnd;
                    changed = true;
                }

                // Case 2: Value defined (or used) inside the loop with end
                // before loop.end. Extend only if the value is *actually*
                // loop-carried -- i.e., live-out at the loop's tail block.
                //
                // The check uses Liveness's per-block live-out set: a vreg
                // in `tail->liveOut` is live across the back-edge by
                // definition, so its register must be preserved up to
                // loop.end. Vregs NOT in liveOut[tail] die within the
                // iteration and don't need extension; extending them would
                // inflate the live-range graph and force spills under
                // register pressure.
                //
                // This handles diamond loop-carried correctly -- `for { if
                // (c) x = ...; use(x); }` lowers so that x is live-out at
                // the tail (one path defines, another consumes via back-
                // edge), and Liveness correctly reports it.
                if (interval.start >= loopStart &&
                    interval.start <= loopEnd &&
                    interval.end < loopEnd &&
                    loop.tail != nullptr &&
                    interval.virtReg.num() < loop.tail->liveOut.size() &&
                    loop.tail->liveOut.test(interval.virtReg.num())) {
                    CFG_DEBUG_PRINT("RegAlloc",
                        "%sExtending v%d from [%zu, %zu] to [%zu, %zu] (loop-carried, live at tail %s)\n",
                        cls, static_cast<int>(interval.virtReg.num()), interval.start, interval.end,
                        interval.start, loopEnd,
                        blockId(loop.tail).c_str());
                    interval.end = loopEnd;
                    changed = true;
                }
            }
        }
    }

    if (iterations >= maxIterations) {
        CFG_DEBUG_PRINT("RegAlloc", "WARNING: %sloop extension reached max iterations\n", cls);
    }
    CFG_DEBUG_PRINT("RegAlloc", "%sloop extension completed in %d iterations\n", cls, iterations);
}

// =========================================================================
// Phase 2: Mark Call-Crossing Intervals
// =========================================================================

// Any element of the sorted `sites` strictly inside the open range (start, end)?
// The site vectors (callSites_/divSites_/shiftSites_) and physDefPoints_[reg] are
// pushed in ascending globalIdx order by buildIntervals' RPO walk, so a binary
// search answers it. upper_bound(start) is the
// first site > start; it crosses iff that site is also < end.
template<class Vec>
static inline bool anySiteInOpenRange(const Vec& sites, size_t start, size_t end) {
    auto it = std::upper_bound(sites.begin(), sites.end(), start);
    return it != sites.end() && *it < end;
}

void RegisterAllocator::markCallCrossings() {
    for (auto& interval : intervals_)
        interval.crossesCall = anySiteInOpenRange(callSites_, interval.start, interval.end);
}

// =========================================================================
// Phase 2b: Mark Div-Crossing Intervals (RDX clobbered by IDIV/DIV)
// =========================================================================

void RegisterAllocator::markDivCrossings() {
    for (auto& interval : intervals_)
        interval.crossesDiv = anySiteInOpenRange(divSites_, interval.start, interval.end);

    // Also mark the divisor (rs1) of each div instruction. Its interval ends
    // AT the div site (last use is the div itself), so the loop above
    // wouldn't catch it — but the JIT emitter clobbers RDX with `xor rdx,rdx`
    // before issuing `div`, which destroys the divisor if it was allocated
    // to RDX. crossesDiv is a misnomer here (the divisor doesn't cross the
    // site, it ends at it) but it's the existing knob the linear-scan reads
    // to skip RDX, so we reuse it.
    for (VReg div : divDivisorVRegs_) {
        if (!x64::isVirtualReg(div)) continue;  // physical-register operand: nothing to constrain
        auto it = virtToInterval_.find(div);
        if (it != virtToInterval_.end()) {
            intervals_[it->second].crossesDiv = true;
            CFG_DEBUG_PRINT("RegAlloc",
                "Constraint: v%d MUST NOT be RDX (divisor of IDIV/UDIV)\n", static_cast<int>(div.num()));
        }
    }
}

void RegisterAllocator::markShiftCrossings() {
    for (auto& interval : intervals_)
        interval.crossesShift = anySiteInOpenRange(shiftSites_, interval.start, interval.end);
}

// PHORM_VERIFY for the XMM pass: a value live across a call in a callee-saved register, and
// in no register an instruction inside its range writes (an #asm block's clobber or pin).
// The GPR check alone let a double sit in xmm8 across a gemm kernel that clobbers it.
void RegisterAllocator::verifyLegacyXmmAllocation(CFG& cfg) {
    if (!kVerify) return;
    for (const LiveInterval& iv : xmmIntervals_) {
        if (iv.physReg == NO_REG) continue;
        auto fail = [&](const char* why) {
            throw std::runtime_error(std::string("RegAlloc(legacy) VERIFY: XMM v") + std::to_string(iv.virtReg.num()) +
                                     " coloured " + x64::physRegName(iv.physReg) + " but " + why + " [fn=" +
                                     cfg.function->name.c_str() + "]");
        };
        if (iv.crossesCall && !x64::kCalleeSavedRegs.contains(iv.physReg))
            fail("it is live across a CALL (caller-saved is clobbered)");
        if (isClobberedInside(iv.physReg, iv))
            fail("that register is written or held inside its live range (an #asm clobber or pin, "
                 "or an incoming parameter not yet read)");
    }
}

// The GPRs an IDIV/DIV clobbers (RAX:RDX), from the shared inphorm table -- NOT a hand
// list. A value live ACROSS a div site (crossesDiv) must avoid ALL of them.
PhysRegSet divClobberedGprs() {
    static const PhysRegSet s = inphorm::implicitDefs(Op::IDIV_RR).onlyFile(RegCls::Gpr);
    return s;
}

void RegisterAllocator::verifyLegacyAllocation(CFG& cfg) {
    // PHORM_VERIFY, legacy arm: RegisterAllocator only runs on the legacy path
    // (SSA is a separate allocator), so kVerify here is inherently legacy-scoped.
    if (!kVerify) return;
    // Clobber masks from the SHARED inphorm table (never a hand op-list): the GPRs
    // each clobber-site op destroys beyond its own def. A value LIVE ACROSS such a
    // site must not be coloured one of these -- the invariant the hard
    // REQUIRED_REG(RAX) was implicitly upholding for div results (crossesDiv only
    // forbade RDX, not the RAX the div also clobbers).
    const PhysRegSet divClob   = divClobberedGprs();                                          // RAX|RDX
    const PhysRegSet shiftClob = inphorm::implicitDefs(Op::SHL_RR).onlyFile(RegCls::Gpr);     // RCX
    for (const LiveInterval& iv : intervals_) {
        if (iv.merged || iv.physReg == NO_REG) continue;
        const VReg r = iv.physReg;
        auto fail = [&](const std::string& why) {
            throw std::runtime_error(std::string("RegAlloc(legacy) VERIFY: v")
                + std::to_string(iv.virtReg.num()) + " coloured "
                + x64::physRegName(r) + " but " + why
                + " [fn=" + cfg.function->name.c_str() + "]");
        };
        if (iv.crossesCall  && !x64::kCalleeSavedRegs.contains(r))
            fail("it is live across a CALL (caller-saved is clobbered)");
        if (iv.crossesDiv   && divClob.contains(r))
            fail("it is live across an IDIV/DIV (RAX/RDX clobbered)");
        if (iv.crossesShift && shiftClob.contains(r))
            fail("it is live across a variable shift (RCX clobbered)");
        if (iv.forbiddenGpr.contains(r))
            fail("that physreg is in its per-operand forbid mask (operandConstraints)");
        if (isClobberedInside(r, iv))
            fail("that physreg is written or held inside its live range "
                 "(a param-reg marshal, an #asm pin, or an incoming parameter not yet read)");
    }
}

// Register coalescing: merge MOV_RR vrd, vrs1 pairs where rs1's interval ends
// at this MOV and rd's interval starts at this MOV. The merged interval
// claims both vregs' uses; both vregs end up resolving to the same physical
// register, and the surviving `MOV_RR phys, phys` is dropped by copy-elim.
//
// The big payoff is in IRGen's standard arith pattern: `result = lhs op rhs`
// lowers as `MOV_RR rd, lhs; OP rd, rhs`. lhs is dead after the MOV_RR, so
// rd and lhs are coalescable. Without this pass, every binary expression in
// a register-pressured loop spills lhs and reloads it under a fresh slot.
//
// Iterates the RPO instruction sequence in lock-step with buildIntervals'
// numbering, so `globalIdx` here lines up with `interval.start` / `.end`.
// Modifies virtToInterval_ to redirect rd → rs1's interval and marks the
// dead one `merged = true`; linearScan / collectHints / rewrite all check
// `merged` and skip / forward as appropriate.
void RegisterAllocator::coalesceMovRR(CFG& /*cfg*/) {
    auto& rpoBlocks = rpo_;   // shared RPO, computed once in run()
    int coalesced = 0;
    int considered = 0;

    size_t globalIdx = 0;
    for (auto* block : rpoBlocks) {
        for (auto& instr : block->irBlock->instructions) {
            size_t thisIdx = globalIdx++;

            if (instr.op != Op::MOV_RR) continue;
            if (!x64::isVirtualReg(instr.rd)  || InstrAccess::isXmmVirtual(instr.rd, func_))  continue;
            if (!x64::isVirtualReg(instr.rs1) || InstrAccess::isXmmVirtual(instr.rs1, func_)) continue;
            if (instr.rd == instr.rs1) continue;

            ++considered;

            auto rdIt  = virtToInterval_.find(instr.rd);
            auto rs1It = virtToInterval_.find(instr.rs1);
            if (rdIt == virtToInterval_.end() || rs1It == virtToInterval_.end()) continue;

            // Walk past any merge chains (defensive — single pass shouldn't
            // produce them, but a future iterative coalescer could).
            // mergedInto is a vreg (sort-stable), so resolve through
            // virtToInterval_ on each hop.
            size_t rdIdx  = rdIt->second;
            size_t rs1Idx = rs1It->second;
            while (intervals_[rdIdx].merged) {
                auto next = virtToInterval_.find(intervals_[rdIdx].mergedInto);
                if (next == virtToInterval_.end()) break;
                rdIdx = next->second;
            }
            while (intervals_[rs1Idx].merged) {
                auto next = virtToInterval_.find(intervals_[rs1Idx].mergedInto);
                if (next == virtToInterval_.end()) break;
                rs1Idx = next->second;
            }
            if (rdIdx == rs1Idx) continue;  // already same interval

            LiveInterval& rdItv  = intervals_[rdIdx];
            LiveInterval& rs1Itv = intervals_[rs1Idx];

            // Coalesce only if rs1 dies at this MOV (this is its last use)
            // and rd is born here. Either condition failing means the two
            // intervals overlap somewhere else and merging would lose info.
            if (rs1Itv.end != thisIdx || rdItv.start != thisIdx) {
                CFG_DEBUG_PRINT("RegAlloc",
                    "MOV_RR v%d <- v%d at idx %zu skipped: rd[%zu..%zu] rs1[%zu..%zu]\n",
                    static_cast<int>(instr.rd.num()), static_cast<int>(instr.rs1.num()), thisIdx,
                    rdItv.start, rdItv.end, rs1Itv.start, rs1Itv.end);
                continue;
            }

            // RDX/RCX/RAX constraint compatibility: if either side has a
            // hard REQUIRED_REG hint, give up — merging could violate it.
            auto hasRequiredReg = [](const LiveInterval& iv) {
                for (const auto& h : iv.hints) {
                    if (h.kind == HintKind::REQUIRED_REG) return true;
                }
                return false;
            };
            if (hasRequiredReg(rdItv) || hasRequiredReg(rs1Itv)) continue;

            // Don't coalesce parameter intervals — they have homespace
            // semantics that the merge would invalidate.
            if (rdItv.paramIndex >= 0 || rs1Itv.paramIndex >= 0) continue;

            // Merge: rs1's interval absorbs rd's range and constraints.
            rs1Itv.end          = std::max(rs1Itv.end, rdItv.end);
            rs1Itv.crossesCall  = rs1Itv.crossesCall  || rdItv.crossesCall;
            rs1Itv.crossesDiv   = rs1Itv.crossesDiv   || rdItv.crossesDiv;
            rs1Itv.crossesShift = rs1Itv.crossesShift || rdItv.crossesShift;
            rs1Itv.forbiddenGpr |= rdItv.forbiddenGpr;   // absorbed vreg's operand forbids
            for (const auto& h : rdItv.hints) rs1Itv.addHint(h);

            rdItv.merged     = true;
            rdItv.mergedInto = rs1Itv.virtReg;
            virtToInterval_[instr.rd] = rs1Idx;

            ++coalesced;
            CFG_DEBUG_PRINT("RegAlloc",
                "Coalesce MOV_RR v%d <- v%d at idx %zu (merged into v%d's interval)\n",
                static_cast<int>(instr.rd.num()), static_cast<int>(instr.rs1.num()), thisIdx,
                static_cast<int>(intervals_[rs1Idx].virtReg.num()));
        }
    }

    CFG_DEBUG_PRINT("RegAlloc", "Coalesced %d / %d MOV_RR pairs\n", coalesced, considered);
    if (coalesced > 0) modified_ = true;
}

// Mark XMM intervals that cross call sites (reuses callSites_ from GPR phase)
void RegisterAllocator::markXmmCallCrossings() {
    for (auto& interval : xmmIntervals_) {
        for (size_t callSite : callSites_) {
            if (interval.start < callSite && callSite < interval.end) {
                interval.crossesCall = true;
                CFG_DEBUG_PRINT("RegAlloc", "XMM v%d crosses call at %zu\n",
                               static_cast<int>(interval.virtReg.num()), callSite);
                break;
            }
        }
    }
}

// =========================================================================
// Phase 3: Identify Parameter Intervals
// =========================================================================

void RegisterAllocator::identifyParameters() {
    if (!func_) return;

    // Map parameter virtual registers to intervals
    for (size_t i = 0; i < func_->paramVirtRegs.size() && i < 4; ++i) {
        VReg paramVirtReg = func_->paramVirtRegs[i];
        if (paramVirtReg == NO_REG) continue;

        auto it = virtToInterval_.find(paramVirtReg);
        if (it != virtToInterval_.end()) {
            intervals_[it->second].paramIndex = static_cast<int>(i);
            CFG_DEBUG_PRINT("RegAlloc", "v%d is param %zu\n", static_cast<int>(paramVirtReg.num()), i);
        }
    }
}

void RegisterAllocator::homeSpilledParams(CFG& cfg) {
    if (!func_ || !cfg.function || !cfg.function->entryBlock) return;

    // A spilled interval's incoming value only exists in its arriving register
    // at entry; store it into the spill slot so later reloads see the real
    // value instead of an uninitialized slot. Returns {isSpilled, slot}.
    auto spilledSlot = [&](VReg v) -> std::pair<bool, int32_t> {
        if (v == NO_REG) return {false, 0};
        auto it = virtToInterval_.find(v);
        if (it == virtToInterval_.end()) return {false, 0};
        const LiveInterval& iv = intervals_[it->second];
        if (iv.physReg != NO_REG) return {false, 0};  // stayed in a register
        return {true, iv.spillSlot};
    };

    // The hidden return pointer (functions returning >8 bytes) occupies the
    // first param register, shifting the user params by one.
    const size_t regShift = (func_->hiddenRetPtrVReg != NO_REG) ? 1u : 0u;

    struct Home { int32_t slot; VReg reg; };
    std::vector<Home> homes;
    if (func_->hiddenRetPtrVReg != NO_REG) {
        auto [sp, slot] = spilledSlot(func_->hiddenRetPtrVReg);
        if (sp) homes.push_back({slot, physGpr(x64::PARAM_REG[0])});
    }
    for (size_t i = 0; i < func_->paramVirtRegs.size() && i < 4; ++i) {
        size_t regIdx = i + regShift;
        if (regIdx >= x64::NUM_PARAM_REGS) continue;  // overflow (stack) param
        auto [sp, slot] = spilledSlot(func_->paramVirtRegs[i]);
        if (sp) homes.push_back({slot, physGpr(x64::PARAM_REG[regIdx])});
    }
    if (homes.empty()) return;

    // Insert the home stores right after the prologue in the entry block, before
    // any body instruction can clobber the incoming param registers. RCX/RDX/
    // R8/R9 are caller-saved, so the preceding prologue (push rbp / sub rsp /
    // lea rbp / ALLOC_LOCALS / callee-saved saves) never touches them. AFTER the
    // saves, not between them and ALLOC_LOCALS: the unwind metadata places each
    // save right behind the `lea rbp`, and a home ahead of them shifted them all.
    auto& instrs = cfg.function->entryBlock->instructions;
    const size_t insertAt = cfgAfterPrologueSaves(*cfg.function->entryBlock);
    std::vector<Instruction> stores;
    for (const Home& h : homes) {
        stores.push_back(Instr::mov_mr(physGpr(x64::RBP), h.slot, h.reg));   // [RBP + slot] = reg
        CFG_DEBUG_PRINT("RegAlloc", "  home spilled param %s -> [RBP%+d]\n",
                        x64::physRegName(h.reg), h.slot);
    }
    instrs.insert(instrs.begin() + insertAt, stores.begin(), stores.end());
    modified_ = true;
}

// =========================================================================
// Phase 4: Collect Allocation Hints (for Copy Coalescing)
// =========================================================================

// The register-class preference behind a COPY's specific-register hint: a value live across a
// call wants a callee-saved register; any other a caller-saved one, a scratch register next.
static void addClassHints(LiveInterval& interval) {
    if (interval.crossesCall) {
        interval.addHint(AllocationHint::calleeSaved(3));
    } else {
        interval.addHint(AllocationHint::callerSaved(5));
        interval.addHint(AllocationHint::callerScratch(4));
    }
}

void RegisterAllocator::collectHints(CFG& cfg) {
    CFG_DEBUG_PRINT("RegAlloc", "Collecting allocation hints\n");

    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;

        for (const Instruction& instr : block->irBlock->instructions) {
            // x86 variable shifts take their count from CL (low byte of RCX).
            // Prefer RCX for the shift-count VReg (rs2 in 3-address shape)
            // so the JIT emitter can elide the materialise-into-CL move in
            // the common case.
            // This is a soft preference, NOT a hard constraint: if RCX is
            // already taken (e.g. by another shift's count VReg whose
            // interval overlaps), the count goes elsewhere and the emitter
            // emits `mov rcx, <rs1>` immediately before the shift. Not
            // REQUIRED_REG: its eviction could move the previous shift's
            // count out of RCX without telling the emitter, whose
            // `shl rd, cl` would then read the new occupant's value.
            if (isClCountShift(instr.op)) {
                // 3-address shape: count is in rs2.
                if (x64::isVirtualReg(instr.rs2)) {
                    auto it = virtToInterval_.find(instr.rs2);
                    if (it != virtToInterval_.end()) {
                        intervals_[it->second].addHint(
                            AllocationHint::specificReg(physGpr(x64::RCX), /*priority=*/10));
                        CFG_DEBUG_PRINT("RegAlloc", "Hint: v%d -> RCX (shift count, soft)\n",
                                       static_cast<int>(instr.rs2.num()));
                    }
                }
            }

            // x86 IDIV/DIV: divides RDX:RAX by rs2 (the divisor). Quotient -> RAX, remainder -> RDX.
            // Constraints: rd MUST be RAX (dividend input + quotient output).
            // rs1 MUST NOT be RDX (clobbered by CQO/XOR before the division).
            // A high multiply's result is RDX, so that is its rd's preference.
            if (isRaxRdxPairOp(instr.op)) {
                if (x64::isVirtualReg(instr.rd)) {
                    auto it = virtToInterval_.find(instr.rd);
                    if (it != virtToInterval_.end()) {
                        // A/B: hard REQUIRED_REG (with eviction) vs a soft strong
                        // preference. The DIVMOD self-emit moves RAX/RDX->rd when rd is
                        // elsewhere (jit_emitter_self.cpp), so this is a preference, not a
                        // hard requirement -- soft avoids the O(intervals) eviction scan.
                        const bool mulh = instr.op == Op::SMULH_RR || instr.op == Op::UMULH_RR;
                        const VReg want = physGpr(mulh ? x64::RDX : x64::RAX);
                        intervals_[it->second].addHint(kLegacyReqRegEvict
                            ? AllocationHint::requiredReg(want)
                            : AllocationHint::specificReg(want, /*priority=*/90));
                        CFG_DEBUG_PRINT("RegAlloc", "Constraint: v%d -> %s (%s result, %s)\n",
                                       static_cast<int>(instr.rd.num()), mulh ? "RDX" : "RAX", mulh ? "mulh" : "div/mod",
                                       kLegacyReqRegEvict ? "required" : "soft");
                    }
                }
            }

            // CALL_INDIRECT: rs1 (function pointer) must not share a register
            // with callArgs (physical param regs RCX/RDX/R8/R9 from CC lowering).
            // Require RAX — it's caller-saved, not a param reg, and the eviction
            // overlap check above prevents cascade corruption.
            //
            // EXCEPT when the funcPtr interval crosses another CALL: that CALL
            // clobbers RAX, so the indirect dispatch would jump to whatever the
            // callee left in RAX (an actor-runtime helper return value, etc.),
            // crashing in the dispatch-table lookup. In that case let the
            // standard linear-scan path pick a callee-saved register instead.
            // (Drop elaboration can insert __actor_set_suspend / etc. between
            // the closure-funcPtr load and the closure call.)
            if (instr.op == OpRegistry::CALL_INDIRECT && x64::isVirtualReg(instr.rs1)) {
                auto it = virtToInterval_.find(instr.rs1);
                if (it != virtToInterval_.end() &&
                    !intervals_[it->second].crossesCall) {
                    // A/B: soft vs hard. lower_call_indirect indexes the dispatch
                    // table by rs1's allocated reg (`mov r10,[r11+rs1*8]`), not a
                    // hardcoded RAX, and the colourer already keeps rs1 out of the
                    // live param regs (physDefPoints_ / isClobberedInside) -- so RAX
                    // is a preference (avoid param-reg conflict), not a requirement.
                    // Soft drops the O(intervals) eviction scan.
                    intervals_[it->second].addHint(kLegacyReqRegEvict
                        ? AllocationHint::requiredReg(physGpr(x64::RAX))
                        : AllocationHint::specificReg(physGpr(x64::RAX), /*priority=*/90));
                    CFG_DEBUG_PRINT("RegAlloc", "Constraint: v%d -> RAX (CALL_INDIRECT func ptr, %s)\n",
                                   static_cast<int>(instr.rs1.num()), kLegacyReqRegEvict ? "required" : "soft");
                }
            }

            if (instr.op != Op::COPY) continue;

            VReg rd = instr.rd;
            VReg rs1 = instr.rs1;

            // Classify the COPY and add hints. A GPR interval can only take a GPR, so only a
            // physical GPR on the other side is a hint.
            bool rdIsPhys = x64::isPhysicalReg(rd);
            bool rs1IsPhys = x64::isPhysicalReg(rs1);

            if (rs1IsPhys && !rdIsPhys) {
                // virt = COPY phys (e.g., v0 = COPY RCX for param)
                // Hint: allocate virt to phys for coalescing
                auto it = virtToInterval_.find(rd);
                if (it != virtToInterval_.end()) {
                    LiveInterval& interval = intervals_[it->second];

                    // Primary hint: use the specific physical register
                    // rs1 is known to be physical here (rs1IsPhys checked above)
                    interval.addHint(AllocationHint::specificReg(rs1, 10));

                    // Secondary hints based on register class
                    if (isParamGpr(rs1)) {
                        // Parameter register - add homespace fallback if it's a param
                        if (interval.paramIndex >= 0 && interval.paramIndex < 4) {
                            interval.addHint(AllocationHint::homespaceSlot(
                                static_cast<int8_t>(interval.paramIndex), 1));
                        }
                    }

                    addClassHints(interval);

                    CFG_DEBUG_PRINT("RegAlloc", "Hint: v%d prefers %s (COPY dest)\n",
                                   static_cast<int>(rd.num()), x64::physRegName(rs1));
                }
            } else if (rdIsPhys && !rs1IsPhys) {
                // phys = COPY virt (e.g., RAX = COPY v1 for return)
                // Hint: allocate virt to phys for coalescing
                auto it = virtToInterval_.find(rs1);
                if (it != virtToInterval_.end()) {
                    LiveInterval& interval = intervals_[it->second];

                    // Primary hint: use the specific physical register
                    // rd is known to be physical here (rdIsPhys checked above)
                    interval.addHint(AllocationHint::specificReg(rd, 10));

                    addClassHints(interval);

                    CFG_DEBUG_PRINT("RegAlloc", "Hint: v%d prefers %s (COPY source)\n",
                                   static_cast<int>(rs1.num()), x64::physRegName(rd));
                }
            }
        }
    }
}

// =========================================================================
// Phase 5: Linear Scan Allocation
// =========================================================================

void RegisterAllocator::linearScan() {
    CFG_DEBUG_PRINT("RegAlloc", "Starting linear scan\n");

    const PhysRegSet divClob = divClobberedGprs();

    // Sort intervals by start point
    std::sort(intervals_.begin(), intervals_.end(),
        [](const LiveInterval& a, const LiveInterval& b) {
            return a.start < b.start;
        });

    // Rebuild virtToInterval_ after sorting
    virtToInterval_.clear();
    for (size_t i = 0; i < intervals_.size(); ++i) {
        virtToInterval_[intervals_[i].virtReg] = i;
    }

    // Re-apply coalesce redirects: a merged interval's virtual register must
    // resolve to the surviving interval's index. The sort+rebuild above
    // mapped each merged vreg to its own (now-skipped) interval index; walk
    // the merged set and forward to the survivor's vreg lookup.
    for (size_t i = 0; i < intervals_.size(); ++i) {
        if (!intervals_[i].merged) continue;
        auto it = virtToInterval_.find(intervals_[i].mergedInto);
        if (it != virtToInterval_.end()) {
            virtToInterval_[intervals_[i].virtReg] = it->second;
        }
    }

    // Active intervals (currently in registers)
    std::vector<size_t> active;

    for (size_t i = 0; i < intervals_.size(); ++i) {
        LiveInterval& interval = intervals_[i];

        // Coalesced-away intervals don't need a register — virtToInterval_
        // forwards their vreg to the surviving interval, which is allocated
        // separately.
        if (interval.merged) continue;

        // Expire old intervals
        expireOldIntervals(active, interval.start);

        // Try to allocate using hints first (for copy coalescing)
        VReg reg = tryAllocWithHints(interval);
        const bool fromHint = (reg != NO_REG);

        if (reg == NO_REG) {
            // No hint worked, fall back to standard allocation
            if (interval.crossesCall) {
                // Must use callee-saved register or spill
                reg = tryAllocCalleeSaved();
            } else {
                // Can use any register
                reg = tryAllocAny();
            }
        }
        // WHERE the first candidate came from. A hint is the interesting case: it is the
        // one source that bypasses the ordinary pool, so an inadmissible colour arriving
        // by hint reads identically to one picked freely unless this says so.
        CFG_DEBUG_REG("RegAlloc", "v%d [%zu,%zu) call=%d div=%d shift=%d forbid=0x%04x:"
                      " candidate %s from %s\n",
                      static_cast<int>(interval.virtReg.num()), interval.start, interval.end,
                      (int)interval.crossesCall, (int)interval.crossesDiv,
                      (int)interval.crossesShift, interval.forbiddenGpr.fileMask(RegCls::Gpr),
                      reg != NO_REG ? x64::physRegName(reg) : "none (spill)",
                      fromHint ? "hint" :
                          (interval.crossesCall ? "callee-saved pool" : "any pool"));

        // ONE combined admissibility test, not four sequential ones. A rule that
        // blocks-and-retries in its own scope and then releases its blocks lets a later
        // rule's retry hand back exactly the register it rejected (the div filter
        // rejects RDX, then another rule's retry gets RDX back for a value live across
        // the divide). Every block is held until a register satisfies ALL the rules.
        //
        // The rules:
        //  * IDIV/DIV clobbers RAX:RDX (divClob, from inphorm::implicitDefs), so a value
        //    live ACROSS a div site cannot be in EITHER.
        //  * SHL/SHR/SAR _RR clobbers RCX via the emitter's materialise-into-CL move.
        //  * Per-operand table forbids (a variable-count shift's rd/rs1 must not be RCX).
        //  * A register some instruction strictly inside the interval overwrites -- the
        //    arg-marshaling `COPY RCX<-v` cc_lowering inserts at a call site while this
        //    value is one of the OTHER args.
        // `refusal` returns WHY a register is inadmissible, or nullptr if it is fine, so
        // the trace can name the rule instead of leaving a reader to infer it. Every
        // candidate considered is logged with its refusal, so the whole sequence is
        // auditable rather than only the winner.
        auto refusal = [&](VReg r) -> const char* {
            if (r == NO_REG) return nullptr;              // spill: nothing to check
            if (interval.crossesDiv   && divClob.contains(r))
                return "live across IDIV/DIV (RAX/RDX clobbered)";
            if (interval.crossesShift && r == physGpr(x64::RCX))
                return "live across a variable shift (RCX clobbered)";
            if (interval.forbiddenGpr.contains(r))
                return "in the per-operand forbid mask";
            if (isClobberedInside(r, interval))
                return "overwritten by an instruction inside the interval";
            return nullptr;
        };
        if (reg != NO_REG && refusal(reg) != nullptr) {
            PhysRegSet tmpBlocked;
            while (reg != NO_REG) {
                const char* why = refusal(reg);
                if (!why) break;
                CFG_DEBUG_REG("RegAlloc", "  v%d: refuse %s -- %s\n",
                              static_cast<int>(interval.virtReg.num()), x64::physRegName(reg), why);
                allocated_.add(reg);
                tmpBlocked.add(reg);
                reg = interval.crossesCall ? tryAllocCalleeSaved() : tryAllocAny();
                CFG_DEBUG_REG("RegAlloc", "  v%d: retry -> %s (%s)\n",
                              static_cast<int>(interval.virtReg.num()),
                              reg != NO_REG ? x64::physRegName(reg) : "none (spill)",
                              interval.crossesCall ? "callee-saved only" : "any");
            }
            allocated_ -= tmpBlocked;
        }

        if (reg == NO_REG) {
            spillInterval(interval);
            continue;
        }

        // Allocation succeeded
        interval.physReg = reg;
        allocated_.add(reg);
        active.push_back(i);

        // Track callee-saved registers for prologue/epilogue emission
        noteIfCalleeSaved(reg);

        // The CONSTRAINTS alongside the choice. A bare `v99 -> RDX` cannot be
        // checked against the rules that were supposed to forbid it, so a colour
        // that violates one is indistinguishable from a legal one until
        // verifyLegacyAllocation throws much later and names no reason.
        CFG_DEBUG_REG("RegAlloc", "v%d -> %s  [%zu,%zu) call=%d div=%d shift=%d forbid=0x%04x\n",
                     static_cast<int>(interval.virtReg.num()), x64::physRegName(reg),
                     interval.start, interval.end,
                     (int)interval.crossesCall, (int)interval.crossesDiv,
                     (int)interval.crossesShift, interval.forbiddenGpr.fileMask(RegCls::Gpr));
    }
}

void RegisterAllocator::expireOldIntervals(std::vector<size_t>& active, size_t currentStart) {
    active.erase(
        std::remove_if(active.begin(), active.end(),
            [&](size_t idx) {
                if (intervals_[idx].end < currentStart) {
                    // Free the register
                    const VReg reg = intervals_[idx].physReg;
                    if (reg != NO_REG) allocated_.remove(reg);
                    return true;
                }
                return false;
            }),
        active.end());
}

const LiveInterval* RegisterAllocator::gprIntervalOf(VReg r) {
    if (!x64::isVirtualReg(r) || InstrAccess::isXmmVirtual(r, func_)) return nullptr;
    auto it = virtToInterval_.find(r);
    return it == virtToInterval_.end() ? nullptr : &intervals_[it->second];
}

bool RegisterAllocator::isClobberedInside(VReg reg, const LiveInterval& itv) const {
    // Strictly inside (start, end): a clobber at itv.start is itv's own def (or a
    // co-located def of a different reg -- harmless); a clobber at itv.end is at
    // itv's last-use instruction, which reads itv before any write; anything in
    // between overwrites itv's value. physDefPoints_[reg.num()] is ascending, so
    // binary-search it. An interval starting before an incoming value's last read
    // would overwrite that value at its own def.
    return itv.start < incomingHeldUntil_.at(reg.num()) ||
           anySiteInOpenRange(physDefPoints_.at(reg.num()), itv.start, itv.end);
}

void RegisterAllocator::markIncomingHolds() {
    incomingHeldUntil_.fill(0);
    if (rpo_.empty()) return;
    // The entry block is first in RPO, so its local index is the global one.
    PhysRegSet written;
    VRegList uses;
    size_t idx = 0;
    for (const Instruction& in : rpo_.front()->irBlock->instructions) {
        if (InstrAccess::isFullClobberCall(in.op)) break;   // nothing arriving survives a call
        uses.clear();
        InstrAccess::getAllUses(in, uses);
        for (VReg u : uses)
            if ((x64::isPhysicalReg(u) || x64::isPhysicalXmm(u)) && !written.holds(u))
                incomingHeldUntil_[u.num()] = idx;
        for (VReg d : {InstrAccess::getGprDef(in), InstrAccess::getXmmDef(in)})
            if (x64::isPhysicalReg(d) || x64::isPhysicalXmm(d)) written.add(d);
        ++idx;
    }
}

void RegisterAllocator::noteIfCalleeSaved(VReg reg) {
    if (x64::kCalleeSavedRegs.contains(reg)) usedCalleeSaved_.add(reg);
}

VReg RegisterAllocator::tryAllocCalleeSaved() {
    // ABI callee-saved GPRs, minus RBP (reserved as the frame pointer). Read from
    // the x64:: table so this is correct per platform: Win64 keeps RSI/RDI callee-
    // saved, but System V does NOT (they are arg / caller-saved there). Hardcoding
    // the Win64 set would let the allocator treat RSI/RDI as preserved across a
    // call and silently miscompile on Linux.
    for (size_t i = 0; i < x64::NUM_CALLEE_SAVED; ++i) {
        if (x64::CALLEE_SAVED[i] == x64::FP_REG) continue;   // RBP: frame pointer, not allocatable
        const VReg reg = physGpr(x64::CALLEE_SAVED[i]);
        if (!allocated_.contains(reg)) return reg;
    }
    return NO_REG;
}

VReg RegisterAllocator::tryAllocCallerSaved() {
    // Caller-saved registers (Windows x64): RAX, RCX, RDX, R8-R11
    // NOTE: R10 and R11 are RESERVED for spill/reload scratch operations
    // Avoid RAX (return value) and parameter registers during calls
    static const VReg callerSaved[] = {
        physGpr(x64::R8), physGpr(x64::R9),     // Non-param caller-saved first
        physGpr(x64::RCX), physGpr(x64::RDX),   // Parameter registers (likely available between calls)
        physGpr(x64::RAX),                      // Use if needed (will be copied for return)
    };

    for (VReg reg : callerSaved) {
        if (!allocated_.contains(reg)) return reg;
    }
    return NO_REG;
}

VReg RegisterAllocator::tryAllocCallerScratch() {
    // R10 and R11 are RESERVED for spill/reload operations - do not allocate
    // Kept for hint processing; it never yields a register.
    return NO_REG;
}

VReg RegisterAllocator::tryAllocAny() {
    // Try caller-saved first (no save/restore overhead)
    const VReg reg = tryAllocCallerSaved();
    if (reg != NO_REG) return reg;

    // Fall back to callee-saved
    return tryAllocCalleeSaved();
}

// Try to allocate using hints (for copy coalescing)
VReg RegisterAllocator::tryAllocWithHints(LiveInterval& interval) {
    // A div-crossing value can't accept a hint for any reg the div clobbers.
    const PhysRegSet divClob = divClobberedGprs();
    const VReg rdx = physGpr(x64::RDX);
    for (const AllocationHint& hint : interval.hints) {
        VReg reg = NO_REG;

        switch (hint.kind) {
            case HintKind::REQUIRED_REG:
                // Hard constraint -- must use this register.
                // If occupied, evict the current occupant to a different register or spill.
                if (x64::isPhysicalReg(hint.reg)) {
                    if (!allocated_.contains(hint.reg)) {
                        reg = hint.reg;
                    } else {
                        // Find and evict the occupant.
                        // Keep hint.reg marked allocated so the evictee's tryAllocAny()
                        // won't pick it back (ownership transfers to current interval).
                        for (size_t j = 0; j < intervals_.size(); ++j) {
                            if (intervals_[j].physReg == hint.reg && intervals_[j].end >= interval.start) {
                                intervals_[j].physReg = NO_REG;
                                // Block RDX for evictee if it crosses a div site
                                bool blockRdx = intervals_[j].crossesDiv && !allocated_.contains(rdx);
                                if (blockRdx) allocated_.add(rdx);
                                VReg newReg = intervals_[j].crossesCall ? tryAllocCalleeSaved() : tryAllocAny();
                                if (blockRdx) allocated_.remove(rdx);
                                // Double-check: if evictee got RDX despite crossesDiv, retry
                                if (newReg == rdx && intervals_[j].crossesDiv) {
                                    allocated_.add(rdx);
                                    newReg = intervals_[j].crossesCall ? tryAllocCalleeSaved() : tryAllocAny();
                                    allocated_.remove(rdx);
                                }
                                // Verify candidate doesn't conflict with another interval
                                // that overlaps the evictee's range. allocated_ only
                                // reflects the current scan position, not the full range.
                                if (newReg != NO_REG) {
                                    bool conflicts = false;
                                    for (size_t k = 0; k < intervals_.size(); ++k) {
                                        if (k == j) continue;
                                        if (intervals_[k].physReg == newReg &&
                                            intervals_[k].start < intervals_[j].end &&
                                            intervals_[k].end > intervals_[j].start) {
                                            conflicts = true;
                                            break;
                                        }
                                    }
                                    if (conflicts) newReg = NO_REG;  // Fall through to spill
                                }
                                if (newReg != NO_REG) {
                                    intervals_[j].physReg = newReg;
                                    allocated_.add(newReg);
                                    noteIfCalleeSaved(newReg);
                                    CFG_DEBUG_PRINT("RegAlloc", "Evicted v%d from %s -> %s (required by v%d)\n",
                                                   static_cast<int>(intervals_[j].virtReg.num()), x64::physRegName(hint.reg),
                                                   x64::physRegName(newReg), static_cast<int>(interval.virtReg.num()));
                                } else {
                                    // Must spill the occupant -- free the register it held
                                    allocated_.remove(hint.reg);
                                    spillInterval(intervals_[j]);
                                    CFG_DEBUG_PRINT("RegAlloc", "Evicted+spilled v%d from %s (required by v%d)\n",
                                                   static_cast<int>(intervals_[j].virtReg.num()), x64::physRegName(hint.reg),
                                                   static_cast<int>(interval.virtReg.num()));
                                }
                                reg = hint.reg;
                                break;
                            }
                        }
                    }
                }
                break;

            case HintKind::SPECIFIC_REG:
                // Try the specific register if available
                if (x64::isPhysicalReg(hint.reg) && !allocated_.contains(hint.reg)) {
                    // R10 and R11 are reserved for spill/reload scratch
                    if (hint.reg == physGpr(x64::R10) || hint.reg == physGpr(x64::R11)) {
                        continue;  // Skip this hint
                    }
                    // RDX is clobbered by IDIV/DIV -- skip for div-crossing intervals
                    if (interval.crossesDiv && divClob.contains(hint.reg)) {
                        continue;  // Skip this hint (div clobbers RAX:RDX)
                    }
                    // RCX is clobbered by the shift-count materialise-into-CL
                    // move emitted at every SHL/SHR/SAR _RR site whose rs1
                    // wasn't already RCX -- skip RCX hints for shift-crossers.
                    if (hint.reg == physGpr(x64::RCX) && interval.crossesShift) {
                        continue;  // Skip this hint
                    }
                    // Hard per-operand forbid (table-driven): never accept a
                    // hinted reg this interval is forbidden from (e.g. a
                    // variable-count shift's rd/rs1 must not be RCX).
                    if (interval.forbiddenGpr.contains(hint.reg)) {
                        continue;  // Skip this hint
                    }
                    // For intervals crossing calls, only accept callee-saved
                    if (interval.crossesCall && !x64::kCalleeSavedRegs.contains(hint.reg)) {
                        continue;  // Skip this hint
                    }
                    reg = hint.reg;
                }
                break;

            case HintKind::CALLER_SAVED:
                if (!interval.crossesCall) {
                    reg = tryAllocCallerSaved();
                }
                break;

            case HintKind::CALLEE_SAVED:
                reg = tryAllocCalleeSaved();
                break;

            case HintKind::CALLER_SCRATCH:
                if (!interval.crossesCall) {
                    reg = tryAllocCallerScratch();
                }
                break;

            case HintKind::HOMESPACE_SLOT:
                // Homespace is for spilling, not register allocation
                // This hint is used later if we need to spill
                continue;
        }

        if (reg != NO_REG) {
            CFG_DEBUG_PRINT("RegAlloc", "Hint succeeded: v%d -> %s\n",
                           static_cast<int>(interval.virtReg.num()), x64::physRegName(reg));
            return reg;
        }
    }

    return NO_REG;  // No hint worked
}

void RegisterAllocator::spillInterval(LiveInterval& interval) {
    CFG_DEBUG_PRINT("RegAlloc", "Spilling v%d\n", static_cast<int>(interval.virtReg.num()));

    // Try homespace first for parameters: the caller's shadow space, one slot per
    // register param (Win64's four). System V has none, and `[RBP+16]` there is the
    // caller's frame: a spilled parameter homed into it overwrote the caller's locals.
    constexpr int kHomeSlots = static_cast<int>(x64::SHADOW_SPACE_SIZE) / HOMESPACE_SLOT_SIZE;
    if (interval.paramIndex >= 0 && interval.paramIndex < kHomeSlots) {
        if (!homespaceUsed_[interval.paramIndex]) {
            // Use homespace slot for this parameter
            homespaceUsed_[interval.paramIndex] = true;
            interval.spillToHomespace = true;
            interval.spillSlot = HOMESPACE_BASE + interval.paramIndex * HOMESPACE_SLOT_SIZE;

            CFG_DEBUG_SPILL("RegAlloc", interval.virtReg, interval.spillSlot, true);
            modified_ = true;
            return;
        }
    }

    interval.spillSlot = takeSpillSlot(interval);
    interval.spillToHomespace = false;

    CFG_DEBUG_SPILL("RegAlloc", interval.virtReg, interval.spillSlot, false);
    modified_ = true;
}

void RegisterAllocator::spillXmmInterval(LiveInterval& interval) {
    CFG_DEBUG_PRINT("RegAlloc", "Spilling XMM v%d\n", static_cast<int>(interval.virtReg.num()));

    interval.spillSlot = takeSpillSlot(interval);   // 8 bytes: enough for a double
    interval.spillToHomespace = false;

    CFG_DEBUG_PRINT("RegAlloc", "XMM spill v%d -> [RBP%+d]\n",
                   static_cast<int>(interval.virtReg.num()), interval.spillSlot);
    modified_ = true;
}

// A frame slot (negative offset from FP) for a spilled interval: one whose earlier
// occupants all ended before this interval starts (the scan's own expiry rule, under which
// a register is reused), else a new one. GPR and XMM intervals share the pool.
int32_t RegisterAllocator::takeSpillSlot(const LiveInterval& interval) {
    for (SpillSlot& s : spillSlots_) {
        if (s.lastEnd < interval.start) {
            s.lastEnd = interval.end;
            return s.offset;
        }
    }
    nextSpillSlot_ += 8;
    if (func_) func_->realSpillBytes += 8;
    spillSlots_.push_back({-nextSpillSlot_, interval.end});
    return -nextSpillSlot_;
}

// =========================================================================
// Phase 9.5: Scan for physical callee-saved XMM registers in IR
// =========================================================================
//
// Module-compiled functions may already have physical XMM registers assigned.
// We scan all instructions for callee-saved XMM regs that are used as
// operands, and add them to usedCalleeSaved_ for save/restore.
//
// An #asm block's clobbers are no operand, so they are folded in from its
// payload, for BOTH classes -- the colourer is the only other source of
// usedCalleeSaved_, and it never sees a register the block names. Same rule
// as the SSA path's callee-saved promotion of asm-named registers.

void RegisterAllocator::scanPhysicalCalleeSaved(CFG& cfg) {
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        for (const auto& instr : block->irBlock->instructions) {
            // Inputs too: the marshal COPY ahead of the block writes them. RBP is the frame
            // pointer, saved by the frame itself.
            const AsmBlockPayload* pl = func_ ? func_->asmPayloadOf(instr) : nullptr;
            if (pl) {
                PhysRegSet saved = pl->pinned() & x64::kCalleeSavedRegs;
                saved.remove(physGpr(x64::RBP));
                usedCalleeSaved_ |= saved;
            }
            // Skip prologue/epilogue instructions (PUSH_R, POP_R, ALLOC_LOCALS, etc.)
            if (instr.op == Op::PUSH_R || instr.op == Op::POP_R ||
                instr.op == OpRegistry::ALLOC_LOCALS || instr.op == Op::X86_RET ||
                instr.op == Op::MOV_RR) continue;

            // Physical callee-saved XMM regs sit in this instruction's XMM
            // operand positions -- identified via the shared classifier
            // (getXmmDef + getXmmUses), not a stale per-op list. isPhysicalXmm
            // keeps the physical ones, noteIfCalleeSaved the callee-saved among them.
            {
                VReg xd = InstrAccess::getXmmDef(instr);
                if (x64::isPhysicalXmm(xd)) noteIfCalleeSaved(xd);
                VRegList xu;
                InstrAccess::getXmmUses(instr, xu);
                for (VReg u : xu)
                    if (x64::isPhysicalXmm(u)) noteIfCalleeSaved(u);
            }
        }
    }

    CFG_DEBUG_PRINT("RegAlloc", "Callee-saved in use: %d XMM\n",
                    usedCalleeSaved_.onlyFile(RegCls::Vec).count());
}

// =========================================================================
// Phase 10: Emit Callee-Saved Prologue/Epilogue
// =========================================================================
//
// For each callee-saved register that was allocated, emit:
// - PUSH_R at the start of the entry block (after ALLOC_LOCALS)
// - POP_R before each X86_RET (in reverse order)

void RegisterAllocator::emitCalleeSavedPrologueEpilogue(CFG& cfg) {
    CFG_DEBUG_PRINT("RegAlloc", "Emitting callee-saved prologue/epilogue for %d GPR, %d XMM registers\n",
                   usedCalleeSaved_.onlyFile(RegCls::Gpr).count(), usedCalleeSaved_.onlyFile(RegCls::Vec).count());

    // --- GPR callee-saved ---
    // Sort callee-saved registers for consistent ordering
    // Push order: RBX, RSI, RDI, R12, R13, R14, R15 (excluding RBP - handled separately)
    static const VReg calleeSavedOrder[] = {
        physGpr(x64::RBX), physGpr(x64::RSI), physGpr(x64::RDI), physGpr(x64::R12),
        physGpr(x64::R13), physGpr(x64::R14), physGpr(x64::R15)
    };

    // Allocate RBP-relative slots for GPR callee-saves. Mirrors the XMM
    // path below — both share `nextSpillSlot_`. Saving via MOV-to-slot
    // (not PUSH_R) is what Windows x64 SEH requires for clean unwind
    // through a JIT frame: SAVE_NONVOL unwind codes read regs back from
    // RBP-relative slots, independent of any body-level RSP movement.
    struct SaveInfo { VReg reg; int32_t offset; };
    std::vector<SaveInfo> regsToSave;
    for (VReg reg : calleeSavedOrder) {
        if (usedCalleeSaved_.contains(reg)) {
            nextSpillSlot_ += 8;
            int32_t offset = -nextSpillSlot_;
            regsToSave.push_back({reg, offset});
            CFG_DEBUG_PRINT("RegAlloc", "  GPR callee-saved: %s -> [RBP%+d]\n",
                            x64::physRegName(reg), offset);
        }
    }

    // --- XMM callee-saved ---
    // 16-byte slots at 16-aligned RBP offsets, from the same pool: a save is a
    // MOVAPS of all 128 bits (Win64 obliges the callee to preserve them), and
    // UWOP_SAVE_XMM128 can only describe a 16-aligned slot. RBP is 16-aligned
    // here -- this frame pushes nothing between `push rbp` and the 16-rounded
    // `sub rsp` -- so a slot at a multiple of 16 below it is too.
    std::vector<SaveInfo> xmmToSave;
    for (size_t k = 0; k < x64::NUM_XMM_CALLEE_SAVED; ++k) {
        const VReg reg = physVec(x64::XMM_CALLEE_SAVED[k]);
        if (!usedCalleeSaved_.contains(reg)) continue;
        if (xmmToSave.empty()) nextSpillSlot_ = (nextSpillSlot_ + 15) & ~int32_t(15);
        nextSpillSlot_ += 16;
        int32_t offset = -nextSpillSlot_;
        xmmToSave.push_back({reg, offset});
        CFG_DEBUG_PRINT("RegAlloc", "  XMM callee-saved: %s -> [RBP%+d]\n", x64::physRegName(reg), offset);
    }

    // Publish slot map onto Function so JIT unwind metadata generation
    // can emit UWOP_SAVE_NONVOL codes for these regs.
    //
    // NOTE: this is the SOLE writer of gprSaveSlots (the SSA
    // path PUSHes GPR callee-saves and uses frameBuilder.gprCsr
    // instead — see ir_core.h). The field exists for the legacy
    // linear-scan (-O0 / PHORM_SSA_REGALLOC=0) path only.
    // Both record hardware indices, which the unwind metadata encodes.
    cfg.function->gprSaveSlots.clear();
    for (auto& info : regsToSave)
        cfg.function->gprSaveSlots.emplace_back(static_cast<int8_t>(hwIndex(info.reg)), info.offset);
    // The XMM saves go where the unwind metadata reads them, as the SSA path's do.
    cfg.function->frameBuilder.xmmCsr.clear();
    for (auto& info : xmmToSave)
        cfg.function->frameBuilder.pushXmmCsr(static_cast<int8_t>(hwIndex(info.reg)), info.offset);

    if (regsToSave.empty() && xmmToSave.empty()) return;

    // Emit prologue: MOV-to-slot for GPR + MOVSD_MR for XMM (after ALLOC_LOCALS)
    BasicBlock* entryBlock = cfg.function->entryBlock;
    if (entryBlock) {
        auto& instrs = entryBlock->instructions;

        const size_t insertPos = cfgAfterAllocLocals(*entryBlock);

        InstrVec saveInstrs;

        // GPR save: MOV_MR [RBP+offset], reg  (8-byte store).
        // Tag with FLAG_PROLOGUE_SAVE so CCLowering's "skip past
        // prologue saves" loop (which tests the flag) inserts the param
        // COPY/load *after* every legitimate save. Matches the SSA path's
        // emitCalleeSavedSaveRestore tagging.
        for (auto& info : regsToSave) {
            Instruction save = Instr::mov_mr(physGpr(x64::RBP), info.offset, info.reg);   // GPR source
            save.setFlag(FLAG_PROLOGUE_SAVE);
            saveInstrs.push_back(save);
            CFG_DEBUG_PRINT("RegAlloc", "  Prologue: MOV [RBP%+d], %s\n",
                            info.offset, x64::physRegName(info.reg));
        }

        // XMM save: MOVAPS [RBP+offset], xmmN, built by Instr::movaps_mr.
        for (auto& info : xmmToSave) {
            Instruction save = Instr::movaps_mr(physGpr(x64::RBP), info.offset, info.reg);
            save.setFlag(FLAG_PROLOGUE_SAVE);
            saveInstrs.push_back(save);
            CFG_DEBUG_PRINT("RegAlloc", "  Prologue: MOVAPS [RBP%+d], %s\n", info.offset, x64::physRegName(info.reg));
        }

        instrs.insert(instrs.begin() + insertPos, saveInstrs.begin(), saveInstrs.end());
        modified_ = true;
    }

    // Emit epilogue: restore XMM + GPR before MOV RSP, RBP
    // Pattern: MOV_RR with rd=RSP, rs1=RBP
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        auto& instrs = block->irBlock->instructions;

        for (size_t i = 0; i < instrs.size(); ++i) {
            auto& instr = instrs[i];
            if (instr.op == Op::MOV_RR &&
                instr.rd == physGpr(x64::RSP) &&
                instr.rs1 == physGpr(x64::RBP)) {
                InstrVec restoreInstrs;

                // XMM restore first (reverse order): MOVAPS xmmN, [RBP+offset]
                for (auto it = xmmToSave.rbegin(); it != xmmToSave.rend(); ++it) {
                    restoreInstrs.push_back(Instr::xmm_csr_move(Instr::movaps_rm(it->reg, physGpr(x64::RBP), it->offset),
                                                                cfg.function->holdsWideVectors()));
                    CFG_DEBUG_PRINT("RegAlloc", "  Epilogue: MOVAPS %s, [RBP%+d]\n", x64::physRegName(it->reg), it->offset);
                }

                // GPR restore (reverse order): MOV_RM reg, [RBP+offset]
                for (auto it = regsToSave.rbegin(); it != regsToSave.rend(); ++it) {
                    restoreInstrs.push_back(Instr::mov_rm(it->reg, physGpr(x64::RBP), it->offset));   // GPR destination
                    CFG_DEBUG_PRINT("RegAlloc", "  Epilogue: MOV %s, [RBP%+d]\n",
                                    x64::physRegName(it->reg), it->offset);
                }

                instrs.insert(instrs.begin() + i, restoreInstrs.begin(), restoreInstrs.end());
                i += restoreInstrs.size();  // Skip past inserted instructions
                modified_ = true;
            }
        }
    }
}

// =========================================================================
// Phase 5: Rewrite Instructions and Insert Spill Code
// =========================================================================

void RegisterAllocator::rewriteInstructions(CFG& cfg) {
    CFG_DEBUG_PRINT("RegAlloc", "Rewriting instructions\n");

    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        rewriteBlock(block.get());
    }
}

void RegisterAllocator::rewriteBlock(CFGBlock* block) {
    auto& instrs = block->irBlock->instructions;
    InstrVec newInstrs;
    newInstrs.reserve(instrs.size() * 2);  // May grow with spill code

    for (size_t i = 0; i < instrs.size(); ++i) {
        Instruction& instr = instrs[i];

        // A full-width copy between a physical register and a spilled vreg IS
        // the reload (or the spill), so it takes no scratch. Staging it through
        // R10/R11 is wrong when the copy is an `#asm` marshal and the block
        // pins R10/R11 themselves: the reload would overwrite an input
        // marshalled just before it.
        if (instr.op == Op::COPY && !instr.isRdFP() && instr.size == 8) {
            const LiveInterval* src = gprIntervalOf(instr.rs1);
            const LiveInterval* dst = gprIntervalOf(instr.rd);
            if (x64::isPhysicalIndex(instr.rd) && src && src->physReg == NO_REG) {
                newInstrs.push_back(Instr::mov_rm(instr.rd, physGpr(x64::RBP), src->spillSlot));
                modified_ = true;
                continue;
            }
            if (x64::isPhysicalIndex(instr.rs1) && dst && dst->physReg == NO_REG) {
                newInstrs.push_back(Instr::mov_mr(physGpr(x64::RBP), dst->spillSlot, instr.rs1));
                modified_ = true;
                continue;
            }
        }

        // The sources this op reads AFTER writing rd (MEM_COPY's address operands, an ARITH_RM's
        // memory operand, ...): the shared rule the SSA allocator colours by. Taken before the
        // rewrite below turns them into physical registers.
        std::vector<VReg> earlyClobberSrcs;
        ifrules::forEachEarlyClobberSource(instr, [&](VReg v) { earlyClobberSrcs.push_back(v); });
        const Instruction preRewrite = instr;

        // Collect which virtual registers need reloading (sources)
        // Only look up virtual registers (16+), physical registers (0-15) stay as-is
        std::vector<std::pair<VReg*, const LiveInterval*>> reloadsNeeded;
        // A source slot: its physical register when allocated, else a reload before the op.
        auto rewriteUse = [&](VReg& slot) {
            const LiveInterval* iv = gprIntervalOf(slot);
            if (!iv) return;
            if (iv->physReg != NO_REG) {
                slot = iv->physReg;
                modified_ = true;
            } else {
                reloadsNeeded.push_back({&slot, iv});
            }
        };
        // A slot that takes its physical register when allocated and is left alone otherwise.
        auto rewriteIfAllocated = [&](VReg& slot) {
            const LiveInterval* iv = gprIntervalOf(slot);
            if (iv && iv->physReg != NO_REG) {
                slot = iv->physReg;
                modified_ = true;
            }
        };

        // 3-address SSA shape: RMW ops have rs1 == rd at IRGen time. Both
        // refer to the same vreg with the same interval, so reloading rs1
        // separately would race with the rd-spill scratch. Skip the rs1
        // reload here; the rdIsRMW path below loads the value once into
        // rd's scratch and we then point rs1 at the same physreg.
        const bool rmwRs1IsRd = ::isReadModifyWrite(instr.op) &&
                                 instr.rs1 != NO_REG &&
                                 instr.rs1 == instr.rd;

        // For memory store ops and DROP, rd is a USE, not a DEF
        // - Memory stores: rd is the base address for the store
        // - DROP: rd is the value to be dropped/freed
        // Table-driven off InstrDesc::is_rd_use -- same classifier buildIntervals
        // uses, so the interval and the rewrite agree on rd's role.
        bool isRdAUse = InstrAccess::isRdUse(instr.op);

        // For these ops, rd is a USE that may need reload (a store's base address)
        if (isRdAUse) rewriteUse(instr.rd);

        // Check rs1 (skip XMM virtuals - they stay virtual). For RMW ops
        // where rs1 == rd, defer to the rdIsRMW path so rs1 and rd share
        // a single reload + scratch.
        if (!rmwRs1IsRd) rewriteUse(instr.rs1);

        // Check rs2 (XMM virtuals stay virtual)
        rewriteUse(instr.rs2);

        // 2-scratch budget (R10/R11): source reloads alternate between them. A
        // 3rd distinct spilled source would wrap (reloadIdx % 2) back onto R10,
        // silently clobbering the 1st reload -> the op reads a garbage operand.
        // The 2-scratch spill model genuinely cannot encode a 3-source-reload
        // shape (e.g. a spilled base + rs1 + rs2), so fail loud here rather than
        // emit wrong code -- an SSA build (-O1+, forced) handles such pressure.
        if (reloadsNeeded.size() > 2) {
            throw std::runtime_error(
                std::string("RegAlloc(legacy): ") + std::to_string(reloadsNeeded.size())
                + " spilled source operands need reload but only 2 scratch registers "
                "(R10/R11) are reserved -- the 2-scratch spill model cannot encode this "
                "shape. Instr: " + renderInstr(instr)
                + ". (Legacy is an -O0-only fast path; -O1+ uses the SSA allocator.)");
        }

        // Insert reloads before the instruction
        // Use R10 for first reload, R11 for second if multiple reloads needed
        const VReg scratchRegs[] = { physGpr(x64::R10), physGpr(x64::R11) };
        size_t reloadIdx = 0;
        for (auto& [regPtr, interval] : reloadsNeeded) {
            // Alternate between scratch registers to avoid clobbering
            const VReg scratchReg = scratchRegs[reloadIdx % 2];
            reloadIdx++;

            // Insert: scratchReg = MOV_RM [RBP + spillSlot]
            newInstrs.push_back(Instr::mov_rm(scratchReg, physGpr(x64::RBP), interval->spillSlot));

            // Update the operand to use scratch register
            *regPtr = scratchReg;

            CFG_DEBUG_REG("RegAlloc", "Reload v%d from [RBP%+d] to %s\n",
                         static_cast<int>(interval->virtReg.num()), interval->spillSlot, x64::physRegName(scratchReg));
            modified_ = true;
        }

        // Check if rd needs allocation or spilling (only GPR virtual registers)
        // XMM virtuals stay virtual - they're handled by interpreter
        // Skip memory stores - their rd was already handled above as a USE
        bool needsSpill = false;
        const LiveInterval* spillInterval = nullptr;

        // Check if this is a read-modify-write instruction where rd is both read and written
        // These instructions need rd reloaded before the operation
        bool rdIsRMW = ::isReadModifyWrite(instr.op);

        if (!isRdAUse && x64::isVirtualReg(instr.rd) && !InstrAccess::isXmmVirtual(instr.rd, func_)) {
            auto it = virtToInterval_.find(instr.rd);
            if (it != virtToInterval_.end()) {
                const LiveInterval& interval = intervals_[it->second];
                if (interval.physReg != NO_REG) {
                    instr.rd = interval.physReg;
                    modified_ = true;
                } else {
                    // Need to spill after - use R11 as scratch for result
                    needsSpill = true;
                    spillInterval = &interval;

                    // Reload rd's old value ONLY when rd is genuinely read by
                    // the op. At the machine level these ops are 2-address
                    // (`rd OP= src`), but the IR here is 3-address (`rd = rs1 OP
                    // rs2`, rd/rs1/rs2 distinct). rd is a real read only when it
                    // aliases the first source (`rmwRs1IsRd`, already-2-address
                    // shape) or the op is unary in-place (no rs1: NEG/NOT/INC/
                    // DEC/BSWAP -> `rd = OP(rd)`). For a genuine 3-address binary
                    // (rd != rs1), rd is a pure DEF; an rd reload here is not
                    // only wasted, it lands in R11 and CLOBBERS rs2's reload
                    // (which the alternating R10/R11 scratch put there) -> the
                    // op reads a garbage second operand.
                    if (rdIsRMW && (rmwRs1IsRd || instr.rs1 == NO_REG)) {
                        // Insert reload of rd into R11 before the instruction
                        newInstrs.push_back(Instr::mov_rm(physGpr(x64::R11), physGpr(x64::RBP), interval.spillSlot));

                        CFG_DEBUG_REG("RegAlloc", "Reload v%d from [RBP%+d] to R11 (RMW)\n",
                                     static_cast<int>(interval.virtReg.num()), interval.spillSlot);
                    }

                    instr.rd = physGpr(x64::R11);  // Write to scratch register
                    modified_ = true;
                }
            }
        }

        // 3-address mirror: when rs1 == rd vreg-wise (RMW shape), point
        // rs1 at whatever physreg / scratch rd ended up at. The rdIsRMW
        // path above ensures the value is loaded once into that scratch.
        if (rmwRs1IsRd) {
            instr.rs1 = instr.rd;
        }

        // IRGen: Rewrite callArgs BEFORE pushing to newInstrs
        // (must modify instr before the copy is made)
        // Skip XMM virtuals - they stay virtual
        for (VReg& argReg : instr.callArgs) {
            CFG_DEBUG_PRINT("RegAlloc", "  callArgs[]: v%d, isVirtual=%d\n",
                           static_cast<int>(argReg.num()), x64::isVirtualReg(argReg));
            rewriteIfAllocated(argReg);
        }

        // IRGen: Rewrite retValue (only GPR virtual registers need mapping)
        // XMM virtuals stay virtual
        if (VReg* value = instr.retValueSlot()) rewriteIfAllocated(*value);

        // IRGen: Rewrite callResult (only GPR virtual registers need mapping)
        // XMM virtuals stay virtual
        if (VReg* result = instr.callResultSlot()) rewriteIfAllocated(*result);

        // A spilled rd takes R11, which is also where a second source reload lands. For an
        // ordinary op that is harmless -- every source is read before rd is written -- but an
        // early-clobber source is read AFTER: MEM_COPY with its scratch, destination and source
        // all spilled loaded the source address into R11, then overwrote it with the first
        // eightbyte and read the second through it. Borrow a register the op does not name
        // instead, parked in rd's own spill slot (rd's value is the op's scratch, dead after
        // it, so nothing is spilled back) and restored after the op.
        if (needsSpill && spillInterval && !earlyClobberSrcs.empty()) {
            auto isEarlyClobberIn = [&](VReg orig, VReg now) {
                return now == physGpr(x64::R11) &&
                       std::find(earlyClobberSrcs.begin(), earlyClobberSrcs.end(), orig) !=
                           earlyClobberSrcs.end();
            };
            if (isEarlyClobberIn(preRewrite.rs1, instr.rs1) ||
                isEarlyClobberIn(preRewrite.rs2, instr.rs2) ||
                isEarlyClobberIn(preRewrite.rs3, instr.rs3)) {
                VReg borrowed = NO_REG;
                for (VReg rv : {physGpr(x64::RAX), physGpr(x64::RCX), physGpr(x64::RDX), physGpr(x64::RBX),
                                physGpr(x64::RSI), physGpr(x64::RDI), physGpr(x64::R8), physGpr(x64::R9),
                                physGpr(x64::R12), physGpr(x64::R13), physGpr(x64::R14), physGpr(x64::R15)}) {
                    if (rv != instr.rs1 && rv != instr.rs2 && rv != instr.rs3) { borrowed = rv; break; }
                }
                const int32_t park = spillInterval->spillSlot;
                newInstrs.push_back(Instr::mov_mr(physGpr(x64::RBP), park, borrowed));
                instr.rd = borrowed;
                newInstrs.push_back(instr);
                newInstrs.push_back(Instr::mov_rm(borrowed, physGpr(x64::RBP), park));
                CFG_DEBUG_REG("RegAlloc", "Early-clobber rd v%d: borrowed %s, parked at [RBP%+d]\n",
                              static_cast<int>(spillInterval->virtReg.num()), x64::physRegName(borrowed), park);
                modified_ = true;
                continue;
            }
        }

        // Emit the instruction (now with all fields rewritten)
        newInstrs.push_back(instr);

        // Insert spill after the instruction if needed
        if (needsSpill && spillInterval) {
            // Insert: MOV_MR [RBP + spillSlot], R11
            // source: the scratch we wrote to
            newInstrs.push_back(Instr::mov_mr(physGpr(x64::RBP), spillInterval->spillSlot, physGpr(x64::R11)));

            CFG_DEBUG_REG("RegAlloc", "Spill v%d from %s to [RBP%+d]\n",
                         static_cast<int>(spillInterval->virtReg.num()), x64::physRegName(physGpr(x64::R11)),
                         spillInterval->spillSlot);
        }
    }

    // Replace block's instructions
    instrs = std::move(newInstrs);
}

// =========================================================================
// XMM Register Allocation (Phases 7-9)
// =========================================================================

void RegisterAllocator::buildXmmIntervals(CFG& /*cfg*/) {
    CFG_DEBUG_PRINT("RegAlloc", "Building XMM live intervals\n");

    // Use RPO iteration so globalIdx reflects execution order.
    // Creation order places && short-circuit blocks AFTER if.then/if.end,
    // but they execute BEFORE them, causing intervals that look non-overlapping
    // in creation order but conflict at runtime.
    auto& rpoBlocks = rpo_;   // shared RPO, computed once in run()
    size_t globalIdx = 0;
    for (auto* block : rpoBlocks) {
        const auto& blockInstrs = block->irBlock->instructions;
        for (size_t localIdx = 0; localIdx < blockInstrs.size(); ++localIdx) {
            const Instruction& instr = blockInstrs[localIdx];
            // XMM operands come from the authoritative shared classifier
            // (InstrAccess::getXmmDef / getXmmUses), which is data-driven off
            // isRdFP / isRsFP + inphorm's implicit_xmm_uses table column,
            // so every SSE/CVT op is covered (a hand per-op list drifts, and an
            // op it misses leaves its XMM operands as unallocated virtuals).
            // A CALL's FP callResult is only a name here: the COPY after it carries the result
            // (clearUnallocatedCallResults).
            const VReg xmmDef = isCallOp(instr.op) ? NO_REG : InstrAccess::getXmmDef(instr);
            if (xmmDef != NO_REG && InstrAccess::isXmmVirtual(xmmDef, func_)) {
                updateXmmInterval(xmmDef, globalIdx, true);
                updateXmmInterval(xmmDef, globalIdx + parallelGroupTail(blockInstrs, localIdx), false);
            }
            // A parameter register's write, the GPR pass's rule: the copies cc_lowering marshals
            // a call's arguments with. A value live across one cannot sit in that register.
            // tryAllocXmmAny skips XMM0-3, which covers Win64's four; SysV's XMM4-7 need this.
            if (xmmDef != NO_REG && x64::isPhysicalXmm(xmmDef) && isParamXmm(xmmDef))
                physDefPoints_[xmmDef.num()].push_back(globalIdx);
            VRegList xmmUses;
            InstrAccess::getXmmUses(instr, xmmUses);
            for (VReg u : xmmUses) {
                if (InstrAccess::isXmmVirtual(u, func_)) {
                    updateXmmInterval(u, globalIdx, false);
                }
            }
            // An #asm block's written and pinned XMM registers, the GPR pass's rule.
            if (instr.op == Op::ASM_BLOCK && func_) {
                PhysRegSet reserved = InstrAccess::asmWrittenRegs(instr, *func_);
                if (const AsmBlockPayload* pl = func_->asmPayloadOf(instr)) reserved |= pl->pinned();
                reserved.onlyFile(RegCls::Vec).forEach([&](VReg r) { physDefPoints_[r.num()].push_back(globalIdx); });
            }

            globalIdx++;
        }
    }

    CFG_DEBUG_PRINT("RegAlloc", "Found %zu XMM intervals\n", xmmIntervals_.size());

    for (const auto& interval : xmmIntervals_) {
        CFG_DEBUG_PRINT("RegAlloc", "XMM v%d: [%zu, %zu]\n",
                       static_cast<int>(interval.virtReg.num()), interval.start, interval.end);
    }
}

void RegisterAllocator::updateXmmInterval(VReg virtReg, size_t instrIdx, bool isDef) {
    auto it = xmmVirtToInterval_.find(virtReg);

    if (it == xmmVirtToInterval_.end()) {
        size_t idx = xmmIntervals_.size();
        xmmVirtToInterval_[virtReg] = idx;
        xmmIntervals_.emplace_back(virtReg, instrIdx, instrIdx, *scratch_);
    } else {
        LiveInterval& interval = xmmIntervals_[it->second];
        if (isDef && instrIdx < interval.start) {
            interval.start = instrIdx;
        }
        if (instrIdx > interval.end) {
            interval.end = instrIdx;
        }
    }
}

// Try to allocate a callee-saved XMM register: the ABI's own list (Win64 XMM6-XMM15; none
// on SysV, so a value live across a call spills there). A fixed XMM6-and-up scan would hand
// a value live across a call, on SysV, a register every callee may clobber. The scratch
// registers are never free (allocated_ holds them from the start).
VReg RegisterAllocator::tryAllocXmmCalleeSaved() {
    for (size_t k = 0; k < x64::NUM_XMM_CALLEE_SAVED; ++k) {
        const VReg r = physVec(x64::XMM_CALLEE_SAVED[k]);
        if (!allocated_.contains(r)) return r;
    }
    return NO_REG;
}

// Try to allocate any XMM register a VEX encoding can name: XMM4-15 first (avoiding the
// parameter registers), then XMM0-3. The scratch registers are never free.
VReg RegisterAllocator::tryAllocXmmAny() {
    for (int hw = 4; hw < static_cast<int>(x64::NUM_XMM_REGS); ++hw) {
        if (!allocated_.contains(physVec(hw))) return physVec(hw);
    }
    for (int hw = 0; hw < 4; ++hw) {
        if (!allocated_.contains(physVec(hw))) return physVec(hw);
    }
    return NO_REG;
}

void RegisterAllocator::linearScanXmm() {
    CFG_DEBUG_PRINT("RegAlloc", "Starting XMM linear scan\n");

    // Sort by start point
    std::sort(xmmIntervals_.begin(), xmmIntervals_.end(),
        [](const LiveInterval& a, const LiveInterval& b) {
            return a.start < b.start;
        });

    // Rebuild map after sorting
    xmmVirtToInterval_.clear();
    for (size_t i = 0; i < xmmIntervals_.size(); ++i) {
        xmmVirtToInterval_[xmmIntervals_[i].virtReg] = i;
    }

    std::vector<size_t> active;

    for (size_t i = 0; i < xmmIntervals_.size(); ++i) {
        LiveInterval& interval = xmmIntervals_[i];

        // Expire old intervals
        active.erase(
            std::remove_if(active.begin(), active.end(),
                [&](size_t idx) {
                    if (xmmIntervals_[idx].end < interval.start) {
                        const VReg reg = xmmIntervals_[idx].physReg;
                        if (reg != NO_REG) allocated_.remove(reg);
                        return true;
                    }
                    return false;
                }),
            active.end());

        // Allocate XMM register with call-crossing awareness
        // XMM_SCRATCH1/2 are reserved for spill/reload
        auto pick = [&]() { return interval.crossesCall ? tryAllocXmmCalleeSaved() : tryAllocXmmAny(); };
        VReg reg = pick();
        // A register an instruction inside the interval writes (an #asm block's clobber or
        // pin) cannot hold it: retry past each, the GPR scan's refusal rule.
        PhysRegSet blocked;
        while (reg != NO_REG && isClobberedInside(reg, interval)) {
            CFG_DEBUG_PRINT("RegAlloc", "  XMM v%d: refuse %s -- overwritten inside the interval\n",
                            static_cast<int>(interval.virtReg.num()), x64::physRegName(reg));
            allocated_.add(reg);
            blocked.add(reg);
            reg = pick();
        }
        allocated_ -= blocked;

        if (reg == NO_REG) {
            spillXmmInterval(interval);
            continue;
        }

        interval.physReg = reg;
        allocated_.add(reg);
        active.push_back(i);

        // Track callee-saved XMM registers for save/restore in prologue/epilogue
        noteIfCalleeSaved(reg);

        CFG_DEBUG_PRINT("RegAlloc", "XMM v%d -> %s%s\n", static_cast<int>(interval.virtReg.num()),
                       x64::physRegName(reg), interval.crossesCall ? " (crosses call, callee-saved)" : "");
        modified_ = true;
    }
}

void RegisterAllocator::rewriteXmmInstructions(CFG& cfg) {
    CFG_DEBUG_PRINT("RegAlloc", "Rewriting XMM instructions\n");

    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        rewriteXmmBlock(block.get());
    }
}

std::pair<VReg, int32_t> RegisterAllocator::resolveXmm(VReg reg) {
    if (!InstrAccess::isXmmVirtual(reg, func_)) return {reg, 0};
    auto it = xmmVirtToInterval_.find(reg);
    if (it == xmmVirtToInterval_.end()) return {reg, 0};
    const LiveInterval& interval = xmmIntervals_[it->second];
    return {interval.physReg, interval.spillSlot};
}

void RegisterAllocator::rewriteXmmBlock(CFGBlock* block) {
    auto& instrs = block->irBlock->instructions;
    InstrVec newInstrs;
    newInstrs.reserve(instrs.size() * 2);

    // Emit XMM reload: scratchXmm = [RBP + spillSlot]
    auto emitXmmReload = [&](VReg scratchXmm, int32_t spillSlot) {
        // Instr::movsd_rm, as the spill below: its op fixes rd as XMM.
        newInstrs.push_back(Instr::movsd_rm(scratchXmm, physGpr(x64::RBP), spillSlot));
        CFG_DEBUG_REG("RegAlloc", "XMM Reload from [RBP%+d] to %s\n",
                     spillSlot, x64::physRegName(scratchXmm));
    };

    // Emit XMM spill: [RBP + spillSlot] = scratchXmm
    auto emitXmmSpill = [&](int32_t spillSlot, VReg scratchXmm) {
        // Instr::movsd_mr, not the four fields by hand: its op fixes rs1 as XMM.
        newInstrs.push_back(Instr::movsd_mr(physGpr(x64::RBP), spillSlot, scratchXmm));
        CFG_DEBUG_REG("RegAlloc", "XMM Spill from %s to [RBP%+d]\n",
                     x64::physRegName(scratchXmm), spillSlot);
    };

    // Resolve an XMM use operand: rewrite to physical or insert reload
    // Returns the register to use in the instruction: an operand that is not an XMM
    // virtual (a GPR address, an already physical register, NO_REG) passes through as it is.
    auto resolveXmmUse = [&](VReg reg, VReg scratch) -> VReg {
        if (!InstrAccess::isXmmVirtual(reg, func_))
            return reg;
        auto [physReg, spillSlot] = resolveXmm(reg);
        if (physReg != NO_REG) {
            modified_ = true;
            return physReg;
        }
        // Spilled: reload into scratch
        emitXmmReload(scratch, spillSlot);
        modified_ = true;
        return scratch;
    };

    // Resolve an XMM def operand: rewrite to physical or scratch (caller stores after)
    // Returns {regToUse, needsSpill, spillSlot}
    struct DefResult { VReg reg; bool needsSpill; int32_t spillSlot; };
    auto resolveXmmDef = [&](VReg reg, VReg scratch) -> DefResult {
        if (!InstrAccess::isXmmVirtual(reg, func_))
            return {reg, false, 0};
        auto [physReg, spillSlot] = resolveXmm(reg);
        if (physReg != NO_REG) {
            modified_ = true;
            return {physReg, false, 0};
        }
        // Spilled: write to scratch, caller will store
        modified_ = true;
        return {scratch, true, spillSlot};
    };
    const VReg scratch1 = physVec(x64::XMM_SCRATCH1);
    const VReg scratch2 = physVec(x64::XMM_SCRATCH2);

    for (size_t i = 0; i < instrs.size(); ++i) {
        Instruction instr = instrs[i];  // Copy so we can modify

        bool spillRd = false;
        int32_t rdSpillSlot = 0;

        // XMM operand roles come from the shared classifier
        // (InstrAccess::getXmmDef + inphorm's implicit_xmm_uses mask -- the same
        // data source getXmmUses reads), NOT a hand-maintained per-op list, as
        // in buildXmmIntervals. Scratch convention: the def takes XMM_SCRATCH1; a use takes XMM_SCRATCH2 when the op also
        // has an XMM def (keeping SCRATCH1 free for it), otherwise the first use
        // takes SCRATCH1 and the second SCRATCH2. resolveXmmUse/resolveXmmDef
        // are no-ops on non-XMM (GPR address) operands, so GPR bases in FP
        // memory ops pass through untouched.
        // A CALL's FP callResult is only a name (buildXmmIntervals): no def to rewrite.
        const VReg xmmDef = isCallOp(instr.op) ? NO_REG : InstrAccess::getXmmDef(instr);
        const bool hasXmmDef = (xmmDef != NO_REG);
        // COPY's rs1 is XMM only when the copy is FP-typed (runtime-dependent,
        // so the static table can't encode it) -- mirror getXmmUses's inline case.
        uint16_t useMask = (instr.op == Op::COPY)
            ? (instr.isRdFP() ? 0b01u : 0u)
            : inphorm::implicitOperands(instr.op).xmmUseSlots;

        // A FUSED MULTIPLY-ADD READS THREE XMM VALUES (rd = rs2 * rs3 +/- rs1), and the
        // two-use path below rewrites rs1 and rs2 only, leaving rs3 virtual. While at most
        // two are spilled the two scratch registers serve it, a spilled rd sharing a spilled
        // use's register (normalize_fma_pseudo lets rd be any operand); with all three
        // spilled, the multiplicand rs3 is read from its spill slot by the memory form.
        if (useMask & 0b100) {
            auto spilled = [&](VReg r) {
                return InstrAccess::isXmmVirtual(r, func_) && resolveXmm(r).first == NO_REG;
            };
            if (spilled(instr.rs1) && spilled(instr.rs2) && spilled(instr.rs3)) {
                Op memOp;
                switch (instr.op) {
                    case Op::FMA_SD_RRR: memOp = Op::VFMADD231SD_RM_MEM; break;
                    case Op::FMA_SS_RRR: memOp = Op::VFMADD231SS_RM_MEM; break;
                    case Op::FMS_SD_RRR: memOp = Op::VFMSUB231SD_RM_MEM; break;
                    case Op::FMS_SS_RRR: memOp = Op::VFMSUB231SS_RM_MEM; break;
                    case Op::FNMA_SD_RRR: memOp = Op::VFNMADD231SD_RM_MEM; break;
                    case Op::FNMA_SS_RRR: memOp = Op::VFNMADD231SS_RM_MEM; break;
                    default:
                        throw std::logic_error("legacy XMM rewrite: three spilled inputs and no "
                                               "memory form for " + renderInstr(instr));
                }
                const int32_t multSlot = resolveXmm(instr.rs3).second;
                opshape::requireXmmRdRs1(memOp, "legacy XMM rewrite");
                Instruction f{memOp};   // 231: rd = rs1 * [m] +/- rd, rd holding the addend
                f.rd = resolveXmmUse(instr.rs1, scratch1);
                f.rs1 = resolveXmmUse(instr.rs2, scratch2);
                adoptLoadOperand(f, Instr::movsd_rm(scratch2, physGpr(x64::RBP), multSlot));
                f.size = 8;
                newInstrs.push_back(f);
                const DefResult def = resolveXmmDef(instr.rd, scratch1);
                if (def.needsSpill) emitXmmSpill(def.spillSlot, scratch1);
                else newInstrs.push_back(Instr::movsd_rr(def.reg, scratch1));
                continue;
            }
            VReg nextScratch = scratch1;
            VReg sharedScratch = NO_REG;
            for (VReg* r : {&instr.rs1, &instr.rs2, &instr.rs3}) {
                const bool s = spilled(*r);
                *r = resolveXmmUse(*r, s ? nextScratch : scratch1);
                if (s) {
                    if (sharedScratch == NO_REG) sharedScratch = nextScratch;
                    nextScratch = scratch2;
                }
            }
            const DefResult def =
                resolveXmmDef(instr.rd, sharedScratch != NO_REG ? sharedScratch : scratch1);
            instr.rd = def.reg;
            newInstrs.push_back(instr);
            if (def.needsSpill) emitXmmSpill(def.spillSlot, def.reg);
            continue;
        }

        // XMM 2-scratch budget (SCRATCH1 / SCRATCH2). The def takes SCRATCH1, so a single
        // spilled use reloads into SCRATCH2, and two uses with no def take SCRATCH1 and
        // SCRATCH2. A def with BOTH uses spilled shares SCRATCH1 with rs1: the op reads its
        // operands before it writes, and rd == rs1 is the tied form the 3-to-2-address
        // conversion makes of it anyway (`op rd, rs2`), so rs2 alone needs SCRATCH2.
        const bool bothUsesSpilled =
            hasXmmDef && (useMask & 0b01) && (useMask & 0b10) &&
            InstrAccess::isXmmVirtual(instr.rs1, func_) && resolveXmm(instr.rs1).first == NO_REG &&
            InstrAccess::isXmmVirtual(instr.rs2, func_) && resolveXmm(instr.rs2).first == NO_REG;

        if (useMask & 0b01) {
            instr.rs1 = resolveXmmUse(instr.rs1,
                hasXmmDef && !bothUsesSpilled ? scratch2 : scratch1);
        }
        if (useMask & 0b10) {
            instr.rs2 = resolveXmmUse(instr.rs2, scratch2);
        }
        if (hasXmmDef) {
            // getXmmDef only returns rd (FP stores classify rd as a use, so it
            // returns NO_REG there) -- rewrite rd as the XMM def.
            auto def = resolveXmmDef(instr.rd, scratch1);
            instr.rd = def.reg;
            spillRd = def.needsSpill;
            rdSpillSlot = def.spillSlot;
        }

        // Emit the instruction
        newInstrs.push_back(instr);

        // Insert spill after if rd was spilled
        if (spillRd) {
            emitXmmSpill(rdSpillSlot, scratch1);
        }
    }

    instrs = std::move(newInstrs);
}

