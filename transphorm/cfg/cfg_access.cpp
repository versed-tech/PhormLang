#include <transphorm/cfg/cfg_access.h>

#include <inphorm/x64_regs.h>       // isVirtualReg (definedVRegs)

#include <transphorm/ir_core.h>                   // Function (slotLayout, firstUnclaimedVReg)
#include <transphorm/op_registry.h>               // isBlockTerminator
#include <transphorm/phorm_flags.h>                  // kUnrollFoldCost, kUnrollCalls
#include <transphorm/type_info.h>                 // TypeInfo (stackAllocType's result)

#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

void applyUseRenames(CFG& cfg, const std::unordered_map<VReg, VReg>& rename) {
    if (rename.empty()) return;
    auto final_ = [&](VReg v) {
        for (int guard = 0; guard < 16; ++guard) {
            auto it = rename.find(v);
            if (it == rename.end()) return v;
            v = it->second;
        }
        throw std::runtime_error("applyUseRenames: rename chain longer than 16 (a cycle?) at v" +
                                 std::to_string(static_cast<int>(v.num())));
    };
    for (auto& bp : cfg.blocks) {
        if (!bp->reachable || !bp->irBlock) continue;
        for (Instruction& in : bp->irBlock->instructions)
            InstrAccess::forEachUseSlot(in, [&](VReg& v) { v = final_(v); });
    }
}

std::unordered_set<VReg> entryDefinedVRegs(const Function& fn) {
    std::unordered_set<VReg> out;
    for (VReg p : fn.paramVirtRegs)
        if (x64::isVirtualReg(p)) out.insert(p);
    if (x64::isVirtualReg(fn.hiddenRetPtrVReg)) out.insert(fn.hiddenRetPtrVReg);
    for (const auto& kv : fn.spilledParamSlots) out.insert(kv.first);
    return out;
}

VReg CopyClasses::find(VReg v) {
    VReg root = v;
    for (;;) {
        auto it = parent.find(root);
        if (it == parent.end()) {
            parent[root] = root;
            break;
        }
        if (it->second == root) break;
        root = it->second;
    }
    while (v != root) {   // path compression
        VReg& p = parent[v];
        const VReg next = p;
        p = root;
        v = next;
    }
    return root;
}

void CopyClasses::unite(VReg a, VReg b) {
    const VReg ra = find(a);
    parent[ra] = find(b);
}

void forEachAsmBlock(const CFG& cfg, const std::function<void(CFGBlock&, size_t, const AsmBlockPayload&)>& visit) {
    const Function* fn = cfg.function;
    if (!fn || fn->asmBlockPayloads.empty()) return;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        const auto& ins = blk->irBlock->instructions;
        for (size_t idx = 0; idx < ins.size(); ++idx)
            if (const AsmBlockPayload* pl = fn->asmPayloadOf(ins[idx])) visit(*blk, idx, *pl);
    }
}

CopyClasses copyClassesOf(const CFG& cfg) {
    CopyClasses c;
    forEachVirtualCopy(cfg, [&](VReg d, VReg s) { c.unite(d, s); });
    return c;
}

std::unordered_set<VReg> definedVRegs(const CFG& cfg) {
    std::unordered_set<VReg> out;
    if (cfg.function) out = entryDefinedVRegs(*cfg.function);
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            VReg d = InstrAccess::getDef(in);
            if (x64::isVirtualReg(d)) out.insert(d);
        }
    }
    return out;
}

std::unordered_map<VReg, int> vregDefCounts(const CFG& cfg) {
    std::unordered_map<VReg, int> count;
    if (cfg.function)
        for (VReg v : entryDefinedVRegs(*cfg.function)) count[v] = 1;
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (x64::isVirtualReg(d)) ++count[d];
        }
    }
    forEachAsmBlock(cfg, [&](CFGBlock&, size_t, const AsmBlockPayload& pl) {
        for (int n : pl.outputVregsGPR) {
            const VReg v = cfg.function->regOf(VRegId{static_cast<uint32_t>(n)});
            if (x64::isVirtualReg(v)) ++count[v];
        }
        for (int n : pl.outputVregsXMM) {
            const VReg v = cfg.function->regOf(VRegId{static_cast<uint32_t>(n)});
            if (x64::isVirtualReg(v)) ++count[v];
        }
    });
    return count;
}

std::unordered_set<VReg> loopVRegDefs(const LoopInfo* L) {
    std::unordered_set<VReg> out;
    for (const CFGBlock* B : L->blocks) {
        if (!B || !B->irBlock) continue;
        for (const Instruction& in : B->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (x64::isVirtualReg(d)) out.insert(d);
        }
    }
    return out;
}

bool isVectorLoop(const LoopInfo* L) {
    if (!L->children.empty()) return false;
    for (const CFGBlock* B : L->blocks) {
        if (!B || !B->irBlock) continue;
        for (const Instruction& in : B->irBlock->instructions)
            if (InstrAccess::definesVector(in)) return true;
    }
    return false;
}

bool inLoopScope(const LoopInfo* L, LoopScope scope) {
    switch (scope) {
        case LoopScope::AllLoops:       return true;
        case LoopScope::VectorLoops:    return isVectorLoop(L);
        case LoopScope::NonVectorLoops: return !isVectorLoop(L);
    }
    throw std::logic_error("inLoopScope: unknown LoopScope");
}

void publishSlotLayout(CFG& cfg) {
    Function* fn = cfg.function;
    if (!fn || !fn->slotLayout.empty()) return;
    for (auto& bptr : cfg.blocks) {
        if (!bptr || !bptr->irBlock) continue;
        for (const Instruction& in : bptr->irBlock->instructions) {
            // EVERY marker, cleanup or not. Alias analysis cares about where one
            // stack object ends and the next begins, not about who destroys it --
            // and a `Local` slot id is a byte ADDRESS, so this pair is the only
            // description of a stack object's interior anywhere in the IR.
            if (TypeInfo::ConstPointer t = InstrAccess::stackAllocType(in))
                fn->slotLayout.emplace(in.markerSlotOffset(), t);
        }
    }
}

void markDefBlock(std::vector<BitVector>& defBlocks, VReg v, size_t blockId, size_t numBlocks) {
    const size_t vi = v.num();
    if (vi >= defBlocks.size()) defBlocks.resize(vi + 1);
    auto& bv = defBlocks[vi];
    if (bv.size() < numBlocks) {
        bv.resize(numBlocks);
        bv.clearAll();
    }
    bv.set(blockId);
}

SsaDefUse buildSsaDefUse(CFG& cfg, const std::function<void(Instruction&, CFGBlock&)>& visit) {
    SsaDefUse du;
    du.useCount.assign(static_cast<size_t>(computeMaxVReg(cfg)) + 1, 0u);
    VRegList uses;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (Instruction& I : blk->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(I);
            if (d != NO_REG) du.defOf[d] = &I;
            uses.clear();
            InstrAccess::getUses(I, uses);
            for (VReg x : uses) {
                const size_t xi = x.num();
                if (xi < du.useCount.size()) ++du.useCount[xi];
            }
            if (visit) visit(I, *blk);
        }
    }
    return du;
}

Instruction* singleUseDefThroughFpCopies(const SsaDefUse& du, const Function& fn, VReg v,
                                         std::vector<Instruction*>& copies) {
    copies.clear();
    for (int hops = 0; hops <= 8; ++hops) {
        if (!x64::isVirtualReg(v) || du.uses(v) != 1) return nullptr;
        auto it = du.defOf.find(v);
        if (it == du.defOf.end()) return nullptr;
        const VReg src = InstrAccess::fpCopySource(fn, *it->second);
        if (src == NO_REG) return it->second;
        copies.push_back(it->second);
        v = src;
    }
    return nullptr;
}

uint32_t computeMaxVReg(const CFG& cfg) {
    uint32_t maxReg = 0;
    for (const auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        for (const Instruction& instr : block->irBlock->instructions) {
            if (instr.rd != NO_REG && instr.rd.num() > maxReg) maxReg = instr.rd.num();
            if (instr.rs1 != NO_REG && instr.rs1.num() > maxReg) maxReg = instr.rs1.num();
            if (instr.rs2 != NO_REG && instr.rs2.num() > maxReg) maxReg = instr.rs2.num();
            if (instr.rs3 != NO_REG && instr.rs3.num() > maxReg) maxReg = instr.rs3.num();
            if (instr.mask != NO_REG && instr.mask.num() > maxReg) maxReg = instr.mask.num();
            if (instr.callResult != NO_REG && instr.callResult.num() > maxReg) maxReg = instr.callResult.num();
            if (instr.retValue != NO_REG && instr.retValue.num() > maxReg) maxReg = instr.retValue.num();
            for (VReg arg : instr.callArgs) {
                if (arg != NO_REG && arg.num() > maxReg) maxReg = arg.num();
            }
        }
    }
    return maxReg + 1;
}


bool endsWithSoleTerminator(const BasicBlock* block) {
    if (!block || block->instructions.empty()) return false;
    const auto& ins = block->instructions;
    // Every instruction BEFORE the last must be non-control-flow. The last one
    // is the terminator itself and is deliberately not examined -- callers test
    // separately for the terminator they require (a JMP, typically).
    for (size_t i = 0; i + 1 < ins.size(); ++i) {
        if (isBlockTerminator(ins[i].op)) return false;
    }
    return true;
}

// Whether no path from instruction `from` of `block` reads the flags before overwriting
// them. A block that passes them through is walked into in turn: an if-converted diamond's
// blocks (selects, blends) touch no flag, and stopping one block down would read every
// compare above them as live. A block already on the walk adds no path of its own.
static bool flagsDeadFrom(const CFGBlock& block, size_t from, const Function& fn,
                          std::unordered_set<const CFGBlock*>& seen) {
    using FlagFate = InstrAccess::FlagFate;
    switch (InstrAccess::flagFateFrom(block.irBlock->instructions, from, fn)) {
        case FlagFate::Read:        return false;
        case FlagFate::Overwritten: return true;
        case FlagFate::ReachesEnd:  break;
    }
    // No successor (ret, tail jump): no flag is preserved for the caller.
    for (const CFGBlock* s : block.successors) {
        if (!s || !s->irBlock) return false;
        if (!seen.insert(s).second) continue;
        if (!flagsDeadFrom(*s, 0, fn, seen)) return false;
    }
    return true;
}

bool flagsDeadAfter(const CFGBlock& block, size_t at, const Function& fn) {
    // `block` itself is not seen yet: reached again around a loop, its top -- above `at` --
    // is walked like any block's.
    std::unordered_set<const CFGBlock*> seen;
    return flagsDeadFrom(block, at + 1, fn, seen);
}

bool flagsDeadAtEntry(const CFGBlock& block, const Function& fn) {
    std::unordered_set<const CFGBlock*> seen;
    return flagsDeadFrom(block, 0, fn, seen);
}

bool flagsReadAfter(const CFGBlock& block, size_t at, const Function& fn) {
    return InstrAccess::flagDefs(block.irBlock->instructions[at], fn) != 0 &&
           !flagsDeadAfter(block, at, fn);
}

int loopBodyCost(const LoopInfo* L, int checkCost) {
    if (!L) return 0;
    return blocksBodyCost(L->blocks, checkCost);
}

// =========================================================================
// Fold-aware loop body size -- the unroller's budget. See the header for why
// this differs from loopBodyCost, and for what GCC counts instead.
// =========================================================================

// Ops whose result the address matcher can absorb into a SIB operand. Mirrors
// the switch in amMatchAddr (ssa_pipeline.cpp), which is the AUTHORITY on what
// actually folds; this states the same set somewhere a COST MODEL can ask about
// it. A disagreement between the two costs the estimate accuracy and nothing
// else -- no instruction is deleted on the strength of this answer -- so it is
// deliberately not cross-checked with a throw the way a real invariant is.
//
// File-local, not a member: loopBodyCostFolded below is its only caller, and a
// public predicate nobody else asks for is header surface for its own sake.
static bool isAddressArithOp(Op op) {
    return op == Op::COPY    || op == Op::MOV_RR  || op == Op::MOV_RI ||
           op == Op::MOVX_RR || op == Op::ADD_RI  || op == Op::SUB_RI ||
           op == Op::SHL_RI  || op == Op::IMUL_RI || op == Op::ADD_RR ||
           op == Op::LEA_R;
}

void collectAddressFoldedDefs(const LoopInfo* L, std::unordered_set<VReg>& out) {
    out.clear();
    if (!L) return;

    std::unordered_map<VReg, const Instruction*> defOf;
    std::unordered_map<VReg, std::vector<const Instruction*>> useSites;
    for (const CFGBlock* B : L->blocks) {
        if (!B || !B->reachable || !B->irBlock) continue;
        for (const Instruction& in : B->irBlock->instructions) {
            VReg d = InstrAccess::getDef(in);
            if (d != NO_REG) defOf[d] = &in;
            VRegList uses;
            InstrAccess::getUses(in, uses);
            for (VReg u : uses)
                if (u != NO_REG) useSites[u].push_back(&in);
        }
    }

    // Assume EVERY address-arithmetic def folds away, then withdraw the ones
    // whose uses are not all absorbable, to a fixpoint. Optimistic-then-
    // shrinking rather than the reverse because the property is co-inductive --
    // a term folds if the term consuming it folds -- so a pessimistic start
    // could never let a chain (`sub` -> `shl` -> `add` -> the load's SIB) get
    // off the ground. The set only ever shrinks, so this terminates.
    for (const auto& kv : defOf)
        if (isAddressArithOp(kv.second->op)) out.insert(kv.first);

    bool changed = true;
    while (changed) {
        changed = false;
        for (auto it = out.begin(); it != out.end(); ) {
            const VReg v = *it;
            auto us = useSites.find(v);
            // A def with NO use inside the loop is live OUT of it (a carried
            // value, or something an exit reads), so it must be materialized.
            // Counting it as folded is the one way this could under-count real
            // code, which is why the empty case is a withdrawal, not a fold.
            bool absorbable = (us != useSites.end() && !us->second.empty());
            if (absorbable) {
                for (const Instruction* U : us->second) {
                    // Absorbed when the value IS the address of a memory access,
                    if (memBaseReg(*U) == v || memIndexReg(*U) == v) continue;
                    // or when it feeds a term that itself folds away.
                    const VReg ud = InstrAccess::getDef(*U);
                    if (ud != NO_REG && out.count(ud)) continue;
                    absorbable = false;
                    break;
                }
            }
            if (!absorbable) { it = out.erase(it); changed = true; }
            else ++it;
        }
    }
}

int loopBodyCostFolded(const LoopInfo* L) {
    if (!L) return 0;

    int raw = 0;
    bool hasCall = false;
    for (const CFGBlock* B : L->blocks) {
        if (!B || !B->reachable || !B->irBlock) continue;
        for (const Instruction& in : B->irBlock->instructions) {
            if (InstrAccess::isOpaqueCall(in)) hasCall = true;
            // Code size is the budget here, so the preemption check is free --
            // the same choice loopBodyCost's caller makes by passing 0.
            raw += InstrAccess::instrCost(in, /*checkCost=*/0);
        }
    }

    std::unordered_set<VReg> folds;
    collectAddressFoldedDefs(L, folds);

    // collectAddressFoldedDefs itself is unconditional: the full-unroll gate
    // reads the same set, so gating the SET would silently change that path too.
    // The discount is what the flag controls.
    static const bool foldCost = kUnrollFoldCost.asBool();
    int cost = raw - (foldCost ? static_cast<int>(folds.size()) : 0);
    if (cost < 1) cost = 1;                    // a body always costs something

    // kCallBodyFloor answers "how much WORK does one iteration do", the right
    // question for the actor preemption model that owns it (loopBodyCost) and
    // the wrong one here: this function is the unroller's CODE-SIZE budget, and
    // unrolling copies the call INSTRUCTION, never the callee. A body whose call
    // the floor prices at 100 grows by 5 emitted bytes per copy, so the floor
    // understates U across the whole range -- call_overhead priced at 100 gives
    // U=2 where its real size gives the 8 gcc picks for that same loop.
    //
    // loopBodyCost keeps kCallBodyFloor, so actor preemption still charges a
    // call 100. `hasCall` already excludes the preemption check, so an actor
    // loop is priced by its real body either way.
    //
    // What stops this from unrolling a loop around an EXPENSIVE callee is not
    // the size charge but computeUnrollFactor's callee-saved pressure gate.
    static const bool allowCalls = kUnrollCalls.asBool();
    if (!allowCalls && hasCall && cost < kCallBodyFloor) cost = kCallBodyFloor;
    return cost;
}
