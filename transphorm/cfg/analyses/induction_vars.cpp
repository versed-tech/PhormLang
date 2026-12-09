#include <transphorm/cfg/analyses/induction_vars.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_debug.h>

#include <unordered_set>


std::vector<DependencyRunner> InductionVarAnalysis::dependencies() {
    return {
        CFG2_ANALYSIS_DEP(ReachabilityAnalysis),
        CFG2_ANALYSIS_DEP(LoopAnalysis)
    };
}

void InductionVarAnalysis::run(CFG& cfg, AnalysisManager& /*am*/) {
    CFG_DEBUG_PRINT("InductionVars", "%s: starting\n", cfg.function->name.c_str());
    loopIVs_.clear();

    for (auto& loop : cfg.loops) {
        analyzeLoop(loop.get());
    }
}

const std::vector<InductionVar>& InductionVarAnalysis::getLoopIVs(LoopInfo* loop) const {
    static const std::vector<InductionVar> empty;
    auto it = loopIVs_.find(loop);
    return (it != loopIVs_.end()) ? it->second : empty;
}

const InductionVar* InductionVarAnalysis::getBasicIV(LoopInfo* loop, VReg varId) const {
    auto it = loopIVs_.find(loop);
    if (it == loopIVs_.end()) return nullptr;
    for (const auto& iv : it->second) {
        if (iv.varId == varId && iv.isBasic) return &iv;
    }
    return nullptr;
}

const InductionVar* InductionVarAnalysis::getIV(LoopInfo* loop, VReg varId) const {
    auto it = loopIVs_.find(loop);
    if (it == loopIVs_.end()) return nullptr;
    for (const auto& iv : it->second) {
        if (iv.varId == varId) return &iv;
    }
    return nullptr;
}

std::vector<const InductionVar*> InductionVarAnalysis::getAllBasicIVs(LoopInfo* loop) const {
    std::vector<const InductionVar*> result;
    auto it = loopIVs_.find(loop);
    if (it == loopIVs_.end()) return result;
    for (const auto& iv : it->second) {
        if (iv.isBasic) result.push_back(&iv);
    }
    return result;
}

void InductionVarAnalysis::analyzeLoop(LoopInfo* loop) {
    if (!loop || !loop->header) return;

    std::vector<InductionVar> ivs;
    findBasicIVs(loop, ivs);
    findDerivedIVs(loop, ivs);
    loopIVs_[loop] = std::move(ivs);
}

void InductionVarAnalysis::findBasicIVs(LoopInfo* loop, std::vector<InductionVar>& ivs) {
    // Collect all definitions in the loop
    std::unordered_map<VReg, std::vector<std::pair<CFGBlock*, size_t>>> varDefs;

    auto collectDefs = [&](CFGBlock* block) {
        size_t instrIdx = 0;
        for (const Instruction& instr : block->irBlock->instructions) {
            VReg def = InstrAccess::getDef(instr);
            if (x64::isVirtualReg(def)) {  // Skip physical regs
                varDefs[def].push_back({block, instrIdx});
            }
            ++instrIdx;
        }
    };

    // loop->blocks already includes the header (LoopAnalysis adds it — see
    // cfg.h LoopInfo::blocks), so iterating blocks alone visits every loop
    // block exactly once. A separate collectDefs(loop->header) would
    // DOUBLE-COUNT every def in the header, inflating its def count to 2 and
    // hiding any IV whose update lives in the header. That is exactly the
    // rotated-loop shape: the increment sits in the header block, so a
    // redundant header pass would make findBasicIVs report zero IVs. Visit once.
    for (CFGBlock* block : loop->blocks) {
        collectDefs(block);
    }

    // Pattern 1: Direct RMW — a basic IV has exactly one definition in the
    // loop, and that definition is an increment pattern (ADD_RI, SUB_RI, etc.)
    for (auto& [varId, defs] : varDefs) {
        if (defs.size() != 1) continue;

        CFGBlock* defBlock = defs[0].first;
        size_t defIdx = defs[0].second;
        const Instruction& instr = defBlock->irBlock->instructions[defIdx];

        int64_t step = 0;
        if (isIncrementPattern(instr, varId, step)) {
            InductionVar iv;
            iv.varId = varId;
            iv.isBasic = true;
            iv.stepValue = step;
            iv.defBlock = defBlock;
            iv.defInstrIdx = defIdx;
            ivs.push_back(iv);

            CFG_DEBUG_PRINT("InductionVars", "  basic IV v%u (direct RMW, step=%lld)\n",
                (unsigned)varId.num(), (long long)step);
        }
    }

    // Pattern 2: Copy-modify-writeback — IRGen emits this pattern:
    //   MOV_RR temp, iv    (copy IV to temp)
    //   ADD_RI temp, step  (increment temp)
    //   MOV_RR iv, temp    (write back)
    //
    // Here iv has one def (MOV_RR from temp) and temp has two defs
    // (MOV_RR from iv + increment). Detect iv as a basic IV.
    // The move test can be the general one even though an IV is integer: the
    // pattern is only accepted when isIncrementPattern also matches, and that
    // takes ADD_RI / SUB_RI / INC_R / DEC_R only, so an FP copy can never
    // complete the shape.

    for (auto& [varId, defs] : varDefs) {
        if (defs.size() != 1) continue;

        // Already found as a direct RMW IV?
        bool alreadyFound = false;
        for (const auto& iv : ivs) {
            if (iv.varId == varId) { alreadyFound = true; break; }
        }
        if (alreadyFound) continue;

        CFGBlock* defBlock = defs[0].first;
        size_t defIdx = defs[0].second;
        const Instruction& defInstr = defBlock->irBlock->instructions[defIdx];

        // The single def must be a copy: MOV_RR iv, temp (or COPY iv, temp)
        if (!isRegToRegMove(defInstr.op)) continue;
        VReg temp = defInstr.rs1;
        if (!x64::isVirtualReg(temp)) continue;

        // temp must have exactly 2 defs in the loop
        auto tempIt = varDefs.find(temp);
        if (tempIt == varDefs.end() || tempIt->second.size() != 2) continue;

        // One def must be a copy FROM iv, the other must be an increment
        int64_t step = 0;
        bool foundCopyFromIV = false;
        bool foundIncrement = false;
        CFGBlock* incBlock = nullptr;
        size_t incIdx = 0;

        for (auto& [tBlock, tIdx] : tempIt->second) {
            const Instruction& tInstr = tBlock->irBlock->instructions[tIdx];
            if (isRegToRegMove(tInstr.op) && tInstr.rs1 == varId) {
                foundCopyFromIV = true;
            } else if (isIncrementPattern(tInstr, temp, step)) {
                foundIncrement = true;
                incBlock = tBlock;
                incIdx = tIdx;
            }
        }

        if (foundCopyFromIV && foundIncrement) {
            InductionVar iv;
            iv.varId = varId;
            iv.isBasic = true;
            iv.stepValue = step;
            iv.defBlock = incBlock;
            iv.defInstrIdx = incIdx;
            ivs.push_back(iv);

            CFG_DEBUG_PRINT("InductionVars", "  basic IV v%u (copy-modify-writeback via v%u, step=%lld)\n",
                (unsigned)varId.num(), (unsigned)temp.num(),(long long)step);
        }
    }
}

bool InductionVarAnalysis::isIncrementPattern(const Instruction& instr, VReg varId, int64_t& step) {
    // 3-address SSA shape — a self-incrementing pattern is rd = rs1 + imm
    // with both rd and rs1 referring to the IV vreg:
    //   ADD_RI varId, varId, imm  →  varId = varId + imm  (basic increment)
    //   SUB_RI varId, varId, imm  →  varId = varId - imm
    //   INC_R  varId, varId       →  varId = varId + 1
    //   DEC_R  varId, varId       →  varId = varId - 1

    if (instr.rd != varId) return false;
    if (instr.rs1 != varId) return false;

    switch (instr.op) {
        case Op::ADD_RI:
            step = instr.imm;
            return true;
        case Op::SUB_RI:
            step = -instr.imm;
            return true;
        case Op::INC_R:
            step = 1;
            return true;
        case Op::DEC_R:
            step = -1;
            return true;
        default:
            return false;
    }
}

void InductionVarAnalysis::findDerivedIVs(LoopInfo* loop, std::vector<InductionVar>& ivs) {
    VRegSet basicIVIds;
    for (const auto& iv : ivs) {
        if (iv.isBasic) basicIVIds.insert(iv.varId);
    }
    if (basicIVIds.empty()) return;

    // In IRGen2, derived IVs are harder to detect because RMW ops
    // modify rd in place. A derived IV pattern would be:
    //   COPY rd, basicIV
    //   IMUL_RI rd, const   → rd = basicIV * const
    //   or SHL_RI rd, const → rd = basicIV << const
    //   or ADD_RI rd, const → rd = basicIV + const
    //
    // We scan for COPY from a BIV followed by a multiplicative/additive op.

    auto checkBlock = [&](CFGBlock* block) {
        auto& instrs = block->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            const Instruction& instr = instrs[i];

            // Look for COPY/MOV_RR from a basic IV
            if (instr.op != Op::COPY && instr.op != Op::MOV_RR) continue;
            if (instr.rs1 == NO_REG || !basicIVIds.count(instr.rs1)) continue;

            VReg copyDest = instr.rd;
            if (!x64::isVirtualReg(copyDest)) continue;
            if (basicIVIds.count(copyDest)) continue;  // Already a BIV

            VReg sourceIV = instr.rs1;

            // Look at the next instruction to see if it transforms the copy
            if (i + 1 >= instrs.size()) continue;
            const Instruction& next = instrs[i + 1];
            if (next.rd != copyDest) continue;

            InductionVar div;
            div.varId = copyDest;
            div.isBasic = false;
            div.basicVarId = sourceIV;

            switch (next.op) {
                case Op::IMUL_RI:
                    div.multiplier = next.imm;
                    div.offset = 0;
                    ivs.push_back(div);
                    break;
                case Op::SHL_RI:
                    if (next.imm >= 0 && next.imm < 64) {
                        div.multiplier = 1LL << next.imm;
                        div.offset = 0;
                        ivs.push_back(div);
                    }
                    break;
                case Op::ADD_RI:
                    div.multiplier = 1;
                    div.offset = next.imm;
                    ivs.push_back(div);
                    break;
                case Op::SUB_RI:
                    div.multiplier = 1;
                    div.offset = -next.imm;
                    ivs.push_back(div);
                    break;
                default:
                    break;
            }
        }
    };

    // loop->blocks already includes the header; visiting it again would
    // double-scan the header and push duplicate derived IVs (see findBasicIVs).
    for (CFGBlock* block : loop->blocks) {
        checkBlock(block);
    }
}

