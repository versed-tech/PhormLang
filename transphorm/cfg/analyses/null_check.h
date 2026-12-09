#pragma once

// ============================================================================
// Null Pointer Analysis for IRGen2 Register-Based IR
// ============================================================================
//
// Tracks nullability of pointer variables through control flow using
// abstract interpretation over a 4-point lattice:
//
//       Unknown (top)
//        /     \    (Null and NonNull are incomparable)
//      Null   NonNull
//        \     /
//        Bottom (unreachable)
//
// Key features:
// - Tracks null assignments (MOV_RI imm=0 → Null)
// - Tracks non-null assignments (STACK_ALLOC, LEA_R, FUNC_ADDR → NonNull)
// - Handles null checks in conditionals (CMP_RI imm=0 → refine in branches)
// - Warns on potential null dereferences (MOV_RM/MOV_MR with null base)
//
// Dependencies: ReachabilityAnalysis

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>    // Function (name)

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>

#include <vector>
#include <unordered_map>
#include <unordered_set>


enum class NullState {
    Bottom,     // Unreachable / no information
    Null,       // Definitely null
    NonNull,    // Definitely not null
    Unknown     // May or may not be null
};

struct NullWarning {
    CFGBlock* block;
    size_t instrIndex;
    VReg varId;
    std::string message;
    int line;
    int column;
};

class NullPointerAnalysis : public Analysis<std::vector<NullWarning>> {
public:
    const char* name() const override { return "NullPointer"; }

    static std::vector<DependencyRunner> dependencies() {
        return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
    }

    std::vector<NullWarning> runAnalysis(CFG& cfg, [[maybe_unused]] AnalysisManager& am) override {
        CFG_DEBUG_PRINT("NullPointer", "%s: starting\n", cfg.function->name.c_str());
        warnings_.clear();
        pointerVars_.clear();
        nullStateIn_.clear();
        nullStateOut_.clear();

        // Identify pointer-typed registers by scanning instructions
        initializeStates(cfg);

        // Forward dataflow with fixpoint iteration
        std::vector<CFGBlock*> rpo = cfg.reversePostOrder();
        bool changed = true;
        int iterations = 0;
        const int maxIterations = 100;

        while (changed && iterations < maxIterations) {
            changed = false;
            ++iterations;
            for (CFGBlock* block : rpo) {
                if (!block->reachable) continue;
                changed |= processBlock(block, cfg);
            }
        }

        // Report null dereferences
        checkDereferences(cfg);

        return warnings_;
    }

    NullState getStateAtEntry(CFGBlock* block, VReg varId) const {
        auto blockIt = nullStateIn_.find(block);
        if (blockIt == nullStateIn_.end()) return NullState::Unknown;
        auto varIt = blockIt->second.find(varId);
        if (varIt == blockIt->second.end()) return NullState::Unknown;
        return varIt->second;
    }

    NullState getStateAtExit(CFGBlock* block, VReg varId) const {
        auto blockIt = nullStateOut_.find(block);
        if (blockIt == nullStateOut_.end()) return NullState::Unknown;
        auto varIt = blockIt->second.find(varId);
        if (varIt == blockIt->second.end()) return NullState::Unknown;
        return varIt->second;
    }

private:
    std::vector<NullWarning> warnings_;
    VRegSet pointerVars_;

    std::unordered_map<CFGBlock*, std::unordered_map<VReg, NullState>> nullStateIn_;
    std::unordered_map<CFGBlock*, std::unordered_map<VReg, NullState>> nullStateOut_;

    void initializeStates(CFG& cfg) {
        // In register-based IR, we don't have explicit type info on registers.
        // Heuristic: track any register that is defined by a pointer-producing op
        // or used as a base in MOV_RM/MOV_MR.
        for (const auto& block : cfg.blocks) {
            if (!block->reachable) continue;
            for (const Instruction& instr : block->irBlock->instructions) {
                // STACK_ALLOC (runtime-registered SKIP) also defines a
                // pointer value -- mirror the LEA_R / *_ADDR case below.
                // FUNC_ADDR / GLOBAL_ADDR / RODATA_ADDR are runtime-registered
                // and share the same treatment as STACK_ALLOC and LEA_R.
                if (instr.op == OpRegistry::STACK_ALLOC ||
                    instr.op == OpRegistry::FUNC_ADDR ||
                    instr.op == OpRegistry::GLOBAL_ADDR ||
                    instr.op == OpRegistry::RODATA_ADDR) {
                    if (instr.rd != NO_REG) pointerVars_.insert(instr.rd);
                    continue;
                }
                switch (instr.op) {
                    case Op::LEA_R:
                        // These define pointer values
                        if (instr.rd != NO_REG)
                            pointerVars_.insert(instr.rd);
                        break;

                    case Op::MOV_RM:
                    case Op::MOVX_RM:
                    case Op::MOVSD_RM:
                    case Op::MOVSS_RM:
                        // rs1 is the base pointer (MOVX_RM = movzx/movsx load
                        // dereferences rs1 exactly like a plain MOV_RM).
                        if (instr.rs1 != NO_REG)
                            pointerVars_.insert(instr.rs1);
                        break;

                    case Op::MOV_MR:
                    case Op::MOVSD_MR:
                    case Op::MOVSS_MR:
                        // rd is the base pointer (destination address)
                        if (instr.rd != NO_REG)
                            pointerVars_.insert(instr.rd);
                        break;

                    default:
                        break;
                }
            }
        }

        // Initialize entry block: all pointer vars start as Unknown
        if (cfg.entry) {
            for (VReg var : pointerVars_) {
                nullStateIn_[cfg.entry][var] = NullState::Unknown;
            }
        }
    }

    bool processBlock(CFGBlock* block, CFG& cfg) {
        // Compute state at entry from predecessors
        std::unordered_map<VReg, NullState> stateIn;

        if (block == cfg.entry) {
            for (VReg var : pointerVars_) {
                stateIn[var] = NullState::Unknown;
            }
        } else if (block->predecessors.empty()) {
            for (VReg var : pointerVars_) {
                stateIn[var] = NullState::Bottom;
            }
        } else {
            bool first = true;
            for (CFGBlock* pred : block->predecessors) {
                if (!pred->reachable) continue;
                auto predOut = nullStateOut_.find(pred);
                if (predOut == nullStateOut_.end()) continue;

                if (first) {
                    stateIn = predOut->second;
                    first = false;
                } else {
                    for (auto& [var, state] : stateIn) {
                        auto it = predOut->second.find(var);
                        if (it != predOut->second.end()) {
                            state = meet(state, it->second);
                        }
                    }
                }
            }

            // Apply branch constraints (null checks)
            for (CFGBlock* pred : block->predecessors) {
                if (!pred->reachable) continue;
                applyBranchConstraints(pred, block, stateIn);
            }
        }

        // Process instructions — transfer function
        std::unordered_map<VReg, NullState> stateOut = stateIn;
        processInstructions(block, stateOut);

        // Check convergence
        bool changed = false;
        auto& oldOut = nullStateOut_[block];
        if (oldOut != stateOut) {
            changed = true;
            oldOut = stateOut;
        }
        auto& oldIn = nullStateIn_[block];
        if (oldIn != stateIn) {
            oldIn = stateIn;
        }
        return changed;
    }

    void processInstructions(CFGBlock* block,
                            std::unordered_map<VReg, NullState>& state) {
        for (const Instruction& instr : block->irBlock->instructions) {
            updateStateForInstruction(instr, state);
        }
    }

    void applyBranchConstraints(CFGBlock* pred, CFGBlock* succ,
                               std::unordered_map<VReg, NullState>& state) {
        // Look for pattern: CMP_RI vreg, 0 followed by conditional jump
        // If the jump is JE/JNE, we can refine null state in the target blocks
        auto& instrs = pred->irBlock->instructions;
        if (instrs.size() < 2) return;

        // Find the terminator (last instruction should be a jump)
        const Instruction& term = instrs.back();
        bool isJE = (term.op == Op::X86_JE);
        bool isJNE = (term.op == Op::X86_JNE);
        if (!isJE && !isJNE) return;

        // Search backward for CMP_RI with imm=0 (null check)
        for (size_t i = instrs.size() - 1; i > 0; --i) {
            const Instruction& cmp = instrs[i - 1];
            if (cmp.op == Op::CMP_RI && cmp.imm == 0) {
                VReg ptrVar = cmp.rs1;
                if (ptrVar == NO_REG || pointerVars_.find(ptrVar) == pointerVars_.end())
                    break;

                // Determine which branch: true (targetBlock) or false (fallthrough)
                bool isTrueBranch = (term.targetBlock == succ->irBlock);
                bool isFalseBranch = !isTrueBranch;

                if (isJE) {
                    // JE: jump if equal (ptr == 0, i.e. null)
                    // true branch → Null, false branch → NonNull
                    if (isTrueBranch) {
                        state[ptrVar] = NullState::Null;
                    } else if (isFalseBranch) {
                        state[ptrVar] = NullState::NonNull;
                    }
                } else { // JNE
                    // JNE: jump if not equal (ptr != 0, i.e. non-null)
                    // true branch → NonNull, false branch → Null
                    if (isTrueBranch) {
                        state[ptrVar] = NullState::NonNull;
                    } else if (isFalseBranch) {
                        state[ptrVar] = NullState::Null;
                    }
                }
                break;
            }
            // Stop if we hit another compare or jump
            if (cmp.op == Op::CMP_RR || cmp.op == Op::TEST_RR || cmp.op == Op::TEST_RI)
                break;
        }
    }

    void checkDereferences(CFG& cfg) {
        for (const auto& block : cfg.blocks) {
            if (!block->reachable) continue;

            auto stateIt = nullStateIn_.find(block.get());
            if (stateIt == nullStateIn_.end()) continue;

            std::unordered_map<VReg, NullState> currentState = stateIt->second;
            size_t instrIdx = 0;

            for (const Instruction& instr : block->irBlock->instructions) {
                // Check for dereference: MOV_RM (load) or MOV_MR (store)
                // where the base register might be null
                VReg baseReg = NO_REG;
                if (isLoadOp(instr.op)) {
                    baseReg = instr.rs1;  // Load: base is rs1
                } else if (isStoreOp(instr.op)) {
                    baseReg = instr.rd;   // Store: base is rd
                }

                if (baseReg != NO_REG && pointerVars_.count(baseReg)) {
                    auto it = currentState.find(baseReg);
                    if (it != currentState.end()) {
                        if (it->second == NullState::Null) {
                            NullWarning warn;
                            warn.block = block.get();
                            warn.instrIndex = instrIdx;
                            warn.varId = baseReg;
                            warn.message = "Null pointer dereference";
                            warn.line = 0;
                            warn.column = 0;
                            warnings_.push_back(warn);
                        } else if (it->second == NullState::Unknown) {
                            NullWarning warn;
                            warn.block = block.get();
                            warn.instrIndex = instrIdx;
                            warn.varId = baseReg;
                            warn.message = "Potential null pointer dereference";
                            warn.line = 0;
                            warn.column = 0;
                            warnings_.push_back(warn);
                        }
                    }
                }

                // Update state for definitions in this instruction
                updateStateForInstruction(instr, currentState);
                ++instrIdx;
            }
        }
    }

    // The transfer function: the null state `instr`'s pointer def leaves in `state`. ONE
    // function for the fixpoint and the warning replay -- the replay walks a block from the
    // fixpoint's in-state, so a different transfer there would see states the fixpoint never
    // computed.
    void updateStateForInstruction(const Instruction& instr,
                                  std::unordered_map<VReg, NullState>& state) {
        VReg def = InstrAccess::getDef(instr);
        if (def == NO_REG || pointerVars_.find(def) == pointerVars_.end()) return;

        // CALL / CALL_INDIRECT return values are unknown nullability.
        if (isCallOp(instr.op)) {
            state[def] = NullState::Unknown;
            return;
        }
        // STACK_ALLOC / FUNC_ADDR / GLOBAL_ADDR / RODATA_ADDR
        // are runtime-registered ; they all produce non-null pointers
        // like the LEA_R family in the switch below.
        if (instr.op == OpRegistry::STACK_ALLOC ||
            instr.op == OpRegistry::FUNC_ADDR ||
            instr.op == OpRegistry::GLOBAL_ADDR ||
            instr.op == OpRegistry::RODATA_ADDR) {
            state[def] = NullState::NonNull;
            return;
        }
        switch (instr.op) {
            case Op::LEA_R:
                // Always produce non-null pointers
                state[def] = NullState::NonNull;
                break;

            case Op::MOV_RI:
                // Constant: null if 0, non-null otherwise
                state[def] = (instr.imm == 0) ? NullState::Null : NullState::NonNull;
                break;

            case Op::COPY:
                // Copy propagates null state from source
                if (instr.rs1 != NO_REG) {
                    auto it = state.find(instr.rs1);
                    state[def] = (it != state.end()) ? it->second : NullState::Unknown;
                } else {
                    state[def] = NullState::Unknown;
                }
                break;

            case Op::MOV_RM:
                // Loading a pointer from memory — could be anything
                state[def] = NullState::Unknown;
                break;

            case Op::ADD_RR:
            case Op::ADD_RI:
            case Op::SUB_RR:
            case Op::SUB_RI:
                // Pointer arithmetic: if base was non-null, result is non-null
                if (instr.rd != NO_REG && pointerVars_.count(instr.rd)) {
                    auto it = state.find(instr.rd);
                    state[def] = (it != state.end()) ? it->second : NullState::Unknown;
                } else {
                    state[def] = NullState::Unknown;
                }
                break;

            default:
                state[def] = NullState::Unknown;
                break;
        }
    }

    static bool isLoadOp(Op op) {
        switch (op) {
            case Op::MOV_RM:
            case Op::MOVX_RM:
            case Op::MOVSD_RM:
            case Op::MOVSS_RM:
                return true;
            default:
                return false;
        }
    }

    static bool isStoreOp(Op op) {
        switch (op) {
            case Op::MOV_MR:
            case Op::MOVSD_MR:
            case Op::MOVSS_MR:
                return true;
            default:
                return false;
        }
    }

    NullState meet(NullState a, NullState b) const {
        if (a == NullState::Bottom) return b;
        if (b == NullState::Bottom) return a;
        if (a == b) return a;
        return NullState::Unknown;
    }
};

