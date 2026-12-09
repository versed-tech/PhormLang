#include <transphorm/cfg/analyses/escape.h>

#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/cfg_debug.h>


EscapeInfo EscapeAnalysis::runAnalysis(CFG& cfg, AnalysisManager& /*am*/) {
    CFG_DEBUG_FUNC("EscapeAnalysis", cfg.function->name.c_str());

    info_.varInfo.clear();
    localRegs_.clear();

    // First pass: collect all virtual registers defined
    collectRegisters(cfg);

    // Second pass: analyze escape patterns
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        analyzeBlock(block.get());
    }

    // Log results
    size_t noEscape = 0, addrTaken = 0, mayEscape = 0, escapes = 0;
    for (const auto& [reg, vi] : info_.varInfo) {
        switch (vi.state) {
            case EscapeState::NoEscape: ++noEscape; break;
            case EscapeState::AddressTaken: ++addrTaken; break;
            case EscapeState::MayEscape: ++mayEscape; break;
            case EscapeState::Escapes: ++escapes; break;
        }
    }
    CFG_DEBUG_PRINT("EscapeAnalysis", "%zu regs: %zu no-escape, %zu addr-taken, %zu may-escape, %zu escapes\n",
                   info_.varInfo.size(), noEscape, addrTaken, mayEscape, escapes);

    return info_;
}

void EscapeAnalysis::collectRegisters(CFG& cfg) {
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;

        for (const Instruction& instr : block->irBlock->instructions) {
            // Track destination register
            if (instr.rd != NO_REG) {
                localRegs_.insert(instr.rd);
                auto& vi = info_.varInfo[instr.rd];
                vi.virtReg = instr.rd;
            }
        }
    }
}

void EscapeAnalysis::analyzeBlock(CFGBlock* block) {
    for (const Instruction& instr : block->irBlock->instructions) {
        analyzeInstruction(instr);
    }
}

void EscapeAnalysis::analyzeInstruction(const Instruction& instr) {
    switch (instr.op) {
        // Store to memory - value may escape
        //case Op::STORE:
        case Op::MOV_MR:
            if (instr.rs1 != NO_REG && localRegs_.count(instr.rs1)) {
                markEscape(instr.rs1, EscapeState::MayEscape);
                info_.varInfo[instr.rs1].storedToHeap = true;
            }
            break;

        // Address computation (LEA) - address is taken
        case Op::LEA_R:
            // If computing address of a local, mark it
            if (instr.rs1 != NO_REG && localRegs_.count(instr.rs1)) {
                auto& vi = info_.varInfo[instr.rs1];
                vi.addressTaken = true;
                if (vi.state == EscapeState::NoEscape) {
                    vi.state = EscapeState::AddressTaken;
                }
            }
            break;

        //// Pointer operations - address taken (IRGen: base ptr in rs1)
        //case Op::PTR_ADD:
        //case Op::PTR_SUB:
        //case Op::OFFSET:
        //case Op::ELEM_PTR:
        //    if (instr.rs1 != NO_REG && localRegs_.count(instr.rs1)) {
        //        auto& vi = info_.varInfo[instr.rs1];
        //        vi.addressTaken = true;
        //        if (vi.state == EscapeState::NoEscape) {
        //            vi.state = EscapeState::AddressTaken;
        //        }
        //    }
        //    break;

        default:
            // CALL / CALL_INDIRECT -- arguments may escape.
            if (isCallOp(instr.op)) {
                for (VReg argReg : instr.callArgs) {
                    if (argReg != NO_REG && localRegs_.count(argReg)) {
                        markEscape(argReg, EscapeState::MayEscape);
                        info_.varInfo[argReg].passedToCall = true;
                    }
                }
                break;
            }
            // RETURN (runtime-registered SKIP) -- value escapes function.
            if (instr.op == OpRegistry::RETURN) {
                if (instr.retValue != NO_REG && localRegs_.count(instr.retValue)) {
                    markEscape(instr.retValue, EscapeState::Escapes);
                    info_.varInfo[instr.retValue].returnedFromFunction = true;
                }
            }
            break;
    }
}

void EscapeAnalysis::markEscape(VReg virtReg, EscapeState newState) {
    auto& vi = info_.varInfo[virtReg];
    // Only upgrade escape state
    if (static_cast<int>(newState) > static_cast<int>(vi.state)) {
        vi.state = newState;
    }
}

