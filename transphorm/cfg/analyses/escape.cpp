#include <transphorm/cfg/analyses/escape.h>

#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/cfg_debug.h>


// Only upgrade the escape state
static void markEscape(VarEscapeInfo& vi, EscapeState newState) {
    if (static_cast<int>(newState) > static_cast<int>(vi.state)) {
        vi.state = newState;
    }
}

EscapeInfo EscapeAnalysis::runAnalysis(CFG& cfg, AnalysisManager& /*am*/) {
    CFG_DEBUG_FUNC("EscapeAnalysis", cfg.function->name.c_str());

    info_.varInfo.clear();

    // First pass: collect all virtual registers defined
    collectRegisters(cfg);

    // Second pass: analyze escape patterns
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        analyzeBlock(block.get());
    }

    if (cfgDebugActive()) {
        size_t noEscape = 0, addrTaken = 0, mayEscape = 0, escapes = 0;
        for (const VarEscapeInfo& vi : info_.varInfo.entries) {
            if (!vi) continue;
            switch (vi.state) {
                case EscapeState::NoEscape: ++noEscape; break;
                case EscapeState::AddressTaken: ++addrTaken; break;
                case EscapeState::MayEscape: ++mayEscape; break;
                case EscapeState::Escapes: ++escapes; break;
            }
        }
        CFG_DEBUG_PRINT("EscapeAnalysis", "%zu regs: %zu no-escape, %zu addr-taken, %zu may-escape, %zu escapes\n",
                       noEscape + addrTaken + mayEscape + escapes, noEscape, addrTaken, mayEscape, escapes);
    }

    return info_;
}

void EscapeAnalysis::collectRegisters(CFG& cfg) {
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;

        for (const Instruction& instr : block->irBlock->instructions) {
            // Track destination register
            if (instr.rd != NO_REG) info_.varInfo.slot(instr.rd).virtReg = instr.rd;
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
            if (VarEscapeInfo* vi = localRecord(instr.rs1)) {
                markEscape(*vi, EscapeState::MayEscape);
                vi->storedToHeap = true;
            }
            break;

        // Address computation (LEA) - address is taken
        case Op::LEA_R:
            // If computing address of a local, mark it
            if (VarEscapeInfo* vi = localRecord(instr.rs1)) {
                vi->addressTaken = true;
                if (vi->state == EscapeState::NoEscape) {
                    vi->state = EscapeState::AddressTaken;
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
                    if (VarEscapeInfo* vi = localRecord(argReg)) {
                        markEscape(*vi, EscapeState::MayEscape);
                        vi->passedToCall = true;
                    }
                }
                break;
            }
            // RETURN (runtime-registered SKIP) -- value escapes function.
            if (instr.op == OpRegistry::RETURN) {
                if (VarEscapeInfo* vi = localRecord(instr.retValue())) {
                    markEscape(*vi, EscapeState::Escapes);
                    vi->returnedFromFunction = true;
                }
            }
            break;
    }
}

VarEscapeInfo* EscapeAnalysis::localRecord(VReg virtReg) {
    return info_.varInfo.count(virtReg) ? &info_.varInfo.slot(virtReg) : nullptr;
}

