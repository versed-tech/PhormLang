#include <transphorm/cfg/transforms/super_instr_fuse.h>

#include <inphorm/x64_regs.h>

#include <transphorm/basic_block.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/erase_nops.h>

// Translate a primitive Jcc op to its fused CMP_RI_J{cc} runtime-Op
// counterpart. Switch on the still-static x86 Jcc ops; the return value
// is a runtime-registered Op (read from OpRegistry, populated by
// `initOpRegistry`). The default `OpRegistry::NOP` covers Jcc ops that have no
// fused CMP_RI form (X86_JB, JBE, JA, JAE, JS, JNS).
Op mapCmpRiJcc(Op jccOp) {
    switch (jccOp) {
        case Op::X86_JG:  return OpRegistry::CMP_RI_JG;
        case Op::X86_JGE: return OpRegistry::CMP_RI_JGE;
        case Op::X86_JL:  return OpRegistry::CMP_RI_JL;
        case Op::X86_JLE: return OpRegistry::CMP_RI_JLE;
        case Op::X86_JE:  return OpRegistry::CMP_RI_JE;
        case Op::X86_JNE: return OpRegistry::CMP_RI_JNE;
        default: return OpRegistry::NOP;
    }
}

// Per-block fusion. Walks instructions in order, fusing the four
// recognised patterns. Replaced primitives become NOP (the interpreter
// dispatch loop and downstream code already skip NOPs).
static bool fuseBlock(InstrVec& instrs) {
    bool modified = false;
    for (size_t i = 0; i < instrs.size(); ++i) {
        // Prologue : PUSH_R RBP + MOV_RR RBP,RSP + ALLOC_LOCALS -> ENTER_FRAME
        if (i + 2 < instrs.size()
            && instrs[i].op == Op::PUSH_R && instrs[i].rs1 == physGpr(x64::RBP)
            && instrs[i+1].op == Op::MOV_RR
            && instrs[i+1].rd == physGpr(x64::RBP) && instrs[i+1].rs1 == physGpr(x64::RSP)
            && instrs[i+2].op == OpRegistry::ALLOC_LOCALS) {
            CFG_DEBUG_PRINT("SuperFuse", "Fusing prologue -> ENTER_FRAME\n");
            instrs[i] = Instr::enter_frame();
            instrs[i+1] = Instr::nop();
            instrs[i+2] = Instr::nop();
            modified = true;
            i += 2;
            continue;
        }

        // Epilogue : MOV_RR RSP,RBP + POP_R RBP + X86_RET -> LEAVE_FRAME
        if (i + 2 < instrs.size()
            && instrs[i].op == Op::MOV_RR
            && instrs[i].rd == physGpr(x64::RSP) && instrs[i].rs1 == physGpr(x64::RBP)
            && instrs[i+1].op == Op::POP_R && instrs[i+1].rd == physGpr(x64::RBP)
            && instrs[i+2].op == Op::X86_RET) {
            CFG_DEBUG_PRINT("SuperFuse", "Fusing epilogue -> LEAVE_FRAME\n");
            instrs[i] = Instr::leave_frame();
            instrs[i+1] = Instr::nop();
            instrs[i+2] = Instr::nop();
            modified = true;
            i += 2;
            continue;
        }

        // CMP_RI + Jcc -> CMP_RI_J{cc}
        if (i + 1 < instrs.size() && instrs[i].op == Op::CMP_RI) {
            Op fusedOp = mapCmpRiJcc(instrs[i+1].op);
            if (fusedOp != OpRegistry::NOP) {
                CFG_DEBUG_PRINT("SuperFuse", "Fusing CMP_RI + %s -> %s\n",
                                opToString(instrs[i+1].op), opToString(fusedOp));
                uint8_t cmpSize  = instrs[i].size;
                InstrFlagBits cmpFlags = instrs[i].flags;
                instrs[i] = Instr::cmp_ri_jcc(fusedOp, instrs[i].rs1,
                                               static_cast<int32_t>(instrs[i].imm),
                                               instrs[i+1].targetBlock());
                // Preserve operand width and signedness so the
                // dispatcher emits the matching sized cmp form.
                instrs[i].size  = cmpSize;
                instrs[i].flags = cmpFlags;
                instrs[i+1] = Instr::nop();
                modified = true;
                i += 1;
                continue;
            }
        }

        // TEST_RR + JE/JNE -> TEST_RR_J{E,NE}
        if (i + 1 < instrs.size() && instrs[i].op == Op::TEST_RR) {
            Op fusedOp = OpRegistry::NOP;
            if (instrs[i+1].op == Op::X86_JE)  fusedOp = OpRegistry::TEST_RR_JE;
            if (instrs[i+1].op == Op::X86_JNE) fusedOp = OpRegistry::TEST_RR_JNE;
            if (fusedOp != OpRegistry::NOP) {
                CFG_DEBUG_PRINT("SuperFuse", "Fusing TEST_RR + %s -> %s\n",
                                opToString(instrs[i+1].op), opToString(fusedOp));
                // Preserve operand width : TEST_RR can be byte-sized
                // (e.g. a `CMP_RI r, 0` that an earlier pass rewrote
                // to `TEST_RR r, r` keeps its `size=1` for an SSO-byte
                // check). The fused dispatcher consults `size` to pick
                // the register name (al vs rax) ; losing it here
                // would dispatch as a 64-bit test against a register
                // whose upper bytes aren't guaranteed zero.
                uint8_t testSize  = instrs[i].size;
                InstrFlagBits testFlags = instrs[i].flags;
                instrs[i] = Instr::test_rr_jcc(fusedOp, instrs[i].rs1,
                                                 instrs[i].rs2,
                                                 instrs[i+1].targetBlock());
                instrs[i].size  = testSize;
                instrs[i].flags = testFlags;
                instrs[i+1] = Instr::nop();
                modified = true;
                i += 1;
                continue;
            }
        }
    }
    return modified;
}

// The fused-away primitives are NOPs, and leaving them would cost the interpreter a
// dispatch each -- a fused pair would still be two. Erasing them moves every later
// instruction, and a body's return points (block + resume index after each CALL) are
// already built at finalization, so each CALL's resume index is re-pointed here.
static void eraseFusedNops(BasicBlock& block) {
    eraseNops(block.instructions);
    for (size_t i = 0; i < block.instructions.size(); ++i) {
        Instruction& in = block.instructions[i];
        if (in.returnPoint() && (in.op == OpRegistry::CALL || in.op == OpRegistry::CALL_INDIRECT))
            in.returnPoint()->instrIdx = i + 1;
    }
}

bool fuseSuperInstructions(IR& ir) {
    bool any = false;
    for (auto& fn : ir.functions) {
        if (!fn) continue;
        for (auto& block : fn->blocks) {
            if (!block) continue;
            if (fuseBlock(block->instructions)) {
                eraseFusedNops(*block);
                any = true;
            }
        }
    }
    return any;
}
