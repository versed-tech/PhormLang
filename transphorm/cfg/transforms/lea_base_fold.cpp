#include <transphorm/cfg/transforms/lea_base_fold.h>

#include <inphorm/vreg.h>        // hwIndex, physGpr
#include <inphorm/x64_regs.h>    // isPhysicalIndex, gprName, RSP

#include <transphorm/basic_block.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/ir_operand_shape.h>
#include <transphorm/mem_operand.h>   // RegAddr, memOperand, setMemOperand
#include <transphorm/op_registry.h>   // isCallOp, renderInstr
#include <transphorm/type_registry.h>

#include <transphorm/cfg/cfg_debug.h>

#include <cstdint>
#include <utility>
#include <variant>
#include <vector>

bool returnsInGprs(const Function& fn, const TypeRegistry& types) {
    const TypeInfo::ConstPointer rt = TypeRegistry::withoutConst(fn.returnType);
    if (!rt || rt == types.builtins().t_void) return false;
    return !types.isFloatingPoint(rt);
}

// Fold a base+disp LEA into every mem op that uses its dest as the base --
//   lea P,[B+C] ; M1 [P + D1] ; ... ; Mn [P + idx*s + Dn]
//     ->   M1 [B + (C+D1)] ; ... ; Mn [B + idx*s + (C+Dn)]   ; drop lea
// A frame-array access (`&w[0]`) becomes a fresh `lea base,[rsp+C]` per access,
// and a 24-byte struct copied into an outgoing argument slot a lea feeding three
// stores; clang folds each straight into the SIB. Runs POST-FrameFinalize: the
// frame-slot lea is only resolved to a concrete [RSP+disp] there, so earlier
// passes (foldAddressModes pre-FrameFinalize, Peephole) see only the symbolic
// slot form and can't fold it.
// Post-RA / final IR (physical regs). Safety: the lea has no index of its own, and
// walking forward in its block, every read of P until P dies (redefined, or
// clobbered by a call) is the base of a mem op below and nothing else. Anything
// the walk cannot account for -- another read of P, an ASM_BLOCK, a write to the
// lea's base, the block's end with P still live -- refuses the fold.
size_t foldLeaBaseIntoMem(Function& fn, LeaFoldStage stage, bool retInGprs) {
    // Frame-mode gate: only frameless functions (useRspAddressing). Their stack
    // slots are RSP-relative, which the uninit-slot verifier does NOT track, so
    // folding a slot-base lea is invisible to it. A FRAMED function addresses
    // slots off RBP, whose validity the verifier infers from the lea's
    // address-escape (AddrTaken); folding the lea away loses that signal and
    // yields false "uninit slot read" positives (umap arrays). frameless is the
    // -O2 default, so this still covers the hot path (incl. the sha1 target).
    if (!fn.useRspAddressing) return 0;
    size_t folded = 0;
    // P is a GPR (a lea dest is always an address in a GPR). Post-RA the VReg
    // index space is SHARED between GPR and XMM, so the dead-check MUST be
    // class-aware: a MOVSD/etc. operand with the same INDEX as P is a DIFFERENT
    // (XMM) register, not a use/def of the GPR P. Classing it blindly (the
    // raw getUses/getDef index) is the recurring class bug -- it made this fold
    // drop a still-live lea (FP-test miscompile). Use the per-operand
    // opshape Cls, falling back to the register's own file only for Dynamic.
    auto isUseRole = [](opshape::Role r) {
        return r == opshape::Role::Use || r == opshape::Role::UseDef;
    };
    auto gprUse = [&](const Instruction& in, const opshape::Slot& s, VReg r, VReg P) -> bool {
        if (r != P || !isUseRole(s.role)) return false;
        return s.cls == opshape::Cls::Gpr || (s.cls == opshape::Cls::Dynamic && !in.isRsFP());
    };
    // Does `in` read GPR P through an operand, as a call argument or as the value returned?
    auto readsGpr = [&](const Instruction& in, VReg P) -> bool {
        const opshape::OperandShape sh = opshape::operandShape(in.op);
        if (gprUse(in, sh.rs1, in.rs1, P) || gprUse(in, sh.rs2, in.rs2, P) ||
            gprUse(in, sh.rs3, in.rs3, P)) return true;
        if (InstrAccess::isRdUse(in.op) && in.rd == P && !in.isRdFP()) return true;   // store base
        for (size_t a = 0; a < in.callArgs.size(); ++a)
            if (in.callArgs[a] == P && !((in.xmmArgMask >> a) & 1u)) return true;
        return in.op == OpRegistry::RETURN && in.retValue == P && !in.hasFlag(FLAG_RESULT_FP);
    };
    // Can `m` take [B + C] in place of P: one of the mem ops below, P its base and
    // nowhere else, the summed displacement still an int32? The new address in `out`.
    auto foldInto = [&](const Instruction& m, VReg P, const RegAddr& la, RegAddr& out) -> bool {
        // The mem ops this folds into, and each one's register operand that is
        // NOT part of the address (the address itself comes from memOperand):
        //   load    MOV_RM/MOVSD_RM/MOVSS_RM    : dst=rd (a def)
        //   store   MOV_MR/MOVSD_MR/MOVSS_MR    : val=rs1
        //   ld-op   ADD_RM..XOR_RM / *SD_RM_MEM : other=rs1
        VReg other = NO_REG;
        switch (m.op) {
            case Op::MOV_RM: case Op::MOVX_RM: case Op::MOVSD_RM: case Op::MOVSS_RM:
                break;
            case Op::MOV_MR: case Op::MOVSD_MR: case Op::MOVSS_MR:
            case Op::BT_MR:  // store-shaped : bit-index reg=rs1
                other = m.rs1; break;
            case Op::ADD_RM: case Op::SUB_RM: case Op::AND_RM:
            case Op::OR_RM:  case Op::XOR_RM:
            case Op::CMP_RM: case Op::TEST_RM:
            case Op::ADDSD_RM_MEM: case Op::SUBSD_RM_MEM:
            case Op::MULSD_RM_MEM: case Op::DIVSD_RM_MEM:
            case Op::ADDSS_RM_MEM: case Op::SUBSS_RM_MEM:
            case Op::MULSS_RM_MEM: case Op::DIVSS_RM_MEM:
            // VEX 3-op scalar SSE mem-source (same slot layout as the
            // legacy _RM_MEM group above : rs2 = base, rs3 = index).
            case Op::VADDSD_RM_MEM: case Op::VSUBSD_RM_MEM:
            case Op::VMULSD_RM_MEM: case Op::VDIVSD_RM_MEM:
            case Op::VADDSS_RM_MEM: case Op::VSUBSS_RM_MEM:
            case Op::VMULSS_RM_MEM: case Op::VDIVSS_RM_MEM:
                other = m.rs1; break;
            default: return false;
        }
        const MemOperand mAddr = memOperand(m);
        const RegAddr* ma = std::get_if<RegAddr>(&mAddr);        // not an unresolved slot
        if (!ma || ma->base != P || ma->index == P || other == P) return false;
        const long long nd = static_cast<long long>(ma->disp) + la.disp;
        if (nd < INT32_MIN || nd > INT32_MAX) return false;
        out = *ma;
        out.base = la.base;
        out.disp = static_cast<int32_t>(nd);
        return true;
    };
    std::vector<std::pair<size_t, RegAddr>> uses;
    VRegList scratch;
    for (auto& blk : fn.blocks) {
        if (!blk) continue;
        auto& instrs = blk->instructions;
        for (size_t i = 0; i + 1 < instrs.size(); ++i) {
            Instruction& lea = instrs[i];
            if (lea.op != Op::LEA_R) continue;
            if (stage == LeaFoldStage::AfterLowering && !lea.hasFlag(FLAG_FOLD_AFTER_LOWERING))
                continue;
            const MemOperand leaAddr = memOperand(lea);
            const RegAddr* la = std::get_if<RegAddr>(&leaAddr);      // not an unresolved slot
            if (!la || la->index != NO_REG) continue;                // base+disp only
            const VReg P = lea.rd, B = la->base;
            if (P == NO_REG || !x64::isPhysicalIndex(P)) continue;
            if (B == NO_REG || B == P) continue;
            // Frameless frame base = RSP (the function is useRspAddressing per the
            // gate above). Fold only RSP-base leas -- the function's stack slots.
            if (B != physGpr(x64::RSP)) continue;
            // Walk to P's death, collecting its uses. `dead` stays false when the walk
            // meets something it cannot account for, or the block ends with P live.
            uses.clear();
            bool dead = false;
            bool waitsForLowering = false;   // a MEM_COPY / MEM_ZERO address reads P
            bool baseMoved = false;          // RSP written since the lea (the epilogue's add)
            const char* stop = "block end with the address live";
            size_t stopAt = instrs.size();
            for (size_t k = i + 1; k < instrs.size(); ++k) {
                const Instruction& in = instrs[k];
                if (in.op == OpRegistry::NOP) continue;
                stopAt = k;
                if (in.op == Op::ASM_BLOCK) { stop = "an ASM_BLOCK"; break; }   // reads not in its operands
                RegAddr rebased;
                if (foldInto(in, P, *la, rebased)) {
                    // [rsp + C] here would name another address than the lea did.
                    if (baseMoved) { stop = "a use after the base moved"; break; }
                    uses.emplace_back(k, rebased);
                    // A GPR load into P reads its base, then overwrites it. An XMM
                    // def with the same index is NOT a kill of the GPR P.
                    if (InstrAccess::getGprDef(in) == P) { dead = true; break; }
                    continue;
                }
                // Its expansion reads P only as the base of loads and stores, so the
                // emitter's run after lowering can fold what this run cannot.
                const bool copyAddress = (in.op == OpRegistry::MEM_COPY || in.op == OpRegistry::MEM_ZERO) &&
                                         in.rd != P && (in.rs1 == P || in.rs2 == P);
                if (copyAddress && stage == LeaFoldStage::Pipeline && !baseMoved) {
                    waitsForLowering = true;
                    continue;
                }
                if (readsGpr(in, P)) { stop = "a read no address can take"; break; }
                // The return ends P unless it returns P: RAX, or RDX on SysV, are its implicit
                // uses whatever the function returns, so ask whether it returns a value in
                // them at all. A marked lea was already proved dead here by the pipeline run.
                if (in.op == Op::X86_RET) {
                    if (stage == LeaFoldStage::Pipeline && retInGprs &&
                        InstrAccess::touchesGprReg(in, P, scratch)) { stop = "returned"; break; }
                    dead = true;
                    break;
                }
                if (isCallOp(in.op)) {
                    if (InstrAccess::callClobbersGprReg(in, P)) { dead = true; break; }
                    continue;                                        // the callee preserves P
                }
                // A lowered call has lost the callee's clobber mask, so "clobbered" from the
                // opcode table could be wrong for a register the allocator kept live across
                // it. Walking on is safe either way: a later read of P is still seen.
                if (in.op == Op::CALL_R) continue;
                // getGprDef, NOT `getDef(in) == P && !in.isRdFP()`: an FP-returning
                // call's getDef is the XMM callResult, and XMM<P> aliases GPR P
                // post-RegRewrite -- the call case above has already answered for it.
                if (InstrAccess::getGprDef(in) == P) { dead = true; break; }
                if (InstrAccess::writtenPhysRegs(in, fn).contains(B)) { baseMoved = true; continue; }
                // An implicit read or write of P (a shift's RCX, IDIV's RDX): either
                // way the walk cannot tell whether the value is still wanted.
                if (InstrAccess::touchesGprReg(in, P, scratch)) { stop = "an implicit touch"; break; }
            }
            if (dead && waitsForLowering) {
                lea.setFlag(FLAG_FOLD_AFTER_LOWERING);
                CFG_DEBUG_PRINT("LeaBaseFold", "%s: lea %s,[rsp%+d] waits for MEM_COPY / MEM_ZERO lowering\n",
                    fn.name.c_str(), x64::gprName(static_cast<int8_t>(hwIndex(P))), (int)la->disp);
                continue;
            }
            if (!dead || uses.empty()) {
                CFG_DEBUG_PRINT("LeaBaseFold", "%s: kept lea %s,[rsp%+d] (%zu uses): %s at %zu (%s)\n",
                    fn.name.c_str(), x64::gprName(static_cast<int8_t>(hwIndex(P))), (int)la->disp,
                    uses.size(), dead ? "no use" : stop, stopAt,
                    stopAt < instrs.size() ? renderInstr(instrs[stopAt]).c_str() : "-");
                continue;
            }
            for (const auto& [k, rebased] : uses) setMemOperand(instrs[k], rebased);
            lea = Instr::nop();
            ++folded;
            // `la` points into `leaAddr`, a copy, so it still names the lea's
            // displacement now that the lea itself is a NOP.
            CFG_DEBUG_PRINT("LeaBaseFold", "%s: dropped lea %s,[rsp%+d] into %zu mem ops\n",
                fn.name.c_str(), x64::gprName(static_cast<int8_t>(hwIndex(P))), (int)la->disp,
                uses.size());
        }
    }
    return folded;
}
