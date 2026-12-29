#include <transphorm/cfg/transforms/lea_base_fold.h>

#include <inphorm/vreg.h>        // hwIndex, physGpr
#include <inphorm/x64_regs.h>    // isPhysicalIndex, gprName, RSP

#include <platphorm/flag_registry.h>   // lea-fold-vex-moves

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

Flag kLeaFoldVexMoves{"lea-fold-vex-moves", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "LeaBaseFold folds a lea'd base into the VEX loads and stores of a copy, as into the legacy ones"};

// The VEX moves foldInto takes beside the legacy ones (lea-fold-vex-moves).
static bool isVexMove(Op op) {
    switch (op) {
        case Op::VMOVSD_RM: case Op::VMOVSS_RM: case Op::VMOVDQU_RM: case Op::VMOVUPD_RM: case Op::VMOVUPS_RM:
        case Op::VMOVSD_MR: case Op::VMOVSS_MR: case Op::VMOVDQU_MR: case Op::VMOVUPD_MR: case Op::VMOVUPS_MR:
            return true;
        default:
            return false;
    }
}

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
    // Which bases fold. RSP always: the uninit-slot verifier tracks only RBP slots.
    // In a FRAMED function, RBP too, but only where every folded address lands at a
    // non-negative displacement: the caller's area (incoming stack arguments), which
    // the verifier seeds as written on entry. A local below RBP stays behind its lea,
    // because the verifier infers the local's validity from that lea's address-escape
    // (AddrTaken), and folding it away gave false "uninit slot read" reports (umap
    // arrays). Without the RBP case a framed callee holds each stack argument's address
    // in a volatile register, and IPA-RA hands its callers that clobber.
    const bool framed = !fn.useRspAddressing;
    const VReg RSP = physGpr(x64::RSP), RBP = physGpr(x64::RBP);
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
        return in.op == OpRegistry::RETURN && in.retValue() == P && !in.hasFlag(FLAG_RESULT_FP);
    };
    // Can `m` take [B + C] in place of P: one of the mem ops below, P its base and
    // nowhere else, the summed displacement still an int32? The new address in `out`.
    auto foldInto = [&](const Instruction& m, VReg P, const RegAddr& la, RegAddr& out) -> bool {
        // The mem ops this folds into, and each one's register operand that is
        // NOT part of the address (the address itself comes from memOperand):
        //   load    MOV_RM/MOVSD_RM/MOVSS_RM    : dst=rd (a def)
        //   store   MOV_MR/MOVSD_MR/MOVSS_MR    : val=rs1
        //   ld-op   ADD_RM..XOR_RM / *SD_RM_MEM : other=rs1
        // The VEX moves are the same layout (ir_operand_shape's XMM load and store groups).
        // Without them every VEX.128 copy kept its lea'd base: a 24-byte argument copied as
        // 16 + 8 went `lea rax,[rsp]; vmovdqu [rax],xmm0` where gcc writes `movups
        // %xmm0,(%rsp)`, and the callee's loads, through a lea'd base too, no longer matched
        // the stores by rsp and displacement (vec3_forward 550 us against 465 with qword
        // copies, which this fold did reach; the stalls were loads waiting, none blocked).
        static const bool foldVex = kLeaFoldVexMoves.asBool();
        if (!foldVex && isVexMove(m.op)) return false;
        VReg other = NO_REG;
        switch (m.op) {
            case Op::MOV_RM: case Op::MOVX_RM: case Op::MOVSD_RM: case Op::MOVSS_RM:
            case Op::VMOVSD_RM: case Op::VMOVSS_RM: case Op::VMOVDQU_RM:
            case Op::VMOVUPD_RM: case Op::VMOVUPS_RM:
                break;
            case Op::MOV_MR: case Op::MOVSD_MR: case Op::MOVSS_MR:
            case Op::VMOVSD_MR: case Op::VMOVSS_MR: case Op::VMOVDQU_MR:
            case Op::VMOVUPD_MR: case Op::VMOVUPS_MR:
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
            // The function's stack slots: RSP-based, or in a framed function RBP-based
            // (the bases rule above). A framed function's own `lea rbp,[rsp+C]` sets the
            // frame pointer and is never an address to fold.
            const bool rbpBase = framed && B == RBP;
            if (B != RSP && !rbpBase) continue;
            if (framed && P == RBP) continue;
            // Walk to P's death, collecting its uses. `dead` stays false when the walk
            // meets something it cannot account for, or the block ends with P live.
            uses.clear();
            bool dead = false;
            bool waitsForLowering = false;   // a MEM_COPY / MEM_ZERO address reads P
            bool baseMoved = false;          // RSP written since the lea (the epilogue's add)
            bool afterLoweredCall = false;   // a lowered call since the lea, which may have written P
            const char* stop = "block end with the address live";
            size_t stopAt = instrs.size();
            for (size_t k = i + 1; k < instrs.size(); ++k) {
                const Instruction& in = instrs[k];
                if (in.op == OpRegistry::NOP) continue;
                stopAt = k;
                if (in.op == Op::ASM_BLOCK) { stop = "an ASM_BLOCK"; break; }   // reads not in its operands
                RegAddr rebased;
                // After a lowered call P holds the lea's address only if the call kept it, which
                // nothing here records: a read of P is the call's value as far as this can tell
                // (the pointer `operator []` returns in RAX, folded as [rsp + C], read the zeroed
                // temporary there instead).
                if (afterLoweredCall && (foldInto(in, P, *la, rebased) || readsGpr(in, P))) {
                    stop = "a read after a lowered call, which may have written it";
                    break;
                }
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
                    CFG_DEBUG_PRINT("LeaBaseFold", "%s: lea %s,[%s%+d] meets a call at %zu: clobbers %d, defines %d (%s)\n",
                        fn.name.c_str(), x64::gprName(static_cast<int8_t>(hwIndex(P))),
                        x64::gprName(static_cast<int8_t>(hwIndex(B))), (int)la->disp, k,
                        InstrAccess::callClobbersGprReg(in, P) ? 1 : 0, InstrAccess::getGprDef(in) == P ? 1 : 0,
                        renderInstr(in).c_str());
                    if (InstrAccess::callClobbersGprReg(in, P)) { dead = true; break; }
                    continue;                                        // the callee preserves P
                }
                // A lowered call has lost the callee's clobber mask and its return register, so
                // whether it wrote a caller-saved P is unknown: the allocator may have kept P
                // live across it, or the call may have returned its value there. The walk goes
                // on to find where P is set again, refusing any read of it before that.
                if (in.op == Op::CALL_R) {
                    if (x64::isCallerSaved(static_cast<int8_t>(hwIndex(P)))) afterLoweredCall = true;
                    continue;
                }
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
                CFG_DEBUG_PRINT("LeaBaseFold", "%s: lea %s,[%s%+d] waits for MEM_COPY / MEM_ZERO lowering\n",
                    fn.name.c_str(), x64::gprName(static_cast<int8_t>(hwIndex(P))),
                    x64::gprName(static_cast<int8_t>(hwIndex(B))), (int)la->disp);
                continue;
            }
            if (!dead || uses.empty()) {
                CFG_DEBUG_PRINT("LeaBaseFold", "%s: kept lea %s,[%s%+d] (%zu uses): %s at %zu (%s)\n",
                    fn.name.c_str(), x64::gprName(static_cast<int8_t>(hwIndex(P))),
                    x64::gprName(static_cast<int8_t>(hwIndex(B))), (int)la->disp,
                    uses.size(), dead ? "no use" : stop, stopAt,
                    stopAt < instrs.size() ? renderInstr(instrs[stopAt]).c_str() : "-");
                continue;
            }
            if (rbpBase) {
                bool local = false;
                for (const auto& [k, rebased] : uses) local = local || rebased.disp < 0;
                if (local) {
                    CFG_DEBUG_PRINT("LeaBaseFold", "%s: kept lea %s,[rbp%+d]: it addresses a local, "
                        "whose validity the uninit-slot verifier reads from this lea\n",
                        fn.name.c_str(), x64::gprName(static_cast<int8_t>(hwIndex(P))), (int)la->disp);
                    continue;
                }
            }
            for (const auto& [k, rebased] : uses) setMemOperand(instrs[k], rebased);
            lea = Instr::nop();
            ++folded;
            // `la` points into `leaAddr`, a copy, so it still names the lea's
            // displacement now that the lea itself is a NOP.
            CFG_DEBUG_PRINT("LeaBaseFold", "%s: dropped lea %s,[%s%+d] into %zu mem ops\n",
                fn.name.c_str(), x64::gprName(static_cast<int8_t>(hwIndex(P))),
                x64::gprName(static_cast<int8_t>(hwIndex(B))), (int)la->disp, uses.size());
        }
    }
    return folded;
}
