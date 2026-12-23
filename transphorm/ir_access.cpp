#include <transphorm/ir_access.h>

#include <inphorm/encode_dispatch.h>   // reachesHighVecRegs, needsEvex: vecOperandBelow16, encodableWithItsRegisters
#include <inphorm/encoder_instruction.h>   // kEvexZeroing: isMergeMasked
#include <inphorm/instr_table.h>
#include <inphorm/mem_access.h>   // isMemStore: isMergeMasked
#include <inphorm/operand_constraints.h>
#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg.h>        // isVecWidth: definesVector
#include <inphorm/x64_regs.h>

#include <platphorm/flag_registry.h>   // Flag: kClobberMaskDebug

#include <transphorm/callable_registry.h>
#include <transphorm/ir_core.h>                   // AsmBlockPayload
#include <transphorm/ir_operand_shape.h>
#include <transphorm/op_registry.h>               // OpRegistry::MEM_COPY / MEM_ZERO
#include <transphorm/phorm_flags.h>              // kIpaClobber, classifyCopyTier / classifyZeroTier
#include <transphorm/type_info.h>                 // TypeInfo::ConstPointer (stackAllocType)

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>


// =========================================================================
// Def extraction
// =========================================================================

VReg InstrAccess::getDef(const Instruction& instr) {
    // Ops where rd is actually a USE (base address or value to drop)
    if (isRdUse(instr.op))
        return NO_REG;

    // Ops that don't define any register
    if (isNoDef(instr.op))
        return NO_REG;

    // CALL/CALL_INDIRECT/CLOSURE_CALL define callResult, not rd
    if (isCallOp(instr.op)) {
        return instr.callResult;
    }

    // POP_R defines rd
    if (instr.op == Op::POP_R) return instr.rd;

    // PHI defines rd (the per-predecessor inputs in callArgs are uses,
    // handled in getUses below).
    if (instr.op == OpRegistry::PHI) return instr.rd;

    return instr.rd;
}

// =========================================================================
// Copy-chain tracing
// =========================================================================

size_t InstrAccess::firstTerminatorPos(const std::vector<Instruction>& ins) {
    size_t first = ins.size();
    for (size_t i = ins.size(); i > 0; --i) {
        if (isBlockTerminator(ins[i - 1].op)) first = i - 1;
    }
    return first;
}

TypeInfo::ConstPointer InstrAccess::stackAllocType(const Instruction& in) {
    if (in.op != OpRegistry::STACK_ALLOC) return nullptr;
    return in.callArgTypes.empty() ? nullptr : in.callArgTypes[0];
}

VReg InstrAccess::copySource(const Instruction& instr) {
    if ((instr.op == Op::MOV_RR || instr.op == Op::COPY) && instr.rs1 != NO_REG &&
        instr.rs2 == NO_REG)
        return instr.rs1;
    return NO_REG;
}

VReg InstrAccess::virtualCopySource(const Instruction& instr) {
    const VReg s = copySource(instr);
    return x64::isVirtualReg(s) ? s : NO_REG;
}

bool InstrAccess::isUnboundFpZero(const Instruction& instr) {
    return (instr.op == Op::XORPS_RR || instr.op == Op::VXORPS_ZERO_RR) && instr.rs1 == NO_REG;
}

VReg InstrAccess::valueCopySource(const Function& fn, const Instruction& instr) {
    if (instr.rs1 == NO_REG || instr.rs2 != NO_REG) return NO_REG;
    if (x64::isPhysicalIndex(instr.rd) || x64::isPhysicalIndex(instr.rs1)) return NO_REG;
    // The class rule binds a COPY as much as a MOV_RR: a COPY can cross a class change
    // too -- ElimRedundantExt rewrites a redundant `movsxd v247:u8, v246:i4` into one --
    // and two names of different classes sharing a register is exactly what a narrow
    // reload breaks. Exempting COPY would let the colourer give an `int` loop counter
    // and its `size_t` widening one register while both are live.
    const Function::VRegType a = fn.typeOf(instr.rd);
    const Function::VRegType b = fn.typeOf(instr.rs1);
    // An FP register move of a scalar is a value copy as well: IRGen moves an FP op's left
    // operand into the result first (`movsd t, a ; subsd r, t, b`), and left standing, every
    // such copy whose source stays live becomes a `movapd` in the loop. Both sides XMM of one
    // known class, the move's own width (a fresh SSA def has no upper lanes to merge into).
    if (instr.op == Op::MOVSD_RR || instr.op == Op::MOVSS_RR) {
        const uint8_t w = instr.op == Op::MOVSD_RR ? 8 : 4;
        if (!a.xmm || !b.xmm || !a.known || !b.known || a.bytes != w || b.bytes != w) return NO_REG;
        return instr.rs1;
    }
    if (instr.op != Op::COPY && (instr.op != Op::MOV_RR || instr.size != 8)) return NO_REG;
    if (instr.op == Op::COPY) {   // refused only for a KNOWN class change
        if (a.known && b.known && (a.bytes != b.bytes || a.isSigned != b.isSigned)) return NO_REG;
        return instr.rs1;
    }
    if (!a.known || !b.known) return NO_REG;   // unknown width
    if (a.bytes != b.bytes || a.isSigned != b.isSigned) return NO_REG;
    return instr.rs1;
}

VReg InstrAccess::moveSource(const Instruction& instr) {
    if (isRegToRegMove(instr.op) && instr.rs1 != NO_REG && instr.rs2 == NO_REG)
        return instr.rs1;
    return NO_REG;
}

uint32_t InstrAccess::extendSignature(uint32_t acc, const Instruction& instr) {
    // `+ 1` so a zero-width unsigned widen still perturbs the accumulator: a
    // signature that could come out equal to "no widening at all" would let a
    // widened value compare equal to the narrow one it came from, which is the
    // single thing this signature exists to prevent.
    return acc * 31u + (static_cast<uint32_t>(instr.size) << 1) +
           (instr.hasFlag(FLAG_SIGNED) ? 1u : 0u) + 1u;
}

// =========================================================================
// Use extraction
// =========================================================================

void InstrAccess::getUses(const Instruction& instr, VRegList& uses) {
    forEachUseSlot(instr, [&](VReg v) { uses.push_back(v); });
}

// XMM def classifier, through isRdFP for completeness: every op that writes an
// XMM register has an XMM rd by its shape or by its register (the same invariant
// reg_alloc's `!isRdFP()` gate and the emitter rely on), so it covers ALL forms
// without per-op enumeration — including the easily-missed load-fused immediates
// (ADDSD_RM/MULSD_RM: `xd = xs1 OP (double)const`), SQRTSD_RR, and the
// packed/AVX ops. An enumerated list that misses one leaves the XMM copy-prop
// arm with a stale equivalence across the op. Excluded: FP STORES (MOVSD/SS_MR,
// MOVAPD/SS_MR — rd is the GPR base and a use) and no-def ops (UCOMIS* — flags
// only). isRdUse/isNoDef are belt-and-suspenders against a misclassified store.
VReg InstrAccess::getXmmDef(const Instruction& instr) {
    // A CALL defines callResult, not rd (so isRdFP() is false); when that result is FP it names
    // XMM<d> -- getGprDef's other half. Without it a call's FP result was a def of neither file,
    // and a physical liveness built on these two saw the register survive the call: under
    // ipa-clobber, where a callee's mask may spare it, the verifier reported a value as read
    // across a call that had just redefined it.
    if (isCallOp(instr.op)) return instr.isResultFP() ? instr.callResult : NO_REG;
    if (!instr.isRdFP()) return NO_REG;
    if (isRdUse(instr.op)) return NO_REG;   // FP store: rd is the GPR base
    if (isNoDef(instr.op)) return NO_REG;
    return instr.rd;
}

bool InstrAccess::definesVector(const Instruction& instr) {
    // A zeroing has no lanes of work, and the VEX form is stamped 16 bytes even in scalar
    // code (Instr::fp_zero): a scalar FP loop clearing a register would read as a vector one.
    return getXmmDef(instr) != NO_REG && isVecWidth(instr.size) && !isUnboundFpZero(instr);
}

// GPR def classifier -- the mirror of getXmmDef. See the header for why a raw
// `getDef(instr) == <some GPR>` is wrong.
VReg InstrAccess::getGprDef(const Instruction& instr) {
    if (instr.isRdFP()) return NO_REG;                    // XMM def, not GPR
    const VReg d = getDef(instr);
    if (d == NO_REG) return NO_REG;
    // A CALL defines callResult; when that result is FP it names XMM<d>.
    if (isCallOp(instr.op) && instr.isResultFP())
        return NO_REG;
    // A mask def (KMOVQ k, ...) is no GPR's: read as one, k1 would kill RCX's liveness.
    if (!isCallOp(instr.op) && opshape::rdCls(instr.core()) == RegCls::Mask) return NO_REG;
    return d;
}

VReg InstrAccess::getMaskDef(const Instruction& instr) {
    if (isCallOp(instr.op) || isRdUse(instr.op) || isNoDef(instr.op)) return NO_REG;
    return opshape::rdCls(instr.core()) == RegCls::Mask ? instr.rd : NO_REG;
}

bool InstrAccess::touchesGprReg(const Instruction& in, VReg r, VRegList& scratch) {
    if (!in.isRdFP() && getDef(in) == r) return true;
    // getUses names every operand register whatever its class, and XMM<r> has r's index: a
    // use counts as the GPR's only where it is not one of the instruction's XMM uses.
    scratch.clear();
    getUses(in, scratch);
    const size_t all = scratch.size();
    getXmmUses(in, scratch);
    size_t named = 0, asXmm = 0;
    for (size_t j = 0; j < scratch.size(); ++j)
        if (scratch[j] == r) ++(j < all ? named : asXmm);
    if (named > asXmm) return true;
    const inphorm::ImplicitOperands io = inphorm::implicitOperands(in.core());
    return io.defs.contains(r) || io.uses.contains(r);
}

// XMM use classifier -- reads inphorm's per-op `implicit_xmm_uses`
// column (operand-slot bitmask : bit 0 = rs1 is XMM use, bit 1 = rs2
// is XMM use, bit 2 = rs3), and pushes the actual vreg from each flagged
// operand slot. Keep
// `getXmmDef`'s coverage in sync with the table column.
//
// COPY is the one runtime-dependent case the table can't statically
// encode -- COPY's rs1 is XMM only when the COPY is FP-typed
// (instr.isRdFP()). Handle inline.
void InstrAccess::getAllUses(const Instruction& instr, VRegList& uses) {
    getUses(instr, uses);
    getXmmUses(instr, uses);
}

void InstrAccess::getXmmUses(const Instruction& instr, VRegList& uses) {
    auto push = [&](VReg r) { if (r != NO_REG) uses.push_back(r); };
    if (instr.op == Op::COPY) {
        if (instr.isRdFP()) push(instr.rs1);
        return;
    }
    // A SPILL's class is per instruction too (its rs1's file, isRsFP), and
    // the table cannot know it: an XMM spill's source read as a GPR (xmm10 as r10) to every
    // classifier built on this one -- copy elimination's scratch liveness among them.
    if (instr.op == OpRegistry::SPILL) {
        if (instr.isRsFP()) push(instr.rs1);
        return;
    }
    const uint8_t mask = inphorm::implicitOperands(instr.op).xmmUseSlots;
    if (mask & 0b001) push(instr.rs1);
    if (mask & 0b010) push(instr.rs2);
    if (mask & 0b100) push(instr.rs3);
    // ASM_BLOCK's named input + clobber physregs are surfaced in
    // `callArgs`, so they're visible to liveness + copy_elim_ssa + peephole
    // as use-sites that prevent the marshal COPYs from being killed. This
    // XMM-specific reader must read them too, or peephole's XMM Phase B
    // misses the asm's XMM uses and nopifies a leg of a marshal cycle-break.
    // `xmmArgMask` tells which callArgs positions are XMM-class.
    //
    // A CALL's FP arguments are the same kind of read: without them an XMM
    // liveness built on this reader cannot see a call consume its XMM
    // parameter registers. Under SysV the allocator seats a long-lived double
    // directly in an argument register (a loop-carried value in XMM1, read by
    // a call three blocks on), so peephole's end-of-block sweep would find
    // XMM1 dead-out and delete the copy that set it. On Win64 the marshal
    // copies sit in the call's own block, where peephole marks them read by
    // hand.
    if (instr.op == Op::ASM_BLOCK || isCallOp(instr.op)) {
        for (size_t i = 0; i < instr.callArgs.size(); ++i) {
            if (((instr.xmmArgMask >> i) & 1u) != 0) push(instr.callArgs[i]);
        }
    }
}

// The callee whose computed clobber masks apply to call `in` (a direct CALL under ipa-clobber
// with a computed mask), or null for the ABI's conservative answer.
static const Function* maskedCallee(const Instruction& in) {
    static const bool ipaClobber = kIpaClobber.asBool();
    if (!ipaClobber || in.op != OpRegistry::CALL) return nullptr;
    return InstrAccess::clobberMaskCallee(in.callTarget);
}

bool InstrAccess::callClobbersGprReg(const Instruction& in, VReg P) {
    if (!x64::isPhysicalIndex(P)) return false;
    if (x64::isPhysicalMask(P)) throw std::logic_error("callClobbersGprReg: asked of a mask register");
    if (!x64::isCallerSaved(static_cast<int8_t>(hwIndex(P)))) return false;
    const Function* callee = maskedCallee(in);
    if (!callee) return true;
    return callee->clobberMask.contains(physGpr(hwIndex(P)));
}

bool InstrAccess::callClobbersXmmReg(const Instruction& in, VReg P) {
    if (!x64::isPhysicalIndex(P)) return false;
    if (x64::isPhysicalMask(P)) throw std::logic_error("callClobbersXmmReg: asked of a mask register");
    if (x64::isXmmCalleeSaved(static_cast<int8_t>(hwIndex(P)))) return false;
    const Function* callee = maskedCallee(in);
    if (!callee) return true;
    return callee->clobberMask.contains(physVec(hwIndex(P)));
}

bool InstrAccess::callClobbersMaskReg(const Instruction& in, VReg P) {
    if (!x64::isPhysicalMask(P)) return false;
    const Function* callee = maskedCallee(in);   // every k register is caller-saved
    if (!callee) return true;
    return callee->clobberMask.contains(P);
}

PhysRegSet InstrAccess::callSiteClobbers(const Instruction& in) {
    PhysRegSet s;
    x64::kCallerSavedRegs.forEach([&](VReg r) {
        const bool clobbered = x64::isPhysicalMask(r) ? callClobbersMaskReg(in, r)
                             : x64::isPhysicalXmm(r)  ? callClobbersXmmReg(in, r)
                                                      : callClobbersGprReg(in, r);
        if (clobbered) s.add(r);
    });
    return s;
}

PhysRegSet InstrAccess::siteWrittenPhysRegs(const Instruction& instr, const Function& fn) {
    const PhysRegSet written = writtenPhysRegs(instr, fn);
    if (!isFullClobberCall(instr.op)) return written;
    return (written - inphorm::implicitDefs(instr.core())) | callSiteClobbers(instr);
}

static thread_local const std::vector<const Function*>* t_maskCallees = nullptr;

const std::vector<const Function*>* InstrAccess::setMaskCallees(const std::vector<const Function*>* sorted) {
    const std::vector<const Function*>* prev = t_maskCallees;
    t_maskCallees = sorted;
    return prev;
}

static Flag kClobberMaskDebug{"clobber-mask-debug", FlagTier::Debug, CacheImpact::RuntimeOnly, false,
    "trace each callee whose clobber mask a call does not use, with the reason (charging, unlinked, not computed, outside this compile)"};

// One line per refusal, to be counted by reason: `module.callee: why`.
static const Function* noClobberMask(const CallableInfo* ct, const char* why) {
    static const bool on = kClobberMaskDebug.asBool();
    if (on)
        std::fprintf(stderr, "[ClobberMask] %s.%s: %s\n", ct ? ct->module.c_str() : "?",
                     ct ? ct->mangledName.c_str() : "<no callable>", why);
    return nullptr;
}

const Function* InstrAccess::clobberMaskCallee(const CallableInfo* ct) {
    if (opaqueChargingCallee(ct)) return noClobberMask(ct, "opaque charging callee");   // the ABI set
    const Function* callee = linkedFunction(ct);
    if (!callee) return noClobberMask(ct, "no linked body");
    if (!callee->clobberMaskComputed) return noClobberMask(ct, "mask not computed");
    if (t_maskCallees && !std::binary_search(t_maskCallees->begin(), t_maskCallees->end(), callee))
        return noClobberMask(ct, "outside this compile's mask set");
    return callee;
}

PhysRegSet InstrAccess::asmWrittenRegs(const Instruction& instr, const Function& fn) {
    const AsmBlockPayload* pl = fn.asmPayloadOf(instr);
    // Every mask register too (clobbersMaskFile): a block names the k registers it writes, but
    // the whole file is taken as clobbered (conservative, and no loop yet holds a k across one).
    return pl ? pl->written() | x64::kCallerSavedRegs.onlyFile(RegCls::Mask) : PhysRegSet{};
}

PhysRegSet InstrAccess::writtenPhysRegs(const Instruction& instr, const Function& fn) {
    PhysRegSet s = inphorm::implicitDefs(instr.core()) | asmWrittenRegs(instr, fn);
    for (VReg d : {getDef(instr), getXmmDef(instr)})
        if (x64::isPhysicalReg(d) || x64::isPhysicalXmm(d) || x64::isPhysicalMask(d)) s.add(d);
    if (getsStackProbe(instr)) s |= stackProbeWrites();
    return s;
}

bool InstrAccess::getsStackProbe(const Instruction& instr) {
    return instr.op == Op::SUB_RI && instr.rd == physGpr(x64::RSP) && instr.imm > kStackProbePage;
}

PhysRegSet InstrAccess::stackProbeWrites() {
    return PhysRegSet{physGpr(x64::RAX), physGpr(x64::R11)};
}

VReg InstrAccess::firstVirtualReg(const Function& fn, const Instruction*& outInstr) {
    outInstr = nullptr;
    VRegList uses;
    for (const auto& block : fn.blocks) {
        if (!block) continue;
        for (const auto& instr : block->instructions) {
            VReg d = getDef(instr);
            if (x64::isVirtualReg(d)) { outInstr = &instr; return d; }
            uses.clear();
            getUses(instr, uses);
            for (VReg u : uses)
                if (x64::isVirtualReg(u)) { outInstr = &instr; return u; }
        }
    }
    return NO_REG;
}

// =========================================================================
// Implicit register clobbers
// =========================================================================

bool InstrAccess::isFullClobberCall(Op op) {
    return desc(op).is_full_clobber_call;
}

bool InstrAccess::clobbersMaskFile(Op op) {
    return isFullClobberCall(op) || op == Op::ASM_BLOCK;
}

bool InstrAccess::isMergeMasked(const Instruction& instr) {
    // A select by a k register reads rs1 as an operand of its own (EVEX.vvvv) and writes every
    // lane: nothing of rd's is kept, so it is a plain three-operand op.
    const bool select = instr.op == Op::VBLENDMPD_RR || instr.op == Op::VBLENDMPS_RR ||
                        instr.op == Op::VPBLENDMQ_RR || instr.op == Op::VPBLENDMD_RR ||
                        instr.op == Op::VPBLENDMB_RR;
    // Nor a compress: its lanes move, so rs1 is no pass-through (the compiler zeroes the rest).
    if (instr.op == Op::VPCOMPRESSD_RR || instr.op == Op::VPCOMPRESSQ_RR) return false;
    // Nor a gather: its mask is its own operand (the lanes it loads), and a lane it leaves keeps
    // whatever rd held, as an AVX2 gather's does (no rs1 to pass through).
    return instr.mask != NO_REG && !(instr.evexBits & kEvexZeroing) && !isMemStore(instr.op) && !select &&
           !isVecGatherK(instr.op);
}

bool InstrAccess::clobbersYmmUpperHalves(const Function* fn, const Instruction& instr) {
    const Op op = instr.op;
    if (isFullClobberCall(op) || op == Op::VZEROUPPER) return true;
    if (const AsmBlockPayload* pl = fn ? fn->asmPayloadOf(instr) : nullptr)
        return std::any_of(pl->instructions.begin(), pl->instructions.end(),
                           [](const EncoderInstruction& e) { return e.op == Op::VZEROUPPER; });
    const size_t bytes = static_cast<size_t>(instr.imm);
    if (op == OpRegistry::MEM_COPY) return classifyCopyTier(bytes) == CopyTier::Ymm;
    if (op == OpRegistry::MEM_ZERO) return classifyZeroTier(bytes) == ZeroTier::Ymm;
    return false;
}

InstrAccess::UpperHalves InstrAccess::asmUpperHalves(const AsmBlockPayload& pl) {
    UpperHalves state = UpperHalves::Untouched;
    for (const EncoderInstruction& e : pl.instructions) {
        if (e.op == Op::VZEROUPPER) state = UpperHalves::Cleaned;
        else if (opshape::rdIsXmm(e) && widerThanXmm(e.size)) state = UpperHalves::Dirtied;
    }
    return state;
}

bool InstrAccess::clobbersCallerSavedVectors(const Instruction& in) {
    const PhysRegSet callerVec = x64::kCallerSavedRegs.onlyFile(RegCls::Vec);
    return (inphorm::implicitDefs(in.core()) & callerVec) == callerVec;
}

bool InstrAccess::isFrameManagement(const Instruction& in) {
    // The FRAMED prologue counts too: `push rbp ; sub rsp,N ; lea rbp,[rsp+N]`.
    // Recognizing only the RSP adjust would stop tail-recursion's prologue
    // scan at instruction 0 (`push rbp`), leaving the whole prologue inside
    // the loop it builds -- so every back edge would push RBP again and walk
    // the frame down the stack.
    return in.op == OpRegistry::ALLOC_LOCALS ||
           in.op == OpRegistry::STACK_ALLOC ||
           in.op == Op::PUSH_R ||
           in.op == Op::POP_R ||
           (in.op == Op::LEA_R && in.rd == physGpr(x64::RBP)) ||
           ((in.op == Op::SUB_RI || in.op == Op::ADD_RI) && in.rd == physGpr(x64::RSP));
}

// The opcode -> per-operand register constraint surface is in
// `inphorm/operand_constraints.h` (its data is in `kInstrTable`). The
// SHL_RR/SHR_RR/etc. runtime adjustment ("rs1 != RCX adds RCX to GPR
// defs") is in `inphorm::implicitOperands(const EncoderInstruction&)`.

// =========================================================================
// Side effect classification
// =========================================================================

bool InstrAccess::hasSideEffects(Op op) {
    return desc(op).has_side_effects || desc(op).may_trap;
}

bool InstrAccess::isPure(Op op) {
    return desc(op).is_pure;
}

bool InstrAccess::isCompareOnly(Op op) {
    switch (op) {
        case Op::CMP_RR: case Op::CMP_RI: case Op::CMP_RM: case Op::CMP_MI: case Op::CMP_MR:
        case Op::TEST_RR: case Op::TEST_RI: case Op::TEST_RM:
        case Op::BT_RR:
            return true;
        default:
            return false;
    }
}

bool InstrAccess::isFpCompareOnly(Op op) {
    switch (op) {
        case Op::UCOMISD_RR: case Op::UCOMISS_RR: case Op::VUCOMISD_RR: case Op::VUCOMISS_RR:
            return true;
        default:
            return false;
    }
}

bool InstrAccess::isIntAddLink(const Instruction& in) {
    if (in.op != Op::ADD_RI && in.op != Op::ADD_RR && in.op != Op::SUB_RI) return false;
    if (in.op == Op::SUB_RI && in.imm == INT64_MIN) return false;
    if (in.isRdFP() || in.isRsFP()) return false;
    return true;
}

bool InstrAccess::isLeaScale(int64_t v) { return v == 1 || v == 2 || v == 4 || v == 8; }

bool InstrAccess::isIntAddLeaLink(const Instruction& in) {
    if (in.op != Op::LEA_R) return false;
    const MemOperand addr = memOperand(in);
    const RegAddr* r = std::get_if<RegAddr>(&addr);
    if (!r) return false;
    if (in.isRdFP() || in.isRsFP()) return false;
    if (in.rd == NO_REG || !x64::isVirtualReg(in.rd)) return false;
    if (r->base == NO_REG) return false;
    if (r->index != NO_REG && r->scale != 0 && !isLeaScale(r->scale)) return false;
    return true;
}

// =========================================================================
// Utility
// =========================================================================

bool InstrAccess::isFullWidthMovRR(const Instruction& instr) {
    return instr.op == Op::MOV_RR && (instr.size == 0 || instr.size == 8);
}

std::optional<int32_t> InstrAccess::leaDisplacement(const Instruction& instr) {
    int64_t d = 0;
    switch (instr.op) {
        case Op::INC_R: return 1;
        case Op::DEC_R: return -1;
        case Op::ADD_RI: d = instr.imm; break;
        case Op::SUB_RI: d = -instr.imm; break;
        default: return std::nullopt;
    }
    if (d < INT32_MIN || d > INT32_MAX) return std::nullopt;
    return static_cast<int32_t>(d);
}

int64_t InstrAccess::wrapToWidth(uint64_t v, uint8_t size) {
    if (size == 0 || size >= 8) return static_cast<int64_t>(v);   // 0: a full-width op
    const int shift = 64 - 8 * size;
    return static_cast<int64_t>(v << shift) >> shift;
}

// =========================================================================
// Private helpers
// =========================================================================

// The three classifiers are per-op columns in kInstrTable (`is_rd_use`,
// `is_no_def`, `mem_base_pos`). These wrappers stay as thin one-line
// accessors because (a) callers reach the predicates through the InstrAccess
// surface they already include and (b) `MemBasePos` is the same enum the
// table exposes from inphorm/instr_table.h.
bool InstrAccess::isXmmVirtual(VReg reg, const Function* fn) {
    return fn && fn->isXmm(reg);
}

bool InstrAccess::isGprVirtual(VReg reg, const Function* fn) {
    return x64::isVirtualReg(reg) && !isXmmVirtual(reg, fn) && !isMaskVirtual(reg, fn);
}

bool InstrAccess::isMaskVirtual(VReg reg, const Function* fn) {
    return fn && fn->isMask(reg);
}

bool InstrAccess::vecOperandBelow16(const Instruction& in, VReg v, const Function& fn) {
    if (!x64::isVirtualReg(v)) return false;
    const Function::VRegType t = fn.typeOf(v);
    if (!t.xmm) return false;
    return !t.known || !reachesHighVecRegs(in.core());
}

bool InstrAccess::encodableWithItsRegisters(const Instruction& in) {
    return !needsEvex(opAndWidthOf(in.core())) || reachesHighVecRegs(in.core());
}

void InstrAccess::vecValuesBelow16(const Instruction& in, const Function& fn, VRegList& out) {
    VRegList operands;
    getXmmUses(in, operands);
    const VReg d = getXmmDef(in);
    if (d != NO_REG) operands.push_back(d);
    // A call's vector arguments by their own class: getXmmUses reads them through xmmArgMask,
    // which RegRewrite and CC lowering set AFTER the colours are chosen, so a value whose only
    // use is a SysV call argument (passed in its register, no marshal copy) went unseen and
    // took xmm16. vecOperandBelow16 drops the GPR ones; a repeat is harmless.
    // A PHI's inputs (callArgs) are the value it merges, so they hold to the same rule: getXmmUses
    // does not list them, and a value of unknown width whose only use is a PHI input must still
    // be kept below 16.
    if (isCallOp(in.op) || in.op == OpRegistry::PHI)
        for (VReg a : in.callArgs) operands.push_back(a);
    for (VReg v : operands)
        if (vecOperandBelow16(in, v, fn)) out.push_back(v);
}

void InstrAccess::flagEffects(const Instruction& in, const Function& fn,
                              uint16_t& uses, uint16_t& defs) {
    if (in.op != Op::ASM_BLOCK) {
        const InstrDesc& d = desc(in.op);
        uses = d.opcode_flag_uses;
        defs = d.opcode_flag_defs;
        return;
    }
    const AsmBlockPayload* pl = fn.asmPayloadOf(in);
    if (!pl) throw std::logic_error("flagEffects: ASM_BLOCK in '" + std::string(fn.name.c_str()) +
                                    "' has no payload");
    // Straight-line: a flag is read from outside when an instruction reads it before
    // any earlier one wrote it, and written when any instruction writes it. With a
    // label or a jump inside, a write may be skipped, so every incoming flag counts as
    // read: no scan may call them dead at the block.
    uses = 0;
    defs = 0;
    bool controlFlow = false;
    for (const EncoderInstruction& e : pl->instructions) {
        if (e.op == Op::ASM_LABEL_DEF) { controlFlow = true; continue; }
        if (isJumpOp(e.op)) controlFlow = true;
        const InstrDesc& d = desc(e.op);
        uses = static_cast<uint16_t>(uses | (d.opcode_flag_uses & ~defs));
        defs = static_cast<uint16_t>(defs | d.opcode_flag_defs);
    }
    if (controlFlow) uses = rflag::ALL;
    // A flags clobber the author declared, with no instruction that writes them.
    if (pl->clobberFlags && defs == 0) defs = rflag::ALL;
}

uint16_t InstrAccess::flagDefs(const Instruction& in, const Function& fn) {
    uint16_t uses = 0;
    uint16_t defs = 0;
    flagEffects(in, fn, uses, defs);
    return defs;
}

uint16_t InstrAccess::flagUses(const Instruction& in, const Function& fn) {
    uint16_t uses = 0;
    uint16_t defs = 0;
    flagEffects(in, fn, uses, defs);
    return uses;
}

bool InstrAccess::writesFlag(const Instruction& in, const Function& fn, uint16_t mask) {
    return (flagDefs(in, fn) & mask) != 0;
}

bool InstrAccess::readsFlag(const Instruction& in, const Function& fn, uint16_t mask) {
    return (flagUses(in, fn) & mask) != 0;
}

bool InstrAccess::asmBlockIsPure(const AsmBlockPayload& pl, const char** why) {
    auto no = [&](const char* w) { if (why) *why = w; return false; };
    // PIN MODE declares a contract about the marshal COPYs around the block, policed by
    // a post-copy-elim verifier; replacing or removing the block defeats it.
    if (pl.isPinMode) return no("pin mode");
    if (!pl.memReadRanges.empty() || !pl.memWriteRanges.empty())
        return no("declares a memory range");
    if (pl.clobbersMemory) return no("clobbers memory");
    if (pl.instructions.empty()) return no("empty instruction list");
    for (const EncoderInstruction& e : pl.instructions) {
        // Memory-ness is in the OPCODE (the `*_RM` / store families); the aggregate ops
        // declare no base position, so both questions are asked.
        if (accessesMemory(e.op) || isAggregateMemOp(e.op)) return no("touches memory");
        if (!isPure(e.op)) return no("an instruction is not pure");
    }
    if (why) *why = nullptr;
    return true;
}

// Per flag, not per instruction: `inc` writes ZF/SF/OF/PF and keeps CF, so in
// `cmp a, b ; inc c ; jb` the jb still reads the cmp's carry. Treating the inc as
// the end of the cmp's flags called them dead there.
InstrAccess::FlagFate InstrAccess::flagFateFrom(const InstrVec& ins, size_t from,
                                               const Function& fn) {
    uint16_t pending = rflag::ALL;
    for (size_t j = from; j < ins.size(); ++j) {
        uint16_t uses = 0;
        uint16_t defs = 0;
        flagEffects(ins[j], fn, uses, defs);
        if (uses & pending) return FlagFate::Read;
        pending = static_cast<uint16_t>(pending & ~defs);
        if (pending == 0) return FlagFate::Overwritten;
    }
    return FlagFate::ReachesEnd;
}

bool InstrAccess::flagsDeadAfterInBlock(const InstrVec& ins, size_t at, const Function& fn) {
    // Ran off the block: assume live across the edge.
    return flagFateFrom(ins, at + 1, fn) == FlagFate::Overwritten;
}

bool InstrAccess::isPreemptCheck(const Instruction& in) {
    // Either form: the CALL the compiler places and costs, or the PREEMPT_CHECK op it becomes
    // just before register allocation under actor-inline-charge.
    return in.op == OpRegistry::PREEMPT_CHECK ||
           (in.op == OpRegistry::CALL && in.callTarget && in.callTarget->name == ISYM("__check_preempt"));
}

bool InstrAccess::isSuspendBookkeeping(const Instruction& in) {
    return in.op == OpRegistry::CALL && in.callTarget &&
           (in.callTarget->name == ISYM("__actor_set_suspend") ||
            in.callTarget->name == ISYM("__coro_set_suspend"));
}

bool InstrAccess::isGprAluRegReg(Op op) {
    switch (op) {
        case Op::ADD_RR: case Op::SUB_RR: case Op::IMUL_RR:
        case Op::AND_RR: case Op::OR_RR:  case Op::XOR_RR:
        // CMP_RR and TEST_RR are no-def flag-only writers. The fold shape is
        // otherwise identical (a single-use MOV_RM feeding one of the two
        // register operands), and aluRRtoRM emits CMP_RM / TEST_RM.
        case Op::CMP_RR: case Op::TEST_RR:
            return true;
        default: return false;
    }
}

bool InstrAccess::isCommutativeGprAlu(Op op) {
    return op == Op::ADD_RR || op == Op::IMUL_RR ||
           op == Op::AND_RR || op == Op::OR_RR || op == Op::XOR_RR ||
           // CMP_RR is commutative for the EQ/NE flag (ZF), but the signed flags
           // (SF/OF) DO flip on an operand swap, so a swapped fold would
           // silently miscompile a downstream signed Jcc. Treated as
           // NON-commutative: fold only the load feeding rs2, preserving operand
           // order. TEST_RR is truly commutative (a & b sets the same flags as
           // b & a).
           op == Op::TEST_RR;
}

Op InstrAccess::gprAluRegRegToRegMem(Op op) {
    switch (op) {
        case Op::ADD_RR:  return Op::ADD_RM;
        case Op::SUB_RR:  return Op::SUB_RM;
        case Op::IMUL_RR: return Op::IMUL_RM;
        case Op::AND_RR:  return Op::AND_RM;
        case Op::OR_RR:   return Op::OR_RM;
        case Op::XOR_RR:  return Op::XOR_RM;
        case Op::CMP_RR:  return Op::CMP_RM;
        case Op::TEST_RR: return Op::TEST_RM;
        default:          return op;
    }
}

bool InstrAccess::isSseAluRegReg(Op op) {
    return op == Op::ADDSD_RR || op == Op::SUBSD_RR ||
           op == Op::MULSD_RR || op == Op::DIVSD_RR ||
           op == Op::ADDSS_RR || op == Op::SUBSS_RR ||
           op == Op::MULSS_RR || op == Op::DIVSS_RR;
}

bool InstrAccess::isCommutativeSseAlu(Op op) {
    return op == Op::ADDSD_RR || op == Op::MULSD_RR ||
           op == Op::ADDSS_RR || op == Op::MULSS_RR;
}

bool InstrAccess::isSseAluRegRegSingle(Op op) {
    return op == Op::ADDSS_RR || op == Op::SUBSS_RR ||
           op == Op::MULSS_RR || op == Op::DIVSS_RR;
}

bool InstrAccess::isScalarFpDivOrSqrt(Op op) {
    return op == Op::DIVSD_RR || op == Op::DIVSD_RM || op == Op::DIVSD_RM_MEM ||
           op == Op::DIVSS_RR || op == Op::DIVSS_RM || op == Op::DIVSS_RM_MEM ||
           op == Op::VDIVSD_RRR || op == Op::VDIVSD_RM_MEM ||
           op == Op::VDIVSS_RRR || op == Op::VDIVSS_RM_MEM ||
           op == Op::SQRTSD_RR || op == Op::SQRTSS_RR ||
           op == Op::VSQRTSD_RR || op == Op::VSQRTSS_RR;
}

// An SSE scalar ALU op's register form and the form that reads its right operand from memory:
// one table for the fold (FoldLoadIntoAlu) and its inverse (a store forwarded into the operand).
struct SseAluMemForm {
    Op reg;
    Op mem;
};
constexpr SseAluMemForm kSseAluMemForms[] = {
    {Op::ADDSD_RR, Op::ADDSD_RM_MEM}, {Op::SUBSD_RR, Op::SUBSD_RM_MEM},
    {Op::MULSD_RR, Op::MULSD_RM_MEM}, {Op::DIVSD_RR, Op::DIVSD_RM_MEM},
    {Op::ADDSS_RR, Op::ADDSS_RM_MEM}, {Op::SUBSS_RR, Op::SUBSS_RM_MEM},
    {Op::MULSS_RR, Op::MULSS_RM_MEM}, {Op::DIVSS_RR, Op::DIVSS_RM_MEM},
};

Op InstrAccess::sseAluRegRegToRegMem(Op op) {
    for (const SseAluMemForm& f : kSseAluMemForms)
        if (f.reg == op) return f.mem;
    return op;
}

Op InstrAccess::sseAluRegMemToRegReg(Op op) {
    for (const SseAluMemForm& f : kSseAluMemForms)
        if (f.mem == op) return f.reg;
    return op;
}

bool InstrAccess::useCanBeMemoryOperand(const Instruction& instr, VReg v) {
    if (v == NO_REG) return false;
    // An address base or index has to be in a register by definition, so a use
    // in either position never folds however foldable the opcode is.
    if (memBaseReg(instr) == v || memIndexReg(instr) == v) return false;
    if (!isGprAluRegReg(instr.op)) return false;
    // The RM forms read their memory source from rs2; a commutative op may take
    // it from rs1 instead.
    if (instr.rs2 == v) return true;
    return instr.rs1 == v && isCommutativeGprAlu(instr.op);
}

bool InstrAccess::isGprMemLoad(Op op) {
    return op == Op::MOV_RM || op == Op::MOVX_RM;
}

bool InstrAccess::slotStored(const Instruction& in, int32_t& slot, VReg& value) {
    if (in.op != OpRegistry::SPILL) return false;
    slot = in.spillSlot();
    value = in.rs1;
    return true;
}

bool InstrAccess::slotReferenced(const Instruction& in, int32_t& slot) {
    if (in.op != OpRegistry::SPILL && in.op != OpRegistry::RELOAD) return false;
    slot = in.spillSlot();
    return true;
}

// The payload helpers' precondition: an encoder op, and -- for the slice overloads -- not a
// jump. Named in the message by the instruction itself, not an op number.
static void requirePayloadOp(const Instruction& in, bool allowJump) {
    const bool pseudo = in.op >= Op::NUM_OPS;
    if (!pseudo && (allowJump || !isJumpOp(in.op))) return;
    throw std::runtime_error(
        std::string("InstrAccess payload: ") +
        (pseudo ? "an IR pseudo-op's payload is not all in its encoder fields: "
                : "a jump's target is not in a Payload: ") +
        renderInstr(in));
}

// The fields, with no precondition: payloadOf checks it, the Instruction overload of
// payloadEqual checks its own (jumps allowed).
static InstrAccess::Payload payloadFields(const Instruction& in) {
    return InstrAccess::Payload{in.core(), in.operand};
}

// Every payload field but `imm`, which a jump replaces with its target: the one list both
// overloads share, so they cannot come to disagree about which fields count.
static bool samePayloadButImm(const InstrAccess::Payload& a, const InstrAccess::Payload& b) {
    return a.core.op == b.core.op && a.core.rs1 == b.core.rs1 && a.core.rs2 == b.core.rs2 &&
           a.core.rs3 == b.core.rs3 && a.core.mask == b.core.mask && a.core.flags == b.core.flags &&
           a.core.size == b.core.size && a.core.evexBits == b.core.evexBits && a.operand == b.operand &&
           a.core.xmmArgMask == b.core.xmmArgMask;
}

InstrAccess::Payload InstrAccess::payloadOf(const Instruction& in) {
    requirePayloadOp(in, false);
    return payloadFields(in);
}

bool InstrAccess::payloadEqual(const Payload& a, const Payload& b) {
    return samePayloadButImm(a, b) && a.core.imm == b.core.imm;
}

size_t InstrAccess::payloadHash(const Payload& p) {
    size_t h = 0;
    auto mix = [&h](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
    mix(static_cast<uint32_t>(p.core.op));
    mix(p.core.rs1.num()); mix(p.core.rs2.num()); mix(p.core.rs3.num()); mix(p.core.mask.num());
    mix(static_cast<uint64_t>(p.core.flags));
    mix(p.core.size);
    mix(p.core.evexBits);
    mix(operandDigest(p.operand));
    mix(static_cast<uint64_t>(p.core.imm));
    mix(p.core.xmmArgMask);
    return h;
}

bool InstrAccess::payloadEqual(const Instruction& a, const Instruction& b) {
    requirePayloadOp(a, true);
    requirePayloadOp(b, true);
    if (!samePayloadButImm(payloadFields(a), payloadFields(b))) return false;
    // A jump: the target in place of `imm`.
    return isJumpOp(a.op) ? a.targetBlock == b.targetBlock : a.imm == b.imm;
}

size_t InstrAccess::payloadHash(const Instruction& in) {
    requirePayloadOp(in, true);
    Payload p = payloadFields(in);
    if (!isJumpOp(in.op)) return payloadHash(p);
    p.core.imm = 0;   // a jump compares its target instead
    size_t h = payloadHash(p);
    h ^= reinterpret_cast<uintptr_t>(in.targetBlock) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

bool InstrAccess::entersOtherCode(Op op) {
    return isCallOp(op) || op == OpRegistry::DROP || op == OpRegistry::CORO_YIELD ||
           op == OpRegistry::PREEMPT_CHECK;
}

bool InstrAccess::readsAtMostBytes(const Instruction& use, VReg r, uint8_t w) {
    if (memBaseReg(use) == r || memIndexReg(use) == r) return false;
    if (use.op == OpRegistry::PHI) return false;
    return use.size != 0 && use.size <= w;
}



