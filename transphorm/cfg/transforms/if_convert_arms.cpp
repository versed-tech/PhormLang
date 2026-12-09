#include <transphorm/cfg/transforms/if_convert_arms.h>

#include <inphorm/ir_ops.h>          // PHORM_CASES_BASE_REG_MOVE, PHORM_CASES_ADD_SUB_LOGIC
#include <inphorm/mem_access.h>      // isMemLoad

#include <transphorm/global_at.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/mem_operand.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>   // kIfConvSkipNops, kIfConvArmCountsWork, kIfConvMultiPhi, kIfConvGlobalLoads

#include <variant>
#include <vector>

// An arm op that is no work of its own: a register copy (coalesced or a rename), a move
// between the register files (a bit_cast either way), or a constant's materialization (an
// immediate and its lift into an XMM register: an FP constant FpConstFold did not fold, the
// sign mask of an FP negation), which LICM takes out of a loop. The size limit prices
// speculated WORK; counting these, an FP arm of two operations read as twelve and kept its
// branch. (A bit_cast from XMM missing here kept the arm of `x * (c ? s : 1)`'s bits whole.)
static bool ssaArmOpIsBookkeeping(Op op) {
    switch (op) {
        PHORM_CASES_BASE_REG_MOVE:
        case Op::MOV_RI:
        case Op::MOVQ_XR: case Op::MOVD_XR:
        case Op::MOVQ_RX: case Op::MOVD_RX:
            return true;
        default:
            return false;
    }
}

// Pure ops that are safe to unconditionally execute in entry : no traps,
// no memory access, no implicit-reg dependencies that fight the allocator.
static bool ssaArmOpIsHoistable(Op op) {
    if (ssaArmOpIsBookkeeping(op)) return true;
    switch (op) {
        // FP negation's sign flip
        case Op::XORPD_RR:
        // GPR arithmetic
        PHORM_CASES_ADD_SUB_LOGIC:
        case Op::IMUL_RR: case Op::IMUL_RI:
        // Shift by immediate (SHL_RR needs RCX -- skip for now)
        case Op::SHL_RI: case Op::SHR_RI: case Op::SAR_RI:
        // Unary
        case Op::NEG_R: case Op::NOT_R:
        // Address arithmetic (LEA doesn't touch memory)
        case Op::LEA_R:
        // Extension MOVs
        case Op::MOVX_RR:
        // SSE scalar arithmetic (for FP arms with real compute)
        case Op::ADDSD_RR: case Op::SUBSD_RR:
        case Op::MULSD_RR: case Op::DIVSD_RR:
        case Op::ADDSS_RR: case Op::SUBSS_RR:
        case Op::MULSS_RR: case Op::DIVSS_RR:
        // ...and with a constant-pool operand (FpConstFold's `addsd xd, [const]`, the
        // constant in imm): a read of rodata, which cannot fault and nothing writes, so
        // it is as speculable as the register form. `a > b ? a * 2.0 : b + 1.0` kept
        // its branch on exactly these.
        case Op::ADDSD_RM: case Op::SUBSD_RM:
        case Op::MULSD_RM: case Op::DIVSD_RM:
        case Op::ADDSS_RM: case Op::SUBSS_RM:
        case Op::MULSS_RM: case Op::DIVSS_RM:
        // Fused multiply-add: arithmetic like the mul it fuses, no trap.
        case Op::FMA_SD_RRR: case Op::FMS_SD_RRR:
        case Op::FMA_SS_RRR: case Op::FMS_SS_RRR:
        case Op::FNMA_SD_RRR: case Op::FNMA_SS_RRR:
        // A converted FP select: its compare mask and blend (no trap; a NaN compares false).
        // An inner diamond converted into this arm leaves them here, and the select chain
        // `c1 ? a : c2 ? b : c` converts from the inside out only if the next arm out takes them.
        case Op::VCMPSD_RRRI: case Op::VCMPSS_RRRI:
        case Op::VBLENDVPD_RR: case Op::VBLENDVPS_RR:
        // ... and a converted integer select: its register compare and the CMOV reading it, in
        // that order (the hoist keeps the arm's order, and re-emits the entry's own compare
        // after it). `a == 0 && x <= 0.0 ? i : a` is two such diamonds, the inner one in the
        // outer one's arm.
        case Op::CMP_RR: case Op::CMP_RI: case Op::TEST_RR: case Op::TEST_RI:
        case Op::UCOMISD_RR: case Op::UCOMISS_RR:
        PHORM_CASES_CMOVCC_RR:
            return true;
        default:
            return false;
    }
}

// A load from a global the arm itself addresses (GLOBAL_ADDR, then [that + disp], no index),
// wholly inside one variable: it cannot fault, and reading it changes nothing, so the arm may
// run on both paths (LLVM's isSafeToLoadUnconditionally for a global). `below ? z : PIO2 - z`
// kept its branch on the constant's read, and the vectorizer then declined the loop.
static bool ssaArmLoadIsSafe(const CFG& cfg, const std::vector<Instruction>& ins, size_t i) {
    const Instruction& in = ins[i];
    if (!isMemLoad(in.op) || !cfg.context) return false;
    const MemOperand mo = memOperand(in);
    const RegAddr* ra = std::get_if<RegAddr>(&mo);
    if (!ra || ra->base == NO_REG || ra->index != NO_REG || ra->seg != 0) return false;
    const Instruction* g = nullptr;
    for (size_t j = i; j-- > 0;)
        if (InstrAccess::getDef(ins[j]) == ra->base) {
            g = &ins[j];
            break;
        }
    if (!g || g->op != OpRegistry::GLOBAL_ADDR) return false;
    const OpndGlobal& at = operandAs<OpndGlobal>(*g, "a global address");
    const int64_t lo = int64_t(at.offset) + ra->disp;
    const GlobalVariable* v = globalAt(*cfg.context, at.module, lo);
    const int64_t width = in.size ? in.size : 8;
    return v && !v->isThreadlocal && lo + width <= int64_t(v->offset + v->size);
}

bool ssaArmIsHoistable(const CFG& cfg, const CFGBlock& blk, size_t& nonJmp) {
    if (!blk.reachable || !blk.irBlock) return false;
    const auto& ins = blk.irBlock->instructions;
    if (ins.empty()) return false;
    if (ins.back().op != Op::X86_JMP) return false;
    // A NOP is a deleted instruction, not work: LoadCSE leaves one where it merged
    // an arm's reload of a value the entry block already loaded, and treating that
    // placeholder as an unhoistable op kept bitset's `start = after >= bias ? ... : 0`
    // a branch. Neither vetoed nor counted toward the size limit.
    static const bool skipNops = kIfConvSkipNops.asBool();
    static const bool countsWork = kIfConvArmCountsWork.asBool();
    static const bool globalLoads = kIfConvGlobalLoads.asBool();
    size_t real = 0;
    for (size_t i = 0; i + 1 < ins.size(); ++i) {
        if (skipNops && ins[i].op == OpRegistry::NOP) continue;
        // A global's address is arithmetic, and a read inside the global cannot fault.
        if (globalLoads && (ins[i].op == OpRegistry::GLOBAL_ADDR || ssaArmLoadIsSafe(cfg, ins, i))) {
            ++real;
            continue;
        }
        if (!ssaArmOpIsHoistable(ins[i].op)) return false;
        if (!countsWork || !ssaArmOpIsBookkeeping(ins[i].op)) ++real;
    }
    if (real > 8) return false;         // <= 8 hoistable ops per arm
    nonJmp = ins.size() - 1;            // the hoist copies every pre-JMP slot
    return true;
}

size_t ssaLeadingPhiCount(const CFGBlock& merge) {
    if (!merge.irBlock) return 0;
    const auto& ins = merge.irBlock->instructions;
    size_t n = 0;
    while (n < ins.size() && ins[n].op == OpRegistry::PHI) ++n;
    return n;
}

const char* ssaMergeSelectRefusal(const CFGBlock& merge) {
    if (!merge.irBlock || merge.irBlock->instructions.empty()) return "empty merge";
    const auto& ins = merge.irBlock->instructions;
    const size_t phis = ssaLeadingPhiCount(merge);
    if (phis == 0) return "merge does not start with a phi";
    for (size_t i = phis; i < ins.size(); ++i)
        if (ins[i].op == OpRegistry::PHI) return "merge has a phi after its leading phis";
    if (phis == 1) return nullptr;
    // Every phi becomes a select only where the merge has exactly the two arm edges, and
    // at most two of them (LLVM foldTwoEntryPHINode: "only ... if there are two or fewer
    // PHI nodes"; its loop admits three, its comment states the rule). Each phi is an
    // update the arm speculates on every iteration: callpress's 1-in-1024 guard of three
    // updates as three cmovs cost it 5-16%.
    static const bool multiPhi = kIfConvMultiPhi.asBool();
    if (!multiPhi) return "merge has a second phi";
    if (merge.predecessors.size() != 2) return "merge with several phis has other predecessors";
    if (phis > 2) return "merge has more than two phis";
    return nullptr;
}
