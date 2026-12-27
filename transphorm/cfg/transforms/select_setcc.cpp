#include <transphorm/cfg/transforms/select_setcc.h>

#include <inphorm/ir_ops.h>     // isCmovccRR
#include <inphorm/x64_regs.h>   // x64::isVirtualReg

#include <platphorm/flag_registry.h>   // Flag

#include <transphorm/ir_core.h>          // Function::typeOf
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>      // cmovccToJcc, invertJccOp, setccForJccOp

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>   // SsaDefUse, flagsDeadAfter
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

Flag kSelectSetcc{"select-setcc", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                  "a select of 1 / 0, or of x and x +- 1, as setcc and an add in place of a cmov"};

// `v` looked back through register copies to the value it names. `narrowest` takes the
// width of the narrowest copy passed: the two agree in that many low bytes.
static VReg throughCopies(const SsaDefUse& du, VReg v, uint8_t& narrowest) {
    for (int guard = 0; guard < 8; ++guard) {
        auto d = du.defOf.find(v);
        if (d == du.defOf.end()) return v;
        const Instruction& in = *d->second;
        if (in.op != Op::MOV_RR || in.isRdFP() || in.isRsFP() || !x64::isVirtualReg(in.rs1)) return v;
        narrowest = std::min(narrowest, in.operandBytes());
        v = in.rs1;
    }
    return v;
}

// Is `v` the constant `value`? A copy of any width keeps 0 and 1.
static bool isConstant(const SsaDefUse& du, VReg v, int64_t value) {
    uint8_t narrowest = 8;
    auto d = du.defOf.find(throughCopies(du, v, narrowest));
    return d != du.defOf.end() && d->second->op == Op::MOV_RI && d->second->imm == value;
}

// When `stepped` is `base + 1` or `base - 1` in the low bytes its add writes: that step, and
// the add or subtract that makes it. Zero otherwise.
static int stepFrom(const SsaDefUse& du, VReg stepped, VReg base, const Instruction*& by) {
    uint8_t narrowest = 8;
    auto d = du.defOf.find(throughCopies(du, stepped, narrowest));
    if (d == du.defOf.end()) return 0;
    const Instruction& in = *d->second;
    if ((in.op != Op::ADD_RI && in.op != Op::SUB_RI) || (in.imm != 1 && in.imm != -1)) return 0;
    if (throughCopies(du, in.rs1, narrowest) != throughCopies(du, base, narrowest)) return 0;
    if (narrowest < in.operandBytes()) return 0;
    by = &in;
    return (in.op == Op::ADD_RI) == (in.imm == 1) ? 1 : -1;
}

// Is the select holding `stepped` the one reader of `by`'s result, through the copies between
// them? Otherwise the step stays in its register whatever becomes of the select.
static bool onlyTheSelectReads(const SsaDefUse& du, VReg stepped, const Instruction& by) {
    while (stepped != by.rd) {
        if (du.uses(stepped) != 1) return false;
        stepped = du.defOf.find(stepped)->second->rs1;
    }
    return du.uses(stepped) == 1;
}

static Instruction setccInto(Op op, VReg rd) {
    Instruction i{op};
    i.rd = rd;
    i.size = 1;
    return i;
}

// Is `result` the next value of the count `base` came from: `base` a phi (through copies)
// that takes `result` back on one of its edges? `k = c ? k + 1 : k` in a loop.
static bool carriesCount(const SsaDefUse& du, VReg result, VReg base) {
    uint8_t narrowest = 8;
    auto d = du.defOf.find(throughCopies(du, base, narrowest));
    if (d == du.defOf.end() || d->second->op != OpRegistry::PHI) return false;
    for (VReg in : d->second->callArgs)
        if (throughCopies(du, in, narrowest) == result) return true;
    return false;
}

size_t foldSelectsToSetcc(CFG& cfg, bool countsOnly) {
    static const bool on = kSelectSetcc.asBool();
    if (!on || !cfg.function) return 0;
    const Function& fn = *cfg.function;

    // Decided first, against the instructions as they stand (the def map points into the
    // blocks' vectors), then applied: the bit, and for a stepped arm the add after it.
    struct Edit { CFGBlock* blk; size_t idx; Instruction bit; bool stepped; Instruction arith; };
    std::vector<Edit> edits;
    const SsaDefUse du = buildSsaDefUse(cfg, [](Instruction&, CFGBlock&) {});
    VRegMinter minter(cfg);
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        const auto& ins = blk->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            const Instruction& sel = ins[i];   // rd = cond ? rs2 : rs1
            if (!isCmovccRR(sel.op) || !x64::isVirtualReg(sel.rd) || sel.isRdFP()) continue;
            const Op taken = cmovccToJcc(sel.op);
            if (taken == OpRegistry::NOP) continue;
            const Op setTaken = setccForJccOp(taken);
            const Op setNot = setccForJccOp(invertJccOp(taken));
            if (setTaken == OpRegistry::NOP || setNot == OpRegistry::NOP) continue;

            // The arms are 1 and 0: the bit itself.
            const bool oneIfTaken = isConstant(du, sel.rs2, 1) && isConstant(du, sel.rs1, 0);
            const bool zeroIfTaken = isConstant(du, sel.rs2, 0) && isConstant(du, sel.rs1, 1);
            if (oneIfTaken || zeroIfTaken) {
                if (countsOnly) continue;
                CFG_DEBUG_PRINT("SelectSetcc", "  %s %s:%zu %s -> the bit\n", fn.name.c_str(),
                                blockId(blk.get()).c_str(), i, renderInstr(sel).c_str());
                edits.push_back({blk.get(), i, setccInto(oneIfTaken ? setTaken : setNot, sel.rd), false, Instruction()});
                continue;
            }

            // One arm is the other plus or minus one: the other, plus or minus the bit.
            const Instruction* by = nullptr;
            VReg base = sel.rs1, stepped = sel.rs2;
            Op bit = setTaken;
            int step = stepFrom(du, stepped, base, by);
            if (step == 0) {
                std::swap(base, stepped);
                bit = setNot;
                step = stepFrom(du, stepped, base, by);
            }
            if (step == 0) continue;
            if (!carriesCount(du, sel.rd, base)) {
                if (countsOnly) continue;
                if (!onlyTheSelectReads(du, stepped, *by)) {
                    CFG_DEBUG_PRINT("SelectSetcc", "  %s %s:%zu %s stays: v%d is read elsewhere too\n",
                                    fn.name.c_str(), blockId(blk.get()).c_str(), i, renderInstr(sel).c_str(),
                                    static_cast<int>(by->rd.num()));
                    continue;
                }
            }
            const uint8_t width = by->operandBytes();
            const Function::VRegType type = fn.typeOf(sel.rd);
            if (width != 8 && !(type.known && type.bytes == width)) continue;
            if (!flagsDeadAfter(*blk, i, fn)) continue;
            CFG_DEBUG_PRINT("SelectSetcc", "  %s %s:%zu %s -> v%d %s the bit\n", fn.name.c_str(),
                            blockId(blk.get()).c_str(), i, renderInstr(sel).c_str(), static_cast<int>(base.num()),
                            step > 0 ? "plus" : "minus");
            const VReg t = minter.mint(8, false);
            Instruction arith = step > 0 ? Instr::add_rr(sel.rd, base, t) : Instr::sub_rr(sel.rd, base, t);
            arith.size = by->size;
            if (by->hasFlag(FLAG_SIGNED)) arith.setFlag(FLAG_SIGNED);
            edits.push_back({blk.get(), i, setccInto(bit, t), true, arith});
        }
    }

    // Collected in ascending index within each block; applied last first, so an insertion
    // leaves the indices still to apply in place.
    for (auto e = edits.rbegin(); e != edits.rend(); ++e) {
        auto& ins = e->blk->irBlock->instructions;
        ins[e->idx] = e->bit;
        if (e->stepped) ins.insert(ins.begin() + static_cast<long>(e->idx) + 1, e->arith);
    }
    return edits.size();
}
