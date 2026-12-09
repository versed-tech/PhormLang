#include <transphorm/cfg/transforms/store_imm.h>

#include <inphorm/ir_ops.h>
#include <inphorm/x64_regs.h>   // x64::isVirtualReg

#include <platphorm/flag_registry.h>   // Flag

#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>   // memOperand / setMemOperand / slotAddress

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>   // SsaDefUse

#include <cstdint>
#include <unordered_map>
#include <vector>

Flag kStoreImmFold{"store-imm-fold", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                   "store a constant as an immediate (mov [m], imm) when its stores are its only uses"};

// The immediate a `size`-byte store of the constant `def` materializes takes, false when
// the store has no immediate form for it.
static bool storeImmediateOf(const Instruction& def, uint8_t size, int64_t& imm) {
    if (def.op != Op::MOV_RI || (def.size != 8 && def.size != 4)) return false;
    // A 4-byte `mov r, imm` zero-extends.
    const int64_t value = def.size == 4 ? static_cast<int64_t>(static_cast<uint32_t>(def.imm)) : def.imm;
    switch (size) {
        case 1: imm = static_cast<int8_t>(value);  return true;
        case 2: imm = static_cast<int16_t>(value); return true;
        case 4: imm = static_cast<int32_t>(value); return true;
        case 8: imm = value; return value == static_cast<int32_t>(value);   // imm32, sign-extended
        default: return false;
    }
}

size_t foldStoreImmediates(CFG& cfg) {
    static const bool on = kStoreImmFold.asBool();
    if (!on) return 0;

    struct StoreSite {
        Instruction* store;
        Instruction* def;
        int64_t imm;
    };
    std::vector<StoreSite> sites;
    // Each constant's stores that can take it as an immediate. A store naming the constant
    // in its address too counts once here and twice among its uses, so it never qualifies.
    std::unordered_map<Instruction*, int> foldableUses;
    const SsaDefUse du = buildSsaDefUse(cfg, [&](Instruction& in, CFGBlock&) {
        if (in.op != Op::MOV_MR || slotAddress(in) || !x64::isVirtualReg(in.rs1)) return;
        sites.push_back({&in, nullptr, 0});
    });
    for (StoreSite& s : sites) {
        auto d = du.defOf.find(s.store->rs1);
        if (d == du.defOf.end() || !storeImmediateOf(*d->second, s.store->operandBytes(), s.imm)) continue;
        s.def = d->second;
        ++foldableUses[s.def];
    }

    size_t folded = 0;
    for (const StoreSite& s : sites) {
        if (!s.def || foldableUses[s.def] != du.uses(s.def->rd)) continue;
        const MemOperand addr = memOperand(*s.store);
        s.store->op = Op::MOV_MI;
        s.store->rs1 = NO_REG;   // what distinguishes the immediate shape from the register one
        s.store->rs3 = NO_REG;
        setMemOperand(*s.store, addr);
        s.store->imm = s.imm;
        ++folded;
    }
    for (const auto& [def, uses] : foldableUses)
        if (uses == du.uses(def->rd)) *def = Instr::nop();
    return folded;
}
