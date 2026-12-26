#include <transphorm/cfg/transforms/store_imm.h>

#include <inphorm/ir_ops.h>
#include <inphorm/x64_regs.h>   // x64::isVirtualReg

#include <platphorm/flag_registry.h>   // Flag

#include <transphorm/ir_core.h>   // Function: the trace names it
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>   // memOperand / setMemOperand / slotAddress
#include <transphorm/op_registry.h>   // renderInstr

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>   // SsaDefUse

#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

Flag kStoreImmFold{"store-imm-fold", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                   "store a constant as an immediate (mov [m], imm) when its stores are its only uses"};
Flag kStoreBitsFold{"store-bits-fold", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                    "store an XMM value's bits directly (movsd / movss [m], x) where a movq / movd of it to a GPR is only stored"};
Flag kStoreFoldTrace{"store-fold-trace", FlagTier::Debug, CacheImpact::RuntimeOnly, false,
                     "trace the store folds: each store rewritten, and each definition kept because something else reads it"};

// The store `store` of the register `def` defines, rewritten in place to store what `def`
// reads instead -- false, leaving it untouched, when `def` has no such form for this store.
using StoreFoldRule = bool (*)(const Instruction& def, Instruction& store);

// THE DRIVER both folds share: every register store of a virtual register whose definition
// the rule folds, applied only where those stores are ALL of the register's uses. A store
// naming the register in its address too counts once here and twice among its uses, so it
// never qualifies.
static size_t foldDefsIntoStores(CFG& cfg, const char* name, StoreFoldRule rule) {
    static const bool trace = kStoreFoldTrace.asBool();
    struct StoreSite {
        Instruction* store;
        Instruction* def;
        Instruction folded;
    };
    std::vector<StoreSite> sites;
    std::unordered_map<Instruction*, int> foldableUses;
    const SsaDefUse du = buildSsaDefUse(cfg, [&](Instruction& in, CFGBlock&) {
        if (in.op != Op::MOV_MR || !x64::isVirtualReg(in.rs1)) return;
        sites.push_back({&in, nullptr, in});
    });
    for (StoreSite& s : sites) {
        auto d = du.defOf.find(s.store->rs1);
        if (d == du.defOf.end() || !rule(*d->second, s.folded)) continue;
        s.def = d->second;
        ++foldableUses[s.def];
    }

    size_t folded = 0;
    for (StoreSite& s : sites) {
        if (!s.def) continue;
        if (foldableUses[s.def] != du.uses(s.def->rd)) {
            if (trace)
                std::fprintf(stderr, "[store-fold] %s %s: keep %s: %d of %d uses are stores it folds into\n",
                             cfg.function ? cfg.function->name.c_str() : "?", name, renderInstr(*s.def).c_str(),
                             foldableUses[s.def], du.uses(s.def->rd));
            continue;
        }
        if (trace)
            std::fprintf(stderr, "[store-fold] %s %s: %s ; %s -> %s\n", cfg.function ? cfg.function->name.c_str() : "?",
                         name, renderInstr(*s.def).c_str(), renderInstr(*s.store).c_str(),
                         renderInstr(s.folded).c_str());
        *s.store = s.folded;
        ++folded;
    }
    for (const auto& [def, uses] : foldableUses)
        if (uses == du.uses(def->rd)) *def = Instr::nop();
    return folded;
}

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

static bool foldImmediate(const Instruction& def, Instruction& store) {
    int64_t imm = 0;
    if (slotAddress(store) || !storeImmediateOf(def, store.operandBytes(), imm)) return false;
    const MemOperand addr = memOperand(store);
    store.op = Op::MOV_MI;
    store.rs1 = NO_REG;   // what distinguishes the immediate shape from the register one
    store.rs3 = NO_REG;
    setMemOperand(store, addr);
    store.imm = imm;
    return true;
}

// `movq r, x` stored as a qword, or `movd r, x` as a dword: the XMM register's low bytes,
// stored from it. Any other width stores some other bytes and stays.
static bool foldCrossFileMove(const Instruction& def, Instruction& store) {
    const bool q = def.op == Op::MOVQ_RX || def.op == Op::VMOVQ_RX;
    const bool d = def.op == Op::MOVD_RX || def.op == Op::VMOVD_RX;
    const uint8_t w = store.operandBytes();
    if (!((q && w == 8) || (d && w == 4)) || !x64::isVirtualReg(def.rs1)) return false;
    const MemOperand addr = memOperand(store);
    store.op = q ? Op::MOVSD_MR : Op::MOVSS_MR;
    store.rs1 = def.rs1;
    store.size = w;
    setMemOperand(store, addr);
    return true;
}

size_t foldStoreImmediates(CFG& cfg) {
    static const bool on = kStoreImmFold.asBool();
    return on ? foldDefsIntoStores(cfg, "imm", foldImmediate) : 0;
}

size_t foldStoreCrossFileMoves(CFG& cfg) {
    static const bool on = kStoreBitsFold.asBool();
    return on ? foldDefsIntoStores(cfg, "bits", foldCrossFileMove) : 0;
}
