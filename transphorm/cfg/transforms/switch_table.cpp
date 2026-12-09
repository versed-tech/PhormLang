#include <transphorm/cfg/transforms/switch_table.h>

#include <inphorm/ir_ops.h>
#include <inphorm/x64_regs.h>   // x64::isVirtualReg

#include <platphorm/flag_registry.h>   // Flag

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>   // flagsReadAfter
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>   // the phi snapshot, cfgPruneUnreachable
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

Flag kSwitchConstTable{"switch-const-table", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                       "a dense switch whose arms only pick a constant reads it out of a 64-bit immediate"};
// When the entries fill the immediate exactly (range * bits == 64) the shift's own count,
// taken mod 64, is `index * bits` for the index taken mod range: a scrutinee that is
// `x & (range - 1)` can hand the shift `x * bits` and skip the mask.
Flag kSwitchTableWrapCount{"switch-table-wrap-count", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                           "a full 64-bit switch table is indexed by the unmasked scrutinee: the shift wraps the count"};

// The value `mov r, imm` leaves in r: a 4-byte one zero-extends.
static int64_t movImmValue(const Instruction& mv) {
    return mv.size == 4 ? static_cast<int64_t>(static_cast<uint32_t>(mv.imm)) : mv.imm;
}

// Is `A` an arm that only loads constants and jumps to `M`, entered from `S` alone?
static bool constantArm(const CFGBlock* A, const CFGBlock* S, const CFGBlock* M) {
    if (!A->irBlock || A->predecessors.size() != 1 || A->predecessors[0] != S) return false;
    const auto& ins = A->irBlock->instructions;
    if (ins.empty() || ins.back().op != Op::X86_JMP || ins.back().targetBlock != M->irBlock) return false;
    for (size_t i = 0; i + 1 < ins.size(); ++i)
        if (ins[i].op != OpRegistry::NOP && (ins[i].op != Op::MOV_RI || !x64::isVirtualReg(ins[i].rd))) return false;
    return true;
}

// The constant `A` hands the phi through `v`: a `mov v, imm` of its own. False otherwise.
static bool armConstant(const CFGBlock* A, VReg v, int64_t& value) {
    for (const Instruction& in : A->irBlock->instructions)
        if (in.op == Op::MOV_RI && in.rd == v) { value = movImmValue(in); return true; }
    return false;
}

// A tail arm, what `case k: return c;` leaves: entered from `S` alone, it loads one constant
// into `v` and then runs register-only code to the function's end (`mov rax, v ; add rsp, N ;
// ret`), defining no other virtual register, touching no memory, calling nothing.
static bool constantTail(const CFGBlock* A, const CFGBlock* S, VReg& v, int64_t& value) {
    if (!A->irBlock || !A->successors.empty() || A->predecessors.size() != 1 || A->predecessors[0] != S)
        return false;
    const auto& ins = A->irBlock->instructions;
    if (ins.size() < 2 || ins[0].op != Op::MOV_RI || !x64::isVirtualReg(ins[0].rd)) return false;
    for (size_t i = 1; i < ins.size(); ++i) {
        const Instruction& in = ins[i];
        if (x64::isVirtualReg(InstrAccess::getDef(in)) || mayClobberMemory(in.op) || hasMemOperand(in.op) ||
            !in.callArgs.empty())
            return false;
    }
    v = ins[0].rd;
    value = movImmValue(ins[0]);
    return true;
}

// Is `A`'s code after its constant `T`'s, with `v` where `T` has `tv`?
static bool sameTail(const CFGBlock* A, VReg v, const CFGBlock* T, VReg tv) {
    const auto& a = A->irBlock->instructions;
    const auto& t = T->irBlock->instructions;
    if (a.size() != t.size()) return false;
    for (size_t i = 1; i < a.size(); ++i) {
        Instruction x = a[i];
        replaceVRegUse(x, v, tv);
        if (x.op != t[i].op || x.rd != t[i].rd || x.rs1 != t[i].rs1 || x.rs2 != t[i].rs2 || x.rs3 != t[i].rs3 ||
            x.imm != t[i].imm || x.size != t[i].size || x.flags != t[i].flags)
            return false;
    }
    return true;
}

// The instruction defining `v` (strict SSA: the one), or null.
static const Instruction* defOf(const CFG& cfg, VReg v) {
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions)
            if (InstrAccess::getDef(in) == v) return &in;
    }
    return nullptr;
}

// The `and` with an immediate that `x` is, seen through copies and extensions, or null.
static const Instruction* maskOf(const CFG& cfg, VReg x) {
    for (int step = 0; step < 4; ++step) {
        const Instruction* def = defOf(cfg, x);
        if (!def) return nullptr;
        if (def->op == Op::AND_RI) return def;
        if ((def->op != Op::MOV_RR && def->op != Op::MOVX_RR) || !x64::isVirtualReg(def->rs1)) return nullptr;
        x = def->rs1;
    }
    return nullptr;
}

// Is every value `x` can hold in [0, bound)? `x` an `and` with a non-negative mask below
// it: a value under 128 is the same at every width, so the copies and extensions between
// do not change it.
static bool knownBelow(const CFG& cfg, VReg x, int64_t bound) {
    if (bound > 128) return false;
    const Instruction* mask = maskOf(cfg, x);
    return mask && mask->imm >= 0 && mask->imm < bound;
}

// The switch was the masked scrutinee's reader, and the lookup reads the mask's source
// instead: drop `v`'s definition where nothing reads it any more, and then the copies,
// extensions and mask it was made from, each on the same terms. No DCE runs after this pass.
static void dropUnreadScrutinee(CFG& cfg, VReg v) {
    VRegList uses;
    for (int step = 0; step < 5 && x64::isVirtualReg(v); ++step) {
        CFGBlock* defBlk = nullptr;
        size_t defAt = 0;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            const auto& ins = blk->irBlock->instructions;
            for (size_t i = 0; i < ins.size(); ++i) {
                if (InstrAccess::getDef(ins[i]) == v) {
                    defBlk = blk.get();
                    defAt = i;
                }
                uses.clear();
                InstrAccess::getAllUses(ins[i], uses);
                for (VReg u : uses)
                    if (u == v) return;   // still read
            }
        }
        if (!defBlk) return;
        Instruction& def = defBlk->irBlock->instructions[defAt];
        if (def.op != Op::AND_RI && def.op != Op::MOV_RR && def.op != Op::MOVX_RR) return;
        if (flagsReadAfter(*defBlk, defAt, *cfg.function)) return;
        const VReg from = def.rs1;
        def = Instr::nop();
        v = from;
    }
}

bool lowerSwitchOfConstants(CFG& cfg, CFGBlock* S, VRegMinter& minter) {
    static const bool on = kSwitchConstTable.asBool();
    if (!on || !cfg.function) return false;
    const Instruction sw = S->irBlock->instructions.back();
    auto decline = [&](const char* why) {
        CFG_DEBUG_PRINT("SwitchTable", "  %s %s stays a chain -- %s\n", cfg.function->name.c_str(),
                        blockId(S).c_str(), why);
        return false;
    };
    if (sw.size != 1 && sw.size != 2 && sw.size != 4 && sw.size != 8)
        return decline("its scrutinee is not 1, 2, 4 or 8 bytes");
    if (!x64::isVirtualReg(sw.rs1)) return decline("its scrutinee is not a virtual register");

    std::unordered_map<const BasicBlock*, CFGBlock*> blockOf;
    for (CFGBlock* s : S->successors) blockOf[s->irBlock] = s;
    auto successor = [&](const BasicBlock* b) {
        auto it = blockOf.find(b);
        return it == blockOf.end() ? nullptr : it->second;
    };

    // Each case's arm, by value. Two cases may share an arm.
    std::map<int64_t, CFGBlock*> armOf;
    for (const SwitchCaseEntry& c : sw.switchCases) {
        CFGBlock* arm = successor(c.target);
        if (!arm || !armOf.emplace(c.caseValue, arm).second) return decline("a case with no arm, or named twice");
    }
    if (armOf.size() < 4) return decline("fewer than four cases");
    const int64_t lowest = armOf.begin()->first;
    const int64_t highest = armOf.rbegin()->first;
    const uint64_t range = static_cast<uint64_t>(highest) - static_cast<uint64_t>(lowest) + 1;
    if (range > 64) return decline("its cases span more than 64 values");
    if (lowest != static_cast<int32_t>(lowest)) return decline("its lowest case has no imm32");
    // A 1- or 2-byte scrutinee (a char, an enum's tag) is indexed zero-extended to 4 bytes.
    // With every case in its non-negative half that reads the same whichever signedness the
    // cases were written in: a value outside the half lands above the highest case either way.
    const bool narrow = sw.size < 4;
    if (narrow && (lowest < 0 || highest >= (int64_t(1) << (8 * sw.size - 1))))
        return decline("a narrow scrutinee with a case outside its non-negative half");
    const uint8_t width = narrow ? 4 : sw.size;

    CFGBlock* defaultArm = successor(sw.targetBlock);
    if (!defaultArm) return decline("no default block");

    // Where the constants go. JOINING arms (`case k: v = c;`) each jump to one merge, whose
    // one phi takes the constant. TAIL arms (`case k: return c;`) each run the same code on
    // their constant to the function's end; the lookup block then runs that code once.
    CFGBlock* const firstArm = armOf.begin()->second;
    const bool tails = firstArm->successors.empty();
    CFGBlock* M = nullptr;
    int phiIdx = -1;
    VReg like = NO_REG;       // the name the looked-up value stands in for
    VReg tailValue = NO_REG;  // tail arms: the first arm's constant, its tail the template
    if (tails) {
        int64_t unused = 0;
        if (!constantTail(firstArm, S, tailValue, unused))
            return decline("an arm that does more than hand one constant to register-only code");
        like = tailValue;
    } else {
        if (firstArm->successors.size() != 1) return decline("an arm with more than one successor");
        M = firstArm->successors[0];
        for (size_t i = 0; i < M->irBlock->instructions.size(); ++i) {
            if (M->irBlock->instructions[i].op != OpRegistry::PHI) continue;
            if (phiIdx >= 0) return decline("the merge has more than one phi");
            phiIdx = static_cast<int>(i);
        }
        if (phiIdx < 0) return decline("the merge has no phi: the arms pick nothing");
        like = M->irBlock->instructions[static_cast<size_t>(phiIdx)].rd;
    }
    // The constant `arm` contributes, false when it is not an arm of this shape.
    auto incoming = [&](const CFGBlock* arm, int64_t& value) {
        if (tails) {
            VReg v = NO_REG;
            return constantTail(arm, S, v, value) && sameTail(arm, v, firstArm, tailValue);
        }
        if (!constantArm(arm, S, M)) return false;
        const Instruction& phi = M->irBlock->instructions[static_cast<size_t>(phiIdx)];
        for (size_t p = 0; p < M->predecessors.size() && p < phi.callArgs.size(); ++p)
            if (M->predecessors[p] == arm) return armConstant(arm, phi.callArgs[p], value);
        return false;
    };

    // The table: one entry per value of the range, a hole taking the default's constant.
    int64_t defaultValue = 0;
    const bool haveDefault = incoming(defaultArm, defaultValue);
    std::vector<int64_t> entries(range, 0);
    for (uint64_t k = 0; k < range; ++k) {
        auto it = armOf.find(static_cast<int64_t>(static_cast<uint64_t>(lowest) + k));
        if (it == armOf.end()) {
            if (!haveDefault) return decline("a hole in its cases and no constant default to fill it");
            entries[k] = defaultValue;
        } else if (!incoming(it->second, entries[k])) {
            return decline(tails ? "an arm whose code is not the first arm's on another constant"
                                 : "an arm that does more than load the phi's constant and join the others");
        }
    }
    const int64_t base = *std::min_element(entries.begin(), entries.end());
    const uint64_t spread = static_cast<uint64_t>(*std::max_element(entries.begin(), entries.end())) -
                            static_cast<uint64_t>(base);
    if (base != static_cast<int32_t>(base)) return decline("its lowest value has no imm32");
    unsigned bits = 1;
    while (bits < 64 && (spread >> bits) != 0) bits <<= 1;
    if (bits > 16 || range * bits > 64) return decline("its values do not fit one 64-bit immediate");
    uint64_t packed = 0;
    for (uint64_t k = 0; k < range; ++k)
        packed |= (static_cast<uint64_t>(entries[k]) - static_cast<uint64_t>(base)) << (k * bits);

    // No range check when every value of the scrutinee is a case.
    const bool inRange = lowest == 0 && knownBelow(cfg, sw.rs1, static_cast<int64_t>(range));

    std::vector<PhiArgsByPred> caps = cfgSnapshotPhis(cfg);
    const std::string label = std::string(S->irBlock->label.c_str()) + ".table";
    const NewCfgBlock lookup = cfgMakeBlock(cfg, label.c_str());
    const VReg value = minter.mintLike(like);
    auto sized = [&](Instruction in) {
        in.size = width;
        return in;
    };

    auto& head = S->irBlock->instructions;
    head.pop_back();
    VReg index = sw.rs1;
    if (narrow) {
        index = minter.mint(width, false);
        Instruction widen{Op::MOVX_RR};
        widen.rd = index;
        widen.rs1 = sw.rs1;
        widen.size = sw.size;
        head.push_back(widen);
    }
    if (lowest != 0) {
        const VReg from = index;
        index = minter.mint(width, false);
        head.push_back(sized(Instr::sub_ri(index, from, lowest)));
    }
    if (!inRange) {
        head.push_back(sized(Instr::cmp_ri(index, static_cast<int64_t>(range))));
        head.push_back(Instr::jae(defaultArm->irBlock));
    }
    head.push_back(Instr::jmp(lookup.ir));

    auto& body = lookup.ir->instructions;
    VReg count = index;
    bool unmasked = false;
    if (bits != 1) {
        // Only the count's low six bits are read, so its own width does not matter.
        count = minter.mint(width, false);
        unsigned shift = 0;
        while ((1u << shift) != bits) ++shift;
        // A table that fills the immediate: the count wraps where the mask would have cut.
        VReg scaled = index;
        static const bool wrapCount = kSwitchTableWrapCount.asBool();
        if (wrapCount && inRange && !narrow && lowest == 0 && range * bits == 64) {
            // The mask's own source: its low bits are the index's, whatever copies and
            // extensions carried the masked value here.
            const Instruction* mask = maskOf(cfg, index);
            if (mask && mask->imm == static_cast<int64_t>(range) - 1 && x64::isVirtualReg(mask->rs1)) {
                scaled = mask->rs1;
                unmasked = true;
                CFG_DEBUG_PRINT("SwitchTable", "  %s %s: the count is v%u * %u, unmasked (64 bits of table)\n",
                                cfg.function->name.c_str(), blockId(S).c_str(), scaled.num(), bits);
            }
        }
        body.push_back(sized(Instr::shl_ri(count, scaled, static_cast<uint8_t>(shift))));
    }
    const VReg table = minter.mint(8, false);
    const VReg shifted = minter.mint(8, false);
    const VReg entry = base != 0 ? minter.mint(8, false) : value;
    body.push_back(Instr::mov_ri(table, static_cast<int64_t>(packed)));
    body.push_back(Instr::shr_rr(shifted, table, count));
    body.push_back(Instr::and_ri(entry, shifted, static_cast<int64_t>((uint64_t(1) << bits) - 1)));
    if (base != 0) body.push_back(Instr::add_ri(value, entry, base));
    if (tails) {
        const auto& tail = firstArm->irBlock->instructions;
        for (size_t i = 1; i < tail.size(); ++i) {
            Instruction in = tail[i];
            replaceVRegUse(in, tailValue, value);
            body.push_back(in);
        }
    } else {
        body.push_back(Instr::jmp(M->irBlock));
        for (PhiArgsByPred& c : caps)
            if (c.blk == M && c.idx == static_cast<size_t>(phiIdx)) c.in[lookup.cfgb] = value;
    }
    CFG_DEBUG_PRINT("SwitchTable", "  %s %s: %zu cases over %llu values -> %u-bit entries in one immediate%s%s\n",
                    cfg.function->name.c_str(), blockId(S).c_str(), armOf.size(),
                    static_cast<unsigned long long>(range), bits, inRange ? ", no range check" : "",
                    tails ? ", tail arms" : "");
    const std::unordered_set<CFGBlock*> reach = cfgPruneUnreachable(cfg);
    cfgRealignPhis(caps, [&](CFGBlock* b) { return reach.count(b) != 0; });
    cfgTerminateCleared(cfg, reach);
    if (unmasked) dropUnreadScrutinee(cfg, index);
    return true;
}
