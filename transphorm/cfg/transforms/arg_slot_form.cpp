#include <transphorm/cfg/transforms/arg_slot_form.h>

#include <inphorm/mem_access.h>   // memBasePos

#include <platphorm/flag_registry.h>

#include <transphorm/frame_slot.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>
#include <transphorm/op_registry.h>   // renderInstr

#include <transphorm/cfg/analyses/memory_location.h>
#include <transphorm/cfg/analyses/memory_ssa.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/invariant_arg_slots.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <variant>

Flag kRematInvariantArgLoads{"remat-invariant-arg-loads", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
    "address a stack-passed by-value aggregate parameter in slot form before allocation, and recompute a load of bytes of it nothing writes where the spiller would spill it"};
Flag kArgRematTrace{"arg-remat-trace", FlagTier::Debug, CacheImpact::RuntimeOnly, false,
    "trace [ArgRemat]: each stack-passed aggregate parameter's accesses put in slot form, which of its bytes are invariant and why not, and each spill decision that recomputes such a load"};

bool argRematTraceOn() {
    static const bool on = kArgRematTrace.asBool();
    return on;
}

// The parameter whose incoming slot `base` holds the address of, or an invalid id.
static FrameSlotId paramSlotOf(const Function& fn, VReg base) {
    for (const auto& [v, slot] : fn.stackAggParams)
        if (v == base) return slot;
    return FrameSlotId{};
}

// `[vIn + d]` -> `[slot + d]`, for every memory operand of every op, load, store or fused.
// An indexed or segment address keeps its register form: a slot address has no index.
static size_t rewriteToSlotForm(CFG& cfg, const Function& fn, bool trace) {
    size_t n = 0;
    for (auto& b : cfg.blocks) {
        if (!b->reachable || !b->irBlock) continue;
        for (Instruction& in : b->irBlock->instructions) {
            if (memBasePos(in.op) == MemBasePos::None) continue;
            const MemOperand a = memOperand(in);
            const RegAddr* r = std::get_if<RegAddr>(&a);
            if (!r || r->base == NO_REG || r->index != NO_REG || r->seg != 0) continue;
            const FrameSlotId slot = paramSlotOf(fn, r->base);
            if (!slot.valid()) continue;
            const std::string before = trace ? renderInstr(in) : std::string();
            setMemOperand(in, SlotAddr{slot, r->disp});
            ++n;
            if (trace)
                std::fprintf(stderr, "[ArgRemat] %s: slot form: %s -> %s\n", fn.name.c_str(),
                             before.c_str(), renderInstr(in).c_str());
        }
    }
    return n;
}

// The instruction a MemorySSA access stands for.
static const Instruction& accessInstr(const MemoryAccess& a) {
    return a.block->irBlock->instructions[static_cast<size_t>(a.instrIndex)];
}

// Which bytes of each parameter some write may reach, from MemorySSA's escape walk and
// its Defs.
static void computeFacts(CFG& cfg, AnalysisManager& am, const Function& fn,
                         InvariantArgSlots& facts, bool trace) {
    const std::shared_ptr<const MemorySSAResult> m = am.getResult<MemorySSAAnalysis>(cfg);
    for (const auto& [v, slot] : fn.stackAggParams) {
        (void)v;
        InvariantArgSlots::Param p{slot, false, {}};
        // The whole object, unbounded: any write to its slot meets it, and a pointer-rooted
        // write meets it unless the escape walk proves the pointer cannot reach it.
        MemoryLocation whole;
        whole.frameSlot = static_cast<int32_t>(slot.raw);
        whole.size = 8;
        whole.imprecise = true;
        const int32_t raw = whole.frameSlot;
        if (m->escapedFrameSlots.count(raw) || m->sretWriters.count(raw)) {
            p.anyByte = true;
            if (trace)
                std::fprintf(stderr, "[ArgRemat] %s: slot#%d varies: its address leaves the function%s\n",
                             fn.name.c_str(), raw, m->sretWriters.count(raw) ? " (as a return destination)" : "");
        }
        for (const std::unique_ptr<MemoryAccess>& acc : m->accesses) {
            if (p.anyByte) break;
            if (acc->kind != MemoryAccessKind::Def) continue;
            const Instruction& in = accessInstr(*acc);
            if (accessIsCall(acc.get())) {
                if (!m->callCanReach(whole, acc.get())) continue;
                p.anyByte = true;
                if (trace)
                    std::fprintf(stderr, "[ArgRemat] %s: slot#%d varies: a call may write it: %s\n",
                                 fn.name.c_str(), raw, renderInstr(in).c_str());
                break;
            }
            const MemoryLocation& w = acc->hasWriteLoc ? acc->writeLoc : acc->loc;
            if (alias(w, whole, &m->escInfo) == AliasResult::NoAlias) continue;
            if (!w.wildcard && w.frameSlot == raw && !w.imprecise && w.maxSize > 0) {
                p.written.push_back({w.offset, w.offset + static_cast<int64_t>(w.maxSize)});
                if (trace)
                    std::fprintf(stderr, "[ArgRemat] %s: slot#%d bytes [%lld, %lld) written: %s\n",
                                 fn.name.c_str(), raw, static_cast<long long>(w.offset),
                                 static_cast<long long>(w.offset + w.maxSize), renderInstr(in).c_str());
                continue;
            }
            p.anyByte = true;
            if (trace)
                std::fprintf(stderr, "[ArgRemat] %s: slot#%d varies: a write of unbounded reach (%s): %s\n",
                             fn.name.c_str(), raw, describeMemoryLocation(w).c_str(), renderInstr(in).c_str());
        }
        if (trace && !p.anyByte)
            std::fprintf(stderr, "[ArgRemat] %s: slot#%d invariant but %zu written range(s)\n",
                         fn.name.c_str(), raw, p.written.size());
        facts.params.push_back(std::move(p));
    }
}

size_t argSlotForm(CFG& cfg, AnalysisManager& am, InvariantArgSlots& facts) {
    facts.params.clear();
    static const bool on = kRematInvariantArgLoads.asBool();
    const Function* fn = cfg.function;
    if (!on || !fn || fn->stackAggParams.empty()) return 0;
    const bool trace = argRematTraceOn();
    const size_t n = rewriteToSlotForm(cfg, *fn, trace);
    // The memory graph of the rewritten IR: a slot-form access resolves to its slot directly.
    if (n != 0) am.invalidate(ChangeKind::Instrs);
    computeFacts(cfg, am, *fn, facts, trace);
    return n;
}
