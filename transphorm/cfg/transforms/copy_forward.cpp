#include <transphorm/cfg/transforms/copy_forward.h>

#include <inphorm/x64_regs.h>   // x64::isVirtualReg

#include <platphorm/flag_registry.h>   // Flag

#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/analyses/memory_location.h>
#include <transphorm/cfg/analyses/memory_ssa.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/reaching_defs.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/verify.h>   // phorm_verify: readElsewhere's index against the full scan
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

Flag kCopyForward{"copy-forward", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                  "repeat a local temporary's writes on the destination of its one whole copy, in place of the copy"};

std::vector<DependencyRunner> CopyForward::dependencies() {
    // MemorySSA and ReachingDefs are fetched in run().
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
}

// The pass's state over one function, and its steps (CopyForward::run is the driver).
struct CopyForwardRun {
    CFG& cfg;
    const MemorySSAResult& mssa;
    const ReachingDefsResult& rd;
    const char* fnName;
    // What the function reads: each load's location, each copy's source (with its access,
    // so a copy does not count against itself), each call, and whether something opaque
    // (inline asm) reads everything.
    // The reads (a load's location, a copy's source with its access, so a copy does not count
    // against itself): those of a local slot with a bounded span (boundedSpan) by where the
    // span starts, the rest in a list. A copy's source is an exact range of a local, and
    // alias() answers NoAlias for two locals whose spans do not meet (disjointWithinBase)
    // before anything could say otherwise, so only the spans that meet the source's and the
    // rest are asked. Asking every read of the function for every copy was copies x reads
    // (15x the cost an instruction in the largest functions against mid-sized ones,
    // 2026-11-19). Under PHORM_VERIFY the full scan must agree.
    struct Read { const MemoryAccess* acc; MemoryLocation loc; };   // acc: a copy's, else null
    struct SpanRead { int64_t lo; uint32_t n; Read r; };
    std::vector<SpanRead> spanReads{};   // by lo
    uint32_t maxSpan = 0;
    std::vector<Read> otherReads{};
    void addRead(const MemoryAccess* acc, const MemoryLocation& loc);
    bool readsSource(const Read& r, const MemoryLocation& src, const MemoryAccess* copy) const;
    std::vector<const MemoryAccess*> calls{};
    bool readsAll{};
    // A write to repeat: the instruction's index in the copy's block and the bytes of the
    // copy's range it writes, [lo, hi).
    struct Write { int idx; int64_t lo; int64_t hi; };
    struct Edit { CFGBlock* blk; int idx; InstrVec with; };
    std::vector<Edit> edits{};
    std::optional<VRegMinter> minter{};

    VRegMinter& mint() { if (!minter) minter.emplace(cfg); return *minter; }
    void collectReads();
    bool readElsewhere(const MemoryLocation& src, const MemoryAccess* copy) const;
    const char* writesOf(CFGBlock* blk, int copyIdx, const MemoryLocation& src, std::vector<Write>& writes) const;
    int wholeCopyInto(CFGBlock* blk, int copyIdx, const MemoryLocation& src) const;
    const char* sourceUnwritten(CFGBlock* blk, int from, int to, const MemoryLocation& s) const;
    bool edited(CFGBlock* blk, int idx) const;
    void forward(CFGBlock* blk, int copyIdx);
    bool apply();
};

void CopyForwardRun::collectReads() {
    for (const auto& accPtr : mssa.accesses) {
        const MemoryAccess* a = accPtr.get();
        if (!a->block || !a->block->reachable || a->instrIndex < 0) continue;
        if (a->kind != MemoryAccessKind::Use && a->kind != MemoryAccessKind::Def) continue;
        if (a->kind == MemoryAccessKind::Use && !a->loc.wildcard) { addRead(nullptr, a->loc); continue; }
        if (!a->loc.wildcard) continue;              // a precise store reads nothing
        if (accessIsCall(a)) { calls.push_back(a); continue; }
        const Instruction& in = a->block->irBlock->instructions[static_cast<size_t>(a->instrIndex)];
        if (in.op == OpRegistry::MEM_COPY) {
            addRead(a, rangeLoc(in.rs2, a->block, static_cast<size_t>(a->instrIndex), rd, in.imm, cfg.function));
            continue;
        }
        if (isAggregateFill(in.op)) continue;
        readsAll = true;                             // inline asm, or anything opaque
        return;
    }
    std::sort(spanReads.begin(), spanReads.end(), [](const SpanRead& x, const SpanRead& y) { return x.lo < y.lo; });
}

void CopyForwardRun::addRead(const MemoryAccess* acc, const MemoryLocation& loc) {
    int64_t lo = 0;
    uint32_t n = 0;
    if (!loc.wildcard && isLocalSlot(loc) && boundedSpan(loc, lo, n)) {
        spanReads.push_back({lo, n, {acc, loc}});
        maxSpan = std::max(maxSpan, n);
    } else {
        otherReads.push_back({acc, loc});
    }
}

bool CopyForwardRun::readsSource(const Read& r, const MemoryLocation& src, const MemoryAccess* copy) const {
    return (!r.acc || r.acc != copy) && alias(r.loc, src, &mssa.escInfo) != AliasResult::NoAlias;
}

// Does anything but `copy` read a byte of `src` (an exact range of a local, forward's)?
bool CopyForwardRun::readElsewhere(const MemoryLocation& src, const MemoryAccess* copy) const {
    if (readsAll) return true;
    for (const MemoryAccess* c : calls)
        if (mssa.callCanReach(src, c)) return true;
    bool found = false;
    for (const Read& r : otherReads) found = found || readsSource(r, src, copy);
    int64_t lo = 0;
    uint32_t n = 0;
    if (!boundedSpan(src, lo, n)) {
        for (const SpanRead& s : spanReads) found = found || readsSource(s.r, src, copy);
    } else {
        // the spans starting before lo + n and ending after lo
        auto it = std::lower_bound(spanReads.begin(), spanReads.end(), lo - static_cast<int64_t>(maxSpan) + 1,
                                   [](const SpanRead& s, int64_t v) { return s.lo < v; });
        for (; !found && it != spanReads.end() && it->lo < lo + static_cast<int64_t>(n); ++it)
            if (it->lo + static_cast<int64_t>(it->n) > lo) found = readsSource(it->r, src, copy);
    }
    if (phorm_verify::enabled()) {
        bool full = false;
        for (const Read& r : otherReads) full = full || readsSource(r, src, copy);
        for (const SpanRead& s : spanReads) full = full || readsSource(s.r, src, copy);
        if (full != found)
            throw std::logic_error("CopyForward: the span index changed readElsewhere's answer for " +
                                   describeMemoryLocation(src) + " in " + fnName);
    }
    return found;
}

// A plain store of a register or an immediate at a constant address: what can be repeated
// at another address unchanged. Not a read-modify-write, a masked store or an indexed one.
static bool repeatableStore(const Instruction& w) {
    const bool registerStore = w.op == Op::MOV_MR || w.op == Op::MOVSD_MR || w.op == Op::MOVSS_MR;
    if (!registerStore && w.op != Op::MOV_MI) return false;
    if (registerStore && !x64::isVirtualReg(w.rs1)) return false;
    const MemOperand addr = memOperand(w);
    if (const RegAddr* r = std::get_if<RegAddr>(&addr)) return r->index == NO_REG && r->seg == 0;
    return std::holds_alternative<SlotAddr>(addr);
}

// The writes, latest first, that give every byte of `src` its value at the copy, all of
// them in the copy's block. Null when found; otherwise why not.
const char* CopyForwardRun::writesOf(CFGBlock* blk, int copyIdx, const MemoryLocation& src,
                                     std::vector<Write>& writes) const {
    const auto& ins = blk->irBlock->instructions;
    const uint64_t all = src.size == 64 ? ~uint64_t(0) : (uint64_t(1) << src.size) - 1;
    uint64_t covered = 0;
    for (int j = copyIdx - 1; j >= 0 && covered != all; --j) {
        const MemoryAccess* a = mssa.accessFor(blk, j);
        if (!a || a->kind != MemoryAccessKind::Def) continue;   // not a write
        const Instruction& w = ins[static_cast<size_t>(j)];
        if (w.op == OpRegistry::NOP) continue;
        if (a->loc.wildcard) {
            if (accessIsCall(a)) {
                if (mssa.callCanReach(src, a)) return "a call between may write it";
                continue;
            }
            if (w.op != OpRegistry::MEM_COPY) return "an opaque write between";
            const MemoryLocation into = rangeLoc(w.rs1, blk, static_cast<size_t>(j), rd, w.imm, cfg.function);
            if (alias(into, src, &mssa.escInfo) != AliasResult::NoAlias) return "another copy writes it";
            continue;
        }
        int64_t lo = 0;
        int64_t hi = 0;
        if (a->loc.imprecise || !exactOverlapWithin(src, a->loc, lo, hi)) {
            if (alias(a->loc, src, &mssa.escInfo) == AliasResult::NoAlias) continue;
            return "a write between whose bytes are not known";
        }
        if (lo == hi) continue;                                 // none of the copied bytes
        if (hi - lo != static_cast<int64_t>(a->loc.size)) return "a write straddles the copied range";
        const uint64_t bits = ((hi - lo == 64) ? ~uint64_t(0) : (uint64_t(1) << (hi - lo)) - 1) << lo;
        if ((bits & ~covered) == 0) continue;                   // every byte overwritten later
        if (w.op != OpRegistry::MEM_ZERO && !repeatableStore(w)) return "a write that is not a plain store or a zero fill";
        writes.push_back({j, lo, hi});
        covered |= bits;
    }
    return covered == all ? nullptr : "not wholly written in the copy's block";
}

// The index of the newest write before `copyIdx` that may touch `src`, when it is a
// MEM_COPY filling exactly `src`, all of it; -1 otherwise (no such write, or a different one
// first). A by-value argument is copied into a temporary and the temporary into the outgoing
// area (IRGen's copyArgumentToTempSlot, then stageMemoryArgs): this finds the first copy.
int CopyForwardRun::wholeCopyInto(CFGBlock* blk, int copyIdx, const MemoryLocation& src) const {
    const auto& ins = blk->irBlock->instructions;
    for (int j = copyIdx - 1; j >= 0; --j) {
        const MemoryAccess* a = mssa.accessFor(blk, j);
        if (!a || a->kind != MemoryAccessKind::Def) continue;
        const Instruction& w = ins[static_cast<size_t>(j)];
        if (w.op == OpRegistry::NOP) continue;
        if (!a->loc.wildcard) {
            if (alias(a->loc, src, &mssa.escInfo) == AliasResult::NoAlias) continue;
            return -1;
        }
        if (accessIsCall(a)) {
            if (mssa.callCanReach(src, a)) return -1;
            continue;
        }
        if (w.op != OpRegistry::MEM_COPY) return -1;
        const MemoryLocation into = rangeLoc(w.rs1, blk, static_cast<size_t>(j), rd, w.imm, cfg.function);
        if (alias(into, src, &mssa.escInfo) == AliasResult::NoAlias) continue;
        int64_t lo = 0;
        int64_t hi = 0;
        const bool whole = !into.imprecise && into.size == src.size &&
                           exactOverlapWithin(src, into, lo, hi) && lo == 0 && hi == static_cast<int64_t>(src.size);
        return whole ? j : -1;
    }
    return -1;
}

// Null when nothing in (from, to) of `blk` may write a byte of `s`; otherwise why not.
const char* CopyForwardRun::sourceUnwritten(CFGBlock* blk, int from, int to, const MemoryLocation& s) const {
    const auto& ins = blk->irBlock->instructions;
    for (int j = from + 1; j < to; ++j) {
        const MemoryAccess* a = mssa.accessFor(blk, j);
        if (!a || a->kind != MemoryAccessKind::Def) continue;
        const Instruction& w = ins[static_cast<size_t>(j)];
        if (w.op == OpRegistry::NOP) continue;
        if (!a->loc.wildcard) {
            if (alias(a->loc, s, &mssa.escInfo) != AliasResult::NoAlias) return "a write between may change the first copy's source";
            continue;
        }
        if (accessIsCall(a)) {
            if (mssa.callCanReach(s, a)) return "a call between may change the first copy's source";
            continue;
        }
        if (w.op != OpRegistry::MEM_COPY) return "an opaque write between the two copies";
        const MemoryLocation into = rangeLoc(w.rs1, blk, static_cast<size_t>(j), rd, w.imm, cfg.function);
        if (alias(into, s, &mssa.escInfo) != AliasResult::NoAlias) return "another copy between may change the first copy's source";
    }
    return nullptr;
}

bool CopyForwardRun::edited(CFGBlock* blk, int idx) const {
    for (const Edit& e : edits)
        if (e.blk == blk && e.idx == idx) return true;
    return false;
}

void CopyForwardRun::forward(CFGBlock* blk, int copyIdx) {
    const auto& ins = blk->irBlock->instructions;
    const Instruction& copy = ins[static_cast<size_t>(copyIdx)];
    auto decline = [&](const char* why) {
        CFG_DEBUG_PRINT("CopyForward", "  %s %s:%d keeps %s -- %s\n", fnName, blockId(blk).c_str(), copyIdx,
                        renderInstr(copy).c_str(), why);
    };
    if (copy.imm <= 0 || copy.imm > 64) return decline("longer than 64 bytes");
    if (!x64::isVirtualReg(copy.rs1)) return decline("its destination is not a virtual register");
    const MemoryLocation src = rangeLoc(copy.rs2, blk, static_cast<size_t>(copyIdx), rd, copy.imm, cfg.function);
    if (!isExactLocalRange(src)) return decline("its source is not an exact range of a local");
    if (mssa.escapedFrameSlots.count(src.frameSlot) || mssa.sretOnlySlots.count(src.frameSlot))
        return decline("the local's address leaves the function");
    const MemoryLocation dst = rangeLoc(copy.rs1, blk, static_cast<size_t>(copyIdx), rd, copy.imm, cfg.function);
    if (alias(dst, src, &mssa.escInfo) != AliasResult::NoAlias) return decline("its destination may be the local");
    if (readElsewhere(src, mssa.accessFor(blk, copyIdx))) return decline("the local is read elsewhere");

    // A COPY OF A COPY. When the local's bytes are all one earlier MEM_COPY's, from S, this
    // copy can read S itself, and the first copy, whose result nothing else reads, goes.
    // S must still hold those bytes here and must not be this copy's destination.
    if (const int first = wholeCopyInto(blk, copyIdx, src); first >= 0) {
        const Instruction& w = ins[static_cast<size_t>(first)];
        const MemoryLocation s = rangeLoc(w.rs2, blk, static_cast<size_t>(first), rd, w.imm, cfg.function);
        if (alias(dst, s, &mssa.escInfo) != AliasResult::NoAlias)
            return decline("the first copy's source may be its destination");
        if (const char* why = sourceUnwritten(blk, first, copyIdx, s)) return decline(why);
        if (edited(blk, first)) return decline("the first copy is already being rewritten");
        Instruction direct = copy;
        direct.rs2 = w.rs2;
        CFG_DEBUG_PRINT("CopyForward", "  %s %s:%d %s reads %s's source instead\n", fnName,
                        blockId(blk).c_str(), copyIdx, renderInstr(copy).c_str(), renderInstr(w).c_str());
        edits.push_back({blk, first, {Instr::nop()}});
        edits.push_back({blk, copyIdx, {direct}});
        return;
    }

    std::vector<Write> writes;
    if (const char* why = writesOf(blk, copyIdx, src, writes)) return decline(why);

    // Repeat them on the destination, in program order.
    InstrVec with;
    for (auto w = writes.rbegin(); w != writes.rend(); ++w) {
        Instruction again = ins[static_cast<size_t>(w->idx)];
        if (again.op == OpRegistry::MEM_ZERO) {
            again.rd = mint().mintLike(again.rd);                // its scratch, defined once
            again.rs1 = copy.rs1;
            if (w->lo != 0) {                                    // a fill takes no displacement
                again.rs1 = mint().mintLike(copy.rs1);
                with.push_back(Instr::lea_r(again.rs1, copy.rs1, static_cast<int32_t>(w->lo)));
            }
        } else {
            setMemOperand(again, RegAddr{copy.rs1, NO_REG, 0, static_cast<int32_t>(w->lo), 0});
        }
        with.push_back(again);
    }
    CFG_DEBUG_PRINT("CopyForward", "  %s %s:%d %s becomes %zu write(s) of its destination\n", fnName,
                    blockId(blk).c_str(), copyIdx, renderInstr(copy).c_str(), writes.size());
    edits.push_back({blk, copyIdx, std::move(with)});
}

// The edits, last index first within a block so each insertion leaves the indices of the
// ones still to apply in place.
bool CopyForwardRun::apply() {
    std::sort(edits.begin(), edits.end(), [](const Edit& a, const Edit& b) {
        return a.blk != b.blk ? a.blk->id < b.blk->id : a.idx > b.idx;
    });
    for (Edit& e : edits) {
        auto& ins = e.blk->irBlock->instructions;
        ins[static_cast<size_t>(e.idx)] = e.with[0];
        ins.insert(ins.begin() + e.idx + 1, e.with.begin() + 1, e.with.end());
    }
    return !edits.empty();
}

bool CopyForward::run(CFG& cfg, AnalysisManager& am) {
    static const bool on = kCopyForward.asBool();
    if (!on || !cfg.function) return false;
    auto mssaPtr = am.getResult<MemorySSAAnalysis>(cfg);
    auto rdPtr = am.getResult<ReachingDefsAnalysis>(cfg);
    CopyForwardRun r{cfg, *mssaPtr, *rdPtr, cfg.function->name.c_str()};
    r.collectReads();
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        const auto& ins = blk->irBlock->instructions;
        for (int i = 0; i < static_cast<int>(ins.size()); ++i)
            if (ins[static_cast<size_t>(i)].op == OpRegistry::MEM_COPY) r.forward(blk.get(), i);
    }
    const bool changed = r.apply();
    if (changed) am.invalidate(ChangeKind::Instrs);
    return changed;
}
