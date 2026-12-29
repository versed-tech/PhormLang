#include <transphorm/cfg/transforms/copy_forward.h>

#include <inphorm/x64_regs.h>   // x64::isVirtualReg

#include <platphorm/flag_registry.h>   // Flag

#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>
#include <transphorm/op_registry.h>
#include <transphorm/type_info.h>   // TypeInfo (a returned local's size and alignment)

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
#include <string>
#include <utility>
#include <variant>
#include <vector>

Flag kCopyForward{"copy-forward", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                  "replace a local temporary's one whole copy: repeat its writes on the destination, or return its call into it"};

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
    bool readsReturnedLocal(const Read& r, const MemoryLocation& src, const MemoryAccess* copy) const;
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
    bool readElsewhere(const MemoryLocation& src, const MemoryAccess* copy, const MemoryAccess* writer) const;
    const char* callSlot(CFGBlock* blk, int copyIdx, const MemoryLocation& src, const MemoryLocation& dst);
    VReg addressAt(const InstrVec& ins, int before, int at, VReg v, InstrVec& out);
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
        if (isAggregateCopy(in.op)) {
            addRead(a, rangeLoc(in.rs2, a->block, static_cast<size_t>(a->instrIndex), rd,
                                aggregateExtent(in), cfg.function));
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

// For the call slot, whose source is a local only one call's hidden return pointer leaves the
// function through: a load through a pointer the caller did not derive from that local cannot
// read it. alias() answers MayAlias there (pointerReachWhy: the call writes the slot through
// its pointer), but that call is the writer being moved, and no callee can retain the pointer
// (MemorySSAResult::callCanReach), so the only other pointers to the local are the caller's
// own derivations from its address. Loads through the world pointer in the robots narrowphase
// kept every pair result's 5 KB copy.
bool CopyForwardRun::readsReturnedLocal(const Read& r, const MemoryLocation& src, const MemoryAccess* copy) const {
    if (!readsSource(r, src, copy)) return false;
    if (r.loc.wildcard || r.loc.frameSlot >= 0 || r.loc.root == NO_REG) return true;
    const auto it = mssa.escInfo.slotDerivedAddrs.find(r.loc.root);
    return it != mssa.escInfo.slotDerivedAddrs.end() && it->second == src.frameSlot;
}

// Does anything but `copy` read a byte of `src` (an exact range of a local, forward's)? A call
// that can reach it counts, except `writer` (null: none), the call returning into it.
bool CopyForwardRun::readElsewhere(const MemoryLocation& src, const MemoryAccess* copy,
                                   const MemoryAccess* writer) const {
    if (readsAll) {
        CFG_DEBUG_PRINT("CopyForward", "  %s: an opaque access reads every local\n", fnName);
        return true;
    }
    for (const MemoryAccess* c : calls)
        if (c != writer && mssa.callCanReach(src, c)) {
            CFG_DEBUG_PRINT("CopyForward", "  %s: %s can reach %s\n", fnName,
                            renderInstr(c->block->irBlock->instructions[static_cast<size_t>(c->instrIndex)]).c_str(),
                            describeMemoryLocation(src).c_str());
            return true;
        }
    // With a writer, the source is that call's returned local (readsReturnedLocal).
    auto reads = [&](const Read& r) {
        return writer ? readsReturnedLocal(r, src, copy) : readsSource(r, src, copy);
    };
    bool found = false;
    for (const Read& r : otherReads) found = found || reads(r);
    int64_t lo = 0;
    uint32_t n = 0;
    if (!boundedSpan(src, lo, n)) {
        for (const SpanRead& s : spanReads) found = found || reads(s.r);
    } else {
        // the spans starting before lo + n and ending after lo
        auto it = std::lower_bound(spanReads.begin(), spanReads.end(), lo - static_cast<int64_t>(maxSpan) + 1,
                                   [](const SpanRead& s, int64_t v) { return s.lo < v; });
        for (; !found && it != spanReads.end() && it->lo < lo + static_cast<int64_t>(n); ++it)
            if (it->lo + static_cast<int64_t>(it->n) > lo) found = reads(it->r);
    }
    if (phorm_verify::enabled()) {
        bool full = false;
        for (const Read& r : otherReads) full = full || reads(r);
        for (const SpanRead& s : spanReads) full = full || reads(s.r);
        if (full != found)
            throw std::logic_error("CopyForward: the span index changed readElsewhere's answer for " +
                                   describeMemoryLocation(src) + " in " + fnName);
    }
    if (found && cfgDebugActive()) {
        auto report = [&](const Read& r) {
            if (!reads(r)) return false;
            CFG_DEBUG_PRINT("CopyForward", "  %s: %s reads %s (%s)\n", fnName,
                            r.acc ? renderInstr(r.acc->block->irBlock->instructions[static_cast<size_t>(r.acc->instrIndex)]).c_str()
                                  : "a load",
                            describeMemoryLocation(src).c_str(), describeMemoryLocation(r.loc).c_str());
            return true;
        };
        bool shown = false;
        for (const Read& r : otherReads) shown = shown || report(r);
        for (const SpanRead& s : spanReads) shown = shown || report(s.r);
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
            if (!isAggregateCopy(w.op)) return "an opaque write between";
            const MemoryLocation into = rangeLoc(w.rs1, blk, static_cast<size_t>(j), rd, aggregateExtent(w),
                                                 cfg.function);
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

// The value `v` has at ins[at] (it is used there), computed at ins[before] instead: `v` itself
// when no instruction in (before, at) defines it; else its LEA there, made again into `out` over
// its inputs at `before` (SSA: the one def). NO_REG when some def there is not a LEA.
VReg CopyForwardRun::addressAt(const InstrVec& ins, int before, int at, VReg v, InstrVec& out) {
    for (int j = before + 1; j < at; ++j) {
        const Instruction& d = ins[static_cast<size_t>(j)];
        if (d.rd != v) continue;
        if (d.op != Op::LEA_R) return NO_REG;
        Instruction again = d;
        for (VReg* in : { &again.rs1, &again.rs2 }) {
            if (*in == NO_REG) continue;
            *in = addressAt(ins, before, j, *in, out);
            if (*in == NO_REG) return NO_REG;
        }
        again.rd = mint().mintLike(d.rd);
        out.push_back(again);
        return again.rd;
    }
    return v;
}

// THE CALL SLOT (LLVM MemCpyOpt's call-slot optimization): `t = f(...); d = t;`, where the
// local t is written only by f, as its hidden return destination, and read only by this
// copy. f returns into d instead and the copy goes. Sound when f can neither read nor write
// d (MemorySSA's callCanReach for that call: d's address never leaves the function, and
// is no other call's return destination it could be confused with), nothing between the
// call and the copy touches t or d, and d is aligned as f's return type. Bytes f leaves
// unwritten (a `noinit` result) keep d's old value instead of t's: undefined either way.
// Null when the edits are recorded; otherwise why not.
const char* CopyForwardRun::callSlot(CFGBlock* blk, int copyIdx, const MemoryLocation& src,
                                     const MemoryLocation& dst) {
    const auto& ins = blk->irBlock->instructions;
    const Instruction& copy = ins[static_cast<size_t>(copyIdx)];
    if (!isExactLocalRange(src) || src.offset != 0) return "its source is not the start of a local";
    const TypeInfo* rt = localObjectType(src, cfg.function);
    if (!rt || rt->size != static_cast<uint64_t>(copy.imm)) return "its source is not a whole local";
    const auto writers = mssa.sretWriters.find(src.frameSlot);
    if (!mssa.sretOnlySlots.count(src.frameSlot) || writers == mssa.sretWriters.end() || writers->second.size() != 1)
        return "its source is not one call's return destination alone";
    if (!isExactLocalRange(dst)) return "its destination is not an exact range of a local";
    const TypeInfo* dt = localObjectType(dst, cfg.function);
    if (!dt || rt->alignment == 0 || dt->alignment < rt->alignment || dst.offset % static_cast<int64_t>(rt->alignment) != 0)
        return "its destination is not aligned as the returned value";

    // The call: the newest access before the copy that touches the local. Nothing between
    // may touch the destination either (a read there would see the new value).
    int callIdx = -1;
    for (int j = copyIdx - 1; j >= 0 && callIdx < 0; --j) {
        const MemoryAccess* a = mssa.accessFor(blk, j);
        if (!a || ins[static_cast<size_t>(j)].op == OpRegistry::NOP) continue;
        if (accessIsCall(a)) {
            if (writers->second.count(MemorySSAResult::key(blk, j))) {
                callIdx = j;
                continue;
            }
            if (mssa.callCanReach(dst, a)) return "a call between may touch the destination";
            continue;   // the local: its one writer's alone
        }
        if (a->loc.wildcard) return "an opaque access between the call and the copy";
        if (alias(a->loc, dst, &mssa.escInfo) != AliasResult::NoAlias ||
            alias(a->loc, src, &mssa.escInfo) != AliasResult::NoAlias)
            return "an access between the call and the copy touches the local or the destination";
    }
    if (callIdx < 0) return "the call returning into the local is not in the copy's block";
    const MemoryAccess* callAcc = mssa.accessFor(blk, callIdx);
    if (mssa.callCanReach(dst, callAcc)) return "the call may read or write the destination";
    if (readElsewhere(src, mssa.accessFor(blk, copyIdx), callAcc)) return "the local is read elsewhere";
    if (edited(blk, callIdx)) return "the call is already being rewritten";

    // The destination's address at the call: defined before it, or by LEAs between the two
    // (`o.s`: the slot's, then +8), made again ahead of the call over the same inputs.
    InstrVec atCall;
    const VReg dstAddr = addressAt(ins, callIdx, copyIdx, copy.rs1, atCall);
    if (dstAddr == NO_REG) return "the destination's address is not LEAs over values from before the call";
    Instruction call = ins[static_cast<size_t>(callIdx)];
    call.callArgs[0] = dstAddr;
    atCall.push_back(call);
    CFG_DEBUG_PRINT("CopyForward", "  %s %s:%d %s: %s returns into its destination\n", fnName,
                    blockId(blk).c_str(), copyIdx, renderInstr(copy).c_str(), renderInstr(call).c_str());
    edits.push_back({blk, callIdx, std::move(atCall)});
    edits.push_back({blk, copyIdx, {Instr::nop()}});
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
    auto decline = [&](const std::string& why) {
        CFG_DEBUG_PRINT("CopyForward", "  %s %s:%d keeps %s -- %s\n", fnName, blockId(blk).c_str(), copyIdx,
                        renderInstr(copy).c_str(), why.c_str());
    };
    if (copy.imm <= 0) return decline("no bytes");
    if (!x64::isVirtualReg(copy.rs1)) return decline("its destination is not a virtual register");
    const MemoryLocation src = rangeLoc(copy.rs2, blk, static_cast<size_t>(copyIdx), rd, copy.imm, cfg.function);
    const MemoryLocation dst = rangeLoc(copy.rs1, blk, static_cast<size_t>(copyIdx), rd, copy.imm, cfg.function);
    const char* noCallSlot = callSlot(blk, copyIdx, src, dst);
    if (!noCallSlot) return;
    if (copy.imm > 64) return decline(std::string("longer than 64 bytes; no call slot: ") + noCallSlot);
    if (!isExactLocalRange(src)) return decline("its source is not an exact range of a local");
    if (mssa.escapedFrameSlots.count(src.frameSlot) || mssa.sretOnlySlots.count(src.frameSlot))
        return decline(std::string("the local's address leaves the function; no call slot: ") + noCallSlot);
    if (alias(dst, src, &mssa.escInfo) != AliasResult::NoAlias) return decline("its destination may be the local");
    if (readElsewhere(src, mssa.accessFor(blk, copyIdx), nullptr)) return decline("the local is read elsewhere");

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
            again.setFieldTag(0);   // the destination may be another type's storage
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
