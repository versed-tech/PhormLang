#include <transphorm/cfg/transforms/dead_store.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>   // isAggregateCopy, aggregateExtent
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>   // classifyZeroTier

#include <transphorm/cfg/analyses/memory_location.h>
#include <transphorm/cfg/analyses/memory_ssa.h>
#include <transphorm/cfg/analyses/post_dominance.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/reaching_defs.h>   // rangeLoc: a MEM_COPY's own operands
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/zero_stores.h>
#include <transphorm/cfg/verify.h>
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <bit>
#include <deque>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include <unordered_set>

// Does this store write directly into one of `slots` (slot-form, by packed id)?
static bool storesToSlotIn(const Instruction& st, const std::unordered_set<uint32_t>& slots) {
    const MemOperand addr = accessOperand(st);
    const SlotAddr* s = std::get_if<SlotAddr>(&addr);
    return s && slots.count(s->slot.raw) != 0;
}

// The stores one block has written that nothing has read or overwritten yet, indexed so
// that a PRECISE access asks `alias()` only about the stores it may alias. Scanning every
// pending store per access would make the pass quadratic in a block of stores to disjoint
// bytes (a constant array's initializer: 10,000 stores, 50 million queries, 0.8 s a run).
// LLVM and gcc bound that scan with a step budget instead (dse-memoryssa-walklimit 90,
// dse-max-alias-queries-per-store 256), which gives up the stores past it; this keeps
// every one.
//
// Every entry is precise (phase 1 tracks nothing else), and between two precise
// locations `alias()` decides:
//   SAME BASE (memoryBaseClass equal): NoAlias whenever the byte ranges, in
//     comparisonOffset's coordinate, do not overlap. So a BASE BUCKET ordered by that
//     offset hands back the only entries worth a query: those whose range overlaps.
//   DIFFERENT BASES: from facts of the two bases and the two type classes, never the
//     offsets -- with one exception, isLoadedFromExactly(x, entry), which compares x's
//     loaded-from offset with the entry's own offset. So entries sharing every such
//     fact form a VERDICT GROUP that one query on a representative decides, apart from
//     the members at that one offset, which are NoAlias.
// The exact base identity (root, frame slot) is part of a group's key and not just the
// base class: for a pointer against a Local, `pointerMayReachSlot` reads the Local's own
// slot id, so two Locals are one base but not one verdict.
//
// Under PHORM_VERIFY every indexed answer is checked against the full scan, so a change
// to `alias()` that breaks one of the two facts above is a finding, not a miscompile.
class PendingStores {
public:
    // `covered`: the bytes of the store (one bit each, for a store of at most 64) that later
    // exact stores into the same base have overwritten -- several field stores over one
    // `mem_zero` kill it together, where no single one is a MustAlias overwrite.
    struct Entry { MemoryLocation loc; int idx; bool live; uint64_t covered; };

    PendingStores(const EscapeInfo* esc, const char* function) : esc_(esc), function_(function) {}

    void add(const MemoryLocation& loc, int idx) {
        const size_t e = entries_.size();
        entries_.push_back({loc, idx, true, 0});
        Bucket& b = buckets_[memoryBaseClass(loc)];
        b.maxSize = std::max<uint32_t>(b.maxSize, loc.size);
        const GroupKey key{memoryBaseKey(loc), static_cast<uint8_t>(loc.accessClass), loc.allocSite,
                           loc.loadedFromRoot, loc.loadedFromOffset, loc.fieldTag};
        auto [git, fresh] = groupIds_.emplace(key, groups_.size());
        if (fresh) groups_.push_back(Group{memoryBaseClass(loc), {}});
        Group& g = groups_[git->second];
        places_.push_back({b.byOffset.emplace(comparisonOffset(loc), e), git->second,
                           g.byOffset.emplace(loc.offset, e)});
    }

    void drop(size_t e) {
        if (!entries_[e].live) return;
        entries_[e].live = false;
        const Place& p = places_[e];
        buckets_[memoryBaseClass(entries_[e].loc)].byOffset.erase(p.inBucket);
        groups_[p.group].byOffset.erase(p.inGroup);
    }

    // Drop every live entry `pred` holds for: the full scan, for an access the index
    // cannot answer (a call, a wildcard, an imprecise location).
    template <class P> void dropIf(P&& pred) {
        for (size_t e = 0; e < entries_.size(); ++e)
            if (entries_[e].live && pred(entries_[e])) drop(e);
    }

    void clear() { for (size_t e = 0; e < entries_.size(); ++e) drop(e); }

    // Mark bytes [lo, hi) of entry `e` overwritten; true once every byte of it is.
    bool cover(size_t e, int64_t lo, int64_t hi) {
        Entry& en = entries_[e];
        for (int64_t b = lo; b < hi; ++b) en.covered |= uint64_t(1) << b;
        const uint64_t all = en.loc.size == 64 ? ~uint64_t(0) : (uint64_t(1) << en.loc.size) - 1;
        return en.covered == all;
    }

    // Every entry in the order it was added, dropped ones included (`live` false).
    const std::vector<Entry>& entries() const { return entries_; }
    const Entry& at(size_t e) const { return entries_[e]; }

    // The live entries a PRECISE `x` may alias, each with its `alias()` answer, asked in
    // the order the caller would ask it (`xFirst`: alias(x, entry), else alias(entry, x)).
    // Every entry not returned is NoAlias.
    std::vector<std::pair<size_t, AliasResult>> mayAlias(const MemoryLocation& x, bool xFirst) {
        auto ask = [&](const MemoryLocation& en) {
            return xFirst ? alias(x, en, esc_) : alias(en, x, esc_);
        };
        std::vector<std::pair<size_t, AliasResult>> out;
        const MemoryBaseClass xc = memoryBaseClass(x);
        auto bit = buckets_.find(xc);
        if (bit != buckets_.end() && !bit->second.byOffset.empty()) {
            const int64_t off = comparisonOffset(x);
            const auto& m = bit->second.byOffset;
            for (auto it = m.lower_bound(off - static_cast<int64_t>(bit->second.maxSize) + 1);
                 it != m.end() && it->first < off + static_cast<int64_t>(x.size); ++it) {
                const AliasResult ar = ask(entries_[it->second].loc);
                if (ar != AliasResult::NoAlias) out.push_back({it->second, ar});
            }
        }
        for (const Group& g : groups_) {
            if (g.byOffset.empty() || g.cls == xc) continue;
            // isLoadedFromExactly(x, member): the members at x's loaded-from offset are
            // NoAlias, and the representative must be another member.
            const bool split = x.loadedFromRoot != NO_REG && g.cls.kind == 0 &&
                               g.cls.id == static_cast<int64_t>(x.loadedFromRoot.num());
            auto rep = g.byOffset.begin();
            while (split && rep != g.byOffset.end() && rep->first == x.loadedFromOffset) ++rep;
            if (rep == g.byOffset.end()) continue;
            const AliasResult ar = ask(entries_[rep->second].loc);
            if (ar == AliasResult::NoAlias) continue;
            if (ar == AliasResult::MustAlias)
                throw std::logic_error(std::string("DSE: alias() called two locations on different "
                                                   "bases MustAlias in ") + function_ + ": " +
                                       describeMemoryLocation(entries_[rep->second].loc) + " and " +
                                       describeMemoryLocation(x));
            for (const auto& [o, e] : g.byOffset)
                if (!(split && o == x.loadedFromOffset)) out.push_back({e, ar});
        }
        if (phorm_verify::enabled()) { CFG_PASS_TIME("Verify::DseAliasScan"); verifyAgainstScan(x, out, ask); }
        return out;
    }

private:
    struct Bucket { std::multimap<int64_t, size_t> byOffset; uint32_t maxSize = 0; };
    struct Group { MemoryBaseClass cls; std::multimap<int64_t, size_t> byOffset; };
    using GroupKey = std::tuple<uint64_t, uint8_t, uint64_t, VReg, int64_t, uint32_t>;
    struct Place {
        std::multimap<int64_t, size_t>::iterator inBucket;
        size_t group;
        std::multimap<int64_t, size_t>::iterator inGroup;
    };

    template <class Ask>
    void verifyAgainstScan(const MemoryLocation& x, const std::vector<std::pair<size_t, AliasResult>>& got,
                           Ask& ask) {
        std::map<size_t, AliasResult> indexed(got.begin(), got.end());
        for (size_t e = 0; e < entries_.size(); ++e) {
            if (!entries_[e].live) continue;
            const AliasResult want = ask(entries_[e].loc);
            auto it = indexed.find(e);
            const AliasResult have = it == indexed.end() ? AliasResult::NoAlias : it->second;
            if (want == have) continue;
            auto name = [](AliasResult r) {
                return r == AliasResult::NoAlias ? "NoAlias" : r == AliasResult::MustAlias ? "MustAlias" : "MayAlias";
            };
            phorm_verify::record("DSE", function_, "pending store at " + std::to_string(entries_[e].idx),
                                 "the pending-store index agrees with alias()",
                                 describeMemoryLocation(entries_[e].loc) + " vs " + describeMemoryLocation(x) +
                                     ": alias() " + name(want) + ", index " + name(have));
        }
    }

    const EscapeInfo* esc_;
    const char* function_;
    std::vector<Entry> entries_;
    std::vector<Place> places_;
    std::map<MemoryBaseClass, Bucket> buckets_;
    // A deque, not a vector: places_ holds iterators into each group's map, and a vector
    // that grows may copy the maps rather than move them, leaving those iterators dangling.
    std::deque<Group> groups_;
    std::map<GroupKey, size_t> groupIds_;
};

std::vector<DependencyRunner> DeadStoreElimination::dependencies() {
    // ReachabilityAnalysis for the live-block gate; PostDominanceAnalysis for the
    // cross-block escape pre-check; MemorySSA (which pulls Dominance/ReachingDefs/
    // Escape) is fetched lazily in run().
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis),
             CFG2_ANALYSIS_DEP(PostDominanceAnalysis) };
}

// A location this pass can reason about exactly.
bool dsePrecise(const MemoryLocation& L) {
    return !L.imprecise && !L.wildcard && L.size != 0 && hasKnownBase(L);
}

std::vector<CFGBlock*> dseReachableSuccs(const CFGBlock* b) {
    std::vector<CFGBlock*> s;
    for (CFGBlock* x : b->successors) if (x->reachable) s.push_back(x);
    return s;
}

const Instruction& dseInstrOf(const MemoryAccess* a) {
    return a->block->irBlock->instructions[a->instrIndex];
}

// The pass's state over one function, and its steps (DeadStoreElimination::run is the
// driver).
struct DseRun {
    CFG& cfg;
    const MemorySSAResult& mssa;
    const EscapeInfo& esc;
    const ReachingDefsResult& rd;
    const char* fnName;
    // Every precise store, by the bytes it writes (mustAliasKey): a store's MustAlias
    // overwrites are all in its own group. By memoryBaseKey, which gives each Local its own
    // key, an overwrite spelled through another Local id (a field's own byte id against a lea
    // of its struct's slot plus the field offset) was in another group, and the store kept.
    std::map<MustAliasKey, std::vector<std::pair<CFGBlock*, MemoryLocation>>> storesByBytes{};
    // Why the deadToExit walk declined, for the live-out trace.
    std::string dteBail{};
    bool changed{};
    struct Trim { CFGBlock* blk; int idx; InstrVec with; };
    std::vector<Trim> trims{};
    std::optional<VRegMinter> minter{};

    bool useReads(const MemoryAccess* use, const MemoryLocation& L) const;
    MemoryLocation copyOperand(const MemoryAccess* a, VReg base) const;
    bool wildcardReads(const MemoryAccess* a, const MemoryLocation& L) const;
    void indexStores();
    bool crossBlockDead(const MemoryLocation& L, CFGBlock* Bs1) const;
    bool deadToExit(const MemoryLocation& L, CFGBlock* Bs1);
    void killStore(CFGBlock* blk, int deadIdx, int byIdx, const char* how);
    VRegMinter& mint();
    void planTrim(CFGBlock* blk, const PendingStores::Entry& p);
    void scanBlockStores(CFGBlock* blk, PendingStores& tracked);
    void settleLiveOut(CFGBlock* blk, PendingStores& tracked);
    void killUnreadLocals();
    void applyTrims();
};

// "Is this wildcard Def a CALL, so `callCanReach` can excuse it?" is
// `accessIsCall` (memory_ssa.h), which the clobber walk asks too; the reasoning
// for why only a call qualifies lives on that declaration.
// Does this Use READ L? A PURE call is a wildcard Use, and it reads only what it can
// name -- a slot whose address never left the function is not that. The excuse a
// wildcard Def (an impure call) gets below, so a call does not keep MORE stores
// alive for being pure.
bool DseRun::useReads(const MemoryAccess* use, const MemoryLocation& L) const {
    if (use->loc.wildcard && accessIsCall(use)) return mssa.callCanReach(L);
    return alias(use->loc, L, &esc) != AliasResult::NoAlias;
}

// A MEM_COPY reads its source and writes its destination; MemorySSA carries one
// location per node, so it is a wildcard there and each operand is resolved here.
// MEM_COPY_N's operands are imprecise on their roots (a runtime extent).
MemoryLocation DseRun::copyOperand(const MemoryAccess* a, VReg base) const {
    const Instruction& in = dseInstrOf(a);
    return rangeLoc(base, a->block, static_cast<size_t>(a->instrIndex), rd,
                    aggregateExtent(in), cfg.function);
}

// May this wildcard, NON-call Def READ L? MemorySSA gives a MEM_COPY one wildcard node
// because it has two locations, but it reads exactly its SOURCE range, which the
// instruction names: resolve it and read only what may touch L. `B = A` still keeps
// `A[0] = 10` alive (buffers_selftest), but a copy between two other objects does not
// (LLVM's DSE treats a memcpy as a read of its source location, not of all memory). A
// MEM_ZERO / MEM_FILL read nothing. Anything else (#asm) reads everything.
bool DseRun::wildcardReads(const MemoryAccess* a, const MemoryLocation& L) const {
    const Instruction& in = dseInstrOf(a);
    if (isAggregateFill(in.op)) return false;
    if (isAggregateCopy(in.op))
        return alias(copyOperand(a, in.rs2), L, &esc) != AliasResult::NoAlias;
    return true;
}

// Index every precise store's block by the bytes it writes, for the cross-block
// pre-filter ("does a MustAlias store post-dominate the start?"): a group holds
// exactly the stores that may be MustAlias overwrites of one another.
void DseRun::indexStores() {
    for (const auto& acc : mssa.accesses) {
        if (acc->kind == MemoryAccessKind::Def && dsePrecise(acc->loc))
            storesByBytes[mustAliasKey(acc->loc)].push_back({acc->block, acc->loc});
    }
}

// A live-out precise store at (Bs1, i1) writing L is dead cross-block iff every
// forward path from Bs1 reaches a MustAlias overwrite of L before any
// may-aliasing read / call / partial store, and before a function exit. Bs1
// itself being re-reached (a loop back-edge to the start) is bailed.
bool DseRun::crossBlockDead(const MemoryLocation& L, CFGBlock* Bs1) const {
    // Pre-filter: some MustAlias-L store must post-dominate Bs1 (necessary --
    // otherwise a path runs to exit with L never overwritten).
    bool postDomKill = false;
    auto rootIt = storesByBytes.find(mustAliasKey(L));
    if (rootIt != storesByBytes.end()) {
        for (const auto& bs : rootIt->second) {
            if (bs.first != Bs1 &&
                alias(L, bs.second, &esc) == AliasResult::MustAlias &&
                PostDominanceAnalysis::postDominates(bs.first, Bs1)) {
                postDomKill = true;
                break;
            }
        }
    }
    if (!postDomKill) return false;

    // Forward CFG walk over successor blocks; confirm no read before the kill.
    std::unordered_set<const CFGBlock*> visited;
    std::vector<CFGBlock*> work = dseReachableSuccs(Bs1);
    while (!work.empty()) {
        CFGBlock* B = work.back();
        work.pop_back();
        if (B == Bs1) return false;            // looped back to the start: bail
        if (!visited.insert(B).second) continue;
        if (!B->irBlock) continue;

        bool killed = false;
        auto& instrs = B->irBlock->instructions;
        for (int idx = 0; idx < static_cast<int>(instrs.size()); ++idx) {
            const MemoryAccess* acc = mssa.accessFor(B, idx);
            if (!acc) continue;
            if (acc->kind == MemoryAccessKind::Use) {
                if (useReads(acc, L)) return false;  // read
                continue;
            }
            if (acc->kind != MemoryAccessKind::Def) continue;
            if (acc->loc.wildcard) return false;            // call may read L
            AliasResult ar = alias(acc->loc, L, &esc);
            if (ar == AliasResult::MustAlias) { killed = true; break; }  // overwrite
            if (ar == AliasResult::MayAlias) return false;  // partial overwrite
            // NoAlias store: leaves L untouched, keep scanning.
        }
        if (killed) continue;                  // this path ended at an overwrite

        std::vector<CFGBlock*> succs = dseReachableSuccs(B);
        if (succs.empty()) return false;       // reached an exit unclobbered: live
        for (CFGBlock* s : succs)
            if (!visited.count(s)) work.push_back(s);
    }
    return true;     // every path overwrote L before any read/exit
}

// A store is dead when NOTHING READS IT AGAIN -- the kill the overwrite-based
// analysis above cannot express. Same forward walk as crossBlockDead with two
// differences: reaching a function exit is SUCCESS (nobody read it), and a
// CALL only counts as a reader when the slot's address escaped to it.
//
// This is the shape peeled self-recursion leaves behind. In `tre_escape` each
// expanded level stores into the PREVIOUS level's slot, and once the
// recursion is peeled nothing reads those slots again:
//     entry:2   [slot#..917] sz=4     <- read back at if.end, so LIVE
//     if.end:2  [slot#..917] sz=4     <- nobody reads it: DEAD
//     if.end:7  [slot#..921] sz=4     <- DEAD
//     if.end:7  [slot#..925] sz=4     <- address goes to the call: LIVE
// gcc removes exactly these (its peeled body stores once, at level 0) and is
// 1.6x ahead of the version that keeps them.
bool DseRun::deadToExit(const MemoryLocation& L, CFGBlock* Bs1) {
    dteBail.clear();
    if (!dsePrecise(L)) { dteBail = "imprecise"; return false; }
    if (mssa.callCanReach(L)) { dteBail = "a call can reach it"; return false; }
    auto bail = [&](const char* why, const CFGBlock* B, int idx) {
        if (cfgDebugActive())
            dteBail = std::string(why) + " at " + blockId(B) + ":" + std::to_string(idx) +
                      (idx >= 0 ? " " + renderInstr(B->irBlock->instructions[idx]) : "");
        return false;
    };

    std::unordered_set<const CFGBlock*> visited;
    std::vector<CFGBlock*> work = dseReachableSuccs(Bs1);
    while (!work.empty()) {
        CFGBlock* B = work.back();
        work.pop_back();
        if (B == Bs1) return bail("loops back to the store's block", B, -1);
        if (!visited.insert(B).second) continue;
        if (!B->irBlock) continue;

        auto& instrs = B->irBlock->instructions;
        for (int idx = 0; idx < static_cast<int>(instrs.size()); ++idx) {
            const MemoryAccess* acc = mssa.accessFor(B, idx);
            if (!acc) continue;
            if (acc->kind == MemoryAccessKind::Use) {
                if (useReads(acc, L)) return bail("read", B, idx);
                continue;
            }
            if (acc->kind != MemoryAccessKind::Def) continue;
            // A wildcard Def is "all memory". A CALL is excused by `callCanReach`
            // (the callee cannot name a slot whose address never left the
            // function); anything else reads what `wildcardReads` says.
            if (acc->loc.wildcard) {
                if (accessIsCall(acc)) continue;
                if (wildcardReads(acc, L)) return bail("a wildcard access reads it", B, idx);
                continue;
            }
            // Another store to the same place does not resurrect this one,
            // and a partial overlap leaves bytes nobody reads either. Only a
            // READ keeps it alive, so stores are simply not interesting here.
        }
        for (CFGBlock* s : dseReachableSuccs(B))
            if (!visited.count(s)) work.push_back(s);
    }
    return true;     // every path reached an exit with no read of L
}

void DseRun::killStore(CFGBlock* blk, int deadIdx, int byIdx, const char* how) {
    blk->irBlock->instructions[deadIdx] = Instr::nop();
    CFG_DEBUG_PRINT("DSE", "  %s dead store %s:%d %s idx %d\n",
                    fnName, blockId(blk).c_str(), deadIdx, how, byIdx);
    changed = true;
}

VRegMinter& DseRun::mint() { if (!minter) minter.emplace(cfg); return *minter; }

// A fill later stores have partly overwritten keeps only its live bytes. A covered
// byte is dead from the moment it is covered: the covering store wrote it before any
// read, and a store that later dies does so only because it, too, was overwritten
// unread or is never read. So the fill shrinks to the span from its first live byte
// to its last -- LLVM's tryToShortenBegin / End and gcc's maybe_trim_memstar_call,
// which also trim only the ends; an interior hole stays zeroed. The span becomes
// MEM_ZERO's own scalar expansion at its offset when it fits that tier (MEM_ZERO has
// no displacement), else a shorter MEM_ZERO of the SAME tier, behind an LEA when its
// head moved: the scratch's register class follows the tier. Applied after every scan, since an inserted
// instruction moves the indices MemorySSA answers by.
void DseRun::planTrim(CFGBlock* blk, const PendingStores::Entry& p) {
    const Instruction& fill = blk->irBlock->instructions[p.idx];
    const size_t size = p.loc.size;
    const uint64_t all = size == 64 ? ~uint64_t(0) : (uint64_t(1) << size) - 1;
    const uint64_t live = all & ~p.covered;
    if (live == 0)
        throw std::logic_error(std::string("DSE: a fully covered fill survived in ") + fnName);
    // The head rounds down to a qword, as LLVM's tryToShorten keeps the destination's
    // alignment: a trimmed head that lands mid-qword stores no fewer chunks, only
    // misaligned ones (a struct's live padding after an `int` started the span at +4).
    const int first = std::countr_zero(live) & ~7;
    const size_t n = static_cast<size_t>(63 - std::countl_zero(live) - first + 1);
    if (first == 0 && n == size) return;              // only interior holes
    const ZeroTier tier = classifyZeroTier(n);
    InstrVec with;
    if (tier == ZeroTier::Scalar) {
        appendScalarZeroStores(with, fill.rs1, first, n, mint().mint(8, false));
    } else {
        if (tier != classifyZeroTier(size)) return;
        Instruction z = fill;
        z.imm = static_cast<int64_t>(n);
        if (first != 0) {
            const VReg at = mint().mintLike(fill.rs1);
            with.push_back(Instr::lea_r(at, fill.rs1, first));
            z.rs1 = at;
        }
        with.push_back(z);
    }
    CFG_DEBUG_PRINT("DSE", "  %s fill %s:%d trimmed to [%d, %d) of %d bytes\n",
                    fnName, blockId(blk).c_str(), p.idx, first,
                    first + static_cast<int>(n), static_cast<int>(size));
    trims.push_back({blk, p.idx, std::move(with)});
}

// Phase 1, within one block: a store a later MustAlias store overwrites before any read
// is dead; what stays tracked at the end of the block is live out of it.
void DseRun::scanBlockStores(CFGBlock* blk, PendingStores& tracked) {
    using Pending = PendingStores::Entry;
    auto& instrs = blk->irBlock->instructions;

    for (int idx = 0; idx < static_cast<int>(instrs.size()); ++idx) {
        const MemoryAccess* acc = mssa.accessFor(blk, idx);
        if (!acc) continue;

        if (acc->kind == MemoryAccessKind::Use) {
            // A load observes memory: any store it MAY-alias is read -> live;
            // stop tracking it (a store read on this path is never dead).
            // useReads is alias() for anything but a wildcard call, so a
            // precise load asks the index.
            if (!acc->loc.wildcard && dsePrecise(acc->loc)) {
                for (const auto& [e, ar] : tracked.mayAlias(acc->loc, true)) tracked.drop(e);
            } else {
                tracked.dropIf([&](const Pending& p){ return useReads(acc, p.loc); });
            }
            continue;
        }
        if (acc->kind != MemoryAccessKind::Def) continue;   // Phi/LiveOnEntry never sit mid-block

        if (acc->loc.wildcard) {
            // CALL: clobbers AND may read all memory -- but only the memory
            // the callee can NAME. A frame slot whose address never left the
            // function is not that, so such stores stay tracked across the
            // call and can still die at phase 2. Everything else is dropped.
            //
            // This is the same `callCanReach` refinement the cross-block walk
            // uses, and it has to be here too: a store in the SAME BLOCK as
            // the call never reaches phase 2 otherwise. In tre_escape that is
            // the difference between killing one of the two dead stores and
            // killing both.
            //
            // ONLY for a real call, for the reason accessIsCall states:
            // MEM_COPY and friends read memory they name themselves, so no
            // escape proof excuses them: a tracked store they may READ drops
            // (`wildcardReads`), and so does one a MEM_COPY's destination may
            // partially overwrite (a partial write cannot kill it).
            if (!accessIsCall(acc)) {
                const Instruction& in = instrs[idx];
                // A wildcard MEM_ZERO / MEM_FILL is one whose destination did not
                // resolve: it may partially overwrite anything.
                if (isAggregateFill(in.op)) { tracked.clear(); continue; }
                tracked.dropIf([&](const Pending& p) {
                    return wildcardReads(acc, p.loc) ||
                           (isAggregateCopy(in.op) &&
                            alias(copyOperand(acc, in.rs1), p.loc, &esc) !=
                                AliasResult::NoAlias);
                });
                continue;
            }
            tracked.dropIf([&](const Pending& p){ return mssa.callCanReach(p.loc); });
            continue;
        }
        if (!dsePrecise(acc->loc)) {
            // Imprecise store (variable offset into root): can't be a MustAlias
            // kill, and may partially overwrite a tracked store -> stop tracking
            // anything it may-alias (cannot prove a full overwrite).
            tracked.dropIf([&](const Pending& p){
                return alias(p.loc, acc->loc, &esc) != AliasResult::NoAlias;
            });
            continue;
        }

        // A precise store. A prior MustAlias store is DEAD (fully overwritten,
        // unread since). A MayAlias-overlapping prior store whose bytes this one
        // overwrites at known offsets has those bytes marked, and is dead once all
        // of them are; any other overlap stops its tracking (the untouched bytes
        // stay live). Then track this store.
        for (const auto& [e, ar] : tracked.mayAlias(acc->loc, false)) {
            if (ar == AliasResult::MustAlias) {
                killStore(blk, tracked.at(e).idx, idx, "overwritten by");
                tracked.drop(e);
                continue;
            }
            int64_t lo = 0, hi = 0;
            if (tracked.at(e).loc.size > 64 ||
                !exactOverlapWithin(tracked.at(e).loc, acc->loc, lo, hi)) {
                tracked.drop(e);
                continue;
            }
            if (tracked.cover(e, lo, hi)) {
                killStore(blk, tracked.at(e).idx, idx, "covered byte by byte, last by");
                tracked.drop(e);
            }
        }
        // A store into a suspend-observed frame slot is never a candidate.
        // The header above says "escape is handled for free: any external
        // read goes through a CALL" -- true for every reader this pass can
        // see, and false for __frame_dtor_<body>, which the RUNTIME calls
        // with a pointer to this frame after the body has crashed or been
        // destroyed mid-suspend. No CALL in this IR reads the slot, so all
        // three elimination arms below would rightly call the store dead at
        // exit. Refusing to TRACK it covers all three at once.
        if (cfg.function && !cfg.function->suspendObservedSlots.empty() &&
            storesToSlotIn(instrs[idx], cfg.function->suspendObservedSlots)) {
            CFG_DEBUG_PRINT("DSE", "  %s pinned (suspend-observed slot) %s:%d\n",
                            cfg.function->name.c_str(),
                            blockId(blk).c_str(), idx);
            continue;
        }
        tracked.add(acc->loc, idx);
    }
}

// Phase 2: stores still tracked at block end are live-out of this block.
// Each is dead if a MustAlias overwrite post-dominates the block with no
// intervening read on any path.
void DseRun::settleLiveOut(CFGBlock* blk, PendingStores& tracked) {
    using Pending = PendingStores::Entry;
    auto& instrs = blk->irBlock->instructions;
    for (const Pending& p : tracked.entries()) {
        if (!p.live) continue;
        if (crossBlockDead(p.loc, blk)) {
            instrs[p.idx] = Instr::nop();
            CFG_DEBUG_PRINT("DSE", "  %s cross-block dead store %s:%d\n",
                            cfg.function ? cfg.function->name.c_str() : "?",
                            blockId(blk).c_str(), p.idx);
            changed = true;
            continue;
        }
        if (deadToExit(p.loc, blk)) {
            instrs[p.idx] = Instr::nop();
            CFG_DEBUG_PRINT("DSE", "  %s unread-to-exit store %s:%d %s\n",
                            cfg.function ? cfg.function->name.c_str() : "?",
                            blockId(blk).c_str(), p.idx,
                            describeMemoryLocation(p.loc).c_str());
            changed = true;
            continue;
        }
        // SURVIVORS, with their location. Without this the pass says NOTHING
        // unless it kills, so "DSE looked and declined" is indistinguishable
        // from "DSE never saw the store" -- and every question about a store
        // this pass left behind begins by telling those two apart. Printing
        // the location AS THE ALIAS LAYER SEES IT is the point: a store that
        // reads frame-local in the asm but resolved imprecise, or to a
        // different base than expected, is only visible here.
        if (cfgDebugActive())
            CFG_DEBUG_PRINT("DSE", "  %s live-out store %s:%d %s (no post-dominating overwrite; "
                            "to exit: %s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?",
                            blockId(blk).c_str(), p.idx,
                            describeMemoryLocation(p.loc).c_str(), dteBail.c_str());
    }
    for (const Pending& p : tracked.entries())
        if (p.covered != 0 && instrs[p.idx].op == OpRegistry::MEM_ZERO) planTrim(blk, p);
}

// Phase 3: writes into a frame local that NOTHING in the function reads -- the dead
// stores LLVM removes with a local nobody loads (SROA's dead alloca; DSE's writes dead
// at the end of the function). Flow-insensitive, so a loop cannot hide them: phase 2's
// walks bail when a path returns to the store, and they never look at a MEM_ZERO or a
// MEM_COPY's destination at all. (A string temporary whose spliced destructor folded
// away keeps `mem_zero 16 ; mem_copy 3 ; mov byte [+15]` per iteration into a slot no
// instruction reads.)
void DseRun::killUnreadLocals() {
    std::vector<MemoryLocation> reads;
    std::vector<const MemoryAccess*> calls;
    bool readsAll = false;
    for (const auto& accPtr : mssa.accesses) {
        const MemoryAccess* a = accPtr.get();
        if (!a->block || !a->block->reachable || a->instrIndex < 0) continue;
        if (a->kind != MemoryAccessKind::Use && a->kind != MemoryAccessKind::Def) continue;
        if (a->kind == MemoryAccessKind::Use && !a->loc.wildcard) { reads.push_back(a->loc); continue; }
        if (!a->loc.wildcard) continue;              // a precise Def reads nothing else
        if (accessIsCall(a)) { calls.push_back(a); continue; }
        const Instruction& in = dseInstrOf(a);
        if (isAggregateCopy(in.op)) { reads.push_back(copyOperand(a, in.rs2)); continue; }
        if (isAggregateFill(in.op)) continue;
        readsAll = true;                            // #asm or anything opaque
        break;
    }
    for (const auto& accPtr : mssa.accesses) {
        if (readsAll) break;
        const MemoryAccess* a = accPtr.get();
        if (a->kind != MemoryAccessKind::Def || !a->block || !a->block->reachable ||
            a->instrIndex < 0 || accessIsCall(a))
            continue;
        Instruction& in = a->block->irBlock->instructions[a->instrIndex];
        if (in.op == OpRegistry::NOP) continue;
        const MemoryLocation W = isAggregateCopy(in.op) ? copyOperand(a, in.rs1)
                               : a->loc.wildcard ? MemoryLocation{} : a->loc;
        if (!isExactLocalRange(W)) continue;
        if (mssa.escapedFrameSlots.count(W.frameSlot) || mssa.sretOnlySlots.count(W.frameSlot))
            continue;
        if (cfg.function && cfg.function->suspendObservedSlots.count(
                                static_cast<uint32_t>(W.frameSlot)))
            continue;
        bool read = false;
        for (const MemoryAccess* c : calls)
            if (mssa.callCanReach(W, c)) { read = true; break; }
        for (size_t r = 0; !read && r < reads.size(); ++r)
            if (alias(reads[r], W, &esc) != AliasResult::NoAlias) read = true;
        if (read) continue;
        CFG_DEBUG_PRINT("DSE", "  %s write into an unread local %s:%d %s: %s\n",
                        cfg.function ? cfg.function->name.c_str() : "?",
                        blockId(a->block).c_str(), a->instrIndex,
                        describeMemoryLocation(W).c_str(), renderInstr(in).c_str());
        if (cfgDebugActive())
            for (const MemoryLocation& r : reads)
                CFG_DEBUG_PRINT("DSE", "      read tested (NoAlias): %s\n",
                                describeMemoryLocation(r).c_str());
        in = Instr::nop();
        changed = true;
    }
}

// The trims, last index first within a block so each insertion leaves the indices of
// the ones still to apply in place. A fill phase 3 deleted is no longer one to trim.
void DseRun::applyTrims() {
    std::sort(trims.begin(), trims.end(), [](const Trim& a, const Trim& b) {
        return a.blk != b.blk ? a.blk->id < b.blk->id : a.idx > b.idx;
    });
    for (Trim& t : trims) {
        auto& instrs = t.blk->irBlock->instructions;
        if (instrs[t.idx].op != OpRegistry::MEM_ZERO) continue;
        instrs[t.idx] = t.with[0];
        instrs.insert(instrs.begin() + t.idx + 1, t.with.begin() + 1, t.with.end());
        changed = true;
    }
}

bool DeadStoreElimination::run(CFG& cfg, AnalysisManager& am) {
    auto mssaPtr = am.getResult<MemorySSAAnalysis>(cfg);
    am.getResult<PostDominanceAnalysis>(cfg);   // fills CFGBlock::postDominators
    const MemorySSAResult& mssa = *mssaPtr;
    auto rdPtr = am.getResult<ReachingDefsAnalysis>(cfg);
    const char* fnName = cfg.function ? cfg.function->name.c_str() : "?";
    DseRun r{cfg, mssa, mssa.escInfo, *rdPtr, fnName};
    r.indexStores();
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        PendingStores tracked(&r.esc, fnName);     // stores not yet read or overwritten
        r.scanBlockStores(blk.get(), tracked);
        r.settleLiveOut(blk.get(), tracked);
    }
    r.killUnreadLocals();
    r.applyTrims();
    if (r.changed) am.invalidate(ChangeKind::Instrs);
    return r.changed;
}
